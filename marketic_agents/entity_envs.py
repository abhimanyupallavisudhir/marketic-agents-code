"""Entity-factored RL benchmarks (non-economic) for Wide vs. Deep Markets.

An ``EntityMDP`` has ``N`` entities (arms, machines, robots). Each entity has a raw
local state; local agents observe only a *local type* ``types(state)[i]`` (the good
the entity is traded as). Every step the controller picks one local action per
entity; costly actions consume units of a single linking resource whose per-step
supply is ``budget`` (activations, repair crews, movers). Rewards are per entity
and the global reward is their sum.

Benchmarks
----------
* ``CirculantRMAB`` -- the 4-state circulant restless bandit used to benchmark
  Whittle-index Q-learning (Fu et al. 2019; Avrachenkov & Borkar 2022).
* ``SysAdmin`` -- the factored network-repair MDP of Guestrin et al. (2003) with
  IPPC-2011 dynamics on a unidirectional ring and concurrent reboots. Entities
  interact (a crashed machine degrades its neighbour), so it is *not* weakly
  coupled: a stress test for unpriced externalities.
* ``MultiFrozenLake`` -- N robots on the slippery FrozenLake map (Gym), only
  ``budget`` of which can be moved per step; reaching G pays 1 and respawns at S,
  falling into a hole respawns at S.

Weakly coupled benchmarks expose their local model ``P[x, a, x']``, ``R[x, a]`` for
the analytical references (fluid LP bound, equilibrium prices, Whittle indices).
"""

from __future__ import annotations

import numpy as np


class EntityMDP:
    """Base class: N entities, local actions with resource cost, per-step budget."""

    name: str = "entity-mdp"
    n_entities: int
    n_types: int
    n_actions: int
    cost: np.ndarray  # (n_actions,) integer resource cost per local action
    budget: int
    gamma: float
    exchangeable: bool = True  # joint state is a multiset of types (counts suffice)
    weakly_coupled: bool = True  # local dynamics depend only on own (type, action)
    P: np.ndarray | None = None  # (n_types, n_actions, n_types)
    R: np.ndarray | None = None  # (n_types, n_actions)
    reward_scale: float = 1.0  # bound on |per-entity reward| (for DQN scaling)

    def reset(self, rng: np.random.Generator) -> np.ndarray:
        raise NotImplementedError

    def types(self, state: np.ndarray) -> np.ndarray:
        return state

    def step(
        self, state: np.ndarray, actions: np.ndarray, rng: np.random.Generator
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return (next_state, per-entity rewards)."""
        raise NotImplementedError

    def check_feasible(self, actions: np.ndarray) -> None:
        used = int(self.cost[actions].sum())
        if used > self.budget:
            raise ValueError(f"joint action uses {used} > budget {self.budget}")


class WeaklyCoupledEntityMDP(EntityMDP):
    """Entities evolve independently given their own (type, action): x' ~ P[x, a]."""

    def __init__(self, P: np.ndarray, R: np.ndarray, cost: np.ndarray, n_entities: int,
                 budget: int, gamma: float, init_dist: np.ndarray):
        self.P = np.asarray(P, dtype=float)
        self.R = np.asarray(R, dtype=float)
        self.cost = np.asarray(cost, dtype=int)
        self.n_types, self.n_actions, _ = self.P.shape
        self.n_entities = int(n_entities)
        self.budget = int(budget)
        self.gamma = float(gamma)
        self.init_dist = np.asarray(init_dist, dtype=float)
        self._cdf = np.cumsum(self.P, axis=2)
        self._cdf[..., -1] = 1.0
        self.reward_scale = float(np.max(np.abs(self.R))) or 1.0

    def reset(self, rng: np.random.Generator) -> np.ndarray:
        return rng.choice(self.n_types, size=self.n_entities, p=self.init_dist)

    def step(self, state, actions, rng):
        self.check_feasible(actions)
        u = rng.random(self.n_entities)
        cdf = self._cdf[state, actions]  # (N, n_types)
        nxt = (u[:, None] > cdf).sum(axis=1)
        return nxt, self.R[state, actions].copy()


class CirculantRMAB(WeaklyCoupledEntityMDP):
    """Circulant restless bandit (Fu et al. 2019; Avrachenkov & Borkar 2022).

    States {0,1,2,3}; passive drifts down the cycle, active drifts up it
    (P1 = P0^T); reward R = (-1, 0, 0, 1) regardless of action. Activate
    ``budget`` of ``N`` arms per step.
    """

    name = "circulant-rmab"

    def __init__(self, n_entities: int, budget: int | None = None, gamma: float = 0.95):
        P0 = np.array([[0.5, 0.0, 0.0, 0.5],
                       [0.5, 0.5, 0.0, 0.0],
                       [0.0, 0.5, 0.5, 0.0],
                       [0.0, 0.0, 0.5, 0.5]])
        P = np.stack([P0, P0.T], axis=1)  # (x, a, x')
        R = np.tile(np.array([-1.0, 0.0, 0.0, 1.0])[:, None], (1, 2))
        if budget is None:
            budget = max(1, int(np.ceil(n_entities / 5)))
        super().__init__(P, R, cost=np.array([0, 1]), n_entities=n_entities,
                         budget=budget, gamma=gamma, init_dist=np.full(4, 0.25))


FROZEN_LAKE_MAPS = {
    "4x4": ["SFFF", "FHFH", "FFFH", "HFFG"],
    "8x8": ["SFFFFFFF", "FFFFFFFF", "FFFHFFFF", "FFFFFHFF",
            "FFFHFFFF", "FHHFFFHF", "FHFFHFHF", "FFFHFFFG"],
}


class MultiFrozenLake(WeaklyCoupledEntityMDP):
    """N robots on a slippery FrozenLake map; at most ``budget`` move per step.

    Local actions: 0 = stay (free), 1..4 = left/down/right/up (cost 1 mover).
    A moved robot slips: intended direction w.p. 1/3, each perpendicular w.p. 1/3
    (Gym's ``is_slippery``). Entering G pays +1 and respawns the robot at S;
    entering a hole respawns it at S with reward 0.
    """

    name = "multi-frozenlake"

    def __init__(self, n_entities: int, budget: int | None = None, gamma: float = 0.99,
                 map_name: str = "4x4", slip: bool = True):
        desc = FROZEN_LAKE_MAPS[map_name]
        nrow, ncol = len(desc), len(desc[0])
        n = nrow * ncol
        flat = "".join(desc)
        start = flat.index("S")
        moves = {0: (0, -1), 1: (1, 0), 2: (0, 1), 3: (-1, 0)}  # L, D, R, U
        P = np.zeros((n, 5, n))
        R = np.zeros((n, 5))
        for s in range(n):
            r, c = divmod(s, ncol)
            if flat[s] in "GH":
                # Never occupied (respawn is immediate); make it inert.
                P[s, :, start] = 1.0
                continue
            P[s, 0, s] = 1.0
            for a in range(4):
                dirs = [(a - 1) % 4, a, (a + 1) % 4] if slip else [a]
                for d in dirs:
                    dr, dc = moves[d]
                    r2 = min(max(r + dr, 0), nrow - 1)
                    c2 = min(max(c + dc, 0), ncol - 1)
                    s2 = r2 * ncol + c2
                    pr = 1.0 / len(dirs)
                    if flat[s2] == "G":
                        R[s, a + 1] += pr
                        s2 = start
                    elif flat[s2] == "H":
                        s2 = start
                    P[s, a + 1, s2] += pr
        if budget is None:
            budget = max(1, int(np.ceil(n_entities / 4)))
        init = np.zeros(n)
        init[start] = 1.0
        self.desc, self.nrow, self.ncol, self.start = desc, nrow, ncol, start
        super().__init__(P, R, cost=np.array([0, 1, 1, 1, 1]), n_entities=n_entities,
                         budget=budget, gamma=gamma, init_dist=init)
        self.reward_scale = 1.0

    def step(self, state, actions, rng):
        # Rewards are realized (goal reached), not expected.
        self.check_feasible(actions)
        u = rng.random(self.n_entities)
        cdf = self._cdf[state, actions]
        nxt = (u[:, None] > cdf).sum(axis=1)
        # Recover whether the goal was entered: sample goal event consistently.
        # Decompose: probability mass of start-cell transitions that were goal hits.
        rew = np.zeros(self.n_entities)
        to_start = nxt == self.start
        if np.any(to_start):
            idx = np.where(to_start)[0]
            p_start = self.P[state[idx], actions[idx], self.start]
            p_goal = self.R[state[idx], actions[idx]]
            hit = rng.random(idx.size) * p_start < p_goal
            rew[idx[hit]] = 1.0
        return nxt, rew


class SysAdmin(EntityMDP):
    """SysAdmin network repair (Guestrin et al. 2003; IPPC 2011 dynamics).

    N machines on a unidirectional ring (machine i is fed by i-1). Each step a
    running machine stays up w.p. 0.45 + 0.5 * (1 + up[i-1]) / 2, a crashed one
    restarts spontaneously w.p. 0.1, and a rebooted machine is up next step.
    Reward = #running - 0.75 * #reboots; at most ``budget`` reboots per step.
    The local type of machine i is (up[i], up[i-1]): a local, partially
    observed view; the externality on machine i+1 is not priced.
    """

    name = "sysadmin"
    exchangeable = False
    weakly_coupled = False

    def __init__(self, n_entities: int, budget: int | None = None, gamma: float = 0.95,
                 reboot_penalty: float = 0.75, restart_prob: float = 0.1):
        self.n_entities = int(n_entities)
        self.budget = max(1, int(np.ceil(n_entities / 4))) if budget is None else int(budget)
        self.gamma = float(gamma)
        self.n_types = 4
        self.n_actions = 2
        self.cost = np.array([0, 1])
        self.reboot_penalty = float(reboot_penalty)
        self.restart_prob = float(restart_prob)
        self.reward_scale = 1.0

    def reset(self, rng):
        return np.ones(self.n_entities, dtype=int)

    def types(self, state):
        return 2 * state + np.roll(state, 1)

    def next_up_prob(self, state: np.ndarray, actions: np.ndarray) -> np.ndarray:
        prev = np.roll(state, 1)
        p_up = np.where(state == 1, 0.45 + 0.5 * (1 + prev) / 2.0, self.restart_prob)
        return np.where(actions == 1, 1.0, p_up)

    def step(self, state, actions, rng):
        self.check_feasible(actions)
        rew = state.astype(float) - self.reboot_penalty * (actions == 1)
        nxt = (rng.random(self.n_entities) < self.next_up_prob(state, actions)).astype(int)
        return nxt, rew


def make_env(name: str, n_entities: int, **kw) -> EntityMDP:
    if name == "rmab":
        return CirculantRMAB(n_entities, **kw)
    if name == "sysadmin":
        return SysAdmin(n_entities, **kw)
    if name == "frozenlake":
        return MultiFrozenLake(n_entities, **kw)
    if name == "frozenlake8":
        return MultiFrozenLake(n_entities, map_name="8x8", **kw)
    raise ValueError(name)
