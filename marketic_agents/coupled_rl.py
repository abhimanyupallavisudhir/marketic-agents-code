"""Wide-Market RL on multi-resource coupled MDPs, with controlled MARL baselines.

Every learner keeps local tables Q_k(u_k, a_k) and exposes
``greedy(state, rng) -> joint action`` and ``observe(s, a, r, s2, done)``;
``run_episode`` supplies identical exploration and evaluation to all of them.

* ``WideMarketCoupled`` -- agent (k, a) bids Q_k(u_k, a) for the Leontief bundle
  (one unit of entity good k, demand(k, u_k, a) units of resources). With
  non-binding budgets the clearing allocation is the capacity-constrained
  welfare maximum, and among the equilibrium price vectors we take the one
  with minimal resource prices (the buyer-optimal / minimal Walrasian prices of
  assignment markets). The owner of entity k is paid the resale price
  p_k(s'), so it learns from  r_k + gamma * p_k(s').  In unit-demand problems
  p_k(s) = W(s) - W^{-k}(s), entity k's marginal contribution (Clarke pivot;
  Leonard 1983), so the price bootstrap is a difference-reward TD target.
  ``budget`` > 0 switches to binding budgets (quasilinear Fisher clearing,
  lottery execution of fractional allocations, wealth never below 0).
* ``IQL(constrained, bootstrap)`` -- independent Q-learning on local rewards.
  ``constrained=True`` executes the same capacity-feasible argmax as the
  market; ``bootstrap`` is ``"max"`` (max_a Q_k(u'_k, a)) or ``"feasible"``
  (Q_k of the action entity k actually gets in the feasible argmax at s').
* ``VDN(constrained)`` -- value-decomposition networks (Sunehag et al. 2018),
  tabular: Q_tot = sum_k Q_k trained on the team reward.
* ``JointQ`` -- tabular Q-learning on joint states and joint actions.
"""

from __future__ import annotations

import itertools
from typing import Any

import numpy as np
from scipy.optimize import linprog

from .clearing import AgentBid, QuasilinearFisherClearing
from .coupled_envs import CoupledMDP


# ---------------------------------------------------------------------------
# Shared machinery
# ---------------------------------------------------------------------------


def local_values(table: dict, k: int, u: Any, acts: list[int], init: float) -> np.ndarray:
    return np.array([table.get((k, u, a), init) for a in acts])


def feasible_argmax(env: CoupledMDP, state, values: list[np.ndarray],
                    rng: np.random.Generator | None = None) -> tuple[tuple[int, ...], float]:
    """Exact max_a sum_k values[k][a_k] over capacity-feasible joint actions (random ties)."""
    K = env.num_entities
    acts = [env.local_actions(k, state[k]) for k in range(K)]
    dem = [[env.demand(k, state[k], a) for a in acts[k]] for k in range(K)]
    best, best_val = [], -np.inf

    def dfs(k, rem, val, cur):
        nonlocal best, best_val
        if k == K:
            if val > best_val + 1e-12:
                best, best_val = [tuple(cur)], val
            elif val > best_val - 1e-12:
                best.append(tuple(cur))
            return
        for i, a in enumerate(acts[k]):
            if np.all(dem[k][i] <= rem + 1e-9):
                cur.append(a)
                dfs(k + 1, rem - dem[k][i], val + values[k][i], cur)
                cur.pop()

    dfs(0, env.capacities(state).astype(float), 0.0, [])
    pick = best[int(rng.integers(len(best)))] if rng is not None else best[0]
    return pick, float(best_val)


def independent_argmax(env: CoupledMDP, state, values: list[np.ndarray],
                       rng: np.random.Generator) -> tuple[int, ...]:
    out = []
    for k in range(env.num_entities):
        acts = env.local_actions(k, state[k])
        v = values[k]
        ties = np.flatnonzero(v >= v.max() - 1e-12)
        out.append(acts[int(ties[int(rng.integers(ties.size))])])
    return tuple(out)


def explore(env: CoupledMDP, state, greedy: tuple[int, ...], eps: float,
            rng: np.random.Generator, constrained: bool) -> tuple[int, ...]:
    """Each entity independently re-draws a uniform action w.p. eps.

    Constrained learners re-draw only among actions that still fit the capacity
    left by the others (the greedy joint action is feasible, so the result is).
    """
    K = env.num_entities
    flip = rng.random(K) < eps
    if not flip.any():
        return greedy
    joint = list(greedy)
    rem = env.capacities(state).astype(float)
    for k in range(K):
        if not flip[k]:
            rem -= env.demand(k, state[k], joint[k])
    for k in rng.permutation(K):
        if not flip[k]:
            continue
        acts = env.local_actions(k, state[k])
        if constrained:
            acts = [a for a in acts if np.all(env.demand(k, state[k], a) <= rem + 1e-9)]
        joint[k] = acts[int(rng.integers(len(acts)))]
        rem -= env.demand(k, state[k], joint[k])
    return tuple(joint)


class Schedule:
    """Constant step size, epsilon decayed geometrically per episode."""

    def __init__(self, lr: float = 0.3, init: float = 0.0, eps: float = 0.1,
                 eps_decay: float = 0.985, eps_min: float = 0.01):
        self.lr, self.init = lr, init
        self.eps, self.eps_decay, self.eps_min = eps, eps_decay, eps_min

    def end_episode(self):
        self.eps = max(self.eps_min, self.eps * self.eps_decay)


def run_episode(learner, env: CoupledMDP, rng: np.random.Generator, train: bool = True) -> float:
    """One episode; returns the discounted return. Greedy (eps = 0) when not training."""
    s = env.reset(rng)
    learner.training = train
    ret = 0.0
    for t in range(env.horizon):
        a = learner.greedy(s, rng)
        if train:
            a = explore(env, s, a, learner.sched.eps, rng, learner.constrained)
        s2, r, done = env.step(s, a, rng)
        ret += env.gamma**t * sum(r)
        if train:
            learner.observe(s, a, r, s2, done or t == env.horizon - 1)
        s = s2
        if done:
            break
    if train:
        learner.sched.end_episode()
    return ret


def evaluate(learner, env: CoupledMDP, rng: np.random.Generator, n: int) -> float:
    return float(np.mean([run_episode(learner, env, rng, train=False) for _ in range(n)]))


class _Tabular:
    constrained = True

    def __init__(self, env: CoupledMDP, sched: Schedule):
        self.env, self.sched = env, sched
        self.Q: dict[tuple, float] = {}

    def values(self, s) -> list[np.ndarray]:
        return [local_values(self.Q, k, s[k], self.env.local_actions(k, s[k]), self.sched.init)
                for k in range(self.env.num_entities)]

    def _td(self, k, u, a, target):
        q = self.Q.get((k, u, a), self.sched.init)
        self.Q[(k, u, a)] = q + self.sched.lr * (target - q)


# ---------------------------------------------------------------------------
# Wide Market
# ---------------------------------------------------------------------------


def minimal_clearing_prices(env: CoupledMDP, state, values: list[np.ndarray],
                            welfare: float) -> tuple[np.ndarray, np.ndarray]:
    """Equilibrium prices (entity goods p, resources mu) with minimal resource prices.

    Dual of the clearing LP: p_k + d_{k,a} . mu >= Q_k(a), p, mu >= 0, with
    sum_k p_k + C . mu = W (the welfare). Among these we minimise sum mu.
    """
    K, R = env.num_entities, env.num_resources
    C = env.capacities(state).astype(float)
    rows, rhs = [], []
    for k in range(K):
        for i, a in enumerate(env.local_actions(k, state[k])):
            row = np.zeros(K + R)
            row[k] = -1.0
            row[K:] = -env.demand(k, state[k], a)
            rows.append(row)
            rhs.append(-max(values[k][i], 0.0))
    rows.append(np.concatenate([np.ones(K), C]))
    rhs.append(welfare + 1e-9 * (1.0 + abs(welfare)))
    cost = np.concatenate([np.zeros(K), np.ones(R)])
    res = linprog(cost, A_ub=np.array(rows), b_ub=np.array(rhs), bounds=(0, None), method="highs")
    if not res.success:
        raise RuntimeError(res.message)
    return res.x[:K], res.x[K:]


class WideMarketCoupled(_Tabular):
    def __init__(self, env: CoupledMDP, sched: Schedule, budget: float = 0.0,
                 stake: float = 0.25):
        super().__init__(env, sched)
        self.budget, self.stake = budget, stake
        self.wealth: dict[tuple, float] = {}
        self.fisher = QuasilinearFisherClearing()
        self._cache: tuple | None = None
        self.last_resource_prices = np.zeros(env.num_resources)

    def clear(self, s, rng):
        """(allocation, entity prices p, resource prices mu, spend per agent) at state s."""
        if self._cache is not None and self._cache[0] == s:
            return self._cache[1]
        vals = [np.maximum(v, 0.0) for v in self.values(s)]
        if self.budget > 0:
            out = self._clear_binding(s, vals, rng)
        else:
            joint, W = feasible_argmax(self.env, s, vals, rng)
            p, mu = minimal_clearing_prices(self.env, s, vals, W)
            out = (joint, p, mu, {})
        self._cache = (s, out)
        self.last_resource_prices = out[2]
        return out

    def _clear_binding(self, s, vals, rng):
        env, K, R = self.env, self.env.num_entities, self.env.num_resources
        supply = np.concatenate([np.ones(K), env.capacities(s)])
        bids, keys = [], []
        for k in range(K):
            for i, a in enumerate(env.local_actions(k, s[k])):
                w = self.wealth.setdefault((k, a), self.budget)
                inp = np.zeros((1, K + R))
                inp[0, k] = 1.0
                inp[0, K:] = env.demand(k, s[k], a)
                bids.append(AgentBid(f"{k}:{a}", budget=self.stake * w, inputs=inp,
                                     values=np.array([vals[k][i]])))
                keys.append((k, a))
        res = self.fisher.clear(supply, bids)
        y = {key: float(res.activity_scales[b.agent_id][0]) if b.agent_id in res.activity_scales else 0.0
             for key, b in zip(keys, bids)}
        spend = {key: float(res.prices @ res.allocations[b.agent_id])
                 for key, b in zip(keys, bids) if b.agent_id in res.allocations}
        # lottery execution of the fractional allocation, repaired to capacity
        rem = env.capacities(s).astype(float)
        joint = [None] * K
        for k in rng.permutation(K):
            acts = env.local_actions(k, s[k])
            w = np.array([y[(k, a)] for a in acts])
            free = env.free_action(k, s[k])
            if not self.training:
                a = acts[int(np.argmax(w))] if w.max() > 1e-9 else free
            else:
                u = rng.random() * max(1.0, w.sum())
                c = np.cumsum(w)
                a = acts[int(np.searchsorted(c, u))] if u < c[-1] else free
            if not np.all(env.demand(k, s[k], a) <= rem + 1e-9):
                a = free
            rem -= env.demand(k, s[k], a)
            joint[k] = a
        return tuple(joint), res.prices[:K], res.prices[K:], spend

    training = False

    def greedy(self, s, rng):
        return self.clear(s, rng)[0]

    def observe(self, s, a, r, s2, done):
        if self.budget > 0:
            assert self._cache is not None and self._cache[0] == s
            for key, x in self._cache[1][3].items():
                self.wealth[key] = max(0.0, self.wealth[key] - x)
        p2 = np.zeros(self.env.num_entities) if done else self.clear(s2, np.random.default_rng(0))[1]
        for k in range(self.env.num_entities):
            target = r[k] + self.env.gamma * p2[k]
            if self.budget > 0:
                self.wealth[(k, a[k])] = self.wealth.get((k, a[k]), self.budget) + target
            self._td(k, s[k], a[k], target)
        self._cache = None  # Q changed: prices at s2 must be recomputed

    def total_wealth(self) -> float:
        return float(sum(self.wealth.values()))


# ---------------------------------------------------------------------------
# Baselines
# ---------------------------------------------------------------------------


class IQL(_Tabular):
    def __init__(self, env, sched, constrained: bool = False, bootstrap: str = "max"):
        super().__init__(env, sched)
        self.constrained, self.bootstrap = constrained, bootstrap

    def greedy(self, s, rng):
        v = self.values(s)
        if self.constrained:
            return feasible_argmax(self.env, s, v, rng)[0]
        return independent_argmax(self.env, s, v, rng)

    def observe(self, s, a, r, s2, done):
        v2 = None if done else self.values(s2)
        nxt = None
        if not done and self.bootstrap == "feasible":
            nxt = feasible_argmax(self.env, s2, v2, None)[0]
        for k in range(self.env.num_entities):
            if done:
                cont = 0.0
            elif nxt is not None:
                cont = v2[k][self.env.local_actions(k, s2[k]).index(nxt[k])]
            else:
                cont = float(v2[k].max())
            self._td(k, s[k], a[k], r[k] + self.env.gamma * cont)


class VDN(_Tabular):
    def __init__(self, env, sched, constrained: bool = False):
        super().__init__(env, sched)
        self.constrained = constrained

    def _best(self, s, rng):
        v = self.values(s)
        if self.constrained:
            return feasible_argmax(self.env, s, v, rng)
        a = independent_argmax(self.env, s, v, rng) if rng is not None else None
        return a, float(sum(x.max() for x in v))

    def greedy(self, s, rng):
        return self._best(s, rng)[0]

    def observe(self, s, a, r, s2, done):
        K = self.env.num_entities
        q = sum(self.Q.get((k, s[k], a[k]), self.sched.init) for k in range(K))
        cont = 0.0 if done else self._best(s2, None)[1]
        delta = sum(r) + self.env.gamma * cont - q
        for k in range(K):
            key = (k, s[k], a[k])
            self.Q[key] = self.Q.get(key, self.sched.init) + self.sched.lr * delta / K


class JointQ:
    constrained = False

    def __init__(self, env: CoupledMDP, sched: Schedule):
        self.env, self.sched = env, sched
        self.Q: dict[tuple, float] = {}

    def _joint(self, s):
        return list(itertools.product(*[self.env.local_actions(k, s[k])
                                        for k in range(self.env.num_entities)]))

    def greedy(self, s, rng):
        acts = self._joint(s)
        v = np.array([self.Q.get((s, a), self.sched.init) for a in acts])
        ties = np.flatnonzero(v >= v.max() - 1e-12)
        return acts[int(ties[int(rng.integers(ties.size))])]

    def observe(self, s, a, r, s2, done):
        cont = 0.0 if done else max(self.Q.get((s2, b), self.sched.init) for b in self._joint(s2))
        q = self.Q.get((s, a), self.sched.init)
        self.Q[(s, a)] = q + self.sched.lr * (sum(r) + self.env.gamma * cont - q)


METHODS = {
    "wide": lambda env, sc, **kw: WideMarketCoupled(env, sc, **kw),
    "ciql_feasible": lambda env, sc: IQL(env, sc, constrained=True, bootstrap="feasible"),
    "ciql_max": lambda env, sc: IQL(env, sc, constrained=True, bootstrap="max"),
    "iql": lambda env, sc: IQL(env, sc, constrained=False),
    "cvdn": lambda env, sc: VDN(env, sc, constrained=True),
    "vdn": lambda env, sc: VDN(env, sc, constrained=False),
    "joint_q": lambda env, sc: JointQ(env, sc),
}
