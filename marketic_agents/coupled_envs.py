"""Heterogeneous multi-entity MDPs coupled by several shared, renewable resources.

Complements ``entity_envs`` (exchangeable entities, one linking resource) with
small problems where entities differ and compete for *distinct* resources, so
that per-step clearing is a genuine multi-good assignment market.

State: a tuple of K local states. Each step, entity k picks a local action a_k
that uses ``demand(k, u_k, a_k)`` units of the R resources (capacity
``capacities(state)``). Joint actions that exceed capacity are allowed (learners
that ignore the coupling take them); the environment then serves one claimant
per unit at random and the others get nothing.
"""

from __future__ import annotations

import itertools
from typing import Any

import numpy as np


class CoupledMDP:
    """Interface for K heterogeneous entities coupled by R renewable resources."""

    num_entities: int
    num_resources: int
    gamma: float
    horizon: int

    def reset(self, rng: np.random.Generator) -> tuple[Any, ...]:
        raise NotImplementedError

    def capacities(self, state: tuple[Any, ...]) -> np.ndarray:
        return np.ones(self.num_resources)

    def local_actions(self, k: int, u: Any) -> list[int]:
        raise NotImplementedError

    def demand(self, k: int, u: Any, a: int) -> np.ndarray:
        return np.zeros(self.num_resources)

    def step(self, state: tuple[Any, ...], joint: tuple[int, ...],
             rng: np.random.Generator) -> tuple[tuple[Any, ...], list[float], bool]:
        """Return (next state, per-entity rewards, done)."""
        raise NotImplementedError

    def optimal_value(self) -> float:
        """Exact optimal expected discounted return from the initial state."""
        raise NotImplementedError

    # helpers -------------------------------------------------------------
    def free_action(self, k: int, u: Any) -> int:
        """A resource-free action (always feasible)."""
        for a in self.local_actions(k, u):
            if not np.any(self.demand(k, u, a)):
                return a
        raise ValueError("every local state needs a resource-free action")

    def _serve(self, claims: dict[int, list[int]], rng: np.random.Generator) -> set[int]:
        """Unit-capacity contention: one random claimant per resource is served."""
        served = set()
        for ks in claims.values():
            if ks:
                served.add(ks[int(rng.integers(len(ks)))])
        return served


class ContestedDockMDP(CoupledMDP):
    """Three robots, three unit-capacity docks, a 3-step deadline.

    Robots start at (1, 0) of a 3x3 grid; docks (0, 1), (1, 2), (2, 1) are all two
    moves away, so every robot must reach a dock and deliver at t = 2. Delivery
    values (rows: robots, columns: docks) make every robot prefer dock 0:

        [[15, 6, 4], [11, 10, 5], [10, 8.5, 8]],

    so the optimum (R0->0, R1->1, R2->2; 33 gamma^2) needs robots 1 and 2 to give
    way. Local state (row, col, delivered); actions 0-3 move, 4 deliver, 5 wait.
    """

    num_entities = 3
    num_resources = 3
    horizon = 3
    MOVES = {0: (-1, 0), 1: (1, 0), 2: (0, -1), 3: (0, 1)}
    DOCKS = [(0, 1), (1, 2), (2, 1)]
    VALUES = np.array([[15.0, 6.0, 4.0], [11.0, 10.0, 5.0], [10.0, 8.5, 8.0]])

    def __init__(self, gamma: float = 0.9):
        self.gamma = gamma

    def reset(self, rng):
        return ((1, 0, 0),) * 3

    def local_actions(self, k, u):
        r, c, done = u
        if done:
            return [5]
        return [0, 1, 2, 3, 5] + ([4] if (r, c) in self.DOCKS else [])

    def demand(self, k, u, a):
        d = np.zeros(3)
        r, c, done = u
        if not done and a == 4 and (r, c) in self.DOCKS:
            d[self.DOCKS.index((r, c))] = 1.0
        return d

    def step(self, state, joint, rng):
        claims = {j: [] for j in range(3)}
        for k, (u, a) in enumerate(zip(state, joint)):
            if not u[2] and a == 4 and (u[0], u[1]) in self.DOCKS:
                claims[self.DOCKS.index((u[0], u[1]))].append(k)
        served = self._serve(claims, rng)
        nxt, rew = [], []
        for k, ((r, c, done), a) in enumerate(zip(state, joint)):
            if not done and k in served:
                nxt.append((r, c, 1))
                rew.append(float(self.VALUES[k, self.DOCKS.index((r, c))]))
                continue
            if not done and a in self.MOVES:
                dr, dc = self.MOVES[a]
                r, c = min(max(r + dr, 0), 2), min(max(c + dc, 0), 2)
            nxt.append((r, c, done))
            rew.append(0.0)
        return tuple(nxt), rew, all(u[2] for u in nxt)

    def optimal_value(self):
        return float(self.gamma**2 * 33.0)


class ServerQueueMDP(CoupledMDP):
    """Four job queues, two unit-capacity servers (GPU, CPU), Bernoulli arrivals.

    Local state: queue length in {0..3}; actions 0 wait, 1 serve on GPU,
    2 serve on CPU. Serving queue k on server j earns R[k, j]:
    [[12, 3], [10, 5], [6, 8], [4, 4]]. Arrival probabilities 0.65-0.80 keep the
    queues almost always non-empty, so the per-step matching problem dominates
    (myopic max-weight matching is within 1e-4 of optimal): this benchmark tests
    multi-resource clearing rather than long-horizon planning.
    """

    num_entities = 4
    num_resources = 2
    horizon = 15
    R = np.array([[12.0, 3.0], [10.0, 5.0], [6.0, 8.0], [4.0, 4.0]])
    P_ARRIVE = np.array([0.65, 0.70, 0.75, 0.80])
    MAX_Q = 3

    def __init__(self, gamma: float = 0.9):
        self.gamma = gamma

    def reset(self, rng):
        return (2, 2, 2, 2)

    def local_actions(self, k, u):
        return [0, 1, 2] if u > 0 else [0]

    def demand(self, k, u, a):
        d = np.zeros(2)
        if u > 0 and a in (1, 2):
            d[a - 1] = 1.0
        return d

    def step(self, state, joint, rng):
        claims = {0: [], 1: []}
        for k, (u, a) in enumerate(zip(state, joint)):
            if u > 0 and a in (1, 2):
                claims[a - 1].append(k)
        served = self._serve(claims, rng)
        nxt, rew = [], []
        for k, (u, a) in enumerate(zip(state, joint)):
            r = 0.0
            if k in served:
                u, r = u - 1, float(self.R[k, a - 1])
            if rng.random() < self.P_ARRIVE[k]:
                u = min(self.MAX_Q, u + 1)
            nxt.append(u)
            rew.append(r)
        return tuple(nxt), rew, False

    def _joint_moves(self, s):
        """(server-0 queue, server-1 queue) assignments; -1 = idle."""
        cand = [-1] + [k for k in range(4) if s[k] > 0]
        return [(g, c) for g in cand for c in cand if g == -1 or g != c]

    def _transition(self, s, move):
        q = list(s)
        r = 0.0
        for j, k in enumerate(move):
            if k >= 0:
                q[k] -= 1
                r += self.R[k, j]
        out: dict[tuple[int, ...], float] = {}
        for arr in itertools.product((0, 1), repeat=4):
            pr = float(np.prod([p if x else 1 - p for p, x in zip(self.P_ARRIVE, arr)]))
            n = tuple(min(self.MAX_Q, qk + x) for qk, x in zip(q, arr))
            out[n] = out.get(n, 0.0) + pr
        return r, out

    def values(self, policy: str = "optimal") -> dict[tuple[int, ...], float]:
        """Finite-horizon (H = 15) values by backward induction; policy 'optimal' or 'myopic'."""
        S = list(itertools.product(range(self.MAX_Q + 1), repeat=4))
        T = {(s, m): self._transition(s, m) for s in S for m in self._joint_moves(s)}
        V = {s: 0.0 for s in S}
        for _ in range(self.horizon):
            new = {}
            for s in S:
                moves = self._joint_moves(s)
                if policy == "myopic":
                    moves = [max(moves, key=lambda m: T[s, m][0])]
                new[s] = max(T[s, m][0] + self.gamma * sum(p * V[n] for n, p in T[s, m][1].items())
                             for m in moves)
            V = new
        return V

    def optimal_value(self):
        return float(self.values("optimal")[self.reset(None)])
