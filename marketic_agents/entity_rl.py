"""Model-free Wide- and Deep-Market RL on entity-factored MDPs, plus references.

Learners (common interface ``act(state, rng, eps)`` / ``observe(...)``):

* ``WideMarketRL`` -- one local agent per (local type x, local action a). Agent
  (x, a) bids its estimate Q(x, a) per unit of good x (plus c(a) units of the
  linking resource). Clearing is the exact quasilinear-Fisher equilibrium for
  this Leontief economy with non-binding budgets: a uniform-price multi-unit
  auction for the resource (price lambda_t = highest rejected advantage) and
  good prices p_t(x) = max_a [Q(x, a) - lambda_t c(a)]. Each agent learns its
  bid from its own realised profit: target r + gamma * p_{t+1}(x').
* ``WideMarketRL(bootstrap="unpriced")`` -- ablation (independent Q-learning
  with top-k arbitration): bootstraps on max_a Q(x', a), ignoring the resource
  price, i.e. assumes future resources are free.
* ``DeepMarketTabular`` -- Deep Market whose agents are joint actions bidding
  on the whole (indivisible) state; 2-clone Vickrey pricing makes the clearing
  price max_A Q(s, A) (Thm. deep-opt), i.e. joint tabular Q-learning
  (Chang et al. 2020). Uses the count representation of the joint state when
  entities are exchangeable (strongest tabular baseline).
* ``DeepMarketNeural`` -- the same Deep Market with neural bidders sharing one
  network: Double DQN over the joint state with one output per joint action.
* ``PriorityPolicy`` -- clears the Wide Market with fixed bids (e.g. exact
  equilibrium Q-values or Whittle indices); ``RandomPolicy``.

References: ``fluid_bound`` (average-reward LP relaxation, an upper bound for
every policy), ``equilibrium_prices`` (stationary Wide-Market equilibrium with
the true model), ``whittle_indices``, ``exact_joint_policy`` (joint VI, small N).
"""

from __future__ import annotations

import itertools
from math import comb
from typing import Any, Callable

import numpy as np
from scipy.optimize import linprog

from .entity_envs import EntityMDP


# ---------------------------------------------------------------------------
# Wide-Market clearing for a single linking resource (exact QLF equilibrium)
# ---------------------------------------------------------------------------


def clear_entity_market(
    Q: np.ndarray, types: np.ndarray, cost: np.ndarray, budget: int,
    rng: np.random.Generator | None = None,
) -> tuple[np.ndarray, float, np.ndarray]:
    """Clear the Wide Market for entities of the given types.

    Goods: one unit per entity of type x (supply n_x), plus ``budget`` units of
    the resource. Agent (x, a) is Leontief in (e_x, c(a) units of resource) and
    values a batch at Q[x, a]. With non-binding budgets the equilibrium solves the
    planner LP; for c(a) in {0, 1} it is a uniform-price auction for the resource.

    Returns (actions (N,), resource price lambda, good prices p (n_types,)).
    """
    cost = np.asarray(cost)
    if np.any((cost != 0) & (cost != 1)):
        raise NotImplementedError("unit resource costs only")
    free = cost == 0
    paid = ~free
    q_free = np.where(free[None, :], Q, -np.inf)
    q_paid = np.where(paid[None, :], Q, -np.inf)
    v0 = q_free.max(axis=1)
    v1 = q_paid.max(axis=1)
    a0 = _argmax_random(q_free, rng)
    a1 = _argmax_random(q_paid, rng)
    adv = (v1 - v0)[types]  # per-entity bid for one resource unit
    n = types.size
    if rng is not None:
        order = np.lexsort((rng.random(n), -adv))
    else:
        order = np.argsort(-adv, kind="stable")
    n_pos = int(np.sum(adv > 0))
    k = min(budget, n_pos)
    winners = order[:k]
    lam = float(max(adv[order[k]], 0.0)) if k < n and budget < n_pos else 0.0
    actions = a0[types].copy()
    actions[winners] = a1[types[winners]]
    prices = np.maximum(v0, v1 - lam)
    return actions, lam, prices


def _argmax_random(M: np.ndarray, rng: np.random.Generator | None) -> np.ndarray:
    if rng is None:
        return np.argmax(M, axis=1)
    noise = rng.random(M.shape) * 1e-9
    return np.argmax(M + noise, axis=1)


def explore(actions: np.ndarray, env: EntityMDP, eps: float, rng: np.random.Generator) -> np.ndarray:
    """Per-entity epsilon exploration, repaired to respect the resource budget."""
    if eps <= 0:
        return actions
    a = actions.copy()
    flip = rng.random(a.size) < eps
    if np.any(flip):
        a[flip] = rng.integers(env.n_actions, size=int(flip.sum()))
        over = int(env.cost[a].sum()) - env.budget
        if over > 0:
            cand = np.where(flip & (env.cost[a] > 0))[0]
            drop = rng.choice(cand, size=min(over, cand.size), replace=False)
            a[drop] = actions[drop]
            over = int(env.cost[a].sum()) - env.budget
            if over > 0:  # restore greedy ones that still exceed (rare)
                cand = np.where(env.cost[a] > 0)[0]
                drop = rng.choice(cand, size=over, replace=False)
                a[drop] = int(np.argmin(env.cost))
    return a


class StepSizes:
    """Visit-count step sizes alpha_n = max(alpha_min, (1 + n)^-0.6)."""

    def __init__(self, alpha_min: float = 0.02, power: float = 0.6):
        self.alpha_min, self.power = alpha_min, power

    def __call__(self, n: np.ndarray | float) -> np.ndarray | float:
        return np.maximum(self.alpha_min, (1.0 + n) ** (-self.power))


class WideMarketRL:
    """Wide Market of local (type, action) agents with TD bidding (model-free)."""

    def __init__(self, env: EntityMDP, bootstrap: str = "price", alpha_min: float = 0.02,
                 init_value: float = 0.0):
        assert bootstrap in ("price", "unpriced")
        self.env = env
        self.bootstrap = bootstrap
        self.Q = np.full((env.n_types, env.n_actions), float(init_value))
        self.visits = np.zeros_like(self.Q)
        self.steps = StepSizes(alpha_min)
        self._prev: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None
        self.last_lambda = 0.0
        self.last_prices = np.zeros(env.n_types)

    @property
    def n_agents(self) -> int:
        return self.env.n_types * self.env.n_actions

    def greedy(self, state, rng):
        types = self.env.types(state)
        actions, lam, prices = clear_entity_market(self.Q, types, self.env.cost, self.env.budget, rng)
        return types, actions, lam, prices

    def act(self, state, rng, eps):
        types, actions, lam, prices = self.greedy(state, rng)
        self.last_lambda, self.last_prices = lam, prices
        # Settle the previous step's trades at today's clearing prices.
        if self._prev is not None:
            px, pa, pr = self._prev
            boot = prices if self.bootstrap == "price" else self.Q.max(axis=1)
            target = pr + self.env.gamma * boot[types]
            self._update(px, pa, target)
        return types, explore(actions, self.env, eps, rng)

    def observe(self, types, actions, rewards, done=False):
        self._prev = (types, actions, rewards)

    def _update(self, x, a, target):
        nA = self.env.n_actions
        idx = x * nA + a
        cnt = np.bincount(idx, minlength=self.Q.size).reshape(self.Q.shape)
        tot = np.bincount(idx, weights=target, minlength=self.Q.size).reshape(self.Q.shape)
        m = cnt > 0
        mean = np.where(m, tot / np.maximum(cnt, 1), 0.0)
        alpha = self.steps(self.visits)
        eff = 1.0 - (1.0 - alpha) ** cnt  # m sequential updates toward the batch mean
        self.Q[m] += eff[m] * (mean[m] - self.Q[m])
        self.visits += cnt

    def policy(self, state, rng):
        return self.greedy(state, rng)[1]


# ---------------------------------------------------------------------------
# Deep Market (joint state, joint-action agents)
# ---------------------------------------------------------------------------


class JointActionSpace:
    """Enumerates joint actions = multisets of costly (type, action) pairs (counts)
    for exchangeable envs, or subsets of entities (identity) otherwise."""

    def __init__(self, env: EntityMDP, max_size: int = 200_000):
        self.env = env
        self.costly = [a for a in range(env.n_actions) if env.cost[a] > 0]
        self.free_action = int(np.argmin(env.cost))
        if env.exchangeable:
            pairs = [(x, a) for x in range(env.n_types) for a in self.costly]
            n_total = sum(comb(len(pairs) + j - 1, j) for j in range(env.budget + 1))
            self.size = n_total
            if n_total > max_size:
                self.items = None
                return
            items = []
            for j in range(env.budget + 1):
                items.extend(itertools.combinations_with_replacement(range(len(pairs)), j))
            self.pairs = pairs
            self.items = items
            # requirement matrix: units of each type needed
            need = np.zeros((len(items), env.n_types), dtype=np.int32)
            for i, it in enumerate(items):
                for p in it:
                    need[i, pairs[p][0]] += 1
            self.need = need
        else:
            N = env.n_entities
            assert len(self.costly) == 1
            n_total = sum(comb(N, j) for j in range(env.budget + 1))
            self.size = n_total
            if n_total > max_size:
                self.items = None
                return
            items = []
            for j in range(env.budget + 1):
                items.extend(itertools.combinations(range(N), j))
            self.items = items

    @property
    def feasible_size(self) -> bool:
        return self.items is not None

    def key(self, state) -> Any:
        if self.env.exchangeable:
            return tuple(np.bincount(state, minlength=self.env.n_types))
        return tuple(int(v) for v in state)

    def features(self, state) -> np.ndarray:
        if self.env.exchangeable:
            return np.bincount(state, minlength=self.env.n_types) / self.env.n_entities
        return state.astype(np.float32)

    def mask(self, state) -> np.ndarray:
        if self.env.exchangeable:
            counts = np.bincount(state, minlength=self.env.n_types)
            return np.all(self.need <= counts[None, :], axis=1)
        return np.ones(self.size, dtype=bool)

    def decode(self, idx: int, state, rng) -> np.ndarray:
        env = self.env
        actions = np.full(env.n_entities, self.free_action)
        it = self.items[idx]
        if env.exchangeable:
            used = np.zeros(env.n_entities, dtype=bool)
            for p in it:
                x, a = self.pairs[p]
                cand = np.where((state == x) & ~used)[0]
                i = rng.choice(cand)
                used[i] = True
                actions[i] = a
        else:
            for i in it:
                actions[i] = self.costly[0]
        return actions


class DeepMarketTabular:
    """Deep Market with joint-action agents and 2-clone Vickrey pricing (= joint Q-learning)."""

    def __init__(self, env: EntityMDP, alpha_min: float = 0.02, space: JointActionSpace | None = None):
        self.env = env
        self.space = space or JointActionSpace(env)
        if not self.space.feasible_size:
            raise ValueError("joint action space too large")
        self.Q: dict[Any, np.ndarray] = {}
        self.N: dict[Any, np.ndarray] = {}
        self.masks: dict[Any, np.ndarray] = {}
        self.steps = StepSizes(alpha_min)
        self._prev = None

    @property
    def n_agents(self) -> int:
        return self.space.size

    def _row(self, key, state):
        """Per-state table over the *feasible* joint actions only (memory-compact)."""
        row = self.Q.get(key)
        if row is None:
            feas = np.flatnonzero(self.space.mask(state)).astype(np.int32)
            row = self.Q[key] = np.zeros(feas.size, np.float32)
            self.N[key] = np.zeros(feas.size, np.int32)
            self.masks[key] = feas
        return row, self.masks[key]

    def act(self, state, rng, eps):
        key = self.space.key(state)
        q, feas = self._row(key, state)
        best = q.max()
        j = int(rng.choice(np.flatnonzero(q == best)))
        if self._prev is not None:
            pk, pj, pr = self._prev
            n = self.N[pk][pj]
            self.Q[pk][pj] += self.steps(n) * (pr + self.env.gamma * float(best) - self.Q[pk][pj])
            self.N[pk][pj] = n + 1
        if rng.random() < eps:
            j = int(rng.integers(feas.size))
        self._cur = (key, j)
        return None, self.space.decode(int(feas[j]), state, rng)

    def observe(self, types, actions, rewards, done=False):
        key, j = self._cur
        self._prev = (key, j, float(np.sum(rewards)))

    def policy(self, state, rng):
        key = self.space.key(state)
        if key not in self.Q:
            feas = np.flatnonzero(self.space.mask(state))
            return self.space.decode(int(rng.choice(feas)), state, rng)
        q, feas = self.Q[key], self.masks[key]
        j = int(rng.choice(np.flatnonzero(q == q.max())))
        return self.space.decode(int(feas[j]), state, rng)


class DeepMarketNeural:
    """Deep Market with neural joint-action bidders sharing one network (Double DQN)."""

    def __init__(self, env: EntityMDP, total_steps: int, seed: int = 0, hidden: int = 256,
                 lr: float = 5e-4, batch: int = 64, buffer: int = 100_000,
                 target_every: int = 1000, warmup: int = 1000,
                 space: JointActionSpace | None = None):
        import torch
        torch.set_num_threads(1)
        torch.manual_seed(seed)
        self.torch = torch
        self.env = env
        self.space = space or JointActionSpace(env, max_size=20_000)
        if not self.space.feasible_size:
            raise ValueError("joint action space too large")
        d_in = env.n_types if env.exchangeable else env.n_entities
        nA = self.space.size

        def net():
            return torch.nn.Sequential(
                torch.nn.Linear(d_in, hidden), torch.nn.ReLU(),
                torch.nn.Linear(hidden, hidden), torch.nn.ReLU(),
                torch.nn.Linear(hidden, nA))

        self.q, self.qt = net(), net()
        self.qt.load_state_dict(self.q.state_dict())
        self.opt = torch.optim.Adam(self.q.parameters(), lr=lr)
        self.scale = 1.0 / (env.n_entities * env.reward_scale)
        self.batch, self.target_every, self.warmup = batch, target_every, warmup
        self.buf_s = np.zeros((buffer, d_in), np.float32)
        self.buf_a = np.zeros(buffer, np.int64)
        self.buf_r = np.zeros(buffer, np.float32)
        self.buf_s2 = np.zeros((buffer, d_in), np.float32)
        # Feasibility masks are recomputed from the stored count features at training time.
        self._need = torch.as_tensor(self.space.need, dtype=torch.float32) if env.exchangeable else None
        self.cap, self.ptr, self.full = buffer, 0, False
        self.t = 0
        self._prev = None

    @property
    def n_agents(self) -> int:
        return self.space.size

    def _qvals(self, feat):
        with self.torch.no_grad():
            return self.q(self.torch.as_tensor(feat[None], dtype=self.torch.float32))[0].numpy()

    def _greedy(self, state, rng):
        m = self.space.mask(state)
        vals = np.where(m, self._qvals(self.space.features(state)), -np.inf)
        return int(np.argmax(vals)), m

    def act(self, state, rng, eps):
        feat = self.space.features(state).astype(np.float32)
        idx, m = self._greedy(state, rng)
        if self._prev is not None:
            ps, pa, pr = self._prev
            i = self.ptr
            self.buf_s[i], self.buf_a[i], self.buf_r[i] = ps, pa, pr
            self.buf_s2[i] = feat
            self.ptr = (i + 1) % self.cap
            self.full = self.full or self.ptr == 0
            self._train()
        if rng.random() < eps:
            idx = int(rng.choice(np.flatnonzero(m)))
        self._cur = (feat, idx)
        return None, self.space.decode(idx, state, rng)

    def observe(self, types, actions, rewards, done=False):
        feat, idx = self._cur
        self._prev = (feat, idx, float(np.sum(rewards)) * self.scale)

    def _train(self):
        self.t += 1
        n = self.cap if self.full else self.ptr
        if n < self.warmup:
            return
        torch = self.torch
        j = np.random.randint(0, n, size=self.batch)
        s = torch.as_tensor(self.buf_s[j]); a = torch.as_tensor(self.buf_a[j])
        r = torch.as_tensor(self.buf_r[j]); s2 = torch.as_tensor(self.buf_s2[j])
        if self._need is not None:  # counts = features * N; joint action feasible iff need <= counts
            cnt = torch.round(s2 * self.env.n_entities)
            m2 = (self._need[None, :, :] <= cnt[:, None, :] + 1e-6).all(dim=2)
        else:
            m2 = torch.ones(len(j), self.space.size, dtype=torch.bool)
        with torch.no_grad():
            q2 = self.q(s2).masked_fill(~m2, -1e9)
            a2 = q2.argmax(dim=1, keepdim=True)
            y = r + self.env.gamma * self.qt(s2).gather(1, a2).squeeze(1)
        qsa = self.q(s).gather(1, a[:, None]).squeeze(1)
        loss = torch.nn.functional.smooth_l1_loss(qsa, y)
        self.opt.zero_grad()
        loss.backward()
        self.opt.step()
        if self.t % self.target_every == 0:
            self.qt.load_state_dict(self.q.state_dict())

    def policy(self, state, rng):
        idx, _ = self._greedy(state, rng)
        return self.space.decode(idx, state, rng)


class PriorityPolicy:
    """Wide-Market clearing with fixed bids Q[x, a] (e.g. exact equilibrium values)."""

    def __init__(self, env: EntityMDP, Q: np.ndarray):
        self.env, self.Q = env, np.asarray(Q, dtype=float)

    def policy(self, state, rng):
        return clear_entity_market(self.Q, self.env.types(state), self.env.cost, self.env.budget, rng)[0]


class RandomPolicy:
    def __init__(self, env: EntityMDP):
        self.env = env

    def policy(self, state, rng):
        a = rng.integers(self.env.n_actions, size=self.env.n_entities)
        return _repair(a, self.env, rng)


class FunctionPolicy:
    def __init__(self, fn: Callable):
        self.fn = fn

    def policy(self, state, rng):
        return self.fn(state, rng)


def _repair(a: np.ndarray, env: EntityMDP, rng) -> np.ndarray:
    a = a.copy()
    over = int(env.cost[a].sum()) - env.budget
    if over > 0:
        cand = np.where(env.cost[a] > 0)[0]
        a[rng.choice(cand, size=over, replace=False)] = int(np.argmin(env.cost))
    return a


# ---------------------------------------------------------------------------
# Training / evaluation loops
# ---------------------------------------------------------------------------


def evaluate(env: EntityMDP, policy, rng: np.random.Generator, steps: int = 2000,
             burn_in: int = 200) -> float:
    """Long-run average total reward per step of a (greedy) policy.

    For weakly coupled envs the realised reward is replaced by its conditional
    expectation R[x, a] (same mean, lower variance)."""
    s = env.reset(rng)
    tot = 0.0
    use_expected = env.weakly_coupled and env.R is not None
    for t in range(steps + burn_in):
        a = policy.policy(s, rng)
        if use_expected and t >= burn_in:
            tot += float(env.R[s, a].sum())
        s, r = env.step(s, a, rng)
        if t >= burn_in and not use_expected:
            tot += float(r.sum())
    return tot / steps


def train(env: EntityMDP, learner, total_steps: int, seed: int, n_evals: int = 20,
          eval_steps: int = 2000, eps_start: float = 1.0, eps_end: float = 0.05,
          eps_frac: float = 0.5, track: Callable | None = None,
          final_eval_steps: int = 20_000) -> dict:
    rng = np.random.default_rng(seed)
    eval_rng = np.random.default_rng(10_000 + seed)
    s = env.reset(rng)
    curve_t, curve_r, tracked = [], [], []
    every = max(1, total_steps // n_evals)
    for t in range(total_steps):
        eps = max(eps_end, eps_start - (eps_start - eps_end) * t / (eps_frac * total_steps))
        types, a = learner.act(s, rng, eps)
        s2, r = env.step(s, a, rng)
        learner.observe(types, a, r)
        s = s2
        if (t + 1) % every == 0:
            curve_t.append(t + 1)
            curve_r.append(evaluate(env, learner, eval_rng, steps=eval_steps))
            if track is not None:
                tracked.append(track(learner))
    final = evaluate(env, learner, eval_rng, steps=final_eval_steps)
    return {"t": curve_t, "reward": curve_r, "tracked": tracked, "final": final}


# ---------------------------------------------------------------------------
# Analytical references for weakly coupled entity MDPs
# ---------------------------------------------------------------------------


def fluid_bound(env: EntityMDP) -> float:
    """Average-reward fluid LP relaxation (upper bound on long-run reward of any policy).

    max sum R y  s.t.  sum_a y(x',a) = sum_{x,a} P(x'|x,a) y(x,a),  sum y = N,
                       sum c(a) y(x,a) <= B,  y >= 0.
    """
    P, R, c = env.P, env.R, env.cost
    nx, na = R.shape
    nv = nx * na
    A_eq = np.zeros((nx + 1, nv))
    for x2 in range(nx):
        for x in range(nx):
            for a in range(na):
                A_eq[x2, x * na + a] -= P[x, a, x2]
        A_eq[x2, x2 * na:(x2 + 1) * na] += 1.0
    A_eq[nx, :] = 1.0
    b_eq = np.zeros(nx + 1)
    b_eq[nx] = env.n_entities
    A_ub = np.tile(c, nx)[None, :].astype(float)
    res = linprog(-R.reshape(-1), A_ub=A_ub, b_ub=[env.budget], A_eq=A_eq, b_eq=b_eq,
                  bounds=(0, None), method="highs")
    assert res.status == 0, res.message
    return float(-res.fun)


def lagrangian_q(env: EntityMDP, lam: float, tol: float = 1e-10) -> np.ndarray:
    """Q-values of the single-entity MDP with resource price lam (discounted)."""
    P, R, c, g = env.P, env.R, env.cost, env.gamma
    V = np.zeros(env.n_types)
    while True:
        Q = R - lam * c[None, :] + g * P @ V
        V2 = Q.max(axis=1)
        if np.max(np.abs(V2 - V)) < tol:
            return Q
        V = V2


def _stationary_usage(env: EntityMDP, Q: np.ndarray, mix: float = 0.0) -> float:
    """Expected resource use per entity under the stationary distribution of the
    local greedy policy (ties broken towards the costly action with prob ``mix``)."""
    nx = env.n_types
    free = env.cost == 0
    v0 = np.where(free, Q, -np.inf).max(axis=1)
    v1 = np.where(~free, Q, -np.inf).max(axis=1)
    a0 = np.argmax(np.where(free, Q, -np.inf), axis=1)
    a1 = np.argmax(np.where(~free, Q, -np.inf), axis=1)
    pi1 = np.where(v1 > v0 + 1e-9, 1.0, np.where(np.abs(v1 - v0) <= 1e-9, mix, 0.0))
    T = (1 - pi1)[:, None] * env.P[np.arange(nx), a0] + pi1[:, None] * env.P[np.arange(nx), a1]
    w, v = np.linalg.eig(T.T)
    mu = np.real(v[:, np.argmin(np.abs(w - 1))])
    mu = np.abs(mu) / np.abs(mu).sum()
    return float(mu @ pi1)


def equilibrium_prices(env: EntityMDP, iters: int = 80) -> tuple[float, np.ndarray]:
    """Stationary Wide-Market equilibrium (mean-field) with the true local model.

    Finds the resource price lambda* at which the stationary per-entity demand of
    the price-taking local agents equals supply B/N (lambda* = 0 if non-binding),
    and returns (lambda*, Q_{lambda*}).
    """
    rho = env.budget / env.n_entities
    if _stationary_usage(env, lagrangian_q(env, 0.0)) <= rho + 1e-9:
        return 0.0, lagrangian_q(env, 0.0)
    lo, hi = 0.0, 1.0
    while _stationary_usage(env, lagrangian_q(env, hi)) > rho:
        hi *= 2
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        if _stationary_usage(env, lagrangian_q(env, mid)) > rho:
            lo = mid
        else:
            hi = mid
    lam = 0.5 * (lo + hi)
    return lam, lagrangian_q(env, lam)


def whittle_indices(env: EntityMDP, iters: int = 60) -> np.ndarray:
    """Discounted Whittle index of each state of a binary-action restless arm:
    the activation price lambda making active and passive equally good."""
    assert env.n_actions == 2
    idx = np.zeros(env.n_types)
    for x in range(env.n_types):
        lo, hi = -10.0, 10.0
        for _ in range(iters):
            mid = 0.5 * (lo + hi)
            Q = lagrangian_q(env, mid)
            if Q[x, 1] > Q[x, 0]:
                lo = mid
            else:
                hi = mid
        idx[x] = 0.5 * (lo + hi)
    return idx


def exact_joint_policy(env: EntityMDP, space: JointActionSpace | None = None,
                       tol: float = 1e-9, max_states: int = 20_000):
    """Exact average-reward-optimal joint policy by relative value iteration on the
    joint MDP (count representation for exchangeable weakly coupled envs; identity
    representation for SysAdmin). Returns (policy, optimal gain g*) or None if too large.
    """
    from scipy import sparse

    space = space or JointActionSpace(env)
    if not space.feasible_size:
        return None
    N = env.n_entities
    rows_state, rows_action, rows_reward = [], [], []
    data, ri, ci = [], [], []
    if env.exchangeable:
        nx = env.n_types
        if comb(N + nx - 1, nx - 1) > max_states:
            return None
        states = list(_compositions(N, nx))
        index = {st: i for i, st in enumerate(states)}
        for si, st in enumerate(states):
            cnt = np.array(st)
            for ai in np.flatnonzero(np.all(space.need <= cnt[None, :], axis=1)):
                use = np.zeros((nx, env.n_actions), dtype=int)
                for p in space.items[ai]:
                    x, a = space.pairs[p]
                    use[x, a] += 1
                for x in range(nx):
                    use[x, space.free_action] += cnt[x] - use[x].sum()
                dist = {tuple([0] * nx): 1.0}
                rew = 0.0
                for x in range(nx):
                    for a in range(env.n_actions):
                        for _ in range(use[x, a]):
                            rew += env.R[x, a]
                            nd: dict = {}
                            for k, pk in dist.items():
                                for x2 in np.flatnonzero(env.P[x, a] > 0):
                                    kk = list(k)
                                    kk[x2] += 1
                                    kk = tuple(kk)
                                    nd[kk] = nd.get(kk, 0.0) + pk * env.P[x, a, x2]
                            dist = nd
                r_id = len(rows_state)
                rows_state.append(si); rows_action.append(int(ai)); rows_reward.append(rew)
                for k, pk in dist.items():
                    ri.append(r_id); ci.append(index[k]); data.append(pk)
        key = lambda state: index[tuple(np.bincount(state, minlength=nx))]  # noqa: E731
        decode = lambda ai, state, rng: space.decode(ai, state, rng)  # noqa: E731
    else:
        if 4 ** N * space.size > 3e7:  # dense joint transition rows
            return None
        states = np.array(list(itertools.product([0, 1], repeat=N)))
        acts = np.zeros((space.size, N), dtype=int)
        for i, it in enumerate(space.items):
            acts[i, list(it)] = 1
        pow2 = 2 ** np.arange(N - 1, -1, -1)
        for si, st in enumerate(states):
            for ai in range(space.size):
                a = acts[ai]
                p = env.next_up_prob(st, a)
                probs = np.prod(np.where(states == 1, p[None, :], 1 - p[None, :]), axis=1)
                nz = np.flatnonzero(probs > 0)
                r_id = len(rows_state)
                rows_state.append(si); rows_action.append(ai)
                rows_reward.append(float(st.sum() - env.reboot_penalty * a.sum()))
                ri.extend([r_id] * nz.size); ci.extend(nz.tolist()); data.extend(probs[nz].tolist())
        key = lambda state: int(state @ pow2)  # noqa: E731
        decode = lambda ai, state, rng: acts[ai].copy()  # noqa: E731
    S = len(states)
    Pm = sparse.csr_matrix((data, (ri, ci)), shape=(len(rows_state), S))
    Rv = np.array(rows_reward)
    rs = np.array(rows_state)
    starts = np.flatnonzero(np.r_[True, rs[1:] != rs[:-1]])
    # Relative value iteration on the aperiodicity-transformed MDP (tau = 1/2).
    h = np.zeros(S)
    for _ in range(200_000):
        qrow = 0.5 * Rv + 0.5 * h[rs] + 0.5 * (Pm @ h)
        w = np.maximum.reduceat(qrow, starts)
        diff = w - h
        if diff.max() - diff.min() < tol:
            break
        h = w - w[0]
    gain = float(diff.max() + diff.min())  # = 2 * g_tilde
    qrow = Rv + Pm @ h
    best = np.zeros(S, dtype=int)
    for i, st0 in enumerate(starts):
        en = starts[i + 1] if i + 1 < len(starts) else len(rs)
        best[i] = rows_action[st0 + int(np.argmax(qrow[st0:en]))]

    def fn(state, rng):
        return decode(best[key(state)], state, rng)
    return FunctionPolicy(fn), gain


def _compositions(n: int, k: int):
    if k == 1:
        yield (n,)
        return
    for i in range(n + 1):
        for rest in _compositions(n - i, k - 1):
            yield (i,) + rest
