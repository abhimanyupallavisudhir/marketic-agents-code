"""Standard RL and Deep Market baselines for Resource-Coupled Multi-Entity RL.

Provides fair, well-tuned baselines on any ResourceCoupledMDP:
- JointQLearning: standard tabular Q-learning over joint states x joint actions
- IndependentQLearning (IQL): K independent tabular Q-learners (no market prices)
- DeepSequentialRunner: Deep Market where 1 entity acts per step (O(K*A) agents)
- DeepJointRunner: Deep Market over joint action tuples (O(A^K) agents)
"""

from __future__ import annotations

import itertools
from typing import Any
import numpy as np

from .clearing import FirstPriceAuction
from .deep_market import DeepMarket, TabularAdaptiveDeepTrader
from .general_rl import ResourceCoupledMDP


class JointQLearning:
    """Standard tabular Q-learning over joint states and joint action tuples."""

    def __init__(
        self,
        env: ResourceCoupledMDP,
        lr: float = 0.35,
        init_q: float = 0.0,
        epsilon: float = 0.25,
        epsilon_decay: float = 0.99,
        min_epsilon: float = 0.02,
    ):
        self.env = env
        self.gamma = env.gamma
        self.lr = float(lr)
        self.init_q = float(init_q)
        self.epsilon = float(epsilon)
        self.epsilon_decay = float(epsilon_decay)
        self.min_epsilon = float(min_epsilon)
        self.q: dict[tuple[Any, Any], float] = {}

    def _joint_actions(self, state: tuple[Any, ...]) -> list[tuple[Any, ...]]:
        lists = [self.env.local_actions(k, state[k]) for k in range(self.env.num_entities)]
        return list(itertools.product(*lists))

    def run_episode(
        self, horizon: int, rng: np.random.Generator | None = None, train: bool = True
    ) -> dict[str, Any]:
        if rng is None:
            rng = np.random.default_rng()
        state = self.env.reset(rng)
        ep_rewards: list[float] = []
        eps = self.epsilon if train else 0.0

        for _ in range(horizon):
            j_acts = self._joint_actions(state)
            if train and float(rng.random()) < eps:
                act = j_acts[int(rng.integers(len(j_acts)))]
            else:
                vals = np.array([self.q.get((state, a), self.init_q) for a in j_acts])
                best_m = float(np.max(vals))
                ties = np.where(vals >= best_m - 1e-12)[0]
                act = j_acts[int(ties[int(rng.integers(len(ties)))])]

            nxt, rews, done = self.env.step_entities(state, act, rng=rng)
            r_tot = float(sum(rews))
            ep_rewards.append(r_tot)

            if train:
                if done:
                    target = r_tot
                else:
                    nxt_acts = self._joint_actions(nxt)
                    max_nxt = max(self.q.get((nxt, a), self.init_q) for a in nxt_acts)
                    target = r_tot + self.gamma * max_nxt
                old = self.q.get((state, act), self.init_q)
                self.q[(state, act)] = (1.0 - self.lr) * old + self.lr * target

            state = nxt
            if done:
                break

        if train:
            self.epsilon = max(self.min_epsilon, self.epsilon * self.epsilon_decay)

        disc = float(sum((self.gamma**t) * r for t, r in enumerate(ep_rewards)))
        return {
            "rewards": ep_rewards,
            "total_reward": float(sum(ep_rewards)),
            "discounted_return": disc,
        }


class IndependentQLearning:
    """K independent tabular Q-learners (IQL), each observing only its own local state."""

    def __init__(
        self,
        env: ResourceCoupledMDP,
        lr: float = 0.35,
        init_q: float = 0.0,
        epsilon: float = 0.2,
        epsilon_decay: float = 0.99,
        min_epsilon: float = 0.01,
    ):
        self.env = env
        self.gamma = env.gamma
        self.lr = float(lr)
        self.init_q = float(init_q)
        self.epsilon = float(epsilon)
        self.epsilon_decay = float(epsilon_decay)
        self.min_epsilon = float(min_epsilon)
        self.qs: list[dict[tuple[Any, Any], float]] = [
            {} for _ in range(env.num_entities)
        ]

    def run_episode(
        self, horizon: int, rng: np.random.Generator | None = None, train: bool = True
    ) -> dict[str, Any]:
        if rng is None:
            rng = np.random.default_rng()
        K = self.env.num_entities
        state = self.env.reset(rng)
        ep_rewards: list[float] = []
        eps = self.epsilon if train else 0.0

        for _ in range(horizon):
            joint = []
            for k in range(K):
                acts_k = self.env.local_actions(k, state[k])
                if train and float(rng.random()) < eps:
                    a_k = acts_k[int(rng.integers(len(acts_k)))]
                else:
                    vals = np.array([self.qs[k].get((state[k], a), self.init_q) for a in acts_k])
                    best_m = float(np.max(vals))
                    ties = np.where(vals >= best_m - 1e-12)[0]
                    a_k = acts_k[int(ties[int(rng.integers(len(ties)))])]
                joint.append(a_k)

            nxt, rews, done = self.env.step_entities(state, tuple(joint), rng=rng)
            ep_rewards.append(float(sum(rews)))

            if train:
                for k in range(K):
                    r_k = float(rews[k])
                    if done:
                        target = r_k
                    else:
                        nxt_acts = self.env.local_actions(k, nxt[k])
                        max_nxt = max(
                            self.qs[k].get((nxt[k], a), self.init_q) for a in nxt_acts
                        )
                        target = r_k + self.gamma * max_nxt
                    old = self.qs[k].get((state[k], joint[k]), self.init_q)
                    self.qs[k][(state[k], joint[k])] = (1.0 - self.lr) * old + self.lr * target

            state = nxt
            if done:
                break

        if train:
            self.epsilon = max(self.min_epsilon, self.epsilon * self.epsilon_decay)

        disc = float(sum((self.gamma**t) * r for t, r in enumerate(ep_rewards)))
        return {
            "rewards": ep_rewards,
            "total_reward": float(sum(ep_rewards)),
            "discounted_return": disc,
        }


class ValueDecompositionNetwork:
    """Tabular CTDE Value Decomposition Network (VDN, Sunehag et al. 2018).

    Each entity k maintains a local table Q_k(u_k, a_k). Centralized training
    computes Q_tot(u, a) = sum_k Q_k(u_k, a_k) and updates every entity using
    the shared global team TD error.

    When ``constrained=False`` (standard decentralized VDN), execution and
    bootstrapping take independent per-entity argmax_a Q_k(u_k, a).
    When ``constrained=True`` (Constrained-VDN), VDN is given the EXACT same
    shared-resource capacity constraints (C_j, d_{k,j}) as DiscreteWideMarket
    and solves the capacity-constrained maximum-sum assignment at both
    bootstrapping and execution!
    """

    def __init__(
        self,
        env: ResourceCoupledMDP,
        lr: float = 0.35,
        init_q: float = 0.0,
        epsilon: float = 0.2,
        epsilon_decay: float = 0.99,
        min_epsilon: float = 0.01,
        constrained: bool = False,
    ):
        self.env = env
        self.gamma = env.gamma
        self.lr = float(lr)
        self.init_q = float(init_q)
        self.epsilon = float(epsilon)
        self.epsilon_decay = float(epsilon_decay)
        self.min_epsilon = float(min_epsilon)
        self.constrained = bool(constrained)
        self.qs: list[dict[tuple[Any, Any], float]] = [
            {} for _ in range(env.num_entities)
        ]

    def _get_q(self, k: int, u_k: Any, a_k: Any) -> float:
        return self.qs[k].get((u_k, a_k), self.init_q)

    def _constrained_argmax(
        self, state: tuple[Any, ...], rng: np.random.Generator
    ) -> tuple[tuple[Any, ...], float]:
        """Exact capacity-constrained max_{a: sum_k d_k <= C} sum_k Q_k(u_k, a_k)."""
        K = self.env.num_entities
        R = self.env.num_resources
        caps = self.env.resource_capacities(state)
        lists = [self.env.local_actions(k, state[k]) for k in range(K)]

        if not self.constrained or R == 0:
            joint = []
            tot = 0.0
            for k in range(K):
                vals = np.array([self._get_q(k, state[k], a) for a in lists[k]])
                m = float(np.max(vals))
                ties = np.where(vals >= m - 1e-12)[0]
                a_sel = lists[k][int(ties[int(rng.integers(len(ties)))])]
                joint.append(a_sel)
                tot += m
            return tuple(joint), tot

        # Exact search over resource-feasible joint actions (fast for K <= 4)
        best_val = -np.inf
        best_acts: list[tuple[Any, ...]] = []
        # Precompute local Q and demands
        loc_q = [[self._get_q(k, state[k], a) for a in lists[k]] for k in range(K)]
        loc_d = [
            [self.env.resource_demand(k, state[k], a) for a in lists[k]]
            for k in range(K)
        ]

        def dfs(k: int, rem_c: np.ndarray, cur_val: float, cur_a: list[Any]) -> None:
            nonlocal best_val, best_acts
            if k == K:
                if cur_val > best_val + 1e-12:
                    best_val = cur_val
                    best_acts = [tuple(cur_a)]
                elif abs(cur_val - best_val) <= 1e-12:
                    best_acts.append(tuple(cur_a))
                return
            for idx, a_k in enumerate(lists[k]):
                d_k = loc_d[k][idx]
                if np.all(d_k <= rem_c + 1e-9):
                    cur_a.append(a_k)
                    dfs(k + 1, rem_c - d_k, cur_val + loc_q[k][idx], cur_a)
                    cur_a.pop()

        dfs(0, caps.copy(), 0.0, [])
        chosen = best_acts[int(rng.integers(len(best_acts)))]
        return chosen, float(best_val)

    def run_episode(
        self, horizon: int, rng: np.random.Generator | None = None, train: bool = True
    ) -> dict[str, Any]:
        if rng is None:
            rng = np.random.default_rng()
        K = self.env.num_entities
        R = self.env.num_resources
        state = self.env.reset(rng)
        ep_rewards: list[float] = []
        eps = self.epsilon if train else 0.0

        for _ in range(horizon):
            if train and float(rng.random()) < eps:
                # Random feasible joint action
                rem = self.env.resource_capacities(state).copy()
                order = list(rng.permutation(K))
                joint_l = [None] * K
                for k in order:
                    acts_k = self.env.local_actions(k, state[k])
                    if self.constrained and R > 0:
                        feas = [
                            a
                            for a in acts_k
                            if np.all(self.env.resource_demand(k, state[k], a) <= rem + 1e-9)
                        ]
                        a_k = feas[int(rng.integers(len(feas)))] if feas else self.env.fallback_action(k, state[k])
                        rem = np.maximum(0.0, rem - self.env.resource_demand(k, state[k], a_k))
                    else:
                        a_k = acts_k[int(rng.integers(len(acts_k)))]
                    joint_l[k] = a_k
                joint = tuple(joint_l)
            else:
                joint, _ = self._constrained_argmax(state, rng)

            nxt, rews, done = self.env.step_entities(state, joint, rng=rng)
            r_tot = float(sum(rews))
            ep_rewards.append(r_tot)

            if train:
                q_tot_cur = sum(self._get_q(k, state[k], joint[k]) for k in range(K))
                if done:
                    target = r_tot
                else:
                    _, max_q_tot_nxt = self._constrained_argmax(nxt, rng)
                    target = r_tot + self.gamma * max_q_tot_nxt
                td_err = target - q_tot_cur
                step_delta = (self.lr / K) * td_err
                for k in range(K):
                    old = self._get_q(k, state[k], joint[k])
                    self.qs[k][(state[k], joint[k])] = old + step_delta

            state = nxt
            if done:
                break

        if train:
            self.epsilon = max(self.min_epsilon, self.epsilon * self.epsilon_decay)

        disc = float(sum((self.gamma**t) * r for t, r in enumerate(ep_rewards)))
        return {
            "rewards": ep_rewards,
            "total_reward": float(sum(ep_rewards)),
            "discounted_return": disc,
        }


class ConstrainedIQL(ValueDecompositionNetwork):
    """Exact ablation baseline: IQL with per-entity rewards AND identical capacity constraints.

    Receives the EXACT same structural prior knowledge as DiscreteWideMarket
    (entity factorization, per-entity local rewards r_k, and capacity-constrained
    joint argmax at execution), differing ONLY in bootstrapping with unpriced
    local max_a Q_k(u'_k, a) rather than Lagrangian price-adjusted resale p_ent[k].
    """

    def __init__(
        self,
        env: ResourceCoupledMDP,
        lr: float = 0.35,
        init_q: float = 0.0,
        epsilon: float = 0.15,
        epsilon_decay: float = 0.985,
        min_epsilon: float = 0.01,
    ):
        super().__init__(
            env=env,
            lr=lr,
            init_q=init_q,
            epsilon=epsilon,
            epsilon_decay=epsilon_decay,
            min_epsilon=min_epsilon,
            constrained=True,
        )

    def run_episode(
        self, horizon: int, rng: np.random.Generator | None = None, train: bool = True
    ) -> dict[str, Any]:
        if rng is None:
            rng = np.random.default_rng()
        K = self.env.num_entities
        R = self.env.num_resources
        state = self.env.reset(rng)
        ep_rewards: list[float] = []
        eps = self.epsilon if train else 0.0

        for _ in range(horizon):
            if train and float(rng.random()) < eps:
                rem = self.env.resource_capacities(state).copy()
                joint_l = [None] * K
                for k in rng.permutation(K):
                    acts_k = self.env.local_actions(k, state[k])
                    feas = [
                        a
                        for a in acts_k
                        if R == 0 or np.all(self.env.resource_demand(k, state[k], a) <= rem + 1e-9)
                    ]
                    a_k = feas[int(rng.integers(len(feas)))] if feas else self.env.fallback_action(k, state[k])
                    if R > 0:
                        rem = np.maximum(0.0, rem - self.env.resource_demand(k, state[k], a_k))
                    joint_l[k] = a_k
                joint = tuple(joint_l)
            else:
                joint, _ = self._constrained_argmax(state, rng)

            nxt, rews, done = self.env.step_entities(state, joint, rng=rng)
            ep_rewards.append(float(sum(rews)))

            if train:
                for k in range(K):
                    r_k = float(rews[k])
                    if done:
                        target = r_k
                    else:
                        nxt_acts = self.env.local_actions(k, nxt[k])
                        target = r_k + self.gamma * max(
                            self._get_q(k, nxt[k], a) for a in nxt_acts
                        )
                    old = self._get_q(k, state[k], joint[k])
                    self.qs[k][(state[k], joint[k])] = (1.0 - self.lr) * old + self.lr * target

            state = nxt
            if done:
                break

        if train:
            self.epsilon = max(self.min_epsilon, self.epsilon * self.epsilon_decay)

        disc = float(sum((self.gamma**t) * r for t, r in enumerate(ep_rewards)))
        return {
            "rewards": ep_rewards,
            "total_reward": float(sum(ep_rewards)),
            "discounted_return": disc,
        }


class DeepSequentialRLMarket:
    """Deep Market on ResourceCoupledMDP where 1 entity acts per step (O(K*A) agents)."""

    def __init__(
        self,
        env: ResourceCoupledMDP,
        all_local_action_ids: list[int],
        init_bid: float = 15.0,
        lr: float = 0.35,
    ):
        self.env = env
        self.gamma = env.gamma

        class _SeqEnvWrapper(ResourceCoupledMDP):
            def __init__(self, inner: ResourceCoupledMDP):
                super().__init__(inner.num_entities, inner.num_resources, inner.gamma)
                self._inner = inner

            def reset(self, rng=None):
                return self._inner.reset(rng)

            def local_actions(self, k, local_state):
                return self._inner.local_actions(k, local_state)

            def step(self, state, action, rng=None):
                k, a_k = action
                joint = tuple(
                    a_k if i == k else self._inner.fallback_action(i, state[i])
                    for i in range(self._inner.num_entities)
                )
                nxt, rews, done = self._inner.step_entities(state, joint, rng=rng)
                return nxt, float(sum(rews)), done

        self._wrapped = _SeqEnvWrapper(env)
        traders = []
        for k in range(env.num_entities):
            for a_k in all_local_action_ids:
                class _ApplicableSeqTrader(TabularAdaptiveDeepTrader):
                    def __init__(self, ent_k, act_val, **kw):
                        super().__init__(**kw)
                        self._ent_k = ent_k
                        self._act_val = act_val

                    def bid(self, observation, wealth):
                        if self._act_val not in env.local_actions(
                            self._ent_k, observation[self._ent_k]
                        ):
                            return -np.inf
                        return super().bid(observation, wealth)

                traders.append(
                    _ApplicableSeqTrader(
                        k,
                        a_k,
                        agent_id=f"DS_{k}_{a_k}",
                        action=(k, a_k),
                        initial_wealth=5000.0,
                        init_bid=init_bid * env.num_entities,
                        lr=lr,
                    )
                )
        self.market = DeepMarket(
            self._wrapped, traders, auction=FirstPriceAuction(), gamma=env.gamma
        )

    def run_episode(
        self, horizon: int, rng: np.random.Generator | None = None, episode_idx: int = 0
    ) -> dict[str, Any]:
        recs = self.market.run_episode(horizon=horizon, rng=rng, episode_idx=episode_idx)
        rews = [r.reward for r in recs]
        disc = float(sum((self.gamma**t) * r for t, r in enumerate(rews)))
        return {
            "rewards": rews,
            "total_reward": float(sum(rews)),
            "discounted_return": disc,
        }


class DeepJointRLMarket:
    """Deep Market on ResourceCoupledMDP with joint-action traders (O(A^K) agents)."""

    def __init__(
        self,
        env: ResourceCoupledMDP,
        all_local_action_ids: list[int],
        init_bid: float = 15.0,
        lr: float = 0.35,
    ):
        self.env = env
        self.gamma = env.gamma
        traders = []
        for idx, combo in enumerate(
            itertools.product(all_local_action_ids, repeat=env.num_entities)
        ):
            class _ApplicableJointTrader(TabularAdaptiveDeepTrader):
                def __init__(self, c_tuple, **kw):
                    super().__init__(**kw)
                    self._c = c_tuple

                def bid(self, observation, wealth):
                    for k_i, a_i in enumerate(self._c):
                        if a_i not in env.local_actions(k_i, observation[k_i]):
                            return -np.inf
                    return super().bid(observation, wealth)

            traders.append(
                _ApplicableJointTrader(
                    combo,
                    agent_id=f"DJ_{idx}",
                    action=combo,
                    initial_wealth=5000.0,
                    init_bid=init_bid * env.num_entities,
                    lr=lr,
                )
            )
        self.market = DeepMarket(
            env, traders, auction=FirstPriceAuction(), gamma=env.gamma
        )

    def run_episode(
        self, horizon: int, rng: np.random.Generator | None = None, episode_idx: int = 0
    ) -> dict[str, Any]:
        recs = self.market.run_episode(horizon=horizon, rng=rng, episode_idx=episode_idx)
        rews = [r.reward for r in recs]
        disc = float(sum((self.gamma**t) * r for t, r in enumerate(rews)))
        return {
            "rewards": rews,
            "total_reward": float(sum(rews)),
            "discounted_return": disc,
        }
