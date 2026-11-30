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
