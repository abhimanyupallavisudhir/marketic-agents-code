"""Deep Market algorithm and exact reductions of classical program markets.

Implements:
- DeepTrader (base agent interface)
- DeepMarket (unified deep market with configurable auction and discount/holding tax gamma)
- Exact reductions:
  * SchmidhuberBucketBrigade (first-price, gamma=1 strict credit conservation)
  * HayekMachine (Baum 1999: condition-action rules, first-price, holding tax, birth/death)
  * ChangVickreyMarket (Chang et al. 2020: Vickrey second-price auction, discounted resale)
  * BRIAMarket (Oesterheld et al. 2023: episodic 1-step contextual decision market)
  * LCSMarket (Holland 1985: strength-proportional bidding)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Sequence
import numpy as np

from .clearing import AuctionResult, FirstPriceAuction, SingleUnitAuction, VickreyAuction
from .mdp import POMDP


class DeepTrader:
    """Base sub-agent in a Deep Market: maps observation -> (action, bid)."""

    def __init__(self, agent_id: str, initial_wealth: float = 1.0):
        self.agent_id = agent_id
        self.initial_wealth = float(initial_wealth)

    def bid(self, observation: Any, wealth: float) -> float:
        """Return willingness to pay for the current state (-inf to abstain)."""
        raise NotImplementedError

    def act(self, observation: Any, rng: np.random.Generator | None = None) -> Any:
        """Return an action to execute upon winning the auction."""
        raise NotImplementedError

    def observe_outcome(
        self,
        observation: Any,
        price_paid: float,
        reward: float,
        resale_received: float,
        next_observation: Any,
    ) -> None:
        """Optional hook for adaptive traders (e.g. Chang et al. Q-learning bidders)."""
        pass


class FixedPolicyDeepTrader(DeepTrader):
    """Stateless program trader with fixed bid function and fixed action policy."""

    def __init__(
        self,
        agent_id: str,
        action_fn: Callable[[Any], Any],
        bid_fn: Callable[[Any], float],
        initial_wealth: float = 1.0,
    ):
        super().__init__(agent_id=agent_id, initial_wealth=initial_wealth)
        self._action_fn = action_fn
        self._bid_fn = bid_fn

    def bid(self, observation: Any, wealth: float) -> float:
        return float(self._bid_fn(observation))

    def act(self, observation: Any, rng: np.random.Generator | None = None) -> Any:
        return self._action_fn(observation)


class TabularAdaptiveDeepTrader(DeepTrader):
    """Tabular TD/EMA bidding trader for a fixed local action (Chang et al. style).

    Maintains an online estimate Q(s) of (reward + gamma * next_price) and bids Q(s)
    (with optional optimistic initialization or epsilon exploration).
    """

    def __init__(
        self,
        agent_id: str,
        action: Any,
        initial_wealth: float = 10.0,
        init_bid: float = 1.0,
        lr: float = 0.2,
        applicable_states: set[Any] | None = None,
        state_key_fn: Callable[[Any], Any] | None = None,
    ):
        super().__init__(agent_id=agent_id, initial_wealth=initial_wealth)
        self.action = action
        self.init_bid = float(init_bid)
        self.lr = float(lr)
        self.applicable_states = applicable_states
        self.state_key_fn = state_key_fn or (lambda o: o)
        self.q_table: dict[Any, float] = {}

    def bid(self, observation: Any, wealth: float) -> float:
        key = self.state_key_fn(observation)
        if self.applicable_states is not None and key not in self.applicable_states:
            return -np.inf
        return self.q_table.get(key, self.init_bid)

    def act(self, observation: Any, rng: np.random.Generator | None = None) -> Any:
        return self.action

    def observe_outcome(
        self,
        observation: Any,
        price_paid: float,
        reward: float,
        resale_received: float,
        next_observation: Any,
    ) -> None:
        key = self.state_key_fn(observation)
        target = reward + resale_received
        old = self.q_table.get(key, self.init_bid)
        self.q_table[key] = (1.0 - self.lr) * old + self.lr * target


class LCSClassifierTrader(DeepTrader):
    """Holland LCS classifier: bids c_bid * specificity * wealth when condition matches."""

    def __init__(
        self,
        agent_id: str,
        condition_fn: Callable[[Any], bool],
        action: Any,
        specificity: float = 1.0,
        bid_coeff: float = 0.1,
        initial_wealth: float = 1.0,
    ):
        super().__init__(agent_id=agent_id, initial_wealth=initial_wealth)
        self.condition_fn = condition_fn
        self.action = action
        self.specificity = float(specificity)
        self.bid_coeff = float(bid_coeff)

    def bid(self, observation: Any, wealth: float) -> float:
        if not self.condition_fn(observation):
            return -np.inf
        return self.bid_coeff * self.specificity * max(0.0, wealth)

    def act(self, observation: Any, rng: np.random.Generator | None = None) -> Any:
        return self.action


@dataclass
class DeepStepRecord:
    t: int
    observation: Any
    winner_id: str | None
    price: float
    action: Any
    reward: float
    done: bool
    wealths: dict[str, float]


class DeepMarket:
    """Unified Deep Market architecture for POMDPs and MDPs.

    At step t:
    1. Each agent alpha submits bid alpha_b(obs_t), capped by w[alpha].
    2. Auction selects winner alpha^*_t and clearing price p_t.
    3. Previous owner alpha^*_{t-1} receives discounted resale gamma * p_t.
    4. Winner alpha^*_t pays p_t, executes x_t = hat{alpha}^*_t(obs_t), and
       receives external reward r_t.
    Net single-step profit of alpha^*_t is: r_t + gamma * p_{t+1} - p_t.
    """

    def __init__(
        self,
        env: POMDP,
        traders: Sequence[DeepTrader],
        auction: SingleUnitAuction | None = None,
        gamma: float | None = None,
        prune_threshold: float | None = None,
        spawner: Callable[[int, "DeepMarket"], Sequence[DeepTrader]] | None = None,
    ):
        self.env = env
        self.auction = auction if auction is not None else FirstPriceAuction()
        self.gamma = env.gamma if gamma is None else float(gamma)
        self.prune_threshold = prune_threshold
        self.spawner = spawner

        self.traders: dict[str, DeepTrader] = {}
        self.wealths: dict[str, float] = {}
        for tr in traders:
            self.add_trader(tr)

        self.principal_wealth: float = 0.0
        self.tax_collected: float = 0.0
        self.history: list[DeepStepRecord] = []

    def add_trader(self, trader: DeepTrader) -> None:
        self.traders[trader.agent_id] = trader
        self.wealths[trader.agent_id] = float(trader.initial_wealth)

    def run_episode(
        self,
        horizon: int,
        rng: np.random.Generator | None = None,
        initial_state: Any = None,
        episode_idx: int = 0,
    ) -> list[DeepStepRecord]:
        if rng is None:
            rng = np.random.default_rng()

        state = self.env.reset(rng) if initial_state is None else initial_state
        prev_owner_id: str | None = None
        prev_obs: Any = None
        prev_price: float = 0.0
        prev_reward: float = 0.0

        ep_records: list[DeepStepRecord] = []

        for t in range(horizon):
            if self.spawner is not None:
                for new_tr in self.spawner(episode_idx * horizon + t, self):
                    if new_tr.agent_id not in self.traders:
                        self.add_trader(new_tr)

            obs = self.env.observe(state, rng)
            bids = {
                aid: tr.bid(obs, self.wealths[aid]) for aid, tr in self.traders.items()
            }
            res: AuctionResult = self.auction.clear(bids, self.wealths, rng=rng)
            winner_id = res.winner_id
            price = res.price

            # Settle previous owner's resale receipt: gamma * price
            resale_to_prev = self.gamma * price
            if prev_owner_id is not None:
                if prev_owner_id in self.wealths:
                    self.wealths[prev_owner_id] += resale_to_prev
                    self.traders[prev_owner_id].observe_outcome(
                        observation=prev_obs,
                        price_paid=prev_price,
                        reward=prev_reward,
                        resale_received=resale_to_prev,
                        next_observation=obs,
                    )
                self.tax_collected += (1.0 - self.gamma) * price
            else:
                # Step 0: initial owner is the principal/environment
                self.principal_wealth += price

            if winner_id is None:
                ep_records.append(
                    DeepStepRecord(
                        t=t,
                        observation=obs,
                        winner_id=None,
                        price=0.0,
                        action=None,
                        reward=0.0,
                        done=True,
                        wealths=dict(self.wealths),
                    )
                )
                break

            # Winner pays clearing price
            self.wealths[winner_id] -= price

            # Winner acts and receives reward
            action = self.traders[winner_id].act(obs, rng=rng)
            next_state, reward, done = self.env.step(state, action, rng=rng)
            self.wealths[winner_id] += reward

            rec = DeepStepRecord(
                t=t,
                observation=obs,
                winner_id=winner_id,
                price=price,
                action=action,
                reward=reward,
                done=done,
                wealths=dict(self.wealths),
            )
            ep_records.append(rec)
            self.history.append(rec)

            # Prune bankrupt agents if configured (except current owner until resale settles)
            if self.prune_threshold is not None:
                to_prune = [
                    aid
                    for aid, w in self.wealths.items()
                    if aid != winner_id and w <= self.prune_threshold
                ]
                for aid in to_prune:
                    del self.wealths[aid]
                    del self.traders[aid]

            prev_owner_id = winner_id
            prev_obs = obs
            prev_price = price
            prev_reward = reward
            state = next_state

            if done:
                # Terminal state has resale price 0
                self.traders[winner_id].observe_outcome(
                    observation=obs,
                    price_paid=price,
                    reward=reward,
                    resale_received=0.0,
                    next_observation=None,
                )
                break
        else:
            # Horizon end: terminal resale value is 0
            if prev_owner_id is not None and prev_owner_id in self.traders:
                self.traders[prev_owner_id].observe_outcome(
                    observation=prev_obs,
                    price_paid=prev_price,
                    reward=prev_reward,
                    resale_received=0.0,
                    next_observation=None,
                )

        return ep_records


# ---------------------------------------------------------------------------
# Named specializations (exact reductions of existing program markets)
# ---------------------------------------------------------------------------


def make_schmidhuber_market(
    env: POMDP, traders: Sequence[DeepTrader]
) -> DeepMarket:
    """Schmidhuber (1987, 1989): first-price auction with exact credit conservation (gamma=1)."""
    return DeepMarket(env=env, traders=traders, auction=FirstPriceAuction(), gamma=1.0)


def make_hayek_machine(
    env: POMDP,
    traders: Sequence[DeepTrader],
    rent_rate: float = 0.05,
    prune_threshold: float = 1e-6,
    spawner: Callable[[int, DeepMarket], Sequence[DeepTrader]] | None = None,
) -> DeepMarket:
    """Baum's Hayek Machine (1999): first-price auction, holding tax tau=rent_rate, birth/death."""
    return DeepMarket(
        env=env,
        traders=traders,
        auction=FirstPriceAuction(),
        gamma=1.0 - rent_rate,
        prune_threshold=prune_threshold,
        spawner=spawner,
    )


def make_chang_vickrey_market(
    env: POMDP, traders: Sequence[DeepTrader], gamma: float | None = None
) -> DeepMarket:
    """Chang et al. (2020): Vickrey (second-price) auction with discounted resale gamma."""
    return DeepMarket(env=env, traders=traders, auction=VickreyAuction(), gamma=gamma)


def make_bria_market(
    env: POMDP, traders: Sequence[DeepTrader]
) -> DeepMarket:
    """Oesterheld et al. (2023) BRIA: 1-step episodic first-price market over program traders."""
    return DeepMarket(env=env, traders=traders, auction=FirstPriceAuction(), gamma=1.0)


def make_lcs_market(
    env: POMDP, traders: Sequence[LCSClassifierTrader], tax_rate: float = 0.02
) -> DeepMarket:
    """Holland (1985) single-winner LCS Bucket Brigade with strength-proportional bidding."""
    return DeepMarket(
        env=env,
        traders=traders,
        auction=FirstPriceAuction(),
        gamma=1.0 - tax_rate,
    )
