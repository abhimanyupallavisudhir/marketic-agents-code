"""Wide Market algorithms for Factored Resource MDPs and Pooled-Quality POMDPs.

Implements:
- WideTrader & RecipeTrader (linear / Leontief specialist agents, with optional online
  price-adaptive valuation or fixed/overbidding program valuations)
- WideMarket (for FactoredResourceMDP using exact Quasilinear Fisher clearing)
- POMDPWideMarket (for PooledQualityPOMDP with exact pro-rata hidden-quality allocation)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence
import numpy as np

from .clearing import (
    AgentBid,
    QuasilinearFisherClearing,
    WideMarketClearingResult,
)
from .mdp import FactoredResourceMDP, PooledQualityPOMDP, Recipe


class WideTrader:
    """Base sub-agent in a Wide Market."""

    def __init__(self, agent_id: str, initial_wealth: float = 1.0):
        self.agent_id = agent_id
        self.initial_wealth = float(initial_wealth)

    def submit_bid(self, wealth: float, prev_prices: np.ndarray) -> AgentBid:
        raise NotImplementedError

    def act(self, allocated_bundle: np.ndarray, rng: np.random.Generator | None = None) -> Any:
        raise NotImplementedError

    def observe_market(
        self,
        prices: np.ndarray,
        allocated_bundle: np.ndarray,
        reward: float,
        produced_obs: np.ndarray,
        supply: np.ndarray | None = None,
    ) -> None:
        pass


class RecipeTrader(WideTrader):
    """Specialist program trader executing a single constant-returns Recipe.

    Valuation modes:
    - ``fixed_value``: fixed per-batch valuation c_alpha (e.g. for truthful or overbidding
      program traders in static/single-stage or consumer-priced economies).
    - ``price_adaptive``: estimates batch continuation value as
        c_alpha = recipe.reward + gamma * (price_estimate . recipe.outputs)
      where ``price_estimate`` tracks prevailing market prices via exponential moving average.
    """

    def __init__(
        self,
        agent_id: str,
        recipe: Recipe,
        initial_wealth: float = 1.0,
        fixed_value: float | None = None,
        gamma: float = 0.95,
        price_lr: float = 0.5,
        init_price_est: np.ndarray | None = None,
        bid_multiplier: float = 1.0,
    ):
        super().__init__(agent_id=agent_id, initial_wealth=initial_wealth)
        self.recipe = recipe
        self.fixed_value = fixed_value
        self.gamma = float(gamma)
        self.price_lr = float(price_lr)
        self.bid_multiplier = float(bid_multiplier)
        self.price_est = (
            np.zeros(recipe.num_goods, dtype=float)
            if init_price_est is None
            else np.asarray(init_price_est, dtype=float).copy()
        )

    def current_batch_value(self, prev_prices: np.ndarray) -> float:
        if self.fixed_value is not None:
            return max(0.0, float(self.fixed_value))
        # Continuation value: immediate reward + discounted expected resale value of output
        val = self.recipe.reward + self.gamma * float(
            np.dot(self.price_est, self.recipe.outputs)
        )
        return max(0.0, val * self.bid_multiplier)

    def submit_bid(self, wealth: float, prev_prices: np.ndarray) -> AgentBid:
        c_val = self.current_batch_value(prev_prices)
        return AgentBid(
            agent_id=self.agent_id,
            budget=max(0.0, float(wealth)),
            inputs=self.recipe.inputs.reshape(1, -1),
            values=np.array([c_val], dtype=float),
        )

    def act(
        self, allocated_bundle: np.ndarray, rng: np.random.Generator | None = None
    ) -> Recipe | None:
        if np.all(allocated_bundle <= 1e-15):
            return None
        return self.recipe

    def observe_market(
        self,
        prices: np.ndarray,
        allocated_bundle: np.ndarray,
        reward: float,
        produced_obs: np.ndarray,
        supply: np.ndarray | None = None,
    ) -> None:
        self.price_est = (1.0 - self.price_lr) * self.price_est + self.price_lr * prices


@dataclass
class WideStepRecord:
    t: int
    supply: np.ndarray
    prices: np.ndarray
    allocations: dict[str, np.ndarray]
    rewards: dict[str, float]
    total_reward: float
    wealths: dict[str, float]


class WideMarket:
    """Wide Market on a FactoredResourceMDP using Quasilinear Fisher clearing.

    Tracks explicit private holdings e_t[alpha] in R_{>=0}^d and cash wealths w_t[alpha] >= 0.
    At step t:
    1. Aggregate supply is s_t = sum_alpha e_t[alpha] + exogenous_supply_t.
    2. Quasilinear Fisher market clears (s_t, {v_alpha}, {w_t[alpha]}) -> (p_t, {q_t[alpha]}).
    3. Sellers receive gamma * p_t . e_t[alpha]; buyers pay p_t . q_t[alpha].
    4. Each agent executes its local action on q_t[alpha], producing next holding
       e_{t+1}[alpha] and collecting local reward r_t[alpha].
    """

    def __init__(
        self,
        env: FactoredResourceMDP,
        traders: Sequence[WideTrader],
        clearing: QuasilinearFisherClearing | None = None,
        gamma: float | None = None,
        simultaneous_settlement: bool = True,
    ):
        self.env = env
        self.clearing = (
            clearing if clearing is not None else QuasilinearFisherClearing()
        )
        self.gamma = env.gamma if gamma is None else float(gamma)
        self.simultaneous_settlement = bool(simultaneous_settlement)

        self.traders: dict[str, WideTrader] = {tr.agent_id: tr for tr in traders}
        self.wealths: dict[str, float] = {
            tr.agent_id: float(tr.initial_wealth) for tr in traders
        }
        self.holdings: dict[str, np.ndarray] = {
            tr.agent_id: np.zeros(env.num_goods, dtype=float) for tr in traders
        }
        self.prev_prices = np.zeros(env.num_goods, dtype=float)
        self.principal_wealth: float = 0.0
        self.tax_collected: float = 0.0
        self.history: list[WideStepRecord] = []

    def _clear_step(
        self, total_supply: np.ndarray, obs_holdings: dict[str, np.ndarray]
    ) -> WideMarketClearingResult:
        if not self.simultaneous_settlement:
            bids = [
                tr.submit_bid(self.wealths[aid], self.prev_prices)
                for aid, tr in self.traders.items()
            ]
            return self.clearing.clear(total_supply, bids)

        # Simultaneous Arrow-Debreu settlement: budget_a = w_a + gamma * p . e_a
        p_est = self.prev_prices.copy()
        res: WideMarketClearingResult | None = None
        for _ in range(12):
            bids = [
                tr.submit_bid(
                    max(0.0, self.wealths[aid] + self.gamma * float(np.dot(p_est, obs_holdings[aid]))),
                    self.prev_prices,
                )
                for aid, tr in self.traders.items()
            ]
            res = self.clearing.clear(total_supply, bids)
            if np.max(np.abs(res.prices - p_est)) <= 1e-8 * (1.0 + np.max(res.prices)):
                break
            p_est = 0.5 * p_est + 0.5 * res.prices
        assert res is not None
        return res

    def reset_holdings(self) -> None:
        for aid in self.holdings:
            self.holdings[aid] = np.zeros(self.env.num_goods, dtype=float)

    def run_episode(
        self,
        horizon: int,
        initial_supply: np.ndarray | None = None,
        per_step_inflow: np.ndarray | None = None,
        rng: np.random.Generator | None = None,
        reset_holdings: bool = True,
    ) -> list[WideStepRecord]:
        if rng is None:
            rng = np.random.default_rng()
        if reset_holdings:
            self.reset_holdings()

        exog = (
            self.env.exogenous_inflow
            if per_step_inflow is None
            else np.asarray(per_step_inflow, dtype=float)
        )
        init_s = (
            np.zeros(self.env.num_goods, dtype=float)
            if initial_supply is None
            else np.asarray(initial_supply, dtype=float)
        )

        ep_records: list[WideStepRecord] = []
        for t in range(horizon):
            inflow_t = init_s + exog if t == 0 else exog.copy()
            agent_supply = sum(
                self.holdings.values(),
                np.zeros(self.env.num_goods, dtype=float),
            )
            total_supply = agent_supply + inflow_t

            res: WideMarketClearingResult = self._clear_step(total_supply, self.holdings)
            p = res.prices

            # Settle cash: sellers get gamma * p . e_t[alpha], buyers pay p . q_t[alpha]
            self.principal_wealth += float(np.dot(p, inflow_t))
            for aid in self.traders:
                sale_gross = float(np.dot(p, self.holdings[aid]))
                sale_net = self.gamma * sale_gross
                self.tax_collected += (1.0 - self.gamma) * sale_gross
                spend = float(np.dot(p, res.allocations[aid]))
                self.wealths[aid] = self.wealths[aid] + sale_net - spend

            # Parallel local production
            new_holdings: dict[str, np.ndarray] = {}
            step_rewards: dict[str, float] = {}
            for aid, tr in self.traders.items():
                q_a = res.allocations[aid]
                action = tr.act(q_a, rng=rng)
                out_bundle, rew = self.env.local_step(q_a, action, rng=rng)
                new_holdings[aid] = out_bundle
                step_rewards[aid] = float(rew)
                self.wealths[aid] += float(rew)
                tr.observe_market(p, q_a, float(rew), out_bundle, supply=total_supply)

            self.holdings = new_holdings
            self.prev_prices = p.copy()
            total_rew = float(sum(step_rewards.values()))

            rec = WideStepRecord(
                t=t,
                supply=total_supply.copy(),
                prices=p.copy(),
                allocations={k: v.copy() for k, v in res.allocations.items()},
                rewards=step_rewards,
                total_reward=total_rew,
                wealths=dict(self.wealths),
            )
            ep_records.append(rec)
            self.history.append(rec)

        return ep_records


class POMDPWideMarket:
    """Wide Market on a PooledQualityPOMDP.

    Market clears on observable supply omega_t = pi(s_t) in R_{>=0}^G.
    Hidden goods s_t in R_{>=0}^{G x H} are allocated pro-rata to buyers,
    preserving exact observation consistency pi(s'[alpha]) = q[alpha] and
    mass conservation sum_alpha s'[alpha] <= s_t.
    """

    def __init__(
        self,
        env: PooledQualityPOMDP,
        traders: Sequence[WideTrader],
        clearing: QuasilinearFisherClearing | None = None,
        gamma: float | None = None,
        simultaneous_settlement: bool = True,
    ):
        self.env = env
        self.clearing = (
            clearing if clearing is not None else QuasilinearFisherClearing()
        )
        self.gamma = env.gamma if gamma is None else float(gamma)
        self.simultaneous_settlement = bool(simultaneous_settlement)

        self.traders: dict[str, WideTrader] = {tr.agent_id: tr for tr in traders}
        self.wealths: dict[str, float] = {
            tr.agent_id: float(tr.initial_wealth) for tr in traders
        }
        self.hidden_holdings: dict[str, np.ndarray] = {
            tr.agent_id: np.zeros((env.num_goods, env.num_qualities), dtype=float)
            for tr in traders
        }
        self.prev_prices = np.zeros(env.num_goods, dtype=float)
        self.principal_wealth: float = 0.0
        self.tax_collected: float = 0.0
        self.history: list[WideStepRecord] = []

    def _clear_step(
        self, obs_supply: np.ndarray, obs_holdings: dict[str, np.ndarray]
    ) -> WideMarketClearingResult:
        if not self.simultaneous_settlement:
            bids = [
                tr.submit_bid(self.wealths[aid], self.prev_prices)
                for aid, tr in self.traders.items()
            ]
            return self.clearing.clear(obs_supply, bids)

        p_est = self.prev_prices.copy()
        res: WideMarketClearingResult | None = None
        for _ in range(12):
            bids = [
                tr.submit_bid(
                    max(0.0, self.wealths[aid] + self.gamma * float(np.dot(p_est, obs_holdings[aid]))),
                    self.prev_prices,
                )
                for aid, tr in self.traders.items()
            ]
            res = self.clearing.clear(obs_supply, bids)
            if np.max(np.abs(res.prices - p_est)) <= 1e-8 * (1.0 + np.max(res.prices)):
                break
            p_est = 0.5 * p_est + 0.5 * res.prices
        assert res is not None
        return res

    def reset_holdings(self) -> None:
        for aid in self.hidden_holdings:
            self.hidden_holdings[aid] = np.zeros(
                (self.env.num_goods, self.env.num_qualities), dtype=float
            )

    def run_episode(
        self,
        horizon: int,
        initial_hidden_supply: np.ndarray | None = None,
        per_step_hidden_inflow: np.ndarray | None = None,
        rng: np.random.Generator | None = None,
        reset_holdings: bool = True,
    ) -> list[WideStepRecord]:
        if rng is None:
            rng = np.random.default_rng()
        if reset_holdings:
            self.reset_holdings()

        exog = (
            self.env.exogenous_inflow
            if per_step_hidden_inflow is None
            else np.asarray(per_step_hidden_inflow, dtype=float)
        )
        init_h = (
            np.zeros((self.env.num_goods, self.env.num_qualities), dtype=float)
            if initial_hidden_supply is None
            else np.asarray(initial_hidden_supply, dtype=float)
        )

        ep_records: list[WideStepRecord] = []
        for t in range(horizon):
            inflow_h = init_h + exog if t == 0 else exog.copy()
            agent_h = sum(
                self.hidden_holdings.values(),
                np.zeros((self.env.num_goods, self.env.num_qualities), dtype=float),
            )
            total_hidden = agent_h + inflow_h
            obs_supply = self.env.observe(total_hidden)

            obs_holdings = {
                aid: self.env.observe(self.hidden_holdings[aid]) for aid in self.traders
            }
            res = self._clear_step(obs_supply, obs_holdings)
            p = res.prices

            # Settle cash on observable holdings pi(e_t[alpha])
            self.principal_wealth += float(np.dot(p, self.env.observe(inflow_h)))
            for aid in self.traders:
                obs_e = self.env.observe(self.hidden_holdings[aid])
                sale_gross = float(np.dot(p, obs_e))
                self.tax_collected += (1.0 - self.gamma) * sale_gross
                spend = float(np.dot(p, res.allocations[aid]))
                self.wealths[aid] = self.wealths[aid] + self.gamma * sale_gross - spend

            # Pro-rata hidden-quality property transfer
            hidden_allocs = self.env.pro_rata_allocate(total_hidden, res.allocations)

            # Parallel local POMDP transitions (actions depend ONLY on observable bundle!)
            new_hidden: dict[str, np.ndarray] = {}
            step_rewards: dict[str, float] = {}
            for aid, tr in self.traders.items():
                q_obs = res.allocations[aid]
                action = tr.act(q_obs, rng=rng)
                out_h, rew = self.env.local_step(hidden_allocs[aid], action, rng=rng)
                new_hidden[aid] = out_h
                step_rewards[aid] = float(rew)
                self.wealths[aid] += float(rew)
                tr.observe_market(p, q_obs, float(rew), self.env.observe(out_h), supply=obs_supply)

            self.hidden_holdings = new_hidden
            self.prev_prices = p.copy()
            total_rew = float(sum(step_rewards.values()))

            rec = WideStepRecord(
                t=t,
                supply=obs_supply.copy(),
                prices=p.copy(),
                allocations={k: v.copy() for k, v in res.allocations.items()},
                rewards=step_rewards,
                total_reward=total_rew,
                wealths=dict(self.wealths),
            )
            ep_records.append(rec)
            self.history.append(rec)

        return ep_records
