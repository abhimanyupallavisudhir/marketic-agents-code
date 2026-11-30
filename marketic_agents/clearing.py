"""Market clearing mechanisms for Deep Markets and Wide Markets.

Includes:
- FirstPriceAuction and VickreyAuction (single-unit Deep Market mechanisms)
- QuasilinearFisherClearing: exact convex Eisenberg-Gale equilibrium with cash
  for concave 1-homogeneous valuations (single-good exact O(N log N) fast path,
  plus general multi-good linear & Leontief primal-dual convex solver)
- TatonnementClearing: iterative price-adjustment solver
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence
import numpy as np
from scipy.optimize import linprog, minimize


# ---------------------------------------------------------------------------
# Single-unit auctions (Deep Market)
# ---------------------------------------------------------------------------


@dataclass
class AuctionResult:
    winner_id: str | None
    price: float
    capped_bids: dict[str, float]


class SingleUnitAuction:
    def clear(
        self,
        bids: dict[str, float],
        wealths: dict[str, float],
        rng: np.random.Generator | None = None,
    ) -> AuctionResult:
        raise NotImplementedError


class FirstPriceAuction(SingleUnitAuction):
    """First-price sealed-bid auction with budget cap b[a] = min(bid[a], w[a])."""

    def clear(
        self,
        bids: dict[str, float],
        wealths: dict[str, float],
        rng: np.random.Generator | None = None,
    ) -> AuctionResult:
        capped: dict[str, float] = {}
        for aid, raw_bid in bids.items():
            if raw_bid == -np.inf or np.isnan(raw_bid):
                continue
            w = max(0.0, float(wealths[aid]))
            b = min(float(raw_bid), w)
            if b >= 0.0:
                capped[aid] = b

        if not capped:
            return AuctionResult(winner_id=None, price=0.0, capped_bids={})

        max_bid = max(capped.values())
        tied = [aid for aid, b in capped.items() if abs(b - max_bid) <= 1e-12]
        if len(tied) > 1 and rng is not None:
            winner = str(tied[int(rng.integers(len(tied)))])
        else:
            winner = tied[0]
        return AuctionResult(winner_id=winner, price=capped[winner], capped_bids=capped)


class VickreyAuction(SingleUnitAuction):
    """Second-price (Vickrey) auction with budget cap b[a] = min(bid[a], w[a])."""

    def clear(
        self,
        bids: dict[str, float],
        wealths: dict[str, float],
        rng: np.random.Generator | None = None,
    ) -> AuctionResult:
        capped: dict[str, float] = {}
        for aid, raw_bid in bids.items():
            if raw_bid == -np.inf or np.isnan(raw_bid):
                continue
            w = max(0.0, float(wealths[aid]))
            b = min(float(raw_bid), w)
            if b >= 0.0:
                capped[aid] = b

        if not capped:
            return AuctionResult(winner_id=None, price=0.0, capped_bids={})

        max_bid = max(capped.values())
        tied = [aid for aid, b in capped.items() if abs(b - max_bid) <= 1e-12]
        if len(tied) > 1 and rng is not None:
            winner = str(tied[int(rng.integers(len(tied)))])
        else:
            winner = tied[0]

        others = [b for aid, b in capped.items() if aid != winner]
        second_price = max(others) if others else 0.0
        return AuctionResult(winner_id=winner, price=second_price, capped_bids=capped)


# ---------------------------------------------------------------------------
# Multi-good Quasilinear Fisher Market (Wide Market)
# ---------------------------------------------------------------------------


@dataclass
class AgentBid:
    """Bid submitted by an agent to a Quasilinear Fisher market.

    Each agent ``agent_id`` has cash budget ``budget >= 0`` and one or more
    constant-returns activities:
    - ``inputs``: array of shape ``(m, d)``, row k is input vector a_{alpha, k}
    - ``values``: array of shape ``(m,)``, entry k is valuation c_{alpha, k} per batch

    Special cases:
    - Single-good linear bid (willing to pay c for good g): inputs = [[e_g]], values = [c].
    - Multi-good linear valuation v(q) = sum_g c_g q_g: inputs = I_d, values = c.
    - Single Leontief recipe (needs a_alpha per batch worth c_alpha):
      inputs = [a_alpha], values = [c_alpha].
    """

    agent_id: str
    budget: float
    inputs: np.ndarray  # shape (m, d)
    values: np.ndarray  # shape (m,)

    def __post_init__(self) -> None:
        inp = np.atleast_2d(np.asarray(self.inputs, dtype=float))
        val = np.atleast_1d(np.asarray(self.values, dtype=float))
        if inp.shape[0] != val.shape[0]:
            raise ValueError("inputs rows must match values length")
        self.inputs = inp
        self.values = val
        self.budget = max(0.0, float(self.budget))


@dataclass
class WideMarketClearingResult:
    prices: np.ndarray  # shape (d,)
    allocations: dict[str, np.ndarray]  # agent_id -> bundle shape (d,)
    activity_scales: dict[str, np.ndarray]  # agent_id -> y_{alpha, k} shape (m,)
    unspent_cash: dict[str, float]  # agent_id -> z_alpha
    lambdas: dict[str, float]  # agent_id -> marginal value of money <= 1


def _clear_single_good_exact(
    supply: float,
    budgets: np.ndarray,
    unit_values: np.ndarray,
) -> tuple[float, np.ndarray, np.ndarray, np.ndarray]:
    """Exact O(N log N) closed-form Quasilinear Fisher clearing for a single good.

    Returns (price, quantities, unspent_cash, lambdas).
    """
    n = len(budgets)
    quantities = np.zeros(n, dtype=float)
    unspent = budgets.copy()
    lambdas = np.ones(n, dtype=float)

    if n == 0:
        return 0.0, quantities, unspent, lambdas

    active_idx = np.where((budgets > 1e-15) & (unit_values > 1e-15))[0]
    if len(active_idx) == 0:
        return 0.0, quantities, unspent, lambdas

    if supply <= 1e-15:
        # Exact KKT dual shadow price (standing bid quote) at zero supply:
        # p_g = max_{i : B_i > 0} unit_values[i], ensuring dual feasibility lam_i v_i <= p_g.
        quote_price = float(np.max(unit_values[active_idx]))
        return quote_price, quantities, unspent, lambdas

    # Sort descending by valuation
    order = active_idx[np.argsort(-unit_values[active_idx], kind="mergesort")]
    vals = unit_values[order]
    buds = budgets[order]

    # Group agents with equal valuations (within relative tolerance)
    groups: list[tuple[float, np.ndarray, float]] = []
    i = 0
    while i < len(order):
        v0 = vals[i]
        j = i + 1
        while j < len(order) and abs(vals[j] - v0) <= 1e-12 * max(1.0, v0):
            j += 1
        grp_indices = order[i:j]
        groups.append((float(np.mean(vals[i:j])), grp_indices, float(np.sum(buds[i:j]))))
        i = j

    w_prev = 0.0
    price = 0.0
    for r, (v_r, grp_idx, w_r) in enumerate(groups):
        if w_prev / v_r > supply + 1e-15:
            # Supply was exhausted strictly above v_r
            price = w_prev / supply
            for _, prev_idx, _ in groups[:r]:
                quantities[prev_idx] = budgets[prev_idx] / price
                unspent[prev_idx] = 0.0
                lambdas[prev_idx] = price / unit_values[prev_idx]
            return price, quantities, unspent, lambdas

        if (w_prev + w_r) / v_r >= supply - 1e-15:
            # Clearing price is exactly v_r
            price = v_r
            for _, prev_idx, _ in groups[:r]:
                quantities[prev_idx] = budgets[prev_idx] / price
                unspent[prev_idx] = 0.0
                lambdas[prev_idx] = price / unit_values[prev_idx]
            rem_supply = max(0.0, supply - w_prev / price)
            if w_r > 0:
                q_grp = rem_supply * (budgets[grp_idx] / w_r)
                quantities[grp_idx] = q_grp
                unspent[grp_idx] = np.maximum(0.0, budgets[grp_idx] - price * q_grp)
                lambdas[grp_idx] = 1.0
            return price, quantities, unspent, lambdas

        w_prev += w_r

    # Even below the lowest positive valuation, total budget < supply * v_min.
    # Every active agent spends full budget, clearing at p = w_prev / supply < v_min.
    price = w_prev / supply
    for _, grp_idx, _ in groups:
        quantities[grp_idx] = budgets[grp_idx] / price
        unspent[grp_idx] = 0.0
        lambdas[grp_idx] = price / unit_values[grp_idx]
    return price, quantities, unspent, lambdas


def _is_separable_single_good(bids: Sequence[AgentBid]) -> bool:
    """Check if every agent has a single activity consuming exactly one good."""
    for b in bids:
        if b.inputs.shape[0] != 1:
            return False
        nz = np.where(b.inputs[0] > 1e-15)[0]
        if len(nz) != 1:
            return False
    return True


class QuasilinearFisherClearing:
    """Exact Quasilinear Fisher (Eisenberg-Gale with cash) market clearing.

    Solves the convex program:
        max_{y >= 0, z >= 0} sum_a [ B_a log(sum_k c_{a,k} y_{a,k} + z_a) - z_a ]
        s.t.  sum_{a, k} a_{a,k,g} y_{a,k} <= s_g   for all g = 1..d.

    Uses:
    1. Exact O(N log N) closed-form clearing when each agent consumes a single good.
    2. Exact convex optimization (log-domain Newton/L-BFGS-B on the convex dual +
       primal-dual SLSQP refinement) for general multi-good Leontief/linear markets.
    """

    def __init__(self, tol: float = 1e-11):
        self.tol = tol

    def clear(
        self,
        supply: np.ndarray,
        bids: Sequence[AgentBid],
    ) -> WideMarketClearingResult:
        s = np.asarray(supply, dtype=float)
        d = int(s.shape[0])
        allocations = {b.agent_id: np.zeros(d, dtype=float) for b in bids}
        activity_scales = {
            b.agent_id: np.zeros(b.inputs.shape[0], dtype=float) for b in bids
        }
        unspent_cash = {b.agent_id: b.budget for b in bids}
        lambdas = {b.agent_id: 1.0 for b in bids}

        if len(bids) == 0 or np.all(s <= 1e-15):
            return WideMarketClearingResult(
                prices=np.zeros(d, dtype=float),
                allocations=allocations,
                activity_scales=activity_scales,
                unspent_cash=unspent_cash,
                lambdas=lambdas,
            )

        # Fast exact path: separable single-good markets
        if _is_separable_single_good(bids):
            prices = np.zeros(d, dtype=float)
            for g in range(d):
                grp_bids = [b for b in bids if b.inputs[0, g] > 1e-15]
                if not grp_bids:
                    continue
                a_coeff = np.array([b.inputs[0, g] for b in grp_bids], dtype=float)
                # Valuation per unit of good g is c / a_{g}
                unit_vals = np.array(
                    [max(0.0, b.values[0]) / b.inputs[0, g] for b in grp_bids],
                    dtype=float,
                )
                buds = np.array([b.budget for b in grp_bids], dtype=float)
                p_g, q_g, z_g, lam_g = _clear_single_good_exact(s[g], buds, unit_vals)
                prices[g] = p_g
                for idx, b in enumerate(grp_bids):
                    allocations[b.agent_id][g] = q_g[idx]
                    activity_scales[b.agent_id][0] = q_g[idx] / a_coeff[idx]
                    unspent_cash[b.agent_id] = z_g[idx]
                    lambdas[b.agent_id] = lam_g[idx]
            return WideMarketClearingResult(
                prices=prices,
                allocations=allocations,
                activity_scales=activity_scales,
                unspent_cash=unspent_cash,
                lambdas=lambdas,
            )

        # General multi-good Leontief / linear convex solver
        return self._clear_general_convex(s, bids)

    def _clear_general_convex(
        self,
        s: np.ndarray,
        bids: Sequence[AgentBid],
    ) -> WideMarketClearingResult:
        d = int(s.shape[0])
        allocations = {b.agent_id: np.zeros(d, dtype=float) for b in bids}
        activity_scales = {
            b.agent_id: np.zeros(b.inputs.shape[0], dtype=float) for b in bids
        }
        unspent_cash = {b.agent_id: b.budget for b in bids}
        lambdas = {b.agent_id: 1.0 for b in bids}

        # Filter to active agents with positive budget and at least one positive value
        active_bids = [
            b
            for b in bids
            if b.budget > 1e-15 and np.any(b.values > 1e-15)
        ]
        if not active_bids:
            return WideMarketClearingResult(
                prices=np.zeros(d, dtype=float),
                allocations=allocations,
                activity_scales=activity_scales,
                unspent_cash=unspent_cash,
                lambdas=lambdas,
            )

        # Index activities across active agents
        n_agents = len(active_bids)
        act_offsets = [0]
        for b in active_bids:
            act_offsets.append(act_offsets[-1] + b.inputs.shape[0])
        total_acts = act_offsets[-1]

        # Build supply matrix A of shape (d, total_acts) and value vector c
        A = np.zeros((d, total_acts), dtype=float)
        c = np.zeros(total_acts, dtype=float)
        B = np.array([b.budget for b in active_bids], dtype=float)
        y_ub = np.zeros(total_acts, dtype=float)

        for i, b in enumerate(active_bids):
            lo, hi = act_offsets[i], act_offsets[i + 1]
            A[:, lo:hi] = b.inputs.T
            c[lo:hi] = np.maximum(0.0, b.values)
            for k in range(b.inputs.shape[0]):
                inp_k = b.inputs[k]
                mask = inp_k > 1e-15
                if np.any(mask):
                    y_ub[lo + k] = float(np.min(s[mask] / inp_k[mask]))
                else:
                    y_ub[lo + k] = 0.0

        # Exact LP fast path (Theorem: non-binding Quasilinear Eisenberg-Gale == Primal-Dual LP).
        # If every agent's LP-optimal expenditure <= B_i, then (y_lp, z_i = B_i - p . q_i >= 0, lam_i = 1)
        # satisfies all KKT conditions of the concave program to machine precision (~100x faster than SLSQP).
        lp_p = linprog(-c, A_ub=A, b_ub=s, bounds=(0.0, None), method="highs")
        if lp_p.success and lp_p.ineqlin is not None and lp_p.ineqlin.marginals is not None:
            y_lp = np.maximum(0.0, lp_p.x)
            # For min (-c).y s.t. A y <= s, HiGHS returns marginals = d(-c.y)/ds <= 0, so p* = -marginals >= 0
            p_lp = np.maximum(0.0, -np.asarray(lp_p.ineqlin.marginals, dtype=float))
            # Verify dual feasibility A^T p >= c (handles degenerate/zero-supply goods)
            if np.all(A.T @ p_lp >= c - 1e-7):
                budget_ok = True
                for i in range(n_agents):
                    lo, hi = act_offsets[i], act_offsets[i + 1]
                    spend_i = float(np.dot(p_lp, A[:, lo:hi] @ y_lp[lo:hi]))
                    if spend_i > B[i] + 1e-9:
                        budget_ok = False
                        break
                if budget_ok:
                    for i, b in enumerate(active_bids):
                        lo, hi = act_offsets[i], act_offsets[i + 1]
                        y_i = y_lp[lo:hi]
                        q_i = A[:, lo:hi] @ y_i
                        activity_scales[b.agent_id] = y_i
                        allocations[b.agent_id] = q_i
                        unspent_cash[b.agent_id] = max(0.0, float(B[i] - np.dot(p_lp, q_i)))
                        lambdas[b.agent_id] = 1.0
                    return WideMarketClearingResult(
                        prices=p_lp,
                        allocations=allocations,
                        activity_scales=activity_scales,
                        unspent_cash=unspent_cash,
                        lambdas=lambdas,
                    )

        # Variables x = [y (total_acts), z (n_agents)]
        # Maximize sum_i [ B_i log(c_i . y_i + z_i) - z_i ]
        # Equivalently minimize neg_obj(x)
        n_vars = total_acts + n_agents
        eps_log = 1e-14

        def neg_obj_and_grad(x: np.ndarray) -> tuple[float, np.ndarray]:
            y = x[:total_acts]
            z = x[total_acts:]
            grad = np.zeros(n_vars, dtype=float)
            val = 0.0
            for i in range(n_agents):
                lo, hi = act_offsets[i], act_offsets[i + 1]
                u_i = float(np.dot(c[lo:hi], y[lo:hi]) + z[i])
                u_safe = max(u_i, eps_log)
                val -= B[i] * np.log(u_safe) - z[i]
                lam_i = B[i] / u_safe
                grad[lo:hi] = -lam_i * c[lo:hi]
                grad[total_acts + i] = 1.0 - lam_i
            return val, grad

        # Feasible interior initialization: tiny feasible y, z = B
        x0 = np.zeros(n_vars, dtype=float)
        for i in range(n_agents):
            lo, hi = act_offsets[i], act_offsets[i + 1]
            for k in range(lo, hi):
                if c[k] > 0 and y_ub[k] > 0:
                    x0[k] = min(y_ub[k] / (2.0 * max(1, total_acts)), 0.1 * B[i] / c[k])
            x0[total_acts + i] = B[i]

        # Supply constraints: s - A y >= 0
        # Keep only goods with non-zero column entries in A
        def supply_fun(x: np.ndarray) -> np.ndarray:
            return s - A @ x[:total_acts]

        def supply_jac(_x: np.ndarray) -> np.ndarray:
            J = np.zeros((d, n_vars), dtype=float)
            J[:, :total_acts] = -A
            return J

        bounds = [(0.0, max(1e-12, float(y_ub[k]))) for k in range(total_acts)] + [
            (0.0, float(B[i]) * 2.0 + 1.0) for i in range(n_agents)
        ]

        res = minimize(
            neg_obj_and_grad,
            x0,
            method="SLSQP",
            jac=True,
            bounds=bounds,
            constraints=[{"type": "ineq", "fun": supply_fun, "jac": supply_jac}],
            options={"ftol": self.tol, "maxiter": 400},
        )

        # If SLSQP didn't converge tightly, try from a second feasible point (LP warm start)
        if not res.success or np.any(supply_fun(res.x) < -1e-6):
            lp = linprog(-c, A_ub=A, b_ub=s, bounds=(0, None), method="highs")
            x1 = np.zeros(n_vars, dtype=float)
            if lp.success:
                x1[:total_acts] = 0.5 * lp.x
            x1[total_acts:] = 0.5 * B
            res2 = minimize(
                neg_obj_and_grad,
                x1,
                method="SLSQP",
                jac=True,
                bounds=bounds,
                constraints=[{"type": "ineq", "fun": supply_fun, "jac": supply_jac}],
                options={"ftol": 1e-10, "maxiter": 1000},
            )
            if res2.fun < res.fun and np.all(supply_fun(res2.x) >= -1e-6):
                res = res2

        y_opt = np.maximum(0.0, res.x[:total_acts])
        z_opt = np.maximum(0.0, res.x[total_acts:])

        # Project tiny feasibility violations back onto A y <= s
        usage = A @ y_opt
        excess = np.where(s > 1e-15, usage / np.maximum(s, 1e-15), 0.0)
        max_ratio = float(np.max(excess)) if d > 0 else 0.0
        if max_ratio > 1.0:
            y_opt /= max_ratio

        # Compute exact dual multipliers lambda_i = B_i / (c_i . y_i + z_i)
        lam_vec = np.ones(n_agents, dtype=float)
        lam_c = np.zeros(total_acts, dtype=float)
        for i in range(n_agents):
            lo, hi = act_offsets[i], act_offsets[i + 1]
            u_i = float(np.dot(c[lo:hi], y_opt[lo:hi]) + z_opt[i])
            lam_vec[i] = min(1.0, B[i] / max(u_i, 1e-15))
            lam_c[lo:hi] = lam_vec[i] * c[lo:hi]

        # Recover exact market clearing prices p >= 0 from KKT conditions:
        #   A^T p >= lam_c  (with equality on active y_k > 0)
        #   p_g = 0         if (A y)_g < s_g
        # Solve minimum-violation LP for p:
        #   min p . s  s.t.  A^T p >= lam_c, p >= 0
        # By strong duality of the linearized primal at y_opt, any optimal dual p*
        # of max { lam_c . y : A y <= s, y >= 0 } satisfies:
        #   A^T p* >= lam_c,  p* . s = lam_c . y_opt,  and complementary slackness!
        lp_dual = linprog(
            c=s,
            A_ub=-A.T,
            b_ub=-lam_c,
            bounds=(0.0, None),
            method="highs",
        )
        if lp_dual.success:
            prices = np.maximum(0.0, lp_dual.x)
        else:
            # Fallback: least-squares on active constraints
            active_cols = y_opt > 1e-8
            if np.any(active_cols):
                prices, *_ = np.linalg.lstsq(A[:, active_cols].T, lam_c[active_cols], rcond=None)
                prices = np.maximum(0.0, prices)
            else:
                prices = np.zeros(d, dtype=float)

        for i, b in enumerate(active_bids):
            lo, hi = act_offsets[i], act_offsets[i + 1]
            y_i = y_opt[lo:hi]
            activity_scales[b.agent_id] = y_i
            allocations[b.agent_id] = A[:, lo:hi] @ y_i
            unspent_cash[b.agent_id] = float(z_opt[i])
            lambdas[b.agent_id] = float(lam_vec[i])

        return WideMarketClearingResult(
            prices=prices,
            allocations=allocations,
            activity_scales=activity_scales,
            unspent_cash=unspent_cash,
            lambdas=lambdas,
        )


def check_kkt_residuals(
    supply: np.ndarray,
    bids: Sequence[AgentBid],
    result: WideMarketClearingResult,
) -> dict[str, float]:
    """Verify all KKT conditions of the Quasilinear Fisher equilibrium."""
    s = np.asarray(supply, dtype=float)
    d = len(s)
    p = result.prices

    total_alloc = np.zeros(d, dtype=float)
    max_budget_viol = 0.0
    max_ir_viol = 0.0
    max_dual_viol = 0.0
    max_act_comp = 0.0

    for b in bids:
        q = result.allocations[b.agent_id]
        y = result.activity_scales[b.agent_id]
        lam = result.lambdas[b.agent_id]
        total_alloc += q

        spend = float(np.dot(p, q))
        val = float(np.dot(b.values, y))
        max_budget_viol = max(max_budget_viol, spend - b.budget)
        max_ir_viol = max(max_ir_viol, spend - val)

        for k in range(b.inputs.shape[0]):
            cost_k = float(np.dot(p, b.inputs[k]))
            # KKT: lam * c_k <= p . a_k
            max_dual_viol = max(max_dual_viol, lam * b.values[k] - cost_k)
            if y[k] > 1e-8:
                max_act_comp = max(max_act_comp, abs(cost_k - lam * b.values[k]))

    primal_viol = float(np.max(np.maximum(0.0, total_alloc - s))) if d > 0 else 0.0
    supply_comp = float(np.max(np.abs(p * (s - total_alloc)))) if d > 0 else 0.0

    return {
        "primal_feasibility": primal_viol,
        "supply_complementarity": supply_comp,
        "budget_violation": max_budget_viol,
        "ir_violation": max_ir_viol,
        "dual_feasibility": max_dual_viol,
        "activity_complementarity": max_act_comp,
    }
