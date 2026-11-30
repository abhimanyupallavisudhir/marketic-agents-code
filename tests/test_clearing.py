"""Unit tests for Deep & Wide market clearing mechanisms and KKT exactness."""

import numpy as np
import pytest

from marketic_agents.clearing import (
    AgentBid,
    FirstPriceAuction,
    QuasilinearFisherClearing,
    VickreyAuction,
    check_kkt_residuals,
)
from marketic_agents.analysis import solve_static_planner_lp
from marketic_agents.mdp import Recipe


def test_single_unit_auctions():
    bids = {"a": 10.0, "b": 7.0, "c": 4.0}
    wealths = {"a": 6.0, "b": 20.0, "c": 20.0}
    # Capped bids: a->6, b->7, c->4 => b wins!
    fp = FirstPriceAuction().clear(bids, wealths)
    assert fp.winner_id == "b"
    assert fp.price == pytest.approx(7.0)

    vk = VickreyAuction().clear(bids, wealths)
    assert vk.winner_id == "b"
    assert vk.price == pytest.approx(6.0)


def test_quasilinear_fisher_single_good_exact_kkt():
    clearing = QuasilinearFisherClearing()
    supply = np.array([1.0])
    # Agent 1 values 10 with tiny wealth 1.0; Agent 2 values 5 with huge wealth 100.0
    bids = [
        AgentBid("a1", budget=1.0, inputs=[[1.0]], values=[10.0]),
        AgentBid("a2", budget=100.0, inputs=[[1.0]], values=[5.0]),
    ]
    res = clearing.clear(supply, bids)
    assert res.prices[0] == pytest.approx(5.0, abs=1e-12)
    assert res.allocations["a1"][0] == pytest.approx(0.2, abs=1e-12)  # spends 1.0 at p=5
    assert res.allocations["a2"][0] == pytest.approx(0.8, abs=1e-12)
    assert res.unspent_cash["a1"] == pytest.approx(0.0, abs=1e-12)
    assert res.unspent_cash["a2"] == pytest.approx(96.0, abs=1e-12)
    kkt = check_kkt_residuals(supply, bids, res)
    for k, v in kkt.items():
        assert v < 1e-10, f"KKT violation {k}: {v}"


def test_quasilinear_fisher_single_good_reduces_to_first_price():
    """When top bidder has sufficient budget, Quasilinear Fisher == First-Price Auction."""
    clearing = QuasilinearFisherClearing()
    supply = np.array([1.0])
    # Case A: B1 >= v1 -> p = v1, q1 = 1
    bids = [
        AgentBid("a1", budget=20.0, inputs=[[1.0]], values=[10.0]),
        AgentBid("a2", budget=20.0, inputs=[[1.0]], values=[5.0]),
    ]
    res = clearing.clear(supply, bids)
    assert res.prices[0] == pytest.approx(10.0, abs=1e-12)
    assert res.allocations["a1"][0] == pytest.approx(1.0, abs=1e-12)
    assert res.allocations["a2"][0] == pytest.approx(0.0, abs=1e-12)

    # Case B: v2 < B1 < v1 -> p = B1, q1 = 1 (exact wealth-capped first-price!)
    bids_b = [
        AgentBid("a1", budget=7.0, inputs=[[1.0]], values=[10.0]),
        AgentBid("a2", budget=20.0, inputs=[[1.0]], values=[5.0]),
    ]
    res_b = clearing.clear(supply, bids_b)
    assert res_b.prices[0] == pytest.approx(7.0, abs=1e-12)
    assert res_b.allocations["a1"][0] == pytest.approx(1.0, abs=1e-12)


def test_quasilinear_fisher_leontief_complements_kkt_and_lp_optimality():
    """Verify exact KKT and First Welfare Theorem (LP optimality) for Leontief complements."""
    clearing = QuasilinearFisherClearing()
    supply = np.array([2.0, 2.0, 2.0])  # Ore, Coal, Wood
    # Recipe 1: 1 Ore + 1 Coal -> value 10
    # Recipe 2: 1 Coal + 1 Wood -> value 6
    # Recipe 3: 1 Ore -> value 2, 1 Wood -> value 3
    recipes = [
        Recipe([1, 1, 0], [0, 0, 0], reward=10.0, name="ore_coal"),
        Recipe([0, 1, 1], [0, 0, 0], reward=6.0, name="coal_wood"),
        Recipe([1, 0, 0], [0, 0, 0], reward=2.0, name="ore_only"),
        Recipe([0, 0, 1], [0, 0, 0], reward=3.0, name="wood_only"),
    ]
    # Generous budgets -> non-binding regime -> must match exact LP optimum!
    bids = [
        AgentBid(r.name, budget=100.0, inputs=r.inputs.reshape(1, -1), values=[r.reward])
        for r in recipes
    ]
    res = clearing.clear(supply, bids)
    kkt = check_kkt_residuals(supply, bids, res)
    for k, v in kkt.items():
        assert v < 1e-6, f"KKT violation {k}: {v}"

    lp = solve_static_planner_lp(supply, recipes, np.array([r.reward for r in recipes]))
    market_welfare = sum(
        r.reward * float(res.activity_scales[r.name][0]) for r in recipes
    )
    assert market_welfare == pytest.approx(lp.optimal_welfare, abs=1e-5)


def test_quasilinear_fisher_budget_constrained_leontief_kkt():
    """Verify exact KKT when budgets ARE binding on complementary goods."""
    clearing = QuasilinearFisherClearing()
    supply = np.array([1.0, 1.0])
    bids = [
        AgentBid("opt", budget=2.0, inputs=[[1.0, 1.0]], values=[10.0]),
        AgentBid("sub1", budget=50.0, inputs=[[1.0, 0.0]], values=[3.0]),
        AgentBid("sub2", budget=50.0, inputs=[[0.0, 1.0]], values=[2.0]),
    ]
    res = clearing.clear(supply, bids)
    kkt = check_kkt_residuals(supply, bids, res)
    for k, v in kkt.items():
        assert v < 1e-5, f"KKT violation {k}: {v}"
    # At prices (3, 2), bundle cost is 5, opt spends full budget 2.0 -> gets 0.4 batches!
    assert res.prices[0] == pytest.approx(3.0, abs=1e-4)
    assert res.prices[1] == pytest.approx(2.0, abs=1e-4)
    assert res.activity_scales["opt"][0] == pytest.approx(0.4, abs=1e-4)
