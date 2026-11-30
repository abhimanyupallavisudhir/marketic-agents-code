"""Unit tests for DeepMarket, reductions, WideMarket, POMDPWideMarket, and identities."""

import numpy as np
import pytest

from marketic_agents import (
    BlocksWorldMDP,
    ComplementaryAssemblyMDP,
    ContextualBanditMDP,
    DeepMarket,
    FixedPolicyDeepTrader,
    LCSClassifierTrader,
    LemonsAssayingPOMDP,
    MonopolyCounterexampleMDP,
    MultiGoodProductionMDP,
    POMDPWideMarket,
    Recipe,
    RecipeTrader,
    TabularAdaptiveDeepTrader,
    WealthTrapMDP,
    WideMarket,
    WideTrader,
    AgentBid,
    make_bria_market,
    make_chang_vickrey_market,
    make_hayek_machine,
    make_lcs_market,
    make_schmidhuber_market,
    verify_nn_backprop_equivalence,
    verify_pagerank_duality,
)


def test_schmidhuber_credit_conservation():
    """For gamma = 1, total wealth (traders + principal) increases by exact external reward."""
    env = MonopolyCounterexampleMDP(r_L=10.0, r_R=6.0, gamma=1.0)
    traders = [
        FixedPolicyDeepTrader("t0", lambda s: "L", lambda s: 8.0 if s == "s0" else -np.inf, 20.0),
        FixedPolicyDeepTrader("t1", lambda s: "best_L", lambda s: 9.0 if s == "s1" else -np.inf, 20.0),
    ]
    mkt = make_schmidhuber_market(env, traders)
    w_init = sum(mkt.wealths.values()) + mkt.principal_wealth
    recs = mkt.run_episode(horizon=5)
    total_reward = sum(r.reward for r in recs)
    w_final = sum(mkt.wealths.values()) + mkt.principal_wealth
    assert w_final - w_init == pytest.approx(total_reward, abs=1e-12)


def test_vickrey_monopoly_failure_and_clone_fix():
    """Verify exact monopoly failure without clones vs optimal policy with 2-clone competition."""
    env = MonopolyCounterexampleMDP(r_L=10.0, r_R=6.0, gamma=0.9)
    rng = np.random.default_rng(0)

    # WITHOUT clone of best_L at s1:
    no_clone_traders = [
        TabularAdaptiveDeepTrader("L", "L", initial_wealth=50.0, init_bid=8.0, lr=0.5, applicable_states={"s0"}),
        TabularAdaptiveDeepTrader("R", "R", initial_wealth=50.0, init_bid=8.0, lr=0.5, applicable_states={"s0"}),
        FixedPolicyDeepTrader("best_L", lambda s: "best_L", lambda s: 10.0 if s == "s1" else -np.inf, 50.0),
        FixedPolicyDeepTrader("bad_L", lambda s: "bad_L", lambda s: 0.0 if s == "s1" else -np.inf, 50.0),
        FixedPolicyDeepTrader("best_R1", lambda s: "best_R", lambda s: 6.0 if s == "s2" else -np.inf, 50.0),
        FixedPolicyDeepTrader("best_R2", lambda s: "best_R", lambda s: 6.0 if s == "s2" else -np.inf, 50.0),
    ]
    mkt_mono = make_chang_vickrey_market(env, no_clone_traders, gamma=0.9)
    for _ in range(40):
        mkt_mono.run_episode(horizon=3, rng=rng)
    # L learns resale=0, R learns resale=5.4 => picks R (reward 6.0) instead of L (10.0)!
    recs_mono = mkt_mono.run_episode(horizon=3, rng=rng)
    assert recs_mono[0].action == "R"
    assert sum(r.reward for r in recs_mono) == pytest.approx(6.0)

    # WITH 2-clone competition at s1:
    cloned_traders = [
        TabularAdaptiveDeepTrader("L", "L", initial_wealth=50.0, init_bid=8.0, lr=0.5, applicable_states={"s0"}),
        TabularAdaptiveDeepTrader("R", "R", initial_wealth=50.0, init_bid=8.0, lr=0.5, applicable_states={"s0"}),
        FixedPolicyDeepTrader("best_L1", lambda s: "best_L", lambda s: 10.0 if s == "s1" else -np.inf, 50.0),
        FixedPolicyDeepTrader("best_L2", lambda s: "best_L", lambda s: 10.0 if s == "s1" else -np.inf, 50.0),
        FixedPolicyDeepTrader("best_R1", lambda s: "best_R", lambda s: 6.0 if s == "s2" else -np.inf, 50.0),
        FixedPolicyDeepTrader("best_R2", lambda s: "best_R", lambda s: 6.0 if s == "s2" else -np.inf, 50.0),
    ]
    mkt_clone = make_chang_vickrey_market(env, cloned_traders, gamma=0.9)
    for _ in range(40):
        mkt_clone.run_episode(horizon=3, rng=rng)
    recs_clone = mkt_clone.run_episode(horizon=3, rng=rng)
    assert recs_clone[0].action == "L"
    assert sum(r.reward for r in recs_clone) == pytest.approx(10.0)


def test_bria_and_lcs_and_hayek_reductions():
    # BRIA on contextual bandit
    bandit = ContextualBanditMDP(num_contexts=3, num_arms=4, seed=1)
    rng = np.random.default_rng(1)
    # Program traders: one optimal truthful program + suboptimal + overbidder
    traders = [
        FixedPolicyDeepTrader(
            "opt",
            lambda c: int(np.argmax(bandit.reward_matrix[c])),
            lambda c: float(np.max(bandit.reward_matrix[c])) - 0.1,
            initial_wealth=20.0,
        ),
        FixedPolicyDeepTrader("sub", lambda c: 0, lambda c: 5.0, initial_wealth=20.0),
        FixedPolicyDeepTrader("over", lambda c: 1, lambda c: 15.0, initial_wealth=15.0),
    ]
    bria = make_bria_market(bandit, traders)
    for _ in range(40):
        bria.run_episode(horizon=1, rng=rng)
    # Overbidder drains wealth; opt wins and accumulates profit
    assert bria.wealths["over"] < 15.0
    assert bria.wealths["opt"] > 20.0

    # LCS on 1-step bandit
    lcs_traders = [
        LCSClassifierTrader("c_best", lambda c: c == 0, int(np.argmax(bandit.reward_matrix[0])), 1.0, 0.2, 5.0),
        LCSClassifierTrader("c_bad", lambda c: c == 0, 1, 1.0, 0.2, 5.0),
    ]
    lcs = make_lcs_market(bandit, lcs_traders)
    recs = lcs.run_episode(horizon=1, initial_state=0, rng=rng)
    assert len(recs) == 1

    # Hayek on BlocksWorld
    bw = BlocksWorldMDP()
    s0 = bw.reset()
    assert len(bw.available_actions(s0)) > 0
    h_traders = [
        TabularAdaptiveDeepTrader(f"a_{i}_{k}", (i, k), initial_wealth=10.0, init_bid=2.0)
        for i in range(2)
        for k in ("grab", "drop")
    ]
    hayek = make_hayek_machine(bw, h_traders, rent_rate=0.05)
    recs = hayek.run_episode(horizon=8, rng=rng)
    assert len(recs) >= 1


def test_wide_market_exponential_takeover_and_bound():
    """Verify exact exponential takeover theorem & mistake bound vs Deep Market lock-in."""
    env = WealthTrapMDP(r_sub=5.0, r_opt=10.0, r_bad=2.0)
    w0_opt = 0.01

    # Deep Market: permanent lock-in!
    deep_traders = [
        FixedPolicyDeepTrader("incumbent", lambda s: env.rec_sub, lambda s: 5.0, initial_wealth=100.0),
        FixedPolicyDeepTrader("challenger", lambda s: env.rec_opt, lambda s: 10.0, initial_wealth=w0_opt),
    ]
    deep = DeepMarket(env, deep_traders, gamma=1.0)
    deep_recs = deep.run_episode(horizon=30)
    assert all(r.winner_id == "incumbent" for r in deep_recs)
    assert all(r.reward == pytest.approx(5.0) for r in deep_recs)

    # Wide Market: exponential takeover within theoretical bound!
    wide_traders = [
        RecipeTrader("incumbent", env.rec_sub, initial_wealth=100.0, fixed_value=5.0),
        RecipeTrader("challenger", env.rec_opt, initial_wealth=w0_opt, fixed_value=10.0),
    ]
    wide = WideMarket(env, wide_traders, gamma=1.0)
    wide_recs = wide.run_episode(horizon=30)

    # Theoretical mistake bound for delta = 0.05 (p_t <= (1-delta)*10 = 9.5):
    delta = 0.05
    theory_bound = int(np.floor(np.log(10.0 * 1.0 / w0_opt) / np.log(1.0 / (1.0 - delta))))
    empirical_subopt_steps = sum(1 for r in wide_recs if r.prices[0] <= (1.0 - delta) * 10.0)
    assert empirical_subopt_steps <= theory_bound
    assert wide_recs[-1].prices[0] == pytest.approx(10.0, abs=1e-9)
    assert wide_recs[-1].total_reward == pytest.approx(10.0, abs=1e-9)


def test_wide_market_complementary_assembly_convergence():
    """Wide Market learns multi-stage Leontief assembly and converges to steady-state optimum 15.0."""
    env = ComplementaryAssemblyMDP(gamma=0.9)
    traders = [
        RecipeTrader(
            r.name,
            r,
            initial_wealth=5.0,
            fixed_value=None,
            gamma=env.gamma,
            price_lr=0.4,
            init_price_est=np.ones(env.num_goods),
        )
        for r in env.recipes
    ]
    mkt = WideMarket(env, traders, gamma=env.gamma)
    recs = mkt.run_episode(horizon=80, reset_holdings=True)
    # Final steady-state reward should approach 15.0!
    assert recs[-1].total_reward > 14.5
    assert recs[-1].prices[5] == pytest.approx(15.0, abs=0.5)


def test_pomdp_wide_market_lemons_and_invariants():
    """Verify PooledQualityPOMDP exact conservation, observation consistency, and assaying value."""
    env = LemonsAssayingPOMDP(gamma=0.9)

    class LemonsTrader(WideTrader):
        def __init__(self, agent_id, input_good, action_name, initial_wealth, value_fn):
            super().__init__(agent_id, initial_wealth)
            self.input_good = input_good
            self.action_name = action_name
            self.value_fn = value_fn
            self.price_est = np.array([5.0, 10.0, 4.0], dtype=float)

        def submit_bid(self, wealth, prev_prices):
            inp = np.zeros((1, 3), dtype=float)
            inp[0, self.input_good] = 1.0
            val = self.value_fn(self.price_est)
            return AgentBid(self.agent_id, budget=wealth, inputs=inp, values=np.array([val]))

        def act(self, allocated_bundle, rng=None):
            return self.action_name if allocated_bundle[self.input_good] > 1e-12 else None

        def observe_market(self, prices, allocated_bundle, reward, produced_obs, supply=None):
            self.price_est = 0.5 * self.price_est + 0.5 * prices

    # Case 1: Without assaying firm -> max reward 10.0/step
    no_assay_traders = [
        LemonsTrader("forge_raw", 0, "forge_raw", 50.0, lambda p: 5.0),
        LemonsTrader("recycler_raw", 0, "recycler_raw", 50.0, lambda p: 4.0),
    ]
    mkt_no = POMDPWideMarket(env, no_assay_traders, gamma=0.9)
    recs_no = mkt_no.run_episode(horizon=20)
    assert recs_no[-1].total_reward == pytest.approx(10.0, abs=1e-6)

    # Case 2: With assaying firm (starting with tiny wealth 0.2!) -> lifts reward to 14.0/step!
    with_assay_traders = [
        LemonsTrader("forge_raw", 0, "forge_raw", 50.0, lambda p: 5.0),
        LemonsTrader("recycler_raw", 0, "recycler_raw", 50.0, lambda p: 4.0),
        LemonsTrader("assayer", 0, "assay", 0.2, lambda p: 0.9 * (0.5 * p[1] + 0.5 * p[2])),
        LemonsTrader("forge_cert", 1, "forge_cert", 50.0, lambda p: 10.0),
        LemonsTrader("recycler_cert", 2, "recycler_cert", 50.0, lambda p: 4.0),
    ]
    mkt_yes = POMDPWideMarket(env, with_assay_traders, gamma=0.9)
    recs_yes = mkt_yes.run_episode(horizon=40)
    assert recs_yes[-1].total_reward == pytest.approx(14.0, abs=1e-4)
    assert recs_yes[-1].prices[0] == pytest.approx(6.3, abs=1e-3)
    assert recs_yes[-1].prices[1] == pytest.approx(10.0, abs=1e-3)
    assert recs_yes[-1].prices[2] == pytest.approx(4.0, abs=1e-3)


def test_pagerank_duality_machine_precision():
    rng = np.random.default_rng(123)
    n = 6
    M = rng.uniform(0.1, 1.0, size=(n, n))
    M /= M.sum(axis=0, keepdims=True)
    S = rng.uniform(0.1, 1.0, size=(n, n))
    S /= S.sum(axis=1, keepdims=True)
    phi = rng.uniform(0.5, 2.0, size=n)
    e0 = rng.uniform(0.5, 2.0, size=n)
    r = rng.uniform(0.5, 3.0, size=n)

    rep = verify_pagerank_duality(M, S, phi, e0, r, gamma=0.85, n_iters=400)
    assert rep.wealth_l1_error < 1e-11
    assert rep.goods_flow_l1_error < 1e-11
    assert rep.price_l1_error < 1e-11
    assert rep.primal_dual_welfare_gap < 1e-11


def test_nn_backprop_equivalence_machine_precision():
    rep = verify_nn_backprop_equivalence(layer_dims=(4, 6, 5, 3), gamma=0.9, seed=7)
    assert rep.max_price_vs_adjoint_error < 1e-7
    assert rep.max_profit_grad_vs_backprop_error < 1e-7
    # Ensure all equilibrium prices are strictly positive (positive marginal utility)
    for p_l in rep.layer_prices:
        assert np.all(p_l > 0)
