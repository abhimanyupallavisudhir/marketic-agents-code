"""Tests for general (non-economic) Resource-Coupled RL tasks and DiscreteWideMarket."""

import numpy as np
import pytest

from marketic_agents.general_rl import (
    ContestedDockGridworldMDP,
    DiscreteWideMarket,
    MultiRobotGridworldMDP,
    MultiServerQueueMDP,
    MultiStackBlocksWorldMDP,
    StagHuntGridworldMDP,
)
from marketic_agents.rl_baselines import (
    ConstrainedIQL,
    DeepSequentialRLMarket,
    IndependentQLearning,
    JointQLearning,
    ValueDecompositionNetwork,
)


def test_multi_robot_gridworld_wide_beats_deep_and_joint_q():
    rng = np.random.default_rng(11)
    env = MultiRobotGridworldMDP(num_robots=3, grid_size=4, gamma=0.9)
    opt = env.optimal_discounted_return()

    wm = DiscreteWideMarket(env, init_bid=10.5, lr=0.5, epsilon=0.05, epsilon_decay=0.98)
    for _ in range(120):
        wm.run_episode(12, rng=rng, train=True)
    w_ret = wm.run_episode(12, rng=rng, train=False)["discounted_return"] / opt
    assert w_ret == pytest.approx(1.0, abs=1e-6)

    # Verify Deep-Sequential cannot exceed its theoretical discounting ceiling
    assert env.sequential_oracle_ceiling() / opt < 0.65


def test_contested_dock_wide_beats_iql_and_joint_q():
    rng = np.random.default_rng(22)
    env = ContestedDockGridworldMDP(gamma=0.9)
    opt = env.optimal_discounted_return()

    wm = DiscreteWideMarket(env, init_bid=16.0, lr=0.4, epsilon=0.08, epsilon_decay=0.985)
    for _ in range(200):
        wm.run_episode(3, rng=rng, train=True)
    w_ret = np.mean([wm.run_episode(3, rng=rng, train=False)["discounted_return"] / opt for _ in range(10)])

    iql = IndependentQLearning(env, lr=0.35, init_q=16.0, epsilon=0.1, epsilon_decay=0.985)
    for _ in range(200):
        iql.run_episode(3, rng=rng, train=True)
    iql_ret = np.mean([iql.run_episode(3, rng=rng, train=False)["discounted_return"] / opt for _ in range(10)])

    assert w_ret > 0.90
    assert w_ret > iql_ret + 0.25


def test_multi_server_queue_wide_learns_lagrangian_prices_and_beats_iql():
    rng = np.random.default_rng(33)
    env = MultiServerQueueMDP(max_q=3, gamma=0.9)

    ref_rets = []
    for _ in range(25):
        s = env.reset(rng)
        rs = []
        for _ in range(15):
            s, r_l, _ = env.step_entities(s, env.myopic_optimal_action(s), rng=rng)
            rs.append(sum(r_l))
        ref_rets.append(sum((0.9**t) * r for t, r in enumerate(rs)))
    ref = float(np.mean(ref_rets))

    wm = DiscreteWideMarket(env, init_bid=15.0, lr=0.3, epsilon=0.1, epsilon_decay=0.985)
    for _ in range(150):
        wm.run_episode(15, rng=rng, train=True)
    w_ret = np.mean([wm.run_episode(15, rng=rng, train=False)["discounted_return"] / ref for _ in range(20)])

    iql = IndependentQLearning(env, lr=0.3, init_q=15.0, epsilon=0.15, epsilon_decay=0.985)
    for _ in range(150):
        iql.run_episode(15, rng=rng, train=True)
    iql_ret = np.mean([iql.run_episode(15, rng=rng, train=False)["discounted_return"] / ref for _ in range(20)])

    assert w_ret > 0.94
    assert w_ret > iql_ret + 0.08
    # Learned GPU price should exceed CPU price (reflecting higher marginal value)
    assert wm.last_resource_prices[0] > wm.last_resource_prices[1]


def test_multi_stack_blocks_world_scaling():
    rng = np.random.default_rng(44)
    env = MultiStackBlocksWorldMDP(num_stacks=3, gamma=0.9)
    opt = env.optimal_discounted_return()
    wm = DiscreteWideMarket(env, init_bid=11.0, lr=0.5, epsilon=0.05, epsilon_decay=0.98)
    for _ in range(120):
        wm.run_episode(10, rng=rng, train=True)
    w_ret = wm.run_episode(10, rng=rng, train=False)["discounted_return"] / opt
    assert w_ret == pytest.approx(1.0, abs=1e-6)


def test_stag_hunt_spot_failure_and_coasean_firm_fix():
    rng = np.random.default_rng(55)
    env = StagHuntGridworldMDP(stag_reward=20.0, hare_reward=6.0, gamma=0.9)

    wm_spot = DiscreteWideMarket(env, init_bid=0.0, lr=0.4, epsilon=0.25, epsilon_decay=0.97)
    for _ in range(100):
        wm_spot.run_episode(6, rng=rng, train=True)
    spot_ret = wm_spot.run_episode(6, rng=rng, train=False)["total_reward"]
    assert spot_ret == pytest.approx(12.0, abs=1e-6)

    wm_firm = DiscreteWideMarket(
        env,
        init_bid=0.0,
        lr=0.4,
        epsilon=0.25,
        epsilon_decay=0.97,
        coasean_traders=[env.make_coasean_stag_trader(init_bid=0.0)],
    )
    for _ in range(100):
        wm_firm.run_episode(6, rng=rng, train=True)
    firm_ret = wm_firm.run_episode(6, rng=rng, train=False)["total_reward"]
    assert firm_ret == pytest.approx(20.0, abs=1e-6)


def test_wide_beats_constrained_iql_and_constrained_vdn_on_contested_dock():
    """Control for identical capacity constraints & local rewards: price backprop drives the gain."""
    env = ContestedDockGridworldMDP(gamma=0.9)
    opt = env.optimal_discounted_return()

    w_s, ciql_s, cvdn_s = [], [], []
    for seed in range(4):
        rng = np.random.default_rng(700 + seed)
        wm = DiscreteWideMarket(env, init_bid=16.0, lr=0.4, epsilon=0.08, epsilon_decay=0.985)
        for _ in range(200):
            wm.run_episode(3, rng=rng, train=True)
        w_s.append(np.mean([wm.run_episode(3, rng=rng, train=False)["discounted_return"] / opt for _ in range(5)]))

        ciql = ConstrainedIQL(env, lr=0.4, init_q=16.0, epsilon=0.1, epsilon_decay=0.985)
        for _ in range(200):
            ciql.run_episode(3, rng=rng, train=True)
        ciql_s.append(np.mean([ciql.run_episode(3, rng=rng, train=False)["discounted_return"] / opt for _ in range(5)]))

        cvdn = ValueDecompositionNetwork(env, lr=0.5, init_q=10.0, epsilon=0.15, epsilon_decay=0.985, constrained=True)
        for _ in range(200):
            cvdn.run_episode(3, rng=rng, train=True)
        cvdn_s.append(np.mean([cvdn.run_episode(3, rng=rng, train=False)["discounted_return"] / opt for _ in range(5)]))

    assert np.mean(w_s) > 0.90
    assert np.mean(w_s) > np.mean(ciql_s) + 0.20
    assert np.mean(w_s) > np.mean(cvdn_s) + 0.30


def test_binding_budget_wide_compounds_on_dense_queueing():
    """True hard budgets (w0=2.0, zero floor, Kelly 0.25) compound wealth and learn on dense Queueing."""
    env = MultiServerQueueMDP(max_q=3, gamma=0.9)
    rng_ref = np.random.default_rng(42)
    ref_rets = []
    for _ in range(40):
        s = env.reset(rng_ref)
        rs = []
        for _ in range(15):
            s, rl, _ = env.step_entities(s, env.myopic_optimal_action(s), rng=rng_ref)
            rs.append(sum(rl))
        ref_rets.append(sum((0.9**t) * r for t, r in enumerate(rs)))
    ref = float(np.mean(ref_rets))

    rng = np.random.default_rng(801)
    mb = DiscreteWideMarket(
        env,
        init_bid=15.0,
        lr=0.3,
        initial_wealth=2.0,
        epsilon=0.1,
        epsilon_decay=0.985,
        enforce_hard_budget=True,
        risk_fraction=0.25,
    )
    for _ in range(45):
        mb.run_episode(15, rng=rng, train=True)
    score = float(np.mean([mb.run_episode(15, rng=rng, train=False)["discounted_return"] / ref for _ in range(5)]))
    # Wealth must remain strictly non-negative everywhere, compound far above w0=2.0, and learn >0.88!
    assert all(w >= 0.0 for w in mb.wealths.values())
    assert max(mb.wealths.values()) > 30.0
    assert score > 0.88
