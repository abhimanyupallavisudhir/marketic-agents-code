"""Tests for entity-factored RL benchmarks and Wide/Deep market learners."""

from math import comb

import numpy as np
import pytest
from scipy.optimize import linprog

from marketic_agents.clearing import AgentBid, QuasilinearFisherClearing
from marketic_agents.entity_envs import CirculantRMAB, MultiFrozenLake, SysAdmin, make_env
from marketic_agents.entity_rl import (
    DeepMarketTabular, JointActionSpace, PriorityPolicy, WideMarketRL, clear_entity_market,
    equilibrium_prices, evaluate, exact_joint_policy, fluid_bound, lagrangian_q, train,
    whittle_indices,
)


def _planner_lp(Q, counts, cost, budget):
    nx, na = Q.shape
    A_eq = np.zeros((nx, nx * na))
    for x in range(nx):
        A_eq[x, x * na:(x + 1) * na] = 1
    res = linprog(-Q.reshape(-1), A_ub=np.tile(cost, nx)[None].astype(float), b_ub=[budget],
                  A_eq=A_eq, b_eq=counts, bounds=(0, None), method="highs")
    return -res.fun


@pytest.mark.parametrize("seed", range(20))
def test_uniform_price_clearing_is_planner_optimal_and_dual_feasible(seed):
    rng = np.random.default_rng(seed)
    nx, na = rng.integers(2, 6), rng.integers(2, 5)
    cost = np.r_[0, rng.integers(0, 2, size=na - 1)]
    cost[-1] = 1
    Q = rng.uniform(0.5, 3.0, size=(nx, na))
    types = rng.integers(nx, size=rng.integers(3, 15))
    budget = int(rng.integers(0, 6))
    actions, lam, p = clear_entity_market(Q, types, cost, budget, rng)
    counts = np.bincount(types, minlength=nx)
    assert cost[actions].sum() <= budget
    welfare = Q[types, actions].sum()
    assert welfare == pytest.approx(_planner_lp(Q, counts, cost, budget), abs=1e-9)
    # Dual feasibility (no arbitrage) and strong duality: p(x) + lam c(a) >= Q(x, a).
    assert lam >= 0
    assert np.all(p[:, None] + lam * cost[None, :] >= Q - 1e-12)
    assert counts @ p + lam * budget == pytest.approx(welfare, abs=1e-9)


def test_uniform_price_clearing_matches_quasilinear_fisher():
    """With ample budgets the generic QLF solver gives the same welfare and resource price."""
    Q = np.array([[1.0, 2.5], [1.0, 1.4], [0.5, 2.9]])
    types = np.array([0, 0, 1, 2, 2, 1])
    cost, budget = np.array([0, 1]), 3
    actions, lam, p = clear_entity_market(Q, types, cost, budget)
    nx = 3
    d = nx + 1  # goods: types + resource
    counts = np.bincount(types, minlength=nx).astype(float)
    supply = np.r_[counts, budget]
    bids = []
    for x in range(nx):
        for a in range(2):
            inp = np.zeros(d)
            inp[x] = 1.0
            inp[nx] = cost[a]
            bids.append(AgentBid(agent_id=f"{x}{a}", budget=1e3, inputs=inp[None], values=[Q[x, a]]))
    res = QuasilinearFisherClearing().clear(supply, bids)
    qlf_welfare = sum(Q[int(k[0]), int(k[1])] * res.activity_scales[k][0] for k in res.activity_scales)
    assert qlf_welfare == pytest.approx(Q[types, actions].sum(), rel=1e-4)
    assert res.prices[nx] == pytest.approx(lam, abs=1e-3)


def test_joint_action_space_sizes():
    env = CirculantRMAB(10)  # budget 2, 4 types, 1 costly action
    assert JointActionSpace(env).size == sum(comb(4 + j - 1, j) for j in range(3))
    env = SysAdmin(8)  # budget 2, identity
    assert JointActionSpace(env).size == 1 + 8 + 28


@pytest.mark.parametrize("name,N", [("rmab", 5), ("rmab", 10), ("sysadmin", 6), ("frozenlake", 2)])
def test_exact_optimum_is_below_fluid_bound(name, N):
    env = make_env(name, N)
    pol, g = exact_joint_policy(env)
    if env.weakly_coupled:
        assert g <= fluid_bound(env) + 1e-6
    sim = evaluate(env, pol, np.random.default_rng(0), steps=20000)
    assert sim == pytest.approx(g, rel=0.05, abs=0.002)


def test_equilibrium_price_and_whittle_index_consistency():
    env = CirculantRMAB(10)
    lam, Q = equilibrium_prices(env)
    w = whittle_indices(env)
    adv = Q[:, 1] - Q[:, 0]
    # Indexability: active at price lam iff Whittle index exceeds lam.
    for x in range(4):
        if abs(w[x] - lam) > 1e-6:
            assert (adv[x] > 0) == (w[x] > lam)
    assert np.allclose(lagrangian_q(env, lam), Q)


def test_frozenlake_model_is_stochastic_and_rewards_match():
    env = MultiFrozenLake(3)
    assert np.allclose(env.P.sum(axis=2), 1.0)
    rng = np.random.default_rng(0)
    # Empirical goal-hit rate from the cell left of G under "right" matches the model.
    s_left_of_goal = 14
    tot = 0.0
    for _ in range(3000):
        st = np.array([s_left_of_goal, env.start, env.start])
        _, r = env.step(st, np.array([3, 0, 0]), rng)  # action 3 = right
        tot += r[0]
    assert tot / 3000 == pytest.approx(env.R[s_left_of_goal, 3], abs=0.03)


def test_wide_market_learns_rmab_and_beats_small_deep_market_budget():
    env = CirculantRMAB(20)
    wide = WideMarketRL(env)
    out = train(env, wide, 15000, seed=0, n_evals=3, final_eval_steps=4000)
    lam_star, _ = equilibrium_prices(env)
    assert out["final"] >= 0.9 * fluid_bound(env)
    assert wide.last_lambda == pytest.approx(lam_star, rel=0.5)
    deep = DeepMarketTabular(env)
    out_d = train(env, deep, 15000, seed=0, n_evals=3, final_eval_steps=4000)
    assert out["final"] > out_d["final"]


def test_priority_policy_with_equilibrium_values_is_near_exact():
    env = CirculantRMAB(10)
    _, Q = equilibrium_prices(env)
    _, g = exact_joint_policy(env)
    r = evaluate(env, PriorityPolicy(env, Q), np.random.default_rng(1), steps=30000)
    assert r >= 0.95 * g
