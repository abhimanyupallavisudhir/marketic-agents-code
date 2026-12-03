"""Tests for the multi-resource coupled environments and learners."""

import numpy as np
import pytest

from marketic_agents.coupled_envs import ContestedDockMDP, ServerQueueMDP
from marketic_agents.coupled_rl import (
    METHODS,
    Schedule,
    WideMarketCoupled,
    evaluate,
    feasible_argmax,
    minimal_clearing_prices,
    run_episode,
)


def _random_dock_state(rng):
    return tuple((int(rng.integers(3)), int(rng.integers(3)), 0) for _ in range(3))


def test_minimal_prices_are_clarke_pivots():
    """p_k = W - W^{-k}: each entity's price is its marginal contribution."""
    env = ContestedDockMDP()
    rng = np.random.default_rng(0)
    for _ in range(100):
        s = _random_dock_state(rng)
        vals = [rng.uniform(0, 15, len(env.local_actions(k, s[k]))) for k in range(3)]
        _, W = feasible_argmax(env, s, vals)
        p, mu = minimal_clearing_prices(env, s, vals, W)
        assert p.sum() + mu.sum() == pytest.approx(W, abs=1e-7)  # unit capacities
        for k in range(3):
            v = [x.copy() for x in vals]
            v[k] = np.array([0.0 if not env.demand(k, s[k], a).any() else -1e9
                             for a in env.local_actions(k, s[k])])
            _, W_minus_k = feasible_argmax(env, s, v)
            assert p[k] == pytest.approx(W - W_minus_k, abs=1e-6)


def test_contested_dock_prices_charge_congestion():
    """Two robots on dock 0: the dock price is the loser's value, the loser's price 0."""
    env = ContestedDockMDP()
    s = ((0, 1, 0), (0, 1, 0), (2, 1, 0))
    acts = [env.local_actions(k, s[k]) for k in range(3)]
    vals = [np.array([15.0 if a == 4 else 0.0 for a in acts[0]]),
            np.array([11.0 if a == 4 else 0.0 for a in acts[1]]),
            np.array([8.0 if a == 4 else 0.0 for a in acts[2]])]
    joint, W = feasible_argmax(env, s, vals)
    p, mu = minimal_clearing_prices(env, s, vals, W)
    assert joint[0] == 4 and joint[1] != 4 and W == pytest.approx(23.0)
    assert mu == pytest.approx([11.0, 0.0, 0.0], abs=1e-7)
    assert p == pytest.approx([4.0, 0.0, 8.0], abs=1e-7)


def test_queue_exact_optimum_and_myopic_gap():
    env = ServerQueueMDP()
    opt = env.optimal_value()
    myopic = env.values("myopic")[env.reset(None)]
    assert opt == pytest.approx(151.938, abs=1e-3)
    assert myopic / opt > 0.9999


@pytest.mark.parametrize("method", sorted(METHODS))
def test_learners_run_and_respect_capacity(method):
    env = ContestedDockMDP()
    rng = np.random.default_rng(1)
    learner = METHODS[method](env, Schedule(lr=0.3, init=16.0, eps=0.2))
    for _ in range(5):
        run_episode(learner, env, rng)
    if learner.constrained:
        s = env.reset(rng)
        a = learner.greedy(s, rng)
        used = sum(env.demand(k, s[k], a[k]) for k in range(3))
        assert np.all(used <= env.capacities(s) + 1e-9)


def test_feasible_bootstraps_beat_max_bootstrap_on_docks():
    """Same execution, different bootstrap: respecting feasibility is what matters."""
    env = ContestedDockMDP()

    def score(make):
        out = []
        for seed in range(5):
            rng = np.random.default_rng(1000 + seed)
            learner = make()
            for _ in range(200):
                run_episode(learner, env, rng)
            out.append(evaluate(learner, env, rng, 5) / env.optimal_value())
        return np.mean(out)

    sched = lambda: Schedule(lr=0.4, init=16.0, eps=0.08)
    wide = score(lambda: WideMarketCoupled(env, sched()))
    feasible = score(lambda: METHODS["ciql_feasible"](env, sched()))
    maxboot = score(lambda: METHODS["ciql_max"](env, sched()))
    assert min(wide, feasible) > maxboot + 0.15


def test_binding_budgets_keep_wealth_nonnegative():
    env = ServerQueueMDP()
    rng = np.random.default_rng(4)
    wm = WideMarketCoupled(env, Schedule(lr=0.3, init=15.0, eps=0.1), budget=2.0)
    for _ in range(3):
        run_episode(wm, env, rng)
    assert min(wm.wealth.values()) >= 0.0
