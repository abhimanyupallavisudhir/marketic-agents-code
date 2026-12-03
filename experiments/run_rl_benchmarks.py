"""Wide vs. Deep Markets on general (non-economic) RL benchmarks.

Environments (``marketic_agents.entity_envs``): circulant restless bandit,
SysAdmin network repair (Guestrin et al. 2003 / IPPC 2011) and multi-robot
slippery FrozenLake. For each environment and population size N we train

* ``wide``      -- Wide Market of local (type, action) TD-bidding agents (ours)
* ``unpriced``  -- ablation: same agents bootstrapping on max_a Q (resource treated as free)
* ``deep_tab``  -- Deep Market, joint-action agents, 2-clone Vickrey (= joint tabular Q-learning)
* ``deep_nn``   -- Deep Market with neural joint-action bidders (Double DQN)

and compare with references: random feasible policy, exact gamma-optimal joint
policy (small N), the Wide Market at its exact equilibrium prices (true model),
Whittle index (RMAB), and the fluid LP upper bound.

Usage:  python experiments/run_rl_benchmarks.py [--quick] [--workers 8]
Writes results/rl_benchmarks.json and figures/rl_benchmarks.{pdf,png}.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from math import comb
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from marketic_agents.entity_envs import make_env  # noqa: E402
from marketic_agents.entity_rl import (  # noqa: E402
    DeepMarketNeural, DeepMarketTabular, JointActionSpace, PriorityPolicy, RandomPolicy,
    WideMarketRL, equilibrium_prices, evaluate, exact_joint_policy, fluid_bound, train,
    whittle_indices,
)

RES = Path(os.environ.get("RL_RESULTS", ROOT / "results" / "rl_benchmarks.json"))

CONFIGS = {
    "rmab": dict(Ns=[5, 10, 20, 50, 100], steps=100_000, eval_steps=2000),
    "sysadmin": dict(Ns=[4, 8, 12, 16, 32], steps=100_000, eval_steps=2000),
    "frozenlake": dict(Ns=[1, 2, 4, 8, 16, 32], steps=200_000, eval_steps=5000),
}
SEEDS_TAB, SEEDS_NN = 5, 3
TAB_MEMORY_CAP = 5e7  # max stored (state, feasible joint-action) entries for tabular Deep Markets
NN_ACTION_CAP = 20_000  # max joint actions (network outputs) for neural Deep Markets


def n_joint_states(env) -> int:
    if env.exchangeable:
        return comb(env.n_entities + env.n_types - 1, env.n_types - 1)
    return 2 ** env.n_entities


def deep_feasibility(env, steps):
    space = JointActionSpace(env, max_size=200_000)
    size = space.size
    if env.exchangeable:  # only actions on occupied types are stored per state
        pairs = min(env.n_entities, env.n_types) * int(np.sum(env.cost > 0))
        per_state = min(size, sum(comb(pairs + j - 1, j) for j in range(env.budget + 1)))
    else:
        per_state = size
    tab_entries = per_state * min(steps, n_joint_states(env)) if space.feasible_size else float("inf")
    return space, size, tab_entries <= TAB_MEMORY_CAP, space.feasible_size and size <= NN_ACTION_CAP


def run_one(env_name, N, method, seed, steps, eval_steps):
    env = make_env(env_name, N)
    t0 = time.time()
    track = None
    if method in ("wide", "unpriced"):
        learner = WideMarketRL(env, bootstrap="price" if method == "wide" else "unpriced")
        track = lambda l: {"lambda": l.last_lambda, "Q": l.Q.tolist()}  # noqa: E731
    elif method == "deep_tab":
        learner = DeepMarketTabular(env, space=JointActionSpace(env, max_size=200_000))
    elif method == "deep_nn":
        learner = DeepMarketNeural(env, steps, seed=seed)
    else:
        raise ValueError(method)
    out = train(env, learner, steps, seed, eval_steps=eval_steps, track=track,
                final_eval_steps=10 * eval_steps)
    out.update(env=env_name, N=N, method=method, seed=seed, n_agents=learner.n_agents,
               seconds=time.time() - t0)
    if track is not None:
        out["final_Q"] = learner.Q.tolist()
        out["tracked"] = [{"lambda": d["lambda"]} for d in out["tracked"]]
    return out


def references(env_name, N, eval_steps, seeds=5):
    env = make_env(env_name, N)
    ref = {"budget": env.budget, "n_types": env.n_types, "n_actions": env.n_actions}
    space, size, tab_ok, nn_ok = deep_feasibility(env, CONFIGS[env_name]["steps"])
    ref.update(joint_actions=size, joint_states=n_joint_states(env), wide_agents=env.n_types * env.n_actions)

    def avg(policy):
        return float(np.mean([evaluate(env, policy, np.random.default_rng(777 + s), steps=4 * eval_steps)
                              for s in range(seeds)]))

    ref["random"] = avg(RandomPolicy(env))
    if env.weakly_coupled:
        ref["fluid"] = fluid_bound(env)
        lam, Q = equilibrium_prices(env)
        ref["lambda_star"], ref["Q_star"] = lam, Q.tolist()
        ref["eq_market"] = avg(PriorityPolicy(env, Q))
        if env.n_actions == 2:
            w = whittle_indices(env)
            ref["whittle_index"] = w.tolist()
            ref["whittle"] = avg(PriorityPolicy(env, np.stack([np.zeros_like(w), w], 1)))
    t0 = time.time()
    ex = exact_joint_policy(env, max_states=5000) if size <= 5000 else None
    if ex is not None:
        ref["exact"] = ex[1]  # optimal average reward g* (relative value iteration)
        ref["exact_seconds"] = time.time() - t0
    return ref


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    ap.add_argument("--envs", nargs="*", default=list(CONFIGS))
    args = ap.parse_args()

    results = json.loads(RES.read_text()) if RES.exists() else {"runs": [], "refs": {}}
    done = {(r["env"], r["N"], r["method"], r["seed"]) for r in results["runs"]}
    jobs, ref_jobs = [], []
    for env_name in args.envs:
        cfg = CONFIGS[env_name]
        Ns = cfg["Ns"][:3] if args.quick else cfg["Ns"]
        steps = 20_000 if args.quick else cfg["steps"]
        for N in Ns:
            env = make_env(env_name, N)
            _, size, tab_ok, nn_ok = deep_feasibility(env, steps)
            if f"{env_name}:{N}" not in results["refs"]:
                ref_jobs.append((env_name, N, cfg["eval_steps"]))
            methods = [("wide", SEEDS_TAB), ("unpriced", SEEDS_TAB)]
            if tab_ok:
                methods.append(("deep_tab", SEEDS_TAB))
            if nn_ok:
                methods.append(("deep_nn", SEEDS_NN))
            for m, ns in methods:
                for seed in range(ns):
                    if (env_name, N, m, seed) not in done:
                        jobs.append((env_name, N, m, seed, steps, cfg["eval_steps"]))

    # Longest jobs first.
    jobs.sort(key=lambda j: (j[2] != "deep_nn", j[2] != "deep_tab", -j[1]))
    print(f"{len(ref_jobs)} reference jobs, {len(jobs)} training jobs", flush=True)
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(references, *rj): ("ref",) + rj for rj in ref_jobs}
        futs.update({ex.submit(run_one, *j): j for j in jobs})
        for f in as_completed(futs):
            key = futs[f]
            try:
                out = f.result()
            except Exception as e:  # keep going; report failures
                print("FAILED", key, repr(e), flush=True)
                continue
            if key[0] == "ref":
                results["refs"][f"{key[1]}:{key[2]}"] = out
                print("ref", key[1:3], {k: v for k, v in out.items() if not isinstance(v, list)}, flush=True)
            else:
                results["runs"].append(out)
                print(f"{key[0]} N={key[1]} {key[2]} seed={key[3]} final={out['reward'][-1]:.4f} "
                      f"({out['seconds']:.0f}s)", flush=True)
            tmp = RES.with_suffix(".tmp")
            tmp.write_text(json.dumps(results))
            tmp.replace(RES)  # atomic: an interrupted run never leaves a corrupt file
    print("done", flush=True)


if __name__ == "__main__":
    main()
