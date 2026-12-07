"""Multi-resource coupled RL: Wide Market vs. controlled MARL baselines.

For each method a grid of (step size, initial value, exploration) is tuned on
10 seeds; the best configuration is then reported on 30 fresh seeds. The
binding-budget Wide Market reuses the best non-binding configuration and tunes
only (initial wealth, stake fraction). Returns are normalised by the exact
optimum. Writes results/coupled_rl.json and results/coupled_table.tex.

    python experiments/run_coupled_rl.py --workers 8
"""

from __future__ import annotations

import argparse
import itertools
import json
import os
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from marketic_agents.coupled_envs import ContestedDockMDP, ServerQueueMDP
from marketic_agents.coupled_rl import METHODS, Schedule, evaluate, run_episode

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "coupled_rl.json"
TABLE = ROOT / "results" / "coupled_table.tex"

ENVS = {
    "dock": dict(make=ContestedDockMDP, episodes=200, n_eval=5, inits=(0.0, 16.0, 40.0)),
    "queue": dict(make=ServerQueueMDP, episodes=150, n_eval=20, inits=(0.0, 15.0, 50.0)),
}
LRS = (0.1, 0.3, 0.5)
EPS = (0.05, 0.2)
TUNE_SEEDS = range(10)
EVAL_SEEDS = range(100, 130)
BUDGET_GRID = list(itertools.product((1.0, 5.0, 25.0), (0.25, 1.0)))
ORDER = ["wide", "ciql_feasible", "ciql_max", "iql", "cvdn", "vdn", "joint_q"]

_OPT: dict[str, float] = {}


def optimum(env_name: str) -> float:
    if env_name not in _OPT:
        _OPT[env_name] = ENVS[env_name]["make"]().optimal_value()
    return _OPT[env_name]


def run_one(job):
    env_name, method, cfg, seed = job
    spec = ENVS[env_name]
    env = spec["make"]()
    rng = np.random.default_rng(seed)
    lr, init, eps, budget, stake = cfg
    if method == "joint_q":
        init *= env.num_entities  # joint values sum over entities
    sched = Schedule(lr=lr, init=init, eps=eps)
    kw = dict(budget=budget, stake=stake) if method == "wide_budget" else {}
    learner = METHODS["wide" if method == "wide_budget" else method](env, sched, **kw)
    for _ in range(spec["episodes"]):
        run_episode(learner, env, rng)
    score = evaluate(learner, env, rng, spec["n_eval"]) / optimum(env_name)
    extra = {}
    if method == "wide_budget":
        extra["final_wealth"] = learner.total_wealth()
    if method == "wide" and env_name == "queue":
        mus = [learner.clear(env.reset(rng), rng)[2]]
        extra["resource_prices"] = [float(x) for x in mus[0]]
    return job, float(score), extra


def grid(env_name):
    return [(lr, init, eps, 0.0, 0.0) for lr in LRS for init in ENVS[env_name]["inits"] for eps in EPS]


def run_jobs(jobs, workers):
    with Pool(workers) as pool:
        return list(pool.imap_unordered(run_one, jobs, chunksize=1))


def best_config(results, env_name, method):
    scores = {}
    for (e, m, cfg, _), sc, _ in results:
        if e == env_name and m == method:
            scores.setdefault(cfg, []).append(sc)
    cfg = max(scores, key=lambda c: (np.mean(scores[c]), -np.std(scores[c])))
    return cfg, float(np.mean(scores[cfg]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    args = ap.parse_args()
    t0 = time.time()
    out = {"optimum": {e: optimum(e) for e in ENVS}, "tuning": {}, "eval": {}}

    # 1. tune every method on every environment
    jobs = [(e, m, cfg, s) for e in ENVS for m in ORDER for cfg in grid(e) for s in TUNE_SEEDS]
    tuned = run_jobs(jobs, args.workers)
    best = {(e, m): best_config(tuned, e, m) for e in ENVS for m in ORDER}
    print(f"tuning done ({time.time() - t0:.0f}s)", flush=True)

    # 2. binding budgets: reuse the best Wide schedule, tune (w0, stake)
    bjobs = []
    for e in ENVS:
        lr, init, eps, _, _ = best[(e, "wide")][0]
        bjobs += [(e, "wide_budget", (lr, init, eps, w0, st), s)
                  for w0, st in BUDGET_GRID for s in TUNE_SEEDS]
    btuned = run_jobs(bjobs, args.workers)
    for e in ENVS:
        best[(e, "wide_budget")] = best_config(btuned, e, "wide_budget")
    print(f"budget tuning done ({time.time() - t0:.0f}s)", flush=True)

    # 3. evaluate best configurations on fresh seeds
    methods = ORDER + ["wide_budget"]
    ejobs = [(e, m, best[(e, m)][0], s) for e in ENVS for m in methods for s in EVAL_SEEDS]
    evals = run_jobs(ejobs, args.workers)
    for e in ENVS:
        out["eval"][e] = {}
        for m in methods:
            rows = [(sc, ex) for (ee, mm, _, _), sc, ex in evals if ee == e and mm == m]
            sc = np.array([r[0] for r in rows])
            lr, init, eps, w0, st = best[(e, m)][0]
            rec = dict(mean=float(sc.mean()), std=float(sc.std()), sem=float(sc.std() / np.sqrt(sc.size)),
                       solved=float(np.mean(sc > 0.999)), scores=sc.tolist(),
                       config=dict(lr=lr, init=init, eps=eps, w0=w0, stake=st),
                       tune_score=best[(e, m)][1])
            if m == "wide_budget":
                rec["final_wealth_median"] = float(np.median([r[1]["final_wealth"] for r in rows]))
            if m == "wide" and e == "queue":
                rec["resource_prices_mean"] = np.mean([r[1]["resource_prices"] for r in rows], axis=0).tolist()
            out["eval"][e][m] = rec
            print(f"{e:6s} {m:14s} {sc.mean():.3f} ± {sc.std():.3f}  cfg={best[(e, m)][0]}", flush=True)
    out["tuning"] = {f"{e}/{m}": dict(config=list(c), score=s) for (e, m), (c, s) in best.items()}
    out["seconds"] = time.time() - t0
    OUT.parent.mkdir(exist_ok=True)
    tmp = OUT.with_suffix(".tmp")
    tmp.write_text(json.dumps(out, indent=1))
    tmp.replace(OUT)
    write_table(out)
    print(f"done ({out['seconds']:.0f}s)")


LABELS = {
    "wide": "Wide Market",
    "wide_budget": "Wide Market, binding budgets",
    "ciql_feasible": "Constrained IQL, feasible bootstrap",
    "ciql_max": "Constrained IQL, max bootstrap",
    "iql": "IQL",
    "cvdn": "Constrained VDN",
    "vdn": "VDN",
    "joint_q": "Joint Q-learning",
}


def write_table(out):
    lines = [r"\begin{tabular}{@{}lcc@{}}", r"\toprule",
             r"Method & Contested docks & Server queues \\", r"\midrule"]
    for m in ["wide", "wide_budget", "ciql_feasible", "ciql_max", "iql", "cvdn", "vdn", "joint_q"]:
        cells = []
        for e in ENVS:
            r = out["eval"][e][m]
            best_mean = max(v["mean"] for k, v in out["eval"][e].items())
            s = f"{r['mean']:.3f} \\pm {r['sem']:.3f}"
            cells.append(f"$\\mathbf{{{s}}}$" if r["mean"] >= best_mean - 1e-12 else f"${s}$")
        lines.append(f"{LABELS[m]} & {cells[0]} & {cells[1]} \\\\")
        if m == "wide_budget":
            lines.append(r"\midrule")
    lines += [r"\bottomrule", r"\end{tabular}"]
    TABLE.write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
