"""Diagnose DQN (neural Deep Market) on multi-robot FrozenLake N=1/4: hyperparameter variants."""
import json, sys, time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT))
from marketic_agents.entity_envs import make_env
from marketic_agents.entity_rl import DeepMarketNeural, train

VARIANTS = {
    "base": {}, "lr1e-3": dict(lr=1e-3), "lr2.5e-4_t2000": dict(lr=2.5e-4, target_every=2000),
    "batch256": dict(batch=256), "h64": dict(hidden=64), "t250": dict(target_every=250),
}

def run(args):
    N, name, seed = args
    env = make_env("frozenlake", N)
    t0 = time.time()
    L = DeepMarketNeural(env, 200_000, seed=seed, **VARIANTS[name])
    out = train(env, L, 200_000, seed, eval_steps=5000, final_eval_steps=20000)
    s = env.reset(np.random.default_rng(0))
    q = L._qvals(L.space.features(s)); m = L.space.mask(s)
    return dict(N=N, v=name, seed=seed, final=out["final"], curve=out["reward"],
                q_start=q[m].tolist(), sec=time.time() - t0)

if __name__ == "__main__":
    jobs = [(1, v, 0) for v in VARIANTS] + [(1, "base", 1), (4, "base", 0)]
    with ProcessPoolExecutor(8) as ex:
        res = list(ex.map(run, jobs))
    for r in res:
        print(r["N"], r["v"], r["seed"], round(r["final"], 4), np.round(r["q_start"], 3), int(r["sec"]))
    Path(sys.argv[1]).write_text(json.dumps(res))
