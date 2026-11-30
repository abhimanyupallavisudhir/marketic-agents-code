"""Reproducible general (non-economic) RL benchmark suite for DiscreteWideMarket.

Evaluates Wide Markets (via Lagrangian-decomposition casting) against Deep-Sequential,
Deep-Joint, Joint Q-Learning, and Independent Q-Learning (IQL) across five general RL tasks:
  1. Multi-Robot Spatial Gridworld (4x4 with walls, K=1..4)
  2. Multi-Stack Blocks World (Baum 1999 scaled to K=1..4)
  3. Contested-Dock Multi-Robot Assignment & Navigation (3 robots, 3 unit-capacity docks)
  4. Stochastic Multi-Server Queueing & Job Scheduling (4 stochastic queues, 2 GPU/CPU servers)
  5. Stag-Hunt Coordination Gridworld (non-convex failure mode + Coasean firm resolution)

Outputs:
  - results/general_rl_summary.json
  - figures/general_rl_scaling.{pdf,png}
  - figures/general_rl_coupling.{pdf,png}
"""

from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from marketic_agents.general_rl import (
    ContestedDockGridworldMDP,
    DiscreteWideMarket,
    MultiRobotGridworldMDP,
    MultiServerQueueMDP,
    MultiStackBlocksWorldMDP,
    StagHuntGridworldMDP,
)
from marketic_agents.rl_baselines import (
    DeepJointRLMarket,
    DeepSequentialRLMarket,
    IndependentQLearning,
    JointQLearning,
)

ROOT = Path(__file__).resolve().parent.parent
FIG_DIR = ROOT / "figures"
RES_DIR = ROOT / "results"
FIG_DIR.mkdir(exist_ok=True)
RES_DIR.mkdir(exist_ok=True)

plt.rcParams.update(
    {
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.labelsize": 10,
        "legend.fontsize": 8.2,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "figure.dpi": 150,
        "savefig.bbox": "tight",
        "axes.spines.top": False,
        "axes.spines.right": False,
    }
)


# ---------------------------------------------------------------------------
# 1. Multi-Robot Gridworld Scaling (K=1..4)
# ---------------------------------------------------------------------------


def run_multi_robot_gridworld(Ks=(1, 2, 3, 4), n_episodes=150, n_seeds=8) -> dict:
    out = {"Ks": list(Ks), "n_episodes": n_episodes, "n_seeds": n_seeds, "by_K": {}}
    eval_every = 5
    eval_points = list(range(eval_every, n_episodes + 1, eval_every))

    for K in Ks:
        env = MultiRobotGridworldMDP(num_robots=K, grid_size=4, gamma=0.9)
        opt = env.optimal_discounted_return()
        ceil_seq = env.sequential_oracle_ceiling() / opt

        w_final, iql_final, jq_final, ds_final, dj_final = [], [], [], [], []
        w_curves, iql_curves, jq_curves, ds_curves = [], [], [], []

        for seed in range(n_seeds):
            rng = np.random.default_rng(1000 * K + seed)

            # Wide Market
            wm = DiscreteWideMarket(env, init_bid=10.5, lr=0.5, epsilon=0.05, epsilon_decay=0.98)
            wc = []
            for ep in range(1, n_episodes + 1):
                wm.run_episode(12, rng=rng, train=True)
                if ep % eval_every == 0:
                    wc.append(wm.run_episode(12, rng=rng, train=False)["discounted_return"] / opt)
            w_curves.append(wc)
            w_final.append(wc[-1])

            # Independent Q-Learning
            iql = IndependentQLearning(env, lr=0.5, init_q=10.5, epsilon=0.05, epsilon_decay=0.98)
            ic = []
            for ep in range(1, n_episodes + 1):
                iql.run_episode(12, rng=rng, train=True)
                if ep % eval_every == 0:
                    ic.append(iql.run_episode(12, rng=rng, train=False)["discounted_return"] / opt)
            iql_curves.append(ic)
            iql_final.append(ic[-1])

            # Deep-Sequential (1 robot moves per step, horizon 12*K)
            ds = DeepSequentialRLMarket(env, [0, 1, 2, 3, 4], init_bid=11.0, lr=0.45)
            dsc = []
            for ep in range(1, n_episodes + 1):
                res_ds = ds.run_episode(12 * K, rng=rng, episode_idx=ep - 1)
                if ep % eval_every == 0:
                    dsc.append(res_ds["discounted_return"] / opt)
            ds_curves.append(dsc)
            ds_final.append(float(np.mean(dsc[-3:])))

            # Joint Q-Learning (tractable for K <= 3; for K=4, 5^4 = 625 joint actions/step)
            if K <= 3:
                jq = JointQLearning(env, lr=0.4, init_q=10.5 * K, epsilon=0.1, epsilon_decay=0.98)
                jc = []
                for ep in range(1, n_episodes + 1):
                    jq.run_episode(12, rng=rng, train=True)
                    if ep % eval_every == 0:
                        jc.append(jq.run_episode(12, rng=rng, train=False)["discounted_return"] / opt)
                jq_curves.append(jc)
                jq_final.append(jc[-1])
            else:
                jq_curves.append([0.0] * len(eval_points))
                jq_final.append(0.0)

            # Deep-Joint (5^K agents: 5, 25, 125; intractable for K=4 -> 625)
            if K <= 3:
                dj = DeepJointRLMarket(env, [0, 1, 2, 3, 4], init_bid=11.0, lr=0.45)
                last_r = []
                for ep in range(1, n_episodes + 1):
                    res_dj = dj.run_episode(12, rng=rng, episode_idx=ep - 1)
                    if ep > n_episodes - 15:
                        last_r.append(res_dj["discounted_return"] / opt)
                dj_final.append(float(np.mean(last_r)))
            else:
                dj_final.append(0.0)

        out["by_K"][str(K)] = {
            "wide_agents": 5 * K,
            "joint_actions": 5**K,
            "seq_ceiling": float(ceil_seq),
            "wide_mean": float(np.mean(w_final)),
            "wide_std": float(np.std(w_final)),
            "iql_mean": float(np.mean(iql_final)),
            "iql_std": float(np.std(iql_final)),
            "jq_mean": float(np.mean(jq_final)),
            "jq_std": float(np.std(jq_final)),
            "ds_mean": float(np.mean(ds_final)),
            "ds_std": float(np.std(ds_final)),
            "dj_mean": float(np.mean(dj_final)),
            "dj_std": float(np.std(dj_final)),
            "eval_points": eval_points,
            "wide_curve_mean": np.mean(w_curves, axis=0).tolist(),
            "wide_curve_std": np.std(w_curves, axis=0).tolist(),
            "iql_curve_mean": np.mean(iql_curves, axis=0).tolist(),
            "jq_curve_mean": np.mean(jq_curves, axis=0).tolist(),
            "jq_curve_std": np.std(jq_curves, axis=0).tolist(),
            "ds_curve_mean": np.mean(ds_curves, axis=0).tolist(),
            "ds_curve_std": np.std(ds_curves, axis=0).tolist(),
        }
    return out


# ---------------------------------------------------------------------------
# 2. Multi-Stack Blocks World (Baum 1999 scaled to K=1..4)
# ---------------------------------------------------------------------------


def run_multi_stack_blocks(Ks=(1, 2, 3, 4), n_episodes=120, n_seeds=8) -> dict:
    out = {"Ks": list(Ks), "n_episodes": n_episodes, "n_seeds": n_seeds, "by_K": {}}
    for K in Ks:
        env = MultiStackBlocksWorldMDP(num_stacks=K, gamma=0.9)
        opt = env.optimal_discounted_return()
        ceil_seq = env.sequential_oracle_ceiling() / opt

        w_final, ds_final, jq_final = [], [], []
        for seed in range(n_seeds):
            rng = np.random.default_rng(2000 * K + seed)

            wm = DiscreteWideMarket(env, init_bid=11.0, lr=0.5, epsilon=0.05, epsilon_decay=0.98)
            for _ in range(n_episodes):
                wm.run_episode(10, rng=rng, train=True)
            w_final.append(wm.run_episode(10, rng=rng, train=False)["discounted_return"] / opt)

            ds = DeepSequentialRLMarket(env, [0, 1, 2, 3, 4], init_bid=11.0, lr=0.45)
            last_ds = []
            for ep in range(n_episodes):
                r_ds = ds.run_episode(10 * K, rng=rng, episode_idx=ep)["discounted_return"] / opt
                if ep >= n_episodes - 15:
                    last_ds.append(r_ds)
            ds_final.append(float(np.mean(last_ds)))

            if K <= 3:
                jq = JointQLearning(env, lr=0.4, init_q=0.0, epsilon=0.25, epsilon_decay=0.985)
                for _ in range(n_episodes):
                    jq.run_episode(10, rng=rng, train=True)
                jq_final.append(jq.run_episode(10, rng=rng, train=False)["discounted_return"] / opt)
            else:
                jq_final.append(0.0)

        out["by_K"][str(K)] = {
            "seq_ceiling": float(ceil_seq),
            "wide_mean": float(np.mean(w_final)),
            "wide_std": float(np.std(w_final)),
            "ds_mean": float(np.mean(ds_final)),
            "ds_std": float(np.std(ds_final)),
            "jq_mean": float(np.mean(jq_final)),
            "jq_std": float(np.std(jq_final)),
        }
    return out


# ---------------------------------------------------------------------------
# 3. Contested-Dock Multi-Robot Gridworld (Wide vs IQL vs Joint-Q vs Deep-Seq)
# ---------------------------------------------------------------------------


def run_contested_dock(n_episodes=200, n_seeds=10) -> dict:
    env = ContestedDockGridworldMDP(gamma=0.9)
    opt = env.optimal_discounted_return()
    eval_every = 10
    eval_points = list(range(eval_every, n_episodes + 1, eval_every))

    w_curves, iql_curves, jq_curves, ds_curves = [], [], [], []
    for seed in range(n_seeds):
        rng = np.random.default_rng(3000 + seed)

        wm = DiscreteWideMarket(env, init_bid=16.0, lr=0.4, epsilon=0.08, epsilon_decay=0.985)
        wc = []
        for ep in range(1, n_episodes + 1):
            wm.run_episode(3, rng=rng, train=True)
            if ep % eval_every == 0:
                wc.append(float(np.mean([wm.run_episode(3, rng=rng, train=False)["discounted_return"] / opt for _ in range(5)])))
        w_curves.append(wc)

        iql = IndependentQLearning(env, lr=0.35, init_q=16.0, epsilon=0.1, epsilon_decay=0.985)
        ic = []
        for ep in range(1, n_episodes + 1):
            iql.run_episode(3, rng=rng, train=True)
            if ep % eval_every == 0:
                ic.append(float(np.mean([iql.run_episode(3, rng=rng, train=False)["discounted_return"] / opt for _ in range(5)])))
        iql_curves.append(ic)

        jq = JointQLearning(env, lr=0.35, init_q=40.0, epsilon=0.15, epsilon_decay=0.985)
        jc = []
        for ep in range(1, n_episodes + 1):
            jq.run_episode(3, rng=rng, train=True)
            if ep % eval_every == 0:
                jc.append(float(np.mean([jq.run_episode(3, rng=rng, train=False)["discounted_return"] / opt for _ in range(5)])))
        jq_curves.append(jc)

        ds = DeepSequentialRLMarket(env, [0, 1, 2, 3, 4, 5], init_bid=16.0, lr=0.4)
        dsc = []
        for ep in range(1, n_episodes + 1):
            res_ds = ds.run_episode(3, rng=rng, episode_idx=ep - 1)
            if ep % eval_every == 0:
                dsc.append(res_ds["discounted_return"] / opt)
        ds_curves.append(dsc)

    return {
        "eval_points": eval_points,
        "wide_mean": np.mean(w_curves, axis=0).tolist(),
        "wide_std": np.std(w_curves, axis=0).tolist(),
        "iql_mean": np.mean(iql_curves, axis=0).tolist(),
        "iql_std": np.std(iql_curves, axis=0).tolist(),
        "jq_mean": np.mean(jq_curves, axis=0).tolist(),
        "jq_std": np.std(jq_curves, axis=0).tolist(),
        "ds_mean": np.mean(ds_curves, axis=0).tolist(),
        "ds_std": np.std(ds_curves, axis=0).tolist(),
        "wide_final": [float(np.mean([c[-1] for c in w_curves])), float(np.std([c[-1] for c in w_curves]))],
        "iql_final": [float(np.mean([c[-1] for c in iql_curves])), float(np.std([c[-1] for c in iql_curves]))],
        "jq_final": [float(np.mean([c[-1] for c in jq_curves])), float(np.std([c[-1] for c in jq_curves]))],
        "ds_final": [float(np.mean([c[-1] for c in ds_curves])), float(np.std([c[-1] for c in ds_curves]))],
    }


# ---------------------------------------------------------------------------
# 4. Stochastic Multi-Server Queueing & Job Scheduling (4 queues, 2 servers)
# ---------------------------------------------------------------------------


def run_multi_server_queue(n_episodes=150, n_seeds=10) -> dict:
    env = MultiServerQueueMDP(max_q=3, gamma=0.9)
    rng_ref = np.random.default_rng(42)
    ref_rets = []
    for _ in range(100):
        s = env.reset(rng_ref)
        rs = []
        for _ in range(15):
            s, rl, _ = env.step_entities(s, env.myopic_optimal_action(s), rng=rng_ref)
            rs.append(sum(rl))
        ref_rets.append(sum((0.9**t) * r for t, r in enumerate(rs)))
    ref = float(np.mean(ref_rets))

    eval_every = 15
    eval_points = list(range(eval_every, n_episodes + 1, eval_every))
    w_curves, iql_curves, jq_curves, ds_curves = [], [], [], []
    final_prices = []

    for seed in range(n_seeds):
        rng = np.random.default_rng(4000 + seed)

        wm = DiscreteWideMarket(env, init_bid=15.0, lr=0.3, epsilon=0.1, epsilon_decay=0.985)
        wc = []
        for ep in range(1, n_episodes + 1):
            wm.run_episode(15, rng=rng, train=True)
            if ep % eval_every == 0:
                wc.append(float(np.mean([wm.run_episode(15, rng=rng, train=False)["discounted_return"] / ref for _ in range(5)])))
        w_curves.append(wc)
        final_prices.append(wm.last_resource_prices.tolist())

        iql = IndependentQLearning(env, lr=0.3, init_q=15.0, epsilon=0.15, epsilon_decay=0.985)
        ic = []
        for ep in range(1, n_episodes + 1):
            iql.run_episode(15, rng=rng, train=True)
            if ep % eval_every == 0:
                ic.append(float(np.mean([iql.run_episode(15, rng=rng, train=False)["discounted_return"] / ref for _ in range(5)])))
        iql_curves.append(ic)

        jq = JointQLearning(env, lr=0.3, init_q=30.0, epsilon=0.2, epsilon_decay=0.985)
        jc = []
        for ep in range(1, n_episodes + 1):
            jq.run_episode(15, rng=rng, train=True)
            if ep % eval_every == 0:
                jc.append(float(np.mean([jq.run_episode(15, rng=rng, train=False)["discounted_return"] / ref for _ in range(5)])))
        jq_curves.append(jc)

        ds = DeepSequentialRLMarket(env, [0, 1, 2], init_bid=15.0, lr=0.3)
        dsc = []
        for ep in range(1, n_episodes + 1):
            res_ds = ds.run_episode(15, rng=rng, episode_idx=ep - 1)
            if ep % eval_every == 0:
                dsc.append(res_ds["discounted_return"] / ref)
        ds_curves.append(dsc)

    return {
        "eval_points": eval_points,
        "ref_return": ref,
        "wide_mean": np.mean(w_curves, axis=0).tolist(),
        "wide_std": np.std(w_curves, axis=0).tolist(),
        "iql_mean": np.mean(iql_curves, axis=0).tolist(),
        "iql_std": np.std(iql_curves, axis=0).tolist(),
        "jq_mean": np.mean(jq_curves, axis=0).tolist(),
        "jq_std": np.std(jq_curves, axis=0).tolist(),
        "ds_mean": np.mean(ds_curves, axis=0).tolist(),
        "ds_std": np.std(ds_curves, axis=0).tolist(),
        "wide_final": [float(np.mean([c[-1] for c in w_curves])), float(np.std([c[-1] for c in w_curves]))],
        "iql_final": [float(np.mean([c[-1] for c in iql_curves])), float(np.std([c[-1] for c in iql_curves]))],
        "jq_final": [float(np.mean([c[-1] for c in jq_curves])), float(np.std([c[-1] for c in jq_curves]))],
        "ds_final": [float(np.mean([c[-1] for c in ds_curves])), float(np.std([c[-1] for c in ds_curves]))],
        "mean_server_prices": np.mean(final_prices, axis=0).tolist(),
    }


# ---------------------------------------------------------------------------
# 5. Stag-Hunt Non-Convex Coordination Failure Mode + Coasean Firm Fix
# ---------------------------------------------------------------------------


def run_stag_hunt(n_episodes=120, n_seeds=15) -> dict:
    env = StagHuntGridworldMDP(stag_reward=20.0, hare_reward=6.0, gamma=0.9)
    spot_s, firm_s, iql_s, jq_s = [], [], [], []
    for seed in range(n_seeds):
        rng = np.random.default_rng(5000 + seed)

        wm_sp = DiscreteWideMarket(env, init_bid=0.0, lr=0.4, epsilon=0.25, epsilon_decay=0.97)
        for _ in range(n_episodes):
            wm_sp.run_episode(6, rng=rng, train=True)
        spot_s.append(wm_sp.run_episode(6, rng=rng, train=False)["total_reward"])

        wm_fm = DiscreteWideMarket(
            env,
            init_bid=0.0,
            lr=0.4,
            epsilon=0.25,
            epsilon_decay=0.97,
            coasean_traders=[env.make_coasean_stag_trader(init_bid=0.0)],
        )
        for _ in range(n_episodes):
            wm_fm.run_episode(6, rng=rng, train=True)
        firm_s.append(wm_fm.run_episode(6, rng=rng, train=False)["total_reward"])

        iql = IndependentQLearning(env, lr=0.4, init_q=0.0, epsilon=0.25, epsilon_decay=0.97)
        for _ in range(n_episodes):
            iql.run_episode(6, rng=rng, train=True)
        iql_s.append(iql.run_episode(6, rng=rng, train=False)["total_reward"])

        jq = JointQLearning(env, lr=0.4, init_q=0.0, epsilon=0.25, epsilon_decay=0.97)
        for _ in range(n_episodes):
            jq.run_episode(6, rng=rng, train=True)
        jq_s.append(jq.run_episode(6, rng=rng, train=False)["total_reward"])

    return {
        "n_seeds": n_seeds,
        "spot_wide": [float(np.mean(spot_s)), float(np.std(spot_s))],
        "iql": [float(np.mean(iql_s)), float(np.std(iql_s))],
        "joint_q": [float(np.mean(jq_s)), float(np.std(jq_s))],
        "coasean_wide": [float(np.mean(firm_s)), float(np.std(firm_s))],
    }


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------


def plot_general_rl_scaling(res_grid: dict, res_bw: dict) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 3.8))
    Ks = np.array(res_grid["Ks"])

    # Panel A: Multi-Robot Gridworld scaling
    ax = axes[0]
    ax.errorbar(
        Ks,
        [res_grid["by_K"][str(k)]["wide_mean"] for k in Ks],
        yerr=[res_grid["by_K"][str(k)]["wide_std"] for k in Ks],
        marker="o", lw=2.2, capsize=3, color="#1b7837", label="Wide Market ($5K$ agents)",
    )
    ax.errorbar(
        Ks,
        [res_grid["by_K"][str(k)]["iql_mean"] for k in Ks],
        yerr=[res_grid["by_K"][str(k)]["iql_std"] for k in Ks],
        marker="D", lw=1.6, ls="--", capsize=3, color="#762a83", label="IQL (decoupled)",
    )
    ax.errorbar(
        Ks[:3],
        [res_grid["by_K"][str(k)]["jq_mean"] for k in Ks[:3]],
        yerr=[res_grid["by_K"][str(k)]["jq_std"] for k in Ks[:3]],
        marker="s", lw=2.0, capsize=3, color="#2166ac", label="Joint Q-Learning ($5^K$ acts)",
    )
    ax.errorbar(
        Ks,
        [res_grid["by_K"][str(k)]["ds_mean"] for k in Ks],
        yerr=[res_grid["by_K"][str(k)]["ds_std"] for k in Ks],
        marker="^", lw=2.0, capsize=3, color="#b2182b", label="Deep-Sequential",
    )
    ax.plot(
        Ks,
        [res_grid["by_K"][str(k)]["seq_ceiling"] for k in Ks],
        ls=":", lw=1.4, color="#b2182b", alpha=0.75, label="Deep-Seq. oracle ceiling",
    )
    ax.set_xlabel("Number of robots $K$")
    ax.set_ylabel("Normalized discounted return")
    ax.set_title("(a) Multi-Robot Gridworld ($4\\times 4$, walls)")
    ax.set_xticks(Ks)
    ax.set_ylim(-0.05, 1.08)
    ax.grid(alpha=0.25)
    ax.legend(loc="center right", bbox_to_anchor=(1.0, 0.42), frameon=True, framealpha=0.92, edgecolor="none")

    # Panel B: Multi-Stack Blocks World (Baum 1999 scaled)
    ax = axes[1]
    Ks_b = np.array(res_bw["Ks"])
    ax.errorbar(
        Ks_b,
        [res_bw["by_K"][str(k)]["wide_mean"] for k in Ks_b],
        yerr=[res_bw["by_K"][str(k)]["wide_std"] for k in Ks_b],
        marker="o", lw=2.2, capsize=3, color="#1b7837", label="Wide Market",
    )
    ax.errorbar(
        Ks_b[:3],
        [res_bw["by_K"][str(k)]["jq_mean"] for k in Ks_b[:3]],
        yerr=[res_bw["by_K"][str(k)]["jq_std"] for k in Ks_b[:3]],
        marker="s", lw=2.0, capsize=3, color="#2166ac", label="Joint Q-Learning",
    )
    ax.errorbar(
        Ks_b,
        [res_bw["by_K"][str(k)]["ds_mean"] for k in Ks_b],
        yerr=[res_bw["by_K"][str(k)]["ds_std"] for k in Ks_b],
        marker="^", lw=2.0, capsize=3, color="#b2182b", label="Deep-Seq. (Hayek)",
    )
    ax.plot(
        Ks_b,
        [res_bw["by_K"][str(k)]["seq_ceiling"] for k in Ks_b],
        ls=":", lw=1.4, color="#b2182b", alpha=0.75, label="Deep-Seq. oracle ceiling",
    )
    ax.set_xlabel("Number of parallel stacks $K$")
    ax.set_ylabel("Normalized discounted return")
    ax.set_title("(b) Multi-Stack Blocks World (Baum)")
    ax.set_xticks(Ks_b)
    ax.set_ylim(-0.05, 1.08)
    ax.grid(alpha=0.25)
    ax.legend(loc="lower left", bbox_to_anchor=(0.02, 0.02), frameon=True, framealpha=0.92, edgecolor="none")

    # Panel C: Learning curves on Multi-Robot Gridworld at K=3
    ax = axes[2]
    d3 = res_grid["by_K"]["3"]
    ep_x = np.array(d3["eval_points"])
    for key, col, lbl in [
        ("wide", "#1b7837", "Wide Market (15 agents)"),
        ("ds", "#b2182b", "Deep-Sequential (15 agents)"),
        ("jq", "#2166ac", "Joint Q-Learning (125 acts)"),
    ]:
        mu = np.array(d3[f"{key}_curve_mean"])
        sd = np.array(d3[f"{key}_curve_std"])
        ax.plot(ep_x, mu, lw=2.0, color=col, label=lbl)
        ax.fill_between(ep_x, mu - sd, mu + sd, color=col, alpha=0.18)
    ax.axhline(1.0, ls=":", color="black", lw=1)
    ax.set_xlabel("Training episode")
    ax.set_ylabel("Normalized discounted return")
    ax.set_title("(c) Gridworld learning curves ($K=3$)")
    ax.set_ylim(-0.05, 1.08)
    ax.grid(alpha=0.25)
    ax.legend(loc="center right", bbox_to_anchor=(1.0, 0.55), frameon=True, framealpha=0.92, edgecolor="none")

    fig.tight_layout()
    fig.savefig(FIG_DIR / "general_rl_scaling.pdf")
    fig.savefig(FIG_DIR / "general_rl_scaling.png")
    plt.close(fig)


def plot_general_rl_coupling(res_dock: dict, res_queue: dict, res_stag: dict) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 3.8))

    # Panel A: Contested-Dock Multi-Robot Gridworld
    ax = axes[0]
    ep_d = np.array(res_dock["eval_points"])
    for key, col, lbl in [
        ("wide", "#1b7837", "Wide Market (priced docks)"),
        ("iql", "#762a83", "IQL (uncoordinated)"),
        ("ds", "#b2182b", "Deep-Sequential"),
        ("jq", "#2166ac", "Joint Q-Learning"),
    ]:
        mu = np.array(res_dock[f"{key}_mean"])
        sd = np.array(res_dock[f"{key}_std"])
        ax.plot(ep_d, mu, lw=2.0, color=col, label=lbl)
        ax.fill_between(ep_d, mu - sd, mu + sd, color=col, alpha=0.16)
    ax.axhline(1.0, ls=":", color="black", lw=1)
    ax.set_xlabel("Training episode")
    ax.set_ylabel("Normalized discounted return")
    ax.set_title("(a) Contested-Dock Warehouse (3 robots)")
    ax.set_ylim(-0.03, 1.08)
    ax.grid(alpha=0.25)
    ax.legend(loc="center right", bbox_to_anchor=(1.0, 0.30), frameon=True, framealpha=0.92, edgecolor="none")

    # Panel B: Stochastic Multi-Server Queue Scheduling
    ax = axes[1]
    ep_q = np.array(res_queue["eval_points"])
    for key, col, lbl in [
        ("wide", "#1b7837", "Wide Market (priced servers)"),
        ("iql", "#762a83", "IQL (uncoordinated)"),
        ("jq", "#2166ac", "Joint Q-Learning"),
        ("ds", "#b2182b", "Deep-Sequential"),
    ]:
        mu = np.array(res_queue[f"{key}_mean"])
        sd = np.array(res_queue[f"{key}_std"])
        ax.plot(ep_q, mu, lw=2.0, color=col, label=lbl)
        ax.fill_between(ep_q, mu - sd, mu + sd, color=col, alpha=0.16)
    ax.axhline(1.0, ls=":", color="black", lw=1)
    ax.set_xlabel("Training episode")
    ax.set_ylabel("Return / bipartite-matching oracle")
    ax.set_title("(b) Stochastic Queue Scheduling (4Q, 2S)")
    ax.set_ylim(0.10, 1.08)
    ax.grid(alpha=0.25)
    ax.legend(loc="lower right", frameon=True, framealpha=0.92, edgecolor="none")

    # Panel C: Stag-Hunt Coordination (Failure Mode + Coasean Firm)
    ax = axes[2]
    labels = ["Spot Wide\n(no firm)", "IQL", "Joint-Q", "Wide +\nCoasean firm"]
    means = [
        res_stag["spot_wide"][0],
        res_stag["iql"][0],
        res_stag["joint_q"][0],
        res_stag["coasean_wide"][0],
    ]
    stds = [
        res_stag["spot_wide"][1],
        res_stag["iql"][1],
        res_stag["joint_q"][1],
        res_stag["coasean_wide"][1],
    ]
    colors = ["#e08214", "#762a83", "#2166ac", "#1b7837"]
    x = np.arange(len(labels))
    bars = ax.bar(x, means, yerr=stds, capsize=4, color=colors, alpha=0.88, width=0.58)
    ax.axhline(20.0, ls=":", color="black", lw=1.1, label="Global optimum (Stag = 20)")
    ax.axhline(12.0, ls="--", color="#b2182b", lw=1.1, label="Safe equilibrium (Hare = 12)")
    for b, m, s in zip(bars, means, stds):
        ax.text(b.get_x() + b.get_width() / 2, m + s + 0.45, f"{m:.1f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.5)
    ax.set_ylabel("Episode total reward")
    ax.set_title("(c) Stag-Hunt coordination & Coasean firm")
    ax.set_ylim(0, 24.5)
    ax.grid(axis="y", alpha=0.25)
    ax.legend(loc="lower right", frameon=True, framealpha=0.92, edgecolor="none")

    fig.tight_layout()
    fig.savefig(FIG_DIR / "general_rl_coupling.pdf")
    fig.savefig(FIG_DIR / "general_rl_coupling.png")
    plt.close(fig)


def main() -> None:
    print("1/5 Running Multi-Robot Gridworld (K=1..4)...")
    res_grid = run_multi_robot_gridworld()

    print("2/5 Running Multi-Stack Blocks World (K=1..4)...")
    res_bw = run_multi_stack_blocks()

    print("3/5 Running Contested-Dock Multi-Robot Warehouse...")
    res_dock = run_contested_dock()

    print("4/5 Running Stochastic Multi-Server Queue Scheduling...")
    res_queue = run_multi_server_queue()

    print("5/5 Running Stag-Hunt Coordination + Coasean Firm...")
    res_stag = run_stag_hunt()

    plot_general_rl_scaling(res_grid, res_bw)
    plot_general_rl_coupling(res_dock, res_queue, res_stag)

    summary = {
        "multi_robot_gridworld": res_grid,
        "multi_stack_blocks": res_bw,
        "contested_dock": res_dock,
        "multi_server_queue": res_queue,
        "stag_hunt": res_stag,
    }
    with open(RES_DIR / "general_rl_summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    print("\n=== GENERAL RL BENCHMARK SUMMARY ===")
    print("-- Multi-Robot Gridworld (4x4, walls) --")
    for k in res_grid["Ks"]:
        d = res_grid["by_K"][str(k)]
        print(
            f"  K={k}: Wide={d['wide_mean']:.3f}+-{d['wide_std']:.3f} | "
            f"IQL={d['iql_mean']:.3f}+-{d['iql_std']:.3f} | "
            f"Joint-Q={d['jq_mean']:.3f}+-{d['jq_std']:.3f} | "
            f"Deep-Joint={d['dj_mean']:.3f}+-{d['dj_std']:.3f} | "
            f"Deep-Seq={d['ds_mean']:.3f}+-{d['ds_std']:.3f} (ceil={d['seq_ceiling']:.3f})"
        )
    print("-- Multi-Stack Blocks World (Baum 1999 scaled) --")
    for k in res_bw["Ks"]:
        d = res_bw["by_K"][str(k)]
        print(
            f"  K={k}: Wide={d['wide_mean']:.3f}+-{d['wide_std']:.3f} | "
            f"Joint-Q={d['jq_mean']:.3f}+-{d['jq_std']:.3f} | "
            f"Deep-Seq={d['ds_mean']:.3f}+-{d['ds_std']:.3f} (ceil={d['seq_ceiling']:.3f})"
        )
    print(
        f"-- Contested-Dock Warehouse (3 robots, 3 unit docks): "
        f"Wide={res_dock['wide_final'][0]:.3f}+-{res_dock['wide_final'][1]:.3f} | "
        f"IQL={res_dock['iql_final'][0]:.3f}+-{res_dock['iql_final'][1]:.3f} | "
        f"Joint-Q={res_dock['jq_final'][0]:.3f}+-{res_dock['jq_final'][1]:.3f} | "
        f"Deep-Seq={res_dock['ds_final'][0]:.3f}+-{res_dock['ds_final'][1]:.3f}"
    )
    print(
        f"-- Stochastic Multi-Server Queue (4Q, 2S): "
        f"Wide={res_queue['wide_final'][0]:.3f}+-{res_queue['wide_final'][1]:.3f} "
        f"(prices={np.round(res_queue['mean_server_prices'], 2)}) | "
        f"IQL={res_queue['iql_final'][0]:.3f}+-{res_queue['iql_final'][1]:.3f} | "
        f"Joint-Q={res_queue['jq_final'][0]:.3f}+-{res_queue['jq_final'][1]:.3f} | "
        f"Deep-Seq={res_queue['ds_final'][0]:.3f}+-{res_queue['ds_final'][1]:.3f}"
    )
    print(
        f"-- Stag-Hunt (zero-init, {res_stag['n_seeds']} seeds): "
        f"Spot-Wide={res_stag['spot_wide'][0]:.2f}+-{res_stag['spot_wide'][1]:.2f} | "
        f"IQL={res_stag['iql'][0]:.2f}+-{res_stag['iql'][1]:.2f} | "
        f"Joint-Q={res_stag['joint_q'][0]:.2f}+-{res_stag['joint_q'][1]:.2f} | "
        f"Wide+Coasean={res_stag['coasean_wide'][0]:.2f}+-{res_stag['coasean_wide'][1]:.2f}"
    )


if __name__ == "__main__":
    main()
