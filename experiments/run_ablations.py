"""Controlled CTDE (VDN / Constrained-VDN / Constrained-IQL) & Binding-Budget Ablations.

Isolates:
  1. Pure effect of Lagrangian price backpropagation vs. identical capacity constraints
     without price backpropagation (Constrained-IQL) and CTDE team TD (Constrained-VDN, VDN).
  2. Exploration-vs-solvency trade-off under true hard binding budgets (zero wealth floor,
     w0=2.0..5.0, Kelly fractional staking) on dense-reward Queueing vs. sparse Contested-Dock.

Outputs:
  - results/ablations_summary.json
  - figures/general_rl_ablations.{pdf,png}
"""

from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from marketic_agents import (
    ConstrainedIQL,
    ContestedDockGridworldMDP,
    DiscreteWideMarket,
    IndependentQLearning,
    MultiServerQueueMDP,
    ValueDecompositionNetwork,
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
        "legend.fontsize": 8.0,
        "xtick.labelsize": 8.8,
        "ytick.labelsize": 9,
        "figure.dpi": 150,
        "savefig.bbox": "tight",
        "axes.spines.top": False,
        "axes.spines.right": False,
    }
)


def run_dock_ablations(n_episodes: int = 200, n_seeds: int = 10) -> dict:
    env = ContestedDockGridworldMDP(gamma=0.9)
    opt = env.optimal_discounted_return()

    methods = {
        "wide_nonbind": lambda: DiscreteWideMarket(env, init_bid=16.0, lr=0.4, epsilon=0.08, epsilon_decay=0.985),
        "constrained_iql": lambda: ConstrainedIQL(env, lr=0.4, init_q=16.0, epsilon=0.1, epsilon_decay=0.985),
        "constrained_vdn": lambda: ValueDecompositionNetwork(env, lr=0.5, init_q=10.0, epsilon=0.15, epsilon_decay=0.985, constrained=True),
        "vdn": lambda: ValueDecompositionNetwork(env, lr=0.5, init_q=10.0, epsilon=0.15, epsilon_decay=0.985, constrained=False),
        "iql": lambda: IndependentQLearning(env, lr=0.35, init_q=16.0, epsilon=0.1, epsilon_decay=0.985),
        "wide_binding": lambda: DiscreteWideMarket(
            env, init_bid=16.0, lr=0.4, initial_wealth=5.0, epsilon=0.08, epsilon_decay=0.985,
            enforce_hard_budget=True, risk_fraction=0.25,
        ),
    }

    out = {"n_episodes": n_episodes, "n_seeds": n_seeds, "results": {}}
    for key, ctor in methods.items():
        scores = []
        for seed in range(n_seeds):
            rng = np.random.default_rng(700 + seed)
            ag = ctor()
            for _ in range(n_episodes):
                ag.run_episode(3, rng=rng, train=True)
            scores.append(
                float(np.mean([ag.run_episode(3, rng=rng, train=False)["discounted_return"] / opt for _ in range(5)]))
            )
        out["results"][key] = [float(np.mean(scores)), float(np.std(scores))]
    return out


def run_queue_ablations(n_episodes: int = 150, n_seeds: int = 6) -> dict:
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

    methods = {
        "wide_nonbind": (n_episodes, lambda: DiscreteWideMarket(env, init_bid=15.0, lr=0.3, epsilon=0.1, epsilon_decay=0.985)),
        "wide_binding": (
            50,
            lambda: DiscreteWideMarket(
                env, init_bid=15.0, lr=0.3, initial_wealth=2.0, epsilon=0.1, epsilon_decay=0.985,
                enforce_hard_budget=True, risk_fraction=0.25,
            ),
        ),
        "constrained_vdn": (n_episodes, lambda: ValueDecompositionNetwork(env, lr=0.3, init_q=0.0, epsilon=0.2, epsilon_decay=0.985, constrained=True)),
        "constrained_iql": (n_episodes, lambda: ConstrainedIQL(env, lr=0.3, init_q=15.0, epsilon=0.15, epsilon_decay=0.985)),
        "vdn": (n_episodes, lambda: ValueDecompositionNetwork(env, lr=0.3, init_q=0.0, epsilon=0.2, epsilon_decay=0.985, constrained=False)),
        "iql": (n_episodes, lambda: IndependentQLearning(env, lr=0.3, init_q=15.0, epsilon=0.15, epsilon_decay=0.985)),
    }

    out = {"ref": ref, "n_seeds": n_seeds, "results": {}, "binding_trajectory": {}}
    for key, (eps_n, ctor) in methods.items():
        scores = []
        traj_scores = []
        traj_max_w = []
        for seed in range(n_seeds):
            rng = np.random.default_rng(800 + seed)
            ag = ctor()
            if key == "wide_binding":
                sc_t, w_t = [], []
                for ep in range(1, eps_n + 1):
                    ag.run_episode(15, rng=rng, train=True)
                    if ep % 10 == 0:
                        sc_t.append(float(np.mean([ag.run_episode(15, rng=rng, train=False)["discounted_return"] / ref for _ in range(3)])))
                        w_t.append(float(max(ag.wealths.values())))
                traj_scores.append(sc_t)
                traj_max_w.append(w_t)
                scores.append(sc_t[-1])
            else:
                for _ in range(eps_n):
                    ag.run_episode(15, rng=rng, train=True)
                scores.append(
                    float(np.mean([ag.run_episode(15, rng=rng, train=False)["discounted_return"] / ref for _ in range(5)]))
                )
        out["results"][key] = [float(np.mean(scores)), float(np.std(scores))]
        if key == "wide_binding":
            out["binding_trajectory"] = {
                "episodes": list(range(10, eps_n + 1, 10)),
                "score_mean": np.mean(traj_scores, axis=0).tolist(),
                "score_std": np.std(traj_scores, axis=0).tolist(),
                "max_wealth_mean": np.mean(traj_max_w, axis=0).tolist(),
            }
    return out


def plot_ablations(res_dock: dict, res_queue: dict) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 3.8))

    # Panel A: Contested-Dock Warehouse controlled comparison
    ax = axes[0]
    order_d = [
        ("wide_nonbind", "Wide\n(non-bind)", "#1b7837"),
        ("constrained_iql", "Constr.\nIQL", "#2166ac"),
        ("iql", "IQL", "#762a83"),
        ("constrained_vdn", "Constr.\nVDN", "#4393c3"),
        ("vdn", "VDN", "#9970ab"),
        ("wide_binding", "Wide\n(hard $w_0$)", "#e08214"),
    ]
    x = np.arange(len(order_d))
    means = [res_dock["results"][k][0] for k, _, _ in order_d]
    stds = [res_dock["results"][k][1] for k, _, _ in order_d]
    cols = [c for _, _, c in order_d]
    bars = ax.bar(x, means, yerr=stds, capsize=3, color=cols, alpha=0.88, width=0.62)
    ax.axhline(1.0, ls=":", color="black", lw=1)
    for b, m, s in zip(bars, means, stds):
        ax.text(b.get_x() + b.get_width() / 2, min(1.09, m + s + 0.025), f"{m:.2f}", ha="center", va="bottom", fontsize=7.8, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl, _ in order_d], fontsize=7.8)
    ax.set_ylabel("Normalized discounted return")
    ax.set_title("(a) Contested-Dock: price backprop ablation")
    ax.set_ylim(0, 1.18)
    ax.grid(axis="y", alpha=0.25)

    # Panel B: Stochastic Queue Scheduling controlled comparison
    ax = axes[1]
    order_q = [
        ("wide_nonbind", "Wide\n(non-bind)", "#1b7837"),
        ("wide_binding", "Wide\n(hard $w_0$)", "#5aae61"),
        ("constrained_vdn", "Constr.\nVDN", "#4393c3"),
        ("constrained_iql", "Constr.\nIQL", "#2166ac"),
        ("vdn", "VDN", "#9970ab"),
        ("iql", "IQL", "#762a83"),
    ]
    x = np.arange(len(order_q))
    means_q = [res_queue["results"][k][0] for k, _, _ in order_q]
    stds_q = [res_queue["results"][k][1] for k, _, _ in order_q]
    cols_q = [c for _, _, c in order_q]
    bars_q = ax.bar(x, means_q, yerr=stds_q, capsize=3, color=cols_q, alpha=0.88, width=0.62)
    ax.axhline(1.0, ls=":", color="black", lw=1)
    for b, m, s in zip(bars_q, means_q, stds_q):
        ax.text(b.get_x() + b.get_width() / 2, min(1.09, m + s + 0.02), f"{m:.2f}", ha="center", va="bottom", fontsize=7.8, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl, _ in order_q], fontsize=7.8)
    ax.set_ylabel("Return / bipartite-matching oracle")
    ax.set_title("(b) Queueing: CTDE & hard-budget ablations")
    ax.set_ylim(0.45, 1.16)
    ax.grid(axis="y", alpha=0.25)

    # Panel C: Binding-budget wealth compounding on dense Queueing (dual axis!)
    ax = axes[2]
    tr = res_queue["binding_trajectory"]
    eps = np.array(tr["episodes"])
    mu = np.array(tr["score_mean"])
    sd = np.array(tr["score_std"])
    l1 = ax.plot(eps, mu, lw=2.2, color="#1b7837", marker="o", ms=4, label="Hard-budget return ($w_0=2$)")
    ax.fill_between(eps, mu - sd, mu + sd, color="#1b7837", alpha=0.18)
    ax.axhline(res_queue["results"]["constrained_vdn"][0], ls="--", color="#4393c3", lw=1.3, label="Constrained-VDN (150 eps)")
    ax.set_xlabel("Training episode (Queueing)")
    ax.set_ylabel("Normalized return", color="#1b7837")
    ax.set_ylim(0.55, 1.05)
    ax.grid(alpha=0.25)

    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    eps_w = np.concatenate([[0], eps])
    w_vals = np.concatenate([[2.0], tr["max_wealth_mean"]])
    l2 = ax2.plot(eps_w, w_vals, lw=2.0, ls="-.", color="#e08214", label="Top specialist wealth $w_{\\max}$")
    ax2.set_ylim(0, 125)
    ax2.set_ylabel("Cash wealth (no floor, $w_0=2$)", color="#e08214")
    ax.set_title("(c) Hard-budget wealth compounding")
    lines = l1 + [plt.Line2D([0], [0], ls="--", color="#4393c3", lw=1.3)] + l2
    labels = ["Hard-budget return ($w_0=2$)", "Constrained-VDN", "Top specialist wealth $w_{\\max}$"]
    ax.legend(lines, labels, loc="lower right", frameon=True, framealpha=0.92, edgecolor="none")

    fig.tight_layout()
    fig.savefig(FIG_DIR / "general_rl_ablations.pdf")
    fig.savefig(FIG_DIR / "general_rl_ablations.png")
    plt.close(fig)


def main() -> None:
    print("Running Contested-Dock CTDE & binding-budget ablations...")
    rd = run_dock_ablations()
    print("Running Multi-Server Queue CTDE & binding-budget ablations...")
    rq = run_queue_ablations()
    plot_ablations(rd, rq)

    summary = {"contested_dock": rd, "multi_server_queue": rq}
    with open(RES_DIR / "ablations_summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    print("\n=== CTDE & BINDING-BUDGET ABLATIONS SUMMARY ===")
    print("-- Contested-Dock (10 seeds, 200 eps) --")
    for k, (m, s) in rd["results"].items():
        print(f"  {k:18s}: {m:.3f} +- {s:.3f}")
    print("-- Multi-Server Queue (6 seeds) --")
    for k, (m, s) in rq["results"].items():
        print(f"  {k:18s}: {m:.3f} +- {s:.3f}")
    print(f"  Binding-Wide top wealth at ep 50: {rq['binding_trajectory']['max_wealth_mean'][-1]:.1f} (from w0=2.0)")


if __name__ == "__main__":
    main()
