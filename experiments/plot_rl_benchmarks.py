"""Figures + LaTeX table for the general-RL benchmarks (reads results/rl_benchmarks.json)."""

from __future__ import annotations

import json
import os
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from marketic_agents.entity_envs import make_env  # noqa: E402
from marketic_agents.entity_rl import equilibrium_prices, lagrangian_q  # noqa: E402

RES = Path(os.environ.get("RL_RESULTS", ROOT / "results" / "rl_benchmarks.json"))
FIG = ROOT / "figures"

METHODS = {  # fixed categorical order (validated reference palette, light mode)
    "wide": ("Wide Market", "#257de0", "o"),
    "deep_tab": ("Deep Market (tabular)", "#f47230", "s"),
    "deep_nn": ("Deep Market (neural / DQN)", "#00b894", "D"),
    "unpriced": ("Wide, unpriced bootstrap", "#6a4ce2", "^"),
}
ENVS = {
    "rmab": ("Circulant restless bandit", "reward / arm / step", 50),
    "sysadmin": ("SysAdmin ring (IPPC)", "reward / machine / step", 12),
    "frozenlake": ("Multi-robot FrozenLake 4x4", "deliveries / robot / step", 8),
}
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"

plt.rcParams.update({
    "font.size": 8, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
    "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "legend.frameon": False,
    "lines.linewidth": 1.6, "pdf.fonttype": 42,
})


def load():
    d = json.loads(RES.read_text())
    runs = defaultdict(list)
    for r in d["runs"]:
        runs[(r["env"], r["N"], r["method"])].append(r)
    return d["refs"], runs


# The neural Deep Market fails on FrozenLake even at N=1 (action gap (1-gamma)V is below
# its approximation error; see results/dqn_frozenlake_diagnosis.json), so its FrozenLake
# runs say nothing about Deep vs. Wide structure and are excluded from figures and table.
EXCLUDE = {("frozenlake", "deep_nn")}


def summarize(refs, runs):
    rows = {}
    for (env, N, m), rs in runs.items():
        if (env, m) in EXCLUDE:
            continue
        f = np.array([r["final"] for r in rs]) / N
        rows[(env, N, m)] = (f.mean(), f.std(ddof=1) if len(f) > 1 else 0.0, len(f), rs[0]["n_agents"])
    return rows


def fig_scaling(refs, runs, rows):
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.35), constrained_layout=True)
    for ax, (env, (title, ylab, _)) in zip(axes, ENVS.items()):
        Ns = sorted({int(k.split(":")[1]) for k in refs if k.startswith(env + ":")})
        for m, (lab, col, mk) in METHODS.items():
            pts = [(N, *rows[(env, N, m)][:2]) for N in Ns if (env, N, m) in rows]
            if not pts:
                continue
            x, y, s = map(np.array, zip(*pts))
            abl = m == "unpriced"
            ax.errorbar(x, y, yerr=s, color=col, marker=mk, ms=3 if abl else 4, capsize=2,
                        lw=1.0 if abl else 1.6, ls="--" if abl else "-", label=lab,
                        mec="white", mew=0.6, zorder=5 if m == "wide" else 3, alpha=0.8 if abl else 1)
        fl = [(N, refs[f"{env}:{N}"]["fluid"] / N) for N in Ns if "fluid" in refs[f"{env}:{N}"]]
        if fl:
            ax.plot(*zip(*fl), ls=":", color=INK2, lw=1.2, label="Fluid LP bound", zorder=2)
        ex = [(N, refs[f"{env}:{N}"]["exact"] / N) for N in Ns if "exact" in refs[f"{env}:{N}"]]
        if ex:
            ax.plot(*zip(*ex), ls="none", marker="x", color=INK, ms=6, label="Exact optimum", zorder=4)
        rnd = [(N, refs[f"{env}:{N}"]["random"] / N) for N in Ns]
        ax.plot(*zip(*rnd), ls="--", color="#b3b3b3", lw=1.0, label="Random", zorder=1)
        ax.set_xscale("log", base=2)
        ax.set_xticks(Ns)
        ax.set_xticklabels([str(n) for n in Ns])
        ax.set_xlabel("entities $N$ (budget $\\lceil N/5\\rceil$)" if env == "rmab" else "entities $N$ (budget $\\lceil N/4\\rceil$)")
        ax.set_ylabel(ylab)
        ax.set_title(title, color=INK, fontsize=8.5)
    h, lab = axes[0].get_legend_handles_labels()
    h2, lab2 = axes[1].get_legend_handles_labels()
    for hh, ll in zip(h2, lab2):
        if ll not in lab:
            h.append(hh); lab.append(ll)
    fig.legend(h, lab, loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.17), fontsize=7)
    for ext in ("pdf", "png"):
        fig.savefig(FIG / f"rl_benchmarks_scaling.{ext}", bbox_inches="tight", dpi=200)
    plt.close(fig)


def fig_curves(refs, runs):
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.2), constrained_layout=True)
    for ax, (env, (title, ylab, N)) in zip(axes, ENVS.items()):
        for m, (lab, col, mk) in METHODS.items():
            rs = runs.get((env, N, m))
            if not rs or (env, m) in EXCLUDE:
                continue
            t = np.array(rs[0]["t"])
            R = np.array([r["reward"] for r in rs]) / N
            mu = R.mean(0)
            abl = m == "unpriced"
            ax.plot(t, mu, color=col, label=lab, lw=1.0 if abl else 1.6, ls="--" if abl else "-",
                    zorder=5 if m == "wide" else 3)
            if len(rs) > 1:
                ax.fill_between(t, mu - R.std(0), mu + R.std(0), color=col, alpha=0.08 if abl else 0.15, lw=0)
        ref = refs[f"{env}:{N}"]
        if "fluid" in ref:
            ax.axhline(ref["fluid"] / N, ls=":", color=INK2, lw=1.2, label="Fluid LP bound")
        if "exact" in ref:
            ax.axhline(ref["exact"] / N, ls="--", color=INK, lw=1.0, label="Exact optimum")
        ax.axhline(ref["random"] / N, ls="--", color="#b3b3b3", lw=1.0, label="Random")
        ax.set_xscale("log")
        ax.set_xlabel("environment steps")
        ax.set_ylabel(ylab)
        ax.set_title(f"{title}, $N={N}$", color=INK, fontsize=8.5)
    h, lab = [], []
    for ax in axes:
        for hh, ll in zip(*ax.get_legend_handles_labels()):
            if ll not in lab:
                h.append(hh); lab.append(ll)
    fig.legend(h, lab, loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.17), fontsize=7)
    for ext in ("pdf", "png"):
        fig.savefig(FIG / f"rl_benchmarks_curves.{ext}", bbox_inches="tight", dpi=200)
    plt.close(fig)


def fig_prices(refs, runs):
    """(a) learned resource price lambda_t vs equilibrium lambda* (RMAB);
    (b) RMAB advantage bids, priced vs unpriced bootstrap, vs theory;
    (c) FrozenLake learned good prices vs equilibrium prices."""
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.2), constrained_layout=True)
    ax = axes[0]
    Ns = sorted({k[1] for k in runs if k[0] == "rmab" and k[2] == "wide"})
    stats = []
    for N in Ns:  # clearing prices over the second half of training, all seeds
        rs = runs[("rmab", N, "wide")]
        L = np.concatenate([[d["lambda"] for d in r["tracked"]][len(r["tracked"]) // 2:] for r in rs])
        stats.append((L.mean(), L.std()))
    mu, sd = map(np.array, zip(*stats))
    col = METHODS["wide"][1]
    ax.fill_between(Ns, mu - sd, mu + sd, color=col, alpha=0.15, lw=0)
    ax.plot(Ns, mu, color=col, marker="o", ms=4, mec="white", mew=0.6, label="clearing price $\\lambda_t$")
    ax.axhline(refs[f"rmab:{Ns[-1]}"]["lambda_star"], color=INK, ls="--", lw=1.0, label="equilibrium $\\lambda^*$")
    ax.set_xscale("log", base=2)
    ax.set_xticks(Ns); ax.set_xticklabels([str(n) for n in Ns])
    ax.set_xlabel("arms $N$")
    ax.set_ylabel("activation price")
    ax.set_title("(a) RMAB: resource price", color=INK, fontsize=8)
    ax.legend(fontsize=6.5, loc="lower right")

    ax = axes[1]
    N = 100
    env = make_env("rmab", N)
    lam = refs[f"rmab:{N}"]["lambda_star"]
    Qs = np.array(refs[f"rmab:{N}"]["Q_star"])
    th_priced = Qs[:, 1] - Qs[:, 0] + lam  # gross advantage bid (resource paid at lambda*)
    Q0 = lagrangian_q(env, 0.0)
    th_unpriced = Q0[:, 1] - Q0[:, 0]
    x = np.arange(env.n_types)
    for off, m, th in [(-0.17, "wide", th_priced), (0.17, "unpriced", th_unpriced)]:
        lab, col, mk = METHODS[m]
        A = np.array([np.array(r["final_Q"])[:, 1] - np.array(r["final_Q"])[:, 0] for r in runs[("rmab", N, m)]])
        ax.bar(x + off, A.mean(0), width=0.32, color=col, alpha=0.85, label=lab.replace("Wide, unpriced bootstrap", "Unpriced"))
        ax.plot(np.repeat(x + off, A.shape[0]).reshape(-1, A.shape[0]).T.ravel(), A.ravel(), ".", color=INK, ms=2)
        ax.plot(x + off, th, "_", color=INK, ms=9, mew=1.6)
    ax.plot([], [], "_", color=INK, ms=9, mew=1.6, label="theory")
    ax.axhline(0, color=INK2, lw=0.6)
    ax.set_xticks(x)
    ax.set_xticklabels([f"$\\theta={i}$" for i in x])
    ax.set_ylabel("advantage bid $Q(\\theta,1)-Q(\\theta,0)$")
    ax.set_title(f"(b) RMAB ($N={N}$): learned bids", color=INK, fontsize=8)
    ax.legend(fontsize=6.5, loc="lower center")

    ax = axes[2]
    N = ENVS["frozenlake"][2]
    env = make_env("frozenlake", N)
    lam = refs[f"frozenlake:{N}"]["lambda_star"]
    Qs = np.array(refs[f"frozenlake:{N}"]["Q_star"])
    p_star = (Qs - lam * env.cost[None, :]).max(1)
    flat = "".join(env.desc)
    keep = np.array([ch not in "HG" for ch in flat])
    for r in runs[("frozenlake", N, "wide")]:
        Q = np.array(r["final_Q"])
        p_hat = (Q - lam * env.cost[None, :]).max(1)
        ax.plot(p_star[keep], p_hat[keep], "o", color=METHODS["wide"][1], ms=3, alpha=0.6, mec="none")
    lim = 1.05 * p_star.max()
    ax.plot([0, lim], [0, lim], color=INK2, lw=0.8, ls="--")
    ax.set_xlim(0, lim); ax.set_ylim(0, lim)
    ax.set_xlabel("equilibrium price $p^*(\\theta)$")
    ax.set_ylabel("learned price $p(\\theta)$")
    ax.set_title(f"(c) FrozenLake ($N={N}$): cell prices", color=INK, fontsize=8)
    for ext in ("pdf", "png"):
        fig.savefig(FIG / f"rl_benchmarks_prices.{ext}", bbox_inches="tight", dpi=200)
    plt.close(fig)


SHORT = {"rmab": "RMAB", "sysadmin": "SysAdmin", "frozenlake": "FrozenLake"}


def table(refs, rows):
    lines = []
    for env, (title, _, _) in ENVS.items():
        Ns = sorted({int(k.split(":")[1]) for k in refs if k.startswith(env + ":")})
        for N in Ns:
            ref = refs[f"{env}:{N}"]
            best = ref.get("exact", ref.get("fluid"))
            def cell(m):
                if (env, N, m) not in rows:
                    return "---"
                mu, sd, n, _ = rows[(env, N, m)]
                return f"${mu * N:.3f} \\pm {sd * N:.3f}$"
            ja = ref["joint_actions"]
            ja_s = f"{ja:,}".replace(",", "\\,") if ja < 1e6 else f"$10^{{{np.log10(ja):.0f}}}$"
            parts = ([f"{ref['exact']:.3f}"] if "exact" in ref else []) + \
                    ([f"$\\le {ref['fluid']:.3f}$"] if "fluid" in ref else [])
            refcol = " / ".join(parts) or "---"
            lines.append(f"{SHORT[env]} & {N} & {ref['budget']} & "
                         f"{ref['wide_agents']} & {ja_s} & {cell('wide')} & {cell('unpriced')} & "
                         f"{cell('deep_tab')} & {cell('deep_nn')} & {refcol} \\\\")
    (ROOT / "results" / "rl_table.tex").write_text("\n".join(lines) + "\n")


def summary_json(refs, rows):
    out = {}
    for (env, N, m), (mu, sd, n, ag) in sorted(rows.items()):
        out[f"{env}:{N}:{m}"] = {"mean_total": mu * N, "std_total": sd * N, "seeds": n, "agents": ag}
    (ROOT / "results" / "rl_summary.json").write_text(json.dumps({"runs": out, "refs": {
        k: {a: b for a, b in v.items() if not isinstance(b, list)} for k, v in refs.items()}}, indent=1))


if __name__ == "__main__":
    FIG.mkdir(exist_ok=True)
    refs, runs = load()
    rows = summarize(refs, runs)
    fig_scaling(refs, runs, rows)
    fig_curves(refs, runs)
    fig_prices(refs, runs)
    table(refs, rows)
    summary_json(refs, rows)
    print(open(ROOT / "results" / "rl_table.tex").read())
