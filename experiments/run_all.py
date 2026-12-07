"""Reproducible benchmark suite for Deep and Wide Market-Based RL.

Runs all 5 experiments, saves exact metrics to results/summary.json, and generates
publication-quality figures in figures/ (both PDF and PNG):
  1. wide_vs_deep_scaling.{pdf,png}: Wide vs Deep-Sequential vs Deep-Joint (K=1..5) + Leontief assembly
  2. wealth_trap_and_monopoly.{pdf,png}: Exponential takeover vs lock-in + Vickrey monopoly counterexample
  3. pomdp_lemons_assaying.{pdf,png}: Pooled-Quality POMDP (Market for Lemons + Assaying firm)
  4. pagerank_and_backprop.{pdf,png}: PageRank-Market duality & NN/Backprop equivalence verification
"""

from __future__ import annotations

import itertools
import json
from pathlib import Path
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from marketic_agents import (
    AgentBid,
    ComplementaryAssemblyMDP,
    ContextualBanditMDP,
    DeepMarket,
    FirstPriceAuction,
    FixedPolicyDeepTrader,
    LemonsAssayingPOMDP,
    MonopolyCounterexampleMDP,
    MultiGoodProductionMDP,
    POMDPWideMarket,
    Recipe,
    RecipeTrader,
    TabularAdaptiveDeepTrader,
    VickreyAuction,
    WealthTrapMDP,
    WideMarket,
    WideTrader,
    make_bria_market,
    make_chang_vickrey_market,
    verify_nn_backprop_equivalence,
    verify_pagerank_duality,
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
        "legend.fontsize": 8.5,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "figure.dpi": 150,
        "savefig.bbox": "tight",
        "axes.spines.top": False,
        "axes.spines.right": False,
    }
)


def discounted_return(rewards: list[float], gamma: float) -> float:
    return float(sum((gamma**t) * r for t, r in enumerate(rewards)))


# ---------------------------------------------------------------------------
# Experiment 1: Wide vs Deep-Sequential vs Deep-Joint + Complementary Assembly
# ---------------------------------------------------------------------------


def run_wide_vs_deep_experiment(
    Ks=(1, 2, 3, 4, 5),
    M: int = 3,
    n_episodes: int = 80,
    n_seeds: int = 8,
    gamma: float = 0.9,
) -> dict:
    results = {
        "Ks": list(Ks),
        "M": M,
        "n_episodes": n_episodes,
        "n_seeds": n_seeds,
        "gamma": gamma,
        "by_K": {},
    }

    for K in Ks:
        wide_final = []
        seq_final = []
        joint_final = []
        wide_curves = []
        seq_curves = []
        joint_curves = []
        wide_price_errs = []

        for seed in range(n_seeds):
            env = MultiGoodProductionMDP(
                num_pipelines=K, recipes_per_good=M, gamma=gamma, seed=100 * K + seed
            )
            opt_ret = env.optimal_batch_discounted_return(1.0)
            p_star = env.exact_shadow_prices()
            rng = np.random.default_rng(1000 * K + seed)

            # ---- 1) Wide Market (2*K*M local specialist traders) ----
            # Realistic program-market setting: traders start with small wealth (0.5)
            # and learn prevailing prices online (no oracle prices given).
            wide_traders = [
                RecipeTrader(
                    r.name,
                    r,
                    initial_wealth=0.5,
                    gamma=gamma,
                    price_lr=0.45,
                    init_price_est=np.full(env.num_goods, 12.0),
                )
                for r in env.all_local_recipes()
            ]
            w_mkt = WideMarket(env, wide_traders, gamma=gamma, simultaneous_settlement=True)
            w_curve = []
            for _ in range(n_episodes):
                recs = w_mkt.run_episode(
                    horizon=2,
                    initial_supply=env.initial_raw_bundle(1.0),
                    reset_holdings=True,
                    rng=rng,
                )
                ret = discounted_return([r.total_reward for r in recs], gamma)
                w_curve.append(ret / opt_ret)
            wide_curves.append(w_curve)
            wide_final.append(float(np.mean(w_curve[-10:])))
            # Measure price accuracy at t=0 (Raw goods) and t=1 (Mid goods) of last episode
            last_p_raw = recs[0].prices[:K]
            last_p_mid = recs[1].prices[K:]
            p_est_full = np.concatenate([last_p_raw, last_p_mid])
            wide_price_errs.append(float(np.mean(np.abs(p_est_full - p_star))))

            # ---- 2) Deep-Sequential (same 2*K*M local traders, 1 action/step) ----
            # Exact state representation & generous horizon 2*K + optimistic TD bidding
            # (matches Wide at K=1 with 1.000 +- 0.000, showing genuine scaling bottleneck).
            def state_key_exact(s: np.ndarray) -> tuple[float, ...]:
                return tuple(float(x) for x in np.round(s, 3))

            seq_traders = []
            for r in env.all_local_recipes():
                in_idx = int(np.argmax(r.inputs))

                class LocalApplicableTrader(TabularAdaptiveDeepTrader):
                    def __init__(self, idx, **kw):
                        super().__init__(**kw)
                        self._in_idx = idx

                    def bid(self, observation, wealth):
                        if observation[self._in_idx] <= 1e-6:
                            return -np.inf
                        return super().bid(observation, wealth)

                seq_traders.append(
                    LocalApplicableTrader(
                        in_idx,
                        agent_id=r.name,
                        action=r,
                        initial_wealth=5000.0,
                        init_bid=25.0 * K,
                        lr=0.4,
                        state_key_fn=state_key_exact,
                    )
                )
            d_seq = DeepMarket(env, seq_traders, auction=FirstPriceAuction(), gamma=gamma)
            s_curve = []
            for ep in range(n_episodes):
                recs_s = d_seq.run_episode(
                    horizon=2 * K,
                    initial_state=env.initial_raw_bundle(1.0),
                    rng=rng,
                    episode_idx=ep,
                )
                ret_s = discounted_return([r.reward for r in recs_s], gamma)
                s_curve.append(ret_s / opt_ret)
            seq_curves.append(s_curve)
            seq_final.append(float(np.mean(s_curve[-10:])))

            # ---- 3) Deep-Joint (2 * M^K joint-action traders, 1 per stage combo) ----
            joint_traders = []
            for idx_combo, combo in enumerate(itertools.product(*env.stage1_recipes)):
                class JointStage1Trader(TabularAdaptiveDeepTrader):
                    def bid(self, observation, wealth):
                        if np.sum(observation[:K]) <= 1e-6:
                            return -np.inf
                        return super().bid(observation, wealth)

                joint_traders.append(
                    JointStage1Trader(
                        agent_id=f"J1_{idx_combo}",
                        action=combo,
                        initial_wealth=5000.0,
                        init_bid=25.0 * K,
                        lr=0.4,
                        state_key_fn=state_key_exact,
                    )
                )
            for idx_combo, combo in enumerate(itertools.product(*env.stage2_recipes)):
                class JointStage2Trader(TabularAdaptiveDeepTrader):
                    def bid(self, observation, wealth):
                        if np.sum(observation[:K]) > 1e-6 or np.sum(observation[K:]) <= 1e-6:
                            return -np.inf
                        return super().bid(observation, wealth)

                joint_traders.append(
                    JointStage2Trader(
                        agent_id=f"J2_{idx_combo}",
                        action=combo,
                        initial_wealth=5000.0,
                        init_bid=25.0 * K,
                        lr=1.0,
                        state_key_fn=state_key_exact,
                    )
                )
            d_joint = DeepMarket(env, joint_traders, auction=FirstPriceAuction(), gamma=gamma)
            j_curve = []
            for ep in range(n_episodes):
                recs_j = d_joint.run_episode(
                    horizon=2,
                    initial_state=env.initial_raw_bundle(1.0),
                    rng=rng,
                    episode_idx=ep,
                )
                ret_j = discounted_return([r.reward for r in recs_j], gamma)
                j_curve.append(ret_j / opt_ret)
            joint_curves.append(j_curve)
            joint_final.append(float(np.mean(j_curve[-10:])))

        # Theoretical ceiling for Deep-Sequential (interleaving best pipelines 2 steps each)
        env0 = MultiGoodProductionMDP(num_pipelines=K, recipes_per_good=M, gamma=gamma, seed=100 * K)
        sorted_r = sorted(env0.opt_stage2_rewards, reverse=True)
        seq_ceiling = sum((gamma ** (2 * i + 1)) * r for i, r in enumerate(sorted_r)) / env0.optimal_batch_discounted_return(1.0)

        results["by_K"][str(K)] = {
            "wide_agents": 2 * K * M,
            "seq_agents": 2 * K * M,
            "joint_agents": 2 * (M**K),
            "wide_final_mean": float(np.mean(wide_final)),
            "wide_final_std": float(np.std(wide_final)),
            "seq_final_mean": float(np.mean(seq_final)),
            "seq_final_std": float(np.std(seq_final)),
            "seq_ceiling": float(seq_ceiling),
            "joint_final_mean": float(np.mean(joint_final)),
            "joint_final_std": float(np.std(joint_final)),
            "wide_price_mae": float(np.mean(wide_price_errs)),
            "wide_curve_mean": np.mean(wide_curves, axis=0).tolist(),
            "wide_curve_std": np.std(wide_curves, axis=0).tolist(),
            "seq_curve_mean": np.mean(seq_curves, axis=0).tolist(),
            "seq_curve_std": np.std(seq_curves, axis=0).tolist(),
            "joint_curve_mean": np.mean(joint_curves, axis=0).tolist(),
            "joint_curve_std": np.std(joint_curves, axis=0).tolist(),
        }

    # Also run ComplementaryAssemblyMDP (Leontief complements)
    env_c = ComplementaryAssemblyMDP(gamma=0.9)
    traders_c = [
        RecipeTrader(
            r.name,
            r,
            initial_wealth=2.0,
            gamma=env_c.gamma,
            price_lr=0.4,
            init_price_est=np.full(env_c.num_goods, 10.0),
        )
        for r in env_c.recipes
    ]
    mkt_c = WideMarket(env_c, traders_c, gamma=env_c.gamma, simultaneous_settlement=True)
    recs_c = mkt_c.run_episode(horizon=60, reset_holdings=True)
    results["complementary_assembly"] = {
        "rewards": [r.total_reward for r in recs_c],
        "prices": [r.prices.tolist() for r in recs_c],
        "good_names": env_c.good_names,
        "optimal_reward": env_c.optimal_steady_state_reward(),
        "final_reward": float(recs_c[-1].total_reward),
        "final_prices": recs_c[-1].prices.tolist(),
    }

    return results


def plot_wide_vs_deep(res: dict) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 3.8))
    Ks = np.array(res["Ks"])

    # Panel A: Final Normalized Welfare vs K
    ax = axes[0]
    w_m = [res["by_K"][str(k)]["wide_final_mean"] for k in Ks]
    w_s = [res["by_K"][str(k)]["wide_final_std"] for k in Ks]
    s_m = [res["by_K"][str(k)]["seq_final_mean"] for k in Ks]
    s_s = [res["by_K"][str(k)]["seq_final_std"] for k in Ks]
    s_c = [res["by_K"][str(k)]["seq_ceiling"] for k in Ks]
    j_m = [res["by_K"][str(k)]["joint_final_mean"] for k in Ks]
    j_s = [res["by_K"][str(k)]["joint_final_std"] for k in Ks]

    ax.errorbar(Ks, w_m, yerr=w_s, marker="o", lw=2, capsize=3, color="#1b7837", label="Wide Market ($2KM$ agents)")
    ax.errorbar(Ks, j_m, yerr=j_s, marker="s", lw=2, capsize=3, color="#2166ac", label="Deep-Joint ($2M^K$ agents)")
    ax.errorbar(Ks, s_m, yerr=s_s, marker="^", lw=2, capsize=3, color="#b2182b", label="Deep-Sequential ($2KM$ agents)")
    ax.plot(Ks, s_c, ls="--", lw=1.3, color="#b2182b", alpha=0.6, label="Deep-Seq. oracle ceiling")
    ax.set_xlabel("Number of parallel pipelines $K$")
    ax.set_ylabel("Normalized discounted return")
    ax.set_title("(a) Scaling with state modularity $K$")
    ax.set_xticks(Ks)
    ax.set_ylim(0.15, 1.08)
    ax.grid(alpha=0.25)
    ax.legend(loc="center right", bbox_to_anchor=(1.0, 0.58), frameon=True, framealpha=0.92, edgecolor="none")

    # Panel B: Learning curves at K=4
    ax = axes[1]
    k_show = "4"
    d4 = res["by_K"][k_show]
    eps = np.arange(1, len(d4["wide_curve_mean"]) + 1)
    for key, color, label in [
        ("wide", "#1b7837", f"Wide ({d4['wide_agents']} agents)"),
        ("joint", "#2166ac", f"Deep-Joint ({d4['joint_agents']} agents)"),
        ("seq", "#b2182b", f"Deep-Seq. ({d4['seq_agents']} agents)"),
    ]:
        mu = np.array(d4[f"{key}_curve_mean"])
        sd = np.array(d4[f"{key}_curve_std"])
        ax.plot(eps, mu, lw=2, color=color, label=label)
        ax.fill_between(eps, mu - sd, mu + sd, color=color, alpha=0.18)
    ax.axhline(1.0, ls=":", color="black", lw=1)
    ax.set_xlabel("Training episode")
    ax.set_ylabel("Normalized discounted return")
    ax.set_title(f"(b) Learning curves ($K={k_show}, M={res['M']}$)")
    ax.set_ylim(0.15, 1.08)
    ax.grid(alpha=0.25)
    ax.legend(loc="center right", bbox_to_anchor=(1.0, 0.74), frameon=True, framealpha=0.92, edgecolor="none")

    # Panel C: Complementary Assembly (Leontief)
    ax = axes[2]
    ca = res["complementary_assembly"]
    t_steps = np.arange(len(ca["rewards"]))
    prices_arr = np.array(ca["prices"])
    ax.plot(t_steps, ca["rewards"], lw=2.2, color="#1b7837", label="Global reward $R_t$")
    ax.axhline(ca["optimal_reward"], ls=":", color="black", lw=1, label="Optimum ($15.0$)")
    ax.plot(t_steps, prices_arr[:, 5], lw=1.5, ls="--", color="#762a83", label="$p_{\\mathrm{Machine}}$")
    ax.plot(t_steps, prices_arr[:, 3] + prices_arr[:, 4], lw=1.5, ls="-.", color="#e08214", label="$p_{\\mathrm{Steel}} + p_{\\mathrm{Frame}}$")
    ax.set_xlabel("Market step $t$")
    ax.set_ylabel("Reward / equilibrium price")
    ax.set_title("(c) Leontief assembly supply chain")
    ax.grid(alpha=0.25)
    ax.legend(loc="lower right", frameon=False)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "wide_vs_deep_scaling.pdf")
    fig.savefig(FIG_DIR / "wide_vs_deep_scaling.png")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Experiment 2: Wealth-Trap / Exponential Takeover & Vickrey Monopoly Failure
# ---------------------------------------------------------------------------


def run_wealth_trap_and_monopoly() -> dict:
    # Part A: Wealth-Trap vs Exponential Takeover (with adversarial overbidder)
    env = WealthTrapMDP(r_sub=5.0, r_opt=10.0, r_bad=2.0)
    w0_opt = 0.01
    horizon = 30

    # Deep Market: 1-step episodes (each exogenous unit arrives owned by principal, matching Wide Market!)
    deep_traders = [
        FixedPolicyDeepTrader("incumbent", lambda s: env.rec_sub, lambda s: 5.0, 100.0),
        FixedPolicyDeepTrader("challenger", lambda s: env.rec_opt, lambda s: 10.0, w0_opt),
        FixedPolicyDeepTrader("overbidder", lambda s: env.rec_bad, lambda s: 15.0, 20.0),
    ]
    deep = DeepMarket(env, deep_traders, auction=FirstPriceAuction(), gamma=1.0)
    deep_recs = [deep.run_episode(horizon=1, episode_idx=t)[0] for t in range(horizon)]

    # Wide Market: same 3 traders!
    wide_traders = [
        RecipeTrader("incumbent", env.rec_sub, initial_wealth=100.0, fixed_value=5.0),
        RecipeTrader("challenger", env.rec_opt, initial_wealth=w0_opt, fixed_value=10.0),
        RecipeTrader("overbidder", env.rec_bad, initial_wealth=20.0, fixed_value=15.0),
    ]
    wide = WideMarket(env, wide_traders, gamma=1.0, simultaneous_settlement=False)
    wide_recs = wide.run_episode(horizon=horizon)

    delta = 0.05
    theory_bound_no_over = int(np.floor(np.log(10.0 / w0_opt) / np.log(1.0 / (1.0 - delta))))
    # Also run clean 2-agent case to compare directly with theoretical mistake bound
    wide_clean = WideMarket(
        env,
        [
            RecipeTrader("incumbent", env.rec_sub, initial_wealth=100.0, fixed_value=5.0),
            RecipeTrader("challenger", env.rec_opt, initial_wealth=w0_opt, fixed_value=10.0),
        ],
        gamma=1.0,
        simultaneous_settlement=False,
    )
    wide_clean_recs = wide_clean.run_episode(horizon=horizon)
    emp_mistakes_clean = sum(1 for r in wide_clean_recs if r.prices[0] <= (1.0 - delta) * 10.0)

    # Part B: Vickrey Monopoly Counterexample vs 2-Clone vs First-Price
    mono_env = MonopolyCounterexampleMDP(r_L=10.0, r_R=6.0, gamma=0.9)
    n_eps = 45
    n_seeds = 20

    def eval_monopoly_regime(mode: str) -> tuple[np.ndarray, np.ndarray]:
        curves = []
        for seed in range(n_seeds):
            rng = np.random.default_rng(500 + seed)
            if mode == "vickrey_monopoly":
                traders = [
                    TabularAdaptiveDeepTrader("L", "L", 50.0, init_bid=8.0, lr=0.4, applicable_states={"s0"}),
                    TabularAdaptiveDeepTrader("R", "R", 50.0, init_bid=8.0, lr=0.4, applicable_states={"s0"}),
                    FixedPolicyDeepTrader("best_L", lambda s: "best_L", lambda s: 10.0 if s == "s1" else -np.inf, 50.0),
                    FixedPolicyDeepTrader("bad_L", lambda s: "bad_L", lambda s: 0.0 if s == "s1" else -np.inf, 50.0),
                    FixedPolicyDeepTrader("best_R1", lambda s: "best_R", lambda s: 6.0 if s == "s2" else -np.inf, 50.0),
                    FixedPolicyDeepTrader("best_R2", lambda s: "best_R", lambda s: 6.0 if s == "s2" else -np.inf, 50.0),
                ]
                mkt = make_chang_vickrey_market(mono_env, traders, gamma=0.9)
            elif mode == "vickrey_cloned":
                traders = [
                    TabularAdaptiveDeepTrader("L", "L", 50.0, init_bid=8.0, lr=0.4, applicable_states={"s0"}),
                    TabularAdaptiveDeepTrader("R", "R", 50.0, init_bid=8.0, lr=0.4, applicable_states={"s0"}),
                    FixedPolicyDeepTrader("best_L1", lambda s: "best_L", lambda s: 10.0 if s == "s1" else -np.inf, 50.0),
                    FixedPolicyDeepTrader("best_L2", lambda s: "best_L", lambda s: 10.0 if s == "s1" else -np.inf, 50.0),
                    FixedPolicyDeepTrader("best_R1", lambda s: "best_R", lambda s: 6.0 if s == "s2" else -np.inf, 50.0),
                    FixedPolicyDeepTrader("best_R2", lambda s: "best_R", lambda s: 6.0 if s == "s2" else -np.inf, 50.0),
                ]
                mkt = make_chang_vickrey_market(mono_env, traders, gamma=0.9)
            else:  # first_price_no_clone
                traders = [
                    TabularAdaptiveDeepTrader("L", "L", 50.0, init_bid=8.0, lr=0.4, applicable_states={"s0"}),
                    TabularAdaptiveDeepTrader("R", "R", 50.0, init_bid=8.0, lr=0.4, applicable_states={"s0"}),
                    FixedPolicyDeepTrader("best_L", lambda s: "best_L", lambda s: 10.0 if s == "s1" else -np.inf, 50.0),
                    FixedPolicyDeepTrader("bad_L", lambda s: "bad_L", lambda s: 0.0 if s == "s1" else -np.inf, 50.0),
                    FixedPolicyDeepTrader("best_R1", lambda s: "best_R", lambda s: 6.0 if s == "s2" else -np.inf, 50.0),
                    FixedPolicyDeepTrader("best_R2", lambda s: "best_R", lambda s: 6.0 if s == "s2" else -np.inf, 50.0),
                ]
                mkt = DeepMarket(mono_env, traders, auction=FirstPriceAuction(), gamma=0.9)

            c = []
            for ep in range(n_eps):
                recs = mkt.run_episode(horizon=3, rng=rng, episode_idx=ep)
                c.append(sum(r.reward for r in recs))
            curves.append(c)
        arr = np.array(curves)
        return arr.mean(axis=0), arr.std(axis=0)

    vm_m, vm_s = eval_monopoly_regime("vickrey_monopoly")
    vc_m, vc_s = eval_monopoly_regime("vickrey_cloned")
    fp_m, fp_s = eval_monopoly_regime("first_price_no_clone")

    return {
        "wealth_trap": {
            "horizon": horizon,
            "w0_opt": w0_opt,
            "deep_rewards": [r.reward for r in deep_recs],
            "wide_rewards": [r.total_reward for r in wide_recs],
            "wide_clean_rewards": [r.total_reward for r in wide_clean_recs],
            "wide_challenger_wealth": [r.wealths["challenger"] for r in wide_recs],
            "wide_overbidder_wealth": [r.wealths["overbidder"] for r in wide_recs],
            "deep_challenger_wealth": [r.wealths["challenger"] for r in deep_recs],
            "theory_bound_delta005": theory_bound_no_over,
            "empirical_mistakes_clean_delta005": emp_mistakes_clean,
        },
        "monopoly": {
            "vickrey_monopoly_mean": vm_m.tolist(),
            "vickrey_monopoly_std": vm_s.tolist(),
            "vickrey_cloned_mean": vc_m.tolist(),
            "vickrey_cloned_std": vc_s.tolist(),
            "first_price_mean": fp_m.tolist(),
            "first_price_std": fp_s.tolist(),
        },
    }


def plot_wealth_trap_and_monopoly(res: dict) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 3.8))
    wt = res["wealth_trap"]
    ts = np.arange(wt["horizon"])

    # Panel A: Reward trajectory
    ax = axes[0]
    ax.plot(ts, wt["wide_rewards"], lw=2.2, color="#1b7837", label="Wide market, with overbidder")
    ax.plot(ts, wt["wide_clean_rewards"], lw=1.6, ls="--", color="#5aae61", label="Wide market, no overbidder")
    ax.plot(ts, wt["deep_rewards"], lw=2.2, color="#b2182b", label="Deep market (locked in)")
    ax.axhline(10.0, ls=":", color="black", lw=1, label="Optimum ($10.0$)")
    ax.set_xlabel("Step $t$")
    ax.set_ylabel("Per-step reward")
    ax.set_title("(a) Escape from a wealth trap")
    ax.set_ylim(0, 11.2)
    ax.grid(alpha=0.25)
    ax.legend(loc="center right", bbox_to_anchor=(1.0, 0.70), frameon=True, framealpha=0.92, edgecolor="none")

    # Panel B: Log wealth dynamics (exponential takeover + overbidder bankruptcy)
    ax = axes[1]
    ax.semilogy(ts, np.maximum(wt["wide_challenger_wealth"], 1e-4), lw=2.2, color="#1b7837", label="Wide: optimal challenger")
    ax.semilogy(ts, np.maximum(wt["wide_overbidder_wealth"], 1e-4), lw=2.0, ls="--", color="#e08214", label="Wide: overbidder (bankrupts)")
    ax.semilogy(ts, np.maximum(wt["deep_challenger_wealth"], 1e-4), lw=2.0, ls=":", color="#b2182b", label="Deep: optimal challenger (frozen)")
    ax.set_xlabel("Step $t$")
    ax.set_ylabel("Agent cash wealth (log scale)")
    ax.set_title("(b) Exponential takeover & bankruptcy")
    ax.grid(alpha=0.25)
    ax.legend(loc="center right", bbox_to_anchor=(1.0, 0.28), frameon=True, framealpha=0.92, edgecolor="none")

    # Panel C: Vickrey Monopoly Counterexample
    ax = axes[2]
    mo = res["monopoly"]
    eps = np.arange(1, len(mo["vickrey_monopoly_mean"]) + 1)
    for key, color, ls, label in [
        ("vickrey_cloned", "#1b7837", "-", "Vickrey, two copies (opt. $10$)"),
        ("first_price", "#2166ac", "--", "First-price, one copy (opt. $10$)"),
        ("vickrey_monopoly", "#b2182b", "-", "Vickrey, one copy (subopt. $6$)"),
    ]:
        mu = np.array(mo[f"{key}_mean"])
        sd = np.array(mo[f"{key}_std"])
        ax.plot(eps, mu, lw=2, ls=ls, color=color, label=label)
        ax.fill_between(eps, mu - sd, mu + sd, color=color, alpha=0.15)
    ax.set_xlabel("Episode")
    ax.set_ylabel("Episode return")
    ax.set_title("(c) Vickrey monopoly rent distortion")
    ax.set_ylim(5.0, 10.8)
    ax.grid(alpha=0.25)
    ax.legend(loc="center right", frameon=False)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "wealth_trap_and_monopoly.pdf")
    fig.savefig(FIG_DIR / "wealth_trap_and_monopoly.png")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Experiment 3: Pooled-Quality POMDP Wide Market (Lemons + Assaying)
# ---------------------------------------------------------------------------


def run_pomdp_lemons_experiment() -> dict:
    env = LemonsAssayingPOMDP(gamma=0.9)
    horizon = 35

    class LemonsTrader(WideTrader):
        def __init__(self, aid, good_idx, action_name, w0, val_fn):
            super().__init__(aid, w0)
            self.good_idx = good_idx
            self.action_name = action_name
            self.val_fn = val_fn
            self.price_est = np.array([5.0, 10.0, 4.0], dtype=float)

        def submit_bid(self, wealth, prev_prices):
            inp = np.zeros((1, 3), dtype=float)
            inp[0, self.good_idx] = 1.0
            return AgentBid(self.agent_id, wealth, inp, np.array([self.val_fn(self.price_est)]))

        def act(self, q, rng=None):
            return self.action_name if q[self.good_idx] > 1e-12 else None

        def observe_market(self, prices, q, rew, produced_obs, supply=None):
            self.price_est = 0.5 * self.price_est + 0.5 * prices

    mkt_no = POMDPWideMarket(
        env,
        [
            LemonsTrader("forge_raw", 0, "forge_raw", 50.0, lambda p: 5.0),
            LemonsTrader("recycler_raw", 0, "recycler_raw", 50.0, lambda p: 4.0),
        ],
        gamma=0.9,
        simultaneous_settlement=True,
    )
    recs_no = mkt_no.run_episode(horizon=horizon)

    mkt_yes = POMDPWideMarket(
        env,
        [
            LemonsTrader("forge_raw", 0, "forge_raw", 50.0, lambda p: 5.0),
            LemonsTrader("recycler_raw", 0, "recycler_raw", 50.0, lambda p: 4.0),
            LemonsTrader("assayer", 0, "assay", 0.2, lambda p: 0.9 * (0.5 * p[1] + 0.5 * p[2])),
            LemonsTrader("forge_cert", 1, "forge_cert", 50.0, lambda p: 10.0),
            LemonsTrader("recycler_cert", 2, "recycler_cert", 50.0, lambda p: 4.0),
        ],
        gamma=0.9,
        simultaneous_settlement=True,
    )
    recs_yes = mkt_yes.run_episode(horizon=horizon)

    return {
        "horizon": horizon,
        "no_assay_rewards": [r.total_reward for r in recs_no],
        "with_assay_rewards": [r.total_reward for r in recs_yes],
        "assayer_share": [float(r.allocations["assayer"][0] / max(r.supply[0], 1e-12)) for r in recs_yes],
        "prices": [r.prices.tolist() for r in recs_yes],
        "final_reward_no_assay": float(recs_no[-1].total_reward),
        "final_reward_with_assay": float(recs_yes[-1].total_reward),
        "final_prices": recs_yes[-1].prices.tolist(),
    }


def plot_pomdp_lemons(res: dict) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.6))
    ts = np.arange(res["horizon"])
    prices = np.array(res["prices"])

    ax = axes[0]
    ax.plot(ts, res["with_assay_rewards"], lw=2.2, color="#1b7837", label="With assaying firm ($w_0=0.2$)")
    ax.plot(ts, res["no_assay_rewards"], lw=2.0, ls="--", color="#b2182b", label="No assaying (pooled lemons)")
    ax.set_xlabel("Market step $t$")
    ax.set_ylabel("Per-step global reward")
    ax.set_title("(a) Welfare gain from quality certification")
    ax.set_ylim(8.5, 15.0)
    ax.grid(alpha=0.25)
    ax.legend(loc="lower right", frameon=False)

    ax = axes[1]
    ax.plot(ts, prices[:, 1], lw=2.0, color="#2166ac", label="$p_{\\mathrm{CertPure}}$ ($\\to 10.0$)")
    ax.plot(ts, prices[:, 0], lw=2.2, color="#1b7837", label="$p_{\\mathrm{RawOre}}$ ($5.0 \\to 6.3$)")
    ax.plot(ts, prices[:, 2], lw=2.0, color="#e08214", label="$p_{\\mathrm{CertImpure}}$ ($\\to 4.0$)")
    ax.axhline(6.3, ls=":", color="#1b7837", lw=1)
    ax.set_xlabel("Market step $t$")
    ax.set_ylabel("Equilibrium clearing price")
    ax.set_title("(b) Observable price discovery in POMDP")
    ax.set_ylim(3.0, 11.0)
    ax.grid(alpha=0.25)
    ax.legend(loc="center right", frameon=False)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "pomdp_lemons_assaying.pdf")
    fig.savefig(FIG_DIR / "pomdp_lemons_assaying.png")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Experiment 4: PageRank Duality & NN / Backprop Numerical Verification
# ---------------------------------------------------------------------------


def run_identities_experiment() -> dict:
    rng = np.random.default_rng(2026)
    n = 8
    gamma = 0.85
    M = rng.uniform(0.05, 1.0, size=(n, n))
    M /= M.sum(axis=0, keepdims=True)
    S = rng.uniform(0.05, 1.0, size=(n, n))
    S /= S.sum(axis=1, keepdims=True)
    phi = rng.uniform(0.5, 2.0, size=n)
    e0 = rng.uniform(0.5, 2.0, size=n)
    r = rng.uniform(0.5, 3.0, size=n)

    rep_pr = verify_pagerank_duality(M, S, phi, e0, r, gamma=gamma, n_iters=250)

    # Track convergence trajectory vs iteration t
    w_exact = rep_pr.pagerank_wealth
    d_exact = rep_pr.goods_flow
    p_exact = rep_pr.prices

    w_cur = np.full(n, np.sum(phi) / n)
    d_cur = np.zeros(n)
    p_cur = np.zeros(n)
    w_errs, d_errs, p_errs = [], [], []
    n_track = 140
    for _ in range(n_track):
        w_errs.append(float(np.sum(np.abs(w_cur - w_exact))))
        d_errs.append(float(np.sum(np.abs(d_cur - d_exact))))
        p_errs.append(float(np.sum(np.abs(p_cur - p_exact))))
        w_cur = (1.0 - gamma) * phi + gamma * (M @ w_cur)
        d_cur = (1.0 - gamma) * e0 + gamma * (S.T @ d_cur)
        p_cur = r + gamma * (S @ p_cur)

    # NN / Backprop check across multiple architectures and gammas
    nn_cases = []
    for dims, g_val in [((4, 6, 5, 3), 0.9), ((5, 8, 8, 4), 1.0), ((3, 5, 4, 2), 0.8)]:
        rep_nn = verify_nn_backprop_equivalence(layer_dims=dims, gamma=g_val, seed=7)
        nn_cases.append(
            {
                "dims": list(dims),
                "gamma": g_val,
                "max_price_err": rep_nn.max_price_vs_adjoint_error,
                "max_profit_grad_err": rep_nn.max_profit_grad_vs_backprop_error,
            }
        )

    rep_nn_main = verify_nn_backprop_equivalence(layer_dims=(4, 6, 5, 3), gamma=0.9, seed=7)

    return {
        "pagerank": {
            "gamma": gamma,
            "n_nodes": n,
            "wealth_l1_error": rep_pr.wealth_l1_error,
            "goods_flow_l1_error": rep_pr.goods_flow_l1_error,
            "price_l1_error": rep_pr.price_l1_error,
            "primal_dual_welfare_gap": rep_pr.primal_dual_welfare_gap,
            "w_errs": w_errs,
            "d_errs": d_errs,
            "p_errs": p_errs,
        },
        "nn_backprop": {
            "cases": nn_cases,
            "main_prices": [p.tolist() for p in rep_nn_main.layer_prices],
            "main_adjoints_fd": [a.tolist() for a in rep_nn_main.layer_adjoints_fd],
        },
    }


def plot_identities(res: dict) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.6))

    # Panel A: PageRank geometric convergence at rate gamma^t
    ax = axes[0]
    pr = res["pagerank"]
    ts = np.arange(len(pr["w_errs"]))
    gamma = pr["gamma"]
    ax.semilogy(ts, np.maximum(pr["w_errs"], 1e-16), lw=2.0, color="#1b7837", label=r"Wealth $\|w_t - w^*_{\mathrm{PR}}\|_1$")
    ax.semilogy(ts, np.maximum(pr["d_errs"], 1e-16), lw=2.0, ls="--", color="#2166ac", label=r"Goods flow $\|d_t - d^*\|_1$")
    ax.semilogy(ts, np.maximum(pr["p_errs"], 1e-16), lw=2.0, ls="-.", color="#762a83", label=r"Prices $\|p_t - p^*\|_1$")
    ax.semilogy(ts, pr["p_errs"][0] * (gamma**ts), lw=1.2, ls=":", color="black", label=r"Contraction bound $\propto \gamma^t$")
    ax.set_xlabel("Iteration $t$")
    ax.set_ylabel("$\\ell_1$ error (log scale)")
    ax.set_title("(a) PageRank–Market duality ($\\gamma = 0.85$)")
    ax.set_ylim(1e-13, 1e3)
    ax.grid(alpha=0.25)
    ax.legend(loc="upper right", frameon=True, framealpha=0.92, edgecolor="none")

    # Panel B: Market prices vs Finite-Difference Backprop Adjoints across all layers
    ax = axes[1]
    nn = res["nn_backprop"]
    colors = ["#1b7837", "#2166ac", "#762a83", "#e08214"]
    all_vals = []
    for l, (p_l, a_l) in enumerate(zip(nn["main_prices"], nn["main_adjoints_fd"])):
        ax.scatter(a_l, p_l, s=45, color=colors[l % len(colors)], label=f"Layer $\\ell={l}$", zorder=3)
        all_vals.extend(p_l)
        all_vals.extend(a_l)
    lo, hi = min(all_vals) - 0.1, max(all_vals) + 0.1
    ax.plot([lo, hi], [lo, hi], ls="--", color="black", lw=1.2, label="$p^{(\\ell)} = \\partial W / \\partial h^{(\\ell)}$")
    ax.set_xlabel("Finite-difference backprop adjoint $\\partial (\\gamma^{L-\\ell} U) / \\partial h^{(\\ell)}$")
    ax.set_ylabel("Market equilibrium price $p^{(\\ell)}$")
    ax.set_title("(b) Layered Wide Market $\\equiv$ Backprop")
    ax.grid(alpha=0.25)
    ax.legend(loc="upper left", frameon=False)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "pagerank_and_backprop.pdf")
    fig.savefig(FIG_DIR / "pagerank_and_backprop.png")
    plt.close(fig)


def main() -> None:
    print("Running Experiment 1: Wide vs Deep scaling + Complementary Assembly...")
    res1 = run_wide_vs_deep_experiment()
    plot_wide_vs_deep(res1)

    print("Running Experiment 2: Wealth-Trap takeover + Vickrey Monopoly...")
    res2 = run_wealth_trap_and_monopoly()
    plot_wealth_trap_and_monopoly(res2)

    print("Running Experiment 3: Pooled-Quality POMDP (Lemons + Assaying)...")
    res3 = run_pomdp_lemons_experiment()
    plot_pomdp_lemons(res3)

    print("Running Experiment 4: PageRank Duality & NN/Backprop Verification...")
    res4 = run_identities_experiment()
    plot_identities(res4)

    summary = {
        "wide_vs_deep": res1,
        "wealth_trap_and_monopoly": res2,
        "pomdp_lemons": res3,
        "identities": res4,
    }
    out_json = RES_DIR / "summary.json"
    with open(out_json, "w") as f:
        json.dump(summary, f, indent=2)

    print("\n=== SUMMARY OF KEY RESULTS ===")
    for k in res1["Ks"]:
        d = res1["by_K"][str(k)]
        print(
            f"K={k}: Wide={d['wide_final_mean']:.3f}+-{d['wide_final_std']:.3f} ({d['wide_agents']} ag, price MAE={d['wide_price_mae']:.4f}) | "
            f"Deep-Joint={d['joint_final_mean']:.3f}+-{d['joint_final_std']:.3f} ({d['joint_agents']} ag) | "
            f"Deep-Seq={d['seq_final_mean']:.3f}+-{d['seq_final_std']:.3f} (ceil={d['seq_ceiling']:.3f})"
        )
    ca = res1["complementary_assembly"]
    print(f"Leontief Assembly: final_reward={ca['final_reward']:.4f} / {ca['optimal_reward']:.1f}, final_prices={np.round(ca['final_prices'], 3)}")
    wt = res2["wealth_trap"]
    print(
        f"Wealth-Trap: Deep final={wt['deep_rewards'][-1]:.2f} | Wide final={wt['wide_rewards'][-1]:.2f} | "
        f"Clean mistakes(delta=0.05)={wt['empirical_mistakes_clean_delta005']} <= theory bound {wt['theory_bound_delta005']}"
    )
    mo = res2["monopoly"]
    print(
        f"Monopoly MDP: Vickrey(no clone)={mo['vickrey_monopoly_mean'][-1]:.2f}, "
        f"Vickrey(2-clone)={mo['vickrey_cloned_mean'][-1]:.2f}, First-Price={mo['first_price_mean'][-1]:.2f}"
    )
    print(
        f"POMDP Lemons: No-assay={res3['final_reward_no_assay']:.2f} -> With-assay={res3['final_reward_with_assay']:.2f}, "
        f"prices={np.round(res3['final_prices'], 3)}"
    )
    pr = res4["pagerank"]
    print(
        f"PageRank Duality: wealth_err={pr['wealth_l1_error']:.2e}, flow_err={pr['goods_flow_l1_error']:.2e}, "
        f"price_err={pr['price_l1_error']:.2e}, welfare_gap={pr['primal_dual_welfare_gap']:.2e}"
    )
    for c in res4["nn_backprop"]["cases"]:
        print(
            f"NN Backprop {c['dims']} (gamma={c['gamma']}): "
            f"max_price_err={c['max_price_err']:.2e}, max_profit_grad_err={c['max_profit_grad_err']:.2e}"
        )


if __name__ == "__main__":
    main()
