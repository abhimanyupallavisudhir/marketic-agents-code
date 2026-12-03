# marketic-agents

Python library and reproducible experimental suite for **Deep and Wide Market-Based Reinforcement Learning**, accompanying the expanded version of *"Market-based Architectures in RL and Beyond"*.

## Architecture

- `marketic_agents/mdp.py`: `POMDP`, `MDP`, `Recipe`, `FactoredResourceMDP` (resource cone $\mathbb{R}_{\ge 0}^d$ with private holdings), and `PooledQualityPOMDP` (hidden-quality commodity pooling with exact pro-rata allocation).
- `marketic_agents/clearing.py`: Single-unit `FirstPriceAuction`, `VickreyAuction`, and exact multi-good `QuasilinearFisherClearing` (Quasilinear Eisenberg–Gale convex program with $O(N\log N)$ closed-form separable fast path and KKT residual verification).
- `marketic_agents/deep_market.py`: Unified `DeepMarket` with discount/holding tax $\gamma$, plus exact reductions of classical program markets:
  - `make_schmidhuber_market` (Schmidhuber 1987, 1989)
  - `make_hayek_machine` (Baum 1999)
  - `make_chang_vickrey_market` (Chang et al. 2020)
  - `make_bria_market` (Oesterheld et al. 2023)
  - `make_lcs_market` (Holland 1985)
- `marketic_agents/wide_market.py`: `WideMarket` (for `FactoredResourceMDP`) and `POMDPWideMarket` (for `PooledQualityPOMDP`), supporting simultaneous Arrow–Debreu settlement and cash-in-advance clearing.
- `marketic_agents/environments.py`: Benchmark environments (`MultiGoodProductionMDP`, `ComplementaryAssemblyMDP`, `WealthTrapMDP`, `MonopolyCounterexampleMDP`, `ContextualBanditMDP`, `LemonsAssayingPOMDP`, `BlocksWorldMDP`).
- `marketic_agents/entity_envs.py`: General (non-economic) entity-factored RL benchmarks: `CirculantRMAB` (restless bandit), `SysAdmin` (IPPC network repair), `MultiFrozenLake` (multi-robot slippery FrozenLake).
- `marketic_agents/entity_rl.py`: Model-free `WideMarketRL` (local (type, action) agents bidding TD values, uniform-price clearing of the shared resource), `DeepMarketTabular` (joint-action agents, 2-clone Vickrey = joint Q-learning), `DeepMarketNeural` (Double DQN over joint actions), and references: exact joint optimum, fluid LP bound, equilibrium prices, Whittle indices.
- `marketic_agents/coupled_envs.py`: Heterogeneous entities coupled by several unit-capacity resources: `ContestedDockMDP` (three robots, three docks) and `ServerQueueMDP` (four queues, GPU + CPU servers), each with its exact optimum.
- `marketic_agents/coupled_rl.py`: `WideMarketCoupled` (per-step assignment-market clearing at minimal resource prices, so each entity's price is its marginal contribution; optional binding budgets), and controlled baselines sharing its execution and exploration: constrained IQL (max or feasible bootstrap), IQL, VDN, constrained VDN, joint Q-learning.
- `marketic_agents/analysis.py`: Exact social planner LP oracle, PageRank–Market duality verifier, and layered Wide Market $\leftrightarrow$ Neural Network backpropagation verifier.

## Usage

```bash
pip install -e ".[dev]"
pytest -v
python3 experiments/run_all.py
```

`experiments/run_all.py` writes quantitative results to `results/summary.json` and generates all figures in `figures/`:
1. `wide_vs_deep_scaling.{pdf,png}` — Wide vs. Deep-Sequential vs. Deep-Joint scaling ($K=1\dots 5$) and multi-stage Leontief assembly.
2. `wealth_trap_and_monopoly.{pdf,png}` — Escape from wealth-trap (exponential takeover & overbidder bankruptcy) and Vickrey monopoly rent distortion.
3. `pomdp_lemons_assaying.{pdf,png}` — Pooled-Quality POMDP Wide Market (Market for Lemons + Assaying/Certification firm).
4. `pagerank_and_backprop.{pdf,png}` — PageRank–Market duality convergence and layered Wide Market $\equiv$ Backpropagation verification.

### General RL benchmarks

```bash
pip install -e ".[dev,neural]"
python3 experiments/run_rl_benchmarks.py --workers 8   # ~2.5 h on 8 cores; resumable
python3 experiments/plot_rl_benchmarks.py              # figures + results/rl_table.tex
```

Writes `results/rl_benchmarks.json` (all runs and references), `results/rl_summary.json`, `results/rl_table.tex` and `figures/rl_benchmarks_{scaling,curves,prices}.{pdf,png}`. `experiments/diag/dqn_sweep.py` reproduces the neural-Deep-Market FrozenLake diagnosis (`results/dqn_frozenlake_diagnosis.json`).

### Multi-resource coupled RL

```bash
python3 experiments/run_coupled_rl.py --workers 8   # ~2 h on 8 cores
```

Tunes every method (step size × initial value × exploration, 10 seeds), reports the best configuration on 30 fresh seeds, and writes `results/coupled_rl.json` and `results/coupled_table.tex`.

