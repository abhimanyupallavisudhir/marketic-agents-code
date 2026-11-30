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
- `marketic_agents/general_rl.py` & `marketic_agents/rl_baselines.py`: `ResourceCoupledMDP`, `DiscreteWideMarket` (non-binding and true hard-budget Kelly-staked modes, plus `CoaseanBundleTrader`), five general non-economic RL benchmarks (`MultiRobotGridworldMDP`, `ContestedDockGridworldMDP`, `MultiServerQueueMDP`, `MultiStackBlocksWorldMDP`, `StagHuntGridworldMDP`), and standard/CTDE RL baselines (`JointQLearning`, `IndependentQLearning`, `ValueDecompositionNetwork`, `ConstrainedIQL`, `DeepSequentialRLMarket`, `DeepJointRLMarket`).
- `marketic_agents/environments.py`: Resource/market benchmark environments (`MultiGoodProductionMDP`, `ComplementaryAssemblyMDP`, `WealthTrapMDP`, `MonopolyCounterexampleMDP`, `ContextualBanditMDP`, `LemonsAssayingPOMDP`, `BlocksWorldMDP`).
- `marketic_agents/analysis.py`: Exact social planner LP oracle, PageRank–Market duality verifier, and layered Wide Market $\leftrightarrow$ Neural Network backpropagation verifier.

## Usage

```bash
pip install -e ".[dev]"
pytest -v
python3 experiments/run_all.py
python3 experiments/run_general_rl.py
python3 experiments/run_ablations.py
```

The experiment scripts write quantitative results to `results/{summary,general_rl_summary,ablations_summary}.json` and generate all figures in `figures/`:
1. `wide_vs_deep_scaling.{pdf,png}` — Wide vs. Deep-Sequential vs. Deep-Joint scaling ($K=1\dots 5$) and multi-stage Leontief assembly.
2. `wealth_trap_and_monopoly.{pdf,png}` — Escape from wealth-trap (exponential takeover & overbidder bankruptcy) and Vickrey monopoly rent distortion.
3. `pomdp_lemons_assaying.{pdf,png}` — Pooled-Quality POMDP Wide Market (Market for Lemons + Assaying/Certification firm).
4. `pagerank_and_backprop.{pdf,png}` — PageRank–Market duality convergence and layered Wide Market $\equiv$ Backpropagation verification.
5. `general_rl_scaling.{pdf,png}` — General RL scaling on Multi-Robot Spatial Gridworld ($4\times 4$, walls) and Multi-Stack Blocks World (Baum 1999 scaled).
6. `general_rl_coupling.{pdf,png}` — Resource-coupled RL (Contested-Dock Warehouse & Stochastic Multi-Server Queue Scheduling) and non-convex Stag-Hunt coordination with Coasean firms.
7. `general_rl_ablations.{pdf,png}` — Controlled CTDE (VDN, Constrained-VDN, Constrained-IQL) and hard-budget Kelly-staking ablations.
