"""Benchmark MDP and POMDP environments for Deep and Wide Markets."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence
import numpy as np

from .mdp import FactoredResourceMDP, MDP, PooledQualityPOMDP, Recipe


# ---------------------------------------------------------------------------
# 1. Multi-Good Parallel Production MDP (Wide vs Deep scaling benchmark)
# ---------------------------------------------------------------------------


class MultiGoodProductionMDP(FactoredResourceMDP):
    """K parallel 2-stage production pipelines: Raw_k -> Mid_k -> Terminal Reward.

    Goods (total d = 2*K):
        0 .. K-1      : Raw_0 .. Raw_{K-1}
        K .. 2K-1     : Mid_0 .. Mid_{K-1}

    At each stage of pipeline k, there are M candidate local recipes:
    - 1 optimal recipe (high conversion yield / reward)
    - M - 1 suboptimal decoy recipes (lower yield / reward)

    Supports both:
    - Wide Market: executes parallel recipes on all 2K goods simultaneously.
    - Deep-Sequential: executes a single local recipe per step on the whole state.
    - Deep-Joint: executes a tuple of K recipes (one per pipeline) simultaneously,
      with action space size M^K per stage.
    """

    def __init__(
        self,
        num_pipelines: int = 3,
        recipes_per_good: int = 4,
        gamma: float = 0.9,
        seed: int = 0,
    ):
        self.K = int(num_pipelines)
        self.M = int(recipes_per_good)
        d = 2 * self.K
        names = [f"Raw_{k}" for k in range(self.K)] + [f"Mid_{k}" for k in range(self.K)]
        super().__init__(num_goods=d, gamma=gamma, good_names=names)

        rng = np.random.default_rng(seed)
        self.stage1_recipes: list[list[Recipe]] = []  # Raw_k -> Mid_k
        self.stage2_recipes: list[list[Recipe]] = []  # Mid_k -> reward

        self.opt_stage1_yields: list[float] = []
        self.opt_stage2_rewards: list[float] = []

        for k in range(self.K):
            s1_list: list[Recipe] = []
            # Optimal stage-1 recipe: 1 Raw_k -> yield_opt Mid_k
            y_opt = 1.0
            self.opt_stage1_yields.append(y_opt)
            inp = np.zeros(d)
            inp[k] = 1.0
            out = np.zeros(d)
            out[self.K + k] = y_opt
            s1_list.append(Recipe(inputs=inp, outputs=out, reward=0.0, name=f"P{k}_S1_opt"))
            # Suboptimal stage-1 decoys
            for m in range(1, self.M):
                y_sub = float(rng.uniform(0.25, 0.7))
                out_sub = np.zeros(d)
                out_sub[self.K + k] = y_sub
                s1_list.append(
                    Recipe(inputs=inp, outputs=out_sub, reward=0.0, name=f"P{k}_S1_sub{m}")
                )
            self.stage1_recipes.append(s1_list)

            s2_list: list[Recipe] = []
            # Optimal stage-2 recipe: 1 Mid_k -> terminal reward r_opt
            r_opt = 10.0 + 0.5 * k
            self.opt_stage2_rewards.append(r_opt)
            inp2 = np.zeros(d)
            inp2[self.K + k] = 1.0
            out2 = np.zeros(d)
            s2_list.append(Recipe(inputs=inp2, outputs=out2, reward=r_opt, name=f"P{k}_S2_opt"))
            # Suboptimal stage-2 decoys
            for m in range(1, self.M):
                r_sub = float(rng.uniform(2.0, 0.65 * r_opt))
                s2_list.append(
                    Recipe(inputs=inp2, outputs=out2, reward=r_sub, name=f"P{k}_S2_sub{m}")
                )
            self.stage2_recipes.append(s2_list)

    def all_local_recipes(self) -> list[Recipe]:
        recipes: list[Recipe] = []
        for k in range(self.K):
            recipes.extend(self.stage1_recipes[k])
            recipes.extend(self.stage2_recipes[k])
        return recipes

    def initial_raw_bundle(self, qty_per_good: float = 1.0) -> np.ndarray:
        s = np.zeros(self.num_goods, dtype=float)
        s[: self.K] = qty_per_good
        return s

    def exact_shadow_prices(self) -> np.ndarray:
        """Exact Bellman/LP equilibrium prices p* under discount gamma."""
        p = np.zeros(self.num_goods, dtype=float)
        for k in range(self.K):
            p[self.K + k] = self.opt_stage2_rewards[k]
            p[k] = self.gamma * self.opt_stage1_yields[k] * p[self.K + k]
        return p

    def optimal_batch_discounted_return(self, qty_per_good: float = 1.0) -> float:
        """Optimal discounted return from one raw bundle (2 parallel steps: t=0 S1, t=1 S2)."""
        return float(
            qty_per_good
            * self.gamma
            * sum(
                y * r
                for y, r in zip(self.opt_stage1_yields, self.opt_stage2_rewards)
            )
        )

    def step(
        self,
        state: np.ndarray,
        action: Any,
        rng: np.random.Generator | None = None,
    ) -> tuple[np.ndarray, float, bool]:
        """Supports single Recipe (Deep-Sequential) OR list/tuple of Recipes (Deep-Joint)."""
        s = np.asarray(state, dtype=float).copy()
        if action is None:
            return s, 0.0, False
        if isinstance(action, Recipe):
            nxt, rew = self.local_step(s, action, rng=rng)
            return nxt, rew, False
        if isinstance(action, (list, tuple)):
            # Apply recipes in parallel on disjoint goods
            total_rew = 0.0
            next_s = s.copy()
            for rec in action:
                if rec is None:
                    continue
                scale = rec.max_batches(next_s)
                if scale > 0:
                    next_s = next_s - scale * rec.inputs + scale * rec.outputs
                    total_rew += scale * rec.reward
            return np.maximum(0.0, next_s), float(total_rew), False
        raise TypeError(f"Unsupported action: {action!r}")


# ---------------------------------------------------------------------------
# 2. Complementary Assembly MDP (Leontief complements: Iron+Coal -> Steel, etc.)
# ---------------------------------------------------------------------------


class ComplementaryAssemblyMDP(FactoredResourceMDP):
    """Multi-stage Leontief assembly economy with complements and substitutes.

    Goods (d = 6):
        0: Ore, 1: Coal, 2: Wood, 3: Steel, 4: Frame, 5: Machine

    Optimal supply chain:
        1 Ore + 1 Coal -> 1 Steel       (Smelt_opt)
        1 Wood         -> 1 Frame       (Mill_opt)
        1 Steel + 1 Frame -> 1 Machine  (Assemble_opt)
        1 Machine      -> reward 15.0   (Consume_Machine)

    Suboptimal/decoy alternatives:
        Smelt_bad: 1 Ore + 1 Coal -> 0.5 Steel
        Mill_bad : 1 Wood -> 0.5 Frame
        Assemble_bad: 1 Steel + 1 Frame -> 0.5 Machine
        Sell_Ore/Coal/Wood (direct low reward 1.0), Sell_Steel (3.0), Sell_Frame (2.0)
    """

    def __init__(self, gamma: float = 0.9):
        names = ["Ore", "Coal", "Wood", "Steel", "Frame", "Machine"]
        inflow = np.array([1.0, 1.0, 1.0, 0.0, 0.0, 0.0], dtype=float)
        super().__init__(
            num_goods=6, gamma=gamma, good_names=names, exogenous_inflow=inflow
        )
        self.recipes: list[Recipe] = [
            # Optimal supply chain
            Recipe([1, 1, 0, 0, 0, 0], [0, 0, 0, 1, 0, 0], reward=0.0, name="Smelt_opt"),
            Recipe([0, 0, 1, 0, 0, 0], [0, 0, 0, 0, 1, 0], reward=0.0, name="Mill_opt"),
            Recipe([0, 0, 0, 1, 1, 0], [0, 0, 0, 0, 0, 1], reward=0.0, name="Assemble_opt"),
            Recipe([0, 0, 0, 0, 0, 1], [0, 0, 0, 0, 0, 0], reward=15.0, name="Consume_Machine"),
            # Wasteful/suboptimal production decoys
            Recipe([1, 1, 0, 0, 0, 0], [0, 0, 0, 0.5, 0, 0], reward=0.0, name="Smelt_bad"),
            Recipe([0, 0, 1, 0, 0, 0], [0, 0, 0, 0, 0.5, 0], reward=0.0, name="Mill_bad"),
            Recipe([0, 0, 0, 1, 1, 0], [0, 0, 0, 0, 0, 0.5], reward=0.0, name="Assemble_bad"),
            # Short-sighted direct-sale decoys
            Recipe([1, 0, 0, 0, 0, 0], [0, 0, 0, 0, 0, 0], reward=1.0, name="Sell_Ore"),
            Recipe([0, 1, 0, 0, 0, 0], [0, 0, 0, 0, 0, 0], reward=1.0, name="Sell_Coal"),
            Recipe([0, 0, 1, 0, 0, 0], [0, 0, 0, 0, 0, 0], reward=1.0, name="Sell_Wood"),
            Recipe([0, 0, 0, 1, 0, 0], [0, 0, 0, 0, 0, 0], reward=3.0, name="Sell_Steel"),
            Recipe([0, 0, 0, 0, 1, 0], [0, 0, 0, 0, 0, 0], reward=2.0, name="Sell_Frame"),
        ]

    def optimal_steady_state_reward(self) -> float:
        """At steady state with inflow (1,1,1,0,0,0), optimal output is 1 Machine/step = 15.0."""
        return 15.0


# ---------------------------------------------------------------------------
# 3. Wealth-Trap / Exponential Takeover Environment
# ---------------------------------------------------------------------------


class WealthTrapMDP(FactoredResourceMDP):
    """Single-good stationary resource market testing Wealth-Trap vs Exponential Takeover.

    Each step, 1.0 unit of good 0 arrives exogenously.
    - Incumbent earns r_sub (e.g. 5.0) per unit and starts with huge wealth (e.g. 100.0).
    - Challenger earns r_opt (e.g. 10.0) per unit and starts with tiny wealth (e.g. 0.01).
    - Optional overbidder bids 15.0 but earns only r_bad (e.g. 2.0).
    """

    def __init__(
        self,
        r_sub: float = 5.0,
        r_opt: float = 10.0,
        r_bad: float = 2.0,
    ):
        super().__init__(
            num_goods=1,
            gamma=1.0,
            good_names=["Resource"],
            exogenous_inflow=np.array([1.0]),
        )
        self.rec_sub = Recipe([1.0], [0.0], reward=r_sub, name="Incumbent_sub")
        self.rec_opt = Recipe([1.0], [0.0], reward=r_opt, name="Challenger_opt")
        self.rec_bad = Recipe([1.0], [0.0], reward=r_bad, name="Overbidder_bad")

    def reset(self, rng: np.random.Generator | None = None) -> np.ndarray:
        return np.array([1.0], dtype=float)

    def step(
        self, state: np.ndarray, action: Any, rng: np.random.Generator | None = None
    ) -> tuple[np.ndarray, float, bool]:
        _, rew = self.local_step(state, action, rng=rng)
        return np.array([1.0], dtype=float), rew, False


# ---------------------------------------------------------------------------
# 4. Monopoly Counterexample MDP (Vickrey without clones vs with clones)
# ---------------------------------------------------------------------------


class MonopolyCounterexampleMDP(MDP):
    """3-state MDP demonstrating Vickrey monopoly rent distortion without clones.

    States: 's0', 's1', 's2', 'terminal'
    - From 's0': action 'L' -> 's1' (r=0), action 'R' -> 's2' (r=0).
    - From 's1': action 'best_L' -> 'terminal' (r=r_L, default 10.0),
                 action 'bad_L'  -> 'terminal' (r=0.0).
    - From 's2': action 'best_R' -> 'terminal' (r=r_R, default 6.0).

    Without a clone of 'best_L' at s1:
    - Second-highest bid at s1 is 0.0, so Vickrey pays 0.0 to the 'L' agent at s0!
    - With two clones of 'best_R' at s2, second-highest bid at s2 is r_R=6.0, so
      Vickrey pays 6.0*gamma to the 'R' agent at s0!
    - Unique truth-telling Vickrey equilibrium picks 'R' (return 6*gamma) instead of 'L' (10*gamma)!
    """

    def __init__(self, r_L: float = 10.0, r_R: float = 6.0, gamma: float = 0.9):
        super().__init__(gamma=gamma)
        self.r_L = float(r_L)
        self.r_R = float(r_R)

    def reset(self, rng: np.random.Generator | None = None) -> str:
        return "s0"

    def step(
        self, state: str, action: str, rng: np.random.Generator | None = None
    ) -> tuple[str, float, bool]:
        if state == "s0":
            if action == "L":
                return "s1", 0.0, False
            if action == "R":
                return "s2", 0.0, False
        elif state == "s1":
            if action == "best_L":
                return "terminal", self.r_L, True
            return "terminal", 0.0, True
        elif state == "s2":
            if action == "best_R":
                return "terminal", self.r_R, True
            return "terminal", 0.0, True
        return "terminal", 0.0, True


# ---------------------------------------------------------------------------
# 5. Contextual Bandit MDP (BRIA reduction)
# ---------------------------------------------------------------------------


class ContextualBanditMDP(MDP):
    """1-step episodic contextual decision problem for BRIA reduction."""

    def __init__(self, num_contexts: int = 4, num_arms: int = 5, seed: int = 42):
        super().__init__(gamma=1.0)
        rng = np.random.default_rng(seed)
        self.num_contexts = num_contexts
        self.num_arms = num_arms
        self.reward_matrix = rng.uniform(0.5, 10.0, size=(num_contexts, num_arms))
        # Ensure unique clear optimum per context
        for c in range(num_contexts):
            best = c % num_arms
            self.reward_matrix[c, best] = 10.0 + c

    def reset(self, rng: np.random.Generator | None = None) -> int:
        if rng is None:
            rng = np.random.default_rng()
        return int(rng.integers(self.num_contexts))

    def step(
        self, state: int, action: int, rng: np.random.Generator | None = None
    ) -> tuple[int, float, bool]:
        rew = float(self.reward_matrix[int(state), int(action)])
        return -1, rew, True

    def optimal_reward(self, context: int) -> float:
        return float(np.max(self.reward_matrix[context]))


# ---------------------------------------------------------------------------
# 6. Pooled-Quality POMDP: Market for Lemons + Assaying/Certification
# ---------------------------------------------------------------------------


class LemonsAssayingPOMDP(PooledQualityPOMDP):
    """Pooled-Quality Wide Market POMDP demonstrating hidden qualities and assaying.

    Observable goods (G = 3):
        0: RawOre        (unlabeled pool containing hidden Pure and Impure units)
        1: CertifiedPure (labeled good)
        2: CertifiedImpure (labeled good)
    Hidden qualities (H = 2):
        0: Pure, 1: Impure

    Each step, exogenous inflow adds (1.0 Pure, 1.0 Impure) of RawOre (obs supply = 2.0).
    Actions:
    - 'forge_raw': uses RawOre -> earns 10/unit on Pure, 0/unit on Impure (avg 5.0).
    - 'recycler_raw': uses RawOre -> earns 4/unit on Pure or Impure (avg 4.0).
    - 'assay': sorts RawOre into CertifiedPure (for Pure units) and CertifiedImpure
               (for Impure units) with yield 1.0 (cost is 1-step discount gamma).
    - 'forge_cert': uses CertifiedPure -> earns 10/unit on Pure, 0 on Impure.
    - 'recycler_cert': uses CertifiedImpure -> earns 4/unit on either quality.

    Without assaying, max welfare per step is 2.0 * 5.0 = 10.0.
    With assaying (at gamma = 0.9), steady-state reward is 1.0 * 10 + 1.0 * 4 = 14.0
    (discounted value per raw batch = 0.9 * 14.0 = 12.6 > 10.0)!
    """

    def __init__(self, gamma: float = 0.9, pure_inflow: float = 1.0, impure_inflow: float = 1.0):
        inflow = np.zeros((3, 2), dtype=float)
        inflow[0, 0] = pure_inflow
        inflow[0, 1] = impure_inflow
        super().__init__(
            num_goods=3,
            num_qualities=2,
            gamma=gamma,
            good_names=["RawOre", "CertifiedPure", "CertifiedImpure"],
            quality_names=["Pure", "Impure"],
            exogenous_inflow=inflow,
        )

    def local_step(
        self,
        hidden_bundle: np.ndarray,
        action: Any,
        rng: np.random.Generator | None = None,
    ) -> tuple[np.ndarray, float]:
        h = np.asarray(hidden_bundle, dtype=float)
        out = np.zeros_like(h)
        if action is None:
            return out, 0.0
        if action == "forge_raw":
            # Consumes RawOre (good 0): 10 per Pure, 0 per Impure
            return out, float(10.0 * h[0, 0])
        if action == "recycler_raw":
            return out, float(4.0 * (h[0, 0] + h[0, 1]))
        if action == "assay":
            # Sorts RawOre by hidden quality into CertifiedPure (1) and CertifiedImpure (2)
            out[1, 0] = h[0, 0]
            out[2, 1] = h[0, 1]
            return out, 0.0
        if action == "forge_cert":
            return out, float(10.0 * h[1, 0])
        if action == "recycler_cert":
            return out, float(4.0 * (h[2, 0] + h[2, 1]))
        raise ValueError(f"Unknown action {action!r}")


# ---------------------------------------------------------------------------
# 7. Blocks World MDP (completing Baum 1999 / baum.py)
# ---------------------------------------------------------------------------


class BlocksWorldMDP(MDP):
    """Simplified Baum (1999) Blocks World for Hayek Machine verification.

    State: tuple of stacks (each stack is a tuple of color ints), plus held block (int or 0).
    Goal: match stack 1 to target stack 0 to collect terminal reward.
    """

    def __init__(
        self,
        target: tuple[int, ...] = (1, 2),
        init_stacks: tuple[tuple[int, ...], ...] = ((2, 1), ()),
        gamma: float = 0.95,
    ):
        super().__init__(gamma=gamma)
        self.target = target
        self.init_stacks = init_stacks
        self.num_stacks = len(init_stacks)

    def reset(self, rng: np.random.Generator | None = None) -> tuple:
        return (self.init_stacks, 0)

    def available_actions(self, state: tuple) -> list[tuple[int, str]]:
        stacks, held = state
        acts: list[tuple[int, str]] = []
        if held == 0:
            for i, st in enumerate(stacks):
                if len(st) > 0:
                    acts.append((i, "grab"))
        else:
            for i in range(len(stacks)):
                acts.append((i, "drop"))
        return acts

    def step(
        self, state: tuple, action: tuple[int, str], rng: np.random.Generator | None = None
    ) -> tuple[tuple, float, bool]:
        stacks, held = state
        stacks_l = [list(st) for st in stacks]
        idx, kind = action
        if kind == "grab" and held == 0 and len(stacks_l[idx]) > 0:
            held = stacks_l[idx].pop()
        elif kind == "drop" and held != 0:
            stacks_l[idx].append(held)
            held = 0
        new_stacks = tuple(tuple(st) for st in stacks_l)
        done = new_stacks[0] == self.target and held == 0
        reward = 10.0 if done else 0.0
        return (new_stacks, held), reward, done
