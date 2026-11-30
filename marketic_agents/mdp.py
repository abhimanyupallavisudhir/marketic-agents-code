"""Core MDP, POMDP, Factored Resource MDP, and Pooled-Quality POMDP interfaces."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Sequence
import numpy as np


class POMDP:
    """Standard discrete-time Partially Observed Markov Decision Process."""

    def __init__(self, gamma: float = 0.95):
        if not (0.0 < gamma <= 1.0):
            raise ValueError(f"gamma must be in (0, 1], got {gamma}")
        self.gamma = gamma

    def reset(self, rng: np.random.Generator | None = None) -> Any:
        raise NotImplementedError

    def observe(self, state: Any, rng: np.random.Generator | None = None) -> Any:
        raise NotImplementedError

    def step(
        self, state: Any, action: Any, rng: np.random.Generator | None = None
    ) -> tuple[Any, float, bool]:
        """Return (next_state, reward, done)."""
        raise NotImplementedError


class MDP(POMDP):
    """Fully observed Markov Decision Process (observation == state)."""

    def observe(self, state: Any, rng: np.random.Generator | None = None) -> Any:
        return state


@dataclass(frozen=True)
class Recipe:
    """Constant-returns production technology transforming input bundle -> output bundle.

    One batch consumes ``inputs`` (shape ``(d,)``) and produces ``outputs`` (shape ``(d,)``)
    plus immediate scalar reward ``reward`` per batch.
    """

    inputs: np.ndarray
    outputs: np.ndarray
    reward: float = 0.0
    name: str = ""

    def __post_init__(self) -> None:
        inp = np.asarray(self.inputs, dtype=float)
        out = np.asarray(self.outputs, dtype=float)
        if inp.ndim != 1 or out.ndim != 1 or inp.shape != out.shape:
            raise ValueError("inputs and outputs must be 1D arrays of equal length")
        if np.any(inp < 0) or np.any(out < 0):
            raise ValueError("inputs and outputs must be non-negative")
        if np.sum(inp) <= 0:
            raise ValueError("recipe must consume a non-zero input bundle")
        object.__setattr__(self, "inputs", inp)
        object.__setattr__(self, "outputs", out)

    @property
    def num_goods(self) -> int:
        return int(self.inputs.shape[0])

    def max_batches(self, bundle: np.ndarray) -> float:
        """Maximum Leontief batch scale supported by ``bundle``."""
        mask = self.inputs > 0
        return float(np.min(bundle[mask] / self.inputs[mask]))


class FactoredResourceMDP(MDP):
    """MDP whose state space is the non-negative resource cone R_{>=0}^d.

    Each agent holds a private goods bundle q[alpha] in R_{>=0}^d, executes a local
    action (or production recipe) on its own bundle, and the global next state and
    reward are the additive sums of all agents' local outputs and rewards (plus
    optional exogenous resource inflow).
    """

    def __init__(
        self,
        num_goods: int,
        gamma: float = 0.95,
        good_names: Sequence[str] | None = None,
        exogenous_inflow: np.ndarray | None = None,
    ):
        super().__init__(gamma=gamma)
        self.num_goods = int(num_goods)
        self.good_names = (
            list(good_names)
            if good_names is not None
            else [f"g{i}" for i in range(self.num_goods)]
        )
        self.exogenous_inflow = (
            np.zeros(self.num_goods, dtype=float)
            if exogenous_inflow is None
            else np.asarray(exogenous_inflow, dtype=float)
        )

    def local_step(
        self,
        bundle: np.ndarray,
        action: Any,
        rng: np.random.Generator | None = None,
    ) -> tuple[np.ndarray, float]:
        """Transform a single agent's private goods bundle.

        By default, ``action`` is either None (noop/dispose) or a ``Recipe``.
        Subclasses can override for stochastic or nonlinear local production.
        """
        bundle = np.asarray(bundle, dtype=float)
        if action is None or np.all(bundle <= 0):
            return np.zeros(self.num_goods, dtype=float), 0.0
        if isinstance(action, Recipe):
            scale = action.max_batches(bundle)
            if scale <= 0:
                return np.zeros(self.num_goods, dtype=float), 0.0
            leftover = bundle - scale * action.inputs
            # Leftover unused inputs remain in the agent's possession only if preserved;
            # by default a recipe transforms the exact Leontief bundle and leaves leftovers idle.
            out_bundle = scale * action.outputs + np.maximum(leftover, 0.0)
            return out_bundle, float(scale * action.reward)
        raise TypeError(f"Unsupported local action: {action!r}")

    def step(
        self,
        state: np.ndarray,
        action: Any,
        rng: np.random.Generator | None = None,
    ) -> tuple[np.ndarray, float, bool]:
        """Single-agent MDP step (used by Deep Market acting on the whole state)."""
        next_s, rew = self.local_step(state, action, rng=rng)
        next_s = next_s + self.exogenous_inflow
        return next_s, rew, False


class PooledQualityPOMDP(POMDP):
    """Factored Resource POMDP with hidden qualities (Pooled-Quality / Lemons model).

    State space S = bigoplus_{g in G} R_{>=0}^{H_g}, represented as a 2D array
    of shape (num_goods, num_qualities) (with zero entries for unused quality slots).

    Observation map pi: S -> Omega = R_{>=0}^{num_goods} is the exact linear
    marginalization pi(s)_g = sum_h s_{g, h}.

    Given observable allocations q[alpha] summing to <= pi(s), each agent receives
    its hidden holding pro-rata:
        s'[alpha]_{g, h} = (q[alpha]_g / pi(s)_g) * s_{g, h}
    guaranteeing exact observation consistency pi(s'[alpha]) = q[alpha] and exact
    mass conservation sum_alpha s'[alpha] <= s.
    """

    def __init__(
        self,
        num_goods: int,
        num_qualities: int,
        gamma: float = 0.95,
        good_names: Sequence[str] | None = None,
        quality_names: Sequence[str] | None = None,
        exogenous_inflow: np.ndarray | None = None,
    ):
        super().__init__(gamma=gamma)
        self.num_goods = int(num_goods)
        self.num_qualities = int(num_qualities)
        self.good_names = (
            list(good_names)
            if good_names is not None
            else [f"g{i}" for i in range(self.num_goods)]
        )
        self.quality_names = (
            list(quality_names)
            if quality_names is not None
            else [f"h{j}" for j in range(self.num_qualities)]
        )
        self.exogenous_inflow = (
            np.zeros((self.num_goods, self.num_qualities), dtype=float)
            if exogenous_inflow is None
            else np.asarray(exogenous_inflow, dtype=float)
        )

    def observe(
        self, state: np.ndarray, rng: np.random.Generator | None = None
    ) -> np.ndarray:
        """Linear marginalization pi(s)_g = sum_h s_{g, h}."""
        s = np.asarray(state, dtype=float)
        return np.sum(s, axis=1)

    def pro_rata_allocate(
        self,
        hidden_state: np.ndarray,
        observable_allocations: dict[str, np.ndarray],
    ) -> dict[str, np.ndarray]:
        """Map observable market allocations to hidden private holdings pro-rata."""
        s = np.asarray(hidden_state, dtype=float)
        obs_supply = self.observe(s)
        hidden_allocs: dict[str, np.ndarray] = {}
        for agent_id, q in observable_allocations.items():
            q_arr = np.asarray(q, dtype=float)
            h_alloc = np.zeros_like(s)
            for g in range(self.num_goods):
                if obs_supply[g] > 1e-15 and q_arr[g] > 0:
                    frac = q_arr[g] / obs_supply[g]
                    h_alloc[g, :] = frac * s[g, :]
            hidden_allocs[agent_id] = h_alloc
        return hidden_allocs

    def local_step(
        self,
        hidden_bundle: np.ndarray,
        action: Any,
        rng: np.random.Generator | None = None,
    ) -> tuple[np.ndarray, float]:
        """Transform a single agent's hidden goods bundle."""
        raise NotImplementedError
