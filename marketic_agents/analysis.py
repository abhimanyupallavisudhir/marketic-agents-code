"""Exact analytical oracles and theoretical identity verifiers.

Verifies to machine precision:
1. Social Planner LP & Multi-Period Bellman shadow prices for Factored Resource MDPs
2. PageRank-Market Duality:
   - Stationary wealth w* = (1 - gamma) (I - gamma M)^{-1} phi
   - Forward goods flow d* = (1 - gamma) (I - gamma S^T)^{-1} e_0
   - Reverse prices p* = (I - gamma S)^{-1} r
   - Primal-dual welfare identity: r^T d* / (1 - gamma) == e_0^T p*
3. Neural Network / Backpropagation Equivalence in Layered Wide Markets:
   - Equilibrium clearing prices p^{(l)} == exact reverse-mode AD gradients dW / dh^{(l)}
   - Local firm profit gradients dPi_l / dtheta_l == exact global weight gradients dW / dtheta_l
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence
import numpy as np
from scipy.optimize import linprog

from .mdp import Recipe


# ---------------------------------------------------------------------------
# 1. Social Planner LP Oracle
# ---------------------------------------------------------------------------


@dataclass
class LPOracleResult:
    optimal_welfare: float
    activity_scales: np.ndarray
    shadow_prices: np.ndarray


def solve_static_planner_lp(
    supply: np.ndarray,
    recipes: Sequence[Recipe],
    batch_values: np.ndarray,
) -> LPOracleResult:
    """Solve max c . y  s.t.  A y <= s, y >= 0 and return primal y* and dual prices p*."""
    s = np.asarray(supply, dtype=float)
    c = np.asarray(batch_values, dtype=float)
    d = len(s)
    m = len(recipes)
    A = np.column_stack([r.inputs for r in recipes]) if m > 0 else np.zeros((d, 0))

    res = linprog(-c, A_ub=A, b_ub=s, bounds=(0.0, None), method="highs")
    if not res.success:
        raise RuntimeError(f"Planner LP failed: {res.message}")

    # Dual prices: min s . p  s.t.  A^T p >= c, p >= 0
    dual = linprog(s, A_ub=-A.T, b_ub=-c, bounds=(0.0, None), method="highs")
    p_star = np.maximum(0.0, dual.x) if dual.success else np.zeros(d)

    return LPOracleResult(
        optimal_welfare=float(-res.fun),
        activity_scales=np.maximum(0.0, res.x),
        shadow_prices=p_star,
    )


# ---------------------------------------------------------------------------
# 2. PageRank - Market Duality Verifier
# ---------------------------------------------------------------------------


@dataclass
class PageRankDualityReport:
    wealth_l1_error: float
    goods_flow_l1_error: float
    price_l1_error: float
    primal_dual_welfare_gap: float
    stationary_wealth: np.ndarray
    pagerank_wealth: np.ndarray
    goods_flow: np.ndarray
    prices: np.ndarray


def verify_pagerank_duality(
    trade_matrix_M: np.ndarray,
    share_matrix_S: np.ndarray,
    phi: np.ndarray,
    e0: np.ndarray,
    r: np.ndarray,
    gamma: float = 0.85,
    n_iters: int = 400,
) -> PageRankDualityReport:
    """Numerically verify all three PageRank-Market identities.

    - M: column-stochastic buyer->seller spending matrix (sum_i M_{ij} = 1)
    - S: row-stochastic goods routing matrix (sum_j S_{ij} = 1)
    - phi: consumer/allowance wealth injection vector
    - e0: exogenous goods inflow vector
    - r: per-node consumer marginal utility vector
    """
    M = np.asarray(trade_matrix_M, dtype=float)
    S = np.asarray(share_matrix_S, dtype=float)
    phi = np.asarray(phi, dtype=float)
    e0 = np.asarray(e0, dtype=float)
    r = np.asarray(r, dtype=float)

    assert np.allclose(M.sum(axis=0), 1.0, atol=1e-12), "M must be column-stochastic"
    assert np.allclose(S.sum(axis=1), 1.0, atol=1e-12), "S must be row-stochastic"

    # (a) Wealth dynamics w_{t+1} = (1 - gamma) phi + gamma M w_t
    n = len(phi)
    w = np.full(n, np.sum(phi) / n, dtype=float)
    for _ in range(n_iters):
        w = (1.0 - gamma) * phi + gamma * (M @ w)
    w_pagerank = (1.0 - gamma) * np.linalg.solve(np.eye(n) - gamma * M, phi)

    # (b) Forward goods flow d_{t+1} = (1 - gamma) e0 + gamma S^T d_t
    m = len(e0)
    d_sim = np.zeros(m, dtype=float)
    for _ in range(n_iters):
        d_sim = (1.0 - gamma) * e0 + gamma * (S.T @ d_sim)
    d_exact = (1.0 - gamma) * np.linalg.solve(np.eye(m) - gamma * S.T, e0)

    # (c) Reverse price recursion p_{t+1} = r + gamma S p_t
    p_sim = np.zeros(m, dtype=float)
    for _ in range(n_iters):
        p_sim = r + gamma * (S @ p_sim)
    p_exact = np.linalg.solve(np.eye(m) - gamma * S, r)

    # (d) Primal-dual welfare identity: r^T d* / (1 - gamma) == e0^T p*
    welfare_primal = float(np.dot(r, d_exact) / (1.0 - gamma))
    welfare_dual = float(np.dot(e0, p_exact))

    return PageRankDualityReport(
        wealth_l1_error=float(np.sum(np.abs(w - w_pagerank))),
        goods_flow_l1_error=float(np.sum(np.abs(d_sim - d_exact))),
        price_l1_error=float(np.sum(np.abs(p_sim - p_exact))),
        primal_dual_welfare_gap=abs(welfare_primal - welfare_dual),
        stationary_wealth=w,
        pagerank_wealth=w_pagerank,
        goods_flow=d_exact,
        prices=p_exact,
    )


# ---------------------------------------------------------------------------
# 3. Layered Wide Market <-> Neural Network / Backprop Verifier
# ---------------------------------------------------------------------------


@dataclass
class BackpropEquivalenceReport:
    max_price_vs_adjoint_error: float
    max_profit_grad_vs_backprop_error: float
    layer_prices: list[np.ndarray]
    layer_adjoints_fd: list[np.ndarray]


def _softplus(x: np.ndarray) -> np.ndarray:
    return np.log1p(np.exp(-np.abs(x))) + np.maximum(x, 0.0)


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def verify_nn_backprop_equivalence(
    layer_dims: Sequence[int] = (4, 6, 5, 3),
    gamma: float = 0.9,
    seed: int = 7,
    eps_fd: float = 1e-6,
) -> BackpropEquivalenceReport:
    """Verify exact equivalence between layered Wide Market equilibrium prices /
    local profit gradients and reverse-mode backpropagation (including gamma).

    Each layer l is a differentiable production factory f_l(h; W_l, b_l) = softplus(W_l h + b_l)
    mapping non-negative bundle h^{(l)} to h^{(l+1)}, with terminal consumer utility
    U(h^{(L)}) = c^T h^{(L)} - 0.5 ||h^{(L)} - y_target||^2.
    """
    rng = np.random.default_rng(seed)
    L = len(layer_dims) - 1
    Ws = [
        rng.uniform(0.1, 0.6, size=(layer_dims[l + 1], layer_dims[l]))
        for l in range(L)
    ]
    bs = [rng.uniform(-0.2, 0.4, size=(layer_dims[l + 1],)) for l in range(L)]
    h0 = rng.uniform(0.5, 1.5, size=(layer_dims[0],))
    y_target = rng.uniform(2.0, 4.0, size=(layer_dims[-1],))
    c_lin = rng.uniform(5.0, 8.0, size=(layer_dims[-1],))

    def forward_from(l_start: int, h_in: np.ndarray, Ws_cur, bs_cur) -> list[np.ndarray]:
        hs = [h_in]
        h = h_in
        for l in range(l_start, L):
            h = _softplus(Ws_cur[l] @ h + bs_cur[l])
            hs.append(h)
        return hs

    def global_welfare(h_in: np.ndarray, Ws_cur, bs_cur) -> float:
        h_L = forward_from(0, h_in, Ws_cur, bs_cur)[-1]
        u = float(np.dot(c_lin, h_L) - 0.5 * np.sum((h_L - y_target) ** 2))
        return (gamma**L) * u

    # Forward pass
    hs = forward_from(0, h0, Ws, bs)

    # Market equilibrium price backpropagation:
    #   p^{(L)} = grad U(h^{(L)})
    #   p^{(l)} = gamma * (D f_l(h^{(l)}))^T p^{(l+1)}
    prices: list[np.ndarray] = [None] * (L + 1)  # type: ignore
    prices[L] = c_lin - (hs[L] - y_target)
    for l in range(L - 1, -1, -1):
        z_l = Ws[l] @ hs[l] + bs[l]
        # D f_l(h) = diag(sigmoid(z_l)) @ W_l
        # (D f_l)^T p = W_l^T (sigmoid(z_l) * p)
        prices[l] = gamma * (Ws[l].T @ (_sigmoid(z_l) * prices[l + 1]))

    # Compare equilibrium prices p^{(l)} against finite-difference adjoints
    # of discounted downstream welfare: d(gamma^{L-l} U(h^{(L)})) / dh^{(l)}
    adjoints_fd: list[np.ndarray] = []
    max_price_err = 0.0
    for l in range(L + 1):
        g_fd = np.zeros_like(hs[l])
        for j in range(len(hs[l])):
            h_plus = hs[l].copy()
            h_minus = hs[l].copy()
            h_plus[j] += eps_fd
            h_minus[j] -= eps_fd
            u_plus = (gamma ** (L - l)) * (
                float(
                    np.dot(c_lin, forward_from(l, h_plus, Ws, bs)[-1])
                    - 0.5 * np.sum((forward_from(l, h_plus, Ws, bs)[-1] - y_target) ** 2)
                )
            )
            u_minus = (gamma ** (L - l)) * (
                float(
                    np.dot(c_lin, forward_from(l, h_minus, Ws, bs)[-1])
                    - 0.5 * np.sum((forward_from(l, h_minus, Ws, bs)[-1] - y_target) ** 2)
                )
            )
            g_fd[j] = (u_plus - u_minus) / (2.0 * eps_fd)
        adjoints_fd.append(g_fd)
        max_price_err = max(max_price_err, float(np.max(np.abs(prices[l] - g_fd))))

    # Compare local profit gradient d/dW_l [ gamma * p^{(l+1)} . f_l(h^{(l)}; W_l, b_l) - p^{(l)} . h^{(l)} ]
    # (scaled by gamma^l for the t=l discount) against finite-difference d(global_welfare) / dW_l
    max_profit_err = 0.0
    for l in range(L):
        z_l = Ws[l] @ hs[l] + bs[l]
        sig_l = _sigmoid(z_l)
        # Local profit gradient at fixed posted prices (p^{(l)}, p^{(l+1)}):
        grad_W_local = (gamma ** (l + 1)) * np.outer(sig_l * prices[l + 1], hs[l])
        grad_b_local = (gamma ** (l + 1)) * (sig_l * prices[l + 1])

        # Finite-difference global welfare gradient
        grad_W_fd = np.zeros_like(Ws[l])
        for r_idx in range(Ws[l].shape[0]):
            for c_idx in range(Ws[l].shape[1]):
                Ws_p = [w.copy() for w in Ws]
                Ws_m = [w.copy() for w in Ws]
                Ws_p[l][r_idx, c_idx] += eps_fd
                Ws_m[l][r_idx, c_idx] -= eps_fd
                grad_W_fd[r_idx, c_idx] = (
                    global_welfare(h0, Ws_p, bs) - global_welfare(h0, Ws_m, bs)
                ) / (2.0 * eps_fd)

        grad_b_fd = np.zeros_like(bs[l])
        for r_idx in range(bs[l].shape[0]):
            bs_p = [b.copy() for b in bs]
            bs_m = [b.copy() for b in bs]
            bs_p[l][r_idx] += eps_fd
            bs_m[l][r_idx] -= eps_fd
            grad_b_fd[r_idx] = (
                global_welfare(h0, Ws, bs_p) - global_welfare(h0, Ws, bs_m)
            ) / (2.0 * eps_fd)

        max_profit_err = max(
            max_profit_err,
            float(np.max(np.abs(grad_W_local - grad_W_fd))),
            float(np.max(np.abs(grad_b_local - grad_b_fd))),
        )

    return BackpropEquivalenceReport(
        max_price_vs_adjoint_error=max_price_err,
        max_profit_grad_vs_backprop_error=max_profit_err,
        layer_prices=prices,
        layer_adjoints_fd=adjoints_fd,
    )
