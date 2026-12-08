"""Empirical point-of-sale cross-elasticity estimation, signed interaction-graph
diagnostics, and derived Dominick's matrix loaders (Sec. II.B, SM Sec. S2,
Table S1).

Conventions:
  - Log-linear promotional demand:
      ln q_i(x) = mu_i + eta_{ii} x_i + sum_{j != i} eta_{ij} x_j.
  - Second-order profit expansion [Eq. (1), K = 2]:
      r_i^{own} = q_i^0 (m_i^1 exp(eta_{ii}) - m_i^0),
      r_i = r_i^{own} + sum_{k != i} m_k^0 q_k^0 (exp(eta_{ki}) - 1),
      Q_{ij} = r_i^{own} (exp(eta_{ij}) - 1) + r_j^{own} (exp(eta_{ji}) - 1)  (i != j).
    Negative Q_{ij} < 0 indicates substitute cannibalization; positive Q_{ij} > 0
    indicates complementary halo.
  - Signed triangle frustration (SM Sec. S2): a triangle (i, j, k) is frustrated
    iff Q_{ij} Q_{jk} Q_{ki} < 0.
  - Spectral-entropy effective rank: r_eff(Q) = exp(-sum_k p_k ln p_k) with
    p_k = sigma_k / sum_l sigma_l over nonzero singular values sigma_k of Q.
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from .encodings import PricingInstance, qubo_to_ising

DOMINICKS_CATEGORIES: tuple[str, ...] = (
    "dominicks_beer",
    "dominicks_canned_soup",
    "dominicks_oj",
    "dominicks_tuna",
)

BEER_SCALING_SIZES: tuple[int, ...] = (50, 75, 100)

DEFAULT_DOMINICKS_NPZ: Path = (
    Path(__file__).resolve().parents[1] / "data" / "dominicks_matrices.npz"
)


def seasonal_controls(
    time_idx: np.ndarray,
    period: float = 52.0,
    n_harmonics: int = 3,
) -> np.ndarray:
    """Standardized linear trend and Fourier seasonal harmonics for period P."""
    t = np.asarray(time_idx, dtype=np.float64)
    t_norm = (t - float(np.mean(t))) / max(float(np.std(t)), 1.0)
    cols = [t_norm]
    for k in range(1, int(n_harmonics) + 1):
        angle = 2.0 * np.pi * k * t / float(period)
        cols.append(np.sin(angle))
        cols.append(np.cos(angle))
    return np.column_stack(cols)


def _omp_select_support(
    X: np.ndarray,
    y: np.ndarray,
    k_max: int,
    tol: float = 1e-12,
) -> list[int]:
    """Greedy orthogonal matching pursuit selecting up to k_max predictors."""
    n_cols = X.shape[1]
    k_lim = min(int(k_max), n_cols)
    active_mask = np.linalg.norm(X, axis=0) > 1e-12

    support: list[int] = []
    chosen = np.zeros(n_cols, dtype=bool)
    resid = np.asarray(y, dtype=np.float64).copy()

    for _ in range(k_lim):
        if float(np.dot(resid, resid)) <= tol * tol:
            break
        corr = np.abs(X.T @ resid)
        corr[~active_mask | chosen] = -1.0
        best = int(np.argmax(corr))
        if corr[best] <= tol:
            break
        support.append(best)
        chosen[best] = True
        X_s = X[:, support]
        beta, _, _, _ = np.linalg.lstsq(X_s, y, rcond=None)
        resid = y - X_s @ beta

    return support


def estimate_cross_elasticities(
    X_promo: np.ndarray,
    Y_log_units: np.ndarray,
    controls: np.ndarray | None = None,
    method: str = "sparse_omp",
    max_neighbors: int = 8,
    ridge: float = 1e-3,
    normalize_omp: bool = True,
    prune_t_stat: float | None = None,
    clip_eta: float | None = 2.5,
) -> np.ndarray:
    """Estimate M x M cross-promotional elasticity matrix eta_{ij} (SM Sec. S2).

    `method="dense_ols"` solves ordinary least squares (with optional ridge
    stabilization `ridge > 0` after Frisch-Waugh-Lovell projection orthogonal
    to `[1, controls]`). `method="sparse_omp"` retains the own-item effect
    eta_{ii} and selects at most `max_neighbors` cross-item predictors per SKU
    via orthogonal matching pursuit, followed by least-squares refitting and
    optional two-sided |t| > prune_t_stat thresholding.
    """
    X = np.asarray(X_promo, dtype=np.float64)
    Y = np.asarray(Y_log_units, dtype=np.float64)
    if X.ndim != 2 or Y.ndim != 2 or X.shape != Y.shape:
        raise ValueError(f"X_promo {X.shape} and Y_log_units {Y.shape} must share shape (T, M)")
    T, M = X.shape

    if controls is not None and np.asarray(controls).size > 0:
        G = np.asarray(controls, dtype=np.float64)
        if G.ndim == 1:
            G = G[:, None]
        C = np.column_stack([np.ones(T, dtype=np.float64), G])
    else:
        C = np.ones((T, 1), dtype=np.float64)

    if method == "dense_ols":
        if ridge <= 0.0:
            design = np.column_stack([X, C])
            coef, _, _, _ = np.linalg.lstsq(design, Y, rcond=None)
            eta = coef[:M, :].T
        else:
            Q_c, _ = np.linalg.qr(C, mode="reduced")
            X_res = X - Q_c @ (Q_c.T @ X)
            Y_res = Y - Q_c @ (Q_c.T @ Y)
            XtX = X_res.T @ X_res + float(ridge) * np.eye(M, dtype=np.float64)
            eta = np.linalg.solve(XtX, X_res.T @ Y_res).T
    elif method == "sparse_omp":
        Q_c, _ = np.linalg.qr(C, mode="reduced")
        X_res = X - Q_c @ (Q_c.T @ X)
        Y_res = Y - Q_c @ (Q_c.T @ Y)
        eta = np.zeros((M, M), dtype=np.float64)
        k_cap = max(1, min(int(max_neighbors), M - 1))

        for i in range(M):
            xi = X_res[:, i]
            yi = Y_res[:, i]
            denom = float(xi @ xi)
            own_coef = float((xi @ yi) / (denom + 1e-8)) if normalize_omp else (
                float((xi @ yi) / denom) if denom > 1e-10 else 0.0
            )
            yi_rem = yi - own_coef * xi

            other_idx = [j for j in range(M) if j != i]
            X_oth = X_res[:, other_idx]
            norms = np.linalg.norm(X_oth, axis=0)
            valid = [idx_o for idx_o, nm in enumerate(norms) if nm > 1e-8]
            if not valid:
                eta[i, i] = own_coef
                continue

            if normalize_omp:
                X_v = X_oth[:, valid] / norms[valid][None, :]
                k_sel = min(k_cap, len(valid), max(1, T - C.shape[1] - 2))
            else:
                X_v = X_oth[:, valid]
                k_sel = min(k_cap, len(valid), max(1, T // 15))

            sel_local = _omp_select_support(X_v, yi_rem, k_sel)
            if not sel_local:
                eta[i, i] = own_coef
                continue

            sel_global = [other_idx[valid[c]] for c in sel_local]
            cols_fit = [i] + sel_global
            X_sub = X_res[:, cols_fit]
            beta_sub, _, _, _ = np.linalg.lstsq(X_sub, yi, rcond=None)
            eta[i, i] = float(beta_sub[0])

            if prune_t_stat is not None:
                resid = yi - X_sub @ beta_sub
                dof = max(T - C.shape[1] - X_sub.shape[1], 1)
                sigma2 = float((resid @ resid) / dof)
                cov = sigma2 * np.linalg.pinv(X_sub.T @ X_sub)
                se = np.sqrt(np.maximum(np.diag(cov), 1e-12))
                t_vals = np.abs(beta_sub / se)
                for pos, col_j in enumerate(sel_global, start=1):
                    if t_vals[pos] > float(prune_t_stat):
                        eta[i, col_j] = float(beta_sub[pos])
            else:
                for pos, col_j in enumerate(sel_global, start=1):
                    eta[i, col_j] = float(beta_sub[pos])
    else:
        raise ValueError(f"Unknown estimator method: {method!r}")

    if clip_eta is not None:
        eta = np.clip(eta, -float(clip_eta), float(clip_eta))
    return eta


def elasticities_to_bqp(
    eta: np.ndarray,
    base_units: np.ndarray,
    base_margin: np.ndarray,
    promo_margin: np.ndarray,
    clip_eta: float = 1.5,
) -> tuple[np.ndarray, np.ndarray]:
    """Map log-linear elasticity matrix eta_{ij} to symmetric binary pricing
    parameters (r, Q) in Eq. (1) with K = 2:
      Pi(x) - Pi(0) = sum_i r_i x_i + sum_{i<j} Q_{ij} x_i x_j.
    """
    eta_c = np.clip(np.asarray(eta, dtype=np.float64), -float(clip_eta), float(clip_eta))
    q0 = np.asarray(base_units, dtype=np.float64)
    m0 = np.asarray(base_margin, dtype=np.float64)
    m1 = np.asarray(promo_margin, dtype=np.float64)

    r_own = q0 * (m1 * np.exp(np.diag(eta_c)) - m0)
    E_cross = np.exp(eta_c) - 1.0
    np.fill_diagonal(E_cross, 0.0)

    r = r_own + (m0 * q0) @ E_cross
    delta = r_own[:, None] * E_cross
    Q = delta + delta.T
    np.fill_diagonal(Q, 0.0)
    return r, Q


def structural_pos_metrics(
    r: np.ndarray,
    Q: np.ndarray,
    tol: float = 1e-12,
) -> dict[str, float | int]:
    """Empirical interaction-graph diagnostics reported in Sec. II.B, SM Sec. S2,
    and Table S1: density d, positive halo fraction f_halo, degree distribution,
    spectral-entropy effective rank r_eff(Q), signed triangle frustration ratio,
    margin-to-cross dominance, and objective Ising dynamic range [Eq. (2)].
    """
    r_arr = np.asarray(r, dtype=np.float64).ravel()
    Q_raw = np.asarray(Q, dtype=np.float64)
    Q_sym = 0.5 * (Q_raw + Q_raw.T)
    np.fill_diagonal(Q_sym, 0.0)
    M = int(r_arr.shape[0])
    Qu = np.triu(Q_sym, k=1)

    n_edges = int(np.sum(np.abs(Qu) > tol))
    max_edges = M * (M - 1) // 2
    density = float(n_edges / max_edges) if max_edges > 0 else 0.0

    n_halo = int(np.sum(Qu > tol))
    n_canni = int(np.sum(Qu < -tol))
    f_halo = float(n_halo / n_edges) if n_edges > 0 else 0.0

    adj = (np.abs(Q_sym) > tol).astype(np.float64)
    degrees = adj.sum(axis=1)

    svals = np.linalg.svd(Q_sym, compute_uv=False)
    s_sum = float(np.sum(svals))
    if s_sum > tol:
        p_sv = svals[svals > tol] / s_sum
        eff_rank = float(math.exp(-float(np.sum(p_sv * np.log(p_sv)))))
    else:
        eff_rank = 0.0
    eff_rank_norm = float(eff_rank / M) if M > 0 else 0.0

    sum_abs_r = float(np.sum(np.abs(r_arr)))
    sum_abs_Qu = float(np.sum(np.abs(Qu)))
    margin_to_cross_global = float(sum_abs_r / sum_abs_Qu) if sum_abs_Qu > tol else float("inf")
    row_abs_Q = np.sum(np.abs(Q_sym), axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        per_sku = np.where(row_abs_Q > tol, np.abs(r_arr) / row_abs_Q, np.nan)
    finite_per_sku = per_sku[np.isfinite(per_sku)]
    margin_to_cross_sku_median = (
        float(np.median(finite_per_sku)) if finite_per_sku.size > 0 else float("inf")
    )

    S_sign = np.sign(np.where(np.abs(Q_sym) > tol, Q_sym, 0.0))
    total_tri = float(np.trace(adj @ adj @ adj) / 6.0)
    signed_tri = float(np.trace(S_sign @ S_sign @ S_sign) / 6.0)
    if total_tri > 0.5:
        n_frust_tri = max(0.0, 0.5 * (total_tri - signed_tri))
        frust_ratio = float(n_frust_tri / total_tri)
    else:
        n_frust_tri = 0.0
        frust_ratio = 0.0
    max_tri = M * (M - 1) * (M - 2) // 6
    frust_tri_density = float(n_frust_tri / max_tri) if max_tri > 0 else 0.0

    Q_qubo = -Qu.copy()
    np.fill_diagonal(Q_qubo, -r_arr)
    h, J, _ = qubo_to_ising(Q_qubo)
    vals = np.concatenate([np.abs(h).ravel(), np.abs(J[np.triu_indices(M, k=1)])])
    nz_vals = vals[vals > tol]
    dr_ising_obj = float(nz_vals.max() / nz_vals.min()) if nz_vals.size > 0 else 1.0

    return {
        "M": M,
        "n_edges": n_edges,
        "density": density,
        "n_halo_edges": n_halo,
        "n_canni_edges": n_canni,
        "f_halo": f_halo,
        "deg_mean": float(np.mean(degrees)),
        "deg_median": float(np.median(degrees)),
        "deg_std": float(np.std(degrees)),
        "deg_p90": float(np.percentile(degrees, 90)),
        "deg_max": int(np.max(degrees)) if M > 0 else 0,
        "eff_rank": eff_rank,
        "eff_rank_norm": eff_rank_norm,
        "margin_to_cross_global": margin_to_cross_global,
        "margin_to_cross_sku_median": margin_to_cross_sku_median,
        "n_triangles": int(round(total_tri)),
        "n_frustrated_triangles": int(round(n_frust_tri)),
        "frustration_ratio": frust_ratio,
        "frust_tri_density": frust_tri_density,
        "dr_ising_obj": dr_ising_obj,
    }


def load_dominicks_matrices(
    path: str | Path | None = None,
) -> dict[str, Any]:
    """Load derived numerical Dominick's matrices from `data/dominicks_matrices.npz`.

    Returns a dictionary containing:
      - `categories`: mapping over `DOMINICKS_CATEGORIES` (Beer, Canned Soup,
        Orange Juice, Tuna), each providing `sku_ids` (int64 > 0), unit
        economics, dense OLS and sparse OMP elasticity/BQP matrices
        (`eta_ols`, `eta_omp`, `r_ols`, `Q_ols`, `r_omp`, `Q_omp`), and panel
        metadata (`M`, `T`, `n_stores`, `promo_rate`).
      - `beer_scaling`: Beer ridge-calibrated slices at M in {50, 75, 100}
        with strictly positive int64 `upcs`, `p_reg`, `base_demand`,
        `raw_margin_pct`, and `beta_ridge`.
    """
    npz_path = Path(path) if path is not None else DEFAULT_DOMINICKS_NPZ
    if not npz_path.exists():
        raise FileNotFoundError(f"Derived Dominick's archive not found: {npz_path}")

    with np.load(npz_path, allow_pickle=False) as arc:
        categories: dict[str, dict[str, Any]] = {}
        for cat in DOMINICKS_CATEGORIES:
            prefix = f"{cat}__"
            sku_ids = np.asarray(arc[f"{prefix}sku_ids"], dtype=np.int64)
            if sku_ids.dtype != np.int64 or bool(np.any(sku_ids <= 0)):
                raise ValueError(f"Invalid int64 SKU identifiers in {cat}")
            categories[cat] = {
                "category": cat,
                "M": int(arc[f"{prefix}M"].item()),
                "T": int(arc[f"{prefix}T"].item()),
                "n_stores": int(arc[f"{prefix}n_stores"].item()),
                "promo_rate": float(arc[f"{prefix}promo_rate"].item()),
                "sku_ids": sku_ids,
                "base_units": np.asarray(arc[f"{prefix}base_units"], dtype=np.float64),
                "base_price": np.asarray(arc[f"{prefix}base_price"], dtype=np.float64),
                "base_margin": np.asarray(arc[f"{prefix}base_margin"], dtype=np.float64),
                "promo_margin": np.asarray(arc[f"{prefix}promo_margin"], dtype=np.float64),
                "wholesale_cost": np.asarray(arc[f"{prefix}wholesale_cost"], dtype=np.float64),
                "eta_ols": np.asarray(arc[f"{prefix}eta_ols"], dtype=np.float64),
                "eta_omp": np.asarray(arc[f"{prefix}eta_omp"], dtype=np.float64),
                "r_ols": np.asarray(arc[f"{prefix}r_ols"], dtype=np.float64),
                "Q_ols": np.asarray(arc[f"{prefix}Q_ols"], dtype=np.float64),
                "r_omp": np.asarray(arc[f"{prefix}r_omp"], dtype=np.float64),
                "Q_omp": np.asarray(arc[f"{prefix}Q_omp"], dtype=np.float64),
            }

        beer_scaling: dict[int, dict[str, np.ndarray]] = {}
        for m_val in BEER_SCALING_SIZES:
            if f"M{m_val}_upcs" in arc.files:
                upcs = np.asarray(arc[f"M{m_val}_upcs"], dtype=np.int64)
                if upcs.dtype != np.int64 or bool(np.any(upcs <= 0)):
                    raise ValueError(f"Invalid int64 UPCs in Beer M={m_val} slice")
                beer_scaling[m_val] = {
                    "upcs": upcs,
                    "p_reg": np.asarray(arc[f"M{m_val}_p_reg"], dtype=np.float64),
                    "base_demand": np.asarray(arc[f"M{m_val}_base_demand"], dtype=np.float64),
                    "raw_margin_pct": np.asarray(arc[f"M{m_val}_raw_margin_pct"], dtype=np.float64),
                    "beta_ridge": np.asarray(arc[f"M{m_val}_beta_ridge"], dtype=np.float64),
                }

    return {"categories": categories, "beer_scaling": beer_scaling}


def load_dominicks_category(
    category: str,
    path: str | Path | None = None,
) -> dict[str, Any]:
    """Load one derived Dominick's category dictionary from `data/dominicks_matrices.npz`."""
    data = load_dominicks_matrices(path)["categories"]
    if category not in data:
        raise KeyError(f"Unknown category {category!r}; expected one of {DOMINICKS_CATEGORIES}")
    return data[category]


def build_dominicks_pricing_instance(
    category: str,
    M_sub: int,
    discounts: Sequence[float],
    estimator: str = "sparse_omp",
    path: str | Path | None = None,
) -> PricingInstance:
    """Construct a calibrated M_sub-SKU, K-tier PricingInstance [Eq. (1)] from
    derived Dominick's unit economics and estimated cross-elasticities eta_{ij}.

    SKUs are ordered deterministically by base revenue q_i^0 p_i^0; pairwise
    interactions follow the bilinear discount kernel P_{kl} = d_tilde_k d_tilde_l
    with d_tilde_k = d_k / max(d_{K-1}, 0.20).
    """
    cat = load_dominicks_category(category, path=path)
    M = min(int(M_sub), int(cat["M"]))
    disc = np.asarray(discounts, dtype=np.float64)
    K = int(disc.size)
    if K < 2:
        raise ValueError(f"Price ladder must contain at least 2 tiers, got K={K}")

    eta = cat["eta_omp"] if estimator == "sparse_omp" else cat["eta_ols"]
    rev = cat["base_units"] * cat["base_price"]
    top_idx = sorted(int(i) for i in np.argsort(-rev)[:M])

    q0 = cat["base_units"][top_idx]
    p0 = cat["base_price"][top_idx]
    c0 = cat["wholesale_cost"][top_idx]
    eta_sub = eta[np.ix_(top_idx, top_idx)]

    d_scale = disc / max(float(disc[-1]), 0.20)
    pi = np.zeros((M, K), dtype=np.float64)
    for i in range(M):
        own_e = max(0.35, min(2.2, abs(float(eta_sub[i, i]))))
        for k in range(K):
            p_ik = p0[i] * (1.0 - disc[k])
            margin_ik = p_ik - c0[i]
            demand_ik = q0[i] * math.exp(own_e * d_scale[k])
            pi[i, k] = margin_ik * demand_ik

    W: dict[tuple[int, int], np.ndarray] = {}
    Q_mat = np.zeros((M, M), dtype=np.float64)
    dd = np.outer(d_scale, d_scale)
    for i in range(M):
        for j in range(i + 1, M):
            g_ij = (
                0.5 * float(eta_sub[i, j]) * max(0.1, float(p0[i] - c0[i])) * float(q0[i])
                + 0.5 * float(eta_sub[j, i]) * max(0.1, float(p0[j] - c0[j])) * float(q0[j])
            )
            if abs(g_ij) > 1e-6:
                W[(i, j)] = g_ij * dd
                Q_mat[i, j] = g_ij
                Q_mat[j, i] = g_ij

    return PricingInstance(
        M=M,
        K=K,
        discounts=disc.copy(),
        pi=pi,
        W=W,
        Q_mat=Q_mat,
        is_bilinear=True,
        meta={"category": category, "estimator": estimator, "sku_ids": cat["sku_ids"][top_idx].tolist()},
    )
