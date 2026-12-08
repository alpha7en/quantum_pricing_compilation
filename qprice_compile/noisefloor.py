"""Analog noise-floor ceilings, offset-gauge calibration, post-hoc QUBO range
compression, and exact Metropolis spectral-gap spectroscopy
(Sec. IV and Supplemental Material Secs. S1.2, S3.3).

Conventions:
  - Binary-to-spin map [Eq. (2)]: x_a = (1 + s_a) / 2, s_a in {-1, +1}.
  - Global analog hardware scale M_max = max(max_a |h_a|, max_{a < b} |J_{ab}|)
    [Eq. (3)], uniformly quantized to L levels under independent Gaussian control
    errors delta h_a ~ N(0, (sigma_h M_max)^2) and delta J_{ab} ~ N(0, (sigma_J M_max)^2).
  - Zero-indexed domain-wall bits (u_{i,0}, ..., u_{i,K-2}) with monotonicity
    penalty C_i sum_{r=0}^{K-3} (1 - u_{i,r}) u_{i,r+1} [SM Eq. (S6)].
  - Symmetrized Metropolis transition operator S_{beta_obj} = D^{1/2} P_{beta_obj} D^{-1/2}
    with spectral gap gamma_Metro = 1 - lambda_2(S_{beta_obj}) [Sec. IV.B, SM Eq. (S12)].
"""
from __future__ import annotations

import heapq
import itertools
import math
from dataclasses import dataclass, field
from typing import Any, Sequence

import numpy as np
from scipy import optimize, sparse
from scipy.sparse.linalg import eigsh
from scipy.stats import norm

from .encodings import (
    PricingInstance,
    compute_dynamic_range,
    encoding_penalty_sensitivity,
    eval_qubo,
    qubo_to_ising,
    symmetrize_upper_qubo,
)


def deterministic_seed(*parts: int) -> int:
    """SplitMix64 mixing of integer identifiers into a 31-bit integer seed."""
    z = 0x9E3779B97F4A7C15
    mask = 0xFFFFFFFFFFFFFFFF
    for part in parts:
        x = (int(part) & mask) ^ z
        x = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & mask
        x = ((x ^ (x >> 27)) * 0x94D049BB133111EB) & mask
        z = (x ^ (x >> 31)) & mask
    return int(z & 0x7FFFFFFF)


# ---------------------------------------------------------------------------
# Analog noise-floor saturation ceilings and phase-cliff predictor
# (Sec. IV.A, Eqs. (7)-(8), SM Sec. S1.2, Eqs. (S4)-(S11))
# ---------------------------------------------------------------------------


def penalty_saturation_ceiling(
    encoding: str,
    K: int,
    h_max_over_j_max: float = 1.0,
) -> float:
    """Exact normalized penalty saturation ceiling alpha_max^enc(K) [Eq. (8), SM Eqs. (S4)-(S6)].

    For symmetric hardware bounds (r_h = h_max / J_max = 1):
      - One-hot (K >= 3): alpha_max^OH(K) = 2 / (K - 2) [SM Eq. (S5)].
      - Domain-wall (K >= 3): alpha_max^DW(K) = 4.0 [SM Eq. (S6)].
      - Surjective (C_p = 0): alpha_max^surj = +inf.
    For asymmetric bounds (r_h = h_max / J_max != 1, e.g. r_h = 4 on Advantage):
      - One-hot in J-units: alpha_max^OH(K) = min(2, 2 r_h / (K - 2)).
      - Domain-wall in J-units: alpha_max^DW(K) = 4.0 for r_h >= 1.
    """
    if K < 3 and encoding in ("OH", "DW"):
        raise ValueError(f"K must be >= 3 for {encoding!r}, got {K}")
    if encoding == "SURJ":
        return float("inf")
    if encoding == "OH":
        if abs(h_max_over_j_max - 1.0) <= 1e-12:
            _, alpha_max, _ = encoding_penalty_sensitivity("OH", K)
            return float(alpha_max)
        return float(min(2.0, 2.0 * float(h_max_over_j_max) / float(K - 2)))
    if encoding == "DW":
        if h_max_over_j_max >= 1.0:
            return 4.0
        return float(4.0 * h_max_over_j_max)
    raise ValueError(f"Unknown encoding: {encoding!r}")


def verify_penalty_saturation_ceilings(
    K_values: Sequence[int] = (3, 4, 5, 6, 8, 12, 16),
) -> dict[str, Any]:
    """Numerical verification of the Ising penalty ceilings [Eq. (8), SM Eqs. (S4)-(S6)]."""
    rows: list[dict[str, float | int]] = []
    max_err_oh = 0.0
    max_err_dw = 0.0
    for K in K_values:
        # Unit-weight one-hot clique (sum_k z_k - 1)^2 [SM Eq. (S4)].
        Q_oh = np.zeros((K, K), dtype=np.float64)
        np.fill_diagonal(Q_oh, -1.0)
        for a in range(K):
            for b in range(a + 1, K):
                Q_oh[a, b] = 2.0
        h_oh, J_oh, _ = qubo_to_ising(Q_oh, 1.0)
        kappa_oh_num = max(float(np.max(np.abs(h_oh))), float(np.max(np.abs(J_oh))))
        kappa_oh_th, alpha_oh_th, _ = encoding_penalty_sensitivity("OH", K)
        max_err_oh = max(max_err_oh, abs(kappa_oh_num - kappa_oh_th))

        # Unit-weight domain-wall chain sum_{r=0}^{K-3} (u_{r+1} - u_r u_{r+1}) [SM Eq. (S6)].
        d_w = K - 1
        Q_dw = np.zeros((d_w, d_w), dtype=np.float64)
        for r in range(d_w - 1):
            Q_dw[r + 1, r + 1] += 1.0
            Q_dw[r, r + 1] -= 1.0
        h_dw, J_dw, _ = qubo_to_ising(Q_dw, 0.0)
        kappa_dw_num = max(float(np.max(np.abs(h_dw))), float(np.max(np.abs(J_dw))))
        kappa_dw_th, alpha_dw_th, _ = encoding_penalty_sensitivity("DW", K)
        max_err_dw = max(max_err_dw, abs(kappa_dw_num - kappa_dw_th))

        rows.append(
            {
                "K": int(K),
                "kappa_oh_exact": float(kappa_oh_th),
                "kappa_oh_num": float(kappa_oh_num),
                "alpha_max_oh": float(alpha_oh_th),
                "kappa_dw_exact": float(kappa_dw_th),
                "kappa_dw_num": float(kappa_dw_num),
                "alpha_max_dw": float(alpha_dw_th),
                "ceiling_ratio_dw_over_oh": float(alpha_dw_th / alpha_oh_th),
            }
        )
    return {
        "rows": rows,
        "max_err_oh": float(max_err_oh),
        "max_err_dw": float(max_err_dw),
        "verified": bool(max_err_oh < 1e-12 and max_err_dw < 1e-12),
    }


def sku_violation_probability(encoding: str, K: int, z: float) -> float:
    """Single-SKU feasibility-violation probability p_sku(z) [SM Eqs. (S10)-(S11)].

    With single-channel breach probability p = Phi(-z):
      - One-hot [SM Eq. (S10)]:
          p_sku^OH(z) = 1 - (1 - p)^K - K p (1 - p)^{K - 1} + p^K.
      - Domain-wall [SM Eq. (S11)]:
          p_sku^DW(z) = 1 - (1 - p)^{K - 2}.
    """
    p = float(norm.sf(float(z)))
    if encoding == "OH":
        p_two_or_more = 1.0 - ((1.0 - p) ** K) - K * p * ((1.0 - p) ** (K - 1))
        return float(min(1.0, p_two_or_more + (p ** K)))
    if encoding == "DW":
        m_links = max(1, K - 2)
        return float(1.0 - ((1.0 - p) ** m_links))
    if encoding == "SURJ":
        return 0.0
    raise ValueError(f"Unknown encoding: {encoding!r}")


def composite_noise_severity(L: int, sigma_h: float, sigma_J: float) -> float:
    """Composite analog noise severity eta_noise = [sigma_h^2 + sigma_J^2 + (2/L)^2]^{1/2} (Sec. IV.A)."""
    return float(math.sqrt(sigma_h * sigma_h + sigma_J * sigma_J + (2.0 / float(L)) ** 2))


def analytical_noise_floor_threshold(
    encoding: str,
    M: int,
    K: int,
    d_act_mean: float,
    d_act_max: float,
    L: int,
    sigma_h: float,
    sigma_J: float,
    delta: float = 0.05,
    c_min_vec: np.ndarray | None = None,
    M_max_base: float = 1.0,
) -> dict[str, Any]:
    """Zero-free-parameter analog noise-floor thresholds [Eq. (7), SM Eqs. (S7)-(S11)].

    Computes:
      1. Conservative union-bound feasibility certificate alpha_NF^cert [SM Eqs. (S7)-(S8)].
      2. Gaussian-competition phase cliffs alpha_cliff^{0.50}, alpha_cliff^{0.90},
         alpha_cliff^{0.95} and clamped operating guard alpha_NF^* [Eq. (7), SM Eqs. (S9)-(S11)].
    """
    kappa_enc, alpha_ceiling, d_pen = encoding_penalty_sensitivity(encoding, K)
    n_ch = int(M * K) if encoding == "OH" else int(M * max(1, K - 2))

    # Active-bond Gaussian flip-noise widths sigma_eff / M_max [SM Eq. (S7)].
    sigma_eff_max_norm = 2.0 * math.sqrt(sigma_h * sigma_h + float(d_act_max) * sigma_J * sigma_J)
    sigma_eff_mean_norm = 2.0 * math.sqrt(sigma_h * sigma_h + float(d_act_mean) * sigma_J * sigma_J)
    z_cert = float(norm.ppf(1.0 - float(delta) / float(max(n_ch, 1))))
    delta_quant_pen_norm = float(1 + d_pen) / float(max(L, 1))
    alpha_nf_cert = delta_quant_pen_norm + z_cert * sigma_eff_max_norm

    # Hard coupler-erasure floor alpha_q^erase = (2 kappa_J^enc L)^{-1} and total width sigma_tot [SM Eq. (S9)].
    kappa_J = 0.5 if encoding == "OH" else 0.25
    alpha_q_erase = 1.0 / (2.0 * kappa_J * float(L))
    sigma_tot = math.sqrt(
        sigma_eff_mean_norm * sigma_eff_mean_norm + (1.0 + float(d_pen)) / (3.0 * float(L) * float(L))
    )

    def _solve_quantile(target_feas: float) -> float:
        p_sku_target = 1.0 - (target_feas ** (1.0 / float(max(M, 1))))
        lo, hi = 0.0, 8.0
        for _ in range(50):
            mid = 0.5 * (lo + hi)
            if sku_violation_probability(encoding, K, mid) > p_sku_target:
                lo = mid
            else:
                hi = mid
        return 0.5 * (lo + hi)

    z_50 = _solve_quantile(0.50)
    z_90 = _solve_quantile(0.90)
    z_95 = _solve_quantile(0.95)

    alpha_cliff_50 = max(alpha_q_erase, 0.5 * alpha_q_erase + z_50 * sigma_tot)
    alpha_cliff_90 = max(alpha_q_erase, 0.5 * alpha_q_erase + z_90 * sigma_tot)
    alpha_cliff_95 = max(alpha_q_erase, 0.5 * alpha_q_erase + z_95 * sigma_tot)
    alpha_nf_star = min(0.90 * alpha_ceiling, alpha_cliff_95)

    out: dict[str, Any] = {
        "encoding": encoding,
        "M": int(M),
        "K": int(K),
        "L": int(L),
        "sigma_h": float(sigma_h),
        "sigma_J": float(sigma_J),
        "delta": float(delta),
        "N_ch": int(n_ch),
        "d_pen": int(d_pen),
        "d_act_mean": float(d_act_mean),
        "d_act_max": float(d_act_max),
        "kappa_enc": float(kappa_enc),
        "alpha_ceiling": float(alpha_ceiling),
        "delta_quant_pen_norm": float(delta_quant_pen_norm),
        "alpha_q_erase": float(alpha_q_erase),
        "sigma_eff_mean_norm": float(sigma_eff_mean_norm),
        "sigma_eff_max_norm": float(sigma_eff_max_norm),
        "sigma_tot": float(sigma_tot),
        "z_cert": float(z_cert),
        "z_cliff_50": float(z_50),
        "z_cliff_90": float(z_90),
        "z_cliff_95": float(z_95),
        "alpha_nf_cert": float(alpha_nf_cert),
        "alpha_cliff_50": float(alpha_cliff_50),
        "alpha_cliff_90": float(alpha_cliff_90),
        "alpha_cliff_95": float(alpha_cliff_95),
        "alpha_nf_star": float(alpha_nf_star),
        "cert_beyond_ceiling": bool(alpha_nf_cert > alpha_ceiling),
        "cliff95_beyond_ceiling": bool(alpha_cliff_95 > alpha_ceiling),
    }
    if c_min_vec is not None:
        c_arr = np.asarray(c_min_vec, dtype=np.float64)
        out["C_i_cert_mean"] = float(np.mean(c_arr + alpha_nf_cert * float(M_max_base)))
        out["C_i_star_mean"] = float(np.mean(np.maximum(1.05 * c_arr, alpha_nf_star * float(M_max_base))))
    return out


def predict_degradation_probability(
    encoding: str,
    M: int,
    K: int,
    alpha: float,
    d_act_mean: float,
    L: int,
    sigma_h: float,
    sigma_J: float,
) -> dict[str, float]:
    """Analytical system feasibility P_feas(alpha) and degradation probability 1 - P_feas(alpha)
    under L-level quantization and Gaussian control noise [Eq. (7), SM Eqs. (S9)-(S11)].
    """
    if encoding == "SURJ":
        return {"p_feas": 1.0, "p_degrade": 0.0, "z_margin": float("inf")}
    _, alpha_ceiling, d_pen = encoding_penalty_sensitivity(encoding, K)
    kappa_J = 0.5 if encoding == "OH" else 0.25
    alpha_q_erase = 1.0 / (2.0 * kappa_J * float(L))
    sigma_tot = math.sqrt(
        4.0 * (sigma_h * sigma_h + float(d_act_mean) * sigma_J * sigma_J)
        + (1.0 + float(d_pen)) / (3.0 * float(L) * float(L))
    )
    alpha_eff = min(float(alpha), float(alpha_ceiling))
    if alpha_eff < alpha_q_erase:
        return {"p_feas": 0.0, "p_degrade": 1.0, "z_margin": -float("inf")}
    z_margin = (alpha_eff - 0.5 * alpha_q_erase) / max(sigma_tot, 1e-15)
    p_sku = sku_violation_probability(encoding, K, z_margin)
    p_feas = float((1.0 - p_sku) ** int(M))
    return {
        "p_feas": p_feas,
        "p_degrade": float(1.0 - p_feas),
        "z_margin": float(z_margin),
    }


def _bilinear_edge_gauge_center(
    ell_in: np.ndarray,
    W_dict: dict[tuple[int, int], np.ndarray],
    n_iters: int = 3,
) -> tuple[np.ndarray, dict[tuple[int, int], np.ndarray]]:
    """Feasible-invariant alternating row/column midrange centering of U_{ij} = -W_{ij}
    on one-hot blocks (sum_a z_{i,a} = 1).
    """
    ell = ell_in.astype(np.float64, copy=True)
    U_blocks: dict[tuple[int, int], np.ndarray] = {}
    for (i, j), W_ij in W_dict.items():
        U = -np.asarray(W_ij, dtype=np.float64).copy()
        for _ in range(n_iters):
            alpha = 0.5 * (np.max(U, axis=1) + np.min(U, axis=1))
            U = U - alpha[:, None]
            ell[i, :] += alpha
            beta = 0.5 * (np.max(U, axis=0) + np.min(U, axis=0))
            U = U - beta[None, :]
            ell[j, :] += beta
        U_blocks[(i, j)] = U
    return ell, U_blocks


def build_guarded_encoding(
    inst: PricingInstance,
    encoding: str,
    alpha_floor: float,
    safety: float = 1.05,
    levels: int = 20,
) -> dict[str, Any]:
    """Compile per-SKU one-hot or domain-wall QUBO with noise-floor guard
    C_i^NF = max(safety * C_{min,i}, alpha_floor * M_max^base) (Sec. IV.A).
    """
    M, K = inst.M, inst.K
    ell = -inst.pi.astype(np.float64, copy=True)

    if encoding == "OH":
        n = M * K
        ell, U_blocks = _bilinear_edge_gauge_center(ell, inst.W, n_iters=3)
        offset_obj = 0.0
        c_min_vec = np.zeros(M, dtype=np.float64)
        c_bare = np.zeros(M, dtype=np.float64)
        for i in range(M):
            c_shift = float(np.min(ell[i, :]))
            ell[i, :] -= c_shift
            offset_obj += c_shift
            pair_sum = 0.0
            for j in inst.neighbors(i):
                U_ij = U_blocks[(i, j)] if i < j else U_blocks[(j, i)].T
                pair_sum += float(np.max(np.abs(U_ij)))
            c_i = 1.5 * pair_sum
            c_min_vec[i] = c_i
            c_bare[i] = safety * c_i + (0.05 * max(float(np.max(ell[i, :])), 1e-3) if c_i <= 1e-12 else 1e-6)

        Q_obj = np.zeros((n, n), dtype=np.float64)
        for i in range(M):
            for k in range(K):
                Q_obj[i * K + k, i * K + k] += ell[i, k]
        for (i, j), U_ij in U_blocks.items():
            Q_obj[i * K : (i + 1) * K, j * K : (j + 1) * K] += U_ij

        def _add_pen(Q_in: np.ndarray, off_in: float, C_vec: np.ndarray) -> tuple[np.ndarray, float]:
            Q_out = Q_in.copy()
            off_out = float(off_in)
            for i in range(M):
                Ci = float(C_vec[i])
                if Ci > 0.0:
                    off_out += Ci
                    for k in range(K):
                        Q_out[i * K + k, i * K + k] -= Ci
                    for a in range(K):
                        for b in range(a + 1, K):
                            Q_out[i * K + a, i * K + b] += 2.0 * Ci
            return symmetrize_upper_qubo(Q_out), off_out

    elif encoding == "DW":
        d_w = K - 1
        n = M * d_w
        e0 = np.zeros(K, dtype=np.float64)
        e0[0] = 1.0
        A_mat = np.zeros((K, d_w), dtype=np.float64)
        for r in range(d_w):
            A_mat[r, r] = -1.0
            A_mat[r + 1, r] = 1.0

        v_max = (K - 1) // 2
        c_min_vec = np.zeros(M, dtype=np.float64)
        for i in range(M):
            nbrs = inst.neighbors(i)
            if K in (3, 4):
                d1_l = float(np.max(np.abs(np.diff(ell[i, :]))))
                pair_adj = 0.0
                for j in nbrs:
                    U_ij = inst.pair_energy_block(i, j)
                    d1_u = float(np.max(np.abs(U_ij[1:, :] - U_ij[:-1, :])))
                    d2_u = float(
                        np.max(np.abs(U_ij[1:, 1:] - U_ij[1:, :-1] - U_ij[:-1, 1:] + U_ij[:-1, :-1]))
                    )
                    pair_adj += d1_u + 0.5 * d2_u
                c_min_vec[i] = d1_l + pair_adj
            else:
                span_l = float(np.max(ell[i, :]) - np.min(ell[i, :]))
                pair_gen = 0.0
                for j in nbrs:
                    U_ij = inst.pair_energy_block(i, j)
                    span_i = float(np.max(np.ptp(U_ij, axis=0)))
                    box_max = 0.0
                    for b1 in range(K):
                        for b2 in range(b1 + 1, K):
                            box_max = max(box_max, float(np.ptp(U_ij[:, b1] - U_ij[:, b2])))
                    pair_gen += span_i + 0.5 * v_max * box_max
                c_min_vec[i] = span_l + pair_gen
        c_bare = np.array(
            [safety * c + (1e-6 if c <= 1e-12 else 0.0) for c in c_min_vec], dtype=np.float64
        )

        Q_obj = np.zeros((n, n), dtype=np.float64)
        offset_obj = float(np.sum(ell[:, 0]))
        for i in range(M):
            lin_i = A_mat.T @ ell[i, :]
            for j in inst.neighbors(i):
                lin_i = lin_i + A_mat.T @ (inst.pair_energy_block(i, j) @ e0)
            for r in range(d_w):
                Q_obj[i * d_w + r, i * d_w + r] += lin_i[r]
        for (i, j), W_ij in inst.W.items():
            U_ij = -W_ij
            offset_obj += float(U_ij[0, 0])
            Q_obj[i * d_w : (i + 1) * d_w, j * d_w : (j + 1) * d_w] += A_mat.T @ U_ij @ A_mat

        def _add_pen(Q_in: np.ndarray, off_in: float, C_vec: np.ndarray) -> tuple[np.ndarray, float]:
            Q_out = Q_in.copy()
            if d_w >= 2:
                for i in range(M):
                    Ci = float(C_vec[i])
                    if Ci > 0.0:
                        for r in range(d_w - 1):
                            p = i * d_w + r
                            q = p + 1
                            Q_out[q, q] += Ci
                            Q_out[p, q] -= Ci
            return symmetrize_upper_qubo(Q_out), float(off_in)
    else:
        raise ValueError(f"Unsupported encoding: {encoding!r}")

    Q_bare, off_bare = _add_pen(Q_obj, offset_obj, c_bare)
    h_b, J_b, _ = qubo_to_ising(Q_bare, off_bare)
    M_max_base = max(float(np.max(np.abs(h_b))), float(np.max(np.abs(J_b))), 1e-12)

    C_vec = np.maximum(c_bare, float(alpha_floor) * M_max_base)
    Q, offset = _add_pen(Q_obj, offset_obj, C_vec)
    _, J_obj, _ = qubo_to_ising(symmetrize_upper_qubo(Q_obj), offset_obj)
    h, J, ising_offset = qubo_to_ising(Q, offset)
    d_act_vec = np.sum(np.abs(J + J.T) > 1e-12, axis=1).astype(np.float64)
    dr = compute_dynamic_range(h, J, J_obj=J_obj, levels=levels)

    return {
        "encoding": encoding,
        "Q": Q,
        "offset": offset,
        "h": h,
        "J": J,
        "ising_offset": ising_offset,
        "M_max_base": M_max_base,
        "M_max": float(dr["M_max"]),
        "C_vec": C_vec,
        "c_min_vec": c_min_vec,
        "d_act_mean": float(np.mean(d_act_vec)),
        "d_act_max": float(np.max(d_act_vec)),
        "dr_metrics": dr,
    }


# ---------------------------------------------------------------------------
# Offset-gauge calibration and post-hoc Mucke QUBO range compression
# (Sec. IV.A, SM Sec. S3.3)
# ---------------------------------------------------------------------------


def offset_gauge_cardinality_bound(
    r: np.ndarray,
    Q_sym: np.ndarray,
    A: int,
) -> dict[str, float]:
    """Order-statistic offset-gauge penalty threshold for sum_i x_i = A (SM Sec. S3.3).

    Adding mu * (sum_i x_i - A) vanishes on feasible states sum_i x_i = A.
    Bisection finds the optimal gauge shift mu^* minimizing max(V_+(mu), V_-(mu))
    across all violation depths d >= 1, alongside single-flip gauge and unshifted bounds.
    """
    r_arr = np.asarray(r, dtype=np.float64).ravel()
    Q = 0.5 * (np.asarray(Q_sym, dtype=np.float64) + np.asarray(Q_sym, dtype=np.float64).T)
    np.fill_diagonal(Q, 0.0)
    n = len(r_arr)

    S_pos = np.zeros((n, n + 1), dtype=np.float64)
    S_neg = np.zeros((n, n + 1), dtype=np.float64)
    for i in range(n):
        S_pos[i, 1:] = np.cumsum(np.sort(np.maximum(Q[i, :], 0.0))[::-1])
        S_neg[i, 1:] = np.cumsum(np.sort(np.maximum(-Q[i, :], 0.0))[::-1])

    m_plus_raw = float(np.max(r_arr + S_pos[:, n]))
    m_minus_raw = float(np.max(-r_arr + S_neg[:, n]))
    c_raw_1flip = max(0.0, m_plus_raw, m_minus_raw)
    mu_1flip = 0.5 * (m_plus_raw - m_minus_raw)
    c_gauge_1flip = max(0.0, 0.5 * (m_plus_raw + m_minus_raw))

    def _v_plus(mu: float) -> float:
        if A >= n:
            return -1e18
        best = -1e18
        for d in range(1, n - A + 1):
            k_cap = min(A + d - 1, n - 1)
            vals = (r_arr - mu + S_pos[:, k_cap]) / float(2 * d - 1)
            best = max(best, float(np.sort(vals)[::-1][A + d - 1]))
        return best

    def _v_minus(mu: float) -> float:
        if A <= 0:
            return -1e18
        best = -1e18
        for d in range(1, A + 1):
            k_cap = min(A - d, n - 1)
            vals = (-r_arr + mu + S_neg[:, k_cap]) / float(2 * d - 1)
            best = max(best, float(np.sort(vals)[::-1][n - A + d - 1]))
        return best

    if A == 0:
        mu_star = float(np.max(r_arr + S_pos[:, n]) + 1.0)
        c_offset_gauge = 0.0
    elif A == n:
        mu_star = -float(np.max(-r_arr + S_neg[:, n]) + 1.0)
        c_offset_gauge = 0.0
    else:
        spread = float(np.max(np.abs(r_arr)) + np.max(S_pos[:, n]) + np.max(S_neg[:, n]) + 10.0)
        lo, hi = -spread, spread
        for _ in range(60):
            mid = 0.5 * (lo + hi)
            if _v_plus(mid) > _v_minus(mid):
                lo = mid
            else:
                hi = mid
        mu_star = 0.5 * (lo + hi)
        c_offset_gauge = max(0.0, _v_plus(mu_star), _v_minus(mu_star))

    return {
        "c_raw_1flip": float(c_raw_1flip),
        "c_gauge_1flip": float(c_gauge_1flip),
        "mu_1flip": float(mu_1flip),
        "c_offset_gauge": float(c_offset_gauge),
        "mu_offset_star": float(mu_star),
    }


def encode_cardinality_offset_gauge(
    r: np.ndarray,
    Q_sym: np.ndarray,
    A: int,
    mode: str = "offset_gauge",
    safety: float = 1.05,
    levels: int = 20,
) -> dict[str, Any]:
    """Cardinality QUBO for max(r^T x + sum_{i<j} Q_{ij} x_i x_j) s.t. sum_i x_i = A
    under unshifted ('raw_1flip'), single-flip gauge ('gauge_1flip'), or floor-free
    order-statistic offset-gauge ('offset_gauge') calibration (SM Sec. S3.3).
    """
    r_arr = np.asarray(r, dtype=np.float64).ravel()
    Q_s = 0.5 * (np.asarray(Q_sym, dtype=np.float64) + np.asarray(Q_sym, dtype=np.float64).T)
    np.fill_diagonal(Q_s, 0.0)
    n = len(r_arr)
    bnds = offset_gauge_cardinality_bound(r_arr, Q_s, A)

    if mode == "raw_1flip":
        mu = 0.0
        c_min = bnds["c_raw_1flip"]
    elif mode == "gauge_1flip":
        mu = bnds["mu_1flip"]
        c_min = bnds["c_gauge_1flip"]
    elif mode == "offset_gauge":
        mu = bnds["mu_offset_star"]
        c_min = bnds["c_offset_gauge"]
    else:
        raise ValueError(f"Unknown cardinality gauge mode: {mode!r}")

    C_p = safety * c_min + (1e-4 if c_min <= 1e-12 else 0.0)

    Q_obj = np.triu(-Q_s, k=1).copy()
    np.fill_diagonal(Q_obj, -r_arr + mu)
    offset_obj = float(-mu * A)
    _, J_obj, _ = qubo_to_ising(Q_obj, offset_obj)

    Q = Q_obj.copy()
    offset = offset_obj + C_p * float(A * A)
    for i in range(n):
        Q[i, i] += C_p * (1.0 - 2.0 * A)
        for j in range(i + 1, n):
            Q[i, j] += 2.0 * C_p

    Q = symmetrize_upper_qubo(Q)
    h, J, ising_offset = qubo_to_ising(Q, offset)
    dr = compute_dynamic_range(h, J, J_obj=J_obj, levels=levels)
    return {
        "mode": mode,
        "Q": Q,
        "offset": float(offset),
        "Q_obj": Q_obj,
        "offset_obj": float(offset_obj),
        "h": h,
        "J": J,
        "ising_offset": ising_offset,
        "penalty": float(C_p),
        "mu": float(mu),
        "c_min": float(c_min),
        "dr_metrics": dr,
    }


def _restrict_qubo(
    Q_ut: np.ndarray,
    offset: float,
    fixed: dict[int, int],
) -> tuple[np.ndarray, float, np.ndarray]:
    """Exact QUBO restriction under variable fixings x_i = v_i."""
    n = Q_ut.shape[0]
    free_idx = np.array([i for i in range(n) if i not in fixed], dtype=np.int64)
    if len(free_idx) == 0:
        x_full = np.zeros(n, dtype=np.float64)
        for k, v in fixed.items():
            x_full[k] = float(v)
        return np.zeros((0, 0), dtype=np.float64), eval_qubo(Q_ut, offset, x_full), free_idx

    diag = np.diag(Q_ut)
    W_u = np.triu(Q_ut, k=1)
    W_sym = W_u + W_u.T

    fix_idx = np.array(sorted(fixed.keys()), dtype=np.int64)
    x_fix = np.array([float(fixed[int(i)]) for i in fix_idx], dtype=np.float64)

    const_fix = offset + float(np.dot(diag[fix_idx], x_fix))
    if len(fix_idx) >= 2:
        W_ff = np.triu(Q_ut[np.ix_(fix_idx, fix_idx)], k=1)
        const_fix += float(x_fix @ W_ff @ x_fix)

    Q_sub = Q_ut[np.ix_(free_idx, free_idx)].copy()
    Q_sub[np.arange(len(free_idx)), np.arange(len(free_idx))] += W_sym[np.ix_(free_idx, fix_idx)] @ x_fix
    return Q_sub, float(const_fix), free_idx


def _mccormick_lp_lower_bound(
    Q_sub: np.ndarray,
    c_sub: float,
    valid_cuts: Sequence[tuple[np.ndarray, float]] | None = None,
) -> tuple[float, np.ndarray]:
    """McCormick bilinear LP lower bound on min_{x in {0,1}^n} (c_sub + x^T Q_sub x)
    with optional quadratic-nonnegativity cuts (alpha^T x - beta_0)^2 >= 0.
    """
    n = Q_sub.shape[0]
    if n == 0:
        return float(c_sub), np.zeros(0, dtype=np.float64)
    diag = np.diag(Q_sub)
    W_u = np.triu(Q_sub, k=1)

    edge_set: set[tuple[int, int]] = set()
    ei, ej = np.where(np.abs(W_u) > 1e-12)
    for i, j in zip(ei, ej):
        edge_set.add((int(i), int(j)))
    if valid_cuts:
        for alpha_v, _ in valid_cuts:
            nz = np.nonzero(np.abs(alpha_v) > 1e-12)[0]
            for pos, u in enumerate(nz):
                for v in nz[pos + 1 :]:
                    edge_set.add((int(u), int(v)))

    edges = sorted(edge_set)
    edge_to_idx = {e: idx for idx, e in enumerate(edges)}
    n_v = n + len(edges)

    c_obj = np.zeros(n_v, dtype=np.float64)
    c_obj[:n] = diag
    for idx, (i, j) in enumerate(edges):
        c_obj[n + idx] = float(W_u[i, j])

    rows: list[int] = []
    cols: list[int] = []
    data: list[float] = []
    b_ub: list[float] = []
    r_i = 0

    for idx, (i, j) in enumerate(edges):
        w_col = n + idx
        rows.extend([r_i, r_i])
        cols.extend([w_col, i])
        data.extend([1.0, -1.0])
        b_ub.append(0.0)
        r_i += 1
        rows.extend([r_i, r_i])
        cols.extend([w_col, j])
        data.extend([1.0, -1.0])
        b_ub.append(0.0)
        r_i += 1
        rows.extend([r_i, r_i, r_i])
        cols.extend([i, j, w_col])
        data.extend([1.0, 1.0, -1.0])
        b_ub.append(1.0)
        r_i += 1

    if valid_cuts:
        for alpha_v, beta0 in valid_cuts:
            nz = np.nonzero(np.abs(alpha_v) > 1e-12)[0]
            if len(nz) == 0:
                continue
            for pos, u in enumerate(nz):
                au = float(alpha_v[u])
                rows.append(r_i)
                cols.append(int(u))
                data.append(-(au * au - 2.0 * beta0 * au))
                for v in nz[pos + 1 :]:
                    av = float(alpha_v[v])
                    rows.append(r_i)
                    cols.append(n + edge_to_idx[(int(u), int(v))])
                    data.append(-(2.0 * au * av))
            b_ub.append(float(beta0 * beta0))
            r_i += 1

    A_ub = sparse.csc_matrix((data, (rows, cols)), shape=(r_i, n_v)) if r_i > 0 else None
    b_arr = np.asarray(b_ub, dtype=np.float64) if r_i > 0 else None
    res = optimize.linprog(
        c_obj,
        A_ub=A_ub,
        b_ub=b_arr,
        bounds=[(0.0, 1.0)] * n_v,
        method="highs",
    )
    if not res.success or res.fun is None:
        return -float("inf"), np.full(n, 0.5, dtype=np.float64)
    return float(c_sub + float(res.fun) - 1e-8), np.asarray(res.x[:n], dtype=np.float64)


def _local_descent_pool(
    Q_ut: np.ndarray,
    offset: float,
    n_restarts: int = 12,
    seed: int = 0,
    init_states: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Single-flip coordinate descent from deterministic restarts returning unique local minima."""
    U = symmetrize_upper_qubo(Q_ut)
    n = U.shape[0]
    diag = np.diag(U)
    W_sym = np.triu(U, k=1)
    W_sym = W_sym + W_sym.T
    rng = np.random.default_rng(int(seed))

    starts: list[np.ndarray] = []
    if init_states is not None:
        for row in init_states:
            starts.append(np.asarray(row, dtype=np.int64).copy())
    while len(starts) < n_restarts:
        starts.append(rng.integers(0, 2, size=n, dtype=np.int64))

    seen: dict[bytes, tuple[float, np.ndarray]] = {}
    for x0 in starts:
        x = x0.copy()
        xf = x.astype(np.float64)
        g = diag + W_sym @ xf
        for _ in range(4 * n):
            delta = (1.0 - 2.0 * xf) * g
            best_i = int(np.argmin(delta))
            if delta[best_i] >= -1e-12:
                break
            old_v = xf[best_i]
            new_v = 1.0 - old_v
            xf[best_i] = new_v
            x[best_i] = int(new_v)
            g += (new_v - old_v) * W_sym[:, best_i]
        e_val = eval_qubo(U, offset, x)
        key = x.tobytes()
        if key not in seen:
            seen[key] = (e_val, x.copy())

    ranked = sorted(seen.values(), key=lambda kv: kv[0])
    return np.vstack([kv[1] for kv in ranked]), np.array([kv[0] for kv in ranked], dtype=np.float64)


def _subspace_bounds(
    Q_ut: np.ndarray,
    offset: float,
    fixed: dict[int, int],
    pool_X: np.ndarray | None = None,
    seed: int = 0,
    valid_cuts: Sequence[tuple[np.ndarray, float]] | None = None,
) -> tuple[float, float, np.ndarray]:
    """Certified McCormick LP lower bound and incumbent upper bound on a fixed-bit subspace."""
    Q_sub, c_sub, free_idx = _restrict_qubo(Q_ut, offset, fixed)
    n = Q_ut.shape[0]
    if len(free_idx) == 0:
        x_full = np.zeros(n, dtype=np.int64)
        for k, v in fixed.items():
            x_full[k] = int(v)
        return c_sub, c_sub, x_full

    sub_cuts: list[tuple[np.ndarray, float]] = []
    if valid_cuts:
        for alpha_f, beta0_f in valid_cuts:
            used = sum(float(alpha_f[idx_k]) * float(val_k) for idx_k, val_k in fixed.items())
            sub_alpha = alpha_f[free_idx]
            if np.any(np.abs(sub_alpha) > 1e-12):
                sub_cuts.append((sub_alpha, float(beta0_f - used)))

    y_lb, x_lp = _mccormick_lp_lower_bound(Q_sub, c_sub, valid_cuts=sub_cuts or None)
    init_sub: list[np.ndarray] = []
    if pool_X is not None and len(pool_X) > 0:
        for row in pool_X[:4]:
            init_sub.append(row[free_idx].astype(np.int64))
    init_sub.append((x_lp >= 0.5).astype(np.int64))
    init_sub.append((x_lp > 0.5).astype(np.int64))

    sub_X, sub_E = _local_descent_pool(
        Q_sub, c_sub, n_restarts=max(4, len(init_sub)), seed=seed, init_states=np.vstack(init_sub)
    )
    y_ub = float(sub_E[0])
    y_lb = min(y_lb, y_ub)

    x_best = np.zeros(n, dtype=np.int64)
    for k, v in fixed.items():
        x_best[k] = int(v)
    x_best[free_idx] = sub_X[0]
    return y_lb, y_ub, x_best


def mucke_safe_interval(
    Q_ut: np.ndarray,
    offset: float,
    k: int,
    l: int,
    pool_X: np.ndarray | None = None,
    seed: int = 0,
    eps_margin: float = 1e-5,
    valid_cuts: Sequence[tuple[np.ndarray, float]] | None = None,
) -> tuple[float, float, list[np.ndarray]]:
    """Optimum-preserving perturbation interval [y_-, y_+] for Q_{kl} (Sec. IV.A, SM Sec. S3.3)."""
    discovered: list[np.ndarray] = []
    if k == l:
        lb0, ub0, x0 = _subspace_bounds(Q_ut, offset, {k: 0}, pool_X=pool_X, seed=seed, valid_cuts=valid_cuts)
        lb1, ub1, x1 = _subspace_bounds(Q_ut, offset, {k: 1}, pool_X=pool_X, seed=seed + 1, valid_cuts=valid_cuts)
        discovered.extend([x0, x1])
        if lb1 > ub0 + eps_margin:
            return float(min(0.0, (ub0 - lb1) + eps_margin)), math.inf, discovered
        if ub1 < lb0 - eps_margin:
            return -math.inf, float(max(0.0, (lb0 - ub1) - eps_margin)), discovered
        return 0.0, 0.0, discovered

    lb00, ub00, x00 = _subspace_bounds(Q_ut, offset, {k: 0, l: 0}, pool_X=pool_X, seed=seed, valid_cuts=valid_cuts)
    lb01, ub01, x01 = _subspace_bounds(Q_ut, offset, {k: 0, l: 1}, pool_X=pool_X, seed=seed + 1, valid_cuts=valid_cuts)
    lb10, ub10, x10 = _subspace_bounds(Q_ut, offset, {k: 1, l: 0}, pool_X=pool_X, seed=seed + 2, valid_cuts=valid_cuts)
    lb11, ub11, x11 = _subspace_bounds(Q_ut, offset, {k: 1, l: 1}, pool_X=pool_X, seed=seed + 3, valid_cuts=valid_cuts)
    discovered.extend([x00, x01, x10, x11])

    m_other_ub = min(ub00, ub01, ub10)
    m_other_lb = min(lb00, lb01, lb10)
    if lb11 > m_other_ub + eps_margin:
        return float(min(0.0, (m_other_ub - lb11) + eps_margin)), math.inf, discovered
    if ub11 < m_other_lb - eps_margin:
        return -math.inf, float(max(0.0, (m_other_lb - ub11) - eps_margin)), discovered
    return 0.0, 0.0, discovered


def mucke_compress_qubo(
    Q_ut: np.ndarray,
    offset: float = 0.0,
    mode: str = "G0_ising",
    max_iters: int = 35,
    seed: int = 0,
    shrink_factor: float = 0.50,
    Q_obj_ut: np.ndarray | None = None,
    valid_cuts: Sequence[tuple[np.ndarray, float]] | None = None,
    levels: int = 20,
) -> dict[str, Any]:
    """Post-hoc optimum-preserving QUBO range shrinkage with boundary factor shrink_factor
    (0.50 gap-guarded vs. 0.95 aggressive; Sec. IV.A, SM Sec. S3.3).
    """
    Q = symmetrize_upper_qubo(Q_ut).copy()
    n = Q.shape[0]
    h0, J0, _ = qubo_to_ising(Q, offset)
    J_obj_ref = qubo_to_ising(symmetrize_upper_qubo(Q_obj_ut), 0.0)[1] if Q_obj_ut is not None else None
    dr_before = compute_dynamic_range(h0, J0, J_obj=J_obj_ref, levels=levels)

    pool_X, _ = _local_descent_pool(Q, offset=offset, n_restarts=12, seed=seed)
    n_updates = 0
    n_zeroed = 0
    visited_stalled: set[tuple[int, int]] = set()

    for it in range(max_iters):
        iu, ju = np.triu_indices(n, k=0)
        vals = Q[iu, ju]
        nz_mask = np.abs(vals) > 1e-12
        if not np.any(nz_mask):
            break
        nz_pairs = [(int(iu[idx]), int(ju[idx]), float(vals[idx])) for idx in np.nonzero(nz_mask)[0]]
        active = [p for p in nz_pairs if (p[0], p[1]) not in visited_stalled]
        if not active:
            break

        if mode == "G0_ising":
            active.sort(key=lambda t: abs(t[2]), reverse=(it % 3 != 2))
        elif mode == "G0":
            active.sort(key=lambda t: abs(t[2]), reverse=(it % 2 == 0))
        else:
            raise ValueError(f"Unknown Mucke compression mode: {mode!r}")
        k, l, q_val = active[0]

        y_minus, y_plus, new_states = mucke_safe_interval(
            Q, offset, k, l, pool_X=pool_X, seed=seed + 1009 * (it + 1), valid_cuts=valid_cuts
        )
        if new_states:
            cand_X = np.vstack([pool_X] + new_states)
            cand_E = eval_qubo_states(Q, offset, cand_X)
            ord_c = np.argsort(cand_E, kind="mergesort")
            keep: list[np.ndarray] = []
            seen_b: set[bytes] = set()
            for idx_c in ord_c:
                b_key = cand_X[idx_c].tobytes()
                if b_key not in seen_b:
                    seen_b.add(b_key)
                    keep.append(cand_X[idx_c])
                    if len(keep) >= 8:
                        break
            pool_X = np.vstack(keep)

        lo = y_minus * shrink_factor if math.isfinite(y_minus) else -1e9
        hi = y_plus * shrink_factor if math.isfinite(y_plus) else 1e9
        if hi - lo <= 1e-9:
            visited_stalled.add((k, l))
            continue

        w = float(np.clip(-q_val, lo, hi))
        if abs(w) <= 1e-9:
            visited_stalled.add((k, l))
            continue

        old_val = Q[k, l]
        new_val = old_val + w
        if abs(new_val) <= 1e-10:
            new_val = 0.0
            n_zeroed += 1
        Q[k, l] = new_val
        n_updates += 1
        if abs(w) > 0.05 * max(abs(old_val), 1.0):
            visited_stalled.clear()
        else:
            visited_stalled.add((k, l))

    h1, J1, _ = qubo_to_ising(Q, offset)
    dr_after = compute_dynamic_range(h1, J1, J_obj=J_obj_ref, levels=levels)
    return {
        "Q": Q,
        "offset": float(offset),
        "mode": mode,
        "shrink_factor": float(shrink_factor),
        "n_updates": int(n_updates),
        "n_zeroed": int(n_zeroed),
        "dr_before": dr_before,
        "dr_after": dr_after,
    }


# ---------------------------------------------------------------------------
# Exact minimax energy barriers, local minima, and Metropolis spectroscopy
# (Sec. IV.B, Fig. 4, SM Sec. S1.2 Eq. (S12))
# ---------------------------------------------------------------------------


@dataclass
class LinearBudgetConstraint:
    """Linear integer inequality or equality constraint a^T x (<=, >=, ==) b."""

    name: str
    coeffs: np.ndarray
    rhs: int
    sense: str = "le"

    def __post_init__(self) -> None:
        self.coeffs = np.asarray(self.coeffs, dtype=np.int64)
        self.rhs = int(self.rhs)
        if self.sense not in ("le", "ge", "eq"):
            raise ValueError(f"Unsupported sense: {self.sense!r}")

    def slack_upper_bound(self) -> int:
        if self.sense == "le":
            return max(0, self.rhs)
        if self.sense == "ge":
            return max(0, int(np.sum(self.coeffs)) - self.rhs)
        return 0


@dataclass
class BudgetBQP:
    """Mixed-sign binary quadratic pricing objective subject to linear constraints."""

    r: np.ndarray
    Q_upper: np.ndarray
    constraints: list[LinearBudgetConstraint]
    const_offset: float = 0.0
    meta: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.r = np.asarray(self.r, dtype=np.float64).copy()
        self.Q_upper = np.triu(np.asarray(self.Q_upper, dtype=np.float64), k=1).copy()
        self.n = len(self.r)
        self._Q_sym = self.Q_upper + self.Q_upper.T

    @property
    def Q_min_ut(self) -> np.ndarray:
        """Upper-triangular minimization QUBO matrix for E_0(x) = -Pi(x)."""
        Q = -self.Q_upper.copy()
        np.fill_diagonal(Q, -self.r)
        return Q


def generate_compact_budget_bqp(
    M: int = 10,
    B: int = 7,
    w_max: int = 2,
    density: float = 0.35,
    f_halo: float = 0.40,
    seed: int = 42,
    interaction_scale: float = 1.5,
    r_range: tuple[float, float] = (1.5, 9.5),
) -> BudgetBQP:
    """Weighted-budget mixed-sign BQP with sum_i w_i x_i <= B (Sec. IV.B, Fig. 4).

    At M = 10, B = 7, the slack upper bound is 7 = 2^3 - 1, giving 3 binary slack bits
    with weights [1, 2, 4] and total state space 2^{13} = 8,192.
    """
    rng = np.random.default_rng(int(seed))
    r = rng.uniform(r_range[0], r_range[1], size=M)
    ll = rng.random(M) < 0.15
    if r_range[0] > 0.0:
        r[ll] = rng.uniform(-1.5, 0.5, size=int(np.sum(ll)))
    r = np.round(r, 3)

    Q_upper = np.zeros((M, M), dtype=np.float64)
    for i in range(M):
        for j in range(i + 1, M):
            if rng.random() < density:
                mag = rng.uniform(0.35, 2.2) * interaction_scale
                sgn = 1.0 if rng.random() < f_halo else -1.0
                Q_upper[i, j] = round(sgn * mag, 3)

    w = rng.integers(1, w_max + 1, size=M, dtype=np.int64)
    return BudgetBQP(
        r=r,
        Q_upper=Q_upper,
        constraints=[LinearBudgetConstraint("budget", w, B, "le")],
        meta={"M": M, "B": B, "w_max": w_max, "f_halo": f_halo, "seed": int(seed)},
    )


def _bounded_binary_weights(U: int) -> np.ndarray:
    """Minimal binary slack weights covering integer interval [0, U]."""
    if U <= 0:
        return np.zeros(0, dtype=np.int64)
    n_bits = int(math.floor(math.log2(U))) + 1
    weights = np.array([1 << r for r in range(n_bits - 1)], dtype=np.int64)
    rem = U - ((1 << (n_bits - 1)) - 1)
    return np.append(weights, np.int64(rem))


def build_slack_qubo(
    bqp: BudgetBQP,
    safety: float = 1.05,
) -> tuple[np.ndarray, float, dict[str, Any]]:
    """Binary-slack QUBO E_0(x) + sum_k C_k (a_k^T x + beta_k^T y_k - b_k)^2 (Sec. IV.B)."""
    Q_pos_sum = np.sum(np.maximum(0.0, bqp._Q_sym), axis=1)
    Q_neg_sum = np.sum(np.maximum(0.0, -bqp._Q_sym), axis=1)
    max_drop = np.maximum(0.0, bqp.r + Q_pos_sum)
    max_add = np.maximum(0.0, -bqp.r + Q_neg_sum)

    C_vec = np.zeros(len(bqp.constraints), dtype=np.float64)
    slack_blocks: list[tuple[int, int, np.ndarray, LinearBudgetConstraint]] = []
    n_slack = 0
    for k, con in enumerate(bqp.constraints):
        supp = np.nonzero(con.coeffs > 0)[0]
        if len(supp) == 0:
            c_k = 0.0
        elif con.sense == "le":
            c_k = float(np.max(max_drop[supp]))
        elif con.sense == "ge":
            c_k = float(np.max(max_add[supp]))
        else:
            c_k = max(float(np.max(max_drop[supp])), float(np.max(max_add[supp])))
        C_vec[k] = max(1.0, c_k) * safety
        bw = _bounded_binary_weights(con.slack_upper_bound())
        slack_blocks.append((bqp.n + n_slack, len(bw), bw, con))
        n_slack += len(bw)

    N_tot = bqp.n + n_slack
    Q_ut = np.zeros((N_tot, N_tot), dtype=np.float64)
    Q_ut[: bqp.n, : bqp.n] = bqp.Q_min_ut
    const = -float(bqp.const_offset)

    for k, (off_s, n_bits, bw, con) in enumerate(slack_blocks):
        alpha = np.zeros(N_tot, dtype=np.float64)
        alpha[: bqp.n] = con.coeffs.astype(np.float64)
        if con.sense == "le" and n_bits > 0:
            alpha[off_s : off_s + n_bits] = bw.astype(np.float64)
        elif con.sense == "ge" and n_bits > 0:
            alpha[off_s : off_s + n_bits] = -bw.astype(np.float64)
        beta0 = float(con.rhs)
        wt = float(C_vec[k])
        nz = np.nonzero(np.abs(alpha) > 1e-15)[0]
        for pos, u in enumerate(nz):
            au = float(alpha[u])
            Q_ut[u, u] += wt * (au * au - 2.0 * beta0 * au)
            for v in nz[pos + 1 :]:
                Q_ut[u, v] += wt * (2.0 * au * float(alpha[v]))
        const += wt * beta0 * beta0

    return symmetrize_upper_qubo(Q_ut), float(const), {
        "n_orig": bqp.n,
        "n_slack": n_slack,
        "n_total": N_tot,
        "C_weights": C_vec.tolist(),
    }


def eval_qubo_states(Q_ut: np.ndarray, offset: float, X: np.ndarray) -> np.ndarray:
    """Vectorized evaluation of E(x) = offset + x^T Q_ut x across binary states X (|V|, N)."""
    Xf = np.asarray(X, dtype=np.float64)
    diag = np.diag(Q_ut)
    W = np.triu(Q_ut, k=1)
    return float(offset) + Xf @ diag + np.sum((Xf @ W) * Xf, axis=1)


def build_hypercube_graph(N: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact CSR adjacency of the single-flip hypercube Q_N (|V| = 2^N, degree N)."""
    V = 1 << N
    idx = np.arange(V, dtype=np.int32)
    shifts = (1 << np.arange(N, dtype=np.int32))[None, :]
    neighbors = idx[:, None] ^ shifts
    indptr = np.arange(0, (V + 1) * N, N, dtype=np.int32)
    indices = neighbors.reshape(-1)
    X_bits = ((idx[:, None] >> np.arange(N, dtype=np.int32)[None, :]) & 1).astype(np.int64)
    return indptr, indices, X_bits


def build_complete_swap_graph(M: int, A: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact Johnson complete-swap graph J(M, A) on Hamming-weight-A states (Sec. IV.B)."""
    combos = list(itertools.combinations(range(M), A))
    V = len(combos)
    X = np.zeros((V, M), dtype=np.int64)
    masks = np.zeros(V, dtype=np.int64)
    mask_to_idx: dict[int, int] = {}
    for idx, comb in enumerate(combos):
        mv = 0
        for q in comb:
            X[idx, q] = 1
            mv |= 1 << q
        masks[idx] = mv
        mask_to_idx[mv] = idx

    indptr = np.zeros(V + 1, dtype=np.int32)
    nbrs: list[int] = []
    for idx in range(V):
        mv = int(masks[idx])
        ones = [q for q in range(M) if (mv >> q) & 1]
        zeros = [q for q in range(M) if not ((mv >> q) & 1)]
        for i in ones:
            for j in zeros:
                nbrs.append(mask_to_idx[mv ^ (1 << i) ^ (1 << j)])
        indptr[idx + 1] = len(nbrs)
    return indptr, np.asarray(nbrs, dtype=np.int32), X


def build_feasible_flip_swap_graph(bqp: BudgetBQP) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact penalty-free 1-flip + 2-swap graph restricted to the feasible set F (Sec. IV.B)."""
    n = bqp.n
    V_all = 1 << n
    idx = np.arange(V_all, dtype=np.uint32)
    X_all = ((idx[:, None] >> np.arange(n, dtype=np.uint32)[None, :]) & 1).astype(np.int64)
    sq_viol = np.zeros(V_all, dtype=np.int64)
    for con in bqp.constraints:
        lhs = X_all @ con.coeffs
        if con.sense == "le":
            v = np.maximum(0, lhs - con.rhs)
        elif con.sense == "ge":
            v = np.maximum(0, con.rhs - lhs)
        else:
            v = np.abs(lhs - con.rhs)
        sq_viol += v * v

    feas_masks = np.nonzero(sq_viol == 0)[0]
    V = len(feas_masks)
    X_feas = X_all[feas_masks]
    mask_to_idx = {int(m): i for i, m in enumerate(feas_masks)}

    indptr = np.zeros(V + 1, dtype=np.int32)
    nbrs: list[int] = []
    for u_idx, mv_np in enumerate(feas_masks):
        mv = int(mv_np)
        for b in range(n):
            j = mask_to_idx.get(mv ^ (1 << b))
            if j is not None:
                nbrs.append(j)
        ones = [q for q in range(n) if (mv >> q) & 1]
        zeros = [q for q in range(n) if not ((mv >> q) & 1)]
        for i in ones:
            for j_bit in zeros:
                j = mask_to_idx.get(mv ^ (1 << i) ^ (1 << j_bit))
                if j is not None:
                    nbrs.append(j)
        indptr[u_idx + 1] = len(nbrs)
    return indptr, np.asarray(nbrs, dtype=np.int32), X_feas


def count_local_minima_and_basins(
    E: np.ndarray,
    indptr: np.ndarray,
    indices: np.ndarray,
) -> dict[str, Any]:
    """Exact local minima N_min and steepest-descent basins on a finite state graph (Sec. IV.B)."""
    V = len(E)
    order = np.lexsort((np.arange(V, dtype=np.int64), E))
    rank = np.empty(V, dtype=np.int32)
    rank[order] = np.arange(V, dtype=np.int32)

    sink = np.full(V, -1, dtype=np.int32)
    is_local_min = np.zeros(V, dtype=bool)
    for u_np in order:
        u = int(u_np)
        best_v = -1
        best_r = int(rank[u])
        for pos in range(int(indptr[u]), int(indptr[u + 1])):
            v = int(indices[pos])
            rv = int(rank[v])
            if rv < best_r:
                best_r = rv
                best_v = v
        if best_v == -1:
            sink[u] = u
            is_local_min[u] = True
        else:
            sink[u] = sink[best_v]

    minima_nodes = np.nonzero(is_local_min)[0]
    return {
        "n_local_minima": int(len(minima_nodes)),
        "is_local_min": is_local_min,
        "minima_nodes": minima_nodes,
        "sink": sink,
        "basin_sizes": np.bincount(sink, minlength=V),
    }


def minimax_barriers_dsu(
    E: np.ndarray,
    indptr: np.ndarray,
    indices: np.ndarray,
    query_nodes: np.ndarray,
    target_mask: np.ndarray,
) -> np.ndarray:
    """Exact minimax saddle energy min_{P: m -> target} max_{w in P} E(w) via sublevel-set
    union-find filtration (Sec. IV.B).
    """
    V = len(E)
    n_q = len(query_nodes)
    saddle_out = np.full(n_q, np.inf, dtype=np.float64)
    if n_q == 0 or not np.any(target_mask):
        return saddle_out

    node_to_qidx: dict[int, list[int]] = {}
    for k, m_np in enumerate(query_nodes):
        m = int(m_np)
        if target_mask[m]:
            saddle_out[k] = float(E[m])
        else:
            node_to_qidx.setdefault(m, []).append(k)
    if not node_to_qidx:
        return saddle_out

    order = np.lexsort((np.arange(V, dtype=np.int64), E))
    active = np.zeros(V, dtype=bool)
    parent = np.arange(V, dtype=np.int32)
    size = np.ones(V, dtype=np.int32)
    has_target = np.zeros(V, dtype=bool)
    pending: dict[int, list[int]] = {}

    def _find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = int(parent[x])
        return x

    remaining = sum(len(v) for v in node_to_qidx.values())
    for u_np in order:
        if remaining == 0:
            break
        u = int(u_np)
        eu = float(E[u])
        active[u] = True
        if target_mask[u]:
            has_target[u] = True
        if u in node_to_qidx:
            pending[u] = list(node_to_qidx[u])

        ru = u
        for pos in range(int(indptr[u]), int(indptr[u + 1])):
            v = int(indices[pos])
            if not active[v]:
                continue
            rv = _find(v)
            if ru == rv:
                continue
            if size[ru] < size[rv]:
                ru, rv = rv, ru
            parent[rv] = ru
            size[ru] += size[rv]

            t_ru = bool(has_target[ru])
            t_rv = bool(has_target[rv])
            if t_ru and not t_rv:
                p_rv = pending.pop(rv, None)
                if p_rv:
                    for qk in p_rv:
                        saddle_out[qk] = eu
                    remaining -= len(p_rv)
            elif t_rv and not t_ru:
                has_target[ru] = True
                p_ru = pending.pop(ru, None)
                if p_ru:
                    for qk in p_ru:
                        saddle_out[qk] = eu
                    remaining -= len(p_ru)
            elif not t_ru and not t_rv:
                p_rv = pending.pop(rv, None)
                if p_rv:
                    pending.setdefault(ru, []).extend(p_rv)
            else:
                pending.pop(rv, None)
    return saddle_out


def minimax_escape_path(
    E: np.ndarray,
    indptr: np.ndarray,
    indices: np.ndarray,
    start: int,
    target_mask: np.ndarray,
) -> tuple[list[int], float]:
    """Exact minimax bottleneck path (tie-broken by hop count, then cumulative energy)
    from start to target_mask [Sec. IV.B, Fig. 4(a)].
    """
    s = int(start)
    e0 = float(E[s])
    best: dict[int, tuple[float, int, float]] = {s: (e0, 0, e0)}
    parent: dict[int, int] = {s: -1}
    pq: list[tuple[float, int, float, int]] = [(e0, 0, e0, s)]

    while pq:
        maxe, steps, cume, u = heapq.heappop(pq)
        if (maxe, steps, cume) > best[u]:
            continue
        if target_mask[u]:
            path: list[int] = []
            cur = u
            while cur != -1:
                path.append(cur)
                cur = parent[cur]
            return list(reversed(path)), float(maxe)
        for pos in range(int(indptr[u]), int(indptr[u + 1])):
            v = int(indices[pos])
            ev = float(E[v])
            cand = (max(maxe, ev), steps + 1, cume + ev)
            if v not in best or cand < best[v]:
                best[v] = cand
                parent[v] = u
                heapq.heappush(pq, (cand[0], cand[1], cand[2], v))
    return [], float("inf")


def compute_n13_carry_barrier_profile(
    s_idx: int = 1,
    start_node: int = 4133,
) -> dict[str, Any]:
    """Exact N = 13 weighted-budget carry-bit barrier profile [Sec. IV.B, Fig. 4(a)].

    Compares the 13-bit Slack-QUBO single-flip escape path across the MSB carry wall
    (y: 100 -> 000, Delta E_bar = 6.33) against the exact 10-bit projected envelope
    min_y H(x, y) (transition y^*: 100 -> 011) and the penalty-free feasible path.
    """
    seed = deterministic_seed(202, 10, 7, s_idx)
    bqp = generate_compact_budget_bqp(M=10, B=7, w_max=2, density=0.35, f_halo=0.40, seed=seed)

    ind10, idx10, X10 = build_hypercube_graph(10)
    ind13, idx13, X13 = build_hypercube_graph(13)
    w_vec = bqp.constraints[0].coeffs
    B = int(bqp.constraints[0].rhs)
    bw = np.array([1, 2, 4], dtype=np.int64)

    E0_10 = eval_qubo_states(bqp.Q_min_ut, -bqp.const_offset, X10)
    feas10 = (X10 @ w_vec) <= B
    E_star = float(np.min(E0_10[feas10]))
    opt10 = feas10 & (E0_10 <= E_star + 1e-10)
    e_std = max(1e-6, float(np.std(E0_10[feas10])))

    Q_sl, c_sl, _ = build_slack_qubo(bqp, safety=1.05)
    E_sl_13 = eval_qubo_states(Q_sl, c_sl, X13)
    slack_res_13 = (X13[:, :10] @ w_vec) + (X13[:, 10:13] @ bw) - B
    feas13 = ((X13[:, :10] @ w_vec) <= B) & (slack_res_13 == 0)
    opt13 = feas13 & (E_sl_13 <= E_star + 1e-10)
    lm13 = count_local_minima_and_basins(E_sl_13, ind13, idx13)

    # Exact projected 10-bit envelope min_y H(x, y).
    E_sl_proj = np.min(E_sl_13.reshape(8, 1024), axis=0)

    ind_f, idx_f, X_f = build_feasible_flip_swap_graph(bqp)
    E_f = eval_qubo_states(bqp.Q_min_ut, -bqp.const_offset, X_f)
    opt_f = E_f <= E_star + 1e-10
    x_to_fidx = {int(np.sum(X_f[i] * (1 << np.arange(10)))): i for i in range(len(X_f))}

    start_x = int(start_node) & 1023
    path13, maxe13 = minimax_escape_path(E_sl_13, ind13, idx13, start_node, opt13)
    saddle_dsu = float(
        minimax_barriers_dsu(E_sl_13, ind13, idx13, np.array([start_node], dtype=np.int32), opt13)[0]
    )
    if abs(maxe13 - saddle_dsu) > 1e-9:
        raise RuntimeError(f"Minimax saddle mismatch: {maxe13} vs {saddle_dsu}")

    path10, _ = minimax_escape_path(E_sl_proj, ind10, idx10, start_x, opt10)
    path_f, _ = minimax_escape_path(E_f, ind_f, idx_f, x_to_fidx[start_x], opt_f)

    e13_norm = np.array([(float(E_sl_13[u]) - E_star) / e_std for u in path13], dtype=np.float64)
    e10_norm = np.array([(float(E_sl_proj[u]) - E_star) / e_std for u in path10], dtype=np.float64)
    ef_norm = np.array([(float(E_f[u]) - E_star) / e_std for u in path_f], dtype=np.float64)

    def _bits(val: int, width: int) -> str:
        return format(int(val), f"0{width}b")

    slacks_13 = [f"{X13[u, 12]}{X13[u, 11]}{X13[u, 10]}" for u in path13]
    return {
        "s_idx": int(s_idx),
        "seed": int(seed),
        "M": 10,
        "n_slack_bits": 3,
        "slack_weights": [1, 2, 4],
        "budget_B": int(B),
        "sku_weights": [int(v) for v in w_vec],
        "start_node_13bit": int(start_node),
        "start_x_bits": _bits(start_x, 10),
        "start_slack_bits_msb": slacks_13[0],
        "e_feas_std": float(e_std),
        "E_gs": float(E_star),
        "barrier_13bit_norm": float(np.max(e13_norm) - e13_norm[0]),
        "barrier_10bit_norm": float(np.max(e10_norm) - e10_norm[0]),
        "barrier_penalty_free_norm": float(np.max(ef_norm) - ef_norm[0]),
        "path_13bit": [
            {
                "step": int(i),
                "state_13bit": int(u),
                "x_bits": _bits(int(u) & 1023, 10),
                "slack_bits_msb": slacks_13[i],
                "feasible": bool(feas13[u]),
                "local_min": bool(lm13["is_local_min"][u]),
                "E_norm": float(e13_norm[i]),
            }
            for i, u in enumerate(path13)
        ],
        "path_10bit": [
            {
                "step": int(i),
                "state_10bit": int(u),
                "x_bits": _bits(int(u), 10),
                "opt_slack_bits_msb": _bits(B - int(X10[u] @ w_vec), 3),
                "E_norm": float(e10_norm[i]),
            }
            for i, u in enumerate(path10)
        ],
        "path_penalty_free": [
            {
                "step": int(i),
                "E_norm": float(ef_norm[i]),
            }
            for i in range(len(path_f))
        ],
    }


def build_symmetrized_metropolis(
    E: np.ndarray,
    indptr: np.ndarray,
    indices: np.ndarray,
    beta: float,
) -> sparse.csr_matrix:
    """Sparse symmetrized Metropolis transition operator S_beta = D^{1/2} P_beta D^{-1/2}
    with uniform proposal 1 / d_max and lazy self-loops [Sec. IV.B, SM Eq. (S12)].

    Off-diagonal entries: S_beta(u, v) = (1 / d_max) exp(-0.5 beta |E(v) - E(u)|).
    Diagonal entries:     S_beta(u, u) = 1 - sum_{v ~ u} (1 / d_max) exp(-beta max(0, E(v) - E(u))).
    """
    V = len(E)
    if V <= 1:
        return sparse.csr_matrix(np.ones((V, V), dtype=np.float64))

    deg = np.diff(indptr)
    d_max = int(np.max(deg))
    if d_max == 0:
        return sparse.eye(V, format="csr", dtype=np.float64)

    inv_d = 1.0 / float(d_max)
    u_rows = np.repeat(np.arange(V, dtype=np.int32), deg)
    v_cols = indices.astype(np.int32)
    dE = E[v_cols] - E[u_rows]

    p_uv = inv_d * np.exp(-float(beta) * np.maximum(0.0, dE))
    s_uv = inv_d * np.exp(-0.5 * float(beta) * np.abs(dE))
    diag = np.maximum(0.0, 1.0 - np.bincount(u_rows, weights=p_uv, minlength=V))

    idx_v = np.arange(V, dtype=np.int32)
    S = sparse.csr_matrix(
        (np.concatenate([s_uv, diag]), (np.concatenate([u_rows, idx_v]), np.concatenate([v_cols, idx_v]))),
        shape=(V, V),
        dtype=np.float64,
    )
    return 0.5 * (S + S.T)


def metropolis_spectral_gap(
    E: np.ndarray,
    indptr: np.ndarray,
    indices: np.ndarray,
    beta: float,
    dense_threshold: int = 512,
) -> float:
    """Exact Metropolis spectral gap gamma_Metro = 1 - lambda_2(S_beta) [Sec. IV.B, SM Eq. (S12)]."""
    V = len(E)
    if V <= 1:
        return 1.0
    S = build_symmetrized_metropolis(E, indptr, indices, beta=beta)
    if V <= dense_threshold:
        w = np.linalg.eigvalsh(S.toarray())
        return float(max(0.0, 1.0 - w[-2]))

    # Stationary eigenvector v_0 proportional to exp(-beta E / 2).
    e_min = float(np.min(E))
    v0_stat = np.exp(np.maximum(-0.5 * float(beta) * (E - e_min), -700.0))
    v0_norm = float(np.linalg.norm(v0_stat))
    if v0_norm > 0.0:
        v0_stat /= v0_norm

    v0_init = np.cos(np.arange(1, V + 1, dtype=np.float64) * 1.61803398875)
    v0_init = v0_init - float(np.dot(v0_init, v0_stat)) * v0_stat
    try:
        w, _ = eigsh(S, k=3, which="LA", tol=1e-11, maxiter=15000, v0=v0_init)
        w = np.sort(np.real(w))
        gap = float(max(0.0, 1.0 - w[-2]))
    except Exception:
        L = sparse.eye(V, format="csc", dtype=np.float64) - S.tocsc()
        w_l, _ = eigsh(L, k=3, sigma=-1e-9, which="LM", tol=1e-10, maxiter=10000)
        gap = float(max(0.0, np.sort(np.real(w_l))[1]))

    if gap < 1e-8 and V <= 1024:
        try:
            L = sparse.eye(V, format="csc", dtype=np.float64) - S.tocsc()
            w_l, _ = eigsh(L, k=2, sigma=-1e-12, which="LM", tol=1e-12, maxiter=10000)
            cand = float(np.sort(np.real(w_l))[1])
            if cand >= 0.0:
                gap = cand
        except Exception:
            pass
    return gap


def analyze_landscape_spectrum(
    E: np.ndarray,
    indptr: np.ndarray,
    indices: np.ndarray,
    feas_mask: np.ndarray,
    true_opt_mask: np.ndarray,
    beta_obj: float,
    e_obj_std: float,
    h_ising: np.ndarray | None = None,
    J_ising: np.ndarray | None = None,
    J_obj: np.ndarray | None = None,
) -> dict[str, Any]:
    """Exact state-graph energy landscape diagnostics: local minima N_min, minimax barriers,
    true-optimum rank, and Metropolis spectral gap gamma_Metro [Sec. IV.B, SM Eq. (S12)].
    """
    V = len(E)
    e_min = float(np.min(E))
    gs_nodes = np.nonzero(E <= e_min + 1e-11)[0]
    gs_is_feasible = bool(np.any(feas_mask[gs_nodes]))
    gs_is_true_opt = bool(np.any(true_opt_mask[gs_nodes]))

    if np.any(true_opt_mask):
        e_opt = float(np.min(E[true_opt_mask]))
        true_opt_rank = int(np.sum(E < e_opt - 1e-11)) + 1
    else:
        true_opt_rank = V

    lm = count_local_minima_and_basins(E, indptr, indices)
    minima_nodes = lm["minima_nodes"]
    feas_min_nodes = minima_nodes[feas_mask[minima_nodes]]
    subopt_feas = feas_min_nodes[~true_opt_mask[feas_min_nodes]]

    if len(subopt_feas) > 0 and np.any(true_opt_mask):
        saddles = minimax_barriers_dsu(E, indptr, indices, subopt_feas, true_opt_mask)
        barriers = np.maximum(0.0, saddles - E[subopt_feas])
        max_bar = float(np.max(barriers))
        mean_bar = float(np.mean(barriers))
    else:
        max_bar = 0.0
        mean_bar = 0.0

    gap_metro = metropolis_spectral_gap(E, indptr, indices, beta=beta_obj)
    denom = max(1e-9, float(e_obj_std))
    out: dict[str, Any] = {
        "n_states": int(V),
        "n_local_minima": int(lm["n_local_minima"]),
        "n_feas_local_minima": int(len(feas_min_nodes)),
        "n_infeas_local_minima": int(lm["n_local_minima"] - len(feas_min_nodes)),
        "gs_is_feasible": gs_is_feasible,
        "gs_is_true_opt": gs_is_true_opt,
        "true_opt_rank": int(true_opt_rank),
        "max_barrier_feas_norm": float(max_bar / denom),
        "mean_barrier_feas_norm": float(mean_bar / denom),
        "spectral_gap_metropolis": float(gap_metro),
    }
    if h_ising is not None and J_ising is not None:
        dr = compute_dynamic_range(h_ising, J_ising, J_obj=J_obj, levels=20)
        out["dr_raw"] = float(dr["dr_raw"])
        out["dr_signal"] = float(dr["dr_signal"])
        out["obj_erasure_frac"] = float(dr["obj_erasure_frac"])
    return out
