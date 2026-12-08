"""Spin encodings, Walsh-Hadamard algebra, and penalty-free surjective codes
(Secs. II-III and Supplemental Material Secs. S1.1, S1.2, S3.1).

Conventions:
  - Mixed-sign multilevel profit [Eq. (1)]:
      Pi(k) = sum_{i=0}^{M-1} pi_{i, k_i} + sum_{0 <= i < j < M} W_{ij}(k_i, k_j),
    minimized as QUBO/Ising energy E(x) = -Pi(x) + E_pen(x).
  - Binary-to-spin map [Eq. (2)]: x_a = (1 + s_a) / 2, s_a in {-1, +1}.
  - Domain-wall bits (u_{i,0}, ..., u_{i,K-2}) with virtual boundaries u_{i,-1} = 1,
    u_{i,K-1} = 0, and z_{i,k} = u_{i,k-1} - u_{i,k} (Sec. II.B).
  - Orthonormal Walsh-Hadamard characters chi_S(s) = prod_{u in S} s_u [Eq. (4)]
    with MSB-first binary indexing b_a = (idx >> (r - 1 - a)) & 1.
"""
from __future__ import annotations

import itertools
import math
from dataclasses import dataclass, field
from typing import Any, Callable, Sequence

import numpy as np

_WALSH_CACHE: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}
_S8_QUOTIENT_CACHE: np.ndarray | None = None


@dataclass
class PricingInstance:
    """Single-period M-SKU, K-tier pricing objective [Eq. (1)]."""

    M: int
    K: int
    discounts: np.ndarray
    pi: np.ndarray
    W: dict[tuple[int, int], np.ndarray]
    Q_mat: np.ndarray | None = None
    is_bilinear: bool = True
    meta: dict[str, Any] = field(default_factory=dict)

    def evaluate_profit(self, k_vec: Sequence[int]) -> float:
        """Evaluate Pi(k) = sum_i pi_{i,k_i} + sum_{i<j} W_{ij}(k_i, k_j) [Eq. (1)]."""
        k = np.asarray(k_vec, dtype=np.int64)
        if k.shape != (self.M,):
            raise ValueError(f"Expected shape ({self.M},), got {k.shape}")
        if np.any(k < 0) or np.any(k >= self.K):
            raise ValueError(f"Tier index out of range [0, {self.K - 1}]")
        total = float(np.sum(self.pi[np.arange(self.M), k]))
        for (i, j), block in self.W.items():
            total += float(block[k[i], k[j]])
        return total

    def evaluate_energy(self, k_vec: Sequence[int]) -> float:
        """Ising objective energy E(k) = -Pi(k)."""
        return -self.evaluate_profit(k_vec)

    def pair_energy_block(self, i: int, j: int) -> np.ndarray:
        """Oriented pairwise energy matrix U_{ij}(k_i, k_j) = -W_{ij}(k_i, k_j)."""
        if i < j:
            block = self.W.get((i, j))
            return -block if block is not None else np.zeros((self.K, self.K), dtype=np.float64)
        block = self.W.get((j, i))
        return -block.T if block is not None else np.zeros((self.K, self.K), dtype=np.float64)

    def neighbors(self, i: int) -> list[int]:
        """Sorted indices j != i with nonzero pairwise coupling W_{ij}."""
        nbrs = [b if a == i else a for a, b in self.W if a == i or b == i]
        return sorted(nbrs)


@dataclass
class WalshSpectrumAudit:
    """Walsh-Hadamard spectral mass and Eq. (5) truncation bound for an r-spin codebook."""

    r: int
    K: int
    M: int
    codebook: np.ndarray
    pi_ge3_l1: float
    W3_l1: float
    W4_l1: float
    W_ge5_l1: float
    W_ge3_l1: float
    total_ge3_l1: float
    eps_block: float

    @property
    def truncation_bound(self) -> float:
        """Upper bound 2 ||Pi_hat^{(>=3)}||_1 [Eq. (5)]."""
        return 2.0 * self.total_ge3_l1


@dataclass
class EncodedIsing:
    """Compiled QUBO and Ising Hamiltonian [Eq. (2)] with decoding and dynamic-range diagnostics."""

    name: str
    M: int
    K: int
    n_qubits: int
    Q: np.ndarray
    offset: float
    h: np.ndarray
    J: np.ndarray
    ising_offset: float
    penalty: float
    c_min_1flip: float
    c_min_glob: float
    dr_metrics: dict[str, float]
    walsh_audit: WalshSpectrumAudit | None
    decode: Callable[[np.ndarray], np.ndarray | None]
    is_feasible: Callable[[np.ndarray], bool]
    encode_tiers: Callable[[Sequence[int]], np.ndarray]


def symmetrize_upper_qubo(Q: np.ndarray) -> np.ndarray:
    """Upper-triangular QUBO matrix U with U_{aa} = Q_{aa} and U_{ab} = Q_{ab} + Q_{ba} (a < b)."""
    arr = np.asarray(Q, dtype=np.float64)
    upper = np.triu(arr, k=1) + np.tril(arr, k=-1).T
    np.fill_diagonal(upper, np.diag(arr))
    return upper


def eval_qubo(Q: np.ndarray, offset: float, x: np.ndarray) -> float:
    """Evaluate E(x) = offset + x^T Q x on x in {0, 1}^N."""
    xf = np.asarray(x, dtype=np.float64)
    return float(offset + xf @ np.asarray(Q, dtype=np.float64) @ xf)


def eval_ising(h: np.ndarray, J: np.ndarray, ising_offset: float, s: np.ndarray) -> float:
    """Evaluate H(s) = E_0 + h^T s + sum_{a < b} J_{ab} s_a s_b [Eq. (2)]."""
    sf = np.asarray(s, dtype=np.float64)
    return float(ising_offset + np.dot(h, sf) + sf @ np.triu(J, k=1) @ sf)


def qubo_to_ising(Q: np.ndarray, offset: float = 0.0) -> tuple[np.ndarray, np.ndarray, float]:
    """Exact QUBO-to-Ising transformation under x_a = (1 + s_a) / 2 [Eq. (2)]."""
    U = symmetrize_upper_qubo(Q)
    diag = np.diag(U)
    off = np.triu(U, k=1)
    h = 0.5 * diag + 0.25 * (np.sum(off, axis=1) + np.sum(off, axis=0))
    J = 0.25 * off
    ising_offset = float(offset + 0.5 * np.sum(diag) + 0.25 * np.sum(off))
    return h, J, ising_offset


def ising_to_qubo(h: np.ndarray, J: np.ndarray, ising_offset: float = 0.0) -> tuple[np.ndarray, float]:
    """Inverse Ising-to-QUBO transformation under s_a = 2 x_a - 1 [Eq. (2)]."""
    h_arr = np.asarray(h, dtype=np.float64)
    J_up = np.triu(np.asarray(J, dtype=np.float64), k=1)
    Q = 4.0 * J_up
    diag = 2.0 * h_arr - 2.0 * (np.sum(J_up, axis=1) + np.sum(J_up, axis=0))
    np.fill_diagonal(Q, diag)
    offset = float(ising_offset - np.sum(h_arr) + np.sum(J_up))
    return Q, offset


def quantize_ising_active(
    h: np.ndarray,
    J: np.ndarray,
    levels: int = 20,
    sigma_h: float = 0.0,
    sigma_J: float = 0.0,
    rng: np.random.Generator | None = None,
    tol: float = 1e-12,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Symmetric L-level quantization c_q = round(L c / M_max) / L plus Gaussian control noise
    N(0, sigma_h^2) on local fields and N(0, sigma_J^2) on active couplers |J_{ab}| > tol (Sec. II.C).
    """
    h_arr = np.asarray(h, dtype=np.float64)
    J_u = np.triu(np.asarray(J, dtype=np.float64), k=1)
    max_h = float(np.max(np.abs(h_arr))) if h_arr.size else 0.0
    max_J = float(np.max(np.abs(J_u))) if J_u.size else 0.0
    scale = max(max_h, max_J)
    if scale <= 1e-15:
        return np.zeros_like(h_arr), np.zeros_like(J_u), 0.0

    h_norm = h_arr / scale
    J_norm = J_u / scale
    active = np.abs(J_u) > tol

    if levels > 0:
        h_q = np.round(h_norm * levels) / float(levels)
        J_q = np.round(J_norm * levels) / float(levels)
    else:
        h_q = h_norm.copy()
        J_q = J_norm.copy()

    if sigma_h > 0.0 or sigma_J > 0.0:
        gen = np.random.default_rng(0) if rng is None else rng
        if sigma_h > 0.0:
            h_q = h_q + gen.normal(0.0, sigma_h, size=h_q.shape)
        if sigma_J > 0.0 and np.any(active):
            J_q = J_q.copy()
            J_q[active] += gen.normal(0.0, sigma_J, size=int(np.sum(active)))

    J_sym = J_q + J_q.T
    np.fill_diagonal(J_sym, 0.0)
    return h_q, J_sym, scale


def _upper_nonzero_abs(J: np.ndarray, tol: float = 1e-12) -> np.ndarray:
    arr = np.asarray(J, dtype=np.float64)
    vals = np.abs(arr[np.triu_indices(arr.shape[0], k=1)])
    return vals[vals > tol]


def compute_dynamic_range(
    h: np.ndarray,
    J: np.ndarray,
    J_obj: np.ndarray | None = None,
    levels: int = 20,
    tol: float = 1e-12,
) -> dict[str, float]:
    """Hardware scale M_max, signal dynamic range DR_sig, and L-level objective erasure
    fraction eps_erase [Eq. (3)].
    """
    h_arr = np.asarray(h, dtype=np.float64)
    J_arr = np.asarray(J, dtype=np.float64)
    h_nz = np.abs(h_arr[np.abs(h_arr) > tol])
    J_nz = _upper_nonzero_abs(J_arr, tol=tol)
    all_nz = np.concatenate([h_nz, J_nz]) if (h_nz.size or J_nz.size) else np.empty(0, dtype=np.float64)

    if all_nz.size == 0:
        return {
            "M_max": 0.0,
            "dr_raw": 1.0,
            "dr_eff_med": 1.0,
            "dr_signal": 1.0,
            "dr_qL": 1.0,
            "obj_erasure_frac": 0.0,
        }

    m_max = float(np.max(all_nz))
    dr_raw = float(m_max / np.min(all_nz))
    dr_eff_med = float(m_max / np.median(all_nz))

    J_ref = J_arr if J_obj is None else np.asarray(J_obj, dtype=np.float64)
    J_obj_nz = _upper_nonzero_abs(J_ref, tol=tol)
    if J_obj_nz.size > 0:
        dr_signal = float(m_max / np.median(J_obj_nz))
        erasure = float(np.mean(np.round((J_obj_nz / m_max) * levels) == 0.0))
    else:
        dr_signal = dr_eff_med
        erasure = 0.0

    h_q, J_q, _ = quantize_ising_active(h_arr, J_arr, levels=levels, sigma_h=0.0, sigma_J=0.0, tol=tol)
    q_nz = np.concatenate([np.abs(h_q[np.abs(h_q) > tol]), _upper_nonzero_abs(J_q, tol=tol)])
    dr_qL = float(np.max(q_nz) / np.min(q_nz)) if q_nz.size > 0 else 1.0

    return {
        "M_max": m_max,
        "dr_raw": dr_raw,
        "dr_eff_med": dr_eff_med,
        "dr_signal": dr_signal,
        "dr_qL": dr_qL,
        "obj_erasure_frac": erasure,
    }


def encoding_penalty_sensitivity(encoding: str, K: int) -> tuple[float, float, int]:
    """Ising penalty sensitivity kappa_enc, saturation ceiling alpha_max = 1 / kappa_enc,
    and incident penalty degree d_pen (SM Sec. S1.2, Eqs. (S4)-(S6)).

    - One-hot (K >= 3): kappa_OH(K) = (K - 2) / 2, alpha_max^OH(K) = 2 / (K - 2), d_pen = K - 1.
    - Domain-wall (K >= 3): kappa_DW(K) = 1 / 4, alpha_max^DW(K) = 4.0, d_pen = min(2, K - 2).
    - Surjective (C_p = 0): kappa_surj = 0, alpha_max^surj = +inf, d_pen = 0.
    """
    if encoding == "OH":
        kappa = max(0.5 * (K - 2), 0.5)
        return float(kappa), float(1.0 / kappa), int(K - 1)
    if encoding == "DW":
        return 0.25, 4.0, int(min(2, max(1, K - 2)))
    if encoding == "SURJ":
        return 0.0, float("inf"), 0
    raise ValueError(f"Unknown encoding: {encoding!r}")


def encode_one_hot(
    inst: PricingInstance,
    penalty_mode: str = "centered_1flip",
    safety: float = 1.05,
    levels: int = 20,
) -> EncodedIsing:
    """One-hot compilation on MK qubits with clique penalty C_OH (sum_k z_{i,k} - 1)^2
    (Sec. II.B, SM Eq. (S4)).
    """
    M, K = inst.M, inst.K
    n = M * K
    ell = -inst.pi.astype(np.float64, copy=True)
    offset = 0.0
    use_center = penalty_mode != "raw_1flip"

    U_blocks: dict[tuple[int, int], np.ndarray] = {}
    for (i, j), W_ij in inst.W.items():
        U_ij = -W_ij.astype(np.float64, copy=True)
        if use_center:
            mu = 0.5 * (float(np.max(U_ij)) + float(np.min(U_ij)))
            U_ij = U_ij - mu
            offset += mu
        U_blocks[(i, j)] = U_ij

    def get_U(i: int, j: int) -> np.ndarray:
        return U_blocks[(i, j)] if i < j else U_blocks[(j, i)].T

    # Single-flip feasibility bounds A_i, B_i and optimal local gauge shift c_i^* = (A_i - B_i) / 2.
    A = np.zeros(M, dtype=np.float64)
    B = np.zeros(M, dtype=np.float64)
    for i in range(M):
        nbrs = inst.neighbors(i)
        rem = np.zeros(K, dtype=np.float64)
        add = np.zeros(K, dtype=np.float64)
        for k in range(K):
            s_pos = sum(float(np.max(get_U(i, j)[k, :])) for j in nbrs)
            s_neg = sum(float(np.max(-get_U(i, j)[k, :])) for j in nbrs)
            rem[k] = ell[i, k] + s_pos
            add[k] = -ell[i, k] + s_neg
        A[i] = float(np.max(rem))
        B[i] = float(np.max(add))

    if use_center:
        c_shift = 0.5 * (A - B)
        ell -= c_shift[:, None]
        offset += float(np.sum(c_shift))
        c_min_1flip = max(float(np.max(0.5 * (A + B))), 0.0)
    else:
        c_min_1flip = max(float(np.max(np.maximum(A, B))), 0.0)

    c_glob = np.zeros(M, dtype=np.float64)
    for i in range(M):
        pair_sum = sum(float(np.max(np.abs(get_U(i, j)))) for j in inst.neighbors(i))
        c_glob[i] = float(np.max(np.abs(ell[i, :]))) + 1.5 * pair_sum
    c_min_glob = max(float(np.max(c_glob)), 0.0)

    if penalty_mode == "no_penalty":
        C_oh = 0.0
    elif penalty_mode in ("raw_1flip", "centered_1flip"):
        C_oh = safety * c_min_1flip
    elif penalty_mode == "centered_glob":
        C_oh = safety * c_min_glob
    else:
        raise ValueError(f"Unknown penalty_mode: {penalty_mode!r}")

    Q_obj = np.zeros((n, n), dtype=np.float64)
    for i in range(M):
        for k in range(K):
            Q_obj[i * K + k, i * K + k] += ell[i, k]
    for (i, j), U_ij in U_blocks.items():
        Q_obj[i * K : (i + 1) * K, j * K : (j + 1) * K] += U_ij

    _, J_obj, _ = qubo_to_ising(Q_obj, offset)
    Q = Q_obj.copy()
    if C_oh > 0.0:
        offset += C_oh * M
        for i in range(M):
            for k in range(K):
                Q[i * K + k, i * K + k] -= C_oh
            for a in range(K):
                for b in range(a + 1, K):
                    Q[i * K + a, i * K + b] += 2.0 * C_oh

    Q = symmetrize_upper_qubo(Q)
    h, J, ising_off = qubo_to_ising(Q, offset)
    dr = compute_dynamic_range(h, J, J_obj=J_obj, levels=levels)

    def is_feasible(x: np.ndarray) -> bool:
        mat = np.asarray(x, dtype=np.int64).reshape(M, K)
        return bool(np.all(np.sum(mat, axis=1) == 1))

    def decode(x: np.ndarray) -> np.ndarray | None:
        mat = np.asarray(x, dtype=np.int64).reshape(M, K)
        if not np.all(np.sum(mat, axis=1) == 1):
            return None
        return np.argmax(mat, axis=1).astype(np.int64)

    def encode_tiers(k_vec: Sequence[int]) -> np.ndarray:
        x = np.zeros(n, dtype=np.int64)
        for i, k in enumerate(k_vec):
            x[i * K + int(k)] = 1
        return x

    return EncodedIsing(
        name=f"oh_{penalty_mode}",
        M=M,
        K=K,
        n_qubits=n,
        Q=Q,
        offset=float(offset),
        h=h,
        J=J,
        ising_offset=ising_off,
        penalty=float(C_oh),
        c_min_1flip=c_min_1flip,
        c_min_glob=c_min_glob,
        dr_metrics=dr,
        walsh_audit=None,
        decode=decode,
        is_feasible=is_feasible,
        encode_tiers=encode_tiers,
    )


def encode_domain_wall(
    inst: PricingInstance,
    penalty_mode: str = "1flip",
    safety: float = 1.05,
    levels: int = 20,
) -> EncodedIsing:
    """Zero-based domain-wall compilation on M(K - 1) qubits with z_{i,k} = u_{i,k-1} - u_{i,k}
    and monotonicity chain penalty C_DW sum_{r=0}^{K-3} (1 - u_{i,r}) u_{i,r+1}
    (Sec. II.B, SM Eq. (S6)).
    """
    M, K = inst.M, inst.K
    d_w = K - 1
    n = M * d_w
    ell = -inst.pi.astype(np.float64, copy=True)

    # Linear indicator map z_i = e_0 + A u_i with virtual boundaries u_{i,-1} = 1, u_{i,K-1} = 0.
    e0 = np.zeros(K, dtype=np.float64)
    e0[0] = 1.0
    A_mat = np.zeros((K, d_w), dtype=np.float64)
    for r in range(d_w):
        A_mat[r, r] = -1.0
        A_mat[r + 1, r] = 1.0

    c_1flip_vals: list[float] = []
    for i in range(M):
        nbrs = inst.neighbors(i)
        for r in range(1, K):
            d_ell = ell[i, r] - ell[i, r - 1]
            for sgn in (-1.0, 1.0):
                val = sgn * d_ell
                for j in nbrs:
                    U_ij = inst.pair_energy_block(i, j)
                    val += float(np.max(sgn * (U_ij[r, :] - U_ij[r - 1, :])))
                c_1flip_vals.append(val)
    c_min_1flip = max(max(c_1flip_vals) if c_1flip_vals else 0.0, 0.0)

    v_max = (K - 1) // 2
    c_glob_vals: list[float] = []
    for i in range(M):
        span_l = float(np.max(ell[i, :]) - np.min(ell[i, :]))
        span_u = sum(
            float(np.max(inst.pair_energy_block(i, j)) - np.min(inst.pair_energy_block(i, j)))
            for j in inst.neighbors(i)
        )
        c_glob_vals.append(span_l + (1.0 + v_max) * span_u)
    c_min_glob = max(max(c_glob_vals) if c_glob_vals else 0.0, 0.0)

    if penalty_mode == "no_penalty":
        C_dw = 0.0
    elif penalty_mode == "1flip":
        C_dw = safety * c_min_1flip
    elif penalty_mode == "glob":
        C_dw = safety * c_min_glob
    else:
        raise ValueError(f"Unknown penalty_mode: {penalty_mode!r}")

    Q_obj = np.zeros((n, n), dtype=np.float64)
    offset = float(np.sum(ell[:, 0]))
    for i in range(M):
        lin_i = A_mat.T @ ell[i, :]
        for j in inst.neighbors(i):
            lin_i = lin_i + A_mat.T @ (inst.pair_energy_block(i, j) @ e0)
        for r in range(d_w):
            Q_obj[i * d_w + r, i * d_w + r] += lin_i[r]

    for (i, j), W_ij in inst.W.items():
        U_ij = -W_ij
        offset += float(U_ij[0, 0])
        Q_obj[i * d_w : (i + 1) * d_w, j * d_w : (j + 1) * d_w] += A_mat.T @ U_ij @ A_mat

    _, J_obj, _ = qubo_to_ising(Q_obj, offset)
    Q = Q_obj.copy()
    if C_dw > 0.0 and d_w >= 2:
        for i in range(M):
            for r in range(d_w - 1):
                p = i * d_w + r
                q = p + 1
                Q[q, q] += C_dw
                Q[p, q] -= C_dw

    Q = symmetrize_upper_qubo(Q)
    h, J, ising_off = qubo_to_ising(Q, offset)
    dr = compute_dynamic_range(h, J, J_obj=J_obj, levels=levels)

    def is_feasible(x: np.ndarray) -> bool:
        u = np.asarray(x, dtype=np.int64).reshape(M, d_w)
        return True if d_w <= 1 else bool(np.all(u[:, :-1] >= u[:, 1:]))

    def decode(x: np.ndarray) -> np.ndarray | None:
        u = np.asarray(x, dtype=np.int64).reshape(M, d_w)
        if d_w > 1 and not np.all(u[:, :-1] >= u[:, 1:]):
            return None
        return np.sum(u, axis=1).astype(np.int64)

    def encode_tiers(k_vec: Sequence[int]) -> np.ndarray:
        u = np.zeros((M, d_w), dtype=np.int64)
        for i, k in enumerate(k_vec):
            if int(k) > 0:
                u[i, : int(k)] = 1
        return u.reshape(-1)

    return EncodedIsing(
        name=f"dw_{penalty_mode}",
        M=M,
        K=K,
        n_qubits=n,
        Q=Q,
        offset=float(offset),
        h=h,
        J=J,
        ising_offset=ising_off,
        penalty=float(C_dw),
        c_min_1flip=c_min_1flip,
        c_min_glob=c_min_glob,
        dr_metrics=dr,
        walsh_audit=None,
        decode=decode,
        is_feasible=is_feasible,
        encode_tiers=encode_tiers,
    )


def spin_count(K: int) -> int:
    """Minimum spin count r = ceil(log_2 K) for K price tiers (Sec. III.A)."""
    if K < 2:
        raise ValueError(f"K must be >= 2, got {K}")
    return int(math.ceil(math.log2(K)))


def walsh_basis(r: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Orthonormal Walsh-Hadamard basis on {-1, +1}^r (N = 2^r states) [Eq. (4)].

    Returns (bits, spins, B, degrees) where B[a, S] = chi_S(s(a)), B^T B = 2^r I,
    and degrees[S] = |S|.
    """
    if r in _WALSH_CACHE:
        return _WALSH_CACHE[r]
    N = 1 << r
    idx = np.arange(N, dtype=np.int64)
    bits = np.column_stack([(idx >> (r - 1 - q)) & 1 for q in range(r)])
    spins = 2.0 * bits.astype(np.float64) - 1.0

    B = np.ones((N, N), dtype=np.float64)
    degrees = np.zeros(N, dtype=np.int64)
    for mask in range(N):
        deg = 0
        col = np.ones(N, dtype=np.float64)
        for q in range(r):
            if (mask >> q) & 1:
                col *= spins[:, q]
                deg += 1
        B[:, mask] = col
        degrees[mask] = deg

    _WALSH_CACHE[r] = (bits, spins, B, degrees)
    return bits, spins, B, degrees


def fwht_normalized(x: np.ndarray) -> np.ndarray:
    """Normalized Fast Walsh-Hadamard Transform f_hat(S) = 2^{-r} sum_s f(s) chi_S(s) [Eq. (4)]
    under MSB-first indexing s_a = 2 b_a - 1 = -(-1)^{b_a}, where bitmask bit (r - 1 - a)
    indexes spin a.
    """
    arr = np.asarray(x, dtype=np.float64).copy()
    N = arr.shape[0]
    if N == 0 or (N & (N - 1)) != 0:
        raise ValueError(f"FWHT requires power-of-2 length, got {N}")
    step = 1
    while step < N:
        arr = arr.reshape(-1, 2, step)
        u = arr[:, 0, :].copy()
        v = arr[:, 1, :].copy()
        arr[:, 0, :] = u + v
        arr[:, 1, :] = u - v
        arr = arr.reshape(N)
        step <<= 1
    pop = np.array([m.bit_count() for m in range(N)], dtype=np.int64)
    signs = np.where((pop & 1) == 1, -1.0, 1.0)
    return (arr * signs) / float(N)


def fwht_2d_normalized(mat: np.ndarray) -> np.ndarray:
    """Two-block normalized Walsh-Hadamard transform on (2^r, 2^r) pairwise tensor [Eq. (4)]."""
    N = mat.shape[0]
    out = np.asarray(mat, dtype=np.float64).copy()
    for i in range(N):
        out[i, :] = fwht_normalized(out[i, :])
    for j in range(N):
        out[:, j] = fwht_normalized(out[:, j])
    return out


def _ifwht_from_coeffs(coeffs: np.ndarray) -> np.ndarray:
    """Inverse Walsh-Hadamard reconstruction f(s) = sum_S f_hat(S) chi_S(s)."""
    N = coeffs.shape[0]
    pop = np.array([m.bit_count() for m in range(N)], dtype=np.int64)
    signs = np.where((pop & 1) == 1, -1.0, 1.0)
    arr = np.asarray(coeffs, dtype=np.float64) * signs
    step = 1
    while step < N:
        arr = arr.reshape(-1, 2, step)
        u = arr[:, 0, :].copy()
        v = arr[:, 1, :].copy()
        arr[:, 0, :] = u + v
        arr[:, 1, :] = u - v
        arr = arr.reshape(N)
        step <<= 1
    return arr


def walsh_ising_projection(
    inst: PricingInstance,
    codebook: Sequence[int],
) -> tuple[np.ndarray, np.ndarray, float, WalshSpectrumAudit]:
    """Exact degree-<=2 Walsh-Hadamard Ising projection (h, J, E_0) and spectral norm
    ||Pi_hat^{(>=3)}||_1 [Eqs. (4)-(5)] for any surjective codebook phi: {-1,+1}^r ->> {0..K-1}.
    """
    cmap = np.asarray(codebook, dtype=np.int64).ravel()
    N = len(cmap)
    if N < 2 or (N & (N - 1)) != 0:
        raise ValueError(f"Codebook length must be 2^r, got {N}")
    r = int(round(math.log2(N)))
    if int(np.min(cmap)) < 0 or int(np.max(cmap)) >= inst.K or len(set(cmap.tolist())) != inst.K:
        raise ValueError(f"Codebook must be surjective onto {{0..{inst.K - 1}}}")

    pop = np.array([m.bit_count() for m in range(N)], dtype=np.int64)
    keep1 = pop <= 2
    deg_sum = pop[:, None] + pop[None, :]
    keep2 = deg_sum <= 2
    d3_mask = deg_sum == 3
    d4_mask = deg_sum == 4
    dge5_mask = deg_sum >= 5

    def mask_to_spin(m: int) -> int:
        return (r - 1) - (m.bit_length() - 1)

    deg1_bits = [(m, mask_to_spin(m)) for m in range(N) if pop[m] == 1]
    deg2_pairs: list[tuple[int, int, int]] = []
    for m in range(N):
        if pop[m] == 2:
            qs = sorted(mask_to_spin(1 << b) for b in range(r) if (m >> b) & 1)
            deg2_pairs.append((m, qs[0], qs[1]))

    M = inst.M
    n = r * M
    h = np.zeros(n, dtype=np.float64)
    J = np.zeros((n, n), dtype=np.float64)
    ising_offset = 0.0

    pi_ge3_l1 = 0.0
    eps_block = 0.0
    for i in range(M):
        ell_i = -inst.pi[i, cmap]
        fh = fwht_normalized(ell_i)
        ising_offset += float(fh[0])
        base = r * i
        for m, q in deg1_bits:
            h[base + q] += float(fh[m])
        for m, q1, q2 in deg2_pairs:
            J[base + q1, base + q2] += float(fh[m])
        if np.any(~keep1):
            pi_ge3_l1 += float(np.sum(np.abs(fh[~keep1])))
            ell_quad = _ifwht_from_coeffs(np.where(keep1, fh, 0.0))
            eps_block += float(np.max(np.abs(ell_i - ell_quad)))

    W3_l1 = 0.0
    W4_l1 = 0.0
    W_ge5_l1 = 0.0
    for (i, j), W_ij in inst.W.items():
        U_ij = -W_ij[np.ix_(cmap, cmap)]
        chat = fwht_2d_normalized(U_ij)
        ising_offset += float(chat[0, 0])
        bi, bj = r * i, r * j
        for m, q in deg1_bits:
            h[bi + q] += float(chat[m, 0])
            h[bj + q] += float(chat[0, m])
        for m, q1, q2 in deg2_pairs:
            J[bi + q1, bi + q2] += float(chat[m, 0])
            J[bj + q1, bj + q2] += float(chat[0, m])
        for m1, q1 in deg1_bits:
            for m2, q2 in deg1_bits:
                J[bi + q1, bj + q2] += float(chat[m1, m2])

        W3_l1 += float(np.sum(np.abs(chat[d3_mask])))
        W4_l1 += float(np.sum(np.abs(chat[d4_mask])))
        W_ge5_l1 += float(np.sum(np.abs(chat[dge5_mask])))

        chat_keep = np.where(keep2, chat, 0.0)
        recon = np.empty_like(chat_keep)
        for row in range(N):
            recon[row, :] = _ifwht_from_coeffs(chat_keep[row, :])
        for col in range(N):
            recon[:, col] = _ifwht_from_coeffs(recon[:, col])
        eps_block += float(np.max(np.abs(U_ij - recon)))

    J = np.triu(J, k=1)
    W_ge3_l1 = W3_l1 + W4_l1 + W_ge5_l1
    audit = WalshSpectrumAudit(
        r=r,
        K=inst.K,
        M=M,
        codebook=cmap.copy(),
        pi_ge3_l1=pi_ge3_l1,
        W3_l1=W3_l1,
        W4_l1=W4_l1,
        W_ge5_l1=W_ge5_l1,
        W_ge3_l1=W_ge3_l1,
        total_ge3_l1=pi_ge3_l1 + W_ge3_l1,
        eps_block=eps_block,
    )
    return h, J, ising_offset, audit


def encode_surjective(
    inst: PricingInstance,
    codebook: Sequence[int],
    name: str = "surj",
    levels: int = 20,
) -> EncodedIsing:
    """Penalty-free (C_p = 0) Ising compilation on M ceil(log_2 K) qubits via Eq. (4)."""
    h, J, ising_off, audit = walsh_ising_projection(inst, codebook)
    Q, offset = ising_to_qubo(h, J, ising_off)
    dr = compute_dynamic_range(h, J, J_obj=J, levels=levels)
    r = audit.r
    M = inst.M
    cmap = audit.codebook.copy()
    powers = 1 << np.arange(r - 1, -1, -1, dtype=np.int64)

    idx = np.arange(1 << r, dtype=np.int64)
    bits = np.column_stack([(idx >> (r - 1 - a)) & 1 for a in range(r)])
    tier_to_bits = np.zeros((inst.K, r), dtype=np.int64)
    for k in range(inst.K):
        tier_to_bits[k] = bits[int(np.where(cmap == k)[0][0])]

    def is_feasible(x: np.ndarray) -> bool:
        return True

    def decode(x: np.ndarray) -> np.ndarray:
        b = np.asarray(x, dtype=np.int64).reshape(M, r)
        return cmap[b @ powers].astype(np.int64)

    def encode_tiers(k_vec: Sequence[int]) -> np.ndarray:
        return np.array([tier_to_bits[int(k)] for k in k_vec], dtype=np.int64).reshape(-1)

    return EncodedIsing(
        name=name,
        M=M,
        K=inst.K,
        n_qubits=r * M,
        Q=Q,
        offset=offset,
        h=h,
        J=J,
        ising_offset=ising_off,
        penalty=0.0,
        c_min_1flip=0.0,
        c_min_glob=0.0,
        dr_metrics=dr,
        walsh_audit=audit,
        decode=decode,
        is_feasible=is_feasible,
        encode_tiers=encode_tiers,
    )


def construct_tight_walsh_instance(
    c3: float = 0.0,
    c4: float = 2.0,
    delta: float = 1e-4,
) -> PricingInstance:
    """Constructive M=2, K=4 instance proving tightness of the factor 2 in Eq. (5)
    (SM Sec. S1.1, Eqs. (S2)-(S3)).

    W_12(s_1, s_2) = c_3 s_{1,0} s_{1,1} s_{2,0} + c_4 s_{1,0} s_{1,1} s_{2,0} s_{2,1}
    yields Pi(k*) - Pi(k*_quad) = 2(c_3 + c_4) - delta = 2 ||Pi_hat^{(>=3)}||_1 - delta.
    """
    if c3 < 0.0 or c4 < 0.0 or (c3 + c4) <= 0.0:
        raise ValueError("Require c3 >= 0, c4 >= 0, c3 + c4 > 0")
    _, _, B, _ = walsh_basis(2)
    W01 = c3 * np.outer(B[:, 3], B[:, 1]) + c4 * np.outer(B[:, 3], B[:, 3])
    pi = np.full((2, 4), -10.0 * (c3 + c4), dtype=np.float64)
    pi[0, 2] = delta
    pi[0, 3] = 0.0
    pi[1, 3] = 0.0
    return PricingInstance(
        M=2,
        K=4,
        discounts=np.array([0.0, 0.10, 0.20, 0.30], dtype=np.float64),
        pi=pi,
        W={(0, 1): W01},
        is_bilinear=False,
        meta={"c3": c3, "c4": c4, "delta": delta},
    )


def verify_walsh_bound_exact(
    inst: PricingInstance,
    codebook: Sequence[int],
) -> dict[str, Any]:
    """Exhaustive 2^{rM}-state evaluation of the quadratic truncation inequality [Eq. (5)]."""
    cmap = np.asarray(codebook, dtype=np.int64)
    enc = encode_surjective(inst, cmap)
    audit = enc.walsh_audit
    assert audit is not None
    r, M = audit.r, inst.M
    n = r * M
    if n > 16:
        raise ValueError(f"Exact enumeration requires r * M <= 16, got {n}")

    n_states = 1 << n
    ints = np.arange(n_states, dtype=np.uint32)
    X = ((ints[:, None] >> np.arange(n, dtype=np.uint32)[None, :]) & 1).astype(np.int64)
    powers = 1 << np.arange(r - 1, -1, -1, dtype=np.int64)
    tiers = cmap[np.einsum("smq,q->sm", X.reshape(n_states, M, r), powers)]

    true_pi = np.zeros(n_states, dtype=np.float64)
    for i in range(M):
        true_pi += inst.pi[i, tiers[:, i]]
    for (i, j), block in inst.W.items():
        true_pi += block[tiers[:, i], tiers[:, j]]

    Xf = X.astype(np.float64)
    quad_pi = -(enc.offset + np.einsum("si,ij,sj->s", Xf, enc.Q, Xf))

    opt_profit = float(np.max(true_pi))
    max_quad = float(np.max(quad_pi))
    quad_opt_idx = np.where(quad_pi >= max_quad - 1e-11)[0]
    worst_quad_idx = int(quad_opt_idx[np.argmin(true_pi[quad_opt_idx])])
    quad_true_profit = float(true_pi[worst_quad_idx])
    profit_loss = max(0.0, opt_profit - quad_true_profit)
    bound_2_l1 = audit.truncation_bound

    return {
        "opt_profit": opt_profit,
        "quad_true_profit": quad_true_profit,
        "profit_loss": profit_loss,
        "total_ge3_l1": audit.total_ge3_l1,
        "bound_2_l1": bound_2_l1,
        "tightness_ratio": (profit_loss / bound_2_l1) if bound_2_l1 > 1e-12 else 0.0,
        "bound_holds": bool(profit_loss <= bound_2_l1 + 1e-9),
    }


def verify_k7_cubic_obstruction() -> dict[str, Any]:
    """Verify that prohibiting state (1, 1, 1) at K=7 requires cubic character s_0 s_1 s_2 / 8,
    leaving exact L_2 residual 1 / sqrt(8) on the 7-dimensional quadratic subspace (Sec. III.A).
    """
    _, _, B, degrees = walsh_basis(3)
    B_quad = B[:, degrees <= 2]
    e7 = np.zeros(8, dtype=np.float64)
    e7[7] = 1.0
    coef, _, _, _ = np.linalg.lstsq(B_quad, e7, rcond=None)
    residual_l2 = float(np.linalg.norm(B_quad @ coef - e7))
    orth_err = float(np.max(np.abs(B[:, 7] @ B_quad)))
    return {
        "quad_subspace_dim": int(B_quad.shape[1]),
        "rank_on_valid_7": int(np.linalg.matrix_rank(B_quad[:7, :])),
        "cubic_orthogonality_err": orth_err,
        "residual_l2": residual_l2,
        "analytic_residual_l2": 1.0 / math.sqrt(8.0),
    }


def surjective_weights(K: int) -> tuple[int, ...]:
    """Universal surjective weights w = (1, 2, ..., 2^{r-2}, K - 2^{r-1}) [Eq. (6)]."""
    r = spin_count(K)
    if K == (1 << r):
        return tuple(1 << a for a in range(r))
    return tuple([1 << a for a in range(r - 1)] + [K - (1 << (r - 1))])


def surj_lin_codebook(K: int, reverse: bool = False) -> np.ndarray:
    """Universal linear-surjective codebook phi_w(b) = sum_a w_a b_a [Eq. (6)] (Surj-Lin)."""
    r = spin_count(K)
    N = 1 << r
    w = np.asarray(surjective_weights(K), dtype=np.int64)
    idx = np.arange(N, dtype=np.int64)
    bits = np.column_stack([(idx >> (r - 1 - a)) & 1 for a in range(r)])
    cmap = bits @ w[::-1]
    if reverse:
        cmap = (K - 1) - cmap
    return cmap.astype(np.int64)


def surj_adj_codebook(K: int, dup_tier: str = "min") -> np.ndarray:
    """Adjacent-duplicate surjective codebook (C_p = 0) duplicating regular-price tier k=0
    (Surj-Adj, Table I) when dup_tier='min' or deepest tier k=K-1 when dup_tier='max'.
    """
    r = spin_count(K)
    N = 1 << r
    surplus = N - K
    if surplus == 0:
        return np.arange(K, dtype=np.int64)
    if dup_tier == "min":
        fixed = {
            3: [0, 0, 1, 2],
            5: [0, 0, 1, 1, 2, 2, 3, 4],
            6: [0, 0, 1, 1, 2, 3, 4, 5],
            7: [0, 0, 1, 2, 3, 4, 5, 6],
        }
        return np.asarray(fixed.get(K, [0] * (surplus + 1) + list(range(1, K))), dtype=np.int64)
    if dup_tier == "max":
        fixed = {
            3: [0, 1, 2, 2],
            5: [0, 1, 2, 2, 3, 3, 4, 4],
            6: [0, 1, 2, 3, 4, 4, 5, 5],
            7: [0, 1, 2, 3, 4, 5, 6, 6],
        }
        return np.asarray(fixed.get(K, list(range(K - 1)) + [K - 1] * (surplus + 1)), dtype=np.int64)
    raise ValueError(f"Unknown dup_tier: {dup_tier!r}")


def _monotone_surjective_dp(targets: np.ndarray, values: np.ndarray) -> np.ndarray:
    """Minimum-squared-error monotone surjection from N sorted affine values onto K tiers."""
    N, K = len(values), len(targets)
    inf = 1e30
    dp = np.full((N, K), inf, dtype=np.float64)
    prev = np.full((N, K), -1, dtype=np.int64)
    dp[0, 0] = (values[0] - targets[0]) ** 2
    for i in range(1, N):
        for k in range(min(i + 1, K)):
            err = (values[i] - targets[k]) ** 2
            best_c = dp[i - 1, k]
            best_p = k
            if k > 0 and dp[i - 1, k - 1] < best_c:
                best_c = dp[i - 1, k - 1]
                best_p = k - 1
            if best_c < inf * 0.5:
                dp[i, k] = best_c + err
                prev[i, k] = best_p
    assign = np.zeros(N, dtype=np.int64)
    k_cur = K - 1
    for i in range(N - 1, -1, -1):
        assign[i] = k_cur
        if i > 0:
            k_cur = int(prev[i, k_cur])
    return assign


def optimize_surjective_codebook(
    discounts: Sequence[float],
    inst: PricingInstance | None = None,
    max_local_iters: int = 40,
    seed: int = 0,
) -> dict[str, Any]:
    """Optimize a penalty-free surjective codebook (Surj-Opt) against ||Pi_hat^{(>=3)}||_1
    on nonuniform price ladders (Sec. III.B, SM Sec. S3.1).
    """
    d = np.asarray(discounts, dtype=np.float64)
    K = len(d)
    r = spin_count(K)
    N = 1 << r
    pop = np.array([m.bit_count() for m in range(N)], dtype=np.int64)
    ge3_2d = ((pop[:, None] + pop[None, :]) >= 3).astype(np.float64)

    idx_arr = np.arange(N, dtype=np.int64)
    bits = np.column_stack([(idx_arr >> (r - 1 - a)) & 1 for a in range(r)]).astype(np.float64)

    def score_cb(cb: np.ndarray) -> float:
        if inst is not None:
            _, _, _, audit = walsh_ising_projection(inst, cb)
            return audit.total_ge3_l1
        dh = np.abs(fwht_normalized(d[cb]))
        return float(dh @ ge3_2d @ dh)

    candidates: list[tuple[str, np.ndarray]] = [
        ("surj_lin", surj_lin_codebook(K, reverse=False)),
        ("surj_lin_rev", surj_lin_codebook(K, reverse=True)),
    ]
    if K < N:
        surplus = N - K
        candidates.append(("surj_dup_low", np.array([0] * (surplus + 1) + list(range(1, K)), dtype=np.int64)))
        candidates.append(("surj_dup_high", np.array(list(range(K - 1)) + [K - 1] * (surplus + 1), dtype=np.int64)))
        candidates.append(("surj_adj_min", surj_adj_codebook(K, "min")))
        candidates.append(("surj_adj_max", surj_adj_codebook(K, "max")))

    rng = np.random.default_rng(int(seed))
    w_can = np.asarray(surjective_weights(K), dtype=np.float64)
    w_pool = [w_can / max(float(np.sum(w_can)), 1e-9)]
    for gamma in (0.55, 0.70, 0.85, 1.00, 1.20, 1.45, 1.75, 2.10):
        w_p = np.array([gamma ** a for a in range(r)], dtype=np.float64)
        w_pool.append(w_p / float(np.sum(w_p)))
    for _ in range(36):
        w_r = np.sort(rng.uniform(0.15, 1.0, size=r))
        w_pool.append(w_r / float(np.sum(w_r)))

    d_norm = (d - d[0]) / max(float(d[-1] - d[0]), 1e-12)
    for w_idx, w_vec in enumerate(w_pool):
        vals = bits @ w_vec[::-1]
        order = np.argsort(vals, kind="mergesort")
        vals_sorted = vals[order]
        cb_dp = np.zeros(N, dtype=np.int64)
        cb_dp[order] = _monotone_surjective_dp(d_norm, vals_sorted)
        candidates.append((f"affine_dp_{w_idx}", cb_dp))
        cb_dp_r = np.zeros(N, dtype=np.int64)
        cb_dp_r[order] = (K - 1) - _monotone_surjective_dp(1.0 - d_norm[::-1], vals_sorted)
        candidates.append((f"affine_dp_rev_{w_idx}", cb_dp_r))

    seen: set[tuple[int, ...]] = set()
    scored: list[tuple[float, str, np.ndarray]] = []
    for name, cb in candidates:
        key = tuple(cb.tolist())
        if key not in seen and len(set(key)) == K:
            seen.add(key)
            scored.append((score_cb(cb), name, cb.copy()))
    scored.sort(key=lambda z: z[0])

    best_score, best_name, best_cb = scored[0]
    for init_score, init_name, init_cb in scored[:3]:
        cur_cb = init_cb.copy()
        cur_sc = init_score
        counts = np.bincount(cur_cb, minlength=K)
        for _ in range(max_local_iters):
            improved = False
            if K < N:
                for b_idx in range(N):
                    old_k = int(cur_cb[b_idx])
                    if counts[old_k] <= 1:
                        continue
                    for new_k in range(K):
                        if new_k == old_k:
                            continue
                        cur_cb[b_idx] = new_k
                        sc = score_cb(cur_cb)
                        if sc < cur_sc - 1e-12:
                            counts[old_k] -= 1
                            counts[new_k] += 1
                            cur_sc = sc
                            improved = True
                            old_k = new_k
                        else:
                            cur_cb[b_idx] = old_k
            if N <= 16:
                for a_idx in range(N):
                    for b_idx in range(a_idx + 1, N):
                        if cur_cb[a_idx] == cur_cb[b_idx]:
                            continue
                        cur_cb[a_idx], cur_cb[b_idx] = cur_cb[b_idx], cur_cb[a_idx]
                        sc = score_cb(cur_cb)
                        if sc < cur_sc - 1e-12:
                            cur_sc = sc
                            improved = True
                        else:
                            cur_cb[a_idx], cur_cb[b_idx] = cur_cb[b_idx], cur_cb[a_idx]
            if not improved:
                break
        if cur_sc < best_score - 1e-12:
            best_score = cur_sc
            best_name = f"{init_name}_local"
            best_cb = cur_cb.copy()

    cb_can = surj_lin_codebook(K)
    score_can = score_cb(cb_can)
    return {
        "K": int(K),
        "r": int(r),
        "canonical_codebook": cb_can,
        "optimal_codebook": best_cb,
        "optimal_name": best_name,
        "score_canonical": float(score_can),
        "score_optimal": float(best_score),
        "reduction_factor": float(score_can / max(best_score, 1e-15)),
    }


def standard_binary_codebook(r: int) -> np.ndarray:
    """Standard binary codebook phi(a) = a for K = 2^r."""
    return np.arange(1 << r, dtype=np.int64)


def standard_gray_codebook(r: int) -> np.ndarray:
    """Reflected Gray codebook mapping spin index g = k ^ (k >> 1) to tier k."""
    N = 1 << r
    cmap = np.zeros(N, dtype=np.int64)
    for k in range(N):
        cmap[k ^ (k >> 1)] = k
    return cmap


def s8_cone2_codebook() -> np.ndarray:
    """Second monotone cone in S_8 / B_3 swapping tiers 3 and 4 (w_2 < w_0 + w_1; SM Sec. S3.1)."""
    return np.array([0, 1, 2, 4, 3, 5, 6, 7], dtype=np.int64)


def enumerate_s4_quotient() -> list[tuple[str, np.ndarray]]:
    """Three hyperoctahedral quotient classes of S_4 / B_2 (|B_2| = 8; SM Sec. S3.1)."""
    return [
        ("binary", np.array([0, 1, 2, 3], dtype=np.int64)),
        ("gray", np.array([0, 1, 3, 2], dtype=np.int64)),
        ("anti_gray", np.array([0, 2, 3, 1], dtype=np.int64)),
    ]


def enumerate_s8_quotient() -> np.ndarray:
    """All 840 canonical coset representatives of S_8 / B_3 (|S_8| / |B_3| = 40320 / 48)
    fixed by sigma(000) = 0 and sigma(001) < sigma(010) < sigma(100) (SM Sec. S3.1).
    """
    global _S8_QUOTIENT_CACHE
    if _S8_QUOTIENT_CACHE is not None:
        return _S8_QUOTIENT_CACHE
    reps = [(0,) + perm for perm in itertools.permutations(range(1, 8)) if perm[0] < perm[1] < perm[3]]
    arr = np.asarray(reps, dtype=np.int64)
    _S8_QUOTIENT_CACHE = arr
    return arr


def monotone_linear_cones(r: int, n_samples: int = 50_000, seed: int = 0) -> list[np.ndarray]:
    """Distinct monotone linear-order cones on {0, 1}^r induced by 0 < w_0 <= ... <= w_{r-1}
    (1 cone for r=2, 2 cones for r=3, 14 cones for r=4; SM Sec. S3.1).
    """
    if r == 2:
        return [standard_binary_codebook(2)]
    if r == 3:
        return [standard_binary_codebook(3), s8_cone2_codebook()]
    rng = np.random.default_rng(int(seed))
    bits, _, _, _ = walsh_basis(r)
    bits_lsb = bits[:, ::-1].astype(np.float64)
    cones: set[tuple[int, ...]] = set()
    for _ in range(n_samples):
        w = np.sort(rng.exponential(1.0, size=r))
        order = np.argsort(bits_lsb @ w, kind="mergesort")
        inv = np.empty_like(order)
        inv[order] = np.arange(1 << r)
        cones.add(tuple(int(v) for v in inv))
    return [np.asarray(c, dtype=np.int64) for c in sorted(cones)]


def search_optimal_permutation(
    inst: PricingInstance,
    seed: int = 0,
    max_local_swaps: int = 300,
) -> dict[str, Any]:
    """Minimize ||Pi_hat^{(>=3)}||_1 over S_K / B_r for K in {4, 8, 16} (SM Sec. S3.1)."""
    K = inst.K
    r = spin_count(K)
    if (1 << r) != K:
        raise ValueError(f"S_K / B_r search requires K = 2^r, got K={K}")

    if K == 4:
        best_cb = standard_binary_codebook(2)
        best_val = float("inf")
        rows = []
        for cname, cb in enumerate_s4_quotient():
            _, _, _, audit = walsh_ising_projection(inst, cb)
            rows.append({"name": cname, "codebook": cb.tolist(), "total_ge3_l1": audit.total_ge3_l1})
            if audit.total_ge3_l1 < best_val - 1e-12:
                best_val = audit.total_ge3_l1
                best_cb = cb.copy()
        return {"K": 4, "n_evaluated": 3, "best_codebook": best_cb, "best_ge3_l1": best_val, "classes": rows}

    if K == 8:
        classes = enumerate_s8_quotient()
        _, _, B, degrees = walsh_basis(3)
        ge3_pair = (degrees[:, None] + degrees[None, :]) >= 3
        pi_c7 = (1.0 / 8.0) * np.einsum("mca,a->mc", inst.pi[:, classes], B[:, 7])
        pi_ge3 = np.sum(np.abs(pi_c7), axis=0)

        if inst.is_bilinear and inst.Q_mat is not None:
            sum_q = float(np.sum(np.abs(np.triu(inst.Q_mat, k=1))))
            abs_dh = np.abs((1.0 / 8.0) * (inst.discounts[classes] @ B))
            W_ge3 = sum_q * np.einsum("ca,cb,ab->c", abs_dh, abs_dh, ge3_pair.astype(np.float64))
        else:
            edges = list(inst.W.values())
            W_stack = np.stack(edges, axis=0) if edges else np.zeros((0, 8, 8), dtype=np.float64)
            W_ge3 = np.zeros(len(classes), dtype=np.float64)
            if W_stack.shape[0] > 0:
                for c_idx, p in enumerate(classes):
                    Wp = W_stack[:, p, :][:, :, p]
                    chat = (1.0 / 64.0) * np.einsum("ai,eab,bj->eij", B, Wp, B)
                    W_ge3[c_idx] = float(np.sum(np.abs(chat[:, ge3_pair])))

        tot = pi_ge3 + W_ge3
        best_idx = int(np.argmin(tot))
        return {
            "K": 8,
            "n_evaluated": int(len(classes)),
            "best_codebook": classes[best_idx].copy(),
            "best_ge3_l1": float(tot[best_idx]),
        }

    # K = 16: multi-cone seeding in S_16 / B_4 followed by steepest-descent 2-swaps.
    _, _, B, degrees = walsh_basis(4)
    ge3_uni = degrees >= 3
    ge3_pair = (degrees[:, None] + degrees[None, :]) >= 3
    sum_q = (
        float(np.sum(np.abs(np.triu(inst.Q_mat, k=1))))
        if (inst.is_bilinear and inst.Q_mat is not None)
        else None
    )

    def fast_ge3(cb: np.ndarray) -> float:
        pi_c = (1.0 / 16.0) * (inst.pi[:, cb] @ B)
        val = float(np.sum(np.abs(pi_c[:, ge3_uni])))
        if sum_q is not None:
            dh = np.abs((1.0 / 16.0) * (inst.discounts[cb] @ B))
            val += sum_q * float(dh @ ge3_pair.astype(np.float64) @ dh)
        else:
            for W_ij in inst.W.values():
                chat = (1.0 / 256.0) * (B.T @ W_ij[np.ix_(cb, cb)] @ B)
                val += float(np.sum(np.abs(chat[ge3_pair])))
        return val

    cones = monotone_linear_cones(4, n_samples=15_000, seed=seed)
    seeds_list = [standard_binary_codebook(4), standard_gray_codebook(4)] + cones
    best_cb = standard_binary_codebook(4)
    best_val = fast_ge3(best_cb)
    n_eval = 0
    for scb in seeds_list:
        v = fast_ge3(scb)
        n_eval += 1
        if v < best_val - 1e-12:
            best_val = v
            best_cb = scb.copy()

    improved = True
    swaps = 0
    while improved and swaps < max_local_swaps:
        improved = False
        best_pair: tuple[int, int] | None = None
        cand_best = best_val
        for a in range(16):
            for b in range(a + 1, 16):
                cand = best_cb.copy()
                cand[a], cand[b] = cand[b], cand[a]
                v = fast_ge3(cand)
                n_eval += 1
                if v < cand_best - 1e-12:
                    cand_best = v
                    best_pair = (a, b)
        if best_pair is not None:
            a, b = best_pair
            best_cb[a], best_cb[b] = best_cb[b], best_cb[a]
            best_val = cand_best
            improved = True
            swaps += 1

    return {
        "K": 16,
        "n_evaluated": n_eval,
        "n_cones": len(cones),
        "best_codebook": best_cb,
        "best_ge3_l1": float(best_val),
    }


def generate_bilinear_pricing_instance(
    M: int,
    K: int,
    discounts: Sequence[float] | None = None,
    density: float = 0.60,
    halo_frac: float = 0.40,
    cross_strength: float = 0.45,
    seed: int = 0,
) -> PricingInstance:
    """Synthetic mixed-sign bilinear pricing instance with W_{ij}(k, l) = Q_{ij} d_k d_l
    [Eq. (1)] and isoelastic own-price margins.
    """
    rng = np.random.default_rng(int(seed))
    d = (
        np.linspace(0.0, 0.30, K, dtype=np.float64)
        if discounts is None
        else np.asarray(discounts, dtype=np.float64)
    )
    p_reg = rng.uniform(2.5, 9.0, size=M)
    base_demand = rng.uniform(4.0, 12.0, size=M)
    max_d = float(np.max(d))
    hi_cost = min(0.62, max(0.35, 1.0 - max_d - 0.05))
    lo_cost = max(0.28, hi_cost - 0.14)
    cost = p_reg * rng.uniform(lo_cost, hi_cost, size=M)
    m_reg = p_reg - cost
    b0 = rng.uniform(1.4, 2.6, size=M)

    pi = np.zeros((M, K), dtype=np.float64)
    for i in range(M):
        for k in range(K):
            pi[i, k] = (p_reg[i] * (1.0 - d[k]) - cost[i]) * base_demand[i] * ((1.0 - d[k]) ** (-b0[i]))

    avg_own = float(np.mean(pi[:, 0]))
    avg_p = float(np.mean(p_reg))
    scale_beta = (
        cross_strength
        * avg_own
        / (max(1.0, (M - 1) * density) * (avg_p ** 2) * max(0.15, float(np.mean(d ** 2)) * 2.0))
    )

    beta = np.zeros((M, M), dtype=np.float64)
    for i in range(M):
        for j in range(i + 1, M):
            if rng.random() < density:
                sgn = -1.0 if rng.random() < halo_frac else 1.0
                beta[i, j] = sgn * rng.uniform(0.5, 1.5) * scale_beta
                beta[j, i] = sgn * rng.uniform(0.5, 1.5) * scale_beta

    Q_mat = np.zeros((M, M), dtype=np.float64)
    W: dict[tuple[int, int], np.ndarray] = {}
    dd = np.outer(d, d)
    for i in range(M):
        for j in range(i + 1, M):
            if beta[i, j] != 0.0 or beta[j, i] != 0.0:
                pi[j, :] += (-beta[i, j] * m_reg[i] * p_reg[j]) * d
                pi[i, :] += (-beta[j, i] * m_reg[j] * p_reg[i]) * d
                q_ij = (beta[i, j] + beta[j, i]) * p_reg[i] * p_reg[j]
                Q_mat[i, j] = Q_mat[j, i] = q_ij
                W[(i, j)] = q_ij * dd

    return PricingInstance(
        M=M,
        K=K,
        discounts=d,
        pi=pi,
        W=W,
        Q_mat=Q_mat,
        is_bilinear=True,
        meta={"density": density, "halo_frac": halo_frac, "cross_strength": cross_strength, "seed": int(seed)},
    )
