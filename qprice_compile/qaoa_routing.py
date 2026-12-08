"""Gate-model DW-XY QAOA, IBM Heavy-Hex routing, readout asymmetry, Richardson ZNE,
strictly fractional-LP warm-start, and counterdiabatic compilation
(Sec. VI, Figs. 7-9, Supplemental Material Secs. S1.4, S5, Table S4, Fig. S3).

Conventions:
  - Computational basis |b_{n-1} ... b_1 b_0> with LSB = qubit 0, Z_q|0> = +|0>,
    Z_q|1> = -|1>, so bit u_q = (1 - Z_q) / 2 and analog Ising spin s_q = 2 u_q - 1 = -Z_q
    (Sec. VI.A, SM Sec. S1.4).
  - Cost Hamiltonian in Pauli-Z form:
      H_C = E_0 I - sum_q h_q Z_q + sum_{p < q} J_{pq} Z_p Z_q.
  - Zero-indexed domain-wall register (u_0, ..., u_{K-2}) with virtual boundaries
    u_{-1} = 1 (Z_{-1} = -I) and u_{K-1} = 0 (Z_{K-1} = +I), spanning the K-state
    invariant subspace S_DW = span{|1^k 0^{K-1-k}> : 0 <= k <= K - 1} [Eq. (10)].
"""
from __future__ import annotations

from dataclasses import dataclass
import math
import time
from typing import Any, Mapping, Sequence

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp, minimize
from scipy.sparse import csc_matrix

from .encodings import (
    EncodedIsing,
    PricingInstance,
    compute_dynamic_range,
    encode_domain_wall,
    encode_surjective,
    eval_qubo,
    generate_bilinear_pricing_instance,
    qubo_to_ising,
    standard_binary_codebook,
    symmetrize_upper_qubo,
)

# Basis-gate opcodes for compiled Qiskit circuits in {cx, rz, sx, x}.
_OP_RZ = 0
_OP_SX = 1
_OP_X = 2
_OP_CX = 3

# 15 non-identity two-qubit Pauli pairs in {0:I, 1:X, 2:Y, 3:Z}^2 \ {(0, 0)}.
_PAULI_15: tuple[tuple[int, int], ...] = tuple(
    (a, b) for a in range(4) for b in range(4) if (a, b) != (0, 0)
)

_CNOT_INDEX_CACHE: dict[tuple[int, int, int], tuple[np.ndarray, np.ndarray]] = {}
_COUPLING_MAP_CACHE: dict[str, Any] = {}


def _det_seed(*ints: int) -> int:
    """Deterministic 31-bit integer seed mixing."""
    x = 0x9E3779B97F4A7C15
    for v in ints:
        x ^= int(v) + 0x9E3779B97F4A7C15 + ((x << 6) & 0xFFFFFFFFFFFFFFFF) + (x >> 2)
        x &= 0xFFFFFFFFFFFFFFFF
    return int(x % 2147483647)


# ---------------------------------------------------------------------------
# 1. Penalty-Free QAOA Encodings & Potts Instance Construction
# ---------------------------------------------------------------------------


def compute_ising_diagonal(h: np.ndarray, J: np.ndarray, ising_offset: float = 0.0) -> np.ndarray:
    """Exact 2^n diagonal spectrum of H_C = E_0 I - sum_q h_q Z_q + sum_{p<q} J_{pq} Z_p Z_q
    in LSB = qubit 0 computational basis ordering (s_q = 2 b_q - 1 = -Z_q).
    """
    h_arr = np.asarray(h, dtype=np.float64)
    J_up = np.triu(np.asarray(J, dtype=np.float64), k=1)
    n = len(h_arr)
    n_states = 1 << n
    ints = np.arange(n_states, dtype=np.uint32)
    bits = ((ints[:, None] >> np.arange(n, dtype=np.uint32)[None, :]) & 1).astype(np.float64)
    spins = 2.0 * bits - 1.0
    return ising_offset + spins @ h_arr + np.sum((spins @ J_up) * spins, axis=1)


def encode_domain_wall_no_penalty(inst: PricingInstance) -> EncodedIsing:
    """Penalty-free domain-wall compilation (C_DW = 0) for DW-XY QAOA (Sec. VI.A)."""
    return encode_domain_wall(inst, penalty_mode="no_penalty")


def encode_two_spin_binary(inst: PricingInstance) -> EncodedIsing:
    """Penalty-free two-spin binary compilation (K = 4, C_p = 0) with k = 2 b_0 + b_1 (Sec. III, VI)."""
    if inst.K != 4:
        raise ValueError(f"Two-spin binary encoding requires K = 4, got {inst.K}")
    return encode_surjective(inst, standard_binary_codebook(2), name="two_spin_binary")


def encode_one_hot_uncentered_no_penalty(inst: PricingInstance, levels: int = 20) -> EncodedIsing:
    """Uncentered penalty-free one-hot compilation (C_OH = 0) for Simplotope-XY QAOA (Sec. VI.A).

    Omits pairwise matrix centering so vanishing row/column-0 bilinear entries
    do not introduce spurious phase-separator CNOTs.
    """
    M, K = inst.M, inst.K
    n = M * K
    ell = -inst.pi.astype(np.float64, copy=True)
    Q = np.zeros((n, n), dtype=np.float64)
    for i in range(M):
        for k in range(K):
            Q[i * K + k, i * K + k] += ell[i, k]
    for (i, j), W_ij in inst.W.items():
        U_ij = -W_ij
        for a in range(K):
            for b in range(K):
                if abs(U_ij[a, b]) > 1e-15:
                    Q[i * K + a, j * K + b] += U_ij[a, b]

    Q = symmetrize_upper_qubo(Q)
    h, J, ising_off = qubo_to_ising(Q, 0.0)
    dr = compute_dynamic_range(h, J, J_obj=J, levels=levels)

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
        name="oh_uncentered_no_penalty",
        M=M,
        K=K,
        n_qubits=n,
        Q=Q,
        offset=0.0,
        h=h,
        J=J,
        ising_offset=ising_off,
        penalty=0.0,
        c_min_1flip=0.0,
        c_min_glob=0.0,
        dr_metrics=dr,
        walsh_audit=None,
        decode=decode,
        is_feasible=is_feasible,
        encode_tiers=encode_tiers,
    )


def generate_potts_pricing_instance(
    M: int,
    K: int = 4,
    density: float = 1.0,
    halo_frac: float = 0.75,
    cross_strength: float = 2.5,
    nonadd_weight: float = 1.2,
    seed: int = 0,
) -> PricingInstance:
    """Nonadditive Potts-type pricing instance adding P_{kl} = delta_{kl} same-tier
    clashes onto a mixed-sign bilinear base (Sec. VI.C, Fig. 9).
    """
    base = generate_bilinear_pricing_instance(
        M=M,
        K=K,
        density=density,
        halo_frac=halo_frac,
        cross_strength=cross_strength,
        seed=seed,
    )
    W_new: dict[tuple[int, int], np.ndarray] = {}
    eye_k = np.eye(K, dtype=np.float64)
    for (i, j), block in base.W.items():
        scale = max(float(np.max(np.abs(block))), 0.5)
        q_ij = float(base.Q_mat[i, j]) if base.Q_mat is not None else 1.0
        sgn = 1.0 if q_ij < 0.0 else -1.0
        W_new[(i, j)] = block + nonadd_weight * scale * sgn * eye_k

    return PricingInstance(
        M=M,
        K=K,
        discounts=base.discounts.copy(),
        pi=base.pi.copy(),
        W=W_new,
        Q_mat=None,
        is_bilinear=False,
        meta={**base.meta, "nonadd_type": "potts_clash", "nonadd_weight": float(nonadd_weight)},
    )


# ---------------------------------------------------------------------------
# 2. Elementary Statevector Gates (LSB = qubit 0) & 2q Depolarizing Channel
# ---------------------------------------------------------------------------


def apply_rx(psi: np.ndarray, n: int, q: int, theta: float) -> np.ndarray:
    """In-place R_X(theta) = exp(-i (theta / 2) X_q) on qubit q (LSB = 0)."""
    c = math.cos(0.5 * theta)
    s = -1j * math.sin(0.5 * theta)
    view = psi.reshape(-1, 2, 1 << q)
    a = view[:, 0, :].copy()
    b = view[:, 1, :].copy()
    view[:, 0, :] = c * a + s * b
    view[:, 1, :] = s * a + c * b
    return psi


def apply_ry(psi: np.ndarray, n: int, q: int, theta: float) -> np.ndarray:
    """In-place R_Y(theta) = exp(-i (theta / 2) Y_q) on qubit q (LSB = 0)."""
    c = math.cos(0.5 * theta)
    s = math.sin(0.5 * theta)
    view = psi.reshape(-1, 2, 1 << q)
    a = view[:, 0, :].copy()
    b = view[:, 1, :].copy()
    view[:, 0, :] = c * a - s * b
    view[:, 1, :] = s * a + c * b
    return psi


def apply_rz(psi: np.ndarray, n: int, q: int, theta: float) -> np.ndarray:
    """In-place R_Z(theta) = exp(-i (theta / 2) Z_q) on qubit q (LSB = 0)."""
    p0 = complex(math.cos(0.5 * theta), -math.sin(0.5 * theta))
    p1 = complex(math.cos(0.5 * theta), math.sin(0.5 * theta))
    view = psi.reshape(-1, 2, 1 << q)
    view[:, 0, :] *= p0
    view[:, 1, :] *= p1
    return psi


def apply_h(psi: np.ndarray, n: int, q: int) -> np.ndarray:
    """In-place Hadamard gate H on qubit q (LSB = 0)."""
    inv_s2 = 0.7071067811865475
    view = psi.reshape(-1, 2, 1 << q)
    a = view[:, 0, :].copy()
    b = view[:, 1, :].copy()
    view[:, 0, :] = inv_s2 * (a + b)
    view[:, 1, :] = inv_s2 * (a - b)
    return psi


def apply_x(psi: np.ndarray, n: int, q: int) -> np.ndarray:
    """In-place Pauli X on qubit q (LSB = 0)."""
    view = psi.reshape(-1, 2, 1 << q)
    tmp = view[:, 0, :].copy()
    view[:, 0, :] = view[:, 1, :]
    view[:, 1, :] = tmp
    return psi


def apply_y(psi: np.ndarray, n: int, q: int) -> np.ndarray:
    """In-place Pauli Y on qubit q (LSB = 0)."""
    view = psi.reshape(-1, 2, 1 << q)
    a = view[:, 0, :].copy()
    b = view[:, 1, :].copy()
    view[:, 0, :] = -1j * b
    view[:, 1, :] = 1j * a
    return psi


def apply_z(psi: np.ndarray, n: int, q: int) -> np.ndarray:
    """In-place Pauli Z on qubit q (LSB = 0)."""
    view = psi.reshape(-1, 2, 1 << q)
    view[:, 1, :] *= -1.0
    return psi


def apply_s(psi: np.ndarray, n: int, q: int) -> np.ndarray:
    """In-place phase gate S = diag(1, i) on qubit q (LSB = 0)."""
    psi.reshape(-1, 2, 1 << q)[:, 1, :] *= 1j
    return psi


def apply_sdg(psi: np.ndarray, n: int, q: int) -> np.ndarray:
    """In-place inverse phase gate S^dag = diag(1, -i) on qubit q (LSB = 0)."""
    psi.reshape(-1, 2, 1 << q)[:, 1, :] *= -1j
    return psi


def apply_sx(psi: np.ndarray, n: int, q: int) -> np.ndarray:
    """In-place sqrt(X) = 0.5 * [[1 + i, 1 - i], [1 - i, 1 + i]] on qubit q (LSB = 0)."""
    view = psi.reshape(-1, 2, 1 << q)
    a = view[:, 0, :].copy()
    b = view[:, 1, :].copy()
    c0 = 0.5 + 0.5j
    c1 = 0.5 - 0.5j
    view[:, 0, :] = c0 * a + c1 * b
    view[:, 1, :] = c1 * a + c0 * b
    return psi


def _apply_pauli(psi: np.ndarray, n: int, q: int, code: int) -> np.ndarray:
    if code == 0:
        return psi
    if code == 1:
        return apply_x(psi, n, q)
    if code == 2:
        return apply_y(psi, n, q)
    if code == 3:
        return apply_z(psi, n, q)
    raise ValueError(f"Invalid Pauli code: {code}")


def apply_2q_depolarizing(
    psi: np.ndarray,
    n: int,
    q1: int,
    q2: int,
    p_2q: float,
    rng: Any | None,
) -> np.ndarray:
    """Single trajectory step of the exact two-qubit depolarizing channel:
      E_{p}(rho) = (1 - p) rho + (p / 15) sum_{P in {I,X,Y,Z}^2 \\ {II}} P rho P.
    """
    if p_2q <= 0.0:
        return psi
    if rng is None:
        raise ValueError("rng must be provided when p_2q > 0")
    if rng.random() >= p_2q:
        return psi
    code = int(rng.integers(1, 16))
    p1, p2 = divmod(code, 4)
    _apply_pauli(psi, n, q1, p1)
    _apply_pauli(psi, n, q2, p2)
    return psi


def _get_cnot_indices(n: int, ctrl: int, targ: int) -> tuple[np.ndarray, np.ndarray]:
    key = (n, ctrl, targ)
    cached = _CNOT_INDEX_CACHE.get(key)
    if cached is not None:
        return cached
    ints = np.arange(1 << n, dtype=np.int32)
    mask_c = 1 << ctrl
    mask_t = 1 << targ
    idx0 = ints[((ints & mask_c) != 0) & ((ints & mask_t) == 0)]
    idx1 = idx0 | mask_t
    _CNOT_INDEX_CACHE[key] = (idx0, idx1)
    return idx0, idx1


def apply_cnot(
    psi: np.ndarray,
    n: int,
    ctrl: int,
    targ: int,
    p_2q: float = 0.0,
    rng: Any | None = None,
) -> np.ndarray:
    """In-place CNOT(ctrl -> targ) with optional two-qubit depolarizing noise p_2q."""
    idx0, idx1 = _get_cnot_indices(n, ctrl, targ)
    tmp = psi[idx0].copy()
    psi[idx0] = psi[idx1]
    psi[idx1] = tmp
    if p_2q > 0.0:
        apply_2q_depolarizing(psi, n, ctrl, targ, p_2q, rng)
    return psi


def apply_rzz_cnot(
    psi: np.ndarray,
    n: int,
    q1: int,
    q2: int,
    angle: float,
    p_2q: float = 0.0,
    rng: Any | None = None,
) -> np.ndarray:
    """Exact two-CNOT synthesis of exp(-i * angle * Z_{q1} Z_{q2})."""
    apply_cnot(psi, n, q1, q2, p_2q=p_2q, rng=rng)
    apply_rz(psi, n, q2, 2.0 * angle)
    apply_cnot(psi, n, q1, q2, p_2q=p_2q, rng=rng)
    return psi


def apply_xy_edge_cnot(
    psi: np.ndarray,
    n: int,
    q1: int,
    q2: int,
    beta: float,
    p_2q: float = 0.0,
    rng: Any | None = None,
) -> np.ndarray:
    """Exact two-CNOT Bell-basis synthesis of exp(-i (beta / 2) (X_{q1} X_{q2} + Y_{q1} Y_{q2}))."""
    hp = 0.5 * math.pi
    apply_rx(psi, n, q1, hp)
    apply_rx(psi, n, q2, hp)
    apply_cnot(psi, n, q1, q2, p_2q=p_2q, rng=rng)
    apply_h(psi, n, q1)
    apply_rz(psi, n, q1, beta)
    apply_rz(psi, n, q2, beta)
    apply_h(psi, n, q1)
    apply_cnot(psi, n, q1, q2, p_2q=p_2q, rng=rng)
    apply_rx(psi, n, q1, -hp)
    apply_rx(psi, n, q2, -hp)
    return psi


def apply_cd_yz_zy_edge_cnot(
    psi: np.ndarray,
    n: int,
    q1: int,
    q2: int,
    theta: float,
    p_2q: float = 0.0,
    rng: Any | None = None,
) -> np.ndarray:
    """Exact two-CNOT local-Clifford synthesis of exp(-i theta (Y_{q1} Z_{q2} + Z_{q1} Y_{q2}))
    (Sec. VI.C).
    """
    apply_sdg(psi, n, q1)
    apply_sdg(psi, n, q2)
    apply_h(psi, n, q2)
    apply_cnot(psi, n, q1, q2, p_2q=p_2q, rng=rng)
    apply_h(psi, n, q1)
    apply_rz(psi, n, q1, 2.0 * theta)
    apply_rz(psi, n, q2, 2.0 * theta)
    apply_h(psi, n, q1)
    apply_cnot(psi, n, q1, q2, p_2q=p_2q, rng=rng)
    apply_s(psi, n, q1)
    apply_h(psi, n, q2)
    apply_s(psi, n, q2)
    return psi


def apply_cd_yz_zy_edge_fast(
    psi: np.ndarray,
    n: int,
    q1: int,
    q2: int,
    theta: float,
) -> np.ndarray:
    """Closed-form noiseless exp(-i theta (Y_{q1} Z_{q2} + Z_{q1} Y_{q2})) using
    (Y_a Z_b + Z_a Y_b)^2 = 2 (I + X_a X_b).
    """
    a, b = (q1, q2) if q1 < q2 else (q2, q1)
    v = psi.reshape(1 << (n - 1 - b), 2, 1 << (b - a - 1), 2, 1 << a)
    c00 = v[:, 0, :, 0, :].copy()
    c01 = v[:, 0, :, 1, :].copy()
    c10 = v[:, 1, :, 0, :].copy()
    c11 = v[:, 1, :, 1, :].copy()

    c2 = math.cos(2.0 * theta)
    s2 = 0.5 * math.sin(2.0 * theta)
    u = 0.5 * (1.0 + c2)
    w = 0.5 * (c2 - 1.0)
    v[:, 0, :, 0, :] = u * c00 - s2 * (c01 + c10) + w * c11
    v[:, 0, :, 1, :] = s2 * (c00 + c11) + u * c01 + w * c10
    v[:, 1, :, 0, :] = s2 * (c00 + c11) + w * c01 + u * c10
    v[:, 1, :, 1, :] = w * c00 - s2 * (c01 + c10) + u * c11
    return psi


def apply_cry_target0_1cnot(
    psi: np.ndarray,
    n: int,
    ctrl: int,
    targ: int,
    theta: float,
    p_2q: float = 0.0,
    rng: Any | None = None,
) -> np.ndarray:
    """Single-CNOT controlled-R_Y(theta) on target initialized in |0> [SM Eq. (S18)]:
      U_prep = R_Y(alpha) CNOT_{ctrl, targ} R_Y(-alpha),  alpha = (theta - pi) / 2.
    """
    alpha = 0.5 * (theta - math.pi)
    apply_ry(psi, n, targ, -alpha)
    apply_cnot(psi, n, ctrl, targ, p_2q=p_2q, rng=rng)
    apply_ry(psi, n, targ, alpha)
    return psi


def apply_phase_separator_cnot(
    psi: np.ndarray,
    n: int,
    h: np.ndarray,
    J: np.ndarray,
    gamma_eff: float,
    p_2q: float = 0.0,
    rng: Any | None = None,
    zero_tol: float = 1e-12,
) -> np.ndarray:
    """Gate-level phase separator exp(-i gamma_eff H_C) with 2-CNOT R_ZZ gadgets."""
    for q in range(n):
        hq = float(h[q])
        if abs(hq) > zero_tol:
            apply_rz(psi, n, q, -2.0 * gamma_eff * hq)
    J_up = np.triu(J, k=1)
    for p in range(n):
        for q in range(p + 1, n):
            jpq = float(J_up[p, q])
            if abs(jpq) > zero_tol:
                apply_rzz_cnot(psi, n, p, q, gamma_eff * jpq, p_2q=p_2q, rng=rng)
    return psi


# ---------------------------------------------------------------------------
# 3. Encoding-Native DW-XY Mixer, State Preparation & Invariance (Eq. (10), SM S1.4)
# ---------------------------------------------------------------------------


def dw_valid_state_indices(K: int) -> list[int]:
    """Computational basis indices (LSB = qubit 0) of the K monotonic domain-wall
    states |k>_DW = |1^k 0^{K-1-k}> (0 <= k <= K - 1): index(k) = 2^k - 1.
    """
    return [(1 << k) - 1 for k in range(K)]


def build_dw_xy_generators(K: int) -> list[np.ndarray]:
    """Exact 2^{K-1} x 2^{K-1} bond generators M_r^{DW-XY} = (1/2)(I - Z_{r-1} Z_{r+1}) X_r
    for 0 <= r <= K - 2 with virtual boundaries Z_{-1} = -I and Z_{K-1} = +I [Eq. (10)].
    """
    d_w = K - 1
    I2 = np.eye(2, dtype=np.complex128)
    X2 = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.complex128)
    Z2 = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=np.complex128)

    def kron_lsb(ops: Sequence[np.ndarray]) -> np.ndarray:
        res = np.array([[1.0 + 0.0j]])
        for op in reversed(ops):
            res = np.kron(res, op)
        return res

    gens: list[np.ndarray] = []
    for r in range(d_w):
        if d_w == 1:
            gens.append(kron_lsb([X2]))
            continue
        ops_x = [X2 if q == r else I2 for q in range(d_w)]
        if r == 0:
            # Z_{-1} = -I => (1/2)(I - (-I) Z_1) X_0 = (1/2)(I + Z_1) X_0
            ops_z = [X2 if q == 0 else (Z2 if q == 1 else I2) for q in range(d_w)]
            gens.append(0.5 * (kron_lsb(ops_x) + kron_lsb(ops_z)))
        elif r == d_w - 1:
            # Z_{K-1} = +I => (1/2)(I - Z_{K-3}) X_{K-2}
            ops_z = [Z2 if q == r - 1 else (X2 if q == r else I2) for q in range(d_w)]
            gens.append(0.5 * (kron_lsb(ops_x) - kron_lsb(ops_z)))
        else:
            ops_z = [
                Z2 if q in (r - 1, r + 1) else (X2 if q == r else I2)
                for q in range(d_w)
            ]
            gens.append(0.5 * (kron_lsb(ops_x) - kron_lsb(ops_z)))
    return gens


def verify_dw_xy_subspace_restriction(K: int = 4) -> dict[str, Any]:
    """Verify SM Eq. (S17): M_r^{DW-XY}|_{S_DW} = E_{r,r+1} + E_{r+1,r} with zero leakage
    coupling between S_DW and its orthogonal complement.
    """
    gens = build_dw_xy_generators(K)
    valid = dw_valid_state_indices(K)
    valid_set = set(valid)
    invalid = [i for i in range(1 << (K - 1)) if i not in valid_set]

    max_sub_err = 0.0
    max_off_block = 0.0
    for r, M_r in enumerate(gens):
        sub = M_r[np.ix_(valid, valid)]
        expected = np.zeros((K, K), dtype=np.complex128)
        expected[r, r + 1] = 1.0
        expected[r + 1, r] = 1.0
        max_sub_err = max(max_sub_err, float(np.max(np.abs(sub - expected))))
        if invalid:
            off_out = M_r[np.ix_(invalid, valid)]
            max_off_block = max(max_off_block, float(np.max(np.abs(off_out))))
    return {
        "K": int(K),
        "max_subspace_restriction_err": max_sub_err,
        "max_off_block_coupling": max_off_block,
        "exact_invariance": bool(max_sub_err < 1e-14 and max_off_block < 1e-14),
    }


def prep_dw_uniform_state(
    M: int,
    K: int,
    p_2q: float = 0.0,
    rng: Any | None = None,
) -> np.ndarray:
    """Prepare |psi_DW>^{otimes M} = (K^{-1/2} sum_{k=0}^{K-1} |k>_DW)^{otimes M}
    using exactly (K - 2) M CNOTs via single-CNOT controlled-R_Y gates [SM Eq. (S18)].
    """
    d_w = K - 1
    n = M * d_w
    psi = np.zeros(1 << n, dtype=np.complex128)
    psi[0] = 1.0
    for i in range(M):
        base = i * d_w
        theta0 = 2.0 * math.acos(1.0 / math.sqrt(K))
        apply_ry(psi, n, base, theta0)
        for r in range(1, d_w):
            theta_r = 2.0 * math.acos(1.0 / math.sqrt(K - r))
            apply_cry_target0_1cnot(psi, n, base + r - 1, base + r, theta_r, p_2q=p_2q, rng=rng)
    return psi


def prep_simplotope_w_state(
    M: int,
    K: int,
    p_2q: float = 0.0,
    rng: Any | None = None,
) -> np.ndarray:
    """Prepare |W_K>^{otimes M} on M K one-hot qubits using (2 K - 3) M CNOTs (Sec. VI.A)."""
    n = M * K
    psi = np.zeros(1 << n, dtype=np.complex128)
    psi[0] = 1.0
    for i in range(M):
        base = i * K
        apply_x(psi, n, base)
        theta0 = 2.0 * math.acos(1.0 / math.sqrt(K))
        apply_ry(psi, n, base + 1, theta0)
        apply_cnot(psi, n, base + 1, base, p_2q=p_2q, rng=rng)
        for r in range(1, K - 1):
            theta_r = 2.0 * math.acos(1.0 / math.sqrt(K - r))
            apply_cry_target0_1cnot(psi, n, base + r, base + r + 1, theta_r, p_2q=p_2q, rng=rng)
            apply_cnot(psi, n, base + r + 1, base + r, p_2q=p_2q, rng=rng)
    return psi


def apply_dw_xy_bond(
    psi: np.ndarray,
    n: int,
    base: int,
    d_w: int,
    r: int,
    beta: float,
    p_2q: float = 0.0,
    rng: Any | None = None,
) -> np.ndarray:
    """Exact Pauli-gadget synthesis of exp(-i beta M_r^{DW-XY}) [Eq. (10)]:
    2 CNOTs at boundaries r in {0, K - 2} and 4 CNOTs at interior sites 1 <= r <= K - 3.
    """
    qr = base + r
    if d_w == 1:
        apply_rx(psi, n, qr, 2.0 * beta)
        return psi
    if r == 0:
        apply_rx(psi, n, qr, beta)
        apply_h(psi, n, qr)
        apply_cnot(psi, n, qr + 1, qr, p_2q=p_2q, rng=rng)
        apply_rz(psi, n, qr, beta)
        apply_cnot(psi, n, qr + 1, qr, p_2q=p_2q, rng=rng)
        apply_h(psi, n, qr)
    elif r == d_w - 1:
        apply_rx(psi, n, qr, beta)
        apply_h(psi, n, qr)
        apply_cnot(psi, n, qr - 1, qr, p_2q=p_2q, rng=rng)
        apply_rz(psi, n, qr, -beta)
        apply_cnot(psi, n, qr - 1, qr, p_2q=p_2q, rng=rng)
        apply_h(psi, n, qr)
    else:
        apply_rx(psi, n, qr, beta)
        apply_h(psi, n, qr)
        apply_cnot(psi, n, qr - 1, qr, p_2q=p_2q, rng=rng)
        apply_cnot(psi, n, qr + 1, qr, p_2q=p_2q, rng=rng)
        apply_rz(psi, n, qr, -beta)
        apply_cnot(psi, n, qr + 1, qr, p_2q=p_2q, rng=rng)
        apply_cnot(psi, n, qr - 1, qr, p_2q=p_2q, rng=rng)
        apply_h(psi, n, qr)
    return psi


def apply_dw_xy_mixer(
    psi: np.ndarray,
    M: int,
    K: int,
    beta: float,
    p_2q: float = 0.0,
    rng: Any | None = None,
) -> np.ndarray:
    """Even-odd Trotterized DW-XY mixer layer U_M^{DW-XY}(beta) using (4 K - 8) M CNOTs
    for K >= 3 [Eq. (10), SM Sec. S1.4].
    """
    d_w = K - 1
    n = M * d_w
    for i in range(M):
        base = i * d_w
        for r in range(0, d_w, 2):
            apply_dw_xy_bond(psi, n, base, d_w, r, beta, p_2q=p_2q, rng=rng)
        for r in range(1, d_w, 2):
            apply_dw_xy_bond(psi, n, base, d_w, r, beta, p_2q=p_2q, rng=rng)
    return psi


def apply_simplotope_xy_mixer(
    psi: np.ndarray,
    M: int,
    K: int,
    beta: float,
    p_2q: float = 0.0,
    rng: Any | None = None,
) -> np.ndarray:
    """Even-odd Ring-XY mixer on M K one-hot qubits using 2 K M CNOTs per layer (Sec. VI.A)."""
    n = M * K
    for i in range(M):
        base = i * K
        for k in range(0, K, 2):
            apply_xy_edge_cnot(psi, n, base + k, base + ((k + 1) % K), beta, p_2q=p_2q, rng=rng)
        for k in range(1, K, 2):
            apply_xy_edge_cnot(psi, n, base + k, base + ((k + 1) % K), beta, p_2q=p_2q, rng=rng)
    return psi


def apply_naive_xy_on_dw(psi: np.ndarray, M: int, K: int, beta: float) -> np.ndarray:
    """Unconstrained nearest-neighbor XY couplings (1/2)(X_r X_{r+1} + Y_r Y_{r+1}) on DW qubits.

    Violates domain-wall monotonicity (|100> -> |010> not in S_DW), driving P_feas(beta)
    down to 0.181 at beta = 1.2 for M = 3, K = 4 (Sec. VI.A, Fig. 7(b)).
    """
    d_w = K - 1
    n = M * d_w
    for i in range(M):
        base = i * d_w
        for r in range(d_w - 1):
            apply_xy_edge_cnot(psi, n, base + r, base + r + 1, beta, p_2q=0.0, rng=None)
    return psi


def verify_dw_xy_leakage(
    M: int = 3,
    K: int = 4,
    betas: Sequence[float] = (0.0, 0.3, 0.5, 0.7, 1.0, 1.2),
) -> dict[str, Any]:
    """Exact statevector invariance test comparing native DW-XY [Eq. (10)] against naive XY
    on M domain-wall registers of size K - 1 (Sec. VI.A, Fig. 7(b)).
    """
    d_w = K - 1
    n = M * d_w
    valid_1 = set(dw_valid_state_indices(K))
    mask_1 = (1 << d_w) - 1
    feas_mask = np.zeros(1 << n, dtype=bool)
    for st in range(1 << n):
        ok = True
        for i in range(M):
            if ((st >> (i * d_w)) & mask_1) not in valid_1:
                ok = False
                break
        feas_mask[st] = ok

    psi0 = prep_dw_uniform_state(M, K)
    dw_pfeas: dict[str, float] = {}
    naive_pfeas: dict[str, float] = {}
    for b in betas:
        bf = float(b)
        psi_dw = apply_dw_xy_mixer(psi0.copy(), M, K, bf)
        psi_nv = apply_naive_xy_on_dw(psi0.copy(), M, K, bf)
        dw_pfeas[f"{bf:.1f}"] = float(np.sum(np.abs(psi_dw[feas_mask]) ** 2))
        naive_pfeas[f"{bf:.1f}"] = float(np.sum(np.abs(psi_nv[feas_mask]) ** 2))

    max_leak = max(1.0 - v for v in dw_pfeas.values())
    return {
        "M": int(M),
        "K": int(K),
        "betas": [float(b) for b in betas],
        "exact_dw_xy_P_feas": dw_pfeas,
        "naive_raw_xy_P_feas": naive_pfeas,
        "max_dw_xy_leakage": float(max(0.0, max_leak)),
        "min_naive_raw_xy_P_feas": float(min(naive_pfeas.values())),
    }


def _dw_xy_single_sku_reduced_unitary(K: int, beta: float) -> np.ndarray:
    """Exact K x K even-odd DW-XY unitary restricted to S_DW [SM Eq. (S17)]."""
    U = np.eye(K, dtype=np.complex128)
    c = math.cos(beta)
    s = -1j * math.sin(beta)
    d_w = K - 1
    for parity in (0, 1):
        G = np.eye(K, dtype=np.complex128)
        for r in range(parity, d_w, 2):
            G[r, r] = c
            G[r, r + 1] = s
            G[r + 1, r] = s
            G[r + 1, r + 1] = c
        U = G @ U
    return U


def _simplotope_ring_xy_single_sku_reduced_unitary(K: int, beta: float) -> np.ndarray:
    """Exact K x K even-odd Ring-XY unitary restricted to the one-hot W_K subspace."""
    U = np.eye(K, dtype=np.complex128)
    c = math.cos(beta)
    s = -1j * math.sin(beta)
    for parity in (0, 1):
        G = np.eye(K, dtype=np.complex128)
        for k in range(parity, K, 2):
            kn = (k + 1) % K
            G[k, k] = c
            G[k, kn] = s
            G[kn, k] = s
            G[kn, kn] = c
        U = G @ U
    return U


def compute_cnot_budget(
    method: str,
    enc: EncodedIsing,
    p_layers: int,
    zero_tol: float = 1e-12,
) -> dict[str, int]:
    """Exact logical CNOT budget (preparation, phase separator, mixer, counterdiabatic)."""
    M, K = enc.M, enc.K
    n = enc.n_qubits
    J_up = np.triu(enc.J, k=1)
    nnz_J = int(np.sum(np.abs(J_up) > zero_tol))
    phase_cnot = 2 * nnz_J

    prep_cnot = 0
    mixer_cnot = 0
    cd_cnot = 0
    if method in ("OH-X", "DW-X", "2-spin-X", "2-spin-WS-LP", "2-spin-WS-LP-inv", "2-spin-DC-1q"):
        pass
    elif method == "DW-XY":
        prep_cnot = (K - 2) * M
        mixer_cnot = (4 * K - 8) * M if K >= 3 else 2 * M
    elif method == "Simplotope-XY":
        prep_cnot = (2 * K - 3) * M
        mixer_cnot = 2 * K * M
    elif method == "2-spin-DC-2q":
        cd_cnot = 2 * nnz_J
    else:
        raise ValueError(f"Unknown QAOA method: {method!r}")

    cnot_per_layer = phase_cnot + mixer_cnot + cd_cnot
    total_cnot = prep_cnot + p_layers * cnot_per_layer
    return {
        "n_qubits": int(n),
        "p_layers": int(p_layers),
        "nnz_J": int(nnz_J),
        "prep_cnot": int(prep_cnot),
        "phase_cnot_per_layer": int(phase_cnot),
        "mixer_cnot_per_layer": int(mixer_cnot),
        "cd_cnot_per_layer": int(cd_cnot),
        "cnot_per_layer": int(cnot_per_layer),
        "total_cnot": int(total_cnot),
    }


# ---------------------------------------------------------------------------
# 4. Single-SKU Dynamical Lie Algebra & Gradient Masking (Sec. VI.A, SM Eq. (S19))
# ---------------------------------------------------------------------------


def compute_dla_dimension(
    hermitian_generators: Sequence[np.ndarray],
    tol: float = 1e-8,
    max_dim: int = 256,
) -> int:
    """Real dimension dim(g) of the dynamical Lie algebra generated by {i H_k} under
    commutator closure [A, B] = A B - B A with Frobenius inner product Re Tr(A^dag B)
    (SM Sec. S1.4, Eq. (S19)).
    """
    basis: list[np.ndarray] = []

    def try_add(mat: np.ndarray) -> bool:
        v = mat.astype(np.complex128).copy()
        for b in basis:
            v -= float(np.real(np.vdot(b, v))) * b
        norm = float(np.linalg.norm(v))
        if norm > tol:
            basis.append(v / norm)
            return True
        return False

    for G in hermitian_generators:
        try_add(1j * np.asarray(G, dtype=np.complex128))
        if len(basis) >= max_dim:
            return len(basis)

    frontier = 0
    while frontier < len(basis) and len(basis) < max_dim:
        cur = len(basis)
        for i in range(frontier, cur):
            for j in range(i):
                try_add(basis[i] @ basis[j] - basis[j] @ basis[i])
                if len(basis) >= max_dim:
                    return len(basis)
        frontier = cur
    return len(basis)


def verify_single_sku_dla(K: int = 4) -> dict[str, int]:
    """Single-SKU dynamical Lie algebra dimensions at K tiers (Sec. VI.A, SM Eq. (S19), Fig. 7(c)).

    At K = 4: DW-XY spans so(4) (dim 6), DW-XY + Z fields spans u(1) + su(4) (dim 16),
    OH path-XY matches so(4) (dim 6), OH ring-XY spans dim 12, penalized DW-X spans
    su(8) (dim 63), and two-spin spans su(4) (dim 15).
    """
    dw_gens = build_dw_xy_generators(K)
    valid = dw_valid_state_indices(K)
    dw_sub = [G[np.ix_(valid, valid)] for G in dw_gens]
    z_sub = [np.diag([1.0 if j == k else 0.0 for j in range(K)]) for k in range(K)]

    dim_dw_xy_sub = compute_dla_dimension(dw_sub)
    dim_dw_xy_z_sub = compute_dla_dimension(dw_sub + z_sub)

    dim_oh = 1 << K

    def oh_xy_mat(a: int, b: int) -> np.ndarray:
        H = np.zeros((dim_oh, dim_oh), dtype=np.complex128)
        for st in range(dim_oh):
            if ((st >> a) & 1) != ((st >> b) & 1):
                H[st ^ (1 << a) ^ (1 << b), st] = 1.0
        return H

    oh_path = [oh_xy_mat(k, k + 1) for k in range(K - 1)]
    oh_ring = oh_path + [oh_xy_mat(K - 1, 0)]
    oh_valid = [1 << k for k in range(K)]

    I2 = np.eye(2, dtype=np.complex128)
    X2 = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.complex128)
    Z2 = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=np.complex128)

    def kron_lsb(ops: Sequence[np.ndarray]) -> np.ndarray:
        r = np.array([[1.0 + 0.0j]])
        for op in reversed(ops):
            r = np.kron(r, op)
        return r

    def pauli_set(n_q: int) -> list[np.ndarray]:
        gs: list[np.ndarray] = []
        for q in range(n_q):
            gs.append(kron_lsb([X2 if j == q else I2 for j in range(n_q)]))
            gs.append(kron_lsb([Z2 if j == q else I2 for j in range(n_q)]))
        for a in range(n_q):
            for b in range(a + 1, n_q):
                gs.append(kron_lsb([Z2 if j in (a, b) else I2 for j in range(n_q)]))
        return gs

    return {
        "DW_XY_subspace_soK": dim_dw_xy_sub,
        "DW_XY_plus_Z_subspace_u1_suK": dim_dw_xy_z_sub,
        "OH_path_XY_subspace_soK": compute_dla_dimension([G[np.ix_(oh_valid, oh_valid)] for G in oh_path]),
        "OH_path_XY_full_2powK": compute_dla_dimension(oh_path),
        "OH_ring_XY_full_2powK": compute_dla_dimension(oh_ring),
        "DW_X_full_3q_su8": compute_dla_dimension(pauli_set(K - 1), max_dim=100),
        "two_spin_full_2q_su4": compute_dla_dimension(pauli_set(2), max_dim=64),
    }


# ---------------------------------------------------------------------------
# 5. LP Warm-Start, Counterdiabatic AGP Terms, Statevector & Density-Matrix QAOA
# ---------------------------------------------------------------------------


def extract_lp_marginals(inst: PricingInstance) -> dict[str, Any]:
    """Solve the pairwise-linearized LP relaxation via HiGHS and extract two-spin
    binary marginals c_{2i} = z_{i,2} + z_{i,3}, c_{2i+1} = z_{i,1} + z_{i,3} for K = 4.
    """
    if inst.K != 4:
        raise ValueError("extract_lp_marginals requires K = 4")
    t0 = time.perf_counter()
    M, K = inst.M, inst.K
    edges = sorted(inst.W.keys())
    n_z = M * K
    n_tot = n_z + len(edges) * K * K

    c = np.zeros(n_tot, dtype=np.float64)
    for i in range(M):
        c[i * K : (i + 1) * K] = -inst.pi[i, :]
    for e_idx, (i, j) in enumerate(edges):
        base = n_z + e_idx * K * K
        c[base : base + K * K] = -inst.W[(i, j)].reshape(-1)

    rows: list[int] = []
    cols: list[int] = []
    vals: list[float] = []
    rhs: list[float] = []
    rid = 0
    for i in range(M):
        for k in range(K):
            rows.append(rid)
            cols.append(i * K + k)
            vals.append(1.0)
        rhs.append(1.0)
        rid += 1
    for e_idx, (i, j) in enumerate(edges):
        base = n_z + e_idx * K * K
        for a in range(K):
            for b in range(K):
                rows.append(rid)
                cols.append(base + a * K + b)
                vals.append(1.0)
            rows.append(rid)
            cols.append(i * K + a)
            vals.append(-1.0)
            rhs.append(0.0)
            rid += 1
        for b in range(K):
            for a in range(K):
                rows.append(rid)
                cols.append(base + a * K + b)
                vals.append(1.0)
            rows.append(rid)
            cols.append(j * K + b)
            vals.append(-1.0)
            rhs.append(0.0)
            rid += 1

    A = csc_matrix((vals, (rows, cols)), shape=(rid, n_tot))
    rhs_arr = np.asarray(rhs, dtype=np.float64)
    res = milp(
        c=c,
        integrality=np.zeros(n_tot, dtype=int),
        bounds=Bounds(np.zeros(n_tot), np.ones(n_tot)),
        constraints=LinearConstraint(A, rhs_arr, rhs_arr),
    )
    elapsed = time.perf_counter() - t0
    if not res.success or res.x is None:
        raise RuntimeError(f"LP relaxation failed: {res.message}")

    z_lp = np.clip(res.x[:n_z].reshape(M, K), 0.0, 1.0)
    z_lp /= np.maximum(np.sum(z_lp, axis=1, keepdims=True), 1e-15)
    c_star = np.zeros(2 * M, dtype=np.float64)
    for i in range(M):
        c_star[2 * i] = float(np.clip(z_lp[i, 2] + z_lp[i, 3], 0.0, 1.0))
        c_star[2 * i + 1] = float(np.clip(z_lp[i, 1] + z_lp[i, 3], 0.0, 1.0))

    frac = float(np.mean(np.minimum(c_star, 1.0 - c_star)))
    return {
        "c_star": c_star,
        "z_lp": z_lp,
        "lp_bound": float(-res.fun),
        "mean_fractionality": frac,
        "is_integral": bool(frac < 1e-6),
        "wall_clock_s": float(elapsed),
    }


def warmstart_thetas(c_star: Sequence[float], eps: float = 0.25) -> np.ndarray:
    """Regularized warm-start rotation angles theta_q = 2 arcsin(sqrt(clip(c_q, eps, 1 - eps)))
    (Sec. VI.C).
    """
    c = np.clip(np.asarray(c_star, dtype=np.float64), eps, 1.0 - eps)
    return 2.0 * np.arcsin(np.sqrt(c))


def prep_ws_state(thetas: np.ndarray) -> np.ndarray:
    """Product warm-start initial state |phi*> = bigotimes_q R_Y(theta_q)|0> (zero CNOTs)."""
    n = len(thetas)
    psi = np.zeros(1 << n, dtype=np.complex128)
    psi[0] = 1.0
    for q in range(n):
        apply_ry(psi, n, q, float(thetas[q]))
    return psi


def apply_ws_mixer(psi: np.ndarray, thetas: np.ndarray, beta: float) -> np.ndarray:
    """Aligned warm-start mixer U_{M,q}^{ws}(beta) = R_Y(theta_q) R_Z(-2 beta) R_Y(-theta_q)
    having |phi*> as exact ground state (zero CNOTs).
    """
    n = len(thetas)
    for q in range(n):
        th = float(thetas[q])
        apply_ry(psi, n, q, -th)
        apply_rz(psi, n, q, -2.0 * beta)
        apply_ry(psi, n, q, th)
    return psi


def compute_agp_weights(
    h: np.ndarray,
    J: np.ndarray,
    zero_tol: float = 1e-12,
) -> tuple[np.ndarray, list[tuple[int, int, float]]]:
    """Normalized first-order adiabatic gauge potential weights from
    H_CD^{(1)} = (i / 2) [H_0, H_C] = sum_q h_q Y_q - sum_{p<q} J_{pq} (Y_p Z_q + Z_p Y_q)
    (Sec. VI.C).
    """
    n = len(h)
    s1 = max(float(np.max(np.abs(h))), 1e-12)
    omega_1q = np.asarray(h, dtype=np.float64) / s1

    J_up = np.triu(J, k=1)
    nz = np.abs(J_up[np.abs(J_up) > zero_tol])
    s2 = max(float(np.max(nz)) if nz.size else 1.0, 1e-12)
    edges_2q: list[tuple[int, int, float]] = []
    for p in range(n):
        for q in range(p + 1, n):
            jpq = float(J_up[p, q])
            if abs(jpq) > zero_tol:
                edges_2q.append((p, q, -jpq / s2))
    return omega_1q, edges_2q


def apply_cd_layer(
    psi: np.ndarray,
    n: int,
    omega_1q: np.ndarray,
    edges_2q: Sequence[tuple[int, int, float]],
    alpha_1q: float,
    alpha_2q: float = 0.0,
    include_2q: bool = True,
    p_2q: float = 0.0,
    rng: Any | None = None,
    use_cnot_decomp: bool = False,
) -> np.ndarray:
    """Digitized counterdiabatic layer: single-qubit Y_q (DC-1q) and optional two-qubit
    Y_p Z_q + Z_p Y_q couplings (DC-2q) (Sec. VI.C).
    """
    for q in range(n):
        wq = float(omega_1q[q])
        if abs(wq) > 1e-12:
            apply_ry(psi, n, q, 2.0 * alpha_1q * wq)
    if include_2q and abs(alpha_2q) > 1e-15:
        if p_2q <= 0.0 and not use_cnot_decomp:
            for p, q, wpq in edges_2q:
                apply_cd_yz_zy_edge_fast(psi, n, p, q, alpha_2q * wpq)
        else:
            for p, q, wpq in edges_2q:
                apply_cd_yz_zy_edge_cnot(psi, n, p, q, alpha_2q * wpq, p_2q=p_2q, rng=rng)
    return psi


def _build_feasible_energies(inst: PricingInstance) -> tuple[np.ndarray, np.ndarray]:
    """Enumerate all K^M tier assignments and profits Pi(k) in lexicographic order."""
    M, K = inst.M, inst.K
    n_states = K ** M
    rem = np.arange(n_states, dtype=np.int64)
    tiers = np.zeros((n_states, M), dtype=np.int64)
    for i in range(M - 1, -1, -1):
        tiers[:, i] = rem % K
        rem //= K
    profits = np.zeros(n_states, dtype=np.float64)
    for i in range(M):
        profits += inst.pi[i, tiers[:, i]]
    for (i, j), block in inst.W.items():
        profits += block[tiers[:, i], tiers[:, j]]
    return tiers, profits


def _evolve_reduced_subspace(
    E_feas: np.ndarray,
    e_scale: float,
    M: int,
    K: int,
    gammas: Sequence[float],
    betas: Sequence[float],
    mixer_kind: str,
) -> np.ndarray:
    """Exact K^M-dimensional noiseless statevector evolution for DW-XY or Simplotope-XY."""
    n_states = K ** M
    psi = np.full(n_states, 1.0 / math.sqrt(n_states), dtype=np.complex128)
    tensor_shape = (K,) * M
    E_norm = (E_feas - float(np.mean(E_feas))) / e_scale
    for gamma, beta in zip(gammas, betas):
        psi = psi * np.exp(-1j * float(gamma) * E_norm)
        if mixer_kind == "DW-XY":
            U1 = _dw_xy_single_sku_reduced_unitary(K, float(beta))
        elif mixer_kind == "Simplotope-XY":
            U1 = _simplotope_ring_xy_single_sku_reduced_unitary(K, float(beta))
        else:
            raise ValueError(f"Unknown reduced mixer: {mixer_kind!r}")
        psi_t = psi.reshape(tensor_shape)
        for ax in range(M):
            psi_t = np.moveaxis(np.tensordot(U1, psi_t, axes=([1], [ax])), 0, ax)
        psi = psi_t.reshape(n_states)
    return psi


def precompute_retail_lookup(
    enc: EncodedIsing,
    inst: PricingInstance,
    opt_profit: float,
    tol_opt: float = 1e-6,
) -> dict[str, Any]:
    """Feasibility indicator, true profit Pi(k), normalized feasible observable, and
    ground-state mask across all 2^n computational basis states.
    """
    n = enc.n_qubits
    n_states = 1 << n
    ints = np.arange(n_states, dtype=np.uint32)
    X_all = ((ints[:, None] >> np.arange(n, dtype=np.uint32)[None, :]) & 1).astype(np.int64)

    feas_mask = np.zeros(n_states, dtype=bool)
    true_profits = np.zeros(n_states, dtype=np.float64)
    opt_mask = np.zeros(n_states, dtype=bool)
    for idx in range(n_states):
        tiers = enc.decode(X_all[idx])
        if tiers is not None:
            feas_mask[idx] = True
            prof = inst.evaluate_profit(tiers)
            true_profits[idx] = prof
            if prof >= opt_profit - tol_opt:
                opt_mask[idx] = True

    min_p = float(np.min(true_profits[feas_mask])) if np.any(feas_mask) else 0.0
    max_p = float(np.max(true_profits[feas_mask])) if np.any(feas_mask) else 1.0
    span = max(max_p - min_p, 1e-12)
    norm_feas_obs = np.where(feas_mask, (true_profits - min_p) / span, 0.0)
    return {
        "feas_mask": feas_mask,
        "true_profits": true_profits,
        "opt_mask": opt_mask,
        "min_feas_profit": min_p,
        "max_feas_profit": max_p,
        "norm_feas_obs": norm_feas_obs,
    }


def metrics_from_probs(
    probs: np.ndarray,
    lookup: Mapping[str, Any],
    opt_profit: float,
) -> dict[str, float]:
    """Feasibility P_feas, ground-state probability P_gs, conditional/unconditional AR,
    and single-shot variance Var(uAR) from a basis-state probability vector.
    """
    p = np.asarray(probs, dtype=np.float64)
    feas = lookup["feas_mask"]
    p_feas = float(np.sum(p[feas]))
    p_gs = float(np.sum(p[lookup["opt_mask"]]))
    cond_num = float(np.sum(p[feas] * lookup["true_profits"][feas]))
    cond_profit = cond_num / p_feas if p_feas > 1e-12 else float("nan")
    min_p = float(lookup["min_feas_profit"])
    span = max(opt_profit - min_p, 1e-12)
    cond_ar = (cond_profit - min_p) / span if p_feas > 1e-12 else float("nan")
    obs = np.asarray(lookup["norm_feas_obs"], dtype=np.float64)
    uncond_ar = float(np.dot(p, obs))
    var_ar = float(max(0.0, float(np.dot(p, obs * obs)) - uncond_ar * uncond_ar))
    return {
        "P_feas": p_feas,
        "P_gs": p_gs,
        "cond_profit": cond_profit,
        "cond_AR": cond_ar,
        "uncond_AR": uncond_ar,
        "var_uncond_AR": var_ar,
    }


def compute_gradient_variance(
    method: str,
    enc: EncodedIsing,
    inst: PricingInstance,
    opt_profit: float,
    p: int = 2,
    n_samples: int = 64,
    seed: int = 0,
    warm_c_star: np.ndarray | None = None,
    ws_eps: float = 0.25,
    fd_step: float = 1e-6,
    lookup: Mapping[str, Any] | None = None,
    first_layer_only: bool = False,
) -> dict[str, Any]:
    """Variational gradient variance Var_theta(dC / dtheta) for both normalized encoded
    energy H_enc in [0, 1] and normalized feasible profit Pi_feas in [0, 1] (Sec. VI.A, Fig. 7(c)).
    """
    n = enc.n_qubits
    M, K = inst.M, inst.K
    if lookup is None:
        lookup = precompute_retail_lookup(enc, inst, opt_profit)
    rng = np.random.default_rng(int(seed))

    if method in ("DW-XY", "Simplotope-XY"):
        _, feas_profits = _build_feasible_energies(inst)
        E_feas = -feas_profits
        e_scale = max(float(np.std(E_feas)), 1.0)
        e_min, e_max = float(np.min(E_feas)), float(np.max(E_feas))
        H_obs = (E_feas - e_min) / max(e_max - e_min, 1e-12)
        p_min, p_max = float(np.min(feas_profits)), float(np.max(feas_profits))
        Pi_obs = (feas_profits - p_min) / max(p_max - p_min, 1e-12)
        param_dim = 2 * p

        def eval_both(params: np.ndarray) -> tuple[float, float]:
            psi = _evolve_reduced_subspace(E_feas, e_scale, M, K, params[:p], params[p:], method)
            probs = np.abs(psi) ** 2
            return float(np.dot(probs, H_obs)), float(np.dot(probs, Pi_obs))
    else:
        E_diag = compute_ising_diagonal(enc.h, enc.J, enc.ising_offset)
        e_scale = max(float(np.std(E_diag)), 1.0)
        E_norm = (E_diag - float(np.mean(E_diag))) / e_scale
        e_min, e_max = float(np.min(E_diag)), float(np.max(E_diag))
        H_obs = (E_diag - e_min) / max(e_max - e_min, 1e-12)
        Pi_obs = lookup["norm_feas_obs"]
        n_states = 1 << n

        if method in ("OH-X", "DW-X", "2-spin-X"):
            psi0 = np.full(n_states, 1.0 / math.sqrt(n_states), dtype=np.complex128)
            param_dim = 2 * p

            def eval_both(params: np.ndarray) -> tuple[float, float]:
                psi = psi0.copy()
                for l in range(p):
                    psi *= np.exp(-1j * float(params[l]) * E_norm)
                    for q in range(n):
                        apply_rx(psi, n, q, 2.0 * float(params[p + l]))
                probs = np.abs(psi) ** 2
                return float(np.dot(probs, H_obs)), float(np.dot(probs, Pi_obs))

        elif method == "2-spin-WS-LP":
            if warm_c_star is None:
                raise ValueError("2-spin-WS-LP requires warm_c_star")
            thetas = warmstart_thetas(warm_c_star, eps=ws_eps)
            psi0 = prep_ws_state(thetas)
            param_dim = 2 * p

            def eval_both(params: np.ndarray) -> tuple[float, float]:
                psi = psi0.copy()
                for l in range(p):
                    psi *= np.exp(-1j * float(params[l]) * E_norm)
                    apply_ws_mixer(psi, thetas, float(params[p + l]))
                probs = np.abs(psi) ** 2
                return float(np.dot(probs, H_obs)), float(np.dot(probs, Pi_obs))

        elif method in ("2-spin-DC-1q", "2-spin-DC-2q"):
            omega_1q, edges_2q = compute_agp_weights(enc.h, enc.J)
            include_2q = method == "2-spin-DC-2q"
            stride = 4 if include_2q else 3
            param_dim = stride * p
            psi0 = np.full(n_states, 1.0 / math.sqrt(n_states), dtype=np.complex128)

            def eval_both(params: np.ndarray) -> tuple[float, float]:
                psi = psi0.copy()
                for l in range(p):
                    gamma = float(params[stride * l])
                    beta = float(params[stride * l + 1])
                    a1 = float(params[stride * l + 2])
                    a2 = float(params[stride * l + 3]) if include_2q else 0.0
                    psi *= np.exp(-1j * gamma * E_norm)
                    for q in range(n):
                        apply_rx(psi, n, q, 2.0 * beta)
                    apply_cd_layer(psi, n, omega_1q, edges_2q, a1, a2, include_2q=include_2q)
                probs = np.abs(psi) ** 2
                return float(np.dot(probs, H_obs)), float(np.dot(probs, Pi_obs))
        else:
            raise ValueError(f"Unknown QAOA method: {method!r}")

    idx_g0 = 0
    idx_b0 = p if param_dim == 2 * p else 1
    eval_indices = [idx_g0, idx_b0] if first_layer_only else list(range(param_dim))

    grads_H = np.zeros((n_samples, len(eval_indices)), dtype=np.float64)
    grads_Pi = np.zeros((n_samples, len(eval_indices)), dtype=np.float64)
    samples = rng.uniform(0.0, 2.0 * math.pi, size=(n_samples, param_dim))

    for s in range(n_samples):
        th = samples[s]
        for col_i, k in enumerate(eval_indices):
            th_p = th.copy()
            th_m = th.copy()
            th_p[k] += fd_step
            th_m[k] -= fd_step
            h_p, pi_p = eval_both(th_p)
            h_m, pi_m = eval_both(th_m)
            grads_H[s, col_i] = (h_p - h_m) / (2.0 * fd_step)
            grads_Pi[s, col_i] = (pi_p - pi_m) / (2.0 * fd_step)

    var_H = np.var(grads_H, axis=0, ddof=1)
    var_Pi = np.var(grads_Pi, axis=0, ddof=1)
    pos_g0 = eval_indices.index(idx_g0)
    pos_b0 = eval_indices.index(idx_b0)
    return {
        "method": method,
        "p": int(p),
        "n_samples": int(n_samples),
        "param_dim": int(param_dim),
        "var_grad_H_mean": float(np.mean(var_H)),
        "var_grad_H_gamma0": float(var_H[pos_g0]),
        "var_grad_H_beta0": float(var_H[pos_b0]),
        "var_grad_Pi_mean": float(np.mean(var_Pi)),
        "var_grad_Pi_gamma0": float(var_Pi[pos_g0]),
        "var_grad_Pi_beta0": float(var_Pi[pos_b0]),
    }


def optimize_qaoa_method(
    method: str,
    enc: EncodedIsing,
    inst: PricingInstance,
    opt_profit: float,
    p: int = 1,
    n_restarts: int = 6,
    seed: int = 0,
    warm_c_star: np.ndarray | None = None,
    ws_eps: float = 0.25,
    init_params_hint: np.ndarray | None = None,
    lookup: Mapping[str, Any] | None = None,
    maxiter_per_p: int = 200,
) -> dict[str, Any]:
    """Noiseless variational optimization over OH-X, DW-X, DW-XY, Simplotope-XY,
    2-spin-X, 2-spin-WS-LP, 2-spin-DC-1q, and 2-spin-DC-2q (Sec. VI).
    """
    t0 = time.perf_counter()
    n = enc.n_qubits
    M, K = inst.M, inst.K
    if lookup is None:
        lookup = precompute_retail_lookup(enc, inst, opt_profit)

    rng = np.random.default_rng(int(seed))
    extra: dict[str, Any] = {}

    if method in ("DW-XY", "Simplotope-XY"):
        _, feas_profits = _build_feasible_energies(inst)
        E_feas = -feas_profits
        e_scale = max(float(np.std(E_feas)), 1.0)
        extra["e_scale"] = e_scale

        def obj_sub(params: np.ndarray) -> float:
            psi = _evolve_reduced_subspace(E_feas, e_scale, M, K, params[:p], params[p:], method)
            return float(np.dot(np.abs(psi) ** 2, E_feas))

        best_val = float("inf")
        best_params = np.zeros(2 * p, dtype=np.float64)
        for _ in range(n_restarts):
            x0 = np.concatenate([
                rng.uniform(0.05, math.pi, size=p),
                rng.uniform(0.05, 0.5 * math.pi, size=p),
            ])
            res = minimize(obj_sub, x0, method="L-BFGS-B", options={"maxiter": maxiter_per_p * p})
            if float(res.fun) < best_val:
                best_val = float(res.fun)
                best_params = res.x.copy()

        psi_sub = _evolve_reduced_subspace(E_feas, e_scale, M, K, best_params[:p], best_params[p:], method)
        probs_sub = np.abs(psi_sub) ** 2
        min_p = float(np.min(feas_profits))
        span = max(opt_profit - min_p, 1e-12)
        exp_prof = float(np.dot(probs_sub, feas_profits))
        p_gs = float(np.sum(probs_sub[feas_profits >= opt_profit - 1e-6]))
        return {
            "method": method,
            "p": int(p),
            "params": best_params.tolist(),
            "e_scale": float(e_scale),
            "expected_energy": float(best_val),
            "metrics_noiseless": {
                "P_feas": 1.0,
                "P_gs": p_gs,
                "cond_profit": exp_prof,
                "cond_AR": (exp_prof - min_p) / span,
                "uncond_AR": (exp_prof - min_p) / span,
            },
            "cnot_budget": compute_cnot_budget(method, enc, p),
            "extra": extra,
            "opt_wall_clock_s": float(time.perf_counter() - t0),
        }

    E_diag = compute_ising_diagonal(enc.h, enc.J, enc.ising_offset)
    e_scale = max(float(np.std(E_diag)), 1.0)
    E_norm = (E_diag - float(np.mean(E_diag))) / e_scale
    extra["e_scale"] = e_scale
    n_states = 1 << n

    if method in ("OH-X", "DW-X", "2-spin-X"):
        psi0 = np.full(n_states, 1.0 / math.sqrt(n_states), dtype=np.complex128)
        param_dim = 2 * p

        def evolve(params: np.ndarray) -> np.ndarray:
            psi = psi0.copy()
            for l in range(p):
                psi *= np.exp(-1j * float(params[l]) * E_norm)
                for q in range(n):
                    apply_rx(psi, n, q, 2.0 * float(params[p + l]))
            return psi

        init_cands = []
        if init_params_hint is not None and len(init_params_hint) == param_dim:
            init_cands.append(np.asarray(init_params_hint, dtype=np.float64))
        for _ in range(n_restarts):
            init_cands.append(np.concatenate([
                rng.uniform(0.05, math.pi, size=p),
                rng.uniform(0.05, 0.5 * math.pi, size=p),
            ]))

    elif method == "2-spin-WS-LP":
        if warm_c_star is None:
            raise ValueError("2-spin-WS-LP requires warm_c_star")
        thetas = warmstart_thetas(warm_c_star, eps=ws_eps)
        extra["thetas"] = thetas.tolist()
        extra["ws_eps"] = float(ws_eps)
        psi0 = prep_ws_state(thetas)
        extra["p0_init_metrics"] = metrics_from_probs(np.abs(psi0) ** 2, lookup, opt_profit)
        param_dim = 2 * p

        def evolve(params: np.ndarray) -> np.ndarray:
            psi = psi0.copy()
            for l in range(p):
                psi *= np.exp(-1j * float(params[l]) * E_norm)
                apply_ws_mixer(psi, thetas, float(params[p + l]))
            return psi

        init_cands = [np.concatenate([np.full(p, 0.05), np.full(p, 0.05)])]
        for _ in range(max(1, n_restarts - 1)):
            init_cands.append(np.concatenate([
                rng.uniform(-math.pi, math.pi, size=p),
                rng.uniform(-0.5 * math.pi, 0.5 * math.pi, size=p),
            ]))

    elif method in ("2-spin-DC-1q", "2-spin-DC-2q"):
        omega_1q, edges_2q = compute_agp_weights(enc.h, enc.J)
        include_2q = method == "2-spin-DC-2q"
        extra["omega_1q"] = omega_1q.tolist()
        extra["edges_2q"] = [(int(a), int(b), float(w)) for a, b, w in edges_2q]
        psi0 = np.full(n_states, 1.0 / math.sqrt(n_states), dtype=np.complex128)
        stride = 4 if include_2q else 3
        param_dim = stride * p

        def evolve(params: np.ndarray) -> np.ndarray:
            psi = psi0.copy()
            for l in range(p):
                gamma = float(params[stride * l])
                beta = float(params[stride * l + 1])
                a1 = float(params[stride * l + 2])
                a2 = float(params[stride * l + 3]) if include_2q else 0.0
                psi *= np.exp(-1j * gamma * E_norm)
                for q in range(n):
                    apply_rx(psi, n, q, 2.0 * beta)
                apply_cd_layer(psi, n, omega_1q, edges_2q, a1, a2, include_2q=include_2q)
            return psi

        init_cands = []
        if init_params_hint is not None and len(init_params_hint) == 2 * p:
            lifted = np.zeros(param_dim, dtype=np.float64)
            for l in range(p):
                lifted[stride * l] = float(init_params_hint[l])
                lifted[stride * l + 1] = float(init_params_hint[p + l])
            init_cands.append(lifted)
        agp_seed = np.zeros(param_dim, dtype=np.float64)
        for l in range(p):
            agp_seed[stride * l] = 0.3
            agp_seed[stride * l + 1] = 0.2
            agp_seed[stride * l + 2] = 0.25
            if include_2q:
                agp_seed[stride * l + 3] = 0.10
        init_cands.append(agp_seed)
        while len(init_cands) < n_restarts:
            cand = np.zeros(param_dim, dtype=np.float64)
            for l in range(p):
                cand[stride * l] = rng.uniform(0.05, math.pi)
                cand[stride * l + 1] = rng.uniform(0.05, 0.5 * math.pi)
                cand[stride * l + 2] = rng.uniform(-0.75, 0.75)
                if include_2q:
                    cand[stride * l + 3] = rng.uniform(-0.5, 0.5)
            init_cands.append(cand)
    else:
        raise ValueError(f"Unknown QAOA method: {method!r}")

    def obj_fn(params: np.ndarray) -> float:
        psi = evolve(params)
        return float(np.dot(np.abs(psi) ** 2, E_diag))

    best_val = float("inf")
    best_params = np.zeros(param_dim, dtype=np.float64)
    for x0 in init_cands:
        v0 = obj_fn(x0)
        if v0 < best_val:
            best_val = v0
            best_params = x0.copy()
        res = minimize(obj_fn, x0, method="L-BFGS-B", options={"maxiter": maxiter_per_p * p})
        if float(res.fun) < best_val:
            best_val = float(res.fun)
            best_params = res.x.copy()

    psi_opt = evolve(best_params)
    return {
        "method": method,
        "p": int(p),
        "params": best_params.tolist(),
        "e_scale": float(e_scale),
        "expected_energy": float(best_val),
        "metrics_noiseless": metrics_from_probs(np.abs(psi_opt) ** 2, lookup, opt_profit),
        "cnot_budget": compute_cnot_budget(method, enc, p),
        "extra": extra,
        "opt_wall_clock_s": float(time.perf_counter() - t0),
    }


def run_gate_level_trajectory(
    method: str,
    enc: EncodedIsing,
    p: int,
    params: Sequence[float],
    e_scale: float,
    extra: Mapping[str, Any],
    p_2q: float = 0.0,
    rng: Any | None = None,
) -> np.ndarray:
    """Single full 2^n gate-level CNOT trajectory with two-qubit depolarizing noise p_2q."""
    n = enc.n_qubits
    M, K = enc.M, enc.K
    n_states = 1 << n

    if method in ("OH-X", "DW-X", "2-spin-X", "2-spin-DC-1q", "2-spin-DC-2q"):
        psi = np.full(n_states, 1.0 / math.sqrt(n_states), dtype=np.complex128)
    elif method == "DW-XY":
        psi = prep_dw_uniform_state(M, K, p_2q=p_2q, rng=rng)
    elif method == "Simplotope-XY":
        psi = prep_simplotope_w_state(M, K, p_2q=p_2q, rng=rng)
    elif method == "2-spin-WS-LP":
        psi = prep_ws_state(np.asarray(extra["thetas"], dtype=np.float64))
    else:
        raise ValueError(f"Unknown QAOA method: {method!r}")

    if method in ("2-spin-DC-1q", "2-spin-DC-2q"):
        include_2q = method == "2-spin-DC-2q"
        stride = 4 if include_2q else 3
        omega_1q = np.asarray(extra["omega_1q"], dtype=np.float64)
        edges_2q = [(int(a), int(b), float(w)) for a, b, w in extra["edges_2q"]]
        for l in range(p):
            gamma = float(params[stride * l])
            beta = float(params[stride * l + 1])
            a1 = float(params[stride * l + 2])
            a2 = float(params[stride * l + 3]) if include_2q else 0.0
            apply_phase_separator_cnot(psi, n, enc.h, enc.J, gamma / e_scale, p_2q=p_2q, rng=rng)
            for q in range(n):
                apply_rx(psi, n, q, 2.0 * beta)
            apply_cd_layer(
                psi, n, omega_1q, edges_2q, a1, a2, include_2q=include_2q,
                p_2q=p_2q, rng=rng, use_cnot_decomp=True,
            )
    else:
        gammas = params[:p]
        betas = params[p:]
        for l in range(p):
            apply_phase_separator_cnot(
                psi, n, enc.h, enc.J, float(gammas[l]) / e_scale, p_2q=p_2q, rng=rng
            )
            if method in ("OH-X", "DW-X", "2-spin-X"):
                for q in range(n):
                    apply_rx(psi, n, q, 2.0 * float(betas[l]))
            elif method == "DW-XY":
                apply_dw_xy_mixer(psi, M, K, float(betas[l]), p_2q=p_2q, rng=rng)
            elif method == "Simplotope-XY":
                apply_simplotope_xy_mixer(psi, M, K, float(betas[l]), p_2q=p_2q, rng=rng)
            elif method == "2-spin-WS-LP":
                apply_ws_mixer(psi, np.asarray(extra["thetas"], dtype=np.float64), float(betas[l]))
    return psi


def _sample_zero_truncated_binomial(n_trials: int, p: float, rng: np.random.Generator) -> int:
    """Inverse-CDF draw from Binomial(n_trials, p) conditioned on K >= 1."""
    p_zero = (1.0 - p) ** n_trials
    denom = max(1.0 - p_zero, 1e-15)
    u = float(rng.random())
    k = 1
    pmf = n_trials * p * ((1.0 - p) ** (n_trials - 1)) / denom
    cdf = pmf
    ratio = p / max(1.0 - p, 1e-15)
    while u > cdf and k < n_trials:
        k += 1
        pmf = pmf * (n_trials - k + 1) / k * ratio
        cdf += pmf
    return k


class _ScheduledNoiseRNG:
    """Fires two-qubit depolarizing faults exclusively on pre-scheduled CNOT indices."""

    def __init__(self, hit_slots: set[int], rng: np.random.Generator) -> None:
        self.hit_slots = hit_slots
        self.rng = rng
        self.slot = 0

    def random(self) -> float:
        is_hit = self.slot in self.hit_slots
        self.slot += 1
        return 0.0 if is_hit else 1.0

    def integers(self, low: int, high: int) -> int:
        return int(self.rng.integers(low, high))


def evaluate_noisy_gate_level(
    method: str,
    enc: EncodedIsing,
    inst: PricingInstance,
    opt_profit: float,
    p: int,
    params: Sequence[float],
    e_scale: float,
    extra: Mapping[str, Any],
    p_2q: float,
    n_traj: int = 64,
    seed: int = 0,
    lookup: Mapping[str, Any] | None = None,
) -> dict[str, float]:
    """Rao-Blackwellized gate-level 15-Pauli depolarizing channel expectation
    E[P] = p_zero P_0 + (1 - p_zero) E[P | >= 1 fault].
    """
    if lookup is None:
        lookup = precompute_retail_lookup(enc, inst, opt_profit)
    psi_clean = run_gate_level_trajectory(method, enc, p, params, e_scale, extra, p_2q=0.0, rng=None)
    probs_clean = np.abs(psi_clean) ** 2
    n_cnot = compute_cnot_budget(method, enc, p)["total_cnot"]
    if p_2q <= 0.0 or n_cnot == 0:
        return metrics_from_probs(probs_clean, lookup, opt_profit)

    rng = np.random.default_rng(int(seed))
    p_zero = (1.0 - p_2q) ** n_cnot
    n_err = max(min(n_traj, 12), int(round(n_traj * (1.0 - p_zero))))
    err_sum = np.zeros(1 << enc.n_qubits, dtype=np.float64)
    for _ in range(n_err):
        k_err = _sample_zero_truncated_binomial(n_cnot, p_2q, rng)
        hits = {int(x) for x in rng.choice(n_cnot, size=k_err, replace=False)}
        sched = _ScheduledNoiseRNG(hits, rng)
        psi = run_gate_level_trajectory(method, enc, p, params, e_scale, extra, p_2q=0.5, rng=sched)
        err_sum += np.abs(psi) ** 2

    avg_probs = p_zero * probs_clean + (1.0 - p_zero) * (err_sum / float(n_err))
    return metrics_from_probs(avg_probs, lookup, opt_profit)


def _dm_apply_1q(rho: np.ndarray, n: int, q: int, U: np.ndarray) -> np.ndarray:
    """Density-matrix conjugation rho -> U_q rho U_q^dag (LSB = 0)."""
    dim = 1 << n
    stride = 1 << q
    out = rho.copy()
    v = out.reshape(-1, 2, stride, dim)
    a = v[:, 0, :, :].copy()
    b = v[:, 1, :, :].copy()
    v[:, 0, :, :] = U[0, 0] * a + U[0, 1] * b
    v[:, 1, :, :] = U[1, 0] * a + U[1, 1] * b
    v2 = out.reshape(dim, -1, 2, stride)
    a2 = v2[:, :, 0, :].copy()
    b2 = v2[:, :, 1, :].copy()
    v2[:, :, 0, :] = np.conj(U[0, 0]) * a2 + np.conj(U[0, 1]) * b2
    v2[:, :, 1, :] = np.conj(U[1, 0]) * a2 + np.conj(U[1, 1]) * b2
    return out


def _dm_apply_cnot_noisy(rho: np.ndarray, n: int, ctrl: int, targ: int, p_2q: float) -> np.ndarray:
    """Exact density-matrix CNOT followed by 15-Pauli two-qubit depolarizing Kraus channel."""
    idx0, idx1 = _get_cnot_indices(n, ctrl, targ)
    out = rho.copy()
    tmp = out[idx0, :].copy()
    out[idx0, :] = out[idx1, :]
    out[idx1, :] = tmp
    tmp = out[:, idx0].copy()
    out[:, idx0] = out[:, idx1]
    out[:, idx1] = tmp
    if p_2q <= 0.0:
        return out

    paulis = (
        np.eye(2, dtype=np.complex128),
        np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.complex128),
        np.array([[0.0, -1j], [1j, 0.0]], dtype=np.complex128),
        np.array([[1.0, 0.0], [0.0, -1.0]], dtype=np.complex128),
    )
    acc = (1.0 - p_2q) * out
    w = p_2q / 15.0
    for code in range(1, 16):
        p1, p2 = divmod(code, 4)
        tmp_r = out
        if p1 != 0:
            tmp_r = _dm_apply_1q(tmp_r, n, ctrl, paulis[p1])
        if p2 != 0:
            tmp_r = _dm_apply_1q(tmp_r, n, targ, paulis[p2])
        acc += w * tmp_r
    return acc


def evaluate_two_spin_density_matrix(
    method: str,
    enc: EncodedIsing,
    inst: PricingInstance,
    opt_profit: float,
    p: int,
    params: Sequence[float],
    e_scale: float,
    extra: Mapping[str, Any],
    p_2q: float,
    lookup: Mapping[str, Any] | None = None,
) -> dict[str, float]:
    """Exact 2^n x 2^n density-matrix Kraus evolution for two-spin QAOA (n <= 7, zero MC variance)
    (Sec. VI.C, Fig. 9(b)).
    """
    n = enc.n_qubits
    if n > 7:
        raise ValueError(f"Exact density-matrix evolution requires n <= 7, got {n}")
    if lookup is None:
        lookup = precompute_retail_lookup(enc, inst, opt_profit)

    if method == "2-spin-WS-LP":
        psi0 = prep_ws_state(np.asarray(extra["thetas"], dtype=np.float64))
    else:
        psi0 = np.full(1 << n, 1.0 / math.sqrt(1 << n), dtype=np.complex128)
    rho = np.outer(psi0, np.conj(psi0))

    def U_rx(t: float) -> np.ndarray:
        return np.array(
            [[math.cos(0.5 * t), -1j * math.sin(0.5 * t)], [-1j * math.sin(0.5 * t), math.cos(0.5 * t)]],
            dtype=np.complex128,
        )

    def U_ry(t: float) -> np.ndarray:
        return np.array(
            [[math.cos(0.5 * t), -math.sin(0.5 * t)], [math.sin(0.5 * t), math.cos(0.5 * t)]],
            dtype=np.complex128,
        )

    def U_rz(t: float) -> np.ndarray:
        return np.array(
            [[complex(math.cos(0.5 * t), -math.sin(0.5 * t)), 0.0],
             [0.0, complex(math.cos(0.5 * t), math.sin(0.5 * t))]],
            dtype=np.complex128,
        )

    H_mat = np.array([[1.0, 1.0], [1.0, -1.0]], dtype=np.complex128) / math.sqrt(2.0)
    S_mat = np.array([[1.0, 0.0], [0.0, 1j]], dtype=np.complex128)
    Sdg_mat = np.array([[1.0, 0.0], [0.0, -1j]], dtype=np.complex128)
    J_up = np.triu(enc.J, k=1)

    def apply_phase_dm(r_in: np.ndarray, gamma_eff: float) -> np.ndarray:
        r = r_in
        for q in range(n):
            if abs(enc.h[q]) > 1e-12:
                r = _dm_apply_1q(r, n, q, U_rz(-2.0 * gamma_eff * float(enc.h[q])))
        for a in range(n):
            for b in range(a + 1, n):
                jab = float(J_up[a, b])
                if abs(jab) > 1e-12:
                    r = _dm_apply_cnot_noisy(r, n, a, b, p_2q)
                    r = _dm_apply_1q(r, n, b, U_rz(2.0 * gamma_eff * jab))
                    r = _dm_apply_cnot_noisy(r, n, a, b, p_2q)
        return r

    if method in ("2-spin-DC-1q", "2-spin-DC-2q"):
        include_2q = method == "2-spin-DC-2q"
        stride = 4 if include_2q else 3
        omega_1q = np.asarray(extra["omega_1q"], dtype=np.float64)
        edges_2q = [(int(a), int(b), float(w)) for a, b, w in extra["edges_2q"]]
        for l in range(p):
            gamma = float(params[stride * l])
            beta = float(params[stride * l + 1])
            a1 = float(params[stride * l + 2])
            a2 = float(params[stride * l + 3]) if include_2q else 0.0
            rho = apply_phase_dm(rho, gamma / e_scale)
            for q in range(n):
                rho = _dm_apply_1q(rho, n, q, U_rx(2.0 * beta))
            for q in range(n):
                if abs(omega_1q[q]) > 1e-12:
                    rho = _dm_apply_1q(rho, n, q, U_ry(2.0 * a1 * float(omega_1q[q])))
            if include_2q and abs(a2) > 1e-15:
                for q1, q2, wpq in edges_2q:
                    th = a2 * wpq
                    rho = _dm_apply_1q(rho, n, q1, Sdg_mat)
                    rho = _dm_apply_1q(rho, n, q2, Sdg_mat)
                    rho = _dm_apply_1q(rho, n, q2, H_mat)
                    rho = _dm_apply_cnot_noisy(rho, n, q1, q2, p_2q)
                    rho = _dm_apply_1q(rho, n, q1, H_mat)
                    rho = _dm_apply_1q(rho, n, q1, U_rz(2.0 * th))
                    rho = _dm_apply_1q(rho, n, q2, U_rz(2.0 * th))
                    rho = _dm_apply_1q(rho, n, q1, H_mat)
                    rho = _dm_apply_cnot_noisy(rho, n, q1, q2, p_2q)
                    rho = _dm_apply_1q(rho, n, q1, S_mat)
                    rho = _dm_apply_1q(rho, n, q2, H_mat)
                    rho = _dm_apply_1q(rho, n, q2, S_mat)
    else:
        gammas = params[:p]
        betas = params[p:]
        for l in range(p):
            rho = apply_phase_dm(rho, float(gammas[l]) / e_scale)
            if method == "2-spin-X":
                for q in range(n):
                    rho = _dm_apply_1q(rho, n, q, U_rx(2.0 * float(betas[l])))
            else:
                thetas = np.asarray(extra["thetas"], dtype=np.float64)
                for q in range(n):
                    th = float(thetas[q])
                    U_ws = U_ry(th) @ U_rz(-2.0 * float(betas[l])) @ U_ry(-th)
                    rho = _dm_apply_1q(rho, n, q, U_ws)

    probs = np.maximum(np.real(np.diag(rho)), 0.0)
    probs /= max(float(np.sum(probs)), 1e-15)
    return metrics_from_probs(probs, lookup, opt_profit)


# ---------------------------------------------------------------------------
# 6. 57-Qubit IBM Heavy-Hex Lattice, SABRE Routing, Readout Noise & 1x/3x ZNE
#    (Sec. VI.B, SM Sec. S5, Fig. 8, Fig. S3, Table S4 Panels A-C)
# ---------------------------------------------------------------------------


def get_coupling_map(topology: str) -> Any:
    """Qiskit CouplingMap for All-to-All, 6x6 2D Grid (36q), or 57-qubit IBM Heavy-Hex."""
    if topology in _COUPLING_MAP_CACHE:
        return _COUPLING_MAP_CACHE[topology]
    from qiskit.transpiler import CouplingMap

    if topology == "ibm_heavy_hex":
        cm = CouplingMap.from_heavy_hex(5)
    elif topology == "grid_2d":
        cm = CouplingMap.from_grid(6, 6)
    elif topology == "all_to_all":
        cm = None
    else:
        raise ValueError(f"Unknown hardware topology: {topology!r}")
    _COUPLING_MAP_CACHE[topology] = cm
    return cm


def heavy_hex_d5_planar_layout() -> tuple[dict[int, tuple[float, float]], list[tuple[int, int]]]:
    """Regular-hexagon planar coordinates and undirected coupler list for the 57-qubit
    distance-5 IBM Heavy-Hex lattice CouplingMap.from_heavy_hex(5) (Fig. 8(a)).
    """
    cm = get_coupling_map("ibm_heavy_hex")
    edges = sorted({(min(int(u), int(v)), max(int(u), int(v))) for u, v in cm.get_edges()})

    rows = [
        [0, 37, 1, 38, 2, 39, 3, 40, 4],
        [5, 41, 6, 42, 7, 43, 8, 44, 9],
        [10, 45, 11, 46, 12, 47, 13, 48, 14],
        [15, 49, 16, 50, 17, 51, 18, 52, 19],
        [20, 53, 21, 54, 22, 55, 23, 56, 24],
    ]
    bridges = [
        (25, 0, 5), (26, 38, 42), (27, 40, 44),
        (28, 41, 45), (29, 43, 47), (30, 9, 14),
        (31, 10, 15), (32, 46, 50), (33, 48, 52),
        (34, 49, 53), (35, 51, 55), (36, 19, 24),
    ]

    s = 4.0 / math.sqrt(3.0)
    dy_row = 1.5 * s
    delta = 0.25 * s
    pos_portrait: dict[int, tuple[float, float]] = {}
    for r_idx, row in enumerate(rows):
        y_base = (4 - r_idx) * dy_row
        sgn = 1.0 if (r_idx % 2 == 0) else -1.0
        for col, q in enumerate(row):
            y_off = sgn * delta if (col % 4 == 1) else (-sgn * delta if (col % 4 == 3) else 0.0)
            pos_portrait[q] = (float(col), y_base + y_off)
    for b, u, v in bridges:
        xu, yu = pos_portrait[u]
        xv, yv = pos_portrait[v]
        pos_portrait[b] = (0.5 * (xu + xv), 0.5 * (yu + yv))

    y_max = max(p[1] for p in pos_portrait.values())
    pos_land = {q: (y_max - py, px) for q, (px, py) in pos_portrait.items()}
    return pos_land, edges


def _qiskit_append_cry_target0_1cnot(qc: Any, ctrl: int, targ: int, theta: float) -> None:
    alpha = 0.5 * (theta - math.pi)
    qc.ry(-alpha, targ)
    qc.cx(ctrl, targ)
    qc.ry(alpha, targ)


def _qiskit_append_xy_edge_2cnot(qc: Any, q1: int, q2: int, beta: float) -> None:
    hp = 0.5 * math.pi
    qc.rx(hp, q1)
    qc.rx(hp, q2)
    qc.cx(q1, q2)
    qc.h(q1)
    qc.rz(beta, q1)
    qc.rz(beta, q2)
    qc.h(q1)
    qc.cx(q1, q2)
    qc.rx(-hp, q1)
    qc.rx(-hp, q2)


def _qiskit_append_dw_xy_bond(qc: Any, base: int, d_w: int, r: int, beta: float) -> None:
    qr = base + r
    if d_w == 1:
        qc.rx(2.0 * beta, qr)
        return
    if r == 0:
        qc.rx(beta, qr)
        qc.h(qr)
        qc.cx(qr + 1, qr)
        qc.rz(beta, qr)
        qc.cx(qr + 1, qr)
        qc.h(qr)
    elif r == d_w - 1:
        qc.rx(beta, qr)
        qc.h(qr)
        qc.cx(qr - 1, qr)
        qc.rz(-beta, qr)
        qc.cx(qr - 1, qr)
        qc.h(qr)
    else:
        qc.rx(beta, qr)
        qc.h(qr)
        qc.cx(qr - 1, qr)
        qc.cx(qr + 1, qr)
        qc.rz(-beta, qr)
        qc.cx(qr + 1, qr)
        qc.cx(qr - 1, qr)
        qc.h(qr)


def build_qiskit_circuit(
    method: str,
    enc: EncodedIsing,
    p: int,
    params: Sequence[float],
    e_scale: float,
    extra: Mapping[str, Any],
    zero_tol: float = 1e-12,
) -> Any:
    """Construct Qiskit QuantumCircuit (LSB = qubit 0) for routed compilation (Sec. VI.B)."""
    from qiskit import QuantumCircuit

    n = enc.n_qubits
    M, K = enc.M, enc.K
    qc = QuantumCircuit(n)

    if method in ("OH-X", "DW-X", "2-spin-X", "2-spin-DC-1q"):
        for q in range(n):
            qc.h(q)
    elif method == "2-spin-WS-LP":
        thetas = np.asarray(extra["thetas"], dtype=np.float64)
        for q in range(n):
            qc.ry(float(thetas[q]), q)
    elif method == "DW-XY":
        d_w = K - 1
        for i in range(M):
            base = i * d_w
            qc.ry(2.0 * math.acos(1.0 / math.sqrt(K)), base)
            for r in range(1, d_w):
                _qiskit_append_cry_target0_1cnot(
                    qc, base + r - 1, base + r, 2.0 * math.acos(1.0 / math.sqrt(K - r))
                )
    elif method == "Simplotope-XY":
        for i in range(M):
            base = i * K
            qc.x(base)
            qc.ry(2.0 * math.acos(1.0 / math.sqrt(K)), base + 1)
            qc.cx(base + 1, base)
            for r in range(1, K - 1):
                _qiskit_append_cry_target0_1cnot(
                    qc, base + r, base + r + 1, 2.0 * math.acos(1.0 / math.sqrt(K - r))
                )
                qc.cx(base + r + 1, base + r)
    else:
        raise ValueError(f"Unsupported method for Qiskit routing: {method!r}")

    J_up = np.triu(enc.J, k=1)

    def append_phase(gamma_eff: float) -> None:
        for q in range(n):
            hq = float(enc.h[q])
            if abs(hq) > zero_tol:
                qc.rz(-2.0 * gamma_eff * hq, q)
        for a in range(n):
            for b in range(a + 1, n):
                jab = float(J_up[a, b])
                if abs(jab) > zero_tol:
                    qc.cx(a, b)
                    qc.rz(2.0 * gamma_eff * jab, b)
                    qc.cx(a, b)

    if method == "2-spin-DC-1q":
        omega_1q = np.asarray(extra["omega_1q"], dtype=np.float64)
        for l in range(p):
            gamma = float(params[3 * l])
            beta = float(params[3 * l + 1])
            a1 = float(params[3 * l + 2])
            append_phase(gamma / e_scale)
            for q in range(n):
                qc.rx(2.0 * beta, q)
            for q in range(n):
                wq = float(omega_1q[q])
                if abs(wq) > zero_tol:
                    qc.ry(2.0 * a1 * wq, q)
    else:
        gammas = params[:p]
        betas = params[p:]
        for l in range(p):
            append_phase(float(gammas[l]) / e_scale)
            if method in ("OH-X", "DW-X", "2-spin-X"):
                for q in range(n):
                    qc.rx(2.0 * float(betas[l]), q)
            elif method == "2-spin-WS-LP":
                thetas = np.asarray(extra["thetas"], dtype=np.float64)
                for q in range(n):
                    th = float(thetas[q])
                    qc.ry(-th, q)
                    qc.rz(-2.0 * float(betas[l]), q)
                    qc.ry(th, q)
            elif method == "DW-XY":
                d_w = K - 1
                for i in range(M):
                    base = i * d_w
                    for r in range(0, d_w, 2):
                        _qiskit_append_dw_xy_bond(qc, base, d_w, r, float(betas[l]))
                    for r in range(1, d_w, 2):
                        _qiskit_append_dw_xy_bond(qc, base, d_w, r, float(betas[l]))
            elif method == "Simplotope-XY":
                for i in range(M):
                    base = i * K
                    for k_i in range(0, K, 2):
                        _qiskit_append_xy_edge_2cnot(qc, base + k_i, base + ((k_i + 1) % K), float(betas[l]))
                    for k_i in range(1, K, 2):
                        _qiskit_append_xy_edge_2cnot(qc, base + k_i, base + ((k_i + 1) % K), float(betas[l]))
    return qc


@dataclass
class CompiledRoutedCircuit:
    """Transpiled circuit in native basis {cx, rz, sx, x} restricted to active physical qubits."""

    n_logical: int
    n_active: int
    active_phys: list[int]
    final_local_layout: list[int]
    ops: list[tuple[int, int, int, float]]
    cx_count: int
    depth_2q: int
    depth_total: int
    topology: str


def compile_circuit_for_topology(
    qc: Any,
    topology: str = "ibm_heavy_hex",
    seed_transpiler: int = 42,
) -> CompiledRoutedCircuit:
    """Qiskit SABRE transpilation (optimization_level=3, basis {cx, rz, sx, x}) onto
    All-to-All, 6x6 2D Grid, or 57-qubit IBM Heavy-Hex (Sec. VI.B).
    """
    from qiskit import transpile

    n_logical = int(qc.num_qubits)
    cm = get_coupling_map(topology)
    basis = ["cx", "rz", "sx", "x"]
    tqc = transpile(
        qc,
        coupling_map=cm,
        basis_gates=basis,
        optimization_level=3,
        seed_transpiler=int(seed_transpiler),
    )

    if tqc.layout is not None:
        final_phys = list(tqc.layout.final_index_layout(filter_ancillas=True))
    else:
        final_phys = list(range(n_logical))

    used = set(final_phys)
    for instr in tqc.data:
        for qb in instr.qubits:
            used.add(tqc.find_bit(qb).index)
    active_phys = sorted(used)
    phys_to_local = {p_idx: loc for loc, p_idx in enumerate(active_phys)}
    final_local = [phys_to_local[p_idx] for p_idx in final_phys]

    ops: list[tuple[int, int, int, float]] = []
    cx_count = 0
    for instr in tqc.data:
        name = instr.operation.name
        if name == "rz":
            q0 = phys_to_local[tqc.find_bit(instr.qubits[0]).index]
            ops.append((_OP_RZ, q0, -1, float(instr.operation.params[0])))
        elif name == "sx":
            q0 = phys_to_local[tqc.find_bit(instr.qubits[0]).index]
            ops.append((_OP_SX, q0, -1, 0.0))
        elif name == "x":
            q0 = phys_to_local[tqc.find_bit(instr.qubits[0]).index]
            ops.append((_OP_X, q0, -1, 0.0))
        elif name == "cx":
            q0 = phys_to_local[tqc.find_bit(instr.qubits[0]).index]
            q1 = phys_to_local[tqc.find_bit(instr.qubits[1]).index]
            ops.append((_OP_CX, q0, q1, 0.0))
            cx_count += 1
        elif name in ("barrier", "delay"):
            continue
        else:
            raise ValueError(f"Unexpected gate {name!r} outside basis {basis}")

    return CompiledRoutedCircuit(
        n_logical=n_logical,
        n_active=len(active_phys),
        active_phys=active_phys,
        final_local_layout=final_local,
        ops=ops,
        cx_count=cx_count,
        depth_2q=int(tqc.depth(lambda ins: ins.operation.num_qubits == 2)),
        depth_total=int(tqc.depth()),
        topology=topology,
    )


def fold_compiled_circuit_3x(compiled: CompiledRoutedCircuit) -> CompiledRoutedCircuit:
    """Local unitary gate folding CX -> CX^3 on the routed topology (lambda = 3)
    for Richardson 1x/3x ZNE (Sec. VI.B, SM Sec. S5.2).
    """
    ops_3x: list[tuple[int, int, int, float]] = []
    cx_3x = 0
    for op in compiled.ops:
        if op[0] == _OP_CX:
            ops_3x.extend((op, op, op))
            cx_3x += 3
        else:
            ops_3x.append(op)
    return CompiledRoutedCircuit(
        n_logical=compiled.n_logical,
        n_active=compiled.n_active,
        active_phys=list(compiled.active_phys),
        final_local_layout=list(compiled.final_local_layout),
        ops=ops_3x,
        cx_count=cx_3x,
        depth_2q=3 * compiled.depth_2q,
        depth_total=compiled.depth_total + 2 * compiled.depth_2q,
        topology=f"{compiled.topology}_fold3x",
    )


def extract_logical_probs(
    probs_active: np.ndarray,
    compiled: CompiledRoutedCircuit,
) -> np.ndarray:
    """Undo final SWAP permutation and marginalize any auxiliary bridge qubits."""
    n_act = compiled.n_active
    n_log = compiled.n_logical
    final_local = compiled.final_local_layout
    p_tensor = probs_active.reshape((2,) * n_act)
    logical_set = set(final_local)
    bridge = [q for q in range(n_act) if q not in logical_set]
    if bridge:
        p_tensor = np.sum(p_tensor, axis=tuple(n_act - 1 - q for q in bridge))
        remaining = [q for q in range(n_act) if q in logical_set]
        axis_of = {q: (len(remaining) - 1 - idx) for idx, q in enumerate(remaining)}
    else:
        axis_of = {q: (n_act - 1 - q) for q in range(n_act)}
    perm = [axis_of[final_local[lq]] for lq in range(n_log - 1, -1, -1)]
    return np.transpose(p_tensor, perm).reshape(1 << n_log)


def execute_compiled_trajectory(
    compiled: CompiledRoutedCircuit,
    p_2q: float = 0.0,
    rng: Any | None = None,
) -> np.ndarray:
    """Single trajectory on a transpiled routed circuit with depolarizing noise after every CX."""
    n_act = compiled.n_active
    psi = np.zeros(1 << n_act, dtype=np.complex128)
    psi[0] = 1.0
    for op_code, q0, q1, angle in compiled.ops:
        if op_code == _OP_RZ:
            apply_rz(psi, n_act, q0, angle)
        elif op_code == _OP_SX:
            apply_sx(psi, n_act, q0)
        elif op_code == _OP_X:
            apply_x(psi, n_act, q0)
        elif op_code == _OP_CX:
            apply_cnot(psi, n_act, q0, q1, p_2q=p_2q, rng=rng)
    return psi


def verify_routed_equivalence(
    compiled: CompiledRoutedCircuit,
    logical_probs: np.ndarray,
    tol: float = 5.88e-14,
) -> dict[str, Any]:
    """Verify noiseless measurement equivalence between a SABRE-routed circuit and the
    unrouted logical statevector (max error <= 5.88e-14 across the Heavy-Hex suite).
    """
    psi_routed = execute_compiled_trajectory(compiled, p_2q=0.0, rng=None)
    probs_routed = extract_logical_probs(np.abs(psi_routed) ** 2, compiled)
    max_err = float(np.max(np.abs(probs_routed - np.asarray(logical_probs, dtype=np.float64))))
    return {
        "max_prob_err": max_err,
        "tol": float(tol),
        "equivalent": bool(max_err <= tol),
    }


def _apply_1q_pauli_single(psi: np.ndarray, q: int, pauli: int) -> None:
    if pauli == 0:
        return
    view = psi.reshape(-1, 2, 1 << q)
    if pauli == 1:
        tmp = view[:, 0, :].copy()
        view[:, 0, :] = view[:, 1, :]
        view[:, 1, :] = tmp
    elif pauli == 2:
        a = view[:, 0, :].copy()
        b = view[:, 1, :].copy()
        view[:, 0, :] = -1j * b
        view[:, 1, :] = 1j * a
    elif pauli == 3:
        view[:, 1, :] *= -1.0


def _batch_apply_rz(Psi: np.ndarray, q: int, theta: float) -> None:
    p0 = complex(math.cos(0.5 * theta), -math.sin(0.5 * theta))
    p1 = complex(math.cos(0.5 * theta), math.sin(0.5 * theta))
    view = Psi.reshape(Psi.shape[0], -1, 2, 1 << q)
    view[:, :, 0, :] *= p0
    view[:, :, 1, :] *= p1


def _batch_apply_sx(Psi: np.ndarray, q: int) -> None:
    view = Psi.reshape(Psi.shape[0], -1, 2, 1 << q)
    a = view[:, :, 0, :].copy()
    b = view[:, :, 1, :].copy()
    c0 = 0.5 + 0.5j
    c1 = 0.5 - 0.5j
    view[:, :, 0, :] = c0 * a + c1 * b
    view[:, :, 1, :] = c1 * a + c0 * b


def _batch_apply_x(Psi: np.ndarray, q: int) -> None:
    view = Psi.reshape(Psi.shape[0], -1, 2, 1 << q)
    tmp = view[:, :, 0, :].copy()
    view[:, :, 0, :] = view[:, :, 1, :]
    view[:, :, 1, :] = tmp


def _batch_apply_cx(Psi: np.ndarray, n_act: int, ctrl: int, targ: int) -> None:
    B = Psi.shape[0]
    hi, lo = (ctrl, targ) if ctrl > targ else (targ, ctrl)
    view = Psi.reshape(B, 1 << (n_act - 1 - hi), 2, 1 << (hi - lo - 1), 2, 1 << lo)
    if ctrl > targ:
        tmp = view[:, :, 1, :, 0, :].copy()
        view[:, :, 1, :, 0, :] = view[:, :, 1, :, 1, :]
        view[:, :, 1, :, 1, :] = tmp
    else:
        tmp = view[:, :, 0, :, 1, :].copy()
        view[:, :, 0, :, 1, :] = view[:, :, 1, :, 1, :]
        view[:, :, 1, :, 1, :] = tmp


def execute_compiled_batch_noisy_probs(
    compiled: CompiledRoutedCircuit,
    p_2q: float,
    n_traj: int = 120,
    seed: int = 0,
    max_batch_bytes: int = 64 * 1024 * 1024,
) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized Rao-Blackwellized 15-Pauli two-qubit CX depolarizing Monte Carlo on
    a routed circuit (SM Sec. S5.1). Returns (avg_logical_probs, clean_logical_probs).
    """
    psi_clean = execute_compiled_trajectory(compiled, p_2q=0.0, rng=None)
    probs_clean = extract_logical_probs(np.abs(psi_clean) ** 2, compiled)
    n_cx = compiled.cx_count
    if p_2q <= 0.0 or n_cx == 0:
        return probs_clean.copy(), probs_clean

    p_zero = (1.0 - float(p_2q)) ** n_cx
    n_err = max(min(int(n_traj), 16), int(round(int(n_traj) * (1.0 - p_zero))))
    rng = np.random.default_rng(int(seed))

    n_act = compiled.n_active
    dim_act = 1 << n_act
    chunk_size = max(1, min(n_err, int(max_batch_bytes // max(dim_act * 16, 1))))
    err_sum = np.zeros(1 << compiled.n_logical, dtype=np.float64)

    done = 0
    while done < n_err:
        B = min(chunk_size, n_err - done)
        hits_by_cx: dict[int, list[tuple[int, int, int]]] = {}
        for b_i in range(B):
            k_err = _sample_zero_truncated_binomial(n_cx, float(p_2q), rng)
            cx_hits = rng.choice(n_cx, size=k_err, replace=False)
            p_ids = rng.integers(0, 15, size=k_err)
            for cx_idx_np, pid_np in zip(cx_hits, p_ids):
                pa, pb = _PAULI_15[int(pid_np)]
                hits_by_cx.setdefault(int(cx_idx_np), []).append((b_i, pa, pb))

        Psi = np.zeros((B, dim_act), dtype=np.complex128)
        Psi[:, 0] = 1.0
        cx_counter = 0
        for op_code, q0, q1, angle in compiled.ops:
            if op_code == _OP_RZ:
                _batch_apply_rz(Psi, q0, angle)
            elif op_code == _OP_SX:
                _batch_apply_sx(Psi, q0)
            elif op_code == _OP_X:
                _batch_apply_x(Psi, q0)
            elif op_code == _OP_CX:
                _batch_apply_cx(Psi, n_act, q0, q1)
                if cx_counter in hits_by_cx:
                    for b_i, pa, pb in hits_by_cx[cx_counter]:
                        if pa:
                            _apply_1q_pauli_single(Psi[b_i], q0, pa)
                        if pb:
                            _apply_1q_pauli_single(Psi[b_i], q1, pb)
                cx_counter += 1

        chunk_probs = np.sum(Psi.real * Psi.real + Psi.imag * Psi.imag, axis=0)
        err_sum += extract_logical_probs(chunk_probs, compiled)
        done += B

    avg_probs = p_zero * probs_clean + (1.0 - p_zero) * (err_sum / float(n_err))
    avg_probs = np.maximum(avg_probs, 0.0)
    avg_probs /= max(float(np.sum(avg_probs)), 1e-15)
    return avg_probs, probs_clean


def apply_symmetric_readout_noise(probs: np.ndarray, p_ro: float) -> np.ndarray:
    """Exact Kronecker readout bit-flip channel M^{otimes n} with
    M = [[1 - p_ro, p_ro], [p_ro, 1 - p_ro]] in O(n 2^n) time (Sec. VI.B).
    """
    p = np.asarray(probs, dtype=np.float64)
    if p_ro <= 0.0:
        return p.copy()
    if p_ro >= 1.0:
        raise ValueError(f"p_ro must lie in [0, 1), got {p_ro}")

    dim = int(p.size)
    n = int(round(math.log2(dim)))
    if (1 << n) != dim:
        raise ValueError(f"Probability length {dim} is not a power of 2")

    out = p.copy()
    q_keep = 1.0 - float(p_ro)
    q_flip = float(p_ro)
    for q in range(n):
        view = out.reshape(-1, 2, 1 << q)
        a = view[:, 0, :].copy()
        b = view[:, 1, :].copy()
        view[:, 0, :] = q_keep * a + q_flip * b
        view[:, 1, :] = q_flip * a + q_keep * b

    out = np.maximum(out, 0.0)
    s = float(np.sum(out))
    return out / s if s > 0.0 else out


def evaluate_compiled_with_readout(
    compiled: CompiledRoutedCircuit,
    lookup: Mapping[str, Any],
    opt_profit: float,
    p_2q: float,
    p_ro_list: Sequence[float] = (0.0, 0.015),
    n_traj: int = 120,
    seed: int = 0,
) -> dict[str, Any]:
    """Evaluate routed gate noise p_2q followed by exact readout channel for each p_ro."""
    probs_2q, probs_clean = execute_compiled_batch_noisy_probs(
        compiled, p_2q=float(p_2q), n_traj=int(n_traj), seed=int(seed)
    )
    by_pro: dict[str, dict[str, float]] = {}
    for p_ro in p_ro_list:
        probs_ro = apply_symmetric_readout_noise(probs_2q, float(p_ro))
        by_pro[f"ro_{p_ro:.4f}"] = metrics_from_probs(probs_ro, lookup, opt_profit)
    return {
        "p_2q": float(p_2q),
        "by_pro": by_pro,
        "probs_clean": probs_clean,
    }


def compute_richardson_zne(
    m_1x: Mapping[str, float],
    m_3x: Mapping[str, float],
    ideal_ar: float,
    shot_budgets: Sequence[int] = (256, 1024, 4096),
) -> dict[str, Any]:
    """Richardson 1x/3x zero-noise extrapolation O_ZNE = (3/2) O_1 - (1/2) O_3 and
    equal-shot variance inflation Var(O_ZNE) = (9 sigma_1^2 + sigma_3^2) / (2 N_shots)
    (Sec. VI.B, SM Sec. S5.2, Table S4 Panel C, Fig. S3(a)).
    """
    o0 = float(ideal_ar)
    o1 = float(m_1x["uncond_AR"])
    o3 = float(m_3x["uncond_AR"])
    v1 = float(m_1x["var_uncond_AR"])
    v3 = float(m_3x["var_uncond_AR"])

    o_zne = 1.5 * o1 - 0.5 * o3
    bias_raw = abs(o1 - o0)
    bias_zne = abs(o_zne - o0)
    recovery = float(1.0 - bias_zne / bias_raw) if bias_raw > 1e-12 else 0.0

    rmse_by_S: dict[str, dict[str, Any]] = {}
    for S in shot_budgets:
        sf = float(S)
        rmse_raw = math.sqrt(bias_raw * bias_raw + v1 / sf)
        var_zne = (9.0 * v1 + v3) / (2.0 * sf)
        rmse_zne = math.sqrt(bias_zne * bias_zne + var_zne)
        rmse_by_S[f"S{int(S)}"] = {
            "rmse_raw": float(rmse_raw),
            "rmse_zne": float(rmse_zne),
            "rmse_gain_raw_minus_zne": float(rmse_raw - rmse_zne),
            "zne_beats_raw": bool(rmse_zne < rmse_raw),
        }

    return {
        "ideal_ar": o0,
        "raw_1x_ar": o1,
        "fold_3x_ar": o3,
        "zne_ar": float(o_zne),
        "var_1x": v1,
        "var_3x": v3,
        "bias_raw": float(bias_raw),
        "bias_zne": float(bias_zne),
        "bias_reduction": float(bias_raw - bias_zne),
        "recovery_frac": recovery,
        "zne_improves_bias": bool(bias_zne < bias_raw),
        "rmse_by_S": rmse_by_S,
    }


# ---------------------------------------------------------------------------
# 7. Strictly Fractional-LP Stress Benchmark (Sec. VI.C, Table S4 Panel D, Fig. 9(a))
# ---------------------------------------------------------------------------


@dataclass
class RetailLinearConstraint:
    """Linear pricing constraint sum_{i=0}^{M-1} coeffs[i, k_i] <= rhs, linear in both
    two-spin binary (b_{i,0}, b_{i,1}) and domain-wall (u_{i,0}, u_{i,1}, u_{i,2}) coordinates.
    """

    name: str
    kind: str
    weights: np.ndarray
    coeffs: np.ndarray
    rhs: float


@dataclass
class ConstrainedPricingInstance:
    """Multilevel pricing instance augmented with m global linear business constraints."""

    inst: PricingInstance
    constraints: list[RetailLinearConstraint]
    halo_frac: float
    seed: int

    def is_feasible_tiers(self, k_vec: Sequence[int], tol: float = 1e-9) -> bool:
        k = np.asarray(k_vec, dtype=np.int64)
        for con in self.constraints:
            if float(np.sum(con.coeffs[np.arange(self.inst.M), k])) > con.rhs + tol:
                return False
        return True


def generate_fractional_lp_instance(
    idx: int,
    halo_frac: float,
    seed: int,
    M: int = 4,
    K: int = 4,
    density: float = 1.0,
    cross_strength: float = 2.5,
    nonadd_weight: float = 1.2,
) -> ConstrainedPricingInstance:
    """Constrained nonadditive Potts instance (K = 4, m = 3 constraints) targeting
    strictly fractional LP relaxations (0% integrality, Sec. VI.C).
    """
    if K != 4:
        raise ValueError(f"Fractional-LP benchmark requires K = 4, got {K}")
    inst = generate_potts_pricing_instance(
        M=M,
        K=K,
        density=density,
        halo_frac=halo_frac,
        cross_strength=cross_strength,
        nonadd_weight=nonadd_weight,
        seed=seed,
    )
    rng = np.random.default_rng(_det_seed(14001, idx, seed))
    d = inst.discounts
    w1 = rng.uniform(0.7, 1.4, size=M)
    w2 = rng.uniform(0.8, 1.3, size=M)
    w3 = rng.uniform(0.7, 1.4, size=M)

    B1 = float(np.sum(w1) * 0.165)
    B2 = float(np.sum(w2) * 0.48)
    B3 = float(np.sum(w3) * 0.085)

    constraints = [
        RetailLinearConstraint("disc_budget", "discount_le", w1, np.outer(w1, d), B1),
        RetailLinearConstraint("deep_cap", "deep_le", w2, np.outer(w2, (d >= 0.199).astype(float)), B2),
        RetailLinearConstraint("min_promo", "discount_ge", w3, -np.outer(w3, d), -B3),
    ]
    return ConstrainedPricingInstance(inst=inst, constraints=constraints, halo_frac=float(halo_frac), seed=int(seed))


def _constraint_linear_bits(
    con: RetailLinearConstraint,
    encoding: str,
    M: int,
    K: int,
) -> tuple[np.ndarray, float]:
    """Exact linear form a^T x <= rhs in K = 4 two-spin binary or domain-wall coordinates."""
    step = 0.10
    if encoding == "two_spin":
        a = np.zeros(2 * M, dtype=np.float64)
        for i in range(M):
            wi = float(con.weights[i])
            if con.kind == "discount_le":
                a[2 * i] = wi * 2.0 * step
                a[2 * i + 1] = wi * step
            elif con.kind == "deep_le":
                a[2 * i] = wi
            elif con.kind == "discount_ge":
                a[2 * i] = -wi * 2.0 * step
                a[2 * i + 1] = -wi * step
            else:
                raise ValueError(f"Unknown constraint kind: {con.kind!r}")
        return a, float(con.rhs)
    if encoding == "dw":
        d_w = K - 1
        a = np.zeros(M * d_w, dtype=np.float64)
        for i in range(M):
            wi = float(con.weights[i])
            if con.kind == "discount_le":
                a[i * d_w : (i + 1) * d_w] = wi * step
            elif con.kind == "deep_le":
                a[i * d_w + 1] = wi
            elif con.kind == "discount_ge":
                a[i * d_w : (i + 1) * d_w] = -wi * step
            else:
                raise ValueError(f"Unknown constraint kind: {con.kind!r}")
        return a, float(con.rhs)
    raise ValueError(f"Unsupported encoding: {encoding!r}")


def encode_constrained_unbalanced(
    cinst: ConstrainedPricingInstance,
    encoding: str = "two_spin",
    lam1_mult: float = 0.35,
    lam2_mult: float = 0.40,
) -> EncodedIsing:
    """Zero-ancilla unbalanced quadratic penalization of linear constraints on two-spin
    binary or penalty-free domain-wall coordinates (Sec. VI.C).
    """
    inst = cinst.inst
    M, K = inst.M, inst.K
    if encoding == "two_spin":
        base = encode_two_spin_binary(inst)
        enc_key = "two_spin"
    elif encoding == "dw_no_penalty":
        base = encode_domain_wall_no_penalty(inst)
        enc_key = "dw"
    else:
        raise ValueError(f"Unknown constrained encoding: {encoding!r}")

    Q = base.Q.copy()
    offset = float(base.offset)
    n = base.n_qubits

    own_span = float(np.sum(np.max(inst.pi, axis=1) - np.min(inst.pi, axis=1)))
    pair_scale = float(sum(np.max(np.abs(W_ij)) for W_ij in inst.W.values()))
    energy_scale = max(own_span + 0.5 * pair_scale, 1.0)
    lam1 = float(lam1_mult * energy_scale)
    lam2 = float(lam2_mult * energy_scale)

    for con in cinst.constraints:
        a, rhs = _constraint_linear_bits(con, enc_key, M, K)
        max_pos = float(np.sum(np.max(con.coeffs, axis=1)) - rhs)
        min_neg = float(np.sum(np.min(con.coeffs, axis=1)) - rhs)
        c_scale = max(abs(max_pos), abs(min_neg), 1e-6)
        an = a / c_scale
        rn = rhs / c_scale

        offset += -lam1 * rn + lam2 * (rn ** 2)
        for p in range(n):
            ap = float(an[p])
            if abs(ap) > 1e-15:
                Q[p, p] += (lam1 - 2.0 * lam2 * rn) * ap + lam2 * (ap ** 2)
        for p in range(n):
            ap = float(an[p])
            if abs(ap) <= 1e-15:
                continue
            for q in range(p + 1, n):
                aq = float(an[q])
                if abs(aq) > 1e-15:
                    Q[p, q] += 2.0 * lam2 * ap * aq

    Q = symmetrize_upper_qubo(Q)
    h, J, ising_off = qubo_to_ising(Q, offset)
    dr = compute_dynamic_range(h, J, J_obj=base.J)
    return EncodedIsing(
        name=f"{base.name}_unbal_m{len(cinst.constraints)}",
        M=M,
        K=K,
        n_qubits=n,
        Q=Q,
        offset=offset,
        h=h,
        J=J,
        ising_offset=ising_off,
        penalty=lam2,
        c_min_1flip=base.c_min_1flip,
        c_min_glob=base.c_min_glob,
        dr_metrics=dr,
        walsh_audit=base.walsh_audit,
        decode=base.decode,
        is_feasible=base.is_feasible,
        encode_tiers=base.encode_tiers,
    )


def _build_constrained_lp_matrices(
    cinst: ConstrainedPricingInstance,
) -> tuple[np.ndarray, csc_matrix, np.ndarray, np.ndarray, int]:
    inst = cinst.inst
    M, K = inst.M, inst.K
    edges = sorted(inst.W.keys())
    n_z = M * K
    n_tot = n_z + len(edges) * K * K

    c = np.zeros(n_tot, dtype=np.float64)
    for i in range(M):
        c[i * K : (i + 1) * K] = -inst.pi[i, :]
    for e_idx, (i, j) in enumerate(edges):
        base = n_z + e_idx * K * K
        c[base : base + K * K] = -inst.W[(i, j)].reshape(-1)

    rows: list[int] = []
    cols: list[int] = []
    vals: list[float] = []
    lb: list[float] = []
    ub: list[float] = []
    rid = 0

    for i in range(M):
        for k in range(K):
            rows.append(rid)
            cols.append(i * K + k)
            vals.append(1.0)
        lb.append(1.0)
        ub.append(1.0)
        rid += 1

    for e_idx, (i, j) in enumerate(edges):
        base = n_z + e_idx * K * K
        for a in range(K):
            for b in range(K):
                rows.append(rid)
                cols.append(base + a * K + b)
                vals.append(1.0)
            rows.append(rid)
            cols.append(i * K + a)
            vals.append(-1.0)
            lb.append(0.0)
            ub.append(0.0)
            rid += 1
        for b in range(K):
            for a in range(K):
                rows.append(rid)
                cols.append(base + a * K + b)
                vals.append(1.0)
            rows.append(rid)
            cols.append(j * K + b)
            vals.append(-1.0)
            lb.append(0.0)
            ub.append(0.0)
            rid += 1

    for con in cinst.constraints:
        for i in range(M):
            for k in range(K):
                v = float(con.coeffs[i, k])
                if abs(v) > 1e-15:
                    rows.append(rid)
                    cols.append(i * K + k)
                    vals.append(v)
        lb.append(-np.inf)
        ub.append(float(con.rhs))
        rid += 1

    A = csc_matrix((vals, (rows, cols)), shape=(rid, n_tot))
    return c, A, np.asarray(lb, dtype=np.float64), np.asarray(ub, dtype=np.float64), n_z


def solve_constrained_lp(cinst: ConstrainedPricingInstance) -> dict[str, Any]:
    """Solve pairwise-linearized LP relaxation with m retail constraints via HiGHS (Sec. VI.C)."""
    t0 = time.perf_counter()
    c, A, lb, ub, n_z = _build_constrained_lp_matrices(cinst)
    n_tot = len(c)
    res = milp(
        c=c,
        integrality=np.zeros(n_tot, dtype=int),
        bounds=Bounds(np.zeros(n_tot), np.ones(n_tot)),
        constraints=LinearConstraint(A, lb, ub),
    )
    elapsed = time.perf_counter() - t0
    if not res.success or res.x is None:
        raise RuntimeError(f"Constrained LP relaxation failed: {res.message}")

    M, K = cinst.inst.M, cinst.inst.K
    z_lp = np.clip(res.x[:n_z].reshape(M, K), 0.0, 1.0)
    z_lp /= np.maximum(np.sum(z_lp, axis=1, keepdims=True), 1e-15)

    c_star = np.zeros(2 * M, dtype=np.float64)
    for i in range(M):
        c_star[2 * i] = float(np.clip(z_lp[i, 2] + z_lp[i, 3], 0.0, 1.0))
        c_star[2 * i + 1] = float(np.clip(z_lp[i, 1] + z_lp[i, 3], 0.0, 1.0))

    max_frac_z = float(np.max(np.minimum(z_lp, 1.0 - z_lp)))
    max_frac_b = float(np.max(np.minimum(c_star, 1.0 - c_star)))
    return {
        "z_lp": z_lp,
        "c_star": c_star,
        "lp_bound": float(-res.fun),
        "is_integral_z": bool(max_frac_z < 1e-5),
        "is_integral_bits": bool(max_frac_b < 1e-5),
        "mean_frac_z": float(np.mean(np.minimum(z_lp, 1.0 - z_lp))),
        "mean_frac_bits": float(np.mean(np.minimum(c_star, 1.0 - c_star))),
        "wall_clock_s": float(elapsed),
    }


def solve_constrained_exact(cinst: ConstrainedPricingInstance) -> dict[str, Any]:
    """Exact K^M enumeration paired with exact HiGHS MILP wall-clock verification (Sec. VI.C)."""
    inst = cinst.inst
    tiers_all, profits_all = _build_feasible_energies(inst)
    feas_mask = np.array([cinst.is_feasible_tiers(tiers_all[i]) for i in range(len(tiers_all))], dtype=bool)
    n_feas = int(np.sum(feas_mask))
    if n_feas == 0:
        raise RuntimeError("Constrained instance has zero feasible states")

    feas_profits = profits_all[feas_mask]
    opt_profit = float(np.max(feas_profits))
    min_feas_profit = float(np.min(feas_profits))
    opt_idx = int(np.where(feas_mask)[0][int(np.argmax(feas_profits))])

    t0 = time.perf_counter()
    c, A, lb, ub, n_z = _build_constrained_lp_matrices(cinst)
    integ = np.zeros(len(c), dtype=int)
    integ[:n_z] = 1
    res_mip = milp(
        c=c,
        integrality=integ,
        bounds=Bounds(np.zeros(len(c)), np.ones(len(c))),
        constraints=LinearConstraint(A, lb, ub),
    )
    highs_time = time.perf_counter() - t0
    highs_profit = float(-res_mip.fun) if (res_mip.success and res_mip.x is not None) else float("nan")

    return {
        "opt_profit": opt_profit,
        "min_feas_profit": min_feas_profit,
        "opt_tiers": tiers_all[opt_idx].copy(),
        "n_feas_states": n_feas,
        "total_states": int(inst.K ** inst.M),
        "highs_profit": highs_profit,
        "highs_matches_bf": bool(abs(highs_profit - opt_profit) < 1e-6),
        "highs_wall_clock_s": float(highs_time),
        "tiers_all": tiers_all,
        "profits_all": profits_all,
        "feas_mask_tiers": feas_mask,
    }


def precompute_constrained_lookup(
    enc: EncodedIsing,
    cinst: ConstrainedPricingInstance,
    opt_profit: float,
    min_feas_profit: float,
    tol_opt: float = 1e-6,
) -> dict[str, Any]:
    """True constrained feasibility, profit, normalized AR, and optimum masks on 2^n states."""
    n = enc.n_qubits
    n_states = 1 << n
    ints = np.arange(n_states, dtype=np.uint32)
    X_all = ((ints[:, None] >> np.arange(n, dtype=np.uint32)[None, :]) & 1).astype(np.int64)

    feas_mask = np.zeros(n_states, dtype=bool)
    true_profits = np.zeros(n_states, dtype=np.float64)
    opt_mask = np.zeros(n_states, dtype=bool)
    for idx in range(n_states):
        tiers = enc.decode(X_all[idx])
        if tiers is not None and cinst.is_feasible_tiers(tiers):
            feas_mask[idx] = True
            prof = cinst.inst.evaluate_profit(tiers)
            true_profits[idx] = prof
            if prof >= opt_profit - tol_opt:
                opt_mask[idx] = True

    span = max(opt_profit - min_feas_profit, 1e-12)
    norm_feas_obs = np.where(feas_mask, (true_profits - min_feas_profit) / span, 0.0)
    return {
        "feas_mask": feas_mask,
        "true_profits": true_profits,
        "opt_mask": opt_mask,
        "min_feas_profit": float(min_feas_profit),
        "max_feas_profit": float(opt_profit),
        "norm_feas_obs": norm_feas_obs,
    }


def exact_finite_shot_metrics(
    probs: np.ndarray,
    feas_mask: np.ndarray,
    norm_feas_obs: np.ndarray,
    opt_mask: np.ndarray,
    shot_budgets: Sequence[int] = (64, 256),
) -> dict[str, float]:
    """Exact single-shot metrics and analytical best-of-S order-statistic expectations
    E[max_{s=1..S} v_{x_s}] = sum_j v_{(j)} (F_j^S - F_{j-1}^S), hit_S, and TTS_99
    (Sec. VI.C, Table S4 Panel D).
    """
    p = np.maximum(np.asarray(probs, dtype=np.float64), 0.0)
    s_tot = float(np.sum(p))
    if s_tot > 0.0:
        p = p / s_tot

    p_feas = float(np.sum(p[feas_mask]))
    p_gs = float(np.sum(p[opt_mask]))
    uncond_ar = float(np.dot(p, norm_feas_obs))
    cond_ar = float(uncond_ar / p_feas) if p_feas > 1e-12 else 0.0

    scores = np.where(feas_mask, norm_feas_obs, 0.0)
    order = np.argsort(scores, kind="mergesort")
    v_sorted = scores[order]
    cdf = np.cumsum(p[order])
    cdf[-1] = 1.0
    cdf_prev = np.empty_like(cdf)
    cdf_prev[0] = 0.0
    cdf_prev[1:] = cdf[:-1]

    out: dict[str, float] = {
        "P_feas": p_feas,
        "P_gs": p_gs,
        "cond_AR": cond_ar,
        "uncond_AR": uncond_ar,
    }
    for S in shot_budgets:
        si = int(S)
        pmf_max = np.power(cdf, si) - np.power(cdf_prev, si)
        out[f"best_AR_S{si}"] = float(np.dot(v_sorted, pmf_max))
        out[f"hit_opt_S{si}"] = float(1.0 - ((1.0 - p_gs) ** si)) if p_gs < 1.0 else 1.0
        out[f"hit_feas_S{si}"] = float(1.0 - ((1.0 - p_feas) ** si)) if p_feas < 1.0 else 1.0

    if p_gs >= 1.0 - 1e-15:
        out["tts_99"] = 1.0
    elif p_gs > 1e-15:
        out["tts_99"] = float(math.ceil(math.log(0.01) / math.log(1.0 - p_gs)))
    else:
        out["tts_99"] = float("inf")
    return out


def classical_lp_rounding_distributions(
    cinst: ConstrainedPricingInstance,
    lp_res: Mapping[str, Any],
    ws_eps: float = 0.25,
) -> dict[str, np.ndarray]:
    """Exact K^M probability distributions for classical LP rounding baselines:
    categorical LP-RR (cat.), clipped two-spin Bernoulli LP-RR (eps), deterministic
    per-SKU LP-argmax, and uniform random sampling (Sec. VI.C, Table S4 Panel D).
    """
    M, K = cinst.inst.M, cinst.inst.K
    tiers_all, _ = _build_feasible_energies(cinst.inst)
    n_states = len(tiers_all)
    z_lp = np.asarray(lp_res["z_lp"], dtype=np.float64)
    c_clip = np.clip(np.asarray(lp_res["c_star"], dtype=np.float64), ws_eps, 1.0 - ws_eps)

    p_cat = np.ones(n_states, dtype=np.float64)
    p_eps = np.ones(n_states, dtype=np.float64)
    for idx in range(n_states):
        k = tiers_all[idx]
        for i in range(M):
            ki = int(k[i])
            p_cat[idx] *= float(z_lp[i, ki])
            b0 = (ki >> 1) & 1
            b1 = ki & 1
            p_eps[idx] *= c_clip[2 * i] if b0 == 1 else (1.0 - c_clip[2 * i])
            p_eps[idx] *= c_clip[2 * i + 1] if b1 == 1 else (1.0 - c_clip[2 * i + 1])

    p_cat /= max(float(np.sum(p_cat)), 1e-15)
    p_eps /= max(float(np.sum(p_eps)), 1e-15)

    k_arg = np.argmax(z_lp, axis=1).astype(np.int64)
    idx_arg = 0
    for i in range(M):
        idx_arg = idx_arg * K + int(k_arg[i])
    p_arg = np.zeros(n_states, dtype=np.float64)
    p_arg[idx_arg] = 1.0

    return {
        "LP-RR-cat": p_cat,
        "LP-RR-eps": p_eps,
        "LP-argmax": p_arg,
        "Unif-Rand": np.full(n_states, 1.0 / n_states, dtype=np.float64),
    }


def optimize_constrained_qaoa(
    method: str,
    enc: EncodedIsing,
    cinst: ConstrainedPricingInstance,
    exact_res: Mapping[str, Any],
    p: int = 2,
    n_restarts: int = 5,
    seed: int = 0,
    warm_c_star: np.ndarray | None = None,
    ws_eps: float = 0.25,
    init_params_hint: np.ndarray | None = None,
    shot_budgets: Sequence[int] = (64, 256),
) -> dict[str, Any]:
    """Optimize QAOA parameters on the constrained unbalanced Hamiltonian and evaluate
    strictly on the true constrained pricing objective (Sec. VI.C, Table S4 Panel D).
    """
    t0 = time.perf_counter()
    inst = cinst.inst
    M, K = inst.M, inst.K
    opt_profit = float(exact_res["opt_profit"])
    min_feas_profit = float(exact_res["min_feas_profit"])
    rng = np.random.default_rng(int(seed))

    if method == "DW-XY":
        tiers_all = exact_res["tiers_all"]
        E_sub = np.array(
            [eval_qubo(enc.Q, enc.offset, enc.encode_tiers(t)) for t in tiers_all],
            dtype=np.float64,
        )
        e_scale = max(float(np.std(E_sub)), 1.0)

        def obj_dw(params: np.ndarray) -> float:
            psi = _evolve_reduced_subspace(E_sub, e_scale, M, K, params[:p], params[p:], "DW-XY")
            return float(np.dot(np.abs(psi) ** 2, E_sub))

        best_val = float("inf")
        best_params = np.zeros(2 * p, dtype=np.float64)
        for _ in range(n_restarts):
            x0 = np.concatenate([
                rng.uniform(0.05, math.pi, size=p),
                rng.uniform(0.05, 0.5 * math.pi, size=p),
            ])
            res = minimize(obj_dw, x0, method="L-BFGS-B", options={"maxiter": 45 * p, "ftol": 1e-4})
            if float(res.fun) < best_val:
                best_val = float(res.fun)
                best_params = res.x.copy()

        psi_opt = _evolve_reduced_subspace(E_sub, e_scale, M, K, best_params[:p], best_params[p:], "DW-XY")
        feas_mask = exact_res["feas_mask_tiers"]
        profits_all = exact_res["profits_all"]
        span = max(opt_profit - min_feas_profit, 1e-12)
        norm_obs = np.where(feas_mask, (profits_all - min_feas_profit) / span, 0.0)
        opt_mask = feas_mask & (profits_all >= opt_profit - 1e-6)
        return {
            "method": method,
            "p": int(p),
            "params": best_params.tolist(),
            "e_scale": float(e_scale),
            "expected_energy": float(best_val),
            "metrics": exact_finite_shot_metrics(
                np.abs(psi_opt) ** 2, feas_mask, norm_obs, opt_mask, shot_budgets=shot_budgets
            ),
            "cnot_budget": compute_cnot_budget("DW-XY", enc, p),
            "opt_wall_clock_s": float(time.perf_counter() - t0),
        }

    n = enc.n_qubits
    n_states = 1 << n
    lookup = precompute_constrained_lookup(enc, cinst, opt_profit, min_feas_profit)
    E_diag = compute_ising_diagonal(enc.h, enc.J, enc.ising_offset)
    e_scale = max(float(np.std(E_diag)), 1.0)
    E_norm = (E_diag - float(np.mean(E_diag))) / e_scale

    if method == "2-spin-X":
        psi0 = np.full(n_states, 1.0 / math.sqrt(n_states), dtype=np.complex128)
        param_dim = 2 * p

        def evolve(params: np.ndarray) -> np.ndarray:
            psi = psi0.copy()
            for l in range(p):
                psi *= np.exp(-1j * float(params[l]) * E_norm)
                for q in range(n):
                    apply_rx(psi, n, q, 2.0 * float(params[p + l]))
            return psi

        init_cands = [
            np.concatenate([rng.uniform(0.05, math.pi, size=p), rng.uniform(0.05, 0.5 * math.pi, size=p)])
            for _ in range(n_restarts)
        ]

    elif method in ("2-spin-WS-LP", "2-spin-WS-LP-inv"):
        if warm_c_star is None:
            raise ValueError(f"{method} requires warm_c_star")
        c_use = (
            1.0 - np.asarray(warm_c_star, dtype=np.float64)
            if method == "2-spin-WS-LP-inv"
            else np.asarray(warm_c_star, dtype=np.float64)
        )
        thetas = warmstart_thetas(c_use, eps=ws_eps)
        psi0 = prep_ws_state(thetas)
        param_dim = 2 * p

        def evolve(params: np.ndarray) -> np.ndarray:
            psi = psi0.copy()
            for l in range(p):
                psi *= np.exp(-1j * float(params[l]) * E_norm)
                apply_ws_mixer(psi, thetas, float(params[p + l]))
            return psi

        init_cands = [np.concatenate([np.full(p, 0.05), np.full(p, 0.05)])]
        for _ in range(max(1, n_restarts - 1)):
            init_cands.append(
                np.concatenate([rng.uniform(-math.pi, math.pi, size=p), rng.uniform(-0.5 * math.pi, 0.5 * math.pi, size=p)])
            )

    elif method in ("2-spin-DC-1q", "2-spin-DC-2q"):
        omega_1q, edges_2q = compute_agp_weights(enc.h, enc.J)
        include_2q = method == "2-spin-DC-2q"
        stride = 4 if include_2q else 3
        param_dim = stride * p
        psi0 = np.full(n_states, 1.0 / math.sqrt(n_states), dtype=np.complex128)

        def evolve(params: np.ndarray) -> np.ndarray:
            psi = psi0.copy()
            for l in range(p):
                gamma = float(params[stride * l])
                beta = float(params[stride * l + 1])
                a1 = float(params[stride * l + 2])
                a2 = float(params[stride * l + 3]) if include_2q else 0.0
                psi *= np.exp(-1j * gamma * E_norm)
                for q in range(n):
                    apply_rx(psi, n, q, 2.0 * beta)
                apply_cd_layer(psi, n, omega_1q, edges_2q, a1, a2, include_2q=include_2q)
            return psi

        init_cands = []
        if init_params_hint is not None and len(init_params_hint) == 2 * p:
            lifted = np.zeros(param_dim, dtype=np.float64)
            for l in range(p):
                lifted[stride * l] = float(init_params_hint[l])
                lifted[stride * l + 1] = float(init_params_hint[p + l])
            init_cands.append(lifted)
        agp_seed = np.zeros(param_dim, dtype=np.float64)
        for l in range(p):
            agp_seed[stride * l] = 0.3
            agp_seed[stride * l + 1] = 0.2
            agp_seed[stride * l + 2] = 0.25
            if include_2q:
                agp_seed[stride * l + 3] = 0.10
        init_cands.append(agp_seed)
        while len(init_cands) < n_restarts:
            cand = np.zeros(param_dim, dtype=np.float64)
            for l in range(p):
                cand[stride * l] = rng.uniform(0.05, math.pi)
                cand[stride * l + 1] = rng.uniform(0.05, 0.5 * math.pi)
                cand[stride * l + 2] = rng.uniform(-0.75, 0.75)
                if include_2q:
                    cand[stride * l + 3] = rng.uniform(-0.5, 0.5)
            init_cands.append(cand)
    else:
        raise ValueError(f"Unknown constrained QAOA method: {method!r}")

    def obj_fn(params: np.ndarray) -> float:
        psi = evolve(params)
        return float(np.dot(np.abs(psi) ** 2, E_diag))

    best_val = float("inf")
    best_params = np.zeros(param_dim, dtype=np.float64)
    for x0 in init_cands:
        v0 = obj_fn(x0)
        if v0 < best_val:
            best_val = v0
            best_params = x0.copy()
        res = minimize(obj_fn, x0, method="L-BFGS-B", options={"maxiter": 45 * p, "ftol": 1e-4})
        if float(res.fun) < best_val:
            best_val = float(res.fun)
            best_params = res.x.copy()

    psi_opt = evolve(best_params)
    return {
        "method": method,
        "p": int(p),
        "params": best_params.tolist(),
        "e_scale": float(e_scale),
        "expected_energy": float(best_val),
        "metrics": exact_finite_shot_metrics(
            np.abs(psi_opt) ** 2,
            lookup["feas_mask"],
            lookup["norm_feas_obs"],
            lookup["opt_mask"],
            shot_budgets=shot_budgets,
        ),
        "cnot_budget": compute_cnot_budget(method, enc, p),
        "opt_wall_clock_s": float(time.perf_counter() - t0),
    }


__all__ = [
    "CompiledRoutedCircuit",
    "ConstrainedPricingInstance",
    "RetailLinearConstraint",
    "apply_2q_depolarizing",
    "apply_cd_layer",
    "apply_cd_yz_zy_edge_cnot",
    "apply_cd_yz_zy_edge_fast",
    "apply_cnot",
    "apply_cry_target0_1cnot",
    "apply_dw_xy_bond",
    "apply_dw_xy_mixer",
    "apply_h",
    "apply_naive_xy_on_dw",
    "apply_phase_separator_cnot",
    "apply_rx",
    "apply_ry",
    "apply_rz",
    "apply_rzz_cnot",
    "apply_s",
    "apply_sdg",
    "apply_simplotope_xy_mixer",
    "apply_sx",
    "apply_symmetric_readout_noise",
    "apply_ws_mixer",
    "apply_x",
    "apply_xy_edge_cnot",
    "apply_y",
    "apply_z",
    "build_dw_xy_generators",
    "build_qiskit_circuit",
    "classical_lp_rounding_distributions",
    "compile_circuit_for_topology",
    "compute_agp_weights",
    "compute_cnot_budget",
    "compute_dla_dimension",
    "compute_gradient_variance",
    "compute_ising_diagonal",
    "compute_richardson_zne",
    "dw_valid_state_indices",
    "encode_constrained_unbalanced",
    "encode_domain_wall_no_penalty",
    "encode_one_hot_uncentered_no_penalty",
    "encode_two_spin_binary",
    "evaluate_compiled_with_readout",
    "evaluate_noisy_gate_level",
    "evaluate_two_spin_density_matrix",
    "exact_finite_shot_metrics",
    "execute_compiled_batch_noisy_probs",
    "execute_compiled_trajectory",
    "extract_logical_probs",
    "extract_lp_marginals",
    "fold_compiled_circuit_3x",
    "generate_fractional_lp_instance",
    "generate_potts_pricing_instance",
    "get_coupling_map",
    "heavy_hex_d5_planar_layout",
    "metrics_from_probs",
    "optimize_constrained_qaoa",
    "optimize_qaoa_method",
    "precompute_constrained_lookup",
    "precompute_retail_lookup",
    "prep_dw_uniform_state",
    "prep_simplotope_w_state",
    "prep_ws_state",
    "run_gate_level_trajectory",
    "solve_constrained_exact",
    "solve_constrained_lp",
    "verify_dw_xy_leakage",
    "verify_dw_xy_subspace_restriction",
    "verify_routed_equivalence",
    "verify_single_sku_dla",
    "warmstart_thetas",
]
