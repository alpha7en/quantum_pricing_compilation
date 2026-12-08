"""Sparse two-block ADMM, Pegasus/Zephyr minor embedding, and chain-break decoding
(Sec. V, Tables II and S3, Figs. 5-6, and Supplemental Material Secs. S1.3 and S4).

Conventions:
  - Constrained binary promotion objective (K = 2, Sec. V.A):
      max_{x in {0,1}^M}  Pi(x) = r^T x + x^T Q_upper x  s.t.  A x <= b,
    equivalently minimizing E_0(x) = c_0^T x + x^T W_0 x with c_0 = -r, W_0 = -Q_upper.
  - Binary-to-spin map [Eq. (2)]: x_i = (1 + s_i) / 2, s_i in {-1, +1}.
  - Sparse two-block ADMM splitting [Eq. (9)]:
      Q_sub^(k) = W_0 + diag(c_0 + lam_{k-1} + (rho_k / 2)(1 - 2 z_{k-1})),
      z_k = Pi_C(x_k + lam_{k-1} / rho_k),
      lam_k = lam_{k-1} + rho_k (x_k - z_k),
    guaranteeing W_sub^(k) = W_0 (zero slack qubits and zero added quadratic edges).
  - Three-block ADMM self-locking theorem [SM Eqs. (S13)-(S16)] with smoothing weight eta > 0.
"""
from __future__ import annotations

import math
import time
import warnings
from dataclasses import dataclass, field
from typing import Any, Callable, Mapping, Sequence

import numpy as np
from scipy import optimize, sparse

from .encodings import (
    compute_dynamic_range,
    ising_to_qubo,
    quantize_ising_active,
    qubo_to_ising,
)


def det_seed(*parts: int) -> int:
    """Deterministic 31-bit integer seed via SplitMix64 mixing."""
    z = 0x9E3779B97F4A7C15
    mask = 0xFFFFFFFFFFFFFFFF
    for part in parts:
        x = (int(part) & mask) ^ z
        x = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & mask
        x = ((x ^ (x >> 27)) * 0x94D049BB133111EB) & mask
        z = (x ^ (x >> 31)) & mask
    return int(z & 0x7FFFFFFF)


@dataclass
class LinearConstraint:
    """Linear integer constraint on x in {0, 1}^M with non-negative coefficients."""

    name: str
    coeffs: np.ndarray
    rhs: int
    sense: str = "le"

    def __post_init__(self) -> None:
        self.coeffs = np.asarray(self.coeffs, dtype=np.int64)
        self.rhs = int(self.rhs)
        if self.sense not in ("le", "ge", "eq"):
            raise ValueError(f"Unsupported constraint sense: {self.sense}")
        if np.any(self.coeffs < 0):
            raise ValueError("Constraint coefficients must be non-negative integers.")

    def lhs_value(self, x: np.ndarray) -> int:
        """Evaluate a^T x for binary vector x."""
        return int(np.dot(self.coeffs, x))

    def violation(self, x: np.ndarray) -> int:
        """Non-negative integer constraint violation v(x)."""
        val = self.lhs_value(x)
        if self.sense == "le":
            return max(0, val - self.rhs)
        if self.sense == "ge":
            return max(0, self.rhs - val)
        return abs(val - self.rhs)

    def slack_upper_bound(self) -> int:
        """Tight integer upper bound U on the inequality slack variable."""
        if self.sense == "le":
            return max(0, self.rhs)
        if self.sense == "ge":
            return max(0, int(np.sum(self.coeffs)) - self.rhs)
        return 0

    def as_le_rows(self) -> list[tuple[np.ndarray, int]]:
        """Standard inequality representation A_le x <= b_le."""
        if self.sense == "le":
            return [(self.coeffs.copy(), self.rhs)]
        if self.sense == "ge":
            return [(-self.coeffs.copy(), -self.rhs)]
        return [(self.coeffs.copy(), self.rhs), (-self.coeffs.copy(), -self.rhs)]


@dataclass
class ConstrainedBQP:
    """Mixed-sign binary promotion BQP with m linear constraints (Sec. V.A)."""

    r: np.ndarray
    Q_upper: np.ndarray
    constraints: list[LinearConstraint]
    const_offset: float = 0.0
    categories: np.ndarray | None = None
    meta: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.r = np.asarray(self.r, dtype=np.float64).copy()
        self.Q_upper = np.triu(np.asarray(self.Q_upper, dtype=np.float64), k=1).copy()
        self.n = len(self.r)
        self.M = self.n
        if self.Q_upper.shape != (self.n, self.n):
            raise ValueError("Q_upper shape mismatch.")
        self._Q_sym = self.Q_upper + self.Q_upper.T

    @property
    def c_min(self) -> np.ndarray:
        """Linear minimization coefficients c_0 = -r of E_0(x) = -Pi(x)."""
        return -self.r

    @property
    def W_min_upper(self) -> np.ndarray:
        """Strictly upper-triangular minimization couplings W_0 = -Q_upper."""
        return -self.Q_upper

    @property
    def Q_min_ut(self) -> np.ndarray:
        """Upper-triangular QUBO matrix for E_0(x) = c_0^T x + x^T W_0 x."""
        Q = self.W_min_upper.copy()
        np.fill_diagonal(Q, self.c_min)
        return Q

    def eval_profit(self, x: np.ndarray) -> float:
        """Evaluate promotion profit Pi(x) = const + r^T x + x^T Q_upper x."""
        xf = np.asarray(x, dtype=np.float64)
        return float(self.const_offset + np.dot(self.r, xf) + float(xf @ self.Q_upper @ xf))

    def eval_energy(self, x: np.ndarray) -> float:
        """Evaluate objective energy E_0(x) = -Pi(x)."""
        return -self.eval_profit(x)

    def violations(self, x: np.ndarray) -> np.ndarray:
        """Per-constraint integer violation vector v_k(x)."""
        xi = np.asarray(x, dtype=np.int64)
        return np.array([con.violation(xi) for con in self.constraints], dtype=np.int64)

    def is_feasible(self, x: np.ndarray) -> bool:
        """Return True iff x satisfies A x <= b."""
        return bool(np.all(self.violations(x) == 0))

    def total_sq_violation(self, x: np.ndarray) -> int:
        """Squared constraint violation sum_k v_k(x)^2."""
        v = self.violations(x)
        return int(np.dot(v, v))

    def standard_le_matrix(self) -> tuple[np.ndarray, np.ndarray]:
        """Standard polytope representation A_le x <= b_le."""
        rows_a: list[np.ndarray] = []
        rows_b: list[int] = []
        for con in self.constraints:
            for a_row, b_val in con.as_le_rows():
                rows_a.append(a_row)
                rows_b.append(b_val)
        if not rows_a:
            return np.zeros((0, self.n), dtype=np.int64), np.zeros(0, dtype=np.int64)
        return np.vstack(rows_a), np.array(rows_b, dtype=np.int64)

    def marginal_gains(self, x: np.ndarray) -> np.ndarray:
        """Signed marginal profit gains g_i = r_i + sum_{j != i} Q_sym[i, j] x_j."""
        xf = np.asarray(x, dtype=np.float64)
        return self.r + self._Q_sym @ xf


def generate_retail_bqp(
    M: int,
    m: int = 5,
    density: float = 0.20,
    p_halo: float = 0.40,
    seed: int = 42,
    exact_slots: bool = False,
    budget_weight_max: int = 12,
    interaction_scale: float = 1.5,
) -> ConstrainedBQP:
    """Generate a mixed-sign constrained retail promotion BQP (M SKUs, m linear constraints).

    Constraints comprise weighted promotion budget, global promotion slots,
    display capacity, category caps, and strategic minimum category quotas (Sec. V.A).
    """
    if not (3 <= m <= 8):
        raise ValueError("m must satisfy 3 <= m <= 8.")
    rng = np.random.default_rng(seed)

    n_cats = max(2, min(5, m - 1))
    categories = np.array([i % n_cats for i in range(M)], dtype=np.int64)

    r = rng.uniform(1.5, 9.5, size=M)
    loss_leader_mask = rng.random(M) < 0.15
    r[loss_leader_mask] = rng.uniform(-2.0, 0.5, size=int(np.sum(loss_leader_mask)))
    r = np.round(r, 3)

    Q_upper = np.zeros((M, M), dtype=np.float64)
    for i in range(M):
        for j in range(i + 1, M):
            if rng.random() < density:
                mag = rng.uniform(0.35, 2.2) * interaction_scale
                sign = 1.0 if rng.random() < p_halo else -1.0
                Q_upper[i, j] = round(sign * mag, 3)

    constraints: list[LinearConstraint] = []

    w_bud = rng.integers(2, budget_weight_max + 1, size=M, dtype=np.int64)
    B = max(int(np.min(w_bud)) * 2, int(round(0.42 * float(np.sum(w_bud)))))
    constraints.append(LinearConstraint("budget", w_bud, B, "le"))

    K_slots = max(2, int(round(0.42 * M)))
    constraints.append(
        LinearConstraint(
            "total_slots",
            np.ones(M, dtype=np.int64),
            K_slots,
            "eq" if exact_slots else "le",
        )
    )

    w_disp = rng.integers(1, 7, size=M, dtype=np.int64)
    U_disp = max(int(np.min(w_disp)) * 2, int(round(0.48 * float(np.sum(w_disp)))))
    constraints.append(LinearConstraint("display_cap", w_disp, U_disp, "le"))

    remaining = m - 3
    n_ge = 1 if remaining >= 1 else 0
    if remaining >= 4:
        n_ge = 2
    n_cat_caps = remaining - n_ge

    for g in range(n_cat_caps):
        cat_id = g % n_cats
        mask = (categories == cat_id).astype(np.int64)
        cat_size = int(np.sum(mask))
        cap = max(1, int(math.ceil(0.55 * cat_size)))
        constraints.append(LinearConstraint(f"cat_cap_{g}", mask, cap, "le"))

    for q in range(n_ge):
        cat_id = (n_cats - 1 - q) % n_cats
        mask = (categories == cat_id).astype(np.int64)
        cat_size = int(np.sum(mask))
        quota = max(1, min(cat_size - 1, max(1, int(math.floor(0.25 * cat_size)))))
        if exact_slots and quota * n_ge >= K_slots:
            quota = 1
        constraints.append(LinearConstraint(f"quota_ge_{q}", mask, quota, "ge"))

    return ConstrainedBQP(
        r=r,
        Q_upper=Q_upper,
        constraints=constraints,
        categories=categories,
        meta={
            "M": M,
            "m": m,
            "density": density,
            "p_halo": p_halo,
            "seed": seed,
            "exact_slots": exact_slots,
        },
    )


def compute_penalty_bounds(bqp: ConstrainedBQP) -> dict[str, Any]:
    """Analytical 1-flip, 2-flip coupled, and global penalty sufficiency thresholds."""
    Q_pos_sum = np.sum(np.maximum(0.0, bqp._Q_sym), axis=1)
    Q_neg_sum = np.sum(np.maximum(0.0, -bqp._Q_sym), axis=1)
    max_loss_drop = np.maximum(0.0, bqp.r + Q_pos_sum)
    max_loss_add = np.maximum(0.0, -bqp.r + Q_neg_sum)

    c_per: list[float] = []
    c_le_max = 0.0
    c_ge_max = 0.0
    for con in bqp.constraints:
        supp = np.nonzero(con.coeffs > 0)[0]
        if len(supp) == 0:
            c_per.append(0.0)
            continue
        if con.sense == "le":
            val = float(np.max(max_loss_drop[supp]))
            c_le_max = max(c_le_max, val)
        elif con.sense == "ge":
            val = float(np.max(max_loss_add[supp]))
            c_ge_max = max(c_ge_max, val)
        else:
            val_le = float(np.max(max_loss_drop[supp]))
            val_ge = float(np.max(max_loss_add[supp]))
            val = max(val_le, val_ge)
            c_le_max = max(c_le_max, val_le)
            c_ge_max = max(c_ge_max, val_ge)
        c_per.append(val)

    c_1flip_max = float(max(c_per)) if c_per else 0.0
    has_ge = any(con.sense in ("ge", "eq") for con in bqp.constraints)
    c_2flip = float(c_le_max + c_ge_max) if has_ge else c_1flip_max

    F_ub = float(
        bqp.const_offset
        + np.sum(np.maximum(0.0, bqp.r))
        + np.sum(np.maximum(0.0, bqp.Q_upper))
    )
    F_lb = float(
        bqp.const_offset
        + np.sum(np.minimum(0.0, bqp.r))
        + np.sum(np.minimum(0.0, bqp.Q_upper))
    )
    return {
        "C_1flip_per_con": c_per,
        "C_1flip_max": c_1flip_max,
        "C_2flip_coupled": c_2flip,
        "C_global_ub": max(1.0, F_ub - F_lb),
    }


def _add_quadratic_penalty_strict_upper(
    Q_ut: np.ndarray,
    alpha: np.ndarray,
    beta0: float,
    weight: float,
) -> float:
    """Accumulate weight * (alpha^T z - beta0)^2 into upper-triangular Q_ut (v > u)."""
    nz = np.nonzero(np.abs(alpha) > 1e-15)[0]
    for pos, u in enumerate(nz):
        au = float(alpha[u])
        Q_ut[u, u] += weight * (au * au - 2.0 * beta0 * au)
        for v in nz[pos + 1 :]:
            av = float(alpha[v])
            Q_ut[u, v] += weight * (2.0 * au * av)
    return float(weight * beta0 * beta0)


def _bounded_binary_weights(U: int) -> np.ndarray:
    """Minimal-bit binary weights spanning [0, U] for inequality slack encoding."""
    if U <= 0:
        return np.zeros(0, dtype=np.int64)
    n_bits = int(math.floor(math.log2(U))) + 1
    weights = np.array([1 << r for r in range(n_bits - 1)], dtype=np.int64)
    rem = U - ((1 << (n_bits - 1)) - 1)
    return np.append(weights, np.int64(rem))


def build_slack_qubo(
    bqp: ConstrainedBQP,
    C_weights: Sequence[float] | None = None,
    safety: float = 1.05,
    mode: str = "2flip",
) -> tuple[np.ndarray, float, dict[str, Any]]:
    """Binary-slack quadratic penalty QUBO E_0(x) + sum_k C_k (a_k^T x +/- s_k - b_k)^2."""
    bounds = compute_penalty_bounds(bqp)
    if C_weights is None:
        if mode == "1flip":
            base = [max(1.0, c) * safety for c in bounds["C_1flip_per_con"]]
        elif mode == "uniform_1flip":
            val = max(1.0, bounds["C_1flip_max"]) * safety
            base = [val] * len(bqp.constraints)
        elif mode == "2flip":
            val = max(1.0, bounds["C_2flip_coupled"]) * safety
            base = [val] * len(bqp.constraints)
        elif mode == "global":
            val = max(1.0, bounds["C_global_ub"]) * safety
            base = [val] * len(bqp.constraints)
        else:
            raise ValueError(f"Unknown slack penalty mode: {mode}")
        C_vec = np.asarray(base, dtype=np.float64)
    else:
        C_vec = np.asarray(C_weights, dtype=np.float64)

    slack_blocks: list[tuple[int, int, np.ndarray, LinearConstraint]] = []
    n_slack = 0
    for con in bqp.constraints:
        bw = _bounded_binary_weights(con.slack_upper_bound())
        slack_blocks.append((bqp.n + n_slack, len(bw), bw, con))
        n_slack += len(bw)

    N_tot = bqp.n + n_slack
    Q_ut = np.zeros((N_tot, N_tot), dtype=np.float64)
    Q_ut[: bqp.n, : bqp.n] = bqp.Q_min_ut
    const = -float(bqp.const_offset)

    for k, (offset, n_bits, bw, con) in enumerate(slack_blocks):
        alpha = np.zeros(N_tot, dtype=np.float64)
        alpha[: bqp.n] = con.coeffs.astype(np.float64)
        if con.sense == "le" and n_bits > 0:
            alpha[offset : offset + n_bits] = bw.astype(np.float64)
        elif con.sense == "ge" and n_bits > 0:
            alpha[offset : offset + n_bits] = -bw.astype(np.float64)
        const += _add_quadratic_penalty_strict_upper(Q_ut, alpha, float(con.rhs), float(C_vec[k]))

    n_edges = int(np.sum(np.abs(np.triu(Q_ut, k=1)) > 1e-12))
    return Q_ut, const, {
        "n_orig": bqp.n,
        "n_slack": n_slack,
        "n_total": N_tot,
        "n_edges": n_edges,
        "C_weights": C_vec.tolist(),
    }


def build_unbalanced_qubo(
    bqp: ConstrainedBQP,
    lam1: Sequence[float],
    lam2: Sequence[float],
) -> tuple[np.ndarray, float, dict[str, Any]]:
    """Slack-free unbalanced penalization QUBO (Montanez-Barrera et al., 2024).

    For each inequality h_k(x) >= 0, adds -lam1_k h_k(x) + lam2_k h_k(x)^2 to E_0(x).
    """
    Q_ut = bqp.Q_min_ut.copy()
    const = -float(bqp.const_offset)

    for k, con in enumerate(bqp.constraints):
        l1 = float(lam1[k])
        l2 = float(lam2[k])
        a = con.coeffs.astype(np.float64)
        nz = np.nonzero(a != 0.0)[0]
        if con.sense == "le":
            const += -l1 * float(con.rhs)
            Q_ut[nz, nz] += l1 * a[nz]
            const += _add_quadratic_penalty_strict_upper(Q_ut, a, float(con.rhs), l2)
        elif con.sense == "ge":
            const += l1 * float(con.rhs)
            Q_ut[nz, nz] -= l1 * a[nz]
            const += _add_quadratic_penalty_strict_upper(Q_ut, a, float(con.rhs), l2)
        else:
            const += _add_quadratic_penalty_strict_upper(Q_ut, a, float(con.rhs), l2)

    n_edges = int(np.sum(np.abs(np.triu(Q_ut, k=1)) > 1e-12))
    return Q_ut, const, {"n_total": bqp.n, "n_slack": 0, "n_edges": n_edges}


def exact_bruteforce_bqp(bqp: ConstrainedBQP) -> dict[str, Any]:
    """Exact 2^M enumeration of constrained binary optimum for M <= 20."""
    if bqp.n > 20:
        raise ValueError("Exact enumeration is restricted to M <= 20.")
    n = bqp.n
    V = 1 << n
    idx = np.arange(V, dtype=np.uint32)
    X = ((idx[:, None] >> np.arange(n, dtype=np.uint32)) & 1).astype(np.int64)
    Xf = X.astype(np.float64)
    F_all = bqp.const_offset + Xf @ bqp.r + np.sum((Xf @ bqp.Q_upper) * Xf, axis=1)

    sq_viol = np.zeros(V, dtype=np.int64)
    for con in bqp.constraints:
        lhs = X @ con.coeffs
        if con.sense == "le":
            v = np.maximum(0, lhs - con.rhs)
        elif con.sense == "ge":
            v = np.maximum(0, con.rhs - lhs)
        else:
            v = np.abs(lhs - con.rhs)
        sq_viol += v * v

    feas_mask = sq_viol == 0
    if not np.any(feas_mask):
        return {"feasible_count": 0, "F_star": None, "x_star": None}

    feas_idx = np.nonzero(feas_mask)[0]
    best_idx = int(feas_idx[int(np.argmax(F_all[feas_idx]))])
    return {
        "feasible_count": int(np.sum(feas_mask)),
        "F_star": float(F_all[best_idx]),
        "x_star": X[best_idx].copy(),
    }


def solve_highs_milp(
    bqp: ConstrainedBQP,
    time_limit: float = 10.0,
) -> dict[str, Any]:
    """Exact single-threaded HiGHS MILP reference via sign-aware Fortet/McCormick linearization."""
    t0 = time.perf_counter()
    n = bqp.n
    edges_i, edges_j = np.nonzero(np.abs(bqp.Q_upper) > 1e-12)
    n_edges = len(edges_i)
    n_vars = n + n_edges

    c_obj = np.zeros(n_vars, dtype=np.float64)
    c_obj[:n] = -bqp.r
    for e_idx, (i, j) in enumerate(zip(edges_i, edges_j)):
        c_obj[n + e_idx] = -float(bqp.Q_upper[i, j])

    integrality = np.zeros(n_vars, dtype=np.int8)
    integrality[:n] = 1

    rows: list[int] = []
    cols: list[int] = []
    vals: list[float] = []
    rhs_lb: list[float] = []
    rhs_ub: list[float] = []
    row_id = 0

    for con in bqp.constraints:
        nz = np.nonzero(con.coeffs > 0)[0]
        for j in nz:
            rows.append(row_id)
            cols.append(int(j))
            vals.append(float(con.coeffs[j]))
        if con.sense == "le":
            rhs_lb.append(-np.inf)
            rhs_ub.append(float(con.rhs))
        elif con.sense == "ge":
            rhs_lb.append(float(con.rhs))
            rhs_ub.append(np.inf)
        else:
            rhs_lb.append(float(con.rhs))
            rhs_ub.append(float(con.rhs))
        row_id += 1

    for e_idx, (i, j) in enumerate(zip(edges_i, edges_j)):
        y_col = n + e_idx
        q_val = float(bqp.Q_upper[i, j])
        if q_val > 0.0:
            rows.extend([row_id, row_id])
            cols.extend([y_col, int(i)])
            vals.extend([1.0, -1.0])
            rhs_lb.append(-np.inf)
            rhs_ub.append(0.0)
            row_id += 1

            rows.extend([row_id, row_id])
            cols.extend([y_col, int(j)])
            vals.extend([1.0, -1.0])
            rhs_lb.append(-np.inf)
            rhs_ub.append(0.0)
            row_id += 1
        else:
            rows.extend([row_id, row_id, row_id])
            cols.extend([int(i), int(j), y_col])
            vals.extend([1.0, 1.0, -1.0])
            rhs_lb.append(-np.inf)
            rhs_ub.append(1.0)
            row_id += 1

    A_sp = sparse.csc_matrix((vals, (rows, cols)), shape=(row_id, n_vars), dtype=np.float64)
    lin_con = optimize.LinearConstraint(A_sp, np.asarray(rhs_lb), np.asarray(rhs_ub))
    bounds = optimize.Bounds(np.zeros(n_vars), np.ones(n_vars))

    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Unrecognized options detected.*threads")
        res = optimize.milp(
            c=c_obj,
            integrality=integrality,
            bounds=bounds,
            constraints=lin_con,
            options={"time_limit": float(time_limit), "mip_rel_gap": 1e-9, "presolve": True, "threads": 1},
        )

    wall = time.perf_counter() - t0
    if res.x is not None:
        x_sol = np.round(res.x[:n]).astype(np.int64)
        feas = bqp.is_feasible(x_sol)
        profit = bqp.eval_profit(x_sol) if feas else float("nan")
        dual_bound = (
            float(bqp.const_offset - res.mip_dual_bound)
            if getattr(res, "mip_dual_bound", None) is not None
            else profit
        )
        mip_gap = float(res.mip_gap) if getattr(res, "mip_gap", None) is not None else 0.0
    else:
        x_sol = np.zeros(n, dtype=np.int64)
        feas = False
        profit = float("nan")
        dual_bound = float("nan")
        mip_gap = float("inf")

    return {
        "x": x_sol,
        "feasible": feas,
        "profit": profit,
        "dual_bound": dual_bound,
        "mip_gap": mip_gap,
        "optimal": bool(res.status == 0 and feas),
        "wall_clock_s": float(wall),
    }


# ---------------------------------------------------------------------------
# Convex polytope projection Pi_C and McCormick LP dual warm-start (Sec. V.A)
# ---------------------------------------------------------------------------


def project_onto_polytope(
    v: np.ndarray,
    A_le: np.ndarray,
    b_le: np.ndarray,
    mu_init: np.ndarray | None = None,
    tol: float = 1e-8,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact Euclidean projection z* = argmin_{z in [0,1]^M, A z <= b} 0.5 ||z - v||_2^2.

    Evaluated via the m-dimensional concave dual:
        max_{mu >= 0}  0.5 ||z(mu) - v||_2^2 + mu^T (A z(mu) - b),
        z(mu) = clip(v - A^T mu, 0, 1),   grad g(mu) = A z(mu) - b   (Sec. V.A).
    """
    v_arr = np.asarray(v, dtype=np.float64)
    A = np.asarray(A_le, dtype=np.float64)
    b = np.asarray(b_le, dtype=np.float64)
    m_rows = A.shape[0]

    z_clip = np.clip(v_arr, 0.0, 1.0)
    if m_rows == 0 or float(np.max(A @ z_clip - b)) <= tol:
        return z_clip, np.zeros(m_rows, dtype=np.float64)

    AT = A.T

    def neg_dual_and_grad(mu: np.ndarray) -> tuple[float, np.ndarray]:
        z = np.clip(v_arr - AT @ mu, 0.0, 1.0)
        diff = z - v_arr
        res = A @ z - b
        g_val = 0.5 * float(np.dot(diff, diff)) + float(np.dot(mu, res))
        return -g_val, -res

    mu0 = (
        np.maximum(0.0, np.asarray(mu_init, dtype=np.float64))
        if mu_init is not None and len(mu_init) == m_rows
        else np.zeros(m_rows, dtype=np.float64)
    )
    opt = optimize.minimize(
        neg_dual_and_grad,
        mu0,
        method="L-BFGS-B",
        jac=True,
        bounds=[(0.0, None)] * m_rows,
        options={"ftol": 1e-14, "gtol": 1e-11, "maxiter": 250},
    )
    mu_star = np.maximum(0.0, opt.x)
    z_star = np.clip(v_arr - AT @ mu_star, 0.0, 1.0)
    max_viol = float(np.max(A @ z_star - b))

    if max_viol > max(tol, 1e-6):
        import cvxpy as cp

        z_var = cp.Variable(len(v_arr))
        con_le = A @ z_var <= b
        prob = cp.Problem(
            cp.Minimize(0.5 * cp.sum_squares(z_var - v_arr)),
            [z_var >= 0.0, z_var <= 1.0, con_le],
        )
        prob.solve(solver=cp.CLARABEL, tol_gap_abs=1e-9, tol_gap_rel=1e-9, tol_feas=1e-9)
        if z_var.value is not None:
            z_star = np.clip(np.asarray(z_var.value, dtype=np.float64), 0.0, 1.0)
            if con_le.dual_value is not None:
                mu_star = np.maximum(0.0, np.asarray(con_le.dual_value, dtype=np.float64).ravel())

    return z_star, mu_star


def solve_mccormick_lp(bqp: ConstrainedBQP) -> dict[str, Any]:
    """McCormick bilinear-envelope LP relaxation yielding warm-start (z_0, lam_0) (Sec. V.A).

    Returns z_0 = x_LP in C, shadow prices mu_LP >= 0, lam_0 = A^T mu_LP,
    the LP upper bound on profit, and elapsed wall-clock time.
    """
    t0 = time.perf_counter()
    n = bqp.n
    A_le_int, b_le_int = bqp.standard_le_matrix()
    A_le = A_le_int.astype(np.float64)
    b_le = b_le_int.astype(np.float64)
    m_le = A_le.shape[0]

    edges_i, edges_j = np.nonzero(np.abs(bqp.Q_upper) > 1e-12)
    n_edges = len(edges_i)
    n_vars = n + n_edges

    c_obj = np.zeros(n_vars, dtype=np.float64)
    c_obj[:n] = -bqp.r
    for e_idx, (i, j) in enumerate(zip(edges_i, edges_j)):
        c_obj[n + e_idx] = -float(bqp.Q_upper[i, j])

    rows: list[int] = []
    cols: list[int] = []
    vals: list[float] = []
    b_ub: list[float] = []
    row_id = 0

    for k in range(m_le):
        nz = np.nonzero(np.abs(A_le[k]) > 1e-15)[0]
        for j in nz:
            rows.append(row_id)
            cols.append(int(j))
            vals.append(float(A_le[k, j]))
        b_ub.append(float(b_le[k]))
        row_id += 1

    for e_idx, (i, j) in enumerate(zip(edges_i, edges_j)):
        y_col = n + e_idx
        q_val = float(bqp.Q_upper[i, j])
        if q_val > 0.0:
            rows.extend([row_id, row_id])
            cols.extend([y_col, int(i)])
            vals.extend([1.0, -1.0])
            b_ub.append(0.0)
            row_id += 1

            rows.extend([row_id, row_id])
            cols.extend([y_col, int(j)])
            vals.extend([1.0, -1.0])
            b_ub.append(0.0)
            row_id += 1
        else:
            rows.extend([row_id, row_id, row_id])
            cols.extend([int(i), int(j), y_col])
            vals.extend([1.0, 1.0, -1.0])
            b_ub.append(1.0)
            row_id += 1

    A_ub = sparse.csc_matrix((vals, (rows, cols)), shape=(row_id, n_vars), dtype=np.float64)
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Unrecognized options detected.*threads")
        res = optimize.linprog(
            c=c_obj,
            A_ub=A_ub,
            b_ub=np.asarray(b_ub, dtype=np.float64),
            bounds=(0.0, 1.0),
            method="highs",
            options={"threads": 1},
        )
    wall = time.perf_counter() - t0

    if res.success and res.x is not None:
        x_lp = np.clip(np.asarray(res.x[:n], dtype=np.float64), 0.0, 1.0)
        marg = getattr(res.ineqlin, "marginals", None)
        if marg is not None and len(marg) >= m_le:
            mu_le = np.maximum(0.0, -np.asarray(marg[:m_le], dtype=np.float64))
        else:
            mu_le = np.zeros(m_le, dtype=np.float64)
        lam0 = A_le.T @ mu_le if m_le > 0 else np.zeros(n, dtype=np.float64)
        lp_bound_profit = float(bqp.const_offset - float(res.fun))
    else:
        x_lp, _ = project_onto_polytope(np.full(n, 0.5), A_le, b_le)
        mu_le = np.zeros(m_le, dtype=np.float64)
        lam0 = np.zeros(n, dtype=np.float64)
        lp_bound_profit = float("nan")

    return {
        "success": bool(res.success),
        "x_lp": x_lp,
        "mu_le": mu_le,
        "lam0": lam0,
        "lp_bound_profit": lp_bound_profit,
        "wall_clock_s": float(wall),
    }


def deduct_preprocessing_budget(
    total_budget_s: float,
    prep_time_s: float,
    min_remaining_s: float = 0.0,
) -> float:
    """Remaining wall-clock budget after strictly deducting preprocessing time (Sec. V.A)."""
    return float(max(float(min_remaining_s), float(total_budget_s) - float(prep_time_s)))


# ---------------------------------------------------------------------------
# Sparse two-block ADMM [Eq. (9)] and 3-block self-locking [SM Eqs. (S13)-(S16)]
# ---------------------------------------------------------------------------


def build_admm_2block_qubo(
    bqp: ConstrainedBQP,
    z: np.ndarray,
    lam: np.ndarray,
    rho: float,
) -> tuple[np.ndarray, float]:
    """Sparse Block-1 QUBO matrix Q_sub^(k) for two-block ADMM [Eq. (9)].

    Using x_i^2 = x_i on {0, 1}^M:
        Q_sub^(k) = W_0 + diag(c_0 + lam_{k-1} + (rho_k / 2)(1 - 2 z_{k-1})),
        const_sub = -const_offset + (rho_k / 2) ||z_{k-1}||_2^2.
    Guarantees W_sub^(k) = W_0 (zero slack qubits and zero added edges).
    """
    z_arr = np.asarray(z, dtype=np.float64)
    lam_arr = np.asarray(lam, dtype=np.float64)
    q_diag = bqp.c_min + lam_arr + 0.5 * float(rho) * (1.0 - 2.0 * z_arr)
    Q_sub = bqp.W_min_upper.copy()
    np.fill_diagonal(Q_sub, q_diag)
    const_sub = -float(bqp.const_offset) + 0.5 * float(rho) * float(np.dot(z_arr, z_arr))
    return Q_sub, const_sub


def admm_3block_lagrangian(
    bqp: ConstrainedBQP,
    x: np.ndarray,
    z: np.ndarray,
    y: np.ndarray,
    lam: np.ndarray,
    rho: float,
    eta: float,
) -> float:
    """Three-block ADMM augmented Lagrangian L_rho(x, z, y, lam) [SM Eq. (S13)]."""
    xf = np.asarray(x, dtype=np.float64)
    zf = np.asarray(z, dtype=np.float64)
    yf = np.asarray(y, dtype=np.float64)
    lf = np.asarray(lam, dtype=np.float64)
    res = xf - zf - yf
    return float(
        bqp.eval_energy(xf)
        + 0.5 * float(eta) * float(np.dot(yf, yf))
        + float(np.dot(lf, res))
        + 0.5 * float(rho) * float(np.dot(res, res))
    )


def admm_3block_linear_field(
    c0: np.ndarray,
    z: np.ndarray,
    lam: np.ndarray,
    rho: float,
    eta: float,
) -> np.ndarray:
    """Three-block ADMM Block-1 linear field q_i^(k) after eliminating y = lam / eta [SM Eq. (S14)].

    q_i^(k) = c_{0,i} + (1 - rho / eta) lam_{k-1,i} + (rho / 2)(1 - 2 z_{k-1,i}).
    In the two-block limit eta -> inf, (1 - rho / eta) -> +1 [Eq. (9)].
    """
    c0_arr = np.asarray(c0, dtype=np.float64)
    z_arr = np.asarray(z, dtype=np.float64)
    lam_arr = np.asarray(lam, dtype=np.float64)
    dual_prefactor = 1.0 if not math.isfinite(float(eta)) else (1.0 - float(rho) / float(eta))
    return c0_arr + dual_prefactor * lam_arr + 0.5 * float(rho) * (1.0 - 2.0 * z_arr)


def verify_admm_3block_self_locking(
    bqp: ConstrainedBQP,
    x_infeas: np.ndarray,
    rho: float,
    eta: float,
    tol: float = 1e-7,
) -> dict[str, Any]:
    """Analytical and numerical check of the 3-block ADMM self-locking theorem [SM Eqs. (S13)-(S16)].

    Given an infeasible binary state x in {0, 1}^M \\ F, constructs the candidate fixed point
    z = Pi_C(x), y = x - z, lam = eta (x - z), and verifies:
      1. Dual identity lam = eta y and exact variational-inequality invariance of (z, y, lam);
      2. Coordinate step identity (q_i - c_{0,i})(x'_i - x_i) = rho (1/2 - (eta/rho)|x_i - z_i|) [Eq. (S15)];
      3. Strict locking lower bound L_rho(x', z, y, lam) - L_rho(x, z, y, lam) >= sum_{i in S_neq} [rho(1/2 - (eta/rho) delta_inf) - L_0] > 0
         whenever rho > 2 (eta delta_inf(x) + L_0) [Eq. (S16)].
    """
    x = np.asarray(x_infeas, dtype=np.int64)
    if bqp.is_feasible(x):
        raise ValueError("x_infeas must be infeasible for the self-locking fixed-point test.")
    if eta <= 0.0 or not math.isfinite(float(eta)):
        raise ValueError("Finite smoothing weight eta > 0 is required for 3-block ADMM.")

    A_le_int, b_le_int = bqp.standard_le_matrix()
    A_le = A_le_int.astype(np.float64)
    b_le = b_le_int.astype(np.float64)

    xf = x.astype(np.float64)
    z, _ = project_onto_polytope(xf, A_le, b_le)
    y = xf - z
    lam = float(eta) * y
    delta_inf = float(np.max(np.abs(xf - z)))

    W_sym = np.abs(bqp.W_min_upper + bqp.W_min_upper.T)
    L0 = float(np.max(np.abs(bqp.c_min) + np.sum(W_sym, axis=1)))
    rho_lock_threshold = 2.0 * (float(eta) * delta_inf + L0)
    dual_prefactor = 1.0 - float(rho) / float(eta)

    # Exact stationarity of Blocks 2, 3, and 4 at (x, z, y, lam)
    z_next, _ = project_onto_polytope(xf - y + lam / float(rho), A_le, b_le)
    y_next = (lam + float(rho) * (xf - z_next)) / (float(eta) + float(rho))
    lam_next = lam + float(rho) * (xf - z_next - y_next)

    z_fixed_err = float(np.max(np.abs(z_next - z)))
    y_fixed_err = float(np.max(np.abs(y_next - y)))
    lam_fixed_err = float(np.max(np.abs(lam_next - lam)))
    lam_eta_y_err = float(np.max(np.abs(lam_next - float(eta) * y_next)))

    # Eq. (S14) linear field and Eq. (S15) per-coordinate step identity
    q = admm_3block_linear_field(bqp.c_min, z, lam, rho=float(rho), eta=float(eta))
    x_flip = 1 - x
    lhs_s15 = (q - bqp.c_min) * (x_flip - x).astype(np.float64)
    rhs_s15 = float(rho) * (0.5 - (float(eta) / float(rho)) * np.abs(xf - z))
    s15_max_err = float(np.max(np.abs(lhs_s15 - rhs_s15)))

    # Eq. (S16) lower bound verification on all 2^M states (M <= 14) or all 1-flips (M > 14)
    L_x = admm_3block_lagrangian(bqp, x, z, y, lam, rho=float(rho), eta=float(eta))
    per_bit_lb = float(rho) * (0.5 - (float(eta) / float(rho)) * delta_inf) - L0

    Q_sub = bqp.W_min_upper.copy()
    np.fill_diagonal(Q_sub, q)
    const_sub = -float(bqp.const_offset) + 0.5 * float(rho) * float(np.dot(z + y, z + y))

    if bqp.n <= 14:
        x_opt_b1, _ = solve_qubo_exact(Q_sub, const_sub)
        is_unique_b1_min = bool(np.array_equal(x_opt_b1, x))
        V = 1 << bqp.n
        idx = np.arange(V, dtype=np.uint32)
        X_all = ((idx[:, None] >> np.arange(bqp.n, dtype=np.uint32)[None, :]) & 1).astype(np.float64)
        E0_all = -bqp.const_offset + X_all @ bqp.c_min + np.sum((X_all @ bqp.W_min_upper) * X_all, axis=1)
        res_all = X_all - (z + y)[None, :]
        L_all = (
            E0_all
            + 0.5 * float(eta) * float(np.dot(y, y))
            + res_all @ lam
            + 0.5 * float(rho) * np.sum(res_all * res_all, axis=1)
        )
        hamming = np.sum(X_all != xf[None, :], axis=1)
        non_self = hamming > 0
        diffs = L_all[non_self] - L_x
        lbs = hamming[non_self] * per_bit_lb
        s16_min_margin = float(np.min(diffs - lbs))
        min_lagrangian_gap = float(np.min(diffs))
    else:
        diffs_1 = []
        for i in range(bqp.n):
            xc = x.copy()
            xc[i] = 1 - xc[i]
            diffs_1.append(admm_3block_lagrangian(bqp, xc, z, y, lam, rho=float(rho), eta=float(eta)) - L_x)
        min_lagrangian_gap = float(min(diffs_1))
        s16_min_margin = float(min(diffs_1) - per_bit_lb)
        is_unique_b1_min = bool(min_lagrangian_gap > 0.0)

    condition_met = bool(float(rho) > rho_lock_threshold)
    self_locked = bool(
        is_unique_b1_min
        and z_fixed_err <= tol
        and y_fixed_err <= tol
        and lam_fixed_err <= tol * max(1.0, float(eta))
        and min_lagrangian_gap > 0.0
    )

    return {
        "dual_prefactor": float(dual_prefactor),
        "delta_inf": delta_inf,
        "L0": L0,
        "rho": float(rho),
        "eta": float(eta),
        "rho_lock_threshold": float(rho_lock_threshold),
        "sufficient_condition_met": condition_met,
        "z_fixed_err": z_fixed_err,
        "y_fixed_err": y_fixed_err,
        "lam_fixed_err": lam_fixed_err,
        "lam_eta_y_err": lam_eta_y_err,
        "eq_s15_max_err": s15_max_err,
        "eq_s16_per_bit_lb": float(per_bit_lb),
        "eq_s16_min_margin": s16_min_margin,
        "min_lagrangian_gap": min_lagrangian_gap,
        "is_self_locked_fixed_point": self_locked,
    }


# ---------------------------------------------------------------------------
# Shared inner QUBO solvers and equal-wall-clock tournament wrappers (Sec. V.B)
# ---------------------------------------------------------------------------


def solve_qubo_exact(Q_ut: np.ndarray, const: float = 0.0) -> tuple[np.ndarray, float]:
    """Exact 2^M brute-force minimization of upper-triangular QUBO for M <= 14."""
    Q_arr = np.triu(np.asarray(Q_ut, dtype=np.float64))
    n = Q_arr.shape[0]
    if n > 14:
        raise ValueError(f"Exact QUBO enumeration limited to M <= 14, got {n}.")
    V = 1 << n
    idx = np.arange(V, dtype=np.uint32)
    X = ((idx[:, None] >> np.arange(n, dtype=np.uint32)[None, :]) & 1).astype(np.float64)
    diag = np.diag(Q_arr)
    W = np.triu(Q_arr, k=1)
    E = float(const) + X @ diag + np.sum((X @ W) * X, axis=1)
    best_i = int(np.argmin(E))
    return X[best_i].astype(np.int64), float(E[best_i])


def solve_qubo_sa(
    Q_ut: np.ndarray,
    const: float = 0.0,
    time_budget: float = 0.15,
    seed: int = 0,
    n_reads: int | None = None,
    sweeps_per_read: int = 120,
    x_init: np.ndarray | None = None,
) -> dict[str, Any]:
    """Single-threaded simulated annealing with O(M) incremental local-field updates.

    Shared identically across admm_2block, al_qubo, unbal_qubo, and slack_qubo (Sec. V.B).
    """
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)
    Q_arr = np.triu(np.asarray(Q_ut, dtype=np.float64))
    n = Q_arr.shape[0]
    if n == 0:
        return {"x": np.zeros(0, dtype=np.int64), "energy": float(const), "wall_clock_s": 0.0, "reads": 0}

    diag = np.diag(Q_arr).copy()
    W = np.triu(Q_arr, k=1)
    W_sym = W + W.T

    abs_scale = np.abs(diag) + np.sum(np.abs(W_sym), axis=1)
    nz_scale = abs_scale[abs_scale > 1e-12]
    T_max = max(1.0, float(np.max(abs_scale)))
    T_min = max(1e-3, 0.005 * float(np.median(nz_scale)) if nz_scale.size else 0.01)
    betas = np.geomspace(1.0 / T_max, 1.0 / T_min, sweeps_per_read)

    best_x = np.zeros(n, dtype=np.int64)
    best_e = float("inf")
    reads = 0

    while True:
        if n_reads is not None and reads >= n_reads:
            break
        if n_reads is None and reads > 0 and (time.perf_counter() - t0) >= time_budget:
            break

        if reads == 0 and x_init is not None and len(x_init) == n:
            x = np.asarray(x_init, dtype=np.int64).copy()
        else:
            x = rng.integers(0, 2, size=n, dtype=np.int64)

        xf = x.astype(np.float64)
        h_loc = diag + W_sym @ xf
        e = float(const + np.dot(diag, xf) + 0.5 * float(xf @ (W_sym @ xf)))
        if e < best_e:
            best_e = e
            best_x = x.copy()

        for sw_idx, beta in enumerate(betas):
            if (
                n_reads is None
                and reads > 0
                and (sw_idx & 15) == 0
                and (time.perf_counter() - t0) >= time_budget
            ):
                break
            order = rng.permutation(n)
            u_rand = rng.random(n)
            for pos in range(n):
                i = int(order[pos])
                s_flip = 1.0 - 2.0 * float(x[i])
                dE = s_flip * float(h_loc[i])
                if dE <= 0.0 or (beta * dE < 50.0 and float(u_rand[pos]) < math.exp(-beta * dE)):
                    x[i] = 1 - x[i]
                    e += dE
                    h_loc += s_flip * W_sym[:, i]
                    if e < best_e:
                        best_e = e
                        best_x = x.copy()
        reads += 1
        if n_reads is None and (time.perf_counter() - t0) >= time_budget:
            break

    return {
        "x": best_x,
        "energy": float(best_e),
        "wall_clock_s": float(time.perf_counter() - t0),
        "reads": reads,
    }


def _quantize_qubo_active(
    Q_ut: np.ndarray,
    const: float,
    levels: int,
    sigma_h: float,
    sigma_J: float,
    rng: np.random.Generator,
) -> tuple[np.ndarray, float]:
    """Map QUBO -> Ising [Eq. (2)], apply active-edge L-level noise, and map back to QUBO."""
    h_sub, J_sub, c_is = qubo_to_ising(Q_ut, const)
    h_q, J_q_sym, scale = quantize_ising_active(
        h_sub,
        J_sub,
        levels=levels,
        sigma_h=sigma_h,
        sigma_J=sigma_J,
        rng=rng,
    )
    return ising_to_qubo(h_q * scale, np.triu(J_q_sym, k=1) * scale, c_is)


def _snapshot_record(
    bqp: ConstrainedBQP,
    best_feas_x: np.ndarray | None,
    last_x: np.ndarray,
    n_total: int,
    n_slack: int,
    n_edges: int,
    dr_raw: float,
    dr_signal: float,
    dr_q20: float,
    dr_q20_max: float,
    obj_erasure_frac: float,
    wall_clock_s: float,
    iters_done: int,
) -> dict[str, Any]:
    x_out = best_feas_x.copy() if best_feas_x is not None else last_x.copy()
    feas = bool(bqp.is_feasible(x_out))
    raw_prof = float(bqp.eval_profit(x_out))
    return {
        "x": x_out,
        "feasible": feas,
        "profit": raw_prof if feas else None,
        "raw_profit": raw_prof,
        "total_sq_viol": int(bqp.total_sq_violation(x_out)),
        "n_total": int(n_total),
        "n_slack": int(n_slack),
        "n_edges": int(n_edges),
        "dr_raw": float(dr_raw),
        "dr_signal": float(dr_signal),
        "dr_q20": float(dr_q20),
        "dr_q20_max": float(dr_q20_max),
        "obj_erasure_frac": float(obj_erasure_frac),
        "wall_clock_s": float(wall_clock_s),
        "iters_done": int(iters_done),
    }


def solve_admm_2block(
    bqp: ConstrainedBQP,
    checkpoints: Sequence[float] = (2.0,),
    seed: int = 0,
    quantize_levels: int | None = 20,
    sigma_h: float = 0.05,
    sigma_J: float = 0.02,
    inner_solver: str = "sa",
    iter_budget_s: float = 0.015,
    rho_init_mult: float = 0.45,
    rho_up: float = 1.12,
    rho_down: float = 0.94,
    rho_min_mult: float = 0.30,
    rho_max_mult: float = 6.0,
    max_outer: int | None = None,
) -> dict[str, Any]:
    """Sparse two-block ADMM [Eq. (9)] with McCormick LP dual warm-start (Sec. V.A-B).

    Warm-start CPU time is strictly deducted from every wall-clock checkpoint via
    `deduct_preprocessing_budget`; zero post-repair is applied to infeasible samples.
    """
    t_total_start = time.perf_counter()
    ckpts = sorted(float(c) for c in checkpoints)
    noisy_flag = int(quantize_levels is not None and quantize_levels > 0)
    analog_flag = int(sigma_h > 0.0 or sigma_J > 0.0)
    rng = np.random.default_rng(det_seed(seed, 31337, noisy_flag, analog_flag))

    n = bqp.n
    A_le_int, b_le_int = bqp.standard_le_matrix()
    A_le = A_le_int.astype(np.float64)
    b_le = b_le_int.astype(np.float64)
    _, J_obj_ref, _ = qubo_to_ising(bqp.Q_min_ut, -float(bqp.const_offset))
    n_edges_orig = int(np.sum(np.abs(bqp.W_min_upper) > 1e-12))

    deg_abs = np.abs(bqp.r) + np.sum(np.abs(bqp._Q_sym), axis=1)
    s_obj = max(1.0, float(np.median(deg_abs)))

    t_ws0 = time.perf_counter()
    ws = solve_mccormick_lp(bqp)
    ws_time_s = float(time.perf_counter() - t_ws0)
    z = ws["x_lp"].copy()
    lam = ws["lam0"].copy()

    eff_ckpts = [deduct_preprocessing_budget(cp, ws_time_s, min_remaining_s=0.0) for cp in ckpts]
    max_eff_budget = eff_ckpts[-1]

    rho = rho_init_mult * s_obj
    rho_min = rho_min_mult * s_obj
    rho_max = rho_max_mult * s_obj

    mu_proj_cache: np.ndarray | None = None
    best_feas_x: np.ndarray | None = None
    best_feas_profit = -1e18
    last_x = (z >= 0.5).astype(np.int64)
    prev_x1: np.ndarray | None = None
    prev_x2: np.ndarray | None = None
    n_2cycle_hits = 0

    dr_raw_hist: list[float] = []
    dr_sig_hist: list[float] = []
    dr_q20_hist: list[float] = []
    erasure_hist: list[float] = []

    snapshots: dict[float, dict[str, Any]] = {}
    next_ckpt_idx = 0
    iters_done = 0
    t_loop_start = time.perf_counter()

    def _flush(loop_elapsed: float, force_all: bool = False) -> None:
        nonlocal next_ckpt_idx
        while next_ckpt_idx < len(ckpts) and (force_all or loop_elapsed >= eff_ckpts[next_ckpt_idx]):
            cp_t = ckpts[next_ckpt_idx]
            snap = _snapshot_record(
                bqp=bqp,
                best_feas_x=best_feas_x,
                last_x=last_x,
                n_total=n,
                n_slack=0,
                n_edges=n_edges_orig,
                dr_raw=float(np.median(dr_raw_hist)) if dr_raw_hist else 1.0,
                dr_signal=float(np.median(dr_sig_hist)) if dr_sig_hist else 1.0,
                dr_q20=float(np.median(dr_q20_hist)) if dr_q20_hist else 1.0,
                dr_q20_max=float(np.max(dr_q20_hist)) if dr_q20_hist else 1.0,
                obj_erasure_frac=float(np.median(erasure_hist)) if erasure_hist else 0.0,
                wall_clock_s=float(time.perf_counter() - t_total_start),
                iters_done=iters_done,
            )
            snap["ws_time_s"] = ws_time_s
            snap["eff_budget_s"] = float(eff_ckpts[next_ckpt_idx])
            snap["n_2cycle_hits"] = int(n_2cycle_hits)
            snapshots[cp_t] = snap
            next_ckpt_idx += 1

    k = 0
    while True:
        loop_elapsed = time.perf_counter() - t_loop_start
        if k > 0 and loop_elapsed >= max_eff_budget:
            break
        if max_outer is not None and k >= max_outer:
            break

        next_eff_target = eff_ckpts[next_ckpt_idx] if next_ckpt_idx < len(eff_ckpts) else max_eff_budget
        ib = min(iter_budget_s, max(0.0025, next_eff_target - loop_elapsed))

        Q_sub, const_sub = build_admm_2block_qubo(bqp, z, lam, rho)
        h_sub, J_sub, _ = qubo_to_ising(Q_sub, const_sub)
        dr_u = compute_dynamic_range(h_sub, J_sub, J_obj=J_obj_ref, levels=20)
        dr_raw_hist.append(float(dr_u["dr_raw"]))
        dr_sig_hist.append(float(dr_u["dr_signal"]))
        dr_q20_hist.append(float(dr_u["dr_qL"]))
        erasure_hist.append(float(dr_u["obj_erasure_frac"]))

        if quantize_levels is not None and quantize_levels > 0:
            Q_use, const_use = _quantize_qubo_active(
                Q_sub, const_sub, levels=int(quantize_levels), sigma_h=sigma_h, sigma_J=sigma_J, rng=rng
            )
        else:
            Q_use, const_use = Q_sub, const_sub

        if inner_solver == "exact":
            x_cur, _ = solve_qubo_exact(Q_use, const_use)
        elif inner_solver == "sa":
            x_hint = (z >= 0.5).astype(np.int64) if k == 0 else last_x
            sa_res = solve_qubo_sa(
                Q_use,
                const_use,
                time_budget=ib,
                seed=det_seed(seed, 5003, k),
                sweeps_per_read=45 if n >= 40 else 65,
                x_init=x_hint,
            )
            x_cur = sa_res["x"]
        else:
            raise ValueError(f"Unknown inner_solver: {inner_solver}")

        iters_done += 1
        is_feas = bool(bqp.is_feasible(x_cur))
        if is_feas:
            p = float(bqp.eval_profit(x_cur))
            if p > best_feas_profit:
                best_feas_profit = p
                best_feas_x = x_cur.copy()
        elif prev_x2 is not None and np.array_equal(x_cur, prev_x2):
            n_2cycle_hits += 1

        prev_x2 = prev_x1
        prev_x1 = x_cur.copy()
        last_x = x_cur.copy()

        # Eq. (9): Block-2 projection z_k = Pi_C(x_k + lam_{k-1} / rho_k) and dual update
        z_target = x_cur.astype(np.float64) + lam / max(rho, 1e-12)
        z, mu_proj_cache = project_onto_polytope(z_target, A_le, b_le, mu_init=mu_proj_cache)
        lam = lam + rho * (x_cur.astype(np.float64) - z)
        rho = min(rho_max, rho * rho_up) if not is_feas else max(rho_min, rho * rho_down)

        k += 1
        _flush(time.perf_counter() - t_loop_start, force_all=False)

    _flush(time.perf_counter() - t_loop_start, force_all=True)
    return {
        "checkpoints": snapshots,
        "final": snapshots[ckpts[-1]],
        "ws_time_s": ws_time_s,
        "ws_bound_profit": float(ws["lp_bound_profit"]),
    }


def solve_al_qubo(
    bqp: ConstrainedBQP,
    checkpoints: Sequence[float] = (2.0,),
    seed: int = 0,
    quantize_levels: int | None = 20,
    sigma_h: float = 0.05,
    sigma_J: float = 0.02,
    iter_budget_s: float = 0.035,
) -> dict[str, Any]:
    """Augmented Lagrangian QUBO baseline (zero slacks, dense penalty cliques, zero post-repair)."""
    t0 = time.perf_counter()
    ckpts = sorted(float(c) for c in checkpoints)
    max_budget = ckpts[-1]
    noisy_flag = int(quantize_levels is not None and quantize_levels > 0)
    analog_flag = int(sigma_h > 0.0 or sigma_J > 0.0)
    rng = np.random.default_rng(det_seed(seed, 40009, noisy_flag, analog_flag))

    n = bqp.n
    m = len(bqp.constraints)
    _, J_obj_ref, _ = qubo_to_ising(bqp.Q_min_ut, -float(bqp.const_offset))

    bounds = compute_penalty_bounds(bqp)
    c_scale = max(1.0, bounds["C_1flip_max"])
    scales = np.array(
        [
            max(1.0, float(np.mean(con.coeffs[con.coeffs > 0])) if np.any(con.coeffs > 0) else 1.0)
            for con in bqp.constraints
        ],
        dtype=np.float64,
    )

    lam = np.zeros(m, dtype=np.float64)
    rho = (0.15 * c_scale) / (scales * scales)
    rho_min = (0.08 * c_scale) / (scales * scales)
    rho_max = (4.0 * c_scale) / scales
    s_aux = np.array(
        [0.15 * con.slack_upper_bound() if con.sense != "eq" else 0.0 for con in bqp.constraints],
        dtype=np.float64,
    )

    best_feas_x: np.ndarray | None = None
    best_feas_profit = -1e18
    last_x = np.zeros(n, dtype=np.int64)
    dr_raw_hist: list[float] = []
    dr_sig_hist: list[float] = []
    dr_q20_hist: list[float] = []
    erasure_hist: list[float] = []
    n_edges_last = 0

    snapshots: dict[float, dict[str, Any]] = {}
    next_ckpt_idx = 0
    iters_done = 0

    def _flush(now_elapsed: float, force_all: bool = False) -> None:
        nonlocal next_ckpt_idx
        while next_ckpt_idx < len(ckpts) and (force_all or now_elapsed >= ckpts[next_ckpt_idx]):
            cp_t = ckpts[next_ckpt_idx]
            snapshots[cp_t] = _snapshot_record(
                bqp=bqp,
                best_feas_x=best_feas_x,
                last_x=last_x,
                n_total=n,
                n_slack=0,
                n_edges=n_edges_last,
                dr_raw=float(np.median(dr_raw_hist)) if dr_raw_hist else 1.0,
                dr_signal=float(np.median(dr_sig_hist)) if dr_sig_hist else 1.0,
                dr_q20=float(np.median(dr_q20_hist)) if dr_q20_hist else 1.0,
                dr_q20_max=float(np.max(dr_q20_hist)) if dr_q20_hist else 1.0,
                obj_erasure_frac=float(np.median(erasure_hist)) if erasure_hist else 0.0,
                wall_clock_s=now_elapsed,
                iters_done=iters_done,
            )
            next_ckpt_idx += 1

    it = 0
    while True:
        elapsed = time.perf_counter() - t0
        if it > 0 and elapsed >= max_budget:
            break
        next_target = ckpts[next_ckpt_idx] if next_ckpt_idx < len(ckpts) else max_budget
        ib = min(iter_budget_s, max(0.004, next_target - elapsed))

        Q_ut = bqp.Q_min_ut.copy()
        const = -float(bqp.const_offset)
        for k, con in enumerate(bqp.constraints):
            a = con.coeffs.astype(np.float64)
            nz = np.nonzero(a != 0.0)[0]
            if con.sense == "le":
                rhs_eff = float(con.rhs) - s_aux[k]
                const += -lam[k] * rhs_eff
                Q_ut[nz, nz] += lam[k] * a[nz]
            elif con.sense == "ge":
                rhs_eff = float(con.rhs) + s_aux[k]
                const += lam[k] * rhs_eff
                Q_ut[nz, nz] -= lam[k] * a[nz]
            else:
                rhs_eff = float(con.rhs)
                const += -lam[k] * rhs_eff
                Q_ut[nz, nz] += lam[k] * a[nz]
            const += _add_quadratic_penalty_strict_upper(Q_ut, a, rhs_eff, 0.5 * rho[k])

        n_edges_last = int(np.sum(np.abs(np.triu(Q_ut, k=1)) > 1e-12))
        h, J_ut, _ = qubo_to_ising(Q_ut, const)
        dr_u = compute_dynamic_range(h, J_ut, J_obj=J_obj_ref, levels=20)
        dr_raw_hist.append(float(dr_u["dr_raw"]))
        dr_sig_hist.append(float(dr_u["dr_signal"]))
        dr_q20_hist.append(float(dr_u["dr_qL"]))
        erasure_hist.append(float(dr_u["obj_erasure_frac"]))

        if quantize_levels is not None and quantize_levels > 0:
            Q_use, const_use = _quantize_qubo_active(
                Q_ut, const, levels=int(quantize_levels), sigma_h=sigma_h, sigma_J=sigma_J, rng=rng
            )
        else:
            Q_use, const_use = Q_ut, const

        res = solve_qubo_sa(
            Q_use,
            const_use,
            time_budget=ib,
            seed=det_seed(seed, 6007, it),
            sweeps_per_read=60 if n >= 40 else 80,
            x_init=last_x if it > 0 else None,
        )
        x_cur = res["x"]
        last_x = x_cur.copy()
        iters_done += 1
        if bqp.is_feasible(x_cur):
            p = float(bqp.eval_profit(x_cur))
            if p > best_feas_profit:
                best_feas_profit = p
                best_feas_x = x_cur.copy()

        for k, con in enumerate(bqp.constraints):
            lhs = float(con.lhs_value(x_cur))
            if con.sense == "le":
                g_val = lhs - float(con.rhs)
                U_k = float(con.slack_upper_bound())
                s_aux[k] = float(np.clip(-g_val - lam[k] / max(rho[k], 1e-12), 0.0, U_k))
                lam[k] = max(0.0, lam[k] + rho[k] * g_val)
                rho[k] = min(rho_max[k], rho[k] * 1.55) if g_val > 0.0 else max(rho_min[k], rho[k] * 0.96)
            elif con.sense == "ge":
                g_val = float(con.rhs) - lhs
                U_k = float(con.slack_upper_bound())
                s_aux[k] = float(np.clip(-g_val - lam[k] / max(rho[k], 1e-12), 0.0, U_k))
                lam[k] = max(0.0, lam[k] + rho[k] * g_val)
                rho[k] = min(rho_max[k], rho[k] * 1.55) if g_val > 0.0 else max(rho_min[k], rho[k] * 0.96)
            else:
                g_val = lhs - float(con.rhs)
                s_aux[k] = 0.0
                lam[k] = lam[k] + rho[k] * g_val
                rho[k] = min(rho_max[k], rho[k] * 1.55) if abs(g_val) > 0.0 else max(rho_min[k], rho[k] * 0.96)

        it += 1
        _flush(time.perf_counter() - t0, force_all=False)

    _flush(time.perf_counter() - t0, force_all=True)
    return {"checkpoints": snapshots, "final": snapshots[max_budget]}


def solve_unbal_qubo(
    bqp: ConstrainedBQP,
    checkpoints: Sequence[float] = (2.0,),
    seed: int = 0,
    quantize_levels: int | None = 20,
    sigma_h: float = 0.05,
    sigma_J: float = 0.02,
) -> dict[str, Any]:
    """Unbal-QUBO baseline with in-budget multiplier calibration and zero post-repair."""
    t0 = time.perf_counter()
    ckpts = sorted(float(c) for c in checkpoints)
    max_budget = ckpts[-1]
    noisy_flag = int(quantize_levels is not None and quantize_levels > 0)
    analog_flag = int(sigma_h > 0.0 or sigma_J > 0.0)
    rng = np.random.default_rng(det_seed(seed, 50021, noisy_flag, analog_flag))
    n = bqp.n
    _, J_obj_ref, _ = qubo_to_ising(bqp.Q_min_ut, -float(bqp.const_offset))

    bounds = compute_penalty_bounds(bqp)
    c_scale = max(1.0, bounds["C_1flip_max"])
    scales = np.array(
        [
            max(1.0, float(np.mean(con.coeffs[con.coeffs > 0])) if np.any(con.coeffs > 0) else 1.0)
            for con in bqp.constraints
        ],
        dtype=np.float64,
    )

    grid = [(0.25, 0.08), (0.50, 0.18), (0.80, 0.35), (1.20, 0.60), (1.60, 1.00), (0.40, 0.50)]
    per_cfg = min(0.042, 0.25 * ckpts[0] / float(len(grid)))

    best_feas_x: np.ndarray | None = None
    best_feas_profit = -1e18
    best_any_x: np.ndarray | None = None
    best_any_viol = 10**18
    best_cfg = grid[2]
    best_dr_u = {"dr_raw": 1.0, "dr_signal": 1.0, "dr_qL": 1.0, "obj_erasure_frac": 0.0}
    best_n_edges = 0

    snapshots: dict[float, dict[str, Any]] = {}
    next_ckpt_idx = 0
    iters_done = 0

    def _flush(now_elapsed: float, force_all: bool = False) -> None:
        nonlocal next_ckpt_idx
        fallback = best_any_x if best_any_x is not None else np.zeros(n, dtype=np.int64)
        while next_ckpt_idx < len(ckpts) and (force_all or now_elapsed >= ckpts[next_ckpt_idx]):
            cp_t = ckpts[next_ckpt_idx]
            snapshots[cp_t] = _snapshot_record(
                bqp=bqp,
                best_feas_x=best_feas_x,
                last_x=fallback,
                n_total=n,
                n_slack=0,
                n_edges=best_n_edges,
                dr_raw=float(best_dr_u["dr_raw"]),
                dr_signal=float(best_dr_u["dr_signal"]),
                dr_q20=float(best_dr_u["dr_qL"]),
                dr_q20_max=float(best_dr_u["dr_qL"]),
                obj_erasure_frac=float(best_dr_u["obj_erasure_frac"]),
                wall_clock_s=now_elapsed,
                iters_done=iters_done,
            )
            next_ckpt_idx += 1

    for idx_g, (a1, a2) in enumerate(grid):
        lam1 = (a1 * c_scale) / scales
        lam2 = (a2 * c_scale) / (scales * scales)
        Q_ut, const, info = build_unbalanced_qubo(bqp, lam1, lam2)
        h, J_ut, _ = qubo_to_ising(Q_ut, const)
        dr_u = compute_dynamic_range(h, J_ut, J_obj=J_obj_ref, levels=20)
        n_edges = int(info["n_edges"])

        if quantize_levels is not None and quantize_levels > 0:
            Q_use, const_use = _quantize_qubo_active(
                Q_ut, const, levels=int(quantize_levels), sigma_h=sigma_h, sigma_J=sigma_J, rng=rng
            )
        else:
            Q_use, const_use = Q_ut, const

        res = solve_qubo_sa(
            Q_use,
            const_use,
            time_budget=per_cfg,
            seed=det_seed(seed, 7001, idx_g),
            sweeps_per_read=60 if n >= 40 else 80,
        )
        iters_done += int(res["reads"])
        x_cand = res["x"]
        v = bqp.total_sq_violation(x_cand)
        if v < best_any_viol:
            best_any_viol = v
            best_any_x = x_cand.copy()
            if best_feas_x is None:
                best_dr_u = dr_u
                best_n_edges = n_edges
        if v == 0:
            p = float(bqp.eval_profit(x_cand))
            if p > best_feas_profit:
                best_feas_profit = p
                best_feas_x = x_cand.copy()
                best_cfg = (a1, a2)
                best_dr_u = dr_u
                best_n_edges = n_edges
        _flush(time.perf_counter() - t0, force_all=False)

    a1, a2 = best_cfg
    lam1 = (a1 * c_scale) / scales
    lam2 = (a2 * c_scale) / (scales * scales)
    Q_ut, const, info = build_unbalanced_qubo(bqp, lam1, lam2)
    h, J_ut, _ = qubo_to_ising(Q_ut, const)
    best_dr_u = compute_dynamic_range(h, J_ut, J_obj=J_obj_ref, levels=20)
    best_n_edges = int(info["n_edges"])

    if quantize_levels is not None and quantize_levels > 0:
        Q_use, const_use = _quantize_qubo_active(
            Q_ut, const, levels=int(quantize_levels), sigma_h=sigma_h, sigma_J=sigma_J, rng=rng
        )
    else:
        Q_use, const_use = Q_ut, const

    chunk = 0
    while (time.perf_counter() - t0) < max_budget:
        elapsed = time.perf_counter() - t0
        next_target = ckpts[next_ckpt_idx] if next_ckpt_idx < len(ckpts) else max_budget
        ib = min(0.05, max(0.005, next_target - elapsed))
        res = solve_qubo_sa(
            Q_use,
            const_use,
            time_budget=ib,
            seed=det_seed(seed, 7001, 100 + chunk),
            sweeps_per_read=80 if n >= 40 else 100,
            x_init=best_feas_x if chunk == 0 else None,
        )
        iters_done += int(res["reads"])
        x_cand = res["x"]
        if bqp.is_feasible(x_cand):
            p = float(bqp.eval_profit(x_cand))
            if p > best_feas_profit:
                best_feas_profit = p
                best_feas_x = x_cand.copy()
        chunk += 1
        _flush(time.perf_counter() - t0, force_all=False)

    _flush(time.perf_counter() - t0, force_all=True)
    return {"checkpoints": snapshots, "final": snapshots[max_budget]}


def solve_slack_qubo(
    bqp: ConstrainedBQP,
    checkpoints: Sequence[float] = (2.0,),
    seed: int = 0,
    mode: str = "2flip",
    quantize_levels: int | None = 20,
    sigma_h: float = 0.05,
    sigma_J: float = 0.02,
) -> dict[str, Any]:
    """Slack-QUBO baseline with binary inequality slacks and zero post-repair."""
    t0 = time.perf_counter()
    ckpts = sorted(float(c) for c in checkpoints)
    max_budget = ckpts[-1]
    noisy_flag = int(quantize_levels is not None and quantize_levels > 0)
    analog_flag = int(sigma_h > 0.0 or sigma_J > 0.0)
    rng = np.random.default_rng(det_seed(seed, 60013, noisy_flag, analog_flag))

    Q_ut, const, info = build_slack_qubo(bqp, mode=mode)
    h, J_ut, _ = qubo_to_ising(Q_ut, const)
    _, J_obj_orig, _ = qubo_to_ising(bqp.Q_min_ut, -float(bqp.const_offset))
    N_tot = Q_ut.shape[0]
    J_obj_pad = np.zeros((N_tot, N_tot), dtype=np.float64)
    J_obj_pad[: bqp.n, : bqp.n] = J_obj_orig
    dr_u = compute_dynamic_range(h, J_ut, J_obj=J_obj_pad, levels=20)

    if quantize_levels is not None and quantize_levels > 0:
        Q_use, const_use = _quantize_qubo_active(
            Q_ut, const, levels=int(quantize_levels), sigma_h=sigma_h, sigma_J=sigma_J, rng=rng
        )
    else:
        Q_use, const_use = Q_ut, const

    best_feas_x: np.ndarray | None = None
    best_feas_profit = -1e18
    last_x = np.zeros(bqp.n, dtype=np.int64)
    snapshots: dict[float, dict[str, Any]] = {}
    next_ckpt_idx = 0
    iters_done = 0

    def _flush(now_elapsed: float, force_all: bool = False) -> None:
        nonlocal next_ckpt_idx
        while next_ckpt_idx < len(ckpts) and (force_all or now_elapsed >= ckpts[next_ckpt_idx]):
            cp_t = ckpts[next_ckpt_idx]
            snapshots[cp_t] = _snapshot_record(
                bqp=bqp,
                best_feas_x=best_feas_x,
                last_x=last_x,
                n_total=int(info["n_total"]),
                n_slack=int(info["n_slack"]),
                n_edges=int(info["n_edges"]),
                dr_raw=float(dr_u["dr_raw"]),
                dr_signal=float(dr_u["dr_signal"]),
                dr_q20=float(dr_u["dr_qL"]),
                dr_q20_max=float(dr_u["dr_qL"]),
                obj_erasure_frac=float(dr_u["obj_erasure_frac"]),
                wall_clock_s=now_elapsed,
                iters_done=iters_done,
            )
            next_ckpt_idx += 1

    chunk = 0
    while (time.perf_counter() - t0) < max_budget or chunk == 0:
        elapsed = time.perf_counter() - t0
        next_target = ckpts[next_ckpt_idx] if next_ckpt_idx < len(ckpts) else max_budget
        ib = min(0.06, max(0.005, next_target - elapsed))
        res = solve_qubo_sa(
            Q_use,
            const_use,
            time_budget=ib,
            seed=det_seed(seed, 8009, chunk),
            sweeps_per_read=80 if N_tot >= 50 else 100,
        )
        iters_done += int(res["reads"])
        x_orig = res["x"][: bqp.n].copy()
        last_x = x_orig
        if bqp.is_feasible(x_orig):
            p = float(bqp.eval_profit(x_orig))
            if p > best_feas_profit:
                best_feas_profit = p
                best_feas_x = x_orig.copy()
        chunk += 1
        _flush(time.perf_counter() - t0, force_all=False)

    _flush(time.perf_counter() - t0, force_all=True)
    return {"checkpoints": snapshots, "final": snapshots[max_budget]}


def _find_feasible_start(bqp: ConstrainedBQP, x_init: np.ndarray) -> tuple[np.ndarray, bool]:
    """Construct an initial feasible state x^(0) in F for feasible-manifold CPU controls."""
    x = np.asarray(x_init, dtype=np.int64).copy()
    n = bqp.n
    g = bqp.marginal_gains(x)

    for _ in range(2 * n):
        viol_ge = [con for con in bqp.constraints if con.sense in ("ge", "eq") and con.lhs_value(x) < con.rhs]
        if not viol_ge:
            break
        best_i = -1
        best_score = -1e18
        for i in range(n):
            if x[i] == 1:
                continue
            relief = sum(int(con.coeffs[i]) for con in viol_ge)
            if relief <= 0:
                continue
            over_pen = 0.0
            for con in bqp.constraints:
                if con.sense in ("le", "eq"):
                    new_lhs = con.lhs_value(x) + int(con.coeffs[i])
                    if new_lhs > con.rhs:
                        over_pen += float(new_lhs - con.rhs) * 20.0
            score = g[i] * relief - over_pen
            if score > best_score:
                best_score = score
                best_i = i
        if best_i < 0:
            break
        x[best_i] = 1
        g += bqp._Q_sym[:, best_i]

    for _ in range(2 * n):
        viol_le = [con for con in bqp.constraints if con.sense in ("le", "eq") and con.lhs_value(x) > con.rhs]
        if not viol_le:
            break
        best_i = -1
        best_cost = 1e18
        for i in range(n):
            if x[i] == 0:
                continue
            relief = sum(int(con.coeffs[i]) for con in viol_le)
            if relief <= 0:
                continue
            quota_break = 0.0
            for con in bqp.constraints:
                if con.sense in ("ge", "eq") and con.lhs_value(x) - int(con.coeffs[i]) < con.rhs:
                    quota_break += 1e5
            cost = (g[i] / float(relief)) + quota_break
            if cost < best_cost:
                best_cost = cost
                best_i = i
        if best_i < 0:
            break
        x[best_i] = 0
        g -= bqp._Q_sym[:, best_i]

    if not bqp.is_feasible(x):
        cur_v = bqp.total_sq_violation(x)
        for _ in range(2 * n):
            improved = False
            best_move: tuple[Any, ...] | None = None
            best_v = cur_v
            best_gain = -1e18
            for i in range(n):
                x[i] = 1 - x[i]
                v = bqp.total_sq_violation(x)
                if v < best_v:
                    best_v = v
                    best_move = ("flip", int(i))
                    improved = True
                x[i] = 1 - x[i]
            if not improved:
                ones = np.nonzero(x == 1)[0]
                zeros = np.nonzero(x == 0)[0]
                for i in ones:
                    for j in zeros:
                        x[i] = 0
                        x[j] = 1
                        v = bqp.total_sq_violation(x)
                        if v < best_v or (v == best_v and v == 0):
                            gain = float(g[j] - g[i] - bqp._Q_sym[i, j])
                            if v < best_v or gain > best_gain:
                                best_v = v
                                best_gain = gain
                                best_move = ("swap", int(i), int(j))
                                improved = True
                        x[i] = 1
                        x[j] = 0
            if not improved or best_move is None:
                break
            if best_move[0] == "flip":
                i = best_move[1]
                sgn = 1.0 if x[i] == 0 else -1.0
                x[i] = 1 - x[i]
                g += sgn * bqp._Q_sym[:, i]
            else:
                i, j = best_move[1], best_move[2]
                x[i] = 0
                x[j] = 1
                g += bqp._Q_sym[:, j] - bqp._Q_sym[:, i]
            cur_v = best_v
            if cur_v == 0:
                break

    return x, bool(bqp.is_feasible(x))


def solve_swap_sa(
    bqp: ConstrainedBQP,
    checkpoints: Sequence[float] = (2.0,),
    seed: int = 0,
    steps_per_restart: int = 3000,
) -> dict[str, Any]:
    """Unquantized double-precision feasible Swap-SA CPU control (C_p = 0, Table II)."""
    t0 = time.perf_counter()
    ckpts = sorted(float(c) for c in checkpoints)
    max_budget = ckpts[-1]
    rng = np.random.default_rng(seed)

    n = bqp.n
    n_edges_orig = int(np.sum(np.abs(bqp.W_min_upper) > 1e-12))
    A_mat = np.array([con.coeffs for con in bqp.constraints], dtype=np.int64)
    rhs_arr = np.array([con.rhs for con in bqp.constraints], dtype=np.int64)
    is_le = np.array([con.sense in ("le", "eq") for con in bqp.constraints], dtype=bool)
    is_ge = np.array([con.sense in ("ge", "eq") for con in bqp.constraints], dtype=bool)
    has_eq = any(con.sense == "eq" for con in bqp.constraints)

    scale = max(1.0, float(np.max(np.abs(bqp.r)) + np.max(np.sum(np.abs(bqp._Q_sym), axis=1))))
    betas = np.geomspace(1.0 / (0.8 * scale), 1.0 / (0.002 * scale), steps_per_restart)

    best_x: np.ndarray | None = None
    best_profit = -1e18
    restarts = 0
    snapshots: dict[float, dict[str, Any]] = {}
    next_ckpt_idx = 0

    def _flush(now_elapsed: float, force_all: bool = False) -> None:
        nonlocal next_ckpt_idx
        while next_ckpt_idx < len(ckpts) and (force_all or now_elapsed >= ckpts[next_ckpt_idx]):
            cp_t = ckpts[next_ckpt_idx]
            snapshots[cp_t] = _snapshot_record(
                bqp=bqp,
                best_feas_x=best_x,
                last_x=np.zeros(n, dtype=np.int64),
                n_total=n,
                n_slack=0,
                n_edges=n_edges_orig,
                dr_raw=1.0,
                dr_signal=1.0,
                dr_q20=1.0,
                dr_q20_max=1.0,
                obj_erasure_frac=0.0,
                wall_clock_s=now_elapsed,
                iters_done=restarts,
            )
            next_ckpt_idx += 1

    while True:
        elapsed = time.perf_counter() - t0
        _flush(elapsed, force_all=False)
        if restarts > 0 and elapsed >= max_budget:
            break

        x0_try = (rng.random(n) < 0.45).astype(np.int64)
        x, ok = _find_feasible_start(bqp, x0_try)
        if not ok:
            x, ok = _find_feasible_start(bqp, np.zeros(n, dtype=np.int64))
        if not ok:
            restarts += 1
            if restarts >= 10:
                break
            continue

        g = bqp.marginal_gains(x)
        prof = float(bqp.eval_profit(x))
        lhs = A_mat @ x
        if prof > best_profit:
            best_profit = prof
            best_x = x.copy()

        ones = list(np.nonzero(x == 1)[0])
        zeros = list(np.nonzero(x == 0)[0])

        for step, beta in enumerate(betas):
            if step % 200 == 0:
                el = time.perf_counter() - t0
                _flush(el, force_all=False)
                if el >= max_budget:
                    break
            do_swap = has_eq or (len(ones) > 0 and len(zeros) > 0 and rng.random() < 0.65)
            if do_swap and len(ones) > 0 and len(zeros) > 0:
                idx1 = int(rng.integers(0, len(ones)))
                idx0 = int(rng.integers(0, len(zeros)))
                i = int(ones[idx1])
                j = int(zeros[idx0])
                new_lhs = lhs - A_mat[:, i] + A_mat[:, j]
                if np.any(is_le & (new_lhs > rhs_arr)) or np.any(is_ge & (new_lhs < rhs_arr)):
                    continue
                delta = float(g[j] - g[i] - bqp._Q_sym[i, j])
                if delta >= 0.0 or (beta * delta > -50.0 and rng.random() < math.exp(beta * delta)):
                    x[i] = 0
                    x[j] = 1
                    lhs = new_lhs
                    prof += delta
                    g += bqp._Q_sym[:, j] - bqp._Q_sym[:, i]
                    ones[idx1] = j
                    zeros[idx0] = i
                    if prof > best_profit:
                        best_profit = prof
                        best_x = x.copy()
            else:
                i = int(rng.integers(0, n))
                if x[i] == 0:
                    new_lhs = lhs + A_mat[:, i]
                    if np.any(is_le & (new_lhs > rhs_arr)) or np.any(is_ge & (new_lhs < rhs_arr)):
                        continue
                    delta = float(g[i])
                    if delta >= 0.0 or (beta * delta > -50.0 and rng.random() < math.exp(beta * delta)):
                        x[i] = 1
                        lhs = new_lhs
                        prof += delta
                        g += bqp._Q_sym[:, i]
                        zeros.remove(i)
                        ones.append(i)
                        if prof > best_profit:
                            best_profit = prof
                            best_x = x.copy()
                else:
                    new_lhs = lhs - A_mat[:, i]
                    if np.any(is_le & (new_lhs > rhs_arr)) or np.any(is_ge & (new_lhs < rhs_arr)):
                        continue
                    delta = float(-g[i])
                    if delta >= 0.0 or (beta * delta > -50.0 and rng.random() < math.exp(beta * delta)):
                        x[i] = 0
                        lhs = new_lhs
                        prof += delta
                        g -= bqp._Q_sym[:, i]
                        ones.remove(i)
                        zeros.append(i)
                        if prof > best_profit:
                            best_profit = prof
                            best_x = x.copy()
        restarts += 1

    _flush(time.perf_counter() - t0, force_all=True)
    return {"checkpoints": snapshots, "final": snapshots[max_budget]}


def solve_tabu(
    bqp: ConstrainedBQP,
    checkpoints: Sequence[float] = (2.0,),
    seed: int = 0,
    tenure: int = 7,
) -> dict[str, Any]:
    """Unquantized double-precision feasible Tabu search CPU control (C_p = 0, Table II)."""
    t0 = time.perf_counter()
    ckpts = sorted(float(c) for c in checkpoints)
    max_budget = ckpts[-1]
    rng = np.random.default_rng(seed)

    n = bqp.n
    n_edges_orig = int(np.sum(np.abs(bqp.W_min_upper) > 1e-12))
    A_mat = np.array([con.coeffs for con in bqp.constraints], dtype=np.int64)
    rhs_arr = np.array([con.rhs for con in bqp.constraints], dtype=np.int64)
    is_le = np.array([con.sense in ("le", "eq") for con in bqp.constraints], dtype=bool)
    is_ge = np.array([con.sense in ("ge", "eq") for con in bqp.constraints], dtype=bool)

    best_x: np.ndarray | None = None
    best_profit = -1e18
    restarts = 0
    snapshots: dict[float, dict[str, Any]] = {}
    next_ckpt_idx = 0

    def _flush(now_elapsed: float, force_all: bool = False) -> None:
        nonlocal next_ckpt_idx
        while next_ckpt_idx < len(ckpts) and (force_all or now_elapsed >= ckpts[next_ckpt_idx]):
            cp_t = ckpts[next_ckpt_idx]
            snapshots[cp_t] = _snapshot_record(
                bqp=bqp,
                best_feas_x=best_x,
                last_x=np.zeros(n, dtype=np.int64),
                n_total=n,
                n_slack=0,
                n_edges=n_edges_orig,
                dr_raw=1.0,
                dr_signal=1.0,
                dr_q20=1.0,
                dr_q20_max=1.0,
                obj_erasure_frac=0.0,
                wall_clock_s=now_elapsed,
                iters_done=restarts,
            )
            next_ckpt_idx += 1

    while True:
        elapsed = time.perf_counter() - t0
        _flush(elapsed, force_all=False)
        if restarts > 0 and elapsed >= max_budget:
            break

        x0_try = (rng.random(n) < 0.45).astype(np.int64)
        x, ok = _find_feasible_start(bqp, x0_try)
        if not ok:
            x, ok = _find_feasible_start(bqp, np.zeros(n, dtype=np.int64))
        if not ok:
            restarts += 1
            if restarts >= 10:
                break
            continue

        g = bqp.marginal_gains(x)
        prof = float(bqp.eval_profit(x))
        lhs = A_mat @ x
        tabu_until = np.zeros(n, dtype=np.int64)
        if prof > best_profit:
            best_profit = prof
            best_x = x.copy()

        no_imp = 0
        for it in range(1, 300):
            el = time.perf_counter() - t0
            _flush(el, force_all=False)
            if el >= max_budget:
                break

            best_move: tuple[Any, ...] | None = None
            best_move_delta = -1e18

            for i in range(n):
                if x[i] == 0:
                    nl = lhs + A_mat[:, i]
                    if np.any(is_le & (nl > rhs_arr)) or np.any(is_ge & (nl < rhs_arr)):
                        continue
                    delta = float(g[i])
                else:
                    nl = lhs - A_mat[:, i]
                    if np.any(is_le & (nl > rhs_arr)) or np.any(is_ge & (nl < rhs_arr)):
                        continue
                    delta = float(-g[i])
                if tabu_until[i] > it and (prof + delta <= best_profit + 1e-10):
                    continue
                if delta > best_move_delta:
                    best_move_delta = delta
                    best_move = ("flip", i)

            ones = np.nonzero(x == 1)[0]
            zeros = np.nonzero(x == 0)[0]
            for i in ones:
                for j in zeros:
                    nl = lhs - A_mat[:, i] + A_mat[:, j]
                    if np.any(is_le & (nl > rhs_arr)) or np.any(is_ge & (nl < rhs_arr)):
                        continue
                    delta = float(g[j] - g[i] - bqp._Q_sym[i, j])
                    if ((tabu_until[i] > it) or (tabu_until[j] > it)) and (
                        prof + delta <= best_profit + 1e-10
                    ):
                        continue
                    if delta > best_move_delta:
                        best_move_delta = delta
                        best_move = ("swap", int(i), int(j))

            if best_move is None:
                break
            if best_move[0] == "flip":
                i = best_move[1]
                if x[i] == 0:
                    x[i] = 1
                    lhs = lhs + A_mat[:, i]
                    g += bqp._Q_sym[:, i]
                else:
                    x[i] = 0
                    lhs = lhs - A_mat[:, i]
                    g -= bqp._Q_sym[:, i]
                prof += best_move_delta
                tabu_until[i] = it + tenure + int(rng.integers(0, 3))
            else:
                i, j = best_move[1], best_move[2]
                x[i] = 0
                x[j] = 1
                lhs = lhs - A_mat[:, i] + A_mat[:, j]
                g += bqp._Q_sym[:, j] - bqp._Q_sym[:, i]
                prof += best_move_delta
                tabu_until[i] = it + tenure + int(rng.integers(0, 3))
                tabu_until[j] = it + tenure + int(rng.integers(0, 3))

            if prof > best_profit + 1e-10:
                best_profit = prof
                best_x = x.copy()
                no_imp = 0
            else:
                no_imp += 1
                if no_imp >= 45:
                    break
        restarts += 1

    _flush(time.perf_counter() - t0, force_all=True)
    return {"checkpoints": snapshots, "final": snapshots[max_budget]}


def compute_pen100_gap(feasible: bool, profit: float | None, f_ref: float) -> float:
    """Relative optimality gap with 100% penalty (1.0) on infeasible samples (Sec. V.B)."""
    if not feasible or profit is None or not math.isfinite(float(profit)):
        return 1.0
    return float(max(0.0, (float(f_ref) - float(profit)) / max(abs(float(f_ref)), 1e-9)))


def summarize_tournament_records(records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Aggregate feasibility, gap_feas, and gap_pen100 with exact pen100 identity check."""
    def _stats(vals: Sequence[float]) -> dict[str, float | int | None]:
        arr = np.asarray([float(v) for v in vals if v is not None and math.isfinite(float(v))], dtype=np.float64)
        if arr.size == 0:
            return {"n": 0, "mean": None, "std": None, "median": None, "min": None, "max": None}
        return {
            "n": int(arr.size),
            "mean": float(np.mean(arr)),
            "std": float(np.std(arr)),
            "median": float(np.median(arr)),
            "min": float(np.min(arr)),
            "max": float(np.max(arr)),
        }

    n_tot = len(records)
    feas_recs = [r for r in records if bool(r["feasible"])]
    feas_rate = float(len(feas_recs) / max(1, n_tot))
    feas_pct = _stats([100.0 * float(r["rel_gap"]) for r in feas_recs])
    pen_pct = _stats([100.0 * (float(r["rel_gap"]) if bool(r["feasible"]) else 1.0) for r in records])

    fo_mean = float(feas_pct["mean"]) if feas_pct["mean"] is not None else 0.0
    pen_mean = float(pen_pct["mean"]) if pen_pct["mean"] is not None else 0.0
    identity_err = abs(pen_mean - (feas_rate * fo_mean + (1.0 - feas_rate) * 100.0))

    return {
        "n_instances": int(n_tot),
        "n_feasible": int(len(feas_recs)),
        "feas_rate": feas_rate,
        "feas_only_pct": feas_pct,
        "pen100_pct": pen_pct,
        "pen100_identity_err_pct": float(identity_err),
        "dr_raw": _stats([r["dr_raw"] for r in records]),
        "dr_signal": _stats([r["dr_signal"] for r in records]),
        "obj_erasure_frac": _stats([r["obj_erasure_frac"] for r in records]),
        "n_edges": _stats([r["n_edges"] for r in records]),
        "n_slack": _stats([r["n_slack"] for r in records]),
    }


# ---------------------------------------------------------------------------
# Pegasus P16 / Zephyr Z15 minor embedding and busclique reference (Sec. V.C)
# ---------------------------------------------------------------------------


def build_source_edges(Q_ut: np.ndarray, n_logical: int) -> list[tuple[int, int]]:
    """Extract logical interaction edges plus self-loops for isolated logical variables."""
    Ju = np.triu(np.asarray(Q_ut, dtype=np.float64), k=1)
    ei, ej = np.nonzero(np.abs(Ju) > 1e-12)
    edges = [(int(i), int(j)) for i, j in zip(ei, ej)]
    present = {int(i) for i in ei} | {int(j) for j in ej}
    for u in range(n_logical):
        if u not in present:
            edges.append((u, u))
    return edges


def build_admm_2block_ising(bqp: ConstrainedBQP) -> tuple[np.ndarray, np.ndarray, float]:
    """LP-warm-started Block-1 sparse Ising Hamiltonian (h, J, offset) of two-block ADMM."""
    ws = solve_mccormick_lp(bqp)
    deg_abs = np.abs(bqp.r) + np.sum(np.abs(bqp._Q_sym), axis=1)
    rho = 0.45 * max(1.0, float(np.median(deg_abs)))
    Q_sub, const_sub = build_admm_2block_qubo(bqp, ws["x_lp"], ws["lam0"], rho)
    return qubo_to_ising(Q_sub, const_sub)


def build_al_qubo_ising(bqp: ConstrainedBQP, seed: int = 0) -> tuple[np.ndarray, np.ndarray, float]:
    """Calibrated dense-clique AL-QUBO Ising Hamiltonian (h, J, offset) after dual warm-up."""
    m = len(bqp.constraints)
    bounds = compute_penalty_bounds(bqp)
    c_scale = max(1.0, bounds["C_1flip_max"])
    scales = np.array(
        [
            max(1.0, float(np.mean(con.coeffs[con.coeffs > 0])) if np.any(con.coeffs > 0) else 1.0)
            for con in bqp.constraints
        ],
        dtype=np.float64,
    )
    lam = np.zeros(m, dtype=np.float64)
    rho = (0.25 * c_scale) / (scales * scales)
    s_aux = np.array(
        [0.15 * con.slack_upper_bound() if con.sense != "eq" else 0.0 for con in bqp.constraints],
        dtype=np.float64,
    )

    Q_ut = bqp.Q_min_ut.copy()
    const = -float(bqp.const_offset)
    for it in range(3):
        Q_ut = bqp.Q_min_ut.copy()
        const = -float(bqp.const_offset)
        for k, con in enumerate(bqp.constraints):
            a = con.coeffs.astype(np.float64)
            nz = np.nonzero(a != 0.0)[0]
            if con.sense == "le":
                rhs_eff = float(con.rhs) - s_aux[k]
                const += -lam[k] * rhs_eff
                Q_ut[nz, nz] += lam[k] * a[nz]
            elif con.sense == "ge":
                rhs_eff = float(con.rhs) + s_aux[k]
                const += lam[k] * rhs_eff
                Q_ut[nz, nz] -= lam[k] * a[nz]
            else:
                rhs_eff = float(con.rhs)
                const += -lam[k] * rhs_eff
                Q_ut[nz, nz] += lam[k] * a[nz]
            const += _add_quadratic_penalty_strict_upper(Q_ut, a, rhs_eff, 0.5 * rho[k])

        if it < 2:
            sa = solve_qubo_sa(Q_ut, const, time_budget=0.03, seed=det_seed(seed, 9101, it), sweeps_per_read=40)
            x_cur = sa["x"]
            for k, con in enumerate(bqp.constraints):
                lhs = float(con.lhs_value(x_cur))
                if con.sense == "le":
                    g_val = lhs - float(con.rhs)
                    U_k = float(con.slack_upper_bound())
                    s_aux[k] = float(np.clip(-g_val - lam[k] / max(rho[k], 1e-12), 0.0, U_k))
                    lam[k] = max(0.0, lam[k] + rho[k] * g_val)
                    if g_val > 0.0:
                        rho[k] = min((4.0 * c_scale) / scales[k], rho[k] * 1.55)
                elif con.sense == "ge":
                    g_val = float(con.rhs) - lhs
                    U_k = float(con.slack_upper_bound())
                    s_aux[k] = float(np.clip(-g_val - lam[k] / max(rho[k], 1e-12), 0.0, U_k))
                    lam[k] = max(0.0, lam[k] + rho[k] * g_val)
                    if g_val > 0.0:
                        rho[k] = min((4.0 * c_scale) / scales[k], rho[k] * 1.55)
                else:
                    g_val = lhs - float(con.rhs)
                    lam[k] = lam[k] + rho[k] * g_val
                    if abs(g_val) > 0.0:
                        rho[k] = min((4.0 * c_scale) / scales[k], rho[k] * 1.55)

    return qubo_to_ising(Q_ut, const)


def load_annealer_topology(topology: str = "P16") -> tuple[Any, list[tuple[int, int]], set[tuple[int, int]]]:
    """Construct Pegasus P16 (5640 qubits) or Zephyr Z15 (7440 qubits) hardware graph."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        import dwave_networkx as dnx

    if topology == "P16":
        G = dnx.pegasus_graph(16)
    elif topology == "Z15":
        G = dnx.zephyr_graph(15)
    else:
        raise ValueError(f"Unsupported annealer topology: {topology}")
    edges = [(int(u), int(v)) for u, v in G.edges()]
    return G, edges, set(edges)


def find_minor_embedding(
    Q_or_J: np.ndarray,
    n_logical: int,
    target_edges: Sequence[tuple[int, int]],
    seed: int = 42,
    timeout_s: float = 15.0,
    tries: int = 1,
    chainlength_patience: int | None = None,
) -> dict[int, list[int]]:
    """Heuristic minor embedding via single-threaded minorminer."""
    import minorminer

    src_edges = build_source_edges(Q_or_J, n_logical)
    kwargs: dict[str, Any] = {
        "random_seed": int(seed),
        "timeout": float(timeout_s),
        "tries": int(tries),
        "threads": 1,
    }
    if chainlength_patience is not None:
        kwargs["chainlength_patience"] = int(chainlength_patience)
    emb = minorminer.find_embedding(src_edges, target_edges, **kwargs)
    return {int(k): [int(v) for v in vs] for k, vs in emb.items()}


def find_busclique_embedding(n_logical: int, target_graph: Any) -> dict[int, list[int]]:
    """Deterministic structured clique embedding K_M via busclique (Fig. 5(b), SM Sec. S4.2)."""
    from minorminer.busclique import find_clique_embedding

    emb = find_clique_embedding(int(n_logical), target_graph)
    return {int(k): [int(v) for v in vs] for k, vs in emb.items()}


def uniform_torque_chain_strength(
    h: np.ndarray,
    J: np.ndarray,
    prefactor: float = math.sqrt(2.0),
) -> float:
    """Uniform Torque Compensation chain strength J_UTC = prefactor * sqrt(<J^2> * <deg>)."""
    J_arr = np.asarray(J, dtype=np.float64)
    J_sym = np.triu(J_arr, k=1)
    J_sym = J_sym + J_sym.T
    nz_mask = np.abs(J_sym) > 1e-12
    deg = np.sum(nz_mask, axis=1)
    active = deg > 0
    if not np.any(active):
        h_arr = np.asarray(h, dtype=np.float64)
        return float(max(1.0, np.max(np.abs(h_arr)))) if h_arr.size else 1.0
    rms_J = float(np.sqrt(np.mean(J_sym[nz_mask] ** 2)))
    avg_deg = float(np.mean(deg[active]))
    return float(prefactor * rms_J * math.sqrt(avg_deg))


def build_physical_ising(
    h: np.ndarray,
    J_ut: np.ndarray,
    embedding: Mapping[int, Sequence[int]],
    target_edge_set: set[tuple[int, int]],
    chain_strength: float,
) -> tuple[np.ndarray, np.ndarray, list[int], dict[int, int]]:
    """Map logical Ising (h, J_ut) onto embedded physical chains with ferromagnetic -J_F.

    Distributes local fields h_i / |C_i| uniformly across chain C_i, assigns intra-chain
    ferromagnetic couplers -chain_strength, and splits logical couplers J_ij / |B_ij|
    uniformly across physical inter-chain bridges.
    """
    verts = sorted({int(v) for ch in embedding.values() for v in ch})
    idx = {v: k for k, v in enumerate(verts)}
    P = len(verts)
    hp = np.zeros(P, dtype=np.float64)
    Jp = np.zeros((P, P), dtype=np.float64)

    for i, chain in embedding.items():
        ch_list = [int(v) for v in chain]
        c_len = float(len(ch_list))
        for v in ch_list:
            hp[idx[v]] += float(h[int(i)]) / c_len
        for a_i in range(len(ch_list)):
            v = ch_list[a_i]
            for b_i in range(a_i + 1, len(ch_list)):
                w = ch_list[b_i]
                if (v, w) in target_edge_set or (w, v) in target_edge_set:
                    p1, p2 = sorted((idx[v], idx[w]))
                    Jp[p1, p2] += -float(chain_strength)

    Ju = np.triu(np.asarray(J_ut, dtype=np.float64), k=1)
    ei, ej = np.nonzero(np.abs(Ju) > 1e-12)
    for i_np, j_np in zip(ei, ej):
        i_l, j_l = int(i_np), int(j_np)
        bridges = [
            (int(v), int(w))
            for v in embedding[i_l]
            for w in embedding[j_l]
            if (int(v), int(w)) in target_edge_set or (int(w), int(v)) in target_edge_set
        ]
        if not bridges:
            raise RuntimeError(f"Invalid minor embedding: missing bridge between {i_l} and {j_l}.")
        share = float(Ju[i_l, j_l]) / float(len(bridges))
        for v, w in bridges:
            p1, p2 = sorted((idx[v], idx[w]))
            Jp[p1, p2] += share

    return hp, Jp, verts, idx


def compute_pegasus_topology_pair(
    M: int = 24,
    m: int = 5,
    density: float = 0.12,
    embed_seed: int = 42,
    tries: int = 10,
) -> dict[str, Any]:
    """Deterministic Pegasus P16 minor-embedding pair for sparse ADMM vs dense AL-QUBO (Fig. 5(a))."""
    inst_seed = det_seed(5501, M)
    bqp = generate_retail_bqp(M=M, m=m, density=density, p_halo=0.40, seed=inst_seed)
    sp_edges = build_source_edges(bqp.W_min_upper, M)
    _, J_al, _ = build_al_qubo_ising(bqp, seed=det_seed(5502, M))
    al_edges = build_source_edges(J_al, M)

    G_p16, t_edges, _ = load_annealer_topology("P16")
    emb_sp = find_minor_embedding(
        bqp.W_min_upper, M, t_edges, seed=embed_seed, timeout_s=30.0, tries=tries
    )
    emb_al = find_minor_embedding(
        J_al, M, t_edges, seed=embed_seed, timeout_s=30.0, tries=tries
    )
    if len(emb_sp) != M or len(emb_al) != M:
        raise RuntimeError("Minor embedding failed on Pegasus P16 topology pair.")

    lens_sp = [len(ch) for ch in emb_sp.values()]
    lens_al = [len(ch) for ch in emb_al.values()]
    return {
        "instance": {"M": M, "m": m, "density": density, "p_halo": 0.40, "inst_seed": inst_seed},
        "embed_seed": embed_seed,
        "graph": G_p16,
        "admm_2block": {
            "logical_edges": sp_edges,
            "embedding": emb_sp,
            "n_phys": int(sum(lens_sp)),
            "l_max": int(max(lens_sp)),
            "l_mean": float(np.mean(lens_sp)),
        },
        "al_qubo": {
            "logical_edges": al_edges,
            "embedding": emb_al,
            "n_phys": int(sum(lens_al)),
            "l_max": int(max(lens_al)),
            "l_mean": float(np.mean(lens_al)),
        },
    }


# ---------------------------------------------------------------------------
# Chain-break decoders: majority_vote vs energy_decode (Sec. V.C, Fig. 6(b))
# ---------------------------------------------------------------------------


def _ising_energy_logical(s: np.ndarray, h_log: np.ndarray, J_sym: np.ndarray) -> float:
    sf = np.asarray(s, dtype=np.float64)
    return float(np.dot(h_log, sf) + 0.5 * float(sf @ J_sym @ sf))


def decode_majority_vote(
    phys_spins: np.ndarray,
    chain_indices: Sequence[Sequence[int]],
    rng: np.random.Generator,
) -> tuple[np.ndarray, float, int]:
    """Unbiased majority-vote chain-break decoder with symmetric random tie resolution (Sec. V.C).

    Returns (logical_spins in {-1, +1}^M, chain_break_fraction f_cb, n_even_ties).
    """
    n_log = len(chain_indices)
    s_mv = np.ones(n_log, dtype=np.int8)
    n_broken = 0
    n_ties = 0
    for li, c_idxs in enumerate(chain_indices):
        vals = phys_spins[c_idxs]
        s_sum = int(np.sum(vals))
        if abs(s_sum) < len(c_idxs):
            n_broken += 1
        if s_sum > 0:
            s_mv[li] = 1
        elif s_sum < 0:
            s_mv[li] = -1
        else:
            n_ties += 1
            s_mv[li] = 1 if float(rng.random()) < 0.5 else -1
    f_cb = float(n_broken) / float(max(n_log, 1))
    return s_mv, f_cb, n_ties


def _coord_descent_broken_only(
    s_init: np.ndarray,
    broken_indices: Sequence[int],
    h_log: np.ndarray,
    J_sym: np.ndarray,
    max_sweeps: int = 3,
    tol: float = 1e-12,
) -> np.ndarray:
    s = np.asarray(s_init, dtype=np.int8).copy()
    if len(broken_indices) == 0:
        return s
    f = h_log + J_sym @ s.astype(np.float64)
    for _ in range(int(max_sweeps)):
        improved = False
        drops = [(float(s[i]) * float(f[i]), int(i)) for i in broken_indices]
        drops.sort(reverse=True)
        for _, i in drops:
            if float(s[i]) * float(f[i]) > tol:
                old_si = int(s[i])
                s[i] = -old_si
                f += (-2.0 * float(old_si)) * J_sym[:, i]
                improved = True
        if not improved:
            break
    return s


def decode_energy_min(
    phys_spins: np.ndarray,
    chain_indices: Sequence[Sequence[int]],
    h_logical: np.ndarray,
    J_sym: np.ndarray,
    rng: np.random.Generator,
    max_sweeps: int = 3,
) -> tuple[np.ndarray, np.ndarray, float, int, float]:
    """Paired chain-break decoding: unbiased majority_vote vs greedy unquantized energy_decode.

    Freezes all intact chains U and greedily minimizes the exact unquantized logical Ising
    energy strictly over broken chains B (Sec. V.C, Fig. 6(b), Table S3 Panels C-D).
    Guarantees E_log(s_ed) <= E_log(s_mv) and s_ed = s_mv identically when f_cb = 0.

    Returns (s_majority_vote, s_energy_decode, f_cb, n_even_ties, energy_gain_mv_minus_ed).
    """
    n_log = len(chain_indices)
    s_mv = np.ones(n_log, dtype=np.int8)
    broken: list[int] = []
    n_ties = 0

    for li, c_idxs in enumerate(chain_indices):
        vals = phys_spins[c_idxs]
        s_sum = int(np.sum(vals))
        if abs(s_sum) < len(c_idxs):
            broken.append(li)
        if s_sum > 0:
            s_mv[li] = 1
        elif s_sum < 0:
            s_mv[li] = -1
        else:
            n_ties += 1
            s_mv[li] = 1 if float(rng.random()) < 0.5 else -1

    f_cb = float(len(broken)) / float(max(n_log, 1))
    if not broken:
        return s_mv, s_mv.copy(), 0.0, 0, 0.0

    # Priority-queue greedy assignment on broken chains using unquantized local fields
    s_greedy = s_mv.copy()
    s_greedy[broken] = 0
    f_rem = h_logical + J_sym @ s_greedy.astype(np.float64)
    remaining = list(broken)
    while remaining:
        best_pos = 0
        best_abs = -1.0
        for pos, bi in enumerate(remaining):
            ab = abs(float(f_rem[bi]))
            if ab > best_abs + 1e-14:
                best_abs = ab
                best_pos = pos
        chosen = remaining.pop(best_pos)
        fi = float(f_rem[chosen])
        val = -1 if fi > 1e-14 else (1 if fi < -1e-14 else int(s_mv[chosen]))
        s_greedy[chosen] = val
        if remaining:
            f_rem += float(val) * J_sym[:, chosen]

    s_cand_a = _coord_descent_broken_only(s_greedy, broken, h_logical, J_sym, max_sweeps=max_sweeps)
    s_cand_b = _coord_descent_broken_only(s_mv, broken, h_logical, J_sym, max_sweeps=max_sweeps)

    e_mv = _ising_energy_logical(s_mv, h_logical, J_sym)
    e_a = _ising_energy_logical(s_cand_a, h_logical, J_sym)
    e_b = _ising_energy_logical(s_cand_b, h_logical, J_sym)

    if e_a <= e_b:
        return s_mv, s_cand_a, f_cb, n_ties, float(e_mv - e_a)
    return s_mv, s_cand_b, f_cb, n_ties, float(e_mv - e_b)


def simulate_chain_break_sweep(
    h_logical: np.ndarray,
    J_ut: np.ndarray,
    embedding: Mapping[int, Sequence[int]],
    target_edge_set: set[tuple[int, int]],
    eval_binary_fn: Callable[[np.ndarray], tuple[bool, float]],
    opt_profit: float,
    alphas: Sequence[float] = (0.50, 0.75, 1.00, 1.50, 2.00),
    n_seeds: int = 10,
    num_reads: int = 32,
    num_sweeps: int = 350,
    base_seed: int = 18500,
    levels: int = 20,
    sigma_h: float = 0.05,
    sigma_J: float = 0.02,
    metric_mode: str = "pen100_gap",
) -> dict[str, Any]:
    """Paired physical annealing alpha_F sweep comparing majority_vote vs energy_decode (Sec. V.C).

    Evaluates both decoders on identical L-level noisy physical SA samples under UTC
    chain coupling J_F = alpha_F * J_UTC.
    """
    import neal

    h_arr = np.asarray(h_logical, dtype=np.float64)
    J_u = np.triu(np.asarray(J_ut, dtype=np.float64), k=1)
    J_sym = J_u + J_u.T

    logical = sorted(int(k) for k in embedding.keys())
    chain_lens = [len(embedding[i]) for i in logical]
    J_utc = uniform_torque_chain_strength(h_arr, J_u)

    sampler = neal.SimulatedAnnealingSampler()
    by_alpha: dict[str, dict[str, Any]] = {}

    for alpha in alphas:
        J_F = float(alpha) * J_utc
        hp, Jp, _, idx = build_physical_ising(h_arr, J_u, embedding, target_edge_set, J_F)
        P = len(hp)
        chain_idx_lists = [[idx[int(v)] for v in embedding[i]] for i in logical]

        cbf_list: list[float] = []
        mv_best_list: list[float] = []
        ed_best_list: list[float] = []
        mv_feas_list: list[float] = []
        ed_feas_list: list[float] = []
        ties_total = 0

        for s_i in range(int(n_seeds)):
            rng = np.random.default_rng(det_seed(base_seed, int(round(alpha * 100)), s_i))
            hq, Jq_sym, _ = quantize_ising_active(
                hp, Jp, levels=levels, sigma_h=sigma_h, sigma_J=sigma_J, rng=rng
            )
            Jq_ut = np.triu(Jq_sym, k=1)
            hd = {p_i: float(hq[p_i]) for p_i in range(P)}
            iu, ju = np.nonzero(np.abs(Jq_ut) > 1e-12)
            Jd = {(int(a), int(b)): float(Jq_ut[a, b]) for a, b in zip(iu, ju)}
            ss = sampler.sample_ising(
                hd,
                Jd,
                num_reads=int(num_reads),
                num_sweeps=int(num_sweeps),
                seed=det_seed(base_seed, 991, int(round(alpha * 100)), s_i),
            )
            S = np.asarray(ss.record.sample, dtype=np.int8)
            E = np.asarray(ss.record.energy, dtype=np.float64)
            best_k = int(np.argmin(E))

            cbfs_run: list[float] = []
            for rk in range(S.shape[0]):
                s_mv, s_ed, cbf, n_ties, _ = decode_energy_min(
                    S[rk], chain_idx_lists, h_arr, J_sym, rng
                )
                ties_total += int(n_ties)
                cbfs_run.append(cbf)
                if rk == best_k:
                    x_mv = ((s_mv.astype(np.int64) + 1) // 2)
                    x_ed = ((s_ed.astype(np.int64) + 1) // 2)
                    f_mv, p_mv = eval_binary_fn(x_mv)
                    f_ed, p_ed = eval_binary_fn(x_ed)
                    mv_feas_list.append(1.0 if f_mv else 0.0)
                    ed_feas_list.append(1.0 if f_ed else 0.0)
                    if metric_mode == "pen100_gap":
                        mv_best_list.append(compute_pen100_gap(f_mv, p_mv, opt_profit))
                        ed_best_list.append(compute_pen100_gap(f_ed, p_ed, opt_profit))
                    else:
                        mv_best_list.append(float(p_mv / opt_profit) if f_mv else 0.0)
                        ed_best_list.append(float(p_ed / opt_profit) if f_ed else 0.0)
            cbf_list.append(float(np.mean(cbfs_run)))

        by_alpha[f"a{alpha:.2f}"] = {
            "alpha_F": float(alpha),
            "J_F": float(J_F),
            "cbf_mean": float(np.mean(cbf_list)),
            "n_even_ties_total": int(ties_total),
            "majority_vote": {
                "feas_mean": float(np.mean(mv_feas_list)),
                "metric_mean": float(np.mean(mv_best_list)),
                "metric_std": float(np.std(mv_best_list)),
            },
            "energy_decode": {
                "feas_mean": float(np.mean(ed_feas_list)),
                "metric_mean": float(np.mean(ed_best_list)),
                "metric_std": float(np.std(ed_best_list)),
            },
        }

    return {
        "n_logical": int(len(logical)),
        "phys_qubits": int(sum(chain_lens)),
        "max_chain": int(max(chain_lens)),
        "mean_chain": float(np.mean(chain_lens)),
        "J_utc": float(J_utc),
        "by_alpha": by_alpha,
    }


__all__ = [
    "ConstrainedBQP",
    "LinearConstraint",
    "admm_3block_lagrangian",
    "admm_3block_linear_field",
    "build_admm_2block_ising",
    "build_admm_2block_qubo",
    "build_al_qubo_ising",
    "build_physical_ising",
    "build_slack_qubo",
    "build_source_edges",
    "build_unbalanced_qubo",
    "compute_pegasus_topology_pair",
    "compute_penalty_bounds",
    "compute_pen100_gap",
    "decode_energy_min",
    "decode_majority_vote",
    "deduct_preprocessing_budget",
    "det_seed",
    "exact_bruteforce_bqp",
    "find_busclique_embedding",
    "find_minor_embedding",
    "generate_retail_bqp",
    "load_annealer_topology",
    "project_onto_polytope",
    "simulate_chain_break_sweep",
    "solve_admm_2block",
    "solve_al_qubo",
    "solve_highs_milp",
    "solve_mccormick_lp",
    "solve_qubo_exact",
    "solve_qubo_sa",
    "solve_slack_qubo",
    "solve_swap_sa",
    "solve_tabu",
    "solve_unbal_qubo",
    "summarize_tournament_records",
    "uniform_torque_chain_strength",
    "verify_admm_3block_self_locking",
]
