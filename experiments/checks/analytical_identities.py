"""Consolidated analytical and exact-statevector verification of Main Text
Secs. III-VI and Supplemental Material Secs. S1-S6:

  1. Walsh-Hadamard truncation bound [Eq. (5), SM Sec. S1.1, Eqs. (S1)-(S3)]:
     constructive factor-2 tightness (0.999975) and exhaustive 2^{rM}-state check.
  2. Universal surjective code [Eq. (6), Sec. III.A] across K in {3, ..., 32}:
     exact surjectivity (C_p = 0), interior duplicate set I_0 cap I_1, and vanishing
     bilinear truncation mass max ||W_hat^{(>=3)}||_1 <= 1.51e-14.
  3. Non-power-of-two cubic obstruction at K = 7 with exact L_2 residual 1 / sqrt(8)
     (Sec. III.A) and codebook optimality over S_4 / B_2, S_8 / B_3 (840 cosets),
     S_16 / B_4 (14 monotone linear cones), and nonuniform 7-tier ladders (Sec. III.B,
     SM Sec. S3.1).
  4. Analog noise-floor saturation ceilings alpha_max^OH(K) = 2 / (K - 2) and
     alpha_max^DW(K) = 4.0 [Eq. (8), SM Eqs. (S4)-(S6)], plus zero-free-parameter
     guard alpha_NF^* and union-bound certificate alpha_NF^cert [Eq. (7), SM Eqs. (S7)-(S11)].
  5. Exact N = 13 carry-bit minimax barrier profile Delta E_bar = 6.3278 [Sec. IV.B,
     Fig. 4(a)] and symmetrized Metropolis operator S_beta [SM Eq. (S12)].
  6. Three-block ADMM self-locking theorem [Sec. V.A, SM Sec. S1.3, Eqs. (S13)-(S16)]
     and two-block ADMM sparsity invariance W_sub^(k) = W_0 [Eq. (9)].
  7. Encoding-native DW-XY subspace invariance (leakage = 0), single-CNOT controlled-R_Y
     state preparation, and single-SKU dynamical Lie algebras {6, 16, 63, 15}
     [Sec. VI.A, Eq. (10), SM Sec. S1.4, Eqs. (S17)-(S19)].
  8. Distance-5 IBM Heavy-Hex 57-qubit topology and noiseless unitary equivalence of
     SABRE-routed 1x and 3x-folded circuits <= 5.88e-14 [Sec. VI.B, SM Sec. S5.2].

Usage: python -I experiments/checks/analytical_identities.py
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from qprice_compile import (
    PricingInstance,
    analytical_noise_floor_threshold,
    build_admm_2block_qubo,
    build_dominicks_pricing_instance,
    build_guarded_encoding,
    build_hypercube_graph,
    build_qiskit_circuit,
    build_symmetrized_metropolis,
    compile_circuit_for_topology,
    compute_cnot_budget,
    compute_n13_carry_barrier_profile,
    construct_tight_walsh_instance,
    dw_valid_state_indices,
    encode_domain_wall_no_penalty,
    encode_two_spin_binary,
    enumerate_s4_quotient,
    enumerate_s8_quotient,
    eval_qubo_states,
    extract_lp_marginals,
    fold_compiled_circuit_3x,
    fwht_normalized,
    generate_bilinear_pricing_instance,
    generate_compact_budget_bqp,
    generate_potts_pricing_instance,
    generate_retail_bqp,
    get_coupling_map,
    heavy_hex_d5_planar_layout,
    monotone_linear_cones,
    optimize_surjective_codebook,
    penalty_saturation_ceiling,
    predict_degradation_probability,
    prep_dw_uniform_state,
    run_gate_level_trajectory,
    s8_cone2_codebook,
    search_optimal_permutation,
    spin_count,
    standard_binary_codebook,
    surj_lin_codebook,
    surjective_weights,
    verify_admm_3block_self_locking,
    verify_dw_xy_leakage,
    verify_dw_xy_subspace_restriction,
    verify_k7_cubic_obstruction,
    verify_penalty_saturation_ceilings,
    verify_routed_equivalence,
    verify_single_sku_dla,
    verify_walsh_bound_exact,
    walsh_ising_projection,
    warmstart_thetas,
)


def _check_walsh_tightness_and_bruteforce() -> dict[str, float]:
    # SM Sec. S1.1, Eqs. (S2)-(S3): ratio = 1 - delta / (2(c_3 + c_4)) = 0.999975.
    ratios: list[float] = []
    for c3, c4 in ((0.0, 2.0), (2.0, 0.0), (1.2, 0.8)):
        inst = construct_tight_walsh_instance(c3=c3, c4=c4, delta=1e-4)
        res = verify_walsh_bound_exact(inst, standard_binary_codebook(2))
        if not res["bound_holds"]:
            raise AssertionError("Eq. (5) violated on constructive tightness instance")
        ratios.append(float(res["tightness_ratio"]))

    cb_bin = standard_binary_codebook(2)
    ladders = [
        np.array([0.0, 0.10, 0.20, 0.30]),
        np.array([0.0, 0.05, 0.15, 0.33]),
        np.array([0.0, 0.10, 0.25, 0.50]),
    ]
    n_checked = 0
    n_violations = 0
    for l_idx, disc in enumerate(ladders):
        for s in range(10):
            inst = generate_bilinear_pricing_instance(M=4, K=4, discounts=disc, seed=200 + 30 * l_idx + s)
            res = verify_walsh_bound_exact(inst, cb_bin)
            n_checked += 1
            if not res["bound_holds"]:
                n_violations += 1
            if l_idx == 0:
                W_potts = {
                    e: blk + float(np.max(np.abs(blk))) * np.eye(4, dtype=np.float64)
                    for e, blk in inst.W.items()
                }
                inst_na = PricingInstance(
                    M=4, K=4, discounts=disc, pi=inst.pi.copy(), W=W_potts, is_bilinear=False
                )
                res_na = verify_walsh_bound_exact(inst_na, cb_bin)
                n_checked += 1
                if not res_na["bound_holds"]:
                    n_violations += 1

    return {
        "max_tightness_ratio": max(ratios),
        "n_bruteforce_checked": float(n_checked),
        "n_violations": float(n_violations),
    }


def _check_universal_surjective_k3_to_k32() -> dict[str, float]:
    max_w_ge3 = 0.0
    max_d_ge2 = 0.0
    all_surj = True
    all_dup_exact = True

    for K in range(3, 33):
        r = spin_count(K)
        N = 1 << r
        w = surjective_weights(K)
        cb = surj_lin_codebook(K)

        # Eq. (6): I_0 = {0..2^{r-1}-1}, I_1 = {K-2^{r-1}..K-1}, duplicate interior I_0 cap I_1.
        counts = np.bincount(cb, minlength=K)
        is_surj = bool(np.all(counts >= 1) and len(counts) == K and sum(w) == K - 1)
        expected_dup = set(range(K - (1 << (r - 1)), 1 << (r - 1))) if K < N else set()
        actual_dup = {int(k) for k in range(K) if counts[k] == 2}
        dup_ok = bool(actual_dup == expected_dup and np.all((counts == 1) | (counts == 2)))
        all_surj = all_surj and is_surj
        all_dup_exact = all_dup_exact and dup_ok

        d_unif = np.linspace(0.0, 0.30, K, dtype=np.float64)
        dh = fwht_normalized(d_unif[cb])
        pop = np.array([m.bit_count() for m in range(N)], dtype=np.int64)
        max_d_ge2 = max(max_d_ge2, float(np.sum(np.abs(dh[pop >= 2]))))

        rng = np.random.default_rng(17200 + K)
        m_bench = 6
        p_reg = rng.uniform(3.0, 8.0, size=m_bench)
        cost = p_reg * rng.uniform(0.50, 0.65, size=m_bench)
        q0 = rng.uniform(5.0, 15.0, size=m_bench)
        b0 = rng.uniform(1.5, 2.5, size=m_bench)
        pi = np.zeros((m_bench, K), dtype=np.float64)
        for i in range(m_bench):
            pi[i] = (p_reg[i] * (1.0 - d_unif) - cost[i]) * q0[i] * ((1.0 - d_unif) ** (-b0[i]))
        W: dict[tuple[int, int], np.ndarray] = {}
        dd = np.outer(d_unif, d_unif)
        for i in range(m_bench):
            for j in range(i + 1, m_bench):
                if rng.random() < 0.60:
                    sgn = -1.0 if rng.random() < 0.45 else 1.0
                    W[(i, j)] = sgn * rng.uniform(5.0, 20.0) * dd
        inst = PricingInstance(M=m_bench, K=K, discounts=d_unif, pi=pi, W=W, is_bilinear=True)
        _, _, _, audit = walsh_ising_projection(inst, cb)
        max_w_ge3 = max(max_w_ge3, audit.W_ge3_l1)

    return {
        "all_surjective": float(all_surj),
        "all_dup_exact": float(all_dup_exact),
        "max_d_ge2_l1": max_d_ge2,
        "max_W_ge3_l1": max_w_ge3,
        "k32_qubit_ratio_vs_dw": 31.0 / 5.0,
        "k32_coupler_ratio_vs_dw": (31.0 ** 2) / (5.0 ** 2),
    }


def _check_codebook_optimality() -> dict[str, float]:
    # S_4 / B_2: binary uniquely achieves ||W_hat^{(>=3)}||_1 = 0 on uniform bilinear ladders.
    inst_k4 = generate_bilinear_pricing_instance(M=6, K=4, seed=401)
    s4_res = search_optimal_permutation(inst_k4)
    s4_scores = {c["name"]: c["total_ge3_l1"] for c in s4_res["classes"]}

    # S_8 / B_3: 840 cosets, 2 monotone cones; Cone-2 achieves W_ge3_l1 = 0 on balanced-gap ladder.
    s8_quot = enumerate_s8_quotient()
    d_cone2 = np.array([0.00, 0.10, 0.12, 0.15, 0.22, 0.25, 0.27, 0.37], dtype=np.float64)
    inst_k8 = generate_bilinear_pricing_instance(M=6, K=8, discounts=d_cone2, seed=801)
    _, _, _, aud_bin = walsh_ising_projection(inst_k8, standard_binary_codebook(3))
    _, _, _, aud_c2 = walsh_ising_projection(inst_k8, s8_cone2_codebook())
    s8_opt = search_optimal_permutation(inst_k8)

    # S_16 / B_4: 14 monotone linear-order cones.
    cones_r4 = monotone_linear_cones(4, n_samples=40_000, seed=0)

    # Nonuniform 7-tier retail ladder (Sec. III.B): Surj-Opt strictly beats canonical Surj-Lin.
    d_nonunif7 = np.array([0.00, 0.05, 0.15, 0.20, 0.30, 0.40, 0.50], dtype=np.float64)
    inst_k7 = generate_bilinear_pricing_instance(M=6, K=7, discounts=d_nonunif7, seed=701)
    opt7 = optimize_surjective_codebook(d_nonunif7, inst=inst_k7, seed=701)

    return {
        "s4_classes": float(len(enumerate_s4_quotient())),
        "s4_binary_l1": float(s4_scores["binary"]),
        "s4_gray_l1": float(s4_scores["gray"]),
        "s8_classes": float(len(s8_quot)),
        "s8_cone2_W_ge3_l1": float(aud_c2.W_ge3_l1),
        "s8_cone2_reduction_x": float(aud_bin.total_ge3_l1 / max(aud_c2.total_ge3_l1, 1e-15)),
        "s8_opt_matches_cone2": float(abs(s8_opt["best_ge3_l1"] - aud_c2.total_ge3_l1) < 1e-12),
        "s16_monotone_cones": float(len(cones_r4)),
        "nonunif7_reduction_x": float(opt7["reduction_factor"]),
    }


def _check_noisefloor_and_ceilings() -> dict[str, float]:
    # Eq. (8), SM Eqs. (S4)-(S6): alpha_max^OH(K) = 2 / (K - 2) and alpha_max^DW(K) = 4.0.
    ceil_res = verify_penalty_saturation_ceilings((3, 4, 5, 6, 8, 12, 16))
    oh_k4_ceil = penalty_saturation_ceiling("OH", 4)
    oh_k8_ceil = penalty_saturation_ceiling("OH", 8)
    dw_k8_ceil = penalty_saturation_ceiling("DW", 8)
    oh_asym_k12 = penalty_saturation_ceiling("OH", 12, h_max_over_j_max=4.0)

    # Eq. (7), SM Eqs. (S7)-(S11): noise-floor guard alpha_NF^* and OH ceiling crossing at K = 8.
    inst_k8 = build_dominicks_pricing_instance(
        "dominicks_canned_soup",
        M_sub=12,
        discounts=np.linspace(0.0, 0.35, 8),
        estimator="sparse_omp",
    )
    g_oh = build_guarded_encoding(inst_k8, "OH", alpha_floor=0.0, levels=20)
    g_dw = build_guarded_encoding(inst_k8, "DW", alpha_floor=0.0, levels=20)
    nf_oh = analytical_noise_floor_threshold(
        "OH",
        M=inst_k8.M,
        K=8,
        d_act_mean=g_oh["d_act_mean"],
        d_act_max=g_oh["d_act_max"],
        L=20,
        sigma_h=0.05,
        sigma_J=0.02,
    )
    nf_dw = analytical_noise_floor_threshold(
        "DW",
        M=inst_k8.M,
        K=8,
        d_act_mean=g_dw["d_act_mean"],
        d_act_max=g_dw["d_act_max"],
        L=20,
        sigma_h=0.05,
        sigma_J=0.02,
    )

    # Unclamped DW cliff95 satisfies P_feas(alpha_cliff_95) = 0.95 [SM Eqs. (S9)-(S11)].
    pred_dw_95 = predict_degradation_probability(
        "DW",
        M=inst_k8.M,
        K=8,
        alpha=nf_dw["alpha_cliff_95"],
        d_act_mean=g_dw["d_act_mean"],
        L=20,
        sigma_h=0.05,
        sigma_J=0.02,
    )
    pred_dw_erase = predict_degradation_probability(
        "DW",
        M=inst_k8.M,
        K=8,
        alpha=0.5 * nf_dw["alpha_q_erase"],
        d_act_mean=g_dw["d_act_mean"],
        L=20,
        sigma_h=0.05,
        sigma_J=0.02,
    )

    return {
        "max_err_oh": float(ceil_res["max_err_oh"]),
        "max_err_dw": float(ceil_res["max_err_dw"]),
        "alpha_max_oh_k4": float(oh_k4_ceil),
        "alpha_max_oh_k8": float(oh_k8_ceil),
        "alpha_max_dw_k8": float(dw_k8_ceil),
        "alpha_max_oh_k12_rh4": float(oh_asym_k12),
        "oh_k8_alpha_nf_star": float(nf_oh["alpha_nf_star"]),
        "oh_k8_cliff95_beyond_ceiling": float(nf_oh["cliff95_beyond_ceiling"]),
        "dw_k8_alpha_nf_star": float(nf_dw["alpha_nf_star"]),
        "dw_k8_cliff95_beyond_ceiling": float(nf_dw["cliff95_beyond_ceiling"]),
        "dw_k8_pfeas_at_cliff95_err": abs(float(pred_dw_95["p_feas"]) - 0.95),
        "dw_k8_pfeas_below_erase": float(pred_dw_erase["p_feas"]),
    }


def _check_n13_barrier_and_metropolis() -> dict[str, float]:
    # Sec. IV.B, Fig. 4(a): exact N = 13 carry-bit minimax barrier Delta E_bar = 6.3278.
    prof = compute_n13_carry_barrier_profile(s_idx=1, start_node=4133)

    # SM Eq. (S12): symmetry and stationary eigenvector S_beta v_0 = v_0 of Metropolis operator.
    bqp = generate_compact_budget_bqp(M=6, B=4, w_max=2, density=0.35, f_halo=0.40, seed=101)
    ind, idx, X = build_hypercube_graph(6)
    E = eval_qubo_states(bqp.Q_min_ut, -bqp.const_offset, X)
    beta = 1.5
    S = build_symmetrized_metropolis(E, ind, idx, beta=beta).toarray()
    sym_err = float(np.max(np.abs(S - S.T)))
    v0 = np.exp(-0.5 * beta * (E - float(np.min(E))))
    v0 /= float(np.linalg.norm(v0))
    stat_err = float(np.linalg.norm(S @ v0 - v0))

    return {
        "barrier_13bit_norm": float(prof["barrier_13bit_norm"]),
        "barrier_10bit_norm": float(prof["barrier_10bit_norm"]),
        "barrier_penalty_free_norm": float(prof["barrier_penalty_free_norm"]),
        "start_slack_is_100": float(prof["start_slack_bits_msb"] == "100"),
        "metropolis_sym_err": sym_err,
        "metropolis_stat_err": stat_err,
    }


def _check_admm_self_locking_and_sparsity() -> dict[str, float]:
    # SM Sec. S1.3, Eqs. (S13)-(S16): 3-block ADMM self-locking fixed point at infeasible x.
    bqp = generate_retail_bqp(M=10, m=5, density=0.25, p_halo=0.40, seed=42)
    x_infeas = np.ones(bqp.M, dtype=np.int64)
    if bqp.is_feasible(x_infeas):
        raise AssertionError("All-ones state unexpectedly feasible for budget-constrained BQP")

    eta = 1.0
    probe = verify_admm_3block_self_locking(bqp, x_infeas, rho=10.0, eta=eta)
    rho_lock = 1.25 * float(probe["rho_lock_threshold"])
    res = verify_admm_3block_self_locking(bqp, x_infeas, rho=rho_lock, eta=eta)

    # Eq. (9): two-block ADMM Block-1 sub-QUBO preserves W_sub^(k) = W_0 exactly.
    rng = np.random.default_rng(7)
    Q_sub, _ = build_admm_2block_qubo(
        bqp,
        z=rng.uniform(0.0, 1.0, size=bqp.M),
        lam=rng.normal(0.0, 1.0, size=bqp.M),
        rho=2.5,
    )
    w_diff = float(np.max(np.abs(np.triu(Q_sub, k=1) - bqp.W_min_upper)))

    return {
        "dual_prefactor": float(res["dual_prefactor"]),
        "rho_lock_threshold": float(res["rho_lock_threshold"]),
        "eq_s15_max_err": float(res["eq_s15_max_err"]),
        "eq_s16_min_margin": float(res["eq_s16_min_margin"]),
        "z_fixed_err": float(res["z_fixed_err"]),
        "y_fixed_err": float(res["y_fixed_err"]),
        "lam_eta_y_err": float(res["lam_eta_y_err"]),
        "self_locked": float(res["is_self_locked_fixed_point"]),
        "two_block_w_diff": w_diff,
    }


def _check_dwxy_invariance_and_dla() -> dict[str, float]:
    # Eq. (10), SM Sec. S1.4, Eqs. (S17)-(S19): subspace restriction, leakage = 0, and DLA.
    sub_k4 = verify_dw_xy_subspace_restriction(K=4)
    sub_k5 = verify_dw_xy_subspace_restriction(K=5)
    leak = verify_dw_xy_leakage(M=3, K=4)
    dla = verify_single_sku_dla(K=4)

    # SM Eq. (S18): single-CNOT controlled-R_Y preparation produces exact uniform superposition on S_DW.
    psi_dw = prep_dw_uniform_state(M=1, K=4)
    valid = set(dw_valid_state_indices(4))
    expected_amp = 0.5
    prep_err = max(
        abs(float(np.abs(psi_dw[idx])) - (expected_amp if idx in valid else 0.0))
        for idx in range(len(psi_dw))
    )

    inst = generate_bilinear_pricing_instance(M=3, K=4, seed=11)
    enc_dw = encode_domain_wall_no_penalty(inst)
    budget = compute_cnot_budget("DW-XY", enc_dw, p_layers=1)

    return {
        "sub_k4_err": float(sub_k4["max_subspace_restriction_err"]),
        "sub_k4_off_block": float(sub_k4["max_off_block_coupling"]),
        "sub_k5_exact": float(sub_k5["exact_invariance"]),
        "max_dw_xy_leakage": float(leak["max_dw_xy_leakage"]),
        "min_naive_xy_pfeas": float(leak["min_naive_raw_xy_P_feas"]),
        "prep_dw_err": float(prep_err),
        "dw_xy_prep_cnot": float(budget["prep_cnot"]),
        "dw_xy_mixer_cnot": float(budget["mixer_cnot_per_layer"]),
        "dla_dw_xy_so4": float(dla["DW_XY_subspace_soK"]),
        "dla_dw_xy_z_u1_su4": float(dla["DW_XY_plus_Z_subspace_u1_suK"]),
        "dla_dw_x_su8": float(dla["DW_X_full_3q_su8"]),
        "dla_two_spin_su4": float(dla["two_spin_full_2q_su4"]),
        "dla_oh_path_so4": float(dla["OH_path_XY_subspace_soK"]),
        "dla_oh_ring": float(dla["OH_ring_XY_full_2powK"]),
    }


def _check_heavyhex_and_fold3x_equivalence() -> dict[str, float]:
    # Sec. VI.B, SM Sec. S5.2: 57-qubit Heavy-Hex topology and <= 5.88e-14 routed/3x-folded equivalence.
    cm = get_coupling_map("ibm_heavy_hex")
    pos, edges = heavy_hex_d5_planar_layout()
    n_qubits_hh = int(cm.size())
    n_edges_hh = len(edges)
    all_nodes_placed = float(len(pos) == 57 and all(u in pos and v in pos for u, v in edges))

    inst = generate_potts_pricing_instance(M=3, K=4, density=1.0, halo_frac=0.75, seed=301)
    enc_2s = encode_two_spin_binary(inst)
    enc_dw = encode_domain_wall_no_penalty(inst)
    lp = extract_lp_marginals(inst)
    thetas = warmstart_thetas(lp["c_star"], eps=0.25)

    test_cases = [
        ("2-spin-X", enc_2s, [0.41, -0.33], {}),
        ("2-spin-WS-LP", enc_2s, [0.37, 0.29], {"thetas": thetas}),
        ("DW-XY", enc_dw, [0.28, -0.45], {}),
    ]

    max_err_1x = 0.0
    max_err_3x = 0.0
    fold_ratio_exact = True
    for method, enc, params, extra in test_cases:
        e_scale = max(float(np.max(np.abs(enc.h))), float(np.max(np.abs(enc.J))), 1e-9)
        psi_ref = run_gate_level_trajectory(
            method, enc, p=1, params=params, e_scale=e_scale, extra=extra, p_2q=0.0, rng=None
        )
        probs_ref = np.abs(psi_ref) ** 2

        qc = build_qiskit_circuit(method, enc, p=1, params=params, e_scale=e_scale, extra=extra)
        comp_1x = compile_circuit_for_topology(qc, topology="ibm_heavy_hex", seed_transpiler=42)
        comp_3x = fold_compiled_circuit_3x(comp_1x)

        eq_1x = verify_routed_equivalence(comp_1x, probs_ref, tol=5.88e-14)
        eq_3x = verify_routed_equivalence(comp_3x, probs_ref, tol=5.88e-14)
        max_err_1x = max(max_err_1x, float(eq_1x["max_prob_err"]))
        max_err_3x = max(max_err_3x, float(eq_3x["max_prob_err"]))
        fold_ratio_exact = fold_ratio_exact and (comp_3x.cx_count == 3 * comp_1x.cx_count)

    return {
        "n_qubits_hh": float(n_qubits_hh),
        "n_edges_hh": float(n_edges_hh),
        "all_nodes_placed": all_nodes_placed,
        "max_routed_1x_err": max_err_1x,
        "max_folded_3x_err": max_err_3x,
        "fold_ratio_exact": float(fold_ratio_exact),
    }


def main() -> int:
    tb = _check_walsh_tightness_and_bruteforce()
    univ = _check_universal_surjective_k3_to_k32()
    k7 = verify_k7_cubic_obstruction()
    opt = _check_codebook_optimality()
    nf = _check_noisefloor_and_ceilings()
    bar = _check_n13_barrier_and_metropolis()
    admm = _check_admm_self_locking_and_sparsity()
    dwxy = _check_dwxy_invariance_and_dla()
    hh = _check_heavyhex_and_fold3x_equivalence()

    print("Consolidated analytical identity verification (Main Secs. III-VI & SM Secs. S1-S6):")
    print(f"  [Eq. (5) / S1.1] Constructive tightness ratio       : {tb['max_tightness_ratio']:.6f}")
    print(
        f"  [Eq. (5)]        Brute-force violations             : "
        f"{int(tb['n_violations'])} / {int(tb['n_bruteforce_checked'])}"
    )
    print(
        f"  [Eq. (6)]        Surjective K=3..32 exact           : "
        f"{bool(univ['all_surjective'] and univ['all_dup_exact'])} "
        f"(max ||W_hat^(>=3)||_1 = {univ['max_W_ge3_l1']:.2e})"
    )
    print(
        f"  [Sec. III.A]     K=7 cubic L2 residual vs 1/sqrt(8) : "
        f"{k7['residual_l2']:.12f} vs {k7['analytic_residual_l2']:.12f}"
    )
    print(
        f"  [SM S3.1]        S8/B3 ({int(opt['s8_classes'])} cosets), S16/B4 ({int(opt['s16_monotone_cones'])} cones), "
        f"Surj-Opt gain: {opt['nonunif7_reduction_x']:.2f}x"
    )
    print(
        f"  [Eqs. (7)-(8)]   Ceilings err (OH / DW)             : "
        f"{nf['max_err_oh']:.2e} / {nf['max_err_dw']:.2e} "
        f"(alpha_max OH K=8: {nf['alpha_max_oh_k8']:.4f}, DW: {nf['alpha_max_dw_k8']:.1f})"
    )
    print(
        f"  [Eq. (7) / S1.2] alpha_NF^* (K=8 OH / DW)           : "
        f"{nf['oh_k8_alpha_nf_star']:.4f} (clamped={bool(nf['oh_k8_cliff95_beyond_ceiling'])}) / "
        f"{nf['dw_k8_alpha_nf_star']:.4f} (P_feas err={nf['dw_k8_pfeas_at_cliff95_err']:.2e})"
    )
    print(
        f"  [Sec. IV.B/S12]  N=13 carry barrier Delta E_bar     : "
        f"{bar['barrier_13bit_norm']:.4f} (10-bit={bar['barrier_10bit_norm']:.1f}, "
        f"Metropolis stat err={bar['metropolis_stat_err']:.2e})"
    )
    print(
        f"  [SM S13-S16]     3-block ADMM self-locking          : "
        f"locked={bool(admm['self_locked'])}, 1-rho/eta={admm['dual_prefactor']:.2f}, "
        f"S15 err={admm['eq_s15_max_err']:.2e}, W_sub diff={admm['two_block_w_diff']:.2e}"
    )
    print(
        f"  [Eq.(10)/S17-19] DW-XY leakage & DLA                : "
        f"leak={dwxy['max_dw_xy_leakage']:.2e} (naive min P_feas={dwxy['min_naive_xy_pfeas']:.3f}), "
        f"DLA={{{int(dwxy['dla_dw_xy_so4'])}, {int(dwxy['dla_dw_xy_z_u1_su4'])}, "
        f"{int(dwxy['dla_dw_x_su8'])}, {int(dwxy['dla_two_spin_su4'])}}}"
    )
    print(
        f"  [Sec. VI.B/S5.2] Heavy-Hex ({int(hh['n_qubits_hh'])}q, {int(hh['n_edges_hh'])} edges) equiv  : "
        f"1x={hh['max_routed_1x_err']:.2e}, 3x-fold={hh['max_folded_3x_err']:.2e}"
    )

    ok = (
        abs(tb["max_tightness_ratio"] - 0.999975) < 1e-12
        and tb["n_violations"] == 0.0
        and univ["all_surjective"] == 1.0
        and univ["all_dup_exact"] == 1.0
        and univ["max_W_ge3_l1"] <= 1.51e-14
        and abs(k7["residual_l2"] - (1.0 / math.sqrt(8.0))) < 1e-12
        and k7["cubic_orthogonality_err"] < 1e-12
        and opt["s4_binary_l1"] < 1e-12
        and opt["s4_gray_l1"] > 0.0
        and opt["s8_classes"] == 840.0
        and opt["s8_cone2_W_ge3_l1"] < 1e-12
        and opt["s8_cone2_reduction_x"] > 1.0
        and opt["s8_opt_matches_cone2"] == 1.0
        and opt["s16_monotone_cones"] == 14.0
        and opt["nonunif7_reduction_x"] >= 1.20
        and nf["max_err_oh"] < 1e-12
        and nf["max_err_dw"] < 1e-12
        and abs(nf["alpha_max_oh_k4"] - 1.0) < 1e-12
        and abs(nf["alpha_max_oh_k8"] - (1.0 / 3.0)) < 1e-12
        and abs(nf["alpha_max_dw_k8"] - 4.0) < 1e-12
        and abs(nf["alpha_max_oh_k12_rh4"] - 0.8) < 1e-12
        and nf["oh_k8_cliff95_beyond_ceiling"] == 1.0
        and nf["dw_k8_cliff95_beyond_ceiling"] == 0.0
        and nf["dw_k8_pfeas_at_cliff95_err"] < 1e-6
        and nf["dw_k8_pfeas_below_erase"] == 0.0
        and abs(bar["barrier_13bit_norm"] - 6.32783365461435) < 1e-9
        and bar["barrier_10bit_norm"] == 0.0
        and bar["barrier_penalty_free_norm"] == 0.0
        and bar["start_slack_is_100"] == 1.0
        and bar["metropolis_sym_err"] < 1e-14
        and bar["metropolis_stat_err"] < 1e-12
        and admm["self_locked"] == 1.0
        and admm["dual_prefactor"] < 0.0
        and admm["eq_s15_max_err"] < 1e-12
        and admm["eq_s16_min_margin"] >= -1e-9
        and admm["z_fixed_err"] < 1e-7
        and admm["y_fixed_err"] < 1e-7
        and admm["lam_eta_y_err"] < 1e-7
        and admm["two_block_w_diff"] == 0.0
        and dwxy["sub_k4_err"] < 1e-14
        and dwxy["sub_k4_off_block"] < 1e-14
        and dwxy["sub_k5_exact"] == 1.0
        and dwxy["max_dw_xy_leakage"] < 1e-14
        and dwxy["min_naive_xy_pfeas"] < 0.20
        and dwxy["prep_dw_err"] < 1e-14
        and dwxy["dw_xy_prep_cnot"] == 6.0
        and dwxy["dw_xy_mixer_cnot"] == 24.0
        and dwxy["dla_dw_xy_so4"] == 6.0
        and dwxy["dla_dw_xy_z_u1_su4"] == 16.0
        and dwxy["dla_dw_x_su8"] == 63.0
        and dwxy["dla_two_spin_su4"] == 15.0
        and hh["n_qubits_hh"] == 57.0
        and hh["all_nodes_placed"] == 1.0
        and hh["fold_ratio_exact"] == 1.0
        and hh["max_routed_1x_err"] <= 5.88e-14
        and hh["max_folded_3x_err"] <= 5.88e-14
    )
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
