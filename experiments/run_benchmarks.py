"""Unified benchmark runner regenerating the numerical suites under data/runs/
(Main Text Secs. II-VI, Tables I-II, Figs. 1-9, and Supplemental Material Secs. S1-S6).

Suites:
  - encodings  : Dominick's POS structural diagnostics, Walsh-Hadamard truncation audits,
                 universal surjective compression (K = 3..32), permutation cones, and
                 nonuniform POS encoding comparisons (Sec. III, Tables I, S1, S2).
  - noisefloor : Analog noise-floor saturation ceilings, quantized noisy SA validation,
                 offset-gauge cardinality bounds, and post-hoc QUBO range compression
                 (Sec. IV.A, Fig. 3, SM Secs. S1.2, S3.3).
  - barriers   : Exact N = 13 carry-bit minimax barrier profile and Metropolis spectral-gap
                 spectroscopy across Slack-QUBO and penalty-free state graphs
                 (Sec. IV.B, Fig. 4, SM Eq. (S12)).
  - admm       : Equal-wall-clock constrained promotion tournament (Sparse two-block ADMM,
                 AL-QUBO, Unbalanced, Slack-QUBO, Swap-SA, Tabu, HiGHS MILP) and
                 3-block ADMM self-locking verification (Sec. V.A-B, Table II, Table S3).
  - embedding  : Pegasus P16 / Zephyr Z15 minor-embedding comparison and chain-break
                 decoder sweep (majority-vote vs energy-minimization) (Sec. V.C, Figs. 5-6).
  - qaoa       : DW-XY invariance & DLA, gradient masking, IBM Heavy-Hex 57-qubit SABRE
                 routing with symmetric readout noise and 1x/3x Richardson ZNE, and
                 strictly fractional-LP warm-start / counterdiabatic benchmarks
                 (Sec. VI, Figs. 7-9, Table S4, Fig. S3).
  - all        : All six suites sequentially.

Usage:
  python -I experiments/run_benchmarks.py --suite all --out-dir data/runs --seed 42
  python -I experiments/run_benchmarks.py --suite all --quick --out-dir /tmp/qprice_smoke_runs
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
import warnings
from pathlib import Path
from typing import Any

import numpy as np
from scipy import optimize

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from qprice_compile import (
    DOMINICKS_CATEGORIES,
    PricingInstance,
    analytical_noise_floor_threshold,
    analyze_landscape_spectrum,
    build_admm_2block_ising,
    build_al_qubo_ising,
    build_budget_slack_qubo,
    build_dominicks_pricing_instance,
    build_feasible_flip_swap_graph,
    build_guarded_encoding,
    build_hypercube_graph,
    build_qiskit_circuit,
    classical_lp_rounding_distributions,
    compile_circuit_for_topology,
    compute_gradient_variance,
    compute_n13_carry_barrier_profile,
    compute_pegasus_topology_pair,
    compute_richardson_zne,
    construct_tight_walsh_instance,
    encode_cardinality_offset_gauge,
    encode_constrained_unbalanced,
    encode_domain_wall,
    encode_domain_wall_no_penalty,
    encode_one_hot,
    encode_one_hot_uncentered_no_penalty,
    encode_surjective,
    encode_two_spin_binary,
    enumerate_s4_quotient,
    enumerate_s8_quotient,
    eval_qubo_states,
    evaluate_compiled_with_readout,
    evaluate_noisy_gate_level,
    exact_finite_shot_metrics,
    extract_lp_marginals,
    find_minor_embedding,
    fold_compiled_circuit_3x,
    generate_bilinear_pricing_instance,
    generate_compact_budget_bqp,
    generate_fractional_lp_instance,
    generate_potts_pricing_instance,
    generate_retail_bqp,
    ising_to_qubo,
    load_annealer_topology,
    load_dominicks_matrices,
    monotone_linear_cones,
    mucke_compress_qubo,
    optimize_constrained_qaoa,
    optimize_qaoa_method,
    optimize_surjective_codebook,
    precompute_retail_lookup,
    predict_degradation_probability,
    quantize_ising_active,
    run_gate_level_trajectory,
    s8_cone2_codebook,
    search_optimal_permutation,
    simulate_chain_break_sweep,
    solve_admm_2block,
    solve_al_qubo,
    solve_constrained_exact,
    solve_constrained_lp,
    solve_highs_milp,
    solve_qubo_sa,
    solve_slack_qubo,
    solve_swap_sa,
    solve_tabu,
    solve_unbal_qubo,
    spin_count,
    standard_binary_codebook,
    structural_pos_metrics,
    summarize_tournament_records,
    surj_adj_codebook,
    surj_lin_codebook,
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
    wilcoxon_holm_family,
)


def _to_jsonable(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_jsonable(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        val = float(obj)
        return None if (math.isnan(val) or math.isinf(val)) else val
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, float) and (math.isnan(obj) or math.isinf(obj)):
        return None
    return obj


def _write_or_merge_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    merged: dict[str, Any] = {}
    if path.exists():
        with path.open("r", encoding="utf-8") as fh:
            merged = json.load(fh)
    merged.update(_to_jsonable(payload))
    with path.open("w", encoding="utf-8") as fh:
        json.dump(merged, fh, indent=2)


def run_encodings_suite(out_dir: Path, seed: int, quick: bool) -> dict[str, Any]:
    """Regenerate pos_datasets.json and walsh_encodings.json (Secs. II.B and III)."""
    t0 = time.perf_counter()
    dom = load_dominicks_matrices()
    pos_records: list[dict[str, Any]] = []
    for cat in DOMINICKS_CATEGORIES:
        entry = dom["categories"][cat]
        pos_records.append(
            {
                "category": cat,
                "M": int(entry["M"]),
                "T": int(entry["T"]),
                "n_stores": int(entry["n_stores"]),
                "promo_rate": float(entry["promo_rate"]),
                "dense_ols": structural_pos_metrics(entry["r_ols"], entry["Q_ols"]),
                "sparse_omp": structural_pos_metrics(entry["r_omp"], entry["Q_omp"]),
            }
        )
    _write_or_merge_json(
        out_dir / "pos_datasets.json",
        {
            "meta": {
                "description": "Empirical Dominick's POS structural interaction-graph diagnostics (Sec. II.B, Table S1).",
                "seed": int(seed),
                "quick": bool(quick),
            },
            "datasets": pos_records,
        },
    )

    # Eq. (5) constructive tightness and exhaustive verification.
    tight = verify_walsh_bound_exact(
        construct_tight_walsh_instance(c3=0.0, c4=2.0, delta=1e-4),
        standard_binary_codebook(2),
    )
    n_bf = 4 if quick else 20
    bf_violations = 0
    for idx in range(n_bf):
        inst = generate_bilinear_pricing_instance(M=4, K=4, seed=seed + 200 + idx)
        if not verify_walsh_bound_exact(inst, standard_binary_codebook(2))["bound_holds"]:
            bf_violations += 1

    # Eq. (6) universal surjective scaling across K.
    k_max = 12 if quick else 32
    univ_rows: list[dict[str, Any]] = []
    for K in range(3, k_max + 1):
        d_unif = np.linspace(0.0, 0.30, K, dtype=np.float64)
        inst_k = generate_bilinear_pricing_instance(M=6, K=K, discounts=d_unif, seed=seed + 17000 + K)
        cb = surj_lin_codebook(K)
        _, _, _, aud = walsh_ising_projection(inst_k, cb)
        univ_rows.append(
            {
                "K": int(K),
                "r": int(spin_count(K)),
                "n_qubits_surj": int(6 * spin_count(K)),
                "n_qubits_dw": int(6 * (K - 1)),
                "n_qubits_oh": int(6 * K),
                "W_ge3_l1": float(aud.W_ge3_l1),
                "pi_ge3_l1": float(aud.pi_ge3_l1),
                "total_ge3_l1": float(aud.total_ge3_l1),
            }
        )

    # Nonuniform Dominick's retail ladders comparing OH, DW, Surj-Lin, Surj-Adj, and Surj-Opt.
    nonunif_ladders = {
        "K5_nonunif": [0.0, 0.05, 0.15, 0.25, 0.40],
        "K7_nonunif": [0.0, 0.05, 0.15, 0.20, 0.30, 0.40, 0.50],
    }
    nonunif_rows: list[dict[str, Any]] = []
    cats_eval = DOMINICKS_CATEGORIES[:2] if quick else DOMINICKS_CATEGORIES
    for cat in cats_eval:
        for lname, disc in nonunif_ladders.items():
            inst = build_dominicks_pricing_instance(cat, M_sub=8 if quick else 12, discounts=disc)
            enc_oh = encode_one_hot(inst, penalty_mode="centered_1flip")
            enc_dw = encode_domain_wall(inst, penalty_mode="1flip")
            enc_lin = encode_surjective(inst, surj_lin_codebook(inst.K), name="surj_lin")
            enc_adj = encode_surjective(inst, surj_adj_codebook(inst.K), name="surj_adj")
            opt_cb = optimize_surjective_codebook(inst.discounts, inst=inst, seed=seed + inst.K)
            nonunif_rows.append(
                {
                    "category": cat,
                    "ladder": lname,
                    "M": int(inst.M),
                    "K": int(inst.K),
                    "oh_dr_signal": float(enc_oh.dr_metrics["dr_signal"]),
                    "dw_dr_signal": float(enc_dw.dr_metrics["dr_signal"]),
                    "surj_lin_dr_signal": float(enc_lin.dr_metrics["dr_signal"]),
                    "surj_adj_dr_signal": float(enc_adj.dr_metrics["dr_signal"]),
                    "surj_lin_W_ge3_l1": float(enc_lin.walsh_audit.W_ge3_l1) if enc_lin.walsh_audit else 0.0,
                    "surj_opt_reduction_x": float(opt_cb["reduction_factor"]),
                }
            )

    # Quotient classes and monotone linear cones (SM Sec. S3.1).
    d_cone2 = np.array([0.00, 0.10, 0.12, 0.15, 0.22, 0.25, 0.27, 0.37], dtype=np.float64)
    inst_k8 = generate_bilinear_pricing_instance(M=6, K=8, discounts=d_cone2, seed=seed + 801)
    _, _, _, aud_bin8 = walsh_ising_projection(inst_k8, standard_binary_codebook(3))
    _, _, _, aud_c2 = walsh_ising_projection(inst_k8, s8_cone2_codebook())
    s8_search = search_optimal_permutation(inst_k8)
    cones_r4 = monotone_linear_cones(4, n_samples=8_000 if quick else 40_000, seed=0)

    payload = {
        "meta": {
            "description": "Walsh-Hadamard bounds, universal surjective codes, and permutation cones (Sec. III).",
            "seed": int(seed),
            "quick": bool(quick),
            "wall_clock_s": float(time.perf_counter() - t0),
        },
        "walsh_bound_audit": {
            "tightness_ratio": float(tight["tightness_ratio"]),
            "bruteforce_checked": int(n_bf),
            "bruteforce_violations": int(bf_violations),
            "k7_cubic_obstruction": verify_k7_cubic_obstruction(),
        },
        "universal_surjective_k3_to_k32": univ_rows,
        "nonuniform_pos_ladders": nonunif_rows,
        "permutation_cones": {
            "s4_classes": len(enumerate_s4_quotient()),
            "s8_classes": len(enumerate_s8_quotient()),
            "s8_cone2_W_ge3_l1": float(aud_c2.W_ge3_l1),
            "s8_cone2_reduction_x": float(aud_bin8.total_ge3_l1 / max(aud_c2.total_ge3_l1, 1e-15)),
            "s8_best_ge3_l1": float(s8_search["best_ge3_l1"]),
            "s16_monotone_cones": len(cones_r4),
        },
    }
    _write_or_merge_json(out_dir / "walsh_encodings.json", payload)
    return payload


def run_noisefloor_suite(out_dir: Path, seed: int, quick: bool) -> dict[str, Any]:
    """Regenerate analog noise-floor validation and compression controls (Sec. IV.A)."""
    t0 = time.perf_counter()
    ceilings = verify_penalty_saturation_ceilings((3, 4, 5, 6, 8, 12, 16))

    cats = ("dominicks_beer", "dominicks_canned_soup") if quick else DOMINICKS_CATEGORIES
    k_vals = (4, 8) if quick else (4, 6, 8)
    noise_grid = ((20, 0.05, 0.02),) if quick else ((10, 0.02, 0.01), (20, 0.05, 0.02), (40, 0.08, 0.03))
    alpha_grid = (0.0, 0.25, 0.50, 1.0) if quick else (0.0, 0.15, 0.30, 0.50, 0.75, 1.0, 1.5, 2.0)
    sa_reads = 8 if quick else 32
    sa_sweeps = 120 if quick else 400

    regimes: list[dict[str, Any]] = []
    for c_idx, cat in enumerate(cats):
        for K in k_vals:
            disc = np.linspace(0.0, 0.35, K, dtype=np.float64)
            inst = build_dominicks_pricing_instance(cat, M_sub=6 if quick else 10, discounts=disc)
            for enc_name in ("OH", "DW"):
                base_g = build_guarded_encoding(inst, enc_name, alpha_floor=0.0, levels=20)
                for L, sig_h, sig_J in noise_grid:
                    th = analytical_noise_floor_threshold(
                        enc_name,
                        M=inst.M,
                        K=K,
                        d_act_mean=base_g["d_act_mean"],
                        d_act_max=base_g["d_act_max"],
                        L=L,
                        sigma_h=sig_h,
                        sigma_J=sig_J,
                    )
                    curve: list[dict[str, Any]] = []
                    for a_idx, alpha in enumerate(alpha_grid):
                        g = build_guarded_encoding(inst, enc_name, alpha_floor=alpha, levels=L)
                        rng = np.random.default_rng(seed + 1000 * c_idx + 100 * K + 10 * L + a_idx)
                        hq, Jq, _ = quantize_ising_active(
                            g["h"], g["J"], levels=L, sigma_h=sig_h, sigma_J=sig_J, rng=rng
                        )
                        Qq, off_q = ising_to_qubo(hq, Jq, 0.0)
                        sa_out = solve_qubo_sa(
                            Qq,
                            off_q,
                            seed=seed + 3000 + a_idx,
                            n_reads=sa_reads,
                            sweeps_per_read=sa_sweeps,
                        )
                        x_sol = sa_out["x"]
                        if enc_name == "OH":
                            feas = bool(np.all(np.sum(x_sol.reshape(inst.M, K), axis=1) == 1))
                        else:
                            u = x_sol.reshape(inst.M, K - 1)
                            feas = True if K <= 2 else bool(np.all(u[:, :-1] >= u[:, 1:]))
                        pred = predict_degradation_probability(
                            enc_name,
                            M=inst.M,
                            K=K,
                            alpha=alpha,
                            d_act_mean=g["d_act_mean"],
                            L=L,
                            sigma_h=sig_h,
                            sigma_J=sig_J,
                        )
                        curve.append(
                            {
                                "alpha": float(alpha),
                                "p_feas_pred": float(pred["p_feas"]),
                                "sa_feasible": feas,
                                "dr_signal": float(g["dr_metrics"]["dr_signal"]),
                                "obj_erasure_frac": float(g["dr_metrics"]["obj_erasure_frac"]),
                            }
                        )
                    regimes.append(
                        {
                            "category": cat,
                            "encoding": enc_name,
                            "M": int(inst.M),
                            "K": int(K),
                            "L": int(L),
                            "sigma_h": float(sig_h),
                            "sigma_J": float(sig_J),
                            "alpha_ceiling": float(th["alpha_ceiling"]),
                            "alpha_nf_cert": float(th["alpha_nf_cert"]),
                            "alpha_nf_star": float(th["alpha_nf_star"]),
                            "curve": curve,
                        }
                    )

    # Secondary compression controls (SM Sec. S3.3): offset-gauge cardinality & post-hoc Mucke compression.
    dom_beer = load_dominicks_matrices()["categories"]["dominicks_beer"]
    m_card = 8 if quick else 12
    r_c = dom_beer["r_omp"][:m_card]
    Q_c = dom_beer["Q_omp"][:m_card, :m_card]
    A_card = max(2, m_card // 2)
    gauge_modes = {
        mode: encode_cardinality_offset_gauge(r_c, Q_c, A=A_card, mode=mode)
        for mode in ("raw_1flip", "gauge_1flip", "offset_gauge")
    }
    mucke_res = mucke_compress_qubo(
        gauge_modes["offset_gauge"]["Q"],
        offset=gauge_modes["offset_gauge"]["offset"],
        mode="G0_ising",
        max_iters=6 if quick else 25,
        seed=seed,
        Q_obj_ut=gauge_modes["offset_gauge"]["Q_obj"],
    )

    payload = {
        "meta": {
            "description": "Analog noise-floor validation, exact ceilings, and compression controls (Sec. IV.A).",
            "seed": int(seed),
            "quick": bool(quick),
            "wall_clock_s": float(time.perf_counter() - t0),
        },
        "penalty_saturation_ceilings": ceilings,
        "noisefloor_36_regimes": regimes,
        "secondary_controls": {
            "cardinality_offset_gauge": {
                mode: {
                    "penalty": float(res["penalty"]),
                    "mu": float(res["mu"]),
                    "dr_raw": float(res["dr_metrics"]["dr_raw"]),
                    "dr_signal": float(res["dr_metrics"]["dr_signal"]),
                    "obj_erasure_frac": float(res["dr_metrics"]["obj_erasure_frac"]),
                }
                for mode, res in gauge_modes.items()
            },
            "mucke_posthoc_compression": {
                "dr_raw_before": float(mucke_res["dr_before"]["dr_raw"]),
                "dr_raw_after": float(mucke_res["dr_after"]["dr_raw"]),
                "dr_signal_before": float(mucke_res["dr_before"]["dr_signal"]),
                "dr_signal_after": float(mucke_res["dr_after"]["dr_signal"]),
                "n_updates": int(mucke_res["n_updates"]),
                "n_zeroed": int(mucke_res["n_zeroed"]),
            },
        },
    }
    _write_or_merge_json(out_dir / "noisefloor_barriers.json", payload)
    return payload


def run_barriers_suite(out_dir: Path, seed: int, quick: bool) -> dict[str, Any]:
    """Regenerate exact N = 13 carry-bit barrier and Metropolis spectral-gap suite (Sec. IV.B)."""
    t0 = time.perf_counter()
    n13_prof = compute_n13_carry_barrier_profile(s_idx=1, start_node=4133)

    n_inst = 2 if quick else 10
    m_small = 7 if quick else 10
    b_small = 5 if quick else 7
    ind_f_rows: list[dict[str, Any]] = []
    for idx in range(n_inst):
        bqp = generate_compact_budget_bqp(
            M=m_small, B=b_small, w_max=2, density=0.35, f_halo=0.40, seed=seed + 500 + idx
        )
        Q_sl, c_sl, sl_info = build_budget_slack_qubo(bqp, safety=1.05)
        n_tot = int(sl_info["n_total"])
        w_vec = bqp.constraints[0].coeffs
        n_bits = int(sl_info["n_slack"])
        bw = np.array(
            [1 << r for r in range(n_bits - 1)] + [b_small - ((1 << (n_bits - 1)) - 1)],
            dtype=np.int64,
        )

        ind_s, idx_s, X_s = build_hypercube_graph(n_tot)
        E_s = eval_qubo_states(Q_sl, c_sl, X_s)
        feas_s = ((X_s[:, :m_small] @ w_vec) <= b_small) & (
            ((X_s[:, :m_small] @ w_vec) + (X_s[:, m_small:] @ bw)) == b_small
        )
        e_star = float(np.min(E_s[feas_s]))
        e_std = max(1e-6, float(np.std(E_s[feas_s])))
        opt_s = feas_s & (E_s <= e_star + 1e-10)
        spec_sl = analyze_landscape_spectrum(
            E_s, ind_s, idx_s, feas_s, opt_s, beta_obj=2.0 / e_std, e_obj_std=e_std
        )

        ind_pf, idx_pf, X_pf = build_feasible_flip_swap_graph(bqp)
        E_pf = eval_qubo_states(bqp.Q_min_ut, -bqp.const_offset, X_pf)
        feas_pf = np.ones(len(E_pf), dtype=bool)
        opt_pf = E_pf <= e_star + 1e-10
        spec_pf = analyze_landscape_spectrum(
            E_pf, ind_pf, idx_pf, feas_pf, opt_pf, beta_obj=2.0 / e_std, e_obj_std=e_std
        )

        ind_f_rows.append(
            {
                "instance": int(idx),
                "M": int(m_small),
                "n_slack_total": int(n_tot),
                "slack_qubo": spec_sl,
                "penalty_free_feasible": spec_pf,
                "gap_ratio_pf_over_slack": float(
                    spec_pf["spectral_gap_metropolis"] / max(spec_sl["spectral_gap_metropolis"], 1e-15)
                ),
            }
        )

    payload = {
        "spectral_barriers": {
            "meta_barriers": {
                "seed": int(seed),
                "quick": bool(quick),
                "wall_clock_s": float(time.perf_counter() - t0),
            },
            "n13_carry_profile": n13_prof,
            "slack_budget_spectroscopy": ind_f_rows,
        }
    }
    _write_or_merge_json(out_dir / "noisefloor_barriers.json", payload)
    return payload


def run_admm_suite(out_dir: Path, seed: int, quick: bool) -> dict[str, Any]:
    """Regenerate constrained promotion equal-wall-clock tournament and 3-block locking (Sec. V.A-B)."""
    t0 = time.perf_counter()
    M_t = 16 if quick else 40
    n_inst = 2 if quick else 30
    checkpoints = (0.15,) if quick else (2.0,)

    solvers = ("admm_2block", "al_qubo", "unbal_qubo", "slack_qubo", "swap_sa", "tabu")
    records: dict[str, list[dict[str, Any]]] = {s: [] for s in solvers}
    gaps_by_solver: dict[str, list[float]] = {s: [] for s in solvers}

    for idx in range(n_inst):
        bqp = generate_retail_bqp(M=M_t, m=5, density=0.20, p_halo=0.40, seed=seed + 900 + idx)
        milp_res = solve_highs_milp(bqp, time_limit=3.0 if quick else 10.0)
        f_star = float(milp_res["profit"])
        if not milp_res["feasible"] or math.isnan(f_star):
            continue

        run_map = {
            "admm_2block": solve_admm_2block(bqp, checkpoints=checkpoints, seed=seed + idx),
            "al_qubo": solve_al_qubo(bqp, checkpoints=checkpoints, seed=seed + idx),
            "unbal_qubo": solve_unbal_qubo(bqp, checkpoints=checkpoints, seed=seed + idx),
            "slack_qubo": solve_slack_qubo(bqp, checkpoints=checkpoints, seed=seed + idx),
            "swap_sa": solve_swap_sa(bqp, checkpoints=checkpoints, seed=seed + idx),
            "tabu": solve_tabu(bqp, checkpoints=checkpoints, seed=seed + idx),
        }
        for s_name, out_s in run_map.items():
            snap = out_s["final"]
            feas = bool(snap["feasible"])
            prof = float(snap["profit"]) if (feas and snap["profit"] is not None) else float("nan")
            rel_gap = (
                max(0.0, f_star - prof) / max(abs(f_star), 1e-12)
                if feas
                else 1.0
            )
            pen100_gap = 100.0 * rel_gap
            rec = {
                "instance": int(idx),
                "feasible": feas,
                "profit": prof if feas else None,
                "opt_profit": f_star,
                "rel_gap": float(rel_gap),
                "pen100_gap_pct": float(pen100_gap),
                "dr_raw": float(snap["dr_raw"]),
                "dr_signal": float(snap["dr_signal"]),
                "obj_erasure_frac": float(snap["obj_erasure_frac"]),
                "n_edges": int(snap["n_edges"]),
                "n_slack": int(snap["n_slack"]),
            }
            records[s_name].append(rec)
            gaps_by_solver[s_name].append(float(pen100_gap))

    if not records["admm_2block"]:
        raise RuntimeError("No feasible MILP reference instances evaluated in ADMM tournament.")
    summary = {s: summarize_tournament_records(records[s]) for s in solvers}
    wilcox = wilcoxon_holm_family(
        {
            f"admm_2block_vs_{other}": (gaps_by_solver[other], gaps_by_solver["admm_2block"])
            for other in ("al_qubo", "unbal_qubo", "slack_qubo")
        }
    )

    bqp_lock = generate_retail_bqp(M=10, m=5, density=0.25, p_halo=0.40, seed=seed)
    x_infeas = np.ones(10, dtype=np.int64)
    probe = verify_admm_3block_self_locking(bqp_lock, x_infeas, rho=10.0, eta=1.0)
    lock_check = verify_admm_3block_self_locking(
        bqp_lock, x_infeas, rho=1.25 * float(probe["rho_lock_threshold"]), eta=1.0
    )

    payload = {
        "meta": {
            "description": "Sparse two-block ADMM tournament and 3-block self-locking audit (Sec. V.A-B).",
            "seed": int(seed),
            "quick": bool(quick),
            "wall_clock_s": float(time.perf_counter() - t0),
        },
        "tournament": {
            "M": int(M_t),
            "m": 5,
            "n_instances": int(len(records["admm_2block"])),
            "budget_s": float(checkpoints[-1]),
            "summary": summary,
            "wilcoxon_holm": wilcox,
        },
        "admm_3block_self_locking": lock_check,
    }
    _write_or_merge_json(out_dir / "admm_embedding.json", payload)
    return payload


def run_embedding_suite(out_dir: Path, seed: int, quick: bool) -> dict[str, Any]:
    """Regenerate Pegasus minor-embedding comparison and chain-break decoder sweep (Sec. V.C)."""
    t0 = time.perf_counter()
    M_pair = 14 if quick else 24
    tries = 2 if quick else 10
    pair_res = compute_pegasus_topology_pair(
        M=M_pair, m=5, density=0.12, embed_seed=seed, tries=tries
    )

    # Chain-break decoder sweep (majority vote vs energy-minimization) on embedded sparse ADMM graph.
    bqp = generate_retail_bqp(M=10 if quick else 16, m=5, density=0.20, p_halo=0.40, seed=seed + 77)
    opt_res = solve_highs_milp(bqp, time_limit=3.0)
    opt_profit = float(opt_res["profit"])
    h_admm, J_admm, _ = build_admm_2block_ising(bqp)
    h_al, J_al, _ = build_al_qubo_ising(bqp, seed=seed)
    _, target_edges, target_edge_set = load_annealer_topology("P16")
    emb_admm = find_minor_embedding(
        J_admm, bqp.M, target_edges, seed=seed, timeout_s=5.0 if quick else 15.0, tries=1
    )
    emb_al = find_minor_embedding(
        J_al, bqp.M, target_edges, seed=seed, timeout_s=5.0 if quick else 15.0, tries=1
    )

    def eval_bin(x: np.ndarray) -> tuple[bool, float]:
        feas = bqp.is_feasible(x)
        return feas, bqp.eval_profit(x) if feas else float("nan")

    sweep_admm = simulate_chain_break_sweep(
        h_admm,
        J_admm,
        emb_admm,
        target_edge_set,
        eval_bin,
        opt_profit=opt_profit,
        alphas=(0.5, 1.0, 2.0) if quick else (0.5, 0.75, 1.0, 1.5, 2.0),
        n_seeds=2 if quick else 10,
        num_reads=8 if quick else 32,
        num_sweeps=80 if quick else 350,
        base_seed=seed + 18500,
    )

    payload = {
        "embedding_meta": {
            "seed": int(seed),
            "quick": bool(quick),
            "wall_clock_s": float(time.perf_counter() - t0),
        },
        "pegasus_topology_pair": {
            k: v for k, v in pair_res.items() if k != "graph"
        },
        "chain_break_decoder_sweep": {
            "M": int(bqp.M),
            "admm_phys_qubits": int(sum(len(ch) for ch in emb_admm.values())),
            "al_phys_qubits": int(sum(len(ch) for ch in emb_al.values())),
            "admm_max_chain": int(max((len(ch) for ch in emb_admm.values()), default=0)),
            "al_max_chain": int(max((len(ch) for ch in emb_al.values()), default=0)),
            "sweep_admm": sweep_admm,
        },
    }
    _write_or_merge_json(out_dir / "admm_embedding.json", payload)
    return payload


def run_qaoa_suite(out_dir: Path, seed: int, quick: bool) -> dict[str, Any]:
    """Regenerate DW-XY invariance, Heavy-Hex routing/ZNE, and fractional-LP QAOA suite (Sec. VI)."""
    t0 = time.perf_counter()
    sub_inv = verify_dw_xy_subspace_restriction(K=4)
    leak_res = verify_dw_xy_leakage(M=3, K=4)
    dla_res = verify_single_sku_dla(K=4)

    # Unconstrained Potts M = 3, K = 4 benchmark + Heavy-Hex routing, readout noise, and 1x/3x ZNE.
    inst = generate_potts_pricing_instance(M=3, K=4, density=1.0, halo_frac=0.75, seed=seed + 301)
    enc_2s = encode_two_spin_binary(inst)
    enc_dw = encode_domain_wall_no_penalty(inst)
    enc_oh = encode_one_hot_uncentered_no_penalty(inst)
    lp = extract_lp_marginals(inst)

    # Exact optimum over K^M = 64 assignments.
    best_profit = -1e18
    for k0 in range(4):
        for k1 in range(4):
            for k2 in range(4):
                best_profit = max(best_profit, inst.evaluate_profit([k0, k1, k2]))

    p_depth = 1 if quick else 2
    n_restarts = 2 if quick else 6
    maxiter = 40 if quick else 160
    n_traj = 16 if quick else 120

    methods_cfg = [
        ("2-spin-X", enc_2s, None),
        ("2-spin-WS-LP", enc_2s, lp["c_star"]),
        ("DW-XY", enc_dw, None),
    ]
    if not quick:
        methods_cfg.append(("Simplotope-XY", enc_oh, None))

    qaoa_methods: dict[str, Any] = {}
    for m_idx, (m_name, enc, warm_c) in enumerate(methods_cfg):
        lookup = precompute_retail_lookup(enc, inst, opt_profit=best_profit)
        opt_out = optimize_qaoa_method(
            m_name,
            enc,
            inst,
            opt_profit=best_profit,
            p=p_depth,
            n_restarts=n_restarts,
            seed=seed + 100 * m_idx,
            warm_c_star=warm_c,
            lookup=lookup,
            maxiter_per_p=maxiter,
        )
        grad_out = compute_gradient_variance(
            m_name,
            enc,
            inst,
            opt_profit=best_profit,
            p=p_depth,
            n_samples=8 if quick else 64,
            seed=seed + 200 * m_idx,
            warm_c_star=warm_c,
            lookup=lookup,
        )
        extra = {"thetas": warmstart_thetas(warm_c, eps=0.25)} if warm_c is not None else {}
        e_scale = float(opt_out["e_scale"])
        params = np.asarray(opt_out["params"], dtype=np.float64)

        noisy_ideal_conn = evaluate_noisy_gate_level(
            m_name,
            enc,
            inst,
            opt_profit=best_profit,
            p=p_depth,
            params=params,
            e_scale=e_scale,
            extra=extra,
            p_2q=0.003,
            n_traj=n_traj,
            seed=seed + 300 * m_idx,
            lookup=lookup,
        )

        psi_ref = run_gate_level_trajectory(
            m_name, enc, p=p_depth, params=params, e_scale=e_scale, extra=extra, p_2q=0.0
        )
        qc = build_qiskit_circuit(m_name, enc, p=p_depth, params=params, e_scale=e_scale, extra=extra)
        comp_1x = compile_circuit_for_topology(qc, topology="ibm_heavy_hex", seed_transpiler=seed)
        comp_3x = fold_compiled_circuit_3x(comp_1x)
        eq_1x = verify_routed_equivalence(comp_1x, np.abs(psi_ref) ** 2)
        eq_3x = verify_routed_equivalence(comp_3x, np.abs(psi_ref) ** 2)

        ro_1x = evaluate_compiled_with_readout(
            comp_1x, lookup, best_profit, p_2q=0.003, p_ro_list=(0.0, 0.015), n_traj=n_traj, seed=seed + 400 * m_idx
        )
        ro_3x = evaluate_compiled_with_readout(
            comp_3x, lookup, best_profit, p_2q=0.003, p_ro_list=(0.0, 0.015), n_traj=n_traj, seed=seed + 500 * m_idx
        )
        ideal_ar = float(opt_out["metrics_noiseless"]["uncond_AR"])
        zne_p0 = compute_richardson_zne(
            ro_1x["by_pro"]["ro_0.0000"],
            ro_3x["by_pro"]["ro_0.0000"],
            ideal_ar=ideal_ar,
        )

        qaoa_methods[m_name] = {
            "ideal_uncond_AR": ideal_ar,
            "ideal_P_feas": float(opt_out["metrics_noiseless"]["P_feas"]),
            "var_grad_Pi_mean": float(grad_out["var_grad_Pi_mean"]),
            "all_to_all_p003_uncond_AR": float(noisy_ideal_conn["uncond_AR"]),
            "heavy_hex_cx_1x": int(comp_1x.cx_count),
            "heavy_hex_depth_2q_1x": int(comp_1x.depth_2q),
            "heavy_hex_cx_3x": int(comp_3x.cx_count),
            "equiv_err_1x": float(eq_1x["max_prob_err"]),
            "equiv_err_3x": float(eq_3x["max_prob_err"]),
            "hh_p003_pro0_uncond_AR": float(ro_1x["by_pro"]["ro_0.0000"]["uncond_AR"]),
            "hh_p003_pro015_uncond_AR": float(ro_1x["by_pro"]["ro_0.0150"]["uncond_AR"]),
            "zne_ar": float(zne_p0["zne_ar"]),
        }

    # Strictly fractional-LP constrained benchmark (Sec. VI.C, Fig. 9).
    cinst = generate_fractional_lp_instance(idx=0, halo_frac=0.75, seed=seed + 700, M=3, K=4)
    clp = solve_constrained_lp(cinst)
    cexact = solve_constrained_exact(cinst)
    cenc = encode_constrained_unbalanced(cinst)
    c_opt_ws = optimize_constrained_qaoa(
        "2-spin-WS-LP",
        cenc,
        cinst,
        cexact,
        p=1 if quick else 2,
        n_restarts=2 if quick else 5,
        seed=seed + 701,
        warm_c_star=clp["c_star"],
    )
    c_opt_dc = optimize_constrained_qaoa(
        "2-spin-DC-1q",
        cenc,
        cinst,
        cexact,
        p=1 if quick else 2,
        n_restarts=2 if quick else 5,
        seed=seed + 702,
    )
    round_dists = classical_lp_rounding_distributions(cinst, clp)
    feas_t = np.asarray(cexact["feas_mask_tiers"], dtype=bool)
    prof_t = np.asarray(cexact["profits_all"], dtype=np.float64)
    opt_p = float(cexact["opt_profit"])
    min_p = float(cexact["min_feas_profit"])
    span_p = max(opt_p - min_p, 1e-12)
    norm_obs_t = np.where(feas_t, (prof_t - min_p) / span_p, 0.0)
    opt_mask_t = feas_t & (prof_t >= opt_p - 1e-6)
    classical_round = {
        r_name: exact_finite_shot_metrics(
            p_dist, feas_t, norm_obs_t, opt_mask_t, shot_budgets=(64, 256)
        )
        for r_name, p_dist in round_dists.items()
    }

    payload = {
        "meta": {
            "description": "DW-XY invariance, Heavy-Hex routing/ZNE, and fractional-LP QAOA benchmarks (Sec. VI).",
            "seed": int(seed),
            "quick": bool(quick),
            "wall_clock_s": float(time.perf_counter() - t0),
        },
        "dw_xy_subspace_restriction": sub_inv,
        "dw_xy_subspace_invariance": leak_res,
        "single_sku_dla_k4": dla_res,
        "heavy_hex_m3_benchmark": qaoa_methods,
        "fractional_lp_m3_benchmark": {
            "lp_mean_frac_bits": float(clp["mean_frac_bits"]),
            "lp_is_integral_bits": bool(clp["is_integral_bits"]),
            "opt_profit": opt_p,
            "ws_lp_metrics": c_opt_ws["metrics"],
            "dc_1q_metrics": c_opt_dc["metrics"],
            "classical_lp_rounding": classical_round,
        },
    }
    _write_or_merge_json(out_dir / "qaoa_heavyhex.json", payload)
    return payload


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Regenerate numerical benchmark suites in data/runs/ using qprice_compile."
    )
    parser.add_argument(
        "--suite",
        choices=("encodings", "noisefloor", "barriers", "admm", "embedding", "qaoa", "all"),
        default="all",
        help="Benchmark suite to execute.",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=REPO_ROOT / "data" / "runs",
        help="Output directory for generated JSON artifacts.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Base integer RNG seed.",
    )
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Run reduced-size end-to-end verification across the selected suite(s).",
    )
    args = parser.parse_args(argv)

    out_dir = args.out_dir if args.out_dir.is_absolute() else (Path.cwd() / args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Pin the shared HiGHS scheduler to a single thread for deterministic timing (Sec. V.B).
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Unrecognized options detected.*threads")
        optimize.linprog(
            c=np.array([1.0], dtype=np.float64),
            bounds=[(0.0, 1.0)],
            method="highs",
            options={"threads": 1},
        )

    suites = (
        ("encodings", "noisefloor", "barriers", "admm", "embedding", "qaoa")
        if args.suite == "all"
        else (args.suite,)
    )
    runners = {
        "encodings": run_encodings_suite,
        "noisefloor": run_noisefloor_suite,
        "barriers": run_barriers_suite,
        "admm": run_admm_suite,
        "embedding": run_embedding_suite,
        "qaoa": run_qaoa_suite,
    }

    t_total = time.perf_counter()
    for name in suites:
        t_s = time.perf_counter()
        runners[name](out_dir=out_dir, seed=args.seed, quick=args.quick)
        print(f"[suite={name}] completed in {time.perf_counter() - t_s:.2f} s -> {out_dir}")
    print(f"[all done] total wall-clock: {time.perf_counter() - t_total:.2f} s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
