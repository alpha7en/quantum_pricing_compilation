"""Table S2: Extended encoding and analog noise-floor ablations:
  Panel A: Dominick's K = 8, L = 20 codebook permutation benchmark (n = 180, 6 cells).
  Panel B: Monotone permutation search over S_8/B_3 and S_16/B_4 (L_1 degree >= 3 mass).
  Panel C: Embedded Adaptive Mixed scaling across M in {32, 48, 64} on P_16/Z_15.
  Panel D: Post-hoc Mucke DR shrinkage (0.50 vs. 0.95), loose-budget B = 11 control,
           and discrete L = 10 one-hot quantization-resonance drops.
(Supplemental Material Sec. S3, Table S2).

Usage:
    python -I experiments/tables/tableS2_encodings.py [--latex]
"""
from __future__ import annotations

import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from experiments.tables.common import (
    fmt_int,
    fmt_pct,
    fmt_pm,
    load_run_json,
    parse_latex_flag,
    print_aligned_table,
)


def _math(text: str, latex: bool) -> str:
    return f"${text}$" if latex else text


def main() -> None:
    latex = parse_latex_flag()
    dom = load_run_json("dominicks_l20_cells.json")
    walsh = load_run_json("walsh_encodings.json")
    nf = load_run_json("noisefloor_barriers.json")

    k8 = dom["k8_pooled_n180"]
    soup_k8 = dom["canned_soup_m20_k8_l20"]

    panel_a_spec = (
        ("Perm-Bin ($S_8$ Cone-2)" if latex else "Perm-Bin (S_8 Cone-2)", "perm_bin_s8", "3"),
        ("Surj-Lin ($C_p=0$)" if latex else "Surj-Lin (C_p=0)", "surj_lin", "3"),
        ("DW (glob.)", "dw_global", "7"),
        ("DW-NF (heuristic)", "dw_nf", "7"),
        ("OH (raw)", "oh_raw", "8"),
    )
    panel_a_rows: list[list[str]] = []
    for label, key, nq in panel_a_spec:
        r = k8[key]
        s = soup_k8[key]
        soup_col = (
            f"${s['mean']:.3f}$ (${s['feas_rate'] * 100.0:.1f}\\%$)"
            if latex
            else f"{s['mean']:.3f} ({s['feas_rate'] * 100.0:.1f}%)"
        )
        panel_a_rows.append([
            label,
            _math(nq, latex),
            fmt_int(r["dr_signal_mean"]),
            fmt_pct(r["obj_erasure_frac_mean"], digits=1, latex=latex),
            fmt_pm(r["mean"], r["std_pooled"], digits=3, latex=latex),
            fmt_pct(r["feas_rate"], digits=1, latex=latex),
            soup_col,
        ])

    s8 = walsh["permutation_cones"]["k8_s8_exhaustive"]
    s16 = walsh["permutation_cones"]["k16_s16_search"]
    panel_b_spec = (
        ("Synthetic Cone-2 ($K=8$)" if latex else "Synthetic Cone-2 (K=8)", "$S_8/B_3$" if latex else "S_8/B_3", s8["k8_cone2_exact"]),
        ("Dominick's clustered ($K=8$)" if latex else "Dominick's clustered (K=8)", "$S_8/B_3$" if latex else "S_8/B_3", s8["dominicks_k8_clustered"]),
        ("Convex ladder ($K=8$)" if latex else "Convex ladder (K=8)", "$S_8/B_3$" if latex else "S_8/B_3", s8["k8_convex"]),
        ("Synthetic balanced ($K=16$)" if latex else "Synthetic balanced (K=16)", "$S_{16}/B_4$" if latex else "S_16/B_4", s16["k16_cone_balanced"]),
        ("Nonuniform retail ($K=16$)" if latex else "Nonuniform retail (K=16)", "$S_{16}/B_4$" if latex else "S_16/B_4", s16["k16_nonunif_retail"]),
    )
    panel_b_rows: list[list[str]] = []
    for label, grp, rec in panel_b_spec:
        b_val = float(rec["binary"]["total_ge3_l1"])
        g_val = float(rec["gray"]["total_ge3_l1"])
        o_val = float(rec["opt"]["total_ge3_l1"])
        red = b_val / o_val
        red_str = f"${red:.2f}\\times$" if latex else f"{red:.2f}x"
        panel_b_rows.append([
            label,
            grp,
            _math(f"{b_val:.3f}", latex),
            _math(f"{g_val:.3f}", latex),
            _math(f"{o_val:.3f}", latex),
            red_str,
            "---",
        ])

    am_by_m = walsh["adaptive_mixed_archive"]["by_M"]
    panel_c_rows: list[list[str]] = []
    for m_val in (32, 48, 64):
        mm = am_by_m[f"M{m_val}"]
        for label_plain, label_tex, key in (
            (f"M={m_val}: Two-spin (C_p=0)", f"$M={m_val}$: Two-spin ($C_p=0$)", "two_spin"),
            (f"M={m_val}: Adaptive Mixed", f"$M={m_val}$: Adaptive Mixed", "adaptive_mixed"),
            (f"M={m_val}: Full DW", f"$M={m_val}$: Full DW", "full_dw"),
        ):
            v = mm[key]
            np_str = fmt_int(v["phys_qubits_mean"], latex_math=latex, half_up=True) if v["phys_qubits_mean"] is not None else "---"
            cbf_str = fmt_pct(v["cbf_mean"], digits=2, latex=latex) if v["cbf_mean"] is not None else "---"
            un_str = _math(f"{v['uncond_mean']:.3f}", latex) if v["uncond_mean"] is not None else "---"
            fe_str = fmt_pct(v["feas_mean"], digits=1, latex=latex) if v["feas_mean"] is not None else fmt_pct(0.0, digits=1, latex=latex)
            be_str = _math(f"{v['best_mean']:.3f}", latex) if v["best_mean"] is not None else "---"
            panel_c_rows.append([
                label_tex if latex else label_plain,
                _math(f"{v['logical_qubits_mean']:.0f}", latex),
                np_str,
                cbf_str,
                un_str,
                fe_str,
                be_str,
            ])

    mucke = nf["secondary_controls"]["mucke_shrinkage_control"]
    loose = nf["spectral_barriers"]["loose_budget_b11_control"]["methods"]
    res_l10 = nf["noisefloor_36_regimes"]["l10_resonance_rows"]

    panel_d_rows: list[list[str]] = []
    for sh_label, gap_key, pr_key in (
        ("0.50, gap-guarded, n=20", "shrink_050_norm_gap", "shrink_050_l20_profit_ratio"),
        ("0.95, aggressive, n=20", "shrink_095_norm_gap", "shrink_095_l20_profit_ratio"),
    ):
        g_mean = mucke[gap_key]["mean"]
        pr = mucke[pr_key]
        if latex:
            sh_tex = sh_label.replace("0.50", "$0.50$").replace("0.95", "$0.95$").replace("n=20", "$n=20$")
            panel_d_rows.append([
                f"M\\\"ucke DR-Shrink ({sh_tex})",
                "$L=20$",
                f"Gap ${g_mean:.3f}$",
                "---",
                fmt_pm(pr["mean"], pr["std"], digits=3, latex=True),
                "---",
                f"Med.\\ ${pr['median']:.3f}$",
            ])
        else:
            panel_d_rows.append([
                f"Mucke DR-Shrink ({sh_label})",
                "L=20",
                f"Gap {g_mean:.3f}",
                "---",
                fmt_pm(pr["mean"], pr["std"], digits=3, latex=False),
                "---",
                f"Med. {pr['median']:.3f}",
            ])

    for name_plain, name_tex, key in (
        ("Loose-budget B=11: Unbal-QUBO (n=10)", "Loose-budget $B=11$: Unbal-QUBO ($n=10$)", "unbalanced"),
        ("Loose-budget B=11: AL-QUBO (n=10)", "Loose-budget $B=11$: AL-QUBO ($n=10$)", "al_qubo"),
    ):
        rec = loose[key]
        if latex:
            panel_d_rows.append([
                name_tex,
                "Exact",
                f"Rank ${rec['true_opt_rank']['mean']:.1f}$",
                f"Minima ${rec['n_local_minima']['mean']:.1f}$",
                f"True opt.\\ ${rec['gs_is_true_opt_rate'] * 100.0:.0f}\\%$",
                fmt_pct(rec["gs_is_feasible_rate"], digits=1, latex=True),
                f"$\\gamma_{{\\mathrm{{Metro}}}}={rec['spectral_gap_metropolis']['mean']:.3f}$",
            ])
        else:
            panel_d_rows.append([
                name_plain,
                "Exact",
                f"Rank {rec['true_opt_rank']['mean']:.1f}",
                f"Minima {rec['n_local_minima']['mean']:.1f}",
                f"True opt. {rec['gs_is_true_opt_rate'] * 100.0:.0f}%",
                fmt_pct(rec["gs_is_feasible_rate"], digits=1, latex=False),
                f"gamma_Metro={rec['spectral_gap_metropolis']['mean']:.3f}",
            ])

    l10_spec = (
        ("Beer OH (L=10, sigma_h=0.02)", "Beer OH ($L=10, \\sigma_h=0.02$)", "beer_L10_sh0.02"),
        ("Canned Soup OH (L=10, sigma_h=0.02)", "Canned Soup OH ($L=10, \\sigma_h=0.02$)", "canned_soup_L10_sh0.02"),
        ("Canned Soup OH (L=10, sigma_h=0.05)", "Canned Soup OH ($L=10, \\sigma_h=0.05$)", "canned_soup_L10_sh0.05"),
        ("Canned Soup OH (L=10, sigma_h=0.08)", "Canned Soup OH ($L=10, \\sigma_h=0.08$)", "canned_soup_L10_sh0.08"),
    )
    for name_plain, name_tex, key in l10_spec:
        c = res_l10[key]
        if latex:
            panel_d_rows.append([
                name_tex,
                f"$M={c['M']}$",
                f"$\\alpha_{{\\mathrm{{NF}}}}^*={c['pred_alpha_nf_star']:.3f}$",
                f"Emp.\\ ${c['emp_alpha_cliff90']:.3f}$",
                f"$\\Pi/\\Pi^*={c['star_ratio_mean']:.3f}$",
                fmt_pct(c["star_feas"], digits=1, latex=True),
                f"Glob.\\ ${c['global_ratio']:.3f}$",
            ])
        else:
            panel_d_rows.append([
                name_plain,
                f"M={c['M']}",
                f"alpha_NF*={c['pred_alpha_nf_star']:.3f}",
                f"Emp. {c['emp_alpha_cliff90']:.3f}",
                f"Pi/Pi*={c['star_ratio_mean']:.3f}",
                fmt_pct(c["star_feas"], digits=1, latex=False),
                f"Glob. {c['global_ratio']:.3f}",
            ])

    panels = (
        (
            "Panel A: Dominick's K=8, L=20 (n=180 across 6 cells; rightmost column: Canned Soup M=20, K=8 cell)",
            ["Encoding", "n_q", "DR_sig", "eps_erase", "Pooled Pi/Pi*", "Feas.", "Soup M=20 (Feas.)"],
            panel_a_rows,
            ["<", ">", ">", ">", ">", ">", ">"],
        ),
        (
            "Panel B: Codebook permutation search over S_8/B_3 and S_16/B_4 (degree >= 3 Walsh L_1 mass)",
            ["Ladder / Regime", "Group", "Binary L_1", "Gray L_1", "Opt. L_1", "Reduction", "Note"],
            panel_b_rows,
            ["<", "<", ">", ">", ">", ">", ">"],
        ),
        (
            "Panel C: Embedded Adaptive Mixed scaling on P_16/Z_15 (alpha_F=1.0, L=20, 25% nonadditive edges)",
            ["Size / Encoding", "N_log", "N_phys", "f_cb", "Uncond. Pi/Pi*", "Feas.", "Best Pi/Pi*"],
            panel_c_rows,
            ["<", ">", ">", ">", ">", ">", ">"],
        ),
        (
            "Panel D: Post-hoc Mucke shrinkage (0.50 vs. 0.95), loose-budget B=11 control, and L=10 OH drops",
            ["Control / Regime", "Setting", "Primary diag.", "Secondary", "Accuracy", "Feas.", "Reference"],
            panel_d_rows,
            ["<", "<", ">", ">", ">", ">", ">"],
        ),
    )

    for idx, (title, headers, rows, align) in enumerate(panels):
        if latex:
            if idx > 0:
                print(r"\midrule")
            print(f"% {title}")
            for row in rows:
                print(" & ".join(row) + r" \\")
        else:
            if idx > 0:
                print()
            print(title)
            print_aligned_table(headers, rows, align=align)


if __name__ == "__main__":
    main()
