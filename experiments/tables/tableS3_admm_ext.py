"""Table S3: Extended two-block ADMM, noiseless control, single-shot chain-break
decoding, and multilevel Dominick's M = 15 embedding benchmarks on Pegasus P_16
and Zephyr Z_15 (Supplemental Material Sec. S4, Table S3).

Usage:
    python -I experiments/tables/tableS3_admm_ext.py [--latex]
"""
from __future__ import annotations

import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from experiments.tables.common import (
    fmt_dr_sig,
    fmt_fixed,
    fmt_int,
    fmt_p,
    fmt_pct,
    fmt_pm,
    load_run_json,
    parse_latex_flag,
    print_aligned_table,
)


def _math(text: str, latex: bool) -> str:
    return f"${text}$" if latex else text


def _tour_row(label: str, rec: dict, ph_str: str, is_cpu: bool, latex: bool) -> list[str]:
    fo = rec["feas_only_pct"]
    p1 = rec["pen100_pct"]
    dr_str = "---" if is_cpu else fmt_dr_sig(rec["dr_signal"]["mean"], latex=latex)
    return [
        label,
        fmt_int(rec["n_edges"]["mean"]),
        dr_str,
        fmt_pct(rec["feas_rate"], digits=1, latex=latex),
        fmt_pm(fo["mean"], fo["std"], digits=2, latex=latex),
        fmt_pm(p1["mean"], p1["std"], digits=2, latex=latex),
        _math(f"{p1['median']:.2f}", latex),
        _math(f"{p1['min']:.2f}", latex),
        ph_str,
    ]


def main() -> None:
    latex = parse_latex_flag()
    data = load_run_json("admm_embedding.json")

    t5 = data["tournament_5s_n60"]
    m5 = t5["methods"]
    wh5 = t5["wilcoxon_holm_pen100"]
    panel_a_rows = [
        _tour_row("Two-block ADMM (Ref.)", m5["admm_2block"], "Ref.", False, latex),
        _tour_row("AL-QUBO (dense clique)", m5["al_qubo"], fmt_p(wh5["admm_vs_al"]["p_holm"], latex=latex), False, latex),
        _tour_row("Unbal-QUBO", m5["unbal_qubo"], fmt_p(wh5["admm_vs_unbal"]["p_holm"], latex=latex), False, latex),
        _tour_row("Slack-QUBO", m5["slack_qubo"], fmt_p(wh5["admm_vs_slack"]["p_holm"], latex=latex), False, latex),
        _tour_row("Swap-SA (CPU $C_p=0$)" if latex else "Swap-SA (CPU C_p=0)", m5["swap_sa"], fmt_p(wh5["swap_sa_vs_admm"]["p_holm"], latex=latex), True, latex),
        _tour_row("Tabu (CPU $C_p=0$)" if latex else "Tabu (CPU C_p=0)", m5["tabu"], fmt_p(wh5["tabu_vs_admm"]["p_holm"], latex=latex), True, latex),
    ]

    ctrl = data["noiseless_control_2s_n30"]
    mc = ctrl["methods"]
    whc = ctrl["wilcoxon_holm_pen100"]
    p_ns = f"{fmt_p(whc['admm_noisy20_vs_noiseless']['p_holm'], latex=latex)} (n.s.)"
    p_cl = f"{fmt_p(whc['admm_noiseless_vs_al_noiseless']['p_holm'], latex=latex)}" + ("$^a$" if latex else "^a")
    p_ny = fmt_p(whc["admm_noisy20_vs_al_noisy20"]["p_holm"], latex=latex)
    panel_b_rows = [
        _tour_row("Two-block ADMM (noisy $L=20$, Ref.)" if latex else "Two-block ADMM (noisy L=20, Ref.)", mc["admm_2block_noisy20"], "Ref.", False, latex),
        _tour_row("Two-block ADMM (noiseless)", mc["admm_2block_noiseless"], p_ns, False, latex),
        _tour_row("AL-QUBO (noiseless)", mc["al_qubo_noiseless"], p_cl, False, latex),
        _tour_row("AL-QUBO (noisy $L=20$)" if latex else "AL-QUBO (noisy L=20)", mc["al_qubo_noisy20"], p_ny, False, latex),
    ]

    cb = data["chain_break_decoder_sweep"]
    ratio_p16 = cb["al_energy_decode_degradation_ratio"]["P16"]
    ratio_z15 = cb["al_energy_decode_degradation_ratio"]["Z15"]
    cb_spec = (
        ("P_16: Sparse ADMM", "$P_{16}$: Sparse ADMM", "P16", "admm_2block", "a0.50", "Intact sparse chains", "Intact sparse chains"),
        ("P_16: Sparse ADMM", "$P_{16}$: Sparse ADMM", "P16", "admm_2block", "a2.00", "50% feas., intact chains", "50\\% feas., intact chains"),
        ("P_16: AL-QUBO (clique)", "$P_{16}$: AL-QUBO (clique)", "P16", "al_qubo", "a0.50", "CPU decoder illusion", "CPU decoder illusion"),
        ("P_16: AL-QUBO (clique)", "$P_{16}$: AL-QUBO (clique)", "P16", "al_qubo", "a2.00", f"{ratio_p16:.2f}x ME collapse", f"${ratio_p16:.2f}\\times$ ME collapse"),
        ("Z_15: Sparse ADMM", "$Z_{15}$: Sparse ADMM", "Z15", "admm_2block", "a0.50", "Intact sparse chains", "Intact sparse chains"),
        ("Z_15: Sparse ADMM", "$Z_{15}$: Sparse ADMM", "Z15", "admm_2block", "a2.00", "50% feas., intact chains", "50\\% feas., intact chains"),
        ("Z_15: AL-QUBO (clique)", "$Z_{15}$: AL-QUBO (clique)", "Z15", "al_qubo", "a0.50", "CPU decoder illusion", "CPU decoder illusion"),
        ("Z_15: AL-QUBO (clique)", "$Z_{15}$: AL-QUBO (clique)", "Z15", "al_qubo", "a2.00", f"{ratio_z15:.2f}x ME collapse", f"${ratio_z15:.2f}\\times$ ME collapse"),
    )
    panel_c_rows: list[list[str]] = []
    for lbl_p, lbl_t, topo, meth, ak, note_p, note_t in cb_spec:
        r = cb[topo][meth]["by_alpha"][ak]
        cbf = float(r["cbf_pct"])
        if 0.0 < cbf < 0.1:
            cbf_s = fmt_fixed(cbf, 3)
        elif cbf >= 10.0:
            cbf_s = fmt_fixed(cbf, 1)
        else:
            cbf_s = fmt_fixed(cbf, 2)
        mv = r["majority_vote"]
        me = r["energy_decode"]
        mv_col = fmt_pm(mv["pen100_pct_mean"], mv["pen100_pct_std"], digits=2, latex=latex)
        me_col = fmt_pm(me["pen100_pct_mean"], me["pen100_pct_std"], digits=2, latex=latex)
        if latex:
            panel_c_rows.append([
                lbl_t,
                f"${r['alpha_F']:.2f}$",
                f"${cbf_s}$",
                f"\\multicolumn{{2}}{{c}}{{{mv_col}}}",
                f"\\multicolumn{{2}}{{c}}{{{me_col}}}",
                f"${me['pen100_pct_best']:.2f}$",
                note_t,
            ])
        else:
            panel_c_rows.append([
                lbl_p,
                f"{r['alpha_F']:.2f}",
                cbf_s,
                mv_col,
                me_col,
                f"{me['pen100_pct_best']:.2f}",
                note_p,
            ])

    m15 = data["dominicks_m15_embedding"]
    m15_spec = (
        ("Beer K=4 (P_16)", "Beer $K=4$ ($P_{16}$)", "dominicks_beer", "M15_K4", "P16", "two_spin"),
        ("Beer K=4 (Z_15)", "Beer $K=4$ ($Z_{15}$)", "dominicks_beer", "M15_K4", "Z15", "two_spin"),
        ("Beer K=7 (P_16)", "Beer $K=7$ ($P_{16}$)", "dominicks_beer", "M15_K7", "P16", "surj_lin"),
        ("Beer K=7 (Z_15)", "Beer $K=7$ ($Z_{15}$)", "dominicks_beer", "M15_K7", "Z15", "surj_lin"),
        ("Soup K=4 (P_16)", "Soup $K=4$ ($P_{16}$)", "dominicks_canned_soup", "M15_K4", "P16", "two_spin"),
        ("Soup K=4 (Z_15)", "Soup $K=4$ ($Z_{15}$)", "dominicks_canned_soup", "M15_K4", "Z15", "two_spin"),
        ("Soup K=7 (P_16)", "Soup $K=7$ ($P_{16}$)", "dominicks_canned_soup", "M15_K7", "P16", "surj_lin"),
        ("Soup K=7 (Z_15)", "Soup $K=7$ ($Z_{15}$)", "dominicks_canned_soup", "M15_K7", "Z15", "surj_lin"),
    )
    panel_d_rows: list[list[str]] = []
    for lbl_p, lbl_t, cat, cfg, topo, k_surj in m15_spec:
        vs = m15[cat][cfg][topo][k_surj]
        vd = m15[cat][cfg][topo]["dw_nf"]
        vo = m15[cat][cfg][topo]["oh_nf"]
        oh_arrow = (
            f"${vo['majority_vote']['best_score_mean']:.3f} \\to {vo['energy_decode']['best_score_mean']:.3f}$"
            if latex
            else f"{vo['majority_vote']['best_score_mean']:.3f} -> {vo['energy_decode']['best_score_mean']:.3f}"
        )
        panel_d_rows.append([
            lbl_t if latex else lbl_p,
            fmt_int(vs["phys_qubits"], latex_math=latex),
            _math(f"{vs['majority_vote']['best_score_mean']:.3f}", latex),
            _math(f"{vs['energy_decode']['best_score_mean']:.3f}", latex),
            fmt_int(vd["phys_qubits"], latex_math=latex),
            _math(f"{vd['majority_vote']['best_score_mean']:.3f}", latex),
            fmt_int(vo["phys_qubits"], latex_math=latex),
            oh_arrow,
            fmt_pct(vo["energy_decode"]["best_cbf_mean"], digits=1, latex=latex),
        ])

    panels = (
        (
            "Panel A: L=20 noisy tournament at t=5.0 s (n=60 instances, M in {80,100,120}, m in {5,8})",
            ["Method / Regime", "Edges", "DR_sig", "Feas.", "gap_feas (%)", "gap_pen100 (%)", "Med.", "Best", "p_H"],
            panel_a_rows,
            ["<"] + [">"] * 8,
        ),
        (
            "Panel B: Noiseless vs. L=20 control at t=2.0 s (n=30 instances, m=5; Holm family m_fam=4)",
            ["Method / Regime", "Edges", "DR_sig", "Feas.", "gap_feas (%)", "gap_pen100 (%)", "Med.", "Best", "p_H"],
            panel_b_rows,
            ["<"] + [">"] * 8,
        ),
        (
            "Panel C: Single-shot P_16/Z_15 chain-break decoding stress (M=60, m=5, n=10; MV vs. ME)",
            ["Topology / Formulation", "alpha_F", "f_cb (%)", "MV gap_pen100 (%)", "ME gap_pen100 (%)", "Best ME", "Regime note"],
            panel_c_rows,
            ["<", ">", ">", ">", ">", ">", "<"],
        ),
        (
            "Panel D: Multilevel Dominick's M=15 (Beer and Canned Soup, K in {4,7}, L=20): MV vs. ME",
            ["Category / Tier (Chip)", "N_p^surj", "Surj MV", "Surj ME", "N_p^DW", "DW MV", "N_p^OH", "OH MV -> ME", "OH f_cb"],
            panel_d_rows,
            ["<"] + [">"] * 8,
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
