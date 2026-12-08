"""Table S4: Extended gate-model QAOA compilation across All-to-All, 2D Grid
(6 x 6), and 57-qubit IBM Heavy-Hex topologies (M in {3, 4}, K = 4), symmetric
readout asymmetry (p_ro = 0.015), Richardson 1x/3x ZNE shot-budget sweep
(N_shots in {256, 1024, 4096}), and strictly fractional-LP (0% integral LP)
stress benchmarks (Supplemental Material Sec. S5, Table S4).

Usage:
    python -I experiments/tables/tableS4_qaoa_fraclp.py [--latex]
"""
from __future__ import annotations

import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from experiments.tables.common import (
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


def main() -> None:
    latex = parse_latex_flag()
    data = load_run_json("qaoa_heavyhex.json")

    m3 = data["heavy_hex_m3_n30"]
    c3 = m3["compilation"]
    n3 = m3["noise_ibm_heavy_hex"]
    wh3 = m3["wilcoxon_holm"]

    panel_a_spec = (
        ("Two-spin WS-LP (Ref.)", "Two-spin WS-LP (Ref.)", "2-spin-WS-LP", "Ref."),
        ("Two-spin DC-1q", "Two-spin DC-1q", "2-spin-DC-1q", "---"),
        ("Two-spin X", "Two-spin $X$", "2-spin-X", "---"),
        ("DW-XY (C_DW=0)", r"DW-$XY$ ($C_{\mathrm{DW}}=0$)", "DW-XY", fmt_p(wh3["HH_p002_uAR:WS_LP_vs_DW_XY"]["p_holm"], latex=latex)),
        ("Simpl.-XY (C_p=0)", r"Simpl.-$XY$ ($C_p=0$)", "Simplotope-XY", fmt_p(wh3["HH_p002_uAR:WS_LP_vs_Simplotope_XY"]["p_holm"], latex=latex)),
        ("OH-X (penalized)", r"OH-$X$ (penalized)", "OH-X", fmt_p(wh3["HH_p002_uAR:WS_LP_vs_OH_X"]["p_holm"], latex=latex)),
    )
    panel_a_rows: list[list[str]] = []
    for lbl_p, lbl_t, key, ph in panel_a_spec:
        cc = c3[key]
        nn = n3[key]["0.002"]
        panel_a_rows.append([
            lbl_t if latex else lbl_p,
            _math(f"{cc['n_qubits']['mean']:.0f}", latex),
            _math(f"{cc['a2a_cx']['mean']:.1f}", latex),
            _math(f"{cc['swap_cx_overhead']['mean']:.1f}", latex),
            _math(f"{cc['hh_cx']['mean']:.1f}", latex),
            _math(f"{cc['hh_depth_2q']['mean']:.1f}", latex),
            fmt_pm(nn["uncond_AR_mean"], nn["uncond_AR_std"], digits=4, latex=latex),
            _math(f"{nn['P_feas_mean']:.4f}", latex),
            ph,
        ])

    m4 = data["heavy_hex_m4_readout_zne_n12"]
    c4 = m4["m4_compilation_summary"]
    r4 = m4["m4_routed_readout_hh_p003"]
    ws_hh_cx = float(c4["2-spin-WS-LP"]["ibm_heavy_hex"]["cx_total"]["mean"])

    panel_b_spec = (
        ("Two-spin WS-LP (Ref.)", "Two-spin WS-LP (Ref.)", "2-spin-WS-LP", True),
        ("Two-spin DC-1q", "Two-spin DC-1q", "2-spin-DC-1q", True),
        ("Two-spin X", "Two-spin $X$", "2-spin-X", True),
        ("DW-XY (C_DW=0)", r"DW-$XY$ ($C_{\mathrm{DW}}=0$)", "DW-XY", True),
        ("Simpl.-XY (C_p=0)", r"Simpl.-$XY$ ($C_p=0$)", "Simplotope-XY", False),
        ("OH-X (penalized)", r"OH-$X$ (penalized)", "OH-X", False),
    )
    panel_b_rows: list[list[str]] = []
    for lbl_p, lbl_t, key, has_ro in panel_b_spec:
        ca = c4[key]["all_to_all"]
        cg = c4[key]["grid_2d"]
        ch = c4[key]["ibm_heavy_hex"]
        if has_ro:
            r0 = r4[key]["ro_0.0000"]
            r1 = r4[key]["ro_0.0150"]
            ro_col = (
                f"${r0['uncond_AR_mean']:.4f} \\to {r1['uncond_AR_mean']:.4f}$"
                if latex
                else f"{r0['uncond_AR_mean']:.4f} -> {r1['uncond_AR_mean']:.4f}"
            )
            pf_col = _math(f"{r1['P_feas_mean']:.4f}", latex)
        else:
            ro_col = "---"
            pf_col = "---"
        ratio = float(ch["cx_total"]["mean"]) / ws_hh_cx
        ratio_col = f"${ratio:.2f}\\times$" if latex else f"{ratio:.2f}x"
        panel_b_rows.append([
            lbl_t if latex else lbl_p,
            _math(f"{ch['n_logical']['mean']:.0f}", latex),
            _math(f"{ca['cx_total']['mean']:.1f}", latex),
            _math(f"{cg['cx_total']['mean']:.1f}", latex),
            _math(f"{ch['cx_total']['mean']:.1f}", latex),
            _math(f"{ch['depth_2q']['mean']:.1f}", latex),
            ro_col,
            pf_col,
            ratio_col,
        ])

    z4 = m4["m4_zne_heavy_hex_summary"]
    panel_c_spec = (
        ("Two-spin WS-LP", "Two-spin WS-LP", "2-spin-WS-LP", "p0.0010", "ro_0.0000", "1e-3", "$10^{-3}$", "0.000"),
        ("Two-spin WS-LP", "Two-spin WS-LP", "2-spin-WS-LP", "p0.0030", "ro_0.0150", "3e-3", r"$3\times 10^{-3}$", "0.015"),
        ("Two-spin WS-LP", "Two-spin WS-LP", "2-spin-WS-LP", "p0.0050", "ro_0.0150", "5e-3", r"$5\times 10^{-3}$", "0.015"),
        ("DW-XY", r"DW-$XY$", "DW-XY", "p0.0010", "ro_0.0000", "1e-3", "$10^{-3}$", "0.000"),
        ("DW-XY", r"DW-$XY$", "DW-XY", "p0.0030", "ro_0.0150", "3e-3", r"$3\times 10^{-3}$", "0.015"),
        ("DW-XY", r"DW-$XY$", "DW-XY", "p0.0050", "ro_0.0150", "5e-3", r"$5\times 10^{-3}$", "0.015"),
    )
    panel_c_rows: list[list[str]] = []
    for lbl_p, lbl_t, meth, pk, rk, p_plain, p_tex, ro_str in panel_c_spec:
        v = z4[meth][pk][rk]
        raw_ar = float(v["raw_1x_ar"]["mean"])
        zne_ar = float(v["zne_ar"]["mean"])
        s256 = v["rmse_by_S"]["S256"]
        s1024 = v["rmse_by_S"]["S1024"]
        s4096 = v["rmse_by_S"]["S4096"]
        arrow = " \\to " if latex else " -> "

        def _rmse(entry: dict) -> str:
            txt = f"{entry['rmse_raw']['mean']:.4f}{arrow}{entry['rmse_zne']['mean']:.4f}"
            return f"${txt}$" if latex else txt

        panel_c_rows.append([
            lbl_t if latex else lbl_p,
            p_tex if latex else p_plain,
            _math(ro_str, latex),
            _math(f"{raw_ar:.4f}", latex),
            _math(f"{zne_ar:.4f}", latex),
            _rmse(s256),
            _rmse(s1024),
            _rmse(s4096),
            _math(f"{zne_ar - raw_ar:+.4f}", latex),
        ])

    flp4 = data["fractional_lp_m4_n15"]
    s4 = flp4["summary_by_method"]
    wh4 = flp4["wilcoxon_holm"]
    panel_d_spec = (
        ("Two-spin WS-LP (p=2, Ref.)", "Two-spin WS-LP ($p=2$, Ref.)", "2-spin-WS-LP_p2", "Ref.", ""),
        ("Two-spin DC-1q (p=2)", "Two-spin DC-1q ($p=2$)", "2-spin-DC-1q_p2", "---", ""),
        ("Two-spin DC-2q (p=2)", "Two-spin DC-2q ($p=2$)", "2-spin-DC-2q_p2", fmt_p(wh4["DC2q_p2_vs_WS_p2_uncond_AR"]["p_holm"], latex=latex), ""),
        ("Two-spin X (p=2)", "Two-spin $X$ ($p=2$)", "2-spin-X_p2", fmt_p(wh4["WS_p2_vs_2sX_p2_uncond_AR"]["p_holm"], latex=latex), ""),
        ("LP-argmax (det., classical)", r"\texttt{LP-argmax} (det., classical)", "LP-argmax", "---", "$^a$" if latex else "^a"),
        ("LP-RR (cat., classical)", "LP-RR (cat., classical)", "LP-RR-cat", fmt_p(wh4["WS_p2_vs_LP_RR_cat_uncond_AR"]["p_holm"], latex=latex), ""),
        ("LP-RR (eps, classical)", r"LP-RR ($\varepsilon$, classical)", "LP-RR-eps", fmt_p(wh4["WS_p2_vs_LP_RR_eps_uncond_AR"]["p_holm"], latex=latex), ""),
        ("Uniform random", "Uniform random", "Unif-Rand", "---", ""),
    )
    panel_d_rows: list[list[str]] = []
    for lbl_p, lbl_t, key, ph, note in panel_d_spec:
        rec = s4[key]
        tts_med = rec["tts_99_finite"]["median"]
        tts_mean = rec["tts_99_finite"]["mean"]
        med_str = fmt_int(tts_med, latex_math=latex)
        mean_raw = f"{tts_mean:,.1f}"
        mean_str = f"${mean_raw.replace(',', '{,}')}$" if latex else mean_raw
        tts_col = f"{med_str} ({mean_str}){note}"
        panel_d_rows.append([
            lbl_t if latex else lbl_p,
            _math(f"{rec['cnot_mean']:.0f}", latex),
            fmt_pm(rec["uncond_AR"]["mean"], rec["uncond_AR"]["std"], digits=4, latex=latex),
            _math(f"{rec['P_feas']['mean']:.4f}", latex),
            _math(f"{rec['P_gs']['mean']:.4f}", latex),
            _math(f"{rec['best_AR_S64']['mean']:.4f}", latex),
            fmt_pct(rec["hit_opt_S64"]["mean"], digits=2, latex=latex),
            tts_col,
            ph,
        ])

    panels = (
        (
            "Panel A: Routed IBM Heavy-Hex compilation and noisy performance (M=3, K=4, m=0, d=1.0, p=1, p_2q=2e-3, n=30)",
            ["Ansatz", "N_log", "A2A CX", "SWAP", "HH CX", "d_2q", "HH uAR", "P_feas", "p_H"],
            panel_a_rows,
            ["<"] + [">"] * 8,
        ),
        (
            "Panel B: Cross-topology compilation and readout stress at M=4, K=4 (m=0, d=0.50, p_2q=3e-3, p_ro: 0 -> 0.015, n=12)",
            ["Ansatz", "N_log", "A2A CX", "2D CX", "HH CX", "d_2q", "uAR (p_ro)", "P_feas", "CX ratio"],
            panel_b_rows,
            ["<"] + [">"] * 8,
        ),
        (
            "Panel C: Richardson 1x/3x ZNE shot-budget RMSE sweep on Heavy-Hex (M=4, n=12; raw -> ZNE RMSE)",
            ["Ansatz", "p_2q", "p_ro", "Raw uAR", "ZNE uAR", "N_shots=256", "N_shots=1024", "N_shots=4096", "Delta uAR"],
            panel_c_rows,
            ["<"] + [">"] * 8,
        ),
        (
            "Panel D: Strictly fractional-LP nonsaturating benchmark (noiseless statevector, M=4, K=4, 256 states, 0% integral LP, n=15)",
            ["Method", "CX", "uAR", "P_feas", "P_gs", "Best-64", "hit_64", "TTS_99", "p_H"],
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

    flp3 = data["fractional_lp_m3_n30"]["summary_by_method"]
    m3_ws = flp3["2-spin-WS-LP_p2"]["uncond_AR"]["mean"]
    m3_rr = flp3["LP-RR-cat"]["uncond_AR"]["mean"]
    m3_arg = flp3["LP-argmax"]
    m3_wh = wh3["M3_fraclp_uAR:WS_LP_p2_vs_LP_RR_cat"]
    if not latex:
        print()
        print(
            f"Companion M=3 (64-state, n=30) fractional-LP: Two-spin WS-LP (p=2) uAR={m3_ws:.4f} "
            f"vs. LP-RR (cat.) {m3_rr:.4f} ({m3_wh['wins']}/{m3_wh['ties']}/{m3_wh['losses']}, "
            f"p_H={fmt_p(m3_wh['p_holm'])}); LP-argmax uAR={m3_arg['uncond_AR']['mean']:.4f}, "
            f"P_feas={m3_arg['P_feas']['mean']:.4f}, P_gs={m3_arg['P_gs']['mean']:.4f}."
        )


if __name__ == "__main__":
    main()
