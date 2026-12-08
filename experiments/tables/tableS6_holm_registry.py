"""Table S6: Consolidated two-sided paired Wilcoxon signed-rank and
Holm-Bonferroni statistical registry covering all experimental families
(Supplemental Material Sec. S6.2, Table S6).

The top block computes the 18-cell (category, M, K) Dominick's aggregation
directly via qprice_compile.stats.aggregate_dominicks_18cell and verifies
exact parity against the archived cell summary; the seed-pooled 11-comparison
Dominick's family is evaluated directly via qprice_compile.stats.wilcoxon_holm_family.

Usage:
    python -I experiments/tables/tableS6_holm_registry.py [--latex]
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from experiments.tables.common import (
    fmt_p,
    load_run_json,
    parse_latex_flag,
    print_aligned_table,
)
from qprice_compile.stats import aggregate_dominicks_18cell, wilcoxon_holm_family


def _math(text: str, latex: bool) -> str:
    return f"${text}$" if latex else text


def _wtl(rec: dict[str, Any], latex: bool) -> str:
    text = f"{int(rec['wins'])}/{int(rec['ties'])}/{int(rec['losses'])}"
    return f"${text}$" if latex else text


def _row(fam: str, comp: str, rec: dict[str, Any], m_fam: int, latex: bool) -> list[str]:
    n_val = int(rec.get("n", rec.get("n_cells")))
    return [
        fam,
        comp,
        _math(str(n_val), latex),
        _wtl(rec, latex),
        fmt_p(rec["p_raw"], latex=latex),
        fmt_p(rec["p_holm"], latex=latex),
        _math(str(m_fam), latex),
    ]


def _compute_dominicks_pooled_family11(cells: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    k_all = {3, 4, 5, 7, 8}
    k_357 = {3, 5, 7}
    k_8 = {8}

    def _runs(enc: str, k_set: set[int]) -> np.ndarray:
        sub = [c for c in cells if c["encoding"] == enc and int(c["K"]) in k_set and int(c["L"]) == 20]
        sub.sort(key=lambda c: (str(c["category"]), int(c["M"]), int(c["K"])))
        return np.concatenate([np.asarray(c["runs_profit_ratio"], dtype=np.float64) for c in sub])

    pairs = {
        "k357_surj_lin_vs_dw_nf": (_runs("surj_lin", k_357), _runs("dw_nf", k_357)),
        "k357_surj_lin_vs_dw_global": (_runs("surj_lin", k_357), _runs("dw_global", k_357)),
        "k357_surj_lin_vs_oh_nf": (_runs("surj_lin", k_357), _runs("oh_nf", k_357)),
        "k357_surj_lin_vs_oh_raw": (_runs("surj_lin", k_357), _runs("oh_raw", k_357)),
        "k357_surj_adj_vs_surj_lin": (_runs("surj_adj", k_357), _runs("surj_lin", k_357)),
        "k8_perm_bin_s8_vs_surj_lin": (_runs("perm_bin_s8", k_8), _runs("surj_lin", k_8)),
        "k8_perm_bin_s8_vs_dw_nf": (_runs("perm_bin_s8", k_8), _runs("dw_nf", k_8)),
        "allK_dw_nf_vs_dw_global": (_runs("dw_nf", k_all), _runs("dw_global", k_all)),
        "allK_dw_mucke50_vs_dw_nf": (_runs("dw_nf_mucke50", k_all), _runs("dw_nf", k_all)),
        "allK_dw_mucke50_vs_dw_global": (_runs("dw_nf_mucke50", k_all), _runs("dw_global", k_all)),
        "allK_oh_nf_vs_oh_raw": (_runs("oh_nf", k_all), _runs("oh_raw", k_all)),
    }
    return wilcoxon_holm_family(pairs, tol=1e-12)


def main() -> None:
    latex = parse_latex_flag()

    dom = load_run_json("dominicks_l20_cells.json")
    walsh = load_run_json("walsh_encodings.json")
    nf = load_run_json("noisefloor_barriers.json")
    admm = load_run_json("admm_embedding.json")
    qaoa = load_run_json("qaoa_heavyhex.json")

    agg18 = aggregate_dominicks_18cell(dom["cells_l20"])
    archived18 = dom["wilcoxon_holm_18cell_k357"]
    for key, comp in agg18["comparisons"].items():
        ref = archived18[key]
        if abs(float(comp["p_raw"]) - float(ref["p_raw"])) > 1e-12:
            raise ValueError(f"18-cell p_raw mismatch for {key}")
        if abs(float(comp["p_holm"]) - float(ref["p_holm"])) > 1e-12:
            raise ValueError(f"18-cell p_holm mismatch for {key}")
        if int(comp["categories_consistent"]) != 4:
            raise ValueError(f"Expected 4/4 category consistency for {key}")

    fam11 = _compute_dominicks_pooled_family11(dom["cells_l20"])

    nonunif_wh = walsh["nonuniform_pos_ladders"]["wilcoxon_holm"]
    am_wh = walsh["adaptive_mixed_archive"]["wilcoxon_holm"]
    nf_wh = nf["noisefloor_36_regimes"]["wilcoxon_holm"]
    mucke_wh = nf["secondary_controls"]["mucke_shrinkage_control"]["wilcoxon_050_vs_095_profit"]
    slack_wh = nf["spectral_barriers"]["slack_budget_n13_b7"]["wilcoxon_holm"]
    admm_2s_wh = admm["tournament_2s_n100"]["wilcoxon_holm_pen100"]
    admm_5s_wh = admm["tournament_5s_n60"]["wilcoxon_holm_pen100"]
    admm_cl_wh = admm["noiseless_control_2s_n30"]["wilcoxon_holm_pen100"]
    cb_wh = admm["chain_break_decoder_sweep"]["wilcoxon_holm"]
    hh3_wh = qaoa["heavy_hex_m3_n30"]["wilcoxon_holm"]
    zne_wh = qaoa["heavy_hex_m4_readout_zne_n12"]["wilcoxon_holm_zne"]
    flp4_wh = qaoa["fractional_lp_m4_n15"]["wilcoxon_holm"]

    c18_spec = (
        ("Surj-Adj vs. Surj-Lin", r"Surj-Adj vs.\ Surj-Lin", "surj_adj_vs_surj_lin"),
        ("Surj-Lin vs. DW (glob.)", r"Surj-Lin vs.\ DW (glob.)", "surj_lin_vs_dw_global"),
        ("Surj-Lin vs. DW-NF", r"Surj-Lin vs.\ DW-NF", "surj_lin_vs_dw_nf"),
        ("Surj-Lin vs. OH-NF", r"Surj-Lin vs.\ OH-NF", "surj_lin_vs_oh_nf"),
        ("Surj-Lin vs. OH (raw)", r"Surj-Lin vs.\ OH (raw)", "surj_lin_vs_oh_raw"),
    )
    block1_rows = [
        _row(
            r"Dom.\ $K\in\{3,5,7\}$ (18 cells)" if latex else "Dom. K in {3,5,7} (18 cells)",
            comp_t if latex else comp_p,
            agg18["comparisons"][key],
            int(agg18["m_fam"]),
            latex,
        )
        for comp_p, comp_t, key in c18_spec
    ]

    block2_spec = (
        ("Dom. K in {3,5,7} (pooled)", r"Dom.\ $K\in\{3,5,7\}$ (pooled)", "Surj-Adj vs. Surj-Lin", r"Surj-Adj vs.\ Surj-Lin", fam11["k357_surj_adj_vs_surj_lin"], 11),
        ("Dom. K in {3,5,7} (pooled)", r"Dom.\ $K\in\{3,5,7\}$ (pooled)", "Surj-Lin vs. DW (glob.)", r"Surj-Lin vs.\ DW (glob.)", fam11["k357_surj_lin_vs_dw_global"], 11),
        ("Dom. K in {3,5,7} (pooled)", r"Dom.\ $K\in\{3,5,7\}$ (pooled)", "Surj-Lin vs. DW-NF", r"Surj-Lin vs.\ DW-NF", fam11["k357_surj_lin_vs_dw_nf"], 11),
        ("Dom. K in {3,5,7} (pooled)", r"Dom.\ $K\in\{3,5,7\}$ (pooled)", "Surj-Lin vs. OH-NF", r"Surj-Lin vs.\ OH-NF", fam11["k357_surj_lin_vs_oh_nf"], 11),
        ("Dom. K in {3,5,7} (pooled)", r"Dom.\ $K\in\{3,5,7\}$ (pooled)", "Surj-Lin vs. OH (raw)", r"Surj-Lin vs.\ OH (raw)", fam11["k357_surj_lin_vs_oh_raw"], 11),
        ("Dom. K=8 (pooled)", r"Dom.\ $K=8$ (pooled)", "Perm-Bin (S_8) vs. Surj-Lin", r"Perm-Bin ($S_8$) vs.\ Surj-Lin", fam11["k8_perm_bin_s8_vs_surj_lin"], 11),
        ("Nonuniform POS ladders", "Nonuniform POS ladders", "Surj-Opt vs. DW-NF (L=20)", r"Surj-Opt vs.\ DW-NF ($L=20$)", nonunif_wh["opt_vs_dw_nf_noisy_ratio"], 5),
        ("Adaptive Mixed (embedded)", "Adaptive Mixed (embedded)", "Two-spin vs. Adaptive Mixed", r"Two-spin vs.\ Adaptive Mixed", am_wh["two_spin_vs_adaptive_mixed_profit_best"], int(am_wh["two_spin_vs_adaptive_mixed_profit_best"]["m_fam"])),
        ("Noise-floor (36 regimes)", r"Noise-floor ($36$ regimes)", "OH alpha_NF* vs. bare ratio", r"OH $\alpha_{\mathrm{NF}}^*$ vs.\ bare ratio", nf_wh["oh_star_vs_bare_ratio"], 8),
        ("Noise-floor (36 regimes)", r"Noise-floor ($36$ regimes)", "DW alpha_NF* vs. global ratio", r"DW $\alpha_{\mathrm{NF}}^*$ vs.\ global ratio", nf_wh["dw_star_vs_global_ratio"], 8),
        ("Mucke DR-Shrink", r'M\"ucke DR-Shrink', "Shrink 0.50 vs. 0.95 (L=20)", r"Shrink $0.50$ vs.\ $0.95$ ($L=20$)", mucke_wh, 1),
        ("Spectral barriers (N=13)", r"Spectral barriers ($N=13$)", "Proj. 10-bit vs. 13-bit slack gap", r"Proj.\ $10$-bit vs.\ $13$-bit slack gap", slack_wh["proj10_vs_full13_gap"], 4),
        ("ADMM tournament (2.0 s)", r"ADMM tournament ($2.0\text{ s}$)", "Two-block ADMM vs. AL-QUBO", r"Two-block ADMM vs.\ AL-QUBO", admm_2s_wh["admm_vs_al"], int(admm_2s_wh["m_fam"])),
        ("ADMM tournament (2.0 s)", r"ADMM tournament ($2.0\text{ s}$)", "Tabu (CPU) vs. Two-block ADMM", r"Tabu (CPU) vs.\ Two-block ADMM", admm_2s_wh["tabu_vs_admm"], int(admm_2s_wh["m_fam"])),
        ("ADMM tournament (5.0 s)", r"ADMM tournament ($5.0\text{ s}$)", "Two-block ADMM vs. AL-QUBO", r"Two-block ADMM vs.\ AL-QUBO", admm_5s_wh["admm_vs_al"], int(admm_5s_wh["m_fam"])),
        ("ADMM noiseless control", "ADMM noiseless control", "Noisy vs. noiseless ADMM (n.s.)", r"Noisy vs.\ noiseless ADMM (n.s.)", admm_cl_wh["admm_noisy20_vs_noiseless"], int(admm_cl_wh["m_fam"])),
        ("ADMM noiseless control", "ADMM noiseless control", "Noiseless ADMM vs. AL-QUBO", r"Noiseless ADMM vs.\ AL-QUBO", admm_cl_wh["admm_noiseless_vs_al_noiseless"], int(admm_cl_wh["m_fam"])),
        ("Chain-break (P_16/Z_15)", r"Chain-break ($P_{16}/Z_{15}$)", "AL-QUBO MV vs. ME (alpha_F=0.50, P_16)", r"AL-QUBO MV vs.\ ME ($\alpha_F=0.50$, $P_{16}$)", cb_wh["P16_al_qubo_a050_mv_vs_ed"], int(cb_wh["m_fam"])),
        ("Heavy-Hex (M=3, p_2q=2e-3)", r"Heavy-Hex ($M=3, p_{2q}=2\times 10^{-3}$)", "Two-spin WS-LP vs. DW-XY", r"Two-spin WS-LP vs.\ DW-$XY$", hh3_wh["HH_p002_uAR:WS_LP_vs_DW_XY"], int(qaoa["heavy_hex_m3_n30"]["wilcoxon_family_size"])),
        ("Heavy-Hex ZNE (M=4)", r"Heavy-Hex ZNE ($M=4$)", "WS-LP RMSE (N_shots=1024, p_2q=1e-3)", r"WS-LP RMSE ($N_{\mathrm{shots}}=1024, p_{2q}=10^{-3}$)", zne_wh["2-spin-WS-LP_p0.0010_ro_0.0000_rmseS1024_raw_minus_zne"], int(qaoa["heavy_hex_m4_readout_zne_n12"]["wilcoxon_zne_family_size"])),
        ("Fractional-LP (M=4, p=2)", r"Fractional-LP ($M=4, p=2$)", "WS-LP vs. LP-RR (cat.) uAR", r"WS-LP vs.\ LP-RR (cat.) $\mathrm{uAR}$", flp4_wh["WS_p2_vs_LP_RR_cat_uncond_AR"], int(qaoa["fractional_lp_m4_n15"]["wilcoxon_family_size"])),
        ("Fractional-LP (M=4, p=2)", r"Fractional-LP ($M=4, p=2$)", "DC-2q vs. WS-LP uAR", r"DC-2q vs.\ WS-LP $\mathrm{uAR}$", flp4_wh["DC2q_p2_vs_WS_p2_uncond_AR"], int(qaoa["fractional_lp_m4_n15"]["wilcoxon_family_size"])),
    )
    block2_rows = [
        _row(fam_t if latex else fam_p, comp_t if latex else comp_p, rec, m_fam, latex)
        for fam_p, fam_t, comp_p, comp_t, rec, m_fam in block2_spec
    ]

    if latex:
        print("% Cell-level Dominick's K in {3,5,7}, L=20 aggregation (18 cells; 4/4 category-consistent)")
        for row in block1_rows:
            print(" & ".join(row) + r" \\")
        print(r"\midrule")
        print("% Primary benchmark families (instance-level and seed-pooled comparisons)")
        for row in block2_rows:
            print(" & ".join(row) + r" \\")
    else:
        rows = [
            ["Cell-level Dominick's K in {3,5,7}, L=20 aggregation (18 cells across 4 categories; 4/4 category-consistent)"],
            *block1_rows,
            ["__RULE__"],
            ["Primary benchmark families (instance-level and seed-pooled comparisons)"],
            *block2_rows,
        ]
        print_aligned_table(
            ["Experimental family", "Paired comparison (A vs. B)", "n", "W/T/L", "p_raw", "p_H", "m_fam"],
            rows,
            align=["<", "<", ">", ">", ">", ">", ">"],
        )


if __name__ == "__main__":
    main()
