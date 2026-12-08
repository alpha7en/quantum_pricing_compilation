"""Reproduce Supplemental Material Figs. S1, S2, and S3 (SM Secs. S3 and S5,
Tables S2 and S4).

Outputs in experiments/figures/out/ (all 86.0 x 58.0 mm):
  - figS1a_adaptive_mixed.pdf: Pegasus P16 / Zephyr Z15 embedded scaling (M in {32, 48, 64})
    contrasting penalty-free two-spin against Adaptive Mixed and Full DW.
  - figS1b_monotone_cones.pdf: higher-order Walsh mass across S_8/B_3 and S_16/B_4
    monotone codebook cones.
  - figS2a_offset_gauge.pdf: floor-free offset-gauge collapse at L in {10, 20} and
    recovery at L = 40 (M = 20, f_halo = 0).
  - figS2b_mucke_dwnf.pdf: Mucke range shrinkage (0.50 vs. 0.95) and Dominick's L = 20
    scaling across K in {3, 4, 5, 7, 8} showing heuristic DW-NF feasibility loss.
  - figS3a_zne_shot_sweep.pdf: Richardson 1x/3x ZNE shot-budget RMSE sweep on Heavy-Hex (M = 4).
  - figS3b_heavyhex_m3_vs_m4.pdf: Heavy-Hex CNOT count and two-qubit depth scaling M = 3 vs. M = 4.
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import matplotlib._mathtext as _mt
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
from matplotlib.patches import Patch

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

import style as fs  # noqa: E402

W_MM = 86.0
H_MM = 58.0

C_NEUTRAL = "#565C63"
C_NEUTRAL_LIGHT = "#DDE1E6"
C_SLATE_MUTED = "#5E566E"
C_SLATE_LIGHT_MUTED = "#E3E0EA"


def plot_figS1a_adaptive_mixed(walsh_data: dict[str, Any]) -> Path:
    by_m = walsh_data["adaptive_mixed_archive"]["by_M"]
    ms = [32, 48, 64]
    xs = np.array(ms, dtype=float)

    def _extract(enc: str, key: str) -> list[float | None]:
        out: list[float | None] = []
        for m in ms:
            val = by_m[f"M{m}"][enc][key]
            out.append(None if val is None else float(val))
        return out

    feas_2s = [100.0 * float(v) for v in _extract("two_spin", "feas_mean")]
    feas_am = [100.0 * float(v) for v in _extract("adaptive_mixed", "feas_mean")]
    feas_dw_raw = _extract("full_dw", "feas_mean")
    feas_dw_valid_x = [m for m, v in zip(ms, feas_dw_raw) if v is not None]
    feas_dw_valid_y = [100.0 * v for v in feas_dw_raw if v is not None]

    unc_2s = [float(v) for v in _extract("two_spin", "uncond_mean")]
    unc_am = [float(v) for v in _extract("adaptive_mixed", "uncond_mean")]
    unc_dw_raw = _extract("full_dw", "uncond_mean")
    unc_dw_valid_x = [m for m, v in zip(ms, unc_dw_raw) if v is not None]
    unc_dw_valid_y = [v for v in unc_dw_raw if v is not None]

    nphys_2s_64 = float(by_m["M64"]["two_spin"]["phys_qubits_mean"]) / 1e3
    nphys_am_64 = float(by_m["M64"]["adaptive_mixed"]["phys_qubits_mean"]) / 1e3

    fig = fs.make_fig(W_MM, H_MM)
    ax_top = fig.add_axes([0.165, 0.575, 0.795, 0.375])
    ax_bot = fig.add_axes([0.165, 0.160, 0.795, 0.365], sharex=ax_top)

    for ax in (ax_top, ax_bot):
        fs.style_ax(ax, faint_ygrid=True)

    ax_top.plot(
        xs, feas_2s, color=fs.C_BLUE, ls="-", lw=1.45,
        marker="o", ms=4.2, mfc=fs.C_BLUE, mec="white", mew=0.45, zorder=4,
    )
    ax_top.plot(
        xs, feas_am, color=fs.C_OCHRE, ls="-.", lw=1.35,
        marker="s", ms=4.0, mfc=fs.C_OCHRE, mec="white", mew=0.45, zorder=4,
    )
    ax_top.plot(
        feas_dw_valid_x, feas_dw_valid_y, color=fs.C_CRIMSON, ls="--", lw=1.25,
        marker="^", ms=4.2, mfc=fs.C_CRIMSON, mec="white", mew=0.45, zorder=4,
    )
    ax_top.plot([48.0, 64.0], [0.0, 0.0], color=fs.C_CRIMSON, ls=":", lw=0.9, alpha=0.65, zorder=3)
    ax_top.plot(64.0, 0.0, marker="x", ms=4.8, mew=1.2, color=fs.C_CRIMSON, zorder=5)

    ax_top.text(53.0, 91.5, r"Two-spin ($C_p \equiv 0$)", color=fs.C_BLUE, fontsize=7.0, ha="center", va="top")
    ax_top.text(33.0, 76.5, f"Adaptive Mixed ({feas_am[0]:.1f}%)", color=fs.C_OCHRE, fontsize=6.9, ha="left", va="bottom")
    ax_top.text(49.4, 28.0, f"{feas_am[1]:.1f}%", color=fs.C_OCHRE, fontsize=6.6, ha="left", va="bottom")
    ax_top.text(64.5, 16.0, f"{feas_am[2]:.1f}%", color=fs.C_OCHRE, fontsize=6.6, ha="right", va="bottom")
    ax_top.text(33.3, 21.0, "Full DW", color=fs.C_CRIMSON, fontsize=6.9, ha="left", va="bottom")
    ax_top.text(61.8, -14.5, "0% embed", color=fs.C_CRIMSON, fontsize=6.5, ha="right", va="bottom")

    ax_top.set_ylabel(r"Feas. $P_{\mathrm{feas}}$ (%)", fontsize=8.0, labelpad=2.5)
    ax_top.set_ylim(-18.0, 113.0)
    ax_top.set_yticks([0, 50, 100])
    ax_top.tick_params(axis="x", labelbottom=False)

    ax_bot.plot(
        xs, unc_2s, color=fs.C_BLUE, ls="-", lw=1.45,
        marker="o", ms=4.2, mfc=fs.C_BLUE, mec="white", mew=0.45, zorder=4,
    )
    ax_bot.plot(
        xs, unc_am, color=fs.C_OCHRE, ls="-.", lw=1.35,
        marker="s", ms=4.0, mfc=fs.C_OCHRE, mec="white", mew=0.45, zorder=4,
    )
    ax_bot.plot(
        unc_dw_valid_x, unc_dw_valid_y, color=fs.C_CRIMSON, ls="--", lw=1.25,
        marker="^", ms=4.2, mfc=fs.C_CRIMSON, mec="white", mew=0.45, zorder=4,
    )
    ax_bot.plot([48.0, 64.0], [0.0, 0.0], color=fs.C_CRIMSON, ls=":", lw=0.9, alpha=0.65, zorder=3)
    ax_bot.plot(64.0, 0.0, marker="x", ms=4.8, mew=1.2, color=fs.C_CRIMSON, zorder=5)

    ax_bot.text(63.6, 0.85, f"{unc_2s[2]:.2f}", color=fs.C_BLUE, fontsize=6.8, ha="right", va="top")
    ax_bot.text(33.2, 0.70, f"{unc_am[0]:.2f}", color=fs.C_OCHRE, fontsize=6.8, ha="left", va="bottom")
    ax_bot.text(49.2, 0.25, f"{unc_am[1]:.2f}", color=fs.C_OCHRE, fontsize=6.8, ha="left", va="bottom")
    ax_bot.text(63.6, 0.13, f"{unc_am[2]:.2f}", color=fs.C_OCHRE, fontsize=6.8, ha="right", va="bottom")
    ax_bot.text(33.2, 0.16, f"{unc_dw_valid_y[0]:.2f}", color=fs.C_CRIMSON, fontsize=6.7, ha="left", va="bottom")
    ax_bot.text(
        64.4, 0.50,
        rf"$M\!=\!64$: $N_{{\mathrm{{phys}}}}$ {nphys_2s_64:.2f}k vs. {nphys_am_64:.2f}k",
        color=fs.C_INK, fontsize=6.7, ha="right", va="center",
    )

    ax_bot.set_ylabel(r"Uncond. $\Pi/\Pi^*$", fontsize=8.0, labelpad=2.5)
    ax_bot.set_xlabel(r"Assortment size $M$ ($P_{16}/Z_{15}$, $L=20$)", fontsize=8.0, labelpad=2.5)
    ax_bot.set_xlim(29.5, 66.5)
    ax_bot.set_xticks(ms)
    ax_bot.set_ylim(-0.09, 1.10)
    ax_bot.set_yticks([0.0, 0.5, 1.0])

    out_path = fs.save_pdf(fig, "figS1a_adaptive_mixed")
    plt.close(fig)
    return out_path


def plot_figS1b_monotone_cones(walsh_data: dict[str, Any]) -> Path:
    cones = walsh_data["permutation_cones"]
    k8 = cones["k8_s8_exhaustive"]
    k16 = cones["k16_s16_search"]

    rows = [
        (
            "Synth. Cone-2\n($K=8$)",
            float(k8["k8_cone2_exact"]["binary"]["total_ge3_l1"]),
            float(k8["k8_cone2_exact"]["gray"]["total_ge3_l1"]),
            float(k8["k8_cone2_exact"]["opt"]["total_ge3_l1"]),
        ),
        (
            "Dominick's\n($K=8$)",
            float(k8["dominicks_k8_clustered"]["binary"]["total_ge3_l1"]),
            float(k8["dominicks_k8_clustered"]["gray"]["total_ge3_l1"]),
            float(k8["dominicks_k8_clustered"]["opt"]["total_ge3_l1"]),
        ),
        (
            "Convex\n($K=8$)",
            float(k8["k8_convex"]["binary"]["total_ge3_l1"]),
            float(k8["k8_convex"]["gray"]["total_ge3_l1"]),
            float(k8["k8_convex"]["opt"]["total_ge3_l1"]),
        ),
        (
            "Synth. bal.\n($K=16$)",
            float(k16["k16_cone_balanced"]["binary"]["total_ge3_l1"]),
            float(k16["k16_cone_balanced"]["gray"]["total_ge3_l1"]),
            float(k16["k16_cone_balanced"]["opt"]["total_ge3_l1"]),
        ),
        (
            "Retail nonunif.\n($K=16$)",
            float(k16["k16_nonunif_retail"]["binary"]["total_ge3_l1"]),
            float(k16["k16_nonunif_retail"]["gray"]["total_ge3_l1"]),
            float(k16["k16_nonunif_retail"]["opt"]["total_ge3_l1"]),
        ),
    ]

    y_pos = np.array([5.10, 3.92, 2.74, 1.04, -0.14], dtype=float)

    fig = fs.make_fig(W_MM, H_MM)
    ax = fig.add_axes([0.285, 0.195, 0.555, 0.705])
    fs.style_ax(ax, faint_xgrid=True)

    y_div = 2.04
    ax.axhline(y_div, color=fs.C_GREY_LIGHT, lw=0.70, ls="--", zorder=1)
    ax.text(1.06, 5.58, r"$S_8/B_3$ (2 cones)", color=fs.C_INK, fontsize=6.9, ha="left", va="bottom")
    ax.text(1.06, 1.88, r"$S_{16}/B_4$ (14 cones)", color=fs.C_INK, fontsize=6.9, ha="left", va="top")

    for y, (_, v_bin, v_gray, v_opt) in zip(y_pos, rows):
        ax.plot([v_opt, v_gray], [y, y], color=fs.C_GREY_LIGHT, lw=1.4, zorder=2)
        ratio = v_bin / v_opt
        if ratio > 1.02:
            ax.plot([v_opt, v_bin], [y, y], color=fs.C_BLUE, lw=2.0, alpha=0.85, zorder=3)

        ax.scatter([v_gray], [y], color=fs.C_CRIMSON, marker="^", s=24, edgecolors="white",
                   linewidths=0.4, zorder=5)
        sq_size = 32 if ratio <= 1.02 else 23
        ax.scatter([v_bin], [y], color=fs.C_OCHRE, marker="s", s=sq_size, edgecolors="white",
                   linewidths=0.4, zorder=6)
        ax.scatter([v_opt], [y], color=fs.C_BLUE, marker="o", s=22, edgecolors="white",
                   linewidths=0.45, zorder=7)

        lbl = f"{ratio:.2f}$\\times$"
        col = fs.C_BLUE if ratio >= 2.0 else fs.C_INK
        wt = "bold" if ratio >= 2.0 else "normal"
        ax.text(
            1.04, y, lbl, transform=ax.get_yaxis_transform(),
            color=col, fontsize=7.2, fontweight=wt, ha="left", va="center",
        )

    ax.text(
        1.04, 5.58, "Red.", transform=ax.get_yaxis_transform(),
        color=fs.C_INK, fontsize=7.1, ha="left", va="bottom",
    )

    ax.set_xscale("log")
    ax.set_xlim(0.95, 115.0)
    ax.set_xticks([1, 3, 10, 30, 100])
    ax.xaxis.set_major_formatter(mticker.ScalarFormatter())
    ax.xaxis.set_minor_locator(mticker.NullLocator())

    ax.set_ylim(-0.72, 6.14)
    ax.set_yticks(y_pos)
    ax.set_yticklabels([r[0] for r in rows], fontsize=7.1, linespacing=1.38)
    ax.set_xlabel(r"Walsh mass $\|\hat{\Pi}^{(\!\geq\!3)}\|_1$", fontsize=8.0, labelpad=4.0)

    h_opt = ax.scatter([], [], color=fs.C_BLUE, marker="o", s=22, label="Opt. cone")
    h_bin = ax.scatter([], [], color=fs.C_OCHRE, marker="s", s=20, label="Binary")
    h_gry = ax.scatter([], [], color=fs.C_CRIMSON, marker="^", s=22, label="Gray")
    ax.legend(
        handles=[h_opt, h_bin, h_gry],
        loc="upper center", bbox_to_anchor=(0.48, 1.130),
        ncol=3, frameon=False, fontsize=7.1, columnspacing=0.9, handletextpad=0.25,
    )

    out_path = fs.save_pdf(fig, "figS1b_monotone_cones")
    plt.close(fig)
    return out_path


def plot_figS2a_offset_gauge(nf_data: dict[str, Any]) -> Path:
    cell = nf_data["secondary_controls"]["offset_gauge_cardinality"]["cell_m20_fhalo0"]
    levels = [10, 20, 40]
    x_idx = np.array([0.0, 1.0, 2.0])

    def _series(meth: str, field: str) -> list[float]:
        return [float(cell[f"L{L}"][meth][field]) for L in levels]

    feas_og = [100.0 * v for v in _series("offset_gauge", "feas_rate")]
    feas_g1 = [100.0 * v for v in _series("gauge_1flip", "feas_rate")]
    feas_r1 = [100.0 * v for v in _series("raw_1flip", "feas_rate")]

    prof_og = _series("offset_gauge", "mean")
    prof_g1 = _series("gauge_1flip", "mean")
    prof_r1 = _series("raw_1flip", "mean")

    dr_og = float(cell["L20"]["offset_gauge"]["dr_signal"])
    dr_g1 = float(cell["L20"]["gauge_1flip"]["dr_signal"])

    fig = fs.make_fig(W_MM, H_MM)
    ax_top = fig.add_axes([0.165, 0.580, 0.795, 0.375])
    ax_bot = fig.add_axes([0.165, 0.170, 0.795, 0.360], sharex=ax_top)

    for ax in (ax_top, ax_bot):
        fs.style_ax(ax, faint_ygrid=True)
        ax.axvspan(-0.26, 1.30, color=fs.C_CRIMSON_SOFT, alpha=0.85, zorder=0)
        ax.axvline(1.30, color=fs.C_CRIMSON_LIGHT, lw=0.75, ls=":", zorder=1)

    ax_top.plot(x_idx, feas_r1, color=C_NEUTRAL, ls=":", lw=1.25,
                marker="D", ms=3.8, mfc=C_NEUTRAL, mec="white", mew=0.4, zorder=3)
    ax_top.plot(x_idx, feas_g1, color=fs.C_BLUE, ls="-", lw=1.35,
                marker="o", ms=4.1, mfc=fs.C_BLUE, mec="white", mew=0.45, zorder=4)
    ax_top.plot(x_idx, feas_og, color=fs.C_CRIMSON, ls="--", lw=1.45,
                marker="^", ms=4.4, mfc=fs.C_CRIMSON, mec="white", mew=0.45, zorder=5)

    ax_top.text(0.55, 96.5, "Raw 1-flip", color=C_NEUTRAL, fontsize=6.9, ha="center", va="bottom")
    ax_top.text(0.95, 62.5, "Gauge 1-flip", color=fs.C_BLUE, fontsize=6.9, ha="center", va="top")
    ax_top.text(-0.02, 22.0, "Floor-free offset gauge", color=fs.C_CRIMSON, fontsize=6.9, ha="left", va="bottom")
    ax_top.text(1.06, -13.5, f"{feas_og[1]:.1f}%", color=fs.C_CRIMSON, fontsize=6.6, ha="left", va="bottom")
    ax_top.text(1.94, 88.5, f"{feas_og[2]:.0f}%", color=fs.C_CRIMSON, fontsize=6.7, ha="right", va="bottom")

    ax_top.set_ylabel(r"Feas. $P_{\mathrm{feas}}$ (%)", fontsize=8.0, labelpad=2.5)
    ax_top.set_ylim(-17.0, 114.0)
    ax_top.set_yticks([0, 50, 100])
    ax_top.tick_params(axis="x", labelbottom=False)

    ax_bot.plot(x_idx, prof_r1, color=C_NEUTRAL, ls=":", lw=1.25,
                marker="D", ms=3.8, mfc=C_NEUTRAL, mec="white", mew=0.4, zorder=3)
    ax_bot.plot(x_idx, prof_g1, color=fs.C_BLUE, ls="-", lw=1.35,
                marker="o", ms=4.1, mfc=fs.C_BLUE, mec="white", mew=0.45, zorder=4)
    ax_bot.plot(x_idx, prof_og, color=fs.C_CRIMSON, ls="--", lw=1.45,
                marker="^", ms=4.4, mfc=fs.C_CRIMSON, mec="white", mew=0.45, zorder=5)

    ax_bot.text(1.96, 0.70, f"{prof_og[2]:.2f} recovery", color=fs.C_CRIMSON, fontsize=6.8, ha="right", va="bottom")
    ax_bot.text(0.52, 0.60, r"Collapse ($L\!\leq\!20$)", color=fs.C_INK, fontsize=6.7, ha="center", va="center")
    ax_bot.text(
        2.04, 0.14,
        rf"$\mathrm{{DR}}_{{\mathrm{{sig}}}}$: {dr_og:.1f} vs. {dr_g1:.0f}",
        color=fs.C_INK, fontsize=6.6, ha="right", va="top",
    )

    ax_bot.set_ylabel(r"Profit $\Pi/\Pi^*$", fontsize=8.0, labelpad=2.5)
    ax_bot.set_xlabel(r"DAC levels $L$ ($M=20, f_{\mathrm{halo}}=0$)", fontsize=8.0, labelpad=2.5)
    ax_bot.set_xlim(-0.24, 2.24)
    ax_bot.set_xticks(x_idx)
    ax_bot.set_xticklabels(["10", "20", "40"])
    ax_bot.set_ylim(-0.07, 0.86)
    ax_bot.set_yticks([0.0, 0.4, 0.8])

    out_path = fs.save_pdf(fig, "figS2a_offset_gauge")
    plt.close(fig)
    return out_path


def plot_figS2b_mucke_dwnf(nf_data: dict[str, Any]) -> Path:
    sec = nf_data["secondary_controls"]
    mk = sec["mucke_shrinkage_control"]
    g050 = float(mk["shrink_050_norm_gap"]["mean"])
    g095 = float(mk["shrink_095_norm_gap"]["mean"])
    p050 = float(mk["shrink_050_l20_profit_ratio"]["mean"])
    s050 = float(mk["shrink_050_l20_profit_ratio"]["std"])
    p095 = float(mk["shrink_095_l20_profit_ratio"]["mean"])
    s095 = float(mk["shrink_095_l20_profit_ratio"]["std"])

    ksweep = sec["dominicks_l20_k_sweep"]
    ks = [int(k) for k in ksweep["K_values"]]
    xk = np.array(ks, dtype=float)
    ser = ksweep["series"]

    prof_surj = [float(v) for v in ser["surj_or_perm_bin"]["mean_profit_ratio"]]
    feas_surj = [100.0 * float(v) for v in ser["surj_or_perm_bin"]["feas_rate"]]
    prof_dwg = [float(v) for v in ser["dw_global"]["mean_profit_ratio"]]
    prof_dwnf = [float(v) for v in ser["dw_nf"]["mean_profit_ratio"]]
    feas_dwnf = [100.0 * float(v) for v in ser["dw_nf"]["feas_rate"]]
    prof_dwm = [float(v) for v in ser["dw_nf_mucke50"]["mean_profit_ratio"]]
    feas_dwm = [100.0 * float(v) for v in ser["dw_nf_mucke50"]["feas_rate"]]

    fig = fs.make_fig(W_MM, H_MM)
    ax_lt = fig.add_axes([0.145, 0.575, 0.230, 0.340])
    ax_lb = fig.add_axes([0.145, 0.165, 0.230, 0.340])
    ax_rt = fig.add_axes([0.505, 0.575, 0.460, 0.340])
    ax_rb = fig.add_axes([0.505, 0.165, 0.460, 0.340], sharex=ax_rt)

    for ax in (ax_lt, ax_lb, ax_rt, ax_rb):
        fs.style_ax(ax, faint_ygrid=True)

    ax_lt.text(0.50, 1.07, "M\u00fccke shrink", transform=ax_lt.transAxes,
               fontsize=7.2, color=fs.C_INK, ha="center", va="bottom")
    ax_rt.text(0.50, 1.07, r"Dominick's ($L=20$)", transform=ax_rt.transAxes,
               fontsize=7.2, color=fs.C_INK, ha="center", va="bottom")

    ax_lt.bar(
        [0.0, 1.0], [g050, g095], width=0.52,
        color=[fs.C_BLUE, fs.C_CRIMSON], edgecolor=fs.C_INK, linewidth=0.55, zorder=3,
    )
    ax_lt.text(0.0, g050 + 0.003, f"{g050:.3f}", color=fs.C_BLUE, fontsize=6.6, ha="center", va="bottom")
    ax_lt.text(1.0, g095 + 0.003, f"{g095:.3f}", color=fs.C_CRIMSON, fontsize=6.6, ha="center", va="bottom")
    ax_lt.set_ylabel("Norm. gap", fontsize=8.0, labelpad=2.0)
    ax_lt.set_ylim(0.0, 0.069)
    ax_lt.set_yticks([0.0, 0.03, 0.06])
    ax_lt.set_xlim(-0.55, 1.55)
    ax_lt.set_xticks([0.0, 1.0])
    ax_lt.tick_params(axis="x", labelbottom=False)

    cap050 = 1.2 if s050 < 0.02 else 2.4
    ax_lb.errorbar([0.0], [p050], yerr=[s050], fmt="none", ecolor=fs.C_BLUE, elinewidth=0.95, capsize=cap050, zorder=2)
    ax_lb.plot([0.0], [p050], linestyle="none", marker="o", ms=4.3, mfc=fs.C_BLUE, mec="white", mew=0.45, zorder=5)
    ax_lb.errorbar([1.0], [p095], yerr=[s095], fmt="none", ecolor=fs.C_CRIMSON, elinewidth=1.1, capsize=2.4, zorder=2)
    ax_lb.plot([1.0], [p095], linestyle="none", marker="^", ms=4.5, mfc=fs.C_CRIMSON, mec="white", mew=0.45, zorder=5)
    ax_lb.text(0.0, 0.89, f"{p050:.2f}", color=fs.C_BLUE, fontsize=6.6, ha="center", va="top")
    ax_lb.text(1.0, 0.59, f"{p095:.2f}", color=fs.C_CRIMSON, fontsize=6.6, ha="center", va="top")
    ax_lb.set_ylabel(r"Profit $\Pi/\Pi^*$", fontsize=8.0, labelpad=2.0)
    ax_lb.set_xlabel("Factor", fontsize=8.0, labelpad=2.5)
    ax_lb.set_xlim(-0.55, 1.55)
    ax_lb.set_xticks([0.0, 1.0])
    ax_lb.set_xticklabels(["0.50", "0.95"])
    ax_lb.set_ylim(0.45, 1.08)
    ax_lb.set_yticks([0.5, 0.75, 1.0])

    ax_rt.axvspan(6.55, 8.85, color=fs.C_CRIMSON_SOFT, alpha=0.85, zorder=0)
    ax_rt.plot(xk, feas_surj, color=fs.C_BLUE, ls="-", lw=1.35, marker="o", ms=3.6,
               mfc=fs.C_BLUE, mec="white", mew=0.4, zorder=4)
    ax_rt.plot(xk, feas_dwm, color=fs.C_OCHRE, ls="-.", lw=1.3, marker="s", ms=3.5,
               mfc=fs.C_OCHRE, mec="white", mew=0.4, zorder=4)
    ax_rt.plot(xk, feas_dwnf, color=fs.C_CRIMSON, ls="--", lw=1.35, marker="^", ms=3.8,
               mfc=fs.C_CRIMSON, mec="white", mew=0.4, zorder=5)

    ax_rt.text(4.8, 103.5, "Surj./Perm-Bin", color=fs.C_BLUE, fontsize=6.6, ha="center", va="bottom")
    ax_rt.text(7.38, 75.5, "+M(0.50)", color=fs.C_OCHRE, fontsize=6.5, ha="left", va="center")
    ax_rt.text(6.45, 64.0, "DW-NF", color=fs.C_CRIMSON, fontsize=6.7, ha="right", va="center")
    ax_rt.text(7.72, 49.5, f"{feas_dwnf[-1]:.0f}%", color=fs.C_CRIMSON, fontsize=6.6, ha="right", va="center")

    ax_rt.set_ylabel("Feas. (%)", fontsize=8.0, labelpad=2.0)
    ax_rt.set_ylim(42.0, 115.0)
    ax_rt.set_yticks([50, 75, 100])
    ax_rt.tick_params(axis="x", labelbottom=False)

    ax_rb.axvspan(6.55, 8.85, color=fs.C_CRIMSON_SOFT, alpha=0.85, zorder=0)
    ax_rb.plot(xk, prof_surj, color=fs.C_BLUE, ls="-", lw=1.35, marker="o", ms=3.6,
               mfc=fs.C_BLUE, mec="white", mew=0.4, zorder=5)
    ax_rb.plot(xk, prof_dwg, color=C_NEUTRAL, ls=":", lw=1.25, marker="D", ms=3.3,
               mfc=C_NEUTRAL, mec="white", mew=0.35, zorder=3)
    ax_rb.plot(xk, prof_dwm, color=fs.C_OCHRE, ls="-.", lw=1.25, marker="s", ms=3.4,
               mfc=fs.C_OCHRE, mec="white", mew=0.35, zorder=4)
    ax_rb.plot(xk, prof_dwnf, color=fs.C_CRIMSON, ls="--", lw=1.3, marker="^", ms=3.7,
               mfc=fs.C_CRIMSON, mec="white", mew=0.35, zorder=4)

    ax_rb.text(7.95, 0.90, f"{prof_surj[-1]:.2f}", color=fs.C_BLUE, fontsize=6.6, ha="right", va="bottom")
    ax_rb.text(5.15, 0.56, "DW (glob.)", color=C_NEUTRAL, fontsize=6.6, ha="right", va="top")
    ax_rb.text(7.65, 0.28, f"{prof_dwnf[-1]:.2f}", color=fs.C_CRIMSON, fontsize=6.6, ha="right", va="center")

    ax_rb.set_ylabel(r"Profit $\Pi/\Pi^*$", fontsize=8.0, labelpad=2.0)
    ax_rb.set_xlabel(r"Price tiers $K$", fontsize=8.0, labelpad=2.5)
    ax_rb.set_xlim(2.65, 8.85)
    ax_rb.set_xticks(ks)
    ax_rb.set_ylim(0.18, 1.06)
    ax_rb.set_yticks([0.3, 0.6, 0.9])

    out_path = fs.save_pdf(fig, "figS2b_mucke_dwnf")
    plt.close(fig)
    return out_path


def plot_figS3a_zne_shot_sweep(qaoa_data: dict[str, Any]) -> Path:
    zne = qaoa_data["heavy_hex_m4_readout_zne_n12"]["m4_zne_heavy_hex_summary"]
    shots = np.array([256.0, 1024.0, 4096.0])
    s_keys = ["S256", "S1024", "S4096"]

    def _get_rmse(meth: str, p2q: str, pro: str) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        d = zne[meth][p2q][pro]["rmse_by_S"]
        r_raw = np.array([float(d[s]["rmse_raw"]["mean"]) for s in s_keys])
        s_raw = np.array([float(d[s]["rmse_raw"]["std"]) for s in s_keys])
        r_zne = np.array([float(d[s]["rmse_zne"]["mean"]) for s in s_keys])
        s_zne = np.array([float(d[s]["rmse_zne"]["std"]) for s in s_keys])
        return r_raw, s_raw, r_zne, s_zne

    ws_raw, _, ws_zne, _ = _get_rmse("2-spin-WS-LP", "p0.0010", "ro_0.0000")
    dw_raw, dw_raw_sd, dw_zne, dw_zne_sd = _get_rmse("DW-XY", "p0.0030", "ro_0.0150")

    fig = fs.make_fig(W_MM, H_MM)
    ax = fig.add_axes([0.170, 0.200, 0.790, 0.745])
    fs.style_ax(ax, faint_ygrid=True)

    # Log-log variance-bias crossover where Richardson ZNE RMSE drops below raw 1x.
    lx = np.log(shots)
    ly_raw = np.log(ws_raw)
    ly_zne = np.log(ws_zne)
    t_cross = (ly_zne[1] - ly_raw[1]) / ((ly_raw[2] - ly_raw[1]) - (ly_zne[2] - ly_zne[1]))
    x_cross = float(np.exp(lx[1] + t_cross * (lx[2] - lx[1])))
    y_cross = float(np.exp(ly_raw[1] + t_cross * (ly_raw[2] - ly_raw[1])))

    ax.fill_between(
        [shots[0], shots[1], x_cross],
        [ws_raw[0], ws_raw[1], y_cross],
        [ws_zne[0], ws_zne[1], y_cross],
        color=fs.C_CRIMSON_SOFT, alpha=0.9, zorder=1,
    )

    ax.fill_between(shots, dw_raw - dw_raw_sd, dw_raw + dw_raw_sd, color=fs.C_OCHRE_SOFT, alpha=0.65, zorder=1)
    ax.fill_between(shots, dw_zne - dw_zne_sd, dw_zne + dw_zne_sd, color=fs.C_OCHRE_LIGHT, alpha=0.55, zorder=1)
    ax.plot(shots, dw_raw, color=fs.C_OCHRE, ls="--", lw=1.3, marker="s", ms=4.2,
            mfc="white", mec=fs.C_OCHRE, mew=1.05, zorder=4)
    ax.plot(shots, dw_zne, color=fs.C_OCHRE, ls="-", lw=1.45, marker="s", ms=4.2,
            mfc=fs.C_OCHRE, mec="white", mew=0.45, zorder=5)

    ax.plot(shots, ws_raw, color=fs.C_BLUE, ls="--", lw=1.3, marker="o", ms=4.3,
            mfc="white", mec=fs.C_BLUE, mew=1.05, zorder=4)
    ax.plot(shots, ws_zne, color=fs.C_BLUE, ls="-", lw=1.45, marker="o", ms=4.3,
            mfc=fs.C_BLUE, mec="white", mew=0.45, zorder=5)

    ax.text(1024, 0.215, r"DW-$XY$ raw", color=fs.C_OCHRE, fontsize=7.0, ha="center", va="bottom")
    ax.text(1024, 0.080, r"DW-$XY$ + ZNE (floor)", color=fs.C_OCHRE, fontsize=7.0, ha="center", va="top")

    ax.text(1024, 0.029, "Two-spin WS-LP", color=fs.C_BLUE, fontsize=7.1, ha="center", va="bottom")
    ax.text(305, 0.0235, "ZNE", color=fs.C_BLUE, fontsize=6.9, ha="left", va="bottom")
    ax.text(305, 0.0085, "Raw", color=fs.C_BLUE, fontsize=6.9, ha="left", va="top")

    ax.text(405, 0.0132, "Var. loss", color=fs.C_CRIMSON, fontsize=6.7, ha="center", va="center")
    ax.annotate(
        "10/12 wins",
        xy=(4096, ws_zne[2]), xytext=(2050, 0.0049),
        color=fs.C_BLUE, fontsize=6.9, ha="center", va="center",
        arrowprops=dict(arrowstyle="->", color=fs.C_BLUE, lw=0.85, shrinkA=1, shrinkB=3),
    )

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(205, 5200)
    ax.set_xticks(shots)
    ax.set_xticklabels(["256", "1024", "4096"])
    ax.xaxis.set_minor_locator(mticker.NullLocator())

    ax.set_ylim(0.0038, 0.34)
    ax.set_yticks([0.005, 0.01, 0.02, 0.05, 0.1, 0.2])
    ax.set_yticklabels(["0.005", "0.01", "0.02", "0.05", "0.10", "0.20"])
    ax.yaxis.set_minor_locator(mticker.NullLocator())

    ax.set_xlabel(r"Shot budget $N_{\mathrm{shots}}$", fontsize=8.0, labelpad=3.5)
    ax.set_ylabel("uAR RMSE", fontsize=8.0, labelpad=2.5)

    out_path = fs.save_pdf(fig, "figS3a_zne_shot_sweep")
    plt.close(fig)
    return out_path


def plot_figS3b_heavyhex_m3_vs_m4(qaoa_data: dict[str, Any]) -> Path:
    m3 = qaoa_data["heavy_hex_m3_n30"]["compilation"]
    m4 = qaoa_data["heavy_hex_m4_readout_zne_n12"]["m4_compilation_summary"]

    methods = [
        ("2-spin-WS-LP", "Two-spin WS-LP", fs.C_BLUE, fs.C_BLUE_LIGHT),
        ("2-spin-DC-1q", "Two-spin DC-1q", fs.C_BLUE, fs.C_BLUE_LIGHT),
        ("2-spin-X", r"Two-spin $X$", fs.C_BLUE, fs.C_BLUE_LIGHT),
        ("DW-XY", r"DW-$XY$", fs.C_OCHRE, fs.C_OCHRE_LIGHT),
        ("Simplotope-XY", r"Simpl.-$XY$", C_SLATE_MUTED, C_SLATE_LIGHT_MUTED),
        ("OH-X", r"OH-$X$", fs.C_CRIMSON, fs.C_CRIMSON_LIGHT),
    ]

    cx3 = [float(m3[k]["hh_cx"]["mean"]) for k, _, _, _ in methods]
    cx3_sd = [float(m3[k]["hh_cx"]["std"]) for k, _, _, _ in methods]
    cx4 = [float(m4[k]["ibm_heavy_hex"]["cx_total"]["mean"]) for k, _, _, _ in methods]
    cx4_sd = [float(m4[k]["ibm_heavy_hex"]["cx_total"]["std"]) for k, _, _, _ in methods]

    d3 = [float(m3[k]["hh_depth_2q"]["mean"]) for k, _, _, _ in methods]
    d3_sd = [float(m3[k]["hh_depth_2q"]["std"]) for k, _, _, _ in methods]
    d4 = [float(m4[k]["ibm_heavy_hex"]["depth_2q"]["mean"]) for k, _, _, _ in methods]
    d4_sd = [float(m4[k]["ibm_heavy_hex"]["depth_2q"]["std"]) for k, _, _, _ in methods]

    y = np.arange(len(methods), dtype=float)[::-1]
    bar_h = 0.34

    fig = fs.make_fig(W_MM, H_MM)
    ax_cx = fig.add_axes([0.275, 0.165, 0.380, 0.720])
    ax_dp = fig.add_axes([0.685, 0.165, 0.290, 0.720], sharey=ax_cx)

    for ax in (ax_cx, ax_dp):
        fs.style_ax(ax, faint_xgrid=True)
        ax.axhline(2.5, color=fs.C_GREY_LIGHT, lw=0.65, ls="--", zorder=1)

    for idx, (_, _, c_solid, c_light) in enumerate(methods):
        yi = y[idx]
        ax_cx.barh(yi + bar_h / 2.0, cx3[idx], height=bar_h, color=c_light,
                   edgecolor=c_solid, linewidth=0.65, zorder=3)
        ax_cx.errorbar(cx3[idx], yi + bar_h / 2.0, xerr=cx3_sd[idx], fmt="none",
                       ecolor=c_solid, elinewidth=0.75, capsize=1.6, zorder=4)
        ax_cx.barh(yi - bar_h / 2.0, cx4[idx], height=bar_h, color=c_solid,
                   edgecolor=c_solid, linewidth=0.55, zorder=3)
        ax_cx.errorbar(cx4[idx], yi - bar_h / 2.0, xerr=cx4_sd[idx], fmt="none",
                       ecolor=fs.C_INK, elinewidth=0.75, capsize=1.6, zorder=4)

        ax_dp.barh(yi + bar_h / 2.0, d3[idx], height=bar_h, color=c_light,
                   edgecolor=c_solid, linewidth=0.65, zorder=3)
        ax_dp.errorbar(d3[idx], yi + bar_h / 2.0, xerr=d3_sd[idx], fmt="none",
                       ecolor=c_solid, elinewidth=0.75, capsize=1.6, zorder=4)
        ax_dp.barh(yi - bar_h / 2.0, d4[idx], height=bar_h, color=c_solid,
                   edgecolor=c_solid, linewidth=0.55, zorder=3)
        ax_dp.errorbar(d4[idx], yi - bar_h / 2.0, xerr=d4_sd[idx], fmt="none",
                       ecolor=fs.C_INK, elinewidth=0.75, capsize=1.6, zorder=4)

    ref_cx4 = cx4[0]
    for idx in (0, 3, 4, 5):
        ratio = cx4[idx] / ref_cx4
        col = methods[idx][2]
        x_txt = cx4[idx] + cx4_sd[idx] + 9.0
        lbl = "1.00$\\times$" if idx == 0 else f"{ratio:.2f}$\\times$"
        ax_cx.text(x_txt, y[idx] - bar_h / 2.0, lbl, color=col, fontsize=6.6,
                   ha="left", va="center", fontweight=("bold" if idx == 5 else "normal"))

    ax_cx.set_xlim(0, 445)
    ax_cx.set_xticks([0, 150, 300])
    ax_cx.set_xlabel("Heavy-Hex CNOTs", fontsize=8.0, labelpad=2.5)
    ax_cx.set_yticks(y)
    ax_cx.set_yticklabels([m[1] for m in methods], fontsize=6.8)
    ax_cx.set_ylim(-0.6, 5.65)

    ax_dp.set_xlim(0, 175)
    ax_dp.set_xticks([0, 75, 150])
    ax_dp.set_xlabel(r"2q depth $d_{2q}$", fontsize=8.0, labelpad=2.5)
    ax_dp.tick_params(axis="y", labelleft=False)

    h_m3 = Patch(facecolor=C_NEUTRAL_LIGHT, edgecolor=fs.C_INK, linewidth=0.7, label=r"$M=3$ ($n=30$)")
    h_m4 = Patch(facecolor=C_NEUTRAL, edgecolor=fs.C_INK, linewidth=0.55, label=r"$M=4$ ($n=12$)")
    fig.legend(
        handles=[h_m3, h_m4],
        loc="upper center", bbox_to_anchor=(0.61, 0.995),
        ncol=2, frameon=False, fontsize=7.0, columnspacing=1.2, handlelength=1.2,
    )

    out_path = fs.save_pdf(fig, "figS3b_heavyhex_m3_vs_m4")
    plt.close(fig)
    return out_path


def main() -> None:
    walsh_data = fs.load_run_json("walsh_encodings.json")
    nf_data = fs.load_run_json("noisefloor_barriers.json")
    qaoa_data = fs.load_run_json("qaoa_heavyhex.json")

    p_s1a = plot_figS1a_adaptive_mixed(walsh_data)
    p_s1b = plot_figS1b_monotone_cones(walsh_data)
    p_s2a = plot_figS2a_offset_gauge(nf_data)
    p_s2b = plot_figS2b_mucke_dwnf(nf_data)
    old_shrink = _mt.SHRINK_FACTOR
    _mt.SHRINK_FACTOR = 0.82
    try:
        p_s3a = plot_figS3a_zne_shot_sweep(qaoa_data)
    finally:
        _mt.SHRINK_FACTOR = old_shrink
    p_s3b = plot_figS3b_heavyhex_m3_vs_m4(qaoa_data)
    print(f"Generated {p_s1a}, {p_s1b}, {p_s2a}, {p_s2b}, {p_s3a}, {p_s3b}")


if __name__ == "__main__":
    main()
