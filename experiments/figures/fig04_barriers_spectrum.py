"""Figure 4: Binary-slack carry-bit barrier profile and Metropolis spectral-gap collapse (Sec. IV.B).

Produces two APS panels in `experiments/figures/out/` (each 86.0 x 64.0 mm):
  - `fig04a_barrier_profile.pdf`: Exact minimax escape path on the N = 13 weighted-budget
    landscape (M = 10 SKUs + 3 binary slack bits, B = 7) comparing full 13-bit Slack-QUBO
    against the projected 10-bit envelope min_y H(x, y) and penalty-free feasible moves.
  - `fig04b_spectral_gap_minima.pdf`: Exact Metropolis spectral gap gamma_Metro [SM Eq. (S12)]
    and local-minima count N_min for cardinality (M = 12, A = 5) and slack-budget (N = 13, B = 7).
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import matplotlib._mathtext as _mt
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

import style as fs  # noqa: E402

W_MM = 86.0
H_MM = 64.0


def plot_fig04a_barrier_profile(sb_data: dict[str, Any]) -> dict[str, Any]:
    """Panel (a): Exact N = 13 carry-bit minimax escape profile (Sec. IV.B)."""
    prof = sb_data["n13_carry_profile"]
    path13 = prof["path_13bit"]
    path10 = prof["path_10bit"]
    path_f = prof["path_penalty_free"]

    e13_norm = np.array([float(r["E_norm"]) for r in path13], dtype=float)
    e10_norm = np.array([float(r["E_norm"]) for r in path10], dtype=float)
    ef_norm = np.array([float(r["E_norm"]) for r in path_f], dtype=float)
    feas_flags_13 = [bool(r["feasible"]) for r in path13]
    barrier_13 = float(prof["barrier_13bit_norm"])

    fig = fs.make_fig(W_MM, H_MM)
    ax = fig.add_axes([0.165, 0.185, 0.800, 0.755])
    fs.style_ax(ax, faint_ygrid=True)

    s13 = np.arange(len(path13))
    s10 = np.arange(len(path10))
    sf = np.arange(len(path_f))

    # Shaded infeasible carry-bit barrier wall above the starting feasible local minimum.
    ax.fill_between(
        s13[:5],
        e13_norm[0],
        np.maximum(e13_norm[:5], e13_norm[0]),
        color=fs.C_CRIMSON_SOFT,
        alpha=0.85,
        zorder=1,
    )
    ax.axhline(e13_norm[0], color=fs.C_GREY_LIGHT, lw=0.65, ls=":", zorder=2)

    # Full 13-bit Slack-QUBO (filled triangle: feasible; open triangle: infeasible wall).
    ax.plot(s13, e13_norm, color=fs.C_CRIMSON, lw=1.35, ls="--", zorder=4)
    feas_idx = [i for i, fl in enumerate(feas_flags_13) if fl]
    infeas_idx = [i for i, fl in enumerate(feas_flags_13) if not fl]
    ax.scatter(
        s13[infeas_idx],
        e13_norm[infeas_idx],
        s=24,
        marker="^",
        facecolors="white",
        edgecolors=fs.C_CRIMSON,
        linewidths=0.90,
        zorder=6,
    )
    ax.scatter(
        s13[feas_idx],
        e13_norm[feas_idx],
        s=24,
        marker="^",
        facecolors=fs.C_CRIMSON,
        edgecolors="white",
        linewidths=0.45,
        zorder=7,
    )

    # Projected 10-bit envelope min_y H(x, y).
    ax.plot(
        s10,
        e10_norm,
        color=fs.C_OCHRE,
        lw=1.35,
        ls="-.",
        marker="s",
        markersize=4.1,
        mfc="white",
        mec=fs.C_OCHRE,
        mew=0.85,
        zorder=5,
    )

    # Penalty-free feasible 1-flip + 2-swap path.
    ax.plot(
        sf,
        ef_norm,
        color=fs.C_BLUE,
        lw=1.40,
        ls="-",
        marker="o",
        markersize=3.6,
        mfc=fs.C_BLUE,
        mec="white",
        mew=0.40,
        zorder=6,
    )

    ax.annotate(
        "",
        xy=(2.05, e13_norm[2]),
        xytext=(2.05, e13_norm[0]),
        arrowprops=dict(
            arrowstyle="<->,head_width=0.16,head_length=0.22",
            color=fs.C_CRIMSON,
            lw=0.85,
            shrinkA=1.0,
            shrinkB=1.0,
        ),
        zorder=7,
    )
    ax.text(
        2.20,
        0.5 * (e13_norm[0] + e13_norm[2]) + 0.15,
        rf"$\Delta E_{{\mathrm{{bar}}}}$" + "\n" + rf"$= {barrier_13:.2f}$",
        fontsize=7.3,
        color=fs.C_CRIMSON,
        ha="left",
        va="center",
        zorder=8,
    )

    ax.text(
        2.50,
        e13_norm[2] + 0.42,
        r"Carry wall ($y\!: 100\!\to\!000$)",
        fontsize=7.2,
        color=fs.C_CRIMSON,
        ha="center",
        va="bottom",
        zorder=8,
    )

    x_sw0, x_sw1, x_swm, x_lbl = 4.55, 5.20, 4.875, 5.35
    ax.plot([x_sw0, x_sw1], [8.65, 8.65], color=fs.C_CRIMSON, lw=1.35, ls="--", zorder=8)
    ax.scatter([x_swm], [8.65], s=18, marker="^", facecolors=fs.C_CRIMSON, edgecolors="white", linewidths=0.4, zorder=9)
    ax.text(x_lbl, 8.65, "Slack-QUBO (13-bit)", fontsize=7.1, color=fs.C_INK, ha="left", va="center", zorder=8)

    ax.plot([x_sw0, x_sw1], [7.55, 7.55], color=fs.C_OCHRE, lw=1.35, ls="-.", zorder=8)
    ax.scatter([x_swm], [7.55], s=18, marker="s", facecolors="white", edgecolors=fs.C_OCHRE, linewidths=0.8, zorder=9)
    ax.text(x_lbl, 7.55, "Projected (10-bit)", fontsize=7.1, color=fs.C_INK, ha="left", va="center", zorder=8)

    ax.plot([x_sw0, x_sw1], [6.45, 6.45], color=fs.C_BLUE, lw=1.40, ls="-", zorder=8)
    ax.scatter([x_swm], [6.45], s=16, marker="o", facecolors=fs.C_BLUE, edgecolors="white", linewidths=0.4, zorder=9)
    ax.text(x_lbl, 6.45, "Penalty-free", fontsize=7.1, color=fs.C_INK, ha="left", va="center", zorder=8)

    ax.scatter([x_swm], [5.35], s=18, marker="^", facecolors="white", edgecolors=fs.C_CRIMSON, linewidths=0.85, zorder=8)
    ax.text(x_lbl, 5.35, "Infeasible state", fontsize=7.0, color=fs.C_INK, ha="left", va="center", zorder=8)

    ax.annotate(
        "Local-min.\npocket",
        xy=(6.0, e13_norm[6] + 0.28),
        xytext=(6.05, 3.10),
        fontsize=6.9,
        color=fs.C_INK,
        ha="center",
        va="bottom",
        arrowprops=dict(
            arrowstyle="->,head_width=0.14,head_length=0.22",
            color=fs.C_INK,
            lw=0.65,
            shrinkA=1.5,
            shrinkB=2.5,
        ),
        zorder=8,
    )
    ax.text(8.05, 0.55, "GS", fontsize=7.1, color=fs.C_INK, ha="center", va="bottom", zorder=8)
    ax.annotate(
        r"$y^*\!: 100\!\to\!011$",
        xy=(0.55, 1.56),
        xytext=(0.02, 0.32),
        fontsize=6.8,
        color=fs.C_OCHRE,
        ha="left",
        va="center",
        arrowprops=dict(
            arrowstyle="->,head_width=0.13,head_length=0.20",
            color=fs.C_OCHRE,
            lw=0.65,
            shrinkA=1.5,
            shrinkB=2.0,
        ),
        zorder=8,
    )

    ax.set_xlim(-0.35, 8.55)
    ax.set_ylim(-0.55, 9.85)
    ax.set_xticks(range(0, 9, 2))
    ax.set_yticks([0, 2, 4, 6, 8])
    ax.set_xlabel("Minimax escape step", fontsize=8.4, labelpad=4.0)
    ax.set_ylabel(r"$(E(s)-E_{\mathrm{GS}})/\Delta E_{\mathrm{feas}}$", fontsize=8.4, labelpad=2.5)

    pdf_path = fs.save_pdf(fig, "fig04a_barrier_profile")
    plt.close(fig)
    return {
        "pdf": pdf_path.name,
        "bar13": barrier_13,
        "bar10": float(prof["barrier_10bit_norm"]),
        "bar_pf": float(prof["barrier_penalty_free_norm"]),
    }


def plot_fig04b_spectral_gap_minima(sb_data: dict[str, Any]) -> dict[str, Any]:
    """Panel (b): Exact Metropolis spectral gap gamma_Metro [SM Eq. (S12)] and local minima N_min."""
    s_card = sb_data["cardinality_m12_a5"]["methods"]
    s_slack = sb_data["slack_budget_n13_b7"]["methods"]

    rows = [
        # Cardinality regime (M = 12, A = 5).
        (8.2, "Penalty-free", s_card["penalty_free_swap"], fs.C_BLUE, fs.C_BLUE_LIGHT),
        (7.2, "AL-QUBO", s_card["al_qubo"], fs.C_INK, fs.C_GREY_LIGHT),
        (6.2, "Quad-Tight", s_card["quad_tight"], fs.C_OCHRE, fs.C_OCHRE_LIGHT),
        (5.2, r"Quad ($5C_{\min}$)", s_card["quad_inflated"], fs.C_CRIMSON, fs.C_CRIMSON_LIGHT),
        # 3-bit Slack budget regime (N = 13, B = 7).
        (3.4, "Penalty-free", s_slack["penalty_free_flip_swap"], fs.C_BLUE, fs.C_BLUE_LIGHT),
        (2.4, "AL-QUBO", s_slack["al_qubo"], fs.C_INK, fs.C_GREY_LIGHT),
        (1.4, "Slack (10-bit)", s_slack["slack_proj_10bit"], fs.C_OCHRE, fs.C_OCHRE_LIGHT),
        (0.4, "Slack (13-bit)", s_slack["slack_full_13bit"], fs.C_CRIMSON, fs.C_CRIMSON_LIGHT),
    ]

    x_qt = float(s_card["quad_tight"]["spectral_gap_metropolis"]["mean"])
    x_qi = float(s_card["quad_inflated"]["spectral_gap_metropolis"]["mean"])
    x_s10 = float(s_slack["slack_proj_10bit"]["spectral_gap_metropolis"]["mean"])
    x_s13 = float(s_slack["slack_full_13bit"]["spectral_gap_metropolis"]["mean"])
    ratio_card = x_qt / x_qi
    ratio_slack = x_s10 / x_s13
    ratio_nmin_slack = (
        float(s_slack["slack_full_13bit"]["n_local_minima"]["mean"])
        / float(s_slack["slack_proj_10bit"]["n_local_minima"]["mean"])
    )

    fig = fs.make_fig(W_MM, H_MM)
    ax_gap = fig.add_axes([0.260, 0.185, 0.480, 0.745])
    ax_min = fig.add_axes([0.760, 0.185, 0.210, 0.745], sharey=ax_gap)

    fs.style_ax(ax_gap, faint_xgrid=True)
    fs.style_ax(ax_min, faint_xgrid=False)
    ax_min.spines["left"].set_color(fs.C_GREY_LIGHT)
    ax_min.spines["left"].set_linewidth(0.55)
    ax_min.tick_params(axis="y", left=False, labelleft=False)

    for ax_i in (ax_gap, ax_min):
        ax_i.axhline(4.35, color=fs.C_GREY_LIGHT, lw=0.75, ls="--", zorder=1)

    for y, _, rec, col, col_light in rows:
        gm = rec["spectral_gap_metropolis"]
        g_min = float(gm["min"])
        g_max = float(gm["max"])
        g_med = float(gm["median"])
        g_mean = float(gm["mean"])

        ax_gap.plot([g_min, g_max], [y, y], color=col, lw=1.45, solid_capstyle="round", zorder=3)
        ax_gap.plot([g_min, g_min], [y - 0.16, y + 0.16], color=col, lw=0.85, zorder=3)
        ax_gap.plot([g_max, g_max], [y - 0.16, y + 0.16], color=col, lw=0.85, zorder=3)
        ax_gap.plot([g_med, g_med], [y - 0.27, y + 0.27], color=fs.C_INK, lw=1.45, zorder=5)
        ax_gap.scatter(
            [g_mean],
            [y],
            s=22,
            marker="D",
            facecolors=col,
            edgecolors=fs.C_INK,
            linewidths=0.65,
            zorder=6,
        )

        nmin = float(rec["n_local_minima"]["mean"])
        ax_min.barh(
            y,
            nmin - 0.55,
            left=0.55,
            height=0.52,
            color=col_light,
            edgecolor=col,
            linewidth=0.75,
            zorder=3,
        )
        txt_nmin = f"{nmin:.1f}" if nmin < 10.0 else f"{nmin:.0f}"
        ax_min.text(
            nmin * 1.25,
            y,
            txt_nmin,
            fontsize=6.7,
            color=fs.C_INK,
            ha="left",
            va="center",
            zorder=5,
        )

    ax_gap.text(1.5e-12, 8.88, r"Cardinality ($M\!=\!12,\,A\!=\!5$)", fontsize=7.0, color=fs.C_INK, ha="left", va="center")
    ax_gap.text(1.5e-12, 4.00, r"Slack budget ($N\!=\!13,\,B\!=\!7$)", fontsize=7.0, color=fs.C_INK, ha="left", va="center")

    y_br1 = 5.70
    ax_gap.annotate(
        "",
        xy=(x_qi, y_br1),
        xytext=(x_qt, y_br1),
        arrowprops=dict(
            arrowstyle="->,head_width=0.14,head_length=0.22",
            color=fs.C_CRIMSON,
            lw=0.85,
            shrinkA=1.0,
            shrinkB=1.0,
        ),
        zorder=7,
    )
    ax_gap.text(
        np.sqrt(x_qi * x_qt),
        y_br1 + 0.14,
        r"$6.23\times 10^6$" + "\u00d7",
        fontsize=7.0,
        color=fs.C_CRIMSON,
        ha="center",
        va="bottom",
        zorder=8,
    )

    y_br2 = 0.90
    ax_gap.annotate(
        "",
        xy=(x_s13, y_br2),
        xytext=(x_s10, y_br2),
        arrowprops=dict(
            arrowstyle="->,head_width=0.14,head_length=0.22",
            color=fs.C_CRIMSON,
            lw=0.85,
            shrinkA=1.0,
            shrinkB=1.0,
        ),
        zorder=7,
    )
    ax_gap.text(
        np.sqrt(x_s13 * x_s10),
        y_br2 + 0.14,
        "66,807\u00d7",
        fontsize=7.0,
        color=fs.C_CRIMSON,
        ha="center",
        va="bottom",
        zorder=8,
    )

    ax_min.text(16.5, 0.40, "9.75\u00d7", fontsize=6.7, color=fs.C_CRIMSON, ha="center", va="center", zorder=7)

    ax_gap.plot([5.0e-12, 5.0e-12], [7.05, 7.45], color=fs.C_INK, lw=1.45, zorder=6)
    ax_gap.text(1.3e-11, 7.25, "Med.", fontsize=6.7, color=fs.C_INK, ha="left", va="center")
    ax_gap.scatter([5.0e-12], [6.25], s=18, marker="D", facecolors=fs.C_GREY, edgecolors=fs.C_INK, linewidths=0.65, zorder=6)
    ax_gap.text(1.3e-11, 6.25, "Mean", fontsize=6.7, color=fs.C_INK, ha="left", va="center")

    ax_gap.set_xscale("log")
    ax_gap.set_xlim(1.0e-12, 4.5e-1)
    ax_gap.set_ylim(-0.35, 9.35)
    ax_gap.set_xticks([1e-12, 1e-9, 1e-6, 1e-3, 1e-1])
    ax_gap.xaxis.set_minor_locator(mticker.LogLocator(base=10.0, subs=(), numticks=12))
    ax_gap.xaxis.set_minor_formatter(mticker.NullFormatter())

    ax_gap.set_yticks([r[0] for r in rows])
    ax_gap.set_yticklabels([r[1] for r in rows], fontsize=7.2)
    ax_gap.set_xlabel(r"Spectral gap $\gamma_{\mathrm{Metro}}$", fontsize=8.4, labelpad=4.0)

    ax_min.set_xscale("log")
    ax_min.set_xlim(0.55, 6.5e3)
    ax_min.set_xticks([1, 10, 100])
    ax_min.set_xticklabels(["1", "10", r"$10^2$"])
    ax_min.xaxis.set_minor_formatter(mticker.NullFormatter())
    ax_min.set_xlabel(r"Minima $N_{\min}$", fontsize=8.4, labelpad=4.0)

    pdf_path = fs.save_pdf(fig, "fig04b_spectral_gap_minima")
    plt.close(fig)
    return {
        "pdf": pdf_path.name,
        "ratio_card": ratio_card,
        "ratio_slack": ratio_slack,
        "ratio_nmin_slack": ratio_nmin_slack,
    }


def main() -> None:
    orig_shrink = _mt.SHRINK_FACTOR
    _mt.SHRINK_FACTOR = 0.775
    try:
        data = fs.load_run_json("noisefloor_barriers.json")
        sb_data = data["spectral_barriers"]
        ma = plot_fig04a_barrier_profile(sb_data)
        mb = plot_fig04b_spectral_gap_minima(sb_data)
    finally:
        _mt.SHRINK_FACTOR = orig_shrink
    print(f"Saved: {ma['pdf']} (bar13={ma['bar13']:.2f}, bar10={ma['bar10']:.2f}, barPF={ma['bar_pf']:.2f})")
    print(
        f"Saved: {mb['pdf']} (card_drop={mb['ratio_card']:.3e}x, "
        f"slack_drop={mb['ratio_slack']:.1f}x, slack_nmin={mb['ratio_nmin_slack']:.2f}x)"
    )


if __name__ == "__main__":
    main()
