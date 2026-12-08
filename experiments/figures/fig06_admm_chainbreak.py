"""Reproduce Fig. 6: two-block ADMM tournament and hardware chain-break illusion
(Sec. V, Eq. (9), Table II).

Outputs in experiments/figures/out/:
  - fig06a_admm_tournament.pdf (86.0 x 68.0 mm): equal-wall-clock (t = 2.0 s,
    L = 20, n = 100) constrained pricing tournament comparing gap_feas and
    gap_pen100 (mean +/- std) alongside unquantized CPU controls.
  - fig06b_chainbreak_illusion.pdf (86.0 x 68.0 mm): Pegasus P16 and Zephyr Z15
    chain-strength sweep (M = 60, m = 5, n = 10, L = 20) contrasting majority-vote
    and energy-minimization decoding across alpha_F in [0.50, 2.00].
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib._mathtext as _mt
import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

import style as fs  # noqa: E402

C_SLATE_MUTED = "#837B99"


def plot_fig06a_admm_tournament(admm_data: dict) -> dict:
    methods = admm_data["tournament_2s_n100"]["methods"]

    ising_specs = [
        ("admm_2block", "Two-block ADMM", fs.C_BLUE, fs.C_BLUE),
        ("al_qubo", "AL-QUBO", fs.C_CRIMSON, fs.C_CRIMSON),
        ("unbal_qubo", "Unbal-QUBO", fs.C_SLATE, fs.C_SLATE),
        ("slack_qubo", "Slack-QUBO", C_SLATE_MUTED, fs.C_SLATE),
    ]
    cpu_specs = [
        ("swap_sa", "Swap-SA (CPU)", fs.C_INK, fs.C_INK),
        ("tabu", "Tabu (CPU)", fs.C_INK, fs.C_INK),
    ]

    y_ising = [5.35, 4.35, 3.35, 2.35]
    y_div = 1.68
    y_cpu = [0.95, 0.05]

    fig = fs.make_fig(86.0, 68.0)
    ax = fig.add_axes([0.30, 0.145, 0.54, 0.745])
    fs.style_ax(ax, faint_xgrid=True)

    ax.set_xlim(-3.0, 102.0)
    ax.set_xticks([0, 25, 50, 75, 100])
    ax.set_ylim(-0.55, 6.02)

    all_y = y_ising + y_cpu
    all_labels = [s[1] for s in ising_specs] + [s[1] for s in cpu_specs]
    ax.set_yticks(all_y)
    ax.set_yticklabels(all_labels, fontsize=7.2, color=fs.C_INK)
    ax.tick_params(axis="y", length=0, pad=4.0)
    ax.spines["left"].set_visible(False)
    ax.axvline(0.0, color=fs.C_GREY_LIGHT, lw=0.7, zorder=1)

    rows_summary: list[dict] = []

    def _draw_row(
        key: str,
        label: str,
        color: str,
        edge_color: str,
        y: float,
        is_cpu: bool = False,
    ) -> None:
        d = methods[key]
        feas_pct = 100.0 * float(d["feas_rate"])
        g_feas = float(d["feas_only_pct"]["mean"])
        g_pen = float(d["pen100_pct"]["mean"])
        g_pen_std = float(d["pen100_pct"]["std"])
        lo = max(0.0, g_pen - g_pen_std)
        hi = min(100.0, g_pen + g_pen_std)

        ax.axhline(y, color=fs.C_GREY_FAINT, lw=0.45, zorder=0)

        ax.plot([lo, hi], [y, y], color=color, lw=1.0, alpha=0.50, solid_capstyle="butt", zorder=2)
        ax.plot([lo, lo], [y - 0.11, y + 0.11], color=color, lw=0.85, alpha=0.60, zorder=2)
        ax.plot([hi, hi], [y - 0.11, y + 0.11], color=color, lw=0.85, alpha=0.60, zorder=2)

        if abs(g_pen - g_feas) > 0.25:
            ax.plot([g_feas, g_pen], [y, y], color=color, lw=1.85, solid_capstyle="butt", zorder=3)
            ax.scatter(
                [g_feas], [y],
                s=22, marker="o", facecolors="white", edgecolors=edge_color, linewidths=1.1, zorder=4,
            )
            ax.scatter(
                [g_pen], [y],
                s=25, marker="s", facecolors=color, edgecolors=edge_color, linewidths=0.85, zorder=5,
            )
        else:
            ax.scatter(
                [g_pen], [y],
                s=26, marker="s", facecolors=color, edgecolors=edge_color, linewidths=0.75, zorder=5,
            )

        if is_cpu:
            ax.text(
                hi + 3.0, y, f"{g_pen:.2f}%",
                color=fs.C_INK, fontsize=7.0, ha="left", va="center",
            )
        elif key == "admm_2block":
            ax.text(
                hi + 3.0, y, f"{g_pen:.2f}%",
                color=color, fontsize=7.1, fontweight="bold", ha="left", va="center",
            )
        else:
            ax.text(
                g_pen, y + 0.22, f"{g_pen:.1f}%",
                color=edge_color, fontsize=7.0, ha="center", va="bottom",
            )

        _, y_disp = ax.transData.transform((0.0, y))
        _, y_fig = fig.transFigure.inverted().transform((0.0, y_disp))
        fig.text(
            0.965, y_fig, f"{feas_pct:.0f}%",
            color=fs.C_INK, fontsize=7.1, ha="right", va="center",
        )

        rows_summary.append({
            "key": key,
            "label": label,
            "feas_pct": round(feas_pct, 1),
            "gap_pen100_mean_pct": round(g_pen, 2),
        })

    for (key, lbl, col, ecol), y in zip(ising_specs, y_ising):
        _draw_row(key, lbl, col, ecol, y, is_cpu=False)

    ax.axhline(y_div, color=fs.C_GREY, lw=0.75, ls="--", zorder=2)
    ax.text(
        99.5, y_div - 0.14, "Unquantized CPU controls",
        color=fs.C_GREY, fontsize=6.7, style="italic", ha="right", va="top",
    )

    for (key, lbl, col, ecol), y in zip(cpu_specs, y_cpu):
        _draw_row(key, lbl, col, ecol, y, is_cpu=True)

    admm_gap = float(methods["admm_2block"]["pen100_pct"]["mean"])
    al_gap = float(methods["al_qubo"]["pen100_pct"]["mean"])
    ratio_al = al_gap / admm_gap
    ax.text(
        99.5, y_ising[0], f"{ratio_al:.1f}\u00d7 vs. AL-QUBO",
        color=fs.C_BLUE, fontsize=6.9, ha="right", va="center",
    )

    fig.text(
        0.965, 0.920, "Feas.",
        color=fs.C_INK, fontsize=7.3, fontweight="bold", ha="right", va="center",
    )

    leg_handles = [
        Line2D([0], [0], color="none", marker="o", ms=4.2, mfc="white", mec=fs.C_INK, mew=1.05,
               label="Feasible gap"),
        Line2D([0], [0], color=fs.C_INK, lw=1.05, marker="s", ms=4.1, mfc=fs.C_INK, mec=fs.C_INK,
               label=r"Penalized gap ($\pm$std)"),
    ]
    fig.legend(
        handles=leg_handles,
        loc="upper left",
        bbox_to_anchor=(0.155, 0.965),
        ncol=2,
        fontsize=7.2,
        frameon=False,
        handlelength=1.15,
        handletextpad=0.35,
        columnspacing=0.80,
    )

    ax.set_xlabel("Optimality gap (%)", fontsize=8.2, labelpad=3.2)

    out_path = fs.save_pdf(fig, "fig06a_admm_tournament")
    plt.close(fig)
    return {"path": str(out_path), "n_rows": len(rows_summary)}


def plot_fig06b_chainbreak_illusion(admm_data: dict) -> dict:
    sweep = admm_data["chain_break_decoder_sweep"]
    alphas = [float(a) for a in sweep["alphas"]]
    akeys = [f"a{a:.2f}" for a in alphas]

    def _gap_series(topo: str, method: str, decoder: str) -> list[float]:
        by_a = sweep[topo][method]["by_alpha"]
        return [float(by_a[ak][decoder]["pen100_pct_mean"]) for ak in akeys]

    def _cbf_series(topo: str, method: str) -> list[float]:
        by_a = sweep[topo][method]["by_alpha"]
        return [float(by_a[ak]["cbf_pct"]) for ak in akeys]

    al_mv_p16 = _gap_series("P16", "al_qubo", "majority_vote")
    al_mv_z15 = _gap_series("Z15", "al_qubo", "majority_vote")
    al_me_p16 = _gap_series("P16", "al_qubo", "energy_decode")
    al_me_z15 = _gap_series("Z15", "al_qubo", "energy_decode")
    ad_mv_p16 = _gap_series("P16", "admm_2block", "majority_vote")
    ad_mv_z15 = _gap_series("Z15", "admm_2block", "majority_vote")

    cb_al_p16 = _cbf_series("P16", "al_qubo")
    cb_al_z15 = _cbf_series("Z15", "al_qubo")
    cb_ad_p16 = _cbf_series("P16", "admm_2block")
    cb_ad_z15 = _cbf_series("Z15", "admm_2block")

    deg_p16 = al_me_p16[-1] / al_me_p16[0]
    deg_z15 = al_me_z15[-1] / al_me_z15[0]

    fig = fs.make_fig(86.0, 68.0)
    gs = gridspec.GridSpec(
        2, 1,
        figure=fig,
        height_ratios=[38.0, 26.0],
        left=0.165,
        right=0.965,
        top=0.955,
        bottom=0.135,
        hspace=0.13,
    )
    ax_top = fig.add_subplot(gs[0])
    ax_bot = fig.add_subplot(gs[1], sharex=ax_top)

    # Shaded alpha_F <= 1.0 weak-chain regime where energy decoding masks hardware failures.
    for ax in (ax_top, ax_bot):
        ax.axvspan(0.40, 1.00, color=fs.C_OCHRE_SOFT, alpha=0.90, zorder=0)
        ax.axvline(1.00, color=fs.C_OCHRE, lw=0.65, ls=":", alpha=0.55, zorder=1)

    fs.style_ax(ax_top, faint_ygrid=True)

    ax_top.plot(
        alphas, ad_mv_p16, color=fs.C_BLUE, lw=1.05, ls="-",
        marker="o", ms=3.3, mfc=fs.C_BLUE, mec=fs.C_BLUE, alpha=0.62, zorder=2,
    )
    ax_top.plot(
        alphas, ad_mv_z15, color=fs.C_BLUE, lw=0.95, ls="-.",
        marker="o", ms=3.3, mfc="white", mec=fs.C_BLUE, mew=0.80, alpha=0.62, zorder=2,
    )

    ax_top.plot(
        alphas, al_mv_p16, color=fs.C_CRIMSON, lw=1.25, ls="--",
        marker="v", ms=3.7, mfc=fs.C_CRIMSON, mec=fs.C_CRIMSON, zorder=4,
    )
    ax_top.plot(
        alphas, al_mv_z15, color=fs.C_CRIMSON, lw=1.0, ls=":",
        marker="v", ms=3.7, mfc="white", mec=fs.C_CRIMSON, mew=0.8, zorder=4,
    )

    ax_top.plot(
        alphas, al_me_p16, color=fs.C_CRIMSON, lw=1.65, ls="-",
        marker="^", ms=4.0, mfc=fs.C_CRIMSON, mec=fs.C_CRIMSON, zorder=6,
    )
    ax_top.plot(
        alphas, al_me_z15, color=fs.C_CRIMSON, lw=1.25, ls="-.",
        marker="^", ms=4.0, mfc="white", mec=fs.C_CRIMSON, mew=0.85, zorder=5,
    )

    ax_top.text(1.34, 61.5, "AL-QUBO (MV)", color=fs.C_CRIMSON, fontsize=7.0, ha="center", va="bottom")
    ax_top.text(0.52, 29.0, "ADMM (1-shot)", color=fs.C_BLUE, fontsize=7.0, ha="left", va="center")

    ax_top.text(
        1.56, 12.2,
        f"AL-QUBO (ME): {deg_p16:.2f}\u2013{deg_z15:.2f}\u00d7",
        color=fs.C_CRIMSON, fontsize=6.9, fontweight="bold", ha="center", va="bottom",
    )
    ax_top.text(
        1.56, 3.2,
        rf"{al_me_p16[0]:.1f}$\to${al_me_p16[-1]:.1f}% / {al_me_z15[0]:.1f}$\to${al_me_z15[-1]:.1f}%",
        color=fs.C_INK, fontsize=6.6, ha="center", va="bottom",
    )

    ax_top.set_ylim(0.0, 72.5)
    ax_top.set_yticks([0, 20, 40, 60])
    ax_top.set_ylabel(r"$\mathrm{gap}_{\mathrm{pen100}}$ (%)", fontsize=8.2, labelpad=2.5)
    ax_top.tick_params(labelbottom=False)

    fs.style_ax(ax_bot, faint_ygrid=True)

    ax_bot.plot(
        alphas, cb_al_p16, color=fs.C_CRIMSON, lw=1.45, ls="--",
        marker="v", ms=3.7, mfc=fs.C_CRIMSON, mec=fs.C_CRIMSON, zorder=5,
    )
    ax_bot.plot(
        alphas, cb_al_z15, color=fs.C_CRIMSON, lw=1.1, ls=":",
        marker="v", ms=3.7, mfc="white", mec=fs.C_CRIMSON, mew=0.85, zorder=4,
    )
    ax_bot.plot(
        alphas, cb_ad_p16, color=fs.C_BLUE, lw=1.45, ls="-",
        marker="o", ms=3.6, mfc=fs.C_BLUE, mec=fs.C_BLUE, zorder=6,
    )
    ax_bot.plot(
        alphas, cb_ad_z15, color=fs.C_BLUE, lw=1.05, ls="-.",
        marker="o", ms=3.6, mfc="white", mec=fs.C_BLUE, mew=0.85, zorder=5,
    )

    ax_bot.text(
        0.58, 72.5,
        f"{cb_al_p16[0]:.1f}% / {cb_al_z15[0]:.1f}%",
        color=fs.C_CRIMSON, fontsize=6.9, ha="left", va="bottom",
    )
    ax_bot.text(
        0.73, 41.5,
        "CPU-decoder",
        color=fs.C_INK, fontsize=6.9, style="italic", ha="center", va="center",
    )
    ax_bot.text(
        0.73, 27.5,
        "illusion",
        color=fs.C_INK, fontsize=6.9, style="italic", ha="center", va="center",
    )
    ax_bot.text(
        1.03, 16.5,
        "ADMM:",
        color=fs.C_BLUE, fontsize=6.9, fontweight="bold", ha="left", va="bottom",
    )
    ax_bot.text(
        1.03, 3.6,
        f"{cb_ad_p16[0]:.2f}% \u2192 \u22640.013%",
        color=fs.C_BLUE, fontsize=6.7, ha="left", va="bottom",
    )

    topo_handles = [
        Line2D([0], [0], color=fs.C_INK, lw=0.0, marker="o", ms=3.5, mfc=fs.C_INK, mec=fs.C_INK, label=r"$P_{16}$"),
        Line2D([0], [0], color=fs.C_INK, lw=0.0, marker="o", ms=3.5, mfc="white", mec=fs.C_INK, mew=0.8, label=r"$Z_{15}$"),
    ]
    ax_bot.legend(
        handles=topo_handles,
        loc="upper right",
        fontsize=7.0,
        frameon=False,
        handletextpad=0.25,
        borderaxespad=0.20,
        labelspacing=0.35,
    )

    ax_bot.set_xlim(0.42, 2.08)
    ax_bot.set_xticks(alphas)
    ax_bot.set_xticklabels(["0.50", "0.75", "1.00", "1.50", "2.00"])
    ax_bot.set_ylim(-6.0, 88.0)
    ax_bot.set_yticks([0, 25, 50, 75])
    ax_bot.set_xlabel(r"Chain-strength factor $\alpha_F$", fontsize=8.2, labelpad=3.0)
    ax_bot.set_ylabel(r"$f_{\mathrm{cb}}$ (%)", fontsize=8.2, labelpad=2.5)

    out_path = fs.save_pdf(fig, "fig06b_chainbreak_illusion")
    plt.close(fig)
    return {"path": str(out_path), "deg_p16": round(deg_p16, 3), "deg_z15": round(deg_z15, 3)}


def main() -> None:
    admm_data = fs.load_run_json("admm_embedding.json")
    orig_shrink = _mt.SHRINK_FACTOR
    _mt.SHRINK_FACTOR = 0.795
    try:
        res_a = plot_fig06a_admm_tournament(admm_data)
        res_b = plot_fig06b_chainbreak_illusion(admm_data)
    finally:
        _mt.SHRINK_FACTOR = orig_shrink
    print(f"Generated {res_a['path']} ({res_a['n_rows']} methods)")
    print(f"Generated {res_b['path']} (ME degradation P16={res_b['deg_p16']:.2f}x, Z15={res_b['deg_z15']:.2f}x)")


if __name__ == "__main__":
    main()
