"""Reproduce Fig. 9: strictly fractional-LP warm-start benchmark and counterdiabatic
gate-noise crossover (Sec. VI.C, Table S4).

Outputs in experiments/figures/out/:
  - fig09a_fractional_lp.pdf (86.0 x 58.0 mm): strictly fractional-LP noiseless
    statevector benchmark (M = 4, K = 4, p = 2, 0% LP integrality, n = 15) comparing
    uAR (mean +/- std and min-max), hit_64 (%), and median TTS_99 across QAOA ansatze
    and classical LP-rounding baselines.
  - fig09b_dc_crossover.pdf (86.0 x 46.0 mm): two-qubit depolarizing noise crossover
    (M = 3, K = 4, p = 2, n = 15) across bilinear and nonadditive Potts suites where
    1q counterdiabatic QAOA (60 CX) overtakes 2q counterdiabatic QAOA (120 CX).
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

import style as fs  # noqa: E402

C_NEUTRAL_DARK = "#4E545A"


def _find_crossing(xs: list[float], y1: list[float], y2: list[float]) -> tuple[float, float] | None:
    """Linearly interpolate the noise threshold where y1 overtakes y2."""
    for i in range(len(xs) - 1):
        d0 = y1[i] - y2[i]
        d1 = y1[i + 1] - y2[i + 1]
        if d0 * d1 <= 0.0 and d0 != d1:
            t = abs(d0) / (abs(d0) + abs(d1))
            xc = xs[i] + t * (xs[i + 1] - xs[i])
            yc = y1[i] + t * (y1[i + 1] - y1[i])
            return xc, yc
    return None


def plot_fig09a_fractional_lp(qaoa_data: dict[str, Any]) -> Path:
    sbm = qaoa_data["fractional_lp_m4_n15"]["summary_by_method"]

    qaoa_specs = [
        ("2-spin-DC-2q_p2", "Two-spin DC-2q", fs.C_CRIMSON, "^", True),
        ("2-spin-DC-1q_p2", "Two-spin DC-1q", fs.C_OCHRE, "s", True),
        ("2-spin-WS-LP_p2", r"WS-LP ($p{=}2$)", fs.C_BLUE, "o", True),
        ("2-spin-X_p2", r"Two-spin $X$", C_NEUTRAL_DARK, "o", False),
    ]
    cls_specs = [
        ("LP-argmax", "LP-argmax", fs.C_INK, "D", True),
        ("LP-RR-cat", "LP-RR (cat.)", fs.C_GREY, "o", True),
        ("LP-RR-eps", r"LP-RR ($\varepsilon$)", fs.C_GREY, "s", False),
        ("Unif-Rand", "Unif-Rand", fs.C_GREY, "v", False),
    ]

    y_qaoa = [7.65, 6.72, 5.79, 4.86]
    y_div = 4.20
    y_cls = [3.10, 2.17, 1.24, 0.31]

    fig = fs.make_fig(86.0, 58.0)
    ax = fig.add_axes([0.275, 0.165, 0.465, 0.725])
    fs.style_ax(ax, faint_xgrid=True)

    ax.set_xlim(0.0, 1.04)
    ax.set_xticks([0.0, 0.25, 0.50, 0.75, 1.00])
    ax.set_xticklabels(["0.0", "0.25", "0.50", "0.75", "1.0"])
    ax.set_ylim(-0.25, 8.20)

    all_y = y_qaoa + y_cls
    all_labels = [s[1] for s in qaoa_specs] + [s[1] for s in cls_specs]
    ax.set_yticks(all_y)
    ax.set_yticklabels(all_labels, fontsize=7.1, color=fs.C_INK)
    ax.tick_params(axis="y", length=0, pad=3.5)
    ax.spines["left"].set_visible(False)
    ax.axvline(0.0, color=fs.C_GREY_LIGHT, lw=0.7, zorder=1)

    def _draw_row(key: str, color: str, marker: str, filled: bool, y: float) -> None:
        d = sbm[key]
        u = d["uncond_AR"]
        mean = float(u["mean"])
        std = float(u["std"])
        vmin = float(u["min"])
        vmax = float(u["max"])
        hit64 = 100.0 * float(d["hit_opt_S64"]["mean"])
        tts_med = float(d["tts_99_finite"]["median"])

        ax.axhline(y, color=fs.C_GREY_FAINT, lw=0.45, zorder=0)
        ax.plot([vmin, vmax], [y, y], color=color, lw=0.75, alpha=0.45, solid_capstyle="round", zorder=2)

        s_lo = max(0.0, mean - std)
        s_hi = min(1.0, mean + std)
        ax.plot([s_lo, s_hi], [y, y], color=color, lw=2.0, alpha=0.80, solid_capstyle="butt", zorder=3)

        mfc = color if filled else "white"
        mew = 0.75 if filled else 1.0
        ms = 24 if marker != "D" else 23
        ax.scatter(
            [mean], [y],
            s=ms, marker=marker, facecolors=mfc, edgecolors=color, linewidths=mew, zorder=5,
        )

        _, y_disp = ax.transData.transform((0.0, y))
        _, y_fig = fig.transFigure.inverted().transform((0.0, y_disp))

        is_wslp = key == "2-spin-WS-LP_p2"
        hit_col = fs.C_BLUE if is_wslp else fs.C_INK
        hit_fw = "bold" if is_wslp else "normal"

        fig.text(
            0.865, y_fig, f"{hit64:.1f}%",
            color=hit_col, fontsize=7.0, fontweight=hit_fw, ha="right", va="center",
        )
        fig.text(
            0.975, y_fig, f"{int(round(tts_med))}",
            color=fs.C_INK, fontsize=7.0, ha="right", va="center",
        )

        if key == "LP-argmax":
            ax.text(
                vmin - 0.03, y, f"{mean:.3f}",
                color=fs.C_INK, fontsize=6.7, ha="right", va="center",
            )

    for (key, _, col, mk, fl), y in zip(qaoa_specs, y_qaoa):
        _draw_row(key, col, mk, fl, y)

    ax.axhline(y_div, color=fs.C_GREY, lw=0.70, ls="--", zorder=2)
    ax.text(
        0.02, y_div - 0.14, "Classical baselines",
        color=fs.C_GREY, fontsize=6.6, style="italic", ha="left", va="top",
    )

    for (key, _, col, mk, fl), y in zip(cls_specs, y_cls):
        _draw_row(key, col, mk, fl, y)

    fig.text(0.865, 0.922, r"$\mathrm{hit}_{64}$", color=fs.C_INK, fontsize=7.3, ha="right", va="center")
    fig.text(0.975, 0.922, r"$\mathrm{TTS}_{99}$", color=fs.C_INK, fontsize=7.3, ha="right", va="center")

    key_handles = [
        Line2D([0], [0], color=fs.C_INK, lw=2.0, marker="o", ms=3.5, mfc=fs.C_INK, mec=fs.C_INK,
               label=r"mean $\pm$ std"),
        Line2D([0], [0], color=fs.C_INK, lw=0.8, alpha=0.55, label="min\u2013max"),
    ]
    fig.legend(
        handles=key_handles,
        loc="upper left",
        bbox_to_anchor=(0.255, 0.985),
        ncol=2,
        fontsize=6.9,
        frameon=False,
        handlelength=1.25,
        handletextpad=0.35,
        columnspacing=0.85,
    )

    ax.set_xlabel(r"Unconditional approximation ratio $\mathrm{uAR}$", fontsize=7.8, labelpad=3.0)

    out_path = fs.save_pdf(fig, "fig09a_fractional_lp")
    plt.close(fig)
    return out_path


def plot_fig09b_dc_crossover(qaoa_data: dict[str, Any]) -> Path:
    dc = qaoa_data["dc_noise_crossover_m3_k4_p2"]
    p_strs = ["0", "0.0005", "0.001", "0.002", "0.005"]
    p_milli = [1e3 * float(p) for p in p_strs]

    def _curve(suite: str, method: str) -> list[float]:
        ns = dc[suite][method]
        return [float(ns[p]["uncond_AR"]["mean"]) for p in p_strs]

    bi_ws = _curve("bilinear", "2-spin-WS-LP")
    bi_d1 = _curve("bilinear", "2-spin-DC-1q")
    bi_d2 = _curve("bilinear", "2-spin-DC-2q")

    po_ws = _curve("potts", "2-spin-WS-LP")
    po_d1 = _curve("potts", "2-spin-DC-1q")
    po_d2 = _curve("potts", "2-spin-DC-2q")

    cross_bi = _find_crossing(p_milli, bi_d1, bi_d2)
    cross_po = _find_crossing(p_milli, po_d1, po_d2)

    fig = fs.make_fig(86.0, 46.0)
    ax = fig.add_axes([0.165, 0.215, 0.800, 0.655])
    fs.style_ax(ax, faint_ygrid=True)

    # Bilinear suite (solid lines, filled markers).
    ax.plot(
        p_milli, bi_ws, color=fs.C_BLUE, lw=1.35, ls="-",
        marker="o", ms=3.5, mfc=fs.C_BLUE, mec=fs.C_BLUE, zorder=4,
    )
    ax.plot(
        p_milli, bi_d1, color=fs.C_OCHRE, lw=1.45, ls="-",
        marker="s", ms=3.5, mfc=fs.C_OCHRE, mec=fs.C_OCHRE, zorder=5,
    )
    ax.plot(
        p_milli, bi_d2, color=fs.C_CRIMSON, lw=1.45, ls="-",
        marker="^", ms=3.8, mfc=fs.C_CRIMSON, mec=fs.C_CRIMSON, zorder=5,
    )

    # Nonadditive Potts suite (dashed lines, open markers).
    ax.plot(
        p_milli, po_ws, color=fs.C_BLUE, lw=1.15, ls="--",
        marker="o", ms=3.5, mfc="white", mec=fs.C_BLUE, mew=0.85, zorder=4,
    )
    ax.plot(
        p_milli, po_d1, color=fs.C_OCHRE, lw=1.25, ls="--",
        marker="s", ms=3.5, mfc="white", mec=fs.C_OCHRE, mew=0.85, zorder=5,
    )
    ax.plot(
        p_milli, po_d2, color=fs.C_CRIMSON, lw=1.25, ls="--",
        marker="^", ms=3.8, mfc="white", mec=fs.C_CRIMSON, mew=0.85, zorder=5,
    )

    if cross_bi is not None:
        xc_b, yc_b = cross_bi
        ax.scatter([xc_b], [yc_b], s=42, facecolors="none", edgecolors=fs.C_INK, linewidths=0.85, zorder=7)
    if cross_po is not None:
        xc_p, yc_p = cross_po
        ax.scatter([xc_p], [yc_p], s=42, facecolors="none", edgecolors=fs.C_INK, linewidths=0.85, zorder=7)
        ax.annotate(
            "DC-1q overtakes DC-2q",
            xy=(xc_p, yc_p - 0.011),
            xytext=(3.05, 0.706),
            color=fs.C_INK,
            fontsize=6.9,
            style="italic",
            ha="center",
            va="bottom",
            arrowprops=dict(arrowstyle="-", color=fs.C_INK, lw=0.6, shrinkA=1, shrinkB=2),
        )

    x_lbl = 5.13
    ax.text(x_lbl, bi_ws[-1] + 0.004, f"{bi_ws[-1]:.3f}", color=fs.C_BLUE, fontsize=7.1, ha="left", va="center")
    ax.text(x_lbl, bi_d1[-1] + 0.003, f"{bi_d1[-1]:.3f}", color=fs.C_OCHRE, fontsize=7.1, fontweight="bold", ha="left", va="center")
    ax.text(x_lbl, bi_d2[-1] - 0.001, f"{bi_d2[-1]:.3f}", color=fs.C_CRIMSON, fontsize=7.1, ha="left", va="center")

    ax.text(x_lbl, po_ws[-1] + 0.003, f"{po_ws[-1]:.3f}", color=fs.C_BLUE, fontsize=7.1, ha="left", va="center")
    ax.text(x_lbl, po_d1[-1] + 0.010, f"{po_d1[-1]:.3f}", color=fs.C_OCHRE, fontsize=7.1, fontweight="bold", ha="left", va="center")
    ax.text(x_lbl, po_d2[-1] - 0.010, f"{po_d2[-1]:.3f}", color=fs.C_CRIMSON, fontsize=7.1, ha="left", va="center")

    suite_handles = [
        Line2D([0], [0], color=fs.C_INK, lw=1.2, ls="-", marker="o", ms=3.2, mfc=fs.C_INK, mec=fs.C_INK,
               label="Bilinear"),
        Line2D([0], [0], color=fs.C_INK, lw=1.1, ls="--", marker="o", ms=3.2, mfc="white", mec=fs.C_INK, mew=0.8,
               label="Potts"),
    ]
    ax.legend(
        handles=suite_handles,
        loc="lower left",
        bbox_to_anchor=(0.00, -0.025),
        ncol=1,
        fontsize=7.0,
        frameon=False,
        handlelength=1.50,
        handletextpad=0.35,
        labelspacing=0.42,
    )

    method_handles = [
        Line2D([0], [0], color=fs.C_BLUE, lw=1.35, marker="o", ms=3.4, mfc=fs.C_BLUE, mec=fs.C_BLUE,
               label="WS-LP"),
        Line2D([0], [0], color=fs.C_OCHRE, lw=1.45, marker="s", ms=3.4, mfc=fs.C_OCHRE, mec=fs.C_OCHRE,
               label="DC-1q (60 CX)"),
        Line2D([0], [0], color=fs.C_CRIMSON, lw=1.45, marker="^", ms=3.7, mfc=fs.C_CRIMSON, mec=fs.C_CRIMSON,
               label="DC-2q (120 CX)"),
    ]
    fig.legend(
        handles=method_handles,
        loc="upper center",
        bbox_to_anchor=(0.545, 0.995),
        ncol=3,
        fontsize=7.1,
        frameon=False,
        handlelength=1.20,
        handletextpad=0.28,
        columnspacing=0.65,
    )

    ax.set_xlim(-0.22, 5.95)
    ax.set_xticks([0, 1, 2, 3, 4, 5])
    ax.set_ylim(0.695, 0.975)
    ax.set_yticks([0.70, 0.80, 0.90])
    ax.set_xlabel(r"Two-qubit depolarizing error $p_{2q}$ ($\times 10^{-3}$)", fontsize=7.8, labelpad=2.5)
    ax.set_ylabel(r"$\mathrm{uAR}$", fontsize=8.0, labelpad=3.0)

    out_path = fs.save_pdf(fig, "fig09b_dc_crossover")
    plt.close(fig)
    return out_path


def main() -> None:
    qaoa_data = fs.load_run_json("qaoa_heavyhex.json")
    p_a = plot_fig09a_fractional_lp(qaoa_data)
    p_b = plot_fig09b_dc_crossover(qaoa_data)
    print(f"Generated {p_a}, {p_b}")


if __name__ == "__main__":
    main()
