"""Reproduce Fig. 8: 57-qubit IBM Heavy-Hex routing, cross-topology CNOT counts,
and routed noisy QAOA with Richardson ZNE bounds (Sec. VI.B, Table S4).

Outputs in experiments/figures/out/:
  - fig08a_heavyhex_lattice.pdf (57.0 x 62.0 mm): representative M = 4, K = 4, p = 1
    routed footprints of Two-spin WS-LP (8q) and OH-X (16q) on distance-5 IBM Heavy-Hex.
  - fig08b_cnot_topologies.pdf (57.0 x 62.0 mm): logical versus SWAP CNOT breakdown
    across All-to-All, 2D Grid, and IBM Heavy-Hex (M = 4, K = 4, p = 1, n = 12).
  - fig08c_heavyhex_noise.pdf (57.0 x 62.0 mm): unconditional approximation ratio uAR
    versus two-qubit depolarizing error p_2q at readout error p_ro = 0.015 on Heavy-Hex,
    contrasting M = 4 raw Two-spin WS-LP against M = 4 DW-XY with Richardson ZNE.
"""
from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import Any

import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import LineCollection
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

THIS_DIR = Path(__file__).resolve().parent
REPO_ROOT = THIS_DIR.parents[1]
for _p in (str(THIS_DIR), str(REPO_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import style as fs  # noqa: E402
from qprice_compile.qaoa_routing import heavy_hex_d5_planar_layout  # noqa: E402


def _edge_cx_dict(edge_list: list[dict[str, Any]]) -> dict[tuple[int, int], int]:
    return {(int(e["u"]), int(e["v"])): int(e["cx"]) for e in edge_list}


def _draw_heavyhex_chip(
    ax: plt.Axes,
    pos: dict[int, tuple[float, float]],
    all_edges: list[tuple[int, int]],
    active_phys: list[int],
    edge_cx: dict[tuple[int, int], int],
    xlim: tuple[float, float],
    ylim: tuple[float, float],
    main_color: str,
    heavy_color: str,
    heavy_thresh: int = 16,
) -> None:
    active_set = set(active_phys)

    bg_segs = [(pos[u], pos[v]) for u, v in all_edges]
    ax.add_collection(
        LineCollection(bg_segs, colors=fs.C_GREY_LIGHT, linewidths=0.60, alpha=0.85, zorder=1)
    )

    inactive_pts = np.array([pos[q] for q in range(57) if q not in active_set], dtype=float)
    if len(inactive_pts):
        ax.scatter(
            inactive_pts[:, 0],
            inactive_pts[:, 1],
            s=6.5,
            color=fs.C_GREY_LIGHT,
            edgecolors="white",
            linewidths=0.25,
            zorder=2,
        )

    std_segs = []
    heavy_segs = []
    heavy_nodes: set[int] = set()
    for (u, v), cnt in edge_cx.items():
        if cnt >= heavy_thresh:
            heavy_segs.append((pos[u], pos[v]))
            heavy_nodes.add(u)
            heavy_nodes.add(v)
        else:
            std_segs.append((pos[u], pos[v]))

    if std_segs:
        ax.add_collection(
            LineCollection(std_segs, colors=main_color, linewidths=1.40, alpha=0.92, zorder=4)
        )
    if heavy_segs:
        ax.add_collection(
            LineCollection(
                heavy_segs,
                colors=heavy_color,
                linewidths=2.45,
                alpha=0.98,
                capstyle="round",
                zorder=5,
            )
        )

    std_nodes = [q for q in active_phys if q not in heavy_nodes]
    if std_nodes:
        arr = np.array([pos[q] for q in std_nodes], dtype=float)
        ax.scatter(
            arr[:, 0],
            arr[:, 1],
            s=17.0,
            color=main_color,
            edgecolors="white",
            linewidths=0.50,
            zorder=6,
        )
    if heavy_nodes:
        arr = np.array([pos[q] for q in sorted(heavy_nodes)], dtype=float)
        ax.scatter(
            arr[:, 0],
            arr[:, 1],
            s=22.0,
            color=heavy_color,
            edgecolors="white",
            linewidths=0.55,
            zorder=7,
        )

    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(True)
        sp.set_color(fs.C_GREY_LIGHT)
        sp.set_linewidth(0.65)
    ax.set_facecolor("white")


def plot_fig08a_heavyhex_lattice(hh_m4: dict[str, Any]) -> Path:
    pos, all_edges = heavy_hex_d5_planar_layout()
    routed = hh_m4["representative_layout_m4"]

    cs = hh_m4["m4_compilation_summary"]
    ws_cx_mean = float(cs["2-spin-WS-LP"]["ibm_heavy_hex"]["cx_total"]["mean"])
    oh_cx_mean = float(cs["OH-X"]["ibm_heavy_hex"]["cx_total"]["mean"])
    ratio_oh = oh_cx_mean / ws_cx_mean

    xs = [p[0] for p in pos.values()]
    ys = [p[1] for p in pos.values()]
    xlim = (min(xs) - 0.72, max(xs) + 0.72)
    ylim = (min(ys) - 0.68, max(ys) + 0.68)

    fig = fs.make_fig(57.0, 62.0)
    ax_top = fig.add_axes([0.040, 0.542, 0.920, 0.376])
    ax_bot = fig.add_axes([0.040, 0.082, 0.920, 0.376])

    heavy_crimson = "#6B1616"
    heavy_thresh = 16

    _draw_heavyhex_chip(
        ax_top,
        pos,
        all_edges,
        [int(q) for q in routed["two_spin"]["active_phys"]],
        _edge_cx_dict(routed["two_spin"]["edge_cx"]),
        xlim,
        ylim,
        main_color=fs.C_BLUE,
        heavy_color=fs.C_BLUE,
        heavy_thresh=heavy_thresh,
    )
    _draw_heavyhex_chip(
        ax_bot,
        pos,
        all_edges,
        [int(q) for q in routed["oh_x"]["active_phys"]],
        _edge_cx_dict(routed["oh_x"]["edge_cx"]),
        xlim,
        ylim,
        main_color=fs.C_CRIMSON,
        heavy_color=heavy_crimson,
        heavy_thresh=heavy_thresh,
    )

    ax_top.text(
        0.0, 1.038, "Two-spin WS-LP",
        transform=ax_top.transAxes, color=fs.C_BLUE, fontsize=7.6, ha="left", va="bottom",
    )
    ax_top.text(
        1.0, 1.038, f"8q, {ws_cx_mean:.1f} CX",
        transform=ax_top.transAxes, color=fs.C_INK, fontsize=7.0, ha="right", va="bottom",
    )

    ax_bot.text(
        0.0, 1.038, r"OH-$X$",
        transform=ax_bot.transAxes, color=fs.C_CRIMSON, fontsize=7.6, ha="left", va="bottom",
    )
    ax_bot.text(
        1.0, 1.038, rf"16q, {oh_cx_mean:.1f} CX (${ratio_oh:.2f}{{\times}}$)",
        transform=ax_bot.transAxes, color=fs.C_INK, fontsize=7.0, ha="right", va="bottom",
    )

    handles = [
        Line2D([0], [0], color=fs.C_GREY_LIGHT, lw=0.8, marker="o", ms=2.6, mfc=fs.C_GREY_LIGHT, mec="none", label="57q lattice"),
        Line2D([0], [0], color=fs.C_BLUE, lw=1.4, marker="o", ms=3.4, mfc=fs.C_BLUE, mec="white", mew=0.4, label="WS-LP routed"),
        Line2D([0], [0], color=heavy_crimson, lw=2.3, marker="o", ms=3.8, mfc=heavy_crimson, mec="white", mew=0.4, label=r"OH-$X$ ($\geq$16 CX)"),
    ]
    fig.legend(
        handles=handles,
        loc="lower center",
        bbox_to_anchor=(0.50, 0.002),
        ncol=3,
        fontsize=6.5,
        frameon=False,
        handlelength=1.10,
        handletextpad=0.42,
        columnspacing=0.55,
    )

    out_path = fs.save_pdf(fig, "fig08a_heavyhex_lattice")
    plt.close(fig)
    return out_path


def plot_fig08b_cnot_topologies(hh_m4: dict[str, Any]) -> Path:
    cs = hh_m4["m4_compilation_summary"]

    topos = ["all_to_all", "grid_2d", "ibm_heavy_hex"]
    topo_labels = ["All-to-All", "2D Grid", "Heavy-Hex"]

    # Grayscale- and CVD-separated luminance ladder across the four encodings.
    c_twospin_fill = "#3173A8"
    c_twospin_edge = fs.C_BLUE
    c_dw_fill = "#DFA23A"
    c_dw_edge = "#9E5B13"
    c_slate_fill = "#E5E2EE"
    c_slate_edge = "#5E566E"
    c_oh_fill = "#721717"
    c_oh_edge = "#541010"
    methods = [
        ("2-spin-WS-LP", "Two-spin", c_twospin_fill, c_twospin_edge, fs.C_BLUE_SOFT),
        ("DW-XY", r"DW-$XY$", c_dw_fill, c_dw_edge, fs.C_OCHRE_SOFT),
        ("Simplotope-XY", r"Simpl.-$XY$", c_slate_fill, c_slate_edge, "white"),
        ("OH-X", r"OH-$X$", c_oh_fill, c_oh_edge, fs.C_CRIMSON_SOFT),
    ]

    fig = fs.make_fig(57.0, 62.0)
    ax = fig.add_axes([0.225, 0.170, 0.745, 0.785])
    fs.style_ax(ax, faint_ygrid=True)

    x_groups = np.arange(len(topos), dtype=float)
    n_m = len(methods)
    width = 0.172
    offsets = (np.arange(n_m) - 0.5 * (n_m - 1)) * (width + 0.030)

    hh_totals: dict[str, float] = {}

    for m_idx, (m_key, _, col_solid, col_edge, col_light) in enumerate(methods):
        logs = []
        swaps = []
        tots = []
        for t in topos:
            tot = float(cs[m_key][t]["cx_total"]["mean"])
            swp = float(cs[m_key][t]["swap_cx"]["mean"])
            logs.append(tot - swp)
            swaps.append(swp)
            tots.append(tot)
        hh_totals[m_key] = tots[-1]

        xs = x_groups + offsets[m_idx]
        ax.bar(
            xs, logs, width=width, color=col_solid, edgecolor=col_edge, linewidth=0.60, zorder=3,
        )
        ax.bar(
            xs, swaps, bottom=logs, width=width, color=col_light, edgecolor=col_edge,
            linewidth=0.60, hatch="////", zorder=3,
        )

    ws_hh = hh_totals["2-spin-WS-LP"]
    halo_b = [pe.withStroke(linewidth=1.8, foreground="white")]
    for m_idx, (m_key, _, _, _, _) in enumerate(methods):
        if m_idx == 0:
            continue
        ratio = hh_totals[m_key] / ws_hh
        x_pos = x_groups[-1] + offsets[m_idx]
        y_pos = hh_totals[m_key] + 7.0
        x_nudge = -0.145 if m_idx == 1 else (-0.115 if m_idx == 2 else -0.040)
        ax.text(
            x_pos + x_nudge,
            y_pos,
            rf"${ratio:.2f}{{\times}}$",
            color=fs.C_INK,
            fontsize=6.8,
            ha="center",
            va="bottom",
            path_effects=halo_b,
            zorder=6,
        )

    method_handles = [
        Patch(facecolor=col_solid, edgecolor=col_edge, lw=0.60, label=m_lbl)
        for _, m_lbl, col_solid, col_edge, _ in methods
    ]
    split_handles = [
        Patch(facecolor=fs.C_GREY, edgecolor=fs.C_INK, lw=0.55, label="Logical"),
        Patch(facecolor="white", edgecolor=fs.C_INK, lw=0.55, hatch="////", label="SWAP"),
    ]
    leg1 = ax.legend(
        handles=method_handles,
        loc="upper left",
        bbox_to_anchor=(0.00, 1.025),
        ncol=1,
        fontsize=7.0,
        frameon=False,
        handlelength=1.05,
        handleheight=0.72,
        handletextpad=0.38,
        labelspacing=0.28,
        borderaxespad=0.15,
    )
    ax.add_artist(leg1)
    ax.legend(
        handles=split_handles,
        loc="upper left",
        bbox_to_anchor=(0.00, 0.675),
        ncol=1,
        fontsize=7.0,
        frameon=False,
        handlelength=1.05,
        handleheight=0.72,
        handletextpad=0.38,
        labelspacing=0.30,
        borderaxespad=0.15,
    )

    ax.set_xticks(x_groups)
    ax.set_xticklabels(topo_labels, fontsize=7.2)
    ax.set_xlim(-0.52, 2.52)
    ax.set_ylim(0, 310)
    ax.set_yticks([0, 100, 200, 300])
    ax.set_ylabel("Mean CNOT count", fontsize=8.0, labelpad=2.8)
    ax.set_xlabel("Hardware topology", fontsize=8.0, labelpad=2.8)

    out_path = fs.save_pdf(fig, "fig08b_cnot_topologies")
    plt.close(fig)
    return out_path


def plot_fig08c_heavyhex_noise(hh_m4: dict[str, Any]) -> Path:
    m3_hh = hh_m4["m3_6method_routed_readout_heavy_hex"]
    m4_zne = hh_m4["m4_zne_heavy_hex_summary"]

    p2q_vals = [0.0, 0.001, 0.003, 0.005]
    p2q_x = np.array([v * 1e3 for v in p2q_vals], dtype=float)
    p2q_keys = [f"p{v:.4f}" for v in p2q_vals]
    pro_key = "ro_0.0150"

    m4_ws_raw = float(m4_zne["2-spin-WS-LP"]["p0.0030"][pro_key]["raw_1x_ar"]["mean"])
    m4_dw_zne = float(m4_zne["DW-XY"]["p0.0030"][pro_key]["zne_ar"]["mean"])
    gap_zne = m4_ws_raw - m4_dw_zne

    fig = fs.make_fig(57.0, 62.0)
    ax = fig.add_axes([0.215, 0.170, 0.755, 0.785])
    fs.style_ax(ax, faint_ygrid=True)

    c_slate = "#5E566E"
    series_spec = [
        ("2-spin-WS-LP", fs.C_BLUE, "-", "o", fs.C_BLUE, 1.45, 3.6, 6),
        ("2-spin-DC-1q", "#4C82AE", (0, (3.0, 1.4)), "o", "white", 1.10, 3.3, 5),
        ("2-spin-X", fs.C_BLUE, "--", "s", "white", 1.15, 3.2, 5),
        ("DW-XY", fs.C_OCHRE, "-.", "s", fs.C_OCHRE, 1.35, 3.4, 5),
        ("Simplotope-XY", c_slate, ":", "D", c_slate, 1.25, 3.1, 4),
        ("OH-X", fs.C_CRIMSON, "--", "^", fs.C_CRIMSON, 1.35, 3.6, 5),
    ]

    for m_key, col, ls, mk, mfc, lw, ms, zo in series_spec:
        means = np.array(
            [float(m3_hh[m_key][pk][pro_key]["uncond_AR"]["mean"]) for pk in p2q_keys],
            dtype=float,
        )
        stds = np.array(
            [float(m3_hh[m_key][pk][pro_key]["uncond_AR"]["std"]) for pk in p2q_keys],
            dtype=float,
        )
        sems = stds / math.sqrt(12.0)

        ax.fill_between(
            p2q_x, means - sems, means + sems, color=col, alpha=0.10, linewidth=0.0, zorder=zo - 2,
        )
        ax.plot(
            p2q_x, means, color=col, linestyle=ls, linewidth=lw,
            marker=mk, markersize=ms, markerfacecolor=mfc, markeredgecolor=col,
            markeredgewidth=0.80, zorder=zo,
        )

    x_zne = 3.0
    halo = [pe.withStroke(linewidth=2.0, foreground="white")]

    ax.plot([x_zne, x_zne], [0.0, m4_ws_raw], color=fs.C_GREY_LIGHT, lw=0.80, ls=":", zorder=1)
    ax.plot(
        [x_zne], [m4_ws_raw], linestyle="none", marker="o", markersize=5.0,
        markerfacecolor=fs.C_BLUE, markeredgecolor=fs.C_INK, markeredgewidth=0.75, zorder=11,
    )
    ax.plot(
        [x_zne], [m4_dw_zne], linestyle="none", marker="D", markersize=5.4,
        markerfacecolor=fs.C_OCHRE, markeredgecolor=fs.C_INK, markeredgewidth=0.75, zorder=11,
    )

    ax.text(
        3.00, 0.922, rf"$M{{=}}4$ raw WS-LP ({m4_ws_raw:.3f})",
        color=fs.C_BLUE, fontsize=6.6, ha="center", va="bottom", path_effects=halo, zorder=12,
    )
    ax.text(
        3.20, 0.618, r"DW-$XY$+ZNE",
        color=fs.C_OCHRE, fontsize=6.5, ha="left", va="center", path_effects=halo, zorder=12,
    )
    ax.text(
        3.20, 0.558, rf"{m4_dw_zne:.3f} ($-{gap_zne:.3f}$)",
        color=fs.C_INK, fontsize=6.5, ha="left", va="center", path_effects=halo, zorder=12,
    )

    ax.text(0.05, 0.868, "Two-spin WS-LP", color=fs.C_BLUE, fontsize=6.7, ha="left", va="bottom", path_effects=halo)
    ax.text(0.35, 0.793, "DC-1q", color="#4C82AE", fontsize=6.6, ha="left", va="top", path_effects=halo)
    ax.text(4.95, 0.692, r"Two-spin $X$", color=fs.C_BLUE, fontsize=6.6, ha="right", va="bottom", path_effects=halo)
    ax.text(4.95, 0.422, r"DW-$XY$", color=fs.C_OCHRE, fontsize=6.8, ha="right", va="top", path_effects=halo)
    ax.text(4.95, 0.228, r"Simpl.-$XY$", color=c_slate, fontsize=6.7, ha="right", va="top", path_effects=halo)
    ax.text(0.08, 0.118, r"OH-$X$", color=fs.C_CRIMSON, fontsize=6.8, ha="left", va="bottom", path_effects=halo)

    ax.text(4.95, 0.095, r"$p_{\mathrm{ro}}=0.015$", color=fs.C_INK, fontsize=6.6, ha="right", va="bottom")

    ax.set_xlim(-0.25, 5.30)
    ax.set_xticks([0, 1, 2, 3, 4, 5])
    ax.set_ylim(0.0, 1.03)
    ax.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_xlabel(r"Two-qubit error $p_{2q}$ ($\times 10^{-3}$)", fontsize=8.0, labelpad=2.5)
    ax.set_ylabel(r"Unconditional AR ($\mathrm{uAR}$)", fontsize=8.0, labelpad=2.8)

    out_path = fs.save_pdf(fig, "fig08c_heavyhex_noise")
    plt.close(fig)
    return out_path


def main() -> None:
    qaoa_data = fs.load_run_json("qaoa_heavyhex.json")
    hh_m4 = qaoa_data["heavy_hex_m4_readout_zne_n12"]
    p_a = plot_fig08a_heavyhex_lattice(hh_m4)
    p_b = plot_fig08b_cnot_topologies(hh_m4)
    p_c = plot_fig08c_heavyhex_noise(hh_m4)
    print(f"Generated {p_a}, {p_b}, {p_c}")


if __name__ == "__main__":
    main()
