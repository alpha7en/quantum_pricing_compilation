"""Figure 5: Pegasus P16 minor-embedding topology and M = 60..150 embedding cliff (Sec. V.C).

Produces two APS panels in `experiments/figures/out/`:
  - `fig05a_pegasus_topology.pdf` (100.0 x 68.0 mm): Direct Pegasus P16 hardware comparison
    between sparse two-block ADMM [Eq. (9)] and dense AL-QUBO clique at M = 24.
  - `fig05b_embedding_cliff.pdf` (74.0 x 68.0 mm): Heuristic minorminer success rate and
    physical qubit count N_phys vs M on P16 and Z15, with structured busclique reference.
"""
from __future__ import annotations

import sys
import warnings
from pathlib import Path
from typing import Any

import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import LineCollection
from matplotlib.lines import Line2D

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

import style as fs  # noqa: E402


def _draw_pegasus_patch(
    ax: plt.Axes,
    G_p16: Any,
    pos: dict[int, tuple[float, float]],
    logical_edges: list[tuple[int, int]],
    emb: dict[int, list[int]],
    xlim: tuple[float, float],
    ylim: tuple[float, float],
    main_color: str,
    bridge_color: str,
    long_thresh: int,
    long_color: str,
) -> dict[str, Any]:
    x0, x1 = xlim
    y0, y1 = ylim
    pad = 0.008

    win_nodes = [
        v
        for v, (px, py) in pos.items()
        if (x0 - pad) <= px <= (x1 + pad) and (y0 - pad) <= py <= (y1 + pad)
    ]
    win_set = set(win_nodes)

    bg_segs = [
        (pos[u], pos[v])
        for u, v in G_p16.edges(win_nodes)
        if u in win_set and v in win_set
    ]
    if bg_segs:
        ax.add_collection(LineCollection(bg_segs, colors=fs.C_GREY_FAINT, linewidths=0.40, zorder=1))

    active_nodes = {int(v) for ch in emb.values() for v in ch}
    inactive_pts = np.array([pos[v] for v in win_nodes if v not in active_nodes], dtype=float)
    if len(inactive_pts):
        ax.scatter(
            inactive_pts[:, 0],
            inactive_pts[:, 1],
            s=4.0,
            color=fs.C_GREY_LIGHT,
            edgecolors="none",
            zorder=2,
        )

    node_to_log: dict[int, int] = {}
    for l_u, ch in emb.items():
        for v in ch:
            node_to_log[int(v)] = int(l_u)

    log_edge_set = {(min(u, v), max(u, v)) for u, v in logical_edges if u != v}
    bridge_segs = []
    chain_segs_std = []
    chain_segs_long = []

    for u, v in G_p16.edges(active_nodes):
        if u not in active_nodes or v not in active_nodes:
            continue
        lu = node_to_log[u]
        lv = node_to_log[v]
        if lu == lv:
            if len(emb[lu]) >= long_thresh:
                chain_segs_long.append((pos[u], pos[v]))
            else:
                chain_segs_std.append((pos[u], pos[v]))
        elif (min(lu, lv), max(lu, lv)) in log_edge_set:
            bridge_segs.append((pos[u], pos[v]))

    if bridge_segs:
        ax.add_collection(
            LineCollection(bridge_segs, colors=bridge_color, linewidths=0.55, alpha=0.55, zorder=3)
        )
    if chain_segs_std:
        ax.add_collection(
            LineCollection(chain_segs_std, colors=main_color, linewidths=1.45, alpha=0.92, zorder=4)
        )
    if chain_segs_long:
        ax.add_collection(
            LineCollection(chain_segs_long, colors=long_color, linewidths=2.25, alpha=0.98, zorder=5)
        )

    std_pts = []
    long_pts = []
    for ch in emb.values():
        target = long_pts if len(ch) >= long_thresh else std_pts
        for v in ch:
            target.append(pos[v])

    if std_pts:
        arr = np.asarray(std_pts, dtype=float)
        ax.scatter(arr[:, 0], arr[:, 1], s=14.0, color=main_color, edgecolors="white", linewidths=0.45, zorder=6)
    if long_pts:
        arr = np.asarray(long_pts, dtype=float)
        ax.scatter(arr[:, 0], arr[:, 1], s=20.0, color=long_color, edgecolors="white", linewidths=0.55, zorder=7)

    ax.set_xlim(x0, x1)
    ax.set_ylim(y0, y1)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(True)
        sp.set_color(fs.C_GREY_LIGHT)
        sp.set_linewidth(0.65)
    ax.set_facecolor("white")

    lens = [len(ch) for ch in emb.values()]
    return {
        "n_phys": int(sum(lens)),
        "l_max": int(max(lens)),
        "l_mean": float(np.mean(lens)),
    }


def plot_fig05a_pegasus_topology(admm_data: dict[str, Any]) -> dict[str, Any]:
    """Panel (a): Pegasus P16 minor-embedding patches at M = 24 (sparse ADMM vs dense AL-QUBO)."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        import dwave_networkx as dnx

    topo = admm_data["pegasus_topology_m24"]
    sp_edges = [(int(u), int(v)) for u, v in topo["admm_2block"]["logical_edges"]]
    al_edges = [(int(u), int(v)) for u, v in topo["al_qubo"]["logical_edges"]]
    emb_sp = {int(k): [int(v) for v in vs] for k, vs in topo["admm_2block"]["embedding"].items()}
    emb_al = {int(k): [int(v) for v in vs] for k, vs in topo["al_qubo"]["embedding"].items()}

    G_p16 = dnx.pegasus_graph(16)
    pos = dnx.pegasus_layout(G_p16, crosses=True)

    # Identical coordinate span on both patches for 1:1 physical-scale comparison.
    pts_sp = np.array([pos[v] for ch in emb_sp.values() for v in ch], dtype=float)
    pts_al = np.array([pos[v] for ch in emb_al.values() for v in ch], dtype=float)
    span_x = max(float(np.ptp(pts_sp[:, 0])), float(np.ptp(pts_al[:, 0]))) * 1.18
    span_y = max(float(np.ptp(pts_sp[:, 1])), float(np.ptp(pts_al[:, 1]))) * 1.24
    side = max(span_x, span_y)

    def _centered_lims(pts: np.ndarray) -> tuple[tuple[float, float], tuple[float, float]]:
        cx = 0.5 * (pts[:, 0].min() + pts[:, 0].max())
        cy = 0.5 * (pts[:, 1].min() + pts[:, 1].max())
        return (cx - 0.5 * side, cx + 0.5 * side), (cy - 0.5 * side, cy + 0.5 * side)

    xlim_sp, ylim_sp = _centered_lims(pts_sp)
    xlim_al, ylim_al = _centered_lims(pts_al)

    fig = fs.make_fig(100.0, 68.0)
    ax_l = fig.add_axes([0.025, 0.185, 0.455, 0.675])
    ax_r = fig.add_axes([0.520, 0.185, 0.455, 0.675])

    long_crimson = "#6B1616"
    stats_sp = _draw_pegasus_patch(
        ax_l,
        G_p16,
        pos,
        sp_edges,
        emb_sp,
        xlim_sp,
        ylim_sp,
        main_color=fs.C_BLUE,
        bridge_color="#5B8DB8",
        long_thresh=4,
        long_color=fs.C_BLUE,
    )
    stats_al = _draw_pegasus_patch(
        ax_r,
        G_p16,
        pos,
        al_edges,
        emb_al,
        xlim_al,
        ylim_al,
        main_color=fs.C_CRIMSON,
        bridge_color="#D47B7A",
        long_thresh=4,
        long_color=long_crimson,
    )

    fig.text(0.2525, 0.915, "Sparse two-block ADMM", color=fs.C_BLUE, fontsize=8.0, ha="center", va="center")
    fig.text(0.7475, 0.915, "Dense AL-QUBO clique", color=fs.C_CRIMSON, fontsize=8.0, ha="center", va="center")

    fig.text(
        0.2525,
        0.115,
        rf"$N_{{\mathrm{{phys}}}}={stats_sp['n_phys']},\;\; \ell_{{\max}}={stats_sp['l_max']},\;\; \bar{{\ell}}={stats_sp['l_mean']:.2f}$",
        color=fs.C_INK,
        fontsize=7.2,
        ha="center",
        va="center",
    )
    fig.text(
        0.7475,
        0.115,
        rf"$N_{{\mathrm{{phys}}}}={stats_al['n_phys']},\;\; \ell_{{\max}}={stats_al['l_max']},\;\; \bar{{\ell}}={stats_al['l_mean']:.2f}$",
        color=fs.C_INK,
        fontsize=7.2,
        ha="center",
        va="center",
    )

    handles = [
        Line2D([0], [0], color=fs.C_GREY_LIGHT, lw=0.8, marker="o", ms=2.6, mfc=fs.C_GREY_LIGHT, mec="none", label=r"$P_{16}$ scaffold"),
        Line2D([0], [0], color=fs.C_BLUE, lw=1.4, marker="o", ms=3.5, mfc=fs.C_BLUE, mec="white", mew=0.4, label=r"ADMM chain ($\ell\leq 2$)"),
        Line2D([0], [0], color=long_crimson, lw=2.1, marker="o", ms=4.0, mfc=long_crimson, mec="white", mew=0.4, label=r"AL-QUBO long chain ($\ell\geq 4$)"),
    ]
    fig.legend(
        handles=handles,
        loc="lower center",
        bbox_to_anchor=(0.50, 0.005),
        ncol=3,
        fontsize=7.0,
        frameon=False,
        handlelength=1.15,
        handletextpad=0.55,
        columnspacing=0.90,
    )

    pdf_path = fs.save_pdf(fig, "fig05a_pegasus_topology")
    plt.close(fig)
    return {"pdf": pdf_path.name, "admm": stats_sp, "al": stats_al}


def plot_fig05b_embedding_cliff(admm_data: dict[str, Any]) -> dict[str, Any]:
    """Panel (b): Heuristic minorminer embedding cliff and physical qubits N_phys on P16 and Z15."""
    ec = admm_data["embedding_cliff"]
    Ms = [int(m) for m in ec["M_values"]]
    m_keys = [f"M{m}" for m in Ms]

    def _extract(topo: str, key: str, field: str) -> list[float]:
        out = []
        for mk in m_keys:
            val = ec[topo][mk][key].get(field)
            out.append(float(val) if val is not None else np.nan)
        return out

    fig = fs.make_fig(74.0, 68.0)
    gs = gridspec.GridSpec(
        2,
        1,
        figure=fig,
        height_ratios=[0.95, 1.15],
        left=0.20,
        right=0.96,
        top=0.955,
        bottom=0.125,
        hspace=0.14,
    )
    ax_top = fig.add_subplot(gs[0])
    ax_bot = fig.add_subplot(gs[1], sharex=ax_top)

    # Top: heuristic embedding success rate (%) under 15 s timeout per trial.
    fs.style_ax(ax_top, faint_ygrid=True)

    c_admm_light = "#5B8DB8"
    c_busclique = "#5E656B"

    sr_08_p16 = [100.0 * v for v in _extract("P16", "admm_2block_d008", "embed_success_rate")]
    sr_08_z15 = [100.0 * v for v in _extract("Z15", "admm_2block_d008", "embed_success_rate")]
    sr_12_p16 = [100.0 * v for v in _extract("P16", "admm_2block_d012", "embed_success_rate")]
    sr_12_z15 = [100.0 * v for v in _extract("Z15", "admm_2block_d012", "embed_success_rate")]
    sr_al_p16 = [100.0 * v for v in _extract("P16", "al_qubo", "embed_success_rate")]
    sr_al_z15 = [100.0 * v for v in _extract("Z15", "al_qubo", "embed_success_rate")]

    ax_top.plot(Ms, sr_08_p16, color=c_admm_light, lw=1.2, ls="-.", marker="s", ms=3.5, mfc=c_admm_light, mec=c_admm_light, zorder=3)
    ax_top.plot(Ms, sr_08_z15, color=c_admm_light, lw=1.0, ls=":", marker="s", ms=3.5, mfc="white", mec=c_admm_light, mew=0.8, zorder=3)

    ax_top.plot(Ms, sr_12_p16, color=fs.C_BLUE, lw=1.4, ls="-", marker="o", ms=3.9, mfc=fs.C_BLUE, mec=fs.C_BLUE, zorder=5)
    ax_top.plot(Ms, sr_12_z15, color=fs.C_BLUE, lw=1.1, ls="--", marker="o", ms=3.9, mfc="white", mec=fs.C_BLUE, mew=0.85, zorder=4)

    ax_top.plot(Ms, sr_al_p16, color=fs.C_CRIMSON, lw=1.35, ls="--", marker="v", ms=4.0, mfc=fs.C_CRIMSON, mec=fs.C_CRIMSON, zorder=5)
    ax_top.plot(Ms, sr_al_z15, color=fs.C_CRIMSON, lw=1.05, ls=":", marker="v", ms=4.0, mfc="white", mec=fs.C_CRIMSON, mew=0.85, zorder=4)

    ax_top.text(149, 105.0, r"ADMM ($d{=}0.08$)", color=c_admm_light, fontsize=7.0, ha="right", va="bottom")
    ax_top.text(123, 72.0, r"ADMM ($d{=}0.12$)", color=fs.C_BLUE, fontsize=7.0, ha="right", va="center")
    ax_top.text(102, 46.0, "AL-QUBO", color=fs.C_CRIMSON, fontsize=7.0, ha="left", va="center")
    ax_top.annotate(
        "13.3% / 0%",
        xy=(100.6, 14.5),
        xytext=(108.0, 24.5),
        color=fs.C_CRIMSON,
        fontsize=6.9,
        ha="left",
        va="center",
        arrowprops=dict(arrowstyle="->,head_width=0.13,head_length=0.20", color=fs.C_CRIMSON, lw=0.65, shrinkA=1.5, shrinkB=2.0),
        zorder=6,
    )

    topo_handles = [
        Line2D([0], [0], color=fs.C_INK, lw=0.0, marker="o", ms=3.5, mfc=fs.C_INK, mec=fs.C_INK, label=r"$P_{16}$"),
        Line2D([0], [0], color=fs.C_INK, lw=0.0, marker="o", ms=3.5, mfc="white", mec=fs.C_INK, mew=0.8, label=r"$Z_{15}$"),
    ]
    ax_top.legend(
        handles=topo_handles,
        loc="lower left",
        fontsize=7.0,
        frameon=False,
        handletextpad=0.25,
        borderaxespad=0.25,
        labelspacing=0.45,
    )

    ax_top.set_ylim(-8.0, 122.0)
    ax_top.set_yticks([0, 50, 100])
    ax_top.set_ylabel("Success (%)", fontsize=8.0, labelpad=3.0)
    ax_top.tick_params(labelbottom=False)

    # Bottom: embedded physical qubits N_phys alongside deterministic busclique clique reference.
    fs.style_ax(ax_bot, faint_ygrid=True)

    np_08_p16 = _extract("P16", "admm_2block_d008", "phys_qubits_mean")
    np_08_z15 = _extract("Z15", "admm_2block_d008", "phys_qubits_mean")
    np_12_p16 = _extract("P16", "admm_2block_d012", "phys_qubits_mean")
    np_12_z15 = _extract("Z15", "admm_2block_d012", "phys_qubits_mean")
    np_al_p16 = _extract("P16", "al_qubo", "phys_qubits_mean")
    np_al_z15 = _extract("Z15", "al_qubo", "phys_qubits_mean")
    np_bc_p16 = _extract("P16", "busclique_ref", "phys_qubits")
    np_bc_z15 = _extract("Z15", "busclique_ref", "phys_qubits")
    lm_al_p16 = _extract("P16", "al_qubo", "max_chain_mean")

    ax_bot.plot(Ms, np_bc_p16, color=c_busclique, lw=0.95, ls=(0, (3.0, 2.0)), marker="d", ms=2.6, mfc=c_busclique, mec=c_busclique, zorder=2)
    ax_bot.plot(Ms, np_bc_z15, color=c_busclique, lw=0.80, ls=":", marker="d", ms=2.6, mfc="white", mec=c_busclique, mew=0.70, zorder=2)

    ax_bot.plot(Ms, np_08_p16, color=c_admm_light, lw=1.2, ls="-.", marker="s", ms=3.3, mfc=c_admm_light, mec=c_admm_light, zorder=4)
    ax_bot.plot(Ms, np_08_z15, color=c_admm_light, lw=0.95, ls=":", marker="s", ms=3.3, mfc="white", mec=c_admm_light, mew=0.8, zorder=4)

    ax_bot.plot(Ms, np_12_p16, color=fs.C_BLUE, lw=1.45, ls="-", marker="o", ms=3.8, mfc=fs.C_BLUE, mec=fs.C_BLUE, zorder=6)
    ax_bot.plot(Ms, np_12_z15, color=fs.C_BLUE, lw=1.05, ls="--", marker="o", ms=3.8, mfc="white", mec=fs.C_BLUE, mew=0.85, zorder=5)

    m_al_p = [m_v for m_v, v in zip(Ms, np_al_p16) if np.isfinite(v)]
    y_al_p = [v for v in np_al_p16 if np.isfinite(v)]
    m_al_z = [m_v for m_v, v in zip(Ms, np_al_z15) if np.isfinite(v)]
    y_al_z = [v for v in np_al_z15 if np.isfinite(v)]

    ax_bot.plot(m_al_p, y_al_p, color=fs.C_CRIMSON, lw=1.4, ls="--", marker="v", ms=3.9, mfc=fs.C_CRIMSON, mec=fs.C_CRIMSON, zorder=6)
    ax_bot.plot(m_al_z, y_al_z, color=fs.C_CRIMSON, lw=1.0, ls=":", marker="v", ms=3.9, mfc="white", mec=fs.C_CRIMSON, mew=0.85, zorder=5)

    ax_bot.text(
        96,
        2150,
        rf"AL-QUBO ($\ell_{{\max}}={lm_al_p16[3]:.0f}$)",
        color=fs.C_CRIMSON,
        fontsize=7.0,
        ha="center",
        va="center",
    )
    ax_bot.text(149, 2760, r"$d{=}0.12$", color=fs.C_BLUE, fontsize=7.0, ha="right", va="bottom")
    ax_bot.text(150, 920, r"$d{=}0.08$", color=c_admm_light, fontsize=7.0, ha="right", va="top")

    bc_handle = [
        Line2D([0], [0], color=c_busclique, lw=0.95, ls=(0, (3.0, 2.0)), marker="d", ms=2.6, mfc=c_busclique, mec=c_busclique, label="busclique"),
    ]
    ax_bot.legend(
        handles=bc_handle,
        loc="upper left",
        fontsize=7.0,
        frameon=False,
        handlelength=2.2,
        handletextpad=0.35,
        borderaxespad=0.20,
    )

    ax_bot.set_xlim(54, 156)
    ax_bot.set_xticks(Ms)
    ax_bot.set_ylim(0, 3100)
    ax_bot.set_yticks([0, 1000, 2000, 3000])
    ax_bot.set_yticklabels(["0", "1000", "2000", "3000"])
    ax_bot.set_xlabel(r"Problem size $M$", fontsize=8.0, labelpad=3.0)
    ax_bot.set_ylabel(r"Physical qubits $N_{\mathrm{phys}}$", fontsize=8.0, labelpad=3.0)

    pdf_path = fs.save_pdf(fig, "fig05b_embedding_cliff")
    plt.close(fig)
    return {"pdf": pdf_path.name, "Ms": Ms}


def main() -> None:
    admm_data = fs.load_run_json("admm_embedding.json")
    ma = plot_fig05a_pegasus_topology(admm_data)
    mb = plot_fig05b_embedding_cliff(admm_data)
    print(
        f"Saved: {ma['pdf']} (ADMM N_phys={ma['admm']['n_phys']}, l_max={ma['admm']['l_max']} "
        f"vs AL-QUBO N_phys={ma['al']['n_phys']}, l_max={ma['al']['l_max']})"
    )
    print(f"Saved: {mb['pdf']} (M={mb['Ms']})")


if __name__ == "__main__":
    main()
