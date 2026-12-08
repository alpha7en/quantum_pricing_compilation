"""Figure 3: Analog noise-floor phase diagram, cliff parity, and saturation ceilings (Sec. IV.A).

Produces two APS panels in `experiments/figures/out/`:
  - `fig03a_noisefloor_heatmap.pdf` (98.0 x 64.0 mm): One-hot feasibility P_feas(alpha_NF, eta_noise)
    with analytical 90% phase cliff alpha_cliff^{0.90} [Eq. (7)] and saturation wall alpha_max^{OH}(4) = 1.0.
  - `fig03b_parity_ceilings.pdf` (76.0 x 64.0 mm): Zero-free-parameter parity over n = 32 qualifying
    cells (top) and exact Ising saturation ceilings alpha_max(K) [Eq. (8), SM Eqs. (S4)-(S6)] (bottom).
"""
from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import Any

import matplotlib._mathtext as _mt
import matplotlib.gridspec as gridspec
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

import style as fs  # noqa: E402


def _voronoi_edges(xs: list[float], x_min: float = 0.0, x_max: float = 1.0) -> np.ndarray:
    arr = np.asarray(xs, dtype=float)
    mids = 0.5 * (arr[:-1] + arr[1:])
    return np.concatenate(([x_min], mids, [x_max]))


def plot_fig03a_heatmap(nf_data: dict[str, Any]) -> dict[str, Any]:
    """Panel (a): 2D One-Hot feasibility phase diagram over (alpha_NF, eta_noise) [Eqs. (7)-(8)]."""
    cells_oh = nf_data["cells_oh"]

    # Order the 9 (L, sigma_h, sigma_J) hardware regimes by composite noise severity eta_noise.
    regimes = sorted(
        {(int(c["L"]), float(c["sigma_h"]), float(c["sigma_J"])) for c in cells_oh},
        key=lambda t: math.sqrt(t[1] ** 2 + t[2] ** 2 + (2.0 / t[0]) ** 2),
    )
    alpha_grid = [float(a) for a in cells_oh[0]["alpha_grid"]]
    n_reg = len(regimes)
    n_alp = len(alpha_grid)

    Z = np.zeros((n_reg, n_alp), dtype=float)
    etas: list[float] = []
    pred90_mean: list[float] = []

    for r_idx, (L, sh, sJ) in enumerate(regimes):
        eta = math.sqrt(sh**2 + sJ**2 + (2.0 / L) ** 2)
        etas.append(eta)
        sub = [
            c
            for c in cells_oh
            if int(c["L"]) == L
            and abs(float(c["sigma_h"]) - sh) < 1e-12
            and abs(float(c["sigma_J"]) - sJ) < 1e-12
        ]
        Z[r_idx, :] = np.mean([c["feas_curve"] for c in sub], axis=0)
        pred90_mean.append(float(np.mean([float(c["pred_alpha_cliff90"]) for c in sub])))

    fig = fs.make_fig(98.0, 64.0)
    ax = fig.add_axes([0.165, 0.165, 0.675, 0.725])
    cax = fig.add_axes([0.862, 0.165, 0.028, 0.725])

    x_edges = _voronoi_edges(alpha_grid, x_min=0.0, x_max=1.0)
    y_edges = np.arange(n_reg + 1, dtype=float)
    y_centers = np.arange(n_reg, dtype=float) + 0.5

    cmap = fs.get_2d_cmap(diverging=False)
    mesh = ax.pcolormesh(
        x_edges,
        y_edges,
        Z,
        cmap=cmap,
        vmin=0.0,
        vmax=1.0,
        shading="flat",
        edgecolors="none",
        rasterized=True,
        zorder=1,
    )

    # Tier separators between L = 40 (rows 0..2), L = 20 (rows 3..5), and L = 10 (rows 6..8).
    for y_sep in (3.0, 6.0):
        ax.plot([0.0, 1.0], [y_sep, y_sep], color="white", lw=0.7, alpha=0.65, ls="-", zorder=3)

    # Zero-fit analytical 90% feasibility cliff curve alpha_cliff^{0.90} [Eq. (7), SM Eq. (S10)].
    halo = [pe.Stroke(linewidth=2.0, foreground=fs.C_INK, alpha=0.80), pe.Normal()]
    for start in (0, 3, 6):
        xs_blk = pred90_mean[start : start + 3]
        ys_blk = y_centers[start : start + 3]
        ax.plot(
            xs_blk,
            ys_blk,
            color="#FFF4D2",
            lw=1.35,
            ls="--",
            marker="o",
            markersize=3.1,
            mfc="white",
            mec=fs.C_INK,
            mew=0.65,
            zorder=5,
            path_effects=halo,
        )

    ax.text(
        0.41,
        8.48,
        r"$\alpha_{\mathrm{cliff}}^{0.90}$",
        color="white",
        fontsize=8.2,
        ha="right",
        va="center",
        zorder=7,
        path_effects=[pe.Stroke(linewidth=1.30, foreground=fs.C_INK, alpha=0.78), pe.Normal()],
    )

    for y_mid, l_lbl in ((1.50, r"$L=40$"), (4.50, r"$L=20$"), (7.50, r"$L=10$")):
        ax.text(
            0.965,
            y_mid,
            l_lbl,
            color=fs.C_INK,
            fontsize=7.2,
            ha="right",
            va="center",
            zorder=7,
        )

    # Exact One-Hot saturation wall alpha_max^{OH}(K=4) = 1.0 [Eq. (8)].
    x_right = 1.24
    lock_patch = Rectangle(
        (1.0, 0.0),
        x_right - 1.0,
        float(n_reg),
        facecolor=fs.C_CRIMSON_SOFT,
        edgecolor=fs.C_CRIMSON_LIGHT,
        hatch="////",
        lw=0.0,
        zorder=2,
    )
    ax.add_patch(lock_patch)
    ax.axvline(1.0, color=fs.C_CRIMSON, lw=1.6, ls="-", zorder=6)

    ax.text(
        1.125,
        4.5,
        "OH saturation lock",
        color=fs.C_CRIMSON,
        fontsize=7.1,
        rotation=90,
        ha="center",
        va="center",
        zorder=7,
        path_effects=[pe.Stroke(linewidth=2.2, foreground="white", alpha=0.92), pe.Normal()],
    )
    ax.text(
        1.0,
        9.22,
        r"$\alpha_{\max}^{\mathrm{OH}}(4)=1.0$",
        color=fs.C_CRIMSON,
        fontsize=7.1,
        ha="center",
        va="bottom",
        clip_on=False,
        zorder=7,
    )

    fs.style_ax(ax, keep_top=True, keep_right=True)
    for sp in ("top", "right"):
        ax.spines[sp].set_color(fs.C_INK)
        ax.spines[sp].set_linewidth(0.55)

    ax.set_xlim(0.0, x_right)
    ax.set_ylim(0.0, float(n_reg))
    ax.set_xticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0, 1.2])
    ax.set_xticklabels(["0.0", "0.2", "0.4", "0.6", "0.8", "1.0", "1.2"])
    ax.set_yticks(y_centers)
    ax.set_yticklabels([f"{e:.3f}" for e in etas])

    ax.set_xlabel(r"Noise-floor factor $\alpha_{\mathrm{NF}}$", fontsize=8.2, labelpad=3.2)
    ax.set_ylabel(r"Noise severity $\eta_{\mathrm{noise}}$", fontsize=8.2, labelpad=3.5)

    cb = fig.colorbar(mesh, cax=cax)
    cb.outline.set_linewidth(0.55)
    cb.outline.set_edgecolor(fs.C_INK)
    cb.set_ticks([0.0, 0.25, 0.5, 0.75, 1.0])
    cb.set_ticklabels(["0.0", "0.25", "0.5", "0.75", "1.0"])
    cb.ax.tick_params(labelsize=7.0, length=2.5, width=0.55, direction="out", pad=2.0)
    cb.set_label(r"$P_{\mathrm{feas}}$", fontsize=8.2, labelpad=2.5)

    pdf_path = fs.save_pdf(fig, "fig03a_noisefloor_heatmap")
    plt.close(fig)
    return {"pdf": pdf_path.name, "n_pts": n_reg * n_alp * 4, "cmap": cmap.name}


def plot_fig03b_parity_ceilings(nf_data: dict[str, Any]) -> dict[str, Any]:
    """Panel (b): Analytical vs empirical cliff parity (top) and ceilings alpha_max(K) (bottom)."""
    cells_oh = nf_data["cells_oh"]
    corr90 = nf_data["summary_oh"]["cliff90_corr"]

    qual = [
        c
        for c in cells_oh
        if c["emp_alpha_cliff90"] is not None
        and math.isfinite(float(c["emp_alpha_cliff90"]))
        and float(c["bare_feas"]) < 0.90
    ]

    fig = fs.make_fig(76.0, 64.0)
    gs = gridspec.GridSpec(
        2,
        1,
        figure=fig,
        height_ratios=[1.48, 1.0],
        left=0.175,
        right=0.965,
        top=0.965,
        bottom=0.150,
        hspace=0.48,
    )
    ax_top = fig.add_subplot(gs[0])
    ax_bot = fig.add_subplot(gs[1])

    # Top: zero-free-parameter 90% OH cliff parity across n = 32 qualifying cells.
    fs.style_ax(ax_top, faint_ygrid=False)
    mae = float(corr90["mae"])
    rs = float(corr90["spearman_rho"])
    n_q = int(corr90["n"])
    assert len(qual) == n_q, f"Expected {n_q} qualifying OH cells, got {len(qual)}"

    xs_ref = np.linspace(0.0, 0.95, 100)
    ax_top.fill_between(
        xs_ref,
        np.clip(xs_ref - mae, 0.0, 1.0),
        np.clip(xs_ref + mae, 0.0, 1.0),
        color=fs.C_GREY_FAINT,
        alpha=0.85,
        zorder=1,
        label="_nolegend_",
    )
    ax_top.plot(xs_ref, xs_ref, color=fs.C_INK, lw=0.85, ls="--", zorder=2)

    cat_spec = [
        ("dominicks_beer", "Beer", "o", fs.C_BLUE, fs.C_BLUE),
        ("dominicks_canned_soup", "Soup", "s", fs.C_CRIMSON, fs.C_CRIMSON),
        ("dominicks_oj", "OJ", "^", fs.C_OCHRE, fs.C_OCHRE),
        ("dominicks_tuna", "Tuna", "D", fs.C_INK, "white"),
    ]
    for ckey, clabel, mk, col, mfc in cat_spec:
        sub = [c for c in qual if c["category"] == ckey]
        xp = [float(c["pred_alpha_cliff90"]) for c in sub]
        yp = [float(c["emp_alpha_cliff90"]) for c in sub]
        ax_top.scatter(
            xp,
            yp,
            s=19,
            marker=mk,
            facecolors=mfc,
            edgecolors=col,
            linewidths=0.75,
            label=clabel,
            zorder=4,
            alpha=0.92,
        )

    ax_top.set_xlim(0.05, 0.95)
    ax_top.set_ylim(0.0, 0.96)
    ax_top.set_xticks([0.2, 0.4, 0.6, 0.8])
    ax_top.set_yticks([0.0, 0.3, 0.6, 0.9])
    ax_top.set_xlabel(r"Predicted $\alpha_{\mathrm{cliff}}^{0.90}$", fontsize=8.2, labelpad=2.2)
    ax_top.set_ylabel(r"Empirical $\alpha_{\mathrm{emp}}^{0.90}$", fontsize=8.2, labelpad=2.5)

    ax_top.text(
        0.04,
        0.95,
        rf"$r_s = {rs:.3f}$",
        transform=ax_top.transAxes,
        fontsize=7.2,
        ha="left",
        va="top",
        color=fs.C_INK,
    )
    ax_top.text(
        0.04,
        0.77,
        rf"$\mathrm{{MAE}} = {mae:.3f}$",
        transform=ax_top.transAxes,
        fontsize=7.2,
        ha="left",
        va="top",
        color=fs.C_INK,
    )

    ax_top.legend(
        loc="lower right",
        ncol=2,
        fontsize=7.0,
        columnspacing=0.65,
        handletextpad=0.25,
        borderpad=0.15,
        labelspacing=0.28,
        markerscale=0.85,
        frameon=False,
    )

    # Bottom: exact Ising saturation ceilings alpha_max^{OH}(K) = 2/(K-2) vs alpha_max^{DW} = 4 [Eq. (8)].
    fs.style_ax(ax_bot, faint_ygrid=False)
    ks_cont = np.linspace(3.0, 10.0, 200)
    oh_cont = 2.0 / (ks_cont - 2.0)
    ks_int = np.arange(3, 11)
    oh_int = 2.0 / (ks_int - 2.0)
    dw_int = np.full_like(ks_int, 4.0, dtype=float)

    ax_bot.fill_between(ks_cont, oh_cont, 4.0, color=fs.C_CRIMSON_SOFT, alpha=0.85, zorder=1)
    ax_bot.plot(
        ks_int,
        dw_int,
        color=fs.C_OCHRE,
        lw=1.35,
        ls="-.",
        marker="s",
        markersize=2.8,
        mfc=fs.C_OCHRE,
        zorder=4,
    )
    ax_bot.plot(ks_cont, oh_cont, color=fs.C_CRIMSON, lw=1.35, ls="-", zorder=4)
    ax_bot.plot(
        ks_int,
        oh_int,
        linestyle="none",
        marker="^",
        markersize=3.1,
        color=fs.C_CRIMSON,
        mfc="white",
        mew=0.8,
        zorder=5,
    )
    ax_bot.scatter([4], [1.0], s=18, marker="^", color=fs.C_CRIMSON, zorder=6)
    ax_bot.plot([4, 4], [0.0, 1.0], color=fs.C_CRIMSON, lw=0.6, ls=":", alpha=0.75, zorder=3)

    ax_bot.text(8.2, 3.68, r"$\alpha_{\max}^{\mathrm{DW}} \equiv 4.0$", color=fs.C_OCHRE, fontsize=7.1, ha="center", va="top")
    ax_bot.text(4.9, 2.35, "OH infeasible", color=fs.C_CRIMSON, fontsize=7.0, ha="center", va="center")
    ax_bot.text(7.5, 0.58, r"$\alpha_{\max}^{\mathrm{OH}}(K) = 2/(K-2)$", color=fs.C_CRIMSON, fontsize=7.0, ha="center", va="bottom")

    ax_bot.set_xlim(2.75, 10.25)
    ax_bot.set_ylim(0.0, 4.55)
    ax_bot.set_xticks([3, 4, 6, 8, 10])
    ax_bot.set_yticks([0, 1, 2, 3, 4])
    ax_bot.set_xlabel(r"Price tiers $K$", fontsize=8.2, labelpad=3.5)
    ax_bot.set_ylabel(r"Ceiling $\alpha_{\max}$", fontsize=8.2, labelpad=2.5)

    pdf_path = fs.save_pdf(fig, "fig03b_parity_ceilings")
    plt.close(fig)
    return {"pdf": pdf_path.name, "n": n_q, "rs": rs, "mae": mae}


def main() -> None:
    orig_shrink = _mt.SHRINK_FACTOR
    orig_sup1 = _mt.STIXFontConstants.sup1
    orig_sub2 = _mt.STIXFontConstants.sub2
    _mt.SHRINK_FACTOR = 0.795
    _mt.STIXFontConstants.sup1 = 1.26
    _mt.STIXFontConstants.sub2 = 0.96
    try:
        data = fs.load_run_json("noisefloor_barriers.json")
        nf_data = data["noisefloor_36_regimes"]
        ma = plot_fig03a_heatmap(nf_data)
        mb = plot_fig03b_parity_ceilings(nf_data)
    finally:
        _mt.SHRINK_FACTOR = orig_shrink
        _mt.STIXFontConstants.sup1 = orig_sup1
        _mt.STIXFontConstants.sub2 = orig_sub2
    print(f"Saved: {ma['pdf']} ({ma['n_pts']} OH grid pts, cmap={ma['cmap']})")
    print(f"Saved: {mb['pdf']} (n={mb['n']}, r_s={mb['rs']:.3f}, MAE={mb['mae']:.3f})")


if __name__ == "__main__":
    main()
