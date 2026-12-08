"""Figure 1: Physical spin encodings and four coupled hardware failure channels (Sec. II).

Produces `experiments/figures/out/fig01_compilation_physics.pdf` (178.0 x 72.0 mm):
  - Zone (a): Coupled 2-SKU spin interaction graphs at K = 4 for One-Hot, Domain-Wall,
    and penalty-free Two-Spin compilations [Eqs. (1)-(2)].
  - Zone (b): Four hardware failure channels: (i) L = 20 DAC quantization and erasure
    [Eq. (3)], (ii) spectral mixing barriers, (iii) sparse Pegasus chain breaks, and
    (iv) Heavy-Hex SWAP routing under gate and readout noise.
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

from matplotlib.patches import Circle, FancyArrowPatch, Rectangle
import matplotlib.pyplot as plt
import numpy as np

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

import style as fs  # noqa: E402

W_MM = 178.0
H_MM = 72.0


def _draw_node(
    ax: plt.Axes,
    x: float,
    y: float,
    r: float = 1.45,
    facecolor: str = "white",
    edgecolor: str = fs.C_INK,
    lw: float = 0.85,
    zorder: int = 10,
) -> None:
    ax.add_patch(
        Circle((x, y), r, facecolor=facecolor, edgecolor=edgecolor, linewidth=lw, zorder=zorder)
    )


def _draw_zone_a(ax: plt.Axes) -> None:
    """Coupled 2-SKU spin interaction graphs at K = 4 (Sec. II.B)."""
    ax.text(
        1.8,
        69.4,
        r"(a)  Coupled 2-SKU spin graphs ($K=4$)",
        fontsize=8.2,
        fontweight="bold",
        color=fs.C_INK,
        va="top",
        ha="left",
    )

    x_sku_i = 43.2
    x_sku_j = 69.2
    ax.text(x_sku_i, 64.4, r"SKU $i$", fontsize=7.0, color=fs.C_GREY, ha="center", va="center")
    ax.text(x_sku_j, 64.4, r"SKU $j$", fontsize=7.0, color=fs.C_GREY, ha="center", va="center")
    ax.text(
        0.5 * (x_sku_i + x_sku_j),
        64.4,
        r"$W_{ij}$",
        fontsize=7.0,
        color=fs.C_GREY,
        ha="center",
        va="center",
    )

    for y_sep in (43.4, 22.8):
        ax.plot([2.0, 80.2], [y_sep, y_sep], color=fs.C_GREY_FAINT, lw=0.55, zorder=1)

    # One-Hot encoding: 8 qubits, 12 intra-SKU penalty couplers, 16 cross-price couplers.
    y_oh = 53.6
    ax.text(2.2, y_oh + 4.1, "One-Hot", fontsize=7.6, fontweight="bold", color=fs.C_CRIMSON, va="center")
    ax.text(2.2, y_oh - 0.3, "8q, 12 pen.", fontsize=6.9, color=fs.C_INK, va="center")
    ax.text(2.2, y_oh - 4.5, "4/16 valid", fontsize=6.9, color=fs.C_GREY, va="center")

    dx_oh, dy_oh = 4.6, 5.2
    pts_i = [
        (x_sku_i - dx_oh, y_oh),
        (x_sku_i, y_oh + dy_oh),
        (x_sku_i + dx_oh, y_oh),
        (x_sku_i, y_oh - dy_oh),
    ]
    pts_j = [
        (x_sku_j - dx_oh, y_oh),
        (x_sku_j, y_oh + dy_oh),
        (x_sku_j + dx_oh, y_oh),
        (x_sku_j, y_oh - dy_oh),
    ]

    for (x1, y1) in pts_i:
        for (x2, y2) in pts_j:
            ax.plot([x1, x2], [y1, y2], color="#A3ABB2", lw=0.42, alpha=0.65, zorder=2)

    for pts in (pts_i, pts_j):
        for a in range(4):
            for b in range(a + 1, 4):
                ax.plot(
                    [pts[a][0], pts[b][0]],
                    [pts[a][1], pts[b][1]],
                    color=fs.C_CRIMSON,
                    lw=1.0,
                    ls=(0, (2.2, 1.3)),
                    zorder=5,
                )
        for (x, y) in pts:
            _draw_node(ax, x, y, r=1.42, facecolor=fs.C_CRIMSON_SOFT, edgecolor=fs.C_CRIMSON, lw=0.9)

    ax.text(
        0.5 * (x_sku_i + x_sku_j),
        y_oh - 7.6,
        r"$16$ couplers, $C_{\mathrm{OH}}$",
        fontsize=6.9,
        color=fs.C_CRIMSON,
        ha="center",
        va="center",
    )

    # Domain-Wall encoding: 6 qubits, 4 chain penalty couplers, virtual boundary pins u_{-1}=1, u_3=0.
    y_dw = 33.4
    ax.text(2.2, y_dw + 4.1, "Domain-Wall", fontsize=7.6, fontweight="bold", color=fs.C_OCHRE, va="center")
    ax.text(2.2, y_dw - 0.3, "6q, 4 pen.", fontsize=6.9, color=fs.C_INK, va="center")
    ax.text(2.2, y_dw - 4.5, "4/8 valid", fontsize=6.9, color=fs.C_GREY, va="center")

    dy_dw = 4.9
    dw_i = [(x_sku_i, y_dw + dy_dw), (x_sku_i, y_dw), (x_sku_i, y_dw - dy_dw)]
    dw_j = [(x_sku_j, y_dw + dy_dw), (x_sku_j, y_dw), (x_sku_j, y_dw - dy_dw)]

    for (x1, y1) in dw_i:
        for (x2, y2) in dw_j:
            ax.plot([x1, x2], [y1, y2], color="#929BA3", lw=0.55, alpha=0.70, zorder=2)

    for side, pts in (("left", dw_i), ("right", dw_j)):
        for a in range(2):
            ax.plot(
                [pts[a][0], pts[a + 1][0]],
                [pts[a][1], pts[a + 1][1]],
                color=fs.C_OCHRE,
                lw=1.45,
                ls=(0, (2.2, 0.9, 0.7, 0.9)),
                zorder=5,
            )
        sgn = -1.0 if side == "left" else 1.0
        for idx, pin_fill, pin_edge in (
            (0, fs.C_BLUE_LIGHT, fs.C_BLUE),
            (2, fs.C_CRIMSON_LIGHT, fs.C_CRIMSON),
        ):
            px, py = pts[idx]
            bx = px + sgn * 4.4
            ax.plot([px, bx], [py, py], color=fs.C_GREY, lw=0.75, ls=":", zorder=4)
            _draw_node(ax, bx, py, r=1.00, facecolor=pin_fill, edgecolor=pin_edge, lw=0.75, zorder=9)
        for (x, y) in pts:
            _draw_node(ax, x, y, r=1.35, facecolor=fs.C_OCHRE_SOFT, edgecolor=fs.C_OCHRE, lw=0.9)

    ax.text(x_sku_i - 5.9, y_dw + dy_dw, r"$u_{-1}\!=\!1$", fontsize=6.9, color=fs.C_BLUE, ha="right", va="center")
    ax.text(x_sku_i - 5.9, y_dw - dy_dw, r"$u_3\!=\!0$", fontsize=6.9, color=fs.C_CRIMSON, ha="right", va="center")

    ax.text(
        0.5 * (x_sku_i + x_sku_j),
        y_dw - 7.8,
        r"$9$ couplers, $C_{\mathrm{DW}}$",
        fontsize=6.9,
        color=fs.C_OCHRE,
        ha="center",
        va="center",
    )

    # Penalty-free Two-Spin encoding: 4 qubits, C_p = 0, 4 cross-price couplers.
    y_ts = 13.0
    ax.text(2.2, y_ts + 4.1, "Two-Spin", fontsize=7.6, fontweight="bold", color=fs.C_BLUE, va="center")
    ax.text(2.2, y_ts - 0.3, "4q, 0 pen.", fontsize=6.9, color=fs.C_INK, va="center")
    ax.text(2.2, y_ts - 4.5, "4/4 valid", fontsize=6.9, color=fs.C_BLUE, va="center")

    dy_ts = 4.2
    ts_i = [(x_sku_i, y_ts + dy_ts), (x_sku_i, y_ts - dy_ts)]
    ts_j = [(x_sku_j, y_ts + dy_ts), (x_sku_j, y_ts - dy_ts)]

    for (x1, y1) in ts_i:
        for (x2, y2) in ts_j:
            ax.plot([x1, x2], [y1, y2], color=fs.C_BLUE, lw=1.1, alpha=0.90, zorder=3)

    for (x, y) in ts_i + ts_j:
        _draw_node(ax, x, y, r=1.48, facecolor=fs.C_BLUE_SOFT, edgecolor=fs.C_BLUE, lw=1.0)

    ax.plot(
        [x_sku_i - 2.4, x_sku_i - 2.4],
        [y_ts - 2.5, y_ts + 2.5],
        color=fs.C_BLUE_LIGHT,
        lw=0.75,
        ls=":",
        zorder=2,
    )
    ax.text(x_sku_i - 3.3, y_ts, r"$C_p\!\equiv\!0$", fontsize=6.9, color=fs.C_BLUE, ha="right", va="center")
    ax.text(
        0.5 * (x_sku_i + x_sku_j),
        y_ts - 7.5,
        r"$4$ couplers, penalty-free",
        fontsize=6.9,
        color=fs.C_BLUE,
        ha="center",
        va="center",
    )


def _draw_channel_i_dac(ax: plt.Axes, x0: float, y0: float, w: float, h: float) -> None:
    """Channel (i): L = 20 analog DAC quantization and cross-price erasure [Eq. (3)]."""
    ax.text(x0, y0 + h - 0.4, r"(i) DAC quantization ($L=20$)", fontsize=7.3, fontweight="bold", color=fs.C_INK, va="top")

    xr = x0 + 8.4
    yb, yt = y0 + 2.6, y0 + h - 6.0
    ym = 0.5 * (yb + yt)
    half_span = 0.5 * (yt - yb)

    # Shaded rounding deadband [-1/(2L), +1/(2L)] around zero.
    db_h = 2.2
    ax.add_patch(
        Rectangle((xr - 0.5, ym - db_h / 2), 30.5, db_h, facecolor=fs.C_BG, edgecolor="none", zorder=1)
    )
    ax.plot([xr - 0.5, xr + 30.0], [ym, ym], color=fs.C_GREY_LIGHT, lw=0.55, ls=":", zorder=2)

    ax.plot([xr, xr], [yb, yt], color=fs.C_INK, lw=0.85, zorder=4)
    for k in range(-10, 11):
        yk = ym + (k / 10.0) * half_span
        tlen = 1.6 if k in (-10, 0, 10) else (1.0 if k % 5 == 0 else 0.65)
        lw = 0.75 if k in (-10, 0, 10) else 0.40
        ax.plot([xr - tlen, xr], [yk, yk], color=fs.C_INK if k in (-10, 0, 10) else fs.C_GREY, lw=lw, zorder=4)

    ax.text(xr - 2.2, yt, "+1", fontsize=6.8, color=fs.C_INK, ha="right", va="center")
    ax.text(xr - 2.2, ym, "0", fontsize=6.8, color=fs.C_INK, ha="right", va="center")
    ax.text(xr - 2.2, yb, r"$-1$", fontsize=6.8, color=fs.C_INK, ha="right", va="center")

    bar_x = xr + 4.4
    bar_w = 4.2
    ax.add_patch(
        Rectangle(
            (bar_x, ym),
            bar_w,
            half_span,
            facecolor=fs.C_CRIMSON_LIGHT,
            edgecolor=fs.C_CRIMSON,
            linewidth=0.85,
            zorder=5,
        )
    )
    ax.plot([xr + 0.8, bar_x + bar_w + 1.6], [yt, yt], color=fs.C_CRIMSON, lw=0.75, ls="--", zorder=6)
    ax.text(bar_x + bar_w + 2.0, yt - 0.3, r"$M_{\max}\!\sim\!C_p$", fontsize=7.0, color=fs.C_CRIMSON, ha="left", va="top")

    # Normalized objective couplings |J_tilde| < 1/(2L) snapping to zero.
    for jx, jh in ((bar_x + 8.0, 0.88), (bar_x + 11.4, -0.74), (bar_x + 14.8, 0.62)):
        y_start = ym if jh >= 0 else ym + jh
        ax.add_patch(
            Rectangle(
                (jx, y_start),
                2.2,
                abs(jh),
                facecolor=fs.C_BLUE,
                edgecolor=fs.C_BLUE,
                linewidth=0.45,
                zorder=6,
            )
        )

    arr = FancyArrowPatch(
        (bar_x + 17.8, ym + 3.4),
        (bar_x + 16.2, ym + 0.65),
        connectionstyle="arc3,rad=-0.28",
        arrowstyle="-|>",
        mutation_scale=7.0,
        color=fs.C_BLUE,
        lw=0.8,
        zorder=7,
    )
    ax.add_patch(arr)
    ax.text(bar_x + 10.6, ym + 5.0, r"$|\tilde{J}|\!<\!(2L)^{-1}$", fontsize=6.9, color=fs.C_BLUE, ha="left", va="center")

    arr_er = FancyArrowPatch(
        (bar_x + 12.5, ym - 1.25),
        (bar_x + 12.5, ym - 4.15),
        arrowstyle="-|>",
        mutation_scale=6.5,
        color=fs.C_CRIMSON,
        lw=0.8,
        zorder=7,
    )
    ax.add_patch(arr_er)
    ax.text(bar_x + 12.5, ym - 4.8, r"erased $\to 0$", fontsize=6.9, color=fs.C_CRIMSON, ha="center", va="top")


def _draw_channel_ii_barriers(ax: plt.Axes, x0: float, y0: float, w: float, h: float) -> None:
    """Channel (ii): Penalty/slack spectral mixing barrier vs penalty-free funnel (Sec. IV.B)."""
    ax.text(x0, y0 + h - 0.4, "(ii) Spectral barriers", fontsize=7.3, fontweight="bold", color=fs.C_INK, va="top")

    ax_x0, ax_x1 = x0 + 4.8, x0 + w - 2.2
    ax_y0, ax_y1 = y0 + 2.6, y0 + h - 5.6
    ax.add_patch(
        FancyArrowPatch(
            (ax_x0, ax_y0),
            (ax_x0, ax_y1 + 0.8),
            arrowstyle="-|>",
            mutation_scale=7.5,
            color=fs.C_INK,
            lw=0.75,
            zorder=4,
        )
    )
    ax.add_patch(
        FancyArrowPatch(
            (ax_x0, ax_y0),
            (ax_x1 + 0.6, ax_y0),
            arrowstyle="-|>",
            mutation_scale=7.5,
            color=fs.C_INK,
            lw=0.75,
            zorder=4,
        )
    )
    ax.text(ax_x0 - 1.4, ax_y1 - 0.6, r"$E$", fontsize=7.2, color=fs.C_INK, ha="right", va="center")

    t = np.linspace(0.04, 0.94, 240)
    xs = ax_x0 + t * (ax_x1 - ax_x0)
    span_y = ax_y1 - ax_y0

    t_gs = 0.84
    y_blue = np.where(
        t <= t_gs,
        0.18 + 0.34 * 0.5 * (1.0 + np.cos(np.pi * (t - 0.04) / (t_gs - 0.04))),
        0.18 + 5.8 * (t - t_gs) ** 2,
    )
    ys_blue = ax_y0 + y_blue * span_y

    y_red = (
        0.42
        + 0.50 * np.exp(-((t - 0.50) / 0.138) ** 2)
        + 0.13 * np.exp(-((t - 0.35) / 0.042) ** 2)
        + 0.12 * np.exp(-((t - 0.63) / 0.040) ** 2)
        - 0.18 * np.exp(-((t - 0.17) / 0.080) ** 2)
        - 0.24 * np.exp(-((t - t_gs) / 0.095) ** 2)
    )
    y_red = np.clip(y_red, 0.18, 0.94)
    ys_red = ax_y0 + y_red * span_y

    ax.fill_between(xs, ys_blue, ys_red, where=(ys_red > ys_blue), color=fs.C_CRIMSON_SOFT, alpha=0.85, zorder=2)
    ax.plot(xs, ys_red, color=fs.C_CRIMSON, lw=1.2, ls="--", zorder=5)
    ax.plot(xs, ys_blue, color=fs.C_BLUE, lw=1.35, ls="-", zorder=6)

    i_trap = int(np.argmin(np.abs(t - 0.17)))
    i_gs = int(np.argmin(np.abs(t - t_gs)))
    _draw_node(ax, xs[i_trap], ys_red[i_trap] + 0.7, r=1.05, facecolor=fs.C_CRIMSON, edgecolor="white", lw=0.6, zorder=8)
    _draw_node(ax, xs[i_gs], ys_blue[i_gs] + 0.45, r=1.05, facecolor=fs.C_BLUE, edgecolor="white", lw=0.6, zorder=8)

    i_pk = int(np.argmax(ys_red))
    x_arr = xs[i_pk] - 1.9
    ax.plot([xs[i_trap] + 1.0, x_arr + 1.2], [ys_red[i_trap], ys_red[i_trap]], color=fs.C_CRIMSON, lw=0.5, ls=":", zorder=4)
    ax.plot([x_arr - 0.4, xs[i_pk]], [ys_red[i_pk], ys_red[i_pk]], color=fs.C_CRIMSON, lw=0.5, ls=":", zorder=4)
    ax.add_patch(
        FancyArrowPatch(
            (x_arr, ys_red[i_trap]),
            (x_arr, ys_red[i_pk] - 0.2),
            arrowstyle="<->",
            mutation_scale=6.5,
            color=fs.C_CRIMSON,
            lw=0.8,
            zorder=7,
        )
    )
    ax.text(
        x_arr + 1.0,
        0.5 * (ys_red[i_pk] + ys_red[i_trap]) - 1.2,
        r"$\Delta E_{\mathrm{bar}}$",
        fontsize=6.9,
        color=fs.C_CRIMSON,
        ha="left",
        va="center",
        zorder=9,
    )
    ax.text(xs[i_trap], ax_y0 + 1.0, "trapped", fontsize=6.8, color=fs.C_CRIMSON, ha="center", va="bottom")
    i_lbl = int(np.argmin(np.abs(t - 0.14)))
    ax.text(xs[i_lbl] + 0.6, ys_blue[i_lbl] + 1.6, r"$C_p\!\equiv\!0$", fontsize=6.9, color=fs.C_BLUE, ha="center", va="bottom")


def _draw_channel_iii_pegasus(ax: plt.Axes, x0: float, y0: float, w: float, h: float) -> None:
    """Channel (iii): Sparse minor-embedding chain break (7q broken vs 2q intact, Sec. V.C)."""
    ax.text(x0, y0 + h - 0.4, "(iii) Sparse chain breaks", fontsize=7.3, fontweight="bold", color=fs.C_INK, va="top")

    gx0, gy0 = x0 + 3.0, y0 + 7.4
    dx, dy = 6.2, 4.5
    cols, rows = 6, 4
    nodes = {}
    for c in range(cols):
        for r in range(rows):
            ox = 0.85 if (r % 2 == 1) else 0.0
            nodes[(c, r)] = (gx0 + c * dx + ox, gy0 + r * dy)

    for c in range(cols):
        for r in range(rows):
            x1, y1 = nodes[(c, r)]
            if c + 1 < cols:
                x2, y2 = nodes[(c + 1, r)]
                ax.plot([x1, x2], [y1, y2], color=fs.C_GREY_LIGHT, lw=0.6, zorder=1)
            if r + 1 < rows:
                x2, y2 = nodes[(c, r + 1)]
                ax.plot([x1, x2], [y1, y2], color=fs.C_GREY_LIGHT, lw=0.6, zorder=1)
            if c + 1 < cols and r + 1 < rows and (c + r) % 2 == 0:
                x2, y2 = nodes[(c + 1, r + 1)]
                ax.plot([x1, x2], [y1, y2], color=fs.C_GREY_FAINT, lw=0.48, zorder=1)
            _draw_node(ax, x1, y1, r=0.82, facecolor="white", edgecolor=fs.C_GREY_LIGHT, lw=0.58, zorder=3)

    chain_red = [(0, 3), (1, 3), (1, 2), (2, 2), (2, 1), (3, 1), (3, 2)]
    for k in range(len(chain_red) - 1):
        p1, p2 = nodes[chain_red[k]], nodes[chain_red[k + 1]]
        if k == 3:
            mx, my = 0.5 * (p1[0] + p2[0]), 0.5 * (p1[1] + p2[1])
            ax.plot(
                [p1[0], p1[0] + 0.22 * (p2[0] - p1[0])],
                [p1[1], p1[1] + 0.22 * (p2[1] - p1[1])],
                color=fs.C_CRIMSON,
                lw=1.5,
                zorder=6,
            )
            ax.plot(
                [p2[0] - 0.22 * (p2[0] - p1[0]), p2[0]],
                [p2[1] - 0.22 * (p2[1] - p1[1]), p2[1]],
                color=fs.C_CRIMSON,
                lw=1.5,
                zorder=6,
            )
            zx = [mx - 1.7, mx - 0.5, mx + 0.5, mx + 1.7]
            zy = [my + 0.65, my - 0.75, my + 0.75, my - 0.65]
            ax.plot(zx, zy, color=fs.C_CRIMSON, lw=1.05, zorder=9)
        else:
            ax.plot([p1[0], p2[0]], [p1[1], p2[1]], color=fs.C_CRIMSON, lw=1.55, zorder=6)

    for idx, key in enumerate(chain_red):
        x, y = nodes[key]
        fc = fs.C_CRIMSON if idx <= 3 else fs.C_CRIMSON_SOFT
        _draw_node(ax, x, y, r=1.18, facecolor=fc, edgecolor=fs.C_CRIMSON, lw=0.9, zorder=8)

    chain_blue = [(4, 2), (5, 2)]
    p1, p2 = nodes[chain_blue[0]], nodes[chain_blue[1]]
    ax.plot([p1[0], p2[0]], [p1[1], p2[1]], color=fs.C_BLUE, lw=1.8, zorder=6)
    for key in chain_blue:
        x, y = nodes[key]
        _draw_node(ax, x, y, r=1.22, facecolor=fs.C_BLUE, edgecolor="white", lw=0.65, zorder=8)

    ax.text(gx0 - 0.2, y0 + 1.3, r"7q break ($\alpha_F$ weak)", fontsize=6.9, color=fs.C_CRIMSON, ha="left", va="bottom")
    ax.text(0.5 * (p1[0] + p2[0]), y0 + 1.3, "2q intact", fontsize=6.9, color=fs.C_BLUE, ha="center", va="bottom")


def _draw_channel_iv_heavyhex(ax: plt.Axes, x0: float, y0: float, w: float, h: float) -> None:
    """Channel (iv): Heavy-Hex SWAP routing overhead (3 SWAPs vs 1 native edge, Sec. VI.B)."""
    ax.text(x0, y0 + h - 0.4, "(iv) Heavy-Hex routing", fontsize=7.3, fontweight="bold", color=fs.C_INK, va="top")

    R = 7.8
    cy = y0 + 13.8
    cx1 = x0 + 12.2
    cx2 = cx1 + math.sqrt(3.0) * R

    def hex_vertices(cx: float, cy_in: float) -> list[tuple[float, float]]:
        return [
            (cx + R * math.cos(math.radians(a)), cy_in + R * math.sin(math.radians(a)))
            for a in (90, 30, -30, -90, -150, 150)
        ]

    v1 = hex_vertices(cx1, cy)
    v2 = hex_vertices(cx2, cy)

    def draw_hex_scaffold(verts: list[tuple[float, float]]) -> list[tuple[float, float]]:
        mids = []
        for k in range(6):
            p1, p2 = verts[k], verts[(k + 1) % 6]
            ax.plot([p1[0], p2[0]], [p1[1], p2[1]], color=fs.C_GREY_LIGHT, lw=0.85, zorder=1)
            mids.append((0.5 * (p1[0] + p2[0]), 0.5 * (p1[1] + p2[1])))
        for p in verts:
            _draw_node(ax, p[0], p[1], r=0.98, facecolor="white", edgecolor=fs.C_GREY, lw=0.65, zorder=3)
        for m in mids:
            _draw_node(ax, m[0], m[1], r=0.80, facecolor=fs.C_BG, edgecolor=fs.C_GREY, lw=0.55, zorder=3)
        return mids

    m1 = draw_hex_scaffold(v1)
    m2 = draw_hex_scaffold(v2)

    red_path = [v1[4], m1[4], v1[5], m1[5], v1[0]]
    for k in range(len(red_path) - 1):
        p1, p2 = red_path[k], red_path[k + 1]
        ax.plot([p1[0], p2[0]], [p1[1], p2[1]], color=fs.C_CRIMSON, lw=1.45, ls="--", zorder=5)

    _draw_node(ax, red_path[0][0], red_path[0][1], r=1.22, facecolor=fs.C_CRIMSON, edgecolor="white", lw=0.65, zorder=9)
    _draw_node(ax, red_path[-1][0], red_path[-1][1], r=1.22, facecolor=fs.C_CRIMSON, edgecolor="white", lw=0.65, zorder=9)
    for hop in red_path[1:-1]:
        _draw_node(ax, hop[0], hop[1], r=1.02, facecolor=fs.C_CRIMSON_SOFT, edgecolor=fs.C_CRIMSON, lw=0.85, zorder=8)
        s = 0.42
        ax.plot([hop[0] - s, hop[0] + s], [hop[1] - s, hop[1] + s], color=fs.C_CRIMSON, lw=0.72, zorder=10)
        ax.plot([hop[0] - s, hop[0] + s], [hop[1] + s, hop[1] - s], color=fs.C_CRIMSON, lw=0.72, zorder=10)

    bp1, bp2 = v2[1], m2[1]
    ax.plot([bp1[0], bp2[0]], [bp1[1], bp2[1]], color=fs.C_BLUE, lw=1.95, zorder=6)
    _draw_node(ax, bp1[0], bp1[1], r=1.10, facecolor=fs.C_BLUE, edgecolor="white", lw=0.5, zorder=9)
    _draw_node(ax, bp2[0], bp2[1], r=1.02, facecolor=fs.C_BLUE, edgecolor="white", lw=0.5, zorder=9)

    ax.text(cx1 + 0.5, cy - 0.3, "3 SWAPs", fontsize=6.9, color=fs.C_CRIMSON, ha="center", va="center")
    ax.text(cx2 - 0.4, cy + 0.4, "1 native", fontsize=6.9, color=fs.C_BLUE, ha="center", va="center")
    ax.text(0.5 * (cx1 + cx2), y0 + 1.3, r"noise: $p_{2q},\,p_{\mathrm{ro}}$", fontsize=6.9, color=fs.C_GREY, ha="center", va="bottom")


def _draw_zone_b(ax: plt.Axes) -> None:
    """Four coupled hardware failure channels arranged on a 2x2 grid."""
    bx = 85.2
    ax.text(
        bx,
        69.4,
        "(b)  Four coupled failure channels",
        fontsize=8.2,
        fontweight="bold",
        color=fs.C_INK,
        va="top",
        ha="left",
    )

    col_w = 44.5
    row_h = 30.2
    x_left = bx
    x_right = bx + col_w + 2.5
    y_top = 34.4
    y_bot = 2.0

    ax.plot([bx, 176.2], [33.4, 33.4], color=fs.C_GREY_FAINT, lw=0.55, zorder=1)
    ax.plot([bx + col_w + 1.0, bx + col_w + 1.0], [2.2, 64.5], color=fs.C_GREY_FAINT, lw=0.55, zorder=1)

    _draw_channel_i_dac(ax, x_left, y_top, col_w, row_h)
    _draw_channel_ii_barriers(ax, x_right, y_top, col_w, row_h)
    _draw_channel_iii_pegasus(ax, x_left, y_bot, col_w, row_h)
    _draw_channel_iv_heavyhex(ax, x_right, y_bot, col_w, row_h)


def build_fig01() -> Path:
    fig = fs.make_fig(W_MM, H_MM, constrained=False)
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
    ax.set_xlim(0.0, W_MM)
    ax.set_ylim(0.0, H_MM)
    ax.set_aspect("equal")
    ax.axis("off")

    ax.plot([82.8, 82.8], [2.2, 69.5], color=fs.C_GREY_LIGHT, lw=0.55, zorder=1)

    _draw_zone_a(ax)
    _draw_zone_b(ax)

    pdf_path = fs.save_pdf(fig, "fig01_compilation_physics")
    plt.close(fig)
    return pdf_path


def main() -> None:
    pdf_path = build_fig01()
    print(f"Saved: {pdf_path.name}")


if __name__ == "__main__":
    main()
