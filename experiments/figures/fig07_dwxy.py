"""Reproduce Fig. 7: native DW-XY mixer circuit, subspace invariance, and gradient masking
(Sec. VI.A, Eq. (10), SM Sec. S1.4, Eqs. (S17)-(S19)).

Outputs in experiments/figures/out/:
  - fig07a_dwxy_circuit_graph.pdf (78.0 x 60.0 mm): 3-qubit (K = 4) uniform DW state
    preparation, even-odd Trotterized DW-XY mixer layer, and S_DW transition graph.
  - fig07b_dwxy_leakage.pdf (46.0 x 60.0 mm): single-layer feasibility P_feas(beta)
    for exact DW-XY (<= 5.1e-15 leakage) versus naive nearest-neighbor XY (M = 3, K = 4).
  - fig07c_grad_masking_dla.pdf (48.0 x 60.0 mm): p = 6 gradient variance comparing
    feasible profit operator Pi_feas against encoded Hamiltonian H_enc, with single-SKU
    dynamical Lie algebra dimensions dim(g).
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, Ellipse, FancyArrowPatch, Patch, Rectangle

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

import style as fs  # noqa: E402

H_MM = 60.0
W_A_MM = 78.0
W_B_MM = 46.0
W_C_MM = 48.0

C_SLATE_MUTED = "#5E566E"


def _draw_gate_box(
    ax: plt.Axes,
    xc: float,
    yc: float,
    w: float,
    h: float,
    label: str,
    fc: str,
    ec: str,
    fontsize: float = 6.8,
    zorder: int = 8,
) -> None:
    rect = Rectangle(
        (xc - w / 2.0, yc - h / 2.0),
        w,
        h,
        facecolor=fc,
        edgecolor=ec,
        linewidth=0.8,
        zorder=zorder,
    )
    ax.add_patch(rect)
    ax.text(
        xc,
        yc,
        label,
        fontsize=fontsize,
        color=fs.C_INK,
        ha="center",
        va="center",
        zorder=zorder + 1,
    )


def _draw_ctrl_dot(
    ax: plt.Axes,
    x: float,
    y: float,
    color: str,
    filled: bool = True,
    r: float = 0.88,
    zorder: int = 10,
) -> None:
    ax.add_patch(
        Circle(
            (x, y),
            r,
            facecolor=color if filled else "white",
            edgecolor=color,
            linewidth=0.85,
            zorder=zorder,
        )
    )


def plot_fig07a_dwxy_circuit_graph() -> Path:
    """3-qubit (K = 4) uniform DW state preparation [SM Eq. (S18)], even-odd DW-XY
    mixer layer [Eq. (10)], and invariant K = 4 subspace transition graph [SM Eq. (S17)].
    """
    fig = fs.make_fig(W_A_MM, H_MM)
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
    ax.set_xlim(0.0, W_A_MM)
    ax.set_ylim(0.0, H_MM)
    ax.axis("off")

    y_u0, y_u1, y_u2 = 49.4, 41.0, 32.6
    x_wire0, x_wire1 = 10.6, 77.0

    ax.text(
        22.5,
        57.3,
        r"Prep $|\psi_{\mathrm{DW}}\rangle$ ($2$ CX)",
        fontsize=7.1,
        color=fs.C_BLUE,
        ha="center",
        va="center",
    )
    ax.text(
        57.3,
        57.3,
        r"Even–odd DW-$XY$",
        fontsize=7.1,
        color=fs.C_OCHRE,
        ha="center",
        va="center",
    )

    for xb0, xb1, col in ((11.6, 33.4, fs.C_BLUE_LIGHT), (38.2, 76.4, fs.C_OCHRE_LIGHT)):
        ax.plot([xb0, xb1], [54.8, 54.8], color=col, lw=0.85, zorder=2)

    for yw, qlbl in (
        (y_u0, r"$u_0\;|0\rangle$"),
        (y_u1, r"$u_1\;|0\rangle$"),
        (y_u2, r"$u_2\;|0\rangle$"),
    ):
        ax.plot([x_wire0, x_wire1], [yw, yw], color=fs.C_INK, lw=0.72, zorder=3)
        ax.text(
            x_wire0 - 1.1,
            yw,
            qlbl,
            fontsize=7.3,
            color=fs.C_INK,
            ha="right",
            va="center",
        )

    # (K - 2) = 2-CNOT uniform domain-wall state preparation [SM Eq. (S18)].
    w_ry, h_box = 8.2, 5.1
    x_p0, x_p1, x_p2 = 15.6, 22.5, 29.4

    _draw_gate_box(ax, x_p0, y_u0, w_ry, h_box, r"$R_Y(\theta_0)$", fs.C_BLUE_SOFT, fs.C_BLUE, fontsize=6.7)

    ax.plot([x_p1, x_p1], [y_u0, y_u1 + h_box / 2.0], color=fs.C_BLUE, lw=0.85, zorder=6)
    _draw_ctrl_dot(ax, x_p1, y_u0, fs.C_BLUE, filled=True)
    _draw_gate_box(ax, x_p1, y_u1, w_ry, h_box, r"$R_Y(\theta_1)$", fs.C_BLUE_SOFT, fs.C_BLUE, fontsize=6.7)

    ax.plot([x_p2, x_p2], [y_u1, y_u2 + h_box / 2.0], color=fs.C_BLUE, lw=0.85, zorder=6)
    _draw_ctrl_dot(ax, x_p2, y_u1, fs.C_BLUE, filled=True)
    _draw_gate_box(ax, x_p2, y_u2, w_ry, h_box, r"$R_Y(\theta_2)$", fs.C_BLUE_SOFT, fs.C_BLUE, fontsize=6.7)

    x_sep = 35.8
    ax.plot([x_sep, x_sep], [29.4, 54.6], color=fs.C_GREY, lw=0.65, ls="--", zorder=4)
    ax.text(
        x_sep,
        27.4,
        r"$C_{\mathrm{DW}}\!\equiv\!0$",
        fontsize=6.9,
        color=fs.C_INK,
        ha="center",
        va="center",
    )

    # Even-odd Trotterized DW-XY mixer layer [Eq. (10)]: boundary M_0, M_2 and interior M_1.
    w_m = 12.2
    x_m0, x_m2, x_m1 = 44.3, 57.1, 70.1
    ax.plot([63.6, 63.6], [29.6, 53.6], color=fs.C_GREY_LIGHT, lw=0.55, ls=":", zorder=2)

    ax.plot([x_m0, x_m0], [y_u0 - h_box / 2.0, y_u1], color=fs.C_OCHRE, lw=0.85, zorder=6)
    _draw_ctrl_dot(ax, x_m0, y_u1, fs.C_OCHRE, filled=False)
    _draw_gate_box(ax, x_m0, y_u0, w_m, h_box, r"$\exp(-i\beta M_0)$", fs.C_OCHRE_SOFT, fs.C_OCHRE, fontsize=6.6)

    ax.plot([x_m2, x_m2], [y_u1, y_u2 + h_box / 2.0], color=fs.C_OCHRE, lw=0.85, zorder=6)
    _draw_ctrl_dot(ax, x_m2, y_u1, fs.C_OCHRE, filled=True)
    _draw_gate_box(ax, x_m2, y_u2, w_m, h_box, r"$\exp(-i\beta M_2)$", fs.C_OCHRE_SOFT, fs.C_OCHRE, fontsize=6.6)

    ax.plot([x_m1, x_m1], [y_u0, y_u1 + h_box / 2.0], color=fs.C_OCHRE, lw=0.85, zorder=6)
    ax.plot([x_m1, x_m1], [y_u1 - h_box / 2.0, y_u2], color=fs.C_OCHRE, lw=0.85, zorder=6)
    _draw_ctrl_dot(ax, x_m1, y_u0, fs.C_OCHRE, filled=True)
    _draw_ctrl_dot(ax, x_m1, y_u2, fs.C_OCHRE, filled=False)
    _draw_gate_box(ax, x_m1, y_u1, w_m, h_box, r"$\exp(-i\beta M_1)$", fs.C_OCHRE_SOFT, fs.C_OCHRE, fontsize=6.6)
    ax.text(
        x_m1,
        28.3,
        r"$Z_0 Z_2$",
        fontsize=6.8,
        color=fs.C_OCHRE,
        ha="center",
        va="center",
    )

    ax.plot([2.0, 76.0], [24.6, 24.6], color=fs.C_GREY_FAINT, lw=0.6, zorder=1)

    # K = 4 monotonic state-space transition graph on S_DW.
    y_chain = 16.8
    xs_states = [10.8, 29.2, 47.6, 66.0]
    state_labels = [r"$|000\rangle$", r"$|100\rangle$", r"$|110\rangle$", r"$|111\rangle$"]
    ew, eh = 11.4, 5.5

    for idx, mlbl in enumerate((r"$M_0$", r"$M_1$", r"$M_2$")):
        x0 = xs_states[idx] + ew / 2.0 + 0.35
        x1 = xs_states[idx + 1] - ew / 2.0 - 0.35
        arr = FancyArrowPatch(
            (x0, y_chain),
            (x1, y_chain),
            arrowstyle="<->,head_length=2.7,head_width=1.7",
            color=fs.C_OCHRE,
            linewidth=1.15,
            zorder=5,
        )
        ax.add_patch(arr)
        ax.text(
            0.5 * (x0 + x1),
            y_chain + 4.0,
            mlbl,
            fontsize=6.9,
            color=fs.C_OCHRE,
            ha="center",
            va="center",
        )

    for xst, lbl in zip(xs_states, state_labels):
        ell = Ellipse(
            (xst, y_chain),
            width=ew,
            height=eh,
            facecolor=fs.C_OCHRE_SOFT,
            edgecolor=fs.C_OCHRE,
            linewidth=0.9,
            zorder=8,
        )
        ax.add_patch(ell)
        ax.text(xst, y_chain, lbl, fontsize=7.0, color=fs.C_INK, ha="center", va="center", zorder=9)

    ax.text(
        56.8,
        8.2,
        r"$\mathcal{S}_{\mathrm{DW}}$ invariant",
        fontsize=7.1,
        color=fs.C_OCHRE,
        ha="center",
        va="center",
    )

    # Forbidden leakage transition |100> -> |010> induced by unconstrained nearest-neighbor XY.
    x_leak = xs_states[1]
    y_leak = 5.4
    leak_arr = FancyArrowPatch(
        (x_leak, y_chain - eh / 2.0 - 0.35),
        (x_leak, y_leak + eh / 2.0 + 0.35),
        arrowstyle="->,head_length=2.9,head_width=1.8",
        color=fs.C_CRIMSON,
        linewidth=1.15,
        linestyle=(0, (2.6, 1.4)),
        zorder=6,
    )
    ax.add_patch(leak_arr)

    leak_ell = Ellipse(
        (x_leak, y_leak),
        width=ew,
        height=eh,
        facecolor="white",
        edgecolor=fs.C_CRIMSON,
        linewidth=0.95,
        linestyle=(0, (2.4, 1.3)),
        zorder=8,
    )
    ax.add_patch(leak_ell)
    ax.text(x_leak, y_leak, r"$|010\rangle$", fontsize=7.0, color=fs.C_CRIMSON, ha="center", va="center", zorder=9)

    ax.text(
        x_leak - 2.0,
        11.2,
        r"Naive $XY$ leak",
        fontsize=7.0,
        color=fs.C_CRIMSON,
        ha="right",
        va="center",
    )
    ax.text(
        x_leak + ew / 2.0 + 1.5,
        y_leak,
        r"$\notin \mathcal{S}_{\mathrm{DW}}$",
        fontsize=7.0,
        color=fs.C_CRIMSON,
        ha="left",
        va="center",
    )

    out_path = fs.save_pdf(fig, "fig07a_dwxy_circuit_graph")
    plt.close(fig)
    return out_path


def _exact_naive_xy_pfeas_curve(betas: np.ndarray, M: int = 3) -> np.ndarray:
    """Exact single-layer feasibility P_feas(beta) under unconstrained nearest-neighbor
    XY couplings (1/2)(X_r X_{r+1} + Y_r Y_{r+1}) acting on M independent K = 4 DW registers.
    """
    i2 = np.eye(2, dtype=np.complex128)
    x2 = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.complex128)
    y2 = np.array([[0.0, -1.0j], [1.0j, 0.0]], dtype=np.complex128)

    def _xy_hamiltonian(a: int, b: int) -> np.ndarray:
        def _op2(pauli: np.ndarray) -> np.ndarray:
            ops = [i2, i2, i2]
            ops[2 - a] = pauli
            ops[2 - b] = pauli
            return np.kron(np.kron(ops[0], ops[1]), ops[2])

        return 0.5 * (_op2(x2) + _op2(y2))

    eval01, evec01 = np.linalg.eigh(_xy_hamiltonian(0, 1))
    eval12, evec12 = np.linalg.eigh(_xy_hamiltonian(1, 2))
    psi0 = np.zeros(8, dtype=np.complex128)
    for idx in (0, 1, 3, 7):
        psi0[idx] = 0.5
    valid = np.array([i in (0, 1, 3, 7) for i in range(8)], dtype=bool)

    out = np.empty_like(betas, dtype=float)
    for i, beta in enumerate(betas):
        u01 = (evec01 * np.exp(-1.0j * beta * eval01)) @ evec01.conj().T
        u12 = (evec12 * np.exp(-1.0j * beta * eval12)) @ evec12.conj().T
        psi = u12 @ (u01 @ psi0)
        p1 = float(np.sum(np.abs(psi[valid]) ** 2))
        out[i] = p1 ** M
    return out


def plot_fig07b_dwxy_leakage(qaoa_data: dict[str, Any]) -> Path:
    inv = qaoa_data["dw_xy_subspace_invariance"]
    betas_meas = np.array(inv["betas"], dtype=float)
    dwxy_meas = np.array([inv["exact_dw_xy_P_feas"][f"{b:.1f}"] for b in betas_meas], dtype=float)
    naive_meas = np.array([inv["naive_raw_xy_P_feas"][f"{b:.1f}"] for b in betas_meas], dtype=float)
    min_naive = float(inv["min_naive_raw_xy_P_feas"])

    beta_grid = np.linspace(0.0, 1.2, 121)
    naive_grid = _exact_naive_xy_pfeas_curve(beta_grid, M=int(inv["M"]))
    check_pts = _exact_naive_xy_pfeas_curve(betas_meas, M=int(inv["M"]))
    if float(np.max(np.abs(check_pts - naive_meas))) >= 1e-12:
        raise RuntimeError("Analytical naive-XY curve mismatch against shipped run data.")

    fig = fs.make_fig(W_B_MM, H_MM)
    ax = fig.add_axes([0.245, 0.165, 0.72, 0.775])
    fs.style_ax(ax)

    ax.fill_between(
        beta_grid,
        naive_grid,
        1.0,
        facecolor=fs.C_CRIMSON_LIGHT,
        alpha=0.52,
        edgecolor="none",
        zorder=1,
    )

    ax.axhline(1.0, color=fs.C_GREY_LIGHT, lw=0.55, ls=":", zorder=2)

    ax.plot(beta_grid, np.ones_like(beta_grid), color=fs.C_OCHRE, lw=1.45, ls="-", zorder=5)
    ax.plot(
        betas_meas,
        dwxy_meas,
        linestyle="none",
        marker="s",
        markersize=3.6,
        markerfacecolor=fs.C_OCHRE,
        markeredgecolor="white",
        markeredgewidth=0.45,
        zorder=6,
    )

    ax.plot(beta_grid, naive_grid, color=fs.C_CRIMSON, lw=1.35, ls="--", zorder=5)
    ax.plot(
        betas_meas,
        naive_meas,
        linestyle="none",
        marker="^",
        markersize=4.1,
        markerfacecolor=fs.C_CRIMSON,
        markeredgecolor="white",
        markeredgewidth=0.45,
        zorder=6,
    )

    ax.text(
        0.04,
        1.055,
        r"DW-$XY$",
        fontsize=7.3,
        fontweight="bold",
        color=fs.C_OCHRE,
        ha="left",
        va="bottom",
    )
    ax.text(
        1.22,
        1.055,
        r"$\mathrm{leak}\leq 5.1\!\times\!10^{-15}$",
        fontsize=6.7,
        color=fs.C_INK,
        ha="right",
        va="bottom",
    )
    ax.text(
        0.92,
        0.67,
        r"$1 - P_{\mathrm{feas}}$",
        fontsize=7.0,
        color=fs.C_CRIMSON,
        ha="center",
        va="center",
    )
    ax.text(
        0.58,
        0.31,
        r"Naive $XY$",
        fontsize=7.3,
        fontweight="bold",
        color=fs.C_CRIMSON,
        ha="right",
        va="center",
    )
    ax.text(
        1.20,
        0.095,
        f"{min_naive:.3f}",
        fontsize=7.0,
        color=fs.C_CRIMSON,
        ha="right",
        va="center",
    )

    ax.set_xlim(-0.04, 1.26)
    ax.set_ylim(0.0, 1.17)
    ax.set_xticks([0.0, 0.3, 0.6, 0.9, 1.2])
    ax.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_xlabel(r"Mixer angle $\beta$", fontsize=8.0)
    ax.set_ylabel(r"Feasibility $P_{\mathrm{feas}}(\beta)$", fontsize=8.0)

    out_path = fs.save_pdf(fig, "fig07b_dwxy_leakage")
    plt.close(fig)
    return out_path


def plot_fig07c_grad_masking_dla(qaoa_data: dict[str, Any]) -> Path:
    p6 = qaoa_data["gradient_masking_m3_k4"]["p6"]
    dla = qaoa_data["single_sku_dla_k4"]

    rows = [
        {
            "key": "2-spin-WS-LP",
            "label": "Two-spin\nWS-LP",
            "color": fs.C_BLUE,
            "bar_fc": fs.C_BLUE,
            "bar_alpha": 0.88,
            "hatch": None,
            "penalized": False,
            "dla_str": "\u2014",
            "y": 5.90,
        },
        {
            "key": "2-spin-X",
            "label": "Two-spin\n$X$",
            "color": fs.C_BLUE,
            "bar_fc": fs.C_BLUE_LIGHT,
            "bar_alpha": 1.0,
            "hatch": None,
            "penalized": False,
            "dla_str": f"{dla['two_spin_full_2q_su4']}",
            "y": 4.82,
        },
        {
            "key": "DW-XY",
            "label": r"DW-$XY$",
            "color": fs.C_OCHRE,
            "bar_fc": fs.C_OCHRE,
            "bar_alpha": 0.88,
            "hatch": None,
            "penalized": False,
            "dla_str": f"{dla['DW_XY_subspace_soK']}, {dla['DW_XY_plus_Z_subspace_u1_suK']}",
            "y": 3.78,
        },
        {
            "key": "Simplotope-XY",
            "label": r"Simpl.-$XY$",
            "color": C_SLATE_MUTED,
            "bar_fc": C_SLATE_MUTED,
            "bar_alpha": 0.85,
            "hatch": None,
            "penalized": False,
            "dla_str": f"{dla['OH_ring_XY_full_2powK']}",
            "y": 2.78,
        },
        {
            "key": "DW-X",
            "label": r"DW-$X$",
            "color": fs.C_OCHRE,
            "bar_fc": fs.C_OCHRE_SOFT,
            "bar_alpha": 1.0,
            "hatch": "///",
            "penalized": True,
            "dla_str": f"{dla['DW_X_full_3q_su8']}",
            "y": 1.62,
        },
        {
            "key": "OH-X",
            "label": r"OH-$X$",
            "color": fs.C_CRIMSON,
            "bar_fc": fs.C_CRIMSON,
            "bar_alpha": 0.90,
            "hatch": None,
            "penalized": True,
            "dla_str": "\u2014",
            "y": -0.04,
        },
    ]

    fig = fs.make_fig(W_C_MM, H_MM)
    ax = fig.add_axes([0.275, 0.165, 0.535, 0.775])
    fs.style_ax(ax, faint_xgrid=True)

    xmin = 5.0e-6
    xmax = 1.0e-2
    ax.set_xscale("log")
    ax.set_xlim(xmin, xmax)
    ax.set_ylim(-0.62, 6.82)

    bar_h = 0.52
    ax.axhline(2.20, color=fs.C_GREY_LIGHT, lw=0.65, ls="--", zorder=2)

    for row in rows:
        stats = p6[row["key"]]
        v_pi = float(stats["var_grad_Pi_gamma0"]["mean"])
        v_pi_min = float(stats["var_grad_Pi_gamma0"]["min"])
        v_pi_max = float(stats["var_grad_Pi_gamma0"]["max"])
        v_h = float(stats["var_grad_H_gamma0"]["mean"])
        y = row["y"]

        ax.barh(
            y,
            v_pi - xmin,
            left=xmin,
            height=bar_h,
            color=row["bar_fc"],
            alpha=row["bar_alpha"],
            edgecolor=row["color"],
            linewidth=0.75,
            hatch=row["hatch"],
            zorder=4,
        )

        ax.plot([v_pi_min, v_pi_max], [y, y], color=fs.C_INK, lw=0.80, zorder=6)
        ax.plot([v_pi_min, v_pi_min], [y - 0.11, y + 0.11], color=fs.C_INK, lw=0.75, zorder=6)
        ax.plot([v_pi_max, v_pi_max], [y - 0.11, y + 0.11], color=fs.C_INK, lw=0.75, zorder=6)

        if row["penalized"]:
            ax.plot([v_pi, v_h], [y, y], color=row["color"], lw=0.85, ls=":", zorder=5)
            ax.plot(
                v_h,
                y,
                marker="D",
                markersize=4.1,
                markerfacecolor="white",
                markeredgecolor=row["color"],
                markeredgewidth=0.95,
                zorder=9,
            )

    oh_stats = p6["OH-X"]
    mask_pct = (
        1.0
        - float(oh_stats["var_grad_Pi_gamma0"]["mean"]) / float(oh_stats["var_grad_H_gamma0"]["mean"])
    ) * 100.0
    ax.text(
        4.6e-4,
        0.96,
        f"{mask_pct:.1f}% masked",
        fontsize=6.9,
        fontweight="bold",
        color=fs.C_CRIMSON,
        ha="center",
        va="center",
    )
    ax.text(
        4.6e-4,
        0.48,
        "(39.7\u201364.6\u00d7)",
        fontsize=6.8,
        color=fs.C_CRIMSON,
        ha="center",
        va="center",
    )

    handles = [
        Patch(facecolor=fs.C_GREY, edgecolor=fs.C_INK, lw=0.65, label=r"$\hat{\Pi}_{\mathrm{feas}}$"),
        Line2D(
            [0],
            [0],
            color="none",
            marker="D",
            markersize=3.8,
            markerfacecolor="white",
            markeredgecolor=fs.C_INK,
            markeredgewidth=0.9,
            label=r"$\hat{H}_{\mathrm{enc}}$",
        ),
    ]
    ax.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.48, 1.035),
        ncol=2,
        frameon=False,
        fontsize=7.0,
        columnspacing=0.9,
        handlelength=1.1,
        handletextpad=0.35,
    )

    x_dla_axes = 1.18
    ax.text(
        x_dla_axes,
        6.50,
        r"$\dim\mathfrak{g}$",
        transform=ax.get_yaxis_transform(),
        fontsize=7.3,
        color=fs.C_INK,
        ha="center",
        va="center",
        clip_on=False,
    )
    for row in rows:
        is_exp = row["key"] == "DW-X"
        ax.text(
            x_dla_axes,
            row["y"],
            row["dla_str"],
            transform=ax.get_yaxis_transform(),
            fontsize=7.1,
            fontweight="bold" if is_exp else "normal",
            color=fs.C_CRIMSON if is_exp else fs.C_INK,
            ha="center",
            va="center",
            clip_on=False,
        )

    ax.set_yticks([r["y"] for r in rows])
    ax.set_yticklabels([r["label"] for r in rows], fontsize=7.1, linespacing=1.15)
    ax.tick_params(axis="y", length=0, pad=2.8)
    ax.set_xticks([1e-5, 1e-4, 1e-3, 1e-2])
    ax.set_xticklabels([r"$10^{-5}$", r"$10^{-4}$", r"$10^{-3}$", r"$10^{-2}$"], fontsize=7.2)
    ax.minorticks_off()
    ax.set_xlabel(r"$\mathrm{Var}(\partial\langle\hat{\Pi}_{\mathrm{feas}}\rangle/\partial\gamma_0)$", fontsize=8.0)

    out_path = fs.save_pdf(fig, "fig07c_grad_masking_dla")
    plt.close(fig)
    return out_path


def main() -> None:
    qaoa_data = fs.load_run_json("qaoa_heavyhex.json")
    p_a = plot_fig07a_dwxy_circuit_graph()
    p_b = plot_fig07b_dwxy_leakage(qaoa_data)
    p_c = plot_fig07c_grad_masking_dla(qaoa_data)
    print(f"Generated {p_a}, {p_b}, {p_c}")


if __name__ == "__main__":
    main()
