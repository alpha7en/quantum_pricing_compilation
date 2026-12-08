"""Figure 2: Walsh-Hadamard truncation bound, Dominick's L = 20 retention, and qubit compression (Sec. III).

Produces three exact-width APS panels in `experiments/figures/out/` (each 57.0 x 55.0 mm):
  - `fig02a_walsh_bound.pdf`: Eq. (5) truncation bound across 220 brute-force instances,
    12 nonuniform POS price ladders, and the constructive tightness family [SM Eq. (S2)].
  - `fig02b_dominicks_l20.pdf`: Empirical profit retention Pi/Pi* at L = 20 across n = 540
    paired runs per encoding (K in {3, 5, 7}, Table I).
  - `fig02c_qubit_compression.pdf`: Physical qubits N_phys on Pegasus P16 and Zephyr Z15
    at M = 12 for K in {3, 5, 7, 16}.
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
from scipy.stats import gaussian_kde

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

import style as fs  # noqa: E402

W_MM = 57.0
H_MM = 55.0


def plot_fig02a_walsh_bound(walsh_data: dict[str, Any]) -> dict[str, Any]:
    """Panel (a): Truncation loss Delta Pi vs 2 ||Pi_hat^{(>=3)}||_1 [Eq. (5)]."""
    audit = walsh_data["walsh_bound_audit"]
    tight_rows = audit["tightness_constructive"]
    max_tight = max(tight_rows, key=lambda r: float(r["tightness_ratio"]))

    bf_pts = audit["bruteforce_points_220"]
    n_bf_total = int(audit["total_bruteforce_verified"])
    n_bf_viol = int(audit["total_bound_violations"])
    assert len(bf_pts) == n_bf_total == 220
    assert n_bf_viol == 0

    bf_pos = [p for p in bf_pts if float(p["bound_2_l1"]) > 1e-6 and float(p["profit_loss"]) > 1e-6]

    nonunif = walsh_data["nonuniform_pos_ladders"]
    pos_rows = nonunif["cases"]
    assert len(pos_rows) == 12
    assert int(nonunif["bound_violations"]) == 0

    fig = fs.make_fig(W_MM, H_MM)
    ax = fig.add_axes([0.235, 0.225, 0.720, 0.725])
    fs.style_ax(ax)

    xmin, xmax = 2.5e-2, 9.0e2
    ymin, ymax = 4.5e-4, 5.0e2

    # Forbidden half-plane Delta Pi > 2 ||Pi_hat^{(>=3)}||_1 [Eq. (5)].
    xs_diag = np.geomspace(xmin, xmax, 200)
    ax.fill_between(
        xs_diag,
        xs_diag,
        ymax,
        color=fs.C_CRIMSON_SOFT,
        alpha=0.80,
        zorder=1,
    )
    ax.plot(xs_diag, xs_diag, color=fs.C_INK, lw=0.9, ls="--", zorder=3)

    ax.scatter(
        [float(p["bound_2_l1"]) for p in bf_pos],
        [float(p["profit_loss"]) for p in bf_pos],
        s=8.5,
        marker="o",
        facecolors=fs.C_GREY_LIGHT,
        edgecolors=fs.C_GREY,
        linewidths=0.40,
        alpha=0.35,
        zorder=3,
        label="Brute-force (220)",
    )

    can_x, can_y = [], []
    opt_x, opt_y = [], []
    n_opt_exact_zero = 0
    for r in pos_rows:
        b_can = 2.0 * float(r["pi_ge3_can"])
        l_can = float(r["pi_opt"]) * (1.0 - float(r["clean_ratio_can"]))
        b_opt = 2.0 * float(r["pi_ge3_opt"])
        l_opt = float(r["pi_opt"]) * (1.0 - float(r["clean_ratio_opt"]))
        if l_can > 1e-6:
            can_x.append(b_can)
            can_y.append(l_can)
        if l_opt > 1e-6:
            opt_x.append(b_opt)
            opt_y.append(l_opt)
            if l_can > 1e-6:
                ax.plot(
                    [b_can, b_opt],
                    [l_can, l_opt],
                    color=fs.C_BLUE,
                    lw=0.65,
                    alpha=0.55,
                    zorder=4,
                )
        else:
            n_opt_exact_zero += 1

    ax.scatter(
        can_x,
        can_y,
        s=17,
        marker="s",
        facecolors="white",
        edgecolors=fs.C_OCHRE,
        linewidths=0.85,
        zorder=5,
        label="Canonical POS",
    )
    ax.scatter(
        opt_x,
        opt_y,
        s=20,
        marker="o",
        facecolors=fs.C_BLUE,
        edgecolors="white",
        linewidths=0.45,
        zorder=6,
        label="Surj-Opt",
    )

    tx = float(max_tight["bound_2_l1"])
    ty = float(max_tight["profit_loss"])
    ax.scatter(
        [tx],
        [ty],
        s=30,
        marker="D",
        facecolors=fs.C_CRIMSON,
        edgecolors="white",
        linewidths=0.55,
        zorder=7,
        label="Tightness",
    )

    ax.text(
        0.06,
        0.92,
        "0/220 viol.",
        transform=ax.transAxes,
        fontsize=7.2,
        color=fs.C_CRIMSON,
        ha="left",
        va="top",
        zorder=8,
    )
    ax.annotate(
        "0.999975",
        xy=(tx, ty),
        xytext=(0.14, 16.0),
        fontsize=6.9,
        color=fs.C_CRIMSON,
        ha="left",
        va="center",
        arrowprops=dict(
            arrowstyle="-",
            color=fs.C_CRIMSON,
            lw=0.6,
            shrinkA=1.5,
            shrinkB=3.0,
        ),
        zorder=8,
    )
    ax.text(
        18.0,
        165.0,
        r"$y = x$",
        fontsize=7.2,
        color=fs.C_INK,
        ha="left",
        va="center",
        zorder=8,
    )
    ax.text(
        0.04,
        0.03,
        rf"{n_opt_exact_zero}/{len(pos_rows)} Surj-Opt: $\Delta\Pi=0$",
        transform=ax.transAxes,
        fontsize=6.6,
        color=fs.C_BLUE,
        ha="left",
        va="bottom",
        zorder=8,
    )

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(xmin, xmax)
    ax.set_ylim(ymin, ymax)

    ax.set_xticks([1e-1, 1e0, 1e1, 1e2])
    ax.set_yticks([1e-2, 1e-1, 1e0, 1e1, 1e2])
    ax.xaxis.set_minor_locator(mticker.LogLocator(base=10.0, subs=np.arange(2, 10) * 0.1, numticks=10))
    ax.yaxis.set_minor_locator(mticker.LogLocator(base=10.0, subs=np.arange(2, 10) * 0.1, numticks=10))
    ax.xaxis.set_minor_formatter(mticker.NullFormatter())
    ax.yaxis.set_minor_formatter(mticker.NullFormatter())

    ax.set_xlabel(r"$2\Vert\hat{\Pi}^{(\!\geq\!3)}\Vert_1$", fontsize=8.0, labelpad=4.2)
    ax.set_ylabel(r"Truncation loss $\Delta\Pi$", fontsize=8.0, labelpad=2.5)

    ax.legend(
        loc="lower right",
        bbox_to_anchor=(1.03, 0.08),
        fontsize=7.0,
        frameon=False,
        handletextpad=0.28,
        labelspacing=0.22,
        borderpad=0.1,
        borderaxespad=0.15,
        markerscale=0.88,
    )

    pdf_path = fs.save_pdf(fig, "fig02a_walsh_bound")
    plt.close(fig)
    return {
        "pdf": pdf_path.name,
        "n_bf": n_bf_total,
        "n_viol": n_bf_viol,
        "tightness": float(max_tight["tightness_ratio"]),
    }


def _reflected_kde_01(vals: np.ndarray, grid: np.ndarray, bw_scale: float = 0.85) -> np.ndarray:
    """Boundary-reflected kernel density estimator supported on [0, 1]."""
    v = np.asarray(vals, dtype=float)
    reflected = np.concatenate([v, -v, 2.0 - v])
    kde = gaussian_kde(reflected, bw_method="scott")
    kde.set_bandwidth(kde.factor * bw_scale)
    return kde(grid) * 3.0


def plot_fig02b_dominicks_l20(dom_data: dict[str, Any]) -> dict[str, Any]:
    """Panel (b): Dominick's L = 20 profit retention across n = 540 runs per encoding (Table I)."""
    target_encs = [
        ("surj_adj", "Surj-Adj", fs.C_BLUE, fs.C_BLUE_LIGHT),
        ("dw_nf", "DW-NF", fs.C_OCHRE, fs.C_OCHRE_LIGHT),
        ("oh_nf", "OH-NF", fs.C_CRIMSON, fs.C_CRIMSON_LIGHT),
    ]
    raw_by_enc: dict[str, list[float]] = {k: [] for k, _, _, _ in target_encs}
    feas_by_enc: dict[str, list[float]] = {k: [] for k, _, _, _ in target_encs}

    for cell in dom_data["cells_l20"]:
        if int(cell["K"]) in (3, 5, 7) and int(cell["L"]) == 20:
            enc = cell["encoding"]
            if enc in raw_by_enc:
                raw_by_enc[enc].extend(float(v) for v in cell["runs_profit_ratio"])
                feas_by_enc[enc].extend(float(v) for v in cell["runs_feasible"])

    for k, _, _, _ in target_encs:
        assert len(raw_by_enc[k]) == 540, f"Expected 540 runs for {k}, got {len(raw_by_enc[k])}"

    fig = fs.make_fig(W_MM, H_MM)
    ax = fig.add_axes([0.215, 0.225, 0.745, 0.725])
    fs.style_ax(ax, faint_ygrid=True)

    ax.axhline(0.0, color=fs.C_GREY_LIGHT, lw=0.6, ls=":", zorder=1)
    ax.axhline(1.0, color=fs.C_GREY_LIGHT, lw=0.6, ls=":", zorder=1)

    grid = np.linspace(0.0, 1.0, 240)
    rng = np.random.default_rng(42)
    means_out: dict[str, float] = {}

    for idx, (ekey, _, col, col_light) in enumerate(target_encs):
        vals = np.asarray(raw_by_enc[ekey], dtype=float)
        mean_v = float(np.mean(vals))
        med_v = float(np.median(vals))
        q25, q75 = float(np.percentile(vals, 25)), float(np.percentile(vals, 75))
        means_out[ekey] = mean_v

        # Right half: boundary-reflected KDE half-violin clipped to observed support.
        bw_sc = 0.65 if ekey == "surj_adj" else 0.70
        v_lo = max(0.0, float(np.min(vals)) - (0.03 if float(np.min(vals)) > 0.05 else 0.0))
        g_loc = grid[(grid >= v_lo) & (grid <= 1.0)]
        dens = _reflected_kde_01(vals, g_loc, bw_scale=bw_sc)
        dens_norm = 0.34 * dens / max(float(np.max(dens)), 1e-9)
        ax.fill_betweenx(
            g_loc,
            idx + 0.02,
            idx + 0.02 + dens_norm,
            facecolor=col_light,
            edgecolor=col,
            linewidth=0.85,
            alpha=0.92,
            zorder=3,
        )

        # Left half: deterministic jitter strip of all 540 per-run realizations.
        jitter = rng.uniform(-0.27, -0.05, size=len(vals))
        ax.scatter(
            idx + jitter,
            vals,
            s=2.4,
            marker="o",
            color=col,
            alpha=0.22,
            edgecolors="none",
            rasterized=False,
            zorder=2,
        )

        x_stat = idx + 0.02
        ax.plot([x_stat, x_stat], [q25, q75], color=fs.C_INK, lw=1.45, solid_capstyle="round", zorder=5)
        ax.plot([x_stat - 0.07, x_stat + 0.14], [med_v, med_v], color=fs.C_INK, lw=1.55, zorder=6)
        ax.scatter(
            [x_stat],
            [mean_v],
            s=19,
            marker="D",
            facecolors="white",
            edgecolors=fs.C_INK,
            linewidths=0.85,
            zorder=7,
        )

        ax.text(
            idx + 0.04,
            1.05,
            f"{mean_v:.3f}",
            fontsize=7.2,
            color=col,
            ha="center",
            va="bottom",
            zorder=8,
        )

    ax.annotate(
        "32%\ninfeas.",
        xy=(2.20, 0.06),
        xytext=(2.37, 0.35),
        fontsize=6.7,
        color=fs.C_CRIMSON,
        ha="center",
        va="center",
        arrowprops=dict(
            arrowstyle="->,head_width=0.14,head_length=0.22",
            color=fs.C_CRIMSON,
            lw=0.65,
            shrinkA=1.5,
            shrinkB=2.0,
        ),
        zorder=8,
    )

    ax.plot([-0.26, -0.06], [0.24, 0.24], color=fs.C_INK, lw=1.55, zorder=6)
    ax.text(0.00, 0.24, "Med.", fontsize=6.8, color=fs.C_INK, ha="left", va="center")
    ax.scatter([-0.16], [0.11], s=16, marker="D", facecolors="white", edgecolors=fs.C_INK, linewidths=0.85, zorder=7)
    ax.text(0.00, 0.11, "Mean", fontsize=6.8, color=fs.C_INK, ha="left", va="center")

    ax.set_xlim(-0.44, 2.68)
    ax.set_ylim(-0.05, 1.15)
    ax.set_xticks([0, 1, 2])
    ax.set_xticklabels(["Surj-Adj", "DW-NF", "OH-NF"], fontsize=7.2)
    ax.set_yticks([0.0, 0.25, 0.50, 0.75, 1.00])
    ax.set_yticklabels(["0.00", "0.25", "0.50", "0.75", "1.00"])
    ax.set_xlabel(r"Encoding ($L=20$, $n=540$)", fontsize=8.0, labelpad=3.5)
    ax.set_ylabel(r"Profit retention $\Pi/\Pi^*$", fontsize=8.0, labelpad=2.5)

    pdf_path = fs.save_pdf(fig, "fig02b_dominicks_l20")
    plt.close(fig)
    return {"pdf": pdf_path.name, "means": means_out}


def plot_fig02c_qubit_compression(walsh_data: dict[str, Any]) -> dict[str, Any]:
    """Panel (c): Minor-embedded physical qubits N_phys on Pegasus P16 and Zephyr Z15 (M = 12)."""
    m12 = walsh_data["minorminer_m12_sweep"]
    ks = [int(k) for k in m12["K_values"]]

    def _series(topo: str, enc: str) -> list[float]:
        by_k = {int(r["K"]): float(r["phys_qubits"]) for r in m12[topo][enc]}
        return [by_k[k] for k in ks]

    surj_p16 = _series("P16", "surj")
    surj_z15 = _series("Z15", "surj")
    dw_p16 = _series("P16", "dw_nf")
    dw_z15 = _series("Z15", "dw_nf")
    oh_p16 = _series("P16", "oh_nf")
    oh_z15 = _series("Z15", "oh_nf")

    ratio_dw_k16 = float(m12["ratios_k16"]["P16"]["dw_over_surj"])
    ratio_oh_k16 = float(m12["ratios_k16"]["P16"]["oh_over_surj"])

    fig = fs.make_fig(W_MM, H_MM)
    ax = fig.add_axes([0.235, 0.225, 0.725, 0.725])
    fs.style_ax(ax)

    series_cfg = [
        ("One-Hot", oh_p16, oh_z15, fs.C_CRIMSON, "--", "^"),
        ("Domain-Wall", dw_p16, dw_z15, fs.C_OCHRE, "-.", "s"),
        ("Surjective", surj_p16, surj_z15, fs.C_BLUE, "-", "o"),
    ]
    for _, yp, yz, col, ls, mk in series_cfg:
        ax.plot(
            ks,
            yz,
            color=col,
            lw=0.85,
            ls=ls,
            alpha=0.60,
            marker=mk,
            markersize=3.6,
            mfc="white",
            mec=col,
            mew=0.80,
            zorder=3,
        )
        ax.plot(
            ks,
            yp,
            color=col,
            lw=1.35,
            ls=ls,
            marker=mk,
            markersize=4.1,
            mfc=col,
            mec="white",
            mew=0.45,
            zorder=5,
        )

    ax.text(8.0, 540.0, "One-Hot", fontsize=7.2, color=fs.C_CRIMSON, ha="left", va="bottom", rotation=22)
    ax.text(8.8, 225.0, "DW", fontsize=7.2, color=fs.C_OCHRE, ha="left", va="top", rotation=20)
    ax.text(10.4, 47.0, "Surjective", fontsize=7.2, color=fs.C_BLUE, ha="center", va="top")

    # K = 16 compression ratio brackets on P16.
    x_dw = 16.55
    ax.plot(
        [16.20, x_dw, x_dw, 16.20],
        [surj_p16[-1], surj_p16[-1], dw_p16[-1], dw_p16[-1]],
        color=fs.C_OCHRE,
        lw=0.85,
        zorder=6,
    )
    ax.text(
        15.75,
        np.sqrt(surj_p16[-1] * dw_p16[-1]) * 0.94,
        f"{ratio_dw_k16:.1f}\u00d7",
        fontsize=6.9,
        color=fs.C_OCHRE,
        ha="right",
        va="center",
        zorder=7,
    )

    x_oh = 17.55
    ax.plot(
        [16.20, x_oh, x_oh, 16.20],
        [surj_p16[-1] * 0.96, surj_p16[-1] * 0.96, oh_p16[-1], oh_p16[-1]],
        color=fs.C_CRIMSON,
        lw=0.85,
        zorder=5,
    )
    ax.text(
        x_oh + 0.25,
        np.sqrt(surj_p16[-1] * oh_p16[-1]) * 1.15,
        f"{ratio_oh_k16:.1f}\u00d7",
        fontsize=6.9,
        color=fs.C_CRIMSON,
        ha="left",
        va="center",
        zorder=7,
    )

    h_p16 = ax.scatter([], [], s=18, marker="o", facecolors=fs.C_INK, edgecolors=fs.C_INK, label=r"$P_{16}$")
    h_z15 = ax.scatter([], [], s=18, marker="o", facecolors="white", edgecolors=fs.C_INK, linewidths=0.85, label=r"$Z_{15}$")
    ax.legend(
        handles=[h_p16, h_z15],
        loc="upper left",
        fontsize=7.0,
        frameon=False,
        handletextpad=0.25,
        labelspacing=0.22,
        borderpad=0.1,
        borderaxespad=0.25,
    )

    ax.set_yscale("log")
    ax.set_xlim(2.0, 21.8)
    ax.set_ylim(20.0, 1750.0)
    ax.set_xticks([3, 5, 7, 16])
    ax.set_xticklabels(["3", "5", "7", "16"])
    ax.set_yticks([30, 100, 300, 1000])
    ax.set_yticklabels(["30", "100", "300", r"$10^3$"])
    ax.yaxis.set_minor_locator(mticker.LogLocator(base=10.0, subs=np.arange(2, 10) * 0.1, numticks=10))
    ax.yaxis.set_minor_formatter(mticker.NullFormatter())

    ax.set_xlabel(r"Price tiers $K$ ($M=12$)", fontsize=8.0, labelpad=3.5)
    ax.set_ylabel(r"Physical qubits $N_{\mathrm{phys}}$", fontsize=8.0, labelpad=2.5)

    pdf_path = fs.save_pdf(fig, "fig02c_qubit_compression")
    plt.close(fig)
    return {
        "pdf": pdf_path.name,
        "ratio_dw": ratio_dw_k16,
        "ratio_oh": ratio_oh_k16,
    }


def main() -> None:
    walsh_data = fs.load_run_json("walsh_encodings.json")
    dom_data = fs.load_run_json("dominicks_l20_cells.json")
    ma = plot_fig02a_walsh_bound(walsh_data)
    mb = plot_fig02b_dominicks_l20(dom_data)
    mc = plot_fig02c_qubit_compression(walsh_data)
    print(f"Saved: {ma['pdf']} ({ma['n_bf']} BF, {ma['n_viol']} viol, tightness={ma['tightness']:.6f})")
    print(
        f"Saved: {mb['pdf']} (means: Surj-Adj={mb['means']['surj_adj']:.3f}, "
        f"DW-NF={mb['means']['dw_nf']:.3f}, OH-NF={mb['means']['oh_nf']:.3f})"
    )
    print(f"Saved: {mc['pdf']} (K=16 P16 ratios: DW={mc['ratio_dw']:.2f}x, OH={mc['ratio_oh']:.2f}x)")


if __name__ == "__main__":
    main()
