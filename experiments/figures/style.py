"""Unified Physical Review Applied (APS REVTeX 4.2) figure style and PDF export.

Enforces two-column print dimensions (86.0 mm single-column, 178.0 mm two-column),
STIXGeneral / Type 42 vector typography, outward ticks, and semantic colorblind-safe
palette across Figs. 1-9 and Supplemental Material Figs. S1-S3.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import matplotlib as mpl

if "matplotlib.pyplot" not in sys.modules:
    mpl.use("Agg")

import matplotlib.pyplot as plt

FIGURES_DIR = Path(__file__).resolve().parent
REPO_ROOT = FIGURES_DIR.parents[1]
DATA_RUNS_DIR = REPO_ROOT / "data" / "runs"
OUT_DIR = FIGURES_DIR / "out"

MM_TO_IN = 1.0 / 25.4

PALETTE: dict[str, Any] = {
    "venue": "Physical Review Applied (APS REVTeX 4.2, two-column reprint)",
    "widths_mm": {
        "one_col": 86.0,
        "two_col": 178.0,
        "two_panel_half": 86.0,
        "three_panel_third": 57.0,
    },
    "typography": {
        "font_family": "STIXGeneral",
        "font_fallbacks": ["STIXGeneral", "STIX Two Text", "Times New Roman", "Times"],
        "mathtext_fontset": "stix",
        "pdf_fonttype": 42,
        "axis_label_pt": 8.0,
        "tick_label_pt": 7.2,
        "direct_label_pt": 7.3,
        "annotation_pt": 7.2,
        "panel_letter_pt": 9.0,
        "min_pt": 6.5,
        "max_pt": 9.5,
    },
    "colors": {
        "hero_blue": "#1F5A8A",
        "hero_blue_light": "#D9E6F0",
        "hero_blue_soft": "#EBF2F7",
        "dw_ochre": "#B86B1A",
        "dw_ochre_light": "#F2E2CE",
        "dw_ochre_soft": "#FAF3EA",
        "oh_crimson": "#A62C2B",
        "oh_crimson_light": "#F0D6D6",
        "oh_crimson_soft": "#F9EFEF",
        "secondary_slate": "#5C5470",
        "secondary_slate_light": "#E3E0EA",
        "charcoal": "#2B2D2F",
        "grey_mid": "#7A8288",
        "grey_light": "#D4D8DC",
        "grey_faint": "#E5E8EC",
        "grey_bg": "#F4F6F8",
        "white": "#FFFFFF",
    },
    "series": {
        "twospin": {
            "label": "Two-spin",
            "color": "#1F5A8A",
            "linestyle": "-",
            "marker": "o",
            "mfc": "#1F5A8A",
            "lw": 1.4,
        },
        "sparse_admm": {
            "label": "Sparse ADMM",
            "color": "#1F5A8A",
            "linestyle": "-",
            "marker": "o",
            "mfc": "#1F5A8A",
            "lw": 1.4,
        },
        "dw": {
            "label": "Domain-Wall",
            "color": "#B86B1A",
            "linestyle": "-.",
            "marker": "s",
            "mfc": "#B86B1A",
            "lw": 1.3,
        },
        "oh": {
            "label": "One-Hot",
            "color": "#A62C2B",
            "linestyle": "--",
            "marker": "^",
            "mfc": "#A62C2B",
            "lw": 1.3,
        },
        "al_qubo": {
            "label": "AL-QUBO",
            "color": "#A62C2B",
            "linestyle": "--",
            "marker": "v",
            "mfc": "#A62C2B",
            "lw": 1.3,
        },
        "secondary": {
            "label": "Secondary",
            "color": "#5C5470",
            "linestyle": ":",
            "marker": "D",
            "mfc": "#5C5470",
            "lw": 1.2,
        },
        "classical": {
            "label": "Classical",
            "color": "#2B2D2F",
            "linestyle": "-",
            "marker": "x",
            "mfc": "#2B2D2F",
            "lw": 1.1,
        },
    },
    "colormaps": {
        "sequential_preferred": "batlow",
        "sequential_fallback": "cividis",
        "diverging_preferred": "vik",
        "diverging_fallback": "RdBu_r",
    },
    "axes": {
        "linewidth": 0.65,
        "tick_direction": "out",
        "tick_major_size": 3.0,
        "tick_minor_size": 1.6,
        "tick_major_width": 0.6,
        "hide_top_right": True,
        "grid": False,
        "legend_frameon": False,
    },
}

COLORS: dict[str, str] = PALETTE["colors"]
SERIES: dict[str, dict[str, Any]] = PALETTE["series"]
TYPO: dict[str, Any] = PALETTE["typography"]
WIDTHS_MM: dict[str, float] = PALETTE["widths_mm"]

C_BLUE = COLORS["hero_blue"]
C_BLUE_LIGHT = COLORS["hero_blue_light"]
C_BLUE_SOFT = COLORS["hero_blue_soft"]
C_OCHRE = COLORS["dw_ochre"]
C_OCHRE_LIGHT = COLORS["dw_ochre_light"]
C_OCHRE_SOFT = COLORS["dw_ochre_soft"]
C_CRIMSON = COLORS["oh_crimson"]
C_CRIMSON_LIGHT = COLORS["oh_crimson_light"]
C_CRIMSON_SOFT = COLORS["oh_crimson_soft"]
C_SLATE = COLORS["secondary_slate"]
C_SLATE_LIGHT = COLORS["secondary_slate_light"]
C_INK = COLORS["charcoal"]
C_GREY = COLORS["grey_mid"]
C_GREY_LIGHT = COLORS["grey_light"]
C_GREY_FAINT = COLORS["grey_faint"]
C_BG = COLORS["grey_bg"]
C_WHITE = COLORS["white"]


def load_run_json(filename: str) -> dict[str, Any]:
    """Load a shipped benchmark aggregate JSON from data/runs/."""
    path = DATA_RUNS_DIR / filename
    return json.loads(path.read_text(encoding="utf-8"))


def get_2d_cmap(diverging: bool = False):
    """Perceptually uniform 2D colormap (cmcrameri batlow/vik if available, else cividis/RdBu_r)."""
    try:
        import cmcrameri.cm as cmc  # type: ignore
        return cmc.vik if diverging else cmc.batlow
    except Exception:
        name = (
            PALETTE["colormaps"]["diverging_fallback"]
            if diverging
            else PALETTE["colormaps"]["sequential_fallback"]
        )
        return mpl.colormaps[name]


def apply_style() -> None:
    """Apply APS REVTeX 4.2 serif typography, ink, and outward-tick rcParams."""
    ax_cfg = PALETTE["axes"]
    mpl.rcParams.update({
        "font.family": "serif",
        "font.serif": TYPO["font_fallbacks"],
        "mathtext.fontset": TYPO["mathtext_fontset"],
        "mathtext.rm": "STIXGeneral",
        "mathtext.it": "STIXGeneral:italic",
        "mathtext.bf": "STIXGeneral:bold",
        "pdf.fonttype": TYPO["pdf_fonttype"],
        "ps.fonttype": TYPO["pdf_fonttype"],
        "svg.fonttype": "none",
        "font.size": TYPO["direct_label_pt"],
        "axes.labelsize": TYPO["axis_label_pt"],
        "axes.titlesize": TYPO["axis_label_pt"],
        "xtick.labelsize": TYPO["tick_label_pt"],
        "ytick.labelsize": TYPO["tick_label_pt"],
        "legend.fontsize": TYPO["tick_label_pt"],
        "text.color": C_INK,
        "axes.labelcolor": C_INK,
        "axes.edgecolor": C_INK,
        "axes.linewidth": ax_cfg["linewidth"],
        "axes.spines.top": not ax_cfg["hide_top_right"],
        "axes.spines.right": not ax_cfg["hide_top_right"],
        "axes.grid": ax_cfg["grid"],
        "xtick.color": C_INK,
        "ytick.color": C_INK,
        "xtick.direction": ax_cfg["tick_direction"],
        "ytick.direction": ax_cfg["tick_direction"],
        "xtick.major.size": ax_cfg["tick_major_size"],
        "ytick.major.size": ax_cfg["tick_major_size"],
        "xtick.minor.size": ax_cfg["tick_minor_size"],
        "ytick.minor.size": ax_cfg["tick_minor_size"],
        "xtick.major.width": ax_cfg["tick_major_width"],
        "ytick.major.width": ax_cfg["tick_major_width"],
        "xtick.minor.width": 0.45,
        "ytick.minor.width": 0.45,
        "xtick.major.pad": 2.5,
        "ytick.major.pad": 2.5,
        "axes.labelpad": 3.0,
        "legend.frameon": ax_cfg["legend_frameon"],
        "legend.handlelength": 1.6,
        "legend.handletextpad": 0.45,
        "legend.borderaxespad": 0.3,
        "lines.linewidth": 1.3,
        "lines.markersize": 4.2,
        "patch.linewidth": 0.65,
        "savefig.dpi": 300,
        "savefig.facecolor": "white",
        "figure.facecolor": "white",
        "axes.facecolor": "white",
    })


def make_fig(
    w_mm: float,
    h_mm: float,
    constrained: bool = False,
    **kwargs: Any,
) -> plt.Figure:
    """Create a Matplotlib Figure with exact physical print dimensions (w_mm x h_mm)."""
    apply_style()
    fig_kwargs: dict[str, Any] = {
        "figsize": (w_mm * MM_TO_IN, h_mm * MM_TO_IN),
    }
    if constrained:
        fig_kwargs["layout"] = "constrained"
    fig_kwargs.update(kwargs)
    return plt.figure(**fig_kwargs)


def style_ax(
    ax: plt.Axes,
    keep_top: bool = False,
    keep_right: bool = False,
    faint_ygrid: bool = False,
    faint_xgrid: bool = False,
) -> plt.Axes:
    """Apply APS spine weights, outward ticks, and optional faint reference grid."""
    ax.spines["top"].set_visible(keep_top)
    ax.spines["right"].set_visible(keep_right)
    ax.spines["left"].set_linewidth(PALETTE["axes"]["linewidth"])
    ax.spines["bottom"].set_linewidth(PALETTE["axes"]["linewidth"])
    ax.spines["left"].set_color(C_INK)
    ax.spines["bottom"].set_color(C_INK)
    ax.tick_params(
        which="major",
        direction="out",
        length=PALETTE["axes"]["tick_major_size"],
        width=PALETTE["axes"]["tick_major_width"],
        colors=C_INK,
        labelsize=TYPO["tick_label_pt"],
    )
    ax.tick_params(
        which="minor",
        direction="out",
        length=PALETTE["axes"]["tick_minor_size"],
        width=0.45,
        colors=C_INK,
    )
    if faint_ygrid:
        ax.yaxis.grid(True, color=C_GREY_FAINT, linewidth=0.5, zorder=0)
        ax.set_axisbelow(True)
    if faint_xgrid:
        ax.xaxis.grid(True, color=C_GREY_FAINT, linewidth=0.5, zorder=0)
        ax.set_axisbelow(True)
    return ax


def save_pdf(fig: plt.Figure, out_name: str | Path) -> Path:
    """Export exact-dimension vector PDF to experiments/figures/out/ at 1:1 print scale."""
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    target = Path(out_name)
    if not target.is_absolute():
        target = OUT_DIR / target
    pdf_path = target.with_suffix(".pdf")
    pdf_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(pdf_path, format="pdf")
    return pdf_path


save_panel = save_pdf
