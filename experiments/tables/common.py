"""Shared loaders and numerical formatters for paper table reproduction scripts
(Main Text Tables I-II; Supplemental Material Tables S1-S6).
"""
from __future__ import annotations

import json
import math
import sys
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path
from typing import Any, Sequence

REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_RUNS_DIR = REPO_ROOT / "data" / "runs"


def ensure_repo_on_path() -> None:
    root_str = str(REPO_ROOT)
    if root_str not in sys.path:
        sys.path.insert(0, root_str)


def parse_latex_flag(argv: Sequence[str] | None = None) -> bool:
    args = list(sys.argv[1:] if argv is None else argv)
    return "--latex" in args


def load_run_json(filename: str) -> dict[str, Any]:
    path = DATA_RUNS_DIR / filename
    return json.loads(path.read_text(encoding="utf-8"))


def fmt_fixed(value: float, digits: int) -> str:
    q = Decimal(1) if digits == 0 else Decimal(10) ** (-digits)
    dec = Decimal(f"{float(value):.12g}").quantize(q, rounding=ROUND_HALF_UP)
    return f"{dec}"


def fmt_int(value: float | int, latex_math: bool = False, half_up: bool = False) -> str:
    if half_up:
        n = int(Decimal(f"{float(value):.12g}").quantize(Decimal(1), rounding=ROUND_HALF_UP))
    else:
        n = int(round(float(value)))
    text = f"{n:,}"
    if latex_math:
        return f"${text.replace(',', '{,}')}$"
    return text


def fmt_pct(fraction: float, digits: int = 1, latex: bool = False) -> str:
    val = f"{float(fraction) * 100.0:.{digits}f}"
    return f"${val}\\%$" if latex else f"{val}%"


def fmt_pm(mean: float, std: float, digits: int = 3, latex: bool = False) -> str:
    if latex:
        return f"${float(mean):.{digits}f} \\pm {float(std):.{digits}f}$"
    return f"{float(mean):.{digits}f} +/- {float(std):.{digits}f}"


def fmt_sci(value: float, digits: int = 2, latex: bool = False) -> str:
    exp = int(math.floor(math.log10(abs(float(value)))))
    mant = float(value) / (10.0 ** exp)
    if round(mant, digits) >= 10.0:
        mant /= 10.0
        exp += 1
    if latex:
        return f"${mant:.{digits}f}\\times 10^{{{exp}}}$"
    return f"{mant:.{digits}f}e{exp:+d}"


def fmt_dr_sig(value: float, latex: bool = False) -> str:
    val = float(value)
    if val >= 1e5:
        return fmt_sci(val, digits=2, latex=latex)
    if val >= 1e3:
        return f"{int(round(val)):,}"
    return f"{val:,.1f}"


def fmt_p(p_val: float | None, latex: bool = False) -> str:
    if p_val is None:
        return "---"
    val = float(p_val)
    if val >= 0.01:
        s = f"{val:.3f}"
        return f"${s}$" if latex else s
    if val >= 0.001:
        s = f"{val:.4f}"
        return f"${s}$" if latex else s
    return fmt_sci(val, digits=2, latex=latex)


def print_aligned_table(
    headers: Sequence[str],
    rows: Sequence[Sequence[str]],
    align: Sequence[str] | None = None,
) -> None:
    ncols = len(headers)
    col_align = list(align) if align is not None else ["<"] + [">"] * (ncols - 1)
    widths = [len(str(h)) for h in headers]
    for row in rows:
        if len(row) == ncols:
            for idx, cell in enumerate(row):
                widths[idx] = max(widths[idx], len(str(cell)))

    def _fmt_row(cells: Sequence[str]) -> str:
        parts = [f"{str(c):{col_align[i]}{widths[i]}}" for i, c in enumerate(cells)]
        return "  ".join(parts)

    header_line = _fmt_row(headers)
    rule = "-" * len(header_line)
    print(header_line)
    print(rule)
    for row in rows:
        if len(row) == 1 and row[0] == "__RULE__":
            print(rule)
        elif len(row) == 1:
            print(row[0])
        else:
            print(_fmt_row(row))
