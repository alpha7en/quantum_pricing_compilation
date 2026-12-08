"""Table II: Equal-wall-clock constrained pricing tournament (t = 2.0 s,
single-threaded CPU with preprocessing deducted, zero post-repair; n = 100
instances, M in {40, ..., 120}, m in {5, 8}, L = 20 analog noise; Main Text
Sec. V, Table II).

Usage:
    python -I experiments/tables/table02_admm.py [--latex]
"""
from __future__ import annotations

import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from experiments.tables.common import (
    fmt_dr_sig,
    fmt_int,
    fmt_pct,
    fmt_pm,
    load_run_json,
    parse_latex_flag,
    print_aligned_table,
)

ISING_ROWS = (
    ("Two-block ADMM", "admm_2block"),
    ("AL-QUBO", "al_qubo"),
    ("Unbal-QUBO", "unbal_qubo"),
    ("Slack-QUBO", "slack_qubo"),
)

CPU_ROWS = (
    ("Swap-SA (CPU)", "swap_sa"),
    ("Tabu (CPU)", "tabu"),
)


def _format_row(label: str, record: dict, is_cpu: bool, latex: bool) -> list[str]:
    edges = fmt_int(record["n_edges"]["mean"])
    dr_sig = "---" if is_cpu else fmt_dr_sig(record["dr_signal"]["mean"], latex=latex)
    feas = fmt_pct(record["feas_rate"], digits=1, latex=latex)
    gap_f = fmt_pm(record["feas_only_pct"]["mean"], record["feas_only_pct"]["std"], digits=2, latex=latex)
    gap_p = fmt_pm(record["pen100_pct"]["mean"], record["pen100_pct"]["std"], digits=2, latex=latex)
    return [label, edges, dr_sig, feas, gap_f, gap_p]


def main() -> None:
    latex = parse_latex_flag()
    data = load_run_json("admm_embedding.json")
    methods = data["tournament_2s_n100"]["methods"]

    plain_rows: list[list[str]] = []
    for label, key in ISING_ROWS:
        cells = _format_row(label, methods[key], is_cpu=False, latex=latex)
        if latex:
            print(" & ".join(cells) + r" \\")
        else:
            plain_rows.append(cells)

    if latex:
        print(r"\midrule")
        print(r"\multicolumn{6}{@{}l}{\textit{Unquantized double-precision CPU controls ($C_p=0$)}} \\")
    else:
        plain_rows.append(["__RULE__"])
        plain_rows.append(["Unquantized double-precision CPU controls (C_p = 0)"])

    for label, key in CPU_ROWS:
        cells = _format_row(label, methods[key], is_cpu=True, latex=latex)
        if latex:
            print(" & ".join(cells) + r" \\")
        else:
            plain_rows.append(cells)

    if not latex:
        print_aligned_table(
            ["Method", "Edges", "DR_sig", "Feas.", "gap_feas (%)", "gap_pen100 (%)"],
            plain_rows,
            align=["<", ">", ">", ">", ">", ">"],
        )


if __name__ == "__main__":
    main()
