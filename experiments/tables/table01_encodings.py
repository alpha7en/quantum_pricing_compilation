"""Table I: Penalty-free surjective codes (Surj-Adj, Surj-Lin) versus penalized
domain-wall (DW) and one-hot (OH) encodings across four Dominick's categories
(K in {3, 5, 7}, L = 20, sigma_h = 0.05, sigma_J = 0.02; n = 540 paired runs
across 18 cells; Main Text Sec. III.B, Table I).

Usage:
    python -I experiments/tables/table01_encodings.py [--latex]
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from experiments.tables.common import (
    fmt_int,
    fmt_pct,
    fmt_pm,
    load_run_json,
    parse_latex_flag,
    print_aligned_table,
)

ROWS = (
    ("Surj-Adj", "surj_adj", "ceil(log2 K)", r"$\lceil\log_2 K\rceil$"),
    ("Surj-Lin", "surj_lin", "ceil(log2 K)", r"$\lceil\log_2 K\rceil$"),
    ("DW (glob.)", "dw_global", "K - 1", "$K-1$"),
    ("DW-NF", "dw_nf", "K - 1", "$K-1$"),
    ("OH-NF", "oh_nf", "K", "$K$"),
    ("OH (raw)", "oh_raw", "K", "$K$"),
)


def main() -> None:
    latex = parse_latex_flag()
    data = load_run_json("dominicks_l20_cells.json")
    pooled = data["k357_pooled_n540"]
    cells = [
        c for c in data["cells_l20"] if int(c["K"]) in (3, 5, 7) and int(c["L"]) == 20
    ]

    plain_rows: list[list[str]] = []
    for label, key, nq_plain, nq_tex in ROWS:
        row = pooled[key]
        sub = [c for c in cells if c["encoding"] == key]
        runs = np.concatenate([c["runs_profit_ratio"] for c in sub])
        feas = np.concatenate([c["runs_feasible"] for c in sub])
        if len(sub) != 18 or len(runs) != 540:
            raise ValueError(f"Unexpected sample size for {key}: {len(sub)} cells, {len(runs)} runs")
        if abs(float(np.mean(runs)) - float(row["mean"])) > 1e-11:
            raise ValueError(f"Pooled mean parity mismatch for {key}")
        if abs(float(np.std(runs)) - float(row["std_pooled"])) > 1e-11:
            raise ValueError(f"Pooled std parity mismatch for {key}")
        if abs(float(np.mean(feas)) - float(row["feas_rate"])) > 1e-11:
            raise ValueError(f"Pooled feasibility parity mismatch for {key}")

        dr_str = fmt_int(row["dr_signal_mean"])
        erase_str = fmt_pct(row["obj_erasure_frac_mean"], digits=1, latex=latex)
        prof_str = fmt_pm(row["mean"], row["std_pooled"], digits=3, latex=latex)
        feas_str = fmt_pct(row["feas_rate"], digits=1, latex=latex)

        if latex:
            print(f"{label} & {nq_tex} & {dr_str} & {erase_str} & {prof_str} & {feas_str} \\\\")
        else:
            plain_rows.append([label, nq_plain, dr_str, erase_str, prof_str, feas_str])

    if not latex:
        print_aligned_table(
            ["Encoding", "n_q", "DR_sig", "eps_erase", "Pi/Pi* (L=20)", "Feas."],
            plain_rows,
            align=["<", "<", ">", ">", ">", ">"],
        )


if __name__ == "__main__":
    main()
