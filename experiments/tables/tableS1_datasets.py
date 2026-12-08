"""Table S1: Empirical point-of-sale (POS) dataset summary characterizing
mixed-sign cross-elasticity structure (halo fraction f_halo, sparse OMP graph
density, triangle frustration ratio, and effective spectral rank) across four
primary Dominick's categories and two external descriptive sign-audit panels
(Supplemental Material Sec. S2, Table S1).

Usage:
    python -I experiments/tables/tableS1_datasets.py [--latex]
"""
from __future__ import annotations

import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from experiments.tables.common import (
    fmt_int,
    fmt_pct,
    load_run_json,
    parse_latex_flag,
    print_aligned_table,
)

DOMINICKS_ORDER = (
    "dominicks_beer",
    "dominicks_canned_soup",
    "dominicks_oj",
    "dominicks_tuna",
)


def _math(text: str, latex: bool) -> str:
    return f"${text}$" if latex else text


def main() -> None:
    latex = parse_latex_flag()
    datasets = load_run_json("pos_datasets.json")["datasets"]

    plain_rows: list[list[str]] = []
    for key in DOMINICKS_ORDER:
        rec = datasets[key]
        omp = rec["sparse_omp"]
        ols = rec["dense_ols"]
        row = [
            rec["label"],
            _math(str(rec["M"]), latex),
            _math(str(rec["T"]), latex),
            _math(str(rec["n_stores"]), latex),
            fmt_pct(rec["promo_rate"], digits=1, latex=latex),
            _math(f"{ols['f_halo']:.3f}", latex),
            _math(f"{omp['f_halo']:.3f}", latex),
            _math(f"{omp['density']:.3f}", latex),
            _math(f"{omp['frustration_ratio']:.3f}", latex),
            _math(f"{omp['eff_rank']:.1f}", latex),
        ]
        if latex:
            print(" & ".join(row) + r" \\")
        else:
            plain_rows.append(row)

    if latex:
        print(r"\midrule")
    else:
        plain_rows.append(["__RULE__"])

    dh = datasets["dunnhumby_breakfast_full"]
    ud = datasets["uci_online_retail_daily"]
    ub = datasets["uci_online_retail_basket"]

    ext_rows = [
        [
            dh["label"],
            _math(str(dh["M"]), latex),
            _math(str(dh["T"]), latex),
            _math(str(dh["n_stores"]), latex),
            "---",
            _math(f"{dh['dense_ols']['f_halo']:.3f}", latex),
            _math(f"{dh['sparse_omp']['f_halo']:.3f}", latex),
            _math(f"{dh['sparse_omp']['density']:.3f}", latex),
            _math(f"{dh['sparse_omp']['frustration_ratio']:.3f}", latex),
            _math(f"{dh['sparse_omp']['eff_rank']:.1f}", latex),
        ],
        [
            ud["label"],
            _math(str(ud["M"]), latex),
            _math(str(ud["T"]), latex),
            "$1^a$" if latex else "1^a",
            "---",
            _math(f"{ud['dense_ols']['f_halo']:.3f}", latex),
            _math(f"{ud['sparse_omp']['f_halo']:.3f}", latex),
            _math(f"{ud['sparse_omp']['density']:.3f}", latex),
            _math(f"{ud['sparse_omp']['frustration_ratio']:.3f}", latex),
            _math(f"{ud['sparse_omp']['eff_rank']:.1f}", latex),
        ],
        [
            f"{ub['label']}$^b$" if latex else f"{ub['label']}^b",
            _math(str(ub["M"]), latex),
            f"{fmt_int(ub['n_invoices_active'], latex_math=latex)} inv.",
            "$1^a$" if latex else "1^a",
            "---",
            "---",
            _math(f"{ub['structural']['f_halo']:.3f}", latex),
            _math(f"{ub['structural']['density']:.3f}", latex),
            _math(f"{ub['structural']['frustration_ratio']:.3f}", latex),
            _math(f"{ub['structural']['eff_rank']:.1f}", latex),
        ],
    ]

    for row in ext_rows:
        if latex:
            print(" & ".join(row) + r" \\")
        else:
            plain_rows.append(row)

    if not latex:
        print_aligned_table(
            [
                "Dataset / Category",
                "M",
                "T",
                "Stores",
                "Promo",
                "f_halo (OLS)",
                "f_halo (OMP)",
                "Density",
                "Frust.",
                "Eff. rank",
            ],
            plain_rows,
            align=["<"] + [">"] * 9,
        )


if __name__ == "__main__":
    main()
