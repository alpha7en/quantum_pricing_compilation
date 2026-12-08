"""Paired nonparametric statistical testing and Holm-Bonferroni family-wise
error-rate control (SM Sec. S6.2, Table S6).

Conventions:
  - Paired differences d_i = a_i - b_i are filtered at tolerance `tol` so exact
    floating-point ties (|d_i| <= tol) are excluded before evaluating the
    two-sided Wilcoxon signed-rank statistic (Wilcoxon 1945).
  - Step-down Holm-Bonferroni adjusted p-values for a family of size m_fam:
      p_{H,(r)} = min(1, max_{j <= r} (m_fam - j + 1) p_{(j)}),
    where p_{(1)} <= ... <= p_{(m_fam)} are ordered raw p-values (Holm 1979).
  - Dominick's K in {3, 5, 7}, L = 20 cell-level aggregation operates over the
    18 independent (category, M, K) cells across the 4 Dominick's categories
    to eliminate within-cell seed pseudoreplication (SM Sec. S6.2, Table S6).
"""
from __future__ import annotations

from typing import Any, Mapping, Sequence

import numpy as np
from scipy.stats import wilcoxon

DEFAULT_DOMINICKS_18CELL_PAIRS: tuple[tuple[str, str, str], ...] = (
    ("Surj-Adj vs. Surj-Lin", "surj_adj", "surj_lin"),
    ("Surj-Lin vs. DW (glob.)", "surj_lin", "dw_global"),
    ("Surj-Lin vs. DW-NF", "surj_lin", "dw_nf"),
    ("Surj-Lin vs. OH-NF", "surj_lin", "oh_nf"),
    ("Surj-Lin vs. OH (raw)", "surj_lin", "oh_raw"),
)


def wilcoxon_signed_rank(
    a: Sequence[float],
    b: Sequence[float],
    tol: float = 1e-9,
) -> dict[str, float | int]:
    """Two-sided paired Wilcoxon signed-rank test over differences d_i = a_i - b_i
    with exact-tie filtering |d_i| <= tol (SM Sec. S6.2).
    """
    arr_a = np.asarray(a, dtype=np.float64)
    arr_b = np.asarray(b, dtype=np.float64)
    if arr_a.shape != arr_b.shape or arr_a.ndim != 1:
        raise ValueError(f"Expected equal-length 1D sequences, got {arr_a.shape} and {arr_b.shape}")

    diff = arr_a - arr_b
    nz = diff[np.abs(diff) > float(tol)]
    wins = int(np.sum(nz > 0.0))
    losses = int(np.sum(nz < 0.0))
    ties = int(diff.size - nz.size)

    if nz.size == 0:
        stat, p_raw = 0.0, 1.0
    else:
        res = wilcoxon(nz, alternative="two-sided", zero_method="wilcox")
        stat = float(res.statistic)
        p_raw = float(res.pvalue)

    return {
        "n": int(diff.size),
        "n_nonzero": int(nz.size),
        "wins": wins,
        "ties": ties,
        "losses": losses,
        "mean_diff": float(np.mean(diff)) if diff.size else 0.0,
        "median_diff": float(np.median(diff)) if diff.size else 0.0,
        "wilcoxon_stat": stat,
        "p_raw": p_raw,
    }


def holm_bonferroni(p_values: Sequence[float]) -> list[float]:
    """Step-down Holm-Bonferroni adjusted p-values p_H preserving input order (SM Sec. S6.2)."""
    m_fam = len(p_values)
    if m_fam == 0:
        return []
    indexed = sorted(enumerate(float(p) for p in p_values), key=lambda kv: kv[1])
    adjusted = [0.0] * m_fam
    running_max = 0.0
    for rank, (orig_idx, p_val) in enumerate(indexed):
        val = min(1.0, p_val * (m_fam - rank))
        running_max = max(running_max, val)
        adjusted[orig_idx] = running_max
    return adjusted


def wilcoxon_holm_family(
    pairs: Mapping[str, tuple[Sequence[float], Sequence[float]]],
    tol: float = 1e-9,
    alpha: float = 0.05,
) -> dict[str, dict[str, Any]]:
    """Two-sided Wilcoxon signed-rank tests with family-wise Holm-Bonferroni
    correction across `m_fam = len(pairs)` hypotheses (SM Sec. S6.2, Table S6).
    """
    names = list(pairs.keys())
    m_fam = len(names)
    reports: dict[str, dict[str, Any]] = {}
    raw_ps: list[float] = []

    for name in names:
        a, b = pairs[name]
        rep = wilcoxon_signed_rank(a, b, tol=tol)
        reports[name] = rep
        raw_ps.append(float(rep["p_raw"]))

    for name, p_h in zip(names, holm_bonferroni(raw_ps)):
        reports[name]["p_holm"] = float(p_h)
        reports[name]["m_fam"] = m_fam
        reports[name]["significant_holm"] = bool(p_h < float(alpha))
    return reports


def aggregate_dominicks_18cell(
    cells: Sequence[Mapping[str, Any]],
    pairs: Sequence[tuple[str, str, str]] = DEFAULT_DOMINICKS_18CELL_PAIRS,
    k_values: Sequence[int] = (3, 5, 7),
    L: int = 20,
    metric: str = "mean",
    tol: float = 1e-12,
    alpha: float = 0.05,
) -> dict[str, Any]:
    """Cell-level Wilcoxon-Holm aggregation over the 18 independent
    (category, M, K) Dominick's cells across 4 categories for K in {3, 5, 7}
    at DAC resolution L = 20 (SM Sec. S6.2, Table S6).
    """
    k_set = {int(k) for k in k_values}
    by_encoding: dict[str, dict[tuple[str, int, int], float]] = {}

    for row in cells:
        if int(row["L"]) != int(L) or int(row["K"]) not in k_set:
            continue
        cid = (str(row["category"]), int(row["M"]), int(row["K"]))
        by_encoding.setdefault(str(row["encoding"]), {})[cid] = float(row[metric])

    if not by_encoding:
        raise ValueError(f"No matching cells found for K in {sorted(k_set)}, L={L}")

    ref_key = pairs[0][2]
    if ref_key not in by_encoding:
        raise KeyError(f"Reference encoding {ref_key!r} absent from cells")
    cell_ids = sorted(by_encoding[ref_key].keys())
    categories = sorted({cid[0] for cid in cell_ids})

    pair_vectors: dict[str, tuple[list[float], list[float]]] = {}
    labels: dict[str, str] = {}
    for label, enc_a, enc_b in pairs:
        if enc_a not in by_encoding or enc_b not in by_encoding:
            raise KeyError(f"Missing encoding pair ({enc_a!r}, {enc_b!r}) in cell records")
        vec_a = [by_encoding[enc_a][cid] for cid in cell_ids]
        vec_b = [by_encoding[enc_b][cid] for cid in cell_ids]
        key = f"{enc_a}_vs_{enc_b}"
        pair_vectors[key] = (vec_a, vec_b)
        labels[key] = label

    family = wilcoxon_holm_family(pair_vectors, tol=tol, alpha=alpha)
    comparisons: dict[str, dict[str, Any]] = {}
    for label, enc_a, enc_b in pairs:
        key = f"{enc_a}_vs_{enc_b}"
        cat_means_pos = 0
        for cat in categories:
            cat_cids = [cid for cid in cell_ids if cid[0] == cat]
            mean_diff_cat = float(
                np.mean([by_encoding[enc_a][cid] - by_encoding[enc_b][cid] for cid in cat_cids])
            )
            if mean_diff_cat > float(tol):
                cat_means_pos += 1
        entry = dict(family[key])
        entry["label"] = labels[key]
        entry["n_cells"] = len(cell_ids)
        entry["categories_consistent"] = cat_means_pos
        entry["n_categories"] = len(categories)
        comparisons[key] = entry

    return {
        "n_cells": len(cell_ids),
        "n_categories": len(categories),
        "categories": categories,
        "k_values": sorted(k_set),
        "L": int(L),
        "m_fam": len(pairs),
        "comparisons": comparisons,
    }
