"""Rebuild derived empirical POS interaction matrices (`data/dominicks_matrices.npz`)
and the seven-panel empirical dataset passport (`data/runs/pos_datasets.json`)
from locally downloaded public Kilts Dominick's, dunnhumby Breakfast at the
Frat, and UCI Online Retail source files (Sec. II.B, SM Sec. S2, Table S1).

Usage:
  python -I experiments/prepare_pos_matrices.py --raw-dir /path/to/raw_pos_data
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from qprice_compile.pos_data import (
    BEER_SCALING_SIZES,
    elasticities_to_bqp,
    estimate_cross_elasticities,
    seasonal_controls,
    structural_pos_metrics,
)

DEFAULT_OUT_NPZ = REPO_ROOT / "data" / "dominicks_matrices.npz"
DEFAULT_OUT_JSON = REPO_ROOT / "data" / "runs" / "pos_datasets.json"

_KILTS_USECOLS = ["STORE", "UPC", "WEEK", "MOVE", "QTY", "PRICE", "SALE", "PROFIT", "OK"]
_KILTS_DTYPES: dict[str, Any] = {
    "STORE": np.int32,
    "UPC": np.int64,
    "WEEK": np.int32,
    "MOVE": np.float64,
    "QTY": np.float64,
    "PRICE": np.float64,
    "SALE": "object",
    "PROFIT": np.float64,
    "OK": np.float64,
}


def _locate_file(raw_dir: Path, candidates: tuple[str, ...]) -> Path:
    for rel in candidates:
        path = raw_dir / rel
        if path.is_file():
            return path
    searched = ", ".join(str(raw_dir / rel) for rel in candidates)
    raise FileNotFoundError(f"Missing public POS source file; searched: {searched}")


def _validate_positive_int64(values: np.ndarray, label: str) -> np.ndarray:
    arr = np.asarray(values, dtype=np.int64)
    if arr.size > 0 and bool(np.any(arr <= 0)):
        raise ValueError(f"Non-positive int64 identifier detected in {label}: min={int(arr.min())}")
    return arr


def _load_dominicks_standard_csv(
    csv_path: Path,
    category: str,
    n_skus: int = 50,
    chunksize: int = 400_000,
    min_store_rows: int = 1000,
) -> dict[str, Any]:
    """Two-pass streaming weekly aggregation for nine-column Kilts Dominick's
    movement files (STORE, UPC, WEEK, MOVE, QTY, PRICE, SALE, PROFIT, OK).
    """
    store_counts: Counter[int] = Counter()
    upc_counts: Counter[int] = Counter()
    total_raw_rows = 0
    total_valid_rows = 0
    loss_leader_rows = 0
    promo_rows = 0
    profit_samples: list[np.ndarray] = []

    for chunk in pd.read_csv(
        csv_path, usecols=_KILTS_USECOLS, dtype=_KILTS_DTYPES, chunksize=chunksize, low_memory=False
    ):
        _validate_positive_int64(chunk["UPC"].to_numpy(dtype=np.int64), f"{category}.UPC")
        total_raw_rows += int(len(chunk))
        valid = (chunk["OK"] == 1) & (chunk["MOVE"] > 0) & (chunk["PRICE"] > 0) & (chunk["QTY"] > 0)
        sub = chunk.loc[valid, ["STORE", "UPC", "PROFIT", "SALE"]]
        total_valid_rows += int(len(sub))
        if sub.empty:
            continue

        prof = sub["PROFIT"].to_numpy(dtype=np.float64)
        fin = np.isfinite(prof)
        if np.any(fin):
            pf = prof[fin]
            loss_leader_rows += int(np.sum(pf <= 0.0))
            step = max(1, len(pf) // 5000)
            profit_samples.append(pf[::step])

        promo_rows += int(sub["SALE"].isin(["B", "S", "C"]).sum())
        for k, v in sub["STORE"].value_counts().items():
            store_counts[int(k)] += int(v)
        for k, v in sub["UPC"].value_counts().items():
            upc_counts[int(k)] += int(v)

    balanced_stores = sorted(st for st, cnt in store_counts.items() if cnt >= min_store_rows)
    if len(balanced_stores) < 6:
        ranked_st = sorted(store_counts.items(), key=lambda kv: (-kv[1], kv[0]))
        balanced_stores = sorted(st for st, _ in ranked_st[: max(6, len(ranked_st))])
    bal_store_set = set(balanced_stores)

    top_upcs = sorted(
        int(u) for u, _ in sorted(upc_counts.items(), key=lambda kv: (-kv[1], kv[0]))[:n_skus]
    )
    top_upc_set = set(top_upcs)

    wk_frames: list[pd.DataFrame] = []
    econ_frames: list[pd.DataFrame] = []
    for chunk in pd.read_csv(
        csv_path, usecols=_KILTS_USECOLS, dtype=_KILTS_DTYPES, chunksize=chunksize, low_memory=False
    ):
        mask = (
            (chunk["OK"] == 1)
            & (chunk["MOVE"] > 0)
            & (chunk["PRICE"] > 0)
            & (chunk["QTY"] > 0)
            & (chunk["STORE"].isin(bal_store_set))
            & (chunk["UPC"].isin(top_upc_set))
        )
        sub = chunk.loc[mask].copy()
        if sub.empty:
            continue
        sub["UNIT_PRICE"] = sub["PRICE"] / sub["QTY"]
        sub["PROFIT_CLIP"] = sub["PROFIT"].clip(lower=1.0, upper=75.0).fillna(20.0)
        sub["UNIT_COST"] = sub["UNIT_PRICE"] * (1.0 - sub["PROFIT_CLIP"] / 100.0)
        sub["UNIT_MARGIN"] = sub["UNIT_PRICE"] - sub["UNIT_COST"]
        sub["IS_PROMO"] = sub["SALE"].isin(["B", "S", "C"]).astype(np.float64)

        wk_frames.append(
            sub.groupby(["WEEK", "UPC"], observed=True)
            .agg(
                cnt=("MOVE", "size"),
                sum_move=("MOVE", "sum"),
                sum_promo=("IS_PROMO", "sum"),
                sum_price=("UNIT_PRICE", "sum"),
                sum_cost=("UNIT_COST", "sum"),
                sum_margin=("UNIT_MARGIN", "sum"),
            )
            .reset_index()
        )
        econ_frames.append(
            sub.groupby(["UPC", "IS_PROMO"], observed=True)
            .agg(
                cnt=("MOVE", "size"),
                sum_move=("MOVE", "sum"),
                sum_price=("UNIT_PRICE", "sum"),
                sum_margin=("UNIT_MARGIN", "sum"),
                sum_cost=("UNIT_COST", "sum"),
            )
            .reset_index()
        )

    gc.collect()

    wk_all = pd.concat(wk_frames, ignore_index=True).groupby(["WEEK", "UPC"], as_index=False).sum()
    wk_all["mean_move"] = wk_all["sum_move"] / np.maximum(wk_all["cnt"], 1.0)
    wk_all["promo_rate"] = wk_all["sum_promo"] / np.maximum(wk_all["cnt"], 1.0)
    wk_all["mean_price"] = wk_all["sum_price"] / np.maximum(wk_all["cnt"], 1.0)

    wk_cov = wk_all.groupby("WEEK")["UPC"].nunique()
    min_cov = max(3, int(math.ceil(0.60 * len(top_upcs))))
    valid_weeks = sorted(int(w) for w in wk_cov[wk_cov >= min_cov].index.tolist())
    if len(valid_weeks) < 30:
        valid_weeks = sorted(int(w) for w in wk_cov[wk_cov >= max(2, len(top_upcs) // 3)].index.tolist())

    wk_sub = wk_all[wk_all["WEEK"].isin(valid_weeks)]
    piv_move = wk_sub.pivot(index="WEEK", columns="UPC", values="mean_move").reindex(
        index=valid_weeks, columns=top_upcs
    )
    piv_promo = wk_sub.pivot(index="WEEK", columns="UPC", values="promo_rate").reindex(
        index=valid_weeks, columns=top_upcs
    )
    piv_price = wk_sub.pivot(index="WEEK", columns="UPC", values="mean_price").reindex(
        index=valid_weeks, columns=top_upcs
    )

    for col in top_upcs:
        med_m = float(piv_move[col].median()) if np.isfinite(piv_move[col].median()) else 1.0
        med_p = float(piv_price[col].median()) if np.isfinite(piv_price[col].median()) else 1.0
        piv_move[col] = piv_move[col].fillna(max(med_m, 0.1))
        piv_promo[col] = piv_promo[col].fillna(0.0)
        piv_price[col] = piv_price[col].fillna(max(med_p, 0.1))

    promo_mat = piv_promo.to_numpy(dtype=np.float64)
    price_mat = piv_price.to_numpy(dtype=np.float64)
    med_prices = np.median(price_mat, axis=0)
    for j in range(len(top_upcs)):
        if float(np.std(promo_mat[:, j])) < 0.02:
            promo_mat[:, j] = (price_mat[:, j] < 0.95 * med_prices[j]).astype(np.float64)

    ec_all = pd.concat(econ_frames, ignore_index=True).groupby(["UPC", "IS_PROMO"], as_index=False).sum()
    M = len(top_upcs)
    base_units = np.zeros(M, dtype=np.float64)
    base_price = np.zeros(M, dtype=np.float64)
    base_margin = np.zeros(M, dtype=np.float64)
    promo_margin = np.zeros(M, dtype=np.float64)
    wholesale_cost = np.zeros(M, dtype=np.float64)

    for idx, u in enumerate(top_upcs):
        r0 = ec_all[(ec_all["UPC"] == u) & (ec_all["IS_PROMO"] == 0.0)]
        r1 = ec_all[(ec_all["UPC"] == u) & (ec_all["IS_PROMO"] == 1.0)]
        if not r0.empty and float(r0["cnt"].iloc[0]) > 0:
            c0 = float(r0["cnt"].iloc[0])
            base_units[idx] = float(r0["sum_move"].iloc[0]) / c0
            base_price[idx] = float(r0["sum_price"].iloc[0]) / c0
            base_margin[idx] = float(r0["sum_margin"].iloc[0]) / c0
            wholesale_cost[idx] = float(r0["sum_cost"].iloc[0]) / c0
        else:
            base_units[idx] = float(np.median(piv_move[u].to_numpy()))
            base_price[idx] = float(med_prices[idx])
            base_margin[idx] = 0.25 * base_price[idx]
            wholesale_cost[idx] = 0.75 * base_price[idx]
        if not r1.empty and float(r1["cnt"].iloc[0]) > 0:
            c1 = float(r1["cnt"].iloc[0])
            promo_margin[idx] = max(0.05 * base_price[idx], float(r1["sum_margin"].iloc[0]) / c1)
        else:
            promo_margin[idx] = max(0.05 * base_price[idx], 0.70 * base_margin[idx])

    prof_vec = np.concatenate(profit_samples) if profit_samples else np.array([25.0])
    return {
        "category": category,
        "raw_rows": total_raw_rows,
        "valid_rows": total_valid_rows,
        "n_stores": len(balanced_stores),
        "M": M,
        "T": len(valid_weeks),
        "sku_ids": _validate_positive_int64(np.asarray(top_upcs, dtype=np.int64), category),
        "weeks": np.asarray(valid_weeks, dtype=np.int32),
        "log_units": np.log(np.maximum(piv_move.to_numpy(dtype=np.float64), 1e-3)),
        "promo": promo_mat,
        "base_units": np.maximum(base_units, 1.0),
        "base_price": np.maximum(base_price, 0.2),
        "base_margin": np.maximum(base_margin, 0.05),
        "promo_margin": np.maximum(promo_margin, 0.02),
        "wholesale_cost": np.maximum(wholesale_cost, 0.1),
        "profit_mean_pct": float(np.mean(prof_vec)),
        "profit_median_pct": float(np.median(prof_vec)),
        "loss_leader_frac": float(loss_leader_rows / max(total_valid_rows, 1)),
        "promo_rate": float(promo_rows / max(total_valid_rows, 1)),
    }


def _load_dominicks_oj(csv_path: Path) -> dict[str, Any]:
    """Weekly brand-level panel for Dominick's Refrigerated Orange Juice (11 brands, 83 stores)."""
    df = pd.read_csv(csv_path)
    raw_rows = int(len(df))
    brands = sorted(int(b) for b in df["brand"].unique())
    M = len(brands)
    n_stores = int(df["store"].nunique())

    own_price = np.zeros(raw_rows, dtype=np.float64)
    b_vals = df["brand"].to_numpy(dtype=int)
    for b in brands:
        mask = b_vals == b
        own_price[mask] = df.loc[mask, f"price{b}"].to_numpy(dtype=np.float64) * 64.0

    df["OWN_PRICE"] = np.maximum(own_price, 0.10)
    df["UNITS"] = np.exp(df["logmove"].to_numpy(dtype=np.float64))
    df["IS_PROMO"] = (
        (df["deal"].to_numpy(dtype=np.float64) > 0) | (df["feat"].to_numpy(dtype=np.float64) > 0)
    ).astype(np.float64)

    prof = df["profit"].to_numpy(dtype=np.float64)
    pf = prof[np.isfinite(prof)]
    df["PROFIT_CLIP"] = df["profit"].clip(lower=1.0, upper=75.0).fillna(25.0)
    df["UNIT_COST"] = df["OWN_PRICE"] * (1.0 - df["PROFIT_CLIP"] / 100.0)
    df["UNIT_MARGIN"] = df["OWN_PRICE"] - df["UNIT_COST"]

    wk_agg = df.groupby(["week", "brand"], as_index=False).agg(
        mean_move=("UNITS", "mean"),
        promo_rate=("IS_PROMO", "mean"),
    )
    wk_cov = wk_agg.groupby("week")["brand"].nunique()
    valid_weeks = sorted(int(w) for w in wk_cov[wk_cov == M].index.tolist())
    wk_sub = wk_agg[wk_agg["week"].isin(valid_weeks)]

    piv_move = wk_sub.pivot(index="week", columns="brand", values="mean_move").reindex(
        index=valid_weeks, columns=brands
    )
    piv_promo = wk_sub.pivot(index="week", columns="brand", values="promo_rate").reindex(
        index=valid_weeks, columns=brands
    )

    base_units = np.zeros(M, dtype=np.float64)
    base_price = np.zeros(M, dtype=np.float64)
    base_margin = np.zeros(M, dtype=np.float64)
    promo_margin = np.zeros(M, dtype=np.float64)
    wholesale_cost = np.zeros(M, dtype=np.float64)
    for idx, b in enumerate(brands):
        sub_b = df[df["brand"] == b]
        r0 = sub_b[sub_b["IS_PROMO"] == 0.0]
        r1 = sub_b[sub_b["IS_PROMO"] == 1.0]
        src0 = r0 if len(r0) > 0 else sub_b
        base_units[idx] = float(src0["UNITS"].mean()) / 100.0
        base_price[idx] = float(src0["OWN_PRICE"].mean())
        base_margin[idx] = float(src0["UNIT_MARGIN"].mean())
        wholesale_cost[idx] = float(src0["UNIT_COST"].mean())
        if len(r1) > 0:
            promo_margin[idx] = max(0.05 * base_price[idx], float(r1["UNIT_MARGIN"].mean()))
        else:
            promo_margin[idx] = max(0.05 * base_price[idx], 0.70 * base_margin[idx])

    return {
        "category": "dominicks_oj",
        "raw_rows": raw_rows,
        "valid_rows": raw_rows,
        "n_stores": n_stores,
        "M": M,
        "T": len(valid_weeks),
        "sku_ids": _validate_positive_int64(np.asarray(brands, dtype=np.int64), "dominicks_oj"),
        "weeks": np.asarray(valid_weeks, dtype=np.int32),
        "log_units": np.log(np.maximum(piv_move.to_numpy(dtype=np.float64), 1e-3)),
        "promo": piv_promo.to_numpy(dtype=np.float64),
        "base_units": np.maximum(base_units, 1.0),
        "base_price": np.maximum(base_price, 0.2),
        "base_margin": np.maximum(base_margin, 0.05),
        "promo_margin": np.maximum(promo_margin, 0.02),
        "wholesale_cost": np.maximum(wholesale_cost, 0.1),
        "profit_mean_pct": float(np.mean(pf)),
        "profit_median_pct": float(np.median(pf)),
        "loss_leader_frac": float(np.mean(pf <= 0.0)),
        "promo_rate": float(np.mean(df["IS_PROMO"].to_numpy())),
    }


def _load_dominicks_tuna(csv_path: Path) -> dict[str, Any]:
    """Weekly brand-level panel for Dominick's Canned Tuna (7 brands, 338 weeks, 85 stores)."""
    df = pd.read_csv(csv_path)
    T = int(len(df))
    M = 7
    move = np.column_stack([df[f"MOVE{b}"].to_numpy(dtype=np.float64) for b in range(1, M + 1)])
    price = np.column_stack([np.exp(df[f"LPRICE{b}"].to_numpy(dtype=np.float64)) for b in range(1, M + 1)])
    whpric = np.column_stack([np.exp(df[f"LWHPRIC{b}"].to_numpy(dtype=np.float64)) for b in range(1, M + 1)])
    nsale = np.column_stack([df[f"NSALE{b}"].to_numpy(dtype=np.float64) for b in range(1, M + 1)])

    profit_pct = 100.0 * (1.0 - whpric / np.maximum(price, 1e-6))
    med_p = np.median(price, axis=0)
    promo = ((nsale > 0.0) | (price < 0.95 * med_p[None, :])).astype(np.float64)
    pf = profit_pct[np.isfinite(profit_pct)]

    base_units = np.zeros(M, dtype=np.float64)
    base_price = np.zeros(M, dtype=np.float64)
    base_margin = np.zeros(M, dtype=np.float64)
    promo_margin = np.zeros(M, dtype=np.float64)
    wholesale_cost = np.zeros(M, dtype=np.float64)
    for j in range(M):
        m0 = promo[:, j] == 0.0
        m1 = promo[:, j] > 0.0
        src0 = m0 if np.any(m0) else np.ones(T, dtype=bool)
        base_units[j] = float(np.mean(move[src0, j])) / 85.0
        base_price[j] = float(np.mean(price[src0, j]))
        wholesale_cost[j] = float(np.mean(whpric[src0, j]))
        base_margin[j] = max(0.05 * base_price[j], base_price[j] - wholesale_cost[j])
        if np.any(m1):
            pm = float(np.mean(price[m1, j] - whpric[m1, j]))
            promo_margin[j] = max(0.03 * base_price[j], pm)
        else:
            promo_margin[j] = max(0.03 * base_price[j], 0.70 * base_margin[j])

    return {
        "category": "dominicks_tuna",
        "raw_rows": T * M,
        "valid_rows": T * M,
        "n_stores": 85,
        "M": M,
        "T": T,
        "sku_ids": _validate_positive_int64(np.arange(1, M + 1, dtype=np.int64), "dominicks_tuna"),
        "weeks": df["WEEK"].to_numpy(dtype=np.int32),
        "log_units": np.log(np.maximum(move, 1.0)),
        "promo": promo,
        "base_units": np.maximum(base_units, 1.0),
        "base_price": np.maximum(base_price, 0.2),
        "base_margin": np.maximum(base_margin, 0.05),
        "promo_margin": np.maximum(promo_margin, 0.02),
        "wholesale_cost": np.maximum(wholesale_cost, 0.1),
        "profit_mean_pct": float(np.mean(pf)),
        "profit_median_pct": float(np.median(pf)),
        "loss_leader_frac": float(np.mean(pf <= 0.0)),
        "promo_rate": float(np.mean(promo)),
    }


def _build_beer_scaling_slices(
    wber_path: Path,
    upcber_path: Path | None = None,
    chunksize: int = 500_000,
) -> dict[str, np.ndarray]:
    """Ridge-regularized Beer scaling slices for M in {50, 75, 100} with strict
    int64 UPC validation.
    """
    upcber_set: set[int] | None = None
    if upcber_path is not None and upcber_path.is_file():
        cat_df = pd.read_csv(upcber_path, usecols=["UPC"], dtype={"UPC": np.int64})
        cat_upcs = _validate_positive_int64(cat_df["UPC"].to_numpy(dtype=np.int64), "upcber")
        upcber_set = set(int(u) for u in cat_upcs.tolist())

    upc_counts: Counter[int] = Counter()
    for chunk in pd.read_csv(
        wber_path, usecols=_KILTS_USECOLS, dtype=_KILTS_DTYPES, chunksize=chunksize, low_memory=False
    ):
        _validate_positive_int64(chunk["UPC"].to_numpy(dtype=np.int64), "wber.UPC")
        mask = (
            (chunk["OK"].to_numpy() == 1)
            & (chunk["MOVE"].to_numpy() > 0)
            & (chunk["PRICE"].to_numpy() > 0.0)
            & (chunk["QTY"].to_numpy() > 0)
            & (chunk["PROFIT"].to_numpy() > 0.0)
            & (chunk["PROFIT"].to_numpy() < 100.0)
        )
        valid_upcs = chunk.loc[mask, "UPC"].to_numpy(dtype=np.int64)
        if valid_upcs.size > 0:
            uniq_u, cnt_u = np.unique(valid_upcs, return_counts=True)
            for u_val, c_val in zip(uniq_u.tolist(), cnt_u.tolist()):
                upc_counts[int(u_val)] += int(c_val)

    ranked_upcs = sorted(upc_counts.items(), key=lambda kv: (-kv[1], kv[0]))
    top100_set = set(int(u) for u, _ in ranked_upcs[: max(BEER_SCALING_SIZES)])

    parts: list[pd.DataFrame] = []
    for chunk in pd.read_csv(
        wber_path,
        usecols=["UPC", "WEEK", "MOVE", "QTY", "PRICE", "PROFIT", "OK"],
        dtype={k: _KILTS_DTYPES[k] for k in ("UPC", "WEEK", "MOVE", "QTY", "PRICE", "PROFIT", "OK")},
        chunksize=chunksize,
        low_memory=False,
    ):
        mask = (
            (chunk["OK"].to_numpy() == 1)
            & (chunk["MOVE"].to_numpy() > 0)
            & (chunk["PRICE"].to_numpy() > 0.0)
            & (chunk["QTY"].to_numpy() > 0)
            & (chunk["PROFIT"].to_numpy() > 0.0)
            & (chunk["PROFIT"].to_numpy() < 100.0)
            & (chunk["UPC"].isin(top100_set))
        )
        sub = chunk.loc[mask, ["UPC", "WEEK", "MOVE", "QTY", "PRICE", "PROFIT"]].copy()
        if sub.empty:
            continue
        sub["UP"] = sub["PRICE"].to_numpy(dtype=np.float64) / sub["QTY"].to_numpy(dtype=np.float64)
        parts.append(sub[["UPC", "WEEK", "MOVE", "UP", "PROFIT"]])

    df_top = pd.concat(parts, ignore_index=True)
    del parts
    gc.collect()

    mats: dict[str, np.ndarray] = {}
    for M in BEER_SCALING_SIZES:
        top_m = sorted(int(u) for u, _ in ranked_upcs[:M])
        upcs_arr = _validate_positive_int64(np.asarray(top_m, dtype=np.int64), f"M{M}_upcs")
        if upcber_set is not None and not all(int(u) in upcber_set for u in top_m):
            raise ValueError(f"UPC catalog mismatch for Beer M={M}")

        sub = df_top[df_top["UPC"].isin(set(top_m))]
        wk = sub.groupby(["WEEK", "UPC"], as_index=False).agg(p=("UP", "median"), q=("MOVE", "mean"))
        pp = wk.pivot(index="WEEK", columns="UPC", values="p").reindex(columns=top_m)
        pq = wk.pivot(index="WEEK", columns="UPC", values="q").reindex(columns=top_m)
        keep = pp.notna().sum(axis=1) >= int(0.8 * M)
        pp, pq = pp[keep], pq[keep]
        pp = pp.fillna(pp.median())
        pq = pq.fillna(0.0)

        p_reg = pp.quantile(0.85).to_numpy(dtype=np.float64)
        dp = pp.to_numpy(dtype=np.float64) - p_reg[None, :]
        Qm = pq.to_numpy(dtype=np.float64)

        dp_c = dp - np.mean(dp, axis=0, keepdims=True)
        Qm_c = Qm - np.mean(Qm, axis=0, keepdims=True)
        gram = dp_c.T @ dp_c + 50.0 * np.eye(M, dtype=np.float64)
        beta = np.linalg.solve(gram, dp_c.T @ Qm_c).T
        np.fill_diagonal(beta, 0.0)
        beta[np.abs(beta) < 0.05] = 0.0

        marg = (
            sub.groupby("UPC")["PROFIT"]
            .median()
            .reindex(top_m)
            .fillna(25.0)
            .to_numpy(dtype=np.float64)
        )
        base_dem = pq.mean(axis=0).to_numpy(dtype=np.float64)

        mats[f"M{M}_upcs"] = upcs_arr
        mats[f"M{M}_p_reg"] = p_reg
        mats[f"M{M}_base_demand"] = base_dem
        mats[f"M{M}_raw_margin_pct"] = marg
        mats[f"M{M}_beta_ridge"] = beta

    return mats


def _audit_dunnhumby_breakfast(xlsx_path: Path) -> dict[str, Any]:
    """External descriptive sign-structure audit on dunnhumby Breakfast at the Frat (Table S1)."""
    tx = pd.read_excel(xlsx_path, sheet_name="dh Transaction Data", skiprows=1)
    tx = tx.dropna(subset=["UPC", "WEEK_END_DATE", "STORE_NUM", "UNITS", "PRICE", "BASE_PRICE"]).copy()
    tx["UPC"] = tx["UPC"].astype(np.int64)
    tx["IS_PROMO"] = (
        (tx["PRICE"] < 0.95 * tx["BASE_PRICE"])
        | (tx["TPR_ONLY"] == 1)
        | (tx["FEATURE"] == 1)
        | (tx["DISPLAY"] == 1)
    ).astype(np.float64)

    upc_counts = tx.groupby("UPC")["WEEK_END_DATE"].nunique()
    active_upcs = sorted(int(u) for u in upc_counts[upc_counts >= 100].index.tolist())
    tx = tx[tx["UPC"].isin(active_upcs)].copy()

    weeks = sorted(tx["WEEK_END_DATE"].unique())
    week_to_idx = {w: i for i, w in enumerate(weeks)}
    tx["W_IDX"] = tx["WEEK_END_DATE"].map(week_to_idx)

    M = len(active_upcs)
    base_units = np.zeros(M, dtype=np.float64)
    base_margin = np.zeros(M, dtype=np.float64)
    promo_margin = np.zeros(M, dtype=np.float64)
    for idx, u in enumerate(active_upcs):
        su = tx[tx["UPC"] == u]
        non_p = su[su["IS_PROMO"] < 0.5]
        on_p = su[su["IS_PROMO"] >= 0.5]
        p_reg = float(su["BASE_PRICE"].median())
        p_prm = float(on_p["PRICE"].median()) if len(on_p) > 0 else 0.85 * p_reg
        cost = 0.60 * p_reg
        p_prm = max(min(p_prm, 0.95 * p_reg), cost + 0.05 * p_reg)
        q0 = float(non_p["UNITS"].mean()) if len(non_p) > 0 else float(su["UNITS"].mean())
        base_units[idx] = max(q0, 1.0)
        base_margin[idx] = p_reg - cost
        promo_margin[idx] = p_prm - cost

    ch = tx.groupby(["W_IDX", "UPC"]).agg(units=("UNITS", "mean"), promo=("IS_PROMO", "mean")).reset_index()
    piv_u = ch.pivot(index="W_IDX", columns="UPC", values="units").reindex(
        index=range(len(weeks)), columns=active_upcs
    ).fillna(0.0)
    piv_p = ch.pivot(index="W_IDX", columns="UPC", values="promo").reindex(
        index=range(len(weeks)), columns=active_upcs
    ).fillna(0.0)

    X = (piv_p.to_numpy(dtype=np.float64) >= 0.35).astype(np.float64)
    Y = np.log1p(piv_u.to_numpy(dtype=np.float64))
    G = seasonal_controls(np.arange(len(weeks)), period=52.0, n_harmonics=3)

    eta_ols = estimate_cross_elasticities(X, Y, controls=G, method="dense_ols", ridge=0.0, clip_eta=None)
    eta_omp = estimate_cross_elasticities(
        X, Y, controls=G, method="sparse_omp", max_neighbors=8, normalize_omp=False, prune_t_stat=2.0, clip_eta=None
    )
    r_ols, Q_ols = elasticities_to_bqp(eta_ols, base_units, base_margin, promo_margin)
    r_omp, Q_omp = elasticities_to_bqp(eta_omp, base_units, base_margin, promo_margin)

    st_ols = structural_pos_metrics(r_ols, Q_ols)
    st_omp = structural_pos_metrics(r_omp, Q_omp)
    return {
        "label": "dunnhumby Breakfast (full)",
        "source": "dunnhumby Breakfast at the Frat",
        "M": M,
        "T": len(weeks),
        "n_stores": int(tx["STORE_NUM"].nunique()),
        "promo_rate": None,
        "dense_ols": {
            "n_edges": st_ols["n_edges"],
            "density": st_ols["density"],
            "f_halo": st_ols["f_halo"],
            "eff_rank": st_ols["eff_rank"],
            "frustration_ratio": st_ols["frustration_ratio"],
        },
        "sparse_omp": {
            "n_edges": st_omp["n_edges"],
            "density": st_omp["density"],
            "f_halo": st_omp["f_halo"],
            "deg_mean": st_omp["deg_mean"],
            "eff_rank": st_omp["eff_rank"],
            "frustration_ratio": st_omp["frustration_ratio"],
        },
    }


def _audit_uci_online_retail(xlsx_path: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    """External descriptive sign-structure audits on UCI Online Retail
    (daily discount panel and invoice co-occurrence graph; Table S1).
    """
    df = pd.read_excel(xlsx_path, engine="openpyxl")
    inv_str = df["InvoiceNo"].astype(str).str.strip()
    code_str = df["StockCode"].astype(str).str.strip()
    mask = (
        (~inv_str.str.startswith("C"))
        & (df["Quantity"] > 0)
        & (df["UnitPrice"] >= 0.5)
        & (df["UnitPrice"] <= 50.0)
        & (code_str.str.match(r"^[0-9]{5}[A-Za-z]?$"))
    )
    df = df.loc[mask, ["InvoiceNo", "StockCode", "Quantity", "InvoiceDate", "UnitPrice"]].copy()
    df["InvoiceNo"] = df["InvoiceNo"].astype(str).str.strip()
    df["StockCode"] = df["StockCode"].astype(str).str.strip()
    df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"])
    df["DAY"] = df["InvoiceDate"].dt.floor("D")

    sku_freq = df.groupby("StockCode")["InvoiceNo"].nunique().sort_values(ascending=False)
    cand_skus = sku_freq.head(150).index.tolist()
    sub_cand = df[df["StockCode"].isin(cand_skus)].copy()
    med_p = sub_cand.groupby("StockCode")["UnitPrice"].transform("median")
    sub_cand["IS_DISC"] = (sub_cand["UnitPrice"] < 0.95 * med_p).astype(np.float64)
    disc_days = sub_cand[sub_cand["IS_DISC"] > 0.5].groupby("StockCode")["DAY"].nunique()
    selected = sorted([s for s in cand_skus if int(disc_days.get(s, 0)) >= 5][:50])
    M = len(selected)

    sub = sub_cand[sub_cand["StockCode"].isin(selected)].copy()
    day_g = (
        sub.groupby(["DAY", "StockCode"])
        .agg(qty=("Quantity", "sum"), disc=("IS_DISC", "mean"))
        .reset_index()
    )
    days = sorted(day_g["DAY"].unique())
    piv_q = day_g.pivot(index="DAY", columns="StockCode", values="qty").reindex(
        index=days, columns=selected
    ).fillna(0.0)
    piv_d = day_g.pivot(index="DAY", columns="StockCode", values="disc").reindex(
        index=days, columns=selected
    ).fillna(0.0)

    X = (piv_d.to_numpy(dtype=np.float64) > 0.10).astype(np.float64)
    Y = np.log1p(piv_q.to_numpy(dtype=np.float64))
    dow = pd.DatetimeIndex(days).day_of_week.to_numpy()
    dow_dummies = pd.get_dummies(dow, drop_first=True, dtype=np.float64).to_numpy()
    G = np.column_stack(
        [seasonal_controls(np.arange(len(days), dtype=np.float64), period=305.0, n_harmonics=3), dow_dummies]
    )

    base_units = np.zeros(M, dtype=np.float64)
    base_margin = np.zeros(M, dtype=np.float64)
    promo_margin = np.zeros(M, dtype=np.float64)
    for idx, s in enumerate(selected):
        ss = sub[sub["StockCode"] == s]
        on_p = ss[ss["IS_DISC"] >= 0.5]
        p_reg = float(ss["UnitPrice"].median())
        p_prm = float(on_p["UnitPrice"].median()) if len(on_p) > 0 else 0.85 * p_reg
        cost = 0.65 * p_reg
        p_prm = max(min(p_prm, 0.95 * p_reg), cost + 0.05 * p_reg)
        q0 = float(piv_q[s].loc[X[:, idx] < 0.5].mean()) if np.any(X[:, idx] < 0.5) else float(piv_q[s].mean())
        base_units[idx] = max(q0, 1.0)
        base_margin[idx] = p_reg - cost
        promo_margin[idx] = p_prm - cost

    eta_ols = estimate_cross_elasticities(X, Y, controls=G, method="dense_ols", ridge=0.0, clip_eta=None)
    eta_omp = estimate_cross_elasticities(
        X, Y, controls=G, method="sparse_omp", max_neighbors=8, normalize_omp=False, prune_t_stat=2.0, clip_eta=None
    )
    r_ols, Q_ols = elasticities_to_bqp(eta_ols, base_units, base_margin, promo_margin)
    r_omp, Q_omp = elasticities_to_bqp(eta_omp, base_units, base_margin, promo_margin)
    st_ols = structural_pos_metrics(r_ols, Q_ols)
    st_omp = structural_pos_metrics(r_omp, Q_omp)

    daily_entry = {
        "label": "UCI Online Retail (daily)",
        "source": "UCI Online Retail (DOI: 10.24432/C5BW33)",
        "M": M,
        "T": len(days),
        "n_stores": 1,
        "promo_rate": None,
        "dense_ols": {
            "n_edges": st_ols["n_edges"],
            "density": st_ols["density"],
            "f_halo": st_ols["f_halo"],
            "eff_rank": st_ols["eff_rank"],
            "frustration_ratio": st_ols["frustration_ratio"],
        },
        "sparse_omp": {
            "n_edges": st_omp["n_edges"],
            "density": st_omp["density"],
            "f_halo": st_omp["f_halo"],
            "deg_mean": st_omp["deg_mean"],
            "eff_rank": st_omp["eff_rank"],
            "frustration_ratio": st_omp["frustration_ratio"],
        },
    }

    f_b = sub[["InvoiceNo", "StockCode"]].drop_duplicates()
    inv_ids = f_b["InvoiceNo"].unique()
    inv_map = {v: i for i, v in enumerate(inv_ids)}
    sku_to_i = {s: i for i, s in enumerate(selected)}
    B_mat = np.zeros((len(inv_ids), M), dtype=np.float64)
    B_mat[f_b["InvoiceNo"].map(inv_map).to_numpy(), f_b["StockCode"].map(sku_to_i).to_numpy()] = 1.0
    p1 = np.mean(B_mat, axis=0)
    p2 = (B_mat.T @ B_mat) / max(float(len(inv_ids)), 1.0)
    cov_mat = p2 - np.outer(p1, p1)

    r_basket = 100.0 * 0.25 * base_margin * p1
    Q_basket = np.zeros((M, M), dtype=np.float64)
    for i in range(M):
        for j in range(i + 1, M):
            avg_m = 0.5 * (base_margin[i] + base_margin[j])
            if selected[i][:4] == selected[j][:4]:
                val = -100.0 * avg_m * (0.45 * min(p1[i], p1[j]) + max(0.0, -cov_mat[i, j]))
            elif abs(cov_mat[i, j]) > 0.0015:
                val = 100.0 * avg_m * cov_mat[i, j] * 2.5
            else:
                val = 0.0
            Q_basket[i, j] = val
            Q_basket[j, i] = val

    st_basket = structural_pos_metrics(r_basket, Q_basket)
    basket_entry = {
        "label": "UCI Online Retail (basket)",
        "source": "UCI Online Retail invoices (DOI: 10.24432/C5BW33)",
        "M": M,
        "T": None,
        "n_invoices_active": int(len(inv_ids)),
        "n_invoices_total": int(df["InvoiceNo"].nunique()),
        "n_stores": 1,
        "promo_rate": None,
        "structural": {
            "n_edges": st_basket["n_edges"],
            "density": st_basket["density"],
            "f_halo": st_basket["f_halo"],
            "deg_mean": st_basket["deg_mean"],
            "eff_rank": st_basket["eff_rank"],
            "frustration_ratio": st_basket["frustration_ratio"],
        },
    }
    return daily_entry, basket_entry


def build_pos_artifacts(raw_dir: Path, out_npz: Path, out_json: Path) -> None:
    """Recompute derived Dominick's matrices and seven-panel Table S1 summary."""
    wber_path = _locate_file(raw_dir, ("dominicks/wber.csv", "wber.csv"))
    upcber_path = raw_dir / "dominicks" / "upcber.csv"
    if not upcber_path.is_file():
        upcber_path = raw_dir / "upcber.csv"
    wcso_path = _locate_file(raw_dir, ("dominicks_extra/wcso.csv", "dominicks/wcso.csv", "wcso.csv"))
    wojc_path = _locate_file(
        raw_dir, ("dominicks_extra/wojc_bayesm.csv", "dominicks/wojc_bayesm.csv", "wojc_bayesm.csv")
    )
    wtna_path = _locate_file(
        raw_dir, ("dominicks_extra/wtna_bayesm.csv", "dominicks/wtna_bayesm.csv", "wtna_bayesm.csv")
    )
    dh_path = _locate_file(
        raw_dir, ("dunnhumby_breakfast/Breakfast_at_the_Frat.xlsx", "Breakfast_at_the_Frat.xlsx")
    )
    uci_path = _locate_file(raw_dir, ("uci_online_retail/online_retail.xlsx", "online_retail.xlsx"))

    dom_panels = [
        ("Dominick's Beer", _load_dominicks_standard_csv(wber_path, "dominicks_beer", n_skus=50, chunksize=400_000, min_store_rows=15_000)),
        ("Dominick's Canned Soup", _load_dominicks_standard_csv(wcso_path, "dominicks_canned_soup", n_skus=50, chunksize=100_000, min_store_rows=2_000)),
        ("Dominick's Orange Juice", _load_dominicks_oj(wojc_path)),
        ("Dominick's Tuna", _load_dominicks_tuna(wtna_path)),
    ]

    npz_arrays: dict[str, np.ndarray] = {}
    datasets_json: dict[str, Any] = {}

    for display_label, panel in dom_panels:
        cat = panel["category"]
        controls = seasonal_controls(panel["weeks"], period=52.0, n_harmonics=3)
        eta_ols = estimate_cross_elasticities(
            panel["promo"], panel["log_units"], controls=controls, method="dense_ols", ridge=1e-3, clip_eta=2.5
        )
        eta_omp = estimate_cross_elasticities(
            panel["promo"], panel["log_units"], controls=controls, method="sparse_omp", max_neighbors=8, normalize_omp=True, clip_eta=2.5
        )
        r_ols, Q_ols = elasticities_to_bqp(
            eta_ols, panel["base_units"], panel["base_margin"], panel["promo_margin"]
        )
        r_omp, Q_omp = elasticities_to_bqp(
            eta_omp, panel["base_units"], panel["base_margin"], panel["promo_margin"]
        )
        st_ols = structural_pos_metrics(r_ols, Q_ols)
        st_omp = structural_pos_metrics(r_omp, Q_omp)

        prefix = f"{cat}__"
        npz_arrays[f"{prefix}M"] = np.asarray(panel["M"], dtype=np.int64)
        npz_arrays[f"{prefix}T"] = np.asarray(panel["T"], dtype=np.int64)
        npz_arrays[f"{prefix}n_stores"] = np.asarray(panel["n_stores"], dtype=np.int64)
        npz_arrays[f"{prefix}promo_rate"] = np.asarray(panel["promo_rate"], dtype=np.float64)
        npz_arrays[f"{prefix}sku_ids"] = panel["sku_ids"]
        npz_arrays[f"{prefix}base_units"] = panel["base_units"]
        npz_arrays[f"{prefix}base_price"] = panel["base_price"]
        npz_arrays[f"{prefix}base_margin"] = panel["base_margin"]
        npz_arrays[f"{prefix}promo_margin"] = panel["promo_margin"]
        npz_arrays[f"{prefix}wholesale_cost"] = panel["wholesale_cost"]
        npz_arrays[f"{prefix}eta_ols"] = eta_ols
        npz_arrays[f"{prefix}eta_omp"] = eta_omp
        npz_arrays[f"{prefix}r_ols"] = r_ols
        npz_arrays[f"{prefix}Q_ols"] = Q_ols
        npz_arrays[f"{prefix}r_omp"] = r_omp
        npz_arrays[f"{prefix}Q_omp"] = Q_omp

        datasets_json[cat] = {
            "label": display_label,
            "source": "Kilts Center Dominick's Finer Foods",
            "raw_rows": int(panel["raw_rows"]),
            "valid_rows": int(panel["valid_rows"]),
            "M": int(panel["M"]),
            "T": int(panel["T"]),
            "n_stores": int(panel["n_stores"]),
            "promo_rate": round(float(panel["promo_rate"]), 8),
            "profit_mean_pct": round(float(panel["profit_mean_pct"]), 8),
            "profit_median_pct": round(float(panel["profit_median_pct"]), 8),
            "loss_leader_frac": round(float(panel["loss_leader_frac"]), 8),
            "dense_ols": {
                "n_edges": int(st_ols["n_edges"]),
                "density": round(float(st_ols["density"]), 8),
                "f_halo": round(float(st_ols["f_halo"]), 8),
                "eff_rank": round(float(st_ols["eff_rank"]), 8),
                "frustration_ratio": round(float(st_ols["frustration_ratio"]), 8),
                "dr_ising_obj": round(float(st_ols["dr_ising_obj"]), 8),
            },
            "sparse_omp": {
                "n_edges": int(st_omp["n_edges"]),
                "density": round(float(st_omp["density"]), 8),
                "f_halo": round(float(st_omp["f_halo"]), 8),
                "deg_mean": round(float(st_omp["deg_mean"]), 8),
                "eff_rank": round(float(st_omp["eff_rank"]), 8),
                "frustration_ratio": round(float(st_omp["frustration_ratio"]), 8),
                "dr_ising_obj": round(float(st_omp["dr_ising_obj"]), 8),
            },
        }

    beer_scaling = _build_beer_scaling_slices(wber_path, upcber_path if upcber_path.is_file() else None)
    npz_arrays.update(beer_scaling)

    datasets_json["dunnhumby_breakfast_full"] = _audit_dunnhumby_breakfast(dh_path)
    uci_daily, uci_basket = _audit_uci_online_retail(uci_path)
    datasets_json["uci_online_retail_daily"] = uci_daily
    datasets_json["uci_online_retail_basket"] = uci_basket

    out_npz.parent.mkdir(parents=True, exist_ok=True)
    tmp_npz = out_npz.with_name(out_npz.stem + "_tmp.npz")
    np.savez_compressed(tmp_npz, **npz_arrays)
    os.replace(tmp_npz, out_npz)

    payload = {
        "meta": {
            "description": "Empirical POS interaction-structure summary for seven retail panels (Sec. II.B, SM Sec. S2, Table S1).",
            "primary_dominicks_categories": [
                "dominicks_beer",
                "dominicks_canned_soup",
                "dominicks_oj",
                "dominicks_tuna",
            ],
            "external_sign_audit_panels": [
                "dunnhumby_breakfast_full",
                "uci_online_retail_daily",
                "uci_online_retail_basket",
            ],
            "estimators": ["dense_ols", "sparse_omp_le8"],
        },
        "datasets": datasets_json,
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Rebuild derived Dominick's matrices and Table S1 empirical POS summary."
    )
    parser.add_argument("--raw-dir", type=Path, required=True, help="Directory with public Kilts/dunnhumby/UCI files.")
    parser.add_argument("--out-npz", type=Path, default=DEFAULT_OUT_NPZ, help="Output path for derived Dominick's .npz.")
    parser.add_argument("--out-json", type=Path, default=DEFAULT_OUT_JSON, help="Output path for pos_datasets.json.")
    args = parser.parse_args()

    build_pos_artifacts(args.raw_dir.resolve(), args.out_npz.resolve(), args.out_json.resolve())
    print(f"Wrote {args.out_npz} ({args.out_npz.stat().st_size:,} bytes)")
    print(f"Wrote {args.out_json} ({args.out_json.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
