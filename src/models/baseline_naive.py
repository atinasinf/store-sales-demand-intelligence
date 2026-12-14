"""DS-04: Leak-free 16-day Seasonal Naive baseline model.

Owner: TV1 | Reviewer: TV3 (QA-14)
Predicts horizon step k = 1..16 using ref_date = d - 7 * ceil(k / 7) <= T,
applying backward forward-fill (ffill <= T) across missing/closed days with
a 0.0 fallback when no prior history exists.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.models.validation import EVAL_SPLITS, get_splits, load_config, mae, rmsle  # noqa: E402

DEFAULT_CONFIG_PATH = REPO_ROOT / "config" / "config.yaml"
DEFAULT_DATASET_PATH = REPO_ROOT / "data" / "artifacts" / "ml_base_dataset.parquet"
DEFAULT_PRED_PATH = (
    REPO_ROOT / "data" / "artifacts" / "predictions" / "seasonal_naive.parquet"
)
DEFAULT_METRICS_PATH = (
    REPO_ROOT / "data" / "artifacts" / "metrics" / "seasonal_naive.json"
)
READ_COLUMNS = ["date", "store_nbr", "family", "sales", "is_missing_day"]
PRED_COLUMNS = ["split_name", "date", "store_nbr", "family", "y_true", "y_pred"]


def predict_seasonal_naive_split(
    train_df: pd.DataFrame,
    eval_df: pd.DataFrame,
    horizon: int = 16,
) -> tuple[pd.DataFrame, dict[str, float | int]]:
    """Generate leak-free seasonal naive predictions for one (train, eval) split."""
    if train_df.empty or eval_df.empty:
        raise ValueError("train_df and eval_df must both be non-empty")
    if horizon <= 0:
        raise ValueError(f"horizon must be positive, got {horizon}")

    req_train = {"date", "store_nbr", "family", "sales", "is_missing_day"}
    req_eval = {"date", "store_nbr", "family", "sales"}
    if not req_train.issubset(train_df.columns):
        missing = sorted(req_train.difference(train_df.columns))
        raise KeyError(f"train_df missing required columns: {missing}")
    if not req_eval.issubset(eval_df.columns):
        missing = sorted(req_eval.difference(eval_df.columns))
        raise KeyError(f"eval_df missing required columns: {missing}")

    train_dates = pd.to_datetime(train_df["date"]).astype("datetime64[ns]")
    eval_dates = pd.to_datetime(eval_df["date"]).astype("datetime64[ns]")
    if train_dates.isna().any() or eval_dates.isna().any():
        raise ValueError("date column contains invalid/NaT values")

    if train_df["family"].isna().any() or eval_df["family"].isna().any():
        raise ValueError("family column contains null values")

    cutoff = train_dates.max()
    assert eval_dates.min() > cutoff, "TIME ORDER VIOLATION!"

    is_missing = train_df["is_missing_day"].fillna(False).astype(bool).to_numpy()
    sales_vals = pd.to_numeric(train_df["sales"], errors="coerce").to_numpy(dtype=float)
    train_work = pd.DataFrame(
        {
            "hist_date": train_dates.to_numpy(),
            "store_nbr": train_df["store_nbr"].astype(np.int64).to_numpy(),
            "family": train_df["family"].astype(str).to_numpy(),
            "hist_sales": sales_vals,
        }
    )
    if train_work.duplicated(subset=["hist_date", "store_nbr", "family"]).any():
        raise ValueError("Duplicate (date, store_nbr, family) keys in train_df")

    eval_work = pd.DataFrame(
        {
            "date": eval_dates.to_numpy(),
            "store_nbr": eval_df["store_nbr"].astype(np.int64).to_numpy(),
            "family": eval_df["family"].astype(str).to_numpy(),
            "y_true": pd.to_numeric(eval_df["sales"], errors="raise").to_numpy(
                dtype=float
            ),
        }
    )
    if eval_work.duplicated(subset=["date", "store_nbr", "family"]).any():
        raise ValueError("Duplicate (date, store_nbr, family) keys in eval_df")

    k = (eval_work["date"] - cutoff).dt.days
    assert bool((k >= 1).all() and (k <= horizon).all()), (
        f"Eval dates must be within 1..{horizon} days after T={cutoff.date()}"
    )

    lag_k = 7 * np.ceil(k.to_numpy(dtype=float) / 7.0).astype(int)
    eval_work["ref_date"] = eval_work["date"] - pd.to_timedelta(lag_k, unit="D")
    assert bool((eval_work["ref_date"] <= cutoff).all()), "LEAKAGE: ref_date > T!"

    history_valid = train_work.loc[(~is_missing) & np.isfinite(sales_vals)]
    if not history_valid["hist_date"].is_monotonic_increasing:
        history_valid = history_valid.sort_values("hist_date", kind="mergesort")

    eval_sorted = eval_work.sort_values(
        ["ref_date", "store_nbr", "family"], kind="mergesort"
    )
    # Backward as-of join strictly uses observations <= ref_date (<= T), never bfill.
    merged = pd.merge_asof(
        eval_sorted,
        history_valid,
        left_on="ref_date",
        right_on="hist_date",
        by=["store_nbr", "family"],
        direction="backward",
    )
    observed_hist_dates = merged["hist_date"].dropna()
    assert bool((observed_hist_dates <= cutoff).all()), "LEAKAGE: hist_date > T!"

    n_rows = len(eval_work)
    fallback_mask = merged["hist_date"].isna()
    ffill_rows = int((~fallback_mask & (merged["hist_date"] < merged["ref_date"])).sum())
    fallback_zero_rows = int(fallback_mask.sum())

    merged["y_pred"] = np.clip(
        merged["hist_sales"].fillna(0.0).to_numpy(dtype=float), 0.0, None
    )
    out = (
        merged[["date", "store_nbr", "family", "y_true", "y_pred"]]
        .sort_values(["date", "store_nbr", "family"], kind="mergesort")
        .reset_index(drop=True)
    )

    yt_arr = out["y_true"].to_numpy(dtype=float)
    yp_arr = out["y_pred"].to_numpy(dtype=float)
    assert np.all(np.isfinite(yt_arr)) and np.all(yt_arr >= 0.0), "Invalid y_true"
    assert np.all(np.isfinite(yp_arr)) and np.all(yp_arr >= 0.0), "Invalid y_pred"

    stats: dict[str, float | int] = {
        "n_rows": n_rows,
        "ffill_rows": ffill_rows,
        "ffill_pct": round(100.0 * ffill_rows / n_rows, 6),
        "fallback_zero_rows": fallback_zero_rows,
        "fallback_zero_pct": round(100.0 * fallback_zero_rows / n_rows, 6),
    }
    return out, stats


def run_baseline_naive(
    config_path: str | Path = DEFAULT_CONFIG_PATH,
    dataset_path: str | Path = DEFAULT_DATASET_PATH,
    pred_path: str | Path = DEFAULT_PRED_PATH,
    metrics_path: str | Path = DEFAULT_METRICS_PATH,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Run Seasonal Naive across fold_1, fold_2, and local_test and save artifacts."""
    cfg = load_config(config_path)
    horizon = int(cfg["forecast"]["horizon"])

    df = pd.read_parquet(dataset_path, columns=READ_COLUMNS)
    df["date"] = pd.to_datetime(df["date"]).astype("datetime64[ns]")
    df = df.sort_values(
        ["date", "store_nbr", "family"], kind="mergesort"
    ).reset_index(drop=True)

    splits = get_splits(df, cfg, split_names=EVAL_SPLITS)

    frames: list[pd.DataFrame] = []
    scores: dict[str, tuple[float, float]] = {}
    ffill_pct_by_split: dict[str, float] = {}
    total_rows = total_ffill = total_fallback = 0

    t0 = time.perf_counter()
    for split_name in EVAL_SPLITS:
        train_mask, eval_mask = splits[split_name]
        pred_df, stats = predict_seasonal_naive_split(
            df.loc[train_mask], df.loc[eval_mask], horizon=horizon
        )
        pred_df.insert(0, "split_name", split_name)
        frames.append(pred_df)
        scores[split_name] = (
            rmsle(pred_df["y_true"], pred_df["y_pred"]),
            mae(pred_df["y_true"], pred_df["y_pred"]),
        )
        ffill_pct_by_split[split_name] = float(stats["ffill_pct"])
        total_rows += int(stats["n_rows"])
        total_ffill += int(stats["ffill_rows"])
        total_fallback += int(stats["fallback_zero_rows"])
    fit_seconds = float(time.perf_counter() - t0)

    preds_df = pd.concat(frames, ignore_index=True)[PRED_COLUMNS]
    metrics: dict[str, Any] = {
        "val_f1_rmsle": scores["fold_1"][0],
        "val_f2_rmsle": scores["fold_2"][0],
        "val_mean_rmsle": (scores["fold_1"][0] + scores["fold_2"][0]) / 2.0,
        "test_rmsle": scores["local_test"][0],
        "test_mae": scores["local_test"][1],
        "fit_seconds": round(fit_seconds, 6),
        "val_f1_mae": scores["fold_1"][1],
        "val_f2_mae": scores["fold_2"][1],
        "ffill_pct": round(100.0 * total_ffill / total_rows, 6),
        "fallback_zero_pct": round(100.0 * total_fallback / total_rows, 6),
        "ffill_pct_by_split": ffill_pct_by_split,
    }

    pred_out = Path(pred_path)
    metrics_out = Path(metrics_path)
    pred_out.parent.mkdir(parents=True, exist_ok=True)
    metrics_out.parent.mkdir(parents=True, exist_ok=True)

    preds_df.to_parquet(pred_out, index=False)
    metrics_out.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    return preds_df, metrics


if __name__ == "__main__":
    preds, metrics = run_baseline_naive()
    print(
        f"[DS-04 Seasonal Naive] rows={len(preds):,} | "
        f"fold_1_rmsle={metrics['val_f1_rmsle']:.4f} (mae={metrics['val_f1_mae']:.2f}) | "
        f"fold_2_rmsle={metrics['val_f2_rmsle']:.4f} (mae={metrics['val_f2_mae']:.2f}) | "
        f"val_mean_rmsle={metrics['val_mean_rmsle']:.4f} | "
        f"test_rmsle={metrics['test_rmsle']:.4f} | test_mae={metrics['test_mae']:.2f} | "
        f"fit_seconds={metrics['fit_seconds']:.3f}s | ffill_pct={metrics['ffill_pct']:.4f}%"
    )
    print(f"Saved predictions: {DEFAULT_PRED_PATH}")
    print(f"Saved metrics:     {DEFAULT_METRICS_PATH}")
