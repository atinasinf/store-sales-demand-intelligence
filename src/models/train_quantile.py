"""DS-09: LightGBM Quantile Regression (P10, P50, P90) & Safety Stock Band.

Owner: TV3 | Reviewer: TV1
Aligned with `config/config.yaml`, `config/core_families.json`, and Section 2.4 Dashboard Contract:
  - Builds leak-free `X_full` (30 features) via `build_full_features` on all 54 stores x 33 families
    before scoping training & evaluation to Top 10 Core Families (`core_families.json`).
  - Trains 3 independent LightGBM Quantile models (`alpha in {0.10, 0.50, 0.90}`) on
    `log1p(sales)` using a strict in-Train validation tail (`<= train_end`) for early stopping.
  - Applies `expm1`, non-negative clipping, and row-wise quantile sorting to eliminate
    100% of quantile crossings (`0 <= p10 <= p50 <= p90`).
  - Saves `data/artifacts/quantile_predictions.parquet` (25,920 rows) and
    `data/artifacts/metrics/quantile.json`.
"""

from __future__ import annotations

import inspect
import json
import sys
import time
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.features.features_base import build_base_features  # noqa: E402
from src.features.features_full import (  # noqa: E402
    FULL_FEATURE_COLUMNS,
    build_full_features,
)
from src.models.validation import (  # noqa: E402
    EVAL_SPLITS,
    get_split_masks,
    load_config,
    mae,
    pinball_loss,
    rmsle,
)

DEFAULT_CONFIG_PATH = REPO_ROOT / "config" / "config.yaml"
DEFAULT_DATASET_PATH = REPO_ROOT / "data" / "artifacts" / "ml_base_dataset.parquet"
DEFAULT_PRED_PATH = REPO_ROOT / "data" / "artifacts" / "quantile_predictions.parquet"
DEFAULT_METRICS_PATH = REPO_ROOT / "data" / "artifacts" / "metrics" / "quantile.json"

CATEGORICAL_FEATURES: tuple[str, ...] = (
    "store_nbr",
    "family",
    "city",
    "state",
    "store_type",
    "ml_cluster_id",
)
FORBIDDEN_FEATURES: set[str] = {
    "transactions",
    "transactions_day",
    "is_anomaly_day",
    "is_missing_day",
    "dcoilwtico_ffill",
    "orig_cluster_kaggle",
    "sales",
    "date",
}
OUTPUT_COLUMNS: list[str] = [
    "split_name",
    "date",
    "store_nbr",
    "family",
    "ml_cluster_id",
    "y_true",
    "p10",
    "p50",
    "p90",
]


def load_core_families(path: str | Path) -> list[str]:
    """Load and validate the locked Top 10 Core Families list."""
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    families = payload.get("core_families")
    if (
        not isinstance(families, list)
        or len(families) != 10
        or len(set(families)) != 10
    ):
        raise ValueError(f"Expected exactly 10 unique core families in {path}, got {families}")
    return [str(fam) for fam in families]


def _encode_categoricals(
    train_x: pd.DataFrame,
    other_frames: tuple[pd.DataFrame, ...],
    cat_cols: tuple[str, ...] = CATEGORICAL_FEATURES,
) -> tuple[pd.DataFrame, tuple[pd.DataFrame, ...]]:
    """Apply consistent pandas CategoricalDtype learned strictly from Train."""
    tr_out = train_x.copy()
    others_out = [df.copy() for df in other_frames]
    for col in cat_cols:
        cats = pd.Index(sorted(tr_out[col].dropna().unique().tolist()))
        dtype = pd.CategoricalDtype(categories=cats, ordered=False)
        tr_out[col] = tr_out[col].astype(dtype)
        for frame in others_out:
            frame[col] = frame[col].astype(dtype)
    return tr_out, tuple(others_out)


def _train_single_quantile(
    x_train: pd.DataFrame,
    y_train_log: np.ndarray,
    x_val: pd.DataFrame,
    y_val_log: np.ndarray,
    x_eval: pd.DataFrame,
    alpha: float,
    seed: int,
) -> tuple[np.ndarray, int]:
    """Fit one LightGBM Quantile regressor with strictly in-Train early stopping."""
    model = lgb.LGBMRegressor(
        objective="quantile",
        alpha=float(alpha),
        n_estimators=600,
        learning_rate=0.05,
        num_leaves=63,
        min_child_samples=50,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.8,
        random_state=seed,
        n_jobs=-1,
        verbosity=-1,
    )
    fit_params = inspect.signature(model.fit).parameters
    fit_kwargs: dict[str, Any] = {
        "callbacks": [lgb.early_stopping(stopping_rounds=40, verbose=False)],
    }
    if "eval_X" in fit_params and "eval_y" in fit_params:
        fit_kwargs["eval_X"] = x_val
        fit_kwargs["eval_y"] = y_val_log
    else:
        fit_kwargs["eval_set"] = [(x_val, y_val_log)]
    model.fit(x_train, y_train_log, **fit_kwargs)
    pred_log = model.predict(x_eval)
    pred_sales = np.clip(np.expm1(pred_log), 0.0, None)
    best_iter = int(getattr(model, "best_iteration_", 0) or model.n_estimators)
    return pred_sales.astype(float), best_iter


def run_quantile_training(
    config_path: str | Path = DEFAULT_CONFIG_PATH,
    dataset_path: str | Path = DEFAULT_DATASET_PATH,
    pred_path: str | Path = DEFAULT_PRED_PATH,
    metrics_path: str | Path = DEFAULT_METRICS_PATH,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Train LightGBM P10/P50/P90 quantile models across folds and export artifacts."""
    assert FORBIDDEN_FEATURES.isdisjoint(FULL_FEATURE_COLUMNS), (
        "Leakage/forbidden column detected in FULL_FEATURE_COLUMNS!"
    )

    cfg = load_config(config_path)
    horizon = int(cfg["forecast"]["horizon"])
    seed = int(cfg["project"]["random_seed"])
    alphas = [float(a) for a in cfg["quantiles"]["alphas"]]
    assert alphas == [0.10, 0.50, 0.90], f"Expected [0.10, 0.50, 0.90], got {alphas}"

    scope_rel = Path(cfg["quantiles"]["scope_file"])
    scope_path = scope_rel if scope_rel.is_absolute() else (REPO_ROOT / scope_rel)
    core_families = load_core_families(scope_path)
    core_set = set(core_families)

    df = pd.read_parquet(dataset_path)

    # Compute shared X_base (28 cols) once across all 54 stores x 33 families,
    # and align `is_missing_day` strictly on keys so closure days are excluded from Train only.
    shared_base = build_base_features(df, cfg)
    df_sorted = df.sort_values(["store_nbr", "family", "date"]).reset_index(drop=True)
    assert (df_sorted["store_nbr"].to_numpy() == shared_base["store_nbr"].to_numpy()).all()
    assert (df_sorted["family"].to_numpy() == shared_base["family"].to_numpy()).all()
    assert (
        pd.to_datetime(df_sorted["date"]).to_numpy()
        == pd.to_datetime(shared_base["date"]).to_numpy()
    ).all()
    is_missing_arr = df_sorted["is_missing_day"].fillna(False).to_numpy(dtype=bool)

    print(
        f"DS-09 Config: alphas={alphas}, core_families={len(core_families)}, "
        f"features={len(FULL_FEATURE_COLUMNS)}, seed={seed}"
    )

    split_frames: list[pd.DataFrame] = []
    split_metrics: dict[str, dict[str, Any]] = {}
    total_crossing_rows = 0
    total_eval_rows = 0

    t_total_start = time.perf_counter()
    for split_name in EVAL_SPLITS:
        full_df = build_full_features(df, cfg, split_name, base_df=shared_base)
        dates_ts = pd.to_datetime(full_df["date"])
        train_mask, eval_mask = get_split_masks(dates_ts, cfg, split_name)
        core_mask = full_df["family"].isin(core_set)

        train_core_mask = train_mask & core_mask & (~is_missing_arr)
        eval_core_mask = eval_mask & core_mask

        train_core = full_df.loc[train_core_mask].copy()
        eval_core = full_df.loc[eval_core_mask].copy()
        expected_eval_rows = horizon * 54 * len(core_families)
        assert len(eval_core) == expected_eval_rows, (
            f"Expected {expected_eval_rows} eval rows in '{split_name}', got {len(eval_core)}"
        )

        # Strict in-Train chronological early-stopping split (last `horizon` days <= train_end).
        tr_dates = pd.to_datetime(train_core["date"])
        train_end = pd.Timestamp(cfg["splits"][split_name]["train_end"])
        inner_val_start = train_end - pd.Timedelta(days=horizon - 1)
        inner_tr_mask = tr_dates < inner_val_start
        inner_va_mask = (tr_dates >= inner_val_start) & (tr_dates <= train_end)
        assert tr_dates[inner_tr_mask].max() < tr_dates[inner_va_mask].min()
        assert tr_dates[inner_va_mask].max() <= train_end

        x_inner_tr = train_core.loc[inner_tr_mask, FULL_FEATURE_COLUMNS]
        y_inner_tr_log = np.log1p(
            np.clip(train_core.loc[inner_tr_mask, "sales"].to_numpy(dtype=float), 0.0, None)
        )
        x_inner_va = train_core.loc[inner_va_mask, FULL_FEATURE_COLUMNS]
        y_inner_va_log = np.log1p(
            np.clip(train_core.loc[inner_va_mask, "sales"].to_numpy(dtype=float), 0.0, None)
        )
        x_eval = eval_core[FULL_FEATURE_COLUMNS]

        x_inner_tr_enc, (x_inner_va_enc, x_eval_enc) = _encode_categoricals(
            x_inner_tr, (x_inner_va, x_eval)
        )

        t_split = time.perf_counter()
        raw_preds: dict[float, np.ndarray] = {}
        best_iters: dict[str, int] = {}
        for alpha in alphas:
            pred_arr, best_it = _train_single_quantile(
                x_train=x_inner_tr_enc,
                y_train_log=y_inner_tr_log,
                x_val=x_inner_va_enc,
                y_val_log=y_inner_va_log,
                x_eval=x_eval_enc,
                alpha=alpha,
                seed=seed,
            )
            raw_preds[alpha] = pred_arr
            best_iters[f"p{int(round(alpha * 100))}"] = best_it
        split_fit_sec = float(time.perf_counter() - t_split)

        p10_raw = raw_preds[0.10]
        p50_raw = raw_preds[0.50]
        p90_raw = raw_preds[0.90]

        crossing_mask = (p10_raw > p50_raw) | (p50_raw > p90_raw) | (p10_raw > p90_raw)
        n_cross = int(crossing_mask.sum())
        cross_pct = 100.0 * n_cross / len(eval_core)
        total_crossing_rows += n_cross
        total_eval_rows += len(eval_core)

        # Post-process row-wise sorting to guarantee 0 <= p10 <= p50 <= p90 on 100% of rows
        q_mat = np.sort(np.column_stack([p10_raw, p50_raw, p90_raw]), axis=1)
        p10, p50, p90 = q_mat[:, 0], q_mat[:, 1], q_mat[:, 2]

        assert np.all(np.isfinite(q_mat)), f"Non-finite quantile predictions in '{split_name}'"
        assert bool((p10 >= 0.0).all()), f"Negative p10 in '{split_name}'"
        assert bool((p10 <= p50).all()) and bool((p50 <= p90).all()), (
            f"Quantile crossing remains after sort in '{split_name}'"
        )

        y_true = np.clip(eval_core["sales"].to_numpy(dtype=float), 0.0, None)
        pb10 = pinball_loss(y_true, p10, 0.10)
        pb50 = pinball_loss(y_true, p50, 0.50)
        pb90 = pinball_loss(y_true, p90, 0.90)
        cov_pct = float(100.0 * np.mean((y_true >= p10) & (y_true <= p90)))
        mean_ss = float(np.mean(p90 - p50))

        split_metrics[split_name] = {
            "pinball_p10": round(pb10, 4),
            "pinball_p50": round(pb50, 4),
            "pinball_p90": round(pb90, 4),
            "empirical_coverage_pct": round(cov_pct, 2),
            "p50_rmsle": round(rmsle(y_true, p50), 4),
            "p50_mae": round(mae(y_true, p50), 4),
            "mean_safety_stock": round(mean_ss, 2),
            "crossing_rows_before_sort": n_cross,
            "crossing_pct_before_sort": round(cross_pct, 4),
            "best_iterations": best_iters,
            "fit_seconds": round(split_fit_sec, 2),
        }

        split_out = pd.DataFrame(
            {
                "split_name": split_name,
                "date": pd.to_datetime(eval_core["date"]).astype("datetime64[ns]"),
                "store_nbr": eval_core["store_nbr"].astype(np.int64),
                "family": eval_core["family"].astype(str),
                "ml_cluster_id": eval_core["ml_cluster_id"].astype(np.int64),
                "y_true": y_true,
                "p10": p10,
                "p50": p50,
                "p90": p90,
            }
        )
        split_frames.append(split_out)

        print(
            f"[{split_name}] rows={len(split_out):,} | crossing_before_sort={n_cross} ({cross_pct:.2f}%) | "
            f"Pinball(P10={pb10:.4f}, P50={pb50:.4f}, P90={pb90:.4f}) | "
            f"Coverage={cov_pct:.2f}% | P50_RMSLE={split_metrics[split_name]['p50_rmsle']:.4f} | "
            f"fit={split_fit_sec:.2f}s"
        )

    total_fit_seconds = float(time.perf_counter() - t_total_start)

    preds_df = (
        pd.concat(split_frames, ignore_index=True)[OUTPUT_COLUMNS]
        .sort_values(["split_name", "date", "store_nbr", "family"], kind="mergesort")
        .reset_index(drop=True)
    )

    assert len(preds_df) == 3 * horizon * 54 * 10, (
        f"Expected 25,920 rows, got {len(preds_df)}"
    )
    assert int(preds_df.isna().sum().sum()) == 0, "NaNs detected in quantile_predictions.parquet!"
    assert not preds_df.duplicated(subset=["split_name", "date", "store_nbr", "family"]).any(), (
        "Duplicate primary keys in quantile_predictions.parquet!"
    )
    assert set(preds_df["split_name"].unique()) == set(EVAL_SPLITS)
    assert set(preds_df["family"].unique()) == core_set
    assert bool((preds_df["p10"] >= 0.0).all())
    assert bool((preds_df["p10"] <= preds_df["p50"]).all())
    assert bool((preds_df["p50"] <= preds_df["p90"]).all())

    val_mean = {
        "pinball_p10": round(
            (split_metrics["fold_1"]["pinball_p10"] + split_metrics["fold_2"]["pinball_p10"]) / 2.0,
            4,
        ),
        "pinball_p50": round(
            (split_metrics["fold_1"]["pinball_p50"] + split_metrics["fold_2"]["pinball_p50"]) / 2.0,
            4,
        ),
        "pinball_p90": round(
            (split_metrics["fold_1"]["pinball_p90"] + split_metrics["fold_2"]["pinball_p90"]) / 2.0,
            4,
        ),
        "empirical_coverage_pct": round(
            (
                split_metrics["fold_1"]["empirical_coverage_pct"]
                + split_metrics["fold_2"]["empirical_coverage_pct"]
            )
            / 2.0,
            2,
        ),
    }

    lt = split_metrics["local_test"]
    metrics_payload: dict[str, Any] = {
        # Top-level contract fields consumed directly by merge_metrics.py & Dashboard Section 2.4
        "pinball_p10": lt["pinball_p10"],
        "pinball_p50": lt["pinball_p50"],
        "pinball_p90": lt["pinball_p90"],
        "empirical_coverage_pct": lt["empirical_coverage_pct"],
        "val_mean": val_mean,
        "splits": split_metrics,
        "core_families": core_families,
        "alphas": alphas,
        "fit_seconds": round(total_fit_seconds, 2),
        "crossing_rows_before_sort": total_crossing_rows,
        "crossing_pct_before_sort": round(100.0 * total_crossing_rows / total_eval_rows, 4),
    }

    pred_out = Path(pred_path)
    metrics_out = Path(metrics_path)
    pred_out.parent.mkdir(parents=True, exist_ok=True)
    metrics_out.parent.mkdir(parents=True, exist_ok=True)

    preds_df.to_parquet(pred_out, index=False)
    metrics_out.write_text(json.dumps(metrics_payload, indent=2), encoding="utf-8")

    print(
        f"\n[DS-09 Summary] val_mean={val_mean} | local_test(P10={lt['pinball_p10']}, "
        f"P50={lt['pinball_p50']}, P90={lt['pinball_p90']}, Cov={lt['empirical_coverage_pct']}%) | "
        f"total_crossing_before_sort={total_crossing_rows}/{total_eval_rows} "
        f"({metrics_payload['crossing_pct_before_sort']:.2f}%) | total_time={total_fit_seconds:.2f}s"
    )
    print(f"Saved predictions: {pred_out} ({len(preds_df):,} rows)")
    print(f"Saved metrics:     {metrics_out}")

    return preds_df, metrics_payload


if __name__ == "__main__":
    run_quantile_training()
