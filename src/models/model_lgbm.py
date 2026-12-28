"""DS-07: LightGBM Direct 16-Day Forecast & Honest Multi-Seed Ablation (`X_base` vs `X_full`).

Owner: TV1 | Reviewer: TV2 (QA-16) | Fair-Comparison Audit: TV3 (QA-14)
Aligned with `src/models/train_quantile.py` (TV3 anti-leakage standard), `config/config.yaml`,
and Section 2.4 Dashboard Contract:
  - Computes shared `X_base` (28 features) once via `build_base_features`, then builds per-fold
    `X_full` (30 features: +`ml_cluster_id`, +`anomaly_cnt_28d`) via `build_full_features`
    fitting IsolationForest & K-Means strictly on each fold's Train split (`<= train_end`).
  - Excludes calendar-padded closure rows (`is_missing_day == True`) from Train loss only,
    after lag/rolling computation, while keeping 100% of Eval rows (28,512/split).
  - Uses a strict in-Train validation tail (`horizon = 16` days ending at `train_end`) for
    `early_stopping(50)` and fits `CategoricalDtype` strictly on `inner_train` — never
    touching `fold_1`, `fold_2`, or `local_test` during training.
  - Trains `LGBMRegressor(objective="regression")` on `log1p(sales)` across `ablation_seeds`
    `[42, 100, 2026]` for both `X_base` and `X_full`, reporting honest `mean ± std`.
  - Exports:
      - `data/artifacts/predictions/lightgbm.parquet` (85,536 rows from `X_full`, `seed=42`)
      - `data/artifacts/metrics/lightgbm.json` (KPI contract + multi-seed ablation + Table 3.1)
      - `data/artifacts/models/lightgbm_models.joblib` (trained models & categories for DS-10)
"""

from __future__ import annotations

import argparse
import gc
import inspect
import json
import sys
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.features.features_base import (  # noqa: E402
    BASE_FEATURE_COLUMNS,
    build_base_features,
    build_train_filter_and_weights,
    get_base_columns,
)
from src.features.features_full import (  # noqa: E402
    FULL_FEATURE_COLUMNS,
    build_full_features,
    get_full_columns,
)
from src.models.validation import (  # noqa: E402
    EVAL_SPLITS,
    get_cv_folds_v41,
    get_local_test_split,
    get_split_masks,
    load_config,
    mae,
    rmsle,
)

DEFAULT_CONFIG_PATH = REPO_ROOT / "config" / "config.yaml"
DEFAULT_DATASET_PATH = REPO_ROOT / "data" / "artifacts" / "ml_base_dataset.parquet"
DEFAULT_PRED_PATH = REPO_ROOT / "data" / "artifacts" / "predictions" / "lightgbm.parquet"
DEFAULT_METRICS_PATH = REPO_ROOT / "data" / "artifacts" / "metrics" / "lightgbm.json"
DEFAULT_MODEL_PATH = REPO_ROOT / "data" / "artifacts" / "models" / "lightgbm_models.joblib"
DEFAULT_TUNING_DIR = REPO_ROOT / "data" / "artifacts" / "tuning"
DEFAULT_M1_PATH = DEFAULT_TUNING_DIR / "lightgbm_m1_protocol.json"
DEFAULT_M2_PATH = DEFAULT_TUNING_DIR / "lightgbm_m2_feature_v2.json"
DEFAULT_M3_TUNING_PATH = DEFAULT_TUNING_DIR / "lightgbm_best_params.json"
DEFAULT_IF_TUNING_PATH = DEFAULT_TUNING_DIR / "isolation_forest_best_params.json"
DEFAULT_M3_STORAGE_PATH = DEFAULT_TUNING_DIR / "checkpoints" / "lightgbm_m3_optuna.db"
DEFAULT_M3_DRY_RUN_DIR = DEFAULT_TUNING_DIR / "dry_run_m3"

BASE_CATEGORICAL_FEATURES: tuple[str, ...] = (
    "store_nbr",
    "family",
    "city",
    "state",
    "store_type",
)
FULL_CATEGORICAL_FEATURES: tuple[str, ...] = (
    *BASE_CATEGORICAL_FEATURES,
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
PRED_COLUMNS: list[str] = ["split_name", "date", "store_nbr", "family", "y_true", "y_pred"]

LGBM_PARAMS: dict[str, Any] = {
    "objective": "regression",
    "n_estimators": 2000,
    "learning_rate": 0.05,
    "num_leaves": 63,
    "min_child_samples": 50,
    "subsample": 0.8,
    "subsample_freq": 1,
    "colsample_bytree": 0.8,
    "n_jobs": -1,
    "verbosity": -1,
}
EARLY_STOPPING_ROUNDS = 50


def _encode_categoricals(
    train_x: pd.DataFrame,
    other_frames: tuple[pd.DataFrame, ...],
    cat_cols: tuple[str, ...],
) -> tuple[pd.DataFrame, tuple[pd.DataFrame, ...], dict[str, list[Any]]]:
    """Apply consistent pandas CategoricalDtype learned strictly from inner-Train."""
    tr_out = train_x.copy()
    others_out = [df.copy() for df in other_frames]
    categories_map: dict[str, list[Any]] = {}
    for col in cat_cols:
        cats = pd.Index(sorted(tr_out[col].dropna().unique().tolist()))
        categories_map[col] = cats.tolist()
        dtype = pd.CategoricalDtype(categories=cats, ordered=False)
        tr_out[col] = tr_out[col].astype(dtype)
        for frame in others_out:
            frame[col] = frame[col].astype(dtype)
    return tr_out, tuple(others_out), categories_map


def _train_single_lgbm(
    x_train: pd.DataFrame,
    y_train_log: np.ndarray,
    x_val: pd.DataFrame,
    y_val_log: np.ndarray,
    x_eval: pd.DataFrame,
    seed: int,
) -> tuple[np.ndarray, int, float, lgb.LGBMRegressor]:
    """Fit one LightGBM Regressor on log1p(sales) with strictly in-Train early stopping."""
    model = lgb.LGBMRegressor(**LGBM_PARAMS, random_state=int(seed))
    fit_params = inspect.signature(model.fit).parameters
    fit_kwargs: dict[str, Any] = {
        "callbacks": [lgb.early_stopping(stopping_rounds=EARLY_STOPPING_ROUNDS, verbose=False)],
    }
    if "eval_X" in fit_params and "eval_y" in fit_params:
        fit_kwargs["eval_X"] = x_val
        fit_kwargs["eval_y"] = y_val_log
    else:
        fit_kwargs["eval_set"] = [(x_val, y_val_log)]

    t0 = time.perf_counter()
    model.fit(x_train, y_train_log, **fit_kwargs)
    pred_log = model.predict(x_eval)
    fit_sec = float(time.perf_counter() - t0)

    pred_sales = np.clip(np.expm1(pred_log), 0.0, None).astype(float)
    best_iter = int(getattr(model, "best_iteration_", 0) or model.n_estimators)
    return pred_sales, best_iter, fit_sec, model


def _mean_std(values: list[float]) -> tuple[float, float]:
    """Compute exact population mean and std across seeds."""
    arr = np.asarray(values, dtype=float)
    return float(np.mean(arr)), float(np.std(arr))


def run_lgbm_ablation(
    config_path: str | Path = DEFAULT_CONFIG_PATH,
    dataset_path: str | Path = DEFAULT_DATASET_PATH,
    pred_path: str | Path = DEFAULT_PRED_PATH,
    metrics_path: str | Path = DEFAULT_METRICS_PATH,
    model_path: str | Path | None = DEFAULT_MODEL_PATH,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Run LightGBM multi-seed ablation (X_base vs X_full) and export DS-07 artifacts."""
    assert FORBIDDEN_FEATURES.isdisjoint(BASE_FEATURE_COLUMNS), (
        "Leakage/forbidden column detected in BASE_FEATURE_COLUMNS!"
    )
    assert FORBIDDEN_FEATURES.isdisjoint(FULL_FEATURE_COLUMNS), (
        "Leakage/forbidden column detected in FULL_FEATURE_COLUMNS!"
    )
    assert len(BASE_FEATURE_COLUMNS) == 28, f"Expected 28 base features, got {len(BASE_FEATURE_COLUMNS)}"
    assert len(FULL_FEATURE_COLUMNS) == 30, f"Expected 30 full features, got {len(FULL_FEATURE_COLUMNS)}"

    cfg = load_config(config_path)
    horizon = int(cfg["forecast"]["horizon"])
    primary_seed = int(cfg["project"]["random_seed"])
    ablation_seeds = [int(s) for s in cfg["project"]["ablation_seeds"]]
    assert primary_seed in ablation_seeds, (
        f"primary_seed={primary_seed} must be included in ablation_seeds={ablation_seeds}"
    )

    df = pd.read_parquet(dataset_path)

    # Build shared X_base (28 cols) once across full calendar grid, and align `is_missing_day` on keys.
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
        f"DS-07 Config: horizon={horizon} | primary_seed={primary_seed} | "
        f"ablation_seeds={ablation_seeds} | X_base={len(BASE_FEATURE_COLUMNS)} | "
        f"X_full={len(FULL_FEATURE_COLUMNS)}"
    )

    pred_frames: list[pd.DataFrame] = []
    saved_models: dict[str, dict[str, Any]] = {}
    per_seed: dict[str, dict[int, dict[str, dict[str, float | int]]]] = {
        "x_base": {sd: {} for sd in ablation_seeds},
        "x_full": {sd: {} for sd in ablation_seeds},
    }
    primary_fit_seconds = 0.0
    ablation_total_fit_seconds = 0.0

    for split_name in EVAL_SPLITS:
        full_df = build_full_features(df, cfg, split_name, base_df=shared_base)
        assert full_df[BASE_FEATURE_COLUMNS].equals(shared_base[BASE_FEATURE_COLUMNS]), (
            f"build_full_features mutated X_base columns in '{split_name}'!"
        )

        dates_ts = pd.to_datetime(full_df["date"])
        train_mask, eval_mask = get_split_masks(dates_ts, cfg, split_name)

        train_valid = full_df.loc[train_mask & (~is_missing_arr)].copy()
        eval_slice = full_df.loc[eval_mask].copy()
        expected_eval_rows = horizon * 54 * 33
        assert len(eval_slice) == expected_eval_rows, (
            f"Expected {expected_eval_rows} eval rows in '{split_name}', got {len(eval_slice)}"
        )
        assert int(eval_slice[FULL_FEATURE_COLUMNS].isna().sum().sum()) == 0, (
            f"NaNs detected in eval features for '{split_name}'!"
        )

        # Strict in-Train chronological early-stopping split (last `horizon` days <= train_end).
        tr_dates = pd.to_datetime(train_valid["date"])
        train_end = pd.Timestamp(cfg["splits"][split_name]["train_end"])
        inner_val_start = train_end - pd.Timedelta(days=horizon - 1)
        inner_tr_mask = tr_dates < inner_val_start
        inner_va_mask = (tr_dates >= inner_val_start) & (tr_dates <= train_end)
        assert bool(inner_tr_mask.any()) and bool(inner_va_mask.any()), (
            f"Empty inner split in '{split_name}'"
        )
        assert tr_dates[inner_tr_mask].max() < tr_dates[inner_va_mask].min()
        assert tr_dates[inner_va_mask].max() <= train_end
        assert tr_dates[inner_va_mask].max() < pd.to_datetime(eval_slice["date"]).min()

        y_inner_tr_log = np.log1p(
            np.clip(train_valid.loc[inner_tr_mask, "sales"].to_numpy(dtype=float), 0.0, None)
        )
        y_inner_va_log = np.log1p(
            np.clip(train_valid.loc[inner_va_mask, "sales"].to_numpy(dtype=float), 0.0, None)
        )
        y_true = np.clip(eval_slice["sales"].to_numpy(dtype=float), 0.0, None)

        variant_specs = (
            ("x_base", BASE_FEATURE_COLUMNS, BASE_CATEGORICAL_FEATURES),
            ("x_full", FULL_FEATURE_COLUMNS, FULL_CATEGORICAL_FEATURES),
        )
        for variant_key, feat_cols, cat_cols in variant_specs:
            x_tr_enc, (x_va_enc, x_ev_enc), categories_map = _encode_categoricals(
                train_valid.loc[inner_tr_mask, feat_cols],
                (
                    train_valid.loc[inner_va_mask, feat_cols],
                    eval_slice[feat_cols],
                ),
                cat_cols=cat_cols,
            )

            for seed in ablation_seeds:
                pred_sales, best_iter, fit_sec, model = _train_single_lgbm(
                    x_train=x_tr_enc,
                    y_train_log=y_inner_tr_log,
                    x_val=x_va_enc,
                    y_val_log=y_inner_va_log,
                    x_eval=x_ev_enc,
                    seed=seed,
                )
                assert np.all(np.isfinite(pred_sales)) and bool((pred_sales >= 0.0).all()), (
                    f"Invalid predictions for {variant_key}, split={split_name}, seed={seed}"
                )

                split_rmsle = rmsle(y_true, pred_sales)
                split_mae = mae(y_true, pred_sales)
                ablation_total_fit_seconds += fit_sec

                per_seed[variant_key][seed][split_name] = {
                    "rmsle": split_rmsle,
                    "mae": split_mae,
                    "best_iteration": best_iter,
                    "fit_seconds": round(fit_sec, 4),
                }

                if variant_key == "x_full" and seed == primary_seed:
                    primary_fit_seconds += fit_sec
                    pred_frames.append(
                        pd.DataFrame(
                            {
                                "split_name": split_name,
                                "date": pd.to_datetime(eval_slice["date"]).astype("datetime64[ns]"),
                                "store_nbr": eval_slice["store_nbr"].astype(np.int64),
                                "family": eval_slice["family"].astype(str),
                                "y_true": y_true,
                                "y_pred": pred_sales,
                            }
                        )
                    )
                    saved_models[split_name] = {
                        "model": model,
                        "feature_columns": list(FULL_FEATURE_COLUMNS),
                        "categorical_features": list(FULL_CATEGORICAL_FEATURES),
                        "categories_map": categories_map,
                        "best_iteration": best_iter,
                        "train_start": str(cfg["splits"][split_name]["train_start"]),
                        "train_end": str(train_end.date()),
                        "inner_val_start": str(inner_val_start.date()),
                        "seed": primary_seed,
                        "variant": "X_full",
                    }

                print(
                    f"[{split_name} | {variant_key} | seed={seed}] "
                    f"RMSLE={split_rmsle:.4f} | MAE={split_mae:.2f} | "
                    f"best_iter={best_iter} | fit={fit_sec:.2f}s"
                )

    preds_df = (
        pd.concat(pred_frames, ignore_index=True)[PRED_COLUMNS]
        .sort_values(["split_name", "date", "store_nbr", "family"], kind="mergesort")
        .reset_index(drop=True)
    )

    assert len(preds_df) == len(EVAL_SPLITS) * horizon * 54 * 33, (
        f"Expected 85,536 rows, got {len(preds_df)}"
    )
    assert int(preds_df.isna().sum().sum()) == 0, "NaNs detected in lightgbm.parquet!"
    assert not preds_df.duplicated(subset=["split_name", "date", "store_nbr", "family"]).any(), (
        "Duplicate primary keys in lightgbm.parquet!"
    )
    assert set(preds_df["split_name"].unique()) == set(EVAL_SPLITS)
    assert np.all(np.isfinite(preds_df["y_true"])) and bool((preds_df["y_true"] >= 0.0).all())
    assert np.all(np.isfinite(preds_df["y_pred"])) and bool((preds_df["y_pred"] >= 0.0).all())

    def summarize_variant(variant_key: str) -> dict[str, Any]:
        f1_rmsles = [float(per_seed[variant_key][sd]["fold_1"]["rmsle"]) for sd in ablation_seeds]
        f2_rmsles = [float(per_seed[variant_key][sd]["fold_2"]["rmsle"]) for sd in ablation_seeds]
        val_means = [(f1 + f2) / 2.0 for f1, f2 in zip(f1_rmsles, f2_rmsles)]
        test_rmsles = [
            float(per_seed[variant_key][sd]["local_test"]["rmsle"]) for sd in ablation_seeds
        ]
        test_maes = [
            float(per_seed[variant_key][sd]["local_test"]["mae"]) for sd in ablation_seeds
        ]
        f1_m, f1_s = _mean_std(f1_rmsles)
        f2_m, f2_s = _mean_std(f2_rmsles)
        vm_m, vm_s = _mean_std(val_means)
        tr_m, tr_s = _mean_std(test_rmsles)
        tm_m, tm_s = _mean_std(test_maes)
        return {
            "val_f1_rmsle": {"mean": f1_m, "std": f1_s},
            "val_f2_rmsle": {"mean": f2_m, "std": f2_s},
            "val_mean_rmsle": {"mean": vm_m, "std": vm_s},
            "test_rmsle": {"mean": tr_m, "std": tr_s},
            "test_mae": {"mean": tm_m, "std": tm_s},
        }

    base_summary = summarize_variant("x_base")
    full_summary = summarize_variant("x_full")

    base_mean = base_summary["val_mean_rmsle"]["mean"]
    base_std = base_summary["val_mean_rmsle"]["std"]
    full_mean = full_summary["val_mean_rmsle"]["mean"]
    full_std = full_summary["val_mean_rmsle"]["std"]

    primary_runs = per_seed["x_full"][primary_seed]
    val_f1_rmsle = float(primary_runs["fold_1"]["rmsle"])
    val_f2_rmsle = float(primary_runs["fold_2"]["rmsle"])
    val_mean_rmsle = (val_f1_rmsle + val_f2_rmsle) / 2.0
    test_rmsle = float(primary_runs["local_test"]["rmsle"])
    test_mae = float(primary_runs["local_test"]["mae"])

    metrics_payload: dict[str, Any] = {
        # Primary model metrics (X_full, seed=42) matching predictions/lightgbm.parquet & Dashboard contract
        "val_f1_rmsle": val_f1_rmsle,
        "val_f2_rmsle": val_f2_rmsle,
        "val_mean_rmsle": val_mean_rmsle,
        "test_rmsle": test_rmsle,
        "test_mae": test_mae,
        "fit_seconds": round(primary_fit_seconds, 4),
        "val_f1_mae": float(primary_runs["fold_1"]["mae"]),
        "val_f2_mae": float(primary_runs["fold_2"]["mae"]),
        "primary_variant": "X_full",
        "primary_seed": primary_seed,
        "ablation_total_fit_seconds": round(ablation_total_fit_seconds, 4),
        "feature_counts": {
            "x_base": len(BASE_FEATURE_COLUMNS),
            "x_full": len(FULL_FEATURE_COLUMNS),
        },
        "ablation_multiseed": {
            "base_mean": base_mean,
            "base_std": base_std,
            "full_mean": full_mean,
            "full_std": full_std,
            "delta_val_mean_rmsle": base_mean - full_mean,
            "seeds": ablation_seeds,
        },
        "table_3_1": {
            "x_base": base_summary,
            "x_full": full_summary,
        },
        "per_seed": {
            variant_key: {str(sd): splits for sd, splits in seed_map.items()}
            for variant_key, seed_map in per_seed.items()
        },
        "hyperparameters": {
            **LGBM_PARAMS,
            "early_stopping_rounds": EARLY_STOPPING_ROUNDS,
            "inner_val_days": horizon,
            "target_transform": cfg["forecast"]["target_transform"],
        },
    }

    pred_out = Path(pred_path)
    metrics_out = Path(metrics_path)
    pred_out.parent.mkdir(parents=True, exist_ok=True)
    metrics_out.parent.mkdir(parents=True, exist_ok=True)

    preds_df.to_parquet(pred_out, index=False)
    metrics_out.write_text(json.dumps(metrics_payload, indent=2), encoding="utf-8")

    if model_path is not None:
        model_out = Path(model_path)
        model_out.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(saved_models, model_out, compress=3)

    print(
        f"\n[DS-07 Summary | X_full seed={primary_seed}] "
        f"val_f1_rmsle={val_f1_rmsle:.4f} | val_f2_rmsle={val_f2_rmsle:.4f} | "
        f"val_mean_rmsle={val_mean_rmsle:.4f} | test_rmsle={test_rmsle:.4f} | "
        f"test_mae={test_mae:.2f} | fit={primary_fit_seconds:.2f}s"
    )
    print(
        f"[DS-07 Ablation 3-Seed {ablation_seeds}] "
        f"X_base Val={base_mean:.4f} ± {base_std:.4f} | "
        f"X_full Val={full_mean:.4f} ± {full_std:.4f} | "
        f"delta(base-full)={base_mean - full_mean:+.6f} | "
        f"total_18_runs={ablation_total_fit_seconds:.2f}s"
    )
    print(
        "| Model | Val Mean RMSLE | Local Test RMSLE | Local Test MAE |\n"
        "|---|---|---|---|\n"
        f"| LightGBM (`X_base`, 28 cols) | {base_summary['val_mean_rmsle']['mean']:.4f} ± {base_summary['val_mean_rmsle']['std']:.4f} | "
        f"{base_summary['test_rmsle']['mean']:.4f} ± {base_summary['test_rmsle']['std']:.4f} | "
        f"{base_summary['test_mae']['mean']:.2f} ± {base_summary['test_mae']['std']:.2f} |\n"
        f"| LightGBM (`X_full`, 30 cols) | {full_summary['val_mean_rmsle']['mean']:.4f} ± {full_summary['val_mean_rmsle']['std']:.4f} | "
        f"{full_summary['test_rmsle']['mean']:.4f} ± {full_summary['test_rmsle']['std']:.4f} | "
        f"{full_summary['test_mae']['mean']:.2f} ± {full_summary['test_mae']['std']:.2f} |"
    )
    print(f"Saved predictions: {pred_out} ({len(preds_df):,} rows)")
    print(f"Saved metrics:     {metrics_out}")
    if model_path is not None:
        print(f"Saved models:      {model_path}")

    return preds_df, metrics_payload


# --- ML v4.1 (T020 / T024 / T029): Mốc 1 (`m1_protocol`), Mốc 2 (`m2_feature_v2`) & Mốc 3 (`m3_tuned`) ---
_LGBM_RESERVED_KEYS: frozenset[str] = frozenset(
    {"n_estimators", "random_state", "n_jobs", "verbosity"}
)
_UnsupCache = dict[
    tuple[Any, ...],
    tuple[np.ndarray, np.ndarray],
]


def _default_lgbm_fit_params() -> dict[str, Any]:
    """Return clean default LightGBM hyperparameters without reserved tree/seed keys."""
    return {k: v for k, v in LGBM_PARAMS.items() if k not in _LGBM_RESERVED_KEYS}


def _get_unsupervised_arrays(
    df: pd.DataFrame,
    cfg: dict[str, Any],
    shared_base: pd.DataFrame,
    *,
    fit_end_date: pd.Timestamp,
    score_end_date: pd.Timestamp | None,
    feature_version: str,
    n_estimators_if: int,
    n_init_km: int,
    contamination_if: float | None = None,
    max_samples_if: int | float | str = 256,
    unsup_cache: _UnsupCache | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute or reuse bit-identical (ml_cluster_id, anomaly_cnt_28d) arrays for one cutoff."""
    contam_eff = (
        float(cfg["unsupervised"]["isolation_forest"]["contamination"])
        if contamination_if is None
        else float(contamination_if)
    )
    cache_key = (
        pd.Timestamp(fit_end_date),
        pd.Timestamp(score_end_date) if score_end_date is not None else None,
        str(feature_version),
        round(contam_eff, 8),
        max_samples_if,
        int(n_estimators_if),
        int(n_init_km),
    )
    if unsup_cache is not None and cache_key in unsup_cache:
        return unsup_cache[cache_key]

    full_df = build_full_features(
        df=df,
        fit_end_date=fit_end_date,
        config=cfg,
        feature_version=feature_version,
        contamination=contamination_if,
        base_df=shared_base,
        score_end_date=score_end_date,
        n_estimators_if=n_estimators_if,
        max_samples_if=max_samples_if,
        n_init_km=n_init_km,
    )
    ml_cluster_arr = full_df["ml_cluster_id"].to_numpy(dtype=np.int64, copy=True)
    anom_arr = full_df["anomaly_cnt_28d"].to_numpy(dtype=np.float64, copy=True)
    assert len(ml_cluster_arr) == len(shared_base) and len(anom_arr) == len(shared_base), (
        "Unsupervised array length mismatch against shared_base!"
    )
    pair = (ml_cluster_arr, anom_arr)
    if unsup_cache is not None:
        unsup_cache[cache_key] = pair
    return pair


def _slice_with_optional_unsupervised(
    shared_base: pd.DataFrame,
    mask: np.ndarray | pd.Series,
    unsup_arrays: tuple[np.ndarray, np.ndarray] | None,
) -> pd.DataFrame:
    """Slice shared_base by boolean mask and attach unsupervised columns when provided."""
    mask_arr = np.asarray(mask, dtype=bool)
    sliced = shared_base.loc[mask_arr].copy()
    if unsup_arrays is not None:
        ml_cluster_arr, anom_arr = unsup_arrays
        sliced["ml_cluster_id"] = ml_cluster_arr[mask_arr]
        sliced["anomaly_cnt_28d"] = anom_arr[mask_arr]
    return sliced


def _select_m2_winner(
    unweighted_results: Mapping[str, dict[str, Any]],
    weighted_results: Sequence[dict[str, Any]],
    min_delta: float = 0.0005,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Select official Mốc 2 winner strictly by CV5 Mean RMSLE (never using local_test).

    Rules (SS-TSF-2026-V4.1):
      1. Unweighted winner (`w=1.0`): lowest `cv_mean_rmsle` (Occam's Razor: X_base_v2 wins ties).
      2. Best weighted candidate (`use_time_decay=True`): lowest `cv_mean_rmsle`
         (tie-break: X_base_v2 over X_full_v2, then larger `early_weight` closer to 1.0).
      3. Keep `sample_weight` ONLY if `(unweighted_best - weighted_best) >= min_delta`.
    """
    if not unweighted_results:
        raise ValueError("unweighted_results must not be empty")
    if isinstance(min_delta, bool) or not np.isfinite(min_delta) or float(min_delta) < 0.0:
        raise ValueError(f"min_delta must be finite and >= 0, got {min_delta!r}")

    def _unweighted_rank(res: dict[str, Any]) -> tuple[float, int]:
        is_full = 0 if res["feature_set_name"] == "X_base_v2" else 1
        return (float(res["cv_mean_rmsle"]), is_full)

    unweighted_best = min(unweighted_results.values(), key=_unweighted_rank)
    unweighted_best_key = f"{unweighted_best['feature_set_name']}|w=1.0"

    if not weighted_results:
        summary = {
            "decision": "not_tested",
            "decision_reason": "No early_weight candidates provided; kept unweighted Feature v2.",
            "min_delta_threshold": float(min_delta),
            "unweighted_best_key": unweighted_best_key,
            "unweighted_best_cv_rmsle": float(unweighted_best["cv_mean_rmsle"]),
            "weighted_best_key": None,
            "weighted_best_cv_rmsle": None,
            "delta_cv_mean_rmsle": 0.0,
        }
        return unweighted_best, summary

    def _weighted_rank(res: dict[str, Any]) -> tuple[float, int, float]:
        is_full = 0 if res["feature_set_name"] == "X_base_v2" else 1
        return (float(res["cv_mean_rmsle"]), is_full, -float(res["early_weight"]))

    weighted_best = min(weighted_results, key=_weighted_rank)
    weighted_best_key = (
        f"{weighted_best['feature_set_name']}|w={float(weighted_best['early_weight']):g}"
    )
    delta_cv = round(
        float(unweighted_best["cv_mean_rmsle"]) - float(weighted_best["cv_mean_rmsle"]),
        6,
    )
    if delta_cv >= float(min_delta):
        winner = weighted_best
        decision = "kept"
        reason = (
            f"{weighted_best_key} reduced CV5 Mean RMSLE by {delta_cv:.6f} "
            f"(>= min_delta {float(min_delta):.4f}) vs {unweighted_best_key}."
        )
    else:
        winner = unweighted_best
        decision = "rejected"
        reason = (
            f"Best weighted candidate {weighted_best_key} changed CV5 Mean RMSLE by "
            f"{delta_cv:+.6f} (< min_delta {float(min_delta):.4f}) vs {unweighted_best_key}; "
            f"keeping unweighted Feature v2 by Occam's Razor."
        )

    summary = {
        "decision": decision,
        "decision_reason": reason,
        "min_delta_threshold": float(min_delta),
        "unweighted_best_key": unweighted_best_key,
        "unweighted_best_cv_rmsle": float(unweighted_best["cv_mean_rmsle"]),
        "weighted_best_key": weighted_best_key,
        "weighted_best_cv_rmsle": float(weighted_best["cv_mean_rmsle"]),
        "delta_cv_mean_rmsle": delta_cv,
    }
    return winner, summary


def _run_v41_local_test_refit(
    df: pd.DataFrame,
    cfg: dict[str, Any],
    shared_base: pd.DataFrame,
    is_missing_arr: np.ndarray,
    best_iters_by_fold: Mapping[str, int],
    *,
    feature_version: str,
    variant_key: str,
    fit_params: dict[str, Any],
    seed: int,
    filter_pre_opening: bool = False,
    use_time_decay: bool = False,
    early_weight: float = 0.4,
    milestone_label: str = "m1_protocol",
    refit_folds: Sequence[str] | None = None,
    n_estimators_if: int | None = None,
    n_init_km: int | None = None,
    contamination_if: float | None = None,
    max_samples_if: int | float | str = 256,
    unsup_cache: _UnsupCache | None = None,
    collect_artifact: bool = False,
    isolation_forest_meta: dict[str, Any] | None = None,
) -> tuple[dict[str, Any], pd.DataFrame | None, dict[str, Any] | None]:
    """Run final 100% Train Refit (`<= local_test.train_end`) and score `local_test` once."""
    from src.models.tuning_utils import compute_local_test_refit_trees

    cv_cfg = cfg["v41"]["cv"]
    lt_split = get_local_test_split(cfg)
    horizon = int(cv_cfg["horizon_days"])
    expected_eval_rows = horizon * 54 * 33
    eff_refit_folds = (
        tuple(str(f) for f in cv_cfg["refit_local_test_folds"])
        if refit_folds is None
        else tuple(str(f) for f in refit_folds)
    )
    unsup_v41 = cfg["v41"]["unsupervised_v41"]
    eff_n_est_if = (
        int(unsup_v41["isolation_forest"]["n_estimators"])
        if n_estimators_if is None
        else int(n_estimators_if)
    )
    eff_n_init_km = (
        int(unsup_v41["kmeans"]["n_init"]) if n_init_km is None else int(n_init_km)
    )

    if variant_key == "x_base":
        feat_cols = get_base_columns(feature_version)
        cat_cols = BASE_CATEGORICAL_FEATURES
        variant_label = "X_base_v2" if feature_version == "v2" else "X_base"
    else:
        feat_cols = get_full_columns(feature_version)
        cat_cols = FULL_CATEGORICAL_FEATURES
        variant_label = "X_full_v2" if feature_version == "v2" else "X_full"

    lt_refit_trees = compute_local_test_refit_trees(
        best_iters_by_fold, refit_folds=eff_refit_folds
    )
    lt_train_end = pd.Timestamp(lt_split["train_end"])
    lt_start = pd.Timestamp(lt_split["test_start"])
    lt_end = pd.Timestamp(lt_split["test_end"])
    dates_arr = pd.to_datetime(shared_base["date"]).dt.normalize()
    effective_weight = float(early_weight) if use_time_decay else 1.0
    weight_tag = f"w={effective_weight:g}"

    lt_unsup: tuple[np.ndarray, np.ndarray] | None = None
    if variant_key == "x_full":
        lt_unsup = _get_unsupervised_arrays(
            df=df,
            cfg=cfg,
            shared_base=shared_base,
            fit_end_date=lt_train_end,
            score_end_date=None,
            feature_version=feature_version,
            n_estimators_if=eff_n_est_if,
            n_init_km=eff_n_init_km,
            contamination_if=contamination_if,
            max_samples_if=max_samples_if,
            unsup_cache=unsup_cache,
        )

    lt_tr_mask = (dates_arr <= lt_train_end) & (~is_missing_arr)
    lt_ev_mask = (dates_arr >= lt_start) & (dates_arr <= lt_end)
    lt_tr_df = _slice_with_optional_unsupervised(shared_base, lt_tr_mask, lt_unsup)
    lt_ev_df = _slice_with_optional_unsupervised(shared_base, lt_ev_mask, lt_unsup)
    assert len(lt_ev_df) == expected_eval_rows, (
        f"Expected {expected_eval_rows} local_test rows, got {len(lt_ev_df)}"
    )
    assert int(lt_ev_df[feat_cols].isna().sum().sum()) == 0, (
        f"NaN values detected in local_test features ({variant_label})!"
    )

    sw_lt: np.ndarray | None = None
    if filter_pre_opening or use_time_decay:
        keep_lt, w_lt = build_train_filter_and_weights(
            lt_tr_df,
            filter_pre_opening=filter_pre_opening,
            use_time_decay=use_time_decay,
            early_weight=early_weight,
        )
        lt_tr_df = lt_tr_df.loc[keep_lt]
        sw_lt = w_lt[keep_lt.to_numpy(dtype=bool)] if use_time_decay else None
        if filter_pre_opening:
            assert lt_tr_df["store_nbr"].nunique() == 54, (
                "Pre-opening filter dropped a store in local_test train!"
            )

    x_lt_tr, (x_lt_ev,), categories_map = _encode_categoricals(
        lt_tr_df[feat_cols], (lt_ev_df[feat_cols],), cat_cols=cat_cols
    )
    y_lt_tr_log = np.log1p(np.clip(lt_tr_df["sales"].to_numpy(dtype=np.float64), 0.0, None))
    y_lt_true = np.clip(lt_ev_df["sales"].to_numpy(dtype=np.float64), 0.0, None)
    n_lt_train_rows = int(len(lt_tr_df))

    t_lt0 = time.perf_counter()
    lt_model = lgb.LGBMRegressor(
        **fit_params,
        n_estimators=int(lt_refit_trees),
        random_state=int(seed),
        n_jobs=-1,
        verbosity=-1,
    )
    if sw_lt is not None:
        lt_model.fit(x_lt_tr, y_lt_tr_log, sample_weight=sw_lt)
    else:
        lt_model.fit(x_lt_tr, y_lt_tr_log)
    z_lt = np.asarray(lt_model.predict(x_lt_ev), dtype=np.float64)
    lt_sec = float(time.perf_counter() - t_lt0)

    y_lt_pred = np.clip(np.expm1(z_lt), 0.0, None)
    assert np.all(np.isfinite(y_lt_pred)) and bool((y_lt_pred >= 0.0).all())
    lt_rmsle = rmsle(y_lt_true, y_lt_pred)
    lt_mae = mae(y_lt_true, y_lt_pred)

    pred_df: pd.DataFrame | None = None
    saved_model: dict[str, Any] | None = None
    if collect_artifact:
        pred_df = pd.DataFrame(
            {
                "split_name": "local_test",
                "date": pd.to_datetime(lt_ev_df["date"]).astype("datetime64[ns]"),
                "store_nbr": lt_ev_df["store_nbr"].astype(np.int64),
                "family": lt_ev_df["family"].astype(str),
                "y_true": y_lt_true,
                "y_pred": y_lt_pred,
            }
        )
        saved_model = {
            "model": lt_model,
            "feature_columns": list(feat_cols),
            "categorical_features": list(cat_cols),
            "categories_map": categories_map,
            "best_iteration": int(lt_refit_trees),
            "refit_n_estimators": int(lt_refit_trees),
            "train_start": str(lt_split["train_start"]),
            "train_end": str(lt_split["train_end"]),
            "seed": int(seed),
            "variant": variant_label,
            "selected_feature_set": variant_label,
            "feature_version": feature_version,
            "milestone": milestone_label,
            "filter_pre_opening": bool(filter_pre_opening),
            "use_time_decay": bool(use_time_decay),
            "isolation_forest_params": (
                dict(isolation_forest_meta)
                if (variant_key == "x_full" and isolation_forest_meta is not None)
                else None
            ),
        }
    else:
        del lt_model

    del lt_tr_df, lt_ev_df, x_lt_tr, x_lt_ev
    gc.collect()

    print(
        f"  [{milestone_label} | {variant_label} | seed={seed} | {weight_tag} | local_test] "
        f"RMSLE={lt_rmsle:.4f} | MAE={lt_mae:.2f} | "
        f"refit_trees={lt_refit_trees} (from {list(eff_refit_folds)}) | fit={lt_sec:.1f}s",
        flush=True,
    )
    lt_metrics = {
        "refit_n_estimators": int(lt_refit_trees),
        "refit_local_test_folds": list(eff_refit_folds),
        "local_test_rmsle": round(lt_rmsle, 6),
        "local_test_mae": round(lt_mae, 4),
        "local_test_fit_seconds": round(lt_sec, 2),
        "local_test_train_rows": n_lt_train_rows,
    }
    return lt_metrics, pred_df, saved_model


def _refit_single_cv_fold_for_artifact(
    df: pd.DataFrame,
    cfg: dict[str, Any],
    shared_base: pd.DataFrame,
    is_missing_arr: np.ndarray,
    fold: Mapping[str, Any],
    n_estimators: int,
    *,
    feature_version: str,
    variant_key: str,
    fit_params: dict[str, Any],
    seed: int,
    filter_pre_opening: bool,
    use_time_decay: bool,
    early_weight: float,
    milestone_label: str,
    n_estimators_if: int,
    n_init_km: int,
    contamination_if: float | None,
    max_samples_if: int | float | str,
    unsup_cache: _UnsupCache | None,
    isolation_forest_meta: dict[str, Any] | None,
) -> tuple[pd.DataFrame, dict[str, Any], float, float, float]:
    """Refit one CV fold (`<= inner_val_end`) to materialize its prediction & model artifacts."""
    cv_cfg = cfg["v41"]["cv"]
    expected_eval_rows = int(cv_cfg["horizon_days"]) * 54 * 33
    fname = str(fold["fold_name"])
    ive = pd.Timestamp(fold["inner_val_end"])
    ovs = pd.Timestamp(fold["outer_val_start"])
    ove = pd.Timestamp(fold["outer_val_end"])

    if variant_key == "x_base":
        feat_cols = get_base_columns(feature_version)
        cat_cols = BASE_CATEGORICAL_FEATURES
        variant_label = "X_base_v2" if feature_version == "v2" else "X_base"
    else:
        feat_cols = get_full_columns(feature_version)
        cat_cols = FULL_CATEGORICAL_FEATURES
        variant_label = "X_full_v2" if feature_version == "v2" else "X_full"

    rf_unsup: tuple[np.ndarray, np.ndarray] | None = None
    if variant_key == "x_full":
        rf_unsup = _get_unsupervised_arrays(
            df=df,
            cfg=cfg,
            shared_base=shared_base,
            fit_end_date=ive,
            score_end_date=None,
            feature_version=feature_version,
            n_estimators_if=n_estimators_if,
            n_init_km=n_init_km,
            contamination_if=contamination_if,
            max_samples_if=max_samples_if,
            unsup_cache=unsup_cache,
        )

    dates_arr = pd.to_datetime(shared_base["date"]).dt.normalize()
    tr_mask = (dates_arr <= ive) & (~is_missing_arr)
    ov_mask = (dates_arr >= ovs) & (dates_arr <= ove)
    tr_df = _slice_with_optional_unsupervised(shared_base, tr_mask, rf_unsup)
    ov_df = _slice_with_optional_unsupervised(shared_base, ov_mask, rf_unsup)
    assert len(ov_df) == expected_eval_rows, (
        f"Expected {expected_eval_rows} outer_val rows in '{fname}', got {len(ov_df)}"
    )
    assert int(ov_df[feat_cols].isna().sum().sum()) == 0, (
        f"NaN values detected in outer_val features for '{fname}' ({variant_label})!"
    )

    sw_tr: np.ndarray | None = None
    if filter_pre_opening or use_time_decay:
        keep_tr, w_tr = build_train_filter_and_weights(
            tr_df,
            filter_pre_opening=filter_pre_opening,
            use_time_decay=use_time_decay,
            early_weight=early_weight,
        )
        tr_df = tr_df.loc[keep_tr]
        sw_tr = w_tr[keep_tr.to_numpy(dtype=bool)] if use_time_decay else None
        if filter_pre_opening:
            assert tr_df["store_nbr"].nunique() == 54

    x_tr, (x_ov,), categories_map = _encode_categoricals(
        tr_df[feat_cols], (ov_df[feat_cols],), cat_cols=cat_cols
    )
    y_tr_log = np.log1p(np.clip(tr_df["sales"].to_numpy(dtype=np.float64), 0.0, None))
    y_ov_true = np.clip(ov_df["sales"].to_numpy(dtype=np.float64), 0.0, None)

    t0 = time.perf_counter()
    rf_model = lgb.LGBMRegressor(
        **fit_params,
        n_estimators=int(n_estimators),
        random_state=int(seed),
        n_jobs=-1,
        verbosity=-1,
    )
    if sw_tr is not None:
        rf_model.fit(x_tr, y_tr_log, sample_weight=sw_tr)
    else:
        rf_model.fit(x_tr, y_tr_log)
    z_ov = np.asarray(rf_model.predict(x_ov), dtype=np.float64)
    fit_sec = float(time.perf_counter() - t0)

    y_ov_pred = np.clip(np.expm1(z_ov), 0.0, None)
    assert np.all(np.isfinite(y_ov_pred)) and bool((y_ov_pred >= 0.0).all())
    fold_rmsle = rmsle(y_ov_true, y_ov_pred)
    fold_mae = mae(y_ov_true, y_ov_pred)

    pred_df = pd.DataFrame(
        {
            "split_name": fname,
            "date": pd.to_datetime(ov_df["date"]).astype("datetime64[ns]"),
            "store_nbr": ov_df["store_nbr"].astype(np.int64),
            "family": ov_df["family"].astype(str),
            "y_true": y_ov_true,
            "y_pred": y_ov_pred,
        }
    )
    saved_model = {
        "model": rf_model,
        "feature_columns": list(feat_cols),
        "categorical_features": list(cat_cols),
        "categories_map": categories_map,
        "best_iteration": int(n_estimators),
        "refit_n_estimators": int(n_estimators),
        "train_start": str(fold["train_start"]),
        "train_end": str(fold["inner_val_end"]),
        "seed": int(seed),
        "variant": variant_label,
        "selected_feature_set": variant_label,
        "feature_version": feature_version,
        "milestone": milestone_label,
        "filter_pre_opening": bool(filter_pre_opening),
        "use_time_decay": bool(use_time_decay),
        "isolation_forest_params": (
            dict(isolation_forest_meta)
            if (variant_key == "x_full" and isolation_forest_meta is not None)
            else None
        ),
    }
    del tr_df, ov_df, x_tr, x_ov
    gc.collect()
    return pred_df, saved_model, fold_rmsle, fold_mae, fit_sec


def _run_v41_fixed_params_variant(
    df: pd.DataFrame,
    cfg: dict[str, Any],
    shared_base: pd.DataFrame,
    is_missing_arr: np.ndarray,
    *,
    feature_version: str,
    variant_key: str,
    fit_params: dict[str, Any],
    seed: int,
    filter_pre_opening: bool = False,
    use_time_decay: bool = False,
    early_weight: float = 0.4,
    milestone_label: str = "m1_protocol",
    unsup_cache: _UnsupCache | None = None,
    contamination_if: float | None = None,
    max_samples_if: int | float | str = 256,
    n_estimators_if_override: int | None = None,
    eval_local_test: bool = True,
    collect_split_artifacts: bool = False,
    folds_override: Sequence[dict[str, Any]] | None = None,
    refit_folds_override: Sequence[str] | None = None,
    init_trees_override: int | None = None,
    max_trees_cap_override: int | None = None,
    early_stop_override: int | None = None,
    isolation_forest_meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Run 5-fold v4.1 protocol (ES on inner_val 32d + exact per-fold Refit + optional local_test Refit)."""
    from src.models.tuning_utils import (
        compute_local_test_refit_trees,
        fit_lgbm_no_truncation,
        is_zero_truncation_verified,
    )

    if variant_key not in ("x_base", "x_full"):
        raise ValueError(f"Unsupported variant_key={variant_key!r}")

    cv_cfg = cfg["v41"]["cv"]
    cv_folds = get_cv_folds_v41(cfg) if folds_override is None else list(folds_override)
    horizon = int(cv_cfg["horizon_days"])
    init_trees = int(cv_cfg["init_trees"]) if init_trees_override is None else int(init_trees_override)
    max_trees_cap = (
        int(cv_cfg["max_trees_cap"]) if max_trees_cap_override is None else int(max_trees_cap_override)
    )
    early_stop = (
        int(cv_cfg["early_stopping_rounds"]) if early_stop_override is None else int(early_stop_override)
    )
    refit_folds = (
        tuple(str(f) for f in cv_cfg["refit_local_test_folds"])
        if refit_folds_override is None
        else tuple(str(f) for f in refit_folds_override)
    )

    unsup_v41 = cfg["v41"]["unsupervised_v41"]
    n_estimators_if = (
        int(unsup_v41["isolation_forest"]["n_estimators"])
        if n_estimators_if_override is None
        else int(n_estimators_if_override)
    )
    n_init_km = int(unsup_v41["kmeans"]["n_init"])

    if variant_key == "x_base":
        feat_cols = get_base_columns(feature_version)
        cat_cols = BASE_CATEGORICAL_FEATURES
        variant_label = "X_base_v2" if feature_version == "v2" else "X_base"
    else:
        feat_cols = get_full_columns(feature_version)
        cat_cols = FULL_CATEGORICAL_FEATURES
        variant_label = "X_full_v2" if feature_version == "v2" else "X_full"

    assert FORBIDDEN_FEATURES.isdisjoint(feat_cols), (
        f"Forbidden column detected in {variant_label}: {FORBIDDEN_FEATURES & set(feat_cols)}"
    )
    assert "promo_lead_1" not in feat_cols, "promo_lead_1 is strictly prohibited!"

    dates_arr = pd.to_datetime(shared_base["date"]).dt.normalize()
    expected_eval_rows = horizon * 54 * 33
    effective_weight = float(early_weight) if use_time_decay else 1.0
    weight_tag = f"w={effective_weight:g}"

    best_iters_by_fold: dict[str, int] = {}
    zero_trunc_by_fold: dict[str, bool] = {}
    per_fold_metrics: dict[str, dict[str, Any]] = {}
    cv_rmsles: list[float] = []
    cv_maes: list[float] = []
    es_fit_sec_total = 0.0
    refit_fit_sec_total = 0.0
    split_predictions: dict[str, pd.DataFrame] = {}
    split_models: dict[str, dict[str, Any]] = {}

    for fold in cv_folds:
        fname = fold["fold_name"]
        ite = pd.Timestamp(fold["inner_train_end"])
        ivs = pd.Timestamp(fold["inner_val_start"])
        ive = pd.Timestamp(fold["inner_val_end"])
        ovs = pd.Timestamp(fold["outer_val_start"])
        ove = pd.Timestamp(fold["outer_val_end"])

        # Phase 1: Fit ES model strictly on inner_train -> inner_val (32d).
        # Unsupervised features (K-Means / IF) fit strictly on date <= inner_train_end.
        es_unsup: tuple[np.ndarray, np.ndarray] | None = None
        if variant_key == "x_full":
            es_unsup = _get_unsupervised_arrays(
                df=df,
                cfg=cfg,
                shared_base=shared_base,
                fit_end_date=ite,
                score_end_date=ive,
                feature_version=feature_version,
                n_estimators_if=n_estimators_if,
                n_init_km=n_init_km,
                contamination_if=contamination_if,
                max_samples_if=max_samples_if,
                unsup_cache=unsup_cache,
            )

        itr_mask = (dates_arr <= ite) & (~is_missing_arr)
        iva_mask = (dates_arr >= ivs) & (dates_arr <= ive) & (~is_missing_arr)
        itr_df = _slice_with_optional_unsupervised(shared_base, itr_mask, es_unsup)
        iva_df = _slice_with_optional_unsupervised(shared_base, iva_mask, es_unsup)

        sw_itr: np.ndarray | None = None
        if filter_pre_opening or use_time_decay:
            keep_itr, w_itr = build_train_filter_and_weights(
                itr_df,
                filter_pre_opening=filter_pre_opening,
                use_time_decay=use_time_decay,
                early_weight=early_weight,
            )
            itr_df = itr_df.loc[keep_itr]
            sw_itr = w_itr[keep_itr.to_numpy(dtype=bool)] if use_time_decay else None
            if filter_pre_opening:
                assert itr_df["store_nbr"].nunique() == 54, (
                    f"Pre-opening filter dropped a store in '{fname}' inner_train!"
                )

        x_itr, (x_iva,), _ = _encode_categoricals(
            itr_df[feat_cols], (iva_df[feat_cols],), cat_cols=cat_cols
        )
        y_itr_log = np.log1p(np.clip(itr_df["sales"].to_numpy(dtype=np.float64), 0.0, None))
        y_iva_log = np.log1p(np.clip(iva_df["sales"].to_numpy(dtype=np.float64), 0.0, None))
        n_itr_rows = int(len(itr_df))

        t_es0 = time.perf_counter()
        es_model, best_iter = fit_lgbm_no_truncation(
            params=fit_params,
            X_inner_tr=x_itr,
            y_inner_tr_log=y_itr_log,
            X_inner_va=x_iva,
            y_inner_va_log=y_iva_log,
            sample_weight_tr=sw_itr,
            init_trees=init_trees,
            max_trees_cap=max_trees_cap,
            early_stop=early_stop,
            random_state=seed,
        )
        es_sec = float(time.perf_counter() - t_es0)
        es_fit_sec_total += es_sec
        zero_trunc_ok = is_zero_truncation_verified(es_model, best_iter, early_stop=early_stop)
        tree_budget = int(es_model.n_estimators)

        best_iters_by_fold[fname] = int(best_iter)
        zero_trunc_by_fold[fname] = bool(zero_trunc_ok)
        del es_model, itr_df, iva_df, x_itr, x_iva
        gc.collect()

        # Phase 2: Refit 100% Train (<= inner_val_end) with THIS fold's own best_iter -> score outer_val.
        rf_unsup: tuple[np.ndarray, np.ndarray] | None = None
        if variant_key == "x_full":
            rf_unsup = _get_unsupervised_arrays(
                df=df,
                cfg=cfg,
                shared_base=shared_base,
                fit_end_date=ive,
                score_end_date=None,
                feature_version=feature_version,
                n_estimators_if=n_estimators_if,
                n_init_km=n_init_km,
                contamination_if=contamination_if,
                max_samples_if=max_samples_if,
                unsup_cache=unsup_cache,
            )

        tr_mask = (dates_arr <= ive) & (~is_missing_arr)
        ov_mask = (dates_arr >= ovs) & (dates_arr <= ove)
        tr_df = _slice_with_optional_unsupervised(shared_base, tr_mask, rf_unsup)
        ov_df = _slice_with_optional_unsupervised(shared_base, ov_mask, rf_unsup)
        assert len(ov_df) == expected_eval_rows, (
            f"Expected {expected_eval_rows} outer_val rows in '{fname}', got {len(ov_df)}"
        )
        assert int(ov_df[feat_cols].isna().sum().sum()) == 0, (
            f"NaN values detected in outer_val features for '{fname}' ({variant_label})!"
        )

        sw_tr: np.ndarray | None = None
        if filter_pre_opening or use_time_decay:
            keep_tr, w_tr = build_train_filter_and_weights(
                tr_df,
                filter_pre_opening=filter_pre_opening,
                use_time_decay=use_time_decay,
                early_weight=early_weight,
            )
            tr_df = tr_df.loc[keep_tr]
            sw_tr = w_tr[keep_tr.to_numpy(dtype=bool)] if use_time_decay else None
            if filter_pre_opening:
                assert tr_df["store_nbr"].nunique() == 54, (
                    f"Pre-opening filter dropped a store in '{fname}' refit_train!"
                )

        x_tr, (x_ov,), rf_categories_map = _encode_categoricals(
            tr_df[feat_cols], (ov_df[feat_cols],), cat_cols=cat_cols
        )
        y_tr_log = np.log1p(np.clip(tr_df["sales"].to_numpy(dtype=np.float64), 0.0, None))
        y_ov_true = np.clip(ov_df["sales"].to_numpy(dtype=np.float64), 0.0, None)
        n_rf_rows = int(len(tr_df))
        n_ov_rows = int(len(ov_df))

        t_rf0 = time.perf_counter()
        rf_model = lgb.LGBMRegressor(
            **fit_params,
            n_estimators=int(best_iter),
            random_state=int(seed),
            n_jobs=-1,
            verbosity=-1,
        )
        if sw_tr is not None:
            rf_model.fit(x_tr, y_tr_log, sample_weight=sw_tr)
        else:
            rf_model.fit(x_tr, y_tr_log)
        z_ov = np.asarray(rf_model.predict(x_ov), dtype=np.float64)
        rf_sec = float(time.perf_counter() - t_rf0)
        refit_fit_sec_total += rf_sec

        y_ov_pred = np.clip(np.expm1(z_ov), 0.0, None)
        assert np.all(np.isfinite(y_ov_pred)) and bool((y_ov_pred >= 0.0).all())
        fold_rmsle = rmsle(y_ov_true, y_ov_pred)
        fold_mae = mae(y_ov_true, y_ov_pred)

        if collect_split_artifacts and fname in ("fold_1", "fold_2"):
            split_predictions[fname] = pd.DataFrame(
                {
                    "split_name": fname,
                    "date": pd.to_datetime(ov_df["date"]).astype("datetime64[ns]"),
                    "store_nbr": ov_df["store_nbr"].astype(np.int64),
                    "family": ov_df["family"].astype(str),
                    "y_true": y_ov_true,
                    "y_pred": y_ov_pred,
                }
            )
            split_models[fname] = {
                "model": rf_model,
                "feature_columns": list(feat_cols),
                "categorical_features": list(cat_cols),
                "categories_map": rf_categories_map,
                "best_iteration": int(best_iter),
                "refit_n_estimators": int(best_iter),
                "train_start": str(fold["train_start"]),
                "train_end": str(fold["inner_val_end"]),
                "seed": int(seed),
                "variant": variant_label,
                "selected_feature_set": variant_label,
                "feature_version": feature_version,
                "milestone": milestone_label,
                "filter_pre_opening": bool(filter_pre_opening),
                "use_time_decay": bool(use_time_decay),
                "isolation_forest_params": (
                    dict(isolation_forest_meta)
                    if (variant_key == "x_full" and isolation_forest_meta is not None)
                    else None
                ),
            }
        else:
            del rf_model

        del tr_df, ov_df, x_tr, x_ov
        gc.collect()

        cv_rmsles.append(fold_rmsle)
        cv_maes.append(fold_mae)
        per_fold_metrics[fname] = {
            "rmsle": round(fold_rmsle, 6),
            "mae": round(fold_mae, 4),
            "best_iteration": int(best_iter),
            "tree_budget": tree_budget,
            "zero_truncation_verified": bool(zero_trunc_ok),
            "es_fit_seconds": round(es_sec, 2),
            "refit_fit_seconds": round(rf_sec, 2),
            "n_inner_train_rows": n_itr_rows,
            "n_refit_train_rows": n_rf_rows,
            "n_outer_val_rows": n_ov_rows,
        }
        print(
            f"  [{milestone_label} | {variant_label} | seed={seed} | {weight_tag} | {fname}] "
            f"RMSLE={fold_rmsle:.4f} | MAE={fold_mae:.2f} | "
            f"best_iter={best_iter}/{tree_budget} (zero_trunc={zero_trunc_ok}) | "
            f"es={es_sec:.1f}s | refit={rf_sec:.1f}s",
            flush=True,
        )

    cv_mean_rmsle, cv_std_rmsle = _mean_std(cv_rmsles)
    cv_mean_mae, cv_std_mae = _mean_std(cv_maes)
    val_2fold_mean_rmsle: float | None = None
    if "fold_1" in per_fold_metrics and "fold_2" in per_fold_metrics:
        val_2fold_mean_rmsle = (
            float(per_fold_metrics["fold_1"]["rmsle"]) + float(per_fold_metrics["fold_2"]["rmsle"])
        ) / 2.0
    all_zero_trunc = bool(all(zero_trunc_by_fold.values()))

    if eval_local_test:
        lt_metrics, lt_pred_df, lt_saved_model = _run_v41_local_test_refit(
            df=df,
            cfg=cfg,
            shared_base=shared_base,
            is_missing_arr=is_missing_arr,
            best_iters_by_fold=best_iters_by_fold,
            feature_version=feature_version,
            variant_key=variant_key,
            fit_params=fit_params,
            seed=seed,
            filter_pre_opening=filter_pre_opening,
            use_time_decay=use_time_decay,
            early_weight=early_weight,
            milestone_label=milestone_label,
            refit_folds=refit_folds,
            n_estimators_if=n_estimators_if,
            n_init_km=n_init_km,
            contamination_if=contamination_if,
            max_samples_if=max_samples_if,
            unsup_cache=unsup_cache,
            collect_artifact=collect_split_artifacts,
            isolation_forest_meta=isolation_forest_meta,
        )
        refit_fit_sec_total += float(lt_metrics["local_test_fit_seconds"])
        if lt_pred_df is not None:
            split_predictions["local_test"] = lt_pred_df
        if lt_saved_model is not None:
            split_models["local_test"] = lt_saved_model
        lt_refit_trees = int(lt_metrics["refit_n_estimators"])
        lt_rmsle: float | None = float(lt_metrics["local_test_rmsle"])
        lt_mae: float | None = float(lt_metrics["local_test_mae"])
        lt_sec: float | None = float(lt_metrics["local_test_fit_seconds"])
        lt_train_rows: int | None = int(lt_metrics["local_test_train_rows"])
    else:
        lt_refit_trees = compute_local_test_refit_trees(best_iters_by_fold, refit_folds=refit_folds)
        lt_rmsle = None
        lt_mae = None
        lt_sec = None
        lt_train_rows = None

    val_2fold_str = f"{val_2fold_mean_rmsle:.6f}" if val_2fold_mean_rmsle is not None else "n/a"
    lt_str = f"{lt_rmsle:.6f} (MAE={lt_mae:.2f})" if lt_rmsle is not None else "deferred"
    print(
        f"  --> {variant_label} (seed={seed}, {weight_tag}) Summary: "
        f"CV={cv_mean_rmsle:.6f} ± {cv_std_rmsle:.6f} | "
        f"Val(f1,f2)={val_2fold_str} | Test={lt_str} | "
        f"zero_trunc={all_zero_trunc}",
        flush=True,
    )

    result: dict[str, Any] = {
        "feature_set_name": variant_label,
        "feature_version": feature_version,
        "n_features": len(feat_cols),
        "filter_pre_opening": bool(filter_pre_opening),
        "use_time_decay": bool(use_time_decay),
        "early_weight": effective_weight,
        "best_iterations_per_fold": best_iters_by_fold,
        "refit_n_estimators": int(lt_refit_trees),
        "refit_local_test_folds": list(refit_folds),
        "cv_mean_rmsle": round(cv_mean_rmsle, 6),
        "cv_std_rmsle": round(cv_std_rmsle, 6),
        "cv_mean_mae": round(cv_mean_mae, 4),
        "cv_std_mae": round(cv_std_mae, 4),
        "val_2fold_mean_rmsle": round(val_2fold_mean_rmsle, 6) if val_2fold_mean_rmsle is not None else None,
        "local_test_rmsle": lt_rmsle,
        "local_test_mae": lt_mae,
        "local_test_fit_seconds": lt_sec,
        "local_test_train_rows": lt_train_rows,
        "zero_truncation_verified": all_zero_trunc,
        "zero_truncation_per_fold": zero_trunc_by_fold,
        "per_fold_metrics": per_fold_metrics,
        "es_fit_seconds_total": round(es_fit_sec_total, 2),
        "refit_fit_seconds_total": round(refit_fit_sec_total, 2),
    }
    if collect_split_artifacts:
        result["_split_predictions"] = split_predictions
        result["_split_models"] = split_models
    return result


def run_lgbm_m1_protocol(
    config_path: str | Path = DEFAULT_CONFIG_PATH,
    dataset_path: str | Path = DEFAULT_DATASET_PATH,
    output_path: str | Path = DEFAULT_M1_PATH,
    variants: Sequence[str] = ("x_base", "x_full"),
) -> dict[str, Any]:
    """Run T020 Mốc 1 (`m1_protocol`, Feature v4) and save TuningStudyArtifact JSON.

    Never overwrites Mốc 0 artifacts in `data/artifacts/{predictions,metrics,models}/`.
    """
    t0 = time.perf_counter()
    cfg = load_config(config_path)
    cv_cfg = cfg["v41"]["cv"]
    seed = int(cfg["v41"]["tuning"]["seed"])
    fit_params = _default_lgbm_fit_params()

    df = pd.read_parquet(dataset_path)
    shared_base = build_base_features(df, cfg, feature_version="v4")
    df_sorted = df.sort_values(["store_nbr", "family", "date"]).reset_index(drop=True)
    assert (df_sorted["store_nbr"].to_numpy() == shared_base["store_nbr"].to_numpy()).all()
    assert (df_sorted["family"].to_numpy() == shared_base["family"].to_numpy()).all()
    assert (
        pd.to_datetime(df_sorted["date"]).to_numpy()
        == pd.to_datetime(shared_base["date"]).to_numpy()
    ).all()
    is_missing_arr = df_sorted["is_missing_day"].fillna(False).to_numpy(dtype=bool)

    variant_list = tuple(dict.fromkeys(variants))
    if not variant_list:
        raise ValueError("variants must contain at least one of 'x_base', 'x_full'")

    print(
        f"T020 LightGBM Mốc 1 (`m1_protocol`) | feature_version=v4 | seed={seed} | "
        f"variants={list(variant_list)} | init_trees={cv_cfg['init_trees']} | "
        f"cap={cv_cfg['max_trees_cap']} | ES={cv_cfg['early_stopping_rounds']} | "
        f"inner_val={cv_cfg['inner_val_days']}d",
        flush=True,
    )

    variant_results: dict[str, dict[str, Any]] = {}
    for v_key in variant_list:
        res = _run_v41_fixed_params_variant(
            df=df,
            cfg=cfg,
            shared_base=shared_base,
            is_missing_arr=is_missing_arr,
            feature_version="v4",
            variant_key=v_key,
            fit_params=fit_params,
            seed=seed,
            filter_pre_opening=False,
            use_time_decay=False,
        )
        variant_results[res["feature_set_name"]] = res

    # Select top-level representative objectively by lowest CV5 Mean RMSLE (Occam's Razor: X_base wins ties).
    if "X_base" in variant_results and "X_full" in variant_results:
        base_r = variant_results["X_base"]
        full_r = variant_results["X_full"]
        winner = full_r if full_r["cv_mean_rmsle"] < base_r["cv_mean_rmsle"] else base_r
    else:
        winner = next(iter(variant_results.values()))

    total_wall = round(time.perf_counter() - t0, 2)
    payload: dict[str, Any] = {
        "model_name": "lightgbm",
        "milestone": "m1_protocol",
        "feature_version": "v4",
        "selected_feature_set": winner["feature_set_name"],
        "seed": seed,
        "best_params": fit_params,
        "best_iterations_per_fold": winner["best_iterations_per_fold"],
        "refit_n_estimators": winner["refit_n_estimators"],
        "refit_local_test_folds": winner["refit_local_test_folds"],
        "cv_mean_rmsle": winner["cv_mean_rmsle"],
        "cv_std_rmsle": winner["cv_std_rmsle"],
        "cv_mean_mae": winner["cv_mean_mae"],
        "val_2fold_mean_rmsle": winner["val_2fold_mean_rmsle"],
        "local_test_rmsle": winner["local_test_rmsle"],
        "local_test_mae": winner["local_test_mae"],
        "param_importances": {},
        "zero_truncation_verified": bool(
            all(r["zero_truncation_verified"] for r in variant_results.values())
        ),
        "per_fold_metrics": winner["per_fold_metrics"],
        "variant_comparison": variant_results,
        "protocol": {
            "inner_val_days": int(cv_cfg["inner_val_days"]),
            "horizon_days": int(cv_cfg["horizon_days"]),
            "early_stopping_rounds": int(cv_cfg["early_stopping_rounds"]),
            "init_trees": int(cv_cfg["init_trees"]),
            "max_trees_cap": int(cv_cfg["max_trees_cap"]),
            "n_estimators_if": int(cfg["v41"]["unsupervised_v41"]["isolation_forest"]["n_estimators"]),
            "n_init_km": int(cfg["v41"]["unsupervised_v41"]["kmeans"]["n_init"]),
            "filter_pre_opening": False,
            "use_time_decay": False,
        },
        "total_wall_seconds": total_wall,
    }

    if not payload["zero_truncation_verified"]:
        raise RuntimeError(
            "Refusing to write official Mốc 1 artifact: zero_truncation_verified is False "
            "(at least one fold reached max_trees_cap without early stopping)."
        )

    from src.models.tuning_utils import save_tuning_artifact

    save_tuning_artifact(output_path, payload)
    print(
        f"\n[T020 Summary | m1_protocol] selected={payload['selected_feature_set']} | "
        f"CV5={payload['cv_mean_rmsle']:.6f} ± {payload['cv_std_rmsle']:.6f} | "
        f"Val(f1,f2)={payload['val_2fold_mean_rmsle']:.6f} | "
        f"Test={payload['local_test_rmsle']:.6f} (MAE={payload['local_test_mae']:.2f}) | "
        f"refit_trees={payload['refit_n_estimators']} | "
        f"zero_trunc={payload['zero_truncation_verified']} | wall={total_wall:.1f}s"
    )
    print(f"Saved Mốc 1 artifact: {output_path}")
    return payload


def run_lgbm_m2_feature_v2(
    config_path: str | Path = DEFAULT_CONFIG_PATH,
    dataset_path: str | Path = DEFAULT_DATASET_PATH,
    output_path: str | Path = DEFAULT_M2_PATH,
    variants: Sequence[str] = ("x_base", "x_full"),
    early_weights: Sequence[float] | None = None,
    weight_scope: str = "all",
) -> dict[str, Any]:
    """Run T024 Mốc 2 (`m2_feature_v2`, default params, Feature v2 + sample_weight ablation).

    Evaluates `Feature v2` (`filter_pre_opening=True` on Train only) with and without
    time-decay `sample_weight` downweighting `2013-01-01..2014-03-31`, saving
    `data/artifacts/tuning/lightgbm_m2_feature_v2.json` without touching Mốc 0 or Mốc 1.
    """
    if weight_scope not in ("all", "best"):
        raise ValueError(f"weight_scope must be 'all' or 'best', got {weight_scope!r}")

    t0 = time.perf_counter()
    cfg = load_config(config_path)
    cv_cfg = cfg["v41"]["cv"]
    v2_cfg = cfg["v41"]["features_v2"]
    pre_cfg = v2_cfg["pre_opening_filter"]
    td_cfg = v2_cfg["time_decay_weight"]
    tuning_cfg = cfg["v41"]["tuning"]

    assert pre_cfg["train_only"] is True and pre_cfg["keep_zero_positive_stores"] is True, (
        "Mốc 2 requires train_only=True and keep_zero_positive_stores=True in config.yaml!"
    )
    assert str(td_cfg["early_start"]) == "2013-01-01" and str(td_cfg["early_end"]) == "2014-03-31", (
        "time_decay_weight window in config.yaml must match features_base.py (2013-01-01..2014-03-31)!"
    )

    seed = int(tuning_cfg["seed"])
    min_delta = float(tuning_cfg["plateau_min_delta"])
    fit_params = _default_lgbm_fit_params()

    variant_list = tuple(dict.fromkeys(variants))
    if not variant_list or any(v not in ("x_base", "x_full") for v in variant_list):
        raise ValueError(f"variants must contain only 'x_base' / 'x_full', got {variants!r}")

    raw_weights = (
        [float(w) for w in td_cfg["early_weight_candidates"]]
        if early_weights is None
        else [float(w) for w in early_weights]
    )
    early_weight_list = tuple(dict.fromkeys(raw_weights))
    for w in early_weight_list:
        if not np.isfinite(w) or not (0.0 < w < 1.0):
            raise ValueError(f"Each early_weight must be strictly in (0, 1), got {w!r}")

    df = pd.read_parquet(dataset_path)
    shared_base = build_base_features(df, cfg, feature_version="v2")
    df_sorted = df.sort_values(["store_nbr", "family", "date"]).reset_index(drop=True)
    assert (df_sorted["store_nbr"].to_numpy() == shared_base["store_nbr"].to_numpy()).all()
    assert (df_sorted["family"].to_numpy() == shared_base["family"].to_numpy()).all()
    assert (
        pd.to_datetime(df_sorted["date"]).to_numpy()
        == pd.to_datetime(shared_base["date"]).to_numpy()
    ).all()
    is_missing_arr = df_sorted["is_missing_day"].fillna(False).to_numpy(dtype=bool)

    print(
        f"T024 LightGBM Mốc 2 (`m2_feature_v2`) | feature_version=v2 | seed={seed} | "
        f"variants={list(variant_list)} | early_weights={list(early_weight_list)} | "
        f"weight_scope={weight_scope} | filter_pre_opening=True | "
        f"init_trees={cv_cfg['init_trees']} | cap={cv_cfg['max_trees_cap']} | "
        f"ES={cv_cfg['early_stopping_rounds']} | inner_val={cv_cfg['inner_val_days']}d",
        flush=True,
    )

    unsup_cache: _UnsupCache = {}
    unweighted_results: dict[str, dict[str, Any]] = {}
    matrix: dict[str, dict[str, dict[str, Any]]] = {}

    # Stage 1: Unweighted Feature v2 runs (w = 1.0, filter_pre_opening = True).
    for v_key in variant_list:
        res = _run_v41_fixed_params_variant(
            df=df,
            cfg=cfg,
            shared_base=shared_base,
            is_missing_arr=is_missing_arr,
            feature_version="v2",
            variant_key=v_key,
            fit_params=fit_params,
            seed=seed,
            filter_pre_opening=True,
            use_time_decay=False,
            early_weight=1.0,
            milestone_label="m2_feature_v2",
            unsup_cache=unsup_cache,
        )
        v_label = res["feature_set_name"]
        unweighted_results[v_label] = res
        matrix.setdefault(v_label, {})["w_1.0"] = res

    # Stage 2: Time-decay sample_weight ablation (2013-01-01..2014-03-31).
    weighted_results: list[dict[str, Any]] = []
    if early_weight_list:
        if weight_scope == "all":
            weight_variant_keys = list(variant_list)
        else:
            unweighted_best, _ = _select_m2_winner(unweighted_results, (), min_delta=min_delta)
            best_v_key = "x_base" if unweighted_best["feature_set_name"] == "X_base_v2" else "x_full"
            weight_variant_keys = [best_v_key]

        for v_key in weight_variant_keys:
            for ew in early_weight_list:
                res = _run_v41_fixed_params_variant(
                    df=df,
                    cfg=cfg,
                    shared_base=shared_base,
                    is_missing_arr=is_missing_arr,
                    feature_version="v2",
                    variant_key=v_key,
                    fit_params=fit_params,
                    seed=seed,
                    filter_pre_opening=True,
                    use_time_decay=True,
                    early_weight=ew,
                    milestone_label="m2_feature_v2",
                    unsup_cache=unsup_cache,
                )
                v_label = res["feature_set_name"]
                weighted_results.append(res)
                matrix.setdefault(v_label, {})[f"w_{ew:g}"] = res

    winner, sw_decision = _select_m2_winner(
        unweighted_results,
        weighted_results,
        min_delta=min_delta,
    )
    all_runs = [*unweighted_results.values(), *weighted_results]
    all_zero_trunc = bool(all(r["zero_truncation_verified"] for r in all_runs))
    total_wall = round(time.perf_counter() - t0, 2)

    payload: dict[str, Any] = {
        "model_name": "lightgbm",
        "milestone": "m2_feature_v2",
        "feature_version": "v2",
        "selected_feature_set": winner["feature_set_name"],
        "selected_use_time_decay": bool(winner["use_time_decay"]),
        "selected_early_weight": float(winner["early_weight"]),
        "seed": seed,
        "best_params": fit_params,
        "best_iterations_per_fold": winner["best_iterations_per_fold"],
        "refit_n_estimators": winner["refit_n_estimators"],
        "refit_local_test_folds": winner["refit_local_test_folds"],
        "cv_mean_rmsle": winner["cv_mean_rmsle"],
        "cv_std_rmsle": winner["cv_std_rmsle"],
        "cv_mean_mae": winner["cv_mean_mae"],
        "val_2fold_mean_rmsle": winner["val_2fold_mean_rmsle"],
        "local_test_rmsle": winner["local_test_rmsle"],
        "local_test_mae": winner["local_test_mae"],
        "param_importances": {},
        "zero_truncation_verified": all_zero_trunc,
        "per_fold_metrics": winner["per_fold_metrics"],
        "variant_comparison": unweighted_results,
        "sample_weight_ablation": {
            "early_start": str(td_cfg["early_start"]),
            "early_end": str(td_cfg["early_end"]),
            "early_weight_candidates": list(early_weight_list),
            "weight_scope": weight_scope,
            "n_configs_evaluated": len(all_runs),
            **sw_decision,
            "matrix": matrix,
        },
        "protocol": {
            "inner_val_days": int(cv_cfg["inner_val_days"]),
            "horizon_days": int(cv_cfg["horizon_days"]),
            "early_stopping_rounds": int(cv_cfg["early_stopping_rounds"]),
            "init_trees": int(cv_cfg["init_trees"]),
            "max_trees_cap": int(cv_cfg["max_trees_cap"]),
            "n_estimators_if": int(cfg["v41"]["unsupervised_v41"]["isolation_forest"]["n_estimators"]),
            "n_init_km": int(cfg["v41"]["unsupervised_v41"]["kmeans"]["n_init"]),
            "filter_pre_opening": True,
            "use_time_decay": bool(winner["use_time_decay"]),
            "early_weight": float(winner["early_weight"]),
            "early_start": str(td_cfg["early_start"]),
            "early_end": str(td_cfg["early_end"]),
        },
        "total_wall_seconds": total_wall,
    }

    if not payload["zero_truncation_verified"]:
        raise RuntimeError(
            "Refusing to write official Mốc 2 artifact: zero_truncation_verified is False "
            "(at least one fold reached max_trees_cap without early stopping)."
        )

    from src.models.tuning_utils import save_tuning_artifact

    save_tuning_artifact(output_path, payload)

    print("\n| Feature Set | Weight | CV5 RMSLE ± std | Val(f1,f2) | Local Test RMSLE | Local Test MAE | Refit Trees | ZeroTrunc |")
    print("|---|---|---|---|---|---|---|---|")
    for v_label, w_map in matrix.items():
        for w_key, r in w_map.items():
            print(
                f"| {v_label} | {w_key} | "
                f"{r['cv_mean_rmsle']:.6f} ± {r['cv_std_rmsle']:.6f} | "
                f"{r['val_2fold_mean_rmsle']:.6f} | "
                f"{r['local_test_rmsle']:.6f} | {r['local_test_mae']:.2f} | "
                f"{r['refit_n_estimators']} | {r['zero_truncation_verified']} |"
            )

    print(
        f"\n[T024 Summary | m2_feature_v2] selected={payload['selected_feature_set']} "
        f"(use_time_decay={payload['selected_use_time_decay']}, w={payload['selected_early_weight']:g}) | "
        f"CV5={payload['cv_mean_rmsle']:.6f} ± {payload['cv_std_rmsle']:.6f} | "
        f"Val(f1,f2)={payload['val_2fold_mean_rmsle']:.6f} | "
        f"Test={payload['local_test_rmsle']:.6f} (MAE={payload['local_test_mae']:.2f}) | "
        f"refit_trees={payload['refit_n_estimators']} | "
        f"sample_weight={sw_decision['decision']} (delta={sw_decision['delta_cv_mean_rmsle']:+.6f}) | "
        f"zero_trunc={payload['zero_truncation_verified']} | wall={total_wall:.1f}s"
    )
    print(f"Saved Mốc 2 artifact: {output_path}")
    return payload


# --- ML v4.1 (T029): Mốc 3 (`m3_tuned`, Optuna TPE 60 trials + 3B Paired Check + 2C Dual Ablation) ---
_M3_HONEST_CAVEAT = (
    "Feature v2 and ML v4.1 tuning (M1-M3) were designed after analyzing M0 (v4) errors, "
    "including local_test findings (August back-to-school in SCHOOL AND OFFICE SUPPLIES, "
    "holiday weekend 2017-08-12..13, and CLEANING quantile tail under-coverage). "
    "M3 local_test metrics represent post-error-analysis validation rather than a blind holdout."
)


def _strip_internal_keys(record: Mapping[str, Any]) -> dict[str, Any]:
    """Return a shallow copy excluding private `_`-prefixed runtime artifact keys."""
    return {k: v for k, v in record.items() if not str(k).startswith("_")}


def _resolve_m3_if_params(
    cfg: dict[str, Any],
    if_tuning_path: str | Path = DEFAULT_IF_TUNING_PATH,
) -> dict[str, Any]:
    """Load T026 Isolation Forest best params for M3 (`m3_tuned`), falling back to config.yaml."""
    default_contam = float(cfg["unsupervised"]["isolation_forest"]["contamination"])
    default_n_est = int(cfg["v41"]["unsupervised_v41"]["isolation_forest"]["n_estimators"])
    default_max_samples: int | float | str = 256

    path = Path(if_tuning_path)
    if path.is_file():
        data = json.loads(path.read_text(encoding="utf-8"))
        bp = data.get("best_params") if isinstance(data, dict) else None
        if isinstance(bp, dict) and "contamination" in bp:
            contam = float(bp["contamination"])
            n_est = int(bp.get("n_estimators", default_n_est))
            raw_ms = bp.get("max_samples", default_max_samples)
            if isinstance(raw_ms, bool):
                raise ValueError(f"Invalid max_samples in {path}: {raw_ms!r}")
            max_samples: int | float | str = (
                int(raw_ms)
                if isinstance(raw_ms, (int, np.integer))
                else (float(raw_ms) if isinstance(raw_ms, (float, np.floating)) else str(raw_ms))
            )
            if not np.isfinite(contam) or not (0.0 < contam < 0.5):
                raise ValueError(f"Invalid IF contamination in {path}: {contam!r}")
            if n_est <= 0:
                raise ValueError(f"Invalid IF n_estimators in {path}: {n_est!r}")
            if isinstance(max_samples, int) and max_samples <= 0:
                raise ValueError(f"Invalid IF max_samples in {path}: {max_samples!r}")
            if isinstance(max_samples, float) and not (0.0 < max_samples <= 1.0):
                raise ValueError(f"Invalid IF float max_samples in {path}: {max_samples!r}")
            return {
                "contamination": contam,
                "max_samples": max_samples,
                "n_estimators": n_est,
                "source": path.name,
                "from_t026_artifact": True,
            }

    return {
        "contamination": default_contam,
        "max_samples": default_max_samples,
        "n_estimators": default_n_est,
        "source": "config_default_fallback",
        "from_t026_artifact": False,
    }


def _suggest_lgbm_m3_params(trial: Any) -> dict[str, Any]:
    """Sample LightGBM hyperparameters strictly matching the SS-TSF-2026-V4.1 spec space."""
    return {
        "objective": "regression",
        "learning_rate": float(trial.suggest_float("learning_rate", 0.015, 0.08, log=True)),
        "num_leaves": int(trial.suggest_int("num_leaves", 31, 255, log=True)),
        "max_depth": int(trial.suggest_categorical("max_depth", [-1, 6, 8, 10, 12])),
        "min_child_samples": int(trial.suggest_int("min_child_samples", 20, 300, log=True)),
        "subsample": float(trial.suggest_float("subsample", 0.65, 1.0)),
        "subsample_freq": 1,
        "colsample_bytree": float(trial.suggest_float("colsample_bytree", 0.55, 1.0)),
        "reg_alpha": float(trial.suggest_float("reg_alpha", 1e-3, 20.0, log=True)),
        "reg_lambda": float(trial.suggest_float("reg_lambda", 1e-3, 50.0, log=True)),
        "min_split_gain": float(trial.suggest_float("min_split_gain", 0.0, 0.2)),
        "cat_smooth": float(trial.suggest_float("cat_smooth", 5.0, 100.0, log=True)),
    }


def _default_m2_enqueue_params() -> dict[str, Any]:
    """Return nearest in-domain M2 default params for Optuna Trial 0 warm-start."""
    return {
        "learning_rate": 0.05,
        "num_leaves": 63,
        "max_depth": -1,
        "min_child_samples": 50,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "reg_alpha": 1e-3,
        "reg_lambda": 1e-3,
        "min_split_gain": 0.0,
        "cat_smooth": 10.0,
    }


def _dry_run_alt_enqueue_params() -> dict[str, Any]:
    """Fast deterministic in-domain Trial 1 configuration used strictly during `--dry-run`."""
    return {
        "learning_rate": 0.08,
        "num_leaves": 31,
        "max_depth": 6,
        "min_child_samples": 100,
        "subsample": 0.8,
        "colsample_bytree": 0.7,
        "reg_alpha": 0.1,
        "reg_lambda": 1.0,
        "min_split_gain": 0.01,
        "cat_smooth": 20.0,
    }


def _replay_stop_on_plateau(study: Any, plateau_cb: Any) -> bool:
    """Restore `StopOnPlateau` state from existing COMPLETE trials when resuming a study.

    Returns True if the resumed study had already reached plateau (`stale >= patience`).
    """
    import optuna

    trials = sorted(study.trials, key=lambda t: t.number)
    for trial in trials:
        if (
            trial.state != optuna.trial.TrialState.COMPLETE
            or trial.value is None
            or not np.isfinite(trial.value)
        ):
            continue
        value = float(trial.value)
        improved = (
            (plateau_cb.best - value > 0.0)
            if plateau_cb.min_delta == 0.0
            else (plateau_cb.best - value >= plateau_cb.min_delta)
        )
        if improved:
            plateau_cb.best = value
            plateau_cb.stale = 0
        else:
            plateau_cb.stale += 1
    return bool(plateau_cb.stale >= plateau_cb.patience)


def _load_best_complete_trial(study: Any) -> Any:
    """Select the lowest-objective COMPLETE trial that passed zero-truncation verification."""
    import optuna

    valid = [
        t
        for t in study.trials
        if t.state == optuna.trial.TrialState.COMPLETE
        and t.value is not None
        and np.isfinite(t.value)
        and bool(t.user_attrs.get("zero_truncation_verified", False))
    ]
    if not valid:
        raise RuntimeError(
            "No COMPLETE Optuna trial passed zero_truncation_verified=True; "
            "refusing to select best_params."
        )
    return min(valid, key=lambda t: (float(t.value), int(t.number)))


def _select_m3_feature_set(
    base_cv_by_seed: Mapping[int, float],
    full_cv_by_seed: Mapping[int, float],
    *,
    min_delta: float = 0.0005,
) -> dict[str, Any]:
    """Select `X_base_v2` vs `X_full_v2` by Dual Occam's Razor Rule (Decision 2C).

    Rule 2C:
      Select `X_full_v2` ONLY IF:
        `(base_mean - full_mean) >= max(min_delta, max(base_std, full_std))`
      (and strictly `base_mean > full_mean`). Otherwise select `X_base_v2`.
    """
    if not base_cv_by_seed or not full_cv_by_seed:
        raise ValueError("base_cv_by_seed and full_cv_by_seed must be non-empty")
    if set(base_cv_by_seed.keys()) != set(full_cv_by_seed.keys()):
        raise ValueError(
            f"Mismatched seed sets: base={sorted(base_cv_by_seed)} vs full={sorted(full_cv_by_seed)}"
        )
    if isinstance(min_delta, bool) or not np.isfinite(min_delta) or float(min_delta) < 0.0:
        raise ValueError(f"min_delta must be finite and >= 0, got {min_delta!r}")

    seeds = sorted(int(s) for s in base_cv_by_seed.keys())
    base_vals = [float(base_cv_by_seed[s]) for s in seeds]
    full_vals = [float(full_cv_by_seed[s]) for s in seeds]
    if not (np.all(np.isfinite(base_vals)) and np.all(np.isfinite(full_vals))):
        raise ValueError("CV RMSLE values must be finite")

    base_mean, base_std = _mean_std(base_vals)
    full_mean, full_std = _mean_std(full_vals)
    delta = base_mean - full_mean
    max_std = max(base_std, full_std)
    effective_threshold = max(float(min_delta), max_std)
    eps = 1e-12

    beats_min_delta = bool((delta + eps >= float(min_delta)) and (delta > 0.0))
    beats_max_std = bool((delta + eps >= max_std) and (delta > 0.0))
    full_wins = bool((delta + eps >= effective_threshold) and (delta > 0.0))
    selected = "X_full_v2" if full_wins else "X_base_v2"

    if full_wins:
        reason = (
            f"Selected X_full_v2: 3-seed CV5 delta (base - full) = {delta:+.6f} >= "
            f"max(min_delta={float(min_delta):.4f}, max_std={max_std:.6f}) = {effective_threshold:.6f}."
        )
    else:
        reason = (
            f"Selected X_base_v2 by Dual Occam's Razor (2C): 3-seed CV5 delta (base - full) = "
            f"{delta:+.6f} < max(min_delta={float(min_delta):.4f}, max_std={max_std:.6f}) = "
            f"{effective_threshold:.6f}."
        )

    return {
        "selected_feature_set": selected,
        "rule": "dual_min_delta_and_max_std",
        "decision_reason": reason,
        "seeds": seeds,
        "base_mean": round(base_mean, 6),
        "base_std": round(base_std, 6),
        "full_mean": round(full_mean, 6),
        "full_std": round(full_std, 6),
        "delta_cv5_rmsle": round(delta, 6),
        "min_delta_threshold": float(min_delta),
        "max_std": round(max_std, 6),
        "effective_threshold": round(effective_threshold, 6),
        "beats_min_delta": beats_min_delta,
        "beats_max_std": beats_max_std,
        "per_seed_deltas": {
            str(s): round(float(base_cv_by_seed[s]) - float(full_cv_by_seed[s]), 6) for s in seeds
        },
    }


def _select_m3_hyperparams(
    tuned_cv_by_seed: Mapping[int, float],
    default_cv_by_seed: Mapping[int, float],
    tuned_params: Mapping[str, Any],
    default_params: Mapping[str, Any],
) -> dict[str, Any]:
    """Compare Tuned vs M2 Default strictly on paired 3-seed CV5 Mean RMSLE (Decision 3B).

    Keeps Tuned only if `default_mean - tuned_mean > 0` (strict improvement); on loss or tie,
    falls back to M2 default hyperparameters by Occam's Razor.
    """
    if not tuned_cv_by_seed or not default_cv_by_seed:
        raise ValueError("tuned_cv_by_seed and default_cv_by_seed must be non-empty")
    if set(tuned_cv_by_seed.keys()) != set(default_cv_by_seed.keys()):
        raise ValueError(
            f"Mismatched seed sets: tuned={sorted(tuned_cv_by_seed)} vs default={sorted(default_cv_by_seed)}"
        )

    seeds = sorted(int(s) for s in tuned_cv_by_seed.keys())
    tuned_vals = [float(tuned_cv_by_seed[s]) for s in seeds]
    default_vals = [float(default_cv_by_seed[s]) for s in seeds]
    if not (np.all(np.isfinite(tuned_vals)) and np.all(np.isfinite(default_vals))):
        raise ValueError("CV RMSLE values must be finite")

    tuned_mean, tuned_std = _mean_std(tuned_vals)
    default_mean, default_std = _mean_std(default_vals)
    delta = default_mean - tuned_mean
    eps = 1e-12
    kept_tuned = bool(delta > eps)

    per_seed_deltas = {
        str(s): round(float(default_cv_by_seed[s]) - float(tuned_cv_by_seed[s]), 6) for s in seeds
    }
    n_improved = sum(
        1 for s in seeds if (float(default_cv_by_seed[s]) - float(tuned_cv_by_seed[s])) > eps
    )

    if kept_tuned:
        decision = "kept_tuned"
        selected_params = dict(tuned_params)
        reason = (
            f"Kept Optuna Tuned params: paired {len(seeds)}-seed CV5 improved by {delta:+.6f} "
            f"({default_mean:.6f} ± {default_std:.6f} -> {tuned_mean:.6f} ± {tuned_std:.6f}; "
            f"improved on {n_improved}/{len(seeds)} seeds)."
        )
    else:
        decision = "fallback_default_m2"
        selected_params = dict(default_params)
        reason = (
            f"Fallback to M2 Default params by Occam's Razor (3B): paired {len(seeds)}-seed CV5 "
            f"change = {delta:+.6f} ({default_mean:.6f} ± {default_std:.6f} vs "
            f"{tuned_mean:.6f} ± {tuned_std:.6f}; improved on {n_improved}/{len(seeds)} seeds)."
        )

    return {
        "decision": decision,
        "selected_params": selected_params,
        "decision_reason": reason,
        "seeds": seeds,
        "tuned_cv5_mean": round(tuned_mean, 6),
        "tuned_cv5_std": round(tuned_std, 6),
        "default_m2_cv5_mean": round(default_mean, 6),
        "default_m2_cv5_std": round(default_std, 6),
        "delta_cv5_rmsle": round(delta, 6),
        "per_seed_deltas": per_seed_deltas,
        "n_seeds_improved": int(n_improved),
        "n_seeds_total": len(seeds),
    }


def _load_m2_seed42_baseline(
    m2_path: str | Path,
    variant_label: str,
    cfg: dict[str, Any],
) -> dict[str, Any] | None:
    """Reuse verified seed=42 unweighted M2 baseline run from `lightgbm_m2_feature_v2.json`."""
    path = Path(m2_path)
    if not path.is_file():
        return None
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        return None
    if (
        data.get("milestone") != "m2_feature_v2"
        or data.get("feature_version") != "v2"
        or int(data.get("seed", -1)) != 42
        or data.get("best_params") != _default_lgbm_fit_params()
    ):
        return None

    cv_cfg = cfg["v41"]["cv"]
    unsup_v41 = cfg["v41"]["unsupervised_v41"]
    proto = data.get("protocol") or {}
    if (
        int(proto.get("inner_val_days", -1)) != int(cv_cfg["inner_val_days"])
        or int(proto.get("horizon_days", -1)) != int(cv_cfg["horizon_days"])
        or int(proto.get("early_stopping_rounds", -1)) != int(cv_cfg["early_stopping_rounds"])
        or int(proto.get("init_trees", -1)) != int(cv_cfg["init_trees"])
        or int(proto.get("max_trees_cap", -1)) != int(cv_cfg["max_trees_cap"])
        or int(proto.get("n_estimators_if", -1)) != int(unsup_v41["isolation_forest"]["n_estimators"])
        or int(proto.get("n_init_km", -1)) != int(unsup_v41["kmeans"]["n_init"])
        or proto.get("filter_pre_opening") is not True
    ):
        return None

    vc = data.get("variant_comparison") or {}
    rec = vc.get(variant_label)
    if not isinstance(rec, dict):
        return None
    expected_folds = {f["fold_name"] for f in get_cv_folds_v41(cfg)}
    if (
        rec.get("use_time_decay") is not False
        or rec.get("filter_pre_opening") is not True
        or rec.get("zero_truncation_verified") is not True
        or set((rec.get("best_iterations_per_fold") or {}).keys()) != expected_folds
        or set((rec.get("per_fold_metrics") or {}).keys()) != expected_folds
    ):
        return None

    cloned = json.loads(json.dumps(rec))
    cloned["reused_from_m2_artifact"] = True
    cloned["m2_source_file"] = path.name
    return cloned


def _build_m3_variant_summary(
    seed_runs: Mapping[int, Mapping[str, Any]],
    seeds: Sequence[int],
) -> dict[str, Any]:
    """Aggregate 3-seed mean ± std metrics for Table 3.1 and M3 reporting."""
    cv_rmsles = [float(seed_runs[s]["cv_mean_rmsle"]) for s in seeds]
    cv_maes = [float(seed_runs[s]["cv_mean_mae"]) for s in seeds]
    f1_rmsles = [float(seed_runs[s]["per_fold_metrics"]["fold_1"]["rmsle"]) for s in seeds]
    f2_rmsles = [float(seed_runs[s]["per_fold_metrics"]["fold_2"]["rmsle"]) for s in seeds]
    val_means = [(a + b) / 2.0 for a, b in zip(f1_rmsles, f2_rmsles)]
    test_rmsles = [float(seed_runs[s]["local_test_rmsle"]) for s in seeds]
    test_maes = [float(seed_runs[s]["local_test_mae"]) for s in seeds]

    def _ms(vals: list[float], ndigits: int = 6) -> dict[str, float]:
        m, sd = _mean_std(vals)
        return {"mean": round(m, ndigits), "std": round(sd, ndigits)}

    return {
        "cv_5fold_rmsle": _ms(cv_rmsles, 6),
        "cv_5fold_mae": _ms(cv_maes, 4),
        "val_f1_rmsle": _ms(f1_rmsles, 6),
        "val_f2_rmsle": _ms(f2_rmsles, 6),
        "val_mean_rmsle": _ms(val_means, 6),
        "test_rmsle": _ms(test_rmsles, 6),
        "test_mae": _ms(test_maes, 4),
    }


def _make_optuna_sqlite_url(storage_path: Path) -> str:
    """Build a Windows-safe SQLite URL for Optuna RDBStorage (handles spaces & Unicode)."""
    resolved = storage_path.resolve()
    resolved.parent.mkdir(parents=True, exist_ok=True)
    try:
        from sqlalchemy.engine import URL

        return URL.create("sqlite", database=str(resolved)).render_as_string(hide_password=False)
    except Exception:
        return f"sqlite:///{resolved.as_posix()}"


def _run_m3_optuna_study(
    df: pd.DataFrame,
    cfg: dict[str, Any],
    shared_base: pd.DataFrame,
    is_missing_arr: np.ndarray,
    *,
    cv_folds: Sequence[dict[str, Any]],
    optuna_variant: str,
    if_params: Mapping[str, Any],
    n_trials: int,
    patience: int,
    min_delta: float,
    seed: int,
    init_trees: int,
    max_trees_cap: int,
    early_stop: int,
    storage_path: Path,
    resume: bool,
    dry_run: bool,
    unsup_cache: _UnsupCache,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, float]]:
    """Stage 1 (T029): Run Optuna TPE study on ES inner_train/inner_val -> outer_val (0 Refit)."""
    import optuna

    from src.models.tuning_utils import (
        StopOnPlateau,
        fit_lgbm_no_truncation,
        is_zero_truncation_verified,
        report_and_maybe_prune,
    )

    if optuna_variant not in ("x_full", "x_base"):
        raise ValueError(f"Unsupported optuna_variant={optuna_variant!r}")

    cv_cfg = cfg["v41"]["cv"]
    horizon = int(cv_cfg["horizon_days"])
    expected_eval_rows = horizon * 54 * 33
    n_init_km = int(cfg["v41"]["unsupervised_v41"]["kmeans"]["n_init"])
    dates_arr = pd.to_datetime(shared_base["date"]).dt.normalize()

    if optuna_variant == "x_full":
        feat_cols = get_full_columns("v2")
        cat_cols = FULL_CATEGORICAL_FEATURES
        variant_label = "X_full_v2"
    else:
        feat_cols = get_base_columns("v2")
        cat_cols = BASE_CATEGORICAL_FEATURES
        variant_label = "X_base_v2"

    assert FORBIDDEN_FEATURES.isdisjoint(feat_cols)
    assert "promo_lead_1" not in feat_cols

    # Precompute lightweight per-fold masks & unsupervised arrays (RAM-safe: 0 full DataFrame copies).
    t_prep0 = time.perf_counter()
    fold_specs: list[dict[str, Any]] = []
    for fold in cv_folds:
        fname = str(fold["fold_name"])
        ite = pd.Timestamp(fold["inner_train_end"])
        ivs = pd.Timestamp(fold["inner_val_start"])
        ive = pd.Timestamp(fold["inner_val_end"])
        ovs = pd.Timestamp(fold["outer_val_start"])
        ove = pd.Timestamp(fold["outer_val_end"])

        es_unsup: tuple[np.ndarray, np.ndarray] | None = None
        if optuna_variant == "x_full":
            es_unsup = _get_unsupervised_arrays(
                df=df,
                cfg=cfg,
                shared_base=shared_base,
                fit_end_date=ite,
                score_end_date=ive,
                feature_version="v2",
                n_estimators_if=int(if_params["n_estimators"]),
                n_init_km=n_init_km,
                contamination_if=float(if_params["contamination"]),
                max_samples_if=if_params["max_samples"],
                unsup_cache=unsup_cache,
            )

        raw_itr_mask = (dates_arr <= ite) & (~is_missing_arr)
        iva_mask = (dates_arr >= ivs) & (dates_arr <= ive) & (~is_missing_arr)
        ov_mask = (dates_arr >= ovs) & (dates_arr <= ove)

        # Compute pre-opening filter mask strictly inside this fold's inner_train.
        itr_meta = shared_base.loc[raw_itr_mask, ["date", "store_nbr", "sales"]]
        keep_itr, _ = build_train_filter_and_weights(
            itr_meta, filter_pre_opening=True, use_time_decay=False
        )
        assert itr_meta.loc[keep_itr, "store_nbr"].nunique() == 54, (
            f"Pre-opening filter dropped a store in '{fname}' inner_train!"
        )
        itr_keep_mask = np.zeros(len(shared_base), dtype=bool)
        itr_keep_mask[keep_itr.index[keep_itr.to_numpy(dtype=bool)].to_numpy()] = True

        assert int(ov_mask.sum()) == expected_eval_rows, (
            f"Expected {expected_eval_rows} outer_val rows in '{fname}', got {int(ov_mask.sum())}"
        )
        ov_check = _slice_with_optional_unsupervised(shared_base, ov_mask, es_unsup)
        assert int(ov_check[feat_cols].isna().sum().sum()) == 0, (
            f"NaN values detected in outer_val features for '{fname}' ({variant_label})!"
        )
        del ov_check

        fold_specs.append(
            {
                "fold_name": fname,
                "itr_keep_mask": itr_keep_mask,
                "iva_mask": iva_mask.to_numpy(dtype=bool),
                "ov_mask": ov_mask.to_numpy(dtype=bool),
                "es_unsup": es_unsup,
                "y_itr_log": np.log1p(
                    np.clip(shared_base.loc[itr_keep_mask, "sales"].to_numpy(dtype=np.float64), 0.0, None)
                ),
                "y_iva_log": np.log1p(
                    np.clip(shared_base.loc[iva_mask, "sales"].to_numpy(dtype=np.float64), 0.0, None)
                ),
                "y_ov_true": np.clip(
                    shared_base.loc[ov_mask, "sales"].to_numpy(dtype=np.float64), 0.0, None
                ),
            }
        )
    prep_sec = float(time.perf_counter() - t_prep0)
    print(
        f"[T029 Stage 1 | Optuna Prep] Prepared {len(fold_specs)} folds ({variant_label}, "
        f"IF={if_params['contamination']}/{if_params['max_samples']}/{if_params['n_estimators']}) "
        f"in {prep_sec:.1f}s",
        flush=True,
    )

    if storage_path.exists() and not resume:
        if dry_run:
            storage_path.unlink()
        else:
            raise FileExistsError(
                f"Existing Optuna checkpoint found at {storage_path}. "
                "Pass --resume to continue that study, or specify a new --storage path."
            )

    storage_url = _make_optuna_sqlite_url(storage_path)
    study_name = f"lgbm_m3_tuned_{optuna_variant}_{'dry_run' if dry_run else 'v41'}"

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.create_study(
        study_name=study_name,
        storage=storage_url,
        direction="minimize",
        sampler=optuna.samplers.TPESampler(seed=seed, multivariate=True),
        pruner=optuna.pruners.MedianPruner(n_startup_trials=5, n_warmup_steps=1),
        load_if_exists=bool(resume),
    )

    plateau_cb = StopOnPlateau(patience=patience, min_delta=min_delta)
    already_plateaued = _replay_stop_on_plateau(study, plateau_cb)

    finished_states = {
        optuna.trial.TrialState.COMPLETE,
        optuna.trial.TrialState.PRUNED,
        optuna.trial.TrialState.FAIL,
    }
    n_existing_finished = sum(1 for t in study.trials if t.state in finished_states)
    if len(study.trials) == 0:
        study.enqueue_trial(_default_m2_enqueue_params(), user_attrs={"enqueued_label": "m2_default"})
        if dry_run and n_trials >= 2:
            study.enqueue_trial(
                _dry_run_alt_enqueue_params(), user_attrs={"enqueued_label": "dry_run_fast"}
            )

    remaining_trials = 0 if already_plateaued else max(0, int(n_trials) - n_existing_finished)
    print(
        f"[T029 Stage 1 | Optuna Study] name={study_name} | target_trials={n_trials} | "
        f"existing_finished={n_existing_finished} | remaining={remaining_trials} | "
        f"plateau_state=(best={plateau_cb.best:.6f}, stale={plateau_cb.stale}/{patience}) | "
        f"storage={storage_path}",
        flush=True,
    )

    t_study0 = time.perf_counter()

    def objective(trial: optuna.Trial) -> float:
        t_tr0 = time.perf_counter()
        params = _suggest_lgbm_m3_params(trial)
        fold_scores: list[float] = []
        fold_iters: dict[str, int] = {}
        fold_verified: dict[str, bool] = {}

        for fold_idx, fs in enumerate(fold_specs):
            fname = fs["fold_name"]
            itr_df = _slice_with_optional_unsupervised(shared_base, fs["itr_keep_mask"], fs["es_unsup"])
            iva_df = _slice_with_optional_unsupervised(shared_base, fs["iva_mask"], fs["es_unsup"])
            ov_df = _slice_with_optional_unsupervised(shared_base, fs["ov_mask"], fs["es_unsup"])

            x_itr, (x_iva, x_ov), _ = _encode_categoricals(
                itr_df[feat_cols], (iva_df[feat_cols], ov_df[feat_cols]), cat_cols=cat_cols
            )
            del itr_df, iva_df, ov_df

            model, best_iter = fit_lgbm_no_truncation(
                params=params,
                X_inner_tr=x_itr,
                y_inner_tr_log=fs["y_itr_log"],
                X_inner_va=x_iva,
                y_inner_va_log=fs["y_iva_log"],
                init_trees=init_trees,
                max_trees_cap=max_trees_cap,
                early_stop=early_stop,
                random_state=seed,
            )
            zero_ok = is_zero_truncation_verified(model, best_iter, early_stop=early_stop)
            z_ov = np.asarray(model.predict(x_ov, num_iteration=best_iter), dtype=np.float64)
            y_ov_pred = np.clip(np.expm1(z_ov), 0.0, None)
            assert np.all(np.isfinite(y_ov_pred)) and bool((y_ov_pred >= 0.0).all())
            score = rmsle(fs["y_ov_true"], y_ov_pred)

            del model, x_itr, x_iva, x_ov
            gc.collect()

            fold_scores.append(score)
            fold_iters[fname] = int(best_iter)
            fold_verified[fname] = bool(zero_ok)
            report_and_maybe_prune(trial, fold_scores, fold_idx)

        mean_score = float(np.mean(fold_scores))
        all_ok = bool(all(fold_verified.values()))
        elapsed = float(time.perf_counter() - t_tr0)

        trial.set_user_attr("best_iterations_per_fold", fold_iters)
        trial.set_user_attr("zero_truncation_per_fold", fold_verified)
        trial.set_user_attr("zero_truncation_verified", all_ok)
        trial.set_user_attr(
            "fold_scores",
            {fold_specs[i]["fold_name"]: round(float(fold_scores[i]), 6) for i in range(len(fold_scores))},
        )
        trial.set_user_attr("elapsed_seconds", round(elapsed, 2))
        print(
            f"  [Optuna Trial {trial.number:02d}] ES-CV={mean_score:.6f} | "
            f"zero_trunc={all_ok} | elapsed={elapsed:.1f}s | iters={fold_iters}",
            flush=True,
        )
        return mean_score

    if remaining_trials > 0:
        study.optimize(
            objective,
            n_trials=remaining_trials,
            callbacks=[plateau_cb],
            show_progress_bar=False,
        )

    study_sec = float(time.perf_counter() - t_study0)
    best_trial = _load_best_complete_trial(study)
    best_params: dict[str, Any] = {
        "objective": "regression",
        "subsample_freq": 1,
        **dict(best_trial.params),
    }

    try:
        raw_imp = optuna.importance.get_param_importances(study)
        param_importances = {str(k): round(float(v), 6) for k, v in raw_imp.items()}
    except (ValueError, RuntimeError):
        param_importances = {}

    n_complete = sum(1 for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE)
    n_pruned = sum(1 for t in study.trials if t.state == optuna.trial.TrialState.PRUNED)
    n_fail = sum(1 for t in study.trials if t.state == optuna.trial.TrialState.FAIL)
    trial0 = next((t for t in study.trials if t.number == 0), None)
    trial0_val = (
        round(float(trial0.value), 6)
        if (trial0 is not None and trial0.value is not None and np.isfinite(trial0.value))
        else None
    )

    trials_history = [
        {
            "number": int(t.number),
            "state": t.state.name,
            "value": round(float(t.value), 6) if (t.value is not None and np.isfinite(t.value)) else None,
            "zero_truncation_verified": t.user_attrs.get("zero_truncation_verified"),
            "elapsed_seconds": t.user_attrs.get("elapsed_seconds"),
            "enqueued_label": t.user_attrs.get("enqueued_label"),
        }
        for t in sorted(study.trials, key=lambda x: x.number)
    ]

    study_summary: dict[str, Any] = {
        "study_name": study_name,
        "optuna_variant": variant_label,
        "target_trials": int(n_trials),
        "n_trials_total": len(study.trials),
        "n_complete": int(n_complete),
        "n_pruned": int(n_pruned),
        "n_fail": int(n_fail),
        "stopped_by_plateau": bool(plateau_cb.stale >= plateau_cb.patience),
        "plateau_patience": int(patience),
        "plateau_min_delta": float(min_delta),
        "best_trial_number": int(best_trial.number),
        "best_trial_es_cv_rmsle": round(float(best_trial.value), 6),
        "best_trial_es_fold_scores": dict(best_trial.user_attrs.get("fold_scores", {})),
        "best_trial_es_iterations": dict(best_trial.user_attrs.get("best_iterations_per_fold", {})),
        "trial_0_es_cv_rmsle": trial0_val,
        "prep_seconds": round(prep_sec, 2),
        "study_seconds": round(study_sec, 2),
        "storage_path": str(storage_path),
        "trials_history": trials_history,
    }

    print(
        f"[T029 Stage 1 DONE] best_trial=#{best_trial.number} | "
        f"ES-CV={best_trial.value:.6f} (trial_0={trial0_val}) | "
        f"complete={n_complete}, pruned={n_pruned}, fail={n_fail} | "
        f"plateau={study_summary['stopped_by_plateau']} | time={study_sec:.1f}s",
        flush=True,
    )

    fold_specs.clear()
    gc.collect()
    return best_params, study_summary, param_importances


def run_lgbm_m3_tuned(
    config_path: str | Path = DEFAULT_CONFIG_PATH,
    dataset_path: str | Path = DEFAULT_DATASET_PATH,
    tuning_path: str | Path = DEFAULT_M3_TUNING_PATH,
    pred_path: str | Path = DEFAULT_PRED_PATH,
    metrics_path: str | Path = DEFAULT_METRICS_PATH,
    model_path: str | Path = DEFAULT_MODEL_PATH,
    if_tuning_path: str | Path = DEFAULT_IF_TUNING_PATH,
    m2_path: str | Path = DEFAULT_M2_PATH,
    storage_path: str | Path = DEFAULT_M3_STORAGE_PATH,
    *,
    n_trials: int | None = None,
    patience: int | None = None,
    optuna_variant: str = "x_full",
    resume: bool = False,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Run T029 Mốc 3 (`m3_tuned`): Optuna TPE + 3B Paired Check + 2C Dual Ablation + Export.

    Implements approved decisions `1A + 2C + 3B`:
      - `1A`: Optuna TPE (60 trials) on `X_full_v2` with T026 IF params (`0.03/256/500`, Trial 0 = M2 default),
        followed by Controlled Ablation across 3 seeds `[42, 100, 2026]` (`X_base_v2` vs `X_full_v2`).
      - `3B`: Always compare Tuned vs M2 Default across all 3 seeds `[42, 100, 2026]` (reusing verified
        `seed=42` from `lightgbm_m2_feature_v2.json` + running `seed=100, 2026` with M2 config);
        fallback to M2 Default if Tuned loses or ties on 3-seed CV5 Mean RMSLE.
      - `2C`: Select `X_full_v2` ONLY IF `(base_mean - full_mean) >= max(0.0005, max(base_std, full_std))`;
        otherwise select `X_base_v2` by Occam's Razor.
    """
    from src.models.tuning_utils import save_tuning_artifact

    t_total0 = time.perf_counter()
    cfg = load_config(config_path)
    cv_cfg = cfg["v41"]["cv"]
    tuning_cfg = cfg["v41"]["tuning"]
    unsup_v41 = cfg["v41"]["unsupervised_v41"]

    primary_seed = int(tuning_cfg["seed"])
    ablation_seeds = [int(s) for s in cfg["project"]["ablation_seeds"]]
    assert primary_seed in ablation_seeds
    min_delta = float(tuning_cfg["plateau_min_delta"])
    n_init_km = int(unsup_v41["kmeans"]["n_init"])
    default_params = _default_lgbm_fit_params()

    m3_if_params = _resolve_m3_if_params(cfg, if_tuning_path=if_tuning_path)
    m2_if_params: dict[str, Any] = {
        "contamination": float(cfg["unsupervised"]["isolation_forest"]["contamination"]),
        "max_samples": 256,
        "n_estimators": int(unsup_v41["isolation_forest"]["n_estimators"]),
        "source": "config_m2_default",
        "from_t026_artifact": False,
    }

    all_cv_folds = get_cv_folds_v41(cfg)
    if dry_run:
        cv_folds = [f for f in all_cv_folds if f["fold_name"] in ("cv_season", "fold_1", "fold_2")]
        refit_folds: tuple[str, ...] = ("fold_1", "fold_2")
        eff_seeds = ablation_seeds[:2]
        eff_trials = 2 if n_trials is None else int(n_trials)
        eff_patience = 2 if patience is None else int(patience)
        eff_init_trees = 1000
        eff_max_trees_cap = 4000
        eff_early_stop = 10
        dry_dir = DEFAULT_M3_DRY_RUN_DIR
        tuning_out = dry_dir / "lightgbm_best_params.json" if tuning_path == DEFAULT_M3_TUNING_PATH else Path(tuning_path)
        pred_out = dry_dir / "lightgbm.parquet" if pred_path == DEFAULT_PRED_PATH else Path(pred_path)
        metrics_out = dry_dir / "lightgbm_metrics.json" if metrics_path == DEFAULT_METRICS_PATH else Path(metrics_path)
        model_out = dry_dir / "lightgbm_models.joblib" if model_path == DEFAULT_MODEL_PATH else Path(model_path)
        storage_out = dry_dir / "lightgbm_m3_optuna.db" if storage_path == DEFAULT_M3_STORAGE_PATH else Path(storage_path)
    else:
        cv_folds = all_cv_folds
        refit_folds = tuple(str(f) for f in cv_cfg["refit_local_test_folds"])
        eff_seeds = ablation_seeds
        eff_trials = int(tuning_cfg["lgbm_trials"]) if n_trials is None else int(n_trials)
        eff_patience = int(tuning_cfg["lgbm_plateau_patience"]) if patience is None else int(patience)
        eff_init_trees = int(cv_cfg["init_trees"])
        eff_max_trees_cap = int(cv_cfg["max_trees_cap"])
        eff_early_stop = int(cv_cfg["early_stopping_rounds"])
        tuning_out = Path(tuning_path)
        pred_out = Path(pred_path)
        metrics_out = Path(metrics_path)
        model_out = Path(model_path)
        storage_out = Path(storage_path)

    print(
        f"T029 LightGBM Mốc 3 (`m3_tuned`) | dry_run={dry_run} | resume={resume} | "
        f"optuna_variant={optuna_variant} | trials={eff_trials} | patience={eff_patience} | "
        f"seeds={eff_seeds} | folds={[f['fold_name'] for f in cv_folds]} | "
        f"IF={m3_if_params['contamination']}/{m3_if_params['max_samples']}/{m3_if_params['n_estimators']} "
        f"(source={m3_if_params['source']})",
        flush=True,
    )

    # Load base dataset and compute shared X_base_v2 (40 cols) ONCE.
    df = pd.read_parquet(dataset_path)
    shared_base = build_base_features(df, cfg, feature_version="v2")
    df_sorted = df.sort_values(["store_nbr", "family", "date"]).reset_index(drop=True)
    assert (df_sorted["store_nbr"].to_numpy() == shared_base["store_nbr"].to_numpy()).all()
    assert (df_sorted["family"].to_numpy() == shared_base["family"].to_numpy()).all()
    assert (
        pd.to_datetime(df_sorted["date"]).to_numpy()
        == pd.to_datetime(shared_base["date"]).to_numpy()
    ).all()
    is_missing_arr = df_sorted["is_missing_day"].fillna(False).to_numpy(dtype=bool)
    del df_sorted
    gc.collect()

    unsup_cache: _UnsupCache = {}

    # Stage 1 (Decision 1A): Optuna TPE study on X_full_v2 (T026 IF 0.03/256/500).
    tuned_params, study_summary, param_importances = _run_m3_optuna_study(
        df=df,
        cfg=cfg,
        shared_base=shared_base,
        is_missing_arr=is_missing_arr,
        cv_folds=cv_folds,
        optuna_variant=optuna_variant,
        if_params=m3_if_params,
        n_trials=eff_trials,
        patience=eff_patience,
        min_delta=min_delta,
        seed=primary_seed,
        init_trees=eff_init_trees,
        max_trees_cap=eff_max_trees_cap,
        early_stop=eff_early_stop,
        storage_path=storage_out,
        resume=resume,
        dry_run=dry_run,
        unsup_cache=unsup_cache,
    )

    # Stage 2 (Decisions 3B & 2C): Strict CV-only 3-seed verification & ablation (NO local_test).
    print("\n=== [T029 Stage 2a] Controlled 3-Seed Ablation for Tuned Params (CV Only) ===", flush=True)
    tuned_runs: dict[str, dict[int, dict[str, Any]]] = {"x_base": {}, "x_full": {}}
    for v_key in ("x_base", "x_full"):
        for sd in eff_seeds:
            tuned_runs[v_key][sd] = _run_v41_fixed_params_variant(
                df=df,
                cfg=cfg,
                shared_base=shared_base,
                is_missing_arr=is_missing_arr,
                feature_version="v2",
                variant_key=v_key,
                fit_params=tuned_params,
                seed=sd,
                filter_pre_opening=True,
                use_time_decay=False,
                early_weight=1.0,
                milestone_label="m3_tuned",
                unsup_cache=unsup_cache,
                contamination_if=float(m3_if_params["contamination"]),
                max_samples_if=m3_if_params["max_samples"],
                n_estimators_if_override=int(m3_if_params["n_estimators"]),
                eval_local_test=False,
                collect_split_artifacts=(sd == primary_seed),
                folds_override=cv_folds,
                refit_folds_override=refit_folds,
                init_trees_override=eff_init_trees,
                max_trees_cap_override=eff_max_trees_cap,
                early_stop_override=eff_early_stop,
                isolation_forest_meta=m3_if_params,
            )

    print(
        f"\n=== [T029 Stage 2b] Paired 3-Seed M2 Default Baseline on {optuna_variant} (3B, CV Only) ===",
        flush=True,
    )
    optuna_v_label = "X_full_v2" if optuna_variant == "x_full" else "X_base_v2"
    default_runs: dict[str, dict[int, dict[str, Any]]] = {"x_base": {}, "x_full": {}}
    for sd in eff_seeds:
        reused: dict[str, Any] | None = None
        if sd == primary_seed and not dry_run:
            reused = _load_m2_seed42_baseline(m2_path, optuna_v_label, cfg)
        if reused is not None:
            print(
                f"  [m2_default | {optuna_v_label} | seed={sd}] Reused verified M2 baseline "
                f"from {reused['m2_source_file']} (CV5={reused['cv_mean_rmsle']:.6f})",
                flush=True,
            )
            default_runs[optuna_variant][sd] = reused
        else:
            default_runs[optuna_variant][sd] = _run_v41_fixed_params_variant(
                df=df,
                cfg=cfg,
                shared_base=shared_base,
                is_missing_arr=is_missing_arr,
                feature_version="v2",
                variant_key=optuna_variant,
                fit_params=default_params,
                seed=sd,
                filter_pre_opening=True,
                use_time_decay=False,
                early_weight=1.0,
                milestone_label="m2_default_3seed",
                unsup_cache=unsup_cache,
                contamination_if=float(m2_if_params["contamination"]),
                max_samples_if=m2_if_params["max_samples"],
                n_estimators_if_override=int(m2_if_params["n_estimators"]),
                eval_local_test=False,
                collect_split_artifacts=False,
                folds_override=cv_folds,
                refit_folds_override=refit_folds,
                init_trees_override=eff_init_trees,
                max_trees_cap_override=eff_max_trees_cap,
                early_stop_override=eff_early_stop,
                isolation_forest_meta=m2_if_params,
            )

    tuned_optuna_cv = {sd: float(tuned_runs[optuna_variant][sd]["cv_mean_rmsle"]) for sd in eff_seeds}
    default_optuna_cv = {sd: float(default_runs[optuna_variant][sd]["cv_mean_rmsle"]) for sd in eff_seeds}
    hp_selection = _select_m3_hyperparams(
        tuned_cv_by_seed=tuned_optuna_cv,
        default_cv_by_seed=default_optuna_cv,
        tuned_params=tuned_params,
        default_params=default_params,
    )
    print(f"[T029 Gate 3B] {hp_selection['decision']} — {hp_selection['decision_reason']}", flush=True)

    if hp_selection["decision"] == "kept_tuned":
        final_params = dict(tuned_params)
        final_runs = tuned_runs
        active_if_meta = dict(m3_if_params)
    else:
        final_params = dict(default_params)
        active_if_meta = dict(m2_if_params)
        # Complete 3-seed M2 default runs for the complementary variant so 2C ablation is symmetric.
        other_variant = "x_base" if optuna_variant == "x_full" else "x_full"
        other_label = "X_base_v2" if other_variant == "x_base" else "X_full_v2"
        print(
            f"\n=== [T029 Stage 2b-fallback] Completing 3-Seed M2 Default on {other_label} ===",
            flush=True,
        )
        for sd in eff_seeds:
            reused = (
                _load_m2_seed42_baseline(m2_path, other_label, cfg)
                if (sd == primary_seed and not dry_run)
                else None
            )
            if reused is not None:
                print(
                    f"  [m2_default | {other_label} | seed={sd}] Reused verified M2 baseline "
                    f"from {reused['m2_source_file']} (CV5={reused['cv_mean_rmsle']:.6f})",
                    flush=True,
                )
                default_runs[other_variant][sd] = reused
            else:
                default_runs[other_variant][sd] = _run_v41_fixed_params_variant(
                    df=df,
                    cfg=cfg,
                    shared_base=shared_base,
                    is_missing_arr=is_missing_arr,
                    feature_version="v2",
                    variant_key=other_variant,
                    fit_params=default_params,
                    seed=sd,
                    filter_pre_opening=True,
                    use_time_decay=False,
                    early_weight=1.0,
                    milestone_label="m2_default_3seed",
                    unsup_cache=unsup_cache,
                    contamination_if=float(m2_if_params["contamination"]),
                    max_samples_if=m2_if_params["max_samples"],
                    n_estimators_if_override=int(m2_if_params["n_estimators"]),
                    eval_local_test=False,
                    collect_split_artifacts=(sd == primary_seed),
                    folds_override=cv_folds,
                    refit_folds_override=refit_folds,
                    init_trees_override=eff_init_trees,
                    max_trees_cap_override=eff_max_trees_cap,
                    early_stop_override=eff_early_stop,
                    isolation_forest_meta=m2_if_params,
                )
        final_runs = default_runs

    # Decision 2C: Dual Occam's Razor feature-set selection strictly on CV.
    base_cv_by_seed = {sd: float(final_runs["x_base"][sd]["cv_mean_rmsle"]) for sd in eff_seeds}
    full_cv_by_seed = {sd: float(final_runs["x_full"][sd]["cv_mean_rmsle"]) for sd in eff_seeds}
    feature_selection = _select_m3_feature_set(
        base_cv_by_seed=base_cv_by_seed,
        full_cv_by_seed=full_cv_by_seed,
        min_delta=min_delta,
    )
    selected_feature_set = str(feature_selection["selected_feature_set"])
    selected_variant_key = "x_full" if selected_feature_set == "X_full_v2" else "x_base"
    print(
        f"[T029 Gate 2C] selected_feature_set={selected_feature_set} — "
        f"{feature_selection['decision_reason']}",
        flush=True,
    )

    # Free unselected variant's seed=42 in-memory models right away to keep RAM low.
    unselected_variant_key = "x_base" if selected_variant_key == "x_full" else "x_full"
    for group in (tuned_runs, default_runs):
        for v_k, sd_map in group.items():
            for sd, rec in sd_map.items():
                if not (group is final_runs and v_k == selected_variant_key and sd == primary_seed):
                    rec.pop("_split_predictions", None)
                    rec.pop("_split_models", None)
    gc.collect()

    all_zero_trunc = bool(
        all(
            bool(rec["zero_truncation_verified"])
            for v_k in ("x_base", "x_full")
            for rec in final_runs[v_k].values()
        )
        and all(
            bool(rec["zero_truncation_verified"])
            for rec in default_runs[optuna_variant].values()
        )
    )
    if not all_zero_trunc:
        raise RuntimeError(
            "Refusing to write Mốc 3 artifacts: zero_truncation_verified is False "
            "on at least one fold/seed."
        )

    # Stage 3: Final local_test Refit (ONLY after params & selected_feature_set are locked in Stage 2).
    print("\n=== [T029 Stage 3] Final local_test Refit & Artifact Materialization ===", flush=True)
    primary_rec = final_runs[selected_variant_key][primary_seed]
    primary_split_preds: dict[str, pd.DataFrame] = dict(primary_rec.pop("_split_predictions", {}))
    primary_split_models: dict[str, dict[str, Any]] = dict(primary_rec.pop("_split_models", {}))

    # Materialize fold_1 & fold_2 artifacts if primary_rec came from reused M2 JSON (fallback path).
    cv_by_name = {f["fold_name"]: f for f in cv_folds}
    for req_fold in ("fold_1", "fold_2"):
        if req_fold not in primary_split_preds or req_fold not in primary_split_models:
            pred_f, model_f, f_rmsle, f_mae, _ = _refit_single_cv_fold_for_artifact(
                df=df,
                cfg=cfg,
                shared_base=shared_base,
                is_missing_arr=is_missing_arr,
                fold=cv_by_name[req_fold],
                n_estimators=int(primary_rec["best_iterations_per_fold"][req_fold]),
                feature_version="v2",
                variant_key=selected_variant_key,
                fit_params=final_params,
                seed=primary_seed,
                filter_pre_opening=True,
                use_time_decay=False,
                early_weight=1.0,
                milestone_label="m3_tuned",
                n_estimators_if=int(active_if_meta["n_estimators"]),
                n_init_km=n_init_km,
                contamination_if=float(active_if_meta["contamination"]),
                max_samples_if=active_if_meta["max_samples"],
                unsup_cache=unsup_cache,
                isolation_forest_meta=active_if_meta,
            )
            primary_split_preds[req_fold] = pred_f
            primary_split_models[req_fold] = model_f
            assert abs(f_rmsle - float(primary_rec["per_fold_metrics"][req_fold]["rmsle"])) < 1e-4, (
                f"Refit drift detected for {req_fold}: {f_rmsle:.6f} vs "
                f"{primary_rec['per_fold_metrics'][req_fold]['rmsle']:.6f}"
            )

    # Evaluate local_test Refit across final_runs (both variants × all seeds) for complete Table 3.1.
    for v_key in ("x_base", "x_full"):
        for sd in eff_seeds:
            rec = final_runs[v_key][sd]
            need_artifact = v_key == selected_variant_key and sd == primary_seed
            if rec.get("local_test_rmsle") is not None and not need_artifact:
                continue
            lt_metrics, lt_pred_df, lt_saved_model = _run_v41_local_test_refit(
                df=df,
                cfg=cfg,
                shared_base=shared_base,
                is_missing_arr=is_missing_arr,
                best_iters_by_fold=rec["best_iterations_per_fold"],
                feature_version="v2",
                variant_key=v_key,
                fit_params=final_params,
                seed=sd,
                filter_pre_opening=True,
                use_time_decay=False,
                early_weight=1.0,
                milestone_label="m3_tuned",
                refit_folds=refit_folds,
                n_estimators_if=int(active_if_meta["n_estimators"]),
                n_init_km=n_init_km,
                contamination_if=float(active_if_meta["contamination"]),
                max_samples_if=active_if_meta["max_samples"],
                unsup_cache=unsup_cache,
                collect_artifact=need_artifact,
                isolation_forest_meta=active_if_meta,
            )
            rec.update(lt_metrics)
            rec["refit_fit_seconds_total"] = round(
                float(rec.get("refit_fit_seconds_total", 0.0)) + float(lt_metrics["local_test_fit_seconds"]),
                2,
            )
            if need_artifact:
                assert lt_pred_df is not None and lt_saved_model is not None
                primary_split_preds["local_test"] = lt_pred_df
                primary_split_models["local_test"] = lt_saved_model

    # Also complete local_test for M2 default 3-seed comparison table (for T038 report symmetry).
    for sd in eff_seeds:
        drec = default_runs[optuna_variant][sd]
        if drec.get("local_test_rmsle") is not None:
            continue
        lt_m, _, _ = _run_v41_local_test_refit(
            df=df,
            cfg=cfg,
            shared_base=shared_base,
            is_missing_arr=is_missing_arr,
            best_iters_by_fold=drec["best_iterations_per_fold"],
            feature_version="v2",
            variant_key=optuna_variant,
            fit_params=default_params,
            seed=sd,
            filter_pre_opening=True,
            use_time_decay=False,
            early_weight=1.0,
            milestone_label="m2_default_3seed",
            refit_folds=refit_folds,
            n_estimators_if=int(m2_if_params["n_estimators"]),
            n_init_km=n_init_km,
            contamination_if=float(m2_if_params["contamination"]),
            max_samples_if=m2_if_params["max_samples"],
            unsup_cache=unsup_cache,
            collect_artifact=False,
            isolation_forest_meta=m2_if_params,
        )
        drec.update(lt_m)
        drec["refit_fit_seconds_total"] = round(
            float(drec.get("refit_fit_seconds_total", 0.0)) + float(lt_m["local_test_fit_seconds"]),
            2,
        )

    # Assemble & validate PredictionArtifact (strictly 3 splits: fold_1, fold_2, local_test = 85,536 rows).
    assert set(primary_split_preds.keys()) == set(EVAL_SPLITS), (
        f"Expected splits {EVAL_SPLITS}, got {sorted(primary_split_preds.keys())}"
    )
    preds_df = (
        pd.concat([primary_split_preds[sp] for sp in EVAL_SPLITS], ignore_index=True)[PRED_COLUMNS]
        .sort_values(["split_name", "date", "store_nbr", "family"], kind="mergesort")
        .reset_index(drop=True)
    )
    expected_total_pred_rows = len(EVAL_SPLITS) * int(cv_cfg["horizon_days"]) * 54 * 33
    assert len(preds_df) == expected_total_pred_rows, (
        f"Expected {expected_total_pred_rows} prediction rows, got {len(preds_df)}"
    )
    assert int(preds_df.isna().sum().sum()) == 0
    assert not preds_df.duplicated(subset=["split_name", "date", "store_nbr", "family"]).any()

    from dashboard.common import forecast as dashboard_forecast

    prev_cfg_path = dashboard_forecast.CONFIG
    try:
        dashboard_forecast.CONFIG = Path(config_path)
        dashboard_forecast.validate_predictions(preds_df.copy(), "lightgbm.parquet")
    finally:
        dashboard_forecast.CONFIG = prev_cfg_path

    # Build 3-seed summaries and payloads.
    base_summary = _build_m3_variant_summary(final_runs["x_base"], eff_seeds)
    full_summary = _build_m3_variant_summary(final_runs["x_full"], eff_seeds)
    default_optuna_summary = _build_m3_variant_summary(default_runs[optuna_variant], eff_seeds)
    selected_summary = full_summary if selected_variant_key == "x_full" else base_summary

    primary_f1 = primary_rec["per_fold_metrics"]["fold_1"]
    primary_f2 = primary_rec["per_fold_metrics"]["fold_2"]
    val_f1_rmsle = float(primary_f1["rmsle"])
    val_f2_rmsle = float(primary_f2["rmsle"])
    val_mean_rmsle = (val_f1_rmsle + val_f2_rmsle) / 2.0
    primary_fit_seconds = round(
        float(primary_f1["refit_fit_seconds"])
        + float(primary_f2["refit_fit_seconds"])
        + float(primary_rec["local_test_fit_seconds"]),
        4,
    )
    ablation_total_fit_seconds = round(
        sum(
            float(r.get("es_fit_seconds_total", 0.0)) + float(r.get("refit_fit_seconds_total", 0.0))
            for v_k in ("x_base", "x_full")
            for r in final_runs[v_k].values()
            if not r.get("reused_from_m2_artifact", False)
        ),
        4,
    )
    total_wall = round(time.perf_counter() - t_total0, 2)

    ablation_multiseed_block: dict[str, Any] = {
        "base_mean": float(feature_selection["base_mean"]),
        "base_std": float(feature_selection["base_std"]),
        "full_mean": float(feature_selection["full_mean"]),
        "full_std": float(feature_selection["full_std"]),
        "delta_cv5_mean_rmsle": float(feature_selection["delta_cv5_rmsle"]),
        "delta_val_mean_rmsle": float(feature_selection["delta_cv5_rmsle"]),
        "seeds": eff_seeds,
        "metric_scope": "cv_5fold_mean_rmsle" if not dry_run else "cv_dry_run_mean_rmsle",
    }

    per_seed_clean = {
        v_k: {str(sd): _strip_internal_keys(rec) for sd, rec in sd_map.items()}
        for v_k, sd_map in final_runs.items()
    }
    default_m2_paired_block = {
        "variant": optuna_v_label,
        "isolation_forest_params": m2_if_params,
        "summary": default_optuna_summary,
        "per_seed": {
            str(sd): _strip_internal_keys(rec) for sd, rec in default_runs[optuna_variant].items()
        },
    }

    if_audit_block: dict[str, Any] = {
        "t026_loaded": m3_if_params,
        "active_for_x_full_v2": active_if_meta,
        "used_by_selected_feature_set": bool(selected_variant_key == "x_full"),
        "contamination": active_if_meta["contamination"],
        "max_samples": active_if_meta["max_samples"],
        "n_estimators": active_if_meta["n_estimators"],
    }

    tuning_payload: dict[str, Any] = {
        "model_name": "lightgbm",
        "milestone": "m3_tuned",
        "feature_version": "v2",
        "selected_feature_set": selected_feature_set,
        "seed": primary_seed,
        "ablation_seeds": eff_seeds,
        "dry_run": bool(dry_run),
        "best_params": final_params,
        "optuna_best_params": tuned_params,
        "best_iterations_per_fold": dict(primary_rec["best_iterations_per_fold"]),
        "refit_n_estimators": int(primary_rec["refit_n_estimators"]),
        "refit_local_test_folds": list(refit_folds),
        "cv_mean_rmsle": float(selected_summary["cv_5fold_rmsle"]["mean"]),
        "cv_std_rmsle": float(selected_summary["cv_5fold_rmsle"]["std"]),
        "cv_mean_mae": float(selected_summary["cv_5fold_mae"]["mean"]),
        "seed42_cv_mean_rmsle": float(primary_rec["cv_mean_rmsle"]),
        "seed42_cv_fold_std_rmsle": float(primary_rec["cv_std_rmsle"]),
        "val_2fold_mean_rmsle": round(val_mean_rmsle, 6),
        "local_test_rmsle": float(primary_rec["local_test_rmsle"]),
        "local_test_mae": float(primary_rec["local_test_mae"]),
        "param_importances": param_importances,
        "zero_truncation_verified": all_zero_trunc,
        "isolation_forest_params": if_audit_block,
        "hyperparam_selection": hp_selection,
        "feature_set_selection": feature_selection,
        "ablation_multiseed": ablation_multiseed_block,
        "table_3_1": {
            "x_base_v2": base_summary,
            "x_full_v2": full_summary,
        },
        "m2_default_paired_3seed": default_m2_paired_block,
        "optuna_study_summary": study_summary,
        "per_fold_metrics": dict(primary_rec["per_fold_metrics"]),
        "per_seed": per_seed_clean,
        "protocol": {
            "inner_val_days": int(cv_cfg["inner_val_days"]),
            "horizon_days": int(cv_cfg["horizon_days"]),
            "early_stopping_rounds": eff_early_stop,
            "init_trees": eff_init_trees,
            "max_trees_cap": eff_max_trees_cap,
            "n_estimators_if": int(active_if_meta["n_estimators"]),
            "contamination_if": float(active_if_meta["contamination"]),
            "max_samples_if": active_if_meta["max_samples"],
            "n_init_km": n_init_km,
            "filter_pre_opening": True,
            "use_time_decay": False,
            "decisions": "1A+2C+3B",
        },
        "honest_caveat": _M3_HONEST_CAVEAT,
        "total_wall_seconds": total_wall,
    }

    metrics_payload: dict[str, Any] = {
        # Primary Dashboard / merge_metrics KPIs (selected_feature_set, seed=42, matching lightgbm.parquet)
        "val_f1_rmsle": round(val_f1_rmsle, 6),
        "val_f2_rmsle": round(val_f2_rmsle, 6),
        "val_mean_rmsle": round(val_mean_rmsle, 6),
        "test_rmsle": float(primary_rec["local_test_rmsle"]),
        "test_mae": float(primary_rec["local_test_mae"]),
        "fit_seconds": primary_fit_seconds,
        "val_f1_mae": float(primary_f1["mae"]),
        "val_f2_mae": float(primary_f2["mae"]),
        "val_mean_mae": float(selected_summary["cv_5fold_mae"]["mean"]),
        # ML v4.1 fields consumed by merge_metrics.py (T034)
        "cv_5fold_mean_rmsle": float(selected_summary["cv_5fold_rmsle"]["mean"]),
        "cv_5fold_std_rmsle": float(selected_summary["cv_5fold_rmsle"]["std"]),
        "cv_5fold_mean_mae": float(selected_summary["cv_5fold_mae"]["mean"]),
        "cv_5fold_seed42_rmsle": float(primary_rec["cv_mean_rmsle"]),
        "cv_5fold_fold_std_rmsle": float(primary_rec["cv_std_rmsle"]),
        "milestone": "m3_tuned",
        "feature_version": "v2",
        "selected_feature_version": "v2",
        "selected_feature_set": selected_feature_set,
        "primary_variant": selected_feature_set,
        "primary_seed": primary_seed,
        "zero_truncation_verified": all_zero_trunc,
        "ablation_total_fit_seconds": ablation_total_fit_seconds,
        "feature_counts": {
            "x_base_v2": len(get_base_columns("v2")),
            "x_full_v2": len(get_full_columns("v2")),
        },
        "ablation_multiseed": ablation_multiseed_block,
        "feature_set_selection": feature_selection,
        "hyperparam_selection": hp_selection,
        "isolation_forest_params": if_audit_block,
        "table_3_1": {
            "x_base_v2": base_summary,
            "x_full_v2": full_summary,
        },
        "m2_default_paired_3seed": {
            "variant": optuna_v_label,
            "summary": default_optuna_summary,
        },
        "per_seed": per_seed_clean,
        "hyperparameters": {
            **final_params,
            "refit_n_estimators": int(primary_rec["refit_n_estimators"]),
            "best_iterations_per_fold": dict(primary_rec["best_iterations_per_fold"]),
            "early_stopping_rounds": eff_early_stop,
            "init_trees": eff_init_trees,
            "max_trees_cap": eff_max_trees_cap,
            "inner_val_days": int(cv_cfg["inner_val_days"]),
            "target_transform": cfg["forecast"]["target_transform"],
            "filter_pre_opening": True,
            "use_time_decay": False,
        },
        "honest_caveat": _M3_HONEST_CAVEAT,
    }

    # Verify merge_metrics compatibility before writing to disk.
    from src.models.merge_metrics import _normalize_model_entry

    _normalize_model_entry(metrics_payload, "lightgbm")

    # Persist all 4 official T029 artifacts.
    pred_out.parent.mkdir(parents=True, exist_ok=True)
    model_out.parent.mkdir(parents=True, exist_ok=True)
    preds_df.to_parquet(pred_out, index=False)
    save_tuning_artifact(tuning_out, tuning_payload)
    save_tuning_artifact(metrics_out, metrics_payload)
    joblib.dump(primary_split_models, model_out, compress=3)

    print(
        f"\n[T029 Summary | m3_tuned | dry_run={dry_run}] "
        f"hp_gate={hp_selection['decision']} | selected={selected_feature_set} | "
        f"CV5(3-seed)={tuning_payload['cv_mean_rmsle']:.6f} ± {tuning_payload['cv_std_rmsle']:.6f} | "
        f"Test(seed42)={tuning_payload['local_test_rmsle']:.6f} (MAE={tuning_payload['local_test_mae']:.2f}) | "
        f"refit_trees={tuning_payload['refit_n_estimators']} | "
        f"zero_trunc={all_zero_trunc} | wall={total_wall:.1f}s"
    )
    print(f"Saved tuning JSON: {tuning_out}")
    print(f"Saved predictions: {pred_out} ({len(preds_df):,} rows)")
    print(f"Saved metrics:     {metrics_out}")
    print(f"Saved models:      {model_out}")
    return tuning_payload


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="DS-07 LightGBM Forecast (v4 M0 / v4.1 M1 / M2 / M3)")
    parser.add_argument(
        "--mode",
        choices=("v4", "m1_protocol", "m2_feature_v2", "m3_tuned"),
        default="v4",
        help=(
            "Run legacy v4 Mốc 0 ablation ('v4'), T020 Mốc 1 5-fold protocol ('m1_protocol'), "
            "T024 Mốc 2 Feature v2 + sample_weight ablation ('m2_feature_v2'), or "
            "T029 Mốc 3 Optuna TPE + 3-seed Ablation ('m3_tuned')."
        ),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Output tuning JSON path (defaults to m1/m2/lightgbm_best_params.json).",
    )
    parser.add_argument(
        "--variants",
        nargs="+",
        choices=("x_base", "x_full"),
        default=["x_base", "x_full"],
        help="Feature variants to run in m1_protocol / m2_feature_v2 modes.",
    )
    parser.add_argument(
        "--early-weights",
        nargs="*",
        type=float,
        default=None,
        help="Early-period sample_weight candidates for --mode m2_feature_v2 (default from config.yaml).",
    )
    parser.add_argument(
        "--weight-scope",
        choices=("all", "best"),
        default="all",
        help="Apply early_weights to 'all' variants (2x4 exhaustive) or 'best' unweighted variant.",
    )
    parser.add_argument(
        "--n-trials",
        type=int,
        default=None,
        help="Optuna TPE trial budget for --mode m3_tuned (default from config.yaml: 60).",
    )
    parser.add_argument(
        "--patience",
        type=int,
        default=None,
        help="StopOnPlateau patience (COMPLETE trials) for --mode m3_tuned (default from config.yaml: 15).",
    )
    parser.add_argument(
        "--optuna-variant",
        choices=("x_full", "x_base"),
        default="x_full",
        help="Feature set used for Stage 1 Optuna study in --mode m3_tuned (Decision 1A: x_full).",
    )
    parser.add_argument(
        "--if-tuning-path",
        type=Path,
        default=DEFAULT_IF_TUNING_PATH,
        help="Path to T026 isolation_forest_best_params.json for --mode m3_tuned.",
    )
    parser.add_argument(
        "--m2-path",
        type=Path,
        default=DEFAULT_M2_PATH,
        help="Path to T024 lightgbm_m2_feature_v2.json for reusing seed=42 M2 baseline (Decision 3B).",
    )
    parser.add_argument(
        "--storage",
        type=Path,
        default=DEFAULT_M3_STORAGE_PATH,
        help="SQLite checkpoint path for Optuna study in --mode m3_tuned.",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume an existing Optuna SQLite study in --mode m3_tuned.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Run fast deterministic end-to-end smoke check into data/artifacts/tuning/dry_run_m3/.",
    )
    parser.add_argument(
        "--pred-path",
        type=Path,
        default=DEFAULT_PRED_PATH,
        help="Output predictions Parquet path for --mode m3_tuned.",
    )
    parser.add_argument(
        "--metrics-path",
        type=Path,
        default=DEFAULT_METRICS_PATH,
        help="Output metrics JSON path for --mode m3_tuned.",
    )
    parser.add_argument(
        "--model-path",
        type=Path,
        default=DEFAULT_MODEL_PATH,
        help="Output joblib models path for --mode m3_tuned.",
    )
    args = parser.parse_args()
    if args.mode == "v4":
        run_lgbm_ablation()
    elif args.mode == "m1_protocol":
        run_lgbm_m1_protocol(
            output_path=args.output or DEFAULT_M1_PATH,
            variants=args.variants,
        )
    elif args.mode == "m2_feature_v2":
        run_lgbm_m2_feature_v2(
            output_path=args.output or DEFAULT_M2_PATH,
            variants=args.variants,
            early_weights=args.early_weights,
            weight_scope=args.weight_scope,
        )
    else:
        run_lgbm_m3_tuned(
            tuning_path=args.output or DEFAULT_M3_TUNING_PATH,
            pred_path=args.pred_path,
            metrics_path=args.metrics_path,
            model_path=args.model_path,
            if_tuning_path=args.if_tuning_path,
            m2_path=args.m2_path,
            storage_path=args.storage,
            n_trials=args.n_trials,
            patience=args.patience,
            optuna_variant=args.optuna_variant,
            resume=args.resume,
            dry_run=args.dry_run,
        )
