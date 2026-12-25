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
import inspect
import json
import sys
import time
from collections.abc import Sequence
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


# --- ML v4.1 (T020): Mốc 1 (`m1_protocol`, 5-fold Expanding CV + Refit, Feature v4) ---
_LGBM_RESERVED_KEYS: frozenset[str] = frozenset(
    {"n_estimators", "random_state", "n_jobs", "verbosity"}
)


def _default_lgbm_fit_params() -> dict[str, Any]:
    """Return clean default LightGBM hyperparameters without reserved tree/seed keys."""
    return {k: v for k, v in LGBM_PARAMS.items() if k not in _LGBM_RESERVED_KEYS}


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
) -> dict[str, Any]:
    """Run 5-fold v4.1 protocol (ES on inner_val 32d + exact per-fold Refit + local_test Refit)."""
    from src.models.tuning_utils import (
        compute_local_test_refit_trees,
        fit_lgbm_no_truncation,
        is_zero_truncation_verified,
    )

    if variant_key not in ("x_base", "x_full"):
        raise ValueError(f"Unsupported variant_key={variant_key!r}")

    cv_cfg = cfg["v41"]["cv"]
    cv_folds = get_cv_folds_v41(cfg)
    lt_split = get_local_test_split(cfg)
    horizon = int(cv_cfg["horizon_days"])
    init_trees = int(cv_cfg["init_trees"])
    max_trees_cap = int(cv_cfg["max_trees_cap"])
    early_stop = int(cv_cfg["early_stopping_rounds"])
    refit_folds = tuple(str(f) for f in cv_cfg["refit_local_test_folds"])

    unsup_v41 = cfg["v41"]["unsupervised_v41"]
    n_estimators_if = int(unsup_v41["isolation_forest"]["n_estimators"])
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

    best_iters_by_fold: dict[str, int] = {}
    zero_trunc_by_fold: dict[str, bool] = {}
    per_fold_metrics: dict[str, dict[str, Any]] = {}
    cv_rmsles: list[float] = []
    cv_maes: list[float] = []
    es_fit_sec_total = 0.0
    refit_fit_sec_total = 0.0

    for fold in cv_folds:
        fname = fold["fold_name"]
        ite = pd.Timestamp(fold["inner_train_end"])
        ivs = pd.Timestamp(fold["inner_val_start"])
        ive = pd.Timestamp(fold["inner_val_end"])
        ovs = pd.Timestamp(fold["outer_val_start"])
        ove = pd.Timestamp(fold["outer_val_end"])

        # Phase 1: Fit ES model strictly on inner_train -> inner_val (32d).
        # Unsupervised features (K-Means / IF) fit strictly on date <= inner_train_end.
        if variant_key == "x_full":
            es_frame = build_full_features(
                df=df,
                fit_end_date=ite,
                config=cfg,
                feature_version=feature_version,
                base_df=shared_base,
                score_end_date=ive,
                n_estimators_if=n_estimators_if,
                n_init_km=n_init_km,
            )
        else:
            es_frame = shared_base

        itr_mask = (dates_arr <= ite) & (~is_missing_arr)
        iva_mask = (dates_arr >= ivs) & (dates_arr <= ive) & (~is_missing_arr)
        itr_df = es_frame.loc[itr_mask].copy()
        iva_df = es_frame.loc[iva_mask].copy()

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

        x_itr, (x_iva,), _ = _encode_categoricals(
            itr_df[feat_cols], (iva_df[feat_cols],), cat_cols=cat_cols
        )
        y_itr_log = np.log1p(np.clip(itr_df["sales"].to_numpy(dtype=np.float64), 0.0, None))
        y_iva_log = np.log1p(np.clip(iva_df["sales"].to_numpy(dtype=np.float64), 0.0, None))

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

        # Phase 2: Refit 100% Train (<= inner_val_end) with THIS fold's own best_iter -> score outer_val.
        if variant_key == "x_full":
            rf_frame = build_full_features(
                df=df,
                fit_end_date=ive,
                config=cfg,
                feature_version=feature_version,
                base_df=shared_base,
                n_estimators_if=n_estimators_if,
                n_init_km=n_init_km,
            )
        else:
            rf_frame = shared_base

        tr_mask = (dates_arr <= ive) & (~is_missing_arr)
        ov_mask = (dates_arr >= ovs) & (dates_arr <= ove)
        tr_df = rf_frame.loc[tr_mask].copy()
        ov_df = rf_frame.loc[ov_mask].copy()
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

        x_tr, (x_ov,), _ = _encode_categoricals(
            tr_df[feat_cols], (ov_df[feat_cols],), cat_cols=cat_cols
        )
        y_tr_log = np.log1p(np.clip(tr_df["sales"].to_numpy(dtype=np.float64), 0.0, None))
        y_ov_true = np.clip(ov_df["sales"].to_numpy(dtype=np.float64), 0.0, None)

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
            "n_inner_train_rows": int(len(itr_df)),
            "n_refit_train_rows": int(len(tr_df)),
            "n_outer_val_rows": int(len(ov_df)),
        }
        print(
            f"  [m1_protocol | {variant_label} | {fname}] "
            f"RMSLE={fold_rmsle:.4f} | MAE={fold_mae:.2f} | "
            f"best_iter={best_iter}/{tree_budget} (zero_trunc={zero_trunc_ok}) | "
            f"es={es_sec:.1f}s | refit={rf_sec:.1f}s",
            flush=True,
        )

    # Phase 3: Local test Refit using strict ceil(mean(cv_recent_2, fold_1, fold_2)).
    lt_refit_trees = compute_local_test_refit_trees(best_iters_by_fold, refit_folds=refit_folds)
    lt_train_end = pd.Timestamp(lt_split["train_end"])
    lt_start = pd.Timestamp(lt_split["test_start"])
    lt_end = pd.Timestamp(lt_split["test_end"])

    if variant_key == "x_full":
        lt_frame = build_full_features(
            df=df,
            fit_end_date=lt_train_end,
            config=cfg,
            feature_version=feature_version,
            base_df=shared_base,
            n_estimators_if=n_estimators_if,
            n_init_km=n_init_km,
        )
    else:
        lt_frame = shared_base

    lt_tr_mask = (dates_arr <= lt_train_end) & (~is_missing_arr)
    lt_ev_mask = (dates_arr >= lt_start) & (dates_arr <= lt_end)
    lt_tr_df = lt_frame.loc[lt_tr_mask].copy()
    lt_ev_df = lt_frame.loc[lt_ev_mask].copy()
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

    x_lt_tr, (x_lt_ev,), _ = _encode_categoricals(
        lt_tr_df[feat_cols], (lt_ev_df[feat_cols],), cat_cols=cat_cols
    )
    y_lt_tr_log = np.log1p(np.clip(lt_tr_df["sales"].to_numpy(dtype=np.float64), 0.0, None))
    y_lt_true = np.clip(lt_ev_df["sales"].to_numpy(dtype=np.float64), 0.0, None)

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
    refit_fit_sec_total += lt_sec

    y_lt_pred = np.clip(np.expm1(z_lt), 0.0, None)
    assert np.all(np.isfinite(y_lt_pred)) and bool((y_lt_pred >= 0.0).all())
    lt_rmsle = rmsle(y_lt_true, y_lt_pred)
    lt_mae = mae(y_lt_true, y_lt_pred)

    cv_mean_rmsle, cv_std_rmsle = _mean_std(cv_rmsles)
    cv_mean_mae, cv_std_mae = _mean_std(cv_maes)
    val_2fold_mean_rmsle = (
        float(per_fold_metrics["fold_1"]["rmsle"]) + float(per_fold_metrics["fold_2"]["rmsle"])
    ) / 2.0
    all_zero_trunc = bool(all(zero_trunc_by_fold.values()))

    print(
        f"  [m1_protocol | {variant_label} | local_test] "
        f"RMSLE={lt_rmsle:.4f} | MAE={lt_mae:.2f} | "
        f"refit_trees={lt_refit_trees} (from {list(refit_folds)}) | fit={lt_sec:.1f}s",
        flush=True,
    )
    print(
        f"  --> {variant_label} Summary: CV5={cv_mean_rmsle:.6f} ± {cv_std_rmsle:.6f} | "
        f"Val(f1,f2)={val_2fold_mean_rmsle:.6f} | Test={lt_rmsle:.6f} (MAE={lt_mae:.2f}) | "
        f"zero_trunc={all_zero_trunc}",
        flush=True,
    )

    return {
        "feature_set_name": variant_label,
        "feature_version": feature_version,
        "n_features": len(feat_cols),
        "best_iterations_per_fold": best_iters_by_fold,
        "refit_n_estimators": int(lt_refit_trees),
        "refit_local_test_folds": list(refit_folds),
        "cv_mean_rmsle": round(cv_mean_rmsle, 6),
        "cv_std_rmsle": round(cv_std_rmsle, 6),
        "cv_mean_mae": round(cv_mean_mae, 4),
        "cv_std_mae": round(cv_std_mae, 4),
        "val_2fold_mean_rmsle": round(val_2fold_mean_rmsle, 6),
        "local_test_rmsle": round(lt_rmsle, 6),
        "local_test_mae": round(lt_mae, 4),
        "local_test_fit_seconds": round(lt_sec, 2),
        "local_test_train_rows": int(len(lt_tr_df)),
        "zero_truncation_verified": all_zero_trunc,
        "zero_truncation_per_fold": zero_trunc_by_fold,
        "per_fold_metrics": per_fold_metrics,
        "es_fit_seconds_total": round(es_fit_sec_total, 2),
        "refit_fit_seconds_total": round(refit_fit_sec_total, 2),
    }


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


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="DS-07 LightGBM Forecast (v4 M0 / v4.1 M1)")
    parser.add_argument(
        "--mode",
        choices=("v4", "m1_protocol"),
        default="v4",
        help="Run legacy v4 Mốc 0 ablation ('v4') or T020 Mốc 1 5-fold protocol ('m1_protocol').",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_M1_PATH,
        help="Output JSON path for --mode m1_protocol.",
    )
    parser.add_argument(
        "--variants",
        nargs="+",
        choices=("x_base", "x_full"),
        default=["x_base", "x_full"],
        help="Feature variants to run in --mode m1_protocol.",
    )
    args = parser.parse_args()
    if args.mode == "v4":
        run_lgbm_ablation()
    else:
        run_lgbm_m1_protocol(output_path=args.output, variants=args.variants)
