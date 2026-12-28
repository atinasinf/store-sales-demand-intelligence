"""DS-08, T021, T025 & T030: CatBoost Regressor (M0 v4, M1, M2 v2, M3 Optuna) & Champion.

Owner: TV2 | Reviewer: TV3
Aligned with `config/config.yaml`, `src/features/features_base.py` (DS-05a / T022),
`src/features/features_full.py` (DS-05b / T019), `src/models/validation.py` (DS-01 / T005),
and `src/models/tuning_utils.py` (T006):
  - Mốc 0 (`--milestone m0_v4`): Legacy DS-08 baseline on 2 folds + local_test
    (30 `X_full` v4 features, in-Train 16d inner-val ES, `iterations=1500`), outputting
    `data/artifacts/predictions/catboost.parquet` & `data/artifacts/metrics/catboost.json`.
  - Mốc 1 (`--milestone m1_protocol`): T021 clean protocol upgrade on the same 30
    `X_full` v4 features and default hyperparameters (`depth=6`, `learning_rate=0.08`):
      * 5-fold expanding CV (`cv_season`, `cv_recent_1`, `cv_recent_2`, `fold_1`, `fold_2`)
      * Strict leak-free `build_full_features(..., fit_end_date=inner_train_end)` for ES
      * 32-day `inner_val` + `early_stopping_rounds=100` + `fit_catboost_no_truncation`
        auto-doubling tree budget (`5000 -> 10000 -> 20000`)
      * 100% Train Refit (`<= inner_val_end`) per CV fold using its own `best_iteration`
      * `local_test` Refit (`<= 2017-07-30`) using `ceil(mean(cv_recent_2, fold_1, fold_2))`
      * Saves `data/artifacts/tuning/catboost_m1_protocol.json` without overwriting Mốc 0.
  - Mốc 2 (`--milestone m2_feature_v2`): T025 Feature v2 upgrade (42 `X_full_v2` columns,
    same M1 5-fold CV/Refit protocol and default hyperparameters) + per-fold Train-only
    pre-opening zero filter (`build_train_filter_and_weights`, keeping Store 52 in
    `cv_season` and keeping all `inner_val`/`outer_val`/`local_test` rows intact), saving
    `data/artifacts/tuning/catboost_m2_feature_v2.json` without overwriting M0 or M1.
  - Mốc 3 (`--milestone m3_tuned`): T030 Optuna TPE tuning (`40–50` trials, default config
    `45`, supports `--n-trials 40`, `MedianPruner`, `StopOnPlateau`), FR-004 fold-locked
    IF/KMeans (fit strictly <= `inner_train_end`, scored <= `inner_val_end`, reused for
    CatBoost refit), 3-seed CV verification (`[42, 100, 2026]`) comparing `X_full_v2` (42)
    vs `X_base_v2` (40) via Dual Occam's Razor, objective Champion selection vs LightGBM
    on CV metrics before touching `local_test`, single `local_test` refit on seed 42,
    full SQLite + validation checkpoint `--resume`, and optional Colab/Drive paths.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor, Pool

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.features.features_base import (  # noqa: E402
    build_base_features,
    build_train_filter_and_weights,
    get_base_columns,
)
from src.features.features_full import (  # noqa: E402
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
DEFAULT_PRED_PATH = REPO_ROOT / "data" / "artifacts" / "predictions" / "catboost.parquet"
DEFAULT_METRICS_PATH = REPO_ROOT / "data" / "artifacts" / "metrics" / "catboost.json"
DEFAULT_M1_TUNING_PATH = (
    REPO_ROOT / "data" / "artifacts" / "tuning" / "catboost_m1_protocol.json"
)
DEFAULT_M1_PRED_PATH = (
    REPO_ROOT / "data" / "artifacts" / "predictions" / "catboost_m1_protocol.parquet"
)
DEFAULT_M2_TUNING_PATH = (
    REPO_ROOT / "data" / "artifacts" / "tuning" / "catboost_m2_feature_v2.json"
)
DEFAULT_M2_PRED_PATH = (
    REPO_ROOT / "data" / "artifacts" / "predictions" / "catboost_m2_feature_v2.parquet"
)
DEFAULT_LGBM_METRICS_PATH = REPO_ROOT / "data" / "artifacts" / "metrics" / "lightgbm.json"
DEFAULT_IF_TUNING_PATH = (
    REPO_ROOT / "data" / "artifacts" / "tuning" / "isolation_forest_best_params.json"
)
DEFAULT_KM_TUNING_PATH = (
    REPO_ROOT / "data" / "artifacts" / "tuning" / "kmeans_best_params.json"
)
DEFAULT_M3_TUNING_PATH = (
    REPO_ROOT / "data" / "artifacts" / "tuning" / "catboost_best_params.json"
)
DEFAULT_M3_CHECKPOINT_DIR = REPO_ROOT / "data" / "artifacts" / "tuning" / "checkpoints"
DEFAULT_M3_SMOKE_DIR = DEFAULT_M3_CHECKPOINT_DIR / "catboost_m3_smoke"
DEFAULT_M3_MODEL_PATH = (
    REPO_ROOT / "data" / "artifacts" / "models" / "catboost_champion.cbm"
)

CAT_FEATURES: list[str] = [
    "store_nbr",
    "family",
    "city",
    "state",
    "store_type",
    "ml_cluster_id",
]
PRED_COLUMNS: list[str] = [
    "split_name",
    "date",
    "store_nbr",
    "family",
    "y_true",
    "y_pred",
    "onpromotion",
    "ml_cluster_id",
]
M3_PRED_COLUMNS: list[str] = [
    "split_name",
    "date",
    "store_nbr",
    "family",
    "y_true",
    "y_pred",
]
M3_FOLD_ORDER: tuple[str, ...] = (
    "cv_season",
    "cv_recent_1",
    "cv_recent_2",
    "fold_1",
    "fold_2",
)
M3_VARIANTS: tuple[str, ...] = ("X_full_v2", "X_base_v2")
M3_TIE_BREAK_DELTA: float = 0.0005

MAX_ITERATIONS = 1500
DEPTH = 6
LEARNING_RATE = 0.08
EARLY_STOPPING_ROUNDS = 50
VERBOSE_EVAL = 100
EXPECTED_N_STORES = 54
EXPECTED_N_FAMILIES = 33
EXPECTED_EVAL_ROWS_16D = 16 * EXPECTED_N_STORES * EXPECTED_N_FAMILIES


def _m3_columns(variant: str) -> tuple[list[str], list[str]]:
    """Return allowed feature columns and categorical subset for M3 variants."""
    if variant == "X_base_v2":
        cols = list(get_base_columns("v2"))
        assert len(cols) == 40, f"Expected 40 base v2 columns, got {len(cols)}"
    elif variant == "X_full_v2":
        cols = list(get_full_columns("v2"))
        assert len(cols) == 42, f"Expected 42 full v2 columns, got {len(cols)}"
    else:
        raise ValueError(f"Unsupported M3 variant '{variant}'")
    cats = [c for c in CAT_FEATURES if c in cols]
    expected_cats = 5 if variant == "X_base_v2" else 6
    assert len(cats) == expected_cats, (
        f"Expected {expected_cats} categorical columns for {variant}, got {len(cats)}: {cats}"
    )
    return cols, cats


def _resolve_feature_cols(
    feature_version: str = "v4",
    variant: str | None = None,
) -> tuple[list[str], list[str]]:
    """Resolve feature list and categorical subset; defaults preserve legacy M0/M1/M2."""
    if variant is None:
        cols = list(get_full_columns(feature_version))
        return cols, list(CAT_FEATURES)
    if feature_version != "v2":
        raise ValueError(f"Variant '{variant}' is only supported for feature_version='v2'")
    return _m3_columns(variant)


def _prepare_features(
    df: pd.DataFrame,
    feature_version: str = "v4",
    variant: str | None = None,
) -> pd.DataFrame:
    """Select allowed columns for `feature_version`/`variant` and cast categoricals to str."""
    cols, cats = _resolve_feature_cols(feature_version=feature_version, variant=variant)
    x = df[cols].copy()
    for col in cats:
        x[col] = x[col].astype(str)
    return x


def _device_kwargs(device: str) -> dict[str, Any]:
    """Return CatBoost hardware keyword arguments for CPU or NVIDIA GPU."""
    if device == "gpu":
        return {"task_type": "GPU", "gpu_ram_part": 0.80}
    if device == "cpu":
        return {}
    raise ValueError(f"Unsupported device '{device}'; expected 'cpu' or 'gpu'")


def _make_model(seed: int, device: str = "cpu") -> CatBoostRegressor:
    """Instantiate CatBoostRegressor with locked DS-08 hyperparameters."""
    return CatBoostRegressor(
        iterations=MAX_ITERATIONS,
        depth=DEPTH,
        learning_rate=LEARNING_RATE,
        loss_function="RMSE",
        random_seed=int(seed),
        early_stopping_rounds=EARLY_STOPPING_ROUNDS,
        thread_count=-1,
        verbose=VERBOSE_EVAL,
        allow_writing_files=False,
        **_device_kwargs(device),
    )


def _make_catboost_pool(
    df: pd.DataFrame,
    feature_version: str = "v4",
    sample_weight: np.ndarray | None = None,
    variant: str | None = None,
) -> Pool:
    """Build a CatBoost Pool on `log1p(sales)` with string-cast categoricals and optional weights."""
    _, cats = _resolve_feature_cols(feature_version=feature_version, variant=variant)
    x = _prepare_features(df, feature_version=feature_version, variant=variant)
    y_log = np.log1p(np.clip(df["sales"].to_numpy(dtype=float), 0.0, None))
    if sample_weight is not None:
        assert len(sample_weight) == len(df), (
            f"sample_weight length {len(sample_weight)} != rows {len(df)}"
        )
        assert bool(np.isfinite(sample_weight).all()), "Non-finite sample_weight!"
        assert bool((sample_weight > 0).all()), "Non-positive sample_weight!"
    return Pool(data=x, label=y_log, cat_features=cats, weight=sample_weight)


def _validate_feature_schema(feature_version: str) -> list[str]:
    """Verify exact feature count and ban leakage-prone or non-feature columns."""
    expected_base_counts = {"v4": 28, "v2": 40}
    expected_full_counts = {"v4": 30, "v2": 42}
    if feature_version not in expected_full_counts:
        raise ValueError(f"Unsupported feature_version '{feature_version}'")

    base_cols = get_base_columns(feature_version)
    full_cols = get_full_columns(feature_version)
    assert len(base_cols) == expected_base_counts[feature_version], (
        f"Expected {expected_base_counts[feature_version]} base cols for {feature_version}, "
        f"got {len(base_cols)}"
    )
    assert len(full_cols) == expected_full_counts[feature_version], (
        f"Expected {expected_full_counts[feature_version]} full cols for {feature_version}, "
        f"got {len(full_cols)}"
    )

    banned = {
        "promo_lead_1",
        "transactions_day",
        "is_anomaly_day",
        "dcoilwtico_ffill",
        "is_missing_day",
        "first_positive_sale_date",
        "sample_weight",
        "orig_cluster_kaggle",
    }
    assert banned.isdisjoint(full_cols), f"Banned columns in {feature_version}: {banned & set(full_cols)}"
    if feature_version == "v2":
        assert "is_event_clean" in full_cols, "Missing 'is_event_clean' in Feature v2!"
        assert "is_event" not in full_cols, "Legacy 'is_event' must be replaced in Feature v2!"
    return full_cols


def _prepare_training_subset(
    train_df: pd.DataFrame,
    feature_version: str,
    filter_pre_opening: bool = True,
    use_time_decay: bool = False,
    early_weight: float = 0.4,
) -> tuple[pd.DataFrame, np.ndarray | None]:
    """Apply Train-only pre-opening zero filter (v2) and align sample weights if enabled."""
    if feature_version == "v4":
        return train_df, None
    if feature_version != "v2":
        raise ValueError(f"Unsupported feature_version '{feature_version}'")

    keep, weights = build_train_filter_and_weights(
        train_df=train_df,
        filter_pre_opening=filter_pre_opening,
        use_time_decay=use_time_decay,
        early_weight=early_weight,
    )
    assert keep.index.equals(train_df.index), "Train filter mask index mismatch!"
    filtered_train = train_df.loc[keep]
    filtered_weights = weights[keep.to_numpy(dtype=bool)] if use_time_decay else None

    assert len(filtered_train) > 0, "Training subset became empty after pre-opening filter!"
    if filtered_weights is not None:
        assert len(filtered_weights) == len(filtered_train)
        assert bool(np.isfinite(filtered_weights).all())
        assert bool((filtered_weights > 0).all())
    return filtered_train, filtered_weights


def _predict_and_score(
    model: CatBoostRegressor,
    eval_df: pd.DataFrame,
    split_name: str,
    feature_version: str = "v4",
    variant: str | None = None,
    compact_6col: bool = False,
) -> tuple[pd.DataFrame, float, float]:
    """Predict on `eval_df`, invert `log1p`, assert validity, and score RMSLE/MAE."""
    x_eval = _prepare_features(eval_df, feature_version=feature_version, variant=variant)
    y_true = np.clip(eval_df["sales"].to_numpy(dtype=float), 0.0, None)
    y_pred_log = model.predict(x_eval)
    y_pred = np.clip(np.expm1(y_pred_log), 0.0, None)

    assert bool((y_pred >= 0.0).all()), f"Negative predictions in '{split_name}'"
    assert bool(np.isfinite(y_pred).all()), f"Non-finite predictions in '{split_name}'"

    split_rmsle = rmsle(y_true, y_pred)
    split_mae = mae(y_true, y_pred)

    data: dict[str, Any] = {
        "split_name": split_name,
        "date": pd.to_datetime(eval_df["date"]).astype("datetime64[ns]"),
        "store_nbr": eval_df["store_nbr"].astype(np.int64),
        "family": eval_df["family"].astype(str),
        "y_true": y_true,
        "y_pred": y_pred,
    }
    if not compact_6col:
        data["onpromotion"] = eval_df["onpromotion"].to_numpy()
        data["ml_cluster_id"] = eval_df["ml_cluster_id"].astype(np.int64)
    return pd.DataFrame(data), float(split_rmsle), float(split_mae)


def _load_dataset_and_base(
    dataset_path: str | Path,
    cfg: dict[str, Any],
    feature_version: str = "v4",
) -> tuple[pd.DataFrame, pd.DataFrame, np.ndarray]:
    """Load `ml_base_dataset.parquet`, sort canonically, build `X_base`, verify alignment."""
    raw_df = pd.read_parquet(dataset_path)
    raw_df["date"] = pd.to_datetime(raw_df["date"]).astype("datetime64[ns]")
    raw_df = raw_df.sort_values(
        ["store_nbr", "family", "date"], kind="mergesort"
    ).reset_index(drop=True)

    base_df = build_base_features(raw_df, cfg, feature_version=feature_version)
    assert (raw_df["store_nbr"].to_numpy() == base_df["store_nbr"].to_numpy()).all()
    assert (raw_df["family"].to_numpy() == base_df["family"].to_numpy()).all()
    assert (
        pd.to_datetime(raw_df["date"]).to_numpy()
        == pd.to_datetime(base_df["date"]).to_numpy()
    ).all()
    is_missing_arr = raw_df["is_missing_day"].fillna(False).to_numpy(dtype=bool)
    return raw_df, base_df, is_missing_arr


def _train_single_split(
    full_df: pd.DataFrame,
    is_missing_arr: np.ndarray,
    cfg: dict[str, Any],
    split_name: str,
    seed: int,
    horizon: int,
    device: str = "cpu",
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Train and evaluate CatBoost on one Mốc 0 split using ~is_missing_day and inner-val ES."""
    dates_ts = pd.to_datetime(full_df["date"])
    train_mask, eval_mask = get_split_masks(dates_ts, cfg, split_name)

    train_clean_mask = train_mask.to_numpy(dtype=bool) & (~is_missing_arr)
    train_df = full_df.loc[train_clean_mask]
    eval_df = full_df.loc[eval_mask]

    expected_eval_rows = horizon * EXPECTED_N_STORES * EXPECTED_N_FAMILIES
    assert len(eval_df) == expected_eval_rows, (
        f"Expected {expected_eval_rows} eval rows in '{split_name}', got {len(eval_df)}"
    )

    # Strict in-Train chronological early-stopping split (last `horizon` days <= train_end)
    tr_dates = pd.to_datetime(train_df["date"])
    train_end = pd.Timestamp(cfg["splits"][split_name]["train_end"])
    inner_val_start = train_end - pd.Timedelta(days=horizon - 1)
    inner_tr_mask = tr_dates < inner_val_start
    inner_va_mask = (tr_dates >= inner_val_start) & (tr_dates <= train_end)
    assert tr_dates[inner_tr_mask].max() < tr_dates[inner_va_mask].min()
    assert tr_dates[inner_va_mask].max() <= train_end

    x_inner_tr = _prepare_features(train_df.loc[inner_tr_mask])
    y_inner_tr_log = np.log1p(
        np.clip(train_df.loc[inner_tr_mask, "sales"].to_numpy(dtype=float), 0.0, None)
    )
    x_inner_va = _prepare_features(train_df.loc[inner_va_mask])
    y_inner_va_log = np.log1p(
        np.clip(train_df.loc[inner_va_mask, "sales"].to_numpy(dtype=float), 0.0, None)
    )

    model = _make_model(seed=seed, device=device)

    t0 = time.perf_counter()
    model.fit(
        x_inner_tr,
        y_inner_tr_log,
        cat_features=CAT_FEATURES,
        eval_set=(x_inner_va, y_inner_va_log),
        use_best_model=True,
    )
    fit_seconds = float(time.perf_counter() - t0)

    raw_best = model.get_best_iteration()
    best_iter = int(raw_best) + 1 if raw_best is not None and raw_best >= 0 else MAX_ITERATIONS

    pred_out, split_rmsle, split_mae = _predict_and_score(
        model, eval_df, split_name=split_name, feature_version="v4"
    )
    split_metrics = {
        "rmsle": round(split_rmsle, 6),
        "mae": round(split_mae, 6),
        "fit_seconds": round(fit_seconds, 4),
        "best_iteration": int(best_iter),
        "n_train_rows": int(len(train_df)),
        "n_eval_rows": int(len(pred_out)),
    }
    return pred_out, split_metrics


def _fit_catboost_refit(
    params: dict[str, Any],
    refit_pool: Pool,
    n_trees: int,
    seed: int,
    device: str = "cpu",
) -> CatBoostRegressor:
    """Fit CatBoost on 100% Train with fixed `iterations` (no eval_set / early stopping)."""
    model = CatBoostRegressor(
        **params,
        iterations=int(n_trees),
        random_seed=int(seed),
        thread_count=-1,
        verbose=VERBOSE_EVAL,
        allow_writing_files=False,
        **_device_kwargs(device),
    )
    model.fit(refit_pool)
    return model


def _build_unsupervised_params(cfg: dict[str, Any]) -> dict[str, Any]:
    """Read fixed M1 unsupervised parameters from config."""
    iso_cfg = cfg["unsupervised"]["isolation_forest"]
    km_cfg = (
        cfg.get("v41", {})
        .get("unsupervised_v41", {})
        .get("kmeans", cfg["unsupervised"]["kmeans"])
    )
    return {
        "contamination": float(iso_cfg["contamination"]),
        "n_estimators_if": int(
            cfg.get("v41", {}).get("unsupervised_v41", {}).get("isolation_forest", {}).get("n_estimators", 500)
        ),
        "max_samples_if": 256,
        "n_init_km": int(km_cfg.get("n_init", 100)),
    }


def _run_catboost_cv_fold_v41(
    raw_df: pd.DataFrame,
    base_df: pd.DataFrame,
    is_missing_arr: np.ndarray,
    cfg: dict[str, Any],
    fold: dict[str, Any],
    base_params: dict[str, Any],
    unsup_params: dict[str, Any],
    feature_version: str = "v4",
    use_time_decay: bool = False,
    early_weight: float = 0.4,
    seed: int = 42,
    device: str = "cpu",
    dry_run: bool = False,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Run one v4.1 5-fold CV split: leak-free inner ES -> 100% Train Refit -> outer_val eval."""
    fold_name = str(fold["fold_name"])
    cv_cfg = cfg["v41"]["cv"]
    expected_inner_val_rows = int(cv_cfg["inner_val_days"]) * EXPECTED_N_STORES * EXPECTED_N_FAMILIES
    expected_outer_val_rows = int(cv_cfg["horizon_days"]) * EXPECTED_N_STORES * EXPECTED_N_FAMILIES
    filter_pre_opening = feature_version == "v2"

    # Stage A: Early Stopping on inner_train -> inner_val (unsupervised fit <= inner_train_end)
    full_es = build_full_features(
        df=raw_df,
        fit_end_date=fold["inner_train_end"],
        config=cfg,
        feature_version=feature_version,
        base_df=base_df,
        **unsup_params,
    )
    es_dates = pd.to_datetime(full_es["date"])
    train_start = pd.Timestamp(fold["train_start"])
    inner_train_end = pd.Timestamp(fold["inner_train_end"])
    inner_val_start = pd.Timestamp(fold["inner_val_start"])
    inner_val_end = pd.Timestamp(fold["inner_val_end"])

    inner_train_mask = (es_dates >= train_start) & (es_dates <= inner_train_end) & (~is_missing_arr)
    inner_val_mask = (es_dates >= inner_val_start) & (es_dates <= inner_val_end)
    assert int(inner_val_mask.sum()) == expected_inner_val_rows, (
        f"Expected {expected_inner_val_rows} inner_val rows in '{fold_name}', got {int(inner_val_mask.sum())}"
    )

    inner_train_raw = full_es.loc[inner_train_mask]
    n_inner_train_before = int(len(inner_train_raw))
    inner_train_df, inner_weights = _prepare_training_subset(
        train_df=inner_train_raw,
        feature_version=feature_version,
        filter_pre_opening=filter_pre_opening,
        use_time_decay=use_time_decay,
        early_weight=early_weight,
    )
    n_inner_train_after = int(len(inner_train_df))
    store52_inner_rows = int((inner_train_df["store_nbr"] == 52).sum())

    train_pool = _make_catboost_pool(
        inner_train_df, feature_version=feature_version, sample_weight=inner_weights
    )
    eval_pool = _make_catboost_pool(full_es.loc[inner_val_mask], feature_version=feature_version)
    n_inner_val_rows = int(inner_val_mask.sum())
    del full_es, inner_train_raw, inner_train_df, inner_weights
    gc.collect()

    if dry_run:
        best_iter = 1
        tree_budget = int(cv_cfg["init_trees"])
        verified = True
        es_seconds = 0.0
    else:
        from src.models.tuning_utils import (
            fit_catboost_no_truncation,
            is_zero_truncation_verified,
        )

        es_params = {**base_params, **_device_kwargs(device)}
        t_es = time.perf_counter()
        model_es, best_iter = fit_catboost_no_truncation(
            params=es_params,
            train_pool=train_pool,
            eval_pool=eval_pool,
            init_trees=int(cv_cfg["init_trees"]),
            max_trees_cap=int(cv_cfg["max_trees_cap"]),
            early_stop=int(cv_cfg["early_stopping_rounds"]),
            random_seed=seed,
        )
        es_seconds = float(time.perf_counter() - t_es)
        tree_budget = int(model_es.get_param("iterations"))
        verified = is_zero_truncation_verified(
            model_es, best_iter, early_stop=int(cv_cfg["early_stopping_rounds"])
        )
        del model_es

    del train_pool, eval_pool
    gc.collect()

    if not dry_run:
        print(
            f"  [{fold_name}] ES done: best_iter={best_iter}/{tree_budget} | "
            f"verified={verified} | inner_train={n_inner_train_before:,}->{n_inner_train_after:,} | "
            f"es_time={es_seconds:.2f}s"
        )
    if not verified:
        failed_metrics = {
            "fold_name": fold_name,
            "best_iteration": int(best_iter),
            "tree_budget": int(tree_budget),
            "refit_n_estimators": None,
            "rmsle": None,
            "mae": None,
            "n_inner_train_rows_before_filter": n_inner_train_before,
            "n_inner_train_rows": n_inner_train_after,
            "n_inner_train_rows_removed": n_inner_train_before - n_inner_train_after,
            "n_inner_val_rows": n_inner_val_rows,
            "n_train_rows_before_filter": None,
            "n_train_rows": None,
            "n_train_rows_removed": None,
            "n_eval_rows": 0,
            "es_seconds": float(es_seconds),
            "refit_seconds": 0.0,
            "fit_seconds": float(es_seconds),
            "zero_truncation_verified": False,
        }
        return pd.DataFrame(columns=PRED_COLUMNS), failed_metrics

    # Stage B: 100% Train Refit up to inner_val_end (recompute pre-opening filter!) -> evaluate outer_val
    full_refit = build_full_features(
        df=raw_df,
        fit_end_date=fold["inner_val_end"],
        config=cfg,
        feature_version=feature_version,
        base_df=base_df,
        **unsup_params,
    )
    refit_dates = pd.to_datetime(full_refit["date"])
    outer_val_start = pd.Timestamp(fold["outer_val_start"])
    outer_val_end = pd.Timestamp(fold["outer_val_end"])

    refit_mask = (refit_dates >= train_start) & (refit_dates <= inner_val_end) & (~is_missing_arr)
    outer_val_mask = (refit_dates >= outer_val_start) & (refit_dates <= outer_val_end)
    assert int(outer_val_mask.sum()) == expected_outer_val_rows, (
        f"Expected {expected_outer_val_rows} outer_val rows in '{fold_name}', got {int(outer_val_mask.sum())}"
    )

    refit_raw = full_refit.loc[refit_mask]
    n_refit_before = int(len(refit_raw))
    refit_df, refit_weights = _prepare_training_subset(
        train_df=refit_raw,
        feature_version=feature_version,
        filter_pre_opening=filter_pre_opening,
        use_time_decay=use_time_decay,
        early_weight=early_weight,
    )
    n_refit_after = int(len(refit_df))
    store52_refit_rows = int((refit_df["store_nbr"] == 52).sum())

    refit_pool = _make_catboost_pool(
        refit_df, feature_version=feature_version, sample_weight=refit_weights
    )
    outer_df = full_refit.loc[outer_val_mask].copy()
    del full_refit, refit_raw, refit_df, refit_weights
    gc.collect()

    if dry_run:
        outer_x = _prepare_features(outer_df, feature_version=feature_version)
        assert outer_x.shape == (expected_outer_val_rows, len(get_full_columns(feature_version)))
        refit_seconds = 0.0
        fold_rmsle: float | None = None
        fold_mae: float | None = None
        outer_pred = pd.DataFrame(columns=PRED_COLUMNS)
        n_eval_rows = int(len(outer_df))
        print(
            f"  [DRY-RUN {fold_name}] inner_train={n_inner_train_before:,}->{n_inner_train_after:,} "
            f"(Store52={store52_inner_rows:,}) | inner_val={n_inner_val_rows:,} | "
            f"refit={n_refit_before:,}->{n_refit_after:,} (Store52={store52_refit_rows:,}) | "
            f"outer_val={n_eval_rows:,} | cols={outer_x.shape[1]}"
        )
        del outer_x
    else:
        t_rf = time.perf_counter()
        refit_model = _fit_catboost_refit(
            params=base_params,
            refit_pool=refit_pool,
            n_trees=best_iter,
            seed=seed,
            device=device,
        )
        refit_seconds = float(time.perf_counter() - t_rf)

        outer_pred, fold_rmsle, fold_mae = _predict_and_score(
            refit_model, outer_df, split_name=fold_name, feature_version=feature_version
        )
        assert len(outer_pred) == expected_outer_val_rows
        n_eval_rows = int(len(outer_pred))
        del refit_model

    del refit_pool, outer_df
    gc.collect()

    fold_metrics = {
        "fold_name": fold_name,
        "best_iteration": int(best_iter),
        "tree_budget": int(tree_budget),
        "refit_n_estimators": int(best_iter),
        "rmsle": None if fold_rmsle is None else float(fold_rmsle),
        "mae": None if fold_mae is None else float(fold_mae),
        "n_inner_train_rows_before_filter": n_inner_train_before,
        "n_inner_train_rows": n_inner_train_after,
        "n_inner_train_rows_removed": n_inner_train_before - n_inner_train_after,
        "n_inner_val_rows": n_inner_val_rows,
        "n_train_rows_before_filter": n_refit_before,
        "n_train_rows": n_refit_after,
        "n_train_rows_removed": n_refit_before - n_refit_after,
        "n_eval_rows": n_eval_rows,
        "store52_inner_train_rows": store52_inner_rows,
        "store52_refit_rows": store52_refit_rows,
        "es_seconds": float(es_seconds),
        "refit_seconds": float(refit_seconds),
        "fit_seconds": float(es_seconds + refit_seconds),
        "zero_truncation_verified": bool(verified),
    }
    return outer_pred, fold_metrics


def _run_catboost_local_test_v41(
    raw_df: pd.DataFrame,
    base_df: pd.DataFrame,
    is_missing_arr: np.ndarray,
    cfg: dict[str, Any],
    lt_split: dict[str, Any],
    base_params: dict[str, Any],
    unsup_params: dict[str, Any],
    local_test_trees: int,
    refit_folds: list[str],
    feature_version: str = "v4",
    use_time_decay: bool = False,
    early_weight: float = 0.4,
    seed: int = 42,
    device: str = "cpu",
    dry_run: bool = False,
    variant: str | None = None,
    compact_6col: bool = False,
    model_out: str | Path | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Train final v4.1 CatBoost Refit on <= local_test.train_end and score local_test once."""
    expected_lt_rows = int(lt_split["horizon_days"]) * EXPECTED_N_STORES * EXPECTED_N_FAMILIES
    filter_pre_opening = feature_version == "v2"
    use_base_only = variant == "X_base_v2"
    expected_cols, _ = _resolve_feature_cols(feature_version=feature_version, variant=variant)
    pred_cols = M3_PRED_COLUMNS if compact_6col else PRED_COLUMNS

    if use_base_only:
        full_lt = base_df
    else:
        full_lt = build_full_features(
            df=raw_df,
            fit_end_date=lt_split["train_end"],
            config=cfg,
            feature_version=feature_version,
            base_df=base_df,
            **unsup_params,
        )
    lt_dates = pd.to_datetime(full_lt["date"])
    train_start = pd.Timestamp(lt_split["train_start"])
    train_end = pd.Timestamp(lt_split["train_end"])
    test_start = pd.Timestamp(lt_split["test_start"])
    test_end = pd.Timestamp(lt_split["test_end"])

    lt_train_mask = (lt_dates >= train_start) & (lt_dates <= train_end) & (~is_missing_arr)
    lt_eval_mask = (lt_dates >= test_start) & (lt_dates <= test_end)
    assert int(lt_eval_mask.sum()) == expected_lt_rows, (
        f"Expected {expected_lt_rows} local_test rows, got {int(lt_eval_mask.sum())}"
    )

    lt_train_raw = full_lt.loc[lt_train_mask]
    n_train_before = int(len(lt_train_raw))
    lt_train_df, lt_weights = _prepare_training_subset(
        train_df=lt_train_raw,
        feature_version=feature_version,
        filter_pre_opening=filter_pre_opening,
        use_time_decay=use_time_decay,
        early_weight=early_weight,
    )
    n_train_after = int(len(lt_train_df))
    store52_lt_rows = int((lt_train_df["store_nbr"] == 52).sum())

    lt_pool = _make_catboost_pool(
        lt_train_df,
        feature_version=feature_version,
        sample_weight=lt_weights,
        variant=variant,
    )
    lt_eval_df = full_lt.loc[lt_eval_mask].copy()
    if not use_base_only:
        del full_lt
    del lt_train_raw, lt_train_df, lt_weights
    gc.collect()

    saved_model_path: str | None = None
    model_reload_max_abs_diff: float | None = None

    if dry_run:
        lt_x = _prepare_features(lt_eval_df, feature_version=feature_version, variant=variant)
        assert lt_x.shape == (expected_lt_rows, len(expected_cols))
        lt_fit_seconds = 0.0
        lt_rmsle: float | None = None
        lt_mae: float | None = None
        lt_pred = pd.DataFrame(columns=pred_cols)
        n_eval_rows = int(len(lt_eval_df))
        print(
            f"  [DRY-RUN local_test] train={n_train_before:,}->{n_train_after:,} "
            f"(Store52={store52_lt_rows:,}) | eval={n_eval_rows:,} | cols={lt_x.shape[1]}"
        )
        del lt_x
    else:
        t_lt = time.perf_counter()
        lt_model = _fit_catboost_refit(
            params=base_params,
            refit_pool=lt_pool,
            n_trees=local_test_trees,
            seed=seed,
            device=device,
        )
        lt_fit_seconds = float(time.perf_counter() - t_lt)

        lt_pred, lt_rmsle, lt_mae = _predict_and_score(
            lt_model,
            lt_eval_df,
            split_name="local_test",
            feature_version=feature_version,
            variant=variant,
            compact_6col=compact_6col,
        )
        assert len(lt_pred) == expected_lt_rows
        n_eval_rows = int(len(lt_pred))

        if model_out is not None:
            m_out = Path(model_out)
            m_out.parent.mkdir(parents=True, exist_ok=True)
            m_tmp = m_out.with_suffix(m_out.suffix + ".tmp")
            lt_model.save_model(str(m_tmp))
            os.replace(m_tmp, m_out)
            saved_model_path = str(m_out)

            # Verify reloaded model reproduces predictions on a fixed slice.
            sample_eval = lt_eval_df.iloc[: min(64, len(lt_eval_df))]
            x_sample = _prepare_features(
                sample_eval, feature_version=feature_version, variant=variant
            )
            reloaded = CatBoostRegressor()
            reloaded.load_model(str(m_out))
            pred_reload = np.clip(np.expm1(reloaded.predict(x_sample)), 0.0, None)
            pred_orig = lt_pred["y_pred"].to_numpy()[: len(sample_eval)]
            model_reload_max_abs_diff = float(np.max(np.abs(pred_reload - pred_orig)))
            del reloaded, x_sample

        del lt_model

    del lt_pool, lt_eval_df
    gc.collect()

    lt_metrics: dict[str, Any] = {
        "fold_name": "local_test",
        "train_start": str(lt_split["train_start"]),
        "train_end": str(lt_split["train_end"]),
        "test_start": str(lt_split["test_start"]),
        "test_end": str(lt_split["test_end"]),
        "refit_folds": list(refit_folds),
        "refit_n_estimators": int(local_test_trees),
        "rmsle": None if lt_rmsle is None else float(lt_rmsle),
        "mae": None if lt_mae is None else float(lt_mae),
        "n_train_rows_before_filter": n_train_before,
        "n_train_rows": n_train_after,
        "n_train_rows_removed": n_train_before - n_train_after,
        "n_eval_rows": n_eval_rows,
        "store52_train_rows": store52_lt_rows,
        "fit_seconds": float(lt_fit_seconds),
    }
    if saved_model_path is not None:
        lt_metrics["saved_model_path"] = saved_model_path
        lt_metrics["model_reload_max_abs_diff"] = model_reload_max_abs_diff
    return lt_pred, lt_metrics


def select_champion_model(
    catboost_metrics_path: str | Path = DEFAULT_METRICS_PATH,
    lightgbm_metrics_path: str | Path = DEFAULT_LGBM_METRICS_PATH,
) -> dict[str, Any] | None:
    """Compare CatBoost vs LightGBM metrics and select the Champion Model if both exist."""
    cb_path = Path(catboost_metrics_path)
    lgb_path = Path(lightgbm_metrics_path)
    if not cb_path.exists() or not lgb_path.exists():
        return None

    cb = json.loads(cb_path.read_text(encoding="utf-8"))
    lgb = json.loads(lgb_path.read_text(encoding="utf-8"))

    def _get(m: dict[str, Any], flat_key: str, nested_path: tuple[str, str]) -> float:
        if flat_key in m and m[flat_key] is not None:
            return float(m[flat_key])
        return float(m[nested_path[0]][nested_path[1]])

    cb_f1 = _get(cb, "val_f1_rmsle", ("fold_1", "rmsle"))
    cb_f2 = _get(cb, "val_f2_rmsle", ("fold_2", "rmsle"))
    cb_val_rmsle = float(cb.get("val_mean_rmsle", (cb_f1 + cb_f2) / 2.0))
    cb_f1_mae = _get(cb, "val_f1_mae", ("fold_1", "mae"))
    cb_f2_mae = _get(cb, "val_f2_mae", ("fold_2", "mae"))
    cb_val_mae = (cb_f1_mae + cb_f2_mae) / 2.0
    cb_fit = float(cb["fit_seconds"])
    cb_test_rmsle = _get(cb, "test_rmsle", ("local_test", "rmsle"))

    lgb_f1 = _get(lgb, "val_f1_rmsle", ("fold_1", "rmsle"))
    lgb_f2 = _get(lgb, "val_f2_rmsle", ("fold_2", "rmsle"))
    lgb_val_rmsle = float(lgb.get("val_mean_rmsle", (lgb_f1 + lgb_f2) / 2.0))
    lgb_f1_mae = _get(lgb, "val_f1_mae", ("fold_1", "mae"))
    lgb_f2_mae = _get(lgb, "val_f2_mae", ("fold_2", "mae"))
    lgb_val_mae = (lgb_f1_mae + lgb_f2_mae) / 2.0
    lgb_fit = float(lgb["fit_seconds"])
    lgb_test_rmsle = _get(lgb, "test_rmsle", ("local_test", "rmsle"))

    # Selection hierarchy: 1) Lower val_mean_rmsle, 2) Lower val_mean_mae (tie within 1e-4), 3) Faster fit
    if abs(cb_val_rmsle - lgb_val_rmsle) > 1e-4:
        champion = "catboost" if cb_val_rmsle < lgb_val_rmsle else "lightgbm"
        reason = "lower validation mean RMSLE"
    elif abs(cb_val_mae - lgb_val_mae) > 1e-4:
        champion = "catboost" if cb_val_mae < lgb_val_mae else "lightgbm"
        reason = "nearly tied validation RMSLE; lower validation mean MAE"
    else:
        champion = "catboost" if cb_fit < lgb_fit else "lightgbm"
        reason = "nearly tied validation RMSLE and MAE; faster training time"

    return {
        "champion_model": champion,
        "reason": reason,
        "lightgbm": {
            "val_f1_rmsle": lgb_f1,
            "val_f2_rmsle": lgb_f2,
            "val_mean_rmsle": lgb_val_rmsle,
            "val_mean_mae": lgb_val_mae,
            "fit_seconds": lgb_fit,
            "test_rmsle": lgb_test_rmsle,
        },
        "catboost": {
            "val_f1_rmsle": cb_f1,
            "val_f2_rmsle": cb_f2,
            "val_mean_rmsle": cb_val_rmsle,
            "val_mean_mae": cb_val_mae,
            "fit_seconds": cb_fit,
            "test_rmsle": cb_test_rmsle,
        },
    }


def _finalize_predictions_frame(
    split_frames: list[pd.DataFrame],
    expected_rows: int,
    artifact_label: str,
) -> pd.DataFrame:
    """Concatenate, canonically sort, and validate prediction rows."""
    preds_df = (
        pd.concat(split_frames, ignore_index=True)[PRED_COLUMNS]
        .sort_values(["split_name", "date", "store_nbr", "family"], kind="mergesort")
        .reset_index(drop=True)
    )
    assert len(preds_df) == expected_rows, (
        f"Expected {expected_rows:,} prediction rows in {artifact_label}, got {len(preds_df):,}"
    )
    assert int(preds_df.isna().sum().sum()) == 0, f"NaNs found in {artifact_label}!"
    assert not preds_df.duplicated(subset=["split_name", "date", "store_nbr", "family"]).any(), (
        f"Duplicate keys found in {artifact_label}!"
    )
    return preds_df


def run_catboost(
    config_path: str | Path = DEFAULT_CONFIG_PATH,
    dataset_path: str | Path = DEFAULT_DATASET_PATH,
    pred_path: str | Path = DEFAULT_PRED_PATH,
    metrics_path: str | Path = DEFAULT_METRICS_PATH,
    device: str = "cpu",
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Run DS-08 Mốc 0 CatBoost across fold_1, fold_2, and local_test and save artifacts."""
    cfg = load_config(config_path)
    seed = int(cfg["project"]["random_seed"])
    horizon = int(cfg["forecast"]["horizon"])

    t_total = time.perf_counter()
    raw_df, base_df, is_missing_arr = _load_dataset_and_base(
        dataset_path, cfg, feature_version="v4"
    )

    split_frames: list[pd.DataFrame] = []
    split_metrics: dict[str, dict[str, Any]] = {}

    for split_name in EVAL_SPLITS:
        print(f"\n=== [DS-08 CatBoost M0] Building X_full & training '{split_name}' ({device}) ===")
        full_df = build_full_features(raw_df, cfg, split_name=split_name, base_df=base_df)
        pred_df, sm = _train_single_split(
            full_df=full_df,
            is_missing_arr=is_missing_arr,
            cfg=cfg,
            split_name=split_name,
            seed=seed,
            horizon=horizon,
            device=device,
        )
        split_frames.append(pred_df)
        split_metrics[split_name] = sm

        print(
            f"[{split_name}] train_rows={sm['n_train_rows']:,} | eval_rows={len(pred_df):,} | "
            f"RMSLE={sm['rmsle']:.4f} | MAE={sm['mae']:.4f} | "
            f"best_iter={sm['best_iteration']} | fit={sm['fit_seconds']:.2f}s"
        )

    total_fit_seconds = float(
        sum(split_metrics[s]["fit_seconds"] for s in EVAL_SPLITS)
    )
    total_wall_seconds = float(time.perf_counter() - t_total)

    expected_rows = len(EVAL_SPLITS) * horizon * EXPECTED_N_STORES * EXPECTED_N_FAMILIES
    preds_df = _finalize_predictions_frame(split_frames, expected_rows, "catboost.parquet")

    val_mean_rmsle = (split_metrics["fold_1"]["rmsle"] + split_metrics["fold_2"]["rmsle"]) / 2.0
    val_mean_mae = (split_metrics["fold_1"]["mae"] + split_metrics["fold_2"]["mae"]) / 2.0

    metrics: dict[str, Any] = {
        "model": "catboost",
        "random_seed": seed,
        "early_stopping_protocol": "in_train_last_16d_no_missing_day",
        "val_f1_rmsle": split_metrics["fold_1"]["rmsle"],
        "val_f2_rmsle": split_metrics["fold_2"]["rmsle"],
        "val_mean_rmsle": round(val_mean_rmsle, 6),
        "val_f1_mae": split_metrics["fold_1"]["mae"],
        "val_f2_mae": split_metrics["fold_2"]["mae"],
        "val_mean_mae": round(val_mean_mae, 6),
        "test_rmsle": split_metrics["local_test"]["rmsle"],
        "test_mae": split_metrics["local_test"]["mae"],
        "fit_seconds": round(total_fit_seconds, 4),
        "wall_seconds": round(total_wall_seconds, 4),
        "fold_1": split_metrics["fold_1"],
        "fold_2": split_metrics["fold_2"],
        "local_test": split_metrics["local_test"],
    }

    pred_out = Path(pred_path)
    metrics_out = Path(metrics_path)
    pred_out.parent.mkdir(parents=True, exist_ok=True)
    metrics_out.parent.mkdir(parents=True, exist_ok=True)

    preds_df.to_parquet(pred_out, index=False)
    metrics_out.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    return preds_df, metrics


def _run_catboost_v41_protocol(
    milestone: str,
    config_path: str | Path = DEFAULT_CONFIG_PATH,
    dataset_path: str | Path = DEFAULT_DATASET_PATH,
    tuning_path: str | Path | None = None,
    pred_path: str | Path | None = None,
    device: str = "cpu",
    dry_run: bool = False,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Shared orchestrator for T021 (`m1_protocol`) and T025 (`m2_feature_v2`)."""
    expected_versions = {
        "m1_protocol": "v4",
        "m2_feature_v2": "v2",
    }
    default_tuning_paths = {
        "m1_protocol": DEFAULT_M1_TUNING_PATH,
        "m2_feature_v2": DEFAULT_M2_TUNING_PATH,
    }
    task_tags = {
        "m1_protocol": "T021 CatBoost M1",
        "m2_feature_v2": "T025 CatBoost M2",
    }
    if milestone not in expected_versions:
        raise ValueError(
            f"Unsupported v4.1 protocol milestone '{milestone}'; expected one of {tuple(expected_versions)}"
        )

    from src.models.tuning_utils import (
        compute_local_test_refit_trees,
        save_tuning_artifact,
    )

    cfg = load_config(config_path)
    cv_cfg = cfg["v41"]["cv"]
    tuning_cfg = cfg["v41"]["tuning"]
    folds = get_cv_folds_v41(cfg)
    lt_split = get_local_test_split(cfg)

    seed = int(tuning_cfg["seed"])
    feature_version = str(
        cfg["v41"]["milestones"]["feature_version_by_milestone"][milestone]
    )
    if feature_version != expected_versions[milestone]:
        raise ValueError(
            f"Milestone '{milestone}' requires feature_version='{expected_versions[milestone]}', "
            f"got '{feature_version}'"
        )

    full_cols = _validate_feature_schema(feature_version)
    feature_set = "X_full_v2" if feature_version == "v2" else "X_full"
    v2_cfg = cfg["v41"]["features_v2"]
    use_time_decay = (
        feature_version == "v2" and bool(v2_cfg["time_decay_weight"]["enabled"])
    )
    early_weight = 0.4
    filter_pre_opening = feature_version == "v2"
    out_tuning_path = (
        default_tuning_paths[milestone] if tuning_path is None else Path(tuning_path)
    )
    tag = task_tags[milestone]

    base_params: dict[str, Any] = {
        "depth": DEPTH,
        "learning_rate": LEARNING_RATE,
        "loss_function": "RMSE",
    }
    unsup_params = _build_unsupervised_params(cfg)

    print(
        f"[{tag}] milestone={milestone} | feature_version={feature_version} | "
        f"feature_set={feature_set} | n_features={len(full_cols)} | device={device} | "
        f"filter_pre_opening={filter_pre_opening} | use_time_decay={use_time_decay} | "
        f"dry_run={dry_run}"
    )

    t_total = time.perf_counter()
    raw_df, base_df, is_missing_arr = _load_dataset_and_base(
        dataset_path, cfg, feature_version=feature_version
    )
    assert int(raw_df["store_nbr"].nunique()) == EXPECTED_N_STORES
    assert int(raw_df["family"].nunique()) == EXPECTED_N_FAMILIES

    fold_frames: list[pd.DataFrame] = []
    fold_results: dict[str, dict[str, Any]] = {}
    best_iterations: dict[str, int] = {}
    fold_rmsles: list[float] = []
    fold_maes: list[float] = []

    def _abort_on_truncation(failed_fold_names: list[str]) -> None:
        diag_path = out_tuning_path.with_name(f"{out_tuning_path.stem}_diagnostic.json")
        diag_payload: dict[str, Any] = {
            "status": "aborted_zero_truncation_failed",
            "aborted_model_name": "catboost",
            "aborted_milestone": milestone,
            "feature_version": feature_version,
            "feature_set": feature_set,
            "seed": seed,
            "device": device,
            "best_params": base_params,
            "unsupervised_params": unsup_params,
            "training_policy": {
                "filter_pre_opening": filter_pre_opening,
                "use_time_decay": use_time_decay,
                "early_weight": early_weight if use_time_decay else None,
            },
            "n_features": len(full_cols),
            "failed_folds": failed_fold_names,
            "best_iterations_per_fold": best_iterations,
            "zero_truncation_verified": False,
            "total_wall_seconds": round(float(time.perf_counter() - t_total), 4),
            "folds": fold_results,
        }
        save_tuning_artifact(diag_path, diag_payload)
        raise RuntimeError(
            f"{tag} aborted before local_test: zero_truncation_verified=False "
            f"on fold(s) {failed_fold_names}. Diagnostic saved to {diag_path}"
        )

    for idx, fold in enumerate(folds, start=1):
        fold_name = str(fold["fold_name"])
        mode_note = "DRY-RUN" if dry_run else f"device={device}"
        print(
            f"\n=== [{tag} | {idx}/{len(folds)}] '{fold_name}' "
            f"(ES <= {fold['inner_train_end']} -> Refit <= {fold['inner_val_end']} -> "
            f"Outer {fold['outer_val_start']}..{fold['outer_val_end']}, {mode_note}) ==="
        )
        outer_pred, fm = _run_catboost_cv_fold_v41(
            raw_df=raw_df,
            base_df=base_df,
            is_missing_arr=is_missing_arr,
            cfg=cfg,
            fold=fold,
            base_params=base_params,
            unsup_params=unsup_params,
            feature_version=feature_version,
            use_time_decay=use_time_decay,
            early_weight=early_weight,
            seed=seed,
            device=device,
            dry_run=dry_run,
        )
        fold_results[fold_name] = fm
        best_iterations[fold_name] = int(fm["best_iteration"])
        if not dry_run:
            if not bool(fm["zero_truncation_verified"]):
                _abort_on_truncation([fold_name])

            fold_frames.append(outer_pred)
            fold_rmsles.append(float(fm["rmsle"]))
            fold_maes.append(float(fm["mae"]))

            print(
                f"[{fold_name}] best_iter={fm['best_iteration']}/{fm['tree_budget']} | "
                f"verified={fm['zero_truncation_verified']} | "
                f"train={fm['n_train_rows_before_filter']:,}->{fm['n_train_rows']:,} | "
                f"RMSLE={fm['rmsle']:.6f} | MAE={fm['mae']:.4f} | fit={fm['fit_seconds']:.2f}s"
            )

    if not dry_run:
        failed_folds = [
            name for name, res in fold_results.items() if not bool(res["zero_truncation_verified"])
        ]
        if failed_folds or len(fold_results) != len(folds):
            _abort_on_truncation(failed_folds)

    refit_folds = [str(f) for f in cv_cfg["refit_local_test_folds"]]
    local_test_trees = (
        1
        if dry_run
        else compute_local_test_refit_trees(best_iterations, refit_folds=refit_folds)
    )
    print(
        f"\n=== [{tag} | local_test] Refit <= {lt_split['train_end']} "
        f"({'DRY-RUN' if dry_run else f'{local_test_trees} trees from {refit_folds}, device={device}'}) ==="
    )
    lt_pred, lt_metrics = _run_catboost_local_test_v41(
        raw_df=raw_df,
        base_df=base_df,
        is_missing_arr=is_missing_arr,
        cfg=cfg,
        lt_split=lt_split,
        base_params=base_params,
        unsup_params=unsup_params,
        local_test_trees=local_test_trees,
        refit_folds=refit_folds,
        feature_version=feature_version,
        use_time_decay=use_time_decay,
        early_weight=early_weight,
        seed=seed,
        device=device,
        dry_run=dry_run,
    )

    total_wall_seconds = float(time.perf_counter() - t_total)
    if dry_run:
        dry_payload: dict[str, Any] = {
            "dry_run": True,
            "model_name": "catboost",
            "milestone": milestone,
            "feature_version": feature_version,
            "feature_set": feature_set,
            "n_features": len(full_cols),
            "training_policy": {
                "filter_pre_opening": filter_pre_opening,
                "use_time_decay": use_time_decay,
                "early_weight": early_weight if use_time_decay else None,
            },
            "total_wall_seconds": round(total_wall_seconds, 4),
            "folds": fold_results,
            "local_test": lt_metrics,
        }
        return pd.DataFrame(columns=PRED_COLUMNS), dry_payload

    print(
        f"[local_test] trees={local_test_trees} | "
        f"train={lt_metrics['n_train_rows_before_filter']:,}->{lt_metrics['n_train_rows']:,} | "
        f"RMSLE={lt_metrics['rmsle']:.6f} | MAE={lt_metrics['mae']:.4f} | "
        f"fit={lt_metrics['fit_seconds']:.2f}s"
    )

    pred_label = f"catboost_{milestone}.parquet"
    all_preds = _finalize_predictions_frame(
        [*fold_frames, lt_pred],
        expected_rows=(len(folds) + 1) * EXPECTED_EVAL_ROWS_16D,
        artifact_label=pred_label,
    )

    cv_mean_rmsle = float(np.mean(fold_rmsles))
    cv_std_rmsle = float(np.std(fold_rmsles, ddof=0))
    cv_mean_mae = float(np.mean(fold_maes))

    payload: dict[str, Any] = {
        "model_name": "catboost",
        "milestone": milestone,
        "feature_version": feature_version,
        "feature_set": feature_set,
        "seed": seed,
        "device": device,
        "best_params": base_params,
        "unsupervised_params": unsup_params,
        "training_policy": {
            "filter_pre_opening": filter_pre_opening,
            "use_time_decay": use_time_decay,
            "early_weight": early_weight if use_time_decay else None,
        },
        "n_features": len(full_cols),
        "best_iterations_per_fold": best_iterations,
        "refit_n_estimators": int(local_test_trees),
        "cv_mean_rmsle": cv_mean_rmsle,
        "cv_std_rmsle": cv_std_rmsle,
        "cv_mean_mae": cv_mean_mae,
        "local_test_rmsle": float(lt_metrics["rmsle"]),
        "local_test_mae": float(lt_metrics["mae"]),
        "param_importances": {},
        "zero_truncation_verified": (
            len(fold_results) == len(folds)
            and all(bool(f["zero_truncation_verified"]) for f in fold_results.values())
        ),
        "total_wall_seconds": round(total_wall_seconds, 4),
        "folds": fold_results,
        "local_test": lt_metrics,
    }
    save_tuning_artifact(out_tuning_path, payload)

    if pred_path is not None:
        p_out = Path(pred_path)
        p_out.parent.mkdir(parents=True, exist_ok=True)
        all_preds.to_parquet(p_out, index=False)

    return all_preds, payload


def run_catboost_m1_protocol(
    config_path: str | Path = DEFAULT_CONFIG_PATH,
    dataset_path: str | Path = DEFAULT_DATASET_PATH,
    tuning_path: str | Path = DEFAULT_M1_TUNING_PATH,
    pred_path: str | Path | None = None,
    device: str = "cpu",
    dry_run: bool = False,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Run T021 CatBoost Mốc 1 across 5-fold CV + Refit + local_test without touching Mốc 0."""
    return _run_catboost_v41_protocol(
        milestone="m1_protocol",
        config_path=config_path,
        dataset_path=dataset_path,
        tuning_path=tuning_path,
        pred_path=pred_path,
        device=device,
        dry_run=dry_run,
    )


def run_catboost_m2_feature_v2(
    config_path: str | Path = DEFAULT_CONFIG_PATH,
    dataset_path: str | Path = DEFAULT_DATASET_PATH,
    tuning_path: str | Path = DEFAULT_M2_TUNING_PATH,
    pred_path: str | Path | None = None,
    device: str = "cpu",
    dry_run: bool = False,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Run T025 CatBoost Mốc 2 (Feature v2 + Train pre-opening filter) without touching M0/M1."""
    return _run_catboost_v41_protocol(
        milestone="m2_feature_v2",
        config_path=config_path,
        dataset_path=dataset_path,
        tuning_path=tuning_path,
        pred_path=pred_path,
        device=device,
        dry_run=dry_run,
    )


# ---------------------------------------------------------------------------
# T030: CatBoost Mốc 3 — Optuna TPE, FR-004 fold-locked cache, 3-seed CV
# verification, Dual Occam's Razor feature selection, Champion selection,
# single local_test refit, and crash-safe checkpoint/resume (local & Colab Pro).
# ---------------------------------------------------------------------------


def _atomic_write_json(path: str | Path, payload: dict[str, Any]) -> None:
    """Write JSON strictly (no NaN/Inf) via temp file + atomic replace."""
    from src.models.tuning_utils import save_tuning_artifact

    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(out.suffix + ".tmp")
    save_tuning_artifact(tmp, payload)
    os.replace(tmp, out)


def _atomic_write_parquet(path: str | Path, df: pd.DataFrame) -> None:
    """Write Parquet via temp file + atomic replace."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(out.suffix + ".tmp")
    df.to_parquet(tmp, index=False)
    os.replace(tmp, out)


def _is_finite_number(val: Any) -> bool:
    """Return True iff `val` is a non-bool finite real number."""
    return (
        not isinstance(val, bool)
        and isinstance(val, (int, float, np.integer, np.floating))
        and bool(np.isfinite(float(val)))
    )


def _sqlite_url(db_path: Path) -> str:
    """Build cross-platform SQLAlchemy SQLite URL."""
    return f"sqlite:///{db_path.resolve().as_posix()}"


def _resolve_m3_paths(output_root: str | Path | None = None) -> dict[str, Path]:
    """Resolve M3 output & checkpoint paths under local repo or custom Colab/Drive root."""
    if output_root is None:
        base = REPO_ROOT / "data" / "artifacts"
    else:
        base = Path(output_root)
    tuning_dir = base / "tuning"
    ckpt_dir = tuning_dir / "checkpoints"
    return {
        "base": base,
        "tuning_path": tuning_dir / "catboost_best_params.json",
        "metrics_path": base / "metrics" / "catboost.json",
        "pred_path": base / "predictions" / "catboost.parquet",
        "model_path": base / "models" / "catboost_champion.cbm",
        "checkpoint_dir": ckpt_dir,
        "smoke_dir": ckpt_dir / "catboost_m3_smoke",
        "optuna_db": ckpt_dir / "catboost_m3_optuna.db",
        "validation_ckpt": ckpt_dir / "catboost_m3_validation.json",
        "progress_ckpt": ckpt_dir / "catboost_m3_progress.json",
        "staging_dir": ckpt_dir / "catboost_m3_staging",
        "pred_cache_dir": ckpt_dir / "catboost_m3_fold_preds",
        "trial_log": ckpt_dir / "catboost_m3_trials.jsonl",
    }


def _load_m3_unsupervised_params(
    cfg: dict[str, Any],
    if_tuning_path: str | Path = DEFAULT_IF_TUNING_PATH,
    km_tuning_path: str | Path | None = DEFAULT_KM_TUNING_PATH,
    require_t026: bool = True,
    require_t027: bool = False,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Validate and load T026 IF params + optionally cross-check T027 KMeans artifact."""
    if_cfg_v41 = cfg["v41"]["unsupervised_v41"]["isolation_forest"]
    km_cfg_v41 = cfg["v41"]["unsupervised_v41"]["kmeans"]

    allowed_contam = {float(v) for v in if_cfg_v41["contamination_candidates"]}
    allowed_ms = {int(v) for v in if_cfg_v41["max_samples_candidates"]}
    expected_n_est = int(if_cfg_v41["n_estimators"])

    if_path = Path(if_tuning_path)
    if not if_path.is_file():
        if require_t026:
            raise FileNotFoundError(
                f"Missing required T026 artifact: {if_path}. "
                "Do not fall back silently to contamination=0.01 for M3."
            )
        unsup = {
            "contamination": float(cfg["unsupervised"]["isolation_forest"]["contamination"]),
            "n_estimators_if": expected_n_est,
            "max_samples_if": 256,
            "n_init_km": int(km_cfg_v41["n_init"]),
        }
        return unsup, {"if_source": "config_fallback", "from_t026_artifact": False}

    if_payload = json.loads(if_path.read_text(encoding="utf-8"))
    if if_payload.get("model_name") != "isolation_forest":
        raise ValueError(
            f"Invalid T026 model_name: {if_payload.get('model_name')!r}"
        )
    if "best_params" not in if_payload or not isinstance(if_payload["best_params"], dict):
        raise ValueError("Invalid T026 payload: missing dict 'best_params'")

    bp = if_payload["best_params"]
    contamination = float(bp["contamination"])
    max_samples = int(bp["max_samples"])
    n_estimators = int(bp.get("n_estimators", expected_n_est))

    if contamination not in allowed_contam:
        raise ValueError(
            f"T026 contamination={contamination} not in allowed {sorted(allowed_contam)}"
        )
    if max_samples not in allowed_ms:
        raise ValueError(
            f"T026 max_samples={max_samples} not in allowed {sorted(allowed_ms)}"
        )
    if n_estimators != expected_n_est:
        raise ValueError(
            f"T026 n_estimators={n_estimators} != config {expected_n_est}"
        )

    unsup_params = {
        "contamination": contamination,
        "n_estimators_if": n_estimators,
        "max_samples_if": max_samples,
        "n_init_km": int(km_cfg_v41["n_init"]),
    }

    km_meta: dict[str, Any] = {
        "t027_artifact_found": False,
        "n_init_km": int(km_cfg_v41["n_init"]),
        "k_candidates": [int(k) for k in km_cfg_v41["k_candidates"]],
        "min_cluster_size": int(km_cfg_v41["min_cluster_size"]),
    }
    if km_tuning_path is not None:
        kp = Path(km_tuning_path)
        if kp.is_file():
            km_payload = json.loads(kp.read_text(encoding="utf-8"))
            if km_payload.get("model_name") != "kmeans":
                raise ValueError(f"Invalid T027 model_name: {km_payload.get('model_name')!r}")
            km_meta["t027_artifact_found"] = True
            km_meta["t027_path"] = str(kp)
            km_meta["t027_best_params"] = km_payload.get("best_params")
        elif require_t027:
            raise FileNotFoundError(
                f"Missing T027 artifact: {kp}. Request from TV3 or run "
                "`python -m src.features.clustering --mode v41`."
            )

    meta = {
        "if_source": str(if_path),
        "if_milestone": if_payload.get("milestone"),
        "from_t026_artifact": True,
        "active_for_x_full_v2": dict(unsup_params),
        "kmeans_note": (
            "features_full.py selects K dynamically per cutoff using config "
            "k_candidates/n_init/min_cluster_size (never injects global clusters)."
        ),
        **km_meta,
    }
    return unsup_params, meta


def _suggest_catboost_m3_params(trial: Any, device: str) -> dict[str, Any]:
    """Suggest CatBoost M3 hyperparameters strictly per v4.1 spec (GPU omits `rsm`)."""
    p: dict[str, Any] = {
        "loss_function": "RMSE",
        "learning_rate": trial.suggest_float("learning_rate", 0.02, 0.10, log=True),
        "depth": trial.suggest_int("depth", 5, 9),
        "l2_leaf_reg": trial.suggest_float("l2_leaf_reg", 1.0, 30.0, log=True),
        "random_strength": trial.suggest_float("random_strength", 0.2, 5.0, log=True),
        "bootstrap_type": trial.suggest_categorical(
            "bootstrap_type", ["Bayesian", "Bernoulli"]
        ),
        "border_count": trial.suggest_categorical("border_count", [128, 254]),
        "one_hot_max_size": trial.suggest_categorical("one_hot_max_size", [2, 10, 35]),
    }
    if p["bootstrap_type"] == "Bayesian":
        p["bagging_temperature"] = trial.suggest_float("bagging_temperature", 0.0, 2.0)
    else:
        p["subsample"] = trial.suggest_float("subsample", 0.65, 1.0)
    if device == "cpu":
        p["rsm"] = trial.suggest_float("rsm", 0.6, 1.0)
    elif device != "gpu":
        raise ValueError(f"Unsupported device '{device}'; expected 'cpu' or 'gpu'")
    return p


def _params_from_trial(trial: Any, device: str) -> dict[str, Any]:
    """Reconstruct complete CatBoost fit params from a FrozenTrial (restoring RMSE)."""
    if "fit_params" in trial.user_attrs and isinstance(trial.user_attrs["fit_params"], dict):
        p = dict(trial.user_attrs["fit_params"])
        p["loss_function"] = "RMSE"
        if device == "gpu":
            p.pop("rsm", None)
        return p
    p = {"loss_function": "RMSE", **dict(trial.params)}
    if device == "gpu":
        p.pop("rsm", None)
    return p


def _compute_m3_run_signature(
    dataset_path: str | Path,
    cfg: dict[str, Any],
    folds: list[dict[str, Any]],
    unsup_params: dict[str, Any],
    device: str,
    target_trials: int,
    seed: int,
    n_rows: int,
    smoke_test: bool = False,
) -> str:
    """Compute deterministic SHA-256 signature locking data, config, protocol & device."""
    ds_path = Path(dataset_path)
    ds_stat = ds_path.stat() if ds_path.exists() else None
    payload = {
        "schema": "catboost_m3_v41_fr004_v1",
        "dataset_name": ds_path.name,
        "dataset_size": int(ds_stat.st_size) if ds_stat is not None else None,
        "n_rows": int(n_rows),
        "feature_version": "v2",
        "cv_protocol": "fr004_frozen_inner_train_unsup_score_to_inner_val_end",
        "folds": [
            {
                "fold_name": f["fold_name"],
                "train_start": str(f["train_start"]),
                "inner_train_end": str(f["inner_train_end"]),
                "inner_val_start": str(f["inner_val_start"]),
                "inner_val_end": str(f["inner_val_end"]),
                "outer_val_start": str(f["outer_val_start"]),
                "outer_val_end": str(f["outer_val_end"]),
            }
            for f in folds
        ],
        "ablation_seeds": [int(s) for s in cfg["project"]["ablation_seeds"]],
        "cv_cfg": dict(cfg["v41"]["cv"]),
        "unsup_params": dict(unsup_params),
        "search_space": "cb_m3_lr0.02-0.10_d5-9_l2_1-30_rs0.2-5_bs_bc128-254_oh2-10-35",
        "device": str(device),
        "target_trials": int(target_trials),
        "optuna_seed": int(seed),
        "smoke_test": bool(smoke_test),
    }
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()[:24]


def _prepare_m3_folds(
    raw_df: pd.DataFrame,
    base_df: pd.DataFrame,
    is_missing_arr: np.ndarray,
    cfg: dict[str, Any],
    folds: list[dict[str, Any]],
    unsup_params: dict[str, Any],
    include_full: bool = True,
    expected_inner_val_rows: int | None = None,
    expected_outer_val_rows: int | None = None,
) -> dict[str, dict[str, Any]]:
    """Build RAM-compact fold masks + FR-004 frozen IF/KMeans arrays once per fold."""
    cv_cfg = cfg["v41"]["cv"]
    exp_inner = (
        int(cv_cfg["inner_val_days"]) * EXPECTED_N_STORES * EXPECTED_N_FAMILIES
        if expected_inner_val_rows is None
        else int(expected_inner_val_rows)
    )
    exp_outer = (
        int(cv_cfg["horizon_days"]) * EXPECTED_N_STORES * EXPECTED_N_FAMILIES
        if expected_outer_val_rows is None
        else int(expected_outer_val_rows)
    )
    dates = pd.to_datetime(base_df["date"])
    keys = ["store_nbr", "family", "date"]
    cache: dict[str, dict[str, Any]] = {}

    for fold in folds:
        fold_name = str(fold["fold_name"])
        train_start = pd.Timestamp(fold["train_start"])
        inner_train_end = pd.Timestamp(fold["inner_train_end"])
        inner_val_start = pd.Timestamp(fold["inner_val_start"])
        inner_val_end = pd.Timestamp(fold["inner_val_end"])
        outer_val_start = pd.Timestamp(fold["outer_val_start"])
        outer_val_end = pd.Timestamp(fold["outer_val_end"])

        inner_train_raw_mask = (
            (dates >= train_start) & (dates <= inner_train_end) & (~is_missing_arr)
        ).to_numpy(dtype=bool)
        inner_val_mask = (
            (dates >= inner_val_start) & (dates <= inner_val_end)
        ).to_numpy(dtype=bool)
        refit_raw_mask = (
            (dates >= train_start) & (dates <= inner_val_end) & (~is_missing_arr)
        ).to_numpy(dtype=bool)
        outer_val_mask = (
            (dates >= outer_val_start) & (dates <= outer_val_end)
        ).to_numpy(dtype=bool)

        assert int(inner_val_mask.sum()) == exp_inner, (
            f"Expected {exp_inner} inner_val rows in '{fold_name}', got {int(inner_val_mask.sum())}"
        )
        assert int(outer_val_mask.sum()) == exp_outer, (
            f"Expected {exp_outer} outer_val rows in '{fold_name}', got {int(outer_val_mask.sum())}"
        )

        # Compute pre-opening filter independently for inner_train and refit train (FR-005).
        inner_idx = np.flatnonzero(inner_train_raw_mask)
        inner_keep, _ = build_train_filter_and_weights(
            train_df=base_df.iloc[inner_idx],
            filter_pre_opening=True,
            use_time_decay=False,
        )
        inner_train_idx = inner_idx[inner_keep.to_numpy(dtype=bool)]

        refit_idx = np.flatnonzero(refit_raw_mask)
        refit_keep, _ = build_train_filter_and_weights(
            train_df=base_df.iloc[refit_idx],
            filter_pre_opening=True,
            use_time_decay=False,
        )
        refit_train_idx = refit_idx[refit_keep.to_numpy(dtype=bool)]

        store52_inner = int((base_df["store_nbr"].to_numpy()[inner_train_idx] == 52).sum())
        store52_refit = int((base_df["store_nbr"].to_numpy()[refit_train_idx] == 52).sum())

        entry: dict[str, Any] = {
            "fold_name": fold_name,
            "inner_train_idx": inner_train_idx,
            "inner_val_idx": np.flatnonzero(inner_val_mask),
            "refit_train_idx": refit_train_idx,
            "outer_val_idx": np.flatnonzero(outer_val_mask),
            "n_inner_train_before": int(len(inner_idx)),
            "n_inner_train_after": int(len(inner_train_idx)),
            "n_inner_val": int(inner_val_mask.sum()),
            "n_refit_before": int(len(refit_idx)),
            "n_refit_after": int(len(refit_train_idx)),
            "n_outer_val": int(outer_val_mask.sum()),
            "store52_inner_train_rows": store52_inner,
            "store52_refit_rows": store52_refit,
            "unsup_fit_end_date": str(fold["inner_train_end"]),
            "unsup_score_end_date": str(fold["inner_val_end"]),
            "cluster": None,
            "anomaly": None,
        }

        if include_full:
            # FR-004: IF & K-Means fit STRICTLY <= inner_train_end; score flags <= inner_val_end.
            t_fe = time.perf_counter()
            full_df = build_full_features(
                df=raw_df,
                fit_end_date=fold["inner_train_end"],
                score_end_date=fold["inner_val_end"],
                config=cfg,
                feature_version="v2",
                base_df=base_df,
                **unsup_params,
            )
            pd.testing.assert_frame_equal(
                full_df[keys].reset_index(drop=True),
                base_df[keys].reset_index(drop=True),
                check_dtype=False,
            )
            entry["cluster"] = full_df["ml_cluster_id"].to_numpy(dtype=np.int64, copy=True)
            entry["anomaly"] = full_df["anomaly_cnt_28d"].to_numpy(dtype=np.float64, copy=True)
            entry["full_build_seconds"] = float(time.perf_counter() - t_fe)
            del full_df
            gc.collect()

        cache[fold_name] = entry
        print(
            f"  [Cache {fold_name}] inner_train={entry['n_inner_train_before']:,}->"
            f"{entry['n_inner_train_after']:,} (S52={store52_inner:,}) | "
            f"inner_val={entry['n_inner_val']:,} | "
            f"refit={entry['n_refit_before']:,}->{entry['n_refit_after']:,} (S52={store52_refit:,}) | "
            f"outer_val={entry['n_outer_val']:,}"
            + (
                f" | fe_time={entry['full_build_seconds']:.1f}s"
                if include_full
                else ""
            )
        )
    return cache


def _slice_fold_frame(
    base_df: pd.DataFrame,
    fold_cache: dict[str, Any],
    idx_key: str,
    variant: str,
) -> pd.DataFrame:
    """Slice `base_df` by row indices and attach cached IF/KMeans arrays for `X_full_v2`."""
    idx = fold_cache[idx_key]
    sub = base_df.iloc[idx].copy()
    if variant == "X_full_v2":
        if fold_cache["cluster"] is None or fold_cache["anomaly"] is None:
            raise RuntimeError(
                f"Fold cache '{fold_cache['fold_name']}' is missing X_full_v2 arrays."
            )
        sub["ml_cluster_id"] = fold_cache["cluster"][idx]
        sub["anomaly_cnt_28d"] = fold_cache["anomaly"][idx]
    elif variant != "X_base_v2":
        raise ValueError(f"Unsupported M3 variant '{variant}'")
    return sub


def _make_m3_es_pools(
    base_df: pd.DataFrame,
    fold_cache: dict[str, Any],
    variant: str,
) -> tuple[Pool, Pool, pd.DataFrame]:
    """Create (train_pool, inner_val_pool, outer_val_df) for one M3 fold."""
    train_df = _slice_fold_frame(base_df, fold_cache, "inner_train_idx", variant)
    val_df = _slice_fold_frame(base_df, fold_cache, "inner_val_idx", variant)
    outer_df = _slice_fold_frame(base_df, fold_cache, "outer_val_idx", variant)

    train_pool = _make_catboost_pool(train_df, feature_version="v2", variant=variant)
    val_pool = _make_catboost_pool(val_df, feature_version="v2", variant=variant)
    del train_df, val_df
    return train_pool, val_pool, outer_df


def _replay_stop_on_plateau(study: Any, plateau: Any) -> bool:
    """Replay COMPLETE finite trials in trial-number order; return True if already stopped."""
    import optuna

    plateau.best = float("inf")
    plateau.stale = 0
    ordered = sorted(study.trials, key=lambda t: int(t.number))
    for trial in ordered:
        if (
            trial.state == optuna.trial.TrialState.COMPLETE
            and trial.value is not None
            and np.isfinite(trial.value)
        ):
            value = float(trial.value)
            improved = (
                (plateau.best - value > 0.0)
                if plateau.min_delta == 0.0
                else (plateau.best - value >= plateau.min_delta)
            )
            if improved:
                plateau.best = value
                plateau.stale = 0
            else:
                plateau.stale += 1
    return bool(plateau.stale >= plateau.patience)


def _reusable_es(
    best_trial: Any,
    params: dict[str, Any],
    run_signature: str,
    folds: list[dict[str, Any]],
    cv_cfg: dict[str, Any],
    variant: str,
    model_seed: int,
) -> tuple[dict[str, int], dict[str, int]] | None:
    """Validate strict reuse of winning Optuna trial's 5 best_iterations for X_full_v2 seed 42."""
    import optuna

    if best_trial is None or variant != "X_full_v2" or int(model_seed) != 42:
        return None
    if (
        best_trial.state != optuna.trial.TrialState.COMPLETE
        or best_trial.value is None
        or not np.isfinite(best_trial.value)
    ):
        return None

    attrs = best_trial.user_attrs
    fold_names = {str(f["fold_name"]) for f in folds}
    iters = attrs.get("best_iterations_per_fold", {})
    caps = attrs.get("tree_budgets", {})
    fold_scores = attrs.get("fold_scores", [])
    early_stop = int(cv_cfg["early_stopping_rounds"])
    init_trees = int(cv_cfg["init_trees"])
    max_cap = int(cv_cfg["max_trees_cap"])
    allowed_caps = set()
    cur = init_trees
    while cur < max_cap:
        allowed_caps.add(cur)
        cur = min(cur * 2, max_cap)
    allowed_caps.add(max_cap)

    if (
        attrs.get("zero_truncation_verified") is not True
        or attrs.get("variant") != variant
        or int(attrs.get("model_seed", -1)) != int(model_seed)
        or attrs.get("run_signature") != run_signature
        or attrs.get("fit_params") != params
        or set(iters) != fold_names
        or set(caps) != fold_names
        or len(fold_scores) != len(fold_names)
        or not all(_is_finite_number(s) for s in fold_scores)
    ):
        return None

    for name in fold_names:
        n_val = iters[name]
        c_val = caps[name]
        if (
            isinstance(n_val, bool)
            or not isinstance(n_val, (int, np.integer))
            or isinstance(c_val, bool)
            or not isinstance(c_val, (int, np.integer))
        ):
            return None
        if int(c_val) not in allowed_caps:
            return None
        if not (0 < int(n_val) < int(c_val) - early_stop):
            return None

    return (
        {k: int(iters[k]) for k in M3_FOLD_ORDER if k in iters},
        {k: int(caps[k]) for k in M3_FOLD_ORDER if k in caps},
    )


def _select_best_complete_trial(study: Any, folds: list[dict[str, Any]]) -> Any:
    """Return lowest-objective COMPLETE trial verified on all 5 folds with zero truncation."""
    import optuna

    fold_names = {str(f["fold_name"]) for f in folds}
    valid = []
    for t in study.trials:
        if (
            t.state == optuna.trial.TrialState.COMPLETE
            and t.value is not None
            and np.isfinite(t.value)
            and t.user_attrs.get("zero_truncation_verified") is True
            and set(t.user_attrs.get("best_iterations_per_fold", {})) == fold_names
            and len(t.user_attrs.get("fold_scores", [])) == len(fold_names)
        ):
            valid.append(t)
    if not valid:
        raise RuntimeError(
            "No valid COMPLETE verified Optuna trial found with all 5 folds completed."
        )
    return min(valid, key=lambda t: float(t.value))


def _run_catboost_m3_optuna_study(
    base_df: pd.DataFrame,
    fold_caches: dict[str, dict[str, Any]],
    folds: list[dict[str, Any]],
    cfg: dict[str, Any],
    paths: dict[str, Path],
    run_signature: str,
    device: str,
    target_trials: int,
    resume: bool,
    smoke_test: bool = False,
) -> tuple[Any, Any, dict[str, Any], dict[str, Any]]:
    """Run or resume Optuna TPE study on X_full_v2 (5 folds, seed 42, n_jobs=1)."""
    import optuna
    from src.models.tuning_utils import (
        StopOnPlateau,
        fit_catboost_no_truncation,
        is_zero_truncation_verified,
        report_and_maybe_prune,
    )

    cv_cfg = cfg["v41"]["cv"]
    tune_cfg = cfg["v41"]["tuning"]
    seed = int(tune_cfg["seed"])
    early_stop = int(cv_cfg["early_stopping_rounds"])
    init_trees = int(cv_cfg["init_trees"])
    max_cap = int(cv_cfg["max_trees_cap"])
    patience = int(tune_cfg["catboost_plateau_patience"])
    min_delta = float(tune_cfg["plateau_min_delta"])

    db_path = paths["optuna_db"]
    db_path.parent.mkdir(parents=True, exist_ok=True)
    if db_path.exists() and not resume:
        raise FileExistsError(
            f"Optuna DB already exists at {db_path}. Pass --resume to continue "
            "or remove/rename the old DB intentionally before starting fresh."
        )

    study_name = (
        f"catboost_m3_smoke_{device}" if smoke_test else f"catboost_m3_v41_full_{device}"
    )
    study = optuna.create_study(
        study_name=study_name,
        storage=_sqlite_url(db_path),
        direction="minimize",
        sampler=optuna.samplers.TPESampler(seed=seed),
        pruner=optuna.pruners.MedianPruner(n_startup_trials=5, n_warmup_steps=1),
        load_if_exists=resume,
    )

    stored_sig = study.user_attrs.get("run_signature")
    if stored_sig is not None and stored_sig != run_signature:
        raise ValueError(
            f"Optuna study run_signature mismatch: stored={stored_sig} != current={run_signature}. "
            "Refusing to mix incompatible protocols/data/configs."
        )
    if stored_sig is None:
        study.set_user_attr("run_signature", run_signature)
        study.set_user_attr("configured_trials", int(tune_cfg["catboost_trials"]))
        study.set_user_attr("target_trials", int(target_trials))
        study.set_user_attr("device", str(device))

    plateau = StopOnPlateau(patience=patience, min_delta=min_delta)
    already_plateaued = _replay_stop_on_plateau(study, plateau) if resume else False

    def _counts() -> dict[str, int]:
        return {
            "total": len(study.trials),
            "complete": sum(t.state == optuna.trial.TrialState.COMPLETE for t in study.trials),
            "pruned": sum(t.state == optuna.trial.TrialState.PRUNED for t in study.trials),
            "fail": sum(t.state == optuna.trial.TrialState.FAIL for t in study.trials),
            "running": sum(t.state == optuna.trial.TrialState.RUNNING for t in study.trials),
        }

    counts_before = _counts()
    if counts_before["running"] > 0:
        raise RuntimeError(
            f"Found {counts_before['running']} interrupted RUNNING trial(s) in {db_path}. "
            "Inspect before resuming."
        )
    remaining = max(0, int(target_trials) - counts_before["complete"] - counts_before["pruned"])

    trial_log_path = paths["trial_log"]
    trial_log_path.parent.mkdir(parents=True, exist_ok=True)
    session_t0 = time.perf_counter()
    session_done = 0

    def _log_trial_line(record: dict[str, Any]) -> None:
        with trial_log_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")

    def objective(trial: Any) -> float:
        nonlocal session_done
        p = (
            _suggest_catboost_m3_params(trial, device)
            if not smoke_test
            else {
                "loss_function": "RMSE",
                "learning_rate": 0.10,
                "depth": 5,
                "l2_leaf_reg": 3.0,
                "random_strength": 1.0,
                "bootstrap_type": "Bayesian" if trial.number % 2 == 0 else "Bernoulli",
                "border_count": 128,
                "one_hot_max_size": 2,
                **(
                    {"bagging_temperature": 1.0}
                    if trial.number % 2 == 0
                    else {"subsample": 0.8}
                ),
                **({"rsm": 0.8} if device == "cpu" else {}),
            }
        )
        trial.set_user_attr("fit_params", dict(p))
        trial.set_user_attr("variant", "X_full_v2")
        trial.set_user_attr("model_seed", seed)
        trial.set_user_attr("run_signature", run_signature)

        t_trial = time.perf_counter()
        pool_seconds_total = 0.0
        fit_seconds_total = 0.0
        scores: list[float] = []
        iters: dict[str, int] = {}
        budgets: dict[str, int] = {}
        status = "COMPLETE"
        stop_reason = "completed_5_folds"

        for idx, fold in enumerate(folds):
            name = str(fold["fold_name"])
            fc = fold_caches[name]
            train_pool = val_pool = model = outer_df = x_outer = pred = None
            try:
                tp = time.perf_counter()
                train_pool, val_pool, outer_df = _make_m3_es_pools(base_df, fc, "X_full_v2")
                pool_s = float(time.perf_counter() - tp)
                pool_seconds_total += pool_s

                tf = time.perf_counter()
                model, n_trees = fit_catboost_no_truncation(
                    params={**p, **_device_kwargs(device)},
                    train_pool=train_pool,
                    eval_pool=val_pool,
                    init_trees=init_trees if not smoke_test else 50,
                    max_trees_cap=max_cap if not smoke_test else 100,
                    early_stop=early_stop if not smoke_test else 10,
                    random_seed=seed,
                )
                fit_s = float(time.perf_counter() - tf)
                fit_seconds_total += fit_s

                budget = int(model.get_param("iterations"))
                iters[name] = int(n_trees)
                budgets[name] = budget
                trial.set_user_attr("best_iterations_per_fold", dict(iters))
                trial.set_user_attr("tree_budgets", dict(budgets))

                eff_es = early_stop if not smoke_test else 10
                if not smoke_test and not is_zero_truncation_verified(
                    model, n_trees, early_stop=eff_es
                ):
                    trial.set_user_attr("zero_truncation_verified", False)
                    status = "FAIL"
                    stop_reason = f"truncation_at_{name}"
                    raise RuntimeError(
                        f"CatBoost failed zero-truncation check at fold '{name}' "
                        f"(best_iter={n_trees}, budget={budget}, early_stop={eff_es})."
                    )

                x_outer = _prepare_features(outer_df, feature_version="v2", variant="X_full_v2")
                pred = np.clip(np.expm1(model.predict(x_outer)), 0.0, None)
                assert len(pred) == fc["n_outer_val"] and bool(np.isfinite(pred).all())
                fold_score = float(rmsle(outer_df["sales"].to_numpy(dtype=float), pred))
                scores.append(fold_score)
                trial.set_user_attr("fold_scores", list(scores))
                trial.set_user_attr("elapsed_seconds", float(time.perf_counter() - t_trial))

                print(
                    f"  [Trial {trial.number:02d} | {idx+1}/{len(folds)} {name}] "
                    f"d={p['depth']} lr={p['learning_rate']:.4f} {p['bootstrap_type']} | "
                    f"trees={n_trees}/{budget} | rmsle={fold_score:.6f} | "
                    f"pool={pool_s:.1f}s fit={fit_s:.1f}s"
                )
            finally:
                del train_pool, val_pool, model, outer_df, x_outer, pred
                gc.collect()

            try:
                if not smoke_test:
                    report_and_maybe_prune(trial, scores, idx)
                else:
                    trial.report(float(np.mean(scores)), step=idx)
            except optuna.TrialPruned:
                status = "PRUNED"
                stop_reason = f"pruned_after_{name}"
                session_done += 1
                _log_trial_line(
                    {
                        "trial": int(trial.number),
                        "state": status,
                        "n_folds_done": len(scores),
                        "mean_rmsle": round(float(np.mean(scores)), 6),
                        "depth": int(p["depth"]),
                        "learning_rate": float(p["learning_rate"]),
                        "bootstrap_type": str(p["bootstrap_type"]),
                        "border_count": int(p["border_count"]),
                        "best_iterations_per_fold": dict(iters),
                        "pool_seconds": round(pool_seconds_total, 2),
                        "fit_seconds": round(fit_seconds_total, 2),
                        "total_seconds": round(float(time.perf_counter() - t_trial), 2),
                        "stop_reason": stop_reason,
                        "plateau_stale": int(plateau.stale),
                    }
                )
                raise

        trial.set_user_attr("zero_truncation_verified", True)
        mean_score = float(np.mean(scores))
        total_s = float(time.perf_counter() - t_trial)
        session_done += 1
        _log_trial_line(
            {
                "trial": int(trial.number),
                "state": status,
                "n_folds_done": len(scores),
                "mean_rmsle": round(mean_score, 6),
                "depth": int(p["depth"]),
                "learning_rate": float(p["learning_rate"]),
                "bootstrap_type": str(p["bootstrap_type"]),
                "border_count": int(p["border_count"]),
                "best_iterations_per_fold": dict(iters),
                "pool_seconds": round(pool_seconds_total, 2),
                "fit_seconds": round(fit_seconds_total, 2),
                "total_seconds": round(total_s, 2),
                "stop_reason": stop_reason,
                "plateau_stale": int(plateau.stale),
            }
        )
        if session_done % 5 == 0:
            done_now = sum(
                t.state in (optuna.trial.TrialState.COMPLETE, optuna.trial.TrialState.PRUNED)
                for t in study.trials
            ) + 1
            rem_est = max(0, int(target_trials) - done_now)
            elapsed_h = (time.perf_counter() - session_t0) / 3600.0
            eta_h = (rem_est * elapsed_h / session_done) if session_done > 0 else 0.0
            print(
                f"  [Study ETA] finished={done_now}/{target_trials} | "
                f"session_elapsed={elapsed_h:.2f}h | est_study_remaining={eta_h:.2f}h"
            )
        return mean_score

    if not already_plateaued and remaining > 0:
        print(
            f"\n=== [T030 Optuna] study={study_name} | target={target_trials} | "
            f"existing={counts_before} | remaining={remaining} | device={device} ==="
        )
        study.optimize(
            objective,
            n_trials=remaining,
            callbacks=[] if smoke_test else [plateau],
            n_jobs=1,
            gc_after_trial=True,
        )
    elif already_plateaued:
        print(
            f"[T030 Optuna] Already stopped by plateau "
            f"(best={plateau.best:.6f}, stale={plateau.stale}/{patience}); skipping optimize."
        )

    counts_after = _counts()
    stopped_by_plateau = bool(plateau.stale >= patience) and not smoke_test
    best_trial = _select_best_complete_trial(study, folds)
    best_params = _params_from_trial(best_trial, device)

    param_importances: dict[str, float] = {}
    importance_note: str | None = None
    try:
        if counts_after["complete"] >= 2:
            raw_imp = optuna.importance.get_param_importances(study)
            param_importances = {str(k): float(v) for k, v in raw_imp.items()}
        else:
            importance_note = "insufficient_complete_trials_for_importance"
    except Exception as exc:  # pragma: no cover - optuna edge case
        importance_note = f"importance_failed: {type(exc).__name__}: {exc}"

    study_summary = {
        "study_name": study_name,
        "storage": str(db_path),
        "device": str(device),
        "configured_trials": int(tune_cfg["catboost_trials"]),
        "target_trials": int(target_trials),
        "n_trials_total": counts_after["total"],
        "n_complete": counts_after["complete"],
        "n_pruned": counts_after["pruned"],
        "n_fail": counts_after["fail"],
        "stopped_by_plateau": stopped_by_plateau,
        "plateau_patience": patience,
        "plateau_min_delta": min_delta,
        "plateau_stale": int(plateau.stale),
        "best_trial_number": int(best_trial.number),
        "best_screening_value_no_refit": float(best_trial.value),
        "optuna_best_params": dict(best_trial.params),
        "param_importances": param_importances,
        "param_importances_note": importance_note,
    }
    return study, best_trial, best_params, study_summary


def _evaluate_catboost_m3_cv(
    base_df: pd.DataFrame,
    fold_caches: dict[str, dict[str, Any]],
    folds: list[dict[str, Any]],
    cfg: dict[str, Any],
    paths: dict[str, Path],
    params: dict[str, Any],
    best_trial: Any,
    run_signature: str,
    device: str,
    smoke_test: bool = False,
) -> dict[str, Any]:
    """Run 3-seed x 5-fold x 2-variant CV refit verification (30 refits; NEVER calls local_test)."""
    from src.models.tuning_utils import (
        fit_catboost_no_truncation,
        is_zero_truncation_verified,
    )

    cv_cfg = cfg["v41"]["cv"]
    seeds = [42] if smoke_test else [int(s) for s in cfg["project"]["ablation_seeds"]]
    early_stop = int(cv_cfg["early_stopping_rounds"]) if not smoke_test else 10
    init_trees = int(cv_cfg["init_trees"]) if not smoke_test else 50
    max_cap = int(cv_cfg["max_trees_cap"]) if not smoke_test else 100

    ckpt_path = paths["validation_ckpt"]
    pred_cache_dir = paths["pred_cache_dir"]
    pred_cache_dir.mkdir(parents=True, exist_ok=True)

    ckpt_meta = {
        "run_signature": run_signature,
        "best_trial_number": int(best_trial.number) if best_trial is not None else -1,
        "fit_params": dict(params),
    }
    if ckpt_path.is_file():
        loaded = json.loads(ckpt_path.read_text(encoding="utf-8"))
        if loaded.get("meta") != ckpt_meta:
            raise ValueError(
                f"Validation checkpoint {ckpt_path} signature/params mismatch. "
                "Refusing to mix incompatible CV refit runs."
            )
        results_map: dict[str, dict[str, Any]] = dict(loaded.get("results", {}))
    else:
        results_map = {}

    def _save_ckpt() -> None:
        _atomic_write_json(ckpt_path, {"meta": ckpt_meta, "results": results_map})

    def _pred_cache_file(variant: str, seed: int, fold_name: str) -> Path:
        return pred_cache_dir / f"{variant}_seed{seed}_{fold_name}.parquet"

    total_es_new = 0
    total_refits_done = 0

    for variant in M3_VARIANTS:
        for seed in seeds:
            reused = _reusable_es(
                best_trial=best_trial,
                params=params,
                run_signature=run_signature,
                folds=folds,
                cv_cfg=cv_cfg,
                variant=variant,
                model_seed=seed,
            )
            reused_iters, reused_caps = reused if reused is not None else (None, None)

            for fold in folds:
                fold_name = str(fold["fold_name"])
                rkey = f"{variant}|seed={seed}|{fold_name}"
                need_pred_file = seed == 42 and fold_name in ("fold_1", "fold_2")
                p_file = _pred_cache_file(variant, seed, fold_name)

                if rkey in results_map and (not need_pred_file or p_file.is_file()):
                    print(f"  [CV CKPT] skipping {rkey}")
                    continue

                fc = fold_caches[fold_name]
                if reused_iters is not None and reused_caps is not None:
                    best_iter = int(reused_iters[fold_name])
                    tree_budget = int(reused_caps[fold_name])
                    es_seconds_stage = 0.0
                    es_source = f"best_trial_{int(best_trial.number)}"
                    verified = True
                else:
                    train_pool = val_pool = model_es = outer_tmp = None
                    try:
                        train_pool, val_pool, outer_tmp = _make_m3_es_pools(
                            base_df, fc, variant
                        )
                        t_es = time.perf_counter()
                        model_es, best_iter = fit_catboost_no_truncation(
                            params={**params, **_device_kwargs(device)},
                            train_pool=train_pool,
                            eval_pool=val_pool,
                            init_trees=init_trees,
                            max_trees_cap=max_cap,
                            early_stop=early_stop,
                            random_seed=seed,
                        )
                        es_seconds_stage = float(time.perf_counter() - t_es)
                        tree_budget = int(model_es.get_param("iterations"))
                        verified = (
                            True
                            if smoke_test
                            else is_zero_truncation_verified(
                                model_es, best_iter, early_stop=early_stop
                            )
                        )
                        es_source = "fresh_es"
                        total_es_new += 1
                    finally:
                        del train_pool, val_pool, model_es, outer_tmp
                        gc.collect()

                if not verified:
                    raise RuntimeError(
                        f"CV ES failed zero-truncation check for {rkey} "
                        f"(best_iter={best_iter}, budget={tree_budget})."
                    )

                # Refit CatBoost on 100% Train up to inner_val_end using FR-004 frozen fold arrays.
                refit_pool = refit_model = outer_df = refit_df = None
                try:
                    refit_df = _slice_fold_frame(base_df, fc, "refit_train_idx", variant)
                    refit_pool = _make_catboost_pool(
                        refit_df, feature_version="v2", variant=variant
                    )
                    del refit_df
                    refit_df = None

                    t_rf = time.perf_counter()
                    refit_model = _fit_catboost_refit(
                        params=params,
                        refit_pool=refit_pool,
                        n_trees=best_iter,
                        seed=seed,
                        device=device,
                    )
                    refit_seconds = float(time.perf_counter() - t_rf)
                    del refit_pool
                    refit_pool = None

                    outer_df = _slice_fold_frame(base_df, fc, "outer_val_idx", variant)
                    pred_df, fold_rmsle, fold_mae = _predict_and_score(
                        refit_model,
                        outer_df,
                        split_name=fold_name,
                        feature_version="v2",
                        variant=variant,
                        compact_6col=True,
                    )
                    assert len(pred_df) == fc["n_outer_val"]
                    if need_pred_file:
                        _atomic_write_parquet(p_file, pred_df)
                    total_refits_done += 1
                finally:
                    del refit_pool, refit_model, outer_df, refit_df
                    gc.collect()

                results_map[rkey] = {
                    "variant": variant,
                    "seed": int(seed),
                    "fold_name": fold_name,
                    "best_iteration": int(best_iter),
                    "refit_n_estimators": int(best_iter),
                    "tree_budget": int(tree_budget),
                    "es_source": es_source,
                    "rmsle": float(fold_rmsle),
                    "mae": float(fold_mae),
                    "n_train_rows": int(fc["n_refit_after"]),
                    "n_eval_rows": int(fc["n_outer_val"]),
                    "es_seconds_this_stage": float(es_seconds_stage),
                    "refit_seconds": float(refit_seconds),
                    "zero_truncation_verified": True,
                }
                _save_ckpt()
                print(
                    f"  [CV {rkey}] src={es_source} | trees={best_iter}/{tree_budget} | "
                    f"rmsle={fold_rmsle:.6f} | mae={fold_mae:.4f} | "
                    f"es={es_seconds_stage:.1f}s rf={refit_seconds:.1f}s"
                )

    # Aggregate 3-seed summaries strictly from verified refit results.
    per_seed: dict[str, dict[str, Any]] = {"X_full_v2": {}, "X_base_v2": {}}
    table_summary: dict[str, dict[str, Any]] = {}
    for variant in M3_VARIANTS:
        seed_rmsles: list[float] = []
        seed_maes: list[float] = []
        for seed in seeds:
            fold_recs = [
                results_map[f"{variant}|seed={seed}|{fn}"] for fn in M3_FOLD_ORDER
            ]
            f_rmsles = [float(r["rmsle"]) for r in fold_recs]
            f_maes = [float(r["mae"]) for r in fold_recs]
            s_rmsle = float(np.mean(f_rmsles))
            s_mae = float(np.mean(f_maes))
            seed_rmsles.append(s_rmsle)
            seed_maes.append(s_mae)
            per_seed[variant][str(seed)] = {
                "variant": variant,
                "seed": int(seed),
                "n_features": 42 if variant == "X_full_v2" else 40,
                "cv_mean_rmsle": s_rmsle,
                "cv_fold_std_rmsle": float(np.std(f_rmsles, ddof=0)),
                "cv_mean_mae": s_mae,
                "cv_fold_std_mae": float(np.std(f_maes, ddof=0)),
                "val_f1_rmsle": float(fold_recs[3]["rmsle"]),
                "val_f2_rmsle": float(fold_recs[4]["rmsle"]),
                "val_2fold_mean_rmsle": float(
                    (fold_recs[3]["rmsle"] + fold_recs[4]["rmsle"]) / 2.0
                ),
                "val_f1_mae": float(fold_recs[3]["mae"]),
                "val_f2_mae": float(fold_recs[4]["mae"]),
                "val_2fold_mean_mae": float(
                    (fold_recs[3]["mae"] + fold_recs[4]["mae"]) / 2.0
                ),
                "best_iterations_per_fold": {
                    r["fold_name"]: int(r["best_iteration"]) for r in fold_recs
                },
                "tree_budgets_per_fold": {
                    r["fold_name"]: int(r["tree_budget"]) for r in fold_recs
                },
                "es_sources_per_fold": {
                    r["fold_name"]: str(r["es_source"]) for r in fold_recs
                },
                "per_fold_metrics": {r["fold_name"]: r for r in fold_recs},
                "es_seconds_this_stage": float(
                    sum(r["es_seconds_this_stage"] for r in fold_recs)
                ),
                "refit_seconds_total": float(sum(r["refit_seconds"] for r in fold_recs)),
                "zero_truncation_verified": all(
                    bool(r["zero_truncation_verified"]) for r in fold_recs
                ),
            }

        table_summary[variant] = {
            "cv_5fold_mean_rmsle": float(np.mean(seed_rmsles)),
            "cv_5fold_std_rmsle": float(np.std(seed_rmsles, ddof=0)),
            "cv_5fold_mean_mae": float(np.mean(seed_maes)),
            "cv_5fold_std_mae": float(np.std(seed_maes, ddof=0)),
        }

    return {
        "seeds": seeds,
        "per_seed": per_seed,
        "summary": table_summary,
        "total_es_new_this_session": int(total_es_new),
        "total_refits_done_this_session": int(total_refits_done),
    }


def _select_m3_feature_set(cv_eval: dict[str, Any]) -> dict[str, Any]:
    """Select X_full_v2 vs X_base_v2 using Dual Occam's Razor (matches T029 rule)."""
    base_s = cv_eval["summary"]["X_base_v2"]
    full_s = cv_eval["summary"]["X_full_v2"]
    base_mean = float(base_s["cv_5fold_mean_rmsle"])
    base_std = float(base_s["cv_5fold_std_rmsle"])
    full_mean = float(full_s["cv_5fold_mean_rmsle"])
    full_std = float(full_s["cv_5fold_std_rmsle"])

    delta = base_mean - full_mean
    threshold = max(M3_TIE_BREAK_DELTA, base_std, full_std)
    use_full = bool(delta > 0.0 and delta + 1e-12 >= threshold)
    selected = "X_full_v2" if use_full else "X_base_v2"
    reason = (
        f"Selected {selected} by Dual Occam's Razor: 3-seed CV5 delta (base - full) = "
        f"{delta:+.6f} {'≥' if use_full else '<'} max(min_delta={M3_TIE_BREAK_DELTA}, "
        f"base_std={base_std:.6f}, full_std={full_std:.6f}) = {threshold:.6f}."
    )
    return {
        "selected_feature_set": selected,
        "rule": "dual_min_delta_and_max_std",
        "decision_reason": reason,
        "seeds": list(cv_eval["seeds"]),
        "base_mean": base_mean,
        "base_std": base_std,
        "full_mean": full_mean,
        "full_std": full_std,
        "delta_cv5_rmsle": float(delta),
        "min_delta_threshold": M3_TIE_BREAK_DELTA,
        "effective_threshold": float(threshold),
        "uses_if_and_kmeans": use_full,
    }


def _select_champion_v41(
    cb_cv: dict[str, Any],
    lgbm_metrics: dict[str, Any] | None,
) -> dict[str, Any]:
    """Select Champion objectively on M3 5-fold 3-seed CV metrics (never reads local_test)."""
    if lgbm_metrics is None:
        return {
            "champion_model": None,
            "reason": "lightgbm_m3_metrics_missing",
        }
    if lgbm_metrics.get("milestone") != "m3_tuned":
        raise ValueError(
            f"Expected LightGBM milestone='m3_tuned', got {lgbm_metrics.get('milestone')!r}"
        )

    def _req(src: dict[str, Any], keys: tuple[str, ...], label: str) -> float:
        for k in keys:
            if k in src and _is_finite_number(src[k]):
                return float(src[k])
        raise ValueError(f"Missing finite metric {keys} in {label}")

    cb_rmsle = _req(cb_cv, ("cv_5fold_mean_rmsle",), "catboost_cv")
    cb_mae = _req(cb_cv, ("cv_5fold_mean_mae", "cv_mean_mae"), "catboost_cv")
    cb_std = _req(cb_cv, ("cv_5fold_std_rmsle",), "catboost_cv")

    lgb_rmsle = _req(lgbm_metrics, ("cv_5fold_mean_rmsle",), "lightgbm_metrics")
    lgb_mae = _req(lgbm_metrics, ("cv_5fold_mean_mae", "cv_mean_mae"), "lightgbm_metrics")
    lgb_std = _req(lgbm_metrics, ("cv_5fold_std_rmsle",), "lightgbm_metrics")

    diff = lgb_rmsle - cb_rmsle
    if abs(diff) >= M3_TIE_BREAK_DELTA:
        winner = "catboost" if cb_rmsle < lgb_rmsle else "lightgbm"
        reason = (
            f"lower cv_5fold_mean_rmsle ({cb_rmsle:.6f} vs {lgb_rmsle:.6f}; "
            f"|delta|={abs(diff):.6f} >= {M3_TIE_BREAK_DELTA})"
        )
    elif cb_mae != lgb_mae:
        winner = "catboost" if cb_mae < lgb_mae else "lightgbm"
        reason = (
            f"RMSLE tie (|delta|={abs(diff):.6f} < {M3_TIE_BREAK_DELTA}); "
            f"lower cv_mean_mae ({cb_mae:.4f} vs {lgb_mae:.4f})"
        )
    elif cb_std != lgb_std:
        winner = "catboost" if cb_std < lgb_std else "lightgbm"
        reason = (
            f"RMSLE & MAE tie; lower cv_5fold_std_rmsle ({cb_std:.6f} vs {lgb_std:.6f})"
        )
    else:
        winner = "tie"
        reason = "exact tie on cv_5fold_mean_rmsle, cv_mean_mae, and cv_5fold_std_rmsle"

    return {
        "champion_model": winner,
        "reason": reason,
        "tie_break_delta": M3_TIE_BREAK_DELTA,
        "catboost": {
            "cv_5fold_mean_rmsle": cb_rmsle,
            "cv_mean_mae": cb_mae,
            "cv_5fold_std_rmsle": cb_std,
        },
        "lightgbm": {
            "cv_5fold_mean_rmsle": lgb_rmsle,
            "cv_mean_mae": lgb_mae,
            "cv_5fold_std_rmsle": lgb_std,
        },
    }


def _validate_m3_predictions_export(
    out_df: pd.DataFrame,
    raw_df: pd.DataFrame,
    metrics: dict[str, Any],
    expected_rows_per_split: int = EXPECTED_EVAL_ROWS_16D,
) -> None:
    """Validate 6-column M3 predictions against raw labels and reported metrics."""
    try:
        from dashboard.common.forecast import validate_predictions

        validate_predictions(out_df.copy(), "catboost.parquet")
    except ImportError:
        # Colab environments may omit streamlit; run identical contract checks directly.
        req = list(M3_PRED_COLUMNS)
        assert list(out_df.columns) == req, f"Expected {req}, got {list(out_df.columns)}"
        assert not out_df.empty and not out_df[req].isna().any().any()
        assert bool(np.isfinite(out_df[["y_true", "y_pred"]].to_numpy()).all())
        assert bool((out_df[["y_true", "y_pred"]] >= 0.0).all().all())

    keys = ["date", "store_nbr", "family"]
    expected = {
        "fold_1": expected_rows_per_split,
        "fold_2": expected_rows_per_split,
        "local_test": expected_rows_per_split,
    }
    assert out_df.groupby("split_name").size().to_dict() == expected, (
        f"Unexpected split counts: {out_df.groupby('split_name').size().to_dict()}"
    )
    assert not out_df.duplicated(["split_name", *keys]).any(), "Duplicate prediction keys!"

    raw_keys = raw_df[keys + ["sales"]].copy()
    raw_keys["date"] = pd.to_datetime(raw_keys["date"]).astype("datetime64[ns]")
    raw_keys["store_nbr"] = raw_keys["store_nbr"].astype(np.int64)
    raw_keys["family"] = raw_keys["family"].astype(str)

    chk = out_df.copy()
    chk["date"] = pd.to_datetime(chk["date"]).astype("datetime64[ns]")
    chk["store_nbr"] = chk["store_nbr"].astype(np.int64)
    chk["family"] = chk["family"].astype(str)
    joined = chk.merge(raw_keys, on=keys, how="left", validate="many_to_one")
    assert joined["sales"].notna().all(), "Prediction keys missing from raw_df!"
    np.testing.assert_allclose(
        joined["y_true"].to_numpy(dtype=float),
        np.clip(joined["sales"].to_numpy(dtype=float), 0.0, None),
        rtol=0.0,
        atol=1e-9,
    )

    for split_name, prefix in [
        ("fold_1", "val_f1"),
        ("fold_2", "val_f2"),
        ("local_test", "test"),
    ]:
        sub = out_df.loc[out_df["split_name"] == split_name]
        y_t = sub["y_true"].to_numpy(dtype=float)
        y_p = sub["y_pred"].to_numpy(dtype=float)
        assert np.isclose(rmsle(y_t, y_p), metrics[f"{prefix}_rmsle"], atol=1e-6, rtol=0.0)
        assert np.isclose(mae(y_t, y_p), metrics[f"{prefix}_mae"], atol=1e-4, rtol=0.0)


def _export_catboost_m3(
    raw_df: pd.DataFrame,
    paths: dict[str, Path],
    out_preds: pd.DataFrame,
    metrics_payload: dict[str, Any],
    tuning_payload: dict[str, Any],
    expected_rows_per_split: int = EXPECTED_EVAL_ROWS_16D,
) -> None:
    """Validate outputs in staging, then atomically publish the 3 official M3 files."""
    staging = paths["staging_dir"]
    staging.mkdir(parents=True, exist_ok=True)
    stg_pred = staging / "catboost.parquet"
    stg_metrics = staging / "catboost.json"
    stg_tuning = staging / "catboost_best_params.json"

    _atomic_write_parquet(stg_pred, out_preds)
    _atomic_write_json(stg_metrics, metrics_payload)
    _atomic_write_json(stg_tuning, tuning_payload)

    reloaded_preds = pd.read_parquet(stg_pred)
    _validate_m3_predictions_export(
        reloaded_preds, raw_df, metrics_payload, expected_rows_per_split=expected_rows_per_split
    )

    for src, dst in [
        (stg_pred, paths["pred_path"]),
        (stg_metrics, paths["metrics_path"]),
        (stg_tuning, paths["tuning_path"]),
    ]:
        dst.parent.mkdir(parents=True, exist_ok=True)
        tmp = dst.with_suffix(dst.suffix + ".publish_tmp")
        tmp.write_bytes(src.read_bytes())
        os.replace(tmp, dst)


def run_catboost_m3_tuned(
    config_path: str | Path = DEFAULT_CONFIG_PATH,
    dataset_path: str | Path = DEFAULT_DATASET_PATH,
    if_tuning_path: str | Path = DEFAULT_IF_TUNING_PATH,
    km_tuning_path: str | Path | None = DEFAULT_KM_TUNING_PATH,
    lgbm_metrics_path: str | Path = DEFAULT_LGBM_METRICS_PATH,
    output_root: str | Path | None = None,
    n_trials: int | None = None,
    device: str = "gpu",
    resume: bool = False,
    dry_run: bool = False,
    smoke_test: bool = False,
    require_t027: bool = False,
) -> dict[str, Any]:
    """Orchestrate T030 CatBoost Mốc 3 end-to-end with crash-safe checkpoints & Colab support."""
    if dry_run and smoke_test:
        raise ValueError("Choose only one of --dry-run or --smoke-test.")

    t_total = time.perf_counter()
    cfg = load_config(config_path)
    cv_cfg = cfg["v41"]["cv"]
    tune_cfg = cfg["v41"]["tuning"]
    folds = get_cv_folds_v41(cfg)
    lt_split = get_local_test_split(cfg)
    seed = int(tune_cfg["seed"])

    assert [f["fold_name"] for f in folds] == list(M3_FOLD_ORDER), (
        f"Unexpected CV fold order: {[f['fold_name'] for f in folds]}"
    )
    assert list(cfg["project"]["ablation_seeds"]) == [42, 100, 2026]

    configured_trials = int(tune_cfg["catboost_trials"])
    target_trials = configured_trials if n_trials is None else int(n_trials)
    if not (dry_run or smoke_test) and not (40 <= target_trials <= 50):
        raise ValueError(
            f"T030 official run requires --n-trials in [40, 50], got {target_trials}."
        )
    if smoke_test:
        target_trials = 2

    paths = _resolve_m3_paths(output_root)
    if smoke_test:
        smoke_base = paths["smoke_dir"]
        paths = _resolve_m3_paths(smoke_base)
        paths["optuna_db"] = smoke_base / "catboost_m3_smoke_optuna.db"

    _validate_feature_schema("v2")
    unsup_params, unsup_meta = _load_m3_unsupervised_params(
        cfg=cfg,
        if_tuning_path=if_tuning_path,
        km_tuning_path=km_tuning_path,
        require_t026=not dry_run,
        require_t027=require_t027 and not (dry_run or smoke_test),
    )

    print(
        f"\n=== [T030 CatBoost M3] device={device} | target_trials={target_trials} "
        f"(config={configured_trials}) | resume={resume} | dry_run={dry_run} | "
        f"smoke_test={smoke_test} ==="
    )
    print(f"  IF/KMeans params for X_full_v2: {unsup_params} (from_t026={unsup_meta['from_t026_artifact']})")
    if not unsup_meta.get("t027_artifact_found", False):
        print(
            "  [NOTE] kmeans_best_params.json (T027) not found locally — "
            "features_full.py computes K dynamically per fold from config."
        )

    raw_df, base_df, is_missing_arr = _load_dataset_and_base(
        dataset_path, cfg, feature_version="v2"
    )
    run_signature = _compute_m3_run_signature(
        dataset_path=dataset_path,
        cfg=cfg,
        folds=folds,
        unsup_params=unsup_params,
        device=device,
        target_trials=target_trials,
        seed=seed,
        n_rows=len(raw_df),
        smoke_test=smoke_test,
    )
    print(f"  run_signature={run_signature} | dataset_rows={len(raw_df):,}")

    fold_caches = _prepare_m3_folds(
        raw_df=raw_df,
        base_df=base_df,
        is_missing_arr=is_missing_arr,
        cfg=cfg,
        folds=folds,
        unsup_params=unsup_params,
        include_full=True,
    )

    if dry_run:
        for variant in M3_VARIANTS:
            cols, cats = _m3_columns(variant)
            fc = fold_caches["fold_1"]
            tp, vp, odf = _make_m3_es_pools(base_df, fc, variant)
            xo = _prepare_features(odf, feature_version="v2", variant=variant)
            assert xo.shape == (fc["n_outer_val"], len(cols))
            print(
                f"  [DRY-RUN {variant}] cols={len(cols)} | cats={len(cats)} | "
                f"fold_1_outer={xo.shape}"
            )
            del tp, vp, odf, xo
        return {
            "dry_run": True,
            "run_signature": run_signature,
            "device": device,
            "target_trials": target_trials,
            "unsup_params": unsup_params,
            "wall_seconds": round(float(time.perf_counter() - t_total), 2),
        }

    paths["checkpoint_dir"].mkdir(parents=True, exist_ok=True)
    progress_path = paths["progress_ckpt"]
    if progress_path.is_file() and resume:
        progress = json.loads(progress_path.read_text(encoding="utf-8"))
        if progress.get("run_signature") != run_signature:
            raise ValueError(
                f"Progress checkpoint run_signature mismatch: "
                f"{progress.get('run_signature')} != {run_signature}"
            )
    else:
        progress = {
            "run_signature": run_signature,
            "study_done": False,
            "cv_done": False,
            "choices_locked": False,
            "local_test_scored": False,
            "published": False,
        }

    def _save_progress() -> None:
        _atomic_write_json(progress_path, progress)

    if progress.get("published") and resume and not smoke_test:
        print(f"[T030] Already published for run_signature={run_signature}; nothing to do.")
        return json.loads(paths["tuning_path"].read_text(encoding="utf-8"))

    # Phase A: Optuna TPE study on X_full_v2 (seed 42)
    _, best_trial, best_params, study_summary = _run_catboost_m3_optuna_study(
        base_df=base_df,
        fold_caches=fold_caches,
        folds=folds,
        cfg=cfg,
        paths=paths,
        run_signature=run_signature,
        device=device,
        target_trials=target_trials,
        resume=resume,
        smoke_test=smoke_test,
    )
    progress["study_done"] = True
    _save_progress()

    # Phase B: 3-seed CV refit verification (X_full_v2 vs X_base_v2; NEVER touches local_test)
    cv_eval = _evaluate_catboost_m3_cv(
        base_df=base_df,
        fold_caches=fold_caches,
        folds=folds,
        cfg=cfg,
        paths=paths,
        params=best_params,
        best_trial=best_trial,
        run_signature=run_signature,
        device=device,
        smoke_test=smoke_test,
    )
    progress["cv_done"] = True
    _save_progress()

    # Select feature set & Champion BEFORE viewing local_test
    feature_selection = _select_m3_feature_set(cv_eval)
    selected_variant = feature_selection["selected_feature_set"]
    selected_seed42 = cv_eval["per_seed"][selected_variant]["42"]

    lgb_path = Path(lgbm_metrics_path)
    lgb_metrics = (
        json.loads(lgb_path.read_text(encoding="utf-8")) if lgb_path.is_file() else None
    )
    champion_info = _select_champion_v41(
        cb_cv=cv_eval["summary"][selected_variant],
        lgbm_metrics=lgb_metrics,
    )
    progress["choices_locked"] = True
    progress["selected_feature_set"] = selected_variant
    progress["champion_model"] = champion_info.get("champion_model")
    _save_progress()

    if smoke_test:
        print(
            f"\n[T030 SMOKE-TEST PASSED] best_trial={study_summary['best_trial_number']} | "
            f"selected={selected_variant} | es_new={cv_eval['total_es_new_this_session']} | "
            f"refits={cv_eval['total_refits_done_this_session']} | "
            f"wall={time.perf_counter() - t_total:.1f}s (no official files touched)"
        )
        return {
            "smoke_test": True,
            "run_signature": run_signature,
            "study_summary": study_summary,
            "feature_selection": feature_selection,
            "champion_info": champion_info,
        }

    # Phase C: Single local_test evaluation on seed 42 (cached across resume if already scored)
    from src.models.tuning_utils import compute_local_test_refit_trees

    refit_folds = list(cv_cfg["refit_local_test_folds"])
    local_test_trees = compute_local_test_refit_trees(
        selected_seed42["best_iterations_per_fold"],
        refit_folds=refit_folds,
    )
    lt_cache_pred = paths["staging_dir"] / "local_test_pred.parquet"
    lt_cache_metrics = paths["staging_dir"] / "local_test_metrics.json"
    save_cbm = (
        paths["model_path"]
        if champion_info.get("champion_model") == "catboost"
        else None
    )

    if progress.get("local_test_scored") and lt_cache_pred.is_file() and lt_cache_metrics.is_file():
        lt_pred = pd.read_parquet(lt_cache_pred)
        lt_metrics = json.loads(lt_cache_metrics.read_text(encoding="utf-8"))
        print("[T030] Reusing cached local_test prediction/metrics (avoiding re-scoring).")
    else:
        print(
            f"\n=== [T030 Final Local Test] variant={selected_variant} | seed=42 | "
            f"trees={local_test_trees} | save_model={save_cbm is not None} ==="
        )
        lt_pred, lt_metrics = _run_catboost_local_test_v41(
            raw_df=raw_df,
            base_df=base_df,
            is_missing_arr=is_missing_arr,
            cfg=cfg,
            lt_split=lt_split,
            base_params=best_params,
            unsup_params=unsup_params,
            local_test_trees=local_test_trees,
            refit_folds=refit_folds,
            feature_version="v2",
            use_time_decay=False,
            seed=42,
            device=device,
            dry_run=False,
            variant=selected_variant,
            compact_6col=True,
            model_out=save_cbm,
        )
        _atomic_write_parquet(lt_cache_pred, lt_pred)
        _atomic_write_json(lt_cache_metrics, lt_metrics)
        progress["local_test_scored"] = True
        _save_progress()

    # Combine fold_1, fold_2, local_test of selected seed 42 (85,536 rows, 6 columns).
    f1_pred = pd.read_parquet(
        paths["pred_cache_dir"] / f"{selected_variant}_seed42_fold_1.parquet"
    )
    f2_pred = pd.read_parquet(
        paths["pred_cache_dir"] / f"{selected_variant}_seed42_fold_2.parquet"
    )
    out_preds = (
        pd.concat([f1_pred, f2_pred, lt_pred], ignore_index=True)[M3_PRED_COLUMNS]
        .sort_values(["split_name", "date", "store_nbr", "family"], kind="mergesort")
        .reset_index(drop=True)
    )

    f1_m = selected_seed42["per_fold_metrics"]["fold_1"]
    f2_m = selected_seed42["per_fold_metrics"]["fold_2"]
    fit_seconds_export = float(
        f1_m["refit_seconds"] + f2_m["refit_seconds"] + lt_metrics["fit_seconds"]
    )
    sel_sum = cv_eval["summary"][selected_variant]
    total_wall_seconds = float(time.perf_counter() - t_total)

    metrics_payload: dict[str, Any] = {
        "val_f1_rmsle": round(float(f1_m["rmsle"]), 6),
        "val_f2_rmsle": round(float(f2_m["rmsle"]), 6),
        "val_mean_rmsle": round(float(selected_seed42["val_2fold_mean_rmsle"]), 6),
        "val_f1_mae": round(float(f1_m["mae"]), 4),
        "val_f2_mae": round(float(f2_m["mae"]), 4),
        "val_mean_mae": round(float(selected_seed42["val_2fold_mean_mae"]), 4),
        "test_rmsle": round(float(lt_metrics["rmsle"]), 6),
        "test_mae": round(float(lt_metrics["mae"]), 4),
        "fit_seconds": round(fit_seconds_export, 2),
        "cv_5fold_mean_rmsle": round(float(sel_sum["cv_5fold_mean_rmsle"]), 6),
        "cv_5fold_std_rmsle": round(float(sel_sum["cv_5fold_std_rmsle"]), 6),
        "cv_5fold_mean_mae": round(float(sel_sum["cv_5fold_mean_mae"]), 4),
        "cv_mean_mae": round(float(sel_sum["cv_5fold_mean_mae"]), 4),
        "cv_5fold_seed42_rmsle": round(float(selected_seed42["cv_mean_rmsle"]), 6),
        "cv_5fold_fold_std_rmsle": round(float(selected_seed42["cv_fold_std_rmsle"]), 6),
        "milestone": "m3_tuned",
        "feature_version": "v2",
        "selected_feature_version": "v2",
        "selected_feature_set": selected_variant,
        "primary_seed": 42,
        "champion_model": champion_info.get("champion_model"),
        "champion_reason": champion_info.get("reason"),
        "champion_comparison": champion_info,
        "zero_truncation_verified": bool(selected_seed42["zero_truncation_verified"]),
        "total_wall_seconds": round(total_wall_seconds, 2),
        "run_signature": run_signature,
    }

    tuning_payload: dict[str, Any] = {
        "model_name": "catboost",
        "milestone": "m3_tuned",
        "seed": 42,
        "random_state": 42,
        "device": str(device),
        "feature_version": "v2",
        "selected_feature_set": selected_variant,
        "best_params": dict(best_params),
        "optuna_best_params": dict(study_summary["optuna_best_params"]),
        "best_iterations_per_fold": dict(selected_seed42["best_iterations_per_fold"]),
        "refit_n_estimators": int(local_test_trees),
        "cv_mean_rmsle": float(sel_sum["cv_5fold_mean_rmsle"]),
        "cv_std_rmsle": float(sel_sum["cv_5fold_std_rmsle"]),
        "cv_mean_mae": float(sel_sum["cv_5fold_mean_mae"]),
        "local_test_rmsle": float(lt_metrics["rmsle"]),
        "local_test_mae": float(lt_metrics["mae"]),
        "param_importances": dict(study_summary["param_importances"]),
        "zero_truncation_verified": True,
        "ablation_seeds": list(cv_eval["seeds"]),
        "per_seed": cv_eval["per_seed"],
        "per_fold_metrics": selected_seed42["per_fold_metrics"],
        "feature_set_selection": feature_selection,
        "ablation_multiseed": {
            "base_mean": float(cv_eval["summary"]["X_base_v2"]["cv_5fold_mean_rmsle"]),
            "base_std": float(cv_eval["summary"]["X_base_v2"]["cv_5fold_std_rmsle"]),
            "full_mean": float(cv_eval["summary"]["X_full_v2"]["cv_5fold_mean_rmsle"]),
            "full_std": float(cv_eval["summary"]["X_full_v2"]["cv_5fold_std_rmsle"]),
            "seeds": list(cv_eval["seeds"]),
            "metric_scope": "cv_5fold_mean_rmsle",
        },
        "optuna_study_summary": study_summary,
        "unsupervised_params": unsup_meta,
        "protocol_notes": (
            "FR-004: IF/KMeans fit strictly <= inner_train_end (scored <= inner_val_end) "
            "and reused during CatBoost CV refit; IF=0.03 came from LightGBM T026; "
            "M2 default 3-seed paired run omitted to stay in 30-35h laptop/Colab budget."
        ),
        "champion_selection": champion_info,
        "local_test": lt_metrics,
        "total_wall_seconds": round(total_wall_seconds, 2),
        "run_signature": run_signature,
    }

    _export_catboost_m3(raw_df, paths, out_preds, metrics_payload, tuning_payload)
    progress["published"] = True
    _save_progress()

    print(
        f"\n[T030 CatBoost M3 DONE] selected={selected_variant} | "
        f"cv_5fold_mean_rmsle={metrics_payload['cv_5fold_mean_rmsle']:.6f} ± "
        f"{metrics_payload['cv_5fold_std_rmsle']:.6f} | "
        f"local_test_rmsle={metrics_payload['test_rmsle']:.6f} | "
        f"champion_model={metrics_payload['champion_model']} | "
        f"wall={total_wall_seconds/3600:.2f}h"
    )
    print(f"  Saved tuning:  {paths['tuning_path']}")
    print(f"  Saved metrics: {paths['metrics_path']}")
    print(f"  Saved preds:   {paths['pred_path']}")
    if save_cbm is not None:
        print(f"  Saved model:   {save_cbm}")
    return tuning_payload


def _parse_args() -> argparse.Namespace:
    """Parse CLI arguments selecting Mốc 0/1/2/3, backend, checkpoints, and cloud paths."""
    parser = argparse.ArgumentParser(description="DS-08 / T021 / T025 / T030 CatBoost Regressor")
    parser.add_argument(
        "--milestone",
        choices=("m0_v4", "m1_protocol", "m2_feature_v2", "m3_tuned"),
        default="m0_v4",
        help=(
            "Run legacy Mốc 0 ('m0_v4'), T021 Mốc 1 ('m1_protocol'), "
            "T025 Mốc 2 ('m2_feature_v2'), or T030 Optuna Mốc 3 ('m3_tuned')."
        ),
    )
    parser.add_argument(
        "--device",
        choices=("cpu", "gpu"),
        default="cpu",
        help="Compute backend for CatBoost training ('cpu' default, or 'gpu' for CUDA GPU).",
    )
    parser.add_argument(
        "--save-predictions",
        action="store_true",
        help="In m1_protocol / m2_feature_v2 modes, also write predictions Parquet (M3 always saves).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Run full feature prep, Train filtering, and Pool checks without calling .fit() or saving JSON.",
    )
    parser.add_argument(
        "--smoke-test",
        action="store_true",
        help="M3 only: run 2 tiny trials (Bayesian + Bernoulli) + 1-seed CV in isolated temp dir.",
    )
    parser.add_argument(
        "--n-trials",
        type=int,
        default=None,
        help="M3 only: Optuna trial budget (40-50 required for official runs; default from config=45).",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="M3 only: resume Optuna SQLite study and CV/export checkpoints.",
    )
    parser.add_argument(
        "--require-t027",
        action="store_true",
        help="M3 only: fail loudly if kmeans_best_params.json (T027) is missing.",
    )
    parser.add_argument(
        "--config-path",
        type=str,
        default=str(DEFAULT_CONFIG_PATH),
        help="Path to config.yaml.",
    )
    parser.add_argument(
        "--dataset-path",
        type=str,
        default=str(DEFAULT_DATASET_PATH),
        help="Path to ml_base_dataset.parquet (handy for Colab/Drive).",
    )
    parser.add_argument(
        "--if-tuning-path",
        type=str,
        default=str(DEFAULT_IF_TUNING_PATH),
        help="Path to T026 isolation_forest_best_params.json.",
    )
    parser.add_argument(
        "--km-tuning-path",
        type=str,
        default=str(DEFAULT_KM_TUNING_PATH),
        help="Path to T027 kmeans_best_params.json.",
    )
    parser.add_argument(
        "--lgbm-metrics-path",
        type=str,
        default=str(DEFAULT_LGBM_METRICS_PATH),
        help="Path to T029 metrics/lightgbm.json for Champion selection.",
    )
    parser.add_argument(
        "--output-root",
        type=str,
        default=None,
        help="M3 only: root folder replacing data/artifacts/ (e.g. Google Drive path on Colab).",
    )
    return parser.parse_args()


def _print_v41_summary(
    tag: str,
    preds: pd.DataFrame,
    payload: dict[str, Any],
    tuning_path: Path,
    pred_out: Path | None,
) -> None:
    """Print standardized summary for dry-run or full v4.1 CatBoost execution."""
    if payload.get("dry_run"):
        print(
            f"\n[{tag} DRY-RUN PASSED] feature_version={payload['feature_version']} | "
            f"n_features={payload['n_features']} | folds={len(payload['folds'])} + local_test | "
            f"wall={payload['total_wall_seconds']:.2f}s (no files written)"
        )
        return

    print(
        f"\n[{tag} Summary] rows={len(preds):,} | n_features={payload['n_features']} | "
        f"device={payload['device']} | "
        f"cv_mean_rmsle={payload['cv_mean_rmsle']:.6f} ± {payload['cv_std_rmsle']:.6f} | "
        f"local_test_rmsle={payload['local_test_rmsle']:.6f} | "
        f"local_test_mae={payload['local_test_mae']:.4f} | "
        f"local_test_trees={payload['refit_n_estimators']} | "
        f"zero_truncation_verified={payload['zero_truncation_verified']} | "
        f"wall={payload['total_wall_seconds']:.2f}s"
    )
    print(f"Saved tuning artifact: {tuning_path}")
    if pred_out is not None:
        print(f"Saved predictions:     {pred_out}")


if __name__ == "__main__":
    args = _parse_args()
    if args.milestone == "m0_v4":
        if args.dry_run:
            raise ValueError("--dry-run is only supported for m1_protocol and m2_feature_v2")
        preds, cb_metrics = run_catboost(device=args.device)
        print(
            f"\n[DS-08 CatBoost M0 Summary] rows={len(preds):,} | "
            f"val_mean_rmsle={cb_metrics['val_mean_rmsle']:.4f} | "
            f"val_mean_mae={cb_metrics['val_mean_mae']:.2f} | "
            f"test_rmsle={cb_metrics['test_rmsle']:.4f} | "
            f"test_mae={cb_metrics['test_mae']:.2f} | "
            f"fit_seconds={cb_metrics['fit_seconds']:.2f}s"
        )
        print(f"Saved predictions: {DEFAULT_PRED_PATH}")
        print(f"Saved metrics:     {DEFAULT_METRICS_PATH}")

        cmp_res = select_champion_model()
        if cmp_res is None:
            print(
                "[DS-08 Champion Selection] lightgbm.json not found yet — "
                "waiting for TV1 (DS-07) to compare and lock champion_model."
            )
        else:
            print(
                f"[DS-08 Champion Selection] champion_model={cmp_res['champion_model']} "
                f"({cmp_res['reason']})"
            )
    elif args.milestone == "m1_protocol":
        m1_pred_out = DEFAULT_M1_PRED_PATH if args.save_predictions else None
        preds, m1_payload = run_catboost_m1_protocol(
            pred_path=m1_pred_out,
            device=args.device,
            dry_run=args.dry_run,
        )
        _print_v41_summary(
            "T021 CatBoost M1", preds, m1_payload, DEFAULT_M1_TUNING_PATH, m1_pred_out
        )
    elif args.milestone == "m2_feature_v2":
        m2_pred_out = DEFAULT_M2_PRED_PATH if args.save_predictions else None
        preds, m2_payload = run_catboost_m2_feature_v2(
            pred_path=m2_pred_out,
            device=args.device,
            dry_run=args.dry_run,
        )
        _print_v41_summary(
            "T025 CatBoost M2", preds, m2_payload, DEFAULT_M2_TUNING_PATH, m2_pred_out
        )
    elif args.milestone == "m3_tuned":
        run_catboost_m3_tuned(
            config_path=args.config_path,
            dataset_path=args.dataset_path,
            if_tuning_path=args.if_tuning_path,
            km_tuning_path=args.km_tuning_path,
            lgbm_metrics_path=args.lgbm_metrics_path,
            output_root=args.output_root,
            n_trials=args.n_trials,
            device=args.device,
            resume=args.resume,
            dry_run=args.dry_run,
            smoke_test=args.smoke_test,
            require_t027=args.require_t027,
        )
