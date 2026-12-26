"""DS-08, T021 & T025: CatBoost Regressor (M0 v4, M1 protocol, M2 Feature v2) & Champion selection.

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
"""

from __future__ import annotations

import argparse
import gc
import json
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

MAX_ITERATIONS = 1500
DEPTH = 6
LEARNING_RATE = 0.08
EARLY_STOPPING_ROUNDS = 50
VERBOSE_EVAL = 100
EXPECTED_N_STORES = 54
EXPECTED_N_FAMILIES = 33
EXPECTED_EVAL_ROWS_16D = 16 * EXPECTED_N_STORES * EXPECTED_N_FAMILIES


def _prepare_features(df: pd.DataFrame, feature_version: str = "v4") -> pd.DataFrame:
    """Select `X_full` columns for `feature_version` and cast categoricals to str."""
    cols = get_full_columns(feature_version)
    x = df[cols].copy()
    for col in CAT_FEATURES:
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
) -> Pool:
    """Build a CatBoost Pool on `log1p(sales)` with string-cast categoricals and optional weights."""
    x = _prepare_features(df, feature_version=feature_version)
    y_log = np.log1p(np.clip(df["sales"].to_numpy(dtype=float), 0.0, None))
    if sample_weight is not None:
        assert len(sample_weight) == len(df), (
            f"sample_weight length {len(sample_weight)} != rows {len(df)}"
        )
        assert bool(np.isfinite(sample_weight).all()), "Non-finite sample_weight!"
        assert bool((sample_weight > 0).all()), "Non-positive sample_weight!"
    return Pool(data=x, label=y_log, cat_features=CAT_FEATURES, weight=sample_weight)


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
) -> tuple[pd.DataFrame, float, float]:
    """Predict on `eval_df`, invert `log1p`, assert validity, and score RMSLE/MAE."""
    x_eval = _prepare_features(eval_df, feature_version=feature_version)
    y_true = np.clip(eval_df["sales"].to_numpy(dtype=float), 0.0, None)
    y_pred_log = model.predict(x_eval)
    y_pred = np.clip(np.expm1(y_pred_log), 0.0, None)

    assert bool((y_pred >= 0.0).all()), f"Negative predictions in '{split_name}'"
    assert bool(np.isfinite(y_pred).all()), f"Non-finite predictions in '{split_name}'"

    split_rmsle = rmsle(y_true, y_pred)
    split_mae = mae(y_true, y_pred)

    pred_out = pd.DataFrame(
        {
            "split_name": split_name,
            "date": pd.to_datetime(eval_df["date"]).astype("datetime64[ns]"),
            "store_nbr": eval_df["store_nbr"].astype(np.int64),
            "family": eval_df["family"].astype(str),
            "y_true": y_true,
            "y_pred": y_pred,
            "onpromotion": eval_df["onpromotion"].to_numpy(),
            "ml_cluster_id": eval_df["ml_cluster_id"].astype(np.int64),
        }
    )
    return pred_out, float(split_rmsle), float(split_mae)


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
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Train final v4.1 CatBoost Refit on <= local_test.train_end and score local_test once."""
    expected_lt_rows = int(lt_split["horizon_days"]) * EXPECTED_N_STORES * EXPECTED_N_FAMILIES
    filter_pre_opening = feature_version == "v2"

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
        lt_train_df, feature_version=feature_version, sample_weight=lt_weights
    )
    lt_eval_df = full_lt.loc[lt_eval_mask].copy()
    del full_lt, lt_train_raw, lt_train_df, lt_weights
    gc.collect()

    if dry_run:
        lt_x = _prepare_features(lt_eval_df, feature_version=feature_version)
        assert lt_x.shape == (expected_lt_rows, len(get_full_columns(feature_version)))
        lt_fit_seconds = 0.0
        lt_rmsle: float | None = None
        lt_mae: float | None = None
        lt_pred = pd.DataFrame(columns=PRED_COLUMNS)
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
            lt_model, lt_eval_df, split_name="local_test", feature_version=feature_version
        )
        assert len(lt_pred) == expected_lt_rows
        n_eval_rows = int(len(lt_pred))
        del lt_model

    del lt_pool, lt_eval_df
    gc.collect()

    lt_metrics = {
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


def _parse_args() -> argparse.Namespace:
    """Parse CLI arguments selecting Mốc 0/1/2, CPU/GPU backend, predictions, and dry-run."""
    parser = argparse.ArgumentParser(description="DS-08 / T021 / T025 CatBoost Regressor")
    parser.add_argument(
        "--milestone",
        choices=("m0_v4", "m1_protocol", "m2_feature_v2"),
        default="m0_v4",
        help=(
            "Run legacy Mốc 0 ('m0_v4'), T021 5-fold Mốc 1 ('m1_protocol'), "
            "or T025 Feature v2 Mốc 2 ('m2_feature_v2')."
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
        help="In m1_protocol / m2_feature_v2 modes, also write predictions Parquet.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Run full feature prep, Train filtering, and Pool checks without calling .fit() or saving JSON.",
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
