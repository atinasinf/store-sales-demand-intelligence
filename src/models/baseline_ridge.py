"""DS-06: Leak-free 16-day Ridge Regression baseline on `X_base` (28 features).

Owner: TV3 | Reviewer: TV2 (QA-15) | Fair-Comparison Audit: TV3 (QA-14)
Aligned with `config/config.yaml`, `src/models/validation.py`, `src/features/features_base.py`,
`src/models/baseline_naive.py`, and Section 2.4 Dashboard Contract:
  - Reads `data/artifacts/ml_base_dataset.parquet` and builds `X_base` (28 features) via
    `build_base_features` (strictly NO `X_full`, `ml_cluster_id`, `anomaly_cnt_28d`,
    `transactions_day`, `dcoilwtico_ffill`, or lags < 16).
  - Excludes synthetic calendar-padded closure rows (`is_missing_day == True`) from Train
    fitting only (after full-grid lag/rolling calculation), keeping 100% of Eval rows
    (28,512 rows per 16-day split; 85,536 rows total).
  - Fits a fresh per-fold `sklearn.pipeline.Pipeline` (`ColumnTransformer` with median
    imputation + `log1p` alignment on right-skewed sales/promo numeric columns +
    `StandardScaler`, median imputation + `StandardScaler` on remaining numeric columns,
    and most-frequent imputation + sparse `OneHotEncoder` on categorical columns, followed
    by sparse-compatible `Ridge(solver="lsqr")`) strictly on each fold's Train split with
    `y_train_log = log1p(clip(y_train, 0, None))`.
  - Applies train-derived upper-bound overflow protection on `z_pred` before `expm1`.
  - Selects `best_alpha` from `[1.0, 10.0, 100.0]` using ONLY mean RMSLE across
    `fold_1` and `fold_2`, then evaluates `local_test` once with `best_alpha`.
  - Exports `data/artifacts/metrics/ridge.json` and `data/artifacts/predictions/ridge.parquet`.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.features.features_base import (  # noqa: E402
    BASE_FEATURE_COLUMNS,
    build_base_features,
    split_xy,
)
from src.models.validation import (  # noqa: E402
    EVAL_SPLITS,
    get_splits,
    load_config,
    mae,
    rmsle,
)

DEFAULT_CONFIG_PATH = REPO_ROOT / "config" / "config.yaml"
DEFAULT_DATASET_PATH = REPO_ROOT / "data" / "artifacts" / "ml_base_dataset.parquet"
DEFAULT_PRED_PATH = REPO_ROOT / "data" / "artifacts" / "predictions" / "ridge.parquet"
DEFAULT_METRICS_PATH = REPO_ROOT / "data" / "artifacts" / "metrics" / "ridge.json"
DEFAULT_TUNING_PATH = REPO_ROOT / "data" / "artifacts" / "tuning" / "ridge_best_params.json"

VAL_SPLITS: tuple[str, ...] = ("fold_1", "fold_2")
HOLDOUT_SPLIT: str = "local_test"
ALPHA_CANDIDATES: tuple[float, ...] = (1.0, 10.0, 100.0)

CATEGORICAL_CANDIDATES: tuple[str, ...] = (
    "store_nbr",
    "family",
    "city",
    "state",
    "store_type",
)
LOG1P_NUMERIC_CANDIDATES: tuple[str, ...] = (
    "sales_lag_16",
    "sales_lag_21",
    "sales_lag_28",
    "sales_lag_35",
    "sales_roll_mean_7",
    "sales_roll_mean_14",
    "sales_roll_mean_28",
    "sales_roll_std_7",
    "sales_roll_std_14",
    "sales_roll_std_28",
    "onpromotion",
)
V2_LOG1P_NUMERIC_CANDIDATES: tuple[str, ...] = (
    *LOG1P_NUMERIC_CANDIDATES,
    "sales_lag_364",
    "sales_lag_365",
    "sales_lag_364_roll_mean_14",
    "promo_roll_mean_7",
    "promo_roll_mean_28",
    "promo_lag_1",
    "promo_lag_7",
)
RIDGE_SOLVER: str = "lsqr"
Z_PRED_UPPER_MARGIN: float = 2.0
Z_PRED_ABS_MAX: float = 50.0
FORBIDDEN_FEATURES: set[str] = {
    "ml_cluster_id",
    "anomaly_cnt_28d",
    "is_anomaly_day",
    "transactions",
    "transactions_day",
    "is_missing_day",
    "dcoilwtico_ffill",
    "orig_cluster_kaggle",
    "promo_lead_1",
    "sales",
    "date",
}
PRED_COLUMNS: list[str] = ["split_name", "date", "store_nbr", "family", "y_true", "y_pred"]


def _validate_positive_alpha(alpha: Any) -> float:
    """Validate that Ridge alpha is a finite positive number (rejecting booleans)."""
    assert not isinstance(alpha, bool), f"alpha must not be bool, got {alpha!r}"
    alpha_f = float(alpha)
    assert np.isfinite(alpha_f) and alpha_f > 0.0, (
        f"alpha must be finite and > 0, got {alpha!r}"
    )
    return alpha_f


def log1p_nonneg(values: np.ndarray) -> np.ndarray:
    """Apply safe log1p(clip(x, 0, None)) for right-skewed non-negative numeric features."""
    return np.log1p(np.clip(np.asarray(values, dtype=np.float64), 0.0, None))


def partition_feature_columns(
    feature_cols: list[str],
    horizon: int,
) -> tuple[list[str], list[str]]:
    """Partition `X_base` columns into `numeric_cols` and `categorical_cols` with leakage guards."""
    assert len(feature_cols) > 0, "feature_cols must be non-empty!"
    assert len(set(feature_cols)) == len(feature_cols), (
        "Duplicate feature columns detected in feature_cols!"
    )
    overlap = FORBIDDEN_FEATURES.intersection(feature_cols)
    assert not overlap, f"Forbidden/leakage columns detected in X_base: {sorted(overlap)}"

    for col in feature_cols:
        if col.startswith("sales_lag_"):
            lag_val = int(col.removeprefix("sales_lag_").split("_", 1)[0])
            assert lag_val >= horizon, f"Lag {lag_val} < horizon {horizon} causes leakage!"
        elif col.startswith("oil_lag"):
            lag_val = int(col.removeprefix("oil_lag").lstrip("_"))
            assert lag_val >= horizon, f"Oil lag {lag_val} < horizon {horizon} causes leakage!"

    cat_set = set(CATEGORICAL_CANDIDATES)
    categorical_cols = [c for c in feature_cols if c in cat_set]
    numeric_cols = [c for c in feature_cols if c not in cat_set]

    assert len(numeric_cols) + len(categorical_cols) == len(feature_cols)
    assert len(numeric_cols) > 0 and len(categorical_cols) > 0
    return numeric_cols, categorical_cols


def prepare_feature_dtypes(
    x_df: pd.DataFrame,
    numeric_cols: list[str],
    categorical_cols: list[str],
) -> pd.DataFrame:
    """Apply elementwise type normalization (float64 numeric, canonical string categorical preserving NaN)."""
    out = x_df.copy()
    for col in numeric_cols:
        out[col] = pd.to_numeric(out[col], errors="raise").astype(np.float64)
    for col in categorical_cols:
        s = out[col]
        mask_na = s.isna()
        has_na = bool(mask_na.any())
        if pd.api.types.is_float_dtype(s):
            non_na = s.loc[~mask_na]
            if not non_na.empty:
                non_na_arr = non_na.to_numpy(dtype=np.float64)
                if np.isfinite(non_na_arr).all() and np.all(np.floor(non_na_arr) == non_na_arr):
                    s = s.astype("Int64")
        col_str = s.astype(str).astype(object)
        if has_na:
            col_str.loc[mask_na] = np.nan
        out[col] = col_str
    return out


def build_preprocessor(
    numeric_cols: list[str],
    categorical_cols: list[str],
    log1p_candidates: tuple[str, ...] = LOG1P_NUMERIC_CANDIDATES,
) -> ColumnTransformer:
    """Construct a fresh leak-free ColumnTransformer with log1p alignment on skewed sales/promo cols."""
    log_set = set(log1p_candidates)
    log_numeric_cols = [c for c in numeric_cols if c in log_set]
    std_numeric_cols = [c for c in numeric_cols if c not in log_set]

    transformers: list[tuple[str, Pipeline, list[str]]] = []
    if log_numeric_cols:
        log_numeric_branch = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median", copy=False)),
                (
                    "log1p",
                    FunctionTransformer(log1p_nonneg, feature_names_out="one-to-one"),
                ),
                ("scaler", StandardScaler(copy=False)),
            ]
        )
        transformers.append(("num_log", log_numeric_branch, log_numeric_cols))

    if std_numeric_cols:
        std_numeric_branch = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median", copy=False)),
                ("scaler", StandardScaler(copy=False)),
            ]
        )
        transformers.append(("num_std", std_numeric_branch, std_numeric_cols))

    if categorical_cols:
        categorical_branch = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="most_frequent", copy=False)),
                ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=True)),
            ]
        )
        transformers.append(("cat", categorical_branch, list(categorical_cols)))

    assert transformers, "At least one feature branch must be non-empty!"
    return ColumnTransformer(transformers=transformers, remainder="drop")


def build_ridge_estimator(
    alpha: float,
    random_state: int = 42,
) -> Ridge:
    """Construct a fresh sparse-compatible Ridge estimator."""
    alpha_f = _validate_positive_alpha(alpha)
    return Ridge(
        alpha=alpha_f,
        solver=RIDGE_SOLVER,
        random_state=int(random_state),
    )


def build_ridge_pipeline(
    numeric_cols: list[str],
    categorical_cols: list[str],
    alpha: float,
    random_state: int = 42,
) -> Pipeline:
    """Construct a fresh leak-free preprocessing + Ridge regression Pipeline."""
    preprocessor = build_preprocessor(
        numeric_cols=numeric_cols,
        categorical_cols=categorical_cols,
    )
    model = build_ridge_estimator(alpha=alpha, random_state=random_state)
    return Pipeline(
        steps=[
            ("preprocess", preprocessor),
            ("model", model),
        ]
    )


def inverse_log1p_predictions(
    z_pred: np.ndarray,
    y_train_log: np.ndarray,
    upper_margin: float = Z_PRED_UPPER_MARGIN,
    abs_max_z: float = Z_PRED_ABS_MAX,
) -> np.ndarray:
    """Invert log1p predictions safely with a train-derived upper bound before `expm1`."""
    z_arr = np.asarray(z_pred, dtype=np.float64)
    assert z_arr.size > 0 and np.isfinite(z_arr).all(), (
        "z_pred must be non-empty and finite!"
    )
    y_tr_log = np.asarray(y_train_log, dtype=np.float64)
    assert (
        y_tr_log.size > 0
        and np.isfinite(y_tr_log).all()
        and bool((y_tr_log >= 0.0).all())
    ), "y_train_log must be non-empty, finite, and non-negative!"

    margin_f = float(upper_margin)
    abs_max_f = float(abs_max_z)
    assert np.isfinite(margin_f) and margin_f >= 0.0, (
        f"upper_margin must be finite and >= 0, got {upper_margin!r}"
    )
    assert np.isfinite(abs_max_f) and abs_max_f > 0.0, (
        f"abs_max_z must be finite and > 0, got {abs_max_z!r}"
    )

    z_upper = min(float(np.max(y_tr_log)) + margin_f, abs_max_f)
    z_safe = np.clip(z_arr, 0.0, z_upper)
    y_pred = np.clip(np.expm1(z_safe), 0.0, None)
    assert np.isfinite(y_pred).all() and bool((y_pred >= 0.0).all()), (
        "Invalid predictions: y_pred must be finite and non-negative!"
    )
    return y_pred


def fit_and_predict_fold(
    x_train: pd.DataFrame,
    y_train: np.ndarray,
    x_eval: pd.DataFrame,
    numeric_cols: list[str],
    categorical_cols: list[str],
    alpha: float,
    random_state: int = 42,
    normalize_dtypes: bool = True,
) -> tuple[np.ndarray, float]:
    """Fit a brand-new Ridge Pipeline strictly on `(x_train, log1p(y_train))` and predict `x_eval`."""
    if normalize_dtypes:
        x_train = prepare_feature_dtypes(x_train, numeric_cols, categorical_cols)
        x_eval = prepare_feature_dtypes(x_eval, numeric_cols, categorical_cols)

    pipeline = build_ridge_pipeline(
        numeric_cols=numeric_cols,
        categorical_cols=categorical_cols,
        alpha=alpha,
        random_state=random_state,
    )
    y_train_arr = np.asarray(y_train, dtype=np.float64)
    assert y_train_arr.size > 0 and np.isfinite(y_train_arr).all(), (
        "y_train must be non-empty and finite!"
    )
    y_train_log = np.log1p(np.clip(y_train_arr, 0.0, None))
    assert np.isfinite(y_train_log).all(), "Non-finite values in y_train_log!"

    t0 = time.perf_counter()
    pipeline.fit(x_train, y_train_log)
    z_pred = np.asarray(pipeline.predict(x_eval), dtype=np.float64)
    fit_sec = float(time.perf_counter() - t0)

    y_pred = inverse_log1p_predictions(z_pred=z_pred, y_train_log=y_train_log)
    return y_pred, fit_sec


def _print_summary_table(
    alpha_results: dict[float, dict[str, Any]],
    best_alpha: float,
    split_details: dict[str, dict[str, Any]],
    mean_val_rmsle: float,
    primary_fit_seconds: float,
) -> None:
    """Print verbatim validation alpha search and 3-split summary tables to terminal."""
    print("\n" + "=" * 78)
    print("DS-06 RIDGE BASELINE (X_base, 28 features) — VALIDATION ALPHA SEARCH")
    print("(Strictly selected on fold_1 & fold_2 mean RMSLE; local_test untouched)")
    print("=" * 78)
    print(
        f"{'Alpha':>8} | {'Fold 1 RMSLE':>13} | {'Fold 2 RMSLE':>13} | "
        f"{'Mean Val RMSLE':>15} | {'Selected':>8}"
    )
    print("-" * 78)
    for alpha, res in alpha_results.items():
        mark = "<-- BEST" if alpha == best_alpha else ""
        print(
            f"{alpha:>8.1f} | {res['val_f1_rmsle']:>13.4f} | {res['val_f2_rmsle']:>13.4f} | "
            f"{res['mean_val_rmsle']:>15.4f} | {mark:>8}"
        )

    print("\n" + "=" * 78)
    print(f"DS-06 FINAL EVALUATION SUMMARY (model=ridge | best_alpha={best_alpha})")
    print("=" * 78)
    print(
        f"{'Split':<14} | {'Train Rows':>11} | {'Eval Rows':>10} | "
        f"{'RMSLE':>10} | {'MAE':>10} | {'Fit (s)':>9}"
    )
    print("-" * 78)
    for split_name in EVAL_SPLITS:
        sp = split_details[split_name]
        print(
            f"{split_name:<14} | {sp['n_train_rows']:>11,} | {sp['n_eval_rows']:>10,} | "
            f"{sp['rmsle']:>10.4f} | {sp['mae']:>10.4f} | {sp['fit_seconds']:>9.2f}"
        )
    print("-" * 78)
    print(
        f"Mean Val RMSLE (fold_1, fold_2): {mean_val_rmsle:.4f} | "
        f"Local Test RMSLE: {split_details[HOLDOUT_SPLIT]['rmsle']:.4f} | "
        f"Local Test MAE: {split_details[HOLDOUT_SPLIT]['mae']:.4f} | "
        f"3-Split Fit Time: {primary_fit_seconds:.2f}s"
    )
    print("=" * 78 + "\n")


def run_baseline_ridge(
    config_path: str | Path = DEFAULT_CONFIG_PATH,
    dataset_path: str | Path = DEFAULT_DATASET_PATH,
    pred_path: str | Path = DEFAULT_PRED_PATH,
    metrics_path: str | Path = DEFAULT_METRICS_PATH,
    alpha_candidates: tuple[float, ...] = ALPHA_CANDIDATES,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Run leak-free Ridge Regression baseline on `X_base` across 3 chronological splits."""
    alphas = tuple(dict.fromkeys(_validate_positive_alpha(a) for a in alpha_candidates))
    assert len(alphas) > 0, "alpha_candidates must be non-empty!"

    cfg = load_config(config_path)
    horizon = int(cfg["forecast"]["horizon"])
    seed = int(cfg["project"]["random_seed"])
    target_transform = str(cfg["forecast"]["target_transform"])
    assert target_transform == "log1p", (
        f"Expected forecast.target_transform == 'log1p', got {target_transform!r}"
    )
    assert EVAL_SPLITS == ("fold_1", "fold_2", "local_test"), (
        f"Unexpected EVAL_SPLITS: {EVAL_SPLITS}"
    )

    df = pd.read_parquet(dataset_path)
    base_df = build_base_features(df, cfg)

    # Align `is_missing_day` on sorted keys so synthetic padded closure days (25/12) are excluded
    # from Train fitting only, keeping 100% of Eval rows (consistent with DS-04/DS-07/DS-09).
    df_sorted = df.sort_values(["store_nbr", "family", "date"]).reset_index(drop=True)
    assert (df_sorted["store_nbr"].to_numpy() == base_df["store_nbr"].to_numpy()).all()
    assert (df_sorted["family"].to_numpy() == base_df["family"].to_numpy()).all()
    assert (
        pd.to_datetime(df_sorted["date"]).to_numpy()
        == pd.to_datetime(base_df["date"]).to_numpy()
    ).all()
    is_missing_arr = df_sorted["is_missing_day"].fillna(False).to_numpy(dtype=bool)

    x_raw, y_series = split_xy(base_df)
    assert list(x_raw.columns) == BASE_FEATURE_COLUMNS
    assert len(BASE_FEATURE_COLUMNS) == 28

    numeric_cols, categorical_cols = partition_feature_columns(
        BASE_FEATURE_COLUMNS, horizon=horizon
    )
    log1p_numeric_cols = [c for c in numeric_cols if c in set(LOG1P_NUMERIC_CANDIDATES)]
    x_all = prepare_feature_dtypes(x_raw, numeric_cols, categorical_cols)
    y_raw = y_series.to_numpy(dtype=np.float64)
    y_all = np.clip(y_raw, 0.0, None)

    splits = get_splits(base_df, cfg, split_names=EVAL_SPLITS)
    n_series = int(base_df[["store_nbr", "family"]].drop_duplicates().shape[0])
    expected_eval_rows = horizon * n_series
    if Path(dataset_path).resolve() == DEFAULT_DATASET_PATH.resolve():
        assert expected_eval_rows == horizon * 54 * 33, (
            f"Full dataset must have 54*33={54 * 33} series ({horizon * 54 * 33} eval rows), "
            f"got {n_series} series ({expected_eval_rows} eval rows)"
        )

    print(
        f"DS-06 Config: horizon={horizon} | seed={seed} | X_base={len(BASE_FEATURE_COLUMNS)} "
        f"(numeric={len(numeric_cols)}, log1p_numeric={len(log1p_numeric_cols)}, "
        f"categorical={len(categorical_cols)}) | solver={RIDGE_SOLVER} | "
        f"alpha_candidates={list(alphas)}"
    )

    # Phase 1: Select `best_alpha` strictly on validation splits (`fold_1`, `fold_2`) ONLY.
    # Fit ONE fresh ColumnTransformer strictly on each validation fold's Train split (alpha-invariant),
    # then fit a fresh Ridge estimator per alpha — mathematically identical to separate Pipelines
    # per (fold, alpha) while avoiding redundant preprocessing passes.
    alpha_results: dict[float, dict[str, Any]] = {}
    val_preds_by_alpha: dict[float, dict[str, np.ndarray]] = {a: {} for a in alphas}
    val_fit_sec_by_alpha: dict[float, dict[str, float]] = {a: {} for a in alphas}
    val_scores_by_alpha: dict[float, dict[str, tuple[float, float]]] = {a: {} for a in alphas}
    total_grid_fit_seconds = 0.0

    for split_name in VAL_SPLITS:
        train_mask, eval_mask = splits[split_name]
        train_idx = train_mask.to_numpy(dtype=bool) & (~is_missing_arr)
        eval_idx = eval_mask.to_numpy(dtype=bool)
        assert int(eval_idx.sum()) == expected_eval_rows, (
            f"Expected {expected_eval_rows} eval rows in '{split_name}', got {int(eval_idx.sum())}"
        )

        x_train_fold = x_all.loc[train_idx]
        x_eval_fold = x_all.loc[eval_idx]
        y_train_val = y_all[train_idx]
        y_true_val = y_all[eval_idx]
        assert np.isfinite(y_train_val).all(), f"Non-finite train target in '{split_name}'!"
        assert np.isfinite(y_true_val).all(), f"Non-finite eval target in '{split_name}'!"
        y_train_log = np.log1p(y_train_val)
        assert np.isfinite(y_train_log).all(), "Non-finite values in y_train_log!"

        t_pre0 = time.perf_counter()
        preprocessor = build_preprocessor(
            numeric_cols=numeric_cols,
            categorical_cols=categorical_cols,
        )
        xt_train = preprocessor.fit_transform(x_train_fold)
        xt_eval = preprocessor.transform(x_eval_fold)
        pre_sec = float(time.perf_counter() - t_pre0)
        total_grid_fit_seconds += pre_sec

        for alpha_f in alphas:
            t_fit0 = time.perf_counter()
            model = build_ridge_estimator(alpha=alpha_f, random_state=seed)
            model.fit(xt_train, y_train_log)
            z_pred = np.asarray(model.predict(xt_eval), dtype=np.float64)
            ridge_sec = float(time.perf_counter() - t_fit0)
            total_grid_fit_seconds += ridge_sec

            y_pred = inverse_log1p_predictions(z_pred=z_pred, y_train_log=y_train_log)
            sp_rmsle = rmsle(y_true_val, y_pred)
            sp_mae = mae(y_true_val, y_pred)
            # Record full end-to-end Pipeline duration (preprocess + ridge) for this (split, alpha).
            full_fold_sec = pre_sec + ridge_sec

            val_preds_by_alpha[alpha_f][split_name] = y_pred
            val_fit_sec_by_alpha[alpha_f][split_name] = full_fold_sec
            val_scores_by_alpha[alpha_f][split_name] = (sp_rmsle, sp_mae)

            print(
                f"[Val Grid | alpha={alpha_f:5.1f} | {split_name}] "
                f"RMSLE={sp_rmsle:.4f} | MAE={sp_mae:.2f} | "
                f"fit={full_fold_sec:.2f}s (pre={pre_sec:.2f}s, ridge={ridge_sec:.2f}s)"
            )

    for alpha_f in alphas:
        val_scores = val_scores_by_alpha[alpha_f]
        mean_val = (val_scores["fold_1"][0] + val_scores["fold_2"][0]) / 2.0
        alpha_results[alpha_f] = {
            "val_f1_rmsle": val_scores["fold_1"][0],
            "val_f1_mae": val_scores["fold_1"][1],
            "val_f2_rmsle": val_scores["fold_2"][0],
            "val_f2_mae": val_scores["fold_2"][1],
            "mean_val_rmsle": mean_val,
            "val_fit_seconds": round(
                val_fit_sec_by_alpha[alpha_f]["fold_1"]
                + val_fit_sec_by_alpha[alpha_f]["fold_2"],
                6,
            ),
        }

    best_alpha = min(
        alphas,
        key=lambda a: alpha_results[a]["mean_val_rmsle"],
    )
    print(
        f"--> Selected best_alpha={best_alpha} "
        f"(mean_val_rmsle={alpha_results[best_alpha]['mean_val_rmsle']:.4f}) "
        "strictly from fold_1 & fold_2."
    )

    # Phase 2: Evaluate `local_test` ONCE using a brand-new Pipeline with locked `best_alpha`.
    lt_train_mask, lt_eval_mask = splits[HOLDOUT_SPLIT]
    lt_train_idx = lt_train_mask.to_numpy(dtype=bool) & (~is_missing_arr)
    lt_eval_idx = lt_eval_mask.to_numpy(dtype=bool)
    assert int(lt_eval_idx.sum()) == expected_eval_rows, (
        f"Expected {expected_eval_rows} eval rows in '{HOLDOUT_SPLIT}', got {int(lt_eval_idx.sum())}"
    )

    lt_true = y_all[lt_eval_idx]
    assert np.isfinite(lt_true).all(), f"Non-finite eval target in '{HOLDOUT_SPLIT}'!"
    lt_pred, lt_fit_sec = fit_and_predict_fold(
        x_train=x_all.loc[lt_train_idx],
        y_train=y_all[lt_train_idx],
        x_eval=x_all.loc[lt_eval_idx],
        numeric_cols=numeric_cols,
        categorical_cols=categorical_cols,
        alpha=best_alpha,
        random_state=seed,
        normalize_dtypes=False,
    )
    lt_rmsle = rmsle(lt_true, lt_pred)
    lt_mae = mae(lt_true, lt_pred)
    print(
        f"[Holdout  | alpha={best_alpha:5.1f} | {HOLDOUT_SPLIT}] "
        f"RMSLE={lt_rmsle:.4f} | MAE={lt_mae:.2f} | fit={lt_fit_sec:.2f}s"
    )

    # Phase 3: Assemble predictions and metrics matching `seasonal_naive.json` & Section 2.4 Contract.
    best_preds_by_split: dict[str, np.ndarray] = {
        "fold_1": val_preds_by_alpha[best_alpha]["fold_1"],
        "fold_2": val_preds_by_alpha[best_alpha]["fold_2"],
        "local_test": lt_pred,
    }
    best_fit_sec_by_split: dict[str, float] = {
        "fold_1": val_fit_sec_by_alpha[best_alpha]["fold_1"],
        "fold_2": val_fit_sec_by_alpha[best_alpha]["fold_2"],
        "local_test": lt_fit_sec,
    }

    pred_frames: list[pd.DataFrame] = []
    split_details: dict[str, dict[str, Any]] = {}
    for split_name in EVAL_SPLITS:
        tr_mask, ev_mask = splits[split_name]
        tr_idx = tr_mask.to_numpy(dtype=bool) & (~is_missing_arr)
        ev_idx = ev_mask.to_numpy(dtype=bool)

        eval_meta = base_df.loc[ev_idx, ["date", "store_nbr", "family"]]
        y_true_split = y_all[ev_idx]
        y_pred_split = best_preds_by_split[split_name]
        assert np.isfinite(y_pred_split).all() and bool((y_pred_split >= 0.0).all())

        sp_rmsle = rmsle(y_true_split, y_pred_split)
        sp_mae = mae(y_true_split, y_pred_split)
        split_details[split_name] = {
            "rmsle": sp_rmsle,
            "mae": sp_mae,
            "fit_seconds": round(best_fit_sec_by_split[split_name], 6),
            "n_train_rows": int(tr_idx.sum()),
            "n_eval_rows": int(ev_idx.sum()),
        }

        pred_frames.append(
            pd.DataFrame(
                {
                    "split_name": split_name,
                    "date": pd.to_datetime(eval_meta["date"]).astype("datetime64[ns]").to_numpy(),
                    "store_nbr": eval_meta["store_nbr"].astype(np.int64).to_numpy(),
                    "family": eval_meta["family"].astype(str).to_numpy(),
                    "y_true": y_true_split,
                    "y_pred": y_pred_split,
                }
            )
        )

    preds_df = (
        pd.concat(pred_frames, ignore_index=True)[PRED_COLUMNS]
        .sort_values(["split_name", "date", "store_nbr", "family"], kind="mergesort")
        .reset_index(drop=True)
    )
    assert len(preds_df) == len(EVAL_SPLITS) * expected_eval_rows, (
        f"Expected {len(EVAL_SPLITS) * expected_eval_rows} rows, got {len(preds_df)}"
    )
    assert int(preds_df.isna().sum().sum()) == 0, "NaNs detected in ridge.parquet!"
    assert not preds_df.duplicated(subset=["split_name", "date", "store_nbr", "family"]).any(), (
        "Duplicate keys in ridge.parquet!"
    )
    assert np.isfinite(preds_df["y_pred"].to_numpy()).all()
    assert bool((preds_df["y_pred"].to_numpy() >= 0.0).all())

    val_f1_rmsle = split_details["fold_1"]["rmsle"]
    val_f2_rmsle = split_details["fold_2"]["rmsle"]
    val_mean_rmsle = (val_f1_rmsle + val_f2_rmsle) / 2.0
    primary_fit_seconds = sum(best_fit_sec_by_split.values())

    metrics_payload: dict[str, Any] = {
        "model": "ridge",
        "val_f1_rmsle": val_f1_rmsle,
        "val_f2_rmsle": val_f2_rmsle,
        "val_mean_rmsle": val_mean_rmsle,
        "mean_val_rmsle": val_mean_rmsle,
        "test_rmsle": split_details["local_test"]["rmsle"],
        "test_mae": split_details["local_test"]["mae"],
        "fit_seconds": round(primary_fit_seconds, 6),
        "val_f1_mae": split_details["fold_1"]["mae"],
        "val_f2_mae": split_details["fold_2"]["mae"],
        "best_alpha": best_alpha,
        "splits": split_details,
        "alpha_search": {
            "candidates": list(alphas),
            "selection_metric": "mean_val_rmsle (fold_1, fold_2 only)",
            "total_fit_seconds": round(total_grid_fit_seconds + lt_fit_sec, 6),
            "results": {str(a): res for a, res in alpha_results.items()},
        },
        "feature_set": {
            "name": "X_base",
            "n_features": len(BASE_FEATURE_COLUMNS),
            "numeric_cols": numeric_cols,
            "log1p_numeric_cols": log1p_numeric_cols,
            "categorical_cols": categorical_cols,
            "target_transform": cfg["forecast"]["target_transform"],
            "solver": RIDGE_SOLVER,
        },
    }

    pred_out = Path(pred_path)
    metrics_out = Path(metrics_path)
    os.makedirs(pred_out.parent, exist_ok=True)
    os.makedirs(metrics_out.parent, exist_ok=True)

    preds_df.to_parquet(pred_out, index=False)
    metrics_out.write_text(json.dumps(metrics_payload, indent=2), encoding="utf-8")

    _print_summary_table(
        alpha_results=alpha_results,
        best_alpha=best_alpha,
        split_details=split_details,
        mean_val_rmsle=val_mean_rmsle,
        primary_fit_seconds=primary_fit_seconds,
    )
    print(f"Saved predictions: {pred_out} ({len(preds_df):,} rows)")
    print(f"Saved metrics:     {metrics_out}")

    return preds_df, metrics_payload


def _evaluate_ridge_candidate_v41(
    base_df: pd.DataFrame,
    is_missing_arr: np.ndarray,
    cv_folds: list[dict[str, Any]],
    feature_version: str,
    train_min_date: str | None,
    horizon: int,
    seed: int,
    start_exp: float,
    stop_exp: float,
    num_points: int,
) -> dict[str, Any]:
    """Evaluate a Ridge feature candidate on 5-fold CV with auto-expanding alpha boundaries."""
    from src.features.features_base import get_base_columns

    feature_cols = get_base_columns(feature_version)
    log1p_candidates = (
        V2_LOG1P_NUMERIC_CANDIDATES if feature_version == "v2" else LOG1P_NUMERIC_CANDIDATES
    )
    numeric_cols, categorical_cols = partition_feature_columns(feature_cols, horizon=horizon)
    x_raw, y_series = split_xy(base_df, feature_version=feature_version)
    x_all = prepare_feature_dtypes(x_raw, numeric_cols, categorical_cols)
    y_all = np.clip(y_series.to_numpy(dtype=np.float64), 0.0, None)
    dates_arr = pd.to_datetime(base_df["date"]).dt.normalize()
    min_ts = pd.Timestamp(train_min_date) if train_min_date is not None else None

    # Fit ONE alpha-invariant ColumnTransformer per CV fold once, then solve Ridge across alphas.
    fold_cache: dict[str, dict[str, Any]] = {}
    t_pre_total = 0.0
    for fold in cv_folds:
        fname = fold["fold_name"]
        tr_start = pd.Timestamp(fold["train_start"])
        if min_ts is not None and tr_start < min_ts:
            tr_start = min_ts
        tr_end = pd.Timestamp(fold["inner_val_end"])
        ov_start = pd.Timestamp(fold["outer_val_start"])
        ov_end = pd.Timestamp(fold["outer_val_end"])

        tr_mask = (dates_arr >= tr_start) & (dates_arr <= tr_end) & (~is_missing_arr)
        ov_mask = (dates_arr >= ov_start) & (dates_arr <= ov_end)
        tr_idx = tr_mask.to_numpy(dtype=bool)
        ov_idx = ov_mask.to_numpy(dtype=bool)

        y_tr_log = np.log1p(y_all[tr_idx])
        y_ov = y_all[ov_idx]
        t_pre0 = time.perf_counter()
        pre = build_preprocessor(
            numeric_cols=numeric_cols,
            categorical_cols=categorical_cols,
            log1p_candidates=log1p_candidates,
        )
        xt_tr = pre.fit_transform(x_all.loc[tr_idx])
        xt_ov = pre.transform(x_all.loc[ov_idx])
        # Precompute centered Gram matrix once per fold: mathematically identical to
        # sklearn.linear_model.Ridge(alpha=alpha, fit_intercept=True) and orders of magnitude faster.
        n_tr, n_feat = xt_tr.shape
        x_mean = np.asarray(xt_tr.mean(axis=0), dtype=np.float64).ravel()
        y_mean = float(np.mean(y_tr_log))
        gram = (xt_tr.T @ xt_tr).toarray().astype(np.float64) - n_tr * np.outer(x_mean, x_mean)
        rhs = np.asarray(xt_tr.T @ y_tr_log, dtype=np.float64).ravel() - n_tr * y_mean * x_mean
        pre_sec = float(time.perf_counter() - t_pre0)
        t_pre_total += pre_sec

        print(
            f"    [{feature_version} | {fname}] n_tr={int(tr_idx.sum()):,} | "
            f"pre+gram={pre_sec:.1f}s",
            flush=True,
        )
        fold_cache[fname] = {
            "xt_ov": xt_ov,
            "gram": gram,
            "rhs": rhs,
            "x_mean": x_mean,
            "y_mean": y_mean,
            "n_feat": n_feat,
            "y_tr_log": y_tr_log,
            "y_ov": y_ov,
            "ov_idx": ov_idx,
            "n_train_rows": int(tr_idx.sum()),
            "n_eval_rows": int(ov_idx.sum()),
            "pre_sec": pre_sec,
        }

    # Evaluate logspace grid, expanding up to 2 times if best_alpha touches a boundary.
    cur_start, cur_stop = float(start_exp), float(stop_exp)
    alpha_records: dict[float, dict[str, Any]] = {}
    t_ridge_total = 0.0
    boundary_expansions = 0

    for attempt in range(3):
        grid = [round(float(a), 10) for a in np.logspace(cur_start, cur_stop, num_points)]
        for alpha_f in grid:
            if alpha_f in alpha_records:
                continue
            per_fold_rmsle: dict[str, float] = {}
            per_fold_mae: dict[str, float] = {}
            per_fold_sec: dict[str, float] = {}
            for fold in cv_folds:
                fname = fold["fold_name"]
                fc = fold_cache[fname]
                t0 = time.perf_counter()
                mat = fc["gram"] + alpha_f * np.eye(fc["n_feat"], dtype=np.float64)
                try:
                    w = np.linalg.solve(mat, fc["rhs"])
                except np.linalg.LinAlgError:
                    w, *_ = np.linalg.lstsq(mat, fc["rhs"], rcond=None)
                intercept = fc["y_mean"] - float(np.dot(fc["x_mean"], w))
                z_pred = np.asarray(fc["xt_ov"] @ w, dtype=np.float64).ravel() + intercept
                r_sec = float(time.perf_counter() - t0)
                t_ridge_total += r_sec
                y_pred = inverse_log1p_predictions(z_pred=z_pred, y_train_log=fc["y_tr_log"])
                per_fold_rmsle[fname] = rmsle(fc["y_ov"], y_pred)
                per_fold_mae[fname] = mae(fc["y_ov"], y_pred)
                per_fold_sec[fname] = fc["pre_sec"] + r_sec

            vals = list(per_fold_rmsle.values())
            alpha_records[alpha_f] = {
                "cv_mean_rmsle": float(np.mean(vals)),
                "cv_std_rmsle": float(np.std(vals, ddof=0)),
                "per_fold_rmsle": per_fold_rmsle,
                "per_fold_mae": per_fold_mae,
                "per_fold_fit_seconds": per_fold_sec,
            }

        sorted_alphas = sorted(alpha_records.keys())
        best_alpha = min(sorted_alphas, key=lambda a: alpha_records[a]["cv_mean_rmsle"])
        hit_low = best_alpha == sorted_alphas[0]
        hit_high = best_alpha == sorted_alphas[-1]
        if not (hit_low or hit_high) or attempt == 2:
            break
        boundary_expansions += 1
        if hit_low:
            cur_start -= 1.0
        if hit_high:
            cur_stop += 1.0

    sorted_alphas = sorted(alpha_records.keys())
    best_alpha = min(sorted_alphas, key=lambda a: alpha_records[a]["cv_mean_rmsle"])
    boundary_ok = bool(sorted_alphas[0] < best_alpha < sorted_alphas[-1])
    best_rec = alpha_records[best_alpha]

    print(
        f"  [Ridge v4.1 | {feature_version} | train_min={train_min_date or '2013-01-01'}] "
        f"best_alpha={best_alpha:.4g} | CV5={best_rec['cv_mean_rmsle']:.5f} ± "
        f"{best_rec['cv_std_rmsle']:.5f} | boundary_ok={boundary_ok} (expansions={boundary_expansions})",
        flush=True,
    )

    return {
        "feature_version": feature_version,
        "feature_set_name": "X_base_v2" if feature_version == "v2" else "X_base",
        "n_features": len(feature_cols),
        "train_min_date": train_min_date or "2013-01-01",
        "best_alpha": float(best_alpha),
        "cv_mean_rmsle": float(best_rec["cv_mean_rmsle"]),
        "cv_std_rmsle": float(best_rec["cv_std_rmsle"]),
        "per_fold_rmsle": {k: float(v) for k, v in best_rec["per_fold_rmsle"].items()},
        "per_fold_mae": {k: float(v) for k, v in best_rec["per_fold_mae"].items()},
        "per_fold_fit_seconds": {k: float(v) for k, v in best_rec["per_fold_fit_seconds"].items()},
        "boundary_check_passed": boundary_ok,
        "boundary_expansions": boundary_expansions,
        "grid_tested": [float(a) for a in sorted_alphas],
        "grid_results": {
            f"{a:.6g}": {
                "cv_mean_rmsle": round(rec["cv_mean_rmsle"], 6),
                "cv_std_rmsle": round(rec["cv_std_rmsle"], 6),
            }
            for a, rec in sorted(alpha_records.items())
        },
        "total_search_seconds": round(t_pre_total + t_ridge_total, 4),
        "numeric_cols": numeric_cols,
        "categorical_cols": categorical_cols,
        "log1p_candidates": log1p_candidates,
        "x_all": x_all,
        "y_all": y_all,
        "dates_arr": dates_arr,
        "fold_n_train_rows": {k: int(v["n_train_rows"]) for k, v in fold_cache.items()},
        "fold_n_eval_rows": {k: int(v["n_eval_rows"]) for k, v in fold_cache.items()},
        "fold_ov_idx": {k: v["ov_idx"] for k, v in fold_cache.items()},
    }


def run_baseline_ridge_v41(
    config_path: str | Path = DEFAULT_CONFIG_PATH,
    dataset_path: str | Path = DEFAULT_DATASET_PATH,
    pred_path: str | Path = DEFAULT_PRED_PATH,
    metrics_path: str | Path = DEFAULT_METRICS_PATH,
    tuning_path: str | Path = DEFAULT_TUNING_PATH,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Run T028 Ridge v4.1 on 5-fold CV comparing `X_base` (2013+) vs `X_base_v2` (2014+)."""
    from src.models.tuning_utils import save_tuning_artifact
    from src.models.validation import get_cv_folds_v41, get_local_test_split

    cfg = load_config(config_path)
    cv_folds = get_cv_folds_v41(cfg)
    lt_split = get_local_test_split(cfg)
    horizon = int(cfg["forecast"]["horizon"])
    seed = int(cfg.get("v41", {}).get("tuning", {}).get("seed", cfg["project"]["random_seed"]))
    ls_cfg = cfg["v41"]["tuning"]["ridge_alpha_logspace"]
    start_exp = float(ls_cfg["start_exp"])
    stop_exp = float(ls_cfg["stop_exp"])
    num_points = int(ls_cfg["num"])

    df = pd.read_parquet(dataset_path)
    base_v4 = build_base_features(df, cfg, feature_version="v4")
    base_v2 = build_base_features(df, cfg, feature_version="v2")

    df_sorted = df.sort_values(["store_nbr", "family", "date"]).reset_index(drop=True)
    assert (df_sorted["store_nbr"].to_numpy() == base_v4["store_nbr"].to_numpy()).all()
    assert (df_sorted["family"].to_numpy() == base_v4["family"].to_numpy()).all()
    assert (
        pd.to_datetime(df_sorted["date"]).to_numpy()
        == pd.to_datetime(base_v4["date"]).to_numpy()
    ).all()
    is_missing_arr = df_sorted["is_missing_day"].fillna(False).to_numpy(dtype=bool)

    print(
        f"T028 Ridge v4.1: logspace(10^{start_exp}, 10^{stop_exp}, {num_points}) | "
        f"5-fold CV | comparing X_base (2013+) vs X_base_v2 (2014+)",
        flush=True,
    )

    cand_v4 = _evaluate_ridge_candidate_v41(
        base_df=base_v4,
        is_missing_arr=is_missing_arr,
        cv_folds=cv_folds,
        feature_version="v4",
        train_min_date=None,
        horizon=horizon,
        seed=seed,
        start_exp=start_exp,
        stop_exp=stop_exp,
        num_points=num_points,
    )
    cand_v2 = _evaluate_ridge_candidate_v41(
        base_df=base_v2,
        is_missing_arr=is_missing_arr,
        cv_folds=cv_folds,
        feature_version="v2",
        train_min_date="2014-01-01",
        horizon=horizon,
        seed=seed,
        start_exp=start_exp,
        stop_exp=stop_exp,
        num_points=num_points,
    )

    winner = cand_v2 if cand_v2["cv_mean_rmsle"] < cand_v4["cv_mean_rmsle"] else cand_v4
    win_ver = winner["feature_version"]
    win_alpha = float(winner["best_alpha"])
    win_base_df = base_v2 if win_ver == "v2" else base_v4
    print(
        f"--> Winner by 5-fold CV Mean RMSLE: {winner['feature_set_name']} "
        f"(train_min={winner['train_min_date']}, alpha={win_alpha:.6g}, "
        f"CV5={winner['cv_mean_rmsle']:.5f} ± {winner['cv_std_rmsle']:.5f})",
        flush=True,
    )

    # Re-generate exact predictions for fold_1, fold_2, and ONE evaluation of local_test.
    x_all = winner["x_all"]
    y_all = winner["y_all"]
    dates_arr = winner["dates_arr"]
    min_ts = pd.Timestamp(winner["train_min_date"])
    numeric_cols = winner["numeric_cols"]
    categorical_cols = winner["categorical_cols"]
    log1p_candidates = winner["log1p_candidates"]

    pred_frames: list[pd.DataFrame] = []
    split_details: dict[str, dict[str, Any]] = {}

    eval_specs = [
        ("fold_1", next(f for f in cv_folds if f["fold_name"] == "fold_1")),
        ("fold_2", next(f for f in cv_folds if f["fold_name"] == "fold_2")),
        ("local_test", lt_split),
    ]
    for sp_name, sp in eval_specs:
        tr_start = max(pd.Timestamp(sp["train_start"]), min_ts)
        tr_end = pd.Timestamp(sp["inner_val_end"] if sp_name != "local_test" else sp["train_end"])
        ev_start = pd.Timestamp(sp["outer_val_start"] if sp_name != "local_test" else sp["test_start"])
        ev_end = pd.Timestamp(sp["outer_val_end"] if sp_name != "local_test" else sp["test_end"])

        tr_idx = ((dates_arr >= tr_start) & (dates_arr <= tr_end) & (~is_missing_arr)).to_numpy(dtype=bool)
        ev_idx = ((dates_arr >= ev_start) & (dates_arr <= ev_end)).to_numpy(dtype=bool)
        assert int(ev_idx.sum()) == horizon * 54 * 33

        y_tr_log = np.log1p(y_all[tr_idx])
        t0 = time.perf_counter()
        pipe = Pipeline(
            steps=[
                (
                    "preprocess",
                    build_preprocessor(
                        numeric_cols=numeric_cols,
                        categorical_cols=categorical_cols,
                        log1p_candidates=log1p_candidates,
                    ),
                ),
                ("model", build_ridge_estimator(alpha=win_alpha, random_state=seed)),
            ]
        )
        pipe.fit(x_all.loc[tr_idx], y_tr_log)
        z_pred = np.asarray(pipe.predict(x_all.loc[ev_idx]), dtype=np.float64)
        fit_sec = float(time.perf_counter() - t0)
        y_pred = inverse_log1p_predictions(z_pred=z_pred, y_train_log=y_tr_log)

        ev_meta = win_base_df.loc[ev_idx, ["date", "store_nbr", "family"]]
        y_true = y_all[ev_idx]
        sp_rmsle = rmsle(y_true, y_pred)
        sp_mae = mae(y_true, y_pred)
        split_details[sp_name] = {
            "rmsle": sp_rmsle,
            "mae": sp_mae,
            "fit_seconds": round(fit_sec, 6),
            "n_train_rows": int(tr_idx.sum()),
            "n_eval_rows": int(ev_idx.sum()),
        }
        pred_frames.append(
            pd.DataFrame(
                {
                    "split_name": sp_name,
                    "date": pd.to_datetime(ev_meta["date"]).astype("datetime64[ns]").to_numpy(),
                    "store_nbr": ev_meta["store_nbr"].astype(np.int64).to_numpy(),
                    "family": ev_meta["family"].astype(str).to_numpy(),
                    "y_true": y_true,
                    "y_pred": y_pred,
                }
            )
        )
        print(
            f"  [Final {sp_name:10s}] RMSLE={sp_rmsle:.4f} | MAE={sp_mae:.2f} | "
            f"train={int(tr_idx.sum()):,} | eval={int(ev_idx.sum()):,} | fit={fit_sec:.2f}s",
            flush=True,
        )

    preds_df = (
        pd.concat(pred_frames, ignore_index=True)[PRED_COLUMNS]
        .sort_values(["split_name", "date", "store_nbr", "family"], kind="mergesort")
        .reset_index(drop=True)
    )
    assert len(preds_df) == 3 * horizon * 54 * 33
    assert int(preds_df.isna().sum().sum()) == 0
    assert not preds_df.duplicated(subset=["split_name", "date", "store_nbr", "family"]).any()
    assert np.isfinite(preds_df["y_pred"].to_numpy()).all()
    assert bool((preds_df["y_pred"].to_numpy() >= 0.0).all())

    val_f1_rmsle = split_details["fold_1"]["rmsle"]
    val_f2_rmsle = split_details["fold_2"]["rmsle"]
    val_mean_rmsle = (val_f1_rmsle + val_f2_rmsle) / 2.0
    total_fit_sec = sum(sp["fit_seconds"] for sp in split_details.values())

    variant_summary = {
        c["feature_set_name"]: {
            "feature_version": c["feature_version"],
            "n_features": c["n_features"],
            "train_min_date": c["train_min_date"],
            "best_alpha": c["best_alpha"],
            "cv_mean_rmsle": round(c["cv_mean_rmsle"], 6),
            "cv_std_rmsle": round(c["cv_std_rmsle"], 6),
            "boundary_check_passed": c["boundary_check_passed"],
            "boundary_expansions": c["boundary_expansions"],
            "per_fold_rmsle": {k: round(v, 6) for k, v in c["per_fold_rmsle"].items()},
            "grid_tested": c["grid_tested"],
            "grid_results": c["grid_results"],
            "total_search_seconds": c["total_search_seconds"],
        }
        for c in (cand_v4, cand_v2)
    }

    tuning_payload: dict[str, Any] = {
        "model_name": "ridge",
        "milestone": "m3_tuned",
        "seed": seed,
        "best_params": {
            "alpha": win_alpha,
            "feature_version": win_ver,
            "feature_set_name": winner["feature_set_name"],
            "train_min_date": winner["train_min_date"],
            "solver": RIDGE_SOLVER,
        },
        "best_iterations_per_fold": {},
        "refit_n_estimators": 1,
        "cv_mean_rmsle": round(winner["cv_mean_rmsle"], 6),
        "cv_std_rmsle": round(winner["cv_std_rmsle"], 6),
        "param_importances": {},
        "zero_truncation_verified": True,
        "boundary_check_passed": bool(winner["boundary_check_passed"]),
        "per_fold_rmsle": {k: round(v, 6) for k, v in winner["per_fold_rmsle"].items()},
        "local_test_rmsle": round(split_details["local_test"]["rmsle"], 6),
        "local_test_mae": round(split_details["local_test"]["mae"], 6),
        "variant_comparison": variant_summary,
    }

    metrics_payload: dict[str, Any] = {
        "model": "ridge",
        "milestone": "m3_tuned",
        "val_f1_rmsle": val_f1_rmsle,
        "val_f2_rmsle": val_f2_rmsle,
        "val_mean_rmsle": val_mean_rmsle,
        "mean_val_rmsle": val_mean_rmsle,
        "test_rmsle": split_details["local_test"]["rmsle"],
        "test_mae": split_details["local_test"]["mae"],
        "fit_seconds": round(total_fit_sec, 6),
        "val_f1_mae": split_details["fold_1"]["mae"],
        "val_f2_mae": split_details["fold_2"]["mae"],
        "cv_5fold_mean_rmsle": round(winner["cv_mean_rmsle"], 6),
        "cv_5fold_std_rmsle": round(winner["cv_std_rmsle"], 6),
        "best_alpha": win_alpha,
        "selected_feature_version": win_ver,
        "selected_feature_set": winner["feature_set_name"],
        "train_min_date": winner["train_min_date"],
        "boundary_check_passed": bool(winner["boundary_check_passed"]),
        "per_fold_rmsle": {k: round(v, 6) for k, v in winner["per_fold_rmsle"].items()},
        "splits": split_details,
        "variant_comparison": variant_summary,
        "feature_set": {
            "name": winner["feature_set_name"],
            "n_features": winner["n_features"],
            "target_transform": cfg["forecast"]["target_transform"],
            "solver": RIDGE_SOLVER,
        },
    }

    pred_out = Path(pred_path)
    metrics_out = Path(metrics_path)
    os.makedirs(pred_out.parent, exist_ok=True)
    os.makedirs(metrics_out.parent, exist_ok=True)
    preds_df.to_parquet(pred_out, index=False)
    metrics_out.write_text(json.dumps(metrics_payload, indent=2), encoding="utf-8")
    save_tuning_artifact(tuning_path, tuning_payload)

    print(f"Saved predictions:     {pred_out} ({len(preds_df):,} rows)")
    print(f"Saved metrics:         {metrics_out}")
    print(f"Saved tuning artifact: {tuning_path}")
    return preds_df, metrics_payload


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="DS-06 / T028 Ridge Regression Baseline")
    parser.add_argument(
        "--mode",
        choices=("v4", "v41"),
        default="v41",
        help="Run legacy v4 baseline ('v4') or T028 v4.1 5-fold CV grid ('v41').",
    )
    args = parser.parse_args()
    if args.mode == "v4":
        run_baseline_ridge()
    else:
        run_baseline_ridge_v41()
