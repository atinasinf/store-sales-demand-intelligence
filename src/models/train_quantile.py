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

import argparse
import gc
import hashlib
import inspect
import json
import os
import sys
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import optuna
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.features.features_base import (  # noqa: E402
    build_base_features,
    build_train_filter_and_weights,
)
from src.features.features_full import (  # noqa: E402
    FULL_FEATURE_COLUMNS,
    FULL_FEATURE_COLUMNS_V2,
    build_full_features,
)
from src.models.tuning_utils import (  # noqa: E402
    StopOnPlateau,
    apply_asymmetric_cqr_log,
    calibrate_asymmetric_cqr_log,
    compute_local_test_refit_trees,
    fit_lgbm_no_truncation,
    is_zero_truncation_verified,
    report_and_maybe_prune,
    save_tuning_artifact,
)
from src.models.validation import (  # noqa: E402
    EVAL_SPLITS,
    get_cv_folds_v41,
    get_local_test_split,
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
DEFAULT_TUNING_DIR = REPO_ROOT / "data" / "artifacts" / "tuning"
DEFAULT_IF_TUNING_PATH = DEFAULT_TUNING_DIR / "isolation_forest_best_params.json"
DEFAULT_PLATEAU_PATIENCE = 12
DEFAULT_PLATEAU_MIN_DELTA_PINBALL = 0.05

CATEGORICAL_FEATURES: tuple[str, ...] = (
    "store_nbr",
    "family",
    "city",
    "state",
    "store_type",
    "ml_cluster_id",
)
FORBIDDEN_FEATURES: set[str] = {
    "promo_lead_1",
    "transactions",
    "transactions_day",
    "is_anomaly_day",
    "is_missing_day",
    "dcoilwtico_ffill",
    "orig_cluster_kaggle",
    "sales",
    "date",
}
CQR_CALIB_SOURCES: dict[str, tuple[str, ...]] = {
    "fold_1": ("cv_season", "cv_recent_1", "cv_recent_2"),
    "fold_2": ("cv_season", "cv_recent_1", "cv_recent_2", "fold_1"),
    "local_test": ("cv_season", "cv_recent_1", "cv_recent_2", "fold_1", "fold_2"),
}
T031_PROTOCOL_NOTES: str = (
    "Academic honesty & protocol notes (SS-TSF-2026-V4.1): "
    "(1) Feature v2 and v4.1 upgrades were designed after M0 (v4) error analysis — "
    "local_test validates post-error-analysis improvement and is NOT a first-open blind test; "
    "(2) config/core_families.json (Top 10) was locked on 2016-06-29..2017-06-28, slightly "
    "post-dating cv_season (2016-07-31..2016-08-15); "
    "(3) Asymmetric CQR uses strictly causal past out-of-fold refit predictions from CV folds "
    "that also served as Stage A Optuna objectives; "
    "(4) Quantile LightGBM models fit on log1p(sales) while Optuna evaluates Pinball Loss "
    "on original sales scale (after expm1 + clip >= 0) to match Dashboard/metrics contract."
)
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


def _resolve_quantile_if_params(
    cfg: dict[str, Any],
    if_tuning_path: str | Path = DEFAULT_IF_TUNING_PATH,
) -> dict[str, Any]:
    """Load T026 Isolation Forest best params for T031, falling back cleanly to config.yaml."""
    default_contam = float(cfg["unsupervised"]["isolation_forest"]["contamination"])
    default_n_est = int(cfg["v41"]["unsupervised_v41"]["isolation_forest"]["n_estimators"])
    default_n_init_km = int(cfg["v41"]["unsupervised_v41"]["kmeans"]["n_init"])
    default_max_samples: int | float | str = 256

    path = Path(if_tuning_path)
    if path.is_file():
        data = json.loads(path.read_text(encoding="utf-8"))
        bp = data.get("best_params") if isinstance(data, dict) else None
        if isinstance(bp, dict) and "contamination" in bp:
            raw_contam = bp["contamination"]
            if isinstance(raw_contam, bool):
                raise ValueError(f"Invalid IF contamination in {path}: {raw_contam!r}")
            contam = float(raw_contam)
            raw_n_est = bp.get("n_estimators", default_n_est)
            if isinstance(raw_n_est, bool):
                raise ValueError(f"Invalid IF n_estimators in {path}: {raw_n_est!r}")
            n_est = int(raw_n_est)
            raw_ms = bp.get("max_samples", default_max_samples)
            if isinstance(raw_ms, bool):
                raise ValueError(f"Invalid IF max_samples in {path}: {raw_ms!r}")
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
            if isinstance(max_samples, float) and (
                not np.isfinite(max_samples) or not (0.0 < max_samples <= 1.0)
            ):
                raise ValueError(f"Invalid IF float max_samples in {path}: {max_samples!r}")
            if isinstance(max_samples, str) and max_samples != "auto":
                raise ValueError(f"Invalid IF str max_samples in {path}: {max_samples!r}")
            return {
                "contamination": contam,
                "max_samples": max_samples,
                "n_estimators": n_est,
                "n_init_km": default_n_init_km,
                "source": path.name,
                "from_t026_artifact": True,
            }
        raise ValueError(f"Malformed T026 IF tuning JSON at {path}: missing best_params.contamination")

    print(
        f"[T031 WARNING] T026 IF artifact not found at '{path}'; "
        f"falling back to config.yaml defaults (contamination={default_contam}, "
        f"max_samples={default_max_samples}, n_estimators={default_n_est}, n_init_km={default_n_init_km}).",
        flush=True,
    )
    return {
        "contamination": default_contam,
        "max_samples": default_max_samples,
        "n_estimators": default_n_est,
        "n_init_km": default_n_init_km,
        "source": "config_default_fallback",
        "from_t026_artifact": False,
    }


def _filter_core_train_store_level(
    full_df: pd.DataFrame,
    dates_arr: pd.Series,
    is_missing_arr: np.ndarray,
    core_arr: np.ndarray,
    cutoff_date: str | pd.Timestamp,
) -> pd.DataFrame:
    """Compute store-level `first_positive_sale_date` across ALL 33 families in Train, then slice Top 10."""
    cutoff_ts = pd.Timestamp(cutoff_date).normalize()
    all_train_mask = ((dates_arr <= cutoff_ts) & (~is_missing_arr)).to_numpy(dtype=bool)
    train_meta = full_df.loc[all_train_mask, ["date", "store_nbr", "sales"]]
    keep_all, _ = build_train_filter_and_weights(
        train_meta, filter_pre_opening=True, use_time_decay=False
    )
    keep_full = np.zeros(len(full_df), dtype=bool)
    keep_full[all_train_mask] = keep_all.to_numpy(dtype=bool)
    return full_df.loc[keep_full & core_arr].copy()


def _make_optuna_sqlite_url(storage_path: Path) -> str:
    """Build a Windows-safe SQLite URL for Optuna RDBStorage (handles spaces & Unicode)."""
    resolved = storage_path.resolve()
    resolved.parent.mkdir(parents=True, exist_ok=True)
    try:
        from sqlalchemy.engine import URL

        return URL.create("sqlite", database=str(resolved)).render_as_string(hide_password=False)
    except Exception:
        return f"sqlite:///{resolved.as_posix()}"


def _build_quantile_run_signature(
    *,
    feature_cols: Sequence[str],
    cv_folds: Sequence[Mapping[str, Any]],
    if_params: Mapping[str, Any],
    core_families: Sequence[str],
    seed: int,
    n_trials: int,
    init_trees: int,
    max_trees_cap: int,
    early_stop: int,
    plateau_patience: int,
    plateau_min_delta: float,
) -> str:
    """Compute deterministic SHA-256 signature to guard `--resume` against config drift."""
    payload = {
        "feature_cols": list(feature_cols),
        "cv_folds": [
            {
                "fold_name": str(f["fold_name"]),
                "inner_train_end": str(f["inner_train_end"]),
                "inner_val_start": str(f["inner_val_start"]),
                "inner_val_end": str(f["inner_val_end"]),
                "outer_val_start": str(f["outer_val_start"]),
                "outer_val_end": str(f["outer_val_end"]),
            }
            for f in cv_folds
        ],
        "if_params": {
            "contamination": float(if_params["contamination"]),
            "max_samples": if_params["max_samples"],
            "n_estimators": int(if_params["n_estimators"]),
            "n_init_km": int(if_params["n_init_km"]),
        },
        "core_families": list(core_families),
        "seed": int(seed),
        "n_trials": int(n_trials),
        "init_trees": int(init_trees),
        "max_trees_cap": int(max_trees_cap),
        "early_stop": int(early_stop),
        "plateau_patience": int(plateau_patience),
        "plateau_min_delta": float(plateau_min_delta),
    }
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()[:24]


def _replay_stop_on_plateau(study: optuna.Study, plateau_cb: StopOnPlateau) -> bool:
    """Restore StopOnPlateau counters strictly from COMPLETE trials on `--resume`."""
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


def _load_best_complete_trial(
    study: optuna.Study,
    *,
    require_zero_truncation: bool = True,
) -> optuna.trial.FrozenTrial:
    """Select lowest-objective COMPLETE trial (and enforce zero_truncation_verified when official)."""
    complete = [
        t
        for t in study.trials
        if t.state == optuna.trial.TrialState.COMPLETE
        and t.value is not None
        and np.isfinite(t.value)
    ]
    if not complete:
        raise RuntimeError(
            f"Study '{study.study_name}' has 0 COMPLETE finite trials; cannot select best_params."
        )
    if require_zero_truncation:
        verified = [t for t in complete if bool(t.user_attrs.get("zero_truncation_verified", False))]
        if not verified:
            raise RuntimeError(
                f"Study '{study.study_name}': no COMPLETE trial passed zero_truncation_verified=True "
                f"(out of {len(complete)} COMPLETE trials); refusing official publish."
            )
        candidates = verified
    else:
        candidates = complete
    return min(candidates, key=lambda t: (float(t.value), int(t.number)))


def _get_cqr_calib_sources() -> dict[str, tuple[str, ...]]:
    """Return strictly causal out-of-fold calibration sources per evaluation split."""
    return {k: tuple(v) for k, v in CQR_CALIB_SOURCES.items()}


def _validate_quantile_outputs_contract(
    preds_df: pd.DataFrame, metrics_payload: Mapping[str, Any]
) -> None:
    """Validate Parquet predictions against Dashboard contract and JSON against merge_metrics."""
    from dashboard.common.forecast import validate_predictions

    prev_cwd = Path.cwd()
    switched = False
    try:
        if not (prev_cwd / "config" / "config.yaml").is_file() and (REPO_ROOT / "config" / "config.yaml").is_file():
            os.chdir(REPO_ROOT)
            switched = True
        validate_predictions(preds_df.copy(), "quantile_predictions.parquet", quantiles=True)
    finally:
        if switched:
            os.chdir(prev_cwd)

    for key in ("pinball_p10", "pinball_p50", "pinball_p90", "empirical_coverage_pct"):
        val = metrics_payload.get(key)
        if type(val) not in (int, float) or not np.isfinite(val) or float(val) < 0.0:
            raise ValueError(f"Invalid metrics/quantile.json field '{key}': {val!r}")
    if float(metrics_payload["empirical_coverage_pct"]) > 100.0:
        raise ValueError(
            f"empirical_coverage_pct out of [0, 100]: {metrics_payload['empirical_coverage_pct']!r}"
        )


def _suggest_quantile_params(trial: optuna.Trial, alpha: float) -> dict[str, Any]:
    """Suggest LightGBM hyperparameters for a single quantile level."""
    min_child_low, min_child_high = (20, 300) if np.isclose(alpha, 0.50) else (50, 400)
    return {
        "objective": "quantile",
        "alpha": float(alpha),
        "learning_rate": trial.suggest_float("learning_rate", 0.015, 0.08, log=True),
        "num_leaves": trial.suggest_int("num_leaves", 31, 255, log=True),
        "max_depth": trial.suggest_categorical("max_depth", [-1, 6, 8, 10, 12]),
        "min_child_samples": trial.suggest_int(
            "min_child_samples", min_child_low, min_child_high, log=True
        ),
        "subsample": trial.suggest_float("subsample", 0.65, 1.0),
        "subsample_freq": 1,
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.55, 1.0),
        "reg_alpha": trial.suggest_float("reg_alpha", 1e-3, 20.0, log=True),
        "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 50.0, log=True),
        "min_split_gain": trial.suggest_float("min_split_gain", 0.0, 0.2),
        "cat_smooth": trial.suggest_float("cat_smooth", 5.0, 100.0, log=True),
    }


def _compute_tail_metrics(
    y_true: np.ndarray, p10: np.ndarray, p50: np.ndarray, p90: np.ndarray
) -> dict[str, float]:
    """Compute Pinball Loss, empirical coverage, tail miscoverage rates, and mean safety stock."""
    yt = np.clip(np.asarray(y_true, dtype=np.float64), 0.0, None)
    q10 = np.clip(np.asarray(p10, dtype=np.float64), 0.0, None)
    q50 = np.clip(np.asarray(p50, dtype=np.float64), 0.0, None)
    q90 = np.clip(np.asarray(p90, dtype=np.float64), 0.0, None)
    below = float(100.0 * np.mean(yt < q10))
    above = float(100.0 * np.mean(yt > q90))
    cov = float(100.0 * np.mean((yt >= q10) & (yt <= q90)))
    return {
        "pinball_p10": round(pinball_loss(yt, q10, 0.10), 4),
        "pinball_p50": round(pinball_loss(yt, q50, 0.50), 4),
        "pinball_p90": round(pinball_loss(yt, q90, 0.90), 4),
        "below_p10_pct": round(below, 2),
        "above_p90_pct": round(above, 2),
        "coverage_pct": round(cov, 2),
        "empirical_coverage_pct": round(cov, 2),
        "p50_rmsle": round(rmsle(yt, q50), 4),
        "p50_mae": round(mae(yt, q50), 4),
        "mean_safety_stock": round(float(np.mean(np.maximum(q90 - q50, 0.0))), 2),
    }


def _apply_cqr_global(
    calib_df: pd.DataFrame, target_df: pd.DataFrame, alpha_low: float, alpha_high: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, float]]:
    q_lo, q_hi = calibrate_asymmetric_cqr_log(
        y_true_oof=calib_df["y_true"].to_numpy(dtype=np.float64),
        p10_oof=calib_df["p10_raw"].to_numpy(dtype=np.float64),
        p90_oof=calib_df["p90_raw"].to_numpy(dtype=np.float64),
        alpha_low=alpha_low,
        alpha_high=alpha_high,
    )
    p10, p50, p90 = apply_asymmetric_cqr_log(
        p10_raw=target_df["p10_raw"].to_numpy(dtype=np.float64),
        p50_raw=target_df["p50_raw"].to_numpy(dtype=np.float64),
        p90_raw=target_df["p90_raw"].to_numpy(dtype=np.float64),
        q_lo=q_lo,
        q_hi=q_hi,
    )
    return p10, p50, p90, {"q_lo": round(q_lo, 6), "q_hi": round(q_hi, 6)}


def _apply_cqr_groupwise(
    calib_df: pd.DataFrame, target_df: pd.DataFrame, alpha_low: float, alpha_high: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, dict[str, float]]]:
    p10_out = np.zeros(len(target_df), dtype=np.float64)
    p50_out = np.zeros(len(target_df), dtype=np.float64)
    p90_out = np.zeros(len(target_df), dtype=np.float64)
    offsets: dict[str, dict[str, float]] = {}

    fams = sorted(target_df["family"].astype(str).unique().tolist())
    target_fams = target_df["family"].astype(str).to_numpy()
    calib_fams = calib_df["family"].astype(str).to_numpy()

    for fam in fams:
        c_mask = calib_fams == fam
        t_mask = target_fams == fam
        c_sub = calib_df.loc[c_mask]
        t_sub = target_df.loc[t_mask]
        q_lo, q_hi = calibrate_asymmetric_cqr_log(
            y_true_oof=c_sub["y_true"].to_numpy(dtype=np.float64),
            p10_oof=c_sub["p10_raw"].to_numpy(dtype=np.float64),
            p90_oof=c_sub["p90_raw"].to_numpy(dtype=np.float64),
            alpha_low=alpha_low,
            alpha_high=alpha_high,
        )
        p10_f, p50_f, p90_f = apply_asymmetric_cqr_log(
            p10_raw=t_sub["p10_raw"].to_numpy(dtype=np.float64),
            p50_raw=t_sub["p50_raw"].to_numpy(dtype=np.float64),
            p90_raw=t_sub["p90_raw"].to_numpy(dtype=np.float64),
            q_lo=q_lo,
            q_hi=q_hi,
        )
        p10_out[t_mask] = p10_f
        p50_out[t_mask] = p50_f
        p90_out[t_mask] = p90_f
        offsets[fam] = {"q_lo": round(q_lo, 6), "q_hi": round(q_hi, 6)}

    return p10_out, p50_out, p90_out, offsets


def _choose_cqr_mode_from_cv(
    global_metrics: dict[str, dict[str, float]],
    group_metrics: dict[str, dict[str, float]],
) -> tuple[str, str]:
    """Select global vs groupwise Asymmetric CQR strictly on CV folds (fold_1, fold_2)."""
    def agg(m_by_split: dict[str, dict[str, float]]) -> tuple[float, float]:
        pb_tail = float(
            np.mean([m_by_split[s]["pinball_p10"] + m_by_split[s]["pinball_p90"] for s in ("fold_1", "fold_2")])
        )
        cov_err = float(
            np.mean([abs(m_by_split[s]["coverage_pct"] - 80.0) for s in ("fold_1", "fold_2")])
        )
        return pb_tail, cov_err

    g_pb, g_err = agg(global_metrics)
    gw_pb, gw_err = agg(group_metrics)
    if (g_err <= 3.0) == (gw_err <= 3.0):
        if gw_pb < g_pb:
            return "groupwise", f"lower CV tail pinball ({gw_pb:.4f} vs {g_pb:.4f}; cov_err {gw_err:.2f} vs {g_err:.2f})"
        return "global", f"lower CV tail pinball ({g_pb:.4f} vs {gw_pb:.4f}; cov_err {g_err:.2f} vs {gw_err:.2f})"
    if gw_err < g_err:
        return "groupwise", f"closer CV coverage to 80% (err {gw_err:.2f}% vs {g_err:.2f}%)"
    return "global", f"closer CV coverage to 80% (err {g_err:.2f}% vs {gw_err:.2f}%)"


def run_quantile_training_v41(
    config_path: str | Path = DEFAULT_CONFIG_PATH,
    dataset_path: str | Path = DEFAULT_DATASET_PATH,
    pred_path: str | Path = DEFAULT_PRED_PATH,
    metrics_path: str | Path = DEFAULT_METRICS_PATH,
    tuning_dir: str | Path = DEFAULT_TUNING_DIR,
    if_tuning_path: str | Path = DEFAULT_IF_TUNING_PATH,
    n_trials_override: int | None = None,
    resume: bool = False,
    dry_run: bool = False,
    plateau_patience: int = DEFAULT_PLATEAU_PATIENCE,
    plateau_min_delta: float = DEFAULT_PLATEAU_MIN_DELTA_PINBALL,
    init_trees_override: int | None = None,
    max_trees_cap_override: int | None = None,
    early_stop_override: int | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Run T031 v4.1: separate Optuna TPE for P10/P50/P90, 100% Refit, and Asymmetric CQR."""
    assert FORBIDDEN_FEATURES.isdisjoint(FULL_FEATURE_COLUMNS_V2)
    assert "promo_lead_1" not in FULL_FEATURE_COLUMNS_V2

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    cfg = load_config(config_path)
    cv_folds = get_cv_folds_v41(cfg)
    lt_split = get_local_test_split(cfg)
    horizon = int(cfg["forecast"]["horizon"])
    tuning_cfg = cfg["v41"]["tuning"]
    seed = int(tuning_cfg["seed"])
    cqr_cfg = tuning_cfg["cqr"]
    alpha_low = float(cqr_cfg["alpha_low"])
    alpha_high = float(cqr_cfg["alpha_high"])
    refit_folds = tuple(cfg["v41"]["cv"]["refit_local_test_folds"])
    alphas = [float(a) for a in cfg["quantiles"]["alphas"]]
    assert alphas == [0.10, 0.50, 0.90]

    if dry_run:
        n_trials = int(n_trials_override) if n_trials_override is not None else 2
        init_trees = int(init_trees_override) if init_trees_override is not None else 200
        max_trees_cap = int(max_trees_cap_override) if max_trees_cap_override is not None else 400
        early_stop = int(early_stop_override) if early_stop_override is not None else 20
    else:
        n_trials = (
            int(n_trials_override)
            if n_trials_override is not None
            else int(tuning_cfg["quantile_trials_per_alpha"])
        )
        init_trees = (
            int(init_trees_override)
            if init_trees_override is not None
            else int(cfg["v41"]["cv"]["init_trees"])
        )
        max_trees_cap = (
            int(max_trees_cap_override)
            if max_trees_cap_override is not None
            else int(cfg["v41"]["cv"]["max_trees_cap"])
        )
        early_stop = (
            int(early_stop_override)
            if early_stop_override is not None
            else int(cfg["v41"]["cv"]["early_stopping_rounds"])
        )

    if_params = _resolve_quantile_if_params(cfg, if_tuning_path=if_tuning_path)
    scope_rel = Path(cfg["quantiles"]["scope_file"])
    scope_path = scope_rel if scope_rel.is_absolute() else (REPO_ROOT / scope_rel)
    core_families = load_core_families(scope_path)
    core_set = set(core_families)
    feature_cols = list(FULL_FEATURE_COLUMNS_V2)

    # Isolate dry-run outputs so official artifacts are NEVER overwritten during dry-run.
    tuning_root = Path(tuning_dir)
    if dry_run:
        dry_root = tuning_root / "dry_run"
        tuning_out = dry_root
        pred_out = dry_root / "quantile_predictions.parquet"
        metrics_out = dry_root / "quantile.json"
        ckpt_dir = dry_root / "checkpoints"
    else:
        tuning_out = tuning_root
        pred_out = Path(pred_path)
        metrics_out = Path(metrics_path)
        ckpt_dir = tuning_root / "checkpoints"

    run_signature = _build_quantile_run_signature(
        feature_cols=feature_cols,
        cv_folds=cv_folds,
        if_params=if_params,
        core_families=core_families,
        seed=seed,
        n_trials=n_trials,
        init_trees=init_trees,
        max_trees_cap=max_trees_cap,
        early_stop=early_stop,
        plateau_patience=plateau_patience,
        plateau_min_delta=plateau_min_delta,
    )
    python_version = f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}"

    t_total0 = time.perf_counter()
    df = pd.read_parquet(dataset_path)
    shared_base_v2 = build_base_features(df, cfg, feature_version="v2")
    df_sorted = df.sort_values(["store_nbr", "family", "date"]).reset_index(drop=True)
    assert (df_sorted["store_nbr"].to_numpy() == shared_base_v2["store_nbr"].to_numpy()).all()
    assert (df_sorted["family"].to_numpy() == shared_base_v2["family"].to_numpy()).all()
    assert (
        pd.to_datetime(df_sorted["date"]).to_numpy()
        == pd.to_datetime(shared_base_v2["date"]).to_numpy()
    ).all()
    is_missing_arr = df_sorted["is_missing_day"].fillna(False).to_numpy(dtype=bool)
    del df_sorted
    gc.collect()
    core_arr = shared_base_v2["family"].isin(core_set).to_numpy(dtype=bool)
    dates_arr = pd.to_datetime(shared_base_v2["date"]).dt.normalize()

    print(
        f"T031 Quantile v4.1 (dry_run={dry_run}, resume={resume}): alphas={alphas} | "
        f"n_trials={n_trials}/alpha | features={len(feature_cols)} (X_full_v2) | "
        f"IF(contam={if_params['contamination']}, max_samples={if_params['max_samples']}, "
        f"n_est={if_params['n_estimators']}, from_t026={if_params['from_t026_artifact']}) | "
        f"seed={seed} | init_trees={init_trees}, cap={max_trees_cap}, ES={early_stop} | "
        f"plateau(patience={plateau_patience}, min_delta={plateau_min_delta}) | "
        f"py={python_version} | sig={run_signature}",
        flush=True,
    )

    # Precompute 5 CV fold tuning splits ONCE (strictly fit IF & K-Means on inner_train_end).
    t_feat0 = time.perf_counter()
    cv_cache: list[dict[str, Any]] = []
    for fold in cv_folds:
        fname = fold["fold_name"]
        full_df = build_full_features(
            df=df,
            fit_end_date=fold["inner_train_end"],
            config=cfg,
            feature_version="v2",
            base_df=shared_base_v2,
            score_end_date=fold["inner_val_end"],
            contamination=float(if_params["contamination"]),
            n_estimators_if=int(if_params["n_estimators"]),
            max_samples_if=if_params["max_samples"],
            n_init_km=int(if_params["n_init_km"]),
        )
        ivs = pd.Timestamp(fold["inner_val_start"])
        ive = pd.Timestamp(fold["inner_val_end"])
        ovs = pd.Timestamp(fold["outer_val_start"])
        ove = pd.Timestamp(fold["outer_val_end"])

        # Compute store-level first_positive_sale_date on ALL 33 families in Train before Top 10 slice.
        itr_df = _filter_core_train_store_level(
            full_df=full_df,
            dates_arr=dates_arr,
            is_missing_arr=is_missing_arr,
            core_arr=core_arr,
            cutoff_date=fold["inner_train_end"],
        )
        iva_mask = (dates_arr >= ivs) & (dates_arr <= ive) & core_arr & (~is_missing_arr)
        ova_mask = (dates_arr >= ovs) & (dates_arr <= ove) & core_arr

        iva_df = full_df.loc[iva_mask].copy()
        ova_df = full_df.loc[ova_mask].copy()
        assert len(ova_df) == horizon * 54 * len(core_families)

        x_tr, (x_va, x_ov) = _encode_categoricals(
            itr_df[feature_cols], (iva_df[feature_cols], ova_df[feature_cols])
        )
        cv_cache.append(
            {
                "fold_name": fname,
                "x_tr": x_tr,
                "y_tr_log": np.log1p(np.clip(itr_df["sales"].to_numpy(dtype=np.float64), 0.0, None)),
                "x_va": x_va,
                "y_va_log": np.log1p(np.clip(iva_df["sales"].to_numpy(dtype=np.float64), 0.0, None)),
                "x_ov": x_ov,
                "y_ov": np.clip(ova_df["sales"].to_numpy(dtype=np.float64), 0.0, None),
            }
        )
        del full_df
    gc.collect()
    print(
        f"Prepared 5 CV inner-train/inner-val/outer-val matrices in {time.perf_counter() - t_feat0:.2f}s",
        flush=True,
    )

    # Stage A: Run 3 independent Optuna TPE studies for P10, P50, P90 with SQLite checkpointing.
    best_params_by_alpha: dict[float, dict[str, Any]] = {}
    best_iters_by_alpha: dict[float, dict[str, int]] = {}
    study_meta_by_alpha: dict[float, dict[str, Any]] = {}

    for alpha in alphas:
        label = f"p{int(round(alpha * 100))}"
        model_name = f"quantile_{label}"
        study_name = f"{model_name}_v41{'_dry_run' if dry_run else ''}"
        db_path = ckpt_dir / f"{model_name}_optuna.db"
        if not resume:
            for p_rm in (db_path, Path(f"{db_path}-wal"), Path(f"{db_path}-shm")):
                if p_rm.is_file():
                    p_rm.unlink()
        storage_url = _make_optuna_sqlite_url(db_path)

        t_st0 = time.perf_counter()
        study = optuna.create_study(
            direction="minimize",
            sampler=optuna.samplers.TPESampler(seed=seed, multivariate=True),
            pruner=optuna.pruners.MedianPruner(n_startup_trials=5, n_warmup_steps=1),
            study_name=study_name,
            storage=storage_url,
            load_if_exists=resume,
        )
        existing_sig = study.user_attrs.get("run_signature")
        if resume and existing_sig is not None and existing_sig != run_signature:
            raise ValueError(
                f"Resume signature mismatch for {study_name}: stored={existing_sig} != current={run_signature}. "
                f"Re-run without --resume or delete '{db_path}'."
            )
        study.set_user_attr("run_signature", run_signature)
        study.set_user_attr("alpha", float(alpha))

        plateau_cb = StopOnPlateau(patience=plateau_patience, min_delta=plateau_min_delta)
        already_plateaued = _replay_stop_on_plateau(study, plateau_cb) if resume else False
        existing_done = len(
            [
                t
                for t in study.trials
                if t.state
                in (
                    optuna.trial.TrialState.COMPLETE,
                    optuna.trial.TrialState.PRUNED,
                    optuna.trial.TrialState.FAIL,
                )
            ]
        )
        remaining = max(0, n_trials - existing_done)
        trial_durations: list[float] = []

        if already_plateaued:
            print(
                f"  [{model_name}] Resumed study already hit StopOnPlateau "
                f"(stale={plateau_cb.stale}/{plateau_patience}, trials={existing_done}); skipping optimize.",
                flush=True,
            )
        elif remaining > 0:
            if len(study.trials) == 0:
                study.enqueue_trial(
                    {
                        "learning_rate": 0.05,
                        "num_leaves": 63,
                        "max_depth": -1,
                        "min_child_samples": 50,
                        "subsample": 0.8,
                        "colsample_bytree": 0.8,
                        "reg_alpha": 0.1,
                        "reg_lambda": 1.0,
                        "min_split_gain": 0.0,
                        "cat_smooth": 10.0,
                    },
                    user_attrs={"enqueued_label": "default_baseline"},
                )
            if resume and existing_done > 0:
                print(
                    f"  [{model_name}] Resuming from {existing_done}/{n_trials} trials "
                    f"(remaining={remaining}, stale={plateau_cb.stale}/{plateau_patience})",
                    flush=True,
                )

            def objective(trial: optuna.Trial, _alpha: float = alpha, _label: str = label) -> float:
                t_tr0 = time.perf_counter()
                params = _suggest_quantile_params(trial, _alpha)
                fold_scores: list[float] = []
                fold_iters: dict[str, int] = {}
                fold_budgets: dict[str, int] = {}
                fold_verified: dict[str, bool] = {}

                try:
                    for fold_idx, fc in enumerate(cv_cache):
                        model, best_it = fit_lgbm_no_truncation(
                            params=params,
                            X_inner_tr=fc["x_tr"],
                            y_inner_tr_log=fc["y_tr_log"],
                            X_inner_va=fc["x_va"],
                            y_inner_va_log=fc["y_va_log"],
                            init_trees=init_trees,
                            max_trees_cap=max_trees_cap,
                            early_stop=early_stop,
                            random_state=seed,
                        )
                        z_ov = np.asarray(model.predict(fc["x_ov"]), dtype=np.float64)
                        y_ov_pred = np.clip(np.expm1(z_ov), 0.0, None)
                        score = pinball_loss(fc["y_ov"], y_ov_pred, _alpha)
                        fold_scores.append(score)
                        fold_iters[fc["fold_name"]] = int(best_it)
                        fold_budgets[fc["fold_name"]] = int(model.n_estimators)
                        fold_verified[fc["fold_name"]] = is_zero_truncation_verified(
                            model, best_it, early_stop=early_stop
                        )
                        report_and_maybe_prune(trial, fold_scores, fold_idx)
                except optuna.TrialPruned:
                    elapsed = time.perf_counter() - t_tr0
                    trial_durations.append(elapsed)
                    avg_s = float(np.mean(trial_durations))
                    left = max(0, n_trials - (trial.number + 1))
                    print(
                        f"  [quantile_{_label}] T{trial.number:02d}/{n_trials - 1:02d} PRUNED "
                        f"(folds={len(fold_scores)}/5, running_pinball={float(np.mean(fold_scores)):.4f}) "
                        f"in {elapsed:.1f}s | ETA~{avg_s * left / 60.0:.1f}m",
                        flush=True,
                    )
                    raise

                mean_score = float(np.mean(fold_scores))
                all_ok = bool(all(fold_verified.values()))
                trial.set_user_attr("best_iterations_per_fold", fold_iters)
                trial.set_user_attr("tree_budgets_per_fold", fold_budgets)
                trial.set_user_attr("zero_truncation_per_fold", fold_verified)
                trial.set_user_attr("zero_truncation_verified", all_ok)
                trial.set_user_attr(
                    "fold_scores",
                    {cv_cache[i]["fold_name"]: float(fold_scores[i]) for i in range(len(fold_scores))},
                )
                elapsed = time.perf_counter() - t_tr0
                trial_durations.append(elapsed)
                avg_s = float(np.mean(trial_durations))
                left = max(0, n_trials - (trial.number + 1))
                print(
                    f"  [quantile_{_label}] T{trial.number:02d}/{n_trials - 1:02d} COMPLETE "
                    f"pinball={mean_score:.4f} | zero_trunc={all_ok} | iters={fold_iters} | "
                    f"{elapsed:.1f}s | ETA~{avg_s * left / 60.0:.1f}m",
                    flush=True,
                )
                return mean_score

            study.optimize(
                objective,
                n_trials=remaining,
                callbacks=[plateau_cb],
                show_progress_bar=False,
            )

        best_trial = _load_best_complete_trial(study, require_zero_truncation=not dry_run)
        best_params = {
            "objective": "quantile",
            "alpha": float(alpha),
            "subsample_freq": 1,
            **best_trial.params,
        }
        best_iters = dict(best_trial.user_attrs["best_iterations_per_fold"])
        tree_budgets = dict(best_trial.user_attrs.get("tree_budgets_per_fold", {}))
        fold_verified = dict(best_trial.user_attrs["zero_truncation_per_fold"])
        all_verified = bool(all(fold_verified.values()))
        fold_scores_map = dict(best_trial.user_attrs["fold_scores"])
        cv_std = float(np.std(list(fold_scores_map.values()), ddof=0))
        n_complete = sum(1 for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE)
        n_pruned = sum(1 for t in study.trials if t.state == optuna.trial.TrialState.PRUNED)
        n_fail = sum(1 for t in study.trials if t.state == optuna.trial.TrialState.FAIL)
        stopped_by_plateau = bool(plateau_cb.stale >= plateau_patience)

        try:
            raw_imp = optuna.importance.get_param_importances(study)
            param_imp = {str(k): round(float(v), 6) for k, v in raw_imp.items()}
        except (ValueError, RuntimeError):
            param_imp = {}

        best_params_by_alpha[alpha] = best_params
        best_iters_by_alpha[alpha] = best_iters
        study_meta_by_alpha[alpha] = {
            "model_name": model_name,
            "best_trial_number": int(best_trial.number),
            "best_value": float(best_trial.value),
            "cv_std": cv_std,
            "n_trials_configured": n_trials,
            "n_trials_run": len(study.trials),
            "n_complete": n_complete,
            "n_pruned": n_pruned,
            "n_fail": n_fail,
            "stopped_by_plateau": stopped_by_plateau,
            "plateau_stale": int(plateau_cb.stale),
            "best_iterations_per_fold": best_iters,
            "tree_budgets_per_fold": tree_budgets,
            "zero_truncation_verified": all_verified,
            "zero_truncation_per_fold": fold_verified,
            "fold_scores": fold_scores_map,
            "param_importances": param_imp,
            "study_seconds": round(time.perf_counter() - t_st0, 2),
        }
        print(
            f"  [{model_name}] DONE in {study_meta_by_alpha[alpha]['study_seconds']:.1f}s | "
            f"best_trial=#{best_trial.number} | trials={len(study.trials)} "
            f"(complete={n_complete}, pruned={n_pruned}, fail={n_fail}, plateau={stopped_by_plateau}) | "
            f"best_pinball={best_trial.value:.4f} ± {cv_std:.4f} | "
            f"zero_trunc={all_verified} | iters={best_iters}",
            flush=True,
        )

    zero_trunc_by_alpha = {
        f"p{int(round(a * 100))}": bool(study_meta_by_alpha[a]["zero_truncation_verified"])
        for a in alphas
    }
    all_zero_trunc_verified = bool(all(zero_trunc_by_alpha.values()))
    if not dry_run and not all_zero_trunc_verified:
        raise RuntimeError(
            f"Refusing to publish official T031 artifacts: zero_truncation_verified=False "
            f"({zero_trunc_by_alpha})."
        )

    # Free CV early-stopping matrices before Refit.
    cv_cache.clear()
    gc.collect()

    # Stage B: Refit 100% Train for each CV fold (using THAT fold's own best_iter) & local_test.
    oof_raw_frames: list[pd.DataFrame] = []
    best_iters_by_split: dict[str, dict[str, int]] = {}
    refit_fit_seconds: dict[str, float] = {}

    for fold in cv_folds:
        fname = fold["fold_name"]
        train_end_ts = pd.Timestamp(fold["inner_val_end"])
        ovs = pd.Timestamp(fold["outer_val_start"])
        ove = pd.Timestamp(fold["outer_val_end"])

        full_df = build_full_features(
            df=df,
            fit_end_date=train_end_ts,
            config=cfg,
            feature_version="v2",
            base_df=shared_base_v2,
            contamination=float(if_params["contamination"]),
            n_estimators_if=int(if_params["n_estimators"]),
            max_samples_if=if_params["max_samples"],
            n_init_km=int(if_params["n_init_km"]),
        )
        tr_df = _filter_core_train_store_level(
            full_df=full_df,
            dates_arr=dates_arr,
            is_missing_arr=is_missing_arr,
            core_arr=core_arr,
            cutoff_date=train_end_ts,
        )
        ov_mask = (dates_arr >= ovs) & (dates_arr <= ove) & core_arr
        ov_df = full_df.loc[ov_mask].copy()
        assert len(ov_df) == horizon * 54 * len(core_families)

        x_tr, (x_ov,) = _encode_categoricals(tr_df[feature_cols], (ov_df[feature_cols],))
        y_tr_log = np.log1p(np.clip(tr_df["sales"].to_numpy(dtype=np.float64), 0.0, None))

        t_sp = time.perf_counter()
        raw_preds: dict[float, np.ndarray] = {}
        iters_used: dict[str, int] = {}
        for alpha in alphas:
            label = f"p{int(round(alpha * 100))}"
            n_est = int(best_iters_by_alpha[alpha][fname])
            model = lgb.LGBMRegressor(
                **best_params_by_alpha[alpha],
                n_estimators=n_est,
                random_state=seed,
                n_jobs=-1,
                verbosity=-1,
            )
            model.fit(x_tr, y_tr_log)
            z_ov = np.asarray(model.predict(x_ov), dtype=np.float64)
            raw_preds[alpha] = np.clip(np.expm1(z_ov), 0.0, None)
            iters_used[label] = n_est
        refit_fit_seconds[fname] = round(time.perf_counter() - t_sp, 2)
        best_iters_by_split[fname] = iters_used
        print(
            f"  [Refit {fname:11s}] iters={iters_used} | train_rows={len(tr_df):,} | "
            f"{refit_fit_seconds[fname]:.1f}s",
            flush=True,
        )

        oof_raw_frames.append(
            pd.DataFrame(
                {
                    "split_name": fname,
                    "date": pd.to_datetime(ov_df["date"]).astype("datetime64[ns]").to_numpy(),
                    "store_nbr": ov_df["store_nbr"].astype(np.int64).to_numpy(),
                    "family": ov_df["family"].astype(str).to_numpy(),
                    "ml_cluster_id": ov_df["ml_cluster_id"].astype(np.int64).to_numpy(),
                    "y_true": np.clip(ov_df["sales"].to_numpy(dtype=np.float64), 0.0, None),
                    "p10_raw": raw_preds[0.10],
                    "p50_raw": raw_preds[0.50],
                    "p90_raw": raw_preds[0.90],
                }
            )
        )
        del full_df, tr_df, ov_df, x_tr, x_ov
        gc.collect()

    # Local test Refit using strict ceil(mean(best_iter)) of configured 2017 folds.
    lt_refit_trees: dict[float, int] = {}
    for alpha in alphas:
        lt_refit_trees[alpha] = compute_local_test_refit_trees(
            best_iters_by_alpha[alpha], refit_folds=refit_folds
        )
    lt_train_end = pd.Timestamp(lt_split["train_end"])
    lt_start = pd.Timestamp(lt_split["test_start"])
    lt_end = pd.Timestamp(lt_split["test_end"])

    lt_full = build_full_features(
        df=df,
        fit_end_date=lt_train_end,
        config=cfg,
        feature_version="v2",
        base_df=shared_base_v2,
        contamination=float(if_params["contamination"]),
        n_estimators_if=int(if_params["n_estimators"]),
        max_samples_if=if_params["max_samples"],
        n_init_km=int(if_params["n_init_km"]),
    )
    lt_tr_df = _filter_core_train_store_level(
        full_df=lt_full,
        dates_arr=dates_arr,
        is_missing_arr=is_missing_arr,
        core_arr=core_arr,
        cutoff_date=lt_train_end,
    )
    lt_ev_df = lt_full.loc[(dates_arr >= lt_start) & (dates_arr <= lt_end) & core_arr].copy()
    assert len(lt_ev_df) == horizon * 54 * len(core_families)

    x_lt_tr, (x_lt_ev,) = _encode_categoricals(lt_tr_df[feature_cols], (lt_ev_df[feature_cols],))
    y_lt_tr_log = np.log1p(np.clip(lt_tr_df["sales"].to_numpy(dtype=np.float64), 0.0, None))

    t_lt = time.perf_counter()
    lt_raw_preds: dict[float, np.ndarray] = {}
    lt_iters_used: dict[str, int] = {}
    for alpha in alphas:
        label = f"p{int(round(alpha * 100))}"
        n_est = int(lt_refit_trees[alpha])
        model = lgb.LGBMRegressor(
            **best_params_by_alpha[alpha],
            n_estimators=n_est,
            random_state=seed,
            n_jobs=-1,
            verbosity=-1,
        )
        model.fit(x_lt_tr, y_lt_tr_log)
        z_ev = np.asarray(model.predict(x_lt_ev), dtype=np.float64)
        lt_raw_preds[alpha] = np.clip(np.expm1(z_ev), 0.0, None)
        lt_iters_used[label] = n_est
    refit_fit_seconds["local_test"] = round(time.perf_counter() - t_lt, 2)
    best_iters_by_split["local_test"] = lt_iters_used
    print(
        f"  [Refit local_test ] iters={lt_iters_used} | train_rows={len(lt_tr_df):,} | "
        f"{refit_fit_seconds['local_test']:.1f}s",
        flush=True,
    )

    lt_raw_df = pd.DataFrame(
        {
            "split_name": "local_test",
            "date": pd.to_datetime(lt_ev_df["date"]).astype("datetime64[ns]").to_numpy(),
            "store_nbr": lt_ev_df["store_nbr"].astype(np.int64).to_numpy(),
            "family": lt_ev_df["family"].astype(str).to_numpy(),
            "ml_cluster_id": lt_ev_df["ml_cluster_id"].astype(np.int64).to_numpy(),
            "y_true": np.clip(lt_ev_df["sales"].to_numpy(dtype=np.float64), 0.0, None),
            "p10_raw": lt_raw_preds[0.10],
            "p50_raw": lt_raw_preds[0.50],
            "p90_raw": lt_raw_preds[0.90],
        }
    )
    del lt_full, lt_tr_df, lt_ev_df, x_lt_tr, x_lt_ev
    gc.collect()

    # Save 3 TuningStudyArtifact files.
    plateau_delta_note = (
        f"Calibrated for sales-scale Pinball Loss (~30-95 units; patience={plateau_patience}, "
        f"min_delta={plateau_min_delta}, COMPLETE trials only)."
    )
    for alpha in alphas:
        label = f"p{int(round(alpha * 100))}"
        meta = study_meta_by_alpha[alpha]
        payload = {
            "model_name": meta["model_name"],
            "milestone": "m3_tuned",
            "seed": seed,
            "random_state": seed,
            "feature_version": "v2",
            "feature_set_name": "X_full_v2",
            "n_features": len(feature_cols),
            "best_trial_number": meta["best_trial_number"],
            "best_params": best_params_by_alpha[alpha],
            "best_iterations_per_fold": meta["best_iterations_per_fold"],
            "tree_budgets_per_fold": meta["tree_budgets_per_fold"],
            "refit_n_estimators": int(lt_refit_trees[alpha]),
            "refit_local_test_folds": list(refit_folds),
            "cv_mean_rmsle": round(meta["best_value"], 6),
            "cv_std_rmsle": round(meta["cv_std"], 6),
            "cv_mean_pinball": round(meta["best_value"], 6),
            "cv_std_pinball": round(meta["cv_std"], 6),
            "metric_name": f"pinball_loss_alpha_{alpha:.2f}",
            "cv_fold_scores": {k: round(float(v), 6) for k, v in meta["fold_scores"].items()},
            "param_importances": meta["param_importances"],
            "zero_truncation_verified": bool(meta["zero_truncation_verified"]),
            "zero_truncation_per_fold": meta["zero_truncation_per_fold"],
            "n_trials_configured": meta["n_trials_configured"],
            "n_trials_run": meta["n_trials_run"],
            "n_complete": meta["n_complete"],
            "n_pruned": meta["n_pruned"],
            "n_fail": meta["n_fail"],
            "stopped_by_plateau": meta["stopped_by_plateau"],
            "plateau_patience": int(plateau_patience),
            "plateau_min_delta": float(plateau_min_delta),
            "plateau_min_delta_note": plateau_delta_note,
            "unsupervised_params": if_params,
            "protocol_notes": T031_PROTOCOL_NOTES,
            "python_version": python_version,
            "run_signature": run_signature,
            "study_seconds": meta["study_seconds"],
        }
        save_tuning_artifact(tuning_out / f"quantile_{label}_best_params.json", payload)

    # Stage C: Out-of-fold Asymmetric CQR (Global vs Group-wise per-family Top 10).
    oof_all_df = pd.concat(oof_raw_frames, ignore_index=True)
    raw_by_split: dict[str, pd.DataFrame] = {
        "fold_1": oof_all_df.loc[oof_all_df["split_name"] == "fold_1"].reset_index(drop=True),
        "fold_2": oof_all_df.loc[oof_all_df["split_name"] == "fold_2"].reset_index(drop=True),
        "local_test": lt_raw_df.reset_index(drop=True),
    }
    calib_sources = _get_cqr_calib_sources()

    global_preds: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    group_preds: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    global_metrics: dict[str, dict[str, float]] = {}
    group_metrics: dict[str, dict[str, float]] = {}
    global_offsets: dict[str, dict[str, float]] = {}
    group_offsets: dict[str, dict[str, dict[str, float]]] = {}
    raw_metrics: dict[str, dict[str, float]] = {}

    for sp_name in EVAL_SPLITS:
        c_df = oof_all_df.loc[oof_all_df["split_name"].isin(calib_sources[sp_name])]
        t_df = raw_by_split[sp_name]
        yt = t_df["y_true"].to_numpy(dtype=np.float64)
        q_raw_sorted = np.sort(
            np.column_stack(
                [
                    t_df["p10_raw"].to_numpy(dtype=np.float64),
                    t_df["p50_raw"].to_numpy(dtype=np.float64),
                    t_df["p90_raw"].to_numpy(dtype=np.float64),
                ]
            ),
            axis=1,
        )
        raw_metrics[sp_name] = _compute_tail_metrics(
            yt, q_raw_sorted[:, 0], q_raw_sorted[:, 1], q_raw_sorted[:, 2]
        )

        gp10, gp50, gp90, g_off = _apply_cqr_global(c_df, t_df, alpha_low, alpha_high)
        global_preds[sp_name] = (gp10, gp50, gp90)
        global_offsets[sp_name] = g_off
        global_metrics[sp_name] = _compute_tail_metrics(yt, gp10, gp50, gp90)

        wp10, wp50, wp90, w_off = _apply_cqr_groupwise(c_df, t_df, alpha_low, alpha_high)
        group_preds[sp_name] = (wp10, wp50, wp90)
        group_offsets[sp_name] = w_off
        group_metrics[sp_name] = _compute_tail_metrics(yt, wp10, wp50, wp90)

    cqr_mode, cqr_reason = _choose_cqr_mode_from_cv(global_metrics, group_metrics)
    chosen_preds = group_preds if cqr_mode == "groupwise" else global_preds
    chosen_metrics = group_metrics if cqr_mode == "groupwise" else global_metrics
    q_lo_hi_scope = "applied_global" if cqr_mode == "global" else "global_reference"
    print(f"\n[Asymmetric CQR] Selected mode='{cqr_mode}' ({cqr_reason})", flush=True)

    split_frames: list[pd.DataFrame] = []
    split_metrics_out: dict[str, dict[str, Any]] = {}
    total_crossing_rows = 0
    total_eval_rows = 0

    for sp_name in EVAL_SPLITS:
        t_df = raw_by_split[sp_name]
        p10_raw = t_df["p10_raw"].to_numpy(dtype=np.float64)
        p50_raw = t_df["p50_raw"].to_numpy(dtype=np.float64)
        p90_raw = t_df["p90_raw"].to_numpy(dtype=np.float64)
        n_cross = int(((p10_raw > p50_raw) | (p50_raw > p90_raw) | (p10_raw > p90_raw)).sum())
        total_crossing_rows += n_cross
        total_eval_rows += len(t_df)

        p10, p50, p90 = chosen_preds[sp_name]
        assert bool((p10 >= 0.0).all()) and bool((p10 <= p50).all()) and bool((p50 <= p90).all())
        sp_out = pd.DataFrame(
            {
                "split_name": sp_name,
                "date": t_df["date"].to_numpy(),
                "store_nbr": t_df["store_nbr"].to_numpy(dtype=np.int64),
                "family": t_df["family"].to_numpy(),
                "ml_cluster_id": t_df["ml_cluster_id"].to_numpy(dtype=np.int64),
                "y_true": t_df["y_true"].to_numpy(dtype=np.float64),
                "p10": p10,
                "p50": p50,
                "p90": p90,
            }
        )
        split_frames.append(sp_out)
        split_metrics_out[sp_name] = {
            **chosen_metrics[sp_name],
            "raw_before_cqr": raw_metrics[sp_name],
            "cqr_global_offsets": global_offsets[sp_name],
            "cqr_groupwise_offsets": group_offsets[sp_name],
            "cqr_calib_folds": list(calib_sources[sp_name]),
            "crossing_rows_before_sort": n_cross,
            "crossing_pct_before_sort": round(100.0 * n_cross / len(t_df), 4),
            "refit_iterations": best_iters_by_split[sp_name],
            "fit_seconds": refit_fit_seconds[sp_name],
        }
        m = chosen_metrics[sp_name]
        print(
            f"  [{sp_name:10s} | {cqr_mode}] Pinball=({m['pinball_p10']:.4f}, {m['pinball_p50']:.4f}, {m['pinball_p90']:.4f}) | "
            f"<P10={m['below_p10_pct']:.2f}% | >P90={m['above_p90_pct']:.2f}% | Cov={m['coverage_pct']:.2f}% | "
            f"SS={m['mean_safety_stock']:.2f}",
            flush=True,
        )

    preds_df = (
        pd.concat(split_frames, ignore_index=True)[OUTPUT_COLUMNS]
        .sort_values(["split_name", "date", "store_nbr", "family"], kind="mergesort")
        .reset_index(drop=True)
    )
    assert len(preds_df) == 3 * horizon * 54 * 10
    assert int(preds_df.isna().sum().sum()) == 0
    assert not preds_df.duplicated(subset=["split_name", "date", "store_nbr", "family"]).any()
    assert bool((preds_df["p10"] >= 0.0).all())
    assert bool((preds_df["p10"] <= preds_df["p50"]).all()) and bool((preds_df["p50"] <= preds_df["p90"]).all())

    # Per-family breakdown on local_test (raw, global, groupwise, and chosen).
    lt_df_final = preds_df.loc[preds_df["split_name"] == "local_test"]
    lt_raw_frame = raw_by_split["local_test"]
    lt_yt = lt_raw_frame["y_true"].to_numpy(dtype=np.float64)
    lt_fams = lt_raw_frame["family"].astype(str).to_numpy()
    lt_raw_sorted = np.sort(
        np.column_stack(
            [
                lt_raw_frame["p10_raw"].to_numpy(dtype=np.float64),
                lt_raw_frame["p50_raw"].to_numpy(dtype=np.float64),
                lt_raw_frame["p90_raw"].to_numpy(dtype=np.float64),
            ]
        ),
        axis=1,
    )
    gp10_lt, gp50_lt, gp90_lt = global_preds["local_test"]
    wp10_lt, wp50_lt, wp90_lt = group_preds["local_test"]

    per_family_lt: dict[str, dict[str, float]] = {}
    per_family_lt_comparison: dict[str, dict[str, dict[str, float]]] = {}
    for fam in core_families:
        sub = lt_df_final.loc[lt_df_final["family"] == fam]
        per_family_lt[fam] = _compute_tail_metrics(
            sub["y_true"].to_numpy(), sub["p10"].to_numpy(), sub["p50"].to_numpy(), sub["p90"].to_numpy()
        )
        fmask = lt_fams == fam
        per_family_lt_comparison[fam] = {
            "raw_before_cqr": _compute_tail_metrics(
                lt_yt[fmask], lt_raw_sorted[fmask, 0], lt_raw_sorted[fmask, 1], lt_raw_sorted[fmask, 2]
            ),
            "global": _compute_tail_metrics(
                lt_yt[fmask], gp10_lt[fmask], gp50_lt[fmask], gp90_lt[fmask]
            ),
            "groupwise": _compute_tail_metrics(
                lt_yt[fmask], wp10_lt[fmask], wp50_lt[fmask], wp90_lt[fmask]
            ),
        }

    lt = chosen_metrics["local_test"]
    val_mean = {
        "pinball_p10": round((chosen_metrics["fold_1"]["pinball_p10"] + chosen_metrics["fold_2"]["pinball_p10"]) / 2.0, 4),
        "pinball_p50": round((chosen_metrics["fold_1"]["pinball_p50"] + chosen_metrics["fold_2"]["pinball_p50"]) / 2.0, 4),
        "pinball_p90": round((chosen_metrics["fold_1"]["pinball_p90"] + chosen_metrics["fold_2"]["pinball_p90"]) / 2.0, 4),
        "empirical_coverage_pct": round(
            (chosen_metrics["fold_1"]["coverage_pct"] + chosen_metrics["fold_2"]["coverage_pct"]) / 2.0, 2
        ),
        "below_p10_pct": round(
            (chosen_metrics["fold_1"]["below_p10_pct"] + chosen_metrics["fold_2"]["below_p10_pct"]) / 2.0, 2
        ),
        "above_p90_pct": round(
            (chosen_metrics["fold_1"]["above_p90_pct"] + chosen_metrics["fold_2"]["above_p90_pct"]) / 2.0, 2
        ),
    }
    total_wall_sec = round(time.perf_counter() - t_total0, 2)

    metrics_payload: dict[str, Any] = {
        "milestone": "m3_tuned",
        "feature_version": "v2",
        "feature_set_name": "X_full_v2",
        "cqr_mode": cqr_mode,
        "cqr_selection_reason": cqr_reason,
        "pinball_p10": lt["pinball_p10"],
        "pinball_p50": lt["pinball_p50"],
        "pinball_p90": lt["pinball_p90"],
        "empirical_coverage_pct": lt["empirical_coverage_pct"],
        "coverage_pct": lt["coverage_pct"],
        "below_p10_pct": lt["below_p10_pct"],
        "above_p90_pct": lt["above_p90_pct"],
        "q_lo": global_offsets["local_test"]["q_lo"],
        "q_hi": global_offsets["local_test"]["q_hi"],
        "q_lo_hi_scope": q_lo_hi_scope,
        "cqr_global_offsets": global_offsets,
        "cqr_groupwise_offsets_local_test": group_offsets["local_test"],
        "zero_truncation_verified": all_zero_trunc_verified,
        "zero_truncation_by_alpha": zero_trunc_by_alpha,
        "unsupervised_params": if_params,
        "protocol_notes": T031_PROTOCOL_NOTES,
        "python_version": python_version,
        "run_signature": run_signature,
        "dry_run": bool(dry_run),
        "val_mean": val_mean,
        "splits": split_metrics_out,
        "groupwise_comparison": {
            "raw_before_cqr": raw_metrics,
            "global": global_metrics,
            "groupwise": group_metrics,
            "global_offsets": global_offsets,
            "groupwise_offsets_local_test": group_offsets["local_test"],
        },
        "per_family_local_test": per_family_lt,
        "per_family_local_test_comparison": per_family_lt_comparison,
        "core_families": core_families,
        "alphas": alphas,
        "n_trials_per_alpha": n_trials,
        "plateau_patience": int(plateau_patience),
        "plateau_min_delta": float(plateau_min_delta),
        "fit_seconds": total_wall_sec,
        "crossing_rows_before_sort": total_crossing_rows,
        "crossing_pct_before_sort": round(100.0 * total_crossing_rows / total_eval_rows, 4),
    }

    _validate_quantile_outputs_contract(preds_df, metrics_payload)

    pred_out.parent.mkdir(parents=True, exist_ok=True)
    metrics_out.parent.mkdir(parents=True, exist_ok=True)
    preds_df.to_parquet(pred_out, index=False)
    save_tuning_artifact(metrics_out, metrics_payload)

    print(
        f"\n[T031 Summary | dry_run={dry_run}] mode={cqr_mode} (q_lo_hi_scope={q_lo_hi_scope}) | "
        f"zero_trunc={all_zero_trunc_verified} | "
        f"local_test: Pinball=({lt['pinball_p10']}, {lt['pinball_p50']}, {lt['pinball_p90']}) | "
        f"<P10={lt['below_p10_pct']}% | >P90={lt['above_p90_pct']}% | Cov={lt['coverage_pct']}% | "
        f"total_time={total_wall_sec:.1f}s",
        flush=True,
    )
    print(f"Saved predictions: {pred_out} ({len(preds_df):,} rows)", flush=True)
    print(f"Saved metrics:     {metrics_out}", flush=True)
    return preds_df, metrics_payload


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="DS-09 / T031 LightGBM Quantile + Asymmetric CQR")
    parser.add_argument(
        "--mode",
        choices=("v4", "v41"),
        default="v41",
        help="Run legacy v4 quantile ('v4') or T031 v4.1 Optuna + Asymmetric CQR ('v41').",
    )
    parser.add_argument(
        "--trials",
        type=int,
        default=None,
        help="Optional override for Optuna trials per quantile alpha (default from config.yaml: 35).",
    )
    parser.add_argument(
        "--if-tuning-path",
        type=Path,
        default=DEFAULT_IF_TUNING_PATH,
        help="Path to T026 isolation_forest_best_params.json (falls back cleanly to config.yaml if absent).",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume existing SQLite Optuna studies if run_signature matches.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Run fast smoke validation into tuning/dry_run/ without touching official artifacts.",
    )
    parser.add_argument(
        "--plateau-patience",
        type=int,
        default=DEFAULT_PLATEAU_PATIENCE,
        help="StopOnPlateau patience (COMPLETE trials only; default: 12).",
    )
    parser.add_argument(
        "--plateau-min-delta",
        type=float,
        default=DEFAULT_PLATEAU_MIN_DELTA_PINBALL,
        help="StopOnPlateau min_delta on sales-scale Pinball Loss (default: 0.05).",
    )
    parser.add_argument(
        "--pred-path",
        type=Path,
        default=DEFAULT_PRED_PATH,
        help="Output path for quantile_predictions.parquet.",
    )
    parser.add_argument(
        "--metrics-path",
        type=Path,
        default=DEFAULT_METRICS_PATH,
        help="Output path for quantile.json.",
    )
    parser.add_argument(
        "--tuning-dir",
        type=Path,
        default=DEFAULT_TUNING_DIR,
        help="Output directory for quantile_{p10,p50,p90}_best_params.json.",
    )
    args = parser.parse_args()
    if args.mode == "v4":
        run_quantile_training(pred_path=args.pred_path, metrics_path=args.metrics_path)
    else:
        run_quantile_training_v41(
            pred_path=args.pred_path,
            metrics_path=args.metrics_path,
            tuning_dir=args.tuning_dir,
            if_tuning_path=args.if_tuning_path,
            n_trials_override=args.trials,
            resume=args.resume,
            dry_run=args.dry_run,
            plateau_patience=args.plateau_patience,
            plateau_min_delta=args.plateau_min_delta,
        )
