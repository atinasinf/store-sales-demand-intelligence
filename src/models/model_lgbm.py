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

import inspect
import json
import sys
import time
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
)
from src.features.features_full import (  # noqa: E402
    FULL_FEATURE_COLUMNS,
    build_full_features,
)
from src.models.validation import (  # noqa: E402
    EVAL_SPLITS,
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


if __name__ == "__main__":
    run_lgbm_ablation()
