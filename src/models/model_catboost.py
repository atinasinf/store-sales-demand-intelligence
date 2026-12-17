"""DS-08: CatBoost Regressor training, evaluation, and Champion Model selection.

Owner: TV2 | Reviewer: TV3
Aligned with `config/config.yaml`, `src/features/features_full.py` (DS-05b),
`src/models/validation.py` (DS-01), and the clean DS-09 training protocol:
  - Builds leak-free `X_full` (30 features) per split via `build_full_features`
    reusing a single `build_base_features` pass on the full calendar grid.
  - Filters `~is_missing_day` on Train only (keeping all 28,512 Eval rows).
  - Uses a strict in-Train chronological inner-validation split (last `horizon`
    days <= `train_end`) for `early_stopping_rounds=50` on all 3 splits
    (`fold_1`, `fold_2`, `local_test`) so Val/Test labels are never touched.
  - Uses the 6 categorical features cast to string:
    store_nbr, family, city, state, store_type, ml_cluster_id.
  - Trains on `log1p(sales)` with RMSE loss, `random_seed=42`, `depth=6`,
    `learning_rate=0.08`, and predicts via `clip(expm1(y_pred_log), 0, None)`.
  - Outputs `data/artifacts/predictions/catboost.parquet` and
    `data/artifacts/metrics/catboost.json`, and compares against LightGBM when
    `data/artifacts/metrics/lightgbm.json` is available.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor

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
    rmsle,
)

DEFAULT_CONFIG_PATH = REPO_ROOT / "config" / "config.yaml"
DEFAULT_DATASET_PATH = REPO_ROOT / "data" / "artifacts" / "ml_base_dataset.parquet"
DEFAULT_PRED_PATH = REPO_ROOT / "data" / "artifacts" / "predictions" / "catboost.parquet"
DEFAULT_METRICS_PATH = REPO_ROOT / "data" / "artifacts" / "metrics" / "catboost.json"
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


def _prepare_features(df: pd.DataFrame) -> pd.DataFrame:
    """Select `FULL_FEATURE_COLUMNS` and cast the 6 categorical columns to str."""
    x = df[FULL_FEATURE_COLUMNS].copy()
    for col in CAT_FEATURES:
        x[col] = x[col].astype(str)
    return x


def _make_model(seed: int) -> CatBoostRegressor:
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
    )


def _train_single_split(
    full_df: pd.DataFrame,
    is_missing_arr: np.ndarray,
    cfg: dict[str, Any],
    split_name: str,
    seed: int,
    horizon: int,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Train and evaluate CatBoost on one split using ~is_missing_day and inner-val ES."""
    dates_ts = pd.to_datetime(full_df["date"])
    train_mask, eval_mask = get_split_masks(dates_ts, cfg, split_name)

    train_clean_mask = train_mask.to_numpy(dtype=bool) & (~is_missing_arr)
    train_df = full_df.loc[train_clean_mask]
    eval_df = full_df.loc[eval_mask]

    expected_eval_rows = horizon * 54 * 33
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

    x_eval = _prepare_features(eval_df)
    y_eval_true = np.clip(eval_df["sales"].to_numpy(dtype=float), 0.0, None)

    model = _make_model(seed=seed)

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

    y_pred_log = model.predict(x_eval)
    y_pred = np.clip(np.expm1(y_pred_log), 0.0, None)
    assert bool((y_pred >= 0.0).all()), f"Negative predictions in '{split_name}'"
    assert bool(np.isfinite(y_pred).all()), f"Non-finite predictions in '{split_name}'"

    split_rmsle = rmsle(y_eval_true, y_pred)
    split_mae = mae(y_eval_true, y_pred)

    pred_out = pd.DataFrame(
        {
            "split_name": split_name,
            "date": pd.to_datetime(eval_df["date"]).astype("datetime64[ns]"),
            "store_nbr": eval_df["store_nbr"].astype(np.int64),
            "family": eval_df["family"].astype(str),
            "y_true": y_eval_true,
            "y_pred": y_pred,
            "onpromotion": eval_df["onpromotion"].to_numpy(),
            "ml_cluster_id": eval_df["ml_cluster_id"].astype(np.int64),
        }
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


def run_catboost(
    config_path: str | Path = DEFAULT_CONFIG_PATH,
    dataset_path: str | Path = DEFAULT_DATASET_PATH,
    pred_path: str | Path = DEFAULT_PRED_PATH,
    metrics_path: str | Path = DEFAULT_METRICS_PATH,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Run DS-08 CatBoost across fold_1, fold_2, and local_test and save artifacts."""
    cfg = load_config(config_path)
    seed = int(cfg["project"]["random_seed"])
    horizon = int(cfg["forecast"]["horizon"])

    t_total = time.perf_counter()
    raw_df = pd.read_parquet(dataset_path)
    raw_df["date"] = pd.to_datetime(raw_df["date"]).astype("datetime64[ns]")
    raw_df = raw_df.sort_values(
        ["store_nbr", "family", "date"], kind="mergesort"
    ).reset_index(drop=True)

    base_df = build_base_features(raw_df, cfg)
    assert (raw_df["store_nbr"].to_numpy() == base_df["store_nbr"].to_numpy()).all()
    assert (raw_df["family"].to_numpy() == base_df["family"].to_numpy()).all()
    assert (
        pd.to_datetime(raw_df["date"]).to_numpy()
        == pd.to_datetime(base_df["date"]).to_numpy()
    ).all()
    is_missing_arr = raw_df["is_missing_day"].fillna(False).to_numpy(dtype=bool)

    split_frames: list[pd.DataFrame] = []
    split_metrics: dict[str, dict[str, Any]] = {}

    for split_name in EVAL_SPLITS:
        print(f"\n=== [DS-08 CatBoost] Building X_full & training '{split_name}' ===")
        full_df = build_full_features(raw_df, cfg, split_name=split_name, base_df=base_df)
        pred_df, sm = _train_single_split(
            full_df=full_df,
            is_missing_arr=is_missing_arr,
            cfg=cfg,
            split_name=split_name,
            seed=seed,
            horizon=horizon,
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

    preds_df = (
        pd.concat(split_frames, ignore_index=True)[PRED_COLUMNS]
        .sort_values(["split_name", "date", "store_nbr", "family"], kind="mergesort")
        .reset_index(drop=True)
    )

    expected_rows = len(EVAL_SPLITS) * horizon * 54 * 33
    assert len(preds_df) == expected_rows, (
        f"Expected {expected_rows:,} prediction rows, got {len(preds_df):,}"
    )
    assert int(preds_df.isna().sum().sum()) == 0, "NaNs found in catboost.parquet!"
    assert not preds_df.duplicated(subset=["split_name", "date", "store_nbr", "family"]).any(), (
        "Duplicate keys found in catboost.parquet!"
    )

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


if __name__ == "__main__":
    preds, cb_metrics = run_catboost()
    print(
        f"\n[DS-08 CatBoost Summary] rows={len(preds):,} | "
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
