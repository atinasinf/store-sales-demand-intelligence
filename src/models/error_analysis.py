"""DS-11 & T033: Champion Error Analysis (Mốc 0 vs Mốc 3) with Preview/Final modes.

Owner: TV2 | Reviewer: TV1 (QA-18)
Supports two strict CLI modes:
  - `--mode preview`: Dry-run against LightGBM M3 (`T029`) vs LightGBM M0 baseline,
    writing strictly into `data/artifacts/t033_preview/` without touching official files.
  - `--mode final` (default): Validates both LightGBM (`T029`) and CatBoost (`T030`) M3
    artifacts and `champion_comparison`, verifies Parquet-recomputed metrics against JSON,
    and updates `data/artifacts/metrics/error_analysis.json`, `docs/error_analysis_report.md`,
    and `docs/figures/error_*.png`.

Preserves all 4 DS-11 dimensions (`ml_cluster_id`, `family`, `promotion_group`, `zero_group`)
plus `split_name`, `is_holiday_off`, and raw EDA `is_event` flag, and adds T033 targeted
analyses for `SCHOOL AND OFFICE SUPPLIES`, holiday weekend `2017-08-12..13`, and `CLEANING`
(point forecast + Quantile interval when T031 is available).
"""

from __future__ import annotations

import argparse
import json
import math
import platform
import sys
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.features.clustering import _describe_persona, fit_fold_clusters  # noqa: E402
from src.models.model_catboost import select_champion_model  # noqa: E402
from src.models.validation import EVAL_SPLITS, get_split_masks, load_config  # noqa: E402

DEFAULT_CONFIG_PATH = REPO_ROOT / "config" / "config.yaml"
DEFAULT_DATASET_PATH = REPO_ROOT / "data" / "artifacts" / "ml_base_dataset.parquet"
DEFAULT_ARTIFACTS_DIR = REPO_ROOT / "data" / "artifacts"
DEFAULT_M0_DIR = REPO_ROOT / "data" / "artifacts_m0_v4"
DEFAULT_PRED_DIR = DEFAULT_ARTIFACTS_DIR / "predictions"
DEFAULT_METRICS_DIR = DEFAULT_ARTIFACTS_DIR / "metrics"
DEFAULT_FIGURES_DIR = REPO_ROOT / "docs" / "figures"
DEFAULT_OUTPUT_JSON = DEFAULT_METRICS_DIR / "error_analysis.json"
DEFAULT_REPORT_MD = REPO_ROOT / "docs" / "error_analysis_report.md"
DEFAULT_PREVIEW_DIR = DEFAULT_ARTIFACTS_DIR / "t033_preview"

KEYS: list[str] = ["split_name", "date", "store_nbr", "family"]
EXPECTED_N_STORES = 54
EXPECTED_N_FAMILIES = 33
EXPECTED_ROWS_PER_SPLIT = 16 * EXPECTED_N_STORES * EXPECTED_N_FAMILIES
EXPECTED_TOTAL_ROWS = 3 * EXPECTED_ROWS_PER_SPLIT
M3_TIE_BREAK_DELTA = 0.0005

READ_BASE_COLS: list[str] = [
    "date",
    "store_nbr",
    "family",
    "sales",
    "onpromotion",
    "is_missing_day",
    "is_weekend",
    "is_holiday_off",
    "is_event",
    "is_payday_cycle",
]


def _is_finite_num(val: Any) -> bool:
    return (
        not isinstance(val, bool)
        and isinstance(val, (int, float, np.integer, np.floating))
        and math.isfinite(float(val))
    )


def _to_json_safe(obj: Any) -> Any:
    """Recursively convert NumPy/pandas values and map NaN/Inf to None for strict JSON."""
    if isinstance(obj, dict):
        return {str(k): _to_json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_json_safe(v) for v in obj]
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        v = float(obj)
        return v if math.isfinite(v) else None
    if isinstance(obj, pd.Timestamp):
        return obj.strftime("%Y-%m-%d")
    if pd.isna(obj):
        return None
    return obj


def _fmt_vi(val: float | None, decimals: int = 2, signed: bool = False) -> str:
    """Format numeric value with Vietnamese decimal comma."""
    if val is None or not math.isfinite(float(val)):
        return "N/A"
    spec = f"{float(val):+.{decimals}f}" if signed else f"{float(val):.{decimals}f}"
    return spec.replace(".", ",")


def _fmt_int_vi(val: int | float) -> str:
    return f"{int(val):,}".replace(",", ".")


def resolve_champion_model(metrics_dir: str | Path = DEFAULT_METRICS_DIR) -> str:
    """Legacy helper resolving Champion name from DS-08 comparison."""
    m_dir = Path(metrics_dir)
    cmp_res = select_champion_model(
        catboost_metrics_path=m_dir / "catboost.json",
        lightgbm_metrics_path=m_dir / "lightgbm.json",
    )
    if cmp_res is not None:
        return str(cmp_res["champion_model"])
    if (m_dir / "lightgbm.json").exists():
        return "lightgbm"
    return "catboost"


def _read_verified_m3_metrics(metrics_dir: Path, model: str) -> dict[str, Any]:
    path = metrics_dir / f"{model}.json"
    if not path.is_file():
        raise FileNotFoundError(f"Missing M3 metrics file for '{model}': {path}")
    data = json.loads(path.read_text(encoding="utf-8"))
    if data.get("milestone") != "m3_tuned":
        raise ValueError(
            f"Model '{model}' is not at milestone 'm3_tuned' (got {data.get('milestone')!r})"
        )
    if data.get("zero_truncation_verified") is not True:
        raise ValueError(
            f"Model '{model}' does not have zero_truncation_verified=true"
        )
    return data


def _verify_champion_comparison(
    lgb: dict[str, Any],
    cb: dict[str, Any],
) -> tuple[str, str, dict[str, Any]]:
    """Cross-check T030 champion_comparison against both M3 JSONs before final publish."""
    winner = cb.get("champion_model")
    if winner not in {"lightgbm", "catboost"}:
        raise ValueError(
            f"T030 champion_model must be 'lightgbm' or 'catboost', got {winner!r}"
        )
    comp = cb.get("champion_comparison")
    if not isinstance(comp, dict):
        raise ValueError("T030 catboost.json is missing 'champion_comparison' dict")
    if comp.get("champion_model") != winner:
        raise ValueError(
            f"champion_comparison.champion_model={comp.get('champion_model')!r} "
            f"!= champion_model={winner!r}"
        )

    for name, src in (("catboost", cb), ("lightgbm", lgb)):
        comp_m = comp.get(name)
        if not isinstance(comp_m, dict):
            raise ValueError(f"champion_comparison missing '{name}' entry")
        rmsle_src = src.get("cv_5fold_mean_rmsle")
        rmsle_cmp = comp_m.get("cv_5fold_mean_rmsle")
        if not (_is_finite_num(rmsle_src) and _is_finite_num(rmsle_cmp)):
            raise ValueError(f"Missing finite cv_5fold_mean_rmsle for '{name}'")
        if abs(float(rmsle_src) - float(rmsle_cmp)) > 1e-5:
            raise ValueError(
                f"champion_comparison mismatch for '{name}' RMSLE: "
                f"comparison={rmsle_cmp} vs json={rmsle_src}"
            )
        mae_src = src.get("cv_mean_mae", src.get("cv_5fold_mean_mae"))
        mae_cmp = comp_m.get("cv_mean_mae")
        if _is_finite_num(mae_src) and _is_finite_num(mae_cmp):
            if abs(float(mae_src) - float(mae_cmp)) > 1e-3:
                raise ValueError(
                    f"champion_comparison mismatch for '{name}' MAE: "
                    f"comparison={mae_cmp} vs json={mae_src}"
                )

    # Re-verify selection rule independently
    c_r = float(comp["catboost"]["cv_5fold_mean_rmsle"])
    l_r = float(comp["lightgbm"]["cv_5fold_mean_rmsle"])
    diff = l_r - c_r
    if abs(diff) >= M3_TIE_BREAK_DELTA:
        expected = "catboost" if c_r < l_r else "lightgbm"
    else:
        c_m = float(comp["catboost"]["cv_mean_mae"])
        l_m = float(comp["lightgbm"]["cv_mean_mae"])
        if c_m != l_m:
            expected = "catboost" if c_m < l_m else "lightgbm"
        else:
            c_s = float(comp["catboost"]["cv_5fold_std_rmsle"])
            l_s = float(comp["lightgbm"]["cv_5fold_std_rmsle"])
            if c_s == l_s:
                raise ValueError("Exact tie between CatBoost and LightGBM requires manual review")
            expected = "catboost" if c_s < l_s else "lightgbm"
    if expected != winner:
        raise ValueError(
            f"Independent Champion rule gave '{expected}' but T030 recorded '{winner}'"
        )
    reason = str(cb.get("champion_reason") or comp.get("reason") or "")
    return winner, reason, comp


def resolve_analysis_model(
    mode: str,
    metrics_dir: str | Path = DEFAULT_METRICS_DIR,
) -> tuple[str, dict[str, Any], str | None, dict[str, Any] | None]:
    """Select analysis model strictly per mode ('preview' -> T029 LGB; 'final' -> T030 winner)."""
    m_dir = Path(metrics_dir)
    lgb = _read_verified_m3_metrics(m_dir, "lightgbm")
    if mode == "preview":
        return "lightgbm", lgb, None, None
    if mode != "final":
        raise ValueError(f"Unsupported mode '{mode}'; expected 'preview' or 'final'")
    cb = _read_verified_m3_metrics(m_dir, "catboost")
    winner, reason, comp = _verify_champion_comparison(lgb, cb)
    selected = lgb if winner == "lightgbm" else cb
    return winner, selected, reason, comp


def compute_error_metrics(y_true: Any, y_pred: Any) -> dict[str, Any]:
    """Compute exact RMSLE, MAE, signed bias, and means on paired arrays."""
    y = np.asarray(y_true, dtype=float)
    pred = np.asarray(y_pred, dtype=float)
    if y.shape != pred.shape or y.size == 0:
        raise ValueError("Empty or mismatched y_true/y_pred arrays")
    if not (np.isfinite(y).all() and np.isfinite(pred).all()):
        raise ValueError("Non-finite values in y_true/y_pred")
    if (y < 0.0).any() or (pred < 0.0).any():
        raise ValueError("Negative values in y_true/y_pred")
    err = pred - y
    return {
        "samples": int(y.size),
        "rmsle": float(np.sqrt(np.mean((np.log1p(pred) - np.log1p(y)) ** 2))),
        "mae": float(np.mean(np.abs(err))),
        "bias": float(np.mean(err)),
        "mean_y_true": float(np.mean(y)),
        "mean_y_pred": float(np.mean(pred)),
    }


def improvement_pct(old: float, new: float) -> float | None:
    """Return 100 * (old - new) / old; positive means improved, negative means worse."""
    if not math.isfinite(float(old)) or float(old) == 0.0:
        return None
    return float(100.0 * (float(old) - float(new)) / float(old))


def compare_milestones(df: pd.DataFrame) -> dict[str, Any]:
    """Compare M0 (`y_pred_m0`) vs M3 (`y_pred_m3`) on a paired DataFrame."""
    old = compute_error_metrics(df["y_true"], df["y_pred_m0"])
    new = compute_error_metrics(df["y_true"], df["y_pred_m3"])
    return {
        "samples": int(len(df)),
        "m0": old,
        "m3": new,
        "rmsle_improvement_pct": improvement_pct(old["rmsle"], new["rmsle"]),
        "mae_improvement_pct": improvement_pct(old["mae"], new["mae"]),
        "absolute_bias_reduction": float(abs(old["bias"]) - abs(new["bias"])),
    }


def compare_by_group(paired: pd.DataFrame, column: str) -> pd.DataFrame:
    """Compute M0 vs M3 comparison table grouped by `column`."""
    rows: list[dict[str, Any]] = []
    for value, g in paired.groupby(column, observed=True, dropna=False):
        res = compare_milestones(g)
        row: dict[str, Any] = {column: value, "samples": int(len(g))}
        for metric in ("rmsle", "mae", "bias", "mean_y_true", "mean_y_pred"):
            row[f"{metric}_m0"] = res["m0"][metric]
            row[f"{metric}_m3"] = res["m3"][metric]
        row["rmsle_improvement_pct"] = res["rmsle_improvement_pct"]
        row["mae_improvement_pct"] = res["mae_improvement_pct"]
        row["absolute_bias_reduction"] = res["absolute_bias_reduction"]
        rows.append(row)
    return pd.DataFrame(rows)


def compute_interval_metrics(df: pd.DataFrame) -> dict[str, Any]:
    """Compute P10-P90 empirical coverage, tails, crossing rate, and mean width."""
    cols = ["y_true", "p10", "p50", "p90"]
    if df.empty:
        raise ValueError("Empty quantile DataFrame")
    arr = df[cols].to_numpy(dtype=float)
    if not np.isfinite(arr).all() or (arr < 0.0).any():
        raise ValueError("Invalid (non-finite or negative) quantile values")
    y, lo, mid, hi = (df[c].to_numpy(dtype=float) for c in cols)
    return {
        "samples": int(len(df)),
        "coverage_pct": float(100.0 * np.mean((y >= lo) & (y <= hi))),
        "below_p10_pct": float(100.0 * np.mean(y < lo)),
        "above_p90_pct": float(100.0 * np.mean(y > hi)),
        "crossing_pct": float(100.0 * np.mean((lo > mid) | (mid > hi))),
        "mean_interval_width": float(np.mean(hi - lo)),
    }


def evaluate_group(df: pd.DataFrame, column: str) -> pd.DataFrame:
    """Aggregate sample count, MAE, MSLE, RMSLE, and mean signed error (bias) by group."""
    if column not in df.columns:
        raise KeyError(f"Column '{column}' not found in DataFrame")
    result = (
        df.groupby(column, observed=False)
        .agg(
            samples=("y_true", "size"),
            MAE=("absolute_error", "mean"),
            MSLE=("squared_log_error", "mean"),
            bias=("error", "mean"),
            mean_y_true=("y_true", "mean"),
            mean_y_pred=("y_pred", "mean"),
        )
        .reset_index()
    )
    result["RMSLE"] = np.sqrt(result["MSLE"])
    ordered_cols = [
        column,
        "samples",
        "RMSLE",
        "MAE",
        "bias",
        "MSLE",
        "mean_y_true",
        "mean_y_pred",
    ]
    return (
        result[ordered_cols]
        .sort_values("RMSLE", ascending=False)
        .reset_index(drop=True)
    )


def load_and_validate_predictions(
    pred_path: str | Path,
    cfg: dict[str, Any],
    expected_rows_per_split: int | None = EXPECTED_ROWS_PER_SPLIT,
) -> pd.DataFrame:
    """Strictly load and validate predictions Parquet before any clipping or merging."""
    path = Path(pred_path)
    if not path.is_file():
        raise FileNotFoundError(f"Prediction file not found: {path}")
    req = KEYS + ["y_true", "y_pred"]
    df = pd.read_parquet(path, columns=req).copy()
    if df.empty:
        raise ValueError(f"Empty prediction file: {path}")
    if df[req].isna().any().any():
        raise ValueError(f"Missing values detected in {path}")

    df["split_name"] = df["split_name"].astype(str)
    df["date"] = pd.to_datetime(df["date"]).astype("datetime64[ns]")
    df["store_nbr"] = df["store_nbr"].astype(np.int64)
    df["family"] = df["family"].astype(str)
    df["y_true"] = df["y_true"].astype(float)
    df["y_pred"] = df["y_pred"].astype(float)

    vals = df[["y_true", "y_pred"]].to_numpy(dtype=float)
    if not np.isfinite(vals).all():
        raise ValueError(f"Non-finite y_true/y_pred detected in {path}")
    if (vals < 0.0).any():
        raise ValueError(f"Negative y_true/y_pred detected in {path}")
    if df.duplicated(KEYS).any():
        raise ValueError(f"Duplicate keys detected in {path}")

    actual_splits = set(df["split_name"].unique())
    expected_splits = set(EVAL_SPLITS)
    if actual_splits != expected_splits:
        raise ValueError(
            f"Split mismatch in {path}: got {sorted(actual_splits)}, expected {sorted(expected_splits)}"
        )

    for split_name in EVAL_SPLITS:
        sub = df.loc[df["split_name"] == split_name]
        if expected_rows_per_split is not None and len(sub) != expected_rows_per_split:
            raise ValueError(
                f"Expected {expected_rows_per_split} rows in '{split_name}' of {path}, got {len(sub)}"
            )
        split_cfg = cfg["splits"][split_name]
        prefix = "test" if split_name == "local_test" else "val"
        win_start = pd.Timestamp(split_cfg[f"{prefix}_start"])
        win_end = pd.Timestamp(split_cfg[f"{prefix}_end"])
        if sub["date"].min() < win_start or sub["date"].max() > win_end:
            raise ValueError(
                f"Out-of-window dates in '{split_name}' of {path}: "
                f"[{sub['date'].min()}, {sub['date'].max()}] vs [{win_start}, {win_end}]"
            )
    return df


def pair_predictions(
    m0_df: pd.DataFrame,
    m3_df: pd.DataFrame,
) -> pd.DataFrame:
    """Order-independent 1:1 outer merge verifying exact key match and identical y_true."""
    paired = m0_df.merge(
        m3_df,
        on=KEYS,
        how="outer",
        suffixes=("_m0", "_m3"),
        indicator=True,
        validate="one_to_one",
    )
    if not paired["_merge"].eq("both").all():
        counts = paired["_merge"].value_counts().to_dict()
        raise ValueError(f"Key mismatch between M0 and M3 predictions: {counts}")
    if not np.allclose(
        paired["y_true_m0"].to_numpy(dtype=float),
        paired["y_true_m3"].to_numpy(dtype=float),
        rtol=0.0,
        atol=1e-9,
    ):
        raise ValueError("y_true mismatch between M0 and M3 predictions!")
    paired = (
        paired.rename(columns={"y_true_m0": "y_true"})
        .drop(columns=["_merge", "y_true_m3"])
        .sort_values(KEYS, kind="mergesort")
        .reset_index(drop=True)
    )
    return paired


def verify_parquet_matches_metrics(
    m3_df: pd.DataFrame,
    metrics_json: dict[str, Any],
    model_name: str,
) -> None:
    """Confirm Parquet-recomputed RMSLE/MAE match the selected model's JSON per split."""
    for split_name, prefix in (
        ("fold_1", "val_f1"),
        ("fold_2", "val_f2"),
        ("local_test", "test"),
    ):
        sub = m3_df.loc[m3_df["split_name"] == split_name]
        stats = compute_error_metrics(sub["y_true"], sub["y_pred"])
        exp_r = metrics_json.get(f"{prefix}_rmsle")
        exp_m = metrics_json.get(f"{prefix}_mae")
        if _is_finite_num(exp_r) and abs(stats["rmsle"] - float(exp_r)) > 1e-6:
            raise ValueError(
                f"{model_name} Parquet vs JSON RMSLE mismatch on {split_name}: "
                f"parquet={stats['rmsle']:.6f} vs json={float(exp_r):.6f}"
            )
        if _is_finite_num(exp_m) and abs(stats["mae"] - float(exp_m)) > 1e-4:
            raise ValueError(
                f"{model_name} Parquet vs JSON MAE mismatch on {split_name}: "
                f"parquet={stats['mae']:.4f} vs json={float(exp_m):.4f}"
            )


def build_enriched_eval_frame(
    champion_model: str,
    cfg: dict[str, Any],
    dataset_path: str | Path = DEFAULT_DATASET_PATH,
    pred_dir: str | Path = DEFAULT_PRED_DIR,
    expected_rows_per_split: int | None = EXPECTED_ROWS_PER_SPLIT,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load validated predictions and enrich leak-free per split with v4.1 clusters, promo, zero_rate."""
    pred_path = Path(pred_dir) / f"{champion_model}.parquet"
    preds = load_and_validate_predictions(
        pred_path, cfg, expected_rows_per_split=expected_rows_per_split
    )

    base_df = pd.read_parquet(dataset_path, columns=READ_BASE_COLS)
    base_df["date"] = pd.to_datetime(base_df["date"]).astype("datetime64[ns]")
    base_df["store_nbr"] = base_df["store_nbr"].astype(np.int64)
    base_df["family"] = base_df["family"].astype(str)

    ctx_cols = [
        "date",
        "store_nbr",
        "family",
        "onpromotion",
        "is_holiday_off",
        "is_event",
        "is_payday_cycle",
    ]
    enriched = preds.merge(
        base_df[ctx_cols],
        on=["date", "store_nbr", "family"],
        how="left",
        validate="many_to_one",
    )
    if len(enriched) != len(preds) or enriched["onpromotion"].isna().any():
        raise ValueError("Context merge failed or introduced missing values")

    # Sync K-Means config strictly to v4.1 T027 (n_init=100, k_candidates=[3,4,5,6]).
    km_cfg = cfg.get("v41", {}).get("unsupervised_v41", {}).get(
        "kmeans", cfg["unsupervised"]["kmeans"]
    )
    k_candidates = [int(k) for k in km_cfg["k_candidates"]]
    n_init = int(km_cfg["n_init"])
    min_cluster_size = int(km_cfg["min_cluster_size"])
    seed = int(cfg["project"]["random_seed"])

    is_missing = base_df["is_missing_day"].fillna(False).to_numpy(dtype=bool)
    cluster_rows: list[pd.DataFrame] = []
    zero_rows: list[pd.DataFrame] = []
    persona_rows: list[pd.DataFrame] = []

    for split_name in EVAL_SPLITS:
        train_mask, eval_mask = get_split_masks(base_df["date"], cfg, split_name)
        train_split = base_df.loc[train_mask]
        eval_split = base_df.loc[eval_mask]
        if not train_split.empty and not eval_split.empty:
            if train_split["date"].max() >= eval_split["date"].min():
                raise ValueError(
                    f"Leakage detected in '{split_name}': "
                    f"train max {train_split['date'].max()} >= eval min {eval_split['date'].min()}"
                )

        cl_res = fit_fold_clusters(
            train_df=train_split,
            k_candidates=k_candidates,
            n_init=n_init,
            min_cluster_size=min_cluster_size,
            seed=seed,
        )
        cl_map = cl_res["profiles"][["store_nbr", "ml_cluster_id"]].copy()
        cl_map["split_name"] = split_name
        cluster_rows.append(cl_map)

        p_df = cl_res["personas"].copy()
        max_cid = int(p_df["ml_cluster_id"].max())
        p_df["persona_label"] = p_df.apply(
            lambda r: _describe_persona(r, max_cid), axis=1
        )
        p_df["split_name"] = split_name
        persona_rows.append(p_df)

        obs_train = base_df.loc[train_mask & (~is_missing)]
        zr = obs_train.groupby(["store_nbr", "family"], as_index=False)["sales"].agg(
            zero_rate=lambda s: float((s == 0).mean())
        )
        zr["split_name"] = split_name
        zero_rows.append(zr)

    cluster_df = pd.concat(cluster_rows, ignore_index=True)
    zero_df = pd.concat(zero_rows, ignore_index=True)
    personas_df = pd.concat(persona_rows, ignore_index=True)

    enriched = enriched.merge(
        cluster_df[["split_name", "store_nbr", "ml_cluster_id"]],
        on=["split_name", "store_nbr"],
        how="left",
        validate="many_to_one",
    )
    enriched = enriched.merge(
        zero_df[["split_name", "store_nbr", "family", "zero_rate"]],
        on=["split_name", "store_nbr", "family"],
        how="left",
        validate="many_to_one",
    )
    if enriched["ml_cluster_id"].isna().any() or enriched["zero_rate"].isna().any():
        raise ValueError("Missing ml_cluster_id or zero_rate after split enrichment")

    y_true = enriched["y_true"].to_numpy(dtype=float)
    y_pred = enriched["y_pred"].to_numpy(dtype=float)
    enriched["error"] = y_pred - y_true
    enriched["absolute_error"] = np.abs(enriched["error"])
    enriched["squared_log_error"] = (np.log1p(y_pred) - np.log1p(y_true)) ** 2

    enriched["ml_cluster_id"] = enriched["ml_cluster_id"].astype(int)
    enriched["promotion_group"] = np.where(
        enriched["onpromotion"] > 0, "Promotion", "No Promotion"
    )
    enriched["zero_group"] = np.where(
        enriched["zero_rate"] > 0.5, "High Zero-Sales", "Low Zero-Sales"
    )
    return enriched, personas_df


def _analyze_cleaning_quantile(
    m0_dir: Path,
    artifacts_dir: Path,
) -> dict[str, Any]:
    """Compare CLEANING P10-P90 intervals on local_test (handles pending_t031 cleanly)."""
    def _load_clean(q_path: Path) -> pd.DataFrame:
        df = pd.read_parquet(q_path)
        df["date"] = pd.to_datetime(df["date"]).astype("datetime64[ns]")
        df["store_nbr"] = df["store_nbr"].astype(np.int64)
        df["family"] = df["family"].astype(str)
        sub = df.loc[
            (df["split_name"].astype(str) == "local_test")
            & (df["family"] == "CLEANING")
        ].copy()
        if sub.empty:
            raise ValueError(f"No local_test CLEANING rows in {q_path}")
        return sub

    m0_q_pred = m0_dir / "quantile_predictions.parquet"
    m0_metrics = None
    if m0_q_pred.is_file():
        m0_sub = _load_clean(m0_q_pred)
        m0_metrics = compute_interval_metrics(m0_sub)

    cur_q_meta_path = artifacts_dir / "metrics" / "quantile.json"
    cur_q_pred_path = artifacts_dir / "quantile_predictions.parquet"
    is_t031 = False
    if cur_q_meta_path.is_file():
        cur_meta = json.loads(cur_q_meta_path.read_text(encoding="utf-8"))
        is_t031 = cur_meta.get("milestone") == "m3_tuned"

    if not (is_t031 and cur_q_pred_path.is_file()):
        return {
            "status": "pending_t031",
            "m0": m0_metrics,
            "m3": None,
            "coverage_delta_pp": None,
        }

    m3_sub = _load_clean(cur_q_pred_path)
    m3_metrics = compute_interval_metrics(m3_sub)
    delta_pp = None
    if m0_metrics is not None:
        m0_sub = _load_clean(m0_q_pred)
        chk = m0_sub.merge(
            m3_sub[KEYS + ["y_true"]],
            on=KEYS,
            how="outer",
            suffixes=("_m0", "_m3"),
            indicator=True,
            validate="one_to_one",
        )
        if not chk["_merge"].eq("both").all() or not np.allclose(
            chk["y_true_m0"], chk["y_true_m3"], rtol=0.0, atol=1e-9
        ):
            raise ValueError("CLEANING quantile key/y_true mismatch between M0 and T031")
        delta_pp = float(m3_metrics["coverage_pct"] - m0_metrics["coverage_pct"])

    return {
        "status": "completed",
        "m0": m0_metrics,
        "m3": m3_metrics,
        "coverage_delta_pp": delta_pp,
    }


def _plot_style() -> None:
    plt.rcParams.update(
        {
            "figure.dpi": 130,
            "savefig.dpi": 300,
            "axes.titlesize": 11.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )


def _plot_dual_metric_bars(
    table: pd.DataFrame,
    label_col: str,
    title: str,
    out_path: Path,
    horizontal: bool = False,
    highlight_first: bool = True,
) -> None:
    """Render side-by-side RMSLE and MAE bar chart (classic DS-11 visual)."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    _plot_style()
    labels = [str(v) for v in table[label_col]]
    rmsle_vals = table["RMSLE"].to_numpy(dtype=float)
    mae_vals = table["MAE"].to_numpy(dtype=float)
    n = len(labels)
    colors_r = ["#d62728" if (highlight_first and i == 0) else "#1f77b4" for i in range(n)]
    colors_m = ["#ff7f0e" if (highlight_first and i == 0) else "#2ca02c" for i in range(n)]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.2))
    fig.suptitle(title, fontsize=13, fontweight="bold", y=0.98)
    r_max = max(float(rmsle_vals.max()), 1e-6)
    m_max = max(float(mae_vals.max()), 1e-6)

    if horizontal:
        y_pos = np.arange(n)[::-1]
        ax1.barh(y_pos, rmsle_vals, color=colors_r, alpha=0.88, edgecolor="black", lw=0.6)
        ax1.set_yticks(y_pos)
        ax1.set_yticklabels(labels)
        ax1.set_xlabel("RMSLE")
        ax1.set_title("RMSLE theo nhóm")
        ax1.grid(axis="x", linestyle="--", alpha=0.3)
        ax1.set_xlim(0, r_max * 1.22)
        for yp, val in zip(y_pos, rmsle_vals):
            ax1.text(val + r_max * 0.02, yp, f"{val:.4f}", va="center", fontsize=9)

        ax2.barh(y_pos, mae_vals, color=colors_m, alpha=0.88, edgecolor="black", lw=0.6)
        ax2.set_yticks(y_pos)
        ax2.set_yticklabels(labels)
        ax2.set_xlabel("MAE (đơn vị bán)")
        ax2.set_title("MAE theo nhóm")
        ax2.grid(axis="x", linestyle="--", alpha=0.3)
        ax2.set_xlim(0, m_max * 1.24)
        for yp, val in zip(y_pos, mae_vals):
            ax2.text(val + m_max * 0.02, yp, f"{val:.2f}", va="center", fontsize=9)
    else:
        x_pos = np.arange(n)
        ax1.bar(x_pos, rmsle_vals, color=colors_r, alpha=0.88, edgecolor="black", lw=0.6, width=0.55)
        ax1.set_xticks(x_pos)
        ax1.set_xticklabels(labels)
        ax1.set_ylabel("RMSLE")
        ax1.set_title("RMSLE theo nhóm")
        ax1.grid(axis="y", linestyle="--", alpha=0.3)
        ax1.set_ylim(0, r_max * 1.18)
        for xp, val in zip(x_pos, rmsle_vals):
            ax1.text(xp, val + r_max * 0.02, f"{val:.4f}", ha="center", fontsize=9)

        ax2.bar(x_pos, mae_vals, color=colors_m, alpha=0.88, edgecolor="black", lw=0.6, width=0.55)
        ax2.set_xticks(x_pos)
        ax2.set_xticklabels(labels)
        ax2.set_ylabel("MAE (đơn vị bán)")
        ax2.set_title("MAE theo nhóm")
        ax2.grid(axis="y", linestyle="--", alpha=0.3)
        ax2.set_ylim(0, m_max * 1.18)
        for xp, val in zip(x_pos, mae_vals):
            ax2.text(xp, val + m_max * 0.02, f"{val:.2f}", ha="center", fontsize=9)

    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def _plot_m0_vs_m3_splits(
    split_cmp: pd.DataFrame,
    analysis_model: str,
    baseline_model: str,
    out_path: Path,
) -> None:
    """Two-panel split comparison (RMSLE and MAE) for M0 vs M3."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    _plot_style()
    order = [s for s in EVAL_SPLITS if s in set(split_cmp["split_name"])]
    sub = split_cmp.set_index("split_name").loc[order].reset_index()
    x = np.arange(len(sub))
    w = 0.35

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.8, 5.0))
    fig.suptitle(
        f"T033: So sánh theo khối thời gian ({baseline_model} M0 vs {analysis_model} M3)",
        fontsize=13,
        fontweight="bold",
        y=0.98,
    )
    for ax, col_prefix, ylabel, fmt in (
        (ax1, "rmsle", "RMSLE", "{:.4f}"),
        (ax2, "mae", "MAE (đơn vị bán)", "{:.2f}"),
    ):
        v0 = sub[f"{col_prefix}_m0"].to_numpy(dtype=float)
        v3 = sub[f"{col_prefix}_m3"].to_numpy(dtype=float)
        vmax = max(float(v0.max()), float(v3.max()), 1e-6)
        b0 = ax.bar(x - w / 2, v0, width=w, color="#9e9e9e", edgecolor="black", lw=0.6, label=f"{baseline_model} M0")
        b3 = ax.bar(x + w / 2, v3, width=w, color="#1f77b4", edgecolor="black", lw=0.6, label=f"{analysis_model} M3")
        ax.set_xticks(x)
        ax.set_xticklabels(sub["split_name"].tolist())
        ax.set_ylabel(ylabel)
        ax.set_title(ylabel.split(" ")[0])
        ax.set_ylim(0, vmax * 1.22)
        ax.grid(axis="y", linestyle="--", alpha=0.3)
        ax.legend(frameon=False, fontsize=9)
        for rect in (*b0, *b3):
            h = rect.get_height()
            ax.text(rect.get_x() + rect.get_width() / 2, h + vmax * 0.02, fmt.format(h), ha="center", fontsize=8.5)

    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def _plot_daily_comparison(
    daily: pd.DataFrame,
    title: str,
    ylabel: str,
    analysis_model: str,
    baseline_model: str,
    out_path: Path,
    highlight_dates: tuple[str, str] | None = None,
) -> None:
    """Plot actual vs M0 vs M3 daily mean lines with optional shaded focus window."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    _plot_style()
    fig, ax = plt.subplots(figsize=(11.5, 4.8))
    dates = pd.to_datetime(daily["date"])

    if highlight_dates is not None:
        d0 = pd.Timestamp(highlight_dates[0]) - pd.Timedelta(hours=10)
        d1 = pd.Timestamp(highlight_dates[1]) + pd.Timedelta(hours=10)
        ax.axvspan(d0, d1, color="#ffe082", alpha=0.45, label="Cuối tuần trọng tâm (12–13/08)")

    ax.plot(dates, daily["y_true"], marker="o", lw=2.2, color="#111111", label="Thực tế")
    ax.plot(dates, daily["y_pred_m0"], marker="s", lw=1.8, linestyle="--", color="#d62728", label=f"{baseline_model} M0")
    ax.plot(dates, daily["y_pred_m3"], marker="^", lw=1.8, color="#1f77b4", label=f"{analysis_model} M3")
    ax.set_title(title, fontsize=12.5, fontweight="bold")
    ax.set_ylabel(ylabel)
    ax.set_xlabel("Ngày")
    ax.grid(axis="y", linestyle="--", alpha=0.3)
    ax.legend(frameon=False, fontsize=9)
    fig.autofmt_xdate(rotation=30)
    fig.tight_layout()
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def _plot_cleaning_comparison(
    cleaning_cmp: dict[str, Any],
    cleaning_quantile: dict[str, Any],
    analysis_model: str,
    baseline_model: str,
    out_path: Path,
) -> None:
    """Plot CLEANING MAE & Bias (plus Quantile coverage panel only when T031 completed)."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    _plot_style()
    has_q = cleaning_quantile.get("status") == "completed" and cleaning_quantile.get("m0") is not None
    ncols = 3 if has_q else 2
    fig, axes = plt.subplots(1, ncols, figsize=(5.2 * ncols, 4.6))
    fig.suptitle(
        f"T033: CLEANING trên local_test ({baseline_model} M0 vs {analysis_model} M3)",
        fontsize=12.5,
        fontweight="bold",
        y=0.98,
    )
    labels = [f"{baseline_model}\nM0", f"{analysis_model}\nM3"]
    colors = ["#9e9e9e", "#1f77b4"]

    # MAE
    mae_vals = [cleaning_cmp["m0"]["mae"], cleaning_cmp["m3"]["mae"]]
    ax = axes[0]
    ax.bar(labels, mae_vals, color=colors, edgecolor="black", lw=0.6, width=0.5)
    ax.set_title("MAE (đơn vị bán)")
    ax.set_ylim(0, max(mae_vals) * 1.22)
    ax.grid(axis="y", linestyle="--", alpha=0.3)
    for i, v in enumerate(mae_vals):
        ax.text(i, v + max(mae_vals) * 0.025, f"{v:.2f}", ha="center", fontsize=9.5)

    # Bias
    bias_vals = [cleaning_cmp["m0"]["bias"], cleaning_cmp["m3"]["bias"]]
    ax = axes[1]
    ax.bar(labels, bias_vals, color=["#ff7f0e", "#d62728"], edgecolor="black", lw=0.6, width=0.5)
    ax.axhline(0, color="black", lw=0.9)
    ax.set_title("Bias trung bình (y_pred − y_true)")
    pad = max(abs(v) for v in bias_vals) * 0.25 + 1.0
    ax.set_ylim(min(0.0, min(bias_vals)) - pad, max(0.0, max(bias_vals)) + pad)
    ax.grid(axis="y", linestyle="--", alpha=0.3)
    for i, v in enumerate(bias_vals):
        offset = pad * 0.15 if v >= 0 else -pad * 0.25
        ax.text(i, v + offset, f"{v:+.2f}", ha="center", fontsize=9.5)

    if has_q:
        ax = axes[2]
        covs = [cleaning_quantile["m0"]["coverage_pct"], cleaning_quantile["m3"]["coverage_pct"]]
        ax.bar(["M0", "M3 (T031)"], covs, color=colors, edgecolor="black", lw=0.6, width=0.5)
        ax.axhline(80.0, color="#2ca02c", linestyle="--", lw=1.4, label="Danh nghĩa 80%")
        ax.set_title("Độ phủ P10–P90 (%)")
        ax.set_ylim(0, 105)
        ax.grid(axis="y", linestyle="--", alpha=0.3)
        ax.legend(frameon=False, fontsize=8.5)
        for i, v in enumerate(covs):
            ax.text(i, v + 2.0, f"{v:.2f}%", ha="center", fontsize=9.5)

    fig.tight_layout(rect=[0, 0, 1, 0.92])
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def _format_markdown_report(
    mode: str,
    baseline_model: str,
    analysis_model: str,
    selected_meta: dict[str, Any],
    champion_reason: str | None,
    overall_cmp: dict[str, Any],
    lt_cmp: dict[str, Any],
    split_cmp: pd.DataFrame,
    cluster_err: pd.DataFrame,
    cluster_cmp: pd.DataFrame,
    top5_family_err: pd.DataFrame,
    top5_mae_family: pd.DataFrame,
    family_cmp: pd.DataFrame,
    promo_err: pd.DataFrame,
    promo_cmp: pd.DataFrame,
    zero_err: pd.DataFrame,
    zero_cmp: pd.DataFrame,
    holiday_err: pd.DataFrame,
    event_err: pd.DataFrame,
    personas_lt: pd.DataFrame,
    school_cmp: dict[str, Any],
    weekend_cmp: dict[str, Any],
    weekend_daily: pd.DataFrame,
    cleaning_cmp: dict[str, Any],
    cleaning_quantile: dict[str, Any],
    catboost_ref_cmp: dict[str, Any] | None,
    py_version: str,
) -> str:
    """Build dynamic Vietnamese T033/DS-11 Markdown report with zero hardcoded M0 claims."""
    is_final = mode == "final"
    title_tag = (
        f"DS-11 / T033 (Final): Phân tích Sai số Mô hình Champion (`{analysis_model}`)"
        if is_final
        else f"DS-11 / T033 (PREVIEW · Chưa xác nhận Champion): `{analysis_model}`"
    )
    feat_set = selected_meta.get("selected_feature_set", "unknown")
    primary_seed = selected_meta.get("primary_seed", 42)
    worst_cl = cluster_err.iloc[0]
    best_cl = cluster_err.iloc[-1]
    worst_fam = top5_family_err.iloc[0]

    promo_idx = promo_err.set_index("promotion_group")
    p_r = float(promo_idx.loc["Promotion", "RMSLE"])
    np_r = float(promo_idx.loc["No Promotion", "RMSLE"])
    p_m = float(promo_idx.loc["Promotion", "MAE"])
    np_m = float(promo_idx.loc["No Promotion", "MAE"])
    p_b = float(promo_idx.loc["Promotion", "bias"])
    np_b = float(promo_idx.loc["No Promotion", "bias"])
    p_ratio = (p_m / np_m) if np_m > 0 else float("nan")
    p_diff_pct = 100.0 * (p_r - np_r) / np_r if np_r > 0 else 0.0

    zero_idx = zero_err.set_index("zero_group")
    hz_r = float(zero_idx.loc["High Zero-Sales", "RMSLE"])
    lz_r = float(zero_idx.loc["Low Zero-Sales", "RMSLE"])
    hz_m = float(zero_idx.loc["High Zero-Sales", "MAE"])
    lz_m = float(zero_idx.loc["Low Zero-Sales", "MAE"])
    hz_b = float(zero_idx.loc["High Zero-Sales", "bias"])
    lz_b = float(zero_idx.loc["Low Zero-Sales", "bias"])
    hz_t = float(zero_idx.loc["High Zero-Sales", "mean_y_true"])
    lz_t = float(zero_idx.loc["Low Zero-Sales", "mean_y_true"])
    z_diff_pct = 100.0 * (hz_r - lz_r) / lz_r if lz_r > 0 else 0.0

    hol_idx = holiday_err.set_index("is_holiday_off")
    h1_n = int(hol_idx.loc[1, "samples"]) if 1 in hol_idx.index else 0
    h1_r = float(hol_idx.loc[1, "RMSLE"]) if 1 in hol_idx.index else float("nan")
    h0_r = float(hol_idx.loc[0, "RMSLE"]) if 0 in hol_idx.index else float("nan")
    h1_m = float(hol_idx.loc[1, "MAE"]) if 1 in hol_idx.index else float("nan")
    h0_m = float(hol_idx.loc[0, "MAE"]) if 0 in hol_idx.index else float("nan")
    h_diff = 100.0 * (h1_r - h0_r) / h0_r if math.isfinite(h1_r) and h0_r > 0 else float("nan")

    def _cmp_row(label: str, c: dict[str, Any]) -> str:
        return (
            f"| {label} | {_fmt_int_vi(c['samples'])} | "
            f"{_fmt_vi(c['m0']['rmsle'], 6)} → {_fmt_vi(c['m3']['rmsle'], 6)} | "
            f"{_fmt_vi(c['m0']['mae'], 2)} → {_fmt_vi(c['m3']['mae'], 2)} | "
            f"{_fmt_vi(c['m0']['bias'], 2, signed=True)} → {_fmt_vi(c['m3']['bias'], 2, signed=True)} | "
            f"{_fmt_vi(c['rmsle_improvement_pct'], 2)}% | "
            f"{_fmt_vi(c['mae_improvement_pct'], 2)}% |"
        )

    def _tbl(df_in: pd.DataFrame, cols: list[str]) -> str:
        sub = df_in[cols].copy()
        for c in sub.columns:
            if c in ("RMSLE", "MSLE", "rmsle_m0", "rmsle_m3"):
                sub[c] = sub[c].map(lambda x: _fmt_vi(x, 4))
            elif c in (
                "MAE", "bias", "mean_y_true", "mean_y_pred",
                "avg_daily_sales", "cv_sales", "weekend_share", "promo_lift",
                "mae_m0", "mae_m3", "bias_m0", "bias_m3",
            ):
                sub[c] = sub[c].map(lambda x: _fmt_vi(x, 2, signed=(c in ("bias", "bias_m0", "bias_m3"))))
            elif c in ("rmsle_improvement_pct", "mae_improvement_pct"):
                sub[c] = sub[c].map(lambda x: f"{_fmt_vi(x, 2)}%")
            elif c == "samples":
                sub[c] = sub[c].map(_fmt_int_vi)
        header = "| " + " | ".join(sub.columns) + " |"
        sep = "| " + " | ".join(["---"] * len(sub.columns)) + " |"
        rows = ["| " + " | ".join(str(v) for v in r) + " |" for r in sub.to_numpy()]
        return "\n".join([header, sep, *rows])

    fam_idx = family_cmp.set_index("family")
    top5_rmsle_cmp = fam_idx.loc[top5_family_err["family"].tolist()].reset_index()
    top5_mae_cmp = fam_idx.loc[top5_mae_family["family"].tolist()].reset_index()

    wk_day_lines = []
    for _, r in weekend_daily.iterrows():
        wk_day_lines.append(
            f"| {pd.Timestamp(r['date']).strftime('%d/%m/%Y')} | {_fmt_int_vi(r['samples'])} | "
            f"{_fmt_vi(r['rmsle_m0'], 6)} → {_fmt_vi(r['rmsle_m3'], 6)} | "
            f"{_fmt_vi(r['mae_m0'], 2)} → {_fmt_vi(r['mae_m3'], 2)} | "
            f"{_fmt_vi(r['bias_m0'], 2, signed=True)} → {_fmt_vi(r['bias_m3'], 2, signed=True)} |"
        )

    lines = [
        f"# {title_tag}",
        "",
        "## 1. Phạm vi & Cấu hình chạy",
        f"- **Chế độ:** `{mode}` (`is_final = {str(is_final).lower()}`)",
        f"- **Mô hình đối chứng (Mốc 0):** `{baseline_model}` (`data/artifacts_m0_v4/predictions/{baseline_model}.parquet`)",
        f"- **Mô hình phân tích (Mốc 3):** `{analysis_model}` (`selected_feature_set = {feat_set}`, `primary_seed = {primary_seed}`)",
    ]
    if is_final and champion_reason:
        lines.append(f"- **Quyết định Champion (T030):** `{analysis_model}` — {champion_reason}")
    lines += [
        f"- **Môi trường chạy thực tế:** Python `{py_version}` (cấu hình nghiệm thu thống nhất: Python 3.11).",
        f"- **Tổng quan 3 split ({_fmt_int_vi(overall_cmp['samples'])} dòng):** "
        f"`RMSLE {_fmt_vi(overall_cmp['m0']['rmsle'], 4)} → {_fmt_vi(overall_cmp['m3']['rmsle'], 4)}` "
        f"(`{_fmt_vi(overall_cmp['rmsle_improvement_pct'], 2)}%`), "
        f"`MAE {_fmt_vi(overall_cmp['m0']['mae'], 2)} → {_fmt_vi(overall_cmp['m3']['mae'], 2)}` "
        f"(`{_fmt_vi(overall_cmp['mae_improvement_pct'], 2)}%`).",
        "",
        "> **Lưu ý học thuật:** Nhóm thiết kế các cải tiến v4.1 sau khi phân tích sai số Mốc 0, trong đó có các quan sát trên `local_test`. "
        "Kết quả lần này là kiểm chứng sau phân tích lỗi; nhóm chưa có thêm tập kiểm thử độc lập mới. "
        "So sánh Mốc 0 với Mốc 3 phản ánh thay đổi tổng hợp, không tách riêng từng đặc trưng.",
        "",
        "## 2. Kết quả tổng thể & Theo khối thời gian",
        "| Phạm vi | Số dòng | RMSLE M0 → M3 | MAE M0 → M3 | Bias M0 → M3 | Giảm RMSLE | Giảm MAE |",
        "|---|---:|---:|---:|---:|---:|---:|",
        _cmp_row("Toàn bộ 3 split", overall_cmp),
    ]
    for s in EVAL_SPLITS:
        sr = split_cmp.loc[split_cmp["split_name"] == s].iloc[0]
        sc = {
            "samples": sr["samples"],
            "m0": {"rmsle": sr["rmsle_m0"], "mae": sr["mae_m0"], "bias": sr["bias_m0"]},
            "m3": {"rmsle": sr["rmsle_m3"], "mae": sr["mae_m3"], "bias": sr["bias_m3"]},
            "rmsle_improvement_pct": sr["rmsle_improvement_pct"],
            "mae_improvement_pct": sr["mae_improvement_pct"],
        }
        lines.append(_cmp_row(f"`{s}`", sc))

    if catboost_ref_cmp is not None:
        lines += [
            "",
            "*Tham chiếu phụ CatBoost M0 → M3 (`local_test`):* "
            f"`RMSLE {_fmt_vi(catboost_ref_cmp['m0']['rmsle'], 6)} → {_fmt_vi(catboost_ref_cmp['m3']['rmsle'], 6)}` "
            f"(`{_fmt_vi(catboost_ref_cmp['rmsle_improvement_pct'], 2)}%`), "
            f"`MAE {_fmt_vi(catboost_ref_cmp['m0']['mae'], 2)} → {_fmt_vi(catboost_ref_cmp['m3']['mae'], 2)}` "
            f"(`{_fmt_vi(catboost_ref_cmp['mae_improvement_pct'], 2)}%`).",
        ]

    lines += [
        "",
        "![So sánh M0 vs M3 theo split](figures/error_m0_vs_m3.png)",
        "",
        "## 3. Bốn chiều phân tích DS-11 (dùng phân nhóm v4.1)",
        "*Ghi chú: Nhóm cụm cửa hàng được phân nhóm lại theo cấu hình v4.1 (`n_init=100`, `k_candidates=[3,4,5,6]`) trên Train từng split (để phân tích hậu kiểm — lưu ý mô hình M3 được chọn dùng `X_base_v2` nên không đưa `ml_cluster_id` làm biến đầu vào).* "
        "*Nhãn cụm cùng số giữa các fold có thể chứa tập cửa hàng khác nhau.*",
        "",
        "### Chiều 1 — Theo cụm cửa hàng (`ml_cluster_id`)",
        _tbl(cluster_cmp, ["ml_cluster_id", "samples", "rmsle_m0", "rmsle_m3", "mae_m0", "mae_m3", "bias_m3", "rmsle_improvement_pct"]),
        "",
        "**Đặc điểm cụm trên `local_test` Train:**",
        _tbl(personas_lt, ["ml_cluster_id", "n_stores", "avg_daily_sales", "cv_sales", "weekend_share", "promo_lift", "persona_label"]),
        "",
        "![Sai số theo cụm cửa hàng](figures/error_by_cluster.png)",
        "",
        "### Chiều 2 — Top 5 ngành hàng sai số cao nhất",
        "**Theo RMSLE M3:**",
        _tbl(top5_rmsle_cmp, ["family", "samples", "rmsle_m0", "rmsle_m3", "mae_m0", "mae_m3", "bias_m3", "rmsle_improvement_pct"]),
        "",
        "**Theo MAE M3:**",
        _tbl(top5_mae_cmp, ["family", "samples", "rmsle_m0", "rmsle_m3", "mae_m0", "mae_m3", "bias_m3", "mae_improvement_pct"]),
        "",
        "![Top 5 ngành hàng](figures/error_top5_family.png)",
        "",
        "### Chiều 3 — Theo trạng thái khuyến mãi (`onpromotion`)",
        _tbl(promo_cmp, ["promotion_group", "samples", "rmsle_m0", "rmsle_m3", "mae_m0", "mae_m3", "bias_m3", "rmsle_improvement_pct"]),
        "",
        "![Sai số theo khuyến mãi](figures/error_by_promotion.png)",
        "",
        "### Chiều 4 — Theo tỷ lệ Zero-Sales (`zero_rate > 50%` vs `<= 50%`)",
        "*(`zero_rate` tính trên ngày quan sát `~is_missing_day` của Train từng split, không rò rỉ tương lai.)*",
        "",
        _tbl(zero_cmp, ["zero_group", "samples", "rmsle_m0", "rmsle_m3", "mae_m0", "mae_m3", "bias_m3", "rmsle_improvement_pct"]),
        "",
        "![Sai số theo Zero-Sales](figures/error_by_zero_sales.png)",
        "",
        "### Kiểm chứng bổ sung theo Ngày nghỉ & Cờ sự kiện gốc EDA",
        "*Lưu ý: `is_event` ở bảng dưới là cờ sự kiện gốc từ EDA (`ml_base_dataset.parquet`), không phải biến `is_event_clean` của Feature v2.*",
        "",
        _tbl(holiday_err, ["is_holiday_off", "samples", "RMSLE", "MAE", "bias"]),
        "",
        _tbl(event_err, ["is_event", "samples", "RMSLE", "MAE", "bias"]),
        "",
        "## 4. Ba trường hợp trọng tâm T033 trên `local_test`",
        "| Trường hợp | Số dòng | RMSLE M0 → M3 | MAE M0 → M3 | Bias M0 → M3 | Giảm RMSLE | Giảm MAE |",
        "|---|---:|---:|---:|---:|---:|---:|",
        _cmp_row("`SCHOOL AND OFFICE SUPPLIES`", school_cmp),
        _cmp_row("Cuối tuần 12–13/08/2017", weekend_cmp),
        _cmp_row("`CLEANING` (dự báo điểm)", cleaning_cmp),
        "",
        "*(Ba dòng trên là các lát cắt của `local_test`, có thể chồng lấn.)*",
        "",
        "### 4.1. `SCHOOL AND OFFICE SUPPLIES` (mùa tựu trường)",
        f"- `RMSLE`: `{_fmt_vi(school_cmp['m0']['rmsle'], 6)} → {_fmt_vi(school_cmp['m3']['rmsle'], 6)}` (giảm `{_fmt_vi(school_cmp['rmsle_improvement_pct'], 2)}%`).",
        f"- `Bias`: `{_fmt_vi(school_cmp['m0']['bias'], 2, signed=True)} → {_fmt_vi(school_cmp['m3']['bias'], 2, signed=True)}` — mức hụt mùa vụ giảm mạnh nhưng mô hình **vẫn dự báo thấp hơn thực tế**.",
        "",
        "![SCHOOL AND OFFICE SUPPLIES](figures/error_school_supplies.png)",
        "",
        "### 4.2. Cuối tuần 12–13/08/2017",
        "| Ngày | Số dòng | RMSLE M0 → M3 | MAE M0 → M3 | Bias M0 → M3 |",
        "|---|---:|---:|---:|---:|",
        *wk_day_lines,
        "",
        f"- Cả hai ngày đều giảm mạnh mức dự báo thừa (`Bias` gộp `{_fmt_vi(weekend_cmp['m0']['bias'], 2, signed=True)} → {_fmt_vi(weekend_cmp['m3']['bias'], 2, signed=True)}`, "
        f"`MAE` giảm `{_fmt_vi(weekend_cmp['mae_improvement_pct'], 2)}%`). Không quy toàn bộ cải thiện cho riêng một biến ngày lễ.",
        "",
        "![Cuối tuần 12–13/08/2017](figures/error_holiday_weekend.png)",
        "",
        "### 4.3. `CLEANING` (dự báo điểm & khoảng dự báo P10–P90)",
        f"- **Dự báo điểm:** `RMSLE` giảm `{_fmt_vi(cleaning_cmp['rmsle_improvement_pct'], 2)}%` và `MAE` giảm `{_fmt_vi(cleaning_cmp['mae_improvement_pct'], 2)}%`, "
        f"**nhưng `Bias` tăng từ `{_fmt_vi(cleaning_cmp['m0']['bias'], 2, signed=True)}` lên `{_fmt_vi(cleaning_cmp['m3']['bias'], 2, signed=True)}`** (dự báo thừa nhẹ nhiều hơn).",
    ]

    if cleaning_quantile.get("status") == "completed" and cleaning_quantile.get("m0") is not None:
        qm0, qm3 = cleaning_quantile["m0"], cleaning_quantile["m3"]
        lines += [
            f"- **Khoảng dự báo (T031):** Độ phủ P10–P90 tăng từ `{_fmt_vi(qm0['coverage_pct'], 2)}%` lên `{_fmt_vi(qm3['coverage_pct'], 2)}%` "
            f"(`{_fmt_vi(cleaning_quantile['coverage_delta_pp'], 2, signed=True)}` điểm phần trăm, mức danh nghĩa `80%`); "
            f"dưới P10: `{_fmt_vi(qm0['below_p10_pct'], 2)}% → {_fmt_vi(qm3['below_p10_pct'], 2)}%`, "
            f"trên P90: `{_fmt_vi(qm0['above_p90_pct'], 2)}% → {_fmt_vi(qm3['above_p90_pct'], 2)}%`, "
            f"crossing: `{_fmt_vi(qm3['crossing_pct'], 2)}%`, "
            f"độ rộng TB: `{_fmt_vi(qm0['mean_interval_width'], 2)} → {_fmt_vi(qm3['mean_interval_width'], 2)}`.",
        ]
    else:
        qm0 = cleaning_quantile.get("m0")
        m0_str = (
            f"Mốc 0 đã xác minh trên {_fmt_int_vi(qm0['samples'])} dòng: độ phủ `{_fmt_vi(qm0['coverage_pct'], 2)}%` "
            f"(dưới P10 `{_fmt_vi(qm0['below_p10_pct'], 2)}%`, trên P90 `{_fmt_vi(qm0['above_p90_pct'], 2)}%`, mức danh nghĩa `80%`)."
            if qm0 is not None
            else "Chưa có bản lưu Quantile M0."
        )
        lines.append(f"- **Khoảng dự báo (T031):** `pending_t031` — {m0_str} Mốc 3 đang chờ kết quả T031.")

    lines += [
        "",
        "![CLEANING](figures/error_cleaning.png)",
        "",
        "## 5. Nguyên nhân gốc được kiểm chứng, hạn chế còn lại & hướng tiếp theo",
        f"1. **Cụm cửa hàng & khuyến mãi (Chiều 1 & Chiều 3):** Cụm `{int(worst_cl['ml_cluster_id'])}` có `RMSLE` cao nhất (`{_fmt_vi(worst_cl['RMSLE'], 4)}`, `MAE = {_fmt_vi(worst_cl['MAE'], 2)}`), "
        f"trong khi Cụm `{int(best_cl['ml_cluster_id'])}` thấp nhất (`{_fmt_vi(best_cl['RMSLE'], 4)}`, `MAE = {_fmt_vi(best_cl['MAE'], 2)}`). "
        f"Nhóm `Promotion` có `RMSLE = {_fmt_vi(p_r, 4)}` (`{_fmt_vi(p_diff_pct, 2, signed=True)}%` so với `No Promotion` `{_fmt_vi(np_r, 4)}`), "
        f"nhưng `MAE` đạt `{_fmt_vi(p_m, 2)}` (gấp `{_fmt_vi(p_ratio, 1)}×` mức `{_fmt_vi(np_m, 2)}`, `bias = {_fmt_vi(p_b, 2, signed=True)}` vs `{_fmt_vi(np_b, 2, signed=True)}`).",
        f"2. **Mùa vụ ngắn hạn & nhu cầu gián đoạn (Chiều 2 & Chiều 4):** `{worst_fam['family']}` dẫn đầu RMSLE (`{_fmt_vi(worst_fam['RMSLE'], 4)}`, `MAE = {_fmt_vi(worst_fam['MAE'], 2)}`, `bias = {_fmt_vi(worst_fam['bias'], 2, signed=True)}`). "
        f"Nhóm `High Zero-Sales` đạt `RMSLE = {_fmt_vi(hz_r, 4)}` (`{_fmt_vi(z_diff_pct, 2, signed=True)}%` so với `Low Zero-Sales` `{_fmt_vi(lz_r, 4)}`), `MAE = {_fmt_vi(hz_m, 2)}` vs `{_fmt_vi(lz_m, 2)}`, "
        f"tỷ lệ lệch trên nền TB: `{_fmt_vi(100.0 * hz_b / hz_t if hz_t else 0.0, 2, signed=True)}%` vs `{_fmt_vi(100.0 * lz_b / lz_t if lz_t else 0.0, 2, signed=True)}%`.",
        f"3. **Ngày nghỉ lễ (`is_holiday_off`):** Trên `{_fmt_int_vi(h1_n)}` quan sát ngày nghỉ, `RMSLE = {_fmt_vi(h1_r, 4)}` (`MAE = {_fmt_vi(h1_m, 2)}`) so với ngày thường `RMSLE = {_fmt_vi(h0_r, 4)}` (`MAE = {_fmt_vi(h0_m, 2)}`, chênh `{_fmt_vi(h_diff, 2, signed=True)}%`).",
        "4. **Hạn chế còn lại & đề xuất:** Bias âm ở `fold_1`/`fold_2` và `SCHOOL AND OFFICE SUPPLIES` vẫn tồn tại; `CLEANING` có `bias` tăng nhẹ dù RMSLE/MAE đều giảm. Giai đoạn 2 nên thử nghiệm mô hình hai bước (Hurdle) cho ngành bán thưa, dự báo trực tiếp theo mùa vụ đặc thù và hiệu chỉnh khoảng P10–P90 theo ngành hàng (`Group-wise CQR`).",
        "",
    ]
    return "\n".join(lines)


def run_error_analysis(
    mode: str = "final",
    config_path: str | Path = DEFAULT_CONFIG_PATH,
    dataset_path: str | Path = DEFAULT_DATASET_PATH,
    artifacts_dir: str | Path = DEFAULT_ARTIFACTS_DIR,
    m0_dir: str | Path = DEFAULT_M0_DIR,
    figures_dir: str | Path | None = None,
    output_json_path: str | Path | None = None,
    report_md_path: str | Path | None = None,
    expected_rows_per_split: int | None = EXPECTED_ROWS_PER_SPLIT,
) -> dict[str, Any]:
    """Run T033/DS-11 error analysis in strict 'preview' or 'final' mode."""
    cfg = load_config(config_path)
    art_dir = Path(artifacts_dir)
    base_m0_dir = Path(m0_dir)
    pred_dir = art_dir / "predictions"
    metrics_dir = art_dir / "metrics"

    if mode == "preview":
        out_fig = Path(figures_dir) if figures_dir is not None else DEFAULT_PREVIEW_DIR / "figures"
        out_json = Path(output_json_path) if output_json_path is not None else DEFAULT_PREVIEW_DIR / "error_analysis.json"
        out_md = Path(report_md_path) if report_md_path is not None else DEFAULT_PREVIEW_DIR / "error_analysis_report.md"
    elif mode == "final":
        out_fig = Path(figures_dir) if figures_dir is not None else DEFAULT_FIGURES_DIR
        out_json = Path(output_json_path) if output_json_path is not None else DEFAULT_OUTPUT_JSON
        out_md = Path(report_md_path) if report_md_path is not None else DEFAULT_REPORT_MD
    else:
        raise ValueError(f"Unsupported mode '{mode}'; expected 'preview' or 'final'")

    # Step 1: Validate mode & model choice BEFORE writing any file
    analysis_model, selected_meta, champion_reason, champion_comp = resolve_analysis_model(
        mode=mode, metrics_dir=metrics_dir
    )
    baseline_model = "lightgbm"

    # Step 2: Strictly load, validate, pair M0 vs M3, and verify Parquet vs JSON
    m0_df = load_and_validate_predictions(
        base_m0_dir / "predictions" / f"{baseline_model}.parquet",
        cfg,
        expected_rows_per_split=expected_rows_per_split,
    )
    m3_df = load_and_validate_predictions(
        pred_dir / f"{analysis_model}.parquet",
        cfg,
        expected_rows_per_split=expected_rows_per_split,
    )
    verify_parquet_matches_metrics(m3_df, selected_meta, analysis_model)
    paired = pair_predictions(m0_df, m3_df)

    # Optional secondary CatBoost M0 -> M3 reference comparison
    catboost_ref_cmp: dict[str, Any] | None = None
    cb_m0_path = base_m0_dir / "predictions" / "catboost.parquet"
    cb_m3_path = pred_dir / "catboost.parquet"
    if cb_m0_path.is_file() and cb_m3_path.is_file():
        cb_p = pair_predictions(
            load_and_validate_predictions(cb_m0_path, cfg, expected_rows_per_split),
            load_and_validate_predictions(cb_m3_path, cfg, expected_rows_per_split),
        )
        catboost_ref_cmp = compare_milestones(cb_p.loc[cb_p["split_name"] == "local_test"])

    # Step 3: Enrich leak-free with v4.1 clusters, promo, zero_rate (computed once)
    enriched, personas_df = build_enriched_eval_frame(
        champion_model=analysis_model,
        cfg=cfg,
        dataset_path=dataset_path,
        pred_dir=pred_dir,
        expected_rows_per_split=expected_rows_per_split,
    )
    context_cols = [
        "ml_cluster_id",
        "promotion_group",
        "zero_group",
        "zero_rate",
        "onpromotion",
        "is_holiday_off",
        "is_event",
    ]
    paired = paired.merge(
        enriched[KEYS + context_cols],
        on=KEYS,
        how="left",
        validate="one_to_one",
    )
    if len(paired) != len(m3_df) or paired[context_cols].isna().any().any():
        raise ValueError("Missing DS-11 enrichment columns on paired frame")

    # Classic single-model DS-11 tables (M3)
    cluster_err = evaluate_group(enriched, "ml_cluster_id")
    family_err = evaluate_group(enriched, "family")
    top5_family_err = family_err.head(5).reset_index(drop=True)
    top5_mae_family = family_err.sort_values("MAE", ascending=False).head(5).reset_index(drop=True)
    promo_err = evaluate_group(enriched, "promotion_group")
    zero_err = evaluate_group(enriched, "zero_group")
    split_err = evaluate_group(enriched, "split_name")
    holiday_err = evaluate_group(enriched, "is_holiday_off")
    event_err = evaluate_group(enriched, "is_event")

    personas_lt = (
        personas_df.loc[personas_df["split_name"] == "local_test"]
        .sort_values("ml_cluster_id")
        .reset_index(drop=True)
    )

    # Milestone comparison tables
    overall_cmp = compare_milestones(paired)
    lt = paired.loc[paired["split_name"] == "local_test"]
    lt_cmp = compare_milestones(lt)
    split_cmp = compare_by_group(paired, "split_name")
    cluster_cmp = compare_by_group(paired, "ml_cluster_id").sort_values("rmsle_m3", ascending=False).reset_index(drop=True)
    family_cmp = compare_by_group(paired, "family").sort_values("rmsle_m3", ascending=False).reset_index(drop=True)
    promo_cmp = compare_by_group(paired, "promotion_group").sort_values("rmsle_m3", ascending=False).reset_index(drop=True)
    zero_cmp = compare_by_group(paired, "zero_group").sort_values("rmsle_m3", ascending=False).reset_index(drop=True)

    # Targeted T033 analyses on local_test
    school_df = lt.loc[lt["family"] == "SCHOOL AND OFFICE SUPPLIES"]
    weekend_df = lt.loc[lt["date"].between("2017-08-12", "2017-08-13")]
    weekend_ctx_df = lt.loc[lt["date"].between("2017-08-08", "2017-08-15")]
    cleaning_df = lt.loc[lt["family"] == "CLEANING"]

    school_cmp = compare_milestones(school_df)
    weekend_cmp = compare_milestones(weekend_df)
    weekend_daily_cmp = compare_by_group(weekend_df, "date").sort_values("date").reset_index(drop=True)
    cleaning_cmp = compare_milestones(cleaning_df)
    cleaning_quantile = _analyze_cleaning_quantile(base_m0_dir, art_dir)

    school_daily_mean = (
        school_df.groupby("date", as_index=False)[["y_true", "y_pred_m0", "y_pred_m3"]].mean()
    )
    weekend_ctx_mean = (
        weekend_ctx_df.groupby("date", as_index=False)[["y_true", "y_pred_m0", "y_pred_m3"]].mean()
    )

    # Generate all 8 charts
    _plot_dual_metric_bars(
        cluster_err,
        label_col="ml_cluster_id",
        title=f"DS-11 ({analysis_model} M3): Sai số theo Cụm cửa hàng (v4.1)",
        out_path=out_fig / "error_by_cluster.png",
        horizontal=False,
    )
    _plot_dual_metric_bars(
        top5_family_err,
        label_col="family",
        title=f"DS-11 ({analysis_model} M3): Top 5 Ngành hàng có RMSLE cao nhất",
        out_path=out_fig / "error_top5_family.png",
        horizontal=True,
    )
    _plot_dual_metric_bars(
        promo_err,
        label_col="promotion_group",
        title=f"DS-11 ({analysis_model} M3): Sai số theo Trạng thái Khuyến mãi",
        out_path=out_fig / "error_by_promotion.png",
        horizontal=False,
    )
    _plot_dual_metric_bars(
        zero_err,
        label_col="zero_group",
        title=f"DS-11 ({analysis_model} M3): Sai số theo Tỷ lệ Zero-Sales (>50% vs <=50%)",
        out_path=out_fig / "error_by_zero_sales.png",
        horizontal=False,
    )
    _plot_m0_vs_m3_splits(
        split_cmp,
        analysis_model=analysis_model,
        baseline_model=baseline_model,
        out_path=out_fig / "error_m0_vs_m3.png",
    )
    _plot_daily_comparison(
        school_daily_mean,
        title=f"T033: SCHOOL AND OFFICE SUPPLIES trên local_test ({baseline_model} M0 vs {analysis_model} M3)",
        ylabel="Lượng bán trung bình / cửa hàng",
        analysis_model=analysis_model,
        baseline_model=baseline_model,
        out_path=out_fig / "error_school_supplies.png",
    )
    _plot_daily_comparison(
        weekend_ctx_mean,
        title=f"T033: Bối cảnh 08–15/08/2017 & cuối tuần 12–13/08 ({baseline_model} M0 vs {analysis_model} M3)",
        ylabel="Lượng bán trung bình / cửa hàng–ngành hàng",
        analysis_model=analysis_model,
        baseline_model=baseline_model,
        out_path=out_fig / "error_holiday_weekend.png",
        highlight_dates=("2017-08-12", "2017-08-13"),
    )
    _plot_cleaning_comparison(
        cleaning_cmp,
        cleaning_quantile,
        analysis_model=analysis_model,
        baseline_model=baseline_model,
        out_path=out_fig / "error_cleaning.png",
    )

    py_ver = platform.python_version()
    summary: dict[str, Any] = {
        "task": "T033",
        "mode": mode,
        "is_final": mode == "final",
        "baseline_model": baseline_model,
        "analysis_model": analysis_model,
        "champion_model": analysis_model if mode == "final" else None,
        "champion_reason": champion_reason,
        "champion_comparison": champion_comp,
        "selected_feature_set": selected_meta.get("selected_feature_set"),
        "primary_seed": int(selected_meta.get("primary_seed", 42)),
        "python_version": py_ver,
        "total_eval_rows": int(len(enriched)),
        "overall": {
            "rmsle": round(float(np.sqrt(enriched["squared_log_error"].mean())), 6),
            "mae": round(float(enriched["absolute_error"].mean()), 6),
            "bias": round(float(enriched["error"].mean()), 6),
        },
        "by_split": split_err.to_dict(orient="records"),
        "by_cluster": cluster_err.to_dict(orient="records"),
        "top5_family_rmsle": top5_family_err.to_dict(orient="records"),
        "top5_family_mae": top5_mae_family.to_dict(orient="records"),
        "by_promotion": promo_err.to_dict(orient="records"),
        "by_zero_sales": zero_err.to_dict(orient="records"),
        "by_holiday_off": holiday_err.to_dict(orient="records"),
        "by_event": event_err.to_dict(orient="records"),
        "cluster_personas_local_test": personas_lt.to_dict(orient="records"),
        "milestone_comparison": {
            "overall": overall_cmp,
            "local_test": lt_cmp,
            "by_split": split_cmp.to_dict(orient="records"),
            "by_cluster": cluster_cmp.to_dict(orient="records"),
            "by_family": family_cmp.to_dict(orient="records"),
            "by_promotion": promo_cmp.to_dict(orient="records"),
            "by_zero_sales": zero_cmp.to_dict(orient="records"),
            "catboost_m0_vs_m3_local_test": catboost_ref_cmp,
        },
        "targeted_error_analysis": {
            "school_and_office_supplies": school_cmp,
            "holiday_weekend_2017_08_12_13": {
                **weekend_cmp,
                "daily": weekend_daily_cmp.to_dict(orient="records"),
            },
            "cleaning_point_forecast": cleaning_cmp,
            "cleaning_quantile": cleaning_quantile,
        },
    }

    safe_summary = _to_json_safe(summary)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(
        json.dumps(safe_summary, ensure_ascii=False, indent=2, allow_nan=False),
        encoding="utf-8",
    )

    report_text = _format_markdown_report(
        mode=mode,
        baseline_model=baseline_model,
        analysis_model=analysis_model,
        selected_meta=selected_meta,
        champion_reason=champion_reason,
        overall_cmp=overall_cmp,
        lt_cmp=lt_cmp,
        split_cmp=split_cmp,
        cluster_err=cluster_err,
        cluster_cmp=cluster_cmp,
        top5_family_err=top5_family_err,
        top5_mae_family=top5_mae_family,
        family_cmp=family_cmp,
        promo_err=promo_err,
        promo_cmp=promo_cmp,
        zero_err=zero_err,
        zero_cmp=zero_cmp,
        holiday_err=holiday_err,
        event_err=event_err,
        personas_lt=personas_lt,
        school_cmp=school_cmp,
        weekend_cmp=weekend_cmp,
        weekend_daily=weekend_daily_cmp,
        cleaning_cmp=cleaning_cmp,
        cleaning_quantile=cleaning_quantile,
        catboost_ref_cmp=catboost_ref_cmp,
        py_version=py_ver,
    )
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text(report_text, encoding="utf-8")

    print(
        f"=== [T033 / DS-11 {mode.upper()}] analysis_model={analysis_model} "
        f"(rows={len(enriched):,}, feat={selected_meta.get('selected_feature_set')}) ==="
    )
    print(f"  Overall RMSLE: {overall_cmp['m0']['rmsle']:.6f} -> {overall_cmp['m3']['rmsle']:.6f} ({overall_cmp['rmsle_improvement_pct']:.2f}%)")
    print(f"  local_test RMSLE: {lt_cmp['m0']['rmsle']:.6f} -> {lt_cmp['m3']['rmsle']:.6f} ({lt_cmp['rmsle_improvement_pct']:.2f}%)")
    print(f"  SCHOOL AND OFFICE SUPPLIES: RMSLE {school_cmp['m0']['rmsle']:.6f} -> {school_cmp['m3']['rmsle']:.6f} | bias {school_cmp['m0']['bias']:+.2f} -> {school_cmp['m3']['bias']:+.2f}")
    print(f"  Weekend 12-13/08: RMSLE {weekend_cmp['m0']['rmsle']:.6f} -> {weekend_cmp['m3']['rmsle']:.6f} | bias {weekend_cmp['m0']['bias']:+.2f} -> {weekend_cmp['m3']['bias']:+.2f}")
    print(f"  CLEANING: RMSLE {cleaning_cmp['m0']['rmsle']:.6f} -> {cleaning_cmp['m3']['rmsle']:.6f} | bias {cleaning_cmp['m0']['bias']:+.2f} -> {cleaning_cmp['m3']['bias']:+.2f} | quantile={cleaning_quantile['status']}")
    print(f"  Saved 8 charts to: {out_fig}")
    print(f"  Saved JSON:        {out_json}")
    print(f"  Saved report:      {out_md}")
    return safe_summary


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="DS-11 / T033 Error Analysis")
    parser.add_argument(
        "--mode",
        choices=("preview", "final"),
        default="final",
        help="Run 'preview' (LightGBM T029 -> data/artifacts/t033_preview/) or 'final' (T030 winner -> official paths).",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    run_error_analysis(mode=args.mode)
