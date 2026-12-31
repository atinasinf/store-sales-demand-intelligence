"""T032 (DS-10): Champion Model Explainability via TreeSHAP (Mốc 3 · LightGBM).

Owner: TV1 | Reviewer: TV3 (QA-18)
Aligned with `config/config.yaml`, `docs/feature_hypotheses.md` (H1–H5 + Phụ lục Feature v2),
and locked Mốc 3 (`m3_tuned`) artifacts:
  - Verifies the locked v4.1 Champion decision and metadata consistency across
    `data/artifacts/metrics/catboost.json`, `data/artifacts/metrics/lightgbm.json`,
    and `data/artifacts/models/lightgbm_models.joblib`.
  - Uses ONLY Validation splits (`fold_1`, `fold_2`; never touches `local_test`).
  - Cross-checks all 57,024 Validation predictions (`fold_1` + `fold_2`) against
    `data/artifacts/predictions/lightgbm.parquet` (`max_abs_diff <= 1e-5`).
  - Draws a deterministic stratified sample (4,000 rows/fold = 8,000 rows total, `seed=42`)
    by `(family, onpromotion > 0)` and verifies exact TreeSHAP additivity (`rtol=0, atol=1e-4`).
  - Exports 4 clean Vietnamese figures (`dpi=300`) to `docs/figures/`:
      - `shap_summary.png` (Top 12 Global Importance + deterministic Beeswarm)
      - `shap_waterfall_holiday.png` (Local Waterfall — Holiday / Holiday-bridge case)
      - `shap_waterfall_promo.png` (Local Waterfall — Strong-promotion case)
      - `shap_waterfall_normal.png` (Local Waterfall — Median-error regular weekday case)
  - Saves complete feature rankings, H1–H5 shares, observational Stage-2 EDA linkage,
    and transparent Waterfall selection funnel statistics to `data/artifacts/shap_summary.json`.
"""

from __future__ import annotations

import json
import re
import sys
import time
import warnings
from pathlib import Path
from typing import Any

import joblib
import matplotlib
import numpy as np
import pandas as pd
import shap

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.features.features_base import build_base_features  # noqa: E402
from src.features.features_full import build_full_features  # noqa: E402
from src.models.model_lgbm import (  # noqa: E402
    DEFAULT_IF_TUNING_PATH,
    DEFAULT_MODEL_PATH,
    FORBIDDEN_FEATURES,
)
from src.models.validation import get_split_masks, load_config  # noqa: E402

DEFAULT_CONFIG_PATH = REPO_ROOT / "config" / "config.yaml"
DEFAULT_CORE_FAMILIES_PATH = REPO_ROOT / "config" / "core_families.json"
DEFAULT_DATASET_PATH = REPO_ROOT / "data" / "artifacts" / "ml_base_dataset.parquet"
DEFAULT_PRED_PATH = REPO_ROOT / "data" / "artifacts" / "predictions" / "lightgbm.parquet"
DEFAULT_LGBM_METRICS_PATH = REPO_ROOT / "data" / "artifacts" / "metrics" / "lightgbm.json"
DEFAULT_CB_METRICS_PATH = REPO_ROOT / "data" / "artifacts" / "metrics" / "catboost.json"
DEFAULT_FIGURES_DIR = REPO_ROOT / "docs" / "figures"
DEFAULT_SHAP_SUMMARY_JSON = REPO_ROOT / "data" / "artifacts" / "shap_summary.json"

VAL_SPLITS: tuple[str, ...] = ("fold_1", "fold_2")
SAMPLES_PER_FOLD = 4000  # 8,000 total Validation rows (within [5,000, 10,000] spec range)
TOP_K_DISPLAY = 12
WATERFALL_MAX_DISPLAY = 10  # 9 top individual features + 1 grouped residual bar

COLOR_FEATURE_V2 = "#216D63"  # Dashboard Teal — upgraded v2 features
COLOR_FEATURE_V4 = "#64748B"  # Neutral Slate — foundational v4 features

FEATURE_V2_COLUMNS: frozenset[str] = frozenset(
    {
        "sales_lag_364",
        "sales_lag_365",
        "sales_lag_364_roll_mean_14",
        "day_of_year",
        "is_day_before_holiday",
        "is_day_after_holiday",
        "is_holiday_weekend",
        "is_event_clean",
        "promo_roll_mean_7",
        "promo_roll_mean_28",
        "promo_ratio_28d",
        "promo_lag_1",
        "promo_lag_7",
    }
)

YEARLY_H2_COLUMNS: frozenset[str] = frozenset(
    {
        "sales_lag_364",
        "sales_lag_365",
        "sales_lag_364_roll_mean_14",
    }
)

HOLIDAY_FLAG_CANDIDATES: tuple[str, ...] = (
    "is_holiday_off",
    "is_day_before_holiday",
    "is_day_after_holiday",
    "is_holiday_weekend",
)

PROMO_FEATURE_CANDIDATES: tuple[str, ...] = (
    "onpromotion",
    "promo_roll_mean_7",
    "promo_roll_mean_28",
    "promo_ratio_28d",
    "promo_lag_1",
    "promo_lag_7",
)

# Mapping of all supported v4 & v2 features to DA-04 hypothesis groups (H1–H7).
# Hypotheses with 0 active features in the selected feature set (e.g. H6, H7 for X_base_v2)
# are excluded rather than zero-padded.
HYPOTHESIS_GROUPS: dict[str, tuple[str, tuple[str, ...]]] = {
    "H1": (
        "H1: Lịch & Chu kỳ trả lương",
        (
            "year",
            "quarter",
            "month",
            "day",
            "day_of_week",
            "day_of_year",
            "is_weekend",
            "is_payday_cycle",
        ),
    ),
    "H2": (
        "H2: Độ trễ & Thống kê trượt doanh số",
        (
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
            "sales_lag_364",
            "sales_lag_365",
            "sales_lag_364_roll_mean_14",
        ),
    ),
    "H3": (
        "H3: Định danh Cửa hàng & Ngành hàng",
        ("store_nbr", "family", "city", "state", "store_type"),
    ),
    "H4": (
        "H4: Khuyến mãi, Ngày lễ & Sự kiện",
        (
            "onpromotion",
            "promo_roll_mean_7",
            "promo_roll_mean_28",
            "promo_ratio_28d",
            "promo_lag_1",
            "promo_lag_7",
            "is_holiday_off",
            "is_day_before_holiday",
            "is_day_after_holiday",
            "is_holiday_weekend",
            "is_work_day",
            "is_event",
            "is_event_clean",
        ),
    ),
    "H5": (
        "H5: Giá dầu WTI trễ",
        ("oil_lag16", "oil_lag28"),
    ),
    "H6": (
        "H6: Cụm cửa hàng K-Means",
        ("ml_cluster_id",),
    ),
    "H7": (
        "H7: Bất thường lịch sử 28 ngày",
        ("anomaly_cnt_28d",),
    ),
}

FEATURE_TO_HYPOTHESIS: dict[str, str] = {
    feat: hid for hid, (_, feats) in HYPOTHESIS_GROUPS.items() for feat in feats
}

# Natural, statistically accurate Vietnamese labels matching src/features/features_base.py formulas
FEATURE_LABELS: dict[str, str] = {
    "sales_roll_mean_7": "TB bán 16–22 ngày trước",
    "sales_roll_mean_14": "TB bán 16–29 ngày trước",
    "sales_roll_mean_28": "TB bán 16–43 ngày trước",
    "sales_roll_std_7": "Độ lệch chuẩn bán 16–22 ngày trước",
    "sales_roll_std_14": "Độ lệch chuẩn bán 16–29 ngày trước",
    "sales_roll_std_28": "Độ lệch chuẩn bán 16–43 ngày trước",
    "sales_lag_16": "Lượng bán 16 ngày trước",
    "sales_lag_21": "Lượng bán 21 ngày trước (3 tuần)",
    "sales_lag_28": "Lượng bán 28 ngày trước (4 tuần)",
    "sales_lag_35": "Lượng bán 35 ngày trước (5 tuần)",
    "sales_lag_364": "Lượng bán cùng thứ năm trước",
    "sales_lag_365": "Lượng bán cùng ngày năm trước",
    "sales_lag_364_roll_mean_14": "TB bán 14 ngày cùng kỳ năm trước",
    "onpromotion": "Số mặt hàng KM trong ngày",
    "promo_roll_mean_7": "TB mặt hàng KM 7 ngày qua",
    "promo_roll_mean_28": "TB mặt hàng KM 28 ngày qua",
    "promo_ratio_28d": "Cường độ KM so với TB 28 ngày",
    "promo_lag_1": "Số mặt hàng KM hôm trước",
    "promo_lag_7": "Số mặt hàng KM cùng thứ tuần trước",
    "day_of_week": "Thứ trong tuần",
    "day_of_year": "Ngày thứ mấy trong năm",
    "is_weekend": "Cuối tuần",
    "is_payday_cycle": "Kỳ trả lương (15 & cuối tháng)",
    "is_holiday_off": "Ngày nghỉ lễ",
    "is_day_before_holiday": "Trước ngày nghỉ lễ",
    "is_day_after_holiday": "Sau ngày nghỉ lễ",
    "is_holiday_weekend": "Cuối tuần liền kề ngày lễ",
    "is_work_day": "Ngày làm bù",
    "is_event": "Sự kiện đặc biệt",
    "is_event_clean": "Sự kiện đặc biệt",
    "oil_lag16": "Giá dầu WTI 16 ngày trước",
    "oil_lag28": "Giá dầu WTI 28 ngày trước",
    "store_nbr": "Mã cửa hàng",
    "family": "Ngành hàng",
    "city": "Thành phố",
    "state": "Tỉnh / Bang",
    "store_type": "Phân hạng cửa hàng",
    "ml_cluster_id": "Cụm cửa hàng",
    "anomaly_cnt_28d": "Số ngày bất thường (28 ngày trễ)",
    "year": "Năm",
    "quarter": "Quý",
    "month": "Tháng",
    "day": "Ngày trong tháng",
}

DOW_VN: dict[int, str] = {
    1: "Thứ 2",
    2: "Thứ 3",
    3: "Thứ 4",
    4: "Thứ 5",
    5: "Thứ 6",
    6: "Thứ 7",
    7: "Chủ nhật",
}

BINARY_FLAG_COLUMNS: frozenset[str] = frozenset(
    {
        "is_weekend",
        "is_payday_cycle",
        "is_holiday_off",
        "is_day_before_holiday",
        "is_day_after_holiday",
        "is_holiday_weekend",
        "is_work_day",
        "is_event",
        "is_event_clean",
    }
)

INTEGER_DISPLAY_COLUMNS: frozenset[str] = frozenset(
    {
        "year",
        "quarter",
        "month",
        "day",
        "day_of_year",
        "onpromotion",
        "promo_lag_1",
        "promo_lag_7",
        "anomaly_cnt_28d",
    }
)


def _configure_matplotlib() -> None:
    """Apply clean, high-DPI Vietnamese-safe typography aligned with Dashboard styling."""
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "axes.edgecolor": "#CBD5E1",
            "axes.linewidth": 0.8,
            "axes.titlesize": 11.8,
            "axes.labelsize": 10.2,
            "xtick.labelsize": 9.4,
            "ytick.labelsize": 9.6,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
            "savefig.dpi": 300,
        }
    )


def _fmt_vn(value: float, decimals: int = 1) -> str:
    """Format numbers with Vietnamese decimal comma and dot thousands separator."""
    s = f"{value:,.{decimals}f}"
    return s.replace(",", "_").replace(".", ",").replace("_", ".")


def _require_nonempty_str(mapping: dict[str, Any], key: str, source_label: str) -> str:
    """Extract a required non-empty string key without silent fallback defaults."""
    val = mapping.get(key)
    if not isinstance(val, str) or not val.strip():
        raise ValueError(f"Missing or invalid required key '{key}' in {source_label}: {val!r}")
    return val.strip()


def _verify_champion_artifacts(
    lgbm_metrics_path: Path,
    cb_metrics_path: Path,
    expected_seed: int,
) -> dict[str, Any]:
    """Strictly verify locked Mốc 3 Champion decision & metadata across metrics JSONs."""
    if not lgbm_metrics_path.is_file() or not cb_metrics_path.is_file():
        raise FileNotFoundError(
            f"Missing required metrics JSON(s): {lgbm_metrics_path}, {cb_metrics_path}"
        )
    lgb_m = json.loads(lgbm_metrics_path.read_text(encoding="utf-8"))
    cb_m = json.loads(cb_metrics_path.read_text(encoding="utf-8"))

    champ = cb_m.get("champion_model")
    if champ is None and isinstance(cb_m.get("champion_comparison"), dict):
        champ = cb_m["champion_comparison"].get("champion_model")
    if champ != "lightgbm":
        raise ValueError(
            f"explain_shap.py expects locked champion_model='lightgbm', got {champ!r} in {cb_metrics_path}"
        )

    lgb_milestone = _require_nonempty_str(lgb_m, "milestone", str(lgbm_metrics_path))
    cb_milestone = _require_nonempty_str(cb_m, "milestone", str(cb_metrics_path))
    if lgb_milestone != cb_milestone:
        raise ValueError(
            f"Milestone mismatch between lightgbm.json ({lgb_milestone!r}) and catboost.json ({cb_milestone!r})"
        )

    selected_feature_set = _require_nonempty_str(
        lgb_m, "selected_feature_set", str(lgbm_metrics_path)
    )
    raw_fv = lgb_m.get("selected_feature_version") or lgb_m.get("feature_version")
    if not isinstance(raw_fv, str) or not raw_fv.strip():
        raise ValueError(f"Missing feature_version in {lgbm_metrics_path}")
    feature_version = raw_fv.strip()

    for seed_key in ("primary_seed", "random_seed", "seed"):
        if seed_key in lgb_m and int(lgb_m[seed_key]) != expected_seed:
            raise ValueError(
                f"Seed mismatch in {lgbm_metrics_path} ({seed_key}={lgb_m[seed_key]} != {expected_seed})"
            )
        if seed_key in cb_m and int(cb_m[seed_key]) != expected_seed:
            raise ValueError(
                f"Seed mismatch in {cb_metrics_path} ({seed_key}={cb_m[seed_key]} != {expected_seed})"
            )

    lgb_cv5 = float(lgb_m["cv_5fold_mean_rmsle"])
    cb_cv5 = float(cb_m["cv_5fold_mean_rmsle"])
    if not (np.isfinite(lgb_cv5) and np.isfinite(cb_cv5)):
        raise ValueError("Non-finite cv_5fold_mean_rmsle in metrics JSON")

    cmp_block = cb_m.get("champion_comparison") or {}
    if "lightgbm" in cmp_block and "cv_5fold_mean_rmsle" in cmp_block["lightgbm"]:
        recorded_lgb = float(cmp_block["lightgbm"]["cv_5fold_mean_rmsle"])
        if not np.isclose(recorded_lgb, lgb_cv5, rtol=0.0, atol=1e-5):
            raise ValueError(
                f"Champion comparison mismatch: catboost.json recorded lightgbm CV5={recorded_lgb}, "
                f"but lightgbm.json has {lgb_cv5}"
            )

    return {
        "champion_model": "lightgbm",
        "milestone": lgb_milestone,
        "selected_feature_set": selected_feature_set,
        "feature_version": feature_version,
        "lightgbm_cv_5fold_mean_rmsle": lgb_cv5,
        "lightgbm_cv_5fold_std_rmsle": float(lgb_m.get("cv_5fold_std_rmsle", 0.0)),
        "catboost_cv_5fold_mean_rmsle": cb_cv5,
        "catboost_cv_5fold_std_rmsle": float(cb_m.get("cv_5fold_std_rmsle", 0.0)),
        "delta_cv_5fold_rmsle": round(cb_cv5 - lgb_cv5, 6),
        "reason": str(
            cb_m.get("champion_reason")
            or cmp_block.get("reason")
            or f"lower cv_5fold_mean_rmsle ({lgb_cv5:.6f} vs {cb_cv5:.6f})"
        ),
    }


def _load_if_params_for_full_v2(
    cfg: dict[str, Any],
    if_tuning_path: Path = DEFAULT_IF_TUNING_PATH,
) -> dict[str, Any]:
    """Read T026 Isolation Forest params if Champion uses X_full_v2 (fallback to config)."""
    if_cfg = cfg["unsupervised"]["isolation_forest"]
    params = {
        "contamination": float(if_cfg["contamination"]),
        "n_estimators_if": int(if_cfg.get("n_estimators", 500)),
        "max_samples_if": if_cfg.get("max_samples", 256),
    }
    if if_tuning_path.is_file():
        t026 = json.loads(if_tuning_path.read_text(encoding="utf-8"))
        bp = t026.get("best_params") or {}
        if "contamination" in bp:
            params["contamination"] = float(bp["contamination"])
        if "n_estimators" in bp:
            params["n_estimators_if"] = int(bp["n_estimators"])
        if "max_samples" in bp:
            params["max_samples_if"] = bp["max_samples"]
    return params


def _apply_categories(
    df_feat: pd.DataFrame,
    categories_map: dict[str, list[Any]],
    cat_cols: tuple[str, ...],
) -> pd.DataFrame:
    """Encode categorical columns using the exact per-fold categories_map learned at training."""
    out = df_feat.copy()
    for col in cat_cols:
        if col not in categories_map:
            raise KeyError(f"Missing categories_map entry for categorical column '{col}'")
        dtype = pd.CategoricalDtype(categories=categories_map[col], ordered=False)
        out[col] = out[col].astype(dtype)
    return out


def _stratified_sample_indices(
    eval_df: pd.DataFrame,
    n_samples: int,
    seed: int,
) -> np.ndarray:
    """Deterministically sample rows stratified by (family, onpromotion > 0)."""
    if not (0 < n_samples <= len(eval_df)):
        raise ValueError(f"Invalid sample size {n_samples} for {len(eval_df)} rows")
    rng = np.random.default_rng(seed)
    strata = (
        eval_df["family"].astype(str)
        + "__"
        + (eval_df["onpromotion"] > 0).astype(int).astype(str)
    )
    counts = strata.value_counts().sort_index()
    raw_alloc = counts / counts.sum() * n_samples
    alloc = np.floor(raw_alloc).astype(int)
    alloc = np.maximum(alloc, 1)
    alloc = np.minimum(alloc, counts)
    diff = n_samples - int(alloc.sum())
    if diff > 0:
        frac = (raw_alloc - np.floor(raw_alloc)).sort_values(ascending=False)
        for key in frac.index:
            if diff == 0:
                break
            if alloc[key] < counts[key]:
                alloc[key] += 1
                diff -= 1
    elif diff < 0:
        over = alloc.sort_values(ascending=False)
        for key in over.index:
            if diff == 0:
                break
            if alloc[key] > 1:
                alloc[key] -= 1
                diff += 1

    chosen: list[np.ndarray] = []
    pos_array = np.arange(len(eval_df))
    for key in sorted(counts.index):
        k = int(alloc[key])
        pool = pos_array[strata.to_numpy() == key]
        chosen.append(rng.choice(pool, size=k, replace=False))
    idx = np.sort(np.concatenate(chosen))
    if len(idx) != n_samples or len(np.unique(idx)) != n_samples:
        raise RuntimeError(f"Stratified sample size/uniqueness check failed: len={len(idx)}")
    return idx


def _compute_tree_shap(
    model: Any,
    x_encoded: pd.DataFrame,
    explainer: shap.TreeExplainer | None = None,
) -> tuple[np.ndarray, float, np.ndarray, float]:
    """Compute exact TreeSHAP values and strictly verify additivity against model.predict."""
    exp_obj = explainer if explainer is not None else shap.TreeExplainer(model)
    shap_values = np.asarray(
        exp_obj.shap_values(x_encoded, check_additivity=True), dtype=np.float64
    )
    ev = exp_obj.expected_value
    base_value = float(np.asarray(ev).reshape(-1)[0])
    preds_log = np.asarray(model.predict(x_encoded), dtype=np.float64)

    if shap_values.shape != x_encoded.shape:
        raise ValueError(f"SHAP shape {shap_values.shape} != X shape {x_encoded.shape}")
    if not (
        np.isfinite(shap_values).all()
        and np.isfinite(preds_log).all()
        and np.isfinite(base_value)
    ):
        raise ValueError("Non-finite values found in TreeSHAP or model predictions")

    reconstructed = base_value + shap_values.sum(axis=1)
    max_err = float(np.max(np.abs(reconstructed - preds_log)))
    if not np.allclose(reconstructed, preds_log, rtol=0.0, atol=1e-4):
        raise ValueError(
            f"SHAP additivity failed! max|E[f(X)] + sum(SHAP) - pred| = {max_err:.6e}"
        )
    return shap_values, base_value, preds_log, max_err


def _format_display_value(
    col: str,
    val: Any,
    cat_cols: frozenset[str],
) -> str:
    """Format a single feature value cleanly for natural Vietnamese Waterfall y-axis ticks."""
    if pd.isna(val):
        return "Thiếu"
    if col == "store_nbr":
        return f"#{int(val)}"
    if col in cat_cols:
        return str(val)
    if col == "day_of_week":
        return DOW_VN.get(int(val), str(int(val)))
    if col in BINARY_FLAG_COLUMNS:
        return "Có" if int(round(float(val))) == 1 else "Không"
    if col == "year":
        return str(int(round(float(val))))
    if col in INTEGER_DISPLAY_COLUMNS:
        return _fmt_vn(float(round(float(val))), 0)
    num = float(val)
    if abs(num) >= 10:
        return _fmt_vn(num, 1)
    return _fmt_vn(num, 2)


def _describe_feature_set_vn(selected_feature_set: str, n_features: int) -> str:
    """Return a natural Vietnamese description of the active feature set."""
    if selected_feature_set == "X_base_v2":
        return f"{n_features} đặc trưng cơ sở mở rộng"
    if selected_feature_set == "X_full_v2":
        return f"{n_features} đặc trưng đầy đủ mở rộng"
    return f"{n_features} đặc trưng ({selected_feature_set})"


def _plot_summary(
    shap_all: np.ndarray,
    x_raw_all: pd.DataFrame,
    feature_names: list[str],
    cat_cols: frozenset[str],
    selected_feature_set: str,
    output_path: Path,
    n_samples: int,
    seed: int,
) -> pd.DataFrame:
    """Generate clean 2-panel Global Importance (Top 12) + deterministic Beeswarm plot."""
    mean_abs = np.mean(np.abs(shap_all), axis=0)
    total_abs = float(mean_abs.sum())
    rank_df = (
        pd.DataFrame(
            {
                "feature": feature_names,
                "label_vn": [FEATURE_LABELS.get(f, f) for f in feature_names],
                "is_feature_v2": [f in FEATURE_V2_COLUMNS for f in feature_names],
                "hypothesis": [FEATURE_TO_HYPOTHESIS[f] for f in feature_names],
                "mean_abs_shap": mean_abs,
                "share_pct": (mean_abs / total_abs) * 100.0,
            }
        )
        .sort_values("mean_abs_shap", ascending=False)
        .reset_index(drop=True)
    )

    top_k = min(TOP_K_DISPLAY, len(feature_names))
    top_df = rank_df.head(top_k).copy()
    top_share = float(top_df["share_pct"].sum())
    top_idx = [feature_names.index(f) for f in top_df["feature"]]
    top_labels = top_df["label_vn"].tolist()

    bee_data = np.full((len(x_raw_all), top_k), np.nan, dtype=np.float64)
    for j, col in enumerate(top_df["feature"]):
        if col not in cat_cols:
            bee_data[:, j] = pd.to_numeric(
                x_raw_all[col], errors="coerce"
            ).to_numpy(dtype=np.float64)

    bee_exp = shap.Explanation(
        values=shap_all[:, top_idx],
        data=bee_data,
        feature_names=top_labels,
    )

    fig, (ax_bar, ax_bee) = plt.subplots(
        1,
        2,
        figsize=(15.6, 7.6),
        gridspec_kw={"width_ratios": [1.0, 1.15], "wspace": 0.12},
    )

    y_pos = np.arange(top_k)[::-1]
    colors = [
        COLOR_FEATURE_V2 if is_v2 else COLOR_FEATURE_V4
        for is_v2 in top_df["is_feature_v2"]
    ]
    bars = ax_bar.barh(
        y_pos,
        top_df["mean_abs_shap"].to_numpy(),
        color=colors,
        height=0.68,
        edgecolor="none",
        alpha=0.94,
    )
    ax_bar.set_yticks(y_pos)
    ax_bar.set_yticklabels(top_labels, fontsize=10.0, color="#0F172A")
    ax_bar.set_ylim(-0.6, top_k - 0.4)
    max_val = float(top_df["mean_abs_shap"].max())
    ax_bar.set_xlim(0, max_val * 1.30)
    ax_bar.grid(axis="x", linestyle=":", alpha=0.45, color="#94A3B8")
    ax_bar.spines["top"].set_visible(False)
    ax_bar.spines["right"].set_visible(False)
    ax_bar.set_xlabel("Mức đóng góp trung bình |SHAP| trên log1p(sales)", color="#334155")
    ax_bar.set_title(
        f"Độ quan trọng toàn cục ({top_k} yếu tố dẫn đầu)",
        pad=10,
        fontweight="bold",
        color="#0F172A",
    )

    for bar, (_, row) in zip(bars, top_df.iterrows()):
        w = bar.get_width()
        ax_bar.text(
            w + max_val * 0.016,
            bar.get_y() + bar.get_height() / 2.0,
            f"{_fmt_vn(float(row['mean_abs_shap']), 3)} ({_fmt_vn(float(row['share_pct']), 1)}%)",
            va="center",
            ha="left",
            fontsize=9.1,
            color="#1E293B",
        )

    legend_handles = [
        Patch(facecolor=COLOR_FEATURE_V4, label="Nhóm đặc trưng gốc"),
        Patch(facecolor=COLOR_FEATURE_V2, label="Nhóm đặc trưng bổ sung (chu kỳ năm, KM & cầu lễ)"),
    ]
    ax_bar.legend(
        handles=legend_handles,
        loc="lower right",
        frameon=True,
        framealpha=0.96,
        edgecolor="#E2E8F0",
        fontsize=8.9,
    )

    plt.sca(ax_bee)
    rng_state = np.random.get_state()
    np.random.seed(seed)
    try:
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore", message="All-NaN slice encountered", category=RuntimeWarning
            )
            shap.plots.beeswarm(
                bee_exp,
                max_display=top_k,
                order=np.arange(top_k),
                ax=ax_bee,
                show=False,
                plot_size=None,
                color_bar=True,
                color_bar_label="Giá trị đặc trưng (Thấp → Cao; Xám = Biến phân loại)",
                s=11,
                alpha=0.68,
                group_remaining_features=False,
            )
    finally:
        np.random.set_state(rng_state)

    ax_bee.set_yticklabels([])
    ax_bee.set_ylabel("")
    ax_bee.set_ylim(-0.6, top_k - 0.4)
    ax_bee.grid(axis="x", linestyle=":", alpha=0.45, color="#94A3B8")
    ax_bee.spines["top"].set_visible(False)
    ax_bee.spines["right"].set_visible(False)
    ax_bee.set_xlabel(
        "Chiều tác động SHAP lên dự báo log1p(sales)",
        fontsize=10.2,
        color="#334155",
    )
    ax_bee.set_title(
        "Phân phối & chiều tác động theo giá trị",
        pad=10,
        fontsize=11.8,
        fontweight="bold",
        color="#0F172A",
    )
    if len(fig.axes) > 2:
        cb_ax = fig.axes[-1]
        cb_ticks = [t.get_text() for t in cb_ax.get_yticklabels()]
        if cb_ticks:
            cb_ax.set_yticklabels(
                [{"Low": "Thấp", "High": "Cao"}.get(t, t) for t in cb_ticks],
                fontsize=9.2,
            )
        cb_ax.yaxis.label.set_size(9.8)

    feat_desc_vn = _describe_feature_set_vn(selected_feature_set, len(feature_names))
    fig.suptitle(
        "Các yếu tố chi phối dự báo doanh số của mô hình LightGBM",
        fontsize=14.0,
        fontweight="bold",
        color="#0F172A",
        y=0.985,
    )
    fig.text(
        0.5,
        0.935,
        f"Đánh giá trên {_fmt_vn(float(n_samples), 0)} quan sát kiểm định (29/06–30/07/2017) · "
        f"Bộ {feat_desc_vn} · {top_k} biến dẫn đầu chiếm {_fmt_vn(top_share, 1)}% tổng tác động",
        ha="center",
        fontsize=10.0,
        color="#475569",
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.subplots_adjust(left=0.22, right=0.95, top=0.86, bottom=0.10, wspace=0.11)
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return rank_df


def _plot_single_waterfall(
    shap_row: np.ndarray,
    base_value: float,
    raw_row: pd.Series,
    feature_names: list[str],
    cat_cols: frozenset[str],
    split_name: str,
    y_true: float,
    y_pred: float,
    scenario_title: str,
    output_path: Path,
    max_display: int = WATERFALL_MAX_DISPLAY,
) -> dict[str, Any]:
    """Render one clean Waterfall plot with header real-unit summary and max 10 bars."""
    display_names = [FEATURE_LABELS.get(c, c) for c in feature_names]
    display_vals = np.array(
        [_format_display_value(c, raw_row[c], cat_cols) for c in feature_names],
        dtype=object,
    )
    exp = shap.Explanation(
        values=shap_row,
        base_values=base_value,
        data=display_vals,
        feature_names=display_names,
    )

    fig = plt.figure(figsize=(11.8, 7.2))
    shap.plots.waterfall(exp, max_display=max_display, show=False)
    fig = plt.gcf()
    fig.set_size_inches(11.8, 7.2)
    ax_main = fig.axes[0]
    for a in fig.axes:
        a.set_title("")

    ytick_labels = [t.get_text() for t in ax_main.get_yticklabels()]
    localized = [
        re.sub(r"(\d+)\s+other features", r"\1 yếu tố còn lại", lbl)
        for lbl in ytick_labels
    ]
    ax_main.set_yticklabels(localized, fontsize=9.8)

    f_x = float(base_value + shap_row.sum())
    base_sales = max(0.0, float(np.expm1(base_value)))
    err_pct = ((y_pred - y_true) / max(y_true, 1.0)) * 100.0
    if abs(err_pct) < 0.05:
        err_pct = 0.0
    date_ts = pd.Timestamp(raw_row["date"])
    date_vn = date_ts.strftime("%d/%m/%Y")
    date_iso = date_ts.strftime("%Y-%m-%d")
    dow_str = DOW_VN.get(int(raw_row["day_of_week"]), "")

    ax_main.set_xlabel(
        "Đóng góp SHAP trên thang log1p(sales)   [f(x) = E[f(X)] + Σ SHAP]",
        fontsize=10.0,
        color="#334155",
        labelpad=22,
    )
    ax_main.grid(axis="x", linestyle=":", alpha=0.38, color="#94A3B8")

    fig.suptitle(
        scenario_title,
        fontsize=13.6,
        fontweight="bold",
        color="#0F172A",
        y=0.985,
    )
    context_line = (
        f"Cửa hàng #{int(raw_row['store_nbr'])} ({raw_row['city']}, Hạng {raw_row['store_type']})  ·  "
        f"Ngành {raw_row['family']}  ·  Ngày {date_vn} ({dow_str})"
    )
    err_sign = "+" if err_pct > 0 else ""
    err_vn = f"{err_sign}{_fmt_vn(err_pct, 1)}%"
    unit_line = (
        f"Mức nền mô hình {_fmt_vn(base_sales, 1)}  →  "
        f"Dự báo {_fmt_vn(y_pred, 1)}  ·  Thực tế {_fmt_vn(y_true, 1)} đơn vị "
        f"(chênh lệch {err_vn})"
    )
    fig.text(0.5, 0.935, context_line, ha="center", fontsize=9.8, color="#475569")
    fig.text(
        0.5,
        0.892,
        unit_line,
        ha="center",
        fontsize=10.2,
        fontweight="bold",
        color="#216D63",
    )

    fig.subplots_adjust(left=0.34, right=0.95, top=0.81, bottom=0.14)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)

    order = np.argsort(np.abs(shap_row))[::-1][:9]
    active_hol_flags = {
        c: int(raw_row[c])
        for c in HOLIDAY_FLAG_CANDIDATES
        if c in raw_row.index
    }
    return {
        "split_name": split_name,
        "date": date_iso,
        "day_of_week": dow_str,
        "store_nbr": int(raw_row["store_nbr"]),
        "city": str(raw_row["city"]),
        "store_type": str(raw_row["store_type"]),
        "family": str(raw_row["family"]),
        "onpromotion": int(raw_row["onpromotion"]),
        "promo_roll_mean_7": (
            round(float(raw_row["promo_roll_mean_7"]), 4)
            if "promo_roll_mean_7" in raw_row.index
            else None
        ),
        "holiday_flags": active_hol_flags,
        "is_weekend": int(raw_row["is_weekend"]),
        "is_payday_cycle": int(raw_row["is_payday_cycle"]),
        "base_sales_units": round(base_sales, 4),
        "y_true": round(float(y_true), 4),
        "y_pred": round(float(y_pred), 4),
        "base_value_log1p": round(float(base_value), 6),
        "f_x_log1p": round(f_x, 6),
        "pct_error": round(float(err_pct), 2),
        "figure": str(output_path.relative_to(REPO_ROOT).as_posix()),
        "top_contributors": [
            {
                "feature": feature_names[i],
                "label_vn": FEATURE_LABELS.get(feature_names[i], feature_names[i]),
                "value": _format_display_value(
                    feature_names[i], raw_row[feature_names[i]], cat_cols
                ),
                "shap_value": round(float(shap_row[i]), 6),
            }
            for i in order
        ],
    }


def _select_waterfall_cases(
    fold_eval_raw: dict[str, pd.DataFrame],
    fold_models: dict[str, dict[str, Any]],
    fold_explainers: dict[str, shap.TreeExplainer],
    feature_names: list[str],
    cat_cols: tuple[str, ...],
    core_families: set[str],
) -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any]]]:
    """Deterministically select 3 Top-10 Validation cases with full funnel audit stats."""
    hol_cols = [c for c in HOLIDAY_FLAG_CANDIDATES if c in feature_names]
    hol_idx = [feature_names.index(c) for c in hol_cols]
    promo_cols = [c for c in PROMO_FEATURE_CANDIDATES if c in feature_names]
    promo_idx = [feature_names.index(c) for c in promo_cols]
    promo7_idx = (
        feature_names.index("promo_roll_mean_7")
        if "promo_roll_mean_7" in feature_names
        else None
    )
    ev_col = "is_event_clean" if "is_event_clean" in feature_names else "is_event"
    visible_k = WATERFALL_MAX_DISPLAY - 1  # 9 individual bars shown before residual bar

    def _evaluate_pool(
        mask_fn: Any,
        max_abs_log_err: float = 0.25,
        max_shap_eval: int | None = None,
    ) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        records: list[dict[str, Any]] = []
        n_raw_total = 0
        n_err_filtered_total = 0
        n_shap_evaluated_total = 0
        raw_abs_pct_errors: list[np.ndarray] = []
        raw_abs_log_errors: list[np.ndarray] = []

        for split_name in VAL_SPLITS:
            raw_df = fold_eval_raw[split_name]
            m_info = fold_models[split_name]
            base_mask = (
                raw_df["family"].isin(core_families)
                & (raw_df["sales"] >= 30.0)
                & mask_fn(raw_df)
            )
            cand = raw_df.loc[base_mask].copy()
            if cand.empty:
                continue
            n_raw_total += len(cand)

            x_enc = _apply_categories(
                cand[feature_names], m_info["categories_map"], cat_cols
            )
            pred_log = np.asarray(m_info["model"].predict(x_enc), dtype=np.float64)
            y_true = cand["sales"].to_numpy(dtype=np.float64)
            y_pred = np.clip(np.expm1(pred_log), 0.0, None)
            abs_log_err = np.abs(pred_log - np.log1p(y_true))
            abs_pct_err = (np.abs(y_pred - y_true) / np.maximum(y_true, 1.0)) * 100.0
            raw_abs_pct_errors.append(abs_pct_err)
            raw_abs_log_errors.append(abs_log_err)

            acc_mask = abs_log_err <= max_abs_log_err
            n_acc = int(acc_mask.sum())
            if n_acc == 0:
                continue
            n_err_filtered_total += n_acc
            cand = cand.loc[acc_mask].reset_index(drop=True)
            x_enc = x_enc.loc[acc_mask].reset_index(drop=True)
            y_true = y_true[acc_mask]
            y_pred = y_pred[acc_mask]
            abs_log_err = abs_log_err[acc_mask]

            if max_shap_eval is not None and len(cand) > max_shap_eval:
                # Uniform quantile grid over abs_log_err (not top-accuracy cherry-pick)
                order_err = np.argsort(abs_log_err)
                grid_pos = np.linspace(0, len(cand) - 1, num=max_shap_eval, dtype=int)
                keep = order_err[grid_pos]
                cand = cand.iloc[keep].reset_index(drop=True)
                x_enc = x_enc.iloc[keep].reset_index(drop=True)
                y_true = y_true[keep]
                y_pred = y_pred[keep]
                abs_log_err = abs_log_err[keep]

            n_shap_evaluated_total += len(cand)
            sv, base_val, _, _ = _compute_tree_shap(
                m_info["model"], x_enc, explainer=fold_explainers[split_name]
            )
            for i in range(len(cand)):
                s_row = sv[i]
                top_positions = set(np.argsort(np.abs(s_row))[::-1][:visible_k].tolist())
                hol_abs_sum = float(np.sum(np.abs(s_row[hol_idx]))) if hol_idx else 0.0
                hol_signed_sum = float(np.sum(s_row[hol_idx])) if hol_idx else 0.0
                hol_visible = any(idx in top_positions for idx in hol_idx)
                promo_signed_sum = float(np.sum(s_row[promo_idx])) if promo_idx else 0.0
                promo7_shap = (
                    float(s_row[promo7_idx]) if promo7_idx is not None else 0.0
                )
                records.append(
                    {
                        "split_name": split_name,
                        "raw_row": cand.iloc[i],
                        "shap_row": s_row,
                        "base_value": base_val,
                        "y_true": float(y_true[i]),
                        "y_pred": float(y_pred[i]),
                        "abs_log_err": float(abs_log_err[i]),
                        "hol_abs_sum": hol_abs_sum,
                        "hol_signed_sum": hol_signed_sum,
                        "hol_in_top_bars": hol_visible,
                        "promo_signed_sum": promo_signed_sum,
                        "promo7_shap": promo7_shap,
                    }
                )

        all_raw_pct = (
            np.concatenate(raw_abs_pct_errors) if raw_abs_pct_errors else np.array([])
        )
        all_raw_log = (
            np.concatenate(raw_abs_log_errors) if raw_abs_log_errors else np.array([])
        )
        funnel = {
            "n_raw_candidates": int(n_raw_total),
            "max_abs_log_err_filter": float(max_abs_log_err),
            "n_within_error_bound": int(n_err_filtered_total),
            "n_evaluated_shap": int(n_shap_evaluated_total),
            "raw_pool_median_abs_pct_error": (
                round(float(np.median(all_raw_pct)), 2) if len(all_raw_pct) > 0 else None
            ),
            "raw_pool_median_abs_log_error": (
                round(float(np.median(all_raw_log)), 6) if len(all_raw_log) > 0 else None
            ),
        }
        return records, funnel

    # Case 1: Holiday / Holiday-Bridge on Validation (ranked by |SHAP| of holiday flags)
    has_any_hol = lambda d: d[hol_cols].sum(axis=1) >= 1
    has_no_recent_promo = (
        (lambda d: (d["onpromotion"] == 0) & (d["promo_roll_mean_7"] == 0))
        if "promo_roll_mean_7" in feature_names
        else (lambda d: d["onpromotion"] == 0)
    )
    hol_tier_used = "tier1_pure_holiday_no_7d_promo"
    holiday_pool, hol_funnel = _evaluate_pool(
        lambda d: has_any_hol(d)
        & has_no_recent_promo(d)
        & (d[ev_col] == 0)
        & (d["is_work_day"] == 0),
        max_abs_log_err=0.25,
    )
    if not any(r["hol_in_top_bars"] for r in holiday_pool):
        tier2, tier2_funnel = _evaluate_pool(
            lambda d: has_any_hol(d)
            & (d["onpromotion"] == 0)
            & (d[ev_col] == 0)
            & (d["is_work_day"] == 0),
            max_abs_log_err=0.25,
        )
        if any(r["hol_in_top_bars"] for r in tier2) or not holiday_pool:
            holiday_pool = tier2
            hol_funnel = tier2_funnel
            hol_tier_used = "tier2_holiday_no_same_day_promo"
    if not holiday_pool:
        holiday_pool, hol_funnel = _evaluate_pool(
            lambda d: has_any_hol(d) & (d["onpromotion"] == 0),
            max_abs_log_err=0.35,
        )
        hol_tier_used = "tier3_holiday_relaxed"
    if not holiday_pool:
        raise RuntimeError("No valid holiday/bridge candidates found in Validation splits")

    holiday_case = max(
        holiday_pool,
        key=lambda r: (int(r["hol_in_top_bars"]), r["hol_abs_sum"], -r["abs_log_err"]),
    )

    # Case 2: Strong Promotion (zero holiday/bridge/event/workday flags, onpromotion >= 15)
    no_any_hol = lambda d: d[hol_cols].sum(axis=1) == 0
    promo_pool, promo_funnel = _evaluate_pool(
        lambda d: no_any_hol(d)
        & (d[ev_col] == 0)
        & (d["is_work_day"] == 0)
        & (d["onpromotion"] >= 15),
        max_abs_log_err=0.22,
    )
    if not promo_pool:
        raise RuntimeError("No valid strong-promotion candidates found in Validation splits")
    promo_case = max(
        promo_pool,
        key=lambda r: (r["promo_signed_sum"], -r["abs_log_err"]),
    )

    # Case 3: Regular Weekday — pick candidate closest to pool MEDIAN abs_log_err (avoids 0% error cherry-pick)
    no_28d_promo = (
        (lambda d: (d["onpromotion"] == 0) & (d["promo_roll_mean_28"] == 0))
        if "promo_roll_mean_28" in feature_names
        else (lambda d: d["onpromotion"] == 0)
    )
    no_7d_promo = (
        (lambda d: (d["onpromotion"] == 0) & (d["promo_roll_mean_7"] == 0))
        if "promo_roll_mean_7" in feature_names
        else (lambda d: d["onpromotion"] == 0)
    )
    normal_tier = "tier1_zero_28d_promo_weekday"
    normal_pool, normal_funnel = _evaluate_pool(
        lambda d: no_any_hol(d)
        & (d[ev_col] == 0)
        & (d["is_work_day"] == 0)
        & (d["is_weekend"] == 0)
        & (d["is_payday_cycle"] == 0)
        & no_28d_promo(d)
        & (d["sales"] >= 150.0)
        & (d["sales"] <= 2500.0),
        max_abs_log_err=0.20,
    )
    if not normal_pool:
        normal_tier = "tier2_zero_7d_promo_weekday"
        normal_pool, normal_funnel = _evaluate_pool(
            lambda d: no_any_hol(d)
            & (d[ev_col] == 0)
            & (d["is_work_day"] == 0)
            & (d["is_weekend"] == 0)
            & (d["is_payday_cycle"] == 0)
            & no_7d_promo(d)
            & (d["sales"] >= 150.0)
            & (d["sales"] <= 2500.0),
            max_abs_log_err=0.20,
        )
    if not normal_pool:
        normal_tier = "tier3_zero_same_day_promo_weekday"
        normal_pool, normal_funnel = _evaluate_pool(
            lambda d: no_any_hol(d)
            & (d[ev_col] == 0)
            & (d["is_work_day"] == 0)
            & (d["is_weekend"] == 0)
            & (d["is_payday_cycle"] == 0)
            & (d["onpromotion"] == 0)
            & (d["sales"] >= 150.0)
            & (d["sales"] <= 2500.0),
            max_abs_log_err=0.20,
            max_shap_eval=200,
        )
    if not normal_pool:
        raise RuntimeError("No valid regular-weekday candidates found in Validation splits")

    used_fams = {
        str(holiday_case["raw_row"]["family"]),
        str(promo_case["raw_row"]["family"]),
    }
    diff_fam = [r for r in normal_pool if str(r["raw_row"]["family"]) not in used_fams]
    eligible_normal = diff_fam or normal_pool
    target_log_err = float(
        normal_funnel["raw_pool_median_abs_log_error"]
        if normal_funnel["raw_pool_median_abs_log_error"] is not None
        else np.median([r["abs_log_err"] for r in eligible_normal])
    )
    normal_case = min(
        eligible_normal,
        key=lambda r: (
            abs(r["abs_log_err"] - target_log_err),
            r["split_name"],
            int(r["raw_row"]["store_nbr"]),
            str(r["raw_row"]["date"]),
        ),
    )

    hol_promo7_val = (
        round(float(holiday_case["raw_row"]["promo_roll_mean_7"]), 4)
        if "promo_roll_mean_7" in holiday_case["raw_row"].index
        else 0.0
    )
    selection_meta = {
        "holiday": {
            "tier_used": hol_tier_used,
            "ranking_rule": "max(hol_in_top9_bars, sum(|SHAP_holiday_flags|), -abs_log_err)",
            **hol_funnel,
            "holiday_flags_checked": hol_cols,
            "holiday_group_abs_shap": round(holiday_case["hol_abs_sum"], 6),
            "holiday_group_signed_shap": round(holiday_case["hol_signed_sum"], 6),
            "holiday_visible_in_top9_bars": bool(holiday_case["hol_in_top_bars"]),
            "trailing_promo_roll_mean_7": hol_promo7_val,
            "trailing_promo_roll_mean_7_shap": round(holiday_case["promo7_shap"], 6),
            "context_note": (
                "Trong giai đoạn kiểm định 29/06–30/07/2017 chỉ phát sinh ngày lễ cấp địa phương "
                "(Santo Domingo, Cayambe, Guayaquil); ca được chọn không có khuyến mãi trong ngày "
                f"(onpromotion=0) nhưng còn lịch sử khuyến mãi 7 ngày trước (promo_roll_mean_7={hol_promo7_val})."
            ),
        },
        "promo": {
            "ranking_rule": "max(sum(SHAP_promo_features), -abs_log_err) among onpromotion >= 15",
            **promo_funnel,
            "promo_features_checked": promo_cols,
            "promo_group_signed_shap": round(promo_case["promo_signed_sum"], 6),
        },
        "normal": {
            "tier_used": normal_tier,
            "ranking_rule": "min(|abs_log_err - raw_pool_median_abs_log_error|) on distinct family",
            **normal_funnel,
            "selected_abs_log_error": round(normal_case["abs_log_err"], 6),
            "distinct_family_enforced": bool(diff_fam),
        },
    }
    return (
        {
            "holiday": holiday_case,
            "promo": promo_case,
            "normal": normal_case,
        },
        selection_meta,
    )


def run_shap_explanation(
    config_path: str | Path = DEFAULT_CONFIG_PATH,
    core_families_path: str | Path = DEFAULT_CORE_FAMILIES_PATH,
    dataset_path: str | Path = DEFAULT_DATASET_PATH,
    model_path: str | Path = DEFAULT_MODEL_PATH,
    pred_path: str | Path = DEFAULT_PRED_PATH,
    lgbm_metrics_path: str | Path = DEFAULT_LGBM_METRICS_PATH,
    cb_metrics_path: str | Path = DEFAULT_CB_METRICS_PATH,
    figures_dir: str | Path = DEFAULT_FIGURES_DIR,
    summary_json_path: str | Path = DEFAULT_SHAP_SUMMARY_JSON,
    samples_per_fold: int = SAMPLES_PER_FOLD,
) -> dict[str, Any]:
    """Run T032 TreeSHAP on locked Mốc 3 Champion LightGBM across Validation folds."""
    t0 = time.perf_counter()
    _configure_matplotlib()

    cfg = load_config(config_path)
    seed = int(cfg["project"]["random_seed"])

    champ_info = _verify_champion_artifacts(
        Path(lgbm_metrics_path), Path(cb_metrics_path), expected_seed=seed
    )
    print(
        f"[T032 Champion Verified] champion={champ_info['champion_model']} | "
        f"milestone={champ_info['milestone']} | feature_set={champ_info['selected_feature_set']} | "
        f"CV5={champ_info['lightgbm_cv_5fold_mean_rmsle']:.6f} vs "
        f"CatBoost={champ_info['catboost_cv_5fold_mean_rmsle']:.6f}"
    )

    if not Path(pred_path).is_file():
        raise FileNotFoundError(
            f"Required Champion prediction Parquet missing: {pred_path}"
        )
    preds_parquet = pd.read_parquet(pred_path)
    preds_parquet["date"] = pd.to_datetime(preds_parquet["date"]).astype("datetime64[ns]")

    core_families = set(
        json.loads(Path(core_families_path).read_text(encoding="utf-8"))["core_families"]
    )

    if not Path(model_path).is_file():
        raise FileNotFoundError(f"Saved LightGBM model bundle missing: {model_path}")
    saved_models: dict[str, dict[str, Any]] = joblib.load(model_path)
    for sp in VAL_SPLITS:
        if sp not in saved_models:
            raise KeyError(f"Missing Validation split '{sp}' in {model_path}")

    first_bundle = saved_models[VAL_SPLITS[0]]
    feature_columns = list(first_bundle["feature_columns"])
    cat_cols_tuple = tuple(first_bundle["categorical_features"])
    cat_cols_set = frozenset(cat_cols_tuple)
    model_milestone = _require_nonempty_str(first_bundle, "milestone", f"{model_path}[fold_1]")
    model_feature_version = _require_nonempty_str(
        first_bundle, "feature_version", f"{model_path}[fold_1]"
    )
    model_selected_set = _require_nonempty_str(
        first_bundle, "selected_feature_set", f"{model_path}[fold_1]"
    )

    if model_milestone != champ_info["milestone"]:
        raise ValueError(
            f"Model milestone ({model_milestone!r}) != metrics milestone ({champ_info['milestone']!r})"
        )
    if model_selected_set != champ_info["selected_feature_set"]:
        raise ValueError(
            f"Model selected_feature_set ({model_selected_set!r}) != metrics ({champ_info['selected_feature_set']!r})"
        )
    if model_feature_version != champ_info["feature_version"]:
        raise ValueError(
            f"Model feature_version ({model_feature_version!r}) != metrics ({champ_info['feature_version']!r})"
        )

    for sp in VAL_SPLITS:
        b = saved_models[sp]
        if list(b["feature_columns"]) != feature_columns:
            raise ValueError(f"feature_columns mismatch in {sp}")
        if tuple(b["categorical_features"]) != cat_cols_tuple:
            raise ValueError(f"categorical_features mismatch in {sp}")
        if b.get("milestone") != model_milestone:
            raise ValueError(f"milestone mismatch in {sp}: {b.get('milestone')!r}")
        if b.get("selected_feature_set") != model_selected_set:
            raise ValueError(
                f"selected_feature_set mismatch in {sp}: {b.get('selected_feature_set')!r}"
            )
        if b.get("feature_version") != model_feature_version:
            raise ValueError(
                f"feature_version mismatch in {sp}: {b.get('feature_version')!r}"
            )
        if int(b.get("seed", -1)) != seed:
            raise ValueError(f"seed mismatch in {sp}: {b.get('seed')!r} != {seed}")

    if not FORBIDDEN_FEATURES.isdisjoint(feature_columns):
        raise ValueError("Forbidden/leakage column detected in saved model feature_columns")
    if "promo_lead_1" in feature_columns:
        raise ValueError("Prohibited promo_lead_1 found in feature_columns")
    unmapped = [f for f in feature_columns if f not in FEATURE_TO_HYPOTHESIS]
    if unmapped:
        raise ValueError(f"Unmapped feature(s) in HYPOTHESIS_GROUPS: {unmapped}")

    raw_df = pd.read_parquet(dataset_path)
    raw_df["date"] = pd.to_datetime(raw_df["date"]).astype("datetime64[ns]")
    shared_base = build_base_features(raw_df, cfg, feature_version=model_feature_version)
    if_params = (
        _load_if_params_for_full_v2(cfg)
        if model_selected_set == "X_full_v2"
        else None
    )

    fold_eval_raw: dict[str, pd.DataFrame] = {}
    fold_explainers: dict[str, shap.TreeExplainer] = {}
    shap_chunks: list[np.ndarray] = []
    x_raw_chunks: list[pd.DataFrame] = []
    fold_stats: dict[str, dict[str, Any]] = {}

    for idx_sp, sp in enumerate(VAL_SPLITS):
        if model_selected_set in ("X_base", "X_base_v2"):
            feat_df = shared_base
        else:
            fit_end = pd.Timestamp(saved_models[sp]["train_end"])
            full_kwargs: dict[str, Any] = {
                "df": raw_df,
                "fit_end_date": fit_end,
                "config": cfg,
                "feature_version": model_feature_version,
                "base_df": shared_base,
            }
            if if_params is not None:
                full_kwargs.update(if_params)
            feat_df = build_full_features(**full_kwargs)

        _, eval_mask = get_split_masks(pd.to_datetime(feat_df["date"]), cfg, sp)
        eval_df = feat_df.loc[eval_mask].reset_index(drop=True)
        expected_rows = int(cfg["forecast"]["horizon"]) * 54 * 33
        if len(eval_df) != expected_rows:
            raise ValueError(
                f"Expected {expected_rows} Validation rows in {sp}, got {len(eval_df)}"
            )
        if int(eval_df[feature_columns].isna().sum().sum()) != 0:
            raise ValueError(f"Unexpected NaN in Validation feature matrix for {sp}")
        fold_eval_raw[sp] = eval_df

        x_full_eval_enc = _apply_categories(
            eval_df[feature_columns], saved_models[sp]["categories_map"], cat_cols_tuple
        )
        full_pred_log = np.asarray(
            saved_models[sp]["model"].predict(x_full_eval_enc), dtype=np.float64
        )
        if not np.isfinite(full_pred_log).all():
            raise ValueError(f"Non-finite log predictions produced on {sp}")
        full_y_hat = np.clip(np.expm1(full_pred_log), 0.0, None)

        ref_sp = preds_parquet.loc[preds_parquet["split_name"] == sp]
        merged_check = (
            eval_df[["date", "store_nbr", "family"]]
            .assign(y_hat=full_y_hat)
            .merge(
                ref_sp[["date", "store_nbr", "family", "y_pred"]],
                on=["date", "store_nbr", "family"],
                how="inner",
                validate="one_to_one",
            )
        )
        if len(merged_check) != expected_rows:
            raise ValueError(
                f"Key mismatch against {pred_path} on {sp}: matched {len(merged_check)}/{expected_rows}"
            )
        diff_arr = np.abs(
            merged_check["y_hat"].to_numpy(dtype=np.float64)
            - merged_check["y_pred"].to_numpy(dtype=np.float64)
        )
        if not np.isfinite(diff_arr).all():
            raise ValueError(f"Non-finite prediction diff against {pred_path} on {sp}")
        parquet_max_diff = float(np.max(diff_arr))
        if parquet_max_diff > 1e-5:
            raise ValueError(
                f"Model prediction mismatch vs {pred_path} on {sp}: max_diff={parquet_max_diff}"
            )

        sample_idx = _stratified_sample_indices(
            eval_df, n_samples=samples_per_fold, seed=seed + idx_sp
        )
        sample_df = eval_df.iloc[sample_idx].reset_index(drop=True)
        x_enc = x_full_eval_enc.iloc[sample_idx].reset_index(drop=True)

        t_sp = time.perf_counter()
        fold_explainers[sp] = shap.TreeExplainer(saved_models[sp]["model"])
        sv, base_val, preds_log, max_add_err = _compute_tree_shap(
            saved_models[sp]["model"], x_enc, explainer=fold_explainers[sp]
        )
        sp_sec = time.perf_counter() - t_sp

        shap_chunks.append(sv)
        x_raw_chunks.append(sample_df[feature_columns])
        fold_stats[sp] = {
            "n_val_rows": int(len(eval_df)),
            "n_sampled": int(len(sample_df)),
            "refit_n_estimators": int(saved_models[sp].get("refit_n_estimators", 0)),
            "expected_value_log1p": round(base_val, 6),
            "expected_value_sales_units": round(max(0.0, float(np.expm1(base_val))), 4),
            "mean_pred_log1p": round(float(preds_log.mean()), 6),
            "max_additivity_error": float(f"{max_add_err:.3e}"),
            "max_parquet_pred_diff": float(f"{parquet_max_diff:.3e}"),
            "shap_seconds": round(sp_sec, 3),
        }
        print(
            f"[{sp}] sampled={len(sample_df):,}/{len(eval_df):,} | "
            f"trees={fold_stats[sp]['refit_n_estimators']} | E[f(X)]={base_val:.4f} | "
            f"additivity_err={max_add_err:.2e} | parquet_diff={parquet_max_diff:.2e} | time={sp_sec:.2f}s"
        )

    shap_all = np.vstack(shap_chunks)
    x_raw_all = pd.concat(x_raw_chunks, ignore_index=True)
    total_samples = len(x_raw_all)
    if not (5000 <= total_samples <= 10000):
        raise ValueError(
            f"Total Validation SHAP sample ({total_samples}) outside [5000, 10000]"
        )

    fig_dir = Path(figures_dir)
    summary_fig_path = fig_dir / "shap_summary.png"
    rank_df = _plot_summary(
        shap_all=shap_all,
        x_raw_all=x_raw_all,
        feature_names=feature_columns,
        cat_cols=cat_cols_set,
        selected_feature_set=model_selected_set,
        output_path=summary_fig_path,
        n_samples=total_samples,
        seed=seed,
    )

    hyp_summary: list[dict[str, Any]] = []
    excluded_hypotheses: list[str] = []
    for hid, (hlabel, _) in HYPOTHESIS_GROUPS.items():
        sub = rank_df.loc[rank_df["hypothesis"] == hid]
        if sub.empty:
            excluded_hypotheses.append(hlabel)
            continue
        hyp_summary.append(
            {
                "hypothesis": hid,
                "label": hlabel,
                "n_features": int(len(sub)),
                "sum_mean_abs_shap": round(float(sub["mean_abs_shap"].sum()), 6),
                "share_pct": round(float(sub["share_pct"].sum()), 2),
                "top_feature": str(sub.iloc[0]["feature"]),
                "top_feature_label_vn": str(sub.iloc[0]["label_vn"]),
                "top_feature_mean_abs_shap": round(float(sub.iloc[0]["mean_abs_shap"]), 6),
            }
        )
    hyp_summary.sort(key=lambda d: d["share_pct"], reverse=True)

    v2_sub = rank_df.loc[rank_df["is_feature_v2"]]
    v4_sub = rank_df.loc[~rank_df["is_feature_v2"]]
    feature_v2_summary = {
        "n_v2_features": int(len(v2_sub)),
        "v2_share_pct": round(float(v2_sub["share_pct"].sum()), 2),
        "n_v4_features": int(len(v4_sub)),
        "v4_share_pct": round(float(v4_sub["share_pct"].sum()), 2),
        "top_v2_features": [
            {
                "rank_overall": int(idx + 1),
                "feature": str(r["feature"]),
                "label_vn": str(r["label_vn"]),
                "mean_abs_shap": round(float(r["mean_abs_shap"]), 6),
                "share_pct": round(float(r["share_pct"]), 2),
            }
            for idx, r in v2_sub.head(5).iterrows()
        ],
    }

    wf_cases, wf_selection_meta = _select_waterfall_cases(
        fold_eval_raw=fold_eval_raw,
        fold_models=saved_models,
        fold_explainers=fold_explainers,
        feature_names=feature_columns,
        cat_cols=cat_cols_tuple,
        core_families=core_families,
    )
    wf_specs = (
        (
            "holiday",
            fig_dir / "shap_waterfall_holiday.png",
            "Giải thích dự báo cục bộ — Ngày nghỉ lễ & cầu lễ",
        ),
        (
            "promo",
            fig_dir / "shap_waterfall_promo.png",
            "Giải thích dự báo cục bộ — Đợt khuyến mãi mạnh",
        ),
        (
            "normal",
            fig_dir / "shap_waterfall_normal.png",
            "Giải thích dự báo cục bộ — Ngày bán hàng thông thường",
        ),
    )

    wf_metadata: dict[str, Any] = {}
    for key, out_p, title in wf_specs:
        case = wf_cases[key]
        meta_item = _plot_single_waterfall(
            shap_row=case["shap_row"],
            base_value=case["base_value"],
            raw_row=case["raw_row"],
            feature_names=feature_columns,
            cat_cols=cat_cols_set,
            split_name=case["split_name"],
            y_true=case["y_true"],
            y_pred=case["y_pred"],
            scenario_title=title,
            output_path=out_p,
        )
        meta_item["selection_criteria"] = wf_selection_meta[key]
        wf_metadata[key] = meta_item

    expected_figs = [
        summary_fig_path,
        fig_dir / "shap_waterfall_holiday.png",
        fig_dir / "shap_waterfall_promo.png",
        fig_dir / "shap_waterfall_normal.png",
    ]
    for fp in expected_figs:
        if not fp.is_file() or fp.stat().st_size <= 10_000:
            raise RuntimeError(f"Invalid or missing output figure: {fp}")

    h_map = {d["hypothesis"]: d["share_pct"] for d in hyp_summary}
    h2_sub = rank_df.loc[rank_df["hypothesis"] == "H2"]
    yearly_h2_share = float(
        h2_sub.loc[h2_sub["feature"].isin(YEARLY_H2_COLUMNS), "share_pct"].sum()
    )
    short_h2_share = float(h2_sub["share_pct"].sum()) - yearly_h2_share
    promo_share = float(
        rank_df.loc[rank_df["feature"].isin(PROMO_FEATURE_CANDIDATES), "share_pct"].sum()
    )
    hol_share = float(
        rank_df.loc[rank_df["feature"].isin(HOLIDAY_FLAG_CANDIDATES), "share_pct"].sum()
    )

    excluded_note = (
        f" Tập đặc trưng đang dùng ({model_selected_set}) không chứa nhóm {', '.join(excluded_hypotheses)}."
        if excluded_hypotheses
        else ""
    )
    da_stage2_linkage = {
        "DA-01_lags_and_seasonality": (
            f"Nhóm H2 chiếm {h_map.get('H2', 0.0):.2f}% tổng |SHAP| trên tập kiểm định, "
            f"trong đó các biến trễ và trượt ngắn hạn 16–43 ngày chiếm {short_h2_share:.2f}% "
            f"còn nhóm biến cùng kỳ năm trước (364/365 ngày) chiếm {yearly_h2_share:.2f}%."
        ),
        "DA-02_store_and_family_heterogeneity": (
            f"Nhóm H3 (ngành hàng, mã cửa hàng, địa bàn và phân hạng) chiếm {h_map.get('H3', 0.0):.2f}% tổng |SHAP|, "
            f"tập trung chủ yếu ở biến family ({float(rank_df.loc[rank_df['feature'] == 'family', 'share_pct'].sum()):.2f}%) "
            f"và store_nbr ({float(rank_df.loc[rank_df['feature'] == 'store_nbr', 'share_pct'].sum()):.2f}%).{excluded_note}"
        ),
        "DA-03_exogenous_promo_holiday_oil": (
            f"Nhóm H4 chiếm {h_map.get('H4', 0.0):.2f}% tổng |SHAP| (cụm biến khuyến mãi đóng góp {promo_share:.2f}%, "
            f"cụm cờ lễ và cầu lễ đóng góp {hol_share:.2f}% trong giai đoạn 29/06–30/07/2017); "
            f"nhóm H5 (giá dầu WTI trễ 16 & 28 ngày) chiếm {h_map.get('H5', 0.0):.2f}%."
        ),
    }

    total_sec = time.perf_counter() - t0
    payload: dict[str, Any] = {
        "task": "T032",
        "legacy_task_code": "DS-10",
        "milestone": champ_info["milestone"],
        "champion_model": champ_info["champion_model"],
        "selected_feature_set": model_selected_set,
        "feature_version": model_feature_version,
        "n_features": len(feature_columns),
        "champion_comparison": champ_info,
        "validation_only": True,
        "val_splits": list(VAL_SPLITS),
        "random_seed": seed,
        "total_sampled_rows": total_samples,
        "additivity_verified": True,
        "prediction_parquet_verified": True,
        "fold_stats": fold_stats,
        "feature_v2_contribution": feature_v2_summary,
        "hypothesis_ranking": hyp_summary,
        "excluded_hypotheses_by_occams_razor": excluded_hypotheses,
        "da_stage2_linkage": da_stage2_linkage,
        "feature_ranking": [
            {
                "rank": int(i + 1),
                "feature": str(r["feature"]),
                "label_vn": str(r["label_vn"]),
                "is_feature_v2": bool(r["is_feature_v2"]),
                "hypothesis": str(r["hypothesis"]),
                "mean_abs_shap": round(float(r["mean_abs_shap"]), 6),
                "share_pct": round(float(r["share_pct"]), 2),
            }
            for i, r in rank_df.iterrows()
        ],
        "waterfall_cases": wf_metadata,
        "figures": [str(p.relative_to(REPO_ROOT).as_posix()) for p in expected_figs],
        "runtime_seconds": round(total_sec, 3),
    }

    out_json = Path(summary_json_path)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    print("\n=== [T032] Top 12 Features by Mean |SHAP| (log1p scale) ===")
    print(
        rank_df[["feature", "label_vn", "is_feature_v2", "hypothesis", "mean_abs_shap", "share_pct"]]
        .head(12)
        .round({"mean_abs_shap": 4, "share_pct": 2})
        .to_string(index=False)
    )
    print("\n=== [T032] Contribution by Active DA-04 Hypothesis (H1–H5) ===")
    print(pd.DataFrame(hyp_summary).to_string(index=False))
    print(
        f"\n=== [T032] Feature v2 Share: {feature_v2_summary['v2_share_pct']:.2f}% "
        f"({feature_v2_summary['n_v2_features']} cols) vs v4 Base: "
        f"{feature_v2_summary['v4_share_pct']:.2f}% ({feature_v2_summary['n_v4_features']} cols) ==="
    )
    print("\n=== [T032] Selected 3 Waterfall Cases ===")
    for k, m in wf_metadata.items():
        print(
            f"  - {k:7s}: {m['split_name']} | {m['date']} ({m['day_of_week']}) | "
            f"store=#{m['store_nbr']} ({m['city']}) | {m['family']} | promo={m['onpromotion']} | "
            f"hol_flags={m['holiday_flags']} | y_true={m['y_true']:.1f} | y_pred={m['y_pred']:.1f} ({m['pct_error']:+.1f}%)"
        )
    print(f"\nSaved 4 figures to: {fig_dir}")
    print(f"Saved summary JSON: {out_json}")
    print(f"T032 completed in {total_sec:.2f}s (all checks PASSED).")
    return payload


if __name__ == "__main__":
    run_shap_explanation()
