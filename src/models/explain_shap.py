"""DS-10: Champion Model Explainability via TreeSHAP (Global Summary & 3 Local Waterfalls).

Owner: TV1 | Reviewer: TV3 (QA-18)
Aligned with `config/config.yaml`, `docs/feature_hypotheses.md` (H1-H7), and DS-07/DS-08:
  - Verifies `champion_model == "lightgbm"` via `select_champion_model()` comparing
    `data/artifacts/metrics/lightgbm.json` vs `data/artifacts/metrics/catboost.json`.
  - Uses ONLY Validation splits (`fold_1`, `fold_2`; never touches `local_test`).
  - Pairs each fold's validation data strictly with that fold's trained LightGBM model and
    `categories_map` from `data/artifacts/models/lightgbm_models.joblib` (0 leakage).
  - Draws a deterministic stratified sample (4,000 rows/fold = 8,000 rows total, `seed=42`)
    by `(family, onpromotion > 0)` and verifies exact TreeSHAP additivity (`atol=1e-4`).
  - Exports publication-grade figures (`dpi=300`) to `docs/figures/`:
      - `shap_summary.png` (Global Bar Top 15 by H1-H7 + Beeswarm Plot)
      - `shap_waterfall_holiday.png` (Local Waterfall — Holiday case)
      - `shap_waterfall_promo.png` (Local Waterfall — High-promotion case)
      - `shap_waterfall_normal.png` (Local Waterfall — Regular weekday case)
  - Saves machine-readable summary (feature rankings, H1-H7 shares, Waterfall metadata)
    to `data/artifacts/shap_summary.json` (kept outside `data/artifacts/metrics/` so DS-12
    `merge_metrics.py` remains untouched).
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
from src.features.features_full import (  # noqa: E402
    FULL_FEATURE_COLUMNS,
    build_full_features,
)
from src.models.model_catboost import select_champion_model  # noqa: E402
from src.models.model_lgbm import (  # noqa: E402
    DEFAULT_MODEL_PATH,
    FORBIDDEN_FEATURES,
    FULL_CATEGORICAL_FEATURES,
)
from src.models.validation import get_split_masks, load_config  # noqa: E402

DEFAULT_CONFIG_PATH = REPO_ROOT / "config" / "config.yaml"
DEFAULT_CORE_FAMILIES_PATH = REPO_ROOT / "config" / "core_families.json"
DEFAULT_DATASET_PATH = REPO_ROOT / "data" / "artifacts" / "ml_base_dataset.parquet"
DEFAULT_FIGURES_DIR = REPO_ROOT / "docs" / "figures"
DEFAULT_SHAP_SUMMARY_JSON = REPO_ROOT / "data" / "artifacts" / "shap_summary.json"

VAL_SPLITS: tuple[str, ...] = ("fold_1", "fold_2")
SAMPLES_PER_FOLD = 4000  # 8,000 total Validation rows (within 5,000-10,000 Guideline v4 range)
TOP_K_DISPLAY = 15

# Mapping of all 30 X_full features to the 7 DA-04 hypotheses (docs/feature_hypotheses.md)
HYPOTHESIS_GROUPS: dict[str, tuple[str, str, tuple[str, ...]]] = {
    "H1": (
        "H1: Lịch & Payday",
        "#1f77b4",
        ("year", "quarter", "month", "day", "day_of_week", "is_weekend", "is_payday_cycle"),
    ),
    "H2": (
        "H2: Độ trễ & Trượt",
        "#2ca02c",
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
        ),
    ),
    "H3": (
        "H3: Cửa hàng & Ngành",
        "#9467bd",
        ("store_nbr", "family", "city", "state", "store_type"),
    ),
    "H4": (
        "H4: Khuyến mãi & Lễ",
        "#d62728",
        ("onpromotion", "is_holiday_off", "is_work_day", "is_event"),
    ),
    "H5": (
        "H5: Giá dầu trễ",
        "#ff7f0e",
        ("oil_lag16", "oil_lag28"),
    ),
    "H6": (
        "H6: Cụm K-Means",
        "#17becf",
        ("ml_cluster_id",),
    ),
    "H7": (
        "H7: Bất thường 28d",
        "#8c564b",
        ("anomaly_cnt_28d",),
    ),
}

FEATURE_TO_HYPOTHESIS: dict[str, str] = {
    feat: hid for hid, (_, _, feats) in HYPOTHESIS_GROUPS.items() for feat in feats
}

# Friendly Vietnamese labels for cleaner chart presentation while keeping exact column names
FEATURE_LABELS: dict[str, str] = {
    "sales_roll_mean_7": "sales_roll_mean_7 (TB trượt 7d)",
    "sales_roll_mean_14": "sales_roll_mean_14 (TB trượt 14d)",
    "sales_roll_mean_28": "sales_roll_mean_28 (TB trượt 28d)",
    "sales_roll_std_7": "sales_roll_std_7 (ĐLC trượt 7d)",
    "sales_roll_std_14": "sales_roll_std_14 (ĐLC trượt 14d)",
    "sales_roll_std_28": "sales_roll_std_28 (ĐLC trượt 28d)",
    "sales_lag_16": "sales_lag_16 (Trễ 16d)",
    "sales_lag_21": "sales_lag_21 (Trễ 21d · 3 tuần)",
    "sales_lag_28": "sales_lag_28 (Trễ 28d · 4 tuần)",
    "sales_lag_35": "sales_lag_35 (Trễ 35d · 5 tuần)",
    "onpromotion": "onpromotion (SL khuyến mãi)",
    "day_of_week": "day_of_week (Thứ trong tuần)",
    "is_weekend": "is_weekend (Cuối tuần)",
    "is_payday_cycle": "is_payday_cycle (Chu kỳ lương)",
    "is_holiday_off": "is_holiday_off (Ngày nghỉ lễ)",
    "is_work_day": "is_work_day (Ngày làm bù)",
    "is_event": "is_event (Sự kiện biết trước)",
    "oil_lag16": "oil_lag16 (Giá dầu trễ 16d)",
    "oil_lag28": "oil_lag28 (Giá dầu trễ 28d)",
    "store_nbr": "store_nbr (Mã cửa hàng)",
    "family": "family (Ngành hàng)",
    "city": "city (Thành phố)",
    "state": "state (Bang/Tỉnh)",
    "store_type": "store_type (Loại cửa hàng)",
    "ml_cluster_id": "ml_cluster_id (Cụm K-Means)",
    "anomaly_cnt_28d": "anomaly_cnt_28d (Bất thường 28d)",
    "year": "year (Năm)",
    "quarter": "quarter (Quý)",
    "month": "month (Tháng)",
    "day": "day (Ngày trong tháng)",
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


def _configure_matplotlib() -> None:
    """Apply consistent high-DPI Vietnamese-safe typography across all DS-10 figures."""
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "axes.edgecolor": "#444444",
            "axes.linewidth": 0.8,
            "axes.titlesize": 12.5,
            "axes.labelsize": 10.5,
            "xtick.labelsize": 9.5,
            "ytick.labelsize": 9.5,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
            "savefig.dpi": 300,
        }
    )


def _apply_categories(
    df_feat: pd.DataFrame,
    categories_map: dict[str, list[Any]],
    cat_cols: tuple[str, ...] = FULL_CATEGORICAL_FEATURES,
) -> pd.DataFrame:
    """Encode categorical columns using the exact per-fold categories_map learned at training."""
    out = df_feat.copy()
    for col in cat_cols:
        dtype = pd.CategoricalDtype(categories=categories_map[col], ordered=False)
        out[col] = out[col].astype(dtype)
    return out


def _stratified_sample_indices(
    eval_df: pd.DataFrame,
    n_samples: int,
    seed: int,
) -> np.ndarray:
    """Deterministically sample rows stratified by (family, onpromotion > 0)."""
    assert 0 < n_samples <= len(eval_df), f"Invalid sample size {n_samples} for {len(eval_df)} rows"
    rng = np.random.default_rng(seed)
    strata = eval_df["family"].astype(str) + "__" + (eval_df["onpromotion"] > 0).astype(int).astype(str)
    counts = strata.value_counts().sort_index()
    raw_alloc = counts / counts.sum() * n_samples
    alloc = np.floor(raw_alloc).astype(int)
    # Guarantee at least 1 row per non-empty stratum before distributing remainder.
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
    assert len(idx) == n_samples and len(np.unique(idx)) == n_samples
    return idx


def _compute_tree_shap(
    model: Any,
    x_encoded: pd.DataFrame,
) -> tuple[np.ndarray, float, np.ndarray]:
    """Compute exact TreeSHAP values and assert mathematical additivity against model.predict."""
    explainer = shap.TreeExplainer(model)
    shap_values = np.asarray(explainer.shap_values(x_encoded, check_additivity=True), dtype=np.float64)
    ev = explainer.expected_value
    base_value = float(np.asarray(ev).reshape(-1)[0])
    preds_log = np.asarray(model.predict(x_encoded), dtype=np.float64)

    assert shap_values.shape == x_encoded.shape, (
        f"SHAP shape {shap_values.shape} != X shape {x_encoded.shape}"
    )
    assert np.isfinite(shap_values).all(), "Non-finite values found in TreeSHAP output!"
    reconstructed = base_value + shap_values.sum(axis=1)
    max_err = float(np.max(np.abs(reconstructed - preds_log)))
    assert np.allclose(reconstructed, preds_log, atol=1e-4), (
        f"SHAP additivity failed! max|E[f(X)] + sum(SHAP) - pred| = {max_err:.6e}"
    )
    return shap_values, base_value, preds_log


def _format_display_value(col: str, val: Any) -> str:
    """Format a single feature value cleanly for Waterfall plot y-axis readability."""
    if pd.isna(val):
        return "NaN"
    if col in FULL_CATEGORICAL_FEATURES:
        return str(val)
    if col == "day_of_week":
        return f"{int(val)} ({DOW_VN.get(int(val), '')})"
    if col in {"is_weekend", "is_payday_cycle", "is_holiday_off", "is_work_day", "is_event"}:
        return "1 (Có)" if int(val) == 1 else "0 (Không)"
    if col == "year":
        return str(int(round(float(val))))
    if col in {"quarter", "month", "day", "onpromotion", "anomaly_cnt_28d"}:
        return f"{int(round(float(val))):,}"
    num = float(val)
    if abs(num) >= 100:
        return f"{num:,.1f}"
    return f"{num:,.2f}"


def _plot_summary(
    shap_all: np.ndarray,
    x_raw_all: pd.DataFrame,
    feature_names: list[str],
    output_path: Path,
    n_samples: int,
) -> pd.DataFrame:
    """Generate 2-panel Global Importance (H1-H7 colored Bar) + Beeswarm plot."""
    mean_abs = np.mean(np.abs(shap_all), axis=0)
    total_abs = float(mean_abs.sum())
    rank_df = (
        pd.DataFrame(
            {
                "feature": feature_names,
                "hypothesis": [FEATURE_TO_HYPOTHESIS[f] for f in feature_names],
                "mean_abs_shap": mean_abs,
                "share_pct": (mean_abs / total_abs) * 100.0,
            }
        )
        .sort_values("mean_abs_shap", ascending=False)
        .reset_index(drop=True)
    )

    top_df = rank_df.head(TOP_K_DISPLAY).copy()
    top_idx = [feature_names.index(f) for f in top_df["feature"]]
    top_labels = [FEATURE_LABELS.get(f, f) for f in top_df["feature"]]

    # Build numeric-only display matrix for beeswarm (nominal categoricals -> NaN -> neutral grey)
    bee_data = np.full((len(x_raw_all), TOP_K_DISPLAY), np.nan, dtype=np.float64)
    for j, col in enumerate(top_df["feature"]):
        if col not in FULL_CATEGORICAL_FEATURES:
            bee_data[:, j] = pd.to_numeric(x_raw_all[col], errors="coerce").to_numpy(dtype=np.float64)

    bee_exp = shap.Explanation(
        values=shap_all[:, top_idx],
        data=bee_data,
        feature_names=top_labels,
    )

    fig, (ax_bar, ax_bee) = plt.subplots(
        1,
        2,
        figsize=(16.5, 8.2),
        gridspec_kw={"width_ratios": [1.02, 1.18], "wspace": 0.14},
    )

    # Left panel: horizontal bar chart colored by H1-H7 hypothesis
    y_pos = np.arange(TOP_K_DISPLAY)[::-1]
    colors = [HYPOTHESIS_GROUPS[h][1] for h in top_df["hypothesis"]]
    bars = ax_bar.barh(
        y_pos,
        top_df["mean_abs_shap"].to_numpy(),
        color=colors,
        height=0.72,
        edgecolor="white",
        linewidth=0.6,
        alpha=0.92,
    )
    ax_bar.set_yticks(y_pos)
    ax_bar.set_yticklabels(top_labels, fontsize=9.8)
    ax_bar.set_ylim(-0.6, TOP_K_DISPLAY - 0.4)
    max_val = float(top_df["mean_abs_shap"].max())
    ax_bar.set_xlim(0, max_val * 1.32)
    ax_bar.grid(axis="x", linestyle="--", alpha=0.35)
    ax_bar.spines["top"].set_visible(False)
    ax_bar.spines["right"].set_visible(False)
    ax_bar.set_xlabel("Mean |SHAP value| trên log1p(sales)")
    ax_bar.set_title("A. Mức độ quan trọng toàn cục (Top 15 theo nhóm H1–H7)", pad=10, fontweight="bold")

    for bar, (_, row) in zip(bars, top_df.iterrows()):
        w = bar.get_width()
        ax_bar.text(
            w + max_val * 0.015,
            bar.get_y() + bar.get_height() / 2.0,
            f"{row['mean_abs_shap']:.3f} ({row['share_pct']:.1f}%)",
            va="center",
            ha="left",
            fontsize=8.8,
            color="#222222",
            fontweight="bold",
        )

    present_h = list(dict.fromkeys(top_df["hypothesis"].tolist()))
    legend_handles = [
        Patch(facecolor=HYPOTHESIS_GROUPS[h][1], label=HYPOTHESIS_GROUPS[h][0])
        for h in sorted(present_h)
    ]
    ax_bar.legend(
        handles=legend_handles,
        loc="lower right",
        frameon=True,
        framealpha=0.95,
        edgecolor="#cccccc",
        fontsize=8.8,
        title="Nhóm giả thuyết DA-04",
        title_fontsize=9.0,
    )

    # Right panel: SHAP Beeswarm aligned to the exact same Top 15 order
    plt.sca(ax_bee)
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="All-NaN slice encountered", category=RuntimeWarning)
        shap.plots.beeswarm(
            bee_exp,
            max_display=TOP_K_DISPLAY,
            order=np.arange(TOP_K_DISPLAY),
            ax=ax_bee,
            show=False,
            plot_size=None,
            color_bar=True,
            color_bar_label="Giá trị đặc trưng (Thấp → Cao; Xám = Phân loại)",
            s=10,
            alpha=0.65,
            group_remaining_features=False,
        )
    ax_bee.set_yticklabels([])
    ax_bee.set_ylabel("")
    ax_bee.set_ylim(-0.6, TOP_K_DISPLAY - 0.4)
    ax_bee.grid(axis="x", linestyle="--", alpha=0.35)
    ax_bee.set_xlabel("SHAP value — Tác động lên dự báo log1p(sales)")
    ax_bee.set_title("B. Phân phối & chiều tác động (Beeswarm Plot)", pad=10, fontweight="bold")

    fig.suptitle(
        f"DS-10 · TreeSHAP Toàn cục — Mô hình Vô địch LightGBM (X_full, n = {n_samples:,} dòng Validation: fold_1 + fold_2)",
        fontsize=14,
        fontweight="bold",
        y=0.98,
    )
    fig.text(
        0.5,
        0.01,
        "Ghi chú: Đơn vị SHAP là log1p(sales) (ví dụ +0.5 ≈ tăng ~65% lượng bán kỳ vọng). "
        "Mẫu phân tầng theo (family, onpromotion > 0), seed=42; mỗi fold dùng đúng mô hình của fold đó (0 rò rỉ).",
        ha="center",
        fontsize=9.0,
        color="#444444",
        style="italic",
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.subplots_adjust(left=0.22, right=0.95, top=0.90, bottom=0.09, wspace=0.12)
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return rank_df


def _plot_single_waterfall(
    shap_row: np.ndarray,
    base_value: float,
    raw_row: pd.Series,
    split_name: str,
    y_true: float,
    y_pred: float,
    scenario_title: str,
    scenario_subtitle: str,
    output_path: Path,
    max_display: int = 12,
) -> dict[str, Any]:
    """Render one publication-grade Waterfall plot with original-scale prediction callout."""
    display_names = [FEATURE_LABELS.get(c, c) for c in FULL_FEATURE_COLUMNS]
    display_vals = np.array(
        [_format_display_value(c, raw_row[c]) for c in FULL_FEATURE_COLUMNS],
        dtype=object,
    )
    exp = shap.Explanation(
        values=shap_row,
        base_values=base_value,
        data=display_vals,
        feature_names=display_names,
    )

    fig = plt.figure(figsize=(12.2, 7.8))
    shap.plots.waterfall(exp, max_display=max_display, show=False)
    fig = plt.gcf()
    fig.set_size_inches(12.2, 7.8)
    # shap.plots.waterfall creates twin top axes; target primary bottom axis (axes[0]) for xlabel/ticks.
    ax_main = fig.axes[0]
    for a in fig.axes:
        a.set_title("")

    # Localize "N other features" label cleanly to Vietnamese
    ytick_labels = [t.get_text() for t in ax_main.get_yticklabels()]
    localized = [
        re.sub(r"(\d+)\s+other features", r"\1 đặc trưng khác", lbl)
        for lbl in ytick_labels
    ]
    ax_main.set_yticklabels(localized)

    f_x = float(base_value + shap_row.sum())
    err_pct = ((y_pred - y_true) / max(y_true, 1.0)) * 100.0
    if abs(err_pct) < 0.05:
        err_pct = 0.0
    date_str = pd.Timestamp(raw_row["date"]).strftime("%Y-%m-%d")
    dow_str = DOW_VN.get(int(raw_row["day_of_week"]), "")

    ax_main.set_xlabel(
        "Đóng góp SHAP lên dự báo log1p(sales)  [f(x) = E[f(X)] + Σ SHAP]",
        fontsize=10.2,
        labelpad=22,
    )
    ax_main.grid(axis="x", linestyle="--", alpha=0.28)

    fig.suptitle(scenario_title, fontsize=13.5, fontweight="bold", y=0.985)
    fig.text(0.5, 0.935, scenario_subtitle, ha="center", fontsize=10.0, color="#333333")

    info_text = (
        f"Split: {split_name}  |  Ngày: {date_str} ({dow_str})  |  Cửa hàng #{int(raw_row['store_nbr'])} "
        f"({raw_row['city']}, Loại {raw_row['store_type']}, Cụm {int(raw_row['ml_cluster_id'])})  |  "
        f"Ngành: {raw_row['family']}\n"
        f"Đầu ra mô hình: f(x) = {f_x:.3f} (log1p)  →  Dự báo y_pred = {y_pred:,.1f}  |  "
        f"Thực tế y_true = {y_true:,.1f}  |  Chênh lệch: {err_pct:+.1f}%"
    )
    fig.text(
        0.5,
        0.015,
        info_text,
        ha="center",
        va="bottom",
        fontsize=9.2,
        color="#1a1a1a",
        bbox=dict(boxstyle="round,pad=0.45", facecolor="#f4f7fb", edgecolor="#4a7ab5", linewidth=1.0),
    )

    fig.subplots_adjust(left=0.33, right=0.95, top=0.84, bottom=0.20)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)

    order = np.argsort(np.abs(shap_row))[::-1][:8]
    return {
        "split_name": split_name,
        "date": date_str,
        "day_of_week": dow_str,
        "store_nbr": int(raw_row["store_nbr"]),
        "city": str(raw_row["city"]),
        "store_type": str(raw_row["store_type"]),
        "ml_cluster_id": int(raw_row["ml_cluster_id"]),
        "family": str(raw_row["family"]),
        "onpromotion": int(raw_row["onpromotion"]),
        "is_holiday_off": int(raw_row["is_holiday_off"]),
        "is_weekend": int(raw_row["is_weekend"]),
        "is_payday_cycle": int(raw_row["is_payday_cycle"]),
        "y_true": round(float(y_true), 4),
        "y_pred": round(float(y_pred), 4),
        "base_value_log1p": round(float(base_value), 6),
        "f_x_log1p": round(f_x, 6),
        "pct_error": round(float(err_pct), 2),
        "figure": str(output_path.relative_to(REPO_ROOT).as_posix()),
        "top_contributors": [
            {
                "feature": FULL_FEATURE_COLUMNS[i],
                "value": _format_display_value(FULL_FEATURE_COLUMNS[i], raw_row[FULL_FEATURE_COLUMNS[i]]),
                "shap_value": round(float(shap_row[i]), 6),
            }
            for i in order
        ],
    }


def _select_waterfall_cases(
    fold_eval_raw: dict[str, pd.DataFrame],
    fold_models: dict[str, dict[str, Any]],
    core_families: set[str],
) -> dict[str, dict[str, Any]]:
    """Deterministically select 3 clean, interpretable Top-10 Validation cases (holiday, promo, normal)."""
    holiday_idx_pos = FULL_FEATURE_COLUMNS.index("is_holiday_off")
    promo_idx_pos = FULL_FEATURE_COLUMNS.index("onpromotion")

    def _score_candidates(
        split_name: str,
        mask_fn: Any,
        max_candidates: int = 400,
    ) -> list[dict[str, Any]]:
        raw_df = fold_eval_raw[split_name]
        m_info = fold_models[split_name]
        base_mask = (
            raw_df["family"].isin(core_families)
            & (raw_df["sales"] >= 30.0)
            & mask_fn(raw_df)
        )
        cand = raw_df.loc[base_mask].copy()
        if cand.empty:
            return []

        x_enc = _apply_categories(cand[FULL_FEATURE_COLUMNS], m_info["categories_map"])
        pred_log = np.asarray(m_info["model"].predict(x_enc), dtype=np.float64)
        y_true = cand["sales"].to_numpy(dtype=np.float64)
        y_pred = np.clip(np.expm1(pred_log), 0.0, None)
        abs_log_err = np.abs(pred_log - np.log1p(y_true))

        # Keep accurate predictions first so the explanation reflects a well-fitted case
        accurate_mask = abs_log_err <= 0.20
        if accurate_mask.sum() >= 5:
            cand = cand.loc[accurate_mask].copy()
            x_enc = x_enc.loc[accurate_mask].copy()
            y_true = y_true[accurate_mask]
            y_pred = y_pred[accurate_mask]
            abs_log_err = abs_log_err[accurate_mask]

        if len(cand) > max_candidates:
            keep = np.argsort(abs_log_err)[:max_candidates]
            cand = cand.iloc[keep].copy()
            x_enc = x_enc.iloc[keep].copy()
            y_true = y_true[keep]
            y_pred = y_pred[keep]
            abs_log_err = abs_log_err[keep]

        sv, base_val, _ = _compute_tree_shap(m_info["model"], x_enc)
        records: list[dict[str, Any]] = []
        for i in range(len(cand)):
            records.append(
                {
                    "split_name": split_name,
                    "raw_row": cand.iloc[i],
                    "shap_row": sv[i],
                    "base_value": base_val,
                    "y_true": float(y_true[i]),
                    "y_pred": float(y_pred[i]),
                    "abs_log_err": float(abs_log_err[i]),
                }
            )
        return records

    # Case 1: Pure Holiday (is_holiday_off == 1 with zero overlapping flags)
    # Isolates the true holiday effect without promo/weekend/event confounding.
    holiday_pool: list[dict[str, Any]] = []
    for sp in VAL_SPLITS:
        holiday_pool.extend(
            _score_candidates(
                sp,
                lambda d: (d["is_holiday_off"] == 1)
                & (d["onpromotion"] == 0)
                & (d["is_event"] == 0)
                & (d["is_work_day"] == 0)
                & (d["is_weekend"] == 0)
                & (d["is_payday_cycle"] == 0),
            )
        )
    if not holiday_pool:
        for sp in VAL_SPLITS:
            holiday_pool.extend(
                _score_candidates(
                    sp,
                    lambda d: (d["is_holiday_off"] == 1)
                    & (d["is_event"] == 0)
                    & (d["is_work_day"] == 0),
                )
            )
    assert holiday_pool, "No valid holiday candidates found in Validation splits!"
    holiday_case = max(
        holiday_pool,
        key=lambda r: (abs(float(r["shap_row"][holiday_idx_pos])), -r["abs_log_err"]),
    )

    # Case 2: Strong Promotion (onpromotion >= 15, non-holiday) — prioritize strongest positive promo lift
    promo_pool: list[dict[str, Any]] = []
    for sp in VAL_SPLITS:
        promo_pool.extend(
            _score_candidates(
                sp,
                lambda d: (d["is_holiday_off"] == 0)
                & (d["is_event"] == 0)
                & (d["onpromotion"] >= 15),
                max_candidates=250,
            )
        )
    assert promo_pool, "No valid strong-promotion candidates found in Validation splits!"
    promo_case = max(
        promo_pool,
        key=lambda r: (float(r["shap_row"][promo_idx_pos]), -r["abs_log_err"]),
    )

    # Case 3: Regular Weekday (no holiday, no event, no workday, no weekend, no payday, no promo)
    normal_pool: list[dict[str, Any]] = []
    for sp in VAL_SPLITS:
        normal_pool.extend(
            _score_candidates(
                sp,
                lambda d: (d["is_holiday_off"] == 0)
                & (d["is_event"] == 0)
                & (d["is_work_day"] == 0)
                & (d["is_weekend"] == 0)
                & (d["is_payday_cycle"] == 0)
                & (d["onpromotion"] == 0)
                & (d["sales"] >= 150.0)
                & (d["sales"] <= 2500.0),
                max_candidates=200,
            )
        )
    assert normal_pool, "No valid regular-weekday candidates found in Validation splits!"
    # Pick cleanest accurate weekday case from a distinct family vs both holiday & promo cases
    used_fams = {str(holiday_case["raw_row"]["family"]), str(promo_case["raw_row"]["family"])}
    diff_fam = [r for r in normal_pool if str(r["raw_row"]["family"]) not in used_fams]
    normal_case = min(diff_fam or normal_pool, key=lambda r: r["abs_log_err"])

    return {
        "holiday": holiday_case,
        "promo": promo_case,
        "normal": normal_case,
    }


def run_shap_explanation(
    config_path: str | Path = DEFAULT_CONFIG_PATH,
    core_families_path: str | Path = DEFAULT_CORE_FAMILIES_PATH,
    dataset_path: str | Path = DEFAULT_DATASET_PATH,
    model_path: str | Path = DEFAULT_MODEL_PATH,
    figures_dir: str | Path = DEFAULT_FIGURES_DIR,
    summary_json_path: str | Path = DEFAULT_SHAP_SUMMARY_JSON,
    samples_per_fold: int = SAMPLES_PER_FOLD,
) -> dict[str, Any]:
    """Run DS-10 TreeSHAP on Champion LightGBM across Validation folds and save 4 figures."""
    t0 = time.perf_counter()
    _configure_matplotlib()

    assert FORBIDDEN_FEATURES.isdisjoint(FULL_FEATURE_COLUMNS), (
        "Forbidden/leakage column found in FULL_FEATURE_COLUMNS!"
    )
    assert len(FULL_FEATURE_COLUMNS) == 30, (
        f"Expected 30 features in X_full, got {len(FULL_FEATURE_COLUMNS)}"
    )
    assert set(FULL_FEATURE_COLUMNS) == set(FEATURE_TO_HYPOTHESIS.keys()), (
        "HYPOTHESIS_GROUPS does not cover all 30 FULL_FEATURE_COLUMNS!"
    )

    champ_res = select_champion_model()
    assert champ_res is not None, (
        "Both data/artifacts/metrics/lightgbm.json and catboost.json are required to verify champion!"
    )
    assert champ_res["champion_model"] == "lightgbm", (
        f"Expected champion_model='lightgbm' for saved joblib models, got '{champ_res['champion_model']}'"
    )
    print(
        f"[DS-10 Champion Verified] champion_model={champ_res['champion_model']} "
        f"(LGBM val_mean_rmsle={champ_res['lightgbm']['val_mean_rmsle']:.4f} vs "
        f"CatBoost={champ_res['catboost']['val_mean_rmsle']:.4f}; {champ_res['reason']})"
    )

    cfg = load_config(config_path)
    seed = int(cfg["project"]["random_seed"])
    core_families = set(json.loads(Path(core_families_path).read_text(encoding="utf-8"))["core_families"])

    saved_models: dict[str, dict[str, Any]] = joblib.load(model_path)
    for sp in VAL_SPLITS:
        assert sp in saved_models, f"Missing split '{sp}' in {model_path}"
        assert list(saved_models[sp]["feature_columns"]) == list(FULL_FEATURE_COLUMNS), (
            f"Feature column mismatch in saved model for '{sp}'"
        )

    raw_df = pd.read_parquet(dataset_path)
    raw_df["date"] = pd.to_datetime(raw_df["date"]).astype("datetime64[ns]")
    shared_base = build_base_features(raw_df, cfg)

    fold_eval_raw: dict[str, pd.DataFrame] = {}
    shap_chunks: list[np.ndarray] = []
    x_raw_chunks: list[pd.DataFrame] = []
    fold_stats: dict[str, dict[str, Any]] = {}

    for idx_sp, sp in enumerate(VAL_SPLITS):
        full_df = build_full_features(raw_df, cfg, split_name=sp, base_df=shared_base)
        _, eval_mask = get_split_masks(pd.to_datetime(full_df["date"]), cfg, sp)
        eval_df = full_df.loc[eval_mask].reset_index(drop=True)
        assert len(eval_df) == int(cfg["forecast"]["horizon"]) * 54 * 33
        assert int(eval_df[FULL_FEATURE_COLUMNS].isna().sum().sum()) == 0
        fold_eval_raw[sp] = eval_df

        sample_idx = _stratified_sample_indices(eval_df, n_samples=samples_per_fold, seed=seed + idx_sp)
        sample_df = eval_df.iloc[sample_idx].reset_index(drop=True)
        x_enc = _apply_categories(sample_df[FULL_FEATURE_COLUMNS], saved_models[sp]["categories_map"])

        t_sp = time.perf_counter()
        sv, base_val, preds_log = _compute_tree_shap(saved_models[sp]["model"], x_enc)
        sp_sec = time.perf_counter() - t_sp

        shap_chunks.append(sv)
        x_raw_chunks.append(sample_df[FULL_FEATURE_COLUMNS])
        fold_stats[sp] = {
            "n_val_rows": int(len(eval_df)),
            "n_sampled": int(len(sample_df)),
            "expected_value_log1p": round(base_val, 6),
            "mean_pred_log1p": round(float(preds_log.mean()), 6),
            "shap_seconds": round(sp_sec, 3),
        }
        print(
            f"[{sp}] sampled={len(sample_df):,}/{len(eval_df):,} | "
            f"E[f(X)]={base_val:.4f} | additivity=PASS | time={sp_sec:.2f}s"
        )

    shap_all = np.vstack(shap_chunks)
    x_raw_all = pd.concat(x_raw_chunks, ignore_index=True)
    total_samples = len(x_raw_all)
    assert 5000 <= total_samples <= 10000, (
        f"Total Validation SHAP sample ({total_samples}) outside Guideline v4 [5000, 10000]!"
    )

    fig_dir = Path(figures_dir)
    summary_fig_path = fig_dir / "shap_summary.png"
    rank_df = _plot_summary(
        shap_all=shap_all,
        x_raw_all=x_raw_all,
        feature_names=list(FULL_FEATURE_COLUMNS),
        output_path=summary_fig_path,
        n_samples=total_samples,
    )

    # Aggregate mean |SHAP| share by DA-04 hypotheses (H1-H7)
    hyp_summary: list[dict[str, Any]] = []
    for hid, (hlabel, _, hfeats) in HYPOTHESIS_GROUPS.items():
        sub = rank_df.loc[rank_df["hypothesis"] == hid]
        hyp_summary.append(
            {
                "hypothesis": hid,
                "label": hlabel,
                "n_features": len(hfeats),
                "sum_mean_abs_shap": round(float(sub["mean_abs_shap"].sum()), 6),
                "share_pct": round(float(sub["share_pct"].sum()), 2),
                "top_feature": str(sub.iloc[0]["feature"]),
                "top_feature_mean_abs_shap": round(float(sub.iloc[0]["mean_abs_shap"]), 6),
            }
        )
    hyp_summary.sort(key=lambda d: d["share_pct"], reverse=True)

    # Select & render 3 Local Waterfall Plots (holiday, promo, normal)
    wf_cases = _select_waterfall_cases(fold_eval_raw, saved_models, core_families)
    wf_specs = (
        (
            "holiday",
            fig_dir / "shap_waterfall_holiday.png",
            "DS-10 · SHAP Waterfall #1 — Ca Thuần Ngày lễ (is_holiday_off = 1, không khuyến mãi)",
            "Giải thích cục bộ tác động thuần của ngày nghỉ lễ (0 cờ trùng) cùng lịch sử bán lên dự báo log1p(sales)",
        ),
        (
            "promo",
            fig_dir / "shap_waterfall_promo.png",
            "DS-10 · SHAP Waterfall #2 — Ca Khuyến mãi mạnh (onpromotion cao)",
            "Giải thích cục bộ lực đẩy của khuyến mãi kết hợp đặc thù ngành hàng & độ trễ lên dự báo log1p(sales)",
        ),
        (
            "normal",
            fig_dir / "shap_waterfall_normal.png",
            "DS-10 · SHAP Waterfall #3 — Ca Ngày thường (Không lễ, không khuyến mãi)",
            "Giải thích cục bộ trạng thái nền do chuỗi lag/rolling và quy mô cửa hàng–ngành hàng chi phối",
        ),
    )

    wf_metadata: dict[str, Any] = {}
    for key, out_p, title, subtitle in wf_specs:
        case = wf_cases[key]
        wf_metadata[key] = _plot_single_waterfall(
            shap_row=case["shap_row"],
            base_value=case["base_value"],
            raw_row=case["raw_row"],
            split_name=case["split_name"],
            y_true=case["y_true"],
            y_pred=case["y_pred"],
            scenario_title=title,
            scenario_subtitle=subtitle,
            output_path=out_p,
        )

    # Verify all 4 PNG outputs exist and are non-empty
    expected_figs = [
        summary_fig_path,
        fig_dir / "shap_waterfall_holiday.png",
        fig_dir / "shap_waterfall_promo.png",
        fig_dir / "shap_waterfall_normal.png",
    ]
    for fp in expected_figs:
        assert fp.is_file() and fp.stat().st_size > 10_000, f"Invalid or missing figure: {fp}"

    total_sec = time.perf_counter() - t0
    payload: dict[str, Any] = {
        "task": "DS-10",
        "champion_model": champ_res["champion_model"],
        "champion_comparison": champ_res,
        "validation_only": True,
        "val_splits": list(VAL_SPLITS),
        "random_seed": seed,
        "total_sampled_rows": total_samples,
        "fold_stats": fold_stats,
        "hypothesis_ranking": hyp_summary,
        "feature_ranking": [
            {
                "rank": int(i + 1),
                "feature": str(r["feature"]),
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
    out_json.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n=== [DS-10] Top 10 Features by Mean |SHAP| (log1p scale) ===")
    print(
        rank_df.head(10)
        .round({"mean_abs_shap": 4, "share_pct": 2})
        .to_string(index=False)
    )
    print("\n=== [DS-10] Contribution by DA-04 Hypothesis (H1-H7) ===")
    print(pd.DataFrame(hyp_summary).to_string(index=False))
    print("\n=== [DS-10] Selected 3 Waterfall Cases ===")
    for k, m in wf_metadata.items():
        print(
            f"  - {k:7s}: {m['split_name']} | {m['date']} ({m['day_of_week']}) | "
            f"store={m['store_nbr']} | {m['family']} | promo={m['onpromotion']} | "
            f"holiday={m['is_holiday_off']} | y_true={m['y_true']:.1f} | y_pred={m['y_pred']:.1f} ({m['pct_error']:+.1f}%)"
        )
    print(f"\nSaved 4 figures to: {fig_dir}")
    print(f"Saved summary JSON: {out_json}")
    print(f"DS-10 completed in {total_sec:.2f}s (all assertions PASSED).")
    return payload


if __name__ == "__main__":
    run_shap_explanation()
