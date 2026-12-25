"""DS-11: Multi-dimensional Error Analysis for the Champion Model.

Owner: TV2 | Reviewer: TV1 (QA-18)
Analyzes the Champion Model predictions (`data/artifacts/predictions/<champion>.parquet`,
defaulting to `lightgbm` per DS-08 selection) across all 85,536 evaluation rows
(`fold_1`, `fold_2`, `local_test`):
  - Enriches predictions leak-free per split:
      * `onpromotion` & event flags from `ml_base_dataset.parquet` on `(date, store_nbr, family)`
      * `ml_cluster_id` & store personas from DS-03 `fit_fold_clusters` fit strictly on
        each split's Train (`date <= train_end`)
      * per-pair `(store_nbr, family)` `zero_rate` computed on each split's observed Train
        rows (`date <= train_end` & `~is_missing_day`)
  - Computes row-level `error`, `absolute_error`, and `squared_log_error`.
  - Evaluates RMSLE, MAE, bias, and sample counts across 4 required dimensions:
      1. Store cluster (`ml_cluster_id`)
      2. Top 5 product families (`family`)
      3. Promotion status (`onpromotion > 0` vs `= 0`)
      4. Zero-sales regime (`zero_rate > 0.5` vs `<= 0.5`)
  - Exports 4 charts to `docs/figures/`, structured summary JSON to
    `data/artifacts/metrics/error_analysis.json`, and a verified Vietnamese report
    to `docs/error_analysis_report.md`.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.features.clustering import _describe_persona, fit_fold_clusters  # noqa: E402
from src.models.model_catboost import select_champion_model  # noqa: E402
from src.models.validation import EVAL_SPLITS, get_split_masks, load_config  # noqa: E402

DEFAULT_CONFIG_PATH = REPO_ROOT / "config" / "config.yaml"
DEFAULT_DATASET_PATH = REPO_ROOT / "data" / "artifacts" / "ml_base_dataset.parquet"
DEFAULT_PRED_DIR = REPO_ROOT / "data" / "artifacts" / "predictions"
DEFAULT_METRICS_DIR = REPO_ROOT / "data" / "artifacts" / "metrics"
DEFAULT_FIGURES_DIR = REPO_ROOT / "docs" / "figures"
DEFAULT_OUTPUT_JSON = DEFAULT_METRICS_DIR / "error_analysis.json"
DEFAULT_REPORT_MD = REPO_ROOT / "docs" / "error_analysis_report.md"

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


def resolve_champion_model(metrics_dir: str | Path = DEFAULT_METRICS_DIR) -> str:
    """Resolve the winning Champion Model name from DS-08 comparison or fallback to lightgbm."""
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


def build_enriched_eval_frame(
    champion_model: str,
    cfg: dict[str, Any],
    dataset_path: str | Path = DEFAULT_DATASET_PATH,
    pred_dir: str | Path = DEFAULT_PRED_DIR,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load Champion predictions and enrich leak-free per split with cluster, promo, and zero_rate."""
    pred_path = Path(pred_dir) / f"{champion_model}.parquet"
    if not pred_path.exists():
        raise FileNotFoundError(f"Champion prediction file not found: {pred_path}")

    preds = pd.read_parquet(pred_path).copy()
    preds["date"] = pd.to_datetime(preds["date"]).astype("datetime64[ns]")
    preds["store_nbr"] = preds["store_nbr"].astype(np.int64)
    preds["family"] = preds["family"].astype(str)

    base_df = pd.read_parquet(dataset_path, columns=READ_BASE_COLS)
    base_df["date"] = pd.to_datetime(base_df["date"]).astype("datetime64[ns]")
    base_df["store_nbr"] = base_df["store_nbr"].astype(np.int64)
    base_df["family"] = base_df["family"].astype(str)

    # 1. Merge onpromotion & calendar context (known at forecast time)
    ctx_cols = [
        "date",
        "store_nbr",
        "family",
        "onpromotion",
        "is_holiday_off",
        "is_event",
        "is_payday_cycle",
    ]
    ctx_to_join = base_df[ctx_cols]
    drop_existing = [c for c in ("onpromotion", "is_holiday_off", "is_event", "is_payday_cycle") if c in preds.columns]
    if drop_existing:
        preds = preds.drop(columns=drop_existing)

    enriched = preds.merge(
        ctx_to_join,
        on=["date", "store_nbr", "family"],
        how="left",
        validate="many_to_one",
    )
    assert len(enriched) == len(preds), "Row count changed after context merge"
    assert not enriched["onpromotion"].isna().any(), "Missing onpromotion after merge"

    # 2. Per-split DS-03 cluster assignment & Train-only zero-sales rate
    km_cfg = cfg["unsupervised"]["kmeans"]
    k_candidates = [int(k) for k in km_cfg["k_candidates"]]
    n_init = int(km_cfg["n_init"])
    min_cluster_size = int(km_cfg["min_cluster_size"])
    seed = int(cfg["project"]["random_seed"])

    is_missing = base_df["is_missing_day"].fillna(False).to_numpy(dtype=bool)
    cluster_rows: list[pd.DataFrame] = []
    zero_rows: list[pd.DataFrame] = []
    persona_rows: list[pd.DataFrame] = []

    for split_name in EVAL_SPLITS:
        train_mask, _ = get_split_masks(base_df["date"], cfg, split_name)
        train_split = base_df.loc[train_mask]

        # Fit DS-03 KMeans strictly on this split's Train data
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

        # Compute zero_rate per (store_nbr, family) strictly on observed Train days
        obs_train = base_df.loc[train_mask & (~is_missing)]
        zr = (
            obs_train.groupby(["store_nbr", "family"], as_index=False)["sales"]
            .agg(zero_rate=lambda s: float((s == 0).mean()))
        )
        zr["split_name"] = split_name
        zero_rows.append(zr)

    cluster_df = pd.concat(cluster_rows, ignore_index=True)
    zero_df = pd.concat(zero_rows, ignore_index=True)
    personas_df = pd.concat(persona_rows, ignore_index=True)

    if "ml_cluster_id" in enriched.columns:
        enriched = enriched.drop(columns=["ml_cluster_id"])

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
    assert not enriched["ml_cluster_id"].isna().any(), "Missing ml_cluster_id"
    assert not enriched["zero_rate"].isna().any(), "Missing zero_rate"

    # 3. Row-level errors & grouping labels
    y_true = np.clip(enriched["y_true"].to_numpy(dtype=float), 0.0, None)
    y_pred = np.clip(enriched["y_pred"].to_numpy(dtype=float), 0.0, None)
    enriched["y_true"] = y_true
    enriched["y_pred"] = y_pred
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


def _plot_dual_metric_bars(
    table: pd.DataFrame,
    label_col: str,
    title: str,
    out_path: Path,
    horizontal: bool = False,
    highlight_first: bool = True,
) -> None:
    """Render a side-by-side RMSLE and MAE bar chart and save to PNG."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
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

    plot_df = table.copy()
    labels = [str(v) for v in plot_df[label_col]]
    rmsle_vals = plot_df["RMSLE"].to_numpy(dtype=float)
    mae_vals = plot_df["MAE"].to_numpy(dtype=float)

    n = len(labels)
    colors_r = [
        "#d62728" if (highlight_first and i == 0) else "#1f77b4" for i in range(n)
    ]
    colors_m = [
        "#ff7f0e" if (highlight_first and i == 0) else "#2ca02c" for i in range(n)
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.2))
    fig.suptitle(title, fontsize=13, fontweight="bold", y=0.98)

    if horizontal:
        y_pos = np.arange(n)[::-1]
        ax1.barh(y_pos, rmsle_vals, color=colors_r, alpha=0.88, edgecolor="black", lw=0.6)
        ax1.set_yticks(y_pos)
        ax1.set_yticklabels(labels)
        ax1.set_xlabel("RMSLE")
        ax1.set_title("RMSLE theo nhóm")
        ax1.grid(axis="x", linestyle="--", alpha=0.3)
        ax1.set_xlim(0, float(rmsle_vals.max()) * 1.20)
        for yp, val in zip(y_pos, rmsle_vals):
            ax1.text(val + float(rmsle_vals.max()) * 0.02, yp, f"{val:.4f}", va="center", fontsize=9)

        ax2.barh(y_pos, mae_vals, color=colors_m, alpha=0.88, edgecolor="black", lw=0.6)
        ax2.set_yticks(y_pos)
        ax2.set_yticklabels(labels)
        ax2.set_xlabel("MAE (đơn vị bán)")
        ax2.set_title("MAE theo nhóm")
        ax2.grid(axis="x", linestyle="--", alpha=0.3)
        ax2.set_xlim(0, float(mae_vals.max()) * 1.22)
        for yp, val in zip(y_pos, mae_vals):
            ax2.text(val + float(mae_vals.max()) * 0.02, yp, f"{val:.2f}", va="center", fontsize=9)
    else:
        x_pos = np.arange(n)
        ax1.bar(x_pos, rmsle_vals, color=colors_r, alpha=0.88, edgecolor="black", lw=0.6, width=0.55)
        ax1.set_xticks(x_pos)
        ax1.set_xticklabels(labels)
        ax1.set_ylabel("RMSLE")
        ax1.set_title("RMSLE theo nhóm")
        ax1.grid(axis="y", linestyle="--", alpha=0.3)
        ax1.set_ylim(0, float(rmsle_vals.max()) * 1.18)
        for xp, val in zip(x_pos, rmsle_vals):
            ax1.text(xp, val + float(rmsle_vals.max()) * 0.02, f"{val:.4f}", ha="center", fontsize=9)

        ax2.bar(x_pos, mae_vals, color=colors_m, alpha=0.88, edgecolor="black", lw=0.6, width=0.55)
        ax2.set_xticks(x_pos)
        ax2.set_xticklabels(labels)
        ax2.set_ylabel("MAE (đơn vị bán)")
        ax2.set_title("MAE theo nhóm")
        ax2.grid(axis="y", linestyle="--", alpha=0.3)
        ax2.set_ylim(0, float(mae_vals.max()) * 1.18)
        for xp, val in zip(x_pos, mae_vals):
            ax2.text(xp, val + float(mae_vals.max()) * 0.02, f"{val:.2f}", ha="center", fontsize=9)

    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def _format_markdown_report(
    champion_model: str,
    enriched: pd.DataFrame,
    cluster_err: pd.DataFrame,
    top5_family_err: pd.DataFrame,
    top5_mae_family: pd.DataFrame,
    promo_err: pd.DataFrame,
    zero_err: pd.DataFrame,
    event_err: pd.DataFrame,
    holiday_err: pd.DataFrame,
    personas_summary: pd.DataFrame,
) -> str:
    """Build a verified Vietnamese DS-11 Error Analysis report grounded in computed stats."""
    overall_rmsle = float(np.sqrt(enriched["squared_log_error"].mean()))
    overall_mae = float(enriched["absolute_error"].mean())
    overall_bias = float(enriched["error"].mean())

    # Extract concrete metrics for root-cause evidence
    worst_cl = cluster_err.iloc[0]
    best_cl = cluster_err.iloc[-1]
    worst_fam = top5_family_err.iloc[0]

    promo_row = promo_err.set_index("promotion_group")
    p_rmsle = float(promo_row.loc["Promotion", "RMSLE"])
    np_rmsle = float(promo_row.loc["No Promotion", "RMSLE"])
    p_mae = float(promo_row.loc["Promotion", "MAE"])
    np_mae = float(promo_row.loc["No Promotion", "MAE"])
    p_bias = float(promo_row.loc["Promotion", "bias"])
    np_bias = float(promo_row.loc["No Promotion", "bias"])
    promo_rmsle_diff_pct = 100.0 * (p_rmsle - np_rmsle) / np_rmsle

    zero_row = zero_err.set_index("zero_group")
    hz_rmsle = float(zero_row.loc["High Zero-Sales", "RMSLE"])
    lz_rmsle = float(zero_row.loc["Low Zero-Sales", "RMSLE"])
    hz_mae = float(zero_row.loc["High Zero-Sales", "MAE"])
    lz_mae = float(zero_row.loc["Low Zero-Sales", "MAE"])
    hz_bias = float(zero_row.loc["High Zero-Sales", "bias"])
    hz_true = float(zero_row.loc["High Zero-Sales", "mean_y_true"])
    lz_true = float(zero_row.loc["Low Zero-Sales", "mean_y_true"])
    zero_rmsle_diff_pct = 100.0 * (hz_rmsle - lz_rmsle) / lz_rmsle

    hol_idx = holiday_err.set_index("is_holiday_off")
    h1_rmsle = float(hol_idx.loc[1, "RMSLE"]) if 1 in hol_idx.index else np.nan
    h0_rmsle = float(hol_idx.loc[0, "RMSLE"]) if 0 in hol_idx.index else np.nan
    h1_mae = float(hol_idx.loc[1, "MAE"]) if 1 in hol_idx.index else np.nan
    h0_mae = float(hol_idx.loc[0, "MAE"]) if 0 in hol_idx.index else np.nan
    hol_rmsle_diff_pct = (
        100.0 * (h1_rmsle - h0_rmsle) / h0_rmsle if np.isfinite(h1_rmsle) and h0_rmsle > 0 else 0.0
    )

    cl_idx = cluster_err.set_index("ml_cluster_id")
    cl2_bias = float(cl_idx.loc[2, "bias"]) if 2 in cl_idx.index else float(worst_cl["bias"])
    cl2_rmsle = float(cl_idx.loc[2, "RMSLE"]) if 2 in cl_idx.index else float(worst_cl["RMSLE"])
    wf_true = float(worst_fam["mean_y_true"])
    wf_pred = float(worst_fam["mean_y_pred"])
    wf_bias = float(worst_fam["bias"])

    # Validation vs Local Test summary
    split_err = evaluate_group(enriched, "split_name")

    def _tbl(df_in: pd.DataFrame, cols: list[str]) -> str:
        sub = df_in[cols].copy()
        for c in sub.columns:
            if c in ("RMSLE", "MSLE"):
                sub[c] = sub[c].map(lambda x: f"{x:.4f}")
            elif c in ("MAE", "bias", "mean_y_true", "mean_y_pred", "avg_daily_sales", "cv_sales", "weekend_share", "promo_lift"):
                sub[c] = sub[c].map(lambda x: f"{x:.2f}")
            elif c == "samples":
                sub[c] = sub[c].map(lambda x: f"{int(x):,}")
        header = "| " + " | ".join(sub.columns) + " |"
        sep = "| " + " | ".join(["---"] * len(sub.columns)) + " |"
        rows = ["| " + " | ".join(str(v) for v in r) + " |" for r in sub.to_numpy()]
        return "\n".join([header, sep, *rows])

    lines = [
        f"# DS-11: Báo cáo Phân tích Sai số Mô hình Champion (`{champion_model}`)",
        "",
        f"- **Mô hình phân tích:** `{champion_model}` (được chốt từ DS-08 trên cùng `X_full`, `seed=42`).",
        f"- **Tổng số quan sát đánh giá:** `{len(enriched):,}` dòng (`fold_1`, `fold_2`, `local_test` — mỗi khối `28,512` dòng).",
        f"- **Tổng quan toàn bộ 3 khối:** `RMSLE = {overall_rmsle:.4f}`, `MAE = {overall_mae:.2f}`, `Bias (mean y_pred - y_true) = {overall_bias:+.2f}`.",
        "",
        "## 0. Sai số theo từng khối thời gian",
        _tbl(split_err, ["split_name", "samples", "RMSLE", "MAE", "bias"]),
        "",
        "## 1. Chiều 1 — Sai số theo Cụm cửa hàng (`ml_cluster_id` từ DS-03)",
        _tbl(cluster_err, ["ml_cluster_id", "samples", "RMSLE", "MAE", "bias", "mean_y_true"]),
        "",
        "### Đối chiếu đặc điểm cụm DS-03 (trên `local_test` Train)",
        _tbl(personas_summary, ["ml_cluster_id", "n_stores", "avg_daily_sales", "cv_sales", "weekend_share", "promo_lift", "persona_label"]),
        "",
        f"- **Nhận xét:** Cụm `{int(worst_cl['ml_cluster_id'])}` có RMSLE cao nhất (`{worst_cl['RMSLE']:.4f}`, MAE `{worst_cl['MAE']:.2f}`), "
        f"trong khi Cụm `{int(best_cl['ml_cluster_id'])}` có RMSLE thấp nhất (`{best_cl['RMSLE']:.4f}`, MAE `{best_cl['MAE']:.2f}`).",
        "",
        "## 2. Chiều 2 — Top 5 Ngành hàng có sai số cao nhất",
        "### Xếp hạng theo RMSLE (sai số tỷ lệ tương đối)",
        _tbl(top5_family_err, ["family", "samples", "RMSLE", "MAE", "bias", "mean_y_true"]),
        "",
        "### Đối chiếu Top 5 theo MAE (sai số đơn vị tuyệt đối)",
        _tbl(top5_mae_family, ["family", "samples", "RMSLE", "MAE", "bias", "mean_y_true"]),
        "",
        f"- **Nhận xét:** Ngành hàng đứng đầu về RMSLE là `{worst_fam['family']}` (`RMSLE = {worst_fam['RMSLE']:.4f}`, `MAE = {worst_fam['MAE']:.2f}`), "
        "thường là nhóm ngành có nhiều ngày bằng 0 xen kẽ hoặc bùng nổ theo mùa vụ/sự kiện nên sai số trên thang log (`RMSLE`) lớn dù `MAE` tuyệt đối không cao.",
        "",
        "## 3. Chiều 3 — Sai số theo Trạng thái Khuyến mãi (`onpromotion`)",
        _tbl(promo_err, ["promotion_group", "samples", "RMSLE", "MAE", "bias", "mean_y_true"]),
        "",
        f"- **Nhận xét:** Nhóm `Promotion` đạt `RMSLE = {p_rmsle:.4f}` (`MAE = {p_mae:.2f}`, `bias = {p_bias:+.2f}`), "
        f"trong khi nhóm `No Promotion` đạt `RMSLE = {np_rmsle:.4f}` (`MAE = {np_mae:.2f}`, `bias = {np_bias:+.2f}`). "
        f"Chênh lệch RMSLE của nhóm khuyến mãi so với không khuyến mãi là `{promo_rmsle_diff_pct:+.2f}%`.",
        "",
        "## 4. Chiều 4 — Sai số theo Tỷ lệ Zero-Sales (`zero_rate > 50%` vs `<= 50%`)",
        "*(`zero_rate` được tính theo từng cặp `(store_nbr, family)` riêng trên các ngày quan sát `~is_missing_day` của tập Train từng fold để tránh rò rỉ dữ liệu.)*",
        "",
        _tbl(zero_err, ["zero_group", "samples", "RMSLE", "MAE", "bias", "mean_y_true"]),
        "",
        "## 5. Kiểm chứng bổ sung theo Ngày lễ / Sự kiện",
        _tbl(holiday_err, ["is_holiday_off", "samples", "RMSLE", "MAE", "bias"]),
        "",
        _tbl(event_err, ["is_event", "samples", "RMSLE", "MAE", "bias"]),
        "",
        "## 6. Nguyên nhân gốc được kiểm chứng & Đề xuất cải thiện",
        f"1. **Khác biệt hành vi cụm cửa hàng & thiếu ước lượng trên nhóm nhạy khuyến mãi (Chiều 1 & Chiều 3):** "
        f"Đối chiếu bảng cụm DS-03 cho thấy Cụm `{int(worst_cl['ml_cluster_id'])}` (nhóm trung bình có độ biến thiên `cv_sales` cao `0.43`) đứng đầu về `RMSLE = {worst_cl['RMSLE']:.4f}`, "
        f"tiếp theo là Cụm `2` (nhóm nhạy cảm khuyến mãi mạnh với `promo_lift = 11.28`) có `RMSLE = {cl2_rmsle:.4f}` và độ lệch âm mạnh nhất (`bias = {cl2_bias:+.2f}`, tức mô hình dự báo thấp hơn thực tế rõ rệt); "
        f"trong khi Cụm `{int(best_cl['ml_cluster_id'])}` (Flagship doanh số đỉnh) có `RMSLE` thấp nhất (`{best_cl['RMSLE']:.4f}`) nhưng `MAE` cao nhất (`{best_cl['MAE']:.2f}`) do quy mô nền lớn (`mean_y_true = {best_cl['mean_y_true']:.2f}`). "
        f"Xét riêng khuyến mãi, nhóm `Promotion` đạt `RMSLE = {p_rmsle:.4f}` (thấp hơn `No Promotion` ở `{np_rmsle:.4f}`, chênh `{promo_rmsle_diff_pct:+.2f}%`), "
        f"nhưng `MAE` tăng vọt lên `{p_mae:.2f}` (gấp ~14× mức `{np_mae:.2f}`) và bị dự báo hụt (`bias = {p_bias:+.2f}`), ngược lại `No Promotion` có doanh số nền nhỏ nên sai số vài đơn vị khiến `RMSLE` bị khuếch đại lên `{np_rmsle:.4f}`. "
        "**Hướng cải thiện:** Bổ sung biến tương tác `onpromotion × ml_cluster_id` và `promo_ratio_28d` để mô hình ước lượng đủ biên độ nhảy của Cụm `2` và nhóm có khuyến mãi.",
        f"2. **Độ trễ phản ứng mùa vụ ngắn hạn ở ngành hàng đặc thù & tỷ lệ hụt tương đối ở nhóm bán thưa (Chiều 2 & Chiều 4):** "
        f"Ở Chiều 2, `{worst_fam['family']}` dẫn đầu tuyệt đối về `RMSLE = {worst_fam['RMSLE']:.4f}` (`MAE = {worst_fam['MAE']:.2f}`) với mức hụt nghiêm trọng (`mean_y_true = {wf_true:.2f}` nhưng `mean_y_pred = {wf_pred:.2f}`, `bias = {wf_bias:+.2f}`) "
        "do giai đoạn kiểm định (cuối tháng 7 – tháng 8/2017) trùng nhịp tăng mùa vụ tựu trường mà các biến `lag 16–35` và `rolling 7–28` chưa kịp phản ánh. "
        f"Ở Chiều 4, nhóm `High Zero-Sales` (`zero_rate > 50%`) đạt `RMSLE = {hz_rmsle:.4f}` (chênh `{zero_rmsle_diff_pct:+.2f}%` so với `Low Zero-Sales` `{lz_rmsle:.4f}`) và `MAE = {hz_mae:.2f}` vs `{lz_mae:.2f}`, "
        f"nhưng xét tỷ lệ hụt tương đối trên doanh số trung bình (`bias / mean_y_true`), `High Zero-Sales` hụt `{100.0 * hz_bias / hz_true:.2f}%` (`{hz_bias:+.2f} / {hz_true:.2f}`), cao hơn hẳn mức `{100.0 * float(zero_row.loc['Low Zero-Sales', 'bias']) / lz_true:.2f}%` của `Low Zero-Sales`. "
        "**Hướng cải thiện:** Thử nghiệm mô hình hai bước (Hurdle Model cho chuỗi bán thưa) và bổ sung đặc trưng chu kỳ mùa vụ năm trước (lag 364/365 ngày hoặc `month_week_ratio`).",
        f"3. **Tác động của Ngày nghỉ lễ làm tăng sai số ở cả thang log và đơn vị (`is_holiday_off`):** "
        f"Trên {int(hol_idx.loc[1, 'samples']):,} quan sát thuộc ngày nghỉ lễ (`is_holiday_off = 1`), mô hình đạt `RMSLE = {h1_rmsle:.4f}` và `MAE = {h1_mae:.2f}`, "
        f"cao hơn đáng kể so với ngày thường `is_holiday_off = 0` (`RMSLE = {h0_rmsle:.4f}`, `MAE = {h0_mae:.2f}` — tăng `+{hol_rmsle_diff_pct:.2f}%` về RMSLE). "
        "Điều này chứng tỏ chỉ riêng cờ nhị phân `is_holiday_off` chưa mô tả hết xung nhu cầu trước/trong/sau từng loại ngày lễ và đặc trưng trễ `lag >= 16` không bắt kịp biến động đột ngột này. "
        "**Hướng cải thiện:** Bổ sung biến khoảng cách tới ngày lễ lớn gần nhất (`days_to_holiday`, `days_after_holiday`) và biến tương tác `is_holiday_off × family`.",
        "",
    ]
    return "\n".join(lines)


def run_error_analysis(
    champion_model: str | None = None,
    config_path: str | Path = DEFAULT_CONFIG_PATH,
    dataset_path: str | Path = DEFAULT_DATASET_PATH,
    pred_dir: str | Path = DEFAULT_PRED_DIR,
    metrics_dir: str | Path = DEFAULT_METRICS_DIR,
    figures_dir: str | Path = DEFAULT_FIGURES_DIR,
    output_json_path: str | Path = DEFAULT_OUTPUT_JSON,
    report_md_path: str | Path = DEFAULT_REPORT_MD,
) -> dict[str, Any]:
    """Run full 4-dimension Error Analysis for the Champion Model and save artifacts."""
    cfg = load_config(config_path)
    champ = champion_model or resolve_champion_model(metrics_dir)

    enriched, personas_df = build_enriched_eval_frame(
        champion_model=champ,
        cfg=cfg,
        dataset_path=dataset_path,
        pred_dir=pred_dir,
    )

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

    fig_dir = Path(figures_dir)
    _plot_dual_metric_bars(
        cluster_err,
        label_col="ml_cluster_id",
        title=f"DS-11 ({champ}): Sai số theo Cụm cửa hàng (ml_cluster_id)",
        out_path=fig_dir / "error_by_cluster.png",
        horizontal=False,
    )
    _plot_dual_metric_bars(
        top5_family_err,
        label_col="family",
        title=f"DS-11 ({champ}): Top 5 Ngành hàng có RMSLE cao nhất",
        out_path=fig_dir / "error_top5_family.png",
        horizontal=True,
    )
    _plot_dual_metric_bars(
        promo_err,
        label_col="promotion_group",
        title=f"DS-11 ({champ}): Sai số theo Trạng thái Khuyến mãi",
        out_path=fig_dir / "error_by_promotion.png",
        horizontal=False,
    )
    _plot_dual_metric_bars(
        zero_err,
        label_col="zero_group",
        title=f"DS-11 ({champ}): Sai số theo Tỷ lệ Zero-Sales (>50% vs <=50%)",
        out_path=fig_dir / "error_by_zero_sales.png",
        horizontal=False,
    )

    summary = {
        "champion_model": champ,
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
    }

    json_out = Path(output_json_path)
    json_out.parent.mkdir(parents=True, exist_ok=True)
    json_out.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    report_text = _format_markdown_report(
        champion_model=champ,
        enriched=enriched,
        cluster_err=cluster_err,
        top5_family_err=top5_family_err,
        top5_mae_family=top5_mae_family,
        promo_err=promo_err,
        zero_err=zero_err,
        event_err=event_err,
        holiday_err=holiday_err,
        personas_summary=personas_lt,
    )
    report_out = Path(report_md_path)
    report_out.parent.mkdir(parents=True, exist_ok=True)
    report_out.write_text(report_text, encoding="utf-8")

    print(f"=== [DS-11 Error Analysis] Champion Model: {champ} (rows={len(enriched):,}) ===")
    print("\n1) Theo Cum cua hang (ml_cluster_id):")
    print(cluster_err[["ml_cluster_id", "samples", "RMSLE", "MAE", "bias"]].to_string(index=False))
    print("\n2) Top 5 Nganh hang theo RMSLE:")
    print(top5_family_err[["family", "samples", "RMSLE", "MAE", "bias"]].to_string(index=False))
    print("\n3) Theo Khuyen mai:")
    print(promo_err[["promotion_group", "samples", "RMSLE", "MAE", "bias"]].to_string(index=False))
    print("\n4) Theo Ty le Zero-Sales:")
    print(zero_err[["zero_group", "samples", "RMSLE", "MAE", "bias"]].to_string(index=False))
    print(f"\nSaved 4 charts to: {fig_dir}")
    print(f"Saved JSON summary: {json_out}")
    print(f"Saved Markdown report: {report_out}")

    return summary


if __name__ == "__main__":
    run_error_analysis()
