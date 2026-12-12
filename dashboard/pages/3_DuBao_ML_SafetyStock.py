"""DA-09: Trang 3 Dashboard — Dự báo ML 16 ngày & Tồn kho An toàn [P10, P90].

Owner: TV3 | Reviewer: TV1
Khóa cứng Hợp đồng Schema Mục 2.4 (`metrics.json` + `quantile_predictions.parquet` +
tùy chọn `store_clusters_per_fold.parquet`), tự động fallback sang dữ liệu MOCK sinh
trong bộ nhớ khi tệp thật chưa tồn tại (giai đoạn trước INT-01).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

st.set_page_config(
    page_title="Dự báo ML & Tồn kho An toàn | Store Sales",
    page_icon="🤖",
    layout="wide",
)

METRICS_PATH = Path("data/artifacts/metrics.json")
QUANTILE_PATH = Path("data/artifacts/quantile_predictions.parquet")
CLUSTERS_PATH = Path("data/artifacts/store_clusters_per_fold.parquet")
CORE_FAMILIES_PATH = Path("config/core_families.json")

DEFAULT_CORE_FAMILIES = [
    "GROCERY I",
    "BEVERAGES",
    "PRODUCE",
    "CLEANING",
    "DAIRY",
    "BREAD/BAKERY",
    "POULTRY",
    "MEATS",
    "PERSONAL CARE",
    "DELI",
]

SPLIT_WINDOWS: dict[str, tuple[str, str]] = {
    "local_test": ("2017-07-31", "2017-08-15"),
    "fold_2": ("2017-07-15", "2017-07-30"),
    "fold_1": ("2017-06-29", "2017-07-14"),
}

MODEL_KEYS = ("seasonal_naive", "ridge", "lightgbm", "catboost")
MODEL_METRIC_COLS = (
    "val_f1_rmsle",
    "val_f2_rmsle",
    "val_mean_rmsle",
    "test_rmsle",
    "test_mae",
    "fit_seconds",
)
REQUIRED_QUANTILE_COLS = (
    "split_name",
    "date",
    "store_nbr",
    "family",
    "y_true",
    "p10",
    "p50",
    "p90",
)


def load_core_families(path: Path = CORE_FAMILIES_PATH) -> list[str]:
    """Load Top 10 Core Families from config/core_families.json if present."""
    if path.is_file():
        with path.open("r", encoding="utf-8") as f:
            payload = json.load(f)
        families = payload.get("core_families")
        if isinstance(families, list) and families:
            return [str(fam) for fam in families]
    return list(DEFAULT_CORE_FAMILIES)


def validate_metrics_schema(metrics: dict[str, object]) -> None:
    """Enforce Section 2.4 JSON contract on metrics.json."""
    required_top = ("champion_model", "models", "ablation_multiseed", "quantile")
    for key in required_top:
        if key not in metrics:
            raise ValueError(f"metrics.json thiếu khóa bắt buộc: '{key}'")

    models = metrics["models"]
    if not isinstance(models, dict):
        raise ValueError("metrics.json['models'] phải là dictionary.")
    for model_name in MODEL_KEYS:
        if model_name not in models:
            raise ValueError(f"metrics.json['models'] thiếu mô hình '{model_name}'")
        model_stats = models[model_name]
        for col in MODEL_METRIC_COLS:
            if col not in model_stats:
                raise ValueError(
                    f"metrics.json['models']['{model_name}'] thiếu trường '{col}'"
                )

    ablation = metrics["ablation_multiseed"]
    for key in ("base_mean", "base_std", "full_mean", "full_std", "seeds"):
        if key not in ablation:
            raise ValueError(f"metrics.json['ablation_multiseed'] thiếu trường '{key}'")

    quantile_meta = metrics["quantile"]
    for key in ("pinball_p10", "pinball_p50", "pinball_p90", "empirical_coverage_pct"):
        if key not in quantile_meta:
            raise ValueError(f"metrics.json['quantile'] thiếu trường '{key}'")


def validate_quantile_schema(df: pd.DataFrame) -> None:
    """Enforce Section 2.4 Parquet contract on quantile_predictions.parquet."""
    missing_cols = [c for c in REQUIRED_QUANTILE_COLS if c not in df.columns]
    if missing_cols:
        raise ValueError(
            "quantile_predictions.parquet thiếu cột bắt buộc: " + ", ".join(missing_cols)
        )


def _compute_pinball_loss(
    y_true: np.ndarray, y_pred: np.ndarray, alpha: float
) -> float:
    """Compute pinball loss cleanly for a given quantile level."""
    if len(y_true) == 0:
        return 0.0
    diff = y_true - y_pred
    loss = np.maximum(alpha * diff, (alpha - 1.0) * diff)
    return float(np.mean(loss))


def compute_error_metrics(df: pd.DataFrame) -> dict[str, float]:
    """Compute RMSLE, MAE, mean safety stock, and coverage safely (denom > 0)."""
    n_rows = len(df)
    if n_rows == 0:
        return {
            "rmsle": 0.0,
            "mae": 0.0,
            "mean_safety_stock": 0.0,
            "coverage_pct": 0.0,
        }

    y_true = np.maximum(df["y_true"].to_numpy(dtype=float), 0.0)
    p10 = np.maximum(df["p10"].to_numpy(dtype=float), 0.0)
    p50 = np.maximum(df["p50"].to_numpy(dtype=float), 0.0)
    p90 = np.maximum(df["p90"].to_numpy(dtype=float), 0.0)

    rmsle = float(np.sqrt(np.mean((np.log1p(p50) - np.log1p(y_true)) ** 2)))
    mae = float(np.mean(np.abs(p50 - y_true)))
    mean_safety_stock = float(np.mean(np.maximum(p90 - p50, 0.0)))
    in_band = (y_true >= p10) & (y_true <= p90)
    coverage_pct = float(100.0 * np.sum(in_band) / n_rows)

    return {
        "rmsle": rmsle,
        "mae": mae,
        "mean_safety_stock": mean_safety_stock,
        "coverage_pct": coverage_pct,
    }


@st.cache_data
def generate_mock_artifacts() -> tuple[dict[str, object], pd.DataFrame, pd.DataFrame]:
    """Generate deterministic in-memory mock artifacts matching Section 2.4 Contract."""
    rng = np.random.default_rng(42)
    core_families = load_core_families()
    stores = np.arange(1, 55, dtype=int)

    # Stable per-store and per-family scales for realistic seasonality & clusters
    store_cluster_map = {int(s): int((s - 1) % 4) for s in stores}
    store_scale = {int(s): float(0.65 + 0.22 * store_cluster_map[int(s)] + rng.uniform(-0.08, 0.12)) for s in stores}
    family_base = {
        fam: float(320.0 * (0.86**idx) + rng.uniform(15.0, 45.0))
        for idx, fam in enumerate(core_families)
    }

    cluster_rows: list[dict[str, object]] = []
    frames: list[pd.DataFrame] = []

    for split_name, (start_str, end_str) in SPLIT_WINDOWS.items():
        dates = pd.date_range(start_str, end_str, freq="D")
        for s in stores:
            cluster_rows.append(
                {
                    "split_name": split_name,
                    "store_nbr": int(s),
                    "ml_cluster_id": store_cluster_map[int(s)],
                }
            )

        # Build Cartesian grid: dates x stores x Top 10 Core Families (16 * 54 * 10 = 8,640 rows/split)
        grid = pd.MultiIndex.from_product(
            [dates, stores, core_families],
            names=["date", "store_nbr", "family"],
        ).to_frame(index=False)
        grid["split_name"] = split_name

        dow = grid["date"].dt.dayofweek.to_numpy()
        weekend_mult = np.where(dow >= 5, 1.28, 1.0)
        dom = grid["date"].dt.day.to_numpy()
        payday_mult = np.where((dom == 15) | (dom >= 28), 1.12, 1.0)

        s_mult = grid["store_nbr"].map(store_scale).to_numpy(dtype=float)
        f_base = grid["family"].map(family_base).to_numpy(dtype=float)

        signal = f_base * s_mult * weekend_mult * payday_mult
        p50 = np.maximum(0.0, signal * rng.uniform(0.95, 1.05, size=len(grid)))
        lower_spread = np.maximum(0.0, p50 * rng.uniform(0.16, 0.28, size=len(grid)))
        upper_spread = np.maximum(0.0, p50 * rng.uniform(0.18, 0.34, size=len(grid)))

        p10 = np.maximum(0.0, p50 - lower_spread)
        p90 = p50 + upper_spread

        # Guarantee 0 <= p10 <= p50 <= p90 strictly
        p10 = np.minimum(p10, p50)
        p90 = np.maximum(p90, p50)

        y_true = np.maximum(
            0.0,
            p50 + rng.normal(loc=0.0, scale=np.maximum(upper_spread * 0.62, 1.0)),
        )

        grid["y_true"] = np.round(y_true, 2)
        grid["p10"] = np.round(p10, 2)
        grid["p50"] = np.round(p50, 2)
        grid["p90"] = np.round(p90, 2)
        # Re-enforce monotonicity after rounding
        grid["p10"] = np.minimum(grid["p10"], grid["p50"])
        grid["p90"] = np.maximum(grid["p90"], grid["p50"])

        frames.append(grid[list(REQUIRED_QUANTILE_COLS)])

    quantile_df = pd.concat(frames, ignore_index=True)
    clusters_df = pd.DataFrame(cluster_rows)

    local_slice = quantile_df[quantile_df["split_name"] == "local_test"]
    y_arr = local_slice["y_true"].to_numpy(dtype=float)
    p10_arr = local_slice["p10"].to_numpy(dtype=float)
    p50_arr = local_slice["p50"].to_numpy(dtype=float)
    p90_arr = local_slice["p90"].to_numpy(dtype=float)
    cov_pct = (
        float(100.0 * np.mean((y_arr >= p10_arr) & (y_arr <= p90_arr)))
        if len(y_arr) > 0
        else 0.0
    )

    metrics: dict[str, object] = {
        "champion_model": "lightgbm",
        "models": {
            "seasonal_naive": {
                "val_f1_rmsle": 0.6120,
                "val_f2_rmsle": 0.5980,
                "val_mean_rmsle": 0.6050,
                "test_rmsle": 0.6015,
                "test_mae": 71.40,
                "fit_seconds": 0.85,
            },
            "ridge": {
                "val_f1_rmsle": 0.5140,
                "val_f2_rmsle": 0.5060,
                "val_mean_rmsle": 0.5100,
                "test_rmsle": 0.5082,
                "test_mae": 56.15,
                "fit_seconds": 4.20,
            },
            "lightgbm": {
                "val_f1_rmsle": 0.4190,
                "val_f2_rmsle": 0.4110,
                "val_mean_rmsle": 0.4150,
                "test_rmsle": 0.4128,
                "test_mae": 41.90,
                "fit_seconds": 38.60,
            },
            "catboost": {
                "val_f1_rmsle": 0.4270,
                "val_f2_rmsle": 0.4195,
                "val_mean_rmsle": 0.4233,
                "test_rmsle": 0.4210,
                "test_mae": 43.05,
                "fit_seconds": 94.50,
            },
        },
        "ablation_multiseed": {
            "base_mean": 0.4218,
            "base_std": 0.0024,
            "full_mean": 0.4150,
            "full_std": 0.0019,
            "seeds": [42, 100, 2026],
        },
        "quantile": {
            "pinball_p10": round(_compute_pinball_loss(y_arr, p10_arr, 0.10), 4),
            "pinball_p50": round(_compute_pinball_loss(y_arr, p50_arr, 0.50), 4),
            "pinball_p90": round(_compute_pinball_loss(y_arr, p90_arr, 0.90), 4),
            "empirical_coverage_pct": round(cov_pct, 2),
        },
    }

    validate_metrics_schema(metrics)
    validate_quantile_schema(quantile_df)
    return metrics, quantile_df, clusters_df


@st.cache_data(ttl=3600)
def load_ml_artifacts(
    metrics_path_str: str,
    quantile_path_str: str,
    clusters_path_str: str,
) -> tuple[dict[str, object], pd.DataFrame, bool]:
    """Load real ML artifacts if present, otherwise fall back to Section 2.4 mock data."""
    m_path = Path(metrics_path_str)
    q_path = Path(quantile_path_str)
    c_path = Path(clusters_path_str)

    if m_path.is_file() and q_path.is_file():
        with m_path.open("r", encoding="utf-8") as f:
            metrics = json.load(f)
        validate_metrics_schema(metrics)

        quantile_df = pd.read_parquet(q_path)
        validate_quantile_schema(quantile_df)
        quantile_df["date"] = pd.to_datetime(quantile_df["date"])

        if "ml_cluster_id" not in quantile_df.columns:
            if c_path.is_file():
                clusters_df = pd.read_parquet(c_path)
                if {"split_name", "store_nbr", "ml_cluster_id"}.issubset(
                    clusters_df.columns
                ):
                    quantile_df = quantile_df.merge(
                        clusters_df[
                            ["split_name", "store_nbr", "ml_cluster_id"]
                        ].drop_duplicates(),
                        on=["split_name", "store_nbr"],
                        how="left",
                    )
                elif {"store_nbr", "ml_cluster_id"}.issubset(clusters_df.columns):
                    quantile_df = quantile_df.merge(
                        clusters_df[["store_nbr", "ml_cluster_id"]].drop_duplicates(
                            subset=["store_nbr"]
                        ),
                        on="store_nbr",
                        how="left",
                    )
                else:
                    quantile_df["ml_cluster_id"] = "Chưa phân cụm"
            else:
                quantile_df["ml_cluster_id"] = "Chưa phân cụm"

        quantile_df["ml_cluster_id"] = (
            quantile_df["ml_cluster_id"].fillna("Chưa phân cụm").astype(str)
        )
        return metrics, quantile_df, False

    metrics, quantile_df, clusters_df = generate_mock_artifacts()
    merged_df = quantile_df.merge(
        clusters_df,
        on=["split_name", "store_nbr"],
        how="left",
    )
    merged_df["date"] = pd.to_datetime(merged_df["date"])
    merged_df["ml_cluster_id"] = (
        merged_df["ml_cluster_id"].fillna("Chưa phân cụm").astype(str)
    )
    return metrics, merged_df, True


def _render_block_1_models(metrics: dict[str, object]) -> None:
    """Khối 1: Champion KPI cards and 4-model comparison table."""
    st.subheader("1. So sánh Mô hình & Tóm tắt Champion (`metrics.json`)")

    champion = str(metrics["champion_model"])
    models_dict: dict[str, dict[str, float]] = metrics["models"]  # type: ignore[assignment]
    quantile_meta: dict[str, float] = metrics["quantile"]  # type: ignore[assignment]
    ablation: dict[str, object] = metrics["ablation_multiseed"]  # type: ignore[assignment]

    champ_test_rmsle = float(models_dict[champion]["test_rmsle"])
    coverage_pct = float(quantile_meta["empirical_coverage_pct"])

    k1, k2, k3 = st.columns(3)
    k1.metric("Champion Model", champion)
    k2.metric("Test RMSLE (Champion)", f"{champ_test_rmsle:.4f}")
    k3.metric("Empirical Coverage % ([P10, P90])", f"{coverage_pct:.2f}%")

    rows = []
    for name in MODEL_KEYS:
        stats = models_dict[name]
        rows.append(
            {
                "model": name,
                "val_f1_rmsle": float(stats["val_f1_rmsle"]),
                "val_f2_rmsle": float(stats["val_f2_rmsle"]),
                "val_mean_rmsle": float(stats["val_mean_rmsle"]),
                "test_rmsle": float(stats["test_rmsle"]),
                "test_mae": float(stats["test_mae"]),
                "fit_seconds": float(stats["fit_seconds"]),
            }
        )
    comp_df = pd.DataFrame(rows)

    def _highlight_champion(row: pd.Series) -> list[str]:
        if str(row["model"]) == champion:
            return ["background-color: #e6f4ea; font-weight: bold"] * len(row)
        return [""] * len(row)

    styled = comp_df.style.apply(_highlight_champion, axis=1).format(
        {
            "val_f1_rmsle": "{:.4f}",
            "val_f2_rmsle": "{:.4f}",
            "val_mean_rmsle": "{:.4f}",
            "test_rmsle": "{:.4f}",
            "test_mae": "{:.2f}",
            "fit_seconds": "{:.2f}",
        }
    )
    st.dataframe(styled, use_container_width=True, hide_index=True)

    st.caption(
        f"Ablation đa seed (`{ablation['seeds']}`): "
        f"Base = `{float(ablation['base_mean']):.4f} ± {float(ablation['base_std']):.4f}` → "
        f"Full = `{float(ablation['full_mean']):.4f} ± {float(ablation['full_std']):.4f}` | "
        f"Pinball Loss: P10=`{float(quantile_meta['pinball_p10']):.4f}`, "
        f"P50=`{float(quantile_meta['pinball_p50']):.4f}`, "
        f"P90=`{float(quantile_meta['pinball_p90']):.4f}`."
    )


def _render_block_2_forecast(filtered_df: pd.DataFrame, split_name: str) -> None:
    """Khối 2: 16-day forecast chart with [P10, P90] Safety Stock Band."""
    st.subheader("2. Dự báo 16 ngày & Khoảng Tồn kho An toàn `[P10, P90]`")

    stats = compute_error_metrics(filtered_df)
    m1, m2, m3 = st.columns(3)
    m1.metric(
        "Tồn kho An toàn TB (`MEAN(p90 - p50)`)",
        f"{stats['mean_safety_stock']:,.2f}",
    )
    m2.metric(
        "Tỷ lệ Thực tế nằm trong `[P10, P90]`",
        f"{stats['coverage_pct']:.2f}%",
    )
    m3.metric(
        "RMSLE / MAE (Vùng đang lọc)",
        f"{stats['rmsle']:.4f} / {stats['mae']:,.2f}",
    )

    daily_df = (
        filtered_df.groupby("date", as_index=False)[["y_true", "p10", "p50", "p90"]]
        .sum()
        .sort_values("date")
    )

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=daily_df["date"],
            y=daily_df["p90"],
            mode="lines",
            line=dict(width=0.8, color="rgba(31, 119, 180, 0.35)", dash="dot"),
            name="Biên trên P90",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=daily_df["date"],
            y=daily_df["p10"],
            mode="lines",
            line=dict(width=0.8, color="rgba(31, 119, 180, 0.35)", dash="dot"),
            fill="tonexty",
            fillcolor="rgba(31, 119, 180, 0.18)",
            name="Dải Safety Stock [P10, P90]",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=daily_df["date"],
            y=daily_df["p50"],
            mode="lines+markers",
            line=dict(color="#1f77b4", width=2.5),
            name="Dự báo Trung vị (P50)",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=daily_df["date"],
            y=daily_df["y_true"],
            mode="lines+markers",
            line=dict(color="#d62728", width=2.2),
            name="Thực tế (y_true)",
        )
    )
    fig.update_layout(
        title=f"Chuỗi Dự báo 16 ngày — Tập `{split_name}` ({len(daily_df)} ngày)",
        template="plotly_white",
        hovermode="x unified",
        margin=dict(l=20, r=20, t=45, b=20),
        xaxis_title=None,
        yaxis_title="Tổng Doanh số",
    )
    st.plotly_chart(fig, use_container_width=True)


def _render_block_3_error_breakdown(
    split_df: pd.DataFrame, selected_cluster: str
) -> None:
    """Khối 3: Horizontal bar chart of MAE/RMSLE by cluster or product family."""
    st.subheader("3. Phân tích Sai số theo Cụm cửa hàng (`ml_cluster_id`) & Ngành hàng (`family`)")

    c1, c2 = st.columns(2)
    with c1:
        group_choice = st.radio(
            "Chiều phân tích sai số",
            options=["Ngành hàng (family)", "Cụm cửa hàng (ml_cluster_id)"],
            horizontal=True,
        )
    with c2:
        metric_choice = st.radio(
            "Chỉ số đánh giá (`p50` vs `y_true`)",
            options=["RMSLE", "MAE"],
            horizontal=True,
        )

    if group_choice == "Ngành hàng (family)":
        group_col = "family"
        analysis_df = (
            split_df[split_df["ml_cluster_id"] == selected_cluster]
            if selected_cluster != "Tất cả cụm"
            else split_df
        )
        scope_note = (
            f"Phân tích theo `family` trong cụm `{selected_cluster}`."
            if selected_cluster != "Tất cả cụm"
            else "Phân tích theo `family` trên toàn bộ cụm."
        )
    else:
        group_col = "ml_cluster_id"
        analysis_df = split_df
        scope_note = "So sánh sai số giữa các cụm cửa hàng (`ml_cluster_id`)."

    if analysis_df.empty:
        st.warning("Không có dữ liệu phù hợp với bộ lọc đã chọn.")
        st.stop()

    grouped_rows = []
    for key, grp in analysis_df.groupby(group_col, dropna=False):
        m = compute_error_metrics(grp)
        label = (
            f"Cụm {key}"
            if group_col == "ml_cluster_id" and str(key) != "Chưa phân cụm"
            else str(key)
        )
        grouped_rows.append(
            {
                "segment": label,
                "RMSLE": m["rmsle"],
                "MAE": m["mae"],
                "Safety Stock TB (P90 - P50)": m["mean_safety_stock"],
                "Coverage %": m["coverage_pct"],
            }
        )

    err_df = pd.DataFrame(grouped_rows).sort_values(metric_choice, ascending=True)

    fig = px.bar(
        err_df,
        x=metric_choice,
        y="segment",
        orientation="h",
        color=metric_choice,
        color_continuous_scale="Reds",
        hover_data={
            "RMSLE": ":.4f",
            "MAE": ":,.2f",
            "Safety Stock TB (P90 - P50)": ":,.2f",
            "Coverage %": ":.2f",
        },
        title=f"{metric_choice} theo {group_choice} (cao nhất nằm trên cùng)",
        labels={"segment": group_choice, metric_choice: metric_choice},
        template="plotly_white",
    )
    fig.update_layout(
        margin=dict(l=20, r=20, t=45, b=20),
        yaxis_title=None,
        coloraxis_showscale=False,
    )
    st.caption(scope_note)
    st.plotly_chart(fig, use_container_width=True)


def main() -> None:
    """Render Trang 3: Dự báo ML & Khoảng Tồn kho An toàn."""
    st.title("🤖 Dự báo ML 16 ngày & Tồn kho An toàn `[P10, P90]`")

    metrics, full_df, is_mock = load_ml_artifacts(
        str(METRICS_PATH), str(QUANTILE_PATH), str(CLUSTERS_PATH)
    )

    if is_mock:
        st.info(
            "⚠️ Đang chạy chế độ dữ liệu giả lập (MOCK) theo Hợp đồng Schema Mục 2.4 — "
            "Sẽ tự động nối dữ liệu thật ở INT-01."
        )

    available_splits = [
        s for s in ("local_test", "fold_2", "fold_1") if s in set(full_df["split_name"])
    ]
    if not available_splits:
        available_splits = sorted(full_df["split_name"].astype(str).unique().tolist())

    with st.sidebar:
        st.header("Bộ lọc Dự báo ML")
        selected_split = st.selectbox("Tập đánh giá (`split_name`)", options=available_splits)

        split_df = full_df[full_df["split_name"] == selected_split]
        cluster_vals = sorted(
            split_df["ml_cluster_id"].astype(str).unique().tolist(),
            key=lambda x: (0, int(x)) if x.isdigit() else (1, x),
        )
        selected_cluster = st.selectbox(
            "Cụm cửa hàng (`ml_cluster_id`)",
            options=["Tất cả cụm", *cluster_vals],
        )

        cluster_scoped_df = (
            split_df[split_df["ml_cluster_id"] == selected_cluster]
            if selected_cluster != "Tất cả cụm"
            else split_df
        )
        store_vals = sorted(cluster_scoped_df["store_nbr"].unique().tolist())
        selected_store = st.selectbox(
            "Cửa hàng (`store_nbr`)",
            options=["Tất cả cửa hàng", *store_vals],
            format_func=lambda v: v if isinstance(v, str) else f"Cửa hàng #{v}",
        )

        core_families = [
            fam for fam in load_core_families() if fam in set(split_df["family"])
        ]
        if not core_families:
            core_families = sorted(split_df["family"].astype(str).unique().tolist())

        selected_family = st.selectbox(
            "Ngành hàng cốt lõi (`family`)",
            options=["Tất cả ngành hàng cốt lõi", *core_families],
        )

    filtered_df = cluster_scoped_df
    if selected_store != "Tất cả cửa hàng":
        filtered_df = filtered_df[filtered_df["store_nbr"] == int(selected_store)]
    if selected_family != "Tất cả ngành hàng cốt lõi":
        filtered_df = filtered_df[filtered_df["family"] == str(selected_family)]

    if filtered_df.empty:
        st.warning("Không có dữ liệu phù hợp với bộ lọc đã chọn.")
        st.stop()

    _render_block_1_models(metrics)
    st.divider()
    _render_block_2_forecast(filtered_df, selected_split)
    st.divider()
    _render_block_3_error_breakdown(split_df, selected_cluster)


if __name__ == "__main__":
    main()
