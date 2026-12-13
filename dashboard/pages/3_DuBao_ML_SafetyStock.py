"""DA-09 · Đánh giá mô hình và ước lượng dự phòng."""

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from common.forecast import (
    MODEL_KEYS,
    compute_error_metrics,
    load_core_families,
    load_ml_artifacts,
)
from common.formatting import number


def _render_block_1_models(metrics: dict[str, object]) -> None:
    """Khối 1: Champion KPI cards and 4-model comparison table."""
    st.subheader("So sánh mô hình")
    st.caption("Kết quả toàn cục · Bộ lọc chỉ áp dụng cho dự báo và sai số P50.")

    champion = str(metrics["champion_model"])
    models_dict: dict[str, dict[str, float]] = metrics["models"]  # type: ignore[assignment]
    quantile_meta: dict[str, float] = metrics["quantile"]  # type: ignore[assignment]
    ablation: dict[str, object] = metrics["ablation_multiseed"]  # type: ignore[assignment]

    champ_test_rmsle = float(models_dict[champion]["test_rmsle"])
    coverage_pct = float(quantile_meta["empirical_coverage_pct"])

    k1, k2, k3 = st.columns(3)
    k1.metric("Mô hình được chọn", champion)
    k2.metric("RMSLE kiểm thử", number(champ_test_rmsle, 4))
    k3.metric("Độ phủ P10–P90 toàn cục", number(coverage_pct) + "%")

    table = pd.DataFrame.from_dict(
        {name: models_dict[name] for name in MODEL_KEYS}, orient="index"
    )
    fields = {
        "val_f1_rmsle": "Fold 1",
        "val_f2_rmsle": "Fold 2",
        "val_mean_rmsle": "TB xác thực",
        "test_rmsle": "RMSLE test",
        "test_mae": "MAE test",
        "fit_seconds": "Giây huấn luyện",
    }
    table = table[list(fields)].rename(columns=fields)
    table.index.name = "Mô hình"
    st.dataframe(
        table.style.format(
            precision=4,
            decimal=",",
            formatter={"MAE test": number, "Giây huấn luyện": number},
        ),
        width="stretch",
    )
    with st.expander("Chi tiết huấn luyện và sai số phân vị"):
        st.write(
            f"RMSLE qua {len(ablation['seeds'])} lần chạy · Cơ sở {number(ablation['base_mean'], 4)} ± "
            f"{number(ablation['base_std'], 4)} · Đầy đủ {number(ablation['full_mean'], 4)} ± {number(ablation['full_std'], 4)}"
        )
        st.write(
            "Pinball loss · "
            + " · ".join(
                f"P{p} {number(quantile_meta['pinball_p' + p], 4)}"
                for p in ("10", "50", "90")
            )
        )


def _render_block_2_forecast(filtered_df: pd.DataFrame, split_name: str) -> None:
    """Khối 2: 16-day forecast chart with [P10, P90] Safety Stock Band."""
    st.subheader("Dự báo 16 ngày")
    start, end = filtered_df.date.min(), filtered_df.date.max()
    count = len(filtered_df[["store_nbr", "family"]].drop_duplicates())
    st.caption(
        f"{split_name} · {start:%d/%m/%Y} – {end:%d/%m/%Y} · {count} chuỗi cửa hàng × ngành"
    )
    if count > 1:
        st.caption(
            "Đồ thị cộng từng phân vị của các chuỗi. Dải này chỉ minh họa tổng các biên, không ước lượng khoảng 80% của tổng nhu cầu."
        )
    else:
        st.caption("P50 là trung vị. Khoảng P10–P90 có độ phủ danh nghĩa 80%.")
    stats = compute_error_metrics(filtered_df)
    m1, m2, m3 = st.columns(3)
    m1.metric(
        "Dự phòng TB mỗi dòng",
        number(stats["mean_safety_stock"]),
        help="P90 − P50, tính theo lượng bán mỗi ngày × cửa hàng × ngành",
    )
    m2.metric(
        "Độ phủ theo bộ lọc",
        number(stats["coverage_pct"]) + "%",
    )
    m3.metric(
        "RMSLE / MAE của P50",
        f"{number(stats['rmsle'], 4)} / {number(stats['mae'])}",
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
            line={"width": 0.8, "color": "rgba(33, 109, 99, 0.35)", "dash": "dot"},
            name="Biên trên P90",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=daily_df["date"],
            y=daily_df["p10"],
            mode="lines",
            line={"width": 0.8, "color": "rgba(33, 109, 99, 0.35)", "dash": "dot"},
            fill="tonexty",
            fillcolor="rgba(33, 109, 99, 0.18)",
            name="Biên dưới P10",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=daily_df["date"],
            y=daily_df["p50"],
            mode="lines+markers",
            line={"color": "#216D63", "width": 2.5},
            name="P50",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=daily_df["date"],
            y=daily_df["y_true"],
            mode="lines+markers",
            line={"color": "#CB692F", "width": 2.2},
            name="Thực tế",
        )
    )
    fig.update_layout(
        xaxis_tickformat="%d/%m",
        separators=",.",
        legend={"orientation": "h", "y": -0.2},
        template="plotly_white",
        hovermode="x unified",
        margin={"l": 20, "r": 20, "t": 45, "b": 20},
        xaxis_title=None,
        yaxis_title="Lượng bán",
    )
    st.plotly_chart(fig, width="stretch", theme=None)


def _render_block_3_error_breakdown(filtered_df, split_df):
    st.subheader("Sai số của dự báo P50")
    compare = st.toggle("So sánh toàn bộ cửa hàng và ngành trong tập đánh giá")
    analysis_df = split_df if compare else filtered_df
    scope_note = "Toàn bộ tập đánh giá" if compare else "Theo bộ lọc dự báo"
    scope_note += f" · {number(len(analysis_df), 0)} quan sát"
    c1, c2 = st.columns(2)
    group_choice = c1.radio(
        "Nhóm theo", ["Ngành hàng", "Cụm cửa hàng"], horizontal=True
    )
    metric_choice = c2.radio("Chỉ số", ["RMSLE", "MAE"], horizontal=True)
    group_col = "family" if group_choice == "Ngành hàng" else "ml_cluster_id"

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
        color_continuous_scale="Teal",
        hover_data={
            "RMSLE": ":.4f",
            "MAE": ":,.2f",
            "Safety Stock TB (P90 - P50)": ":,.2f",
            "Coverage %": ":.2f",
        },
        title=None,
        labels={"segment": group_choice, metric_choice: metric_choice},
        template="plotly_white",
    )
    fig.update_layout(
        margin={"l": 20, "r": 20, "t": 45, "b": 20},
        yaxis_title=None,
        separators=",.",
        coloraxis_showscale=False,
    )
    st.caption(scope_note)
    st.plotly_chart(fig, width="stretch", theme=None)


def main() -> None:
    """Render Trang 3: Dự báo ML & Khoảng Tồn kho An toàn."""
    st.title("Dự báo và tồn kho")
    try:
        metrics, full_df, is_mock = load_ml_artifacts()
    except (ValueError, KeyError, TypeError, OSError) as exc:
        st.error(f"Không thể tải dữ liệu ML · {exc}")
        return
    if is_mock:
        st.info(
            "Dữ liệu giả lập · Các con số trên trang dùng để thử giao diện trước khi tích hợp mô hình.",
            icon=":material/info:",
        )
    else:
        st.caption("Nguồn · Kết quả huấn luyện và dự báo từ data/artifacts")
    available_splits = [
        s for s in ("local_test", "fold_2", "fold_1") if s in set(full_df["split_name"])
    ]

    with st.sidebar:
        st.divider()
        st.markdown("**Bộ lọc dự báo**")
        selected_split = st.selectbox("Tập đánh giá", options=available_splits)

        split_df = full_df[full_df["split_name"] == selected_split]
        cluster_vals = sorted(
            split_df["ml_cluster_id"].astype(str).unique().tolist(),
            key=lambda x: (0, int(x)) if x.isdigit() else (1, x),
        )
        selected_cluster = st.selectbox(
            "Cụm cửa hàng",
            options=["Tất cả cụm", *cluster_vals],
        )

        cluster_scoped_df = (
            split_df[split_df["ml_cluster_id"] == selected_cluster]
            if selected_cluster != "Tất cả cụm"
            else split_df
        )
        store_vals = sorted(cluster_scoped_df["store_nbr"].unique().tolist())
        selected_store = st.selectbox(
            "Cửa hàng",
            options=["Tất cả cửa hàng", *store_vals],
            format_func=lambda v: v if isinstance(v, str) else f"Cửa hàng #{v}",
        )

        filtered_df = cluster_scoped_df
        if selected_store != "Tất cả cửa hàng":
            filtered_df = filtered_df[filtered_df["store_nbr"] == int(selected_store)]
        available_families = set(filtered_df["family"])
        core_families = [
            fam for fam in load_core_families() if fam in available_families
        ]

        selected_family = st.selectbox(
            "Ngành hàng cốt lõi",
            options=["Tất cả ngành hàng cốt lõi", *core_families],
        )

    if selected_family != "Tất cả ngành hàng cốt lõi":
        filtered_df = filtered_df[filtered_df["family"] == str(selected_family)]

    if filtered_df.empty:
        st.warning("Không có dữ liệu phù hợp với bộ lọc đã chọn.")
        st.stop()

    _render_block_1_models(metrics)
    st.divider()
    _render_block_2_forecast(filtered_df, selected_split)
    st.divider()
    _render_block_3_error_breakdown(filtered_df, split_df)


if __name__ == "__main__":
    main()
