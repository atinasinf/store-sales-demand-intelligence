"""Store Sales · điểm vào duy nhất của dashboard."""

from pathlib import Path

import duckdb
import plotly.graph_objects as go
import streamlit as st
from common.data import daily_sales, load_filter_metadata, warehouse
from common.formatting import compact, number

st.set_page_config(
    page_title="Store Sales", page_icon=":material/insights:", layout="wide"
)
st.html(Path(__file__).with_name("style.css"))


def home():
    st.title("Store Sales")
    st.caption("Phân tích lượng bán của chuỗi siêu thị Corporación Favorita · Ecuador")
    path, version = warehouse()
    source, bounds, labels, families = load_filter_metadata(path, version)
    if None in bounds:
        st.warning("Kho chưa có dữ liệu bán hàng.")
        return
    daily = daily_sales(path, version, source, *bounds, (), ())
    observed = daily[~daily.is_missing_day]
    if observed.empty:
        st.warning("Kho chưa có quan sát hợp lệ.")
        return
    total = observed.daily_sales.sum()
    a, b, c, d = st.columns(4)
    a.metric("Lượng bán toàn chuỗi", compact(total), help=number(total))
    b.metric("Cửa hàng", len(labels))
    c.metric("Ngành hàng", len(families))
    d.metric("Ngày quan sát", number(len(observed), 0))
    with st.container(border=True):
        st.subheader("Lượng bán theo tháng")
        st.caption(
            f"{bounds[0]:%d/%m/%Y} – {bounds[1]:%d/%m/%Y} · Tháng cuối đến ngày {bounds[1]:%d/%m}"
        )
        monthly = (
            observed.set_index("date_key").daily_sales.resample("MS").sum(min_count=1)
        )
        fig = go.Figure(
            go.Scatter(
                x=monthly.index,
                y=monthly.values / 1e6,
                customdata=monthly.values,
                mode="lines+markers",
                line={"color": "#216D63", "width": 2.5},
                marker={"size": 4},
                fill="tozeroy",
                fillcolor="rgba(33,109,99,.08)",
                hovertemplate="%{x|%m/%Y} · %{customdata:,.2f}<extra></extra>",
            )
        )
        fig.update_layout(
            template="plotly_white",
            height=245,
            margin={"l": 5, "r": 12, "t": 8, "b": 5},
            separators=",.",
            xaxis_tickformat="%m/%Y",
            yaxis_gridcolor="#EDF0F0",
            yaxis_ticksuffix=" triệu",
            yaxis_tickformat=".0f",
        )
        st.plotly_chart(
            fig, theme=None, width="stretch", config={"displayModeBar": False}
        )
    artifacts = Path("data/artifacts")
    forecast_description = "Dự báo 16 ngày, sai số và lượng dự phòng."
    if (
        not (artifacts / "metrics.json").exists()
        and not (artifacts / "quantile_predictions.parquet").exists()
        and not any((artifacts / "predictions").glob("*.parquet"))
    ):
        forecast_description = (
            "Thử dự báo 16 ngày và lượng dự phòng với dữ liệu giả lập."
        )
    descriptions = [
        "Xem xu hướng theo ngày, theo tuần và kỳ trả lương.",
        "So sánh lượng bán khi có ưu đãi, dịp lễ và tỷ lệ bán bằng 0.",
        forecast_description,
    ]
    for col, page, description in zip(st.columns(3), pages[1:], descriptions):
        with col.container(border=True, height="stretch"):
            st.page_link(page, label=page.title, icon=page.icon)
            st.caption(description)
    st.caption(f"Nguồn lịch sử · {source}")


pages = [
    st.Page(home, title="Trang chủ", icon=":material/home:", default=True),
    st.Page(
        "pages/1_TongQuan.py",
        title="Tổng quan",
        icon=":material/monitoring:",
        url_path="TongQuan",
    ),
    st.Page(
        "pages/2_KhuyenMai_Le.py",
        title="Khuyến mãi và lễ",
        icon=":material/local_offer:",
        url_path="KhuyenMai_Le",
    ),
    st.Page(
        "pages/3_DuBao_ML_SafetyStock.py",
        title="Dự báo và tồn kho",
        icon=":material/stacked_line_chart:",
        url_path="DuBao_ML_SafetyStock",
    ),
]
current = st.navigation(pages, position="hidden")
with st.sidebar:
    st.subheader(":material/insights: Store Sales")
    for page in pages:
        st.page_link(page, label=page.title, icon=page.icon, width="stretch")
try:
    current.run()
except duckdb.Error as error:
    st.error("Không đọc được kho dữ liệu. Kiểm tra các bảng Gold và Mart.")
    st.caption(str(error).splitlines()[0])
