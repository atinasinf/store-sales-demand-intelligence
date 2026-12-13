"""DA-06 · Lượng bán theo ngày, thứ và kỳ trả lương."""

import pandas as pd
import plotly.express as px
import streamlit as st
from common.data import daily_sales
from common.filters import history_filters
from common.formatting import compact, number
from common.metrics import percent, safe_lift


def trend(daily):
    st.subheader("Xu hướng lượng bán")
    period = st.segmented_control(
        "Tổng hợp",
        ["Theo ngày", "Theo tuần"],
        default="Theo ngày",
        required=True,
        label_visibility="collapsed",
    )
    series = daily.set_index("date_key").daily_sales
    if period == "Theo tuần":
        series = series.resample("W-MON", label="left", closed="left").sum(min_count=1)
        st.caption("Tuần bắt đầu vào thứ Hai. Chỉ cộng các ngày trong phạm vi đã chọn.")
    fig = px.area(x=series.index, y=series.values, template="plotly_white")
    fig.update_traces(
        line_color="#216D63",
        fillcolor="rgba(33,109,99,.09)",
        mode="lines+markers" if len(series) < 32 else "lines",
        hovertemplate="%{x|%d/%m/%Y} · %{y:,.2f}<extra></extra>",
    )
    fig.update_layout(
        height=315,
        margin={"l": 10, "r": 15, "t": 12, "b": 10},
        xaxis_title=None,
        yaxis_title=None,
        xaxis_tickformat="%d/%m/%Y",
        separators=",.",
    )
    st.plotly_chart(fig, width="stretch", theme=None)


def average_chart(values, colors):
    fig = px.bar(x=values.index, y=values.values, template="plotly_white")
    fig.update_traces(
        marker_color=colors, hovertemplate="%{x} · %{y:,.2f}<extra></extra>"
    )
    fig.update_layout(
        height=255,
        margin={"l": 5, "r": 5, "t": 10, "b": 5},
        xaxis_title=None,
        yaxis_title=None,
        separators=",.",
    )
    st.plotly_chart(fig, width="stretch", theme=None)


def main():
    st.title("Tổng quan kinh doanh")
    scope, _, show_padding = history_filters()
    frame = daily_sales(*scope)
    if show_padding:
        padded = frame[frame.is_missing_day]
        st.caption(
            f"{number(padded.rows_total.sum(), 0)} dòng bù lịch · {len(padded)} ngày bù đã loại khỏi chỉ số."
        )
    daily = frame[~frame.is_missing_day].copy()
    if daily.empty:
        st.warning("Không có quan sát hợp lệ. Hãy đổi bộ lọc.")
        return
    daily["date_key"] = pd.to_datetime(daily.date_key)
    total = daily.daily_sales.sum()
    rows = daily.rows_total.sum()
    promoted = daily.promoted.sum()
    a, b, c, d = st.columns(4)
    a.metric("Tổng lượng bán", compact(total), help=number(total))
    b.metric(
        "Trung bình mỗi ngày",
        number(total / len(daily)),
        help=f"{len(daily)} ngày có quan sát",
    )
    c.metric("Cửa hàng", number(daily.stores.explode().nunique(), 0))
    d.metric(
        "Tỷ lệ dòng có khuyến mãi",
        number(100 * promoted / rows) + "%",
        help=f"{number(promoted, 0)} / {number(rows, 0)} dòng ngày × cửa hàng × ngành",
    )
    trend(daily)
    left, right = st.columns(2, gap="large")
    with left:
        st.subheader("Lượng bán trung bình theo thứ")
        weekdays = daily.groupby("day_of_week").daily_sales.mean()
        colors = ["#CB692F" if i >= 6 else "#216D63" for i in weekdays.index]
        average_chart(
            weekdays.rename(
                index={i: f"T{i + 1}" if i < 7 else "CN" for i in range(1, 8)}
            ),
            colors,
        )
    with right:
        st.subheader("Kỳ trả lương")
        means = daily.groupby("is_payday_cycle").daily_sales.mean()
        average_chart(
            means.rename(index={0: "Ngày thường", 1: "Ngày trả lương"}),
            ["#216D63" if i == 0 else "#CB692F" for i in means.index],
        )
        lift = safe_lift(means.get(1), means.get(0))
        reason = "Thiếu nhóm ngày đối chứng" if len(means) < 2 else "Mức nền bằng 0"
        st.caption(
            f"Payday Lift **{percent(lift)}** · "
            + (reason if lift is None else "So với trung bình ngày thường")
        )


main()
