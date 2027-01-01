"""Nhịp mua hàng: ba nhịp lặp lại trong tuần, trong tháng và trong năm."""

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from common.look import ACCENT, GREY, INK, LOOK, MUTED
from common.data import daily_sales
from common.filters import history_filters
from common.formatting import compact, number
from common.metrics import percent, safe_lift
from common.ui import answers, card, lead, page_head, presenter_notes

WEEKDAYS = {
    1: "Thứ Hai",
    2: "Thứ Ba",
    3: "Thứ Tư",
    4: "Thứ Năm",
    5: "Thứ Sáu",
    6: "Thứ Bảy",
    7: "Chủ nhật",
}
# Một ngày trúng cả ba lúc đông, một ngày trúng cả ba lúc vắng, cùng năm 2016.
BUSY_DAY, QUIET_DAY = pd.Timestamp("2016-12-03"), pd.Timestamp("2016-02-25")


def compare(value):
    """Viết chênh lệch thành chữ: cao hơn hoặc thấp hơn bao nhiêu phần trăm."""
    return f"{'cao hơn' if value >= 0 else 'thấp hơn'} {number(abs(value))}%"


def lift_of(daily, chosen):
    """Trung bình mỗi ngày của nhóm được chọn so với các ngày còn lại."""
    return safe_lift(daily[chosen].daily_sales.mean(), daily[~chosen].daily_sales.mean())


def full_years(daily):
    """Chỉ giữ các năm có đủ 12 tháng, để tháng nào cũng được tính công bằng."""
    year = daily.date_key.dt.year
    days = daily.groupby(year).date_key.nunique()
    months = daily.date_key.dt.month.groupby(year).nunique()
    return daily[year.isin(days[(days >= 360) & (months == 12)].index)]


def bar_chart(values, colors, height=270, show_values=True, mean=None):
    fig = px.bar(x=values.index, y=values.values, template=LOOK)
    fig.update_traces(
        marker_color=colors,
        text=[number(v, 0) for v in values] if show_values else None,
        textposition="outside" if show_values else None,
        cliponaxis=False,
        hovertemplate="%{x} · %{y:,.0f}<extra></extra>",
    )
    if mean is not None:
        fig.add_hline(y=mean, line={"color": MUTED, "width": 1, "dash": "dot"})
    fig.update_layout(
        height=height,
        margin={"l": 5, "r": 5, "t": 24, "b": 5},
        xaxis_title=None,
        yaxis_visible=False,
        xaxis_type="category",
        bargap=0.35,
        separators=",.",
    )
    return fig


def draw(fig):
    st.plotly_chart(
        fig, width="stretch", theme=None, config={"displayModeBar": False}
    )


@card("overview")
def overview(daily, weekend, early, december):
    """Ba nhịp trên một bảng, để người xem biết trước trang này nói gì."""
    if None not in (weekend, early, december) and min(weekend, early, december) > 0:
        st.html(
            '<p class="answer">Khách mua nhiều nhất vào cuối tuần, đầu tháng và tháng 12.</p>'
        )
    rows = []
    if weekend is not None:
        by = daily.groupby("day_of_week").daily_sales.mean()
        rows.append(
            f"| 1. Trong tuần | {WEEKDAYS[by.idxmax()]} | {WEEKDAYS[by.idxmin()]} "
            f"| Thứ Bảy và Chủ nhật {compare(weekend)} so với ngày trong tuần |"
        )
    if early is not None:
        by = daily.groupby(daily.date_key.dt.day).daily_sales.mean()
        rows.append(
            f"| 2. Trong tháng | Ngày {by.idxmax()} | Ngày {by.idxmin()} "
            f"| Ba ngày đầu tháng {compare(early)} so với các ngày còn lại |"
        )
    if december is not None:
        years = full_years(daily)
        by = years.groupby(years.date_key.dt.month).daily_sales.mean()
        rows.append(
            f"| 3. Trong năm | Tháng {by.idxmax()} | Tháng {by.idxmin()} "
            f"| Tháng 12 {compare(december)} so với các tháng khác |"
        )
    if rows:
        st.markdown(
            "| Nhịp | Bán nhiều nhất | Bán ít nhất | Chênh nhau bao nhiêu |\n|:--|:--|:--|:--|\n"
            + "\n".join(rows)
        )


@card("week")
def week_rhythm(daily, weekend):
    st.subheader("Nhịp 1: trong tuần")
    if weekend is None:
        st.caption("Phạm vi đang chọn chưa đủ ngày để so cuối tuần với ngày thường.")
    else:
        st.markdown(
            f"Cuối tuần bán {compare(weekend)} so với ngày trong tuần. Nhịp này lặp lại sau mỗi 7 ngày."
        )
    by = daily.groupby("day_of_week").daily_sales.mean()
    draw(
        bar_chart(
            by.rename(index=WEEKDAYS),
            [ACCENT if i >= 6 else GREY for i in by.index],
            height=300,
        )
    )
    if len(by) == 7:
        st.caption(
            "Mỗi cột là số sản phẩm bán được trong một ngày, tính trung bình theo thứ. "
            f"{WEEKDAYS[by.idxmax()]} bán nhiều nhất, {WEEKDAYS[by.idxmin()]} ít nhất."
        )


@card("month")
def month_rhythm(daily, early):
    st.subheader("Nhịp 2: trong tháng, quanh ngày nhận lương")
    st.markdown(
        "**Vì sao xem ngày nhận lương?** Ở Ecuador, người làm cho nhà nước nhận lương hai lần mỗi tháng: "
        "ngày 15 và ngày cuối tháng. Có lương thì người ta có thể đi siêu thị nhiều hơn, "
        "nên nhóm kiểm tra xem lượng bán có tăng quanh hai ngày này không."
    )
    means = daily.groupby("is_payday_cycle").daily_sales.mean()
    lift = safe_lift(means.get(1), means.get(0))
    result = []
    if lift is not None:
        same = ", tức gần như không khác" if abs(lift) < 3 else ""
        result.append(f"- **Đúng ngày lương:** bán {compare(lift)} so với ngày thường{same}.")
    if early is not None:
        middle = lift_of(daily, daily.date_key.dt.day.between(16, 18))
        result.append(
            f"- **Ba ngày đầu tháng, ngay sau kỳ lương cuối tháng:** bán {compare(early)} so với các ngày còn lại."
        )
        if middle is not None:
            near = "gần như bằng" if abs(middle) < 3 else compare(middle) + " so với"
            result.append(f"- **Ba ngày sau ngày 15:** {near} các ngày còn lại.")
    if result:
        st.markdown("\n".join(result))
    if lift is None:
        reason = "Thiếu nhóm ngày đối chứng" if len(means) < 2 else "Mức nền bằng 0"
        st.caption(f"Chênh lệch **{percent(lift)}** · {reason}")
    if early is None:
        st.caption("Chọn ít nhất hai tháng để thấy nhịp trong tháng.")
        return
    by = daily.groupby(daily.date_key.dt.day).daily_sales.mean()
    fig = bar_chart(
        by.rename(index=str),
        [ACCENT if i <= 3 else GREY for i in by.index],
        show_values=False,
        mean=daily.daily_sales.mean(),
    )
    for day, label in ((15, "Lương ngày 15"), (by.index.max(), "Lương cuối tháng")):
        if day not in by.index:
            continue
        fig.add_annotation(
            # Trục chữ: Plotly hiểu "15" là cột thứ 15 tính từ 0, nên phải đưa đúng vị trí cột.
            x=by.index.get_loc(day),
            y=by[day],
            text=label,
            showarrow=True,
            arrowhead=0,
            arrowcolor=MUTED,
            ax=0,
            ay=-24,
            xanchor="center" if day == 15 else "right",
            font={"size": 12, "color": INK},
        )
    draw(fig)
    st.caption(
        "Mỗi cột là một ngày trong tháng, từ ngày 1 tới 31. Đường chấm ngang là mức trung bình: cột cao hơn "
        "đường này là ngày bán nhiều. Hình cho thấy lượng bán tăng sau kỳ lương cuối tháng, "
        "chưa chứng minh được là do tiền lương."
        if early > 0
        else "Mỗi cột là một ngày trong tháng, từ ngày 1 tới 31. Đường chấm ngang là mức trung bình."
    )


@card("year")
def year_rhythm(daily, december):
    st.subheader("Nhịp 3: trong năm")
    if december is None:
        st.caption("Chọn ít nhất một năm đủ 12 tháng để thấy nhịp trong năm.")
        return
    years = full_years(daily)
    st.markdown(
        f"Tháng 12, mùa Giáng sinh và cuối năm, bán {compare(december)} so với các tháng khác."
    )
    by = years.groupby(years.date_key.dt.month).daily_sales.mean()
    fig = bar_chart(
        by.rename(index=lambda m: f"Th. {m}"),
        [ACCENT if i == 12 else GREY for i in by.index],
    )
    draw(fig)
    first, last = years.date_key.dt.year.min(), years.date_key.dt.year.max()
    span = f"các năm {first}–{last}" if first < last else f"năm {first}"
    st.caption(
        f"Mỗi cột là số sản phẩm bán trong một ngày, trung bình theo tháng, tính trên {span} "
        "vì chỉ những năm này đủ 12 tháng."
    )


def same_period_growth(daily):
    """So năm cuối với đúng kỳ đó của năm trước, chỉ khi phạm vi phủ đủ cả hai kỳ."""
    last = daily.date_key.max()
    before = last - pd.DateOffset(years=1)
    starts = [pd.Timestamp(d.year, 1, 1) for d in (before, last)]
    if daily.date_key.min() > starts[0]:
        return
    means = [
        daily[daily.date_key.between(start, end)].daily_sales.mean()
        for start, end in zip(starts, (before, last), strict=True)
    ]
    lift = safe_lift(means[1], means[0])
    if lift is not None:
        st.markdown(
            f"Từ 01/01 tới {last:%d/%m}, năm {last.year} bán trung bình mỗi ngày {compare(lift)} "
            f"so với cùng kỳ năm {before.year}."
        )


@card("long_run")
def long_run(daily, whole_chain):
    st.subheader("Ngoài ba nhịp: lượng bán qua các năm")
    same_period_growth(daily)
    monthly = daily.set_index("date_key").daily_sales.resample("MS").mean()
    fig = go.Figure(
        go.Scatter(
            x=monthly.index,
            y=monthly.values,
            mode="lines",
            line={"color": INK, "width": 2},
            hovertemplate="%{x|%m/%Y} · %{y:,.0f} mỗi ngày<extra></extra>",
            showlegend=False,
        )
    )
    peaks = monthly[monthly.index.month == 12]
    fig.add_scatter(
        x=peaks.index,
        y=peaks.values,
        mode="markers+text",
        marker={"color": ACCENT, "size": 9},
        text=[f"{d:%m/%Y}" for d in peaks.index],
        textposition="top left",
        cliponaxis=False,
        hoverinfo="skip",
        showlegend=False,
    )
    fig.update_layout(
        template=LOOK,
        height=300,
        margin={"l": 10, "r": 15, "t": 24, "b": 10},
        yaxis_tickformat=",.0f",
        yaxis_rangemode="tozero",
        xaxis_tickformat="%m/%Y",
        separators=",.",
    )
    draw(fig)
    st.caption(
        "Đường này là số sản phẩm bán trung bình một ngày của từng tháng, đọc từ trái sang phải theo thời gian. "
        "Chấm tròn là tháng 12, tức đỉnh của nhịp 3."
    )
    covers_gap = monthly.index[0].year < 2015 and monthly.index[-1].year >= 2015
    if whole_chain and covers_gap:
        st.caption(
            "Những khúc nhảy lên tụt xuống đột ngột trong năm 2014 và đầu năm 2015 chủ yếu do số liệu của hai ngành "
            "rau củ quả và đồ uống. Có tháng rau củ quả gần như bằng 0, tháng sau lại hơn 100.000 sản phẩm mỗi ngày. "
            "Đó không phải nhịp mua của khách."
        )


@card("together")
def together(daily):
    """Nối ba nhịp bằng hai ngày có thật rồi nói vì sao cần cho dự báo."""
    st.subheader("Ghép ba nhịp lại")
    sales = daily.set_index("date_key").daily_sales
    if BUSY_DAY in sales.index and QUIET_DAY in sales.index and sales[QUIET_DAY] > 0:
        busy, quiet = sales[BUSY_DAY], sales[QUIET_DAY]
        st.markdown(
            "Ba nhịp xảy ra cùng lúc và cộng dồn vào nhau. Lấy hai ngày có thật trong năm 2016:\n\n"
            "| Ngày | Trong tuần | Trong tháng | Trong năm | Bán được |\n|:--|:--|:--|:--|--:|\n"
            f"| {BUSY_DAY:%d/%m/%Y} | Thứ Bảy | Đầu tháng | Tháng 12 | **{number(busy, 0)}** |\n"
            f"| {QUIET_DAY:%d/%m/%Y} | Thứ Năm | Cuối tháng | Tháng 2 | **{number(quiet, 0)}** |"
        )
        if busy > quiet:
            st.markdown(
                f"Ngày trúng cả ba lúc đông bán gấp khoảng {number(busy / quiet, 1)} lần ngày trúng cả ba lúc vắng."
            )
    st.markdown(
        "Vì vậy, muốn đoán một ngày sắp tới bán bao nhiêu, phải biết ngày đó là thứ mấy, ngày mấy và tháng mấy. "
        "Nhóm đưa đúng những thông tin này cho máy học."
    )


def main():
    with page_head():
        st.title("Khách mua theo nhịp nào?")
        answers("Trả lời câu hỏi 1: Quy luật mua sắm")
        lead(
            "Siêu thị không bán đều mỗi ngày. Lượng bán lên xuống theo ba nhịp lặp đi lặp lại: trong tuần, "
            "trong tháng và trong năm. Trang này xem từng nhịp trên số bán thật đã qua, chưa có dự báo."
        )
        presenter_notes(
            [
                "Nói trước là có ba nhịp: trong tuần, trong tháng, trong năm. Chỉ vào bảng tóm tắt rồi mới kéo xuống từng hình.",
                "Nhịp 2 dễ bị hỏi nhất. Đúng ngày lương thì gần như không khác, nhưng ba ngày đầu tháng ngay sau đó lại tăng rõ.",
                "Chốt bằng bảng hai ngày có thật ở cuối: trúng cả ba lúc đông thì bán gấp đôi ngày trúng cả ba lúc vắng.",
            ],
            [
                (
                    "Lượng bán tính bằng gì?",
                    "Bằng số đơn vị sản phẩm. Hàng cân có thể lẻ, ví dụ 1,5 ký phô mai. Dữ liệu không có giá nên không quy ra doanh thu được.",
                ),
                (
                    "Đầu tháng bán nhiều có chắc do lương không?",
                    "Chưa chắc. Nhóm chỉ thấy lượng bán tăng ngay sau kỳ lương cuối tháng. Dữ liệu không có thông tin thu nhập của khách nên không chứng minh được.",
                ),
            ],
        )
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

    weekend = lift_of(daily, daily.day_of_week >= 6)
    two_months = daily.date_key.dt.to_period("M").nunique() >= 2 and len(daily) >= 56
    early = lift_of(daily, daily.date_key.dt.day <= 3) if two_months else None
    years = full_years(daily)
    december = lift_of(years, years.date_key.dt.month == 12) if len(years) else None

    overview(daily, weekend, early, december)
    week_rhythm(daily, weekend)
    month_rhythm(daily, early)
    year_rhythm(daily, december)
    if daily.date_key.dt.to_period("M").nunique() >= 13:
        long_run(daily, whole_chain=not scope[5] and not scope[6])
    together(daily)

    with card("scope"):
        st.subheader("Quy mô đang xem")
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
        st.caption("Chọn ngày, cửa hàng hoặc ngành hàng ở thanh bên thì mọi hình và số trên trang này đổi theo.")


main()
