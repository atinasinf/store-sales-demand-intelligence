"""Khuyến mãi và lễ: giải thích hai cách so, rồi kết quả của từng phần."""

from datetime import date

import plotly.graph_objects as go
import streamlit as st
from common.look import ACCENT, GREY, LOOK
from common.data import load_page_data
from common.families import NAMES, with_code
from common.filters import history_filters
from common.formatting import number
from common.matched import (
    by_day_type,
    example_days,
    holiday_with_same_promo,
    matched_holiday,
    matched_promo,
    mixing,
    promo_by_family,
    promo_on_plain_days,
    zero_rows,
)
from common.metrics import percent, safe_lift
from common.ui import answers, card, lead, page_head, presenter_notes, tile

FLAGS = {
    "000": "Ngày thường",
    "100": "Nghỉ lễ",
    "010": "Làm bù",
    "001": "Sự kiện",
    "101": "Nghỉ lễ và sự kiện",
    "110": "Nghỉ lễ và làm bù",
    "011": "Làm bù và sự kiện",
    "111": "Cả ba loại",
}
# Ngành phải có trung bình ít nhất chừng này dòng so được ở mỗi cửa hàng mới được vẽ lên hình.
MIN_ROWS = 10


def reason(row):
    if not row.n_on:
        return "Không có khuyến mãi"
    if row.n_on == row.n:
        return "Thiếu nhóm không khuyến mãi"
    return "Mức nền bằng 0" if row.mean_off == 0 else ""


def render_kpis(row):
    a, b, c, d = st.columns(4)
    a.metric(
        "Dòng quan sát", number(row.n, 0), help=f"Tổng lượng bán {number(row.volume)}"
    )
    b.metric(
        "Tỷ lệ dòng có khuyến mãi",
        f"{number(100 * row.n_on / row.n)}%",
        help=f"{number(row.n_on, 0)} / {number(row.n, 0)} dòng ngày × cửa hàng × ngành",
    )
    c.metric(
        "Chênh lệch so gộp",
        percent(row.lift),
        help=reason(row)
        or f"Trung bình mỗi dòng: có khuyến mãi {number(row.mean_on)}, không có {number(row.mean_off)}",
    )
    d.metric(
        "Tỷ lệ dòng bán bằng 0",
        f"{number(100 * row.zeros / row.n)}%",
        help=f"{number(row.zeros, 0)} / {number(row.n, 0)}",
    )


def gap_chart(raw, matched):
    """Hai thanh: so gộp và so cùng điều kiện."""
    values = [raw, matched]
    fig = go.Figure(
        go.Bar(
            x=["So gộp", "So cùng điều kiện"],
            y=values,
            marker_color=[GREY, ACCENT],
            text=[percent(v) for v in values],
            textposition="outside",
            cliponaxis=False,
            hovertemplate="%{x}: %{text}<extra></extra>",
        )
    )
    fig.update_yaxes(visible=False)
    fig.update_layout(
        template=LOOK,
        height=280,
        margin={"l": 5, "r": 5, "t": 28, "b": 5},
    )
    st.plotly_chart(fig, width="stretch", theme=None, config={"displayModeBar": False})


def compare(value):
    return f"{'cao hơn' if value >= 0 else 'thấp hơn'} {number(abs(value))}%"


def conclusion(promo_matched, holiday_matched):
    """Câu kết luận. Chỉ nói phần nào so được trong phạm vi đang chọn."""
    parts = []
    if promo_matched:
        parts.append(f"hàng có khuyến mãi bán {compare(promo_matched[0])}")
    if holiday_matched:
        parts.append(f"ngày nghỉ lễ bán {compare(holiday_matched[0])}")
    if not parts:
        st.caption("Phạm vi đang chọn chưa đủ ngày để so cùng điều kiện.")
        return
    st.html(f'<p class="answer">So cùng điều kiện, {", ".join(parts)}.</p>')


def example(scope, title, store, family, start, end, weekday, chosen, tags):
    """Một ví dụ có thật: vài ngày cùng thứ trong một tháng, rồi so trung bình hai bên."""
    rows = example_days(*scope[:3], start, end, store, family, weekday)
    if rows.empty:
        return
    picked = chosen(rows)
    lift = safe_lift(rows[picked].sales.mean(), rows[~picked].sales.mean())
    if lift is None:
        return
    with tile("example_" + family.split("/")[0].replace(" ", "_").lower()):
        st.markdown(
            f"**{title}**\n\n| Ngày | Loại ngày | Bán được |\n|:--|:--|--:|\n"
            + "\n".join(
                f"| {day:%d/%m/%Y} | {tags[bool(on)]} | {number(sold, 0)} |"
                for day, on, sold in zip(rows.date_key, picked, rows.sales, strict=True)
            )
        )
        st.markdown(
            f"Trung bình {tags[True].lower()} bán {number(rows[picked].sales.mean(), 0)}, "
            f"{tags[False].lower()} bán {number(rows[~picked].sales.mean(), 0)}. "
            f"Chênh lệch {percent(lift)}."
        )


@card("two_ways")
def two_ways(scope, families):
    """Giải thích so gộp và so cùng điều kiện trước khi đưa ra con số."""
    st.subheader("Hai cách so, hai kết quả khác nhau")
    st.markdown(
        "Dữ liệu ghi theo từng dòng. Mỗi dòng là số bán của **một ngành, tại một cửa hàng, trong một ngày**. "
        "Có hai cách đem các dòng này ra so."
    )
    unfair = ""
    by = families.set_index("family")
    if {"GROCERY I", "BOOKS"} <= set(by.index):
        food, books = by.loc["GROCERY I"], by.loc["BOOKS"]
        if books.n_on == 0 and food.n_on:
            unfair = (
                f" Ví dụ {NAMES['GROCERY I'].lower()} bán trung bình {number(food.volume / food.n, 0)} "
                f"sản phẩm mỗi ngày và có khuyến mãi ở {number(100 * food.n_on / food.n, 1)}% số dòng. "
                f"Sách bán trung bình {number(books.volume / books.n)} và chưa lần nào có khuyến mãi. "
                "So gộp như vậy gần giống đem tạp hóa so với sách."
            )
    with tile("pooled"):
        st.markdown(
            "**1. So gộp:** lấy trung bình tất cả dòng có khuyến mãi, so với trung bình tất cả dòng không có. "
            "Mọi ngành, mọi cửa hàng, mọi thời điểm trộn chung. Cách này nhanh nhưng không công bằng, "
            f"vì hai bên vốn đã khác nhau.{unfair}"
        )
    with tile("matched"):
        st.markdown(
            "**2. So cùng điều kiện:** chỉ so những ngày giống nhau ở bốn điểm: cùng cửa hàng, cùng ngành, "
            "cùng một tháng của cùng một năm, và cùng thứ trong tuần. Khác biệt chính còn lại là có khuyến mãi hay không. "
            "Làm như vậy với từng nhóm ngày rồi gộp kết quả lại. Trang này lấy con số của cách 2 làm kết luận."
        )
    example(
        scope,
        "Ví dụ: bánh mì tại cửa hàng 24, bốn ngày Thứ Bảy của tháng 2/2016",
        24,
        "BREAD/BAKERY",
        date(2016, 2, 1),
        date(2016, 2, 29),
        6,
        lambda rows: rows.promo.astype(bool),
        {True: "Có khuyến mãi", False: "Không khuyến mãi"},
    )
    st.caption(
        "Ngày lễ cũng có hai cách so như vậy: so gộp là mọi ngày nghỉ lễ với mọi ngày thường, "
        "so cùng điều kiện là ngày nghỉ lễ với ngày thường giống nó ở bốn điểm trên."
    )


@card("promo")
def promo_section(scope, raw, matched, mix):
    st.subheader("Có khuyến mãi so với không có")
    if not matched or raw is None:
        st.caption("Phạm vi đang chọn chưa đủ ngày có và không có khuyến mãi để so.")
        return
    left, right = st.columns([5, 6], gap="large")
    with left:
        gap_chart(raw, matched[0])
    with right:
        st.markdown(
            f"So gộp ra {percent(raw)}, vì hai bên khác nhau cả về ngành, cửa hàng và thời điểm. "
            f"So cùng điều kiện thì còn **{percent(matched[0])}**."
        )
        plain = promo_on_plain_days(*scope)
        if plain:
            st.markdown(
                "**Có gộp cả ngày lễ vào đây không?** Có. Phần này chỉ xét có khuyến mãi hay không, "
                f"nên ngày nghỉ lễ nằm ở cả hai bên: {number(mix['holiday_in_promo'])}% số dòng có khuyến mãi và "
                f"{number(mix['holiday_in_rest'])}% số dòng không có. Nếu bỏ hết ngày nghỉ lễ, ngày làm bù và "
                f"ngày có sự kiện rồi so lại, chênh lệch là **{percent(plain[0])}**."
            )
        st.caption(
            f"{number(matched[1], 1)}% số dòng khuyến mãi có ngày đối chứng để so như vậy. Các dòng còn lại không so được, "
            "vì trong tháng đó ngành ấy ở cửa hàng ấy có khuyến mãi vào mọi ngày cùng thứ."
        )


@card("holiday")
def holiday_section(scope, raw, matched, mix):
    st.subheader("Ngày nghỉ lễ so với ngày thường")
    st.markdown(
        "- **Ngày nghỉ lễ:** ngày mà nơi đặt cửa hàng được nghỉ theo lịch lễ của Ecuador, gồm lễ cả nước, lễ của tỉnh và lễ của thành phố.\n"
        "- **Ngày thường:** ngày không nghỉ lễ, không làm bù và không có sự kiện. Thứ Bảy, Chủ nhật bình thường vẫn là ngày thường."
    )
    if not matched or raw is None:
        st.caption("Phạm vi đang chọn chưa đủ ngày nghỉ lễ và ngày thường để so.")
        return
    left, right = st.columns([5, 6], gap="large")
    with left:
        gap_chart(raw, matched[0])
    with right:
        december = ""
        if (
            raw > matched[0]
            and mix["december_in_holiday"] > 1.5 * mix["december_in_plain"]
        ):
            december = (
                f" So gộp cao hơn một phần vì {number(mix['december_in_holiday'], 1)}% số dòng nghỉ lễ rơi vào tháng 12, "
                f"tháng vốn bán mạnh, còn ngày thường chỉ {number(mix['december_in_plain'], 1)}%."
            )
        st.markdown(
            f"So gộp ra {percent(raw)}. So cùng điều kiện thì ra **{percent(matched[0])}**.{december}"
        )
        same = holiday_with_same_promo(*scope)
        if same:
            st.markdown(
                "**Có lẫn khuyến mãi vào đây không?** Có, ở cả hai bên. Nếu chỉ so những dòng cùng có "
                f"hoặc cùng không có khuyến mãi, chênh lệch là **{percent(same[0])}**."
            )
        st.caption("Không tính ngày làm bù và ngày có sự kiện, như Ngày của Mẹ hay Black Friday.")
    example(
        scope,
        "Ví dụ: tạp hóa khô tại cửa hàng 44, bốn ngày Thứ Sáu của tháng 8/2016",
        44,
        "GROCERY I",
        date(2016, 8, 1),
        date(2016, 8, 31),
        5,
        lambda rows: rows["flags"] == "100",
        {True: "Nghỉ lễ", False: "Ngày thường"},
    )


@card("how_to_read")
def how_to_read():
    st.subheader("Hiểu các con số này thế nào")
    st.markdown(
        "- Đây là chênh lệch nhìn thấy trong dữ liệu, không chứng minh khuyến mãi hay ngày lễ gây ra mức tăng đó. "
        "Ví dụ siêu thị có thể chọn khuyến mãi đúng lúc khách vốn đã đông.\n"
        "- Hai con số được tính riêng, nên không cộng lại với nhau.\n"
        "- Cả hai đều đi cùng thay đổi về lượng bán, nên nhóm đưa thông tin khuyến mãi và lịch nghỉ lễ cho máy học."
    )
    st.caption("Hai bảng ví dụ được chọn vì chênh lệch gần với con số chung, và không đổi theo bộ lọc.")


def render_promo(frame, matched, stores):
    """Từng ngành: lấy số so cùng điều kiện làm chính, số so gộp chỉ nằm trong bảng."""
    st.markdown(
        "Mỗi thanh cho biết ngành đó bán chênh bao nhiêu khi có khuyến mãi, tính theo cách **so cùng điều kiện**. "
        "Số so gộp nằm trong bảng bên dưới để đối chiếu, đừng đọc nó như mức tăng nhờ khuyến mãi."
    )
    frame = frame[["family", "lift"]].rename(columns={"lift": "raw"}).merge(matched, on="family")
    frame = frame.sort_values("lift", ascending=False)
    enough = frame.used >= MIN_ROWS * stores
    shown, few = frame[enough].dropna(subset=["lift"]), frame[~enough & (frame.used > 0)]
    if shown.empty:
        st.caption("Phạm vi đang chọn không có ngành nào đủ dòng để so.")
    else:
        # Một ngành vọt quá xa thì cắt ngắn thanh của nó, nếu không các thanh khác gần như biến mất.
        others = shown.lift.iloc[1:].max() if len(shown) > 1 else shown.lift.iloc[0]
        cut = shown.lift.iloc[0] > 3 * others > 0
        bars = shown.assign(length=shown.lift.clip(upper=1.25 * others) if cut else shown.lift)[::-1]
        fig = go.Figure(
            go.Bar(
                x=bars.length,
                y=[NAMES.get(f, f) for f in bars.family],
                orientation="h",
                marker_color=ACCENT,
                text=[percent(v) for v in bars.lift],
                textposition="outside",
                cliponaxis=False,
                hovertemplate="%{y}: %{text}<extra></extra>",
            )
        )
        fig.update_xaxes(visible=False, rangemode="tozero")
        fig.update_yaxes(type="category", automargin=True)
        fig.update_layout(
            template=LOOK,
            height=max(160, 26 * len(bars) + 40),
            margin={"l": 15, "r": 90, "t": 10, "b": 10},
        )
        st.plotly_chart(fig, width="stretch", theme=None, config={"displayModeBar": False})
        if cut:
            st.caption(
                f"Thanh của {NAMES.get(shown.family.iloc[0], shown.family.iloc[0]).lower()} được vẽ ngắn lại "
                "để nhìn rõ các ngành khác, con số ghi cạnh thanh vẫn là số thật. Ngành bình thường bán rất ít "
                "thì chỉ cần bán thêm vài sản phẩm, phần trăm đã rất lớn."
            )
    if not few.empty:
        st.caption(
            f"Không vẽ vì có quá ít dòng để so, trung bình mỗi cửa hàng chưa tới {MIN_ROWS} dòng: "
            + ", ".join(NAMES.get(f, f).lower() for f in few.family)
            + "."
        )
    never = frame[frame.n_on == 0]
    if not never.empty:
        st.caption(
            "Không có khuyến mãi lần nào: "
            + ", ".join(NAMES.get(f, f).lower() for f in never.family)
            + "."
        )
    table = frame[frame.n_on > 0]
    if table.empty:
        return
    st.dataframe(
        table.assign(family=table.family.map(with_code), share=100 * table.used / table.n_on)[
            ["family", "lift", "raw", "n_on", "share"]
        ]
        .rename(
            columns={
                "family": "Ngành",
                "lift": "So cùng điều kiện",
                "raw": "So gộp",
                "n_on": "Dòng có khuyến mãi",
                "share": "Trong đó so được",
            }
        )
        .style.format(
            {
                "So cùng điều kiện": percent,
                "So gộp": percent,
                "Dòng có khuyến mãi": lambda v: number(v, 0),
                "Trong đó so được": lambda v: f"{number(v, 1)}%",
            }
        ),
        hide_index=True,
        width="stretch",
    )


def render_calendar(days, matched):
    """Nghỉ lễ, làm bù, sự kiện: nghĩa từng loại, rồi hai cách so đặt cạnh nhau."""
    st.markdown(
        "- **Nghỉ lễ:** ngày được nghỉ theo lịch lễ.\n"
        "- **Làm bù:** ngày đáng lẽ được nghỉ, thường là Thứ Bảy, nhưng phải đi làm để bù cho một ngày nghỉ lễ khác.\n"
        "- **Sự kiện:** ngày có việc đặc biệt, như Ngày của Mẹ, Black Friday, World Cup 2014 "
        "và khoảng một tháng sau trận động đất ngày 16/04/2016."
    )
    if "000" not in days.index:
        st.info("Phạm vi đang chọn không có ngày thường để so sánh.")
        return
    base = days.at["000", "avg_y"]
    days = days.loc[[k for k in FLAGS if k != "000" and k in days.index]]
    days = days.assign(
        raw=[safe_lift(v, base) for v in days.avg_y], lift=matched.lift.reindex(days.index)
    )
    main_types = days.loc[[k for k in ("100", "010", "001") if k in days.index]]
    main_types = main_types.dropna(subset=["raw", "lift"])
    if not main_types.empty:
        fig = go.Figure()
        for column, label, color in (
            ("raw", "So gộp", GREY),
            ("lift", "So cùng điều kiện", ACCENT),
        ):
            fig.add_bar(
                name=label,
                x=[FLAGS[k] for k in main_types.index],
                y=main_types[column],
                marker_color=color,
                text=[percent(v) for v in main_types[column]],
                textposition="outside",
                cliponaxis=False,
                hovertemplate="%{x} · " + label + ": %{text}<extra></extra>",
            )
        fig.update_yaxes(visible=False)
        fig.update_layout(
            template=LOOK,
            barmode="group",
            height=310,
            margin={"l": 5, "r": 5, "t": 50, "b": 5},
            legend={"orientation": "h", "y": 1.2},
        )
        st.plotly_chart(fig, width="stretch", theme=None, config={"displayModeBar": False})
        st.caption("Mỗi loại ngày được so với ngày thường, theo hai cách đã giải thích ở đầu trang.")
    if days.empty:
        st.caption("Phạm vi đang chọn chỉ có ngày thường.")
        return
    st.markdown(
        "| Loại ngày | Số ngày | So gộp | So cùng điều kiện |\n|:--|--:|--:|--:|\n"
        + "\n".join(
            f"| {FLAGS[r.Index]} | {number(r.dates, 0)} | {percent(r.raw)} | {percent(r.lift)} |"
            for r in days.itertuples()
        )
    )
    rare = days[days.dates < 10]
    if not rare.empty:
        st.markdown(
            "**Chưa đủ ngày để kết luận:** "
            + ", ".join(f"{FLAGS[r.Index].lower()} ({r.dates} ngày)" for r in rare.itertuples())
            + "."
        )
    if "001" in days.index:
        st.caption(
            "Nhóm sự kiện gộp nhiều việc rất khác nhau, nên con số chung không đúng cho từng sự kiện riêng."
        )


def render_zeros(zeros):
    """Ngành nào hay bán bằng 0, tách phần do cửa hàng chưa bắt đầu bán."""
    by = zeros.groupby("family")[["n", "before", "after"]].sum()
    by = by.assign(early=100 * by.before / by.n, late=100 * by.after / by.n)
    by = by.assign(total=by.early + by.late).sort_values("total", ascending=False)
    names = [NAMES.get(f, f) for f in by.index]
    top = [f"{n.lower()} {number(v, 1)}%" for n, v in zip(names, by.total, strict=True) if v > 0][:3]
    if not top:
        st.caption("Trong phạm vi đang chọn, không có ngày nào bán bằng 0.")
        return
    st.markdown(
        f"Bán bằng 0 nhiều nhất là {', '.join(top)}. Con số là tỷ lệ số dòng có lượng bán bằng 0 của ngành đó. "
        "Có hai lý do khác nhau:"
    )
    opened_late = (zeros.groupby("store_nbr").before.max() > 10).sum()
    late = (
        f" Trong phạm vi đang xem có {opened_late} cửa hàng như vậy, nên ngành nào cũng có một phần bằng 0."
        if opened_late
        else ""
    )
    st.markdown(
        f"- **Cửa hàng chưa bắt đầu bán:** dữ liệu vẫn ghi số 0 cho những ngày trước khi cửa hàng có số bán đầu tiên.{late}\n"
        "- **Cửa hàng đã bán nhưng ngành này bằng 0:** hôm đó không ai mua, cửa hàng không có ngành này, "
        "hoặc cửa hàng đóng cửa như ngày 1/1."
    )
    fig = go.Figure()
    for column, label, color in (
        ("late", "Cửa hàng đã bán, ngành này bằng 0", ACCENT),
        ("early", "Cửa hàng chưa bắt đầu bán", GREY),
    ):
        fig.add_bar(
            name=label,
            x=by[column][::-1],
            y=names[::-1],
            orientation="h",
            marker_color=color,
            customdata=[f"{number(v)}%" for v in by[column][::-1]],
            hovertemplate="%{y} · " + label + ": %{customdata}<extra></extra>",
        )
    fig.add_scatter(
        x=by.total[::-1],
        y=names[::-1],
        mode="text",
        text=[f"{number(v, 1)}%" for v in by.total[::-1]],
        textposition="middle right",
        cliponaxis=False,
        hoverinfo="skip",
        showlegend=False,
    )
    fig.update_xaxes(visible=False, range=[0, 100])
    fig.update_yaxes(type="category", automargin=True)
    fig.update_layout(
        template=LOOK,
        barmode="stack",
        height=max(200, 24 * len(by) + 80),
        margin={"l": 15, "r": 60, "t": 45, "b": 10},
        legend={"orientation": "h", "y": 1, "yanchor": "bottom", "traceorder": "normal"},
    )
    st.plotly_chart(fig, width="stretch", theme=None, config={"displayModeBar": False})
    never = ((zeros.after == zeros.n - zeros.before) & (zeros.after > 0)).sum()
    if never:
        st.caption(
            f"Có {never} cặp cửa hàng và ngành chưa từng bán được gì trong phạm vi này. "
            "Nhiều khả năng cửa hàng đó không bán ngành đó, nhưng dữ liệu không ghi rõ."
        )
    st.caption("Muốn xem riêng một cửa hàng thì chọn cửa hàng đó ở thanh bên.")


def main():
    head = page_head()
    with head:
        st.title("Khuyến mãi và ngày lễ thay đổi gì?")
        answers("Trả lời câu hỏi 1: Quy luật mua sắm")
        lead(
            "Trang này trả lời hai câu riêng: hàng có khuyến mãi bán khác hàng không khuyến mãi bao nhiêu, "
            "và ngày nghỉ lễ bán khác ngày thường bao nhiêu. Mỗi câu được so theo hai cách, vì cách so khác nhau "
            "cho kết quả rất khác nhau."
        )
        presenter_notes(
            [
                "Giải thích hai cách so trước, bằng bảng bánh mì bốn ngày Thứ Bảy. Người nghe hiểu bảng này thì mới đưa hai hình.",
                "Khuyến mãi: so gộp ra hơn 600%, so cùng điều kiện chỉ còn khoảng 9%. So gộp gần giống đem tạp hóa so với sách.",
                "Ngày lễ: gần 19% khi so gộp, gần 13% khi so cùng điều kiện. Một phần vì khoảng một phần ba số dòng nghỉ lễ rơi vào tháng 12, tháng bán mạnh.",
            ],
            [
                (
                    "Vậy khuyến mãi làm tăng bán 9% phải không?",
                    "Chưa kết luận được. Đây là dữ liệu quan sát, không phải thí nghiệm. Và chỉ 35% số dòng khuyến mãi có ngày đối chứng để so.",
                ),
                (
                    "Phần khuyến mãi có lẫn ngày lễ không?",
                    "Có, khoảng 5% số dòng ở cả hai bên. Bỏ hết ngày lễ, ngày làm bù và ngày có sự kiện thì chênh lệch còn khoảng 8%.",
                ),
            ],
        )
    scope, _, show_padding = history_filters()
    padded, missing_days, promo, days, pairs = load_page_data(*scope)
    if show_padding:
        st.caption(
            f"{number(padded, 0)} dòng bù lịch · {missing_days} ngày bù đã loại khỏi chỉ số."
        )
    if pairs.empty:
        st.warning("Không có quan sát hợp lệ. Hãy đổi bộ lọc.")
        return
    promo["lift"] = [safe_lift(r.mean_on, r.mean_off) for r in promo.itertuples()]
    holiday_raw = (
        safe_lift(days.avg_y.get("100"), days.avg_y.get("000"))
        if {"100", "000"} <= set(days.index)
        else None
    )
    promo_matched, holiday_matched = matched_promo(*scope), matched_holiday(*scope)
    mix = mixing(*scope)
    with head:
        conclusion(promo_matched, holiday_matched)
    two_ways(scope, promo.iloc[1:])
    promo_section(scope, promo.iloc[0].lift, promo_matched, mix)
    holiday_section(scope, holiday_raw, holiday_matched, mix)
    how_to_read()
    with card("scope"):
        st.subheader("Quy mô đang xem")
        render_kpis(promo.iloc[0])
    with st.expander("Xem thêm: khuyến mãi theo từng ngành"):
        render_promo(promo.iloc[1:], promo_by_family(*scope), pairs.store_nbr.nunique())
    with st.expander("Xem thêm: nghỉ lễ, làm bù và sự kiện"):
        render_calendar(days, by_day_type(*scope))
    with st.expander("Xem thêm: ngành nào hay có ngày không bán được gì"):
        render_zeros(zero_rows(*scope))


if __name__ == "__main__":
    main()
