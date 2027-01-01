"""Thử làm quản lý cửa hàng: nhập hàng đang có, xem ngày hết hàng và số nên đặt thêm."""

import math

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from common.look import ACCENT, INK, LOOK
from common import reorder
from common.data import load_filter_metadata, warehouse
from common.families import NAMES
from common.forecast import load_core_families
from common.formatting import number
from common.ui import answers, card, controls, lead, page_head, presenter_notes, tile

DEFAULT_FAMILIES = ["GROCERY I", "PRODUCE", "DAIRY", "BEVERAGES"]
NORMAL = "Tuần bình thường"
# Tên ví dụ: (hàng trong kho so với lượng bán 7 ngày gần nhất, mặt hàng khuyến mãi thêm, lời giải thích)
SCENARIOS = {
    "Kho gần cạn": (1 / 7, 0, "hàng trong kho chỉ bằng khoảng 1 ngày bán"),
    NORMAL: (1 / 2, 0, "hàng trong kho bằng khoảng nửa tuần bán"),
    "Sắp khuyến mãi lớn": (
        1 / 2,
        20,
        "hàng trong kho bằng khoảng nửa tuần bán, mỗi ngành thêm tối đa 20 mặt hàng khuyến mãi mỗi ngày",
    ),
}
STOCK, PROMO = "Hàng đang có", "Thêm hoặc bớt mỗi ngày"
WEEKDAYS = ["T2", "T3", "T4", "T5", "T6", "T7", "CN"]
CALENDAR = [1.25, 6, 1.1]  # bề rộng cột: ô nhập, 16 ngày, số nên đặt


def day(value):
    return f"{value:%d/%m}"


def table(header, align, rows):
    lines = ["| " + " | ".join(header) + " |", "|" + "|".join(align) + "|"]
    lines += ["| " + " | ".join(row) + " |" for row in rows]
    st.markdown("\n".join(lines))


def sync_store(store):
    """Đổi cửa hàng thì bỏ số cũ và điền lại số ví dụ của cửa hàng mới."""
    state = st.session_state
    if state.get("shop_store") != store:
        state.shop_store = store
        state.shop_inputs = {}
        state.shop_version = state.get("shop_version", 0) + 1
        state.shop_scenario = state.get("shop_scenario") or NORMAL
        state.pop("shop_own", None)


def pick_example():
    """Chọn một ví dụ thì thay số. Bấm lại ví dụ đang chọn thì số quay về như trước khi chọn."""
    state = st.session_state
    current, picked = state.shop_scenario, state.shop_example
    if picked:
        if current is None:
            state.shop_own = state.shop_inputs
        state.shop_scenario, state.shop_inputs = picked, {}
    elif own := state.pop("shop_own", None):
        state.shop_scenario, state.shop_inputs = None, own
    elif current == NORMAL:
        state.shop_scenario = None  # đang là số điền sẵn ban đầu nên không có gì để quay về
        return
    else:
        state.shop_scenario, state.shop_inputs = NORMAL, {}
    state.shop_version += 1


def use_own_numbers():
    """Người xem đã sửa số nên không còn đúng ví dụ nào."""
    st.session_state.shop_scenario = None
    st.session_state.pop("shop_own", None)


def load_inputs(store, families):
    """Số đang dùng của từng ngành. Số đã gõ được giữ lại khi thêm hoặc bớt ngành."""
    state = st.session_state
    share, extra, _ = SCENARIOS[state.shop_scenario or NORMAL]
    sold = reorder.last_week_sales(store)
    for family in families:
        state.shop_inputs.setdefault(family, {STOCK: round(sold[family] * share), PROMO: extra})
    return state.shop_inputs


def save_stock(family, key):
    value = reorder.read_count(st.session_state[key])
    saved = st.session_state.shop_inputs[family]
    if value is None:
        st.session_state.shop_unreadable = NAMES[family]
    elif value != saved[STOCK]:
        saved[STOCK] = value
        use_own_numbers()


def example_picker():
    """Ba ví dụ có sẵn. Nút đang chọn được tô màu."""
    st.session_state.shop_example = st.session_state.shop_scenario
    st.segmented_control(
        "Thử nhanh với số ví dụ", list(SCENARIOS), key="shop_example", on_change=pick_example
    )


def example_note():
    name = st.session_state.shop_scenario
    if name:
        text = (
            f"Đang dùng số ví dụ “{name}”: {SCENARIOS[name][2]}. "
            "Bấm lại nút này để bỏ chọn."
        )
    else:
        text = "Không chọn số ví dụ nào. Web đang tính theo số trong các ô ở trên."
    st.caption(text + " Bạn có thể bấm vào ô để sửa số. Ô trống tính là 0.")


def promo_table(store, families, inputs):
    """Bảng thêm bớt khuyến mãi. Ghi thẳng số mới vào `inputs`."""
    state = st.session_state
    key = f"shop_editor_{state.shop_version}_{'_'.join(families)}"
    if key not in state or state.get("shop_base_key") != key:
        state.shop_base_key = key
        state.shop_base = [inputs[f][PROMO] for f in families]
    schedule = reorder.store_schedule(store).groupby("family").onpromotion
    low, high = schedule.min(), schedule.max()
    ceiling = reorder.promo_ceiling(store)
    sample = families[0]
    st.markdown(
        "Dùng khi muốn biết: nếu khuyến mãi nhiều hơn thì cần đặt thêm bao nhiêu hàng? "
        f"Số trong cột “{PROMO}” là **số mặt hàng được khuyến mãi**, không phải phần trăm giảm giá.\n\n"
        f"Ví dụ {NAMES[sample]} đang có sẵn {low[sample]:.0f}–{high[sample]:.0f} mặt hàng khuyến mãi mỗi ngày. "
        "Gõ 5 là mỗi ngày thêm 5 mặt hàng nữa, gõ −5 là bớt 5, để 0 là giữ nguyên lịch."
    )
    edited = st.data_editor(
        pd.DataFrame(
            {
                "Ngành hàng": [f"{NAMES[f]} ({f})" for f in families],
                "Lịch có sẵn": [f"{low[f]:.0f}–{high[f]:.0f} mỗi ngày" for f in families],
                PROMO: state.shop_base,
                "Cao nhất từng có": [int(ceiling[f]) for f in families],
            },
            index=families,
        ),
        key=key,
        on_change=use_own_numbers,
        hide_index=True,
        width="stretch",
        disabled=["Ngành hàng", "Lịch có sẵn", "Cao nhất từng có"],
        column_config={
            PROMO: st.column_config.NumberColumn(
                step=1,
                help="Bấm vào ô để gõ. Số mặt hàng khuyến mãi thêm mỗi ngày so với lịch có sẵn, số âm là bớt.",
            ),
            "Cao nhất từng có": st.column_config.NumberColumn(
                help="Số mặt hàng khuyến mãi nhiều nhất trong một ngày, 12 tháng gần nhất."
            ),
        },
    )
    above = [NAMES[f] for f in families if high[f] > ceiling[f]]
    if above:
        st.caption(
            f"{', '.join(above)}: lịch có sẵn đã có ngày vượt mức cao nhất từng có. "
            "Những ngày đó giữ nguyên, không cộng thêm."
        )
    for family in families:
        value = edited.at[family, PROMO]
        inputs[family][PROMO] = 0 if pd.isna(value) else int(value)


def conclusion(sheet, delivery):
    orders = sheet[sheet.order > 0]
    if orders.empty:
        return f"Chưa cần đặt thêm ngành nào cho tới hết {day(delivery)}."
    text = f"Nên đặt thêm {len(orders)} trên {len(sheet)} ngành."
    early = orders[orders.run_out.notna() & (orders.run_out <= delivery)]
    if early.empty:
        return text + " Hàng đang có đủ cho mức dự kiến bán, phần đặt thêm là để dự phòng."
    first = early.sort_values(["run_out", "order"], ascending=[True, False]).iloc[0]
    same_day = early[early.run_out == first.run_out]
    if len(same_day) > 1:
        return (
            f"{text} {len(same_day)} ngành cùng dự kiến hết hàng ngày {day(first.run_out)}, "
            f"trong đó {NAMES[first.family]} cần đặt nhiều nhất."
        )
    return (
        f"{text} {NAMES[first.family]} cần gấp nhất, "
        f"dự kiến hết hàng ngày {day(first.run_out)}."
    )


def day_columns(cells, days):
    """16 cột ngày. Ngày sau chuyến giao kế tiếp thì mờ đi."""
    return "".join(
        f'<div class="day{" after" if i >= days else ""}{" edge" if i == days - 1 else ""}"{attrs}>{body}</div>'
        for i, (attrs, body) in enumerate(cells)
    )


def date_header():
    cells = []
    for date in pd.date_range(reorder.FIRST_DAY, reorder.LAST_DAY):
        weekend = ' class="weekend"' if date.dayofweek >= 5 else ""
        cells.append(f"<div{weekend}>{WEEKDAYS[date.dayofweek]}<br>{date.day}</div>")
    return f'<div class="days dates">{"".join(cells)}</div>'


def stock_bars(daily, stock, days):
    """Chiều cao là lượng bán dự kiến, phần tô đặc là phần kho còn đáp ứng được."""
    cover, top = reorder.daily_cover(daily, stock), max(daily.max(), 1e-9)
    cells = []
    for date, value in daily.items():
        filled = 100 * cover[date]
        tip = f"{day(date)}: dự kiến bán {number(value, 0)}, kho đáp ứng {number(filled, 0)}%"
        cells.append(
            (
                f' title="{tip}"',
                f'<div class="bar" style="height:{100 * value / top:.1f}%">'
                f'<div class="fill" style="height:{filled:.1f}%"></div></div>',
            )
        )
    return f'<div class="days bars">{day_columns(cells, days)}</div>'


def render_calendar(forecast, sheet, days, delivery):
    """Lịch hết hàng: mỗi ngành một hàng, ngành cạn trước nằm trên."""
    with st.container(key="stock_calendar"):
        left, middle, right = st.columns(CALENDAR, vertical_alignment="bottom")
        left.html('<div class="calendar-head">Đang có trong kho</div>')
        middle.html(date_header())
        right.html('<div class="calendar-head right">Nên đặt thêm</div>')
        for row in sheet.sort_values(["run_out", "order"], ascending=[True, False]).itertuples():
            daily = forecast[forecast.family == row.family].set_index("date").p.sort_index()
            key = f"shop_stock_{row.family}"
            st.session_state[key] = number(row.stock, 0)
            with st.container(key=f"calendar_row_{row.Index}"):
                left, middle, right = st.columns(CALENDAR, vertical_alignment="center")
                left.text_input(
                    NAMES[row.family], key=key, on_change=save_stock, args=(row.family, key)
                )
                middle.html(stock_bars(daily, row.stock, days))
                until = "đủ tới 31/08" if pd.isna(row.run_out) else f"hết ngày {day(row.run_out)}"
                right.html(
                    f'<div class="to-order{"" if row.order else " none"}">'
                    f"<strong>{number(row.order, 0)}</strong><span>{until}</span></div>"
                )
        st.html(
            '<div class="calendar-key"><span><i class="full"></i>Dự kiến bán, kho còn đủ</span>'
            '<span><i></i>Dự kiến bán, kho đã hết</span>'
            f'<span><i class="line"></i>Hết {day(delivery)} là tới chuyến giao kế tiếp</span>'
            "<span>Chiều cao tính riêng từng ngành</span></div>"
        )
    wrong = st.session_state.pop("shop_unreadable", None)
    if wrong:
        st.warning(f"{wrong}: ô này chỉ nhận số, ví dụ 62.000. Web giữ lại số cũ.")


def whole_buffer(row):
    """Dự phòng làm tròn sao cho dự kiến + dự phòng − đang có đúng bằng số nên đặt."""
    return math.ceil(row.need) - round(row.expected)


def download_sheet(sheet, store, delivery):
    export = pd.DataFrame(
        {
            "Cửa hàng": store,
            "Ngành hàng": [f"{NAMES[f]} ({f})" for f in sheet.family],
            "Đủ bán tới ngày": f"{delivery:%d/%m/%Y}",
            "Dự kiến bán": sheet.expected.round().astype(int),
            "Dự phòng": [whole_buffer(r) for r in sheet.itertuples()],
            "Đang có": sheet.stock.round().astype(int),
            "Nên đặt thêm": sheet.order,
            "Hết hàng ngày": [
                "đủ tới 31/08/2017" if pd.isna(d) else f"{d:%d/%m/%Y}"
                for d in sheet.run_out
            ],
        }
    )
    st.download_button(
        "Tải phiếu đặt hàng (CSV)",
        export.to_csv(index=False).encode("utf-8-sig"),
        file_name=f"phieu_dat_hang_cua_hang_{store}.csv",
        mime="text/csv",
        type="primary",
    )


@card("sheet")
def render_sheet(sheet, label, days, delivery):
    st.subheader("Phiếu đặt hàng")
    st.markdown(
        f"{label}. Lập tối 15/08/2017. Hàng phải đủ bán từ 16/08 tới hết {day(delivery)} ({days} ngày)."
    )
    formula = "**Nên đặt thêm = Dự kiến bán + Dự phòng − Đang có.**"
    top = sheet.loc[sheet.order.idxmax()]
    if top.order:
        formula += (
            f" Ví dụ {NAMES[top.family]}: {number(top.expected, 0)} + {number(whole_buffer(top), 0)} "
            f"− {number(top.stock, 0)} = {number(top.order, 0)}."
        )
    st.markdown(formula)
    table(
        ["Ngành hàng", "Dự kiến bán", "Dự phòng", "Đang có", "Nên đặt thêm", "Hết hàng ngày"],
        [":--", "--:", "--:", "--:", "--:", "--:"],
        [
            [
                NAMES[r.family],
                number(r.expected, 0),
                number(whole_buffer(r), 0),
                number(r.stock, 0),
                f"**{number(r.order, 0)}**",
                "đủ tới 31/08" if pd.isna(r.run_out) else day(r.run_out),
            ]
            for r in sheet.itertuples()
        ],
    )
    st.caption(
        "Dự phòng là phần trữ dư, phòng khi khách mua nhiều hơn dự báo. Đang có nhiều hơn mức cần thì số nên đặt là 0. "
        "Hết hàng ngày là ngày kho cạn nếu không đặt thêm gì. Đơn vị là sản phẩm, riêng hàng cân là kg."
    )


def figure_layout(fig, height):
    fig.update_layout(
        template=LOOK,
        separators=",.",
        height=height,
        margin={"l": 10, "r": 15, "t": 30, "b": 10},
        xaxis_tickformat="%d/%m",
        yaxis_tickformat=",.0f",
        yaxis_rangemode="tozero",
        hovermode="x unified",
        legend={"orientation": "h", "y": 1.14},
    )
    st.plotly_chart(fig, width="stretch", theme=None, config={"displayModeBar": False})


def render_promo_change(base, planned, inputs, families, days):
    changed = [f for f in families if inputs[f][PROMO]]
    if not changed:
        return
    with card("promo_change"):
        st.subheader("Đổi khuyến mãi thì lượng bán thay đổi bao nhiêu?")
        st.markdown(
            "Lịch gốc là lịch khuyến mãi có sẵn trong dữ liệu. Lịch mới là lịch gốc cộng hoặc trừ số mặt hàng bạn đã nhập. "
            f"Bảng so tổng lượng bán dự kiến trong {days} ngày theo hai lịch."
        )
        last = reorder.FIRST_DAY + pd.Timedelta(days=days - 1)
        total = [
            d[d.date <= last].groupby("family")[["p", "onpromotion"]].sum()
            for d in (base, planned)
        ]
        rows, capped = [], []
        for family in changed:
            before, after = total[0].loc[family], total[1].loc[family]
            real = (after.onpromotion - before.onpromotion) / days
            rows.append(
                [
                    NAMES[family],
                    f"{real:+.1f}".replace(".", ","),
                    number(before.p, 0),
                    number(after.p, 0),
                    f"{100 * (after.p / before.p - 1):+.1f}%".replace(".", ","),
                ]
            )
            if abs(real - inputs[family][PROMO]) > 0.05:
                capped.append(NAMES[family])
        table(
            ["Ngành hàng", "Mặt hàng khuyến mãi thay đổi mỗi ngày", "Dự kiến bán, lịch gốc", "Dự kiến bán, lịch mới", "Chênh lệch"],
            [":--", "--:", "--:", "--:", "--:"],
            rows,
        )
        if capped:
            st.caption(
                f"{', '.join(capped)}: số thay đổi thật khác số bạn nhập, vì web giữ tổng số mặt hàng khuyến mãi "
                "từ 0 tới mức cao nhất cửa hàng từng có trong 12 tháng gần nhất."
            )
        st.caption(
            "Chênh lệch thường nhỏ vì mô hình dựa nhiều nhất vào lượng bán trước đó. "
            "Đây là dự báo của mô hình, không chứng minh khuyến mãi làm bán tăng hay giảm."
        )


@card("last_time")
def render_last_time(store, families, days, level):
    st.subheader("Lần trước dự báo có sát không?")
    st.markdown(
        "Chưa có số bán thật của 16–31/08/2017 để chấm phiếu trên. Vì vậy trang này kiểm lại trên 16 ngày ngay trước đó, "
        "31/07–15/08/2017, lúc đã có số bán thật. Chọn ngành để xem:"
    )
    family = st.segmented_control(
        "Ngành",
        families,
        default=families[0],
        required=True,
        format_func=lambda f: NAMES[f],
        label_visibility="collapsed",
    )
    data = reorder.load_predictions()
    data = data[
        (data.split_name == "local_test")
        & (data.store_nbr == store)
        & (data.family == family)
    ].sort_values("date")
    real, guess = data.y_true.sum(), data.y_pred.sum()
    text = (
        f"- **Dự báo:** {NAMES[family]} ở cửa hàng này được dự báo bán {number(guess, 0)}, "
        f"bán thật {number(real, 0)}."
    )
    if real > 0:
        gap = 100 * (guess / real - 1)
        text += f" Tổng 16 ngày, dự báo {'cao' if gap >= 0 else 'thấp'} hơn {number(abs(gap), 1)}%."
    first = data.head(days)
    need = first.y_pred.sum() * reorder.safety_factors(days, level)[family]
    sold = first.y_true.sum()
    text += (
        f"\n- **Nhập hàng:** nếu lúc đó chuẩn bị theo cách của phiếu này cho {days} ngày đầu thì có "
        f"{number(need, 0)}, khách mua {number(sold, 0)}, "
        + ("tức là đủ hàng." if sold <= need else f"tức là thiếu {number(sold - need, 0)}.")
    )
    st.markdown(text)
    fig = go.Figure()
    for column, name, color in (
        ("y_pred", "Dự báo", ACCENT),
        ("y_true", "Bán thật", INK),
    ):
        fig.add_scatter(
            x=data.date,
            y=data[column],
            name=name,
            mode="lines+markers",
            line={"color": color, "width": 2.4},
            hovertemplate="%{y:,.0f}<extra>" + name + "</extra>",
        )
    figure_layout(fig, 290)
    st.caption(
        "Lượng bán mỗi ngày của ngành đang chọn tại cửa hàng này. Hai đường càng sát nhau thì dự báo càng đúng. "
        "Đường đen cao hơn đường xanh là ngày khách mua nhiều hơn dự báo."
    )


def render_limits(sheet, days, level_name, families):
    with card("limits"):
        st.subheader("Phiếu này đáng tin tới đâu?")
        rates = {
            name: reorder.measured_rates(days, level, families)
            for name, level in reorder.LEVELS.items()
        }
        enough, bare, _ = rates[level_name]
        st.markdown(
            f"Nhóm thử lại cách đặt hàng này trên 31/07–15/08/2017, với 10 ngành bán chạy nhất ở 54 cửa hàng, {days} ngày đầu. "
            f"Ở mức “{level_name}” đang chọn, {number(enough, 1)}% số cặp cửa hàng và ngành đủ hàng, "
            f"{number(100 - enough, 1)}% còn lại bị thiếu."
        )
        rows = [["Nhập đúng bằng dự báo, không dự phòng", "0%", f"{number(bare, 1)}%"]]
        for name, (share, _, buffer) in rates.items():
            mark = "**" if name == level_name else ""
            rows.append(
                [f"{mark}{v}{mark}" for v in (f"Mức “{name}”", f"{number(buffer, 1)}%", f"{number(share, 1)}%")]
            )
        table(["Cách nhập hàng", "Nhập thêm trung bình", "Đủ hàng"], [":--", "--:", "--:"], rows)
        week, full = (
            number(reorder.measured_rates(n, reorder.LEVELS["Vừa phải"], families)[2], 1)
            for n in (7, 16)
        )
        st.caption(
            f"Mức dự trữ thay đổi theo số ngày: với mức “Vừa phải”, nhập cho 7 ngày cần thêm trung bình {week}%, "
            f"cho 16 ngày là {full}%. Trang Bài toán dùng mức “Vừa phải” cho 16 ngày."
        )
        with tile("limits"):
            st.markdown(
                "**Những điều phiếu này chưa làm được:**\n"
                "- **Từng món hàng:** dự báo tính theo ngành hàng, không theo từng món như “sữa 1 lít”.\n"
                "- **Cửa hàng mới:** chỉ dùng cho 54 cửa hàng có sẵn. Cửa hàng mới chưa có lịch sử bán nên không dự báo được.\n"
                "- **Ngày hôm nay:** chỉ dự báo 16–31/08/2017, không phải hôm nay ngoài đời. Chưa có số bán thật của giai đoạn này để chấm.\n"
                "- **Tồn kho thật:** dữ liệu gốc không có tồn kho. Hàng đang có là số ví dụ hoặc số bạn nhập."
            )
    with st.expander("Xem thêm: hàng dự phòng tính thế nào?"):
        top = sheet.loc[sheet.expected.idxmax()]
        factor = top.need / top.expected if top.expected > 0 else 1.0
        st.markdown(
            "**Bước 1. Xem trước đây dự báo thiếu bao nhiêu.** Lấy hai đợt thi thử 29/06–14/07 và 15/07–30/07/2017. "
            "Với mỗi ngành, chia tổng bán thật cho tổng dự báo ở từng cửa hàng. Ra 1,10 nghĩa là bán nhiều hơn dự báo 10%.\n\n"
            "**Bước 2. Chọn hệ số.** “Vừa phải” lấy mức cao hơn 80% số trường hợp đó, “Cao” lấy mức cao hơn 90%. "
            "Hệ số không bao giờ nhỏ hơn 1.\n\n"
            "**Bước 3. Nhân với dự kiến bán.** "
            f"Ví dụ {NAMES[top.family]} trong phiếu trên có hệ số {number(factor, 3)}, tức là dự phòng thêm "
            f"{number(100 * (factor - 1), 1)}% so với dự kiến bán. Trừ hàng đang có thì ra số nên đặt thêm, làm tròn lên.\n\n"
            "**Vì sao khác trang Kết quả?** Khoảng thấp–cao ở đó tính cho từng ngày riêng lẻ, còn ở đây cần "
            "tổng của nhiều ngày, nên hai trang ra số dự phòng khác nhau.\n\n"
            "**Dữ liệu đã dùng.** Mô hình học tới 30/07/2017, còn số bán đưa vào để dự báo thì lấy tới 15/08/2017. "
            "16 ngày dùng để thử lại là giai đoạn nhóm đã xem khi phân tích lỗi mô hình, nên tỷ lệ đủ hàng ở trên "
            "không phải kết quả của một bài thi kín."
        )


def main():
    with page_head():
        st.title("Hàng trong kho đủ tới ngày nào?")
        answers("Trả lời phần sau câu hỏi 4: nên dự trữ thêm bao nhiêu")
        lead(
            "Tối 15/08/2017, bạn quản lý một cửa hàng. Gõ số hàng còn trong kho vào ô dưới tên ngành."
        )
        presenter_notes(
            [
                "Mời một người trong lớp chọn cửa hàng và gõ số hàng đang có.",
                "Mỗi cột là một ngày. Cột tô đặc là kho còn đủ bán, cột rỗng là đã hết hàng. Bấm “Kho gần cạn” để thấy cột rỗng nhiều lên, bấm lại để bỏ, rồi đổi mức an toàn từ Vừa phải sang Cao để thấy số đặt tăng.",
                "Kéo xuống phần “Lần trước dự báo có sát không?”, để cho thấy nhóm không giấu chỗ dự báo lệch.",
            ],
            [
                (
                    "Sao thêm khuyến mãi mà dự báo tăng ít vậy?",
                    "Mô hình chủ yếu dựa vào lượng bán trước đó. Nhóm giữ nguyên phản ứng này, không chỉnh cho đẹp.",
                )
            ],
        )
    missing = reorder.missing_files()
    if missing:
        st.info("Chưa chạy được trang này vì thiếu file: " + ", ".join(missing))
        return

    _, _, labels, _ = load_filter_metadata(*warehouse())
    stores = list(labels)
    with card("stock"):
        with controls():
            left, middle, right = st.columns([1.5, 1.3, 1])
        store = left.selectbox(
            "Cửa hàng",
            stores,
            index=stores.index(44) if 44 in stores else 0,
            format_func=lambda s: f"Cửa hàng {s}, {labels[s].split(' — ')[1].rsplit(' (', 1)[0]}",
        )
        days = middle.segmented_control(
            "Số ngày tới chuyến giao kế tiếp",
            reorder.HORIZONS,
            default=7,
            required=True,
            format_func=lambda n: f"{n} ngày",
        )
        sync_store(store)
        level_name = right.segmented_control(
            "Mức an toàn",
            list(reorder.LEVELS),
            default="Vừa phải",
            required=True,
            help="Mức Cao trữ dư nhiều hơn để ít bị thiếu hơn.",
        )
        level = reorder.LEVELS[level_name]
        label = f"Cửa hàng {store}, {labels[store].split(' — ')[1].rsplit(' (', 1)[0]}"
        core = load_core_families()
        top = st.container()
        with st.container(horizontal=True, vertical_alignment="bottom", key="shop_actions"):
            example_picker()
            download = st.container(width="content")
        example_note()
        with st.expander("Tùy chỉnh thêm: đổi ngành hàng, thử thêm khuyến mãi"):
            st.markdown("**1. Chọn ngành hàng muốn xem**")
            families = st.multiselect(
                "Ngành hàng cần xem",
                core,
                default=DEFAULT_FAMILIES,
                format_func=lambda f: NAMES[f],
                placeholder="Chọn ít nhất một ngành",
                label_visibility="collapsed",
            )
            if families:
                inputs = load_inputs(store, families)
                st.markdown("**2. Thử thêm hoặc bớt khuyến mãi**")
                promo_table(store, families, inputs)
    if not families:
        top.warning("Chọn ít nhất một ngành hàng để lập phiếu.")
        return

    extra = tuple((f, inputs[f][PROMO]) for f in families if inputs[f][PROMO])
    base = reorder.store_forecast(store)
    planned = reorder.store_forecast(store, extra) if extra else base
    factors = reorder.safety_factors(days, level)
    sheet = reorder.order_sheet(planned, {f: inputs[f][STOCK] for f in families}, factors, days)
    delivery = reorder.FIRST_DAY + pd.Timedelta(days=days - 1)

    with top:
        st.html(f'<p class="answer">{conclusion(sheet, delivery)}</p>')
        render_calendar(planned, sheet, days, delivery)
    with download:
        download_sheet(sheet, store, delivery)
    render_promo_change(base, planned, inputs, families, days)
    render_sheet(sheet, label, days, delivery)
    render_last_time(store, families, days, level)
    render_limits(sheet, days, level_name, tuple(core))


main()
