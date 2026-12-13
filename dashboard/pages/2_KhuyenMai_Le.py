import plotly.graph_objects as go
import streamlit as st
from common.data import load_page_data
from common.filters import history_filters
from common.formatting import number
from common.metrics import percent, safe_lift

FLAGS = {
    "000": "Ngày thường",
    "100": "Nghỉ lễ",
    "010": "Làm bù",
    "001": "Sự kiện",
    "101": "Nghỉ + sự kiện",
    "110": "Nghỉ + làm bù",
    "011": "Làm bù + sự kiện",
    "111": "Cả ba cờ",
}
BLUE, ORANGE = "#216D63", "#CB692F"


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
        "Chênh lệch khi có KM",
        percent(row.lift),
        help=reason(row)
        or f"TB có KM {number(row.mean_on)} · TB không KM {number(row.mean_off)}",
    )
    d.metric(
        "Tỷ lệ dòng bán bằng 0",
        f"{number(100 * row.zeros / row.n)}%",
        help=f"{number(row.zeros, 0)} / {number(row.n, 0)}",
    )


def render_promo(frame):
    st.subheader("Chênh lệch khuyến mãi theo ngành")
    st.caption(
        "So lượng bán bình quân khi có khuyến mãi với khi không có trong cùng ngành. "
        "Cơ cấu ngành và thời điểm có thể ảnh hưởng đến mức chênh lệch gộp."
    )
    frame = frame.assign(n_off=frame.n - frame.n_on, why=frame.apply(reason, axis=1))
    valid = frame.dropna(subset=["lift"]).sort_values("lift")
    if not valid.empty:
        fig = go.Figure(
            go.Bar(
                x=valid.lift,
                y=valid.family,
                orientation="h",
                marker_color=BLUE,
                text=[percent(v) for v in valid.lift],
                textposition="outside",
                cliponaxis=False,
                customdata=valid[["mean_on", "mean_off", "n_on", "n_off"]].to_numpy(),
                hovertemplate=(
                    "%{y}<br>Có KM %{customdata[0]:,.2f} · %{customdata[2]:,} dòng"
                    "<br>Không KM %{customdata[1]:,.2f} · %{customdata[3]:,} dòng"
                    "<br>Chênh lệch %{x:+.2f}%<extra></extra>"
                ),
            )
        )
        fig.update_xaxes(
            title="Chênh lệch bình quân (%)", zeroline=True, rangemode="tozero"
        )
        fig.update_yaxes(type="category", automargin=True)
        fig.update_layout(
            template="plotly_white",
            separators=",.",
            height=max(200, 30 * len(valid) + 80),
            margin={"l": 15, "r": 115, "t": 10, "b": 40},
        )
        st.plotly_chart(fig, width="stretch", theme=None)
    for why, rows in frame[frame.why != ""].groupby("why"):
        st.caption(f"{why} · {', '.join(rows.family)}")
    with st.expander("Chi tiết khuyến mãi"):
        st.dataframe(
            frame[["family", "n_on", "mean_on", "n_off", "mean_off", "lift", "why"]]
            .rename(
                columns={
                    "family": "Ngành",
                    "n_on": "Dòng có KM",
                    "mean_on": "TB có KM",
                    "n_off": "Dòng không KM",
                    "mean_off": "TB không KM",
                    "lift": "Chênh (%)",
                    "why": "Ghi chú",
                }
            )
            .round(2),
            hide_index=True,
            width="stretch",
        )


def render_calendar(days):
    st.subheader("Ngày đặc biệt so với ngày thường")
    st.caption(
        "Mỗi nhóm chỉ bật một cờ. Ngày thường không bật cờ nào. Các tổ hợp trùng cờ nằm trong bảng chi tiết."
    )
    days = days.rename_axis("Cờ").copy()
    days.insert(0, "Loại ngày", days.index.map(FLAGS))
    if "000" not in days.index:
        st.info("Thiếu ngày thường để so sánh. Xem các mức bán thực tế ở bảng dưới.")
    else:
        fig = go.Figure()
        gaps = []
        for stat, label, color in [
            ("avg_y", "Trung bình", BLUE),
            ("med_y", "Trung vị", ORANGE),
        ]:
            base = days.at["000", stat]
            days[label + " Δ (%)"] = days[stat].map(
                lambda v, base=base: safe_lift(v, base)
            )
            subset = days.loc[[k for k in ("100", "010", "001") if k in days.index]]
            if base <= 0:
                gaps.append(label + " ngày thường bằng 0")
            elif not subset.empty:
                fig.add_bar(
                    name=label,
                    x=subset["Loại ngày"],
                    y=subset[label + " Δ (%)"],
                    marker_color=color,
                    texttemplate="%{y:+.1f}%",
                    textposition="outside",
                    cliponaxis=False,
                    customdata=subset[[stat, "n", "dates"]].to_numpy(),
                    hovertemplate=(
                        "%{x} · " + label + " %{customdata[0]:,.2f}"
                        f"<br>Ngày thường {base:,.2f}"
                        "<br>%{customdata[1]:,} dòng · %{customdata[2]} ngày"
                        "<br>%{y:+.2f}%<extra></extra>"
                    ),
                )
        if fig.data:
            fig.update_layout(
                template="plotly_white",
                separators=",.",
                barmode="group",
                height=350,
                margin={"l": 15, "r": 15, "t": 55, "b": 35},
                yaxis_title="Chênh lệch (%)",
                legend={"orientation": "h", "y": 1.14},
            )
            st.plotly_chart(fig, width="stretch", theme=None)
        absent = [FLAGS[k] for k in ("100", "010", "001") if k not in days.index]
        if absent:
            gaps.append("Thiếu nhóm " + ", ".join(absent))
        if gaps:
            st.caption(" · ".join(gaps))
    with st.expander("Chi tiết lịch và tổ hợp cờ", expanded="000" not in days.index):
        st.dataframe(
            days.rename(
                columns={
                    "n": "Dòng",
                    "dates": "Ngày",
                    "avg_y": "TB",
                    "med_y": "Trung vị",
                }
            ).round(2),
            width="stretch",
        )


def render_heatmap(pairs, labels):
    st.subheader("Tỷ lệ ngày bán bằng 0")
    st.caption(
        "Mỗi ô tính trên số ngày quan sát của một cửa hàng và một ngành. Ô trống là thiếu dữ liệu."
    )
    pairs = pairs.assign(rate=100 * pairs.zeros / pairs.n)
    rates = pairs.pivot(index="store_nbr", columns="family", values="rate")
    if len(pairs) == 1:
        row = pairs.iloc[0]
        st.write(f"**{number(row.rate)}%** · {row.zeros} / {row.n} ngày")
    hover = pairs.assign(
        detail=[
            f"{labels[r.store_nbr]}<br>{r.family}<br>{r.zeros:,} / {r.n:,} ngày · {number(r.rate)}%"
            for r in pairs.itertuples()
        ]
    ).pivot(index="store_nbr", columns="family", values="detail")
    fig = go.Figure(
        go.Heatmap(
            z=rates.to_numpy(),
            x=rates.columns.tolist(),
            y=[f"#{i}" for i in rates.index],
            text=hover.to_numpy(),
            hovertemplate="%{text}<extra></extra>",
            hoverongaps=False,
            zmin=0,
            zmax=100,
            colorscale="Teal",
            colorbar={"ticksuffix": "%"},
            xgap=1,
            ygap=1,
        )
    )
    fig.update_yaxes(autorange="reversed", type="category", dtick=1)
    fig.update_xaxes(
        type="category", tickangle=-65 if len(rates.columns) > 4 else 0, automargin=True
    )
    fig.update_layout(
        template="plotly_white",
        separators=",.",
        height=max(310, 21 * len(rates) + 220),
        margin={"l": 45, "r": 10, "t": 15, "b": 50},
        plot_bgcolor="#ddd",
    )
    st.plotly_chart(fig, width="stretch", theme=None)
    with st.expander("Chi tiết theo cửa hàng và ngành"):
        st.dataframe(
            pairs.rename(
                columns={
                    "store_nbr": "CH",
                    "family": "Ngành",
                    "n": "Ngày quan sát",
                    "zeros": "Ngày bán bằng 0",
                    "rate": "Tỷ lệ (%)",
                }
            ).round(2),
            hide_index=True,
            width="stretch",
        )


def main():
    st.title("Khuyến mãi và ngày lễ")
    scope, labels, show_padding = history_filters()
    padded, missing_days, promo, days, pairs = load_page_data(*scope)
    if show_padding:
        st.caption(
            f"{number(padded, 0)} dòng bù lịch · {missing_days} ngày bù đã loại khỏi chỉ số."
        )
    if pairs.empty:
        st.warning("Không có quan sát hợp lệ. Hãy đổi bộ lọc.")
        return
    promo["lift"] = [safe_lift(r.mean_on, r.mean_off) for r in promo.itertuples()]
    render_kpis(promo.iloc[0])
    st.divider()
    render_promo(promo.iloc[1:])
    render_calendar(days)
    render_heatmap(pairs, labels)


if __name__ == "__main__":
    main()
