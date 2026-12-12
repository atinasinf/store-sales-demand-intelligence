"""DA-07 · Khuyến mãi, lịch đặc biệt và ngày bán bằng 0. TV1 / review TV2."""

from pathlib import Path

import duckdb
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

st.set_page_config(page_title="Khuyến mãi & Ngày lễ | Store Sales", page_icon="🎯", layout="wide")

DB = Path("data/warehouse/store_sales.duckdb")
MART = "gold.mart_kpi_daily"
FACT = "gold.fact_sales_daily"
FLAGS = {"000": "Ngày thường", "100": "Nghỉ lễ", "010": "Làm bù", "001": "Sự kiện",
         "101": "Nghỉ + sự kiện", "110": "Nghỉ + làm bù", "011": "Làm bù + sự kiện",
         "111": "Cả ba cờ"}
BLUE, ORANGE = "#316DA1", "#C05A17"


@st.cache_data(ttl=3600)
def load_filter_metadata(path, version):
    with duckdb.connect(path, read_only=True) as con:
        tables = {r[0] for r in con.execute(
            "SELECT table_name FROM information_schema.tables WHERE table_schema='gold'"
        ).fetchall()}
        source = MART if "mart_kpi_daily" in tables else FACT
        stores = "gold.mart_store_profile" if "mart_store_profile" in tables else "gold.dim_store"
        bounds = con.execute(f"SELECT min(date_key), max(date_key) FROM {source}").fetchone()
        labels = {n: f"CH #{n} — {city} ({kind})" for n, city, kind in con.execute(
            f"SELECT store_nbr, city, store_type FROM {stores} ORDER BY store_nbr"
        ).fetchall()}
        families = [r[0] for r in con.execute(f"SELECT DISTINCT family FROM {source} ORDER BY 1").fetchall()]
    return source, bounds, labels, families


def reset_filters():
    for key in ("ss_filters", "da07_dates", "da07_stores", "da07_families", "da07_exclude"):
        st.session_state.pop(key, None)


def render_filters(bounds, labels, families):
    state = st.session_state
    saved = state.get("ss_filters", {})
    lo, hi = bounds
    dates = tuple(saved.get(k, default) for k, default in (("start_date", lo), ("end_date", hi)))
    if not lo <= dates[0] <= dates[1] <= hi:
        dates = bounds
    for name, options in (("stores", labels), ("families", families)):
        key = "da07_" + name
        valid = [v for v in state.get(key, saved.get(name, [])) if v in options]
        if key not in state or state[key] != valid:
            state[key] = valid
    state.setdefault("da07_exclude", saved.get("exclude_missing", True))
    with st.sidebar:
        st.header("Bộ lọc khuyến mãi & lễ")
        selected = st.date_input("Khoảng thời gian", value=dates, min_value=lo, max_value=hi,
                                 key="da07_dates")
        stores = st.multiselect("Cửa hàng (store_nbr)", list(labels), format_func=labels.get,
                                placeholder=f"Tất cả {len(labels)} cửa hàng", key="da07_stores")
        groups = st.multiselect("Ngành hàng (family)", families, key="da07_families",
                                placeholder=f"Tất cả {len(families)} ngành hàng")
        exclude = st.checkbox("Loại trừ ngày bù lịch", key="da07_exclude",
                              help="Bỏ chọn để xem số dòng bù. Các tỷ lệ luôn dùng ngày quan sát.")
        st.button("Đặt lại bộ lọc", on_click=reset_filters, width="stretch")
    start, end = (selected[0], selected[-1]) if selected else bounds
    if start > end:
        st.warning("Hãy chọn ngày bắt đầu trước hoặc bằng ngày kết thúc.")
        st.stop()
    state.ss_filters = dict(start_date=start, end_date=end, stores=stores,
                            families=groups, exclude_missing=exclude)
    return start, end, tuple(sorted(stores)), tuple(sorted(groups)), exclude


def build_filtered_query(source, start, end, stores, groups):
    where = ["f.date_key BETWEEN ? AND ?"]
    args = [start, end]
    name = "f.family" if source == MART else "p.family_name"
    for column, values in (("f.store_nbr", stores), (name, groups)):
        if values:
            where.append(f"{column} IN ({', '.join('?' for _ in values)})")
            args.extend(values)
    joins = "" if source == MART else """
        JOIN gold.dim_product_family p ON f.family_id = p.family_id
        LEFT JOIN gold.dim_holiday_store_daily h
          ON f.date_key = h.date_key AND f.store_nbr = h.store_nbr"""
    alias = "f" if source == MART else "h"
    return f"""
        SELECT f.date_key, f.store_nbr, {name} AS family, f.sales, f.is_missing_day,
               f.onpromotion > 0 AS promo,
               concat(coalesce({alias}.is_holiday_off,0), coalesce({alias}.is_work_day,0),
                      coalesce({alias}.is_event,0)) AS flags
        FROM {source} f {joins} WHERE {' AND '.join(where)}
    """, args


@st.cache_data(ttl=3600, max_entries=48)
def load_page_data(path, version, source, start, end, stores, groups):
    sql, args = build_filtered_query(source, start, end, stores, groups)
    with duckdb.connect(path, read_only=True) as con:
        # TEMP chỉ tồn tại trong phiên. DuckDB tổng hợp trước khi chuyển sang pandas.
        con.execute("CREATE TEMP TABLE scope AS " + sql, args)
        padded = con.execute("SELECT countif(is_missing_day) FROM scope").fetchone()[0]
        promo = con.execute("""
            SELECT family, grouping(family) AS overall, count(*) AS n,
                   count(*) FILTER (promo) AS n_on, count(*) FILTER (sales=0) AS zeros, sum(sales) AS volume,
                   avg(sales) FILTER (promo) AS mean_on, avg(sales) FILTER (NOT promo) AS mean_off
            FROM scope WHERE NOT is_missing_day GROUP BY GROUPING SETS ((family), ())
            ORDER BY overall DESC, family
        """).df()
        days = con.execute("""
            SELECT flags, count(*) AS n, count(DISTINCT date_key) AS dates,
                   avg(sales) AS avg_y, median(sales) AS med_y
            FROM scope WHERE NOT is_missing_day GROUP BY flags ORDER BY flags
        """).df().set_index("flags")
        pairs = con.execute("""
            SELECT store_nbr, family, count(*) AS n, count(*) FILTER (sales=0) AS zeros
            FROM scope WHERE NOT is_missing_day GROUP BY ALL ORDER BY store_nbr, family
        """).df()
    return padded or 0, promo, days, pairs


def safe_lift(value, base):
    if pd.isna(base) or pd.isna(value) or base <= 0:
        return None
    return 100 * (value / base - 1)


def percent(value):
    return "—" if pd.isna(value) else f"{value:+,.2f}%"


def reason(row):
    if not row.n_on:
        return "Không có khuyến mãi"
    if row.n_on == row.n:
        return "Thiếu nhóm không khuyến mãi"
    return "Mức nền bằng 0" if row.mean_off == 0 else ""


def render_kpis(row):
    a, b, c, d = st.columns(4)
    a.metric("Dòng quan sát", f"{row.n:,}", help=f"Tổng lượng bán {row.volume:,.2f}")
    b.metric("Dòng có khuyến mãi", f"{100*row.n_on/row.n:.2f}%", help=f"{row.n_on:,} / {row.n:,}")
    c.metric("Chênh lệch gộp", percent(row.lift),
             help=reason(row) or f"TB có KM {row.mean_on:,.2f} · TB không KM {row.mean_off:,.2f}")
    d.metric("Dòng bán bằng 0", f"{100*row.zeros/row.n:.2f}%", help=f"{row.zeros:,} / {row.n:,}")


def render_promo(frame):
    st.subheader("Chênh lệch khuyến mãi theo ngành")
    st.caption("So lượng bán bình quân khi có khuyến mãi với khi không có trong cùng ngành. "
               "Cơ cấu ngành và thời điểm có thể ảnh hưởng đến mức chênh lệch gộp.")
    frame = frame.assign(n_off=frame.n-frame.n_on, why=frame.apply(reason, axis=1))
    valid = frame.dropna(subset=["lift"]).sort_values("lift")
    if not valid.empty:
        fig = go.Figure(go.Bar(
            x=valid.lift, y=valid.family, orientation="h", marker_color=BLUE,
            text=[percent(v) for v in valid.lift], textposition="outside", cliponaxis=False,
            customdata=valid[["mean_on", "mean_off", "n_on", "n_off"]].to_numpy(),
            hovertemplate=("%{y}<br>Có KM %{customdata[0]:,.2f} · %{customdata[2]:,} dòng"
                           "<br>Không KM %{customdata[1]:,.2f} · %{customdata[3]:,} dòng"
                           "<br>Chênh lệch %{x:+.2f}%<extra></extra>")))
        fig.update_xaxes(title="Chênh lệch bình quân (%)", zeroline=True, rangemode="tozero")
        fig.update_yaxes(type="category", automargin=True)
        fig.update_layout(template="plotly_white", height=max(200, 30*len(valid)+80),
                          margin=dict(l=15, r=100, t=10, b=40))
        st.plotly_chart(fig, width="stretch")
    for why, rows in frame[frame.why != ""].groupby("why"):
        st.caption(f"{why} · {', '.join(rows.family)}")
    with st.expander("Chi tiết khuyến mãi"):
        st.dataframe(frame[["family","n_on","mean_on","n_off","mean_off","lift","why"]].rename(columns={
            "family":"Ngành", "n_on":"Dòng có KM", "mean_on":"TB có KM", "n_off":"Dòng không KM",
            "mean_off":"TB không KM", "lift":"Chênh (%)", "why":"Ghi chú"
        }).round(2), hide_index=True, width="stretch")


def render_calendar(days):
    st.subheader("Ngày đặc biệt so với ngày thường")
    st.caption("Mỗi nhóm chỉ bật một cờ. Ngày thường không bật cờ nào. Các tổ hợp trùng cờ nằm trong bảng chi tiết.")
    days = days.rename_axis("Cờ").copy()
    days.insert(0, "Loại ngày", days.index.map(FLAGS))
    if "000" not in days.index:
        st.info("Thiếu ngày thường để so sánh. Xem các mức bán thực tế ở bảng dưới.")
    else:
        fig = go.Figure()
        gaps = []
        for stat, label, color in [("avg_y","Trung bình",BLUE), ("med_y","Trung vị",ORANGE)]:
            base = days.at["000",stat]
            days[label+" Δ (%)"] = days[stat].map(lambda v: safe_lift(v, base))
            subset = days.loc[[k for k in ("100","010","001") if k in days.index]]
            if base <= 0:
                gaps.append(label + " ngày thường bằng 0")
            elif not subset.empty:
                fig.add_bar(name=label, x=subset["Loại ngày"], y=subset[label+" Δ (%)"],
                            marker_color=color, texttemplate="%{y:+.1f}%", textposition="outside",
                            cliponaxis=False, customdata=subset[[stat,"n","dates"]].to_numpy(),
                            hovertemplate=("%{x} · "+label+" %{customdata[0]:,.2f}"
                                           f"<br>Ngày thường {base:,.2f}"
                                           "<br>%{customdata[1]:,} dòng · %{customdata[2]} ngày"
                                           "<br>%{y:+.2f}%<extra></extra>"))
        if fig.data:
            fig.update_layout(template="plotly_white", barmode="group", height=350,
                              margin=dict(l=15,r=15,t=55,b=35), yaxis_title="Chênh lệch (%)",
                              legend=dict(orientation="h", y=1.14))
            st.plotly_chart(fig, width="stretch")
        absent = [FLAGS[k] for k in ("100","010","001") if k not in days.index]
        if absent:
            gaps.append("Thiếu nhóm " + ", ".join(absent))
        if gaps:
            st.caption(" · ".join(gaps))
    with st.expander("Chi tiết lịch và tổ hợp cờ", expanded="000" not in days.index):
        st.dataframe(days.rename(columns={"n":"Dòng","dates":"Ngày","avg_y":"TB","med_y":"Trung vị"})
                     .round(2), width="stretch")


def render_heatmap(pairs, labels):
    st.subheader("Tỷ lệ ngày bán bằng 0")
    st.caption("Mỗi ô tính trên số ngày quan sát của một cửa hàng và một ngành. Ô trống là thiếu dữ liệu.")
    pairs = pairs.assign(rate=100*pairs.zeros/pairs.n)
    rates = pairs.pivot(index="store_nbr", columns="family", values="rate")
    if len(pairs) == 1:
        row = pairs.iloc[0]
        st.write(f"**{row.rate:.2f}%** · {row.zeros} / {row.n} ngày")
    hover = pairs.assign(detail=[
        f"{labels[r.store_nbr]}<br>{r.family}<br>{r.zeros:,} / {r.n:,} ngày · {r.rate:.2f}%"
        for r in pairs.itertuples()
    ]).pivot(index="store_nbr", columns="family", values="detail")
    fig = go.Figure(go.Heatmap(
        z=rates.to_numpy(), x=rates.columns.tolist(), y=[f"#{i}" for i in rates.index],
        text=hover.to_numpy(), hovertemplate="%{text}<extra></extra>", hoverongaps=False,
        zmin=0, zmax=100, colorscale="Blues", colorbar=dict(ticksuffix="%"), xgap=1, ygap=1))
    fig.update_yaxes(autorange="reversed", type="category", dtick=1)
    fig.update_xaxes(type="category", tickangle=-65 if len(rates.columns)>4 else 0, automargin=True)
    fig.update_layout(template="plotly_white", height=max(310, 21*len(rates)+220),
                      margin=dict(l=45,r=10,t=15,b=50), plot_bgcolor="#ddd")
    st.plotly_chart(fig, width="stretch")
    with st.expander("Chi tiết theo cửa hàng và ngành"):
        st.dataframe(pairs.rename(columns={"store_nbr":"CH","family":"Ngành","n":"Ngày quan sát",
                                          "zeros":"Ngày bán bằng 0","rate":"Tỷ lệ (%)"}).round(2),
                     hide_index=True, width="stretch")


def main():
    st.title("Khuyến mãi, ngày lễ và tỷ lệ bán bằng 0")
    if not DB.is_file():
        st.error("Thiếu kho DuckDB. Kiểm tra DE-07 và đường dẫn data/warehouse/store_sales.duckdb.")
        return
    path, version = str(DB.resolve()), DB.stat().st_mtime_ns
    try:
        source, bounds, labels, families = load_filter_metadata(path, version)
        if None in bounds:
            st.warning("Kho chưa có dữ liệu bán hàng.")
            return
        start, end, stores, groups, exclude = render_filters(bounds, labels, families)
        padded, promo, days, pairs = load_page_data(path, version, source, start, end, stores, groups)
    except duckdb.Error as exc:
        st.error("Không đọc được dữ liệu. Kiểm tra nguồn Gold DE-07 và mart DA-05.")
        st.caption(str(exc).splitlines()[0])
        return
    st.caption(f"{start:%d/%m/%Y} – {end:%d/%m/%Y} · {len(stores or labels)} cửa hàng · "
               f"{len(groups or families)} ngành · {source}")
    if not exclude:
        st.caption(f"{padded:,} dòng bù lịch đã loại khỏi các chỉ số.")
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
