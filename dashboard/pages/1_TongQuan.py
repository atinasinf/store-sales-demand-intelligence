"""DA-06: Trang 1 Dashboard — Tổng quan Kinh doanh (`1_TongQuan.py`).

Owner: TV3 | Reviewer: TV2
Reads read-only from DuckDB (`gold.mart_kpi_daily` / `gold.mart_store_profile`,
with safe fallback to `gold.fact_sales_daily` + `gold.dim_*`), cached via
`@st.cache_data(ttl=3600)` and parameterized (`?`) to defend special characters.
"""

from __future__ import annotations

from datetime import date
from pathlib import Path

import duckdb
import pandas as pd
import plotly.express as px
import streamlit as st

st.set_page_config(
    page_title="Tổng quan Kinh doanh | Store Sales",
    page_icon="📈",
    layout="wide",
)

DB_PATH = Path("data/warehouse/store_sales.duckdb")

WEEKDAY_MAP = {
    1: "Thứ Hai",
    2: "Thứ Ba",
    3: "Thứ Tư",
    4: "Thứ Năm",
    5: "Thứ Sáu",
    6: "Thứ Bảy",
    7: "Chủ Nhật",
}
WEEKDAY_ORDER = [WEEKDAY_MAP[i] for i in range(1, 8)]


def _table_exists(con: duckdb.DuckDBPyConnection, schema: str, table: str) -> bool:
    """Check whether a DuckDB table exists using parameterized metadata query."""
    row = con.execute(
        """
        SELECT COUNT(*)
        FROM information_schema.tables
        WHERE table_schema = ?
          AND table_name = ?
        """,
        [schema, table],
    ).fetchone()
    return bool(row and row[0] > 0)


def _format_compact_number(value: float) -> str:
    """Format large numeric totals concisely for KPI cards."""
    abs_val = abs(value)
    if abs_val >= 1_000_000_000:
        return f"{value / 1_000_000_000:,.2f} tỷ"
    if abs_val >= 1_000_000:
        return f"{value / 1_000_000:,.2f} triệu"
    return f"{value:,.2f}"


def _build_where_clause(
    start_date: date,
    end_date: date,
    stores: tuple[int, ...],
    families: tuple[str, ...],
    exclude_missing: bool,
    date_col: str,
    store_col: str,
    family_col: str,
    missing_col: str,
) -> tuple[str, list[object]]:
    """Build parameterized SQL WHERE clause (`?` placeholders only)."""
    clauses = [f"{date_col} BETWEEN ? AND ?"]
    params: list[object] = [start_date, end_date]

    if exclude_missing:
        clauses.append(f"NOT {missing_col}")

    if stores:
        placeholders = ", ".join(["?"] * len(stores))
        clauses.append(f"{store_col} IN ({placeholders})")
        params.extend(int(s) for s in stores)

    if families:
        placeholders = ", ".join(["?"] * len(families))
        clauses.append(f"{family_col} IN ({placeholders})")
        params.extend(str(fam) for fam in families)

    return " AND ".join(clauses), params


@st.cache_data(ttl=3600)
def load_filter_metadata(db_path_str: str) -> dict[str, object]:
    """Load date bounds, store list, and product family list for sidebar filters."""
    con = duckdb.connect(db_path_str, read_only=True)
    try:
        has_mart_kpi = _table_exists(con, "gold", "mart_kpi_daily")
        has_mart_store = _table_exists(con, "gold", "mart_store_profile")

        if has_mart_kpi:
            date_row = con.execute(
                "SELECT MIN(date_key), MAX(date_key) FROM gold.mart_kpi_daily"
            ).fetchone()
            family_rows = con.execute(
                "SELECT DISTINCT family FROM gold.mart_kpi_daily ORDER BY family"
            ).fetchall()
        else:
            date_row = con.execute(
                "SELECT MIN(date_key), MAX(date_key) FROM gold.fact_sales_daily"
            ).fetchone()
            family_rows = con.execute(
                "SELECT family_name FROM gold.dim_product_family ORDER BY family_name"
            ).fetchall()

        if has_mart_store:
            store_rows = con.execute(
                "SELECT store_nbr, city, store_type FROM gold.mart_store_profile ORDER BY store_nbr"
            ).fetchall()
        else:
            store_rows = con.execute(
                "SELECT store_nbr, city, store_type FROM gold.dim_store ORDER BY store_nbr"
            ).fetchall()

        return {
            "min_date": date_row[0],
            "max_date": date_row[1],
            "stores": [(int(r[0]), str(r[1]), str(r[2])) for r in store_rows],
            "families": [str(r[0]) for r in family_rows],
            "using_marts": has_mart_kpi,
        }
    finally:
        con.close()


@st.cache_data(ttl=3600)
def load_overview_data(
    db_path_str: str,
    start_date: date,
    end_date: date,
    stores: tuple[int, ...],
    families: tuple[str, ...],
    exclude_missing: bool,
) -> tuple[dict[str, float | int | bool], pd.DataFrame]:
    """Query filtered KPIs and daily aggregated series safely from DuckDB."""
    con = duckdb.connect(db_path_str, read_only=True)
    try:
        has_mart_kpi = _table_exists(con, "gold", "mart_kpi_daily")

        if has_mart_kpi:
            where_sql, params = _build_where_clause(
                start_date=start_date,
                end_date=end_date,
                stores=stores,
                families=families,
                exclude_missing=exclude_missing,
                date_col="date_key",
                store_col="store_nbr",
                family_col="family",
                missing_col="is_missing_day",
            )
            from_sql = "FROM gold.mart_kpi_daily"
            date_expr = "date_key"
            store_expr = "store_nbr"
            sales_expr = "sales"
            promo_expr = "onpromotion"
            missing_expr = "is_missing_day"
            dow_expr = "day_of_week"
            payday_expr = "is_payday_cycle"
        else:
            where_sql, params = _build_where_clause(
                start_date=start_date,
                end_date=end_date,
                stores=stores,
                families=families,
                exclude_missing=exclude_missing,
                date_col="f.date_key",
                store_col="f.store_nbr",
                family_col="pf.family_name",
                missing_col="f.is_missing_day",
            )
            from_sql = """
                FROM gold.fact_sales_daily f
                JOIN gold.dim_date d
                  ON f.date_key = d.date_key
                JOIN gold.dim_product_family pf
                  ON f.family_id = pf.family_id
            """
            date_expr = "f.date_key"
            store_expr = "f.store_nbr"
            sales_expr = "f.sales"
            promo_expr = "f.onpromotion"
            missing_expr = "f.is_missing_day"
            dow_expr = "d.day_of_week"
            payday_expr = "d.is_payday_cycle"

        kpi_query = f"""
            SELECT
                COUNT(*) AS row_count,
                COALESCE(SUM({sales_expr}), 0.0) AS total_sales,
                COUNT(DISTINCT {date_expr}) AS active_days,
                COUNT(DISTINCT {store_expr}) AS active_stores,
                COUNT(*) FILTER (WHERE NOT {missing_expr} AND {promo_expr} > 0) AS promo_open_rows,
                COUNT(*) FILTER (WHERE NOT {missing_expr}) AS open_rows
            {from_sql}
            WHERE {where_sql}
        """
        kpi_row = con.execute(kpi_query, params).fetchone()

        row_count = int(kpi_row[0]) if kpi_row and kpi_row[0] is not None else 0
        total_sales = float(kpi_row[1]) if kpi_row and kpi_row[1] is not None else 0.0
        active_days = int(kpi_row[2]) if kpi_row and kpi_row[2] is not None else 0
        active_stores = int(kpi_row[3]) if kpi_row and kpi_row[3] is not None else 0
        promo_open_rows = int(kpi_row[4]) if kpi_row and kpi_row[4] is not None else 0
        open_rows = int(kpi_row[5]) if kpi_row and kpi_row[5] is not None else 0

        avg_daily_sales = total_sales / active_days if active_days > 0 else 0.0
        promo_coverage_pct = (
            (100.0 * promo_open_rows / open_rows) if open_rows > 0 else 0.0
        )

        daily_query = f"""
            SELECT
                {date_expr} AS date_key,
                COALESCE(SUM({sales_expr}), 0.0) AS daily_sales,
                MAX({dow_expr}) AS day_of_week,
                MAX({payday_expr}) AS is_payday_cycle
            {from_sql}
            WHERE {where_sql}
            GROUP BY {date_expr}
            ORDER BY {date_expr}
        """
        daily_df = con.execute(daily_query, params).df()
        if not daily_df.empty:
            daily_df["date_key"] = pd.to_datetime(daily_df["date_key"])

        kpi_dict: dict[str, float | int | bool] = {
            "row_count": row_count,
            "total_sales": total_sales,
            "active_days": active_days,
            "active_stores": active_stores,
            "avg_daily_sales": avg_daily_sales,
            "promo_coverage_pct": promo_coverage_pct,
            "using_marts": has_mart_kpi,
        }
        return kpi_dict, daily_df
    finally:
        con.close()


def _render_time_series_chart(daily_df: pd.DataFrame, granularity: str) -> None:
    """Render Chart 1: Sales time series aggregated by Day or Week."""
    if granularity == "Theo Tuần":
        plot_df = (
            daily_df.set_index("date_key")["daily_sales"]
            .resample("W-MON", label="left", closed="left")
            .sum()
            .reset_index()
            .rename(columns={"date_key": "Mốc thời gian", "daily_sales": "Doanh số"})
        )
        title = "Diễn biến Tổng Doanh số theo Tuần"
    else:
        plot_df = daily_df[["date_key", "daily_sales"]].rename(
            columns={"date_key": "Mốc thời gian", "daily_sales": "Doanh số"}
        )
        title = "Diễn biến Tổng Doanh số theo Ngày"

    fig = px.line(
        plot_df,
        x="Mốc thời gian",
        y="Doanh số",
        title=title,
        template="plotly_white",
    )
    fig.update_traces(line=dict(color="#1f77b4", width=2))
    fig.update_layout(
        margin=dict(l=20, r=20, t=45, b=20),
        xaxis_title=None,
        yaxis_title="Doanh số",
        hovermode="x unified",
    )
    st.plotly_chart(fig, width="stretch")


def _render_weekday_chart(daily_df: pd.DataFrame) -> None:
    """Render Chart 2: Average daily sales by weekday (Mon -> Sun)."""
    weekday_df = (
        daily_df.groupby("day_of_week", as_index=False)["daily_sales"]
        .mean()
        .assign(
            weekday_label=lambda df: df["day_of_week"].map(WEEKDAY_MAP),
            day_group=lambda df: df["day_of_week"].map(
                lambda d: "Cuối tuần (T7–CN)" if int(d) in (6, 7) else "Ngày thường (T2–T6)"
            ),
        )
        .sort_values("day_of_week")
    )

    fig = px.bar(
        weekday_df,
        x="weekday_label",
        y="daily_sales",
        color="day_group",
        color_discrete_map={
            "Ngày thường (T2–T6)": "#4c78a8",
            "Cuối tuần (T7–CN)": "#f58518",
        },
        category_orders={"weekday_label": WEEKDAY_ORDER},
        title="Mùa vụ Doanh số TB/Ngày theo Thứ trong tuần",
        labels={
            "weekday_label": "Thứ trong tuần",
            "daily_sales": "Doanh số TB/Ngày",
            "day_group": "Nhóm ngày",
        },
        template="plotly_white",
    )
    fig.update_layout(
        margin=dict(l=20, r=20, t=45, b=20),
        xaxis_title=None,
        legend_title_text="",
    )
    st.plotly_chart(fig, width="stretch")


def _render_payday_chart(daily_df: pd.DataFrame) -> None:
    """Render Chart 3: Payday cycle vs regular days average daily sales & Payday Lift %."""
    payday_df = (
        daily_df.groupby("is_payday_cycle", as_index=False)
        .agg(
            avg_daily_sales=("daily_sales", "mean"),
            day_count=("daily_sales", "count"),
        )
        .assign(
            cycle_label=lambda df: df["is_payday_cycle"].map(
                {
                    0: "Ngày thường (is_payday_cycle = 0)",
                    1: "Ngày trả lương (is_payday_cycle = 1)",
                }
            )
        )
        .sort_values("is_payday_cycle")
    )

    normal_series = payday_df.loc[payday_df["is_payday_cycle"] == 0, "avg_daily_sales"]
    payday_series = payday_df.loc[payday_df["is_payday_cycle"] == 1, "avg_daily_sales"]
    normal_avg = float(normal_series.iloc[0]) if not normal_series.empty else 0.0
    payday_avg = float(payday_series.iloc[0]) if not payday_series.empty else 0.0

    has_both = (not normal_series.empty) and (not payday_series.empty)
    payday_lift_pct = (
        ((payday_avg - normal_avg) / normal_avg * 100.0)
        if (has_both and normal_avg > 0)
        else 0.0
    )

    title = (
        f"Hiệu ứng Ngày trả lương vs Ngày thường (Payday Lift: {payday_lift_pct:+.2f}%)"
        if has_both
        else "Hiệu ứng Ngày trả lương vs Ngày thường"
    )

    fig = px.bar(
        payday_df,
        x="cycle_label",
        y="avg_daily_sales",
        color="cycle_label",
        color_discrete_map={
            "Ngày thường (is_payday_cycle = 0)": "#72b7b2",
            "Ngày trả lương (is_payday_cycle = 1)": "#e45756",
        },
        title=title,
        labels={
            "cycle_label": "Loại ngày",
            "avg_daily_sales": "Doanh số TB/Ngày",
        },
        template="plotly_white",
    )
    fig.update_traces(
        texttemplate="%{y:,.0f}",
        textposition="outside",
        cliponaxis=False,
        showlegend=False,
    )
    fig.update_layout(
        margin=dict(l=20, r=20, t=45, b=20),
        xaxis_title=None,
    )
    st.plotly_chart(fig, width="stretch")

    if has_both:
        st.caption(
            f"Payday Lift = **{payday_lift_pct:+.2f}%** "
            f"(Ngày trả lương: {payday_avg:,.1f}/ngày vs Ngày thường: {normal_avg:,.1f}/ngày)."
        )
    else:
        st.caption(
            "Khoảng lọc hiện tại chỉ chứa một nhóm ngày nên chưa tính được chênh lệch Payday Lift %."
        )


def reset_filters() -> None:
    """Clear shared filter state and Page 1 widget keys."""
    for key in (
        "ss_filters",
        "da06_dates",
        "da06_stores",
        "da06_families",
        "da06_exclude",
    ):
        st.session_state.pop(key, None)


def main() -> None:
    """Render Trang 1: Tổng quan Kinh doanh."""
    st.title("📈 Tổng quan Kinh doanh Chuỗi siêu thị")
    st.caption(
        "Theo dõi doanh số vận hành, mức độ phủ khuyến mãi, mùa vụ theo thứ và hiệu ứng ngày trả lương."
    )

    if not DB_PATH.is_file():
        st.error(
            f"Không tìm thấy kho dữ liệu `{DB_PATH}`. "
            "Vui lòng chạy pipeline Giai đoạn 1 trước khi mở trang này."
        )
        st.stop()

    meta = load_filter_metadata(str(DB_PATH))
    min_date: date = meta["min_date"]
    max_date: date = meta["max_date"]
    store_options: list[tuple[int, str, str]] = meta["stores"]
    family_options: list[str] = meta["families"]

    store_labels = {
        nbr: f"CH #{nbr} — {city} ({stype})" for nbr, city, stype in store_options
    }

    state = st.session_state
    saved = state.get("ss_filters", {})
    saved_start = saved.get("start_date", min_date)
    saved_end = saved.get("end_date", max_date)
    if (
        isinstance(saved_start, date)
        and isinstance(saved_end, date)
        and min_date <= saved_start <= saved_end <= max_date
    ):
        default_dates = (saved_start, saved_end)
    else:
        default_dates = (min_date, max_date)

    valid_stores = {nbr for nbr, _, _ in store_options}
    valid_families = set(family_options)
    for name, options, key in (
        ("stores", valid_stores, "da06_stores"),
        ("families", valid_families, "da06_families"),
    ):
        valid_vals = [v for v in state.get(key, saved.get(name, [])) if v in options]
        if key not in state or state[key] != valid_vals:
            state[key] = valid_vals
    state.setdefault("da06_exclude", bool(saved.get("exclude_missing", True)))

    with st.sidebar:
        st.header("Bộ lọc Tổng quan")
        selected_dates = st.date_input(
            "Khoảng thời gian",
            value=default_dates,
            min_value=min_date,
            max_value=max_date,
            key="da06_dates",
        )
        if isinstance(selected_dates, (tuple, list)):
            if len(selected_dates) == 2:
                start_date, end_date = selected_dates[0], selected_dates[1]
            elif len(selected_dates) == 1:
                start_date = end_date = selected_dates[0]
            else:
                start_date, end_date = min_date, max_date
        else:
            start_date = end_date = selected_dates

        if start_date > end_date:
            st.warning("Ngày bắt đầu lớn hơn ngày kết thúc — vui lòng chọn lại khoảng ngày hợp lệ.")
            st.stop()

        selected_stores = st.multiselect(
            "Cửa hàng (`store_nbr`)",
            options=[nbr for nbr, _, _ in store_options],
            format_func=lambda nbr: store_labels.get(nbr, f"CH #{nbr}"),
            placeholder="Tất cả 54 cửa hàng",
            key="da06_stores",
        )
        selected_families = st.multiselect(
            "Ngành hàng (`family`)",
            options=family_options,
            placeholder="Tất cả 33 ngành hàng",
            key="da06_families",
        )
        exclude_missing = st.checkbox(
            "Loại trừ ngày siêu thị đóng cửa (`is_missing_day = FALSE`)",
            key="da06_exclude",
        )
        st.button("Đặt lại bộ lọc", on_click=reset_filters, width="stretch")

    state["ss_filters"] = {
        "start_date": start_date,
        "end_date": end_date,
        "stores": list(selected_stores),
        "families": list(selected_families),
        "exclude_missing": bool(exclude_missing),
    }

    kpi, daily_df = load_overview_data(
        db_path_str=str(DB_PATH),
        start_date=start_date,
        end_date=end_date,
        stores=tuple(sorted(selected_stores)),
        families=tuple(sorted(selected_families)),
        exclude_missing=exclude_missing,
    )

    if int(kpi["row_count"]) == 0 or daily_df.empty:
        st.warning("Không có dữ liệu phù hợp với bộ lọc đã chọn.")
        st.stop()

    # Hàng 1: 4 KPI Cards
    c1, c2, c3, c4 = st.columns(4)
    c1.metric(
        "Tổng Doanh số",
        _format_compact_number(float(kpi["total_sales"])),
        help=f"Chính xác: {float(kpi['total_sales']):,.2f}",
    )
    c2.metric(
        "Doanh số TB / Ngày hoạt động",
        f"{float(kpi['avg_daily_sales']):,.1f}",
        help=f"Tổng doanh số / {int(kpi['active_days']):,} ngày hoạt động",
    )
    c3.metric(
        "Số Cửa hàng Hoạt động",
        f"{int(kpi['active_stores']):,}",
    )
    c4.metric(
        "Tỷ lệ Phủ Khuyến mãi",
        f"{float(kpi['promo_coverage_pct']):.2f}%",
        help="Tỷ lệ % dòng mở cửa có onpromotion > 0",
    )

    st.divider()

    # Hàng 2: Biểu đồ 1 — Chuỗi thời gian Ngày / Tuần
    granularity = st.radio(
        "Mức tổng hợp chuỗi thời gian",
        options=["Theo Ngày", "Theo Tuần"],
        horizontal=True,
    )
    _render_time_series_chart(daily_df, granularity)

    # Hàng 3: Biểu đồ 2 (Trái) & Biểu đồ 3 (Phải)
    left_col, right_col = st.columns(2)
    with left_col:
        _render_weekday_chart(daily_df)
    with right_col:
        _render_payday_chart(daily_df)


if __name__ == "__main__":
    main()
