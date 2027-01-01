from pathlib import Path

import duckdb
import streamlit as st

DB = Path("data/warehouse/store_sales.duckdb")
MART = "gold.mart_kpi_daily"
FACT = "gold.fact_sales_daily"


@st.cache_data(ttl=3600)
def load_filter_metadata(path, version):
    with duckdb.connect(path, read_only=True) as con:
        tables = {
            r[0]
            for r in con.execute(
                "SELECT table_name FROM information_schema.tables WHERE table_schema='gold'"
            ).fetchall()
        }
        source = MART if "mart_kpi_daily" in tables else FACT
        stores = (
            "gold.mart_store_profile"
            if "mart_store_profile" in tables
            else "gold.dim_store"
        )
        bounds = con.execute(
            f"SELECT min(date_key), max(date_key) FROM {source}"
        ).fetchone()
        labels = {
            n: f"CH #{n} — {city} ({kind})"
            for n, city, kind in con.execute(
                f"SELECT store_nbr, city, store_type FROM {stores} ORDER BY store_nbr"
            ).fetchall()
        }
        families = [
            r[0]
            for r in con.execute(
                f"SELECT DISTINCT family FROM {source} ORDER BY 1"
            ).fetchall()
        ]
    return source, bounds, labels, families


def build_filtered_query(source, start, end, stores, groups):
    where = ["f.date_key BETWEEN ? AND ?"]
    args = [start, end]
    name = "f.family" if source == MART else "p.family_name"
    for column, values in (("f.store_nbr", stores), (name, groups)):
        if values:
            where.append(f"{column} IN ({', '.join('?' for _ in values)})")
            args.extend(values)
    joins = (
        ""
        if source == MART
        else """
        JOIN gold.dim_product_family p ON f.family_id = p.family_id
        LEFT JOIN gold.dim_holiday_store_daily h
          ON f.date_key = h.date_key AND f.store_nbr = h.store_nbr"""
    )
    calendar = "f" if source == MART else "d"
    if source == FACT:
        joins += " JOIN gold.dim_date d ON f.date_key = d.date_key"
    alias = "f" if source == MART else "h"
    return (
        f"""
        SELECT f.date_key, f.store_nbr, {name} AS family, f.sales, f.is_missing_day,
               f.onpromotion > 0 AS promo, {calendar}.day_of_week, {calendar}.is_payday_cycle,
               concat(coalesce({alias}.is_holiday_off,0), coalesce({alias}.is_work_day,0),
                      coalesce({alias}.is_event,0)) AS flags
        FROM {source} f {joins} WHERE {" AND ".join(where)}
    """,
        args,
    )


def warehouse():
    if not DB.is_file():
        st.error("Thiếu kho dữ liệu. Hãy chạy bước dựng kho DuckDB trước.")
        st.stop()
    return str(DB.resolve()), DB.stat().st_mtime_ns


@st.cache_data(ttl=3600, max_entries=48)
def daily_sales(path, version, source, start, end, stores, groups):
    query, args = build_filtered_query(source, start, end, stores, groups)
    with duckdb.connect(path, read_only=True) as con:
        return con.execute(
            f"""
            SELECT date_key, day_of_week, is_payday_cycle, is_missing_day,
                   sum(sales) AS daily_sales, count(*) AS rows_total,
                   countif(promo) AS promoted, list(distinct store_nbr) AS stores
            FROM ({query}) GROUP BY ALL ORDER BY date_key
        """,
            args,
        ).df()


@st.cache_data(ttl=3600, max_entries=48)
def load_page_data(path, version, source, start, end, stores, groups):
    sql, args = build_filtered_query(source, start, end, stores, groups)
    with duckdb.connect(path, read_only=True) as con:
        # TEMP chỉ tồn tại trong phiên. DuckDB tổng hợp trước khi chuyển sang pandas.
        con.execute("CREATE TEMP TABLE scope AS " + sql, args)
        padded, missing_days = con.execute(
            "SELECT count(*), count(distinct date_key) FROM scope WHERE is_missing_day"
        ).fetchone()
        promo = con.execute("""
            SELECT family, grouping(family) AS overall, count(*) AS n,
                   count(*) FILTER (promo) AS n_on, count(*) FILTER (sales=0) AS zeros, sum(sales) AS volume,
                   avg(sales) FILTER (promo) AS mean_on, avg(sales) FILTER (NOT promo) AS mean_off
            FROM scope WHERE NOT is_missing_day GROUP BY GROUPING SETS ((family), ())
            ORDER BY overall DESC, family
        """).df()
        days = (
            con.execute("""
            SELECT flags, count(*) AS n, count(DISTINCT date_key) AS dates,
                   avg(sales) AS avg_y, median(sales) AS med_y
            FROM scope WHERE NOT is_missing_day GROUP BY flags ORDER BY flags
        """)
            .df()
            .set_index("flags")
        )
        pairs = con.execute("""
            SELECT store_nbr, family, count(*) AS n, count(*) FILTER (sales=0) AS zeros
            FROM scope WHERE NOT is_missing_day GROUP BY ALL ORDER BY store_nbr, family
        """).df()
    return padded, missing_days, promo, days, pairs
