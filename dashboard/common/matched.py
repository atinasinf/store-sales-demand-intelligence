"""So khuyến mãi và ngày nghỉ lễ với ngày thường trong cùng cửa hàng, ngành, tháng-năm và thứ."""

import duckdb
import streamlit as st

from .data import build_filtered_query


def matched_promo(*scope):
    """Dòng có khuyến mãi so với dòng không có khuyến mãi."""
    return _matched(*scope, "promo", "NOT promo")


def matched_holiday(*scope):
    """Ngày chỉ nghỉ lễ so với ngày thường. Bỏ ngày làm bù và ngày có sự kiện."""
    return _matched(*scope, "flags = '100'", "flags = '000'")


def promo_on_plain_days(*scope):
    """Như matched_promo nhưng bỏ hết ngày nghỉ lễ, làm bù và sự kiện ở cả hai bên."""
    return _matched(*scope, "promo AND flags = '000'", "NOT promo AND flags = '000'")


def holiday_with_same_promo(*scope):
    """Như matched_holiday nhưng chỉ so dòng cùng có hoặc cùng không có khuyến mãi."""
    return _matched(*scope, "flags = '100'", "flags = '000'", ", promo")


@st.cache_data(ttl=3600, max_entries=48)
def mixing(path, version, source, start, end, stores, groups):
    """Hai bên của mỗi phép so lẫn nhau bao nhiêu, tính bằng % số dòng."""
    sql, args = build_filtered_query(source, start, end, stores, groups)
    with duckdb.connect(path, read_only=True) as con:
        row = con.execute(
            f"""
            SELECT 100 * avg((flags[1] = '1')::INT) FILTER (promo),
                   100 * avg((flags[1] = '1')::INT) FILTER (NOT promo),
                   100 * avg((month(date_key) = 12)::INT) FILTER (flags = '100'),
                   100 * avg((month(date_key) = 12)::INT) FILTER (flags = '000')
            FROM ({sql}) WHERE NOT is_missing_day
            """,
            args,
        ).fetchone()
    names = ("holiday_in_promo", "holiday_in_rest", "december_in_holiday", "december_in_plain")
    return dict(zip(names, row, strict=True))


@st.cache_data(ttl=3600, max_entries=8)
def example_days(path, version, source, start, end, store, family, weekday):
    """Các ngày cùng thứ trong một tháng của một ngành tại một cửa hàng, để làm ví dụ."""
    sql, args = build_filtered_query(source, start, end, (store,), (family,))
    with duckdb.connect(path, read_only=True) as con:
        return con.execute(
            f"""SELECT date_key, promo, flags, sales FROM ({sql})
            WHERE NOT is_missing_day AND day_of_week = ? ORDER BY date_key""",
            [*args, weekday],
        ).df()


@st.cache_data(ttl=3600, max_entries=48)
def promo_by_family(path, version, source, start, end, stores, groups):
    """matched_promo cho từng ngành: chênh lệch %, số dòng có khuyến mãi và số dòng so được."""
    sql, args = build_filtered_query(source, start, end, stores, groups)
    with duckdb.connect(path, read_only=True) as con:
        return con.execute(
            f"""
            WITH cells AS (
                SELECT family, count(*) FILTER (promo) AS n_on,
                       count(*) FILTER (NOT promo) AS n_off,
                       avg(sales) FILTER (promo) AS mean_on,
                       avg(sales) FILTER (NOT promo) AS mean_off
                FROM ({sql}) WHERE NOT is_missing_day
                GROUP BY store_nbr, family, date_trunc('month', date_key), day_of_week
            )
            SELECT family, sum(n_on)::BIGINT AS n_on,
                   coalesce(sum(n_on) FILTER (n_off > 0), 0)::BIGINT AS used,
                   100 * (sum(mean_on * n_on) FILTER (n_on > 0 AND n_off > 0)
                       / nullif(sum(mean_off * n_on) FILTER (n_on > 0 AND n_off > 0), 0) - 1) AS lift
            FROM cells GROUP BY family ORDER BY family
            """,
            args,
        ).df()


@st.cache_data(ttl=3600, max_entries=48)
def by_day_type(path, version, source, start, end, stores, groups):
    """Mỗi loại ngày đặc biệt so cùng điều kiện với ngày thường, theo mã loại ngày."""
    sql, args = build_filtered_query(source, start, end, stores, groups)
    with duckdb.connect(path, read_only=True) as con:
        return con.execute(
            f"""
            WITH cells AS (
                SELECT store_nbr, family, date_trunc('month', date_key) AS ym, day_of_week, flags,
                       count(*) AS n, avg(sales) AS mean
                FROM ({sql}) WHERE NOT is_missing_day GROUP BY ALL
            )
            SELECT c.flags, 100 * (sum(c.mean * c.n) / nullif(sum(b.mean * c.n), 0) - 1) AS lift
            FROM cells c JOIN cells b USING (store_nbr, family, ym, day_of_week)
            WHERE c.flags <> '000' AND b.flags = '000'
            GROUP BY c.flags ORDER BY c.flags
            """,
            args,
        ).df().set_index("flags")


@st.cache_data(ttl=3600, max_entries=48)
def zero_rows(path, version, source, start, end, stores, groups):
    """Số dòng bán bằng 0 của từng cửa hàng và ngành, tách trước và sau ngày cửa hàng có số bán đầu tiên."""
    sql, args = build_filtered_query(source, start, end, stores, groups)
    with duckdb.connect(path, read_only=True) as con:
        return con.execute(
            f"""
            WITH opened AS (
                SELECT store_nbr, min(date_key) FILTER (sales > 0) AS first_sale
                FROM {source} WHERE NOT is_missing_day GROUP BY store_nbr
            )
            SELECT store_nbr, family, count(*) AS n,
                   count(*) FILTER (sales = 0 AND (first_sale IS NULL OR date_key < first_sale)) AS before,
                   count(*) FILTER (sales = 0 AND date_key >= first_sale) AS after
            FROM ({sql}) JOIN opened USING (store_nbr) WHERE NOT is_missing_day
            GROUP BY ALL ORDER BY store_nbr, family
            """,
            args,
        ).df()


@st.cache_data(ttl=3600, max_entries=96)
def _matched(
    path, version, source, start, end, stores, groups, case, base, also_same=""
):
    """Trả về (chênh lệch %, % dòng cần so có đối chứng), None nếu không so được."""
    sql, args = build_filtered_query(source, start, end, stores, groups)
    with duckdb.connect(path, read_only=True) as con:
        on, off, used, total = con.execute(
            f"""
            WITH cells AS (
                SELECT count(*) FILTER ({case}) AS n_on,
                       count(*) FILTER ({base}) AS n_off,
                       avg(sales) FILTER ({case}) AS mean_on,
                       avg(sales) FILTER ({base}) AS mean_off
                FROM ({sql}) WHERE NOT is_missing_day
                GROUP BY store_nbr, family, date_trunc('month', date_key), day_of_week{also_same}
            )
            SELECT sum(mean_on * n_on) FILTER (n_on > 0 AND n_off > 0),
                   sum(mean_off * n_on) FILTER (n_on > 0 AND n_off > 0),
                   sum(n_on) FILTER (n_on > 0 AND n_off > 0), sum(n_on)
            FROM cells
            """,
            args,
        ).fetchone()
    if not off or not total:
        return None
    return 100 * (on / off - 1), 100 * used / total
