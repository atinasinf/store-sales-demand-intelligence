"""DE-02: Audit Kaggle raw CSV datasets using DuckDB.

Scans all 7 CSV files in data/raw/ and prints a structured audit report
covering file metadata, schemas, date ranges, NULL counts, data anomalies,
holiday locale_name mapping vs stores.csv, and sample_submission.csv checks.
"""

from __future__ import annotations

import os
from pathlib import Path
import duckdb

RAW_DIR = Path("data/raw")
EXPECTED_FILES = [
    "train.csv",
    "test.csv",
    "sample_submission.csv",
    "stores.csv",
    "oil.csv",
    "holidays_events.csv",
    "transactions.csv",
]


def _csv_path(filename: str) -> str:
    return (RAW_DIR / filename).as_posix()


def verify_raw_files() -> None:
    missing = [f for f in EXPECTED_FILES if not (RAW_DIR / f).is_file()]
    if missing:
        raise FileNotFoundError(f"Missing expected CSV files in {RAW_DIR}: {missing}")


def audit_basic_and_nulls(con: duckdb.DuckDBPyConnection) -> None:
    print("=" * 80)
    print("1. BASIC FILE OVERVIEW, SCHEMA & NULL ANALYSIS")
    print("=" * 80)

    for fname in EXPECTED_FILES:
        path = RAW_DIR / fname
        p_posix = path.as_posix()
        size_mb = os.path.getsize(path) / (1024 * 1024)
        desc = con.execute(
            f"DESCRIBE SELECT * FROM read_csv_auto('{p_posix}', header=True)"
        ).fetchdf()
        n_rows = con.execute(
            f"SELECT COUNT(*) FROM read_csv_auto('{p_posix}', header=True)"
        ).fetchone()[0]

        print(f"\n--- FILE: {fname} | Rows: {n_rows:,} | Size: {size_mb:.4f} MB ---")
        print(desc[["column_name", "column_type"]].to_string(index=False))

        null_rows = []
        for col in desc["column_name"].tolist():
            n_null = con.execute(
                f'SELECT COUNT(*) FROM read_csv_auto(\'{p_posix}\', header=True) WHERE "{col}" IS NULL'
            ).fetchone()[0]
            pct = (n_null / n_rows * 100.0) if n_rows > 0 else 0.0
            null_rows.append((col, n_null, pct))
        print("NULL summary:")
        for col, n_null, pct in null_rows:
            print(f"  - {col}: {n_null:,} ({pct:.4f}%)")


def audit_date_ranges(con: duckdb.DuckDBPyConnection) -> None:
    print("\n" + "=" * 80)
    print("2. DATE RANGE & CALENDAR CONTINUITY")
    print("=" * 80)

    date_files = ["train.csv", "test.csv", "oil.csv", "holidays_events.csv", "transactions.csv"]
    for fname in date_files:
        p = _csv_path(fname)
        stats = con.execute(
            f"""
            SELECT
                MIN(CAST(date AS DATE)) AS min_date,
                MAX(CAST(date AS DATE)) AS max_date,
                COUNT(DISTINCT CAST(date AS DATE)) AS distinct_dates,
                DATE_DIFF('day', MIN(CAST(date AS DATE)), MAX(CAST(date AS DATE))) + 1 AS span_days
            FROM read_csv_auto('{p}', header=True)
            """
        ).fetchdf()
        missing_dates = con.execute(
            f"""
            WITH bounds AS (
                SELECT MIN(CAST(date AS DATE)) AS d1, MAX(CAST(date AS DATE)) AS d2
                FROM read_csv_auto('{p}', header=True)
            ),
            cal AS (
                SELECT CAST(gs AS DATE) AS d
                FROM bounds, generate_series(d1, d2, INTERVAL 1 DAY) AS t(gs)
            ),
            present AS (
                SELECT DISTINCT CAST(date AS DATE) AS d
                FROM read_csv_auto('{p}', header=True)
            )
            SELECT c.d AS missing_date
            FROM cal c
            LEFT JOIN present p ON c.d = p.d
            WHERE p.d IS NULL
            ORDER BY 1
            """
        ).fetchdf()
        row = stats.iloc[0]
        print(
            f"{fname}: min={row['min_date']} | max={row['max_date']} | "
            f"distinct={row['distinct_dates']:,} / span={row['span_days']:,} | "
            f"missing_calendar_days={len(missing_dates):,}"
        )
        if 0 < len(missing_dates) <= 20:
            print("  Missing dates:", [str(d)[:10] for d in missing_dates["missing_date"].tolist()])


def audit_anomalies(con: duckdb.DuckDBPyConnection) -> None:
    print("\n" + "=" * 80)
    print("3. DATA QUALITY ANOMALIES & KEY INTEGRITY")
    print("=" * 80)

    train_p = _csv_path("train.csv")
    test_p = _csv_path("test.csv")
    stores_p = _csv_path("stores.csv")
    oil_p = _csv_path("oil.csv")
    hol_p = _csv_path("holidays_events.csv")
    tx_p = _csv_path("transactions.csv")

    # Train anomalies
    train_checks = con.execute(
        f"""
        SELECT
            COUNT(*) AS total_rows,
            COUNT(CASE WHEN sales < 0 THEN 1 END) AS neg_sales,
            COUNT(CASE WHEN sales = 0 THEN 1 END) AS zero_sales,
            COUNT(CASE WHEN onpromotion < 0 THEN 1 END) AS neg_promo,
            COUNT(DISTINCT store_nbr) AS n_stores,
            COUNT(DISTINCT family) AS n_families
        FROM read_csv_auto('{train_p}', header=True)
        """
    ).fetchdf().iloc[0]
    train_dup_key = con.execute(
        f"""
        SELECT COUNT(*) FROM (
            SELECT date, store_nbr, family
            FROM read_csv_auto('{train_p}', header=True)
            GROUP BY 1, 2, 3 HAVING COUNT(*) > 1
        )
        """
    ).fetchone()[0]
    train_dup_id = con.execute(
        f"""
        SELECT COUNT(*) FROM (
            SELECT id FROM read_csv_auto('{train_p}', header=True)
            GROUP BY 1 HAVING COUNT(*) > 1
        )
        """
    ).fetchone()[0]
    train_orphan_store = con.execute(
        f"""
        SELECT COUNT(*) FROM read_csv_auto('{train_p}', header=True) t
        LEFT JOIN read_csv_auto('{stores_p}', header=True) s ON t.store_nbr = s.store_nbr
        WHERE s.store_nbr IS NULL
        """
    ).fetchone()[0]
    print(
        f"train.csv: total={train_checks['total_rows']:,}, neg_sales={train_checks['neg_sales']:,}, "
        f"zero_sales={train_checks['zero_sales']:,} ({train_checks['zero_sales']/train_checks['total_rows']*100:.2f}%), "
        f"neg_promo={train_checks['neg_promo']:,}, dup_key={train_dup_key:,}, dup_id={train_dup_id:,}, "
        f"orphan_store={train_orphan_store:,}, stores={train_checks['n_stores']}, families={train_checks['n_families']}"
    )

    # Test anomalies
    test_checks = con.execute(
        f"""
        SELECT
            COUNT(*) AS total_rows,
            COUNT(CASE WHEN onpromotion < 0 THEN 1 END) AS neg_promo,
            COUNT(DISTINCT store_nbr) AS n_stores,
            COUNT(DISTINCT family) AS n_families,
            COUNT(DISTINCT date) AS n_dates
        FROM read_csv_auto('{test_p}', header=True)
        """
    ).fetchdf().iloc[0]
    test_dup_key = con.execute(
        f"""
        SELECT COUNT(*) FROM (
            SELECT date, store_nbr, family
            FROM read_csv_auto('{test_p}', header=True)
            GROUP BY 1, 2, 3 HAVING COUNT(*) > 1
        )
        """
    ).fetchone()[0]
    test_dup_id = con.execute(
        f"""
        SELECT COUNT(*) FROM (
            SELECT id FROM read_csv_auto('{test_p}', header=True)
            GROUP BY 1 HAVING COUNT(*) > 1
        )
        """
    ).fetchone()[0]
    print(
        f"test.csv: total={test_checks['total_rows']:,}, neg_promo={test_checks['neg_promo']:,}, "
        f"dup_key={test_dup_key:,}, dup_id={test_dup_id:,}, "
        f"stores={test_checks['n_stores']}, families={test_checks['n_families']}, dates={test_checks['n_dates']}"
    )

    # Stores
    stores_dup = con.execute(
        f"SELECT COUNT(*) FROM (SELECT store_nbr FROM read_csv_auto('{stores_p}', header=True) GROUP BY 1 HAVING COUNT(*)>1)"
    ).fetchone()[0]
    stores_stats = con.execute(
        f"""
        SELECT COUNT(*) AS n_rows, COUNT(DISTINCT city) AS n_cities,
               COUNT(DISTINCT state) AS n_states, COUNT(DISTINCT type) AS n_types,
               COUNT(DISTINCT cluster) AS n_clusters
        FROM read_csv_auto('{stores_p}', header=True)
        """
    ).fetchdf().iloc[0]
    print(
        f"stores.csv: rows={stores_stats['n_rows']}, dup_key={stores_dup}, "
        f"cities={stores_stats['n_cities']}, states={stores_stats['n_states']}, "
        f"types={stores_stats['n_types']}, clusters={stores_stats['n_clusters']}"
    )

    # Oil
    oil_dup = con.execute(
        f"SELECT COUNT(*) FROM (SELECT date FROM read_csv_auto('{oil_p}', header=True) GROUP BY 1 HAVING COUNT(*)>1)"
    ).fetchone()[0]
    oil_stats = con.execute(
        f"""
        SELECT
            MIN(dcoilwtico) AS min_oil,
            MAX(dcoilwtico) AS max_oil,
            COUNT(CASE WHEN dcoilwtico <= 0 THEN 1 END) AS non_pos_oil
        FROM read_csv_auto('{oil_p}', header=True)
        """
    ).fetchdf().iloc[0]
    oil_first = con.execute(
        f"SELECT CAST(date AS DATE) AS d, dcoilwtico FROM read_csv_auto('{oil_p}', header=True) ORDER BY 1 LIMIT 2"
    ).fetchdf()
    oil_span_missing = con.execute(
        f"""
        WITH bounds AS (
            SELECT
                (SELECT MIN(CAST(date AS DATE)) FROM read_csv_auto('{train_p}', header=True)) AS d1,
                (SELECT MAX(CAST(date AS DATE)) FROM read_csv_auto('{test_p}', header=True)) AS d2
        ),
        cal AS (
            SELECT CAST(gs AS DATE) AS d FROM bounds, generate_series(d1, d2, INTERVAL 1 DAY) AS t(gs)
        )
        SELECT
            COUNT(*) AS total_span_days,
            COUNT(CASE WHEN o.dcoilwtico IS NULL THEN 1 END) AS missing_or_null_in_span
        FROM cal c
        LEFT JOIN read_csv_auto('{oil_p}', header=True) o ON c.d = CAST(o.date AS DATE)
        """
    ).fetchdf().iloc[0]
    print(
        f"oil.csv: dup_date={oil_dup}, min={oil_stats['min_oil']}, max={oil_stats['max_oil']}, "
        f"non_pos={oil_stats['non_pos_oil']}, span_days={oil_span_missing['total_span_days']:,}, "
        f"missing_or_null_across_train_to_test={oil_span_missing['missing_or_null_in_span']:,}"
    )
    print("oil.csv first 2 rows:\n", oil_first.to_string(index=False))

    # Transactions
    tx_dup = con.execute(
        f"SELECT COUNT(*) FROM (SELECT date, store_nbr FROM read_csv_auto('{tx_p}', header=True) GROUP BY 1,2 HAVING COUNT(*)>1)"
    ).fetchone()[0]
    tx_checks = con.execute(
        f"""
        WITH tr AS (
            SELECT MIN(CAST(date AS DATE)) AS min_d, MAX(CAST(date AS DATE)) AS max_d
            FROM read_csv_auto('{train_p}', header=True)
        ),
        te AS (
            SELECT MIN(CAST(date AS DATE)) AS min_d, MAX(CAST(date AS DATE)) AS max_d
            FROM read_csv_auto('{test_p}', header=True)
        )
        SELECT
            COUNT(CASE WHEN t.transactions < 0 THEN 1 END) AS neg_tx,
            COUNT(CASE WHEN CAST(t.date AS DATE) < tr.min_d OR CAST(t.date AS DATE) > tr.max_d THEN 1 END) AS outside_train_range,
            COUNT(CASE WHEN CAST(t.date AS DATE) >= te.min_d AND CAST(t.date AS DATE) <= te.max_d THEN 1 END) AS inside_test_range
        FROM read_csv_auto('{tx_p}', header=True) t, tr, te
        """
    ).fetchdf().iloc[0]
    tx_orphan_store = con.execute(
        f"""
        SELECT COUNT(*) FROM read_csv_auto('{tx_p}', header=True) t
        LEFT JOIN read_csv_auto('{stores_p}', header=True) s ON t.store_nbr = s.store_nbr
        WHERE s.store_nbr IS NULL
        """
    ).fetchone()[0]
    print(
        f"transactions.csv: dup_key={tx_dup}, neg_tx={tx_checks['neg_tx']}, "
        f"outside_train_range={tx_checks['outside_train_range']}, "
        f"inside_test_range={tx_checks['inside_test_range']}, orphan_store={tx_orphan_store}"
    )

    # Holidays_events breakdown
    print("\nholidays_events.csv breakdown by (type, locale, transferred):")
    hol_dist = con.execute(
        f"""
        SELECT type, locale, transferred, COUNT(*) AS n_rows
        FROM read_csv_auto('{hol_p}', header=True)
        GROUP BY 1, 2, 3
        ORDER BY 1, 2, 3
        """
    ).fetchdf()
    print(hol_dist.to_string(index=False))

    hol_multi_date = con.execute(
        f"""
        SELECT COUNT(*) AS dates_with_multi_rows, MAX(cnt) AS max_rows_same_date
        FROM (
            SELECT date, COUNT(*) AS cnt
            FROM read_csv_auto('{hol_p}', header=True)
            GROUP BY date
            HAVING COUNT(*) > 1
        )
        """
    ).fetchdf().iloc[0]
    hol_dup_exact = con.execute(
        f"""
        SELECT COUNT(*) FROM (
            SELECT date, type, locale, locale_name, description, transferred
            FROM read_csv_auto('{hol_p}', header=True)
            GROUP BY 1, 2, 3, 4, 5, 6
            HAVING COUNT(*) > 1
        )
        """
    ).fetchone()[0]
    hol_same_store_multi = con.execute(
        f"""
        WITH active_h AS (
            SELECT CAST(date AS DATE) AS date, type, locale, locale_name
            FROM read_csv_auto('{hol_p}', header=True)
            WHERE COALESCE(CAST(transferred AS BOOLEAN), FALSE) = FALSE
        ),
        matched AS (
            SELECT h.date, s.store_nbr
            FROM active_h h
            JOIN read_csv_auto('{stores_p}', header=True) s
              ON (h.locale = 'National')
              OR (h.locale = 'Regional' AND h.locale_name = s.state)
              OR (h.locale = 'Local' AND h.locale_name = s.city)
        )
        SELECT COUNT(*) AS store_dates_with_multi_events, MAX(cnt) AS max_events_store_day
        FROM (
            SELECT date, store_nbr, COUNT(*) AS cnt
            FROM matched
            GROUP BY 1, 2
            HAVING COUNT(*) > 1
        )
        """
    ).fetchdf().iloc[0]
    print(
        f"holidays_events.csv: dates_with_multi_rows={hol_multi_date['dates_with_multi_rows']}, "
        f"max_rows_same_date={hol_multi_date['max_rows_same_date']}, exact_dup_rows={hol_dup_exact}, "
        f"store_dates_with_multi_active_events={hol_same_store_multi['store_dates_with_multi_events']}, "
        f"max_events_store_day={hol_same_store_multi['max_events_store_day']}"
    )


def audit_locale_mapping(con: duckdb.DuckDBPyConnection) -> None:
    print("\n" + "=" * 80)
    print("4. LOCALE_NAME VS STORES.CSV (CITY / STATE) VALIDATION")
    print("=" * 80)

    hol_p = _csv_path("holidays_events.csv")
    stores_p = _csv_path("stores.csv")
    df = con.execute(
        f"""
        SELECT
            h.locale,
            h.locale_name,
            COUNT(*) AS n_rows,
            SUM(CASE WHEN COALESCE(CAST(h.transferred AS BOOLEAN), FALSE) = FALSE THEN 1 ELSE 0 END) AS n_active_rows,
            CASE
                WHEN h.locale = 'National' THEN 'NATIONAL'
                WHEN h.locale = 'Regional' AND h.locale_name IN (SELECT DISTINCT state FROM read_csv_auto('{stores_p}', header=True)) THEN 'MATCH_STATE'
                WHEN h.locale = 'Local'    AND h.locale_name IN (SELECT DISTINCT city  FROM read_csv_auto('{stores_p}', header=True)) THEN 'MATCH_CITY'
                ELSE 'CHECK_MISMATCH'
            END AS match_status
        FROM read_csv_auto('{hol_p}', header=True) h
        GROUP BY 1, 2
        ORDER BY match_status, h.locale, h.locale_name
        """
    ).fetchdf()
    print(df.to_string(index=False))

    mismatches = df[df["match_status"] == "CHECK_MISMATCH"]
    if not mismatches.empty:
        print("\nDetected CHECK_MISMATCH rows (raw details for DE-05 reference):")
        detail = con.execute(
            f"""
            SELECT date, type, locale, locale_name, description, transferred
            FROM read_csv_auto('{hol_p}', header=True)
            WHERE (locale = 'Regional' AND locale_name NOT IN (SELECT DISTINCT state FROM read_csv_auto('{stores_p}', header=True)))
               OR (locale = 'Local'    AND locale_name NOT IN (SELECT DISTINCT city  FROM read_csv_auto('{stores_p}', header=True)))
               OR locale NOT IN ('National', 'Regional', 'Local')
            ORDER BY date
            """
        ).fetchdf()
        print(detail.to_string(index=False))


def audit_sample_submission(con: duckdb.DuckDBPyConnection) -> None:
    print("\n" + "=" * 80)
    print("5. SAMPLE_SUBMISSION.CSV VS TEST.CSV VALIDATION")
    print("=" * 80)

    test_p = _csv_path("test.csv")
    sub_p = _csv_path("sample_submission.csv")

    sub_cols = con.execute(
        f"DESCRIBE SELECT * FROM read_csv_auto('{sub_p}', header=True)"
    ).fetchdf()["column_name"].tolist()
    test_cnt = con.execute(f"SELECT COUNT(*) FROM read_csv_auto('{test_p}', header=True)").fetchone()[0]
    sub_cnt = con.execute(f"SELECT COUNT(*) FROM read_csv_auto('{sub_p}', header=True)").fetchone()[0]

    sub_dup_id = con.execute(
        f"SELECT COUNT(*) FROM (SELECT id FROM read_csv_auto('{sub_p}', header=True) GROUP BY 1 HAVING COUNT(*)>1)"
    ).fetchone()[0]
    missing_in_sub = con.execute(
        f"""
        SELECT COUNT(*) FROM read_csv_auto('{test_p}', header=True) t
        LEFT JOIN read_csv_auto('{sub_p}', header=True) s ON t.id = s.id
        WHERE s.id IS NULL
        """
    ).fetchone()[0]
    extra_in_sub = con.execute(
        f"""
        SELECT COUNT(*) FROM read_csv_auto('{sub_p}', header=True) s
        LEFT JOIN read_csv_auto('{test_p}', header=True) t ON s.id = t.id
        WHERE t.id IS NULL
        """
    ).fetchone()[0]
    order_mismatch = con.execute(
        f"""
        WITH t AS (
            SELECT ROW_NUMBER() OVER () AS rn, id FROM read_csv_auto('{test_p}', header=True)
        ),
        s AS (
            SELECT ROW_NUMBER() OVER () AS rn, id FROM read_csv_auto('{sub_p}', header=True)
        )
        SELECT COUNT(*) FROM t FULL OUTER JOIN s ON t.rn = s.rn
        WHERE t.id IS DISTINCT FROM s.id
        """
    ).fetchone()[0]
    sub_sales_stats = con.execute(
        f"""
        SELECT MIN(sales) AS min_sales, MAX(sales) AS max_sales, COUNT(DISTINCT sales) AS n_distinct_sales
        FROM read_csv_auto('{sub_p}', header=True)
        """
    ).fetchdf().iloc[0]

    print(f"Columns: {sub_cols}")
    print(f"test.csv rows: {test_cnt:,} | sample_submission.csv rows: {sub_cnt:,}")
    print(
        f"dup_id={sub_dup_id}, missing_in_sub={missing_in_sub}, "
        f"extra_in_sub={extra_in_sub}, positional_order_mismatch={order_mismatch}"
    )
    print(
        f"sample_submission.sales: min={sub_sales_stats['min_sales']}, "
        f"max={sub_sales_stats['max_sales']}, distinct={sub_sales_stats['n_distinct_sales']}"
    )


def main() -> None:
    verify_raw_files()
    con = duckdb.connect()
    try:
        audit_basic_and_nulls(con)
        audit_date_ranges(con)
        audit_anomalies(con)
        audit_locale_mapping(con)
        audit_sample_submission(con)
    finally:
        con.close()


if __name__ == "__main__":
    main()
