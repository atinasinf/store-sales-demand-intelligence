"""DE-09: Automated Data Quality Gate (Bronze -> Silver -> Gold & ML Parquet).

Owner: TV3 | Reviewer: TV1
Run: pytest -v tests/test_data_quality.py
"""

from __future__ import annotations

from pathlib import Path

import duckdb
import pandas as pd
import pytest

DB_PATH = Path("data/warehouse/store_sales.duckdb")
PARQUET_PATH = Path("data/artifacts/ml_base_dataset.parquet")


@pytest.fixture(scope="module")
def db_con() -> duckdb.DuckDBPyConnection:
    """Open a read-only DuckDB connection to the local warehouse."""
    assert DB_PATH.is_file(), f"DuckDB warehouse not found: {DB_PATH}"
    con = duckdb.connect(str(DB_PATH), read_only=True)
    try:
        yield con
    finally:
        con.close()


def test_unique_fact_grain(db_con: duckdb.DuckDBPyConnection) -> None:
    """(1) gold.fact_sales_daily must be unique at (date_key, store_nbr, family_id)."""
    dup_count = db_con.execute(
        """
        SELECT COUNT(*)
        FROM (
            SELECT date_key, store_nbr, family_id
            FROM gold.fact_sales_daily
            GROUP BY 1, 2, 3
            HAVING COUNT(*) > 1
        )
        """
    ).fetchone()[0]
    assert dup_count == 0, f"Found {dup_count} duplicate grain keys in gold.fact_sales_daily"


def test_no_negative_or_null_sales(db_con: duckdb.DuckDBPyConnection) -> None:
    """(2) Sales must never be NULL or negative in Silver and Gold."""
    silver_bad = db_con.execute(
        """
        SELECT COUNT(*)
        FROM silver.sales_clean
        WHERE sales IS NULL OR sales < 0
        """
    ).fetchone()[0]
    gold_bad = db_con.execute(
        """
        SELECT COUNT(*)
        FROM gold.fact_sales_daily
        WHERE sales IS NULL OR sales < 0
        """
    ).fetchone()[0]
    assert silver_bad == 0, f"Found {silver_bad} invalid sales rows in silver.sales_clean"
    assert gold_bad == 0, f"Found {gold_bad} invalid sales rows in gold.fact_sales_daily"


def test_sales_conservation_bronze_silver_gold(db_con: duckdb.DuckDBPyConnection) -> None:
    """(3) Total SUM(sales) must be conserved across Bronze, Silver, and Gold."""
    bronze_sum = db_con.execute("SELECT SUM(sales) FROM bronze.train").fetchone()[0]
    silver_sum = db_con.execute("SELECT SUM(sales) FROM silver.sales_clean").fetchone()[0]
    gold_sum = db_con.execute("SELECT SUM(sales) FROM gold.fact_sales_daily").fetchone()[0]

    assert bronze_sum is not None and silver_sum is not None and gold_sum is not None
    assert abs(float(bronze_sum) - float(silver_sum)) < 1e-5, (
        f"Bronze vs Silver sales mismatch: bronze={bronze_sum}, silver={silver_sum}"
    )
    assert abs(float(silver_sum) - float(gold_sum)) < 1e-5, (
        f"Silver vs Gold sales mismatch: silver={silver_sum}, gold={gold_sum}"
    )


def test_oil_clean_no_nulls(db_con: duckdb.DuckDBPyConnection) -> None:
    """(4) Forward-filled oil price must have 0 NULLs in Silver and Gold."""
    silver_nulls = db_con.execute(
        "SELECT COUNT(*) FROM silver.oil_clean WHERE dcoilwtico_ffill IS NULL"
    ).fetchone()[0]
    gold_nulls = db_con.execute(
        "SELECT COUNT(*) FROM gold.dim_oil_daily WHERE dcoilwtico_ffill IS NULL"
    ).fetchone()[0]
    assert silver_nulls == 0, f"Found {silver_nulls} NULL dcoilwtico_ffill in silver.oil_clean"
    assert gold_nulls == 0, f"Found {gold_nulls} NULL dcoilwtico_ffill in gold.dim_oil_daily"


def test_oil_uses_latest_observation(db_con: duckdb.DuckDBPyConnection) -> None:
    """Preserve the locked first-day fallback and use only past observations thereafter."""
    mismatches = db_con.execute(
        """
        WITH observations AS (
            SELECT CAST(date AS DATE) AS date, CAST(dcoilwtico AS DOUBLE) AS price
            FROM bronze.oil
            WHERE dcoilwtico IS NOT NULL
        )
        SELECT s.date, s.dcoilwtico_ffill, COALESCE(o.price, 93.14) AS expected
        FROM silver.oil_clean s
        ASOF LEFT JOIN observations o ON s.date >= o.date
        WHERE s.dcoilwtico_ffill IS DISTINCT FROM COALESCE(o.price, 93.14)
           OR (o.date IS NULL AND s.date <> DATE '2013-01-01')
        LIMIT 5
        """
    ).fetchall()
    assert not mismatches, f"Oil price differs from the last available observation: {mismatches}"


def test_payday_cycle_matches_calendar(db_con: duckdb.DuckDBPyConnection) -> None:
    """Payday flags are set on the 15th and the last day of each month."""
    mismatches = db_con.execute(
        """
        SELECT date_key, is_payday_cycle
        FROM gold.dim_date
        WHERE is_payday_cycle IS DISTINCT FROM
            CAST(DAY(date_key) = 15 OR date_key = LAST_DAY(date_key) AS INTEGER)
        LIMIT 5
        """
    ).fetchall()
    assert not mismatches, f"Incorrect payday flags: {mismatches}"


def test_silver_holiday_flags_match_active_events(db_con: duckdb.DuckDBPyConnection) -> None:
    """Check transferred-event exclusion and each flag against Bronze at store-day grain."""
    mismatches = db_con.execute(
        """
        WITH expected AS (
            SELECT CAST(h.date AS DATE) AS date, s.store_nbr,
                   CAST(BOOL_OR(TRIM(h.type) IN ('Holiday', 'Transfer', 'Bridge', 'Additional'))
                        AS INTEGER) AS is_holiday_off,
                   CAST(BOOL_OR(TRIM(h.type) = 'Work Day') AS INTEGER) AS is_work_day,
                   CAST(BOOL_OR(TRIM(h.type) = 'Event') AS INTEGER) AS is_event,
                   COUNT(*) AS holiday_event_count
            FROM bronze.holidays_events h
            CROSS JOIN bronze.stores s
            WHERE CAST(h.transferred AS BOOLEAN) IS NOT TRUE
              AND (TRIM(h.locale) = 'National'
                   OR (TRIM(h.locale) = 'Regional' AND TRIM(h.locale_name) = TRIM(s.state))
                   OR (TRIM(h.locale) = 'Local' AND TRIM(h.locale_name) = TRIM(s.city)))
            GROUP BY 1, 2
        )
        SELECT date, store_nbr
        FROM expected e
        FULL OUTER JOIN silver.holidays_store_daily a USING (date, store_nbr)
        WHERE e.holiday_event_count IS DISTINCT FROM a.holiday_event_count
           OR e.is_holiday_off IS DISTINCT FROM a.is_holiday_off
           OR e.is_work_day IS DISTINCT FROM a.is_work_day
           OR e.is_event IS DISTINCT FROM a.is_event
        LIMIT 5
        """
    ).fetchall()
    assert not mismatches, f"Silver holidays differ from active Bronze events: {mismatches}"


def test_no_fanout_on_holiday_join(db_con: duckdb.DuckDBPyConnection) -> None:
    """(5) Holiday dim must be unique at (date_key, store_nbr) and cause 0 fan-out on join."""
    holiday_dups = db_con.execute(
        """
        SELECT COUNT(*)
        FROM (
            SELECT date_key, store_nbr
            FROM gold.dim_holiday_store_daily
            GROUP BY 1, 2
            HAVING COUNT(*) > 1
        )
        """
    ).fetchone()[0]
    assert holiday_dups == 0, (
        f"Found {holiday_dups} duplicate (date_key, store_nbr) keys in gold.dim_holiday_store_daily"
    )

    fact_count = db_con.execute("SELECT COUNT(*) FROM gold.fact_sales_daily").fetchone()[0]
    joined_count = db_con.execute(
        """
        SELECT COUNT(*)
        FROM gold.fact_sales_daily f
        LEFT JOIN gold.dim_holiday_store_daily h
          ON f.date_key = h.date_key
         AND f.store_nbr = h.store_nbr
        """
    ).fetchone()[0]
    assert joined_count == fact_count, (
        f"Fan-out detected on holiday join: fact={fact_count}, joined={joined_count}"
    )


def test_parquet_row_match_gold_fact(db_con: duckdb.DuckDBPyConnection) -> None:
    """(6) ml_base_dataset.parquet row count and key uniqueness must match gold.fact_sales_daily."""
    assert PARQUET_PATH.is_file(), f"Parquet artifact not found: {PARQUET_PATH}"

    gold_count = db_con.execute("SELECT COUNT(*) FROM gold.fact_sales_daily").fetchone()[0]
    df_keys = pd.read_parquet(PARQUET_PATH, columns=["date", "store_nbr", "family"])

    assert len(df_keys) == gold_count, (
        f"Parquet vs Gold row count mismatch: parquet={len(df_keys)}, gold={gold_count}"
    )
    assert not df_keys.duplicated(subset=["date", "store_nbr", "family"]).any(), (
        "Duplicate (date, store_nbr, family) rows found in ml_base_dataset.parquet"
    )


def test_silver_stores_and_transactions_integrity(db_con: duckdb.DuckDBPyConnection) -> None:
    """(7) silver.stores_clean and silver.transactions_clean must satisfy key & domain rules."""
    store_dups = db_con.execute(
        """
        SELECT COUNT(*)
        FROM (
            SELECT store_nbr
            FROM silver.stores_clean
            GROUP BY 1
            HAVING COUNT(*) > 1
        )
        """
    ).fetchone()[0]
    assert store_dups == 0, f"Found {store_dups} duplicate store_nbr in silver.stores_clean"

    bad_tx = db_con.execute(
        """
        SELECT COUNT(*)
        FROM silver.transactions_clean
        WHERE transactions IS NULL OR transactions < 0
        """
    ).fetchone()[0]
    assert bad_tx == 0, f"Found {bad_tx} invalid transactions in silver.transactions_clean"
