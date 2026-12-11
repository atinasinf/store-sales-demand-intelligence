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
