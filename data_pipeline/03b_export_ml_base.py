"""DE-08: Export clean ML base dataset from DuckDB Gold Star Schema to Parquet.

Owner: TV2 | Reviewer: TV3
Reads 1 Fact + 5 Dimensions from `gold.*` without computing any global
aggregations, scalers, or clusters (anti-leakage boundary before Stage 3).
"""

from __future__ import annotations

import os
import time
from pathlib import Path

import duckdb
import pandas as pd

DB_PATH = Path("data/warehouse/store_sales.duckdb")
PARQUET_PATH = Path("data/artifacts/ml_base_dataset.parquet")
REQUIRED_GOLD_TABLES = (
    "fact_sales_daily",
    "dim_date",
    "dim_store",
    "dim_product_family",
    "dim_holiday_store_daily",
    "dim_oil_daily",
)


def validate_gold_tables(con: duckdb.DuckDBPyConnection) -> None:
    """Verify all required Gold Star Schema tables exist before exporting."""
    rows = con.execute(
        """
        SELECT table_name
        FROM information_schema.tables
        WHERE table_schema = 'gold'
        """
    ).fetchall()
    existing = {r[0] for r in rows}
    missing = [t for t in REQUIRED_GOLD_TABLES if t not in existing]
    if missing:
        raise RuntimeError(
            "Missing required Gold tables in DuckDB (run DE-04, DE-06, DE-07 first): "
            + ", ".join(f"gold.{t}" for t in missing)
        )


def export_ml_base(
    db_path: Path = DB_PATH,
    parquet_path: Path = PARQUET_PATH,
) -> tuple[int, int, float]:
    """Join Gold Star Schema tables and export ml_base_dataset.parquet (ZSTD)."""
    if not db_path.is_file():
        raise FileNotFoundError(f"DuckDB database not found: {db_path}")

    os.makedirs(parquet_path.parent, exist_ok=True)
    out_posix = parquet_path.as_posix()

    con = duckdb.connect(str(db_path), read_only=True)
    try:
        validate_gold_tables(con)

        gold_count = int(
            con.execute("SELECT COUNT(*) FROM gold.fact_sales_daily;").fetchone()[0]
        )

        con.execute(
            f"""
            COPY (
                SELECT
                    f.date_key AS date,
                    f.store_nbr,
                    pf.family_name AS family,
                    f.sales,
                    f.onpromotion,
                    f.transactions_day,
                    f.is_missing_day,
                    d.year,
                    d.quarter,
                    d.month,
                    d.day,
                    d.day_of_week,
                    d.is_weekend,
                    d.day_of_year,
                    d.is_payday_cycle,
                    st.city,
                    st.state,
                    st.store_type,
                    st.orig_cluster_kaggle,
                    o.dcoilwtico_ffill,
                    COALESCE(h.is_holiday_off, 0) AS is_holiday_off,
                    COALESCE(h.is_national_holiday, 0) AS is_national_holiday,
                    COALESCE(h.is_regional_holiday, 0) AS is_regional_holiday,
                    COALESCE(h.is_local_holiday, 0) AS is_local_holiday,
                    COALESCE(h.is_work_day, 0) AS is_work_day,
                    COALESCE(h.is_event, 0) AS is_event
                FROM gold.fact_sales_daily f
                JOIN gold.dim_date d
                  ON f.date_key = d.date_key
                JOIN gold.dim_store st
                  ON f.store_nbr = st.store_nbr
                JOIN gold.dim_product_family pf
                  ON f.family_id = pf.family_id
                JOIN gold.dim_oil_daily o
                  ON f.date_key = o.date_key
                LEFT JOIN gold.dim_holiday_store_daily h
                  ON f.date_key = h.date_key AND f.store_nbr = h.store_nbr
                ORDER BY f.store_nbr, pf.family_name, f.date_key
            ) TO '{out_posix}' (FORMAT PARQUET, COMPRESSION ZSTD);
            """
        )
    finally:
        con.close()

    t0 = time.time()
    df = pd.read_parquet(parquet_path)
    read_seconds = time.time() - t0
    size_mb = os.path.getsize(parquet_path) / (1024 * 1024)

    assert len(df) == gold_count, (
        f"Row count mismatch: Gold={gold_count:,}, Parquet={len(df):,}"
    )

    print(
        f"Exported & verified {len(df):,} rows x {df.shape[1]} cols "
        f"({size_mb:.2f} MB) in {read_seconds:.2f}s"
    )
    return len(df), df.shape[1], read_seconds


def main() -> None:
    """CLI entrypoint for DE-08 Parquet export."""
    export_ml_base()


if __name__ == "__main__":
    main()
