"""DE-03: Load raw Kaggle CSVs 1-to-1 into DuckDB schema `bronze.*` (idempotent)."""

from __future__ import annotations

import os
from pathlib import Path

import duckdb

DB_PATH = Path("data/warehouse/store_sales.duckdb")
RAW_DIR = Path("data/raw")
TABLES = (
    "train",
    "test",
    "stores",
    "oil",
    "holidays_events",
    "transactions",
)


def validate_raw_files(raw_dir: Path = RAW_DIR, tables: tuple[str, ...] = TABLES) -> list[Path]:
    """Ensure all 6 required Bronze CSV files exist before ingestion."""
    csv_paths: list[Path] = []
    missing: list[str] = []

    for table in tables:
        csv_path = raw_dir / f"{table}.csv"
        if not csv_path.is_file():
            missing.append(str(csv_path))
        else:
            csv_paths.append(csv_path)

    if missing:
        raise FileNotFoundError(
            "Missing required Kaggle CSV file(s) in data/raw/: " + ", ".join(missing)
        )

    return csv_paths


def load_bronze(db_path: Path = DB_PATH, raw_dir: Path = RAW_DIR) -> dict[str, int]:
    """Load the 6 raw CSV tables 1-to-1 into DuckDB `bronze.*` idempotently."""
    validate_raw_files(raw_dir=raw_dir, tables=TABLES)
    os.makedirs(db_path.parent, exist_ok=True)

    row_counts: dict[str, int] = {}
    con = duckdb.connect(str(db_path))
    try:
        con.execute("CREATE SCHEMA IF NOT EXISTS bronze;")
        for table in TABLES:
            csv_posix = (raw_dir / f"{table}.csv").as_posix()
            con.execute(
                f"""
                CREATE OR REPLACE TABLE bronze.{table} AS
                SELECT *, CURRENT_TIMESTAMP AS _ingested_at
                FROM read_csv_auto('{csv_posix}', header=True);
                """
            )
            cnt = con.execute(f"SELECT COUNT(*) FROM bronze.{table};").fetchone()[0]
            row_counts[table] = int(cnt)
            print(f"Loaded bronze.{table}: {cnt:,} rows")
    finally:
        con.close()

    return row_counts


def main() -> None:
    """CLI entrypoint for DE-03 Bronze ingestion."""
    load_bronze()


if __name__ == "__main__":
    main()
