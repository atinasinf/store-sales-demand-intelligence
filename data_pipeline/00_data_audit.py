"""Audit the seven Store Sales CSVs before loading them into Bronze."""

from datetime import timedelta
from pathlib import Path
import sys

import duckdb


RAW_DIR = Path(__file__).resolve().parents[1] / "data" / "raw"
SCHEMAS = {
    "train": "id date store_nbr family sales onpromotion",
    "test": "id date store_nbr family onpromotion",
    "sample_submission": "id sales",
    "stores": "store_nbr city state type cluster",
    "oil": "date dcoilwtico",
    "holidays_events": "date type locale locale_name description transferred",
    "transactions": "date store_nbr transactions",
}
ORDERED_FILES = {"test", "sample_submission"}
HORIZON = 16
EXPECTED_TEST_ROWS = 28_512


def print_query(connection, query):
    result = connection.execute(query)
    print(" | ".join(column[0] for column in result.description))
    for row in result.fetchall():
        print(" | ".join(map(str, row)))


def load_csv(connection, path, required):
    table = path.stem
    ordinality = " WITH ORDINALITY" if table in ORDERED_FILES else ""
    try:
        connection.execute(
            f"CREATE TEMP TABLE {table} AS "
            f"SELECT * FROM read_csv_auto(?, header = true){ordinality}",
            [str(path)],
        )
    except duckdb.Error as error:
        raise ValueError(f"{path.name}: could not read CSV ({error})") from error

    columns = dict(row[:2] for row in connection.execute(f"DESCRIBE {table}").fetchall())
    if ordinality:
        del columns["ordinality"]
    missing = [column for column in required if column not in columns]
    if missing:
        raise ValueError(f"{path.name}: missing columns: {', '.join(missing)}")
    if "date" in required and columns["date"] != "DATE":
        raise ValueError(f"{path.name}: date inferred as {columns['date']}, expected DATE")
    return columns


def profile(connection, path, columns, required):
    print(f"\n=== {path.name} ({path.stat().st_size:,} bytes) ===")
    print("Columns: " + ", ".join(f"{name} {kind}" for name, kind in columns.items()))
    print(f"Expected column order: {list(columns) == required}")

    aggregates = ["COUNT(*) AS row_count"]
    for name in columns:
        identifier = '"' + name.replace('"', '""') + '"'
        label = '"null_' + name.replace('"', '""') + '"'
        aggregates.append(f"COUNT(*) - COUNT({identifier}) AS {label}")
    if "date" in columns:
        aggregates += ["MIN(date) AS min_date", "MAX(date) AS max_date", "COUNT(DISTINCT date) AS n_days"]
    if "id" in columns:
        aggregates.append("COUNT(id) - COUNT(DISTINCT id) AS duplicate_id_rows")
    print_query(connection, f"SELECT {', '.join(aggregates)} FROM {path.stem}")


def print_calendar_gaps(connection, table):
    gaps = connection.execute(f"""
        SELECT day::DATE
        FROM generate_series((SELECT MIN(date) FROM {table}),
                             (SELECT MAX(date) FROM {table}), INTERVAL 1 DAY) AS calendar(day)
        EXCEPT SELECT date FROM {table}
        ORDER BY 1
    """).fetchall()
    days = ", ".join(str(day) for day, in gaps)
    print(f"Missing {table} calendar dates ({len(gaps)}): {days or 'none'}")


def check_sales_and_forecast(connection):
    print("\n=== Sales and forecast ===")
    print_calendar_gaps(connection, "train")
    print_query(connection, """
        SELECT COUNT(*) FILTER (WHERE sales < 0) AS negative_sales,
               COUNT(*) FILTER (WHERE sales IS NULL) AS missing_sales,
               COUNT(*) FILTER (WHERE sales = 0) AS zero_sales
        FROM train
    """)

    train_end, start, end, days, rows = connection.execute("""
        SELECT (SELECT MAX(date) FROM train), MIN(date), MAX(date),
               COUNT(DISTINCT date), COUNT(*) FROM test
    """).fetchone()
    follows_train = bool(train_end and start and start == train_end + timedelta(days=1))
    consecutive = bool(start and end and days == HORIZON == (end - start).days + 1)
    print(f"Test: {start} to {end}, {days} dates, {rows:,} rows (expected {EXPECTED_TEST_ROWS:,})")
    print(f"Starts after train: {follows_train} | {HORIZON} consecutive dates: {consecutive}")
    print_query(connection, """
        SELECT (SELECT COUNT(*) FROM test) AS test_rows,
               (SELECT COUNT(*) FROM sample_submission) AS submission_rows,
               COUNT(*) AS id_order_mismatches
        FROM test FULL OUTER JOIN sample_submission USING (ordinality)
        WHERE test.ordinality IS NULL OR sample_submission.ordinality IS NULL
           OR test.id::VARCHAR IS DISTINCT FROM sample_submission.id::VARCHAR
    """)


def check_stores_and_holidays(connection):
    print("\n=== Stores and holidays ===")
    print_query(connection, """
        SELECT COUNT(DISTINCT store_nbr) AS stores,
               list(DISTINCT type ORDER BY type) AS types,
               list(DISTINCT city ORDER BY city) AS cities,
               list(DISTINCT state ORDER BY state) AS states,
               list(DISTINCT cluster ORDER BY cluster) AS clusters
        FROM stores
    """)
    print_query(connection, """
        SELECT COUNT(*) FILTER (WHERE transferred IS TRUE) AS transferred_rows,
               COUNT(*) FILTER (WHERE type = 'Transfer') AS transfer_rows,
               COUNT(*) FILTER (WHERE type = 'Work Day') AS work_day_rows,
               COUNT(*) FILTER (WHERE type = 'Event') AS event_rows
        FROM holidays_events
    """)
    print_query(connection, """
        SELECT DISTINCT locale, locale_name,
               CASE
                   WHEN locale = 'Local' AND locale_name IN (SELECT city FROM stores) THEN 'MATCH_CITY'
                   WHEN locale = 'Regional' AND locale_name IN (SELECT state FROM stores) THEN 'MATCH_STATE'
                   WHEN locale = 'National' THEN 'NATIONAL'
                   ELSE 'CHECK_MISMATCH'
               END AS match_status
        FROM holidays_events
        ORDER BY match_status, locale, locale_name
    """)
    print_query(connection, """
        SELECT date, locale, locale_name, COUNT(*) AS events
        FROM holidays_events
        GROUP BY date, locale, locale_name
        HAVING COUNT(*) > 1
        ORDER BY date, locale, locale_name
    """)


def check_oil_and_transactions(connection):
    print("\n=== Oil and transactions ===")
    print_query(connection, """
        SELECT date AS first_oil_date, dcoilwtico IS NULL AS first_price_missing
        FROM oil ORDER BY date LIMIT 1
    """)
    print_query(connection, """
        SELECT MIN(date) <= (SELECT MIN(date) FROM train)
               AND MAX(date) >= (SELECT MAX(date) FROM test) AS covers_train_test_range
        FROM oil
    """)
    blanks = connection.execute("SELECT date FROM oil WHERE dcoilwtico IS NULL ORDER BY date").fetchall()
    print(f"Oil dates with blank prices ({len(blanks)}): " + ", ".join(str(day) for day, in blanks))
    print_calendar_gaps(connection, "oil")

    print_query(connection, """
        WITH train_days AS (SELECT DISTINCT date, store_nbr FROM train),
             transaction_days AS (SELECT DISTINCT date, store_nbr FROM transactions)
        SELECT COUNT(*) AS train_store_days, COUNT(transaction_days.date) AS matched_store_days,
               ROUND(100.0 * COUNT(transaction_days.date) / NULLIF(COUNT(*), 0), 2) AS match_pct,
               (SELECT MAX(date) FROM transactions) AS last_transaction_date,
               (SELECT COUNT(*) FROM (SELECT date FROM transactions INTERSECT SELECT date FROM test))
                   AS transaction_test_overlap_dates
        FROM train_days LEFT JOIN transaction_days USING (date, store_nbr)
    """)


def main():
    missing = [f"{name}.csv" for name in SCHEMAS if not (RAW_DIR / f"{name}.csv").is_file()]
    if missing:
        raise ValueError(f"Missing CSVs in {RAW_DIR}: {', '.join(missing)}")

    with duckdb.connect() as connection:
        for name, schema in SCHEMAS.items():
            path = RAW_DIR / f"{name}.csv"
            required = schema.split()
            columns = load_csv(connection, path, required)
            profile(connection, path, columns, required)
        check_sales_and_forecast(connection)
        check_stores_and_holidays(connection)
        check_oil_and_transactions(connection)


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError, duckdb.Error) as error:
        sys.exit(f"DE-02 audit failed: {error}")
