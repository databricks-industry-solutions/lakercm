"""The denials feed clock.

denials_feed_clock is a one-row Delta table: as_of_date DATE NOT NULL, set_at
TIMESTAMP, set_by STRING. The denials pipeline's generator reads as_of_date
instead of calling current_date(), so a recompute is a pure function of the
reference tables and the clock. Service dates run through as_of_date - 1, and
an event has happened only if it is dated before as_of_date.

Two writers set it to today's UTC date with INSERT OVERWRITE, using the SQL
built here so they agree:
  - the refresh job's first task (lakercm-denials-refresh, set_clock): this
    script's main(), on the job's serverless Spark;
  - the deploy's ensure step (scripts/create_denials_rca_layer.py), through
    the app warehouse.
Tests set it to a fixed date. It is never granted to readers.

    python3 scripts/denials_feed_clock.py --catalog <catalog> --schema <schema>
"""

from __future__ import annotations

import argparse
import os
import re
import sys

CLOCK_TABLE = "denials_feed_clock"
JOB_SET_BY = "lakercm-denials-refresh"
LAYER_SET_BY = "create_denials_rca_layer"

# Today's date in UTC whatever the session time zone is: current_timestamp()
# rendered in the session zone, shifted to UTC wall time, then truncated.
TODAY_UTC_SQL = "to_date(to_utc_timestamp(current_timestamp(), current_timezone()))"

_IDENT = re.compile(r"^[A-Za-z0-9_]+$")


def _check_identifier(kind: str, value: str) -> str:
    if not value or not _IDENT.fullmatch(value):
        raise ValueError(f"{kind} {value!r} must match {_IDENT.pattern}")
    return value


def clock_table(catalog: str, schema: str) -> str:
    """The clock's three-part name, after checking both parts."""
    _check_identifier("catalog", catalog)
    _check_identifier("schema", schema)
    return f"{catalog}.{schema}.{CLOCK_TABLE}"


def create_clock_sql(catalog: str, schema: str) -> str:
    return (
        f"CREATE TABLE IF NOT EXISTS {clock_table(catalog, schema)} ("
        "as_of_date DATE NOT NULL COMMENT 'The denials feed is generated as of this date: service dates run "
        "through the day before, and an event has happened only if it is dated before it.', "
        "set_at TIMESTAMP COMMENT 'When the clock was last set.', "
        "set_by STRING COMMENT 'Which writer set it: lakercm-denials-refresh (the daily job) or "
        "create_denials_rca_layer (the deploy ensure step).') "
        "COMMENT 'SYNTHETIC. The denials feed clock: one row, the as-of date the denials pipeline "
        "(lakercm-denials-pipeline) generates the synthetic remittance feed for. Never granted to readers.'"
    )


def set_clock_sql(catalog: str, schema: str, set_by: str) -> str:
    if set_by not in (JOB_SET_BY, LAYER_SET_BY):
        raise ValueError(f"set_by {set_by!r} is not a known clock writer")
    return (
        f"INSERT OVERWRITE {clock_table(catalog, schema)} "
        f"SELECT {TODAY_UTC_SQL} AS as_of_date, current_timestamp() AS set_at, '{set_by}' AS set_by"
    )


def read_clock_sql(catalog: str, schema: str) -> str:
    """One row: the clock's date (NULL when empty) and today's UTC date, both as ISO strings."""
    return (
        f"SELECT CAST(max(as_of_date) AS STRING) AS clock, CAST({TODAY_UTC_SQL} AS STRING) AS today "
        f"FROM {clock_table(catalog, schema)}"
    )


def main(argv: list[str] | None = None, spark=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--catalog", default=os.getenv("BUNDLE_VAR_catalog"))
    ap.add_argument("--schema", default=os.getenv("BUNDLE_VAR_lakercm_schema"))
    args = ap.parse_args(argv)
    if not args.catalog or not args.schema:
        print("error: --catalog and --schema are required", file=sys.stderr)
        return 2
    try:
        table = clock_table(args.catalog, args.schema)
    except ValueError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    if spark is None:
        from pyspark.sql import SparkSession

        spark = SparkSession.builder.getOrCreate()
    spark.sql(create_clock_sql(args.catalog, args.schema))
    before = spark.sql(read_clock_sql(args.catalog, args.schema)).collect()[0]
    spark.sql(set_clock_sql(args.catalog, args.schema, JOB_SET_BY))
    after = spark.sql(read_clock_sql(args.catalog, args.schema)).collect()[0]
    print(f"denials feed clock {table} set to {after[0]} (was {before[0] or 'none'})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
