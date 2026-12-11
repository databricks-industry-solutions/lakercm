"""The denials RCA layer: the pipelines bundle's
`layer:create_denials_rca_layer` post step, after governance_layer.

Three steps, in this order.

A. The ensure step keeps the denials feed current, at most one pipeline
update per UTC day:
  1. Find the denials pipeline: the one pipeline named
     lakercm-denials-pipeline* whose catalog and schema are --catalog and
     --schema. None or more than one fails, naming every candidate. The layer step
     passes exactly --catalog, --schema, --warehouse-name and --phi-group, so
     the script resolves the pipeline itself.
  2. CREATE TABLE IF NOT EXISTS denials_feed_clock.
  3. Set the clock to today (UTC) if it's empty or older.
  4. If the clock moved, or fact_claim_line doesn't exist, or its as_of_date
     isn't the clock, run one update of the pipeline and wait for it. Then
     check fact_claim_line is as of the clock. Otherwise say the feed is
     current and don't run it.
B. The reader objects (scripts/denials_rca_sql.py): the three dims, the
   two secure views and the two metric views, each CREATE OR REPLACE VIEW
   followed at once by GRANT SELECT ... TO `account users` (a
   replaced view loses its grants). The secure views call governance_layer's
   mask_identifier, which runs earlier in the same post list.
C. The trusted functions (the same module): denial_change_drivers,
   denial_rca, emerging_denial_shifts, overturn_opportunity_summary and
   overturnable_denials, each CREATE OR REPLACE FUNCTION followed at once by
   GRANT EXECUTE ... TO `account users`. A SQL function body is checked at
   CREATE time, so they come after the facts and fact_claim_line_secure exist.
--skip-refresh skips step A only (manual runs only; the deploy step has no
skip flag, so on a deploy every step runs and fails closed).

    python3 scripts/create_denials_rca_layer.py --catalog C --schema S \
        --warehouse-name W [--phi-group G] [--skip-refresh]
"""

from __future__ import annotations

import argparse
import os
import sys
import time

# databricks-sdk is imported lazily (in main(), and inside the shared
# _warehouse_sql helpers), so this module imports without it.
from _warehouse_sql import execute, fetch_rows, find_warehouse_id, table_columns
from denials_feed_clock import (
    CLOCK_TABLE,
    LAYER_SET_BY,
    create_clock_sql,
    read_clock_sql,
    set_clock_sql,
)
from denials_rca_sql import function_statements, reader_statements

PIPELINE_PREFIX = "lakercm-denials-pipeline"
FACT_TABLE = "fact_claim_line"
DEFAULT_PHI_GROUP = "lakercm-phi-readers"
UPDATE_TIMEOUT_SECONDS = 1800
POLL_SECONDS = 10


class LayerError(SystemExit):
    """A failure the deploy must see: exits 1 with the message on stderr."""

    def __init__(self, message: str):
        print(f"error: {message}", file=sys.stderr)
        super().__init__(1)


def decide(
    clock_before: str | None, today: str, fact_as_of: str | None
) -> tuple[bool, str, bool]:
    """(set the clock?, the clock after, run the pipeline?), from ISO dates."""
    move = clock_before is None or clock_before < today
    clock = today if move else clock_before
    run = move or fact_as_of is None or fact_as_of != clock
    return move, clock, run


def _spec_schema(spec) -> str | None:
    return getattr(spec, "schema", None) or getattr(spec, "target", None)


def find_denials_pipeline(w, catalog: str, schema: str) -> tuple[str, str]:
    """(pipeline_id, name) of the one denials pipeline writing to catalog.schema."""
    candidates = []
    for info in w.pipelines.list_pipelines(filter=f"name LIKE '{PIPELINE_PREFIX}%'"):
        name = info.name or ""
        if not name.startswith(PIPELINE_PREFIX):
            continue
        spec = w.pipelines.get(info.pipeline_id).spec
        candidates.append(
            (info.pipeline_id, name, getattr(spec, "catalog", None), _spec_schema(spec))
        )
    matches = [c for c in candidates if c[2] == catalog and c[3] == schema]
    if len(matches) != 1:
        listed = (
            "; ".join(f"{n} ({i}) -> {c}.{s}" for i, n, c, s in candidates) or "none"
        )
        raise LayerError(
            f"expected exactly one pipeline named {PIPELINE_PREFIX}* writing to "
            f"{catalog}.{schema}, found {len(matches)}. Candidates: {listed}. "
            "The pipelines bundle deploys it (bundles/pipelines/resources/denials_pipeline.yml)."
        )
    return matches[0][0], matches[0][1]


def run_pipeline_update(
    w, pipeline_id: str, name: str, timeout_s: int = UPDATE_TIMEOUT_SECONDS
) -> None:
    """Start one update (or wait on the one already running) and wait for it.

    The pattern of create_semantic_layer.py's _run_pipeline_update.
    """
    try:
        update_id = w.pipelines.start_update(pipeline_id).update_id
        print(f"  started update {update_id}")
    except Exception as e:  # noqa: BLE001 - the SDK raises a generic error for 409
        if "already" not in str(e).lower() and "409" not in str(e):
            raise
        latest = (w.pipelines.get(pipeline_id).latest_updates or [None])[0]
        update_id = latest.update_id if latest else None
        print(f"  update already in flight; waiting on {update_id}")
    if not update_id:
        raise LayerError(f"could not start or find an update of {name}")
    deadline = time.monotonic() + timeout_s
    while True:
        state = w.pipelines.get_update(pipeline_id, update_id).update.state
        state = str(getattr(state, "value", state))
        if state == "COMPLETED":
            print("  update COMPLETED")
            return
        if state in ("FAILED", "CANCELED"):
            raise LayerError(
                f"{name} update {update_id} ended {state}. Common causes: a reference "
                "table the feed reads is missing (the reference_data bundle seeds them), "
                "or a silver or gold expectation failed (the update's event log names it)."
            )
        if time.monotonic() > deadline:
            raise LayerError(
                f"{name} update {update_id} timed out after {timeout_s} s ({state})"
            )
        time.sleep(POLL_SECONDS)


def _fact_as_of(w, wh_id: str, catalog: str, schema: str) -> str | None:
    if not table_columns(w, wh_id, catalog, schema, FACT_TABLE):
        return None
    rows = fetch_rows(
        w,
        wh_id,
        f"SELECT CAST(max(as_of_date) AS STRING) FROM {catalog}.{schema}.{FACT_TABLE}",
        f"read {FACT_TABLE} as_of_date",
    )
    return rows[0][0] if rows and rows[0] else None


def ensure_feed_current(
    w, wh_id: str, catalog: str, schema: str, timeout_s: int = UPDATE_TIMEOUT_SECONDS
) -> None:
    pipeline_id, name = find_denials_pipeline(w, catalog, schema)
    execute(
        w,
        wh_id,
        create_clock_sql(catalog, schema),
        f"CREATE IF NOT EXISTS {CLOCK_TABLE}",
    )
    rows = fetch_rows(w, wh_id, read_clock_sql(catalog, schema), f"read {CLOCK_TABLE}")
    if not rows or not rows[0] or not rows[0][1]:
        raise LayerError(f"could not read {CLOCK_TABLE} or today's date")
    clock_before, today = rows[0][0], rows[0][1]
    fact_as_of = _fact_as_of(w, wh_id, catalog, schema)
    move, clock, run = decide(clock_before, today, fact_as_of)
    if move:
        execute(
            w,
            wh_id,
            set_clock_sql(catalog, schema, LAYER_SET_BY),
            f"INSERT OVERWRITE {CLOCK_TABLE}",
        )
        print(f"denials feed clock set to {clock} (was {clock_before or 'none'})")
    if not run:
        print(f"denials feed is current (as of {clock}); not re-running {name}")
        return
    print(f"Ensuring the denials feed is current: running {name} ({pipeline_id})")
    run_pipeline_update(w, pipeline_id, name, timeout_s)
    after = _fact_as_of(w, wh_id, catalog, schema)
    if after != clock:
        raise LayerError(
            f"{name} finished, but {catalog}.{schema}.{FACT_TABLE} is as of "
            f"{after or 'nothing'}, not the clock {clock}"
        )
    print(f"denials feed is current (as of {clock})")


def create_reader_objects(w, wh_id: str, catalog: str, schema: str) -> None:
    """Step B: each reader view, then its grant, in denials_rca_sql's order."""
    for label, statement in reader_statements(catalog, schema):
        execute(w, wh_id, statement, label)


def create_trusted_functions(w, wh_id: str, catalog: str, schema: str) -> None:
    """Step C: each trusted function, then its EXECUTE grant."""
    for label, statement in function_statements(catalog, schema):
        execute(w, wh_id, statement, label)


def main(argv: list[str] | None = None, w=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--catalog", default=os.getenv("BUNDLE_VAR_catalog"))
    ap.add_argument(
        "--schema", default=os.getenv("BUNDLE_VAR_lakercm_schema", "lakercm")
    )
    ap.add_argument(
        "--warehouse-name",
        default=os.getenv("BUNDLE_VAR_app_warehouse_name")
        or os.getenv("BUNDLE_VAR_warehouse_name", "lakercm_sql_warehouse"),
    )
    ap.add_argument(
        "--phi-group",
        default=os.getenv("BUNDLE_VAR_phi_reader_group", DEFAULT_PHI_GROUP),
        help=(
            "accepted for the layer step contract; the secure views call "
            "governance_layer's mask_identifier, which already holds the group"
        ),
    )
    ap.add_argument(
        "--skip-refresh",
        action="store_true",
        help=(
            "skip the ensure step (clock and pipeline update) and only create "
            "the reader views and the trusted functions; manual runs only"
        ),
    )
    ap.add_argument("--timeout", type=int, default=UPDATE_TIMEOUT_SECONDS)
    args = ap.parse_args(argv)
    if not args.catalog:
        print(
            "error: --catalog is required (or set BUNDLE_VAR_catalog)", file=sys.stderr
        )
        return 2
    try:
        create_clock_sql(args.catalog, args.schema)
        reader_statements(args.catalog, args.schema)
        function_statements(args.catalog, args.schema)
    except ValueError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    if w is None:
        from databricks.sdk import WorkspaceClient

        w = WorkspaceClient()
    wh_id = find_warehouse_id(w, args.warehouse_name)
    print(
        f"Denials RCA layer in {args.catalog}.{args.schema} via warehouse "
        f"{args.warehouse_name!r} ({wh_id})"
    )
    if args.skip_refresh:
        print("Skipping the denials feed ensure step (--skip-refresh)")
    else:
        ensure_feed_current(w, wh_id, args.catalog, args.schema, args.timeout)
    create_reader_objects(w, wh_id, args.catalog, args.schema)
    create_trusted_functions(w, wh_id, args.catalog, args.schema)
    return 0


if __name__ == "__main__":
    sys.exit(main())
