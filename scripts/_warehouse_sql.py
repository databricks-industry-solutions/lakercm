"""Shared helpers for provisioning scripts that run SQL through the app warehouse.

Used by scripts/seed_reference_data.py, scripts/create_governance_layer.py,
scripts/create_semantic_layer.py and scripts/grant_catalog_perms.py.

Every one of those scripts writes (DDL, MERGE, GRANT), so find_warehouse_id
refuses a warehouse that cannot: the Lakehouse//RT warehouse that
serves the read paths is read-only by contract, even where it does not enforce
it (it executed a CREATE TABLE AS SELECT while rejecting DROP TABLE).

The databricks-sdk is imported lazily inside the functions, so a script that
imports this module stays importable — and its pure SQL builders unit-testable —
in an environment without the SDK.
"""

from __future__ import annotations

import sys
import time
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from databricks.sdk import WorkspaceClient

# How long to poll a statement that outlives the synchronous wait window.
STATEMENT_DEADLINE_SECONDS = 120

# Warehouse types that run DDL/DML. A Lakehouse//RT warehouse reads back as REALTIME,
# which the SDK's typed enum does not know (it parses as None), so the check
# reads the raw API response instead of EndpointInfo.warehouse_type.
WRITABLE_WAREHOUSE_TYPES = frozenset({"PRO", "CLASSIC"})


def find_warehouse_id(w: WorkspaceClient, name: str) -> str:
    """Resolve a writable SQL warehouse id by exact display name, or exit with guidance."""
    matches = [wh for wh in w.warehouses.list() if (wh.name or "") == name]
    if not matches:
        sys.exit(
            f"error: no SQL warehouse named {name!r} on this workspace. "
            f"Run the foundation bundle deploy first."
        )
    warehouse_id = matches[0].id
    raw = w.api_client.do("GET", f"/api/2.0/sql/warehouses/{warehouse_id}") or {}
    warehouse_type = raw.get("warehouse_type") or "unknown"
    if warehouse_type not in WRITABLE_WAREHOUSE_TYPES:
        sys.exit(
            f"error: SQL warehouse {name!r} is type {warehouse_type}, which cannot "
            f"run provisioning SQL (DDL, MERGE, GRANT). Point this step at the "
            f"standard warehouse (app_warehouse_name), not the read-only RT one."
        )
    return warehouse_id  # type: ignore[return-value]


def _run(w: WorkspaceClient, warehouse_id: str, statement: str, label: str):
    """Run one statement to completion and return the response; exit on failure."""
    from databricks.sdk.service.sql import StatementState

    print(f"  $ {label}")
    resp = w.statement_execution.execute_statement(
        warehouse_id=warehouse_id,
        statement=statement,
        wait_timeout="50s",
    )
    deadline = time.monotonic() + STATEMENT_DEADLINE_SECONDS
    while resp.status and resp.status.state in (
        StatementState.PENDING,
        StatementState.RUNNING,
    ):
        if time.monotonic() > deadline:
            sys.exit(f"error: statement timed out: {label}")
        time.sleep(2)
        resp = w.statement_execution.get_statement(resp.statement_id)
    state = resp.status.state if resp.status else None
    if state == StatementState.SUCCEEDED:
        print("    ok")
        return resp
    err = resp.status.error.message if resp.status and resp.status.error else "?"
    sys.exit(f"error: {label} failed (state={state}): {err}")


def execute(w: WorkspaceClient, warehouse_id: str, statement: str, label: str) -> None:
    """Run one statement to completion; exit non-zero (with the error) on failure."""
    _run(w, warehouse_id, statement, label)


def fetch_rows(
    w: WorkspaceClient, warehouse_id: str, statement: str, label: str
) -> list[list]:
    """Like `execute`, but return the result rows (first chunk: small results only)."""
    result = getattr(_run(w, warehouse_id, statement, label), "result", None)
    return [list(row) for row in (getattr(result, "data_array", None) or [])]


def table_columns(
    w: WorkspaceClient, warehouse_id: str, catalog: str, schema: str, table: str
) -> set[str]:
    """Lower-cased column names of catalog.schema.table; empty if it does not exist."""
    rows = fetch_rows(
        w,
        warehouse_id,
        f"SELECT column_name FROM {catalog}.information_schema.columns "
        f"WHERE table_schema = '{schema}' AND table_name = '{table}'",
        f"read columns of {schema}.{table}",
    )
    return {str(row[0]).lower() for row in rows if row and row[0]}
