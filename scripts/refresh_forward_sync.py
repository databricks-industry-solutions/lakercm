#!/usr/bin/env python3
"""Refresh the Lakebase copy of gold_extraction_labels, then re-assert its grants.

WHY THIS EXISTS:
    The reviewer app, the agent's document tools and the embedding job all read
    `<schema>.gold_extraction_labels_sync` in Lakebase Postgres — a synced table
    fed from the Unity Catalog gold table.

    Its real job is the GRANTS. The sync service OWNS the schema and table it
    creates, so the `ALTER DEFAULT PRIVILEGES` the reviewer app's migrations set
    does not reach them: a freshly created copy comes back readable only by its
    owner, and the apps see "relation does not exist" or a permission error.
    Re-asserting USAGE + SELECT is idempotent and cheap, so it runs every time.

    Whether it also asks for an update depends on the copy's OWN scheduling
    policy, which it reads off the table rather than being told:

      CONTINUOUS (both targets today) — nothing to ask for. The sync service
          keeps a pipeline resident and applies each Change Data Feed commit
          within seconds, so this only confirms the stream is healthy.
      TRIGGERED — start an update and wait for THAT update to finish, by id.

    A synced table cannot be updated in place (the update API is unimplemented
    and `w.postgres` has no update method at all), so whatever the platform
    reports IS the deployed spec. Reading it beats a flag that can drift.

REQUIRED ENV (or flags):
    BUNDLE_VAR_catalog, BUNDLE_VAR_lakercm_schema,
    BUNDLE_VAR_lakebase_pg_host, BUNDLE_VAR_lakebase_project_id,
    BUNDLE_VAR_lakebase_branch_id, BUNDLE_VAR_lakebase_endpoint_id

Usage:
    source ~/.lakercm/<target>.env
    python3 scripts/refresh_forward_sync.py [--wait-seconds N] [--no-refresh]
"""

from __future__ import annotations

import argparse
import os
import sys
import time

POLL_SECONDS = 10
# A copy created moments ago is not yet readable through Unity Catalog.
REGISTRATION_WAIT_SECONDS = 120
# databricks.sdk.service.postgres.SyncedTableState, by name. A TRIGGERED table
# sits in ONLINE_NO_PENDING_UPDATE between updates and passes through
# ONLINE_TRIGGERED_UPDATE while one runs, so that one is "still working".
READY_STATES = {
    "SYNCED_TABLE_ONLINE",
    "SYNCED_TABLE_ONLINE_NO_PENDING_UPDATE",
    "SYNCED_TABLE_ONLINE_CONTINUOUS_UPDATE",
}
FAILED_STATES = {
    "SYNCED_TABLE_OFFLINE",
    "SYNCED_TABLE_OFFLINE_FAILED",
    "SYNCED_TABLE_ONLINE_PIPELINE_FAILED",
}
# databricks.sdk.service.pipelines.UpdateInfoState, by name. An update that
# reaches one of these has stopped; every other state is still in flight.
UPDATE_DONE_STATES = {"COMPLETED"}
UPDATE_FAILED_STATES = {"FAILED", "CANCELED"}


def _env(name: str, default: str = "") -> str:
    return os.getenv(f"BUNDLE_VAR_{name}", default).strip()


def synced_table_id(catalog: str, schema: str) -> str:
    return f"{catalog}.{schema}.gold_extraction_labels_sync"


def _get_table(w, table_id: str):
    """Read the synced table.

    It must go through the DATABASE api. The SDK also ships
    `w.postgres.get_synced_table`, but that route does not exist on the
    workspace — it raises NotFound for the API itself ("No API found for 'GET
    /postgres/<name>'"), which an earlier version of this script reported as a
    missing table while the table was online. The database api is the one REST
    exposes at /api/2.0/database/synced_tables/<name>.
    """
    return w.database.get_synced_database_table(name=table_id)


def _sync_status(table):
    """The sync status, whichever of the two SDK models the table came from.

    `database.SyncedDatabaseTable` calls it `data_synchronization_status`;
    `postgres.SyncedTable` calls the same thing `status`.
    """
    return getattr(table, "data_synchronization_status", None) or getattr(
        table, "status", None
    )


def _state(table) -> str:
    """The synced table's detailed state as a plain name (SyncedTableState)."""
    state = getattr(_sync_status(table), "detailed_state", None)
    return getattr(state, "name", None) or str(state or "UNKNOWN")


def _pipeline_id(table) -> str | None:
    """The pipeline that copies the rows; an update is triggered through it."""
    return getattr(_sync_status(table), "pipeline_id", None)


def _policy(table) -> str:
    """The copy's scheduling policy, by name (CONTINUOUS / TRIGGERED / SNAPSHOT)."""
    policy = getattr(getattr(table, "spec", None), "scheduling_policy", None)
    return getattr(policy, "name", None) or str(policy or "UNKNOWN")


def _read_when_registered(w, table_id: str):
    """The synced table, waiting out the lag between creation and UC visibility.

    `bundle deploy` returns as soon as the resource is created, so this post-step
    can beat the registration (observed on dev: created 19:18:03, readable
    19:18:26).
    """
    from databricks.sdk.errors import NotFound

    deadline = time.monotonic() + REGISTRATION_WAIT_SECONDS
    while True:
        try:
            return _get_table(w, table_id)
        except NotFound as exc:
            if time.monotonic() >= deadline:
                # Report what the platform said. A route error and a missing
                # table both arrive as NotFound, and reading one as the other
                # is what made this step lie about a healthy copy.
                sys.exit(
                    f"error: cannot read {table_id} after "
                    f"{REGISTRATION_WAIT_SECONDS}s ({exc}). If the copy is "
                    "genuinely missing, the lakebase_sync bundle creates it: "
                    "deploy that bundle first, or pass --no-refresh to only "
                    "re-assert grants."
                )
            time.sleep(POLL_SECONDS)


def _await_update(w, table_id: str, pipeline_id: str, update_id: str, wait: int) -> str:
    """Wait for the update we started, identified by its id.

    NOT by the table's state. A TRIGGERED table sits in ONLINE_NO_PENDING_UPDATE
    between updates, and `start_update` returns before the state flips to
    ONLINE_TRIGGERED_UPDATE — so polling the state matched a "ready" state on the
    first read and this step reported the copy current before the update had
    begun. An update's own state is unambiguous, and it is also correct when
    there is nothing to copy (the update completes as a no-op, where waiting for
    a commit version to advance would hang to the timeout).
    """
    deadline = time.monotonic() + wait
    while True:
        info = w.pipelines.get_update(
            pipeline_id=pipeline_id, update_id=update_id
        ).update
        name = getattr(getattr(info, "state", None), "name", None) or "UNKNOWN"
        if name in UPDATE_FAILED_STATES:
            sys.exit(f"error: update {update_id} on {table_id} is {name}")
        if name in UPDATE_DONE_STATES:
            state = _state(_get_table(w, table_id))
            print(f"  update {update_id[:8]} {name}; {table_id}: {state}")
            if state in FAILED_STATES:
                sys.exit(f"error: {table_id} is {state}")
            return state
        if time.monotonic() > deadline:
            print(
                f"  WARNING: update {update_id[:8]} is still {name} after {wait}s; "
                "the copy will catch up on its own — the apps read whatever has "
                "landed."
            )
            return _state(_get_table(w, table_id))
        time.sleep(POLL_SECONDS)


def _await_healthy(w, table_id: str, wait: int) -> str:
    """Wait for a CONTINUOUS copy to report a healthy streaming state."""
    deadline = time.monotonic() + wait
    while True:
        state = _state(_get_table(w, table_id))
        if state in FAILED_STATES:
            sys.exit(f"error: {table_id} is {state}")
        if state in READY_STATES:
            print(f"  {table_id}: {state}")
            return state
        if time.monotonic() > deadline:
            print(
                f"  WARNING: {table_id} is still {state} after {wait}s; the "
                "stream will catch up on its own — the apps read whatever has "
                "landed."
            )
            return state
        time.sleep(POLL_SECONDS)


def refresh(w, table_id: str, wait_seconds: int) -> str:
    """Bring the copy up to date, the way its own policy requires.

    Returns the final state.
    """
    table = _read_when_registered(w, table_id)
    policy = _policy(table)
    print(f"  {table_id}: {_state(table)} ({policy})")

    if policy == "CONTINUOUS":
        # Nothing to ask for: the sync service keeps its pipeline resident and
        # applies each Change Data Feed commit within seconds. `start_update` is
        # not how a continuous copy is refreshed.
        return _await_healthy(w, table_id, wait_seconds)

    pipeline_id = _pipeline_id(table)
    if not pipeline_id:
        print("  no pipeline id on the synced table — nothing to trigger")
        return _state(table)
    update = w.pipelines.start_update(pipeline_id=pipeline_id)
    print(f"  started update {update.update_id} on pipeline {pipeline_id}")
    return _await_update(w, table_id, pipeline_id, update.update_id, wait_seconds)


def grant_app_access(w, schema: str, endpoint: str = "") -> None:
    """USAGE + SELECT on the synced schema, which its owner does not grant.

    Connects as the deploying identity with a short-lived Lakebase credential —
    the same psycopg path scripts/migrate_checkpointer_to_group_role.py uses.
    """
    import psycopg

    host = _env("lakebase_pg_host")
    # The endpoint is passed in, because rebuilding it from BUNDLE_VAR_* here
    # defaulted to the PROD project/branch: those values live in the target
    # block of _shared/targets.yml, not in the env file, so a dev deploy left
    # them unset and this asked prod for a credential
    # ('projects/lakercm/branches/prod/...' while deploying lakercm-dev).
    endpoint = endpoint or (
        f"projects/{_env('lakebase_project_id', 'lakercm')}"
        f"/branches/{_env('lakebase_branch_id', 'prod')}"
        f"/endpoints/{_env('lakebase_endpoint_id', 'primary')}"
    )
    if not host or host == "PENDING":
        print("  no Lakebase host yet — skipping the grants")
        return
    me = w.current_user.me()
    cred = w.postgres.generate_database_credential(endpoint=endpoint)
    try:
        with psycopg.connect(
            autocommit=True,
            host=host,
            port=5432,
            dbname="databricks_postgres",
            user=me.user_name,
            password=cred.token,
            sslmode="require",
        ) as conn:
            with conn.cursor() as cur:
                for statement in (
                    f'GRANT USAGE ON SCHEMA "{schema}" TO PUBLIC',
                    f'GRANT SELECT ON ALL TABLES IN SCHEMA "{schema}" TO PUBLIC',
                ):
                    cur.execute(statement)
                    print(f"  {statement}")
    except Exception as exc:  # noqa: BLE001 — a grant failure must not fail a deploy
        print(
            f"  WARNING: could not re-assert grants on {schema} "
            f"({type(exc).__name__}: {exc}). The apps will report the copy as "
            "unavailable until someone with ownership grants USAGE + SELECT."
        )


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--catalog", default=_env("catalog"))
    ap.add_argument("--schema", default=_env("lakercm_schema", "lakercm"))
    ap.add_argument("--wait-seconds", type=int, default=900)
    ap.add_argument(
        "--endpoint",
        default="",
        help="full Lakebase endpoint name (projects/<p>/branches/<b>/endpoints/<e>); "
        "the deploy passes the target's, which is NOT derivable from the env file",
    )
    ap.add_argument(
        "--no-refresh",
        action="store_true",
        help="only re-assert grants; do not read or wait on the copy",
    )
    args = ap.parse_args()
    if not args.catalog:
        sys.exit("error: --catalog (or BUNDLE_VAR_catalog) is required")

    from databricks.sdk import WorkspaceClient

    w = WorkspaceClient()
    table_id = synced_table_id(args.catalog, args.schema)
    print(f"Forward sync: {table_id}")
    if not args.no_refresh:
        refresh(w, table_id, args.wait_seconds)
    # A grant this cannot make is a warning, not a failed deploy: the synced
    # table is already online by here, and the apps re-assert their own grants
    # on boot. Before this, a bad endpoint aborted the whole deploy after the
    # table had come up fine.
    try:
        grant_app_access(w, args.schema, args.endpoint)
    except Exception as e:  # noqa: BLE001
        print(f"  WARNING: could not grant app access ({e})")
        print("  The synced table is online; re-run this step once the Lakebase")
        print("  endpoint is reachable, or let the apps assert their own grants.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
