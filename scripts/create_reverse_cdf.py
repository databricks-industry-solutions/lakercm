#!/usr/bin/env python3
"""Ensure the Lakebase -> Unity Catalog change data feed the analytics pipeline reads.

WHY THIS EXISTS:
    The analytics pipeline (bundles/pipelines/resources/analytics_pipeline.yml)
    reads two Unity Catalog mirror tables, lb_medical_documents_history and
    lb_document_extraction_reviews_history. Lakebase writes them from the
    reviewer app's Postgres `public` schema through a change data feed (CDF)
    config, the branch page's "Lakehouse sync". A CDF config is not a
    Databricks Asset Bundle resource type (the API, CLI and terraform provider
    have one; DABs does not), and it used to be created by hand once per data
    plane, so every new environment's analytics layer and Genie space waited
    on someone doing it.

WHAT IT DOES (idempotent):
    1. Finds the branch's databricks_postgres database. The CDF API takes the
       database's resource path, whose id (databricks-postgres) is not the
       Postgres name.
    2. Creates the CDF config for Postgres schema `public` into
       <catalog>.<schema>, with the id `public` that prod's hand-made config
       has. A config is immutable, so one that already feeds another schema is
       an error, never silently replaced.
    3. Waits until each table the analytics pipeline reads is streaming and its
       mirror table exists.

PREREQS:
    The reviewer app has booted on this branch. Its migrations create
    public.medical_documents and public.document_extraction_reviews with
    REPLICA IDENTITY FULL, which the feed requires, so this runs as an apps
    bundle post-step, after the apps start. The deploying principal needs CAN
    MANAGE on the Lakebase project and CREATE TABLE on the schema. The mirror
    tables it creates belong to that principal.

Usage:
    source ~/.lakercm/<target>.env
    python3 scripts/create_reverse_cdf.py --project lakercm --branch prod \\
        [--catalog X] [--schema Y] [--wait-seconds N]
"""

from __future__ import annotations

import argparse
import os
import sys
import time

POSTGRES_DATABASE = "databricks_postgres"
POSTGRES_SCHEMA = "public"
CDF_CONFIG_ID = "public"
# The Postgres tables the analytics pipeline reads through the feed. Each is
# mirrored to lb_<table>_history (its cdc_docs_table / cdc_reviews_table).
FED_TABLES = (
    "medical_documents",
    "document_extraction_reviews",
    # Agent review proposals (migration 000033). The feed covers the whole
    # `public` schema, so it is picked up automatically; listing it here makes
    # the deploy WAIT for it to stream rather than discovering months later that
    # the acceptance analytics have no source.
    "document_review_proposals",
)
STREAMING = "CDF_STATE_STREAMING"
# Neither recovers by waiting: SKIPPED means the feed rejected the table (such
# as a missing REPLICA IDENTITY FULL), TERMINATED that it stopped for good.
FAILED_STATES = ("CDF_STATE_SKIPPED", "CDF_STATE_TERMINATED")
# Prod's feed streamed both tables within seconds of the config's creation.
DEFAULT_WAIT_SECONDS = 600
POLL_SECONDS = 10


def mirror_table(catalog: str, schema: str, table: str) -> str:
    return f"{catalog}.{schema}.lb_{table}_history"


def find_database(w, branch: str) -> str:
    """The resource path of the branch's databricks_postgres database."""
    for db in w.postgres.list_databases(parent=branch):
        if getattr(db.status, "postgres_database", None) == POSTGRES_DATABASE:
            return db.name
    sys.exit(f"error: {branch} has no {POSTGRES_DATABASE!r} database")


def ensure_config(w, database: str, catalog: str, schema: str) -> str:
    """Create the `public` CDF config unless it exists; return its name."""
    from databricks.sdk.errors import NotFound
    from databricks.sdk.service.postgres import CdfConfig

    try:
        configs = list(w.postgres.list_cdf_configs(parent=database))
    except NotFound:
        # The list answers 404 rather than an empty page when none exist.
        configs = []
    for config in configs:
        if config.postgres_schema != POSTGRES_SCHEMA:
            continue
        if (config.catalog, config.schema) != (catalog, schema):
            sys.exit(
                f"error: {config.name} already feeds Postgres schema "
                f"{POSTGRES_SCHEMA!r} into {config.catalog}.{config.schema}, not "
                f"{catalog}.{schema}. A CDF config is immutable: if the target "
                "really moved, delete it (databricks postgres delete-cdf-config) "
                "and re-run this script."
            )
        print(f"  CDF config {config.name} already feeds {catalog}.{schema}")
        return config.name
    print(f"  creating CDF config {POSTGRES_SCHEMA!r} -> {catalog}.{schema}")
    created = w.postgres.create_cdf_config(
        parent=database,
        cdf_config=CdfConfig(
            catalog=catalog, schema=schema, postgres_schema=POSTGRES_SCHEMA
        ),
        cdf_config_id=CDF_CONFIG_ID,
    ).wait()
    return created.name or f"{database}/cdf-configs/{CDF_CONFIG_ID}"


def _feed_state(w, config: str, table: str) -> tuple[str | None, str | None]:
    """(state, detail) of one table's feed; (None, None) until it appears."""
    from databricks.sdk.errors import NotFound

    try:
        status = w.postgres.get_cdf_status(name=f"{config}/cdf-statuses/{table}")
    except NotFound:
        return None, None
    state = getattr(status.state, "value", status.state)
    return state, status.status_detail


def wait_for_mirrors(
    w, config: str, catalog: str, schema: str, wait_seconds: int
) -> None:
    """Block until every fed table streams into an existing mirror table."""
    pending = {t: mirror_table(catalog, schema, t) for t in FED_TABLES}
    deadline = time.monotonic() + wait_seconds
    while True:
        for table, uc_table in list(pending.items()):
            state, detail = _feed_state(w, config, table)
            if state in FAILED_STATES:
                sys.exit(
                    f"error: the feed for public.{table} is {state} "
                    f"({detail or 'no detail'}). Fix the table (the feed needs "
                    "REPLICA IDENTITY FULL and supported column types), then "
                    "delete and re-create the CDF config: a feed that stopped "
                    "does not re-snapshot on its own."
                )
            if state == STREAMING and w.tables.exists(full_name=uc_table).table_exists:
                print(f"  {uc_table} is streaming")
                del pending[table]
        if not pending:
            return
        if time.monotonic() > deadline:
            sys.exit(
                f"error: {', '.join(pending.values())} not streaming after "
                f"{wait_seconds}s. The feed picks a table up only once the "
                "reviewer app's migrations have created it: check that the "
                "reviewer app booted on this branch, then re-run this script."
            )
        time.sleep(POLL_SECONDS)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--project", default="lakercm")
    ap.add_argument("--branch", default="prod")
    ap.add_argument("--catalog", default=os.getenv("BUNDLE_VAR_catalog"))
    ap.add_argument(
        "--schema", default=os.getenv("BUNDLE_VAR_lakercm_schema", "lakercm")
    )
    ap.add_argument(
        "--wait-seconds",
        type=int,
        default=DEFAULT_WAIT_SECONDS,
        help="max seconds to wait for the mirror tables to stream",
    )
    args = ap.parse_args()

    if not args.catalog:
        sys.exit("error: --catalog is required (or set BUNDLE_VAR_catalog)")

    from databricks.sdk import WorkspaceClient

    w = WorkspaceClient()
    branch = f"projects/{args.project}/branches/{args.branch}"
    print(
        f"Ensuring the Lakebase change data feed\n"
        f"  from : {branch} {POSTGRES_DATABASE}.{POSTGRES_SCHEMA}\n"
        f"  into : {args.catalog}.{args.schema}"
    )
    database = find_database(w, branch)
    config = ensure_config(w, database, args.catalog, args.schema)
    wait_for_mirrors(w, config, args.catalog, args.schema, args.wait_seconds)
    print("\nDone.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
