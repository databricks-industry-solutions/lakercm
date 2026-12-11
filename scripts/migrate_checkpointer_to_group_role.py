#!/usr/bin/env python3
"""Hand the LangGraph state tables over to the group-backed role.

LangGraph's checkpointer + store each auto-create tables under `public`
on first `setup()`. The checkpointer creates checkpoint_migrations,
checkpoints, checkpoint_blobs, checkpoint_writes; the store creates
store, store_vectors, store_migrations, vector_migrations. On first
deploy each set was owned by whatever AGENT_SP was running at the time.
When the agent SP changes (a recreated app gets a new one), those tables
become orphans — the new SP can't access them and the saver / store
falls back to in-memory (for the saver) or boots with a "permission
denied for store_migrations" warning (for the store).

The architectural fix (per the approved plan and Databricks Lakebase
docs) is to own the tables with a **group-backed Postgres role**. This
script is the one-time cutover: it connects to Lakebase as the user
(workspace admin = Lakebase instance owner), then for each of the
checkpoint_* AND store_* tables:

  1. If missing, or already owned by the group role, no-op.
  2. Otherwise ALTER TABLE OWNER TO <group_role>, which keeps every row.

All of it runs in ONE transaction. If any ALTER OWNER fails (Lakebase's
superuser sandbox can block cross-role reassignment), the script rolls the
whole transaction back, names the table, its current owner and the role
it should have, and exits non-zero, so the deploy stops there. It never
drops a table: those tables hold every conversation's history (and the
store's long-term memories), and an earlier version that fell back to
DROP TABLE CASCADE here destroyed them. The operator repairs ownership
(see `_repair_hint`) and reruns.

Idempotent. Safe to run on every deploy — the owner-check short-
circuits when everything is already correct.

Usage:
    export CHECKPOINT_ROLE_NAME=lakercm-checkpoint-runtime
    python3 scripts/migrate_checkpointer_to_group_role.py \\
        --project lakercm --branch prod

Run by the deploy (scripts/deploy_all.py) between `add_lakebase_roles.py`
(which creates the group role) and the apps deploy (which boots the
agent under the new PGUSER).
"""

from __future__ import annotations

import argparse
import os
import sys

import psycopg
from databricks.sdk import WorkspaceClient
from psycopg import sql

# Tables created by langgraph-checkpoint-postgres' PostgresSaver.setup().
CHECKPOINTER_TABLES = (
    "checkpoint_migrations",
    "checkpoints",
    "checkpoint_blobs",
    "checkpoint_writes",
)

# Tables created by langgraph-store-postgres' PostgresStore.setup() (with
# embeddings enabled — store_vectors is the pgvector-backed semantic
# search table; vector_migrations is the separate migration log for the
# embedding schema).
STORE_TABLES = (
    "store",
    "store_vectors",
    "store_migrations",
    "vector_migrations",
)

ALL_TABLES = CHECKPOINTER_TABLES + STORE_TABLES

# Exit status when a table's ownership can't be handed over: the deploy runs
# this script with check=True (scripts/_deploy_lib.py), so it stops here.
EXIT_OWNERSHIP_FAILED = 1


class OwnershipError(Exception):
    """ALTER OWNER failed for one table; the transaction was rolled back."""

    def __init__(self, table: str, owner: str, role: str, cause: psycopg.Error):
        super().__init__(f"public.{table}")
        self.table = table
        self.owner = owner
        self.role = role
        self.cause = cause


def _resolve_pg_dsn(w: WorkspaceClient, endpoint: str, role: str) -> dict:
    """Build psycopg connection kwargs using the user's OAuth token.

    The script runs as the human deployer (workspace admin), so the
    WorkspaceClient yields the user's token, and Postgres sessions-as
    the user's role — which is Lakebase instance-owner and therefore
    privileged enough to ALTER OWNER across other-role objects.
    """
    cred = w.postgres.generate_database_credential(endpoint=endpoint)
    return dict(
        host=(
            os.environ["BUNDLE_VAR_lakebase_pg_host"]
            if os.environ.get("BUNDLE_VAR_lakebase_pg_host")
            else os.environ.get("PGHOST", "")
        ),
        port=5432,
        dbname="databricks_postgres",
        user=role,
        password=cred.token,
        sslmode="require",
    )


def alter_owner_sql(table: str, role: str) -> sql.Composed:
    """ALTER TABLE public.<table> OWNER TO <role>, identifiers quoted.

    The group role's display name has hyphens, so it must be quoted, and
    psycopg.sql escapes any quote inside it.
    """
    return sql.SQL("ALTER TABLE {} OWNER TO {}").format(
        sql.Identifier("public", table), sql.Identifier(role)
    )


def _current_owner(cur: psycopg.Cursor, table: str) -> str | None:
    cur.execute(
        """
        SELECT r.rolname
        FROM pg_class c
        JOIN pg_namespace n ON n.oid = c.relnamespace
        JOIN pg_roles r ON r.oid = c.relowner
        WHERE n.nspname = 'public' AND c.relname = %s
        """,
        (table,),
    )
    row = cur.fetchone()
    return row[0] if row else None


def migrate(conn: psycopg.Connection, role_name: str, tables=ALL_TABLES) -> list:
    """Hand every existing table in `tables` to `role_name`, all or nothing.

    Runs in one transaction on `conn` (not autocommit). Commits only when every
    ALTER OWNER succeeded. On the first failure it rolls back, so no table
    changes owner, and raises OwnershipError. Issues no DROP, ever.

    Returns the tables it handed over.
    """
    moved: list[str] = []
    with conn.cursor() as cur:
        for tbl in tables:
            owner = _current_owner(cur, tbl)
            if owner is None:
                print(f"  public.{tbl}: missing — will be created on next agent boot.")
                continue
            if owner == role_name:
                print(f"  public.{tbl}: already owned by {role_name!r} — skip.")
                continue
            try:
                cur.execute(alter_owner_sql(tbl, role_name))
            except psycopg.Error as e:
                try:
                    conn.rollback()
                except psycopg.Error:
                    pass  # a dropped connection: the server aborts it anyway
                raise OwnershipError(tbl, owner, role_name, e) from e
            print(f"  public.{tbl}: ALTER OWNER {owner!r} -> {role_name!r} ok")
            moved.append(tbl)
    conn.commit()
    return moved


def _repair_hint(err: OwnershipError) -> str:
    sqlstate = getattr(err.cause, "sqlstate", None) or "n/a"
    diag = getattr(err.cause, "diag", None)
    primary = getattr(diag, "message_primary", None) or ""
    detail = f"{type(err.cause).__name__}, SQLSTATE {sqlstate}"
    if primary:
        detail += f": {primary}"
    return (
        f"error: could not hand public.{err.table} to role {err.role!r} "
        f"({detail}).\n"
        f"  It is owned by {err.owner!r}, and it should be owned by {err.role!r}.\n"
        f"  The transaction was rolled back: no table changed owner, and no "
        f"table or row was dropped.\n"
        f"  To repair: as {err.owner!r}, or as a role that is a member of both "
        f"{err.owner!r} and {err.role!r}, run\n"
        f"      {alter_owner_sql(err.table, err.role).as_string(None)};\n"
        f"  then rerun this script (or the deploy). It moves the remaining "
        f"tables and skips the ones already owned by {err.role!r}."
    )


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--project", default="lakercm")
    ap.add_argument("--branch", default="prod")
    args = ap.parse_args()

    role_name = os.environ.get("CHECKPOINT_ROLE_NAME", "").strip()
    if not role_name:
        print("CHECKPOINT_ROLE_NAME unset — nothing to migrate. Exiting cleanly.")
        return 0

    w = WorkspaceClient()
    endpoint = f"projects/{args.project}/branches/{args.branch}/endpoints/primary"
    user_email = w.current_user.me().user_name
    print(f"Migrating LangGraph state table ownership to {role_name!r}")
    print(f"  endpoint={endpoint}")
    print(f"  connecting as user={user_email}")

    dsn = _resolve_pg_dsn(w, endpoint, role=user_email)
    if not dsn["host"]:
        print("error: no Postgres host resolved — set BUNDLE_VAR_lakebase_pg_host")
        return 1

    # Not autocommit: every ALTER OWNER lands together or not at all.
    with psycopg.connect(autocommit=False, **dsn) as conn:
        try:
            migrate(conn, role_name)
        except OwnershipError as err:
            print(_repair_hint(err), file=sys.stderr)
            return EXIT_OWNERSHIP_FAILED

    print(
        "\nDone. PostgresSaver.setup() and PostgresStore.setup() on next "
        f"agent boot will create / use public.checkpoint_* + public.store_* "
        f"owned by {role_name!r}."
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
