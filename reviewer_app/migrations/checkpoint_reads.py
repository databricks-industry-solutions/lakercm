"""The checkpoint role's reads on the reviewer's tables, reconciled on every boot.

The agent's Postgres session is the checkpoint role (agent PGUSER and the
reviewer's CHECKPOINT_ROLE_NAME are both ${var.checkpoint_role_name}:
bundles/apps/resources/agent_app.yml, app.yml). Its SELECTs come from one-shot
revisions 000027-000036, which run once per database. That leaves a gap.
Staging's Lakebase branch is a child of production and starts at
production's alembic head, so those revisions never run there for staging's own
checkpoint role (lakercm-checkpoint-runtime-staging), and retiring the copied
production role drops the grants it held. Without this, staging's agent can't
read the reviewer tables: the "permission denied for table
document_extraction_reviews" failure 000028 was written for.

So migrations/env.py calls reconcile() after EVERY upgrade that leaves the
database at the scripts' head, at head already included, in its own
transaction after the migrations commit (env.py upgraded_to_script_head: Alembic
resolves "head" to the revision id before env.py sees it, so the literal never
matches). Only an upgrade does that: stamp, downgrade, current and history
never reconcile (env.py alembic_command). A grant failure therefore never
rolls back schema. It grants exactly
what the chain leaves the checkpoint role at head:
  - USAGE and CREATE on schema public (000027, 000028)
  - SELECT on medical_documents, document_extraction_reviews, conversations,
    lakebase_events (000027, 000028), document_notes (000029),
    document_review_proposals (000033), document_chunks (000034) and
    policy_chunks (000039, the agent's payer-policy corpus).
  000030's document_embeddings grant ended with 000036, which drops the table.
  policy_chunks's reviewer and deployer DML stays with the policy materializer
  (reviewer_app/services/policy_corpus.py), so each grant has one owner.
reviewer_app/tests/test_checkpoint_reads.py pins this list against those files.

Each GRANT runs in its own SAVEPOINT (as in 000035/000038), so a GRANT the
session may not make can't abort the transaction. The check afterwards decides:
has_schema_privilege(USAGE) and has_table_privilege(SELECT) for the role, and a
RuntimeError naming every gap, so a missing read is never silent. A role that is
set but has no Postgres role raises too. Unset (an older target, local runs)
skips.

GRANTs are idempotent: on dev and prod the role already holds every one, and
nothing changes. On a slot the checkpoint role is the slot agent's own superuser
role, which already reads every table, so the check passes there without a new
grant. That is inferred from slots working today, not verified live; the
preview of this change exercises it. CREATE on public is checked too: the
agent's LangGraph setup() runs CREATE TABLE IF NOT EXISTS on every boot, which
Postgres refuses without it even when the tables exist (one staging boot
logged "permission denied for schema public" from PostgresStore.setup and
AsyncPostgresSaver.setup, so the checkpointer never started).
"""

from __future__ import annotations

SCHEMA_PRIVILEGES = ("USAGE", "CREATE")
CHECKED_SCHEMA_PRIVILEGES = ("USAGE", "CREATE")
# Every table the chain grants the checkpoint role SELECT on, at head.
AGENT_READ_TABLES = (
    "medical_documents",  # 000027, 000028
    "document_extraction_reviews",  # 000027, 000028
    "conversations",  # 000027, 000028
    "lakebase_events",  # 000027, 000028
    "document_notes",  # 000029
    "document_review_proposals",  # 000033
    "document_chunks",  # 000034
    "policy_chunks",  # 000039
)

_TAG = "[checkpoint reads]"


def _quoted(role: str) -> str:
    return '"' + role.replace('"', '""') + '"'


def _try(connection, sql: str) -> bool:
    """Run sql inside a SAVEPOINT; False (transaction still usable) on failure."""
    try:
        with connection.begin_nested():
            connection.exec_driver_sql(sql)
        return True
    except Exception as e:  # noqa: BLE001 — the check below decides
        print(f"{_TAG} {sql!r} failed, the check decides: {e}")
        return False


def missing_privileges(connection, role: str) -> list[str]:
    """What the role still lacks of what this checks, as readable lines."""
    missing = []
    for priv in CHECKED_SCHEMA_PRIVILEGES:
        ok = connection.exec_driver_sql(
            "SELECT has_schema_privilege(%(r)s, 'public', %(p)s)",
            {"r": role, "p": priv},
        ).scalar()
        if not ok:
            missing.append(f"{priv} on schema public")
    for table in AGENT_READ_TABLES:
        ok = connection.exec_driver_sql(
            "SELECT has_table_privilege(%(r)s, %(t)s, 'SELECT')",
            {"r": role, "t": f"public.{table}"},
        ).scalar()
        if not ok:
            missing.append(f"SELECT on public.{table}")
    return missing


def reconcile(connection, role: str | None) -> None:
    """Grant the checkpoint role its reads, then prove it has them, or raise.

    `connection` is a SQLAlchemy connection inside a transaction the caller
    commits.
    """
    role = (role or "").strip()
    if not role:
        print(f"{_TAG} CHECKPOINT_ROLE_NAME unset — skipping.")
        return
    exists = connection.exec_driver_sql(
        "SELECT 1 FROM pg_roles WHERE rolname = %(r)s", {"r": role}
    ).scalar()
    if not exists:
        raise RuntimeError(
            f"{_TAG} CHECKPOINT_ROLE_NAME={role!r} has no Postgres role on this "
            "branch, so the agent could not read the reviewer tables. "
            "scripts/add_lakebase_roles.py creates it; redeploy."
        )
    quoted = _quoted(role)
    for priv in SCHEMA_PRIVILEGES:
        _try(connection, f"GRANT {priv} ON SCHEMA public TO {quoted}")
    for table in AGENT_READ_TABLES:
        _try(connection, f"GRANT SELECT ON public.{table} TO {quoted}")
    missing = missing_privileges(connection, role)
    if missing:
        raise RuntimeError(
            f"{_TAG} {role!r} still lacks: {', '.join(missing)}. This session "
            "could not grant them, most likely because it doesn't own those "
            "tables on this branch (see scripts/staging_branch_inventory.py's "
            "log in the deploy)."
        )
    print(f"{_TAG} {role!r} reads every reviewer table the agent queries.")
