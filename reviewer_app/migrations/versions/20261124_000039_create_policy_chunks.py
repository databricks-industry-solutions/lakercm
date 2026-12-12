"""create policy_chunks: the payer-policy corpus on each target's own Lakebase branch

Revision ID: 20261124_000039
Revises: 20260930_000038
Create Date: 2026-11-24 00:00:39.000000

The agent's search_payer_policy tool reads this table instead of the
Vector Search index (the VS arm stays behind LAKERCM_POLICY_RETRIEVER until a
later removal PR). One row per policy, no re-chunking: the 15 synthetic policies
are 751-1000 characters each, and Vector Search embedded each one whole, so the
Lakebase arm does too and the two can be compared row for row.

No HNSW index, on purpose. With 15 rows an exact scan is free, and an
approximate index plus the `WHERE embedding_model = ...` filter can return fewer
than k rows.

Rows are written by the reviewer's policy materializer
(reviewer_app/services/policy_corpus.py), at reviewer boot and from a non-slot
post-deploy step, never by this migration. content_hash, corpus_revision and
embedding_model let it skip a load that is already current and let /health
show desired against loaded.

Ownership and grants. CREATE TABLE IF NOT EXISTS, and nothing here ALTERs an
existing table: a child branch (a preview slot, staging) inherits the parent's
copy with the parent's owner, and only that owner could ALTER it. The grants
below run once, on the branch where this revision is applied. A branch that
inherited the table also inherited alembic_version at head, so this file never
runs there. That is why the reviewer's boot re-asserts the same grants and then
CHECKS the effective privileges, each grant in one place: the reviewer's
and deployer's DML in the policy materializer (reviewer_app/services/
policy_corpus.py), which reports a gap in the reviewer's policy health, and the
checkpoint role's SELECT in migrations/checkpoint_reads.py with the agent's
other reads, where a gap stops the boot. An absent role here is printed, not
fatal, so boot still reaches those checks; unlike 000034 the skip is not the
end of the story.

  reviewer SP     SELECT, INSERT, UPDATE, DELETE  (the boot seed's identity)
  deployer SP     SELECT, INSERT, UPDATE, DELETE  (the post-deploy seed)
  checkpoint role SELECT                           (the agent's actual PGUSER)
"""

import os

from alembic import op

# revision identifiers, used by Alembic
revision = "20261124_000039"
down_revision = "20260930_000038"
branch_labels = None
depends_on = None

CHECKPOINT_ROLE = os.environ.get("CHECKPOINT_ROLE_NAME", "").strip()
REVIEWER_SP = os.environ.get("REVIEWER_SP_CLIENT_ID", "").strip()
DEPLOYER_SP = os.environ.get("DEPLOYER_SP_CLIENT_ID", "").strip()

_WRITE = "SELECT, INSERT, UPDATE, DELETE"


def _role_exists(role: str) -> bool:
    if not role:
        return False
    bind = op.get_bind()
    res = bind.exec_driver_sql(
        "SELECT 1 FROM pg_roles WHERE rolname = %(r)s", {"r": role}
    )
    return res.scalar() is not None


def _grant(label: str, role: str, privs: str) -> None:
    if not _role_exists(role):
        print(
            f"[migration 20261124_000039] {label} role {role!r} absent: GRANT {privs} "
            "on public.policy_chunks NOT applied here. The reviewer's boot "
            "re-asserts and checks it (policy_corpus.py, checkpoint_reads.py)."
        )
        return
    quoted = '"' + role.replace('"', '""') + '"'
    op.execute(f"GRANT USAGE ON SCHEMA public TO {quoted}")
    op.execute(f"GRANT {privs} ON public.policy_chunks TO {quoted}")


def upgrade():
    # pgvector is enabled by 20260419_000012; assert idempotently, as 000034 does.
    op.execute("CREATE EXTENSION IF NOT EXISTS vector")
    op.execute("""
        CREATE TABLE IF NOT EXISTS public.policy_chunks (
            policy_id        VARCHAR(64)  NOT NULL PRIMARY KEY,
            payer            VARCHAR(128) NOT NULL,
            policy_type      VARCHAR(64)  NOT NULL,
            title            TEXT         NOT NULL,
            content          TEXT         NOT NULL,
            citation_label   TEXT         NOT NULL,
            related_codes    TEXT         NOT NULL DEFAULT '',
            embedding        vector(1024) NOT NULL,
            embedding_model  VARCHAR(128) NOT NULL,
            content_hash     CHAR(64)     NOT NULL,
            corpus_revision  CHAR(64)     NOT NULL,
            loaded_at        TIMESTAMPTZ  NOT NULL DEFAULT NOW()
        )
        """)
    # Permissive policy so access holds if RLS is ever enabled (matches
    # document_chunks). Guarded, because the table itself may already exist.
    op.execute("""
        DO $$
        BEGIN
          IF NOT EXISTS (
            SELECT 1 FROM pg_policies
            WHERE schemaname = 'public'
              AND tablename = 'policy_chunks'
              AND policyname = 'lakercm_app_full_access'
          ) THEN
            CREATE POLICY lakercm_app_full_access ON public.policy_chunks
              FOR ALL TO PUBLIC USING (true) WITH CHECK (true);
          END IF;
        END
        $$
        """)
    _grant("reviewer", REVIEWER_SP, _WRITE)
    _grant("deployer", DEPLOYER_SP, _WRITE)
    _grant("checkpoint (agent PGUSER)", CHECKPOINT_ROLE, "SELECT")


def downgrade():
    op.execute("DROP TABLE IF EXISTS public.policy_chunks")
