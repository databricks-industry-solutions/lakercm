#!/usr/bin/env python3
"""Read-only inventory of who owns what in `public` on staging's Lakebase branch.

Staging's branch is a child of production, so it starts with production's
tables and roles. The deploy hands production's objects to staging's roles
(scripts/add_lakebase_roles.py: a copied role is deleted with its objects
reassigned to a named successor). This script runs before that and after it:

  --check     before any role change: log every relation's owner and ACL, and
              REFUSE (exit 3) when a required relation is missing (the copy of
              production must carry the reviewer's schema), when an owner is an
              orphan, "unknown (OID=n)", left by a role dropped without a
              successor, or when it is none of the owners the hand-over expects
              (--allow, plus the copied bindings of --stale-role-id). Nothing has
              changed at that point.
  --verify    after the hand-over and the checkpointer migration: the same
              inventory, and the same refusals against the final owners
              (--allow: staging's own roles only), so nothing is left owned by
              production's group or a stale SP. It also logs the agent role's
              memberships (--agent-role).
  --agent-reads ROLE  after the apps roll: fail unless ROLE (the PGUSER of
              the agent's deployed config) has USAGE on public and SELECT on
              every table the agent reads, retrying for --timeout seconds.
  --agent-reads-app APP  after the apps roll, what the deploy runs: the role
              the deployed agent's sessions connect as, read from
              pg_stat_activity (application_name exactly APP, which the agent
              sets from PGAPPNAME; on staging that is its app name plus this
              run's tag, so an earlier deployment's sessions don't match), then
              the --agent-reads check on that role. The Apps API returns a
              deployment's env var names without their values, so Postgres is
              where the deployed PGUSER shows. Exactly one role, or it fails: no
              session within --timeout seconds (the agent never connected), or
              sessions under more than one role (ambiguous). --expect-role fails
              any other role, as a cross-check. Each session is logged (pid,
              usename, backend_start, state; never the query).

It only reads. Every statement runs in one READ ONLY transaction, as the
deploying identity, on staging's branch alone: anything else is refused before
it connects. Extension-owned relations are left out (an extension owns them).

Usage (the deploy runs it; see scripts/_deploy_lib.py):
    python3 scripts/staging_branch_inventory.py --project lakercm --branch staging \\
        --check --allow <owner> ... --stale-role-id lakercm-reviewer-sp ...
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from dataclasses import dataclass

# The only branch this runs on (add_lakebase_roles.RETIRE_ON_BRANCH_ID).
BRANCH_ID = "staging"
EXIT_REFUSED = 3
POLL_S = 10

# The reviewer's schema per Alembic revision, from source: each revision's
# parents and the public tables its upgrade() creates and drops. CD installs no
# alembic, so the chain lives here; scripts/tests/test_staging_branch_inventory.py
# walks the real chain (reviewer_app/migrations) and fails until a revision that
# adds or drops a table is entered here.
REVISIONS: dict[str, tuple[tuple[str, ...], tuple[str, ...], tuple[str, ...]]] = {
    "20260220_000001": ((), ("medical_documents",), ()),
    "20260220_000005": (("20260220_000001",), ("document_extraction_reviews",), ()),
    "20260224_000006": (("20260220_000005",), (), ()),
    "20260316_000007": (("20260224_000006",), (), ()),
    "20260331_000008": (("20260316_000007",), ("conversations",), ()),
    "20260417_000009": (("20260331_000008",), (), ()),
    "20260417_000010": (("20260417_000009",), (), ()),
    "20260419_000011": (("20260417_000010",), (), ()),
    "20260419_000012": (("20260419_000011",), (), ()),
    "20260420_000013": (("20260419_000012",), (), ()),
    "20260421_000014": (("20260420_000013",), (), ()),
    "20260421_000015": (("20260421_000014",), (), ()),
    "20260420_000016": (("20260421_000015",), (), ()),
    "20260420_000017": (("20260420_000016",), (), ()),
    "20260421_000018": (("20260420_000017",), (), ()),
    "20260421_000019": (("20260421_000018",), (), ()),
    "20260421_000020": (("20260421_000019",), (), ()),
    "20260421_000021": (("20260421_000020",), ("conversation_deletions",), ()),
    "20260421_000022": (("20260421_000021",), (), ()),
    "20260429_000023": (("20260421_000022",), (), ()),
    "20260429_000024": (("20260429_000023",), (), ()),
    "20260506_000025": (("20260429_000024",), ("lakebase_events",), ()),
    "20260508_000026": (("20260506_000025",), (), ()),
    "20260528_000027": (("20260508_000026",), (), ()),
    "20260530_000028": (("20260528_000027",), (), ()),
    "20260913_000029": (("20260530_000028",), ("document_notes",), ()),
    "20260914_000030": (("20260530_000028",), ("document_embeddings",), ()),
    "20260924_000031": (("20260913_000029", "20260914_000030"), (), ()),
    "20260926_000032": (("20260924_000031",), (), ()),
    "20260928_000033": (("20260926_000032",), ("document_review_proposals",), ()),
    "20260929_000034": (("20260928_000033",), ("document_chunks",), ()),
    "20260929_000035": (("20260929_000034",), (), ()),
    "20260929_000036": (("20260929_000035",), (), ("document_embeddings",)),
    "20260930_000037": (("20260929_000036",), ("review_drafts",), ()),
    "20260930_000038": (("20260930_000037",), (), ()),
    "20261124_000039": (("20260930_000038",), ("policy_chunks",), ()),
}

# LangGraph's checkpointer and store tables
# (scripts/migrate_checkpointer_to_group_role.py ALL_TABLES). Production's agent
# creates all eight at boot (agent_app/agent/graph.py builds the store).
LANGGRAPH_TABLES = (
    "checkpoint_migrations",
    "checkpoints",
    "checkpoint_blobs",
    "checkpoint_writes",
    "store",
    "store_vectors",
    "store_migrations",
    "vector_migrations",
)


def tables_at(revision: str) -> frozenset[str] | None:
    """The reviewer's public tables at `revision`, or None if source doesn't know it.

    Replays creates and drops over the revision's ancestry, parents first.
    """
    if revision not in REVISIONS:
        return None
    order: list[str] = []
    seen: set[str] = set()

    def visit(rev: str) -> None:
        if rev in seen:
            return
        seen.add(rev)
        for parent in REVISIONS[rev][0]:
            visit(parent)
        order.append(rev)

    visit(revision)
    tables: set[str] = set()
    for rev in order:
        _parents, created, dropped = REVISIONS[rev]
        tables |= set(created)
        tables -= set(dropped)
    return frozenset(tables)


def required_relations(versions: list[str]) -> tuple[set[str], list[str]]:
    """What a copy at `versions` (alembic_version's rows) must carry, and why not.

    Returns (required relation names, problems). An empty, multi-row or unknown
    alembic_version is a problem: nothing can be expected of it.
    """
    required = {"alembic_version", *LANGGRAPH_TABLES}
    if len(versions) != 1:
        return required, [
            f"alembic_version holds {versions!r}, not one revision: the copy's "
            "schema is unknown"
        ]
    tables = tables_at(versions[0])
    if tables is None:
        return required, [
            f"alembic_version is {versions[0]!r}, a revision this source doesn't "
            "know (REVISIONS): its schema is unknown"
        ]
    return required | tables, []


RELATIONS_SQL = """
SELECT c.relname, c.relkind::text, pg_get_userbyid(c.relowner), c.relacl::text
FROM pg_class c
JOIN pg_namespace n ON n.oid = c.relnamespace
WHERE n.nspname = 'public'
  AND c.relkind IN ('r', 'p', 'v', 'm', 'S', 'f')
  AND NOT EXISTS (
    SELECT 1 FROM pg_depend d
    WHERE d.classid = 'pg_class'::regclass AND d.objid = c.oid AND d.deptype = 'e'
  )
ORDER BY 3, 1
"""

ROLES_SQL = """
SELECT r.rolname, r.rolsuper, r.rolcanlogin,
       ARRAY(SELECT b.rolname FROM pg_auth_members m JOIN pg_roles b ON b.oid = m.roleid
             WHERE m.member = r.oid ORDER BY 1)
FROM pg_roles r
WHERE r.rolname !~ '^pg_'
ORDER BY 1
"""


@dataclass(frozen=True)
class Relation:
    name: str
    kind: str
    owner: str
    acl: str | None


ALEMBIC_SQL = "SELECT version_num FROM public.alembic_version ORDER BY 1"

# The tables the agent reads, which the reviewer's boot re-grants
# (reviewer_app/migrations/checkpoint_reads.py AGENT_READ_TABLES; the tests pin
# the two equal). policy_chunks is the payer-policy corpus (000039).
AGENT_READ_TABLES = (
    "medical_documents",
    "document_extraction_reviews",
    "conversations",
    "lakebase_events",
    "document_notes",
    "document_review_proposals",
    "document_chunks",
    "policy_chunks",
)


def missing_reads(conn, role: str) -> list[str]:
    """What `role` can't read of what the agent queries, in a READ ONLY tx.

    A table that isn't on the branch is its own line, found first with
    to_regclass: has_table_privilege raises on a name it can't resolve
    (UndefinedTable), which ended the check on its first poll, unretried and
    without naming the table. Missing is still a gap: the reviewer's boot
    creates the tables before it grants the reads, so a late boot is retried.
    """
    missing = []
    with conn.cursor() as cur:
        cur.execute("SET TRANSACTION READ ONLY")
        cur.execute("SELECT 1 FROM pg_roles WHERE rolname = %s", (role,))
        if not cur.fetchall():
            conn.rollback()
            return [f"{role!r} has no Postgres role on this branch"]
        cur.execute("SELECT has_schema_privilege(%s, 'public', 'USAGE')", (role,))
        if not cur.fetchall()[0][0]:
            missing.append("USAGE on schema public")
        for table in AGENT_READ_TABLES:
            cur.execute("SELECT to_regclass(%s) IS NULL", (f"public.{table}",))
            if cur.fetchall()[0][0]:
                missing.append(f"public.{table} (it does not exist on this branch)")
                continue
            cur.execute(
                "SELECT has_table_privilege(%s, %s, 'SELECT')",
                (role, f"public.{table}"),
            )
            if not cur.fetchall()[0][0]:
                missing.append(f"SELECT on public.{table}")
    conn.rollback()
    return missing


def read_inventory(conn) -> tuple[list[Relation], list[tuple], list[str]]:
    """Every public relation, every non-system role, and alembic_version's rows
    (empty when the table is missing), in one READ ONLY transaction."""
    with conn.cursor() as cur:
        cur.execute("SET TRANSACTION READ ONLY")
        cur.execute(RELATIONS_SQL)
        relations = [Relation(*row) for row in cur.fetchall()]
        cur.execute(ROLES_SQL)
        roles = list(cur.fetchall())
        versions: list[str] = []
        if any(r.name == "alembic_version" for r in relations):
            cur.execute(ALEMBIC_SQL)
            versions = [row[0] for row in cur.fetchall()]
    conn.rollback()  # nothing to keep: it only read
    return relations, roles, versions


def is_orphan(owner: str) -> bool:
    """pg_get_userbyid names a dropped owner "unknown (OID=n)"."""
    return owner.startswith("unknown (OID=")


def problems(
    relations: list[Relation], allowed: set[str], versions: list[str]
) -> list[str]:
    """What is wrong, one line each: an unknown alembic_version, missing required
    relations, orphaned or unexpected owners. Empty when the branch is as
    expected."""
    required, out = required_relations(versions)
    present = {r.name for r in relations}
    out += [
        f"public.{name} is missing: a copy at {versions or 'no revision'} must "
        "carry it"
        for name in sorted(required - present)
    ]
    for r in relations:
        if is_orphan(r.owner):
            out.append(
                f"public.{r.name} ({r.kind}) is owned by {r.owner}: its role was "
                "dropped without a successor"
            )
        elif r.owner not in allowed:
            out.append(
                f"public.{r.name} ({r.kind}) is owned by {r.owner!r}, which the "
                "hand-over does not expect"
            )
    return out


def print_inventory(relations: list[Relation], roles: list[tuple]) -> None:
    print(f"  {len(relations)} relation(s) in public:")
    for r in relations:
        print(f"    {r.owner:40} {r.kind} {r.name}  acl={r.acl or '-'}")
    print(f"  {len(roles)} role(s):")
    for name, superuser, login, member_of in roles:
        flags = ("super " if superuser else "") + ("login" if login else "nologin")
        print(f"    {name:40} {flags} member_of={list(member_of or [])}")


def print_membership(roles: list[tuple], agent_role: str, group_role: str) -> None:
    """Log whether the agent's role is a Postgres member of the group role.

    Logged, not asserted: Lakebase lets a workspace group's members session as
    its group role at login, which pg_auth_members need not show. Nothing here
    relies on it: the deployed agent's sessions connect AS the group role (its
    PGUSER), and --agent-reads-app checks that role and its reads after the
    roll. The line says so.
    """
    why = (
        "logged only: the agent's sessions connect as the group role itself, "
        "and --agent-reads-app checks that role's reads after the roll"
    )
    member_of = {name: list(m or []) for name, _, _, m in roles}
    if agent_role not in member_of:
        print(
            f"  agent role {agent_role} is not a Postgres role on this branch "
            f"({why})"
        )
        return
    print(
        f"  agent role {agent_role} member_of={member_of[agent_role]}; "
        f"{group_role} {'IS' if group_role in member_of[agent_role] else 'is NOT'} "
        f"among them ({why})"
    )


def stale_bindings(w, parent: str, role_ids: list[str], live: set[str]) -> set[str]:
    """Postgres roles that `role_ids` are bound to on the branch, other than live.

    They are the copied app SP roles add_lakebase_roles.py hands over, so what
    they own is expected before it runs.
    """
    import add_lakebase_roles as roles

    found = set()
    for role_id in role_ids:
        existing = roles._existing_role(w, parent, role_id)
        bound = roles._bound_postgres_role(existing) if existing else None
        if bound and bound not in live:
            found.add(bound)
    return found


def check_agent_reads(
    connect, role: str, timeout_s: float, *, sleep=time.sleep, clock=time.monotonic
) -> int:
    """Retry missing_reads until it is empty or timeout_s passes.

    Runs after the apps roll, as the deployer, so the reviewer's boot (which
    re-grants the reads) has had the roll's settle window; the retries cover a
    boot that finishes late in it. 0 when the role reads everything, else
    EXIT_REFUSED naming every gap.
    """
    deadline = clock() + timeout_s
    while True:
        with connect() as conn:
            missing = missing_reads(conn, role)
        if not missing:
            print(f"  the agent's PGUSER {role!r} reads every table the agent queries")
            return 0
        if clock() >= deadline:
            print(
                f"FAILED: the deployed agent's PGUSER {role!r} still lacks: "
                f"{', '.join(missing)} ({int(timeout_s)}s after the roll). The "
                "reviewer's boot creates the tables (alembic upgrade) and grants "
                "these (migrations/checkpoint_reads.py); read its log.",
                file=sys.stderr,
            )
            return EXIT_REFUSED
        print(f"  {role!r} lacks {len(missing)} read(s) so far; retrying")
        sleep(POLL_S)


# The sessions `app` holds on this database, never their query text. pid,
# usename and application_name are readable for every session by any role;
# backend_start and state need pg_read_all_stats, which the deployer holds
# through databricks_superuser's pg_monitor.
SESSIONS_SQL = (
    "SELECT pid, usename, backend_start, state FROM pg_stat_activity"
    " WHERE application_name = %s AND datname = current_database()"
    " ORDER BY backend_start, pid"
)
NO_ROLE = "<no role>"


@dataclass(frozen=True)
class Session:
    pid: int
    usename: str | None
    backend_start: object
    state: str | None

    def __str__(self) -> str:
        return (
            f"pid {self.pid}, usename {self.usename!r}, "
            f"backend_start {self.backend_start}, state {self.state}"
        )


def app_sessions(conn, app: str) -> list[Session]:
    """`app`'s open sessions on this database, in a READ ONLY tx."""
    with conn.cursor() as cur:
        cur.execute("SET TRANSACTION READ ONLY")
        cur.execute(SESSIONS_SQL, (app,))
        sessions = [Session(*row) for row in cur.fetchall()]
    conn.rollback()
    return sessions


def session_roles(sessions: list[Session]) -> list[str]:
    """The distinct roles of `sessions`; one without a role counts as its own."""
    return sorted({s.usename or NO_ROLE for s in sessions})


def check_agent_app_reads(
    connect,
    app: str,
    timeout_s: float,
    *,
    expect_role: str = "",
    sleep=time.sleep,
    clock=time.monotonic,
) -> int:
    """The role the deployed agent connects as, then check_agent_reads on it.

    The agent opens its pool at boot and keeps one connection
    (agent_app/main.py's startup hook, services/lakehouse_db.py min_size=1),
    as PGUSER, with application_name PGAPPNAME. Waits within timeout_s for
    exactly one role; none (it never connected) or several (sessions of another
    process) fail closed. A role other than expect_role, when given, fails too:
    a cross-check on what was found, never a stand-in for it. The reads check
    gets what is left of the same window. Each session is logged with its
    backend_start, as evidence of when it was opened.
    """
    deadline = clock() + timeout_s
    while True:
        with connect() as conn:
            sessions = app_sessions(conn, app)
        roles = session_roles(sessions)
        if len(roles) == 1:
            break
        if clock() >= deadline:
            if roles:
                print(
                    f"FAILED: {app}'s sessions connect as {len(roles)} roles, "
                    f"{roles}, {int(timeout_s)}s after the roll, so the deployed "
                    "agent's PGUSER is ambiguous:",
                    file=sys.stderr,
                )
                for s in sessions:
                    print(f"  {s}", file=sys.stderr)
            else:
                print(
                    f"FAILED: {app} has no session on this branch "
                    f"{int(timeout_s)}s after the roll, so the role the deployed "
                    "agent connects as can't be read. It opens its pool at boot: "
                    "read the agent's log.",
                    file=sys.stderr,
                )
            return EXIT_REFUSED
        found = f"sessions under {roles}" if roles else "no session yet"
        print(f"  {app}: {found}; retrying")
        sleep(POLL_S)
    role = roles[0]
    for s in sessions:
        print(f"  {app} session: {s}")
    print(f"  {app}'s sessions connect as {role!r} (the deployed agent's PGUSER)")
    if expect_role and role != expect_role:
        print(
            f"FAILED: the deployed agent connects as {role!r}, not the declared "
            f"checkpoint group {expect_role!r}.",
            file=sys.stderr,
        )
        return EXIT_REFUSED
    return check_agent_reads(
        connect, role, max(0.0, deadline - clock()), sleep=sleep, clock=clock
    )


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--project", default="lakercm")
    ap.add_argument("--branch", required=True)
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check", action="store_true")
    mode.add_argument("--verify", action="store_true")
    mode.add_argument(
        "--agent-reads",
        metavar="ROLE",
        default="",
        help="after the apps roll: fail unless ROLE, the deployed agent's PGUSER, "
        "reads every table the agent queries",
    )
    mode.add_argument(
        "--agent-reads-app",
        metavar="APP",
        default="",
        help="after the apps roll: the role APP's sessions connect as (exactly "
        "one), then the --agent-reads check on it",
    )
    ap.add_argument(
        "--timeout",
        type=float,
        default=120.0,
        help="--agent-reads(-app): retry for this many seconds (the roll settle "
        "window)",
    )
    ap.add_argument(
        "--expect-role",
        default="",
        help="--agent-reads-app: fail unless the sessions' role is this one",
    )
    ap.add_argument("--allow", action="append", default=[], help="an expected owner")
    ap.add_argument(
        "--stale-role-id",
        action="append",
        default=[],
        help="--check: a role id whose copied binding (not one of --allow) is "
        "expected too",
    )
    ap.add_argument("--agent-role", default="", help="--verify: log its memberships")
    ap.add_argument("--group-role", default="", help="--verify: the group to look for")
    args = ap.parse_args(argv)

    if args.branch != BRANCH_ID:
        print(f"error: the inventory runs on branch {BRANCH_ID!r} only")
        return EXIT_REFUSED
    host = os.environ.get("BUNDLE_VAR_lakebase_pg_host", "")
    if not host or host == "PENDING":
        print("error: no Postgres host resolved — set BUNDLE_VAR_lakebase_pg_host")
        return 1

    import psycopg
    from databricks.sdk import WorkspaceClient

    import migrate_checkpointer_to_group_role as migrate

    w = WorkspaceClient()
    parent = f"projects/{args.project}/branches/{args.branch}"
    endpoint = f"{parent}/endpoints/primary"
    user = w.current_user.me().user_name

    def connect():
        return psycopg.connect(
            autocommit=False, **migrate._resolve_pg_dsn(w, endpoint, role=user)
        )

    if args.agent_reads_app:
        return check_agent_app_reads(
            connect, args.agent_reads_app, args.timeout, expect_role=args.expect_role
        )
    if args.agent_reads:
        return check_agent_reads(connect, args.agent_reads, args.timeout)
    allowed = {a for a in args.allow if a}
    if args.check:
        allowed |= stale_bindings(w, parent, args.stale_role_id, allowed)
    phase = "check, before the hand-over" if args.check else "verify, after it"
    print(f"Inventory of public on {parent} as {user} ({phase})")
    dsn = migrate._resolve_pg_dsn(w, endpoint, role=user)
    with psycopg.connect(autocommit=False, **dsn) as conn:
        relations, roles, versions = read_inventory(conn)
    print(f"  alembic_version: {versions or 'none'}")
    print_inventory(relations, roles)
    if args.verify and args.agent_role:
        print_membership(roles, args.agent_role, args.group_role)
    found = problems(relations, allowed, versions)
    if found:
        if args.check:
            head = (
                "REFUSED: the hand-over would leave these where staging's roles "
                "can't use them. Nothing was changed:"
            )
        else:
            head = "FAILED: after the hand-over, public still has:"
        print(head, file=sys.stderr)
        for line in found:
            print(f"  {line}", file=sys.stderr)
        print(f"  expected owners: {sorted(allowed)}", file=sys.stderr)
        return EXIT_REFUSED
    owners = sorted({r.owner for r in relations})
    print(
        f"  every required relation is there, owned by: {owners} (each one of "
        f"the expected {sorted(allowed)})"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
