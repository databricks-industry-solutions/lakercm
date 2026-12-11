"""scripts/staging_branch_inventory.py: read-only, fail-closed, staging only.

An early staging dispatch showed that a child branch of
production carries production's tables owned by production's roles. Before the
deploy hands them to staging's roles it logs who owns what and refuses, having
changed nothing, when the copy's alembic_version is unknown, a relation that
revision (or LangGraph) must have is missing, an owner is an orphan (a role
dropped without a successor), or an owner is one the hand-over does not expect.
After the hand-over it asserts that staging's own roles own everything.

Run from the repo root:
    pytest scripts/tests/test_staging_branch_inventory.py
"""

from __future__ import annotations

import ast
import contextlib
import importlib.util
import io
import os
import re
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

_HAVE_DEPS = all(
    importlib.util.find_spec(m) is not None for m in ("psycopg", "databricks.sdk")
)
_HAVE_ALEMBIC = importlib.util.find_spec("alembic") is not None

import staging_branch_inventory as inv  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
MIGRATIONS = REPO / "reviewer_app" / "migrations"
HEAD = "20261124_000039"
STAGING_REVIEWER = "4c2ad0c9-e208-44dd-9dfc-fd64edace8d6"
STAGING_AGENT = "ae59b552-7080-44f8-9d7a-9e29c0e83886"
STAGING_GROUP = "lakercm-checkpoint-runtime-staging"
PROD_REVIEWER = "af4628b0-077c-4814-8310-8eb43e296720"
PROD_GROUP = "lakercm-checkpoint-runtime"


def _rel(name, owner, kind="r", acl=None):
    return (name, kind, owner, acl)


def _reviewer_tables(version=HEAD):
    return sorted(inv.tables_at(version) | {"alembic_version"})


def _fresh_child(version=HEAD):
    """A copy of production: reviewer tables by prod's reviewer, LangGraph by
    prod's group."""
    return [_rel(n, PROD_REVIEWER) for n in _reviewer_tables(version)] + [
        _rel(n, PROD_GROUP) for n in inv.LANGGRAPH_TABLES
    ]


def _handed_over():
    return [_rel(n, STAGING_REVIEWER) for n in _reviewer_tables()] + [
        _rel(n, STAGING_GROUP) for n in inv.LANGGRAPH_TABLES
    ]


def _tuple_constant(path: Path, name: str) -> tuple:
    for node in ast.walk(ast.parse(path.read_text())):
        if isinstance(node, ast.Assign) and any(
            getattr(t, "id", None) == name for t in node.targets
        ):
            return ast.literal_eval(node.value)
    raise AssertionError(f"{name} not in {path.name}")


@unittest.skipUnless(_HAVE_ALEMBIC, "alembic not installed")
class TestTheRevisionMapIsTheChain(unittest.TestCase):
    """REVISIONS must match reviewer_app/migrations exactly: a revision that
    adds or drops a table fails here until it is entered."""

    def setUp(self):
        from alembic.script import ScriptDirectory

        with mock.patch.dict(os.environ, {"AGENT_SP_CLIENT_ID": "test-agent-sp"}):
            self.script = ScriptDirectory(str(MIGRATIONS))
            self.revs = {r.revision: r for r in self.script.walk_revisions()}

    def test_every_revision_and_its_parents(self):
        self.assertEqual(set(inv.REVISIONS), set(self.revs))
        for rev, (parents, _c, _d) in inv.REVISIONS.items():
            down = self.revs[rev].down_revision
            down = (
                () if down is None else (down if isinstance(down, tuple) else (down,))
            )
            self.assertEqual(tuple(parents), tuple(down), rev)

    def test_every_revisions_creates_and_drops(self):
        event = re.compile(
            r"(DROP TABLE IF EXISTS|CREATE TABLE(?: IF NOT EXISTS)?) "
            r"(?:public\.)?([a-z_]+)"
        )
        for rev, (_p, created, dropped) in inv.REVISIONS.items():
            text = Path(self.revs[rev].path).read_text()
            upgrade = text.split("def downgrade", 1)[0]
            last = {}
            for verb, table in event.findall(upgrade):
                last[table] = "drop" if verb.startswith("DROP") else "create"
            self.assertEqual(
                set(created), {t for t, v in last.items() if v == "create"}, rev
            )
            self.assertEqual(
                set(dropped), {t for t, v in last.items() if v == "drop"}, rev
            )
            self.assertNotIn("op.create_table", upgrade, rev)
            self.assertNotIn("op.drop_table", upgrade, rev)

    def test_the_head_is_the_chains(self):
        self.assertEqual(self.script.get_heads(), [HEAD])


class TestTablesAt(unittest.TestCase):
    def test_the_head_has_what_the_agent_reads_and_not_the_dropped_table(self):
        reads = _tuple_constant(MIGRATIONS / "checkpoint_reads.py", "AGENT_READ_TABLES")
        head = inv.tables_at(HEAD)
        self.assertTrue(set(reads) <= head, set(reads) - head)
        self.assertNotIn("document_embeddings", head)
        self.assertIn("review_drafts", head)

    def test_a_side_branch_has_only_its_own_ancestry(self):
        # 000030 sits beside 000029, so it has embeddings but not notes.
        tables = inv.tables_at("20260914_000030")
        self.assertIn("document_embeddings", tables)
        self.assertNotIn("document_notes", tables)

    def test_an_unknown_revision_is_unknown(self):
        self.assertIsNone(inv.tables_at("20991231_999999"))


class FakeCursor:
    def __init__(self, conn):
        self.conn = conn
        self._rows = []

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def execute(self, sql, params=None):
        self.conn.executed.append(" ".join(sql.split()))
        if "FROM pg_class" in sql:
            self._rows = self.conn.relations
        elif "FROM pg_roles" in sql:
            self._rows = self.conn.roles
        elif "FROM public.alembic_version" in sql:
            self._rows = [(v,) for v in self.conn.versions]
        else:
            self._rows = []

    def fetchall(self):
        return list(self._rows)


class FakeConn:
    def __init__(self, relations, roles=(), versions=(HEAD,)):
        self.relations = relations
        self.roles = list(roles)
        self.versions = list(versions)
        self.executed = []
        self.commits = 0
        self.rollbacks = 0

    def cursor(self):
        return FakeCursor(self)

    def commit(self):
        self.commits += 1

    def rollback(self):
        self.rollbacks += 1

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


class TestReadOnly(unittest.TestCase):
    def test_it_only_reads_inside_a_read_only_transaction(self):
        conn = FakeConn([_rel("alembic_version", PROD_REVIEWER)])
        relations, _, versions = inv.read_inventory(conn)
        self.assertEqual(conn.executed[0], "SET TRANSACTION READ ONLY")
        for sql in conn.executed[1:]:
            self.assertTrue(sql.startswith("SELECT"), sql)
        self.assertEqual(conn.commits, 0)
        self.assertEqual(relations[0].owner, PROD_REVIEWER)
        self.assertEqual(versions, [HEAD])

    def test_no_alembic_table_means_no_version_query(self):
        conn = FakeConn([_rel("checkpoints", PROD_GROUP)])
        _, _, versions = inv.read_inventory(conn)
        self.assertEqual(versions, [])
        self.assertFalse(any("alembic_version" in s for s in conn.executed[1:]))

    def test_extension_owned_relations_are_left_out(self):
        self.assertIn("deptype = 'e'", inv.RELATIONS_SQL)


class TestProblems(unittest.TestCase):
    BEFORE = {STAGING_REVIEWER, STAGING_AGENT, STAGING_GROUP, PROD_GROUP, PROD_REVIEWER}

    def _check(self, rows, versions=(HEAD,), allowed=None):
        relations = [inv.Relation(*r) for r in rows]
        return inv.problems(relations, allowed or self.BEFORE, list(versions))

    def test_a_fresh_child_passes_the_check(self):
        self.assertEqual(self._check(_fresh_child()), [])

    def test_a_copy_at_an_older_revision_needs_only_that_revisions_tables(self):
        older = "20260929_000036"  # before review_drafts
        self.assertEqual(self._check(_fresh_child(older), versions=[older]), [])

    def test_a_missing_reviewer_table_is_refused(self):
        rows = [r for r in _fresh_child() if r[0] != "review_drafts"]
        found = self._check(rows)
        self.assertEqual(len(found), 1)
        self.assertIn("public.review_drafts is missing", found[0])

    def test_a_missing_langgraph_table_is_refused(self):
        rows = [r for r in _fresh_child() if r[0] != "store_vectors"]
        self.assertIn("public.store_vectors is missing", self._check(rows)[0])

    def test_an_unknown_or_absent_alembic_version_is_refused(self):
        for versions in ([], ["20991231_999999"], [HEAD, "20260930_000037"]):
            with self.subTest(versions):
                found = self._check(_fresh_child(), versions=versions)
                self.assertTrue(any("alembic_version" in line for line in found), found)

    def test_an_empty_branch_is_refused(self):
        self.assertTrue(self._check([], versions=[]))

    def test_an_orphan_is_refused(self):
        rows = _fresh_child() + [_rel("stray", "unknown (OID=16420)")]
        found = self._check(rows)
        self.assertEqual(len(found), 1)
        self.assertIn("dropped without a successor", found[0])

    def test_a_deployer_owned_table_is_refused(self):
        rows = _fresh_child() + [_rel("stray", "f1828f1c-deployer")]
        self.assertIn("does not expect", self._check(rows)[0])

    def test_after_the_hand_over_production_leftovers_fail(self):
        after = {STAGING_REVIEWER, STAGING_AGENT, STAGING_GROUP}
        rows = [r for r in _handed_over() if r[0] != "checkpoint_writes"] + [
            _rel("checkpoint_writes", PROD_GROUP)
        ]
        found = self._check(rows, allowed=after)
        self.assertEqual(len(found), 1)
        self.assertIn("checkpoint_writes", found[0])
        self.assertEqual(self._check(_handed_over(), allowed=after), [])


class TestStaleBindings(unittest.TestCase):
    def test_a_copied_binding_is_expected_and_a_live_one_adds_nothing(self):
        roles = {"lakercm-reviewer-sp": PROD_REVIEWER, "lakercm-agent-sp": "agent"}
        fake = mock.Mock()
        fake._existing_role.side_effect = lambda w, parent, rid: roles.get(rid)
        fake._bound_postgres_role.side_effect = lambda existing: existing
        with mock.patch.dict(sys.modules, {"add_lakebase_roles": fake}):
            found = inv.stale_bindings(
                object(),
                "projects/lakercm/branches/staging",
                ["lakercm-reviewer-sp", "lakercm-agent-sp", "absent"],
                {"agent"},
            )
        self.assertEqual(found, {PROD_REVIEWER})


class UndefinedTable(Exception):
    """psycopg's error for has_table_privilege on a name that resolves to no
    relation: the text-name form raises (`relation "public.x" does not
    exist`); only the OID form returns NULL."""


class ReadsCursor:
    """Answers missing_reads' SQL from the tables on the branch and the set of
    them the role can read, raising as Postgres does for a missing one."""

    def __init__(self, conn):
        self.conn = conn
        self._rows = []

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def execute(self, sql, params=None):
        self.conn.executed.append(sql)
        if sql.startswith("SELECT 1 FROM pg_roles"):
            self._rows = [(1,)] if self.conn.role_exists else []
        elif "has_schema_privilege" in sql:
            self._rows = [(self.conn.usage,)]
        elif "to_regclass" in sql:
            self._rows = [(params[0] not in self.conn.existing,)]
        elif "has_table_privilege" in sql:
            if params[1] not in self.conn.existing:
                raise UndefinedTable(f'relation "{params[1]}" does not exist')
            self._rows = [(params[1] in self.conn.readable,)]
        else:
            self._rows = []

    def fetchall(self):
        return list(self._rows)


class ReadsConn(FakeConn):
    def __init__(self, readable, usage=True, role_exists=True, existing=None):
        super().__init__([])
        self.readable = {f"public.{t}" for t in readable}
        self.usage = usage
        self.role_exists = role_exists
        tables = inv.AGENT_READ_TABLES if existing is None else existing
        self.existing = {f"public.{t}" for t in tables}

    def cursor(self):
        return ReadsCursor(self)


class TestAgentReads(unittest.TestCase):
    def test_the_table_list_is_the_reviewers(self):
        reads = _tuple_constant(MIGRATIONS / "checkpoint_reads.py", "AGENT_READ_TABLES")
        self.assertEqual(inv.AGENT_READ_TABLES, reads)

    def test_it_reads_in_a_read_only_transaction(self):
        conn = ReadsConn(inv.AGENT_READ_TABLES)
        self.assertEqual(inv.missing_reads(conn, STAGING_GROUP), [])
        self.assertEqual(conn.executed[0], "SET TRANSACTION READ ONLY")
        self.assertEqual(conn.commits, 0)

    def _check(self, conns, timeout=30):
        clock = [0.0]
        it = iter(conns)
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = inv.check_agent_reads(
                lambda: next(it),
                STAGING_GROUP,
                timeout,
                sleep=lambda s: clock.__setitem__(0, clock[0] + s),
                clock=lambda: clock[0],
            )
        return code, out.getvalue() + err.getvalue()

    def test_a_role_that_reads_everything_passes(self):
        code, _ = self._check([ReadsConn(inv.AGENT_READ_TABLES)])
        self.assertEqual(code, 0)

    def test_a_late_boot_is_retried_within_the_window(self):
        late = [ReadsConn(()), ReadsConn(inv.AGENT_READ_TABLES)]
        code, out = self._check(late)
        self.assertEqual(code, 0, out)
        self.assertIn("retrying", out)

    def test_a_gap_past_the_window_fails_and_names_the_table(self):
        partial = [t for t in inv.AGENT_READ_TABLES if t != "document_chunks"]
        code, out = self._check([ReadsConn(partial)] * 10, timeout=15)
        self.assertEqual(code, inv.EXIT_REFUSED)
        self.assertIn("SELECT on public.document_chunks", out)

    def test_a_missing_role_or_usage_fails(self):
        code, out = self._check([ReadsConn((), role_exists=False)] * 10, timeout=0)
        self.assertEqual(code, inv.EXIT_REFUSED)
        self.assertIn("has no Postgres role", out)
        code, out = self._check(
            [ReadsConn(inv.AGENT_READ_TABLES, usage=False)] * 10, timeout=0
        )
        self.assertIn("USAGE on schema public", out)

    # A missing table once raised UndefinedTable out of
    # missing_reads on the first poll, so the deploy stopped unretried and
    # without the table's name.
    BEFORE_POLICY_CHUNKS = tuple(
        t for t in inv.AGENT_READ_TABLES if t != "policy_chunks"
    )

    def test_a_missing_table_is_reported_as_missing_not_as_a_read_or_a_raise(self):
        conn = ReadsConn(self.BEFORE_POLICY_CHUNKS, existing=self.BEFORE_POLICY_CHUNKS)
        self.assertEqual(
            inv.missing_reads(conn, STAGING_GROUP),
            ["public.policy_chunks (it does not exist on this branch)"],
        )
        # Its privilege is never asked about, so nothing raises.
        asked = [s for s in conn.executed if "has_table_privilege" in s]
        self.assertEqual(len(asked), len(self.BEFORE_POLICY_CHUNKS))
        self.assertEqual(conn.executed[0], "SET TRANSACTION READ ONLY")
        self.assertEqual(conn.commits, 0)

    def test_a_missing_table_and_a_missing_read_are_told_apart(self):
        readable = [t for t in self.BEFORE_POLICY_CHUNKS if t != "document_chunks"]
        conn = ReadsConn(readable, existing=self.BEFORE_POLICY_CHUNKS)
        self.assertEqual(
            inv.missing_reads(conn, STAGING_GROUP),
            [
                "SELECT on public.document_chunks",
                "public.policy_chunks (it does not exist on this branch)",
            ],
        )

    def test_a_table_the_boot_creates_late_is_retried_within_the_window(self):
        late = [
            ReadsConn(self.BEFORE_POLICY_CHUNKS, existing=self.BEFORE_POLICY_CHUNKS),
            ReadsConn(inv.AGENT_READ_TABLES),
        ]
        code, out = self._check(late)
        self.assertEqual(code, 0, out)
        self.assertIn("retrying", out)

    def test_a_table_still_missing_past_the_window_fails_and_names_it(self):
        missing = ReadsConn(
            self.BEFORE_POLICY_CHUNKS, existing=self.BEFORE_POLICY_CHUNKS
        )
        code, out = self._check([missing] * 10, timeout=15)
        self.assertEqual(code, inv.EXIT_REFUSED)
        self.assertIn("public.policy_chunks (it does not exist on this branch)", out)
        self.assertNotIn("SELECT on public.policy_chunks", out)
        self.assertIn("creates the tables", out)


class SessionsCursor(ReadsCursor):
    """ReadsCursor, plus pg_stat_activity answered from the conn's sessions,
    filtered on application_name as the real query is."""

    def execute(self, sql, params=None):
        if "FROM pg_stat_activity" in sql:
            self.conn.executed.append(sql)
            self.conn.session_params.append(params)
            self._rows = [
                (4000 + i, role, f"2026-11-24 02:44:{30 + i}+00", "idle")
                for i, role in enumerate(self.conn.by_app.get(params[0], []))
            ]
            return
        super().execute(sql, params)


# This run's tagged application_name (deploy_all.staging_pg_appname_tag), and
# the one an earlier run's deployment (or the one a start revives) carries.
AGENT_APP = "lakercm-agent-staging@45312248227-1"
OLD_AGENT_APP = "lakercm-agent-staging@45295152046-1"


class SessionsConn(ReadsConn):
    def __init__(self, sessions, readable=inv.AGENT_READ_TABLES, by_app=None):
        super().__init__(readable)
        self.by_app = by_app if by_app is not None else {AGENT_APP: list(sessions)}
        self.session_params = []

    def cursor(self):
        return SessionsCursor(self)


class TestAgentAppReads(unittest.TestCase):
    """The deployed agent's role, read from its Postgres sessions: the Apps API
    returns its env var names without values."""

    def test_it_only_reads_pg_stat_activity_in_a_read_only_transaction(self):
        conn = SessionsConn([STAGING_GROUP])
        sessions = inv.app_sessions(conn, AGENT_APP)
        self.assertEqual([s.usename for s in sessions], [STAGING_GROUP])
        self.assertEqual(sessions[0].pid, 4000)
        self.assertEqual(conn.executed[0], "SET TRANSACTION READ ONLY")
        self.assertEqual(conn.executed[1], inv.SESSIONS_SQL)
        self.assertEqual(conn.session_params, [(AGENT_APP,)])
        self.assertEqual((conn.commits, conn.rollbacks), (0, 1))

    def test_the_sql_is_one_select_on_this_database_and_app_without_the_query(self):
        sql = inv.SESSIONS_SQL
        self.assertTrue(
            sql.startswith(
                "SELECT pid, usename, backend_start, state FROM pg_stat_activity"
            )
        )
        self.assertIn("application_name = %s", sql)
        self.assertIn("datname = current_database()", sql)
        self.assertNotIn("query", sql)
        self.assertNotIn(";", sql)

    def test_a_session_without_a_role_counts_as_a_role_of_its_own(self):
        rows = [
            inv.Session(1, STAGING_GROUP, "t", "idle"),
            inv.Session(2, None, "t", ""),
        ]
        self.assertEqual(inv.session_roles(rows), [inv.NO_ROLE, STAGING_GROUP])

    def _check(self, conns, timeout=30):
        clock = [0.0]
        it = iter(conns)
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = inv.check_agent_app_reads(
                lambda: next(it),
                AGENT_APP,
                timeout,
                sleep=lambda s: clock.__setitem__(0, clock[0] + s),
                clock=lambda: clock[0],
            )
        return code, out.getvalue() + err.getvalue()

    def test_one_role_that_reads_everything_passes(self):
        code, out = self._check([SessionsConn([STAGING_GROUP])] * 2)
        self.assertEqual(code, 0, out)
        self.assertIn(f"connect as {STAGING_GROUP!r}", out)
        self.assertIn(f"PGUSER {STAGING_GROUP!r} reads every table", out)
        # The evidence: each session, with when it was opened.
        self.assertIn("pid 4000", out)
        self.assertIn("backend_start 2026-11-24 02:44:30+00", out)

    def test_the_role_checked_is_the_sessions_role(self):
        # An agent without PGUSER connects as its own SP, which has no reads.
        conns = [SessionsConn([STAGING_AGENT], readable=())] * 10
        code, out = self._check(conns, timeout=15)
        self.assertEqual(code, inv.EXIT_REFUSED)
        self.assertIn(f"PGUSER {STAGING_AGENT!r} still lacks", out)

    def test_a_late_session_is_retried_within_the_window(self):
        conns = [SessionsConn([]), SessionsConn([STAGING_GROUP])] + [
            SessionsConn([STAGING_GROUP])
        ]
        code, out = self._check(conns)
        self.assertEqual(code, 0, out)
        self.assertIn("no session yet; retrying", out)

    def test_no_session_past_the_window_fails(self):
        code, out = self._check([SessionsConn([])] * 10, timeout=15)
        self.assertEqual(code, inv.EXIT_REFUSED)
        self.assertIn(f"{AGENT_APP} has no session", out)

    def test_sessions_under_two_roles_fail_closed(self):
        two = [SessionsConn([STAGING_AGENT, STAGING_GROUP])] * 10
        code, out = self._check(two, timeout=15)
        self.assertEqual(code, inv.EXIT_REFUSED)
        self.assertIn("ambiguous", out)
        self.assertIn(STAGING_AGENT, out)
        self.assertIn(STAGING_GROUP, out)

    def test_an_old_session_that_ends_in_the_window_is_waited_out(self):
        conns = [SessionsConn([STAGING_AGENT, STAGING_GROUP])] + [
            SessionsConn([STAGING_GROUP])
        ] * 2
        code, out = self._check(conns)
        self.assertEqual(code, 0, out)

    def test_the_reads_check_gets_what_is_left_of_the_window(self):
        partial = [t for t in inv.AGENT_READ_TABLES if t != "document_chunks"]
        conns = [SessionsConn([])] * 2 + [SessionsConn([STAGING_GROUP], partial)] * 10
        code, out = self._check(conns, timeout=20)
        self.assertEqual(code, inv.EXIT_REFUSED)
        self.assertIn("SELECT on public.document_chunks", out)
        self.assertEqual(out.count("lacks 1 read(s) so far; retrying"), 0)

    def test_a_role_other_than_the_declared_group_fails(self):
        clock = [0.0]
        conns = iter([SessionsConn([STAGING_AGENT])] * 3)
        err = io.StringIO()
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(err):
            code = inv.check_agent_app_reads(
                lambda: next(conns),
                AGENT_APP,
                30,
                expect_role=STAGING_GROUP,
                sleep=lambda s: clock.__setitem__(0, clock[0] + s),
                clock=lambda: clock[0],
            )
        self.assertEqual(code, inv.EXIT_REFUSED)
        self.assertIn(
            f"connects as {STAGING_AGENT!r}, not the declared", err.getvalue()
        )

    def test_an_earlier_deployments_sessions_are_not_this_runs(self):
        # The previous deployment's agent (a start revives it) still holds a
        # session as the group, under its own run's tag; this run's has none.
        # Untagged, that session would have passed for this deployment's.
        old_only = {OLD_AGENT_APP: [STAGING_GROUP], AGENT_APP: []}
        conns = [SessionsConn((), by_app=old_only)] * 10
        code, out = self._check(conns, timeout=15)
        self.assertEqual(code, inv.EXIT_REFUSED)
        self.assertIn(f"{AGENT_APP} has no session", out)
        self.assertNotIn(STAGING_GROUP + "' reads", out)

    def test_only_this_runs_tag_is_counted(self):
        both = {OLD_AGENT_APP: [STAGING_AGENT], AGENT_APP: [STAGING_GROUP]}
        code, out = self._check([SessionsConn((), by_app=both)] * 2)
        self.assertEqual(code, 0, out)
        self.assertIn(f"connect as {STAGING_GROUP!r}", out)

    def test_it_is_a_mode_of_its_own(self):
        pairs = (
            ["--agent-reads", "r", "--agent-reads-app", "a"],
            ["--check", "--agent-reads-app", "a"],
        )
        for pair in pairs:
            with self.subTest(pair):
                with (
                    contextlib.redirect_stderr(io.StringIO()),
                    self.assertRaises(SystemExit),
                ):
                    inv.main(["--branch", "staging", *pair])


@unittest.skipUnless(_HAVE_DEPS, "psycopg and databricks-sdk needed")
class TestMain(unittest.TestCase):
    def _run(self, argv, relations, roles=(), versions=(HEAD,), host="ep.example"):
        conn = FakeConn(relations, roles, versions)
        w = SimpleNamespace(
            current_user=SimpleNamespace(me=lambda: SimpleNamespace(user_name="dep"))
        )
        out, err = io.StringIO(), io.StringIO()
        with (
            mock.patch.dict(os.environ, {"BUNDLE_VAR_lakebase_pg_host": host}),
            mock.patch("databricks.sdk.WorkspaceClient", return_value=w) as client,
            mock.patch("psycopg.connect", return_value=conn) as connect,
            mock.patch(
                "migrate_checkpointer_to_group_role._resolve_pg_dsn", return_value={}
            ),
            mock.patch.object(
                inv, "stale_bindings", return_value={PROD_REVIEWER}
            ) as stale,
            contextlib.redirect_stdout(out),
            contextlib.redirect_stderr(err),
        ):
            code = inv.main(argv)
        return code, out.getvalue() + err.getvalue(), client, connect, stale

    STAGING_ROLES = ["--allow", STAGING_REVIEWER, "--allow", STAGING_AGENT]
    CHECK = [
        "--branch",
        "staging",
        "--check",
        *STAGING_ROLES,
        "--allow",
        STAGING_GROUP,
        "--allow",
        PROD_GROUP,
        "--stale-role-id",
        "lakercm-reviewer-sp",
    ]
    VERIFY = [
        "--branch",
        "staging",
        "--verify",
        *STAGING_ROLES,
        "--allow",
        STAGING_GROUP,
        "--agent-role",
        STAGING_AGENT,
        "--group-role",
        STAGING_GROUP,
    ]

    def test_check_passes_a_fresh_child(self):
        code, out, _, _, _ = self._run(self.CHECK, _fresh_child())
        self.assertEqual(code, 0, out)
        self.assertIn(f"alembic_version: ['{HEAD}']", out)
        self.assertIn("every required relation is there", out)

    def test_check_refuses_an_orphan_and_names_it(self):
        rows = _fresh_child() + [_rel("stray", "unknown (OID=16420)")]
        code, out, _, _, _ = self._run(self.CHECK, rows)
        self.assertEqual(code, inv.EXIT_REFUSED)
        self.assertIn("public.stray", out)
        self.assertIn("Nothing was changed", out)

    def test_check_refuses_a_copy_that_lost_the_reviewers_schema(self):
        rows = [_rel(n, PROD_GROUP) for n in inv.LANGGRAPH_TABLES]
        code, out, _, _, _ = self._run(self.CHECK, rows, versions=())
        self.assertEqual(code, inv.EXIT_REFUSED)
        self.assertIn("public.alembic_version is missing", out)

    def test_verify_passes_once_staging_owns_everything(self):
        roles = [(STAGING_AGENT, False, True, [STAGING_GROUP])]
        code, out, _, _, stale = self._run(self.VERIFY, _handed_over(), roles)
        self.assertEqual(code, 0, out)
        self.assertIn(f"{STAGING_GROUP} IS among them", out)
        stale.assert_not_called()  # after the hand-over, copies are not expected

    def test_the_owner_line_names_the_owners_found_beside_the_expected(self):
        # An earlier version printed the --allow set as "owned by".
        allowed = sorted([STAGING_REVIEWER, STAGING_AGENT, STAGING_GROUP])
        code, out, _, _, _ = self._run(self.VERIFY, _handed_over())
        self.assertEqual(code, 0, out)
        owners = sorted([STAGING_REVIEWER, STAGING_GROUP])
        self.assertIn(
            f"every required relation is there, owned by: {owners} (each one of "
            f"the expected {allowed})",
            out,
        )
        code, out, _, _, _ = self._run(self.CHECK, _fresh_child())
        self.assertIn(f"owned by: {sorted([PROD_REVIEWER, PROD_GROUP])} (", out)

    def test_membership_is_logged_with_why_it_is_not_asserted(self):
        # A staging run had the agent SP's member_of=[], and its reads passed.
        # The agent connects as the group role, which --agent-reads-app checks.
        why = (
            "(logged only: the agent's sessions connect as the group role itself, "
            "and --agent-reads-app checks that role's reads after the roll)"
        )
        roles = [(STAGING_AGENT, False, True, [])]
        code, out, _, _, _ = self._run(self.VERIFY, _handed_over(), roles)
        self.assertEqual(code, 0, out)
        self.assertIn(f"member_of=[]; {STAGING_GROUP} is NOT among them {why}", out)
        code, out, _, _, _ = self._run(self.VERIFY, _handed_over(), [])
        self.assertEqual(code, 0, out)
        self.assertIn(f"is not a Postgres role on this branch {why}", out)

    def test_verify_fails_on_anything_production_still_owns(self):
        rows = [r for r in _handed_over() if r[0] != "checkpoint_blobs"] + [
            _rel("checkpoint_blobs", PROD_GROUP)
        ]
        code, out, _, _, _ = self._run(self.VERIFY, rows)
        self.assertEqual(code, inv.EXIT_REFUSED)
        self.assertIn("FAILED: after the hand-over", out)
        self.assertIn("checkpoint_blobs", out)

    def test_any_other_branch_is_refused_before_connecting(self):
        for branch in ("production", "prod", "pv1", "dev"):
            with self.subTest(branch):
                code, _, client, connect, _ = self._run(
                    ["--branch", branch, "--check"], []
                )
                self.assertEqual(code, inv.EXIT_REFUSED)
                client.assert_not_called()
                connect.assert_not_called()

    def test_an_unresolved_host_fails_before_connecting(self):
        code, _, _, connect, _ = self._run(self.CHECK, [], host="PENDING")
        self.assertEqual(code, 1)
        connect.assert_not_called()

    def test_agent_reads_app_checks_the_role_its_sessions_use(self):
        conn = SessionsConn([STAGING_GROUP])
        w = SimpleNamespace(
            current_user=SimpleNamespace(me=lambda: SimpleNamespace(user_name="dep"))
        )
        out = io.StringIO()
        argv = ["--branch", "staging", "--agent-reads-app", AGENT_APP]
        argv += ["--expect-role", STAGING_GROUP, "--timeout", "0"]
        with (
            mock.patch.dict(os.environ, {"BUNDLE_VAR_lakebase_pg_host": "ep.example"}),
            mock.patch("databricks.sdk.WorkspaceClient", return_value=w),
            mock.patch("psycopg.connect", return_value=conn) as connect,
            mock.patch(
                "migrate_checkpointer_to_group_role._resolve_pg_dsn", return_value={}
            ) as dsn,
            contextlib.redirect_stdout(out),
            contextlib.redirect_stderr(out),
        ):
            code = inv.main(argv)
        self.assertEqual(code, 0, out.getvalue())
        self.assertIn(f"connect as {STAGING_GROUP!r}", out.getvalue())
        self.assertEqual(conn.session_params, [(AGENT_APP,)])
        dsn.assert_called_with(
            w, "projects/lakercm/branches/staging/endpoints/primary", role="dep"
        )
        connect.assert_called_with(autocommit=False)


if __name__ == "__main__":
    unittest.main()
