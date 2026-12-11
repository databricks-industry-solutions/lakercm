"""The checkpoint role's reads, reconciled on every reviewer boot.

Staging's branch starts at production's alembic head, with the one-shot grants
of 000027-000036 applied to production's checkpoint role only, and a fresh
staging child will always inherit an alembic_version past any new one-shot
revision. So migrations/env.py calls migrations/checkpoint_reads.reconcile
after every `upgrade head`, at head included. It grants the role its reads,
proves them with has_*_privilege, and raises on any gap.

Run from the repo root:
    python3 -m pytest reviewer_app/tests/test_checkpoint_reads.py
"""

from __future__ import annotations

import ast
import contextlib
import importlib.util
import os
import re
import runpy
import sys
import unittest
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest import mock

MIGRATIONS = Path(__file__).resolve().parents[1] / "migrations"
VERSIONS = MIGRATIONS / "versions"
MODULE = MIGRATIONS / "checkpoint_reads.py"
STAGING_ROLE = "lakercm-checkpoint-runtime-staging"

_HAVE_ALEMBIC = importlib.util.find_spec("alembic") is not None


def _load():
    spec = importlib.util.spec_from_file_location("checkpoint_reads", MODULE)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _tuple_constant(path: Path, name: str) -> tuple:
    for node in ast.walk(ast.parse(path.read_text())):
        if isinstance(node, ast.Assign) and any(
            getattr(t, "id", None) == name for t in node.targets
        ):
            return ast.literal_eval(node.value)
    raise AssertionError(f"{name} not in {path.name}")


class TestTheListMatchesTheChain(unittest.TestCase):
    """The tables reconciled are exactly the ones 000027-000039 leave granted."""

    def test_the_list_is_the_chains(self):
        granted = set(
            _tuple_constant(
                VERSIONS / "20260528_000027_grant_checkpoint_runtime_role.py",
                "AGENT_READ_TABLES",
            )
        )
        # The last CREATE or DROP each upgrade makes, in revision order: a table
        # whose last one is a DROP is gone at head (000036: document_embeddings).
        # Most of these revisions DROP IF EXISTS right before their CREATE.
        last = {}
        event = re.compile(
            r"(DROP TABLE IF EXISTS|CREATE TABLE(?: IF NOT EXISTS)?) "
            r"(?:public\.)?([a-z_]+)"
        )
        for path in sorted(VERSIONS.glob("2026*_0000[23]*.py")):
            number = int(re.search(r"_0000(\d\d)_", path.name).group(1))
            if not 27 <= number <= 39:
                continue
            text = path.read_text()
            granted |= set(re.findall(r"ON public\.([a-z_]+) TO", text))
            upgrade = text.split("def downgrade", 1)[0]
            for verb, table in event.findall(upgrade):
                last[table] = "drop" if verb.startswith("DROP") else "create"
        dropped = {t for t, verb in last.items() if verb == "drop"}
        expected = granted - dropped
        self.assertIn("document_embeddings", dropped)
        self.assertEqual(
            set(_tuple_constant(MODULE, "AGENT_READ_TABLES")),
            expected,
            sorted(expected),
        )

    def test_it_is_not_a_revision(self):
        # A one-shot revision is skipped on every fresh staging child once prod
        # has run it.
        self.assertFalse(list(VERSIONS.glob("*checkpoint_role_reads*")))
        self.assertNotIn("down_revision", MODULE.read_text())


class FakeConnection:
    """Answers reconcile's SQL from a set of held (privilege, object) grants."""

    def __init__(self, roles=(STAGING_ROLE,), held=(), grantable=True):
        self.roles = set(roles)
        self.held = set(held)
        self.grantable = grantable
        self.executed = []

    @contextlib.contextmanager
    def begin_nested(self):
        yield

    def exec_driver_sql(self, sql, params=None):
        self.executed.append(sql)
        result = mock.Mock()
        if sql.startswith("SELECT 1 FROM pg_roles"):
            result.scalar.return_value = 1 if params["r"] in self.roles else None
        elif sql.startswith("SELECT has_schema_privilege"):
            result.scalar.return_value = (params["p"], "public") in self.held
        elif sql.startswith("SELECT has_table_privilege"):
            result.scalar.return_value = ("SELECT", params["t"]) in self.held
        elif sql.startswith("GRANT"):
            if not self.grantable:
                raise RuntimeError("permission denied")
            m = re.match(r"GRANT (\w+) ON (?:SCHEMA )?(\S+) TO", sql)
            self.held.add((m.group(1), m.group(2)))
        return result


class TestReconcile(unittest.TestCase):
    def setUp(self):
        self.mod = _load()
        # 000027 granted USAGE and CREATE on public.
        self.everything = {("USAGE", "public"), ("CREATE", "public")} | {
            ("SELECT", f"public.{t}") for t in self.mod.AGENT_READ_TABLES
        }

    def test_staging_gets_every_read_and_the_check_passes(self):
        conn = FakeConnection()
        self.mod.reconcile(conn, STAGING_ROLE)
        grants = [s for s in conn.executed if s.startswith("GRANT")]
        self.assertIn(f'GRANT USAGE ON SCHEMA public TO "{STAGING_ROLE}"', grants)
        self.assertIn(f'GRANT CREATE ON SCHEMA public TO "{STAGING_ROLE}"', grants)
        for table in self.mod.AGENT_READ_TABLES:
            self.assertIn(f'GRANT SELECT ON public.{table} TO "{STAGING_ROLE}"', grants)

    def test_dev_and_prod_with_every_grant_already_change_nothing(self):
        prod = "lakercm-checkpoint-runtime"
        conn = FakeConnection(roles=(prod,), held=self.everything)
        self.mod.reconcile(conn, prod)
        self.assertEqual(conn.held, self.everything)

    def test_create_on_public_is_checked(self):
        # The agent's LangGraph setup() runs CREATE TABLE IF NOT EXISTS on every
        # boot and is refused without it (a staging boot's agent log showed it).
        self.assertEqual(self.mod.CHECKED_SCHEMA_PRIVILEGES, ("USAGE", "CREATE"))
        held = self.everything - {("CREATE", "public")}
        with self.assertRaises(RuntimeError) as ctx:
            self.mod.reconcile(FakeConnection(held=held, grantable=False), STAGING_ROLE)
        self.assertIn("CREATE on schema public", str(ctx.exception))

    def test_at_head_with_a_missing_acl_it_is_granted(self):
        # The case a one-shot revision misses: prod's copy is past every
        # revision, and staging's role lacks one read.
        held = self.everything - {("SELECT", "public.document_chunks")}
        conn = FakeConnection(held=held)
        self.mod.reconcile(conn, STAGING_ROLE)
        self.assertIn(("SELECT", "public.document_chunks"), conn.held)

    def test_a_grant_that_cannot_land_raises_and_names_what_is_missing(self):
        with self.assertRaises(RuntimeError) as ctx:
            self.mod.reconcile(FakeConnection(grantable=False), STAGING_ROLE)
        self.assertIn(
            "SELECT on public.document_extraction_reviews", str(ctx.exception)
        )

    def test_a_policy_chunks_gap_is_fatal_like_the_other_reads(self):
        # The agent reads policy_chunks by default
        # (LAKERCM_POLICY_RETRIEVER=lakebase), so a missing SELECT on it stops
        # the reviewer's boot, the same as the other tables.
        self.assertIn("policy_chunks", self.mod.AGENT_READ_TABLES)
        held = self.everything - {("SELECT", "public.policy_chunks")}
        with self.assertRaises(RuntimeError) as ctx:
            self.mod.reconcile(FakeConnection(held=held, grantable=False), STAGING_ROLE)
        self.assertIn("SELECT on public.policy_chunks", str(ctx.exception))

    def test_a_role_that_already_reads_everything_passes_without_new_grants(self):
        # A slot: the agent's own superuser role reads every table, and may
        # create on public, already.
        slot_agent = "11111111-2222-3333-4444-555555555555"
        conn = FakeConnection(
            roles=(slot_agent,), held=self.everything, grantable=False
        )
        self.mod.reconcile(conn, slot_agent)

    def test_a_set_but_absent_role_raises(self):
        with self.assertRaises(RuntimeError):
            self.mod.reconcile(FakeConnection(roles=()), STAGING_ROLE)

    def test_an_unset_role_does_nothing(self):
        conn = FakeConnection()
        self.mod.reconcile(conn, "")
        self.mod.reconcile(conn, None)
        self.assertEqual(conn.executed, [])

    def test_a_quote_in_the_role_name_is_escaped(self):
        self.assertEqual(self.mod._quoted('a"b'), '"a""b"')


class _EnvConnection:
    """What env.py's engine.connect() hands it, recording transaction order."""

    def __init__(self, log):
        self.log = log
        self.open = False

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def in_transaction(self):
        return self.open

    def commit(self):
        self.log.append("commit")
        self.open = False

    @contextlib.contextmanager
    def begin(self):
        self.log.append("begin")
        self.open = True
        yield
        self.log.append("end")
        self.open = False


@unittest.skipUnless(_HAVE_ALEMBIC, "alembic not installed")
class TestEnvCallsItOnEveryUpgradeHead(unittest.TestCase):
    """The destination comes from REAL Alembic: a ScriptDirectory on this repo's
    migrations and EnvironmentContext.get_revision_argument, which resolves
    "head" to the revision id before env.py sees it. A guard comparing it
    with the literal "head" would never reconcile, and a lambda that handed
    back "head" as typed let such a guard pass."""

    @classmethod
    def setUpClass(cls):
        from alembic.script import ScriptDirectory

        # The revision modules read the SP ids at import.
        ids = {"AGENT_SP_CLIENT_ID": "agent-sp", "REVIEWER_SP_CLIENT_ID": "reviewer-sp"}
        with mock.patch.dict(os.environ, ids):
            cls.script = ScriptDirectory(str(MIGRATIONS))
            cls.heads = tuple(cls.script.get_heads())

    def _real_destination(self, destination):
        """What Alembic hands env.py for `upgrade/downgrade <destination>`."""
        from alembic.config import Config
        from alembic.runtime.environment import EnvironmentContext

        ctx = EnvironmentContext(Config(), self.script, destination_rev=destination)
        return ctx.get_revision_argument

    def _real_argument(self, opts):
        """get_revision_argument over a command's opts: without destination_rev
        it raises KeyError, as alembic does for current and history."""
        from alembic.config import Config
        from alembic.runtime.environment import EnvironmentContext

        return EnvironmentContext(Config(), self.script, **opts).get_revision_argument

    def _run_env(self, destination, db_heads=None, command="upgrade", opts=None):
        log = []
        conn = _EnvConnection(log)
        # The database's alembic_version after the migrations (no database
        # here): MigrationContext.get_current_heads returns a tuple of ids.
        after = self.heads if db_heads is None else tuple(db_heads)
        # What alembic.command.<command> leaves in MigrationContext.opts.
        if opts is None:
            opts = {"fn": _alembic_fn(command), "destination_rev": destination}

        @contextlib.contextmanager
        def begin_transaction():
            log.append("migrations: begin")
            yield
            log.append("migrations: commit")

        context = SimpleNamespace(
            config=SimpleNamespace(config_file_name=None, attributes={}),
            is_offline_mode=lambda: False,
            configure=lambda **kw: None,
            begin_transaction=begin_transaction,
            run_migrations=lambda: log.append("run_migrations"),
            get_revision_argument=self._real_argument(opts),
            script=self.script,
            get_context=lambda: SimpleNamespace(
                get_current_heads=lambda: after, opts=opts
            ),
        )
        fake_reads = ModuleType("checkpoint_reads")
        fake_reads.reconcile = lambda c, role: log.append(
            ("reconcile", role, conn.in_transaction())
        )
        engine = mock.Mock()
        engine.connect.return_value = conn
        ws = mock.Mock()
        ws.postgres.generate_database_credential.return_value = SimpleNamespace(
            token="t"
        )
        env = {
            "PGHOST": "ep.example.com",
            "PGUSER": "reviewer-sp",
            "CHECKPOINT_ROLE_NAME": STAGING_ROLE,
        }
        import alembic

        with (
            mock.patch.object(alembic, "context", context, create=True),
            mock.patch("sqlalchemy.create_engine", return_value=engine),
            mock.patch("databricks.sdk.WorkspaceClient", return_value=ws),
            mock.patch.dict(sys.modules, {"checkpoint_reads": fake_reads}),
            mock.patch.dict(os.environ, env),
        ):
            runpy.run_path(str(MIGRATIONS / "env.py"))
        return log

    def test_alembic_resolves_head_before_env_py_sees_it(self):
        # The fact the literal comparison missed.
        self.assertEqual(self._real_destination("head")(), self.heads[0])
        self.assertNotEqual(self._real_destination("head")(), "head")
        self.assertEqual(self._real_destination("heads")(), self.heads)

    def test_upgrade_to_head_reconciles_after_the_migrations_commit(self):
        for destination in ("head", "heads", self.heads[0]):
            with self.subTest(destination):
                log = self._run_env(destination)
                self.assertEqual(
                    log,
                    [
                        "migrations: begin",
                        "run_migrations",
                        "migrations: commit",
                        "begin",
                        ("reconcile", STAGING_ROLE, True),
                        "end",
                    ],
                )

    def test_a_downgrade_or_an_upgrade_short_of_head_does_not(self):
        older = self.script.get_revision(self.heads[0]).down_revision
        cases = {
            "downgrade to the revision before head": (older, (older,), "downgrade"),
            "downgrade -1": ("-1", (older,), "downgrade"),
            "downgrade base": ("base", (), "downgrade"),
            "upgrade to an older revision": (older, (older,), "upgrade"),
        }
        for label, (destination, db_heads, command) in cases.items():
            with self.subTest(label):
                log = self._run_env(destination, db_heads, command)
                self.assertNotIn("begin", log)
                self.assertNotIn(
                    "reconcile", [e[0] for e in log if isinstance(e, tuple)]
                )

    def test_a_database_left_short_of_head_does_not(self):
        older = self.script.get_revision(self.heads[0]).down_revision
        log = self._run_env("head", db_heads=(older,))
        self.assertNotIn("begin", log)

    def test_a_command_other_than_upgrade_does_not_even_at_head(self):
        # An earlier version reconciled these whenever the destination
        # resolved to head (test_migrations_command_intent.py runs them for real).
        for command in ("downgrade", "stamp"):
            with self.subTest(command):
                log = self._run_env("head", command=command)
                self.assertNotIn("begin", log)
        # current and history pass no destination: dev raised KeyError here.
        for command in ("current", "history"):
            with self.subTest(command):
                log = self._run_env("head", opts={"fn": _alembic_fn(command)})
                self.assertNotIn("begin", log)

    def test_a_command_env_does_not_know_keeps_the_at_head_rule(self):
        # A later alembic that renames upgrade's fn (or adds a
        # command) must not skip a boot's reconcile. Only NOT_AN_UPGRADE skips.
        log = self._run_env("head", command="upgrade_to")
        self.assertIn(("reconcile", STAGING_ROLE, True), log)
        older = self.script.get_revision(self.heads[0]).down_revision
        log = self._run_env(older, db_heads=(older,), command="upgrade_to")
        self.assertNotIn("begin", log)

    def test_an_unreadable_command_falls_back_to_the_destination(self):
        # A future alembic that hands env.py another fn must not skip a boot's
        # reconcile: the destination decides.
        log = self._run_env("head", opts={"destination_rev": "head"})
        self.assertIn(("reconcile", STAGING_ROLE, True), log)
        not_alembic = {"fn": lambda rev, context: [], "destination_rev": "head"}
        log = self._run_env("head", opts=not_alembic)
        self.assertIn(("reconcile", STAGING_ROLE, True), log)
        # ...and without a destination there is nothing to decide on, so
        # nothing reconciles and nothing raises (dev raised KeyError here).
        log = self._run_env("head", opts={})
        self.assertNotIn("begin", log)


def _alembic_fn(command: str):
    """A stand-in for the inner function alembic.command.<command> hands env.py.

    Its module and qualified name are all env.py reads (env.alembic_command);
    test_migrations_command_intent.py checks them against real alembic.
    """

    def fn(rev, context):
        return []

    fn.__module__ = "alembic.command"
    fn.__qualname__ = f"{command}.<locals>.{command}"
    return fn


if __name__ == "__main__":
    unittest.main()
