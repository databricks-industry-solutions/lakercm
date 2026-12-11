"""migrations/env.py reconciles the checkpoint role's reads on an upgrade only.

Real Alembic commands drive env.py here: alembic.command, the way
the reviewer's boot (main._run_alembic_upgrade), the `alembic` CLI and
scripts/run_migrations.py run them. They go against a throwaway SQLite file.
Only two boundaries are replaced: the Lakebase connection (WorkspaceClient's
credential, and create_engine, which opens SQLite instead) and the reconcile
itself (checkpoint_reads.reconcile, which records its call). `stamp` writes
alembic_version without running a migration, so the database reaches head with
no Postgres DDL.

In an earlier version, `downgrade head`, `downgrade <head id>` and `stamp <head id>`
reconciled, and `current` and `history --indicate-current` raised
KeyError('destination_rev') in env.py once their output was printed.

Run from the repo root:
    python3 -m pytest reviewer_app/tests/test_migrations_command_intent.py
"""

from __future__ import annotations

import contextlib
import importlib.util
import io
import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest import mock

MIGRATIONS = Path(__file__).resolve().parents[1] / "migrations"
ROLE = "lakercm-checkpoint-runtime-staging"

_HAVE_ALEMBIC = importlib.util.find_spec("alembic") is not None


@unittest.skipUnless(_HAVE_ALEMBIC, "alembic not installed")
class TestOnlyAnUpgradeReconciles(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from alembic.config import Config
        from alembic.script import ScriptDirectory

        cls.env = {
            # The revision modules read the SP ids at import.
            "AGENT_SP_CLIENT_ID": "agent-sp",
            "REVIEWER_SP_CLIENT_ID": "reviewer-sp",
            "PGHOST": "ep.example.com",
            "PGUSER": "reviewer-sp",
            "CHECKPOINT_ROLE_NAME": ROLE,
        }
        with mock.patch.dict(os.environ, cls.env):
            cfg = Config()
            cfg.set_main_option("script_location", str(MIGRATIONS))
            (cls.head,) = ScriptDirectory.from_config(cfg).get_heads()

    def setUp(self):
        import sqlalchemy
        from sqlalchemy import pool

        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        url = f"sqlite:///{tmp.name}/lakebase.sqlite"
        sqlite_engine = sqlalchemy.create_engine
        self.reconciled = []
        reads = ModuleType("checkpoint_reads")
        reads.reconcile = lambda conn, role: self.reconciled.append(
            (role, conn.in_transaction())
        )
        ws = mock.Mock()
        ws.postgres.generate_database_credential.return_value = SimpleNamespace(
            token="t"
        )
        for patch in (
            mock.patch.dict(os.environ, self.env),
            mock.patch(
                "sqlalchemy.create_engine",
                side_effect=lambda *a, **k: sqlite_engine(url, poolclass=pool.NullPool),
            ),
            mock.patch("databricks.sdk.WorkspaceClient", return_value=ws),
            mock.patch.dict(sys.modules, {"checkpoint_reads": reads}),
        ):
            patch.start()
            self.addCleanup(patch.stop)

    def _config(self):
        """Built as main._run_alembic_upgrade builds it, output kept here."""
        from alembic.config import Config

        self.stdout = io.StringIO()
        cfg = Config(str(MIGRATIONS / "alembic.ini"), stdout=self.stdout)
        cfg.set_main_option("script_location", str(MIGRATIONS))
        cfg.attributes["configure_logger"] = False
        return cfg

    def _run(self, command: str, *args, **kwargs) -> tuple[int, str]:
        """alembic.command.<command>: how many reconciles, and env.py's lines."""
        from alembic import command as alembic_command

        self.reconciled.clear()
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            getattr(alembic_command, command)(self._config(), *args, **kwargs)
        return len(self.reconciled), err.getvalue()

    def _at_head(self):
        count, _ = self._run("stamp", "head")
        self.assertEqual(count, 0)

    def test_an_upgrade_at_head_reconciles_once_after_the_commit(self):
        # The reviewer's boot: main.py calls upgrade(cfg, "head") on every
        # start, at head on all but the first.
        self._at_head()
        for destination in ("head", "heads", self.head):
            with self.subTest(destination):
                count, err = self._run("upgrade", destination)
                self.assertEqual(count, 1, err)
                self.assertEqual(self.reconciled, [(ROLE, True)])
                self.assertIn("reconciling the checkpoint role's reads", err)

    def test_stamp_head_does_not_reconcile(self):
        # Green on dev too, by accident: stamp hands env.py a tuple, and
        # alembic leaves a symbol in a tuple unresolved, so dev saw "head".
        for destination, start in (
            ("head", "an empty database"),
            ("heads", "head"),
            ("base", "head"),
        ):
            with self.subTest(f"stamp {destination} from {start}"):
                count, err = self._run("stamp", destination)
                self.assertEqual(count, 0, err)

    def test_stamp_of_the_head_id_does_not_reconcile(self):
        # Red on dev: `stamp <head id>` reconciled, at head and from base
        # (writing alembic_version, running no migration).
        self._at_head()
        for start in ("head", "base"):
            if start == "base":
                self._run("stamp", "base")
            with self.subTest(f"stamp {self.head} from {start}"):
                count, err = self._run("stamp", self.head)
                self.assertEqual(count, 0, err)
                self.assertIn("alembic stamp is not an upgrade", err)

    def test_a_downgrade_at_head_does_not_reconcile(self):
        # Red on dev: the no-op `downgrade head` resolved to head and reconciled.
        self._at_head()
        for destination in ("head", self.head):
            with self.subTest(destination):
                count, err = self._run("downgrade", destination)
                self.assertEqual(count, 0, err)
                self.assertIn("alembic downgrade is not an upgrade", err)

    def test_current_and_history_neither_reconcile_nor_raise(self):
        # Red on dev: KeyError('destination_rev') from get_revision_argument.
        self._at_head()
        for label, command, kwargs in (
            ("current", "current", {}),
            ("history --indicate-current", "history", {"indicate_current": True}),
        ):
            with self.subTest(label):
                count, err = self._run(command, **kwargs)
                self.assertEqual(count, 0, err)
                self.assertNotIn("FATAL", err)
                self.assertIn(f"{self.head} (head)", self.stdout.getvalue())

    def test_the_cli_upgrade_reconciles_and_its_stamp_does_not(self):
        # `alembic upgrade head` as scripts/run_migrations.py runs it (from the
        # migrations directory, alembic.ini's `script_location = .`).
        from alembic.config import main as alembic_cli

        self._at_head()
        here = os.getcwd()
        self.addCleanup(os.chdir, here)
        os.chdir(MIGRATIONS)
        for argv, expected in ((["upgrade", "head"], 1), (["stamp", self.head], 0)):
            with self.subTest(" ".join(argv)):
                self.reconciled.clear()
                # Alembic owns the process here, so env.py would apply
                # alembic.ini's logging to this test run; keep it out.
                with (
                    mock.patch("logging.config.fileConfig"),
                    contextlib.redirect_stderr(io.StringIO()),
                    contextlib.redirect_stdout(io.StringIO()),
                ):
                    alembic_cli(argv=argv, prog="alembic")
                self.assertEqual(len(self.reconciled), expected)

    def test_the_skip_list_is_every_other_alembic_command_that_runs_env(self):
        # NOT_AN_UPGRADE names each alembic.command function that builds an
        # EnvironmentContext (so runs env.py), except upgrade. A new or renamed
        # one in a later alembic turns this red; until it's classified, env.py
        # gives it the at-head rule.
        import ast

        import alembic.command

        tree = ast.parse(Path(alembic.command.__file__).read_text())
        runs_env = {
            node.name
            for node in tree.body
            if isinstance(node, ast.FunctionDef)
            and any(
                isinstance(call, ast.Call)
                and getattr(call.func, "id", None) == "EnvironmentContext"
                for call in ast.walk(node)
            )
        }
        self.assertIn("upgrade", runs_env)
        self.assertEqual(_not_an_upgrade(), runs_env - {"upgrade"})

    def test_env_reads_each_command_by_its_name(self):
        # What env.alembic_command reads, from alembic itself: the fn each
        # command hands EnvironmentContext.
        from alembic.runtime import environment

        seen = {}
        real_init = environment.EnvironmentContext.__init__

        def spy(ctx, config, script, **kw):
            fn = kw.get("fn")
            seen[fn.__qualname__.split(".", 1)[0]] = (fn.__module__, fn.__qualname__)
            real_init(ctx, config, script, **kw)

        self._at_head()
        with mock.patch.object(environment.EnvironmentContext, "__init__", spy):
            self._run("upgrade", "head")
            self._run("downgrade", "head")
            self._run("stamp", "head")
            self._run("current")
        self.assertEqual(
            sorted(seen), ["current", "downgrade", "stamp", "upgrade"], seen
        )
        self.assertTrue(all(m == "alembic.command" for m, _ in seen.values()), seen)


def _not_an_upgrade() -> set[str]:
    """env.py's NOT_AN_UPGRADE, read from its source (importing env.py runs it)."""
    import ast

    for node in ast.parse((MIGRATIONS / "env.py").read_text()).body:
        if isinstance(node, ast.Assign) and any(
            getattr(t, "id", None) == "NOT_AN_UPGRADE" for t in node.targets
        ):
            return set(ast.literal_eval(node.value.args[0]))
    raise AssertionError("env.py has no NOT_AN_UPGRADE")


if __name__ == "__main__":
    unittest.main()
