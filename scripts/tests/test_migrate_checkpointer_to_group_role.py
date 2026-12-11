"""scripts/migrate_checkpointer_to_group_role.py never drops a table.

It used to: when ALTER TABLE ... OWNER TO the group role failed, it fell back
to DROP TABLE CASCADE on the checkpoint_* and store_* tables, so a grant
problem at deploy time erased every conversation's history. Now an ownership
failure rolls the one transaction back, names the table, its owner and the
role it should have, and exits non-zero.

The tests run the script against a fake Postgres connection that records every
statement it is sent and models a transaction (changes land on COMMIT, vanish
on ROLLBACK, and an error aborts the transaction until ROLLBACK), so they check
the SQL that is actually executed, not the source text.

Run from the repo root:
    pytest scripts/tests/test_migrate_checkpointer_to_group_role.py
"""

from __future__ import annotations

import contextlib
import importlib.util
import io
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

ROLE = "lakercm-checkpoint-runtime"
OLD_SP = "11111111-aaaa-bbbb-cccc-222222222222"

_ALTER = re.compile(
    r'ALTER TABLE "public"\."(?P<table>[^"]+)" OWNER TO "(?P<role>(?:[^"]|"")+)"'
)


class FakePostgres:
    """Owners of public.* tables, with one transaction's pending changes."""

    def __init__(self, owners: dict[str, str], fail_alter_on=(), error=None):
        self.owners = dict(owners)  # committed state
        self.pending: dict[str, str] = {}
        self.fail_alter_on = set(fail_alter_on)
        self.error = error
        self.aborted = False
        self.executed: list[str] = []
        self.commits = 0
        self.rollbacks = 0

    # -- psycopg.Connection surface ------------------------------------------
    def cursor(self):
        return FakeCursor(self)

    def commit(self):
        if self.aborted:  # psycopg: COMMIT on a failed transaction rolls back
            self.rollback()
            return
        self.commits += 1
        self.owners.update(self.pending)
        self.pending.clear()

    def rollback(self):
        self.rollbacks += 1
        self.pending.clear()
        self.aborted = False

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        if exc_type is None:
            self.commit()
        else:
            self.rollback()
        return False

    # -- statement execution --------------------------------------------------
    def execute(self, query: str, params=None):
        import psycopg

        if hasattr(query, "as_string"):  # psycopg.sql.Composed: the text sent
            query = query.as_string(None)
        sql = " ".join(str(query).split())
        self.executed.append(sql)
        if self.aborted:
            raise psycopg.errors.InFailedSqlTransaction(
                "current transaction is aborted"
            )
        if "FROM pg_class" in sql:
            (table,) = params
            owner = self.pending.get(table, self.owners.get(table))
            return [(owner,)] if owner is not None else []
        m = _ALTER.fullmatch(sql)
        if m:
            table = m.group("table")
            if table in self.fail_alter_on:
                self.aborted = True
                raise self.error or psycopg.errors.InsufficientPrivilege(
                    f"must be owner of table {table}"
                )
            self.pending[table] = m.group("role").replace('""', '"')
            return []
        raise AssertionError(f"unexpected SQL sent to Postgres: {sql}")


class FakeCursor:
    def __init__(self, db: FakePostgres):
        self.db = db
        self._rows: list = []

    def execute(self, query, params=None):
        self._rows = self.db.execute(query, params)

    def fetchone(self):
        return self._rows[0] if self._rows else None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def _import_script():
    sys.modules.pop("migrate_checkpointer_to_group_role", None)
    import migrate_checkpointer_to_group_role

    return migrate_checkpointer_to_group_role


def _all_owned_by(owner: str, mod) -> dict[str, str]:
    return {t: owner for t in mod.ALL_TABLES}


@unittest.skipUnless(_HAVE_DEPS, "psycopg / databricks-sdk not installed")
class TestMigrateNeverDrops(unittest.TestCase):
    def setUp(self):
        self.mod = _import_script()

    def _assert_no_drop(self, db: FakePostgres):
        for sql in db.executed:
            self.assertNotRegex(sql.upper(), r"\bDROP\b", sql)
            self.assertNotRegex(sql.upper(), r"\bTRUNCATE\b|\bDELETE\b", sql)

    def test_an_ownership_failure_rolls_back_and_keeps_every_table(self):
        before = _all_owned_by(OLD_SP, self.mod)
        db = FakePostgres(before, fail_alter_on={"checkpoint_blobs"})

        with self.assertRaises(self.mod.OwnershipError) as caught:
            with contextlib.redirect_stdout(io.StringIO()):
                self.mod.migrate(db, ROLE)

        self._assert_no_drop(db)
        err = caught.exception
        self.assertEqual(
            (err.table, err.owner, err.role), ("checkpoint_blobs", OLD_SP, ROLE)
        )
        # The two tables handed over before the failure are rolled back too:
        # every table still exists, under its original owner.
        self.assertEqual(db.owners, before)
        self.assertEqual(db.commits, 0)
        self.assertGreaterEqual(db.rollbacks, 1)
        # It stops at the failure: nothing after checkpoint_blobs is touched.
        touched = [m.group("table") for s in db.executed if (m := _ALTER.match(s))]
        self.assertEqual(
            touched, ["checkpoint_migrations", "checkpoints", "checkpoint_blobs"]
        )

    def test_any_database_error_on_alter_is_the_same_stop(self):
        import psycopg

        db = FakePostgres(
            _all_owned_by(OLD_SP, self.mod),
            fail_alter_on={"store"},
            error=psycopg.errors.FeatureNotSupported("cannot change owner"),
        )
        with self.assertRaises(self.mod.OwnershipError):
            with contextlib.redirect_stdout(io.StringIO()):
                self.mod.migrate(db, ROLE)
        self._assert_no_drop(db)
        self.assertEqual(db.owners, _all_owned_by(OLD_SP, self.mod))

    def test_success_hands_every_table_over_in_one_commit(self):
        db = FakePostgres(_all_owned_by(OLD_SP, self.mod))
        with contextlib.redirect_stdout(io.StringIO()):
            moved = self.mod.migrate(db, ROLE)
        self._assert_no_drop(db)
        self.assertEqual(moved, list(self.mod.ALL_TABLES))
        self.assertEqual(db.owners, _all_owned_by(ROLE, self.mod))
        self.assertEqual(db.commits, 1)
        self.assertIn(
            'ALTER TABLE "public"."checkpoints" OWNER TO "lakercm-checkpoint-runtime"',
            db.executed,
        )

    def test_missing_and_already_owned_tables_are_left_alone(self):
        owners = {"checkpoints": ROLE, "checkpoint_writes": OLD_SP}
        db = FakePostgres(owners)
        with contextlib.redirect_stdout(io.StringIO()):
            moved = self.mod.migrate(db, ROLE)
        self.assertEqual(moved, ["checkpoint_writes"])
        alters = [s for s in db.executed if s.startswith("ALTER")]
        self.assertEqual(len(alters), 1)
        self.assertEqual(db.owners, {"checkpoints": ROLE, "checkpoint_writes": ROLE})

    def test_a_role_name_with_a_quote_is_escaped(self):
        db = FakePostgres({"checkpoints": OLD_SP})
        with contextlib.redirect_stdout(io.StringIO()):
            self.mod.migrate(db, 'odd"role', tables=("checkpoints",))
        self.assertIn(
            'ALTER TABLE "public"."checkpoints" OWNER TO "odd""role"', db.executed
        )
        self.assertEqual(db.owners, {"checkpoints": 'odd"role'})

    # -- main(): the exit status and the message the deploy log shows ----------
    def _run_main(self, db: FakePostgres):
        w = SimpleNamespace(
            current_user=SimpleNamespace(
                me=lambda: SimpleNamespace(user_name="deployer@example.com")
            ),
            postgres=SimpleNamespace(
                generate_database_credential=lambda endpoint: SimpleNamespace(
                    token="not-a-real-token"
                )
            ),
        )
        out, err = io.StringIO(), io.StringIO()
        with (
            mock.patch.dict(
                "os.environ",
                {
                    "CHECKPOINT_ROLE_NAME": ROLE,
                    "BUNDLE_VAR_lakebase_pg_host": "pg.example.invalid",
                },
            ),
            mock.patch.object(self.mod, "WorkspaceClient", return_value=w),
            mock.patch.object(self.mod.psycopg, "connect", return_value=db) as connect,
            mock.patch.object(sys, "argv", ["migrate", "--branch", "dev"]),
            contextlib.redirect_stdout(out),
            contextlib.redirect_stderr(err),
        ):
            code = self.mod.main()
        return code, out.getvalue(), err.getvalue(), connect

    def test_main_exits_non_zero_and_names_the_table_owner_and_role(self):
        db = FakePostgres(
            _all_owned_by(OLD_SP, self.mod), fail_alter_on={"checkpoints"}
        )
        code, _out, err, connect = self._run_main(db)

        self.assertEqual(code, 1)
        self._assert_no_drop(db)
        self.assertEqual(db.owners, _all_owned_by(OLD_SP, self.mod))
        self.assertIn("public.checkpoints", err)
        self.assertIn(OLD_SP, err)
        self.assertIn(ROLE, err)
        self.assertIn("SQLSTATE 42501", err)
        self.assertIn("no table or row was dropped", err)
        self.assertIn(
            'ALTER TABLE "public"."checkpoints" OWNER TO "lakercm-checkpoint-runtime";',
            err,
        )
        # One transaction, not autocommit: the ALTERs land together or not at all.
        self.assertIs(connect.call_args.kwargs["autocommit"], False)
        self.assertNotIn("not-a-real-token", err)

    def test_main_exits_zero_when_every_table_moves(self):
        db = FakePostgres(_all_owned_by(OLD_SP, self.mod))
        code, out, err, _connect = self._run_main(db)
        self.assertEqual(code, 0)
        self.assertEqual(err, "")
        self._assert_no_drop(db)
        self.assertEqual(db.owners, _all_owned_by(ROLE, self.mod))
        self.assertIn("Done.", out)


if __name__ == "__main__":
    unittest.main()
