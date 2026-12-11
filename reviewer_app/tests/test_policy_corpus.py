"""The payer-policy materializer (services/policy_corpus.py), against a fake branch.

What has to hold:
  * a fresh branch gets all 15 policies in one transaction, under the
    advisory lock, each with a real vector, the model and its hashes
  * a current branch is a no-op: nothing embedded, nothing written
  * a bad embedding (zeros, short, missing: the agent's embed_texts returns zero
    vectors on error) aborts BEFORE any write, so the previous corpus stays
  * an error mid-load rolls the whole load back
  * a branch that INHERITED the table with the parent's owner (a slot, staging):
    the GRANT fails, and the materializer reports what a writer (reviewer,
    deployer) still can't do instead of trusting the migration's one-shot grants.
    The agent's SELECT is not the materializer's: the boot reconcile owns it
    (migrations/checkpoint_reads.py, tested in test_checkpoint_reads.py)
  * boot never raises and records desired against loaded for health
  * the deploy step refuses a slot, waits for the table, and fails strict,
    including when the reviewer's boot already made the corpus current

The fake models only what the module sends: row state, roles, an owner, effective
privileges, and transactions that roll back. No Postgres needed.

Run from the repo root:
    python3 -m pytest reviewer_app/tests/test_policy_corpus.py
"""

from __future__ import annotations

import contextlib
import copy
import importlib.util
import io
import json
import re
import sys
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

# Loaded by path under its own name, so another test module's `services` stub
# can't stand in for it. Registered first: dataclasses look the module up.
_MODULE_PATH = Path(__file__).resolve().parents[1] / "services" / "policy_corpus.py"
_spec = importlib.util.spec_from_file_location("policy_corpus_under_test", _MODULE_PATH)
pc = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = pc
_spec.loader.exec_module(pc)

MIGRATION = (
    Path(__file__).resolve().parents[1]
    / "migrations"
    / "versions"
    / "20261124_000039_create_policy_chunks.py"
)

DIMS = 8
MODEL = "databricks-gte-large-en"
REVIEWER = "reviewer-sp"
DEPLOYER = "deployer-sp"
CKPT = "lakercm-checkpoint-runtime"


class InsufficientPrivilege(Exception):
    # As psycopg.errors.InsufficientPrivilege: health shows the SQLSTATE.
    sqlstate = "42501"


class FakeBranch:
    """One Lakebase branch: policy_chunks rows, roles, owner and privileges."""

    def __init__(
        self,
        *,
        table_exists=True,
        owner=REVIEWER,
        session_user=REVIEWER,
        roles=(REVIEWER, CKPT),
        write_all=(),
        read_all=(),
        schema_grant_refused=False,
    ):
        self.table_exists = table_exists
        self.schema_grant_refused = schema_grant_refused
        self.owner = owner
        self.session_user = session_user
        self.roles = set(roles)
        # Explicit ACL entries: role -> {"USAGE", "SELECT", ...}
        self.acl: dict[str, set] = {}
        # Roles holding privileges without an ACL entry (pg_read_all_data /
        # pg_write_all_data style membership, as databricks_superuser may).
        self.write_all = set(write_all)
        self.read_all = set(read_all) | set(write_all)
        self.rows: dict[str, dict] = {}
        self.statements: list[str] = []
        self.locks = 0
        self.fail_insert_after: int | None = None
        self._inserts = 0

    # -- privilege model ----------------------------------------------------
    def holds(self, role, priv) -> bool:
        if role == self.owner:
            return True
        if priv in self.acl.get(role, set()):
            return True
        if priv in ("SELECT", "USAGE") and role in self.read_all:
            return True
        return priv in ("INSERT", "UPDATE", "DELETE") and role in self.write_all

    def connect(self):
        return FakeConn(self)


class FakeCursor:
    def __init__(self, conn):
        self.conn = conn
        self.db = conn.db
        self._result = None
        self.rowcount = -1

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def fetchone(self):
        return self._result

    def execute(self, sql, params=()):
        db = self.db
        s = " ".join(sql.split())
        db.statements.append(s)
        self.rowcount = -1
        if not self.conn.autocommit and not self.conn.in_tx:
            # psycopg opens an implicit transaction on the first statement.
            self.conn.implicit_tx = True
        if s.startswith("SET statement_timeout"):
            self._result = None
        elif s.startswith("SELECT to_regclass"):
            self._result = (pc.TABLE if db.table_exists else None,)
        elif s.startswith("SELECT count(*), count(DISTINCT corpus_revision)"):
            rows = list(db.rows.values())
            revs = {r["corpus_revision"] for r in rows}
            self._result = (
                len(rows),
                len(revs),
                min(revs) if revs else None,
                None,
                sorted(r["policy_id"] for r in rows),
                sorted({r["embedding_model"] for r in rows}),
            )
        elif s.startswith("SELECT count(*) FROM pg_roles"):
            self._result = (1 if params[0] in db.roles else 0,)
        elif s.startswith("GRANT"):
            if db.schema_grant_refused and "ON SCHEMA public" in s:
                raise InsufficientPrivilege("permission denied for schema public")
            if db.session_user != db.owner:
                raise InsufficientPrivilege("must be owner of table policy_chunks")
            m = re.match(
                r"GRANT (.+?) ON (?:SCHEMA public|public\.policy_chunks) TO \"(.+)\"", s
            )
            privs, role = m.group(1), m.group(2)
            db.acl.setdefault(role, set()).update(p.strip() for p in privs.split(","))
        elif s.startswith("SELECT has_schema_privilege"):
            self._result = (db.holds(params[0], "USAGE"),)
        elif s.startswith("SELECT has_table_privilege"):
            role, _table, priv = params
            self._result = (db.holds(role, priv),)
        elif s.startswith("SELECT current_user"):
            self._result = (db.session_user,)
        elif s.startswith("SELECT pg_advisory_xact_lock"):
            assert self.conn.in_tx, "lock taken outside a transaction"
            db.locks += 1
        elif s.startswith("INSERT INTO public.policy_chunks"):
            assert self.conn.in_tx, "write outside a transaction"
            if not db.holds(db.session_user, "INSERT"):
                raise InsufficientPrivilege("permission denied for table policy_chunks")
            db._inserts += 1
            if db.fail_insert_after is not None and db._inserts > db.fail_insert_after:
                raise RuntimeError("connection lost mid-load")
            keys = (
                "policy_id payer policy_type title content citation_label "
                "related_codes embedding embedding_model content_hash corpus_revision"
            ).split()
            db.rows[params[0]] = dict(zip(keys, params))
        elif s.startswith("DELETE FROM public.policy_chunks WHERE NOT"):
            keep = set(params[0])
            gone = [k for k in db.rows if k not in keep]
            for k in gone:
                del db.rows[k]
            self.rowcount = len(gone)
        else:  # pragma: no cover - a new statement the fake must learn
            raise AssertionError(f"unexpected SQL: {s[:120]}")


class _Tx:
    def __init__(self, conn):
        self.conn = conn

    def __enter__(self):
        self.snapshot = (
            copy.deepcopy(self.conn.db.rows),
            copy.deepcopy(self.conn.db.acl),
        )
        self.conn.in_tx = True
        return self

    def __exit__(self, exc_type, exc, tb):
        self.conn.in_tx = False
        if exc_type is not None:
            self.conn.db.rows, self.conn.db.acl = self.snapshot
        return False


class FakeConn:
    """psycopg 3's shape, including its refusal to switch autocommit mid-transaction."""

    def __init__(self, db):
        self.db = db
        self._autocommit = False
        self.implicit_tx = False
        self.in_tx = False
        self.closed = False
        self.rollbacks = 0

    @property
    def autocommit(self):
        return self._autocommit

    @autocommit.setter
    def autocommit(self, value):
        if self.implicit_tx:
            raise RuntimeError("can't change 'autocommit' now: connection in INTRANS")
        self._autocommit = value

    def rollback(self):
        self.rollbacks += 1
        self.implicit_tx = False

    def cursor(self):
        return FakeCursor(self)

    def transaction(self):
        return _Tx(self)

    def close(self):
        self.closed = True


def _vec(seed: int) -> list[float]:
    return [float(seed + 1)] + [0.5] * (DIMS - 1)


class Embedder:
    def __init__(self, mode="ok"):
        self.mode = mode
        self.calls = 0

    def __call__(self, texts, *, model, dims):
        self.calls += 1
        assert model == MODEL and dims == DIMS
        if self.mode == "zeros":
            return [[0.0] * dims for _ in texts]
        if self.mode == "short":
            return [_vec(i)[: dims - 1] for i, _ in enumerate(texts)]
        if self.mode == "missing":
            return [_vec(i) for i, _ in enumerate(texts)][:-1]
        if self.mode == "nan":
            return [[float("nan")] * dims for _ in texts]
        return [_vec(i) for i, _ in enumerate(texts)]


def _materialize(db, rows=None, embed=None, **kw):
    return pc.materialize(
        db.connect(), rows=rows, model=MODEL, dims=DIMS, embed=embed or Embedder(), **kw
    )


class TestCorpusAndRevision(unittest.TestCase):
    def test_shipped_corpus_has_fifteen_unique_policies(self):
        rows = pc.load_corpus()
        self.assertEqual(len(rows), 15)
        self.assertEqual(len({r["policy_id"] for r in rows}), 15)
        for r in rows:
            self.assertEqual(set(r), set(pc.STORED_FIELDS))

    def test_revision_moves_with_content_metadata_model_and_dims(self):
        rows = pc.load_corpus()
        base = pc.corpus_revision(rows, MODEL, 1024)
        edited = copy.deepcopy(rows)
        edited[3]["title"] += " (rev)"
        self.assertNotEqual(pc.corpus_revision(edited, MODEL, 1024), base)
        self.assertNotEqual(pc.corpus_revision(rows, "other-model", 1024), base)
        self.assertNotEqual(pc.corpus_revision(rows, MODEL, 768), base)
        self.assertEqual(pc.corpus_revision(list(reversed(rows)), MODEL, 1024), base)

    def test_lock_key_is_a_signed_bigint(self):
        self.assertTrue(-(2**63) <= pc.LOCK_KEY < 2**63)


class TestLoad(unittest.TestCase):
    def test_fresh_branch_gets_every_policy_in_one_locked_transaction(self):
        db = FakeBranch()
        result = _materialize(db)
        self.assertEqual(result.status, "loaded")
        self.assertTrue(result.ok)
        self.assertEqual(len(db.rows), 15)
        self.assertEqual(db.locks, 1)
        rows = pc.load_corpus()
        revision = pc.corpus_revision(rows, MODEL, DIMS)
        self.assertEqual(result.loaded_revision, revision)
        by_id = {r["policy_id"]: r for r in rows}
        for pid, stored in db.rows.items():
            self.assertEqual(stored["embedding_model"], MODEL)
            self.assertEqual(stored["corpus_revision"], revision)
            self.assertEqual(stored["content_hash"], pc.row_hash(by_id[pid]))
            self.assertEqual(stored["content"], by_id[pid]["content"])
            self.assertTrue(stored["embedding"].startswith("["))

    def test_raw_content_is_what_gets_embedded(self):
        seen = []

        def embed(texts, *, model, dims):
            seen.extend(texts)
            return [_vec(i) for i, _ in enumerate(texts)]

        _materialize(FakeBranch(), embed=embed)
        self.assertEqual(seen, [r["content"] for r in pc.load_corpus()])

    def test_current_branch_is_a_no_op(self):
        db = FakeBranch()
        _materialize(db)
        db.statements.clear()
        embed = Embedder()
        result = _materialize(db, embed=embed)
        self.assertEqual(result.status, "current")
        self.assertEqual(embed.calls, 0)
        self.assertFalse(any(s.startswith(("INSERT", "DELETE")) for s in db.statements))
        self.assertEqual(db.locks, 1)

    def test_a_metadata_edit_reloads_and_a_dropped_policy_is_deleted(self):
        db = FakeBranch()
        _materialize(db)
        rows = pc.load_corpus()
        rows[0]["citation_label"] += " [rev 2]"
        dropped = rows.pop()["policy_id"]
        result = _materialize(db, rows=rows)
        self.assertEqual(result.status, "loaded")
        self.assertEqual(result.rows_deleted, 1)
        self.assertNotIn(dropped, db.rows)
        self.assertTrue(
            db.rows[rows[0]["policy_id"]]["citation_label"].endswith("[rev 2]")
        )

    def test_mixed_revisions_are_not_current(self):
        db = FakeBranch()
        _materialize(db)
        first = next(iter(db.rows))
        db.rows[first]["corpus_revision"] = "0" * 64
        self.assertEqual(_materialize(db).status, "loaded")


class TestNeverStoreABadVector(unittest.TestCase):
    def _assert_rejected(self, mode):
        db = FakeBranch()
        _materialize(db)
        before = copy.deepcopy(db.rows)
        rows = pc.load_corpus()
        rows[0]["content"] += " Amended."
        db.statements.clear()
        with self.assertRaises(pc.EmbeddingUnavailable):
            _materialize(db, rows=rows, embed=Embedder(mode))
        self.assertEqual(db.rows, before, "the previous corpus must stay")
        self.assertFalse(any(s.startswith("INSERT") for s in db.statements))

    def test_zero_vectors_abort_before_any_write(self):
        self._assert_rejected("zeros")

    def test_short_vectors_abort(self):
        self._assert_rejected("short")

    def test_a_missing_vector_aborts(self):
        self._assert_rejected("missing")

    def test_non_finite_vectors_abort(self):
        self._assert_rejected("nan")

    def test_embed_strict_raises_instead_of_zero_padding(self):
        class Client:
            def __init__(self, data=None, exc=None):
                self.serving_endpoints = SimpleNamespace(query=self.query)
                self.data, self.exc = data, exc

            def query(self, name, input):
                if self.exc:
                    raise self.exc
                return SimpleNamespace(data=self.data)

        with self.assertRaises(pc.EmbeddingUnavailable):
            pc.embed_strict(
                ["a"], model=MODEL, dims=DIMS, client=Client(exc=TimeoutError())
            )
        with self.assertRaises(pc.EmbeddingUnavailable):
            pc.embed_strict(["a", "b"], model=MODEL, dims=DIMS, client=Client(data=[]))
        # Items come back out of order: the index decides.
        data = [
            SimpleNamespace(index=1, embedding=_vec(1)),
            {"index": 0, "embedding": _vec(0)},
        ]
        out = pc.embed_strict(
            ["a", "b"], model=MODEL, dims=DIMS, client=Client(data=data)
        )
        self.assertEqual(out, [_vec(0), _vec(1)])

    def test_an_error_mid_load_rolls_the_whole_load_back(self):
        db = FakeBranch()
        _materialize(db)
        before = copy.deepcopy(db.rows)
        rows = pc.load_corpus()
        for r in rows:
            r["title"] += " v2"
        db.fail_insert_after = db._inserts + 3
        with self.assertRaises(RuntimeError):
            _materialize(db, rows=rows)
        self.assertEqual(db.rows, before)


class TestInheritedBranches(unittest.TestCase):
    """A child branch keeps the parent's owner and ACL, and never reruns 000039."""

    def test_staging_with_the_prod_owner_reports_the_writer_it_cannot_grant(self):
        # Staging inherited policy_chunks owned by prod's reviewer. Staging's
        # reviewer can write through its superuser standing, but can't GRANT, and
        # the deployer holds nothing on the table.
        db = FakeBranch(
            owner="prod-reviewer",
            session_user="staging-reviewer",
            roles=("prod-reviewer", "staging-reviewer", DEPLOYER),
            write_all=("staging-reviewer",),
        )
        grants = [
            pc.RoleGrant("reviewer", "staging-reviewer", pc.WRITE_PRIVS),
            pc.RoleGrant("deployer", DEPLOYER, pc.WRITE_PRIVS, required=False),
        ]
        result = _materialize(db, grants=grants)
        self.assertEqual(result.status, "loaded")
        self.assertFalse(result.ok)
        [missing] = result.grants_missing
        self.assertEqual(missing["role"], DEPLOYER)
        self.assertEqual(missing["reason"], "grant failed")
        self.assertIn("INSERT", missing["lacking"])
        # The object, the class and the SQLSTATE; Postgres's message stays in
        # the log.
        self.assertEqual(
            missing["grant_error"],
            "GRANT on schema public refused: InsufficientPrivilege, SQLSTATE 42501; "
            "GRANT on table public.policy_chunks refused: InsufficientPrivilege, "
            "SQLSTATE 42501; see the logs",
        )
        self.assertNotIn("must be owner", missing["grant_error"])

    def test_slot_whose_roles_hold_privileges_without_a_grant_is_ok(self):
        db = FakeBranch(
            owner="dev-reviewer",
            session_user="pv2-reviewer",
            roles=("dev-reviewer", "pv2-reviewer"),
            write_all=("pv2-reviewer",),
        )
        grants = [pc.RoleGrant("reviewer", "pv2-reviewer", pc.WRITE_PRIVS)]
        result = _materialize(db, grants=grants)
        self.assertTrue(result.ok, result.grants_missing)

    def test_an_absent_role_is_a_gap_only_when_required(self):
        db = FakeBranch(
            owner="prod-reviewer",
            session_user="staging-reviewer",
            roles=("prod-reviewer", "staging-reviewer"),
            write_all=("staging-reviewer",),
        )
        grants = [
            pc.RoleGrant("reviewer", "staging-reviewer-renamed", pc.WRITE_PRIVS),
            pc.RoleGrant("deployer", DEPLOYER, pc.WRITE_PRIVS, required=False),
        ]
        result = _materialize(db, grants=grants)
        self.assertEqual(
            [(m["label"], m["reason"]) for m in result.grants_missing],
            [("reviewer", "role absent on this branch")],
        )

    def test_owner_branch_grants_and_verifies(self):
        db = FakeBranch(roles=(REVIEWER, DEPLOYER, CKPT))
        result = _materialize(
            db,
            grants=pc.grant_roles_from_env(
                {"REVIEWER_SP_CLIENT_ID": REVIEWER, "DEPLOYER_SP_CLIENT_ID": DEPLOYER}
            ),
        )
        self.assertTrue(result.ok, result.grants_missing)
        self.assertEqual(db.acl[DEPLOYER], {"USAGE", *pc.WRITE_PRIVS})

    def test_the_agents_select_is_not_the_materializers(self):
        # One owner per grant. CHECKPOINT_ROLE_NAME's SELECT on policy_chunks
        # is the boot reconcile's (migrations/checkpoint_reads.py), so the
        # materializer neither grants it nor reports it.
        env = {
            "REVIEWER_SP_CLIENT_ID": REVIEWER,
            "DEPLOYER_SP_CLIENT_ID": DEPLOYER,
            "CHECKPOINT_ROLE_NAME": CKPT,
        }
        grants = pc.grant_roles_from_env(env)
        self.assertEqual([g.label for g in grants], ["reviewer", "deployer"])
        self.assertNotIn(CKPT, [g.role for g in grants])
        db = FakeBranch(roles=(REVIEWER, DEPLOYER, CKPT))
        result = _materialize(db, grants=grants)
        self.assertTrue(result.ok, result.grants_missing)
        self.assertNotIn(CKPT, db.acl)
        self.assertFalse([s for s in db.statements if CKPT in s])

    def test_a_refused_schema_grant_does_not_undo_the_table_grant(self):
        db = FakeBranch(schema_grant_refused=True, roles=(REVIEWER, DEPLOYER))
        result = _materialize(
            db, grants=[pc.RoleGrant("deployer", DEPLOYER, pc.WRITE_PRIVS)]
        )
        self.assertIn("INSERT", db.acl[DEPLOYER])
        [missing] = result.grants_missing
        self.assertEqual(missing["lacking"], ["USAGE ON SCHEMA public"])
        self.assertIn("schema public", missing["grant_error"])
        self.assertNotIn("permission denied", missing["grant_error"])

    def test_an_unconfigured_reviewer_is_reported_and_the_deployer_is_optional(self):
        result = _materialize(FakeBranch(), grants=pc.grant_roles_from_env({}))
        self.assertEqual(
            [(m["label"], m["reason"]) for m in result.grants_missing],
            [("reviewer", "role not configured")],
        )
        grants = pc.grant_roles_from_env({"REVIEWER_SP_CLIENT_ID": REVIEWER})
        self.assertEqual(_materialize(FakeBranch(), grants=grants).grants_missing, [])

    def test_the_migration_never_alters_an_existing_table(self):
        text = MIGRATION.read_text(encoding="utf-8")
        self.assertIn("CREATE TABLE IF NOT EXISTS public.policy_chunks", text)
        self.assertNotRegex(text, r"(?i)\bALTER\s+TABLE\b")
        upgrade = text.split("def upgrade():", 1)[1].split("def downgrade():", 1)[0]
        self.assertNotIn("DROP TABLE", upgrade)
        self.assertNotRegex(text, r"(?i)USING\s+hnsw")


class TestBootRecordsHealth(unittest.TestCase):
    def setUp(self):
        with pc._STATUS_LOCK:
            pc._STATUS.clear()
            pc._STATUS["status"] = "not_run"

    def test_boot_load_reports_ok(self):
        db = FakeBranch()
        s = pc.run_at_boot(
            conn_factory=db.connect,
            grants=[pc.RoleGrant("reviewer", REVIEWER, pc.WRITE_PRIVS)],
            model=MODEL,
            dims=DIMS,
            embed=Embedder(),
        )
        self.assertEqual(s["state"], "ok")
        self.assertEqual(s["desired_revision"], s["loaded_revision"])
        self.assertIsNotNone(s["last_success_at"])

    def test_boot_never_raises_and_keeps_desired_against_loaded(self):
        db = FakeBranch()
        _materialize(db)
        old = next(iter(db.rows.values()))["corpus_revision"]
        rows = pc.load_corpus()
        rows[0]["content"] += " Amended."
        s = pc.run_at_boot(
            conn_factory=db.connect,
            grants=[],
            rows=rows,
            model=MODEL,
            dims=DIMS,
            embed=Embedder("zeros"),
        )
        self.assertEqual(s["state"], "degraded")
        self.assertEqual(s["error_class"], "embedding_unavailable")
        self.assertEqual(s["loaded_revision"], old)
        self.assertNotEqual(s["desired_revision"], old)
        self.assertEqual(s["loaded_rows"], 15)
        self.assertIsNotNone(s["last_error_at"])

    def test_a_connection_failure_is_recorded_with_the_desired_revision(self):
        def broken():
            raise OSError("could not connect to server")

        s = pc.run_at_boot(conn_factory=broken, grants=[], embed=Embedder())
        self.assertEqual(s["state"], "degraded")
        self.assertEqual(s["error_class"], "lakebase_error")
        self.assertEqual(len(s["desired_revision"]), 64)

    def test_a_missing_table_is_named(self):
        s = pc.run_at_boot(
            conn_factory=FakeBranch(table_exists=False).connect,
            grants=[],
            embed=Embedder(),
        )
        self.assertEqual(s["error_class"], "table_missing")

    def test_a_slow_load_leaves_boot_pending_then_finishes(self):
        db = FakeBranch()

        def slow(texts, *, model, dims):
            time.sleep(0.3)
            return [_vec(i) for i, _ in enumerate(texts)]

        s = pc.run_at_boot(
            conn_factory=db.connect,
            grants=[],
            model=MODEL,
            dims=DIMS,
            embed=slow,
            timeout_s=0.01,
        )
        self.assertEqual(s["state"], "pending")
        deadline = time.monotonic() + 5
        while pc.status()["state"] == "pending" and time.monotonic() < deadline:
            time.sleep(0.02)
        self.assertEqual(pc.status()["state"], "ok")


class TestDeployStep(unittest.TestCase):
    ENDPOINT = "projects/lakercm/branches/production/endpoints/primary"

    def _args(self, **kw):
        base = dict(
            endpoint=self.ENDPOINT,
            host="h",
            user="",
            wait_seconds=0.0,
            strict=True,
        )
        base.update(kw)
        return SimpleNamespace(**base)

    def test_refuses_a_slot_branch(self):
        self.assertTrue(
            pc.is_slot_endpoint("projects/lakercm/branches/pv2/endpoints/primary")
        )
        self.assertFalse(pc.is_slot_endpoint(self.ENDPOINT))
        self.assertFalse(
            pc.is_slot_endpoint("projects/lakercm/branches/staging/endpoints/primary")
        )
        code = pc.main(
            [
                "--endpoint",
                "projects/lakercm/branches/pv2/endpoints/primary",
                "--strict",
            ],
            conn_factory=lambda: self.fail("must not connect"),
        )
        self.assertEqual(code, 2)

    def test_fails_strict_when_the_deployer_cannot_write(self):
        db = FakeBranch(owner=REVIEWER, session_user="deployer-sp")
        result = pc.run_deploy_step(self._args(), conn_factory=db.connect)
        self.assertEqual(result.error_class, "privilege_missing")
        self.assertFalse(result.ok)

    def test_strict_checks_the_deployer_even_when_the_corpus_is_current(self):
        # The step runs after start_apps, so the reviewer's boot has usually
        # loaded the corpus already and the step takes the "current" no-op. The
        # deployer's privilege check (verify_self) has to run before that return,
        # or a deployer that can't write the table passes --strict unseen. The
        # test above uses an empty table, so it never reaches this path.
        db = FakeBranch(owner=REVIEWER, session_user=REVIEWER)
        embedded = []

        def embed(texts, *, model, dims):
            embedded.append(len(texts))
            return [[1.0] * dims for _ in texts]

        # The boot load, as the reviewer (the owner), at the module's model and
        # dims: the ones the deploy step uses, so it finds the revision current.
        boot = pc.materialize(db.connect(), embed=embed)
        self.assertEqual(boot.status, "loaded", boot.error)
        self.assertEqual(len(db.rows), 15)
        loaded = copy.deepcopy(db.rows)

        def step():
            db.session_user = DEPLOYER
            db.statements.clear()
            embedded.clear()
            out = io.StringIO()
            with mock.patch.object(pc, "embed_strict", embed):
                with contextlib.redirect_stdout(out):
                    code = pc.main(
                        [
                            "--endpoint",
                            self.ENDPOINT,
                            "--wait-seconds",
                            "0",
                            "--strict",
                        ],
                        conn_factory=db.connect,
                    )
            return code, json.loads(out.getvalue())

        def writes():
            return [
                s
                for s in db.statements
                if s.startswith(("INSERT", "UPDATE", "DELETE", "GRANT"))
            ]

        def privilege_checks():
            return [
                s
                for s in db.statements
                if s.startswith(
                    ("SELECT has_schema_privilege", "SELECT has_table_privilege")
                )
            ]

        # A deployer that holds nothing on the table: the corpus is current,
        # and --strict still fails on the privilege check.
        code, result = step()
        self.assertEqual(code, 1, result)
        self.assertEqual(result["status"], "failed")
        self.assertEqual(result["error_class"], "privilege_missing")
        self.assertIn(DEPLOYER, result["error"])
        self.assertEqual(result["loaded_revision"], result["desired_revision"])
        self.assertTrue(privilege_checks())
        self.assertEqual(writes(), [])
        self.assertEqual(embedded, [])
        self.assertEqual(db.rows, loaded)

        # Granted USAGE and write: the same step checks the deployer, then takes
        # the "current" no-op and passes, still writing nothing.
        db.acl[DEPLOYER] = {"USAGE", *pc.WRITE_PRIVS}
        code, result = step()
        self.assertEqual(code, 0, result)
        self.assertEqual(result["status"], "current")
        self.assertIsNone(result["error_class"])
        self.assertEqual(result["grants_missing"], [])
        self.assertEqual(len(privilege_checks()), 1 + len(pc.WRITE_PRIVS))
        self.assertEqual(writes(), [])
        self.assertEqual(embedded, [])
        self.assertEqual(db.rows, loaded)

    def test_the_wait_probe_leaves_no_transaction_in_the_way(self):
        # wait_for_table's SELECT opens psycopg's implicit transaction on a
        # non-autocommit connection; materialize must roll it back before it
        # switches to autocommit, or psycopg raises.
        db = FakeBranch(owner="deployer-sp", session_user="deployer-sp")
        orig = pc.embed_strict
        pc.embed_strict = lambda texts, *, model, dims: [[1.0] * dims for _ in texts]
        try:
            result = pc.run_deploy_step(self._args(), conn_factory=db.connect)
        finally:
            pc.embed_strict = orig
        self.assertEqual(result.status, "loaded", result.error)

    def test_waits_for_the_table_then_fails_when_it_never_appears(self):
        db = FakeBranch(table_exists=False)
        result = pc.run_deploy_step(self._args(), conn_factory=db.connect)
        self.assertEqual(result.error_class, "table_missing")

    def test_it_grants_nothing_and_takes_no_reader_role(self):
        # The seed step runs as the deployer with --strict + verify_self.
        # The agent's SELECT is the reviewer boot's reconcile, so the step has no
        # --reader-role and never names the checkpoint role.
        with mock.patch("sys.stderr"), self.assertRaises(SystemExit) as ctx:
            pc.main(["--endpoint", self.ENDPOINT, "--reader-role", CKPT, "--strict"])
        self.assertEqual(ctx.exception.code, 2)
        db = FakeBranch(
            owner=DEPLOYER, session_user=DEPLOYER, roles=(DEPLOYER, REVIEWER, CKPT)
        )

        def embed(texts, *, model, dims):
            return [[1.0] * dims for _ in texts]

        with mock.patch.object(pc, "embed_strict", embed):
            result = pc.run_deploy_step(self._args(), conn_factory=db.connect)
        self.assertTrue(result.ok, result.error)
        self.assertEqual(result.status, "loaded")
        self.assertEqual(result.grants_missing, [])
        self.assertFalse([s for s in db.statements if s.startswith("GRANT")])
        self.assertFalse([s for s in db.statements if CKPT in s])


if __name__ == "__main__":
    unittest.main()
