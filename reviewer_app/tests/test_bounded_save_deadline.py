"""A bounded save's client deadlines, against real libpq and a real socket.

Run from reviewer_app/ as the working directory:
  python3 -m unittest tests.test_bounded_save_deadline

Why this exists. The /copilotkit relay saves a turn's rows through
LakeRCMDatabase.bounded_transaction. The server's statement_timeout bounds
it, but a peer that ACKs every byte and then goes quiet
never sends that error, and tcp_user_timeout counts only unacknowledged bytes.
So cursor.execute() waited with no client limit, and the worker thread and its
pooled connection were held until the peer hung up. The
pool's connections are now _DeadlineConnection: inside bounded_transaction
every wait for the server has a client deadline, and at the deadline the
waiting thread closes the connection itself.

These tests run the real pool, psycopg and libpq against _ScriptedPostgres, a
server on 127.0.0.1 that speaks enough of the protocol for one save and can go
quiet at a chosen statement. The quiet tests fail on 75937ee's code: the save
waits until the server hangs up (hold_s), well past its deadline.

An error could still leave bounded_transaction
with its connection in a transaction, and the pool's exit then sent ROLLBACK
with no client deadline. The error-path tests below withhold that ROLLBACK's
reply. Three fail on 2d1231b's code: a COMMIT answered with an error (the
worker waits for the hang-up), and an error on RELEASE or on a failed row's
ROLLBACK TO (the save sends COMMIT and reads as done). Two pass on both and
pin what stays: a COMMIT error that ends the transaction keeps its
connection, and a statement error the caller raises is rolled back under
the cleanup cap.
"""

from __future__ import annotations

import os
import sys
import time
import types
import unittest
from unittest import mock

_APP_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _APP_DIR not in sys.path:
    sys.path.insert(0, _APP_DIR)

import psycopg_pool  # noqa: E402
from psycopg import errors  # noqa: E402
from psycopg_pool.base import AttemptWithBackoff  # noqa: E402

from tests._isolation import IsolatedModules  # noqa: E402

# The server lives in tests/_scripted_postgres.py, which the query tests
# share. HOLD_S: a quiet server hangs up after it, so a client with no
# deadline waits it out.
from tests._scripted_postgres import HOLD_S, _ScriptedPostgres  # noqa: E402,F401

CHECK_TIMEOUT = 0.3  # db_pool_check_timeout_seconds here: the pre-ping's own deadline
BOUND = 0.3  # the save's deadline (TURN_PERSIST_TIMEOUT_S, scaled down)
GRACE = 0.3  # its commit grace (TURN_COMMIT_GRACE_S, scaled down)
# routes/chat.turn_save_worst_case_s()'s formula, with these values.
WORST_CASE = BOUND + max(CHECK_TIMEOUT, GRACE)
SCHEDULING = 0.3  # thread and socket latency allowed on top
ME = "reviewer@example.com"


def _install_config_stub() -> None:
    cfg = types.ModuleType("config")

    class _Settings:
        catalog = "test_catalog"
        lakercm_schema = "test_schema"
        auto_verdict_threshold = 0.92
        automated_reviewer_email = "<automated>"
        endpoint_name = "projects/p/branches/b/endpoints/e"
        db_pool_min_connections = 1
        db_pool_max_connections = 2
        db_pool_timeout_seconds = 2.0
        db_pool_check_timeout_seconds = CHECK_TIMEOUT
        db_connect_timeout_seconds = 5
        db_tcp_user_timeout_seconds = 15
        # The pool's configure sets each connection's statement_timeout
        # to it. A bounded save's SET LOCAL overrides it.
        db_query_timeout_seconds = 2.0
        db_health_timeout_seconds = 1.0

        def get_warehouse_id(self):
            return "wh-test"

    cfg.settings = _Settings()  # type: ignore[attr-defined]
    sys.modules["config"] = cfg


_ISOLATION = IsolatedModules()
lakehouse_db = None


def setUpModule():
    global lakehouse_db
    _ISOLATION.start(fresh=("config", "services.lakehouse_db"))
    _install_config_stub()
    import services.lakehouse_db as _mod

    lakehouse_db = _mod


def tearDownModule():
    _ISOLATION.stop()


class BoundedSaveAgainstRealLibpqTests(unittest.TestCase):
    def setUp(self):
        for patch in (
            mock.patch.object(lakehouse_db, "_instrument_psycopg_safely", lambda: None),
            mock.patch.object(AttemptWithBackoff, "INITIAL_DELAY", 0.05),
        ):
            patch.start()
            self.addCleanup(patch.stop)

    def _db(self, **server_kw):
        self.server = _ScriptedPostgres(**server_kw)
        self.addCleanup(self.server.close)
        patch = mock.patch.dict(os.environ, self.server.env())
        patch.start()  # for the pool's background connects too
        self.addCleanup(patch.stop)
        ws = mock.MagicMock()
        ws.postgres.generate_database_credential.return_value = types.SimpleNamespace(
            token="tok"
        )
        db = lakehouse_db.LakeRCMDatabase(workspace_client=ws)
        self.assertIsNotNone(db.pool, "pool creation failed")
        self.addCleanup(db.close)
        db.pool.wait(timeout=5)
        return db

    def _save(self, db, gate, contents=("Hello",)):
        """_insert_assistant_rows' loop: a failed row is skipped, a stopped
        save stops. Returns the row errors."""
        failures = []
        with db.bounded_transaction(gate) as tx:
            for content in contents:
                try:
                    tx.insert_conversation_message(
                        conversation_id="t-1",
                        user_email=ME,
                        document_id=None,
                        title=None,
                        role="assistant",
                        content=content,
                        trace_id="tr-1",
                    )
                except lakehouse_db.SaveAbandoned:
                    raise
                except Exception as exc:
                    failures.append(exc)
        return failures

    def _gate(self):
        return lakehouse_db.SaveGate(BOUND, commit_grace_s=GRACE)

    def assert_client_closed_its_connection(self, db):
        self.assertTrue(
            self.server.wait_until(lambda s: any(x["client_hung_up"] for x in s)),
            "the client never closed the connection",
        )
        self.assertEqual(
            db.pool.get_stats().get("returns_bad"),
            1,
            "the closed connection wasn't discarded",
        )

    def test_a_save_commits_through_the_deadline_wait_and_keeps_its_connection(self):
        db = self._db()
        self.assertEqual(self._save(db, self._gate()), [])
        statements = self.server.statements()
        self.assertEqual(statements[:2], ["BEGIN", "SAVEPOINT bounded_save"])
        self.assertTrue(
            statements[2].startswith("SELECT set_config('statement_timeout', $1")
        )
        self.assertTrue(statements[3].startswith("INSERT INTO public.conversations"))
        self.assertEqual(statements[4:], ["RELEASE SAVEPOINT bounded_save", "COMMIT"])
        self.assertNotIn("returns_bad", db.pool.get_stats())
        with db.pool.connection() as conn:
            self.assertIsInstance(conn, lakehouse_db._DeadlineConnection)
            self.assertIsNone(conn._client_deadline, "the deadline outlived the save")
            # Outside a bounded save, psycopg's own wait runs, as before.
            conn.execute("BEGIN")

    def test_a_failed_row_is_undone_alone_over_real_libpq(self):
        db = self._db(fail_inserts=1)
        failures = self._save(db, self._gate(), ("bad", "good"))
        self.assertEqual([type(f) for f in failures], [errors.CheckViolation])
        statements = self.server.statements()
        self.assertIn("ROLLBACK TO SAVEPOINT bounded_save", statements)
        self.assertEqual(sum(s.startswith("INSERT") for s in statements), 2)
        self.assertEqual(statements[-1], "COMMIT")
        self.assertNotIn("returns_bad", db.pool.get_stats())

    def test_a_peer_that_stops_answering_after_checkout_is_cut_off_by_the_client(self):
        db = self._db(silent_from="SAVEPOINT bounded_save")
        gate = self._gate()
        with self.assertRaisesRegex(lakehouse_db.SaveAbandoned, "stopped answering"):
            self._save(db, gate)
        ended = time.monotonic()
        # The statement's client deadline: the bound plus the reply slack,
        # capped at bound + grace.
        self.assertGreaterEqual(ended, gate.statement_deadline() - 0.05)
        self.assertLess(ended - (gate.deadline - BOUND), WORST_CASE + SCHEDULING)
        self.assertNotIn("COMMIT", self.server.statements())
        self.assert_client_closed_its_connection(db)

    def test_a_commit_with_no_answer_is_cut_off_at_the_grace(self):
        db = self._db(silent_from="COMMIT")
        gate = self._gate()
        with self.assertRaisesRegex(lakehouse_db.CommitUnanswered, "may still land"):
            self._save(db, gate)
        ended = time.monotonic()
        self.assertGreaterEqual(ended, gate.hard_deadline - 0.05)
        self.assertLess(ended - (gate.deadline - BOUND), WORST_CASE + SCHEDULING)
        self.assertEqual(self.server.statements()[-1], "COMMIT")
        self.assert_client_closed_its_connection(db)

    # An error that leaves bounded_transaction
    # must leave its connection idle or closed before the pool's exit, which
    # rolls back with no client deadline. Each case below withholds the
    # ROLLBACK's reply: a connection the save left in a transaction would be
    # held until the server hung up (HOLD_S).

    def assert_ended_by_the_hard_deadline(self, gate):
        ended = time.monotonic()
        self.assertLess(ended, gate.hard_deadline + SCHEDULING, "it outlived the save")
        self.assertLess(ended - (gate.deadline - BOUND), WORST_CASE + SCHEDULING)

    def test_a_commit_answered_with_an_error_is_rolled_back_under_the_cap(self):
        # The reviewer's reproduction: the COMMIT's answer is an error that
        # leaves the transaction open and failed (a cancel, say), and the
        # ROLLBACK after it gets no reply. 2d1231b's worker ran 3.005 s
        # against a 0.6 s hard bound, until the peer hung up.
        db = self._db(errors_on={"COMMIT": b"E"}, silent_from="ROLLBACK")
        gate = self._gate()
        with self.assertRaises(errors.QueryCanceled):  # a failed save
            self._save(db, gate)
        self.assert_ended_by_the_hard_deadline(gate)
        self.assertEqual(self.server.statements()[-2:], ["COMMIT", "ROLLBACK"])
        self.assert_client_closed_its_connection(db)

    def test_a_commit_error_that_ends_the_transaction_keeps_its_connection(self):
        # Postgres's own way: a COMMIT that fails ends the transaction. The
        # connection is idle, so nothing more is sent and the pool keeps it.
        db = self._db(errors_on={"COMMIT": b"I"})
        with self.assertRaises(errors.QueryCanceled):
            self._save(db, self._gate())
        self.assertEqual(self.server.statements()[-1], "COMMIT")
        self.assertNotIn("returns_bad", db.pool.get_stats())

    def test_an_error_on_release_never_commits_and_a_quiet_rollback_is_cut(self):
        # RELEASE is outside the statement's own undo, so its error left the
        # transaction failed, the caller skipped the row, and an earlier version sent
        # COMMIT anyway: Postgres answers ROLLBACK, and the save read as done.
        db = self._db(errors_on={"RELEASE": b"E"}, silent_from="ROLLBACK")
        gate = self._gate()
        with self.assertRaisesRegex(lakehouse_db.SaveFailed, "aborted"):
            self._save(db, gate)
        self.assert_ended_by_the_hard_deadline(gate)
        statements = self.server.statements()
        self.assertNotIn("COMMIT", statements)
        self.assertEqual(
            statements[-2:], ["RELEASE SAVEPOINT bounded_save", "ROLLBACK"]
        )
        self.assert_client_closed_its_connection(db)

    def test_a_failed_row_whose_undo_fails_never_commits_and_a_quiet_rollback_is_cut(
        self,
    ):
        # A statement error, then its ROLLBACK TO SAVEPOINT answers with an
        # error too, so the transaction stays failed.
        db = self._db(
            fail_inserts=1,
            errors_on={"ROLLBACK TO": b"E"},
            silent_from="ROLLBACK",
        )
        gate = self._gate()
        with self.assertRaisesRegex(lakehouse_db.SaveFailed, "aborted"):
            self._save(db, gate)
        self.assert_ended_by_the_hard_deadline(gate)
        statements = self.server.statements()
        self.assertNotIn("COMMIT", statements)
        self.assertEqual(
            statements[-2:], ["ROLLBACK TO SAVEPOINT bounded_save", "ROLLBACK"]
        )
        self.assert_client_closed_its_connection(db)

    def test_a_statement_error_that_leaves_the_save_is_rolled_back_under_the_cap(
        self,
    ):
        # A caller that doesn't skip the failed row: its error leaves the
        # save with the transaction still open (its ROLLBACK TO was answered).
        db = self._db(fail_inserts=1, silent_from="ROLLBACK")
        gate = self._gate()
        with self.assertRaises(errors.CheckViolation):
            with db.bounded_transaction(gate) as tx:
                tx.insert_conversation_message(
                    conversation_id="t-1",
                    user_email=ME,
                    document_id=None,
                    title=None,
                    role="assistant",
                    content="bad",
                    trace_id="tr-1",
                )
        self.assert_ended_by_the_hard_deadline(gate)
        statements = self.server.statements()
        self.assertNotIn("COMMIT", statements)
        self.assertEqual(statements[-1], "ROLLBACK")
        self.assert_client_closed_its_connection(db)

    def test_a_ping_with_no_answer_ends_the_checkout_within_the_worst_case(self):
        # The worst case's other term: a pre-ping that starts before the
        # deadline runs past it, up to its own deadline (_ping). No statement
        # runs after that.
        db = self._db(silent_from="")
        gate = lakehouse_db.SaveGate(0.1, commit_grace_s=GRACE)
        with self.assertRaises(psycopg_pool.PoolTimeout):
            self._save(db, gate)
        ended = time.monotonic()
        self.assertLess(ended - (gate.deadline - 0.1), 0.1 + CHECK_TIMEOUT + SCHEDULING)
        self.assertEqual(self.server.statements(), [])

    def test_the_pool_still_hands_out_deadline_connections_under_otel(self):
        # Production instruments psycopg (_instrument_psycopg_safely), which
        # wraps psycopg.Connection.connect. The pool's subclass must survive it.
        import psycopg
        from opentelemetry.instrumentation.psycopg import PsycopgInstrumentor

        # uninstrument() puts back Connection.connect bound to the base class,
        # so every later pool in this process would get plain Connections,
        # with no client_deadline (the configure step needs it). Production never
        # uninstruments. Cleanups run last in, first out: this one last.
        self.addCleanup(
            setattr,
            psycopg.Connection,
            "connect",
            psycopg.Connection.__dict__["connect"],
        )
        instrumentor = PsycopgInstrumentor()
        instrumentor.instrument(capture_parameters=False, enable_commenter=False)
        self.addCleanup(instrumentor.uninstrument)
        db = self._db()
        with db.pool.connection() as conn:
            self.assertIsInstance(conn, lakehouse_db._DeadlineConnection)
        self.assertEqual(self._save(db, self._gate()), [])
        self.assertEqual(self.server.statements()[-1], "COMMIT")


if __name__ == "__main__":
    unittest.main()
