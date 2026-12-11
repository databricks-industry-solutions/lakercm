"""Client deadlines on the generic query path, over real libpq.

Run from reviewer_app/ as the working directory:
  python3 -m unittest tests.test_query_deadline

Why this exists. The relay's turn save is bounded (bounded_transaction).
Every other reviewer query goes through LakeRCMDatabase._execute_query,
which had no client deadline and no statement_timeout, and committed at the
pool's exit, which has none either. A peer that ACKs every byte and then goes
quiet held the call until it hung up, and 37 route handlers make that call on
the event loop. Now _execute_query runs inside a QueryDeadline
from checkout: everything after it (the COMMIT included) gives up at the
bound B plus the reply slack, a ROLLBACK after an error at the cleanup cap,
and each pooled connection's session statement_timeout is B (the pool's
configure). The request path's pool wait stays db_pool_timeout_seconds, for a
scale-to-zero wake; health_check and the monitor wait their own bounds
.

These tests run the real pool, psycopg and libpq against _ScriptedPostgres
(tests/_scripted_postgres.py). The quiet and slow cases fail on 2ee0922's
code: the call waits until the server hangs up (HOLD_S) or the statement ends
on its own. The pins pass on both.
"""

from __future__ import annotations

import os
import sys
import threading
import time
import types
import unittest
from unittest import mock

_APP_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _APP_DIR not in sys.path:
    sys.path.insert(0, _APP_DIR)

import psycopg_pool  # noqa: E402
from psycopg import errors  # noqa: E402
from psycopg.pq import TransactionStatus  # noqa: E402
from psycopg_pool.base import AttemptWithBackoff  # noqa: E402

from tests._isolation import IsolatedModules  # noqa: E402
from tests._scripted_postgres import HOLD_S, _ScriptedPostgres  # noqa: E402

CHECK_TIMEOUT = 0.3  # db_pool_check_timeout_seconds here
BOUND = 0.6  # db_query_timeout_seconds here: B (5 s in production)
HEALTH_BOUND = 0.2  # db_health_timeout_seconds here (2 s in production)
POOL_TIMEOUT = 2.0  # db_pool_timeout_seconds here (30 s in production)
SLACK = 0.5  # QUERY_REPLY_SLACK_S
CLEANUP = 1.0  # QUERY_CLEANUP_S
SCHEDULING = 0.3  # thread and socket latency allowed on top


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
        db_pool_timeout_seconds = POOL_TIMEOUT
        db_pool_check_timeout_seconds = CHECK_TIMEOUT
        db_connect_timeout_seconds = 5
        db_tcp_user_timeout_seconds = 15
        db_query_timeout_seconds = BOUND
        db_health_timeout_seconds = HEALTH_BOUND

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


class QueryDeadlineAgainstRealLibpqTests(unittest.TestCase):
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
        self.ws = mock.MagicMock()
        self.ws.postgres.generate_database_credential.return_value = (
            types.SimpleNamespace(token="tok")
        )
        db = lakehouse_db.LakeRCMDatabase(workspace_client=self.ws)
        self.assertIsNotNone(db.pool, "pool creation failed")
        self.addCleanup(db.close)
        db.pool.wait(timeout=5)
        return db

    def assert_client_closed_its_connection(self, db, bad=1):
        self.assertTrue(
            self.server.wait_until(lambda s: any(x["client_hung_up"] for x in s)),
            "the client never closed the connection",
        )
        self.assertEqual(
            db.pool.get_stats().get("returns_bad"),
            bad,
            "the closed connection wasn't discarded",
        )

    # An earlier version failed here: each waits until the server hangs up
    # (HOLD_S) or the statement ends on its own.

    def test_a_quiet_peer_is_cut_off_at_the_bound_and_not_retried(self):
        db = self._db(silent_from="SELECT 1")
        pool = db.pool
        t0 = time.monotonic()
        with self.assertRaises(lakehouse_db.ClientDeadlineExceeded):
            db._execute_query("SELECT 1")
        elapsed = time.monotonic() - t0
        self.assertGreaterEqual(elapsed, BOUND + SLACK - 0.05)
        self.assertLess(elapsed, BOUND + SLACK + SCHEDULING)
        self.assertLess(elapsed, HOLD_S)
        self.assert_client_closed_its_connection(db)
        # No auth retry: one attempt, and the same pool (a retry rebuilds it).
        self.assertEqual(self.server.statements(), ["BEGIN", "SELECT 1"])
        self.assertIs(db.pool, pool)

    def test_a_query_error_then_a_quiet_rollback_ends_by_the_cleanup_cap(self):
        # The pattern on this path: the error leaves the transaction failed,
        # and the ROLLBACK gets no answer. 2ee0922's pool exit sent it with no
        # client deadline.
        db = self._db(
            fail_once={"SELECT 1": ("22012", "division by zero")},
            silent_from="ROLLBACK",
        )
        t0 = time.monotonic()
        with self.assertRaises(errors.DivisionByZero):  # raised as it was
            db._execute_query("SELECT 1")
        elapsed = time.monotonic() - t0
        self.assertLess(elapsed, CLEANUP + SCHEDULING)
        self.assertEqual(self.server.statements(), ["BEGIN", "SELECT 1", "ROLLBACK"])
        self.assert_client_closed_its_connection(db)

    def test_a_read_s_commit_with_no_answer_is_cut_off(self):
        # A read commits too, now inside the deadline. 2ee0922's pool exit
        # sent that COMMIT with no client deadline.
        db = self._db(silent_from="COMMIT")
        t0 = time.monotonic()
        with self.assertRaises(lakehouse_db.ClientDeadlineExceeded):
            db._execute_query("SELECT 1")
        elapsed = time.monotonic() - t0
        self.assertLess(elapsed, BOUND + SLACK + SCHEDULING)
        self.assertEqual(self.server.statements(), ["BEGIN", "SELECT 1", "COMMIT"])
        self.assert_client_closed_its_connection(db)

    def test_the_pool_recovers_once_every_connection_hung(self):
        # Pool max 2, both held by quiet queries. Each ends at its own
        # deadline, and the next call gets a new connection within B.
        db = self._db(silent_from="SELECT 'stuck'")
        ended: list[float] = []
        raised: list[BaseException] = []

        def stuck():
            t0 = time.monotonic()
            try:
                db._execute_query("SELECT 'stuck'")
            except BaseException as exc:  # noqa: BLE001 - recorded, asserted below
                raised.append(exc)
            ended.append(time.monotonic() - t0)

        threads = [threading.Thread(target=stuck) for _ in range(2)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=HOLD_S + 2)
        self.assertEqual(len(ended), 2)
        self.assertTrue(all(e < BOUND + SLACK + SCHEDULING for e in ended), ended)
        self.assertEqual(
            [type(e) for e in raised], [lakehouse_db.ClientDeadlineExceeded] * 2
        )

        t0 = time.monotonic()
        self.assertEqual(db._execute_query("SELECT 1"), [{"?column?": "1"}])
        self.assertLess(time.monotonic() - t0, BOUND)
        self.assertEqual(db.pool.get_stats().get("returns_bad"), 2)

    def test_new_connections_carry_the_bound_as_their_statement_timeout(self):
        db = self._db()
        self.assertEqual(
            db._execute_query("SHOW statement_timeout"),
            [{"statement_timeout": "600ms"}],
        )
        for session in self.server.sessions:
            self.assertEqual(session["setup"], ["SET statement_timeout = 600"])
        # Production's default bound, 5 s.
        self.assertEqual(
            lakehouse_db._statement_timeout_sql(5.0), "SET statement_timeout = 5000"
        )

    def test_a_slow_but_live_server_ends_the_statement_and_keeps_the_connection(
        self,
    ):
        # The server's statement_timeout (B) fires before the client deadline
        # (B + slack), so the server's own error arrives, the ROLLBACK is
        # answered, and the pool keeps the connection.
        db = self._db(slow={"SELECT pg_sleep": 2.0})
        t0 = time.monotonic()
        with self.assertRaises(errors.QueryCanceled):
            db._execute_query("SELECT pg_sleep(2)")
        elapsed = time.monotonic() - t0
        self.assertLess(elapsed, BOUND + SLACK)
        self.assertEqual(self.server.statements()[-1], "ROLLBACK")
        self.assertNotIn("returns_bad", db.pool.get_stats())

    def test_health_check_is_false_by_its_own_bound(self):
        db = self._db(silent_from="SELECT 1")
        t0 = time.monotonic()
        self.assertFalse(db.health_check())
        elapsed = time.monotonic() - t0
        self.assertGreaterEqual(elapsed, HEALTH_BOUND + SLACK - 0.05)
        # Its own bound, shorter than the request bound's B + slack.
        self.assertLess(elapsed, BOUND + SLACK - 0.1)

    def test_a_quiet_peer_during_configure_doesnt_hang_the_pool(self):
        # The first connection's SET gets no answer. Its configure
        # closes it at the deadline, the pool connects again, and the
        # connection it keeps is IDLE, out of autocommit.
        t0 = time.monotonic()
        db = self._db(silent_from="SET statement_timeout = 600", silent_sessions=1)
        self.assertLess(time.monotonic() - t0, BOUND + SLACK + 1.0)
        first = self.server.sessions[0]
        self.assertEqual(first["setup"], ["SET statement_timeout = 600"])
        self.assertTrue(
            self.server.wait_until(lambda s: s[0]["client_hung_up"]),
            "configure didn't close the connection it gave up on",
        )
        self.assertEqual(db._execute_query("SELECT 1"), [{"?column?": "1"}])
        with db.pool.connection() as conn:
            self.assertEqual(conn.info.transaction_status, TransactionStatus.IDLE)
            self.assertFalse(conn.autocommit)
        self.assertEqual(self.server.sessions[1]["statement_timeout_ms"], 600)

    def test_the_bound_starts_at_checkout(self):
        # The pool wait has its own bound, so a slow checkout (here a
        # pre-ping answered late) doesn't eat the query's B. The quiet query
        # is cut at checkout + B + slack.
        delay = 0.4
        with mock.patch.object(
            lakehouse_db.settings, "db_pool_check_timeout_seconds", 2.0
        ):
            db = self._db(reply_delay={"": delay}, silent_from="SELECT 1")
            t0 = time.monotonic()
            with self.assertRaises(lakehouse_db.ClientDeadlineExceeded):
                db._execute_query("SELECT 1")
            elapsed = time.monotonic() - t0
        self.assertGreaterEqual(elapsed, delay + BOUND + SLACK - 0.05)
        self.assertLess(elapsed, delay + BOUND + SLACK + SCHEDULING)
        self.assert_client_closed_its_connection(db)

    def test_health_check_s_pool_wait_is_its_own_bound(self):
        # "not ready" during a wake is true, so health_check waits
        # its own bound for a connection, not the request path's 30 s. Every
        # pre-ping here gets no answer, so no connection is ever handed out.
        db = self._db(silent_from="")
        t0 = time.monotonic()
        self.assertFalse(db.health_check())
        elapsed = time.monotonic() - t0
        # The pool checks its wait between checks, so one check can run past.
        self.assertLess(elapsed, HEALTH_BOUND + CHECK_TIMEOUT + SCHEDULING)
        self.assertLess(elapsed, POOL_TIMEOUT)
        self.assertEqual(self.server.statements(), [])

    # Pins: pass on both.

    def test_rows_and_rowcount_and_both_commit(self):
        db = self._db()
        self.assertEqual(db._execute_query("SELECT 1"), [{"?column?": "1"}])
        sql = "UPDATE public.medical_documents SET status = 'x'"
        self.assertEqual(db._execute_query(sql, fetch=False), 3)
        self.assertEqual(
            self.server.statements(),
            ["BEGIN", "SELECT 1", "COMMIT", "BEGIN", sql, "COMMIT"],
        )
        self.assertNotIn("returns_bad", db.pool.get_stats())
        with db.pool.connection() as conn:
            self.assertIsNone(conn._client_deadline, "the deadline outlived the call")

    def test_an_insert_returning_is_committed(self):
        db = self._db()
        rows = db._execute_query(
            lakehouse_db._INSERT_CONVERSATION_MESSAGE_SQL,
            ("t-1", "me@example.com", None, None, "user", "Hi", None, None),
        )
        self.assertEqual(rows, [{"id": "7"}])
        statements = self.server.statements()
        self.assertTrue(statements[-2].startswith("INSERT INTO public.conversations"))
        self.assertEqual(statements[-1], "COMMIT")

    def test_the_request_path_still_waits_out_a_wake_in_the_pool(self):
        # Its pool wait is db_pool_timeout_seconds (30 s in
        # production), so the first request after a
        # scale-to-zero waits for the wake instead of failing at B.
        db = self._db(silent_from="")
        t0 = time.monotonic()
        with self.assertRaises(psycopg_pool.PoolTimeout):
            db._execute_query("SELECT 1")
        elapsed = time.monotonic() - t0
        self.assertGreaterEqual(elapsed, POOL_TIMEOUT - 0.1)
        self.assertLess(elapsed, POOL_TIMEOUT + CHECK_TIMEOUT + SCHEDULING)

    def test_an_auth_error_is_still_retried_once(self):
        db = self._db(
            fail_once={"SELECT 1": ("28P01", "password authentication failed")}
        )
        self.assertEqual(db._execute_query("SELECT 1"), [{"?column?": "1"}])
        self.assertEqual(self.server.statements().count("SELECT 1"), 2)
        self.assertGreaterEqual(len(self.server.sessions), 2)  # a new pool


class QueryDeadlineUnitTests(unittest.TestCase):
    def test_its_deadlines(self):
        now = [100.0]
        d = lakehouse_db.QueryDeadline(5.0, clock=lambda: now[0])
        self.assertEqual(d.deadline, 105.0)
        self.assertEqual(d.statement_deadline(), 105.5)
        self.assertEqual(d.cleanup_deadline(), 101.0)
        now[0] = 105.4  # cleanup capped at deadline + slack + cleanup
        self.assertEqual(d.cleanup_deadline(), 106.4)
        now[0] = 106.0
        self.assertEqual(d.cleanup_deadline(), 106.5)

    def test_client_deadline_exceeded_never_reads_as_an_auth_error(self):
        # _execute_query retries an OperationalError whose text names auth.
        exc = lakehouse_db.ClientDeadlineExceeded(
            "no answer from the database by the client deadline; connection closed"
        )
        text = str(exc).lower()
        for kw in ("authentication", "password", "credentials", "token"):
            self.assertNotIn(kw, text)


if __name__ == "__main__":
    unittest.main()
