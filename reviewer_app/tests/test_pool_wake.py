"""The first read after a Lakebase scale-to-zero waits for the wake instead of failing.

Run from reviewer_app/ as the working directory:
  python3 -m unittest tests.test_pool_wake

Why this exists. A Lakebase endpoint suspends after 300 s idle, and the suspend
terminates every pooled connection. The reviewer's pool handed those dead
connections out unchecked. The first query on one raised OperationalError at
once, _execute_query retries only auth errors, and the route returned HTTP 500.
It was seen on pv3: GET /api/documents/status-counts returned 500 while the
endpoint was waking, and a rerun two minutes later passed. The replacement
connection the pool opened after the failure was what woke the endpoint.

These tests drive the real psycopg_pool.ConnectionPool built by
LakeRCMDatabase._create_connection_pool. Only the connection class is a fake:
a connection opened before a "suspend" is dead, and connect attempts can be
refused, as they are while the endpoint wakes or for good. Each test fails on
the pool without a check.
"""

from __future__ import annotations

import contextlib
import os
import socket
import struct
import sys
import threading
import time
import types
import unittest
from unittest import mock

_APP_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _APP_DIR not in sys.path:
    sys.path.insert(0, _APP_DIR)

import psycopg  # noqa: E402
import psycopg_pool  # noqa: E402
from psycopg import pq  # noqa: E402
from psycopg.pq import TransactionStatus  # noqa: E402
from psycopg_pool.base import AttemptWithBackoff  # noqa: E402

from tests._isolation import IsolatedModules  # noqa: E402

POOL_TIMEOUT = 1.5  # db_pool_timeout_seconds in these tests
CHECK_TIMEOUT = 0.3  # db_pool_check_timeout_seconds in these tests
# db_query_timeout_seconds, the bound B of _execute_query after checkout.
# Its pool wait is still db_pool_timeout_seconds.
QUERY_TIMEOUT = 1.0


def _install_config_stub() -> None:
    """Stub config before services.lakehouse_db imports `settings` (the real
    module reads deployment env at import time)."""
    cfg = types.ModuleType("config")

    class _Settings:
        catalog = "test_catalog"
        lakercm_schema = "test_schema"
        auto_verdict_threshold = 0.92
        automated_reviewer_email = "<automated>"
        endpoint_name = "projects/p/branches/b/endpoints/e"
        db_pool_min_connections = 1
        db_pool_max_connections = 4
        db_pool_timeout_seconds = POOL_TIMEOUT
        db_pool_check_timeout_seconds = CHECK_TIMEOUT
        db_connect_timeout_seconds = 10
        db_tcp_user_timeout_seconds = 15
        db_query_timeout_seconds = QUERY_TIMEOUT
        db_health_timeout_seconds = 0.5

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


class _Endpoint:
    """What the fake connections talk to: an endpoint that can scale to zero."""

    def __init__(self):
        self.generation = 0  # connections opened in an older generation are dead
        self.refuse_connects = 0  # connect attempts to refuse (a wake in progress)
        self.down = False  # refuse every connect (a lasting outage)
        self.conninfos: list[str] = []
        self.failed_checks = 0
        self.statements: list[str] = []
        self.setup: list[str] = []  # the pool's configure, per new connection
        self.lock = threading.Lock()

    def suspend(self):
        """Scale to zero: every open session is terminated."""
        with self.lock:
            self.generation += 1


class _FakeCursor:
    def __init__(self, conn):
        self._conn = conn
        self.rowcount = -1

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def execute(self, query, params=()):
        self._conn._raise_if_dead()
        self._conn.endpoint.statements.append(query)
        self.rowcount = 1

    def fetchall(self):
        return [{"ok": 1}]


class _FakePGconn:
    """The slice of psycopg.pq.PGconn that _ping and the pool use. It replies at once.

    The real libpq path, including a peer that never replies, is covered by
    the _FakePostgres tests below.
    """

    def __init__(self, conn):
        self._conn = conn
        self.transaction_status = TransactionStatus.IDLE
        self._results = []

    def send_query(self, command):
        # Only _ping, the pool's check, sends a raw query.
        try:
            self._conn._raise_if_dead()
        except psycopg.OperationalError:
            with self._conn.endpoint.lock:
                self._conn.endpoint.failed_checks += 1
            raise
        self._results = [
            types.SimpleNamespace(status=pq.ExecStatus.EMPTY_QUERY, error_message=b"")
        ]

    def flush(self):
        return 0

    def is_busy(self):
        return 0

    def consume_input(self):
        pass

    def get_result(self):
        return self._results.pop(0) if self._results else None


class _FakeConnection:
    """The slice of psycopg.Connection that ConnectionPool and _execute_query use."""

    endpoint: _Endpoint  # set on a per-test subclass

    @classmethod
    def connect(cls, conninfo, **kwargs):
        ep = cls.endpoint
        with ep.lock:
            ep.conninfos.append(conninfo)
            if ep.down:
                raise psycopg.OperationalError(
                    "connection failed: endpoint unavailable"
                )
            if ep.refuse_connects > 0:
                ep.refuse_connects -= 1
                raise psycopg.OperationalError("connection failed: compute is starting")
            generation = ep.generation
        return cls(generation)

    def __init__(self, generation):
        self._generation = generation
        self.autocommit = False
        self.closed = False
        self.lock = threading.Lock()
        self.pgconn = _FakePGconn(self)

    def _raise_if_dead(self):
        if self.closed or self._generation != self.endpoint.generation:
            # libpq reports a lost connection's transaction status as UNKNOWN,
            # which is what tells the pool to discard it.
            self.pgconn.transaction_status = TransactionStatus.UNKNOWN
            raise psycopg.OperationalError(
                "consuming input failed: server closed the connection unexpectedly"
            )

    def cursor(self, row_factory=None):
        return _FakeCursor(self)

    # What the pool's configure and _execute_query use. The real waits
    # and their deadlines are in test_query_deadline.py, over real libpq.
    @contextlib.contextmanager
    def client_deadline(self, deadline):
        yield

    def execute(self, query, params=()):
        self._raise_if_dead()
        self.endpoint.setup.append(query)

    @property
    def info(self):
        return types.SimpleNamespace(transaction_status=self.pgconn.transaction_status)

    def commit(self):
        self._raise_if_dead()

    def rollback(self):
        self._raise_if_dead()

    def close(self):
        self.closed = True
        self.pgconn.transaction_status = TransactionStatus.UNKNOWN

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        # Like psycopg: commit on success, roll back on error, and leave a
        # pooled connection open.
        if exc_type is None:
            self.commit()
        else:
            try:
                self.rollback()
            except psycopg.Error:
                pass


class PoolWakeTests(unittest.TestCase):
    def setUp(self):
        self.endpoint = _Endpoint()
        conn_class = type("_Conn", (_FakeConnection,), {"endpoint": self.endpoint})

        class _Pool(psycopg_pool.ConnectionPool):
            def __init__(self, *args, **kwargs):
                kwargs["connection_class"] = conn_class
                super().__init__(*args, **kwargs)

        for patch in (
            mock.patch.object(lakehouse_db, "ConnectionPool", _Pool),
            # The real one instruments psycopg globally, for every later test.
            mock.patch.object(lakehouse_db, "_instrument_psycopg_safely", lambda: None),
            # The pool's real backoff starts at 1 s. Keep the tests fast.
            mock.patch.object(AttemptWithBackoff, "INITIAL_DELAY", 0.05),
        ):
            patch.start()
            self.addCleanup(patch.stop)

    def _make_db(self, min_size=1):
        ws = mock.MagicMock()
        ws.postgres.generate_database_credential.return_value = types.SimpleNamespace(
            token="tok"
        )
        with mock.patch.object(
            lakehouse_db.settings, "db_pool_min_connections", min_size
        ):
            db = lakehouse_db.LakeRCMDatabase(workspace_client=ws)
            self.assertIsNotNone(db.pool, "pool creation failed")
            self.addCleanup(db.close)
            db.pool.wait(timeout=5)  # the boot connections are open
        return db

    def test_the_first_read_after_a_suspend_waits_for_a_new_connection(self):
        db = self._make_db()
        self.assertEqual(db._execute_query("SELECT 1"), [{"ok": 1}])
        self.assertEqual(self.endpoint.failed_checks, 0)

        self.endpoint.suspend()

        self.assertEqual(db._execute_query("SELECT 2"), [{"ok": 1}])
        self.assertEqual(self.endpoint.failed_checks, 1)
        # boot, then the reconnect (a waiting client can also grow the pool)
        self.assertGreaterEqual(len(self.endpoint.conninfos), 2)
        self.assertEqual(self.endpoint.statements, ["SELECT 1", "SELECT 2"])

    def test_one_failed_check_drains_every_dead_idle_connection(self):
        db = self._make_db(min_size=3)
        self.endpoint.suspend()

        self.assertEqual(db._execute_query("SELECT 1"), [{"ok": 1}])
        # Without the drain, the check loop finds the three dead connections
        # one at a time, with a backoff that doubles (1, 2, 4 s at real delays).
        self.assertEqual(self.endpoint.failed_checks, 1)

    def test_a_refused_connect_during_the_wake_is_retried(self):
        db = self._make_db()
        self.endpoint.suspend()
        self.endpoint.refuse_connects = 2

        self.assertEqual(db._execute_query("SELECT 1"), [{"ok": 1}])
        # Both refusals were spent before a connect succeeded: boot, two
        # refused attempts, then at least the one that served the read.
        self.assertEqual(self.endpoint.refuse_connects, 0)
        self.assertGreaterEqual(len(self.endpoint.conninfos), 4)

    def test_a_write_after_a_suspend_runs_once(self):
        db = self._make_db()
        self.endpoint.suspend()

        sql = "UPDATE public.medical_documents SET status = 'x'"
        self.assertEqual(db._execute_query(sql, fetch=False), 1)
        self.assertEqual(self.endpoint.statements, [sql])

    def test_a_lasting_outage_still_errors_within_the_bound(self):
        db = self._make_db()
        self.endpoint.suspend()
        self.endpoint.down = True

        t0 = time.monotonic()
        with self.assertRaises(psycopg.OperationalError) as caught:
            db._execute_query("SELECT 1")
        elapsed = time.monotonic() - t0

        # It waited for a connection (the wake) instead of failing at once,
        # then gave up at db_pool_timeout_seconds, which the route turns into
        # its 500.
        self.assertIsInstance(caught.exception, psycopg_pool.PoolTimeout)
        self.assertGreaterEqual(elapsed, POOL_TIMEOUT - 0.1)
        self.assertLess(elapsed, POOL_TIMEOUT + 1.0)
        self.assertEqual(self.endpoint.statements, [])

    def test_the_pool_bounds_each_connect_attempt_and_the_wait(self):
        env = {"PGHOST": "ep.example", "PGUSER": "sp-client-id"}
        with mock.patch.dict(os.environ, env):
            db = self._make_db()
        self.assertEqual(db.pool.timeout, POOL_TIMEOUT)
        # Parsed by the bundled libpq (PQconninfoParse), which refuses a keyword
        # it doesn't know, so this also proves the shipped libpq takes them.
        with self.assertRaises(psycopg.ProgrammingError):
            psycopg.conninfo.conninfo_to_dict("host=h no_such_keyword=1")
        params = psycopg.conninfo.conninfo_to_dict(self.endpoint.conninfos[0])
        self.assertEqual(params["connect_timeout"], "10")

    def test_an_unacknowledged_send_is_bounded_by_the_kernel(self):
        # A socket whose peer vanished without a FIN stays open, and bytes sent
        # on it go unacknowledged. tcp_user_timeout bounds that, for queries
        # after checkout too, which have no client deadline. (The check has its
        # own deadline, tested with _FakePostgres below.) A unit test can't drop
        # packets, so this pins the setting.
        env = {"PGHOST": "ep.example", "PGUSER": "sp-client-id"}
        with mock.patch.dict(os.environ, env):
            self._make_db()
        params = psycopg.conninfo.conninfo_to_dict(self.endpoint.conninfos[0])
        self.assertEqual(params["tcp_user_timeout"], "15000")  # ms
        self.assertEqual(params["keepalives"], "1")
        self.assertEqual(params["keepalives_idle"], "30")
        self.assertEqual(params["keepalives_interval"], "10")
        self.assertEqual(params["keepalives_count"], "3")
        self.assertEqual(params["host"], "ep.example")
        self.assertEqual(params["user"], "sp-client-id")


def _msg(tag: bytes, payload: bytes = b"") -> bytes:
    """One backend protocol message: tag, int32 length (itself included), payload."""
    return tag + struct.pack("!I", len(payload) + 4) + payload


def _recv_exact(sock, n: int) -> bytes:
    buf = b""
    while len(buf) < n:
        chunk = sock.recv(n - len(buf))
        if not chunk:
            raise OSError("client hung up during the handshake")
        buf += chunk
    return buf


class _FakePostgres:
    """A Postgres server on 127.0.0.1 that real libpq connects to.

    It completes the startup handshake. Then, with reply=False, it reads every
    query and never answers. The kernel still ACKs each byte, so
    tcp_user_timeout never fires. That's the case the check needs its own
    deadline for: a peer, or a proxy in front of a compute that's gone, that
    keeps the socket open and goes quiet. It hangs up after hold_s, so a client
    without a deadline fails late instead of hanging the test run.
    With reply=True it answers each simple query as an empty query. Either way
    it answers the pool's session SET (the configure step), so a connection can
    join the pool; that SET doesn't count as a query.
    """

    SSL_REQUEST, GSSENC_REQUEST = 80877103, 80877104

    def __init__(self, *, reply: bool, hold_s: float = 5.0):
        self.reply = reply
        self.hold_s = hold_s
        self._listener = socket.create_server(("127.0.0.1", 0))
        self.port = self._listener.getsockname()[1]
        self.lock = threading.Lock()
        self.sessions: list[dict] = []
        threading.Thread(target=self._accept_loop, daemon=True).start()

    def close(self):
        self._listener.close()

    def env(self) -> dict:
        return {
            "PGHOST": "127.0.0.1",
            "PGPORT": str(self.port),
            "PGUSER": "u",
            "PGDATABASE": "d",
            "PGSSLMODE": "disable",
            "PGGSSENCMODE": "disable",
        }

    def wait_until(self, predicate, timeout: float = 2.0) -> bool:
        end = time.monotonic() + timeout
        while time.monotonic() < end:
            with self.lock:
                if predicate(self.sessions):
                    return True
            time.sleep(0.02)
        return False

    def _accept_loop(self):
        while True:
            try:
                sock, _ = self._listener.accept()
            except OSError:
                return
            session = {"queried": False, "client_hung_up": False}
            with self.lock:
                self.sessions.append(session)
            threading.Thread(
                target=self._serve, args=(sock, session), daemon=True
            ).start()

    def _serve(self, sock, session):
        with sock:
            try:
                self._handshake(sock)
                sock.settimeout(self.hold_s)
                while True:
                    data = sock.recv(65536)
                    if not data or data[:1] == b"X":  # EOF, or libpq's Terminate
                        with self.lock:
                            session["client_hung_up"] = True
                        return
                    if data[:1] == b"Q" and data[5:].startswith(b"SET "):
                        # The pool's configure: answered, so a
                        # connection joins the pool, and not a query.
                        sock.sendall(_msg(b"C", b"SET\0") + _msg(b"Z", b"I"))
                        continue
                    with self.lock:
                        session["queried"] = True
                    if self.reply and data[:1] == b"Q":
                        sock.sendall(_msg(b"I") + _msg(b"Z", b"I"))
            except OSError:  # hold_s passed (so this side hangs up), or a reset
                return

    def _handshake(self, sock):
        while True:
            (length,) = struct.unpack("!I", _recv_exact(sock, 4))
            body = _recv_exact(sock, length - 4)
            (code,) = struct.unpack("!I", body[:4])
            if code in (self.SSL_REQUEST, self.GSSENC_REQUEST):
                sock.sendall(b"N")  # no encryption; libpq goes on in plain text
                continue
            break  # the StartupMessage
        out = _msg(b"R", struct.pack("!I", 0))  # AuthenticationOk
        for key, value in (
            (b"client_encoding", b"UTF8"),
            (b"server_version", b"16.0"),
            (b"standard_conforming_strings", b"on"),
            (b"integer_datetimes", b"on"),
            (b"DateStyle", b"ISO, MDY"),
        ):
            out += _msg(b"S", key + b"\0" + value + b"\0")
        out += _msg(b"K", struct.pack("!II", 4242, 2424))  # BackendKeyData
        out += _msg(b"Z", b"I")  # ReadyForQuery, idle
        sock.sendall(out)


class PeerThatNeverRepliesTests(unittest.TestCase):
    """The check's own deadline, against real libpq and a real socket."""

    def setUp(self):
        for patch in (
            mock.patch.object(lakehouse_db, "_instrument_psycopg_safely", lambda: None),
            mock.patch.object(AttemptWithBackoff, "INITIAL_DELAY", 0.05),
        ):
            patch.start()
            self.addCleanup(patch.stop)

    def _server(self, *, reply):
        server = _FakePostgres(reply=reply)
        self.addCleanup(server.close)
        patch = mock.patch.dict(os.environ, server.env())
        patch.start()  # for the pool's background connects too
        self.addCleanup(patch.stop)
        return server

    def _connect(self):
        conn = psycopg.connect("connect_timeout=5")  # the rest from PG* env
        self.addCleanup(conn.close)
        return conn

    def test_a_ping_that_gets_a_reply_returns_and_leaves_the_connection_idle(self):
        self._server(reply=True)
        conn = self._connect()

        lakehouse_db._ping(conn, 1.0)
        lakehouse_db._ping(conn, 1.0)

        self.assertFalse(conn.closed)
        self.assertEqual(conn.pgconn.transaction_status, TransactionStatus.IDLE)

    def test_a_ping_with_no_reply_returns_by_its_deadline_and_closes_the_connection(
        self,
    ):
        server = self._server(reply=False)
        conn = self._connect()

        t0 = time.monotonic()
        with self.assertRaises(psycopg.OperationalError) as caught:
            lakehouse_db._ping(conn, CHECK_TIMEOUT)
        elapsed = time.monotonic() - t0

        self.assertIn("no reply within", str(caught.exception))
        self.assertGreaterEqual(elapsed, CHECK_TIMEOUT - 0.05)
        self.assertLess(elapsed, CHECK_TIMEOUT + 0.5)
        self.assertTrue(conn.closed)
        # The ping reached the server (its kernel ACKed it), and the client
        # hung up when it gave up.
        self.assertTrue(
            server.wait_until(
                lambda s: s and s[0]["queried"] and s[0]["client_hung_up"]
            )
        )

    def test_checkout_against_a_peer_that_never_replies_errors_within_the_bound(
        self,
    ):
        server = self._server(reply=False)
        ws = mock.MagicMock()
        ws.postgres.generate_database_credential.return_value = types.SimpleNamespace(
            token="tok"
        )
        db = lakehouse_db.LakeRCMDatabase(workspace_client=ws)
        self.assertIsNotNone(db.pool, "pool creation failed")
        self.addCleanup(db.close)
        db.pool.wait(timeout=5)

        t0 = time.monotonic()
        with self.assertRaises(psycopg_pool.PoolTimeout):
            db._execute_query("SELECT 1")
        elapsed = time.monotonic() - t0

        # PoolTimeout is the OperationalError the route turns into its 500. The
        # pool checks its deadline between checks, so one check can run past it.
        self.assertLess(elapsed, POOL_TIMEOUT + CHECK_TIMEOUT + 0.5)
        # Every connection a check gave up on was closed by the client, not
        # left open for the server to hang up after hold_s.
        self.assertTrue(
            server.wait_until(
                lambda s: any(x["queried"] for x in s)
                and all(x["client_hung_up"] for x in s if x["queried"])
            )
        )


if __name__ == "__main__":
    unittest.main()
