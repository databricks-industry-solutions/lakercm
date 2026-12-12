"""public.conversations behind the real LakeRCMDatabase.bounded_transaction.

The /copilotkit relay saves a turn's assistant rows through
LakeRCMDatabase.bounded_transaction. FakePostgres runs that real method
on a fake pooled connection. The connection's statements act on a fake DB's
`rows` list: the savepoints, set_config('statement_timeout'), the
conversations INSERT and the staleness SELECT. Rows are staged per
transaction and land in `rows` only at COMMIT, as they do on Postgres. So a
relay test sees what a rolled-back save leaves behind: nothing.

Each statement runs on the "server", a thread of its own, and the client
waits for its answer the way the pool's _DeadlineConnection does: up
to the client deadline bounded_transaction set (client_deadline()), then it
closes the connection and raises ClientDeadlineExceeded. With no deadline set,
it waits until a quiet peer hangs up (hold_s), as libpq would. After a
statement error the transaction is in Postgres's failed state: every
statement but ROLLBACK TO SAVEPOINT is refused (InFailedSqlTransaction), and
a COMMIT rolls back.

The fake DB needs `rows` and conversation_has_trace(conversation_id,
trace_id). If it has on_insert(row) or on_commit(rows), they're called with
each INSERT's row before it's staged (it may raise) and with the rows of each
COMMIT before they land. Both run on the server thread.

Knobs on FakePostgres:
- insert_delay_s: how long each INSERT takes on the "server".
- honors_statement_timeout: True means the server cancels an INSERT at its
  statement_timeout (QueryCanceled), as Postgres does. False means it finishes
  the INSERT anyway, however long that takes: the reviewer's model of the bug,
  in which only the commit decision can stop the row.
- commit_delay_s: how long COMMIT takes to answer. The server commits even if
  the client has hung up by then, as Postgres does once COMMIT has arrived.
- silent_from: a statement ("SAVEPOINT bounded_save", "COMMIT", "ROLLBACK",
  ...) from which the server stops answering on that connection. It still
  reads, so the kernel ACKs every byte: the peer that never replies.
- hold_s: how long such a peer keeps the socket open before it hangs up.
- errors_on: {statement: exception} the server answers that statement with
  ("COMMIT", "RELEASE SAVEPOINT bounded_save", ROLLBACK_TO, ...). The
  transaction is then in the failed state, as after any statement error.
- commit_error_ends_transaction: after an errors_on COMMIT error, True ends
  the transaction, as Postgres does for a COMMIT that fails. False (the
  default) leaves it open and failed: the reviewer's model, in which
  the pool's exit has a ROLLBACK to send.

FakeConnection.info.transaction_status follows psycopg's: IDLE, INTRANS,
INERROR, or UNKNOWN once closed.
"""

from __future__ import annotations

import contextlib
import importlib
import threading
import time
import types

# The INSERT's parameters, in order, under the keyword names of
# LakeRCMDatabase.insert_conversation_message (the fakes' row keys).
_INSERT_COLUMNS = (
    "conversation_id",
    "user_email",
    "document_id",
    "title",
    "role",
    "content",
    "tool_calls",
    "trace_id",
)
SET_TIMEOUT = "SELECT set_config('statement_timeout', %s, true)"
ROLLBACK_TO = "ROLLBACK TO SAVEPOINT bounded_save"


def _lakehouse_db():
    # The module routes.chat imported, under the importing test's isolation.
    return importlib.import_module("services.lakehouse_db")


def _errors():
    return importlib.import_module("psycopg.errors")


def _status():
    return importlib.import_module("psycopg.pq").TransactionStatus


def flat(sql: str) -> str:
    return " ".join(sql.split())


class FakePostgres:
    def __init__(self, db):
        self.db = db
        self.insert_delay_s = 0.0
        self.honors_statement_timeout = True
        self.commit_delay_s = 0.0
        self.silent_from: str | None = None
        self.hold_s = 3.0
        self.errors_on: dict[str, BaseException] = {}
        self.commit_error_ends_transaction = False
        # Every statement, flattened, with COMMIT and ROLLBACK, in order, and
        # the client deadline each one was sent with (None: none).
        self.statements: list[str] = []
        self.client_deadlines: list[float | None] = []
        self.statement_timeouts_ms: list[int] = []
        # The pool wait each bounded transaction asked for.
        self.pool_timeouts: list[float | None] = []
        # The connection's transaction status when the pool's exit got it back.
        self.exit_statuses: list = []
        # Set when a bounded transaction gives its connection back.
        self.returned = threading.Event()
        self.returned_at: float | None = None
        # Connections the client closed at a client deadline, and the ones
        # the pool got back closed (it discards each).
        self.client_closes = 0
        self.discarded = 0
        # Set when a COMMIT's rows land, on the server's side.
        self.landed = threading.Event()
        # bounded_transaction's "is the pool up" check.
        self._connection_pool = True

    def bounded_transaction(self, gate):
        return _lakehouse_db().LakeRCMDatabase.bounded_transaction(self, gate)

    def _refresh_credential(self):
        raise AssertionError("the fake pool is always up")

    _create_connection_pool = _refresh_credential

    @contextlib.contextmanager
    def _get_connection(self, timeout=None):
        """As psycopg_pool's connection(): `with conn:` inside, so a clean
        exit commits whatever is still open and an error rolls it back, with
        no client deadline, unless the connection is closed. A failed
        rollback there is logged by psycopg, not raised, so the error that
        left goes on. The pool discards a closed connection."""
        self.pool_timeouts.append(timeout)
        conn = FakeConnection(self)
        try:
            try:
                yield conn
                self.exit_statuses.append(conn.info.transaction_status)
            except BaseException:
                self.exit_statuses.append(conn.info.transaction_status)
                if not conn.closed:
                    with contextlib.suppress(Exception):
                        conn.rollback()
                raise
            if not conn.closed:
                conn.commit()
        finally:
            if conn.closed:
                self.discarded += 1
            self.returned_at = time.monotonic()
            self.returned.set()


class FakeConnection:
    def __init__(self, pg: FakePostgres):
        self.pg = pg
        self.closed = False
        self.in_transaction = False
        self.failed = False  # Postgres's aborted-transaction state
        self.staged: list[dict] = []
        self.savepoints: list[int] = []  # len(staged) at each SAVEPOINT
        self.timeout_ms: int | None = None
        self.silent = False
        self.deadline: float | None = None

    @contextlib.contextmanager
    def client_deadline(self, deadline: float):
        previous, self.deadline = self.deadline, deadline
        try:
            yield
        finally:
            self.deadline = previous

    @property
    def info(self):
        status = _status()
        if self.closed:
            now = status.UNKNOWN
        elif not self.in_transaction:
            now = status.IDLE
        elif self.failed:
            now = status.INERROR
        else:
            now = status.INTRANS
        return types.SimpleNamespace(transaction_status=now)

    def cursor(self, row_factory=None):
        return FakeCursor(self)

    def close(self) -> None:
        if not self.closed:
            self.closed = True
            self.in_transaction = False
            self.staged = []

    def _round_trip(self, text: str, work):
        """Send `text`; the server runs `work` on its own thread. Wait for the
        answer up to the client deadline, as _DeadlineConnection.wait does."""
        pg = self.pg
        if self.closed:
            raise _errors().OperationalError("the connection is closed")
        pg.statements.append(text)
        pg.client_deadlines.append(self.deadline)
        if text == pg.silent_from:
            self.silent = True
        answered = threading.Event()
        box: dict = {}

        def serve():
            try:
                box["value"] = work()
            except BaseException as exc:
                box["error"] = exc
            finally:
                answered.set()

        if not self.silent:
            threading.Thread(target=serve, daemon=True).start()
        if self.deadline is None:
            if not answered.wait(pg.hold_s):
                self.close()
                raise _errors().OperationalError(
                    "server closed the connection unexpectedly"
                )
        elif not answered.wait(max(0.0, self.deadline - time.monotonic())):
            self.close()
            pg.client_closes += 1
            raise _lakehouse_db().ClientDeadlineExceeded(
                "no answer from the database by the client deadline; "
                "connection closed"
            )
        if "error" in box:
            raise box["error"]
        return box.get("value")

    def _end(self) -> None:
        self.in_transaction = False
        self.failed = False
        self.staged = []
        self.savepoints = []
        self.timeout_ms = None

    def commit(self) -> None:
        if self.closed:
            raise _errors().OperationalError("the connection is closed")
        if not self.in_transaction:
            return  # psycopg: nothing to commit on an idle connection
        rows, failed, pg = list(self.staged), self.failed, self.pg

        def land():
            time.sleep(pg.commit_delay_s)
            if failed:
                return  # Postgres answers a COMMIT of a failed transaction with ROLLBACK
            error = pg.errors_on.get("COMMIT")
            if error is not None:
                raise error
            on_commit = getattr(pg.db, "on_commit", None)
            if on_commit is not None:
                on_commit(rows)
            pg.db.rows.extend(rows)
            pg.landed.set()

        try:
            self._round_trip("COMMIT", land)
        except BaseException:
            if not self.closed:  # the server answered with an error
                if pg.commit_error_ends_transaction:
                    self._end()
                else:
                    self.failed = True
            raise
        self._end()

    def rollback(self) -> None:
        if self.closed:
            raise _errors().OperationalError("the connection is closed")
        if self.in_transaction:
            self._round_trip("ROLLBACK", lambda: None)
            self._end()


class FakeCursor:
    def __init__(self, conn: FakeConnection):
        self.conn = conn
        self.result: list[dict] = []

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def fetchall(self) -> list[dict]:
        return self.result

    def _take(self, seconds: float) -> None:
        """Spend `seconds` on the server, or stop at statement_timeout."""
        timeout_ms = self.conn.timeout_ms
        if (
            self.conn.pg.honors_statement_timeout
            and timeout_ms is not None
            and seconds * 1000 > timeout_ms
        ):
            time.sleep(timeout_ms / 1000)
            raise _errors().QueryCanceled(
                "canceling statement due to statement timeout"
            )
        time.sleep(seconds)

    def execute(self, query: str, params: tuple = ()) -> None:
        conn = self.conn
        text = flat(query)
        self.result = []
        if not conn.closed:
            conn.in_transaction = True  # psycopg sends BEGIN first

        def work():
            if conn.failed and text != ROLLBACK_TO:
                raise _errors().InFailedSqlTransaction(
                    "current transaction is aborted, commands ignored until end "
                    "of transaction block"
                )
            try:
                return self._serve(query, text, params)
            except BaseException:
                conn.failed = True
                raise

        self.result = conn._round_trip(text, work) or []

    def _serve(self, query: str, text: str, params: tuple) -> list[dict]:
        conn, pg = self.conn, self.conn.pg
        ldb = _lakehouse_db()
        error = pg.errors_on.get(text)
        if error is not None:
            raise error
        if text == "SAVEPOINT bounded_save":
            conn.savepoints.append(len(conn.staged))
            return []
        if text == "RELEASE SAVEPOINT bounded_save":
            conn.savepoints.pop()
            return []
        if text == ROLLBACK_TO:
            del conn.staged[conn.savepoints[-1] :]
            conn.failed = False
            return []
        if text == SET_TIMEOUT:
            conn.timeout_ms = int(params[0])
            pg.statement_timeouts_ms.append(conn.timeout_ms)
            return [{"set_config": params[0]}]
        if query == ldb._INSERT_CONVERSATION_MESSAGE_SQL:
            row = dict(zip(_INSERT_COLUMNS, params))
            self._take(pg.insert_delay_s)
            on_insert = getattr(pg.db, "on_insert", None)
            if on_insert is not None:
                on_insert(row)
            conn.staged.append(row)
            return [{"id": f"row-{len(pg.db.rows) + len(conn.staged)}"}]
        if query == ldb._CONVERSATION_HAS_TRACE_SQL:
            found = pg.db.conversation_has_trace(*params)
            return [{"?column?": 1}] if found else []
        raise AssertionError(f"unexpected statement: {text}")
