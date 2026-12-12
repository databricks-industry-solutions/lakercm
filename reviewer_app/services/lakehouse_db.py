"""
LakeRCM Lakebase Database Layer

Manages PostgreSQL database operations for document extraction review.
Uses Lakebase Autoscaling with postgres.generate_database_credential()
for automatic credential rotation.

Connection Pattern (Databricks Apps + Lakebase Autoscaling):
- PG* env vars set in app.yaml based on Lakebase endpoint
- Password: workspace_client.postgres.generate_database_credential()
- psycopg (v3) + psycopg_pool.ConnectionPool for connection management, with
  each connection pre-pinged on checkout (scale-to-zero kills idle connections)
- Auto-refreshes credential every 45 minutes (tokens expire after 1 hour)
"""

import hashlib
import json
import os
import selectors
import threading
import time
import logging
import uuid
from contextlib import contextmanager
from typing import Iterator, List, Optional, Dict, Any, Sequence, Tuple

import psycopg
from psycopg import pq
from psycopg.rows import dict_row
from psycopg_pool import ConnectionPool, PoolTimeout
from databricks.sdk import WorkspaceClient

from config import settings
from services import hold_reasons


def _as_reason_list(value) -> List[str]:
    """Coerce the synced review_reasons column to a list of strings.

    The column is JSONB, and psycopg hands it back as a Python list in normal
    operation — but a JSON round trip elsewhere can present it as a string, and
    the pre-gold fallback substitutes NULL. Anything unreadable becomes an empty
    list, which is safe here ONLY because "no reasons" no longer implies a cause:
    hold_reasons refuses to explain a hold it cannot account for instead of
    assuming low confidence.
    """
    if isinstance(value, list):
        return [str(v) for v in value if v]
    if isinstance(value, str) and value.strip():
        try:
            parsed = json.loads(value)
        except ValueError:
            return []
        if isinstance(parsed, list):
            return [str(v) for v in parsed if v]
    return []


logger = logging.getLogger(__name__)

TOKEN_REFRESH_INTERVAL_SECONDS = 2700  # 45 min (tokens expire after 1 hour)
_OTEL_PSYCOPG_INSTRUMENTED = False


class _PingTimeout(Exception):
    pass


def _ping(conn, timeout: float) -> None:
    """Pre-ping a pooled connection, and give up after `timeout` seconds.

    It sends the same empty query as psycopg_pool's check_connection. That one
    runs conn.execute(""), which waits for the reply with no limit, and the
    pool's getconn timeout doesn't cover a check that's already running
    (psycopg_pool/pool.py:222-246). tcp_user_timeout only bounds bytes that go
    unacknowledged. A peer that ACKs but never replies, such as a proxy holding
    the socket open, would hold the check until it hung up.

    So the query goes out through psycopg's libpq wrapper, and this thread waits
    on the socket itself, the way psycopg's send and fetch generators do. That
    adds the deadline. On expiry the connection is closed, here in the thread
    that was using it, and the pool discards it. The same thread opens nothing
    else, so a timed-out check leaves no thread behind. A raw empty query opens
    no transaction, so it needs none of check_connection's autocommit toggling.
    """
    pgconn = conn.pgconn
    deadline = time.monotonic() + timeout
    selector: Optional[selectors.BaseSelector] = None

    def wait(events: int) -> int:
        nonlocal selector
        if selector is None:
            selector = selectors.DefaultSelector()
            selector.register(pgconn.socket, events)
        else:
            selector.modify(pgconn.socket, events)
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise _PingTimeout
            ready = selector.select(remaining)
            if ready:
                return ready[0][1]

    results = []
    try:
        with conn.lock:
            pgconn.send_query(b"")
            while pgconn.flush() != 0:  # nonblocking: some of it isn't sent yet
                if wait(selectors.EVENT_READ | selectors.EVENT_WRITE) & (
                    selectors.EVENT_READ
                ):
                    pgconn.consume_input()
            while True:
                while pgconn.is_busy():
                    wait(selectors.EVENT_READ)
                    pgconn.consume_input()
                result = pgconn.get_result()
                if result is None:
                    break
                results.append(result)
    except _PingTimeout:
        conn.close()
        raise psycopg.OperationalError(
            f"pool check got no reply within {timeout:g} s; connection closed"
        ) from None
    finally:
        if selector is not None:
            selector.close()

    for result in results:
        if result.status == pq.ExecStatus.FATAL_ERROR:
            raise psycopg.OperationalError(
                (result.error_message or b"pool check failed").decode(
                    "utf-8", "replace"
                )
            )


class _ClientDeadline(Exception):
    pass


class ClientDeadlineExceeded(psycopg.OperationalError):
    """The server didn't answer by the client deadline of the wait. The thread
    that was waiting closed the connection, and the pool discards a closed
    connection when it comes back."""


def _wait_until(gen, fileno: int, deadline: float):
    """Run one of psycopg's generators on its socket, up to `deadline`.

    This is psycopg's waiting.wait_selector (psycopg 3.3.5, waiting.py:56-91)
    with a deadline in place of its interval. The generator says what it waits
    for (read, write or both), this thread waits on the socket for it, and
    sends back what's ready. Past the deadline it raises _ClientDeadline.
    """
    try:
        s = next(gen)
        with selectors.DefaultSelector() as sel:
            sel.register(fileno, (last_s := s))
            while True:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise _ClientDeadline
                if not (ready := sel.select(timeout=remaining)):
                    continue
                s = gen.send(ready[0][1])
                if last_s != s:
                    sel.unregister(fileno)
                    sel.register(fileno, (last_s := s))
    except StopIteration as ex:
        return ex.value


class _DeadlineConnection(psycopg.Connection):
    """The pool's connections: psycopg's Connection, plus an optional client
    deadline on every wait for the server.

    Each round trip of cursor.execute(), commit() and rollback() waits for the
    server in Connection.wait() (psycopg 3.3.5: cursor.py:111-115,
    connection.py:302-310 and :476-494). With no deadline set, this is that
    wait, unchanged. bounded_transaction, _execute_query and the pool's
    configure set one. While it's set, the thread waits on the socket itself
    (_wait_until), as _ping does. At the deadline it closes the connection,
    in the same thread, and raises ClientDeadlineExceeded. No other thread
    touches the socket. The pool discards a closed connection when it's
    returned (psycopg_pool 3.3.1, pool.py:720-725).

    statement_timeout can't do this, because it's the server's: a peer that
    ACKs every byte and then goes quiet never sends its error.
    tcp_user_timeout counts only bytes that go unacknowledged.
    """

    _client_deadline: Optional[float] = None

    @contextmanager
    def client_deadline(self, deadline: float) -> Iterator[None]:
        """Every wait for the server inside gives up at `deadline`
        (time.monotonic())."""
        previous = self._client_deadline
        self._client_deadline = deadline
        try:
            yield
        finally:
            self._client_deadline = previous

    def wait(self, gen, *args, **kwargs):
        deadline = self._client_deadline
        if deadline is None:
            return super().wait(gen, *args, **kwargs)
        try:
            return _wait_until(gen, self.pgconn.socket, deadline)
        except _ClientDeadline:
            self.close()
            raise ClientDeadlineExceeded(
                "no answer from the database by the client deadline; "
                "connection closed"
            ) from None


# public.conversations, the chat memory: one row per message.
_INSERT_CONVERSATION_MESSAGE_SQL = """
    INSERT INTO public.conversations (
        conversation_id, user_email, document_id, title,
        message_role, message_content, tool_calls, trace_id
    )
    VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
    RETURNING id
"""
# Whether a row of this conversation already carries this trace id.
_CONVERSATION_HAS_TRACE_SQL = """
    SELECT 1
    FROM public.conversations
    WHERE conversation_id = %s AND trace_id = %s
    LIMIT 1
"""


class SaveAbandoned(Exception):
    """A bounded save stopped before its COMMIT, because its deadline passed,
    its waiter gave up on it, or the database stopped answering. Nothing it
    wrote is committed."""


class SaveFailed(Exception):
    """A bounded save didn't COMMIT, because an error in one of its steps (a
    RELEASE, say, or a ROLLBACK TO SAVEPOINT that failed) left its transaction
    aborted. Postgres would answer that COMMIT with ROLLBACK, and the save
    would read as done with nothing in it. Nothing it wrote is committed."""


class CommitUnanswered(Exception):
    """A bounded save's COMMIT went out, and no answer came by its client
    deadline (SaveGate.hard_deadline). The connection was closed. The server
    may have committed anyway, so the rows may still land."""


# A bounded save's client deadlines, on top of SaveGate's deadline.
# The server's statement_timeout ends a statement at the deadline. Its error
# gets this much longer to arrive before the client closes the connection, so
# a server that's only slow keeps its connection.
BOUNDED_SAVE_REPLY_SLACK_S = 0.5
# The longest a ROLLBACK TO SAVEPOINT or a ROLLBACK may take.
BOUNDED_SAVE_CLEANUP_S = 1.0


class SaveGate:
    """One bounded save's deadline, and its one commit-or-abandon decision.

    The /copilotkit relay saves a turn's rows in a worker thread and waits for
    them up to a bound (routes/chat.py). Giving up the wait doesn't stop the
    thread, so the two share this gate. The worker calls claim_commit() just
    before COMMIT. The waiter calls abandon() when its bound passes. One lock
    decides between them, so exactly one wins. If abandon() comes first, the
    worker rolls back instead of committing. If claim_commit() comes first, the
    COMMIT is already on its way, and abandon() returns False. Past the
    deadline the worker can't claim, and check() refuses it any further
    statement.

    The gate also gives each wait for the server its client deadline.
    hard_deadline, the deadline plus commit_grace_s, is the latest of them:
    a claimed COMMIT gets until then, the relay's grace, and nothing waits
    past it. Client deadlines are on time.monotonic(), the default clock.
    """

    def __init__(
        self, timeout_s: float, clock=time.monotonic, *, commit_grace_s: float = 0.0
    ):
        self._clock = clock
        self.deadline = clock() + timeout_s
        self.hard_deadline = self.deadline + commit_grace_s
        self._lock = threading.Lock()
        self._state = "open"  # then "committing" or "abandoned", once

    def statement_deadline(self) -> float:
        """The client deadline of a statement and its savepoint steps."""
        return min(self.deadline + BOUNDED_SAVE_REPLY_SLACK_S, self.hard_deadline)

    def cleanup_deadline(self) -> float:
        """The client deadline of a ROLLBACK TO SAVEPOINT or ROLLBACK starting now."""
        return min(self._clock() + BOUNDED_SAVE_CLEANUP_S, self.hard_deadline)

    @property
    def abandoned(self) -> bool:
        return self._state == "abandoned"

    def check(self) -> float:
        """The seconds left for the next step. SaveAbandoned if there are none."""
        with self._lock:
            left = self.deadline - self._clock()
            if self._state == "open" and left > 0:
                return left
            given_up = self._state == "abandoned"
            if self._state == "open":
                self._state = "abandoned"
        raise SaveAbandoned(
            "its waiter gave up on it" if given_up else "its deadline passed"
        )

    def claim_commit(self) -> bool:
        """True: the worker may COMMIT now, and abandon() can't stop it."""
        with self._lock:
            if self._state == "open" and self.deadline - self._clock() > 0:
                self._state = "committing"
                return True
            if self._state == "open":
                self._state = "abandoned"
            return False

    def abandon(self) -> bool:
        """The waiter's bound passed. True: the worker won't commit, and rolls
        back. False: its COMMIT was claimed first, so the rows may still land."""
        with self._lock:
            if self._state == "committing":
                return False
            self._state = "abandoned"
            return True


class BoundedTransaction:
    """The statements of one bounded save: one pooled connection, one transaction.

    Each statement asks the gate for the time left, then runs under its own
    savepoint with statement_timeout set to that time. So the server ends a
    slow statement at the deadline, and a failed one is undone alone: the
    others can still commit, as they could when each insert was separate.
    LakeRCMDatabase.bounded_transaction commits the whole or rolls it back.

    Each wait for the server also has a client deadline:
    gate.statement_deadline() for the statement and its savepoint steps,
    gate.cleanup_deadline() for a ROLLBACK TO SAVEPOINT. A server that doesn't
    answer by then gets its connection closed, and the save stops there
    (SaveAbandoned).
    """

    def __init__(self, conn, gate: SaveGate):
        self._conn = conn
        self._gate = gate

    def _run(self, query: str, params: tuple) -> list:
        conn, gate = self._conn, self._gate
        left_ms = max(1, int(gate.check() * 1000))
        try:
            with conn.cursor(row_factory=dict_row) as cursor:
                with conn.client_deadline(gate.statement_deadline()):
                    cursor.execute("SAVEPOINT bounded_save")
                    try:
                        # set_config(..., true) is SET LOCAL: it ends with the
                        # transaction, so the pooled connection keeps its own
                        # setting.
                        cursor.execute(
                            "SELECT set_config('statement_timeout', %s, true)",
                            (str(left_ms),),
                        )
                        cursor.execute(query, params)
                        rows = cursor.fetchall()
                    except ClientDeadlineExceeded:
                        raise
                    except Exception:
                        with conn.client_deadline(gate.cleanup_deadline()):
                            cursor.execute("ROLLBACK TO SAVEPOINT bounded_save")
                        raise
                    cursor.execute("RELEASE SAVEPOINT bounded_save")
        except ClientDeadlineExceeded as exc:
            raise SaveAbandoned(f"the database stopped answering ({exc})") from exc
        return rows

    def insert_conversation_message(
        self,
        conversation_id: str,
        user_email: str,
        document_id: Optional[str],
        title: Optional[str],
        role: str,
        content: str,
        tool_calls: Optional[str] = None,
        trace_id: Optional[str] = None,
    ) -> str:
        """LakeRCMDatabase.insert_conversation_message, inside this transaction."""
        rows = self._run(
            _INSERT_CONVERSATION_MESSAGE_SQL,
            (
                conversation_id,
                user_email,
                document_id,
                title,
                role,
                content,
                tool_calls,
                trace_id,
            ),
        )
        return str(rows[0]["id"])

    def conversation_has_trace(self, conversation_id: str, trace_id: str) -> bool:
        """LakeRCMDatabase.conversation_has_trace, inside this transaction."""
        return bool(self._run(_CONVERSATION_HAS_TRACE_SQL, (conversation_id, trace_id)))


def _leave_idle_or_closed(conn, gate) -> None:
    """Leave a pooled connection idle or closed, by gate.cleanup_deadline() at
    the latest. Log rather than raise. gate: a SaveGate or a
    QueryDeadline, whatever has cleanup_deadline().

    bounded_transaction and _execute_query run it on every way out, an error
    from any step included (a COMMIT's too), before the pool's own exit. That
    exit rolls back or commits with no client deadline (psycopg 3.3.5
    connection.py:155-176, psycopg_pool 3.3.1 pool.py:783-808), so it must find
    nothing to send. The connection's state decides, not which step failed:
    idle, nothing to do; in a transaction, failed or not, a ROLLBACK, and a
    ROLLBACK with no answer or an error closes it; anything else (a query
    still in flight) is closed. The pool discards a closed connection when
    it's returned, and the server rolls back a transaction whose connection is
    gone."""
    if conn.closed:
        return
    status = conn.info.transaction_status
    if status == pq.TransactionStatus.IDLE:
        return
    if status in (pq.TransactionStatus.INTRANS, pq.TransactionStatus.INERROR):
        try:
            with conn.client_deadline(gate.cleanup_deadline()):
                conn.rollback()
        except ClientDeadlineExceeded:
            logger.warning(
                "a rollback got no answer by its deadline; the connection was closed"
            )
        except Exception as exc:
            logger.warning("a rollback failed: %s", exc)
            conn.close()
    else:
        logger.warning("a pooled connection was left %s; it's closed", status.name)
    if not conn.closed and conn.info.transaction_status != pq.TransactionStatus.IDLE:
        conn.close()


# A generic query's client deadlines: the bounded save's reply
# slack and cleanup cap.
QUERY_REPLY_SLACK_S = BOUNDED_SAVE_REPLY_SLACK_S
QUERY_CLEANUP_S = BOUNDED_SAVE_CLEANUP_S


class QueryDeadline:
    """One generic query's client deadlines after checkout: its bound B from
    the moment the pool hands it a connection.

    LakeRCMDatabase._execute_query runs inside it. Every wait for the server
    (BEGIN, the statement, its rows, the COMMIT) gives up at
    statement_deadline(), B plus the reply slack, and a ROLLBACK after an
    error at cleanup_deadline(). Nothing waits past hard_deadline,
    B + slack + cleanup. The pool wait before it has its own bound.

    Like SaveGate it has cleanup_deadline(), for _leave_idle_or_closed.
    Deadlines are on time.monotonic(), the default clock.
    """

    def __init__(self, timeout_s: float, clock=time.monotonic):
        self._clock = clock
        self.deadline = clock() + timeout_s
        self.hard_deadline = self.deadline + QUERY_REPLY_SLACK_S + QUERY_CLEANUP_S

    def statement_deadline(self) -> float:
        """The client deadline of every wait for the server after checkout."""
        return self.deadline + QUERY_REPLY_SLACK_S

    def cleanup_deadline(self) -> float:
        """The client deadline of a ROLLBACK starting now."""
        return min(self._clock() + QUERY_CLEANUP_S, self.hard_deadline)


def _statement_timeout_sql(timeout_s: float) -> str:
    """The SET the pool's configure runs on each new connection."""
    return f"SET statement_timeout = {max(1, int(round(timeout_s * 1000)))}"


# Taken first in a proposal's supersede-then-insert transaction: an advisory
# lock held until its COMMIT or ROLLBACK, so creates for one target run one at
# a time, across threads, processes and the old and new app during a rolling
# deploy. Without it, two creates could both supersede before either inserted,
# leaving two pending cards for one target.
_PROPOSAL_TARGET_LOCK_SQL = "SELECT pg_advisory_xact_lock(%s::bigint)"


def proposal_target_lock_key(document_id: str, correction_key: Optional[str]) -> int:
    """The advisory lock key of one proposal target, the same in every process
    (like policy_corpus.LOCK_KEY: the first 8 bytes of a SHA-256, signed). A
    keyless proposal (None or "") is the document's keyless target, as in
    _supersede_pending_sql.

    document_id is hashed in its canonical UUID form, because Postgres compares
    the column as uuid: "0000...-0001", its compact form and its upper case are
    one document, so they take one lock. Every spelling
    Postgres accepts (hyphens after any group of four, braces, either case)
    parses here to the same 32 hex digits. A value that isn't a UUID is
    hashed as given: Postgres refuses it in the same transaction anyway."""
    try:
        document_id = str(uuid.UUID(str(document_id)))
    except ValueError:
        pass
    target = f"lakercm.review_proposal\0{document_id}\0{correction_key or ''}"
    return int.from_bytes(
        hashlib.sha256(target.encode()).digest()[:8], "big", signed=True
    )


def _supersede_pending_sql(
    document_id: str, correction_key: Optional[str]
) -> Tuple[str, tuple]:
    """The UPDATE that marks a target's still-pending proposals superseded."""
    if correction_key:
        return (
            """
            UPDATE public.document_review_proposals
               SET disposition = 'superseded', disposition_at = NOW()
             WHERE document_id = %s AND correction_key = %s
               AND disposition = 'pending'
            """,
            (document_id, correction_key),
        )
    return (
        """
        UPDATE public.document_review_proposals
           SET disposition = 'superseded', disposition_at = NOW()
         WHERE document_id = %s AND correction_key IS NULL
           AND disposition = 'pending'
        """,
        (document_id,),
    )


def _instrument_psycopg_safely() -> None:
    """Enable psycopg OTel spans without recording SQL text or bind values.

    The stock DB-API instrumentor records the executed statement by default.
    LakeRCM handles medical claims data, so redact statements at the
    instrumentation boundary and keep parameter capture/sqlcommenter disabled.
    `opentelemetry-instrument` is configured to skip psycopg auto-loading; this
    function installs the sanitized instrumentation before the first pool opens.
    """
    global _OTEL_PSYCOPG_INSTRUMENTED
    if _OTEL_PSYCOPG_INSTRUMENTED:
        return

    try:
        from opentelemetry.instrumentation import dbapi
        from opentelemetry.instrumentation import psycopg as otel_psycopg
        from opentelemetry.instrumentation.psycopg import PsycopgInstrumentor
        from psycopg.sql import Composable
    except ImportError:
        logger.warning("OpenTelemetry psycopg instrumentation package not installed")
        return

    try:

        def _redacted_statement(self, cursor, args):
            return ""

        def _safe_operation_name(self, cursor, args):
            # opentelemetry-instrumentation-psycopg renders Composable queries
            # via as_string() for operation-name extraction. Avoid rendering SQL
            # objects entirely; a generic DB span is preferable to PHI exposure.
            if args and isinstance(args[0], Composable):
                return "SQL"
            return dbapi.CursorTracer.get_operation_name(self, cursor, args)

        for cursor_tracer in (
            dbapi.CursorTracer,
            otel_psycopg.CursorTracer,
        ):
            if not cursor_tracer.__dict__.get("_lakercm_statement_redacted", False):
                cursor_tracer.get_statement = _redacted_statement
                cursor_tracer._lakercm_statement_redacted = True

        if not otel_psycopg.CursorTracer.__dict__.get(
            "_lakercm_operation_name_redacted", False
        ):
            otel_psycopg.CursorTracer.get_operation_name = _safe_operation_name
            otel_psycopg.CursorTracer._lakercm_operation_name_redacted = True

        PsycopgInstrumentor().instrument(
            capture_parameters=False,
            enable_commenter=False,
            enable_attribute_commenter=False,
        )
        _OTEL_PSYCOPG_INSTRUMENTED = True
        logger.info("OpenTelemetry psycopg instrumentation enabled with SQL redaction")
    except Exception as e:
        logger.warning("OpenTelemetry psycopg instrumentation failed: %s", e)


class LakeRCMDatabase:
    """
    Manages Lakebase PostgreSQL database for LakeRCM document review.
    """

    def __init__(self, workspace_client: Optional[WorkspaceClient] = None):
        self.workspace_client = workspace_client or WorkspaceClient()
        self._postgres_password: Optional[str] = None
        self._last_password_refresh: float = 0
        self._connection_pool: Optional[ConnectionPool] = None
        # Held by whoever builds, rotates or rebuilds the pool after boot, so
        # parallel DB threads (offload's run_db) do it once.
        self._pool_lock = threading.Lock()
        # Answers to gold_sync_has_column. Only changes when a sync lands, and
        # the document list asks on every request.
        self._column_cache: Dict[str, bool] = {}

        logger.info("Initializing LakeRCM Lakebase connection...")

        try:
            self._refresh_credential()
            self._create_connection_pool()
            logger.info(
                "Connected to Lakebase: %s:%s/%s",
                os.getenv("PGHOST", "?"),
                os.getenv("PGPORT", "5432"),
                os.getenv("PGDATABASE", "?"),
            )
            # Schema/privilege DDL (synced-schema GRANTs and checkpoint
            # group-role GRANTs) used to be re-asserted here on every pod
            # boot. That's now declared in alembic migrations and applied
            # via `_run_alembic_upgrade()` in main.py. Keeping it out of
            # the runtime data layer removes MLflow trace pollution and
            # avoids the 12-factor anti-pattern of apps mutating their
            # own data layer at startup.
        except Exception as e:
            logger.error("Failed to connect to Lakebase: %s", e, exc_info=True)
            logger.warning("Lazy initialization will be attempted on first request.")
            self._connection_pool = None

    @property
    def pg_host(self):
        return os.getenv("PGHOST", "")

    @property
    def pg_user(self):
        # PGUSER falls back to DATABRICKS_CLIENT_ID (auto-injected by the
        # Apps runtime) — the running SP's client_id IS the Postgres role
        # name for Lakebase OAuth.
        return os.getenv("PGUSER") or os.getenv("DATABRICKS_CLIENT_ID", "")

    @property
    def pool(self):
        return self._connection_pool

    def _refresh_credential(self) -> bool:
        if (
            self._postgres_password is not None
            and time.time() - self._last_password_refresh
            < TOKEN_REFRESH_INTERVAL_SECONDS
        ):
            return True

        logger.info("Generating Lakebase database credential...")
        try:
            credential = self.workspace_client.postgres.generate_database_credential(
                endpoint=settings.endpoint_name
            )
            self._postgres_password = credential.token
            self._last_password_refresh = time.time()
            logger.info("Lakebase credential generated")
            return True
        except Exception as e:
            logger.warning(
                "Failed to generate Lakebase credential via Autoscaling API: %s", e
            )
            # Fallback: try OAuth token (works with Provisioned Lakebase)
            try:
                self._postgres_password = (
                    self.workspace_client.config.oauth_token().access_token
                )
                self._last_password_refresh = time.time()
                logger.info("Fell back to OAuth token for Lakebase auth")
                return True
            except Exception as e2:
                logger.error("All credential methods failed: %s", e2, exc_info=True)
                return False

    def _create_connection_pool(self):
        if self._connection_pool:
            try:
                self._connection_pool.close()
            except Exception as e:
                logger.warning("Error closing existing connection pool: %s", e)
            self._connection_pool = None

        conn_string = (
            f"dbname={os.getenv('PGDATABASE', 'databricks_postgres')} "
            f"user={self.pg_user} "
            f"password={self._postgres_password} "
            f"host={os.getenv('PGHOST', '')} "
            f"port={os.getenv('PGPORT', '5432')} "
            f"sslmode={os.getenv('PGSSLMODE', 'require')} "
            f"application_name={os.getenv('PGAPPNAME', 'lakercm')} "
            f"connect_timeout={settings.db_connect_timeout_seconds} "
            # A query on an open socket whose peer is gone gets no ACK, and
            # tcp_user_timeout makes the kernel drop the connection after that
            # long. Without it, TCP retransmits for about 15 minutes. Every
            # wait after checkout also has a client deadline now (a bounded
            # save's and _execute_query's, in _DeadlineConnection), and the
            # check has its own, in _ping. Keepalives find such a socket while
            # it sits idle, so the check fails at once.
            "keepalives=1 keepalives_idle=30 keepalives_interval=10 "
            "keepalives_count=3 "
            f"tcp_user_timeout={settings.db_tcp_user_timeout_seconds * 1000}"
        )

        pool: Optional[ConnectionPool] = None

        def check(conn) -> None:
            # Pre-ping each connection before the pool hands it out: an empty
            # query, with a reply deadline of db_pool_check_timeout_seconds
            # (_ping). When a Lakebase endpoint scales to zero, it terminates
            # every pooled connection. Without this check, the first query on a
            # dead connection raised OperationalError, and the route returned
            # 500. A failed check makes the pool discard the connection and wait,
            # up to db_pool_timeout_seconds, for a new one. Opening that
            # connection is what wakes the endpoint. One dead connection means
            # the idle rest died too, so drain them now. Otherwise the pool's
            # check loop backs off 1, 2, 4, 8 s per dead connection, and five of
            # them run out the timeout.
            try:
                _ping(conn, settings.db_pool_check_timeout_seconds)
            except Exception:
                if pool is not None:
                    pool.drain()
                raise

        statement_timeout_sql = _statement_timeout_sql(
            settings.db_query_timeout_seconds
        )

        def configure(conn) -> None:
            # Each new connection's session statement_timeout is the request
            # bound, so the server ends a slow statement before the
            # client deadline does, and a live connection stays. A bounded
            # save's SET LOCAL overrides it per statement. The SET runs in
            # autocommit, under a client deadline, so the connection is left
            # IDLE: psycopg_pool discards one that configure leaves in a
            # transaction (psycopg_pool 3.3.1 pool.py:627-633). The pool closes
            # neither that one nor one whose configure raised, so on any error
            # it's closed here, and the pool tries again.
            try:
                conn.autocommit = True
                with conn.client_deadline(
                    time.monotonic()
                    + settings.db_query_timeout_seconds
                    + QUERY_REPLY_SLACK_S
                ):
                    conn.execute(statement_timeout_sql)
                conn.autocommit = False
            except Exception:
                conn.close()
                raise

        _instrument_psycopg_safely()
        pool = ConnectionPool(
            conn_string,
            # psycopg's Connection, whose waits can get a client deadline
            # .
            connection_class=_DeadlineConnection,
            min_size=settings.db_pool_min_connections,
            max_size=settings.db_pool_max_connections,
            # The request path's pool wait (_execute_query with no timeout_s).
            # bounded_transaction passes the save's time left, health_check and
            # the monitor their own bounds.
            timeout=settings.db_pool_timeout_seconds,
            check=check,
            configure=configure,
            open=True,  # today's implicit default, explicit (psycopg_pool warns)
        )
        self._connection_pool = pool

    def _rotation_due(self) -> bool:
        return (
            self._postgres_password is None
            or time.time() - self._last_password_refresh
            >= TOKEN_REFRESH_INTERVAL_SECONDS
        )

    @contextmanager
    def _pool_rebuild(self, wait: Optional[float]) -> Iterator[None]:
        """Hold _pool_lock to build, rotate or rebuild the pool. Waits for
        another thread's rebuild no longer than `wait` (the caller's pool
        wait, db_pool_timeout_seconds when None), then raises PoolTimeout, as
        a pool wait does: a mint that hangs holds its own thread, not every
        DB call."""
        if wait is None:
            wait = settings.db_pool_timeout_seconds
        if not self._pool_lock.acquire(timeout=max(wait, 0.0)):
            raise PoolTimeout(
                f"the connection pool's rebuild didn't finish in {wait:g} s"
            )
        try:
            yield
        finally:
            self._pool_lock.release()

    def _build_pool_if_missing(self, wait: Optional[float] = None) -> None:
        """Lazy init: the boot connect failed, so the first DB call builds the
        pool. One thread builds it; the others wait and use it."""
        if self._connection_pool:
            return
        with self._pool_rebuild(wait):
            if not self._connection_pool:
                self._refresh_credential()
                self._create_connection_pool()

    def _get_connection(self, timeout: Optional[float] = None):
        """A pooled connection's context. timeout: the pool wait, which is
        db_pool_timeout_seconds when it's None.

        The 45-minute credential rotation happens here, before checkout, once:
        the first thread to find it due closes the pool, mints a credential
        and builds the new pool under _pool_lock; the rest wait for it (up to
        their pool wait) and check out of the new pool. Without the lock,
        parallel DB threads crossing the mark each closed the pool, minted a
        credential and built a pool, and could check out of one another had
        just closed or set to None."""
        # Due is read before the pool: a rotation sets the pool to None before
        # it refreshes, so a thread that finds it no longer due finds the new
        # pool or None (and waits), not the one being closed.
        due = self._rotation_due()
        pool = self._connection_pool
        if due or not pool:
            with self._pool_rebuild(timeout):
                if self._rotation_due():
                    if self._connection_pool:
                        self._connection_pool.close()
                        self._connection_pool = None
                    self._refresh_credential()
                    self._create_connection_pool()
                pool = self._connection_pool
        if not pool:
            raise RuntimeError("Connection pool not initialized")

        return pool.connection(timeout=timeout)

    @contextmanager
    def bounded_transaction(self, gate: SaveGate) -> Iterator[BoundedTransaction]:
        """One transaction that commits only if it's done before gate's deadline.

        The pool wait gets the time left. The pool may run one pre-ping past
        it, of up to db_pool_check_timeout_seconds (_ping has its own client
        deadline). Each statement gets the time left as its statement_timeout
        (BoundedTransaction). The COMMIT goes out only if gate.claim_commit()
        comes before the waiter's abandon(). Otherwise the transaction is
        rolled back and SaveAbandoned raised. So a save its waiter gave up on
        never commits later. The relay's turn save uses it (routes/chat.py).

        Every wait for the server here has a client deadline, enforced
        on the socket by the pool's _DeadlineConnection: the statements' and
        the savepoints' is gate.statement_deadline(), a ROLLBACK TO SAVEPOINT's
        or a ROLLBACK's gate.cleanup_deadline(), and the COMMIT's
        gate.hard_deadline. A server that doesn't answer in time gets its
        connection closed in this thread, the pool discards it, and this
        returns. So after checkout nothing here waits past gate.hard_deadline,
        and the thread ends by the later of that and the pool's one pre-ping.
        A COMMIT with no answer by its deadline raises CommitUnanswered: the
        rows may still land. A COMMIT answered with an error raises that error,
        a failed save. A transaction an earlier error left aborted doesn't
        COMMIT at all (SaveFailed).

        However it ends, the connection leaves here idle or closed
        (_leave_idle_or_closed), so the pool's own exit, which has no
        client deadline, has nothing to send.
        """
        if not self._connection_pool:
            self._build_pool_if_missing(gate.check())
        with self._get_connection(timeout=gate.check()) as conn:
            try:
                yield BoundedTransaction(conn, gate)
                status = conn.info.transaction_status  # UNKNOWN once closed
                if status == pq.TransactionStatus.INERROR:
                    raise SaveFailed(
                        "an error in one of its steps left its transaction "
                        "aborted, so it wasn't committed"
                    )
                if status not in (
                    pq.TransactionStatus.IDLE,
                    pq.TransactionStatus.INTRANS,
                ):
                    raise SaveFailed(
                        f"its connection was left {status.name}, so it wasn't "
                        "committed"
                    )
                if not gate.claim_commit():
                    raise SaveAbandoned("it was given up on before its COMMIT")
                try:
                    with conn.client_deadline(gate.hard_deadline):
                        conn.commit()
                except ClientDeadlineExceeded as exc:
                    raise CommitUnanswered(
                        "its COMMIT went out and got no answer by its deadline; "
                        "the connection was closed, and the rows may still land"
                    ) from exc
            finally:
                _leave_idle_or_closed(conn, gate)

    def _execute_query(
        self,
        query: str,
        params: tuple = None,
        fetch: bool = True,
        *,
        timeout_s: Optional[float] = None,
        before: Sequence[Tuple[str, tuple]] = (),
    ):
        """Run one statement in its own transaction and commit it. Returns its
        rows (fetch) or its rowcount.

        before: (query, params) statements run first, on the same connection
        and in the same transaction, under the same bound. Their results are
        dropped. One COMMIT covers them all, and an error in any of them rolls
        every one back (insert_review_proposal's supersede, behind its lock).

        Bounded. The bound B is timeout_s, or
        db_query_timeout_seconds (the request path) when it's None. B starts
        at checkout (QueryDeadline): every wait for the server after it, the
        COMMIT included, gives up at B plus the reply slack, the client closes
        the connection, the pool discards it, and this raises
        ClientDeadlineExceeded. The COMMIT goes out here, inside the deadline,
        not at the pool's exit, which has no client deadline. Reads commit
        too, and the INSERT ... RETURNING callers rely on that commit. A
        write's COMMIT with no answer may still land while the caller gets the
        error. However it ends, the connection
        leaves idle or closed (_leave_idle_or_closed). The session
        statement_timeout (the pool's configure) ends a slow statement on the
        server first, so a server that's only slow keeps its connection.

        The pool wait before checkout is the request path's
        db_pool_timeout_seconds (30 s), which rides out a scale-to-zero wake
        or timeout_s when it's given (health_check, the monitor).
        A pre-ping that starts inside it can end past it, by up to
        db_pool_check_timeout_seconds. Worst case per attempt: pool wait +
        pre-ping + B + slack + cleanup. An auth error gets one retry, after a
        credential refresh.
        """
        if not self._connection_pool:
            self._build_pool_if_missing(timeout_s)

        if not self._connection_pool:
            raise RuntimeError(
                "Database connection not initialized. "
                "Ensure Lakebase project is linked to this Databricks App."
            )

        retry_attempted = False
        bound = settings.db_query_timeout_seconds if timeout_s is None else timeout_s
        # None: the pool's own timeout, db_pool_timeout_seconds.
        pool_wait = timeout_s

        while True:
            # The pool this attempt checks out of, as far as an auth error's
            # rebuild needs to know: if another thread rebuilt it meanwhile,
            # the retry uses theirs.
            attempt_pool = self._connection_pool
            try:
                with self._get_connection(timeout=pool_wait) as conn:
                    deadline = QueryDeadline(bound)
                    try:
                        with conn.client_deadline(deadline.statement_deadline()):
                            with conn.cursor(row_factory=dict_row) as cursor:
                                for statement, statement_params in before:
                                    cursor.execute(statement, statement_params)
                                cursor.execute(query, params or ())
                                result = cursor.fetchall() if fetch else cursor.rowcount
                            conn.commit()
                        return result
                    finally:
                        _leave_idle_or_closed(conn, deadline)
            except psycopg.IntegrityError:
                raise
            except psycopg.OperationalError as e:
                error_msg = str(e).lower()
                is_auth_error = any(
                    kw in error_msg
                    for kw in ["authentication", "password", "credentials", "token"]
                )
                if is_auth_error and not retry_attempted:
                    logger.warning("Auth error, refreshing credential: %s", e)
                    # Once per failed pool: threads that hit the same error
                    # together rebuild it once and retry on the new one.
                    with self._pool_rebuild(pool_wait):
                        if self._connection_pool is attempt_pool:
                            self._refresh_credential()
                            self._create_connection_pool()
                    retry_attempted = True
                    continue
                else:
                    logger.error("Database operational error: %s", e, exc_info=True)
                    raise
            except Exception as e:
                logger.error("Database query failed: %s", e, exc_info=True)
                raise

    def close(self):
        if self._connection_pool:
            try:
                self._connection_pool.close()
                logger.info("Database connection pool closed")
                self._connection_pool = None
            except Exception as e:
                logger.error("Error closing connection pool: %s", e)

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()
        return False

    def __del__(self):
        self.close()

    # Public tables the agent's LangGraph tools SELECT from. Source of
    # truth: agent_app/agent/tools.py. Update this list if a new tool
    # joins a new reviewer-owned table.
    _AGENT_READ_TABLES = (
        "medical_documents",
        "document_extraction_reviews",
        "conversations",
        "lakebase_events",
    )

    def health_check(self) -> bool:
        try:
            if not self._connection_pool:
                return False
            self._execute_query(
                "SELECT 1", timeout_s=settings.db_health_timeout_seconds
            )
            return True
        except Exception as e:
            logger.error("Health check failed: %s", e)
            return False

    def session_statement_timeout(self) -> str:
        """SHOW statement_timeout on a pooled connection: the session value the
        pool's configure set. Under health_check's bound."""
        rows = self._execute_query(
            "SHOW statement_timeout", timeout_s=settings.db_health_timeout_seconds
        )
        return str(rows[0]["statement_timeout"])

    # =========================================================================
    # DOCUMENT OPERATIONS
    # =========================================================================

    def find_document_by_content_hash(
        self, content_hash: str
    ) -> Optional[Dict[str, Any]]:
        query = """
            SELECT id, document_name, file_path, upload_timestamp
            FROM public.medical_documents
            WHERE content_hash = %s AND deleted_at IS NULL
        """
        results = self._execute_query(query, (content_hash,))
        return dict(results[0]) if results else None

    def create_document_record(self, document_data: Dict[str, Any]) -> str:
        query = """
            INSERT INTO public.medical_documents (
                user_email, document_name, file_path,
                file_size, document_type, notes,
                processing_status, content_hash
            )
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
            RETURNING id
        """
        params = (
            document_data["user_email"],
            document_data["document_name"],
            document_data["file_path"],
            document_data["file_size"],
            document_data.get("document_type"),
            document_data.get("notes"),
            document_data.get("processing_status", "processing"),
            document_data.get("content_hash"),
        )
        result = self._execute_query(query, params)
        return str(result[0]["id"])

    # Live status is derived from a LEFT JOIN against the Lakebase synced copy
    # of gold_extraction_labels. The stored `processing_status` column is only
    # authoritative for 'processing' (pre-extraction) and 'failed'. Everything
    # else (pending / auto_verified) comes from the gold row: its presence, and
    # the pipeline's routing decision `is_automated` (confidence at or above
    # auto_verdict_threshold AND no invalid or non-billable code, no missing
    # member ID; see pipelines/gold/gold_extraction_labels.sql). The app used to
    # re-derive it from confidence alone, so a confident document with a code a
    # payer would reject skipped the review queue.
    # The Lakebase copy of gold_extraction_labels. A synced table takes its
    # Postgres schema from its Unity Catalog schema, so dev reads
    # lakercm_dev.* and prod lakercm.* — the app must never hardcode
    # one. Set per deploy from LAKERCM_SCHEMA (bundles/apps/resources/app.yml).
    GOLD_SYNC = f"{settings.lakercm_schema}.gold_extraction_labels_sync"
    GOLD_SYNC_SCHEMA = settings.lakercm_schema

    _STATUS_CASE_SQL = (
        "CASE "
        "  WHEN d.processing_status = 'failed' THEN 'failed' "
        "  WHEN g.document_path IS NULL THEN COALESCE(d.processing_status, 'processing') "
        "  WHEN g.is_automated THEN 'auto_verified' "
        "  ELSE 'pending' "
        "END"
    )

    def _gold_sync_available(self) -> bool:
        """Check whether the SDP-synced gold table exists in Lakebase.

        Returns False when the pipeline hasn't materialized the sync table yet —
        callers fall back to a simpler query so the UI still renders.
        """
        rows = self._execute_query(f"SELECT to_regclass('{self.GOLD_SYNC}') AS oid")
        return bool(rows and rows[0].get("oid"))

    def gold_sync_has_column(self, column: str) -> bool:
        """Whether the Lakebase copy of gold_extraction_labels has `column`.

        A column the pipeline adds reaches the synced table only after the
        pipeline's next update AND the sync after it, so there is always a window
        where this app is newer than the table it reads. Selecting a column that
        has not arrived yet fails the whole query, which would empty the document
        list rather than degrade one badge on it.

        Ported from agent_app/services/lakehouse_db.py, which has needed this
        since review_reasons was added there. Cached per column because the
        document list calls it on every request and the answer only changes when
        a sync lands.
        """
        # setdefault rather than a plain attribute read: the routing tests build
        # this object without running __init__, and a schema probe must not be
        # the thing that makes a test double unusable.
        cache = self.__dict__.setdefault("_column_cache", {})
        if column in cache:
            return cache[column]
        try:
            rows = self._execute_query(
                """
                SELECT 1 AS present
                FROM information_schema.columns
                WHERE table_schema = %s
                  AND table_name = 'gold_extraction_labels_sync'
                  AND column_name = %s
                """,
                (self.GOLD_SYNC_SCHEMA, column),
            )
            present = bool(rows)
        except Exception as e:  # noqa: BLE001 - degrade, never break the list
            logger.warning("gold_sync_has_column(%s) check failed: %s", column, e)
            present = False
        cache[column] = present
        return present

    def gold_sync_available(self) -> bool:
        """Whether this deploy's Lakebase copy of gold exists.

        Public for /health: without it the document list, the review queue and
        the agent's document tools are empty however well the pipeline ran, and
        nothing else in the UI says why.
        """
        return self._gold_sync_available()

    def backfill_streamed_documents(self) -> None:
        """Public entry point for the streamed-document backfill.

        Anything that reads medical_documents OUTSIDE an HTTP request has to call
        this itself. Until it existed the only callers were list_all_documents,
        count_all_documents and get_status_counts — all reviewer-app read
        handlers — so a streamed document entered Lakebase only once somebody
        opened the app. That is fine for the UI, which does the backfill on its
        way to rendering, and wrong for a batch job: the triage job precomputes
        proposals so they are WAITING when a reviewer arrives, and it was reading
        a table that nothing had populated yet.

        Measured on dev: after ingesting 100 documents, gold held 2,097 and
        Lakebase 1,997. Triage found 36 newly-held documents in gold, could not
        resolve any of them, and wrote 0 proposals. One GET of
        /api/documents/status-counts closed the gap, and the next identical run
        wrote 36.
        """
        self._backfill_streamed_documents()

    def _backfill_streamed_documents(self) -> None:
        """Upsert a medical_documents row for every gold_sync.document_path
        that doesn't have one yet.

        The UC volume can be written to directly (streaming / batch copy),
        bypassing /api/documents/upload. The SDP gold pipeline extracts those
        files but never touches Lakebase, so without this backfill they have
        no medical_documents row and disappear from the reviewer UI (which
        LEFT JOINs medical_documents), from the analytics pipeline (which
        resolves document_path -> document_id via medical_documents), and from
        the triage job (which attaches proposals by document_id).

        Idempotent via the UNIQUE constraint on file_path. Runs every list
        call — trivial for <10k docs; add a high-water predicate if it gets
        expensive.
        """
        if not self._gold_sync_available():
            return
        # Streamed docs skip /api/documents/upload entirely — we only learn
        # about them after SDP has already extracted. upload_timestamp is
        # NULL because we don't know when the file landed in the volume;
        # processing_timestamp is extracted_at, which IS meaningful (it's
        # when SDP finished processing the doc).
        query = f"""
            INSERT INTO public.medical_documents
                (user_email, document_name, file_path, file_size,
                 processing_status, upload_timestamp, processing_timestamp)
            SELECT
                COALESCE(g.user_email, 'streamed'),
                COALESCE(g.document_name, regexp_replace(g.document_path, '.*/', '')),
                g.document_path,
                0,
                CASE WHEN g.is_automated THEN 'auto_verified' ELSE 'pending' END,
                NULL,
                g.extracted_at
            FROM {self.GOLD_SYNC} g
            WHERE NOT EXISTS (
                SELECT 1 FROM public.medical_documents d
                WHERE d.file_path = g.document_path
            )
            ON CONFLICT (file_path) DO NOTHING
        """
        try:
            self._execute_query(query, fetch=False)
        except Exception as e:
            logger.warning("Streamed-doc backfill skipped: %s", e)

    _VALID_STATUS_FILTERS = (
        "processing",
        "pending",
        "reviewed",
        "auto_verified",
        "failed",
    )

    def _build_list_query(
        self,
        *,
        select_clause: str,
        include_auto_verified: bool,
        status_filter: Optional[str],
        search: Optional[str] = None,
    ) -> tuple:
        """Shared query builder for list_all_documents / count_all_documents.

        Wraps the per-doc effective_status + has_review derivation in a
        subquery so the status filter can reference the derived columns.
        """
        gold_available = self._gold_sync_available()
        if gold_available:
            # review_reasons is what turns a flat "Pending" badge into the actual
            # reason on the card. Guarded because the column reaches the synced
            # table only after the pipeline's next update and the sync after it —
            # selecting it too early would empty the whole list.
            reasons_col = (
                "g.review_reasons"
                if self.gold_sync_has_column("review_reasons")
                # NULL::TEXT, not ::JSONB: test_review_routing.py executes
                # this exact SQL on DuckDB, which has no JSONB type. Nothing in
                # SQL touches the value -- _as_reason_list parses it in Python --
                # so the placeholder's type only has to be portable.
                else "CAST(NULL AS TEXT)"
            )
            inner_sql = f"""
                SELECT
                    d.*,
                    g.confidence_score AS extraction_confidence,
                    g.extracted_at AS extracted_at,
                    g.label AS extracted_label,
                    {reasons_col} AS review_reasons,
                    g.is_automated AS gold_is_automated,
                    {self._STATUS_CASE_SQL} AS effective_status,
                    EXISTS (
                        SELECT 1 FROM public.document_extraction_reviews r
                        WHERE r.document_id = d.id
                    ) AS has_review
                FROM public.medical_documents d
                LEFT JOIN {self.GOLD_SYNC} g
                    ON g.document_path = d.file_path
                WHERE d.deleted_at IS NULL
            """
            params: list = []
        else:
            inner_sql = """
                SELECT
                    d.*,
                    NULL::DOUBLE PRECISION AS extraction_confidence,
                    NULL::TIMESTAMP AS extracted_at,
                    NULL::TEXT AS extracted_label,
                    CAST(NULL AS TEXT) AS review_reasons,
                    NULL::BOOLEAN AS gold_is_automated,
                    COALESCE(d.processing_status, 'processing') AS effective_status,
                    EXISTS (
                        SELECT 1 FROM public.document_extraction_reviews r
                        WHERE r.document_id = d.id
                    ) AS has_review
                FROM public.medical_documents d
                WHERE d.deleted_at IS NULL
            """
            params = []

        outer_conditions: list = []
        if status_filter == "processing":
            outer_conditions.append("effective_status = 'processing'")
        elif status_filter == "pending":
            outer_conditions.append("effective_status = 'pending'")
            outer_conditions.append("has_review = false")
        elif status_filter == "reviewed":
            if include_auto_verified:
                outer_conditions.append(
                    "(has_review = true OR effective_status = 'auto_verified')"
                )
            else:
                outer_conditions.append("has_review = true")
        elif status_filter == "auto_verified":
            # Disjoint from reviewed: a doc with a human review belongs in
            # the 'reviewed' bucket regardless of confidence. Without
            # has_review = false, the dashboard total double-counts the 37
            # human-reviewed docs (all of which have confidence >= threshold).
            outer_conditions.append("effective_status = 'auto_verified'")
            outer_conditions.append("has_review = false")
        elif status_filter == "failed":
            outer_conditions.append("effective_status = 'failed'")
        else:
            if not include_auto_verified:
                # Hide unreviewed-auto-verified docs; keep human-reviewed
                # docs visible regardless of confidence. The 37 reviewed
                # docs all have confidence >= threshold; without the
                # has_review escape, the All tab collapses to zero.
                outer_conditions.append(
                    "(effective_status <> 'auto_verified' OR has_review = true)"
                )

        if search:
            outer_conditions.append(
                "(document_name ILIKE %s OR file_path ILIKE %s OR notes ILIKE %s)"
            )
            wildcard = f"%{search}%"
            params.extend([wildcard, wildcard, wildcard])

        where = (" WHERE " + " AND ".join(outer_conditions)) if outer_conditions else ""
        query = f"SELECT {select_clause} FROM ({inner_sql}) AS sub{where}"
        return query, params

    def list_all_documents(
        self,
        include_auto_verified: bool = False,
        limit: int = 50,
        offset: int = 0,
        status_filter: Optional[str] = None,
        search: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """List documents with live status derived from the gold sync table.

        status_filter: 'processing' | 'pending' | 'reviewed' | None (all).
        search: case-insensitive substring match on document_name, file_path, notes.
        Excludes auto_verified docs unless include_auto_verified=True.
        """
        self._backfill_streamed_documents()
        if status_filter not in (None,) + self._VALID_STATUS_FILTERS:
            status_filter = None

        query, params = self._build_list_query(
            select_clause="*",
            include_auto_verified=include_auto_verified,
            status_filter=status_filter,
            search=search,
        )
        # Streamed docs have no true upload_timestamp (they bypass /upload);
        # fall back to processing_timestamp (SDP completion) or created_at so
        # they still sort chronologically with user-uploaded docs.
        query += " ORDER BY COALESCE(upload_timestamp, processing_timestamp, created_at) DESC LIMIT %s OFFSET %s"
        params.extend([limit, offset])

        results = self._execute_query(query, tuple(params))
        out = []
        for row in results:
            d = dict(row)
            d["processing_status"] = d.pop("effective_status")
            d.pop("has_review", None)
            # What the card shows instead of a flat "Pending". Derived through
            # the SAME function the detail page uses, so a card and the document
            # it opens can never name different reasons.
            primary = hold_reasons.primary_for_list(
                effective_status=d["processing_status"],
                is_automated=d.get("gold_is_automated"),
                confidence_score=d.get("extraction_confidence"),
                review_reasons=_as_reason_list(d.pop("review_reasons", None)),
                threshold=settings.auto_verdict_threshold,
            )
            d.pop("gold_is_automated", None)
            d["hold_primary_code"] = primary.code if primary else None
            d["hold_primary_label"] = primary.title if primary else None
            d["hold_unexplained"] = bool(
                primary and primary.code == hold_reasons.REASON_NOT_RECORDED
            )
            out.append(d)
        return out

    def count_all_documents(
        self,
        include_auto_verified: bool = False,
        status_filter: Optional[str] = None,
        search: Optional[str] = None,
    ) -> int:
        self._backfill_streamed_documents()
        if status_filter not in (None,) + self._VALID_STATUS_FILTERS:
            status_filter = None

        query, params = self._build_list_query(
            select_clause="COUNT(*) AS count",
            include_auto_verified=include_auto_verified,
            status_filter=status_filter,
            search=search,
        )
        result = self._execute_query(query, tuple(params) if params else None)
        return int(result[0]["count"]) if result else 0

    def get_status_counts(self, include_auto_verified: bool = False) -> Dict[str, int]:
        """Counts of documents in each UI-facing status bucket.

        Buckets are disjoint so total = sum(buckets) without double-counting:
          processing    -> extraction in flight
          pending       -> extraction done, awaiting review (has_review=false)
          reviewed      -> has a human review (regardless of confidence)
          auto_verified -> the pipeline auto-verified it AND not human-reviewed
          failed        -> processing_status='failed'

        Previously `auto_verified` and `reviewed` overlapped because all 37
        human-reviewed docs also had confidence >= threshold, inflating
        the dashboard total to 510 instead of the real 473.
        """
        self._backfill_streamed_documents()
        counts = {
            "processing": self.count_all_documents(
                include_auto_verified=include_auto_verified,
                status_filter="processing",
            ),
            "pending": self.count_all_documents(
                include_auto_verified=include_auto_verified,
                status_filter="pending",
            ),
            "reviewed": self.count_all_documents(
                include_auto_verified=include_auto_verified,
                status_filter="reviewed",
            ),
            "failed": self.count_all_documents(
                include_auto_verified=include_auto_verified,
                status_filter="failed",
            ),
        }
        # auto_verified is the disjoint "auto-verified AND not reviewed"
        # bucket — see _build_list_query. Always count with
        # include_auto_verified=True so the toggle off doesn't suppress
        # the legend tile on /overview.
        counts["auto_verified"] = self.count_all_documents(
            include_auto_verified=True,
            status_filter="auto_verified",
        )
        counts["total"] = (
            counts["processing"]
            + counts["pending"]
            + counts["reviewed"]
            + counts["auto_verified"]
            + counts["failed"]
        )
        return counts

    def get_document_by_id(self, document_id: str) -> Optional[Dict[str, Any]]:
        if not self._gold_sync_available():
            rows = self._execute_query(
                """
                SELECT
                    d.*,
                    NULL::DOUBLE PRECISION AS extraction_confidence,
                    NULL::TIMESTAMP AS extracted_at,
                    NULL::TEXT AS extracted_label,
                    COALESCE(d.processing_status, 'processing') AS effective_status
                FROM public.medical_documents d
                WHERE d.id = %s AND d.deleted_at IS NULL
                """,
                (document_id,),
            )
            if not rows:
                return None
            d = dict(rows[0])
            d["processing_status"] = d.pop("effective_status")
            return d

        status_case = self._STATUS_CASE_SQL
        query = f"""
            SELECT
                d.*,
                g.confidence_score AS extraction_confidence,
                g.extracted_at AS extracted_at,
                g.label AS extracted_label,
                {status_case} AS effective_status
            FROM public.medical_documents d
            LEFT JOIN {self.GOLD_SYNC} g
                ON g.document_path = d.file_path
            WHERE d.id = %s AND d.deleted_at IS NULL
        """
        results = self._execute_query(query, (document_id,))
        if not results:
            return None
        d = dict(results[0])
        d["processing_status"] = d.pop("effective_status")
        return d

    def get_documents_by_names(self, names: List[str]) -> Dict[str, Dict[str, Any]]:
        """Reviewer id, status and type for documents named by file basename.

        The knowledge graph names a document by basename(file_path) -- its
        Document id -- and knows nothing of medical_documents.id, which is what
        the review page routes on. This is the bridge, so a graph node can link
        straight to a document instead of searching for it by name in whatever
        page of the list the browser cached (which missed every auto-verified
        document: the default list excludes them).

        Matching on the basename, not document_name: document_name is the
        ORIGINAL upload filename, while the graph's id comes from the volume path
        the upload prefixed (see routes/kg.py). A basename can recur across
        re-uploads, so the most recently updated live row wins.
        """
        if not names:
            return {}
        if self._gold_sync_available():
            inner = f"""
                SELECT regexp_replace(d.file_path, '.*/', '') AS base,
                       d.id,
                       g.label AS label,
                       {self._STATUS_CASE_SQL} AS status,
                       d.updated_at
                FROM public.medical_documents d
                LEFT JOIN {self.GOLD_SYNC} g
                    ON g.document_path = d.file_path
                WHERE d.deleted_at IS NULL
            """
        else:
            inner = """
                SELECT regexp_replace(d.file_path, '.*/', '') AS base,
                       d.id,
                       NULL::TEXT AS label,
                       COALESCE(d.processing_status, 'processing') AS status,
                       d.updated_at
                FROM public.medical_documents d
                WHERE d.deleted_at IS NULL
            """
        # The basename is computed once in the subquery so DISTINCT ON and ORDER
        # BY name a plain column rather than leaning on alias resolution.
        query = f"""
            SELECT DISTINCT ON (base) base, id, label, status
            FROM ({inner}) m
            WHERE base = ANY(%s)
            ORDER BY base, updated_at DESC NULLS LAST
        """
        rows = self._execute_query(query, (list(names),))
        return {
            r["base"]: {
                "id": str(r["id"]),
                "status": r.get("status"),
                "label": r.get("label"),
            }
            for r in rows or []
        }

    def update_document_status(
        self,
        file_path: str,
        processing_status: str,
        num_pages: Optional[int] = None,
        element_count: Optional[int] = None,
        processing_error: Optional[str] = None,
    ) -> bool:
        query = """
            UPDATE public.medical_documents
            SET processing_status = %s,
                num_pages = COALESCE(%s, num_pages),
                element_count = COALESCE(%s, element_count),
                processing_error = %s,
                processing_timestamp = CASE
                    WHEN %s IN ('pending', 'auto_verified', 'failed') THEN NOW()
                    ELSE processing_timestamp
                END,
                updated_at = NOW()
            WHERE file_path = %s AND deleted_at IS NULL
        """
        params = (
            processing_status,
            num_pages,
            element_count,
            processing_error,
            processing_status,
            file_path,
        )
        rowcount = self._execute_query(query, params, fetch=False)
        return rowcount > 0

    def update_document_status_with_timestamp(
        self,
        file_path: str,
        processing_status: str,
        processing_timestamp: str,
    ) -> bool:
        """Update status and set processing_timestamp to a specific value."""
        query = """
            UPDATE public.medical_documents
            SET processing_status = %s,
                processing_timestamp = %s::timestamptz,
                updated_at = NOW()
            WHERE file_path = %s AND deleted_at IS NULL
        """
        rowcount = self._execute_query(
            query, (processing_status, processing_timestamp, file_path), fetch=False
        )
        return rowcount > 0

    def update_document_status_by_id(
        self, document_id: str, processing_status: str
    ) -> bool:
        query = """
            UPDATE public.medical_documents
            SET processing_status = %s, updated_at = NOW()
            WHERE id = %s AND deleted_at IS NULL
        """
        rowcount = self._execute_query(
            query, (processing_status, document_id), fetch=False
        )
        return rowcount > 0

    def get_pending_documents(self) -> List[Dict[str, Any]]:
        """Return all documents still being processed (pre-extraction)."""
        query = """
            SELECT id, file_path, upload_timestamp
            FROM public.medical_documents
            WHERE processing_status = 'processing'
              AND deleted_at IS NULL
        """
        return [dict(r) for r in self._execute_query(query)]

    def get_documents_needing_timestamp_resync(self) -> List[Dict[str, Any]]:
        """Return documents where processing_timestamp was set to NOW() by a
        previous sync instead of the real pipeline extracted_at value.

        Heuristic: processing_timestamp is within the last 24 hours but
        upload_timestamp is more than 24 hours old — meaning the sync
        backfilled with NOW() rather than the real time.
        """
        query = """
            SELECT id, file_path, upload_timestamp, processing_timestamp
            FROM public.medical_documents
            WHERE processing_status = 'pending'
              AND processing_timestamp IS NOT NULL
              AND processing_timestamp > NOW() - INTERVAL '24 hours'
              AND upload_timestamp < NOW() - INTERVAL '24 hours'
              AND deleted_at IS NULL
        """
        return [dict(r) for r in self._execute_query(query)]

    def get_unreviewed_ready_documents(self) -> List[Dict[str, Any]]:
        """Return 'pending' (extraction-done) docs with no human review yet.
        Candidates for promotion to 'auto_verified' if the gold MV now
        contains the file_path — closes a race where the initial sync marked
        the doc 'pending' before the gold MV caught up.
        """
        query = """
            SELECT d.id, d.file_path, d.upload_timestamp
            FROM public.medical_documents d
            LEFT JOIN public.document_extraction_reviews r
              ON r.document_id = d.id
            WHERE d.processing_status = 'pending'
              AND d.deleted_at IS NULL
              AND r.id IS NULL
        """
        return [dict(r) for r in self._execute_query(query)]

    def get_latest_review_per_document(
        self, document_ids: List[str]
    ) -> Dict[str, Dict[str, Any]]:
        """Return {document_id: {verdict, reviewer_email, updated_at}} —
        one row per document.

        Shared-pool model: UNIQUE(document_id) guarantees at most one review
        row per doc. Upserts from any reviewer overwrite the canonical row
        (see migration 20260421_000022).
        """
        if not document_ids:
            return {}
        placeholders = ", ".join(["%s"] * len(document_ids))
        query = f"""
            SELECT document_id, verdict, reviewer_email, updated_at
            FROM public.document_extraction_reviews
            WHERE document_id IN ({placeholders})
        """
        results = self._execute_query(query, tuple(document_ids))
        return {
            str(row["document_id"]): {
                "verdict": row["verdict"],
                "reviewer_email": row["reviewer_email"],
                "updated_at": row["updated_at"],
            }
            for row in results
        }

    def soft_delete_document(self, document_id: str) -> bool:
        query = """
            UPDATE public.medical_documents
            SET deleted_at = NOW(), updated_at = NOW()
            WHERE id = %s AND deleted_at IS NULL
        """
        rowcount = self._execute_query(query, (document_id,), fetch=False)
        return rowcount > 0

    def get_document_elements(self, file_path: str) -> List[Dict[str, Any]]:
        logger.warning(
            "get_document_elements: stub - no synced element table yet (file_path=%s)",
            file_path,
        )
        return []

    def get_document_extractions(self, file_path: str) -> Dict[str, Any]:
        logger.warning(
            "get_document_extractions: stub - no synced extraction table yet (file_path=%s)",
            file_path,
        )
        return {
            "dates": [],
            "medical_entities": [],
            "patient_info": {},
            "document_metadata": {},
        }

    def get_gold_labels_by_paths(self, file_paths: List[str]) -> List[Dict[str, Any]]:
        """Fetch gold extraction metadata for a set of paths from the
        Lakebase-synced table. Used by sync-status to avoid a warehouse
        round-trip — gold_extraction_labels_sync carries the same columns."""
        if not file_paths:
            return []
        placeholders = ",".join(["%s"] * len(file_paths))
        query = f"""
            SELECT
                document_path,
                confidence_score,
                is_automated,
                CAST(extracted_at AS TEXT) AS extracted_at
            FROM {self.GOLD_SYNC}
            WHERE document_path IN ({placeholders})
        """
        return [dict(r) for r in self._execute_query(query, tuple(file_paths))]

    def get_document_page_images(self, file_path: str) -> List[Optional[str]]:
        """Rendered per-page image URIs (ai_parse_document imageOutputPath),
        ordered by page id, from the gold sync table. Returns [] when the doc
        predates page rendering OR the column hasn't synced yet — the caller
        falls back to the original upload. Fail-soft: never raises."""
        query = f"""
            SELECT page_images
            FROM {self.GOLD_SYNC}
            WHERE document_path = %s
            LIMIT 1
        """
        try:
            results = self._execute_query(query, (file_path,))
            if not results:
                return []
            raw = results[0].get("page_images")
            if raw is None:
                return []
            if isinstance(raw, str):  # some drivers return text[] as a JSON string
                try:
                    raw = json.loads(raw)
                except (ValueError, TypeError):
                    return []
            return [u for u in raw if u]
        except Exception as e:
            # Column may not exist yet on this target, or the row is absent —
            # both are fine; the image endpoint falls back to the original.
            logger.debug(
                "get_document_page_images: no page images for %r (%s)", file_path, e
            )
            return []

    def get_extraction_comparisons(self, file_path: str) -> List[Dict[str, Any]]:
        """Gold extraction row(s) for one document, for the reviewer UI.

        The SQL below must contain no percent sign ANYWHERE, comments included.
        psycopg reads that character as the start of a parameter placeholder
        before it parses SQL comments, and this query is parameterised, so a
        single one in a comment fails the whole call with
        "incomplete placeholder" and the endpoint answers 500.
        """
        logger.info(
            "get_extraction_comparisons: querying gold for file_path=%r", file_path
        )
        # ai_classify v2.1's confidence and rationale reach the synced table only
        # after the pipeline's next update and the sync after it, so they are
        # selected once they exist and stood in for as NULL until then. Selecting
        # them unconditionally would 500 this endpoint for that whole window and
        # take the extraction panel down with it.
        classify_cols = (
            "classify_confidence, classify_rationale"
            if self.gold_sync_has_column("classify_confidence")
            else (
                "NULL::DOUBLE PRECISION AS classify_confidence, "
                "NULL::TEXT AS classify_rationale"
            )
        )
        query = f"""
            SELECT
                document_path, document_name, user_email,
                label, identifiers, elements, confidence_score, extracted_at,
                page_images,
                {classify_cols},
                -- Why the pipeline did or did not auto-verify this document.
                -- Confidence alone does NOT decide it: auto-verification needs
                -- confidence >= threshold AND no review reasons, so a document
                -- read with near-perfect confidence is still routed to a human
                -- when a code is invalid or a member id is missing. Without
                -- these two the UI had only the confidence and told reviewers
                -- every high-confidence document had been auto-accepted,
                -- including the ones it was showing them BECAUSE the pipeline
                -- refused to.
                -- Keep this statement free of percent signs; see the
                -- method docstring for why.
                is_automated, review_reasons
            FROM {self.GOLD_SYNC}
            WHERE document_path = %s
        """
        try:
            results = self._execute_query(query, (file_path,))
            logger.info(
                "get_extraction_comparisons: got %d rows for file_path=%r",
                len(results),
                file_path,
            )
            if results:
                logger.debug(
                    "get_extraction_comparisons: first row document_path=%r label=%r",
                    results[0].get("document_path"),
                    results[0].get("label"),
                )
            return [dict(row) for row in results]
        except Exception as e:
            logger.error(
                "get_extraction_comparisons: query failed for file_path=%r: %s",
                file_path,
                e,
                exc_info=True,
            )
            raise

    # =========================================================================
    # EXTRACTION REVIEW OPERATIONS
    # =========================================================================

    def upsert_extraction_review(
        self,
        document_id: str,
        reviewer_email: str,
        verdict: str,
        reasoning: Optional[str] = None,
        is_automated: bool = False,
        corrections: Optional[Dict[str, str]] = None,
    ) -> Dict[str, Any]:
        # One row per document (shared-review model): any reviewer's latest
        # verdict overwrites the prior one. `id` is preserved across
        # ON CONFLICT UPDATE so CDC emits an UPDATE on the same PK.
        # `corrections` is the JSONB map of inline edits the reviewer made
        # to extracted field values, keyed by parseIdentifiers id:<idx>.
        corrections_json = json.dumps(corrections) if corrections else None
        query = """
            INSERT INTO public.document_extraction_reviews
                (document_id, reviewer_email, verdict, reasoning,
                 is_automated, corrections)
            VALUES (%s, %s, %s, %s, %s, %s::jsonb)
            ON CONFLICT (document_id) DO UPDATE
                SET reviewer_email = EXCLUDED.reviewer_email,
                    verdict        = EXCLUDED.verdict,
                    reasoning      = EXCLUDED.reasoning,
                    is_automated   = EXCLUDED.is_automated,
                    corrections    = EXCLUDED.corrections
            RETURNING id, document_id, reviewer_email,
                      verdict, reasoning, is_automated, corrections,
                      created_at, updated_at
        """
        results = self._execute_query(
            query,
            (
                document_id,
                reviewer_email,
                verdict,
                reasoning,
                is_automated,
                corrections_json,
            ),
        )
        return dict(results[0])

    def get_extraction_review(self, document_id: str) -> Optional[Dict[str, Any]]:
        """Return the latest review on a document, regardless of reviewer.

        Shared-pool model: the most recent verdict wins. Used by the review
        panel to preload whatever the last reviewer decided.
        """
        query = """
            SELECT id, document_id, reviewer_email,
                   verdict, reasoning, is_automated, corrections,
                   created_at, updated_at
            FROM public.document_extraction_reviews
            WHERE document_id = %s
            ORDER BY updated_at DESC
            LIMIT 1
        """
        results = self._execute_query(query, (document_id,))
        return dict(results[0]) if results else None

    # =========================================================================
    # REVIEWER NOTEPAD OPERATIONS
    # =========================================================================

    def get_document_notes(
        self, document_id: str, user_email: str
    ) -> Optional[Dict[str, Any]]:
        """Return the reviewer's private notepad for one document, or None.

        Notes are per (document, reviewer): the notepad is a personal scratch
        space, distinct from the shared, single-row review verdict.
        """
        query = """
            SELECT document_id, user_email, note_text, updated_at
            FROM public.document_notes
            WHERE document_id = %s AND user_email = %s
        """
        results = self._execute_query(query, (document_id, user_email))
        return dict(results[0]) if results else None

    def upsert_document_notes(
        self, document_id: str, user_email: str, note_text: str
    ) -> Dict[str, Any]:
        """Create or replace the reviewer's notepad text for one document.

        One row per (document_id, user_email). The client sends the full text
        (debounced autosave), so this is a straight replace, not an append.
        """
        query = """
            INSERT INTO public.document_notes
                (document_id, user_email, note_text)
            VALUES (%s, %s, %s)
            ON CONFLICT (document_id, user_email) DO UPDATE
                SET note_text  = EXCLUDED.note_text,
                    updated_at = NOW()
            RETURNING document_id, user_email, note_text, updated_at
        """
        results = self._execute_query(query, (document_id, user_email, note_text))
        return dict(results[0])

    # =========================================================================
    # REVIEW DRAFT OPERATIONS (unsubmitted autosave)
    #
    # One row per (document, reviewer) holding the in-progress review: verdict,
    # reasoning and the inline field corrections. Deliberately NOT a status
    # column on document_extraction_reviews -- that table feeds the change feed
    # into silver/gold, where silver_reviews.sql constrains the verdict
    # vocabulary that a half-filled draft violates. See migration
    # 20260930_000037.
    #
    # Deleted on submit, so a draft only ever represents work that has not been
    # committed to the shared review row.
    # =========================================================================

    def get_review_draft(
        self, document_id: str, user_email: str
    ) -> Optional[Dict[str, Any]]:
        """Return the reviewer's unsubmitted draft for one document, or None."""
        query = """
            SELECT document_id, user_email, verdict, reasoning,
                   corrections, updated_at
            FROM public.review_drafts
            WHERE document_id = %s AND user_email = %s
        """
        results = self._execute_query(query, (document_id, user_email))
        return dict(results[0]) if results else None

    def upsert_review_draft(
        self,
        document_id: str,
        user_email: str,
        verdict: Optional[str] = None,
        reasoning: Optional[str] = None,
        corrections: Optional[Dict[str, str]] = None,
    ) -> Dict[str, Any]:
        """Create or replace the reviewer's draft for one document.

        A straight replace, not a merge: the client always sends the whole draft
        (debounced autosave of the full form), exactly like the notepad. Last
        write wins, which is proportionate -- the row is keyed per reviewer, so
        the only realistic conflict is one reviewer in two tabs.

        `corrections` defaults to an empty object rather than NULL so a caller
        never has to distinguish "no corrections" from "column unset".
        """
        corrections_json = json.dumps(corrections or {})
        query = """
            INSERT INTO public.review_drafts
                (document_id, user_email, verdict, reasoning, corrections)
            VALUES (%s, %s, %s, %s, %s::jsonb)
            ON CONFLICT (document_id, user_email) DO UPDATE
                SET verdict     = EXCLUDED.verdict,
                    reasoning   = EXCLUDED.reasoning,
                    corrections = EXCLUDED.corrections,
                    updated_at  = NOW()
            RETURNING document_id, user_email, verdict, reasoning,
                      corrections, updated_at
        """
        results = self._execute_query(
            query,
            (document_id, user_email, verdict, reasoning, corrections_json),
        )
        return dict(results[0])

    def list_review_draft_ids(self, user_email: str) -> list:
        """Document ids this reviewer has an unsubmitted draft for.

        Ids only, not the drafts themselves: this backs a badge in the document
        list, which needs to know THAT a draft exists, not what is in it. One
        small query beats N per-row fetches.
        """
        query = """
            SELECT document_id
            FROM public.review_drafts
            WHERE user_email = %s
        """
        results = self._execute_query(query, (user_email,))
        return [str(r["document_id"]) for r in results]

    def delete_review_draft(self, document_id: str, user_email: str) -> bool:
        """Drop the draft for one (document, reviewer). True if a row went.

        Called after a successful submit: once the verdict is on the shared
        review row, a lingering draft would take precedence over it on reload
        and resurrect the pre-submit state.
        """
        query = """
            DELETE FROM public.review_drafts
            WHERE document_id = %s AND user_email = %s
            RETURNING document_id
        """
        results = self._execute_query(query, (document_id, user_email))
        return bool(results)

    # =========================================================================
    # AGENT REVIEW PROPOSAL OPERATIONS
    #
    # Append-only: every proposal the agent made on a held document, and what
    # the reviewer did with it. Writes live here (the reviewer app owns the
    # review path and the audit identity); the agent app only reads.
    # =========================================================================

    def insert_review_proposal(
        self,
        document_id: str,
        review_reason: str,
        resolution: str,
        source: str,
        field_name: Optional[str] = None,
        correction_key: Optional[str] = None,
        observed_value: Optional[str] = None,
        proposed_value: Optional[str] = None,
        rationale: Optional[str] = None,
        candidates: Optional[List[Dict[str, Any]]] = None,
        model: Optional[str] = None,
        withheld: bool = False,
        supersede_pending: bool = False,
    ) -> Dict[str, Any]:
        """Record one proposal. Never updates an existing row (the supersede
        below changes only other rows' disposition).

        A ``not_resolvable`` proposal is the agent declining, so it carries no
        value — the table's ck_review_proposals_no_value_when_unresolvable
        constraint enforces that, and this drops any value a caller passed
        rather than letting the insert fail. That keeps a bad prompt from
        turning into a 500 on the reviewer's screen while still making it
        impossible to store a guessed member ID.

        supersede_pending: first mark the target's pending proposals
        superseded, so one target keeps one pending card. The lock, that
        UPDATE and this INSERT are one transaction on one connection: a second
        create for the same target waits at the lock until this one commits,
        then supersedes this row. Nothing else serializes them (no unique
        index), and the route runs them on parallel DB threads.
        """
        if resolution == "not_resolvable":
            proposed_value = None
        candidates_json = json.dumps(candidates) if candidates else None
        query = """
            INSERT INTO public.document_review_proposals
                (document_id, review_reason, resolution, source, field_name,
                 correction_key, observed_value, proposed_value, rationale,
                 candidates, model, withheld, disposition)
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s::jsonb, %s, %s, %s)
            RETURNING id, document_id, review_reason, resolution, source,
                      field_name, correction_key, observed_value,
                      proposed_value, rationale, candidates, model, withheld,
                      disposition, proposed_at
        """
        results = self._execute_query(
            query,
            (
                document_id,
                review_reason,
                resolution,
                source,
                field_name,
                correction_key,
                observed_value,
                proposed_value,
                rationale,
                candidates_json,
                model,
                withheld,
                # A refusal is already dispositioned: there is nothing for the
                # reviewer to accept or reject, so it is not left 'pending'
                # cluttering the queue.
                "declined" if resolution == "not_resolvable" else "pending",
            ),
            before=(
                (
                    (
                        _PROPOSAL_TARGET_LOCK_SQL,
                        (proposal_target_lock_key(document_id, correction_key),),
                    ),
                    _supersede_pending_sql(document_id, correction_key),
                )
                if supersede_pending
                else ()
            ),
        )
        return dict(results[0])

    def list_review_proposals(
        self,
        document_id: str,
        include_withheld: bool = False,
        pending_only: bool = False,
    ) -> List[Dict[str, Any]]:
        """Proposals on one document, newest first.

        ``include_withheld`` defaults to False so the reviewer-facing paths
        cannot accidentally show a control-slice proposal and invalidate the
        comparison it exists for. Analytics passes True.
        """
        conditions = ["document_id = %s"]
        params: List[Any] = [document_id]
        if not include_withheld:
            conditions.append("withheld = FALSE")
        if pending_only:
            conditions.append("disposition = 'pending'")
        query = f"""
            SELECT id, document_id, review_reason, resolution, source,
                   field_name, correction_key, observed_value, proposed_value,
                   rationale, candidates, model, withheld, disposition,
                   disposition_at, disposition_by, human_value, proposed_at
            FROM public.document_review_proposals
            WHERE {" AND ".join(conditions)}
            ORDER BY proposed_at DESC
        """
        return [dict(r) for r in (self._execute_query(query, tuple(params)) or [])]

    def set_proposal_disposition(
        self,
        proposal_id: str,
        disposition: str,
        disposition_by: str,
        human_value: Optional[str] = None,
    ) -> Optional[Dict[str, Any]]:
        """Record what the reviewer did with a proposal.

        Only a still-pending proposal can be dispositioned, so a double-click
        or a replayed request cannot overwrite an 'accepted' with a 'rejected'
        (or restamp the timestamp the turnaround metric is built on). Returns
        None when nothing was pending, which callers surface as 409.
        """
        query = """
            UPDATE public.document_review_proposals
               SET disposition    = %s,
                   disposition_at = NOW(),
                   disposition_by = %s,
                   human_value    = %s
             WHERE id = %s AND disposition = 'pending'
            RETURNING id, document_id, review_reason, resolution,
                      correction_key, proposed_value, disposition,
                      disposition_at, disposition_by, human_value
        """
        results = self._execute_query(
            query, (disposition, disposition_by, human_value, proposal_id)
        )
        return dict(results[0]) if results else None

    def supersede_pending_proposals(
        self, document_id: str, correction_key: Optional[str]
    ) -> int:
        """Mark still-pending proposals for the same target as superseded.

        A second proposal for the same field should not leave two pending rows
        competing for one Approve button. Scoped to the correction_key when
        there is one; a keyless proposal (a verdict, or a refusal) supersedes
        only other keyless ones.

        On its own this is a separate transaction from any insert. The
        create-proposal route uses insert_review_proposal(supersede_pending=
        True) instead, which runs both under the target's lock.
        """
        query, params = _supersede_pending_sql(document_id, correction_key)
        self._execute_query(query, params, fetch=False)
        return 0

    def reconcile_accepted_proposals(
        self, document_id: str, corrections: Optional[Dict[str, str]]
    ) -> int:
        """Reclassify accepted proposals the reviewer then changed.

        Approving a card writes the proposed value into the correction form, but
        the reviewer can still edit it before submitting. Counting that as a
        plain 'accepted' overstates agreement — the interesting signal is
        exactly that the human kept the agent's finding but not its answer.

        Called at review submit, when the final values are known. Compares each
        accepted proposal's value against what was actually submitted for its
        correction_key and flips the differing ones to 'modified', recording
        what the reviewer used. Not pending-gated (unlike
        set_proposal_disposition) because this is a deliberate
        accepted -> modified transition.
        """
        if not corrections:
            return 0
        rows = self._execute_query(
            """
            SELECT id, correction_key, proposed_value
            FROM public.document_review_proposals
            WHERE document_id = %s
              AND disposition = 'accepted'
              AND correction_key IS NOT NULL
            """,
            (document_id,),
        )
        changed = 0
        for row in rows or []:
            key = row.get("correction_key")
            if key not in corrections:
                continue
            final = corrections.get(key)
            if final == row.get("proposed_value"):
                continue
            self._execute_query(
                """
                UPDATE public.document_review_proposals
                   SET disposition = 'modified', human_value = %s
                 WHERE id = %s AND disposition = 'accepted'
                """,
                (final, row.get("id")),
                fetch=False,
            )
            changed += 1
        return changed

    def lookup_documents_for_triage(
        self, file_paths: List[str]
    ) -> List[Dict[str, Any]]:
        """Resolve the given gold document_paths to live Lakebase documents.

        Drives the triage job. Returns one row per path that has a live
        (not-deleted) document, carrying `has_proposal` so the caller can tell
        "already triaged" apart from "no Lakebase row at all" — a path missing
        from the result is the latter.

        Scoped to the paths the caller actually cares about, rather than the
        N newest documents: the previous version took a bare `limit` and the job
        passed `max_docs * 4`, so it returned a WINDOW of recent documents and
        intersected it with the held set by path. Once the corpus outgrew that
        window the two sets stopped overlapping, every held document fell through
        the not-found branch, and the run reported "skipped_already_triaged" for
        all of them and wrote zero proposals — silently, with a SUCCESS state.
        Measured on a 1,997-document dev corpus: max_docs=50 gave a 200-row
        window and triaged 0 of 50.
        """
        if not file_paths:
            return []
        placeholders = ",".join(["%s"] * len(file_paths))
        query = f"""
            SELECT d.id AS document_id, d.document_name, d.file_path,
                   EXISTS (
                       SELECT 1 FROM public.document_review_proposals p
                        WHERE p.document_id = d.id
                   ) AS has_proposal
            FROM public.medical_documents d
            WHERE d.deleted_at IS NULL
              AND d.file_path IN ({placeholders})
            ORDER BY d.created_at DESC
        """
        return [dict(r) for r in (self._execute_query(query, tuple(file_paths)) or [])]

    # =========================================================================
    # CONVERSATION OPERATIONS (Chat Agent Memory)
    # =========================================================================

    def insert_conversation_message(
        self,
        conversation_id: str,
        user_email: str,
        document_id: Optional[str],
        title: Optional[str],
        role: str,
        content: str,
        tool_calls: Optional[str] = None,
        trace_id: Optional[str] = None,
    ) -> str:
        params = (
            conversation_id,
            user_email,
            document_id,
            title,
            role,
            content,
            tool_calls,
            trace_id,
        )
        result = self._execute_query(_INSERT_CONVERSATION_MESSAGE_SQL, params)
        return str(result[0]["id"])

    def conversation_has_other_owner(
        self, conversation_id: str, user_email: str
    ) -> bool:
        """True when conversation_id already has rows under a different user_email.

        The /copilotkit relay refuses such a thread before inserting or
        forwarding: the agent loads any threadId it is given. Emails are
        compared case-insensitively, so one reviewer whose header casing changes
        is not locked out of their own conversation. The conversation_id filter
        uses idx_conversations_conv.
        """
        query = """
            SELECT 1
            FROM public.conversations
            WHERE conversation_id = %s AND lower(user_email) <> lower(%s)
            LIMIT 1
        """
        return bool(self._execute_query(query, (conversation_id, user_email)))

    def conversation_belongs_to(self, conversation_id: str, user_email: str) -> bool:
        """True when conversation_id has rows under exactly this user_email.

        DELETE /conversations/{id} checks this before any cleanup. The
        email match is exact, the same as delete_conversation's, so the check
        never passes for rows the reviewer DELETE would then leave behind.
        """
        query = """
            SELECT 1
            FROM public.conversations
            WHERE conversation_id = %s AND user_email = %s
            LIMIT 1
        """
        return bool(self._execute_query(query, (conversation_id, user_email)))

    def trace_owner_conversation(self, trace_id: str, user_email: str) -> Optional[str]:
        """The conversation_id of one of user_email's rows carrying trace_id, or None.

        POST /chat/feedback relays a thumbs only for a trace on one of the
        caller's own rows. None means no such row, whether the trace is
        unknown or someone else's: one query, one answer for both. Emails
        compare case-insensitively, as in conversation_has_other_owner. The
        trace_id filter uses idx_conversations_trace_id.
        """
        query = """
            SELECT conversation_id
            FROM public.conversations
            WHERE trace_id = %s AND lower(user_email) = lower(%s)
            LIMIT 1
        """
        rows = self._execute_query(query, (trace_id, user_email))
        return str(rows[0]["conversation_id"]) if rows else None

    def conversation_has_trace(self, conversation_id: str, trace_id: str) -> bool:
        """True when a row of conversation_id already carries trace_id.

        The /copilotkit relay asks this before it stores a turn's trace id
        taken from STATE_SNAPSHOT: a snapshot id already on an earlier
        row is the previous turn's, left in the checkpointed state.
        """
        return bool(
            self._execute_query(
                _CONVERSATION_HAS_TRACE_SQL, (conversation_id, trace_id)
            )
        )

    def get_conversation_history(
        self, conversation_id: str, user_email: str
    ) -> List[Dict[str, Any]]:
        query = """
            SELECT message_role, message_content, tool_calls, trace_id, created_at
            FROM public.conversations
            WHERE conversation_id = %s AND user_email = %s
            ORDER BY created_at ASC
        """
        results = self._execute_query(query, (conversation_id, user_email))
        return [dict(row) for row in results]

    def list_conversations(
        self, user_email: str, document_id: Optional[str] = None
    ) -> List[Dict[str, Any]]:
        query = """
            SELECT
                conversation_id,
                MAX(title) AS title,
                MAX(document_id::text)::uuid AS document_id,
                COUNT(*) AS message_count,
                MAX(created_at) AS updated_at
            FROM public.conversations
            WHERE user_email = %s
        """
        params: list = [user_email]

        if document_id:
            query += " AND document_id = %s"
            params.append(document_id)

        query += " GROUP BY conversation_id ORDER BY updated_at DESC"
        results = self._execute_query(query, tuple(params))
        return [dict(row) for row in results]

    def delete_conversation(self, conversation_id: str, user_email: str) -> int:
        query = """
            DELETE FROM public.conversations
            WHERE conversation_id = %s AND user_email = %s
        """
        return self._execute_query(query, (conversation_id, user_email), fetch=False)

    def log_conversation_deletion(
        self,
        conversation_id: str,
        user_email: str,
        agent_cleanup_status: str,
        reviewer_rowcount: int = 0,
        error_detail: Optional[str] = None,
    ) -> None:
        """Insert an audit row for a cascade-delete attempt.

        Writes both success and failure paths so the table doubles as a HIPAA
        §164.312(b) audit trail and a retry surface (a 'failed' row means the
        agent-side cleanup errored and the reviewer row was intentionally
        preserved for retry).
        """
        query = """
            INSERT INTO public.conversation_deletions
              (conversation_id, user_email, agent_cleanup_status,
               reviewer_rowcount, error_detail)
            VALUES (%s, %s, %s, %s, %s)
        """
        self._execute_query(
            query,
            (
                conversation_id,
                user_email,
                agent_cleanup_status,
                reviewer_rowcount,
                error_detail,
            ),
            fetch=False,
        )
