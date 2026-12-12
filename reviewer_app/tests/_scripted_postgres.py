"""A Postgres server on 127.0.0.1 that real libpq talks to, for client-deadline tests.

The bounded save tests (test_bounded_save_deadline.py) and the generic
query tests (test_query_deadline.py) share it. It speaks enough
of the protocol, simple and extended, for what LakeRCMDatabase sends, and it
can go quiet, answer late, run a statement slowly, or fail one, at a chosen
statement.
"""

from __future__ import annotations

import socket
import struct
import threading
import time

# A quiet server hangs up after this; a client with no deadline waits it out.
HOLD_S = 3.0


def _msg(tag: bytes, payload: bytes = b"") -> bytes:
    """One backend protocol message: tag, int32 length (itself included), payload."""
    return tag + struct.pack("!I", len(payload) + 4) + payload


def _error(sqlstate: str, message: str) -> bytes:
    fields = b"".join(
        code + value.encode() + b"\0"
        for code, value in (
            (b"S", "ERROR"),
            (b"V", "ERROR"),
            (b"C", sqlstate),
            (b"M", message),
        )
    )
    return _msg(b"E", fields + b"\0")


def _rows(column: str, values: list[str]) -> bytes:
    """RowDescription for one text column, then one DataRow per value."""
    desc = struct.pack("!H", 1) + column.encode() + b"\0"
    desc += struct.pack("!IhIhih", 0, 0, 25, -1, -1, 0)  # text, text format
    out = _msg(b"T", desc)
    for value in values:
        data = value.encode()
        out += _msg(b"D", struct.pack("!H", 1) + struct.pack("!i", len(data)) + data)
    return out


def _show_ms(ms: int) -> str:
    """statement_timeout as SHOW prints it: 5000 -> 5s, 500 -> 500ms."""
    if ms == 0:
        return "0"
    return f"{ms // 1000}s" if ms % 1000 == 0 else f"{ms}ms"


class _HungUp(Exception):
    pass


class _ScriptedPostgres:
    """A Postgres server on 127.0.0.1 that real libpq talks to.

    It answers what LakeRCMDatabase sends, in the simple or the extended
    protocol, whichever psycopg uses: the pool's ping (an empty query), the
    pool's session SET statement_timeout and SHOW statement_timeout, BEGIN,
    the savepoint steps, set_config, the conversations INSERT (one row id),
    the queries in `rows` (SELECT 1 by default), an UPDATE (3 rows), COMMIT
    and ROLLBACK. The first `fail_inserts` INSERTs get an ErrorResponse
    (check_violation), and the transaction is failed until a ROLLBACK TO, as on
    Postgres. A COMMIT of a failed transaction is answered ROLLBACK, as on
    Postgres.

    errors_on: {statement prefix: transaction status after the error}. Such a
    statement gets an ErrorResponse (query_canceled), and the ReadyForQuery
    after it carries that status: b"E" leaves the transaction open and failed,
    b"I" ends it (a COMMIT that fails, on Postgres).

    fail_once: {statement prefix: (sqlstate, message)}. The first statement
    that matches gets that error, once.

    silent_from: the first statement (flattened text; "" is the ping) that it
    doesn't answer. From there on that session gets no answer at all, while
    the server goes on reading, so the kernel ACKs every byte and
    tcp_user_timeout never fires: the peer the reviewer described. It hangs up
    after hold_s of quiet, so a client with no deadline fails late instead of
    hanging the run. silent_sessions: how many sessions, in the order they
    connected, go quiet there (None: every one).

    slow: {statement prefix: seconds the statement runs}. The session's
    statement_timeout, once a SET gave it one, ends it first, with Postgres's
    query_canceled error, as a live server does. reply_delay: {exact statement:
    seconds before its answer}.

    statements() has every statement but the ping and the session SETs, which
    each session keeps in its own "setup" list.
    """

    SSL_REQUEST, GSSENC_REQUEST = 80877103, 80877104

    def __init__(
        self,
        *,
        silent_from: str | None = None,
        silent_sessions: int | None = None,
        fail_inserts: int = 0,
        errors_on: dict[str, bytes] | None = None,
        fail_once: dict[str, tuple[str, str]] | None = None,
        rows: dict[str, tuple[str, list[str]]] | None = None,
        slow: dict[str, float] | None = None,
        reply_delay: dict[str, float] | None = None,
        hold_s: float = HOLD_S,
    ):
        self.silent_from = silent_from
        self.silent_sessions = silent_sessions
        self.fail_inserts = fail_inserts
        self.errors_on = dict(errors_on or {})
        self.fail_once = dict(fail_once or {})
        self.rows = {"SELECT 1": ("?column?", ["1"]), **(rows or {})}
        self.slow = dict(slow or {})
        self.reply_delay = dict(reply_delay or {})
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

    def statements(self) -> list[str]:
        """Every statement any session got, the ping and the session SETs
        left out, in order."""
        with self.lock:
            return [s for session in self.sessions for s in session["statements"]]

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
            with self.lock:
                session = {
                    "index": len(self.sessions),
                    "statements": [],
                    "setup": [],
                    "statement_timeout_ms": 0,
                    "status": b"I",
                    "silent": False,
                    "client_hung_up": False,
                }
                self.sessions.append(session)
            threading.Thread(
                target=self._serve, args=(sock, session), daemon=True
            ).start()

    def _serve(self, sock, session):
        reader = _Reader(sock)
        with sock:
            try:
                self._handshake(sock, reader)
                sock.settimeout(self.hold_s)
                parsed = None
                while True:
                    tag, body = reader.message()
                    if tag == b"X":
                        raise _HungUp
                    if tag == b"Q":
                        out = self._answer(session, body[:-1].decode(), extended=False)
                    elif tag == b"P":
                        _name, _, rest = body.partition(b"\0")
                        parsed = rest.partition(b"\0")[0].decode()
                        continue
                    elif tag == b"S":
                        out = self._answer(session, parsed or "", extended=True)
                        parsed = None
                    else:
                        continue  # Bind, Describe, Execute: answered at Sync
                    if out is not None:
                        sock.sendall(out)
            except _HungUp:
                with self.lock:
                    session["client_hung_up"] = True
            except OSError:  # hold_s of quiet (so this side hangs up), or a reset
                return

    def _answer(self, session, query: str, *, extended: bool) -> bytes | None:
        text = " ".join(query.split())
        with self.lock:
            if text == self.silent_from and (
                self.silent_sessions is None or session["index"] < self.silent_sessions
            ):
                session["silent"] = True
            if text.startswith("SET "):
                session["setup"].append(text)
            elif text:
                session["statements"].append(text)
            if session["silent"]:
                return None
            runs_s = next(
                (s for prefix, s in self.slow.items() if text.startswith(prefix)), 0.0
            )
            timeout_s = session["statement_timeout_ms"] / 1000
        delay = self.reply_delay.get(text, 0.0)
        cancelled = bool(runs_s and timeout_s and timeout_s < runs_s)
        delay += timeout_s if cancelled else runs_s
        if delay:
            time.sleep(delay)
        with self.lock:
            if cancelled:
                if session["status"] == b"T":
                    session["status"] = b"E"
                body = _error("57014", "canceling statement due to statement timeout")
            else:
                body = self._result(session, text)
        if extended and not body.startswith(b"E"):
            body = (
                _msg(b"1")
                + _msg(b"2")
                + (body if body[:1] == b"T" else _msg(b"n") + body)
            )
        elif extended:
            body = _msg(b"1") + _msg(b"2") + body
        return body + _msg(b"Z", session["status"])

    def _result(self, session, text: str) -> bytes:
        if not text:
            return _msg(b"I")  # EmptyQueryResponse: the pool's ping
        failed = session["status"] == b"E"
        if failed and not (text.startswith("ROLLBACK") or text == "COMMIT"):
            return _error("25P02", "current transaction is aborted")
        for prefix, (sqlstate, message) in list(self.fail_once.items()):
            if text.startswith(prefix):
                del self.fail_once[prefix]
                if session["status"] == b"T":
                    session["status"] = b"E"
                return _error(sqlstate, message)
        for prefix, status in self.errors_on.items():
            if text.startswith(prefix):
                session["status"] = status
                return _error("57014", "canceling statement due to user request")
        if text == "BEGIN":
            session["status"] = b"T"
            return _msg(b"C", b"BEGIN\0")
        if text.startswith("SAVEPOINT"):
            return _msg(b"C", b"SAVEPOINT\0")
        if text.startswith("RELEASE"):
            return _msg(b"C", b"RELEASE\0")
        if text.startswith("ROLLBACK TO"):
            session["status"] = b"T"
            return _msg(b"C", b"ROLLBACK\0")
        if text in ("COMMIT", "ROLLBACK"):
            session["status"] = b"I"
            tag = b"ROLLBACK" if failed else text.encode()
            return _msg(b"C", tag + b"\0")
        if text.startswith("SET statement_timeout = "):
            session["statement_timeout_ms"] = int(text.rsplit(" ", 1)[1])
            return _msg(b"C", b"SET\0")
        if text == "SHOW statement_timeout":
            value = _show_ms(session["statement_timeout_ms"])
            return _rows("statement_timeout", [value]) + _msg(b"C", b"SHOW\0")
        if text.startswith("SELECT set_config"):
            return _rows("set_config", ["300"]) + _msg(b"C", b"SELECT 1\0")
        if text.startswith("INSERT INTO public.conversations"):
            if self.fail_inserts > 0:
                self.fail_inserts -= 1
                session["status"] = b"E"
                return _error("23514", "new row violates check constraint")
            return _rows("id", ["7"]) + _msg(b"C", b"INSERT 0 1\0")
        if text in self.rows:
            column, values = self.rows[text]
            tag = f"SELECT {len(values)}".encode()
            return _rows(column, values) + _msg(b"C", tag + b"\0")
        if text.startswith("UPDATE"):
            return _msg(b"C", b"UPDATE 3\0")
        return _error("42601", f"the scripted server doesn't know: {text}")

    def _handshake(self, sock, reader):
        while True:
            body = reader.untagged()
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
        out += _msg(b"Z", b"I")
        sock.sendall(out)


class _Reader:
    """Frontend messages off a socket."""

    def __init__(self, sock):
        self._sock = sock
        self._buf = b""

    def _exact(self, n: int) -> bytes:
        while len(self._buf) < n:
            chunk = self._sock.recv(65536)
            if not chunk:
                raise _HungUp
            self._buf += chunk
        out, self._buf = self._buf[:n], self._buf[n:]
        return out

    def untagged(self) -> bytes:
        (length,) = struct.unpack("!I", self._exact(4))
        return self._exact(length - 4)

    def message(self) -> tuple[bytes, bytes]:
        tag = self._exact(1)
        return tag, self.untagged()
