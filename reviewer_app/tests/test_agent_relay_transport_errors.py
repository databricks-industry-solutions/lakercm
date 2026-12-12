"""A transport error on the agent relay ends the chat stream readably.

/api/copilotkit (routes/chat.py stream_upstream) has sent the browser its 200
before it opens the agent's stream. An httpx transport error (the agent
unreachable, a read timeout, the agent's stream cut mid-turn) must be caught
and end the stream readably. Uncaught, uvicorn drops the connection mid-body
and the chat bubble shows the browser's own "network error" in place of any
partial answer. What the relay does:

  - if the run hasn't ended, the relay forwards only the complete upstream
    events it already had, then exactly one AG-UI RUN_ERROR frame,
    {type, message, code}, all strings, and the body ends cleanly;
  - if the upstream's RUN_FINISHED or a RUN_ERROR already went out, nothing is
    added;
  - one WARNING line names the exception class, the code and the count of
    events forwarded. The exception's text (a URL, a host) is never logged and
    never sent.

Codes: agent_unreachable (no upstream response) keeps AGENT_RELAY_ERROR_DETAIL;
agent_timeout and agent_stream_cut use AGENT_STREAM_STOPPED_DETAIL.

frontend/src/api/chatApi.transport.test.jsx feeds the same bytes
(frontend/src/api/fixtures/relay_stream_cut.json) to the real @ag-ui/client and
to both chat surfaces.

These tests run the real route in a FastAPI app through httpx ASGITransport,
against a fake agent (httpx MockTransport), as
tests/test_agent_relay_error_text.py does. Without that handling, the
exception reaches the test client, so every case that expects a frame fails.

Run from the repo root:
  python3 -m pytest reviewer_app/tests/test_agent_relay_transport_errors.py
"""

from __future__ import annotations

import asyncio
import contextlib
import importlib
import importlib.util
import json
import logging
import os
import sys
import unittest
from types import SimpleNamespace
from unittest import mock

_REVIEWER_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REVIEWER_DIR not in sys.path:
    sys.path.insert(0, _REVIEWER_DIR)

from tests._fake_conversations import FakePostgres  # noqa: E402
from tests._isolation import IsolatedModules  # noqa: E402

_HAVE_DEPS = all(
    importlib.util.find_spec(m) is not None
    for m in ("httpx", "fastapi", "databricks.sdk", "psycopg", "pydantic_settings")
)

_ISOLATION = IsolatedModules()
chat = cd = httpx = fastapi = None

AGENT = "https://agent.example"

# Text an exception may carry that must reach neither the browser nor the log.
SENTINEL = "N36-SENTINEL-9c1e https://agent.internal.example:8443/copilotkit"

# The relay's cut-mid-turn bytes, shared with the frontend test that runs them
# through the real @ag-ui/client and both chat surfaces.
CUT_FIXTURE = os.path.join(
    _REVIEWER_DIR, "frontend", "src", "api", "fixtures", "relay_stream_cut.json"
)

UNREACHABLE_TEXT = "The assistant could not be reached. See the app logs."
STOPPED_TEXT = "The assistant stopped before finishing. See the app logs."

RUN_STARTED = {"type": "RUN_STARTED", "threadId": "t-1", "runId": "r-1"}
TEXT_START = {"type": "TEXT_MESSAGE_START", "messageId": "m-1", "role": "assistant"}
TEXT_PART = {"type": "TEXT_MESSAGE_CONTENT", "messageId": "m-1", "delta": "Partial"}
TEXT_END = {"type": "TEXT_MESSAGE_END", "messageId": "m-1"}
RUN_FINISHED = {"type": "RUN_FINISHED", "threadId": "t-1", "runId": "r-1"}
UPSTREAM_RUN_ERROR = {"type": "RUN_ERROR", "message": "upstream text", "code": "x"}
HEALTHY = {
    "status": "healthy",
    "conversation_durability": {"state": "durable", "reason": None},
}


def frame(event: dict) -> bytes:
    return f"data: {json.dumps(event)}\n\n".encode()


DURABLE = frame(
    {
        "type": "CUSTOM",
        "name": "conversation_durability",
        "value": {"state": "durable", "reason": None},
    }
)


def run_error_bytes(message: str, code: str) -> bytes:
    """The exact bytes of the relay's RUN_ERROR frame."""
    return b'data: {"type": "RUN_ERROR", "message": "%s", "code": "%s"}\n\n' % (
        message.encode(),
        code.encode(),
    )


def run_body(thread="t-1"):
    return {
        "threadId": thread,
        "runId": "r-1",
        "messages": [{"id": "u-1", "role": "user", "content": "hello"}],
        "state": {},
        "tools": [],
        "context": [],
        "forwardedProps": {},
    }


def setUpModule():
    global chat, cd, httpx, fastapi
    if not _HAVE_DEPS:
        return
    _ISOLATION.start(purge_first_party=True)
    httpx = importlib.import_module("httpx")
    fastapi = importlib.import_module("fastapi")
    cd = importlib.import_module("services.conversation_durability")
    chat = importlib.import_module("routes.chat")


def tearDownModule():
    _ISOLATION.stop()


class FakeAgent:
    """/health is healthy. /copilotkit either raises `on_request` (no response
    at all), or answers `status` with `chunks`, then raises `then` mid-body."""

    def __init__(
        self,
        *,
        on_request=None,
        chunks=(),
        then=None,
        status=200,
        content_type="text/event-stream",
    ):
        self.on_request = on_request
        self.chunks = list(chunks)
        self.then = then
        self.status = status
        self.content_type = content_type

    async def _body(self):
        for c in self.chunks:
            yield c
        if self.then is not None:
            raise self.then

    def handler(self, request):
        if request.url.path == "/health":
            return httpx.Response(200, json=HEALTHY)
        if request.url.path == "/copilotkit":
            if self.on_request is not None:
                raise self.on_request
            return httpx.Response(
                self.status,
                headers={"content-type": self.content_type},
                content=self._body(),
            )
        return httpx.Response(404)


class FakeDB:
    def __init__(self):
        self.rows: list[dict] = []
        self.pg = FakePostgres(self)

    def insert_conversation_message(self, **kw):
        self.rows.append(kw)

    def bounded_transaction(self, gate):
        return self.pg.bounded_transaction(gate)

    def conversation_has_other_owner(self, conversation_id, user_email):
        return False

    def conversation_has_trace(self, conversation_id, trace_id):
        return False


def _fake_workspace_client(*a, **kw):
    return SimpleNamespace(
        config=SimpleNamespace(_header_factory=lambda: {"Authorization": "Bearer t"})
    )


@contextlib.contextmanager
def agent_at(agent: FakeAgent, relay_client=None):
    """Point the relay at `agent` for the block; yields the real AsyncClient.
    `relay_client`, a subclass of it, replaces the relay's own client."""
    real_client = httpx.AsyncClient
    relay_cls = relay_client or real_client
    transport = httpx.MockTransport(agent.handler)
    with (
        mock.patch.object(chat.settings, "agent_app_url", AGENT),
        mock.patch.object(
            cd, "_get_auth_headers", lambda: {"Authorization": "Bearer t"}
        ),
        mock.patch("databricks.sdk.WorkspaceClient", _fake_workspace_client),
        mock.patch.object(
            httpx,
            "AsyncClient",
            lambda *a, **kw: relay_cls(*a, transport=transport, **kw),
        ),
    ):
        yield real_client


def close_fails_client():
    """The relay's AsyncClient, failing with CloseError as it closes: after
    every byte of the upstream response has been read."""

    class CloseFails(httpx.AsyncClient):
        # Only the client that streamed the run fails: the durability probe's
        # /health client goes through the same patched class.
        streamed_a_run = False

        def stream(self, method, url, **kwargs):
            if str(url).endswith("/copilotkit"):
                self.streamed_a_run = True
            return super().stream(method, url, **kwargs)

        async def __aexit__(self, *exc_info):
            await super().__aexit__(*exc_info)
            if self.streamed_a_run:
                raise httpx.CloseError(SENTINEL)

    return CloseFails


class _Captured(logging.Handler):
    """WARNING+ records of one module's logger."""

    def __init__(self):
        super().__init__(logging.WARNING)
        self.records: list[logging.LogRecord] = []

    def emit(self, record):
        self.records.append(record)

    @property
    def text(self) -> str:
        return "\n".join(r.getMessage() for r in self.records)


@contextlib.contextmanager
def captured(module_name: str):
    log = logging.getLogger(module_name)
    handler, level = _Captured(), log.level
    log.addHandler(handler)
    log.setLevel(logging.WARNING)
    try:
        yield handler
    finally:
        log.removeHandler(handler)
        log.setLevel(level)


# (name, agent factory, code, message): every way the relay can fail before
# the agent's first event.
BEFORE_ANY_EVENT = (
    (
        "connect refused",
        lambda: FakeAgent(on_request=httpx.ConnectError(SENTINEL)),
        "agent_unreachable",
        UNREACHABLE_TEXT,
    ),
    (
        "connect timeout",
        lambda: FakeAgent(on_request=httpx.ConnectTimeout(SENTINEL)),
        "agent_unreachable",
        UNREACHABLE_TEXT,
    ),
    (
        "pool timeout",
        lambda: FakeAgent(on_request=httpx.PoolTimeout(SENTINEL)),
        "agent_unreachable",
        UNREACHABLE_TEXT,
    ),
    (
        "server disconnected without a response",
        lambda: FakeAgent(on_request=httpx.RemoteProtocolError(SENTINEL)),
        "agent_unreachable",
        UNREACHABLE_TEXT,
    ),
    (
        "read timeout waiting for the headers",
        lambda: FakeAgent(on_request=httpx.ReadTimeout(SENTINEL)),
        "agent_timeout",
        STOPPED_TEXT,
    ),
    (
        "write timeout sending the run",
        lambda: FakeAgent(on_request=httpx.WriteTimeout(SENTINEL)),
        "agent_timeout",
        STOPPED_TEXT,
    ),
    (
        "read timeout before the first event",
        lambda: FakeAgent(then=httpx.ReadTimeout(SENTINEL)),
        "agent_timeout",
        STOPPED_TEXT,
    ),
    (
        "read error before the first event",
        lambda: FakeAgent(then=httpx.ReadError(SENTINEL)),
        "agent_stream_cut",
        STOPPED_TEXT,
    ),
    (
        "peer closed before the first event",
        lambda: FakeAgent(then=httpx.RemoteProtocolError(SENTINEL)),
        "agent_stream_cut",
        STOPPED_TEXT,
    ),
)


@unittest.skipUnless(_HAVE_DEPS, "reviewer app dependencies not installed")
class TestATransportErrorEndsTheStreamReadably(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        cd._probe.reset()
        self.addCleanup(cd._probe.reset)
        self.db = FakeDB()
        self.app = fastapi.FastAPI()
        self.app.include_router(chat.router, prefix="/api")
        self.app.dependency_overrides[chat.get_lakercm_db] = lambda: self.db

    async def _run(self, agent: FakeAgent, relay_client=None):
        """The browser's whole response, and the relay's WARNING lines. Without the
        relay's frame the exception reaches this client instead."""
        cd._probe.reset()
        with (
            captured(chat.__name__) as log,
            agent_at(agent, relay_client) as real_client,
        ):
            async with real_client(
                transport=httpx.ASGITransport(app=self.app), base_url="http://reviewer"
            ) as c:
                resp = await c.post(
                    "/api/copilotkit",
                    json=run_body(),
                    headers={"x-forwarded-email": "reviewer@example.com"},
                )
        return resp, log

    def _assert_one_log_line(self, log, cls: str, code: str, events: int):
        self.assertEqual(len(log.records), 1, log.text)
        line = log.text
        self.assertIn(f"agent relay: {cls} from the agent ({code})", line)
        self.assertIn(f"after {events} event(s)", line)
        self.assertNotIn("N36-SENTINEL", line)
        self.assertNotIn("agent.internal.example", line)

    def _assert_ends_with_the_frame(self, content: bytes, message: str, code: str):
        self.assertNotIn(b"N36-SENTINEL", content)
        self.assertNotIn(b"agent.internal.example", content)
        last = content.rsplit(b"\n\n", 2)[-2] + b"\n\n"
        self.assertTrue(last.startswith(b"data: "), content)
        data = json.loads(last[len(b"data: ") : -2])
        # Exactly RunErrorEvent's type, message and code, all strings: the
        # client strips other keys with a warning each, and fails a non-string
        # code.
        self.assertEqual(set(data), {"type", "message", "code"})
        for key, value in data.items():
            self.assertIs(type(value), str, key)
        self.assertEqual(data, {"type": "RUN_ERROR", "message": message, "code": code})
        self.assertTrue(content.endswith(run_error_bytes(message, code)))
        self.assertEqual(content.count(b'"RUN_ERROR"'), 1, "exactly one RUN_ERROR")

    # -- before the agent's first event ----------------------------------------
    async def test_each_failure_before_any_event_gives_exactly_one_frame(self):
        for name, make, code, message in BEFORE_ANY_EVENT:
            with self.subTest(failure=name):
                agent = make()
                resp, log = await self._run(agent)
                self.assertEqual(resp.status_code, 200)
                # Only the frame: no upstream event came, so no durability
                # frame either (it goes right after RUN_STARTED).
                self.assertEqual(resp.content, run_error_bytes(message, code))
                self._assert_ends_with_the_frame(resp.content, message, code)
                cls = type(agent.on_request or agent.then).__name__
                self._assert_one_log_line(log, cls, code, 0)
                self.assertIn("RUN_ERROR sent", log.text)

    async def test_the_frame_bytes(self):
        resp, _ = await self._run(FakeAgent(on_request=httpx.ConnectError(SENTINEL)))
        self.assertEqual(
            resp.content,
            b'data: {"type": "RUN_ERROR", "message": "The assistant could not be '
            b'reached. See the app logs.", "code": "agent_unreachable"}\n\n',
        )
        resp, _ = await self._run(FakeAgent(then=httpx.ReadTimeout(SENTINEL)))
        self.assertEqual(
            resp.content,
            b'data: {"type": "RUN_ERROR", "message": "The assistant stopped before '
            b'finishing. See the app logs.", "code": "agent_timeout"}\n\n',
        )

    # -- mid-turn ---------------------------------------------------------------
    async def test_a_cut_after_k_events_gives_those_k_events_then_the_frame(self):
        events = [RUN_STARTED, TEXT_START, TEXT_PART]
        sse = b"".join(frame(e) for e in events)
        for cut, code in (
            (httpx.RemoteProtocolError, "agent_stream_cut"),
            (httpx.ReadError, "agent_stream_cut"),
            (httpx.ReadTimeout, "agent_timeout"),
        ):
            # Whole, in odd pieces, and a byte at a time: the same bytes out.
            for size in (len(sse), 7, 1):
                with self.subTest(cut=cut.__name__, chunk=size):
                    chunks = [sse[i : i + size] for i in range(0, len(sse), size)]
                    resp, log = await self._run(
                        FakeAgent(chunks=chunks, then=cut(SENTINEL))
                    )
                    self.assertEqual(
                        resp.content,
                        frame(RUN_STARTED)
                        + DURABLE
                        + frame(TEXT_START)
                        + frame(TEXT_PART)
                        + run_error_bytes(STOPPED_TEXT, code),
                    )
                    self._assert_ends_with_the_frame(resp.content, STOPPED_TEXT, code)
                    self._assert_one_log_line(log, cut.__name__, code, 3)

    async def test_a_cut_mid_event_never_forwards_the_unfinished_tail(self):
        tails = (
            b'data: {"type": "TEXT_MESSAGE_CONTENT", "messageId": "m-1", "del',
            # A whole line, but no blank line after it: still no event.
            frame(TEXT_END)[:-1],
            # A CR ends the bytes: CRLF or CR, which only the next byte decides.
            b'data: {"type": "TEXT_MESSAGE_END", "messageId": "m-1"}\n\r',
        )
        for tail in tails:
            with self.subTest(tail=tail[-12:]):
                resp, log = await self._run(
                    FakeAgent(
                        chunks=[frame(RUN_STARTED) + frame(TEXT_START) + tail],
                        then=httpx.RemoteProtocolError(SENTINEL),
                    )
                )
                self.assertEqual(
                    resp.content,
                    frame(RUN_STARTED)
                    + DURABLE
                    + frame(TEXT_START)
                    + run_error_bytes(STOPPED_TEXT, "agent_stream_cut"),
                )
                self.assertNotIn(tail, resp.content)
                self._assert_one_log_line(
                    log, "RemoteProtocolError", "agent_stream_cut", 2
                )

    async def test_the_frontend_test_feeds_the_same_bytes(self):
        # chatApi.transport.test.jsx runs this fixture through the real
        # @ag-ui/client and both chat surfaces, so the two can't drift apart.
        with open(CUT_FIXTURE, encoding="utf-8") as f:
            fixture = json.load(f)
        self.assertEqual(fixture["code"], "agent_stream_cut")
        cut = getattr(httpx, fixture["cut"])
        resp, _ = await self._run(
            FakeAgent(
                chunks=[frame(e) for e in fixture["upstream"]], then=cut(SENTINEL)
            )
        )
        self.assertEqual(resp.content, fixture["browser"].encode("utf-8"))
        self.assertIn(fixture["partial_text"].encode(), resp.content)

    # -- after the run ended ----------------------------------------------------
    async def test_a_cut_after_run_finished_adds_nothing(self):
        run = [RUN_STARTED, TEXT_START, TEXT_PART, TEXT_END, RUN_FINISHED]
        resp, log = await self._run(
            FakeAgent(
                chunks=[frame(e) for e in run], then=httpx.RemoteProtocolError(SENTINEL)
            )
        )
        self.assertEqual(
            resp.content,
            frame(RUN_STARTED) + DURABLE + b"".join(frame(e) for e in run[1:]),
        )
        self.assertNotIn(b"RUN_ERROR", resp.content)
        self._assert_one_log_line(log, "RemoteProtocolError", "agent_stream_cut", 5)
        self.assertIn("nothing added: the run had already ended", log.text)

    async def test_a_cut_after_an_upstream_run_error_adds_nothing(self):
        run = [RUN_STARTED, TEXT_START, UPSTREAM_RUN_ERROR]
        resp, log = await self._run(
            FakeAgent(chunks=[frame(e) for e in run], then=httpx.ReadTimeout(SENTINEL))
        )
        self.assertEqual(
            resp.content,
            frame(RUN_STARTED)
            + DURABLE
            + frame(TEXT_START)
            + frame(UPSTREAM_RUN_ERROR),
        )
        self.assertEqual(resp.content.count(b'"RUN_ERROR"'), 1)
        self._assert_one_log_line(log, "ReadTimeout", "agent_timeout", 3)
        self.assertIn("nothing added: the run had already ended", log.text)

    # -- the other paths --------------------------------------------------------
    async def test_a_part_sent_non_sse_body_gets_nothing_added(self):
        # A JSON body passes through as it is (test_chat_stream_durability.py);
        # an SSE frame appended to it would be neither JSON nor a stream.
        resp, log = await self._run(
            FakeAgent(
                chunks=[b'{"agents": ['],
                then=httpx.ReadError(SENTINEL),
                content_type="application/json",
            )
        )
        self.assertEqual(resp.content, b'{"agents": [')
        self._assert_one_log_line(log, "ReadError", "agent_stream_cut", 0)
        self.assertIn("nothing added: a non-SSE body was part sent", log.text)

    async def test_an_error_status_whose_body_read_fails_keeps_its_status(self):
        # The non-2xx path reads the body only to log it. If that
        # read fails, the status is still known: the frame stays
        # agent_http_<status>, and the log names the status and the class.
        for cls in (httpx.ReadError, httpx.ReadTimeout, httpx.RemoteProtocolError):
            with self.subTest(read_fails_with=cls.__name__):
                resp, log = await self._run(
                    FakeAgent(
                        status=502,
                        content_type="text/html",
                        chunks=[b"<html>"],
                        then=cls(SENTINEL),
                    )
                )
                self.assertEqual(resp.content, chat._relay_error_frame(502))
                self.assertNotIn(b"<html>", resp.content)
                self.assertEqual(len(log.records), 1, log.text)
                self.assertEqual(
                    log.text,
                    f"agent relay: upstream returned 502: (body unread: {cls.__name__})",
                )
                self.assertNotIn("N36-SENTINEL", log.text)

    async def test_a_cleanup_failure_after_an_unfinished_tail_drops_the_tail(self):
        # The upstream ends with bytes after its last blank line, then the
        # relay's client fails to close. The tail is held until cleanup
        # succeeds, so the RUN_ERROR can't land on the end of it (which the
        # client would read as one broken frame: a JSON syntax error).
        with open(CUT_FIXTURE, encoding="utf-8") as f:
            fixture = json.load(f)
        case = fixture["close_fails"]
        sse = b"".join(frame(e) for e in fixture["upstream"]) + case["tail"].encode()
        resp, log = await self._run(
            FakeAgent(chunks=[sse]), relay_client=close_fails_client()
        )
        self.assertEqual(resp.content, case["browser"].encode("utf-8"))
        self.assertNotIn(case["tail"].encode(), resp.content)
        # Every frame parses: the 3 events, the relay's durability frame, and
        # exactly one RUN_ERROR, last.
        self.assertTrue(resp.content.endswith(b"\n\n"))
        events = [
            json.loads(f[len(b"data: ") :]) for f in resp.content.split(b"\n\n") if f
        ]
        self.assertEqual(
            [e["type"] for e in events],
            [
                "RUN_STARTED",
                "CUSTOM",
                "TEXT_MESSAGE_START",
                "TEXT_MESSAGE_CONTENT",
                "RUN_ERROR",
            ],
        )
        self._assert_ends_with_the_frame(resp.content, STOPPED_TEXT, case["code"])
        self._assert_one_log_line(log, case["cut"], case["code"], 3)

    async def test_an_unfinished_tail_still_goes_out_after_a_clean_close(self):
        tail = b'data: {"type": "TEXT_MESSAGE_END", "messageId": "m-1"}'
        resp, log = await self._run(
            FakeAgent(chunks=[frame(RUN_STARTED) + frame(TEXT_START) + tail])
        )
        self.assertEqual(
            resp.content, frame(RUN_STARTED) + DURABLE + frame(TEXT_START) + tail
        )
        self.assertEqual(log.records, [])

    async def test_the_error_status_path_is_unchanged(self):
        resp, log = await self._run(
            FakeAgent(status=503, content_type="text/plain", chunks=[b"down"])
        )
        self.assertEqual(resp.content, chat._relay_error_frame(503))
        self.assertIn("agent relay: upstream returned 503: 'down'", log.text)

    async def test_nothing_follows_the_relays_own_error_frame(self):
        # The relay's frame is a RUN_ERROR too: a transport error after it (here,
        # while the relay's client closes) must not add a second one.
        resp, log = await self._run(
            FakeAgent(status=503, content_type="text/plain", chunks=[b"down"]),
            relay_client=close_fails_client(),
        )
        self.assertEqual(resp.content, chat._relay_error_frame(503))
        self.assertEqual(len(log.records), 2, log.text)
        self.assertIn("agent relay: upstream returned 503: 'down'", log.text)
        self.assertIn(
            "agent relay: CloseError from the agent (agent_stream_cut) after 0 "
            "event(s); nothing added: the run had already ended",
            log.text,
        )
        self.assertNotIn("N36-SENTINEL", log.text)

    async def test_a_200_run_is_unchanged(self):
        run = [RUN_STARTED, TEXT_START, TEXT_PART, TEXT_END, RUN_FINISHED]
        resp, log = await self._run(FakeAgent(chunks=[frame(e) for e in run]))
        self.assertEqual(
            resp.content,
            frame(RUN_STARTED) + DURABLE + b"".join(frame(e) for e in run[1:]),
        )
        self.assertEqual(log.records, [])

    async def test_an_error_that_is_not_a_transport_error_is_not_caught(self):
        # A bug is still a bug: only httpx.TransportError ends the stream with
        # the frame. asyncio.CancelledError (the browser went away) isn't one
        # either, so a disconnect still stops the relay as before.
        self.assertFalse(issubclass(asyncio.CancelledError, httpx.TransportError))
        with self.assertRaises(RuntimeError):
            await self._run(
                FakeAgent(chunks=[frame(RUN_STARTED)], then=RuntimeError(SENTINEL))
            )


@unittest.skipUnless(_HAVE_DEPS, "reviewer app dependencies not installed")
class TestTheCodeTable(unittest.TestCase):
    """The exception-to-code table in the PR body, pinned."""

    def test_every_transport_error_maps_to_one_of_the_three_codes(self):
        expected = {
            # (class, responded): code
            ("ConnectError", False): "agent_unreachable",
            ("ConnectTimeout", False): "agent_unreachable",
            ("PoolTimeout", False): "agent_unreachable",
            ("ReadTimeout", False): "agent_timeout",
            ("ReadTimeout", True): "agent_timeout",
            ("WriteTimeout", False): "agent_timeout",
            ("WriteTimeout", True): "agent_timeout",
            ("ReadError", False): "agent_unreachable",
            ("ReadError", True): "agent_stream_cut",
            ("RemoteProtocolError", False): "agent_unreachable",
            ("RemoteProtocolError", True): "agent_stream_cut",
            ("WriteError", False): "agent_unreachable",
            ("WriteError", True): "agent_stream_cut",
            ("CloseError", True): "agent_stream_cut",
            ("LocalProtocolError", False): "agent_unreachable",
            ("ProxyError", False): "agent_unreachable",
            ("UnsupportedProtocol", False): "agent_unreachable",
        }
        for (name, responded), code in expected.items():
            with self.subTest(exc=name, responded=responded):
                exc = getattr(httpx, name)("x")
                self.assertIsInstance(exc, httpx.TransportError)
                self.assertEqual(chat._transport_error_code(exc, responded), code)

    def test_each_code_has_its_fixed_text(self):
        self.assertEqual(
            chat.TRANSPORT_ERROR_MESSAGES,
            {
                "agent_unreachable": chat.AGENT_RELAY_ERROR_DETAIL,
                "agent_timeout": chat.AGENT_STREAM_STOPPED_DETAIL,
                "agent_stream_cut": chat.AGENT_STREAM_STOPPED_DETAIL,
            },
        )
        self.assertEqual(chat.AGENT_RELAY_ERROR_DETAIL, UNREACHABLE_TEXT)
        self.assertEqual(chat.AGENT_STREAM_STOPPED_DETAIL, STOPPED_TEXT)


if __name__ == "__main__":
    unittest.main()
