"""No upstream error text reaches the browser through the agent relays.

  - /api/copilotkit (routes/chat.py): when the agent, or the Apps proxy in front
    of it, answers a run with a status of 300 or more, the relay sends one AG-UI
    RUN_ERROR frame, {type, message, code}, whose message is the fixed
    AGENT_RELAY_ERROR_DETAIL. The upstream body goes to the server log
    only, cut to 300 chars. frontend/src/api/chatApi.test.jsx feeds the same
    bytes (frontend/src/api/fixtures/relay_run_error_503.json) to the real
    @ag-ui/client, which shows the message in the chat's error bubble.
  - stream_from_agent (services/agent_client.py): a non-200 from /responses
    gives one error event with fixed content plus the status. The body goes to
    the module logger.

A 200 run is unchanged: the upstream's bytes, plus the durability frame.

These tests run the real route in a FastAPI app, against a fake agent (httpx
MockTransport), as tests/test_chat_stream_durability.py does.

Run from the repo root:
  python3 -m pytest reviewer_app/tests/test_agent_relay_error_text.py
"""

from __future__ import annotations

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
chat = agent_client = cd = httpx = fastapi = None

AGENT = "https://agent.example"

# Text that must never reach the browser: a marker, a server address, an
# exception class name and a traceback line.
MARKER = "N33-MARKER-7f3a"
LEAKS = (MARKER, "OperationalError", "Traceback", "10.0.0.5")
_LEAKY = (
    f"Traceback (most recent call last): psycopg.OperationalError: connection to "
    f"server at 10.0.0.5 failed {MARKER}"
)

# The relay's 503 frame, shared with the frontend test that runs it through the
# real @ag-ui/client.
RELAY_FIXTURE = os.path.join(
    _REVIEWER_DIR, "frontend", "src", "api", "fixtures", "relay_run_error_503.json"
)


def relay_error_bytes(status: int) -> bytes:
    """The exact bytes the browser gets for an upstream `status` of 300 or more."""
    return (
        b'data: {"type": "RUN_ERROR", "message": "The assistant could not be '
        b'reached. See the app logs.", "code": "agent_http_%d"}\n\n' % status
    )


HTML = "text/html; charset=utf-8"
TEXT = "text/plain"
JSON = "application/json"

# (name, status, content type, body, extra headers). Each body carries MARKER
# within its first 300 chars, so the log has it.
UPSTREAM_ERRORS = (
    ("500 JSON detail", 500, JSON, json.dumps({"detail": _LEAKY}).encode(), {}),
    (
        "422 pydantic list",
        422,
        JSON,
        json.dumps(
            {
                "detail": [
                    {
                        "type": "missing",
                        "loc": ["body", "runId"],
                        "msg": f"Field required {MARKER}",
                        "input": {"threadId": MARKER},
                    }
                ]
            }
        ).encode(),
        {},
    ),
    (
        "502 HTML page",
        502,
        HTML,
        f"<html><body><h1>502 Bad Gateway</h1><p>{_LEAKY}</p></body></html>".encode(),
        {},
    ),
    (
        "503 Envoy text",
        503,
        TEXT,
        (
            "upstream connect error or disconnect/reset before headers. reset "
            f"reason: connection failure, {_LEAKY}"
        ).encode(),
        {},
    ),
    ("504 text", 504, TEXT, f"upstream request timeout {_LEAKY}".encode(), {}),
    (
        "401 HTML",
        401,
        HTML,
        f"<html><title>Unauthorized</title>{_LEAKY}</html>".encode(),
        {},
    ),
    (
        "403 HTML",
        403,
        HTML,
        f"<html><title>Forbidden</title>{_LEAKY}</html>".encode(),
        {},
    ),
    (
        "302 redirect page",
        302,
        HTML,
        f'<html><a href="https://login.example/?e={MARKER}">moved</a></html>'.encode(),
        {"location": f"https://login.example/?e={MARKER}"},
    ),
    ("300 boundary", 300, TEXT, f"multiple choices {_LEAKY}".encode(), {}),
    (
        "an SSE content type",
        500,
        "text/event-stream",
        f"data: {_LEAKY}\n\n".encode(),
        {},
    ),
    (
        "non-UTF-8 bytes",
        500,
        TEXT,
        b"\xff\xfe\xc3\x28 " + _LEAKY.encode() + b" \x80\x81",
        {},
    ),
)


def frame(event: dict) -> bytes:
    return f"data: {json.dumps(event)}\n\n".encode()


RUN = [
    {"type": "RUN_STARTED", "threadId": "t-1", "runId": "r-1"},
    {"type": "TEXT_MESSAGE_START", "messageId": "m-1", "role": "assistant"},
    {"type": "TEXT_MESSAGE_CONTENT", "messageId": "m-1", "delta": "Hello"},
    {"type": "TEXT_MESSAGE_END", "messageId": "m-1"},
    {"type": "RUN_FINISHED", "threadId": "t-1", "runId": "r-1"},
]
HEALTHY = {
    "status": "healthy",
    "conversation_durability": {"state": "durable", "reason": None},
}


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
    global chat, agent_client, cd, httpx, fastapi
    if not _HAVE_DEPS:
        return
    _ISOLATION.start(purge_first_party=True)
    httpx = importlib.import_module("httpx")
    fastapi = importlib.import_module("fastapi")
    cd = importlib.import_module("services.conversation_durability")
    agent_client = importlib.import_module("services.agent_client")
    chat = importlib.import_module("routes.chat")


def tearDownModule():
    _ISOLATION.stop()


class FakeAgent:
    """/copilotkit and /responses answer `status` with `body`; /health is healthy."""

    def __init__(self, status=200, body=b"", content_type=TEXT, headers=None):
        self.status = status
        self.body = body
        self.content_type = content_type
        self.headers = headers or {}

    def handler(self, request):
        if request.url.path == "/health":
            return httpx.Response(200, json=HEALTHY)
        if request.url.path in ("/copilotkit", "/responses"):
            return httpx.Response(
                self.status,
                headers={"content-type": self.content_type, **self.headers},
                content=self.body,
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
def agent_at(agent: FakeAgent):
    """Point both relays at `agent` for the block; yields the real AsyncClient."""
    real_client = httpx.AsyncClient
    transport = httpx.MockTransport(agent.handler)
    with (
        mock.patch.object(chat.settings, "agent_app_url", AGENT),
        mock.patch.object(
            cd, "_get_auth_headers", lambda: {"Authorization": "Bearer t"}
        ),
        mock.patch.object(
            agent_client, "_get_auth_headers", lambda: {"Authorization": "t"}
        ),
        mock.patch("databricks.sdk.WorkspaceClient", _fake_workspace_client),
        mock.patch.object(
            httpx,
            "AsyncClient",
            lambda *a, **kw: real_client(*a, transport=transport, **kw),
        ),
    ):
        yield real_client


class _Captured(logging.Handler):
    """WARNING+ records of one module's logger. Unlike assertLogs, an empty
    capture doesn't fail on its own, so each test checks the browser's bytes
    first and the log after."""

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


@unittest.skipUnless(_HAVE_DEPS, "reviewer app dependencies not installed")
class TestTheCopilotkitRelaySendsFixedText(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        cd._probe.reset()
        self.addCleanup(cd._probe.reset)
        self.db = FakeDB()
        self.app = fastapi.FastAPI()
        self.app.include_router(chat.router, prefix="/api")
        self.app.dependency_overrides[chat.get_lakercm_db] = lambda: self.db

    async def _run(self, agent: FakeAgent):
        with agent_at(agent) as real_client:
            async with real_client(
                transport=httpx.ASGITransport(app=self.app), base_url="http://reviewer"
            ) as c:
                return await c.post(
                    "/api/copilotkit",
                    json=run_body(),
                    headers={"x-forwarded-email": "reviewer@example.com"},
                )

    def _assert_the_fixed_frame(self, resp, status: int):
        self.assertEqual(resp.status_code, 200)
        content = resp.content
        for leak in LEAKS:
            self.assertNotIn(leak.encode(), content, leak)
        self.assertNotIn(b"conversation_durability", content)
        # One `data:` frame and nothing after it: no `event:` line, and no
        # second frame (the client rejects any event after a RUN_ERROR).
        self.assertTrue(content.startswith(b"data: "), content)
        self.assertNotIn(b"event:", content)
        self.assertTrue(content.endswith(b"\n\n"), content)
        self.assertEqual(content.count(b"\n\n"), 1, "exactly one frame")
        data = json.loads(content[len(b"data: ") : -2])
        self.assertEqual(
            data,
            {
                "type": "RUN_ERROR",
                "message": chat.AGENT_RELAY_ERROR_DETAIL,
                "code": f"agent_http_{status}",
            },
        )
        # Exactly RunErrorEvent's type, message and code, all strings: the
        # client strips other keys with a warning each, and fails a non-string
        # code.
        self.assertEqual(set(data), {"type", "message", "code"})
        for key, value in data.items():
            self.assertIs(type(value), str, key)
        self.assertEqual(content, relay_error_bytes(status))

    async def test_no_upstream_body_reaches_the_browser(self):
        for name, status, ctype, body, headers in UPSTREAM_ERRORS:
            with self.subTest(upstream=name):
                cd._probe.reset()
                with captured(chat.__name__) as log:
                    resp = await self._run(FakeAgent(status, body, ctype, headers))
                self._assert_the_fixed_frame(resp, status)
                self.assertIn(MARKER, log.text)
                self.assertIn(f"agent relay: upstream returned {status}", log.text)

    async def test_an_empty_body_gets_the_same_frame(self):
        with captured(chat.__name__) as log:
            resp = await self._run(FakeAgent(502, b""))
        self._assert_the_fixed_frame(resp, 502)
        self.assertIn("agent relay: upstream returned 502: ''", log.text)

    async def test_the_log_keeps_only_the_first_300_chars(self):
        body = ("x" * 300 + MARKER).encode()
        with captured(chat.__name__) as log:
            resp = await self._run(FakeAgent(500, body))
        self._assert_the_fixed_frame(resp, 500)
        self.assertIn("x" * 300, log.text)
        self.assertNotIn(MARKER, log.text)

    async def test_the_frame_bytes(self):
        resp = await self._run(FakeAgent(503, _LEAKY.encode()))
        self.assertEqual(
            resp.content,
            b'data: {"type": "RUN_ERROR", "message": "The assistant could not be '
            b'reached. See the app logs.", "code": "agent_http_503"}\n\n',
        )

    async def test_the_frontend_test_feeds_the_same_bytes(self):
        # chatApi.test.jsx runs this fixture through the real @ag-ui/client, so
        # the relay's bytes and the client test's can't drift apart.
        with open(RELAY_FIXTURE, encoding="utf-8") as f:
            fixture = json.load(f)
        self.assertEqual(fixture["status"], 503)
        resp = await self._run(FakeAgent(503, _LEAKY.encode()))
        self.assertEqual(resp.content, fixture["frame"].encode("utf-8"))

    async def test_a_200_run_is_unchanged(self):
        sse = b"".join(frame(e) for e in RUN)
        resp = await self._run(FakeAgent(200, sse, "text/event-stream"))
        durability = frame(
            {
                "type": "CUSTOM",
                "name": "conversation_durability",
                "value": {"state": "durable", "reason": None},
            }
        )
        self.assertEqual(
            resp.content,
            frame(RUN[0]) + durability + b"".join(frame(e) for e in RUN[1:]),
        )


@unittest.skipUnless(_HAVE_DEPS, "reviewer app dependencies not installed")
class TestStreamFromAgentSendsFixedText(unittest.IsolatedAsyncioTestCase):
    async def _events(self, agent: FakeAgent):
        with agent_at(agent):
            return [e async for e in agent_client.stream_from_agent([], {}, "c-1")]

    async def test_a_non_200_gives_fixed_content_and_the_status(self):
        cases = UPSTREAM_ERRORS + (
            ("201", 201, JSON, json.dumps({"detail": _LEAKY}).encode(), {}),
        )
        for name, status, ctype, body, headers in cases:
            with self.subTest(upstream=name):
                with captured(agent_client.__name__) as log:
                    events = await self._events(FakeAgent(status, body, ctype, headers))
                for leak in LEAKS:
                    self.assertNotIn(leak, repr(events), leak)
                self.assertEqual(
                    events,
                    [
                        {
                            "type": "error",
                            "content": f"Agent returned {status}. See the app logs.",
                        }
                    ],
                )
                self.assertIn(MARKER, log.text)

    async def test_a_200_is_unchanged(self):
        body = b'data: {"type": "token", "content": "ok"}\n\ndata: [DONE]\n\n'
        events = await self._events(FakeAgent(200, body, "text/event-stream"))
        self.assertEqual(events, [{"type": "token", "content": "ok"}])
