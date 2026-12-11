"""The chat stream's conversation_durability event (routes/chat.py proxy).

The /api/copilotkit proxy, which both chat surfaces use (the chat page's
streamChatAGUI and the in-document pane's streamReviewerAgent), adds one AG-UI
event to each run:

    data: {"type": "CUSTOM", "name": "conversation_durability",
           "value": {"state": ..., "reason": ...}}

right after the upstream's first RUN_STARTED frame: @ag-ui/client's
verifyEvents fails a run whose first event is anything else. Every state is
sent (durable and unknown too) so the UI can clear an earlier warning. Nothing
is added when the upstream errors, isn't SSE, or starts with anything but
RUN_STARTED, and the upstream's own bytes are never changed.

These tests run the real route in a FastAPI app, against a fake agent (httpx
MockTransport) that serves both /copilotkit and /health.

Run from reviewer_app/ as the working directory:
  python3 -m pytest tests/test_chat_stream_durability.py
"""

from __future__ import annotations

import asyncio
import importlib
import importlib.util
import json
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
chat = None
cd = None
httpx = None
fastapi = None

AGENT = "https://agent.example"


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


def frame(event: dict) -> bytes:
    return f"data: {json.dumps(event)}\n\n".encode()


def durability_frame(state: str, reason) -> bytes:
    return frame(
        {
            "type": "CUSTOM",
            "name": "conversation_durability",
            "value": {"state": state, "reason": reason},
        }
    )


RUN_STARTED = {"type": "RUN_STARTED", "threadId": "t-1", "runId": "r-1"}
REST_OF_RUN = [
    {"type": "TEXT_MESSAGE_START", "messageId": "m-1", "role": "assistant"},
    {"type": "TEXT_MESSAGE_CONTENT", "messageId": "m-1", "delta": "Hello"},
    {"type": "TEXT_MESSAGE_END", "messageId": "m-1"},
    {"type": "RUN_FINISHED", "threadId": "t-1", "runId": "r-1"},
]
A_RUN = b"".join(frame(e) for e in [RUN_STARTED, *REST_OF_RUN])

DEGRADED_HEALTH = {
    "status": "degraded",
    "conversation_durability": {
        "state": "ephemeral",
        "reason": "checkpointer_init_failed",
        "graphs": {"default": "memory"},
    },
}
HEALTHY = {
    "status": "healthy",
    "conversation_durability": {"state": "durable", "reason": None},
}
LEGACY_HEALTH = {"status": "healthy"}


def chat_page_body(thread="t-1"):
    """What streamChatAGUI posts (chatApi.js): no document scope."""
    return {
        "threadId": thread,
        "runId": "r-1",
        "messages": [{"id": "u-1", "role": "user", "content": "hello"}],
        "state": {},
        "tools": [],
        "context": [],
        "forwardedProps": {},
    }


def pane_body(thread="t-2"):
    """What streamReviewerAgent posts: the open document in forwardedProps."""
    body = chat_page_body(thread)
    body["forwardedProps"] = {"document_id": "doc-123"}
    return body


class FakeAgent:
    """The agent app: /copilotkit streams `sse`, /health returns `health`."""

    def __init__(
        self,
        health=None,
        sse: bytes = A_RUN,
        status=200,
        content_type="text/event-stream; charset=utf-8",
        chunk=None,
        health_waits_for_stream=False,
    ):
        self.health = health
        self.sse = sse
        self.status = status
        self.content_type = content_type
        self.chunk = chunk
        self.health_waits_for_stream = health_waits_for_stream
        self.stream_started = asyncio.Event()
        self.paths: list[str] = []
        self.upstream_bodies: list[bytes] = []

    async def _chunks(self):
        for i in range(0, len(self.sse), self.chunk):
            yield self.sse[i : i + self.chunk]
            await asyncio.sleep(0)

    async def handler(self, request):
        self.paths.append(request.url.path)
        if request.url.path == "/health":
            if self.health_waits_for_stream:
                # Answers only once the proxy has also opened the stream: a
                # proxy that fetched health first and connected after would
                # time out here.
                try:
                    await asyncio.wait_for(self.stream_started.wait(), 1.0)
                except asyncio.TimeoutError:
                    return httpx.Response(503)
            return httpx.Response(200, json=self.health)
        if request.url.path.startswith("/copilotkit"):
            self.stream_started.set()
            self.upstream_bodies.append(request.content)
            content = self._chunks() if self.chunk else self.sse
            return httpx.Response(
                self.status,
                headers={"content-type": self.content_type},
                content=content,
            )
        return httpx.Response(404)


class FakeDB:
    def __init__(self):
        self.rows: list[dict] = []
        # The turn's assistant rows go through the real bounded_transaction
        # on a fake connection to these rows.
        self.pg = FakePostgres(self)

    def insert_conversation_message(self, **kw):
        self.rows.append(kw)

    def bounded_transaction(self, gate):
        return self.pg.bounded_transaction(gate)

    def conversation_has_other_owner(self, conversation_id, user_email):
        return False  # thread ownership: tests/test_copilotkit_relay_identity.py

    def conversation_has_trace(self, conversation_id, trace_id):
        return False  # the snapshot fallback: tests/test_copilotkit_relay_identity.py


class _FakeWorkspaceClient:
    def __init__(self, *a, **kw):
        self.config = SimpleNamespace(
            _header_factory=lambda: {"Authorization": "Bearer test"}
        )


@unittest.skipUnless(_HAVE_DEPS, "reviewer app dependencies not installed")
class TestCopilotkitStreamDurability(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        cd._probe.reset()
        self.addCleanup(cd._probe.reset)
        self.db = FakeDB()
        self.app = fastapi.FastAPI()
        self.app.include_router(chat.router, prefix="/api")
        self.app.dependency_overrides[chat.get_lakercm_db] = lambda: self.db

    async def _call(self, agent: FakeAgent, body=None, method="POST", path=""):
        real_client = httpx.AsyncClient
        transport = httpx.MockTransport(agent.handler)
        with (
            mock.patch.object(chat.settings, "agent_app_url", AGENT),
            mock.patch.object(
                cd, "_get_auth_headers", lambda: {"Authorization": "Bearer test"}
            ),
            mock.patch("databricks.sdk.WorkspaceClient", _FakeWorkspaceClient),
            mock.patch.object(
                httpx,
                "AsyncClient",
                lambda *a, **kw: real_client(*a, transport=transport, **kw),
            ),
        ):
            async with real_client(
                transport=httpx.ASGITransport(app=self.app), base_url="http://reviewer"
            ) as c:
                kwargs = {"headers": {"x-forwarded-email": "reviewer@example.com"}}
                if body is not None:
                    kwargs["json"] = body
                return await c.request(method, f"/api/copilotkit{path}", **kwargs)

    # -- where the event goes, for every state ---------------------------------
    async def test_a_forced_checkpointer_failure_puts_ephemeral_right_after_run_started(
        self,
    ):
        resp = await self._call(FakeAgent(DEGRADED_HEALTH), chat_page_body())
        self.assertEqual(resp.status_code, 200)
        self.assertEqual(
            resp.content,
            frame(RUN_STARTED)
            + durability_frame("ephemeral", "checkpointer_init_failed")
            + b"".join(frame(e) for e in REST_OF_RUN),
        )

    async def test_durable_is_sent_too_so_the_ui_can_clear_a_warning(self):
        resp = await self._call(FakeAgent(HEALTHY), chat_page_body())
        self.assertEqual(
            resp.content,
            frame(RUN_STARTED)
            + durability_frame("durable", None)
            + b"".join(frame(e) for e in REST_OF_RUN),
        )

    async def test_an_older_agent_gives_unknown(self):
        resp = await self._call(FakeAgent(LEGACY_HEALTH), chat_page_body())
        self.assertIn(durability_frame("unknown", "agent_legacy"), resp.content)

    async def test_a_durable_without_a_reason_key_is_sent_as_invalid(self):
        bare = {"status": "healthy", "conversation_durability": {"state": "durable"}}
        resp = await self._call(FakeAgent(bare), chat_page_body())
        self.assertEqual(
            resp.content,
            frame(RUN_STARTED)
            + durability_frame("unknown", "invalid_agent_response")
            + b"".join(frame(e) for e in REST_OF_RUN),
        )

    async def test_the_agents_graphs_map_never_reaches_the_browser(self):
        resp = await self._call(FakeAgent(DEGRADED_HEALTH), chat_page_body())
        self.assertNotIn(b"graphs", resp.content)

    async def test_both_ui_surfaces_get_it_through_the_one_route(self):
        for name, body in (("chat page", chat_page_body()), ("pane", pane_body())):
            with self.subTest(surface=name):
                cd._probe.reset()
                agent = FakeAgent(DEGRADED_HEALTH)
                resp = await self._call(agent, body)
                events = [
                    json.loads(line[6:])
                    for line in resp.text.split("\n")
                    if line.startswith("data: ")
                ]
                self.assertEqual(events[0]["type"], "RUN_STARTED")
                self.assertEqual(
                    events[1],
                    {
                        "type": "CUSTOM",
                        "name": "conversation_durability",
                        "value": {
                            "state": "ephemeral",
                            "reason": "checkpointer_init_failed",
                        },
                    },
                )
                self.assertEqual(
                    [e["type"] for e in events].count("CUSTOM"), 1, "exactly once"
                )
                # The body the agent got is unchanged by this feature (the
                # proxy still injects user_email and keeps document_id).
                sent = json.loads(agent.upstream_bodies[0])
                self.assertEqual(
                    sent["forwardedProps"]["user_email"], "reviewer@example.com"
                )
                if name == "pane":
                    self.assertEqual(sent["forwardedProps"]["document_id"], "doc-123")

    async def test_the_turn_is_still_persisted(self):
        await self._call(FakeAgent(DEGRADED_HEALTH), chat_page_body())
        roles = [(r["role"], r["content"]) for r in self.db.rows]
        self.assertEqual(roles, [("user", "hello"), ("assistant", "Hello")])

    async def test_frames_split_across_chunks_still_get_it_after_the_whole_frame(self):
        for size in (1, 3, 7, 64):
            with self.subTest(chunk=size):
                cd._probe.reset()
                resp = await self._call(
                    FakeAgent(DEGRADED_HEALTH, chunk=size), chat_page_body()
                )
                self.assertEqual(
                    resp.content,
                    frame(RUN_STARTED)
                    + durability_frame("ephemeral", "checkpointer_init_failed")
                    + b"".join(frame(e) for e in REST_OF_RUN),
                )

    async def test_only_once_even_if_the_upstream_starts_a_second_run(self):
        sse = A_RUN + frame(RUN_STARTED) + frame(REST_OF_RUN[-1])
        resp = await self._call(FakeAgent(HEALTHY, sse=sse), chat_page_body())
        self.assertEqual(resp.content.count(b'"conversation_durability"'), 1)
        self.assertTrue(
            resp.content.endswith(frame(RUN_STARTED) + frame(REST_OF_RUN[-1]))
        )

    async def test_health_is_fetched_while_the_upstream_connects(self):
        agent = FakeAgent(DEGRADED_HEALTH, health_waits_for_stream=True)
        resp = await self._call(agent, chat_page_body())
        self.assertIn(
            durability_frame("ephemeral", "checkpointer_init_failed"), resp.content
        )

    # -- any valid SSE framing, forwarded byte for byte --------------------------
    async def _assert_after_first_frame(self, sse: bytes, first_frame: bytes, **kw):
        """`sse` comes back unchanged, plus the event right after `first_frame`."""
        cd._probe.reset()
        resp = await self._call(
            FakeAgent(DEGRADED_HEALTH, sse=sse, **kw), chat_page_body()
        )
        self.assertTrue(sse.startswith(first_frame))
        self.assertEqual(
            resp.content,
            first_frame
            + durability_frame("ephemeral", "checkpointer_init_failed")
            + sse[len(first_frame) :],
        )
        return resp

    async def test_data_without_the_space_still_gets_it(self):
        started = b"data:" + json.dumps(RUN_STARTED).encode() + b"\n\n"
        await self._assert_after_first_frame(
            started + A_RUN[len(frame(RUN_STARTED)) :], started
        )

    async def test_run_started_split_over_several_data_lines_still_gets_it(self):
        started = (
            b'data: {"type":\n'
            b'data:  "RUN_STARTED",\n'
            b'data: "threadId": "t-1", "runId": "r-1"}\n'
            b"\n"
        )
        await self._assert_after_first_frame(
            started + A_RUN[len(frame(RUN_STARTED)) :], started
        )

    async def test_crlf_and_cr_line_endings_are_kept_byte_for_byte(self):
        for name, eol in (("CRLF", b"\r\n"), ("CR", b"\r"), ("LF", b"\n")):
            sse = b"".join(
                b"data: " + json.dumps(e).encode() + eol + eol
                for e in [RUN_STARTED, *REST_OF_RUN]
            )
            first = b"data: " + json.dumps(RUN_STARTED).encode() + eol + eol
            for chunk in (None, 1, 5):
                with self.subTest(eol=name, chunk=chunk):
                    await self._assert_after_first_frame(sse, first, chunk=chunk)

    async def test_a_comment_or_keepalive_first_is_not_the_first_event(self):
        ping = b": keepalive\n\n"
        sse = ping + A_RUN
        cd._probe.reset()
        resp = await self._call(FakeAgent(DEGRADED_HEALTH, sse=sse), chat_page_body())
        self.assertEqual(
            resp.content,
            ping
            + frame(RUN_STARTED)
            + durability_frame("ephemeral", "checkpointer_init_failed")
            + b"".join(frame(e) for e in REST_OF_RUN),
        )

    async def test_other_fields_on_the_run_started_frame_are_kept(self):
        started = b"id: 1\nevent: message\n" + frame(RUN_STARTED)
        await self._assert_after_first_frame(
            started + A_RUN[len(frame(RUN_STARTED)) :], started
        )

    async def test_a_last_event_without_its_blank_line_is_forwarded_and_persisted(self):
        sse = A_RUN[: -len(b"\n")]  # RUN_FINISHED's frame lacks its blank line
        resp = await self._call(FakeAgent(DEGRADED_HEALTH, sse=sse), chat_page_body())
        self.assertTrue(resp.content.endswith(sse[-40:]))
        self.assertEqual(
            resp.content.replace(
                durability_frame("ephemeral", "checkpointer_init_failed"), b""
            ),
            sse,
        )
        self.assertIn(
            ("assistant", "Hello"), [(r["role"], r["content"]) for r in self.db.rows]
        )

    async def test_the_turn_is_persisted_whatever_the_framing(self):
        sse = b"".join(
            b"data:" + json.dumps(e).encode() + b"\r\n\r\n"
            for e in [RUN_STARTED, *REST_OF_RUN]
        )
        await self._call(FakeAgent(DEGRADED_HEALTH, sse=sse, chunk=3), chat_page_body())
        roles = [(r["role"], r["content"]) for r in self.db.rows]
        self.assertEqual(roles, [("user", "hello"), ("assistant", "Hello")])

    # -- when nothing is added --------------------------------------------------
    async def test_a_run_error_first_gets_nothing(self):
        sse = frame({"type": "RUN_ERROR", "message": "boom"})
        resp = await self._call(FakeAgent(DEGRADED_HEALTH, sse=sse), chat_page_body())
        self.assertEqual(resp.content, sse)

    async def test_a_first_event_other_than_run_started_gets_nothing(self):
        sse = frame(REST_OF_RUN[0]) + frame(RUN_STARTED) + frame(REST_OF_RUN[-1])
        resp = await self._call(FakeAgent(DEGRADED_HEALTH, sse=sse), chat_page_body())
        self.assertEqual(resp.content, sse)

    async def test_a_first_frame_that_does_not_parse_gets_nothing(self):
        sse = b"data: {not json\n\n" + A_RUN
        resp = await self._call(FakeAgent(DEGRADED_HEALTH, sse=sse), chat_page_body())
        self.assertEqual(resp.content, sse)

    async def test_an_empty_stream_gets_nothing(self):
        resp = await self._call(FakeAgent(DEGRADED_HEALTH, sse=b""), chat_page_body())
        self.assertEqual(resp.content, b"")

    async def test_an_upstream_error_gets_only_the_run_error_frame(self):
        # The relay's own RUN_ERROR, and no durability frame after it:
        # the client rejects any event that follows a RUN_ERROR.
        resp = await self._call(
            FakeAgent(DEGRADED_HEALTH, sse=b"bad gateway", status=502), chat_page_body()
        )
        self.assertNotIn(b"conversation_durability", resp.content)
        self.assertTrue(resp.content.startswith(b'data: {"type": "RUN_ERROR", '))

    async def test_a_body_that_is_not_sse_gets_nothing(self):
        for ctype in ("application/json", "application/vnd.ag-ui.event+proto"):
            with self.subTest(content_type=ctype):
                resp = await self._call(
                    FakeAgent(DEGRADED_HEALTH, content_type=ctype), chat_page_body()
                )
                self.assertEqual(resp.content, A_RUN)

    async def test_a_body_that_is_not_sse_passes_through_byte_for_byte(self):
        body = b'{"agents":\r\n  []}\r'  # CRLF, a lone CR, no trailing newline
        resp = await self._call(
            FakeAgent(DEGRADED_HEALTH, sse=body, content_type="application/json"),
            chat_page_body(),
        )
        self.assertEqual(resp.content, body)

    async def test_a_get_neither_fetches_health_nor_adds_anything(self):
        agent = FakeAgent(
            DEGRADED_HEALTH, sse=b'{"agents": []}', content_type="application/json"
        )
        # /api/copilotkit itself: a sub-path such as /info is a 404.
        resp = await self._call(agent, method="GET")
        self.assertEqual(resp.content, b'{"agents": []}', "passed through")
        self.assertNotIn(b"conversation_durability", resp.content)
        self.assertNotIn("/health", agent.paths)


@unittest.skipUnless(_HAVE_DEPS, "reviewer app dependencies not installed")
class TestStreamInjectionLifecycle(unittest.IsolatedAsyncioTestCase):
    async def test_a_client_that_goes_away_cancels_the_pending_fetch(self):
        started, never = asyncio.Event(), asyncio.Event()

        async def slow_fetch():
            started.set()
            await never.wait()
            return {"state": "durable", "reason": None}

        injection = cd.StreamInjection(fetch=slow_fetch)

        async def upstream():
            yield b"data: x\n"
            await never.wait()

        gen = injection.guard(upstream())
        self.assertEqual(await gen.__anext__(), b"data: x\n")
        await started.wait()
        task = injection._task
        await gen.aclose()  # what Starlette does when the client disconnects
        await asyncio.sleep(0)
        self.assertTrue(task.cancelled())

    async def test_disabled_never_fetches(self):
        calls = []

        async def fetch():
            calls.append(1)
            return {"state": "durable", "reason": None}

        injection = cd.StreamInjection(enabled=False, fetch=fetch)

        async def upstream():
            yield b"x"

        out = [c async for c in injection.guard(upstream())]
        injection.observe(RUN_STARTED)
        self.assertIsNone(await injection.pending_frame())
        self.assertEqual(out, [b"x"])
        self.assertEqual(calls, [])


if __name__ == "__main__":
    unittest.main()
