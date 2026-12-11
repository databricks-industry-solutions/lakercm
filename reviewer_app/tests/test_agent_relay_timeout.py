"""The relays to the agent outwait its tier-high model call.

The agent app bounds each read of a model's stream with a per-tier timeout:
180 s for the high tier (bundle variable agent_llm_timeout_high). While a model
reasons, the agent sends nothing on its stream: no keep-alive comes from
ag_ui_langgraph's endpoint (a plain StreamingResponse) or from /responses. The
reviewer's relays read with a per-read timeout too, and it was a flat 120 s, so
a long silent reasoning stretch broke the reviewer's stream before the agent's
own timeout could end the call and report it.

These tests cover:
  - config.agent_stream_read_timeout_s: the agent's timeout (read from the same
    bundle variable) plus 30 s, never below the old 120 s, and a bad value
    falls back to the default instead of stopping the app;
  - the /api/copilotkit relay (routes/chat.py) and stream_from_agent
    (services/agent_client.py) read with it;
  - the bundle gives both apps the same variable.

Run from reviewer_app/ as the working directory:
  python3 -m pytest tests/test_agent_relay_timeout.py
"""

from __future__ import annotations

import importlib
import importlib.util
import json
import os
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

_REVIEWER_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REVIEWER_DIR not in sys.path:
    sys.path.insert(0, _REVIEWER_DIR)
_REPO_ROOT = Path(_REVIEWER_DIR).parent

from tests._isolation import IsolatedModules  # noqa: E402

_HAVE_DEPS = all(
    importlib.util.find_spec(m) is not None
    for m in ("httpx", "fastapi", "databricks.sdk", "psycopg", "pydantic_settings")
)

_ISOLATION = IsolatedModules()
config = chat = agent_client = cd = httpx = fastapi = None

AGENT = "https://agent.example"
_ENV = ("AGENT_LLM_TIMEOUT_HIGH", "BUNDLE_VAR_agent_llm_timeout_high")


def setUpModule():
    global config, chat, agent_client, cd, httpx, fastapi
    if not _HAVE_DEPS:
        return
    _ISOLATION.start(purge_first_party=True)
    httpx = importlib.import_module("httpx")
    fastapi = importlib.import_module("fastapi")
    config = importlib.import_module("config")
    cd = importlib.import_module("services.conversation_durability")
    agent_client = importlib.import_module("services.agent_client")
    chat = importlib.import_module("routes.chat")


def tearDownModule():
    _ISOLATION.stop()


def _settings(**env):
    """A fresh Settings with only `env` set for the agent timeout."""
    with mock.patch.dict(os.environ):
        for name in _ENV:
            os.environ.pop(name, None)
        os.environ.update(env)
        return config.Settings()


@unittest.skipUnless(_HAVE_DEPS, "reviewer app dependencies not installed")
class TestReadTimeout(unittest.TestCase):
    def test_the_default_outwaits_the_agents_default_by_30_s(self):
        s = _settings()
        self.assertEqual(s.agent_llm_timeout_high, 180.0)
        self.assertEqual(s.agent_stream_read_timeout_s, 210.0)

    def test_it_follows_the_agents_timeout(self):
        self.assertEqual(
            _settings(AGENT_LLM_TIMEOUT_HIGH="240").agent_stream_read_timeout_s, 270.0
        )
        # The bundle variable works too, as for the app's other settings.
        self.assertEqual(
            _settings(
                BUNDLE_VAR_agent_llm_timeout_high="300"
            ).agent_stream_read_timeout_s,
            330.0,
        )

    def test_it_never_drops_below_the_old_120_s(self):
        self.assertEqual(
            _settings(AGENT_LLM_TIMEOUT_HIGH="30").agent_stream_read_timeout_s, 120.0
        )

    def test_a_bad_value_falls_back_and_does_not_stop_the_app(self):
        for bad in ("nonsense", "0", "-5", "nan", "inf"):
            s = _settings(AGENT_LLM_TIMEOUT_HIGH=bad)
            self.assertEqual(s.agent_llm_timeout_high, 180.0, bad)
            self.assertEqual(s.agent_stream_read_timeout_s, 210.0, bad)


class _Clients:
    """httpx.AsyncClient, recording each client's timeout, on a mock transport."""

    def __init__(self, real, handler):
        self.real = real
        self.transport = httpx.MockTransport(handler)
        self.timeouts: list = []

    def __call__(self, *args, **kwargs):
        self.timeouts.append(kwargs.get("timeout"))
        return self.real(*args, transport=self.transport, **kwargs)


def _agent(request):
    if request.url.path == "/health":
        return httpx.Response(
            200,
            json={
                "status": "healthy",
                "conversation_durability": {"state": "durable", "reason": None},
            },
        )
    run = [
        {"type": "RUN_STARTED", "threadId": "t-1", "runId": "r-1"},
        {"type": "RUN_FINISHED", "threadId": "t-1", "runId": "r-1"},
    ]
    if request.url.path.startswith("/copilotkit"):
        body = b"".join(f"data: {json.dumps(e)}\n\n".encode() for e in run)
        return httpx.Response(
            200, headers={"content-type": "text/event-stream"}, content=body
        )
    if request.url.path == "/responses":
        body = b'data: {"type": "token", "content": "ok"}\n\ndata: [DONE]\n\n'
        return httpx.Response(
            200, headers={"content-type": "text/event-stream"}, content=body
        )
    return httpx.Response(404)


class _FakeDB:
    def insert_conversation_message(self, **kw):
        pass

    def conversation_has_other_owner(self, conversation_id, user_email):
        return False


@unittest.skipUnless(_HAVE_DEPS, "reviewer app dependencies not installed")
class TestRelaysUseIt(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        cd._probe.reset()
        self.addCleanup(cd._probe.reset)
        self.clients = _Clients(httpx.AsyncClient, _agent)
        stack = [
            mock.patch.object(httpx, "AsyncClient", self.clients),
            mock.patch.object(chat.settings, "agent_app_url", AGENT),
            mock.patch.object(chat.settings, "agent_llm_timeout_high", 240.0),
            mock.patch.object(
                cd, "_get_auth_headers", lambda: {"Authorization": "Bearer t"}
            ),
            mock.patch.object(
                agent_client, "_get_auth_headers", lambda: {"Authorization": "t"}
            ),
            mock.patch(
                "databricks.sdk.WorkspaceClient",
                lambda *a, **k: SimpleNamespace(
                    config=SimpleNamespace(
                        _header_factory=lambda: {"Authorization": "Bearer t"}
                    )
                ),
            ),
        ]
        for patcher in stack:
            patcher.start()
            self.addCleanup(patcher.stop)

    def _read_timeouts(self):
        return [t.read for t in self.clients.timeouts if t is not None]

    async def test_the_copilotkit_relay_reads_for_the_agents_timeout_plus_30_s(self):
        app = fastapi.FastAPI()
        app.include_router(chat.router, prefix="/api")
        app.dependency_overrides[chat.get_lakercm_db] = lambda: _FakeDB()
        body = {
            "threadId": "t-1",
            "runId": "r-1",
            "messages": [{"id": "u-1", "role": "user", "content": "hello"}],
            "state": {},
            "tools": [],
            "context": [],
            "forwardedProps": {},
        }
        async with self.clients.real(
            transport=httpx.ASGITransport(app=app), base_url="http://reviewer"
        ) as c:
            resp = await c.post(
                "/api/copilotkit",
                json=body,
                headers={"x-forwarded-email": "reviewer@example.com"},
            )
        self.assertEqual(resp.status_code, 200)
        self.assertIn(b"RUN_FINISHED", resp.content)
        # The stream's client, not the short /health probe's.
        self.assertIn(270.0, self._read_timeouts())
        self.assertNotIn(120.0, self._read_timeouts())

    async def test_stream_from_agent_defaults_to_it(self):
        events = [
            e async for e in agent_client.stream_from_agent([], {}, "conversation-1")
        ]
        self.assertEqual(events, [{"type": "token", "content": "ok"}])
        self.assertEqual(self._read_timeouts(), [270.0])

    async def test_an_explicit_timeout_still_wins(self):
        _ = [e async for e in agent_client.stream_from_agent([], {}, "c", timeout=5.0)]
        self.assertEqual(self._read_timeouts(), [5.0])


class TestBundleWiring(unittest.TestCase):
    def _env(self, resource: str) -> dict:
        import yaml

        doc = yaml.safe_load(
            (_REPO_ROOT / "bundles" / "apps" / "resources" / resource).read_text()
        )
        (app,) = doc["resources"]["apps"].values()
        return {e["name"]: e.get("value") for e in app["config"]["env"]}

    def test_both_apps_get_the_same_variable(self):
        self.assertEqual(
            self._env("app.yml").get("AGENT_LLM_TIMEOUT_HIGH"),
            "${var.agent_llm_timeout_high}",
        )
        self.assertEqual(
            self._env("agent_app.yml").get("LLM_TIMEOUT_HIGH"),
            "${var.agent_llm_timeout_high}",
        )

    def test_the_default_matches_the_bundle_default(self):
        import yaml

        variables = yaml.safe_load(
            (_REPO_ROOT / "bundles" / "_shared" / "variables.yml").read_text()
        )["variables"]
        source = (Path(_REVIEWER_DIR) / "config.py").read_text()
        default = float(variables["agent_llm_timeout_high"]["default"])
        self.assertIn(f"AGENT_LLM_TIMEOUT_HIGH_DEFAULT = {default}", source)
