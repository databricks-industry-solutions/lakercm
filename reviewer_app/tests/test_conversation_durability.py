"""Conversation durability, from the agent's /health to the reviewer's /api/me.

When the agent's Lakebase checkpointer fails, the agent keeps serving on an
in-memory saver, and a restart silently loses every conversation's history.
The agent's /health now says so under `conversation_durability`; the reviewer
app relays it on /api/me (and in the chat stream, tests/test_chat_stream_
durability.py) so the UI can warn while it is true.

Covered here:
  * normalize(): only {state, reason} is relayed, `graphs` and extras are
    dropped, and anything off-contract reads unknown, never durable;
  * fetch_from_agent(): the real HTTP call against a fake agent, its auth,
    its 2 s bound (the SDK header factory included) and every failure code;
  * DurabilityProbe: the 10 s TTL from completion, single-flight, and an
    expired durable never served after a failed refresh;
  * /api/me through the real ASGI app: a forced checkpointer failure on the
    agent reads ephemeral, an older agent reads unknown, a dead agent still
    gives a 200.

Run from reviewer_app/ as the working directory:
  python3 -m pytest tests/test_conversation_durability.py
"""

from __future__ import annotations

import asyncio
import importlib
import importlib.util
import os
import sys
import time
import unittest
from unittest import mock

_REVIEWER_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REVIEWER_DIR not in sys.path:
    sys.path.insert(0, _REVIEWER_DIR)

from tests._isolation import IsolatedModules  # noqa: E402

_HAVE_DEPS = all(
    importlib.util.find_spec(m) is not None
    for m in ("httpx", "fastapi", "databricks.sdk", "psycopg", "pydantic_settings")
)

_ISOLATION = IsolatedModules()
cd = None  # services.conversation_durability
httpx = None

AGENT = "https://agent.example"

# The agent's /health after a forced checkpointer failure (agent contract).
DEGRADED_HEALTH = {
    "status": "degraded",
    "service": "lakercm-agent",
    "checkpointer": {"init_failed": True, "init_attempts": 3},
    "conversation_durability": {
        "state": "ephemeral",
        "reason": "checkpointer_init_failed",
        "graphs": {"default": "memory", "blend|low": "memory"},
    },
}
HEALTHY = {
    "status": "healthy",
    "conversation_durability": {
        "state": "durable",
        "reason": None,
        "graphs": {"default": "postgres"},
    },
}
# An agent from before this contract: no conversation_durability at all.
LEGACY_HEALTH = {"status": "healthy", "checkpointer": {"async_setup_done": True}}


def setUpModule():
    global cd, httpx
    if not _HAVE_DEPS:
        return
    _ISOLATION.start(purge_first_party=True)
    httpx = importlib.import_module("httpx")
    cd = importlib.import_module("services.conversation_durability")


def tearDownModule():
    _ISOLATION.stop()


class _FakeAgent:
    """An httpx MockTransport standing in for the agent app."""

    def __init__(self, health=None, status=200, body=None, error=None, delay=0.0):
        self.health = health
        self.status = status
        self.body = body
        self.error = error
        self.delay = delay
        self.requests: list = []

    async def handler(self, request):
        self.requests.append(request)
        if self.delay:
            await asyncio.sleep(self.delay)
        if self.error is not None:
            raise self.error
        if self.body is not None:
            return httpx.Response(self.status, content=self.body)
        return httpx.Response(self.status, json=self.health)

    def patch_client(self):
        """Route every httpx.AsyncClient the code under test opens to us."""
        real = httpx.AsyncClient
        transport = httpx.MockTransport(self.handler)
        return mock.patch.object(
            httpx,
            "AsyncClient",
            lambda *a, **kw: real(*a, transport=transport, **kw),
        )


def _patched_agent(agent: _FakeAgent, *, url=AGENT, headers=None):
    """The agent URL, its auth headers and its transport, all faked."""
    stack = mock.patch.multiple(
        cd,
        _get_agent_app_url=lambda: url,
        _get_auth_headers=headers
        or (lambda: {"Authorization": "Bearer test", "Content-Type": "x"}),
    )
    return stack, agent.patch_client()


@unittest.skipUnless(_HAVE_DEPS, "reviewer app dependencies not installed")
class TestNormalize(unittest.TestCase):
    def test_durable_ephemeral_and_unknown_pass_through_without_graphs(self):
        self.assertEqual(cd.normalize(HEALTHY), {"state": "durable", "reason": None})
        self.assertEqual(
            cd.normalize(DEGRADED_HEALTH),
            {"state": "ephemeral", "reason": "checkpointer_init_failed"},
        )
        self.assertEqual(
            cd.normalize(
                {"conversation_durability": {"state": "unknown", "reason": "x_y"}}
            ),
            {"state": "unknown", "reason": "x_y"},
        )

    def test_extra_keys_are_never_relayed(self):
        out = cd.normalize(
            {
                "conversation_durability": {
                    "state": "ephemeral",
                    "reason": "graph_memory",
                    "graphs": {"default": "memory"},
                    "detail": "psycopg.OperationalError: password=...",
                }
            }
        )
        self.assertEqual(set(out), {"state", "reason"})

    def test_an_older_agent_is_unknown_agent_legacy(self):
        self.assertEqual(
            cd.normalize(LEGACY_HEALTH), {"state": "unknown", "reason": "agent_legacy"}
        )

    def test_off_contract_values_are_invalid_never_durable(self):
        bad = [
            None,
            [],
            "durable",
            {"conversation_durability": None},
            {"conversation_durability": "durable"},
            {"conversation_durability": {"state": "DURABLE", "reason": None}},
            {"conversation_durability": {"state": "saved", "reason": None}},
            {"conversation_durability": {"reason": None}},
            # reason must be null exactly when durable, and always present: a
            # bare durable must not read as one (it would clear a warning)
            {"conversation_durability": {"state": "durable"}},
            {"conversation_durability": {"state": "durable", "graphs": {}}},
            {"conversation_durability": {"state": "durable", "reason": "ok"}},
            {"conversation_durability": {"state": "durable", "reason": ""}},
            {"conversation_durability": {"state": "durable", "reason": False}},
            {"conversation_durability": {"state": "ephemeral", "reason": None}},
            {"conversation_durability": {"state": "ephemeral"}},
            # codes only: no exception text, no capitals, at most 64 chars
            {
                "conversation_durability": {
                    "state": "ephemeral",
                    "reason": "OperationalError: connection refused",
                }
            },
            {"conversation_durability": {"state": "ephemeral", "reason": "Graph"}},
            {"conversation_durability": {"state": "ephemeral", "reason": "a" * 65}},
            {"conversation_durability": {"state": "ephemeral", "reason": 7}},
        ]
        for payload in bad:
            with self.subTest(payload=payload):
                self.assertEqual(
                    cd.normalize(payload),
                    {"state": "unknown", "reason": "invalid_agent_response"},
                )

    def test_a_64_character_code_is_accepted(self):
        code = "a" * 64
        self.assertEqual(
            cd.normalize(
                {"conversation_durability": {"state": "ephemeral", "reason": code}}
            )["reason"],
            code,
        )


@unittest.skipUnless(_HAVE_DEPS, "reviewer app dependencies not installed")
class TestFetchFromAgent(unittest.IsolatedAsyncioTestCase):
    async def _fetch(self, agent: _FakeAgent, **kw):
        env, client = _patched_agent(agent, **kw)
        with env, client:
            return await cd.fetch_from_agent()

    async def test_reads_the_agents_health_with_the_app_auth(self):
        agent = _FakeAgent(DEGRADED_HEALTH)
        out = await self._fetch(agent)
        self.assertEqual(
            out, {"state": "ephemeral", "reason": "checkpointer_init_failed"}
        )
        (req,) = agent.requests
        self.assertEqual(str(req.url), f"{AGENT}/health")
        self.assertEqual(req.method, "GET")
        self.assertEqual(req.headers["authorization"], "Bearer test")

    async def test_a_trailing_slash_on_the_agent_url_is_tolerated(self):
        agent = _FakeAgent(HEALTHY)
        out = await self._fetch(agent, url=AGENT + "/")
        self.assertEqual(out["state"], "durable")
        self.assertEqual(str(agent.requests[0].url), f"{AGENT}/health")

    async def test_an_older_agent_is_agent_legacy(self):
        out = await self._fetch(_FakeAgent(LEGACY_HEALTH))
        self.assertEqual(out, {"state": "unknown", "reason": "agent_legacy"})

    async def test_non_2xx_is_unreachable_even_with_a_durable_body(self):
        for status in (401, 404, 500, 503):
            with self.subTest(status=status):
                out = await self._fetch(_FakeAgent(HEALTHY, status=status))
                self.assertEqual(
                    out, {"state": "unknown", "reason": "agent_unreachable"}
                )

    async def test_a_connection_error_is_unreachable(self):
        agent = _FakeAgent(error=httpx.ConnectError("refused"))
        out = await self._fetch(agent)
        self.assertEqual(out, {"state": "unknown", "reason": "agent_unreachable"})

    async def test_a_body_that_is_not_json_is_invalid(self):
        out = await self._fetch(_FakeAgent(body=b"<html>gateway</html>"))
        self.assertEqual(out, {"state": "unknown", "reason": "invalid_agent_response"})

    async def test_no_agent_url_is_unreachable_without_a_request(self):
        agent = _FakeAgent(HEALTHY)
        out = await self._fetch(agent, url="")
        self.assertEqual(out, {"state": "unknown", "reason": "agent_unreachable"})
        self.assertEqual(agent.requests, [])

    async def test_an_auth_failure_is_unreachable(self):
        def boom():
            raise RuntimeError("cannot configure default credentials")

        out = await self._fetch(_FakeAgent(HEALTHY), headers=boom)
        self.assertEqual(out, {"state": "unknown", "reason": "agent_unreachable"})

    async def test_a_slow_agent_is_cut_off_at_the_deadline(self):
        with mock.patch.object(cd, "PROBE_TIMEOUT_S", 0.05):
            started = time.monotonic()
            out = await self._fetch(_FakeAgent(HEALTHY, delay=1.0))
            elapsed = time.monotonic() - started
        self.assertEqual(out, {"state": "unknown", "reason": "agent_unreachable"})
        self.assertLess(elapsed, 0.5)

    async def test_a_blocking_header_factory_is_inside_the_deadline_and_off_the_loop(
        self,
    ):
        def slow_headers():
            time.sleep(0.3)  # a token refresh, blocking
            return {"Authorization": "Bearer test"}

        ticks = 0

        async def ticker():
            nonlocal ticks
            while True:
                await asyncio.sleep(0.01)
                ticks += 1

        t = asyncio.create_task(ticker())
        try:
            with mock.patch.object(cd, "PROBE_TIMEOUT_S", 0.1):
                started = time.monotonic()
                out = await self._fetch(_FakeAgent(HEALTHY), headers=slow_headers)
                elapsed = time.monotonic() - started
        finally:
            t.cancel()
        self.assertEqual(out, {"state": "unknown", "reason": "agent_unreachable"})
        self.assertLess(elapsed, 0.25)
        # The loop kept running while the header factory blocked its thread.
        self.assertGreater(ticks, 3)


class _Clock:
    def __init__(self):
        self.now = 1000.0

    def __call__(self):
        return self.now


@unittest.skipUnless(_HAVE_DEPS, "reviewer app dependencies not installed")
class TestDurabilityProbe(unittest.IsolatedAsyncioTestCase):
    def _probe(self, results, clock=None, gate=None, during=None):
        calls = []

        async def fetch():
            calls.append(1)
            if gate is not None:
                await gate.wait()
            if during is not None:
                during()
            r = results[min(len(calls), len(results)) - 1]
            if isinstance(r, Exception):
                raise r
            return dict(r)

        probe = cd.DurabilityProbe(fetch, ttl_s=10.0, clock=clock or _Clock())
        return probe, calls

    async def test_cached_for_ten_seconds_then_refetched(self):
        clock = _Clock()
        probe, calls = self._probe(
            [{"state": "durable", "reason": None}, cd.unknown("agent_legacy")],
            clock=clock,
        )
        self.assertEqual((await probe.get())["state"], "durable")
        clock.now += 9.9
        self.assertEqual((await probe.get())["state"], "durable")
        self.assertEqual(len(calls), 1)
        clock.now += 0.2
        self.assertEqual(await probe.get(), cd.unknown("agent_legacy"))
        self.assertEqual(len(calls), 2)

    async def test_the_ttl_starts_when_the_fetch_completes(self):
        clock = _Clock()

        def slow():  # the fetch itself took 5 s
            clock.now += 5.0

        probe, calls = self._probe(
            [{"state": "durable", "reason": None}], clock=clock, during=slow
        )
        await probe.get()
        clock.now += 9.0  # 14 s after it began, 9 s after it completed
        await probe.get()
        self.assertEqual(len(calls), 1)

    async def test_concurrent_callers_share_one_fetch(self):
        gate = asyncio.Event()
        probe, calls = self._probe([{"state": "durable", "reason": None}], gate=gate)
        waiters = [asyncio.create_task(probe.get()) for _ in range(20)]
        await asyncio.sleep(0.01)
        gate.set()
        results = await asyncio.gather(*waiters)
        self.assertEqual(len(calls), 1)
        self.assertTrue(all(r == {"state": "durable", "reason": None} for r in results))

    async def test_an_expired_durable_is_never_served_after_a_failed_refresh(self):
        clock = _Clock()
        probe, calls = self._probe(
            [{"state": "durable", "reason": None}, cd.unknown("agent_unreachable")],
            clock=clock,
        )
        await probe.get()
        clock.now += 11
        self.assertEqual(await probe.get(), cd.unknown("agent_unreachable"))
        # ... and the failure is what is cached now, not the old durable.
        self.assertEqual(await probe.get(), cd.unknown("agent_unreachable"))
        self.assertEqual(len(calls), 2)

    async def test_a_fetch_that_raises_reads_unreachable(self):
        probe, _ = self._probe([RuntimeError("boom")])
        self.assertEqual(await probe.get(), cd.unknown("agent_unreachable"))

    async def test_callers_cannot_mutate_the_cached_value(self):
        probe, _ = self._probe([{"state": "durable", "reason": None}])
        first = await probe.get()
        first["state"] = "ephemeral"
        self.assertEqual((await probe.get())["state"], "durable")


@unittest.skipUnless(_HAVE_DEPS, "reviewer app dependencies not installed")
class TestApiMe(unittest.IsolatedAsyncioTestCase):
    """GET /api/me on the real app, with the agent faked at the HTTP layer."""

    @classmethod
    def setUpClass(cls):
        cls.main = importlib.import_module("main")

    def setUp(self):
        cd._probe.reset()
        self.addCleanup(cd._probe.reset)

    async def _get_me(self, agent: _FakeAgent):
        real_client = httpx.AsyncClient  # before the agent patch replaces it
        env, client = _patched_agent(agent)
        with (
            env,
            client,
            mock.patch.object(self.main, "is_admin_for_request", return_value=False),
            mock.patch.object(
                self.main,
                "_trace_link_metadata",
                return_value={"workspace_host": "", "experiment_id": ""},
            ),
        ):
            async with real_client(
                transport=httpx.ASGITransport(app=self.main.app),
                base_url="http://reviewer",
            ) as c:
                return await c.get(
                    "/api/me", headers={"x-forwarded-email": "reviewer@example.com"}
                )

    async def test_a_forced_checkpointer_failure_reads_ephemeral(self):
        resp = await self._get_me(_FakeAgent(DEGRADED_HEALTH))
        self.assertEqual(resp.status_code, 200)
        body = resp.json()
        self.assertEqual(
            body["conversation_durability"],
            {"state": "ephemeral", "reason": "checkpointer_init_failed"},
        )
        # Everything /api/me returned before is still there.
        for key in (
            "email",
            "display_name",
            "is_admin",
            "auto_verdict_threshold",
            "transcription_available",
            "workspace_host",
            "experiment_id",
        ):
            self.assertIn(key, body)

    async def test_a_healthy_agent_reads_durable(self):
        resp = await self._get_me(_FakeAgent(HEALTHY))
        self.assertEqual(
            resp.json()["conversation_durability"], {"state": "durable", "reason": None}
        )

    async def test_an_older_agent_reads_unknown(self):
        resp = await self._get_me(_FakeAgent(LEGACY_HEALTH))
        self.assertEqual(
            resp.json()["conversation_durability"],
            {"state": "unknown", "reason": "agent_legacy"},
        )

    async def test_a_durable_without_a_reason_key_reads_invalid_not_durable(self):
        bare = {"status": "healthy", "conversation_durability": {"state": "durable"}}
        resp = await self._get_me(_FakeAgent(bare))
        self.assertEqual(
            resp.json()["conversation_durability"],
            {"state": "unknown", "reason": "invalid_agent_response"},
        )

    async def test_a_dead_agent_still_gives_a_200(self):
        resp = await self._get_me(_FakeAgent(error=httpx.ConnectError("refused")))
        self.assertEqual(resp.status_code, 200)
        self.assertEqual(
            resp.json()["conversation_durability"],
            {"state": "unknown", "reason": "agent_unreachable"},
        )
        self.assertEqual(resp.json()["email"], "reviewer@example.com")


if __name__ == "__main__":
    unittest.main()
