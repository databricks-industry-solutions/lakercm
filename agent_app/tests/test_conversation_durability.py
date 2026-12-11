"""Fail visible on state: /health says whether conversations survive a restart.

When the Lakebase checkpointer failed to initialize, the agent kept serving on
an in-memory saver (or none) and only logged a warning, so every conversation
was lost on the next restart with nothing to show for it. /health inferred its
state from counters rather than reading the saver each graph actually holds.

These tests cover the contract for the agent's side:
  - saver_kind(): "postgres" only by identity with a ready singleton;
  - graph_saver_report(): every cached AG-UI graph, by cache key, no I/O;
  - conversation_durability(): durable / ephemeral / unknown and the reason
    codes, in precedence order, never exception text;
  - the bounded startup retry: a second attempt after a failed pool open and
    after a failed setup(), a False return and a raise as failures, the
    deadline and a cancellation as failures, and the deadline holding on the
    real async pool while a credential call blocks;
  - the real /health handler over HTTP: always 200, degraded unless durable,
    naming the Lakebase branch it is on;
  - the preview-only fault switch (services/preview_fault.py): on a preview
    slot's agent app every init attempt fails and /health reads ephemeral /
    checkpointer_init_failed; ignored on dev and prod; recovery by redeploy;
  - a restart: two boots on one set of checkpoint tables keep a thread.

Run from agent_app/:  python3 -m pytest tests/test_conversation_durability.py
"""

from __future__ import annotations

import ast
import asyncio
import contextlib
import json
import logging
import operator
import os
import sys
import threading
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from typing import Annotated, TypedDict
from unittest.mock import AsyncMock, patch

_AGENT_APP_DIR = Path(__file__).resolve().parents[1]
if str(_AGENT_APP_DIR) not in sys.path:
    sys.path.insert(0, str(_AGENT_APP_DIR))

from fastapi import FastAPI  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402
from langgraph.checkpoint.memory import MemorySaver  # noqa: E402
from langgraph.graph import END, START, StateGraph  # noqa: E402

from services import checkpointer as cp  # noqa: E402

_REAL_SLEEP = asyncio.sleep
_CP_LOGGER = "services.checkpointer"
# Text that must stay in the logs: a real failure's message can carry a role
# name, a host or a DSN.
_SECRET_TEXT = "password authentication failed for user lakercm-sp host=pg.internal"

_MODULE_STATE = (
    "_checkpointer_singleton",
    "_checkpointer_resolved",
    "_async_checkpointer_singleton",
    "_async_pool_opened",
    "_async_setup_done",
    "_graphs_on_lakebase",
    "_async_init_failed",
    "_async_init_attempts",
    "_async_init_error_type",
)


class _State(TypedDict):
    # Appended to, like a conversation's messages, so a later turn shows
    # whether the earlier ones were kept.
    log: Annotated[list, operator.add]


def _compiled_graph(saver):
    builder = StateGraph(_State)
    builder.add_node("step", lambda state: {"log": ["reply"]})
    builder.add_edge(START, "step")
    builder.add_edge("step", END)
    return builder.compile(checkpointer=saver)


def _restart_process():
    """Module state as a fresh process has it (the graph cache is separate)."""
    cp._checkpointer_singleton = None
    cp._checkpointer_resolved = False
    cp._async_checkpointer_singleton = None
    cp._async_pool_opened = False
    cp._async_setup_done = False
    cp._graphs_awaiting_lakebase.clear()
    cp._graphs_on_lakebase = 0
    cp._async_init_failed = False
    cp._async_init_attempts = 0
    cp._async_init_error_type = None


class _LakebaseSaver(MemorySaver):
    """One process's async saver on the shared checkpoint tables.

    `tables` outlives a restart; each boot builds its own saver object on it,
    as AsyncPostgresSaver(pool) does in a new process.
    """

    def __init__(self, tables: MemorySaver, setup: AsyncMock):
        super().__init__()
        self.storage, self.writes, self.blobs = (
            tables.storage,
            tables.writes,
            tables.blobs,
        )
        self.setup = setup


async def _hang(*_args, **_kwargs):
    await asyncio.Event().wait()


class _FreshState(unittest.TestCase):
    """Each test starts as a process that has imported nothing yet."""

    def setUp(self):
        from agent import graph as graph_mod

        self.graph_mod = graph_mod
        self._saved = {name: getattr(cp, name) for name in _MODULE_STATE}
        self._held = list(cp._graphs_awaiting_lakebase)
        _restart_process()
        self._cache = patch.dict(graph_mod._agui_graph_cache, clear=True)
        self._cache.start()
        self.tables = MemorySaver()  # the public.checkpoint_* tables
        self.sleeps: list[float] = []
        self.savers_built: list[_LakebaseSaver] = []

    def tearDown(self):
        self._cache.stop()
        for name, value in self._saved.items():
            setattr(cp, name, value)
        cp._graphs_awaiting_lakebase[:] = self._held

    def _restart(self):
        _restart_process()
        self.graph_mod._agui_graph_cache.clear()

    async def _fake_sleep(self, delay):
        self.sleeps.append(delay)
        await _REAL_SLEEP(0)

    def _build_saver(self, conn):
        saver = _LakebaseSaver(self.tables, self.setup)
        self.savers_built.append(saver)
        return saver

    @contextlib.contextmanager
    def _process(self, pool_open=None, setup=None):
        """Patch what a boot touches: Lakebase, the saver class, the LLM."""
        self.pool = SimpleNamespace(open=pool_open or AsyncMock())
        self.setup = setup or AsyncMock()
        fake_db = SimpleNamespace(get_async_pool=lambda: self.pool)
        graph_mod = self.graph_mod
        with contextlib.ExitStack() as stack:
            stack.enter_context(patch.object(cp, "get_db", return_value=fake_db))
            stack.enter_context(
                patch.object(
                    cp,
                    "lakebase_operation_span",
                    lambda *a, **k: contextlib.nullcontext(),
                )
            )
            stack.enter_context(
                patch.object(cp, "AsyncPostgresSaver", self._build_saver)
            )
            stack.enter_context(patch.object(cp.asyncio, "sleep", self._fake_sleep))
            stack.enter_context(
                patch.multiple(
                    graph_mod,
                    build_chat_openai=lambda **kwargs: object(),
                    resolve_prompt=lambda *a: SimpleNamespace(template="prompt"),
                    _personalize=lambda template, ctx: template,
                    get_store=lambda: None,
                    get_all_tools=lambda: [],
                    create_react_agent=lambda **kw: _compiled_graph(kw["checkpointer"]),
                )
            )
            yield

    def _boot(self, keys=("default",), pool_open=None, setup=None):
        """main:app's import compiles the graphs inside the serving loop, then
        the startup hook runs. Returns (graphs, bootstrap result)."""

        async def process():
            graphs = [self.graph_mod.get_agui_graph(cache_key=k) for k in keys]
            ready = await cp.bootstrap_async_checkpointer()
            return graphs, ready

        with self._process(pool_open=pool_open, setup=setup):
            return asyncio.run(process())

    def _durability(self):
        return cp.conversation_durability(self.graph_mod.graph_saver_report)


# --------------------------------------------------------------------------
# saver_kind
# --------------------------------------------------------------------------


class TestSaverKind(_FreshState):
    def test_no_saver_is_none(self):
        self.assertEqual(cp.saver_kind(None), "none")

    def test_a_memory_saver_is_memory(self):
        self.assertEqual(cp.saver_kind(MemorySaver()), "memory")

    def test_the_async_saver_is_postgres_only_once_setup_succeeded(self):
        saver = _LakebaseSaver(self.tables, AsyncMock())
        cp._async_checkpointer_singleton = saver
        self.assertEqual(cp.saver_kind(saver), "memory")
        cp._async_setup_done = True
        self.assertEqual(cp.saver_kind(saver), "postgres")

    def test_postgres_is_by_identity_not_by_type(self):
        cp._async_checkpointer_singleton = _LakebaseSaver(self.tables, AsyncMock())
        cp._async_setup_done = True
        lookalike = _LakebaseSaver(self.tables, AsyncMock())
        self.assertEqual(cp.saver_kind(lookalike), "memory")

    def test_the_resolved_sync_saver_is_postgres(self):
        saver = object()
        cp._checkpointer_singleton = saver
        self.assertEqual(cp.saver_kind(saver), "memory")  # not resolved yet
        cp._checkpointer_resolved = True
        self.assertEqual(cp.saver_kind(saver), "postgres")


# --------------------------------------------------------------------------
# graph_saver_report
# --------------------------------------------------------------------------


class TestGraphSaverReport(_FreshState):
    def test_reports_each_cached_graph_by_cache_key(self):
        ready = _LakebaseSaver(self.tables, AsyncMock())
        cp._async_checkpointer_singleton = ready
        cp._async_setup_done = True
        self.graph_mod._agui_graph_cache.update(
            {
                "default": _compiled_graph(ready),
                "blend|low": _compiled_graph(MemorySaver()),
                "blend|high": _compiled_graph(None),
                "odd": SimpleNamespace(),  # no .checkpointer at all
            }
        )
        self.assertEqual(
            self.graph_mod.graph_saver_report(),
            {
                "default": "postgres",
                "blend|low": "memory",
                "blend|high": "none",
                "odd": "none",
            },
        )

    def test_an_empty_cache_is_an_empty_report(self):
        self.assertEqual(self.graph_mod.graph_saver_report(), {})

    def test_it_reads_a_copy_of_the_cache(self):
        # A graph compiled lazily while /health reads must not raise
        # "dictionary changed size during iteration".
        cache = self.graph_mod._agui_graph_cache
        cache["default"] = _compiled_graph(MemorySaver())
        real_kind = cp.saver_kind

        def kind_then_compile(saver):
            cache.setdefault("late", _compiled_graph(MemorySaver()))
            return real_kind(saver)

        with patch.object(cp, "saver_kind", kind_then_compile):
            self.assertEqual(self.graph_mod.graph_saver_report(), {"default": "memory"})

    def test_it_does_no_io(self):
        self.graph_mod._agui_graph_cache["default"] = _compiled_graph(MemorySaver())
        with (
            patch.object(cp, "get_db") as get_db,
            patch.object(cp, "get_checkpointer") as get_checkpointer,
        ):
            self.graph_mod.graph_saver_report()
        get_db.assert_not_called()
        get_checkpointer.assert_not_called()

    def test_the_per_request_responses_agent_is_not_reported(self):
        cp._checkpointer_resolved = True  # /responses has run once
        cp._checkpointer_singleton = None
        self.graph_mod._agui_graph_cache["default"] = _compiled_graph(MemorySaver())
        self.assertEqual(list(self.graph_mod.graph_saver_report()), ["default"])


# --------------------------------------------------------------------------
# conversation_durability
# --------------------------------------------------------------------------


class TestConversationDurability(_FreshState):
    def _assert_shape(self, result):
        self.assertEqual(set(result), {"state", "reason", "graphs"})
        self.assertIn(result["state"], {"durable", "ephemeral", "unknown"})
        # reason is None iff durable
        self.assertEqual(result["reason"] is None, result["state"] == "durable")

    def test_durable_when_setup_succeeded_and_every_graph_is_postgres(self):
        cp._async_setup_done = True
        report = {"default": "postgres", "blend|low": "postgres"}
        result = cp.conversation_durability(lambda: report)
        self._assert_shape(result)
        self.assertEqual(result, {"state": "durable", "reason": None, "graphs": report})

    def test_an_empty_report_after_setup_is_durable(self):
        # A graph compiled later gets the ready saver.
        cp._async_setup_done = True
        self.assertEqual(
            cp.conversation_durability(dict),
            {"state": "durable", "reason": None, "graphs": {}},
        )

    def test_reasons_in_precedence_order(self):
        cases = [
            # (init_failed, setup_done, report, reason)
            (True, False, {"a": "none", "b": "memory"}, "checkpointer_init_failed"),
            (True, False, {}, "checkpointer_init_failed"),
            (False, False, {"a": "none", "b": "memory"}, "checkpointer_not_ready"),
            (False, False, {}, "checkpointer_not_ready"),
            (False, False, {"a": "postgres"}, "checkpointer_not_ready"),
            (False, True, {"a": "memory", "b": "none"}, "graph_none"),
            (False, True, {"a": "postgres", "b": "memory"}, "graph_memory"),
        ]
        for init_failed, setup_done, report, reason in cases:
            with self.subTest(reason=reason, report=report):
                cp._async_init_failed = init_failed
                cp._async_setup_done = setup_done
                result = cp.conversation_durability(lambda: report)
                self._assert_shape(result)
                self.assertEqual(result["state"], "ephemeral")
                self.assertEqual(result["reason"], reason)
                self.assertEqual(result["graphs"], report)

    def test_unknown_only_when_the_report_raises_and_without_its_text(self):
        cp._async_setup_done = True

        def broken():
            raise RuntimeError(_SECRET_TEXT)

        with self.assertLogs(_CP_LOGGER, level="WARNING") as logs:
            result = cp.conversation_durability(broken)
        self._assert_shape(result)
        self.assertEqual(
            result, {"state": "unknown", "reason": "report_failed", "graphs": {}}
        )
        self.assertNotIn("password", json.dumps(result))
        self.assertNotIn("password", "\n".join(logs.output))


# --------------------------------------------------------------------------
# Startup: bounded retry, then a visible failure
# --------------------------------------------------------------------------


class TestStartupRetry(_FreshState):
    def _assert_failed_and_still_on_memory(self, graphs, attempts):
        self.assertFalse(cp._async_setup_done)
        self.assertTrue(cp._async_init_failed)
        self.assertEqual(cp._async_init_attempts, attempts)
        self.assertEqual(cp._graphs_on_lakebase, 0)  # nothing adopted
        for graph in graphs:
            self.assertIsInstance(graph.checkpointer, MemorySaver)
            self.assertNotIsInstance(graph.checkpointer, _LakebaseSaver)
        status = cp.checkpointer_status()
        self.assertTrue(status["init_failed"])
        self.assertEqual(status["init_attempts"], attempts)
        self.assertEqual(
            self._durability(),
            {
                "state": "ephemeral",
                "reason": "checkpointer_init_failed",
                "graphs": {"default": "memory"},
            },
        )

    def test_the_first_attempt_succeeding_adds_no_delay(self):
        with self.assertNoLogs(_CP_LOGGER, level="ERROR"):
            graphs, ready = self._boot()
        self.assertTrue(ready)
        self.assertEqual(self.sleeps, [])
        self.assertEqual(cp.checkpointer_status()["init_attempts"], 1)
        self.assertFalse(cp.checkpointer_status()["init_failed"])
        self.assertIs(graphs[0].checkpointer, cp._async_checkpointer_singleton)
        self.assertEqual(self._durability()["state"], "durable")

    def test_a_second_attempt_works_after_a_failed_pool_open(self):
        pool_open = AsyncMock(side_effect=[OSError("connection refused"), None])
        graphs, ready = self._boot(pool_open=pool_open)
        self.assertTrue(ready)
        self.assertEqual(pool_open.await_count, 2)
        self.assertEqual(self.setup.await_count, 1)
        self.assertEqual(self.sleeps, [2.0])
        self.assertEqual(cp._async_init_attempts, 2)
        self.assertFalse(cp._async_init_failed)
        self.assertIs(graphs[0].checkpointer, cp._async_checkpointer_singleton)
        self.assertEqual(
            self._durability(),
            {"state": "durable", "reason": None, "graphs": {"default": "postgres"}},
        )

    def test_a_second_attempt_works_after_a_failed_setup(self):
        setup = AsyncMock(side_effect=[PermissionError("no grant"), None])
        graphs, ready = self._boot(setup=setup)
        self.assertTrue(ready)
        self.assertEqual(self.pool.open.await_count, 1)  # the pool stays open
        self.assertEqual(setup.await_count, 2)  # setup() reruns...
        self.assertEqual(len(self.savers_built), 1)  # ...on the one saver
        self.assertEqual(self.sleeps, [2.0])
        self.assertEqual(cp._async_init_attempts, 2)
        self.assertIs(graphs[0].checkpointer, cp._async_checkpointer_singleton)
        self.assertEqual(self._durability()["state"], "durable")

    def test_every_attempt_failing_is_recorded_and_logged_once(self):
        setup = AsyncMock(side_effect=PermissionError(_SECRET_TEXT))
        with self.assertLogs(_CP_LOGGER, level="ERROR") as logs:
            graphs, ready = self._boot(setup=setup)
        self.assertFalse(ready)
        self.assertEqual(setup.await_count, 3)
        self.assertEqual(self.sleeps, [2.0, 5.0])
        self._assert_failed_and_still_on_memory(graphs, attempts=3)
        errors = [r for r in logs.records if r.levelno >= logging.ERROR]
        self.assertEqual(len(errors), 1)
        message = errors[0].getMessage()
        self.assertIn("PermissionError", message)
        self.assertIn("3 attempt(s)", message)
        self.assertNotIn("password", message)

    def test_a_false_return_counts_as_a_failed_attempt(self):
        init = AsyncMock(return_value=False)
        with (
            patch.object(cp, "init_async_checkpointer", init),
            self.assertLogs(_CP_LOGGER, level="ERROR"),
        ):
            graphs, ready = self._boot()
        self.assertFalse(ready)
        self.assertEqual(init.await_count, 3)
        self._assert_failed_and_still_on_memory(graphs, attempts=3)

    def test_a_raise_counts_as_a_failed_attempt(self):
        # init_async_checkpointer raises through when get_async_pool() does
        # (checkpointer.py, outside its try blocks).
        init = AsyncMock(side_effect=[ConnectionResetError("reset"), True])
        with patch.object(cp, "init_async_checkpointer", init):
            _, ready = self._boot()
        self.assertTrue(ready)
        self.assertEqual(init.await_count, 2)
        self.assertFalse(cp._async_init_failed)

        self._restart()
        init = AsyncMock(side_effect=ConnectionResetError("reset"))
        with (
            patch.object(cp, "init_async_checkpointer", init),
            self.assertLogs(_CP_LOGGER, level="ERROR") as logs,
        ):
            graphs, ready = self._boot()
        self.assertFalse(ready)
        self._assert_failed_and_still_on_memory(graphs, attempts=3)
        self.assertIn("ConnectionResetError", logs.records[-1].getMessage())

    def test_the_deadline_counts_as_a_failure(self):
        setup = AsyncMock(side_effect=_hang)
        with (
            patch.object(cp, "INIT_DEADLINE_S", 0.05),
            self.assertLogs(_CP_LOGGER, level="ERROR") as logs,
        ):
            graphs, ready = self._boot(setup=setup)
        self.assertFalse(ready)
        self._assert_failed_and_still_on_memory(graphs, attempts=1)
        message = logs.records[-1].getMessage()
        self.assertIn("deadline", message)
        self.assertIn("TimeoutError", message)

    def test_the_real_deadline_and_backoff(self):
        self.assertEqual(cp.INIT_MAX_ATTEMPTS, 3)
        self.assertEqual(cp.INIT_RETRY_DELAYS_S, (2.0, 5.0))
        self.assertEqual(cp.INIT_DEADLINE_S, 45.0)

    def test_a_cancelled_startup_is_a_failure_and_still_cancels(self):
        setup = AsyncMock(side_effect=_hang)

        async def process():
            graphs = [self.graph_mod.get_agui_graph()]
            task = asyncio.create_task(cp.bootstrap_async_checkpointer())
            while not setup.await_count:
                await _REAL_SLEEP(0)
            task.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await task
            return graphs

        with (
            self._process(setup=setup),
            self.assertLogs(_CP_LOGGER, level="ERROR") as logs,
        ):
            graphs = asyncio.run(process())
        self._assert_failed_and_still_on_memory(graphs, attempts=1)
        self.assertIn("cancelled", logs.records[-1].getMessage())

    def test_no_retry_or_adoption_after_serving_starts(self):
        # The contract: startup only. Nothing schedules a background task.
        src = (_AGENT_APP_DIR / "services" / "checkpointer.py").read_text()
        main_src = (_AGENT_APP_DIR / "main.py").read_text()
        hook = main_src[main_src.index("async def _bootstrap_async_checkpointer") :]
        hook = hook[: hook.index("\n@app.")]
        for text in (src, hook):
            self.assertNotIn("create_task", text)
            self.assertNotIn("ensure_future", text)
        self.assertIn("await bootstrap_async_checkpointer()", hook)


class TestTheDeadlineHoldsOnTheRealPool(_FreshState):
    """The real AsyncConnectionPool, AgentLakehouseDB credential callback and
    AsyncPostgresSaver; only the SDK client is fake, and minting a credential
    blocks (a slow credential service).

    psycopg_pool calls a sync conninfo callable on the event loop. When the
    async pool used one, that call held the loop, so wait_for could not fire
    and startup overran its 45s deadline by however long the SDK took.
    """

    _BLOCK_S = 5.0

    def _db(self, release: threading.Event, calls: list):
        from services.lakehouse_db import AgentLakehouseDB

        def slow_credential(**_kwargs):
            calls.append(threading.current_thread().name)
            release.wait(self._BLOCK_S)
            raise RuntimeError("credential service unavailable")

        def no_oauth_token():
            raise RuntimeError("no OAuth token either")

        # No real SDK client and no sync pool: nothing here reaches a network.
        db = AgentLakehouseDB.__new__(AgentLakehouseDB)
        db.workspace_client = SimpleNamespace(
            postgres=SimpleNamespace(generate_database_credential=slow_credential),
            config=SimpleNamespace(oauth_token=no_oauth_token),
        )
        db._connection_pool = None
        db._async_connection_pool = None
        return db

    def test_the_async_pool_mints_credentials_off_the_loop(self):
        db = self._db(threading.Event(), [])
        conninfo = db.get_async_pool().conninfo
        self.assertTrue(asyncio.iscoroutinefunction(conninfo))
        self.assertEqual(conninfo.__name__, "_fresh_conninfo_async")

    def test_a_blocked_credential_call_cannot_hold_startup_past_the_deadline(self):
        release, calls, gaps = threading.Event(), [], []
        db = self._db(release, calls)

        async def heartbeat(stop: asyncio.Event):
            last = time.monotonic()
            while not stop.is_set():
                await _REAL_SLEEP(0.01)
                now = time.monotonic()
                gaps.append(now - last)
                last = now

        async def process():
            stop = asyncio.Event()
            beat = asyncio.create_task(heartbeat(stop))
            started = time.monotonic()
            ready = await cp.bootstrap_async_checkpointer()
            elapsed = time.monotonic() - started
            stop.set()
            await beat
            release.set()
            await db.get_async_pool().close(timeout=2)
            return ready, elapsed

        with (
            patch.object(cp, "get_db", return_value=db),
            patch.object(
                cp,
                "lakebase_operation_span",
                lambda *a, **k: contextlib.nullcontext(),
            ),
            patch.object(cp, "INIT_DEADLINE_S", 0.3),
            self.assertLogs(_CP_LOGGER, level="ERROR") as logs,
        ):
            ready, elapsed = asyncio.run(process())

        self.assertTrue(calls, "the pool never asked for a credential")
        self.assertNotEqual(calls[0], threading.main_thread().name)
        self.assertFalse(ready)
        self.assertLess(elapsed, 1.5)  # the credential call blocks for 5s
        self.assertLess(max(gaps), 0.25)  # the loop kept running throughout
        self.assertIsInstance(cp._async_checkpointer_singleton, cp.AsyncPostgresSaver)
        self.assertFalse(cp._async_setup_done)
        self.assertTrue(cp._async_init_failed)
        self.assertIn("deadline", logs.records[-1].getMessage())

    def test_a_slow_first_get_db_cannot_hold_startup_past_the_deadline(self):
        # get_db() is normally built at import (get_store); if it was not, its
        # SDK client and sync pool are built on the startup path, in a thread.
        release, calls = threading.Event(), []

        def slow_get_db():
            calls.append(threading.current_thread().name)
            release.wait(self._BLOCK_S)
            raise RuntimeError("workspace client unavailable")

        async def process():
            started = time.monotonic()
            ready = await cp.bootstrap_async_checkpointer()
            elapsed = time.monotonic() - started
            release.set()
            return ready, elapsed

        with (
            patch.object(cp, "get_db", slow_get_db),
            patch.object(cp, "INIT_DEADLINE_S", 0.3),
            self.assertLogs(_CP_LOGGER, level="ERROR"),
        ):
            ready, elapsed = asyncio.run(process())
        self.assertFalse(ready)
        self.assertLess(elapsed, 1.5)
        self.assertNotEqual(calls[0], threading.main_thread().name)
        self.assertTrue(cp._async_init_failed)


# --------------------------------------------------------------------------
# The real /health handler
# --------------------------------------------------------------------------


def _health_app(graph_saver_report) -> FastAPI:
    """main.py's health() handler, run as written, without importing main
    (which compiles graphs and mounts every endpoint at import)."""
    main_py = _AGENT_APP_DIR / "main.py"
    tree = ast.parse(main_py.read_text())
    handler = next(
        node
        for node in tree.body
        if isinstance(node, ast.AsyncFunctionDef) and node.name == "health"
    )
    handler.decorator_list = []
    namespace = {
        "os": os,
        "kg_status": lambda: {"enabled": False},
        "_ROUTING_BOOT": {"enabled": False, "reason": "not initialized"},
        "_ROUTING_TURNS": {},
        "graph_saver_report": graph_saver_report,
    }
    module = ast.Module(body=[handler], type_ignores=[])
    exec(compile(module, str(main_py), "exec"), namespace)  # noqa: S102
    app = FastAPI()
    app.get("/health")(namespace["health"])
    return app


class TestHealthEndpoint(_FreshState):
    def _get_health(self, report=None):
        app = _health_app(report or self.graph_mod.graph_saver_report)
        with TestClient(app) as client:
            response = client.get("/health")
        self.assertEqual(response.status_code, 200)
        return response

    def _assert_existing_keys_kept(self, body):
        for key in ("service", "version", "routing", "routing_turns", "kg"):
            self.assertIn(key, body)
        for key in (
            "async_pool_opened",
            "async_setup_done",
            "sync_resolved",
            "sync_available",
            "agui_graphs_on_lakebase",
            "agui_graphs_on_memory",
            "init_failed",
            "init_attempts",
        ):
            self.assertIn(key, body["checkpointer"])

    def test_a_forced_checkpointer_failure_reads_degraded_with_its_reason(self):
        setup = AsyncMock(side_effect=PermissionError(_SECRET_TEXT))
        with self.assertLogs(_CP_LOGGER, level="ERROR"):
            self._boot(keys=("default", "blend|low"), setup=setup)
        response = self._get_health()
        body = response.json()
        self.assertEqual(body["status"], "degraded")
        self.assertEqual(
            body["conversation_durability"],
            {
                "state": "ephemeral",
                "reason": "checkpointer_init_failed",
                "graphs": {"default": "memory", "blend|low": "memory"},
            },
        )
        self.assertIs(body["checkpointer"]["init_failed"], True)
        self.assertEqual(body["checkpointer"]["init_attempts"], 3)
        self._assert_existing_keys_kept(body)
        self.assertNotIn("password", response.text)
        self.assertNotIn("PermissionError", response.text)

    def test_a_good_boot_reads_healthy_and_durable(self):
        self._boot(keys=("default", "blend|low"))
        body = self._get_health().json()
        self.assertEqual(body["status"], "healthy")
        self.assertEqual(
            body["conversation_durability"],
            {
                "state": "durable",
                "reason": None,
                "graphs": {"default": "postgres", "blend|low": "postgres"},
            },
        )
        self.assertIs(body["checkpointer"]["init_failed"], False)
        self.assertEqual(body["checkpointer"]["init_attempts"], 1)
        self._assert_existing_keys_kept(body)

    def test_before_the_startup_hook_it_reads_not_ready(self):
        self.graph_mod._agui_graph_cache["default"] = _compiled_graph(MemorySaver())
        body = self._get_health().json()
        self.assertEqual(body["status"], "degraded")
        self.assertEqual(
            body["conversation_durability"]["reason"], "checkpointer_not_ready"
        )

    def test_a_graph_left_on_memory_after_setup_reads_degraded(self):
        self._boot()
        self.graph_mod._agui_graph_cache["blend|high"] = _compiled_graph(MemorySaver())
        body = self._get_health().json()
        self.assertEqual(body["status"], "degraded")
        self.assertEqual(body["conversation_durability"]["reason"], "graph_memory")

    def test_a_graph_with_no_saver_reads_degraded(self):
        self._boot()
        self.graph_mod._agui_graph_cache["blend|high"] = _compiled_graph(None)
        body = self._get_health().json()
        self.assertEqual(body["status"], "degraded")
        self.assertEqual(body["conversation_durability"]["reason"], "graph_none")

    def test_a_failing_report_reads_unknown_and_still_200(self):
        self._boot()

        def broken():
            raise RuntimeError(_SECRET_TEXT)

        response = self._get_health(report=broken)
        body = response.json()
        self.assertEqual(body["status"], "degraded")
        self.assertEqual(
            body["conversation_durability"],
            {"state": "unknown", "reason": "report_failed", "graphs": {}},
        )
        self.assertNotIn("password", response.text)

    def test_health_names_the_lakebase_branch_and_no_fault_by_default(self):
        from config import settings

        self._boot()
        for endpoint, branch in (
            (
                "projects/lakercm-dev/branches/production/endpoints/primary",
                "production",
            ),
            ("projects/lakercm-dev/branches/pv3/endpoints/primary", "pv3"),
            ("", None),
        ):
            with self.subTest(endpoint=endpoint):
                with patch.object(settings, "endpoint_name", endpoint):
                    body = self._get_health().json()
                self.assertEqual(body["lakebase_branch"], branch)
                self.assertIsNone(body["preview_fault"])


# --------------------------------------------------------------------------
# Which Lakebase branch the agent is on (lakebase_branch on /health)
# --------------------------------------------------------------------------


class TestLakebaseBranch(unittest.TestCase):
    def test_the_branch_segment_of_an_endpoint_name(self):
        cases = {
            "projects/lakercm-dev/branches/production/endpoints/primary": "production",
            "projects/lakercm-dev/branches/pv1/endpoints/primary": "pv1",
            "projects/lakercm/branches/br-abc-123/endpoints/ep-x": "br-abc-123",
            " projects/p/branches/pv2/endpoints/e\n": "pv2",
        }
        for endpoint, branch in cases.items():
            with self.subTest(endpoint=endpoint):
                self.assertEqual(cp.lakebase_branch(endpoint), branch)

    def test_none_for_anything_else(self):
        for endpoint in (
            None,
            "",
            "projects/p/branches/pv1",
            "projects/p/branches//endpoints/e",
            "projects/p/branches/pv1/endpoints/e/extra",
            "branches/pv1/endpoints/e",
            "projects/p/branches/pv 1/endpoints/e",
            "postgresql://host/db",
        ):
            with self.subTest(endpoint=endpoint):
                self.assertIsNone(cp.lakebase_branch(endpoint))


# --------------------------------------------------------------------------
# The preview-only fault switch (services/preview_fault.py)
# --------------------------------------------------------------------------


class TestPreviewFault(_FreshState):
    _SLOT = "lakercm-agent-pv3"

    def setUp(self):
        super().setUp()
        from services import preview_fault as pf

        self.pf = pf
        self._warned = set(pf._warned)
        pf._warned.clear()
        self._environ = patch.dict(os.environ)
        self._environ.start()
        for name in (pf.ENV_FAULT, pf.ENV_APP_NAME):
            os.environ.pop(name, None)

    def tearDown(self):
        self._environ.stop()
        self.pf._warned.clear()
        self.pf._warned.update(self._warned)
        super().tearDown()

    def _set(self, fault, app):
        os.environ[self.pf.ENV_FAULT] = fault
        if app is None:
            os.environ.pop(self.pf.ENV_APP_NAME, None)
        else:
            os.environ[self.pf.ENV_APP_NAME] = app

    def _health(self):
        with TestClient(_health_app(self.graph_mod.graph_saver_report)) as client:
            response = client.get("/health")
        self.assertEqual(response.status_code, 200)
        return response.json()

    def test_on_a_slot_every_attempt_fails_and_health_reads_ephemeral(self):
        self._set("checkpointer_init", self._SLOT)
        with self.assertLogs(_CP_LOGGER, level="ERROR") as logs:
            graphs, ready = self._boot(keys=("default", "blend|low"))
        self.assertFalse(ready)
        # The same evidence a real failure gives: 3 attempts, 2s then 5s apart.
        self.assertEqual(cp._async_init_attempts, 3)
        self.assertEqual(self.sleeps, [2.0, 5.0])
        self.assertTrue(cp._async_init_failed)
        self.assertFalse(cp._async_setup_done)
        self.assertIn("PreviewFaultError", logs.records[-1].getMessage())
        # The checkpointer's own Lakebase steps are bypassed: the async pool
        # never opens and setup() never runs. (Import-time get_store() can
        # still open the sync pool; that isn't what this test covers.)
        self.pool.open.assert_not_awaited()
        self.setup.assert_not_awaited()
        for graph in graphs:
            self.assertIsInstance(graph.checkpointer, MemorySaver)
        body = self._health()
        self.assertEqual(body["status"], "degraded")
        self.assertEqual(
            body["conversation_durability"],
            {
                "state": "ephemeral",
                "reason": "checkpointer_init_failed",
                "graphs": {"default": "memory", "blend|low": "memory"},
            },
        )
        self.assertIs(body["checkpointer"]["init_failed"], True)
        self.assertEqual(body["checkpointer"]["init_attempts"], 3)
        self.assertEqual(body["preview_fault"], "checkpointer_init")

    def test_ignored_on_dev_prod_and_with_no_app_name(self):
        for app in ("lakercm-agent-dev", "lakercm-agent", None):
            for fault in ("checkpointer_init", "startup"):
                with self.subTest(app=app, fault=fault):
                    self._restart()
                    self._set(fault, app)
                    with self.assertNoLogs(_CP_LOGGER, level="ERROR"):
                        _, ready = self._boot()
                    self.assertTrue(ready)
                    self.assertEqual(self.setup.await_count, 1)
                    self.assertEqual(self._durability()["state"], "durable")
                    body = self._health()
                    self.assertEqual(body["status"], "healthy")
                    self.assertIsNone(body["preview_fault"])

    def test_the_startup_value_does_not_touch_the_checkpointer(self):
        # It fails the startup hook in main.py instead (test_preview_fault.py).
        self._set("startup", self._SLOT)
        _, ready = self._boot()
        self.assertTrue(ready)
        self.assertEqual(self._durability()["state"], "durable")

    def test_the_sync_saver_runs_stateless_on_a_slot_only(self):
        built = []

        class _Saver:
            def __init__(self, pool):
                built.append(pool)

            def setup(self):
                return None

        fake_db = SimpleNamespace(get_pool=lambda: "sync-pool")
        with (
            patch.object(cp, "get_db", return_value=fake_db) as get_db,
            patch.object(cp, "PostgresSaver", _Saver),
        ):
            self._set("checkpointer_init", self._SLOT)
            self.assertIsNone(cp.get_checkpointer())
            self.assertTrue(cp._checkpointer_resolved)
            get_db.assert_not_called()

            self._restart()
            self._set("checkpointer_init", "lakercm-agent-dev")
            self.assertIsInstance(cp.get_checkpointer(), _Saver)
            self.assertEqual(built, ["sync-pool"])

    def test_recovery_is_a_redeploy_without_the_fault_and_keeps_history(self):
        config = {"configurable": {"thread_id": "t-fault"}}
        (durable,), ready = self._boot()
        self.assertTrue(ready)
        asyncio.run(durable.ainvoke({"log": ["before the fault"]}, config))

        self._restart()  # redeploy with the fault on
        self._set("checkpointer_init", self._SLOT)
        with self.assertLogs(_CP_LOGGER, level="ERROR"):
            (faulted,), ready = self._boot()
        self.assertFalse(ready)
        self.assertEqual(self._durability()["state"], "ephemeral")
        self.assertEqual(asyncio.run(faulted.aget_state(config)).values, {})

        self._restart()  # redeploy without it: the app can't recover by itself
        self._set("none", self._SLOT)
        (recovered,), ready = self._boot()
        self.assertTrue(ready)
        self.assertEqual(self._durability()["state"], "durable")
        self.assertEqual(
            asyncio.run(recovered.aget_state(config)).values,
            {"log": ["before the fault", "reply"]},
        )


# --------------------------------------------------------------------------
# Restart
# --------------------------------------------------------------------------


class TestRestartKeepsHistory(_FreshState):
    _CONFIG = {"configurable": {"thread_id": "t-restart"}}

    def _turn(self, graph, text):
        return asyncio.run(graph.ainvoke({"log": [text]}, self._CONFIG))

    def _history(self, graph):
        return asyncio.run(graph.aget_state(self._CONFIG)).values

    def test_two_boots_on_one_set_of_tables_keep_a_thread(self):
        (first,), ready = self._boot()
        self.assertTrue(ready)
        self.assertEqual(self._durability()["state"], "durable")
        self._turn(first, "before restart")
        first_saver = cp._async_checkpointer_singleton

        self._restart()
        (second,), ready = self._boot()
        self.assertTrue(ready)
        self.assertEqual(self._durability()["state"], "durable")
        self.assertIsNot(second, first)  # a new process: new graph, new saver
        self.assertIsNot(cp._async_checkpointer_singleton, first_saver)
        self.assertEqual(self._history(second), {"log": ["before restart", "reply"]})
        self.assertEqual(
            self._turn(second, "after restart"),
            {"log": ["before restart", "reply", "after restart", "reply"]},
        )

    def test_a_thread_begun_on_memory_is_gone_after_a_restart(self):
        # Why /health warns while ephemeral: the warning is true.
        setup = AsyncMock(side_effect=PermissionError("no grant"))
        with self.assertLogs(_CP_LOGGER, level="ERROR"):
            (first,), _ = self._boot(setup=setup)
        self.assertEqual(self._durability()["state"], "ephemeral")
        self._turn(first, "before restart")
        self.assertEqual(self._history(first), {"log": ["before restart", "reply"]})

        self._restart()
        (second,), ready = self._boot()
        self.assertTrue(ready)
        self.assertEqual(self._history(second), {})


class TestSourceContract(unittest.TestCase):
    """Wiring a reader should not have to prove."""

    def test_health_derives_status_from_conversation_durability(self):
        tree = ast.parse((_AGENT_APP_DIR / "main.py").read_text())
        handler = next(
            node
            for node in tree.body
            if isinstance(node, ast.AsyncFunctionDef) and node.name == "health"
        )
        body = ast.unparse(handler)
        self.assertIn("conversation_durability(graph_saver_report)", body)
        self.assertIn("'conversation_durability': durability", body)
        self.assertNotIn("HTTPException", body)
        self.assertNotIn("status_code", body)

    def test_the_startup_hook_no_longer_warns_and_forgets(self):
        main_src = (_AGENT_APP_DIR / "main.py").read_text()
        hook = main_src[main_src.index("async def _bootstrap_async_checkpointer") :]
        hook = hook[: hook.index("\n@app.")]
        self.assertNotIn("logger.warning", hook)
        self.assertNotIn("await init_async_checkpointer()", hook)

    def test_the_startup_fault_hook_runs_first_and_only_raises(self):
        # FastAPI runs startup hooks in registration order: the preview fault
        # must fail the boot before the checkpointer hook opens the async pool
        # or runs setup(). (Import-time get_store() runs before either hook.)
        tree = ast.parse((_AGENT_APP_DIR / "main.py").read_text())
        startup = [
            node
            for node in tree.body
            if isinstance(node, ast.AsyncFunctionDef)
            and any(
                "on_event" in ast.unparse(d) and "'startup'" in ast.unparse(d)
                for d in node.decorator_list
            )
        ]
        names = [node.name for node in startup]
        self.assertEqual(
            names[:2], ["_preview_startup_fault", "_bootstrap_async_checkpointer"]
        )
        self.assertIn("raise_if_startup_fault()", ast.unparse(startup[0]))


if __name__ == "__main__":
    unittest.main()
