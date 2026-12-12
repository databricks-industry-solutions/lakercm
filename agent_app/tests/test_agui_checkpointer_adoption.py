"""The AG-UI graphs move off their boot-time MemorySaver onto Lakebase.

AsyncPostgresSaver binds the running event loop in its constructor, so the
AG-UI graphs, compiled at module import where no loop runs, could never be
given it: building it there raised "no running event loop" at every boot and
each graph fell back to a MemorySaver. Every AG-UI conversation's state lived
in process memory, lost on restart, never evicted and untouched by
delete_thread, while /health on dev reported "healthy".

Run from agent_app/:  python3 -m unittest tests.test_agui_checkpointer_adoption
"""

from __future__ import annotations

import asyncio
import contextlib
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from typing import TypedDict
from unittest.mock import AsyncMock, patch

_AGENT_APP_DIR = Path(__file__).resolve().parents[1]
if str(_AGENT_APP_DIR) not in sys.path:
    sys.path.insert(0, str(_AGENT_APP_DIR))

from ag_ui_langgraph import LangGraphAgent  # noqa: E402
from langgraph.checkpoint.memory import MemorySaver  # noqa: E402
from langgraph.graph import END, START, StateGraph  # noqa: E402

from services import checkpointer as cp  # noqa: E402


class _State(TypedDict):
    turns: int


def _compiled_graph(saver):
    builder = StateGraph(_State)
    builder.add_node("step", lambda state: {"turns": state["turns"] + 1})
    builder.add_edge(START, "step")
    builder.add_edge("step", END)
    return builder.compile(checkpointer=saver)


class _FreshModuleState(unittest.TestCase):
    """Each test starts from an unconfigured checkpointer module."""

    def setUp(self):
        self._saved = (
            cp._async_checkpointer_singleton,
            cp._async_pool_opened,
            cp._async_setup_done,
            list(cp._graphs_awaiting_lakebase),
            cp._graphs_on_lakebase,
        )
        cp._async_checkpointer_singleton = None
        cp._async_pool_opened = False
        cp._async_setup_done = False
        cp._graphs_awaiting_lakebase.clear()
        cp._graphs_on_lakebase = 0

    def tearDown(self):
        singleton, pool_opened, setup_done, held, on_lakebase = self._saved
        cp._async_checkpointer_singleton = singleton
        cp._async_pool_opened = pool_opened
        cp._async_setup_done = setup_done
        cp._graphs_awaiting_lakebase[:] = held
        cp._graphs_on_lakebase = on_lakebase


class TestTheSaverWaitsForTheLoop(_FreshModuleState):
    def test_without_a_running_loop_there_is_no_saver_and_no_error(self):
        with patch.object(cp, "get_db") as get_db:
            self.assertIsNone(cp.get_async_checkpointer())
        get_db.assert_not_called()

    def test_inside_the_loop_the_saver_binds_that_loop(self):
        pool = object()  # the saver only stores its connection until first use
        fake_db = SimpleNamespace(get_async_pool=lambda: pool)

        async def build():
            with patch.object(cp, "get_db", return_value=fake_db):
                return cp.get_async_checkpointer(), asyncio.get_running_loop()

        saver, loop = asyncio.run(build())
        self.assertIsInstance(saver, cp.AsyncPostgresSaver)
        self.assertIs(saver.conn, pool)
        self.assertIs(saver.loop, loop)


class TestHeldGraphsMoveOntoLakebase(_FreshModuleState):
    def _held_graph_and_savers(self):
        boot, lakebase = MemorySaver(), MemorySaver()  # stand-in for Lakebase
        graph = _compiled_graph(boot)
        cp.hold_for_lakebase(graph)
        cp._async_checkpointer_singleton = lakebase
        return graph, boot, lakebase

    def test_after_setup_a_held_graph_runs_on_the_adopted_saver(self):
        graph, boot, lakebase = self._held_graph_and_savers()
        cp._async_setup_done = True

        self.assertEqual(cp.adopt_lakebase_checkpointer(), 1)

        config = {"configurable": {"thread_id": "t-1"}}
        asyncio.run(graph.ainvoke({"turns": 0}, config))
        self.assertIsNotNone(lakebase.get_tuple(config))
        self.assertIsNone(boot.get_tuple(config))
        status = cp.checkpointer_status()
        self.assertEqual(
            (status["agui_graphs_on_lakebase"], status["agui_graphs_on_memory"]),
            (1, 0),
        )

    def test_a_per_request_clone_runs_on_the_adopted_saver_too(self):
        # add_langgraph_fastapi_endpoint clones the agent for every request;
        # the clone reuses the graph object, so one move covers every turn.
        graph, _, lakebase = self._held_graph_and_savers()
        cp._async_setup_done = True
        agent = LangGraphAgent(name="lakercm_agent", graph=graph)

        cp.adopt_lakebase_checkpointer()

        self.assertIs(agent.clone().graph.checkpointer, lakebase)

    def test_nothing_moves_when_setup_failed(self):
        graph, boot, _ = self._held_graph_and_savers()
        cp._async_setup_done = False

        self.assertEqual(cp.adopt_lakebase_checkpointer(), 0)

        self.assertIs(graph.checkpointer, boot)
        self.assertEqual(cp.checkpointer_status()["agui_graphs_on_memory"], 1)


class TestUvicornBootThenStartup(_FreshModuleState):
    """Uvicorn's order: `config.load()` imports main:app inside the running
    loop (Server._serve), compiling every AG-UI graph, then the startup hook
    opens the pool, runs setup() and moves the held graphs.

    With a loop at import, get_async_checkpointer() can already build a saver.
    The graphs used to be compiled straight onto it and never held, so after
    a good setup /health counted none of them, and after a failed one they
    kept the broken saver while the log said they stayed on memory.
    """

    _TIERS = ("default", "low", "high")

    def _boot(self, pool_error=None, setup_error=None):
        from agent import graph as graph_mod

        pool = SimpleNamespace(open=AsyncMock(side_effect=pool_error))
        fake_db = SimpleNamespace(get_async_pool=lambda: pool)

        async def serve():
            # config.load(): main:app's import, inside the serving loop.
            graphs = [graph_mod.get_agui_graph(cache_key=k) for k in self._TIERS]
            at_import = cp.checkpointer_status()
            # main._bootstrap_async_checkpointer
            if await cp.init_async_checkpointer():
                cp.adopt_lakebase_checkpointer()
            return graphs, at_import, asyncio.get_running_loop()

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
                patch.object(
                    cp.AsyncPostgresSaver,
                    "setup",
                    new=AsyncMock(side_effect=setup_error),
                )
            )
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
            stack.enter_context(patch.dict(graph_mod._agui_graph_cache, clear=True))
            return asyncio.run(serve())

    def test_every_graph_is_held_on_memory_at_import_inside_the_loop(self):
        graphs, at_import, _ = self._boot(setup_error=RuntimeError("no grant"))

        for graph in graphs:
            self.assertIsInstance(graph.checkpointer, MemorySaver)
        self.assertEqual(
            (at_import["agui_graphs_on_lakebase"], at_import["agui_graphs_on_memory"]),
            (0, len(self._TIERS)),
        )

    def test_after_a_good_setup_every_graph_is_on_lakebase(self):
        graphs, _, loop = self._boot()

        saver = cp._async_checkpointer_singleton
        self.assertIsInstance(saver, cp.AsyncPostgresSaver)
        self.assertIs(saver.loop, loop)  # built in the startup hook's loop
        for graph in graphs:
            self.assertIs(graph.checkpointer, saver)
        status = cp.checkpointer_status()
        self.assertTrue(status["async_setup_done"])
        self.assertEqual(
            (status["agui_graphs_on_lakebase"], status["agui_graphs_on_memory"]),
            (len(self._TIERS), 0),
        )

    def _assert_every_graph_kept_a_working_memory_saver(self, graphs):
        status = cp.checkpointer_status()
        self.assertFalse(status["async_setup_done"])  # /health: degraded
        self.assertEqual(
            (status["agui_graphs_on_lakebase"], status["agui_graphs_on_memory"]),
            (0, len(self._TIERS)),
        )
        for graph in graphs:
            self.assertIsInstance(graph.checkpointer, MemorySaver)
        config = {"configurable": {"thread_id": "t-1"}}
        asyncio.run(graphs[0].ainvoke({"turns": 0}, config))
        self.assertIsNotNone(graphs[0].checkpointer.get_tuple(config))

    def test_after_a_failed_setup_the_graphs_stay_on_memory(self):
        graphs, _, _ = self._boot(setup_error=RuntimeError("permission denied"))
        self._assert_every_graph_kept_a_working_memory_saver(graphs)

    def test_after_a_failed_pool_open_the_graphs_stay_on_memory(self):
        graphs, _, _ = self._boot(pool_error=OSError("connection refused"))
        self._assert_every_graph_kept_a_working_memory_saver(graphs)


class TestTheWiring(unittest.TestCase):
    """Source-level: the two call sites that make the move happen."""

    def test_the_memory_fallback_graph_is_held_for_lakebase(self):
        src = (_AGENT_APP_DIR / "agent" / "graph.py").read_text()
        fallback = src[src.index("checkpointer=MemorySaver()") :]
        fallback = fallback[: fallback.index("except Exception")]
        self.assertIn("hold_for_lakebase(agent)", fallback)

    def test_startup_moves_the_graphs_once_setup_has_run(self):
        src = (_AGENT_APP_DIR / "main.py").read_text()
        hook = src[src.index("async def _bootstrap_async_checkpointer") :]
        hook = hook[: hook.index("\n@app.")]
        self.assertIn("await bootstrap_async_checkpointer()", hook)
        cp_src = (_AGENT_APP_DIR / "services" / "checkpointer.py").read_text()
        boot = cp_src[cp_src.index("async def bootstrap_async_checkpointer") :]
        self.assertLess(
            boot.index("await init_async_checkpointer_with_retry()"),
            boot.index("adopt_lakebase_checkpointer()"),
        )

    def test_health_is_degraded_while_a_graph_is_on_memory(self):
        # Behaviour: tests/test_conversation_durability.py runs this handler.
        src = (_AGENT_APP_DIR / "main.py").read_text()
        health = src[src.index("async def health") :]
        self.assertIn("conversation_durability(graph_saver_report)", health)
        self.assertIn('durability["state"] == "durable"', health)


if __name__ == "__main__":
    unittest.main()
