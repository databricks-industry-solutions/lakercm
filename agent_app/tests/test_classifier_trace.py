"""The routing classifier's model call no longer roots a trace of its own.

On agent-traces_pv2 the scheduled scorers' assessments landed on a trace whose
only content was the routing classifier's call (response "high"), not on
agent_turn: resolve_tier ran before the turn's span opened, so MLflow's
LangChain tracer made the classifier call a root trace.

The fix, in main.py:
  * AG-UI: _TracedAGUIAgent.run resolves the tier inside agent_turn_agui's span
    (_resolve_routing), so the classifier's call is a child of the turn.
  * /responses: the turn's span opens later, in the worker thread, so the
    classifier's call runs under mlflow.tracing.context(enabled=False). That's
    a ContextVar scoped to the call, not services.tracing.tracing_disabled(),
    which flips the process-wide switch and would blank concurrent turns.

These tests drive the real MLflow tracer (the one autolog injects) on a local
sqlite store, around a fake chat model, in the shapes main.py now uses, then
read main.py to check it uses those shapes.

Run from agent_app/:  python3 -m pytest tests/test_classifier_trace.py
"""

from __future__ import annotations

import ast
import asyncio
import sys
import threading
from pathlib import Path

import pytest

_AGENT_APP_DIR = Path(__file__).resolve().parents[1]
if str(_AGENT_APP_DIR) not in sys.path:
    sys.path.insert(0, str(_AGENT_APP_DIR))

ANSWER = "Two documents are waiting for review."


@pytest.fixture
def mlflow_local(tmp_path, monkeypatch):
    import mlflow

    monkeypatch.setenv("MLFLOW_ENABLE_ASYNC_TRACE_LOGGING", "false")
    previous = mlflow.get_tracking_uri()
    mlflow.set_tracking_uri(f"sqlite:///{tmp_path / 'mlflow.db'}")
    experiment = mlflow.set_experiment("d23-classifier-trace")
    try:
        yield mlflow, experiment.experiment_id
    finally:
        mlflow.tracing.enable()
        mlflow.set_tracking_uri(previous)


def _classify():
    """One classifier call through the tracer autolog injects."""
    from langchain_core.language_models.fake_chat_models import FakeListChatModel
    from mlflow.langchain.langchain_tracer import MlflowLangchainTracer

    model = FakeListChatModel(responses=["high"])
    return model.ainvoke(
        "Classify the complexity of this request.",
        config={"callbacks": [MlflowLangchainTracer()]},
    )


def _traces(mlflow, experiment_id):
    return mlflow.search_traces(experiment_ids=[experiment_id], return_type="list")


def _root(trace):
    (root,) = [s for s in trace.data.spans if s.parent_id is None]
    return root


def test_unwrapped_the_classifier_roots_its_own_trace(mlflow_local):
    # The bug, reproduced: this is the trace the scorers were assessing.
    mlflow, exp = mlflow_local
    asyncio.run(_classify())
    (trace,) = _traces(mlflow, exp)
    assert _root(trace).span_type == "CHAT_MODEL"


def test_agui_shape_nests_the_classifier_under_the_turn(mlflow_local):
    mlflow, exp = mlflow_local

    async def turn():
        with mlflow.start_span(name="agent_turn_agui", span_type="CHAIN") as span:
            await _classify()
            span.set_outputs({"messages": [{"role": "assistant", "content": ANSWER}]})

    asyncio.run(turn())
    (trace,) = _traces(mlflow, exp)
    root = _root(trace)
    assert root.name == "agent_turn_agui"
    children = [s for s in trace.data.spans if s.parent_id == root.span_id]
    assert [s.span_type for s in children] == ["CHAT_MODEL"]
    assert ANSWER in str(root.outputs)


def test_responses_shape_gives_one_root_trace_with_the_answer(mlflow_local):
    mlflow, exp = mlflow_local

    async def route():
        with mlflow.tracing.context(enabled=False):
            await _classify()

    asyncio.run(route())

    def worker():
        # main.py's /responses worker thread opens the turn's span.
        with mlflow.start_span(name="agent_turn", span_type="CHAIN") as span:
            span.set_outputs({"messages": [{"role": "assistant", "content": ANSWER}]})

    thread = threading.Thread(target=worker)
    thread.start()
    thread.join()

    (trace,) = _traces(mlflow, exp)
    assert _root(trace).name == "agent_turn"
    assert ANSWER in str(_root(trace).outputs)


def test_the_scoped_switch_leaves_a_concurrent_turn_traced(mlflow_local):
    # Why not services.tracing.tracing_disabled(): it's process-wide.
    mlflow, exp = mlflow_local

    async def untraced_classifier():
        with mlflow.tracing.context(enabled=False):
            await asyncio.sleep(0.05)
            await _classify()

    async def other_turn():
        with mlflow.start_span(name="agent_turn_agui", span_type="CHAIN"):
            await asyncio.sleep(0.02)

    async def both():
        await asyncio.gather(untraced_classifier(), other_turn())

    asyncio.run(both())
    traces = _traces(mlflow, exp)
    assert [_root(t).name for t in traces] == ["agent_turn_agui"]


def test_the_global_switch_would_have_blanked_it(mlflow_local):
    # The control for the test above: tracing_disabled() during one turn's
    # classifier call loses a concurrent turn's trace too.
    mlflow, exp = mlflow_local
    from services.tracing import tracing_disabled

    async def globally_untraced_classifier():
        with tracing_disabled():
            await asyncio.sleep(0.05)

    async def other_turn():
        await asyncio.sleep(0.01)
        with mlflow.start_span(name="agent_turn_agui", span_type="CHAIN"):
            await asyncio.sleep(0.01)

    async def both():
        await asyncio.gather(globally_untraced_classifier(), other_turn())

    asyncio.run(both())
    assert _traces(mlflow, exp) == []


# --------------------------------------------------------------------------
# main.py uses those shapes
# --------------------------------------------------------------------------

_MAIN = ast.parse((_AGENT_APP_DIR / "main.py").read_text())


def _function(name, tree=_MAIN):
    return next(
        node
        for node in ast.walk(tree)
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
        and node.name == name
    )


def _awaited_calls(node):
    return {
        ast.unparse(n.value.func)
        for n in ast.walk(node)
        if isinstance(n, ast.Await) and isinstance(n.value, ast.Call)
    }


def _withs(node, expr_prefix):
    return [
        n
        for n in ast.walk(node)
        if isinstance(n, (ast.With, ast.AsyncWith))
        and any(ast.unparse(i.context_expr).startswith(expr_prefix) for i in n.items)
    ]


def test_responses_resolves_the_tier_untraced_and_scoped():
    responses = _function("responses")
    (scoped,) = _withs(responses, "mlflow.tracing.context(enabled=False)")
    assert "resolve_tier" in _awaited_calls(scoped)


def test_agui_resolves_the_tier_inside_the_turns_span():
    run = _function("run")
    (turn,) = _withs(run, "_mlflow.start_span(name='agent_turn_agui'")
    assert "self._resolve_routing" in _awaited_calls(turn)
    assert "resolve_tier" in _awaited_calls(_function("_resolve_routing"))
    # ...and nowhere outside it.
    outside = _awaited_calls(run) - _awaited_calls(turn)
    assert "self._resolve_routing" not in outside


def test_no_request_path_uses_the_process_wide_switch():
    # Startup hooks (e.g. _bootstrap_async_checkpointer) may: nothing else runs
    # then. A request handler must not.
    for name in ("responses", "event_stream", "_run_agent", "run", "_resolve_routing"):
        names = {
            ast.unparse(n.func)
            for n in ast.walk(_function(name))
            if isinstance(n, ast.Call)
        }
        assert not names & {"tracing_disabled", "_boot_tracing_disabled"}, name
