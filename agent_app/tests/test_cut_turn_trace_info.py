"""A cut AG-UI turn still writes its trace info, and leaves no span open.

A model call cancelled mid-stream never reports its end: langchain_core's
BaseChatModel.agenerate awaits a gather the cancel interrupts, so on_llm_error
never runs and autolog's CHAT_MODEL span stays open. mlflow's exporter holds a
trace's info back until every span has ended (MlflowV3SpanExporter
._export_traces), so the turn got no trace info at all: no *_trace_metadata
row, no tags (agent.finish_reason never landed), no sizeStats, and every
reader that joins trace info missed it.
_TracedAGUIAgent.run's cut handler now ends the model spans left open, with
status ERROR "turn_cancelled". The graph's own spans, and a tool still running
in its thread, end by themselves after the root, as before.

The setup is test_cut_turn_cancel.py's (the real ag_ui endpoint over ASGI 2.3,
main.py's agent class, the repo's hooks), plus mlflow.langchain.autolog() as
services/observability.py turns it on, and the exporter the live app uses for
a UC-linked experiment (DatabricksUCTableSpanExporter). Its two backend calls
are recorded, not sent: log_spans is the otel_spans rows, start_trace the
trace-info record.

Run from the repo root:
    pytest agent_app/tests/test_cut_turn_trace_info.py
"""

from __future__ import annotations

import asyncio
import json
import os
import sys
import threading
import time
from pathlib import Path

_AGENT_APP_DIR = Path(__file__).resolve().parents[1]
if str(_AGENT_APP_DIR) not in sys.path:
    sys.path.insert(0, str(_AGENT_APP_DIR))

import pytest  # noqa: E402
from langchain_core.language_models.chat_models import (  # noqa: E402
    BaseChatModel,
    agenerate_from_stream,
)
from langchain_core.messages import AIMessageChunk  # noqa: E402
from langchain_core.outputs import ChatGenerationChunk  # noqa: E402
from langchain_core.tools import tool  # noqa: E402
from langgraph.checkpoint.memory import InMemorySaver  # noqa: E402
from langgraph.prebuilt import create_react_agent  # noqa: E402

from agent import hooks  # noqa: E402
from agent.state import AgentState  # noqa: E402
from tests import test_cut_turn_cancel as base  # noqa: E402

TAG = "agent.finish_reason"
WAIT_S = base.WAIT_S


# ------------------------------------------------------------------ the graph
class _Turn:
    """One turn's script: a plan per model call ("answer" or "tools<k>"), the
    model call that parks (and is cut), or the tool call that parks in its
    thread."""

    def __init__(self, plan, park_model=None, park_slot=None):
        self.plan = list(plan)
        self.park_model = park_model
        self.park_slot = park_slot
        self.calls = 0
        self.ids = 0
        self.cut = asyncio.Event()
        self.model_release = asyncio.Event()
        self.tool_release = threading.Event()
        self.model_cancelled = False


def _graph(turn: _Turn, loop):
    class FakeModel(BaseChatModel):
        @property
        def _llm_type(self) -> str:
            return "cut-turn-trace-info-fake"

        def bind_tools(self, tools, **kwargs):
            return self

        def _generate(self, messages, stop=None, run_manager=None, **kwargs):
            raise NotImplementedError("the AG-UI graph runs async only")

        async def _astream(self, messages, stop=None, run_manager=None, **kwargs):
            base._provider_check(messages)
            index = turn.calls
            turn.calls += 1
            if turn.park_model == index:
                yield ChatGenerationChunk(message=AIMessageChunk(content="Let me "))
                turn.cut.set()
                try:
                    await turn.model_release.wait()
                except asyncio.CancelledError:
                    turn.model_cancelled = True
                    raise
            step = turn.plan[index] if index < len(turn.plan) else "answer"
            if step == "answer":
                for part in (base.ANSWER[:12], base.ANSWER[12:]):
                    yield ChatGenerationChunk(message=AIMessageChunk(content=part))
                return
            chunks = []
            for k in range(int(step.removeprefix("tools"))):
                turn.ids += 1
                chunks.append(
                    {
                        "name": "lookup_queue",
                        "args": json.dumps({"slot": k}),
                        "id": f"call_{turn.ids}",
                        "index": k,
                    }
                )
            yield ChatGenerationChunk(
                message=AIMessageChunk(content="", tool_call_chunks=chunks)
            )

        async def _agenerate(self, messages, stop=None, run_manager=None, **kwargs):
            return await agenerate_from_stream(
                self._astream(messages, stop, run_manager, **kwargs)
            )

    @tool
    def lookup_queue(slot: int = 0) -> str:
        """Look up the reviewer's queue."""
        if turn.park_slot == slot:
            loop.call_soon_threadsafe(turn.cut.set)
            turn.tool_release.wait(WAIT_S)
        return f"queue slot {slot}: 2 documents"

    return create_react_agent(
        model=FakeModel(),
        tools=[lookup_queue],
        prompt="You are the cut-turn trace-info test agent.",
        state_schema=AgentState,
        pre_model_hook=hooks.pre_model_hook,
        post_model_hook=hooks.post_model_hook,
        version="v2",
        checkpointer=InMemorySaver(),
    )


def _run(turn: _Turn, routed: bool = False) -> list[dict]:
    async def go():
        app = base._app(_graph(turn, asyncio.get_running_loop()), routed=routed)
        cutting = turn.park_model is not None or turn.park_slot is not None
        events = await base._post(
            app, base.QUESTION, cut_on=turn.cut if cutting else None
        )
        deadline = time.monotonic() + 1.0
        while (
            turn.park_model is not None
            and not turn.model_cancelled
            and time.monotonic() < deadline
        ):
            await asyncio.sleep(0.025)
        await asyncio.sleep(0.1)
        turn.tool_release.set()  # a parked tool now ends, after the root
        turn.model_release.set()  # a model call the cancel missed now returns
        await asyncio.sleep(0.1)
        return events

    return asyncio.run(go())


# ------------------------------------------------- the exporter, recorded
class _Backend:
    """What the UC table exporter sends: span rows and trace-info records."""

    def __init__(self):
        self.spans: list[dict] = []
        self.infos: list[dict] = []

    # Set on TracingClient as bound methods, so the client isn't passed.
    def log_spans(self, location, spans):
        for s in spans:
            code = s.status.status_code
            self.spans.append(
                {
                    "trace_id": s.trace_id,
                    "name": s.name,
                    "type": str(s.span_type),
                    "status": str(getattr(code, "value", code)),
                    "desc": s.status.description or "",
                    "ended": s.end_time_ns is not None,
                }
            )
        return spans

    def start_trace(self, trace_info):
        self.infos.append(
            {
                "trace_id": trace_info.trace_id,
                "tags": dict(trace_info.tags),
                "state": str(trace_info.state),
                "num_spans": json.loads(
                    trace_info.trace_metadata.get("mlflow.trace.sizeStats") or "{}"
                ).get("num_spans"),
            }
        )
        return trace_info

    def turn(self) -> tuple[list[dict], list[dict]]:
        """The one agent_turn_agui trace's spans and trace-info records. A tool
        that ends after the root holds the record back until then, so wait."""
        deadline = time.monotonic() + WAIT_S
        while True:
            roots = [s for s in self.spans if s["name"] == "agent_turn_agui"]
            tid = roots[0]["trace_id"] if roots else None
            infos = [i for i in self.infos if i["trace_id"] == tid]
            if (roots and infos) or time.monotonic() > deadline:
                assert len(roots) == 1, roots
                return [s for s in self.spans if s["trace_id"] == tid], infos
            time.sleep(0.05)


@pytest.fixture(scope="module")
def _store(tmp_path_factory):
    """A local sqlite tracking store for autolog, never ./mlruns."""
    import mlflow

    previous = mlflow.get_tracking_uri()
    root = tmp_path_factory.mktemp("n55")
    mlflow.set_tracking_uri(f"sqlite:///{root / 'mlflow.db'}")
    experiment_id = mlflow.create_experiment(
        "n55", artifact_location=(root / "artifacts").as_uri()
    )
    try:
        yield mlflow, experiment_id
    finally:
        mlflow.set_tracking_uri(previous)


@pytest.fixture
def backend(_store, monkeypatch):
    mlflow, experiment_id = _store
    from mlflow.entities.trace_location import UnityCatalog
    from mlflow.tracing import provider
    from mlflow.tracing.client import TracingClient

    recorded = _Backend()
    monkeypatch.setitem(os.environ, "MLFLOW_ENABLE_ASYNC_TRACE_LOGGING", "false")
    monkeypatch.setattr(TracingClient, "log_spans", recorded.log_spans)
    monkeypatch.setattr(TracingClient, "start_trace", recorded.start_trace)
    mlflow.set_experiment(experiment_id=experiment_id)
    provider._MLFLOW_TRACE_USER_DESTINATION.set(
        UnityCatalog(
            catalog_name="lakercm_dev",
            schema_name="lakercm",
            table_prefix="test_agent_traces",
            _otel_spans_table_name="lakercm_dev.lakercm.test_agent_traces_otel_spans",
        )
    )
    provider._initialize_tracer_provider()
    mlflow.langchain.autolog()
    try:
        yield recorded
    finally:
        mlflow.langchain.autolog(disable=True)
        provider.reset()


def _assert_whole(spans, infos):
    assert (
        len(infos) == 1
    ), "no trace info record: no trace_metadata row, no tags, no sizeStats"
    assert all(s["ended"] for s in spans)
    assert infos[0]["num_spans"] == len(spans)
    assert infos[0]["state"].endswith("OK")


# ------------------------------------------------------- a model cut
MODEL_CUTS = {
    "first_call": (["answer"], 0),
    "after_a_tool": (["tools1", "answer"], 1),
    "after_parallel_tools": (["tools2", "answer"], 1),
}


@pytest.mark.parametrize(
    "plan,park", list(MODEL_CUTS.values()), ids=list(MODEL_CUTS.keys())
)
def test_a_model_cut_writes_its_trace_info(backend, plan, park):
    turn = _Turn(plan, park_model=park)
    _run(turn)
    assert turn.model_cancelled
    spans, infos = backend.turn()
    _assert_whole(spans, infos)
    assert infos[0]["tags"].get(TAG) == "turn_cancelled"


def test_a_routed_model_cut_writes_its_trace_info(backend, monkeypatch):
    monkeypatch.setitem(sys.modules, "agent.routing", base._routing_stub())
    turn = _Turn(["answer"], park_model=0)
    _run(turn, routed=True)
    spans, infos = backend.turn()
    _assert_whole(spans, infos)
    assert infos[0]["tags"].get(TAG) == "turn_cancelled"


def test_the_cut_model_call_is_stored_as_cut(backend):
    from mlflow.tracing.trace_manager import InMemoryTraceManager

    _run(_Turn(["answer"], park_model=0))
    spans, _ = backend.turn()
    (model,) = [s for s in spans if s["type"] == "CHAT_MODEL"]
    assert (model["status"], model["desc"]) == ("ERROR", "turn_cancelled")
    # The graph's spans still end by themselves, with the cancel's own error.
    by_name = {s["name"]: s for s in spans}
    for name in ("LangGraph", "agent", "call_model", "RunnableSequence"):
        assert by_name[name]["status"] == "ERROR"
        assert "Cancelled via cancel scope" in by_name[name]["desc"]
    # Nothing of the turn stays in mlflow's buffer.
    (root,) = [s for s in spans if s["name"] == "agent_turn_agui"]
    with InMemoryTraceManager.get_instance().get_trace(root["trace_id"]) as trace:
        assert trace is None


# --------------------------------------------- a tool cut, a completed turn
def test_a_tool_cut_still_waits_for_its_tool(backend):
    """A sync tool runs on in its thread after the cut. Its span ends there,
    OK with its result, and the trace info follows it, as before."""
    _run(_Turn(["tools1", "answer"], park_slot=0))
    spans, infos = backend.turn()
    _assert_whole(spans, infos)
    assert infos[0]["tags"].get(TAG) == "turn_cancelled"
    (tool_span,) = [s for s in spans if s["type"] == "TOOL"]
    assert tool_span["status"] == "OK"
    names = [s["name"] for s in spans]
    assert names.index("lookup_queue") > names.index("agent_turn_agui")
    assert not [s for s in spans if s["desc"] == "turn_cancelled"]


@pytest.mark.parametrize(
    "plan",
    [["answer"], ["tools1", "answer"], ["tools2", "answer"]],
    ids=["answer", "one_tool", "two_parallel_tools"],
)
def test_a_completed_turn_is_unchanged(backend, plan):
    events = _run(_Turn(plan))
    assert "RUN_FINISHED" in [e["type"] for e in events]
    spans, infos = backend.turn()
    _assert_whole(spans, infos)
    assert infos[0]["tags"].get(TAG) not in (None, "turn_cancelled")
    assert [s for s in spans if s["status"] != "OK"] == []
