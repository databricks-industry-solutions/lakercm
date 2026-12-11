"""A cut AG-UI turn stops its model call, and its trace says it was cut.

When the browser drops the stream (a /chat conversation change, the pane
unmounting, the client's idle cut), Starlette sees http.disconnect and cancels
the response through an anyio cancel scope. With ag_ui_langgraph's default
`astream_events(subgraphs=True)`, that cancel ended the run but not the model
call in flight: it ran to its end, billed, for an answer nobody saw.
_TracedAGUIAgent.run now sets forwardedProps.stream_subgraphs = False (the
graph has no subgraphs), for the default graph and the per-tier agents alike.

A cut turn's trace also read as an OK turn with no answer: CancelledError is
not an Exception, so nothing caught it and the code after the stream loop never
ran. run() now tags it agent.finish_reason = "turn_cancelled" (trace tag and
root span attribute), keeps the state OK and the outputs empty, and re-raises.

The setup is the live one, minus the network: the REAL ag_ui endpoint
(add_langgraph_fastapi_endpoint) in a FastAPI app, driven over ASGI spec 2.3
(what uvicorn reports), so the disconnect goes through Starlette's task group;
a plain task.cancel() reaches the model call even without the fix. The agent
class is compiled from main.py's own source (importing main.py builds the boot
graph), the way test_conversation_durability.py runs main.py's health(). The
graph is get_agui_graph's shape (create_react_agent v2 + AgentState + the
repo's pre/post model hooks) with a fake streaming model and a fake sync tool.
Traces go to a local sqlite store.

The last test pins the text pre_model_hook gives the model for a tool call
whose result a cut lost: the call may still have run.

Run from the repo root:
    pytest agent_app/tests/test_cut_turn_cancel.py
"""

from __future__ import annotations

import ast
import asyncio
import contextvars
import itertools
import json
import logging
import os
import sys
import time
import types
import uuid
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

_AGENT_APP_DIR = Path(__file__).resolve().parents[1]
if str(_AGENT_APP_DIR) not in sys.path:
    sys.path.insert(0, str(_AGENT_APP_DIR))

import pytest  # noqa: E402
from ag_ui.core.types import RunAgentInput  # noqa: E402
from ag_ui_langgraph import (  # noqa: E402
    LangGraphAgent,
    add_langgraph_fastapi_endpoint,
)
from fastapi import FastAPI  # noqa: E402
from langchain_core.language_models.chat_models import (  # noqa: E402
    BaseChatModel,
    agenerate_from_stream,
)
from langchain_core.messages import (  # noqa: E402
    AIMessage,
    AIMessageChunk,
    BaseMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)
from langchain_core.outputs import ChatGenerationChunk  # noqa: E402
from langchain_core.tools import tool  # noqa: E402
from langgraph.checkpoint.memory import InMemorySaver  # noqa: E402
from langgraph.prebuilt import create_react_agent  # noqa: E402

from agent import hooks  # noqa: E402
from agent.state import AgentState  # noqa: E402

QUESTION = "Show the review queue."
ANSWER = "There are 2 documents waiting for review."
TAG = "agent.finish_reason"
WAIT_S = 5.0  # upper bound on any wait; a healthy run never gets near it


# ------------------------------------------------------- main.py's agent class
def _no_owner_lookup():
    raise AssertionError("a run relayed by the reviewer app needs no owner lookup")


def _load_traced_agent_class():
    """_TracedAGUIAgent (and _extract_latest_user_text, which run() calls),
    compiled from main.py's source with its line numbers. The per-request
    context setters are stubbed. A new main.py global used by run() fails
    here loudly, with a NameError."""
    main_py = _AGENT_APP_DIR / "main.py"
    tree = ast.parse(main_py.read_text())
    wanted = {"_extract_latest_user_text", "_TracedAGUIAgent"}
    nodes = [
        node
        for node in tree.body
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.name in wanted
    ]
    assert {node.name for node in nodes} == wanted
    namespace = {
        "LangGraphAgent": LangGraphAgent,
        "logger": logging.getLogger("test_cut_turn_cancel.main"),
        "_ROUTING_TURNS": {},
        "set_llm_session_id": lambda *_: None,
        "_agui_user_email": contextvars.ContextVar(
            "_agui_user_email", default="unknown"
        ),
        # These runs model the reviewer app's relay: its SP is the caller, so
        # forwardedProps names the user and the agent does no owner lookup
        # (test_chat_identity.py covers a direct caller).
        "_agui_caller_is_reviewer": contextvars.ContextVar(
            "_agui_caller_is_reviewer", default=True
        ),
        "get_db": _no_owner_lookup,
        "set_authorized_user_email": lambda *_: None,
        "set_active_document_id": lambda *_: None,
        "set_session_context": lambda **_: None,
    }
    module = ast.Module(body=nodes, type_ignores=[])
    exec(compile(module, str(main_py), "exec"), namespace)  # noqa: S102
    return namespace["_TracedAGUIAgent"]


TracedAGUIAgent = _load_traced_agent_class()


# ---------------------------------------------------------------------- fakes
class ProviderBadRequest(Exception):
    """The HTTP 400 that Anthropic's and OpenAI's chat APIs return for a broken
    tool history."""


def _provider_check(msgs: list[BaseMessage]) -> None:
    """An assistant's tool calls must be answered by tool results right after
    it, and every tool result must answer a call right before it."""
    open_ids: set[str] = set()
    for m in msgs:
        if isinstance(m, ToolMessage):
            if m.tool_call_id not in open_ids:
                raise ProviderBadRequest(
                    f"tool result {m.tool_call_id} answers nothing"
                )
            open_ids.discard(m.tool_call_id)
            continue
        if open_ids:
            raise ProviderBadRequest(f"tool calls {sorted(open_ids)} have no result")
        if isinstance(m, AIMessage) and m.tool_calls:
            open_ids = {tc["id"] for tc in m.tool_calls}
    if open_ids:
        raise ProviderBadRequest(f"request ends on unanswered calls {sorted(open_ids)}")


@dataclass
class _Script:
    """Drives the fake model, and records what happened to a parked call."""

    # Per model call: "answer" or "tools<k>" (k parallel calls). Empty: tool
    # result last -> "answer", anything else -> "tools1".
    steps: list[str] = field(default_factory=list)
    park_next_call: bool = False
    in_flight: asyncio.Event = field(default_factory=asyncio.Event)
    release: asyncio.Event = field(default_factory=asyncio.Event)
    cancelled: list[str] = field(default_factory=list)
    returned_after_cut: list[str] = field(default_factory=list)
    ids: itertools.count = field(default_factory=lambda: itertools.count(1))


def _build_graph(script: _Script):
    class FakeModel(BaseChatModel):
        """Streams like ChatOpenAI(streaming=True). A parked call has sent its
        first chunk and waits on an await, the way a real call waits on the
        gateway's response."""

        @property
        def _llm_type(self) -> str:
            return "cut-turn-cancel-fake"

        def bind_tools(self, tools, **kwargs):
            return self

        def _generate(self, messages, stop=None, run_manager=None, **kwargs):
            raise NotImplementedError("the AG-UI graph runs async only")

        async def _astream(self, messages, stop=None, run_manager=None, **kwargs):
            _provider_check(messages)
            if script.park_next_call:
                script.park_next_call = False
                yield ChatGenerationChunk(message=AIMessageChunk(content="Let me "))
                script.in_flight.set()
                try:
                    await script.release.wait()
                except asyncio.CancelledError:
                    script.cancelled.append("model")
                    raise
                script.returned_after_cut.append("model")
            last = [m for m in messages if not isinstance(m, SystemMessage)][-1]
            if script.steps:
                step = script.steps.pop(0)
            else:
                step = "answer" if isinstance(last, ToolMessage) else "tools1"
            if step == "answer":
                for part in (ANSWER[:12], ANSWER[12:]):
                    yield ChatGenerationChunk(message=AIMessageChunk(content=part))
                return
            chunks = [
                {
                    "name": "lookup_queue",
                    "args": json.dumps({"slot": k}),
                    "id": f"call_{next(script.ids)}",
                    "index": k,
                }
                for k in range(int(step.removeprefix("tools")))
            ]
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
        return f"queue slot {slot}: 2 documents"

    # get_agui_graph's graph (agent/graph.py), with the fake model and tool and
    # no store.
    return create_react_agent(
        model=FakeModel(),
        tools=[lookup_queue],
        prompt="You are the cut-turn test agent.",
        state_schema=AgentState,
        pre_model_hook=hooks.pre_model_hook,
        post_model_hook=hooks.post_model_hook,
        version="v2",
        checkpointer=InMemorySaver(),
    )


def _routing_stub() -> types.ModuleType:
    """agent.routing with routing resolved to "med" and no classifier call."""
    stub = types.ModuleType("agent.routing")
    stub.normalize_requested_tier = lambda value: None
    stub.set_routing_decision = lambda *_: None
    stub.get_routing_decision = lambda: None
    stub.high_risk_kind = lambda text: None
    stub.tier_llm_limits = lambda tier=None: (None, 90.0)

    async def resolve_tier(thread_id, user_text, requested=None):
        return "med", "test"

    stub.resolve_tier = resolve_tier
    return stub


def _app(graph, agent_cls=None, routed: bool = False) -> FastAPI:
    """The /copilotkit endpoint as main.py mounts it. Routed: the turn runs on
    a per-tier agent (a plain LangGraphAgent), not on the dispatcher's graph."""
    if agent_cls is LangGraphAgent:
        agent = LangGraphAgent(name="lakercm_agent", description="t", graph=graph)
    else:
        tier_agents = (
            {
                tier: LangGraphAgent(name="lakercm_agent", description="t", graph=graph)
                for tier in ("low", "med", "high")
            }
            if routed
            else None
        )
        agent = TracedAGUIAgent(
            name="lakercm_agent", description="t", graph=graph, tier_agents=tier_agents
        )
    app = FastAPI()
    add_langgraph_fastapi_endpoint(app=app, agent=agent, path="/copilotkit")
    return app


async def _post(app, text: str, cut_on=None, forwarded_props=None) -> list[dict]:
    """One AG-UI run, as chatApi.js posts it, over ASGI spec 2.3. With cut_on,
    the client disconnects once that event is set."""
    body = json.dumps(
        {
            "threadId": f"t-{uuid.uuid4().hex[:8]}",
            "runId": str(uuid.uuid4()),
            "state": {},
            "messages": [{"id": str(uuid.uuid4()), "role": "user", "content": text}],
            "tools": [],
            "context": [],
            "forwardedProps": {
                "user_email": "t@example.com",
                **(forwarded_props or {}),
            },
        }
    ).encode()
    sent: list[dict] = []
    first = True
    never = asyncio.Event()

    async def receive():
        nonlocal first
        if first:
            first = False
            return {"type": "http.request", "body": body, "more_body": False}
        await (cut_on or never).wait()
        await asyncio.sleep(0.05)
        return {"type": "http.disconnect"}

    async def send(message):
        sent.append(message)

    scope = {
        "type": "http",
        "asgi": {"version": "3.0", "spec_version": "2.3"},
        "http_version": "1.1",
        "method": "POST",
        "scheme": "http",
        "path": "/copilotkit",
        "raw_path": b"/copilotkit",
        "query_string": b"",
        "root_path": "",
        "headers": [
            (b"content-type", b"application/json"),
            (b"accept", b"text/event-stream"),
        ],
        "client": ("127.0.0.1", 1),
        "server": ("test", 80),
    }
    await asyncio.wait_for(app(scope, receive, send), WAIT_S)
    raw = b"".join(
        m.get("body", b"") for m in sent if m["type"] == "http.response.body"
    ).decode()
    return [
        json.loads(line[6:]) for line in raw.splitlines() if line.startswith("data: ")
    ]


async def _cut_during_model_call(routed=False, forwarded_props=None) -> _Script:
    """A turn cut by the client while its first model call is in flight."""
    script = _Script(park_next_call=True)
    app = _app(_build_graph(script), routed=routed)
    await _post(app, QUESTION, cut_on=script.in_flight, forwarded_props=forwarded_props)
    # When the cancel reaches the parked call, it does so within ~0.1 s.
    deadline = time.monotonic() + 1.0
    while not script.cancelled and time.monotonic() < deadline:
        await asyncio.sleep(0.025)
    script.release.set()  # a call the cancel missed now returns
    await asyncio.sleep(0.1)
    return script


@pytest.fixture(scope="module")
def _mlflow_store(tmp_path_factory):
    """One local sqlite store for the module (creating one takes seconds),
    never the default store in the working directory."""
    import mlflow

    env = "MLFLOW_ENABLE_ASYNC_TRACE_LOGGING"
    previous_env = os.environ.get(env)
    os.environ[env] = "false"
    previous = mlflow.get_tracking_uri()
    root = tmp_path_factory.mktemp("n52")
    mlflow.set_tracking_uri(f"sqlite:///{root / 'mlflow.db'}")
    try:
        yield mlflow, root
    finally:
        mlflow.set_tracking_uri(previous)
        if previous_env is None:
            os.environ.pop(env, None)
        else:
            os.environ[env] = previous_env


@pytest.fixture(autouse=True)
def mlflow_local(_mlflow_store):
    """An experiment of its own per test, so each test sees only its turns.
    Its artifact location is in the temp dir too (the default is ./mlruns)."""
    mlflow, root = _mlflow_store
    name = f"n52-{uuid.uuid4().hex[:12]}"
    experiment_id = mlflow.create_experiment(
        name, artifact_location=(root / name).as_uri()
    )
    mlflow.set_experiment(experiment_id=experiment_id)
    yield mlflow, experiment_id


def _turn_trace(mlflow, experiment_id):
    """The one agent_turn_agui trace, as readers see it. The local store can
    write a trace's tags after its row, so wait for the tag."""
    deadline = time.monotonic() + WAIT_S
    while True:
        traces = [
            t
            for t in mlflow.search_traces(locations=[experiment_id], return_type="list")
            if any(
                s.parent_id is None and s.name == "agent_turn_agui"
                for s in t.data.spans
            )
        ]
        if (len(traces) == 1 and TAG in traces[0].info.tags) or (
            time.monotonic() > deadline
        ):
            assert len(traces) == 1, traces
            return traces[0]
        time.sleep(0.1)


# ------------------------------------------------------- the model call stops
@pytest.mark.parametrize(
    "routed,forwarded_props",
    [(False, None), (True, None), (False, {"streamSubgraphs": True})],
    ids=["default_graph", "routed_tier_agent", "caller_sent_stream_subgraphs_true"],
)
def test_a_cut_cancels_the_in_flight_model_call(routed, forwarded_props, monkeypatch):
    if routed:
        monkeypatch.setitem(sys.modules, "agent.routing", _routing_stub())
    script = asyncio.run(_cut_during_model_call(routed, forwarded_props))
    assert script.cancelled == ["model"], "the disconnect didn't cancel the model call"
    assert script.returned_after_cut == [], "the cut model call ran on"


# ------------------------------------------------------- the trace says so
def test_a_cut_turn_is_tagged_and_stays_ok(mlflow_local):
    mlflow, experiment_id = mlflow_local
    asyncio.run(_cut_during_model_call())

    trace = _turn_trace(mlflow, experiment_id)
    root = next(s for s in trace.data.spans if s.parent_id is None)
    assert trace.info.tags.get(TAG) == "turn_cancelled"
    assert root.attributes.get(TAG) == "turn_cancelled"
    # The state, the outputs and the preview are what the readers of these
    # traces (scorers, alerts, the dashboard, curation) already see for a cut.
    assert str(trace.info.state).endswith("OK")
    assert root.outputs is None
    assert not trace.info.response_preview


def test_the_cancel_is_re_raised(mlflow_local):
    """Through Starlette a handler that swallows the cancel looks the same as
    one that re-raises, so drive run() directly and cancel it."""

    async def go():
        script = _Script(park_next_call=True)
        agent = TracedAGUIAgent(
            name="lakercm_agent",
            description="t",
            graph=_build_graph(script),
            tier_agents=None,
        )
        run_input = RunAgentInput(
            thread_id=f"t-{uuid.uuid4().hex[:8]}",
            run_id=str(uuid.uuid4()),
            state={},
            messages=[{"id": str(uuid.uuid4()), "role": "user", "content": QUESTION}],
            tools=[],
            context=[],
            forwarded_props={"user_email": "t@example.com"},
        )

        async def consume():
            async for _ in agent.run(run_input):
                pass

        task = asyncio.create_task(consume())
        await asyncio.wait_for(script.in_flight.wait(), WAIT_S)
        task.cancel()
        try:
            with pytest.raises(asyncio.CancelledError):
                await asyncio.wait_for(task, WAIT_S)
        finally:
            script.release.set()

    asyncio.run(go())


def test_a_normal_turn_keeps_its_finish_reason(mlflow_local):
    mlflow, experiment_id = mlflow_local

    async def go():
        script = _Script(steps=["tools1", "answer"])
        return await _post(_app(_build_graph(script)), QUESTION)

    events = asyncio.run(go())
    assert "RUN_FINISHED" in [e["type"] for e in events]
    trace = _turn_trace(mlflow, experiment_id)
    assert trace.info.tags.get(TAG) not in (None, "turn_cancelled")


# ---------------------------------------------------- a normal turn's events
def _kinds(events: list[dict]) -> list[str]:
    """Event kinds, without the trace_marker custom events: post_model_hook
    sends one only inside a trace, which the traced agent opens and the plain
    one doesn't."""
    kinds = [
        e["type"] if e["type"] != "RAW" else "RAW:" + e["event"]["event"]
        for e in events
    ]
    return [k for k in kinds if k not in ("RAW:on_custom_event", "CUSTOM")]


@pytest.mark.parametrize(
    "steps",
    [
        ["answer"],
        ["tools1", "answer"],
        ["tools1", "tools1", "answer"],
        ["tools2", "answer"],
    ],
    ids=["answer", "one_tool", "two_tools_in_turn", "two_parallel_tools"],
)
def test_happy_turn_events_match_the_plain_agent(steps):
    """The traced agent sends what ag_ui's own LangGraphAgent sends with
    stream_subgraphs at its default: the same event kinds in the same order.
    Two parallel tool calls finish in either order, so those compare as
    multisets."""

    async def go(agent_cls):
        script = _Script(steps=list(steps))
        return _kinds(await _post(_app(_build_graph(script), agent_cls), QUESTION))

    plain = asyncio.run(go(LangGraphAgent))
    traced = asyncio.run(go(TracedAGUIAgent))
    assert "RUN_FINISHED" in traced
    if steps[0] == "tools2":
        assert Counter(traced) == Counter(plain)
    else:
        assert traced == plain


# ---------------------------------------------------------- the repair text
def test_the_repair_text_says_the_call_may_have_run():
    """A cut sync tool runs to its end in its thread, so a call whose result
    was lost may still have saved or deleted something."""
    view = hooks.pre_model_hook(
        {
            "messages": [
                HumanMessage(QUESTION),
                AIMessage(
                    "",
                    tool_calls=[
                        {
                            "name": "save_user_memory",
                            "args": {},
                            "id": "call_cut",
                            "type": "tool_call",
                        }
                    ],
                ),
                HumanMessage(QUESTION),
            ]
        }
    )["llm_input_messages"]

    (synthetic,) = [m for m in view if isinstance(m, ToolMessage)]
    assert synthetic.tool_call_id == "call_cut"
    assert "did not complete" not in synthetic.content
    assert "may still have run" in synthetic.content
    assert "check whether it already did" in synthetic.content
    assert "only reads is safe to repeat" in synthetic.content
