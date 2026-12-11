"""A thread whose turn was cut during a tool call still answers the next turn.

When the browser drops the stream while a tool runs (a closed tab, a lost
connection), the checkpoint keeps the AI message with its tool calls but never
gets their ToolMessages. Try again re-sends the question on the same thread, so
every later model call on that thread starts from a history with an unanswered
tool call. pre_model_hook's _repair_tool_call_integrity is the only thing that
makes this work: before every model call it puts a synthetic ToolMessage right
after each unanswered call and drops orphan ToolMessages, in the model's view
only (the checkpoint keeps the dangling call). Without it, create_react_agent's
_validate_chat_history raises INVALID_CHAT_HISTORY before the model is called,
and the AG-UI stream breaks after RUN_STARTED on every later turn.

Part (i) calls pre_model_hook directly. Part (ii) runs the AG-UI graph's shape
(create_react_agent v2 + AgentState + the repo's pre/post model hooks, as
get_agui_graph builds it) with a fake model that applies the chat providers'
tool-history rule, a fake sync tool and InMemorySaver. Turn A finishes, turn B
is cut while its tool runs, and turn C, on the same thread, must finish. Turn C
makes two model calls, because a repair that only looks at the newest
tool-calling message passes the first one and fails the second.

No main.py, Starlette, network or Lakebase. Run from the repo root:
    pytest agent_app/tests/test_cut_turn_recovery.py
"""

from __future__ import annotations

import asyncio
import itertools
import sys
import threading
from dataclasses import dataclass, field
from pathlib import Path

_AGENT_APP_DIR = Path(__file__).resolve().parents[1]
if str(_AGENT_APP_DIR) not in sys.path:
    sys.path.insert(0, str(_AGENT_APP_DIR))

import pytest  # noqa: E402
from langchain_core.language_models.chat_models import BaseChatModel  # noqa: E402
from langchain_core.messages import (  # noqa: E402
    AIMessage,
    BaseMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)
from langchain_core.outputs import ChatGeneration, ChatResult  # noqa: E402
from langchain_core.tools import tool  # noqa: E402
from langgraph.checkpoint.memory import InMemorySaver  # noqa: E402
from langgraph.prebuilt import create_react_agent  # noqa: E402
from langgraph.prebuilt.chat_agent_executor import (  # noqa: E402
    _validate_chat_history,
)

from agent import hooks  # noqa: E402
from agent.state import AgentState  # noqa: E402

QUESTION_A = "How many documents are in my queue?"
QUESTION_B = "Show the review queue."
ANSWER = "There are 2 documents waiting for review."
WAIT_S = 5.0  # upper bound on any wait; a healthy run never gets near it


class ProviderBadRequest(Exception):
    """The HTTP 400 that Anthropic's and OpenAI's chat APIs return for a broken
    tool history."""


def _provider_check(msgs: list[BaseMessage]) -> None:
    """The providers' rule, stricter than _validate_chat_history: an assistant's
    tool calls must be answered by tool results RIGHT AFTER it, before any other
    message, and every tool result must answer a call right before it."""
    open_ids: set[str] = set()
    for m in msgs:
        if isinstance(m, ToolMessage):
            if m.tool_call_id not in open_ids:
                raise ProviderBadRequest(
                    f"tool result {m.tool_call_id} answers no tool call right before it"
                )
            open_ids.discard(m.tool_call_id)
            continue
        if open_ids:
            raise ProviderBadRequest(
                f"tool calls {sorted(open_ids)} have no tool result right after them"
            )
        if isinstance(m, AIMessage) and m.tool_calls:
            open_ids = {tc["id"] for tc in m.tool_calls}
    if open_ids:
        raise ProviderBadRequest(f"request ends on unanswered calls {sorted(open_ids)}")


def _call(call_id: str) -> dict:
    return {
        "name": "lookup_queue",
        "args": {"slot": 0},
        "id": call_id,
        "type": "tool_call",
    }


def _model_view(messages: list[BaseMessage]) -> list[BaseMessage]:
    return hooks.pre_model_hook({"messages": messages})["llm_input_messages"]


def _assert_answered_right_after(msgs: list[BaseMessage], ai_index: int) -> None:
    ids = {tc["id"] for tc in msgs[ai_index].tool_calls}
    block = msgs[ai_index + 1 : ai_index + 1 + len(ids)]
    assert all(isinstance(m, ToolMessage) for m in block), msgs
    assert {m.tool_call_id for m in block} == ids, msgs


# --------------------------------------------------------------- (i) unit
def test_dangling_tool_call_is_answered_right_after_its_ai_message():
    # The checkpoint after a cut tool call, plus Try again's question.
    messages = [
        HumanMessage(QUESTION_B),
        AIMessage("", tool_calls=[_call("call_cut")]),
        HumanMessage(QUESTION_B),
    ]

    view = _model_view(messages)

    assert [type(m) for m in view] == [
        HumanMessage,
        AIMessage,
        ToolMessage,
        HumanMessage,
    ]
    assert view[2].tool_call_id == "call_cut"
    assert view[2].name == "lookup_queue"
    _validate_chat_history(view)
    _provider_check(view)


def test_every_call_of_a_cut_parallel_step_is_answered():
    messages = [
        HumanMessage(QUESTION_B),
        AIMessage("", tool_calls=[_call("call_a"), _call("call_b")]),
        HumanMessage(QUESTION_B),
    ]

    view = _model_view(messages)

    _assert_answered_right_after(view, 1)
    assert isinstance(view[-1], HumanMessage)
    _validate_chat_history(view)
    _provider_check(view)


def test_old_dangling_call_is_answered_after_a_later_complete_exchange():
    # The cut turn is no longer the newest tool-calling message: Try again's own
    # tool call has been answered since. The repair must still cover the old one.
    messages = [
        HumanMessage(QUESTION_B),
        AIMessage("", tool_calls=[_call("call_cut")]),
        HumanMessage(QUESTION_B),
        AIMessage("", tool_calls=[_call("call_new")]),
        ToolMessage("queue slot 0: 2 documents", tool_call_id="call_new"),
    ]

    view = _model_view(messages)

    _assert_answered_right_after(view, 1)
    _validate_chat_history(view)
    _provider_check(view)


def test_orphan_tool_message_is_dropped():
    messages = [
        HumanMessage(QUESTION_A),
        AIMessage("", tool_calls=[_call("call_1")]),
        ToolMessage("queue slot 0: 2 documents", tool_call_id="call_1"),
        ToolMessage("a result whose call is gone", tool_call_id="call_gone"),
        AIMessage(ANSWER),
        HumanMessage(QUESTION_B),
    ]

    view = _model_view(messages)

    assert "call_gone" not in [getattr(m, "tool_call_id", None) for m in view]
    assert [type(m) for m in view] == [
        HumanMessage,
        AIMessage,
        ToolMessage,
        AIMessage,
        HumanMessage,
    ]
    _validate_chat_history(view)
    _provider_check(view)


# --------------------------------------------------------------- (ii) graph
@dataclass
class _Script:
    """Drives the fake model and tool, and records what they saw."""

    loop: asyncio.AbstractEventLoop
    calls_per_step: int = 1  # tool calls per model answer (2 = parallel step)
    park_slot: int | None = None  # the tool call (by slot) that parks once
    model_inputs: list[list[BaseMessage]] = field(default_factory=list)
    tools_started: list[int] = field(default_factory=list)
    in_flight: asyncio.Event = field(default_factory=asyncio.Event)
    release: threading.Event = field(default_factory=threading.Event)
    parked_returned: threading.Event = field(default_factory=threading.Event)
    slot0_done: threading.Event = field(default_factory=threading.Event)
    ids: itertools.count = field(default_factory=lambda: itertools.count(1))


def _build_graph(script: _Script):
    class FakeModel(BaseChatModel):
        """Human last -> tool call(s); tool result last -> the answer. Applies
        the providers' tool-history rule to every input, as a real call would."""

        @property
        def _llm_type(self) -> str:
            return "cut-turn-fake"

        def bind_tools(self, tools, **kwargs):
            return self

        def _generate(self, messages, stop=None, run_manager=None, **kwargs):
            raise NotImplementedError("the AG-UI graph runs async only")

        async def _agenerate(self, messages, stop=None, run_manager=None, **kw):
            script.model_inputs.append(list(messages))
            _provider_check(messages)
            last = [m for m in messages if not isinstance(m, SystemMessage)][-1]
            if isinstance(last, ToolMessage):
                reply = AIMessage(ANSWER)
            else:
                reply = AIMessage(
                    "",
                    tool_calls=[
                        {
                            "name": "lookup_queue",
                            "args": {"slot": k},
                            "id": f"call_{next(script.ids)}",
                            "type": "tool_call",
                        }
                        for k in range(script.calls_per_step)
                    ],
                )
            return ChatResult(generations=[ChatGeneration(message=reply)])

    @tool
    def lookup_queue(slot: int = 0) -> str:
        """Look up the reviewer's queue."""
        script.tools_started.append(slot)
        if script.park_slot == slot:
            script.park_slot = None
            if slot != 0:  # parallel: cut once the other call has finished
                script.slot0_done.wait(WAIT_S)
            script.loop.call_soon_threadsafe(script.in_flight.set)
            # A sync tool runs in a worker thread, which a cut can't stop.
            script.release.wait(WAIT_S)
            script.parked_returned.set()
        elif slot == 0:
            script.slot0_done.set()
        return f"queue slot {slot}: 2 documents"

    # get_agui_graph's graph (agent/graph.py, the MemorySaver fallback), with
    # the fake model and tool and no store.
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


async def _turn(graph, config: dict, text: str):
    async for _ in graph.astream({"messages": [HumanMessage(text)]}, config):
        pass
    return await graph.aget_state(config)


async def _cut_turn(graph, script: _Script, config: dict, text: str):
    """Run a turn and cut it, the way a dropped stream cancels the run, while
    the parked tool call is in flight."""
    run = asyncio.create_task(_turn(graph, config, text))
    await asyncio.wait_for(script.in_flight.wait(), WAIT_S)
    run.cancel()
    with pytest.raises(asyncio.CancelledError):
        await run
    # Let the parked thread return, so nothing from turn B is still running
    # when turn C starts. Its result goes nowhere: the run is gone.
    script.release.set()
    while not script.parked_returned.is_set():
        await asyncio.sleep(0.005)
    await asyncio.sleep(0)
    return await graph.aget_state(config)


def _last_tool_calling(messages: list[BaseMessage]) -> AIMessage:
    return [m for m in messages if isinstance(m, AIMessage) and m.tool_calls][-1]


async def _cut_then_try_again(calls_in_cut_step: int) -> None:
    script = _Script(loop=asyncio.get_running_loop())
    graph = _build_graph(script)
    config = {"configurable": {"thread_id": f"cut-turn-{calls_in_cut_step}"}}

    # Turn A: an ordinary finished turn.
    state_a = await _turn(graph, config, QUESTION_A)
    assert state_a.values["messages"][-1].content == ANSWER
    assert script.tools_started == [0]
    assert len(script.model_inputs) == 2

    # Turn B: cut while the (last) tool call runs.
    script.calls_per_step = calls_in_cut_step
    script.park_slot = calls_in_cut_step - 1
    script.tools_started.clear()
    script.slot0_done.clear()  # turn A's call set it
    state_b = await _cut_turn(graph, script, config, QUESTION_B)
    messages_b = list(state_b.values["messages"])
    cut_ai = _last_tool_calling(messages_b)
    cut_ids = [tc["id"] for tc in cut_ai.tool_calls]
    parked_id = cut_ids[-1]
    assert len(cut_ids) == calls_in_cut_step
    assert sorted(script.tools_started) == list(range(calls_in_cut_step))
    # The dangling state this file is about: the parked call has no result.
    assert parked_id not in {
        m.tool_call_id for m in messages_b if isinstance(m, ToolMessage)
    }
    assert state_b.next and set(state_b.next) == {"tools"}

    # Turn C, Try again: the same question on the same thread.
    script.calls_per_step = 1
    script.tools_started.clear()
    calls_before_c = len(script.model_inputs)
    state_c = await _turn(graph, config, QUESTION_B)

    final = state_c.values["messages"][-1]
    assert isinstance(final, AIMessage)
    assert final.content == ANSWER and not final.tool_calls
    assert state_c.next == ()
    # The cut call isn't re-run: only turn C's own call runs.
    assert script.tools_started == [0]
    inputs_c = script.model_inputs[calls_before_c:]
    # Two model calls: the second one sees turn C's own answered tool call
    # after the cut one, so the repair must not stop at the newest call.
    assert len(inputs_c) == 2
    for view in inputs_c:
        _validate_chat_history(view)
        at = next(i for i, m in enumerate(view) if m.id == cut_ai.id)
        _assert_answered_right_after(view, at)


def test_try_again_after_a_cut_tool_call_finishes():
    asyncio.run(asyncio.wait_for(_cut_then_try_again(1), 4 * WAIT_S))


def test_try_again_after_a_cut_parallel_tool_step_finishes():
    asyncio.run(asyncio.wait_for(_cut_then_try_again(2), 4 * WAIT_S))
