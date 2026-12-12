"""The summarizer's text never reaches the /chat stream.

On the AG-UI path the graph runs under astream_events, which makes every chat
model stream unless it opts out, and ag_ui_langgraph turns ANY node's
on_chat_model_stream into TEXT_MESSAGE_CONTENT: it filters only on the
"emit-messages" metadata, not on the node. hooks._get_summarizer built its
ChatOpenAI without opting out, so once a conversation passed the trim threshold
pre_model_hook's summary showed up in the chat as a message before the answer.

These tests serve a real LangGraph graph (a pre_model_hook node using the real
hooks._get_summarizer, then an agent node) through ag_ui_langgraph's
LangGraphAgent, with real ChatOpenAI clients on an httpx mock transport. The
summarizer comes from the real agent/llm.build_chat_openai: only its host,
bearer and shared httpx clients point at the mock, so a
factory default that turned streaming on would fail these tests too.

Run from agent_app/:  python3 -m pytest tests/test_summarizer_stream.py
"""

from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path
from unittest.mock import patch

_AGENT_APP_DIR = Path(__file__).resolve().parents[1]
if str(_AGENT_APP_DIR) not in sys.path:
    sys.path.insert(0, str(_AGENT_APP_DIR))

import httpx  # noqa: E402
import pytest  # noqa: E402
from langchain_core.messages import HumanMessage  # noqa: E402

SUMMARY = "SUMMARY-OF-THE-EARLIER-TURNS"
ANSWER = "Two documents are waiting for review."


def _response(text):
    message = {
        "type": "message",
        "id": "msg_1",
        "role": "assistant",
        "status": "completed",
        "content": [{"type": "output_text", "text": text, "annotations": []}],
    }
    response = {
        "id": "resp_1",
        "object": "response",
        "created_at": 1,
        "model": "m",
        "status": "completed",
        "output": [message],
        "parallel_tool_calls": True,
        "tool_choice": "auto",
        "tools": [],
        "usage": {
            "input_tokens": 10,
            "input_tokens_details": {"cached_tokens": 0},
            "output_tokens": 5,
            "output_tokens_details": {"reasoning_tokens": 0},
            "total_tokens": 15,
        },
    }
    return message, response


def _chat_completion(text, stream):
    """The /chat/completions shape (LLM_USE_RESPONSES_API=false)."""
    usage = {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15}
    if not stream:
        return httpx.Response(
            200,
            json={
                "id": "c-1",
                "object": "chat.completion",
                "created": 1,
                "model": "m",
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": text},
                        "finish_reason": "stop",
                    }
                ],
                "usage": usage,
            },
        )
    chunks = [
        {"delta": {"role": "assistant", "content": text}, "finish_reason": None},
        {"delta": {}, "finish_reason": "stop"},
    ]
    sse = "".join(
        "data: "
        + json.dumps(
            {
                "id": "c-1",
                "object": "chat.completion.chunk",
                "created": 1,
                "model": "m",
                "choices": [{"index": 0, **c}],
            }
        )
        + "\n\n"
        for c in chunks
    )
    return httpx.Response(
        200,
        headers={"content-type": "text/event-stream"},
        content=(sse + "data: [DONE]\n\n").encode(),
    )


def _transport(text, requests):
    """The gateway: a JSON response, or an SSE stream when the request streams."""

    def handler(request):
        body = json.loads(request.content)
        requests.append(bool(body.get("stream")))
        if request.url.path.endswith("/chat/completions"):
            return _chat_completion(text, bool(body.get("stream")))
        message, response = _response(text)
        if not body.get("stream"):
            return httpx.Response(200, json=response)
        events = [
            {
                "type": "response.created",
                "sequence_number": 0,
                "response": {**response, "status": "in_progress", "output": []},
            },
            {
                "type": "response.output_item.added",
                "sequence_number": 1,
                "output_index": 0,
                "item": {**message, "status": "in_progress", "content": []},
            },
            {
                "type": "response.content_part.added",
                "sequence_number": 2,
                "item_id": "msg_1",
                "output_index": 0,
                "content_index": 0,
                "part": {"type": "output_text", "text": "", "annotations": []},
            },
            {
                "type": "response.output_text.delta",
                "sequence_number": 3,
                "item_id": "msg_1",
                "output_index": 0,
                "content_index": 0,
                "delta": text,
                "logprobs": [],
            },
            {
                "type": "response.output_item.done",
                "sequence_number": 4,
                "output_index": 0,
                "item": message,
            },
            {"type": "response.completed", "sequence_number": 5, "response": response},
        ]
        sse = "".join(f"event: {e['type']}\ndata: {json.dumps(e)}\n\n" for e in events)
        return httpx.Response(
            200, headers={"content-type": "text/event-stream"}, content=sse.encode()
        )

    return httpx.MockTransport(handler)


def _chat_openai(text, requests, **kwargs):
    from langchain_openai import ChatOpenAI

    transport = _transport(text, requests)
    return ChatOpenAI(
        model="m",
        api_key="k",
        base_url="https://gateway.test/v1",
        max_retries=0,
        http_client=httpx.Client(transport=transport),
        http_async_client=httpx.AsyncClient(transport=transport),
        **kwargs,
    )


@pytest.fixture
def hooks():
    from agent import hooks as hooks_mod

    saved = hooks_mod._summarizer_cache
    hooks_mod._summarizer_cache = None
    yield hooks_mod
    hooks_mod._summarizer_cache = saved


def _chat_deltas(hooks, summarizer_requests, agent_requests):
    """Run one /chat turn through ag_ui_langgraph; return the text deltas."""
    from ag_ui.core import RunAgentInput, UserMessage
    from ag_ui_langgraph import LangGraphAgent
    from langgraph.checkpoint.memory import MemorySaver
    from langgraph.graph import END, START, MessagesState, StateGraph

    agent_llm = _chat_openai(
        ANSWER, agent_requests, use_responses_api=True, streaming=True
    )

    def pre_model_hook(state):
        # What _summarize does once the history passes the trim threshold.
        hooks._get_summarizer().invoke([HumanMessage(content="Summarize.")])
        return {}

    async def agent(state):
        return {"messages": [await agent_llm.ainvoke(state["messages"])]}

    builder = StateGraph(MessagesState)
    builder.add_node("pre_model_hook", pre_model_hook)
    builder.add_node("agent", agent)
    builder.add_edge(START, "pre_model_hook")
    builder.add_edge("pre_model_hook", "agent")
    builder.add_edge("agent", END)
    graph = builder.compile(checkpointer=MemorySaver())

    async def turn():
        run_input = RunAgentInput(
            thread_id="t-1",
            run_id="r-1",
            state={},
            messages=[UserMessage(id="u-1", role="user", content="What needs review?")],
            tools=[],
            context=[],
            forwarded_props={},
        )
        deltas = []
        async for event in LangGraphAgent(name="lakercm_agent", graph=graph).run(
            run_input
        ):
            if getattr(event.type, "value", event.type) in (
                "TEXT_MESSAGE_CONTENT",
                "TEXT_MESSAGE_CHUNK",
            ):
                deltas.append(event.delta)
        return deltas

    # The real factory (agent/llm.build_chat_openai) builds the summarizer, with
    # its real auth hooks; only the host, the bearer and the shared httpx
    # clients point at the mock gateway. So a factory default that turned
    # streaming on would show up here as a streamed summarizer request.
    from agent import llm

    transport = _transport(SUMMARY, summarizer_requests)
    with (
        patch.object(llm, "_resolve_host", lambda: "https://gateway.test"),
        patch.object(llm, "get_bearer", lambda: "test-token"),
        patch.object(
            llm,
            "HTTP_SYNC_CLIENT",
            httpx.Client(
                transport=transport, event_hooks={"request": [llm._auth_hook_sync]}
            ),
        ),
        patch.object(
            llm,
            "HTTP_ASYNC_CLIENT",
            httpx.AsyncClient(
                transport=transport, event_hooks={"request": [llm._auth_hook_async]}
            ),
        ),
    ):
        return asyncio.run(turn())


@pytest.mark.parametrize("responses_api", [True, False])
def test_the_summary_never_reaches_the_chat(hooks, responses_api):
    summarizer_requests, agent_requests = [], []
    with patch.object(hooks.settings, "agent_llm_use_responses_api", responses_api):
        deltas = _chat_deltas(hooks, summarizer_requests, agent_requests)
    text = "".join(d for d in deltas if d)
    assert SUMMARY not in text
    # The summarizer asked for a plain response, not a stream...
    assert summarizer_requests == [False]
    # ...and the agent's own answer still streams, unchanged.
    assert agent_requests == [True]
    assert text == ANSWER


def test_both_summarizer_builds_opt_out_of_streaming(hooks):
    for responses_api in (True, False):
        hooks._summarizer_cache = None
        with patch.object(hooks.settings, "agent_llm_use_responses_api", responses_api):
            with patch.object(hooks, "build_chat_openai", lambda **kwargs: kwargs):
                built = hooks._get_summarizer()
        assert built.get("disable_streaming") is True, responses_api
