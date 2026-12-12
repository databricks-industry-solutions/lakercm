"""The /responses stream handler counts only the agent's own model calls.

agent/responses_stream.ResponsesStreamHandler feeds main.py's /responses loop.
A model call on another graph node (the summarizer in pre_model_hook) must
neither start a new "final call" nor stream its text as the answer. These tests
call the handler directly, then run it
through a real LangGraph graph whose two nodes both stream from a real
ChatOpenAI (an httpx mock transport), so the metadata LangGraph actually passes
is what's tested.

Run from agent_app/:  python3 -m pytest tests/test_responses_stream.py
"""

from __future__ import annotations

import json
import sys
import unittest
import uuid
from pathlib import Path

_AGENT_APP_DIR = Path(__file__).resolve().parents[1]
if str(_AGENT_APP_DIR) not in sys.path:
    sys.path.insert(0, str(_AGENT_APP_DIR))

import httpx  # noqa: E402
from langchain_core.messages import HumanMessage  # noqa: E402

from agent.finish import AGENT_NODE, ResponsesText, is_agent_call  # noqa: E402
from agent.responses_stream import ResponsesStreamHandler  # noqa: E402


def _drain(handler):
    items = []
    while not handler.q.empty():
        items.append(handler.q.get_nowait())
    return items


class TestIsAgentCall(unittest.TestCase):
    def test_the_agent_node_and_no_node_count(self):
        self.assertTrue(is_agent_call({"langgraph_node": AGENT_NODE}))
        self.assertTrue(is_agent_call({}))
        self.assertTrue(is_agent_call(None))

    def test_another_node_does_not(self):
        self.assertFalse(is_agent_call({"langgraph_node": "pre_model_hook"}))
        self.assertFalse(is_agent_call({"langgraph_node": "tools"}))


class TestHandler(unittest.TestCase):
    def test_an_agent_call_starts_and_streams(self):
        h, run = ResponsesStreamHandler(), uuid.uuid4()
        h.on_chat_model_start({}, [], run_id=run, metadata={"langgraph_node": "agent"})
        h.on_llm_new_token([{"type": "text", "text": "Two"}], run_id=run)
        self.assertEqual(
            _drain(h), [("model_start",), ("token", [{"type": "text", "text": "Two"}])]
        )

    def test_another_nodes_call_neither_starts_nor_streams(self):
        h, run = ResponsesStreamHandler(), uuid.uuid4()
        h.on_chat_model_start(
            {}, [], run_id=run, metadata={"langgraph_node": "pre_model_hook"}
        )
        h.on_llm_new_token("summary text", run_id=run)
        self.assertEqual(_drain(h), [])

    def test_a_token_from_an_unknown_run_is_dropped(self):
        h = ResponsesStreamHandler()
        h.on_llm_new_token("stray", run_id=uuid.uuid4())
        h.on_llm_new_token("", run_id=None)
        self.assertEqual(_drain(h), [])

    def test_llm_start_is_handled_like_a_chat_model_start(self):
        h, run = ResponsesStreamHandler(), uuid.uuid4()
        h.on_llm_start({}, ["p"], run_id=run, metadata={"langgraph_node": "agent"})
        h.on_llm_new_token("ok", run_id=run)
        self.assertEqual(_drain(h), [("model_start",), ("token", "ok")])

    def test_tool_events_keep_their_shape(self):
        h, run = ResponsesStreamHandler(), str(uuid.uuid4())
        h.on_tool_start(
            {"name": "get_documents_by_status"}, '{"status": "x"}', run_id=run
        )
        h.on_tool_end("result", name="get_documents_by_status", run_id=run)
        start, end = _drain(h)
        self.assertEqual(
            start, ("tool_start", "get_documents_by_status", {"status": "x"}, run)
        )
        self.assertEqual(
            end[:4], ("tool_end", "get_documents_by_status", "result", run)
        )
        self.assertIsInstance(end[4], int)


def _answer_stream(text):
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
    return [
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


def _streaming_llm(text):
    from langchain_openai import ChatOpenAI

    def handler(request):
        body = "".join(
            f"event: {e['type']}\ndata: {json.dumps(e)}\n\n"
            for e in _answer_stream(text)
        )
        return httpx.Response(
            200, headers={"content-type": "text/event-stream"}, content=body.encode()
        )

    return ChatOpenAI(
        model="m",
        api_key="k",
        base_url="https://gateway.test/v1",
        use_responses_api=True,
        streaming=True,
        max_retries=0,
        http_client=httpx.Client(transport=httpx.MockTransport(handler)),
    )


class TestThroughAGraph(unittest.TestCase):
    """A real LangGraph run: a streaming summarizer node, then the agent node."""

    def test_only_the_agent_nodes_call_starts_and_streams(self):
        from typing import TypedDict

        from langgraph.graph import END, START, StateGraph

        summarizer = _streaming_llm("an older summary")
        agent = _streaming_llm("Two documents.")

        class State(TypedDict):
            done: bool

        def pre_model_hook(state):
            summarizer.invoke([HumanMessage(content="summarize")])
            return {"done": False}

        def agent_node(state):
            agent.invoke([HumanMessage(content="What needs review?")])
            return {"done": True}

        builder = StateGraph(State)
        builder.add_node("pre_model_hook", pre_model_hook)
        builder.add_node(AGENT_NODE, agent_node)
        builder.add_edge(START, "pre_model_hook")
        builder.add_edge("pre_model_hook", AGENT_NODE)
        builder.add_edge(AGENT_NODE, END)

        handler = ResponsesStreamHandler()
        builder.compile().invoke({"done": False}, config={"callbacks": [handler]})

        items = _drain(handler)
        self.assertEqual(
            [i for i in items if i[0] == "model_start"], [("model_start",)]
        )
        streamed = ResponsesText()
        sent = []
        for item in items:
            if item[0] == "model_start":
                streamed.model_started()
            elif item[0] == "token":
                text = streamed.text(item[1])
                if text:
                    sent.append(text)
        self.assertEqual("".join(sent), "Two documents.")
        self.assertTrue(streamed.final_call_text)
