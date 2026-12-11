"""A capped model call is never a silent empty answer, and each tier gets its cap.

Three tier-high turns on 2026-11-20 called a tool, then streamed no text and no
error, each at exactly 2,075 output tokens: the final call spent the flat
2000-token cap reasoning (reasoning shares the cap on the responses API), ended
"incomplete", and the graph finished normally. These tests cover:

  - agent/finish.py: reading the finish reason from the final AI message
    (responses API status/incomplete_details, chat-completions finish_reason,
    streamed chunks, model_dump'd RAW payloads);
  - the real langchain-openai responses stream, through a mock transport: a
    reasoning-only "response.incomplete" reaches the final message as
    max_output_tokens with no streamed token, and the cap goes on the wire;
  - /responses: an `error` when no text was streamed, a notice token when some
    was, nothing when the call completed;
  - AG-UI: one notice message just before RUN_FINISHED, and only for the agent
    node's call;
  - the per-tier cap reaching the model client (create_agent, get_agui_graph),
    and the bundle variables, app env and settings agreeing.

Run from agent_app/:  python3 -m pytest tests/test_output_cap.py
"""

from __future__ import annotations

import ast
import json
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

_AGENT_APP_DIR = Path(__file__).resolve().parents[1]
if str(_AGENT_APP_DIR) not in sys.path:
    sys.path.insert(0, str(_AGENT_APP_DIR))
_REPO_ROOT = _AGENT_APP_DIR.parent

import httpx  # noqa: E402
import yaml  # noqa: E402
from ag_ui.core import (  # noqa: E402
    EventType,
    RawEvent,
    RunFinishedEvent,
    RunStartedEvent,
    TextMessageContentEvent,
    TextMessageEndEvent,
    TextMessageStartEvent,
)
from ag_ui.encoder import EventEncoder  # noqa: E402
from ag_ui_langgraph.utils import make_json_safe  # noqa: E402
from langchain_core.callbacks import BaseCallbackHandler  # noqa: E402
from langchain_core.messages import (  # noqa: E402
    AIMessage,
    AIMessageChunk,
    HumanMessage,
    ToolMessage,
)

from agent import finish  # noqa: E402

_CAPPED_META = {
    "status": "incomplete",
    "incomplete_details": {"reason": "max_output_tokens"},
    "model_provider": "openai",
}
_COMPLETED_META = {"status": "completed", "model_provider": "openai"}


def _capped(content=""):
    return AIMessage(content=content, response_metadata=dict(_CAPPED_META))


def _completed(content="Two documents are waiting for review."):
    return AIMessage(content=content, response_metadata=dict(_COMPLETED_META))


# --------------------------------------------------------------------------
# finish_reason
# --------------------------------------------------------------------------


class TestFinishReason(unittest.TestCase):
    def test_a_responses_call_stopped_at_the_cap(self):
        self.assertEqual(finish.finish_reason(_capped()), finish.MAX_OUTPUT_TOKENS)

    def test_a_completed_responses_call(self):
        self.assertEqual(finish.finish_reason(_completed()), finish.COMPLETED)

    def test_another_incomplete_reason_is_kept_and_is_not_the_cap(self):
        msg = AIMessage(
            content="",
            response_metadata={
                "status": "incomplete",
                "incomplete_details": {"reason": "content_filter"},
            },
        )
        self.assertEqual(finish.finish_reason(msg), "content_filter")
        self.assertFalse(finish.needs_notice(finish.finish_reason(msg)))
        self.assertTrue(finish.needs_notice(finish.MAX_OUTPUT_TOKENS))
        self.assertTrue(finish.needs_notice(finish.EMPTY_FINAL))

    def test_chat_completions_finish_reasons(self):
        def reason(value):
            msg = AIMessage(content="x", response_metadata={"finish_reason": value})
            return finish.finish_reason(msg)

        self.assertEqual(reason("length"), finish.MAX_OUTPUT_TOKENS)
        self.assertEqual(reason("stop"), finish.COMPLETED)
        self.assertEqual(reason("tool_calls"), finish.COMPLETED)
        self.assertEqual(reason("content_filter"), "content_filter")

    def test_no_metadata_is_unknown_not_completed(self):
        self.assertEqual(finish.finish_reason(AIMessage(content="x")), finish.UNKNOWN)
        self.assertEqual(finish.finish_reason(None), finish.UNKNOWN)

    def test_a_model_dump_reads_like_the_message(self):
        # What a RAW event carries after ag_ui_langgraph's make_json_safe.
        dumped = make_json_safe(_capped())
        self.assertIsInstance(dumped, dict)
        self.assertEqual(finish.finish_reason(dumped), finish.MAX_OUTPUT_TOKENS)

    def test_streamed_chunks_keep_the_final_status(self):
        # streaming=True: the final AIMessage is the sum of the chunks, and only
        # the last chunk (response.incomplete) carries status.
        merged = (
            AIMessageChunk(content="", response_metadata={"model_provider": "openai"})
            + AIMessageChunk(content="", response_metadata={"model_provider": "openai"})
            + AIMessageChunk(content="", response_metadata=dict(_CAPPED_META))
        )
        self.assertEqual(finish.finish_reason(merged), finish.MAX_OUTPUT_TOKENS)

    def test_the_last_ai_message_decides(self):
        tool_step = AIMessage(
            content="",
            tool_calls=[{"name": "get_documents_by_status", "args": {}, "id": "c1"}],
            response_metadata=dict(_COMPLETED_META),
        )
        history = [
            HumanMessage(content="What needs review?"),
            tool_step,
            ToolMessage(content="[]", tool_call_id="c1"),
            _capped(),
        ]
        self.assertEqual(
            finish.last_ai_finish_reason(history), finish.MAX_OUTPUT_TOKENS
        )
        self.assertEqual(finish.last_ai_finish_reason(history[:3]), finish.COMPLETED)
        self.assertIsNone(finish.last_ai_finish_reason([HumanMessage(content="hi")]))
        self.assertIsNone(finish.last_ai_finish_reason(None))


# --------------------------------------------------------------------------
# The real langchain-openai responses stream
# --------------------------------------------------------------------------


def _response(status, output, reason=None, output_tokens=2000, reasoning=2000):
    return {
        "id": "resp_1",
        "object": "response",
        "created_at": 1,
        "model": "agent-llm-high",
        "status": status,
        "incomplete_details": {"reason": reason} if reason else None,
        "output": output,
        "parallel_tool_calls": True,
        "tool_choice": "auto",
        "tools": [],
        "usage": {
            "input_tokens": 51113,
            "input_tokens_details": {"cached_tokens": 0},
            "output_tokens": output_tokens,
            "output_tokens_details": {"reasoning_tokens": reasoning},
            "total_tokens": 51113 + output_tokens,
        },
    }


_REASONING_ITEM = {"type": "reasoning", "id": "rs_1", "summary": []}


def _reasoning_only_stream(final="incomplete"):
    """What the gateway streams when the whole cap goes on reasoning.

    `final` is the last event's status: "incomplete", as the responses API
    reports a cut, or "completed", for a gateway that doesn't relay it (the
    trace spans record no status either way, so both have to be handled).
    """
    last = (
        _response("incomplete", [_REASONING_ITEM], "max_output_tokens")
        if final == "incomplete"
        else _response("completed", [_REASONING_ITEM])
    )
    return [
        {
            "type": "response.created",
            "sequence_number": 0,
            "response": _response("in_progress", []),
        },
        {
            "type": "response.output_item.added",
            "sequence_number": 1,
            "output_index": 0,
            "item": _REASONING_ITEM,
        },
        {
            "type": "response.output_item.done",
            "sequence_number": 2,
            "output_index": 0,
            "item": _REASONING_ITEM,
        },
        {"type": f"response.{final}", "sequence_number": 3, "response": last},
    ]


def _answered_stream(text):
    message = {
        "type": "message",
        "id": "msg_1",
        "role": "assistant",
        "status": "completed",
        "content": [{"type": "output_text", "text": text, "annotations": []}],
    }
    return [
        {
            "type": "response.created",
            "sequence_number": 0,
            "response": _response("in_progress", []),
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
            "type": "response.output_text.done",
            "sequence_number": 4,
            "item_id": "msg_1",
            "output_index": 0,
            "content_index": 0,
            "text": text,
            "logprobs": [],
        },
        {
            "type": "response.output_item.done",
            "sequence_number": 5,
            "output_index": 0,
            "item": message,
        },
        {
            "type": "response.completed",
            "sequence_number": 6,
            "response": _response("completed", [message], output_tokens=900),
        },
    ]


class _Tokens(BaseCallbackHandler):
    """main.py's _StreamHandler, reduced to what /responses streams."""

    def __init__(self):
        self.tokens: list[str] = []

    def on_llm_new_token(self, token, **kwargs):
        if token:
            self.tokens.append(token)


class TestLangchainOpenAIStream(unittest.TestCase):
    """ChatOpenAI as the agent builds it: responses API, streaming, a cap."""

    def _invoke(self, events, max_tokens=8000):
        from langchain_openai import ChatOpenAI

        sent: list[dict] = []

        def handler(request: httpx.Request) -> httpx.Response:
            sent.append(json.loads(request.content))
            body = "".join(
                f"event: {e['type']}\ndata: {json.dumps(e)}\n\n" for e in events
            )
            return httpx.Response(
                200,
                headers={"content-type": "text/event-stream"},
                content=body.encode(),
            )

        llm = ChatOpenAI(
            model="agent-llm-high",
            api_key="test-key",
            base_url="https://gateway.test/ai-gateway/mlflow/v1",
            use_responses_api=True,
            reasoning_effort="high",
            streaming=True,
            max_tokens=max_tokens,
            timeout=180,
            max_retries=0,
            http_client=httpx.Client(transport=httpx.MockTransport(handler)),
        )
        tokens = _Tokens()
        msg = llm.invoke(
            [HumanMessage(content="What needs review?")],
            config={"callbacks": [tokens]},
        )
        return msg, tokens.tokens, sent

    def test_a_reasoning_only_capped_call_reaches_the_message_as_the_cap(self):
        msg, tokens, sent = self._invoke(_reasoning_only_stream())
        # The reasoning item arrives as a token (a content block), but no text:
        # counting it as an answer is what hid the capped turns.
        self.assertTrue(tokens)
        self.assertEqual("".join(finish.token_text(t) for t in tokens), "")
        self.assertFalse(getattr(msg, "tool_calls", None))
        self.assertEqual(finish.finish_reason(msg), finish.MAX_OUTPUT_TOKENS)
        # The /responses path then sends an error, not a silent "done".
        streamed_text = any(finish.token_text(t) for t in tokens)
        reason = finish.final_finish_reason(msg, cap=8000)
        self.assertEqual(reason, finish.MAX_OUTPUT_TOKENS)
        events = finish.finish_events(reason, streamed_text)
        self.assertEqual([e["type"] for e in events], ["error"])

    def test_a_cut_the_gateway_reports_as_completed_is_still_caught(self):
        # Signal 2: no text, no tool call, and usage at the call's cap (the
        # span's shape: exactly 2,000 out of 2,000, reasoning only).
        msg, tokens, _ = self._invoke(_reasoning_only_stream("completed"), 2000)
        self.assertEqual(finish.finish_reason(msg), finish.COMPLETED)
        self.assertEqual(msg.usage_metadata["output_tokens"], 2000)
        self.assertEqual(
            finish.final_finish_reason(msg, cap=2000), finish.MAX_OUTPUT_TOKENS
        )
        # Under a bigger cap the same message is an empty answer: still an error.
        self.assertEqual(finish.final_finish_reason(msg, cap=8000), finish.EMPTY_FINAL)
        self.assertEqual(
            [e["type"] for e in finish.finish_events(finish.EMPTY_FINAL, False)],
            ["error"],
        )

    def test_an_answered_call_is_completed_and_streams_its_text(self):
        msg, tokens, _ = self._invoke(_answered_stream("Two documents."))
        self.assertEqual(
            "".join(finish.token_text(t) for t in tokens), "Two documents."
        )
        self.assertEqual(finish.finish_reason(msg), finish.COMPLETED)
        self.assertEqual(finish.final_finish_reason(msg, cap=8000), finish.COMPLETED)

    def test_the_cap_goes_on_the_wire_as_max_output_tokens(self):
        _, _, sent = self._invoke(_answered_stream("ok"), max_tokens=8000)
        self.assertEqual(sent[0]["max_output_tokens"], 8000)
        self.assertEqual(sent[0]["reasoning"]["effort"], "high")


# --------------------------------------------------------------------------
# /responses
# --------------------------------------------------------------------------


class TestTokenText(unittest.TestCase):
    def test_strings_are_text(self):
        self.assertEqual(finish.token_text("Two"), "Two")
        self.assertEqual(finish.token_text(""), "")

    def test_text_blocks_are_text(self):
        self.assertEqual(
            finish.token_text([{"type": "text", "text": "Two ", "index": 0}]), "Two "
        )
        self.assertEqual(
            finish.token_text({"type": "output_text", "text": "docs"}), "docs"
        )

    def test_a_reasoning_block_is_not_text(self):
        block = [{"type": "reasoning", "id": "rs_1", "summary": [], "index": 0}]
        self.assertEqual(finish.token_text(block), "")

    def test_odd_shapes_are_not_text(self):
        for token in (None, 3, [None], [{"type": "text"}], [{"text": "no type"}]):
            self.assertEqual(finish.token_text(token), "", token)


def _final(content, tool_calls=None, meta=None, out=None):
    """One final agent message: content, tool calls, metadata, output tokens."""
    usage = (
        {"input_tokens": 39283, "output_tokens": out, "total_tokens": 39283 + out}
        if out is not None
        else None
    )
    return AIMessage(
        content=content,
        tool_calls=tool_calls or [],
        response_metadata=meta or {},
        usage_metadata=usage,
    )


_REASONING_ONLY = [{"type": "reasoning", "id": "rs_1", "summary": []}]
_TOOL_CALL = [{"name": "get_documents_by_status", "args": {}, "id": "c1"}]


class TestFinalFinishReason(unittest.TestCase):
    """Both signals (agent/finish.py): the API's status, then the plain fact."""

    def test_the_apis_reason_wins(self):
        self.assertEqual(
            finish.final_finish_reason(_capped(), cap=8000), finish.MAX_OUTPUT_TOKENS
        )
        filtered = _final(
            "",
            meta={"status": "incomplete", "incomplete_details": {"reason": "x_filter"}},
        )
        self.assertEqual(finish.final_finish_reason(filtered, cap=8000), "x_filter")

    def test_the_spans_shape_is_the_cap(self):
        # tr-2ac36226: reasoning only, no tool call, 2,000 out of 2,000.
        for meta in (dict(_COMPLETED_META), {}):
            msg = _final(_REASONING_ONLY, meta=meta, out=2000)
            self.assertEqual(
                finish.final_finish_reason(msg, cap=2000), finish.MAX_OUTPUT_TOKENS
            )

    def test_no_answer_below_the_cap_is_an_empty_final(self):
        msg = _final(_REASONING_ONLY, meta=dict(_COMPLETED_META), out=1500)
        self.assertEqual(finish.final_finish_reason(msg, cap=2000), finish.EMPTY_FINAL)
        self.assertEqual(
            finish.final_finish_reason(_final(""), cap=2000), "empty_final"
        )
        self.assertEqual(finish.final_finish_reason(_final("  \n")), "empty_final")

    def test_text_that_used_the_whole_cap_was_cut_short(self):
        msg = _final("Two documents are", meta=dict(_COMPLETED_META), out=2000)
        self.assertEqual(
            finish.final_finish_reason(msg, cap=2000), finish.MAX_OUTPUT_TOKENS
        )

    def test_an_answer_under_the_cap_is_completed(self):
        msg = _final("Two documents.", meta=dict(_COMPLETED_META), out=1953)
        self.assertEqual(finish.final_finish_reason(msg, cap=2000), finish.COMPLETED)
        # Content blocks with text count as text.
        blocks = [{"type": "text", "text": "Two documents."}]
        msg = _final(blocks, meta=dict(_COMPLETED_META), out=900)
        self.assertEqual(finish.final_finish_reason(msg, cap=8000), finish.COMPLETED)

    def test_a_tool_call_is_not_an_empty_answer(self):
        msg = _final("", tool_calls=_TOOL_CALL, meta=dict(_COMPLETED_META), out=120)
        self.assertEqual(finish.final_finish_reason(msg, cap=2000), finish.COMPLETED)

    def test_without_a_cap_usage_cannot_say_the_cap_was_reached(self):
        msg = _final(_REASONING_ONLY, meta=dict(_COMPLETED_META), out=2000)
        self.assertEqual(finish.final_finish_reason(msg), finish.EMPTY_FINAL)

    def test_a_dumped_message_reads_the_same(self):
        msg = _final(_REASONING_ONLY, meta=dict(_COMPLETED_META), out=2000)
        self.assertEqual(
            finish.final_finish_reason(make_json_safe(msg), cap=2000),
            finish.MAX_OUTPUT_TOKENS,
        )
        self.assertEqual(
            finish.last_ai_finish_reason([HumanMessage(content="q"), msg], cap=2000),
            finish.MAX_OUTPUT_TOKENS,
        )


class TestFinalAnswerText(unittest.TestCase):
    """What the /responses trace records as the turn's response."""

    def _turn(self, answer_content):
        tool_step = _final("", tool_calls=_TOOL_CALL, meta=dict(_COMPLETED_META))
        return [
            HumanMessage(content="What needs review?"),
            tool_step,
            ToolMessage(content='[{"document_id": "d-1"}]', tool_call_id="c1"),
            _final(answer_content, meta=dict(_COMPLETED_META)),
        ]

    def test_a_list_of_blocks_answer_after_a_tool_message_is_recorded(self):
        blocks = _REASONING_ONLY + [{"type": "text", "text": "Two documents."}]
        self.assertEqual(finish.final_answer_text(self._turn(blocks)), "Two documents.")

    def test_the_tool_result_is_never_the_answer(self):
        # The old pick (last message with str content) returned the tool result.
        messages = self._turn(_REASONING_ONLY)
        self.assertEqual(finish.final_answer_text(messages), "")
        self.assertEqual(finish.final_answer_text(messages[:3]), "")

    def test_a_plain_string_answer_still_reads(self):
        self.assertEqual(finish.final_answer_text(self._turn(" Done. ")), "Done.")
        self.assertEqual(finish.final_answer_text(None), "")


class TestResponsesText(unittest.TestCase):
    """main.py's /responses token loop: what's sent, and what decides error vs notice."""

    _REASONING = [{"type": "reasoning", "id": "rs_1", "summary": [], "index": 0}]

    def _turn(self, *calls):
        """Feed one turn: each call is the list of tokens one model call streams."""
        streamed, sent = finish.ResponsesText(), []
        for tokens in calls:
            streamed.model_started()
            for token in tokens:
                text = streamed.text(token)
                if text:
                    sent.append(text)
        return streamed, sent

    def test_only_text_is_sent(self):
        streamed, sent = self._turn(
            [self._REASONING, [{"type": "text", "text": "Two "}], "documents."]
        )
        self.assertEqual(sent, ["Two ", "documents."])
        self.assertTrue(streamed.any_text and streamed.final_call_text)

    def test_a_reasoning_only_turn_sends_nothing(self):
        streamed, sent = self._turn([self._REASONING])
        self.assertEqual(sent, [])
        self.assertFalse(streamed.any_text)

    def test_a_tool_steps_preamble_is_not_the_answer(self):
        # "Let me check." then a tool call, then a final call with no text: the
        # answer is missing, so the finish gets the error, not the notice.
        streamed, sent = self._turn(
            [[{"type": "text", "text": "Let me check."}]], [self._REASONING]
        )
        self.assertEqual(sent, ["Let me check."])
        self.assertTrue(streamed.any_text)
        self.assertFalse(streamed.final_call_text)
        (event,) = finish.finish_events(finish.EMPTY_FINAL, streamed.final_call_text)
        self.assertEqual(event["type"], "error")

    def test_a_final_call_with_text_gets_the_notice_when_cut(self):
        streamed, _ = self._turn(
            [], [self._REASONING, [{"type": "text", "text": "Two documents are"}]]
        )
        (event,) = finish.finish_events(
            finish.MAX_OUTPUT_TOKENS, streamed.final_call_text
        )
        self.assertEqual(event["type"], "token")


class TestTurnStatus(unittest.TestCase):
    def test_a_missing_or_cut_answer_is_not_ok(self):
        self.assertEqual(finish.turn_status(finish.COMPLETED), "ok")
        self.assertEqual(finish.turn_status(finish.UNKNOWN), "ok")
        self.assertEqual(finish.turn_status(None), "ok")
        self.assertEqual(
            finish.turn_status(finish.MAX_OUTPUT_TOKENS), "max_output_tokens"
        )
        self.assertEqual(finish.turn_status(finish.EMPTY_FINAL), "empty_final")


class TestResponsesEvents(unittest.TestCase):
    def test_a_capped_call_with_no_text_is_an_error_not_a_silent_done(self):
        events = finish.finish_events(finish.MAX_OUTPUT_TOKENS, False)
        self.assertEqual(len(events), 1)
        self.assertEqual(events[0]["type"], "error")
        self.assertEqual(events[0]["content"], finish.CAPPED_ERROR)
        self.assertTrue(events[0]["retryable"])
        self.assertEqual(events[0]["reason"], finish.MAX_OUTPUT_TOKENS)

    def test_a_truncated_answer_gets_the_notice_after_its_text(self):
        events = finish.finish_events(finish.MAX_OUTPUT_TOKENS, True)
        self.assertEqual(
            events, [{"type": "token", "content": f"\n\n{finish.CAPPED_NOTICE}"}]
        )

    def test_an_empty_final_is_an_error_too(self):
        (event,) = finish.finish_events(finish.EMPTY_FINAL, False)
        self.assertEqual(
            (event["type"], event["content"], event["reason"]),
            ("error", finish.EMPTY_ERROR, finish.EMPTY_FINAL),
        )
        self.assertEqual(
            finish.finish_events(finish.EMPTY_FINAL, True),
            [{"type": "token", "content": f"\n\n{finish.EMPTY_NOTICE}"}],
        )

    def test_nothing_is_added_to_a_finished_answer(self):
        for reason in (finish.COMPLETED, finish.UNKNOWN, "content_filter", None):
            for streamed in (True, False):
                self.assertEqual(finish.finish_events(reason, streamed), [])


# --------------------------------------------------------------------------
# AG-UI
# --------------------------------------------------------------------------


def _model_end(message, node="agent"):
    """The RAW event ag_ui_langgraph forwards for one chat-model call."""
    return RawEvent(
        type=EventType.RAW,
        event=make_json_safe(
            {
                "event": "on_chat_model_end",
                "metadata": {"langgraph_node": node},
                "data": {"output": message},
            }
        ),
    )


def _text(delta, message_id="m-1"):
    return [
        TextMessageStartEvent(
            type=EventType.TEXT_MESSAGE_START, message_id=message_id, role="assistant"
        ),
        TextMessageContentEvent(
            type=EventType.TEXT_MESSAGE_CONTENT, message_id=message_id, delta=delta
        ),
        TextMessageEndEvent(type=EventType.TEXT_MESSAGE_END, message_id=message_id),
    ]


def _run(*middle):
    return [
        RunStartedEvent(type=EventType.RUN_STARTED, thread_id="t-1", run_id="r-1"),
        *middle,
        RunFinishedEvent(type=EventType.RUN_FINISHED, thread_id="t-1", run_id="r-1"),
    ]


def _through_guard(events, cap=None):
    """What _TracedAGUIAgent.run forwards: the guard's extras, then the event."""
    guard = finish.AguiFinishGuard(cap=cap)
    out = []
    for event in events:
        out.extend(guard.extra_events(event))
        out.append(event)
    return guard, out


def _kind(event):
    return event.type.value if hasattr(event.type, "value") else event.type


class TestAguiGuard(unittest.TestCase):
    def _notice(self, out):
        kinds = [_kind(e) for e in out]
        self.assertEqual(kinds[-1], "RUN_FINISHED")
        self.assertEqual(
            kinds[-4:-1],
            ["TEXT_MESSAGE_START", "TEXT_MESSAGE_CONTENT", "TEXT_MESSAGE_END"],
        )
        start, content, end = out[-4:-1]
        self.assertEqual(start.role, "assistant")
        self.assertEqual(
            {start.message_id, content.message_id, end.message_id}, {start.message_id}
        )
        return content.delta

    def test_a_reasoning_only_capped_answer_gets_the_error_wording(self):
        guard, out = _through_guard(_run(_model_end(_capped())))
        self.assertEqual(self._notice(out), finish.CAPPED_ERROR)
        self.assertEqual(guard.reason, finish.MAX_OUTPUT_TOKENS)
        self.assertTrue(guard.notice_sent)
        self.assertFalse(guard.streamed_text)

    def test_a_truncated_answer_gets_the_notice(self):
        guard, out = _through_guard(
            _run(*_text("Two documents are"), _model_end(_capped("Two documents are")))
        )
        self.assertEqual(self._notice(out), finish.CAPPED_NOTICE)
        self.assertTrue(guard.streamed_text)

    def test_a_completed_run_is_forwarded_unchanged(self):
        events = _run(*_text("Two documents."), _model_end(_completed()))
        guard, out = _through_guard(events)
        self.assertEqual(out, events)
        self.assertEqual(guard.reason, finish.COMPLETED)
        self.assertFalse(guard.notice_sent)

    def test_the_last_agent_call_decides(self):
        # A tool step that hit nothing, then a final answer that completed.
        _, out = _through_guard(_run(_model_end(_capped()), _model_end(_completed())))
        self.assertNotIn("TEXT_MESSAGE_START", [_kind(e) for e in out])

    def test_another_nodes_model_call_does_not_count(self):
        # pre_model_hook's summarizer is a model call under its own node.
        guard, out = _through_guard(
            _run(_model_end(_completed()), _model_end(_capped(), node="pre_model_hook"))
        )
        self.assertEqual(guard.reason, finish.COMPLETED)
        self.assertFalse(guard.notice_sent)

    def test_the_spans_shape_is_caught_through_the_run_cap(self):
        # No status the guard could read, usage at the run's cap.
        msg = _final(_REASONING_ONLY, meta=dict(_COMPLETED_META), out=2000)
        guard, out = _through_guard(_run(_model_end(msg)), cap=2000)
        self.assertEqual(self._notice(out), finish.CAPPED_ERROR)
        self.assertEqual(guard.reason, finish.MAX_OUTPUT_TOKENS)

    def test_an_empty_final_gets_its_own_wording(self):
        msg = _final(_REASONING_ONLY, meta=dict(_COMPLETED_META), out=1500)
        guard, out = _through_guard(_run(_model_end(msg)), cap=8000)
        self.assertEqual(self._notice(out), finish.EMPTY_ERROR)
        self.assertEqual(guard.reason, finish.EMPTY_FINAL)
        guard, out = _through_guard(
            _run(*_text("Let me check."), _model_end(msg)), cap=8000
        )
        self.assertEqual(self._notice(out), finish.EMPTY_NOTICE)

    def test_a_tool_step_then_an_answer_is_left_alone(self):
        tool_step = _final(
            "", tool_calls=_TOOL_CALL, meta=dict(_COMPLETED_META), out=90
        )
        answer = _final("Two documents.", meta=dict(_COMPLETED_META), out=1953)
        events = _run(
            _model_end(tool_step), *_text("Two documents."), _model_end(answer)
        )
        guard, out = _through_guard(events, cap=2000)
        self.assertEqual(out, events)
        self.assertEqual(guard.reason, finish.COMPLETED)

    def test_the_notice_is_sent_once(self):
        guard = finish.AguiFinishGuard()
        guard.extra_events(_model_end(_capped()))
        done = RunFinishedEvent(type=EventType.RUN_FINISHED, thread_id="t", run_id="r")
        self.assertEqual(len(guard.extra_events(done)), 3)
        self.assertEqual(guard.extra_events(done), [])

    def test_the_notice_encodes_like_any_other_event(self):
        _, out = _through_guard(_run(_model_end(_capped())))
        frames = [EventEncoder().encode(e) for e in out]
        self.assertTrue(all(f.startswith("data: ") for f in frames))
        payloads = [json.loads(f[len("data: ") :]) for f in frames]
        self.assertEqual(payloads[-3]["delta"], finish.CAPPED_ERROR)


# --------------------------------------------------------------------------
# The per-tier cap reaches the model client
# --------------------------------------------------------------------------


class TestCapIsApplied(unittest.TestCase):
    def setUp(self):
        from agent import graph as graph_mod

        self.graph_mod = graph_mod
        self.built: list[dict] = []
        self._cache = patch.dict(graph_mod._agui_graph_cache, clear=True)
        self._cache.start()
        self._patches = patch.multiple(
            graph_mod,
            build_chat_openai=lambda **kwargs: self.built.append(kwargs) or object(),
            resolve_prompt=lambda *a: SimpleNamespace(template="prompt"),
            _personalize=lambda template, ctx: template,
            get_store=lambda: None,
            get_all_tools=lambda: [],
            get_ready_async_checkpointer=lambda: None,
            hold_for_lakebase=lambda graph: None,
            create_react_agent=lambda **kw: SimpleNamespace(
                checkpointer=kw.get("checkpointer")
            ),
        )
        self._patches.start()

    def tearDown(self):
        self._patches.stop()
        self._cache.stop()

    def test_create_agent_passes_the_tier_cap_and_timeout(self):
        self.graph_mod.create_agent(
            stateless=True, tools=[], max_tokens=4000, llm_timeout_s=120.0
        )
        self.assertEqual(self.built[-1]["max_tokens"], 4000)
        self.assertEqual(self.built[-1]["timeout"], 120.0)

    def test_an_unrouted_agent_gets_the_high_limits(self):
        from agent.routing import tier_llm_limits

        self.graph_mod.create_agent(stateless=True, tools=[])
        self.assertEqual(
            (self.built[-1]["max_tokens"], self.built[-1]["timeout"]),
            tier_llm_limits(None),
        )
        self.assertEqual(tier_llm_limits(None), tier_llm_limits("high"))

    def test_both_agui_graph_builds_use_the_tier_cap(self):
        # With no ready async saver the graph is rebuilt on a MemorySaver: that
        # second model client must carry the same limits.
        self.graph_mod.get_agui_graph(
            reasoning_effort="high", cache_key="k", max_tokens=8000, llm_timeout_s=180.0
        )
        self.assertEqual(len(self.built), 2)
        for kwargs in self.built:
            self.assertEqual((kwargs["max_tokens"], kwargs["timeout"]), (8000, 180.0))

    def test_no_literal_cap_is_left_in_graph_py(self):
        source = (_AGENT_APP_DIR / "agent" / "graph.py").read_text()
        self.assertNotIn("max_tokens=2000", source)
        self.assertNotIn("timeout=90,", source)


class TestMainWiring(unittest.TestCase):
    """main.py can't be imported in a unit test (it builds the app), so this
    reads it: both answer paths pass the tier limits and check the finish."""

    @classmethod
    def setUpClass(cls):
        cls.tree = ast.parse((_AGENT_APP_DIR / "main.py").read_text())

    def _calls(self, name):
        return [
            node
            for node in ast.walk(self.tree)
            if isinstance(node, ast.Call)
            and getattr(node.func, "id", getattr(node.func, "attr", None)) == name
        ]

    def _keywords(self, call):
        return {kw.arg for kw in call.keywords}

    def test_every_agent_build_gets_the_limits(self):
        for name in ("create_agent", "get_agui_graph"):
            routed = [
                c for c in self._calls(name) if "reasoning_effort" in self._keywords(c)
            ]
            self.assertTrue(routed, name)
            for call in routed:
                self.assertLessEqual(
                    {"max_tokens", "llm_timeout_s"}, self._keywords(call), name
                )
        # /responses' routed tier, the AG-UI tier graphs at boot, and the AG-UI
        # run's cap for its finish guard.
        self.assertEqual(len(self._calls("tier_llm_limits")), 3)

    def test_both_paths_check_the_finish_against_their_cap(self):
        self.assertEqual(len(self._calls("finish_events")), 1)
        (guard,) = self._calls("AguiFinishGuard")
        self.assertIn("cap", self._keywords(guard))
        (last,) = self._calls("last_ai_finish_reason")
        self.assertIn("cap", self._keywords(last))

    def test_responses_counts_and_sends_text_not_tokens(self):
        # A reasoning block is a token; ResponsesText says what text was sent,
        # and only that text goes out.
        source = (_AGENT_APP_DIR / "main.py").read_text()
        self.assertEqual(len(self._calls("ResponsesText")), 1)
        self.assertNotIn("emitted_any_token", source)
        self.assertNotIn("'content': item[1]", source)
        # The error-or-notice choice rests on the final model call's text.
        (events,) = self._calls("finish_events")
        self.assertEqual(ast.unparse(events.args[1]), "streamed.final_call_text")

    def test_the_stream_handler_marks_each_model_call(self):
        # The handler lives in agent/responses_stream.py, where its own tests
        # (tests/test_responses_stream.py) drive it through a real graph.
        self.assertEqual(len(self._calls("ResponsesStreamHandler")), 1)
        classes = {n.name for n in ast.walk(self.tree) if isinstance(n, ast.ClassDef)}
        self.assertNotIn("_StreamHandler", classes)

    def test_the_trace_records_the_answer_and_the_log_the_status(self):
        self.assertEqual(len(self._calls("final_answer_text")), 1)
        self.assertEqual(len(self._calls("turn_status")), 1)
        self.assertNotIn(
            "agent_turn_end status=ok", (_AGENT_APP_DIR / "main.py").read_text()
        )


# --------------------------------------------------------------------------
# Bundle variables, app env and settings agree
# --------------------------------------------------------------------------

_LIMITS = {
    # bundle variable: (app env var, settings field)
    "agent_max_tokens_low": ("LLM_MAX_TOKENS_LOW", "agent_max_tokens_low"),
    "agent_max_tokens_med": ("LLM_MAX_TOKENS_MED", "agent_max_tokens_med"),
    "agent_max_tokens_high": ("LLM_MAX_TOKENS_HIGH", "agent_max_tokens_high"),
    "agent_llm_timeout_low": ("LLM_TIMEOUT_LOW", "agent_llm_timeout_low"),
    "agent_llm_timeout_med": ("LLM_TIMEOUT_MED", "agent_llm_timeout_med"),
    "agent_llm_timeout_high": ("LLM_TIMEOUT_HIGH", "agent_llm_timeout_high"),
}


class TestBundleWiring(unittest.TestCase):
    def setUp(self):
        self._env = patch.dict("os.environ")
        self._env.start()
        import os

        for env_name, _ in _LIMITS.values():
            os.environ.pop(env_name, None)

    def tearDown(self):
        self._env.stop()

    def test_bundle_defaults_match_the_settings_defaults(self):
        from config import Settings

        variables = yaml.safe_load(
            (_REPO_ROOT / "bundles" / "_shared" / "variables.yml").read_text()
        )["variables"]
        settings = Settings()
        for var, (_, field) in _LIMITS.items():
            self.assertEqual(
                float(variables[var]["default"]), float(getattr(settings, field)), var
            )

    def test_the_agent_app_carries_each_variable_in_its_env_var(self):
        doc = yaml.safe_load(
            (
                _REPO_ROOT / "bundles" / "apps" / "resources" / "agent_app.yml"
            ).read_text()
        )
        (app,) = doc["resources"]["apps"].values()
        env = {e["name"]: e.get("value") for e in app["config"]["env"]}
        for var, (env_name, _) in _LIMITS.items():
            self.assertEqual(env.get(env_name), f"${{var.{var}}}", env_name)

    def test_settings_read_the_env_vars(self):
        import os

        from config import Settings

        for i, (env_name, _) in enumerate(_LIMITS.values()):
            os.environ[env_name] = str(1000 + i)
        settings = Settings()
        for i, (_, field) in enumerate(_LIMITS.values()):
            self.assertEqual(float(getattr(settings, field)), 1000.0 + i, field)
