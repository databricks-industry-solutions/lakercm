"""How the agent's final model call ended, so a capped answer is never silent.

On the responses API, reasoning tokens count against the same output cap as
the answer. A high-effort call can spend the whole cap reasoning and end with
no text and no tool call. The graph then ends normally, so before this module
the turn finished "OK" with an empty answer. In one such turn the final call
had exactly 2,000 out of a 2,000 cap, two reasoning items and no text.

Two signals, because only one of them has been seen so far:

  1. response_metadata. langchain-openai 1.6.0 copies the response's `status`
     and `incomplete_details` (or a chat completion's `finish_reason`) into the
     final AIMessage, so a `response.incomplete` from the gateway reads as
     "max_output_tokens" (tests/test_output_cap.py drives the real library).
     Whether the gateway sends `response.incomplete` for a capped call isn't
     known: the trace spans don't record status at all.
  2. The plain fact. A final message with no text and no tool call is never an
     answer. It reads "max_output_tokens" when its usage reached the call's
     cap, and "empty_final" otherwise. A message with text whose usage reached
     the cap reads "max_output_tokens" too: it was cut short even if the
     status says "completed".

Both answer paths use final_finish_reason():

  * /responses (main.py) reads the last AI message of the result and emits
    finish_events(): an `error` when no text was streamed, a one-line notice
    token after the text when some was. "Text" is token_text(): on the
    responses API a streamed token can be a reasoning block, which isn't.
  * AG-UI (main.py's _TracedAGUIAgent) runs its events through AguiFinishGuard,
    which reads the agent node's on_chat_model_end RAW events and, before
    RUN_FINISHED, adds one assistant text message with the same wording. No
    new CUSTOM event: the reviewer relay passes only the ones it knows.

Both tag the trace with agent.finish_reason. Pure functions and a small state
machine, so the tests need neither a model nor the app.
"""

from __future__ import annotations

import uuid
from typing import Any, Iterable

COMPLETED = "completed"
MAX_OUTPUT_TOKENS = "max_output_tokens"
EMPTY_FINAL = "empty_final"
UNKNOWN = "unknown"

# The model node of create_react_agent. The summarizer in pre_model_hook makes
# model calls too, under its own node, and must not count as the answer.
AGENT_NODE = "agent"

TRACE_TAG = "agent.finish_reason"

CAPPED_NOTICE = (
    "(This answer was cut short: the model reached its output limit. "
    "Ask again, or ask a narrower question.)"
)
CAPPED_ERROR = (
    "The model used its whole output budget before it could answer. "
    "Please try again, or ask a narrower question."
)
EMPTY_NOTICE = "(The model stopped before it finished answering. Please ask again.)"
EMPTY_ERROR = "The model finished without writing an answer. Please try again."

# What the reviewer sees for each finish that needs saying:
# (no text was streamed, some text was streamed).
_WORDING = {
    MAX_OUTPUT_TOKENS: (CAPPED_ERROR, CAPPED_NOTICE),
    EMPTY_FINAL: (EMPTY_ERROR, EMPTY_NOTICE),
}

# finish_reason values (chat completions, and providers the gateway relays)
# that mean the model ended its turn on its own.
_FINISHED_NORMALLY = {"stop", "tool_calls", "function_call", "end_turn"}

_TEXT_BLOCKS = ("text", "output_text")


def _get(message: Any, name: str) -> Any:
    """A field of a message object, its model_dump(), or an lc dump."""
    if isinstance(message, dict):
        value = message.get(name)
        if value is None and isinstance(message.get("kwargs"), dict):
            value = message["kwargs"].get(name)
        return value
    return getattr(message, name, None)


def finish_reason(message: Any) -> str:
    """The finish reason the API reported for one AI message.

    "completed", "max_output_tokens", another reason the API gave (such as
    "content_filter"), or "unknown" when the message carries none.
    """
    meta = _get(message, "response_metadata")
    meta = meta if isinstance(meta, dict) else {}
    status = str(meta.get("status") or "")
    if status == "incomplete":
        details = meta.get("incomplete_details")
        reason = details.get("reason") if isinstance(details, dict) else None
        return str(reason or "incomplete")
    if status == "completed":
        return COMPLETED
    if status:
        return status  # failed, cancelled, ...
    legacy = meta.get("finish_reason")
    if legacy == "length":
        return MAX_OUTPUT_TOKENS
    if legacy in _FINISHED_NORMALLY:
        return COMPLETED
    return str(legacy) if legacy else UNKNOWN


def token_text(token: Any) -> str:
    """The answer text in one on_llm_new_token token, or in a message's content.

    With the responses API, langchain-openai 1.6 passes content blocks, not
    strings: [{"type": "text", "text": "..."}] for answer text and
    [{"type": "reasoning", ...}] when a reasoning item starts. A reasoning
    block is a token but not text, so it can't count as an answer having been
    streamed: earlier code did count it, which is also why a capped turn got
    neither text nor the "unable to generate" fallback.
    """
    if isinstance(token, str):
        return token
    blocks = [token] if isinstance(token, dict) else token
    if not isinstance(blocks, list):
        return ""
    return "".join(
        block["text"]
        for block in blocks
        if isinstance(block, dict)
        and block.get("type") in _TEXT_BLOCKS
        and isinstance(block.get("text"), str)
    )


def _output_tokens(message: Any) -> int | None:
    usage = _get(message, "usage_metadata")
    value = usage.get("output_tokens") if isinstance(usage, dict) else None
    return value if isinstance(value, int) else None


def final_finish_reason(message: Any, cap: int | None = None) -> str:
    """How one agent model call ended, with both signals (module docstring).

    `cap` is the max_tokens the call was built with; without it, usage can't
    say the cap was reached.
    """
    reason = finish_reason(message)
    if reason not in (COMPLETED, UNKNOWN):
        return reason  # the API said why: max_output_tokens, content_filter, ...
    out = _output_tokens(message)
    if cap and out is not None and out >= cap:
        return MAX_OUTPUT_TOKENS
    if not token_text(_get(message, "content")).strip() and not _get(
        message, "tool_calls"
    ):
        return EMPTY_FINAL
    return reason


def _is_ai(message: Any) -> bool:
    kind = _get(message, "type")
    return kind in ("ai", "AIMessageChunk")


def last_ai_finish_reason(
    messages: Iterable[Any] | None, cap: int | None = None
) -> str | None:
    """final_finish_reason of the last AI message, or None when there is none."""
    for message in reversed(list(messages or [])):
        if _is_ai(message):
            return final_finish_reason(message, cap)
    return None


def final_answer_text(messages: Iterable[Any] | None) -> str:
    """The text of the last AI message: the turn's answer ("" if it has none).

    Only an AI message counts. Picking the last message with string content
    used to land on a ToolMessage, because the answer's content is a list of
    blocks on the responses API, so traces recorded a tool result as the
    response.
    """
    for message in reversed(list(messages or [])):
        if _is_ai(message):
            return token_text(_get(message, "content")).strip()
    return ""


def needs_notice(reason: str | None) -> bool:
    """Whether a finish has to be said out loud: cut short, or no answer."""
    return reason in _WORDING


def turn_status(reason: str | None) -> str:
    """agent_turn_end's status: "ok", or the reason the answer is missing or cut."""
    return str(reason) if needs_notice(reason) else "ok"


class ResponsesText:
    """What /responses has streamed this turn, model call by model call.

    main.py's token loop calls model_started() when a model call starts, and
    text(token) for each token: it returns the text to send, "" for a
    reasoning block (never sent). `any_text`: some text went out this turn.
    `final_call_text`: the last model call sent text. That's what decides
    between the `error` and the notice: text a tool step streamed before
    calling its tool isn't the answer.
    """

    def __init__(self) -> None:
        self.any_text = False
        self.final_call_text = False

    def model_started(self) -> None:
        self.final_call_text = False

    def text(self, token: Any) -> str:
        text = token_text(token)
        if text:
            self.any_text = True
            self.final_call_text = True
        return text


def finish_events(reason: str | None, streamed_text: bool) -> list[dict]:
    """The /responses events a finish needs ([] when it needs none).

    No text streamed by the final model call: an `error`, so the client never
    shows a silent "done". Some: a notice token after it, so a truncated
    answer reads as one.
    """
    if not needs_notice(reason):
        return []
    error_text, notice_text = _WORDING[reason]
    if not streamed_text:
        return [
            {
                "type": "error",
                "content": error_text,
                "retryable": True,
                "reason": reason,
            }
        ]
    return [{"type": "token", "content": f"\n\n{notice_text}"}]


def _field(event: Any, name: str) -> Any:
    if isinstance(event, dict):
        return event.get(name)
    return getattr(event, name, None)


def _event_type(event: Any) -> str | None:
    kind = _field(event, "type")
    return getattr(kind, "value", kind)


def is_agent_call(metadata: Any) -> bool:
    """Whether a model call's callback metadata puts it on the agent node.

    A call outside any graph node (no langgraph_node) counts too. The
    summarizer in pre_model_hook, under its own node, doesn't.
    """
    node = metadata.get("langgraph_node") if isinstance(metadata, dict) else None
    return node in (None, AGENT_NODE)


def model_end_reason(raw: Any, cap: int | None = None) -> str | None:
    """final_finish_reason from one RAW event's payload, when it is the agent
    node's on_chat_model_end; None for every other event."""
    if not isinstance(raw, dict) or raw.get("event") != "on_chat_model_end":
        return None
    if not is_agent_call(raw.get("metadata")):
        return None
    output = (raw.get("data") or {}).get("output")
    return final_finish_reason(output, cap) if output is not None else None


class AguiFinishGuard:
    """Watches one AG-UI run and adds the notice before RUN_FINISHED.

    Call extra_events(event) on every event before forwarding it, and forward
    what it returns first. `reason` is the last agent model call's finish
    reason (None when the run had none), for the trace tag. `cap` is the
    max_tokens the run's graph was built with.
    """

    def __init__(self, cap: int | None = None) -> None:
        self.cap = cap
        self.reason: str | None = None
        self.streamed_text = False
        self.notice_sent = False

    def extra_events(self, event: Any) -> list:
        kind = _event_type(event)
        if kind in ("TEXT_MESSAGE_CONTENT", "TEXT_MESSAGE_CHUNK"):
            if _field(event, "delta"):
                self.streamed_text = True
        elif kind == "RAW":
            reason = model_end_reason(_field(event, "event"), self.cap)
            if reason is not None:
                self.reason = reason
        elif kind == "RUN_FINISHED" and needs_notice(self.reason):
            if not self.notice_sent:
                self.notice_sent = True
                error_text, notice_text = _WORDING[self.reason]
                return notice_events(notice_text if self.streamed_text else error_text)
        return []


def notice_events(text: str) -> list:
    """One complete assistant text message carrying `text`, as AG-UI events."""
    from ag_ui.core import (
        EventType,
        TextMessageContentEvent,
        TextMessageEndEvent,
        TextMessageStartEvent,
    )

    message_id = f"finish-{uuid.uuid4().hex[:12]}"
    return [
        TextMessageStartEvent(
            type=EventType.TEXT_MESSAGE_START, message_id=message_id, role="assistant"
        ),
        TextMessageContentEvent(
            type=EventType.TEXT_MESSAGE_CONTENT, message_id=message_id, delta=text
        ),
        TextMessageEndEvent(type=EventType.TEXT_MESSAGE_END, message_id=message_id),
    ]
