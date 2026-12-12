"""The /responses path's LangChain callback handler (main.py's event_stream).

/responses runs agent.invoke in a worker thread (its sync PostgresSaver rules
out astream_events), and this handler publishes what the SSE generator sends:
model-call starts, tokens and tool events, on a thread-safe queue it drains.

Only the agent's own model calls count. The ReAct graph's model node is
agent.finish.AGENT_NODE; the summarizer in pre_model_hook is a model call under
its own node. A model call starts a new "final call" only on the agent node, and a token
reaches the queue only from an agent-node call, so another node's model call
can neither reset the
error-or-notice choice nor stream its text as the answer. Today the summarizer
doesn't stream on this path (its ChatOpenAI isn't built with streaming=True and
invoke() has no streaming handler), so the token filter is a guard, not a fix.

Queue items: ("model_start",), ("token", token),
("tool_start", name, input, run_id), ("tool_end", name, output, run_id, ms).
"""

from __future__ import annotations

import json
import queue
import time
from typing import Any

from langchain_core.callbacks import BaseCallbackHandler

from agent.finish import is_agent_call


class ResponsesStreamHandler(BaseCallbackHandler):
    def __init__(self) -> None:
        self.q: queue.Queue = queue.Queue()
        # Track tool execution wall-clock time. Keyed by LangChain run_id (UUID
        # per tool invocation, unique even when the same tool is called twice
        # in a turn). Server-measured timing is the source of truth: the
        # frontend's SSE-arrival diff was always near-zero because the events
        # are queued back-to-back.
        self.tool_starts: dict = {}
        # The run_ids of the agent node's model calls.
        self._agent_runs: set[str] = set()

    def _model_start(self, run_id: Any, metadata: dict | None) -> None:
        if is_agent_call(metadata):
            self._agent_runs.add(str(run_id))
            # Where this call's tokens begin, so the consumer knows whether the
            # final call streamed any text.
            self.q.put(("model_start",))

    def on_chat_model_start(self, serialized, messages, *, run_id=None, **kwargs):
        self._model_start(run_id, kwargs.get("metadata"))

    def on_llm_start(self, serialized, prompts, *, run_id=None, **kwargs):
        self._model_start(run_id, kwargs.get("metadata"))

    def on_llm_new_token(self, token, *, run_id=None, **kwargs):  # noqa: D401
        if token and str(run_id) in self._agent_runs:
            self.q.put(("token", token))

    def on_tool_start(self, serialized, input_str, **kwargs):
        name = (serialized or {}).get("name") or "tool"
        run_id = str(kwargs.get("run_id") or "")
        try:
            tool_input = json.loads(input_str) if input_str else {}
        except Exception:
            tool_input = {"raw": str(input_str)[:200]}
        if run_id:
            self.tool_starts[run_id] = time.monotonic()
        self.q.put(("tool_start", name, tool_input, run_id))

    def on_tool_end(self, output, **kwargs):
        name = kwargs.get("name") or "tool"
        run_id = str(kwargs.get("run_id") or "")
        out_str = (
            output.content
            if hasattr(output, "content")
            else str(output) if output is not None else ""
        )
        if not isinstance(out_str, str):
            out_str = str(out_str)
        if len(out_str) > 500:
            out_str = out_str[:500] + "..."
        start = self.tool_starts.pop(run_id, None) if run_id else None
        duration_ms = (
            int((time.monotonic() - start) * 1000) if start is not None else None
        )
        self.q.put(("tool_end", name, out_str, run_id, duration_ms))
