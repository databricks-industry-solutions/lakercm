"""What the AG-UI proxy records for a turn, from the events it side-observes.

Every tool call used to be stored with `"input": {}`: the proxy never read
TOOL_CALL_ARGS, so a reloaded conversation could not say what the agent asked
a tool for. On dev, every saved call had an empty input, search_payer_policy's
query included.

Run from reviewer_app/ as the working directory:
  python3 -m unittest tests.test_turn_recorder
"""

from __future__ import annotations

import os
import sys
import types
import unittest
from unittest.mock import MagicMock

_REVIEWER_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REVIEWER_DIR not in sys.path:
    sys.path.insert(0, _REVIEWER_DIR)


def _install_stubs() -> None:
    """Stub what importing routes.chat pulls in (as test_delete_conversation)."""
    if "httpx" not in sys.modules:
        httpx_mod = types.ModuleType("httpx")
        httpx_mod.AsyncClient = MagicMock()  # type: ignore[attr-defined]
        httpx_mod.Timeout = MagicMock()  # type: ignore[attr-defined]
        sys.modules["httpx"] = httpx_mod
    if "config" not in sys.modules:
        cfg = types.ModuleType("config")

        class _Settings:
            lakercm_schema = "lakercm"
            agent_app_url = "https://agent.example/"
            auto_verdict_threshold = 0.92
            automated_reviewer_email = "<automated>"

        cfg.settings = _Settings()  # type: ignore[attr-defined]
        sys.modules["config"] = cfg
    if "databricks" not in sys.modules:
        dbx = types.ModuleType("databricks")
        sdk = types.ModuleType("databricks.sdk")

        class _WorkspaceClient:
            class config:
                @staticmethod
                def _header_factory():
                    return {}

        sdk.WorkspaceClient = _WorkspaceClient  # type: ignore[attr-defined]
        sys.modules["databricks"] = dbx
        sys.modules["databricks.sdk"] = sdk


from tests._isolation import IsolatedModules  # noqa: E402

_ISOLATION = IsolatedModules()
chat = None


def setUpModule():
    global chat
    _ISOLATION.start(purge_first_party=True)
    _install_stubs()
    for name in ("routes.chat", "services.agent_client"):
        sys.modules.pop(name, None)
    import importlib

    chat = importlib.import_module("routes.chat")


def tearDownModule():
    _ISOLATION.stop()


def _tool_turn(args_deltas, call_id="call-1", tool="search_payer_policy"):
    """A ReAct turn: the tool call streams first, then the assistant text."""
    events = [{"type": "TOOL_CALL_START", "toolCallId": call_id, "toolCallName": tool}]
    events += [
        {"type": "TOOL_CALL_ARGS", "toolCallId": call_id, "delta": d}
        for d in args_deltas
    ]
    events += [
        {"type": "TOOL_CALL_END", "toolCallId": call_id},
        {"type": "TOOL_CALL_RESULT", "toolCallId": call_id, "content": "POL-VD-PA-014"},
        {"type": "TEXT_MESSAGE_START", "messageId": "m1"},
        {"type": "TEXT_MESSAGE_CONTENT", "messageId": "m1", "delta": "Yes."},
        {
            "type": "RAW",
            "event": {
                "event": "on_custom_event",
                "name": "trace_marker",
                "data": {"trace_id": "tr-1"},
            },
        },
        {"type": "RUN_FINISHED"},
    ]
    return events


def _record(events):
    turn = chat._TurnRecorder()
    finished = [turn.observe(e) for e in events]
    return turn, finished


class TestToolCallInputs(unittest.TestCase):
    def test_streamed_arguments_are_recorded_on_the_call(self):
        turn, finished = _record(
            _tool_turn(['{"query": "prior auth', 'orization MRI", "num_results": 3}'])
        )
        (call,) = turn.tools_by_msg["m1"]
        self.assertEqual(
            call,
            {
                "tool": "search_payer_policy",
                "input": {"query": "prior authorization MRI", "num_results": 3},
                "status": "completed",
                "run_id": "call-1",
                "output_preview": "POL-VD-PA-014",
            },
        )
        # Only RUN_FINISHED says the turn is ready to persist.
        self.assertEqual(finished, [False] * (len(finished) - 1) + [True])

    def test_a_call_with_no_arguments_records_an_empty_input(self):
        turn, _ = _record(_tool_turn([]))
        self.assertEqual(turn.tools_by_msg["m1"][0]["input"], {})

    def test_snake_case_ids_are_followed_too(self):
        events = _tool_turn(['{"status": "pending"}'])
        for e in events:
            if "toolCallId" in e:
                e["tool_call_id"] = e.pop("toolCallId")
        turn, _ = _record(events)
        self.assertEqual(turn.tools_by_msg["m1"][0]["input"], {"status": "pending"})

    def test_arguments_that_are_not_an_object_are_kept_as_text(self):
        self.assertEqual(chat._tool_input('"pending"'), {"_value": "pending"})
        self.assertEqual(chat._tool_input("{not json"), {"_raw": "{not json"})
        self.assertEqual(chat._tool_input(""), {})

    def test_oversized_arguments_are_cut_to_the_bound(self):
        raw = '{"query": "' + "x" * (chat._TOOL_INPUT_MAX_CHARS + 50) + '"}'
        stored = chat._tool_input(raw)
        self.assertEqual(list(stored), ["_truncated"])
        self.assertEqual(len(stored["_truncated"]), chat._TOOL_INPUT_MAX_CHARS)


class TestTheTurnStillRecordsWhatItDid(unittest.TestCase):
    """The moved bookkeeping behaves as it did inline in the route."""

    def test_text_and_trace_id_are_recorded(self):
        turn, _ = _record(_tool_turn(["{}"]))
        self.assertEqual(turn.message_order, ["m1"])
        self.assertEqual(turn.text_by_msg, {"m1": "Yes."})
        self.assertEqual(turn.trace_id, "tr-1")

    def test_tools_with_no_assistant_text_get_a_row_of_their_own(self):
        events = [
            e
            for e in _tool_turn(['{"status": "failed"}'])
            if not e["type"].startswith("TEXT_MESSAGE")
        ]
        turn, _ = _record(events)
        self.assertEqual(turn.message_order, ["__synth_tools_only__"])
        (call,) = turn.tools_by_msg["__synth_tools_only__"]
        self.assertEqual(call["input"], {"status": "failed"})

    def test_a_result_for_an_unknown_call_is_ignored(self):
        turn, finished = _record(
            [{"type": "TOOL_CALL_RESULT", "toolCallId": "nope", "content": "x"}]
        )
        self.assertEqual((turn.tools_by_msg, finished), ({}, [False]))


if __name__ == "__main__":
    unittest.main()
