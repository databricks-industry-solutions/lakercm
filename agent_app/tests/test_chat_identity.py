"""Who a chat turn runs as, and whose conversation it may continue.

The reviewer app relays every chat for the signed-in reviewer. Databricks Apps
forwards the reviewer app's SP id as the caller of an app-to-app call, so the
relay names the reviewer in the body: forwardedProps.user_email on /copilotkit,
user_context.user_email on /responses. The agent app is CAN_USE for every
workspace user, though, so anyone can call it directly with a body of their
choosing. These tests pin the rule that closes that:

  * the body names the user only when the caller is the reviewer app's SP;
  * any other caller runs as the person the Apps proxy forwarded, and a body
    email naming someone else is ignored;
  * a direct caller can't run a turn on a conversation another user owns (the
    reviewer app applies that check itself before it relays), and a failed
    owner lookup refuses the turn.

Memories, the review notepad and the audit rows are keyed on that email, so a
spoofed one would read and write another reviewer's.

Run from the repo root:  python3 -m pytest agent_app/tests/test_chat_identity.py
"""

from __future__ import annotations

import ast
import asyncio
import contextvars
import logging
import sys
import unittest
from pathlib import Path
from unittest import mock

_AGENT_APP_DIR = Path(__file__).resolve().parents[1]
if str(_AGENT_APP_DIR) not in sys.path:
    sys.path.insert(0, str(_AGENT_APP_DIR))

from ag_ui.core import RunAgentInput, RunErrorEvent  # noqa: E402
from ag_ui_langgraph import LangGraphAgent  # noqa: E402
from fastapi import HTTPException, Request  # noqa: E402

from services import thread_owner as T  # noqa: E402

REVIEWER_SP = "11111111-2222-3333-4444-555555555555"
ALICE = "alice@example.com"
MALLORY = "mallory@example.com"


class FakeDb:
    """execute_query answers the "another owner" query from `rows`."""

    def __init__(self, rows=(), fail=False):
        self.rows, self.fail, self.calls = list(rows), fail, []

    def execute_query(self, sql, params):
        self.calls.append((sql, params))
        if self.fail:
            raise RuntimeError("database unreachable")
        return self.rows


class ChatUserEmailTests(unittest.TestCase):
    def test_the_reviewer_app_names_the_user(self):
        self.assertEqual(
            T.chat_user_email(ALICE, True, None), (ALICE, T.FROM_REVIEWER_APP)
        )
        self.assertEqual(
            T.chat_user_email("not-an-email", True, None), (None, T.MISSING)
        )

    def test_a_direct_caller_runs_as_the_forwarded_person(self):
        self.assertEqual(
            T.chat_user_email(None, False, MALLORY), (MALLORY, T.FROM_HEADER)
        )
        self.assertEqual(
            T.chat_user_email(MALLORY.upper(), False, MALLORY), (MALLORY, T.FROM_HEADER)
        )

    def test_a_body_naming_someone_else_is_ignored_not_believed(self):
        self.assertEqual(
            T.chat_user_email(ALICE, False, MALLORY), (MALLORY, T.MISMATCH)
        )

    def test_no_forwarded_person_and_no_reviewer_app_trusts_no_body(self):
        self.assertEqual(
            T.chat_user_email(ALICE, False, None), (None, T.UNTRUSTED_BODY)
        )
        self.assertEqual(T.chat_user_email(None, False, None), (None, T.MISSING))

    def test_the_forwarded_person_is_read_from_any_identity_header(self):
        for name in (
            "x-forwarded-email",
            "x-forwarded-preferred-username",
            "x-forwarded-user",
        ):
            with self.subTest(header=name):
                self.assertEqual(T.forwarded_person_email({name: ALICE}), ALICE)
        self.assertIsNone(T.forwarded_person_email({"x-forwarded-email": REVIEWER_SP}))
        self.assertIsNone(T.forwarded_person_email({}))


class ThreadHasOtherOwnerTests(unittest.TestCase):
    def test_rows_of_another_owner(self):
        db = FakeDb(rows=[(1,)])
        self.assertIs(T.thread_has_other_owner(lambda: db, "t1", MALLORY), True)
        self.assertEqual(db.calls[0][1], ("t1", MALLORY))

    def test_no_such_rows(self):
        self.assertIs(T.thread_has_other_owner(lambda: FakeDb(), "t1", ALICE), False)

    def test_with_no_email_any_row_is_another_owner(self):
        db = FakeDb(rows=[(1,)])
        self.assertIs(T.thread_has_other_owner(lambda: db, "t1", None), True)
        self.assertEqual(db.calls[0][1], ("t1", ""))

    def test_a_failed_lookup_is_none(self):
        def no_db():
            raise RuntimeError("no Lakebase")

        with self.assertLogs(T.logger, level="ERROR"):
            self.assertIsNone(T.thread_has_other_owner(no_db, "t1", ALICE))
        with self.assertLogs(T.logger, level="ERROR"):
            self.assertIsNone(
                T.thread_has_other_owner(lambda: FakeDb(fail=True), "t1", ALICE)
            )


# ------------------------------------------------- main.py's handlers, as written
_MAIN_PY = _AGENT_APP_DIR / "main.py"
_TREE = ast.parse(_MAIN_PY.read_text())


class _Stop(Exception):
    """Raised by a stub once the handler has chosen its identity."""


def _compile(names, namespace):
    nodes = [
        node
        for node in _TREE.body
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
        and node.name in names
    ]
    assert {node.name for node in nodes} == set(names)
    for node in nodes:
        if isinstance(node, ast.AsyncFunctionDef):
            node.decorator_list = []
    exec(
        compile(ast.Module(body=nodes, type_ignores=[]), str(_MAIN_PY), "exec"),
        namespace,
    )  # noqa: S102
    return namespace


class _FakeGraph:
    nodes: dict = {}


def _agui_agent(caller_is_reviewer: bool, forwarded: str, db):
    seen = {}

    def set_authorized_user_email(email):
        seen["email"] = email

    ns = _compile(
        ("_extract_latest_user_text", "_TracedAGUIAgent"),
        {
            "LangGraphAgent": LangGraphAgent,
            "logger": logging.getLogger("test_chat_identity.main"),
            "_ROUTING_TURNS": {},
            "set_llm_session_id": lambda *_: None,
            "_agui_user_email": contextvars.ContextVar("u", default=forwarded),
            "_agui_caller_is_reviewer": contextvars.ContextVar(
                "r", default=caller_is_reviewer
            ),
            "get_db": lambda: db,
            "set_authorized_user_email": set_authorized_user_email,
            "set_active_document_id": lambda *_: None,
            "set_session_context": lambda **_: None,
        },
    )

    class Agent(ns["_TracedAGUIAgent"]):
        async def _resolve_routing(self, *args, **kwargs):
            raise _Stop

    return Agent(name="lakercm_agent", description="t", graph=_FakeGraph()), seen


def _run_input(thread_id="t-1", user_email=None):
    props = {"user_email": user_email} if user_email else {}
    return RunAgentInput(
        thread_id=thread_id,
        run_id="r-1",
        state={},
        messages=[{"id": "m1", "role": "user", "content": "Show my notes."}],
        tools=[],
        context=[],
        forwarded_props=props,
    )


def _drive(agent, run_input):
    async def go():
        events = []
        try:
            async for event in agent.run(run_input):
                events.append(event)
        except _Stop:
            events.append("stopped")
        return events

    return asyncio.run(go())


class AguiRunTests(unittest.TestCase):
    def test_the_reviewer_app_names_the_user_and_needs_no_lookup(self):
        db = FakeDb(rows=[(1,)])
        agent, seen = _agui_agent(True, "unknown", db)
        self.assertEqual(_drive(agent, _run_input(user_email=ALICE)), ["stopped"])
        self.assertEqual(seen["email"], ALICE)
        self.assertEqual(db.calls, [])

    def test_a_direct_caller_cannot_name_another_user(self):
        agent, seen = _agui_agent(False, MALLORY, FakeDb())
        with self.assertLogs("test_chat_identity.main", level="WARNING"):
            self.assertEqual(_drive(agent, _run_input(user_email=ALICE)), ["stopped"])
        self.assertEqual(seen["email"], MALLORY)

    def test_a_direct_caller_cannot_run_on_another_users_conversation(self):
        db = FakeDb(rows=[(1,)])
        agent, seen = _agui_agent(False, MALLORY, db)
        with self.assertLogs("test_chat_identity.main", level="WARNING"):
            events = _drive(agent, _run_input(thread_id="alices-thread"))
        self.assertEqual(len(events), 1)
        self.assertIsInstance(events[0], RunErrorEvent)
        self.assertEqual(events[0].code, "thread_not_found")
        self.assertEqual(db.calls[0][1], ("alices-thread", MALLORY))
        self.assertNotIn("email", seen)

    def test_a_failed_owner_lookup_refuses_the_turn(self):
        agent, seen = _agui_agent(False, MALLORY, FakeDb(fail=True))
        with self.assertLogs(level="WARNING"):
            events = _drive(agent, _run_input())
        self.assertIsInstance(events[0], RunErrorEvent)
        self.assertEqual(events[0].code, "owner_check_failed")
        self.assertNotIn("email", seen)

    def test_a_direct_caller_on_their_own_conversation_runs(self):
        agent, seen = _agui_agent(False, MALLORY, FakeDb())
        self.assertEqual(_drive(agent, _run_input()), ["stopped"])
        self.assertEqual(seen["email"], MALLORY)


class _FakeRequest:
    def __init__(self, body, headers):
        self._body, self.headers = body, headers

    async def json(self):
        return self._body


def _responses(db):
    seen = {}

    def get_user_for_email(email):
        seen["email"] = email
        raise _Stop

    ns = _compile(
        ("responses",),
        {
            "Request": Request,
            "HTTPException": HTTPException,
            "get_db": lambda: db,
            "get_user_for_email": get_user_for_email,
            "logger": logging.getLogger("test_chat_identity.main"),
        },
    )
    return ns["responses"], seen


class ResponsesTests(unittest.TestCase):
    def setUp(self):
        self._env = mock.patch.dict(
            "os.environ", {"REVIEWER_SP_CLIENT_ID": REVIEWER_SP}
        )
        self._env.start()
        self.addCleanup(self._env.stop)

    def _call(self, body, headers, db=None):
        handler, seen = _responses(db or FakeDb())
        try:
            asyncio.run(handler(_FakeRequest(body, headers)))
        except _Stop:
            pass
        return seen

    def _body(self, email=None, conversation_id=None):
        body = {"messages": [{"role": "user", "content": "Show my notes."}]}
        if email:
            body["user_context"] = {"user_email": email}
        if conversation_id:
            body["conversation_id"] = conversation_id
        return body

    def test_the_reviewer_app_names_the_user(self):
        db = FakeDb(rows=[(1,)])
        seen = self._call(
            self._body(ALICE, "t-1"), {"x-forwarded-email": REVIEWER_SP}, db
        )
        self.assertEqual(seen["email"], ALICE)
        self.assertEqual(db.calls, [])

    def test_a_direct_caller_cannot_name_another_user(self):
        with self.assertLogs("test_chat_identity.main", level="WARNING"):
            seen = self._call(self._body(ALICE), {"x-forwarded-email": MALLORY})
        self.assertEqual(seen["email"], MALLORY)

    def test_without_the_reviewer_sp_configured_no_body_is_believed(self):
        with mock.patch.dict("os.environ", {"REVIEWER_SP_CLIENT_ID": "PENDING"}):
            seen = self._call(self._body(ALICE), {"x-forwarded-email": REVIEWER_SP})
        self.assertEqual(seen["email"], "")

    def test_a_direct_caller_gets_404_on_another_users_conversation(self):
        handler, seen = _responses(FakeDb(rows=[(1,)]))
        with self.assertRaises(HTTPException) as cm:
            asyncio.run(
                handler(
                    _FakeRequest(
                        self._body(None, "alices-thread"),
                        {"x-forwarded-email": MALLORY},
                    )
                )
            )
        self.assertEqual(cm.exception.status_code, 404)
        self.assertNotIn("email", seen)

    def test_a_failed_owner_lookup_is_503(self):
        handler, _ = _responses(FakeDb(fail=True))
        with self.assertLogs(T.logger, level="ERROR"):
            with self.assertRaises(HTTPException) as cm:
                asyncio.run(
                    handler(
                        _FakeRequest(
                            self._body(None, "t-1"), {"x-forwarded-email": MALLORY}
                        )
                    )
                )
        self.assertEqual(cm.exception.status_code, 503)


if __name__ == "__main__":
    unittest.main()
