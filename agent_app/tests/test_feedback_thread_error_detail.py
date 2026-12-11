"""The agent's /feedback and DELETE /threads never return exception text.

POST /feedback answered a failed mlflow.log_feedback with
{"status": "error", "detail": "<ExceptionType>: <message>"} (CodeQL
py/stack-trace-exposure, the one result left in dev's full scan), and
DELETE /threads/{thread_id} raised a 500 whose detail was the exception's type
and first 300 characters. Both now log the exception with its traceback and
return fixed text, with the status code and the response shape unchanged.

The handlers run as written in main.py, over HTTP, without importing main
(which compiles graphs and mounts every endpoint at import), the same way
test_conversation_durability.py runs /health.

The feedback handler writes the assessment through
services.trace_feedback.post_feedback, not mlflow.log_feedback, so the
feedback tests patch that call.

The delete handler checks the thread's owner before it deletes, so the
delete tests call it the way the reviewer app does: the reviewer SP as the
forwarded identity, the owner in the JSON body, and a public.conversations
where that owner holds the thread (test_delete_thread_owner.py covers the
refusals).

Run from agent_app/:  python3 -m pytest tests/test_feedback_thread_error_detail.py
"""

from __future__ import annotations

import ast
import logging
import os
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

_AGENT_APP_DIR = Path(__file__).resolve().parents[1]
if str(_AGENT_APP_DIR) not in sys.path:
    sys.path.insert(0, str(_AGENT_APP_DIR))

from fastapi import FastAPI, HTTPException, Request  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

_MAIN_PY = _AGENT_APP_DIR / "main.py"
_LOGGER = "lakercm.agent"
# What a real failure's message can carry: a role, a host, an experiment path.
_EXC_TEXT = "permission denied for role lakercm-sp host=pg.internal /Users/x/exp"
_CONSTANTS = ("FEEDBACK_FAILED_DETAIL", "THREAD_DELETE_FAILED_DETAIL")
_HANDLERS = ("feedback", "delete_thread_endpoint")

THREAD = "thread-123"
OWNER = "alice@example.com"
TRACE = "tr-abc"
# What the Apps proxy forwards for the reviewer app's call: its SP client id.
REVIEWER_SP = "6f1c2a9e-0000-4000-8000-000000000001"


class _OwnerDB:
    """public.conversations holding one row, (THREAD, OWNER, TRACE), for the
    two queries in services/thread_owner.py and the one in trace_owner.py."""

    def __init__(self):
        self.queries: list[tuple] = []

    def execute_query(self, query, params=None, fetch=True):
        flat = " ".join(query.split())
        self.queries.append(params)
        if "WHERE trace_id = %s AND lower(user_email) = lower(%s)" in flat:
            hit = params[0] == TRACE and params[1].lower() == OWNER
            return [{"conversation_id": THREAD}] if hit else []
        if "AND user_email = %s" in flat:
            return [{"?column?": 1}] if params == (THREAD, OWNER) else []
        if "AND lower(user_email) <> lower(%s)" in flat:
            return []
        raise AssertionError(f"unexpected query: {flat}")


def _main_handlers(delete_checkpointer_thread, db=None) -> dict:
    """main.py's two handlers and their detail constants, compiled as written."""
    tree = ast.parse(_MAIN_PY.read_text())
    body = []
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(
            isinstance(t, ast.Name) and t.id in _CONSTANTS for t in node.targets
        ):
            body.append(node)
        elif isinstance(node, ast.AsyncFunctionDef) and node.name in _HANDLERS:
            node.decorator_list = []
            body.append(node)
    namespace = {
        "HTTPException": HTTPException,
        "Request": Request,
        "logger": logging.getLogger(_LOGGER),
        "delete_checkpointer_thread": delete_checkpointer_thread,
        # main.py's module-level get_db (services.lakehouse_db) opens a pool.
        "get_db": lambda: db,
    }
    module = ast.Module(body=body, type_ignores=[])
    exec(compile(module, str(_MAIN_PY), "exec"), namespace)  # noqa: S102
    return namespace


def _app(delete_checkpointer_thread=None, db=None) -> tuple[FastAPI, dict]:
    ns = _main_handlers(delete_checkpointer_thread or (lambda _tid: {"rows": 0}), db=db)
    app = FastAPI()
    app.post("/feedback")(ns["feedback"])
    app.delete("/threads/{thread_id}")(ns["delete_thread_endpoint"])
    return app, ns


def _raise(*_args, **_kwargs):
    raise RuntimeError(_EXC_TEXT)


class _Asserts(unittest.TestCase):
    def assert_clean(self, response, logs):
        for text in (_EXC_TEXT, "RuntimeError", "Traceback", "lakercm-sp"):
            self.assertNotIn(text, response.text)
        log_text = "\n".join(logs.output)
        self.assertIn(_EXC_TEXT, log_text)
        self.assertIn("Traceback", log_text)


def _owners_feedback(client, value=True):
    """The reviewer app's relay of OWNER's thumbs (the owner check passes)."""
    return client.post(
        "/feedback",
        headers={"x-forwarded-email": REVIEWER_SP},
        json={"trace_id": TRACE, "value": value, "user_email": OWNER},
    )


class TestFeedbackError(_Asserts):
    def setUp(self):
        env = patch.dict(os.environ, {"REVIEWER_SP_CLIENT_ID": REVIEWER_SP})
        env.start()
        self.addCleanup(env.stop)

    def test_a_failed_log_feedback_returns_fixed_text_at_200(self):
        app, ns = _app(db=_OwnerDB())
        with (
            patch("services.trace_feedback.post_feedback", side_effect=_raise),
            self.assertLogs(_LOGGER, level="ERROR") as logs,
            TestClient(app) as client,
        ):
            response = _owners_feedback(client)
        self.assertEqual(response.status_code, 200)
        self.assertEqual(
            response.json(),
            {"status": "error", "detail": ns["FEEDBACK_FAILED_DETAIL"]},
        )
        self.assertIsInstance(response.json()["detail"], str)
        self.assert_clean(response, logs)

    def test_the_success_path_is_unchanged(self):
        app, _ns = _app(db=_OwnerDB())
        with (
            patch("services.trace_feedback.post_feedback") as post_feedback,
            TestClient(app) as client,
        ):
            response = _owners_feedback(client, value=False)
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json(), {"status": "ok"})
        post_feedback.assert_called_once()
        path, _query, payload, _attempt = post_feedback.call_args.args
        self.assertTrue(path.endswith("/tr-abc/assessments"), path)
        assessment = payload["assessment"]
        self.assertEqual(assessment["trace_id"], "tr-abc")
        self.assertIs(assessment["feedback"]["value"], False)
        self.assertEqual(assessment["source"]["source_id"], OWNER)

    def test_the_missing_fields_message_is_the_routes_own(self):
        app, _ns = _app()
        with TestClient(app) as client:
            response = client.post("/feedback", json={"value": True})
        self.assertEqual(response.status_code, 200)
        self.assertEqual(
            response.json(),
            {"status": "error", "detail": "trace_id and value are required"},
        )


def _owners_delete(client, thread_id=THREAD):
    """The reviewer app's call for the thread's owner (the owner check)."""
    return client.request(
        "DELETE",
        f"/threads/{thread_id}",
        headers={"x-forwarded-email": REVIEWER_SP},
        json={"user_email": OWNER},
    )


class TestThreadDeleteError(_Asserts):
    def setUp(self):
        env = patch.dict(os.environ, {"REVIEWER_SP_CLIENT_ID": REVIEWER_SP})
        env.start()
        self.addCleanup(env.stop)

    def test_a_failed_delete_is_500_with_fixed_text(self):
        db = _OwnerDB()
        deletes = []

        def failing_delete(thread_id):
            deletes.append(thread_id)
            _raise()

        app, ns = _app(delete_checkpointer_thread=failing_delete, db=db)
        with (
            self.assertLogs(_LOGGER, level="ERROR") as logs,
            TestClient(app) as client,
        ):
            response = _owners_delete(client)
        self.assertEqual(response.status_code, 500)
        self.assertEqual(response.json(), {"detail": ns["THREAD_DELETE_FAILED_DETAIL"]})
        self.assert_clean(response, logs)
        # The owner check passed and the delete raised: the 500 is the delete's
        # except body, not the owner check's (a failed lookup is a 503).
        self.assertEqual(db.queries, [(THREAD, OWNER), (THREAD, OWNER)])
        self.assertEqual(deletes, [THREAD])

    def test_an_invalid_thread_id_is_still_400(self):
        app, _ns = _app()
        with TestClient(app) as client:
            response = client.delete("/threads/" + "x" * 65)
        self.assertEqual(response.status_code, 400)
        self.assertEqual(response.json(), {"detail": "invalid thread_id"})

    def test_the_success_path_is_unchanged(self):
        app, _ns = _app(
            delete_checkpointer_thread=lambda _tid: {"rows": 3}, db=_OwnerDB()
        )
        with TestClient(app) as client:
            response = _owners_delete(client)
        self.assertEqual(response.status_code, 200)
        self.assertEqual(
            response.json(),
            {
                "status": "ok",
                "checkpointer": {"rows": 3},
                "memory": "skipped",
                "thread_id": "thread-123",
            },
        )


class TestTheConstantsCarryNoExceptionText(unittest.TestCase):
    def test_both_constants_are_plain_strings_in_main(self):
        ns = _main_handlers(lambda _tid: None)
        for name in _CONSTANTS:
            with self.subTest(name=name):
                self.assertIsInstance(ns[name], str)
                self.assertIn("see the agent app logs", ns[name])


if __name__ == "__main__":
    unittest.main()
