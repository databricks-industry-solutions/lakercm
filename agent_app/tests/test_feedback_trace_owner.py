"""POST /feedback rates a trace only for its owner.

The reviewer app's /api/chat/feedback relays a thumbs only for a trace on one
of the caller's own rows in public.conversations. The agent app is open to every
workspace user, so its /feedback repeats the check (services/trace_owner.py):
the owner is the reviewer app's body email when the caller is its SP, else the
caller's own forwarded email, and the trace has to be on a row of that email's.
Not owned is a 404 with nothing written, a failed lookup a 503, and an owned
feedback is logged with the check's result in the assessment's metadata.

These tests run main.py's real handler (cut from its AST, as
test_delete_thread_owner.py does, because importing main compiles every graph)
against an in-memory public.conversations, with the assessment write patched.

Run from agent_app/:  python3 -m pytest tests/test_feedback_trace_owner.py
"""

from __future__ import annotations

import ast
import asyncio
import importlib
import logging
import os
import sys
import time
import unittest
from pathlib import Path
from unittest.mock import patch

_AGENT_APP_DIR = Path(__file__).resolve().parents[1]
if str(_AGENT_APP_DIR) not in sys.path:
    sys.path.insert(0, str(_AGENT_APP_DIR))

from fastapi import FastAPI, HTTPException, Request  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from tests._isolation import IsolatedModules  # noqa: E402

_MAIN_PY = _AGENT_APP_DIR / "main.py"
_LOGGER = "lakercm.agent"
ALICE = "alice@example.com"
BOB = "bob@example.com"
# What the Apps proxy forwards for an app-to-app call: the calling app's SP id.
REVIEWER_SP = "6f1c2a9e-0000-4000-8000-000000000001"
OTHER_SP = "0b7d3c11-0000-4000-8000-000000000002"
CONV = "conv-alice-1"
TRACE = "trace:/main.lakercm_dev.agent_traces/0123456789abcdef0123456789abcdef"
BOBS_TRACE = "tr-bob-0001"
# What a failed lookup's exception can carry; it must stay in the log.
_EXC_TEXT = "connection to pg.internal:5432 refused for role lakercm-sp"

_ISOLATION = IsolatedModules()
trace_owner = None
trace_feedback = None


def setUpModule():
    global trace_owner, trace_feedback
    _ISOLATION.start(
        fresh=(
            "services.thread_owner",
            "services.trace_owner",
            "services.trace_feedback",
        )
    )
    trace_owner = importlib.import_module("services.trace_owner")
    trace_feedback = importlib.import_module("services.trace_feedback")


def tearDownModule():
    _ISOLATION.stop()


class _DB:
    """public.conversations as (conversation_id, user_email, trace_id) rows,
    answering services/trace_owner.py's one query by its WHERE clause."""

    def __init__(self, rows=(), fail=False, delay_s=0.0):
        self.rows = list(rows)
        self.fail = fail
        self.delay_s = delay_s
        self.queries: list[tuple[str, tuple]] = []

    def execute_query(self, query, params=None, fetch=True):
        flat = " ".join(query.split())
        self.queries.append((flat, params))
        if self.delay_s:
            time.sleep(self.delay_s)
        if self.fail:
            raise RuntimeError(_EXC_TEXT)
        if "WHERE trace_id = %s AND lower(user_email) = lower(%s)" not in flat:
            raise AssertionError(f"unexpected query: {flat}")
        trace_id, email = params
        return [
            {"conversation_id": cid}
            for cid, owner, tid in self.rows
            if tid == trace_id and owner.lower() == email.lower()
        ][:1]


def _app(db) -> FastAPI:
    """main.py's POST /feedback, run as written, with its string constants."""
    tree = ast.parse(_MAIN_PY.read_text())
    body = []
    for node in tree.body:
        if isinstance(node, ast.AsyncFunctionDef) and node.name == "feedback":
            node.decorator_list = []
            body.append(node)
        elif (
            isinstance(node, ast.Assign)
            and isinstance(node.value, ast.Constant)
            and isinstance(node.value.value, str)
        ):
            body.append(node)
    namespace = {
        "HTTPException": HTTPException,
        "Request": Request,
        "logger": logging.getLogger(_LOGGER),
        # main.py's module-level get_db (services.lakehouse_db) opens a pool.
        "get_db": lambda: db,
    }
    exec(  # noqa: S102
        compile(ast.Module(body=body, type_ignores=[]), str(_MAIN_PY), "exec"),
        namespace,
    )
    app = FastAPI()
    app.post("/feedback")(namespace["feedback"])
    return app


def _rows():
    return [(CONV, ALICE, TRACE), ("conv-bob-1", BOB, BOBS_TRACE)]


def _assessment(payload: dict) -> dict:
    """The assessment in a CreateAssessment body: wrapped for a v3 trace id,
    the body itself for a UC one (trace_feedback.feedback_request)."""
    return payload.get("assessment", payload)


class _Case(unittest.TestCase):
    def setUp(self):
        env = patch.dict(os.environ, {"REVIEWER_SP_CLIENT_ID": REVIEWER_SP})
        env.start()
        self.addCleanup(env.stop)
        self.db = _DB(_rows())

    def post(self, body, header=REVIEWER_SP, headers=None, db=None):
        """POST /feedback; returns (response, the payloads written)."""
        if headers is None:
            headers = {"x-forwarded-email": header} if header else {}
        written = []

        def write(path, query, payload, attempt):
            written.append(payload)

        with (
            patch("services.trace_feedback.post_feedback", side_effect=write),
            TestClient(_app(db or self.db)) as client,
        ):
            return client.post("/feedback", json=body, headers=headers), written

    def assert_refused(self, response, written, status=404):
        self.assertEqual(response.status_code, status)
        detail = (
            trace_owner.NOT_FOUND_DETAIL
            if status == 404
            else trace_owner.LOOKUP_FAILED_DETAIL
        )
        self.assertEqual(response.json(), {"detail": detail})
        self.assertEqual(written, [], "nothing is written on a refusal")


class TestOwnedFeedbackRecords(_Case):
    def test_the_owner_named_by_the_reviewer_app_records_with_the_checks_metadata(
        self,
    ):
        resp, written = self.post(
            {"trace_id": TRACE, "value": True, "user_email": ALICE}
        )
        self.assertEqual(resp.status_code, 200)
        self.assertEqual(resp.json(), {"status": "ok"})
        self.assertEqual(len(written), 1)
        assessment = _assessment(written[0])
        self.assertEqual(assessment["source"]["source_id"], ALICE)
        self.assertEqual(assessment["source"]["source_type"], "HUMAN")
        self.assertEqual(
            assessment["metadata"],
            {
                "trace_owner_check": "owned",
                "owner_email_source": "reviewer_app",
                "conversation_id": CONV,
            },
        )
        self.assertEqual(len(self.db.queries), 1)
        self.assertEqual(self.db.queries[0][1], (TRACE, ALICE))

    def test_the_owners_email_in_another_casing_still_records(self):
        resp, written = self.post(
            {"trace_id": TRACE, "value": False, "user_email": "Alice@Example.COM"}
        )
        self.assertEqual(resp.json(), {"status": "ok"})
        self.assertEqual(len(written), 1)

    def test_a_person_calling_directly_rates_their_own_trace(self):
        resp, written = self.post({"trace_id": TRACE, "value": True}, header=ALICE)
        self.assertEqual(resp.json(), {"status": "ok"})
        assessment = _assessment(written[0])
        self.assertEqual(assessment["source"]["source_id"], ALICE)
        self.assertEqual(assessment["metadata"]["owner_email_source"], "header")
        self.assertEqual(assessment["metadata"]["conversation_id"], CONV)

    def test_a_128_character_trace_id_is_checked_and_records(self):
        long_trace = "t" * trace_owner.MAX_TRACE_ID_LEN
        db = _DB([(CONV, ALICE, long_trace)])
        resp, written = self.post(
            {"trace_id": long_trace, "value": True, "user_email": ALICE}, db=db
        )
        self.assertEqual(resp.json(), {"status": "ok"})
        self.assertEqual(len(written), 1)


class TestNotOwnedIs404(_Case):
    def test_someone_elses_trace_and_an_unknown_one_get_the_same_404(self):
        answers = []
        for trace_id in (BOBS_TRACE, "tr-nobody-has-this"):
            with self.subTest(trace_id=trace_id):
                with self.assertLogs(_LOGGER, "WARNING"):
                    resp, written = self.post(
                        {"trace_id": trace_id, "value": True, "user_email": ALICE}
                    )
                self.assert_refused(resp, written)
                answers.append((resp.status_code, resp.content))
        self.assertEqual(answers[0], answers[1], "identical answers")
        # One query each, the same one: unknown and foreign take the same path.
        self.assertEqual(
            [params for _q, params in self.db.queries],
            [(BOBS_TRACE, ALICE), ("tr-nobody-has-this", ALICE)],
        )

    def test_a_person_naming_someone_else_is_404_without_a_query(self):
        resp, written = self.post(
            {"trace_id": BOBS_TRACE, "value": True, "user_email": BOB}, header=ALICE
        )
        self.assert_refused(resp, written)
        self.assertEqual(self.db.queries, [])

    def test_a_person_on_someone_elses_trace_is_404(self):
        resp, written = self.post({"trace_id": BOBS_TRACE, "value": True}, header=ALICE)
        self.assert_refused(resp, written)

    def test_another_app_or_no_identity_is_404_without_a_query(self):
        for name, header in (("another app's SP", OTHER_SP), ("no identity", None)):
            with self.subTest(caller=name):
                self.db.queries.clear()
                resp, written = self.post(
                    {"trace_id": TRACE, "value": True, "user_email": ALICE},
                    header=header,
                )
                self.assert_refused(resp, written)
                self.assertEqual(self.db.queries, [])

    def test_the_reviewer_app_naming_no_one_is_404(self):
        resp, written = self.post({"trace_id": TRACE, "value": True})
        self.assert_refused(resp, written)
        self.assertEqual(self.db.queries, [])

    def test_with_no_reviewer_sp_configured_its_body_is_not_believed(self):
        for value in ("", "PENDING"):
            with self.subTest(REVIEWER_SP_CLIENT_ID=value):
                with patch.dict(os.environ, {"REVIEWER_SP_CLIENT_ID": value}):
                    resp, written = self.post(
                        {"trace_id": TRACE, "value": True, "user_email": ALICE}
                    )
                self.assert_refused(resp, written)

    def test_a_trace_id_that_could_never_be_stored_is_404_without_a_query(self):
        for trace_id in (123, ["tr-1"], {"id": "tr-1"}, "t" * 129, True):
            with self.subTest(trace_id=repr(trace_id)[:20]):
                self.db.queries.clear()
                resp, written = self.post(
                    {"trace_id": trace_id, "value": True, "user_email": ALICE}
                )
                self.assert_refused(resp, written)
                self.assertEqual(self.db.queries, [])

    def test_missing_fields_keep_their_own_answer_and_make_no_query(self):
        resp, written = self.post({"value": True, "user_email": ALICE})
        self.assertEqual(resp.status_code, 200)
        self.assertEqual(
            resp.json(),
            {"status": "error", "detail": "trace_id and value are required"},
        )
        self.assertEqual(self.db.queries, [])
        self.assertEqual(written, [])


class TestTheCheckComesBeforeTheNoOpShortcut(_Case):
    """The answer for any trace id depends on its owner first."""

    NO_OP = "MLFLOW_NO_OP_SPAN_TRACE_ID"

    def test_an_unowned_no_op_id_is_404(self):
        resp, written = self.post(
            {"trace_id": self.NO_OP, "value": True, "user_email": ALICE}
        )
        self.assert_refused(resp, written)
        self.assertEqual(len(self.db.queries), 1)

    def test_an_owned_no_op_id_is_ok_and_writes_nothing(self):
        db = _DB([(CONV, ALICE, self.NO_OP)])
        resp, written = self.post(
            {"trace_id": self.NO_OP, "value": True, "user_email": ALICE}, db=db
        )
        self.assertEqual(resp.json(), {"status": "ok"})
        self.assertEqual(written, [])


class TestALookupThatFailsIs503(_Case):
    def test_a_lookup_error_is_503_with_fixed_text(self):
        with self.assertLogs(_LOGGER, "WARNING") as main_logs:
            with self.assertLogs("services.trace_owner", "ERROR") as owner_logs:
                resp, written = self.post(
                    {"trace_id": TRACE, "value": True, "user_email": ALICE},
                    db=_DB(_rows(), fail=True),
                )
        self.assert_refused(resp, written, status=503)
        for text in (_EXC_TEXT, "RuntimeError", "Traceback", "pg.internal"):
            self.assertNotIn(text, resp.text)
        self.assertIn(_EXC_TEXT, "\n".join(owner_logs.output))
        self.assertIn("lookup_failed", "\n".join(main_logs.output))

    def test_a_lookup_slower_than_its_bound_is_503_by_the_bound(self):
        slow = _DB(_rows(), delay_s=1.0)
        with patch.object(trace_owner, "LOOKUP_TIMEOUT_S", 0.1):
            began = time.monotonic()
            with self.assertLogs("services.trace_owner", "WARNING"):
                resp, written = self.post(
                    {"trace_id": TRACE, "value": True, "user_email": ALICE}, db=slow
                )
            took = time.monotonic() - began
        self.assert_refused(resp, written, status=503)
        # TestClient joins the worker thread on exit, so allow for its sleep.
        self.assertLess(took, 1.0 + 0.5)

    def test_get_db_failing_is_a_lookup_failure_too(self):
        class _NoPool:
            def execute_query(self, *a, **kw):
                raise RuntimeError(_EXC_TEXT)

        with self.assertLogs("services.trace_owner", "ERROR"):
            resp, written = self.post(
                {"trace_id": TRACE, "value": True, "user_email": ALICE}, db=_NoPool()
            )
        self.assert_refused(resp, written, status=503)


class TestCheckDirectly(unittest.TestCase):
    """services/trace_owner.check, the bound and the metadata."""

    def setUp(self):
        env = patch.dict(os.environ, {"REVIEWER_SP_CLIENT_ID": REVIEWER_SP})
        env.start()
        self.addCleanup(env.stop)

    def run_check(self, db, body, time_left_s=10.0, header=REVIEWER_SP):
        return asyncio.run(
            trace_owner.check(
                lambda: db,
                {"x-forwarded-email": header},
                body,
                body.get("trace_id"),
                time_left_s=time_left_s,
            )
        )

    def test_the_lookup_gets_no_more_than_the_requests_time_left(self):
        db = _DB(_rows(), delay_s=0.5)
        began = time.monotonic()
        with self.assertLogs("services.trace_owner", "WARNING"):
            owner = self.run_check(
                db, {"trace_id": TRACE, "user_email": ALICE}, time_left_s=0.05
            )
        self.assertEqual(owner.status, trace_owner.LOOKUP_FAILED)
        self.assertFalse(owner.owned)
        self.assertLess(time.monotonic() - began, 0.5 + 0.3)

    def test_the_lookup_runs_off_the_event_loop_thread(self):
        threads = []

        class _Recording(_DB):
            def execute_query(self, query, params=None, fetch=True):
                import threading

                threads.append(threading.current_thread())
                return super().execute_query(query, params, fetch)

        owner = self.run_check(
            _Recording(_rows()), {"trace_id": TRACE, "user_email": ALICE}
        )
        self.assertTrue(owner.owned)
        import threading

        self.assertEqual(len(threads), 1)
        self.assertIsNot(threads[0], threading.main_thread())

    def test_metadata_values_are_strings(self):
        owner = self.run_check(_DB(_rows()), {"trace_id": TRACE, "user_email": ALICE})
        meta = owner.metadata()
        self.assertEqual(
            set(meta), {"trace_owner_check", "owner_email_source", "conversation_id"}
        )
        for key, value in meta.items():
            with self.subTest(key=key):
                self.assertIsInstance(value, str)

    def test_the_query_is_one_indexed_read_by_trace_and_email(self):
        db = _DB(_rows())
        self.run_check(db, {"trace_id": TRACE, "user_email": ALICE})
        ((flat, params),) = db.queries
        self.assertIn("FROM public.conversations", flat)
        self.assertIn("WHERE trace_id = %s AND lower(user_email) = lower(%s)", flat)
        self.assertIn("LIMIT 1", flat)
        self.assertEqual(params, (TRACE, ALICE))


class TestTheMetadataReachesTheAssessment(unittest.TestCase):
    """feedback_request's metadata kwarg lands in the CreateAssessment body on
    both paths (the store-side fidelity test is in test_feedback_trace_wait)."""

    def test_v3_and_uc_trace_ids(self):
        meta = {
            "trace_owner_check": "owned",
            "owner_email_source": "reviewer_app",
            "conversation_id": CONV,
        }
        for trace_id in ("tr-5f1c0de", TRACE):
            with self.subTest(trace_id=trace_id):
                _path, _query, body = trace_feedback.feedback_request(
                    trace_id,
                    name="user_satisfaction",
                    value=True,
                    rationale=None,
                    source_id=ALICE,
                    metadata=meta,
                )
                self.assertEqual(_assessment(body)["metadata"], meta)

    def test_no_metadata_sends_none(self):
        _path, _query, body = trace_feedback.feedback_request(
            "tr-5f1c0de",
            name="user_satisfaction",
            value=True,
            rationale=None,
            source_id=ALICE,
        )
        self.assertNotIn("metadata", body["assessment"])


if __name__ == "__main__":
    unittest.main()
