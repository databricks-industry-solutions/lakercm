"""A thumbs-up right after a turn records, instead of failing NOT_FOUND.

The client gets a turn's trace id before MLflow has exported the trace, so the
agent's POST /feedback could call mlflow.log_feedback on a trace the backend
doesn't have yet, and the user's feedback was lost. /feedback now retries the
write on trace-not-found only, for about 10 s, and past that answers with a
retryable 503 that carries no exception text.

The helper (services/trace_feedback.py) runs on a fake clock. The handler runs
as written in main.py, over HTTP, cut from main.py's AST (importing main
compiles every graph), the same way test_feedback_thread_error_detail.py and
test_delete_thread_owner.py run theirs.

Run from agent_app/:  python3 -m pytest tests/test_feedback_trace_wait.py
"""

from __future__ import annotations

import ast
import asyncio
import json
import importlib
import logging
import sys
import threading
import time
import unittest
from pathlib import Path
from unittest.mock import patch

_AGENT_APP_DIR = Path(__file__).resolve().parents[1]
if str(_AGENT_APP_DIR) not in sys.path:
    sys.path.insert(0, str(_AGENT_APP_DIR))

from fastapi import FastAPI, HTTPException, Request  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402
from mlflow.exceptions import MlflowException, RestException  # noqa: E402
from mlflow.protos.databricks_pb2 import (  # noqa: E402
    ENDPOINT_NOT_FOUND,
    INVALID_PARAMETER_VALUE,
)

_MAIN_PY = _AGENT_APP_DIR / "main.py"
_LOGGER = "lakercm.agent"
TRACE_ID = "tr-5f1c0de"
ALICE = "alice@example.com"
# What a real answer's message can carry: a host and a workspace path.
_SECRET = "host=adb-123.internal /Users/someone/experiment"


def _tf():
    """The helper module, looked up at test time (other modules swap sys.modules)."""
    return importlib.import_module("services.trace_feedback")


def _not_found(code: str = "NOT_FOUND") -> RestException:
    """The error the backend gives for a trace it doesn't have (yet)."""
    return RestException(
        {
            "error_code": code,
            "message": f"Trace with ID {TRACE_ID} not found. {_SECRET}",
        }
    )


class _FakeTime:
    """A monotonic clock that moves only when the code sleeps or a call takes time."""

    def __init__(self, call_s: float = 0.0):
        self.now = 100.0
        self.call_s = call_s
        self.sleeps: list[float] = []
        self.call_starts: list[float] = []
        self._lock = threading.Lock()

    def clock(self) -> float:
        with self._lock:
            return self.now

    async def sleep(self, seconds: float) -> None:
        with self._lock:
            self.sleeps.append(seconds)
            self.now += seconds

    def call(self) -> None:
        with self._lock:
            self.call_starts.append(self.now - 100.0)
            self.now += self.call_s


class _Backend:
    """A trace store that answers each write from a script of outcomes.

    Each entry is an exception to raise, or None for a write that records. The
    last entry repeats once the script runs out. `found_at`, when set, makes
    every call that starts at or after that many seconds record. A call that
    takes longer than the budget it's given is cut off at the budget with
    FeedbackTimeout, the way post_feedback's HTTP timeout cuts it off.
    """

    def __init__(self, script, fake_time: _FakeTime | None = None, found_at=None):
        self.script = list(script)
        self.fake_time = fake_time
        self.found_at = found_at
        self.calls = 0
        self.recorded = 0
        self.budgets: list[float] = []
        self.threads: list[threading.Thread] = []

    def write(self, attempt, *_args, **_kwargs):
        # The time this call has: what's left of the request's one deadline.
        budget_s = attempt.deadline - _tf()._clock()
        self.threads.append(threading.current_thread())
        self.budgets.append(budget_s)
        outcome = self.script[min(self.calls, len(self.script) - 1)]
        self.calls += 1
        if self.fake_time is not None:
            started = self.fake_time.now - 100.0
            if self.found_at is not None and started >= self.found_at:
                outcome = None
            if self.fake_time.call_s > budget_s:
                self.fake_time.now += budget_s
                self.fake_time.call_starts.append(started)
                raise _tf().FeedbackTimeout("cut off")
            self.fake_time.call()
        if outcome is not None:
            raise outcome
        self.recorded += 1


class _Patched(unittest.TestCase):
    def setUp(self):
        self.tf = _tf()
        self.time = _FakeTime()

    def fake_clock(self, fake_time: _FakeTime | None = None):
        fake_time = fake_time or self.time
        clock = patch.object(self.tf, "_clock", fake_time.clock)
        sleep = patch.object(self.tf, "_sleep", fake_time.sleep)
        clock.start()
        sleep.start()
        self.addCleanup(clock.stop)
        self.addCleanup(sleep.stop)


class RecordWhenExportedTests(_Patched):
    def run_helper(self, backend: _Backend):
        return asyncio.run(self.tf.record_when_exported(backend.write, TRACE_ID))

    def test_not_found_twice_then_found_records_once(self):
        self.fake_clock()
        backend = _Backend([_not_found(), _not_found(), None])
        outcome = self.run_helper(backend)
        self.assertTrue(outcome.recorded)
        self.assertEqual(outcome.attempts, 3)
        self.assertEqual(backend.calls, 3)
        self.assertEqual(backend.recorded, 1)
        self.assertEqual(self.time.sleeps, [0.5, 1.0])
        self.assertAlmostEqual(outcome.waited_s, 1.5)

    def test_resource_does_not_exist_is_retried_like_not_found(self):
        self.fake_clock()
        backend = _Backend([_not_found("RESOURCE_DOES_NOT_EXIST"), None])
        outcome = self.run_helper(backend)
        self.assertTrue(outcome.recorded)
        self.assertEqual((backend.calls, backend.recorded), (2, 1))

    def test_a_trace_that_never_appears_gives_up_at_the_bound_and_records_nothing(self):
        self.fake_clock()
        backend = _Backend([_not_found()])
        with self.assertLogs(_LOGGER, level="WARNING") as logs:
            outcome = self.run_helper(backend)
        self.assertFalse(outcome.recorded)
        self.assertEqual(backend.recorded, 0)
        self.assertEqual(outcome.attempts, 1 + len(self.tf.RETRY_DELAYS_S))
        self.assertEqual(backend.calls, outcome.attempts)
        self.assertLessEqual(sum(self.time.sleeps), self.tf.WAIT_S)
        self.assertLessEqual(outcome.waited_s, self.tf.WAIT_S)
        self.assertGreaterEqual(outcome.waited_s, self.tf.WAIT_S - 0.5)
        line = "\n".join(logs.output)
        self.assertIn(TRACE_ID, line)
        self.assertIn(f"{outcome.attempts} attempt(s)", line)

    def test_slow_calls_are_cut_off_at_the_bound(self):
        slow = _FakeTime(call_s=2.0)
        self.fake_clock(slow)
        backend = _Backend([_not_found()], fake_time=slow)
        with self.assertLogs(_LOGGER, level="WARNING") as logs:
            outcome = asyncio.run(self.tf.record_when_exported(backend.write, TRACE_ID))
        self.assertFalse(outcome.recorded)
        self.assertTrue(outcome.timed_out)
        # Calls start at 0, 2.5, 5.5 and 9.5 s: the last sleep is cut from 2 s
        # to 2 s (it fits), and the last call gets the 0.5 s that's left.
        self.assertEqual(slow.call_starts, [0.0, 2.5, 5.5, 9.5])
        self.assertEqual(backend.budgets, [10.0, 7.5, 4.5, 0.5])
        self.assertEqual(outcome.waited_s, self.tf.WAIT_S)
        self.assertIn("no answer in time", "\n".join(logs.output))

    def test_two_eight_second_not_found_calls_stay_inside_the_bound(self):
        # Two 8 s NOT_FOUND calls took 16.5 s in an earlier version.
        slow = _FakeTime(call_s=8.0)
        self.fake_clock(slow)
        backend = _Backend([_not_found()], fake_time=slow)
        with self.assertLogs(_LOGGER, level="WARNING"):
            outcome = asyncio.run(self.tf.record_when_exported(backend.write, TRACE_ID))
        self.assertTrue(outcome.timed_out)
        self.assertEqual(slow.call_starts, [0.0, 8.5])
        self.assertEqual(backend.budgets, [10.0, 1.5])
        self.assertLessEqual(outcome.waited_s, self.tf.WAIT_S)

    def test_a_trace_that_lands_at_eight_seconds_records_with_200ms_calls(self):
        # In an earlier version the fixed sleeps gave up at 7.5 s.
        timed = _FakeTime(call_s=0.2)
        self.fake_clock(timed)
        backend = _Backend([_not_found()], fake_time=timed, found_at=8.0)
        with self.assertLogs(_LOGGER, level="INFO"):
            outcome = asyncio.run(self.tf.record_when_exported(backend.write, TRACE_ID))
        self.assertTrue(outcome.recorded)
        self.assertEqual(backend.recorded, 1)
        # The last backoff is cut from 3.5 s to 2.0 s so the call starts at 9.5.
        self.assertAlmostEqual(timed.call_starts[-1], 9.5)
        self.assertLessEqual(outcome.waited_s, self.tf.WAIT_S)

    def test_every_call_ends_by_the_bound_whatever_the_latency(self):
        for call_s in (0.0, 0.05, 0.2, 0.7, 1.0, 3.0, 4.9, 8.0, 12.0, 30.0):
            for found_at in (None, 0.1, 5.0, 9.0, 9.9):
                with self.subTest(call_s=call_s, found_at=found_at):
                    fake = _FakeTime(call_s=call_s)
                    self.fake_clock(fake)
                    backend = _Backend([_not_found()], fake, found_at=found_at)
                    with self.assertLogs(_LOGGER, level="INFO"):
                        logging.getLogger(_LOGGER).info("subtest")
                        outcome = asyncio.run(
                            self.tf.record_when_exported(backend.write, TRACE_ID)
                        )
                    self.assertLessEqual(fake.now - 100.0, self.tf.WAIT_S + 1e-9)
                    self.assertLessEqual(outcome.waited_s, self.tf.WAIT_S + 1e-9)
                    self.assertLessEqual(outcome.attempts, 6)
                    for start, budget in zip(fake.call_starts, backend.budgets):
                        self.assertLessEqual(start + budget, self.tf.WAIT_S + 1e-9)

    def test_any_other_error_is_raised_on_the_first_call(self):
        cases = {
            "permission denied": RestException(
                {"error_code": "PERMISSION_DENIED", "message": "no"}
            ),
            "bad parameter": MlflowException("bad", error_code=INVALID_PARAMETER_VALUE),
            # A 404 whose body isn't JSON: a wrong URL, not a missing trace.
            "non-JSON 404": MlflowException(
                "failed with error code 404 != 200", error_code=ENDPOINT_NOT_FOUND
            ),
            "HTTP-code 404": RestException({"error_code": "404", "message": "x"}),
            "server error": RestException(
                {"error_code": "INTERNAL_ERROR", "message": "x"}
            ),
            "not MLflow": RuntimeError("NOT_FOUND"),
        }
        for name, exc in cases.items():
            with self.subTest(name):
                fake = _FakeTime()
                self.fake_clock(fake)
                backend = _Backend([exc])
                with self.assertRaises(type(exc)) as raised:
                    asyncio.run(self.tf.record_when_exported(backend.write, TRACE_ID))
                self.assertIs(raised.exception, exc)
                self.assertEqual(backend.calls, 1)
                self.assertEqual(fake.sleeps, [])

    def test_a_first_try_success_waits_for_nothing_and_logs_nothing(self):
        self.fake_clock()
        backend = _Backend([None])
        with self.assertNoLogs(_LOGGER, level="INFO"):
            outcome = self.run_helper(backend)
        self.assertEqual((outcome.recorded, outcome.attempts), (True, 1))
        self.assertEqual(self.time.sleeps, [])

    def test_a_late_success_logs_the_attempt_count(self):
        self.fake_clock()
        with self.assertLogs(_LOGGER, level="INFO") as logs:
            self.run_helper(_Backend([_not_found(), None]))
        self.assertIn("at attempt 2", "\n".join(logs.output))

    def test_the_write_runs_off_the_event_loop_thread(self):
        self.fake_clock()
        backend = _Backend([_not_found(), None])
        loop_threads = []

        async def run():
            loop_threads.append(threading.current_thread())
            return await self.tf.record_when_exported(backend.write, TRACE_ID)

        asyncio.run(run())
        self.assertEqual(len(backend.threads), 2)
        for thread in backend.threads:
            self.assertIsNot(thread, loop_threads[0])

    def test_with_real_sleeps_it_returns_by_the_bound(self):
        backend = _Backend([_not_found()])
        with (
            patch.object(self.tf, "WAIT_S", 0.3),
            patch.object(self.tf, "MIN_ATTEMPT_S", 0.05),
            patch.object(self.tf, "RETRY_DELAYS_S", (0.1,) * 50),
            self.assertLogs(_LOGGER, level="WARNING"),
        ):
            began = time.monotonic()
            outcome = asyncio.run(self.tf.record_when_exported(backend.write, TRACE_ID))
            took = time.monotonic() - began
        self.assertFalse(outcome.recorded)
        self.assertLess(took, 2.0)
        self.assertLessEqual(backend.calls, 4)


# The reviewer app's SP, as the Apps proxy forwards it. The handler's owner
# check believes the body's user_email only from it.
REVIEWER_SP = "6f1c2a9e-0000-4000-8000-000000000001"
NO_OP_TRACE_ID = "MLFLOW_NO_OP_SPAN_TRACE_ID"


class _OwnerDB:
    """public.conversations where ALICE owns TRACE_ID (and the no-op id), for
    the owner check, which these tests pass through."""

    OWNED = {(TRACE_ID, ALICE), (NO_OP_TRACE_ID, ALICE)}

    def execute_query(self, query, params=None, fetch=True):
        trace_id, email = params
        hit = (trace_id, email.lower()) in self.OWNED
        return [{"conversation_id": "conv-1"}] if hit else []


def _reviewer_sp_env(case: unittest.TestCase) -> None:
    env = patch.dict("os.environ", {"REVIEWER_SP_CLIENT_ID": REVIEWER_SP})
    env.start()
    case.addCleanup(env.stop)


def _feedback_handler():
    """main.py's POST /feedback handler, compiled as written.

    Module-level string constants come along (FEEDBACK_FAILED_DETAIL is
    one the handler's except block names). get_db answers the owner check with
    _OwnerDB.
    """
    tree = ast.parse(_MAIN_PY.read_text())
    body = []
    handlers = 0
    for node in tree.body:
        if isinstance(node, ast.AsyncFunctionDef) and node.name == "feedback":
            node.decorator_list = []
            body.append(node)
            handlers += 1
        elif (
            isinstance(node, ast.Assign)
            and isinstance(node.value, ast.Constant)
            and isinstance(node.value.value, str)
        ):
            body.append(node)
    assert handlers == 1, "main.py has no async def feedback"
    namespace = {
        "HTTPException": HTTPException,
        "Request": Request,
        "logger": logging.getLogger(_LOGGER),
        "get_db": _OwnerDB,
    }
    exec(  # noqa: S102
        compile(ast.Module(body=body, type_ignores=[]), str(_MAIN_PY), "exec"),
        namespace,
    )
    app = FastAPI()
    app.post("/feedback")(namespace["feedback"])
    return app


class FeedbackEndpointTests(_Patched):
    def setUp(self):
        super().setUp()
        _reviewer_sp_env(self)

    def post(self, backend: _Backend, body=None):
        body = body or {"trace_id": TRACE_ID, "value": True, "user_email": ALICE}

        def transport(path, query, payload, attempt):
            return backend.write(attempt)

        with patch.object(self.tf, "post_feedback", side_effect=transport) as post:
            response = TestClient(_feedback_handler()).post(
                "/feedback", json=body, headers={"x-forwarded-email": REVIEWER_SP}
            )
        return response, post

    def test_a_thumbs_up_before_the_export_records_once_when_the_trace_lands(self):
        self.fake_clock()
        backend = _Backend([_not_found(), _not_found(), None])
        response, post = self.post(backend)
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json(), {"status": "ok"})
        self.assertEqual(backend.recorded, 1)
        self.assertEqual(post.call_count, 3)
        path, query, payload, _ = post.call_args_list[0].args
        for call in post.call_args_list:
            self.assertEqual(call.args[:3], (path, query, payload))
        self.assertEqual(path, f"/api/3.0/mlflow/traces/{TRACE_ID}/assessments")
        self.assertEqual(query, {})
        assessment = payload["assessment"]
        self.assertEqual(assessment["trace_id"], TRACE_ID)
        self.assertEqual(assessment["assessment_name"], "user_satisfaction")
        self.assertIs(assessment["feedback"]["value"], True)
        self.assertEqual(assessment["source"]["source_id"], ALICE)
        self.assertEqual(assessment["source"]["source_type"], "HUMAN")
        # Each call's timeout is the budget that was left when it started.
        self.assertEqual(backend.budgets, [10.0, 9.5, 8.5])
        self.assertEqual(self.time.sleeps, [0.5, 1.0])

    def test_a_call_that_times_out_gets_the_unconfirmed_503(self):
        slow = _FakeTime(call_s=11.0)
        self.fake_clock(slow)
        backend = _Backend([None], fake_time=slow)
        with self.assertLogs(_LOGGER, level="WARNING"):
            response, post = self.post(backend)
        self.assertEqual(response.status_code, 503)
        self.assertEqual(response.headers["retry-after"], str(self.tf.RETRY_AFTER_S))
        self.assertEqual(
            response.json(),
            {
                "status": "error",
                "detail": self.tf.FEEDBACK_UNCONFIRMED_DETAIL,
                "retryable": True,
            },
        )
        # A timeout isn't retried: the write may still land on the server.
        self.assertEqual(post.call_count, 1)

    def test_a_no_op_trace_id_writes_nothing(self):
        self.fake_clock()
        backend = _Backend([None])
        response, post = self.post(
            backend,
            body={"trace_id": NO_OP_TRACE_ID, "value": True, "user_email": ALICE},
        )
        self.assertEqual(response.json(), {"status": "ok"})
        post.assert_not_called()

    def test_a_trace_that_never_appears_gets_a_retryable_503_with_no_exception_text(
        self,
    ):
        self.fake_clock()
        backend = _Backend([_not_found()])
        with self.assertLogs(_LOGGER, level="WARNING") as logs:
            response, log_feedback = self.post(backend)
        self.assertEqual(response.status_code, 503)
        self.assertEqual(response.headers["retry-after"], str(self.tf.RETRY_AFTER_S))
        self.assertEqual(
            response.json(),
            {
                "status": "error",
                "detail": self.tf.TRACE_PENDING_DETAIL,
                "retryable": True,
            },
        )
        for text in (
            _SECRET,
            "NOT_FOUND",
            "RestException",
            "MlflowException",
            "Traceback",
            "not found",
        ):
            self.assertNotIn(text, response.text)
        self.assertEqual(backend.recorded, 0)
        self.assertEqual(log_feedback.call_count, 1 + len(self.tf.RETRY_DELAYS_S))
        self.assertLessEqual(sum(self.time.sleeps), self.tf.WAIT_S)
        self.assertIn(TRACE_ID, "\n".join(logs.output))

    def test_any_other_error_is_answered_after_one_call(self):
        self.fake_clock()
        backend = _Backend(
            [RestException({"error_code": "PERMISSION_DENIED", "message": "no"})]
        )
        response, log_feedback = self.post(backend)
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["status"], "error")
        self.assertNotIn("retryable", response.json())
        self.assertEqual(log_feedback.call_count, 1)
        self.assertEqual(self.time.sleeps, [])

    def test_a_trace_that_is_there_records_on_the_first_call(self):
        self.fake_clock()
        backend = _Backend([None])
        response, log_feedback = self.post(backend)
        self.assertEqual(response.json(), {"status": "ok"})
        self.assertEqual(log_feedback.call_count, 1)
        self.assertEqual(self.time.sleeps, [])

    def test_a_request_without_a_trace_id_is_still_refused_without_a_write(self):
        self.fake_clock()
        backend = _Backend([None])
        response, log_feedback = self.post(backend, body={"value": True})
        self.assertEqual(
            response.json(),
            {"status": "error", "detail": "trace_id and value are required"},
        )
        log_feedback.assert_not_called()


class _Cfg:
    """The SDK config post_feedback authenticates with, pointed at a test host."""

    def __init__(self, host: str, auth_s: float = 0.0):
        self.host = host
        self.auth_s = auth_s

    def authenticate(self):
        if self.auth_s:
            time.sleep(self.auth_s)
        return {"Authorization": "Bearer test"}


class _Server:
    """A real HTTP server on loopback whose answer the test scripts.

    mode "answer": status + body at once; "trickle": the headers, then the body
    one byte every `gap_s`; "silent": accept and never answer; "late": each
    answer after `gap_s`, a JSON NOT_FOUND until `found_after_s` after the
    first request, then status + body. Every request it gets is recorded
    (method, path, headers, body), and in `answered` its status.
    """

    def __init__(
        self, mode="answer", status=200, body=b"{}", gap_s=0.1, found_after_s=None
    ):
        import http.server

        server = self
        self.requests: list[tuple] = []
        self.answered: list[int] = []
        self.first_at = None
        self.mode, self.status, self.body, self.gap_s = mode, status, body, gap_s
        self.found_after_s = found_after_s

        class Handler(http.server.BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_POST(self):
                length = int(self.headers.get("Content-Length") or 0)
                server.requests.append(
                    (
                        self.command,
                        self.path,
                        dict(self.headers),
                        self.rfile.read(length),
                    )
                )
                if server.mode == "silent":
                    time.sleep(3)
                    return
                status, body = server.status, server.body
                if server.mode == "late":
                    arrived = time.monotonic()
                    if server.first_at is None:
                        server.first_at = arrived
                    time.sleep(server.gap_s)
                    if arrived - server.first_at < server.found_after_s:
                        status, body = 404, b'{"error_code": "NOT_FOUND"}'
                server.answered.append(status)
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                try:
                    if server.mode == "trickle":
                        for i in range(len(server.body)):
                            self.wfile.write(server.body[i : i + 1])
                            self.wfile.flush()
                            time.sleep(server.gap_s)
                    else:
                        self.wfile.write(body)
                except OSError:
                    pass  # the client cut it off: that's the point

        try:
            self.httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        except OSError as e:  # pragma: no cover - a sandbox without loopback
            raise unittest.SkipTest(f"no loopback socket here: {e}")
        self.httpd.daemon_threads = True
        self.url = f"http://127.0.0.1:{self.httpd.server_address[1]}"
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()

    def close(self):
        self.httpd.shutdown()
        self.httpd.server_close()


class PostFeedbackTests(unittest.TestCase):
    """The transport: one POST, every step of it inside the request's deadline."""

    def setUp(self):
        self.tf = _tf()

    def serve(self, **kwargs) -> _Server:
        server = _Server(**kwargs)
        self.addCleanup(server.close)
        return server

    def post(self, server: _Server, budget_s: float, auth_s: float = 0.0):
        attempt = self.tf.Attempt(self.tf._clock() + budget_s)
        cfg = _Cfg(server.url, auth_s)
        with patch.object(self.tf, "_config", return_value=cfg):
            began = time.monotonic()
            try:
                self.tf.post_feedback(
                    "/api/3.0/mlflow/traces/tr-1/assessments",
                    {"sql_warehouse_id": "wh1"},
                    {"assessment": {"trace_id": "tr-1"}},
                    attempt,
                )
            finally:
                self.took = time.monotonic() - began

    def test_one_post_with_the_path_query_body_and_auth(self):
        server = self.serve()
        self.post(server, 4.0)
        ((method, path, headers, body),) = server.requests
        self.assertEqual(method, "POST")
        self.assertEqual(
            path, "/api/3.0/mlflow/traces/tr-1/assessments?sql_warehouse_id=wh1"
        )
        self.assertEqual(headers["Authorization"], "Bearer test")
        self.assertEqual(json.loads(body), {"assessment": {"trace_id": "tr-1"}})

    def test_answers_read_the_way_mlflow_reads_them(self):
        server = self.serve(status=404, body=b'{"error_code": "NOT_FOUND"}')
        with self.assertRaises(RestException) as raised:
            self.post(server, 4.0)
        self.assertTrue(self.tf.is_trace_not_found(raised.exception))
        # A 404 page that isn't JSON is a wrong URL, not a missing trace.
        server = self.serve(status=404, body=b"<h1>404</h1>")
        with self.assertRaises(MlflowException) as raised:
            self.post(server, 4.0)
        self.assertFalse(self.tf.is_trace_not_found(raised.exception))

    def test_a_server_that_never_answers_is_cut_off_at_the_deadline(self):
        server = self.serve(mode="silent")
        with self.assertRaises(self.tf.FeedbackTimeout):
            self.post(server, 0.6)
        self.assertLess(self.took, 0.6 + 0.3)

    def test_a_trickled_answer_is_cut_off_at_the_deadline(self):
        # Reviewer s2570: requests' read timeout is per read, so an answer sent
        # a byte at a time finished at 16.8 s and passed at 0988531.
        server = self.serve(mode="trickle", body=b'{"assessment": {}}', gap_s=0.1)
        with self.assertRaises(self.tf.FeedbackTimeout):
            self.post(server, 0.6)
        self.assertLess(self.took, 0.6 + 0.3)

    def test_auth_that_uses_the_budget_sends_no_post(self):
        # Reviewer s2570: a 0.3 s budget and a 0.8 s auth still sent the POST.
        server = self.serve()
        with self.assertRaises(self.tf.FeedbackTimeout):
            self.post(server, 0.3, auth_s=0.8)
        self.assertEqual(server.requests, [])


class DeadlineThroughTheHandlerTests(unittest.TestCase):
    """The two review cases end to end: main.py's handler, a real socket, a 1 s budget."""

    def setUp(self):
        self.tf = _tf()
        _reviewer_sp_env(self)
        for name, value in (("WAIT_S", 1.0), ("MIN_ATTEMPT_S", 0.1)):
            p = patch.object(self.tf, name, value)
            p.start()
            self.addCleanup(p.stop)

    def feedback(self, server: _Server, auth_s: float = 0.0):
        """Run the handler on a loop and time it there.

        Timed inside the loop: TestClient and asyncio.run both join the
        executor's threads when they shut down, which a long-lived server
        (uvicorn) doesn't, so their wall clock would include that join.
        """
        handler = _feedback_handler().router.routes[-1].endpoint
        body = {"trace_id": TRACE_ID, "value": True, "user_email": ALICE}

        class _Request:
            headers: dict = {"x-forwarded-email": REVIEWER_SP}

            async def json(self):
                return body

        async def run():
            began = time.monotonic()
            response = await handler(_Request())
            return response, time.monotonic() - began

        cfg = _Cfg(server.url, auth_s)
        with patch.object(self.tf, "_config", return_value=cfg):
            return asyncio.run(run())

    def assert_unconfirmed_by_the_deadline(self, response, took):
        self.assertEqual(response.status_code, 503)
        self.assertEqual(
            json.loads(response.body)["detail"], self.tf.FEEDBACK_UNCONFIRMED_DETAIL
        )
        self.assertLess(took, self.tf.WAIT_S + 0.5)

    def test_a_trickled_answer_gets_the_503_by_the_deadline(self):
        server = _Server(mode="trickle", body=b'{"assessment": {}}', gap_s=0.2)
        self.addCleanup(server.close)
        with self.assertLogs(_LOGGER, level="WARNING"):
            response, took = self.feedback(server)
        self.assert_unconfirmed_by_the_deadline(response, took)

    def test_a_slow_auth_gets_the_503_by_the_deadline_and_sends_nothing(self):
        server = _Server()
        self.addCleanup(server.close)
        with self.assertLogs(_LOGGER, level="WARNING"):
            response, took = self.feedback(server, auth_s=1.6)
        self.assert_unconfirmed_by_the_deadline(response, took)
        time.sleep(1.0)  # the worker's auth ends at 1.6 s; it must not POST then
        self.assertEqual(server.requests, [])


class LateTraceOnTheRealScheduleTests(unittest.TestCase):
    """Reviewer s2605: the last call of the real schedule must be able to record.

    WAIT_S, RETRY_DELAYS_S and MIN_ATTEMPT_S as shipped, a real socket and a
    real clock (the fake backend skips post_feedback, where the refusal was).
    200 ms answers, 10 ms auth, the trace there 8 s after the first call: the
    fifth call's NOT_FOUND comes back at about 7.5 s and the backoff leaves the
    sixth MIN_ATTEMPT_S, less the config and auth time. In an earlier version
    that sixth call was refused after auth (503 at 9.514 s, its last POST at
    7.371 s).
    About 10 s of wall clock.
    """

    feedback = DeadlineThroughTheHandlerTests.feedback

    def setUp(self):
        self.tf = _tf()
        _reviewer_sp_env(self)

    def test_a_trace_that_lands_at_eight_seconds_records_on_the_last_call(self):
        server = _Server(mode="late", gap_s=0.2, found_after_s=8.0)
        self.addCleanup(server.close)
        response, took = self.feedback(server, auth_s=0.01)
        self.assertEqual(response, {"status": "ok"})
        self.assertEqual(server.answered.count(200), 1)
        self.assertEqual(server.answered[-1], 200)
        self.assertEqual(len(server.requests), len(self.tf.RETRY_DELAYS_S) + 1)
        self.assertLess(took, self.tf.WAIT_S + 0.5)


class FeedbackRequestMatchesMlflowTests(unittest.TestCase):
    """feedback_request builds what MLflow 3.18's store would send."""

    def _strip_times(self, body):
        if isinstance(body, dict):
            return {
                k: self._strip_times(v)
                for k, v in body.items()
                if k not in ("create_time", "last_update_time")
            }
        return body

    def _store_call(self, trace_id: str, metadata=None):
        from mlflow.entities import AssessmentSource, Feedback
        from mlflow.store.tracking.databricks_rest_store import (
            DatabricksTracingRestStore,
        )
        from mlflow.utils.rest_utils import MlflowHostCreds

        captured = {}

        class _Stop(Exception):
            pass

        def capture(host_creds, endpoint, method, json_body, *args, **kwargs):
            captured.update(endpoint=endpoint, method=method, body=json_body)
            raise _Stop

        store = DatabricksTracingRestStore(lambda: MlflowHostCreds("https://ws.test"))
        feedback = Feedback(
            name="user_satisfaction",
            value=True,
            rationale="good",
            source=AssessmentSource(source_type="HUMAN", source_id=ALICE),
            metadata=metadata,
        )
        feedback.trace_id = trace_id
        with (
            patch("mlflow.store.tracking.rest_store.call_endpoint", capture),
            patch("mlflow.utils.databricks_sql_warehouse.ensure_sql_warehouse_running"),
        ):
            with self.assertRaises(_Stop):
                store.create_assessment(feedback)
        return captured

    def test_v3_and_uc_trace_ids(self):
        import json as _json
        import os

        tf = _tf()
        # /feedback passes the trace owner check's result as metadata.
        owner_check = {
            "trace_owner_check": "owned",
            "owner_email_source": "reviewer_app",
            "conversation_id": "conv-1",
        }
        cases = [
            (trace_id, warehouse, metadata)
            for trace_id in (TRACE_ID, "trace:/main.lakercm_dev/0123abcd")
            for warehouse in ("", "wh123")
            for metadata in (None, owner_check)
        ]
        for trace_id, warehouse, metadata in cases:
            with self.subTest(
                trace_id=trace_id, warehouse=warehouse, metadata=bool(metadata)
            ):
                env = {"MLFLOW_TRACING_SQL_WAREHOUSE_ID": warehouse}
                with patch.dict(os.environ, env):
                    if not warehouse:
                        del os.environ["MLFLOW_TRACING_SQL_WAREHOUSE_ID"]
                    store = self._store_call(trace_id, metadata)
                    path, query, body = tf.feedback_request(
                        trace_id,
                        name="user_satisfaction",
                        value=True,
                        rationale="good",
                        source_id=ALICE,
                        metadata=metadata,
                    )
                self.assertEqual(store["method"], "POST")
                want = path + (
                    f"?sql_warehouse_id={query['sql_warehouse_id']}" if query else ""
                )
                self.assertEqual(store["endpoint"], want)
                self.assertEqual(
                    self._strip_times(_json.loads(store["body"])),
                    self._strip_times(body),
                )
                if metadata:
                    sent = body.get("assessment", body)
                    self.assertEqual(sent["metadata"], metadata)


if __name__ == "__main__":
    unittest.main()
