"""The app's own bound on every warehouse statement.

On the reviewer's Lakehouse//RT warehouse nothing server-side ends a
statement: on_wait_timeout=CANCEL is ignored, and neither documented guardrail
fired (qa-n20-r1.md, qa-n20-r2c.md, qa-n20-r2d.md). An explicit cancel does
(qa-n20-cancel.md). So services/warehouse.run_statement holds the bound:
CONTINUE on every warehouse type, a deadline from the submit, bounded polls,
one explicit cancel at the deadline, and a WarehouseTimeout the routes turn
into one 504.

Run from reviewer_app/ as the working directory:
  python3 -m pytest tests/test_statement_deadline.py
"""

from __future__ import annotations

import ast
import importlib
import importlib.util
import os
import pathlib
import sys
import threading
import time
import unittest
from types import SimpleNamespace
from unittest import mock

_REVIEWER_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REVIEWER_DIR not in sys.path:
    sys.path.insert(0, _REVIEWER_DIR)

from tests._isolation import IsolatedModules  # noqa: E402

_HAVE_DEPS = all(
    importlib.util.find_spec(m) is not None
    for m in ("databricks.sdk", "requests", "pydantic_settings")
)
_ISOLATION = IsolatedModules()
warehouse = None
requests = None
sql = None
_REPO = pathlib.Path(_REVIEWER_DIR).parent


def setUpModule():
    global warehouse, requests, sql
    if not _HAVE_DEPS:
        return
    _ISOLATION.start(purge_first_party=True)
    warehouse = importlib.import_module("services.warehouse")
    requests = importlib.import_module("requests")
    sql = importlib.import_module("databricks.sdk.service.sql")


def tearDownModule():
    _ISOLATION.stop()


def _running(statement_id="st-1"):
    return SimpleNamespace(
        statement_id=statement_id,
        status=SimpleNamespace(state=sql.StatementState.RUNNING, error=None),
        result=None,
        manifest=None,
    )


class FakeWorkspace:
    """The SDK client: the submit records its kwargs and answers RUNNING."""

    def __init__(self, statement_id="st-1"):
        self.statement_id = statement_id
        self.submits: list[dict] = []
        self.statement_execution = SimpleNamespace(execute_statement=self._submit)
        self.config = SimpleNamespace(
            host="https://workspace.example",
            workspace_id=None,
            _header_factory=lambda: {"Authorization": "Bearer boot"},
        )

    def _submit(self, **kwargs):
        self.submits.append(kwargs)
        return _running(self.statement_id)


def _via_fake_sdk(ws, _read_timeout, **kwargs):
    """Stands in for warehouse._submit_statement: the submit goes to the
    fake SDK, for the tests about what comes after it."""
    return ws.statement_execution.execute_statement(**kwargs)


def _answer(status_code, payload):
    """A requests.Response stand-in."""
    return SimpleNamespace(
        status_code=status_code, json=lambda: payload, text=str(payload)
    )


def _state(statement_id, state):
    """A Statement Execution answer as the API sends it (JSON)."""
    payload = {"status": {"state": state}}
    if statement_id:
        payload["statement_id"] = statement_id
    return payload


@unittest.skipUnless(_HAVE_DEPS, "reviewer app dependencies not installed")
class TestTheDeadline(unittest.TestCase):
    def setUp(self):
        for name, value in (
            ("_POLL_INTERVAL_S", 0.02),
            ("_submit_statement", _via_fake_sdk),
        ):
            patch = mock.patch.object(warehouse, name, value)
            patch.start()
            self.addCleanup(patch.stop)
        self.posts: list[str] = []
        self.posted = threading.Event()

    def _record_post(self, url, **_kw):
        self.posts.append(url)
        self.posted.set()
        return SimpleNamespace(status_code=200)

    def test_a_statement_past_its_deadline_gets_one_cancel_and_the_timeout(self):
        ws = FakeWorkspace("st-d")
        with (
            mock.patch.object(
                warehouse, "_fetch_statement", lambda *_a: _running("st-d")
            ),
            mock.patch.object(warehouse.requests, "post", self._record_post),
        ):
            t = time.monotonic()
            with self.assertRaises(warehouse.WarehouseTimeout) as ctx:
                warehouse.run_statement(ws, "wh", "SELECT 1", tag="t", deadline_s=0.3)
            took = time.monotonic() - t
            self.assertTrue(self.posted.wait(2))
        self.assertEqual(str(ctx.exception), "Warehouse query timed out")
        self.assertGreaterEqual(took, 0.3)
        self.assertLess(took, 0.6)
        self.assertEqual(
            self.posts,
            ["https://workspace.example/api/2.0/sql/statements/st-d/cancel"],
            "exactly one cancel, for that statement",
        )

    def test_a_hung_poll_still_returns_the_timeout_within_one_poll_timeout(self):
        # d2: each poll is one bounded GET. One that never answers costs its
        # read timeout, never the SDK's 60 s attempts and 300 s of retries.
        reads: list[float] = []

        def hung_get(url, *, headers, timeout):
            reads.append(timeout[1])
            time.sleep(timeout[1])
            raise requests.ReadTimeout("no answer")

        ws = FakeWorkspace("st-h")
        with (
            mock.patch.object(warehouse, "POLL_TIMEOUT_S", (0.05, 0.3)),
            mock.patch.object(warehouse.requests, "get", hung_get),
            mock.patch.object(warehouse.requests, "post", self._record_post),
            self.assertLogs(warehouse.logger, "WARNING") as logs,
        ):
            t = time.monotonic()
            with self.assertRaises(warehouse.WarehouseTimeout):
                warehouse.run_statement(ws, "wh", "SELECT 1", tag="t", deadline_s=0.5)
            took = time.monotonic() - t
            self.assertTrue(self.posted.wait(2))
        self.assertLess(took, 0.5 + 0.3 + 0.2, "deadline + one poll timeout")
        self.assertTrue(reads and all(r <= 0.3 for r in reads))
        self.assertEqual(len(self.posts), 1)
        self.assertIn("poll of statement st-h (t) failed: ReadTimeout", logs.output[0])

    def test_a_failed_cancel_is_logged_once_and_the_timeout_stands(self):
        def failing_post(url, **_kw):
            self.posts.append(url)
            self.posted.set()
            raise OSError("connection reset")

        ws = FakeWorkspace("st-f")
        with (
            mock.patch.object(
                warehouse, "_fetch_statement", lambda *_a: _running("st-f")
            ),
            mock.patch.object(warehouse.requests, "post", failing_post),
            self.assertLogs(warehouse.logger, "WARNING") as logs,
        ):
            with self.assertRaises(warehouse.WarehouseTimeout):
                warehouse.run_statement(ws, "wh", "SELECT 1", tag="t", deadline_s=0.1)
            self.assertTrue(self.posted.wait(2))
            for _ in range(50):  # the daemon thread logs after the POST
                if any("failed: OSError" in line for line in logs.output):
                    break
                time.sleep(0.02)
        self.assertEqual(len(self.posts), 1, "no retry")
        self.assertTrue(
            any(
                "cancel of statement st-f (t) failed: OSError" in line
                for line in logs.output
            ),
            logs.output,
        )


@unittest.skipUnless(_HAVE_DEPS, "reviewer app dependencies not installed")
class TestTheSubmit(unittest.TestCase):
    def test_the_submit_is_one_bounded_post_that_continues_waits_5_s_and_is_tagged(
        self,
    ):
        posts: list[dict] = []

        def post(url, **kw):
            posts.append({"url": url, **kw})
            return _answer(200, _state("st-1", "SUCCEEDED"))

        ws = FakeWorkspace()
        with mock.patch.object(warehouse.requests, "post", post):
            warehouse.run_statement(
                ws, "wh", "SELECT :x", {"x": "1"}, tag="kg", deadline_s=30
            )
        (sent,) = posts
        self.assertEqual(
            sent["url"], "https://workspace.example/api/2.0/sql/statements"
        )
        self.assertEqual(sent["timeout"], (3.0, 8.0), "server's 5 s wait + 3 s")
        self.assertEqual(sent["headers"]["Authorization"], "Bearer boot")
        self.assertEqual(sent["headers"]["Content-Type"], "application/json")
        # The body the SDK's execute_statement sends (sql.py:9694-9718).
        self.assertEqual(
            sent["json"],
            {
                "warehouse_id": "wh",
                "statement": "SELECT :x",
                "parameters": [{"name": "x", "value": "1", "type": "STRING"}],
                "wait_timeout": "5s",
                "on_wait_timeout": "CONTINUE",
                "format": "JSON_ARRAY",
                "disposition": "INLINE",
                "query_tags": [
                    {"key": "app", "value": "lakercm-reviewer"},
                    {"key": "path", "value": "kg"},
                ],
            },
        )
        self.assertEqual(ws.submits, [], "never the SDK's own submit")

    def test_a_batch_process_gets_85_s_and_its_own_tag(self):
        self.addCleanup(
            setattr, warehouse, "_default_deadline_s", warehouse._default_deadline_s
        )
        self.addCleanup(setattr, warehouse, "_app_tag", warehouse._app_tag)
        self.assertEqual(warehouse._default_deadline_s, 30.0)
        warehouse.use_batch_deadline()
        self.assertEqual(warehouse._default_deadline_s, 85.0)
        self.assertEqual(warehouse._app_tag, "lakercm-triage")

    def test_the_triage_job_runs_on_the_batch_deadline(self):
        job = (_REPO / "jobs" / "triage_review_queue.py").read_text()
        self.assertIn("_warehouse.use_batch_deadline()", job)


@unittest.skipUnless(_HAVE_DEPS, "reviewer app dependencies not installed")
class TestTheBoundedSubmit(unittest.TestCase):
    """The submit is bounded like a poll, and the deadline is
    checked after every call to the warehouse, so nothing that answers late
    gets through as a success."""

    def setUp(self):
        patch = mock.patch.object(warehouse, "_POLL_INTERVAL_S", 0.02)
        patch.start()
        self.addCleanup(patch.stop)
        self.cancels: list[str] = []
        self.cancelled = threading.Event()

    def _post(self, submit):
        """requests.post: the submit answers with submit(timeout); a cancel
        is recorded."""

        def post(url, **kw):
            if url.endswith("/cancel"):
                self.cancels.append(url)
                self.cancelled.set()
                return SimpleNamespace(status_code=200)
            return submit(kw["timeout"])

        return post

    def test_a_hung_submit_is_the_timeout_within_the_deadline_and_one_submit_timeout(
        self,
    ):
        reads: list[float] = []

        def hung(timeout):
            # Never answers: costs its connect and read timeouts, then fails.
            reads.append(timeout[1])
            time.sleep(timeout[0] + timeout[1])
            raise requests.ReadTimeout("no answer")

        with (
            mock.patch.object(warehouse, "SUBMIT_TIMEOUT_S", (0.05, 0.3)),
            mock.patch.object(warehouse.requests, "post", self._post(hung)),
            self.assertLogs(warehouse.logger, "WARNING") as logs,
        ):
            t = time.monotonic()
            with self.assertRaises(warehouse.WarehouseTimeout) as ctx:
                warehouse.run_statement(
                    FakeWorkspace(), "wh", "SELECT 1", tag="t", deadline_s=0.2
                )
            took = time.monotonic() - t
        self.assertEqual(str(ctx.exception), "Warehouse query timed out")
        self.assertEqual(len(reads), 1, "one attempt, no retry")
        self.assertLessEqual(reads[0], 0.2, "its read is capped by the time left")
        self.assertLess(took, 0.2 + 0.05 + 0.3, "deadline + one submit timeout")
        self.assertEqual(self.cancels, [], "no statement id: nothing to cancel")
        self.assertIn(
            "no statement id, so nothing to cancel (query tags "
            "app=lakercm-reviewer, path=t)",
            logs.output[0],
        )

    def test_a_submit_that_succeeds_after_the_deadline_is_the_timeout(self):
        # The reviewer's probe: a 50 ms deadline, SUCCEEDED at 250 ms.
        def late(_timeout):
            time.sleep(0.25)
            return _answer(200, _state("st-late", "SUCCEEDED"))

        with (
            mock.patch.object(warehouse.requests, "post", self._post(late)),
            self.assertLogs(warehouse.logger, "INFO") as logs,
        ):
            with self.assertRaises(warehouse.WarehouseTimeout):
                warehouse.run_statement(
                    FakeWorkspace(), "wh", "SELECT 1", tag="t", deadline_s=0.05
                )
        self.assertEqual(self.cancels, [], "it ended: nothing to cancel")
        self.assertIn(
            "statement st-late (t) ended (SUCCEEDED) after its 0.05 s deadline",
            "\n".join(logs.output),
        )

    def test_a_submit_that_answers_running_after_the_deadline_gets_one_cancel(self):
        def late(_timeout):
            time.sleep(0.25)
            return _answer(200, _state("st-run", "RUNNING"))

        with mock.patch.object(warehouse.requests, "post", self._post(late)):
            with self.assertRaises(warehouse.WarehouseTimeout):
                warehouse.run_statement(
                    FakeWorkspace(), "wh", "SELECT 1", tag="t", deadline_s=0.05
                )
            self.assertTrue(self.cancelled.wait(2))
        self.assertEqual(
            self.cancels,
            ["https://workspace.example/api/2.0/sql/statements/st-run/cancel"],
        )

    def test_a_poll_that_answers_succeeded_after_the_deadline_is_the_timeout(self):
        def running(_timeout):
            return _answer(200, _state("st-p", "RUNNING"))

        def late_poll(_ws, statement_id, _read_timeout):
            time.sleep(0.3)
            return sql.StatementResponse.from_dict(_state(statement_id, "SUCCEEDED"))

        with (
            mock.patch.object(warehouse.requests, "post", self._post(running)),
            mock.patch.object(warehouse, "_fetch_statement", late_poll),
        ):
            with self.assertRaises(warehouse.WarehouseTimeout):
                warehouse.run_statement(
                    FakeWorkspace(), "wh", "SELECT 1", tag="t", deadline_s=0.1
                )
        self.assertEqual(self.cancels, [], "it ended: nothing to cancel")

    def test_a_submit_with_no_statement_id_is_the_timeout_without_a_cancel(self):
        def no_id(_timeout):
            return _answer(200, _state(None, "RUNNING"))

        with (
            mock.patch.object(warehouse.requests, "post", self._post(no_id)),
            self.assertLogs(warehouse.logger, "WARNING") as logs,
        ):
            t = time.monotonic()
            with self.assertRaises(warehouse.WarehouseTimeout):
                warehouse.run_statement(
                    FakeWorkspace(), "wh", "SELECT 1", tag="t", deadline_s=30
                )
            took = time.monotonic() - t
        self.assertLess(took, 1.0, "at once: nothing to poll")
        self.assertEqual(self.cancels, [])
        self.assertIn(
            "the submit of a statement (t) came back with no statement id",
            logs.output[0],
        )

    def test_an_error_answer_is_one_read_error_with_its_words_for_the_log(self):
        calls: list = []

        def bad(timeout):
            calls.append(timeout)
            return _answer(
                400,
                {
                    "error_code": "BAD_REQUEST",
                    "message": "[TABLE_OR_VIEW_NOT_FOUND] secret_catalog.s.t",
                },
            )

        with mock.patch.object(warehouse.requests, "post", self._post(bad)):
            with self.assertRaises(warehouse.WarehouseReadError) as ctx:
                warehouse.run_statement(FakeWorkspace(), "wh", "SELECT 1", tag="t")
        self.assertNotIsInstance(ctx.exception, warehouse.WarehouseTimeout)
        self.assertEqual(len(calls), 1, "no retry")
        self.assertIn(
            "HTTP 400: BAD_REQUEST: [TABLE_OR_VIEW_NOT_FOUND] secret_catalog.s.t",
            str(ctx.exception),
        )

    def test_a_refused_connection_is_a_read_error_and_never_retried(self):
        calls: list = []

        def refused(timeout):
            calls.append(timeout)
            raise requests.ConnectionError("connection refused")

        with mock.patch.object(warehouse.requests, "post", self._post(refused)):
            with self.assertRaises(warehouse.WarehouseReadError) as ctx:
                warehouse.run_statement(FakeWorkspace(), "wh", "SELECT 1", tag="t")
        self.assertNotIsInstance(ctx.exception, warehouse.WarehouseTimeout)
        self.assertEqual(len(calls), 1, "no retry")


class TestNothingReliesOnTheWarehouseCancel(unittest.TestCase):
    """Source checks over the app and the triage job: one submit, CONTINUE."""

    def _calls(self, name):
        for path in sorted((_REPO / "reviewer_app").rglob("*.py")):
            if "tests" in path.parts:
                continue
            for node in ast.walk(ast.parse(path.read_text())):
                func = (
                    getattr(node, "func", None) if isinstance(node, ast.Call) else None
                )
                if (isinstance(func, ast.Attribute) and func.attr == name) or (
                    isinstance(func, ast.Name) and func.id == name
                ):
                    yield path.relative_to(_REPO).as_posix(), node

    def test_nothing_calls_the_sdks_own_submit(self):
        # Its 60 s attempts and 300 s of retries outlast any deadline.
        self.assertEqual(list(self._calls("execute_statement")), [])

    def test_only_run_statement_submits(self):
        self.assertEqual(
            sorted({where for where, _ in self._calls("_submit_statement")}),
            ["reviewer_app/services/warehouse.py"],
        )

    def test_every_submit_continues_and_carries_the_tags(self):
        calls = list(self._calls("_submit_statement"))
        self.assertTrue(calls)
        for where, call in calls:
            with self.subTest(where=where, line=call.lineno):
                kw = {k.arg: k.value for k in call.keywords}
                wait = kw.get("on_wait_timeout")
                self.assertIsInstance(wait, ast.Attribute)
                self.assertEqual(wait.attr, "CONTINUE")
                self.assertIn(None, kw, "the query tags (**tags)")

    def test_no_app_code_asks_the_warehouse_to_cancel_on_wait(self):
        for path in sorted((_REPO / "reviewer_app").rglob("*.py")):
            if "tests" in path.parts:
                continue
            with self.subTest(path=path.name):
                self.assertNotIn(
                    "ExecuteStatementRequestOnWaitTimeout.CANCEL", path.read_text()
                )


if __name__ == "__main__":
    unittest.main()
