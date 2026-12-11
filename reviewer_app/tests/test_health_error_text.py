"""/health's diagnostics never carry an exception's text.

The fields: details.ingest_poll.last_error and details.ingest_poll.prep_holes
.error (services/ingest_poll.py), details.policy_corpus.error and
details.policy_corpus.grants_missing[].grant_error (services/policy_corpus.py),
and the error in the result the strict deploy step prints (policy_corpus.py
main, into the CD log). Each test plants a marker in the exception a real
failure raises (a Databricks SDK error with its error code, a psycopg error with
its SQLSTATE, a plain RuntimeError), drives the real code path, and asserts that:
  - the field keeps its key and its type, and is set where it was set before;
  - its value is fixed text plus the exception's class name and SQLSTATE or
    error code (and the timestamp or the object name, where the field has one);
  - the marker is in neither the field nor the /health body, and it is in the
    server log, with the component name.
A source guard then covers both modules: inside an except block, the bound
exception may reach a logger call, _error_facts() or `raise ... from`, and
nothing else (a PolicyCorpusError's own message excepted: it is the module's
own text, and the tests below pin the two places that wrap a foreign one).

Run from reviewer_app/:  python3 -m pytest tests/test_health_error_text.py
"""

from __future__ import annotations

import ast
import contextlib
import inspect
import io
import json
import logging
import os
import sys
import types
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock

_REVIEWER_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REVIEWER_DIR not in sys.path:
    sys.path.insert(0, _REVIEWER_DIR)

import psycopg  # noqa: E402
from databricks.sdk import errors as sdk_errors  # noqa: E402
from databricks.sdk.service import jobs as sdk_jobs  # noqa: E402
from fastapi import FastAPI  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from tests._isolation import IsolatedModules  # noqa: E402

# What a real SDK or psycopg failure's message can carry: a role, a host, a
# table. The prefix makes a leak easy to spot in a failure message.
_MARKER = (
    "N31-PLANTED password authentication failed for user lakercm-sp "
    "host=pg.internal relation public.policy_chunks"
)
_LEAKS = (_MARKER, "N31-PLANTED", "pg.internal", "lakercm-sp", "Traceback")

MIN = 60_000
NOW = 1_795_000_000_000  # ms
JOB = 4242
DIR = "/Volumes/c/s/documents_input"


def _planted():
    """(name, exception, its facts): one of each kind a field can meet."""
    return [
        (
            "sdk",
            sdk_errors.PermissionDenied(_MARKER, error_code="PERMISSION_DENIED"),
            "PermissionDenied, error code PERMISSION_DENIED",
        ),
        (
            "psycopg",
            psycopg.errors.InsufficientPrivilege(_MARKER),
            "InsufficientPrivilege, SQLSTATE 42501",
        ),
        ("plain", RuntimeError(_MARKER), "RuntimeError"),
    ]


def _install_config_stub() -> None:
    cfg = types.ModuleType("config")

    class _Settings:
        catalog = "test_catalog"
        lakercm_schema = "test_schema"
        # Read by services.lakehouse_db at import time (routes.health ->
        # dependencies -> lakehouse_db); these tests never use them.
        auto_verdict_threshold = 0.85
        automated_reviewer_email = "<automated>"

    cfg.settings = _Settings()  # type: ignore[attr-defined]
    sys.modules["config"] = cfg


_ISOLATION = IsolatedModules()
health = None
deps = None
ip = None
pc = None


def setUpModule():
    global health, deps, ip, pc
    _ISOLATION.start(purge_first_party=True)
    _install_config_stub()
    import dependencies as _deps
    import routes.health as _health
    import services.ingest_poll as _ip
    import services.policy_corpus as _pc

    health, deps, ip, pc = _health, _deps, _ip, _pc


def tearDownModule():
    _ISOLATION.stop()


def _db():
    db = MagicMock()
    db.health_check.return_value = True
    db.gold_sync_available.return_value = True
    return db


def _health_body():
    """GET /health over HTTP: the body an operator (or a probe) reads."""
    app = FastAPI()
    app.include_router(health.router)
    app.dependency_overrides[deps.get_lakercm_db] = _db
    app.dependency_overrides[deps.get_workspace_client] = lambda: MagicMock()
    response = TestClient(app).get("/health")
    assert response.status_code == 200, response.text
    return response


# The blocks' keys, which the value change left alone.
INGEST_POLL_KEYS = {
    "enabled",
    "disabled_reason",
    "interval_s",
    "last_tick_at",
    "files_waiting",
    "oldest_waiting_age_s",
    "last_decision",
    "last_kick_at",
    "last_kick_run_id",
    "last_kick_reason",
    "last_error",
    "watermark_at",
    "consecutive_failures",
    "prep_holes",
}
PREP_HOLES_KEYS = {
    "standing",
    "new",
    "new_hole_check",
    "repaired",
    "run_id",
    "checked_at",
    "error",
}
POLICY_CORPUS_KEYS = {
    "status",
    "desired_revision",
    "desired_rows",
    "loaded_revision",
    "loaded_rows",
    "loaded_at",
    "embedding_model",
    "rows_written",
    "rows_deleted",
    "grants_missing",
    "error_class",
    "error",
    "started_at",
    "duration_ms",
    "last_error_at",
    "last_success_at",
    "state",
}
GRANT_GAP_KEYS = {"label", "role", "lacking", "reason", "grant_error"}


@contextlib.contextmanager
def _captured(logger):
    """The logger's records, as text with their tracebacks. Unlike assertLogs
    it asserts nothing, so a test checks the field and the body first."""
    lines: list[str] = []
    formatter = logging.Formatter("%(levelname)s:%(name)s:%(message)s")

    class _Lines(logging.Handler):
        def emit(self, record):
            lines.append(formatter.format(record))

    handler, level = _Lines(logging.INFO), logger.level
    logger.addHandler(handler)
    logger.setLevel(logging.INFO)
    try:
        yield lines
    finally:
        logger.removeHandler(handler)
        logger.setLevel(level)


class _Case(unittest.TestCase):
    def assert_no_leak(self, text: str) -> None:
        for leak in _LEAKS:
            self.assertNotIn(leak, text)

    def assert_logged(self, lines, component: str, traceback=True) -> None:
        """The exception, the component and (by default) the traceback are in
        the server log instead."""
        log = "\n".join(lines)
        self.assertIn(_MARKER, log)
        self.assertIn(f"{component}: ", log)
        if traceback:
            self.assertIn("Traceback", log)


# --- the ingest poll ----------------------------------------------------------


class _Jobs:
    """One finished run (7); list_runs or get_run raise when told to."""

    def __init__(self):
        self.list_fail = None
        self.read_fail = None

    def list_runs(self, **kw):
        if self.list_fail is not None:
            raise self.list_fail
        if kw.get("active_only"):
            return iter([])
        return iter(
            [
                sdk_jobs.BaseRun(
                    run_id=7,
                    start_time=NOW - 30 * MIN,
                    end_time=NOW - 25 * MIN,
                    state=sdk_jobs.RunState(
                        life_cycle_state=sdk_jobs.RunLifeCycleState("TERMINATED"),
                        result_state=sdk_jobs.RunResultState("SUCCESS"),
                    ),
                )
            ]
        )

    def get_run(self, run_id, **_kw):
        if self.read_fail is not None:
            raise self.read_fail
        return sdk_jobs.Run(run_id=run_id, tasks=[])


class _Files:
    def list_directory_contents(self, _directory):
        return iter([])


def _poll():
    jobs = _Jobs()
    client = SimpleNamespace(files=_Files(), jobs=jobs)
    poll = ip.IngestPoll(
        client, job_id=JOB, directory=DIR, interval_s=120, clock=lambda: NOW / 1000
    )
    return poll, jobs


class TestTheIngestPollBlock(_Case):
    def tearDown(self):
        deps.ingest_poll = None

    def test_a_failed_tick_and_a_failed_prep_hole_read_show_only_facts(self):
        at = ip._iso(NOW)
        for kind, exc, facts in _planted():
            with self.subTest(exception=kind):
                poll, jobs = _poll()
                deps.ingest_poll = poll
                # Tick 1: the prep-hole read of run 7 fails, the tick doesn't.
                jobs.read_fail = exc
                with _captured(ip.logger) as read_log:
                    self.assertIsNotNone(poll.tick())
                # Tick 2: the tick itself fails (before the read).
                jobs.read_fail, jobs.list_fail = None, exc
                with _captured(ip.logger) as tick_log:
                    self.assertIsNone(poll.tick())

                response = _health_body()
                self.assert_no_leak(response.text)
                block = response.json()["details"]["ingest_poll"]
                self.assertEqual(set(block), INGEST_POLL_KEYS)
                self.assertEqual(set(block["prep_holes"]), PREP_HOLES_KEYS)
                self.assertEqual(
                    block["last_error"],
                    f"the tick failed at {at}: {facts}; see the app logs",
                )
                self.assertEqual(
                    block["prep_holes"]["error"],
                    f"reading run 7's prep holes failed at {at}: {facts}; "
                    "see the app logs",
                )
                self.assert_logged(read_log, "ingest_poll")
                self.assert_logged(tick_log, "ingest_poll")

    def test_a_given_up_read_keeps_its_run_and_tries_and_no_message(self):
        exc = sdk_errors.PermissionDenied(_MARKER, error_code="PERMISSION_DENIED")
        poll, jobs = _poll()
        jobs.read_fail = exc
        with _captured(ip.logger):
            for _ in range(ip.PREP_HOLES_READ_TRIES):
                poll.tick()
        error = poll.status()["prep_holes"]["error"]
        self.assertEqual(
            error,
            f"reading run 7's prep holes failed at {ip._iso(NOW)}: PermissionDenied, "
            "error code PERMISSION_DENIED; see the app logs "
            f"(run 7: gave up after {ip.PREP_HOLES_READ_TRIES} tries)",
        )
        self.assert_no_leak(error)

    def test_a_good_tick_still_clears_last_error(self):
        poll, jobs = _poll()
        jobs.list_fail = RuntimeError(_MARKER)
        with _captured(ip.logger):
            poll.tick()
        self.assertIsInstance(poll.status()["last_error"], str)
        jobs.list_fail = None
        poll.tick()
        self.assertIsNone(poll.status()["last_error"])


# --- the policy corpus --------------------------------------------------------


class _Cursor:
    def __init__(self, conn):
        self.conn = conn
        self._row = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def fetchone(self):
        return self._row

    def execute(self, sql, params=()):
        s = " ".join(sql.split())
        fail = self.conn.fail
        if fail is not None and s.startswith(fail[0]):
            raise fail[1]
        if s.startswith("SET statement_timeout"):
            self._row = None
        elif s.startswith("SELECT to_regclass"):
            self._row = (pc.TABLE,)
        elif s.startswith("SELECT count(*), count(DISTINCT corpus_revision)"):
            self._row = (0, 0, None, None, [], [])  # an empty table
        elif s.startswith("SELECT count(*) FROM pg_roles"):
            self._row = (1,)
        elif s.startswith(
            ("SELECT has_schema_privilege", "SELECT has_table_privilege")
        ):
            self._row = (False,)
        else:  # pragma: no cover - a statement this fake must learn
            raise AssertionError(f"unexpected SQL: {s[:120]}")


class _Conn:
    """Just enough psycopg: an empty policy_chunks, one statement that fails."""

    autocommit = True

    def __init__(self, fail=None):
        self.fail = fail  # (statement prefix, exception)

    def cursor(self):
        return _Cursor(self)

    def transaction(self):
        return contextlib.nullcontext()

    def close(self):
        pass


def _raises(exc):
    def factory():
        raise exc

    return factory


class _PolicyCase(_Case):
    def setUp(self):
        with pc._STATUS_LOCK:
            self._saved = dict(pc._STATUS)
        deps.ingest_poll = None

    def tearDown(self):
        with pc._STATUS_LOCK:
            pc._STATUS.clear()
            pc._STATUS.update(self._saved)

    def policy_block(self):
        response = _health_body()
        self.assert_no_leak(response.text)
        block = response.json()["details"]["policy_corpus"]
        self.assertEqual(set(block), POLICY_CORPUS_KEYS)
        return block


class TestThePolicyCorpusBlock(_PolicyCase):
    def test_a_failed_boot_load_shows_only_facts(self):
        for kind, exc, facts in _planted():
            with self.subTest(exception=kind):
                with _captured(pc.logger) as log:
                    pc.run_at_boot(conn_factory=_raises(exc), grants=[])
                block = self.policy_block()
                self.assertEqual(block["state"], "degraded")
                self.assertEqual(block["error_class"], "lakebase_error")
                self.assertEqual(
                    block["error"], f"the boot load failed: {facts}; see the logs"
                )
                self.assertIsInstance(block["last_error_at"], str)
                self.assert_logged(log, "policy_corpus")

    def test_a_failed_embedding_query_shows_only_facts(self):
        # embed_strict wraps the SDK error in EmbeddingUnavailable, whose
        # message the boot records as is: it must not carry the SDK's text.
        for kind, exc, facts in _planted():
            with self.subTest(exception=kind):
                client = MagicMock()
                client.serving_endpoints.query.side_effect = exc
                with _captured(pc.logger) as log:
                    pc.run_at_boot(client, conn_factory=_Conn, grants=[])
                block = self.policy_block()
                self.assertEqual(block["error_class"], "embedding_unavailable")
                self.assertEqual(
                    block["error"],
                    f"{pc.EMBEDDING_MODEL} query failed: {facts}; see the logs",
                )
                self.assert_logged(log, "policy_corpus")

    def test_a_refused_grant_names_the_object_and_only_facts(self):
        grants = [pc.RoleGrant("deployer", "deployer-sp", pc.WRITE_PRIVS)]
        for kind, exc, facts in _planted():
            with self.subTest(exception=kind):
                with _captured(pc.logger) as log:
                    gaps = pc.ensure_grants(_Conn(fail=("GRANT", exc)), grants)
                pc._record(pc.MaterializeResult(status="current", grants_missing=gaps))
                block = self.policy_block()
                self.assertEqual(block["state"], "degraded")
                [gap] = block["grants_missing"]
                self.assertEqual(set(gap), GRANT_GAP_KEYS)
                self.assertEqual(gap["reason"], "grant failed")
                self.assertEqual(
                    gap["grant_error"],
                    f"GRANT on schema public refused: {facts}; "
                    f"GRANT on table public.policy_chunks refused: {facts}; "
                    "see the logs",
                )
                self.assert_logged(log, "policy_corpus")


class TestTheDeployStepsResult(_PolicyCase):
    ENDPOINT = "projects/lakercm/branches/production/endpoints/primary"

    def _main(self, conn_factory):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            code = pc.main(
                ["--endpoint", self.ENDPOINT, "--wait-seconds", "0", "--strict"],
                conn_factory=conn_factory,
            )
        self.assertEqual(code, 1)
        self.assert_no_leak(out.getvalue())
        return json.loads(out.getvalue())

    def test_a_table_that_never_answers_shows_only_facts(self):
        for kind, exc, facts in _planted():
            with self.subTest(exception=kind):
                with _captured(pc.logger) as log:
                    result = self._main(_raises(exc))
                self.assertEqual(result["error_class"], "table_missing")
                self.assertEqual(
                    result["error"],
                    f"public.policy_chunks not ready after 0s ({facts})",
                )
                # One line per probe, every poll_s: no traceback there.
                self.assert_logged(log, "policy_corpus", traceback=False)

    def test_a_failed_load_shows_only_facts(self):
        for kind, exc, facts in _planted():
            with self.subTest(exception=kind):
                conn = _Conn(fail=("SELECT current_user", exc))
                with _captured(pc.logger) as log:
                    result = self._main(lambda conn=conn: conn)
                self.assertEqual(result["error_class"], "lakebase_error")
                self.assertEqual(
                    result["error"], f"the deploy step failed: {facts}; see the logs"
                )
                self.assert_logged(log, "policy_corpus")


# --- the facts ----------------------------------------------------------------


class _Odd(Exception):
    """A code and a SQLSTATE that aren't in their shapes: free-form text."""

    def __init__(self, message):
        super().__init__(message)
        self.error_code = _MARKER
        self.sqlstate = "N31-P"


class TestTheFacts(unittest.TestCase):
    def cases(self):
        return [(exc, facts) for _kind, exc, facts in _planted()] + [
            (psycopg.OperationalError(_MARKER), "OperationalError"),
            (sdk_errors.DatabricksError(_MARKER), "DatabricksError"),
            (_Odd(_MARKER), "_Odd"),
            (type("not an identifier", (Exception,), {})(_MARKER), "an exception"),
        ]

    def test_only_the_class_and_a_code_in_its_shape(self):
        for module in (ip, pc):
            for exc, facts in self.cases():
                with self.subTest(module=module.__name__, exception=repr(exc)[:40]):
                    self.assertEqual(module._error_facts(exc), facts)

    def test_the_two_copies_are_one_helper(self):
        """Both modules are stdlib-only and loaded by path, so each has its own
        copy; they must stay the same."""
        self.assertEqual(
            inspect.getsource(ip._error_facts), inspect.getsource(pc._error_facts)
        )
        self.assertEqual(ip._SQLSTATE.pattern, pc._SQLSTATE.pattern)
        self.assertEqual(ip._ERROR_CODE.pattern, pc._ERROR_CODE.pattern)


# --- the source guard ---------------------------------------------------------

_LOG_METHODS = frozenset({"debug", "info", "warning", "error", "exception", "critical"})


def _is_log_call(node) -> bool:
    return (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr in _LOG_METHODS
        and isinstance(node.func.value, ast.Name)
        and node.func.value.id == "logger"
    )


def _is_facts_call(node, name: str) -> bool:
    return (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "_error_facts"
        and len(node.args) == 1
        and isinstance(node.args[0], ast.Name)
        and node.args[0].id == name
    )


def _own_error(handler: ast.ExceptHandler) -> bool:
    """`except PolicyCorpusError as e`: the module's own message."""
    return isinstance(handler.type, ast.Name) and handler.type.id == "PolicyCorpusError"


def _exception_escapes(tree) -> list[str]:
    """Each use of an except block's bound exception that isn't a logger call,
    _error_facts(name) or `raise ... from name`."""
    found = []
    for handler in ast.walk(tree):
        if not isinstance(handler, ast.ExceptHandler) or not handler.name:
            continue
        name = handler.name
        allowed: set[int] = set()
        for node in ast.walk(handler):
            if _is_log_call(node) or _is_facts_call(node, name):
                allowed.update(id(sub) for sub in ast.walk(node))
            elif isinstance(node, ast.Raise) and node.cause is not None:
                allowed.update(id(sub) for sub in ast.walk(node.cause))
            elif _own_error(handler) and isinstance(node, ast.Call):
                # str(e) of a PolicyCorpusError.
                if (
                    isinstance(node.func, ast.Name)
                    and node.func.id == "str"
                    and len(node.args) == 1
                ):
                    allowed.update(id(sub) for sub in ast.walk(node))
            elif _own_error(handler) and isinstance(node, ast.Attribute):
                if node.attr == "error_class":  # e.error_class: a fixed code
                    allowed.update(id(sub) for sub in ast.walk(node))
        for node in ast.walk(handler):
            if (
                isinstance(node, ast.Name)
                and node.id == name
                and id(node) not in allowed
            ):
                found.append(f"line {node.lineno}: {name!r}")
    return sorted(set(found))


class TestNoReadoutCarriesAnException(unittest.TestCase):
    def test_neither_module_puts_a_bound_exception_anywhere_else(self):
        for module in ("ingest_poll.py", "policy_corpus.py"):
            with self.subTest(module=module):
                path = os.path.join(_REVIEWER_DIR, "services", module)
                tree = ast.parse(open(path, encoding="utf-8").read())
                self.assertEqual(_exception_escapes(tree), [])

    def test_the_guard_sees_the_shapes_it_is_for(self):
        """The guard isn't vacuous: each leak shape it exists for is found, as
        the app's own lines were."""
        shapes = [
            'self._status["last_error"] = f"{type(e).__name__}: {e}"[:500]',
            'grant_errors.append(f"{type(e).__name__}: {e}".strip()[:300])',
            "result.error = str(e)",
            "last = e.args[0]",
            "raise EmbeddingUnavailable(f'query failed: {e}') from e",
        ]
        for shape in shapes:
            with self.subTest(shape=shape):
                tree = ast.parse(
                    "def f():\n    try:\n        pass\n"
                    f"    except Exception as e:\n        {shape}\n"
                )
                self.assertTrue(_exception_escapes(tree))
        fine = ast.parse(
            "def f():\n    try:\n        pass\n    except Exception as e:\n"
            "        logger.warning('x: %s', e, exc_info=True)\n"
            "        last = _error_facts(e)\n"
            "        raise TableNotReady(f'x ({last})') from e\n"
            "    except PolicyCorpusError as e:\n"
            "        result.error_class, result.error = e.error_class, str(e)\n"
        )
        self.assertEqual(_exception_escapes(fine), [])


if __name__ == "__main__":
    logging.basicConfig(level=logging.CRITICAL)
    unittest.main()
