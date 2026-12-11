"""A failed admin or analytics route never sends exception text to the client.

Each test forces the route's internal failure (an SDK, Postgres or warehouse
exception whose message names a host and a role, the way a real one does),
calls the route over HTTP, and asserts that:
  - the status code is the one the route always returned (502 / 500 / 503);
  - `detail` is still a string, and it is the route's own wording;
  - no exception text, exception type name or traceback is in the body;
  - the exception text is in the server log instead.

Run from reviewer_app/:  python3 -m pytest tests/test_route_error_detail.py
"""

from __future__ import annotations

import logging
import os
import sys
import types
import unittest
from types import SimpleNamespace
from unittest import mock

_REVIEWER_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REVIEWER_DIR not in sys.path:
    sys.path.insert(0, _REVIEWER_DIR)

from databricks.sdk.service.sql import StatementState  # noqa: E402
from fastapi import FastAPI  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from tests._isolation import IsolatedModules  # noqa: E402

# What a real failure's message can carry: a role, a host, a DSN fragment.
_EXC_TEXT = "password authentication failed for user lakercm-sp host=pg.internal"
_WAREHOUSE_ERROR = "[TABLE_OR_VIEW_NOT_FOUND] secret_catalog.hidden.fact_review"
_CONFIG_ERROR = "SQL Warehouse ID is not configured. Set SQL_WAREHOUSE_ID (wh-internal)"


class _Settings:
    catalog = "test_catalog"
    lakercm_schema = "test_schema"
    endpoint_name = "projects/p/branches/b/endpoints/e"
    databricks_host = "https://example.invalid"
    # Read by services.lakehouse_db at import time (routes -> dependencies).
    auto_verdict_threshold = 0.85
    automated_reviewer_email = "<automated>"
    warehouse_error: Exception | None = None

    def get_warehouse_id(self):
        if self.warehouse_error is not None:
            raise self.warehouse_error
        return "wh-test"


def _install_config_stub() -> _Settings:
    cfg = types.ModuleType("config")
    cfg.settings = _Settings()  # type: ignore[attr-defined]
    sys.modules["config"] = cfg
    return cfg.settings  # type: ignore[attr-defined]


_ISOLATION = IsolatedModules()
admin = None
analytics = None
settings = None


def setUpModule():
    global admin, analytics, settings
    _ISOLATION.start(purge_first_party=True)
    settings = _install_config_stub()
    import routes.admin as stubbed_admin
    import routes.analytics as stubbed_analytics

    admin = stubbed_admin
    analytics = stubbed_analytics


def tearDownModule():
    _ISOLATION.stop()


class _ErrorBodyAsserts(unittest.TestCase):
    def assert_no_exception_text(self, response, status, detail, *secrets):
        self.assertEqual(response.status_code, status, response.text)
        body = response.json()
        self.assertEqual(set(body), {"detail"})
        self.assertIsInstance(body["detail"], str)
        self.assertEqual(body["detail"], detail)
        for text in (*secrets, "RuntimeError", "ValueError", "Traceback"):
            self.assertNotIn(text, response.text)


# ── admin: /api/admin/lakebase/{instance,metrics,events} ─────────────────────


class _FailingDB:
    def _execute_query(self, *_args, **_kwargs):
        raise RuntimeError(_EXC_TEXT)


class TestAdminRoutes(_ErrorBodyAsserts):
    def setUp(self):
        app = FastAPI()
        app.include_router(admin.router, prefix="/api/admin")
        failing_workspace = SimpleNamespace(
            postgres=SimpleNamespace(get_endpoint=self._raise)
        )
        app.dependency_overrides[admin.require_admin] = lambda: "admin@example.com"
        app.dependency_overrides[admin.get_workspace_client] = lambda: failing_workspace
        app.dependency_overrides[admin.get_lakercm_db] = lambda: _FailingDB()
        self.client = TestClient(app)

    @staticmethod
    def _raise(*_args, **_kwargs):
        raise RuntimeError(_EXC_TEXT)

    def _get(self, path):
        with self.assertLogs(admin.logger.name, level="ERROR") as logs:
            response = self.client.get(path)
        # The exception and its traceback stay on the server.
        self.assertIn(_EXC_TEXT, "\n".join(logs.output))
        self.assertIn("Traceback", "\n".join(logs.output))
        return response

    def test_endpoint_lookup_failure_is_502_without_the_exception(self):
        self.assert_no_exception_text(
            self._get("/api/admin/lakebase/instance"),
            502,
            "Lakebase endpoint lookup failed; see the app logs",
            _EXC_TEXT,
        )

    def test_metrics_failure_is_502_without_the_exception(self):
        self.assert_no_exception_text(
            self._get("/api/admin/lakebase/metrics"),
            502,
            "Postgres metrics failed; see the app logs",
            _EXC_TEXT,
        )

    def test_events_failure_is_502_without_the_exception(self):
        self.assert_no_exception_text(
            self._get("/api/admin/lakebase/events?hours=24"),
            502,
            "Events query failed; see the app logs",
            _EXC_TEXT,
        )

    def test_a_bad_hours_value_is_still_fastapis_422(self):
        """The route's input validation is unchanged: out of range is a 422."""
        response = self.client.get("/api/admin/lakebase/events?hours=0")
        self.assertEqual(response.status_code, 422)


# ── analytics: /api/analytics/* ──────────────────────────────────────────────

_ANALYTICS_ROUTES = {
    "/api/analytics/reviewers": "reviewer list",
    "/api/analytics/summary": "analytics summary",
    "/api/analytics/processing-metrics": "processing metrics",
    "/api/analytics/trend": "analytics trend",
    "/api/analytics/recent-reviews": "recent reviews",
}


class _WarehouseClient:
    def __init__(self, raise_exc=None, failed_message=None):
        self._raise_exc = raise_exc
        self._failed_message = failed_message
        self.statement_execution = SimpleNamespace(
            execute_statement=self._execute, get_statement=self._execute
        )

    def _execute(self, *_args, **_kwargs):
        if self._raise_exc is not None:
            raise self._raise_exc
        return SimpleNamespace(
            status=SimpleNamespace(
                state=StatementState.FAILED,
                error=SimpleNamespace(message=self._failed_message),
            ),
            result=None,
            statement_id="stmt-failed",
        )


class TestAnalyticsRoutes(_ErrorBodyAsserts):
    def setUp(self):
        # Production submits with one bounded POST
        # (services/warehouse._submit_statement); here the submit goes to the
        # fake SDK, as before.
        submit = mock.patch.object(
            analytics.warehouse,
            "_submit_statement",
            lambda ws, _timeout, **kw: ws.statement_execution.execute_statement(**kw),
        )
        submit.start()
        self.addCleanup(submit.stop)
        analytics._reviewers_cache["ts"] = 0.0
        analytics._reviewers_cache["values"] = []
        settings.warehouse_error = None
        self.addCleanup(setattr, settings, "warehouse_error", None)

    def _client(self, workspace_client):
        app = FastAPI()
        app.include_router(analytics.router)
        app.dependency_overrides[analytics.get_workspace_client] = (
            lambda: workspace_client
        )
        return TestClient(app)

    def test_an_sdk_exception_is_500_without_its_text(self):
        client = self._client(_WarehouseClient(raise_exc=RuntimeError(_EXC_TEXT)))
        for path, what in _ANALYTICS_ROUTES.items():
            with self.subTest(path=path):
                with self.assertLogs(analytics.logger.name, level="ERROR") as logs:
                    response = client.get(path)
                self.assertIn(_EXC_TEXT, "\n".join(logs.output))
                self.assert_no_exception_text(
                    response,
                    500,
                    f"Failed to get {what}; see the app logs",
                    _EXC_TEXT,
                )

    def test_a_failed_statement_is_500_without_the_warehouse_message(self):
        """The warehouse's own error message names catalogs and tables."""
        client = self._client(_WarehouseClient(failed_message=_WAREHOUSE_ERROR))
        for path in _ANALYTICS_ROUTES:
            with self.subTest(path=path):
                with self.assertLogs(analytics.logger.name, level="ERROR") as logs:
                    response = client.get(path)
                self.assertIn(_WAREHOUSE_ERROR, "\n".join(logs.output))
                self.assert_no_exception_text(
                    response,
                    500,
                    "Warehouse query failed; see the app logs",
                    _WAREHOUSE_ERROR,
                    "secret_catalog",
                )

    def test_a_value_error_is_still_503_without_its_text(self):
        """summary and trend keep their 503 for a ValueError (no warehouse
        configured), with fixed text; the message goes to the log."""
        settings.warehouse_error = ValueError(_CONFIG_ERROR)
        client = self._client(_WarehouseClient())
        for path in ("/api/analytics/summary", "/api/analytics/trend"):
            with self.subTest(path=path):
                with self.assertLogs(analytics.logger.name, level="ERROR") as logs:
                    response = client.get(path)
                self.assertIn(_CONFIG_ERROR, "\n".join(logs.output))
                self.assert_no_exception_text(
                    response,
                    503,
                    "Analytics is unavailable; see the app logs",
                    _CONFIG_ERROR,
                    "wh-internal",
                )

    def test_a_bad_limit_is_still_fastapis_422(self):
        """Input validation is unchanged: limit outside 1-100 is a 422."""
        client = self._client(_WarehouseClient())
        response = client.get("/api/analytics/recent-reviews?limit=0")
        self.assertEqual(response.status_code, 422)


class TestNoExceptionTextInTheSource(unittest.TestCase):
    """A guard on the two files: inside an except block, the bound exception
    may be logged, but never put into an HTTPException or a return value
    (str(e), repr(e), f"{e}", type(e).__name__ all reference it)."""

    def _assert_never_sent(self, path, tree):
        import ast

        for handler in ast.walk(tree):
            if not isinstance(handler, ast.ExceptHandler) or not handler.name:
                continue
            for node in ast.walk(handler):
                is_http_exc = (
                    isinstance(node, ast.Call)
                    and isinstance(node.func, ast.Name)
                    and node.func.id == "HTTPException"
                )
                if not (is_http_exc or isinstance(node, ast.Return)):
                    continue
                for sub in ast.walk(node):
                    if isinstance(sub, ast.Name) and sub.id == handler.name:
                        self.fail(
                            f"{os.path.basename(path)}:{sub.lineno} sends "
                            f"the exception {handler.name!r} to the client"
                        )

    def test_no_http_exception_or_return_uses_the_bound_exception(self):
        import ast

        for module in (admin, analytics):
            path = module.__file__
            self._assert_never_sent(
                path, ast.parse(open(path, encoding="utf-8").read())
            )

    def test_no_route_that_runs_a_warehouse_statement_sends_its_exception(self):
        """Every route that reaches services/warehouse.
        run_statement: all of routes/kg.py, and the review pane's three in
        routes/proposals.py. Its other routes only touch Lakebase."""
        import ast

        routes = os.path.join(_REVIEWER_DIR, "routes")
        kg_path = os.path.join(routes, "kg.py")
        self._assert_never_sent(
            kg_path, ast.parse(open(kg_path, encoding="utf-8").read())
        )
        proposals_path = os.path.join(routes, "proposals.py")
        tree = ast.parse(open(proposals_path, encoding="utf-8").read())
        wanted = {
            "get_document_remediation",
            "get_document_hold_reasons",
            "get_document_fidelity",
        }
        found = [
            node
            for node in tree.body
            if isinstance(node, ast.AsyncFunctionDef) and node.name in wanted
        ]
        self.assertEqual({node.name for node in found}, wanted)
        for node in found:
            with self.subTest(route=node.name):
                self._assert_never_sent(proposals_path, node)


if __name__ == "__main__":
    logging.basicConfig(level=logging.CRITICAL)
    unittest.main()
