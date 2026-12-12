"""/api/admin/health shows the pooled connections' statement_timeout.

The pool's configure sets each new connection's session statement_timeout to
the request bound (services/lakehouse_db.py). The lakebase_postgres component's
detail now reads it back through a pooled connection, "statement_timeout=5s",
so a deploy can show the bound took effect on Lakebase. It doesn't change the
component's `ok`, and a failed read gets fixed text (no exception text in
a response), with the exception in the server log.

Run from reviewer_app/:  python3 -m pytest tests/test_admin_health_statement_timeout.py
"""

from __future__ import annotations

import os
import sys
import types
import unittest

_REVIEWER_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REVIEWER_DIR not in sys.path:
    sys.path.insert(0, _REVIEWER_DIR)

from fastapi import FastAPI  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from tests._isolation import IsolatedModules  # noqa: E402

_EXC_TEXT = "connection to pg.internal failed for role lakercm-sp"


class _Settings:
    catalog = "test_catalog"
    lakercm_schema = "test_schema"
    endpoint_name = "projects/p/branches/b/endpoints/e"
    databricks_host = "https://example.invalid"
    auto_verdict_threshold = 0.85
    automated_reviewer_email = "<automated>"

    def get_warehouse_id(self):
        return "wh-test"


def _install_config_stub() -> None:
    cfg = types.ModuleType("config")
    cfg.settings = _Settings()  # type: ignore[attr-defined]
    sys.modules["config"] = cfg


_ISOLATION = IsolatedModules()
admin = None


def setUpModule():
    global admin
    _ISOLATION.start(purge_first_party=True)
    _install_config_stub()
    import routes.admin as stubbed_admin

    admin = stubbed_admin


def tearDownModule():
    _ISOLATION.stop()


class _DB:
    def __init__(self, *, healthy=True, timeout="5s", show_error=None):
        self.healthy = healthy
        self.timeout = timeout
        self.show_error = show_error
        self.show_calls = 0

    def health_check(self):
        return self.healthy

    def session_statement_timeout(self):
        self.show_calls += 1
        if self.show_error is not None:
            raise self.show_error
        return self.timeout


def _component(db) -> dict:
    app = FastAPI()
    app.include_router(admin.router, prefix="/api/admin")
    app.dependency_overrides[admin.require_admin] = lambda: "admin@example.com"
    app.dependency_overrides[admin.get_lakercm_db] = lambda: db
    app.dependency_overrides[admin.get_workspace_client] = (
        lambda: types.SimpleNamespace(
            current_user=types.SimpleNamespace(me=lambda: None)
        )
    )
    response = TestClient(app).get("/api/admin/health")
    assert response.status_code == 200, response.text
    (component,) = [
        c for c in response.json()["components"] if c["name"] == "lakebase_postgres"
    ]
    return component, response.text


class AdminHealthStatementTimeoutTests(unittest.TestCase):
    def test_a_healthy_pool_shows_its_statement_timeout(self):
        component, _ = _component(_DB(timeout="5s"))
        self.assertIs(component["ok"], True)
        self.assertEqual(component["detail"], "statement_timeout=5s")

    def test_an_unhealthy_pool_keeps_its_detail_and_isn_t_asked(self):
        db = _DB(healthy=False)
        component, _ = _component(db)
        self.assertIs(component["ok"], False)
        self.assertEqual(component["detail"], "health_check returned False")
        self.assertEqual(db.show_calls, 0)

    def test_a_failed_read_is_fixed_text_and_stays_ok(self):
        with self.assertLogs(admin.logger.name, level="WARNING") as logs:
            component, body = _component(_DB(show_error=RuntimeError(_EXC_TEXT)))
        self.assertIs(component["ok"], True)
        self.assertEqual(component["detail"], admin.STATEMENT_TIMEOUT_UNREAD_DETAIL)
        for text in (_EXC_TEXT, "pg.internal", "RuntimeError", "Traceback"):
            self.assertNotIn(text, body)
        self.assertIn(_EXC_TEXT, "\n".join(logs.output))


if __name__ == "__main__":
    unittest.main()
