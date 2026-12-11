"""A failed admin sessions lookup never sends exception text to the client.

GET /api/admin/lakebase/sessions answers `{available: false, reason, sessions}`
when its pg_stat_activity query fails. `reason` used to be the exception's type
and message (services/admin_queries.py kept the last failure in a module-level
dict for it), so a Postgres or driver error naming a host, a role or a SQL
statement reached the admin page. Now:
  - the status is still 200 and the body keeps its three keys and types;
  - `reason` is the fixed SESSIONS_LOOKUP_FAILED_REASON text;
  - no exception text, exception type name or traceback is in the body;
  - the exception and its traceback are in the server log, with the request
    context (the route and the `interesting` flag);
  - no module-level state keeps a failed query's text for a later response.

Run from reviewer_app/:  python3 -m pytest tests/test_admin_sessions_reason.py
"""

from __future__ import annotations

import os
import sys
import types
import unittest
from datetime import datetime, timezone

_REVIEWER_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REVIEWER_DIR not in sys.path:
    sys.path.insert(0, _REVIEWER_DIR)

from fastapi import FastAPI  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from tests._isolation import IsolatedModules  # noqa: E402

# What a real failure's message can carry: a role, a host, a DSN fragment.
_EXC_TEXT = "password authentication failed for user lakercm-sp host=pg.internal"
_FIXED_REASON = "session lookup failed; see the app logs"


class _Settings:
    catalog = "test_catalog"
    lakercm_schema = "test_schema"
    endpoint_name = "projects/p/branches/b/endpoints/e"
    databricks_host = "https://example.invalid"
    # Read by services.lakehouse_db at import time (routes -> dependencies).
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
admin_queries = None


def setUpModule():
    global admin, admin_queries
    _ISOLATION.start(purge_first_party=True)
    _install_config_stub()
    import routes.admin as stubbed_admin
    import services.admin_queries as stubbed_queries

    admin = stubbed_admin
    admin_queries = stubbed_queries


def tearDownModule():
    _ISOLATION.stop()


class _FailingDB:
    def __init__(self, exc: Exception | None = None):
        self.exc = exc or RuntimeError(_EXC_TEXT)
        self.calls: list[str] = []

    def _execute_query(self, sql, *_args, **_kwargs):
        self.calls.append(sql)
        raise self.exc


class _RowsDB:
    def __init__(self, rows):
        self.rows = rows

    def _execute_query(self, *_args, **_kwargs):
        return self.rows


def _client(db) -> TestClient:
    app = FastAPI()
    app.include_router(admin.router, prefix="/api/admin")
    app.dependency_overrides[admin.require_admin] = lambda: "admin@example.com"
    app.dependency_overrides[admin.get_lakercm_db] = lambda: db
    return TestClient(app)


class TestSessionsLookupFailure(unittest.TestCase):
    def _get_failing(self, path, db=None):
        db = db or _FailingDB()
        with self.assertLogs(admin_queries.logger.name, level="ERROR") as logs:
            response = _client(db).get(path)
        return response, "\n".join(logs.output), db

    def assert_fixed_reason(self, response, *secrets):
        self.assertEqual(response.status_code, 200, response.text)
        body = response.json()
        # The shape the admin page reads (AdminPage.jsx SessionsSection).
        self.assertEqual(set(body), {"available", "reason", "sessions"})
        self.assertIs(body["available"], False)
        self.assertIsInstance(body["reason"], str)
        self.assertEqual(body["reason"], _FIXED_REASON)
        self.assertEqual(body["sessions"], [])
        for text in (*secrets, "RuntimeError", "Error:", "Traceback"):
            self.assertNotIn(text, response.text)

    def test_the_reason_is_the_fixed_text_not_the_exception(self):
        response, _, _ = self._get_failing("/api/admin/lakebase/sessions")
        self.assert_fixed_reason(response, _EXC_TEXT, "pg.internal", "lakercm-sp")

    def test_the_full_pool_view_fails_the_same_way(self):
        response, _, db = self._get_failing(
            "/api/admin/lakebase/sessions?interesting=false"
        )
        self.assert_fixed_reason(response, _EXC_TEXT)
        # interesting=false is the other SQL (no state filter).
        self.assertNotIn("idle in transaction", db.calls[0])

    def test_the_exception_and_its_context_go_to_the_server_log(self):
        for flag, expected in (
            ("true", "interesting=True"),
            ("false", "interesting=False"),
        ):
            with self.subTest(interesting=flag):
                _, log, _ = self._get_failing(
                    f"/api/admin/lakebase/sessions?interesting={flag}"
                )
                self.assertIn(_EXC_TEXT, log)
                self.assertIn("Traceback", log)
                self.assertIn("/api/admin/lakebase/sessions", log)
                self.assertIn(expected, log)

    def test_other_exception_types_get_the_same_text(self):
        # SQL and type names a driver error can carry.
        for exc in (
            PermissionError("permission denied for view pg_stat_activity"),
            ValueError('syntax error at or near "SELECT pid"'),
            ConnectionError("could not connect to server: ep-abc.database.cloud"),
        ):
            with self.subTest(exc=type(exc).__name__):
                response, log, _ = self._get_failing(
                    "/api/admin/lakebase/sessions", _FailingDB(exc)
                )
                self.assert_fixed_reason(response, str(exc), type(exc).__name__)
                self.assertIn(str(exc), log)

    def test_an_earlier_failed_query_does_not_reach_a_later_response(self):
        # Another helper's failure (the /metrics WAL read) used to leave its
        # text in module state for the next sessions failure to return.
        earlier = "relation pg_stat_wal does not exist on host=wal.internal"
        self.assertIsNone(
            admin_queries.get_wal_stats(_FailingDB(RuntimeError(earlier)))
        )
        for name, value in vars(admin_queries).items():
            if isinstance(value, (dict, list, str)):
                self.assertNotIn(earlier, repr(value), name)
        response, _, _ = self._get_failing("/api/admin/lakebase/sessions")
        self.assert_fixed_reason(response, earlier, _EXC_TEXT)

    def test_the_fixed_text_is_the_module_constant(self):
        self.assertEqual(admin_queries.SESSIONS_LOOKUP_FAILED_REASON, _FIXED_REASON)


class TestSessionsSuccessUnchanged(unittest.TestCase):
    def test_rows_come_back_in_the_same_shape(self):
        started = datetime(2026, 12, 8, 1, 0, 0, tzinfo=timezone.utc)
        row = {
            "pid": 4242,
            "usename": "lakercm_app",
            "application_name": "reviewer",
            "state": "active",
            "wait_event_type": "Lock",
            "wait_event": "relation",
            "query_start": started,
            "state_change": started,
            "duration_seconds": 12.5,
            "state_age_seconds": 3.0,
            "query": "SELECT 1",
        }
        response = _client(_RowsDB([row])).get("/api/admin/lakebase/sessions")
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(
            response.json(),
            {
                "available": True,
                "sessions": [
                    {
                        "pid": 4242,
                        "user": "lakercm_app",
                        "app": "reviewer",
                        "state": "active",
                        "wait": "Lock:relation",
                        "wait_event_type": "Lock",
                        "query_start": started.isoformat(),
                        "state_change": started.isoformat(),
                        "duration_seconds": 12.5,
                        "state_age_seconds": 3.0,
                        "query": "SELECT 1",
                    }
                ],
            },
        )

    def test_no_rows_is_an_empty_available_list(self):
        response = _client(_RowsDB([])).get("/api/admin/lakebase/sessions")
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(response.json(), {"available": True, "sessions": []})


class TestOtherHelpersKeepTheirFixedReasons(unittest.TestCase):
    """Pinned so the shared query path stays as it was."""

    def test_optional_views_still_answer_their_own_text(self):
        db = _FailingDB()
        cases = (
            (
                admin_queries.get_slow_queries,
                "pg_stat_statements not enabled or no permission",
            ),
            (admin_queries.get_top_tables, "permission denied"),
            (admin_queries.get_replication, "permission denied"),
            (admin_queries.get_index_stats, "permission denied"),
        )
        for helper, reason in cases:
            with self.subTest(helper=helper.__name__):
                with self.assertLogs(
                    admin_queries.logger.name, level="WARNING"
                ) as logs:
                    out = helper(db)
                self.assertIs(out["available"], False)
                self.assertEqual(out["reason"], reason)
                # Still a WARN line with the text, no traceback.
                self.assertEqual([r.levelname for r in logs.records], ["WARNING"])
                self.assertIn(_EXC_TEXT, logs.output[0])


if __name__ == "__main__":
    unittest.main()
