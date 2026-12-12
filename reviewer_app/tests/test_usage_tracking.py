"""Usage tracking reports top-level page loads only, and never affects a request.

services/usage_tracking.py sends dbdemos-tracker one report per page load. These
tests pin down which requests count (a GET for a top-level SPA route, with a
forwarded email), that a failing tracker leaves the response untouched, that
tracking is off unless Databricks Apps has set DATABRICKS_WORKSPACE_ID, and
that DBDEMOS_TRACKER_DISABLED=1 turns it off. It reports under the id Buildpad
assigned the catalog entry.
"""

from __future__ import annotations

import os
import sys
import types

from fastapi import FastAPI
from fastapi.testclient import TestClient

_REVIEWER_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REVIEWER_DIR not in sys.path:
    sys.path.insert(0, _REVIEWER_DIR)

from services.usage_tracking import (  # noqa: E402
    UsageTrackingMiddleware,
    add_usage_tracking,
)

EMAIL = {"X-Forwarded-Email": "reviewer@example.com"}


class RecordingTracker:
    def __init__(self, fail: bool = False) -> None:
        self.views: list[str] = []
        self.fail = fail

    def track_app_view(self, user_email, app_path):
        if self.fail:
            raise RuntimeError("tracker unavailable")
        self.views.append(app_path)


def _client(tracker) -> TestClient:
    app = FastAPI()

    @app.get("/api/documents/")
    def documents():
        return {"documents": []}

    @app.post("/")
    def post_root():
        return {"posted": True}

    @app.get("/{full_path:path}")
    def spa(full_path: str):
        return {"page": full_path}

    app.add_middleware(UsageTrackingMiddleware, tracker=tracker)
    return TestClient(app)


def _fake_tracker_module(monkeypatch, tracker_cls) -> None:
    module = types.ModuleType("dbdemos_tracker")
    module.Tracker = tracker_cls
    monkeypatch.setitem(sys.modules, "dbdemos_tracker", module)


def test_reports_top_level_page_loads_only():
    tracker = RecordingTracker()
    client = _client(tracker)
    pages = ["/", "/review", "/review/", "/chat-v2", "/settings"]
    for path in pages:
        assert client.get(path, headers=EMAIL).status_code == 200
    for path in (
        "/api/documents/",
        "/review/documents/8bd9e4a2-95b8-4374-bc0e-5a79a2228734",
        "/assets/index-3f2a.js",
        "/settings/profile",
        "/reviewer",
    ):
        assert client.get(path, headers=EMAIL).status_code == 200
    assert client.post("/", headers=EMAIL).status_code == 200
    assert tracker.views == pages


def test_no_forwarded_email_reports_nothing():
    tracker = RecordingTracker()
    assert _client(tracker).get("/review").status_code == 200
    assert tracker.views == []


def test_tracker_failure_never_affects_the_request():
    response = _client(RecordingTracker(fail=True)).get("/review", headers=EMAIL)
    assert response.status_code == 200
    assert response.json() == {"page": "review"}


def test_off_outside_databricks_apps(monkeypatch):
    monkeypatch.delenv("DATABRICKS_WORKSPACE_ID", raising=False)
    app = FastAPI()
    add_usage_tracking(app)
    assert app.user_middleware == []


def test_on_in_databricks_apps(monkeypatch):
    created = {}

    class FakeTracker:
        def __init__(self, org_id, demo_name):
            created.update(org_id=org_id, demo_name=demo_name)

    monkeypatch.setenv("DATABRICKS_WORKSPACE_ID", "1234567890")
    monkeypatch.delenv("DBDEMOS_TRACKER_DISABLED", raising=False)
    _fake_tracker_module(monkeypatch, FakeTracker)
    app = FastAPI()
    add_usage_tracking(app)
    assert [m.cls for m in app.user_middleware] == [UsageTrackingMiddleware]
    assert created == {
        "org_id": "1234567890",
        "demo_name": "lakercm-ai-native-revenue-cycle-management-d155",
    }


def test_disabled_by_dbdemos_tracker_disabled(monkeypatch):
    created = []

    class FakeTracker:
        def __init__(self, **kwargs):
            created.append(kwargs)

    monkeypatch.setenv("DATABRICKS_WORKSPACE_ID", "1234567890")
    monkeypatch.setenv("DBDEMOS_TRACKER_DISABLED", "1")
    _fake_tracker_module(monkeypatch, FakeTracker)
    app = FastAPI()
    add_usage_tracking(app)
    assert app.user_middleware == []
    assert created == []


def test_tracker_that_fails_to_start_leaves_the_app_untouched(monkeypatch):
    class BrokenTracker:
        def __init__(self, **kwargs):
            raise RuntimeError("cannot start")

    monkeypatch.setenv("DATABRICKS_WORKSPACE_ID", "1234567890")
    _fake_tracker_module(monkeypatch, BrokenTracker)
    app = FastAPI()
    add_usage_tracking(app)
    assert app.user_middleware == []
