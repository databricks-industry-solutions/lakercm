"""The reviewer's preview-only warehouse fault switch.

LAKERCM_PREVIEW_WAREHOUSE_FAULT=slow (services/preview_warehouse_fault.py)
swaps the one statement behind /api/analytics/processing-metrics for a fixed
SELECT that can't finish, so the statement deadline can be seen live on a
preview slot. These tests pin:
  - it's off by default, and honoured only when DATABRICKS_APP_NAME is
    lakercm-pv1..pv3: the real dev, staging and prod names (read from the
    bundle targets) and near misses ignore it, with a WARNING;
  - an unknown value is ignored with a WARNING;
  - only that one statement changes: every other analytics statement is the
    same with the switch on, and the slow one carries no user input;
  - with the switch on, the route answers the deadline's 504 and cancels the
    statement once;
  - the bundle wiring: the variable defaults to "none", app.yml carries it to
    the env var, no target sets it, and nothing sets DATABRICKS_APP_NAME.

Run from reviewer_app/ as the working directory:
  python3 -m pytest tests/test_preview_warehouse_fault.py
"""

from __future__ import annotations

import asyncio
import importlib
import importlib.util
import os
import pathlib
import sys
import threading
import types
import unittest
from types import SimpleNamespace
from unittest import mock

_REVIEWER_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REVIEWER_DIR not in sys.path:
    sys.path.insert(0, _REVIEWER_DIR)

from tests._isolation import IsolatedModules  # noqa: E402

_REPO = pathlib.Path(_REVIEWER_DIR).parent
_HAVE_DEPS = all(
    importlib.util.find_spec(m) is not None
    for m in ("databricks.sdk", "requests", "fastapi", "yaml")
)
_ISOLATION = IsolatedModules()
pwf = None
analytics = None
warehouse = None
sql = None

_LOGGER = "services.preview_warehouse_fault"
_SLOTS = ("lakercm-pv1", "lakercm-pv2", "lakercm-pv3")
# Names one character away from a slot's reviewer app, and the agent's slots.
_NEAR_MISSES = (
    "lakercm-pv0",
    "lakercm-pv4",
    "lakercm-pv12",
    "lakercm-pv1-dev",
    "dev-lakercm-pv1",
    "xlakercm-pv1",
    "lakercm-pv1\n",
    " lakercm-pv1",
    "LAKERCM-PV1",
    "lakercm-agent-pv1",
    "",
)


def _yaml(path: pathlib.Path):
    import yaml

    return yaml.safe_load(path.read_text()) or {}


def _target_app_names() -> dict[str, str]:
    """The reviewer app name of each shared target (dev, staging, prod)."""
    targets = _yaml(_REPO / "bundles" / "_shared" / "targets.yml")["targets"]
    return {
        name: (t.get("variables") or {}).get("app_name") for name, t in targets.items()
    }


def _install_config_stub() -> None:
    """The settings routes.analytics reads (the real config reads deployment
    env at import time); the same stub as test_analytics_routes.py."""
    cfg = types.ModuleType("config")

    class _Settings:
        catalog = "test_catalog"
        lakercm_schema = "test_schema"
        auto_verdict_threshold = 0.85
        automated_reviewer_email = "<automated>"

        def get_warehouse_id(self):
            return "wh-test"

    cfg.settings = _Settings()  # type: ignore[attr-defined]
    sys.modules["config"] = cfg


def setUpModule():
    global pwf, analytics, warehouse, sql
    if not _HAVE_DEPS:
        return
    _ISOLATION.start(purge_first_party=True)
    _install_config_stub()
    pwf = importlib.import_module("services.preview_warehouse_fault")
    analytics = importlib.import_module("routes.analytics")
    warehouse = importlib.import_module("services.warehouse")
    sql = importlib.import_module("databricks.sdk.service.sql")


def tearDownModule():
    _ISOLATION.stop()


def _env(fault, app_name):
    env = {}
    if fault is not None:
        env[pwf.ENV_FAULT] = fault
    if app_name is not None:
        env[pwf.ENV_APP_NAME] = app_name
    return env


@unittest.skipUnless(_HAVE_DEPS, "reviewer app dependencies not installed")
class TestTheGate(unittest.TestCase):
    def setUp(self):
        pwf._warned.clear()

    def test_off_by_default(self):
        for fault in (None, "", "none", "  none \n"):
            for app in _SLOTS:
                with self.subTest(fault=fault, app=app):
                    self.assertIsNone(pwf.active_fault(_env(fault, app)))

    def test_slow_on_each_slot(self):
        for app in _SLOTS:
            with self.subTest(app=app):
                self.assertEqual(pwf.active_fault(_env("slow", app)), "slow")

    def test_the_dev_staging_and_prod_names_ignore_it(self):
        names = _target_app_names()
        self.assertEqual(
            {k: names.get(k) for k in ("dev", "staging", "prod")},
            {"dev": "lakercm-dev", "staging": "lakercm-staging", "prod": "lakercm"},
        )
        for target, app in names.items():
            with self.subTest(target=target, app=app):
                with self.assertLogs(_LOGGER, "WARNING") as logs:
                    self.assertIsNone(pwf.active_fault(_env("slow", app)))
                self.assertIn("ignored", logs.output[0])
                self.assertIn("lakercm-pv1..pv3", logs.output[0])

    def test_near_misses_and_no_name_ignore_it(self):
        for app in (*_NEAR_MISSES, None):
            with self.subTest(app=app):
                self.assertIsNone(pwf.active_fault(_env("slow", app)))

    def test_an_unknown_value_is_ignored_with_a_warning(self):
        for bad in ("SLOW", "fast", "slow;none", "slow none", "startup"):
            with self.subTest(bad=bad):
                with self.assertLogs(_LOGGER, "WARNING") as logs:
                    self.assertIsNone(pwf.active_fault(_env(bad, "lakercm-pv1")))
                self.assertIn("not one of slow", logs.output[0])

    def test_one_warning_per_setting_not_one_per_request(self):
        with self.assertLogs(_LOGGER, "WARNING") as logs:
            for _ in range(5):
                pwf.active_fault(_env("slow", "lakercm-dev"))
        self.assertEqual(len(logs.output), 1)

    def test_the_gate_reads_the_process_environment(self):
        with mock.patch.dict(
            os.environ, {pwf.ENV_FAULT: "slow", pwf.ENV_APP_NAME: "lakercm-pv2"}
        ):
            self.assertEqual(pwf.active_fault(), "slow")
        with mock.patch.dict(
            os.environ, {pwf.ENV_FAULT: "slow", pwf.ENV_APP_NAME: "lakercm-dev"}
        ):
            self.assertIsNone(pwf.active_fault())


class _Client:
    """WorkspaceClient stand-in: records each statement and answers in turn."""

    def __init__(self, responses):
        self._responses = list(responses)
        self.statements = []
        self.tags = []
        self.statement_execution = SimpleNamespace(execute_statement=self._submit)
        self.config = SimpleNamespace(
            host="https://workspace.example",
            workspace_id=None,
            _header_factory=lambda: {"Authorization": "Bearer boot"},
        )

    def _submit(self, **kwargs):
        self.statements.append(kwargs["statement"])
        self.tags.append(kwargs.get("query_tags"))
        return self._responses.pop(0)


def _done(columns=("n",), rows=()):
    return SimpleNamespace(
        statement_id="st-ok",
        status=SimpleNamespace(state=sql.StatementState.SUCCEEDED, error=None),
        result=SimpleNamespace(data_array=list(rows), row_count=len(rows)),
        manifest=SimpleNamespace(
            schema=SimpleNamespace(columns=[SimpleNamespace(name=c) for c in columns])
        ),
    )


def _running(statement_id="st-slow"):
    return SimpleNamespace(
        statement_id=statement_id,
        status=SimpleNamespace(state=sql.StatementState.RUNNING, error=None),
        result=None,
        manifest=None,
    )


def _via_fake_sdk(test):
    """Production submits with one bounded POST
    (warehouse._submit_statement); here the submit goes to the fake SDK."""
    patch = mock.patch.object(
        warehouse,
        "_submit_statement",
        lambda ws, _timeout, **kw: ws.statement_execution.execute_statement(**kw),
    )
    patch.start()
    test.addCleanup(patch.stop)


def _every_route(client):
    """Each analytics route once, unfiltered; returns the statements sent."""
    analytics._reviewers_cache["ts"] = 0.0
    analytics._reviewers_cache["values"] = []
    asyncio.run(analytics.get_reviewer_list(workspace_client=client))
    asyncio.run(analytics.get_analytics_summary(reviewer=None, workspace_client=client))
    asyncio.run(analytics.get_processing_metrics(workspace_client=client))
    asyncio.run(analytics.get_analytics_trend(reviewer=None, workspace_client=client))
    asyncio.run(
        analytics.get_recent_reviews(
            reviewer=None,
            verdict=None,
            date_from=None,
            date_to=None,
            search=None,
            include_automated=False,
            limit=20,
            offset=0,
            workspace_client=client,
        )
    )
    return client.statements


@unittest.skipUnless(_HAVE_DEPS, "reviewer app dependencies not installed")
class TestOnlyTheOneStatement(unittest.TestCase):
    def setUp(self):
        pwf._warned.clear()
        _via_fake_sdk(self)

    def _statements(self, environ):
        client = _Client([_done() for _ in range(5)])
        with mock.patch.dict(os.environ, environ, clear=False):
            return _every_route(client)

    def test_only_processing_metrics_changes_and_only_on_a_slot(self):
        off = self._statements({pwf.ENV_FAULT: "none", pwf.ENV_APP_NAME: "lakercm-pv1"})
        on = self._statements({pwf.ENV_FAULT: "slow", pwf.ENV_APP_NAME: "lakercm-pv1"})
        dev = self._statements({pwf.ENV_FAULT: "slow", pwf.ENV_APP_NAME: "lakercm-dev"})
        self.assertEqual(len(off), 5)
        self.assertEqual(dev, off, "the switch changed a statement off a slot")
        changed = [i for i, (a, b) in enumerate(zip(off, on)) if a != b]
        self.assertEqual(changed, [2], "only the processing-metrics statement")
        self.assertEqual(on[2], pwf.SLOW_STATEMENT)
        self.assertIn("fact_document_processing", off[2])

    def test_the_slow_statement_is_fixed_and_reads_no_table(self):
        self.assertEqual(
            pwf.SLOW_STATEMENT,
            "SELECT sum(hash(a.id, b.id)) AS n "
            "FROM range(1000000) a CROSS JOIN range(1000000) b",
        )
        self.assertNotIn(":", pwf.SLOW_STATEMENT)  # no parameter marker
        self.assertNotIn("test_catalog", pwf.SLOW_STATEMENT)

    def test_only_routes_analytics_uses_the_switch(self):
        skip = {"tests", "node_modules", ".venv", "frontend"}
        users = sorted(
            str(p.relative_to(_REPO))
            for p in pathlib.Path(_REVIEWER_DIR).rglob("*.py")
            if not skip & set(p.parts)
            and p.name != "preview_warehouse_fault.py"
            and "preview_warehouse_fault"
            in p.read_text(encoding="utf-8", errors="replace")
        )
        self.assertEqual(users, ["reviewer_app/routes/analytics.py"])
        source = (pathlib.Path(_REVIEWER_DIR) / "routes" / "analytics.py").read_text()
        self.assertEqual(
            source.count("preview_warehouse_fault.processing_metrics_statement("), 1
        )
        self.assertEqual(source.count("preview_warehouse_fault.active_fault"), 0)


@unittest.skipUnless(_HAVE_DEPS, "reviewer app dependencies not installed")
class TestTheRouteTimesOut(unittest.TestCase):
    """The live proof's shape, offline: 504 at the deadline, one cancel."""

    def setUp(self):
        pwf._warned.clear()
        _via_fake_sdk(self)

    def test_processing_metrics_answers_504_and_cancels_once(self):
        from fastapi import HTTPException

        posts = []
        posted = threading.Event()

        def record_post(url, **_kw):
            posts.append(url)
            posted.set()
            return SimpleNamespace(status_code=200)

        client = _Client([_running()])
        with (
            mock.patch.dict(
                os.environ, {pwf.ENV_FAULT: "slow", pwf.ENV_APP_NAME: "lakercm-pv1"}
            ),
            mock.patch.object(warehouse, "INTERACTIVE_DEADLINE_S", 0.3),
            mock.patch.object(warehouse, "_default_deadline_s", 0.3),
            mock.patch.object(warehouse, "_POLL_INTERVAL_S", 0.02),
            mock.patch.object(warehouse, "_fetch_statement", lambda *_a: _running()),
            mock.patch.object(warehouse.requests, "post", record_post),
        ):
            with self.assertRaises(HTTPException) as ctx:
                asyncio.run(analytics.get_processing_metrics(workspace_client=client))
            self.assertTrue(posted.wait(2))
        self.assertEqual(ctx.exception.status_code, 504)
        self.assertEqual(ctx.exception.detail, "Warehouse query timed out")
        self.assertEqual(client.statements, [pwf.SLOW_STATEMENT])
        self.assertEqual(
            posts, ["https://workspace.example/api/2.0/sql/statements/st-slow/cancel"]
        )
        # The app's own tags, so it can be found in system.query.history.
        if warehouse.QueryTag is not None:
            tags = {t.key: t.value for t in client.tags[0]}
            self.assertEqual(tags, {"app": "lakercm-reviewer", "path": "analytics"})


@unittest.skipUnless(_HAVE_DEPS, "reviewer app dependencies not installed")
class TestTheBundleWiring(unittest.TestCase):
    def test_the_variable_defaults_to_off_and_reaches_the_env_var(self):
        variables = _yaml(_REPO / "bundles" / "_shared" / "variables.yml")
        self.assertEqual(
            variables["variables"]["reviewer_preview_fault"]["default"], "none"
        )
        doc = _yaml(_REPO / "bundles" / "apps" / "resources" / "app.yml")
        env = doc["resources"]["apps"]["lakercm_app"]["config"]["env"]
        entries = [e for e in env if e["name"] == pwf.ENV_FAULT]
        self.assertEqual(
            entries,
            [{"name": pwf.ENV_FAULT, "value": "${var.reviewer_preview_fault}"}],
        )
        self.assertNotIn(pwf.ENV_APP_NAME, [e["name"] for e in env])

    def test_the_reviewer_s_app_yaml_sets_neither(self):
        names = [
            e.get("name")
            for e in _yaml(pathlib.Path(_REVIEWER_DIR) / "app.yaml").get("env") or []
        ]
        self.assertNotIn(pwf.ENV_APP_NAME, names)
        self.assertNotIn(pwf.ENV_FAULT, names)

    def test_no_target_sets_the_variable(self):
        files = sorted(
            [
                *(_REPO / "bundles").glob("*/databricks.yml"),
                _REPO / "bundles" / "_shared" / "targets.yml",
            ]
        )
        seen = set()
        for path in files:
            for name, target in (_yaml(path).get("targets") or {}).items():
                seen.add(name)
                with self.subTest(path=str(path.relative_to(_REPO)), target=name):
                    self.assertNotIn(
                        "reviewer_preview_fault", (target or {}).get("variables") or {}
                    )
        self.assertTrue({"dev", "staging", "prod", *("pv1", "pv2", "pv3")} <= seen)


if __name__ == "__main__":
    unittest.main()
