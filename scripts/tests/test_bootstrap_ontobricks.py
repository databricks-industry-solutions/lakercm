"""bootstrap_ontobricks.py waits for the app itself before it judges the registry.

Right after a roll, `bundle run` reports the app started while its server is
still starting, and the Apps gateway answers every path with its own 502 page.
Step 3 used to read that as an uninitialised registry and fail the deploy.

Run from the repo root:
  python3 -m pytest scripts/tests/test_bootstrap_ontobricks.py
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import bootstrap_ontobricks as B  # noqa: E402

GATEWAY_502 = (
    502,
    "<!DOCTYPE html><html><head><title>Databricks App - 502 Bad Gateway</title>"
    "</head><body>...</body></html>",
)


class FakeApp:
    def __init__(self, answers):
        self.answers = list(answers)
        self.calls = []

    def call(self, method, path, body=None):
        self.calls.append((method, path))
        return self.answers.pop(0) if len(self.answers) > 1 else self.answers[0]


class FakeClock:
    def __init__(self):
        self.now = 1000.0
        self.slept = []

    def time(self):
        return self.now

    def sleep(self, seconds):
        self.slept.append(seconds)
        self.now += seconds


class TestAppIsStarting(unittest.TestCase):
    def test_the_gateway_page_means_the_app_is_starting(self):
        self.assertTrue(B.app_is_starting(*GATEWAY_502))
        self.assertTrue(B.app_is_starting(503, GATEWAY_502[1]))

    def test_a_failed_connection_means_the_app_is_starting(self):
        self.assertTrue(B.app_is_starting(0, "Connection refused"))

    def test_the_apps_own_answers_do_not(self):
        # The app's own 502, for an uninitialised registry, is what step 3
        # must still see and act on.
        self.assertFalse(B.app_is_starting(502, {"detail": "registry not ready"}))
        self.assertFalse(B.app_is_starting(502, "Bad Gateway"))
        self.assertFalse(B.app_is_starting(200, "<html>OntoBricks</html>"))
        self.assertFalse(B.app_is_starting(403, {"detail": "PermissionDenied"}))


class TestWaitForApp(unittest.TestCase):
    def test_waits_through_the_gateway_page_until_the_app_answers(self):
        clock = FakeClock()
        app = FakeApp([GATEWAY_502, (0, "Connection refused"), (200, "<html></html>")])
        ok = B.wait_for_app(
            app, timeout=60, interval=5, sleep=clock.sleep, clock=clock.time
        )
        self.assertTrue(ok)
        self.assertEqual(clock.slept, [5, 5])
        self.assertEqual(app.calls, [("GET", "/")] * 3)

    def test_returns_at_once_when_the_app_is_up(self):
        clock = FakeClock()
        app = FakeApp([(502, {"detail": "registry not ready"})])
        self.assertTrue(
            B.wait_for_app(
                app, timeout=60, interval=5, sleep=clock.sleep, clock=clock.time
            )
        )
        self.assertEqual(clock.slept, [])

    def test_gives_up_at_the_deadline(self):
        clock = FakeClock()
        app = FakeApp([GATEWAY_502])
        ok = B.wait_for_app(
            app, timeout=15, interval=5, sleep=clock.sleep, clock=clock.time
        )
        self.assertFalse(ok)
        self.assertEqual(sum(clock.slept), 15)
        self.assertEqual(len(app.calls), 4)


class RecordingClient:
    """A WorkspaceClient stand-in whose api_client records every call."""

    def __init__(self, fail_on: str = ""):
        self.calls = []
        self.fail_on = fail_on
        self.api_client = self

    def do(self, method, path, body=None):
        self.calls.append((method, path, body))
        if self.fail_on and self.fail_on in path:
            raise RuntimeError("TABLE_DOES_NOT_EXIST")
        return {}


class TestGoldSourceGrants(unittest.TestCase):
    """The graph build reads lakercm as the app SP, and account users
    no longer have the schema-wide SELECT it used to ride on."""

    SP = "11111111-2222-3333-4444-555555555555"

    def test_use_schema_on_the_gold_schema_and_select_on_each_source(self):
        grants = B.gold_source_grants("cat", "lakercm", self.SP)
        self.assertEqual(
            grants[0],
            (
                "/api/2.1/unity-catalog/permissions/schema/cat.lakercm",
                {"changes": [{"principal": self.SP, "add": ["USE_SCHEMA"]}]},
            ),
        )
        tables = {
            path.rsplit("/", 1)[1]: body["changes"][0]["add"]
            for path, body in grants[1:]
        }
        self.assertEqual(
            tables,
            {f"cat.lakercm.{t}": ["SELECT"] for t in B.SOURCE_TABLES},
        )

    def test_nothing_schema_wide_beyond_use_schema(self):
        for path, body in B.gold_source_grants("cat", "lakercm", self.SP):
            if "/permissions/schema/" in path:
                self.assertEqual(body["changes"][0]["add"], ["USE_SCHEMA"])
            for change in body["changes"]:
                self.assertEqual(change["principal"], self.SP)
                self.assertFalse(
                    set(change["add"]) & {"ALL_PRIVILEGES", "MANAGE", "MODIFY"}
                )

    def test_it_patches_additively(self):
        w = RecordingClient()
        self.assertEqual(B.grant_gold_sources(w, "cat", "lakercm", self.SP, False), [])
        self.assertEqual({m for m, _p, _b in w.calls}, {"PATCH"})
        self.assertEqual(len(w.calls), 1 + len(B.SOURCE_TABLES))

    def test_check_mode_changes_nothing(self):
        w = RecordingClient()
        self.assertEqual(B.grant_gold_sources(w, "cat", "lakercm", self.SP, True), [])
        self.assertEqual(w.calls, [])

    def test_a_failed_grant_is_an_error_not_a_crash_and_the_rest_still_run(self):
        w = RecordingClient(fail_on="ref_carc")
        errors = B.grant_gold_sources(w, "cat", "lakercm", self.SP, False)
        self.assertEqual(len(errors), 1)
        self.assertIn("cat.lakercm.ref_carc", errors[0])
        self.assertEqual(len(w.calls), 1 + len(B.SOURCE_TABLES))


class TestMainGrantsBeforeTheBuild(unittest.TestCase):
    def _main(self, grant_errors):
        from types import SimpleNamespace
        from unittest import mock

        try:
            import databricks.sdk  # noqa: F401
        except ImportError:
            self.skipTest("databricks-sdk not installed")
        order = mock.Mock()
        order.gold.return_value = grant_errors
        order.overgrant.return_value = []
        order.wait.return_value = True
        order.registry.return_value = True
        order.build.return_value = []
        app = SimpleNamespace(
            service_principal_client_id="sp-1",
            url="https://ontobricks.example",
            compute_status=SimpleNamespace(state="ACTIVE"),
        )
        w = mock.Mock()
        w.apps.get.return_value = app
        argv = ["bootstrap_ontobricks.py", "--catalog", "cat", "--schema", "lakercm"]
        argv += ["--app-name", "lakercm-ontobricks-dev"]
        with (
            mock.patch.object(sys, "argv", argv),
            mock.patch("databricks.sdk.WorkspaceClient", return_value=w),
            mock.patch.object(B, "grant_app_self_manage"),
            mock.patch.object(B, "grant_registry_privileges"),
            mock.patch.object(B, "grant_gold_sources", order.gold),
            mock.patch.object(B, "assert_no_catalog_over_grant", order.overgrant),
            mock.patch.object(B, "AppClient"),
            mock.patch.object(B, "wait_for_app", order.wait),
            mock.patch.object(B, "ensure_registry", order.registry),
            mock.patch.object(B, "import_and_build", order.build),
        ):
            rc = B.main()
        return rc, order

    def test_the_gold_schema_is_granted_before_the_graph_is_built(self):
        rc, order = self._main(grant_errors=[])
        self.assertEqual(rc, 0)
        names = [c[0] for c in order.mock_calls if c[0] in ("gold", "build")]
        self.assertEqual(names, ["gold", "build"])
        args = order.gold.call_args.args
        self.assertEqual(args[1:4], ("cat", "lakercm", "sp-1"))

    def test_a_failed_grant_fails_the_bootstrap_and_skips_the_build(self):
        rc, order = self._main(grant_errors=["could not grant SELECT"])
        self.assertEqual(rc, 1)
        order.build.assert_not_called()


if __name__ == "__main__":
    unittest.main()
