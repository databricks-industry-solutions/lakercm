"""The OntoBricks bundle skips `bundle deploy` only when that can't change anything.

Its deploy re-uploads ~1,900 files of a pinned upstream tree (2m11s on dev,
2026-12-07) and its roll rebuilds the app (2m22s). deploy_all skips the upload
when the gate skips the roll AND the app is ACTIVE on a successful deployment.
Upload and roll always go together, so stale code can't end up running.

    python3 -m pytest scripts/tests/test_ontobricks_deploy_skip.py
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

REPO = Path(__file__).resolve().parents[2]
if str(REPO / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO / "scripts"))

import _deploy_lib as L  # noqa: E402
import bundle_registry as R  # noqa: E402
import deploy_all as D  # noqa: E402
import deploy_gating as G  # noqa: E402


def _app(compute="ACTIVE", deployment="SUCCEEDED", pending=None):
    return SimpleNamespace(
        compute_status=SimpleNamespace(state=SimpleNamespace(value=compute)),
        active_deployment=SimpleNamespace(
            status=SimpleNamespace(state=SimpleNamespace(value=deployment))
        ),
        pending_deployment=pending,
    )


def _is_current(get):
    me = SimpleNamespace(
        cfg=SimpleNamespace(ontobricks_app_name="lakercm-ontobricks-dev"),
        w=SimpleNamespace(apps=SimpleNamespace(get=get)),
        log=lambda msg: None,
    )
    return L.Runner.ontobricks_app_is_current(me)


class TestTheAppIsCurrent(unittest.TestCase):
    def test_active_on_a_succeeded_deployment(self):
        self.assertTrue(_is_current(lambda name: _app()))

    def test_anything_else_means_deploy(self):
        for app in (
            _app(compute="STOPPED"),
            _app(compute="STARTING"),
            _app(deployment="FAILED"),
            _app(deployment="IN_PROGRESS"),
            _app(pending=SimpleNamespace(deployment_id="d2")),
            SimpleNamespace(compute_status=None, active_deployment=None),
        ):
            with self.subTest(app=app):
                self.assertFalse(_is_current(lambda name, a=app: a))

    def test_an_unreadable_app_means_deploy(self):
        def boom(name):
            raise RuntimeError("404 app not found")

        self.assertFalse(_is_current(boom))

    def test_no_app_name_means_deploy(self):
        me = SimpleNamespace(cfg=SimpleNamespace(ontobricks_app_name=""), log=print)
        self.assertFalse(L.Runner.ontobricks_app_is_current(me))


class TestDeployBundle(unittest.TestCase):
    def _deploy(self, changed, current=True, **over):
        runner = mock.Mock()
        runner.ontobricks_app_is_current.return_value = current
        args = SimpleNamespace(
            dry_run=False,
            skip_validate=False,
            skip_ontobricks=False,
            ontobricks_rebuild=False,
            ontobricks_reimport=False,
            gate=G.decide(changed),
        )
        for k, v in over.items():
            setattr(args, k, v)
        with (
            mock.patch.object(D, "apply_bundle_state_isolation"),
            mock.patch.object(D, "load_config"),
            mock.patch.object(D, "Runner", return_value=runner),
            mock.patch.object(D.subprocess, "run") as run,
        ):
            self.assertIs(D.deploy_bundle(R.BY_KEY["ontobricks"], "dev", args), True)
        validated = any(
            c.args and c.args[0][:3] == ["databricks", "bundle", "validate"]
            for c in run.call_args_list
        )
        return runner, validated

    def test_an_unrelated_full_run_skips_the_upload_and_the_roll(self):
        runner, validated = self._deploy([".github/workflows/cd.yml"])
        runner.bundle_deploy.assert_not_called()
        self.assertFalse(validated)
        runner.ontobricks_start.assert_called_once_with(roll=False)
        runner.bootstrap_ontobricks.assert_called_once()

    def test_its_own_input_deploys_and_rolls(self):
        runner, validated = self._deploy(["bundles/ontobricks/ontobricks.lock.json"])
        runner.bundle_deploy.assert_called_once()
        self.assertTrue(validated)
        runner.ontobricks_start.assert_called_once_with(roll=True)

    def test_an_app_that_isnt_current_deploys_and_rolls(self):
        # The gate skips the roll, but the app is missing, stopped or on a
        # failed deployment. The upload happens, so the roll has to as well: a
        # recreated app has no deployment to start otherwise (review s2774).
        runner, validated = self._deploy([".github/workflows/cd.yml"], current=False)
        runner.bundle_deploy.assert_called_once()
        self.assertTrue(validated)
        runner.ontobricks_start.assert_called_once_with(roll=True)

    def test_a_forced_run_with_an_unattributable_path_deploys_and_rolls(self):
        runner, _ = self._deploy(
            [".github/workflows/cd.yml", "some/new/toplevel/thing.conf"]
        )
        runner.bundle_deploy.assert_called_once()
        runner.ontobricks_start.assert_called_once_with(roll=True)
        runner.ontobricks_app_is_current.assert_not_called()

    def test_no_gate_deploys(self):
        # --full, or a caller with no --changed-since: gating off.
        runner, _ = self._deploy(None)
        runner.bundle_deploy.assert_called_once()
        runner.ontobricks_start.assert_called_once_with(roll=True)
        runner.ontobricks_app_is_current.assert_not_called()

    def test_skip_ontobricks_keeps_the_old_behaviour(self):
        runner, _ = self._deploy([".github/workflows/cd.yml"], skip_ontobricks=True)
        runner.bundle_deploy.assert_called_once()

    def test_other_bundles_never_ask(self):
        runner = mock.Mock()
        args = SimpleNamespace(dry_run=False, skip_validate=True, gate=G.decide([]))
        self.assertFalse(D._ontobricks_unchanged(R.BY_KEY["apps"], runner, args))
        runner.ontobricks_app_is_current.assert_not_called()


if __name__ == "__main__":
    unittest.main()
