"""The scheduled scorers' registration step, offline.

- run_scorer_monitor uploads scorer_set.py and the runner from this checkout,
  submits one serverless run with the agent's own mlflow pin, and fails on a
  failed run, a missing result line, a failed scorer or a run under another
  identity. CD's call refuses anything but a service principal before it
  uploads anything.
- CD: the mlflow bundle registers every scorer on the new traces experiment,
  then stops them on the legacy one; a failure is deferred, not raised.
- Slots: the 5 alert-named scorers at 1.0 on deploy; stop and destroy stop them.
"""

from __future__ import annotations

import json
import re
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

SCRIPTS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SCRIPTS))

import yaml  # noqa: E402
from databricks.sdk.errors import NotFound  # noqa: E402
from databricks.sdk.service.jobs import RunResultState  # noqa: E402
from databricks.sdk.service.workspace import ImportFormat  # noqa: E402

import _deploy_lib as L  # noqa: E402
import deploy_all as D  # noqa: E402
import factory_preview as fp  # noqa: E402

REPO = SCRIPTS.parent
SP = "0a1b2c3d-1111-2222-3333-444455556666"
PERSON = "someone@example.com"


def _result_logs(result: dict) -> str:
    return "identity: x\n  safety rate=1.0 registered (1)\n" + (
        L.MONITOR_RESULT_PREFIX + json.dumps(result)
    )


class _W:
    """A WorkspaceClient fake that records uploads and the one submitted run."""

    def __init__(self, me=SP, state=RunResultState.SUCCESS, result=None, logs=None):
        self.uploads, self.submitted, self.dirs = [], [], []
        result = (
            result
            if result is not None
            else {
                "identity": me,
                "scorers": [{"name": "safety", "rate": 1.0, "action": "registered"}],
                "stopped": [{"name": "safety", "rate": 0.0, "action": "stopped"}],
                "stop_on": "222",
                "failed": [],
            }
        )
        logs = _result_logs(result) if logs is None else logs
        run = SimpleNamespace(
            run_id=9,
            state=SimpleNamespace(result_state=state),
            tasks=[SimpleNamespace(run_id=10)],
        )
        self.current_user = SimpleNamespace(me=lambda: SimpleNamespace(user_name=me))
        self.workspace = SimpleNamespace(
            mkdirs=self.dirs.append,
            upload=lambda path, content, **kw: self.uploads.append((path, content, kw)),
        )

        def submit(**kw):
            self.submitted.append(kw)
            return SimpleNamespace(result=lambda timeout: run)

        self.jobs = SimpleNamespace(
            submit=submit,
            get_run_output=lambda run_id: SimpleNamespace(
                logs=logs if run_id == 10 else ""
            ),
        )


def _monitor(w, **kw):
    lines = []
    kw.setdefault("log", lines.append)
    result = L.run_scorer_monitor(w, "dev", "111", **kw)
    return result, lines


class PinTests(unittest.TestCase):
    def test_the_runs_mlflow_and_agents_are_the_agents_pins(self):
        lines = [
            ln.strip()
            for ln in (REPO / "agent_app" / "requirements.txt").read_text().splitlines()
        ]
        for package, pin in (
            ("mlflow", L.MONITOR_MLFLOW_PIN),
            ("databricks-agents", L.MONITOR_AGENTS_PIN),
        ):
            with self.subTest(package=package):
                found = [ln for ln in lines if re.match(rf"{package}(\[|==)", ln)]
                self.assertEqual(found, [pin])
        self.assertEqual(
            L.MONITOR_DEPENDENCIES, (L.MONITOR_MLFLOW_PIN, L.MONITOR_AGENTS_PIN)
        )

    def test_the_files_it_uploads_exist_and_sit_together(self):
        for rel in L.MONITOR_FILES:
            self.assertTrue((REPO / rel).is_file(), rel)
        self.assertEqual(
            {Path(r).parent for r in L.MONITOR_FILES}, {Path("agent_app/eval")}
        )

    def test_the_alert_names_are_the_ones_the_alert_sql_filters_on(self):
        sql = (REPO / "bundles/observability/resources/obs_alerts.yml").read_text()
        filtered = set(re.findall(r"(?:\.name|assessment_name)\s*=\s*'([a-z_]+)'", sql))
        self.assertEqual(filtered, set(L.ALERT_SCORER_NAMES))


class RunScorerMonitorTests(unittest.TestCase):
    def test_cd_refuses_a_person_before_uploading_anything(self):
        w = _W(me=PERSON)
        with self.assertRaisesRegex(RuntimeError, "deployer service principal"):
            _monitor(w, require_service_principal=True)
        self.assertEqual((w.uploads, w.submitted), ([], []))

    def test_it_uploads_both_files_and_submits_one_run_with_the_pin(self):
        w = _W()
        result, lines = _monitor(w, stop_on="222", require_service_principal=True)
        folder = f"/Workspace/Users/{SP}/.lakercm/scorer-monitor/dev"
        self.assertEqual(w.dirs, [folder])
        self.assertEqual(
            [(p, c, kw) for p, c, kw in w.uploads],
            [
                (
                    f"{folder}/{Path(rel).name}",
                    (REPO / rel).read_bytes(),
                    {"format": ImportFormat.AUTO, "overwrite": True},
                )
                for rel in L.MONITOR_FILES
            ],
        )
        (sub,) = w.submitted
        (task,) = sub["tasks"]
        self.assertEqual(
            task.spark_python_task.python_file, f"{folder}/register_monitor.py"
        )
        self.assertEqual(
            task.spark_python_task.parameters,
            ["--module-dir", folder, "--experiment-id", "111", "--stop-on", "222"],
        )
        (env,) = sub["environments"]
        self.assertEqual(task.environment_key, env.environment_key)
        self.assertEqual(env.spec.environment_version, L.MONITOR_ENVIRONMENT_VERSION)
        self.assertEqual(
            env.spec.dependencies, [L.MONITOR_MLFLOW_PIN, L.MONITOR_AGENTS_PIN]
        )
        self.assertEqual(result["identity"], SP)
        self.assertIn("  scorer safety rate=1.0 registered (111)", lines)
        self.assertIn("  scorer safety rate=0 stopped (222)", lines)

    def test_the_cd_log_has_one_line_per_retired_name(self):
        # The run retires register_monitor.RETIRED_SCORERS on the
        # experiment it registers on, and CD's log says what happened to each.
        retired = [
            {"name": "correctness", "rate": 0.0, "action": "stopped"},
            {"name": "old_judge", "rate": 0.0, "action": "already stopped"},
        ]
        w = _W(
            result={
                "identity": SP,
                "scorers": [],
                "stopped": [],
                "retired": retired,
                "stop_on": "",
                "failed": [],
            }
        )
        _, lines = _monitor(w)
        self.assertIn("  scorer correctness rate=0 stopped (111, retired)", lines)
        self.assertIn("  scorer old_judge rate=0 already stopped (111, retired)", lines)
        # A run with no "retired" key (an older runner's) logs nothing and no error.
        _, lines = _monitor(_W())
        self.assertFalse([ln for ln in lines if "retired" in ln])

    def test_the_cd_log_has_one_definition_line_per_scorer(self):
        # The run says whether each stored definition changed, and reads
        # back each one that did. CD's log carries the runner's own lines.
        import importlib.util

        spec = importlib.util.spec_from_file_location(
            "register_monitor_for_lines", REPO / "agent_app/eval/register_monitor.py"
        )
        runner = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(runner)
        read_back = {
            "sample_rate": 1.0,
            "filter_string": None,
            "scorer_version": 2,
            "definition": "0123456789ab",
        }
        result = {
            "identity": SP,
            "scorers": [
                {
                    "name": "no_raw_text_leak",
                    "rate": 1.0,
                    "action": "updated",
                    "definition": "updated",
                    "read_back": read_back,
                },
                {
                    "name": "safety",
                    "rate": 1.0,
                    "action": "updated",
                    "definition": "unchanged",
                },
                {"name": "tool_call_budget", "rate": 1.0, "action": "registered"},
            ],
            "stopped": [],
            "stop_on": "",
            "failed": [],
        }
        _, lines = _monitor(_W(result=result))
        definition = [ln for ln in lines if "definition" in ln or "read back" in ln]
        self.assertEqual(
            definition,
            [
                "  definition updated: no_raw_text_leak",
                "  read back no_raw_text_leak: rate=1.0 filter=None version=2 "
                "definition=0123456789ab",
                "  definition unchanged: safety",
            ],
        )
        # The same lines the runner prints (an older row has none).
        self.assertEqual(definition, runner.definition_lines(result))

    def test_names_a_rate_and_stop_go_to_the_run(self):
        w = _W()
        _monitor(w, names=("safety", "no_raw_text_leak"), sample_rate=1.0, stop=True)
        params = w.submitted[0]["tasks"][0].spark_python_task.parameters
        self.assertEqual(
            params[4:],
            ["--names", "safety,no_raw_text_leak", "--sample-rate", "1.0", "--stop"],
        )

    def test_a_slot_may_register_as_a_person_and_says_so(self):
        _, lines = _monitor(_W(me=PERSON))
        self.assertIn(f"  registrant: {PERSON} (NOT a service principal)", lines)

    def test_every_kind_of_failure_raises(self):
        ok = {"identity": SP, "scorers": [], "stopped": [], "stop_on": "", "failed": []}
        cases = {
            "run failed": _W(state=RunResultState.FAILED),
            "no result line": _W(logs="Traceback (most recent call last): ..."),
            "a scorer failed": _W(result={**ok, "failed": ["register safety: boom"]}),
            "another identity": _W(result={**ok, "identity": "other-sp"}),
        }
        for label, w in cases.items():
            with self.subTest(label):
                with self.assertRaises(RuntimeError):
                    _monitor(w)

    def test_a_run_that_doesnt_finish_raises_with_its_error_output(self):
        # pv3, 02:4xZ: INTERNAL_ERROR, "Workload failed, see run output for
        # details", and the message said nothing more.
        w = _W()

        def submit(**kw):
            def result(timeout):
                raise TimeoutError("failed to reach TERMINATED or SKIPPED")

            return SimpleNamespace(result=result, response=SimpleNamespace(run_id=9))

        w.jobs.submit = submit
        w.jobs.get_run = lambda run_id: SimpleNamespace(
            run_id=run_id, tasks=[SimpleNamespace(run_id=10)]
        )
        w.jobs.get_run_output = lambda run_id: SimpleNamespace(
            error="ImportError: The `databricks-agents` package is required",
            error_trace="Traceback ...",
            logs="identity: x",
        )
        with self.assertRaises(RuntimeError) as raised:
            _monitor(w)
        message = str(raised.exception)
        self.assertIn("run 9 didn't finish", message)
        self.assertIn("--- error ---\nImportError: The `databricks-agents`", message)
        self.assertIn("--- logs ---\nidentity: x", message)

    def test_an_unreadable_output_still_raises_the_failure(self):
        w = _W()

        def submit(**kw):
            def result(timeout):
                raise TimeoutError("timed out")

            return SimpleNamespace(result=result, response=SimpleNamespace(run_id=9))

        def broken(run_id):
            raise RuntimeError("503")

        w.jobs.submit, w.jobs.get_run = submit, broken
        with self.assertRaisesRegex(RuntimeError, "couldn't read the run's output"):
            _monitor(w)

    def test_a_dry_run_does_nothing(self):
        w = _W()
        self.assertEqual(_monitor(w, dry_run=True)[0], {})
        self.assertEqual((w.uploads, w.submitted), ([], []))


def _runner(w, experiments=None):
    from dataclasses import MISSING, fields

    required = {
        f.name: ""
        for f in fields(L.Config)
        if f.default is MISSING and f.default_factory is MISSING
    }
    cfg = L.Config(
        **{**required, "target": "dev", "catalog": "cat", "schema": "lakercm"}
    )
    with mock.patch.object(L, "_workspace_client", return_value=object()):
        r = L.Runner(cfg)
    r.w = w
    r.log = lambda msg: None
    r.experiment_config = experiments or {}
    return r


class MoveTraceScorersTests(unittest.TestCase):
    LEGACY = {L.MLFLOW_LEGACY_TRACES_KEY: {"name": "/Shared/lakercm/agent-traces_dev"}}

    def test_cd_registers_on_the_new_one_and_stops_on_the_legacy_one_as_the_sp(self):
        w = _W()
        w.experiments = SimpleNamespace(
            get_by_name=lambda experiment_name: SimpleNamespace(
                experiment=SimpleNamespace(experiment_id="222")
            )
        )
        r = _runner(w, self.LEGACY)
        with mock.patch.object(r, "register_trace_scorers", return_value={}) as reg:
            r.move_trace_scorers(
                {L.MLFLOW_TRACES_KEY: "111", "lakercm_eval_experiment": "333"}
            )
        reg.assert_called_once_with(
            "111", stop_on="222", require_service_principal=True
        )

    def test_no_legacy_experiment_means_nothing_to_stop(self):
        def missing(experiment_name):
            raise NotFound("no such experiment")

        w = _W()
        w.experiments = SimpleNamespace(get_by_name=missing)
        r = _runner(w, self.LEGACY)
        with mock.patch.object(r, "register_trace_scorers", return_value={}) as reg:
            r.move_trace_scorers({L.MLFLOW_TRACES_KEY: "111"})
        reg.assert_called_once_with("111", stop_on="", require_service_principal=True)


class CdWiringTests(unittest.TestCase):
    def deploy_mlflow(self, move):
        import bundle_registry as R

        r = mock.Mock()
        r.guarded_experiment_deploy.return_value = {L.MLFLOW_TRACES_KEY: {"name": "x"}}
        r.check_experiment_links.return_value = {L.MLFLOW_TRACES_KEY: "111"}
        r.move_trace_scorers.side_effect = move
        args = SimpleNamespace(dry_run=False, skip_validate=True)
        with (
            mock.patch.object(D, "apply_bundle_state_isolation"),
            mock.patch.object(D, "load_config", return_value=SimpleNamespace()),
            mock.patch.object(D, "Runner", return_value=r),
            mock.patch.object(D, "_run_step"),
            mock.patch("builtins.print"),
        ):
            ok = D.deploy_bundle(R.BY_KEY["mlflow"], "dev", args)
        return ok, r, args

    def test_the_mlflow_bundle_moves_the_scorers_after_the_link_check(self):
        ok, r, args = self.deploy_mlflow(None)
        self.assertIs(ok, True)
        names = [c[0] for c in r.mock_calls]
        self.assertLess(
            names.index("check_experiment_links"), names.index("move_trace_scorers")
        )
        r.move_trace_scorers.assert_called_once_with({L.MLFLOW_TRACES_KEY: "111"})
        self.assertEqual(D.deferred_failures(args), [])

    def test_a_failed_step_is_deferred_so_the_later_bundles_still_deploy(self):
        ok, _, args = self.deploy_mlflow(RuntimeError("scorer register on 111 failed"))
        self.assertIs(ok, True)
        self.assertEqual(D.deferred_failures(args), ["scorer register on 111 failed"])

    def test_a_failed_scorer_run_turns_the_cd_red_after_the_later_bundles(self):
        # Run_scorer_monitor raises on the run's result
        # state (test_every_kind_of_failure_raises), the mlflow bundle defers
        # it, every later bundle still deploys, and deploy_all exits 1.
        import io
        import os

        real = D.deploy_bundle
        r = mock.Mock()
        r.guarded_experiment_deploy.return_value = {L.MLFLOW_TRACES_KEY: {"name": "x"}}
        r.check_experiment_links.return_value = {L.MLFLOW_TRACES_KEY: "111"}
        r.move_trace_scorers.side_effect = RuntimeError(
            "scorer register on 111 failed (run 9): the run ended FAILED"
        )
        deployed = []

        def deploy(spec, target, args):
            deployed.append(spec.key)
            return real(spec, target, args) if spec.key == "mlflow" else True

        argv = [
            "deploy_all.py",
            "--target",
            "dev",
            "--skip-workspace-pre",
            "--skip-validate",
        ]
        with (
            mock.patch.object(sys, "argv", argv),
            mock.patch.dict(os.environ, {D.PINNED_TARGET_ENV: "dev"}),
            mock.patch.object(D, "_assert_cli_supports"),
            mock.patch.object(D, "gate_for"),
            mock.patch.object(D, "deploy_bundle", side_effect=deploy),
            # The bind steps (vs_bind) run before any deploy; none here.
            mock.patch.object(D, "bind_phase", return_value=[]),
            mock.patch.object(D, "apply_bundle_state_isolation"),
            mock.patch.object(D, "load_config", return_value=SimpleNamespace()),
            mock.patch.object(D, "Runner", return_value=r),
            mock.patch.object(D, "_run_step"),
            mock.patch("sys.stdout", new_callable=io.StringIO) as out,
        ):
            code = D.main()
        self.assertEqual(code, 1)
        self.assertIn("apps", deployed[deployed.index("mlflow") + 1 :])
        summary = out.getvalue()[out.getvalue().index("=== deploy_all complete ===") :]
        self.assertIn(
            "FAILED:  scorer register on 111 failed (run 9): the run ended FAILED",
            summary,
        )


class SlotTests(unittest.TestCase):
    def test_the_slot_path_is_the_bundles(self):
        bundle = yaml.safe_load(
            (REPO / "bundles/slots/mlflow/databricks.yml").read_text()
        )
        name = bundle["resources"]["experiments"][fp.SLOT_EXPERIMENT_KEY]["name"]
        self.assertEqual(
            name.replace("${bundle.target}", "{slot}"), fp.SLOT_EXPERIMENT_PATH
        )

    def test_a_slot_deploy_registers_the_five_alert_scorers_at_one(self):
        r = mock.Mock()
        r.guarded_experiment_deploy.return_value = {
            fp.SLOT_EXPERIMENT_KEY: {"name": "n"}
        }
        r.check_experiment_links.return_value = {fp.SLOT_EXPERIMENT_KEY: "42"}
        with (
            mock.patch("_deploy_lib.Runner", return_value=r),
            mock.patch.dict("os.environ", {}),
            mock.patch.object(fp, "log"),
        ):
            self.assertEqual(fp.deploy_slot_experiment(SimpleNamespace()), "42")
        r.register_trace_scorers.assert_called_once_with(
            "42", names=L.ALERT_SCORER_NAMES, sample_rate=1.0
        )

    def stop(self, get_by_name, monitor=None):
        w = SimpleNamespace(experiments=SimpleNamespace(get_by_name=get_by_name))
        logged = []
        with (
            mock.patch.object(L, "run_scorer_monitor", side_effect=monitor) as run,
            mock.patch.object(fp, "log", side_effect=logged.append),
        ):
            fp.stop_slot_scorers(w, "pv3")
        return run, logged

    def found(self, experiment_name):
        self.assertEqual(experiment_name, "/Shared/lakercm/slot-traces_pv3")
        return SimpleNamespace(experiment=SimpleNamespace(experiment_id="42"))

    def test_stop_and_destroy_stop_the_five_on_the_slot_experiment(self):
        run, _ = self.stop(self.found)
        run.assert_called_once()
        args, kw = run.call_args
        self.assertEqual(args[1:], ("pv3", "42"))
        self.assertEqual((kw["names"], kw["stop"]), (L.ALERT_SCORER_NAMES, True))
        for action in ("do_stop", "do_destroy"):
            with self.subTest(action=action):
                self.assertIn("stop_slot_scorers(", _source_of(getattr(fp, action)))

    def test_no_slot_experiment_runs_nothing(self):
        def missing(experiment_name):
            raise NotFound("gone")

        run, logged = self.stop(missing)
        run.assert_not_called()
        self.assertIn("no scorers to stop", logged[-1])

    def test_a_failed_stop_only_warns(self):
        _, logged = self.stop(self.found, RuntimeError("the run ended FAILED"))
        self.assertTrue(logged[-1].startswith("WARNING: stopping the scorers"))

    @staticmethod
    def lookup_errors():
        from databricks.sdk.errors import DatabricksError, PermissionDenied

        return (
            PermissionDenied("User lacks CAN_READ on the experiment"),
            DatabricksError("INTERNAL_ERROR: the service is unavailable"),
        )

    def test_a_failed_lookup_only_warns(self):
        # reviewer s2738: the lookup sat outside the warning-only handling.
        for err in self.lookup_errors():
            with self.subTest(err=type(err).__name__):

                def failing(experiment_name, err=err):
                    raise err

                run, logged = self.stop(failing)
                run.assert_not_called()
                self.assertTrue(
                    logged[-1].startswith(
                        "WARNING: stopping the scorers on "
                        "/Shared/lakercm/slot-traces_pv3 failed: the experiment "
                        f"lookup raised {type(err).__name__}"
                    ),
                    logged,
                )

    def run_action(self, action: str, err: Exception):
        """do_stop or do_destroy on pv3 with a failing experiment lookup."""
        import tempfile

        s = fp.plan_slot("pv3")
        w = mock.Mock()
        w.experiments.get_by_name.side_effect = err
        ops = mock.Mock()
        ops.read_ledger.return_value = []
        ops.find_branch.return_value = None
        ops.find_app.return_value = SimpleNamespace(
            compute_status=SimpleNamespace(state=SimpleNamespace(value="ACTIVE"))
        )
        logged = []
        with (
            tempfile.TemporaryDirectory() as tmp,
            mock.patch.object(fp, "_context", return_value=(w, {})),
            mock.patch.object(fp, "SlotOps", return_value=ops),
            mock.patch.object(fp, "_live", return_value=("", "", {})),
            mock.patch.object(fp, "_configure", return_value=(None, {})),
            mock.patch.object(fp, "wait_apps_gone", return_value=[]),
            mock.patch.object(fp, "print_status"),
            mock.patch.object(fp, "APPS_DIR", Path(tmp)),
            mock.patch.object(
                fp.subprocess, "run", return_value=SimpleNamespace(returncode=0)
            ),
            mock.patch.object(L, "run_scorer_monitor") as monitor,
            mock.patch.object(fp, "log", side_effect=logged.append),
        ):
            code = getattr(fp, action)(s, SimpleNamespace())
        monitor.assert_not_called()
        self.assertTrue(
            any(line.startswith("WARNING: stopping the scorers") for line in logged),
            logged,
        )
        return code, w, sorted(s.apps.values())

    def test_stop_still_stops_the_apps_when_the_lookup_fails(self):
        for err in self.lookup_errors():
            with self.subTest(err=type(err).__name__):
                code, w, apps = self.run_action("do_stop", err)
                self.assertEqual(code, 0)
                self.assertEqual(
                    sorted(
                        c.kwargs["name"] for c in w.apps.stop_and_wait.call_args_list
                    ),
                    apps,
                )

    def test_destroy_still_deletes_the_apps_when_the_lookup_fails(self):
        for err in self.lookup_errors():
            with self.subTest(err=type(err).__name__):
                code, w, apps = self.run_action("do_destroy", err)
                self.assertEqual(code, 0)
                self.assertEqual(
                    sorted(c.kwargs["name"] for c in w.apps.delete.call_args_list),
                    apps,
                )


def _source_of(fn) -> str:
    import inspect

    return inspect.getsource(fn)


if __name__ == "__main__":
    unittest.main()
