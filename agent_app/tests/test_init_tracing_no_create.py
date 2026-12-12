"""The agent never creates its MLflow experiment.

agentic's four conditions:
  (1) a missing experiment is an explicit no-op: no set_active_model, no
      autolog, mlflow.tracing.disable();
  (2) resolve with get_experiment / get_experiment_by_name, then
      set_experiment(experiment_id=...), never by name; a transient lookup
      error is retried at boot, a missing one isn't;
  (3) /health reports it: tracing {state, experiment_id, name};
  (4) slots by id: the deploy passes the id (MLFLOW_EXPERIMENT_ID).
Away from Databricks (a local tracking URI) it still creates by name.

Run from agent_app/:  python3 -m pytest tests/test_init_tracing_no_create.py
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

_AGENT_APP_DIR = Path(__file__).resolve().parents[1]
if str(_AGENT_APP_DIR) not in sys.path:
    sys.path.insert(0, str(_AGENT_APP_DIR))

from mlflow.exceptions import MlflowException  # noqa: E402
from mlflow.protos.databricks_pb2 import (  # noqa: E402
    PERMISSION_DENIED,
    RESOURCE_DOES_NOT_EXIST,
    TEMPORARILY_UNAVAILABLE,
)

from services import observability as obs  # noqa: E402

NAME = "/Shared/lakercm/traces_pv3"


def _exp(eid="123", name=NAME, stage="active"):
    return SimpleNamespace(experiment_id=eid, name=name, lifecycle_stage=stage)


class InitTracingTests(unittest.TestCase):
    def setUp(self):
        self.mlflow = mock.MagicMock()
        self.sleeps: list[float] = []
        patches = [
            mock.patch.object(obs, "mlflow", self.mlflow),
            mock.patch.object(obs, "_autolog_initialized", False),
            mock.patch.object(obs, "_sleep", self.sleeps.append),
            mock.patch.dict(
                obs._TRACING,
                {"state": "never_initialized", "experiment_id": None, "name": None},
            ),
        ]
        for p in patches:
            p.start()
            self.addCleanup(p.stop)

    def run_init(self, *, experiment_id="", uri="databricks"):
        settings = SimpleNamespace(
            mlflow_trace_enable_otlp_dual_export="",
            otel_exporter_otlp_traces_endpoint="",
            otel_service_name="",
            otel_resource_attributes="",
            mlflow_tracking_uri=uri,
            mlflow_experiment_id=experiment_id,
            mlflow_experiment_name=NAME,
            mlflow_logged_model_name="cat.sch.lakercm_agent_pv3",
            skip_scorer_registration=True,
        )
        with mock.patch.object(obs, "settings", settings):
            obs.init_tracing()
        return obs.tracing_status()

    def assert_no_create(self):
        for call in self.mlflow.set_experiment.call_args_list:
            self.assertEqual(call.args, ())
            self.assertEqual(set(call.kwargs), {"experiment_id"})
        self.mlflow.create_experiment.assert_not_called()

    def test_by_id_sets_the_experiment_by_id(self):
        self.mlflow.get_experiment.return_value = _exp()
        status = self.run_init(experiment_id="123")
        self.mlflow.get_experiment.assert_called_once_with("123")
        self.mlflow.get_experiment_by_name.assert_not_called()
        self.mlflow.set_experiment.assert_called_once_with(experiment_id="123")
        self.assertEqual(status, {"state": "ok", "experiment_id": "123", "name": NAME})
        self.mlflow.set_active_model.assert_called_once()
        self.mlflow.tracing.disable.assert_not_called()
        self.assert_no_create()

    def test_a_placeholder_id_falls_back_to_the_name(self):
        self.mlflow.get_experiment_by_name.return_value = _exp(eid="77")
        status = self.run_init(experiment_id="PENDING")
        self.mlflow.get_experiment.assert_not_called()
        self.mlflow.get_experiment_by_name.assert_called_once_with(NAME)
        self.mlflow.set_experiment.assert_called_once_with(experiment_id="77")
        self.assertEqual(status["state"], "ok")
        self.assert_no_create()

    def test_a_missing_experiment_is_an_explicit_no_op(self):
        cases = {
            "no such name": dict(by_name=None),
            "deleted": dict(by_name=_exp(stage="deleted")),
            "no such id": dict(
                by_id=MlflowException("x", error_code=RESOURCE_DOES_NOT_EXIST),
                eid="9",
            ),
            "not readable": dict(
                by_id=MlflowException("x", error_code=PERMISSION_DENIED), eid="9"
            ),
        }
        for label, case in cases.items():
            with self.subTest(label):
                self.setUp()
                if "by_name" in case:
                    self.mlflow.get_experiment_by_name.return_value = case["by_name"]
                else:
                    self.mlflow.get_experiment.side_effect = case["by_id"]
                with self.assertLogs(obs.logger, level="ERROR") as logs:
                    status = self.run_init(experiment_id=case.get("eid", ""))
                self.assertEqual(status["state"], "experiment_missing")
                self.assertIn("missing or not readable", "\n".join(logs.output))
                self.mlflow.tracing.disable.assert_called_once()
                self.mlflow.set_experiment.assert_not_called()
                self.mlflow.set_active_model.assert_not_called()
                self.mlflow.langchain.autolog.assert_not_called()
                self.assertEqual(self.sleeps, [])

    def test_a_transient_lookup_error_is_retried_then_works(self):
        self.mlflow.get_experiment_by_name.side_effect = [
            RuntimeError("503"),
            MlflowException("x", error_code=TEMPORARILY_UNAVAILABLE),
            _exp(),
        ]
        status = self.run_init()
        self.assertEqual(status["state"], "ok")
        self.assertEqual(self.sleeps, [1.0, 3.0])
        self.assert_no_create()

    def test_a_lookup_that_keeps_failing_is_lookup_failed_after_about_10_s(self):
        self.mlflow.get_experiment_by_name.side_effect = RuntimeError("503")
        with self.assertLogs(obs.logger, level="ERROR"):
            status = self.run_init()
        self.assertEqual(status["state"], "lookup_failed")
        self.assertEqual(self.sleeps, list(obs.LOOKUP_RETRY_DELAYS_S))
        self.assertEqual(sum(self.sleeps), 10.0)
        self.mlflow.tracing.disable.assert_called_once()
        self.mlflow.set_experiment.assert_not_called()

    def test_a_raising_disable_leaves_boot_up_with_its_state_recorded(self):
        # The set_experiment-failure branch called disable() outside
        # the try the missing branch uses, so a raising disable() failed boot.
        cases = {
            "set_experiment fails": ("lookup_failed", "123"),
            "experiment missing": ("experiment_missing", None),
        }
        for label, (state, eid) in cases.items():
            with self.subTest(label):
                self.setUp()
                if eid:
                    self.mlflow.get_experiment_by_name.return_value = _exp(eid=eid)
                    self.mlflow.set_experiment.side_effect = RuntimeError("403")
                else:
                    self.mlflow.get_experiment_by_name.return_value = None
                self.mlflow.tracing.disable.side_effect = RuntimeError("no tracer")
                with self.assertLogs(obs.logger, level="WARNING") as logs:
                    status = self.run_init()
                self.assertEqual(
                    status, {"state": state, "experiment_id": eid, "name": NAME}
                )
                self.assertIn("mlflow.tracing.disable() failed", "\n".join(logs.output))
                self.mlflow.tracing.disable.assert_called_once()
                self.mlflow.set_active_model.assert_not_called()
                self.mlflow.langchain.autolog.assert_not_called()
                # Initialized: a second call doesn't retry the lookup.
                self.assertTrue(obs._autolog_initialized)

    def test_a_local_tracking_uri_still_creates_by_name(self):
        status = self.run_init(uri="file:///tmp/mlruns")
        self.mlflow.set_experiment.assert_called_once_with(NAME)
        self.mlflow.get_experiment_by_name.assert_not_called()
        self.assertEqual(status["state"], "ok")

    def test_it_runs_once(self):
        self.mlflow.get_experiment_by_name.return_value = _exp()
        self.run_init()
        self.run_init()
        self.assertEqual(self.mlflow.get_experiment_by_name.call_count, 1)


class ScorersNeverCreateTests(unittest.TestCase):
    def test_a_missing_experiment_raises_instead_of_creating(self):
        from eval import scorers

        with mock.patch.object(scorers, "mlflow") as m:
            m.get_experiment_by_name.return_value = None
            with self.assertRaises(RuntimeError):
                scorers._existing_experiment_id(NAME)
            m.set_experiment.assert_not_called()


if __name__ == "__main__":
    unittest.main()
