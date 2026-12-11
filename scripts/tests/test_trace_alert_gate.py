"""The trace alerts deploy PAUSED unless their tables exist.

A prod deploy once created 8 alerts over prod's
<catalog>.lakercm.agent_traces_otel_spans, which did not exist. They ran
UNPAUSED, in ERROR on every run, and every run emailed.

These pin both halves:
  * statically, every alert whose query names an agent_traces_* table takes its
    pause_status from ${var.trace_alert_pause_status}, whose default is PAUSED,
    and no target overrides it; the other alerts keep theirs;
  * the observability bundle's pre-step (Runner.gate_trace_alerts) sets it
    UNPAUSED only when every one of those tables exists and reads (a
    `SELECT 1 ... LIMIT 0` on the app warehouse), and PAUSED when one is
    missing or doesn't read, when the check errors, or on a target whose
    schedules are paused.

The no_raw_text_leak alert takes the same variable, with no exception.
It once had a leak-only variable, PAUSED on every target, because its judge
said "no" on normal status answers that name files. That variable was removed
after 24 h of dev verdicts were all true, so the alert now resolves like the
other trace alerts on every target, through the same gate.

Run from the repo root:
    python3 -m unittest scripts.tests.test_trace_alert_gate
"""

from __future__ import annotations

import os
import re
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

try:
    import yaml
except ImportError as e:  # pragma: no cover - environment-dependent
    raise unittest.SkipTest(f"PyYAML not installed: {e}") from e

_SCRIPTS_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, _SCRIPTS_DIR)

import _deploy_lib as L  # noqa: E402
from databricks.sdk.service import sql as L_SQL  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
BUNDLES = REPO / "bundles"
ALERTS_PATH = BUNDLES / "observability" / "resources" / "obs_alerts.yml"
VARIABLES_PATH = BUNDLES / "_shared" / "variables.yml"

TRACE_VAR = "${var.trace_alert_pause_status}"
# The leak-only variable that was removed.
LEAK_NAME = "leak_alert_pause_status"
LEAK_ALERT = "lakercm_alert_guideline_leak"
QUALIFIED_TRACE_TABLE = re.compile(
    r"\$\{var\.catalog\}\.\$\{var\.lakercm_schema\}\.(agent_traces_\w+)"
)

# The 8 alerts that were in ERROR on prod, by bundle key, plus the
# scorer health alert, which reads the same two trace tables.
SPEC_TRACE_ALERTS = {
    "lakercm_alert_scorer_health",
    "lakercm_alert_p95_latency",
    "lakercm_alert_error_rate",
    "lakercm_alert_groundedness_fail",
    "lakercm_alert_guideline_leak",
    "lakercm_alert_safety_fail",
    "lakercm_alert_scaffolding_leak",
    "lakercm_alert_policy_citation_fail",
    "lakercm_alert_injection_signal",
}

# The alerts that read tables the deploy creates.
OTHER_ALERTS = {
    "lakercm_alert_documents_pipeline_stalled": "${var.schedule_pause_status}",
    "lakercm_alert_analytics_pipeline_stalled": "${var.schedule_pause_status}",
    "lakercm_alert_docs_stuck_processing": "${var.schedule_pause_status}",
    "lakercm_alert_extraction_failure_spike": "${var.schedule_pause_status}",
    "lakercm_alert_ingest_not_triggered": "${var.ingest_trigger_pause_status}",
}


def _alerts() -> dict:
    return yaml.safe_load(ALERTS_PATH.read_text())["resources"]["alerts"]


def _trace_alerts() -> dict:
    return {k: a for k, a in _alerts().items() if "agent_traces_" in a["query_text"]}


class TestTheTraceAlertsTakeTheVariable(unittest.TestCase):
    def test_the_trace_alerts_are_the_ones_in_the_spec(self):
        self.assertEqual(set(_trace_alerts()), set(SPEC_TRACE_ALERTS))

    def test_every_trace_alert_takes_its_pause_status_from_the_variable(self):
        # The leak alert included.
        for key, alert in _trace_alerts().items():
            with self.subTest(alert=key):
                self.assertEqual(alert["schedule"]["pause_status"], TRACE_VAR)

    def test_only_trace_alerts_take_it_and_the_others_keep_theirs(self):
        others = {
            k: a["schedule"]["pause_status"]
            for k, a in _alerts().items()
            if k not in SPEC_TRACE_ALERTS
        }
        self.assertEqual(others, OTHER_ALERTS)
        self.assertEqual(
            ALERTS_PATH.read_text().count(f'pause_status: "{TRACE_VAR}"'),
            len(SPEC_TRACE_ALERTS),
        )
        self.assertEqual(len(SPEC_TRACE_ALERTS), 9)

    def test_its_default_is_paused(self):
        variables = yaml.safe_load(VARIABLES_PATH.read_text())["variables"]
        self.assertEqual(variables["trace_alert_pause_status"]["default"], "PAUSED")

    def test_no_target_or_bundle_sets_it(self):
        # Only the deploy step may unpause them, after its check.
        declared = []
        for path in sorted(BUNDLES.rglob("*.yml")):
            if re.search(r"(?m)^\s*trace_alert_pause_status\s*:", path.read_text()):
                declared.append(str(path.relative_to(REPO)))
        self.assertEqual(declared, ["bundles/_shared/variables.yml"])

    def test_the_check_covers_every_trace_table_the_queries_name(self):
        named = set()
        for alert in _trace_alerts().values():
            named |= set(QUALIFIED_TRACE_TABLE.findall(alert["query_text"]))
            # Every agent_traces_ table the query reads is the qualified form.
            self.assertEqual(
                len(re.findall(r"\bagent_traces_\w+", alert["query_text"])),
                len(QUALIFIED_TRACE_TABLE.findall(alert["query_text"])),
            )
        self.assertEqual(named, set(L.TRACE_ALERT_TABLES))

    def test_the_observability_bundle_runs_the_gate_before_it_deploys(self):
        import bundle_registry as R

        self.assertEqual(R.BY_KEY["observability"].pre, ("trace_alerts_gate",))

    def test_no_other_bundle_deploys_alerts(self):
        # A preview slot deploys only the apps bundle (factory_preview.SLOT_BUNDLE),
        # so it has no alerts to gate.
        import factory_preview

        self.assertEqual(factory_preview.SLOT_BUNDLE, "apps")
        with_alerts = []
        for path in sorted(BUNDLES.rglob("*.yml")):
            doc = yaml.safe_load(path.read_text()) or {}
            blocks = [doc.get("resources") or {}] + [
                (t or {}).get("resources") or {}
                for t in (doc.get("targets") or {}).values()
            ]
            if any("alerts" in b for b in blocks):
                with_alerts.append(str(path.relative_to(REPO)))
        # The demos bundle's one alert (dev only) reads the Denial Trends
        # demo's own table, never a trace table, so it needs no gate. The
        # release copy leaves that optional bundle out.
        import bundle_registry as R

        demos = "bundles/demos/resources/denials_demo.yml"
        expected = ["bundles/observability/resources/obs_alerts.yml"]
        if R.BY_KEY["demos"].in_tree():
            expected.insert(0, demos)
        self.assertEqual(with_alerts, expected)
        if demos not in with_alerts:
            return
        alerts = yaml.safe_load((REPO / demos).read_text())["resources"]["alerts"]
        for key, alert in alerts.items():
            with self.subTest(alert=key):
                for table in L.TRACE_ALERT_TABLES:
                    self.assertNotIn(table, alert["query_text"])


class TestTheLeakAlertIsGatedLikeTheOthers(unittest.TestCase):
    """The leak alert's pause ended after 24 h of dev verdicts were all true.
    It takes the trace alerts' variable, so prod's table gate covers it, and
    dev and staging keep it PAUSED."""

    def test_the_leak_alert_takes_the_trace_variable(self):
        self.assertEqual(_alerts()[LEAK_ALERT]["schedule"]["pause_status"], TRACE_VAR)

    def test_the_leak_only_variable_is_gone(self):
        variables = yaml.safe_load(VARIABLES_PATH.read_text())["variables"]
        self.assertNotIn(LEAK_NAME, variables)
        named = [
            str(path.relative_to(REPO))
            for path in sorted(BUNDLES.rglob("*.yml"))
            if LEAK_NAME in path.read_text()
        ]
        self.assertEqual(named, [])

    def test_no_deploy_code_or_environment_file_names_it(self):
        found = []
        for root in (REPO / "scripts", REPO / ".github"):
            if not root.is_dir():
                continue
            for path in sorted(root.rglob("*")):
                if not path.is_file() or "tests" in path.relative_to(root).parts:
                    continue
                if path.suffix not in (".py", ".sh", ".yml", ".yaml", ".env", ".json"):
                    continue
                if LEAK_NAME in path.read_text(errors="replace"):
                    found.append(str(path.relative_to(REPO)))
        self.assertEqual(found, [])

    def test_no_target_overrides_a_trace_alert(self):
        # No targets.<t>.resources.alerts block in any bundle file names a
        # trace alert, so nothing replaces the variable on one target.
        overrides = []
        for path in sorted(BUNDLES.rglob("*.yml")):
            doc = yaml.safe_load(path.read_text()) or {}
            for target, body in (doc.get("targets") or {}).items():
                alerts = ((body or {}).get("resources") or {}).get("alerts") or {}
                for key in set(alerts) & SPEC_TRACE_ALERTS:
                    overrides.append((str(path.relative_to(REPO)), target, key))
        self.assertEqual(overrides, [])

    def _resolved(self, target, exists):
        """Each trace alert's pause_status on `target` after the gate ran with
        `exists` as the trace tables: targets.yml's variables over the shared
        defaults, then ${var.<name>} resolved as the bundle does (the exported
        BUNDLE_VAR_<name> first, else the target's value)."""
        shared = yaml.safe_load(VARIABLES_PATH.read_text())["variables"]
        targets = yaml.safe_load((BUNDLES / "_shared" / "targets.yml").read_text())[
            "targets"
        ]
        values = {k: str(v["default"]) for k, v in shared.items() if "default" in v}
        values.update(
            {k: str(v) for k, v in (targets[target].get("variables") or {}).items()}
        )
        os.environ.pop(L.TRACE_ALERT_PAUSE_VAR, None)
        r = _runner(
            exists,
            schedule_pause_status=values["schedule_pause_status"],
            target=target,
        )
        with mock.patch("builtins.print"):
            r.gate_trace_alerts()

        def resolve(value):
            ref = re.fullmatch(r"\$\{var\.(\w+)\}", value)
            if not ref:
                return value
            name = ref.group(1)
            return resolve(os.environ.get(f"BUNDLE_VAR_{name}", values[name]))

        return {
            key: resolve(alert["schedule"]["pause_status"])
            for key, alert in _trace_alerts().items()
        }

    @mock.patch.dict(os.environ, {}, clear=False)
    def test_it_resolves_like_the_other_trace_alerts_on_every_target(self):
        # A CD where every trace table exists and reads.
        targets = yaml.safe_load((BUNDLES / "_shared" / "targets.yml").read_text())[
            "targets"
        ]
        want = {"dev": "PAUSED", "staging": "PAUSED", "prod": "UNPAUSED"}
        self.assertEqual(set(targets), set(want))
        for target, status in want.items():
            with self.subTest(target=target):
                self.assertEqual(
                    self._resolved(target, ALL),
                    dict.fromkeys(SPEC_TRACE_ALERTS, status),
                )

    @mock.patch.dict(os.environ, {}, clear=False)
    def test_a_missing_trace_table_on_prod_pauses_it_with_the_others(self):
        for table in L.TRACE_ALERT_TABLES:
            with self.subTest(missing=table):
                got = self._resolved("prod", ALL - {f"cat.lakercm.{table}"})
                self.assertEqual(got, dict.fromkeys(SPEC_TRACE_ALERTS, "PAUSED"))


def _cfg(schedule_pause_status="UNPAUSED", target="prod") -> L.Config:
    return L.Config(
        target=target,
        project_id="lakercm",
        branch_id="production",
        endpoint_id="primary",
        pg_host="",
        catalog="cat",
        schema="lakercm",
        reviewer_app_name="lakercm",
        agent_app_name="lakercm-agent",
        reviewer_sp_client_id="",
        agent_sp_client_id="",
        checkpoint_role_name="",
        documents_pipeline_name="lakercm-documents-pipeline",
        analytics_pipeline_name="lakercm-analytics-pipeline",
        input_volume="/Volumes/cat/lakercm/documents_input",
        output_volume="/Volumes/cat/lakercm/documents_output",
        schedule_pause_status=schedule_pause_status,
    )


def _succeeded(statement):
    return SimpleNamespace(status=SimpleNamespace(state=L_SQL.StatementState.SUCCEEDED))


def _runner(exists, reads=_succeeded, warehouses=("lakercm_sql_warehouse",), **cfg_kw):
    """A Runner whose tables.exists(full_name=...) answers through `exists`.

    `exists` is a set of full names that exist, or a callable that returns the
    table_exists value (or raises). Every call's full name lands in r.checked.
    `reads(statement)` answers each statement_execution call (or raises); each
    call's (warehouse_id, statement, wait_timeout) lands in r.read.
    `warehouses` are the names warehouses.list() returns, with id "wh-<name>".
    """
    with mock.patch.object(L, "_workspace_client", return_value=object()):
        r = L.Runner(_cfg(**cfg_kw))
    r.checked = []
    r.read = []

    def _exists(full_name):
        r.checked.append(full_name)
        value = exists(full_name) if callable(exists) else full_name in exists
        return SimpleNamespace(table_exists=value)

    def _execute(*, warehouse_id, statement, wait_timeout, on_wait_timeout):
        r.read.append((warehouse_id, statement, wait_timeout))
        return reads(statement)

    r.w = SimpleNamespace(
        tables=SimpleNamespace(exists=_exists),
        warehouses=SimpleNamespace(
            list=lambda: [SimpleNamespace(name=n, id=f"wh-{n}") for n in warehouses]
        ),
        statement_execution=SimpleNamespace(execute_statement=_execute),
    )
    return r


ALL = {f"cat.lakercm.{t}" for t in L.TRACE_ALERT_TABLES}


@mock.patch.dict(os.environ, {}, clear=False)
class TestTheCheck(unittest.TestCase):
    def setUp(self):
        os.environ.pop(L.TRACE_ALERT_PAUSE_VAR, None)

    def _gate(self, r):
        with mock.patch("builtins.print"):
            return r.gate_trace_alerts()

    def test_a_missing_table_pauses_them(self):
        r = _runner(set())
        self.assertEqual(self._gate(r), "PAUSED")
        self.assertEqual(os.environ[L.TRACE_ALERT_PAUSE_VAR], "PAUSED")

    def test_one_missing_table_of_three_pauses_them(self):
        for table in L.TRACE_ALERT_TABLES:
            with self.subTest(missing=table):
                r = _runner(ALL - {f"cat.lakercm.{table}"})
                self.assertEqual(self._gate(r), "PAUSED")

    def test_an_error_in_the_check_pauses_them(self):
        from databricks.sdk.errors import NotFound, PermissionDenied

        for err in (
            PermissionDenied("User does not have USE SCHEMA"),
            NotFound("Schema 'cat.lakercm' does not exist"),
            TimeoutError("timed out"),
            RuntimeError("boom"),
        ):
            with self.subTest(err=type(err).__name__):

                def raises(full_name, err=err):
                    raise err

                r = _runner(raises)
                self.assertEqual(self._gate(r), "PAUSED")
                self.assertEqual(os.environ[L.TRACE_ALERT_PAUSE_VAR], "PAUSED")

    def test_an_answer_that_isnt_true_pauses_them(self):
        for value in (None, "true", 1, mock.Mock()):
            with self.subTest(value=value):
                r = _runner(lambda full_name, v=value: v)
                self.assertEqual(self._gate(r), "PAUSED")

    def test_every_table_existing_unpauses_them(self):
        r = _runner(ALL)
        self.assertEqual(self._gate(r), "UNPAUSED")
        self.assertEqual(os.environ[L.TRACE_ALERT_PAUSE_VAR], "UNPAUSED")

    def test_it_reads_each_one_on_the_app_warehouse_with_no_rows(self):
        r = _runner(ALL, warehouses=("other", "lakercm_sql_warehouse"))
        self.assertEqual(self._gate(r), "UNPAUSED")
        self.assertEqual(
            r.read,
            [
                (
                    "wh-lakercm_sql_warehouse",
                    f"SELECT 1 FROM `cat`.`lakercm`.`{t}` LIMIT 0",
                    "50s",
                )
                for t in L.TRACE_ALERT_TABLES
            ],
        )

    def test_a_read_that_fails_pauses_them(self):
        from databricks.sdk.errors import PermissionDenied

        def failed(state, message=None):
            error = SimpleNamespace(message=message) if message else None
            return lambda statement: SimpleNamespace(
                status=SimpleNamespace(state=state, error=error)
            )

        def raises(statement):
            raise PermissionDenied("User does not have SELECT on Table")

        answers = {
            "failed": failed(L_SQL.StatementState.FAILED, "[INSUFFICIENT_PERMISSIONS]"),
            "canceled": failed(L_SQL.StatementState.CANCELED),
            "still running": failed(L_SQL.StatementState.RUNNING),
            "no status": lambda statement: SimpleNamespace(status=None),
            "raises": raises,
        }
        for table in L.TRACE_ALERT_TABLES:
            for label, answer in answers.items():
                with self.subTest(table=table, answer=label):

                    def reads(statement, table=table, answer=answer):
                        if f"`{table}`" in statement:
                            return answer(statement)
                        return _succeeded(statement)

                    r = _runner(ALL, reads=reads)
                    self.assertEqual(self._gate(r), "PAUSED")
                    self.assertEqual(os.environ[L.TRACE_ALERT_PAUSE_VAR], "PAUSED")

    def test_no_app_warehouse_pauses_them_without_reading(self):
        r = _runner(ALL, warehouses=("lakercm_rt_warehouse",))
        self.assertEqual(self._gate(r), "PAUSED")
        self.assertEqual(r.read, [])

    def test_a_missing_table_pauses_them_without_reading(self):
        r = _runner(ALL - {f"cat.lakercm.{L.TRACE_ALERT_TABLES[0]}"})
        self.assertEqual(self._gate(r), "PAUSED")
        self.assertEqual(r.read, [])

    def test_it_checks_the_names_the_queries_use(self):
        # The queries' ${var.catalog}.${var.lakercm_schema}.<table>, from the
        # same resolved variables (Config.catalog / Config.schema).
        r = _runner(ALL)
        self._gate(r)
        self.assertEqual(
            r.checked,
            [f"cat.lakercm.{t}" for t in L.TRACE_ALERT_TABLES],
        )

    def test_a_paused_target_stays_paused_without_checking(self):
        # dev and staging (schedule_pause_status PAUSED) keep them PAUSED (acc. 2).
        for target in ("dev", "staging"):
            with self.subTest(target=target):
                r = _runner(ALL, schedule_pause_status="PAUSED", target=target)
                self.assertEqual(self._gate(r), "PAUSED")
                self.assertEqual(r.checked, [])

    def test_a_dry_run_pauses_them_without_checking(self):
        r = _runner(ALL)
        r.dry_run = True
        self.assertEqual(self._gate(r), "PAUSED")
        self.assertEqual(r.checked, [])

    def test_an_inherited_unpaused_value_does_not_survive_a_missing_table(self):
        os.environ[L.TRACE_ALERT_PAUSE_VAR] = "UNPAUSED"
        r = _runner(set())
        self.assertEqual(self._gate(r), "PAUSED")
        self.assertEqual(os.environ[L.TRACE_ALERT_PAUSE_VAR], "PAUSED")

    def test_a_raise_in_the_gate_leaves_them_paused(self):
        os.environ[L.TRACE_ALERT_PAUSE_VAR] = "UNPAUSED"
        r = _runner(ALL)
        with (
            mock.patch.object(
                r, "trace_alert_pause_status", side_effect=KeyboardInterrupt
            ),
            self.assertRaises(KeyboardInterrupt),
        ):
            r.gate_trace_alerts()
        self.assertEqual(os.environ[L.TRACE_ALERT_PAUSE_VAR], "PAUSED")


class TestTheTargetsScheduleStatus(unittest.TestCase):
    def _load(self, variables):
        summary = {"variables": {k: {"value": v} for k, v in variables.items()}}
        with mock.patch.object(L, "_bundle_summary", return_value=summary):
            return L.load_config("prod")

    def test_it_is_resolved_from_the_bundle(self):
        cfg = self._load({"catalog": "c", "schedule_pause_status": "UNPAUSED"})
        self.assertEqual(cfg.schedule_pause_status, "UNPAUSED")

    def test_unresolved_it_is_paused(self):
        self.assertEqual(self._load({"catalog": "c"}).schedule_pause_status, "PAUSED")


@mock.patch.dict(os.environ, {}, clear=False)
class TestTheDeployReadsIt(unittest.TestCase):
    """deploy_all runs the gate before the observability bundle's validate and
    deploy, and both see its value."""

    def _deploy(self, exists, inherited=None):
        import bundle_registry as R
        import deploy_all as D

        if inherited is None:
            os.environ.pop(L.TRACE_ALERT_PAUSE_VAR, None)
        else:
            os.environ[L.TRACE_ALERT_PAUSE_VAR] = inherited
        r = _runner(exists)
        seen = {}
        r.bundle_deploy = lambda: seen.setdefault(
            "deploy", os.environ.get(L.TRACE_ALERT_PAUSE_VAR)
        )

        def run(cmd, **kw):
            seen.setdefault(" ".join(cmd[:3]), os.environ.get(L.TRACE_ALERT_PAUSE_VAR))

        args = mock.Mock(dry_run=False, skip_validate=False)
        with (
            mock.patch.object(D, "apply_bundle_state_isolation"),
            mock.patch.object(D, "load_config", return_value=r.cfg),
            mock.patch.object(D, "Runner", return_value=r),
            mock.patch.object(D.subprocess, "run", side_effect=run),
            mock.patch("builtins.print"),
        ):
            self.assertIs(
                D.deploy_bundle(R.BY_KEY["observability"], "prod", args), True
            )
        return seen

    def test_missing_tables_deploy_paused_even_over_an_inherited_unpaused(self):
        seen = self._deploy(set(), inherited="UNPAUSED")
        self.assertEqual(
            seen, {"databricks bundle validate": "PAUSED", "deploy": "PAUSED"}
        )

    def test_existing_tables_deploy_unpaused(self):
        seen = self._deploy(ALL)
        self.assertEqual(
            seen, {"databricks bundle validate": "UNPAUSED", "deploy": "UNPAUSED"}
        )


if __name__ == "__main__":
    unittest.main()
