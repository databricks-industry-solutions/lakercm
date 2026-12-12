"""The experiment layout, offline.

- The mlflow bundle's three legacy experiments keep their resolved names on
  dev, staging and prod (a frozen list), and none has a trace_location.
- Its two new keys are linked to the tables the alerts, the dashboard and GEPA
  read, and the mlflow bundle has no preview-slot target.
- The slots' experiments live in bundles/slots/mlflow: pv1-3 only, direct
  engine, nothing from bundles/_shared, its own state root per slot, the name
  each slot's agent is configured with, its own pvN_agent_traces prefix in
  dev's schema, no legacy key, and outside CD and preview destroy.
- The agent gets its experiment and tables as app resources.
"""

from __future__ import annotations

import ast
import sys
import unittest
from pathlib import Path

import yaml

SCRIPTS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SCRIPTS))

import _deploy_lib as L  # noqa: E402
import bundle_registry  # noqa: E402
import deploy_all  # noqa: E402
import factory_preview as fp  # noqa: E402

REPO = SCRIPTS.parent
BUNDLES = REPO / "bundles"
SLOTS = ("pv1", "pv2", "pv3")


def _load(rel: str) -> dict:
    return yaml.safe_load((BUNDLES / rel).read_text())


VARIABLES = _load("_shared/variables.yml")["variables"]
TARGETS = _load("_shared/targets.yml")["targets"]
MLFLOW = _load("mlflow/resources/mlflow.yml")["resources"]
SLOT_BUNDLE = _load("slots/mlflow/databricks.yml")
APPS = _load("apps/databricks.yml")
AGENT = _load("apps/resources/agent_app.yml")["resources"]["apps"]["lakercm_agent_app"]


def _default(name: str) -> str:
    return VARIABLES[name]["default"]


def _resolve(expr: str, values: dict[str, str]) -> str:
    for name, value in values.items():
        expr = expr.replace(f"${{var.{name}}}", value)
    return expr


def _target_values(target: str) -> dict[str, str]:
    values = {k: str(v.get("default", "")) for k, v in VARIABLES.items()}
    values.update(
        {k: str(v) for k, v in (TARGETS[target].get("variables") or {}).items()}
    )
    return values


# The frozen list: these names never change, on any target.
LEGACY_NAMES = {
    "dev": {
        "lakercm_agent_experiment": "/Shared/lakercm/agent_dev",
        "lakercm_agent_traces_experiment": "/Shared/lakercm/agent-traces_dev",
        "lakercm_agent_eval_experiment": "/Shared/lakercm/agent-eval_dev",
    },
    "staging": {
        "lakercm_agent_experiment": "/Shared/lakercm/agent_staging",
        "lakercm_agent_traces_experiment": "/Shared/lakercm/agent-traces_staging",
        "lakercm_agent_eval_experiment": "/Shared/lakercm/agent-eval_staging",
    },
    "prod": {
        "lakercm_agent_experiment": "/Shared/lakercm/agent",
        "lakercm_agent_traces_experiment": "/Shared/lakercm/agent-traces",
        "lakercm_agent_eval_experiment": "/Shared/lakercm/agent-eval",
    },
}


class MlflowBundleTests(unittest.TestCase):
    def test_the_legacy_names_are_frozen_on_every_target(self):
        experiments = MLFLOW["experiments"]
        for target, names in LEGACY_NAMES.items():
            values = _target_values(target)
            for key, want in names.items():
                with self.subTest(target=target, key=key):
                    self.assertEqual(_resolve(experiments[key]["name"], values), want)
        self.assertEqual(set(LEGACY_NAMES["dev"]), L.MLFLOW_LEGACY_EXPERIMENT_KEYS)

    def test_no_legacy_key_shares_a_variable_with_the_active_paths(self):
        for key in L.MLFLOW_LEGACY_EXPERIMENT_KEYS:
            name = MLFLOW["experiments"][key]["name"]
            with self.subTest(key=key):
                self.assertNotIn("${var.mlflow_experiment_path}", name)
                self.assertNotIn("${var.mlflow_eval_experiment_path}", name)
                self.assertNotIn("trace_location", MLFLOW["experiments"][key])

    def test_the_new_keys_are_linked_to_the_tables_the_readers_use(self):
        exps = MLFLOW["experiments"]
        self.assertEqual(
            set(exps),
            L.MLFLOW_LEGACY_EXPERIMENT_KEYS | set(L.MLFLOW_LINKED_EXPERIMENT_KEYS),
        )
        want = {
            "lakercm_traces_experiment": (
                "${var.mlflow_experiment_path}${var.name_suffix}",
                "${var.prod_table_prefix}",
                "agent_traces",
            ),
            "lakercm_eval_experiment": (
                "${var.mlflow_eval_experiment_path}${var.name_suffix}",
                "${var.eval_table_prefix}",
                "agent_eval",
            ),
        }
        for key, (name, prefix_var, prefix) in want.items():
            with self.subTest(key=key):
                loc = exps[key]["trace_location"]["uc_trace_location"]
                self.assertEqual(exps[key]["name"], name)
                self.assertEqual(loc["catalog"], "${var.trace_uc_catalog}")
                self.assertEqual(loc["schema"], "${var.trace_uc_schema}")
                self.assertEqual(loc["table_prefix"], prefix_var)
                self.assertEqual(_default(prefix_var[6:-1]), prefix)
                self.assertIn(
                    {"key": L.WAREHOUSE_TAG, "value": "${var.app_warehouse_id}"},
                    exps[key]["tags"],
                )
        self.assertEqual(_default("trace_uc_catalog"), "${var.catalog}")
        self.assertEqual(_default("trace_uc_schema"), "${var.lakercm_schema}")
        self.assertEqual(_default("mlflow_experiment_path"), "/Shared/lakercm/traces")
        self.assertEqual(
            _default("mlflow_eval_experiment_path"), "/Shared/lakercm/eval"
        )

    def test_the_alert_tables_are_the_live_prefix(self):
        prefix = _default("prod_table_prefix")
        for table in L.TRACE_ALERT_TABLES:
            with self.subTest(table=table):
                self.assertTrue(table.startswith(f"{prefix}_"))
        gepa = (REPO / "agent_app" / "eval" / "gepa_reflection.py").read_text()
        self.assertIn("_otel_spans", gepa)

    def test_the_mlflow_bundle_has_no_preview_slot_target(self):
        self.assertEqual(set(TARGETS), {"dev", "staging", "prod"})
        self.assertNotIn("targets", _load("mlflow/databricks.yml"))

    def test_cd_deploys_the_mlflow_bundle_through_the_guard(self):
        self.assertEqual(deploy_all.GUARDED_EXPERIMENT_BUNDLES, {"mlflow"})
        pre = bundle_registry.BY_KEY["apps"].pre
        self.assertLess(pre.index("traces_experiment_id"), len(pre) - 1)
        self.assertEqual(pre[-1], "start_stopped_staging_agent")
        order = bundle_registry.DEPLOY_ORDER
        self.assertLess(order.index("mlflow"), order.index("apps"))


class SlotBundleTests(unittest.TestCase):
    def test_pv1_to_pv3_only_on_the_direct_engine_with_nothing_shared(self):
        self.assertEqual(set(SLOT_BUNDLE["targets"]), set(SLOTS))
        self.assertEqual(SLOT_BUNDLE["bundle"]["engine"], "direct")
        self.assertEqual(SLOT_BUNDLE["bundle"]["name"], fp.SLOT_EXPERIMENT_BUNDLE)
        self.assertNotIn("include", SLOT_BUNDLE)
        for slot in SLOTS:
            with self.subTest(slot=slot):
                self.assertEqual(
                    SLOT_BUNDLE["targets"][slot]["workspace"]["root_path"],
                    "~/.bundle/${bundle.name}/${bundle.target}",
                )

    def test_ci_and_cd_never_find_it(self):
        # CI's validate loop globs bundles/*/databricks.yml with -t dev.
        self.assertFalse((BUNDLES / "slots" / "databricks.yml").exists())
        self.assertNotIn(
            fp.SLOT_EXPERIMENT_DIR, {b.dir for b in bundle_registry.BUNDLES}
        )
        self.assertNotIn("slots", bundle_registry.BY_KEY)

    def test_one_linked_experiment_per_slot_and_no_legacy_key(self):
        exps = SLOT_BUNDLE["resources"]["experiments"]
        self.assertEqual(set(exps), {fp.SLOT_EXPERIMENT_KEY})
        self.assertFalse(set(exps) & L.MLFLOW_LEGACY_EXPERIMENT_KEYS)
        self.assertEqual(set(SLOT_BUNDLE["resources"]), {"experiments"})
        exp = exps[fp.SLOT_EXPERIMENT_KEY]
        self.assertNotIn("permissions", exp)
        self.assertNotIn("grants", exp)
        loc = exp["trace_location"]["uc_trace_location"]
        self.assertEqual(loc["catalog"], "${var.catalog}")
        self.assertEqual(loc["schema"], "${var.lakercm_schema}")
        variables = SLOT_BUNDLE["variables"]
        self.assertNotIn("default", variables["catalog"])
        self.assertNotIn("default", variables["lakercm_schema"])
        self.assertIn(
            {"key": L.WAREHOUSE_TAG, "value": "${var.slot_warehouse_id}"}, exp["tags"]
        )

    def test_each_slot_matches_its_agent(self):
        exp = SLOT_BUNDLE["resources"]["experiments"][fp.SLOT_EXPERIMENT_KEY]
        loc = exp["trace_location"]["uc_trace_location"]
        env = {e["name"]: e.get("value") for e in AGENT["config"]["env"]}
        for slot in SLOTS:
            apps_vars = APPS["targets"][slot]["variables"]
            values = {
                **{k: str(v.get("default", "")) for k, v in VARIABLES.items()},
                **{k: str(v) for k, v in apps_vars.items()},
            }
            with self.subTest(slot=slot):
                name = exp["name"].replace("${bundle.target}", slot)
                self.assertEqual(name, _resolve(env["MLFLOW_EXPERIMENT_NAME"], values))
                prefix = loc["table_prefix"].replace("${bundle.target}", slot)
                self.assertEqual(prefix, f"{slot}_agent_traces")
                self.assertEqual(prefix, apps_vars["prod_table_prefix"])
                self.assertFalse(prefix.startswith("agent_traces"))
                self.assertEqual(
                    SLOT_BUNDLE["variables"]["app_warehouse_name"]["default"],
                    apps_vars["app_warehouse_name"],
                )

    def test_destroy_never_references_it(self):
        tree = ast.parse(Path(fp.__file__).read_text())
        (destroy,) = [
            n
            for n in ast.walk(tree)
            if isinstance(n, ast.FunctionDef) and n.name == "do_destroy"
        ]
        names = {n.id for n in ast.walk(destroy) if isinstance(n, ast.Name)}
        self.assertFalse(names & {"SLOT_EXPERIMENT_DIR", "SLOT_EXPERIMENT_BUNDLE"})
        self.assertNotIn("deploy_slot_experiment", names)
        self.assertNotIn("slots", ast.unparse(destroy))


class AgentAppResourcesTests(unittest.TestCase):
    def test_the_experiment_and_its_four_tables_are_app_resources(self):
        resources = {r["name"]: r for r in AGENT["resources"]}
        self.assertEqual(
            resources["traces-experiment"]["experiment"],
            {
                "experiment_id": "${var.mlflow_traces_experiment_id}",
                "permission": "CAN_EDIT",
            },
        )
        for table in ("spans", "logs", "metrics", "annotations"):
            for perm in ("SELECT", "MODIFY"):
                with self.subTest(table=table, perm=perm):
                    sec = resources[f"traces-{table}-{perm.lower()}"]["uc_securable"]
                    self.assertEqual(
                        sec,
                        {
                            "securable_full_name": "${var.catalog}.${var.lakercm_schema}."
                            f"${{var.prod_table_prefix}}_otel_{table}",
                            "securable_type": "TABLE",
                            "permission": perm,
                        },
                    )
        env = {e["name"]: e.get("value") for e in AGENT["config"]["env"]}
        self.assertEqual(
            env["MLFLOW_EXPERIMENT_ID"], "${var.mlflow_traces_experiment_id}"
        )
        self.assertEqual(_default("mlflow_traces_experiment_id"), "PENDING")


class GuardedDeployTests(unittest.TestCase):
    """Runner.guarded_experiment_deploy: validate, plan, check, apply that plan."""

    def runner(self, tmp, *, state=False, existing=()):
        import json
        import tempfile
        from types import SimpleNamespace
        from unittest import mock

        from databricks.sdk.errors import NotFound

        r = L.Runner.__new__(L.Runner)
        r.cfg = SimpleNamespace(target="pv3")
        r.dry_run = False
        r.bundle_dir = Path(tmp)
        r.bundle_name = "lakercm-mlflow-slots"
        r.log = mock.Mock()
        r.w = mock.Mock()
        r.w.workspace.get_status.side_effect = (
            (lambda path: SimpleNamespace()) if state else NotFound("no state")
        )

        def get_by_name(experiment_name):
            if experiment_name not in existing:
                raise NotFound("none")
            tags = [
                SimpleNamespace(
                    key=L.TRACE_DESTINATION_TAG, value="c.s.pv3_agent_traces"
                ),
                SimpleNamespace(key=L.WAREHOUSE_TAG, value="wh1"),
            ]
            return SimpleNamespace(
                experiment=SimpleNamespace(experiment_id="42", tags=tags)
            )

        r.w.experiments.get_by_name.side_effect = get_by_name
        self.validated = {
            "workspace": {"state_path": "/Workspace/Users/me/.bundle/x/pv3/state"},
            "resources": {
                "experiments": {
                    fp.SLOT_EXPERIMENT_KEY: {
                        "name": NAME,
                        "trace_location": {
                            "uc_trace_location": {
                                "catalog": "c",
                                "schema": "s",
                                "table_prefix": "pv3_agent_traces",
                            }
                        },
                        "tags": [{"key": L.WAREHOUSE_TAG, "value": "wh1"}],
                    }
                }
            },
        }
        self.calls = []
        self.plan = {
            "plan": {
                f"resources.experiments.{fp.SLOT_EXPERIMENT_KEY}": {"action": "create"}
            }
        }

        def run(cmd, cwd=None, capture_output=False, text=False, check=False):
            self.calls.append(cmd[:4] + (["--plan"] if "--plan" in cmd else []))
            if cmd[2] == "validate":
                return SimpleNamespace(
                    returncode=0, stdout=json.dumps(self.validated), stderr=""
                )
            if cmd[2] == "plan":
                return SimpleNamespace(
                    returncode=0, stdout=json.dumps(self.plan), stderr=""
                )
            self.applied = Path(cmd[cmd.index("--plan") + 1]).read_text()
            return SimpleNamespace(returncode=0)

        patch = mock.patch.object(L.subprocess, "run", side_effect=run)
        patch.start()
        self.addCleanup(patch.stop)
        del tempfile
        return r

    def test_a_first_deploy_applies_the_checked_plan_and_checks_the_link(self):
        import json
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            r = self.runner(tmp)
            linked = r.guarded_experiment_deploy(
                (fp.SLOT_EXPERIMENT_KEY,), create_needs_no_state=True, adopt=False
            )
        self.assertEqual([c[2] for c in self.calls], ["validate", "plan", "deploy"])
        self.assertEqual(self.calls[-1][-1], "--plan")
        self.assertEqual(json.loads(self.applied), self.plan)
        r.w.experiments.get_by_name.side_effect = None
        from types import SimpleNamespace

        r.w.experiments.get_by_name.return_value = SimpleNamespace(
            experiment=SimpleNamespace(
                experiment_id="42",
                tags=[
                    SimpleNamespace(
                        key=L.TRACE_DESTINATION_TAG, value="c.s.pv3_agent_traces"
                    ),
                    SimpleNamespace(key=L.WAREHOUSE_TAG, value="wh1"),
                ],
            )
        )
        self.assertEqual(
            r.check_experiment_links(linked), {fp.SLOT_EXPERIMENT_KEY: "42"}
        )
        r.w.experiments.get_by_name.return_value.experiment.tags = []
        with self.assertRaises(RuntimeError):
            r.check_experiment_links(linked)

    def test_a_create_on_a_slot_with_state_deploys_nothing(self):
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            r = self.runner(tmp, state=True)
            with self.assertRaisesRegex(RuntimeError, "lost experiment"):
                r.guarded_experiment_deploy(
                    (fp.SLOT_EXPERIMENT_KEY,), create_needs_no_state=True, adopt=False
                )
        self.assertNotIn("deploy", [c[2] for c in self.calls])

    def test_a_dropped_field_or_a_missing_location_deploys_nothing(self):
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            r = self.runner(tmp)
            del self.validated["resources"]["experiments"][fp.SLOT_EXPERIMENT_KEY][
                "trace_location"
            ]
            with self.assertRaisesRegex(RuntimeError, "trace_location"):
                r.guarded_experiment_deploy((fp.SLOT_EXPERIMENT_KEY,), adopt=False)
        self.assertEqual([c[2] for c in self.calls], ["validate"])


NAME = "/Shared/lakercm/slot-traces_pv3"


class ExperimentLinkCheckTests(unittest.TestCase):
    """check_experiment_links wants the whole destination, exactly.

    The resolved location is the one pv3's real create plan carried (the
    sanitized fixture), and the passing tag is the form read back live on
    pv3: <catalog>.lakercm_dev.pv3_agent_traces.
    """

    @staticmethod
    def live_resource() -> dict:
        import json

        plan = json.loads(
            (SCRIPTS / "tests/fixtures/w19_plan_slot_create.json").read_text()
        )
        key = f"resources.experiments.{fp.SLOT_EXPERIMENT_KEY}"
        return plan["plan"][key]["new_state"]["value"]

    def check(self, tags: dict[str, str], resource: dict | None = None):
        from types import SimpleNamespace
        from unittest import mock

        resource = resource or self.live_resource()
        r = L.Runner.__new__(L.Runner)
        r.log = mock.Mock()
        r.w = mock.Mock()
        r.w.experiments.get_by_name.return_value = SimpleNamespace(
            experiment=SimpleNamespace(
                experiment_id="42",
                tags=[SimpleNamespace(key=k, value=v) for k, v in tags.items()],
            )
        )
        return r.check_experiment_links({fp.SLOT_EXPERIMENT_KEY: resource})

    def test_the_live_destination_form_passes(self):
        loc = self.live_resource()["trace_location"]["uc_trace_location"]
        self.assertEqual(
            (loc["schema"], loc["table_prefix"]), ("lakercm_dev", "pv3_agent_traces")
        )
        self.assertEqual(
            self.check(
                {
                    L.TRACE_DESTINATION_TAG: "cat.lakercm_dev.pv3_agent_traces",
                    L.WAREHOUSE_TAG: "wh-1",
                }
            ),
            {fp.SLOT_EXPERIMENT_KEY: "42"},
        )

    def test_any_other_destination_fails(self):
        for dest in (
            "cat.lakercm_dev.WRONG_PREFIX",  # wrong prefix
            "cat.lakercm_dev.agent_traces",  # dev's prefix on a slot
            "cat.lakercm_dev2.pv3_agent_traces",  # lookalike schema
            "cat.xlakercm_dev.pv3_agent_traces",  # lookalike schema
            "cat.lakercm.pv3_agent_traces",  # the schema lakercm_dev starts with
            "cat.lakercm_dev.pv3_agent_traces_x",  # suffix
            "xcat.lakercm_dev.pv3_agent_traces",  # lookalike catalog
            "cat.lakercm_dev",  # catalog and schema only
            "cat.lakercm_dev.pv3_agent_traces.extra",  # trailing part
            "",  # empty tag
        ):
            with self.subTest(dest=dest):
                with self.assertRaisesRegex(
                    RuntimeError, "not linked to cat.lakercm_dev.pv3_agent_traces"
                ):
                    self.check({L.TRACE_DESTINATION_TAG: dest, L.WAREHOUSE_TAG: "wh-1"})

    def test_the_reviewers_cases_fail(self):
        resource = {
            "name": NAME,
            "trace_location": {
                "uc_trace_location": {
                    "catalog": "c",
                    "schema": "s",
                    "table_prefix": "pv3_agent_traces",
                }
            },
        }
        self.assertEqual(
            self.check({L.TRACE_DESTINATION_TAG: "c.s.pv3_agent_traces"}, resource),
            {fp.SLOT_EXPERIMENT_KEY: "42"},
        )
        for dest in (
            "c.s.WRONG_PREFIX",
            "c.s2.pv3_agent_traces",
            "c.xs.pv3_agent_traces",
            "c.s.pv3_agent_traces_x",
            "",
        ):
            with self.subTest(dest=dest):
                with self.assertRaisesRegex(
                    RuntimeError, "not linked to c.s.pv3_agent_traces"
                ):
                    self.check({L.TRACE_DESTINATION_TAG: dest}, resource)

    def test_a_missing_destination_tag_fails(self):
        with self.assertRaisesRegex(RuntimeError, "not linked to"):
            self.check({L.WAREHOUSE_TAG: "wh-1"})


if __name__ == "__main__":
    unittest.main()
