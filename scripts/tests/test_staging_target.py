"""The staging target: the exact release, on prod's settings, before prod.

Staging deploys into prod's workspace, next to prod, so it must equal prod
everywhere except its names, and none of its names may be prod's: an equal name
would deploy over a prod resource. These tests pin both, plus the per-bundle
blocks staging copies from prod, the two guards that keep staging CD-only
(scripts/deploy_all.py) and keep the preview slots off its branch
(scripts/factory_preview.py), and the pin that keeps a CD job on its
Environment's target (deploy.yml, deploy.sh, deploy_all.py).

Run from the repo root:
    python3 -m unittest scripts.tests.test_staging_target
"""

from __future__ import annotations

import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import yaml

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "scripts"))

import bundle_registry  # noqa: E402
import deploy_all  # noqa: E402
import factory_preview as fp  # noqa: E402

BUNDLES = REPO / "bundles"
SHARED = BUNDLES / "_shared"

# The values staging sets differently from prod: its names. Each must differ
# from prod's effective value.
STAGING_OWN = {
    "name_suffix",
    "app_name",
    "agent_app_name",
    "medical_documents_pipeline_name",
    "analytics_pipeline_name",
    "ehr_pipeline_name",
    "lakercm_schema",
    "app_warehouse_name",
    "rt_warehouse_name",
    "vector_search_endpoint",
    "lakebase_branch_id",
    "checkpoint_group_name",
}
# Logged deviations from prod: the periodic crons stay paused.
DEVIATIONS = {"schedule_pause_status": "PAUSED"}


def _load(path: Path) -> dict:
    return yaml.safe_load(path.read_text()) or {}


def _targets() -> dict:
    return _load(SHARED / "targets.yml")["targets"]


def _cd_env(target: str) -> dict[str, str]:
    """A CD job's env: GitHub Actions, pinned to the target's Environment, with
    the run ids Actions always sets."""
    return {
        "GITHUB_ACTIONS": "true",
        deploy_all.PINNED_TARGET_ENV: target,
        "GITHUB_RUN_ID": "45312248227",
        "GITHUB_RUN_ATTEMPT": "1",
    }


def _defaults() -> dict[str, str]:
    variables = _load(SHARED / "variables.yml")["variables"]
    return {k: str(v["default"]) for k, v in variables.items() if "default" in v}


def _effective(target: str) -> dict[str, str]:
    """A target's variables over the shared defaults (no env, no ${} expansion)."""
    values = _defaults()
    values.update(
        {k: str(v) for k, v in (_targets()[target].get("variables") or {}).items()}
    )
    return values


class TestStagingIsProd(unittest.TestCase):
    def setUp(self):
        targets = _targets()
        self.staging, self.prod = targets["staging"], targets["prod"]
        self.sv = self.staging["variables"]
        self.pv = self.prod["variables"]

    def test_it_runs_in_production_mode_with_prods_root_path(self):
        self.assertEqual(self.staging["mode"], self.prod["mode"])
        self.assertEqual(self.staging["workspace"], self.prod["workspace"])
        self.assertIn("${bundle.target}", self.staging["workspace"]["root_path"])
        self.assertNotIn("default", self.staging)

    def test_every_other_value_is_prods(self):
        for name, value in self.pv.items():
            if name in STAGING_OWN:
                continue
            with self.subTest(name=name):
                self.assertEqual(self.sv.get(name), value)

    def test_it_sets_only_its_names_and_the_logged_deviations(self):
        # Anything else it sets is prod's own value, copied.
        for name, value in self.sv.items():
            with self.subTest(name=name):
                if name in DEVIATIONS:
                    self.assertEqual(value, DEVIATIONS[name])
                    self.assertNotEqual(_effective("prod")[name], value)
                elif name not in STAGING_OWN:
                    self.assertEqual(value, self.pv.get(name))
        self.assertEqual(STAGING_OWN - set(self.sv), set())

    def test_none_of_its_names_is_prods(self):
        staging, prod = _effective("staging"), _effective("prod")
        for name in STAGING_OWN:
            with self.subTest(name=name):
                self.assertNotEqual(staging[name], prod[name])
                if name != "lakebase_branch_id":
                    self.assertIn("staging", staging[name])

    def test_the_names(self):
        # What QA and the other slices look for.
        self.assertEqual(self.sv["lakercm_schema"], "lakercm_staging")
        self.assertEqual(self.sv["app_name"], "lakercm-staging")
        self.assertEqual(self.sv["agent_app_name"], "lakercm-agent-staging")
        self.assertEqual(self.sv["name_suffix"], "_staging")
        # The input volume and the logged model derive from the schema and the
        # suffix, so they follow.
        defaults = _defaults()
        self.assertIn("${var.lakercm_schema}", defaults["documents_input_volume_path"])
        self.assertIn("${var.name_suffix}", defaults["agent_logged_model_name"])

    def test_its_lakebase_branch_is_a_child_of_prods_project(self):
        self.assertEqual(self.sv["lakebase_project_id"], self.pv["lakebase_project_id"])
        self.assertEqual(self.sv["lakebase_branch_id"], "staging")
        self.assertNotIn(self.sv["lakebase_branch_id"], {"production", "prod"})

    def test_its_own_vector_search_endpoint_not_devs(self):
        # Dev's CD sets grants on its endpoint authoritatively.
        dev = _effective("dev")
        self.assertNotEqual(
            self.sv["vector_search_endpoint"], dev["vector_search_endpoint"]
        )

    def test_it_leaves_routing_kg_and_the_ingest_trigger_at_prods_defaults(self):
        for name in (
            "agent_routing_enabled",
            "agent_llm_endpoint_low",
            "agent_llm_endpoint_med",
            "agent_llm_endpoint_high",
            "kg_enabled",
            "ingest_trigger_pause_status",
        ):
            with self.subTest(name=name):
                self.assertNotIn(name, self.sv)
                self.assertNotIn(name, self.pv)

    def test_the_dev_only_bundle_skips_it(self):
        self.assertFalse(bundle_registry.BY_KEY["ontobricks"].deploys_to("staging"))
        tiers = _load(BUNDLES / "ai_gateway" / "resources" / "model_services.yml")
        self.assertEqual(set(tiers["targets"]), {"dev"})


class TestPerBundleBlocks(unittest.TestCase):
    """Each bundle file's prod block, copied for staging."""

    # Files whose staging block differs from prod's on purpose.
    PROD_ONLY = {"bundles/lakebase/resources/prod_project.yml"}
    COMMENT_ONLY = {"bundles/ai_gateway/resources/agent_llm.yml"}

    def _files_with_targets(self):
        # The shared targets.yml is TestStagingIsProd's.
        for path in sorted(BUNDLES.rglob("*.yml")):
            if path.parent == SHARED:
                continue
            targets = _load(path).get("targets") or {}
            if "prod" in targets or "staging" in targets:
                yield str(path.relative_to(REPO)), targets

    def test_every_prod_block_has_its_staging_copy(self):
        seen = set()
        for rel, targets in self._files_with_targets():
            seen.add(rel)
            with self.subTest(file=rel):
                if rel in self.PROD_ONLY:
                    self.assertNotIn("staging", targets)
                elif rel in self.COMMENT_ONLY:
                    self._assert_comment_only(targets)
                else:
                    self.assertEqual(targets.get("staging"), targets.get("prod"))
        self.assertLessEqual(self.PROD_ONLY | self.COMMENT_ONLY, seen)

    def _assert_comment_only(self, targets):
        staging = targets["staging"]["resources"]["model_services"]["agent_llm"]
        prod = targets["prod"]["resources"]["model_services"]["agent_llm"]
        self.assertEqual(set(staging), {"comment"})
        self.assertEqual(set(prod), {"comment"})
        self.assertIn("(staging)", staging["comment"])
        self.assertEqual(staging["comment"].replace(" (staging)", ""), prod["comment"])

    def test_staging_declares_no_lakebase_project(self):
        # Its branch lives in prod's project; declaring one would plan a create
        # of `lakercm`.
        for path in sorted((BUNDLES / "lakebase").rglob("*.yml")):
            staging = (_load(path).get("targets") or {}).get("staging") or {}
            with self.subTest(file=path.name):
                self.assertNotIn("postgres_projects", staging.get("resources") or {})

    def test_its_pipelines_are_not_in_development_mode(self):
        # mode: production refuses a development pipeline.
        for name, key in (
            ("documents_pipeline.yml", "medical_documents_pipeline"),
            ("analytics_pipeline.yml", "review_analytics_pipeline"),
        ):
            doc = _load(BUNDLES / "pipelines" / "resources" / name)
            pipeline = doc["targets"]["staging"]["resources"]["pipelines"][key]
            with self.subTest(file=name):
                self.assertIs(pipeline["development"], False)


class TestStagingDeploysOnlyFromCD(unittest.TestCase):
    """G5: the deployer is a workspace admin in prod's workspace."""

    def _main(self, argv, env):
        with (
            mock.patch.object(sys, "argv", ["deploy_all.py", *argv]),
            mock.patch.dict(os.environ, env, clear=False),
            mock.patch.object(deploy_all, "gate_for") as gate,
            mock.patch.object(deploy_all, "load_config") as load_config,
            mock.patch.object(deploy_all, "Runner") as runner,
            mock.patch.object(deploy_all, "apply_bundle_state_isolation"),
            mock.patch.object(deploy_all, "preflight") as preflight,
        ):
            for name in ("GITHUB_ACTIONS", deploy_all.PINNED_TARGET_ENV):
                if env.get(name) is None:
                    os.environ.pop(name, None)
            try:
                code = deploy_all.main()
            except SystemExit as e:
                code = e.code
        self.preflight = preflight
        return code, gate, load_config, runner

    def test_refused_outside_github_actions(self):
        for env in ({}, {"GITHUB_ACTIONS": "false"}, {"GITHUB_ACTIONS": ""}):
            for extra in ([], ["--dry-run"], ["--stop-apps"], ["--only", "apps"]):
                with self.subTest(env=env, extra=extra):
                    code, gate, load_config, runner = self._main(
                        ["--target", "staging", *extra], env
                    )
                    self.assertEqual(code, 2)
                    gate.assert_not_called()
                    load_config.assert_not_called()
                    runner.assert_not_called()
                    self.preflight.assert_not_called()

    def test_dev_and_prod_keep_their_laptop_path(self):
        self.assertEqual(deploy_all.CD_ONLY_TARGETS, {"staging"})

    def test_stop_apps_stops_stagings_two_apps_and_deploys_nothing(self):
        code, gate, load_config, runner = self._main(
            ["--target", "staging", "--stop-apps"], _cd_env("staging")
        )
        self.assertEqual(code, 0)
        gate.assert_not_called()
        # G1 first: the app names it stops must be staging's.
        self.preflight.assert_called_once_with(
            "staging", dry_run=False, names_only=True
        )
        load_config.assert_called_once()
        self.assertEqual(load_config.call_args.args, ("staging",))
        runner.return_value.stop_apps.assert_called_once_with()
        runner.return_value.bundle_deploy.assert_not_called()

    def test_stop_apps_is_for_staging_only(self):
        for target in ("dev", "prod"):
            with self.subTest(target=target):
                code, gate, load_config, runner = self._main(
                    ["--target", target, "--stop-apps"], _cd_env(target)
                )
                self.assertEqual(code, 2)
                load_config.assert_not_called()
                runner.assert_not_called()


class TestTheTargetIsPinned(unittest.TestCase):
    """A CD job deploys its Environment's target, whatever the extra arguments
    say. deploy.yml appends a manual run's arguments after its own
    --target, and argparse keeps the last one, so `--target prod` on a
    staging-only run would deploy prod on staging's credential, past staging's
    preflight and prod's approval."""

    OTHER_TARGET = (
        ["--target", "prod"],
        ["--target=prod"],
        ["--targ", "prod"],
        ["--t=prod"],
    )

    def _main(self, argv, env):
        with (
            mock.patch.object(sys, "argv", ["deploy_all.py", *argv]),
            mock.patch.dict(os.environ, env, clear=False),
            mock.patch.object(deploy_all, "gate_for") as gate,
            mock.patch.object(deploy_all, "load_config") as load_config,
            mock.patch.object(deploy_all, "Runner") as runner,
            mock.patch.object(deploy_all, "preflight") as preflight,
            mock.patch.object(deploy_all, "stop_apps") as stop,
            mock.patch.object(deploy_all, "deploy_bundle") as deploy,
        ):
            if deploy_all.PINNED_TARGET_ENV not in env:
                os.environ.pop(deploy_all.PINNED_TARGET_ENV, None)
            with self.assertRaises(SystemExit) as ctx:
                deploy_all.main()
        for called in (gate, load_config, runner, preflight, stop, deploy):
            called.assert_not_called()
        return ctx.exception.code

    def test_deploy_all_refuses_another_target_in_any_spelling(self):
        for pinned in ("staging", "dev"):
            for extra in self.OTHER_TARGET:
                with self.subTest(pinned=pinned, extra=extra):
                    code = self._main(["--target", pinned, *extra], _cd_env(pinned))
                    self.assertEqual(code, 2)

    def test_deploy_all_refuses_an_unpinned_github_actions_run(self):
        for target in ("dev", "staging", "prod"):
            with self.subTest(target=target):
                code = self._main(["--target", target], {"GITHUB_ACTIONS": "true"})
                self.assertEqual(code, 2)

    def test_the_pin_itself(self):
        err = deploy_all.pinned_target_error
        self.assertIsNone(err("staging", _cd_env("staging")))
        self.assertIsNone(err("prod", {}))  # a laptop: no Environment, no pin
        self.assertIn("pinned to 'staging'", err("prod", _cd_env("staging")))
        self.assertIn("not set", err("dev", {"GITHUB_ACTIONS": "true"}))
        # A pin set by hand on a laptop is honored the same way.
        self.assertIsNotNone(err("prod", {deploy_all.PINNED_TARGET_ENV: "dev"}))

    def test_deploy_sh_takes_the_target_once(self):
        # It refuses in its argument loop, before it reads any env file or
        # authenticates (scripts/deploy.sh sources _deploy_env.sh after it).
        for args in (
            ["--target", "staging", "--target", "prod"],
            ["--target", "staging", "--target=prod"],
            ["--target", "staging", "--targ", "prod"],
            ["--target", "staging", "--only", "apps", "--t", "prod"],
            ["--target=prod"],
        ):
            with self.subTest(args=args):
                proc = subprocess.run(
                    ["bash", str(REPO / "scripts" / "deploy.sh"), *args],
                    capture_output=True,
                    text=True,
                    env={"PATH": os.environ.get("PATH", "/usr/bin:/bin")},
                )
                self.assertEqual(proc.returncode, 2, proc.stderr)
                self.assertIn("deploy.sh:", proc.stderr)
                self.assertNotIn("[deploy]", proc.stderr)

    def _deploy_steps(self):
        # Only a copy without .github/ skips: on a checkout that has CI, a
        # missing deploy.yml still fails here.
        if not (REPO / ".github").is_dir():
            self.skipTest("no CI in this copy: release archives leave .github/ out")
        job = _load(REPO / ".github" / "workflows" / "deploy.yml")["jobs"]["deploy"]
        return job, job["steps"]

    def _run_deploy_step(self, target, args="", pinned=None):
        """deploy.yml's Deploy step script, through the real deploy.sh and
        _deploy_env.sh in CI mode, with a stub `python3` in place of
        deploy_all.py. Returns (exit code, the stub's argv, its pin)."""
        _, steps = self._deploy_steps()
        (step,) = [s for s in steps if s.get("name", "").startswith("Deploy (")]
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "called"
            stub = Path(tmp) / "python3"
            stub.write_text(
                '#!/bin/sh\nprintf "%s\\n" "${LAKERCM_PINNED_TARGET:-}" "$@" > "$STUB_OUT"\n'
            )
            stub.chmod(0o755)
            env = {
                "PATH": f"{tmp}:{os.environ.get('PATH', '/usr/bin:/bin')}",
                "STUB_OUT": str(out),
                "GITHUB_ACTIONS": "true",
                # CI mode (_deploy_env.sh): a token and a host, no CLI call.
                "DATABRICKS_TOKEN": "not-a-real-token",
                "DATABRICKS_HOST": "https://example.invalid",
                "SKIP_FRONTEND_BUILD": "1",
                "DEPLOY_TARGET": target,
                "DEPLOY_ARGS": args,
                "DEPLOY_BEFORE": "",
            }
            if pinned is not None:
                env[deploy_all.PINNED_TARGET_ENV] = pinned
            proc = subprocess.run(
                ["bash", "-c", step["run"]],
                cwd=REPO,
                capture_output=True,
                text=True,
                env=env,
            )
            lines = out.read_text().splitlines() if out.exists() else None
        if lines is None:
            return proc.returncode, None, None
        return proc.returncode, lines[1:], lines[0]

    def test_every_cd_target_reaches_deploy_all_pinned(self):
        # deploy.yml sets the pin; deploy.sh sets it too when a caller didn't.
        for target in ("dev", "staging", "prod"):
            for pinned in (target, None):
                with self.subTest(target=target, pinned=pinned):
                    code, argv, pin = self._run_deploy_step(target, pinned=pinned)
                    self.assertEqual(code, 0)
                    self.assertEqual(argv[1:], ["--target", target])
                    self.assertTrue(argv[0].endswith("scripts/deploy_all.py"))
                    self.assertEqual(pin, target)

    def test_the_deploy_step_never_reaches_deploy_all_with_another_target(self):
        # Even past the check step: deploy.sh refuses on its own.
        for args in ("--target prod", "--only apps --target=prod", "--targ prod"):
            with self.subTest(args=args):
                code, argv, _ = self._run_deploy_step("dev", args, pinned="dev")
                self.assertEqual(code, 2)
                self.assertIsNone(argv)
        # A pin that disagrees with deploy.sh's --target.
        code, argv, _ = self._run_deploy_step("dev", pinned="staging")
        self.assertEqual(code, 2)
        self.assertIsNone(argv)

    def test_deploy_yml_pins_the_environments_target(self):
        job, steps = self._deploy_steps()
        (deploy,) = [s for s in steps if s.get("name", "").startswith("Deploy (")]
        self.assertEqual(job["environment"], "${{ inputs.target }}")
        self.assertEqual(
            deploy["env"][deploy_all.PINNED_TARGET_ENV], "${{ inputs.target }}"
        )
        self.assertEqual(deploy["env"]["DEPLOY_TARGET"], "${{ inputs.target }}")

    def test_deploy_yml_refuses_a_target_in_the_extras_before_any_credential(self):
        _, steps = self._deploy_steps()
        names = [s.get("name", "") for s in steps]
        check = next(i for i, n in enumerate(names) if n.startswith("Check the extra"))
        first_credential = next(
            i for i, s in enumerate(steps) if "secrets." in str(s.get("env", {}))
        )
        self.assertLess(check, first_credential)
        self.assertNotIn("secrets.", str(steps[check]))
        # Its failure stops the job: no later step (the Auth smoke check, the
        # Deploy step) runs after a failed step.
        self.assertNotIn("continue-on-error", steps[check])
        for step in steps[check + 1 :]:
            condition = str(step.get("if", ""))
            for escape in ("always()", "failure()", "cancelled()"):
                self.assertNotIn(escape, condition, step.get("name"))
        script = steps[check]["run"]
        for args, want in (
            ("", 0),
            ("--only apps", 0),
            ("--from jobs --skip-genie-space --full", 0),
            ("--target prod", 1),
            ("--only apps --target=prod", 1),
            ("--targ prod", 1),
            ("--ta prod", 1),
            ("--t prod", 1),
        ):
            with self.subTest(args=args):
                proc = subprocess.run(
                    ["bash", "-c", script],
                    capture_output=True,
                    text=True,
                    env={
                        "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
                        "DEPLOY_TARGET": "staging",
                        "DEPLOY_ARGS": args,
                    },
                )
                self.assertEqual(proc.returncode, want, proc.stdout + proc.stderr)


class TestSlotsStayOffStagingsBranch(unittest.TestCase):
    """G6: a preview slot never takes the staging branch id. (A slot's branch
    must also equal its own name and sit in dev's project, so this is the
    second of three refusals.)"""

    def test_stagings_branch_id_is_reserved(self):
        branch = _targets()["staging"]["variables"]["lakebase_branch_id"]
        self.assertIn(branch, fp.RESERVED_BRANCH_IDS)


if __name__ == "__main__":
    unittest.main()
