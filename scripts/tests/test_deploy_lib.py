"""Unit tests for the multi-bundle deploy primitives (scripts/_deploy_lib.py).

Run from the repo root (no pytest dependency — stdlib unittest, matching the
app test suites):

  python3 -m unittest scripts.tests.test_deploy_lib

Coverage:
  * prime_lookup_placeholders — the fresh-workspace FIRST-pass fallback that
    seeds BUNDLE_VAR_<id>=PENDING when the looked-up warehouse/pipeline doesn't
    exist yet, so the eager `lookup:` resolution in `bundle summary` can't
    hard-fail the deploy. Must be guarded (only primes an ABSENT id whose real
    resource is missing) and idempotent (no-op on an existing workspace).
  * state_root / bundle_state_dir / overrides_path / apply_bundle_state_isolation
    — the LAKERCM_STATE_ROOT isolation that keeps an alternate-workspace
    `prod` deploy's local state fully separate from the default serverless one.
    Unset == today's behavior exactly.

The only method that touches a live workspace is _resource_exists_by_name; the
tests stub it so they run fully offline. WorkspaceClient is stubbed too so no
auth/network happens at Runner construction.
"""

from __future__ import annotations

import os
import sys
import unittest
from pathlib import Path
from unittest import mock

_SCRIPTS_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, _SCRIPTS_DIR)

import _deploy_lib as L  # noqa: E402


class _FakeClock:
    """Stands in for Runner._clock and Runner._sleep: a sleep moves the clock at once."""

    def __init__(self):
        self.now = 0.0

    def __call__(self):
        return self.now

    def sleep(self, seconds):
        self.now += seconds


def _make_runner(monkeyed_exists):
    """Build a Runner with a canned Config and the workspace-hitting bits stubbed.

    monkeyed_exists(kind, name) -> bool stands in for _resource_exists_by_name.
    Its clock is a _FakeClock, so the post-roll health wait never really sleeps.
    """
    cfg = L.Config(
        target="prod",
        project_id="lakercm",
        branch_id="prod",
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
        # A test value, not variables.yml's.
        auto_verdict_threshold="0.85",
    )
    with mock.patch.object(L, "_workspace_client", return_value=object()):
        r = L.Runner(cfg)
    r._resource_exists_by_name = monkeyed_exists  # type: ignore[assignment]
    clock = _FakeClock()
    r._clock = clock
    r._sleep = clock.sleep
    return r


class TestRegistryDag(unittest.TestCase):
    """`needs` documents the edges and list order enforces them; keep them agreeing."""

    def test_every_need_deploys_earlier(self):
        import bundle_registry as R

        seen: set[str] = set()
        for spec in R.BUNDLES:
            for need in spec.needs:
                self.assertIn(
                    need, seen, f"{spec.key} needs {need}, which deploys later"
                )
            seen.add(spec.key)

    def test_code_grounding_and_retrieval_edges_are_declared(self):
        # Sixth review: both dependencies existed only implicitly, via ordering.
        import bundle_registry as R

        needs = {spec.key: spec.needs for spec in R.BUNDLES}
        self.assertIn("reference_data", needs["pipelines"])

    def test_the_policy_corpus_replaces_the_vector_index(self):
        # The agent's search_payer_policy reads Lakebase, so no
        # deploy creates or syncs the Vector Search index, and apps no longer
        # needs that bundle. The strict seed follows the roll (whose staging
        # reads check is in apps_deploy) and the start: it waits for the table
        # the reviewer's boot migration creates.
        import bundle_registry as R

        steps = [step for spec in R.BUNDLES for step in spec.pre + spec.post]
        self.assertNotIn("vector_index", steps)
        self.assertNotIn("vector_search", R.BY_KEY["apps"].needs)
        post = R.BY_KEY["apps"].post
        self.assertEqual(steps.count("policy_corpus"), 1)
        self.assertLess(post.index("apps_deploy"), post.index("policy_corpus"))
        self.assertLess(post.index("start_apps"), post.index("policy_corpus"))

    def test_the_dead_vector_index_step_and_flag_are_gone(self):
        # No bundle lists vector_index, so its
        # dispatch, its --skip-vector-index flag and the provisioning method
        # it called go. A bundle that lists it again fails as an unknown step.
        import deploy_all
        from bundle_registry import BY_KEY

        self.assertFalse(hasattr(L.Runner, "provision_vector_index"))
        r = mock.Mock()
        with self.assertRaisesRegex(ValueError, "unknown step 'vector_index'"):
            deploy_all._run_step(
                "vector_index", BY_KEY["vector_search"], r, r.cfg, "dev", mock.Mock()
            )
        r.provision_vector_index.assert_not_called()
        argv = ["deploy_all.py", "--target", "dev", "--skip-vector-index"]
        with (
            mock.patch.object(L.sys, "argv", argv),
            mock.patch("sys.stderr"),
            self.assertRaises(SystemExit) as exit_,
        ):
            deploy_all.main()
        self.assertEqual(exit_.exception.code, 2)


class TestSeedPolicyCorpus(unittest.TestCase):
    """The strict post-apps seed of public.policy_chunks, as the deployer."""

    def _cmd_env(self, **cfg):
        r = _make_runner(lambda kind, name: True)
        r.dry_run = False
        r.cfg.project_id, r.cfg.branch_id = "lakercm", "production"
        for k, v in cfg.items():
            setattr(r.cfg, k, v)
        with (
            mock.patch.dict(L.os.environ, {"PGUSER": "reviewer-sp"}),
            mock.patch.object(L.subprocess, "run") as run,
        ):
            r.seed_policy_corpus()
        [call] = run.call_args_list
        self.assertTrue(call.kwargs["check"])
        return call.args[0], call.kwargs["env"]

    def test_it_seeds_this_branch_strictly_as_the_deployer(self):
        cmd, env = self._cmd_env(pg_host="ep-x.database.example.com")
        self.assertTrue(cmd[1].endswith("reviewer_app/services/policy_corpus.py"))
        self.assertEqual(
            cmd[cmd.index("--endpoint") + 1],
            "projects/lakercm/branches/production/endpoints/primary",
        )
        self.assertEqual(cmd[cmd.index("--host") + 1], "ep-x.database.example.com")
        self.assertIn("--strict", cmd)
        # No reader check here; the reviewer boot's reconcile owns it.
        self.assertNotIn("--reader-role", cmd)
        # The deployer connects as itself, never as a leftover PGUSER.
        self.assertNotIn("PGUSER", env)

    def test_an_unresolved_host_is_left_to_the_endpoint_lookup(self):
        for host in ("", "PENDING"):
            with self.subTest(host=host):
                cmd, _ = self._cmd_env(pg_host=host)
                self.assertNotIn("--host", cmd)

    def test_a_dry_run_runs_nothing(self):
        r = _make_runner(lambda kind, name: True)
        r.dry_run = True
        with mock.patch.object(L.subprocess, "run") as run:
            r.seed_policy_corpus()
        run.assert_not_called()

    def test_deploy_all_runs_it_for_the_policy_corpus_step(self):
        import deploy_all
        from bundle_registry import BY_KEY

        r = mock.Mock()
        deploy_all._run_step(
            "policy_corpus", BY_KEY["apps"], r, r.cfg, "dev", mock.Mock()
        )
        r.seed_policy_corpus.assert_called_once_with()

    def test_the_script_it_runs_refuses_a_slot_branch(self):
        # Belt and braces: a slot never gets a worker Postgres connection.
        import importlib.util

        path = L.REPO_ROOT / "reviewer_app" / "services" / "policy_corpus.py"
        spec = importlib.util.spec_from_file_location("policy_corpus_cli", path)
        pc = importlib.util.module_from_spec(spec)
        L.sys.modules[spec.name] = pc
        try:
            spec.loader.exec_module(pc)
            with mock.patch("sys.stderr"):
                code = pc.main(
                    [
                        "--endpoint",
                        "projects/lakercm/branches/pv2/endpoints/primary",
                        "--strict",
                    ],
                    conn_factory=lambda: self.fail("must not connect"),
                )
        finally:
            L.sys.modules.pop(spec.name, None)
        self.assertEqual(code, 2)


class TestConfigCarriesProvisioningVars(unittest.TestCase):
    """The vector-index and governance steps read the RESOLVED bundle values.

    Sixth review: they read os.environ with hardcoded fallbacks, so a
    targets.yml override never reached them, and the defaults lived in three
    places that could drift.
    """

    def test_defaults_match_the_bundle_variables(self):
        import yaml

        variables = yaml.safe_load(
            (L.REPO_ROOT / "bundles" / "_shared" / "variables.yml").read_text()
        )["variables"]
        self.assertEqual(
            L.Config.vector_search_endpoint,
            variables["vector_search_endpoint"]["default"],
        )
        self.assertEqual(
            L.Config.phi_reader_group, variables["phi_reader_group"]["default"]
        )
        self.assertEqual(
            L.Config.app_warehouse_name,
            variables["app_warehouse_name"]["default"],
        )
        self.assertEqual(
            L.Config.rt_warehouse_name,
            variables["rt_warehouse_name"]["default"],
        )

    def test_resolved_warehouse_reaches_every_sql_provisioning_step(self):
        # Seventh review: these read os.environ, so a targets.yml warehouse
        # override never reached them.
        r = _make_runner(lambda kind, name: True)
        r.cfg.app_warehouse_name = "custom-warehouse"
        r.cfg.reviewer_sp_client_id = r.cfg.agent_sp_client_id = "sp"
        r.dry_run = False
        with mock.patch.object(L.subprocess, "run") as run:
            for step in (
                r.provision_reference_data,
                r.provision_semantic_layer,
                r.provision_governance_layer,
            ):
                step()
        for call in run.call_args_list:
            cmd = call.args[0]
            self.assertEqual(cmd[cmd.index("--warehouse-name") + 1], "custom-warehouse")
        self.assertEqual(len(run.call_args_list), 3)

    def test_resolved_values_reach_the_scripts(self):
        r = _make_runner(lambda kind, name: True)
        r.cfg.phi_reader_group = "custom-phi-group"
        r.dry_run = False
        with mock.patch.object(L.subprocess, "run") as run:
            r.provision_governance_layer()
        [governance_cmd] = [c.args[0] for c in run.call_args_list]
        self.assertEqual(
            governance_cmd[governance_cmd.index("--phi-group") + 1], "custom-phi-group"
        )
        self.assertNotIn("--if-missing", governance_cmd)

    def test_the_threshold_comes_from_the_bundle_and_has_no_default_here(self):
        # Pending_queue_breakdown's buckets use the configured
        # auto_verdict_threshold. The Config default is blank on purpose, so
        # variables.yml stays the one place the number lives.
        self.assertEqual(L.Config.auto_verdict_threshold, "")
        self.assertNotIn(
            "0.92", (L.REPO_ROOT / "scripts" / "_deploy_lib.py").read_text()
        )
        summary = {
            "variables": {
                "catalog": {"value": "cat"},
                "auto_verdict_threshold": {"value": "0.77"},
            }
        }
        with mock.patch.object(L, "_bundle_summary", return_value=summary):
            self.assertEqual(L.load_config("dev").auto_verdict_threshold, "0.77")
        with mock.patch.object(
            L,
            "_bundle_summary",
            return_value={"variables": {"catalog": {"value": "c"}}},
        ):
            self.assertEqual(L.load_config("dev").auto_verdict_threshold, "")

    def test_the_threshold_reaches_both_semantic_layer_passes(self):
        r = _make_runner(lambda kind, name: True)
        r.cfg.auto_verdict_threshold = "0.77"
        r.dry_run = False
        with mock.patch.object(L.subprocess, "run") as run:
            r.provision_semantic_layer()
            r.provision_semantic_layer(if_missing=True)
        for cmd in (c.args[0] for c in run.call_args_list):
            with self.subTest(if_missing="--if-missing" in cmd):
                self.assertTrue(cmd[1].endswith("create_semantic_layer.py"))
                self.assertEqual(cmd[cmd.index("--auto-verdict-threshold") + 1], "0.77")
        self.assertEqual(len(run.call_args_list), 2)

    def test_a_blank_threshold_is_refused_before_the_script_runs(self):
        for dry_run in (False, True):
            for if_missing in (False, True):
                with self.subTest(dry_run=dry_run, if_missing=if_missing):
                    r = _make_runner(lambda kind, name: True)
                    r.cfg.auto_verdict_threshold = " "
                    r.dry_run = dry_run
                    with (
                        mock.patch.object(L.subprocess, "run") as run,
                        mock.patch.object(r, "log") as log,
                    ):
                        with self.assertRaises(RuntimeError) as ctx:
                            r.provision_semantic_layer(if_missing=if_missing)
                    self.assertIn("auto_verdict_threshold", str(ctx.exception))
                    run.assert_not_called()
                    log.assert_not_called()

    def test_the_apps_bundles_governance_pass_only_adds_whats_missing(self):
        # Dim_document_secure on a new environment (bundle_registry).
        r = _make_runner(lambda kind, name: True)
        r.dry_run = False
        with mock.patch.object(L.subprocess, "run") as run:
            r.provision_governance_layer(if_missing=True)
        cmd = run.call_args.args[0]
        self.assertTrue(cmd[1].endswith("create_governance_layer.py"))
        self.assertEqual(cmd[-1], "--if-missing")


class TestDevCoexistsWithProd(unittest.TestCase):
    """dev shares a workspace with prod, so nothing it deploys may share a name.

    On the CI dev workspace (which also hosts a laptop prod deploy),
    `mode: development` renamed the schema dev_<user>_lakercm_dev while
    every pipeline, script and app expected lakercm_dev; the warehouse
    lookup resolved PROD's warehouse; the jobs pointed at prod's experiments;
    and dev targeted prod's Lakebase branch, prod's database.
    """

    @classmethod
    def setUpClass(cls):
        import glob

        import yaml

        root = L.REPO_ROOT / "bundles"
        targets = yaml.safe_load((root / "_shared" / "targets.yml").read_text())[
            "targets"
        ]
        cls.dev, cls.prod = targets["dev"], targets["prod"]
        cls.jobs_text = "".join(
            Path(p).read_text() for p in glob.glob(str(root / "jobs/resources/*.yml"))
        )
        cls.jobs = yaml.safe_load(cls.jobs_text)["resources"]["jobs"]
        cls.alerts_text = (root / "observability/resources/obs_alerts.yml").read_text()

    def test_dev_is_not_development_mode(self):
        # Its "[dev <user>] " prefix cannot be switched off.
        self.assertNotIn("mode", self.dev)
        self.assertEqual(self.dev["presets"]["trigger_pause_status"], "PAUSED")

    def test_dev_overrides_every_name_prod_would_share(self):
        v = self.dev["variables"]
        self.assertEqual(v["name_suffix"], "_dev")
        self.assertTrue(v["app_warehouse_name"].endswith("_dev"))
        self.assertTrue(v["rt_warehouse_name"].endswith("_dev"))
        self.assertTrue(v["vector_search_endpoint"].endswith("-dev"))
        # Both targets use their project's default `production` branch, so the
        # project is what keeps dev out of prod's database.
        self.assertNotEqual(
            v["lakebase_project_id"], self.prod["variables"]["lakebase_project_id"]
        )
        self.assertNotEqual(
            v["checkpoint_group_name"], self.prod["variables"]["checkpoint_group_name"]
        )

    def test_every_job_name_and_experiment_is_suffixed(self):
        for key, job in self.jobs.items():
            with self.subTest(job=key):
                self.assertIn("${var.name_suffix}", job["name"])
                for task in job.get("tasks", []):
                    params = (task.get("notebook_task") or {}).get(
                        "base_parameters"
                    ) or {}
                    if "mlflow_experiment" in params:
                        self.assertIn("${var.name_suffix}", params["mlflow_experiment"])

    def test_dev_pauses_every_schedule(self):
        self.assertEqual(self.dev["variables"]["schedule_pause_status"], "PAUSED")
        for name, text in (("jobs", self.jobs_text), ("alerts", self.alerts_text)):
            with self.subTest(bundle=name):
                self.assertNotIn("pause_status: UNPAUSED", text)
                # Quoted: the alert schedules are flow mappings ({ ... }), where
                # an unquoted ${var...} opens a nested mapping.
                self.assertIn('pause_status: "${var.schedule_pause_status}"', text)


class TestFreshWorkspaceAppBootstrap(unittest.TestCase):
    """The first deploy to a brand-new workspace failed at the FIRST bundle.

    Five bundles grant to the two app service principals, which did not exist
    until the ninth bundle created the apps: "Principal:
    ServicePrincipalName(PENDING) does not exist" (the dev CD target).
    """

    _SP_VARS = ("BUNDLE_VAR_reviewer_sp_client_id", "BUNDLE_VAR_agent_sp_client_id")

    def setUp(self):
        self._saved = {k: os.environ.get(k) for k in self._SP_VARS}

    def tearDown(self):
        for k, v in self._saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v

    def _runner(self, existing):
        from types import SimpleNamespace

        r = _make_runner(lambda kind, name: True)
        apps = {
            name: SimpleNamespace(service_principal_client_id=f"sp-{name}")
            for name in existing
        }

        def get(name):
            if name not in apps:
                raise L.NotFound(f"app {name} does not exist")
            return apps[name]

        def create(app, no_compute=None):
            apps[app.name] = SimpleNamespace(
                service_principal_client_id=f"sp-{app.name}"
            )
            return object()

        r.w = SimpleNamespace(
            apps=SimpleNamespace(get=get, create=mock.Mock(side_effect=create))
        )
        return r, apps

    def test_missing_apps_are_created_without_compute(self):
        r, apps = self._runner(existing=["lakercm"])
        self.assertEqual(r.bootstrap_apps(), ["lakercm-agent"])
        r.w.apps.create.assert_called_once()
        self.assertIs(r.w.apps.create.call_args.kwargs["no_compute"], True)
        self.assertIn("lakercm-agent", apps)

    def test_an_existing_workspace_is_untouched(self):
        r, _ = self._runner(existing=["lakercm", "lakercm-agent"])
        self.assertEqual(r.bootstrap_apps(), [])
        r.w.apps.create.assert_not_called()

    def test_the_new_service_principals_reach_every_later_bundle(self):
        r, _ = self._runner(existing=[])
        r.cfg.reviewer_sp_client_id = r.cfg.agent_sp_client_id = "PENDING"
        r.bootstrap_apps()
        with mock.patch.object(L, "write_override"):
            self.assertTrue(r.sync_sp_client_ids())
        self.assertEqual(os.environ["BUNDLE_VAR_reviewer_sp_client_id"], "sp-lakercm")
        self.assertEqual(
            os.environ["BUNDLE_VAR_agent_sp_client_id"], "sp-lakercm-agent"
        )

    def test_an_unmanaged_app_that_exists_is_bound_before_the_deploy(self):
        r, _ = self._runner(existing=["lakercm", "lakercm-agent"])
        summary = {
            "resources": {
                "apps": {
                    "lakercm_app": {"name": "lakercm"},
                    "lakercm_agent_app": {
                        "name": "lakercm-agent",
                        "id": "lakercm-agent",
                    },
                }
            }
        }
        with (
            mock.patch.object(L, "_bundle_summary", return_value=summary),
            mock.patch.object(L.subprocess, "run") as run,
        ):
            self.assertEqual(r.bind_existing_apps(), ["lakercm"])
        run.assert_called_once()
        cmd = run.call_args.args[0]
        self.assertEqual(
            cmd[:6],
            [
                "databricks",
                "bundle",
                "deployment",
                "bind",
                "lakercm_app",
                "lakercm",
            ],
        )
        self.assertIn("--auto-approve", cmd)

    def test_an_app_that_does_not_exist_is_left_for_the_deploy_to_create(self):
        r, _ = self._runner(existing=[])
        summary = {"resources": {"apps": {"lakercm_app": {"name": "lakercm"}}}}
        with (
            mock.patch.object(L, "_bundle_summary", return_value=summary),
            mock.patch.object(L.subprocess, "run") as run,
        ):
            self.assertEqual(r.bind_existing_apps(), [])
        run.assert_not_called()

    def test_bootstrap_runs_before_the_sync_and_bind_before_the_apps_deploy(self):
        import ast

        import bundle_registry as R

        self.assertEqual(R.BY_KEY["apps"].pre[0], "bind_existing_apps")
        tree = ast.parse((L.REPO_ROOT / "scripts" / "deploy_all.py").read_text())
        (main,) = [n for n in tree.body if getattr(n, "name", None) == "main"]
        calls = [
            n.func.attr
            for n in ast.walk(main)
            if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)
        ]
        self.assertLess(
            calls.index("bootstrap_apps"), calls.index("sync_sp_client_ids")
        )


_ROLL_KEYS = {"lakercm_app": "lakercm", "lakercm_agent_app": "lakercm-agent"}


def _app(app_state, compute_state="ACTIVE", message=""):
    """What apps.get returns, cut down to the fields the roll reads."""
    from types import SimpleNamespace

    return SimpleNamespace(
        compute_status=SimpleNamespace(state=SimpleNamespace(value=compute_state)),
        app_status=SimpleNamespace(
            state=SimpleNamespace(value=app_state), message=message
        ),
        active_deployment=None,
        pending_deployment=None,
    )


class TestAppRoll(unittest.TestCase):
    """bootstrap_apps leaves a fresh workspace's apps STOPPED with no deployment,
    and the roll skipped every STOPPED app. start_apps then started compute with
    nothing to run, so the reviewer app never booted or ran its migrations.

    A deployed app that was then stopped looks the same: live on slot pv2
    (2026-11-20) the API read compute STOPPED, app UNAVAILABLE, and no active
    or pending deployment. `bundle run` starts either one, then deploys. A
    branch that started a deployed app first never ran live, so it's gone."""

    def _roll(self, run_fails=()):
        from types import SimpleNamespace

        r = _make_runner(lambda kind, name: True)
        r.dry_run = False
        logs: list[str] = []
        r.log = logs.append
        apps = {name: ("UNAVAILABLE", "STOPPED") for name in _ROLL_KEYS.values()}
        events = []
        r.w = SimpleNamespace(
            apps=SimpleNamespace(
                get=lambda name: _app(*apps[name]),
                start_and_wait=lambda name: events.append(("start", name)),
            )
        )

        def run(cmd, cwd=None, check=False):
            events.append(("run", cmd[3]))
            if cmd[3] in run_fails:
                raise L.subprocess.CalledProcessError(1, cmd)
            # What `bundle run` does to a STOPPED app: start it, then deploy.
            apps[_ROLL_KEYS[cmd[3]]] = ("RUNNING", "ACTIVE")

        with mock.patch.object(L.subprocess, "run", side_effect=run):
            try:
                r.apps_deploy()
            except RuntimeError as e:
                return events, logs, e
        return events, logs, None

    def test_a_stopped_app_is_left_to_bundle_run_to_start_and_deploy(self):
        events, _logs, err = self._roll()
        self.assertIsNone(err)
        self.assertEqual(events, [("run", "lakercm_app"), ("run", "lakercm_agent_app")])

    def test_the_log_says_what_happens_to_a_stopped_app(self):
        _events, logs, _err = self._roll()
        for name in _ROLL_KEYS.values():
            self.assertIn(
                f"App {name!r} is STOPPED — `bundle run` starts it, then deploys "
                f"this source",
                logs,
            )
        self.assertFalse([m for m in logs if "never deployed" in m])

    def test_a_stopped_app_that_will_not_start_fails_the_deploy(self):
        # `bundle run` starts it, so a start that fails is a roll that fails.
        events, _logs, err = self._roll(run_fails={"lakercm_app"})
        self.assertEqual(events, [("run", "lakercm_app"), ("run", "lakercm_agent_app")])
        self.assertIsNotNone(err)
        self.assertIn("app roll failed for lakercm:", str(err))


class TestRollHealthGate(unittest.TestCase):
    """`bundle run` exits 0 once the deployment is SUCCEEDED, which is when the
    app's process starts, before Uvicorn runs its startup hooks. Live on slot pv2
    (2026-11-20) the agent with a startup that raised read RUNNING at the end
    of a deploy that exited 0, and CRASHED within 71 s of its deployment. So a
    rolled app has to stay RUNNING through the settle window, or the deploy
    fails and names it."""

    def _deploy(
        self, timeline=None, only_dirs=None, settle=None, roll_s=None, read_s=None
    ):
        """Roll with each app's reads following `timeline`.

        timeline maps an app to (seconds after its roll, app state[, compute
        state]) steps; apps.get reads the last step that has started. An app
        with no timeline stays RUNNING, compute ACTIVE. roll_s maps a bundle
        key to how long its `bundle run` takes. read_s maps an app to how long
        each of its post-roll status reads takes, in order; the state is the
        one when the read returns. A read longer than the timeout the wait
        gives it is cut off there, as Runner._read_app_status does for real.
        """
        from types import SimpleNamespace

        timeline = timeline or {}
        roll_s = roll_s or {}
        read_s = {name: list(delays) for name, delays in (read_s or {}).items()}
        r = _make_runner(lambda kind, name: True)
        r.dry_run = False
        logs: list[str] = []
        r.log = logs.append
        clock = r._clock
        rolled_at: dict[str, float] = {}
        self.reads: list[str] = []
        self.read_timeouts: list[float] = []

        def get(name):
            self.reads.append(name)
            step = ("RUNNING", "ACTIVE")
            if name in rolled_at:
                for t, *states in timeline.get(name, []):
                    if clock() - rolled_at[name] >= t:
                        step = (states + ["ACTIVE"])[:2]
            message = "App crashed unexpectedly" if step[0] == "CRASHED" else ""
            return _app(step[0], step[1], message)

        r.w = SimpleNamespace(apps=SimpleNamespace(get=get))

        def read_app_status(name, timeout_s):
            self.read_timeouts.append(timeout_s)
            delay = read_s[name].pop(0) if read_s.get(name) else 0
            if delay > timeout_s:
                clock.sleep(timeout_s)
                raise TimeoutError(f"no answer within {timeout_s:.0f}s")
            clock.sleep(delay)
            return get(name)

        r._read_app_status = read_app_status

        def run(cmd, cwd=None, check=False):
            clock.sleep(roll_s.get(cmd[3], 0))
            rolled_at[_ROLL_KEYS[cmd[3]]] = clock()

        with (
            mock.patch.object(L.subprocess, "run", side_effect=run),
            mock.patch.dict(os.environ),
        ):
            os.environ.pop(L.ROLL_SETTLE_ENV, None)
            if settle is not None:
                os.environ[L.ROLL_SETTLE_ENV] = settle
            try:
                r.apps_deploy(only_dirs)
            except RuntimeError as e:
                return clock.now, logs, e
        return clock.now, logs, None

    def test_an_app_that_crashes_after_its_deployment_succeeded_fails_the_deploy(
        self,
    ):
        elapsed, logs, err = self._deploy(
            {"lakercm-agent": [(0, "RUNNING"), (40, "CRASHED")]}
        )
        self.assertIsNotNone(err)
        self.assertIn("app roll failed for lakercm-agent:", str(err))
        # It fails at the first read that sees CRASHED, not at the timeout.
        self.assertIn(
            "  lakercm-agent is app CRASHED, compute ACTIVE 40s after its roll: "
            "App crashed unexpectedly",
            logs,
        )
        # The reviewer still has to settle, so the wait runs its window.
        self.assertIn("  lakercm stayed RUNNING for 150s after its roll", logs)
        self.assertEqual(elapsed, L.ROLL_SETTLE_DEFAULT_S)

    def test_apps_that_stay_running_through_the_window_pass(self):
        elapsed, logs, err = self._deploy()
        self.assertIsNone(err)
        self.assertEqual(elapsed, L.ROLL_SETTLE_DEFAULT_S)
        for name in _ROLL_KEYS.values():
            self.assertIn(f"  {name} stayed RUNNING for 150s after its roll", logs)

    def test_an_app_that_never_settles_fails_at_the_timeout(self):
        elapsed, logs, err = self._deploy({"lakercm": [(0, "DEPLOYING")]})
        self.assertIsNotNone(err)
        self.assertIn("app roll failed for lakercm:", str(err))
        self.assertEqual(elapsed, L.ROLL_SETTLE_DEFAULT_S + L.ROLL_HEALTH_GRACE_S)
        self.assertIn(
            "  lakercm wasn't RUNNING for 150s within 450s (last read: app "
            "DEPLOYING, compute ACTIVE)",
            logs,
        )

    def test_a_slow_agent_roll_does_not_use_up_the_reviewers_time(self):
        # The agent's `bundle run` took 3m46s on pv2's first deploy, and the
        # polls only start after it. 400 s here is past the 300 s grace.
        elapsed, _logs, err = self._deploy(roll_s={"lakercm_agent_app": 400})
        self.assertIsNone(err)
        self.assertEqual(elapsed, 400 + L.ROLL_SETTLE_DEFAULT_S)

    def test_a_crash_during_the_other_apps_roll_is_still_caught(self):
        _elapsed, logs, err = self._deploy(
            {"lakercm": [(60, "CRASHED")]}, roll_s={"lakercm_agent_app": 240}
        )
        self.assertIn("app roll failed for lakercm:", str(err))
        self.assertIn(
            "  lakercm is app CRASHED, compute ACTIVE 240s after its roll: "
            "App crashed unexpectedly",
            logs,
        )

    def test_a_slow_read_doesnt_count_as_time_seen_running(self):
        # The window counts from when a slow first read returned (50 s), so the
        # app passes at 50 + 150 s, not at 150 s.
        elapsed, logs, err = self._deploy(read_s={"lakercm-agent": [50]})
        self.assertIsNone(err)
        self.assertEqual(elapsed, 50 + L.ROLL_SETTLE_DEFAULT_S)
        self.assertIn("  lakercm-agent stayed RUNNING for 150s after its roll", logs)

    def test_the_reviewers_140s_read_is_cut_off_and_doesnt_count(self):
        # A first read that answers RUNNING at
        # 140 s let the app pass at 150 s. Now it's cut off at 60 s and counts as
        # unknown, so the stretch starts at the next read (60 + 10 s).
        elapsed, _logs, err = self._deploy(read_s={"lakercm-agent": [140]})
        self.assertIsNone(err)
        self.assertEqual(elapsed, 70 + L.ROLL_SETTLE_DEFAULT_S)

    def test_a_crash_after_a_slow_read_is_still_caught(self):
        # A 140 s read passed the app at 150 s, and the crash at
        # 180 s went unseen.
        _elapsed, logs, err = self._deploy(
            {"lakercm-agent": [(0, "RUNNING"), (180, "CRASHED")]},
            read_s={"lakercm-agent": [140]},
        )
        self.assertIn("app roll failed for lakercm-agent:", str(err))
        self.assertIn(
            "  lakercm-agent is app CRASHED, compute ACTIVE 180s after its roll: "
            "App crashed unexpectedly",
            logs,
        )

    def test_a_status_read_that_never_answers_cannot_stretch_the_deadline(self):
        # The SDK's own retries held one read
        # for minutes, and the wait ran to 1,210 s instead of 450 s.
        elapsed, logs, err = self._deploy(read_s={"lakercm-agent": [10_000] * 20})
        self.assertEqual(elapsed, L.ROLL_SETTLE_DEFAULT_S + L.ROLL_HEALTH_GRACE_S)
        self.assertIn("app roll failed for lakercm-agent:", str(err))
        self.assertNotIn("lakercm,", str(err))
        self.assertIn(
            "  could not read lakercm-agent's status: TimeoutError: no answer "
            "within 60s",
            logs,
        )
        self.assertIn(
            "  lakercm-agent wasn't RUNNING for 150s within 450s (last read: app "
            "unknown, compute unknown)",
            logs,
        )
        # Every read is capped at 60 s, and the last one at the time left.
        self.assertLessEqual(max(self.read_timeouts), L.ROLL_HEALTH_READ_TIMEOUT_S)
        self.assertEqual(self.read_timeouts[-1], 30)

    def test_slow_reads_on_both_apps_that_answer_still_pass(self):
        # Each read takes 50 s. Both pass once a read sent 150 s after their
        # first RUNNING answer comes back RUNNING: 220 s and 270 s, ending at 320.
        elapsed, logs, err = self._deploy(
            read_s={name: [50] * 5 for name in _ROLL_KEYS.values()}
        )
        self.assertIsNone(err)
        self.assertEqual(elapsed, 320)
        for name in _ROLL_KEYS.values():
            self.assertIn(f"  {name} stayed RUNNING for 170s after its roll", logs)

    def test_hung_reads_on_both_apps_end_at_the_deadline(self):
        # 300 s reads on both apps ran the wait to 1,210 s.
        elapsed, logs, err = self._deploy(
            read_s={name: [300] * 20 for name in _ROLL_KEYS.values()}
        )
        self.assertEqual(elapsed, L.ROLL_SETTLE_DEFAULT_S + L.ROLL_HEALTH_GRACE_S)
        self.assertIn("app roll failed for lakercm, lakercm-agent:", str(err))
        self.assertLessEqual(max(self.read_timeouts), L.ROLL_HEALTH_READ_TIMEOUT_S)

    def test_a_hung_read_of_one_app_does_not_starve_the_other(self):
        _elapsed, logs, err = self._deploy(read_s={"lakercm-agent": [10_000] * 20})
        self.assertIn("  lakercm stayed RUNNING for 210s after its roll", logs)
        self.assertNotIn("for lakercm,", str(err))

    def test_any_other_state_restarts_the_running_stretch(self):
        elapsed, _logs, err = self._deploy(
            {"lakercm": [(0, "RUNNING"), (100, "DEPLOYING"), (110, "RUNNING")]}
        )
        self.assertIsNone(err)
        self.assertEqual(elapsed, 110 + L.ROLL_SETTLE_DEFAULT_S)

    def test_a_dead_compute_state_fails_at_once(self):
        _elapsed, logs, err = self._deploy(
            {"lakercm-agent": [(20, "UNAVAILABLE", "STOPPED")]}
        )
        self.assertIn("app roll failed for lakercm-agent:", str(err))
        self.assertIn(
            "  lakercm-agent is app UNAVAILABLE, compute STOPPED 20s after its roll",
            logs,
        )

    def test_both_crashing_names_both(self):
        _elapsed, _logs, err = self._deploy(
            {name: [(30, "CRASHED")] for name in _ROLL_KEYS.values()}
        )
        self.assertIn("app roll failed for lakercm, lakercm-agent:", str(err))

    def test_an_app_that_did_not_roll_is_not_waited_on(self):
        elapsed, _logs, err = self._deploy(only_dirs=frozenset({"agent_app"}))
        self.assertIsNone(err)
        self.assertNotIn("lakercm", self.reads)
        self.assertEqual(elapsed, L.ROLL_SETTLE_DEFAULT_S)

    def test_the_env_var_sets_the_window(self):
        elapsed, _logs, err = self._deploy(settle="90")
        self.assertIsNone(err)
        self.assertEqual(elapsed, 90)

    def test_a_bad_window_fails_before_anything_rolls(self):
        with self.assertRaises(ValueError):
            self._deploy(settle="soon")
        self.assertEqual(self.reads, [])

    def test_a_dry_run_does_not_wait(self):
        r = _make_runner(lambda kind, name: True)
        r.dry_run = True
        r.log = lambda msg: None
        with mock.patch.object(L.subprocess, "run") as run:
            r.apps_deploy()
        run.assert_not_called()
        self.assertEqual(r._clock.now, 0)


class TestReadAppStatus(unittest.TestCase):
    """The post-roll wait reads app status on a thread it can walk away from,
    because the SDK retries a failing request on its own for minutes."""

    def _runner(self, get):
        from types import SimpleNamespace

        r = _make_runner(lambda kind, name: True)
        r.w = SimpleNamespace(apps=SimpleNamespace(get=get))
        return r

    def test_an_answer_is_returned(self):
        r = self._runner(lambda name: ("app", name))
        self.assertEqual(r._read_app_status("lakercm", 5), ("app", "lakercm"))

    def test_an_error_is_raised_to_the_caller(self):
        def get(name):
            raise L.NotFound("gone")

        r = self._runner(get)
        with self.assertRaises(L.NotFound):
            r._read_app_status("lakercm", 5)

    def test_a_read_that_hangs_is_abandoned_at_the_timeout(self):
        import threading
        import time

        release = threading.Event()

        def get(name):
            release.wait(10)
            return "late"

        r = self._runner(get)
        started = time.monotonic()
        try:
            with self.assertRaises(TimeoutError):
                r._read_app_status("lakercm", 0.05)
            self.assertLess(time.monotonic() - started, 5)
        finally:
            release.set()


class TestRunnerClient(unittest.TestCase):
    def test_the_runners_client_refreshes_tokens_on_the_calling_thread(self):
        with (
            mock.patch.object(L, "_SdkConfig") as config,
            mock.patch.object(L, "WorkspaceClient") as client,
        ):
            L._workspace_client()
        config.assert_called_once_with(disable_async_token_refresh=True)
        client.assert_called_once_with(config=config.return_value)


# A child process that does one post-roll status read through the real SDK
# (0.138.0), with a token that's still valid but past its stale point, so a
# refresh is due, a token POST that never answers, and a request that hangs.
# The token source is built the way the SDK's own providers build theirs, from
# cfg.disable_async_token_refresh. argv[1] "async" turns async refresh back on.
_STALLED_REFRESH_CHILD = """
import sys, time
from datetime import datetime, timedelta
from types import SimpleNamespace

sys.path.insert(0, sys.argv[2])
import _deploy_lib as L
from databricks.sdk import oauth
from databricks.sdk.config import Config as SdkConfig
from databricks.sdk.credentials_provider import CredentialsStrategy

# Offline: Config() would first probe the host's /.well-known/databricks-config.
SdkConfig._resolve_host_metadata = lambda self: None


class StallingRefresh(oauth.Refreshable):
    def refresh(self):
        time.sleep(120)  # a token POST that never answers
        raise RuntimeError("unreachable")


class StaleToken(CredentialsStrategy):
    def auth_type(self):
        return "stale-oauth"

    def __call__(self, cfg):
        source = StallingRefresh(
            oauth.Token(
                access_token="t",
                token_type="Bearer",
                expiry=datetime.now() + timedelta(hours=1),
            ),
            disable_async=cfg.disable_async_token_refresh,
            stale_duration=timedelta(hours=2),
        )

        def headers():
            token = source.token()
            time.sleep(120)  # then the request hangs too
            return {"Authorization": "Bearer " + token.access_token}

        return headers


sdk_config = L._SdkConfig


def config(**kw):
    if sys.argv[1] == "async":
        kw["disable_async_token_refresh"] = False
    return sdk_config(
        host="https://stalled.invalid", credentials_strategy=StaleToken(), **kw
    )


L._SdkConfig = config
r = L.Runner(SimpleNamespace(target="pv2"))
logs = []
r.log = logs.append
print("read:", r._app_health("lakercm-agent", 0.2), logs, flush=True)
print("main returned", flush=True)
"""


class TestStalledTokenRefresh(unittest.TestCase):
    """The SDK refreshed a stale token on its class-level
    ThreadPoolExecutor, whose workers Python joins at exit, and the token POST
    has no timeout. So a refresh started by an abandoned status read held the
    deploy process after the wait had returned. The Runner's client refreshes
    on the calling thread now, and the regression runs the real SDK in a child."""

    def _child(self, mode):
        import subprocess
        import tempfile

        env = {k: v for k, v in os.environ.items() if not k.startswith("DATABRICKS_")}
        tmp = tempfile.mkdtemp()
        env["DATABRICKS_CONFIG_FILE"] = os.path.join(tmp, "no-databrickscfg")
        return subprocess.Popen(
            [sys.executable, "-c", _STALLED_REFRESH_CHILD, mode, _SCRIPTS_DIR],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            env=env,
        )

    def test_a_stalled_refresh_doesnt_hold_the_process_at_exit(self):
        import time

        started = time.monotonic()
        child = self._child("sync")
        try:
            out, err = child.communicate(timeout=30)
        finally:
            child.kill()
        self.assertEqual(child.returncode, 0, err[-2000:])
        self.assertIn("could not read lakercm-agent's status: TimeoutError", out)
        self.assertIn("main returned", out)
        # The read's deadline is 0.2 s. The rest is the child importing the
        # SDK; the stalled refresh and request would take 120 s.
        self.assertLess(time.monotonic() - started, 20)

    def test_with_async_refresh_on_the_same_child_hangs_at_exit(self):
        # The control: without the fix, the child gets through its read and
        # main, then hangs in interpreter shutdown, joining the refresh pool.
        import subprocess

        child = self._child("async")
        try:
            with self.assertRaises(subprocess.TimeoutExpired):
                child.communicate(timeout=8)
        finally:
            child.kill()
            out, _err = child.communicate()
        self.assertIn("main returned", out)


class TestRollSettleWindow(unittest.TestCase):
    def test_the_default_is_over_twice_the_crash_time_measured_live(self):
        # A deploy on pv2 once crashed 71 s after the deployment was created.
        self.assertEqual(L.roll_settle_s({}), L.ROLL_SETTLE_DEFAULT_S)
        self.assertGreater(L.ROLL_SETTLE_DEFAULT_S, 2 * 71)

    def test_an_override_is_used(self):
        self.assertEqual(L.roll_settle_s({L.ROLL_SETTLE_ENV: "200"}), 200)
        self.assertEqual(L.roll_settle_s({L.ROLL_SETTLE_ENV: " 75.5 "}), 75.5)

    def test_it_never_goes_under_60s(self):
        self.assertEqual(L.roll_settle_s({L.ROLL_SETTLE_ENV: "10"}), 60)
        self.assertEqual(L.roll_settle_s({L.ROLL_SETTLE_ENV: "-1"}), 60)

    def test_blank_is_the_default(self):
        self.assertEqual(
            L.roll_settle_s({L.ROLL_SETTLE_ENV: "  "}), L.ROLL_SETTLE_DEFAULT_S
        )

    def test_a_value_that_isnt_a_number_is_refused(self):
        for raw in ("soon", "nan", "inf", "-inf"):
            with self.subTest(raw=raw), self.assertRaises(ValueError):
                L.roll_settle_s({L.ROLL_SETTLE_ENV: raw})


class TestAFailedRollFailsTheDeploy(unittest.TestCase):
    """A failed roll used to log "— continuing", so CD succeeded with an app
    still on old code. CD now gates on the last SUCCESSFUL run's commit
    (scripts/cd_gate_baseline.py), so a success that skipped a changed app's
    roll would drop that change from every later diff."""

    def _deploy(self, fail_keys):
        from types import SimpleNamespace

        r = _make_runner(lambda kind, name: True)
        r.dry_run = False
        r.log = lambda msg: None
        r.w = SimpleNamespace(apps=SimpleNamespace(get=lambda name: _app("RUNNING")))
        tried = []

        def run(cmd, cwd=None, check=False):
            tried.append(cmd[3])
            if cmd[3] in fail_keys:
                raise L.subprocess.CalledProcessError(1, cmd)

        with mock.patch.object(L.subprocess, "run", side_effect=run):
            try:
                r.apps_deploy()
            except RuntimeError as e:
                return tried, e
        return tried, None

    def test_one_failed_roll_still_tries_the_other_then_raises(self):
        tried, err = self._deploy({"lakercm_app"})
        self.assertEqual(tried, ["lakercm_app", "lakercm_agent_app"])
        self.assertIsNotNone(err)
        self.assertIn("lakercm", str(err))
        self.assertNotIn("lakercm-agent", str(err))

    def test_both_failing_names_both(self):
        _tried, err = self._deploy({"lakercm_app", "lakercm_agent_app"})
        self.assertIn("lakercm, lakercm-agent", str(err))

    def test_successful_rolls_do_not_raise(self):
        tried, err = self._deploy(set())
        self.assertEqual(len(tried), 2)
        self.assertIsNone(err)


class TestOntobricksBootstrapFlags(unittest.TestCase):
    """An ontology change must be deployable, not dependent on memory.

    bootstrap_ontobricks.py is a no-op once the domain is published, and it
    distinguishes two reasons to work again: --rebuild when the DATA changed and
    --reimport when the ONTOLOGY DEFINITION changed. Only rebuild was reachable
    from a deploy, so adding a class (as the Patient node did) deployed to a
    silent no-op -- the code shipped and the graph kept its old shape.
    """

    def _cmd(self, **kw):
        r = _make_runner(lambda kind, name: True)
        r.cfg.ontobricks_app_name = "lakercm-ontobricks-dev"
        r.cfg.ontobricks_registry_schema = "ontobricks_registry_dev"
        r.dry_run = False
        with mock.patch.object(L.subprocess, "run") as run:
            r.bootstrap_ontobricks(**kw)
        return run.call_args_list[0].args[0]

    def test_a_plain_bootstrap_passes_neither_flag(self):
        cmd = self._cmd()
        self.assertNotIn("--rebuild", cmd)
        self.assertNotIn("--reimport", cmd)

    def test_rebuild_passes_only_rebuild(self):
        cmd = self._cmd(rebuild=True)
        self.assertIn("--rebuild", cmd)
        self.assertNotIn("--reimport", cmd)

    def test_reimport_is_reachable(self):
        cmd = self._cmd(reimport=True)
        self.assertIn("--reimport", cmd)

    def test_both_can_be_requested_together(self):
        cmd = self._cmd(rebuild=True, reimport=True)
        self.assertIn("--rebuild", cmd)
        self.assertIn("--reimport", cmd)

    def test_the_orchestrator_exposes_the_flag(self):
        # A parameter no CLI flag reaches is still unreachable from a deploy.
        src = (L.REPO_ROOT / "scripts" / "deploy_all.py").read_text()
        self.assertIn("--ontobricks-reimport", src)
        self.assertIn("reimport=args.ontobricks_reimport", src)


class TestOntobricksStart(unittest.TestCase):
    """The one OntoBricks app rolls via `bundle run ontobricks_app` (its env +
    command are config-scoped and ride the deployment) and is then started, so
    the registry bootstrap that follows has a RUNNING app to call."""

    def _runner(self, state):
        from types import SimpleNamespace

        r = _make_runner(lambda kind, name: True)
        r.cfg.ontobricks_app_name = "lakercm-ontobricks-dev"
        r.dry_run = False
        self.started: list[str] = []
        self.waited: list[str] = []
        r.w = SimpleNamespace(
            apps=SimpleNamespace(
                get=lambda name: SimpleNamespace(
                    compute_status=SimpleNamespace(state=SimpleNamespace(value=state))
                ),
                start_and_wait=lambda name: self.started.append(name),
                wait_get_app_active=lambda name: self.waited.append(name),
            )
        )
        return r

    def test_rolls_then_starts_a_stopped_app(self):
        r = self._runner("STOPPED")
        with mock.patch.object(L.subprocess, "run") as run:
            r.ontobricks_start()
        self.assertEqual(
            [c.args[0][:4] for c in run.call_args_list],
            [["databricks", "bundle", "run", "ontobricks_app"]],
        )
        self.assertEqual(self.started, ["lakercm-ontobricks-dev"])

    def test_an_active_app_is_rolled_but_not_restarted(self):
        r = self._runner("ACTIVE")
        with mock.patch.object(L.subprocess, "run") as run:
            r.ontobricks_start()
        self.assertEqual(len(run.call_args_list), 1)  # rolled for new code
        self.assertEqual(self.started, [])  # already ACTIVE — no restart

    def test_a_gated_roll_still_starts_the_app(self):
        """deploy_gating skips the roll when no ontobricks input changed; the
        start must still run, or a stopped app never comes back up."""
        r = self._runner("STOPPED")
        with mock.patch.object(L.subprocess, "run") as run:
            r.ontobricks_start(roll=False)
        self.assertEqual(run.call_args_list, [])  # no roll
        self.assertEqual(self.started, ["lakercm-ontobricks-dev"])  # still started

    def test_a_failed_roll_fails_the_deploy(self):
        # It used to log "— continuing". The roll is gated on CD's last
        # successful run, so a success without it would drop the change from
        # every later diff.
        r = self._runner("ACTIVE")
        r.log = lambda msg: None
        err = L.subprocess.CalledProcessError(1, ["databricks"])
        with (
            mock.patch.object(L.subprocess, "run", side_effect=err),
            self.assertRaises(RuntimeError) as caught,
        ):
            r.ontobricks_start()
        self.assertIn("lakercm-ontobricks-dev", str(caught.exception))

    def test_an_empty_app_name_is_a_noop(self):
        r = self._runner("STOPPED")
        r.cfg.ontobricks_app_name = ""
        with mock.patch.object(L.subprocess, "run") as run:
            r.ontobricks_start()
        self.assertEqual(run.call_args_list, [])
        self.assertEqual(self.started, [])


class TestDevHasItsOwnLakebaseProject(unittest.TestCase):
    """dev ran on a branch of prod's Lakebase project; it now has its own."""

    @classmethod
    def setUpClass(cls):
        import yaml

        root = L.REPO_ROOT / "bundles"
        cls.project_doc = yaml.safe_load(
            (root / "lakebase" / "resources" / "dev_project.yml").read_text()
        )
        cls.dev_vars = yaml.safe_load((root / "_shared" / "targets.yml").read_text())[
            "targets"
        ]["dev"]["variables"]

    def test_the_project_is_declared_for_dev_only(self):
        self.assertNotIn("resources", self.project_doc)
        self.assertEqual(set(self.project_doc["targets"]), {"dev"})

    def test_dev_points_at_the_declared_project_and_its_default_branch(self):
        (project,) = self.project_doc["targets"]["dev"]["resources"][
            "postgres_projects"
        ].values()
        self.assertEqual(self.dev_vars["lakebase_project_id"], project["project_id"])
        self.assertNotEqual(project["project_id"], "lakercm")  # prod's project
        self.assertEqual(self.dev_vars["lakebase_branch_id"], "production")

    def test_the_project_runs_postgres_17_for_lakehouse_sync(self):
        (project,) = self.project_doc["targets"]["dev"]["resources"][
            "postgres_projects"
        ].values()
        self.assertEqual(project["pg_version"], 17)
        self.assertIs(project["lifecycle"]["prevent_destroy"], True)

    def test_dev_names_its_own_checkpoint_group(self):
        self.assertTrue(self.dev_vars["checkpoint_group_name"])
        self.assertNotEqual(
            self.dev_vars["checkpoint_group_name"], "lakercm-checkpoint-runtime"
        )


class TestProdHasItsOwnLakebaseProject(unittest.TestCase):
    """prod named a `lakercm` project that never existed, and its GitHub
    Environment pointed at another project's database. It now declares its own."""

    @classmethod
    def setUpClass(cls):
        import yaml

        root = L.REPO_ROOT / "bundles"
        cls.project_doc = yaml.safe_load(
            (root / "lakebase" / "resources" / "prod_project.yml").read_text()
        )
        cls.prod_vars = yaml.safe_load((root / "_shared" / "targets.yml").read_text())[
            "targets"
        ]["prod"]["variables"]

    def _project(self):
        (project,) = self.project_doc["targets"]["prod"]["resources"][
            "postgres_projects"
        ].values()
        return project

    def test_the_project_is_declared_for_prod_only(self):
        self.assertNotIn("resources", self.project_doc)
        self.assertEqual(set(self.project_doc["targets"]), {"prod"})

    def test_prod_points_at_the_declared_project_and_its_default_branch(self):
        self.assertEqual(
            self.prod_vars["lakebase_project_id"], self._project()["project_id"]
        )
        self.assertEqual(self.prod_vars["lakebase_branch_id"], "production")

    def test_the_project_runs_postgres_17_and_refuses_a_destroy(self):
        self.assertEqual(self._project()["pg_version"], 17)
        self.assertIs(self._project()["lifecycle"]["prevent_destroy"], True)

    def test_prod_names_its_own_checkpoint_group(self):
        self.assertEqual(
            self.prod_vars["checkpoint_group_name"], "lakercm-checkpoint-runtime"
        )


class TestGenieTitlePerTarget(unittest.TestCase):
    """dev's space got prod's title plus a timestamp (the Genie API renames a
    duplicate title in a shared workspace), and genie_verify then failed on it."""

    def test_the_title_carries_the_target_suffix(self):
        import yaml

        from genie_space_content import SPACE_TITLE

        doc = yaml.safe_load(
            (L.REPO_ROOT / "bundles/genie/resources/genie_space.yml").read_text()
        )
        title = doc["resources"]["genie_spaces"]["lakercm_genie_space"]["title"]
        self.assertEqual(title, SPACE_TITLE + "${var.name_suffix}")

    def test_verify_expects_the_title_the_bundle_deploys(self):
        r = _make_runner(lambda kind, name: True)
        r.dry_run = False
        title = "LakeRCM Review & Extraction Quality_dev"
        summary = {
            "resources": {
                "genie_spaces": {
                    "lakercm_genie_space": {"id": "space-1", "title": title}
                }
            }
        }
        with (
            mock.patch.object(L, "_bundle_summary", return_value=summary),
            mock.patch.object(L.subprocess, "run") as run,
        ):
            r.verify_genie_space()
        cmd = run.call_args.args[0]
        self.assertEqual(cmd[cmd.index("--title") + 1], title)
        self.assertEqual(cmd[cmd.index("--space-id") + 1], "space-1")


class TestDevModelServices(unittest.TestCase):
    """dev's agent had no LLM: the gateway model service its agent_llm_endpoint
    names did not exist. The ai_gateway bundle now declares every target's own
    blend, and dev's routing tiers."""

    def _deployed(self, target):
        import deploy_all as D

        deployed = []
        argv = ["deploy_all.py", "--target", target, "--skip-workspace-pre"]
        with (
            mock.patch.object(sys, "argv", argv),
            # CI runs this under GitHub Actions, where deploy_all requires the pin.
            mock.patch.dict(os.environ, {D.PINNED_TARGET_ENV: target}),
            mock.patch.object(D, "_assert_cli_supports"),
            # vs_bind's bind phase is test_vs_bind.py's to cover.
            mock.patch.object(D, "bind_phase", return_value=[]),
            mock.patch.object(
                D,
                "deploy_bundle",
                side_effect=lambda spec, t, a: deployed.append(spec.key) or True,
            ),
        ):
            D.main()
        return deployed

    def test_every_target_deploys_them_before_the_apps(self):
        for target in ("dev", "prod"):
            with self.subTest(target=target):
                deployed = self._deployed(target)
                self.assertLess(deployed.index("ai_gateway"), deployed.index("apps"))

    def test_prod_overrides_only_the_blends_comment(self):
        # dev's resource stays byte-identical; prod gets no routing tiers.
        import yaml

        root = L.REPO_ROOT / "bundles" / "ai_gateway" / "resources"
        doc = yaml.safe_load((root / "agent_llm.yml").read_text())
        override = doc["targets"]["prod"]["resources"]["model_services"]
        self.assertEqual(set(override), {"agent_llm"})
        self.assertEqual(set(override["agent_llm"]), {"comment"})
        tiers = yaml.safe_load((root / "model_services.yml").read_text())
        self.assertNotIn("resources", tiers)
        self.assertEqual(set(tiers["targets"]), {"dev"})

    @staticmethod
    def _tf_list(local_name):
        """The quoted names in a list local of infra/ai_gateway/main.tf."""
        import re

        tf = (L.REPO_ROOT / "infra" / "ai_gateway" / "main.tf").read_text()
        pattern = rf"\b{local_name}\s*=\s*\[(.*?)\]"
        block = re.search(pattern, tf, re.S).group(1)
        # Strip `#` comments before matching quoted names. Without this, a comment
        # inside the list that QUOTES anything (an error string, a model it warns
        # you off) is read as an extra destination — which is exactly what
        # happened when the deprecated DeepSeek was replaced and the replacement
        # commit explained itself in a quoted comment.
        block = "\n".join(ln.split("#", 1)[0] for ln in block.splitlines())
        return re.findall(r'"([^"]+)"', block)

    def test_devs_blend_mirrors_prods_terraform_roster(self):
        import yaml

        doc = yaml.safe_load(
            (L.REPO_ROOT / "bundles/ai_gateway/resources/agent_llm.yml").read_text()
        )
        routing = doc["resources"]["model_services"]["agent_llm"]["config"]["routing"]
        dev = [d["name"].removeprefix("system.ai.") for d in routing["destinations"]]
        self.assertEqual(dev, self._tf_list("destination_models"))
        fallback = routing["fallback"]["destinations"]
        dev_fallback = [d["name"].removeprefix("system.ai.") for d in fallback]
        self.assertEqual(dev_fallback, self._tf_list("fallback_models"))

    def test_the_blend_falls_back_to_opus_then_gpt_sol_in_that_order(self):
        # The gateway tries fallbacks in the listed order (databricks-sdk
        # ModelServiceConfigFallbackConfig). Opus 5 is also a primary arm, so a
        # 429 on it would retry itself; GPT-5.6 Sol, another provider, is next.
        import yaml

        doc = yaml.safe_load(
            (L.REPO_ROOT / "bundles/ai_gateway/resources/agent_llm.yml").read_text()
        )
        routing = doc["resources"]["model_services"]["agent_llm"]["config"]["routing"]
        self.assertEqual(
            [d["name"] for d in routing["fallback"]["destinations"]],
            ["system.ai.databricks-claude-opus-5", "system.ai.databricks-gpt-5-6-sol"],
        )
        # Both are also arms, so live traffic keeps proving they answer. A
        # fallback that's only a fallback gets no traffic until a primary fails,
        # so it can retire unseen (dev's LOW tier fallback did).
        arms = {d["name"] for d in routing["destinations"]}
        self.assertLessEqual(
            {d["name"] for d in routing["fallback"]["destinations"]}, arms
        )

    # Models the gateway rejects outright. A destination here is not degraded,
    # it is 100% failure for its share of traffic, and its serving-endpoints
    # record still reads state.ready = READY, so endpoint health does not catch
    # it -- only an actual invocation does, which is why the roster carries a
    # deny-list as well as a drift check.
    #   * `databricks-deepseek-v4-pro-0813` sat in BOTH rosters at 20% after
    #     being deprecated; the gateway 400s it ("This endpoint ... is
    #     deprecated"), so a fifth of every agent turn failed (2026-09-30).
    #   * `databricks-deepseek-v4-1-flash`, its replacement, then 404'd with
    #     "Pay-per-token for this model is disabled", and the Opus fallback did
    #     not take over (staging's payload table, 2026-11-24). Staging and
    #     prod route every agent call through this blend.
    #   * `databricks-deepseek-v4-flash-0731` was dev's LOW-tier fallback. It
    #     never fired, so nothing showed it dead.
    # Databricks' retired-models policy has them retired for pay-per-token on
    # 2026-10-30, 2026-11-19 and 2026-11-05.
    RETIRED_MODELS = (
        "databricks-deepseek-v4-pro-0813",
        "databricks-deepseek-v4-1-flash",
        "databricks-deepseek-v4-flash-0731",
    )

    @staticmethod
    def _gateway_destinations(doc):
        """Every destination name and model in a model_services file: base and
        per-target resources, arms and fallbacks."""
        blocks = [doc.get("resources") or {}]
        blocks += [
            t.get("resources") or {} for t in (doc.get("targets") or {}).values()
        ]
        found = []
        for block in blocks:
            for svc in (block.get("model_services") or {}).values():
                routing = (svc.get("config") or {}).get("routing") or {}
                arms = list(routing.get("destinations") or [])
                arms += (routing.get("fallback") or {}).get("destinations") or []
                for d in arms:
                    found.append(d.get("name", ""))
                    found.append((d.get("pay_per_token_config") or {}).get("model", ""))
        return found

    def test_no_retired_model_is_in_either_blend_roster(self):
        import yaml

        root = L.REPO_ROOT / "bundles" / "ai_gateway" / "resources"
        # The blend AND dev's routing tiers, arms and fallbacks: a dead model is
        # as dead behind a fallback, where it fails exactly when it's needed.
        bundle = []
        for name in ("agent_llm.yml", "model_services.yml"):
            bundle += self._gateway_destinations(
                yaml.safe_load((root / name).read_text())
            )
        self.assertIn("system.ai.databricks-claude-opus-5", bundle)  # reads something
        # The names a bundle destination carries are `system.ai.<model>` and
        # `models/system.ai.<model>`, so match the model as a whole segment.
        bundle_models = {n.rsplit(".", 1)[-1] for n in bundle if n}
        prod_models = set(self._tf_list("destination_models"))
        prod_models |= set(self._tf_list("fallback_models"))
        self.assertIn("databricks-claude-opus-5", prod_models)  # reads something
        for dead in self.RETIRED_MODELS:
            with self.subTest(model=dead):
                self.assertNotIn(dead, bundle_models, f"ai_gateway still lists {dead}")
                self.assertNotIn(dead, prod_models, f"main.tf still lists {dead}")

    def test_every_target_runs_the_base_blend(self):
        # Staging and prod send every agent call through this blend (routing is
        # off there), and the checks here read the base resource. A target that
        # overrode the arms would skip them, so a target may change the comment
        # only. With that, every target's split is the base one, which sums to
        # 100 (the test below).
        import yaml

        doc = yaml.safe_load(
            (L.REPO_ROOT / "bundles/ai_gateway/resources/agent_llm.yml").read_text()
        )
        targets = doc.get("targets") or {}
        self.assertIn("prod", targets)
        for target, body in targets.items():
            with self.subTest(target=target):
                services = (body.get("resources") or {}).get("model_services") or {}
                self.assertLessEqual(set(services), {"agent_llm"})
                self.assertLessEqual(set(services.get("agent_llm") or {}), {"comment"})

    def test_the_blend_split_sums_to_100_with_a_zero_weight_fallback(self):
        # Dropping a dead model instead of REPLACING it leaves a share of traffic
        # with nowhere to go, which is a quieter failure than the 400 was.
        import yaml

        doc = yaml.safe_load(
            (L.REPO_ROOT / "bundles/ai_gateway/resources/agent_llm.yml").read_text()
        )
        routing = doc["resources"]["model_services"]["agent_llm"]["config"]["routing"]
        self.assertEqual(
            sum(d["traffic_percentage"] for d in routing["destinations"]), 100
        )
        for d in routing["fallback"]["destinations"]:
            self.assertEqual(d["traffic_percentage"], 0)

    def test_every_blend_arm_points_at_the_model_it_names(self):
        # A name/model mismatch routes traffic somewhere other than the label
        # says -- the rule probe_tier_destinations.py already enforces for the
        # three routing tiers, which never covered this base blend.
        import yaml

        doc = yaml.safe_load(
            (L.REPO_ROOT / "bundles/ai_gateway/resources/agent_llm.yml").read_text()
        )
        routing = doc["resources"]["model_services"]["agent_llm"]["config"]["routing"]
        for d in routing["destinations"] + routing["fallback"]["destinations"]:
            self.assertEqual(
                d["name"].removeprefix("system.ai."),
                d["pay_per_token_config"]["model"].removeprefix("models/system.ai."),
            )

    def test_the_agent_sp_can_execute_every_dev_service(self):
        import yaml

        root = L.REPO_ROOT / "bundles" / "ai_gateway" / "resources"
        blend = yaml.safe_load((root / "agent_llm.yml").read_text())["resources"]
        tiers = yaml.safe_load((root / "model_services.yml").read_text())["targets"][
            "dev"
        ]["resources"]
        for services in (blend["model_services"], tiers["model_services"]):
            for key, svc in services.items():
                principals = {
                    g["principal"]: g["privileges"] for g in svc.get("grants", [])
                }
                self.assertIn("EXECUTE", principals["${var.agent_sp_client_id}"], key)


class TestEnsureCheckpointGroup(unittest.TestCase):
    """A group shared by two targets lets either target's agent into the other's
    checkpoint role, so dev gets its own, with its agent SP in it."""

    _VARS = ("BUNDLE_VAR_checkpoint_role_name", "BUNDLE_VAR_checkpoint_group_id")

    def setUp(self):
        self._saved = {k: os.environ.get(k) for k in self._VARS}

    def tearDown(self):
        for k, v in self._saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v

    def _runner(self, groups, members=()):
        from types import SimpleNamespace

        r = _make_runner(lambda kind, name: True)
        r.dry_run = False
        r.cfg.checkpoint_group_name = "lakercm-checkpoint-runtime-dev"
        r.cfg.agent_sp_client_id = "agent-app-id"
        group = SimpleNamespace(
            id="g-1", members=[SimpleNamespace(value=m) for m in members]
        )
        w = mock.Mock()
        w.groups.list.return_value = [SimpleNamespace(id="g-1")] if groups else []
        w.groups.get.return_value = group
        w.groups.create.return_value = SimpleNamespace(id="g-new", members=None)
        w.service_principals.list.return_value = [SimpleNamespace(id="sp-scim-1")]
        r.w = w
        return r, w

    def test_a_missing_group_is_created_with_the_agent_in_it(self):
        r, w = self._runner(groups=False)
        self.assertEqual(r.ensure_checkpoint_group(), "g-new")
        w.groups.create.assert_called_once_with(
            display_name="lakercm-checkpoint-runtime-dev"
        )
        (op,) = w.groups.patch.call_args.kwargs["operations"]
        self.assertEqual(op.value, [{"value": "sp-scim-1"}])
        self.assertEqual(
            os.environ["BUNDLE_VAR_checkpoint_role_name"],
            "lakercm-checkpoint-runtime-dev",
        )
        self.assertEqual(os.environ["BUNDLE_VAR_checkpoint_group_id"], "g-new")

    def test_an_existing_membership_is_left_alone(self):
        r, w = self._runner(groups=True, members=("sp-scim-1",))
        self.assertEqual(r.ensure_checkpoint_group(), "g-1")
        w.groups.create.assert_not_called()
        w.groups.patch.assert_not_called()

    def test_a_target_without_its_own_group_is_untouched(self):
        r, w = self._runner(groups=True)
        r.cfg.checkpoint_group_name = ""
        self.assertIsNone(r.ensure_checkpoint_group())
        w.groups.list.assert_not_called()

    def test_an_unresolved_agent_sp_fails_before_any_change(self):
        r, w = self._runner(groups=False)
        r.cfg.agent_sp_client_id = "PENDING"
        with self.assertRaises(RuntimeError):
            r.ensure_checkpoint_group()
        w.groups.create.assert_not_called()


class TestStagingRetiresProductionsCheckpointRole(unittest.TestCase):
    """A deploy once stopped at the checkpointer migration:
    staging's branch, a child of production, inherited the LangGraph tables owned
    by production's checkpoint group role, and the deployer could not re-own
    them (42501). Only staging's roles step retires that copied role."""

    FLAG = "--retire-inherited-group-role"

    def _roles_cmd(self, target, branch, checkpoint_role):
        r = _make_runner(lambda kind, name: True)
        r.dry_run = False
        r.cfg.target = target
        r.cfg.branch_id = branch
        r.cfg.reviewer_sp_client_id = "reviewer-sp"
        r.cfg.agent_sp_client_id = "agent-sp"
        r.cfg.checkpoint_role_name = checkpoint_role
        with mock.patch.object(L.subprocess, "run") as run:
            r.provision_lakebase_roles()
        return run.call_args.args[0]

    def test_staging_retires_productions_group_role(self):
        import staging_preflight

        cmd = self._roles_cmd(
            "staging", "staging", "lakercm-checkpoint-runtime-staging"
        )
        prod_group = staging_preflight.declared_vars(target="prod")[
            "checkpoint_group_name"
        ]
        self.assertEqual(prod_group, "lakercm-checkpoint-runtime")
        self.assertEqual(cmd[cmd.index(self.FLAG) + 1], prod_group)
        self.assertEqual(cmd[cmd.index("--branch") + 1], "staging")

    def test_no_other_target_takes_the_path(self):
        cases = {
            "prod": ("prod", "lakercm-checkpoint-runtime"),
            "dev": ("production", "lakercm-checkpoint-runtime-dev"),
            "pv1": ("pv1", "11111111-2222-3333-4444-555555555555"),
        }
        for target, (branch, role) in cases.items():
            with self.subTest(target):
                self.assertNotIn(self.FLAG, self._roles_cmd(target, branch, role))

    def test_staging_on_any_other_branch_retires_nothing(self):
        for branch in ("production", "prod", "staging-2"):
            with self.subTest(branch):
                cmd = self._roles_cmd(
                    "staging", branch, "lakercm-checkpoint-runtime-staging"
                )
                self.assertNotIn(self.FLAG, cmd)

    def test_staging_without_its_own_checkpoint_role_retires_nothing(self):
        self.assertNotIn(self.FLAG, self._roles_cmd("staging", "staging", ""))

    def _scripts_run(self, target, branch, checkpoint_role):
        """The scripts the roles + checkpointer steps run, in order."""
        r = _make_runner(lambda kind, name: True)
        r.dry_run = False
        r.cfg.target = target
        r.cfg.branch_id = branch
        r.cfg.pg_host = "ep-x.example.com"
        r.cfg.reviewer_sp_client_id = "reviewer-sp"
        r.cfg.agent_sp_client_id = "agent-sp"
        r.cfg.checkpoint_role_name = checkpoint_role
        with mock.patch.object(L.subprocess, "run") as run:
            r.provision_lakebase_roles()
            r.migrate_checkpointer_owner()
        return [
            (Path(c.args[0][1]).name, *[a for a in c.args[0][2:] if a.startswith("--")])
            for c in run.call_args_list
        ]

    def test_staging_checks_the_inventory_first_and_verifies_it_last(self):
        steps = self._scripts_run(
            "staging", "staging", "lakercm-checkpoint-runtime-staging"
        )
        self.assertEqual(
            [s[0] for s in steps],
            [
                "staging_branch_inventory.py",
                "add_lakebase_roles.py",
                "migrate_checkpointer_to_group_role.py",
                "staging_branch_inventory.py",
            ],
        )
        self.assertIn("--check", steps[0])
        self.assertIn("--verify", steps[3])

    def test_the_verify_expects_only_stagings_own_roles(self):
        r = _make_runner(lambda kind, name: True)
        r.dry_run = False
        r.cfg.target = r.cfg.branch_id = "staging"
        r.cfg.reviewer_sp_client_id = "reviewer-sp"
        r.cfg.agent_sp_client_id = "agent-sp"
        r.cfg.checkpoint_role_name = "lakercm-checkpoint-runtime-staging"
        with mock.patch.object(L.subprocess, "run") as run:
            r._staging_inventory("--verify")
        cmd = run.call_args.args[0]
        allowed = [cmd[i + 1] for i, a in enumerate(cmd) if a == "--allow"]
        self.assertEqual(
            allowed, ["reviewer-sp", "agent-sp", "lakercm-checkpoint-runtime-staging"]
        )
        self.assertNotIn("--stale-role-id", cmd)
        self.assertEqual(cmd[cmd.index("--agent-role") + 1], "agent-sp")

    def test_the_check_expects_stagings_roles_and_productions_copies(self):
        r = _make_runner(lambda kind, name: True)
        r.dry_run = False
        r.cfg.target = r.cfg.branch_id = "staging"
        r.cfg.reviewer_sp_client_id = "reviewer-sp"
        r.cfg.agent_sp_client_id = "agent-sp"
        r.cfg.checkpoint_role_name = "lakercm-checkpoint-runtime-staging"
        with mock.patch.object(L.subprocess, "run") as run:
            r._staging_inventory("--check")
        cmd = run.call_args.args[0]
        allowed = [cmd[i + 1] for i, a in enumerate(cmd) if a == "--allow"]
        stale = [cmd[i + 1] for i, a in enumerate(cmd) if a == "--stale-role-id"]
        self.assertEqual(
            allowed,
            [
                "reviewer-sp",
                "agent-sp",
                "lakercm-checkpoint-runtime-staging",
                "lakercm-checkpoint-runtime",
            ],
        )
        self.assertEqual(stale, ["lakercm-reviewer-sp", "lakercm-agent-sp"])

    def test_other_targets_run_no_inventory(self):
        cases = {
            "prod": ("prod", "lakercm-checkpoint-runtime"),
            "dev": ("production", "lakercm-checkpoint-runtime-dev"),
        }
        for target, (branch, role) in cases.items():
            with self.subTest(target):
                steps = self._scripts_run(target, branch, role)
                self.assertEqual(
                    [s[0] for s in steps],
                    ["add_lakebase_roles.py", "migrate_checkpointer_to_group_role.py"],
                )

    @staticmethod
    def _names_only(drop=()):
        """The Apps API's real shape: every one of the agent's 52 env vars as a
        name, with no value.
        Built from the agent's bundle config, so it tracks that file."""
        import yaml
        from databricks.sdk.service.apps import EnvVar

        resource = yaml.safe_load(
            (
                L.REPO_ROOT / "bundles" / "apps" / "resources" / "agent_app.yml"
            ).read_text()
        )["resources"]["apps"]["lakercm_agent_app"]
        names = [e["name"] for e in resource["config"]["env"]]
        return [EnvVar.from_dict({"name": n}) for n in names if n not in drop]

    NEW_ID = "01f1e7b0ed8a1a30836ccc89144aafab"
    OLD_ID = "01f1e75300000000000000000000old0"

    @staticmethod
    def _app(deployment_id=NEW_ID, state="SUCCEEDED", env_vars=None, compute=None):
        from databricks.sdk.service.apps import App

        active = {
            "deployment_id": deployment_id,
            "status": {"state": state},
            "create_time": "2026-11-24T02:44:11Z",
        }
        if env_vars is not None:
            active["env_vars"] = [v.as_dict() for v in env_vars]
        body = {"name": "lakercm-agent-staging", "active_deployment": active}
        if compute:
            body["compute_status"] = {"state": compute}
        return App.from_dict(body)

    TAG = "@45312248227-1"
    TAGGED = "lakercm-agent-staging@45312248227-1"

    def _reads_runner(
        self,
        target="staging",
        env_vars=None,
        deployment_env=None,
        deployment_id=NEW_ID,
        state="SUCCEEDED",
        pre_roll_ids=(OLD_ID,),
        new_ids=(NEW_ID,),
        prepared=True,
        then_id=None,
        tag=TAG,
    ):
        from databricks.sdk.service.apps import AppDeployment

        # What deploy_all exports on staging (staging_pg_appname_tag). Spelled
        # out, not L.PG_APPNAME_TAG_ENV, so these tests reach the reader at H
        # too (TestTheAgentSessionTag pins the two names together).
        patcher = mock.patch.dict(os.environ, {"BUNDLE_VAR_agent_pg_appname_tag": tag})
        patcher.start()
        self.addCleanup(patcher.stop)
        r = _make_runner(lambda kind, name: True)
        r.dry_run = False
        r.cfg.target = r.cfg.branch_id = target
        r.cfg.checkpoint_role_name = "lakercm-checkpoint-runtime-staging"
        r.cfg.agent_app_name = "lakercm-agent-staging"
        r.w = mock.Mock()
        first = self._app(deployment_id, state, env_vars)
        if then_id is None:
            r.w.apps.get.return_value = first
        else:
            r.w.apps.get.side_effect = [first, self._app(then_id, state, env_vars)]
        r.w.apps.get_deployment.return_value = mock.Mock(env_vars=deployment_env)
        r.w.apps.list_deployments.return_value = [
            AppDeployment(deployment_id=i) for i in (*pre_roll_ids, *new_ids)
        ]
        if prepared:
            r._staging_agent_pre_roll_ids = set(pre_roll_ids)
        return r

    def test_the_real_names_only_response_runs_the_session_check(self):
        # The names-only response carries no values, so the session check must
        # read the names. Reading env_vars[].value got None and raised
        # "reports no PGUSER" on a deploy whose agent did set it.
        env = self._names_only()
        # 52 variables, plus MLFLOW_EXPERIMENT_ID and
        # LAKERCM_SKIP_SCORER_REGISTRATION.
        self.assertEqual(len(env), 54)
        self.assertIn("PGUSER", [v.name for v in env])
        self.assertTrue(all(v.value is None for v in env))
        r = self._reads_runner(env_vars=env)
        with mock.patch.object(L.subprocess, "run") as run:
            r.verify_staging_agent_reads()
        # Before the reads check, and again after it.
        self.assertEqual(
            r.w.apps.get.call_args_list, [mock.call(name="lakercm-agent-staging")] * 2
        )
        r.w.apps.get_deployment.assert_not_called()
        cmd = run.call_args.args[0]
        self.assertEqual(Path(cmd[1]).name, "staging_branch_inventory.py")
        # This run's tagged name, so an earlier deployment's sessions don't count.
        self.assertEqual(cmd[cmd.index("--agent-reads-app") + 1], self.TAGGED)
        self.assertEqual(
            cmd[cmd.index("--expect-role") + 1], "lakercm-checkpoint-runtime-staging"
        )
        self.assertNotIn("--agent-reads", cmd)
        self.assertEqual(float(cmd[cmd.index("--timeout") + 1]), int(L.roll_settle_s()))

    def test_the_active_deployment_must_be_the_one_new_deployment(self):
        cases = {
            "the active one is from before the roll": dict(
                pre_roll_ids=(self.OLD_ID, self.NEW_ID), new_ids=()
            ),
            "two new deployments": dict(new_ids=(self.NEW_ID, "01f1e7b1second")),
            "the new one isn't the active one": dict(new_ids=("01f1e7b1other",)),
        }
        for label, kwargs in cases.items():
            with self.subTest(label):
                r = self._reads_runner(env_vars=self._names_only(), **kwargs)
                with mock.patch.object(L.subprocess, "run") as run:
                    with self.assertRaisesRegex(RuntimeError, "exactly one"):
                        r.verify_staging_agent_reads()
                run.assert_not_called()

    def test_a_deployment_that_changes_during_the_reads_check_fails(self):
        r = self._reads_runner(env_vars=self._names_only(), then_id="01f1e7c0later")
        with mock.patch.object(L.subprocess, "run") as run:
            with self.assertRaisesRegex(
                RuntimeError, "changed from .* to 01f1e7c0later"
            ):
                r.verify_staging_agent_reads()
        run.assert_called_once()

    def test_an_unrecorded_roll_fails(self):
        r = self._reads_runner(env_vars=self._names_only(), prepared=False)
        with mock.patch.object(L.subprocess, "run") as run:
            with self.assertRaisesRegex(RuntimeError, "weren't recorded"):
                r.verify_staging_agent_reads()
        run.assert_not_called()
        r.w.apps.get.assert_not_called()

    def test_a_missing_or_unusable_tag_fails(self):
        cases = {
            "no tag (outside deploy_all)": ("", "is not set"),
            "too long for application_name": ("@" + "9" * 50, "at most 63 bytes"),
            "not ASCII": ("@45312248227-1é", "must be ASCII"),
        }
        for label, (tag, message) in cases.items():
            with self.subTest(label):
                r = self._reads_runner(env_vars=self._names_only(), tag=tag)
                with mock.patch.object(L.subprocess, "run") as run:
                    with self.assertRaisesRegex(RuntimeError, message):
                        r.verify_staging_agent_reads()
                run.assert_not_called()

    def test_the_record_keeps_every_earlier_deployment(self):
        r = self._reads_runner(
            prepared=False, pre_roll_ids=(self.OLD_ID, "01f1e752old1"), new_ids=()
        )
        r.record_staging_agent_deployments()
        r.w.apps.list_deployments.assert_called_once_with(
            app_name="lakercm-agent-staging"
        )
        self.assertEqual(r._staging_agent_pre_roll_ids, {self.OLD_ID, "01f1e752old1"})
        # It neither stops nor rolls anything.
        r.w.apps.stop_and_wait.assert_not_called()
        r.w.apps.stop.assert_not_called()

    def test_the_record_refuses_a_missing_tag_before_the_roll(self):
        r = self._reads_runner(prepared=False, tag="")
        with self.assertRaisesRegex(RuntimeError, "is not set"):
            r.record_staging_agent_deployments()
        self.assertIsNone(r._staging_agent_pre_roll_ids)
        r.w.apps.list_deployments.assert_not_called()

    def test_no_other_target_records_or_needs_a_tag(self):
        for target in ("prod", "dev", "pv1"):
            with self.subTest(target):
                r = self._reads_runner(target=target, prepared=False, tag="")
                r.record_staging_agent_deployments()
                r.w.apps.list_deployments.assert_not_called()
                r.w.apps.get.assert_not_called()

    def test_a_value_is_never_what_gets_checked(self):
        # Neither a value the API might return nor the configured role: the
        # role comes from the agent's sessions. The configured group goes in
        # only as the cross-check --expect-role.
        from databricks.sdk.service.apps import EnvVar

        env = self._names_only(drop=("PGUSER",)) + [
            EnvVar(name="PGUSER", value="a-value")
        ]
        r = self._reads_runner(env_vars=env)
        with mock.patch.object(L.subprocess, "run") as run:
            r.verify_staging_agent_reads()
        cmd = run.call_args.args[0]
        self.assertNotIn("a-value", cmd)
        self.assertEqual(
            [i for i, a in enumerate(cmd) if a == r.cfg.checkpoint_role_name],
            [cmd.index("--expect-role") + 1],
        )

    def test_it_falls_back_to_the_deployment_itself(self):
        r = self._reads_runner(env_vars=None, deployment_env=self._names_only())
        with mock.patch.object(L.subprocess, "run") as run:
            r.verify_staging_agent_reads()
        # Before the reads check, and again after it.
        self.assertEqual(
            r.w.apps.get_deployment.call_args_list,
            [
                mock.call(
                    app_name="lakercm-agent-staging",
                    deployment_id="01f1e7b0ed8a1a30836ccc89144aafab",
                )
            ]
            * 2,
        )
        self.assertIn("--agent-reads-app", run.call_args.args[0])

    def test_a_deployment_without_pguser_or_pgappname_fails_the_deploy(self):
        cases = {
            "names-only, no PGUSER": (
                dict(env_vars=self._names_only(drop=("PGUSER",))),
                "sets no PGUSER",
            ),
            "names-only, no PGAPPNAME": (
                dict(env_vars=self._names_only(drop=("PGAPPNAME",))),
                "sets no PGAPPNAME",
            ),
            "no env anywhere": (
                dict(env_vars=[], deployment_env=[]),
                "sets no PGAPPNAME or PGUSER",
            ),
        }
        for label, (kwargs, message) in cases.items():
            with self.subTest(label):
                r = self._reads_runner(**kwargs)
                with mock.patch.object(L.subprocess, "run") as run:
                    with self.assertRaisesRegex(RuntimeError, message):
                        r.verify_staging_agent_reads()
                run.assert_not_called()

    def test_no_active_or_no_succeeded_deployment_fails_the_deploy(self):
        cases = {
            "no active deployment": dict(deployment_id=None),
            "not SUCCEEDED": dict(state="FAILED"),
        }
        for label, kwargs in cases.items():
            with self.subTest(label):
                r = self._reads_runner(env_vars=self._names_only(), **kwargs)
                with mock.patch.object(L.subprocess, "run") as run:
                    with self.assertRaises(RuntimeError):
                        r.verify_staging_agent_reads()
                run.assert_not_called()

    def test_no_other_target_runs_the_post_roll_check(self):
        for target in ("prod", "dev", "pv1"):
            with self.subTest(target):
                r = self._reads_runner(target=target)
                with mock.patch.object(L.subprocess, "run") as run:
                    r.verify_staging_agent_reads()
                run.assert_not_called()
                r.w.apps.get.assert_not_called()

    def test_deploy_all_checks_right_after_the_roll(self):
        import deploy_all

        order = []
        r = mock.Mock()
        r.apps_deploy.side_effect = lambda *a: order.append("apps_deploy")
        r.verify_staging_agent_reads.side_effect = lambda: order.append("verify")
        args = mock.Mock(skip_app_roll=False, gate=deploy_all.Gate())
        deploy_all._run_step("apps_deploy", None, r, None, "staging", args)
        self.assertEqual(order, ["apps_deploy", "verify"])
        # The baseline is the apps bundle's last pre step now, before the
        # upload (TestTheStoppedStagingAgentStartsBeforeTheUpload).
        r.record_staging_agent_deployments.assert_not_called()

    def test_deploy_all_does_not_upload_when_the_pre_step_fails(self):
        import deploy_all

        r = mock.Mock()
        r.start_stopped_staging_agent.side_effect = RuntimeError("no tag")
        args = mock.Mock(skip_app_roll=False, gate=deploy_all.Gate())
        with self.assertRaises(RuntimeError):
            deploy_all._run_step(
                "start_stopped_staging_agent", None, r, None, "staging", args
            )
        r.bundle_deploy.assert_not_called()
        r.apps_deploy.assert_not_called()

    def test_staging_never_retires_its_own_role(self):
        # If staging's role ever resolved to production's name, retiring it
        # would hand the tables to the role being deleted.
        cmd = self._roles_cmd("staging", "staging", "lakercm-checkpoint-runtime")
        self.assertNotIn(self.FLAG, cmd)


class _FakeStagingAgent:
    """The staging agent as the Apps API and the CLI treat it.

    The agent's compute was STOPPED, and `bundle run` started it (its own
    deployment) and then deployed the new files (another). So here a start
    snapshots the files and tag there WHEN IT
    STARTS and makes a deployment of its own (none for an app that has never
    been deployed); the upload replaces the files and tag; the fake `bundle
    run` starts an app whose compute isn't ACTIVE, then deploys the files and
    tag there now. A STOPPED app reports no active deployment.

    A start's deployment is IN_PROGRESS for `polls` reads of the app, then
    ends `start_outcome` with compute `compute_after`. `polls=None` never
    settles. `active_early` reads compute ACTIVE while the start's deployment
    is still in progress, as the SDK's start waiter would see it.
    `stopped_reads` reads compute still STOPPED that many times after the POST
    (None: for ever) before the start gets going; `start_answer` is the
    compute state in the POST's own answer (Wait.response), None for none.
    `starting` is the compute state while the start is under way; STOPPED
    means compute never shows any progress.
    """

    NAME = "lakercm-agent-staging"
    OLD_ID = "01f1e7b0ed8a1a30836ccc89144aafab"
    PREVIOUS = ("H3 files", "@45312248227-1")

    def __init__(
        self,
        compute="STOPPED",
        start_outcome="SUCCEEDED",
        compute_after="ACTIVE",
        polls=3,
        active_early=False,
        deployed=True,
        exists=True,
        stopped_reads=0,
        start_answer=None,
        starting="STARTING",
    ):
        self.stopped_reads = stopped_reads
        self.start_answer = start_answer
        self.starting = starting
        self._stopped_left = 0
        self.exists = exists
        self.compute = compute
        self.files = self.PREVIOUS
        self.deployments = []
        if deployed and exists:
            self._deploy(self.OLD_ID, "SUCCEEDED")
        self.active = (
            None if compute == "STOPPED" or not self.deployments else self.OLD_ID
        )
        self.pending = None
        self.events = []
        self.start_outcome = start_outcome
        self.compute_after = compute_after
        self.polls = polls
        self.active_early = active_early
        self._left = None

    def _deploy(self, dep_id, state):
        self.deployments.append(
            dict(
                id=dep_id,
                state=state,
                files=self.files,
                created=f"2026-11-24T04:{len(self.deployments):02d}:00Z",
            )
        )
        return self.deployments[-1]

    def _by_id(self, dep_id):
        return next(d for d in self.deployments if d["id"] == dep_id)

    def _missing(self):
        from databricks.sdk.errors import NotFound

        if not self.exists:
            raise NotFound(f"App {self.NAME} does not exist")

    # The Apps API.
    def start(self, name):
        from databricks.sdk.service.apps import App

        self._missing()
        self.events.append("start")
        self._stopped_left = self.stopped_reads
        if self._stopped_left == 0:
            self.compute = "ACTIVE" if self.active_early else self.starting
        if self.deployments:
            self.pending = self._deploy(f"start-{len(self.deployments)}", "IN_PROGRESS")
        self._left = self.polls
        answer = None
        if self.start_answer:
            answer = App.from_dict(
                {"name": self.NAME, "compute_status": {"state": self.start_answer}}
            )
        return mock.Mock(response=answer)

    def _advance(self):
        if self._stopped_left != 0:
            # Still reads STOPPED after the POST; None never moves on.
            if self._stopped_left is not None:
                self._stopped_left -= 1
                if self._stopped_left == 0:
                    self.compute = "ACTIVE" if self.active_early else self.starting
            return
        if self._left is None and self.pending is None:
            return
        if self._left is None:
            return  # never settles
        self._left -= 1
        if self._left > 0:
            return
        self._left = None
        self.compute = self.compute_after
        if self.pending is not None:
            self.pending["state"] = self.start_outcome
            if self.start_outcome == "SUCCEEDED":
                self.active = self.pending["id"]
            self.pending = None
        self.events.append("settled")

    def get(self, name):
        from databricks.sdk.service.apps import App

        self._missing()
        self._advance()
        body = {"name": self.NAME, "compute_status": {"state": self.compute}}
        if self.active:
            d = self._by_id(self.active)
            body["active_deployment"] = {
                "deployment_id": d["id"],
                "status": {"state": d["state"]},
                "create_time": d["created"],
                "env_vars": [{"name": "PGUSER"}, {"name": "PGAPPNAME"}],
            }
        if self.pending is not None:
            body["pending_deployment"] = {
                "deployment_id": self.pending["id"],
                "status": {"state": self.pending["state"]},
            }
        return App.from_dict(body)

    def list_deployments(self, app_name):
        from databricks.sdk.service.apps import AppDeployment

        self._missing()
        return [
            AppDeployment.from_dict(
                {
                    "deployment_id": d["id"],
                    "status": {"state": d["state"]},
                    "create_time": d["created"],
                }
            )
            for d in self.deployments
        ]

    # The bundle CLI.
    def upload(self, files):
        self.events.append("upload")
        self.files = files
        if not self.exists:
            self.exists, self.compute = True, "ACTIVE"

    def bundle_run(self):
        self.events.append("bundle run")
        if self.compute != "ACTIVE":
            self.events.append("implicit start")
            if self.deployments:
                self._deploy(f"start-{len(self.deployments)}", "SUCCEEDED")
            self.compute = "ACTIVE"
        self.active = self._deploy(f"roll-{len(self.deployments)}", "SUCCEEDED")["id"]


class TestTheStoppedStagingAgentStartsBeforeTheUpload(unittest.TestCase):
    """A stopped staging agent starts before the apps upload.

    An earlier ordering took the baseline after the upload, so `bundle run`
    started the STOPPED agent (one deployment) before deploying the new files
    (another), and the check failed "the check needs exactly one". The check
    stays as it is.
    """

    TAG = "@45322306913-1"
    THIS_RUN = ("H4 files", TAG)

    def _runner(self, fake, target="staging", tag=TAG):
        patcher = mock.patch.dict(os.environ, {"BUNDLE_VAR_agent_pg_appname_tag": tag})
        patcher.start()
        self.addCleanup(patcher.stop)
        r = _make_runner(lambda kind, name: True)
        r.dry_run = False
        r.cfg.target = r.cfg.branch_id = target
        r.cfg.checkpoint_role_name = "lakercm-checkpoint-runtime-staging"
        r.cfg.agent_app_name = fake.NAME
        r.w = mock.Mock()
        r.w.apps.get.side_effect = fake.get
        r.w.apps.start.side_effect = fake.start
        r.w.apps.list_deployments.side_effect = fake.list_deployments
        r.log = mock.Mock()
        r.bind_existing_apps = mock.Mock(return_value=[])
        r.bundle_deploy = mock.Mock(side_effect=lambda: fake.upload(self.THIS_RUN))
        r.apps_deploy = mock.Mock(side_effect=lambda *a: fake.bundle_run())
        r.start_apps = mock.Mock()
        # The experiment-id step: its own tests are in test_slot_experiments.
        r.export_traces_experiment_id = mock.Mock(return_value="123")
        r.cfg.traces_experiment_name = "/Shared/lakercm/traces_staging"
        return r

    def _deploy_apps_bundle(self, r, target="staging"):
        """deploy_all's apps bundle, pre steps to post steps, as CD runs it."""
        import bundle_registry as R
        import deploy_all

        args = mock.Mock(
            dry_run=False,
            skip_preflight=True,
            skip_validate=True,
            skip_app_roll=False,
            skip_reverse_cdf=True,
            skip_semantic_layer=True,
            gate=deploy_all.Gate(),
        )
        with (
            mock.patch.object(deploy_all, "apply_bundle_state_isolation"),
            mock.patch.object(deploy_all, "load_config", return_value=r.cfg),
            mock.patch.object(deploy_all, "Runner", return_value=r),
            mock.patch.object(L.subprocess, "run") as run,
        ):
            deploy_all.deploy_bundle(R.BY_KEY["apps"], target, args)
        return run

    def _logged(self, r):
        return "\n".join(str(c.args[0]) for c in r.log.call_args_list)

    def test_a_stopped_agent_starts_before_the_upload_and_the_check_sees_one(self):
        # Red with the live error: "the deployments new since the
        # roll began are [the start's, the roll's]: the check needs exactly one".
        fake = _FakeStagingAgent()
        r = self._runner(fake)
        run = self._deploy_apps_bundle(r)
        self.assertEqual(fake.events, ["start", "settled", "upload", "bundle run"])
        old, start, roll = fake.deployments
        # The start ran the previous run's files and tag, and is in the baseline.
        self.assertEqual(start["files"], _FakeStagingAgent.PREVIOUS)
        self.assertEqual(start["state"], "SUCCEEDED")
        self.assertEqual(r._staging_agent_pre_roll_ids, {old["id"], start["id"]})
        # One deployment carries this run's tag: the roll's, the active one.
        self.assertEqual(
            [d["id"] for d in fake.deployments if d["files"][1] == self.TAG],
            [roll["id"]],
        )
        self.assertEqual(fake.active, roll["id"])
        cmds = [c.args[0] for c in run.call_args_list]
        [reads] = [i for i, c in enumerate(cmds) if "--agent-reads-app" in c]
        cmd = cmds[reads]
        self.assertEqual(cmd[cmd.index("--agent-reads-app") + 1], fake.NAME + self.TAG)
        # The strict policy-corpus seed is the apps bundle's last step,
        # after the reads check.
        self.assertTrue(cmds[-1][1].endswith("policy_corpus.py"), cmds[-1])
        self.assertGreater(len(cmds) - 1, reads)

    def test_a_running_agent_is_not_started_and_the_check_sees_one(self):
        fake = _FakeStagingAgent(compute="ACTIVE")
        r = self._runner(fake)
        self._deploy_apps_bundle(r)
        self.assertEqual(fake.events, ["upload", "bundle run"])
        r.w.apps.start.assert_not_called()
        self.assertEqual(r._staging_agent_pre_roll_ids, {_FakeStagingAgent.OLD_ID})

    def test_a_failed_old_start_with_compute_active_proceeds(self):
        # A broken previous snapshot can't block a fix forward.
        fake = _FakeStagingAgent(start_outcome="FAILED")
        r = self._runner(fake)
        self._deploy_apps_bundle(r)
        self.assertEqual(fake.events, ["start", "settled", "upload", "bundle run"])
        self.assertEqual([d["state"] for d in fake.deployments][1], "FAILED")
        self.assertNotIn("implicit start", fake.events)

    def test_a_start_that_leaves_compute_down_fails_before_the_upload(self):
        for compute_after in ("ERROR", "STOPPED", "DELETING"):
            for outcome in ("FAILED", "SUCCEEDED"):
                with self.subTest(compute=compute_after, start=outcome):
                    fake = _FakeStagingAgent(
                        start_outcome=outcome, compute_after=compute_after
                    )
                    r = self._runner(fake)
                    with self.assertRaisesRegex(RuntimeError, "start failed") as cm:
                        self._deploy_apps_bundle(r)
                    self.assertIn("Nothing was uploaded", str(cm.exception))
                    self.assertIn(fake.deployments[1]["id"], str(cm.exception))
                    r.bundle_deploy.assert_not_called()
                    r.apps_deploy.assert_not_called()
                    self.assertNotIn("upload", fake.events)

    def test_a_start_still_pending_at_the_deadline_fails_before_the_upload(self):
        fake = _FakeStagingAgent(polls=None)
        r = self._runner(fake)
        with self.assertRaisesRegex(RuntimeError, "didn't settle within 1200s") as cm:
            self._deploy_apps_bundle(r)
        # The ids and states go in the error.
        self.assertIn(f"{fake.deployments[1]['id']} IN_PROGRESS", str(cm.exception))
        self.assertGreaterEqual(r._clock(), L.AGENT_START_SETTLE_S)
        r.bundle_deploy.assert_not_called()
        self.assertNotIn("upload", fake.events)

    def test_compute_active_before_the_starts_deployment_is_done_still_waits(self):
        # The SDK's start waiter returns here; the step waits for the start's
        # deployment, so it can't land after the baseline.
        fake = _FakeStagingAgent(active_early=True)
        r = self._runner(fake)
        self._deploy_apps_bundle(r)
        self.assertEqual(fake.events, ["start", "settled", "upload", "bundle run"])
        self.assertIn(fake.deployments[1]["id"], r._staging_agent_pre_roll_ids)

    def test_a_stopped_read_right_after_the_start_waits(self):
        # The SDK's waiter would fail on these reads
        # (apps.py:2916-2918); the step waits for compute to move on.
        fake = _FakeStagingAgent(stopped_reads=2)
        r = self._runner(fake)
        self._deploy_apps_bundle(r)
        self.assertEqual(fake.events, ["start", "settled", "upload", "bundle run"])
        self.assertIn(fake.deployments[1]["id"], r._staging_agent_pre_roll_ids)

    def test_compute_that_never_leaves_stopped_times_out_before_the_upload(self):
        fake = _FakeStagingAgent(stopped_reads=None)
        r = self._runner(fake)
        with self.assertRaisesRegex(
            RuntimeError, r"didn't settle within 1200s \(last read: compute STOPPED"
        ):
            self._deploy_apps_bundle(r)
        r.bundle_deploy.assert_not_called()

    def test_stopped_after_the_posts_own_starting_answer_fails_at_once(self):
        fake = _FakeStagingAgent(stopped_reads=None, start_answer="STARTING")
        r = self._runner(fake)
        with self.assertRaisesRegex(RuntimeError, "start failed .*compute STOPPED"):
            self._deploy_apps_bundle(r)
        self.assertLess(r._clock(), L.ROLL_HEALTH_POLL_S)
        r.bundle_deploy.assert_not_called()

    def test_a_never_deployed_shell_starts_with_nothing_to_wait_for(self):
        # deploy_all's bootstrap_apps shell: no compute, no deployment.
        fake = _FakeStagingAgent(deployed=False)
        r = self._runner(fake)
        self._deploy_apps_bundle(r)
        self.assertEqual(fake.events, ["start", "settled", "upload", "bundle run"])
        self.assertEqual(r._staging_agent_pre_roll_ids, set())
        self.assertEqual(len(fake.deployments), 1)

    def test_an_agent_the_deploy_creates_is_not_started(self):
        fake = _FakeStagingAgent(exists=False)
        r = self._runner(fake)
        self._deploy_apps_bundle(r)
        self.assertEqual(fake.events, ["upload", "bundle run"])
        r.w.apps.start.assert_not_called()
        self.assertEqual(r._staging_agent_pre_roll_ids, set())

    def test_a_missing_tag_refuses_before_the_start(self):
        fake = _FakeStagingAgent()
        r = self._runner(fake, tag="")
        with self.assertRaisesRegex(RuntimeError, "is not set"):
            self._deploy_apps_bundle(r)
        r.w.apps.start.assert_not_called()
        r.bundle_deploy.assert_not_called()

    # The listing
    # wasn't bounded, and a settled poll returned without the deadline check.

    def test_a_listing_that_answers_past_the_deadline_is_not_accepted(self):
        # Before the fix, the start "settled" at 1201 s and the upload went ahead.
        fake = _FakeStagingAgent()
        r = self._runner(fake)

        def late(app_name):
            answer = fake.list_deployments(app_name)
            if "settled" in fake.events:
                r._clock.now = max(r._clock.now, L.AGENT_START_SETTLE_S + 1)
            return answer

        r.w.apps.list_deployments.side_effect = late
        with self.assertRaisesRegex(RuntimeError, "didn't settle within 1200s") as cm:
            self._deploy_apps_bundle(r)
        start_id = fake.deployments[1]["id"]
        self.assertIn(f"[{start_id} SUCCEEDED] at 1201s", str(cm.exception))
        self.assertIn("past the 1200s bound: not accepted", self._logged(r))
        r.bundle_deploy.assert_not_called()
        r.apps_deploy.assert_not_called()
        self.assertNotIn("upload", fake.events)

    def test_a_listing_that_hangs_is_abandoned_and_the_start_times_out(self):
        # The loop used to block on the listing, then upload once it answered.
        import threading
        import time

        fake = _FakeStagingAgent()
        r = self._runner(fake)
        release = threading.Event()
        self.addCleanup(release.set)

        def hangs(app_name):
            if "start" in fake.events:
                release.wait(30)
            return fake.list_deployments(app_name)

        r.w.apps.list_deployments.side_effect = hangs
        began = time.monotonic()
        with (
            mock.patch.object(L, "ROLL_HEALTH_READ_TIMEOUT_S", 0.2),
            mock.patch.object(L, "AGENT_START_SETTLE_S", 30.0),
            self.assertRaisesRegex(RuntimeError, "didn't settle within 30s") as cm,
        ):
            self._deploy_apps_bundle(r)
        self.assertLess(time.monotonic() - began, 10)
        self.assertIn("no deployment list since the start yet", str(cm.exception))
        self.assertIn(
            f"could not list {fake.NAME}'s deployments: TimeoutError", self._logged(r)
        )
        r.bundle_deploy.assert_not_called()
        self.assertNotIn("upload", fake.events)

    def test_compute_error_fails_at_once_while_the_listing_fails(self):
        # The listing's error used to drop the ERROR read, so the wait ran 1200 s.
        fake = _FakeStagingAgent(start_outcome="FAILED", compute_after="ERROR")
        r = self._runner(fake)

        def fails(app_name):
            if "start" in fake.events:
                raise ConnectionError("listing unavailable")
            return fake.list_deployments(app_name)

        r.w.apps.list_deployments.side_effect = fails
        with self.assertRaisesRegex(
            RuntimeError, r"start failed \(compute ERROR"
        ) as cm:
            self._deploy_apps_bundle(r)
        self.assertIn("no deployment list since the start yet", str(cm.exception))
        # The third read shows ERROR (polls=3): two polls' sleeps, no more.
        self.assertLessEqual(r._clock(), 2 * L.ROLL_HEALTH_POLL_S)
        self.assertIn(f"could not list {fake.NAME}'s deployments", self._logged(r))
        r.bundle_deploy.assert_not_called()

    def test_a_listing_that_fails_or_hangs_before_the_start_starts_nothing(self):
        import threading

        release = threading.Event()
        self.addCleanup(release.set)

        def fails(app_name):
            raise ConnectionError("listing unavailable")

        def hangs(app_name):
            release.wait(30)
            return []

        for name, listing in (("fails", fails), ("hangs", hangs)):
            with self.subTest(name):
                fake = _FakeStagingAgent()
                r = self._runner(fake)
                r.w.apps.list_deployments.side_effect = listing
                with (
                    mock.patch.object(L, "ROLL_HEALTH_READ_TIMEOUT_S", 0.2),
                    self.assertRaisesRegex(
                        RuntimeError,
                        f"could not list {fake.NAME}'s deployments before its start",
                    ) as cm,
                ):
                    self._deploy_apps_bundle(r)
                self.assertIn("Nothing was started or uploaded", str(cm.exception))
                r.w.apps.start.assert_not_called()
                r.bundle_deploy.assert_not_called()

    def test_a_cancelled_start_with_compute_active_proceeds(self):
        fake = _FakeStagingAgent(start_outcome="CANCELLED")
        r = self._runner(fake)
        self._deploy_apps_bundle(r)
        self.assertEqual(fake.events, ["start", "settled", "upload", "bundle run"])
        old, start, roll = fake.deployments
        self.assertEqual(start["state"], "CANCELLED")
        self.assertEqual(r._staging_agent_pre_roll_ids, {old["id"], start["id"]})
        self.assertEqual(fake.active, roll["id"])

    def test_stopped_after_an_ended_start_with_no_progress_seen_fails(self):
        # Compute never leaves STOPPED, but the start's deployment ends.
        for outcome in ("FAILED", "SUCCEEDED", "CANCELLED"):
            with self.subTest(outcome):
                fake = _FakeStagingAgent(
                    starting="STOPPED", start_outcome=outcome, compute_after="STOPPED"
                )
                r = self._runner(fake)
                with self.assertRaisesRegex(
                    RuntimeError, r"start failed \(compute STOPPED"
                ) as cm:
                    self._deploy_apps_bundle(r)
                start_id = fake.deployments[1]["id"]
                self.assertIn(f"[{start_id} {outcome}]", str(cm.exception))
                self.assertLess(r._clock(), L.AGENT_START_SETTLE_S)
                r.bundle_deploy.assert_not_called()

    def test_the_listing_reads_every_page_on_its_own_thread(self):
        # list_deployments pages lazily: a page that never comes must not hold
        # the caller past the bound.
        import threading
        import time
        from types import SimpleNamespace

        from databricks.sdk.service.apps import AppDeployment

        release = threading.Event()
        self.addCleanup(release.set)

        def pages(app_name, hang=False):
            yield AppDeployment.from_dict(
                {"deployment_id": "a", "status": {"state": "SUCCEEDED"}}
            )
            if hang:
                release.wait(30)
            yield AppDeployment.from_dict({"deployment_id": "b"})

        r = _make_runner(lambda kind, name: True)
        r.w = SimpleNamespace(apps=SimpleNamespace(list_deployments=pages))
        self.assertEqual(r._deployment_states("app", 5), {"a": "SUCCEEDED", "b": ""})
        r.w.apps.list_deployments = lambda app_name: pages(app_name, hang=True)
        began = time.monotonic()
        with self.assertRaises(TimeoutError):
            r._deployment_states("app", 0.2)
        self.assertLess(time.monotonic() - began, 5)

        def fails(app_name):
            raise ConnectionError("listing unavailable")

        r.w.apps.list_deployments = fails
        with self.assertRaises(ConnectionError):
            r._deployment_states("app", 5)

    def test_no_other_target_starts_or_reads_the_agent_here(self):
        for target in ("prod", "dev", "pv1"):
            with self.subTest(target):
                fake = _FakeStagingAgent()
                r = self._runner(fake, target=target, tag="")
                r.start_stopped_staging_agent()
                r.w.apps.get.assert_not_called()
                r.w.apps.start.assert_not_called()
                r.w.apps.list_deployments.assert_not_called()

    def test_a_dry_run_starts_nothing(self):
        fake = _FakeStagingAgent()
        r = self._runner(fake)
        r.dry_run = True
        r.start_stopped_staging_agent()
        r.w.apps.get.assert_not_called()
        r.w.apps.start.assert_not_called()

    def test_the_start_is_the_apps_bundles_last_pre_step(self):
        import bundle_registry as R

        self.assertEqual(R.BY_KEY["apps"].pre[-1], "start_stopped_staging_agent")
        self.assertNotIn("start_stopped_staging_agent", R.BY_KEY["apps"].post)


class TestTheAgentSessionTag(unittest.TestCase):
    """Staging's per-run tag on the agent's PGAPPNAME."""

    def test_the_tag_is_the_run_and_its_attempt(self):
        import deploy_all

        env = {"GITHUB_RUN_ID": "45312248227", "GITHUB_RUN_ATTEMPT": "2"}
        self.assertEqual(deploy_all.staging_pg_appname_tag(env), "@45312248227-2")
        self.assertEqual(
            {deploy_all.PG_APPNAME_TAG_VAR, L.PG_APPNAME_TAG_ENV},
            {"BUNDLE_VAR_agent_pg_appname_tag"},
        )

    def test_staging_refuses_without_both_run_ids(self):
        import deploy_all

        for env in (
            {},
            {"GITHUB_RUN_ID": "45312248227"},
            {"GITHUB_RUN_ATTEMPT": "1"},
            {"GITHUB_RUN_ID": "x; drop", "GITHUB_RUN_ATTEMPT": "1"},
        ):
            with self.subTest(env):
                with self.assertRaises(ValueError):
                    deploy_all.staging_pg_appname_tag(env)

    def test_the_longest_staging_name_fits_application_name(self):
        # GitHub run ids are 64-bit and attempts are small numbers.
        name = "lakercm-agent-staging" + "@" + "9" * 20 + "-" + "9" * 3
        self.assertLessEqual(len(name.encode()), L.PG_APPNAME_MAX_BYTES)

    def test_dev_and_prod_render_pgappname_as_the_app_name(self):
        import yaml

        bundles = L.REPO_ROOT / "bundles"
        variables = yaml.safe_load((bundles / "_shared" / "variables.yml").read_text())
        self.assertEqual(variables["variables"]["agent_pg_appname_tag"]["default"], "")
        targets = yaml.safe_load((bundles / "_shared" / "targets.yml").read_text())
        for target, body in targets["targets"].items():
            with self.subTest(target):
                self.assertNotIn("agent_pg_appname_tag", body.get("variables") or {})
        # Nor any bundle's own targets or the committed GitHub env files: only
        # its declaration and agent_app.yml's PGAPPNAME name it.
        allowed = {
            bundles / "_shared" / "variables.yml",
            bundles / "apps" / "resources" / "agent_app.yml",
        }
        for path in bundles.rglob("*.yml"):
            if path in allowed:
                continue
            with self.subTest(str(path.relative_to(L.REPO_ROOT))):
                self.assertNotIn("agent_pg_appname_tag", path.read_text())
        for path in (L.REPO_ROOT / ".github" / "environments").glob("*.env"):
            with self.subTest(path.name):
                self.assertNotIn("AGENT_PG_APPNAME_TAG", path.read_text().upper())
        agent = yaml.safe_load(
            (bundles / "apps" / "resources" / "agent_app.yml").read_text()
        )["resources"]["apps"]["lakercm_agent_app"]
        env = {e["name"]: e.get("value") for e in agent["config"]["env"]}
        self.assertEqual(
            env["PGAPPNAME"], "${var.agent_app_name}${var.agent_pg_appname_tag}"
        )


class TestTheInventoryRunsUnderCDsEnvironment(unittest.TestCase):
    """The inventory's --check imports add_lakebase_roles,
    which checks REVIEWER_SP_CLIENT_ID / AGENT_SP_CLIENT_ID when imported
    (add_lakebase_roles.py:49-50), and CD exports only BUNDLE_VAR_* names
    (deploy.yml, scripts/export_bundle_vars.py). So the staging dispatch would
    have died at the inventory. The Runner now hands the inventory the ids it
    resolved, the same ones the roles step gets.

    The first test runs the real CLI in a subprocess, with the Runner's argv
    and environment, add_lakebase_roles unmocked; only the network is faked
    (_inventory_cli_boot.py)."""

    BOOT = Path(__file__).resolve().parent / "_inventory_cli_boot.py"
    REVIEWER = "4c2ad0c9-e208-44dd-9dfc-fd64edace8d6"
    AGENT = "ae59b552-7080-44f8-9d7a-9e29c0e83886"
    GROUP = "lakercm-checkpoint-runtime-staging"
    BARE = ("REVIEWER_SP_CLIENT_ID", "AGENT_SP_CLIENT_ID", "CHECKPOINT_ROLE_NAME")

    def _staging_runner(self):
        r = _make_runner(lambda kind, name: True)
        r.dry_run = False
        r.cfg.target = r.cfg.branch_id = "staging"
        r.cfg.pg_host = "ep-staging.example.com"
        r.cfg.reviewer_sp_client_id = self.REVIEWER
        r.cfg.agent_sp_client_id = self.AGENT
        r.cfg.checkpoint_role_name = self.GROUP
        return r

    def _cd_environ(self):
        """os.environ as a CD deploy job has it: BUNDLE_VAR_* names only."""
        env = {k: v for k, v in os.environ.items() if k not in self.BARE}
        env.update(
            GITHUB_ACTIONS="true",
            BUNDLE_VAR_reviewer_sp_client_id=self.REVIEWER,
            BUNDLE_VAR_agent_sp_client_id=self.AGENT,
            BUNDLE_VAR_checkpoint_role_name=self.GROUP,
        )
        return env

    def _calls(self, step):
        """The subprocess calls `step(runner)` makes, under CD's environment."""
        r = self._staging_runner()
        with (
            mock.patch.dict(os.environ, self._cd_environ(), clear=True),
            mock.patch.object(L.subprocess, "run") as run,
        ):
            step(r)
        return run.call_args_list

    def _run(self, argv, env, script=None):
        import subprocess

        cmd = [sys.executable, str(script or self.BOOT), *argv]
        return subprocess.run(
            cmd, env=env, cwd=L.REPO_ROOT, capture_output=True, text=True, timeout=120
        )

    def test_the_check_reaches_the_inventory_read(self):
        (call,) = self._calls(lambda r: r._staging_inventory("--check"))
        argv, env = call.args[0], call.kwargs["env"]
        self.assertEqual(Path(argv[1]).name, "staging_branch_inventory.py")
        proc = self._run(argv[2:], env)
        out = proc.stdout + proc.stderr
        self.assertNotIn("is not set", out)
        self.assertEqual(proc.returncode, 0, out)
        self.assertIn("[boot] read the relations", out)
        self.assertIn("every required relation is there", out)

    def test_the_inventory_gets_the_roles_steps_ids(self):
        check, roles = self._calls(lambda r: r.provision_lakebase_roles())
        self.assertEqual(Path(check.args[0][1]).name, "staging_branch_inventory.py")
        self.assertEqual(Path(roles.args[0][1]).name, "add_lakebase_roles.py")
        for key, want in zip(self.BARE, (self.REVIEWER, self.AGENT, self.GROUP)):
            with self.subTest(key):
                self.assertEqual(roles.kwargs["env"][key], want)
                self.assertEqual(check.kwargs["env"][key], want)

    def test_add_lakebase_roles_still_fails_closed_without_them(self):
        script = L.REPO_ROOT / "scripts" / "add_lakebase_roles.py"
        argv = ["--project", "lakercm", "--branch", "staging"]
        proc = self._run(argv, self._cd_environ(), script=script)
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn("$REVIEWER_SP_CLIENT_ID is not set", proc.stderr)

    def test_staging_refuses_an_unresolved_id_instead_of_skipping(self):
        for field in ("reviewer_sp_client_id", "agent_sp_client_id"):
            with self.subTest(field):
                r = self._staging_runner()
                setattr(r.cfg, field, "")
                with (
                    mock.patch.object(L.subprocess, "run") as run,
                    self.assertRaises(RuntimeError) as ctx,
                ):
                    r.provision_lakebase_roles()
                run.assert_not_called()
                self.assertIn(f"BUNDLE_VAR_{field}", str(ctx.exception))

    def test_the_lakebase_bundle_stops_there_before_the_checkpointer_step(self):
        import deploy_all
        from bundle_registry import BY_KEY

        spec = BY_KEY["lakebase"]
        self.assertLess(
            spec.post.index("lakebase_roles"), spec.post.index("checkpointer_migration")
        )
        args = mock.Mock(skip_pg_host_sync=True, skip_lakebase_roles=False)
        for field in ("reviewer_sp_client_id", "agent_sp_client_id"):
            with self.subTest(field):
                r = self._staging_runner()
                setattr(r.cfg, field, "")
                with (
                    mock.patch.object(L.subprocess, "run") as run,
                    mock.patch.object(r, "migrate_checkpointer_owner") as migrate,
                    self.assertRaises(RuntimeError),
                ):
                    for step in spec.post:
                        deploy_all._run_step(step, spec, r, r.cfg, "staging", args)
                run.assert_not_called()
                migrate.assert_not_called()

    def test_the_inventory_refuses_an_unresolved_id(self):
        for mode in ("--check", "--verify"):
            with self.subTest(mode):
                r = self._staging_runner()
                r.cfg.agent_sp_client_id = ""
                with (
                    mock.patch.object(L.subprocess, "run") as run,
                    self.assertRaises(RuntimeError),
                ):
                    r._staging_inventory(mode)
                run.assert_not_called()

    def test_other_targets_still_skip_without_ids(self):
        cases = {
            "prod": ("prod", "lakercm-checkpoint-runtime"),
            "dev": ("production", "lakercm-checkpoint-runtime-dev"),
            "pv1": ("pv1", "11111111-2222-3333-4444-555555555555"),
        }
        for target, (branch, role) in cases.items():
            with self.subTest(target):
                r = _make_runner(lambda kind, name: True)
                r.dry_run = False
                r.cfg.target, r.cfg.branch_id = target, branch
                r.cfg.checkpoint_role_name = role
                with mock.patch.object(L.subprocess, "run") as run:
                    r.provision_lakebase_roles()
                run.assert_not_called()


class TestAppsDeployOnTheDirectEngine(unittest.TestCase):
    """The apps bundle's terraform pin made its bind the first terraform init CD
    ever ran, and terraform could not initialize on the CI runner. The
    direct-engine bug the pin dodged is fixed in CLI 1.15.0."""

    def test_the_apps_bundle_pins_no_terraform_engine(self):
        import yaml

        config = yaml.safe_load(
            (L.REPO_ROOT / "bundles" / "apps" / "databricks.yml").read_text()
        )
        self.assertNotEqual(config["bundle"].get("engine"), "terraform")

    def _check(self, version_output, order=("apps",)):
        import deploy_all as D

        done = mock.Mock(stdout=version_output)
        with mock.patch.object(D.subprocess, "run", return_value=done):
            D._assert_cli_supports(list(order))

    def test_a_cli_with_the_update_mask_regression_is_refused(self):
        with self.assertRaises(SystemExit) as ctx:
            self._check("Databricks CLI v1.14.1")
        self.assertIn("1.15.0", str(ctx.exception))

    def test_the_fixed_cli_passes(self):
        self._check("Databricks CLI v1.15.0")
        self._check("Databricks CLI v1.17.0")

    def test_a_cli_without_model_services_is_refused_for_ai_gateway(self):
        # 1.15.0 deployed ai_gateway empty: "Warning: unknown field: model_services".
        with self.assertRaises(SystemExit) as ctx:
            self._check("Databricks CLI v1.15.0", order=("ai_gateway", "apps"))
        self.assertIn("ai_gateway", str(ctx.exception))
        self.assertIn("1.17.0", str(ctx.exception))
        self._check("Databricks CLI v1.17.0", order=("ai_gateway", "apps"))

    def test_ci_installs_a_cli_every_bundle_accepts(self):
        import deploy_all as D
        import yaml

        path = L.REPO_ROOT / ".github/actions/setup-deploy-tools/action.yml"
        if not path.exists():
            self.skipTest("no CI in this copy: release archives leave .github/ out")
        action = yaml.safe_load(path.read_text())
        pinned = tuple(
            int(p) for p in action["inputs"]["cli-version"]["default"].split(".")
        )
        self.assertGreaterEqual(pinned, max(m for m, _why in D.MIN_CLI.values()))

    def test_bundles_without_a_minimum_skip_the_version_check(self):
        import deploy_all as D

        with mock.patch.object(D.subprocess, "run") as run:
            D._assert_cli_supports(["foundation", "jobs"])
        run.assert_not_called()


class TestGenieWaitsForItsTables(unittest.TestCase):
    """The Genie API refused the dev space over its missing analytics tables
    (403 "Table ... does not exist"), which stopped jobs, apps and
    observability from deploying at all."""

    def _runner(self, existing, tables):
        import json
        import tempfile
        from types import SimpleNamespace

        r = _make_runner(lambda kind, name: True)
        r.dry_run = False
        r.w = SimpleNamespace(
            tables=SimpleNamespace(
                exists=lambda full_name: SimpleNamespace(
                    table_exists=full_name in existing
                )
            )
        )
        rendered = Path(tempfile.mkdtemp()) / "space.json"
        rendered.write_text(
            json.dumps(
                {"data_sources": {"tables": [{"identifier": t} for t in tables]}}
            )
        )
        return r, rendered

    def test_only_the_missing_tables_are_reported(self):
        r, rendered = self._runner(
            existing={"c.s.claims_coding_metrics"},
            tables=["c.s.claims_coding_metrics", "c.s.fact_review"],
        )
        with mock.patch.object(L, "GENIE_SPACE_JSON", rendered):
            self.assertEqual(r.missing_genie_tables(), ["c.s.fact_review"])

    def test_a_missing_table_skips_the_rest_of_the_genie_bundle(self):
        import bundle_registry as R
        import deploy_all as D

        spec = R.BY_KEY["genie"]
        self.assertEqual(spec.pre, ("genie_render", "genie_sources"))
        runner = mock.Mock()
        runner.missing_genie_tables.return_value = ["c.s.fact_review"]
        args = mock.Mock(dry_run=False, skip_validate=False)
        with (
            mock.patch.object(D, "apply_bundle_state_isolation"),
            mock.patch.object(D, "render_genie_space"),
            mock.patch.object(D, "load_config"),
            mock.patch.object(D, "Runner", return_value=runner),
            mock.patch.object(D.subprocess, "run") as run,
        ):
            self.assertIs(D.deploy_bundle(spec, "dev", args), False)
        run.assert_not_called()  # no bundle validate
        runner.bundle_deploy.assert_not_called()
        runner.verify_genie_space.assert_not_called()

    def test_with_every_table_the_genie_bundle_deploys_and_verifies(self):
        import bundle_registry as R
        import deploy_all as D

        runner = mock.Mock()
        runner.missing_genie_tables.return_value = []
        args = mock.Mock(dry_run=False, skip_validate=True, skip_genie_space=False)
        with (
            mock.patch.object(D, "apply_bundle_state_isolation"),
            mock.patch.object(D, "render_genie_space"),
            mock.patch.object(D, "load_config"),
            mock.patch.object(D, "Runner", return_value=runner),
        ):
            self.assertIs(D.deploy_bundle(R.BY_KEY["genie"], "dev", args), True)
        runner.bundle_deploy.assert_called_once()
        runner.verify_genie_space.assert_called_once()


# Env vars the priming logic reads/writes — snapshot & restore around each test.
_PRIME_VARS = (
    "BUNDLE_VAR_app_warehouse_id",
    "BUNDLE_VAR_rt_warehouse_id",
    "BUNDLE_VAR_documents_pipeline_id",
    "BUNDLE_VAR_app_warehouse_name",
    "LAKERCM_STATE_ROOT",
    "DATABRICKS_BUNDLE_TMP",
)


class _EnvIsolatedTest(unittest.TestCase):
    def setUp(self):
        self._saved = {k: os.environ.get(k) for k in _PRIME_VARS}
        for k in _PRIME_VARS:
            os.environ.pop(k, None)

    def tearDown(self):
        for k, v in self._saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


class TestPrimeLookupPlaceholders(_EnvIsolatedTest):
    def test_fresh_workspace_primes_both_ids(self):
        """Neither resource exists and no id preset -> both primed PENDING, True."""
        r = _make_runner(lambda kind, name: False)
        primed = r.prime_lookup_placeholders()
        self.assertTrue(primed)
        self.assertEqual(os.environ.get("BUNDLE_VAR_app_warehouse_id"), "PENDING")
        self.assertEqual(os.environ.get("BUNDLE_VAR_rt_warehouse_id"), "PENDING")
        self.assertEqual(os.environ.get("BUNDLE_VAR_documents_pipeline_id"), "PENDING")

    def test_existing_workspace_primes_nothing(self):
        """Both resources already exist -> nothing primed, returns False (no-op).

        This is the serverless-prod / dev path: the deploy must be unaffected.
        """
        r = _make_runner(lambda kind, name: True)
        primed = r.prime_lookup_placeholders()
        self.assertFalse(primed)
        self.assertNotIn("BUNDLE_VAR_app_warehouse_id", os.environ)
        self.assertNotIn("BUNDLE_VAR_rt_warehouse_id", os.environ)
        self.assertNotIn("BUNDLE_VAR_documents_pipeline_id", os.environ)

    def test_preset_id_is_never_overwritten(self):
        """A real id already in the env is left untouched even if resource absent."""
        os.environ["BUNDLE_VAR_app_warehouse_id"] = "wh-real-123"
        r = _make_runner(lambda kind, name: False)
        r.prime_lookup_placeholders()
        # The preset real id survives; only the absent pipeline id is primed.
        self.assertEqual(os.environ["BUNDLE_VAR_app_warehouse_id"], "wh-real-123")
        self.assertEqual(os.environ.get("BUNDLE_VAR_documents_pipeline_id"), "PENDING")

    def test_partial_only_primes_the_missing_one(self):
        """Warehouse exists but pipeline doesn't -> only the pipeline id primed."""

        def exists(kind, name):
            return kind == "warehouse"

        r = _make_runner(exists)
        primed = r.prime_lookup_placeholders()
        self.assertTrue(primed)
        self.assertNotIn("BUNDLE_VAR_app_warehouse_id", os.environ)
        self.assertEqual(os.environ.get("BUNDLE_VAR_documents_pipeline_id"), "PENDING")

    def test_idempotent_second_pass_is_noop(self):
        """Once primed, a second call keeps PENDING and returns False.

        After the first pass sets PENDING, the id IS in the env, so the guard
        (`... not in os.environ`) short-circuits — no re-prime, no flip back.
        """
        r = _make_runner(lambda kind, name: False)
        self.assertTrue(r.prime_lookup_placeholders())
        second = r.prime_lookup_placeholders()
        self.assertFalse(second)
        self.assertEqual(os.environ.get("BUNDLE_VAR_app_warehouse_id"), "PENDING")
        self.assertEqual(os.environ.get("BUNDLE_VAR_documents_pipeline_id"), "PENDING")

    def test_the_resolved_warehouse_names_are_checked(self):
        """Priming checks the bundle-RESOLVED names, not an env read.

        An env read with the prod default checked prod's names on a dev deploy,
        where targets.yml renames both warehouses, and left the first dev deploy
        PENDING for good.
        """
        os.environ["BUNDLE_VAR_app_warehouse_name"] = "lakercm_sql_warehouse"
        seen = []

        def exists(kind, name):
            seen.append((kind, name))
            return False

        r = _make_runner(exists)
        r.cfg.app_warehouse_name = "custom_wh_dev"
        r.cfg.rt_warehouse_name = "custom_rt_dev"
        r.prime_lookup_placeholders()
        self.assertIn(("warehouse", "custom_wh_dev"), seen)
        self.assertIn(("warehouse", "custom_rt_dev"), seen)
        self.assertNotIn(("warehouse", "lakercm_sql_warehouse"), seen)


class TestReconcileLookupIds(_EnvIsolatedTest):
    def test_pending_warehouse_ids_are_resolved_by_their_resolved_names(self):
        os.environ["BUNDLE_VAR_rt_warehouse_id"] = "PENDING"
        os.environ["BUNDLE_VAR_app_warehouse_id"] = "wh-real"
        r = _make_runner(lambda kind, name: True)
        r.cfg.rt_warehouse_name = "rt_dev"
        looked_up = []

        def warehouse_id(name):
            looked_up.append(name)
            return "rt-123"

        r._warehouse_id = warehouse_id  # type: ignore[assignment]
        with mock.patch.object(L, "write_override") as write:
            self.assertTrue(r.reconcile_lookup_ids())
        self.assertEqual(looked_up, ["rt_dev"])
        self.assertEqual(os.environ["BUNDLE_VAR_rt_warehouse_id"], "rt-123")
        self.assertEqual(os.environ["BUNDLE_VAR_app_warehouse_id"], "wh-real")
        write.assert_called_once()
        self.assertEqual(write.call_args.args[1:3], ("rt_warehouse_id", "rt-123"))

    def test_nothing_pending_reconciles_nothing(self):
        r = _make_runner(lambda kind, name: True)
        r._warehouse_id = mock.Mock(return_value="x")  # type: ignore[assignment]
        with mock.patch.object(L, "write_override") as write:
            self.assertFalse(r.reconcile_lookup_ids())
        write.assert_not_called()


class TestScrubOrphanGrantsStaysOnItsTarget(unittest.TestCase):
    def test_only_this_targets_warehouses_are_scrubbed(self):
        # A hardcoded default made a dev deploy scrub prod's warehouse.
        r = _make_runner(lambda kind, name: True)
        r.cfg.app_warehouse_name = "std_dev"
        r.cfg.rt_warehouse_name = "rt_dev"
        r._live_sp_uuids = lambda: {"sp"}  # type: ignore[assignment]
        r._scrub_uc_grants = lambda *a, **k: 0  # type: ignore[assignment]
        r._mlflow_experiment_id = lambda path: ""  # type: ignore[assignment]
        r._pipeline_id = lambda name: ""  # type: ignore[assignment]
        r._warehouse_id = lambda name: f"id-{name}"  # type: ignore[assignment]
        scrubbed = []
        r._scrub_workspace_perms = (  # type: ignore[assignment]
            lambda kind, obj_id, live: scrubbed.append((kind, obj_id)) or 0
        )
        r.scrub_orphan_grants()
        warehouses = [obj for kind, obj in scrubbed if kind == "sql/warehouses"]
        self.assertEqual(warehouses, ["id-std_dev", "id-rt_dev"])

    def _scrub(self, suffix: str):
        """(experiment paths looked up, UC securables scrubbed) for a target."""
        r = _make_runner(lambda kind, name: True)
        r.cfg.name_suffix = suffix
        r._live_sp_uuids = lambda: {"sp"}  # type: ignore[assignment]
        securables = []
        r._scrub_uc_grants = (  # type: ignore[assignment]
            lambda kind, name, live: securables.append((kind, name)) or 0
        )
        paths = []
        r._mlflow_experiment_id = (  # type: ignore[assignment]
            lambda path: paths.append(path) or f"id-{path}"
        )
        r._pipeline_id = lambda name: ""  # type: ignore[assignment]
        r._warehouse_id = lambda name: ""  # type: ignore[assignment]
        r._scrub_workspace_perms = lambda *a: 0  # type: ignore[assignment]
        r.scrub_orphan_grants()
        return paths, securables

    def test_only_this_targets_experiments_and_model_are_scrubbed(self):
        # G4: the unsuffixed paths made every dev deploy rewrite PROD's
        # experiment ACLs (permissions.set replaces the list), and staging's
        # would have too. The model lookup never found dev's own model.
        for suffix in ("_dev", "_staging"):
            with self.subTest(suffix=suffix):
                paths, securables = self._scrub(suffix)
                self.assertEqual(
                    paths, [f"{p}{suffix}" for p in L.MLFLOW_EXPERIMENT_PATHS]
                )
                self.assertNotIn("/Shared/lakercm/agent-traces", paths)
                self.assertIn(
                    (L.SecurableType.FUNCTION, f"cat.lakercm.lakercm_agent{suffix}"),
                    securables,
                )

    def test_prod_scrubs_exactly_what_it_did_before(self):
        paths, securables = self._scrub("")
        self.assertEqual(paths, list(L.MLFLOW_EXPERIMENT_PATHS))
        self.assertIn(
            (L.SecurableType.FUNCTION, "cat.lakercm.lakercm_agent"), securables
        )

    def test_the_names_are_the_ones_the_mlflow_bundle_deploys(self):
        import yaml

        doc = yaml.safe_load(
            (
                L.REPO_ROOT / "bundles" / "mlflow" / "resources" / "mlflow.yml"
            ).read_text()
        )
        experiments = {e["name"] for e in doc["resources"]["experiments"].values()}
        variables = yaml.safe_load(
            (L.REPO_ROOT / "bundles" / "_shared" / "variables.yml").read_text()
        )["variables"]
        resolved = {
            name.replace(f"${{var.{key}}}", variables[key]["default"])
            for name in experiments
            for key in (
                "mlflow_legacy_experiment_path",
                "mlflow_legacy_traces_experiment_path",
                "mlflow_legacy_eval_experiment_path",
                "mlflow_experiment_path",
                "mlflow_eval_experiment_path",
            )
            if f"${{var.{key}}}" in name
        }
        self.assertEqual(
            resolved, {f"{p}${{var.name_suffix}}" for p in L.MLFLOW_EXPERIMENT_PATHS}
        )
        (model,) = doc["resources"]["registered_models"].values()
        self.assertEqual(model["name"], "lakercm_agent${var.name_suffix}")

    def test_the_suffix_is_resolved_from_the_bundle(self):
        summary = {
            "variables": {
                "catalog": {"value": "cat"},
                "name_suffix": {"value": "_staging"},
            }
        }
        with mock.patch.object(L, "_bundle_summary", return_value=summary):
            self.assertEqual(L.load_config("staging").name_suffix, "_staging")
        with mock.patch.object(
            L,
            "_bundle_summary",
            return_value={"variables": {"catalog": {"value": "c"}}},
        ):
            self.assertEqual(L.load_config("prod").name_suffix, "")


class TestWarehouseRouting(unittest.TestCase):
    """Which warehouse each consumer reads: RT for the interactive reads, the
    standard warehouse for everything that writes or RT cannot serve."""

    @classmethod
    def setUpClass(cls):
        import yaml

        cls.yaml = yaml
        cls.root = L.REPO_ROOT / "bundles"

    def load(self, rel):
        return self.yaml.safe_load((self.root / rel).read_text())

    def test_the_rt_warehouse_is_lakehouse_rt_by_default(self):
        wh = self.load("foundation/resources/rt_warehouse.yml")["resources"][
            "sql_warehouses"
        ]["lakercm_rt_warehouse"]
        self.assertEqual(wh["name"], "${var.rt_warehouse_name}")
        self.assertEqual(wh["warehouse_type"], "${var.rt_warehouse_type}")
        self.assertEqual(wh["cluster_size"], "${var.rt_warehouse_size}")
        variables = self.load("_shared/variables.yml")["variables"]
        self.assertEqual(variables["rt_warehouse_type"]["default"], "REYDEN")
        # Lakehouse//RT rejects 2X-Small.
        self.assertIn(
            variables["rt_warehouse_size"]["default"],
            ("Small", "Medium", "Large", "X-Large"),
        )

    def test_consumers_read_the_warehouse_they_can_use(self):
        def warehouse_resources(rel):
            app = next(iter(self.load(rel)["resources"]["apps"].values()))
            return {
                r["name"]: r["sql_warehouse"]["id"]
                for r in app["resources"]
                if "sql_warehouse" in r
            }

        # Reviewer analytics read RT; the agent keeps MLflow on the standard one
        # and pins its analytics tools to RT.
        self.assertEqual(
            warehouse_resources("apps/resources/app.yml"),
            {"sql-warehouse": "${var.rt_warehouse_id}"},
        )
        self.assertEqual(
            warehouse_resources("apps/resources/agent_app.yml"),
            {
                "sql-warehouse": "${var.app_warehouse_id}",
                "rt-warehouse": "${var.rt_warehouse_id}",
            },
        )
        # The dashboard's MLflow views fail on RT today; the alerts stay put too.
        dash = self.load("observability/resources/obs_dashboard.yml")["resources"][
            "dashboards"
        ]["lakercm_agent_observability"]
        self.assertEqual(dash["warehouse_id"], "${var.app_warehouse_id}")
        alerts = self.load("observability/resources/obs_alerts.yml")["resources"][
            "alerts"
        ]
        self.assertTrue(alerts)
        for key, alert in alerts.items():
            with self.subTest(alert=key):
                self.assertEqual(alert["warehouse_id"], "${var.app_warehouse_id}")

    def test_genie_and_mlflow_stay_on_the_standard_warehouse(self):
        genie = self.load("genie/databricks.yml")["variables"]["genie_warehouse_id"]
        self.assertEqual(genie["lookup"]["warehouse"], "${var.app_warehouse_name}")
        mlflow = self.load("mlflow/databricks.yml")["variables"]["app_warehouse_id"]
        self.assertEqual(mlflow["lookup"]["warehouse"], "${var.app_warehouse_name}")

    def test_every_lookup_is_primed_in_ci(self):
        import glob
        import re

        path = L.REPO_ROOT / ".github" / "workflows" / "ci.yml"
        if not path.exists():
            self.skipTest("no CI in this copy: release archives leave .github/ out")
        ci = path.read_text()
        primed = set(re.findall(r"export BUNDLE_VAR_(\w+)=PENDING", ci))
        for path in glob.glob(str(self.root / "*" / "databricks.yml")):
            variables = (
                self.yaml.safe_load(Path(path).read_text()).get("variables") or {}
            )
            for name, spec in variables.items():
                if isinstance(spec, dict) and "lookup" in spec:
                    with self.subTest(bundle=Path(path).parent.name, lookup=name):
                        self.assertIn(name, primed)

    def test_the_dead_warehouse_name_variable_stays_gone(self):
        # Deployers never chose it: every consumer resolves the bundle-managed
        # warehouses by their own name variables.
        variables = self.load("_shared/variables.yml")["variables"]
        self.assertNotIn("warehouse_name", variables)
        env_example = (L.REPO_ROOT / ".env.example").read_text()
        self.assertNotIn("BUNDLE_VAR_warehouse_name", env_example)


class TestStateRootIsolation(_EnvIsolatedTest):
    _BUNDLE = Path("bundles/apps")

    def test_unset_is_todays_behavior(self):
        """No LAKERCM_STATE_ROOT -> state_root None, paths under the bundle dir."""
        self.assertIsNone(L.state_root())
        self.assertEqual(L.bundle_state_dir(self._BUNDLE), self._BUNDLE)
        self.assertEqual(
            L.overrides_path("prod", bundle_dir=self._BUNDLE),
            self._BUNDLE
            / ".databricks"
            / "bundle"
            / "prod"
            / "variable-overrides.json",
        )

    def test_set_redirects_under_isolated_root_namespaced_by_bundle(self):
        """With the root set, state + override writes move under <root>/<bundle>."""
        # Use an already-absolute, symlink-free root so the expected path is the
        # literal one (.resolve() is a no-op here). /tmp -> /private/tmp on macOS,
        # so build the expectation from the same resolve() the code uses.
        root = Path("/tmp/classic_state").resolve()
        os.environ["LAKERCM_STATE_ROOT"] = "/tmp/classic_state"
        self.assertEqual(L.state_root(), root)
        # Namespaced by the bundle dir's name so the 8 bundles don't collide
        # (DATABRICKS_BUNDLE_TMP is keyed by target only).
        self.assertEqual(L.bundle_state_dir(self._BUNDLE), root / "apps")
        self.assertEqual(
            L.overrides_path("prod", bundle_dir=self._BUNDLE),
            root
            / "apps"
            / ".databricks"
            / "bundle"
            / "prod"
            / "variable-overrides.json",
        )

    def test_relative_root_becomes_absolute(self):
        """A relative LAKERCM_STATE_ROOT is resolved to an absolute path so
        DATABRICKS_BUNDLE_TMP is stable regardless of the CWD each CLI call uses."""
        os.environ["LAKERCM_STATE_ROOT"] = "relative/classic_state"
        root = L.state_root()
        self.assertIsNotNone(root)
        self.assertTrue(root.is_absolute(), f"{root} should be absolute")
        self.assertEqual(root, Path("relative/classic_state").resolve())
        # And it propagates through the derived paths.
        self.assertTrue(L.bundle_state_dir(self._BUNDLE).is_absolute())
        self.assertTrue(L.overrides_path("prod", bundle_dir=self._BUNDLE).is_absolute())

    def test_apply_isolation_sets_bundle_tmp_and_creates_dir(self):
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            os.environ["LAKERCM_STATE_ROOT"] = tmp
            L.apply_bundle_state_isolation(Path("bundles/foundation"))
            # state_root() resolves symlinks (macOS tmp -> /private/tmp), so
            # build the expectation the same way.
            want = str(Path(tmp).resolve() / "foundation" / "_tmp")
            self.assertEqual(os.environ.get("DATABRICKS_BUNDLE_TMP"), want)
            self.assertTrue(Path(want).is_dir())

    def test_apply_isolation_noop_when_unset(self):
        L.apply_bundle_state_isolation(Path("bundles/apps"))
        self.assertNotIn("DATABRICKS_BUNDLE_TMP", os.environ)


def _fake_ws(
    *,
    warehouses=(),
    jobs=(),
    pipelines=(),
    apps=(),
    uc_present=frozenset(),
    dashboards=(),
    alerts=(),
    serving=(),
):
    """A WorkspaceClient stand-in exposing only the lookups the adopt resolver
    uses. Tuples are (name, id) pairs; uc_present is a set of existing UC full
    names. Every accessor tolerates the SDK's extra kwargs."""
    from types import SimpleNamespace

    def _ns(**kw):
        return SimpleNamespace(**kw)

    def uc_get(full_name, *a, **k):
        if full_name in uc_present:
            return _ns(full_name=full_name)
        raise L.NotFound(full_name)

    def vol_read(name, *a, **k):
        return uc_get(name)

    def app_get(name, *a, **k):
        if name in {n for n in apps}:
            return _ns(name=name)
        raise L.NotFound(name)

    def job_list(name=None, *a, **k):
        return [
            _ns(job_id=i, settings=_ns(name=n))
            for (n, i) in jobs
            if name is None or n == name
        ]

    def pipe_list(filter=None, *a, **k):
        return [_ns(name=n, pipeline_id=i) for (n, i) in pipelines]

    return SimpleNamespace(
        schemas=_ns(get=uc_get),
        volumes=_ns(read=vol_read),
        registered_models=_ns(get=uc_get),
        apps=_ns(get=app_get),
        warehouses=_ns(
            list=lambda *a, **k: [_ns(name=n, id=i) for (n, i) in warehouses]
        ),
        jobs=_ns(list=job_list),
        pipelines=_ns(list_pipelines=pipe_list),
        lakeview=_ns(
            list=lambda *a, **k: [
                _ns(display_name=n, dashboard_id=i) for (n, i) in dashboards
            ]
        ),
        alerts_v2=_ns(
            list_alerts=lambda *a, **k: [_ns(display_name=n, id=i) for (n, i) in alerts]
        ),
        serving_endpoints=_ns(list=lambda *a, **k: [_ns(name=n) for n in serving]),
    )


class TestAdoptPreexistingResources(unittest.TestCase):
    """The cross-deployer reconciliation: a resource that exists in the
    workspace but not in THIS deployer's state (id absent in summary) is bound
    so `bundle deploy` updates it, instead of failing to re-create it.

    This is what broke CD on every dev merge after the rename — laptop deploys
    (as the user) created the renamed resources, and CD (the deployer SP that
    owns dev's state) then could not create them again.
    """

    def _runner(self, ws):
        r = _make_runner(lambda kind, name: True)
        r.w = ws
        return r

    # ── _workspace_resource_id: correct bind identifier per type ───────────

    def test_schema_id_is_the_full_name(self):
        r = self._runner(_fake_ws(uc_present={"cat.lakercm_dev"}))
        self.assertEqual(
            r._workspace_resource_id("schemas", {"name": "lakercm_dev"}),
            "cat.lakercm_dev",
        )

    def test_absent_schema_returns_none_so_the_deploy_creates_it(self):
        r = self._runner(_fake_ws(uc_present=frozenset()))
        self.assertIsNone(r._workspace_resource_id("schemas", {"name": "lakercm_dev"}))

    def test_volume_id_uses_target_schema_when_interpolated(self):
        r = self._runner(_fake_ws(uc_present={"cat.lakercm.documents_input"}))
        # schema_name is an unresolved ${...}; falls back to cfg.schema (lakercm)
        got = r._workspace_resource_id(
            "volumes",
            {"name": "documents_input", "schema_name": "${resources.schemas.x.name}"},
        )
        self.assertEqual(got, "cat.lakercm.documents_input")

    def test_warehouse_id_comes_from_the_workspace_not_the_name(self):
        r = self._runner(_fake_ws(warehouses=[("lakercm_sql_warehouse_dev", "abc123")]))
        self.assertEqual(
            r._workspace_resource_id(
                "sql_warehouses", {"name": "lakercm_sql_warehouse_dev"}
            ),
            "abc123",
        )

    def test_absent_warehouse_returns_none(self):
        r = self._runner(_fake_ws(warehouses=[("other", "x")]))
        self.assertIsNone(
            r._workspace_resource_id(
                "sql_warehouses", {"name": "lakercm_sql_warehouse_dev"}
            )
        )

    def test_job_and_pipeline_and_app_ids(self):
        r = self._runner(
            _fake_ws(
                jobs=[("lakercm-embed-documents_dev", 42)],
                pipelines=[("lakercm-documents-pipeline-dev", "pl-1")],
                apps=("lakercm-dev",),
            )
        )
        self.assertEqual(
            r._workspace_resource_id("jobs", {"name": "lakercm-embed-documents_dev"}),
            "42",
        )
        self.assertEqual(
            r._workspace_resource_id(
                "pipelines", {"name": "lakercm-documents-pipeline-dev"}
            ),
            "pl-1",
        )
        self.assertEqual(
            r._workspace_resource_id("apps", {"name": "lakercm-dev"}), "lakercm-dev"
        )

    # ── adopt_preexisting_resources: end to end ────────────────────────────

    def _run_adopt(self, r, summary):
        calls = []

        def fake_run(cmd, **kw):
            calls.append(cmd)
            return mock.Mock(returncode=0)

        with (
            mock.patch.object(L, "_bundle_summary", return_value=summary),
            mock.patch.object(L.subprocess, "run", side_effect=fake_run),
        ):
            bound = r.adopt_preexisting_resources()
        return bound, calls

    def test_binds_only_id_absent_resources_that_exist(self):
        r = self._runner(
            _fake_ws(
                uc_present={"cat.lakercm_dev"},
                warehouses=[("lakercm_sql_warehouse_dev", "wh-1")],
            )
        )
        summary = {
            "resources": {
                "schemas": {"lakercm_schema": {"name": "lakercm_dev"}},  # id absent
                "sql_warehouses": {
                    "lakercm_app_warehouse": {
                        "name": "lakercm_sql_warehouse_dev"
                    },  # absent
                    "lakercm_rt_warehouse": {  # already in state -> skip
                        "name": "lakercm_rt_warehouse_dev",
                        "id": "0000000003c990b0",
                    },
                },
            }
        }
        bound, calls = self._run_adopt(r, summary)
        self.assertEqual(
            sorted(bound),
            ["schemas.lakercm_schema", "sql_warehouses.lakercm_app_warehouse"],
        )
        # The bind commands carry the correct KEY and RESOURCE_ID.
        binds = {(c[4], c[5]) for c in calls}
        self.assertIn(("lakercm_schema", "cat.lakercm_dev"), binds)
        self.assertIn(("lakercm_app_warehouse", "wh-1"), binds)
        # The in-state rt warehouse was never bound.
        self.assertNotIn("lakercm_rt_warehouse", {c[4] for c in calls})

    def test_genuinely_new_resource_is_not_bound(self):
        r = self._runner(_fake_ws(uc_present=frozenset()))  # schema does not exist
        summary = {
            "resources": {"schemas": {"lakercm_schema": {"name": "lakercm_dev"}}}
        }
        bound, calls = self._run_adopt(r, summary)
        self.assertEqual(bound, [])
        self.assertEqual(calls, [])

    def test_non_allowlisted_types_are_never_bound(self):
        r = self._runner(_fake_ws())
        summary = {
            "resources": {
                # genie space + lakebase: deliberately excluded from adoption
                "genie_spaces": {"lakercm_genie_space": {"name": "LakeRCM"}},
                "postgres_synced_tables": {
                    "gold_sync": {"name": "gold_extraction_labels_sync"}
                },
            }
        }
        bound, calls = self._run_adopt(r, summary)
        self.assertEqual(bound, [])
        self.assertEqual(calls, [])

    def test_a_bind_failure_does_not_abort(self):
        r = self._runner(
            _fake_ws(
                uc_present={"cat.lakercm_dev"},
                warehouses=[("lakercm_sql_warehouse_dev", "wh-1")],
            )
        )
        summary = {
            "resources": {
                "schemas": {"lakercm_schema": {"name": "lakercm_dev"}},
                "sql_warehouses": {
                    "lakercm_app_warehouse": {"name": "lakercm_sql_warehouse_dev"}
                },
            }
        }

        def fake_run(cmd, **kw):
            # First bind (schema) fails; the pass must continue to the warehouse.
            if cmd[4] == "lakercm_schema":
                raise L.subprocess.CalledProcessError(1, cmd)
            return mock.Mock(returncode=0)

        with (
            mock.patch.object(L, "_bundle_summary", return_value=summary),
            mock.patch.object(L.subprocess, "run", side_effect=fake_run),
        ):
            bound = r.adopt_preexisting_resources()
        self.assertEqual(bound, ["sql_warehouses.lakercm_app_warehouse"])

    def test_dry_run_is_a_noop(self):
        r = self._runner(_fake_ws(uc_present={"cat.lakercm_dev"}))
        r.dry_run = True
        summary = {
            "resources": {"schemas": {"lakercm_schema": {"name": "lakercm_dev"}}}
        }
        with mock.patch.object(L, "_bundle_summary", return_value=summary) as s:
            self.assertEqual(r.adopt_preexisting_resources(), [])
        s.assert_not_called()

    def test_bundle_deploy_adopts_before_deploying(self):
        r = self._runner(_fake_ws(uc_present={"cat.lakercm_dev"}))
        r.dry_run = True  # bundle_deploy returns before the deploy subprocess
        with mock.patch.object(r, "adopt_preexisting_resources") as adopt:
            r.bundle_deploy()
        adopt.assert_called_once()


if __name__ == "__main__":
    unittest.main()
