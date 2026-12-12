"""The staging isolation preflight (scripts/staging_preflight.py).

G1 names, the long-lived branch and its endpoint, G2 endpoint + host, G3 the
change data feeds; and deploy_all running it first, on every staging run.

Run from the repo root:
    python3 -m unittest scripts.tests.test_staging_preflight
"""

from __future__ import annotations

import contextlib
import importlib.util
import io
import json
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
import traceback
import unittest
from pathlib import Path
from types import SimpleNamespace as NS
from unittest import mock

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "scripts"))

import deploy_all  # noqa: E402
import staging_preflight as SP  # noqa: E402
from databricks.sdk.errors import NotFound  # noqa: E402

PROJECT = "projects/lakercm"
BRANCH = f"{PROJECT}/branches/staging"
PRODUCTION = f"{PROJECT}/branches/production"
ENDPOINT = f"{BRANCH}/endpoints/primary"
STAGING_HOST = "ep-staging.database.example.com"
PROD_HOST = "ep-prod.database.example.com"
# A CD staging job's env: GitHub Actions, pinned to the staging Environment,
# with the run ids Actions always sets (deploy_all.staging_pg_appname_tag).
CD_STAGING_ENV = {
    "GITHUB_ACTIONS": "true",
    "LAKERCM_PINNED_TARGET": "staging",
    "GITHUB_RUN_ID": "45312248227",
    "GITHUB_RUN_ATTEMPT": "1",
}


def _resolved(**over) -> dict[str, str]:
    """A staging bundle summary's variables, as CD resolves them."""
    values = dict(SP.declared_vars())
    values.update(
        catalog="main_catalog",
        lakebase_endpoint_id="primary",
        lakebase_pg_host="PENDING",
        # .github/environments/staging.env sets it to the group's name.
        checkpoint_role_name=values["checkpoint_group_name"],
    )
    values.update(over)
    return values


def _branch(
    name=BRANCH, source=PRODUCTION, state="READY", default=False, snapshot=None
):
    """get_branch's answer; a slot's child of production reports the same."""
    return NS(
        name=name,
        status=NS(
            source_branch=source,
            source_snapshot=snapshot,
            default=default,
            current_state=NS(value=state),
        ),
    )


# Branches that can't show they are production's child: each is refused.
UNPROVEN_BRANCHES = {
    "another source": _branch(source="projects/lakercm/branches/other"),
    "no source": _branch(source=None),
    "empty source": _branch(source=""),
    "restored from a snapshot": _branch(
        source=None, snapshot="projects/lakercm/snapshots/s1"
    ),
    "a snapshot and production": _branch(snapshot="projects/lakercm/snapshots/s1"),
    "the default branch": _branch(default=True),
    "no status": NS(name=BRANCH, status=None),
    "no name": _branch(name=None),
    "another name": _branch(name=f"{PROJECT}/branches/staging2"),
}


def _endpoint(name=ENDPOINT, host=STAGING_HOST, state="ACTIVE"):
    return NS(name=name, status=NS(hosts=NS(host=host), current_state=NS(value=state)))


def _cdf(catalog="main_catalog", schema="lakercm_staging", name="cfg"):
    return NS(name=name, catalog=catalog, schema=schema, postgres_schema="public")


class FakePostgres:
    """The w.postgres calls the preflight makes, with what it was asked."""

    def __init__(
        self, *, branch=None, endpoint=None, cdf=None, databases=None, created=None
    ):
        self.branch = branch
        # What get_branch reports once create_branch has made the branch.
        self.created_branch = created if created is not None else _branch()
        self.endpoint = endpoint
        self.cdf = cdf if cdf is not None else {}
        self.databases = (
            databases
            if databases is not None
            else [f"{BRANCH}/databases/databricks-postgres"]
        )
        self.created = []

    def get_branch(self, name):
        if name == BRANCH and self.branch is not None:
            return self.branch
        raise NotFound("no branch")

    def create_branch(self, parent, branch, branch_id):
        self.created.append(("branch", parent, branch, branch_id))
        self.branch = self.created_branch
        # create's own answer carries no lineage; only get_branch's is checked.
        return NS(wait=lambda: NS(name=None, status=None))

    def get_endpoint(self, name):
        if self.endpoint is not None and name == self.endpoint.name:
            return self.endpoint
        raise NotFound("no endpoint")

    def create_endpoint(self, parent, endpoint, endpoint_id):
        self.created.append(("endpoint", parent, endpoint, endpoint_id))
        self.endpoint = _endpoint()
        return NS(wait=lambda: self.endpoint)

    def list_endpoints(self, parent):
        if parent == PRODUCTION:
            return iter([_endpoint(f"{PRODUCTION}/endpoints/primary", PROD_HOST)])
        return iter([self.endpoint] if self.endpoint else [])

    def list_databases(self, parent):
        assert parent == BRANCH, parent
        return iter([NS(name=d) for d in self.databases])

    def list_cdf_configs(self, parent):
        found = self.cdf.get(parent, NotFound("none"))
        if isinstance(found, Exception):
            raise found
        return iter(found)


def _w(**kw):
    return NS(postgres=FakePostgres(**kw))


class TestG1Names(unittest.TestCase):
    def test_the_declared_names_pass(self):
        SP.check_names(_resolved(), SP.declared_vars())

    def test_an_environment_override_of_any_name_is_refused(self):
        prod_like = {
            "app_name": "lakercm",
            "agent_app_name": "lakercm-agent",
            "lakercm_schema": "lakercm",
            "name_suffix": "",
            "vector_search_endpoint": "lakercm-policy-endpoint",
            "checkpoint_group_name": "lakercm-checkpoint-runtime",
            "lakebase_branch_id": "production",
            "medical_documents_pipeline_name": "lakercm-documents-pipeline",
        }
        for name, value in prod_like.items():
            with self.subTest(name=name):
                with self.assertRaises(SP.Refused) as ctx:
                    SP.check_names(_resolved(**{name: value}), SP.declared_vars())
                self.assertIn(name, str(ctx.exception))

    def test_production_branch_ids_and_other_endpoints_are_refused(self):
        declared = dict(SP.declared_vars(), lakebase_branch_id="prod")
        with self.assertRaises(SP.Refused):
            SP.check_names(_resolved(lakebase_branch_id="prod"), declared)
        with self.assertRaises(SP.Refused):
            SP.check_names(_resolved(lakebase_endpoint_id="other"), SP.declared_vars())

    def test_nothing_declared_is_refused(self):
        with self.assertRaises(SP.Refused):
            SP.check_names(_resolved(), {})

    def test_the_checkpoint_role_must_be_stagings_group(self):
        # The pre-pass sets it from the group, but not on --skip-workspace-pre.
        for role in ("lakercm-checkpoint-runtime", "", None):
            resolved = _resolved(checkpoint_role_name=role)
            if role is None:
                del resolved["checkpoint_role_name"]
            with self.subTest(role=role), self.assertRaises(SP.Refused) as ctx:
                SP.check_names(resolved, SP.declared_vars())
            self.assertIn("checkpoint_role_name", str(ctx.exception))


class TestG2EndpointAndHost(unittest.TestCase):
    def test_the_endpoint_must_be_stagings_primary(self):
        SP.check_endpoint(ENDPOINT, "lakercm")
        for name in (
            f"{PRODUCTION}/endpoints/primary",
            f"{BRANCH}/endpoints/other",
            "projects/lakercm-dev/branches/staging/endpoints/primary",
        ):
            with self.subTest(name=name), self.assertRaises(SP.Refused):
                SP.check_endpoint(name, "lakercm")

    def test_pending_or_stale_hosts_become_stagings(self):
        for configured in ("PENDING", "", "ep-old.example.com", STAGING_HOST.upper()):
            with self.subTest(configured=configured):
                self.assertEqual(
                    SP.verified_host(configured, STAGING_HOST, {PROD_HOST}),
                    STAGING_HOST,
                )

    def test_a_production_host_is_refused_not_replaced(self):
        for configured in (PROD_HOST, PROD_HOST.upper() + "."):
            with self.subTest(configured=configured), self.assertRaises(SP.Refused):
                SP.verified_host(configured, STAGING_HOST, {PROD_HOST})

    def test_staging_reporting_productions_host_or_none_is_refused(self):
        with self.assertRaises(SP.Refused):
            SP.verified_host("PENDING", PROD_HOST, {PROD_HOST})
        with self.assertRaises(SP.Refused):
            SP.verified_host("PENDING", "", {PROD_HOST})


class TestG3Feeds(unittest.TestCase):
    def test_only_feeds_into_the_staging_schema_pass(self):
        SP.check_cdf_configs([], "main_catalog", "lakercm_staging")
        SP.check_cdf_configs([_cdf()], "main_catalog", "lakercm_staging")

    def test_a_feed_into_any_other_schema_or_catalog_is_refused(self):
        for config in (_cdf(schema="lakercm"), _cdf(catalog="other")):
            with self.subTest(config=config), self.assertRaises(SP.Refused):
                SP.check_cdf_configs(
                    [_cdf(), config], "main_catalog", "lakercm_staging"
                )

    def test_every_database_is_read_and_an_empty_one_is_not_an_error(self):
        dbs = [f"{BRANCH}/databases/a", f"{BRANCH}/databases/b"]
        w = _w(
            branch=_branch(),
            databases=dbs,
            cdf={dbs[0]: NotFound("none"), dbs[1]: [_cdf(schema="lakercm")]},
        )
        configs = SP.Lakebase(w, "lakercm").cdf_configs()
        self.assertEqual([c.schema for c in configs], ["lakercm"])

    def test_an_error_reading_the_feeds_refuses(self):
        db = f"{BRANCH}/databases/databricks-postgres"
        w = _w(branch=_branch(), cdf={db: PermissionError("denied")})
        with self.assertRaises(PermissionError):
            SP.Lakebase(w, "lakercm").cdf_configs()
        with self.assertRaises(SP.Refused):
            SP.Lakebase(_w(branch=_branch(), databases=[]), "lakercm").cdf_configs()


class TestTheBranch(unittest.TestCase):
    def test_a_missing_branch_is_created_from_production_with_no_expiry(self):
        w = _w()
        SP.Lakebase(w, "lakercm").ensure_branch()
        ((kind, parent, branch, branch_id),) = w.postgres.created
        self.assertEqual((kind, parent, branch_id), ("branch", PROJECT, "staging"))
        self.assertEqual(branch.spec.source_branch, PRODUCTION)
        self.assertIs(branch.spec.no_expiry, True)
        self.assertIsNone(branch.spec.ttl)

    def test_an_existing_branch_is_reused_and_checked(self):
        w = _w(branch=_branch())
        SP.Lakebase(w, "lakercm").ensure_branch()
        self.assertEqual(w.postgres.created, [])
        for case, bad in UNPROVEN_BRANCHES.items():
            with self.subTest(case=case), self.assertRaises(SP.Refused):
                SP.Lakebase(_w(branch=bad), "lakercm").ensure_branch()

    def test_a_new_branch_is_checked_on_get_branchs_answer(self):
        # create's answer has no lineage; get_branch's, once READY, is checked.
        w = _w()
        lb = SP.Lakebase(w, "lakercm")
        lb.ensure_branch()
        self.assertEqual(lb.wait_branch_ready().status.source_branch, PRODUCTION)
        for case, bad in UNPROVEN_BRANCHES.items():
            if case == "no status":
                continue  # never READY, so the wait times out instead
            w = _w(created=bad)
            lb = SP.Lakebase(w, "lakercm")
            lb.ensure_branch()
            with self.subTest(case=case), self.assertRaises(SP.Refused):
                lb.wait_branch_ready()

    def test_the_endpoint_is_created_like_prods_with_a_short_suspend(self):
        w = _w(branch=_branch())
        name = SP.Lakebase(w, "lakercm").ensure_endpoint()
        self.assertEqual(name, ENDPOINT)
        ((kind, parent, endpoint, endpoint_id),) = w.postgres.created
        self.assertEqual((kind, parent, endpoint_id), ("endpoint", BRANCH, "primary"))
        self.assertEqual(endpoint.spec.autoscaling_limit_min_cu, 1.0)
        self.assertEqual(endpoint.spec.autoscaling_limit_max_cu, 1.0)
        self.assertEqual(endpoint.spec.suspend_timeout_duration.seconds, 300)

    def test_a_dry_run_creates_nothing(self):
        w = _w()
        with mock.patch.dict(os.environ, {"BUNDLE_VAR_lakebase_pg_host": "PENDING"}):
            self.assertIsNone(SP.run(_resolved(), w=w, dry_run=True))
            self.assertEqual(os.environ["BUNDLE_VAR_lakebase_pg_host"], "PENDING")
        self.assertEqual(w.postgres.created, [])


class TestRun(unittest.TestCase):
    def _run(self, w, **over):
        with mock.patch.dict(os.environ, {"BUNDLE_VAR_lakebase_pg_host": "PENDING"}):
            try:
                return SP.run(_resolved(**over), w=w), dict(os.environ)
            except SP.Refused:
                return None, dict(os.environ)

    def test_a_new_environment_gets_its_branch_endpoint_and_host(self):
        w = _w()
        host, env = self._run(w)
        self.assertEqual(host, STAGING_HOST)
        self.assertEqual(env["BUNDLE_VAR_lakebase_pg_host"], STAGING_HOST)
        self.assertEqual([c[0] for c in w.postgres.created], ["branch", "endpoint"])

    def test_a_reused_branch_is_checked_every_time(self):
        db = f"{BRANCH}/databases/databricks-postgres"
        w = _w(branch=_branch(), endpoint=_endpoint(), cdf={db: [_cdf()]})
        host, _ = self._run(w)
        self.assertEqual(host, STAGING_HOST)
        self.assertEqual(w.postgres.created, [])

    def test_unproven_lineage_stops_the_run_before_any_endpoint_or_host(self):
        for case in ("no source", "restored from a snapshot", "another source"):
            bad = UNPROVEN_BRANCHES[case]
            for w in (_w(branch=bad, endpoint=_endpoint()), _w(created=bad)):
                with self.subTest(case=case, new=w.postgres.branch is None):
                    host, env = self._run(w)
                    self.assertIsNone(host)
                    self.assertEqual(env["BUNDLE_VAR_lakebase_pg_host"], "PENDING")
                    self.assertNotIn("endpoint", [c[0] for c in w.postgres.created])

    def test_another_checkpoint_role_stops_it_before_any_lakebase_call(self):
        w = mock.Mock()
        host, _ = self._run(w, checkpoint_role_name="lakercm-checkpoint-runtime")
        self.assertIsNone(host)
        self.assertEqual(w.postgres.mock_calls, [])

    def test_an_inherited_prod_feed_stops_the_run_and_sets_no_host(self):
        db = f"{BRANCH}/databases/databricks-postgres"
        w = _w(
            branch=_branch(),
            endpoint=_endpoint(),
            cdf={db: [_cdf("main_catalog", "lakercm")]},
        )
        host, env = self._run(w)
        self.assertIsNone(host)
        self.assertEqual(env["BUNDLE_VAR_lakebase_pg_host"], "PENDING")

    def test_a_prod_host_in_the_environment_stops_the_run(self):
        w = _w(branch=_branch(), endpoint=_endpoint())
        host, env = self._run(w, lakebase_pg_host=PROD_HOST)
        self.assertIsNone(host)
        self.assertEqual(env["BUNDLE_VAR_lakebase_pg_host"], "PENDING")

    def test_a_wrong_name_stops_it_before_any_lakebase_call(self):
        w = mock.Mock()
        host, _ = self._run(w, app_name="lakercm")
        self.assertIsNone(host)
        w.assert_not_called()
        self.assertEqual(w.postgres.mock_calls, [])


class TestDeployAllRunsItFirst(unittest.TestCase):
    """Nothing in deploy_all runs before the preflight on a staging run."""

    def _main(self, argv):
        calls = []

        def record(name, result=None):
            def f(*a, **k):
                calls.append(name)
                return result

            return f

        # CD's env: the job's Environment pins the target (deploy.yml).
        env = {**CD_STAGING_ENV, deploy_all.PINNED_TARGET_ENV: argv[1]}
        with (
            mock.patch.object(sys, "argv", ["deploy_all.py", *argv]),
            mock.patch.dict(os.environ, env),
            mock.patch.object(deploy_all, "preflight", side_effect=record("preflight")),
            mock.patch.object(
                deploy_all, "gate_for", side_effect=record("gate", deploy_all.Gate())
            ),
            mock.patch.object(
                deploy_all,
                "load_config",
                side_effect=record("load_config", mock.Mock()),
            ),
            mock.patch.object(
                deploy_all, "Runner", side_effect=record("Runner", mock.Mock())
            ),
            mock.patch.object(
                deploy_all, "bind_phase", side_effect=record("bind_phase", [])
            ),
            mock.patch.object(
                deploy_all, "deploy_bundle", side_effect=record("deploy_bundle", True)
            ),
            mock.patch.object(deploy_all, "_assert_cli_supports"),
            mock.patch.object(deploy_all, "apply_bundle_state_isolation"),
        ):
            code = deploy_all.main()
        return code, calls

    def test_first_on_every_kind_of_staging_run(self):
        for extra in ([], ["--full"], ["--stop-apps"]):
            with self.subTest(extra=extra):
                code, calls = self._main(["--target", "staging", *extra])
                self.assertEqual(code, 0)
                self.assertEqual(calls[0], "preflight")
                self.assertEqual(calls.count("preflight"), 1)
                if "--stop-apps" not in extra:
                    # The bind phase: once, before the first bundle deploy.
                    self.assertEqual(calls.count("bind_phase"), 1)
                    self.assertLess(
                        calls.index("bind_phase"), calls.index("deploy_bundle")
                    )

    def test_a_partial_staging_deploy_is_refused_before_anything(self):
        # Every staging deploy rolls the reviewer, whose boot re-grants the
        # agent's reads, and hands production's copied roles over first. These
        # would skip one or the other, so staging refuses them outright.
        for extra in (
            ["--only", "apps"],
            ["--from", "jobs"],
            ["--changed-since", "HEAD~1"],
            ["--skip-app-roll"],
            ["--skip-workspace-pre"],
            ["--skip-lakebase-roles"],
        ):
            with self.subTest(extra=extra):
                with self.assertRaises(SystemExit) as ctx:
                    self._main(["--target", "staging", *extra])
                message = str(ctx.exception.code)
                self.assertIn("REFUSED (staging)", message)
                self.assertIn(extra[0], message)

    def test_every_partial_flag_is_one_deploy_all_accepts(self):
        source = (Path(deploy_all.__file__)).read_text()
        for dest, flag in deploy_all.STAGING_PARTIAL_FLAGS.items():
            self.assertIn(f'"{flag}"', source, dest)

    def test_dev_and_prod_keep_their_partial_deploys(self):
        for target in ("dev", "prod"):
            with self.subTest(target=target):
                code, _ = self._main(["--target", target, "--only", "apps"])
                self.assertEqual(code, 0)

    def test_stop_apps_checks_only_the_names(self):
        with (
            mock.patch.object(
                sys, "argv", ["deploy_all.py", "--target", "staging", "--stop-apps"]
            ),
            mock.patch.dict(os.environ, CD_STAGING_ENV),
            mock.patch.object(deploy_all, "_bundle_summary", return_value={}),
            mock.patch.object(deploy_all, "_vars", return_value=_resolved()),
            mock.patch.object(deploy_all.staging_preflight, "run") as run,
            mock.patch.object(deploy_all, "stop_apps", return_value=0) as stop,
            mock.patch.object(deploy_all, "apply_bundle_state_isolation"),
        ):
            self.assertEqual(deploy_all.main(), 0)
        run.assert_not_called()
        stop.assert_called_once()

    def test_a_refusal_exits_before_anything_else(self):
        with (
            mock.patch.object(sys, "argv", ["deploy_all.py", "--target", "staging"]),
            mock.patch.dict(os.environ, CD_STAGING_ENV),
            mock.patch.object(
                deploy_all, "preflight", side_effect=SP.Refused("app_name is prod's")
            ),
            mock.patch.object(deploy_all, "gate_for") as gate,
            mock.patch.object(deploy_all, "deploy_bundle") as deploy,
            mock.patch.object(deploy_all, "stop_apps") as stop,
        ):
            with self.assertRaises(SystemExit) as ctx:
                deploy_all.main()
        self.assertIn("REFUSED (staging): app_name is prod's", str(ctx.exception.code))
        gate.assert_not_called()
        deploy.assert_not_called()
        stop.assert_not_called()

    def test_skip_workspace_pre_with_another_checkpoint_role_is_refused(self):
        # The partial path: --skip-workspace-pre skips ensure_checkpoint_group,
        # which would otherwise set checkpoint_role_name from staging's group.
        # Staging refuses the flag itself, before G1 would catch it.
        resolved = _resolved(checkpoint_role_name="lakercm-checkpoint-runtime")
        argv = ["deploy_all.py", "--target", "staging", "--skip-workspace-pre"]
        with (
            mock.patch.object(sys, "argv", argv),
            mock.patch.dict(os.environ, CD_STAGING_ENV),
            mock.patch.object(deploy_all, "_bundle_summary", return_value={}),
            mock.patch.object(deploy_all, "_vars", return_value=resolved),
            mock.patch.object(deploy_all, "apply_bundle_state_isolation"),
            mock.patch("databricks.sdk.WorkspaceClient") as client,
            mock.patch.object(deploy_all, "gate_for") as gate,
            mock.patch.object(deploy_all, "load_config") as load_config,
            mock.patch.object(deploy_all, "Runner") as runner,
            mock.patch.object(deploy_all, "deploy_bundle") as deploy,
        ):
            with self.assertRaises(SystemExit) as ctx:
                deploy_all.main()
        message = str(ctx.exception.code)
        self.assertIn("REFUSED (staging)", message)
        self.assertIn("--skip-workspace-pre", message)
        for called in (client, gate, load_config, runner, deploy):
            called.assert_not_called()

    def test_dev_and_prod_never_run_it(self):
        for target in ("dev", "prod"):
            with self.subTest(target=target):
                _, calls = self._main(["--target", target, "--skip-workspace-pre"])
                self.assertNotIn("preflight", calls)


# ── A reused branch Lakebase archived ─────────────────────────

DEPLOYER = "deployer-sp"
ARCHIVED_SINCE = "2026-12-08T02:32:04Z"
TOKEN = "fake-oauth-token-0123456789abcdef"


class FakeClock:
    """time.monotonic and time.sleep: each sleep moves the clock."""

    def __init__(self):
        self._now = 1000.0
        self.sleeps = []
        # While a bounded call runs (the fake SP._within): its deadline, the
        # function naming its step, and the step it was on when time passed
        # the deadline, the moment the real watchdog would give up on it.
        self.watch = None

    @property
    def now(self):
        return self._now

    @now.setter
    def now(self, value):
        watch = self.watch
        if watch is not None and watch["said"] is None and value > watch["deadline"]:
            watch["said"] = watch["name"]()
        self._now = value

    def monotonic(self):
        return self.now

    def sleep(self, seconds):
        self.sleeps.append(seconds)
        self.now += seconds
        # A wait that never ends (a deadline that keeps moving) fails, not hangs.
        if sum(self.sleeps) > 10 * SP.WAIT_S:
            raise AssertionError(f"still waiting after {sum(self.sleeps):.0f}s")


class OperationalError(Exception):
    """Stands in for psycopg.OperationalError: only its name and text are read."""


def _with_state(state, pending=None, **times):
    """A reused staging branch (production's child) in `state`."""
    branch = _branch(state=state)
    branch.status.pending_state = NS(value=pending) if pending else None
    branch.status.state_change_time = times.get("since", ARCHIVED_SINCE)
    branch.status.delete_time = times.get("deleted")
    branch.status.purge_time = times.get("purge")
    return branch


def _idle_endpoint(host=STAGING_HOST, disabled=False):
    ep = _endpoint(host=host, state="IDLE")
    ep.status.disabled = disabled
    return ep


AUTH_ERROR = OperationalError(
    f'connection failed: password={TOKEN} FATAL: password authentication failed for user "{DEPLOYER}"'
)
UNREACHABLE = OperationalError(
    f'connection to server at "{STAGING_HOST}", port 5432 failed: timeout expired'
)


def _child_program(job: str, out: io.StringIO) -> None:
    """SP._ACCESS_CHILD's own program, run in this process on `job`."""
    child = {"__name__": "staging_preflight_access_child"}
    exec(compile(SP._ACCESS_CHILD, "<access child>", "exec"), child)
    child["main"](io.StringIO(job), out)


def _child_here(job: str, bound: float):
    """SP._run_child without the process: the child's program, under
    SP._within's bound (the fake clock's, where a test patches it), so this
    process's fakes (psycopg in sys.modules, the clock) reach it. What it
    wrote is read as the real child's is. TestTheAccessChild runs the real
    process: the spawn, the kill and the reap."""
    out = io.StringIO()
    SP._within(
        bound,
        lambda: SP._child_step(out.getvalue().encode()),
        _child_program,
        job,
        out,
    )
    return out.getvalue().encode(), b"", 0


class TestAnArchivedBranch(unittest.TestCase):
    """The reused staging branch was ARCHIVED, and the READY
    wait polled get_branch for 600 s. Polling never unarchives; an access
    does, and one try may not be enough. Every case here ends
    inside WAKE_CAP_S, or at once."""

    def setUp(self):
        self.clock = FakeClock()
        self.connects = []  # (clock at the start, psycopg.connect's kwargs)
        self.queries = []
        self.creds = []
        self.outcomes = []  # per try: an exception to raise, or None = ok
        self.after = {}  # try n -> get_branch's answers from that try on
        self.connect_cost = 0.0  # seconds each connect takes
        self.log = ""
        for target, fake in (
            ("monotonic", self.clock.monotonic),
            ("sleep", self.clock.sleep),
        ):
            patcher = mock.patch.object(SP.time, target, side_effect=fake)
            patcher.start()
            self.addCleanup(patcher.stop)
        patcher = mock.patch.dict(sys.modules, {"psycopg": NS(connect=self._connect)})
        patcher.start()
        self.addCleanup(patcher.stop)
        patcher = mock.patch.object(SP, "_within", self._within)
        patcher.start()
        self.addCleanup(patcher.stop)
        # Each try's access runs the child's program here, on the fake clock.
        patcher = mock.patch.object(SP, "_run_child", _child_here)
        patcher.start()
        self.addCleanup(patcher.stop)

    def _within(self, seconds, what, fn, *args, **kwargs):
        """SP._within on the fake clock. A call moves the clock by as long as
        it takes; one that takes longer than its bound is cut off there, where
        the real watchdog stops waiting for it (TestTheWatchdog runs that one
        on the real clock)."""

        def name():
            return what() if callable(what) else what

        if seconds <= 0:
            raise SP.WakeTimeout(name(), 0)
        begun = self.clock.now
        watch = {"deadline": begun + seconds, "name": name, "said": None}
        self.clock.watch = watch
        try:
            answer, error = fn(*args, **kwargs), None
        except Exception as e:  # noqa: BLE001 — the real one hands it back too
            answer, error = None, e
        finally:
            self.clock.watch = None
        if watch["said"] is not None:
            self.clock.now = begun + seconds
            raise SP.WakeTimeout(watch["said"], seconds)
        if error is not None:
            raise error
        return answer

    def _stall(self, seconds, answer=None):
        """A call that takes `seconds` on the fake clock, then gives `answer`
        (called with the call's arguments, if it's a function)."""

        def call(*args, **kwargs):
            self.clock.now += seconds
            return answer(*args, **kwargs) if callable(answer) else answer

        return call

    def _assert_no_credential(self, error):
        raised = "".join(traceback.format_exception(error))
        for text in (self.log, str(error), raised):
            self.assertNotIn(TOKEN, text)

    def _connect(self, **kwargs):
        self.connects.append((self.clock.now, kwargs))
        self.clock.now += self.connect_cost
        n = len(self.connects)
        if n in self.after:
            script = list(self.after[n])
            self.w.postgres.get_branch = lambda name: (
                script.pop(0) if len(script) > 1 else script[0]
            )
        if n <= len(self.outcomes) and self.outcomes[n - 1] is not None:
            raise self.outcomes[n - 1]
        queries = self.queries

        class Conn:
            def __enter__(self):
                return self

            def __exit__(self, *exc):
                return False

            def execute(self, query):
                queries.append(query)
                return NS(fetchone=lambda: (1,))

        return Conn()

    def _w(self, branch, endpoint=None, **kw):
        w = _w(branch=branch, endpoint=endpoint, **kw)
        w.current_user = NS(me=lambda: NS(user_name=DEPLOYER))

        def credential(endpoint):
            self.creds.append(endpoint)
            return NS(token=TOKEN)

        w.postgres.generate_database_credential = credential
        self.w = w
        return w

    def _wait(self, w, *, dry_run=False):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            try:
                return SP.Lakebase(w, "lakercm", dry_run=dry_run).wait_branch_ready()
            finally:
                self.log = out.getvalue()

    def _tries(self):
        return [line for line in self.log.splitlines() if "staging wake try" in line]

    def _archived(self, **kw):
        return self._w(_with_state("ARCHIVED"), _idle_endpoint(), **kw)

    def test_the_first_try_wakes_it_then_it_is_ready(self):
        self.after = {1: [_with_state("ARCHIVED", pending="READY"), _branch()]}
        w = self._archived()
        self.assertEqual(self._wait(w).status.current_state.value, "READY")
        ((_, kwargs),) = self.connects
        self.assertEqual(
            (kwargs["host"], kwargs["user"], kwargs["sslmode"]),
            (STAGING_HOST, DEPLOYER, "require"),
        )
        self.assertEqual(kwargs["connect_timeout"], 120)
        self.assertEqual(self.queries, ["SELECT 1"])
        self.assertEqual(self.creds, [ENDPOINT])
        self.assertIn(
            f"{BRANCH} is ARCHIVED (since {ARCHIVED_SINCE}): waking it with up to 3 "
            f"connections to {STAGING_HOST} as {DEPLOYER} (SELECT 1), within 480s",
            self.log,
        )
        self.assertEqual(
            self._tries(),
            [
                "[staging preflight] staging wake try 1 of 3: connect ok, "
                "branch ARCHIVED/READY, endpoint IDLE"
            ],
        )
        self.assertIn(f"{BRANCH} is READY", self.log)
        self.assertEqual(w.postgres.created, [])

    def test_the_lineage_is_still_checked_once_it_is_ready(self):
        self.after = {1: [UNPROVEN_BRANCHES["another source"]]}
        with self.assertRaises(SP.Refused):
            self._wait(self._archived())
        self.assertEqual(len(self.connects), 1)

    def test_two_failed_tries_then_ok_and_ready(self):
        # Three tries, three lines, and READY on the third.
        self.outcomes = [UNREACHABLE, AUTH_ERROR, None]
        self.after = {3: [_branch()]}
        self.assertEqual(
            self._wait(self._archived()).status.current_state.value, "READY"
        )
        self.assertEqual(len(self.connects), 3)
        first, second, third = self._tries()
        self.assertIn("try 1 of 3: connect OperationalError: connection to", first)
        self.assertIn("timeout expired, branch ARCHIVED/none, endpoint IDLE", first)
        self.assertIn("try 2 of 3: connect OperationalError: connection failed", second)
        self.assertIn("password authentication failed", second)
        self.assertIn("try 3 of 3: connect ok, branch READY/none, endpoint IDLE", third)
        # Each try settled WAKE_SETTLE_S before the next one started.
        starts = [start for start, _ in self.connects]
        self.assertEqual(
            [b - a for a, b in zip(starts, starts[1:])], [SP.WAKE_SETTLE_S] * 2
        )

    def test_a_pending_state_after_a_try_keeps_it_polling(self):
        # The unarchive outlasts the settle window, but it's moving.
        unarchiving = [_with_state("ARCHIVED", pending="READY")] * 12
        self.after = {1: unarchiving + [_branch()]}
        self.assertEqual(
            self._wait(self._archived()).status.current_state.value, "READY"
        )
        self.assertEqual(len(self.connects), 1)
        self.assertGreater(sum(self.clock.sleeps), SP.WAKE_SETTLE_S)
        self.assertLessEqual(sum(self.clock.sleeps), SP.WAKE_CAP_S)

    def test_a_pending_state_to_the_cap_still_ends_on_fresh_reads(self):
        # The polls stop one POLL_S short of the cap, so the raise has time
        # for its reads: the states it names are fresh, not the last ones.
        self.after = {1: [_with_state("ARCHIVED", pending="READY")]}
        start = self.clock.now
        with self.assertRaises(SP.BranchUnusable) as ctx:
            self._wait(self._archived())
        self.assertLessEqual(self.clock.now - start, SP.WAKE_CAP_S)
        self.assertGreater(self.clock.now - start, SP.WAKE_CAP_S - 2 * SP.POLL_S)
        self.assertEqual(len(self.connects), 1)
        message = str(ctx.exception)
        self.assertIn("Branch ARCHIVED/READY since", message)
        self.assertNotIn("didn't fit", message)

    def test_three_failed_tries_raise_naming_the_final_states(self):
        # Inside the cap on the clock, and every state named.
        self.outcomes = [UNREACHABLE, UNREACHABLE, AUTH_ERROR]
        start = self.clock.now
        with self.assertRaises(SP.BranchUnusable) as ctx:
            self._wait(self._archived())
        self.assertLessEqual(self.clock.now - start, SP.WAKE_CAP_S)
        self.assertEqual(len(self.connects), 3)
        self.assertEqual(len(self._tries()), 3)
        message = str(ctx.exception)
        for part in (
            f"{BRANCH} isn't READY after the wake: 3 connect tries",
            f"Branch ARCHIVED/none since {ARCHIVED_SINCE}",
            "endpoint IDLE",
            "last connect error OperationalError: connection failed",
            "password authentication failed",
            "open the staging branch's tables in the Lakebase UI",
            "rerun the failed jobs",
        ):
            self.assertIn(part, message)
        self.assertNotIn(f"{SP.WAIT_S}s", message)

    def test_one_that_stays_archived_after_good_tries_raises_inside_the_cap(self):
        start = self.clock.now
        with self.assertRaises(SP.BranchUnusable) as ctx:
            self._wait(self._archived())
        self.assertEqual(len(self.connects), 3)
        self.assertLessEqual(self.clock.now - start, SP.WAKE_CAP_S)
        self.assertIn("last connect error none", str(ctx.exception))

    def test_slow_tries_stop_where_the_cap_leaves_no_room(self):
        # Each try times out after the full connect_timeout: the third would
        # start with less than WAKE_MIN_LEFT_S left, so it doesn't start.
        self.connect_cost = SP.WAKE_CONNECT_TIMEOUT_S
        self.outcomes = [UNREACHABLE] * 3
        start = self.clock.now
        with self.assertRaises(SP.BranchUnusable) as ctx:
            self._wait(self._archived())
        self.assertEqual(len(self.connects), 2)
        self.assertIn("2 connect tries", str(ctx.exception))
        for begun, _ in self.connects:
            self.assertGreaterEqual(start + SP.WAKE_CAP_S - begun, SP.WAKE_MIN_LEFT_S)
        self.assertLessEqual(self.clock.now - start, SP.WAKE_CAP_S)

    def test_the_credential_never_reaches_the_log_or_the_error(self):
        # The errors echo the credential; nothing printed or
        # raised does, and the auth vs reachability text still shows.
        self.outcomes = [
            AUTH_ERROR,
            OperationalError(f"server closed the connection; password='{TOKEN}'"),
            RuntimeError(f"something with {TOKEN} in it"),
        ]
        with self.assertRaises(SP.BranchUnusable) as ctx:
            self._wait(self._archived())
        raised = "".join(traceback.format_exception(ctx.exception))
        for text in (self.log, str(ctx.exception), raised):
            self.assertNotIn(TOKEN, text)
        self.assertIn("password authentication failed", self.log)
        self.assertIn("RuntimeError: something with <credential> in it", self.log)
        self.assertEqual(len(self._tries()), 3)

    def test_a_failed_credential_call_is_a_failed_try(self):
        w = self._archived()
        calls = []

        def denied(endpoint):
            calls.append(endpoint)
            raise PermissionError("no CAN_CONNECT on the endpoint")

        w.postgres.generate_database_credential = denied
        with self.assertRaises(SP.BranchUnusable) as ctx:
            self._wait(w)
        self.assertEqual(len(calls), 3)
        self.assertEqual(self.connects, [])
        self.assertIn("connect PermissionError: no CAN_CONNECT", self._tries()[0])
        self.assertIn("last connect error PermissionError", str(ctx.exception))

    def test_an_endpoint_a_connection_cant_wake_fails_at_once(self):
        cases = {
            "no endpoint": (None, "has no endpoint"),
            "disabled": (_idle_endpoint(disabled=True), "update-endpoint"),
            "no host": (_idle_endpoint(host=""), "has no host"),
        }
        for case, (endpoint, says) in cases.items():
            self.clock.sleeps.clear()
            with self.subTest(case=case):
                w = self._w(_with_state("ARCHIVED"), endpoint)
                with self.assertRaises(SP.BranchUnusable) as ctx:
                    self._wait(w)
                self.assertIn(f"{BRANCH} is ARCHIVED", str(ctx.exception))
                self.assertIn(says, str(ctx.exception))
                self.assertIn("Operator", str(ctx.exception))
                self.assertEqual(self.clock.sleeps, [])
                self.assertEqual(w.postgres.created, [])
        self.assertEqual((self.connects, self.creds), ([], []))

    def test_productions_host_is_refused_before_anything_connects(self):
        w = self._w(_with_state("ARCHIVED"), _idle_endpoint(host=PROD_HOST.upper()))
        with self.assertRaises(SP.Refused):
            self._wait(w)
        self.assertEqual((self.connects, self.creds), ([], []))

    def test_a_deleted_branch_fails_at_once(self):
        w = self._w(
            _with_state(
                "DELETED", deleted="2026-12-09T00:00:00Z", purge="2026-12-16T00:00:00Z"
            ),
            _idle_endpoint(),
        )
        with self.assertRaises(SP.BranchUnusable) as ctx:
            self._wait(w)
        message = str(ctx.exception)
        self.assertIn("DELETED", message)
        self.assertIn(f"undelete-branch {BRANCH}", message)
        self.assertIn("2026-12-16T00:00:00Z", message)
        self.assertEqual(self.clock.sleeps, [])
        self.assertEqual(self.connects, [])

    def test_a_branch_deleted_during_the_wake_raises(self):
        self.after = {1: [_with_state("DELETED")]}
        with self.assertRaises(SP.BranchUnusable) as ctx:
            self._wait(self._archived())
        self.assertIn("is DELETED", str(ctx.exception))
        self.assertEqual(len(self.connects), 1)

    def test_one_already_unarchiving_is_polled_not_woken(self):
        script = [_with_state("ARCHIVED", pending="READY")] * 3 + [_branch()]
        w = self._w(_with_state("ARCHIVED", pending="READY"), _idle_endpoint())
        w.postgres.get_branch = lambda name: script.pop(0)
        self.assertEqual(self._wait(w).status.current_state.value, "READY")
        self.assertEqual(self.connects, [])

    def test_states_that_end_by_themselves_keep_the_long_wait(self):
        for state in ("INIT", "IMPORTING", "RESETTING", ""):
            self.clock.sleeps.clear()
            with self.subTest(state=state):
                w = self._w(_with_state(state), _idle_endpoint())
                with self.assertRaises(RuntimeError) as ctx:
                    self._wait(w)
                self.assertNotIsInstance(ctx.exception, SP.BranchUnusable)
                self.assertIn(f"after {SP.WAIT_S}s", str(ctx.exception))
        self.assertEqual(self.connects, [])

    def test_a_dry_run_never_connects(self):
        w = self._archived()
        self.assertIsNone(self._wait(w, dry_run=True))
        self.assertIn("Dry run: not connecting", self.log)
        out = io.StringIO()
        with (
            mock.patch.dict(os.environ, {"BUNDLE_VAR_lakebase_pg_host": "PENDING"}),
            contextlib.redirect_stdout(out),
        ):
            self.assertIsNone(SP.run(_resolved(), w=w, dry_run=True))
            self.assertEqual(os.environ["BUNDLE_VAR_lakebase_pg_host"], "PENDING")
        self.assertEqual((self.connects, self.creds), ([], []))
        self.assertEqual(w.postgres.created, [])

    def test_the_whole_preflight_wakes_it_then_runs_g2_and_g3(self):
        self.after = {1: [_branch()]}
        db = f"{BRANCH}/databases/databricks-postgres"
        w = self._archived(cdf={db: [_cdf()]})
        out = io.StringIO()
        with (
            mock.patch.dict(os.environ, {"BUNDLE_VAR_lakebase_pg_host": "PENDING"}),
            contextlib.redirect_stdout(out),
        ):
            self.assertEqual(SP.run(_resolved(), w=w), STAGING_HOST)
            self.assertEqual(os.environ["BUNDLE_VAR_lakebase_pg_host"], STAGING_HOST)
        self.assertEqual(len(self.connects), 1)
        self.assertEqual(w.postgres.created, [])
        self.assertIn("G3: 1 change data feed config(s)", out.getvalue())
        self.assertNotIn(TOKEN, out.getvalue())

    # ── The cap bounds every call, and the
    # lineage is checked on the answer the wake rests on. Each of these failed
    # before those fixes.

    def test_slow_credentials_and_connects_end_inside_the_cap(self):
        # Before the fix, 2 x 120 s connects plus a 190 s
        # credential call (inside the SDK's 300 s retry window) took 490 s.
        w = self._archived()
        credential = w.postgres.generate_database_credential
        calls = []

        def slow_credential(endpoint):
            calls.append(endpoint)
            self.clock.now += 0 if len(calls) == 1 else 190
            return credential(endpoint)

        w.postgres.generate_database_credential = slow_credential
        self.connect_cost = 120  # each overruns its connect_timeout, too
        self.outcomes = [UNREACHABLE] * 3
        start = self.clock.now
        with self.assertRaises(SP.BranchUnusable) as ctx:
            self._wait(w)
        self.assertLessEqual(self.clock.now - start, SP.WAKE_CAP_S)
        self.assertEqual(len(self.connects), 2)
        # The second connect started with 110 s left: connect_timeout =
        # min(120, left), and the watchdog cut it off there.
        self.assertEqual(
            [kwargs["connect_timeout"] for _, kwargs in self.connects], [120, 110]
        )
        message = str(ctx.exception)
        self.assertIn("2 connect tries in 480s (cap 480s)", message)
        self.assertIn(
            "last connect error WakeTimeout: the connect didn't answer within 110s",
            message,
        )
        # No time was left for fresh reads: the last ones, and when.
        self.assertIn(
            f"Branch ARCHIVED/none since {ARCHIVED_SINCE} (last read 180s into the "
            "wake: a fresh read didn't fit in the cap), endpoint IDLE (last read "
            "120s into the wake",
            message,
        )
        self._assert_no_credential(ctx.exception)

    def test_a_select_1_that_stalls_ends_inside_the_cap(self):
        # connect_timeout doesn't bound the query. Before the fix, a SELECT 1
        # stalled for 481 s took 481 s. A try's whole access is bound by
        # min(120, left), so a stalled query ends at 120 s, and the next try
        # still fits (an earlier version gave the one try all 480 s).
        w = self._archived()
        connect = self._connect

        def connect_then_stall(**kwargs):
            conn = connect(**kwargs)
            execute = conn.execute

            def stalled(query):
                self.clock.now += 481
                return execute(query)

            conn.execute = stalled
            return conn

        sys.modules["psycopg"].connect = connect_then_stall
        start = self.clock.now
        with self.assertRaises(SP.BranchUnusable) as ctx:
            self._wait(w)
        self.assertLessEqual(self.clock.now - start, SP.WAKE_CAP_S)
        self.assertEqual(len(self.connects), 2)
        message = str(ctx.exception)
        self.assertIn("2 connect tries in 360s", message)
        self.assertIn("WakeTimeout: the SELECT 1 didn't answer within 120s", message)
        self.assertEqual(
            [line.split(", branch")[0] for line in self._tries()],
            [
                f"[staging preflight] staging wake try {n} of 3: connect WakeTimeout: "
                "the SELECT 1 didn't answer within 120s"
                for n in (1, 2)
            ],
        )
        self.assertNotIn("didn't fit", message)
        self._assert_no_credential(ctx.exception)

    def test_the_lineage_is_checked_on_the_answer_the_wake_rests_on(self):
        # ensure_branch read good lineage (INIT); the answer
        # that turned up ARCHIVED names another source. Before the fix that went
        # straight to the wake: one credentialed connection, then Refused at
        # READY. Now it's Refused before any access.
        w = self._archived()
        good = _with_state("INIT")
        bad = _with_state("ARCHIVED")
        bad.status.source_branch = "projects/lakercm/branches/other"
        answers = [good, bad]
        w.postgres.get_branch = lambda name: answers.pop(0) if answers else bad
        self.after = {1: [_branch(source=bad.status.source_branch)]}
        with contextlib.redirect_stdout(io.StringIO()):
            with self.assertRaises(SP.Refused) as ctx:
                SP.run(_resolved(), w=w)
        self.assertIn("projects/lakercm/branches/other", str(ctx.exception))
        self.assertEqual((self.connects, self.creds), ([], []))

    def test_a_dry_run_still_refuses_unproven_lineage(self):
        # The wake checks the lineage before its own reads, so a dry run on an
        # archived branch of another source is refused, not waved through.
        other = _with_state("ARCHIVED")
        other.status.source_branch = "projects/lakercm/branches/other"
        with self.assertRaises(SP.Refused):
            self._wait(self._w(other, _idle_endpoint()), dry_run=True)
        self.assertEqual((self.connects, self.creds), ([], []))

    def test_slow_reads_before_access_count_against_the_cap(self):
        # The cap starts with the wake: get_endpoint answers, but only after
        # 400 s, and the tries get what's left.
        w = self._archived()
        endpoint = w.postgres.get_endpoint
        calls = []

        def slow_first_read(name):
            calls.append(name)
            if len(calls) == 1:
                self.clock.now += 400
            return endpoint(name)

        w.postgres.get_endpoint = slow_first_read
        self.outcomes = [UNREACHABLE] * 3
        start = self.clock.now
        with self.assertRaises(SP.BranchUnusable) as ctx:
            self._wait(w)
        self.assertLessEqual(self.clock.now - start, SP.WAKE_CAP_S)
        self.assertEqual(len(self.connects), 1)
        ((_, kwargs),) = self.connects
        self.assertEqual(kwargs["connect_timeout"], 80)
        self.assertIn("1 connect try", str(ctx.exception))

    def test_a_lineage_change_between_tries_stops_the_next_one(self):
        other = _with_state("ARCHIVED")
        other.status.source_branch = "projects/lakercm/branches/other"
        self.outcomes = [UNREACHABLE]
        self.after = {1: [other]}
        with self.assertRaises(SP.Refused):
            self._wait(self._archived())
        self.assertEqual(len(self.connects), 1)
        self.assertEqual(len(self.creds), 1)

    def test_an_sdk_read_that_stalls_after_a_try_ends_inside_the_cap(self):
        # The re-read after try 1 stalls for 600 s.
        w = self._archived()
        self.outcomes = [UNREACHABLE]
        connect = self._connect

        def connect_then_reads_stall(**kwargs):
            w.postgres.get_branch = self._stall(600, _with_state("ARCHIVED"))
            return connect(**kwargs)

        sys.modules["psycopg"].connect = connect_then_reads_stall
        start = self.clock.now
        with self.assertRaises(SP.BranchUnusable) as ctx:
            self._wait(w)
        self.assertLessEqual(self.clock.now - start, SP.WAKE_CAP_S)
        self.assertEqual(len(self.connects), 1)
        (line,) = self._tries()
        self.assertIn(
            "branch ARCHIVED/none (last read 0s into the wake: a fresh read didn't "
            "fit in the cap), endpoint IDLE (last read 0s into the wake",
            line,
        )
        message = str(ctx.exception)
        self.assertIn(
            f"Branch ARCHIVED/none since {ARCHIVED_SINCE} (last read 0s", message
        )
        self.assertIn("last connect error OperationalError", message)
        self._assert_no_credential(ctx.exception)

    def test_every_other_blocking_call_gets_only_the_time_left(self):
        # Every other call the wake makes, stalled for far longer than the
        # cap: the wake still ends inside it, and nothing connects after a
        # read it needs before access didn't answer.
        never = 10 * SP.WAKE_CAP_S

        def stall_endpoint_reads_after_the_first(w):
            first = w.postgres.get_endpoint
            calls = []

            def get_endpoint(name):
                calls.append(name)
                if len(calls) > 1:
                    self.clock.now += never
                return first(name)

            w.postgres.get_endpoint = get_endpoint

        cases = {
            "get_endpoint": (
                lambda w: setattr(
                    w.postgres, "get_endpoint", self._stall(never, _idle_endpoint())
                ),
                "get_endpoint didn't answer within 480s, so nothing connected",
            ),
            "production's endpoint list": (
                lambda w: setattr(w.postgres, "list_endpoints", self._stall(never, [])),
                "list_endpoints) didn't answer within 480s, so nothing connected",
            ),
            "current_user.me": (
                lambda w: setattr(
                    w.current_user, "me", self._stall(never, NS(user_name=DEPLOYER))
                ),
                "current_user.me didn't answer within 480s, so nothing connected",
            ),
            "the credential call": (
                lambda w: setattr(
                    w.postgres,
                    "generate_database_credential",
                    self._stall(never, NS(token=TOKEN)),
                ),
                "WakeTimeout: the credential call (generate_database_credential) "
                "didn't answer within 480s",
            ),
            "the connect": (
                lambda w: setattr(self, "connect_cost", never),
                # A try's access gets min(120, left).
                "WakeTimeout: the connect didn't answer within 120s",
            ),
            "get_endpoint after a try": (
                stall_endpoint_reads_after_the_first,
                "endpoint IDLE (last read 0s into the wake",
            ),
        }
        for case, (stall, says) in cases.items():
            self.clock.now, self.connect_cost = 1000.0, 0.0
            for seen in (self.clock.sleeps, self.connects, self.queries, self.creds):
                seen.clear()
            with self.subTest(case=case):
                w = self._archived()
                stall(w)
                with self.assertRaises(SP.BranchUnusable) as ctx:
                    self._wait(w)
                self.assertLessEqual(self.clock.now - 1000.0, SP.WAKE_CAP_S)
                self.assertIn(says, str(ctx.exception))
                self.assertIn("Operator", str(ctx.exception))
                if "nothing connected" in says:
                    self.assertEqual((self.connects, self.creds), ([], []))
                self._assert_no_credential(ctx.exception)


class TestTheWatchdog(unittest.TestCase):
    """SP._within on the real clock, with calls that really block."""

    def setUp(self):
        self.release = threading.Event()
        self.addCleanup(self.release.set)  # lets every blocked thread end

    def test_an_answer_or_an_error_comes_back_as_it_is(self):
        self.assertEqual(SP._within(5, "get_branch", lambda x: x * 2, 21), 42)
        error = NotFound("no endpoint")

        def fails():
            raise error

        with self.assertRaises(NotFound) as ctx:
            SP._within(5, "get_endpoint", fails)
        self.assertIs(ctx.exception, error)

    def test_a_call_that_doesnt_answer_is_cut_off_at_its_bound(self):
        threads = []

        def blocked():
            threads.append(threading.current_thread())
            self.release.wait()

        start = time.monotonic()
        with self.assertRaises(SP.WakeTimeout) as ctx:
            SP._within(0.3, "get_branch", blocked)
        elapsed = time.monotonic() - start
        self.assertGreaterEqual(elapsed, 0.3)
        self.assertLess(elapsed, 5)
        self.assertIn("get_branch didn't answer within", str(ctx.exception))
        self.assertIsInstance(ctx.exception, TimeoutError)
        # Left behind on a daemon thread, which can't hold the run open.
        (thread,) = threads
        self.assertTrue(thread.daemon)
        self.assertTrue(thread.is_alive())

    def test_it_names_the_step_the_call_was_on(self):
        step = ["connect"]

        def stalls_on_the_query():
            step[0] = "SELECT 1"
            self.release.wait()

        with self.assertRaises(SP.WakeTimeout) as ctx:
            SP._within(0.3, lambda: f"the {step[0]}", stalls_on_the_query)
        self.assertIn("the SELECT 1 didn't answer within", str(ctx.exception))

    def test_with_no_time_left_nothing_is_called(self):
        called = []
        for seconds in (0, -5):
            with self.subTest(seconds=seconds), self.assertRaises(SP.WakeTimeout):
                SP._within(seconds, "get_branch", called.append, 1)
        self.assertEqual(called, [])

    def test_the_whole_wake_ends_inside_a_short_cap_on_the_real_clock(self):
        # The cap shrunk to 1.5 s; after the first try the get_branch re-read
        # blocks for good. The real watchdog ends the wake inside the cap.
        branch = _with_state("ARCHIVED")
        w = _w(branch=branch, endpoint=_idle_endpoint())
        w.current_user = NS(me=lambda: NS(user_name=DEPLOYER))
        w.postgres.generate_database_credential = lambda endpoint: NS(token=TOKEN)

        class Conn:
            def __enter__(self):
                return self

            def __exit__(self, *exc):
                return False

            def execute(self, query):
                return NS(fetchone=lambda: (1,))

        def connect(**kwargs):
            w.postgres.get_branch = lambda name: self.release.wait()
            return Conn()

        out = io.StringIO()
        with (
            mock.patch.multiple(
                SP, WAKE_CAP_S=1.5, POLL_S=0.05, WAKE_SETTLE_S=0.1, WAKE_MIN_LEFT_S=0.5
            ),
            mock.patch.dict(sys.modules, {"psycopg": NS(connect=connect)}),
            # The access in this process, so the fake connect reaches w.
            mock.patch.object(SP, "_run_child", _child_here),
            contextlib.redirect_stdout(out),
        ):
            start = time.monotonic()
            with self.assertRaises(SP.BranchUnusable) as ctx:
                SP.Lakebase(w, "lakercm").wake(branch)
            elapsed = time.monotonic() - start
        self.assertLess(elapsed, 1.5 + 0.5)
        self.assertIn("1 connect try", str(ctx.exception))
        self.assertIn("a fresh read didn't fit in the cap", str(ctx.exception))
        self.assertNotIn(TOKEN, out.getvalue() + str(ctx.exception))


class TestTheWakeConnection(unittest.TestCase):
    def setUp(self):
        # The child's program in this process, under the real watchdog, so
        # the fake psycopg reaches it (TestTheAccessChild: the real process).
        patcher = mock.patch.object(SP, "_run_child", _child_here)
        patcher.start()
        self.addCleanup(patcher.stop)

    def _cap(self):
        return time.monotonic() + SP.WAKE_CAP_S

    def _w(self, token=TOKEN):
        self.creds = []

        def credential(endpoint):
            self.creds.append(endpoint)
            return NS(token=token)

        return NS(postgres=NS(generate_database_credential=credential))

    def test_one_connection_runs_select_1_as_the_deployer(self):
        calls = []

        class Conn:
            def __enter__(self):
                return self

            def __exit__(self, *exc):
                calls.append("closed")

            def execute(self, query):
                calls.append(query)
                return NS(fetchone=lambda: (1,))

        def connect(**kwargs):
            calls.append(kwargs)
            return Conn()

        with mock.patch.dict(sys.modules, {"psycopg": NS(connect=connect)}):
            SP._connect_once(self._w(), ENDPOINT, STAGING_HOST, DEPLOYER, self._cap())
        self.assertEqual(self.creds, [ENDPOINT])
        kwargs, query, closed = calls
        self.assertEqual(
            kwargs,
            dict(
                host=STAGING_HOST,
                port=5432,
                dbname="databricks_postgres",
                user=DEPLOYER,
                password=TOKEN,
                sslmode="require",
                connect_timeout=SP.WAKE_CONNECT_TIMEOUT_S,
                autocommit=True,
                application_name=SP.WAKE_APP_NAME,
            ),
        )
        self.assertEqual((query, closed), ("SELECT 1", "closed"))

    def test_a_failure_is_named_and_carries_no_credential(self):
        def connect(**kwargs):
            raise AUTH_ERROR

        with mock.patch.dict(sys.modules, {"psycopg": NS(connect=connect)}):
            with self.assertRaises(SP.WakeTryFailed) as ctx:
                SP._connect_once(
                    self._w(), ENDPOINT, STAGING_HOST, DEPLOYER, self._cap()
                )
        error = ctx.exception
        self.assertEqual(error.kind, "OperationalError")
        self.assertIn("password authentication failed", str(error))
        self.assertNotIn(TOKEN, "".join(traceback.format_exception(error)))
        self.assertIsNone(error.__cause__)
        self.assertTrue(error.__suppress_context__)

    def test_a_stalled_select_1_ends_at_the_deadline_on_the_real_clock(self):
        # The real watchdog on the real path: the credential came back, the
        # connection opened, SELECT 1 never answers.
        release = threading.Event()
        self.addCleanup(release.set)

        class Conn:
            def __enter__(self):
                return self

            def __exit__(self, *exc):
                return False

            def execute(self, query):
                release.wait()

        connects = []

        def connect(**kwargs):
            connects.append(kwargs)
            return Conn()

        start = time.monotonic()
        with mock.patch.dict(sys.modules, {"psycopg": NS(connect=connect)}):
            with self.assertRaises(SP.WakeTryFailed) as ctx:
                SP._connect_once(
                    self._w(), ENDPOINT, STAGING_HOST, DEPLOYER, start + 0.5
                )
        self.assertLess(time.monotonic() - start, 3)
        error = ctx.exception
        self.assertEqual(error.kind, "WakeTimeout")
        self.assertIn("the SELECT 1 didn't answer within", str(error))
        self.assertNotIn(TOKEN, "".join(traceback.format_exception(error)))
        # Whole seconds, never under psycopg's floor of 2.
        self.assertEqual([kwargs["connect_timeout"] for kwargs in connects], [2])

    def test_the_sanitizer_takes_out_passwords_in_any_form(self):
        for text in (
            f"password={TOKEN} host=h",
            f"password = '{TOKEN} with spaces'",
            f"PASSWORD={TOKEN}",
            f"oops {TOKEN}",
        ):
            with self.subTest(text=text):
                clean = SP._sanitized(OperationalError(text), TOKEN)
                self.assertNotIn(TOKEN, clean)
                self.assertNotIn("with spaces", clean)
        self.assertEqual(len(SP._sanitized(OperationalError("x" * 1000), "")), 300)
        self.assertEqual(SP._sanitized(OperationalError("a\n  b"), ""), "a b")


# A fake psycopg for the access child: what the server would see, written to
# EVENTS (one JSON line each) by whichever process calls it. The test writes
# EVENTS, RELEASE and MODE above this.
FAKE_PSYCOPG = """
import json
import os
import time


def event(name, **fields):
    with open(EVENTS, "a") as f:
        f.write(json.dumps(dict(event=name, pid=os.getpid(), **fields)) + "\\n")


def stall():
    # Until the test releases it; 10 s at most, so nothing hangs.
    end = time.monotonic() + 10
    while not os.path.exists(RELEASE) and time.monotonic() < end:
        time.sleep(0.01)


class OperationalError(Exception):
    pass


class Conn:
    def __enter__(self):
        event("connected")
        return self

    def __exit__(self, *exc):
        event("closed")
        return False

    def execute(self, query):
        if MODE == "stall-query":
            stall()
        event("query", query=query)
        return self

    def fetchone(self):
        return (1,)


def connect(**kwargs):
    event("connect", kwargs=kwargs)
    if MODE == "stall-connect":
        stall()
    if MODE == "fail":
        raise OperationalError(
            "connection failed: password=" + kwargs["password"]
            + " FATAL: password authentication failed"
        )
    return Conn()
"""


class TestTheAccessChild(unittest.TestCase):
    """A try's access in its real child process: sys.executable -I,
    with the fake psycopg above on its path. The same fake is in this
    process's sys.modules, so where an earlier version ran the access on a
    thread here it meets the fake too: the first 3 tests are regressions, and
    each fails on that version."""

    def setUp(self):
        self.dir = Path(tempfile.mkdtemp(prefix="preflight-child-"))
        self.addCleanup(shutil.rmtree, self.dir, True)
        self.events = self.dir / "events.jsonl"
        self.release = self.dir / "release"
        self.addCleanup(self.release.touch)  # nothing stays stalled
        self.command = None  # a child program of the test's own, if set
        self.spawned = []  # (argv, Popen's keywords, the process)
        popen = subprocess.Popen

        def spawn(*args, **kwargs):
            proc = popen(*args, **kwargs)
            self.spawned.append((list(args[0]), kwargs, proc))
            return proc

        for patcher in (
            mock.patch.object(subprocess, "Popen", side_effect=spawn),
            # create=True: the earlier version has no _child_command to replace.
            mock.patch.object(SP, "_child_command", self._command, create=True),
        ):
            patcher.start()
            self.addCleanup(patcher.stop)

    def _fake(self, mode):
        fake = self.dir / "fake"
        fake.mkdir()
        (fake / "psycopg.py").write_text(
            f"EVENTS = {str(self.events)!r}\nRELEASE = {str(self.release)!r}\n"
            f"MODE = {mode!r}\n{FAKE_PSYCOPG}"
        )
        spec = importlib.util.spec_from_file_location("psycopg", fake / "psycopg.py")
        here = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(here)
        patcher = mock.patch.dict(sys.modules, {"psycopg": here})
        patcher.start()
        self.addCleanup(patcher.stop)

    def _command(self):
        if self.command:
            return self.command
        path = f"import sys\nsys.path.insert(0, {str(self.dir / 'fake')!r})\n"
        return [sys.executable, "-I", "-c", path + SP._ACCESS_CHILD]

    def _events(self):
        if not self.events.exists():
            return []
        return [json.loads(line) for line in self.events.read_text().splitlines()]

    def _names(self, events=None):
        return [e["event"] for e in (self._events() if events is None else events)]

    def _w(self, branch=None):
        w = _w(branch=branch, endpoint=_idle_endpoint())
        w.current_user = NS(me=lambda: NS(user_name=DEPLOYER))
        w.postgres.generate_database_credential = lambda endpoint: NS(token=TOKEN)
        return w

    def _connect_once(self, seconds=30.0):
        SP._connect_once(
            self._w(), ENDPOINT, STAGING_HOST, DEPLOYER, time.monotonic() + seconds
        )

    def _the_child(self, status):
        """The one process spawned, reaped with `status`."""
        ((argv, kwargs, proc),) = self.spawned
        self.assertEqual(proc.returncode, status)
        with self.assertRaises(ChildProcessError):
            os.waitpid(proc.pid, os.WNOHANG)  # reaped: no zombie left
        return argv, kwargs

    def test_a_try_that_times_out_is_killed_and_reaped_before_wake_raises(self):
        # A connect
        # stalled past the cap and released after wake() raised went on to
        # connect, run SELECT 1 and close. The try's process is killed and
        # reaped before the raise now, so the release finds nothing to run.
        self._fake("stall-connect")
        branch = _with_state("ARCHIVED")
        out = io.StringIO()
        with (
            mock.patch.multiple(
                SP, WAKE_CAP_S=1.5, POLL_S=0.05, WAKE_SETTLE_S=0.1, WAKE_MIN_LEFT_S=1.4
            ),
            contextlib.redirect_stdout(out),
        ):
            with self.assertRaises(SP.BranchUnusable) as ctx:
                SP.Lakebase(self._w(branch), "lakercm").wake(branch)
            at_the_raise = self._events()
            self.release.touch()
            time.sleep(0.5)  # what an access left behind would do now
        self.assertEqual(
            self._events()[len(at_the_raise) :],
            [],
            "the timed-out try reached the branch after wake() raised",
        )
        self.assertEqual(self._names(at_the_raise), ["connect"])
        self.assertNotEqual(at_the_raise[0]["pid"], os.getpid())
        self._the_child(-signal.SIGKILL)
        message = str(ctx.exception)
        self.assertIn("1 connect try", message)
        self.assertIn("WakeTimeout: the connect didn't answer within", message)
        self.assertNotIn(TOKEN, out.getvalue() + message)

    def test_the_credential_reaches_the_child_on_stdin_only(self):
        self._fake("ok")
        archived = _with_state("ARCHIVED")
        w = self._w(archived)
        w.postgres.branch = _branch()  # READY on the read after the try
        out = io.StringIO()
        with (
            mock.patch.dict(os.environ, {"DATABRICKS_TOKEN": "another-secret"}),
            contextlib.redirect_stdout(out),
        ):
            self.assertIsNotNone(SP.Lakebase(w, "lakercm").wake(archived))
        self.assertEqual(self._names(), ["connect", "connected", "query", "closed"])
        connect = self._events()[0]
        self.assertNotEqual(connect["pid"], os.getpid(), "the access ran in here")
        # It got there, and in full: on stdin, the only way in.
        self.assertEqual(
            connect["kwargs"],
            dict(
                host=STAGING_HOST,
                port=5432,
                dbname="databricks_postgres",
                user=DEPLOYER,
                password=TOKEN,
                sslmode="require",
                connect_timeout=SP.WAKE_CONNECT_TIMEOUT_S,
                autocommit=True,
                application_name=SP.WAKE_APP_NAME,
            ),
        )
        argv, kwargs = self._the_child(0)
        self.assertEqual(kwargs["stdin"], subprocess.PIPE)
        self.assertEqual(argv[:3], [sys.executable, "-I", "-c"])
        self.assertNotIn(TOKEN, "\n".join(argv))
        env = kwargs["env"]
        self.assertLessEqual(set(env), set(SP._CHILD_ENV))
        self.assertNotIn("DATABRICKS_TOKEN", env)
        self.assertEqual([k for k, v in env.items() if TOKEN in k + v], [])
        self.assertIn("staging wake try 1 of 3: connect ok", out.getvalue())
        self.assertNotIn(TOKEN, out.getvalue())

    def test_a_child_that_crashes_gives_only_its_error_class(self):
        # A child that dies on a traceback carrying the credential: this one
        # raises the job it read on stdin.
        self._fake("ok")
        self.command = [
            sys.executable,
            "-I",
            "-c",
            "import sys\nraise RuntimeError(sys.stdin.read())",
        ]
        out = io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
            with self.assertRaises(SP.WakeTryFailed) as ctx:
                self._connect_once()
        error = ctx.exception
        self.assertEqual(error.kind, "RuntimeError")
        self.assertEqual(
            str(error), "RuntimeError: the access process exited 1 without a result"
        )
        self.assertNotIn(TOKEN, "".join(traceback.format_exception(error)))
        self.assertEqual(out.getvalue(), "")
        self._the_child(1)
        self.assertEqual(self._events(), [])

    def test_a_childs_error_comes_back_as_its_class_and_a_clean_message(self):
        self._fake("fail")
        with self.assertRaises(SP.WakeTryFailed) as ctx:
            self._connect_once()
        error = ctx.exception
        self.assertEqual(error.kind, "OperationalError")
        self.assertIn(
            "password=<credential> FATAL: password authentication failed", str(error)
        )
        self.assertNotIn(TOKEN, "".join(traceback.format_exception(error)))
        self.assertIsNone(error.__cause__)
        self._the_child(0)

    def test_the_childs_own_output_never_carries_the_credential(self):
        # The child cleans its message before it writes it; the parent's
        # second clean is a second line, not the only one.
        self._fake("fail")
        job = {"connect": {"host": STAGING_HOST, "password": TOKEN}, "end_after": 30}
        done = subprocess.run(
            self._command(), input=json.dumps(job).encode(), capture_output=True
        )
        self.assertEqual(done.returncode, 0)
        self.assertNotIn(TOKEN.encode(), done.stdout + done.stderr)
        self.assertEqual(
            SP._child_lines(done.stdout),
            [
                {"step": "connect"},
                {
                    "error": "OperationalError",
                    "detail": "connection failed: password=<credential> FATAL: "
                    "password authentication failed",
                },
            ],
        )

    def test_a_crash_with_no_class_on_its_last_line_names_none(self):
        # A last line that isn't an error's class, or is the credential (even
        # one shaped like a class), is never shown: AccessProcessFailed.
        for secret, last_line in (
            (TOKEN, "sys.stderr.write(secret)"),
            ("sk.LeakError", "sys.stderr.write(secret + ': x')"),
            (TOKEN, "sys.stderr.write('Killed')"),
        ):
            self.spawned.clear()
            with self.subTest(last_line=last_line, secret=secret[:6]):
                self.command = [
                    sys.executable,
                    "-I",
                    "-c",
                    "import json, sys\n"
                    "secret = json.loads(sys.stdin.read())['connect']['password']\n"
                    f"{last_line}\nsys.exit(3)\n",
                ]
                w = self._w()
                w.postgres.generate_database_credential = (
                    lambda endpoint, secret=secret: NS(token=secret)
                )
                with self.assertRaises(SP.WakeTryFailed) as ctx:
                    SP._connect_once(
                        w, ENDPOINT, STAGING_HOST, DEPLOYER, time.monotonic() + 30
                    )
                self.assertEqual(
                    str(ctx.exception),
                    "AccessProcessFailed: the access process exited 3 without a result",
                )
                self._the_child(3)

    def test_a_result_that_carries_the_credential_is_cleaned_again(self):
        # A child whose own result echoes what it read: the parent trusts
        # none of it, the class or the message.
        echo = (
            "import json, sys\n"
            "secret = json.loads(sys.stdin.read())['connect']['password']\n"
            "print(json.dumps({'step': 'connect'}))\n"
            "print(json.dumps({'error': %s, 'detail': 'auth password=' + secret}))\n"
        )
        for kind, says in (
            ("'OperationalError'", "OperationalError: auth password=<credential>"),
            ("secret", "UnknownError: auth password=<credential>"),
            ("'no class'", "UnknownError: auth password=<credential>"),
        ):
            self.spawned.clear()
            with self.subTest(kind=kind):
                self.command = [sys.executable, "-I", "-c", echo % kind]
                with self.assertRaises(SP.WakeTryFailed) as ctx:
                    self._connect_once()
                self.assertEqual(str(ctx.exception), says)
                self.assertNotIn(
                    TOKEN, "".join(traceback.format_exception(ctx.exception))
                )
                self._the_child(0)

    def test_a_stalled_select_1_is_named_then_killed_and_reaped(self):
        self._fake("stall-query")
        start = time.monotonic()
        with self.assertRaises(SP.WakeTryFailed) as ctx:
            self._connect_once(1.5)
        self.assertLess(time.monotonic() - start, 3)
        at_the_raise = self._events()
        self.release.touch()
        time.sleep(0.3)
        self.assertEqual(self._events(), at_the_raise)
        self.assertEqual(self._names(at_the_raise), ["connect", "connected"])
        self.assertEqual(ctx.exception.kind, "WakeTimeout")
        self.assertIn("the SELECT 1 didn't answer within", str(ctx.exception))
        self._the_child(-signal.SIGKILL)

    def test_the_bound_counts_from_before_the_spawn(self):
        # A child that never gets as far as its first step.
        self.command = [sys.executable, "-I", "-c", "import time\ntime.sleep(30)"]
        start = time.monotonic()
        with self.assertRaises(SP.WakeTryFailed) as ctx:
            self._connect_once(1.0)
        self.assertLess(time.monotonic() - start, 2.5)
        self.assertIn(
            "WakeTimeout: the access process's start didn't answer within",
            str(ctx.exception),
        )
        self._the_child(-signal.SIGKILL)

    def test_a_child_that_cant_start_is_a_failed_try(self):
        self.command = [str(self.dir / "no-such-python")]
        with self.assertRaises(SP.WakeTryFailed) as ctx:
            self._connect_once()
        self.assertEqual(ctx.exception.kind, "FileNotFoundError")
        self.assertNotIn(TOKEN, "".join(traceback.format_exception(ctx.exception)))
        self.assertEqual(self.spawned, [])

    def test_a_child_whose_parent_is_gone_ends_itself(self):
        # No one left to kill it: its own timer (end_after) ends it.
        self._fake("stall-connect")
        job = {"connect": {"host": STAGING_HOST, "password": TOKEN}, "end_after": 0.3}
        start = time.monotonic()
        done = subprocess.run(
            self._command(), input=json.dumps(job).encode(), capture_output=True
        )
        self.assertLess(time.monotonic() - start, 5)
        self.assertEqual(done.returncode, -signal.SIGALRM)
        self.release.touch()
        time.sleep(0.2)
        self.assertEqual(self._names(), ["connect"])

    def test_the_childs_environment_is_these_names_only(self):
        # SYSTEMROOT is Windows-only, and nothing here
        # runs there.
        self.assertEqual(
            SP._CHILD_ENV, ("PATH", "HOME", "LANG", "LC_ALL", "LC_CTYPE", "TMPDIR")
        )
        with mock.patch.dict(os.environ, {"SYSTEMROOT": "C:\\Windows", "PATH": "/x"}):
            env = SP._child_env()
        self.assertNotIn("SYSTEMROOT", env)
        self.assertEqual(env["PATH"], "/x")

    def test_the_childs_clean_is_the_parents_sanitizer(self):
        child = {"__name__": "staging_preflight_access_child"}
        exec(compile(SP._ACCESS_CHILD, "<access child>", "exec"), child)
        for text in (
            f"password={TOKEN} host=h",
            f"password = '{TOKEN} with spaces'",
            f"PASSWORD={TOKEN}",
            f"oops {TOKEN}",
            "a\n  b",
            "x" * 1000,
        ):
            with self.subTest(text=text[:40]):
                error = OperationalError(text)
                self.assertEqual(
                    child["clean"](error, TOKEN), SP._sanitized(error, TOKEN)
                )


if __name__ == "__main__":
    unittest.main()
