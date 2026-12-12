"""vs_bind: adopt the payer-policy Vector Search
endpoint and index into bundles/vector_search's state before its deploy.

Offline: a fake workspace serves the two `get` calls (anything else raises) and a
fake CLI records every argv. Covers the skip cases (fresh workspace skip, partial,
mismatch, a key in state whose object is gone), the unchanged-plan rule, and the
pins that tie the bundle YAML, the registry's bind set and create_vector_index.py's
spec together.
"""

from __future__ import annotations

import copy
import json
import os
import subprocess
import sys
import unittest
from pathlib import Path
from unittest import mock

import yaml

_SCRIPTS_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, _SCRIPTS_DIR)

from databricks.sdk.errors import NotFound, PermissionDenied  # noqa: E402

import bundle_registry as R  # noqa: E402
import vs_bind as V  # noqa: E402

REPO = Path(_SCRIPTS_DIR).parent
VS_YML = REPO / "bundles" / "vector_search" / "resources" / "vector_search.yml"

EP_KEY = "resources.vector_search_endpoints.policy_endpoint"
IX_KEY = "resources.vector_search_indexes.payer_policy_index"
KEYS = frozenset({EP_KEY, IX_KEY})
EP_NAME = "lakercm-policy-endpoint-dev"
IX_NAME = "cat.lakercm_dev.payer_policy_index"
# The synced columns, as read from each index's UC table metadata on dev, staging
# and prod (2026-12-08). The Vector Search GET doesn't
# return columns_to_sync, so the bundle doesn't declare it.
COLUMNS = [
    "policy_id",
    "payer",
    "policy_type",
    "title",
    "content",
    "citation_label",
    "effective_date",
    "related_codes",
]


def _summary(ep_id: str = "", ix_id: str = "") -> dict:
    """dev's `bundle summary -o json` resources, as the CLI resolves them."""
    ep = {"name": EP_NAME, "endpoint_type": "STANDARD"}
    ix = {
        "name": IX_NAME,
        "endpoint_name": "${resources.vector_search_endpoints.policy_endpoint.name}",
        "primary_key": "policy_id",
        "index_type": "DELTA_SYNC",
        "index_subtype": "HYBRID",
        "delta_sync_index_spec": {
            "source_table": "cat.lakercm_dev.ref_payer_policy",
            "pipeline_type": "TRIGGERED",
            "embedding_source_columns": [
                {
                    "name": "content",
                    "embedding_model_endpoint_name": "databricks-gte-large-en",
                }
            ],
        },
    }
    if ep_id:
        ep.update(id=ep_id, url="https://example/vs/ep")
    if ix_id:
        ix.update(id=ix_id, modified_status="")
    return {
        "variables": {},
        "resources": {
            "vector_search_endpoints": {"policy_endpoint": ep},
            "vector_search_indexes": {"payer_policy_index": ix},
        },
    }


def _live_endpoint() -> dict:
    return {
        "id": "8a1f0c2e-0000-0000-0000-000000000001",
        "name": EP_NAME,
        "endpoint_type": "STANDARD",
        "endpoint_status": {"state": "ONLINE"},
        "creator": "someone@example.com",
        "num_indexes": 1,
    }


def _live_index() -> dict:
    return {
        "name": IX_NAME,
        "endpoint_name": EP_NAME,
        "primary_key": "policy_id",
        "index_type": "DELTA_SYNC",
        "index_subtype": "HYBRID",
        "creator": "someone@example.com",
        "delta_sync_index_spec": {
            "source_table": "cat.lakercm_dev.ref_payer_policy",
            "pipeline_type": "TRIGGERED",
            "pipeline_id": "p-1",
            # As the live GET has it: no columns_to_sync, no writeback table.
            "embedding_source_columns": [
                {
                    "name": "content",
                    "embedding_model_endpoint_name": "databricks-gte-large-en",
                    "model_endpoint_name_for_query": "databricks-gte-large-en",
                }
            ],
        },
        "status": {"ready": True, "indexed_row_count": 15},
    }


class _Obj:
    def __init__(self, d: dict):
        self._d = d

    def as_dict(self) -> dict:
        return copy.deepcopy(self._d)


class _Api:
    def __init__(self, method: str, objects: dict, error: Exception | None):
        self._method, self._objects, self._error = method, objects, error
        self.calls: list[str] = []

    def __getattr__(self, name):
        if name != self._method:
            raise AssertionError(
                f"vs_bind called {name}; only {self._method} is allowed"
            )

        def get(object_name):
            self.calls.append(object_name)
            if self._error is not None:
                raise self._error
            if object_name not in self._objects:
                raise NotFound(f"{object_name} does not exist")
            return _Obj(self._objects[object_name])

        return get


class FakeW:
    """Only the two reads vs_bind may make; anything else fails the test."""

    def __init__(self, endpoint=True, index=True, ep_error=None, ix_error=None):
        eps = {EP_NAME: _live_endpoint() if endpoint is True else endpoint}
        ixs = {IX_NAME: _live_index() if index is True else index}
        if endpoint is None:
            eps = {}
        if index is None:
            ixs = {}
        self.vector_search_endpoints = _Api("get_endpoint", eps, ep_error)
        self.vector_search_indexes = _Api("get_index", ixs, ix_error)

    def __getattr__(self, name):
        raise AssertionError(f"vs_bind used workspace API {name}")


def _plan(actions: dict[str, str]) -> str:
    return json.dumps(
        {
            "plan_version": 2,
            "cli_version": "1.30.0",
            "plan": {k: {"action": a} for k, a in actions.items()},
        }
    )


SKIP_PLAN = _plan({EP_KEY: "skip", IX_KEY: "skip"})


class FakeCli:
    """Records each argv; bind exits `bind_rc[key]` (0), plan prints `plan_out`."""

    def __init__(self, plan_out=SKIP_PLAN, plan_rc=0, bind_rc=None):
        self.plan_out, self.plan_rc = plan_out, plan_rc
        self.bind_rc = bind_rc or {}
        self.argvs: list[list[str]] = []

    def __call__(self, cmd, cwd=None, capture_output=False, text=False, **kw):
        self.argvs.append(list(cmd))
        if cmd[:4] == ["databricks", "bundle", "deployment", "bind"]:
            return subprocess.CompletedProcess(cmd, self.bind_rc.get(cmd[4], 0))
        if cmd[:3] == ["databricks", "bundle", "plan"]:
            assert capture_output and text
            return subprocess.CompletedProcess(cmd, self.plan_rc, self.plan_out, "boom")
        raise AssertionError(f"vs_bind ran {cmd}")


def _bind_argv(resource_key: str, object_name: str) -> list[str]:
    return [
        "databricks",
        "bundle",
        "deployment",
        "bind",
        resource_key,
        object_name,
        "-t",
        "dev",
        "--auto-approve",
    ]


PLAN_ARGV = ["databricks", "bundle", "plan", "-t", "dev", "-o", "json"]


class _Base(unittest.TestCase):
    def go(self, summary=None, w=None, cli=None, bound=KEYS, dry_run=False):
        self.cli = cli or FakeCli()
        self.w = w or FakeW()
        self.lines: list[str] = []
        return V.vs_bind(
            target="dev",
            bound=bound,
            summary=summary if summary is not None else _summary(),
            w=self.w,
            bundle_dir=Path("bundles/vector_search"),
            dry_run=dry_run,
            run=self.cli,
            log=self.lines.append,
        )

    def refused(self, words: str, **kw) -> str:
        with self.assertRaises(V.VsBindError) as caught:
            self.go(**kw)
        msg = str(caught.exception)
        self.assertIn(words, msg)
        return msg

    def assert_nothing_ran(self):
        self.assertEqual(self.cli.argvs, [])


class TestBind(_Base):
    def test_fresh_state_binds_the_endpoint_then_the_index_then_plans(self):
        self.assertTrue(self.go())
        self.assertEqual(
            self.cli.argvs,
            [
                _bind_argv("policy_endpoint", EP_NAME),
                _bind_argv("payer_policy_index", IX_NAME),
                PLAN_ARGV,
            ],
        )
        self.assertEqual(
            self.lines[-1],
            f"vs_bind: dev: bound 2 of 2 (2 bound now, 0 already in state), plan "
            f"unchanged (2 skip): {EP_KEY}, {IX_KEY}",
        )

    def test_already_bound_binds_nothing_and_still_requires_the_plan(self):
        self.assertTrue(self.go(_summary(ep_id=EP_NAME, ix_id=IX_NAME)))
        self.assertEqual(self.cli.argvs, [PLAN_ARGV])
        self.assertIn("bound 2 of 2 (0 bound now, 2 already in state)", self.lines[-1])

    def test_one_already_bound_binds_only_the_other(self):
        self.assertTrue(self.go(_summary(ep_id=EP_NAME)))
        self.assertEqual(
            self.cli.argvs, [_bind_argv("payer_policy_index", IX_NAME), PLAN_ARGV]
        )
        self.assertIn("bound 2 of 2 (1 bound now, 1 already in state)", self.lines[-1])

    def test_the_spec_check_ignores_read_only_fields(self):
        # _live_index adds ids, status, pipeline_id, model_endpoint_name_for_query.
        self.assertTrue(self.go())

    def test_lists_compare_as_multisets(self):
        # The API may hand a list back in another order; the plan after the
        # bind is the order-sensitive check.
        self.assertEqual(V._diff(COLUMNS, list(reversed(COLUMNS)), "c"), [])
        self.assertTrue(V._diff(COLUMNS, COLUMNS[:-1], "c"))
        self.assertTrue(V._diff(COLUMNS, COLUMNS[:-1] + ["payer"], "c"))
        self.assertTrue(V._diff(COLUMNS, None, "c"))

    def test_a_dry_run_reads_but_binds_and_plans_nothing(self):
        self.assertTrue(self.go(dry_run=True))
        self.assert_nothing_ran()
        self.assertIn("vs_bind: dev: would bind 2 of 2", self.lines[-1])


class TestFreshWorkspace(_Base):
    """Skip only when every object is missing and none is in state."""

    def test_nothing_live_and_nothing_in_state_skips_with_one_line(self):
        self.assertFalse(self.go(w=FakeW(endpoint=None, index=None)))
        self.assert_nothing_ran()
        self.assertEqual(len(self.lines), 1)
        self.assertEqual(
            self.lines[0],
            "  WARNING: vs_bind: dev: skipping the bundle, nothing to adopt: no live "
            f"object and nothing in state for {EP_KEY}, {IX_KEY}",
        )

    def test_partial_fails_either_way(self):
        for w, gone in (
            (FakeW(index=None), IX_KEY),
            (FakeW(endpoint=None), EP_KEY),
        ):
            with self.subTest(gone=gone):
                msg = self.refused(f"{gone} (", w=w)
                self.assertIn("doesn't exist, while", msg)
                self.assertTrue(msg.endswith("Nothing was bound"))
                self.assert_nothing_ran()

    def test_a_key_in_state_whose_object_is_missing_fails(self):
        cases = (
            (_summary(ep_id=EP_NAME), FakeW(endpoint=None, index=None)),
            (_summary(ep_id=EP_NAME, ix_id=IX_NAME), FakeW(endpoint=None, index=None)),
            (_summary(ix_id=IX_NAME), FakeW(index=None)),
        )
        for summary, w in cases:
            with self.subTest(summary=summary["resources"]):
                self.refused("is in state but doesn't exist", summary=summary, w=w)
                self.assert_nothing_ran()


class TestRefusedBeforeAnyBind(_Base):
    def test_a_spec_mismatch_binds_nothing(self):
        def ix(**sync):
            live = _live_index()
            live["delta_sync_index_spec"].update(sync)
            return live

        mutations = {
            "endpoint_type": FakeW(
                endpoint=dict(_live_endpoint(), endpoint_type="STORAGE_OPTIMIZED")
            ),
            "primary_key": FakeW(index=dict(_live_index(), primary_key="id")),
            "payer_policy_index.endpoint_name": FakeW(
                index=dict(_live_index(), endpoint_name="lakercm-policy-endpoint")
            ),
            "index_type": FakeW(index=dict(_live_index(), index_type="DIRECT_ACCESS")),
            "index_subtype": FakeW(
                index=dict(_live_index(), index_subtype="FULL_TEXT")
            ),
            "source_table": FakeW(
                index=ix(source_table="cat.lakercm.ref_payer_policy")
            ),
            "pipeline_type": FakeW(index=ix(pipeline_type="CONTINUOUS")),
            "embedding_source_columns": FakeW(
                index=ix(
                    embedding_source_columns=[
                        {"name": "content", "embedding_model_endpoint_name": "other"}
                    ]
                )
            ),
        }
        for field_name, w in mutations.items():
            with self.subTest(field=field_name):
                msg = self.refused(f".{field_name}: declared", w=w)
                self.assertTrue(msg.endswith("Nothing was bound"))
                self.assert_nothing_ran()

    def test_declaring_a_field_the_get_doesnt_return_fails(self):
        # columns_to_sync and embedding_writeback_table are create-time fields
        # the Vector Search GET leaves out (qa 2026-12-08), so a declared value
        # can't be checked against the live object and fails closed.
        for field_name, value in (
            ("columns_to_sync", list(COLUMNS)),
            ("embedding_writeback_table", "opt_out"),
        ):
            with self.subTest(field=field_name):
                s = _summary()
                ix = s["resources"]["vector_search_indexes"]["payer_policy_index"]
                ix["delta_sync_index_spec"][field_name] = value
                self.refused(f"{field_name}: declared", summary=s)
                self.assert_nothing_ran()

    def test_a_different_id_in_state_fails(self):
        for summary, key in (
            (_summary(ep_id="8a1f0c2e-other"), EP_KEY),
            (_summary(ep_id=EP_NAME, ix_id="cat.lakercm.payer_policy_index"), IX_KEY),
        ):
            with self.subTest(key=key):
                self.refused(f"{key} is in state as", summary=summary)
                self.assert_nothing_ran()

    def test_the_declared_keys_must_be_exactly_the_bind_set(self):
        extra = _summary()
        extra["resources"]["jobs"] = {"j": {"name": "a job"}}
        self.refused("declared but not bound: resources.jobs.j", summary=extra)
        self.assert_nothing_ran()
        self.refused(
            "bound but not declared: resources.vector_search_indexes.old",
            bound=KEYS | {"resources.vector_search_indexes.old"},
        )
        only_ep = _summary()
        del only_ep["resources"]["vector_search_indexes"]
        self.refused(f"bound but not declared: {IX_KEY}", summary=only_ep)

    def test_an_empty_bind_set_fails(self):
        self.refused("bundle_registry binds nothing on dev", bound=frozenset())
        self.assert_nothing_ran()

    def test_a_field_vs_bind_doesnt_compare_fails(self):
        def with_(rtype, rkey, path, value):
            s = _summary()
            node = s["resources"][rtype][rkey]
            for part in path[:-1]:
                node = node[part]
            node[path[-1]] = value
            return s

        cases = {
            "usage_policy_id": with_(
                "vector_search_endpoints", "policy_endpoint", ["usage_policy_id"], "u"
            ),
            "direct_access_index_spec": with_(
                "vector_search_indexes",
                "payer_policy_index",
                ["direct_access_index_spec"],
                {},
            ),
            "embedding_vector_columns": with_(
                "vector_search_indexes",
                "payer_policy_index",
                ["delta_sync_index_spec", "embedding_vector_columns"],
                [],
            ),
            "permissions": with_(
                "vector_search_endpoints", "policy_endpoint", ["permissions"], []
            ),
        }
        for field_name, summary in cases.items():
            with self.subTest(field=field_name):
                self.refused(f"declares {field_name}, which vs_bind", summary=summary)
                self.assert_nothing_ran()

    def test_a_reference_it_cant_resolve_fails(self):
        s = _summary()
        s["resources"]["vector_search_indexes"]["payer_policy_index"][
            "primary_key"
        ] = "${var.unset}"
        self.refused("which vs_bind can't resolve", summary=s)

    def test_a_read_error_other_than_404_fails_rather_than_skips(self):
        for w in (
            FakeW(ep_error=PermissionDenied("no")),
            FakeW(ix_error=RuntimeError("timeout")),
        ):
            with self.subTest(w=w):
                self.refused("couldn't read", w=w)
                self.assert_nothing_ran()


class TestAfterTheBind(_Base):
    def test_any_action_but_skip_on_a_bound_key_fails(self):
        for action in ("create", "update", "update_id", "resize", "recreate", "delete"):
            with self.subTest(action=action):
                cli = FakeCli(plan_out=_plan({EP_KEY: "skip", IX_KEY: action}))
                msg = self.refused(f"{IX_KEY} would {action}", cli=cli)
                self.assertIn("after binding (2 bound now", msg)
                # vs_bind can't know what deployed; deploy_all's bind_phase
                # says it (TestBindPhaseRunsBeforeAnyDeploy).
                self.assertNotIn("deployed", msg)

    def test_a_bound_key_missing_from_the_plan_fails(self):
        cli = FakeCli(plan_out=_plan({EP_KEY: "skip"}))
        self.refused(f"{IX_KEY} isn't in the plan", cli=cli)

    def test_a_plan_it_cant_read_fails(self):
        for out, words in (
            ("", "printed no JSON"),
            ("   \n", "printed no JSON"),
            ("not json {", "isn't JSON"),
            ("[]", "printed no JSON"),
            (json.dumps({"plan": None}), "no `plan` object"),
            (json.dumps({"other": {}}), "no `plan` object"),
            (
                json.dumps({"plan": {EP_KEY: {}, IX_KEY: {"action": "skip"}}}),
                "no action",
            ),
            (
                json.dumps({"plan": {EP_KEY: "skip", IX_KEY: {"action": "skip"}}}),
                "no action",
            ),
        ):
            with self.subTest(out=out):
                self.refused(words, cli=FakeCli(plan_out=out))

    def test_a_notice_before_the_json_is_skipped(self):
        self.assertTrue(
            self.go(cli=FakeCli(plan_out="Warning: something\n" + SKIP_PLAN))
        )

    def test_a_failed_plan_fails(self):
        self.refused("`bundle plan` exited 1: boom", cli=FakeCli(plan_rc=1))

    def test_a_failed_bind_stops_before_the_next_one(self):
        cli = FakeCli(bind_rc={"payer_policy_index": 1})
        msg = self.refused(f"binding {IX_KEY} exited 1", cli=cli)
        self.assertIn(f"bound before it, and left in state: {EP_KEY}", msg)
        self.assertNotIn("deployed", msg)
        self.assertEqual(
            cli.argvs[-1][:5], _bind_argv("payer_policy_index", IX_NAME)[:5]
        )
        self.assertNotIn(PLAN_ARGV, cli.argvs)


class TestOnlyBindAndPlanReachTheCli(_Base):
    def test_no_delete_unbind_destroy_or_deploy(self):
        argvs = []
        for summary in (
            _summary(),
            _summary(ep_id=EP_NAME),
            _summary(EP_NAME, IX_NAME),
        ):
            self.go(summary)
            argvs += self.cli.argvs
        verbs = {tuple(a[:4]) for a in argvs}
        self.assertEqual(
            verbs,
            {
                ("databricks", "bundle", "deployment", "bind"),
                ("databricks", "bundle", "plan", "-t"),
            },
        )


class TestRunStep(unittest.TestCase):
    def test_a_refusal_names_the_step_target_and_reason(self):
        r = mock.Mock(w=FakeW(index=None), bundle_dir=Path("b"), dry_run=False)
        with self.assertRaises(V.VsBindError) as caught:
            V.run_step(R.BY_KEY["vector_search"], r, "dev", _summary())
        self.assertRegex(
            str(caught.exception),
            r"^vs_bind FAILED \(dev\): .*payer_policy_index.*Nothing was bound$",
        )

    def test_it_reads_the_bind_set_from_the_registry(self):
        spec = mock.Mock()
        spec.bound_keys.return_value = KEYS
        r = mock.Mock(w=FakeW(endpoint=None, index=None), bundle_dir=Path("b"))
        self.assertFalse(V.run_step(spec, r, "staging", _summary()))
        spec.bound_keys.assert_called_once_with("staging")

    def test_the_bind_phase_dispatches_vs_bind_and_returns_its_answer(self):
        import deploy_all

        r = mock.Mock()
        for answer in (True, False):
            with (
                self.subTest(answer=answer),
                mock.patch.object(
                    deploy_all, "_bundle_summary", return_value={"s": 1}
                ) as summ,
                mock.patch.object(
                    deploy_all.vs_bind, "run_step", return_value=answer
                ) as step,
            ):
                spec = R.BY_KEY["vector_search"]
                self.assertIs(deploy_all._run_bind_step(spec, r, "dev"), answer)
                summ.assert_called_once_with("dev", spec.dir)
                step.assert_called_once_with(spec, r, "dev", {"s": 1})

    def test_the_pre_step_hands_back_the_bind_phases_answer_and_binds_nothing(self):
        import deploy_all

        spec = R.BY_KEY["vector_search"]
        for answer in (True, False):
            with (
                self.subTest(answer=answer),
                mock.patch.object(deploy_all, "_bundle_summary") as summ,
                mock.patch.object(deploy_all.vs_bind, "run_step") as step,
            ):
                args = mock.Mock(bind_results={"vector_search": answer})
                r = mock.Mock()
                got = deploy_all._run_step("vs_bind", spec, r, r.cfg, "dev", args)
                self.assertIs(got, answer)
                summ.assert_not_called()
                step.assert_not_called()

    def test_the_pre_step_without_a_bind_phase_answer_fails_closed(self):
        import deploy_all

        spec = R.BY_KEY["vector_search"]
        for results in (None, {}, {"apps": True}):
            with (
                self.subTest(results=results),
                mock.patch.object(deploy_all.vs_bind, "run_step") as step,
            ):
                args = mock.Mock(bind_results=results)
                r = mock.Mock()
                with self.assertRaises(SystemExit) as caught:
                    deploy_all._run_step("vs_bind", spec, r, r.cfg, "dev", args)
                self.assertIn("without a bind from bind_phase", str(caught.exception))
                step.assert_not_called()

    def test_every_bind_step_is_one_the_bind_phase_runs(self):
        import deploy_all

        steps = {b.bind_step for b in R.BUNDLES if b.bind_step}
        self.assertEqual(steps, set(deploy_all.BIND_STEPS))
        with self.assertRaisesRegex(ValueError, "unknown bind step 'other'"):
            deploy_all._run_bind_step(mock.Mock(bind_step="other"), mock.Mock(), "dev")


class _EventCli(FakeCli):
    """FakeCli that also puts each CLI call on the shared event list."""

    def __init__(self, events: list, **kw):
        super().__init__(**kw)
        self.events = events

    def __call__(self, cmd, **kw):
        self.events.append(("cli", " ".join(cmd[1:4])))
        return super().__call__(cmd, **kw)


class _FakeRunner:
    """deploy_all's Runner for one bundle. Each bundle deploy and every logged
    line go on the event list the CLI shares; every other step is a no-op."""

    def __init__(self, events, w, cfg=None, dry_run=False, bundle_dir=None, **kw):
        self.events, self.w, self.cfg = events, w, cfg
        self.dry_run, self.bundle_dir = dry_run, Path(bundle_dir)

    def bundle_deploy(self):
        self.events.append(("deploy", self.bundle_dir.name))

    def guarded_experiment_deploy(self, *a, **k):
        # Deploy_bundle sends the mlflow bundle through the experiment
        # guard instead of bundle_deploy. Nothing linked, so no link check.
        self.bundle_deploy()
        return {}

    def log(self, msg):
        self.events.append(("log", msg))

    def sync_pg_host(self):
        return False, None

    def missing_genie_tables(self, *bundle):
        # The main space keeps its no-argument call; every
        # other registered space passes its own bundle key.
        assert bundle != ("genie",), bundle
        return []

    def reconcile_lookup_ids(self):
        return False

    def ontobricks_app_is_current(self):
        return False

    def __getattr__(self, name):
        if name.startswith("_"):
            raise AttributeError(name)
        return lambda *a, **k: None


class TestBindPhaseRunsBeforeAnyDeploy(unittest.TestCase):
    """deploy_all runs every bind step and its plan check
    before its first bundle deploy, and a skip leaves out only
    vector_search. vs_bind used to run in vector_search's own turn, after
    foundation and reference_data had deployed.

    deploy_all.main on dev, with the real deploy_bundle, bind_phase and vs_bind;
    only the workspace, the CLI and the Runner's own steps are fakes.
    """

    ARGV = [
        "--target",
        "dev",
        "--skip-workspace-pre",
        "--skip-validate",
        "--skip-preflight",
        "--skip-destination-probe",
    ]

    def main(self, w=None, cli=None, argv=()):
        import io

        import deploy_all as D

        events: list = []
        self.cli = _EventCli(events, **(cli or {}))
        w = w or FakeW()
        real_vs_bind = V.vs_bind
        fetch = str(D.REPO_ROOT / "scripts" / "fetch_ontobricks_source.py")

        def run(cmd, **kw):
            if cmd[1:2] == [fetch]:
                return subprocess.CompletedProcess(cmd, 0)
            raise AssertionError(f"unexpected subprocess {cmd}")

        cfg = mock.Mock(target="dev", catalog="cat", schema="lakercm_dev")
        sys_argv = ["deploy_all.py", *self.ARGV, *argv]
        with (
            mock.patch.object(sys, "argv", sys_argv),
            mock.patch.dict(os.environ, {D.PINNED_TARGET_ENV: "dev"}),
            mock.patch.object(D, "_assert_cli_supports"),
            mock.patch.object(D, "apply_bundle_state_isolation"),
            mock.patch.object(D, "render_genie_space"),
            mock.patch.object(D, "load_config", return_value=cfg),
            mock.patch.object(
                D, "Runner", side_effect=lambda c, **kw: _FakeRunner(events, w, c, **kw)
            ),
            mock.patch.object(D, "_bundle_summary", return_value=_summary()) as summ,
            mock.patch.object(
                V, "vs_bind", side_effect=lambda **kw: real_vs_bind(**kw, run=self.cli)
            ),
            mock.patch.object(D.subprocess, "run", side_effect=run),
            mock.patch("sys.stdout", new_callable=io.StringIO) as out,
        ):
            try:
                code = D.main()
            except SystemExit as e:
                code = e.code
        self.summary_calls = summ.call_args_list
        return code, events, out.getvalue()

    @staticmethod
    def deploys(events) -> list[str]:
        return [name for kind, name in events if kind == "deploy"]

    @staticmethod
    def dev_order() -> list[str]:
        # What deploy_all deploys on dev here: an optional bundle this tree
        # leaves out (demos, in the release copy) isn't in it.
        dev = [k for k in R.DEPLOY_ORDER if R.BY_KEY[k].deploys_to("dev")]
        return R.in_tree(dev)[0]

    def assert_failed_with_no_deploy(self, code, events, words):
        # First: the deploys themselves (foundation and
        # reference_data), then the text that says so.
        self.assertEqual(self.deploys(events), [])
        self.assertIsInstance(code, str)
        self.assertTrue(code.startswith("vs_bind FAILED (dev): "), code)
        self.assertIn(words, code)
        self.assertTrue(
            code.endswith(
                "No bundle was deployed: deploy_all runs every bind step before "
                "its first bundle deploy."
            ),
            code,
        )

    def test_a_failed_bind_deploys_no_bundle(self):
        for rkey, words in (
            ("policy_endpoint", f"binding {EP_KEY} exited 1"),
            ("payer_policy_index", f"left in state: {EP_KEY}"),
        ):
            with self.subTest(failing=rkey):
                code, events, _ = self.main(cli={"bind_rc": {rkey: 1}})
                self.assert_failed_with_no_deploy(code, events, words)
                self.assertNotIn(PLAN_ARGV, self.cli.argvs)

    def test_a_failed_plan_check_deploys_no_bundle(self):
        for cli, words in (
            (
                {"plan_out": _plan({EP_KEY: "skip", IX_KEY: "update"})},
                f"{IX_KEY} would update",
            ),
            (
                {"plan_out": _plan({EP_KEY: "skip", IX_KEY: "recreate"})},
                f"{IX_KEY} would recreate",
            ),
            ({"plan_out": _plan({EP_KEY: "skip"})}, f"{IX_KEY} isn't in the plan"),
            ({"plan_rc": 1}, "`bundle plan` exited 1"),
            ({"plan_out": "not json {"}, "isn't JSON"),
        ):
            with self.subTest(words=words):
                code, events, _ = self.main(cli=cli)
                self.assert_failed_with_no_deploy(code, events, words)
                self.assertIn(PLAN_ARGV, self.cli.argvs)

    def test_a_refusal_before_any_bind_deploys_no_bundle(self):
        for w, words in (
            (FakeW(index=None), "doesn't exist, while"),
            (
                FakeW(endpoint=dict(_live_endpoint(), endpoint_type="OTHER")),
                "endpoint_type: declared",
            ),
        ):
            with self.subTest(words=words):
                code, events, _ = self.main(w=w)
                self.assert_failed_with_no_deploy(code, events, words)
                self.assertIn("Nothing was bound", code)
                self.assertEqual(self.cli.argvs, [])

    def test_nothing_to_adopt_skips_vector_search_and_every_other_bundle_deploys(self):
        code, events, out = self.main(w=FakeW(endpoint=None, index=None))
        self.assertEqual(code, 0)
        expected = [k for k in self.dev_order() if k != "vector_search"]
        self.assertEqual(self.deploys(events), expected)
        self.assertEqual(self.cli.argvs, [])
        warning = [
            i
            for i, (kind, msg) in enumerate(events)
            if kind == "log" and "vs_bind: dev: skipping the bundle" in msg
        ]
        self.assertEqual(len(warning), 1)
        first_deploy = events.index(("deploy", "foundation"))
        self.assertLess(warning[0], first_deploy)
        # Left out of the loop: its turn never starts.
        self.assertNotIn("bundle: vector_search", out)
        summary = out[out.index("=== deploy_all complete ===") :]
        self.assertIn("skipped: vector_search (see the WARNING above)", summary)
        self.assertNotIn("vector_search", summary.split("bundles:")[1].split("\n")[0])

    def test_a_good_bind_runs_first_and_vector_search_deploys_in_its_turn(self):
        code, events, out = self.main()
        self.assertEqual(code, 0)
        self.assertEqual(self.deploys(events), self.dev_order())
        cli = [i for i, (kind, _) in enumerate(events) if kind == "cli"]
        first_deploy = events.index(("deploy", "foundation"))
        # Both binds and the plan check, once each, all before the first deploy:
        # the pre step in vector_search's turn binds nothing again.
        self.assertEqual(
            self.cli.argvs,
            [
                _bind_argv("policy_endpoint", EP_NAME),
                _bind_argv("payer_policy_index", IX_NAME),
                PLAN_ARGV,
            ],
        )
        self.assertLess(max(cli), first_deploy)
        self.assertIn(
            (
                "log",
                f"vs_bind: dev: bound 2 of 2 (2 bound now, 0 already in state), "
                f"plan unchanged (2 skip): {EP_KEY}, {IX_KEY}",
            ),
            events[:first_deploy],
        )
        self.assertEqual(len(self.summary_calls), 1)

    def test_only_a_bundle_in_the_order_is_bound(self):
        code, events, _ = self.main(argv=["--from", "jobs"])
        self.assertEqual(code, 0)
        self.assertEqual(self.cli.argvs, [])
        self.assertEqual(self.summary_calls, [])
        code, events, _ = self.main(argv=["--only", "vector_search"])
        self.assertEqual(code, 0)
        self.assertEqual(self.deploys(events), ["vector_search"])
        self.assertEqual(len(self.cli.argvs), 3)
        self.assertLess(
            max(i for i, (kind, _) in enumerate(events) if kind == "cli"),
            events.index(("deploy", "vector_search")),
        )

    def test_deploy_bundle_alone_never_binds_or_deploys_vector_search(self):
        # A caller that skips bind_phase gets the fail-closed answer, not a
        # bind in the bundle's own turn.
        import deploy_all as D

        events: list = []
        cli = _EventCli(events)
        real_vs_bind = V.vs_bind
        args = mock.Mock(dry_run=False, skip_validate=True, bind_results=None)
        with (
            mock.patch.object(D, "apply_bundle_state_isolation"),
            mock.patch.object(D, "load_config", return_value=mock.Mock()),
            mock.patch.object(
                D,
                "Runner",
                side_effect=lambda c, **kw: _FakeRunner(events, FakeW(), c, **kw),
            ),
            mock.patch.object(D, "_bundle_summary", return_value=_summary()),
            mock.patch.object(
                V, "vs_bind", side_effect=lambda **kw: real_vs_bind(**kw, run=cli)
            ),
        ):
            with self.assertRaises(SystemExit) as caught:
                D.deploy_bundle(R.BY_KEY["vector_search"], "dev", args)
        self.assertIn("without a bind from bind_phase", str(caught.exception))
        self.assertEqual(events, [])


class TestTrackedConfig(unittest.TestCase):
    """The registry's bind set, the bundle YAML and the old creator agree."""

    @classmethod
    def setUpClass(cls):
        cls.doc = yaml.safe_load(VS_YML.read_text())["resources"]
        cls.ep = cls.doc["vector_search_endpoints"]["policy_endpoint"]
        cls.ix = cls.doc["vector_search_indexes"]["payer_policy_index"]

    def test_vector_search_binds_both_keys_on_each_cd_target(self):
        spec = R.BY_KEY["vector_search"]
        self.assertEqual(spec.bind_step, "vs_bind")
        self.assertIn("vs_bind", spec.pre)
        self.assertEqual(R.VS_BOUND_KEYS, tuple(sorted(KEYS)))
        for target in ("dev", "staging", "prod"):
            with self.subTest(target=target):
                self.assertTrue(spec.deploys_to(target))
                self.assertEqual(spec.bound_keys(target), KEYS)
        self.assertEqual(spec.bound_keys("pv1"), frozenset())

    def test_the_bind_set_is_exactly_what_the_bundle_declares(self):
        declared = {
            f"resources.{rtype}.{key}"
            for rtype, entries in self.doc.items()
            for key in entries
        }
        self.assertEqual(declared, set(R.VS_BOUND_KEYS))

    def test_only_vector_search_has_a_bind_step_and_the_adopt_pass_skips_vs(self):
        import _deploy_lib as L

        self.assertEqual(
            [b.key for b in R.BUNDLES if b.bind_step or b.bound], ["vector_search"]
        )
        self.assertEqual(
            [b.key for b in R.BUNDLES if "vs_bind" in b.pre + b.post], ["vector_search"]
        )
        self.assertNotIn(V.ENDPOINTS, L.Runner._ADOPTABLE_RESOURCE_TYPES)
        self.assertNotIn(V.INDEXES, L.Runner._ADOPTABLE_RESOURCE_TYPES)

    def test_every_declared_field_is_one_vs_bind_compares(self):
        self.assertLessEqual(set(self.ep), V.FIELDS[V.ENDPOINTS])
        self.assertLessEqual(set(self.ix), V.FIELDS[V.INDEXES])
        sync = self.ix["delta_sync_index_spec"]
        self.assertLessEqual(set(sync), V.DELTA_SYNC_FIELDS)
        for column in sync["embedding_source_columns"]:
            self.assertLessEqual(set(column), V.EMBEDDING_SOURCE_FIELDS)

    def test_the_spec_is_create_vector_index_pys(self):
        # create_vector_index.py:114-116 (endpoint) and :423-439 (index) made
        # these objects; the declaration must be what they were created with.
        import create_vector_index as C

        src = (REPO / "scripts" / "create_vector_index.py").read_text()
        self.assertIn("endpoint_type=EndpointType.STANDARD", src)
        self.assertEqual(self.ep["endpoint_type"], "STANDARD")
        self.assertIn('primary_key="policy_id"', src)
        self.assertEqual(self.ix["primary_key"], "policy_id")
        self.assertIn("index_type=VectorIndexType.DELTA_SYNC", src)
        self.assertEqual(self.ix["index_type"], "DELTA_SYNC")
        sync = self.ix["delta_sync_index_spec"]
        self.assertIn("pipeline_type=PipelineType.TRIGGERED", src)
        self.assertEqual(sync["pipeline_type"], "TRIGGERED")
        # Created with these 8 columns, the ones read from each index's UC
        # metadata; not declared, because the Vector Search GET omits them.
        self.assertEqual(C.COLUMNS_TO_SYNC, COLUMNS)
        self.assertNotIn("columns_to_sync", sync)
        self.assertNotIn("embedding_writeback_table", sync)
        # The script set no subtype; HYBRID is the server default all 3 report.
        self.assertNotIn("index_subtype", src)
        self.assertEqual(self.ix["index_subtype"], "HYBRID")
        self.assertEqual(
            sync["embedding_source_columns"],
            [{"name": "content", "embedding_model_endpoint_name": C.EMBEDDING_MODEL}],
        )
        self.assertIn('f"{args.catalog}.{args.schema}.ref_payer_policy"', src)
        self.assertEqual(
            sync["source_table"],
            "${var.catalog}.${var.lakercm_schema}.ref_payer_policy",
        )
        self.assertIn('f"{args.catalog}.{args.schema}.payer_policy_index"', src)
        self.assertEqual(
            self.ix["name"], "${var.catalog}.${var.lakercm_schema}.payer_policy_index"
        )

    def test_names_per_target_come_from_the_existing_variables(self):
        self.assertEqual(self.ep["name"], "${var.vector_search_endpoint}")
        self.assertEqual(
            self.ix["endpoint_name"],
            "${resources.vector_search_endpoints.policy_endpoint.name}",
        )
        shared = REPO / "bundles" / "_shared"
        variables = yaml.safe_load((shared / "variables.yml").read_text())["variables"]
        targets = yaml.safe_load((shared / "targets.yml").read_text())["targets"]
        endpoint = {
            t: (targets[t].get("variables") or {}).get(
                "vector_search_endpoint", variables["vector_search_endpoint"]["default"]
            )
            for t in ("dev", "staging", "prod")
        }
        self.assertEqual(
            endpoint,
            {
                "dev": "lakercm-policy-endpoint-dev",
                "staging": "lakercm-policy-endpoint-staging",
                "prod": "lakercm-policy-endpoint",
            },
        )


if __name__ == "__main__":
    unittest.main()
