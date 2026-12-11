"""Unit tests for the factory preview slots (scripts/factory_preview.py).

  python3 -m pytest scripts/tests/test_factory_preview.py

What they pin, all offline (no workspace call is ever made):
  * refusals: only pv1-pv3 are slots; dev, prod, anything else, a slot the
    launcher didn't lease, any bundle but apps, and a fault outside deploy are
    refused before a client exists.
  * the slot targets (bundles/apps/preview_targets.yml): each slot's names and
    Lakebase branch are its own, and every other value is dev's, so a new dev
    target variable can't silently leave the slots on a default.
  * the Lakebase guards: a slot's branch is a child of dev's branch in dev's
    project, never dev's or prod's branch, endpoint or project.
  * the deploy environment: the GitHub Environment can't override a slot's
    target values, dev's checkpoint group never reaches a slot, and inherited
    credentials and BUNDLE_VAR_* are dropped.
  * grants: read privileges only.
  * the deploy order, and that none of dev's workspace-wide steps run.
  * deploy_all.py refuses a slot target.
"""

from __future__ import annotations

import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

_SCRIPTS_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, _SCRIPTS_DIR)

import export_bundle_vars  # noqa: E402
import factory_preview as fp  # noqa: E402

SLOTS = ("pv1", "pv2", "pv3")
AGENT_SP = "11111111-2222-3333-4444-555555555555"
REVIEWER_SP = "66666666-7777-8888-9999-000000000000"
SLOT_HOST = "ep-slot-pv.database.us-east-1.cloud.databricks.com"
DEV_HOST = "ep-dev.database.us-east-1.cloud.databricks.com"


def _slot(slot="pv1") -> fp.Slot:
    return fp.plan_slot(slot)


class RefusalsTest(unittest.TestCase):
    def test_only_the_three_slots_are_slots(self):
        for slot in SLOTS:
            self.assertEqual(fp.check_slot(slot), slot)
        for bad in (
            "dev",
            "prod",
            "main",
            "pv0",
            "pv4",
            "pv10",
            "",
            "PV1",
            "pv1 ",
            "../pv1",
            "lakercm-pv1",
        ):
            with self.subTest(bad=bad), self.assertRaises(fp.Refused):
                fp.check_slot(bad)

    def test_a_slot_the_launcher_did_not_lease_is_refused(self):
        self.assertEqual(fp.check_slot("pv2", "pv2"), "pv2")
        with self.assertRaises(fp.Refused):
            fp.check_slot("pv1", "pv2")

    def test_only_the_apps_bundle(self):
        fp.check_only(None)
        fp.check_only("apps")
        for bad in (
            "foundation",
            "lakebase",
            "pipelines",
            "jobs",
            "lakebase_sync",
            "genie",
        ):
            with self.subTest(bad=bad), self.assertRaises(fp.Refused):
                fp.check_only(bad)

    def test_refusals_happen_before_any_workspace_client_exists(self):
        boom = mock.Mock(side_effect=AssertionError("a WorkspaceClient was built"))
        cases = [
            ["deploy", "dev"],
            ["deploy", "prod"],
            ["destroy", "dev"],
            ["status", "main"],
            ["deploy", "pv4"],
            ["deploy", "pv1", "--only", "foundation"],
            ["status", "pv1", "--fault", "startup"],
            ["stop", "pv1", "--fault", "none"],
            ["regrant", "dev"],
            ["regrant", "prod"],
            ["regrant", "pv1", "--fault", "none"],
        ]
        with (
            mock.patch("databricks.sdk.WorkspaceClient", boom),
            mock.patch.dict(os.environ, {"FACTORY_PREVIEW_SLOT": ""}),
        ):
            for argv in cases:
                with self.subTest(argv=argv):
                    self.assertEqual(fp.main(argv), 2)
            with mock.patch.dict(os.environ, {"FACTORY_PREVIEW_SLOT": "pv2"}):
                self.assertEqual(fp.main(["deploy", "pv1"]), 2)
        boom.assert_not_called()


class SlotTargetsTest(unittest.TestCase):
    """The pvN targets in bundles/apps/databricks.yml against dev's in _shared/targets.yml."""

    # The only dev target variables a slot sets differently, and why.
    SLOT_OWN = {
        "name_suffix",  # its own MLflow experiment and logged-model names
        "app_name",
        "agent_app_name",
        "lakebase_branch_id",  # its own Lakebase branch
        "checkpoint_group_name",  # dev's checkpoint group: never a slot's
    }

    def setUp(self):
        self.dev = fp.target_vars(fp.SHARED_TARGETS, "dev")
        self.prod = fp.target_vars(fp.SHARED_TARGETS, "prod")
        self.doc = fp._yaml(fp.PREVIEW_TARGETS)

    def test_each_slot_has_its_own_names_and_branch(self):
        for slot in SLOTS:
            v = fp.target_vars(fp.PREVIEW_TARGETS, slot)
            with self.subTest(slot=slot):
                self.assertEqual(v["app_name"], f"lakercm-{slot}")
                self.assertEqual(v["agent_app_name"], f"lakercm-agent-{slot}")
                self.assertEqual(v["lakebase_branch_id"], slot)
                self.assertEqual(v["name_suffix"], f"_{slot}")
                # The slot reviewer's ingest poll is off by config too, not
                # only by its app name (its SP can't run dev's ingest job).
                self.assertEqual(v["ingest_poll_seconds"], "0")
                self.assertNotIn("checkpoint_group_name", v)
                self.assertNotIn("checkpoint_role_name", v)

    def test_every_other_dev_value_is_dev_s(self):
        for slot in SLOTS:
            v = fp.target_vars(fp.PREVIEW_TARGETS, slot)
            for name, value in self.dev.items():
                if name in self.SLOT_OWN:
                    continue
                with self.subTest(slot=slot, name=name):
                    self.assertEqual(
                        v.get(name), value, f"{slot} must use dev's {name}"
                    )

    def test_names_dev_derives_from_its_target_are_dev_s(self):
        # dev doesn't set these; it gets them from defaults that use the
        # target name or dev's name_suffix, which a slot doesn't share.
        suffix = self.dev["name_suffix"]
        for slot in SLOTS:
            v = fp.target_vars(fp.PREVIEW_TARGETS, slot)
            with self.subTest(slot=slot):
                self.assertEqual(
                    v["medical_documents_pipeline_name"],
                    "lakercm-documents-pipeline-dev",
                )
                self.assertEqual(
                    v["analytics_pipeline_name"], "lakercm-analytics-pipeline-dev"
                )
                # dev's ingest job, which the slot reviewer looks up and can't
                # run (no grant; uploads 403 and the ingest poll is off there).
                self.assertEqual(
                    v["documents_refresh_job_name"],
                    f"lakercm-documents-refresh{suffix}",
                )
                self.assertEqual(
                    v["ontobricks_registry_schema"], f"ontobricks_registry{suffix}"
                )

    def test_slot_state_is_per_slot_and_nothing_is_development_mode(self):
        for slot in SLOTS:
            t = self.doc["targets"][slot]
            with self.subTest(slot=slot):
                self.assertNotIn("mode", t)
                self.assertNotIn("default", t)
                self.assertIn("${bundle.target}", t["workspace"]["root_path"])
                self.assertEqual(t["presets"]["trigger_pause_status"], "PAUSED")
                self.assertNotIn("resources", t)

    def test_slots_exist_in_the_apps_bundle_only(self):
        # ...and in the slots' own experiment bundle, which
        # deploy runs first and destroy never touches (test_slot_experiments).
        self.assertEqual(fp.PREVIEW_TARGETS, fp.APPS_DIR / "databricks.yml")
        self.assertEqual(sorted(self.doc["targets"]), list(SLOTS))
        shared = fp._yaml(fp.SHARED_TARGETS)["targets"]
        self.assertFalse([t for t in shared if fp.SLOT_RE.match(t)])
        slot_experiments = fp.SLOT_EXPERIMENT_DIR / "databricks.yml"
        self.assertEqual(sorted(fp._yaml(slot_experiments)["targets"]), list(SLOTS))
        bundles = fp.REPO_ROOT / "bundles"
        for path in bundles.rglob("*.yml"):
            if path in (fp.PREVIEW_TARGETS, slot_experiments):
                continue
            targets = (fp._yaml(path) or {}).get("targets") or {}
            with self.subTest(path=str(path.relative_to(bundles))):
                self.assertFalse([t for t in targets if fp.SLOT_RE.match(str(t))])

    def test_the_plan_is_dev_s_project_never_its_branch(self):
        for slot in SLOTS:
            s = fp.plan_slot(slot)
            with self.subTest(slot=slot):
                self.assertEqual(s.project_id, self.dev["lakebase_project_id"])
                self.assertNotEqual(s.project_id, self.prod["lakebase_project_id"])
                self.assertEqual(s.source_branch_id, self.dev["lakebase_branch_id"])
                self.assertEqual(s.branch, f"projects/{s.project_id}/branches/{slot}")
                self.assertNotEqual(s.branch, s.source_branch)


class LakebaseGuardsTest(unittest.TestCase):
    def _plan(self, **over):
        base = dict(
            slot="pv1",
            reviewer_app="lakercm-pv1",
            agent_app="lakercm-agent-pv1",
            project_id="lakercm-dev",
            branch_id="pv1",
            source_branch_id="production",
        )
        base.update(over)
        return fp.Slot(**base)

    def _check(self, s):
        fp.check_plan(
            s,
            dev_project="lakercm-dev",
            prod_project="lakercm",
            prod_branch="production",
        )

    def test_the_slot_plan_passes(self):
        self._check(self._plan())

    def test_dev_s_or_prod_s_branch_project_or_apps_are_refused(self):
        for over in (
            {"branch_id": "production"},
            {"branch_id": "dev"},
            {"branch_id": "pv2"},
            {"project_id": "lakercm"},
            {"project_id": "other"},
            {"reviewer_app": "lakercm-dev"},
            {"agent_app": "lakercm-agent"},
            {"source_branch_id": ""},
        ):
            with self.subTest(over=over), self.assertRaises(fp.Refused):
                self._check(self._plan(**over))

    def test_reserved_branch_ids_are_refused_even_as_a_slot_name(self):
        s = self._plan(slot="pv1", branch_id="main")
        with self.assertRaises(fp.Refused):
            self._check(s)

    def test_only_an_endpoint_on_the_slot_branch(self):
        s = _slot("pv1")
        ok = f"projects/{s.project_id}/branches/pv1/endpoints/primary"
        self.assertEqual(fp.check_endpoint(s, ok), "primary")
        for bad in (
            f"projects/{s.project_id}/branches/{s.source_branch_id}/endpoints/primary",
            "projects/lakercm/branches/production/endpoints/primary",
            f"projects/{s.project_id}/branches/pv2/endpoints/primary",
            f"projects/{s.project_id}/branches/pv1/endpoints/",
            f"projects/{s.project_id}/branches/pv1/endpoints/x/../../production",
        ):
            with self.subTest(bad=bad), self.assertRaises(fp.Refused):
                fp.check_endpoint(s, bad)

    def test_only_the_slot_s_own_child_of_dev_s_branch(self):
        s = _slot("pv1")

        def branch(**status):
            base = dict(
                default=False, is_protected=False, source_branch=s.source_branch
            )
            base.update(status)
            return SimpleNamespace(name=s.branch, status=SimpleNamespace(**base))

        fp.check_branch(s, branch())
        # The create call's own answer may leave the source out.
        fp.check_branch(s, branch(source_branch=None), created=True)
        for bad in (
            branch(default=True),
            branch(is_protected=True),
            branch(source_branch=f"projects/{s.project_id}/branches/pv2"),
            SimpleNamespace(name=s.source_branch, status=None),
            # Lineage unknown: refused, as one from elsewhere.
            branch(source_branch=None),
            branch(source_branch=""),
            SimpleNamespace(name=s.branch, status=None),
        ):
            with self.subTest(bad=bad), self.assertRaises(fp.Refused):
                fp.check_branch(s, bad)

    def test_the_resolved_config_must_be_the_slot_s(self):
        s = _slot("pv1")

        def cfg(**over):
            base = dict(
                target="pv1",
                reviewer_app_name="lakercm-pv1",
                agent_app_name="lakercm-agent-pv1",
                project_id=s.project_id,
                branch_id="pv1",
                endpoint_name=f"{s.branch}/endpoints/primary",
                pg_host=SLOT_HOST,
                checkpoint_role_name=AGENT_SP,
                checkpoint_group_name="",
            )
            base.update(over)
            return SimpleNamespace(**base)

        roles = ("lakercm-checkpoint-runtime-dev", "lakercm-checkpoint-runtime")
        fp.check_config(cfg(), s, slot_host=SLOT_HOST, dev_checkpoint_roles=roles)
        fp.check_config(
            cfg(checkpoint_role_name="PENDING"),
            s,
            slot_host=SLOT_HOST,
            dev_checkpoint_roles=roles,
        )
        for over in (
            {"target": "dev"},
            {"reviewer_app_name": "lakercm-dev"},
            {"agent_app_name": "lakercm-agent-dev"},
            {"branch_id": "production"},
            {"project_id": "lakercm"},
            {
                "endpoint_name": f"projects/{s.project_id}/branches/production/endpoints/primary"
            },
            {"checkpoint_role_name": "lakercm-checkpoint-runtime-dev"},
            {"checkpoint_role_name": "lakercm-checkpoint-runtime"},
            {"checkpoint_group_name": "lakercm-checkpoint-runtime-dev"},
        ):
            with self.subTest(over=over), self.assertRaises(fp.Refused):
                fp.check_config(
                    cfg(**over), s, slot_host=SLOT_HOST, dev_checkpoint_roles=roles
                )

    def _host_cfg(self, s, pg_host):
        return SimpleNamespace(
            target=s.slot,
            reviewer_app_name=s.reviewer_app,
            agent_app_name=s.agent_app,
            project_id=s.project_id,
            branch_id=s.branch_id,
            endpoint_name=f"{s.branch}/endpoints/primary",
            pg_host=pg_host,
            checkpoint_role_name=AGENT_SP,
            checkpoint_group_name="",
        )

    def test_deploy_needs_pghost_to_be_the_slot_endpoint_s_host(self):
        """The reviewer's boot migration connects to PGHOST as a superuser member."""
        s = _slot("pv1")
        dev = (DEV_HOST,)
        # The slot endpoint's host, as the API reported it: passes.
        fp.check_config(self._host_cfg(s, SLOT_HOST), s, slot_host=SLOT_HOST)
        fp.check_config(
            self._host_cfg(s, SLOT_HOST), s, slot_host=SLOT_HOST, dev_hosts=dev
        )
        for pg_host, slot_host, why in (
            (DEV_HOST, SLOT_HOST, "dev's host"),
            (DEV_HOST.upper(), SLOT_HOST, "dev's host, another case"),
            (DEV_HOST, DEV_HOST, "dev's host from the API too"),
            (DEV_HOST + ".", DEV_HOST + ".", "dev's host, trailing dot"),
            ("", SLOT_HOST, "empty PGHOST"),
            ("PENDING", SLOT_HOST, "unresolved PGHOST"),
            ("", "", "no host anywhere"),
            ("PENDING", "", "the endpoint reported no host"),
            ("PENDING", "PENDING", "PENDING from the API"),
            ("ep-other.example.com", SLOT_HOST, "another host"),
            (SLOT_HOST + " ", SLOT_HOST, "not exactly the slot's"),
        ):
            with self.subTest(why=why), self.assertRaises(fp.Refused):
                fp.check_config(
                    self._host_cfg(s, pg_host), s, slot_host=slot_host, dev_hosts=dev
                )
        # require_host is the default: a caller that forgets it is held to deploy's rule.
        with self.assertRaises(fp.Refused):
            fp.check_config(self._host_cfg(s, "PENDING"), s, slot_host="")

    def test_validate_and_destroy_allow_pending_only_before_the_endpoint_has_a_host(
        self,
    ):
        s = _slot("pv2")
        dev = (DEV_HOST,)

        def check(pg_host, slot_host):
            fp.check_config(
                self._host_cfg(s, pg_host),
                s,
                slot_host=slot_host,
                require_host=False,
                dev_hosts=dev,
            )

        check("PENDING", "")
        check(SLOT_HOST, SLOT_HOST)
        for pg_host, slot_host in (
            (DEV_HOST, ""),
            ("", ""),
            (DEV_HOST, SLOT_HOST),
            ("PENDING", SLOT_HOST),
            (DEV_HOST, DEV_HOST),
        ):
            with (
                self.subTest(pg_host=pg_host, slot_host=slot_host),
                self.assertRaises(fp.Refused),
            ):
                check(pg_host, slot_host)

    def test_dev_s_host_comes_from_the_dev_environment(self):
        self.assertEqual(
            fp.dev_pg_hosts({"LAKEBASE_PG_HOST": DEV_HOST, "CATALOG": "c"}),
            (DEV_HOST,),
        )
        self.assertEqual(fp.dev_pg_hosts({"LAKEBASE_PG_HOST": ""}), ())
        # The .env.example placeholder, before dev's first deploy, isn't a host.
        for placeholder in ("PENDING", "pending", " PENDING "):
            with self.subTest(placeholder=placeholder):
                self.assertEqual(fp.dev_pg_hosts({"LAKEBASE_PG_HOST": placeholder}), ())

    def test_dev_s_pending_placeholder_denies_nothing(self):
        """With dev's LAKEBASE_PG_HOST=PENDING, an
        empty slot's validate was refused as "dev's host"."""
        s = _slot("pv1")
        dev = ("PENDING",)  # straight to check_config, past dev_pg_hosts' filter

        def check(pg_host, slot_host, require_host):
            fp.check_config(
                self._host_cfg(s, pg_host),
                s,
                slot_host=slot_host,
                require_host=require_host,
                dev_hosts=dev,
            )

        check("PENDING", "", False)  # an empty slot's validate or destroy
        check(SLOT_HOST, SLOT_HOST, False)
        check(SLOT_HOST, SLOT_HOST, True)
        # A deploy still refuses an unresolved host.
        for pg_host, slot_host in (("PENDING", ""), ("PENDING", SLOT_HOST)):
            with (
                self.subTest(pg_host=pg_host, slot_host=slot_host),
                self.assertRaises(fp.Refused),
            ):
                check(pg_host, slot_host, True)

    def test_configure_with_dev_s_placeholder_validates_an_empty_slot(self):
        """The end-to-end case through _configure: validate passes,
        deploy refuses."""
        s = _slot("pv1")
        gh = {"LAKEBASE_PG_HOST": "PENDING"}
        cfg = self._host_cfg(s, "PENDING")
        with (
            mock.patch.dict(os.environ),
            mock.patch.object(fp, "slot_environment", return_value={}),
            mock.patch("_deploy_lib.load_config", return_value=cfg),
            mock.patch("_deploy_lib._bundle_summary", return_value={}),
            mock.patch("_deploy_lib._vars", return_value={}),
        ):
            got, _ = fp._configure(s, gh, {}, None, slot_host="", require_host=False)
            self.assertIs(got, cfg)
            with self.assertRaises(fp.Refused):
                fp._configure(s, gh, {}, None, slot_host="", require_host=True)

    def test_configure_refuses_a_resolved_host_that_is_not_the_slot_s(self):
        """The guard sees the bundle's resolved value, so an override that beats
        BUNDLE_VAR_lakebase_pg_host (variable-overrides.json, a target value)
        refuses the deploy before anything is rolled."""
        s = _slot("pv1")
        gh = {"LAKEBASE_PG_HOST": DEV_HOST}
        for resolved_host, slot_host, ok in (
            (SLOT_HOST, SLOT_HOST, True),
            (DEV_HOST, SLOT_HOST, False),
            # Only the dev Environment's LAKEBASE_PG_HOST can refuse this one.
            (DEV_HOST, DEV_HOST, False),
        ):
            cfg = self._host_cfg(s, resolved_host)
            with (
                self.subTest(resolved_host=resolved_host, slot_host=slot_host),
                mock.patch.dict(os.environ),
                mock.patch.object(fp, "slot_environment", return_value={}),
                mock.patch("_deploy_lib.load_config", return_value=cfg),
                mock.patch("_deploy_lib._bundle_summary", return_value={}) as summary,
                mock.patch("_deploy_lib._vars", return_value={}),
            ):
                kw = dict(slot_host=slot_host, require_host=True)
                if ok:
                    self.assertIs(fp._configure(s, gh, {}, None, **kw)[0], cfg)
                else:
                    with self.assertRaises(fp.Refused):
                        fp._configure(s, gh, {}, None, **kw)
                    summary.assert_not_called()

    def test_dev_s_checkpoint_groups_are_known_to_the_guard(self):
        roles = fp._dev_checkpoint_roles()
        self.assertIn(
            fp.target_vars(fp.SHARED_TARGETS, "dev")["checkpoint_group_name"], roles
        )


class WorkspaceGuardTest(unittest.TestCase):
    def test_the_profile_must_be_dev_s_workspace(self):
        gh = {"DATABRICKS_HOST": "https://dev.cloud.databricks.com/"}
        self.assertEqual(
            fp.check_workspace("https://DEV.cloud.databricks.com", gh),
            "https://dev.cloud.databricks.com/",
        )
        with self.assertRaises(fp.Refused):
            fp.check_workspace("https://prod.cloud.databricks.com", gh)
        with self.assertRaises(fp.Refused):
            fp.check_workspace("https://dev.cloud.databricks.com", {})

    def test_workspace_host_wins_over_its_alias(self):
        gh = {
            "WORKSPACE_HOST": "https://a.cloud.databricks.com",
            "DATABRICKS_HOST": "https://b",
        }
        fp.check_workspace("https://a.cloud.databricks.com", gh)

    def test_a_profile_without_a_login_is_a_clear_refusal(self):
        env = {
            "DATABRICKS_CONFIG_PROFILE": "dev-profile",
            "FACTORY_GITHUB_VARS": '{"DATABRICKS_HOST": "https://dev"}',
        }
        no_login = mock.Mock(side_effect=ValueError("default auth: cannot configure"))
        with (
            mock.patch.dict(os.environ, env),
            mock.patch("databricks.sdk.WorkspaceClient", no_login),
        ):
            with self.assertRaises(fp.Refused) as ctx:
                fp._context()
        self.assertIn("databricks auth login --profile dev-profile", str(ctx.exception))

    def test_missing_launcher_inputs_are_refused(self):
        for env in (
            {"DATABRICKS_CONFIG_PROFILE": "", "FACTORY_GITHUB_VARS": '{"A": "b"}'},
            {"DATABRICKS_CONFIG_PROFILE": "p", "FACTORY_GITHUB_VARS": ""},
            {"DATABRICKS_CONFIG_PROFILE": "p", "FACTORY_GITHUB_VARS": "not json"},
        ):
            with self.subTest(env=env), mock.patch.dict(os.environ, env):
                with self.assertRaises(fp.Refused):
                    fp._context()


class FaultTest(unittest.TestCase):
    def setUp(self):
        self.dir = Path(tempfile.mkdtemp())

    def test_no_flag_and_no_file_is_no_fault(self):
        self.assertEqual(fp.resolve_fault(None, "pv3", self.dir), (None, None))

    def test_the_flag_wins(self):
        (self.dir / "pv3.fault").write_text("startup\n")
        self.assertEqual(
            fp.resolve_fault("checkpointer_init", "pv3", self.dir),
            ("checkpointer_init", None),
        )

    def test_the_slot_s_file(self):
        (self.dir / "pv3.fault").write_text("startup\n")
        value, source = fp.resolve_fault(None, "pv3", self.dir)
        self.assertEqual(value, "startup")
        self.assertEqual(source, self.dir / "pv3.fault")
        self.assertEqual(fp.resolve_fault(None, "pv1", self.dir), (None, None))

    def test_an_unknown_value_is_refused(self):
        for bad in (
            "drop_tables",
            "Startup",
            "startup\nnone",
            "checkpointer_init;startup",
            "",
        ):
            with self.subTest(bad=bad):
                (self.dir / "pv3.fault").write_text(bad)
                with self.assertRaises(fp.Refused):
                    fp.resolve_fault(None, "pv3", self.dir)

    def test_another_slot_s_file_is_logged_and_left_alone(self):
        (self.dir / "pv1.fault").write_text("startup")
        with mock.patch.object(fp, "log") as log:
            self.assertEqual(fp.resolve_fault(None, "pv3", self.dir), (None, None))
        self.assertTrue((self.dir / "pv1.fault").exists())
        self.assertTrue(
            any(
                "ignoring" in c.args[0] and "pv1.fault" in c.args[0]
                for c in log.call_args_list
            )
        )

    def _deploy_until_context(self, d, refuse_in_context=True):
        """Run do_deploy with the fault dir `d` until _context, which refuses."""
        with (
            mock.patch.object(fp, "FAULT_DIR", d),
            mock.patch.object(
                fp, "_context", side_effect=fp.Refused("stop at _context")
            ) as ctx,
        ):
            with self.assertRaises(fp.Refused):
                fp.do_deploy(_slot("pv3"), SimpleNamespace(fault=None))
        return ctx

    def test_the_deploy_deletes_the_file_before_it_does_anything_else(self):
        (self.dir / "pv3.fault").write_text("checkpointer_init\n")
        (self.dir / "pv1.fault").write_text("startup")
        ctx = self._deploy_until_context(self.dir)
        ctx.assert_called_once()
        self.assertFalse((self.dir / "pv3.fault").exists())
        self.assertTrue((self.dir / "pv1.fault").exists())

    def test_a_bad_value_refuses_before_the_workspace_is_touched(self):
        (self.dir / "pv3.fault").write_text("drop_tables")
        ctx = self._deploy_until_context(self.dir)
        ctx.assert_not_called()


class WarehouseFaultTest(unittest.TestCase):
    """Warehouse fault file cases."""

    def setUp(self):
        self.dir = Path(tempfile.mkdtemp())

    def _resolve(self, slot="pv3"):
        return fp.resolve_warehouse_fault(slot, self.dir)

    def test_no_file_is_no_fault(self):
        self.assertEqual(self._resolve(), (None, None))

    def test_the_slot_s_file_exactly_none_or_slow(self):
        for value in ("slow", "none", "slow\n", "  none  "):
            with self.subTest(value=value):
                (self.dir / "pv3.warehouse-fault").write_text(value)
                self.assertEqual(
                    self._resolve(),
                    (value.strip(), self.dir / "pv3.warehouse-fault"),
                )
        self.assertEqual(fp.WAREHOUSE_FAULTS, ("none", "slow"))

    def test_anything_else_is_refused(self):
        for bad in ("SLOW", "slow\nnone", "slow;none", "fast", "startup", ""):
            with self.subTest(bad=bad):
                (self.dir / "pv3.warehouse-fault").write_text(bad)
                with self.assertRaises(fp.Refused):
                    self._resolve()

    def test_another_slot_s_file_is_logged_and_left_alone(self):
        (self.dir / "pv1.warehouse-fault").write_text("slow")
        with mock.patch.object(fp, "log") as log:
            self.assertEqual(self._resolve("pv3"), (None, None))
        self.assertTrue((self.dir / "pv1.warehouse-fault").exists())
        lines = [c.args[0] for c in log.call_args_list]
        self.assertTrue(
            any("ignoring" in m and "pv1.warehouse-fault" in m for m in lines), lines
        )

    def test_neither_file_arms_the_other_switch(self):
        # (f): the agent's file is never read as the warehouse's, or back.
        (self.dir / "pv3.fault").write_text("startup")
        self.assertEqual(self._resolve(), (None, None))
        (self.dir / "pv3.fault").unlink()
        (self.dir / "pv3.warehouse-fault").write_text("slow")
        self.assertEqual(fp.resolve_fault(None, "pv3", self.dir), (None, None))
        # A value one switch takes is refused by the other's file.
        (self.dir / "pv3.warehouse-fault").write_text("startup")
        with self.assertRaises(fp.Refused):
            self._resolve()
        (self.dir / "pv3.warehouse-fault").unlink()
        (self.dir / "pv3.fault").write_text("slow")
        with self.assertRaises(fp.Refused):
            fp.resolve_fault(None, "pv3", self.dir)

    def test_each_resolver_logs_only_its_own_switch_s_files(self):
        (self.dir / "pv3.fault").write_text("startup")
        (self.dir / "pv3.warehouse-fault").write_text("slow")
        with mock.patch.object(fp, "log") as log:
            fp.resolve_fault(None, "pv3", self.dir)
            self._resolve()
        self.assertEqual(log.call_args_list, [], "the slot's own files are read")

    def _deploy(self, configure=None):
        """do_deploy on pv3 with self.dir, stopping in _configure (or _context)."""
        seen = {}

        def stop_in_configure(slot, gh, runtime, fault, **kw):
            seen.update(kw, fault=fault)
            raise RuntimeError("stop here")

        s = _slot("pv3")
        ops = mock.Mock()
        ops.ensure_endpoint.return_value = SimpleNamespace(
            name=f"{s.branch}/endpoints/primary"
        )
        ops.ensure_app.return_value = AGENT_SP
        with (
            mock.patch.object(fp, "FAULT_DIR", self.dir),
            mock.patch.object(fp, "_context", return_value=(mock.Mock(), {})) as ctx,
            mock.patch.object(fp, "slot_environment") as env,
            mock.patch.object(fp, "SlotOps", return_value=ops),
            mock.patch.object(
                fp, "_configure", side_effect=configure or stop_in_configure
            ),
            mock.patch.object(fp, "build_frontend"),
            mock.patch.object(fp, "log") as log,
        ):
            with self.assertRaises((RuntimeError, fp.Refused)):
                fp.do_deploy(s, SimpleNamespace(fault=None))
        return seen, ctx, env, [c.args[0] for c in log.call_args_list]

    def test_the_deploy_logs_and_consumes_the_file_before_anything_else(self):
        (self.dir / "pv3.warehouse-fault").write_text("slow\n")
        (self.dir / "pv1.warehouse-fault").write_text("slow")
        seen, ctx, env, lines = self._deploy()
        path = self.dir / "pv3.warehouse-fault"
        self.assertIn(f"preview warehouse fault: slow (from {path})", lines)
        self.assertFalse(path.exists(), "the fault is still armed")
        self.assertTrue((self.dir / "pv1.warehouse-fault").exists())
        # The value reaches the early refusal pass and the real configuration.
        self.assertEqual(env.call_args.args[6], "slow")
        self.assertEqual(seen["warehouse_fault"], "slow")
        self.assertIsNone(seen["fault"])

    def test_a_bad_value_refuses_before_anything_runs_or_is_consumed(self):
        (self.dir / "pv3.warehouse-fault").write_text("drop_tables")
        (self.dir / "pv3.fault").write_text("startup")
        _, ctx, env, _ = self._deploy()
        ctx.assert_not_called()
        env.assert_not_called()
        # Neither file was consumed by a deploy that refused at the first step.
        self.assertTrue((self.dir / "pv3.warehouse-fault").exists())
        self.assertTrue((self.dir / "pv3.fault").exists())

    def test_validate_reads_the_file_and_leaves_it(self):
        (self.dir / "pv3.warehouse-fault").write_text("slow")
        seen = {}

        def configure(slot, gh, runtime, fault, **kw):
            seen.update(kw)
            raise RuntimeError("stop here")

        ops = mock.Mock()
        ops.find_branch.return_value = None
        with (
            mock.patch.object(fp, "FAULT_DIR", self.dir),
            mock.patch.object(fp, "_context", return_value=(mock.Mock(), {})),
            mock.patch.object(fp, "SlotOps", return_value=ops),
            mock.patch.object(fp, "_live", return_value=("", "", {})),
            mock.patch.object(fp, "_configure", side_effect=configure),
        ):
            with self.assertRaises(RuntimeError):
                fp.do_validate(_slot("pv3"), SimpleNamespace(fault=None))
        self.assertEqual(seen["warehouse_fault"], "slow")
        self.assertTrue((self.dir / "pv3.warehouse-fault").exists())

    @unittest.skipUnless(
        (fp.REPO_ROOT / ".git").exists(), "not a git checkout (the release copy)"
    )
    def test_the_fault_files_can_t_be_committed(self):
        # (a): FAULT_DIR is gitignored, so neither switch's file is committable.
        rel = fp.FAULT_DIR.relative_to(fp.REPO_ROOT)
        for name in ("pv1.fault", "pv1.warehouse-fault"):
            with self.subTest(name=name):
                done = subprocess.run(
                    ["git", "check-ignore", "-q", str(rel / name)],
                    cwd=fp.REPO_ROOT,
                )
                self.assertEqual(done.returncode, 0, f"{rel / name} isn't ignored")


class EnvironmentTest(unittest.TestCase):
    def setUp(self):
        self.variables = export_bundle_vars.load_bundle_variables()
        self.slot_vars = fp.target_vars(fp.PREVIEW_TARGETS, "pv1")
        self.github = {
            "DATABRICKS_HOST": "https://dev.cloud.databricks.com",
            "CATALOG": "dev_catalog",
            "LAKERCM_SCHEMA": "lakercm_dev",
            "USER_EMAIL": "owner@example.com",
            # dev's values for things a slot owns: none may reach the slot.
            "APP_NAME": "lakercm-dev",
            "LAKEBASE_BRANCH_ID": "production",
            "LAKEBASE_PG_HOST": "dev-host",
            "AGENT_SP_CLIENT_ID": "dev-agent",
            "REVIEWER_SP_CLIENT_ID": "dev-reviewer",
            "CHECKPOINT_ROLE_NAME": "lakercm-checkpoint-runtime-dev",
            "CHECKPOINT_GROUP_ID": "123",
            "CHECKPOINT_GROUP_NAME": "lakercm-checkpoint-runtime-dev",
            "NOT_A_BUNDLE_VAR": "x",
        }
        self.runtime = fp.runtime_vars(
            "slot-host", "primary", {"agent": AGENT_SP, "reviewer": REVIEWER_SP}
        )

    def _env(self, base=None, fault=None, variables=None, warehouse_fault=None):
        return fp.slot_environment(
            base or {},
            self.github,
            self.slot_vars,
            self.runtime,
            variables or self.variables,
            fault,
            warehouse_fault,
        )

    def test_the_warehouse_fault_comes_only_from_this_deploy_s_file(self):
        self.assertIn("reviewer_preview_fault", self.variables)
        # A value in the dev Environment never reaches a slot.
        self.github["REVIEWER_PREVIEW_FAULT"] = "slow"
        self.assertNotIn("BUNDLE_VAR_reviewer_preview_fault", self._env())
        env = self._env(warehouse_fault="slow")
        self.assertEqual(env["BUNDLE_VAR_reviewer_preview_fault"], "slow")
        self.assertEqual(
            self._env(warehouse_fault="none")["BUNDLE_VAR_reviewer_preview_fault"],
            "none",
        )
        # Neither switch sets the other's variable.
        self.assertNotIn("BUNDLE_VAR_agent_preview_fault", env)
        env = self._env(fault="startup")
        self.assertNotIn("BUNDLE_VAR_reviewer_preview_fault", env)

    def test_the_agent_fault_comes_only_from_this_deploy_s_fault_file(self):
        # (a) a value in the dev Environment never reaches a
        # slot, with or without the other switch armed.
        self.assertIn("agent_preview_fault", self.variables)
        self.github["AGENT_PREVIEW_FAULT"] = "startup"
        self.assertNotIn("BUNDLE_VAR_agent_preview_fault", self._env())
        self.assertNotIn(
            "BUNDLE_VAR_agent_preview_fault", self._env(warehouse_fault="slow")
        )
        # (b) This deploy's <slot>.fault value still arms it, and wins over
        # the Environment's.
        for value in fp.FAULTS:
            with self.subTest(value=value):
                env = self._env(fault=value)
                self.assertEqual(env["BUNDLE_VAR_agent_preview_fault"], value)

    def test_neither_switch_sets_the_other_s_variable_from_the_environment(self):
        # (c) Both Environment values set: each switch's variable comes only
        # from its own file, and arming one never sets the other.
        self.github["AGENT_PREVIEW_FAULT"] = "startup"
        self.github["REVIEWER_PREVIEW_FAULT"] = "slow"
        env = self._env(fault="checkpointer_init")
        self.assertEqual(env["BUNDLE_VAR_agent_preview_fault"], "checkpointer_init")
        self.assertNotIn("BUNDLE_VAR_reviewer_preview_fault", env)
        env = self._env(warehouse_fault="none")
        self.assertEqual(env["BUNDLE_VAR_reviewer_preview_fault"], "none")
        self.assertNotIn("BUNDLE_VAR_agent_preview_fault", env)
        env = self._env(fault="none", warehouse_fault="slow")
        self.assertEqual(env["BUNDLE_VAR_agent_preview_fault"], "none")
        self.assertEqual(env["BUNDLE_VAR_reviewer_preview_fault"], "slow")

    def test_a_warehouse_fault_needs_its_variable(self):
        without = {
            k: v for k, v in self.variables.items() if k != "reviewer_preview_fault"
        }
        with self.assertRaises(fp.Refused):
            self._env(warehouse_fault="slow", variables=without)

    def test_dev_values_for_slot_owned_vars_never_reach_the_slot(self):
        env = self._env()
        self.assertNotIn("BUNDLE_VAR_app_name", env)
        self.assertNotIn("BUNDLE_VAR_lakebase_branch_id", env)
        self.assertEqual(env["BUNDLE_VAR_checkpoint_group_id"], fp.PENDING)
        self.assertNotIn("BUNDLE_VAR_checkpoint_group_name", env)
        self.assertEqual(env["BUNDLE_VAR_lakebase_pg_host"], "slot-host")
        self.assertEqual(env["BUNDLE_VAR_lakebase_endpoint_id"], "primary")
        self.assertEqual(env["BUNDLE_VAR_agent_sp_client_id"], AGENT_SP)
        self.assertEqual(env["BUNDLE_VAR_reviewer_sp_client_id"], REVIEWER_SP)
        self.assertEqual(env["BUNDLE_VAR_checkpoint_role_name"], AGENT_SP)

    def test_dev_s_data_plane_comes_through(self):
        env = self._env()
        self.assertEqual(env["BUNDLE_VAR_catalog"], "dev_catalog")
        self.assertEqual(env["BUNDLE_VAR_lakercm_schema"], "lakercm_dev")
        self.assertEqual(
            env["BUNDLE_VAR_workspace_host"], "https://dev.cloud.databricks.com"
        )
        self.assertNotIn("BUNDLE_VAR_not_a_bundle_var", env)

    def test_inherited_bundle_vars_and_credentials_are_dropped(self):
        base = {
            "PATH": "/usr/bin",
            "DATABRICKS_CONFIG_PROFILE": "dev-profile",
            "BUNDLE_VAR_app_name": "lakercm",
            "BUNDLE_VAR_lakebase_project_id": "lakercm",
            "DATABRICKS_TOKEN": "t",
            "DATABRICKS_HOST": "https://prod",
            "DATABRICKS_CLIENT_ID": "c",
            "DATABRICKS_CLIENT_SECRET": "s",
            "GH_TOKEN": "g",
        }
        env = self._env(base=base)
        self.assertEqual(env["PATH"], "/usr/bin")
        self.assertEqual(env["DATABRICKS_CONFIG_PROFILE"], "dev-profile")
        for k in (
            "BUNDLE_VAR_app_name",
            "BUNDLE_VAR_lakebase_project_id",
            *fp.CREDENTIAL_ENV,
        ):
            self.assertNotIn(k, env)

    def test_a_fault_needs_w2_s_variable(self):
        self.assertNotIn("BUNDLE_VAR_agent_preview_fault", self._env())
        without = {
            k: v for k, v in self.variables.items() if k != "agent_preview_fault"
        }
        with self.assertRaises(fp.Refused):
            self._env(fault="startup", variables=without)
        with_w2 = dict(without, agent_preview_fault={"default": "none"})
        env = self._env(fault="checkpointer_init", variables=with_w2)
        self.assertEqual(env["BUNDLE_VAR_agent_preview_fault"], "checkpointer_init")

    def test_a_missing_required_variable_is_named(self):
        del self.github["CATALOG"]
        with self.assertRaises(fp.Refused) as ctx:
            self._env()
        self.assertIn("CATALOG", str(ctx.exception))

    def test_runtime_vars_are_exactly_the_live_ones(self):
        self.assertEqual(set(self.runtime), set(fp.RUNTIME_VARS))
        pending = fp.runtime_vars("", "", {})
        self.assertEqual(pending["checkpoint_role_name"], fp.PENDING)
        self.assertEqual(pending["lakebase_endpoint_id"], fp.ENDPOINT_ID)


class GrantPlanTest(unittest.TestCase):
    V = {
        "catalog": "cat",
        "lakercm_schema": "lakercm_dev",
        "kg_enabled": "true",
        "ontobricks_registry_schema": "ontobricks_registry_dev",
        "agent_llm_endpoint": "cat.lakercm_dev.lakercm-agent-llm",
        "agent_routing_enabled": "true",
        "agent_llm_endpoint_low": "cat.lakercm_dev.lakercm-agent-llm-low",
        "agent_llm_endpoint_med": "cat.lakercm_dev.lakercm-agent-llm-med",
        "agent_llm_endpoint_high": "cat.lakercm_dev.lakercm-agent-llm-high",
    }

    def test_read_privileges_only(self):
        for g in fp.grant_plan(self.V):
            with self.subTest(g=g):
                self.assertTrue(set(g.privileges) <= fp.READ_PRIVILEGES, g)
        self.assertFalse(
            fp.READ_PRIVILEGES
            & {
                "MODIFY",
                "WRITE_VOLUME",
                "CREATE_TABLE",
                "CREATE_FUNCTION",
                "MANAGE",
                "ALL_PRIVILEGES",
                "APPLY_TAG",
            }
        )

    def test_what_each_app_reads(self):
        plan = {
            (g.securable_type, g.full_name, g.app_role): g.privileges
            for g in fp.grant_plan(self.V)
        }
        self.assertEqual(plan[("CATALOG", "cat", "reviewer")], ("USE_CATALOG",))
        self.assertIn("EXECUTE", plan[("SCHEMA", "cat.lakercm_dev", "agent")])
        self.assertNotIn("EXECUTE", plan[("SCHEMA", "cat.lakercm_dev", "reviewer")])
        self.assertIn(("SCHEMA", "cat.ontobricks_registry_dev", "agent"), plan)
        for svc in (
            "lakercm-agent-llm",
            "lakercm-agent-llm-low",
            "lakercm-agent-llm-med",
            "lakercm-agent-llm-high",
        ):
            self.assertEqual(
                plan[("MODEL_SERVICE", f"cat.lakercm_dev.{svc}", "agent")], ("EXECUTE",)
            )
        self.assertFalse(
            [k for k in plan if k[0] == "MODEL_SERVICE" and k[2] == "reviewer"]
        )

    def test_no_tiers_without_routing_and_no_registry_without_kg(self):
        v = dict(self.V, agent_routing_enabled="false", kg_enabled="false")
        names = {g.full_name for g in fp.grant_plan(v)}
        self.assertNotIn("cat.lakercm_dev.lakercm-agent-llm-low", names)
        self.assertNotIn("cat.ontobricks_registry_dev", names)
        self.assertIn("cat.lakercm_dev.lakercm-agent-llm", names)

    def test_a_write_privilege_never_becomes_a_record(self):
        bad = [fp.Grant("SCHEMA", "cat.s", "agent", ("MODIFY",))]
        with self.assertRaises(fp.Refused):
            fp.ledger_entries(_slot("pv1"), bad, {"agent": AGENT_SP})

    def test_apply_refuses_a_write_privilege(self):
        ops = fp.SlotOps(mock.Mock(), _slot("pv1"))
        bad = [
            {
                "securable_type": "SCHEMA",
                "full_name": "cat.s",
                "principal": AGENT_SP,
                "privilege": "MODIFY",
            }
        ]
        with self.assertRaises(fp.Refused):
            ops.apply_entries(bad, revoke=False)
        ops.w.grants.update.assert_not_called()

    def test_apply_and_revoke_name_the_slot_sp(self):
        w = mock.Mock()
        s = _slot("pv1")
        ops = fp.SlotOps(w, s)
        plan = [fp.Grant("SCHEMA", "cat.s", "agent", ("USE_SCHEMA", "SELECT"))]
        entries = fp.ledger_entries(s, plan, {"agent": AGENT_SP})
        self.assertEqual([e["app"] for e in entries], ["lakercm-agent-pv1"] * 2)
        self.assertEqual(ops.apply_entries(entries, revoke=False), [])
        self.assertEqual(w.grants.update.call_count, 1)
        change = w.grants.update.call_args.kwargs["changes"][0]
        self.assertEqual(change.principal, AGENT_SP)
        self.assertEqual([p.value for p in change.add], ["USE_SCHEMA", "SELECT"])
        ops.apply_entries(entries, revoke=True)
        change = w.grants.update.call_args.kwargs["changes"][0]
        self.assertEqual([p.value for p in change.remove], ["USE_SCHEMA", "SELECT"])
        self.assertIsNone(change.add)

    def test_a_failed_grant_is_reported_not_raised(self):
        w = mock.Mock()
        w.grants.update.side_effect = RuntimeError("PERMISSION_DENIED")
        s = _slot("pv1")
        ops = fp.SlotOps(w, s)
        plan = [fp.Grant("MODEL_SERVICE", "cat.s.svc", "agent", ("EXECUTE",))]
        entries = fp.ledger_entries(s, plan, {"agent": AGENT_SP})
        failed = ops.apply_entries(entries, revoke=False)
        self.assertEqual(failed, entries)
        self.assertEqual(fp.describe(failed), f"MODEL_SERVICE cat.s.svc ({AGENT_SP})")

    def test_a_revoke_of_something_already_gone_counts_as_done(self):
        from databricks.sdk.errors import NotFound

        s = _slot("pv1")
        plan = [fp.Grant("SCHEMA", "cat.s", "agent", ("SELECT",))]
        entries = fp.ledger_entries(s, plan, {"agent": AGENT_SP})
        for err in (
            NotFound("Schema 'cat.s' does not exist."),
            RuntimeError("Could not find principal with name 1111"),
        ):
            with self.subTest(err=err):
                w = mock.Mock()
                w.grants.update.side_effect = err
                ops = fp.SlotOps(w, s)
                self.assertEqual(ops.apply_entries(entries, revoke=True), [])
                # Granting to something that's gone is still a failure.
                self.assertEqual(ops.apply_entries(entries, revoke=False), entries)


class LedgerTest(unittest.TestCase):
    """destroy revokes exactly the recorded grants."""

    def setUp(self):
        self.s = _slot("pv1")
        self.rec = {
            "securable_type": "SCHEMA",
            "full_name": "cat.lakercm_dev",
            "principal": AGENT_SP,
            "privilege": "SELECT",
            "app": "lakercm-agent-pv1",
        }

    def test_merge_keeps_old_records_and_adds_new_ones_once(self):
        other = dict(self.rec, privilege="USE_SCHEMA")
        merged = fp.merge_ledger([self.rec], [self.rec, other])
        self.assertEqual(merged, [self.rec, other])

    def test_only_slot_records_are_revocable(self):
        dev_sp = "99999999-8888-7777-6666-555555555555"
        bad = [
            dict(self.rec, principal=dev_sp),  # dev's SP, by the dev Environment
            dict(self.rec, app="lakercm-agent-dev"),  # not a slot app
            dict(self.rec, app="lakercm-agent-pv2"),  # another slot's app
            dict(self.rec, privilege="MODIFY"),
            dict(self.rec, privilege="ALL_PRIVILEGES"),
            dict(self.rec, securable_type="METASTORE"),
            dict(self.rec, principal="account users"),
            dict(self.rec, full_name=""),
            "not a record",
        ]
        self.assertEqual(fp.revocable(self.s, [self.rec] + bad, {dev_sp}), [self.rec])

    def test_dev_principals_come_from_the_dev_environment(self):
        gh = {"AGENT_SP_CLIENT_ID": "a", "REVIEWER_SP_CLIENT_ID": "r", "CATALOG": "c"}
        self.assertEqual(fp.dev_principals(gh), {"a", "r"})

    def test_destroy_never_revokes_a_grant_that_is_not_recorded(self):
        w = mock.Mock()
        ops = mock.Mock(wraps=fp.SlotOps(w, self.s))
        ops.s = self.s
        ops.read_ledger.return_value = [self.rec]
        ops.find_branch.return_value = None
        ops.find_app.return_value = None
        ops.delete_branch.return_value = None
        with (
            mock.patch.object(fp, "_context", return_value=(w, {})),
            mock.patch.object(fp, "SlotOps", return_value=ops),
            mock.patch.object(
                fp, "_live", return_value=("", "", {"agent": AGENT_SP, "reviewer": ""})
            ),
            mock.patch.object(fp, "_configure", side_effect=RuntimeError("no config")),
            mock.patch.object(fp, "print_status"),
            mock.patch.object(fp, "APPS_DIR", Path(tempfile.mkdtemp())),
            mock.patch.object(fp.subprocess, "run") as run,
        ):
            fp.do_destroy(self.s, SimpleNamespace())
        # One revoke, of the one recorded privilege, though the plan would hold more.
        self.assertEqual(w.grants.update.call_count, 1)
        kw = w.grants.update.call_args.kwargs
        self.assertEqual(
            (kw["securable_type"], kw["full_name"]), ("SCHEMA", "cat.lakercm_dev")
        )
        change = kw["changes"][0]
        self.assertEqual(change.principal, AGENT_SP)
        self.assertEqual([p.value for p in change.remove], ["SELECT"])
        # Without a config that passed the guards, no bundle destroy runs.
        run.assert_not_called()

    def test_no_record_means_nothing_is_revoked(self):
        w = mock.Mock()
        ops = mock.Mock(wraps=fp.SlotOps(w, self.s))
        ops.s = self.s
        ops.read_ledger.return_value = []
        ops.find_branch.return_value = None
        ops.find_app.return_value = None
        ops.delete_branch.return_value = None
        with (
            mock.patch.object(fp, "_context", return_value=(w, {})),
            mock.patch.object(fp, "SlotOps", return_value=ops),
            mock.patch.object(fp, "_live", return_value=("", "", {"agent": AGENT_SP})),
            mock.patch.object(fp, "_configure", return_value=(None, {})) as configure,
            mock.patch.object(fp, "print_status"),
            mock.patch.object(fp, "APPS_DIR", Path(tempfile.mkdtemp())),
            mock.patch.object(
                fp.subprocess, "run", return_value=SimpleNamespace(returncode=0)
            ) as run,
        ):
            fp.do_destroy(self.s, SimpleNamespace())
        # destroy connects to no database: the live host (none here) is checked
        # without being required.
        self.assertEqual(
            configure.call_args.kwargs, {"slot_host": "", "require_host": False}
        )
        w.grants.update.assert_not_called()
        self.assertEqual(
            run.call_args.args[0][:4], ["databricks", "bundle", "destroy", "-t"]
        )
        self.assertEqual(run.call_args.args[0][4], "pv1")

    def test_a_failed_revoke_stops_destroy_and_keeps_the_failed_record(self):
        other = dict(
            self.rec, securable_type="CATALOG", full_name="cat", privilege="USE_CATALOG"
        )
        w = mock.Mock()
        # The schema revoke fails, the catalog one succeeds.
        w.grants.update.side_effect = [RuntimeError("PERMISSION_DENIED"), None]
        ops = mock.Mock(wraps=fp.SlotOps(w, self.s))
        ops.s = self.s
        ops.read_ledger.return_value = [self.rec, other]
        ops.write_ledger.return_value = None
        # The slot's own child of dev's branch (a read with no source refuses).
        ops.find_branch.return_value = SimpleNamespace(
            name=self.s.branch,
            status=SimpleNamespace(source_branch=self.s.source_branch),
        )
        ops.find_app.return_value = SimpleNamespace(
            service_principal_client_id=AGENT_SP
        )
        ops.delete_branch.return_value = None
        with (
            mock.patch.object(fp, "_context", return_value=(w, {})),
            mock.patch.object(fp, "SlotOps", return_value=ops),
            mock.patch.object(
                fp, "_live", return_value=("h", "primary", {"agent": AGENT_SP})
            ),
            mock.patch.object(fp, "_configure") as configure,
            mock.patch.object(fp, "print_status"),
            mock.patch.object(fp, "APPS_DIR", Path(tempfile.mkdtemp())),
            mock.patch.object(fp.subprocess, "run") as run,
        ):
            self.assertEqual(fp.do_destroy(self.s, SimpleNamespace()), 1)
        # Only the record that failed is kept, where the next destroy finds it.
        ops.write_ledger.assert_called_once_with([self.rec])
        # And nothing that would delete it, or anything else, ran.
        configure.assert_not_called()
        run.assert_not_called()
        w.apps.delete.assert_not_called()
        ops.delete_branch.assert_not_called()

    def test_a_clean_revoke_empties_the_record_before_the_bundle_goes(self):
        w = mock.Mock()
        ops = mock.Mock(wraps=fp.SlotOps(w, self.s))
        ops.s = self.s
        ops.read_ledger.return_value = [self.rec]
        ops.write_ledger.return_value = None
        ops.find_branch.return_value = None
        ops.find_app.return_value = None
        ops.delete_branch.return_value = None
        order = []
        ops.write_ledger.side_effect = lambda entries: order.append(("record", entries))
        with (
            mock.patch.object(fp, "_context", return_value=(w, {})),
            mock.patch.object(fp, "SlotOps", return_value=ops),
            mock.patch.object(fp, "_live", return_value=("", "", {"agent": AGENT_SP})),
            mock.patch.object(fp, "_configure", return_value=(None, {})),
            mock.patch.object(fp, "print_status"),
            mock.patch.object(fp, "APPS_DIR", Path(tempfile.mkdtemp())),
            mock.patch.object(
                fp.subprocess,
                "run",
                side_effect=lambda cmd, **kw: order.append(("run", cmd[:3]))
                or SimpleNamespace(returncode=0),
            ),
        ):
            self.assertEqual(fp.do_destroy(self.s, SimpleNamespace()), 0)
        self.assertEqual(
            order, [("record", []), ("run", ["databricks", "bundle", "destroy"])]
        )

    @staticmethod
    def _app(state):
        return SimpleNamespace(
            compute_status=SimpleNamespace(state=SimpleNamespace(value=state)),
            service_principal_client_id=AGENT_SP,
        )

    def _destroy(self, w, find_app, state_dir: Path):
        """Run do_destroy after a clean bundle destroy; (exit code, ops, sleep)."""
        ops = mock.Mock(wraps=fp.SlotOps(w, self.s))
        ops.s = self.s
        ops.read_ledger.return_value = []
        ops.find_branch.return_value = None
        ops.find_app.side_effect = find_app
        ops.delete_branch.return_value = None
        with (
            mock.patch.object(fp, "_context", return_value=(w, {})),
            mock.patch.object(fp, "SlotOps", return_value=ops),
            mock.patch.object(fp, "_live", return_value=("", "", {})),
            mock.patch.object(fp, "_configure", return_value=(None, {})),
            mock.patch.object(fp, "print_status"),
            mock.patch.object(fp, "APPS_DIR", state_dir),
            mock.patch.object(
                fp.subprocess, "run", return_value=SimpleNamespace(returncode=0)
            ),
            mock.patch.object(fp.time, "sleep") as sleep,
        ):
            code = fp.do_destroy(self.s, SimpleNamespace())
        return code, ops, sleep

    def test_destroy_waits_for_the_apps_bundle_destroy_left_deleting(self):
        # A pv1 run: bundle destroy's app delete is asynchronous, so
        # both apps were still listed (compute DELETING) and a second delete got
        # a 400, which stopped destroy before the branch was deleted.
        w = mock.Mock()
        w.apps.delete.side_effect = AssertionError("deleted twice")
        listed = {name: 2 for name in self.s.apps.values()}

        def find_app(name):
            if listed[name] == 0:
                return None
            listed[name] -= 1
            return self._app("DELETING")

        root = Path(tempfile.mkdtemp())
        local = root / ".databricks" / "bundle" / self.s.slot
        local.mkdir(parents=True)
        code, ops, sleep = self._destroy(w, find_app, root)
        self.assertEqual(code, 0)
        w.apps.delete.assert_not_called()
        ops.delete_branch.assert_called_once()
        self.assertFalse(local.exists())
        # Listed once by the delete loop and once more by the wait: one poll.
        sleep.assert_called_once()

    def test_destroy_deletes_an_app_bundle_destroy_did_not(self):
        # Without a usable config there's no bundle destroy: the apps are deleted
        # by name, once each, and destroy waits until they're gone.
        w = mock.Mock()
        listed = {name: 1 for name in self.s.apps.values()}

        def find_app(name):
            if listed[name] == 0:
                return None
            listed[name] -= 1
            return self._app("STOPPED")

        code, ops, _ = self._destroy(w, find_app, Path(tempfile.mkdtemp()))
        self.assertEqual(code, 0)
        self.assertEqual(
            sorted(c.kwargs["name"] for c in w.apps.delete.call_args_list),
            sorted(self.s.apps.values()),
        )
        ops.delete_branch.assert_called_once()

    def test_destroy_fails_when_an_app_outlives_the_wait(self):
        w = mock.Mock()
        with mock.patch.object(fp, "APP_GONE_WAIT_S", 0):
            code, ops, _ = self._destroy(
                w, lambda name: self._app("DELETING"), Path(tempfile.mkdtemp())
            )
        self.assertEqual(code, 1)
        w.apps.delete.assert_not_called()
        # The branch goes anyway: nothing else depends on it.
        ops.delete_branch.assert_called_once()

    def test_the_wait_for_the_apps_ends_on_its_deadline_not_after_it(self):
        # A `>` check plus an unconditional 10 s sleep let a 600 s wait
        # run to about 610 s. The last poll now lands on the deadline.
        clock = [0.0]
        sleeps = []

        def sleep(d):
            sleeps.append(d)
            clock[0] += d

        ops = mock.Mock()
        ops.find_app.return_value = self._app("DELETING")
        name = self.s.apps["agent"]
        with (
            mock.patch.object(fp.time, "monotonic", side_effect=lambda: clock[0]),
            mock.patch.object(fp.time, "sleep", side_effect=sleep),
        ):
            self.assertEqual(fp.wait_apps_gone(ops, [name], timeout_s=25), [name])
        self.assertEqual(sleeps, [10.0, 10.0, 5.0])
        self.assertEqual(clock[0], 25.0)
        # Polled at 0, 10, 20 and on the deadline itself.
        self.assertEqual(ops.find_app.call_count, 4)
        # A wait with no time left polls once and doesn't sleep.
        sleeps.clear()
        with mock.patch.object(fp.time, "sleep", side_effect=sleep):
            self.assertEqual(fp.wait_apps_gone(ops, [name], timeout_s=0), [name])
        self.assertEqual(sleeps, [])

    def test_a_delete_refused_because_the_app_is_deleting_is_not_an_error(self):
        from databricks.sdk.errors import BadRequest, NotFound

        name = self.s.apps["agent"]
        w = mock.Mock()
        w.apps.delete.side_effect = BadRequest(
            f"Cannot delete app {name} as it is not terminal with state DELETING, "
            "and was updated less than 20 minutes ago. Please wait before trying again."
        )
        self.assertTrue(fp.start_app_delete(w, name, self._app("ACTIVE")))
        # Any other refusal is still an error.
        w.apps.delete.side_effect = BadRequest("app has an unexpected state")
        with self.assertRaises(BadRequest):
            fp.start_app_delete(w, name, self._app("ACTIVE"))
        # Gone between the lookup and the delete: nothing to wait for.
        w.apps.delete.side_effect = NotFound("no such app")
        self.assertFalse(fp.start_app_delete(w, name, self._app("ACTIVE")))

    def test_validate_checks_the_live_host_without_requiring_one(self):
        ops = mock.Mock()
        ops.s = self.s
        ops.find_branch.return_value = None
        for live_host in ("", SLOT_HOST):
            with (
                self.subTest(live_host=live_host),
                mock.patch.object(fp, "_context", return_value=(mock.Mock(), {})),
                mock.patch.object(fp, "SlotOps", return_value=ops),
                mock.patch.object(
                    fp, "_live", return_value=(live_host, "", {"agent": AGENT_SP})
                ),
                mock.patch.object(
                    fp, "_configure", side_effect=fp.Refused("stop")
                ) as configure,
                mock.patch.object(fp, "FAULT_DIR", Path(tempfile.mkdtemp())),
                mock.patch.object(fp.subprocess, "run") as run,
            ):
                with self.assertRaises(fp.Refused):
                    fp.do_validate(self.s, SimpleNamespace(fault=None))
            self.assertEqual(
                configure.call_args.kwargs,
                # No warehouse-fault file in the (empty) fault dir.
                {
                    "slot_host": live_host,
                    "require_host": False,
                    "warehouse_fault": None,
                },
            )
            self.assertEqual(
                configure.call_args.args[2]["lakebase_pg_host"], live_host or "PENDING"
            )
            run.assert_not_called()

    def test_the_record_lives_under_the_slot_s_bundle_root(self):
        w = mock.Mock()
        w.current_user.me.return_value = SimpleNamespace(user_name="owner@example.com")
        ops = fp.SlotOps(w, self.s)
        self.assertEqual(
            ops.ledger_path(),
            "/Workspace/Users/owner@example.com/.bundle/lakercm-apps/pv1/factory_preview/grants.json",
        )
        ops.write_ledger([self.rec])
        self.assertEqual(w.workspace.upload.call_args.args[0], ops.ledger_path())


OLD_AGENT_SP = "aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee"
DEV_AGENT_SP = "99999999-8888-7777-6666-555555555555"


class _FakeGrants:
    """grants.get_effective and grants.update over an in-memory table.

    effective maps (securable type, full name, SP) to the privileges granted
    there. get_effective adds what the securable inherits from its schema and
    catalog, as Unity Catalog's effective-permissions read does. There's no
    `get` (direct grants only), so a status that read it would fail.
    """

    def __init__(self, effective=None, *, page_split=False):
        self.effective = {k: set(v) for k, v in (effective or {}).items()}
        self.page_split = page_split
        self.reads = []
        self.updates = []

    def get_effective(
        self, *, securable_type, full_name, principal=None, page_token=None
    ):
        from databricks.sdk.service.catalog import Privilege

        self.reads.append((securable_type, full_name, principal, page_token))
        parts = full_name.split(".")
        chain = [(securable_type, full_name)]
        if len(parts) > 1:
            chain.append(("CATALOG", parts[0]))
        if len(parts) > 2:
            chain.append(("SCHEMA", ".".join(parts[:2])))
        have = sorted(
            set().union(
                *(self.effective.get((t, n, principal), set()) for t, n in chain)
            )
        )
        if self.page_split and page_token is None:
            # The first page names the principal with nothing in it yet.
            return SimpleNamespace(
                privilege_assignments=[
                    SimpleNamespace(principal=principal, privileges=[])
                ],
                next_page_token="page-2",
            )
        return SimpleNamespace(
            privilege_assignments=(
                [
                    SimpleNamespace(
                        principal=principal,
                        privileges=[
                            SimpleNamespace(privilege=Privilege(p)) for p in have
                        ],
                    )
                ]
                if have
                else []
            ),
            next_page_token=None,
        )

    def update(self, *, securable_type, full_name, changes):
        for c in changes:
            for p in c.add or []:
                self.updates.append((securable_type, full_name, c.principal, p.value))
                key = (securable_type, full_name, c.principal)
                self.effective.setdefault(key, set()).add(p.value)


class GrantStatusAndRegrantTest(unittest.TestCase):
    """Status finds recorded grants dev's CD removed; regrant restores them."""

    # dev's resolved vars: the 17 grants pv1 recorded live.
    V = dict(GrantPlanTest.V)

    def setUp(self):
        self.s = _slot("pv1")
        self.sps = {"reviewer": REVIEWER_SP, "agent": AGENT_SP}
        self.current = fp.ledger_entries(self.s, fp.grant_plan(self.V), self.sps)
        # The agent app was recreated once: its old SP's records stay for destroy.
        self.old = fp.ledger_entries(
            self.s, fp.grant_plan(self.V), {"agent": OLD_AGENT_SP}
        )
        self.ledger = fp.merge_ledger(self.old, self.current)
        # The dev Environment: a value for every required variable, so the real
        # slot_environment runs, plus V's data plane and dev's agent SP.
        variables = export_bundle_vars.load_bundle_variables()
        self.gh = {
            export_bundle_vars.github_name(n): f"dev-{n}"
            for n in export_bundle_vars.required_names(variables)
        }
        self.gh.update(
            {
                "CATALOG": "cat",
                "LAKERCM_SCHEMA": "lakercm_dev",
                "AGENT_SP_CLIENT_ID": DEV_AGENT_SP,
                "LAKEBASE_PG_HOST": DEV_HOST,
            }
        )

    @staticmethod
    def _keys(entries):
        return {
            (e["securable_type"], e["full_name"], e["principal"], e["privilege"])
            for e in entries
        }

    def _in_effect(self, entries):
        """Every record in effect, the way UC reports it after a deploy."""
        eff = {}
        for e in entries:
            key = (e["securable_type"], e["full_name"], e["principal"])
            eff.setdefault(key, set()).add(e["privilege"])
        return eff

    def _after_cd_reset(self):
        """What dev's CD leaves: the slot SPs gone from dev's schema
        and the 4 model services; the catalog grants survive."""
        return self._in_effect(
            [e for e in self.current if e["securable_type"] == "CATALOG"]
        )

    def _w(self, grants, ledger, live=None):
        """A workspace with these grants, this grants.json and these live app SPs."""
        import io
        import json

        from databricks.sdk.errors import NotFound

        live = self.sps if live is None else live
        apps = {self.s.apps[r]: sp for r, sp in live.items()}

        def get_app(name):
            if not apps.get(name):
                raise NotFound(f"app {name} does not exist")
            return SimpleNamespace(service_principal_client_id=apps[name])

        w = mock.Mock()
        w.grants = grants
        w.current_user.me.return_value = SimpleNamespace(user_name="owner@example.com")
        w.workspace.download.side_effect = lambda *a, **k: io.BytesIO(
            json.dumps(ledger).encode()
        )
        w.apps.get.side_effect = get_app
        return w

    def _status(self, w):
        import contextlib
        import io

        out = io.StringIO()
        with (
            mock.patch.object(fp, "_context", return_value=(w, self.gh)),
            mock.patch.object(fp, "print_status"),
            contextlib.redirect_stdout(out),
        ):
            code = fp.do_status(self.s, SimpleNamespace())
        return code, out.getvalue()

    def _bundle_cli(self, calls, *, overrides=None, returncode=0):
        """subprocess.run as the Databricks CLI: `bundle summary` only.

        Any other command (bundle deploy, run, destroy, validate, anything)
        fails the test. The summary resolves the way the CLI does:
        variables.yml defaults, then the slot target's values, then the
        BUNDLE_VAR_* _configure put in the environment, then overrides (a
        variable-overrides.json), with ${var.*} and ${bundle.target} filled in.
        """
        import json
        import re

        defaults = {
            n: str(spec["default"])
            for n, spec in export_bundle_vars.load_bundle_variables().items()
            if "default" in spec
        }
        target = fp.target_vars(fp.PREVIEW_TARGETS, self.s.slot)
        ref = re.compile(r"\$\{(var\.[a-z0-9_]+|bundle\.target)\}")

        def run(cmd, **kw):
            calls.append((list(cmd), kw.get("cwd")))
            if list(cmd[:3]) != ["databricks", "bundle", "summary"]:
                raise AssertionError(f"regrant ran {cmd!r}; only `bundle summary` may")
            if returncode:
                return SimpleNamespace(returncode=returncode, stdout="", stderr="")
            v = dict(defaults, **target)
            v.update(
                (k[len("BUNDLE_VAR_") :], x)
                for k, x in os.environ.items()
                if k.startswith("BUNDLE_VAR_")
            )
            v.update(overrides or {})
            slot = cmd[cmd.index("-t") + 1]

            def fill(values):
                def sub(m):
                    key = m.group(1)
                    if key == "bundle.target":
                        return slot
                    return values.get(key[len("var.") :], m.group(0))

                return {k: ref.sub(sub, x) for k, x in values.items()}

            for _ in range(5):
                v = fill(v)
            summary = {"variables": {k: {"value": x} for k, x in v.items()}}
            return SimpleNamespace(returncode=0, stdout=json.dumps(summary), stderr="")

        return run

    SUMMARY = ["databricks", "bundle", "summary", "-t", "pv1", "-o", "json"]

    def _regrant(self, w, live=None, *, host=SLOT_HOST, summaries=2, **cli):
        """do_regrant through deploy's real config path (_configure,
        slot_environment, load_config, check_config, _vars). Only the
        workspace, the live lookup and the CLI are fakes. summaries is how many
        `bundle summary` calls the run makes: 1 when it stops at the first."""
        import contextlib
        import io

        live = self.sps if live is None else live
        out = io.StringIO()
        calls = []
        with (
            mock.patch.dict(os.environ),
            mock.patch.object(fp, "_context", return_value=(w, self.gh)),
            mock.patch.object(fp, "_live", return_value=(host, "primary", live)),
            mock.patch.object(fp, "_configure", wraps=fp._configure) as configure,
            mock.patch.object(fp, "APPS_DIR", Path(tempfile.mkdtemp())) as apps_dir,
            mock.patch.object(
                fp.subprocess, "run", side_effect=self._bundle_cli(calls, **cli)
            ),
            contextlib.redirect_stdout(out),
        ):
            try:
                code = fp.do_regrant(self.s, SimpleNamespace())
            finally:
                # No bundle deploy, run or destroy: the only commands are the
                # read-only summaries, load_config's and then _configure's.
                self.assertEqual(calls, [(self.SUMMARY, apps_dir)] * summaries)
        return code, out.getvalue(), configure

    # status

    def test_the_record_is_the_17_grants_pv1_holds(self):
        self.assertEqual(len(self.current), 17)

    def test_status_passes_when_every_current_record_is_in_effect(self):
        g = _FakeGrants(self._in_effect(self.current))
        code, out = self._status(self._w(g, self.ledger))
        self.assertEqual(code, 0, out)
        self.assertIn("17 for the apps' current SPs (17 in effect, 0 missing", out)
        self.assertEqual(g.updates, [])
        # The old SP's records are history: listed, never read or checked.
        self.assertIn(f"history     SP {OLD_AGENT_SP} (lakercm-agent-pv1", out)
        self.assertNotIn(OLD_AGENT_SP, {r[2] for r in g.reads})

    def test_an_inherited_grant_counts(self):
        # The agent's EXECUTE on the model services can come
        # from the schema alone. No model service has a direct grant here.
        eff = self._in_effect(
            [e for e in self.current if e["securable_type"] != "MODEL_SERVICE"]
        )
        g = _FakeGrants(eff)
        code, out = self._status(self._w(g, self.ledger))
        self.assertEqual(code, 0, out)
        self.assertEqual(
            {r[1] for r in g.reads if r[0] == "MODEL_SERVICE"},
            {
                e["full_name"]
                for e in self.current
                if e["securable_type"] == "MODEL_SERVICE"
            },
        )

    def test_all_privileges_in_effect_covers_a_record(self):
        eff = self._in_effect(self.current)
        schema = ("SCHEMA", "cat.lakercm_dev", AGENT_SP)
        eff[schema] = {"ALL_PRIVILEGES"}
        code, out = self._status(self._w(_FakeGrants(eff), self.ledger))
        self.assertEqual(code, 0, out)

    def test_status_reports_each_grant_dev_s_cd_removed_and_exits_non_zero(self):
        g = _FakeGrants(self._after_cd_reset())
        w = self._w(g, self.ledger)
        code, out = self._status(w)
        self.assertEqual(code, 1, out)
        gone = [e for e in self.current if e["securable_type"] != "CATALOG"]
        self.assertIn(f"{len(gone)} missing", out)
        for e in gone:
            self.assertIn(
                f"MISSING     {e['privilege']} on {e['securable_type']} "
                f"{e['full_name']} for SP {e['principal']}",
                out,
            )
        self.assertNotIn("MISSING     USE_CATALOG", out)
        # Read only: nothing granted, the record not written.
        self.assertEqual(g.updates, [])
        w.workspace.upload.assert_not_called()

    def test_one_missing_privilege_on_a_securable_is_named_alone(self):
        eff = self._in_effect(self.current)
        eff[("SCHEMA", "cat.lakercm_dev", AGENT_SP)].discard("EXECUTE")
        code, out = self._status(self._w(_FakeGrants(eff), self.ledger))
        self.assertEqual(code, 1, out)
        self.assertEqual(out.count("MISSING "), 1, out)
        self.assertIn(
            f"MISSING     EXECUTE on SCHEMA cat.lakercm_dev for SP {AGENT_SP}", out
        )

    def test_a_grant_read_that_fails_is_not_a_pass(self):
        g = _FakeGrants(self._in_effect(self.current))
        real = g.get_effective

        def get_effective(**kw):
            if kw["securable_type"] == "MODEL_SERVICE":
                raise RuntimeError("PERMISSION_DENIED")
            return real(**kw)

        g.get_effective = get_effective
        code, out = self._status(self._w(g, self.ledger))
        self.assertEqual(code, 1, out)
        self.assertIn("4 unreadable", out)

    def test_a_later_page_of_the_effective_grants_is_read(self):
        g = _FakeGrants(self._in_effect(self.current), page_split=True)
        code, out = self._status(self._w(g, self.ledger))
        self.assertEqual(code, 0, out)
        self.assertIn("page-2", {r[3] for r in g.reads})

    def test_an_app_that_is_not_deployed_has_only_history(self):
        g = _FakeGrants(self._in_effect(self.current))
        code, out = self._status(
            self._w(g, self.current, live={"reviewer": REVIEWER_SP})
        )
        self.assertEqual(code, 0, out)
        self.assertIn(f"history     SP {AGENT_SP} (lakercm-agent-pv1", out)
        self.assertNotIn(AGENT_SP, {r[2] for r in g.reads})

    # regrant

    def test_regrant_re_applies_only_the_current_sps_recorded_grants(self):
        g = _FakeGrants(self._after_cd_reset())
        w = self._w(g, self.ledger)
        code, out, configure = self._regrant(w)
        self.assertEqual(code, 0, out)
        self.assertEqual(set(g.updates), self._keys(self.current))
        self.assertEqual(len(g.updates), len(self.current))
        self.assertNotIn(OLD_AGENT_SP, {u[2] for u in g.updates})
        # Every record is in effect afterwards, so status passes.
        self.assertEqual(self._status(w)[0], 0)
        # The record is unchanged, and the plan came through the slot guards
        # with the live host, without requiring one (regrant connects to no
        # database). The 17 rows granted are the plan the real path resolved.
        w.workspace.upload.assert_not_called()
        self.assertEqual(configure.call_count, 1)
        self.assertEqual(
            configure.call_args.kwargs,
            {"slot_host": SLOT_HOST, "require_host": False},
        )
        self.assertIn("17 recorded grant(s) re-applied and in effect", out)

    def test_regrant_with_no_endpoint_host_resolves_pending(self):
        # The slot's endpoint reports no host: the guard needs PENDING, as
        # validate does, and regrant still re-grants (it needs no database).
        g = _FakeGrants(self._after_cd_reset())
        code, out, _ = self._regrant(self._w(g, self.ledger), host="")
        self.assertEqual(code, 0, out)
        self.assertEqual(set(g.updates), self._keys(self.current))

    def test_a_failed_bundle_summary_grants_nothing(self):
        g = _FakeGrants(self._after_cd_reset())
        w = self._w(g, self.ledger)
        with self.assertRaises(RuntimeError):
            self._regrant(w, returncode=1, summaries=1)
        self.assertEqual(g.updates, [])
        self.assertEqual(g.reads, [])
        w.workspace.upload.assert_not_called()
        w.workspace.download.assert_not_called()

    def test_a_resolved_config_that_is_not_the_slot_s_grants_nothing(self):
        # check_config runs on load_config's summary, before _configure's own,
        # the record read and any grant.
        for name, value in (
            ("lakebase_pg_host", DEV_HOST),
            ("app_name", "lakercm-dev"),
            ("lakebase_branch_id", "production"),
            ("checkpoint_group_name", "lakercm-checkpoint-runtime-dev"),
        ):
            with self.subTest(name=name):
                g = _FakeGrants(self._after_cd_reset())
                w = self._w(g, self.ledger)
                with self.assertRaises(fp.Refused):
                    self._regrant(w, overrides={name: value}, summaries=1)
                self.assertEqual(g.updates, [])
                w.workspace.upload.assert_not_called()
                w.workspace.download.assert_not_called()

    def test_the_fake_cli_fails_any_command_but_bundle_summary(self):
        run = self._bundle_cli([])
        for cmd in (
            ["databricks", "bundle", "deploy", "-t", "pv1"],
            ["databricks", "bundle", "run", "-t", "pv1", "x"],
            ["databricks", "bundle", "destroy", "-t", "pv1"],
            ["databricks", "bundle", "validate", "-t", "pv1"],
            ["databricks", "apps", "deploy", "lakercm-pv1"],
        ):
            with self.subTest(cmd=cmd), self.assertRaises(AssertionError):
                run(cmd, cwd=fp.APPS_DIR)

    def test_regrant_grants_nothing_the_record_does_not_hold(self):
        # The plan holds the high-tier service; the record doesn't.
        high = "cat.lakercm_dev.lakercm-agent-llm-high"
        ledger = [e for e in self.ledger if e["full_name"] != high]
        g = _FakeGrants(self._after_cd_reset())
        code, out, _ = self._regrant(self._w(g, ledger))
        self.assertEqual(code, 0, out)
        self.assertNotIn(high, {u[1] for u in g.updates})
        self.assertEqual(len(g.updates), 16)

    def test_regrant_twice_is_the_same_as_once(self):
        g = _FakeGrants(self._after_cd_reset())
        w = self._w(g, self.ledger)
        self.assertEqual(self._regrant(w)[0], 0)
        after_once = {k: set(v) for k, v in g.effective.items()}
        self.assertEqual(self._regrant(w)[0], 0)
        self.assertEqual(g.effective, after_once)
        w.workspace.upload.assert_not_called()

    def test_regrant_refuses_a_stale_off_slot_or_protected_record_and_grants_nothing(
        self,
    ):
        agent_row = next(e for e in self.current if e["principal"] == AGENT_SP)
        reviewer_row = next(e for e in self.current if e["principal"] == REVIEWER_SP)
        cases = {
            # The current SP, but nothing a deploy would grant now (stale).
            "stale": dict(agent_row, full_name="cat.another_schema"),
            "stale privilege": dict(reviewer_row, privilege="EXECUTE"),
            # dev's agent SP, as the dev Environment names it.
            "protected": dict(agent_row, principal=DEV_AGENT_SP),
            "another slot's app": dict(agent_row, app="lakercm-agent-pv2"),
            "dev's app": dict(agent_row, app="lakercm-agent-dev"),
            "a write privilege": dict(agent_row, privilege="MODIFY"),
            "a group": dict(agent_row, principal="account users"),
            "the other app's SP": dict(reviewer_row, principal=AGENT_SP),
            "not a record": "not a record",
        }
        for why, bad in cases.items():
            with self.subTest(why=why):
                g = _FakeGrants(self._after_cd_reset())
                w = self._w(g, self.ledger + [bad])
                code, out, _ = self._regrant(w)
                self.assertEqual(code, 1, out)
                self.assertIn("REFUSED", out)
                self.assertIn("nothing was granted", out)
                self.assertEqual(g.updates, [])
                w.workspace.upload.assert_not_called()

    def test_regrant_with_only_history_grants_nothing(self):
        # Both apps were recreated since the last deploy: no record is current.
        g = _FakeGrants()
        live = {
            "reviewer": "12121212-3434-5656-7878-909090909090",
            "agent": "abababab-cdcd-efef-0101-232323232323",
        }
        code, out, _ = self._regrant(self._w(g, self.ledger, live=live), live=live)
        self.assertEqual(code, 1, out)
        self.assertEqual(g.updates, [])
        self.assertIn("deploy pv1", out)

    def test_a_grant_regrant_could_not_confirm_fails_it(self):
        g = _FakeGrants(self._after_cd_reset())
        # The update returns, but the privilege never shows up in effect.
        g.update = lambda **kw: None
        code, out, _ = self._regrant(self._w(g, self.ledger))
        self.assertEqual(code, 1, out)
        self.assertIn("not confirmed in effect", out)

    def test_the_regrant_plan_skips_history_and_refuses_the_rest(self):
        plan_rows = self.current
        apply, skipped, refused = fp.regrant_plan(
            self.s, self.ledger, self.sps, plan_rows, {DEV_AGENT_SP}
        )
        self.assertEqual(apply, self.current)
        self.assertEqual(skipped, self.old)
        self.assertEqual(refused, [])


class RolesAndBranchTest(unittest.TestCase):
    def setUp(self):
        from databricks.sdk.errors import NotFound

        self.NotFound = NotFound
        self.s = _slot("pv2")
        self.w = mock.Mock()
        self.ops = fp.SlotOps(self.w, self.s)

    def test_a_new_role_is_made_on_the_slot_branch_only(self):
        self.w.postgres.get_role.side_effect = self.NotFound("no")
        self.w.postgres.list_roles.return_value = []
        self.ops.ensure_role("agent", AGENT_SP)
        kw = self.w.postgres.create_role.call_args.kwargs
        self.assertEqual(kw["parent"], self.s.branch)
        self.assertEqual(kw["role_id"], "lakercm-pv2-agent-sp")
        self.assertEqual(kw["role"].spec.postgres_role, AGENT_SP)
        self.assertEqual(
            [m.value for m in kw["role"].spec.membership_roles],
            ["DATABRICKS_SUPERUSER"],
        )
        for call in self.w.postgres.mock_calls:
            for arg in list(call.args) + list(call.kwargs.values()):
                if isinstance(arg, str) and arg.startswith("projects/"):
                    self.assertTrue(arg.startswith(self.s.branch), arg)

    def test_a_role_already_bound_is_left_alone(self):
        self.w.postgres.get_role.return_value = SimpleNamespace(
            status=SimpleNamespace(postgres_role=AGENT_SP)
        )
        self.ops.ensure_role("agent", AGENT_SP)
        self.w.postgres.create_role.assert_not_called()
        self.w.postgres.delete_role.assert_not_called()

    def test_a_role_bound_to_an_old_sp_is_recreated_on_the_slot_branch(self):
        stale = SimpleNamespace(status=SimpleNamespace(postgres_role=REVIEWER_SP))
        # Read once (stale), then gone once deleted.
        self.w.postgres.get_role.side_effect = [stale, self.NotFound("gone")]
        roles = fp._lakebase_roles_module()
        with mock.patch.object(roles.time, "sleep"):
            self.ops.ensure_role("agent", AGENT_SP)
        self.assertEqual(
            self.w.postgres.delete_role.call_args.kwargs["name"],
            f"{self.s.branch}/roles/lakercm-pv2-agent-sp",
        )
        self.w.postgres.create_role.assert_called_once()

    def test_a_non_sp_principal_is_refused(self):
        with self.assertRaises(fp.Refused):
            self.ops.ensure_role("agent", "lakercm-checkpoint-runtime-dev")

    def test_a_new_branch_is_a_child_of_dev_s_with_an_expiry(self):
        self.w.postgres.get_branch.side_effect = self.NotFound("no")
        self.w.postgres.create_branch.return_value.wait.return_value = SimpleNamespace(
            name=self.s.branch,
            status=SimpleNamespace(source_branch=self.s.source_branch),
        )
        self.ops.ensure_branch()
        kw = self.w.postgres.create_branch.call_args.kwargs
        self.assertEqual(kw["parent"], self.s.project)
        self.assertEqual(kw["branch_id"], "pv2")
        self.assertEqual(kw["branch"].spec.source_branch, self.s.source_branch)
        self.assertEqual(kw["branch"].spec.ttl.seconds, fp.BRANCH_TTL_S)

    def test_a_reused_branch_gets_a_new_expiry_and_a_refusal_only_warns(self):
        self.w.postgres.get_branch.return_value = SimpleNamespace(
            name=self.s.branch,
            status=SimpleNamespace(
                default=False, is_protected=False, source_branch=self.s.source_branch
            ),
        )
        self.ops.ensure_branch()
        kw = self.w.postgres.update_branch.call_args.kwargs
        self.assertEqual(kw["name"], self.s.branch)
        self.assertEqual(kw["update_mask"].paths, ["spec.expire_time"])
        self.assertGreater(kw["branch"].spec.expire_time.seconds, 0)
        self.w.postgres.create_branch.assert_not_called()
        self.w.postgres.update_branch.side_effect = RuntimeError("not updatable")
        self.assertFalse(self.ops.extend_expiry())

    def test_the_deploy_waits_for_a_ready_branch(self):
        states = ["INIT", "READY"]
        self.w.postgres.get_branch.side_effect = lambda name: SimpleNamespace(
            name=name,
            status=SimpleNamespace(current_state=SimpleNamespace(value=states.pop(0))),
        )
        with mock.patch.object(fp.time, "sleep") as sleep:
            self.ops.wait_branch_ready()
        sleep.assert_called_once()

    def test_the_host_waits_for_an_active_or_idle_endpoint(self):
        name = f"{self.s.branch}/endpoints/primary"
        seq = [("INIT", "h"), ("ACTIVE", "h")]

        def ep(name):
            state, host = seq.pop(0)
            return SimpleNamespace(
                status=SimpleNamespace(
                    hosts=SimpleNamespace(host=host),
                    current_state=SimpleNamespace(value=state),
                )
            )

        self.w.postgres.get_endpoint.side_effect = ep
        with mock.patch.object(fp.time, "sleep"):
            self.assertEqual(self.ops.wait_host(name), "h")
        with self.assertRaises(fp.Refused):
            self.ops.wait_host(
                f"projects/{self.s.project_id}/branches/production/endpoints/primary"
            )

    def _branch(self, status):
        return SimpleNamespace(name=self.s.branch, status=status)

    def test_a_branch_with_no_state_is_not_ready(self):
        """The ready wait: only an explicit READY ends it."""
        not_ready = (
            SimpleNamespace(
                current_state=None
            ),  # missing, or a value the SDK doesn't know
            SimpleNamespace(),  # no current_state at all
            None,  # no status
            SimpleNamespace(current_state=SimpleNamespace(value="")),
            # Already unarchiving, so it ends by itself. (ARCHIVED with no
            # pending_state fails at once, see BranchPollingCantEndTest.)
            SimpleNamespace(
                current_state=SimpleNamespace(value="ARCHIVED"),
                pending_state=SimpleNamespace(value="READY"),
            ),
            SimpleNamespace(current_state=SimpleNamespace(value="INIT")),
        )
        # Each keeps the wait polling until READY.
        seq = [self._branch(st) for st in not_ready] + [
            self._branch(SimpleNamespace(current_state=SimpleNamespace(value="READY")))
        ]
        self.w.postgres.get_branch.side_effect = lambda name: seq.pop(0)
        with mock.patch.object(fp.time, "sleep") as sleep:
            self.assertEqual(self.ops.wait_branch_ready().name, self.s.branch)
        self.assertEqual(sleep.call_count, len(not_ready))
        # And at the timeout, a branch that never reports a state fails the deploy.
        for st in not_ready:
            self.w.postgres.get_branch.side_effect = lambda name, st=st: self._branch(
                st
            )
            with (
                self.subTest(status=st),
                mock.patch.object(fp.time, "sleep") as sleep,
                self.assertRaises(RuntimeError),
            ):
                self.ops.wait_branch_ready(timeout_s=-1)
            sleep.assert_not_called()

    def test_an_endpoint_with_no_state_is_not_ready(self):
        name = f"{self.s.branch}/endpoints/primary"

        def ep(state, host="h"):
            cs = None if state is None else SimpleNamespace(value=state)
            return SimpleNamespace(
                status=SimpleNamespace(
                    hosts=SimpleNamespace(host=host), current_state=cs
                )
            )

        not_ready = (
            ep(None),  # missing, or a value the SDK doesn't know
            ep(""),
            ep("INIT"),
            ep("DEGRADED"),
            ep("ACTIVE", host=None),  # ready, but no host yet
            SimpleNamespace(status=SimpleNamespace(hosts=SimpleNamespace(host="h"))),
        )
        for ready in ("ACTIVE", "IDLE"):
            seq = list(not_ready) + [ep(ready)]
            self.w.postgres.get_endpoint.side_effect = lambda name: seq.pop(0)
            with (
                self.subTest(ready=ready),
                mock.patch.object(fp.time, "sleep") as sleep,
            ):
                self.assertEqual(self.ops.wait_host(name), "h")
            self.assertEqual(sleep.call_count, len(not_ready))
        for bad in not_ready:
            self.w.postgres.get_endpoint.side_effect = lambda name, bad=bad: bad
            with (
                self.subTest(endpoint=bad),
                mock.patch.object(fp.time, "sleep") as sleep,
                self.assertRaises(RuntimeError),
            ):
                self.ops.wait_host(name, timeout_s=-1)
            sleep.assert_not_called()

    def test_the_ready_states_are_the_sdk_s(self):
        from databricks.sdk.service.postgres import (
            BranchStatusState,
            EndpointStatusState,
        )

        branch = {e.value for e in BranchStatusState}
        endpoint = {e.value for e in EndpointStatusState}
        self.assertLessEqual(set(fp.BRANCH_READY_STATES), branch)
        self.assertLessEqual(set(fp.ENDPOINT_READY_STATES), endpoint)
        self.assertEqual(fp.BRANCH_READY_STATES, ("READY",))
        self.assertEqual(set(fp.ENDPOINT_READY_STATES), {"ACTIVE", "IDLE"})

    def test_an_existing_branch_from_elsewhere_is_refused_not_reused(self):
        self.w.postgres.get_branch.return_value = SimpleNamespace(
            name=self.s.branch,
            status=SimpleNamespace(
                default=False, is_protected=False, source_branch="projects/x/branches/y"
            ),
        )
        with self.assertRaises(fp.Refused):
            self.ops.ensure_branch()
        self.w.postgres.create_branch.assert_not_called()

    def test_delete_checks_the_branch_first(self):
        self.w.postgres.get_branch.return_value = SimpleNamespace(
            name=self.s.branch, status=SimpleNamespace(default=True)
        )
        with self.assertRaises(fp.Refused):
            self.ops.delete_branch()
        self.w.postgres.delete_branch.assert_not_called()

    def test_only_the_slot_s_apps_can_be_looked_up(self):
        with self.assertRaises(fp.Refused):
            self.ops.find_app("lakercm-dev")
        with self.assertRaises(fp.Refused):
            self.ops.find_app("lakercm-pv1")


class DeployOrderTest(unittest.TestCase):
    """deploy runs the slot's steps in order and none of dev's workspace-wide ones."""

    def test_order_and_no_dev_workspace_steps(self):
        s = _slot("pv1")
        calls: list[str] = []
        ops = mock.Mock()
        ops.ensure_branch.side_effect = lambda: calls.append("branch")
        ops.ensure_endpoint.side_effect = lambda: (
            calls.append("endpoint")
            or SimpleNamespace(name=f"{s.branch}/endpoints/primary")
        )
        ops.wait_host.side_effect = lambda name: calls.append("host") or "slot-host"
        ops.ensure_app.side_effect = lambda name: calls.append(f"app {name}") or (
            AGENT_SP if "agent" in name else REVIEWER_SP
        )
        ops.wait_branch_ready.side_effect = lambda: calls.append("branch ready")
        ops.ensure_role.side_effect = lambda role, sp: calls.append(f"role {role}")
        ops.read_ledger.side_effect = lambda: calls.append("read record") or []
        recorded = {}
        ops.write_ledger.side_effect = lambda entries: (
            calls.append("write record") or recorded.setdefault("entries", entries)
        )
        ops.apply_entries.side_effect = lambda entries, revoke: (
            calls.append(f"grants revoke={revoke}") or []
        )

        cfg = SimpleNamespace(target="pv1")
        runner = mock.Mock()
        for step in ("bind_existing_apps", "bundle_deploy", "start_apps"):
            getattr(runner, step).side_effect = lambda step=step: calls.append(step)
        runner.apps_deploy.side_effect = lambda only: calls.append(
            f"apps_deploy {only}"
        )

        def configure(
            slot, gh, runtime, fault, *, slot_host, require_host, warehouse_fault
        ):
            calls.append("configure")
            # No file in the (empty) fault dir: the switch stays at its default.
            self.assertIsNone(warehouse_fault)
            self.assertEqual(runtime["lakebase_pg_host"], "slot-host")
            self.assertEqual(runtime["checkpoint_role_name"], AGENT_SP)
            # The guard's host is wait_host's, and a deploy must have one.
            self.assertEqual(slot_host, "slot-host")
            self.assertIs(require_host, True)
            return cfg, {"catalog": "cat", "lakercm_schema": "lakercm_dev"}

        def run(cmd, **kw):
            calls.append(" ".join(Path(c).name if "/" in c else c for c in cmd[:3]))
            return SimpleNamespace(returncode=0)

        args = SimpleNamespace(fault=None)
        with (
            mock.patch.object(fp, "_context", return_value=(mock.Mock(), {})),
            mock.patch.object(fp, "slot_environment"),
            mock.patch.object(fp, "SlotOps", return_value=ops),
            mock.patch.object(fp, "_configure", side_effect=configure),
            mock.patch("_deploy_lib.Runner", return_value=runner) as runner_cls,
            mock.patch.object(fp.subprocess, "run", side_effect=run),
            mock.patch.object(fp, "print_status"),
            mock.patch.object(fp, "FAULT_DIR", Path(tempfile.mkdtemp())),
            mock.patch.object(
                fp, "build_frontend", side_effect=lambda: calls.append("build")
            ),
            mock.patch.object(
                fp,
                "deploy_slot_experiment",
                side_effect=lambda cfg: calls.append("slot experiment"),
            ),
        ):
            self.assertEqual(fp.do_deploy(s, args), 0)

        self.assertEqual(
            calls,
            [
                "build",
                "branch",
                "branch ready",
                "endpoint",
                "host",
                "app lakercm-pv1",
                "app lakercm-agent-pv1",
                "role reviewer",
                "role agent",
                "configure",
                "read record",
                "write record",
                "grants revoke=False",
                # The slot's experiment bundle, before anything of the apps.
                "slot experiment",
                "bind_existing_apps",
                f"{Path(sys.executable).name} preflight_apps.py",
                "databricks bundle validate",
                "bundle_deploy",
                "apps_deploy None",
                "start_apps",
            ],
        )
        self.assertEqual(runner_cls.call_args.kwargs["bundle_dir"], fp.APPS_DIR)
        # Every grant made is in the record first, and each names a slot SP.
        principals = {e["principal"] for e in recorded["entries"]}
        self.assertEqual(principals, {AGENT_SP, REVIEWER_SP})
        # None of dev's workspace-wide deploy steps.
        for step in (
            "sync_sp_client_ids",
            "ensure_checkpoint_group",
            "scrub_orphan_grants",
            "bootstrap_apps",
            "provision_lakebase_roles",
            "migrate_checkpointer_owner",
            "provision_catalog_grants",
            "provision_reverse_cdf",
            "provision_semantic_layer",
            "sync_pg_host",
            "refresh_forward_sync",
            # A slot's corpus is seeded at reviewer boot only.
            "seed_policy_corpus",
            # The owner user could write dev's shared prompt.
            "ensure_agent_prompt",
        ):
            with self.subTest(step=step):
                getattr(runner, step).assert_not_called()

    def test_a_fault_file_is_consumed_by_the_deploy(self):
        d = Path(tempfile.mkdtemp())
        (d / "pv3.fault").write_text("checkpointer_init")
        s = _slot("pv3")
        seen = {}

        def configure(slot, gh, runtime, fault, **kw):
            seen["fault"] = fault
            raise RuntimeError("stop here")

        ops = mock.Mock()
        ops.ensure_endpoint.return_value = SimpleNamespace(
            name=f"{s.branch}/endpoints/primary"
        )
        ops.ensure_app.return_value = AGENT_SP
        with (
            mock.patch.object(fp, "_context", return_value=(mock.Mock(), {})),
            mock.patch.object(fp, "slot_environment"),
            mock.patch.object(fp, "SlotOps", return_value=ops),
            mock.patch.object(fp, "_configure", side_effect=configure),
            mock.patch.object(fp, "FAULT_DIR", d),
            mock.patch.object(fp, "build_frontend"),
        ):
            with self.assertRaises(RuntimeError):
                fp.do_deploy(s, SimpleNamespace(fault=None))
        self.assertEqual(seen["fault"], "checkpointer_init")
        self.assertFalse((d / "pv3.fault").exists())

    def test_a_failed_build_leaves_no_fault_armed_and_touches_nothing(self):
        """A frontend build that exits 17 after the fault is read."""
        import subprocess

        d = Path(tempfile.mkdtemp())
        (d / "pv1.fault").write_text("startup\n")
        bin_dir = Path(tempfile.mkdtemp())
        (bin_dir / "npm").write_text("#!/usr/bin/env bash\nexit 17\n")
        (bin_dir / "npm").chmod(0o755)
        path = f"{bin_dir}{os.pathsep}{os.environ.get('PATH', '')}"
        ops_cls = mock.Mock(side_effect=AssertionError("the workspace was touched"))
        with (
            mock.patch.dict(
                os.environ,
                {
                    "PATH": path,
                    "FACTORY_PREVIEW_SLOT": "pv1",
                    "SKIP_FRONTEND_BUILD": "",
                },
            ),
            mock.patch.object(fp, "FAULT_DIR", d),
            mock.patch.object(fp, "_context", return_value=(mock.Mock(), {})),
            mock.patch.object(fp, "slot_environment"),
            mock.patch.object(fp, "SlotOps", ops_cls),
        ):
            with self.assertRaises(subprocess.CalledProcessError) as ctx:
                fp.main(["deploy", "pv1"])
        self.assertEqual(ctx.exception.returncode, 17)
        self.assertFalse((d / "pv1.fault").exists(), "the fault is still armed")
        ops_cls.assert_not_called()


class WrapperTest(unittest.TestCase):
    """scripts/factory_preview.sh refuses before it builds or deploys anything."""

    def test_a_refused_deploy_builds_nothing(self):
        import subprocess

        tmp = Path(tempfile.mkdtemp())
        marker = tmp / "npm-ran"
        fake_npm = tmp / "npm"
        fake_npm.write_text(f"#!/usr/bin/env bash\ntouch {marker}\n")
        fake_npm.chmod(0o755)
        env = {
            k: v
            for k, v in os.environ.items()
            if not k.startswith(("BUNDLE_VAR_", "DATABRICKS_", "FACTORY_"))
        }
        env["PATH"] = f"{tmp}{os.pathsep}{env.get('PATH', '')}"
        env["LAKERCM_PREVIEW_PYTHON"] = sys.executable
        wrapper = str(fp.SCRIPTS / "factory_preview.sh")
        for argv in (
            ["deploy", "dev"],
            ["deploy", "prod"],
            ["deploy", "pv1", "--only", "pipelines"],
            ["deploy", "pv9"],
            # A real slot with no profile: refused at the login check, which
            # comes before the build.
            ["deploy", "pv1"],
        ):
            with self.subTest(argv=argv):
                p = subprocess.run(
                    ["bash", wrapper, *argv], env=env, capture_output=True, text=True
                )
                self.assertEqual(p.returncode, 2, p.stderr)
                self.assertIn("refused", p.stderr)
                self.assertFalse(marker.exists(), "the frontend build ran")


class LockTest(unittest.TestCase):
    def test_one_action_per_slot_and_slots_do_not_block_each_other(self):
        with mock.patch.object(fp, "APPS_DIR", Path(tempfile.mkdtemp())):
            with fp.slot_lock("pv1"):
                with fp.slot_lock("pv2"):
                    pass
                with self.assertRaises(fp.Refused):
                    with fp.slot_lock("pv1"):
                        pass
            with fp.slot_lock("pv1"):
                pass


class DeployAllRefusesSlotsTest(unittest.TestCase):
    def test_deploy_all_never_deploys_a_slot(self):
        import deploy_all

        for target in SLOTS:
            with (
                self.subTest(target=target),
                mock.patch.object(sys, "argv", ["deploy_all.py", "--target", target]),
                mock.patch.object(deploy_all, "gate_for") as gate,
            ):
                with self.assertRaises(SystemExit) as ctx:
                    deploy_all.main()
                self.assertEqual(ctx.exception.code, 2)
                gate.assert_not_called()


class BranchPollingCantEndTest(unittest.TestCase):
    """A reused slot branch that's ARCHIVED (no pending_state) or
    DELETED fails the deploy at once, naming its states and the operator's
    next step. Both once kept the wait polling to its 600 s timeout.
    Nothing here connects to the branch: no credential, no Postgres."""

    def setUp(self):
        from google.protobuf.timestamp_pb2 import Timestamp

        self.s = _slot("pv1")
        self.w = mock.Mock()
        self.ops = fp.SlotOps(self.w, self.s)
        self.since = Timestamp()
        self.since.FromJsonString("2026-12-08T02:32:04Z")

    def _status(self, state, pending=None, **times):
        return SimpleNamespace(
            current_state=SimpleNamespace(value=state),
            pending_state=SimpleNamespace(value=pending) if pending else None,
            state_change_time=self.since,
            delete_time=times.get("deleted"),
            purge_time=times.get("purge"),
        )

    def _fails_at_once(self, status):
        self.w.postgres.get_branch.return_value = SimpleNamespace(
            name=self.s.branch, status=status
        )
        connect = mock.Mock()
        # A poll (the answer to both states) fails here, rather than
        # sleeping out the 600 s on a clock that doesn't move.
        polled = AssertionError("the wait polled a branch polling can't end")
        with (
            mock.patch.object(fp.time, "sleep", side_effect=polled) as sleep,
            mock.patch.object(fp.time, "monotonic", return_value=1000.0) as clock,
            mock.patch.dict(sys.modules, {"psycopg": SimpleNamespace(connect=connect)}),
            mock.patch.object(subprocess, "Popen") as popen,
            # (The earlier version had no BranchUnusable: its wait is what fails there.)
            self.assertRaises(getattr(fp, "BranchUnusable", RuntimeError)) as ctx,
        ):
            self.ops.wait_branch_ready()
        sleep.assert_not_called()
        # One read, then the raise: the 600 s deadline is never compared.
        self.w.postgres.get_branch.assert_called_once_with(name=self.s.branch)
        self.assertEqual(clock.call_count, 1)
        self.w.postgres.generate_database_credential.assert_not_called()
        connect.assert_not_called()
        popen.assert_not_called()
        self.assertIsInstance(ctx.exception, RuntimeError)
        return str(ctx.exception)

    def test_an_archived_branch_with_no_pending_state_fails_at_once(self):
        message = self._fails_at_once(self._status("ARCHIVED"))
        for part in (
            f"slot pv1's Lakebase branch {self.s.branch} is ARCHIVED",
            "current_state ARCHIVED, pending_state none, since 2026-12-08T02:32:04Z",
            "Polling never unarchives a branch",
            "open the branch's tables in the Lakebase UI (an access unarchives it)",
            "wait until it reads READY, then deploy slot pv1 again",
        ):
            self.assertIn(part, message)
        self.assertNotIn(f"{fp.HOST_WAIT_S}s", message)

    def test_a_deleted_branch_fails_at_once(self):
        from google.protobuf.timestamp_pb2 import Timestamp

        deleted, purge = Timestamp(), Timestamp()
        deleted.FromJsonString("2026-12-15T07:35:08Z")
        purge.FromJsonString("2026-12-22T07:35:08Z")
        message = self._fails_at_once(
            self._status("DELETED", deleted=deleted, purge=purge)
        )
        for part in (
            f"slot pv1's Lakebase branch {self.s.branch} is DELETED",
            "current_state DELETED, pending_state none, since 2026-12-08T02:32:04Z",
            "deleted at 2026-12-15T07:35:08Z, purged at 2026-12-22T07:35:08Z",
            "expires 7 days after its last deploy",
            f"`databricks postgres undelete-branch {self.s.branch}`",
            "or deploy it after the purge time",
            f"a new branch from {self.s.source_branch}",
        ):
            self.assertIn(part, message)
        self.assertNotIn(f"{fp.HOST_WAIT_S}s", message)

    def test_a_deleted_branch_on_its_way_back_still_fails(self):
        # DELETED ends only by an undelete or the purge; a pending_state
        # doesn't make it a wait. Timestamps the SDK left out read "unknown".
        message = self._fails_at_once(
            SimpleNamespace(
                current_state=SimpleNamespace(value="DELETED"),
                pending_state=SimpleNamespace(value="READY"),
            )
        )
        self.assertIn("pending_state READY, since unknown", message)
        self.assertIn("deleted at unknown, purged at unknown", message)

    def test_only_those_two_fail_at_once(self):
        for status in (
            self._status("ARCHIVED", pending="READY"),
            self._status("INIT"),
            self._status("IMPORTING"),
            self._status("RESETTING"),
            self._status(""),
            SimpleNamespace(),
            None,
        ):
            with self.subTest(status=status):
                self.assertEqual(
                    fp.unusable_branch(
                        self.s, SimpleNamespace(name=self.s.branch, status=status)
                    ),
                    "",
                )
        archived = SimpleNamespace(
            name=self.s.branch,
            status=SimpleNamespace(current_state=SimpleNamespace(value="ARCHIVED")),
        )
        self.assertIn("is ARCHIVED", fp.unusable_branch(self.s, archived))

    def test_the_states_are_the_sdk_s(self):
        from databricks.sdk.service.postgres import BranchStatusState

        names = {e.value for e in BranchStatusState}
        self.assertLessEqual({fp.BRANCH_ARCHIVED, fp.BRANCH_DELETED}, names)


class StrictSlotLineageTest(unittest.TestCase):
    """A slot branch read back with no
    status.source_branch (None or "") has unknown lineage, so it's refused
    like one branched from elsewhere, with the same recovery text. A deploy
    refuses it before it reuses the branch: no expiry, endpoint, app, role,
    credential or Postgres. A missing source once passed, and the
    deploy went on with the branch. The create call's own answer keeps
    the rule: only a different source refuses it."""

    RECOVERY = "; destroy it by hand after checking what it is"

    def setUp(self):
        self.s = _slot("pv1")

    def _status(self, **over):
        base = dict(
            default=False,
            is_protected=False,
            source_branch=self.s.source_branch,
            current_state=SimpleNamespace(value="READY"),
        )
        base.update(over)
        return SimpleNamespace(**base)

    def _deploy(self, status):
        """do_deploy on a real SlotOps whose workspace answers only get_branch.

        Any other workspace call (the expiry, an endpoint, an app, a role)
        fails on the spec; a poll, a child process or a connect is recorded.
        """
        postgres = mock.Mock(spec=["get_branch", "generate_database_credential"])
        postgres.get_branch.return_value = SimpleNamespace(
            name=self.s.branch, status=status
        )
        w = mock.Mock(spec=["postgres"])
        w.postgres = postgres
        connect = mock.Mock()
        error = None
        with (
            mock.patch.object(fp, "_context", return_value=(w, {})),
            mock.patch.object(fp, "slot_environment"),
            mock.patch.object(fp, "build_frontend"),
            mock.patch.object(fp, "FAULT_DIR", Path(tempfile.mkdtemp())),
            mock.patch.object(
                fp.time, "sleep", side_effect=AssertionError("the deploy polled")
            ),
            mock.patch.dict(sys.modules, {"psycopg": SimpleNamespace(connect=connect)}),
            mock.patch.object(subprocess, "Popen") as popen,
        ):
            try:
                fp.do_deploy(self.s, SimpleNamespace(fault=None))
            except Exception as e:  # noqa: BLE001 — the test reads which one
                error = e
        return error, postgres, connect, popen

    def _refused_before_anything_else(self, source):
        error, postgres, connect, popen = self._deploy(
            self._status(source_branch=source)
        )
        self.assertIsInstance(error, fp.Refused, repr(error))
        self.assertEqual(
            str(error),
            f"{self.s.branch} exists but its status.source_branch is {source!r}, "
            f"not dev's {self.s.source_branch}{self.RECOVERY}",
        )
        # One read of the branch, then the refusal.
        self.assertEqual(
            postgres.mock_calls, [mock.call.get_branch(name=self.s.branch)]
        )
        postgres.generate_database_credential.assert_not_called()
        connect.assert_not_called()
        popen.assert_not_called()

    def test_a_reused_branch_with_no_source_is_refused_before_anything_else(self):
        self._refused_before_anything_else(None)

    def test_a_reused_branch_with_an_empty_source_is_refused_the_same_way(self):
        self._refused_before_anything_else("")

    def test_a_reused_branch_from_dev_s_branch_passes(self):
        w = mock.Mock()
        w.postgres.get_branch.return_value = SimpleNamespace(
            name=self.s.branch, status=self._status()
        )
        branch = fp.SlotOps(w, self.s).ensure_branch()
        self.assertEqual(branch.status.source_branch, self.s.source_branch)
        w.postgres.update_branch.assert_called_once()  # reused: the expiry moves
        w.postgres.create_branch.assert_not_called()
        fp.check_branch(self.s, branch)
        fp.check_branch(self.s, branch, created=True)

    def test_a_different_source_still_raises_as_it_did(self):
        other = f"projects/{self.s.project_id}/branches/pv2"
        message = (
            f"{self.s.branch} exists but was branched from {other}, not dev's "
            f"{self.s.source_branch}{self.RECOVERY}"
        )
        w = mock.Mock()
        w.postgres.get_branch.return_value = SimpleNamespace(
            name=self.s.branch, status=self._status(source_branch=other)
        )
        with self.assertRaises(fp.Refused) as ctx:
            fp.SlotOps(w, self.s).ensure_branch()
        self.assertEqual(str(ctx.exception), message)
        w.postgres.update_branch.assert_not_called()
        w.postgres.create_branch.assert_not_called()
        # The create call's answer too.
        with self.assertRaises(fp.Refused) as ctx:
            fp.check_branch(self.s, w.postgres.get_branch.return_value, created=True)
        self.assertEqual(str(ctx.exception), message)

    def test_the_create_call_s_answer_keeps_today_s_rule(self):
        """The answer is the operation's response (CreateBranchOperation.wait),
        not a read, and the request named dev's branch as the source."""
        from databricks.sdk.errors import NotFound

        for status in (None, SimpleNamespace(), self._status(source_branch="")):
            w = mock.Mock()
            w.postgres.get_branch.side_effect = NotFound("no")
            w.postgres.create_branch.return_value.wait.return_value = SimpleNamespace(
                name=self.s.branch, status=status
            )
            with self.subTest(status=status):
                fp.SlotOps(w, self.s).ensure_branch()
                kw = w.postgres.create_branch.call_args.kwargs
                self.assertEqual(kw["branch"].spec.source_branch, self.s.source_branch)

    def test_a_branch_with_no_source_isn_t_deleted(self):
        for source in (None, ""):
            w = mock.Mock()
            w.postgres.get_branch.return_value = SimpleNamespace(
                name=self.s.branch, status=self._status(source_branch=source)
            )
            with self.subTest(source=source), self.assertRaises(fp.Refused) as ctx:
                fp.SlotOps(w, self.s).delete_branch()
            self.assertTrue(str(ctx.exception).endswith(self.RECOVERY))
            w.postgres.delete_branch.assert_not_called()


if __name__ == "__main__":
    unittest.main()
