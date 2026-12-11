"""lakercm-documents-refresh, the one ingest path (bundles/jobs/resources/eval_jobs.yml).

Every way a document arrives runs this job. An upload and the
reviewer app's ingest poll call run_now (reviewer_app/services/ingest_poll.py),
and a file_arrival trigger runs it where file events work. They never fire in
this workspace, so the first two carry correctness here. Pinned here:

  * the job definition carries exactly one trigger, file_arrival on the input
    volume, and no target overrides it, so dev, staging and prod get the same
    one (and dev's old table_update stopgap on the synthetic manifest is gone);
  * runs queue, one at a time: a run asked for during an active one waits
    instead of being skipped;
  * a trigger_source job parameter, default "trigger";
  * the reviewer app's SP can run the job through the job's OWN permissions,
    no app resource also sets the job's ACL, and CD deploys jobs before apps;
  * the apps bundle looks the job up by the shared name the jobs bundle gives
    it, and the reviewer app gets the id and the poll interval;
  * the generator writes each PDF before its manifest row.

Run from the repo root:
    python3 -m unittest scripts.tests.test_documents_refresh_trigger
"""

from __future__ import annotations

import ast
import sys
import unittest
from pathlib import Path

try:
    import yaml
except ImportError as e:  # pragma: no cover - environment-dependent
    raise unittest.SkipTest(f"PyYAML not installed: {e}") from e

REPO = Path(__file__).resolve().parents[2]
JOBS_RESOURCES = REPO / "bundles" / "jobs" / "resources"
EVAL_JOBS = JOBS_RESOURCES / "eval_jobs.yml"
APPS = REPO / "bundles" / "apps"
SHARED = REPO / "bundles" / "_shared"
GENERATOR = REPO / "synthetic_data" / "generate_documents.py"

JOB = "lakercm_documents_refresh"
TRIGGER_TYPES = {"file_arrival", "table_update", "periodic"}
PAUSE = "${var.ingest_trigger_pause_status}"


def _load(path: Path) -> dict:
    return yaml.safe_load(path.read_text())


def _job() -> dict:
    return _load(EVAL_JOBS)["resources"]["jobs"][JOB]


def _reviewer_app() -> dict:
    return _load(APPS / "resources" / "app.yml")["resources"]["apps"]["lakercm_app"]


class DocumentsRefreshTriggerTest(unittest.TestCase):
    def test_one_file_arrival_trigger_for_every_target(self):
        trigger = _job()["trigger"]
        self.assertEqual(len(TRIGGER_TYPES & set(trigger)), 1, trigger)
        self.assertEqual(
            trigger,
            {
                "pause_status": PAUSE,
                "file_arrival": {
                    "url": "${var.documents_input_volume_path}",
                    "min_time_between_triggers_seconds": 60,
                    # The Jobs API rejects 60 or less.
                    "wait_after_last_change_seconds": 90,
                },
            },
        )

    def test_no_target_overrides_the_trigger(self):
        # A target override deep-merges into the job and can't remove a key, so
        # a target trigger of another type would sit beside the base one.
        for path in sorted(JOBS_RESOURCES.glob("*.yml")) + [
            REPO / "bundles" / "jobs" / "databricks.yml"
        ]:
            for target, body in (_load(path).get("targets") or {}).items():
                jobs = ((body or {}).get("resources") or {}).get("jobs") or {}
                with self.subTest(path=path.name, target=target):
                    self.assertNotIn("trigger", jobs.get(JOB) or {})

    def test_staging_inherits_prods_trigger(self):
        # Staging runs prod's settings in prod's workspace. No target sets
        # the trigger (above), so staging and prod both get the job's one
        # file_arrival trigger, and no target pauses it on its own.
        targets = _load(SHARED / "targets.yml")["targets"]
        self.assertEqual(set(targets), {"dev", "staging", "prod"})
        for target, body in targets.items():
            with self.subTest(target=target):
                self.assertNotIn(
                    "ingest_trigger_pause_status", (body or {}).get("variables") or {}
                )

    def test_runs_queue_one_at_a_time(self):
        job = _job()
        self.assertEqual(job["max_concurrent_runs"], 1)
        self.assertEqual(job["queue"], {"enabled": True})

    def test_runs_say_who_started_them(self):
        self.assertIn(
            {"name": "trigger_source", "default": "trigger"}, _job()["parameters"]
        )

    def test_the_reviewer_sp_runs_it_through_the_job_s_own_permissions(self):
        permissions = _job()["permissions"]
        self.assertIn(
            {
                "level": "CAN_MANAGE_RUN",
                "service_principal_name": "${var.reviewer_sp_client_id}",
            },
            permissions,
        )
        self.assertIn(
            {"level": "CAN_MANAGE", "user_name": "${var.user_email}"}, permissions
        )

    def test_no_app_resource_also_sets_a_job_s_acl(self):
        # The jobs bundle's permissions block is the job's only ACL source. An
        # app `job` resource would make the apps platform a second one, and
        # every slot's apps bundle would grant its own SP on dev's job.
        for path in sorted((APPS / "resources").glob("*.yml")):
            apps = (_load(path).get("resources") or {}).get("apps") or {}
            for key, app in apps.items():
                for resource in app.get("resources") or []:
                    with self.subTest(path=path.name, app=key):
                        self.assertNotIn("job", resource)

    def test_cd_deploys_jobs_before_apps(self):
        scripts = str(REPO / "scripts")
        if scripts not in sys.path:
            sys.path.insert(0, scripts)
        import bundle_registry as R

        self.assertLess(R.DEPLOY_ORDER.index("jobs"), R.DEPLOY_ORDER.index("apps"))
        self.assertIn("jobs", R.BY_KEY["apps"].needs)

    def test_the_app_looks_the_job_up_by_the_name_the_job_has(self):
        # The job's name keeps ${var.name_suffix} literally (test_deploy_lib
        # checks every job's), so the shared lookup name's default must be the
        # very same string: lakercm-documents-refresh_dev on dev, and
        # lakercm-documents-refresh on prod (name_suffix, _shared/targets.yml).
        name = "lakercm-documents-refresh${var.name_suffix}"
        self.assertEqual(_job()["name"], name)
        variables = _load(SHARED / "variables.yml")["variables"]
        self.assertEqual(variables["documents_refresh_job_name"]["default"], name)
        lookup = _load(APPS / "databricks.yml")["variables"]["documents_refresh_job_id"]
        self.assertEqual(lookup["lookup"], {"job": "${var.documents_refresh_job_name}"})
        env = {e["name"]: e.get("value") for e in _reviewer_app()["config"]["env"]}
        self.assertEqual(
            env["DOCUMENTS_REFRESH_JOB_ID"], "${var.documents_refresh_job_id}"
        )
        self.assertEqual(env["INGEST_POLL_SECONDS"], "${var.ingest_poll_seconds}")
        self.assertEqual(variables["ingest_poll_seconds"]["default"], "120")

    def test_the_generator_writes_each_pdf_before_its_manifest_row(self):
        # make() must write (and close) the PDF before it returns the row that
        # the manifest flush appends. If the row came first, the trigger could
        # start a refresh before the file it describes had landed.
        tree = ast.parse(GENERATOR.read_text())
        make = next(
            n
            for n in ast.walk(tree)
            if isinstance(n, ast.FunctionDef) and n.name == "make"
        )
        kinds = [type(stmt).__name__ for stmt in make.body]
        self.assertIn("With", kinds)
        self.assertEqual(kinds[-1], "Return")
        self.assertLess(kinds.index("With"), len(kinds) - 1)
        returned = ast.unparse(make.body[-1].value)
        self.assertIn("manifest_row", returned)
        # The PDF is rendered BEFORE the file is opened (open() creates it, so a
        # render that raised inside the `with` left an empty PDF on the volume),
        # and the `with` writes those bytes.
        with_at = kinds.index("With")
        rendered = [
            i for i, stmt in enumerate(make.body) if "render_pdf" in ast.unparse(stmt)
        ]
        self.assertTrue(rendered)
        self.assertLess(rendered[0], with_at)
        written = ast.unparse(make.body[with_at])
        self.assertIn("open(path", written)
        self.assertIn(".write(", written)


if __name__ == "__main__":
    unittest.main()
