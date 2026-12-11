"""scripts/ehr_bootstrap.py, the pipelines bundle's layer:ehr_bootstrap step.

With all 12 gold_ehr tables present it runs
nothing; with one missing it starts exactly one update of the environment's
own EHR pipeline, found by name prefix plus catalog.schema; a same-prefix
pipeline writing another schema (a preview slot, another target) never
matches, and none or two matches fail closed naming every candidate. Offline:
a fake WorkspaceClient (test_run_pipeline_by_name's) stands in for the SDK.
"""

from __future__ import annotations

import io
import sys
import types
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest import mock

REPO = Path(__file__).resolve().parents[2]
TESTS = Path(__file__).resolve().parent
for _p in (REPO / "scripts", TESTS):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import _pipeline_run as pr  # noqa: E402
import bundle_registry as R  # noqa: E402
import ehr_bootstrap as eb  # noqa: E402
from ehr_governance_sql import GOLD_EHR_TABLES  # noqa: E402
from test_run_pipeline_by_name import FakePipelines  # noqa: E402

CAT, SCH = "cat", "lakercm_dev"
PIPES = [
    ("p1", "lakercm-ehr-pipeline-dev", CAT, SCH),
    ("p2", "lakercm-ehr-pipeline-staging", CAT, "lakercm_staging"),
    ("p3", "lakercm-ehr-pipeline-dev", CAT, "lakercm_pv1"),  # a preview slot's
    ("p4", "lakercm-documents-pipeline-dev", CAT, SCH),
]


def _ns(**kw):
    return types.SimpleNamespace(**kw)


class NamedPipelines(FakePipelines):
    def get(self, pipeline_id):
        got = super().get(pipeline_id)
        got.name = next(
            (n for i, n, _c, _s in self.pipelines if i == pipeline_id), None
        )
        return got


def _w(existing=GOLD_EHR_TABLES, pipelines=PIPES, **kw):
    checked = []

    def exists(full_name):
        checked.append(full_name)
        return _ns(table_exists=full_name.rsplit(".", 1)[1] in set(existing))

    return _ns(
        tables=_ns(exists=exists, checked=checked),
        pipelines=NamedPipelines(pipelines=pipelines, **kw),
    )


def _run(w, argv=("--catalog", CAT, "--schema", SCH)):
    out, err = io.StringIO(), io.StringIO()
    with redirect_stdout(out), redirect_stderr(err):
        code = eb.main(list(argv), w=w)
    return code, out.getvalue(), err.getvalue()


@mock.patch.object(pr.time, "sleep", lambda _s: None)
class TestBootstrap(unittest.TestCase):
    def test_all_twelve_present_runs_nothing(self):
        w = _w()
        code, out, _err = _run(w)
        self.assertEqual(code, 0)
        self.assertEqual(
            out, "ehr_bootstrap: all 12 gold_ehr tables exist; nothing to run\n"
        )
        self.assertEqual(w.pipelines.started, [])
        self.assertEqual(w.pipelines.filters, [], "not even a pipeline lookup")
        self.assertEqual(
            w.tables.checked, [f"{CAT}.{SCH}.{t}" for t in GOLD_EHR_TABLES]
        )

    def test_one_missing_starts_exactly_one_update_of_this_schemas_pipeline(self):
        w = _w(
            existing=GOLD_EHR_TABLES[1:],
            states={"u1": ["RUNNING", "COMPLETED"]},
            starts=["u1"],
        )
        code, out, _err = _run(w)
        self.assertEqual(code, 0)
        self.assertEqual(w.pipelines.started, ["u1"])
        self.assertEqual(w.pipelines.filters, ["name LIKE 'lakercm-ehr-pipeline%'"])
        lines = out.splitlines()
        self.assertEqual(
            lines[0],
            "ehr_bootstrap: 1 of 12 gold_ehr tables missing (gold_ehr_patients); "
            "running one update of lakercm-ehr-pipeline-dev (p1)",
        )
        self.assertIn("  lakercm-ehr-pipeline-dev: started u1", lines)
        self.assertEqual(lines[-1], "ehr_bootstrap: update u1 COMPLETED")

    def test_s5s_first_deploy_runs_one_update_for_the_context_mv(self):
        # A warm environment has the 11 tables, not the context MV: the deploy
        # line the spec expects.
        w = _w(
            existing=GOLD_EHR_TABLES[:-1],
            states={"u1": ["RUNNING", "COMPLETED"]},
            starts=["u1"],
        )
        code, out, _err = _run(w)
        self.assertEqual(code, 0)
        self.assertEqual(w.pipelines.started, ["u1"])
        self.assertEqual(
            out.splitlines()[0],
            "ehr_bootstrap: 1 of 12 gold_ehr tables missing "
            "(gold_ehr_encounter_context); running one update of "
            "lakercm-ehr-pipeline-dev (p1)",
        )

    def test_a_cold_environment_logs_twelve_of_twelve(self):
        w = _w(existing=(), states={"u1": ["COMPLETED"]}, starts=["u1"])
        _code, out, _err = _run(w)
        self.assertTrue(
            out.startswith("ehr_bootstrap: 12 of 12 gold_ehr tables missing (")
        )

    def test_a_failed_update_fails_the_step_with_the_hint(self):
        w = _w(existing=(), states={"u1": ["FAILED"]}, starts=["u1"])
        code, _out, err = _run(w)
        self.assertEqual(code, 1)
        self.assertIn(
            "error: ehr_bootstrap: lakercm-ehr-pipeline-dev update u1 ended FAILED.",
            err,
        )
        self.assertIn("ref_* code set", err)

    def test_a_running_update_is_waited_out_then_ours_starts(self):
        w = _w(
            existing=(),
            states={"r0": ["COMPLETED"], "u1": ["COMPLETED"]},
            starts=[pr.PipelineRunError("409 already active"), "u1"],
        )
        w.pipelines.running = "r0"
        # FakePipelines raises the scripted error from start_update; _is_conflict
        # reads "already" in it.
        code, out, _err = _run(w)
        self.assertEqual(code, 0)
        self.assertIn("  lakercm-ehr-pipeline-dev: waited on r0, started u1", out)

    def test_a_same_prefix_pipeline_in_another_schema_never_matches(self):
        # Only the slot's and staging's pipelines exist: nothing writes to SCH.
        w = _w(existing=(), pipelines=[p for p in PIPES if p[0] in ("p2", "p3")])
        code, _out, err = _run(w)
        self.assertEqual(code, 1)
        self.assertIn("found 0", err)
        self.assertIn("lakercm-ehr-pipeline-staging (p2) -> cat.lakercm_staging", err)
        self.assertIn("lakercm-ehr-pipeline-dev (p3) -> cat.lakercm_pv1", err)
        self.assertEqual(w.pipelines.started, [])

    def test_two_matches_fail_closed_naming_each(self):
        twin = ("p5", "lakercm-ehr-pipeline-dev-old", CAT, SCH)
        w = _w(existing=(), pipelines=[*PIPES, twin])
        code, _out, err = _run(w)
        self.assertEqual(code, 1)
        self.assertIn("expected exactly one pipeline whose name starts with", err)
        self.assertIn("found 2", err)
        self.assertIn("lakercm-ehr-pipeline-dev (p1)", err)
        self.assertIn("lakercm-ehr-pipeline-dev-old (p5)", err)
        self.assertEqual(w.pipelines.started, [])

    def test_the_layer_contract_arguments_are_accepted(self):
        argv = ["--catalog", CAT, "--schema", SCH, "--warehouse-name", "wh",
                "--phi-group", "lakercm-phi-readers"]  # fmt: skip
        code, _out, _err = _run(_w(), argv)
        self.assertEqual(code, 0)
        self.assertEqual(eb.TIMEOUT_S, 1200, "20 minutes")

    def test_exact_name_mode_is_unchanged_for_the_job_task(self):
        w = _w()
        self.assertEqual(
            pr.find_pipeline(w, "lakercm-ehr-pipeline-dev", catalog=CAT, schema=SCH),
            "p1",
        )
        with self.assertRaises(pr.PipelineRunError):
            pr.find_pipeline(w, "lakercm-ehr-pipeline", catalog=CAT, schema=SCH)


class TestRegistry(unittest.TestCase):
    STEP = "layer:ehr_bootstrap"

    def test_it_runs_after_the_pipelines_deploy_before_semantic_and_governance(self):
        post = R.BY_KEY["pipelines"].post
        self.assertEqual(post.count(self.STEP), 1)
        self.assertLess(post.index("reconcile_lookup_ids"), post.index(self.STEP))
        self.assertLess(post.index(self.STEP), post.index("semantic_layer"))
        self.assertLess(post.index(self.STEP), post.index("governance_layer"))
        others = [
            s.key
            for s in R.BUNDLES
            if self.STEP in s.pre + s.post and s.key != "pipelines"
        ]
        self.assertEqual(others, [])

    def test_the_layer_runner_accepts_the_stem(self):
        import _deploy_lib as L

        self.assertTrue(L.LAYER_STEM.fullmatch("ehr_bootstrap"))
        self.assertTrue((REPO / "scripts" / "ehr_bootstrap.py").is_file())
        cfg = _ns(
            catalog=CAT, schema=SCH, app_warehouse_name="wh", phi_reader_group="g"
        )
        runner = _ns(cfg=cfg, dry_run=True, log=mock.Mock())
        L.Runner.run_layer_script(runner, "ehr_bootstrap")
        (logged,) = runner.log.call_args.args
        self.assertIn(
            "scripts/ehr_bootstrap.py --catalog cat --schema lakercm_dev", logged
        )


if __name__ == "__main__":
    unittest.main()
