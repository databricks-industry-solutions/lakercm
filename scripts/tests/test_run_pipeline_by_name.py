"""scripts/_pipeline_run.py and scripts/run_pipeline_by_name.py.

The generator job's ehr_refresh task finds the EHR pipeline by name and runs
one update that starts after the new batch landed. Offline: a
fake WorkspaceClient stands in for the SDK.
"""

from __future__ import annotations

import io
import sys
import types
import unittest
from pathlib import Path
from unittest import mock

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "scripts"))

import _pipeline_run as pr  # noqa: E402
import run_pipeline_by_name as cli  # noqa: E402


def _ns(**kw):
    return types.SimpleNamespace(**kw)


class FakePipelines:
    """list_pipelines / get / start_update / get_update, scripted per test."""

    def __init__(self, pipelines=(), states=(), starts=()):
        # pipelines: (id, name, catalog, schema)
        self.pipelines = list(pipelines)
        self.states = {k: list(v) for k, v in dict(states).items()}
        self.starts = list(starts)  # update ids, or exceptions to raise
        self.started = []
        self.running = None
        self.filters = []

    def list_pipelines(self, filter=None):  # noqa: A002 - the SDK's name
        self.filters.append(filter)
        prefix = filter.split("LIKE '", 1)[1].rstrip("'").rstrip("%")
        return [
            _ns(pipeline_id=i, name=n)
            for i, n, _c, _s in self.pipelines
            if n.startswith(prefix)
        ]

    def get(self, pipeline_id):
        for i, _n, c, s in self.pipelines:
            if i == pipeline_id:
                latest = [_ns(update_id=self.running)] if self.running else []
                return _ns(
                    spec=_ns(catalog=c, schema=s, target=None), latest_updates=latest
                )
        return _ns(
            spec=None,
            latest_updates=[_ns(update_id=self.running)] if self.running else [],
        )

    def start_update(self, pipeline_id, refresh_selection=None):
        nxt = self.starts.pop(0)
        if isinstance(nxt, Exception):
            raise nxt
        self.started.append(nxt)
        return _ns(update_id=nxt)

    def get_update(self, pipeline_id, update_id):
        seq = self.states[update_id]
        state = seq.pop(0) if len(seq) > 1 else seq[0]
        return _ns(update=_ns(state=_ns(value=state)))


def _w(**kw):
    return _ns(pipelines=FakePipelines(**kw))


PIPES = [
    ("p1", "lakercm-ehr-pipeline-dev", "cat", "lakercm_dev"),
    ("p2", "lakercm-ehr-pipeline-dev-old", "cat", "lakercm_dev"),
    ("p3", "lakercm-ehr-pipeline-staging", "cat", "lakercm_staging"),
]
CONFLICT = RuntimeError("409 Conflict: an update is already active")


@mock.patch.object(pr.time, "sleep", lambda _s: None)
class TestFindPipeline(unittest.TestCase):
    def test_the_exact_name_writing_to_the_catalog_and_schema(self):
        w = _w(pipelines=PIPES)
        self.assertEqual(
            pr.find_pipeline(
                w, "lakercm-ehr-pipeline-dev", catalog="cat", schema="lakercm_dev"
            ),
            "p1",
        )
        self.assertEqual(w.pipelines.filters, ["name LIKE 'lakercm-ehr-pipeline-dev%'"])

    def test_another_schema_fails_closed_naming_every_candidate(self):
        w = _w(pipelines=PIPES)
        with self.assertRaises(pr.PipelineRunError) as ctx:
            pr.find_pipeline(
                w, "lakercm-ehr-pipeline-dev", catalog="cat", schema="other"
            )
        msg = str(ctx.exception)
        self.assertIn("found 0", msg)
        self.assertIn("lakercm-ehr-pipeline-dev (p1) -> cat.lakercm_dev", msg)
        self.assertIn("lakercm-ehr-pipeline-dev-old (p2) -> cat.lakercm_dev", msg)

    def test_none_and_two_both_fail(self):
        with self.assertRaisesRegex(pr.PipelineRunError, "found 0. Candidates: none"):
            pr.find_pipeline(_w(pipelines=[]), "lakercm-ehr-pipeline-dev")
        twice = [PIPES[0], ("p9", "lakercm-ehr-pipeline-dev", "cat", "lakercm_dev")]
        with self.assertRaisesRegex(pr.PipelineRunError, "found 2"):
            pr.find_pipeline(
                _w(pipelines=twice),
                "lakercm-ehr-pipeline-dev",
                catalog="cat",
                schema="lakercm_dev",
            )

    def test_a_like_wildcard_never_matches_a_different_name(self):
        # `_` is a LIKE wildcard: lakercm_ehr matches lakercmXehr in the filter,
        # and the exact-name check throws it out.
        w = _w(pipelines=[("p1", "lakercmXehr", "c", "s")])
        w.pipelines.list_pipelines = lambda filter=None: [
            _ns(pipeline_id="p1", name="lakercmXehr")
        ]
        with self.assertRaisesRegex(pr.PipelineRunError, "found 0"):
            pr.find_pipeline(w, "lakercm_ehr")


@mock.patch.object(pr.time, "sleep", lambda _s: None)
class TestRunFreshUpdate(unittest.TestCase):
    def run_it(self, w, timeout_s=60):
        return pr.run_fresh_update(
            w, "p1", name="ehr", timeout_s=timeout_s, hint="HINT"
        )

    def test_starts_one_and_waits_for_completed(self):
        w = _w(
            pipelines=PIPES,
            starts=["u1"],
            states={"u1": ["WAITING_FOR_RESOURCES", "RUNNING", "COMPLETED"]},
        )
        self.assertEqual(self.run_it(w), "u1")
        self.assertEqual(w.pipelines.started, ["u1"])

    def test_failed_and_canceled_raise_with_the_hint(self):
        for state in ("FAILED", "CANCELED"):
            with self.subTest(state=state):
                w = _w(
                    pipelines=PIPES, starts=["u1"], states={"u1": ["RUNNING", state]}
                )
                with self.assertRaises(pr.PipelineRunError) as ctx:
                    self.run_it(w)
                self.assertIn(f"ehr update u1 ended {state}. HINT", str(ctx.exception))

    def test_a_running_update_is_waited_out_then_a_new_one_starts(self):
        # The running one FAILED: it isn't ours, so it doesn't fail the task.
        w = _w(
            pipelines=PIPES,
            starts=[CONFLICT, "u2"],
            states={"u0": ["RUNNING", "FAILED"], "u2": ["COMPLETED"]},
        )
        w.pipelines.running = "u0"
        self.assertEqual(self.run_it(w), "u2")
        self.assertEqual(w.pipelines.started, ["u2"])

    def test_a_second_conflict_gives_up(self):
        w = _w(
            pipelines=PIPES, starts=[CONFLICT, CONFLICT], states={"u0": ["COMPLETED"]}
        )
        w.pipelines.running = "u0"
        with self.assertRaisesRegex(
            pr.PipelineRunError, "still had an update running after waiting on u0"
        ):
            self.run_it(w)
        self.assertEqual(w.pipelines.started, [])

    def test_after_a_wait_the_verdict_is_our_own_update(self):
        # The one waited out COMPLETED, ours didn't, so the task fails.
        for state in ("FAILED", "CANCELED"):
            with self.subTest(state=state):
                w = _w(
                    pipelines=PIPES,
                    starts=[CONFLICT, "u2"],
                    states={"u0": ["COMPLETED"], "u2": ["RUNNING", state]},
                )
                w.pipelines.running = "u0"
                with self.assertRaises(pr.PipelineRunError) as ctx:
                    self.run_it(w)
                self.assertIn(f"ehr update u2 ended {state}. HINT", str(ctx.exception))

    def test_the_log_line_names_the_path_that_ran(self):
        # "waited on <id>, started <id>" or "started <id>".
        straight = _w(pipelines=PIPES, starts=["u1"], states={"u1": ["COMPLETED"]})
        waited = _w(
            pipelines=PIPES,
            starts=[CONFLICT, "u2"],
            states={"u0": ["RUNNING", "FAILED"], "u2": ["COMPLETED"]},
        )
        waited.pipelines.running = "u0"
        for w, want, never in (
            (straight, "  ehr: started u1\n", "waited on"),
            (waited, "  ehr: waited on u0, started u2\n", "  ehr: started u2"),
        ):
            with self.subTest(want=want.strip()):
                with mock.patch("sys.stdout", new_callable=io.StringIO) as out:
                    self.run_it(w)
                self.assertIn(want, out.getvalue())
                self.assertNotIn(never, out.getvalue())


class FakeClock:
    """time.monotonic and time.sleep on one clock: sleeping advances it."""

    def __init__(self):
        self.t = 0.0

    def monotonic(self):
        return self.t

    def sleep(self, s):
        self.t += s


class TestOneTimeoutCoversTheWholeRun(unittest.TestCase):
    """--timeout bounds the in-flight wait and our own update together."""

    def run_it(self, w, timeout_s=100):
        clock = FakeClock()
        with (
            mock.patch.object(pr.time, "monotonic", clock.monotonic),
            mock.patch.object(pr.time, "sleep", clock.sleep),
            mock.patch("sys.stdout", new_callable=io.StringIO),
        ):
            try:
                pr.run_fresh_update(w, "p1", name="ehr", timeout_s=timeout_s)
            finally:
                self.elapsed = clock.t

    def test_the_wait_and_our_update_share_it(self):
        # 80 s waiting out u0 leaves 20 s for u2, not a fresh 100.
        w = _w(
            pipelines=PIPES,
            starts=[CONFLICT, "u2"],
            states={"u0": ["RUNNING"] * 8 + ["COMPLETED"], "u2": ["RUNNING"]},
        )
        w.pipelines.running = "u0"
        with self.assertRaisesRegex(
            pr.PipelineRunError, r"ehr update u2 timed out after 100 s \(RUNNING\)"
        ):
            self.run_it(w)
        self.assertEqual(self.elapsed, 100)
        self.assertEqual(w.pipelines.started, ["u2"])

    def test_the_deadline_passing_in_the_wait_starts_nothing(self):
        w = _w(pipelines=PIPES, starts=[CONFLICT, "u2"], states={"u0": ["RUNNING"]})
        w.pipelines.running = "u0"
        with self.assertRaisesRegex(
            pr.PipelineRunError, r"ehr update u0 timed out after 100 s"
        ):
            self.run_it(w)
        self.assertEqual(self.elapsed, 100)
        self.assertEqual(w.pipelines.started, [])

    def test_a_wait_ending_at_the_deadline_starts_nothing(self):
        w = _w(
            pipelines=PIPES,
            starts=[CONFLICT, "u2"],
            states={"u0": ["RUNNING"] * 10 + ["COMPLETED"]},
        )
        w.pipelines.running = "u0"
        with self.assertRaisesRegex(
            pr.PipelineRunError,
            "timed out after 100 s waiting on update u0; not starting another",
        ):
            self.run_it(w)
        self.assertEqual(w.pipelines.started, [])

    def test_no_wait_gets_the_whole_budget(self):
        w = _w(
            pipelines=PIPES,
            starts=["u1"],
            states={"u1": ["RUNNING"] * 9 + ["COMPLETED"]},
        )
        self.run_it(w)
        self.assertEqual(self.elapsed, 90)
        self.assertEqual(w.pipelines.started, ["u1"])

    def test_a_conflict_with_nothing_to_wait_on_fails(self):
        w = _w(pipelines=PIPES, starts=[CONFLICT])
        with self.assertRaisesRegex(pr.PipelineRunError, "no update to wait on"):
            self.run_it(w)

    def test_any_other_error_propagates(self):
        w = _w(pipelines=PIPES, starts=[PermissionError("403 PERMISSION_DENIED")])
        with self.assertRaises(PermissionError):
            self.run_it(w)

    def test_the_timeout_fails(self):
        w = _w(pipelines=PIPES, starts=["u1"], states={"u1": ["RUNNING"]})
        clock = iter(range(0, 10_000, 30))
        with mock.patch.object(pr.time, "monotonic", lambda: next(clock)):
            with self.assertRaisesRegex(pr.PipelineRunError, "timed out after"):
                self.run_it(w, timeout_s=100)


@mock.patch.object(pr.time, "sleep", lambda _s: None)
class TestMain(unittest.TestCase):
    ARGS = [
        "--name",
        "lakercm-ehr-pipeline-dev",
        "--catalog",
        "cat",
        "--schema",
        "lakercm_dev",
    ]

    def test_wait_runs_a_fresh_update(self):
        w = _w(pipelines=PIPES, starts=["u1"], states={"u1": ["COMPLETED"]})
        self.assertEqual(cli.main(self.ARGS + ["--wait", "--timeout", "60"], w=w), 0)
        self.assertEqual(w.pipelines.started, ["u1"])

    def test_without_wait_it_only_starts(self):
        w = _w(pipelines=PIPES, starts=["u1"], states={"u1": ["RUNNING"]})
        self.assertEqual(cli.main(self.ARGS, w=w), 0)
        self.assertEqual(w.pipelines.started, ["u1"])

    def test_a_failed_update_raises(self):
        w = _w(pipelines=PIPES, starts=["u1"], states={"u1": ["FAILED"]})
        with self.assertRaises(pr.PipelineRunError):
            cli.main(self.ARGS + ["--wait"], w=w)

    def test_catalog_and_schema_go_together(self):
        with self.assertRaises(SystemExit), mock.patch("sys.stderr"):
            cli.parse_args(["--name", "x", "--catalog", "cat"])


class TestSemanticLayerKeepsItsNames(unittest.TestCase):
    def test_the_moved_helpers_are_the_same_functions(self):
        sys.path.insert(0, str(REPO / "scripts" / "tests"))
        from test_semantic_layer_kpis import sl

        self.assertIs(sl._find_pipeline_id, pr.find_pipeline_id)
        self.assertIs(sl._run_pipeline_update, pr.run_pipeline_update)


if __name__ == "__main__":
    unittest.main()
