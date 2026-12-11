"""The deploy gate's baseline is the commit CD last deployed, not the last push.

A past regression: three changes merged in a burst, CD superseded their
queued runs, and the run that went (a jobs-only change) gated against
github.event.before, the last of the three. That diff held no app source,
so it rolled no app and succeeded while both apps kept running code from before
all three changes.

scripts/cd_gate_baseline.py picks the head commit of the last successful push
run instead, and prints no baseline (a full deploy) whenever the run history
can't vouch for one. These tests feed it run histories shaped like the Actions
API's.

    python3 -m unittest scripts.tests.test_cd_gate_baseline
"""

from __future__ import annotations

import contextlib
import io
import subprocess
import sys
import unittest
from pathlib import Path
from unittest import mock

REPO = Path(__file__).resolve().parents[2]
for _p in (REPO / "scripts",):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import cd_gate_baseline as B  # noqa: E402
import deploy_gating as G  # noqa: E402


def sha(n: int) -> str:
    return f"{n:040x}"


def run(
    rid,
    started,
    *,
    conclusion="success",
    event="push",
    status="completed",
    branch="dev",
    head=None,
):
    return {
        "id": rid,
        "run_started_at": f"2026-11-20T{started}Z",
        "created_at": f"2026-11-20T{started}Z",
        "event": event,
        "status": status,
        "conclusion": conclusion,
        "head_branch": branch,
        "head_sha": head or sha(rid),
    }


DEPLOY_RAN = [
    {"name": "CI / Lint", "conclusion": "success", "steps": [{"number": 1}]},
    {"name": "Deploy (dev)", "conclusion": "failure", "steps": [{"number": 1}]},
]
DEPLOY_NEVER_RAN = [
    {"name": "Deploy (dev)", "conclusion": "cancelled", "steps": []},
]
GATE_FAILED = [
    {"name": "CI / Python tests", "conclusion": "failure", "steps": [{"number": 1}]},
    {"name": "Deploy (dev)", "conclusion": "skipped", "steps": []},
]


def choose(runs, jobs=None, current="999"):
    jobs = jobs or {}
    return B.choose_baseline(
        runs, lambda rid: jobs.get(rid, []), branch="dev", current_run_id=current
    )


class TestChooseBaseline(unittest.TestCase):
    def test_the_burst_the_old_baseline_got_wrong(self):
        # Run 1 deployed. Three pushes (runs 2-4) were cancelled while queued
        # behind run 1. Run 5 is the one running now.
        runs = [
            run(1, "02:00:00"),
            run(2, "02:05:00", conclusion="cancelled"),
            run(3, "02:06:00", conclusion="cancelled"),
            run(4, "02:07:00", conclusion="cancelled"),
            run(5, "02:10:00", status="in_progress", conclusion=None),
        ]
        jobs = {2: DEPLOY_NEVER_RAN, 3: [], 4: DEPLOY_NEVER_RAN}
        baseline, why = choose(runs, jobs, current="5")
        # Not run 4's commit (github.event.before): run 1's, what's running.
        self.assertEqual(baseline, sha(1))
        self.assertIn("run 1", why)

    def test_the_latest_success_wins(self):
        runs = [run(1, "01:00:00"), run(2, "02:00:00"), run(3, "03:00:00")]
        self.assertEqual(choose(runs)[0], sha(3))

    def test_order_is_by_start_not_by_list_position(self):
        runs = [run(1, "03:00:00"), run(3, "01:00:00"), run(2, "02:00:00")]
        self.assertEqual(choose(runs)[0], sha(1))

    def test_rerunning_an_old_run_makes_its_older_commit_the_baseline(self):
        # Run 2 deployed sha(2), then someone re-ran run 1, which deployed the
        # older sha(1) again. The apps now run sha(1).
        runs = [run(2, "02:00:00"), run(1, "03:00:00")]
        self.assertEqual(choose(runs)[0], sha(1))

    def test_failed_and_cancelled_runs_are_never_the_baseline(self):
        runs = [
            run(1, "01:00:00"),
            run(2, "02:00:00", conclusion="failure"),
            run(3, "03:00:00", conclusion="cancelled"),
        ]
        jobs = {2: GATE_FAILED, 3: DEPLOY_NEVER_RAN}
        self.assertEqual(choose(runs, jobs)[0], sha(1))

    def test_a_failed_roll_after_the_baseline_means_a_full_deploy(self):
        # A failed roll: run 2 decided to roll, the roll failed,
        # so run 2 failed. It never becomes the baseline, and since its Deploy
        # job ran (and may have rolled one app), the next run deploys in full.
        runs = [run(1, "01:00:00"), run(2, "02:00:00", conclusion="failure")]
        baseline, why = choose(runs, {2: DEPLOY_RAN})
        self.assertIsNone(baseline)
        self.assertIn("run 2", why)
        self.assertIn("Deploy job", why)

    def test_a_partial_deploy_hidden_behind_a_rerun_means_a_full_deploy(self):
        # Attempt 1 of run 2 deployed part of the system and
        # failed; attempt 2 (a re-run) failed its CI gate, so ITS Deploy job
        # was skipped. Reading only the latest attempt would trust run 1.
        jobs = {
            2: [
                {
                    "name": "Deploy (dev)",
                    "run_attempt": 1,
                    "conclusion": "failure",
                    "steps": [{"number": 1}],
                },
                {
                    "name": "Deploy (dev)",
                    "run_attempt": 2,
                    "conclusion": "skipped",
                    "steps": [],
                },
            ]
        }
        runs = [run(1, "01:00:00"), run(2, "02:00:00", conclusion="failure")]
        self.assertIsNone(choose(runs, jobs)[0])

    def test_a_deploy_cancelled_mid_run_means_a_full_deploy(self):
        runs = [run(1, "01:00:00"), run(2, "02:00:00", conclusion="cancelled")]
        jobs = {2: [{"name": "Deploy (dev)", "conclusion": "cancelled", "steps": [{}]}]}
        self.assertIsNone(choose(runs, jobs)[0])

    def test_a_manual_run_is_never_the_baseline_and_after_one_deploys_in_full(self):
        # A manual run's arguments ("--only jobs", "--skip-app-roll") can deploy
        # part of the system and still succeed.
        manual = run(2, "02:00:00", event="workflow_dispatch")
        self.assertIsNone(choose([manual])[0])
        runs = [run(1, "01:00:00"), manual]
        self.assertIsNone(choose(runs, {2: DEPLOY_RAN})[0])

    def test_a_manual_run_that_never_deployed_is_ignored(self):
        runs = [
            run(1, "01:00:00"),
            run(2, "02:00:00", event="workflow_dispatch", conclusion="failure"),
        ]
        self.assertEqual(choose(runs, {2: GATE_FAILED})[0], sha(1))

    def test_other_branches_and_the_current_run_are_ignored(self):
        runs = [
            run(1, "01:00:00"),
            run(2, "02:00:00", branch="main"),
            run(3, "03:00:00"),
        ]
        self.assertEqual(choose(runs, current="3")[0], sha(1))

    def test_no_successful_push_run_means_a_full_deploy(self):
        for runs in ([], [run(1, "01:00:00", conclusion="failure")]):
            with self.subTest(runs=len(runs)):
                baseline, why = choose(runs, {1: GATE_FAILED})
                self.assertIsNone(baseline)
                self.assertIn("no successful push run", why)

    def test_a_bad_head_sha_means_a_full_deploy(self):
        self.assertIsNone(choose([run(1, "01:00:00", head="not-a-sha")])[0])

    def test_jobs_that_cannot_be_read_mean_a_full_deploy(self):
        def boom(rid):
            raise OSError("api down")

        runs = [run(1, "01:00:00"), run(2, "02:00:00", conclusion="failure")]
        baseline, why = B.choose_baseline(runs, boom, branch="dev", current_run_id="9")
        self.assertIsNone(baseline)
        self.assertIn("cannot read the jobs", why)

    def test_too_many_later_runs_to_vet_means_a_full_deploy(self):
        runs = [run(1, "00:00:00")] + [
            run(100 + i, f"01:{i:02d}:00", conclusion="cancelled")
            for i in range(B.MAX_LATER_RUNS + 1)
        ]
        self.assertIsNone(choose(runs)[0])


class TestJobsOfEveryAttempt(unittest.TestCase):
    """GitHub.jobs reads every attempt's jobs, every page."""

    def _github(self, pages):
        calls = []

        class Paged(B.GitHub):
            def _get(self, path, query):
                calls.append((path, dict(query)))
                return pages[query["page"] - 1]

        return Paged("https://api.example.invalid", "o/r", "t"), calls

    def test_it_asks_for_all_attempts(self):
        gh, calls = self._github(
            [{"total_count": 1, "jobs": [{"name": "Deploy (dev)"}]}]
        )
        self.assertEqual(len(gh.jobs(7)), 1)
        path, query = calls[0]
        self.assertEqual(path, "/actions/runs/7/jobs")
        self.assertEqual(query["filter"], "all")

    def test_it_follows_every_page(self):
        full = [{"name": f"job {i}"} for i in range(B.JOBS_PER_PAGE)]
        pages = [
            {"total_count": B.JOBS_PER_PAGE + 2, "jobs": full},
            {
                "total_count": B.JOBS_PER_PAGE + 2,
                "jobs": [{"name": "a"}, {"name": "b"}],
            },
        ]
        gh, calls = self._github(pages)
        self.assertEqual(len(gh.jobs(7)), B.JOBS_PER_PAGE + 2)
        self.assertEqual([q["page"] for _p, q in calls], [1, 2])

    def test_too_many_pages_raises_so_the_caller_deploys_in_full(self):
        full = {"total_count": 10_000, "jobs": [{}] * B.JOBS_PER_PAGE}
        gh, _calls = self._github([full] * B.MAX_JOB_PAGES)
        with self.assertRaises(RuntimeError):
            gh.jobs(7)
        runs = [run(1, "01:00:00"), run(2, "02:00:00", conclusion="failure")]
        baseline, why = B.choose_baseline(
            runs, gh.jobs, branch="dev", current_run_id="9"
        )
        self.assertIsNone(baseline)
        self.assertIn("cannot read the jobs", why)


def _clock(i: int) -> str:
    return f"{i // 3600:02d}:{(i // 60) % 60:02d}:{i % 60:02d}"


class TestTheWholeRunHistory(unittest.TestCase):
    """GitHub.runs reads every page; a history read in part deploys in full.

    The list API orders runs by creation and the resolver
    read only its first 50. Re-running an old run starts it again without
    moving it up the list, so its redeploy of older code went unseen and the
    newest success on page 1 became the baseline.
    """

    N = B.RUNS_PER_PAGE + 50

    def _history(self):
        # Runs 1..N in creation order, one a second; run 1 was re-run last, so
        # the apps run sha(1). Newest-created first, as the API lists them.
        runs = [run(i, _clock(i)) for i in range(2, self.N + 1)]
        runs.append(run(1, "23:00:00"))
        return sorted(runs, key=lambda r: r["id"], reverse=True)

    def _factory(self, history, total=None, calls=None):
        calls = [] if calls is None else calls

        class Paged(B.GitHub):
            def _get(self, path, query):
                calls.append((path, dict(query)))
                if path.endswith("/jobs"):
                    return {"total_count": 0, "jobs": []}
                size, page = query["per_page"], query["page"]
                return {
                    "total_count": len(history) if total is None else total,
                    "workflow_runs": history[(page - 1) * size : page * size],
                }

        return lambda api, repo, token: Paged(api, repo, token)

    def test_every_page_is_read_and_the_rerun_old_run_is_the_baseline(self):
        calls = []
        baseline, why = B.resolve(ENV, self._factory(self._history(), calls=calls))
        self.assertEqual(baseline, sha(1))
        self.assertIn("run 1,", why)
        pages = [q["page"] for p, q in calls if p.endswith("/runs")]
        self.assertEqual(pages, [1, 2])
        self.assertTrue(all(q["per_page"] == 100 for p, q in calls if "page" in q))

    def test_a_truncated_history_never_picks_a_newer_run_and_deploys_in_full(self):
        # Page 1 alone would make run N the baseline and
        # skip rolling the app back from sha(1).
        with mock.patch.object(B, "MAX_RUN_PAGES", 1):
            baseline, why = B.resolve(ENV, self._factory(self._history()))
        self.assertIsNone(baseline)
        self.assertNotEqual(baseline, sha(self.N))
        self.assertIn("incomplete run history", why)
        self.assertIn(f"read {B.RUNS_PER_PAGE} of {self.N}", why)

    def test_pages_that_end_before_total_count_deploy_in_full(self):
        history = self._history()[:40]
        baseline, why = B.resolve(ENV, self._factory(history, total=self.N))
        self.assertIsNone(baseline)
        self.assertIn("incomplete run history", why)

    def test_a_run_repeated_across_pages_is_counted_once(self):
        # A run created mid-read shifts the list by one: page 2 repeats the
        # last run of page 1, and total_count grows. Not every run was read.
        history = self._history()
        pages = [
            {"total_count": self.N, "workflow_runs": history[: B.RUNS_PER_PAGE]},
            {
                "total_count": self.N + 1,
                "workflow_runs": history[B.RUNS_PER_PAGE - 1 :],
            },
        ]

        class Shifted(B.GitHub):
            def _get(self, path, query):
                return pages[query["page"] - 1]

        with self.assertRaises(B.IncompleteHistory):
            Shifted("https://api.example.invalid", "o/r", "t").runs("dev")

    def test_a_short_history_is_one_page(self):
        calls = []
        history = self._history()[:3]
        self.assertEqual(
            len(
                B.GitHub.runs(
                    self._factory(history, calls=calls)("a", "o/r", "t"), "dev"
                )
            ),
            3,
        )
        self.assertEqual(len(calls), 1)

    def test_the_cap_covers_todays_history_with_headroom(self):
        # CD's run_number was 105 on 2026-11-20, across dev and main.
        self.assertGreaterEqual(B.RUNS_PER_PAGE * B.MAX_RUN_PAGES, 1000)


class _FakeGitHub:
    def __init__(self, runs=None, error=None):
        self._runs = runs or []
        self._error = error
        self.calls = []

    def __call__(self, api, repo, token):
        self.calls.append((api, repo, token))
        return self

    def runs(self, branch):
        if self._error:
            raise self._error
        return self._runs

    def jobs(self, run_id):
        return []


ENV = {
    "GH_TOKEN": "t",
    "GITHUB_REPOSITORY": "o/r",
    "GITHUB_REF_NAME": "dev",
    "GITHUB_RUN_ID": "999",
    "GITHUB_API_URL": "https://api.example.invalid",
}


class TestResolveFailsClosed(unittest.TestCase):
    def test_it_reads_this_repos_runs_with_the_job_token(self):
        gh = _FakeGitHub([run(1, "01:00:00")])
        self.assertEqual(B.resolve(ENV, gh)[0], sha(1))
        self.assertEqual(gh.calls, [("https://api.example.invalid", "o/r", "t")])

    def test_an_api_error_means_a_full_deploy(self):
        baseline, why = B.resolve(ENV, _FakeGitHub(error=OSError("403")))
        self.assertIsNone(baseline)
        self.assertIn("cannot list", why)

    def test_missing_environment_means_a_full_deploy(self):
        for key in ("GH_TOKEN", "GITHUB_REPOSITORY", "GITHUB_REF_NAME"):
            with self.subTest(missing=key):
                env = {k: v for k, v in ENV.items() if k != key}
                gh = _FakeGitHub([run(1, "01:00:00")])
                self.assertIsNone(B.resolve(env, gh)[0])
                self.assertEqual(gh.calls, [])

    def test_main_prints_one_output_line_and_the_reason_to_stderr(self):
        out, err = io.StringIO(), io.StringIO()
        with (
            mock.patch.object(B, "resolve", return_value=(None, "why not")),
            contextlib.redirect_stdout(out),
            contextlib.redirect_stderr(err),
        ):
            self.assertEqual(B.main(), 0)
        self.assertEqual(out.getvalue(), "sha=\n")
        self.assertIn("full deploy: why not", err.getvalue())

        out, err = io.StringIO(), io.StringIO()
        with (
            mock.patch.object(B, "resolve", return_value=(sha(7), "run 7")),
            contextlib.redirect_stdout(out),
            contextlib.redirect_stderr(err),
        ):
            B.main()
        self.assertEqual(out.getvalue(), f"sha={sha(7)}\n")
        self.assertIn(sha(7), err.getvalue())

    def test_the_script_runs_standalone_without_a_token(self):
        # How the workflow step runs it: no third-party imports, and no token
        # (here) gives the fail-closed line rather than a crash.
        env = {"PATH": "/usr/bin:/bin"}
        done = subprocess.run(
            [sys.executable, str(REPO / "scripts" / "cd_gate_baseline.py")],
            capture_output=True,
            text=True,
            env=env,
            check=True,
        )
        self.assertEqual(done.stdout, "sha=\n")
        self.assertIn("full deploy", done.stderr)


class TestTheBaselineIsItselfAGateInput(unittest.TestCase):
    def test_a_change_to_the_baseline_resolver_deploys_in_full(self):
        self.assertTrue(G.decide(["scripts/cd_gate_baseline.py"]).full)


if __name__ == "__main__":
    unittest.main()
