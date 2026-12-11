"""The ingest poll and the upload kick (services/ingest_poll.py).

Run from reviewer_app/ as the working directory:
  python3 -m unittest tests.test_ingest_poll

Every way a document arrives must run lakercm-documents-refresh. An upload
starts it; the poll is the safety net for files dropped straight into
documents_input, because file events never fire in this workspace. Pinned:

  * which files count (bronze's suffixes, any case, at least 120 s old = the
    skew, newer than the latest SUCCESS's start less the skew), and that only
    an exact SUCCESS moves that watermark, so a load_chunks that fails on a
    new hole keeps the file waiting;
  * when a tick kicks and when it doesn't: a queued or pending run, a running
    run that started after the newest file, a backoff after a failed run that
    doubles per failure in a row and only paces files that run saw (a newer
    file kicks at once);
  * the watermark and the failures in a row, for /health;
  * the idempotency token: the same backlog makes the same token, and a newly
    finished run makes a new one;
  * a tick reads only the Files and Jobs APIs and never raises;
  * /health's prep holes: the latest finished run's last load_chunks
    attempt, read once per run (green exit JSON or red error), a skipped
    check as null, and a run with no counts keeps the reading before it; a
    failed read shows on /health and is retried without failing the tick;
  * the poll is off on a preview slot, at 0 s, and without a job id;
  * the upload kick skips when a run is queued or pending and runs otherwise.
"""

from __future__ import annotations

import asyncio
import json
import os
import sys
import unittest

_APP_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _APP_DIR not in sys.path:
    sys.path.insert(0, _APP_DIR)

from databricks.sdk import errors as sdk_errors  # noqa: E402
from databricks.sdk.service import files as sdk_files  # noqa: E402
from databricks.sdk.service import jobs as sdk_jobs  # noqa: E402

from tests._isolation import IsolatedModules  # noqa: E402

_ISOLATION = IsolatedModules()
ip = None

MIN = 60_000
NOW = 1_795_000_000_000  # ms
JOB = 4242
DIR = "/Volumes/cat/sch/documents_input"


def setUpModule():
    global ip
    _ISOLATION.start(fresh=("services.ingest_poll",))
    import services.ingest_poll as _mod

    ip = _mod


def tearDownModule():
    _ISOLATION.stop()


def f(name: str, age_ms: int):
    return ip.FileView(path=f"{DIR}/{name}", mtime_ms=NOW - age_ms)


def run(run_id, lifecycle, result="", start_ago=None, end_ago=None):
    return ip.RunView(
        run_id=run_id,
        lifecycle=lifecycle,
        result=result,
        start_ms=None if start_ago is None else NOW - start_ago,
        end_ms=None if end_ago is None else NOW - end_ago,
    )


def ok(run_id, start_ago, end_ago):
    return run(run_id, "TERMINATED", "SUCCESS", start_ago, end_ago)


class WhichFilesCountTest(unittest.TestCase):
    def test_bronze_suffixes_in_any_case(self):
        for name in ("a.pdf", "b.PDF", "c.png", "d.JPG", "e.jpeg", "f.JpEg"):
            self.assertTrue(ip.is_ingest_file(name), name)
        for name in ("a.txt", "b.pdf.tmp", "c", "", "pdf", "d.tiff", "e.gif"):
            self.assertFalse(ip.is_ingest_file(name), name)

    def test_with_no_success_every_old_enough_file_waits(self):
        plan = ip.plan_tick(NOW, [f("a.pdf", 10 * MIN), f("b.pdf", 2 * MIN)], [], [])
        self.assertTrue(plan.kick)
        self.assertEqual(plan.waiting, 2)
        self.assertIsNone(plan.watermark_ms)
        self.assertEqual(plan.oldest_waiting_age_s, 600.0)
        self.assertEqual(plan.newest.path, f"{DIR}/b.pdf")

    def test_a_file_younger_than_the_skew_waits_for_a_later_tick(self):
        # MIN_AGE = SKEW: the run a kick starts always covers the newest file.
        self.assertEqual(ip.MIN_AGE_MS, ip.SKEW_MS)
        self.assertEqual(ip.MIN_AGE_MS, 120_000)
        plan = ip.plan_tick(NOW, [f("young.pdf", 119_000)], [], [])
        self.assertFalse(plan.kick)
        self.assertEqual(plan.waiting, 0)
        plan = ip.plan_tick(NOW, [f("young.pdf", 120_000)], [], [])
        self.assertTrue(plan.kick)

    def test_the_watermark_is_the_last_success_start_less_the_skew(self):
        # The last SUCCESS started 20 min ago. A file 2 min older than that is
        # done. One 1 min older is inside the skew, so it still waits.
        history = [ok(7, start_ago=20 * MIN, end_ago=12 * MIN)]
        files = [f("done.pdf", 22 * MIN), f("edge.pdf", 21 * MIN)]
        plan = ip.plan_tick(NOW, files, [], history)
        self.assertEqual(plan.watermark_ms, NOW - 20 * MIN - ip.SKEW_MS)
        self.assertEqual(plan.waiting, 1)
        self.assertEqual(plan.newest.path, f"{DIR}/edge.pdf")
        self.assertTrue(plan.kick)

    def test_only_an_exact_success_moves_the_watermark(self):
        # SUCCESS_WITH_FAILURES: refresh failed, its ALL_DONE tasks passed. The
        # file it started after is not done, so the older SUCCESS still rules.
        history = [
            run(9, "TERMINATED", "SUCCESS_WITH_FAILURES", 30 * MIN, 20 * MIN),
            ok(8, start_ago=60 * MIN, end_ago=50 * MIN),
        ]
        plan = ip.plan_tick(NOW, [f("a.pdf", 40 * MIN)], [], history)
        self.assertEqual(plan.watermark_ms, NOW - 60 * MIN - ip.SKEW_MS)
        self.assertEqual(plan.waiting, 1)
        self.assertTrue(plan.kick)

    def test_a_failed_load_keeps_an_unindexed_file_waiting(self):
        # A repro: ai_prep_search returned nothing
        # for b.pdf. load_chunks now fails that run (scripts/tests/
        # test_load_chunks_exit.py), so the older SUCCESS stays the watermark
        # and b.pdf keeps waiting instead of being forgotten.
        history = [
            run(9, "TERMINATED", "FAILED", 30 * MIN, 20 * MIN),
            ok(8, start_ago=60 * MIN, end_ago=50 * MIN),
        ]
        plan = ip.plan_tick(NOW, [f("b.pdf", 40 * MIN)], [], history)
        self.assertEqual(plan.watermark_ms, NOW - 60 * MIN - ip.SKEW_MS)
        self.assertEqual(plan.waiting, 1)
        self.assertEqual(plan.newest.path, f"{DIR}/b.pdf")

    def test_nothing_waiting_never_kicks(self):
        history = [ok(7, start_ago=5 * MIN, end_ago=2 * MIN)]
        plan = ip.plan_tick(NOW, [f("old.pdf", 30 * MIN)], [], history)
        self.assertFalse(plan.kick)
        self.assertEqual(plan.waiting, 0)
        self.assertIsNone(plan.oldest_waiting_age_s)


class WhenATickKicksTest(unittest.TestCase):
    def setUp(self):
        self.FILES = [f("a.pdf", 5 * MIN)]

    def test_a_queued_pending_or_blocked_run_will_see_the_files(self):
        for state in ("QUEUED", "PENDING", "BLOCKED"):
            with self.subTest(state=state):
                plan = ip.plan_tick(NOW, self.FILES, [run(11, state)], [])
                self.assertFalse(plan.kick)
                self.assertIn(state, plan.reason)
                self.assertEqual(plan.waiting, 1)

    def test_a_run_that_started_before_the_newest_file_gets_one_follow_up(self):
        # Started 1 min after the file: inside the skew, so it may have listed
        # the volume before the file landed.
        active = [run(12, "RUNNING", start_ago=4 * MIN)]
        plan = ip.plan_tick(NOW, self.FILES, active, [])
        self.assertTrue(plan.kick)

    def test_a_run_that_started_after_the_newest_file_will_see_it(self):
        active = [run(12, "RUNNING", start_ago=5 * MIN - ip.SKEW_MS)]
        plan = ip.plan_tick(NOW, self.FILES, active, [])
        self.assertFalse(plan.kick)
        self.assertIn("run 12", plan.reason)

    def test_a_failed_or_canceled_run_backs_off_for_15_min(self):
        # The run started 20 min ago, 5 min after the file landed: it saw it,
        # so another run now would be a retry.
        seen = [f("a.pdf", 25 * MIN)]
        for result in ("FAILED", "CANCELED", "TIMEDOUT", "SUCCESS_WITH_FAILURES"):
            with self.subTest(result=result):
                failed = [run(13, "TERMINATED", result, 20 * MIN, 14 * MIN)]
                plan = ip.plan_tick(NOW, seen, [], failed)
                self.assertFalse(plan.kick, plan.reason)
                self.assertIn("backing off", plan.reason)
                later = [run(13, "TERMINATED", result, 20 * MIN, 16 * MIN)]
                self.assertTrue(ip.plan_tick(NOW, seen, [], later).kick)

    def test_a_file_no_run_has_seen_kicks_through_the_backoff(self):
        # The failed run started 20 min ago and a.pdf
        # landed 5 min ago, so no run has seen it. Waiting out the backoff
        # would hold it (and bronze/gold, the review queue) for up to 4 h.
        failed = [run(13, "TERMINATED", "FAILED", 20 * MIN, 1 * MIN)]
        plan = ip.plan_tick(NOW, self.FILES, [], failed)
        self.assertTrue(plan.kick, plan.reason)
        # The edge: a run that started exactly SKEW_MS after the file saw it.
        edge = [f("a.pdf", 20 * MIN + ip.SKEW_MS)]
        self.assertFalse(ip.plan_tick(NOW, edge, [], failed).kick)
        inside = [f("a.pdf", 20 * MIN + ip.SKEW_MS - 1)]
        self.assertTrue(ip.plan_tick(NOW, inside, [], failed).kick)

    def test_a_failed_run_with_no_start_time_still_backs_off(self):
        # It may have failed before it started; kicking every tick would loop.
        failed = [run(13, "INTERNAL_ERROR", "FAILED", None, 1 * MIN)]
        plan = ip.plan_tick(NOW, self.FILES, [], failed)
        self.assertFalse(plan.kick)
        self.assertIn("backing off", plan.reason)

    def test_the_backoff_doubles_per_failure_in_a_row_up_to_4_h(self):
        def fails(n):
            return [run(100 - i, "TERMINATED", "FAILED", 0, 0) for i in range(n)]

        self.assertEqual(ip.failure_backoff_ms([]), 0)
        self.assertEqual(ip.failure_backoff_ms([ok(1, 0, 0)] + fails(3)), 0)
        self.assertEqual(ip.failure_backoff_ms(fails(1)), 15 * MIN)
        self.assertEqual(ip.failure_backoff_ms(fails(2) + [ok(1, 0, 0)]), 30 * MIN)
        self.assertEqual(ip.failure_backoff_ms(fails(3)), 60 * MIN)
        self.assertEqual(ip.failure_backoff_ms(fails(9)), 240 * MIN)
        self.assertEqual(ip.failure_backoff_ms(fails(100)), 240 * MIN)

        two_failures = [
            run(14, "TERMINATED", "FAILED", 40 * MIN, 20 * MIN),
            run(13, "TERMINATED", "FAILED", 60 * MIN, 50 * MIN),
        ]
        seen = [f("a.pdf", 45 * MIN)]
        plan = ip.plan_tick(NOW, seen, [], two_failures)
        self.assertFalse(plan.kick, "20 min after the second failure is < 30 min")
        self.assertEqual(plan.consecutive_failures, 2)

    def test_a_success_ends_the_backoff(self):
        history = [ok(15, 40 * MIN, 1 * MIN)]
        plan = ip.plan_tick(NOW, self.FILES, [], history)
        self.assertTrue(plan.kick)
        self.assertEqual(plan.consecutive_failures, 0)


class TokenTest(unittest.TestCase):
    def setUp(self):
        self.FILES = [f("a.pdf", 10 * MIN), f("b.pdf", 5 * MIN)]

    def test_the_same_backlog_makes_the_same_token(self):
        failed = [run(13, "TERMINATED", "FAILED", 60 * MIN, 30 * MIN)]
        one = ip.plan_tick(NOW, self.FILES, [], failed)
        two = ip.plan_tick(NOW + 7_000, list(reversed(self.FILES)), [], failed)
        self.assertTrue(one.kick and two.kick)
        self.assertEqual(one.token, two.token)
        self.assertEqual(len(one.token), 64)  # the Jobs API's limit

    def test_a_new_finished_run_or_newest_file_makes_a_new_token(self):
        failed = [run(13, "TERMINATED", "FAILED", 60 * MIN, 30 * MIN)]
        base = ip.plan_tick(NOW, self.FILES, [], failed).token
        # Run 13's retry (run 14) has ended too: the next kick is a new run.
        retried = [run(14, "TERMINATED", "FAILED", 28 * MIN, 20 * MIN)]
        retry = ip.plan_tick(NOW, self.FILES, [], retried)
        self.assertTrue(retry.kick)
        self.assertNotEqual(base, retry.token)
        more = self.FILES + [f("c.pdf", 2 * MIN)]
        self.assertNotEqual(base, ip.plan_tick(NOW, more, [], failed).token)


class RunViewTest(unittest.TestCase):
    def test_reads_the_classic_state(self):
        view = ip.run_view(
            sdk_jobs.BaseRun(
                run_id=5,
                start_time=NOW - MIN,
                end_time=NOW,
                state=sdk_jobs.RunState(
                    life_cycle_state=sdk_jobs.RunLifeCycleState.TERMINATED,
                    result_state=sdk_jobs.RunResultState.SUCCESS,
                ),
            )
        )
        self.assertEqual(view, ip.RunView(5, "TERMINATED", "SUCCESS", NOW - MIN, NOW))

    def test_falls_back_to_the_2_2_status(self):
        view = ip.run_view(
            sdk_jobs.BaseRun(
                run_id=6,
                start_time=NOW,
                status=sdk_jobs.RunStatus(
                    state=sdk_jobs.RunLifecycleStateV2State.QUEUED
                ),
            )
        )
        self.assertEqual(view.lifecycle, "QUEUED")
        self.assertEqual(view.result, "")
        self.assertIsNone(view.end_ms)


def _denied(message):
    """What the SDK raises on a 403: /health shows its error code."""
    return sdk_errors.PermissionDenied(message, error_code="PERMISSION_DENIED")


class _Waiter:
    def __init__(self, run_id):
        self.response = sdk_jobs.RunNowResponse(run_id=run_id)


class _Jobs:
    def __init__(
        self,
        active=(),
        completed=(),
        fail=None,
        runs=None,
        outputs=None,
        read_fail=None,
    ):
        """`runs`: {run_id: sdk Run} for get_run; `outputs`: {task run_id: RunOutput}."""
        self.active = list(active)
        self.completed = list(completed)
        self.fail = fail
        self.runs = dict(runs or {})
        self.outputs = dict(outputs or {})
        self.read_fail = read_fail
        self.list_calls = []
        self.run_now_calls = []
        self.completed_read = 0
        self.get_run_calls = []
        self.get_run_output_calls = []

    def get_run(self, run_id, **_kw):
        self.get_run_calls.append(run_id)
        if self.read_fail:
            raise self.read_fail
        return self.runs.get(run_id, sdk_jobs.Run(run_id=run_id, tasks=[]))

    def get_run_output(self, run_id):
        self.get_run_output_calls.append(run_id)
        return self.outputs[run_id]

    def list_runs(self, **kw):
        self.list_calls.append(kw)
        if self.fail:
            raise self.fail
        if kw.get("active_only"):
            return iter(self.active)

        def gen():
            for r in self.completed:
                self.completed_read += 1
                yield r

        return gen()

    def run_now(self, **kw):
        self.run_now_calls.append(kw)
        return _Waiter(9001)


class _Files:
    def __init__(self, entries):
        self.entries = entries
        self.listed = []

    def list_directory_contents(self, directory_path):
        self.listed.append(directory_path)
        return iter(self.entries)


class _Client:
    """Only `files` and `jobs`: touching anything else (postgres) is an error."""

    __slots__ = ("files", "jobs")

    def __init__(self, files, jobs):
        self.files = files
        self.jobs = jobs


def _entry(name, age_ms, is_dir=False):
    return sdk_files.DirectoryEntry(
        name=name,
        path=f"{DIR}/{name}",
        is_directory=is_dir,
        last_modified=NOW - age_ms,
    )


def _sdk_run(run_id, lifecycle, result=None, start_ago=0, end_ago=None):
    return sdk_jobs.BaseRun(
        run_id=run_id,
        start_time=NOW - start_ago,
        end_time=None if end_ago is None else NOW - end_ago,
        state=sdk_jobs.RunState(
            life_cycle_state=sdk_jobs.RunLifeCycleState(lifecycle),
            result_state=sdk_jobs.RunResultState(result) if result else None,
        ),
    )


def _poll(client, **kw):
    kw.setdefault("job_id", JOB)
    kw.setdefault("directory", DIR)
    kw.setdefault("interval_s", 120)
    return ip.IngestPoll(client, clock=lambda: NOW / 1000, **kw)


class TickTest(unittest.TestCase):
    def test_a_tick_lists_reads_runs_and_kicks_with_the_token(self):
        files = _Files(
            [
                _entry("drop.PDF", 3 * MIN),
                _entry("notes.txt", 3 * MIN),
                _entry("archive", 3 * MIN, is_dir=True),
            ]
        )
        jobs = _Jobs(
            completed=[_sdk_run(3, "TERMINATED", "SUCCESS", 30 * MIN, 25 * MIN)]
        )
        poll = _poll(_Client(files, jobs))
        plan = poll.tick()

        self.assertEqual(files.listed, [DIR])
        self.assertTrue(plan.kick)
        self.assertEqual(plan.waiting, 1)
        (call,) = jobs.run_now_calls
        self.assertEqual(call["job_id"], JOB)
        self.assertEqual(call["job_parameters"], {"trigger_source": "poll"})
        self.assertEqual(call["idempotency_token"], plan.token)
        self.assertEqual(
            {k: v for k, v in jobs.list_calls[0].items()},
            {"job_id": JOB, "active_only": True},
        )
        self.assertTrue(jobs.list_calls[1]["completed_only"])
        self.assertLess(jobs.list_calls[1]["limit"], 25)

        status = poll.status()
        self.assertTrue(status["enabled"])
        self.assertEqual(status["interval_s"], 120)
        self.assertEqual(status["files_waiting"], 1)
        self.assertEqual(status["oldest_waiting_age_s"], 180.0)
        self.assertEqual(status["last_kick_run_id"], 9001)
        self.assertIn("drop.PDF", status["last_kick_reason"])
        self.assertIsNotNone(status["last_tick_at"])
        self.assertEqual(status["last_kick_at"], status["last_tick_at"])
        self.assertIsNone(status["last_error"])
        # The watermark and the failures in a row, both
        # already computed by the plan.
        self.assertEqual(status["watermark_at"], ip._iso(NOW - 30 * MIN - ip.SKEW_MS))
        self.assertEqual(status["consecutive_failures"], 0)
        for field in (
            "enabled",
            "interval_s",
            "last_tick_at",
            "files_waiting",
            "oldest_waiting_age_s",
            "last_kick_at",
            "last_kick_run_id",
            "last_kick_reason",
            "last_error",
            "watermark_at",
            "consecutive_failures",
            "prep_holes",
        ):
            self.assertIn(field, status)

    def test_with_no_success_the_watermark_is_none_and_failures_count(self):
        completed = [_sdk_run(10 - i, "TERMINATED", "FAILED", 0, 0) for i in range(3)]
        poll = _poll(_Client(_Files([]), _Jobs(completed=completed)))
        poll.tick()
        self.assertIsNone(poll.status()["watermark_at"])
        self.assertEqual(poll.status()["consecutive_failures"], 3)

    def test_the_history_read_stops_at_the_latest_success(self):
        completed = [_sdk_run(10 - i, "TERMINATED", "FAILED", 0, 0) for i in range(3)]
        completed.append(_sdk_run(6, "TERMINATED", "SUCCESS", 99 * MIN, 98 * MIN))
        completed += [_sdk_run(5 - i, "TERMINATED", "SUCCESS", 0, 0) for i in range(5)]
        jobs = _Jobs(completed=completed)
        _poll(_Client(_Files([]), jobs)).tick()
        self.assertEqual(jobs.completed_read, 4)

    def test_a_queued_run_means_no_kick(self):
        jobs = _Jobs(active=[_sdk_run(4, "QUEUED")])
        poll = _poll(_Client(_Files([_entry("a.pdf", 5 * MIN)]), jobs))
        poll.tick()
        self.assertEqual(jobs.run_now_calls, [])
        self.assertEqual(poll.status()["files_waiting"], 1)
        self.assertIn("QUEUED", poll.status()["last_decision"])

    def test_a_failed_read_is_reported_not_raised(self):
        jobs = _Jobs(fail=_denied("no CAN_MANAGE_RUN"))
        poll = _poll(_Client(_Files([_entry("a.pdf", 5 * MIN)]), jobs))
        self.assertIsNone(poll.tick())
        # The SDK error's code, not its message.
        self.assertIn("PERMISSION_DENIED", poll.status()["last_error"])
        self.assertNotIn("CAN_MANAGE_RUN", poll.status()["last_error"])
        self.assertEqual(jobs.run_now_calls, [])

    def test_the_loop_ticks_and_stops(self):
        jobs = _Jobs()
        poll = _poll(_Client(_Files([]), jobs), interval_s=3600)

        async def go():
            poll.start()
            for _ in range(100):
                if jobs.list_calls:
                    break
                await asyncio.sleep(0.01)
            await poll.stop()

        asyncio.run(go())
        self.assertTrue(jobs.list_calls)
        self.assertIsNone(poll._task)


def _job_run(run_id, *attempts, end_ago=0):
    """A finished run whose tasks are refresh, then load_chunks `attempts`.

    Each attempt is (task run id, its end, minutes ago).
    """
    tasks = [sdk_jobs.RunTask(task_key="refresh", run_id=run_id * 10, attempt_number=0)]
    tasks += [
        sdk_jobs.RunTask(
            task_key="load_chunks",
            run_id=task_run,
            attempt_number=n,
            end_time=NOW - ended * MIN,
        )
        for n, (task_run, ended) in enumerate(attempts)
    ]
    return sdk_jobs.Run(run_id=run_id, end_time=NOW - end_ago, tasks=tasks)


def _exit(**counts):
    return sdk_jobs.RunOutput(
        notebook_output=sdk_jobs.NotebookOutput(result=json.dumps(counts))
    )


GREEN = {
    "documents_written": 1,
    "chunks_written": 4,
    "standing_prep_holes": 2,
    "standing_prep_holes_first": ["a", "b"],
    "new_prep_holes": 0,
    "new_hole_check": "ran",
    "prep_holes_repaired": 1,
    "prep_holes_repair_failed": 2,
}


class PrepHolesOnHealthTest(unittest.TestCase):
    """/health shows load_chunks' standing holes, from the Jobs API."""

    def test_the_latest_finished_runs_last_load_chunks_attempt(self):
        jobs = _Jobs(
            completed=[_sdk_run(7, "TERMINATED", "SUCCESS", 30 * MIN, 25 * MIN)],
            runs={7: _job_run(7, (71, 27), (72, 25))},
            outputs={72: _exit(**GREEN)},
        )
        poll = _poll(_Client(_Files([]), jobs))
        poll.tick()
        self.assertEqual(jobs.get_run_calls, [7])
        self.assertEqual(jobs.get_run_output_calls, [72])
        self.assertEqual(
            poll.status()["prep_holes"],
            {
                "standing": 2,
                "new": 0,
                "new_hole_check": "ran",
                "repaired": 1,
                "run_id": 7,
                "checked_at": ip._iso(NOW - 25 * MIN),
                "error": None,
            },
        )

    def test_it_reads_each_finished_run_once_not_every_tick(self):
        jobs = _Jobs(
            completed=[_sdk_run(7, "TERMINATED", "SUCCESS", 30 * MIN, 25 * MIN)],
            runs={7: _job_run(7, (72, 25))},
            outputs={72: _exit(**GREEN)},
        )
        poll = _poll(_Client(_Files([]), jobs))
        poll.tick()
        poll.tick()
        self.assertEqual(jobs.get_run_calls, [7])
        # A newer finished run is read on the next tick.
        jobs.completed.insert(0, _sdk_run(8, "TERMINATED", "FAILED", 10 * MIN, 5 * MIN))
        jobs.runs[8] = _job_run(8, (82, 5))
        jobs.outputs[82] = sdk_jobs.RunOutput(
            error="RuntimeError: load_chunks left documents unindexed "
            "(standing prep holes: 3, new: 1, repaired: 0): 1 new prep hole(s) ..."
        )
        poll.tick()
        self.assertEqual(jobs.get_run_calls, [7, 8])
        holes = poll.status()["prep_holes"]
        self.assertEqual((holes["standing"], holes["new"], holes["run_id"]), (3, 1, 8))

    def test_a_skipped_check_reads_as_null_not_0(self):
        jobs = _Jobs(
            completed=[_sdk_run(7, "TERMINATED", "SUCCESS", 30 * MIN, 25 * MIN)],
            runs={7: _job_run(7, (72, 25))},
            outputs={
                72: _exit(
                    **{**GREEN, "new_prep_holes": None, "new_hole_check": "skipped"}
                )
            },
        )
        poll = _poll(_Client(_Files([]), jobs))
        poll.tick()
        holes = poll.status()["prep_holes"]
        self.assertIsNone(holes["new"])
        self.assertEqual(holes["new_hole_check"], "skipped")

    def test_an_exit_from_before_w6b_still_reads(self):
        old = {k: GREEN[k] for k in ("standing_prep_holes", "new_prep_holes")}
        jobs = _Jobs(
            completed=[_sdk_run(7, "TERMINATED", "SUCCESS", 30 * MIN, 25 * MIN)],
            runs={7: _job_run(7, (72, 25))},
            outputs={72: _exit(**old)},
        )
        poll = _poll(_Client(_Files([]), jobs))
        poll.tick()
        holes = poll.status()["prep_holes"]
        self.assertEqual(holes["standing"], 2)
        # Its 0 can't be told from a skipped check: unknown.
        self.assertIsNone(holes["new"])
        self.assertIsNone(holes["new_hole_check"])
        self.assertIsNone(holes["repaired"])

    def test_a_run_with_no_counts_keeps_the_reading_before_it(self):
        jobs = _Jobs(
            completed=[_sdk_run(7, "TERMINATED", "SUCCESS", 30 * MIN, 25 * MIN)],
            runs={7: _job_run(7, (72, 25))},
            outputs={72: _exit(**GREEN)},
        )
        poll = _poll(_Client(_Files([]), jobs))
        poll.tick()
        for run_id, output in (
            # Canceled before load_chunks ran: no attempt at all.
            (8, None),
            # load_chunks failed before its check (here: Lakebase login).
            (9, sdk_jobs.RunOutput(error="OperationalError: OAuth: not authorized")),
            # No silver table yet: a clean exit with no counts.
            (
                10,
                sdk_jobs.RunOutput(
                    notebook_output=sdk_jobs.NotebookOutput(result="no-source-table")
                ),
            ),
        ):
            with self.subTest(run_id=run_id):
                jobs.completed.insert(0, _sdk_run(run_id, "TERMINATED", "FAILED", 0, 0))
                if output is None:
                    jobs.runs[run_id] = sdk_jobs.Run(run_id=run_id, tasks=[])
                else:
                    jobs.runs[run_id] = _job_run(run_id, (run_id * 10 + 2, 1))
                    jobs.outputs[run_id * 10 + 2] = output
                poll.tick()
                holes = poll.status()["prep_holes"]
                self.assertEqual((holes["standing"], holes["run_id"]), (2, 7))
                self.assertIsNone(holes["error"])
        self.assertEqual(jobs.get_run_calls, [7, 8, 9, 10])

    def test_a_failed_read_is_shown_and_retried_without_failing_the_tick(self):
        jobs = _Jobs(
            completed=[_sdk_run(7, "TERMINATED", "SUCCESS", 30 * MIN, 25 * MIN)],
            runs={7: _job_run(7, (72, 25))},
            outputs={72: _exit(**GREEN)},
            read_fail=_denied("no CAN_VIEW"),
        )
        poll = _poll(_Client(_Files([_entry("a.pdf", 5 * MIN)]), jobs))
        plan = poll.tick()
        self.assertIsNotNone(plan)  # the kick decision still ran
        status = poll.status()
        self.assertIsNone(status["last_error"])
        self.assertIn("PERMISSION_DENIED", status["prep_holes"]["error"])
        self.assertNotIn("CAN_VIEW", status["prep_holes"]["error"])
        self.assertIsNone(status["prep_holes"]["standing"])
        jobs.read_fail = None
        poll.tick()
        self.assertEqual(jobs.get_run_calls, [7, 7])
        self.assertEqual(poll.status()["prep_holes"]["standing"], 2)
        self.assertIsNone(poll.status()["prep_holes"]["error"])

    def test_an_unreadable_run_is_tried_3_times_then_left_with_its_error(self):
        # A run the app can't read is retried a few ticks, then left alone, so it
        # stops costing two Jobs calls a tick.
        jobs = _Jobs(
            completed=[_sdk_run(7, "TERMINATED", "SUCCESS", 30 * MIN, 25 * MIN)],
            runs={7: _job_run(7, (72, 25))},
            outputs={72: _exit(**GREEN)},
            read_fail=_denied("no CAN_VIEW"),
        )
        poll = _poll(_Client(_Files([]), jobs))
        for tick, error_has in (
            (1, "PERMISSION_DENIED"),
            (2, "PERMISSION_DENIED"),
            (3, "gave up after 3 tries"),
        ):
            with self.subTest(tick=tick):
                poll.tick()
                self.assertEqual(jobs.get_run_calls, [7] * tick)
                holes = poll.status()["prep_holes"]
                self.assertIn(error_has, holes["error"])
                self.assertIsNone(holes["standing"])
        self.assertIn("PERMISSION_DENIED", poll.status()["prep_holes"]["error"])
        self.assertIn("run 7", poll.status()["prep_holes"]["error"])
        # Left alone now, even once it would read: the error stays.
        jobs.read_fail = None
        poll.tick()
        poll.tick()
        self.assertEqual(jobs.get_run_calls, [7, 7, 7])
        self.assertIn("gave up after 3 tries", poll.status()["prep_holes"]["error"])
        # The next finished run is read as usual, and clears the error.
        jobs.completed.insert(
            0, _sdk_run(8, "TERMINATED", "SUCCESS", 10 * MIN, 5 * MIN)
        )
        jobs.runs[8] = _job_run(8, (82, 5))
        jobs.outputs[82] = _exit(**GREEN)
        poll.tick()
        self.assertEqual(jobs.get_run_calls, [7, 7, 7, 8])
        holes = poll.status()["prep_holes"]
        self.assertEqual((holes["standing"], holes["run_id"]), (2, 8))
        self.assertIsNone(holes["error"])

    def test_each_finished_run_gets_its_own_3_tries(self):
        jobs = _Jobs(
            completed=[_sdk_run(7, "TERMINATED", "SUCCESS", 30 * MIN, 25 * MIN)],
            runs={7: _job_run(7, (72, 25))},
            read_fail=RuntimeError("timed out"),
        )
        poll = _poll(_Client(_Files([]), jobs))
        poll.tick()
        poll.tick()
        jobs.completed.insert(
            0, _sdk_run(8, "TERMINATED", "SUCCESS", 10 * MIN, 5 * MIN)
        )
        for _ in range(4):
            poll.tick()
        # Run 7 twice, then run 8 three times, then nothing more.
        self.assertEqual(jobs.get_run_calls, [7, 7, 8, 8, 8])
        self.assertIn("run 8: gave up", poll.status()["prep_holes"]["error"])

    def test_a_red_runs_counts_are_read_from_its_error_trace_too(self):
        # The message may not carry the counts (shortened or
        # reworded by the Jobs API); the traceback still does.
        message = (
            "load_chunks left documents unindexed "
            "(standing prep holes: 3, new: 1, repaired: 0): 1 new prep hole(s) ..."
        )
        trace = (
            "Traceback (most recent call last):\n"
            '  File "<command-1>", line 880, in <module>\n'
            f"RuntimeError: {message}"
        )
        for why, error, error_trace, expected in (
            ("only the trace has them", "RuntimeError", trace, (3, 1, 0)),
            ("no error at all", None, trace, (3, 1, 0)),
            (
                "the error is read first",
                "RuntimeError: load_chunks left documents unindexed "
                "(standing prep holes: 5, new: skipped, repaired: 2): ...",
                trace,
                (5, None, 2),
            ),
        ):
            with self.subTest(why):
                jobs = _Jobs(
                    completed=[_sdk_run(8, "TERMINATED", "FAILED", 10 * MIN, 5 * MIN)],
                    runs={8: _job_run(8, (82, 5))},
                    outputs={
                        82: sdk_jobs.RunOutput(error=error, error_trace=error_trace)
                    },
                )
                poll = _poll(_Client(_Files([]), jobs))
                poll.tick()
                holes = poll.status()["prep_holes"]
                self.assertEqual(
                    (holes["standing"], holes["new"], holes["repaired"]), expected
                )
                self.assertEqual(holes["run_id"], 8)
        self.assertIsNone(
            ip.parse_load_chunks_output(None, "RuntimeError", "no counts")
        )

    def test_status_hands_out_a_copy(self):
        poll = _poll(_Client(_Files([]), _Jobs()))
        poll.status()["prep_holes"]["standing"] = 99
        self.assertIsNone(poll.status()["prep_holes"]["standing"])

    def test_no_finished_run_means_no_read(self):
        jobs = _Jobs()
        poll = _poll(_Client(_Files([]), jobs))
        poll.tick()
        self.assertEqual(jobs.get_run_calls, [])
        self.assertIsNone(poll.status()["prep_holes"]["checked_at"])


class OffSwitchTest(unittest.TestCase):
    def test_off_at_zero_without_a_job_or_on_a_slot(self):
        client = _Client(_Files([]), _Jobs())
        cases = {
            "INGEST_POLL_SECONDS is 0": dict(interval_s=0),
            "DOCUMENTS_REFRESH_JOB_ID isn't set": dict(job_id=None),
        }
        for reason, kw in cases.items():
            with self.subTest(reason=reason):
                poll = _poll(client, **kw)
                self.assertFalse(poll.enabled)
                self.assertEqual(poll.status()["disabled_reason"], reason)
                self.assertEqual(poll.status()["interval_s"], 0)
                poll.start()
                self.assertIsNone(poll._task)

    def test_the_interval_setting(self):
        self.assertEqual(ip.poll_interval_s(None), 120)
        self.assertEqual(ip.poll_interval_s(""), 120)
        self.assertEqual(ip.poll_interval_s("300"), 300)
        self.assertEqual(ip.poll_interval_s("0"), 0)
        self.assertEqual(ip.poll_interval_s("-5"), 0)
        self.assertEqual(ip.poll_interval_s("soon"), 0)

    def test_from_settings_is_off_on_a_preview_slot(self):
        class S:
            catalog = "cat"
            lakercm_schema = "sch"
            documents_refresh_job_id = "4242"
            ingest_poll_seconds = ""

        on = ip.from_settings(_Client(_Files([]), _Jobs()), S(), on_preview_slot=False)
        self.assertTrue(on.enabled)
        self.assertEqual((on.job_id, on.directory, on.interval_s), (JOB, DIR, 120))

        slot = ip.from_settings(_Client(_Files([]), _Jobs()), S(), on_preview_slot=True)
        self.assertFalse(slot.enabled)
        self.assertIn("preview slot", slot.status()["disabled_reason"])

        S.documents_refresh_job_id = "not-a-number"
        bad = ip.from_settings(_Client(_Files([]), _Jobs()), S(), on_preview_slot=False)
        self.assertIsNone(bad.job_id)
        self.assertFalse(bad.enabled)


class UploadKickTest(unittest.TestCase):
    def test_a_queued_or_pending_run_will_pick_the_upload_up(self):
        for state in ("QUEUED", "PENDING"):
            with self.subTest(state=state):
                jobs = _Jobs(active=[_sdk_run(4, state)])
                self.assertIsNone(ip.kick_for_upload(_Client(_Files([]), jobs), JOB))
                self.assertEqual(jobs.run_now_calls, [])

    def test_otherwise_it_runs_the_job_tagged_upload(self):
        for active in ([], [_sdk_run(4, "RUNNING", start_ago=MIN)]):
            with self.subTest(active=bool(active)):
                jobs = _Jobs(active=active)
                run_id = ip.kick_for_upload(_Client(_Files([]), jobs), JOB)
                self.assertEqual(run_id, 9001)
                self.assertEqual(
                    jobs.run_now_calls,
                    [{"job_id": JOB, "job_parameters": {"trigger_source": "upload"}}],
                )

    def test_no_job_id_or_a_failure_leaves_the_file_to_the_poll(self):
        jobs = _Jobs()
        self.assertIsNone(ip.kick_for_upload(_Client(_Files([]), jobs), None))
        self.assertEqual(jobs.list_calls, [])
        broken = _Jobs(fail=RuntimeError("boom"))
        self.assertIsNone(ip.kick_for_upload(_Client(_Files([]), broken), JOB))


if __name__ == "__main__":
    unittest.main()
