"""Every document that lands in documents_input gets ingested.

lakercm-documents-refresh (jobs bundle) is the one ingest path: the documents
pipeline, then refresh_analytics and load_chunks. Three things start it:

  * an upload through this app: routes/documents.py calls kick_for_upload();
  * this poll, the safety net for files that arrive any other way (a generator
    run, `databricks fs cp`, anything that isn't an upload);
  * the job's own file_arrival trigger, where file events work. In this
    workspace they never fire, so the first two carry correctness here.

What one tick of the poll does, every INGEST_POLL_SECONDS (default 120; 0 turns
it off; always off on a preview slot, whose service principal can't run dev's
job):

  1. Reads the job's runs (Jobs API) and lists documents_input one level deep
     (Files API). Nothing else but step 6's Jobs reads, and never Lakebase,
     so a tick can't wake a suspended endpoint. Everything it decides on is rebuilt from those two
     reads, so a restart loses nothing.
  2. Watermark: the start_time of the job's latest run whose result is exactly
     SUCCESS, less SKEW_MS for the two services' clocks. SUCCESS_WITH_FAILURES
     (refresh failed, its ALL_DONE tasks passed) doesn't count. load_chunks
     fails on a skipped or left-over document, and on a new hole (a document
     this run parsed that got no chunk row), so a SUCCESS means every document
     parsed and prepped is indexed. Holes are counted and named in every run's
     output (jobs/load_document_chunks.py).
  3. Waiting: the files bronze reads (pdf, png, jpg, jpeg, in any case: its
     glob spells each letter as a character class), listed at the
     volume's top level only (bronze recurses, this doesn't), whose
     last_modified is after the watermark and that are at least MIN_AGE_MS
     old (= SKEW_MS, so a kick's run always covers the newest file).
  4. Kicks run_now(trigger_source=poll) when files are waiting, unless a run is
     queued or pending (it will see them), a running run started after the
     newest waiting file plus SKEW_MS (it will see them too), or the latest
     finished run ended unsuccessfully less than FAILURE_BACKOFF_MS ago (15
     min, doubling per further failure in a row, up to 4 h) AND started after
     the newest waiting file plus SKEW_MS. The backoff paces retries of files
     a failed run already saw; a file newer than that run kicks at once.
     A run that started earlier may have missed the newest file, so it allows
     one follow-up, which the job's queue holds until it ends.
  5. The idempotency token hashes the newest waiting file's path and mtime with
     the id of the latest finished run. Every worker or replica that sees the
     same backlog makes one run. Once a run ends, failed or not, the next tick
     has a new token, so a retry is possible and the backoff paces it.
  6. Prep holes for /health: once per newly finished run, the tick reads
     that run's load_chunks output (Jobs API get_run + get_run_output, two
     calls per run, not per tick): the standing count, the new ones, the ones
     it re-prepped, and when it checked. Still never Lakebase, so dev's
     endpoint can scale to zero. A run whose load_chunks left no counts (it
     was canceled, or failed before its check) keeps the reading before it.
     A read that raises is tried again on the next ticks, PREP_HOLES_READ_TRIES
     (3) tries in all, then left with its error on /health. A red run's
     counts are read from its error, then from its error_trace.

The /health block (status()) lives in memory only.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import re
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Iterable, Optional

logger = logging.getLogger(__name__)

DEFAULT_INTERVAL_S = 120
SKEW_MS = 120_000
# At least the skew: a run kicked for a file this old starts at least SKEW_MS
# after it, so it covers the file and no follow-up run is needed.
MIN_AGE_MS = SKEW_MS
FAILURE_BACKOFF_MS = 15 * 60_000
MAX_FAILURE_BACKOFF_MS = 4 * 60 * 60_000
# The suffixes bronze_doc_parsed.sql's pathGlobFilter reads. Its glob is
# case-sensitive but spells each letter as a class ([pP][dD][fF]), so it reads
# them in any case, as is_ingest_file does.
# scripts/tests/test_load_chunks_exit.py keeps the glob and this in step.
INGEST_SUFFIXES = (".pdf", ".png", ".jpg", ".jpeg")
# How many finished runs a tick reads at most, looking for the latest SUCCESS.
# Past it with no SUCCESS, every file in the volume counts as waiting.
COMPLETED_RUNS_SCANNED = 100
# A run in one of these hasn't started its pipeline update yet, so it will see
# every file that has landed by then.
QUEUED_STATES = frozenset({"QUEUED", "PENDING", "BLOCKED"})
INPUT_VOLUME = "documents_input"
# The job's chunk-load task (bundles/jobs/resources/eval_jobs.yml), whose output
# carries the prep-hole counts.
LOAD_CHUNKS_TASK = "load_chunks"
# How load_chunks' failure message starts (jobs/load_document_chunks.py). A
# green run's counts are in its exit JSON instead.
PREP_HOLES_IN_ERROR = re.compile(
    r"standing prep holes: (?P<standing>\d+), new: (?P<new>\d+|skipped), "
    r"repaired: (?P<repaired>\d+)"
)
# A finished run whose load_chunks output can't be read (PERMISSION_DENIED, a
# network error) is tried on this many ticks, then left alone: /health keeps
# the error and the reading before it, and the next finished run is read as
# usual.
PREP_HOLES_READ_TRIES = 3


def input_dir(catalog: str, schema: str) -> str:
    """The input volume the upload route writes and the poll lists."""
    return f"/Volumes/{catalog}/{schema}/{INPUT_VOLUME}"


def is_ingest_file(name: str) -> bool:
    return (name or "").lower().endswith(INGEST_SUFFIXES)


def poll_interval_s(raw: Any) -> int:
    """INGEST_POLL_SECONDS as an int: blank means the default, 0 or less is off.

    A value that isn't a number turns the poll off and says so, rather than
    stopping the app.
    """
    if raw is None or str(raw).strip() == "":
        return DEFAULT_INTERVAL_S
    try:
        value = int(float(str(raw).strip()))
    except ValueError:
        logger.warning("INGEST_POLL_SECONDS=%r isn't a number; the poll is off", raw)
        return 0
    return max(0, value)


@dataclass(frozen=True)
class RunView:
    run_id: int
    lifecycle: str  # QUEUED, PENDING, RUNNING, TERMINATED, ...
    result: str  # SUCCESS, FAILED, ... ("" while active)
    start_ms: Optional[int]
    end_ms: Optional[int]


@dataclass(frozen=True)
class FileView:
    path: str
    mtime_ms: int


@dataclass(frozen=True)
class Plan:
    kick: bool
    reason: str
    waiting: int
    oldest_waiting_age_s: Optional[float]
    newest: Optional[FileView]
    token: Optional[str]
    watermark_ms: Optional[int]
    consecutive_failures: int = 0


def _enum_value(value: Any) -> str:
    return str(getattr(value, "value", value) or "")


def run_view(run: Any) -> RunView:
    """The few fields a decision needs, from an SDK BaseRun.

    Reads the classic `state` first and falls back to the 2.2 `status`.
    """
    state = getattr(run, "state", None)
    lifecycle = _enum_value(getattr(state, "life_cycle_state", None))
    result = _enum_value(getattr(state, "result_state", None))
    if not lifecycle:
        status = getattr(run, "status", None)
        lifecycle = _enum_value(getattr(status, "state", None))
        details = getattr(status, "termination_details", None)
        result = result or _enum_value(getattr(details, "code", None))
    end_ms = getattr(run, "end_time", None) or None
    return RunView(
        run_id=int(getattr(run, "run_id", 0) or 0),
        lifecycle=lifecycle,
        result=result,
        start_ms=getattr(run, "start_time", None) or None,
        end_ms=end_ms,
    )


def consecutive_failures(completed: list[RunView]) -> int:
    """Unsuccessful finished runs since the latest SUCCESS (newest first)."""
    return next(
        (i for i, r in enumerate(completed) if r.result == "SUCCESS"), len(completed)
    )


def failure_backoff_ms(completed: list[RunView]) -> int:
    """How long after the latest finished run the poll waits; 0 after a SUCCESS.

    FAILURE_BACKOFF_MS after one unsuccessful run, doubling for each one before
    it in a row, up to MAX_FAILURE_BACKOFF_MS. A document that can never embed
    fails every run (load_chunks), and a flat 15 min would retry it, with a
    failure email, 96 times a day.
    """
    failures = consecutive_failures(completed)
    if not failures:
        return 0
    return min(FAILURE_BACKOFF_MS * 2 ** (failures - 1), MAX_FAILURE_BACKOFF_MS)


def plan_tick(
    now_ms: int,
    files: Iterable[FileView],
    active: Iterable[RunView],
    completed: Iterable[RunView],
) -> Plan:
    """Decide one tick. `completed` is newest first, as the Jobs API lists it."""
    completed = list(completed)
    active = list(active)
    last_success = next((r for r in completed if r.result == "SUCCESS"), None)
    watermark = (
        last_success.start_ms - SKEW_MS
        if last_success is not None and last_success.start_ms
        else None
    )
    waiting = [
        f
        for f in files
        if (watermark is None or f.mtime_ms > watermark)
        and now_ms - f.mtime_ms >= MIN_AGE_MS
    ]

    failures = consecutive_failures(completed)

    def plan(kick: bool, reason: str, token: Optional[str] = None) -> Plan:
        newest = max(waiting, key=lambda f: f.mtime_ms) if waiting else None
        oldest = min((f.mtime_ms for f in waiting), default=None)
        return Plan(
            kick=kick,
            reason=reason,
            waiting=len(waiting),
            oldest_waiting_age_s=(
                round((now_ms - oldest) / 1000, 1) if oldest is not None else None
            ),
            newest=newest,
            token=token,
            watermark_ms=watermark,
            consecutive_failures=failures,
        )

    if not waiting:
        return plan(False, "no file waiting")
    newest = max(waiting, key=lambda f: f.mtime_ms)

    queued = next((r for r in active if r.lifecycle in QUEUED_STATES), None)
    if queued is not None:
        return plan(
            False, f"run {queued.run_id} is {queued.lifecycle}; it will see them"
        )
    covering = next(
        (
            r
            for r in active
            if r.start_ms is not None and r.start_ms >= newest.mtime_ms + SKEW_MS
        ),
        None,
    )
    if covering is not None:
        return plan(
            False,
            f"run {covering.run_id} started after the newest file; it will see it",
        )

    last_finished = completed[0] if completed else None
    backoff_ms = failure_backoff_ms(completed)
    # The backoff paces a RETRY: the failed run started after the newest file
    # (plus the skew), so it saw every waiting file. A newer file is one no run
    # has seen, and it kicks now. A run with no start time is treated as a
    # retry, so a run that fails before it starts can't loop every tick.
    saw_newest = (
        last_finished is None
        or last_finished.start_ms is None
        or last_finished.start_ms >= newest.mtime_ms + SKEW_MS
    )
    if (
        backoff_ms
        and saw_newest
        and last_finished.end_ms is not None
        and now_ms - last_finished.end_ms < backoff_ms
    ):
        wait_s = (backoff_ms - (now_ms - last_finished.end_ms)) // 1000
        return plan(
            False,
            f"backing off: run {last_finished.run_id} ended "
            f"{last_finished.result or last_finished.lifecycle}; retry in {wait_s} s",
        )

    generation = last_finished.run_id if last_finished is not None else 0
    token = hashlib.sha256(
        f"{newest.path}|{newest.mtime_ms}|{generation}".encode()
    ).hexdigest()
    name = newest.path.rsplit("/", 1)[-1]
    return plan(True, f"{len(waiting)} file(s) waiting, newest {name}", token)


def _active_runs(workspace_client, job_id: int) -> list[RunView]:
    return [
        run_view(r)
        for r in workspace_client.jobs.list_runs(job_id=job_id, active_only=True)
    ]


def _completed_runs(workspace_client, job_id: int) -> list[RunView]:
    """Finished runs, newest first, until the latest SUCCESS (bounded)."""
    runs: list[RunView] = []
    for r in workspace_client.jobs.list_runs(
        job_id=job_id, completed_only=True, limit=24
    ):
        view = run_view(r)
        runs.append(view)
        if view.result == "SUCCESS" or len(runs) >= COMPLETED_RUNS_SCANNED:
            break
    return runs


def _list_files(workspace_client, directory: str) -> list[FileView]:
    files = []
    for entry in workspace_client.files.list_directory_contents(directory):
        if getattr(entry, "is_directory", False):
            continue
        name = getattr(entry, "name", "") or ""
        mtime = getattr(entry, "last_modified", None)
        if mtime is None or not is_ingest_file(name):
            continue
        files.append(FileView(path=getattr(entry, "path", "") or name, mtime_ms=mtime))
    return files


def _started_run_id(waiter: Any) -> Optional[int]:
    response = getattr(waiter, "response", None)
    run_id = getattr(response, "run_id", None)
    return int(run_id) if run_id else None


def kick_for_upload(workspace_client, job_id: Optional[int]) -> Optional[int]:
    """Start the ingest job for a file the upload route just wrote.

    Skipped when a run is already queued or pending: it hasn't started its
    pipeline update, so it will see the file. A running run may have listed the
    volume already, so it gets a follow-up, which the job's queue holds. Never
    raises: a failure leaves the file to the poll.
    """
    if not job_id:
        logger.warning(
            "DOCUMENTS_REFRESH_JOB_ID isn't set; the upload waits for another "
            "ingest run"
        )
        return None
    try:
        queued = next(
            (
                r
                for r in _active_runs(workspace_client, job_id)
                if r.lifecycle in QUEUED_STATES
            ),
            None,
        )
        if queued is not None:
            logger.info(
                "Ingest run %s is %s and will pick up the upload",
                queued.run_id,
                queued.lifecycle,
            )
            return None
        waiter = workspace_client.jobs.run_now(
            job_id=job_id, job_parameters={"trigger_source": "upload"}
        )
        run_id = _started_run_id(waiter)
        logger.info("Started ingest run %s for an upload (job %s)", run_id, job_id)
        return run_id
    except Exception as e:  # noqa: BLE001 - the poll is the fallback
        logger.warning(
            "jobs.run_now(%s) for an upload failed: %s (the ingest poll will "
            "pick the file up)",
            job_id,
            e,
        )
        return None


def parse_load_chunks_output(
    result: Optional[str],
    error: Optional[str],
    error_trace: Optional[str] = None,
) -> Optional[dict[str, Any]]:
    """The prep-hole counts in one load_chunks run's output, or None.

    `result` is a green run's exit value (JSON), `error` a red run's message
    and `error_trace` its traceback. The counts are looked for in `error`
    first, then in `error_trace`, in case the Jobs API shortens or
    rewords the message. `new` is None when the run skipped its new-hole
    check, never 0. An exit from an older run has no new_hole_check or repaired
    count, and it wrote 0 new holes even when it skipped the check, so its
    `new` and `new_hole_check` are None: unknown.
    """
    if result:
        try:
            summary = json.loads(result)
        except ValueError:
            summary = None
        if isinstance(summary, dict) and "standing_prep_holes" in summary:
            check = summary.get("new_hole_check")
            return {
                "standing": summary["standing_prep_holes"],
                "new": summary.get("new_prep_holes") if check == "ran" else None,
                "new_hole_check": check,
                "repaired": summary.get("prep_holes_repaired"),
            }
    match = PREP_HOLES_IN_ERROR.search(error or "") or PREP_HOLES_IN_ERROR.search(
        error_trace or ""
    )
    if match is None:
        return None
    skipped = match["new"] == "skipped"
    return {
        "standing": int(match["standing"]),
        "new": None if skipped else int(match["new"]),
        "new_hole_check": "skipped" if skipped else "ran",
        "repaired": int(match["repaired"]),
    }


def read_prep_holes(workspace_client, run_id: int) -> Optional[dict[str, Any]]:
    """The counts a finished run's load_chunks left (its last attempt), or None."""
    run = workspace_client.jobs.get_run(run_id=run_id)
    attempts = [
        t
        for t in (getattr(run, "tasks", None) or [])
        if getattr(t, "task_key", None) == LOAD_CHUNKS_TASK
        and getattr(t, "run_id", None)
    ]
    if not attempts:
        return None
    task = max(attempts, key=lambda t: getattr(t, "attempt_number", 0) or 0)
    output = workspace_client.jobs.get_run_output(run_id=task.run_id)
    reading = parse_load_chunks_output(
        getattr(getattr(output, "notebook_output", None), "result", None),
        getattr(output, "error", None),
        getattr(output, "error_trace", None),
    )
    if reading is None:
        return None
    end_ms = getattr(task, "end_time", None) or getattr(run, "end_time", None)
    return {**reading, "run_id": run_id, "checked_at": _iso(end_ms or None)}


def _iso(ms: Optional[float]) -> Optional[str]:
    if ms is None:
        return None
    return datetime.fromtimestamp(ms / 1000, tz=timezone.utc).isoformat()


# What /health may say about an exception: facts that aren't
# free-form text, i.e. its class name and, when it carries one in that shape,
# its SQLSTATE (psycopg) or error code (the Databricks SDK). Its message can
# name a host, a role, a path or a statement, so it goes to the server log
# only. services/policy_corpus.py has the same helper: both modules stay
# stdlib-only and are loaded by path, and tests/test_health_error_text.py pins
# the two copies to one behavior.
_SQLSTATE = re.compile(r"\A[0-9A-Z]{5}\Z")
_ERROR_CODE = re.compile(r"\A[A-Z][A-Z0-9_]{0,63}\Z")


def _error_facts(e: BaseException) -> str:
    """`e`'s class name, plus its SQLSTATE or error code. Never its message."""
    name = type(e).__name__
    facts = name if name.isidentifier() else "an exception"
    sqlstate = getattr(e, "sqlstate", None)
    code = getattr(e, "error_code", None)
    if isinstance(sqlstate, str) and _SQLSTATE.match(sqlstate):
        facts += f", SQLSTATE {sqlstate}"
    elif isinstance(code, str) and _ERROR_CODE.match(code):
        facts += f", error code {code}"
    return facts


class IngestPoll:
    """The safety-net poll (module docstring). One per app process."""

    def __init__(
        self,
        workspace_client,
        *,
        job_id: Optional[int],
        directory: str,
        interval_s: int,
        disabled_reason: Optional[str] = None,
        clock=time.time,
    ):
        self.workspace_client = workspace_client
        self.job_id = job_id
        self.directory = directory
        self.interval_s = interval_s
        self._clock = clock
        if disabled_reason is None:
            if interval_s <= 0:
                disabled_reason = "INGEST_POLL_SECONDS is 0"
            elif not job_id:
                disabled_reason = "DOCUMENTS_REFRESH_JOB_ID isn't set"
        self.disabled_reason = disabled_reason
        self._task: Optional[asyncio.Task] = None
        self._stop = asyncio.Event()
        self._status: dict[str, Any] = {
            "last_tick_at": None,
            "files_waiting": None,
            "oldest_waiting_age_s": None,
            "last_decision": None,
            "last_kick_at": None,
            "last_kick_run_id": None,
            "last_kick_reason": None,
            "last_error": None,
            "watermark_at": None,
            "consecutive_failures": None,
            # From the latest finished run's load_chunks (read_prep_holes).
            "prep_holes": {
                "standing": None,
                "new": None,
                "new_hole_check": None,
                "repaired": None,
                "run_id": None,
                "checked_at": None,
                "error": None,
            },
        }
        # The finished run the prep-hole reading was last taken from, or given
        # up on after PREP_HOLES_READ_TRIES failed reads.
        self._prep_holes_read_for: Optional[int] = None
        # The run whose reads are failing, and how many have failed in a row.
        self._prep_holes_failing: Optional[int] = None
        self._prep_holes_failures = 0

    @property
    def enabled(self) -> bool:
        return self.disabled_reason is None

    def status(self) -> dict[str, Any]:
        return {
            "enabled": self.enabled,
            "disabled_reason": self.disabled_reason,
            "interval_s": self.interval_s if self.enabled else 0,
            **self._status,
            "prep_holes": dict(self._status["prep_holes"]),
        }

    def start(self) -> None:
        if not self.enabled:
            logger.info("ingest poll off: %s", self.disabled_reason)
            return
        if self._task is not None and not self._task.done():
            return
        self._stop.clear()
        self._task = asyncio.create_task(self._run(), name="ingest_poll")
        logger.info(
            "ingest poll started (job %s, %s, every %d s)",
            self.job_id,
            self.directory,
            self.interval_s,
        )

    async def stop(self) -> None:
        self._stop.set()
        if self._task is not None:
            try:
                await asyncio.wait_for(self._task, timeout=5.0)
            except asyncio.TimeoutError:
                self._task.cancel()
            self._task = None

    async def _run(self) -> None:
        while not self._stop.is_set():
            # SDK calls block: run the tick in the default thread pool.
            await asyncio.to_thread(self.tick)
            try:
                await asyncio.wait_for(self._stop.wait(), timeout=self.interval_s)
            except asyncio.TimeoutError:
                pass

    def tick(self) -> Optional[Plan]:
        """One read-decide-kick cycle. Never raises; errors go to last_error."""
        now_ms = int(self._clock() * 1000)
        self._status["last_tick_at"] = _iso(now_ms)
        try:
            files = _list_files(self.workspace_client, self.directory)
            active = _active_runs(self.workspace_client, self.job_id)
            completed = _completed_runs(self.workspace_client, self.job_id)
            self._read_prep_holes(completed)
            plan = plan_tick(now_ms, files, active, completed)
            self._status["files_waiting"] = plan.waiting
            self._status["oldest_waiting_age_s"] = plan.oldest_waiting_age_s
            self._status["last_decision"] = plan.reason
            self._status["watermark_at"] = _iso(plan.watermark_ms)
            self._status["consecutive_failures"] = plan.consecutive_failures
            if plan.kick:
                waiter = self.workspace_client.jobs.run_now(
                    job_id=self.job_id,
                    job_parameters={"trigger_source": "poll"},
                    idempotency_token=plan.token,
                )
                run_id = _started_run_id(waiter)
                self._status["last_kick_at"] = _iso(now_ms)
                self._status["last_kick_run_id"] = run_id
                self._status["last_kick_reason"] = plan.reason
                logger.info("ingest poll started run %s: %s", run_id, plan.reason)
            self._status["last_error"] = None
            return plan
        except Exception as e:  # noqa: BLE001 - the next tick tries again
            # /health gets fixed text and the exception's facts; the
            # exception itself goes to the server log.
            self._status["last_error"] = (
                f"the tick failed at {_iso(now_ms)}: {_error_facts(e)}; "
                "see the app logs"
            )[:500]
            logger.warning("ingest_poll: the tick failed: %s", e, exc_info=True)
            return None

    def _read_prep_holes(self, completed: list[RunView]) -> None:
        """Refresh /health's prep-hole counts when a new run has finished.

        Never raises and never blocks the tick: a failed read is in
        prep_holes.error, and the next tick tries the same run again, up to
        PREP_HOLES_READ_TRIES reads in all. Then that run counts as read with
        its error kept, so a run the app can't read doesn't cost two Jobs
        calls every tick until a newer one finishes.
        """
        latest = completed[0] if completed else None
        if latest is None or latest.run_id == self._prep_holes_read_for:
            return
        holes = self._status["prep_holes"]
        try:
            reading = read_prep_holes(self.workspace_client, latest.run_id)
        except Exception as e:  # noqa: BLE001 - /health shows it; retried
            if self._prep_holes_failing != latest.run_id:
                self._prep_holes_failing = latest.run_id
                self._prep_holes_failures = 0
            self._prep_holes_failures += 1
            # Fixed text and the exception's facts; the exception itself
            # goes to the server log below.
            error = (
                f"reading run {latest.run_id}'s prep holes failed at "
                f"{_iso(self._clock() * 1000)}: {_error_facts(e)}; see the app logs"
            )
            if self._prep_holes_failures >= PREP_HOLES_READ_TRIES:
                self._prep_holes_read_for = latest.run_id
                error = (
                    f"{error} (run {latest.run_id}: gave up after "
                    f"{self._prep_holes_failures} tries)"
                )
            holes["error"] = error[:300]
            logger.warning(
                "ingest_poll: reading run %s's prep holes failed (try %d of %d): %s",
                latest.run_id,
                self._prep_holes_failures,
                PREP_HOLES_READ_TRIES,
                e,
                exc_info=True,
            )
            return
        self._prep_holes_read_for = latest.run_id
        self._prep_holes_failing = None
        self._prep_holes_failures = 0
        holes["error"] = None
        if reading is not None:
            holes.update(reading)


def job_id_from(settings) -> Optional[int]:
    """DOCUMENTS_REFRESH_JOB_ID (the apps bundle's lookup) as an int, or None."""
    raw = str(getattr(settings, "documents_refresh_job_id", "") or "").strip()
    if not raw:
        return None
    try:
        return int(raw)
    except ValueError:
        logger.warning("DOCUMENTS_REFRESH_JOB_ID=%r isn't a job id", raw)
        return None


def from_settings(workspace_client, settings, *, on_preview_slot: bool) -> IngestPoll:
    """The app's poll, from config.settings."""
    return IngestPoll(
        workspace_client,
        job_id=job_id_from(settings),
        directory=input_dir(settings.catalog, settings.lakercm_schema),
        interval_s=poll_interval_s(getattr(settings, "ingest_poll_seconds", None)),
        disabled_reason=(
            "preview slot: its service principal can't run dev's job"
            if on_preview_slot
            else None
        ),
    )
