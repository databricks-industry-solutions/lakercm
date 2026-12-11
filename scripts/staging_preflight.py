"""The staging target's isolation preflight.

scripts/deploy_all.py runs this at the start of EVERY staging invocation, before
anything writes: a full deploy, --only and --from runs, a reused branch as well
as a new one. (--stop-apps runs only G1: it writes nothing but the apps' state.)

Staging deploys into prod's workspace, onto a branch of prod's Lakebase project,
as a deployer that is a workspace admin there. A GitHub Environment variable
beats the target's value (bundles/apps/databricks.yml:93-95), so one copied or
stale value could aim a staging deploy at prod. Before the first writer:

  G1  Every name the staging target declares (bundles/_shared/targets.yml) must
      resolve to exactly that value, the branch must not be production's, and
      checkpoint_role_name must be staging's checkpoint group.
  --  The branch projects/lakercm/branches/staging, a child of production, and
      its read-write endpoint `primary` exist: what's missing is created
      (1-1 CU like prod's, suspended after 300 s idle). The branch is
      long-lived: no expiry, never reset by CD. New or reused, it must report
      production as its source branch, and no snapshot; anything else refuses.
      Lakebase archives an idle branch (a staging branch once went ARCHIVED
      14 days after it was created), and only an access unarchives it: polling
      get_branch never does, and the SDK has no unarchive call. So a reused
      ARCHIVED branch is woken: after its lineage is checked on that
      very answer and its endpoint's host against production's, up to 3
      logged connect tries (SELECT 1) to its own endpoint, each followed by a
      re-read of the states, all inside WAKE_CAP_S. Every blocking call in the
      wake gets only the time the cap has left: each SDK call and the
      credential on a watchdog (_within), and each try's connect, SELECT 1
      and close in a child process of its own, killed and reaped at its
      bound (_run_child), so nothing of a try reaches the branch once it
      has timed out. A branch that stays ARCHIVED fails the run within that
      cap, and a DELETED one at once, naming the state and what an operator
      does next.
  G2  The endpoint every step and app uses is exactly
      projects/lakercm/branches/staging/endpoints/primary, and the Postgres host
      they connect to is that endpoint's live host. The checkpointer migration
      and the forward-sync grants connect to BUNDLE_VAR_lakebase_pg_host
      (migrate_checkpointer_to_group_role.py:100-105, refresh_forward_sync.py:
      230-249), so this sets it to the verified host for the whole run. A host
      that is production's is refused, never replaced.
  G3  Every change data feed config on the branch's databases, read every
      time and to the last page, feeds <catalog>.lakercm_staging. A config that
      feeds anywhere else (one a child branch could carry over from production)
      is refused, never deleted, and an error reading them refuses too.

Nothing here deletes or changes anything on production.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import threading
import time
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
SHARED_TARGETS = REPO_ROOT / "bundles" / "_shared" / "targets.yml"

TARGET = "staging"
SOURCE_BRANCH_ID = "production"
# Never staging's branch, whatever an Environment variable says.
PRODUCTION_BRANCH_IDS = frozenset({"production", "prod"})
ENDPOINT_ID = "primary"
ENDPOINT_MIN_CU = 1.0  # prod's 1-1 CU (bundles/lakebase/resources/prod_project.yml)
ENDPOINT_MAX_CU = 1.0
ENDPOINT_SUSPEND_S = 300  # a logged deviation: prod's suspends after 7200 s
WAIT_S = 600
POLL_S = 10
BRANCH_READY_STATES = ("READY",)
ENDPOINT_READY_STATES = ("ACTIVE", "IDLE")
# databricks-sdk 0.138.0 BranchStatusState. INIT, IMPORTING and RESETTING end
# by themselves, and so does a state with a pending_state (a transition in
# progress). These two don't: ARCHIVED ends only on an access, and DELETED
# only by an undelete or the purge.
BRANCH_ARCHIVED = "ARCHIVED"
BRANCH_DELETED = "DELETED"
# The wake. One try can leave the branch ARCHIVED (a `databricks psql`
# printed "waking up" and exited 2), so it makes up to WAKE_TRIES connect
# tries. After each, the states are re-read and the branch polled every
# POLL_S for up to WAKE_SETTLE_S, or for as long as a pending_state shows, all
# inside WAKE_CAP_S, which starts when the wake does. A new try starts only
# while WAKE_MIN_LEFT_S remain: one connect timeout plus one poll. Each
# blocking call gets the time left, never more: a try's access runs for
# min(WAKE_CONNECT_TIMEOUT_S, left) from before its process starts, and is
# killed there (connect_timeout is the same, in whole seconds), and _within
# bounds the rest. WAKE_CHILD_GRACE_S after that bound, a try's process ends
# itself, should this one be gone by then and not there to kill it.
WAKE_TRIES = 3
WAKE_CONNECT_TIMEOUT_S = 120
WAKE_CHILD_GRACE_S = 2
WAKE_SETTLE_S = 60
WAKE_CAP_S = 480
WAKE_MIN_LEFT_S = WAKE_CONNECT_TIMEOUT_S + POLL_S
WAKE_APP_NAME = "lakercm-staging-preflight"
WAKE_ACTION = (
    "Operator: open the staging branch's tables in the Lakebase UI (that access "
    "unarchives it), wait for READY, then rerun the failed jobs"
)


class Refused(RuntimeError):
    """The staging deploy would touch something that isn't staging's."""


class BranchUnusable(RuntimeError):
    """The branch is in a state this run can't move it out of. The message
    names the state and the operator's next step."""


def log(msg: str) -> None:
    print(f"[staging preflight] {msg}", flush=True)


def declared_vars(path: Path = SHARED_TARGETS, target: str = TARGET) -> dict[str, str]:
    doc = yaml.safe_load(path.read_text()) or {}
    variables = ((doc.get("targets") or {}).get(target) or {}).get("variables") or {}
    return {k: str(v) for k, v in variables.items()}


# ── G1: the resolved names are staging's ───────────────────────────────────


def check_names(resolved: dict[str, str], declared: dict[str, str]) -> None:
    """Refuse unless every declared value resolved unchanged.

    The resolved values are the bundle summary's, so an Environment variable
    (BUNDLE_VAR_*) or an override file that changed one shows up here.
    """
    if not declared:
        raise Refused("bundles/_shared/targets.yml declares no staging variables")
    wrong = [
        f"{name} resolves to {resolved.get(name)!r}, not {want!r}"
        for name, want in sorted(declared.items())
        if resolved.get(name) != want
    ]
    branch = resolved.get("lakebase_branch_id", "")
    if branch in PRODUCTION_BRANCH_IDS:
        wrong.append(f"lakebase_branch_id {branch!r} is production's")
    # The deploy's pre-pass sets checkpoint_role_name from the group
    # (_deploy_lib.py ensure_checkpoint_group), but not on --skip-workspace-pre,
    # so the Environment's value must already be staging's group.
    group = declared.get("checkpoint_group_name")
    if group and resolved.get("checkpoint_role_name") != group:
        wrong.append(
            f"checkpoint_role_name resolves to "
            f"{resolved.get('checkpoint_role_name')!r}, not {group!r} "
            "(staging's checkpoint group)"
        )
    if resolved.get("lakebase_endpoint_id", ENDPOINT_ID) != ENDPOINT_ID:
        wrong.append(
            f"lakebase_endpoint_id resolves to "
            f"{resolved.get('lakebase_endpoint_id')!r}, not {ENDPOINT_ID!r}"
        )
    if wrong:
        raise Refused(
            "staging resolves names that aren't its own, so it could deploy over "
            "another target's resources. An Environment variable beats the "
            "target's value; remove it from the staging Environment:\n  "
            + "\n  ".join(wrong)
        )


# ── G2: the endpoint and the host ──────────────────────────────────────────


def expected_endpoint(project_id: str, branch_id: str = TARGET) -> str:
    return f"projects/{project_id}/branches/{branch_id}/endpoints/{ENDPOINT_ID}"


def _norm_host(host: str) -> str:
    return (host or "").strip().lower().rstrip(".")


def check_endpoint(endpoint_name: str, project_id: str) -> None:
    want = expected_endpoint(project_id)
    if endpoint_name != want:
        raise Refused(f"staging's endpoint resolves to {endpoint_name!r}, not {want}")


def verified_host(
    configured: str, staging_host: str, production_hosts: set[str]
) -> str:
    """The host every later step and app must use: the staging endpoint's.

    PENDING or a stale host is replaced, as the lakebase bundle's pg_host_sync
    would. A production host is refused: it means the Environment was copied
    from prod, and the run stops before anything connects.
    """
    prod = {_norm_host(h) for h in production_hosts if h}
    if not staging_host:
        raise Refused("staging's endpoint reports no host")
    if _norm_host(staging_host) in prod:
        raise Refused(f"staging's endpoint host {staging_host} is production's")
    if configured and _norm_host(configured) in prod:
        raise Refused(
            f"BUNDLE_VAR_lakebase_pg_host is production's host ({configured}); "
            "set LAKEBASE_PG_HOST in the staging Environment to PENDING or "
            "staging's own host"
        )
    if _norm_host(configured) != _norm_host(staging_host):
        log(f"PG host {configured or '<unset>'} -> {staging_host} (staging's endpoint)")
    return staging_host


# ── G3: the change data feeds ──────────────────────────────────────────────


def check_cdf_configs(configs: list, catalog: str, schema: str) -> None:
    """Refuse a CDF config that feeds anything but <catalog>.<schema>."""
    foreign = [
        f"{getattr(c, 'name', '?')} feeds Postgres schema "
        f"{getattr(c, 'postgres_schema', '?')!r} into "
        f"{getattr(c, 'catalog', None)}.{getattr(c, 'schema', None)}"
        for c in configs
        if (getattr(c, "catalog", None), getattr(c, "schema", None))
        != (catalog, schema)
    ]
    if foreign:
        raise Refused(
            f"the staging branch carries change data feeds into somewhere other "
            f"than {catalog}.{schema}; staging's writes would stream there. "
            "Nothing was deleted. Check them by hand:\n  " + "\n  ".join(foreign)
        )


# ── The branch's state, and the wake ───────────────────────────────────────


def _value(enum) -> str:
    """An SDK enum's string ("" for none, or a value the SDK doesn't know)."""
    return str(getattr(enum, "value", "") or "")


def _when(ts) -> str:
    """A status timestamp (a protobuf Timestamp from the SDK) as text."""
    if not ts:
        return "unknown"
    to_json = getattr(ts, "ToJsonString", None)
    return to_json() if callable(to_json) else str(ts)


class WakeTryFailed(Exception):
    """One wake try that didn't connect: the error's class and its message,
    with the credential taken out. The class and message tell an auth failure
    from an unreachable host."""

    def __init__(self, kind: str, detail: str):
        super().__init__(f"{kind}: {detail}" if detail else kind)
        self.kind = kind


def _sanitized(error: BaseException | str, secret: str) -> str:
    """The error's message (or a message) on one line, without the
    credential. _ACCESS_CHILD's clean() is the same rule, in the child."""
    text = " ".join(str(error).split())
    if secret:
        text = text.replace(secret, "<credential>")
    text = re.sub(
        r"(password\s*=\s*)('[^']*'|\S+)", r"\1<credential>", text, flags=re.I
    )
    return text[:300]


class WakeTimeout(TimeoutError):
    """A call in the wake that didn't answer in the time the cap left it."""

    def __init__(self, what: str, seconds: float):
        super().__init__(
            f"{what} didn't answer within {seconds:.0f}s"
            if seconds > 0
            else f"the cap left no time for {what}"
        )


def _within(seconds: float, what, fn, *args, **kwargs):
    """fn(*args, **kwargs)'s answer, or WakeTimeout once `seconds` pass.

    The wake's watchdog for the SDK calls and the credential:
    the SDK retries a call for up to its retry_timeout_seconds (300 s by
    default, databricks/sdk/config.py:147). So the call runs on a daemon
    thread, and the wake stops waiting for it when its time is up. A call
    left behind can't hold the run: its thread is a daemon, and what it
    returns late is dropped. Nothing touches the branch here: a late read
    answers nobody, and a late credential is never used. The access itself
    (connect, SELECT 1, close) can't be left behind like this, so it runs in
    a process that is killed instead (_run_child). `what` names the
    call, or is a function that names the step it is on when the time runs
    out.
    """

    def name() -> str:
        return what() if callable(what) else what

    if seconds <= 0:
        raise WakeTimeout(name(), 0)
    done = threading.Event()
    answer: dict = {}

    def call() -> None:
        try:
            answer["value"] = fn(*args, **kwargs)
        except BaseException as e:  # noqa: BLE001 — raised again in the caller
            answer["error"] = e
        finally:
            done.set()

    threading.Thread(target=call, name="staging-preflight-wake", daemon=True).start()
    if not done.wait(seconds):
        raise WakeTimeout(name(), seconds)
    if "error" in answer:
        raise answer["error"]
    return answer["value"]


# ── A try's access, in a child process ──────────────────────────────
#
# Python can't stop a thread from outside, and an access left running on one
# could still connect, run SELECT 1 and close after the wake gave up on it
# (found in review). psycopg applies connect_timeout to each address a
# host resolves to, and not to the DNS lookup (psycopg/connection.py:98-109),
# and nothing bounds SELECT 1 on a stalled socket. So each try's connect,
# SELECT 1 and close run in a child Python process of their own, which the
# wake kills (SIGKILL) and reaps at the try's bound: once it's reaped, that
# try can't touch the branch, whatever the library was doing.
#
# The child is self-contained: this program, run as `sys.executable -I -c`
# (no script directory or user site on its path), importing only the
# standard library and psycopg. Its credential comes on stdin, in the one
# JSON job it reads; never in its argv, its environment or a file, and its
# environment is only the few variables in _CHILD_ENV. It writes JSON lines
# on stdout: each step as it starts, then one result, ok or the error's
# class and its message with the credential taken out. The parent reads
# only those fields and cleans the message again (_child_result); it never
# prints or raises the child's raw stdout or stderr.
_ACCESS_CHILD = r'''
import json
import re
import signal
import sys


def clean(error, secret):
    """The message on one line, without the credential (_sanitized's rule)."""
    text = " ".join(str(error).split())
    if secret:
        text = text.replace(secret, "<credential>")
    text = re.sub(r"(password\s*=\s*)('[^']*'|\S+)", r"\1<credential>", text, flags=re.I)
    return text[:300]


def main(stdin, stdout, end_itself=False):
    def say(**fields):
        stdout.write(json.dumps(fields) + "\n")
        stdout.flush()

    secret = ""
    try:
        job = json.loads(stdin.read())
        params = job["connect"]
        secret = params.get("password") or ""
        if end_itself and hasattr(signal, "setitimer"):
            # A little after the parent's own kill: the end, should the
            # parent be gone by then. SIG_DFL ends it even inside libpq.
            signal.signal(signal.SIGALRM, signal.SIG_DFL)
            signal.setitimer(signal.ITIMER_REAL, job["end_after"])
        import psycopg

        say(step="connect")
        with psycopg.connect(**params) as conn:
            say(step="SELECT 1")
            conn.execute("SELECT 1").fetchone()
            say(step="close")
        say(ok=True)
    except BaseException as e:  # every failure is the try's result
        say(error=type(e).__name__, detail=clean(e, secret))


if __name__ == "__main__":
    main(sys.stdin, sys.stdout, end_itself=True)
'''
_CHILD_STEPS = ("connect", "SELECT 1", "close")
_CHILD_ENV = ("PATH", "HOME", "LANG", "LC_ALL", "LC_CTYPE", "TMPDIR")
_CHILD_KIND = re.compile(r"[A-Za-z_][A-Za-z0-9_.]{0,99}")
# The last line of a traceback: "[module.]SomethingError: message".
_TRACEBACK_KIND = re.compile(
    r"((?:[A-Za-z_]\w*\.)*[A-Za-z_]\w*"
    r"(?:Error|Exception|Exit|Interrupt|Iteration|Warning))(?::|$)"
)


def _child_command() -> list[str]:
    """The access child's command line. It carries no credential."""
    return [sys.executable, "-I", "-c", _ACCESS_CHILD]


def _child_env() -> dict[str, str]:
    """The child's whole environment: no other secret of the run's reaches
    it, and its own credential is never put there."""
    return {k: os.environ[k] for k in _CHILD_ENV if k in os.environ}


def _child_lines(out: bytes) -> list[dict]:
    """The JSON objects the child wrote, one a line. Anything else is
    skipped, never shown."""
    found = []
    for line in out.decode("utf-8", "replace").splitlines():
        try:
            item = json.loads(line)
        except ValueError:
            continue
        if isinstance(item, dict):
            found.append(item)
    return found


def _child_step(out: bytes) -> str:
    """The step the child last said it started, or its start, before any."""
    steps = [i["step"] for i in _child_lines(out) if i.get("step") in _CHILD_STEPS]
    return f"the {steps[-1]}" if steps else "the access process's start"


def _run_child(job: str, bound: float) -> tuple[bytes, bytes, int]:
    """The access child run on `job` (its stdin): its stdout, stderr and exit
    status, or WakeTimeout naming the step it was on.

    `bound` counts from before the spawn, so the process's start counts. At
    the bound the child gets SIGKILL and is waited on (reaped) before
    WakeTimeout is raised, so a try that timed out can't reach the branch
    once this returns. Anything else that ends the wait (an interrupt)
    kills and reaps it too.
    """
    begun = time.monotonic()
    proc = subprocess.Popen(
        _child_command(),
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        env=_child_env(),
    )
    timed_out = False
    try:
        out, err = proc.communicate(
            job.encode(), timeout=max(0.0, begun + bound - time.monotonic())
        )
    except subprocess.TimeoutExpired:
        timed_out = True
    finally:
        if proc.returncode is None:
            proc.kill()  # SIGKILL
            proc.wait()  # reaped
    if timed_out:
        try:
            # What it said before the kill, for the step's name only.
            out, _ = proc.communicate(timeout=1)
        except (subprocess.TimeoutExpired, OSError, ValueError):
            out = b""
        raise WakeTimeout(_child_step(out or b""), bound)
    return out, err, proc.returncode


def _child_result(out: bytes, err: bytes, status: int, secret: str) -> None:
    """None if the child's result says ok. Otherwise WakeTryFailed with the
    error's class and its message, the credential taken out (again here).

    A child that exited without a result (it crashed) gives only its error's
    class, read off its traceback's last line, and its exit status: nothing
    it printed is shown, so a traceback carrying the credential can't leak.
    """
    for item in reversed(_child_lines(out)):
        if item.get("ok") is True:
            return
        if "error" in item:
            kind = str(item["error"])
            if not _CHILD_KIND.fullmatch(kind) or (secret and secret in kind):
                kind = "UnknownError"
            detail = _sanitized(str(item.get("detail") or ""), secret)
            raise WakeTryFailed(kind, detail) from None
    kind = "AccessProcessFailed"
    lines = err.decode("utf-8", "replace").strip().splitlines()
    found = _TRACEBACK_KIND.match(lines[-1].strip()) if lines else None
    if found and not (secret and (found[1] in secret or secret in found[1])):
        kind = found[1]
    raise WakeTryFailed(
        kind, f"the access process exited {status} without a result"
    ) from None


def _connect_once(w, endpoint: str, host: str, user: str, deadline: float) -> None:
    """One access to the branch: a connection and SELECT 1, then closed.

    The CD's own Postgres path (refresh_forward_sync.py:244-255): the
    deploying identity, with a short-lived credential for the endpoint. Read
    only. It also starts the endpoint's compute, which the deploy's own
    Postgres steps start minutes later anyway. Every step ends by `deadline`
    (the wake's cap): the credential call gets the time left (_within), and
    the access, in its own process (_run_child), min(WAKE_CONNECT_TIMEOUT_S,
    left) from before that process starts, with connect_timeout the same.
    Any failure, a timeout included, raises WakeTryFailed, and the
    credential stays in here: it's taken out of the message, and the
    original error isn't chained.
    """
    token = ""
    try:
        token = (
            _within(
                deadline - time.monotonic(),
                "the credential call (generate_database_credential)",
                w.postgres.generate_database_credential,
                endpoint=endpoint,
            ).token
            or ""
        )
        bound = min(WAKE_CONNECT_TIMEOUT_S, deadline - time.monotonic())
        if bound <= 0:
            raise WakeTimeout("the connect", 0)
        job = json.dumps(
            {
                "connect": dict(
                    host=host,
                    port=5432,
                    dbname="databricks_postgres",
                    user=user,
                    password=token,
                    sslmode="require",
                    # Whole seconds, and psycopg's floor of 2 (conninfo.py:138-149).
                    connect_timeout=max(2, int(bound)),
                    autocommit=True,
                    application_name=WAKE_APP_NAME,
                ),
                "end_after": bound + WAKE_CHILD_GRACE_S,
            }
        )
        _child_result(*_run_child(job, bound), token)
    except WakeTryFailed:
        raise
    except Exception as e:  # noqa: BLE001 — every failure is one failed try
        raise WakeTryFailed(type(e).__name__, _sanitized(e, token)) from None


class _WakeReads:
    """What the wake last read of the branch and its endpoint, and when.

    Each read gets only the time the cap leaves (_within). One that doesn't
    fit keeps the last value, and note() says when that was read.
    """

    def __init__(self, lb, endpoint_name: str, start: float, branch, endpoint_read):
        """`branch` was read as the wake started; `endpoint_read` is
        (its state, when it was read) from the wake's first get_endpoint."""
        self.lb, self.endpoint_name = lb, endpoint_name
        self.start, self.cap = start, start + WAKE_CAP_S
        self.branch, (self.endpoint, endpoint_at) = branch, endpoint_read
        self.read_at = {"branch": start, "endpoint": endpoint_at}
        self.stale: set[str] = set()

    def left(self) -> float:
        return self.cap - time.monotonic()

    @property
    def status(self):
        return getattr(self.branch, "status", None)

    @property
    def state(self) -> str:
        return _value(getattr(self.status, "current_state", None))

    @property
    def pending(self) -> str:
        return _value(getattr(self.status, "pending_state", None))

    def _fresh(self, what: str) -> None:
        self.read_at[what] = time.monotonic()
        self.stale.discard(what)

    def read_branch(self) -> bool:
        """get_branch again; False (the last answer kept) if it didn't fit."""
        try:
            self.branch = _within(self.left(), "get_branch", self.lb.find_branch)
        except WakeTimeout:
            self.stale.add("branch")
            return False
        self._fresh("branch")
        return True

    def read_endpoint(self) -> None:
        """The endpoint's current_state, for the log lines only, never a gate."""
        try:
            ep = _within(
                self.left(),
                "get_endpoint",
                self.lb.w.postgres.get_endpoint,
                name=self.endpoint_name,
            )
            state = _value(getattr(getattr(ep, "status", None), "current_state", None))
            self.endpoint = state or "unknown"
        except WakeTimeout:
            self.stale.add("endpoint")
            return
        except Exception as e:  # noqa: BLE001 — a read for the log, never a gate
            self.endpoint = f"unreadable ({type(e).__name__})"
        self._fresh("endpoint")

    def note(self, what: str) -> str:
        """Nothing for a fresh read; when it was read, for one that didn't fit."""
        if what not in self.stale:
            return ""
        return (
            f" (last read {self.read_at[what] - self.start:.0f}s into the wake: "
            "a fresh read didn't fit in the cap)"
        )

    def describe(self) -> str:
        return (
            f"branch {self.state or 'missing'}/{self.pending or 'none'}"
            f"{self.note('branch')}, endpoint {self.endpoint}{self.note('endpoint')}"
        )


class Lakebase:
    """The staging branch's Lakebase calls (the SDK calls factory_preview.py
    makes for a slot, on prod's project)."""

    def __init__(self, w, project_id: str, *, dry_run: bool = False):
        self.w = w
        self.project = f"projects/{project_id}"
        self.branch = f"{self.project}/branches/{TARGET}"
        self.source = f"{self.project}/branches/{SOURCE_BRANCH_ID}"
        self.dry_run = dry_run

    def find_branch(self):
        from databricks.sdk.errors import NotFound

        try:
            return self.w.postgres.get_branch(name=self.branch)
        except NotFound:
            return None

    def check_branch(self, branch) -> None:
        """Refuse a branch that can't show it is production's child.

        get_branch's status is authoritative; the spec only echoes the create
        request. status.source_branch names the branch it came from (a slot's
        child of production reports .../branches/production),
        status.source_snapshot is set only on a branch restored from a
        snapshot, and status.default marks the project's default branch. Any
        of these missing or different refuses: missing lineage proves nothing.
        """
        name = getattr(branch, "name", None) or ""
        if name != self.branch:
            raise Refused(f"branch {name or '<no name>'!r} isn't {self.branch}")
        status = getattr(branch, "status", None)
        if status is None:
            raise Refused(
                f"{self.branch} reports no status, so its lineage can't be "
                "checked; check it by hand"
            )
        if getattr(status, "default", False):
            raise Refused(f"{self.branch} is the project's default branch")
        snapshot = getattr(status, "source_snapshot", None)
        if snapshot:
            raise Refused(
                f"{self.branch} was restored from snapshot {snapshot}, not branched "
                f"from {self.source}; check it by hand"
            )
        source = getattr(status, "source_branch", None) or ""
        if source != self.source:
            raise Refused(
                f"{self.branch} reports source branch "
                f"{source or '<none>'}, not {self.source}; check it by hand"
            )

    def ensure_branch(self):
        """The branch, created from production if it's missing. No expiry.

        A reused branch is checked here, before anything writes. A new one is
        checked once get_branch reports it (wait_branch_ready), before the
        endpoint, the host or any writer: create's own answer isn't relied on.
        """
        from databricks.sdk.service.postgres import Branch, BranchSpec

        branch = self.find_branch()
        if branch is not None:
            self.check_branch(branch)
            log(f"Reusing Lakebase branch {self.branch}")
            return branch
        log(f"Creating Lakebase branch {self.branch} from {self.source} (no expiry)")
        if self.dry_run:
            return None
        return self.w.postgres.create_branch(
            parent=self.project,
            branch=Branch(spec=BranchSpec(source_branch=self.source, no_expiry=True)),
            branch_id=TARGET,
        ).wait()

    def wait_branch_ready(self):
        """get_branch's answer once READY, lineage checked (check_branch).

        A state that ends by itself (INIT, IMPORTING, RESETTING, any state
        with a pending_state, an unknown one) is polled for up to WAIT_S.
        ARCHIVED with no pending_state doesn't end by itself: the wake takes
        over (at most once a run), with this very answer (its lineage is
        checked again first), and returns its READY branch or raises.
        DELETED fails at once. A dry run never wakes: on ARCHIVED it returns
        None.
        """
        deadline = time.monotonic() + WAIT_S
        while True:
            branch = self.find_branch()
            st = getattr(branch, "status", None)
            state = _value(getattr(st, "current_state", None))
            pending = _value(getattr(st, "pending_state", None))
            if branch is not None and state in BRANCH_READY_STATES:
                self.check_branch(branch)
                return branch
            if branch is not None and state == BRANCH_DELETED:
                raise self._deleted(st)
            if branch is not None and state == BRANCH_ARCHIVED and not pending:
                return self.wake(branch)
            if time.monotonic() > deadline:
                raise RuntimeError(
                    f"{self.branch} isn't READY after {WAIT_S}s ({state or 'missing'})"
                )
            time.sleep(POLL_S)

    def _deleted(self, status) -> BranchUnusable:
        deleted = _when(getattr(status, "delete_time", None))
        purge = _when(getattr(status, "purge_time", None))
        return BranchUnusable(
            f"{self.branch} is DELETED (at {deleted}, purged at {purge}), so "
            "this run can't use or recreate it. Operator: undelete it with "
            f"`databricks postgres undelete-branch {self.branch}`, or let it "
            "purge; then rerun the failed jobs (a purged branch is recreated "
            f"from {self.source})"
        )

    def wake(self, branch):
        """Access an ARCHIVED branch so Lakebase unarchives it.

        Polling get_branch isn't access, and databricks-sdk 0.138.0 has no
        unarchive call (undelete_branch is for DELETED). The docs: Lakebase
        "automatically unarchives a branch when you access it", by a
        connection or a query. `branch` is the get_branch answer the wake
        was decided on, and its lineage is checked first: ensure_branch's
        check was on an older answer. Then, before anything connects, each
        of these fails at once: no endpoint `primary` (none is created on an
        archived branch), a disabled one (a connection can't wake it), no
        host, or production's host (G2's refusal: nothing connects to prod).

        Then up to WAKE_TRIES connect tries. Before each, the lineage of the
        latest answer is checked. After each: the branch's current_state and
        pending_state and the endpoint's state are re-read and logged on one
        line, and the branch is polled every POLL_S for WAKE_SETTLE_S, or for
        as long as a pending_state shows. READY: the lineage check, and the
        branch is returned. DELETED raises. A try starts only while
        WAKE_MIN_LEFT_S remain. If it isn't READY by then, the raise names
        the final states (when a fresh read didn't fit, the last ones read,
        and when), the last connect error and the operator's next step.

        All of it inside WAKE_CAP_S, from this call on: every SDK call, the
        credential, the connect and SELECT 1 get only the time left
        (_within, _connect_once), and a try that runs out of it is killed
        and reaped before anything else runs (_run_child). Returns None on
        a dry run.
        """
        from databricks.sdk.errors import NotFound

        self.check_branch(branch)
        start = time.monotonic()
        cap = start + WAKE_CAP_S
        status = getattr(branch, "status", None)
        name = f"{self.branch}/endpoints/{ENDPOINT_ID}"
        what = (
            f"{self.branch} is ARCHIVED "
            f"(since {_when(getattr(status, 'state_change_time', None))})"
        )

        def before_access(call: str, fn, *args, **kwargs):
            """A read the wake needs before it may connect, inside the cap.
            One that doesn't answer in time fails the run; nothing connects."""
            try:
                return _within(cap - time.monotonic(), call, fn, *args, **kwargs)
            except WakeTimeout as e:
                raise BranchUnusable(
                    f"{what}, and {e}, so nothing connected. {WAKE_ACTION}"
                ) from None

        try:
            ep = before_access("get_endpoint", self.w.postgres.get_endpoint, name=name)
        except NotFound:
            raise BranchUnusable(
                f"{what} and has no endpoint {name} to wake it through. "
                f"{WAKE_ACTION}"
            ) from None
        est = getattr(ep, "status", None)
        endpoint_read = (
            _value(getattr(est, "current_state", None)) or "unknown",
            time.monotonic(),
        )
        if getattr(est, "disabled", False):
            raise BranchUnusable(
                f"{what}, and its endpoint {name} is disabled, which a connection "
                "can't wake. Operator: re-enable it with `databricks postgres "
                f"update-endpoint {name} spec.disabled --json "
                """'{"spec": {"disabled": false}}'`, then rerun the failed jobs"""
            )
        host = getattr(getattr(est, "hosts", None), "host", None)
        if not host:
            raise BranchUnusable(
                f"{what}, and its endpoint {name} has no host. {WAKE_ACTION}"
            )
        production = before_access(
            "production's endpoint list (list_endpoints)", self.production_hosts
        )
        if _norm_host(host) in {_norm_host(h) for h in production if h}:
            raise Refused(
                f"staging's endpoint host {host} is production's; nothing connected"
            )
        if self.dry_run:
            log(
                f"{what}: a real run wakes it with up to {WAKE_TRIES} connections "
                f"to {host} (SELECT 1). Dry run: not connecting"
            )
            return None

        me = before_access("current_user.me", self.w.current_user.me)
        user = me.user_name or ""
        reads = _WakeReads(self, name, start, branch, endpoint_read)
        log(
            f"{what}: waking it with up to {WAKE_TRIES} connections to {host} "
            f"as {user} (SELECT 1), within {WAKE_CAP_S}s"
        )
        last_error = "none"
        tries = 0
        while tries < WAKE_TRIES:
            left = reads.left()
            if left <= 0 or (tries and left < WAKE_MIN_LEFT_S):
                break
            # Before every access, the lineage of the answer it rests on.
            self.check_branch(reads.branch)
            tries += 1
            try:
                _connect_once(self.w, name, host, user, cap)
                outcome = "ok"
            except WakeTryFailed as e:
                outcome = last_error = str(e)
            reads.read_branch()
            reads.read_endpoint()
            log(
                f"staging wake try {tries} of {WAKE_TRIES}: connect {outcome}, "
                f"{reads.describe()}"
            )
            settle = min(time.monotonic() + WAKE_SETTLE_S, cap)
            while True:
                if reads.branch is not None and reads.state in BRANCH_READY_STATES:
                    self.check_branch(reads.branch)
                    log(
                        f"{self.branch} is READY "
                        f"{time.monotonic() - start:.0f}s into the wake (try {tries})"
                    )
                    return reads.branch
                if reads.branch is not None and reads.state == BRANCH_DELETED:
                    raise self._deleted(reads.status)
                now = time.monotonic()
                # The polls stop one POLL_S short of the cap, so the last
                # reads still fit. (A read that didn't fit used up the time
                # left, so it ends them too.)
                if cap - now <= POLL_S or (now >= settle and not reads.pending):
                    break
                time.sleep(POLL_S)
                reads.read_branch()
        reads.read_endpoint()
        raise BranchUnusable(
            f"{self.branch} isn't READY after the wake: {tries} connect "
            f"tr{'y' if tries == 1 else 'ies'} in "
            f"{time.monotonic() - start:.0f}s (cap {WAKE_CAP_S}s). Branch "
            f"{reads.state or 'missing'}/{reads.pending or 'none'} since "
            f"{_when(getattr(reads.status, 'state_change_time', None))}"
            f"{reads.note('branch')}, endpoint {reads.endpoint}"
            f"{reads.note('endpoint')}, last connect error {last_error}. "
            f"{WAKE_ACTION}"
        )

    def ensure_endpoint(self) -> str:
        """The endpoint's name, created if the branch has none."""
        from databricks.sdk.errors import NotFound
        from databricks.sdk.service.postgres import Endpoint, EndpointSpec, EndpointType
        from google.protobuf.duration_pb2 import Duration

        name = f"{self.branch}/endpoints/{ENDPOINT_ID}"
        try:
            ep = self.w.postgres.get_endpoint(name=name)
            log(f"Reusing endpoint {ep.name or name}")
            return ep.name or name
        except NotFound:
            pass
        log(
            f"Creating endpoint {name} ({ENDPOINT_MIN_CU:g}-{ENDPOINT_MAX_CU:g} CU, "
            f"suspends after {ENDPOINT_SUSPEND_S}s idle)"
        )
        if self.dry_run:
            return name
        ep = self.w.postgres.create_endpoint(
            parent=self.branch,
            endpoint=Endpoint(
                spec=EndpointSpec(
                    endpoint_type=EndpointType.ENDPOINT_TYPE_READ_WRITE,
                    autoscaling_limit_min_cu=ENDPOINT_MIN_CU,
                    autoscaling_limit_max_cu=ENDPOINT_MAX_CU,
                    suspend_timeout_duration=Duration(seconds=ENDPOINT_SUSPEND_S),
                )
            ),
            endpoint_id=ENDPOINT_ID,
        ).wait()
        return ep.name or name

    def wait_host(self, endpoint_name: str) -> str:
        deadline = time.monotonic() + WAIT_S
        while True:
            ep = self.w.postgres.get_endpoint(name=endpoint_name)
            st = getattr(ep, "status", None)
            host = getattr(getattr(st, "hosts", None), "host", None)
            state = str(getattr(getattr(st, "current_state", None), "value", "") or "")
            if host and state in ENDPOINT_READY_STATES:
                return host
            if time.monotonic() > deadline:
                raise RuntimeError(
                    f"{endpoint_name} has no usable host after {WAIT_S}s "
                    f"(state {state or 'missing'}, host {host or 'none'})"
                )
            time.sleep(POLL_S)

    def production_hosts(self) -> set[str]:
        """Every host of production's endpoints. An error here refuses."""
        hosts = set()
        for ep in self.w.postgres.list_endpoints(parent=self.source):
            host = getattr(
                getattr(getattr(ep, "status", None), "hosts", None), "host", None
            )
            if host:
                hosts.add(host)
        return hosts

    def cdf_configs(self) -> list:
        """Every CDF config on every database of the branch, all pages.

        The SDK's list calls follow next_page_token to the end. The CDF list
        answers 404 rather than an empty page when a database has none
        (create_reverse_cdf.py:89-91); any other error propagates and refuses.
        """
        from databricks.sdk.errors import NotFound

        databases = [d.name for d in self.w.postgres.list_databases(parent=self.branch)]
        if not databases:
            raise Refused(f"{self.branch} lists no databases; can't check its feeds")
        configs = []
        for database in databases:
            try:
                configs += list(self.w.postgres.list_cdf_configs(parent=database))
            except NotFound:
                continue
        return configs


def run(resolved: dict[str, str], *, w=None, dry_run: bool = False) -> str | None:
    """The whole preflight; returns the verified host (None on a dry run that
    would create the branch). Sets BUNDLE_VAR_lakebase_pg_host to it."""
    check_names(resolved, declared_vars())
    log("G1: every staging name resolves to the staging target's own")
    project = resolved["lakebase_project_id"]
    catalog, schema = resolved.get("catalog", ""), resolved.get("lakercm_schema", "")
    check_endpoint(
        f"projects/{project}/branches/{resolved['lakebase_branch_id']}"
        f"/endpoints/{resolved.get('lakebase_endpoint_id', ENDPOINT_ID)}",
        project,
    )
    if w is None:
        from databricks.sdk import WorkspaceClient

        w = WorkspaceClient()
    lb = Lakebase(w, project, dry_run=dry_run)
    if lb.ensure_branch() is None and dry_run:
        log("dry run: the branch doesn't exist yet, so G2 and G3 wait for the deploy")
        return None
    # Checks the lineage of a new branch too, and wakes an ARCHIVED one.
    if lb.wait_branch_ready() is None:  # only a dry run, on an ARCHIVED branch
        log("dry run: the branch is ARCHIVED, so G2 and G3 wait for the deploy")
        return None
    endpoint = lb.ensure_endpoint()
    check_endpoint(endpoint, project)
    host = verified_host(
        resolved.get("lakebase_pg_host", ""),
        lb.wait_host(endpoint),
        lb.production_hosts(),
    )
    log(f"G2: endpoint {endpoint}, host {host} (not production's)")
    if not catalog or not schema:
        raise Refused("staging's catalog or schema resolves empty")
    configs = lb.cdf_configs()
    check_cdf_configs(configs, catalog, schema)
    log(f"G3: {len(configs)} change data feed config(s), all into {catalog}.{schema}")
    # Only now, with every check passed: every later bundle summary, script
    # and app config in this run reads the verified host.
    os.environ["BUNDLE_VAR_lakebase_pg_host"] = host
    return host


if __name__ == "__main__":
    sys.exit("run through scripts/deploy_all.py --target staging")
