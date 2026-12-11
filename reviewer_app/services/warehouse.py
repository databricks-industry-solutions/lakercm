"""Minimal Statement Execution helper for warehouse reads outside analytics.

Exists so new warehouse readers cannot repeat the failure that made every
analytics endpoint report zeros: ``execute_statement`` left to the warehouse
default returns inline JSON on a PRO warehouse but an ARROW_STREAM
``result.attachment`` on a Lakehouse//RT one, where ``result.data_array`` is
None. Code that reads that as "no rows" turns a populated gold layer into an
all-zeros dashboard, silently.

So the shape is pinned here, and a result that reports rows without an inline
array raises instead of degrading to an empty list.

Every app statement goes through run_statement() (warehouse_rows here, and
routes/analytics.py), which owns the bound on it. The
warehouse doesn't bound anything: on the Lakehouse//RT warehouse the
reviewer reads, on_wait_timeout=CANCEL is ignored and neither documented
guardrail fired (a 139 s statement SUCCEEDED, qa-n20-r2d.md). So:
- the submit is one bounded POST (SUBMIT_TIMEOUT_S), never retried: the
  server waits 5 s, CONTINUE on every warehouse type, and the statement is
  tagged (app, path) for system.query.history;
- each poll is one bounded GET (POLL_TIMEOUT_S), so a hung poll can't hold
  the thread past the deadline by more than its read timeout;
- after every one of those calls the deadline (INTERACTIVE_DEADLINE_S, or
  BATCH_DEADLINE_S for the triage job) is checked. Once it has passed the
  caller gets WarehouseTimeout, even for a statement that SUCCEEDED late, and
  a statement that hasn't ended gets one explicit cancel, which does end a
  running RT statement (qa-n20-cancel.md);
- a submit that gets no answer leaves no statement id to cancel: it's a
  WarehouseTimeout too, logged with its path tag (the tags find it);
- a cancel that's skipped or fails is logged with the statement id and path,
  and never retried; that statement then runs until it ends by itself.
A request awaiting an offloaded read that goes away cancels its statement at
the next poll (services/call_stop.py).
"""

from __future__ import annotations

import logging
import threading
import time
from enum import Enum
from typing import Any, Dict, List, Optional

import requests
from databricks.sdk import WorkspaceClient
from databricks.sdk.service.sql import (
    Disposition,
    ExecuteStatementRequestOnWaitTimeout,
    Format,
    StatementParameterListItem,
    StatementResponse,
    StatementState,
)

try:
    from databricks.sdk.service.sql import QueryTag
except ImportError:  # an SDK older than query tags: the triage job's lean
    QueryTag = None  # install takes databricks-sdk>=0.70.0; it runs untagged.

from services import call_stop

logger = logging.getLogger(__name__)

_POLL_INTERVAL_S = 1.0
# How long a statement may run, from its submit, before the app cancels it and
# gives up. Interactive: 10x the slowest reviewer statement in 30 days
# of history (2.8 s, qa-n20-r1.md). Batch: the triage job, with no request
# waiting, keeps today's total (30 s submit wait + 55 s of polls).
INTERACTIVE_DEADLINE_S = 30.0
BATCH_DEADLINE_S = 85.0
# The submit's own wait: the API's minimum, so a short deadline isn't held up
# by the submit, while statements as fast as today's come back inline.
SUBMIT_WAIT_S = 5.0
SUBMIT_WAIT = "5s"
# The submit: (connect, read) seconds, one attempt; the read is
# capped by the time left. The read outlasts the server's own SUBMIT_WAIT_S
# by 3 s: a read of exactly 5 s would end just as the server answers RUNNING,
# leaving every statement slower than that with no id to poll or cancel.
SUBMIT_TIMEOUT_S = (3.0, SUBMIT_WAIT_S + 3.0)
# One poll: (connect, read) seconds; the read is capped by the time left.
POLL_TIMEOUT_S = (3.0, 5.0)
# The states a statement can't leave, by StatementState value: no cancel is
# sent for one of these.
_ENDED = frozenset({"SUCCEEDED", "FAILED", "CANCELED", "CLOSED"})
# The message every caller shows for WarehouseTimeout.
TIMED_OUT_DETAIL = "Warehouse query timed out"
APP_TAG = "lakercm-reviewer"
# The deadline and app tag run_statement uses unless told otherwise. Only the
# triage job changes them, once, at start (use_batch_deadline).
_default_deadline_s = INTERACTIVE_DEADLINE_S
_app_tag = APP_TAG

# One cancel request, no retries: (connect, read) seconds for requests, which
# the SDK depends on (the triage job, which imports this module, installs no
# httpx). The SDK's cancel_execution would retry for up to 300 s
# (databricks/sdk/_base_client.py:102, 60 s per attempt :121). These bound
# only connect and each read, not the total, and the header read before the
# POST can refresh the token with no timeout at all (databricks/sdk/
# oauth.py:209). So the cancel never runs on the caller's thread.
CANCEL_TIMEOUT_S = (3.0, 5.0)

# Cancels in flight at most, each on its own daemon thread: one per warehouse
# worker, since at most that many polls exist at once, so a burst of deadlines
# sends every cancel. None queue: a cancel is skipped and
# logged only behind cancels that are hung, and a hung refresh leaks at most
# this many daemon threads. Daemon threads never hold up process exit.
CANCEL_SLOTS = call_stop.WAREHOUSE_WORKERS
_cancel_lock = threading.Lock()
_cancels_in_flight = 0


class WarehouseReadError(RuntimeError):
    """A warehouse read failed, timed out, or came back in a shape we reject.
    Its message can carry the warehouse's own error text (SQL, table names):
    for the server log only, never a response body."""


class WarehouseTimeout(WarehouseReadError):
    """The statement passed its deadline. Its cancel was sent (best effort)."""


def use_batch_deadline(app_tag: str = "lakercm-triage") -> None:
    """For a batch process (the triage job): BATCH_DEADLINE_S and its own app
    tag for every statement after this. The reviewer app never calls it."""
    global _default_deadline_s, _app_tag
    _default_deadline_s, _app_tag = BATCH_DEADLINE_S, app_tag


def _named(statement_id: Any, tag: str) -> str:
    """How log lines name a statement: its id, and its path tag if it has one."""
    return f"{statement_id} ({tag})" if tag else str(statement_id)


def cancels_in_flight() -> int:
    with _cancel_lock:
        return _cancels_in_flight


def cancel_statement(
    workspace_client: WorkspaceClient, statement_id: Any, *, tag: str = ""
) -> None:
    """Ask the warehouse to cancel a statement we gave up on, and return at
    once. Best effort: the cancel runs on its own daemon thread, nothing waits
    for it, and a failure is logged (with the statement id and path tag),
    never raised or retried, so it can't change what the caller answers or
    hold the caller's thread."""
    global _cancels_in_flight
    if not statement_id:
        return
    with _cancel_lock:
        if _cancels_in_flight >= CANCEL_SLOTS:
            logger.warning(
                "cancel of statement %s skipped: %d cancels already in flight",
                _named(statement_id, tag),
                CANCEL_SLOTS,
            )
            return
        _cancels_in_flight += 1
    try:
        threading.Thread(
            target=_send_cancel,
            args=(workspace_client, statement_id, tag),
            name="warehouse-cancel",
            daemon=True,
        ).start()
    except Exception as exc:  # noqa: BLE001 - best effort, never raises
        _cancel_done()
        logger.warning(
            "cancel of statement %s not started: %s",
            _named(statement_id, tag),
            type(exc).__name__,
        )


def _cancel_done() -> None:
    global _cancels_in_flight
    with _cancel_lock:
        _cancels_in_flight -= 1


def _statement_request(workspace_client: WorkspaceClient, statement_id: Any = None):
    """(url, headers) of /api/2.0/sql/statements, or of /<statement_id> under
    it, as the SDK sends them. The header read can refresh the token with no
    timeout (oauth.py:209): the one wait here no timeout bounds."""
    config = workspace_client.config
    headers = dict(config._header_factory())
    workspace_id = getattr(config, "workspace_id", None)
    if workspace_id:
        headers["X-Databricks-Workspace-Id"] = str(workspace_id)
    host = (config.host or "").rstrip("/")
    url = f"{host}/api/2.0/sql/statements"
    if statement_id is not None:
        url = f"{url}/{statement_id}"
    return url, headers


def _error_text(response: Any) -> str:
    """An error answer's own words, for the log: '<error_code>: <message>'."""
    try:
        error = response.json()
        return f"{error.get('error_code', '')}: {error.get('message', '')}"
    except Exception:  # noqa: BLE001 - not JSON: the start of the body
        return (getattr(response, "text", "") or "")[:500]


def _submit_statement(
    workspace_client: WorkspaceClient, read_timeout: float, **request: Any
) -> StatementResponse:
    """The submit: the POST the SDK's execute_statement sends (databricks/sdk/
    service/sql.py:9694-9729), made once, with (SUBMIT_TIMEOUT_S[0],
    read_timeout) seconds. The SDK's own call could hold the thread 60 s per
    attempt and retry for 300 s (_base_client.py:121, :102), past any
    deadline. request takes execute_statement's keyword arguments.

    Raises requests' errors, and WarehouseReadError for an error answer. That
    message carries the warehouse's words (SQL, table names): log only."""
    body: Dict[str, Any] = {}
    for key, value in request.items():
        if value is None:
            continue
        if isinstance(value, Enum):
            value = value.value
        elif isinstance(value, list):
            value = [item.as_dict() for item in value]
        body[key] = value
    url, headers = _statement_request(workspace_client)
    headers["Accept"] = "application/json"
    headers["Content-Type"] = "application/json"
    response = requests.post(
        url, headers=headers, json=body, timeout=(SUBMIT_TIMEOUT_S[0], read_timeout)
    )
    if response.status_code >= 300:
        raise WarehouseReadError(
            f"Warehouse submit answered HTTP {response.status_code}: "
            f"{_error_text(response)}"
        )
    return StatementResponse.from_dict(response.json())


def _send_cancel(
    workspace_client: WorkspaceClient, statement_id: Any, tag: str = ""
) -> None:
    """The cancel itself: the request the SDK's
    statement_execution.cancel_execution sends (databricks/sdk/service/
    sql.py:9481-9490), made once with CANCEL_TIMEOUT_S."""
    try:
        url, headers = _statement_request(workspace_client, statement_id)
        headers["Content-Type"] = "application/json"
        response = requests.post(
            f"{url}/cancel", headers=headers, json={}, timeout=CANCEL_TIMEOUT_S
        )
        if response.status_code >= 300:
            logger.warning(
                "cancel of statement %s answered HTTP %s",
                _named(statement_id, tag),
                response.status_code,
            )
    except Exception as exc:  # noqa: BLE001 - best effort, never raises
        logger.warning(
            "cancel of statement %s failed: %s",
            _named(statement_id, tag),
            type(exc).__name__,
        )
    finally:
        _cancel_done()


def _fetch_statement(
    workspace_client: WorkspaceClient, statement_id: Any, read_timeout: float
) -> StatementResponse:
    """One poll: the GET the SDK's get_statement sends, made once, with
    (POLL_TIMEOUT_S[0], read_timeout) seconds. The SDK's own call could hold
    the thread 60 s per attempt and retry for 300 s (_base_client.py:121,
    :102), past any deadline. Raises requests' errors."""
    url, headers = _statement_request(workspace_client, statement_id)
    response = requests.get(
        url, headers=headers, timeout=(POLL_TIMEOUT_S[0], read_timeout)
    )
    response.raise_for_status()
    return StatementResponse.from_dict(response.json())


def _still_running(response: Any) -> bool:
    status = getattr(response, "status", None)
    return bool(status) and status.state in (
        StatementState.PENDING,
        StatementState.RUNNING,
    )


def _state_name(response: Any) -> str:
    status = getattr(response, "status", None)
    state = getattr(status, "state", None)
    return str(getattr(state, "value", state) or "")


def _ended(response: Any) -> bool:
    return _state_name(response) in _ENDED


def _check_deadline(
    workspace_client: WorkspaceClient,
    response: Any,
    deadline: float,
    deadline_s: float,
    tag: str,
) -> None:
    """Called after every call to the warehouse (the submit, each poll). Once
    the deadline has passed the answer is WarehouseTimeout, whatever the
    statement's state, so one that SUCCEEDED late is a 504 too. A
    statement with an id that hasn't ended gets its one cancel first."""
    if time.monotonic() < deadline:
        return
    statement_id = getattr(response, "statement_id", None)
    if not statement_id:
        logger.warning(
            "a statement (%s) passed its %g s deadline with no statement id: "
            "nothing to cancel",
            tag,
            deadline_s,
        )
    elif _ended(response):
        logger.info(
            "statement %s ended (%s) after its %g s deadline; answering as timed out",
            _named(statement_id, tag),
            _state_name(response),
            deadline_s,
        )
    else:
        # INFO: the caller's 504 is the event; a cancel that's skipped or
        # fails logs its own WARNING.
        logger.info(
            "statement %s passed its %g s deadline; cancelling it",
            _named(statement_id, tag),
            deadline_s,
        )
        cancel_statement(workspace_client, statement_id, tag=tag)
    raise WarehouseTimeout(TIMED_OUT_DETAIL)


def stop_if_requested(
    workspace_client: WorkspaceClient, response: Any, *, tag: str = ""
) -> None:
    """If the awaiting request is gone: cancel this statement unless it already
    ended, then raise call_stop.Stopped so no later poll or statement runs."""
    if not call_stop.requested():
        return
    if _still_running(response):
        cancel_statement(
            workspace_client, getattr(response, "statement_id", None), tag=tag
        )
    raise call_stop.Stopped("warehouse read: the awaiting request was cancelled")


def run_statement(
    workspace_client: WorkspaceClient,
    warehouse_id: str,
    query: str,
    params: Optional[Dict[str, str]] = None,
    *,
    tag: str,
    deadline_s: Optional[float] = None,
) -> StatementResponse:
    """Run one read-only statement to SUCCEEDED and return its response.

    User-supplied values MUST be bound via ``params`` (named ``:markers``),
    never interpolated into the statement. tag names the caller in the
    statement's query tags and in every log line about it.

    Raises WarehouseTimeout once deadline_s (default: the process's, see
    use_batch_deadline) has passed since just before the submit, whatever the
    last answer said, after sending the cancel of a statement that hasn't
    ended. It also raises WarehouseTimeout for a submit with no answer, or one
    with no statement id. It raises WarehouseReadError for a submit that
    fails, or a statement that ends in any other state than SUCCEEDED.
    Neither message is for a response body.
    """
    deadline_s = _default_deadline_s if deadline_s is None else deadline_s
    parameters = None
    if params:
        parameters = [
            StatementParameterListItem(name=k, value=v, type="STRING")
            for k, v in params.items()
        ]

    # No new statement once the awaiting request is gone.
    call_stop.raise_if_requested(f"warehouse read ({tag})")
    tags = (
        {
            "query_tags": [
                QueryTag(key="app", value=_app_tag),
                QueryTag(key="path", value=tag),
            ]
        }
        if QueryTag is not None
        else {}
    )
    deadline = time.monotonic() + deadline_s

    def left() -> float:
        # A requests timeout must be > 0; the deadline check decides the rest.
        return max(deadline - time.monotonic(), 0.001)

    try:
        response = _submit_statement(
            workspace_client,
            min(SUBMIT_TIMEOUT_S[1], left()),
            warehouse_id=warehouse_id,
            statement=query,
            parameters=parameters,
            wait_timeout=SUBMIT_WAIT,
            # Explicit, on every warehouse type: the app's deadline is the
            # bound, not the warehouse's handling of a wait that runs out.
            on_wait_timeout=ExecuteStatementRequestOnWaitTimeout.CONTINUE,
            # See the module docstring: not the warehouse default.
            format=Format.JSON_ARRAY,
            disposition=Disposition.INLINE,
            **tags,
        )
    except requests.Timeout:
        # No answer, so no statement id: nothing to cancel, and the statement
        # may still run. Its tags find it in system.query.history.
        logger.warning(
            "the submit of a statement (%s) got no answer in time: no "
            "statement id, so nothing to cancel (query tags app=%s, path=%s)",
            tag,
            _app_tag,
            tag,
        )
        raise WarehouseTimeout(TIMED_OUT_DETAIL)
    except requests.RequestException as exc:
        raise WarehouseReadError(
            f"Warehouse submit failed ({tag}): {type(exc).__name__}: {exc}"
        ) from exc
    statement_id = getattr(response, "statement_id", None)
    _check_deadline(workspace_client, response, deadline, deadline_s, tag)
    # A submit that returned after the request went: cancel it here.
    stop_if_requested(workspace_client, response, tag=tag)
    if not statement_id and not _ended(response):
        # Nothing to poll and nothing to cancel: give up now, not at the
        # deadline.
        logger.warning(
            "the submit of a statement (%s) came back with no statement id "
            "before it ended: nothing to poll or cancel (query tags app=%s, "
            "path=%s)",
            tag,
            _app_tag,
            tag,
        )
        raise WarehouseTimeout(TIMED_OUT_DETAIL)

    while _still_running(response):
        call_stop.sleep(min(_POLL_INTERVAL_S, max(deadline - time.monotonic(), 0.0)))
        stop_if_requested(workspace_client, response, tag=tag)
        _check_deadline(workspace_client, response, deadline, deadline_s, tag)
        try:
            response = _fetch_statement(
                workspace_client, statement_id, min(POLL_TIMEOUT_S[1], left())
            )
        except requests.RequestException as exc:
            # The statement is still running as far as we know; the next
            # poll, or the deadline, decides.
            logger.warning(
                "poll of statement %s failed: %s",
                _named(statement_id, tag),
                type(exc).__name__,
            )
        _check_deadline(workspace_client, response, deadline, deadline_s, tag)

    if not response.status or response.status.state != StatementState.SUCCEEDED:
        detail = (
            response.status.error.message
            if response.status and response.status.error
            else f"state={response.status.state if response.status else 'unknown'}"
        )
        raise WarehouseReadError(
            f"Warehouse query failed (statement {statement_id}): {detail}"
        )
    return response


def warehouse_rows(
    workspace_client: WorkspaceClient,
    warehouse_id: str,
    query: str,
    params: Optional[Dict[str, str]] = None,
) -> List[Dict[str, Any]]:
    """Run one read-only statement (run_statement) and return rows as dicts.

    User-supplied values MUST be bound via ``params`` (named ``:markers``),
    never interpolated into the statement.
    """
    response = run_statement(
        workspace_client, warehouse_id, query, params, tag="warehouse_rows"
    )

    if not response.result:
        return []

    if response.result.data_array is None:
        row_count = response.result.row_count or 0
        if row_count:
            raise WarehouseReadError(
                f"Warehouse returned {row_count} row(s) with no inline "
                "data_array — unexpected result disposition"
            )
        return []

    columns = [col.name for col in response.manifest.schema.columns]
    return [dict(zip(columns, row)) for row in response.result.data_array]
