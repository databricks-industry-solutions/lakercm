"""Record a thumbs-up or -down on a trace that may not be exported yet.

The agent sends a turn's trace id to the client while the turn's root span is
still open: agent/hooks.py dispatches `trace_marker` from the post-model hook,
inside the `agent_turn_agui` span that main.py opens for the turn. MLflow
exports the trace only when that root span ends, and with
MLFLOW_ENABLE_ASYNC_TRACE_LOGGING=true (bundles/apps/resources/agent_app.yml)
it queues the upload on a background thread. So a thumbs-up right at the end
of a turn can reach the backend before it has the trace, and the backend
answers NOT_FOUND. About 5 s later the same call records (the orchestrator's
--chat-flow harness, bus 2486).

`record_when_exported` retries the write on a trace-not-found answer only. One
monotonic deadline, WAIT_S after the request came in, covers all of it
whatever the backend's latency:

- Every step of a call runs inside it (`post_feedback`, `Attempt`): config,
  auth, connect, send, and each read of the answer, which is read chunk by
  chunk with the deadline checked after each, so a trickled answer is cut off
  at the deadline rather than at an idle timeout. No POST starts once auth
  has used the time up.
- The endpoint waits for a call only until the deadline. Then it aborts the
  attempt, which shuts its socket down, and answers. No worker thread is
  still writing after that. A call cut off this way may still have been
  processed by the server; the client is told the feedback couldn't be
  confirmed, and a resend can then record it twice.
- The sleeps between calls are scheduled against the time left: the backoff
  is cut short so the last call still starts MIN_ATTEMPT_S before the
  deadline, rather than giving up early when the calls themselves take time.

Any other error goes back to the caller on its first call. When the trace still
isn't there at the bound, or a call timed out, the caller answers with a fixed,
retryable 503 that carries no exception text. Nothing is queued in the
background, and /responses never waits on any of this. The bound stays under
the reviewer app's 15 s relay timeout (reviewer_app/routes/chat.py,
chat_feedback).

`feedback_request` builds the CreateAssessment call exactly as MLflow 3.18's
own store does (DatabricksTracingRestStore.create_assessment for a UC trace id,
RestStore.create_assessment otherwise), with MLflow's serializers;
tests/test_feedback_trace_wait.py pins the two to each other. The one step it
leaves out is the store's `ensure_sql_warehouse_running` for a UC trace id: a
warehouse start can take minutes, which the bound can't allow.
"""

from __future__ import annotations

import asyncio
import json
import logging
import socket
import threading
import time
from dataclasses import dataclass
from typing import Callable

logger = logging.getLogger("lakercm.agent")

# The error codes MLflow gives a REST answer that says the trace isn't there
# (mlflow.exceptions.RestException takes them from the answer's error_code).
# A 404 whose body isn't JSON (a wrong URL, a proxy page) becomes
# ENDPOINT_NOT_FOUND instead, and is not retried.
TRACE_NOT_FOUND_CODES = frozenset({"NOT_FOUND", "RESOURCE_DOES_NOT_EXIST"})

# The one deadline: the most time the endpoint spends on the write, from the
# moment the request came in, sleeps, auth and reads included.
WAIT_S = 10.0

# The backoff before each retry, longest last. Each sleep is cut short when the
# full one would leave less than MIN_ATTEMPT_S for the next call, so at most
# six calls, the last one close to the deadline.
RETRY_DELAYS_S = (0.5, 1.0, 2.0, 3.0, 3.5)

# The shortest call worth scheduling: with less budget left than this, the loop
# stops and answers. Also the least time the backoff leaves for the next call.
# It shapes the schedule only: the call then starts with whatever config and
# auth left of it, and the deadline, not this, ends it.
MIN_ATTEMPT_S = 0.5

# The longest a TCP + TLS connect may take (never past the deadline either).
CONNECT_S = 2.0

# What the client gets when the trace still isn't there, and when a call timed
# out. Fixed text: never the exception's.
TRACE_PENDING_DETAIL = (
    "The answer's trace isn't saved yet. Send the feedback again in a few seconds."
)
FEEDBACK_UNCONFIRMED_DETAIL = (
    "The feedback couldn't be confirmed in time. Send it again in a few seconds."
)
RETRY_AFTER_S = 5

# Module attributes, so tests can run the waits on a fake clock.
_sleep = asyncio.sleep
_clock = time.monotonic


class FeedbackTimeout(Exception):
    """A call got no answer inside its budget. The server may still process it."""


@dataclass(frozen=True)
class Outcome:
    """How a feedback write went: recorded or not, in how many calls and how long."""

    recorded: bool
    attempts: int
    waited_s: float
    # True when the last call ran out of time rather than finding no trace.
    timed_out: bool = False


def is_trace_not_found(exc: BaseException) -> bool:
    """True when MLflow says the trace doesn't exist (yet). Nothing else."""
    try:
        from mlflow.exceptions import MlflowException
    except ImportError:  # pragma: no cover - mlflow is a hard dependency
        return False
    return (
        isinstance(exc, MlflowException)
        and getattr(exc, "error_code", None) in TRACE_NOT_FOUND_CODES
    )


def is_no_op_trace(trace_id: str) -> bool:
    """The id a disabled tracer hands out. mlflow.log_feedback skips it, and so do we."""
    from mlflow.entities.span import NO_OP_SPAN_TRACE_ID

    return trace_id == NO_OP_SPAN_TRACE_ID


def feedback_request(
    trace_id: str,
    *,
    name: str,
    value: bool,
    rationale: str | None,
    source_id: str,
    metadata: dict[str, str] | None = None,
) -> tuple[str, dict[str, str], dict]:
    """(path, query, JSON body) of the CreateAssessment call for one human feedback.

    `metadata` is the assessment's own (string values, as MLflow keeps them):
    /feedback passes the trace owner check's result (services/trace_owner).
    """
    from mlflow.entities import AssessmentSource, Feedback
    from mlflow.environment_variables import MLFLOW_TRACING_SQL_WAREHOUSE_ID
    from mlflow.protos.service_pb2 import CreateAssessment
    from mlflow.tracing.utils import parse_trace_id_v4
    from mlflow.utils.databricks_tracing_utils import assessment_to_proto
    from mlflow.utils.proto_json_utils import message_to_json
    from mlflow.utils.rest_utils import (
        _V3_TRACE_REST_API_PATH_PREFIX,
        get_single_trace_endpoint_v4,
    )

    feedback = Feedback(
        name=name,
        value=value,
        rationale=rationale,
        source=AssessmentSource(source_type="HUMAN", source_id=source_id),
        metadata=metadata,
    )
    feedback.trace_id = trace_id
    location, uc_trace_id = parse_trace_id_v4(trace_id)
    if location is not None:
        path = f"{get_single_trace_endpoint_v4(location, uc_trace_id)}/assessments"
        body = message_to_json(assessment_to_proto(feedback))
        warehouse_id = MLFLOW_TRACING_SQL_WAREHOUSE_ID.get()
        query = {"sql_warehouse_id": warehouse_id} if warehouse_id else {}
    else:
        path = f"{_V3_TRACE_REST_API_PATH_PREFIX}/{trace_id}/assessments"
        body = message_to_json(CreateAssessment(assessment=feedback.to_proto()))
        query = {}
    return path, query, json.loads(body)


_sdk_config = None


def _config():
    """The app's Databricks auth (its SP's OAuth from the Apps env), made once."""
    global _sdk_config
    if _sdk_config is None:
        from databricks.sdk.config import Config

        _sdk_config = Config()
    return _sdk_config


def now() -> float:
    """The clock the deadline runs on (monotonic; a module attribute for tests)."""
    return _clock()


class Attempt:
    """One write under the request's single deadline, and the socket it holds.

    The worker checks the deadline before each step (config, auth, connect,
    send, every read of the answer) and gives each blocking socket call only
    the time that's left. The event loop calls abort() when the deadline
    passes, which shuts the socket down: a read blocked in the worker returns
    at once, and a write whose auth ran past the deadline never connects.
    """

    def __init__(self, deadline: float):
        self.deadline = deadline
        self.aborted = False
        self._sock = None
        self._lock = threading.Lock()

    def left(self) -> float:
        """The seconds left; FeedbackTimeout once there are none, or on abort."""
        left = self.deadline - _clock()
        if self.aborted or left <= 0:
            raise FeedbackTimeout("the request's deadline passed")
        return left

    def hold(self, sock) -> None:
        with self._lock:
            if self.aborted:
                sock.close()
                raise FeedbackTimeout("the request's deadline passed")
            self._sock = sock

    def abort(self) -> None:
        with self._lock:
            self.aborted = True
            sock, self._sock = self._sock, None
        if sock is not None:
            for close in (lambda: sock.shutdown(socket.SHUT_RDWR), sock.close):
                try:
                    close()
                except OSError:
                    pass


def _ssl_context():
    import ssl

    try:
        import certifi  # what requests verifies against

        return ssl.create_default_context(cafile=certifi.where())
    except ImportError:  # pragma: no cover - certifi ships with requests
        return ssl.create_default_context()


def post_feedback(path: str, query: dict, body: dict, attempt: Attempt) -> None:
    """One CreateAssessment call, all of it inside `attempt`'s deadline.

    Raises FeedbackTimeout when the deadline passes at any step, before the
    POST is sent if auth or config used the time up, and MLflow's own
    RestException / MlflowException for an error answer (so is_trace_not_found
    reads it the way it read mlflow.log_feedback's). No retry of its own.
    """
    from http.client import HTTPConnection, HTTPSConnection
    from urllib.parse import urlencode, urlsplit

    import requests
    from mlflow.utils.rest_utils import verify_rest_response

    attempt.left()
    cfg = _config()
    attempt.left()
    headers = {"Content-Type": "application/json", **cfg.authenticate()}
    # The token refresh is the SDK's own call, and it may have used the budget
    # up: then nothing is sent. With any time left the write goes ahead, and the
    # deadline ends it. The backoff left this call MIN_ATTEMPT_S before
    # config and auth, so refusing it below that refused every last call.
    attempt.left()
    url = urlsplit(cfg.host)
    payload = json.dumps(body).encode()
    target = path + (f"?{urlencode(query)}" if query else "")
    if url.scheme == "https":
        conn = HTTPSConnection(
            url.hostname,
            url.port,
            timeout=min(CONNECT_S, attempt.left()),
            context=_ssl_context(),
        )
    else:
        conn = HTTPConnection(url.hostname, url.port, timeout=attempt.left())
    status, chunks = 0, []
    try:
        conn.connect()
        # Our own reference: http.client drops conn.sock once an answer that
        # closes the connection has been read, but its reads use this socket.
        sock = conn.sock
        attempt.hold(sock)
        sock.settimeout(attempt.left())
        conn.request(
            "POST",
            target,
            body=payload,
            headers={**headers, "Content-Length": str(len(payload))},
        )
        sock.settimeout(attempt.left())
        response = conn.getresponse()
        status = response.status
        while not response.isclosed():
            # Each read waits at most until the deadline, and the deadline is
            # checked after each one: a server that trickles its answer is cut
            # off at the deadline, not at an idle timeout.
            try:
                sock.settimeout(attempt.left())
            except OSError:
                if attempt.aborted:
                    raise
                break  # http.client closed it: the answer is complete
            chunk = response.read1(8192)
            if not chunk:
                break
            chunks.append(chunk)
            attempt.left()
    except (TimeoutError, OSError) as e:
        if isinstance(e, TimeoutError) or attempt.aborted:
            raise FeedbackTimeout("no full answer by the deadline") from None
        raise
    finally:
        conn.close()
    answer = requests.Response()
    answer.status_code = status
    answer._content = b"".join(chunks)
    answer.encoding = "utf-8"
    verify_rest_response(answer, path)


async def record_when_exported(
    write: Callable[[Attempt], object], trace_id: str, *, started: float | None = None
) -> Outcome:
    """Call `write(attempt)` until the trace exists, for WAIT_S seconds at most.

    One deadline, WAIT_S after `started` (when the feedback request came in),
    covers everything. `write` is the blocking call; it runs in a worker
    thread, so the event loop (and every streaming turn on it) keeps going, and
    it's awaited only for the time left: at the deadline the endpoint stops
    waiting, aborts the attempt (closing its socket), and answers. Returns
    Outcome(recorded=False) when the bound runs out on trace-not-found answers,
    and Outcome(recorded=False, timed_out=True) when the deadline passed during
    a call. Raises whatever else `write` raises, on the first call that does.
    """
    start = _clock() if started is None else started
    deadline = start + WAIT_S
    delays = iter(RETRY_DELAYS_S)
    attempts = 0
    while True:
        attempts += 1
        attempt = Attempt(deadline)
        try:
            await asyncio.wait_for(
                asyncio.to_thread(write, attempt),
                timeout=max(deadline - _clock(), 0.0),
            )
        except (FeedbackTimeout, asyncio.TimeoutError, TimeoutError):
            attempt.abort()
            waited = _clock() - start
            logger.warning(
                "feedback: trace_id=%r got no answer in time at attempt %d, after "
                "%.1f s; the server may still record it, and the client is asked "
                "to send it again",
                trace_id,
                attempts,
                waited,
            )
            return Outcome(False, attempts, waited, timed_out=True)
        except Exception as exc:
            if not is_trace_not_found(exc):
                raise
            now = _clock()
            left = deadline - now
            delay = next(delays, None)
            if delay is None or left < MIN_ATTEMPT_S:
                waited = now - start
                logger.warning(
                    "feedback: trace_id=%r still not found after %d attempt(s) "
                    "in %.1f s; the client is asked to send it again",
                    trace_id,
                    attempts,
                    waited,
                )
                return Outcome(recorded=False, attempts=attempts, waited_s=waited)
            await _sleep(min(delay, left - MIN_ATTEMPT_S))
            continue
        waited = _clock() - start
        if attempts > 1:
            logger.info(
                "feedback: recorded on trace_id=%r at attempt %d, after %.1f s",
                trace_id,
                attempts,
                waited,
            )
        return Outcome(recorded=True, attempts=attempts, waited_s=waited)


def trace_pending_response(outcome: Outcome | None = None):
    """The retryable answer for a write that didn't record: 503, Retry-After."""
    from fastapi.responses import JSONResponse

    detail = (
        FEEDBACK_UNCONFIRMED_DETAIL
        if outcome is not None and outcome.timed_out
        else TRACE_PENDING_DETAIL
    )
    return JSONResponse(
        status_code=503,
        headers={"Retry-After": str(RETRY_AFTER_S)},
        content={"status": "error", "detail": detail, "retryable": True},
    )
