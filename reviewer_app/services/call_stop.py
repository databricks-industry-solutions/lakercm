"""The stop flag of a call that services/offload.py runs on a worker thread.

A thread can't be interrupted. When the request awaiting an offloaded call is
cancelled (server shutdown, or an explicit wait_for), offload sets this flag
and the call checks it at its own safe points: the warehouse poll loops
(services/warehouse.py, routes/analytics.py) stop polling, cancel their
statement and run no later statement.

Standard library only: services.warehouse imports it, and the triage job
(jobs/triage_review_queue.py) imports services.warehouse without fastapi. A
call that didn't come through offload (the job, a test calling a function
directly) has no flag, so it never stops early.
"""

from __future__ import annotations

import contextvars
import threading
import time
from typing import Optional

_STOP: contextvars.ContextVar[Optional[threading.Event]] = contextvars.ContextVar(
    "lakercm_call_stop", default=None
)

# offload's warehouse pool size (services/offload.py re-exports it). It lives
# here because services.warehouse sizes its cancel runner by it and must not
# import offload, which imports fastapi (4333/4337).
WAREHOUSE_WORKERS = 4


class Stopped(Exception):
    """The request that awaited this call is gone; the call ended early."""


def bind(event: threading.Event) -> None:
    """Give the current context its stop flag (offload runs this inside the
    context it copied for one submission)."""
    _STOP.set(event)


def requested() -> bool:
    event = _STOP.get()
    return event is not None and event.is_set()


def raise_if_requested(what: str) -> None:
    if requested():
        raise Stopped(f"{what}: the awaiting request was cancelled")


def sleep(seconds: float) -> None:
    """time.sleep that wakes as soon as the stop flag is set."""
    event = _STOP.get()
    if event is None:
        time.sleep(seconds)
    else:
        event.wait(seconds)
