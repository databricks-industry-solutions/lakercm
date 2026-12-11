"""Run blocking SDK, warehouse and Lakebase calls off the event loop.

The reviewer app is one uvicorn process, so one event loop. A blocking call in
an `async def` route (a warehouse poll, a SCIM lookup, a files upload, an SDK
header read, a Postgres query) stalls every other request, every /copilotkit
stream and /health until it returns. Routes stay `async def` and hand each
blocking section to one of these pools:

- run_warehouse: Statement Execution reads. A statement can hold its thread
  for up to ~121 s with no fault (a 30 s server wait, then the poll), and a
  dashboard load starts four at once, so they get their own small pool and
  can't crowd out the short calls.
- run_sdk: every other SDK call (SCIM, Files, current_user.me(), the app's
  auth header, /api/me's lookups, admin's endpoint read).
- run_db: a route's LakeRCMDatabase calls, the handler's whole Lakebase
  section in one closure. One thread per pooled connection
  (db_pool_max_connections): more would only wait on psycopg's pool.

A closure runs on one pool only and never waits on another, so a full pool of
one class can't hold the others' threads.

None is asyncio's default executor, which already runs the relay's owner
check, user row and turn save (routes/chat.py), nor anyio's thread limiter,
which runs every sync dependency. A slow warehouse or a waking Lakebase can't
take their threads.

Admission is bounded. Each pool takes one running call per worker plus at most
one waiting call per worker. Past that, run() raises Busy (503 with
Retry-After) before anything is submitted. A call keeps its slot until its
thread really ends: cancelling the awaiting request frees a call that hasn't
started, but a running one holds its slot until it returns.

Each submission runs in its own copy of the caller's context, so OTel's span
parent (a contextvar) reaches the call, and gets its own stop flag
(services/call_stop.py), set when the awaiting request is cancelled.
"""

from __future__ import annotations

import asyncio
import concurrent.futures
import contextvars
import functools
import logging
import threading
from typing import Any, Callable, Optional, TypeVar

from fastapi import HTTPException

from services import call_stop

logger = logging.getLogger(__name__)

T = TypeVar("T")

# Per process. Four warehouse reads in flight is one dashboard load; the SDK
# pool covers the short calls of many concurrent requests. Both are module
# constants. The warehouse count lives in call_stop (standard
# library only), because services.warehouse sizes its cancel runner by it
# without importing this.
WAREHOUSE_WORKERS = call_stop.WAREHOUSE_WORKERS
SDK_WORKERS = 16
# The DB pool's size until main.py sets it from db_pool_max_connections at
# import, before serving (size_db_pool). 10 is that setting's default. It isn't
# read here because test modules stub config without it.
DB_WORKERS = 10

# What a refused call answers. Fixed text: nothing about the pool's state.
BUSY_DETAIL = "The server is busy; please retry in a few seconds."
RETRY_AFTER_S = 5


class Busy(HTTPException):
    """A pool is full: running and waiting slots all taken. Raised before
    anything is submitted, so the refused call never runs."""

    def __init__(self, pool: str):
        super().__init__(
            status_code=503,
            detail=BUSY_DETAIL,
            headers={"Retry-After": str(RETRY_AFTER_S)},
        )
        self.pool = pool


class Pool:
    """One ThreadPoolExecutor with bounded admission (see the module docstring)."""

    def __init__(self, name: str, workers: int):
        self.name = name
        self._lock = threading.Lock()
        self._in_use = 0
        self._stops: set[threading.Event] = set()
        self._executor: Optional[concurrent.futures.ThreadPoolExecutor] = None
        self.resize(workers)

    def resize(self, workers: int) -> None:
        """Set the size. A new size only before the pool's first call: a
        running executor keeps the size it started with."""
        with self._lock:
            if workers == getattr(self, "workers", None):
                return
            if self._executor is not None:
                raise RuntimeError(f"offload pool {self.name} is already running")
            self.workers = workers
            # Running calls plus at most one waiting call per worker.
            self.capacity = 2 * workers

    @property
    def in_use(self) -> int:
        """Slots taken: calls running or waiting for a worker."""
        with self._lock:
            return self._in_use

    def _pool(self) -> concurrent.futures.ThreadPoolExecutor:
        # Called with self._lock held.
        if self._executor is None:
            self._executor = concurrent.futures.ThreadPoolExecutor(
                max_workers=self.workers, thread_name_prefix=f"offload-{self.name}"
            )
        return self._executor

    def _release(self, stop: threading.Event) -> None:
        with self._lock:
            self._in_use -= 1
            self._stops.discard(stop)

    def submit(
        self, fn: Callable[..., T], /, *args: Any, **kwargs: Any
    ) -> tuple[concurrent.futures.Future, threading.Event]:
        """Admit and submit one call, or raise Busy with nothing submitted."""
        stop = threading.Event()
        context = contextvars.copy_context()
        context.run(call_stop.bind, stop)
        with self._lock:
            if self._in_use >= self.capacity:
                logger.warning(
                    "offload pool %s is full (%d running or waiting): refused a call",
                    self.name,
                    self._in_use,
                )
                raise Busy(self.name)
            self._in_use += 1
            self._stops.add(stop)
            try:
                future = self._pool().submit(
                    context.run, functools.partial(fn, *args, **kwargs)
                )
            except BaseException:
                self._in_use -= 1
                self._stops.discard(stop)
                raise
        # The slot is freed when the thread's work ends (or a call that never
        # started is cancelled), not when the awaiting coroutine gives up.
        future.add_done_callback(lambda _f: self._release(stop))
        return future, stop

    async def run(self, fn: Callable[..., T], /, *args: Any, **kwargs: Any) -> T:
        """Run fn(*args, **kwargs) on this pool and await its result.

        Exceptions raised by fn come back unchanged (an HTTPException keeps its
        status). If the awaiting request is cancelled, the stop flag is set; a
        call that hasn't started never runs.
        """
        future, stop = self.submit(fn, *args, **kwargs)
        try:
            return await asyncio.wrap_future(future)
        except asyncio.CancelledError:
            stop.set()
            raise

    def shutdown(self) -> None:
        """Never blocks: queued calls are dropped, running ones are told to
        stop and finish on their own."""
        with self._lock:
            executor, self._executor = self._executor, None
            stops = list(self._stops)
        for stop in stops:
            stop.set()
        if executor is not None:
            executor.shutdown(wait=False, cancel_futures=True)


WAREHOUSE = Pool("warehouse", WAREHOUSE_WORKERS)
SDK = Pool("sdk", SDK_WORKERS)
DB = Pool("db", DB_WORKERS)


def size_db_pool(workers: int) -> None:
    """main.py, at import: db_pool_max_connections."""
    DB.resize(workers)


async def run_warehouse(fn: Callable[..., T], /, *args: Any, **kwargs: Any) -> T:
    return await WAREHOUSE.run(fn, *args, **kwargs)


async def run_sdk(fn: Callable[..., T], /, *args: Any, **kwargs: Any) -> T:
    return await SDK.run(fn, *args, **kwargs)


async def run_db(fn: Callable[..., T], /, *args: Any, **kwargs: Any) -> T:
    return await DB.run(fn, *args, **kwargs)


def shutdown() -> None:
    """For the app's lifespan exit: returns at once."""
    for pool in (WAREHOUSE, SDK, DB):
        pool.shutdown()
