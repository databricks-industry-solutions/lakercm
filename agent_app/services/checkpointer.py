"""
LangGraph PostgresSaver wired to the shared Lakebase pool.

The checkpointer persists agent state (messages, tool_calls, etc.) across
invocations of the same thread_id. Crash-safe mid-turn state and
interrupt/resume semantics depend on this.

Two flavors live here, backed by the SAME `public.checkpoint_*` tables:

  - `get_checkpointer()` → sync `PostgresSaver`, used by the legacy
    `/responses` SSE path which runs `agent.invoke(...)` in a worker
    thread. Sync methods (`get_tuple`, `put`, `delete_thread`).
  - `get_async_checkpointer()` → async `AsyncPostgresSaver`, used by
    the AG-UI `/copilotkit` path. The AG-UI runtime awaits
    `graph.aget_state(...)` → `checkpointer.aget_tuple(...)`; the sync
    saver's base `aget_tuple` raises NotImplementedError, hence the
    split.

Both share the same group-backed Postgres role
(`lakercm-checkpoint-runtime`) — see scripts/add_lakebase_roles.py.
Setup is one-time and idempotent; the async setup runs from the FastAPI
lifespan startup handler so the AsyncConnectionPool is bound to the
running event loop.

The AG-UI graphs are compiled at module import, before the startup handler
has opened the pool or run setup(), so they are never given the async saver
there, whether or not a loop is running (Uvicorn imports `main:app` inside
its loop; a plain import has none). They start on a MemorySaver and register
with `hold_for_lakebase()`; the startup handler moves them onto the async
saver with `adopt_lakebase_checkpointer()` once setup() succeeds.

A failed init is not silent. The startup handler retries a few times before
Uvicorn serves anything (`bootstrap_async_checkpointer()`), then records the
failure, and /health reports `conversation_durability` from the saver each
cached graph actually holds (`saver_kind()`, `conversation_durability()`):
degraded, with a reason code, until the agent is restarted after a repair.
There is no live adoption after startup: a chat that began on the MemorySaver
would lose its turns while the warning cleared.
"""

import asyncio
import logging
import re
from typing import Any, Callable, Dict, Optional

from langgraph.checkpoint.postgres import PostgresSaver

try:
    from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
except ImportError:  # pragma: no cover - test stubs / older package shapes
    AsyncPostgresSaver = None  # type: ignore[assignment]

from services.lakehouse_db import get_db
from services.preview_fault import checkpointer_init_faulted

try:
    from services.lakehouse_db import lakebase_operation_span, _set_pool_stats
except ImportError:  # pragma: no cover - unit-test stubs install get_db only
    from contextlib import contextmanager

    @contextmanager
    def lakebase_operation_span(*args, **kwargs):
        yield None

    def _set_pool_stats(*args, **kwargs) -> None:
        return None


logger = logging.getLogger(__name__)

_checkpointer_singleton: Optional[PostgresSaver] = None
_checkpointer_resolved: bool = False

_async_checkpointer_singleton: Optional[Any] = None
_async_pool_opened: bool = False
_async_setup_done: bool = False

# Compiled AG-UI graphs still on their boot-time MemorySaver, and how many
# have moved onto the async Lakebase saver.
_graphs_awaiting_lakebase: list = []
_graphs_on_lakebase: int = 0

# Outcome of the startup init (bootstrap_async_checkpointer). init_failed stays
# False until every attempt has failed or the deadline has passed; before the
# startup handler runs, /health reads checkpointer_not_ready instead. The last
# error's type name is for the one ERROR log only, never for /health.
_async_init_failed: bool = False
_async_init_attempts: int = 0
_async_init_error_type: Optional[str] = None

# Startup-only retry, before Uvicorn serves a request: up to 3 attempts, 2s then
# 5s apart, under one deadline. Covers a Lakebase compute waking from
# scale-to-zero and a connection reset at boot. An unreachable endpoint spends
# up to the pool's 30s getconn timeout per attempt inside setup(), so the
# deadline usually ends that case at the second attempt.
INIT_MAX_ATTEMPTS = 3
INIT_RETRY_DELAYS_S = (2.0, 5.0)
INIT_DEADLINE_S = 45.0

# saver_kind() values, as reported per graph on /health.
SAVER_POSTGRES = "postgres"
SAVER_MEMORY = "memory"
SAVER_NONE = "none"

# conversation_durability() reason codes, in precedence order. Codes only: an
# exception's text or type never reaches /health.
REASON_INIT_FAILED = "checkpointer_init_failed"
REASON_NOT_READY = "checkpointer_not_ready"
REASON_GRAPH_NONE = "graph_none"
REASON_GRAPH_MEMORY = "graph_memory"
REASON_REPORT_FAILED = "report_failed"


def get_checkpointer() -> Optional[PostgresSaver]:
    """Return the process-wide sync PostgresSaver, bound to the shared pool.

    Returns None if setup() fails AND the expected tables don't already exist
    — so the agent can run stateless instead of raising on every request.
    """
    global _checkpointer_singleton, _checkpointer_resolved
    if _checkpointer_resolved:
        return _checkpointer_singleton

    # Preview slots only (services/preview_fault.py): fail init on purpose, as
    # a broken grant would, so the agent runs stateless here too.
    if checkpointer_init_faulted():
        logger.warning("Checkpointer init failed (preview fault) — running stateless")
        _checkpointer_singleton = None
        _checkpointer_resolved = True
        return None

    # Run setup + probe with tracing disabled — PostgresSaver.setup()
    # issues CREATE TABLE IF NOT EXISTS DDL on first call, which autolog
    # would otherwise emit as an orphan root trace into the experiment.
    from services.tracing import tracing_disabled

    pool = get_db().get_pool()
    saver = PostgresSaver(pool)
    with tracing_disabled():
        try:
            saver.setup()
            _checkpointer_singleton = saver
            _checkpointer_resolved = True
            return _checkpointer_singleton
        except Exception as setup_err:
            logger.warning("PostgresSaver.setup() failed: %s", setup_err)

        # Setup failed — verify the tables already exist (someone else ran the
        # DDL). If they don't, cache None so create_react_agent runs stateless
        # instead of blowing up on every invoke.
        try:
            with pool.connection() as conn:
                with conn.cursor() as cur:
                    cur.execute("SELECT 1 FROM public.checkpoint_migrations LIMIT 1")
            _checkpointer_singleton = saver
        except Exception as probe_err:
            logger.warning(
                "Checkpointer tables unavailable (%s) — running agent stateless",
                probe_err,
            )
            _checkpointer_singleton = None

    _checkpointer_resolved = True
    return _checkpointer_singleton


def get_async_checkpointer() -> Optional[AsyncPostgresSaver]:
    """Return the process-wide async AsyncPostgresSaver, or None before the loop.

    The instance is bound to the lazy AsyncConnectionPool returned by
    `lakehouse_db.get_async_pool()`, which is created with `open=False`; the
    pool is opened and setup() awaited by `init_async_checkpointer()`, which
    the FastAPI lifespan runs once at startup.

    The saver can only be built inside a running event loop: its constructor
    calls `asyncio.get_running_loop()`. Called at module import, this used to
    raise "no running event loop", so every AG-UI graph fell back to a
    MemorySaver and stayed there. Without a loop it now returns None, and the
    startup handler builds the saver and moves those graphs onto it.
    """
    global _async_checkpointer_singleton
    if _async_checkpointer_singleton is not None:
        return _async_checkpointer_singleton
    if AsyncPostgresSaver is None:
        logger.warning("AsyncPostgresSaver unavailable; AG-UI checkpointer disabled")
        return None
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return None
    try:
        pool = get_db().get_async_pool()
    except Exception as e:
        logger.warning("AsyncConnectionPool unavailable: %s", e)
        return None
    _async_checkpointer_singleton = AsyncPostgresSaver(pool)
    return _async_checkpointer_singleton


def get_ready_async_checkpointer() -> Optional[AsyncPostgresSaver]:
    """The async saver once setup() has succeeded, else None. For compiling
    the AG-UI graphs.

    Uvicorn imports `main:app` inside its running event loop, so at import
    get_async_checkpointer() can already build a saver, before its pool is
    open or setup() has run. A graph compiled with that saver skipped
    hold_for_lakebase(): /health counted it neither on Lakebase nor on memory,
    and if setup() then failed it kept the broken saver. Until setup()
    succeeds this returns None, so every AG-UI graph starts on a MemorySaver
    and is held, with or without a loop at import.
    """
    if not _async_setup_done:
        return None
    return _async_checkpointer_singleton


def hold_for_lakebase(graph: Any) -> None:
    """Register a compiled AG-UI graph built on the boot-time MemorySaver."""
    _graphs_awaiting_lakebase.append(graph)


def adopt_lakebase_checkpointer() -> int:
    """Move every held graph onto the async Lakebase saver. Returns how many.

    A compiled graph reads `.checkpointer` on every run, and the AG-UI agents
    and their per-request clones share the graph object, so one assignment
    covers every later turn. Does nothing until setup() has succeeded; the
    graphs then keep their MemorySaver and /health reports them.
    """
    global _graphs_on_lakebase
    saver = _async_checkpointer_singleton
    if saver is None or not _async_setup_done:
        return 0
    moved = 0
    while _graphs_awaiting_lakebase:
        _graphs_awaiting_lakebase.pop().checkpointer = saver
        moved += 1
    _graphs_on_lakebase += moved
    return moved


def saver_kind(saver: Any) -> str:
    """What a compiled graph's `.checkpointer` really is: "postgres", "memory"
    or "none".

    "postgres" only by identity with a ready singleton: the async saver once
    setup() has succeeded, or the resolved sync saver. Anything else that is
    not None, a MemorySaver or an async saver whose setup() never succeeded,
    is "memory": its state does not survive a restart. No I/O.
    """
    if saver is None:
        return SAVER_NONE
    if _async_setup_done and saver is _async_checkpointer_singleton:
        return SAVER_POSTGRES
    if (
        _checkpointer_resolved
        and _checkpointer_singleton is not None
        and saver is _checkpointer_singleton
    ):
        return SAVER_POSTGRES
    return SAVER_MEMORY


def conversation_durability(graph_report: Callable[[], Dict[str, str]]) -> dict:
    """Whether conversations survive a restart, for /health.

    `graph_report` returns {cache_key: saver_kind} for every cached AG-UI graph
    (agent.graph.graph_saver_report). Durable iff setup() succeeded and every
    graph is on Postgres; an empty report then counts as durable, since a graph
    compiled later gets the ready saver. Otherwise ephemeral, with the first
    reason that applies: checkpointer_init_failed, checkpointer_not_ready,
    graph_none, graph_memory. "unknown" (report_failed) only if the report
    raises. `reason` is None iff durable. `graphs` is for the agent's own
    /health; the reviewer app relays only state and reason. No I/O.
    """
    try:
        graphs = {str(key): str(kind) for key, kind in dict(graph_report()).items()}
    except Exception as e:
        logger.warning("Graph saver report failed: %s", type(e).__name__)
        return {"state": "unknown", "reason": REASON_REPORT_FAILED, "graphs": {}}

    kinds = set(graphs.values())
    if _async_init_failed:
        reason = REASON_INIT_FAILED
    elif not _async_setup_done:
        reason = REASON_NOT_READY
    elif SAVER_NONE in kinds:
        reason = REASON_GRAPH_NONE
    elif kinds - {SAVER_POSTGRES}:
        reason = REASON_GRAPH_MEMORY
    else:
        return {"state": "durable", "reason": None, "graphs": graphs}
    return {"state": "ephemeral", "reason": reason, "graphs": graphs}


def checkpointer_status() -> dict:
    """Read-only snapshot of checkpointer readiness for /health.

    No side effects: reads the module-level flags only — never constructs
    pools or triggers setup() (health probes must not mutate state).
    """
    return {
        "async_pool_opened": _async_pool_opened,
        "async_setup_done": _async_setup_done,
        "sync_resolved": _checkpointer_resolved,
        "sync_available": _checkpointer_singleton is not None,
        "agui_graphs_on_lakebase": _graphs_on_lakebase,
        "agui_graphs_on_memory": len(_graphs_awaiting_lakebase),
        "init_failed": _async_init_failed,
        "init_attempts": _async_init_attempts,
    }


_ENDPOINT_NAME_RE = re.compile(
    r"\Aprojects/[^/\s]+/branches/(?P<branch>[^/\s]+)/endpoints/[^/\s]+\Z"
)


def lakebase_branch(endpoint_name: Optional[str]) -> Optional[str]:
    """The Lakebase branch id in an ENDPOINT_NAME resource path, else None.

    projects/<project>/branches/<branch>/endpoints/<endpoint>: the branch whose
    endpoint every pool connects to, so the branch the checkpoint tables and
    the store live on. "production" on dev; "pvN" on a preview slot, which has
    its own child branch. A string parse for /health: no I/O, no secrets.
    """
    match = _ENDPOINT_NAME_RE.match((endpoint_name or "").strip())
    return match.group("branch") if match else None


async def init_async_checkpointer() -> bool:
    """Open the async pool and run AsyncPostgresSaver.setup() exactly once.

    Called from the FastAPI startup hook so all async operations run on
    the live event loop. Idempotent — short-circuits on the second call.
    Returns True on success, False on failure (caller may fall back to
    MemorySaver). Safe to call again after a failure: a failed open() leaves
    the pool unopened, a failed setup() leaves the same saver to rerun it.
    A failure's exception type is kept in _async_init_error_type for the
    startup handler's ERROR log.
    """
    global _async_pool_opened, _async_setup_done, _async_init_error_type
    if _async_setup_done:
        return True

    # Preview slots only (services/preview_fault.py): every attempt fails, so
    # the startup retry runs its 3 attempts and records checkpointer_init_failed
    # exactly as a real failure would. Off, and ignored, on dev and prod.
    if checkpointer_init_faulted():
        logger.warning("Async checkpointer init failed: preview fault")
        _async_init_error_type = "PreviewFaultError"
        return False

    saver = get_async_checkpointer()
    if saver is None:
        logger.warning("Async checkpointer not constructed; skipping setup")
        _async_init_error_type = "AsyncPostgresSaverUnavailable"
        return False

    pool = get_db().get_async_pool()
    with lakebase_operation_span(
        "lakebase.async_checkpointer.open_pool", span_type="UNKNOWN"
    ):
        try:
            if not _async_pool_opened:
                await pool.open()
                _async_pool_opened = True
                logger.info("Async Lakebase pool opened")
        except Exception as e:
            logger.warning("AsyncConnectionPool.open() failed: %s", e)
            _async_init_error_type = type(e).__name__
            return False

    with lakebase_operation_span(
        "lakebase.async_checkpointer.setup", span_type="UNKNOWN"
    ):
        try:
            await saver.setup()
            _async_setup_done = True
            logger.info(
                "AsyncPostgresSaver.setup() succeeded — AG-UI checkpointer ready"
            )
            return True
        except Exception as e:
            logger.warning("AsyncPostgresSaver.setup() failed: %s", e)
            _async_init_error_type = type(e).__name__
            return False


async def init_async_checkpointer_with_retry() -> bool:
    """init_async_checkpointer(), retried at startup only, under one deadline.

    Runs inside the startup handler, before Uvicorn serves a request, so no
    conversation exists yet and nothing is swapped under a live chat. Up to
    INIT_MAX_ATTEMPTS, INIT_RETRY_DELAYS_S apart, within INIT_DEADLINE_S. A
    False return and a raise both count as a failed attempt; the success path
    adds no delay. If every attempt fails, the deadline passes or the hook is
    cancelled: one ERROR log with the exception type, init_failed is set, and
    /health stays degraded (checkpointer_init_failed) until a restart after
    the repair. No background retry, no fail-fast.

    wait_for can only cut short what yields to the loop, so nothing on this
    path may block it: the async pool mints each credential in a thread
    (AgentLakehouseDB._fresh_conninfo_async), and a first get_db() runs in one.
    """
    global _async_init_failed, _async_init_attempts, _async_init_error_type
    attempts, delays_s, deadline_s = (
        INIT_MAX_ATTEMPTS,
        INIT_RETRY_DELAYS_S,
        INIT_DEADLINE_S,
    )
    _async_init_failed = False
    _async_init_attempts = 0
    _async_init_error_type = None

    async def _attempts() -> bool:
        global _async_init_attempts, _async_init_error_type
        for n in range(attempts):
            if n:
                await asyncio.sleep(delays_s[min(n - 1, len(delays_s) - 1)])
            _async_init_attempts += 1
            try:
                # The deadline holds only while the loop is free. A first-time
                # get_db() builds the SDK client and the sync pool, blocking
                # work, so it runs in a thread (a no-op once built at import).
                await asyncio.to_thread(get_db)
                if await init_async_checkpointer():
                    return True
            except Exception as e:
                _async_init_error_type = type(e).__name__
                logger.warning(
                    "Lakebase checkpointer init attempt %d raised %s",
                    _async_init_attempts,
                    type(e).__name__,
                )
        return False

    why = "every attempt failed"
    try:
        if await asyncio.wait_for(_attempts(), timeout=deadline_s):
            return True
    except asyncio.TimeoutError:
        why = f"the {deadline_s:g}s startup deadline passed"
        _async_init_error_type = _async_init_error_type or "TimeoutError"
    except asyncio.CancelledError:
        _record_init_failure("the startup hook was cancelled")
        raise
    _record_init_failure(why)
    return False


def _record_init_failure(why: str) -> None:
    global _async_init_failed
    _async_init_failed = True
    logger.error(
        "Lakebase checkpointer failed to initialize (%s; %d attempt(s), last "
        "error %s). AG-UI conversations stay in process memory and are lost on "
        "restart; /health reports degraded (checkpointer_init_failed) until the "
        "agent is restarted after the Lakebase grant, role or endpoint is fixed.",
        why,
        _async_init_attempts,
        _async_init_error_type or "unknown",
    )


async def bootstrap_async_checkpointer() -> bool:
    """The startup handler's job: init with the bounded retry, then move the
    held AG-UI graphs onto the async saver. Returns whether it is ready.

    On failure the graphs keep their boot-time MemorySaver and the agent keeps
    serving; init_async_checkpointer_with_retry has already logged the ERROR.
    """
    if not await init_async_checkpointer_with_retry():
        return False
    logger.info(
        "AG-UI graphs moved onto the Lakebase checkpointer: %d",
        adopt_lakebase_checkpointer(),
    )
    return True


def delete_thread(thread_id: str) -> Dict[str, Any]:
    """Remove all checkpointer rows for a thread_id.

    Prefers PostgresSaver.delete_thread (added in langgraph-checkpoint-postgres
    2.0.10) so future schema changes stay behind a stable API. Falls back to
    raw DELETE against the three known tables if the method is missing on an
    older install. Returns a status dict; does not raise on "not found" —
    deletes for a missing thread_id are a no-op by design (idempotent).
    """
    if not thread_id:
        return {"status": "skipped", "reason": "empty thread_id"}

    saver = get_checkpointer()
    if saver is None:
        # No checkpointer bound (e.g. tables missing at boot) means there is
        # nothing to delete on the agent side.
        return {"status": "skipped", "reason": "checkpointer unavailable"}

    delete_fn = getattr(saver, "delete_thread", None)
    if callable(delete_fn):
        with lakebase_operation_span(
            "lakebase.checkpointer.delete_thread", span_type="UNKNOWN"
        ) as span:
            try:
                _set_pool_stats(span, get_db().get_pool(), "db.client.pool.before")
                delete_fn(thread_id)
                _set_pool_stats(span, get_db().get_pool(), "db.client.pool.after")
                return {"status": "deleted", "method": "PostgresSaver.delete_thread"}
            except Exception as e:
                logger.error(
                    "PostgresSaver.delete_thread(%s) failed: %s",
                    thread_id,
                    e,
                    exc_info=True,
                )
                raise

    # Fallback — emulate the delete by hand. Guarded because the schema could
    # change; we still want the operation to succeed against known tables.
    logger.warning(
        "PostgresSaver.delete_thread missing; using raw-SQL fallback. "
        "Consider upgrading langgraph-checkpoint-postgres."
    )
    pool = get_db().get_pool()
    with lakebase_operation_span(
        "lakebase.checkpointer.delete_thread_raw", span_type="UNKNOWN"
    ) as span:
        try:
            _set_pool_stats(span, pool, "db.client.pool.before")
            with pool.connection() as conn:
                with conn.cursor() as cur:
                    cur.execute(
                        "DELETE FROM public.checkpoint_writes WHERE thread_id = %s",
                        (thread_id,),
                    )
                    cur.execute(
                        "DELETE FROM public.checkpoint_blobs WHERE thread_id = %s",
                        (thread_id,),
                    )
                    cur.execute(
                        "DELETE FROM public.checkpoints WHERE thread_id = %s",
                        (thread_id,),
                    )
            _set_pool_stats(span, pool, "db.client.pool.after")
            return {"status": "deleted", "method": "raw-sql-fallback"}
        except Exception as e:
            logger.error("Raw-SQL thread delete failed: %s", e, exc_info=True)
            raise
