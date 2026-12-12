"""
LakeRCM Lakebase Endpoint Monitor

Background asyncio task that polls the Lakebase Autoscaling endpoint state
every 30s and writes transitions to public.lakebase_events. Powers the
admin diagnostics page (cold-start history, spin-up/spin-down).

Endpoint state values (databricks.sdk EndpointStatusState):
    INIT    — endpoint is starting / initializing
    ACTIVE  — endpoint is serving traffic
    IDLE    — endpoint suspended / scaled to zero

A cold start is the IDLE -> INIT -> ACTIVE sequence. cold_start_seconds runs
from the last poll that saw IDLE to the first that sees ACTIVE. That's an upper
bound on the wake, at the poll's resolution.

No DB call while the endpoint is idle. A write opens a Postgres
connection, and a connection is what wakes a suspended endpoint. Writing the
ACTIVE -> IDLE event used to wake the endpoint again within one poll of every
suspend. Every transition is now held in memory, with the time it was seen,
and written only on a poll that sees the compute up, oldest first. Each stays
held until its INSERT succeeds, so a write that fails during the wake is
retried on a later awake poll. The queue keeps at most MAX_HELD_EVENTS. A
restart while events are held loses them, which the design accepts.

The one DB touch before any state is seen is at boot: _run's
_read_last_state_from_db. Boot connects anyway (alembic upgrade, the pool's
min_size connection, main.py:86-101), so that read is a documented exception.
"""

import asyncio
import json
import logging
import time
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from databricks.sdk import WorkspaceClient

import dependencies
from config import settings

logger = logging.getLogger(__name__)

POLL_INTERVAL_SECONDS = 30
# Unwritten events kept at most. Past it, the oldest is dropped with a warning.
MAX_HELD_EVENTS = 50

# The states that show the compute is up, so a write can't be what wakes it.
# IDLE is suspended. DEGRADED, a missing state and a failed API read prove
# nothing either way, so they don't count.
_AWAKE_STATES = frozenset({"ACTIVE", "INIT"})


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


class LakebaseMonitor:
    def __init__(
        self,
        workspace_client: WorkspaceClient,
        endpoint_name: str,
        poll_interval_seconds: int = POLL_INTERVAL_SECONDS,
    ):
        self.workspace_client = workspace_client
        self.endpoint_name = endpoint_name
        self.poll_interval_seconds = poll_interval_seconds
        self._task: Optional[asyncio.Task] = None
        self._stop = asyncio.Event()

        self._last_state: Optional[str] = None
        # Monotonic time of the LAST poll that saw the endpoint IDLE. The wake
        # began after it, so it starts the cold-start clock on IDLE -> non-IDLE.
        self._idle_at_mono: Optional[float] = None
        # Set on IDLE -> non-IDLE; cleared once ACTIVE is observed.
        self._cold_start_began_at: Optional[float] = None
        # Transitions not written yet, oldest first. Each stays until its
        # INSERT succeeds, on a poll that sees the compute up.
        self._pending: List[Dict[str, Any]] = []

    def start(self) -> None:
        if self._task is not None and not self._task.done():
            return
        self._stop.clear()
        self._task = asyncio.create_task(self._run(), name="lakebase_monitor")
        logger.info(
            "lakebase_monitor started (endpoint=%s, interval=%ds)",
            self.endpoint_name,
            self.poll_interval_seconds,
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
        # Seed _last_state from the latest event so a restart doesn't
        # double-record the current steady state. This is the boot exception
        # to "no DB call while idle" (see the module docstring). Off the event
        # loop, on the default thread pool like the ticks' reads and flush
        # it runs as serving starts.
        self._last_state = await asyncio.to_thread(self._read_last_state_from_db)
        while not self._stop.is_set():
            try:
                await self._tick()
            except Exception as e:
                logger.warning("lakebase_monitor tick failed: %s", e)
            try:
                await asyncio.wait_for(
                    self._stop.wait(), timeout=self.poll_interval_seconds
                )
            except asyncio.TimeoutError:
                pass

    async def _tick(self) -> None:
        # SDK calls are blocking — run in the default thread pool so we don't
        # stall the event loop. A failed read raises to _run, which logs it:
        # no event and no DB call.
        endpoint = await asyncio.to_thread(
            self.workspace_client.postgres.get_endpoint, self.endpoint_name
        )
        state = self._extract_state(endpoint)
        if state is None:
            return

        now_mono = time.monotonic()

        # Move the anchor on EVERY poll that sees IDLE, so the next non-IDLE
        # poll measures the wake and not the idle period. It used to keep the
        # first IDLE poll. While the ACTIVE -> IDLE write re-woke the endpoint
        # within one poll, the two were about the same. They aren't any more.
        if state == "IDLE":
            self._idle_at_mono = now_mono

        if state != self._last_state:
            self._hold_transition(state, now_mono, endpoint)

        if state not in _AWAKE_STATES:
            # Writing now would open a connection and wake the endpoint. Held
            # events wait for a poll that sees the compute up.
            return
        if self._pending:
            # Any awake poll flushes, an unchanged ACTIVE one included, so a
            # write that failed is retried.
            await asyncio.to_thread(self._flush_pending)

    def _hold_transition(self, state: str, now_mono: float, endpoint) -> None:
        cold_start_seconds = None
        # Wake-up start: ANY transition out of IDLE counts. Lakebase
        # autoscaling often skips INIT and goes directly IDLE -> ACTIVE,
        # so the original "IDLE -> INIT" trigger never fired in practice.
        if self._last_state == "IDLE" and state != "IDLE":
            self._cold_start_began_at = self._idle_at_mono or now_mono
        # Wake-up complete: clamp to the moment we first see ACTIVE.
        if state == "ACTIVE" and self._cold_start_began_at is not None:
            cold_start_seconds = max(0.0, now_mono - self._cold_start_began_at)
            self._cold_start_began_at = None

        self._pending.append(
            {
                "ts": _utcnow(),
                "prev_state": self._last_state,
                "new_state": state,
                "cold_start_seconds": cold_start_seconds,
                "metadata": self._metadata(endpoint),
            }
        )
        self._last_state = state
        if len(self._pending) > MAX_HELD_EVENTS:
            dropped = self._pending.pop(0)
            logger.warning(
                "lakebase_monitor: more than %d unwritten events; dropped the "
                "oldest (%s -> %s seen at %s)",
                MAX_HELD_EVENTS,
                dropped["prev_state"],
                dropped["new_state"],
                dropped["ts"].isoformat(),
            )

    @staticmethod
    def _metadata(endpoint) -> Dict[str, Any]:
        spec = getattr(endpoint, "spec", None)
        status = getattr(endpoint, "status", None)
        return {
            "endpoint_type": getattr(
                getattr(spec, "endpoint_type", None), "value", None
            ),
            "min_cu": getattr(status, "autoscaling_limit_min_cu", None),
            "max_cu": getattr(status, "autoscaling_limit_max_cu", None),
            "disabled": getattr(spec, "disabled", None),
        }

    @staticmethod
    def _extract_state(endpoint) -> Optional[str]:
        status = getattr(endpoint, "status", None)
        if status is None:
            return None
        current = getattr(status, "current_state", None)
        if current is None:
            return None
        # current_state is an enum; .value is the string ("ACTIVE" etc.)
        return getattr(current, "value", str(current))

    def _read_last_state_from_db(self) -> Optional[str]:
        db = dependencies.lakercm_db
        if db is None or db.pool is None:
            return None
        try:
            rows = db._execute_query(
                "SELECT new_state FROM public.lakebase_events "
                "WHERE endpoint_name = %s ORDER BY ts DESC LIMIT 1",
                (self.endpoint_name,),
                # It runs during startup, on a thread.
                timeout_s=settings.db_monitor_timeout_seconds,
            )
            if rows:
                return rows[0]["new_state"]
        except Exception as e:
            logger.debug("could not seed last_state from db: %s", e)
        return None

    def _flush_pending(self) -> None:
        """Write held events oldest first, each with the time it was seen.

        An event stays held until its INSERT succeeds. The first failure stops
        the flush, so the order holds and the rest wait for the next awake poll.
        The first awake poll is the wake itself, when a write is most likely to
        fail. That's at least once: an INSERT whose commit went through but
        whose reply was lost is written again (accepted, with no schema change).
        """
        db = dependencies.lakercm_db
        if db is None or db.pool is None:
            logger.debug(
                "no db pool yet; keeping %d event record(s)", len(self._pending)
            )
            return
        while self._pending:
            event = self._pending[0]
            cold_start_seconds = event["cold_start_seconds"]
            try:
                db._execute_query(
                    "INSERT INTO public.lakebase_events "
                    "  (ts, endpoint_name, prev_state, new_state, "
                    "   cold_start_seconds, metadata) "
                    "VALUES (%s, %s, %s, %s, %s, %s::jsonb)",
                    (
                        event["ts"],
                        self.endpoint_name,
                        event["prev_state"],
                        event["new_state"],
                        cold_start_seconds,
                        json.dumps(event["metadata"]),
                    ),
                    fetch=False,
                    timeout_s=settings.db_monitor_timeout_seconds,
                )
            except Exception as e:
                logger.warning(
                    "failed to record lakebase event (%d held, retried on the "
                    "next awake poll): %s",
                    len(self._pending),
                    e,
                )
                return
            self._pending.pop(0)
            logger.info(
                "lakebase transition: %s -> %s (cold_start=%s)",
                event["prev_state"],
                event["new_state"],
                f"{cold_start_seconds:.2f}s" if cold_start_seconds else "n/a",
            )
