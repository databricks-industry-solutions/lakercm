"""Whether the agent is saving conversations durably, as its /health reports.

The agent keeps serving when its Lakebase checkpointer is down, on an
in-memory saver (or none), so a restart silently loses every conversation's
history. The agent's /health says which it is under `conversation_durability`;
this module fetches that once for the whole process and hands the same small
object to /api/me and to the AG-UI chat stream (routes/chat.py), so the UI can
warn while it is true.

Shape (the run's contract, identical on /api/me and in the stream event):

    {"state": "durable" | "ephemeral" | "unknown", "reason": <code> | None}

`reason` is None exactly when the state is durable, and is otherwise a short
snake_case code, never exception text. Only `state` and `reason` are relayed:
the agent's per-graph `graphs` map and any other key stay on the agent.

When the agent can't say, the answer is "unknown", never a guess:

    agent_legacy            the agent's /health has no conversation_durability
                            (an older agent)
    agent_unreachable       no agent URL, auth failure, timeout, connection
                            error or a non-2xx status
    invalid_agent_response  the body isn't JSON, or the field is malformed

The UI shows no notice for unknown; only an explicit ephemeral shows one.

One fetch serves every caller: the result is cached for CACHE_TTL_S after it
completes, concurrent callers share one in-flight fetch, and each fetch is
bounded by PROBE_TIMEOUT_S. A failed refresh replaces an expired durable with
unknown, so an expired durable is never served.
"""

from __future__ import annotations

import asyncio
import json
import logging
import re
import time
from typing import Awaitable, Callable

import httpx

from services.agent_client import _get_agent_app_url, _get_auth_headers

logger = logging.getLogger(__name__)

CACHE_TTL_S = 10.0
PROBE_TIMEOUT_S = 2.0

DURABLE = "durable"
EPHEMERAL = "ephemeral"
UNKNOWN = "unknown"
STATES = (DURABLE, EPHEMERAL, UNKNOWN)

AGENT_LEGACY = "agent_legacy"
AGENT_UNREACHABLE = "agent_unreachable"
INVALID_AGENT_RESPONSE = "invalid_agent_response"

# The agent's reason codes, and ours: lower snake_case, at most 64 characters.
# Anything else (free text, an exception message) is treated as malformed and
# never relayed.
_REASON_CODE = re.compile(r"[a-z][a-z0-9_]{0,63}")

# The AG-UI CUSTOM event's name, shared with the frontend.
EVENT_NAME = "conversation_durability"


def unknown(reason: str) -> dict:
    return {"state": UNKNOWN, "reason": reason}


def normalize(payload: object) -> dict:
    """The agent /health body's conversation_durability, whitelisted.

    Returns a fresh {state, reason} dict. A body without the field is an
    older agent (agent_legacy); a field that breaks the contract in any way
    (unknown state, a missing reason key, a non-null reason on durable, a
    non-code reason otherwise) is invalid_agent_response.
    """
    if not isinstance(payload, dict):
        return unknown(INVALID_AGENT_RESPONSE)
    if "conversation_durability" not in payload:
        return unknown(AGENT_LEGACY)
    value = payload["conversation_durability"]
    if not isinstance(value, dict) or "reason" not in value:
        # The reason key is required: a bare {"state": "durable"} must not be
        # read as a valid durable, which would clear a real warning.
        return unknown(INVALID_AGENT_RESPONSE)
    state = value.get("state")
    reason = value["reason"]
    if state == DURABLE:
        if reason is not None:
            return unknown(INVALID_AGENT_RESPONSE)
        return {"state": DURABLE, "reason": None}
    if state in (EPHEMERAL, UNKNOWN):
        if isinstance(reason, str) and _REASON_CODE.fullmatch(reason):
            return {"state": state, "reason": reason}
    return unknown(INVALID_AGENT_RESPONSE)


async def fetch_from_agent() -> dict:
    """GET the agent's /health once and normalize it. Never raises."""
    agent_url = (_get_agent_app_url() or "").strip().rstrip("/")
    if not agent_url:
        return unknown(AGENT_UNREACHABLE)

    async def _get() -> httpx.Response:
        # The SDK's header factory can refresh an OAuth token (blocking I/O),
        # so it runs off the event loop, inside the same deadline.
        headers = await asyncio.to_thread(_get_auth_headers)
        async with httpx.AsyncClient(timeout=httpx.Timeout(PROBE_TIMEOUT_S)) as client:
            return await client.get(f"{agent_url}/health", headers=headers)

    try:
        resp = await asyncio.wait_for(_get(), timeout=PROBE_TIMEOUT_S)
    except Exception as exc:  # noqa: BLE001 - any failure is "unreachable"
        # Type only: the message can carry the URL or auth detail.
        logger.warning("agent /health probe failed: %s", type(exc).__name__)
        return unknown(AGENT_UNREACHABLE)

    if not 200 <= resp.status_code < 300:
        logger.warning("agent /health returned HTTP %s", resp.status_code)
        return unknown(AGENT_UNREACHABLE)
    try:
        payload = resp.json()
    except ValueError:
        return unknown(INVALID_AGENT_RESPONSE)
    return normalize(payload)


class DurabilityProbe:
    """A per-process, single-flight, TTL cache over one fetch function."""

    def __init__(
        self,
        fetch: Callable[[], Awaitable[dict]],
        *,
        ttl_s: float = CACHE_TTL_S,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._fetch = fetch
        self._ttl_s = ttl_s
        self._clock = clock
        self._value: dict | None = None
        self._expires_at = 0.0
        self._lock: asyncio.Lock | None = None
        self._lock_loop: asyncio.AbstractEventLoop | None = None

    def _fresh(self) -> dict | None:
        if self._value is not None and self._clock() < self._expires_at:
            return dict(self._value)
        return None

    def _get_lock(self) -> asyncio.Lock:
        # One lock per event loop: a lock used under one loop can't be awaited
        # under another (tests run a fresh loop each).
        loop = asyncio.get_running_loop()
        if self._lock is None or self._lock_loop is not loop:
            self._lock = asyncio.Lock()
            self._lock_loop = loop
        return self._lock

    async def get(self) -> dict:
        """The current {state, reason}. Never raises."""
        cached = self._fresh()
        if cached is not None:
            return cached
        async with self._get_lock():
            # Another caller may have refreshed it while this one waited.
            cached = self._fresh()
            if cached is not None:
                return cached
            try:
                value = await self._fetch()
            except Exception as exc:  # noqa: BLE001 - never fail a caller
                logger.warning(
                    "conversation durability fetch failed: %s", type(exc).__name__
                )
                value = unknown(AGENT_UNREACHABLE)
            # Re-check the shape even from our own fetch, so nothing but a
            # whitelisted {state, reason} is ever cached or served.
            value = normalize({"conversation_durability": value})
            # The TTL starts when the fetch completes, not when it began.
            self._value = value
            self._expires_at = self._clock() + self._ttl_s
            return dict(value)

    def reset(self) -> None:
        """Forget the cached value (tests)."""
        self._value = None
        self._expires_at = 0.0


_probe = DurabilityProbe(fetch_from_agent)


async def current() -> dict:
    """The process-wide conversation durability. Never raises."""
    return await _probe.get()


def stream_event_frame(value: dict) -> bytes:
    """The AG-UI CUSTOM event carrying `value`, as one SSE frame."""
    event = {"type": "CUSTOM", "name": EVENT_NAME, "value": value}
    return f"data: {json.dumps(event)}\n\n".encode()


def is_event_stream(content_type: str | None) -> bool:
    return "text/event-stream" in (content_type or "").lower()


class StreamInjection:
    """One conversation_durability CUSTOM event in a forwarded AG-UI stream.

    Where it goes: right after the upstream's first event, when that event is
    RUN_STARTED, after the whole frame (blank line included), so before every
    other upstream event. @ag-ui/client (HttpAgent.runAgent -> verifyEvents)
    fails a run whose first event is anything but RUN_STARTED or RUN_ERROR, so
    it can't go first. When the first event is anything else (RUN_ERROR, a
    frame whose data isn't JSON), or the response isn't text/event-stream,
    nothing is added. At most one per request. Upstream bytes are never
    changed.

    The fetch starts with the stream (`guard`), so it runs while the upstream
    connects, and is cancelled when the stream ends or the client goes away.

    Usage in a proxy loop over complete frames (services/sse_frames.py):

        injection.accept_response(resp.headers.get("content-type"))
        ... for each frame that carries data, after forwarding it:
            injection.observe(sse_frames.parse_event(frame))
            extra = await injection.pending_frame()
            if extra: yield extra
    """

    def __init__(
        self,
        *,
        enabled: bool = True,
        fetch: Callable[[], Awaitable[dict]] | None = None,
    ) -> None:
        self._enabled = enabled
        self._fetch = fetch or current
        self._task: asyncio.Future | None = None
        self._first_seen = False
        self._due = False

    def start(self) -> None:
        if self._enabled and self._task is None:
            self._task = asyncio.ensure_future(self._fetch())

    def accept_response(self, content_type: str | None) -> None:
        """No event for anything but an SSE body (JSON, AG-UI protobuf)."""
        if not is_event_stream(content_type):
            self.close()

    def observe(self, event: object) -> None:
        """Feed each upstream event in order: the frame's parsed data, or None
        when its data isn't JSON. Frames without data aren't events."""
        if self._first_seen or not self._enabled:
            return
        self._first_seen = True
        if isinstance(event, dict) and event.get("type") == "RUN_STARTED":
            self._due = True
        else:
            self.close()

    async def pending_frame(self) -> bytes | None:
        """After forwarding an event: the frame to send now (once), else None."""
        if not self._due:
            return None
        self._due = False
        self._enabled = False
        if self._task is None:  # used without guard()
            self._task = asyncio.ensure_future(self._fetch())
        try:
            value = await self._task
        except Exception:  # noqa: BLE001 - current() never raises; belt and braces
            value = unknown(AGENT_UNREACHABLE)
        return stream_event_frame(value)

    def close(self) -> None:
        self._enabled = False
        self._due = False
        if self._task is not None and not self._task.done():
            self._task.cancel()

    async def guard(self, chunks):
        """Wrap the proxy's byte generator: start the fetch, always clean up."""
        self.start()
        try:
            async for chunk in chunks:
                yield chunk
        finally:
            self.close()
            await chunks.aclose()
