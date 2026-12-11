"""Whose trace a POST /feedback may rate.

The reviewer app's POST /api/chat/feedback relays a thumbs-up or -down only for
a trace id stored on one of the caller's own rows in public.conversations. This
module is the agent's own copy of that check, a second line: the agent app
gives CAN_USE to every workspace user (bundles/apps/resources/agent_app.yml),
so without it anyone could post straight to the agent's /feedback and attach a
HUMAN assessment to another reviewer's trace.

Who the feedback is for comes from services/thread_owner.requested_owner_email
(unchanged): the JSON body's user_email is believed only from the reviewer
app's service principal (REVIEWER_SP_CLIENT_ID), and a person calling directly
may only rate as themselves. The trace has to be stored on a row of that email
(compared case-insensitively, as the reviewer's check does). Anything else is
refused before anything is written: NOT_OWNED for an unknown trace and for
someone else's alike, LOOKUP_FAILED when the row couldn't be read in time.

The check reads Lakebase only, never MLflow, so the export lag that
trace_feedback.record_when_exported waits out doesn't touch it. It is one
read on idx_conversations_trace_id, in a worker thread so the streaming turns
on the event loop keep going, bounded by LOOKUP_TIMEOUT_S and by what's left of
the request's one deadline (trace_feedback.WAIT_S).
"""

from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass
from typing import Any, Callable, Mapping, Optional

from services.thread_owner import (
    EMAIL_MISMATCH,
    LOOKUP_FAILED,
    MISMATCH,
    NO_OWNER_EMAIL,
    NOT_OWNED,
    OWNED,
    UNTRUSTED_BODY,
    UNTRUSTED_CALLER,
    requested_owner_email,
    reviewer_sp_client_id,
)

logger = logging.getLogger(__name__)

# public.conversations.trace_id is VARCHAR(128) (reviewer_app migration
# 20260429_000023). A longer id, an empty one or a non-string could never be
# stored, so it is refused without a query.
MAX_TRACE_ID_LEN = 128
INVALID_TRACE_ID = "invalid_trace_id"

# The longest the owner lookup may take. It runs inside the feedback request's
# one deadline (trace_feedback.WAIT_S, 10 s) and leaves most of it to the write.
LOOKUP_TIMEOUT_S = 3.0

# What /feedback answers when the check refuses. Fixed text: the same 404 for
# an unknown trace and for someone else's, and no exception text on a 503.
NOT_FOUND_DETAIL = "trace not found"
LOOKUP_FAILED_DETAIL = "could not check the trace's owner"

# One indexed read (idx_conversations_trace_id). Emails compare
# case-insensitively, like the reviewer app's trace_owner_conversation and its
# "another owner" test, so a header casing change doesn't lock a reviewer out
# of their own thumbs.
_TRACE_OWNER_SQL = """
    SELECT conversation_id
    FROM public.conversations
    WHERE trace_id = %s AND lower(user_email) = lower(%s)
    LIMIT 1
"""


@dataclass(frozen=True)
class TraceOwner:
    """The check's answer: OWNED, or why not, and for whom."""

    status: str
    email: Optional[str] = None
    email_source: str = ""
    conversation_id: Optional[str] = None

    @property
    def owned(self) -> bool:
        return self.status == OWNED

    def metadata(self) -> dict[str, str]:
        """The assessment metadata an owned feedback is logged with.

        MLflow keeps assessment metadata as strings.
        """
        return {
            "trace_owner_check": self.status,
            "owner_email_source": self.email_source,
            "conversation_id": self.conversation_id or "",
        }


def storable_trace_id(trace_id: Any) -> bool:
    """Whether trace_id could be on a public.conversations row at all."""
    return isinstance(trace_id, str) and 0 < len(trace_id) <= MAX_TRACE_ID_LEN


def _conversation_of(get_db: Callable[[], Any], trace_id: str, email: str):
    rows = get_db().execute_query(_TRACE_OWNER_SQL, (trace_id, email))
    if not rows:
        return None
    row = rows[0]
    value = row.get("conversation_id") if isinstance(row, Mapping) else row[0]
    return None if value is None else str(value)


async def check(
    get_db: Callable[[], Any],
    headers: Mapping[str, str],
    body: Any,
    trace_id: Any,
    *,
    time_left_s: float,
) -> TraceOwner:
    """Whether the feedback's owner, as requested_owner_email reads it, owns trace_id.

    `time_left_s` is what's left of the request's deadline; the lookup gets the
    smaller of that and LOOKUP_TIMEOUT_S. `get_db` is called in the worker
    thread too, since it can open the pool.
    """
    email, source = requested_owner_email(headers, body, reviewer_sp_client_id())
    if not storable_trace_id(trace_id):
        return TraceOwner(INVALID_TRACE_ID, email, source)
    if not email:
        status = {MISMATCH: EMAIL_MISMATCH, UNTRUSTED_BODY: UNTRUSTED_CALLER}.get(
            source, NO_OWNER_EMAIL
        )
        return TraceOwner(status, None, source)
    bound = max(min(LOOKUP_TIMEOUT_S, time_left_s), 0.0)
    try:
        conversation_id = await asyncio.wait_for(
            asyncio.to_thread(_conversation_of, get_db, trace_id, email),
            timeout=bound,
        )
    except (asyncio.TimeoutError, TimeoutError):
        # The worker thread finishes on its own; its answer is dropped.
        logger.warning(
            "trace owner lookup for trace_id=%r got no answer within %.1f s",
            trace_id,
            bound,
        )
        return TraceOwner(LOOKUP_FAILED, email, source)
    except Exception:
        logger.exception("trace owner lookup failed for trace_id=%r", trace_id)
        return TraceOwner(LOOKUP_FAILED, email, source)
    if conversation_id is None:
        return TraceOwner(NOT_OWNED, email, source)
    return TraceOwner(OWNED, email, source, conversation_id)
