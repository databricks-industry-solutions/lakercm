"""Whose conversation a DELETE /threads/{thread_id} may remove.

The reviewer app's DELETE /conversations/{id} checks that the caller owns the
conversation before it asks this app to drop the thread's checkpointer state.
This module is the agent's own check, a second line: the agent deletes a thread
only for the email that owns its rows in public.conversations, and only when no
other user has rows there (the same "another owner" test the reviewer's
/copilotkit relay applies before a run).

Who may name the owner: only the reviewer app. Its service principal is the
one caller whose JSON body `user_email` is believed, and it is recognized by the
identity the Apps proxy forwards for it, which must equal REVIEWER_SP_CLIENT_ID
(set on the agent app from ${var.reviewer_sp_client_id} on every target, the
slot's own reviewer SP on pv1-3). Unset or PENDING trusts no body. A person
calling directly may delete only their own threads, and any other caller,
or one with no identity, is refused.

The agent's runtime role can already read public.conversations (reviewer_app
migrations 20260508_000026 and 20260528_000027/20260530_000028).
"""

from __future__ import annotations

import logging
import os
from typing import Any, Mapping, Optional, Tuple

logger = logging.getLogger(__name__)

OWNED = "owned"
NO_OWNER_EMAIL = "no_owner_email"
EMAIL_MISMATCH = "email_mismatch"
UNTRUSTED_CALLER = "untrusted_caller"
NOT_OWNED = "not_owned"
SHARED = "shared"
LOOKUP_FAILED = "lookup_failed"

# Where requested_owner_email found the owner, or why it found none.
FROM_REVIEWER_APP = "reviewer_app"
FROM_HEADER = "header"
MISMATCH = "mismatch"
UNTRUSTED_BODY = "untrusted_body"
MISSING = "missing"

_IDENTITY_HEADERS = (
    "x-forwarded-email",
    "x-forwarded-preferred-username",
    "x-forwarded-user",
)

_OWNED_SQL = """
    SELECT 1
    FROM public.conversations
    WHERE conversation_id = %s AND user_email = %s
    LIMIT 1
"""

# Same predicate as reviewer_app LakeRCMDatabase.conversation_has_other_owner:
# emails compare case-insensitively, so one reviewer whose header casing changed
# is not "another owner".
_OTHER_OWNER_SQL = """
    SELECT 1
    FROM public.conversations
    WHERE conversation_id = %s AND lower(user_email) <> lower(%s)
    LIMIT 1
"""


def _email(value: Any) -> Optional[str]:
    return value if isinstance(value, str) and "@" in value else None


def reviewer_sp_client_id() -> Optional[str]:
    """The reviewer app's SP client id, or None when it isn't configured.

    PENDING is the deploy's placeholder before the apps exist
    (docs/deploy-with-github-actions.md), so it counts as unset.
    """
    value = (os.environ.get("REVIEWER_SP_CLIENT_ID") or "").strip()
    return None if not value or value.upper() == "PENDING" else value


def caller_is_reviewer_app(
    headers: Mapping[str, str], reviewer_sp: Optional[str]
) -> bool:
    """Whether the Apps proxy forwarded the reviewer app's SP as the caller.

    App-to-app calls carry the calling app's SP client id where a person's
    email would be (agent_app/main.py's /feedback and run() notes). Every
    identity header is compared, so it doesn't matter which of them carries it.
    """
    if not reviewer_sp:
        return False
    want = reviewer_sp.lower()
    return any(
        (headers.get(name) or "").strip().lower() == want for name in _IDENTITY_HEADERS
    )


def requested_owner_email(
    headers: Mapping[str, str], body: Any, reviewer_sp: Optional[str] = None
) -> Tuple[Optional[str], str]:
    """(owner email, where it came from) for a delete request.

    Databricks Apps app-to-app calls overwrite x-forwarded-email with the
    calling app's service principal id, so the reviewer app names the owner in
    the JSON body, as its feedback and AG-UI proxies do. That body is believed
    only when the caller is the reviewer app's SP (reviewer_sp). A caller whose
    forwarded identity is a person (an email) may only name that person: a body
    email that differs from it gives (None, MISMATCH). Any other caller's body
    gives (None, UNTRUSTED_BODY), and no identity at all (None, MISSING).
    """
    body_email = _email(body.get("user_email")) if isinstance(body, dict) else None
    if caller_is_reviewer_app(headers, reviewer_sp):
        return (body_email, FROM_REVIEWER_APP) if body_email else (None, MISSING)
    person = forwarded_person_email(headers)
    if person:
        if body_email and body_email.lower() != person.lower():
            return None, MISMATCH
        return person, FROM_HEADER
    return (None, UNTRUSTED_BODY) if body_email else (None, MISSING)


def forwarded_person_email(headers: Mapping[str, str]) -> Optional[str]:
    """The email the Apps proxy forwarded for a person, or None (an app's SP id,
    or no identity header at all)."""
    return _email(
        next((headers.get(n) for n in _IDENTITY_HEADERS if headers.get(n)), "")
    )


def chat_user_email(
    body_email: Any, caller_is_reviewer: bool, forwarded_email: Optional[str]
) -> Tuple[Optional[str], str]:
    """(email, where it came from) that a chat turn runs as.

    The same rule as requested_owner_email: the reviewer app relays for the
    signed-in reviewer and the Apps proxy forwards its SP id, so only that caller
    may name the user in the body. Anyone else runs as the person the proxy
    forwarded, and a body email naming someone else is ignored, never believed.
    Memories, the review notepad and audit rows are all keyed on this email.
    """
    body = _email(body_email)
    if caller_is_reviewer:
        return (body, FROM_REVIEWER_APP) if body else (None, MISSING)
    if forwarded_email:
        if body and body.lower() != forwarded_email.lower():
            return forwarded_email, MISMATCH
        return forwarded_email, FROM_HEADER
    return None, UNTRUSTED_BODY if body else MISSING


def thread_has_other_owner(
    get_db, thread_id: str, user_email: Optional[str]
) -> Optional[bool]:
    """Whether public.conversations holds rows for thread_id that belong to
    someone other than user_email (any rows at all when there's no email). None
    when the lookup failed, which callers treat as a refusal.

    The reviewer app applies this test before it relays a run. A caller that
    reaches this app directly gets it here, so naming another user's
    conversation id can't read or extend that conversation. get_db is called
    here, so a database that can't be reached is a failed lookup too.
    """
    try:
        rows = get_db().execute_query(_OTHER_OWNER_SQL, (thread_id, user_email or ""))
        return bool(rows)
    except Exception:
        logger.exception("thread owner lookup failed for thread_id=%s", thread_id)
        return None


def thread_owner_status(
    db, thread_id: str, user_email: Optional[str], email_source: str = ""
) -> str:
    """OWNED when user_email owns thread_id's rows and nobody else has any.

    Any other answer means the delete is refused. LOOKUP_FAILED means the owner
    couldn't be read; the caller fails closed (nothing is deleted).
    """
    if not user_email:
        return {
            MISMATCH: EMAIL_MISMATCH,
            UNTRUSTED_BODY: UNTRUSTED_CALLER,
        }.get(email_source, NO_OWNER_EMAIL)
    try:
        if not db.execute_query(_OWNED_SQL, (thread_id, user_email)):
            return NOT_OWNED
        if db.execute_query(_OTHER_OWNER_SQL, (thread_id, user_email)):
            return SHARED
    except Exception:
        logger.exception("thread owner lookup failed for thread_id=%s", thread_id)
        return LOOKUP_FAILED
    return OWNED
