"""
LakeRCM Chat Route — SSE streaming endpoint proxying to the agent app.

Chat streams from the standalone agent app. Conversations are stored
in Lakebase (PostgreSQL). All conversations are scoped to the authenticated user.
"""

import asyncio
import json
import logging
import time

import httpx
from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import JSONResponse, StreamingResponse

from config import settings
from services import conversation_durability, offload, sse_frames
from services.agent_client import (
    app_auth_header,
    delete_thread as agent_delete_thread,
    get_feedback_for_traces,
)
from dependencies import get_lakercm_db, get_current_user_email
from services.lakehouse_db import (
    BoundedTransaction,
    CommitUnanswered,
    LakeRCMDatabase,
    SaveAbandoned,
    SaveGate,
)

router = APIRouter()

logger = logging.getLogger(__name__)

# What /api/chat/feedback returns when the relay to the agent fails or the
# agent answers with an error. Fixed text: the exception, or the agent's error
# detail, goes to the server log only.
FEEDBACK_RELAY_ERROR = "Feedback could not be recorded. See the app logs."

# The `message` of the /api/copilotkit relay's AG-UI RUN_ERROR frame, sent when
# the agent, or the Apps proxy in front of it, answers a run with a status of
# 300 or more. Fixed text: the upstream body goes to the server log
# only. The frame's `code` (agent_http_<status>) says which status it was.
AGENT_RELAY_ERROR_DETAIL = "The assistant could not be reached. See the app logs."

# The relay's RUN_ERROR `message` when the agent's stream fails on the network
# after the reviewer's 200 is already out: a read or write timeout, or a
# stream cut mid-turn. Fixed text, like the one above. When the agent was never
# reached at all, the frame uses AGENT_RELAY_ERROR_DETAIL instead.
AGENT_STREAM_STOPPED_DETAIL = (
    "The assistant stopped before finishing. See the app logs."
)

# The `code` of that frame, and its `message`, by what went wrong.
AGENT_UNREACHABLE = "agent_unreachable"
AGENT_TIMEOUT = "agent_timeout"
AGENT_STREAM_CUT = "agent_stream_cut"
TRANSPORT_ERROR_MESSAGES = {
    AGENT_UNREACHABLE: AGENT_RELAY_ERROR_DETAIL,
    AGENT_TIMEOUT: AGENT_STREAM_STOPPED_DETAIL,
    AGENT_STREAM_CUT: AGENT_STREAM_STOPPED_DETAIL,
}

# /api/chat/feedback's refusals. The same 404 for an unknown trace and
# for someone else's, whether this app or the agent refused it; a 503, with
# Retry-After, when the owner couldn't be checked or the agent asks for a
# resend. Fixed text: no exception or agent detail reaches the client.
FEEDBACK_TRACE_NOT_FOUND = "trace not found"
FEEDBACK_RETRY_LATER = (
    "Feedback could not be recorded right now. Send it again in a few seconds."
)
FEEDBACK_RETRY_AFTER_S = 5
# The longest the feedback owner lookup may take before it's a 503.
FEEDBACK_OWNER_LOOKUP_TIMEOUT_S = 5.0
# The longest a turn's assistant rows may take to save. They're saved before
# RUN_FINISHED goes to the client, so this also bounds how long a slow
# database can hold that frame back. Past it the save is rolled back and the
# turn goes on unsaved.
TURN_PERSIST_TIMEOUT_S = 10.0
# How much longer the relay waits for a COMMIT the save had already sent when
# TURN_PERSIST_TIMEOUT_S passed. Its answer says whether the rows landed. The
# worker's own client deadlines end there too.
TURN_COMMIT_GRACE_S = 2.0


def turn_save_worst_case_s() -> float:
    """The longest a turn save's worker thread can run, from the save's start
    15 s with the defaults.

    After checkout, every wait for the database has a client deadline, the
    latest being TURN_PERSIST_TIMEOUT_S + TURN_COMMIT_GRACE_S
    (SaveGate.hard_deadline). Checkout itself waits for the time left, and
    the pool may run one pre-ping that started before the deadline, of up to
    db_pool_check_timeout_seconds (_ping's own client deadline). Past the
    deadline no statement runs. Not counted: a due credential refresh in
    LakeRCMDatabase._get_connection (every 45 min), an SDK HTTP call before
    checkout, which no gate bounds and which can't commit anything.
    """
    return TURN_PERSIST_TIMEOUT_S + max(
        settings.db_pool_check_timeout_seconds, TURN_COMMIT_GRACE_S
    )


# public.conversations.trace_id is VARCHAR(128) (migration 20260429_000023).
_MAX_TRACE_ID_LEN = 128


def _storable_trace_id(value: object) -> bool:
    """Whether value could be a public.conversations.trace_id at all."""
    return isinstance(value, str) and 0 < len(value) <= _MAX_TRACE_ID_LEN


# -- CopilotKit / AG-UI proxy --
#
# The frontend talks to /api/copilotkit; we forward to the agent app's
# /copilotkit endpoint (mounted via ag_ui_langgraph).
#
# Beyond raw byte forwarding, the proxy *observes* the AG-UI event stream
# in flight to maintain parity with the legacy /api/chat/stream:
#
#   - User message → inserted into public.conversations BEFORE streaming
#     so the row exists even if the agent crashes mid-turn.
#   - TEXT_MESSAGE_CONTENT events → text accumulated per assistantId so
#     a future multi-message turn produces one DB row per messageId,
#     not one giant concat.
#   - TOOL_CALL_START / TOOL_CALL_RESULT → captured per messageId as a
#     JSON list. The legacy chat_stream never persisted these; the new
#     proxy fixes that gap. TOOL_CALL_ARGS, read up to TOOL_CALL_END, is each
#     call's `input`.
#   - RAW events with event.event == "on_custom_event" and
#     event.name == "trace_marker" → trace_id captured for the assistant
#     rows (binding the thumbs-up/down UI to the right MLflow trace).
#     The event is emitted by post_model_hook via dispatch_custom_event;
#     ag_ui_langgraph wraps it as a RAW event in the wire stream.
#   - STATE_SNAPSHOT → last_trace_id kept as the turn's fallback trace id when
#     no trace_marker came, unless an earlier row already has it.
#   - RUN_FINISHED → flush per-messageId rows to public.conversations in
#     one bounded transaction, in a worker thread so the sync psycopg calls
#     don't block the event loop, BEFORE the RUN_FINISHED frame is forwarded
#     within TURN_PERSIST_TIMEOUT_S. Past the bound it rolls back
#     .
#
# Bytes are forwarded to the client verbatim, one complete SSE frame at a
# time (services/sse_frames.py) — the parser is a pure side observer. The one
# addition is a conversation_durability CUSTOM event right after the
# upstream's RUN_STARTED. DB failures are logged and swallowed, never abort
# the stream. Only /api/copilotkit itself is relayed: any sub-path is a 404
# so a new AG-UI sub-route needs adding to the allowlist.


def _looks_like_trace_marker(event: dict) -> bool:
    """Recognize the post_model_hook `trace_marker` custom event wrapped
    as ag_ui_langgraph RAW.

    Wire shape (verified empirically against ag-ui-langgraph 0.0.35):

        {
          "type": "RAW",
          "event": {
            "event": "on_custom_event",
            "name": "trace_marker",
            "data": {"trace_id": "trace:/..."}
          }
        }

    The outer field name is `event` (NOT `rawEvent` / `raw_event` — those
    keys appear elsewhere in the ag-ui SDK and confused an earlier draft).
    """
    if event.get("type") != "RAW":
        return False
    raw = event.get("event") or {}
    if raw.get("event") != "on_custom_event":
        return False
    return raw.get("name") == "trace_marker"


def _extract_trace_marker_value(event: dict) -> str | None:
    raw = event.get("event") or {}
    data = raw.get("data") or {}
    if isinstance(data, dict):
        return data.get("trace_id")
    return None


# A tool call's arguments arrive as TOOL_CALL_ARGS deltas between its START and
# END. Bounded so one oversized call can't bloat its conversation row.
_TOOL_INPUT_MAX_CHARS = 2000


def _tool_input(raw: str) -> dict:
    """A tool call's arguments as its card shows them: the parsed object, or
    the text under one key when it isn't a JSON object or runs too long."""
    if not raw:
        return {}
    if len(raw) > _TOOL_INPUT_MAX_CHARS:
        return {"_truncated": raw[:_TOOL_INPUT_MAX_CHARS]}
    try:
        parsed = json.loads(raw)
    except ValueError:
        return {"_raw": raw}
    return parsed if isinstance(parsed, dict) else {"_value": parsed}


class _TurnRecorder:
    """What one AG-UI turn persists, built by side-observing its events.

    messageId-keyed so a multi-message turn produces one DB row per assistant
    message, matching what the user sees rendered, not a concat. Every
    tool call used to be stored with `"input": {}`: TOOL_CALL_ARGS was never
    read, so a reloaded conversation could not say what the agent asked for.
    """

    def __init__(self) -> None:
        self.text_by_msg: dict[str, str] = {}
        self.tools_by_msg: dict[str, list[dict]] = {}
        # Maps toolCallId → messageId so TOOL_CALL_RESULT can be merged
        # back into the right assistant message's tool list.
        self.tool_msg_for_call: dict[str, str] = {}
        # Each call's argument text, accumulated until its TOOL_CALL_END.
        self.args_for_call: dict[str, str] = {}
        # Preserve order so we insert rows chronologically.
        self.message_order: list[str] = []
        # This turn's trace id, from the RAW trace_marker.
        self.trace_id: str | None = None
        # STATE_SNAPSHOT's last_trace_id, the UI's fallback when no marker came
        # (chatApi.js). Stored only when the turn had no marker, and only when
        # no earlier row of the conversation has it (_resolved_trace_id).
        self.snapshot_trace_id: str | None = None

    def _open_message(self, mid: str) -> None:
        self.text_by_msg[mid] = ""
        # Adopt any pre-message tools: AG-UI emits TOOL_CALL_* BEFORE the
        # assistant text in a ReAct turn, so anything buffered under
        # "__pre__" belongs to this incoming message.
        adopted = self.tools_by_msg.pop("__pre__", [])
        self.tools_by_msg.setdefault(mid, []).extend(adopted)
        # Re-key any tool_msg_for_call entries that pointed at the sentinel.
        for k, v in list(self.tool_msg_for_call.items()):
            if v == "__pre__":
                self.tool_msg_for_call[k] = mid
        self.message_order.append(mid)

    def _tool(self, tc_id: str) -> dict | None:
        mid = self.tool_msg_for_call.get(tc_id)
        for tc in self.tools_by_msg.get(mid, []) if mid else []:
            if tc.get("run_id") == tc_id:
                return tc
        return None

    def observe(self, event: dict) -> bool:
        """Record one event. True at RUN_FINISHED: the turn is ready to persist."""
        et = event.get("type")
        tc_id = event.get("toolCallId") or event.get("tool_call_id")

        if et == "TEXT_MESSAGE_START":
            mid = event.get("messageId") or event.get("message_id")
            if mid and mid not in self.text_by_msg:
                self._open_message(mid)

        elif et == "TEXT_MESSAGE_CONTENT":
            mid = event.get("messageId") or event.get("message_id")
            if mid is None:
                return False
            if mid not in self.text_by_msg:
                self._open_message(mid)
            self.text_by_msg[mid] += event.get("delta") or ""

        elif et == "TOOL_CALL_START":
            # ReAct ordering puts TOOL_CALL_START *before* the assistant
            # TEXT_MESSAGE_START that explains the tool result — so when no
            # message exists yet, we park tools under "__pre__" and adopt them
            # at the next TEXT_MESSAGE_START (see _open_message).
            attach_to = self.message_order[-1] if self.message_order else "__pre__"
            self.tools_by_msg.setdefault(attach_to, [])
            if tc_id:
                self.tool_msg_for_call[tc_id] = attach_to
            self.tools_by_msg[attach_to].append(
                {
                    "tool": event.get("toolCallName")
                    or event.get("tool_call_name")
                    or "tool",
                    "input": {},
                    "status": "running",
                    "run_id": tc_id,
                }
            )

        elif et == "TOOL_CALL_ARGS":
            if tc_id:
                self.args_for_call[tc_id] = self.args_for_call.get(tc_id, "") + (
                    event.get("delta") or ""
                )

        elif et == "TOOL_CALL_END":
            tc = self._tool(tc_id) if tc_id else None
            if tc is not None:
                tc["input"] = _tool_input(self.args_for_call.pop(tc_id, ""))

        elif et == "TOOL_CALL_RESULT":
            tc = self._tool(tc_id) if tc_id else None
            if tc is None:
                return False
            out = event.get("content") or event.get("result") or ""
            if not isinstance(out, str):
                out = json.dumps(out, default=str)
            tc["status"] = "completed"
            tc["output_preview"] = out[:500]

        elif _looks_like_trace_marker(event):
            tid = _extract_trace_marker_value(event)
            if tid:
                self.trace_id = tid

        elif et == "STATE_SNAPSHOT":
            snapshot = event.get("snapshot")
            tid = snapshot.get("last_trace_id") if isinstance(snapshot, dict) else None
            if _storable_trace_id(tid):
                self.snapshot_trace_id = tid

        elif et == "RUN_FINISHED":
            # Defensive: if the agent ran tools without ever emitting an
            # assistant text message, fold the "__pre__" tools into a
            # synthetic assistant row so they don't get silently dropped.
            pre_tools = self.tools_by_msg.pop("__pre__", [])
            if pre_tools and not self.message_order:
                synth_mid = "__synth_tools_only__"
                self.text_by_msg[synth_mid] = ""
                self.tools_by_msg[synth_mid] = pre_tools
                self.message_order.append(synth_mid)
            return True

        return False


# The forwardedProps keys the stock UI sends: agent_tier from streamChatAGUI
# (frontend/src/api/chatApi.js:279-280), document_id and agent_tier from
# streamReviewerAgent (chatApi.js:488-491). The relay forwards these, plus the
# authenticated user_email, and nothing else. The agent trusts this body:
# agent_app/main.py takes forwardedProps.user_email as the reviewer its memory
# and document-notes tools act for, and ag_ui_langgraph merges forwardedProps
# into the graph's input and reads node_name, command.resume and
# stream_subgraphs from it.
_RELAYED_PROPS = ("document_id", "agent_tier")
# public.conversations.conversation_id is VARCHAR(64). A longer id could never
# be recorded, so the ownership check would never find an owner for it.
_MAX_THREAD_ID_LEN = 64
# The one `rest` the relay forwards (see copilotkit_proxy).
_RELAYED_PATH = ""
# The request headers the relay copies to the agent. Nothing else goes:
# not the browser's Cookie, not the Apps proxy's X-Forwarded-Access-Token (the
# reviewer's own on-behalf-of token), not the other X-Forwarded-* identity
# headers. The agent needs none of them. The relay signs in as the app's service
# principal (the SDK's Authorization), and the reviewer travels as
# X-Forwarded-Email and forwardedProps.user_email, both set by the server.
# Content-Type lets FastAPI parse the agent's RunAgentInput body. Accept is the
# only header ag_ui_langgraph reads (endpoint.py: EventEncoder(accept=...)
# picks SSE or protobuf). agent_app's middleware reads only the X-Forwarded-*
# identity headers (agent_app/main.py _capture_forwarded_user).
_RELAYED_HEADERS = ("content-type", "accept")


def _upstream_headers(request: Request, auth: dict, user_email: str) -> dict:
    """The headers the relay sends the agent: the allowlisted request headers,
    then the SDK's auth headers, then the server's X-Forwarded-Email."""
    headers = {}
    for name in _RELAYED_HEADERS:
        value = request.headers.get(name)
        if value is not None:
            headers[name] = value
    headers.update(auth)
    # Forward identity so the agent app tags trace + assessments with the
    # reviewer's email rather than the agent SP that signs the bearer.
    headers["X-Forwarded-Email"] = user_email
    return headers


def _run_error_frame(message: str, code: str) -> bytes:
    """One AG-UI RUN_ERROR event from the relay itself, so @ag-ui/client shows
    `message` in the chat's error bubble.

    The shape follows @ag-ui/client 1.0.4's rules, which
    frontend/src/api/chatApi.test.jsx and chatApi.transport.test.jsx pin:
      - `data:` only. The client reads no `event:` line.
      - String values only. A non-string `code` fails the client's schema
        check, and the bubble then shows the validation error instead.
      - No other keys. The client strips unknown keys and logs a
        console.warn for each one. The old `status` and `detail` had no reader.
      - Nothing may follow it. After RUN_ERROR, the client rejects every
        event except a new RUN_STARTED, and that error replaces this text.
    """
    data = {"type": "RUN_ERROR", "message": message, "code": code}
    return f"data: {json.dumps(data)}\n\n".encode()


def _relay_error_frame(status: int) -> bytes:
    """The relay's frame for an upstream status of 300 or more.
    `message` is always AGENT_RELAY_ERROR_DETAIL."""
    return _run_error_frame(AGENT_RELAY_ERROR_DETAIL, f"agent_http_{status}")


# The AG-UI events after which a run is over: nothing may be added to it.
_RUN_ENDING_EVENTS = frozenset({"RUN_FINISHED", "RUN_ERROR"})


def _transport_error_code(exc: httpx.TransportError, responded: bool) -> str:
    """The relay's RUN_ERROR code for an httpx transport error.

    agent_unreachable: no upstream response (a connect error, a connect or
    pool timeout, or any other failure before the response headers).
    agent_timeout: a read or write timeout once the request is under way.
    agent_stream_cut: any other transport error once the response has started.
    """
    if isinstance(exc, (httpx.ConnectError, httpx.ConnectTimeout, httpx.PoolTimeout)):
        return AGENT_UNREACHABLE
    if isinstance(exc, (httpx.ReadTimeout, httpx.WriteTimeout)):
        return AGENT_TIMEOUT
    if not responded:
        return AGENT_UNREACHABLE
    return AGENT_STREAM_CUT


def _parse_run_body(body: bytes) -> dict:
    """The AG-UI run input, or 400. A body the relay can't rewrite is never
    forwarded, so every run the agent gets carries the server's identity."""
    try:
        parsed = json.loads(body)
    except (ValueError, TypeError):
        parsed = None
    if not isinstance(parsed, dict):
        raise HTTPException(status_code=400, detail="expected an AG-UI run input")
    return parsed


def _rewrite_run_input(parsed: dict, user_email: str) -> str:
    """Rewrite an AG-UI run input in place for the agent and return its threadId.

    The agent gets exactly one threadId (the one the ownership check reads), an
    empty state (what the UI sends: chatApi.js sets agent.state = {}), and one
    forwardedProps holding only _RELAYED_PROPS plus the authenticated email. A
    snake_case thread_id or forwarded_props copy is dropped, so no second copy
    can disagree with the checked one.
    """
    camel_id, snake_id = parsed.pop("threadId", None), parsed.pop("thread_id", None)
    thread_id = camel_id or snake_id
    if (
        not isinstance(thread_id, str)
        or not thread_id
        or len(thread_id) > _MAX_THREAD_ID_LEN
    ):
        raise HTTPException(
            status_code=400,
            detail=f"threadId must be a string of 1 to {_MAX_THREAD_ID_LEN} characters",
        )
    parsed["threadId"] = thread_id

    camel_fp = parsed.pop("forwardedProps", None)
    snake_fp = parsed.pop("forwarded_props", None)
    client_props = camel_fp if isinstance(camel_fp, dict) else snake_fp
    props: dict = {}
    if isinstance(client_props, dict):
        for key in _RELAYED_PROPS:
            value = client_props.get(key)
            if isinstance(value, str) and value:
                props[key] = value
    props["user_email"] = user_email
    parsed["forwardedProps"] = props
    parsed["state"] = {}
    return thread_id


# No `routing_marker` helper here on purpose. This proxy forwards every SSE frame
# VERBATIM (see the stream loop below) and only side-observes for persistence, so
# the browser receives the RAW routing_marker event directly and reads it with the
# AG-UI client's onRawEvent subscriber. The trace marker is parsed here only
# because its id has to be PERSISTED onto the conversation rows; the tier badge is
# per-turn UI state with nothing to store, so adding a second parser would be
# unused code pretending to be a transport.


@router.api_route(
    "/copilotkit{rest:path}",
    methods=["GET", "POST", "OPTIONS"],
)
async def copilotkit_proxy(
    rest: str,
    request: Request,
    db: LakeRCMDatabase = Depends(get_lakercm_db),
):
    # Only the path the UI uses. Both HttpAgents post to /api/copilotkit itself
    # (chatApi.js:28, :315) and never to a sub-path. Any other suffix is joined
    # onto the agent's URL below, so /copilotkit/%2e%2e/responses would reach
    # the agent's /responses, which takes user_context.user_email from the body.
    if rest != _RELAYED_PATH:
        raise HTTPException(status_code=404, detail="Not Found")

    agent_url = settings.agent_app_url
    if not agent_url:
        raise HTTPException(
            status_code=503,
            detail="agent_app_url not configured",
        )

    user_email = get_current_user_email(request)

    # The app's own auth header (its service principal, from the boot client:
    # services/agent_client.app_auth_header), read off the event loop.
    # Only _RELAYED_HEADERS from the request, so AG-UI sees the Content-Type and
    # Accept the client sent and no credential of the reviewer's.
    headers = _upstream_headers(
        request, await offload.run_sdk(app_auth_header), user_email
    )

    upstream = f"{agent_url}/copilotkit{rest}"
    body = await request.body()

    # Whether the agent is saving conversations durably: fetched while the
    # upstream connects, and sent once, right after the upstream's RUN_STARTED
    # (services/conversation_durability.StreamInjection). AG-UI runs are POSTs.
    durability = conversation_durability.StreamInjection(
        enabled=request.method == "POST"
    )

    # Pull persistence metadata out of the AG-UI run-input body, and rewrite
    # it before forwarding upstream (_rewrite_run_input): the authenticated
    # user_email in forwardedProps, the stock UI's other keys only, state {}.
    #
    # Why body-injection vs headers: Databricks Apps app-to-app calls
    # *replace* `x-forwarded-email` with the calling app's SP UUID, so
    # the agent-app can't read the original user from headers — it
    # sees the reviewer-app SP. The legacy /responses path solves this
    # by passing user_context.user_email in the JSON body; the AG-UI
    # path uses the same idiom via `forwardedProps.user_email`. Because the
    # agent trusts it, the relay always overwrites it: a client-sent value
    # never survives.
    thread_id: str | None = None
    user_msg_content: str = ""
    document_id: str | None = None
    forwarded_body = body
    if request.method == "POST":
        parsed = _parse_run_body(body)
        thread_id = _rewrite_run_input(parsed, user_email)
        msgs = parsed.get("messages") or []
        if isinstance(msgs, list):
            for msg in reversed(msgs):
                if isinstance(msg, dict) and msg.get("role") == "user":
                    user_msg_content = msg.get("content") or ""
                    break
        # The in-document assistant sends the open document id; it scopes the
        # agent's reviewer-action tools and links the persisted row.
        document_id = parsed["forwardedProps"].get("document_id")
        forwarded_body = json.dumps(parsed).encode()

    # Thread ownership. The agent loads whatever threadId it is given, so
    # a known id of another reviewer's conversation would return their history.
    # Refuse one that already has rows under a different email, before anything
    # is inserted or forwarded. Fail closed: if the owner can't be read, nothing
    # is forwarded either.
    if thread_id is not None:
        import logging as _logging

        try:
            foreign = await asyncio.to_thread(
                db.conversation_has_other_owner, thread_id, user_email
            )
        except Exception as lookup_err:
            _logging.getLogger(__name__).warning(
                "conversation owner lookup failed, run refused: %s", lookup_err
            )
            raise HTTPException(
                status_code=503, detail="could not check the conversation's owner"
            )
        if foreign:
            _logging.getLogger(__name__).warning(
                "refused a /copilotkit run by %s on thread %s: it has rows under "
                "another user",
                user_email,
                thread_id,
            )
            raise HTTPException(
                status_code=403, detail="this conversation belongs to another user"
            )

    # Persist the user message before we start streaming so its row exists
    # even if the agent crashes mid-turn. asyncio.to_thread keeps the sync
    # psycopg call off the event loop.
    if thread_id and user_msg_content:
        title = (
            user_msg_content[:50] + "..."
            if len(user_msg_content) > 50
            else user_msg_content
        )
        try:
            await asyncio.to_thread(
                db.insert_conversation_message,
                conversation_id=thread_id,
                user_email=user_email,
                document_id=document_id,
                title=title,
                role="user",
                content=user_msg_content,
            )
        except Exception as persist_err:
            import logging as _logging

            _logging.getLogger(__name__).warning(
                "user message persist failed (continuing): %s", persist_err
            )

    async def stream_upstream():
        # Per-request record of what this turn persists (see _TurnRecorder).
        turn = _TurnRecorder()
        # What has gone to the browser, for the ending of a transport error
        # the upstream events forwarded, whether one of them ended the
        # run, and whether a non-SSE body has started to pass through.
        events_sent = 0
        run_ended = False
        passthrough_started = False
        responded = False

        async def record(event: object) -> None:
            """Side-observe one upstream event; persist the turn at its end."""
            if isinstance(event, dict) and turn.observe(event) and thread_id:
                await _persist_turn(
                    db=db,
                    user_email=user_email,
                    conversation_id=thread_id,
                    turn=turn,
                )

        async def forward(raw: bytes):
            """One complete upstream SSE frame: its exact bytes, then anything
            this proxy adds after it.

            RUN_FINISHED is read first: the turn's rows are saved before its
            bytes go out, so a client that has seen RUN_FINISHED and sends
            a thumbs-up at once finds the row the feedback owner check reads.
            The bytes and their order are the same either way."""
            nonlocal events_sent, run_ended
            event = sse_frames.parse_event(raw)
            finished = isinstance(event, dict) and event.get("type") == "RUN_FINISHED"
            if finished:
                await record(event)
            if event is not sse_frames.NO_EVENT:
                events_sent += 1
                if isinstance(event, dict) and event.get("type") in _RUN_ENDING_EVENTS:
                    run_ended = True
            yield raw
            if event is sse_frames.NO_EVENT:
                return  # a comment or a frame without data: not an event
            # Right after the upstream's first event, when it is RUN_STARTED,
            # once: the conversation_durability CUSTOM event.
            durability.observe(event)
            extra = await durability.pending_frame()
            if extra:
                yield extra
            if not finished:
                await record(event)

        # The read timeout is per read, and while the model reasons the agent
        # sends nothing, so it has to outwait the agent's own tier-high model
        # call (config.agent_stream_read_timeout_s).
        #
        # The browser has the 200 before any of this runs (StreamingResponse
        # sends its headers first), so a transport error can't become a status.
        # Uncaught, it made uvicorn drop the connection mid-body, and the chat
        # bubble showed the browser's own "network error". It now
        # ends the stream with one RUN_ERROR, unless the run already ended.
        tail = b""  # the upstream's unterminated last bytes, sent after cleanup
        try:
            async with httpx.AsyncClient(
                timeout=httpx.Timeout(
                    settings.agent_stream_read_timeout_s, connect=10.0
                )
            ) as client:
                async with client.stream(
                    request.method,
                    upstream,
                    headers=headers,
                    params=dict(request.query_params),
                    content=forwarded_body,
                ) as resp:
                    responded = True
                    if resp.status_code >= 300:
                        # A 3xx too: httpx follows no redirect here, and a
                        # redirect page is no AG-UI stream. The body (the
                        # agent's error, an Apps proxy page) is logged, never
                        # sent. The frame is the stream's last: nothing
                        # may follow a RUN_ERROR.
                        # Reading the body for the log is best effort: if the
                        # read fails, the status is still known, so the frame
                        # stays agent_http_<status> and the log says so.
                        try:
                            upstream_text = repr(
                                (await resp.aread()).decode(errors="replace")[:300]
                            )
                        except httpx.TransportError as body_exc:
                            upstream_text = f"(body unread: {type(body_exc).__name__})"
                        logger.warning(
                            "agent relay: upstream returned %s: %s",
                            resp.status_code,
                            upstream_text,
                        )
                        # Ended: a transport error while closing adds nothing.
                        run_ended = True
                        yield _relay_error_frame(resp.status_code)
                        return
                    content_type = resp.headers.get("content-type")
                    durability.accept_response(content_type)
                    if not conversation_durability.is_event_stream(content_type):
                        # Not SSE (a JSON sub-route, or AG-UI's protobuf
                        # encoding): pass it through untouched.
                        async for chunk in resp.aiter_bytes():
                            passthrough_started = True
                            yield chunk
                        return

                    # Forward the stream one complete SSE frame at a time, byte
                    # for byte (the agent's own line endings included), reading
                    # each frame on the side. A browser dispatches an event only
                    # at its frame's end, so holding a frame until then delays
                    # nothing.
                    frames = sse_frames.FrameSplitter()
                    async for chunk in resp.aiter_bytes():
                        for raw in frames.feed(chunk):
                            async for out in forward(raw):
                                yield out
                    done, rest = frames.close()
                    for raw in done:
                        async for out in forward(raw):
                            yield out
                    if rest:
                        # Bytes after the last blank line: an event the browser
                        # never dispatches. Still read for persistence, as the
                        # line-based reader used to, before they are forwarded
                        # as they are (a line reader can still act on them).
                        # Forwarded only once the client has closed cleanly: a
                        # transport error in that cleanup would otherwise put
                        # its RUN_ERROR on the end of these unterminated bytes.
                        await record(sse_frames.parse_event(rest))
                        tail = rest
        except httpx.TransportError as exc:
            # Only frames the splitter already handed back went out: the bytes
            # after them (an unfinished frame, or a held `tail`) are dropped,
            # never half-sent. The class name and code are logged; the
            # exception's text (a URL, a host) is not.
            code = _transport_error_code(exc, responded)
            if run_ended or passthrough_started:
                # The run already ended (its RUN_FINISHED or a RUN_ERROR went
                # out), or a non-SSE body is part sent: an event can't be added.
                logger.warning(
                    "agent relay: %s from the agent (%s) after %d event(s); "
                    "nothing added: %s",
                    type(exc).__name__,
                    code,
                    events_sent,
                    (
                        "the run had already ended"
                        if run_ended
                        else "a non-SSE body was part sent"
                    ),
                )
                return
            logger.warning(
                "agent relay: %s from the agent (%s) after %d event(s); "
                "RUN_ERROR sent",
                type(exc).__name__,
                code,
                events_sent,
            )
            yield _run_error_frame(TRANSPORT_ERROR_MESSAGES[code], code)
            return
        if tail:
            yield tail

    # AG-UI uses Server-Sent Events; same no-buffer headers as legacy.
    return StreamingResponse(
        durability.guard(stream_upstream()),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


def _has_rows_to_save(turn: _TurnRecorder) -> bool:
    return any(
        turn.text_by_msg.get(mid) or turn.tools_by_msg.get(mid)
        for mid in turn.message_order
    )


def _resolved_trace_id(
    tx: BoundedTransaction, conversation_id: str, turn: _TurnRecorder
) -> str | None:
    """The trace id a turn's rows carry: the marker's, else the snapshot's if fresh.

    The UI takes STATE_SNAPSHOT's last_trace_id when no marker came
    (chatApi.js), for instance when the agent's dispatch_custom_event raised
    (agent/hooks.py post_model_hook). The relay sends the agent state {}, so
    the snapshot's value is the graph's own, on the caller's own thread.
    But the checkpointed state keeps last_trace_id from turn to turn: the hook
    writes it only when it finds a span. So a snapshot id that's already on an
    earlier row of this conversation is the previous turn's. It's dropped and
    the turn's rows carry no trace id, as does a turn whose check fails.
    """
    if turn.trace_id:
        return turn.trace_id
    tid = turn.snapshot_trace_id
    if not tid:
        return None
    try:
        stale = tx.conversation_has_trace(conversation_id, tid)
    except SaveAbandoned:
        raise
    except Exception as exc:
        logger.warning(
            "snapshot trace id check failed for conversation %s; its rows are "
            "saved without a trace id: %s",
            conversation_id,
            exc,
        )
        return None
    if stale:
        logger.info(
            "conversation %s: the turn had no trace marker and its snapshot's "
            "last_trace_id is an earlier turn's; its rows are saved without one",
            conversation_id,
        )
        return None
    return tid


async def _persist_turn(
    *,
    db: LakeRCMDatabase,
    user_email: str,
    conversation_id: str,
    turn: _TurnRecorder,
) -> None:
    """Save a turn's assistant rows, in TURN_PERSIST_TIMEOUT_S at most.

    Called at RUN_FINISHED, before that frame goes to the client. The rows go
    in one transaction in a worker thread (_save_turn), and the worker shares
    a SaveGate with this wait. When the bound passes first, abandon() makes the
    worker roll back instead of committing. Its statement_timeout ends a slow
    statement at the deadline, so the thread ends near the bound too.
    The rows aren't saved, and a thumbs-up on that turn gets the feedback owner
    check's 404 (fail closed). An error is logged, and the stream
    goes on in the same way.

    One window is left. A COMMIT that the worker sent before the bound can't
    be called back. So the relay waits up to TURN_COMMIT_GRACE_S more for its
    answer, which says whether the rows landed. Only a COMMIT still unanswered
    after that can land once the stream has gone on, and the log says so.

    Each of the worker's waits for the database has a client deadline too
    . So a database that stops answering, even one that still ACKs,
    can't hold the thread or its connection: the worker closes the connection
    and returns, by turn_save_worst_case_s() at the latest.
    """
    if not _has_rows_to_save(turn):
        return
    gate = SaveGate(TURN_PERSIST_TIMEOUT_S, commit_grace_s=TURN_COMMIT_GRACE_S)
    moved_on = False

    def settle(worker: asyncio.Future) -> None:
        # Read the outcome even when nothing waits for it any more, so a late
        # failure isn't an unretrieved exception, and log a late end.
        if worker.cancelled():
            return
        exc = worker.exception()
        if moved_on:
            logger.info(
                "the turn save of conversation %s ended %.2f s after its "
                "deadline: %s",
                conversation_id,
                time.monotonic() - gate.deadline,
                "committed" if exc is None else f"{type(exc).__name__}: {exc}",
            )

    worker = asyncio.ensure_future(
        asyncio.to_thread(
            _save_turn,
            db,
            gate,
            user_email=user_email,
            conversation_id=conversation_id,
            turn=turn,
        )
    )
    worker.add_done_callback(settle)
    # asyncio.wait stops waiting without cancelling anything: the gate decides.
    await asyncio.wait({worker}, timeout=TURN_PERSIST_TIMEOUT_S)
    if not worker.done() and not gate.abandon():
        # Its COMMIT went out before the bound. Wait for the answer.
        await asyncio.wait({worker}, timeout=TURN_COMMIT_GRACE_S)
    if not worker.done():
        moved_on = True
        if gate.abandoned:
            logger.warning(
                "assistant rows of conversation %s not saved within %g s; the "
                "save rolls back and the stream goes on",
                conversation_id,
                TURN_PERSIST_TIMEOUT_S,
            )
        else:
            logger.warning(
                "assistant rows of conversation %s: their COMMIT went out within "
                "%g s and had no answer %g s later; the stream goes on, and the "
                "rows may still land",
                conversation_id,
                TURN_PERSIST_TIMEOUT_S,
                TURN_COMMIT_GRACE_S,
            )
        return
    exc = worker.exception()
    if isinstance(exc, CommitUnanswered):
        logger.warning(
            "assistant rows of conversation %s: their COMMIT went out within "
            "%g s and had no answer %g s later; the connection was closed, the "
            "stream goes on, and the rows may still land",
            conversation_id,
            TURN_PERSIST_TIMEOUT_S,
            TURN_COMMIT_GRACE_S,
        )
    elif isinstance(exc, SaveAbandoned):
        logger.warning(
            "assistant rows of conversation %s not saved within %g s (%s); the "
            "save rolled back and the stream goes on",
            conversation_id,
            TURN_PERSIST_TIMEOUT_S,
            exc,
        )
    elif exc is not None:
        logger.warning(
            "assistant rows of conversation %s not saved (continuing): %s",
            conversation_id,
            exc,
        )


def _save_turn(
    db: LakeRCMDatabase,
    gate: SaveGate,
    *,
    user_email: str,
    conversation_id: str,
    turn: _TurnRecorder,
) -> None:
    """The worker side of _persist_turn: the turn's trace id and its rows, in
    one transaction that commits only within gate's deadline."""
    with db.bounded_transaction(gate) as tx:
        _insert_assistant_rows(
            tx,
            user_email=user_email,
            conversation_id=conversation_id,
            message_order=turn.message_order,
            text_by_msg=turn.text_by_msg,
            tools_by_msg=turn.tools_by_msg,
            trace_id=_resolved_trace_id(tx, conversation_id, turn),
        )


def _insert_assistant_rows(
    tx: BoundedTransaction,
    *,
    user_email: str,
    conversation_id: str,
    message_order: list[str],
    text_by_msg: dict[str, str],
    tools_by_msg: dict[str, list[dict]],
    trace_id: str | None,
) -> None:
    """Write one row per assistant messageId to public.conversations.

    Called once per turn at RUN_FINISHED, inside the turn's transaction. Each
    row has its own savepoint (BoundedTransaction), so a failure on one
    doesn't prevent the others. Failures are logged but never abort the
    stream. A save that's been given up on stops here, and nothing commits.
    """
    for mid in message_order:
        text = text_by_msg.get(mid) or ""
        tools = tools_by_msg.get(mid) or []
        if not text and not tools:
            # Empty assistant turns — skip so the rail doesn't show
            # blank rows.
            continue
        try:
            tx.insert_conversation_message(
                conversation_id=conversation_id,
                user_email=user_email,
                document_id=None,
                title=None,
                role="assistant",
                content=text,
                tool_calls=json.dumps(tools) if tools else None,
                trace_id=trace_id,
            )
        except SaveAbandoned:
            raise
        except Exception as e:
            logger.warning("assistant row persist failed for messageId=%s: %s", mid, e)


# -- Feedback (proxied to agent app) --


def _feedback_not_found() -> HTTPException:
    return HTTPException(status_code=404, detail=FEEDBACK_TRACE_NOT_FOUND)


def _feedback_retry_later() -> JSONResponse:
    return JSONResponse(
        status_code=503,
        headers={"Retry-After": str(FEEDBACK_RETRY_AFTER_S)},
        content={"status": "error", "detail": FEEDBACK_RETRY_LATER, "retryable": True},
    )


@router.post("/chat/feedback")
async def chat_feedback(
    request: Request,
    db: LakeRCMDatabase = Depends(get_lakercm_db),
):
    """Proxy feedback from the UI to the agent app's /feedback endpoint.

    Body: {trace_id, value, rationale?, name?}
    The agent app logs the feedback as an MLflow Assessment bound to the trace.

    Owner check first: the trace has to be stored on one of the caller's
    own rows in public.conversations. An unknown trace and someone else's get
    the same 404, from one query; a trace_id that couldn't be stored (not a
    string, empty, over 128 characters) gets it with no query. An owner lookup
    that fails or takes over FEEDBACK_OWNER_LOOKUP_TIMEOUT_S is a 503. Nothing
    is relayed in any of those cases. The agent's /feedback repeats the check.

    The agent's own 404 (its check refused) is this route's 404 too, and its
    503 (the owner check failed there, the trace isn't exported yet, or the
    write wasn't confirmed in time) is a 503 with Retry-After, so the UI rolls
    the thumb back. Every other agent error, and a relay that fails, is still
    a 200 with status "error" and fixed text.
    """
    body = await request.json()
    user_email = get_current_user_email(request)

    trace_id = body.get("trace_id") if isinstance(body, dict) else None
    if not _storable_trace_id(trace_id):
        raise _feedback_not_found()
    try:
        conversation_id = await asyncio.wait_for(
            asyncio.to_thread(db.trace_owner_conversation, trace_id, user_email),
            timeout=FEEDBACK_OWNER_LOOKUP_TIMEOUT_S,
        )
    except Exception as exc:
        # A timeout too. The exception stays in the server log.
        logger.warning(
            "feedback owner lookup failed, nothing relayed: %s: %s",
            type(exc).__name__,
            exc,
        )
        return _feedback_retry_later()
    if conversation_id is None:
        logger.warning(
            "refused feedback by %s on trace %.160r: no row of theirs carries it",
            user_email,
            trace_id,
        )
        raise _feedback_not_found()

    # The app's own auth header, as the relay above sends it, off the loop.
    headers = await offload.run_sdk(app_auth_header)
    headers["Content-Type"] = "application/json"
    # Pass user identity both ways: the header is best-effort (Databricks
    # Apps app-to-app calls overwrite x-forwarded-email with the calling
    # app's SP UUID), but injecting `user_email` into the body bypasses
    # that and matches the pattern used by the AG-UI /copilotkit proxy
    # and the legacy /responses route's user_context.user_email. The agent
    # records body.user_email as the assessment's HUMAN source, so it is always
    # the authenticated one, never a value the client sent.
    headers["X-Forwarded-Email"] = user_email
    if isinstance(body, dict):
        body["user_email"] = user_email

    agent_url = settings.agent_app_url
    if not agent_url:
        return {"status": "error", "detail": "agent_app_url not configured"}

    try:
        async with httpx.AsyncClient(timeout=httpx.Timeout(15.0)) as client:
            resp = await client.post(
                f"{agent_url}/feedback", headers=headers, json=body
            )
    except Exception as exc:
        # The exception stays in the server log; the client gets a fixed
        # message, never the exception text (CodeQL py/stack-trace-exposure).
        logger.warning(
            "Feedback relay to the agent failed: %s: %s", type(exc).__name__, exc
        )
        return {"status": "error", "detail": FEEDBACK_RELAY_ERROR}
    try:
        result = resp.json()
    except ValueError:
        result = None
    if resp.is_success and isinstance(result, dict) and result.get("status") == "ok":
        return result
    # Anything else is an error, and its detail can carry exception text: the
    # agent's /feedback puts the exception in it. The body stays in the server
    # log; the client gets fixed text.
    logger.warning(
        "The agent's /feedback answered with an error: HTTP %s: %.500s",
        resp.status_code,
        resp.text,
    )
    if resp.status_code == 404:
        raise _feedback_not_found()
    if resp.status_code == 503:
        return _feedback_retry_later()
    return {"status": "error", "detail": FEEDBACK_RELAY_ERROR}


# -- Conversations CRUD --


@router.get("/conversations")
async def list_conversations(
    request: Request,
    db: LakeRCMDatabase = Depends(get_lakercm_db),
):
    user_email = get_current_user_email(request)
    # Off the event loop, on offload's DB pool.
    rows = await offload.run_db(db.list_conversations, user_email)
    return [
        {
            "id": r["conversation_id"],
            "title": r["title"],
            "message_count": int(r["message_count"]),
            "updated_at": str(r["updated_at"]) if r.get("updated_at") else None,
        }
        for r in rows
    ]


@router.get("/conversations/{conversation_id}")
async def get_conversation(
    conversation_id: str,
    request: Request,
    db: LakeRCMDatabase = Depends(get_lakercm_db),
):
    user_email = get_current_user_email(request)
    # Off the event loop, on offload's DB pool.
    rows = await offload.run_db(
        db.get_conversation_history, conversation_id, user_email
    )

    # Hydrate feedback selection state per message so the thumbs UI survives
    # reload. One batched call to the agent app rather than N MLflow lookups.
    trace_ids = [row["trace_id"] for row in rows if row.get("trace_id")]
    feedback_by_trace = await get_feedback_for_traces(trace_ids, user_email)

    return {
        "id": conversation_id,
        "messages": [
            {
                "role": row["message_role"],
                "content": row["message_content"],
                "tool_calls": row.get("tool_calls"),
                "trace_id": row.get("trace_id"),
                "feedback": (
                    feedback_by_trace.get(row.get("trace_id"))
                    if row.get("trace_id")
                    else None
                ),
                "created_at": str(row["created_at"]) if row.get("created_at") else None,
            }
            for row in rows
        ],
    }


@router.delete("/conversations/{conversation_id}")
async def delete_conversation(
    conversation_id: str,
    request: Request,
    db: LakeRCMDatabase = Depends(get_lakercm_db),
):
    """Cascade-delete a conversation: agent checkpointer first, reviewer second.

    Owner check first: the caller must have rows under this
    conversation_id and nobody else may. Anything
    else is a 404, with nothing deleted on either side, so a known or guessed id
    of another reviewer's conversation can't wipe its agent history. The
    agent's /threads endpoint repeats the check as a second line.

    Fails closed — if the owner lookup or the agent cleanup errors, the
    reviewer's conversations row is intentionally preserved so the user can
    retry. An audit row is written to public.conversation_deletions on every
    path: refused, failed and deleted. Long-term memories in the agent's
    PostgresStore are user-scoped (not conversation-scoped) and are
    intentionally preserved.
    """
    import logging

    log = logging.getLogger(__name__)
    user_email = get_current_user_email(request)

    def audit_refusal(status: str, error_detail: str | None = None) -> None:
        # conversation_deletions.conversation_id is VARCHAR(64): a longer id
        # (it can't match a row) is stored cut, so the refusal is still logged.
        audit_id = conversation_id
        if len(audit_id) > 64:
            cut = f"conversation_id cut from {len(audit_id)} chars"
            error_detail = f"{error_detail}; {cut}" if error_detail else cut
            audit_id = audit_id[:64]
        try:
            db.log_conversation_deletion(
                conversation_id=audit_id,
                user_email=user_email,
                agent_cleanup_status=status,
                reviewer_rowcount=0,
                error_detail=error_detail,
            )
        except Exception as audit_exc:
            log.error("Audit insert failed on refused path: %s", audit_exc)

    def check_owner() -> None:
        try:
            owned = db.conversation_belongs_to(conversation_id, user_email)
            shared = owned and db.conversation_has_other_owner(
                conversation_id, user_email
            )
        except Exception as exc:
            log.error(
                "Owner lookup failed for %s, delete refused: %s",
                conversation_id,
                type(exc).__name__,
            )
            audit_refusal(
                "owner_check_failed", f"{type(exc).__name__}: {str(exc)[:300]}"
            )
            raise HTTPException(
                status_code=503, detail="could not check the conversation's owner"
            )
        if not owned or shared:
            log.warning(
                "Refused a delete of %s by %s: %s",
                conversation_id,
                user_email,
                "it has rows under another user" if shared else "no rows of theirs",
            )
            audit_refusal(
                "refused_shared" if shared else "refused_not_owner",
                "conversation has rows under another user" if shared else None,
            )
            raise HTTPException(status_code=404, detail="conversation not found")

    def audit_failed_cleanup(error_detail: str) -> None:
        try:
            db.log_conversation_deletion(
                conversation_id=conversation_id,
                user_email=user_email,
                agent_cleanup_status="failed",
                reviewer_rowcount=0,
                error_detail=error_detail,
            )
        except Exception as audit_exc:
            log.error("Audit insert failed on cascade error path: %s", audit_exc)

    def delete_and_audit() -> int:
        rowcount = db.delete_conversation(conversation_id, user_email)
        try:
            db.log_conversation_deletion(
                conversation_id=conversation_id,
                user_email=user_email,
                agent_cleanup_status="deleted",
                reviewer_rowcount=int(rowcount or 0),
            )
        except Exception as audit_exc:
            # The deletion already happened; an audit-write failure should not
            # surface as a 5xx to the user. Log and continue.
            log.error("Audit insert failed on cascade success path: %s", audit_exc)
        return rowcount

    # Each Lakebase section runs in one hop on offload's DB pool, off the event
    # loop; the agent cleanup awaits between them. A full pool
    # (offload.Busy) refuses the owner check with its 503 + Retry-After before
    # anything ran: nothing deleted on either side, and no audit row (that
    # insert would need the same full pool).
    await offload.run_db(check_owner)

    try:
        agent_result = await agent_delete_thread(conversation_id, user_email)
    except Exception as exc:
        error_detail = f"{type(exc).__name__}: {str(exc)[:300]}"
        log.error("Agent cleanup failed for %s: %s", conversation_id, error_detail)
        try:
            await offload.run_db(audit_failed_cleanup, error_detail)
        except offload.Busy:
            log.error("Audit insert refused on cascade error path: the DB pool is full")
        raise HTTPException(
            status_code=502,
            detail="Agent cleanup failed; please retry.",
        )

    rowcount = await offload.run_db(delete_and_audit)

    return {
        "status": "deleted",
        "rows": int(rowcount or 0),
        "agent": agent_result,
    }
