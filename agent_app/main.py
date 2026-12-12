"""
LakeRCM Agent App — Standalone agent exposing /responses as SSE stream.

Architecture:
  POST /responses -> LangGraph ReAct Agent -> sync tools -> SSE stream
  (point lookups on Lakebase; analytics on the RT warehouse via system.ai.dbsql MCP)
"""

import json
import logging
import os
import sys
import time
from uuid import uuid4

import psycopg
from ag_ui_langgraph import LangGraphAgent, add_langgraph_fastapi_endpoint
from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse

from langchain_core.messages import HumanMessage

LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO").upper()
logging.basicConfig(
    level=LOG_LEVEL,
    format=(
        "%(asctime)s %(levelname)s [%(name)s] "
        "[req=%(req_id)s thread=%(thread_id)s] %(message)s"
    ),
    stream=sys.stdout,
    force=True,
)


class _DefaultExtrasFilter(logging.Filter):
    """Fill `req_id`/`thread_id` defaults on records that don't pass `extra=`.

    Implemented as a Filter (not a LogRecordFactory) so it runs *after*
    `Logger.makeRecord` applies the caller-provided `extra=` dict — a factory
    would pre-populate those attrs and trigger
    "Attempt to overwrite 'req_id' in LogRecord" KeyErrors.
    """

    def filter(self, record):  # noqa: D401
        if not hasattr(record, "req_id"):
            record.req_id = "-"
        if not hasattr(record, "thread_id"):
            record.thread_id = "-"
        return True


for _h in logging.getLogger().handlers:
    _h.addFilter(_DefaultExtrasFilter())

logging.getLogger("uvicorn.access").setLevel(
    os.getenv("UVICORN_ACCESS_LOG_LEVEL", "WARNING")
)
logging.getLogger("psycopg.pool").setLevel("WARNING")
logging.getLogger("mlflow").setLevel("WARNING")
logging.getLogger("httpx").setLevel("WARNING")
logging.getLogger("databricks.sdk").setLevel("WARNING")

logger = logging.getLogger("lakercm.agent")

# What /feedback and DELETE /threads return when the work fails. Fixed text:
# the exception (an MLflow, Lakebase or network error, which can name a host,
# a role or an experiment) goes to the server log with its traceback, never
# to the response body (CodeQL py/stack-trace-exposure).
FEEDBACK_FAILED_DETAIL = "Feedback could not be recorded; see the agent app logs"
THREAD_DELETE_FAILED_DETAIL = "Thread could not be deleted; see the agent app logs"

from agent.graph import create_agent, get_agui_graph, graph_saver_report  # noqa: E402
from agent.llm import set_llm_session_id  # noqa: E402
from agent.tools import (  # noqa: E402
    kg_status,
    set_active_document_id,
    set_authorized_user_email,
)
from services.checkpointer import (
    delete_thread as delete_checkpointer_thread,
)  # noqa: E402
from services.lakehouse_db import get_db  # noqa: E402
from services.user_mapping import get_user_for_email  # noqa: E402
from services.observability import (  # noqa: E402
    init_tracing,
    set_prompt_context,
    set_session_context,
)

init_tracing()

app = FastAPI(title="LakeRCM Agent", version="1.0.0")
# PHI-safe FastAPI OTel instrumentation. OPT-IN and OFF by default (the agent
# app ships uninstrumented — plain uvicorn, MLflow dual-export is its telemetry
# path); gated behind LAKERCM_AGENT_OTEL_FASTAPI. See services/otel_fastapi.py.
from services.otel_fastapi import instrument_fastapi  # noqa: E402

instrument_fastapi(app)


def _cors_allowed_origins(raw: str) -> list[str]:
    """CORS_ALLOWED_ORIGINS (comma separated) for the CORSMiddleware below.

    The middleware allows credentials, and Starlette answers a "*" entry, alone
    or next to real origins, by echoing whatever Origin the caller sends. A "*"
    is refused here, at import, so the app fails to start rather than let any
    website call the agent as the signed-in user.
    """
    origins = [o.strip() for o in raw.split(",") if o.strip()]
    if "*" in origins:
        raise ValueError(
            'CORS_ALLOWED_ORIGINS must not contain "*": the agent allows '
            "credentials, so a wildcard would let any website call it as the "
            "signed-in user. List each front-end origin instead."
        )
    return origins


_cors_origins = _cors_allowed_origins(os.getenv("CORS_ALLOWED_ORIGINS", ""))
app.add_middleware(
    CORSMiddleware,
    allow_origins=_cors_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.on_event("startup")
async def _preview_startup_fault():
    """Fail startup on purpose, on a preview slot's agent app only.

    LAKERCM_PREVIEW_FAULT=startup (services/preview_fault.py): Uvicorn logs
    "Application startup failed. Exiting." and the app never reaches RUNNING.
    Registered before the checkpointer hook, so it fails before the async pool
    opens or AsyncPostgresSaver.setup() runs. It can't undo Lakebase work done
    at import: building the graphs there calls get_store(), which can open the
    shared sync pool. A no-op on dev and prod, whatever the variable says.
    """
    from services.preview_fault import raise_if_startup_fault

    raise_if_startup_fault()


@app.on_event("startup")
async def _bootstrap_async_checkpointer():
    """Open the AsyncConnectionPool, run AsyncPostgresSaver.setup() once and
    move the AG-UI graphs onto the saver, inside the live FastAPI event loop.

    The graphs are compiled at module import, before this hook has opened
    the pool or run setup(), so they start on a MemorySaver, whether or not
    Uvicorn's loop is already running then (it is: Uvicorn imports `main:app`
    inside it). They move only if setup() succeeds; otherwise they keep the
    MemorySaver. This docstring used to say the saver was "already attached"
    at import; it never was, and every AG-UI conversation's state lived in
    process memory: lost on restart, never evicted, untouched by
    delete_thread. setup() creates or verifies the `public.checkpoint_*`
    tables under the group-backed role.

    A failed init is no longer a warning to forget. Uvicorn serves nothing
    until this hook returns, so it retries here, with no conversation yet to
    lose: up to 3 attempts, 2s then 5s apart, under a 45s deadline. If they all
    fail, it logs one ERROR, sets checkpointer.init_failed, and the agent keeps
    serving on the MemorySaver with /health degraded (checkpointer_init_failed)
    until it is restarted after the repair. No retry after serving starts: a
    late move would drop the turns of every chat begun on memory.

    Tracing is disabled inside this block because `mlflow.langchain.autolog()`
    is already active and would promote the setup DDL into orphan root
    traces in the experiment. The setup runs once per pod boot — observed
    via logs, not MLflow.
    """
    from services.checkpointer import bootstrap_async_checkpointer
    from services.tracing import tracing_disabled

    with tracing_disabled():
        await bootstrap_async_checkpointer()


@app.on_event("shutdown")
async def _flush_telemetry_on_shutdown():
    """Flush buffered spans/traces so the FINAL batch isn't dropped on pod stop.

    Covers both export paths, best-effort and fully guarded (a missing API or
    disabled export must never turn shutdown into an error):
      1. MLflow async trace-logging queue (MLFLOW_ENABLE_ASYNC_TRACE_LOGGING).
      2. MLflow span processors — native MlflowV3SpanProcessor and, when
         MLFLOW_TRACE_ENABLE_OTLP_DUAL_EXPORT is on, the additive
         OtelSpanProcessor (its BatchSpanProcessor batches OTLP exports).
      3. Any global OTel SDK TracerProvider (no-op ProxyTracerProvider when
         telemetry is off — guarded).
    """
    try:
        import mlflow

        flush = getattr(mlflow, "flush_trace_async_logging", None)
        if callable(flush):
            flush(terminate=True)
            logger.info("MLflow async trace logging flushed on shutdown")
    except Exception as e:
        logger.warning("MLflow async trace flush failed on shutdown: %s", e)

    try:
        from mlflow.tracing.provider import _get_span_processors

        for proc in _get_span_processors() or []:
            force_flush = getattr(proc, "force_flush", None)
            if callable(force_flush):
                force_flush()
        logger.info("MLflow span processors force_flush complete on shutdown")
    except Exception as e:
        logger.warning("MLflow span-processor flush failed on shutdown: %s", e)

    try:
        from opentelemetry import trace as _otel_trace

        provider = _otel_trace.get_tracer_provider()
        force_flush = getattr(provider, "force_flush", None)
        if callable(force_flush):
            force_flush()
        shutdown = getattr(provider, "shutdown", None)
        if callable(shutdown):
            shutdown()
    except Exception as e:
        logger.warning("OTel provider flush/shutdown failed on shutdown: %s", e)


# Boot outcome of complexity-tiered routing, surfaced on /health. Populated by the
# tier-graph block far below; read at request time, so definition order is fine.
# Default is the "never even attempted" state — distinguishable from an explicit
# off and from a failure, because those want different fixes.
_ROUTING_BOOT: dict = {"enabled": False, "reason": "not initialized"}

# Per-turn routing outcomes. Deliberately a plain module dict: it only ever
# accumulates small counters, it is read by /health, and it must never be able to
# raise inside the request path it measures.
_ROUTING_TURNS: dict = {}


@app.get("/health")
async def health():
    """Readiness-aware health with reviewer-style degraded semantics.

    The agent still serves stateless turns when the checkpointer is down, so
    degraded != dead, and the response is always HTTP 200: a failing probe can
    get the app restarted, which cannot fix a grant and wipes the chats the
    MemorySaver holds. Read-only — never opens pools or triggers setup()
    (health probes must not mutate state). Pattern absorbed from the
    agent-openai-advanced template review.

    `conversation_durability` is {state, reason, graphs}: state is durable,
    ephemeral or unknown, reason a code (None iff durable), graphs the saver
    each cached AG-UI graph holds. The reviewer app relays state and reason.
    """
    from config import settings
    from services.checkpointer import (
        checkpointer_status,
        conversation_durability,
        lakebase_branch,
    )
    from services.observability import tracing_status
    from services.preview_fault import active_fault

    cp = checkpointer_status()
    # setup() finishing is not enough: it reported healthy while every AG-UI
    # graph still ran on its boot-time MemorySaver. Healthy only if every
    # cached graph holds the ready Postgres saver.
    durability = conversation_durability(graph_saver_report)
    # Which backend search_payer_policy reads, and whether it can. Probed
    # over the agent's own connection and cached 5 min (agent.tools), so a
    # missing reader grant on this branch shows here. In a thread with a
    # deadline: the probe is a blocking DB round trip on a cache miss. It
    # doesn't move `status`: the agent answers everything else without it.
    import asyncio

    try:
        from agent.tools import policy_retrieval_status

        policy_retrieval = await asyncio.wait_for(
            asyncio.to_thread(policy_retrieval_status), timeout=5.0
        )
    except TimeoutError:
        # The probe thread finishes and fills the cache for the next call.
        policy_retrieval = {"state": "unknown", "reason": "probe_timeout"}
    except Exception as e:  # noqa: BLE001 - health never raises
        policy_retrieval = {"state": "unknown", "reason": type(e).__name__}
    return {
        "status": "healthy" if durability["state"] == "durable" else "degraded",
        "service": "lakercm-agent",
        "version": "1.0.0",
        "checkpointer": cp,
        "conversation_durability": durability,
        # The fault injected on purpose on a preview slot (LAKERCM_PREVIEW_FAULT,
        # services/preview_fault.py), so a degraded state there reads as a test,
        # not an incident. Always null on dev and prod.
        "preview_fault": active_fault(),
        "experiment_configured": bool(
            os.getenv("MLFLOW_EXPERIMENT_ID") or settings.mlflow_experiment_name
        ),
        # Whether traces are actually written: state ok, or
        # experiment_missing / lookup_failed, when the agent runs with tracing
        # off (no-op) because it never creates its own experiment.
        "tracing": tracing_status(),
        "lakebase_host": settings.pg_host or None,
        # The Lakebase branch every pool connects to (ENDPOINT_NAME's branch
        # segment), so the one the checkpoints are on: "production" on dev, the
        # slot's own child branch "pvN" on a preview slot. No I/O.
        "lakebase_branch": lakebase_branch(settings.endpoint_name),
        # Whether the tier selector in the UI actually does anything. Without
        # this, "routing is on" could only be inferred from a routing_marker
        # event appearing in an SSE stream.
        "routing": dict(_ROUTING_BOOT),
        # Per-turn outcomes. `total > 0` with `resolved == 0` localises the break
        # to the request path rather than boot; `skipped_no_tier_agents` vs
        # `failed` says which half, and `last_error` carries the exception that a
        # rotated log window would otherwise have eaten.
        "routing_turns": dict(_ROUTING_TURNS),
        # Whether the knowledge-graph traversal tool is actually registered in
        # this pod. An earlier build shipped the tool without its two env vars, so it
        # was dark with no way to tell from outside; `reason` also catches the
        # half-state where the flag is on but the schema is empty, which
        # registers the tool and then refuses every call.
        "kg": kg_status(),
        "policy_retrieval": policy_retrieval,
    }


# --- AG-UI endpoint ---------------------------------------------------------
#
# Mounts a bare AG-UI-speaking endpoint at /copilotkit so the reviewer app's
# React frontend can drive the LangGraph agent. We deliberately do NOT use
# the `copilotkit` Python runtime adapter: with `copilotkit==0.1.90` and
# `ag-ui-langgraph==0.0.35` it ships a broken pair (the SDK calls
# `dict_repr()` and `execute()` on its `LangGraphAGUIAgent` but neither
# method exists — GH issues #2891, #2997, #4995). CopilotKit React v2
# ships `@ag-ui/client.HttpAgent`, which speaks raw AG-UI directly, so we
# point that at this bare endpoint via `selfManagedAgents` on the React
# provider and skip the broken Python layer entirely.
#
# Runs alongside the legacy /responses SSE route. Auth flows through
# Databricks App OBO headers exactly the same way — AG-UI does not
# impose its own auth scheme.
#
# Subclass `LangGraphAgent` to open an explicit MLflow span around each
# run and populate the trace metadata Databricks Scheduled Scorers expect.
# Three concerns rolled together:
#
#   1. `mlflow.langchain.autolog()` does create per-call spans, but they
#      don't propagate as "current active span" reliably inside the
#      LangGraph hooks we use (post_model_hook). The legacy /responses
#      path solves this by opening `mlflow.start_span("agent_turn")`
#      explicitly; the AG-UI path needs the same so post_model_hook can
#      dispatch its trace_marker custom event.
#   2. Inputs/outputs must be set on the root span — Safety, Correctness,
#      RelevanceToQuery, Guidelines scorers all read from
#      trace.info.{request_preview, response_preview} and the span's
#      `messages` payload. Without this, scorers no-op or score the
#      empty string.
#   3. session.thread_id + session.user_email tags make traces
#      filterable in the MLflow UI and groupable per reviewer.
#
# user_email arrives via the OBO header chain. A FastAPI middleware below
# parks it in a contextvar that this subclass reads — the alternative
# (modifying the AG-UI request body) was rejected because it would
# require re-encoding the body in the reviewer-app proxy.
import contextvars as _contextvars  # noqa: E402

_agui_user_email: _contextvars.ContextVar[str] = _contextvars.ContextVar(
    "_agui_user_email", default="unknown"
)
# Whether the Apps proxy forwarded the reviewer app's SP as the caller: only
# then may the run's forwardedProps name the user (services/thread_owner.py).
_agui_caller_is_reviewer: _contextvars.ContextVar[bool] = _contextvars.ContextVar(
    "_agui_caller_is_reviewer", default=False
)


@app.middleware("http")
async def _capture_forwarded_user(request: Request, call_next):
    """Park x-forwarded-email into a contextvar so the AG-UI agent run
    can tag its MLflow trace without needing direct access to the
    incoming FastAPI Request (which ag_ui_langgraph hides from us).

    Critically, do NOT reset the contextvar in a `finally` block — for
    StreamingResponse the body generator iterates AFTER the middleware
    returns, so a reset there would wipe the value before
    `_TracedAGUIAgent.run` ever runs. The contextvar is per-task; it
    cleans up automatically when the request task ends.
    """
    if request.url.path.startswith("/copilotkit"):
        raw_email = (
            request.headers.get("x-forwarded-email")
            or request.headers.get("x-forwarded-preferred-username")
            or request.headers.get("x-forwarded-user")
            or ""
        )
        resolved = raw_email if "@" in raw_email else "unknown"
        _agui_user_email.set(resolved)
        from services.thread_owner import caller_is_reviewer_app, reviewer_sp_client_id

        _agui_caller_is_reviewer.set(
            caller_is_reviewer_app(request.headers, reviewer_sp_client_id())
        )
        logger.info(
            "agui middleware captured user=%s (raw=%r) for path=%s",
            resolved,
            raw_email[:40],
            request.url.path,
        )
    return await call_next(request)


def _extract_latest_user_text(input_obj) -> str:
    """Pull the freshest user message content out of a RunAgentInput.
    Tolerant of dict-vs-Pydantic message shapes."""
    msgs = getattr(input_obj, "messages", None) or []
    for m in reversed(msgs):
        role = getattr(m, "role", None) or (
            m.get("role") if isinstance(m, dict) else None
        )
        if role != "user":
            continue
        content = getattr(m, "content", None) or (
            m.get("content") if isinstance(m, dict) else None
        )
        if content:
            return content
    return ""


class _TracedAGUIAgent(LangGraphAgent):
    def __init__(self, *args, tier_agents=None, **kwargs):
        # tier_agents: {tier -> LangGraphAgent} — INDEPENDENT per-tier instances
        # we dispatch to per conversation. We never mutate self.graph: `self` is
        # a single instance shared across all concurrent conversations, so
        # swapping its graph would bleed one conversation's tier onto another.
        # None → routing off; run() falls back to self.graph via super().run().
        super().__init__(*args, **kwargs)
        self._tier_agents = tier_agents or None

    def clone(self):
        """Carry the tier agents onto the per-request copy.

        add_langgraph_fastapi_endpoint does `request_agent = agent.clone()` on
        EVERY request, and the base clone() rebuilds via
        `type(self)(name=, graph=, description=, config=)` — it cannot know about
        an extra __init__ parameter, so `tier_agents` defaulted to None and
        `self._tier_agents` was None for every turn the app ever served. The base
        docstring says exactly this: "Subclasses that add required __init__
        parameters must override clone() to pass those parameters through."

        Because the clone is still a _TracedAGUIAgent, every OTHER symptom looked
        healthy, which is what made this hard to see: boot logged 3 tier graphs,
        /health reported routing enabled, the agent_turn_agui span was created,
        and trace_marker dispatched. Only `if self._tier_agents:` silently failed
        — and a skipped branch logs nothing — so the single visible symptom was
        the ABSENCE of a routing_marker event. The tier selector rendered, the
        client sent agent_tier, and the server ignored it 100% of the time.
        """
        cloned = super().clone()
        cloned._tier_agents = self._tier_agents
        return cloned

    async def _resolve_routing(self, thread_id, user_text, fp):
        """(tier, source, requested, inner agent) for this turn.

        Complexity-tiered routing picks the per-tier agent (an INDEPENDENT
        instance) for this conversation. Off or unresolved: the inner agent is
        None, so the run uses self.graph via super().run(). A resolution failure
        never breaks the stream. run() calls this inside agent_turn_agui's span,
        so the classifier's model call is traced as a child of the turn.
        """
        routing_tier = None
        routing_source = None
        requested = None
        inner_agent = None
        # Clear first, unconditionally. A contextvar that survived from an earlier
        # turn would badge this one with a tier it never used, and "routing is
        # off" has to look like no badge rather than the last one.
        try:
            from agent.routing import set_routing_decision as _clear_routing

            _clear_routing(None, None)
        except Exception:  # pragma: no cover — cosmetic
            pass

        # Per-turn outcome, surfaced on /health. Boot state alone was not enough:
        # the live app reported routing enabled with 3 tier graphs while NO turn
        # ever emitted a routing_marker, and nothing distinguished "the block was
        # skipped" from "resolve_tier raised" from "it worked and the marker was
        # lost downstream". Counters, not a log line, because app logs here are a
        # short rolling window that had already rotated past every request.
        _ROUTING_TURNS["total"] = _ROUTING_TURNS.get("total", 0) + 1
        if not self._tier_agents:
            _ROUTING_TURNS["skipped_no_tier_agents"] = (
                _ROUTING_TURNS.get("skipped_no_tier_agents", 0) + 1
            )

        if self._tier_agents:
            try:
                from agent.routing import (
                    normalize_requested_tier,
                    resolve_tier,
                    set_routing_decision,
                )

                # The UI's tier selector rides forwardedProps beside document_id
                # and user_email — the same channel, for the same reason: it is
                # the one part of the AG-UI body a client controls end to end.
                # None/"auto" reproduces the pre-selector behavior exactly.
                requested = normalize_requested_tier(
                    fp.get("agent_tier") if isinstance(fp, dict) else None
                )
                routing_tier, routing_source = await resolve_tier(
                    thread_id, user_text, requested=requested
                )
                # Readable inside the graph, where post_model_hook turns it into
                # the routing_marker event the selector needs to show an
                # escalation. Set BEFORE the graph runs.
                set_routing_decision(routing_tier, routing_source)
                inner_agent = self._tier_agents.get(routing_tier)
                # Clone it for this run. The tier agents are boot-time singletons
                # shared by every conversation, and LangGraphAgent keeps its run
                # state (active_run, messages_in_process) on the instance, which is
                # why add_langgraph_fastapi_endpoint clones the dispatcher per
                # request. Without this, two conversations routed to the same tier
                # at once overwrite each other's run state, and one of the streams
                # ends with no answer. clone() reuses the compiled graph.
                if inner_agent is not None:
                    inner_agent = inner_agent.clone()
                _ROUTING_TURNS["resolved"] = _ROUTING_TURNS.get("resolved", 0) + 1
                _ROUTING_TURNS["last_source"] = routing_source
                _ROUTING_TURNS["last_tier"] = routing_tier
            except Exception as e:
                logger.warning("AG-UI tier routing failed; using default graph: %s", e)
                _ROUTING_TURNS["failed"] = _ROUTING_TURNS.get("failed", 0) + 1
                _ROUTING_TURNS["last_error"] = f"{type(e).__name__}: {e}"[:200]
        return routing_tier, routing_source, requested, inner_agent

    @staticmethod
    def _end_cut_model_spans(trace_id: str) -> int:
        """End the model-call spans a cut left open; returns how many.

        A model call cancelled mid-stream never reports its end: langchain's
        agenerate awaits a gather that the cancel interrupts, so on_llm_error
        never runs and its CHAT_MODEL span stays open. mlflow holds a trace's
        info (the trace_metadata row, its tags, sizeStats) until every span
        has ended, so the cut turn got none at all. Only model spans:
        the graph's own spans, and a tool still running in its thread, end by
        themselves after the root, and mlflow then writes the trace.
        """
        from mlflow.entities import SpanStatus, SpanStatusCode, SpanType
        from mlflow.tracing.trace_manager import InMemoryTraceManager

        with InMemoryTraceManager.get_instance().get_trace(trace_id) as trace:
            spans = list(trace.span_dict.values()) if trace is not None else []
        cut = [
            s
            for s in spans
            if s.end_time_ns is None
            and s.span_type in (SpanType.CHAT_MODEL, SpanType.LLM)
        ]
        for s in cut:
            s.end(status=SpanStatus(SpanStatusCode.ERROR, "turn_cancelled"))
        return len(cut)

    async def run(self, input):
        import asyncio

        import mlflow as _mlflow

        thread_id = getattr(input, "thread_id", None) or "unknown"
        # Pin this conversation to one gateway destination for prefix-cache
        # reuse + a consistent model across turns. Set here (the async task that
        # calls the graph) so the async httpx auth hook sees it on every LLM
        # call. "unknown" is fine — a stable-per-conversation key is all the
        # gateway's rendezvous hashing needs.
        set_llm_session_id(thread_id)
        # The reviewer-app proxy names the user in forwardedProps.user_email,
        # because Databricks Apps app-to-app calls overwrite `x-forwarded-email`
        # with the calling app's SP UUID. That body email is believed only when
        # the proxy forwarded the reviewer app's SP as the caller. Any other
        # caller runs as the person the proxy forwarded, whatever its body says
        # (services/thread_owner.chat_user_email).
        fp = getattr(input, "forwarded_props", None) or {}
        # No subgraph streaming. The graph has no subgraphs, and with
        # subgraphs=True (ag_ui_langgraph's default) a client disconnect, which
        # Starlette delivers through an anyio cancel scope, leaves the in-flight
        # model call running to its end after the run is gone. Set here,
        # so the per-tier agents get it too; the relay never sends it.
        if isinstance(fp, dict):
            fp = {**fp, "stream_subgraphs": False}
            input = input.model_copy(update={"forwarded_props": fp})
        fp_email = fp.get("user_email") if isinstance(fp, dict) else None
        from services.thread_owner import (
            MISMATCH as _MISMATCH,
            chat_user_email,
            thread_has_other_owner,
        )

        caller_is_reviewer = _agui_caller_is_reviewer.get()
        forwarded = _agui_user_email.get()
        resolved_email, email_source = chat_user_email(
            fp_email, caller_is_reviewer, forwarded if "@" in forwarded else None
        )
        if email_source == _MISMATCH:
            logger.warning(
                "AG-UI run: ignored a forwardedProps user_email that differs from "
                "the forwarded caller (thread_id=%s)",
                thread_id,
            )
        user_email = resolved_email or "unknown"
        if not caller_is_reviewer and thread_id != "unknown":
            # The reviewer app checks the conversation's owner before it relays
            # a run; a direct caller gets the same check here.
            other = await asyncio.to_thread(
                thread_has_other_owner, get_db, thread_id, resolved_email
            )
            if other is not False:
                from ag_ui.core import RunErrorEvent

                logger.warning(
                    "AG-UI run refused for thread_id=%s user=%s: %s",
                    thread_id,
                    user_email,
                    "owner lookup failed" if other is None else "another owner",
                )
                yield RunErrorEvent(
                    message=(
                        "could not check the conversation's owner"
                        if other is None
                        else "conversation not found"
                    ),
                    code="owner_check_failed" if other is None else "thread_not_found",
                )
                return
        # The in-document reviewer assistant injects the open document id via
        # forwardedProps.document_id. Park it (and the resolved user_email) in
        # the tools' contextvars so the reviewer-action + memory tools are
        # scoped to the right document and reviewer. Setting these BEFORE the
        # graph runs is what lets the sync tools (run in an executor thread by
        # LangChain, which copies the context) read them. The legacy /responses
        # path sets set_authorized_user_email itself; the AG-UI path did not,
        # so this also closes that gap for the memory tools.
        fp_document_id = fp.get("document_id") if isinstance(fp, dict) else None
        set_authorized_user_email(user_email)
        set_active_document_id(fp_document_id)

        user_text = _extract_latest_user_text(input)

        assistant_text_parts: list[str] = []
        from agent.finish import TRACE_TAG, UNKNOWN, AguiFinishGuard

        with _mlflow.start_span(name="agent_turn_agui", span_type="CHAIN") as span:
            # Routing runs inside the turn's span, so the classifier's model call
            # is a child of agent_turn_agui. It used to run first and root a
            # trace of its own, which the scheduled scorers then assessed.
            routing_tier, routing_source, requested, inner_agent = (
                await self._resolve_routing(thread_id, user_text, fp)
            )
            # Reads how the agent's last model call ended and, when it was cut
            # short or gave no answer, adds a notice message before RUN_FINISHED
            # . The cap is the one this run's graph was built with: the
            # tier's, or the unrouted one for the default graph.
            try:
                from agent.routing import tier_llm_limits

                run_cap = tier_llm_limits(
                    routing_tier if inner_agent is not None else None
                )[0]
            except Exception:
                run_cap = None
            finish_guard = AguiFinishGuard(cap=run_cap)

            # session.thread_id / session.user_email tags + matching
            # metadata — exact same shape as the legacy /responses path
            # so MLflow UI filters and Scheduled Scorer queries work
            # identically on AG-UI traces.
            try:
                set_session_context(thread_id=thread_id, user_email=user_email)
            except Exception as e:
                logger.debug("set_session_context (AG-UI) failed: %s", e)

            # Inputs: canonical chat-completion shape. parse_inputs_to_str
            # in MLflow's trace_utils recognizes `messages` and returns a
            # clean string — what the Scheduled Scorers consume.
            # `guidelines_context` is a top-level inputs key for the
            # Databricks Guidelines scorer.
            try:
                span.set_inputs(
                    {
                        "messages": [{"role": "user", "content": user_text}],
                        "guidelines_context": "",
                    }
                )
            except Exception as e:
                logger.debug("span.set_inputs (AG-UI) failed: %s", e)

            # Pre-stream preview so the trace appears in the UI even if
            # the run errors out before producing any assistant text.
            try:
                _mlflow.update_current_trace(request_preview=user_text[:200])
            except Exception:
                pass

            # Tag the routing decision so it is OBSERVABLE (measurable savings,
            # and a router stuck on default_on_error surfaces in traces/alerts).
            if routing_source is not None:
                try:
                    from agent.routing import high_risk_kind as _cue_kind

                    span.set_attributes(
                        {
                            "routing.tier": routing_tier or "",
                            "routing.source": routing_source,
                            # The complexity-vs-stakes axis, kept separately from
                            # `source`. When an explicit selection is escalated the
                            # source becomes user_override_escalated and would
                            # otherwise LOSE which cue drove it — and that split is
                            # the whole reason high_risk_kind distinguishes them.
                            "routing.cue": _cue_kind(user_text) or "",
                            # What the reviewer asked for, so "how often is the
                            # selector overridden" and "what do reviewers pick" are
                            # answerable in SQL rather than by inference.
                            "routing.requested": requested or "",
                        }
                    )
                except Exception:
                    pass

            try:
                # Stream from the per-tier instance when routing resolved one;
                # else the default graph via super().run(). Never mutate
                # self.graph (shared across concurrent conversations).
                _event_source = (
                    inner_agent.run(input)
                    if inner_agent is not None
                    else super().run(input)
                )
                async for event in _event_source:
                    # Accumulate assistant text deltas for set_outputs at
                    # the end. ag_ui_langgraph yields typed Pydantic
                    # events; access by attribute, fall back to dict.
                    try:
                        et = getattr(event, "type", None)
                        if et is None and isinstance(event, dict):
                            et = event.get("type")
                        if et == "TEXT_MESSAGE_CONTENT":
                            delta = getattr(event, "delta", None)
                            if delta is None and isinstance(event, dict):
                                delta = event.get("delta")
                            if delta:
                                assistant_text_parts.append(delta)
                    except Exception:
                        pass
                    try:
                        extra_events = finish_guard.extra_events(event)
                    except Exception as e:
                        logger.warning("AG-UI finish guard failed: %s", e)
                        extra_events = []
                    for extra in extra_events:
                        yield extra
                    yield event

                finish_reason = finish_guard.reason or UNKNOWN
                try:
                    span.set_attributes({TRACE_TAG: finish_reason})
                    _mlflow.update_current_trace(tags={TRACE_TAG: finish_reason})
                except Exception as e:
                    logger.debug("finish_reason tag (AG-UI) failed: %s", e)
                if finish_guard.notice_sent:
                    logger.warning(
                        "AG-UI turn ended without a full answer (finish_reason=%s, "
                        "text_streamed=%s, tier=%s, cap=%s); notice sent",
                        finish_reason,
                        finish_guard.streamed_text,
                        routing_tier or "-",
                        run_cap,
                    )

                final_text = "".join(assistant_text_parts).strip()
                if final_text:
                    try:
                        span.set_outputs(
                            {"messages": [{"role": "assistant", "content": final_text}]}
                        )
                    except Exception as e:
                        logger.debug("span.set_outputs (AG-UI) failed: %s", e)
                    try:
                        _mlflow.update_current_trace(response_preview=final_text[:200])
                    except Exception:
                        pass
            except asyncio.CancelledError:
                # A cut turn: the client went away (a /chat conversation change,
                # the pane unmounting, an idle cut) or the app is stopping.
                # CancelledError isn't an Exception, so the handler below misses
                # it and the code after the loop never runs: untagged, the trace
                # read as an OK turn with no answer. Tag, then re-raise.
                try:
                    span.set_attributes({TRACE_TAG: "turn_cancelled"})
                    _mlflow.update_current_trace(tags={TRACE_TAG: "turn_cancelled"})
                except Exception:
                    pass
                try:
                    self._end_cut_model_spans(span.trace_id)
                except Exception:
                    pass
                raise
            except Exception as e:
                try:
                    _mlflow.update_current_trace(
                        tags={"error": "true", "error_type": type(e).__name__}
                    )
                except Exception:
                    pass
                raise


# Build the AG-UI graph at module import. `get_agui_graph()` resolves
# the active prompt via `mlflow.genai.load_prompt(...)` and may emit
# autolog spans during ChatOpenAI construction — both would otherwise
# show up as orphan root traces in the experiment. Suppress tracing
# while the boot-time graph is being assembled; per-turn tracing is
# unaffected (autolog is re-enabled by the context manager on exit).
from services.tracing import tracing_disabled as _boot_tracing_disabled

with _boot_tracing_disabled():
    _agui_graph_at_boot = get_agui_graph()

    # Complexity-tiered routing (AG-UI): pre-compile ONE graph per tier at boot
    # and wrap each in its own PLAIN LangGraphAgent. The dispatcher
    # (_TracedAGUIAgent) picks one per conversation and delegates streaming to
    # it — tracing happens once in the dispatcher, so the inner agents stay
    # plain. Off → single graph, byte-for-byte today.
    _agui_tier_agents = None
    try:
        from config import settings as _boot_settings

        if _boot_settings.routing_enabled:
            from agent.routing import tier_llm_limits, tier_to_endpoint_effort

            _agui_tier_agents = {}
            for _tier in ("low", "med", "high"):
                _ep, _eff = tier_to_endpoint_effort(_tier)
                _cap, _timeout_s = tier_llm_limits(_tier)
                # The cap and timeout are in the key: two tiers that share an
                # endpoint and effort but not limits need separate graphs.
                _g = get_agui_graph(
                    llm_endpoint=_ep,
                    reasoning_effort=_eff,
                    max_tokens=_cap,
                    llm_timeout_s=_timeout_s,
                    cache_key=f"{_ep or 'blend'}|{_eff}|{_cap}|{_timeout_s:g}",
                )
                _agui_tier_agents[_tier] = LangGraphAgent(
                    name="lakercm_agent",
                    description=("LakeRCM medical document intelligence assistant."),
                    graph=_g,
                )
            _distinct = len({id(a.graph) for a in _agui_tier_agents.values()})
            logger.info(
                "AG-UI complexity routing enabled: %d distinct tier graph(s)",
                _distinct,
            )
            _ROUTING_BOOT.update(
                enabled=True,
                # Overwrite the "not initialized" default. Leaving it produced a
                # live /health of {"enabled": true, "reason": "not initialized"},
                # which reads as a contradiction and cost real time to discount.
                reason="ok",
                tiers=sorted(_agui_tier_agents),
                distinct_graphs=_distinct,
            )
        else:
            _ROUTING_BOOT.update(enabled=False, reason="LLM_ROUTING_ENABLED is false")
    except Exception as e:
        logger.warning("AG-UI tier-graph setup failed; using single graph: %s", e)
        _agui_tier_agents = None
        # Recorded, not just logged. This except swallows a real outage: the
        # selector keeps rendering and the client keeps sending agent_tier, but
        # the server ignores it, and the ONLY external symptom is the ABSENCE of
        # a routing_marker event — which is invisible unless you diff an SSE
        # stream. A dev chasing a dead tier selector needs one request, not a
        # boot log that has already rotated.
        _ROUTING_BOOT.update(enabled=False, reason=f"tier-graph setup failed: {e}")

add_langgraph_fastapi_endpoint(
    app=app,
    agent=_TracedAGUIAgent(
        name="lakercm_agent",
        description="LakeRCM medical document intelligence assistant.",
        graph=_agui_graph_at_boot,
        tier_agents=_agui_tier_agents,
    ),
    path="/copilotkit",
)
logger.info("Mounted AG-UI endpoint at /copilotkit")


@app.get("/feedback")
async def get_feedback(trace_ids: str, request: Request):
    """Return the latest user_satisfaction Assessment value per trace_id.

    Query string:
        trace_ids = comma-separated list of trace_ids (URL-encoded if they
        contain `:` or `/` — they often do for UC-backed traces).

    Response:
        {"<trace_id>": true | false | null, ...}

    Used by the reviewer app on conversation history load so the thumbs
    selected state survives reload. We pull the assessments from the trace
    rather than maintaining a parallel index — the UC trace tables are the
    source of truth.
    """
    from mlflow import MlflowClient

    _raw_email = (
        request.headers.get("x-forwarded-email")
        or request.headers.get("x-forwarded-preferred-username")
        or request.headers.get("x-forwarded-user")
        or ""
    )
    user_email = _raw_email if "@" in _raw_email else None

    raw_ids = [t for t in (trace_ids or "").split(",") if t.strip()]
    if not raw_ids:
        return {}

    client = MlflowClient()
    out: dict = {}
    for trace_id in raw_ids:
        try:
            trace = client.get_trace(trace_id, display=False)
        except Exception:
            out[trace_id] = None
            continue

        assessments = list(getattr(trace.info, "assessments", None) or [])
        # Filter to user_satisfaction Assessments authored by this user (if known)
        # so a reviewer doesn't see another reviewer's feedback as their own.
        candidates = []
        for a in assessments:
            if getattr(a, "name", None) != "user_satisfaction":
                continue
            source = getattr(a, "source", None)
            source_id = getattr(source, "source_id", None) if source else None
            if user_email and source_id and source_id != user_email:
                continue
            candidates.append(a)

        if not candidates:
            out[trace_id] = None
            continue

        # Latest wins. Use create_time_ms / created_at if present, else last.
        def _ts(a):
            return (
                getattr(a, "create_time_ms", None)
                or getattr(a, "created_at", None)
                or 0
            )

        latest = max(candidates, key=_ts)
        feedback_obj = getattr(latest, "feedback", None)
        value = getattr(feedback_obj, "value", None) if feedback_obj else None
        out[trace_id] = bool(value) if isinstance(value, bool) else None

    return out


@app.post("/feedback")
async def feedback(request: Request):
    """Attach user feedback to an MLflow trace as an Assessment.

    Request body:
        {
            "trace_id": "tr-...",
            "value": true | false,
            "rationale": "optional comment",
            "name": "user_satisfaction" (optional)
        }

    Feedback is bound to the trace produced by the originating /responses call
    (the UI captured the trace_id from the SSE stream).

    The client gets the trace id before the trace is exported, so a thumbs-up
    right at the end of a turn can find no trace yet. The write is retried on
    trace-not-found only, for 10 s in total, each call bounded by the budget
    left as its own HTTP timeout; past that the answer is a 503 with
    Retry-After and fixed text (services/trace_feedback.py).

    Owner check first (services/trace_owner.py): the feedback is for the
    JSON body's `user_email` when the caller is the reviewer app's SP
    (REVIEWER_SP_CLIENT_ID), or else the caller's own forwarded email when it is
    a person, and that email must have the trace on one of its rows in
    public.conversations. An unknown trace and someone else's both get the same
    404, and a trace id that couldn't be stored (not a string, longer than 128)
    gets it without a query; any other caller is a 404 too. An owner lookup
    that fails or runs out of time is a 503. Nothing is written in any of these
    cases. The check runs before the no-op shortcut, so the answer for any
    trace id depends on its owner first. The reviewer app checks before
    relaying; this is the agent's second line. An owned feedback is logged with
    the check's result in the assessment's metadata.
    """
    from services import trace_feedback, trace_owner

    # The one deadline (WAIT_S) runs from here, through the owner check and
    # every step of the write.
    started = trace_feedback.now()
    body = await request.json()
    trace_id = body.get("trace_id")
    value = body.get("value")
    if not trace_id or value is None:
        return {"status": "error", "detail": "trace_id and value are required"}

    # Before the try below: its except turns every exception into a 200.
    owner = await trace_owner.check(
        get_db,
        request.headers,
        body,
        trace_id,
        time_left_s=started + trace_feedback.WAIT_S - trace_feedback.now(),
    )
    if not owner.owned:
        logger.warning(
            "feedback refused trace_id=%.160r user=%s (from %s): %s",
            trace_id,
            owner.email or "unknown",
            owner.email_source,
            owner.status,
        )
        if owner.status == trace_owner.LOOKUP_FAILED:
            raise HTTPException(
                status_code=503, detail=trace_owner.LOOKUP_FAILED_DETAIL
            )
        raise HTTPException(status_code=404, detail=trace_owner.NOT_FOUND_DETAIL)
    # Databricks Apps app-to-app calls overwrite `x-forwarded-email` with the
    # calling app's SP UUID, so the reviewer app names its user in the body;
    # the check above believed that body only from the reviewer app's SP.
    user_email = owner.email

    try:
        if trace_feedback.is_no_op_trace(trace_id):
            # Tracing was off for that turn: nothing to attach it to, as before.
            return {"status": "ok"}
        path, query, payload = trace_feedback.feedback_request(
            trace_id,
            name=body.get("name", "user_satisfaction"),
            value=bool(value),
            rationale=body.get("rationale"),
            source_id=user_email,
            metadata=owner.metadata(),
        )
        outcome = await trace_feedback.record_when_exported(
            lambda attempt: trace_feedback.post_feedback(path, query, payload, attempt),
            trace_id,
            started=started,
        )
        if not outcome.recorded:
            return trace_feedback.trace_pending_response(outcome)
        return {"status": "ok"}
    except Exception:
        logger.exception("feedback: log_feedback failed for trace_id=%r", trace_id)
        return {"status": "error", "detail": FEEDBACK_FAILED_DETAIL}


@app.delete("/threads/{thread_id}")
async def delete_thread_endpoint(thread_id: str, request: Request):
    """Remove all checkpointer state for a conversation (thread_id).

    Called by the reviewer app as part of cascade-delete when a user deletes
    a conversation. Long-term memories in public.store are user-scoped, not
    conversation-scoped, and are intentionally preserved.

    Owner check first: the owner's email is the JSON body's
    `user_email` when the caller is the reviewer app's SP (REVIEWER_SP_CLIENT_ID),
    or else the caller's own forwarded email when it is a person. The thread is
    deleted only when that email owns its rows in public.conversations and no
    other user has any. Anything else (another app principal, no identity, a
    person naming someone else) is a 404 and nothing is deleted; an owner
    lookup that fails is a 503. The reviewer app checks ownership before
    calling; this is the agent's second line.

    Idempotent for the owner: a thread with rows but no checkpointer state
    returns 200 (the checkpointer delete is a no-op).

    No MLflow span is opened here: thread deletes are admin/cleanup
    activity, not user agent turns, and a per-delete trace is
    operational noise (it gets sampled by scheduled scorers that have
    no useful request/response to score). The DELETE keeps its log
    lines for observability.
    """
    if not thread_id or len(thread_id) > 64:
        raise HTTPException(status_code=400, detail="invalid thread_id")

    from services.thread_owner import (
        LOOKUP_FAILED,
        OWNED,
        requested_owner_email,
        reviewer_sp_client_id,
        thread_owner_status,
    )

    try:
        body = await request.json()
    except Exception:
        body = None
    reviewer_sp = reviewer_sp_client_id()
    user_email, email_source = requested_owner_email(request.headers, body, reviewer_sp)
    logger.info(
        "thread_delete request thread_id=%s user=%s (from %s)",
        thread_id,
        user_email or "unknown",
        email_source,
    )
    owner = thread_owner_status(get_db(), thread_id, user_email, email_source)
    if owner != OWNED:
        # The forwarded identity is logged so a reviewer app the agent doesn't
        # recognize (REVIEWER_SP_CLIENT_ID unset, or the proxy carrying its SP
        # elsewhere) shows up as such, not as a silent 404.
        logger.warning(
            "thread_delete refused thread_id=%s user=%s: %s (forwarded "
            "email=%r preferred=%r user=%r; reviewer SP configured: %s)",
            thread_id,
            user_email or "unknown",
            owner,
            (request.headers.get("x-forwarded-email") or "")[:64],
            (request.headers.get("x-forwarded-preferred-username") or "")[:64],
            (request.headers.get("x-forwarded-user") or "")[:64],
            bool(reviewer_sp),
        )
        if owner == LOOKUP_FAILED:
            raise HTTPException(
                status_code=503, detail="could not check the thread's owner"
            )
        raise HTTPException(status_code=404, detail="thread not found")

    try:
        result = delete_checkpointer_thread(thread_id)
        return {
            "status": "ok",
            "checkpointer": result,
            "memory": "skipped",
            "thread_id": thread_id,
        }
    except Exception:
        logger.exception("thread_delete failed thread_id=%s", thread_id)
        raise HTTPException(status_code=500, detail=THREAD_DELETE_FAILED_DETAIL)


@app.post("/responses")
async def responses(request: Request):
    """Stream agent response as Server-Sent Events.

    Request body:
        {
            "messages": [{"role": "user", "content": "..."}],
            "user_context": {"user_email": "reviewer@example.com"}
        }

    SSE events emitted:
        {"type": "thinking", "content": "..."}
        {"type": "tool_call", "tool": "...", "input": {...}, "status": "running"}
        {"type": "tool_result", "tool": "...", "output_preview": "...", "status": "completed"}
        {"type": "token", "content": "..."}
        {"type": "done"}
    """
    body = await request.json()

    # Extract messages
    messages = body.get("messages") or body.get("input") or []
    conversation_id = body.get("conversation_id")

    # Who the turn runs as. The reviewer app relays for the signed-in reviewer
    # and names them in user_context.user_email, which is believed only when the
    # Apps proxy forwarded the reviewer app's SP as the caller. Anyone else runs
    # as the person the proxy forwarded (services/thread_owner.chat_user_email).
    import asyncio

    from services.thread_owner import (
        MISMATCH,
        caller_is_reviewer_app,
        chat_user_email,
        forwarded_person_email,
        reviewer_sp_client_id,
        thread_has_other_owner,
    )

    user_context_body = body.get("user_context") or {}
    caller_is_reviewer = caller_is_reviewer_app(
        request.headers, reviewer_sp_client_id()
    )
    resolved_email, email_source = chat_user_email(
        (
            user_context_body.get("user_email")
            if isinstance(user_context_body, dict)
            else None
        ),
        caller_is_reviewer,
        forwarded_person_email(request.headers),
    )
    if email_source == MISMATCH:
        logger.warning(
            "responses: ignored a user_context.user_email that differs from the "
            "forwarded caller"
        )
    if not caller_is_reviewer and conversation_id:
        # The reviewer app checks the conversation's owner before it relays a
        # turn; a direct caller gets the same check here.
        other = await asyncio.to_thread(
            thread_has_other_owner, get_db, str(conversation_id), resolved_email
        )
        if other is None:
            raise HTTPException(
                status_code=503, detail="could not check the conversation's owner"
            )
        if other:
            raise HTTPException(status_code=404, detail="conversation not found")
    server_user = get_user_for_email(resolved_email or "")
    user_context = {
        "user_email": server_user["user_email"],
        "display_name": server_user.get("display_name", "Reviewer"),
        "first_name": server_user.get("first_name", "there"),
        "role": server_user.get("role", "Reviewer"),
    }

    # With a PostgresSaver checkpointer, the agent persists message history
    # itself under thread_id=conversation_id. We only need to pass the NEW
    # user turn — LangGraph's add_messages reducer appends it to whatever
    # state the checkpointer already holds. This avoids duplicating the
    # reviewer app's replay of the full transcript into LangGraph state.
    latest_user_content = ""
    for msg in messages:
        if isinstance(msg, dict) and msg.get("role") == "user":
            latest_user_content = msg.get("content", "")

    if not latest_user_content:

        async def empty():
            yield f"data: {json.dumps({'type': 'token', 'content': 'Please send a message to get started.'})}\n\n"
            yield f"data: {json.dumps({'type': 'done'})}\n\n"

        return StreamingResponse(empty(), media_type="text/event-stream")

    req_id = str(uuid4())[:8]
    thread_id = conversation_id or str(uuid4())
    log_extra = {"req_id": req_id, "thread_id": thread_id}
    turn_start = time.monotonic()

    logger.info(
        "agent_turn_start user=%s message_chars=%d",
        user_context["user_email"],
        len(latest_user_content),
        extra=log_extra,
    )

    async def event_stream():
        # Emit thinking indicator — land this before any risky setup so the UI
        # always shows activity, even if the subsequent block fails.
        yield f"data: {json.dumps({'type': 'thinking', 'content': 'Searching document records...', 'req_id': req_id})}\n\n"

        try:
            import asyncio
            import mlflow

            # Set thread-local user email for audit + build agent. Moved inside
            # the try block so failures here (missing state schema keys, bad
            # LLM endpoint, etc.) surface as {type:error} events instead of
            # tearing down the chunked HTTP stream mid-flight.
            set_authorized_user_email(user_context["user_email"])

            # Complexity-tiered routing: resolve + pin this conversation's tier,
            # then point the agent at that tier's model service + reasoning
            # effort. Feature-flagged — when OFF, endpoint/effort stay None and
            # create_agent is byte-for-byte today's call. A resolution failure
            # falls through to the default (blend) rather than breaking the turn.
            from config import settings as _settings

            routing_tier = None
            routing_source = None
            _tier_endpoint = None
            _tier_effort = None
            # None → create_agent's unrouted limits (routing off, or a tier that
            # didn't resolve, both of which run at LLM_EFFORT).
            _tier_max_tokens = None
            _tier_timeout_s = None
            _requested = None
            _routing_ms = None
            if _settings.routing_enabled:
                try:
                    from agent.routing import (
                        normalize_requested_tier,
                        resolve_tier,
                        set_routing_decision,
                        tier_llm_limits,
                        tier_to_endpoint_effort,
                    )

                    # Parity with the AG-UI path. This endpoint takes a JSON body
                    # rather than forwardedProps, so the selection arrives in
                    # user_context — no client uses it today, but leaving the two
                    # paths with different routing behavior is how they drift.
                    _requested = normalize_requested_tier(
                        (user_context or {}).get("agent_tier")
                        if isinstance(user_context, dict)
                        else None
                    )
                    # The turn's agent_turn span opens later, in the worker
                    # thread, so the classifier's model call can't nest under
                    # it here. Untraced, scoped to this call (a ContextVar, not
                    # the process-wide switch services.tracing uses at boot), it
                    # no longer roots a trace of its own that the scheduled
                    # scorers assess. Its tier and time go on agent_turn.
                    _routing_started = time.monotonic()
                    with mlflow.tracing.context(enabled=False):
                        routing_tier, routing_source = await resolve_tier(
                            thread_id, latest_user_content, requested=_requested
                        )
                    _routing_ms = int((time.monotonic() - _routing_started) * 1000)
                    set_routing_decision(routing_tier, routing_source)
                    _tier_endpoint, _tier_effort = tier_to_endpoint_effort(routing_tier)
                    _tier_max_tokens, _tier_timeout_s = tier_llm_limits(routing_tier)
                    logger.info(
                        "routing tier=%s source=%s endpoint=%s effort=%s "
                        "max_tokens=%s timeout_s=%s",
                        routing_tier,
                        routing_source,
                        _tier_endpoint or "(blend)",
                        _tier_effort,
                        _tier_max_tokens,
                        _tier_timeout_s,
                        extra=log_extra,
                    )
                except Exception as e:
                    logger.warning(
                        "tier routing failed; using default endpoint/effort: %s",
                        e,
                        extra=log_extra,
                    )
            agent, prompt_resolution = create_agent(
                user_context,
                thread_id=thread_id,
                llm_endpoint=_tier_endpoint,
                reasoning_effort=_tier_effort,
                max_tokens=_tier_max_tokens,
                llm_timeout_s=_tier_timeout_s,
            )
            # The cap this turn's calls run under, so the finish check can tell
            # "used the whole cap" from "stopped early" (agent/finish.py).
            if _tier_max_tokens is not None:
                _turn_cap = _tier_max_tokens
            else:
                from agent.routing import tier_llm_limits as _unrouted_limits

                _turn_cap = _unrouted_limits(None)[0]
            input_state = {"messages": [HumanMessage(content=latest_user_content)]}
            # recursion_limit caps the agent loop so a runaway plan (LLM
            # ignores tool result, re-calls same tool) fails fast at ~5
            # full agent-tool round-trips instead of accumulating 80+
            # messages and timing out with an empty error.
            config = {
                "configurable": {"thread_id": thread_id},
                "recursion_limit": int(
                    os.getenv("LAKERCM_AGENT_RECURSION_LIMIT", "12")
                ),
            }

            # Token-level streaming via LangChain callbacks.
            # We can't use agent.astream_events here because our checkpointer
            # is sync-only PostgresSaver and astream requires aget_tuple.
            # Instead, run agent.invoke in a background thread with a sync
            # callback handler that publishes LLM tokens + tool events to a
            # thread-safe queue. The SSE generator drains the queue as
            # events arrive.
            #
            # The mlflow.start_span("agent_turn") block lives INSIDE the
            # worker thread (not the main thread) — OpenTelemetry context is
            # thread-local, so autolog's child spans (LangGraph nodes, tools,
            # LLM calls) only nest under our root if the root opens on the
            # same thread agent.invoke runs on. This matches Databricks's
            # canonical Mosaic AI Agent pattern at
            # mlflow/genai/agent_server/server.py:313-330.
            import threading

            from agent.responses_stream import ResponsesStreamHandler

            _SENTINEL = object()

            # Model-call starts, tokens and tool events, on a queue the loop
            # below drains. Only the agent node's model calls start a call or
            # stream tokens (agent/responses_stream.py).
            handler = ResponsesStreamHandler()
            cb_config = {
                **config,
                "callbacks": [handler],
            }

            result_holder: dict = {}

            def _run_agent():
                # Pin this conversation to one gateway destination. MUST be set
                # HERE (inside the worker thread) — contextvars do not cross the
                # thread boundary from the request task, so the sync httpx auth
                # hook that runs on THIS thread only sees the session id if it's
                # set on this thread. thread_id is captured from the closure.
                set_llm_session_id(thread_id)
                # Open the agent_turn span IN the worker thread so
                # mlflow.langchain.autolog()'s spans (LangGraph nodes,
                # ToolNode, LLM calls) nest under it as children. If the
                # span opens on a different thread, OTel context isn't
                # shared and autolog produces a separate orphan trace.
                try:
                    with mlflow.start_span(
                        name="agent_turn", span_type="CHAIN"
                    ) as span:
                        # Trace-level metadata. Calls update_current_trace
                        # internally — must run while the span is active.
                        set_session_context(
                            thread_id=thread_id,
                            user_email=user_context["user_email"],
                        )
                        set_prompt_context(
                            name=prompt_resolution.name,
                            version=prompt_resolution.version,
                            alias_used=prompt_resolution.alias_used,
                        )

                        # Tag the routing decision so it is OBSERVABLE — a router
                        # stuck on the default tier (source=default_on_error) must
                        # surface in traces/alerts, never silently downgrade; and
                        # this is what makes the cost-savings measurable.
                        if routing_source is not None:
                            try:
                                from agent.routing import (
                                    high_risk_kind as _cue_kind,
                                )

                                span.set_attributes(
                                    {
                                        "routing.tier": routing_tier or "",
                                        "routing.source": routing_source,
                                        "routing.cue": _cue_kind(latest_user_content)
                                        or "",
                                        "routing.requested": _requested or "",
                                        # The untraced classifier call's time,
                                        # so the turn's trace still shows it.
                                        "routing.resolve_ms": (
                                            _routing_ms
                                            if _routing_ms is not None
                                            else -1
                                        ),
                                    }
                                )
                            except Exception:
                                pass

                        # Capture trace_id while the span is alive — emit
                        # back to main thread via result_holder.
                        try:
                            tid = (
                                getattr(span, "trace_id", None)
                                or getattr(span, "request_id", None)
                                or (
                                    mlflow.get_current_active_span().trace_id
                                    if mlflow.get_current_active_span()
                                    else None
                                )
                            )
                            if tid:
                                result_holder["trace_id"] = tid
                        except Exception:
                            pass

                        # Run the agent. autolog spans nest under agent_turn.
                        # One-shot retry on transient Lakebase connection errors
                        # — typical when Postgres rotates a pooled conn during
                        # autoscale/maintenance. The pool's check_connection
                        # should evict the bad conn before getconn() returns,
                        # so the second invoke gets a fresh handle.
                        try:
                            result_holder["result"] = agent.invoke(
                                input_state, cb_config
                            )
                        except (
                            psycopg.errors.AdminShutdown,
                            psycopg.OperationalError,
                        ) as conn_err:
                            logger.warning(
                                "transient_lakebase_conn_error retrying_once exc=%s msg=%s",
                                type(conn_err).__name__,
                                str(conn_err)[:200],
                                extra=log_extra,
                            )
                            try:
                                stats = get_db().get_pool().get_stats()
                                logger.warning(
                                    "pool_stats_pre_retry %s",
                                    stats,
                                    extra=log_extra,
                                )
                            except Exception:
                                pass
                            result_holder["result"] = agent.invoke(
                                input_state, cb_config
                            )

                        # Set request/response on the SAME span so the
                        # trace's inputs/outputs columns reflect the user
                        # prompt + the agent's final assistant text. Use
                        # canonical chat-completion shape — MLflow's
                        # parse_inputs_to_str / parse_outputs_to_str
                        # (trace_utils.py:586-631) recognize messages and
                        # return clean strings, which is what Databricks
                        # scheduled scorers (Safety, Correctness,
                        # RelevanceToQuery, Guidelines) consume.
                        # `guidelines_context` is preserved as a top-level
                        # inputs key for the Databricks Guidelines scorer.
                        try:
                            from agent.finish import final_answer_text

                            result_obj = result_holder.get("result") or {}
                            msgs = (
                                result_obj.get("messages", [])
                                if isinstance(result_obj, dict)
                                else []
                            )
                            # The last AI message's text. Its content is a list
                            # of blocks on the responses API, so a "last string
                            # content" pick recorded a tool result instead.
                            final_response_text = final_answer_text(msgs)
                            span.set_inputs(
                                {
                                    "messages": [
                                        {
                                            "role": "user",
                                            "content": latest_user_content,
                                        }
                                    ],
                                    "guidelines_context": "",
                                }
                            )
                            if final_response_text:
                                span.set_outputs(
                                    {
                                        "messages": [
                                            {
                                                "role": "assistant",
                                                "content": final_response_text,
                                            }
                                        ],
                                    }
                                )
                                try:
                                    mlflow.update_current_trace(
                                        request_preview=latest_user_content[:200],
                                        response_preview=final_response_text[:200],
                                    )
                                except Exception:
                                    pass
                        except Exception as _trace_io_err:
                            logger.warning(
                                "trace_io_update_skipped exc=%s",
                                _trace_io_err,
                                extra=log_extra,
                            )

                        # How the last model call ended, read from its
                        # response_metadata: a capped finish must never look
                        # like an empty "OK". Tagged on the trace, and
                        # read below to emit the error or notice.
                        try:
                            from agent.finish import (
                                TRACE_TAG,
                                UNKNOWN,
                                last_ai_finish_reason,
                            )

                            _result = result_holder.get("result") or {}
                            _reason = (
                                last_ai_finish_reason(
                                    _result.get("messages"), cap=_turn_cap
                                )
                                if isinstance(_result, dict)
                                else None
                            ) or UNKNOWN
                            result_holder["finish_reason"] = _reason
                            span.set_attributes({TRACE_TAG: _reason})
                            mlflow.update_current_trace(tags={TRACE_TAG: _reason})
                        except Exception as _finish_err:
                            logger.warning(
                                "finish_reason_tag_skipped exc=%s",
                                _finish_err,
                                extra=log_extra,
                            )
                except Exception as e:
                    result_holder["error"] = e
                finally:
                    handler.q.put(_SENTINEL)

            worker = threading.Thread(target=_run_agent, daemon=True)
            worker.start()

            from agent.finish import ResponsesText, finish_events

            # Answer text only. On the responses API a token is a list of
            # content blocks, and a reasoning block isn't text: it's not sent,
            # and it doesn't count as an answer (agent/finish.py).
            streamed = ResponsesText()
            loop = asyncio.get_event_loop()
            while True:
                item = await loop.run_in_executor(None, handler.q.get)
                if item is _SENTINEL:
                    break
                kind = item[0]
                if kind == "model_start":
                    streamed.model_started()
                elif kind == "token":
                    text = streamed.text(item[1])
                    if text:
                        yield (
                            f"data: "
                            f"{json.dumps({'type': 'token', 'content': text})}"
                            f"\n\n"
                        )
                elif kind == "tool_start":
                    # item = ("tool_start", name, input, run_id)
                    yield (
                        f"data: "
                        f"{json.dumps({'type': 'tool_call', 'tool': item[1], 'input': item[2], 'status': 'running', 'run_id': item[3]}, default=str)}"
                        f"\n\n"
                    )
                elif kind == "tool_end":
                    # item = ("tool_end", name, output, run_id, duration_ms)
                    yield (
                        f"data: "
                        f"{json.dumps({'type': 'tool_result', 'tool': item[1], 'output_preview': item[2], 'status': 'completed', 'run_id': item[3], 'duration_ms': item[4]})}"
                        f"\n\n"
                    )

            worker.join(timeout=5)

            # Emit trace event AFTER the worker has finished so we have the
            # trace_id captured from inside the span context. Frontend
            # stores trace_id on the assistant message and renders the
            # "View trace" link only when the tool card is expanded
            # post-stream — late emission is fine.
            trace_id = result_holder.get("trace_id")
            if trace_id:
                workspace_host = ""
                try:
                    from agent.graph import _resolve_host as _rh

                    workspace_host = _rh()
                except Exception:
                    pass
                experiment_id = ""
                try:
                    exp = mlflow.get_experiment_by_name(
                        os.getenv(
                            "MLFLOW_EXPERIMENT_NAME",
                            "/Shared/lakercm/agent-traces",
                        )
                    )
                    if exp is not None:
                        experiment_id = str(exp.experiment_id)
                except Exception:
                    pass
                yield f"data: {json.dumps({'type': 'trace', 'trace_id': trace_id, 'workspace_host': workspace_host, 'experiment_id': experiment_id})}\n\n"

            if "error" in result_holder:
                raise result_holder["error"]
            # Cut short, or no answer: an `error` if the final model call streamed
            # no text, else a notice after its text (agent/finish.py). Text a
            # tool step streamed earlier isn't the answer. Never a silent "done".
            closing_events = finish_events(
                result_holder.get("finish_reason"), streamed.final_call_text
            )
            for closing_event in closing_events:
                if closing_event["type"] == "error":
                    closing_event = {**closing_event, "req_id": req_id}
                yield f"data: {json.dumps(closing_event)}\n\n"
            if not streamed.any_text and not closing_events:
                yield (
                    f"data: "
                    f"{json.dumps({'type': 'token', 'content': 'I was unable to generate a response. Please try again.'})}"
                    f"\n\n"
                )

            latency_ms = int((time.monotonic() - turn_start) * 1000)
            try:
                result_obj = result_holder.get("result") or {}
                msgs = (
                    result_obj.get("messages", [])
                    if isinstance(result_obj, dict)
                    else []
                )
                new_msg_count = len(msgs)
                tool_call_count = sum(1 for m in msgs if getattr(m, "tool_calls", None))
            except Exception:
                new_msg_count = -1
                tool_call_count = -1
            from agent.finish import turn_status

            logger.info(
                "agent_turn_end status=%s latency_ms=%d total_msgs=%d tool_calls=%d "
                "finish_reason=%s trace_id=%s",
                turn_status(result_holder.get("finish_reason")),
                latency_ms,
                new_msg_count,
                tool_call_count,
                result_holder.get("finish_reason") or "-",
                result_holder.get("trace_id") or "-",
                extra=log_extra,
            )

        except Exception as exc:
            latency_ms = int((time.monotonic() - turn_start) * 1000)
            is_conn_blip = isinstance(
                exc, (psycopg.errors.AdminShutdown, psycopg.OperationalError)
            )
            logger.exception(
                "agent_turn_failed latency_ms=%d exc=%s is_conn_blip=%s",
                latency_ms,
                type(exc).__name__,
                is_conn_blip,
                extra=log_extra,
            )
            if is_conn_blip:
                try:
                    stats = get_db().get_pool().get_stats()
                    logger.warning(
                        "pool_stats_on_error %s",
                        stats,
                        extra=log_extra,
                    )
                except Exception:
                    pass
            try:
                import mlflow as _mlflow

                _mlflow.update_current_trace(
                    tags={"error": "true", "error_type": type(exc).__name__}
                )
            except Exception:
                pass
            # Recognize LangGraph recursion limit specifically so the user
            # sees actionable guidance instead of generic "something went
            # wrong" — this fires when the agent is looping on tool calls.
            if (
                "GraphRecursionError" in type(exc).__name__
                or "recursion" in str(exc).lower()
            ):
                friendly = (
                    "I couldn't complete that request — please rephrase or "
                    "try a narrower query."
                )
            elif is_conn_blip:
                friendly = "Database connection blipped — please retry."
            else:
                friendly = (
                    "Sorry, something went wrong. Try again or start a new "
                    "conversation."
                )
            yield (
                f"data: "
                f"{json.dumps({'type': 'error', 'content': friendly, 'retryable': True, 'req_id': req_id})}"
                f"\n\n"
            )

        yield f"data: {json.dumps({'type': 'done', 'req_id': req_id})}\n\n"
        yield "data: [DONE]\n\n"

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )
