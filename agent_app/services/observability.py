"""
MLflow 3 observability wiring for the LakeRCM agent.

Responsibilities:
- mlflow.langchain.autolog() at module import (covers LangGraph nodes, tools, LLM calls).
- Configure tracking URI + experiment on Databricks.
- Expose set_session_context() so each request can tag its root trace with
  session_id (thread_id) and user_id (user_email).
- Expose traced_sse_yield helper so streamed tokens stay attached to the
  root span instead of producing orphan traces.

Pitfall mitigations (per plan):
- Do NOT @mlflow.trace functions that are already auto-traced by the
  langchain integration — that creates duplicate spans.
- Tag values are capped at 250 chars and indexed; never put PII or large
  payloads in tags. Use metadata (immutable) for IDs, attributes for free-form.
- MLFLOW_ENABLE_ASYNC_TRACE_LOGGING=true prevents trace export from
  blocking request latency (set in app.yaml).
"""

from __future__ import annotations

import logging
import os
import time
from typing import Optional

import mlflow
from mlflow.entities import SpanType

from config import settings

logger = logging.getLogger(__name__)

_autolog_initialized = False

# What /health reports about tracing: state is ok, experiment_missing,
# lookup_failed or
# never_initialized. A no-op agent writes no trace rows, and the trace alerts
# read an empty table as OK, so this is the place a missing experiment shows.
_TRACING: dict = {"state": "never_initialized", "experiment_id": None, "name": None}
# Boot-time retries of a lookup that failed for another reason than "missing"
# (a 5xx, a timeout): init_tracing runs once, so without them one transient
# error would leave tracing off until a restart. 1 + 3 + 6 = 10 s.
LOOKUP_RETRY_DELAYS_S = (1.0, 3.0, 6.0)
# The answers that mean the experiment isn't there for this app's SP.
_MISSING_CODES = frozenset(
    {"RESOURCE_DOES_NOT_EXIST", "NOT_FOUND", "PERMISSION_DENIED"}
)
_sleep = time.sleep


def tracing_status() -> dict:
    """{state, experiment_id, name} for /health. No I/O."""
    return dict(_TRACING)


def _lookup_experiment(experiment_id: str, name: str):
    """(experiment, None) when it exists and is active, else (None, state).

    Never creates anything: mlflow.set_experiment(name) would create an
    UNLINKED experiment on a missing name, and the bundle's create of the
    linked one would then fail on that name.
    """
    from mlflow.exceptions import MlflowException

    for delay in (*LOOKUP_RETRY_DELAYS_S, None):
        try:
            if experiment_id:
                exp = mlflow.get_experiment(experiment_id)
            else:
                exp = mlflow.get_experiment_by_name(name)
        except MlflowException as e:
            if getattr(e, "error_code", None) in _MISSING_CODES:
                return None, "experiment_missing"
            error: Exception = e
        except Exception as e:  # noqa: BLE001 - a transient failure, retried
            error = e
        else:
            if exp is None or getattr(exp, "lifecycle_stage", "active") == "deleted":
                return None, "experiment_missing"
            return exp, None
        if delay is None:
            logger.error(
                "MLflow experiment lookup (id=%s name=%s) still failing after "
                "%d tries: %s. Tracing is OFF (no-op) until the app restarts.",
                experiment_id or "-",
                name,
                1 + len(LOOKUP_RETRY_DELAYS_S),
                error,
            )
            return None, "lookup_failed"
        logger.warning(
            "MLflow experiment lookup failed (%s); retrying in %.0f s", error, delay
        )
        _sleep(delay)


def init_tracing() -> None:
    """One-time MLflow tracing setup. Safe to call repeatedly.

    On Databricks the agent never creates its experiment. The mlflow bundle
    (CD) or bundles/slots/mlflow (a preview slot,
    deployed by factory_preview) creates it, linked to its Unity Catalog trace
    tables, before the app deploys. The agent resolves it:
      1. MLFLOW_EXPERIMENT_ID when it's an id (digits): the deploy passes the
         experiment's id, so nothing is looked up by name. The SP can't
         traverse /Users/<email>/ paths, which is why an id is preferred.
      2. MLFLOW_EXPERIMENT_NAME otherwise.
    Then mlflow.set_experiment(experiment_id=...), which never creates. If the
    experiment is missing or this app's SP can't read it, the agent logs an
    ERROR, skips set_active_model and autolog, and calls
    mlflow.tracing.disable(): every trace id is then MLFLOW_NO_OP_SPAN_TRACE_ID
    by design, and /health's `tracing.state` says why. Away from Databricks (a
    local tracking URI) it still sets the experiment by name, creating it.

    Once the experiment is set, mlflow.set_active_model(name=<UC model>)
    binds every trace to the registered model so traces have a stable
    UC entity to attribute to (`logged_model_id` filter in the Trace UI).
    """
    global _autolog_initialized
    if _autolog_initialized:
        return

    # Configure MLflow's supported OpenTelemetry dual-export path before any
    # trace starts. This keeps MLflow as the owner of the existing tracer/context
    # behavior and avoids installing a second independent OTel SDK in agent_app.
    for env_name, value in (
        (
            "MLFLOW_TRACE_ENABLE_OTLP_DUAL_EXPORT",
            settings.mlflow_trace_enable_otlp_dual_export,
        ),
        (
            "OTEL_EXPORTER_OTLP_TRACES_ENDPOINT",
            settings.otel_exporter_otlp_traces_endpoint,
        ),
        ("OTEL_SERVICE_NAME", settings.otel_service_name),
        ("OTEL_RESOURCE_ATTRIBUTES", settings.otel_resource_attributes),
    ):
        if value:
            os.environ[env_name] = str(value)

    tracking_uri = settings.mlflow_tracking_uri
    try:
        mlflow.set_tracking_uri(tracking_uri)
    except Exception as e:
        logger.warning("Failed to set MLflow tracking URI=%s: %s", tracking_uri, e)

    raw_id = (settings.mlflow_experiment_id or "").strip()
    # A deploy that couldn't resolve the id leaves a placeholder (PENDING):
    # fall back to the name rather than ask MLflow for that id.
    experiment_id = raw_id if raw_id.isdigit() else ""
    experiment_name = settings.mlflow_experiment_name
    if str(tracking_uri).startswith("databricks"):
        exp, missing = _lookup_experiment(experiment_id, experiment_name)
        if exp is None:
            if missing == "experiment_missing":
                logger.error(
                    "MLflow experiment %s is missing or not readable by this "
                    "app's SP. Tracing is OFF (no-op): the app never creates it. "
                    "The mlflow bundle (CD) or bundles/slots/mlflow (preview "
                    "slots) does, before the app deploys.",
                    f"id={experiment_id}" if experiment_id else experiment_name,
                )
            _TRACING.update(
                state=missing, experiment_id=experiment_id or None, name=experiment_name
            )
            try:
                mlflow.tracing.disable()
            except Exception as e:  # noqa: BLE001 - never break boot
                logger.warning("mlflow.tracing.disable() failed: %s", e)
            _autolog_initialized = True
            return
        try:
            mlflow.set_experiment(experiment_id=exp.experiment_id)
        except Exception as e:  # noqa: BLE001 - never break boot
            logger.error("Failed to set MLflow experiment %s: %s", exp.experiment_id, e)
            _TRACING.update(
                state="lookup_failed", experiment_id=exp.experiment_id, name=exp.name
            )
            # Same guard as the missing branch above: a raising
            # disable() must leave the agent up and untraced, not fail boot.
            try:
                mlflow.tracing.disable()
            except Exception as e:  # noqa: BLE001 - never break boot
                logger.warning("mlflow.tracing.disable() failed: %s", e)
            _autolog_initialized = True
            return
        _TRACING.update(state="ok", experiment_id=exp.experiment_id, name=exp.name)
        logger.info("MLflow experiment set (id=%s, %s)", exp.experiment_id, exp.name)
    else:
        try:
            if experiment_id:
                mlflow.set_experiment(experiment_id=experiment_id)
            else:
                mlflow.set_experiment(experiment_name)
            _TRACING.update(
                state="ok", experiment_id=experiment_id or None, name=experiment_name
            )
        except Exception as e:  # noqa: BLE001
            logger.warning("Failed to set MLflow experiment %s: %s", experiment_name, e)

    # Active LoggedModel — singleton per agent, lazy-created on first boot
    # under the active experiment, reused on every subsequent boot. Traces
    # auto-attribute via mlflow.search_traces(filter="logged_model_id=...").
    # Separate from the UC registered_model declared in resources/00_mlflow.yml,
    # which is a governance entity (not used for trace attribution).
    model_name = settings.mlflow_logged_model_name
    if model_name:
        try:
            active = mlflow.set_active_model(name=model_name)
            logger.info(
                "MLflow active model: %s (model_id=%s)",
                model_name,
                getattr(active, "model_id", "?"),
            )
        except Exception as e:
            logger.warning("mlflow.set_active_model(%s) failed: %s", model_name, e)
    else:
        logger.info("LAKERCM_LOGGED_MODEL_NAME not set — skipping set_active_model")

    try:
        mlflow.langchain.autolog()
        logger.info("mlflow.langchain.autolog() enabled")
    except Exception as e:
        logger.warning("mlflow.langchain.autolog() failed: %s", e)

    # Idempotent production scorer registration. Without this, adding a new
    # scorer to eval/scorer_set.py requires a manual notebook run before it
    # reaches prod. The SDK's register/start are idempotent; failures are
    # swallowed so they never break agent boot. Self-heals on
    # AtLeastOneUndeserializableScorerError (see eval/scorers.py).
    if not settings.skip_scorer_registration:
        try:
            from eval.scorers import register_scorers

            register_scorers()
            logger.info("Production scorers registered/refreshed")
        except Exception as e:
            logger.warning("register_scorers failed at boot (non-fatal): %s", e)

    _autolog_initialized = True


def set_session_context(
    thread_id: Optional[str],
    user_email: Optional[str],
    app_version: str = "1.0.0",
    graph_node: Optional[str] = None,
) -> None:
    """Attach session + user context to the active trace.

    Uses MLflow's reserved metadata keys (mlflow.trace.session / mlflow.trace.user)
    so the UI automatically groups turns of a conversation and filters by user.
    """
    metadata = {}
    if thread_id:
        metadata["mlflow.trace.session"] = thread_id
    if user_email:
        metadata["mlflow.trace.user"] = user_email

    tags = {"app_version": app_version}
    if graph_node:
        tags["graph_node"] = graph_node

    try:
        mlflow.update_current_trace(metadata=metadata, tags=tags)
    except Exception as e:
        # Never let observability break a user request
        logger.debug("update_current_trace failed: %s", e)


def set_prompt_context(name: str, version: int, alias_used: str) -> None:
    """Tag the active trace with the prompt that produced it.

    Tags (indexed, filterable in the Trace UI):
      - prompt_version
      - prompt_alias_used     ("champion" | "candidate" | ...)
    Metadata (immutable, full-fidelity):
      - prompt.name
      - prompt.version
      - prompt.alias_used
    """
    metadata = {
        "prompt.name": name,
        "prompt.version": str(version),
        "prompt.alias_used": alias_used,
    }
    tags = {
        "prompt_version": str(version),
        "prompt_alias_used": alias_used,
    }
    try:
        mlflow.update_current_trace(metadata=metadata, tags=tags)
    except Exception as e:
        logger.debug("set_prompt_context failed: %s", e)


__all__ = [
    "init_tracing",
    "tracing_status",
    "set_session_context",
    "set_prompt_context",
    "SpanType",
]
