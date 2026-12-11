"""Shared deploy primitives for LakeRCM.

Used by:
    scripts/deploy_all.py   — multi-bundle orchestrator (the deploy path)
    scripts/reset_demo.py   — destructive reset + redeploy (currently disabled)

What lives here:
    Config            — resolved view of a deploy target's variables
    load_config()     — calls `databricks bundle summary` to materialise it
    Runner            — wraps WorkspaceClient + bundle CLI for deploy steps

Auth: Runner relies on the ambient WorkspaceClient — either
DATABRICKS_HOST + DATABRICKS_TOKEN (static token, e.g. the exit-45
workaround) or DATABRICKS_CONFIG_PROFILE (set in ~/.lakercm/<target>.env).
"""

from __future__ import annotations

import json
import math
import os
import re
import subprocess
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path

import posixpath

from databricks.sdk import WorkspaceClient
from databricks.sdk.config import Config as _SdkConfig
from databricks.sdk.errors import NotFound
from databricks.sdk.service.catalog import PermissionsChange, Privilege, SecurableType
from databricks.sdk.service.iam import AccessControlRequest

import denials_demo

REPO_ROOT = Path(__file__).resolve().parent.parent
BUNDLES_ROOT = REPO_ROOT / "bundles"

if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
import bundle_plan  # noqa: E402
from genie_space_registry import MAIN_BUNDLE, spaces_for  # noqa: E402

# A `layer:<stem>` deploy step runs scripts/<stem>.py (Runner.run_layer_script).
LAYER_STEM = re.compile(r"^[a-z0-9_]+$")

# The MLflow experiments the bundle declares. Their PARENT folder has to exist
# before any of them can be created (see ensure_experiment_parents), and grants
# on them are scrubbed when an SP disappears (see scrub_orphan_grants).
MLFLOW_EXPERIMENT_PATHS: tuple[str, ...] = (
    "/Shared/lakercm/agent",  # legacy, declared-but-inert
    "/Shared/lakercm/agent-traces",  # retired live traces, inert
    "/Shared/lakercm/agent-eval",  # retired eval, inert
    "/Shared/lakercm/traces",  # live traces, linked to Unity Catalog
    "/Shared/lakercm/eval",  # eval / optimization, linked
)

# The mlflow bundle's experiment keys (bundles/mlflow/resources/mlflow.yml).
# The linked ones may be created once; the legacy ones never change. CD's
# mlflow deploy goes through Runner.guarded_experiment_deploy with these.
MLFLOW_LINKED_EXPERIMENT_KEYS: tuple[str, ...] = (
    "lakercm_traces_experiment",
    "lakercm_eval_experiment",
)
MLFLOW_LEGACY_EXPERIMENT_KEYS = frozenset(
    {
        "lakercm_agent_experiment",
        "lakercm_agent_traces_experiment",
        "lakercm_agent_eval_experiment",
    }
)
TRACE_DESTINATION_TAG = "mlflow.experiment.databricksTraceDestinationPath"
WAREHOUSE_TAG = "mlflow.monitoring.sqlWarehouseId"
TRACES_EXPERIMENT_ID_VAR = "BUNDLE_VAR_mlflow_traces_experiment_id"
# The apps bundle's agent_prompt step makes the agent's prompt
# resolve @champion, as the deployer, before the agent rolls. The name is the
# agent's default (agent/graph.py _prompt_name; no bundle sets
# LAKERCM_PROMPT_NAME), pinned by scripts/tests/test_agent_prompt_step.py.
AGENT_PROMPT_LEAF = "agent_system_prompt"
AGENT_PROMPT_SCRIPT = REPO_ROOT / "scripts" / "register_agent_prompt.py"

# The scheduled scorers. They aren't a bundle resource, so
# a one-time serverless run registers them, as the caller (CD's deployer SP),
# from the deploying commit's files. Its mlflow is the agent's own pin
# (test_scorer_monitor.py checks it against agent_app/requirements.txt), so the
# serialized scorers are the ones the agent's code defines.
MLFLOW_TRACES_KEY = "lakercm_traces_experiment"
MLFLOW_LEGACY_TRACES_KEY = "lakercm_agent_traces_experiment"
MONITOR_MLFLOW_PIN = "mlflow[databricks]==3.18.0"
# mlflow's Databricks scorer store imports databricks.agents to register, list
# and delete scheduled scorers ("The `databricks-agents` package is required
# to register scorers"): the agent's pin too.
MONITOR_AGENTS_PIN = "databricks-agents==1.12.0"
MONITOR_DEPENDENCIES = (MONITOR_MLFLOW_PIN, MONITOR_AGENTS_PIN)
MONITOR_ENVIRONMENT_VERSION = "4"
MONITOR_FILES = ("agent_app/eval/scorer_set.py", "agent_app/eval/register_monitor.py")
MONITOR_RESULT_PREFIX = "LAKERCM_MONITOR_RESULT "
MONITOR_TIMEOUT_S = 1200
# The names the alert SQL filters on (bundles/observability/resources/obs_alerts.yml).
# A slot's proof registers only these, at 1.0.
ALERT_SCORER_NAMES = (
    "safety",
    "retrieval_groundedness",
    "policy_citations_grounded",
    "no_scaffolding_leak",
    "no_raw_text_leak",
)
_APPLICATION_ID = re.compile(
    r"^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$"
)

# Bundles whose resources interpolate ${var.lakebase_pg_host}. Drift-corrected
# overrides have to be written into EVERY one of them: overrides are per-bundle
# (bundles/<key>/.databricks/bundle/<target>/), so writing only the lakebase
# bundle's copy left `--only apps` re-reading whatever the env file said. That
# shipped the apps a dead endpoint after the dev Lakebase project was replaced,
# and they answered 502 with "External authorization failed".
PG_HOST_CONSUMER_BUNDLES: tuple[str, ...] = ("lakebase", "apps", "jobs")

_UUID_RE = re.compile(
    r"^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$",
    re.IGNORECASE,
)


def _looks_like_uuid(s: str) -> bool:
    """Cheap predicate to limit the orphan scrub to UUID-shaped principals."""
    return bool(_UUID_RE.match(s or ""))


@dataclass
class Config:
    """Resolved view of a bundle target."""

    target: str
    project_id: str
    branch_id: str
    endpoint_id: str
    pg_host: str
    catalog: str
    schema: str
    reviewer_app_name: str
    agent_app_name: str
    reviewer_sp_client_id: str
    agent_sp_client_id: str
    checkpoint_role_name: str
    documents_pipeline_name: str
    analytics_pipeline_name: str
    input_volume: str
    output_volume: str
    # Resolved from the bundle like every field above, so a targets.yml
    # override reaches the provisioning scripts; an env-only read ignored it
    # (sixth review). Defaults mirror bundles/_shared/variables.yml and are
    # pinned to it by scripts/tests/test_deploy_lib.py.
    vector_search_endpoint: str = "lakercm-policy-endpoint"
    phi_reader_group: str = "lakercm-phi-readers"
    # The standard warehouse every post-deploy SQL step runs through (grants,
    # seeds, semantic and governance layers), and the read-only RT one that
    # serves the interactive reads. Lookup priming and reconcile key on these
    # resolved names too: they run on the foundation bundle's summary, which
    # declares no lookups and so resolves on a new workspace.
    app_warehouse_name: str = "lakercm_sql_warehouse"
    rt_warehouse_name: str = "lakercm_rt_warehouse"
    # The target's own checkpoint group; empty keeps checkpoint_role_name and
    # checkpoint_group_id as CI or the env file provide them.
    checkpoint_group_name: str = ""
    # The one OntoBricks app (UI/REST/GraphQL + mounted MCP). Resolved from the
    # bundle summary; the ontobricks bundle is dev-only, so this is "" for a
    # target that does not deploy it. The registry schema its build writes to.
    ontobricks_app_name: str = ""
    ontobricks_registry_schema: str = "ontobricks_registry"
    # The target's control-plane suffix ("" on prod, "_dev", "_staging"). The
    # MLflow experiments and the registered model carry it (bundles/mlflow/
    # resources/mlflow.yml), so the orphan scrub needs it to find this target's.
    name_suffix: str = ""
    # The target's schedule_pause_status (UNPAUSED on prod, PAUSED on dev and
    # staging). gate_trace_alerts unpauses the trace alerts only where this is
    # UNPAUSED. PAUSED when unresolved, not variables.yml's UNPAUSED: fail closed.
    schedule_pause_status: str = "PAUSED"
    # The agent's live-traces experiment, mlflow_experiment_path + name_suffix
    # the apps bundle's traces_experiment_id step resolves its id.
    traces_experiment_name: str = ""
    # The documents pipeline's auto-verify cutoff, which pending_queue_breakdown's
    # confidence columns use too. Deliberately NOT a copy of variables.yml's
    # default: blank when unresolved, and provision_semantic_layer refuses blank,
    # so the number lives in one place.
    auto_verdict_threshold: str = ""

    @property
    def branch_name(self) -> str:
        return f"projects/{self.project_id}/branches/{self.branch_id}"

    @property
    def endpoint_name(self) -> str:
        return f"{self.branch_name}/endpoints/{self.endpoint_id}"


def _bundle_summary(target: str, cwd: Path = REPO_ROOT) -> dict:
    """Call `databricks bundle summary -t <target> -o json` and parse.

    This is the canonical source of resolved bundle values — it merges
    variables.yml defaults, target-level overrides, BUNDLE_VAR_* env vars,
    and <cwd>/.databricks/bundle/<target>/variable-overrides.json the same way
    `databricks bundle deploy` does. `cwd` is the bundle root (defaults to the
    repo root for the legacy monolith; multi-bundle callers pass bundles/<key>).
    """
    proc = subprocess.run(
        ["databricks", "bundle", "summary", "-t", target, "-o", "json"],
        cwd=cwd,
        capture_output=True,
        text=True,
    )
    if proc.returncode != 0:
        sys.stderr.write(proc.stderr)
        raise RuntimeError(
            f"`databricks bundle summary -t {target}` failed (exit {proc.returncode}). "
            f"Required BUNDLE_VAR_* env vars likely missing — see AGENTS.md."
        )
    return json.loads(proc.stdout)


def _vars(summary: dict) -> dict[str, str]:
    """Pull resolved variable values out of a bundle summary."""
    out: dict[str, str] = {}
    for name, spec in (summary.get("variables") or {}).items():
        # `value` is the resolved string; `default` is the YAML default
        value = spec.get("value")
        if value is None:
            value = spec.get("default")
        if value is not None:
            out[name] = str(value)
    return out


def load_config(target: str, *, bundle_dir: Path = REPO_ROOT) -> Config:
    """Materialise a Config from the bundle summary for this target.

    `bundle_dir` is the directory holding the bundle's databricks.yml (repo
    root for the legacy monolith; bundles/<key> per-domain). Because every
    per-domain bundle includes the shared _shared/variables.yml superset, any
    bundle's summary resolves the full Config field set.
    """
    summary = _bundle_summary(target, bundle_dir)
    v = _vars(summary)

    def required(name: str) -> str:
        val = v.get(name, "")
        if val == "":
            raise RuntimeError(
                f"variable {name!r} is empty in target {target!r}. "
                f"Set BUNDLE_VAR_{name} or populate "
                f".databricks/bundle/{target}/variable-overrides.json."
            )
        return val

    catalog = required("catalog")
    schema = v.get("lakercm_schema", "lakercm")
    input_volume_name = v.get("documents_input_volume_name", "documents_input")
    output_volume_name = v.get("documents_output_volume_name", "documents_output")

    return Config(
        target=target,
        project_id=v.get("lakebase_project_id", "lakercm"),
        branch_id=v.get("lakebase_branch_id", "prod"),
        endpoint_id=v.get("lakebase_endpoint_id", "primary"),
        pg_host=v.get("lakebase_pg_host", ""),
        catalog=catalog,
        schema=schema,
        reviewer_app_name=v.get("app_name") or f"lakercm-{target}",
        agent_app_name=v.get("agent_app_name") or f"lakercm-agent-{target}",
        reviewer_sp_client_id=v.get("reviewer_sp_client_id", ""),
        agent_sp_client_id=v.get("agent_sp_client_id", ""),
        checkpoint_role_name=v.get("checkpoint_role_name", ""),
        documents_pipeline_name=(
            v.get("medical_documents_pipeline_name")
            or f"lakercm-documents-pipeline-{target}"
        ),
        analytics_pipeline_name=(
            v.get("analytics_pipeline_name") or f"lakercm-analytics-pipeline-{target}"
        ),
        input_volume=f"/Volumes/{catalog}/{schema}/{input_volume_name}",
        output_volume=f"/Volumes/{catalog}/{schema}/{output_volume_name}",
        vector_search_endpoint=(
            v.get("vector_search_endpoint") or Config.vector_search_endpoint
        ),
        phi_reader_group=v.get("phi_reader_group") or Config.phi_reader_group,
        app_warehouse_name=v.get("app_warehouse_name") or Config.app_warehouse_name,
        rt_warehouse_name=v.get("rt_warehouse_name") or Config.rt_warehouse_name,
        checkpoint_group_name=v.get("checkpoint_group_name", ""),
        ontobricks_app_name=(
            v.get("ontobricks_app_name") or f"lakercm-ontobricks-{target}"
        ),
        ontobricks_registry_schema=(
            v.get("ontobricks_registry_schema") or Config.ontobricks_registry_schema
        ),
        name_suffix=v.get("name_suffix", Config.name_suffix),
        schedule_pause_status=(
            v.get("schedule_pause_status") or Config.schedule_pause_status
        ),
        traces_experiment_name=(
            (v.get("mlflow_experiment_path") or "") + v.get("name_suffix", "")
            if v.get("mlflow_experiment_path")
            else ""
        ),
        auto_verdict_threshold=v.get("auto_verdict_threshold", ""),
    )


def state_root() -> Path | None:
    """Optional isolated local-state root (env LAKERCM_STATE_ROOT).

    When set, a deploy keeps its per-bundle Terraform/deployment state and its
    reconcile/pg-host/SP override writes UNDER this root instead of the default
    `bundles/<key>/.databricks/`. This lets a `prod` deploy that is routed to a
    DIFFERENT workspace (through LAKERCM_PROFILE) keep its state fully
    separate from — and never read or mutate — the existing `prod` state,
    even from the same working copy. Unset (the common case) == today's
    behavior exactly.

    The path is resolved to ABSOLUTE: apply_bundle_state_isolation() runs from
    the orchestrator CWD but the bundle CLI commands run from each bundle dir,
    so a relative LAKERCM_STATE_ROOT would otherwise resolve against two
    different CWDs and DATABRICKS_BUNDLE_TMP would point at the wrong place.
    """
    raw = os.environ.get("LAKERCM_STATE_ROOT", "").strip()
    return Path(raw).expanduser().resolve() if raw else None


def bundle_state_dir(bundle_dir: Path) -> Path:
    """Where THIS bundle's local state (cache + overrides) lives for this run.

    Default: the bundle's own dir (`bundles/<key>`), so the CLI writes
    `<bundle_dir>/.databricks/...` — unchanged. With LAKERCM_STATE_ROOT set:
    `<state_root>/<bundle_key>`, namespaced by the bundle dir's name so the 8
    bundles don't collide (DATABRICKS_BUNDLE_TMP is keyed by TARGET only, so a
    single flat value WOULD collide across bundles — verified).
    """
    root = state_root()
    return root / bundle_dir.name if root else bundle_dir


def apply_bundle_state_isolation(bundle_dir: Path) -> None:
    """Point the CLI's Terraform/deployment state cache at this bundle's
    isolated state dir when LAKERCM_STATE_ROOT is set (else no-op).

    DATABRICKS_BUNDLE_TMP relocates the state cache (deployment.json, terraform
    state, sync-snapshots) but NOT the auto-loaded variable-overrides.json read
    (the CLI always reads that from <bundleroot>/.databricks — verified). The
    override WRITES are separately redirected via overrides_path(); reads there
    don't matter because every override value (pg_host, SP UUIDs, reconciled
    ids) is re-derived live each run and env beats the file. Call once per
    bundle BEFORE its CLI invocations (summary/validate/deploy/run).
    """
    root = state_root()
    if root is None:
        return
    tmp = bundle_state_dir(bundle_dir) / "_tmp"
    tmp.mkdir(parents=True, exist_ok=True)
    os.environ["DATABRICKS_BUNDLE_TMP"] = str(tmp)


def overrides_path(target: str, *, bundle_dir: Path = REPO_ROOT) -> Path:
    """Path to the per-(bundle,target) variable-overrides.json.

    Default: under the bundle's own dir (`bundles/<key>/.databricks/...`), which
    is exactly where the CLI auto-loads it.

    When LAKERCM_STATE_ROOT is set, WRITES are redirected under the isolated
    root so an alternate-workspace `prod` deploy never mutates the serverless
    `prod` overrides file. IMPORTANT: the CLI does NOT auto-load overrides from
    the redirected location — only from `<bundleroot>/.databricks/...` (verified;
    DATABRICKS_BUNDLE_TMP relocates the state cache but not the override read).
    So under isolation the redirected file is a diagnostic / persistence artifact
    only, NOT a config input. This is intentional and harmless: every value it
    holds (lakebase_pg_host, SP UUIDs, reconciled ids) is re-derived live each
    run and exported as BUNDLE_VAR_* into the process, and env-var BUNDLE_VAR_*
    beats the auto-loaded file anyway — so effective config comes from the
    process env, never from reading this file back.
    """
    return (
        bundle_state_dir(bundle_dir)
        / ".databricks"
        / "bundle"
        / target
        / "variable-overrides.json"
    )


def write_override(
    target: str, name: str, value: str, *, bundle_dir: Path = REPO_ROOT
) -> None:
    """Merge a single variable override into the per-(bundle,target) JSON file."""
    path = overrides_path(target, bundle_dir=bundle_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    data: dict[str, str] = {}
    if path.exists():
        try:
            data = json.loads(path.read_text() or "{}")
        except json.JSONDecodeError:
            data = {}
    data[name] = value
    path.write_text(json.dumps(data, indent=2) + "\n")


def cli_version() -> tuple[int, int, int]:
    """Parse `databricks version` into a comparable (major, minor, patch)."""
    out = subprocess.run(
        ["databricks", "version"], capture_output=True, text=True
    ).stdout.strip()
    m = re.search(r"v?(\d+)\.(\d+)\.(\d+)", out)
    if not m:
        raise SystemExit(f"cannot parse databricks CLI version from {out!r}")
    return tuple(map(int, m.groups()))  # type: ignore[return-value]


def render_genie_space(*, dry_run: bool = False) -> None:
    """Materialize the Genie space JSON the genie bundle's file_path reads.

    Module-level (not a Runner method) because it must run BEFORE
    load_config: the genie_spaces resource inlines file_path during config
    processing, so even `bundle summary` fails while the render is missing.
    The write is local-only, so it runs in --dry-run too (config loading
    needs it either way). catalog/schema come from BUNDLE_VAR_* env inside
    the script, same resolution as the bundle itself. The one call renders
    every space in scripts/genie_space_registry.py (and the demos space).
    """
    if cli_version() < (1, 3, 0):
        raise SystemExit(
            "databricks CLI too old for the genie bundle: the genie_spaces "
            "resource needs >= 1.3.0 (direct deployment engine). "
            "Run `brew upgrade databricks`."
        )
    cmd = [sys.executable, str(REPO_ROOT / "scripts" / "render_genie_space.py")]
    prefix = "[dry-run] " if dry_run else ""
    print(f"{prefix}$ {' '.join(cmd)}", flush=True)
    subprocess.run(cmd, cwd=REPO_ROOT, check=True)


# What render_genie_space writes (render_genie_space.py _DEFAULT_OUT), and the
# genie_spaces resource's file_path. The main space's registry `out`.
GENIE_SPACE_JSON = REPO_ROOT / "bundles" / "genie" / "lakercm.geniespace.json"


def _registered_spaces(bundle: str):
    """The registry entries of a bundle with a Genie step; none fails closed."""
    spaces = spaces_for(bundle)
    if not spaces:
        raise SystemExit(
            f"error: the {bundle} bundle runs a Genie step, but "
            "scripts/genie_space_registry.py registers no space for it"
        )
    return spaces


# After a roll, how long an app has to stay RUNNING before the deploy trusts it.
# The Apps API marks a deployment SUCCEEDED, and `bundle run` exits 0, once the
# app's process has started, which is before Uvicorn runs its startup hooks. An
# app whose startup raises is RUNNING for a while, then CRASHED. Once, the
# agent with a startup that raised still read RUNNING 32 s after its deployment
# was created and CRASHED by 71 s. The default is over
# twice the 71 s. LAKERCM_ROLL_SETTLE_S overrides it, but never below 60 s.
ROLL_SETTLE_ENV = "LAKERCM_ROLL_SETTLE_S"
ROLL_SETTLE_DEFAULT_S = 150.0
ROLL_SETTLE_MIN_S = 60.0
# How long past the settle window an app may take to start its RUNNING stretch.
ROLL_HEALTH_GRACE_S = 300.0
ROLL_HEALTH_POLL_S = 10.0
# The longest one status read may take before it counts as unknown.
ROLL_HEALTH_READ_TIMEOUT_S = 60.0
# Compute states that rule out a healthy app, so the wait fails at once.
_DEAD_COMPUTE_STATES = frozenset({"ERROR", "STOPPED", "DELETING"})
# Staging only: scripts/deploy_all.py sets this bundle var to the run's tag,
# which the agent's PGUSER sessions carry in their application_name
# (bundles/apps/resources/agent_app.yml PGAPPNAME).
PG_APPNAME_TAG_ENV = "BUNDLE_VAR_agent_pg_appname_tag"
# Postgres keeps an application_name to NAMEDATALEN - 1 bytes and cuts the rest.
PG_APPNAME_MAX_BYTES = 63
# Staging only: how long the explicit start of a stopped agent may take to settle
# (compute ACTIVE, every deployment it made terminal) before the apps bundle
# uploads. The SDK's wait on a start and the CLI's wait on its pending
# deployment are 20 minutes each (databricks-sdk 0.138.0 apps.py:2896, :3524).
# Live on staging the agent's start took 3 min 17 s.
AGENT_START_SETTLE_S = 1200.0
_TERMINAL_DEPLOYMENT_STATES = frozenset({"SUCCEEDED", "FAILED", "CANCELLED"})
# Compute states a start doesn't come back from. The SDK's start waiter also
# fails on STOPPED at its first read (apps.py:2900-2918); here STOPPED fails only
# once compute has left it or the start's deployment has ended, so a read the
# platform hasn't caught up with can't fail the deploy (_start_agent_and_settle).
_START_FAILED_COMPUTE_STATES = frozenset({"ERROR", "DELETING"})


def roll_settle_s(environ=None) -> float:
    """The settle window in seconds: LAKERCM_ROLL_SETTLE_S, at least 60 s."""
    env = os.environ if environ is None else environ
    raw = (env.get(ROLL_SETTLE_ENV) or "").strip()
    if not raw:
        return ROLL_SETTLE_DEFAULT_S
    try:
        value = float(raw)
    except ValueError:
        value = math.nan
    # nan or inf would make the wait unbounded.
    if not math.isfinite(value):
        raise ValueError(f"{ROLL_SETTLE_ENV}={raw!r} isn't a number of seconds")
    return max(value, ROLL_SETTLE_MIN_S)


def _workspace_client() -> WorkspaceClient:
    """The Runner's client, refreshing OAuth tokens on the calling thread.

    The SDK's default refreshes a stale token on a class-level
    ThreadPoolExecutor whose workers Python joins at exit, and its token POST
    has no timeout (databricks-sdk 0.138.0, oauth.py Refreshable). A refresh
    that stalls there would hold the deploy process forever, even after the
    post-roll status read that started it was abandoned (_read_app_status).
    With async refresh off, a refresh runs on the thread that needs the token:
    for a status read, its daemon thread. The flag has to be on the Config at
    construction, before the credential provider initializes and reads it.
    """
    return WorkspaceClient(config=_SdkConfig(disable_async_token_refresh=True))


def _state_value(status) -> str:
    """'RUNNING', 'ACTIVE' and so on from an app_status or compute_status, or ''."""
    state = getattr(status, "state", None)
    return str(getattr(state, "value", state) or "").upper()


# The agent's trace tables the observability alerts read, in the target's
# ${var.catalog}.${var.lakercm_schema} (bundles/observability/resources/
# obs_alerts.yml). MLflow's trace export to Unity Catalog creates them, not this
# deploy, so a target can lack them: prod did. scripts/tests/
# test_trace_alert_gate.py pins this to the tables the alert queries name.
# No alert reads agent_traces_otel_annotations: the 5 assessment alerts read
# the metadata view's assessments.
TRACE_ALERT_TABLES = (
    "agent_traces_otel_spans",
    "agent_traces_trace_metadata",
)
# The bundle variable those alerts' pause_status comes from; PAUSED by default.
TRACE_ALERT_PAUSE_VAR = "BUNDLE_VAR_trace_alert_pause_status"


def run_scorer_monitor(
    w,
    target: str,
    experiment_id: str,
    *,
    names: tuple[str, ...] = (),
    sample_rate: float | None = None,
    stop_on: str = "",
    stop: bool = False,
    require_service_principal: bool = False,
    log=print,
    dry_run: bool = False,
) -> dict:
    """Register the scheduled scorers on `experiment_id`, as this caller.

    Uploads MONITOR_FILES from this checkout to the caller's workspace
    folder, then waits for a one-time serverless run of register_monitor.py
    with MONITOR_MLFLOW_PIN. All of production_schedule(), or only `names`;
    at their rates, or `sample_rate`. Only when every one succeeds are the
    same names stopped on `stop_on`. With `stop`, they're stopped on
    `experiment_id` instead. The monitor runs as whoever registered first,
    so the run's identity is checked: with `require_service_principal`
    (CD), anything but a service principal fails before the run starts,
    and a run under another identity fails after it. Any failure raises.
    Logs one line per scorer. Returns the run's result.
    """
    what = "stop" if stop else "register"
    if dry_run:
        log(f"[scorers] would {what} {names or 'all'} on {experiment_id}")
        return {}
    from datetime import timedelta

    from databricks.sdk.service.compute import Environment
    from databricks.sdk.service.jobs import (
        JobEnvironment,
        RunResultState,
        Source,
        SparkPythonTask,
        SubmitTask,
    )
    from databricks.sdk.service.workspace import ImportFormat

    me = w.current_user.me().user_name or ""
    is_sp = bool(_APPLICATION_ID.match(me.lower()))
    if require_service_principal and not is_sp:
        raise RuntimeError(
            "the scorers' monitor runs as whoever registers them first, so CD "
            f"registers them as the deployer service principal; this deploy "
            f"runs as {me!r}"
        )
    folder = f"/Workspace/Users/{me}/.lakercm/scorer-monitor/{target}"
    w.workspace.mkdirs(folder)
    for rel in MONITOR_FILES:
        w.workspace.upload(
            posixpath.join(folder, posixpath.basename(rel)),
            (REPO_ROOT / rel).read_bytes(),
            format=ImportFormat.AUTO,
            overwrite=True,
        )
    params = ["--module-dir", folder, "--experiment-id", str(experiment_id)]
    if names:
        params += ["--names", ",".join(names)]
    if sample_rate is not None:
        params += ["--sample-rate", str(sample_rate)]
    if stop_on:
        params += ["--stop-on", str(stop_on)]
    if stop:
        params.append("--stop")
    kind = "a service principal" if is_sp else "NOT a service principal"
    log(f"[scorers] {what} as {me} ({kind}): {' '.join(params)}")
    waiter = w.jobs.submit(
        run_name=f"lakercm-scorer-monitor-{target}",
        tasks=[
            SubmitTask(
                task_key="scorers",
                environment_key="monitor",
                spark_python_task=SparkPythonTask(
                    python_file=f"{folder}/register_monitor.py",
                    parameters=params,
                    source=Source.WORKSPACE,
                ),
            )
        ],
        environments=[
            JobEnvironment(
                environment_key="monitor",
                spec=Environment(
                    environment_version=MONITOR_ENVIRONMENT_VERSION,
                    dependencies=list(MONITOR_DEPENDENCIES),
                ),
            )
        ],
    )
    run_id = getattr(getattr(waiter, "response", None), "run_id", None)
    try:
        run = waiter.result(timeout=timedelta(seconds=MONITOR_TIMEOUT_S))
    except Exception as e:  # noqa: BLE001 - any failure fails the step
        raise RuntimeError(
            f"the scorer run {run_id} didn't finish: {type(e).__name__}: {e}"
            + _run_output_tail(w, run_id)
        ) from None
    task_run = (run.tasks or [run])[0]
    output = w.jobs.get_run_output(run_id=task_run.run_id)
    logs = output.logs or ""
    result = next(
        (
            json.loads(line[len(MONITOR_RESULT_PREFIX) :])
            for line in reversed(logs.splitlines())
            if line.startswith(MONITOR_RESULT_PREFIX)
        ),
        None,
    )
    for row in (result or {}).get("scorers", []):
        log(
            f"  scorer {row['name']} rate={row['rate']} {row['action']} ({experiment_id})"
        )
    # One line per scorer on whether its stored definition changed, and
    # the read-back of each one that did. The same lines as the runner's
    # register_monitor.definition_lines (a test keeps them in step).
    for row in (result or {}).get("scorers", []):
        if "definition" not in row:
            continue
        log(f"  definition {row['definition']}: {row['name']}")
        seen = row.get("read_back")
        if seen:
            log(
                f"  read back {row['name']}: rate={seen['sample_rate']} "
                f"filter={seen['filter_string']} version={seen['scorer_version']} "
                f"definition={seen['definition']}"
            )
    for row in (result or {}).get("stopped", []):
        log(f"  scorer {row['name']} rate=0 {row['action']} ({result['stop_on']})")
    # The names a full registration retires (register_monitor.RETIRED_SCORERS).
    for row in (result or {}).get("retired", []):
        log(f"  scorer {row['name']} rate=0 {row['action']} ({experiment_id}, retired)")
    state = getattr(run.state, "result_state", None)
    problems = list((result or {}).get("failed", []))
    if state != RunResultState.SUCCESS:
        problems.append(f"the run ended {getattr(state, 'value', state)}")
    if result is None:
        problems.append("the run's output has no result line")
    elif result.get("identity") != me:
        problems.append(f"the run registered as {result.get('identity')!r}, not {me!r}")
    if problems:
        raise RuntimeError(
            f"scorer {what} on {experiment_id} failed (run {run.run_id}): "
            + "; ".join(problems)
            + _output_tail(output)
        )
    log(f"  registrant: {me} ({kind})")
    return result


def _output_tail(output, limit: int = 3000) -> str:
    """The run output's error, error trace and log tail, for a failure message."""
    parts = []
    for label in ("error", "error_trace", "logs"):
        text = (getattr(output, label, None) or "").strip()
        if text:
            parts.append(f"\n--- {label} ---\n{text[-limit:]}")
    return "".join(parts)


def _run_output_tail(w, run_id) -> str:
    """_output_tail of a submitted run's first task, best effort (never raises)."""
    if run_id is None:
        return ""
    try:
        run = w.jobs.get_run(run_id=run_id)
        task_run = (run.tasks or [run])[0]
        return _output_tail(w.jobs.get_run_output(run_id=task_run.run_id))
    except Exception as e:  # noqa: BLE001 - the failure is reported anyway
        return f"\n(couldn't read the run's output: {type(e).__name__}: {e})"


class Runner:
    """Wraps WorkspaceClient + bundle CLI for deploy primitives."""

    def __init__(
        self,
        cfg: Config,
        *,
        dry_run: bool = False,
        bundle_dir: Path = REPO_ROOT,
        bundle_name: str = "lakercm",
    ):
        self.cfg = cfg
        self.dry_run = dry_run
        # bundle_dir: where this bundle's databricks.yml lives (cwd for the CLI).
        # bundle_name: the bundle's `bundle.name` — load-bearing for the app
        # source-code path (apps land under .bundle/<bundle_name>/<target>/files).
        self.bundle_dir = bundle_dir
        self.bundle_name = bundle_name
        self.w = _workspace_client()
        # The post-roll health wait reads time through these, so tests can fake it.
        self._clock = time.monotonic
        self._sleep = time.sleep

    def log(self, msg: str) -> None:
        prefix = "[dry-run] " if self.dry_run else ""
        print(f"{prefix}{msg}", flush=True)

    # ── Bundle CLI wrappers ────────────────────────────────────────────────

    # Resource types the adopt pass knows how to resolve and bind. An
    # ALLOWLIST, not a denylist: a type it does not understand is left for the
    # deploy to handle, never bound on a guess. genie_spaces and postgres_* are
    # deliberately excluded — the genie space is bound once by hand (direct
    # engine; a wrong bind trashes its conversation + eval history) and the
    # Lakebase synced table is destroy+create sensitive (see AGENTS.md), so
    # neither is safe to adopt automatically.
    _ADOPTABLE_RESOURCE_TYPES = frozenset(
        {
            "schemas",
            "volumes",
            "registered_models",
            "sql_warehouses",
            "jobs",
            "pipelines",
            "experiments",
            "apps",
            "dashboards",
            "alerts",
            "model_services",
        }
    )

    def _uc_schema_of(self, spec: dict) -> str:
        """The schema a UC child resource lives in.

        Prefer the resource's own resolved schema_name; fall back to this
        target's schema when it is an unresolved ``${...}`` interpolation (the
        common case, since volumes reference ``${resources.schemas.*.name}``).
        Every LakeRCM UC resource lives in the one target schema, so this is
        correct here and degrades safely.
        """
        declared = spec.get("schema_name") or ""
        if declared and "${" not in declared:
            return declared
        return self.cfg.schema

    def _uc_exists(self, kind: str, full_name: str) -> bool:
        try:
            if kind == "schema":
                self.w.schemas.get(full_name)
            elif kind == "volume":
                self.w.volumes.read(name=full_name)
            elif kind == "model":
                self.w.registered_models.get(full_name)
            else:
                return False
            return True
        except NotFound:
            return False
        except Exception as e:  # noqa: BLE001 — a failed check just means "don't bind"
            self.log(f"  adopt: existence check failed for {full_name} ({e})")
            return False

    def _workspace_resource_id(self, rtype: str, spec: dict) -> str | None:
        """The workspace RESOURCE_ID `bundle deployment bind` wants, or None
        when the resource does not exist in the workspace (so the deploy should
        create it, not adopt it). Matches by the resource's declared name/id."""
        name = spec.get("name")
        if not name:
            return None
        if rtype == "schemas":
            full = f"{self.cfg.catalog}.{name}"
            return full if self._uc_exists("schema", full) else None
        if rtype == "volumes":
            full = f"{self.cfg.catalog}.{self._uc_schema_of(spec)}.{name}"
            return full if self._uc_exists("volume", full) else None
        if rtype == "registered_models":
            full = f"{self.cfg.catalog}.{self._uc_schema_of(spec)}.{name}"
            return full if self._uc_exists("model", full) else None
        if rtype == "apps":
            try:
                self.w.apps.get(name=name)
                return name
            except NotFound:
                return None
        if rtype == "sql_warehouses":
            for wh in self.w.warehouses.list():
                if (wh.name or "") == name:
                    return wh.id
            return None
        if rtype == "jobs":
            for j in self.w.jobs.list(name=name):
                if ((j.settings.name if j.settings else "") or "") == name:
                    return str(j.job_id)
            return None
        if rtype == "pipelines":
            for p in self.w.pipelines.list_pipelines(filter=f"name LIKE '{name}'"):
                if (p.name or "") == name:
                    return p.pipeline_id
            return None
        if rtype == "experiments":
            try:
                resp = self.w.experiments.get_by_name(name)
            except NotFound:
                return None
            exp = getattr(resp, "experiment", None)
            return getattr(exp, "experiment_id", None) if exp else None
        if rtype == "dashboards":
            for d in self.w.lakeview.list():
                if (d.display_name or "") == name:
                    return d.dashboard_id
            return None
        if rtype == "alerts":
            for a in self.w.alerts_v2.list_alerts():
                if (getattr(a, "display_name", "") or "") == name:
                    return a.id
            return None
        if rtype == "model_services":
            for e in self.w.serving_endpoints.list():
                if (e.name or "") == name:
                    return e.name
            return None
        return None

    def adopt_preexisting_resources(self) -> list[str]:
        """Bind resources that exist in the workspace but not in THIS deployer's
        state, so `bundle deploy` updates them instead of failing to re-create.

        A target's deployment state belongs to whichever identity deploys it
        (``root_path`` is ``~/.bundle/...``, and ``~`` is the authenticating
        identity — AGENTS.md). So a resource one identity created is, to
        another, an unmanaged workspace resource its `bundle deploy` tries to
        CREATE, which 400s ``already exists`` and aborts the whole deploy. That
        is what broke CD on every dev merge after the rename: laptop deploys (as
        the user) created the renamed ``lakercm_*`` resources, and CD (the
        deployer SP that owns dev's state) then could not create them again.

        Detected exactly as bind_existing_apps does it: a resource with no
        ``id`` in this identity's `bundle summary` is one the deploy would
        create. Only a resource that already exists in the workspace (looked up
        by its declared name) is adopted; a genuinely new one is left for the
        deploy to create, so this never masks a real create. It is a no-op from
        an identity whose state already has the resources (a laptop summary
        shows every id present), and idempotent — a bound resource carries an id
        next time. Runs before every `bundle deploy`.
        """
        if self.dry_run:
            return []
        try:
            summary = _bundle_summary(self.cfg.target, self.bundle_dir)
        except Exception as e:  # noqa: BLE001
            self.log(f"  adopt: could not read bundle summary ({e}); skipping")
            return []
        resources = summary.get("resources") or {}
        bound: list[str] = []
        for rtype, entries in resources.items():
            if rtype not in self._ADOPTABLE_RESOURCE_TYPES:
                continue
            if not isinstance(entries, dict):
                continue
            for key, spec in entries.items():
                spec = spec or {}
                if spec.get("id"):
                    continue  # already in this deployer's state
                try:
                    resource_id = self._workspace_resource_id(rtype, spec)
                except Exception as e:  # noqa: BLE001
                    self.log(
                        f"  adopt: lookup failed for {rtype}.{key} ({e}); skipping"
                    )
                    continue
                if not resource_id:
                    continue  # genuinely new — let the deploy create it
                cmd = [
                    "databricks",
                    "bundle",
                    "deployment",
                    "bind",
                    key,
                    str(resource_id),
                    "-t",
                    self.cfg.target,
                    "--auto-approve",
                ]
                self.log(f"  adopt: binding {rtype}.{key} -> {resource_id}")
                try:
                    subprocess.run(cmd, cwd=self.bundle_dir, check=True)
                    bound.append(f"{rtype}.{key}")
                except subprocess.CalledProcessError as e:
                    # Don't abort on a bind miss: let the deploy's own error
                    # surface rather than masking it here.
                    self.log(f"  adopt: bind of {rtype}.{key} failed ({e}); continuing")
        return bound

    def bundle_deploy(self) -> None:
        # Adopt any workspace resource this deployer's state is missing (a
        # cross-deployer divergence), so the deploy updates it instead of
        # failing to re-create it. No-op when state and workspace agree.
        self.adopt_preexisting_resources()
        cmd = ["databricks", "bundle", "deploy", "-t", self.cfg.target]
        self.log(f"$ (cd {self.bundle_dir}) {' '.join(cmd)}")
        if self.dry_run:
            return
        subprocess.run(cmd, cwd=self.bundle_dir, check=True)

    # ── Experiments deploy only through a checked plan ───────────────

    def _validated_config(self) -> dict:
        """`bundle validate -o json`: the resolved config, refusing dropped fields.

        An older CLI skips a field it doesn't know with only a warning and
        exits 0, so a deploy could go green with no trace_location: any
        unknown-field diagnostic fails here.
        """
        cmd = ["databricks", "bundle", "validate", "-o", "json", "-t", self.cfg.target]
        self.log(f"$ (cd {self.bundle_dir}) {' '.join(cmd)}")
        proc = subprocess.run(cmd, cwd=self.bundle_dir, capture_output=True, text=True)
        if proc.returncode != 0:
            sys.stderr.write(proc.stderr)
            raise RuntimeError(f"`{' '.join(cmd)}` failed (exit {proc.returncode})")
        dropped = bundle_plan.unknown_field_warnings(proc.stderr)
        if dropped:
            raise RuntimeError(
                "bundle validate reports unknown fields, so this CLI would deploy "
                "without them: " + "; ".join(dropped)
            )
        return json.loads(proc.stdout)

    def _state_present(self, state_path: str) -> bool:
        """Whether this target already has direct-engine state (resources.json)."""
        try:
            self.w.workspace.get_status(posixpath.join(state_path, "resources.json"))
            return True
        except NotFound:
            return False

    def _experiment_exists(self, name: str) -> bool:
        try:
            self.w.experiments.get_by_name(experiment_name=name)
            return True
        except NotFound:
            return False

    def guarded_experiment_deploy(
        self,
        linked_keys: tuple[str, ...],
        legacy_keys: frozenset[str] = frozenset(),
        *,
        create_needs_no_state: bool = False,
        adopt: bool = True,
    ) -> dict[str, dict]:
        """Deploy this bundle only through a plan the experiment guard passed.

        Validate (no dropped fields; every linked key resolves with a full
        trace_location, no legacy key has one), plan, check the plan with
        scripts/bundle_plan.py, then `bundle deploy --plan` applies that same
        file. Returns the linked keys' resolved resources, for the post-check.
        Runs after the bundle's pre-steps, so the plan carries the values the
        deploy uses. `adopt` binds name-matched workspace resources
        first, as bundle_deploy does; a slot passes False, since an experiment
        it has no state for is a lost one to stop on, not to adopt.
        """
        if self.dry_run:
            self.log(f"[experiment guard] would plan, check and apply {linked_keys}")
            return {}
        if adopt:
            self.adopt_preexisting_resources()
        config = self._validated_config()
        experiments = (config.get("resources") or {}).get("experiments") or {}
        self.experiment_config = experiments
        linked: dict[str, dict] = {}
        for key in linked_keys:
            res = experiments.get(key) or {}
            loc = bundle_plan.trace_location(res)
            if not res.get("name") or loc is None or not all(loc):
                raise RuntimeError(
                    f"experiment {key}: the resolved config has no name or no full "
                    f"trace_location (catalog, schema, table_prefix): {loc}"
                )
            linked[key] = res
        for key in sorted(legacy_keys):
            if bundle_plan.trace_location(experiments.get(key) or {}) is not None:
                raise RuntimeError(f"legacy experiment {key} has a trace_location")
        state_path = (config.get("workspace") or {}).get("state_path") or ""
        state = bool(state_path) and self._state_present(state_path)
        plan_dir = bundle_state_dir(self.bundle_dir) / ".databricks" / "w19"
        plan_dir.mkdir(parents=True, exist_ok=True)
        plan_file = plan_dir / f"{self.cfg.target}.plan.json"
        cmd = ["databricks", "bundle", "plan", "-o", "json", "-t", self.cfg.target]
        self.log(f"$ (cd {self.bundle_dir}) {' '.join(cmd)}")
        proc = subprocess.run(cmd, cwd=self.bundle_dir, capture_output=True, text=True)
        if proc.returncode != 0:
            sys.stderr.write(proc.stderr)
            raise RuntimeError(f"`{' '.join(cmd)}` failed (exit {proc.returncode})")
        plan_file.write_text(proc.stdout)
        actions = bundle_plan.read_plan(proc.stdout)
        for key, action in sorted(actions.items()):
            if key.startswith(bundle_plan.EXPERIMENTS):
                self.log(f"  plan: {key} {action}")
        problems = bundle_plan.experiment_problems(
            actions,
            bundle_plan.ExperimentInventory(
                new={k: r["name"] for k, r in linked.items()},
                legacy=frozenset(legacy_keys),
                create_needs_no_state=create_needs_no_state,
            ),
            name_exists=self._experiment_exists,
            state_present=state,
        )
        if problems:
            raise RuntimeError(
                "the experiment guard refused this plan (nothing was deployed; "
                f"plan saved at {plan_file}):\n  " + "\n  ".join(problems)
            )
        cmd = [
            "databricks",
            "bundle",
            "deploy",
            "-t",
            self.cfg.target,
            "--plan",
            str(plan_file),
        ]
        self.log(f"$ (cd {self.bundle_dir}) {' '.join(cmd)}")
        subprocess.run(cmd, cwd=self.bundle_dir, check=True)
        return linked

    def check_experiment_links(self, linked: dict[str, dict]) -> dict[str, str]:
        """After the deploy: each linked experiment really is linked.

        Its databricksTraceDestinationPath tag is exactly the resolved
        catalog.schema.table_prefix (the tables the alerts read), and its
        warehouse tag is the declared one. A field that validated but didn't
        link, or linked elsewhere, fails here. Returns {key: experiment id}.
        """
        ids: dict[str, str] = {}
        bad: list[str] = []
        for key, res in sorted(linked.items()):
            catalog, schema, prefix = bundle_plan.trace_location(res)
            resp = self.w.experiments.get_by_name(experiment_name=res["name"])
            exp = resp.experiment
            tags = {t.key: t.value for t in (exp.tags or [])}
            dest = tags.get(TRACE_DESTINATION_TAG, "")
            want_wh = {t["key"]: t["value"] for t in res.get("tags") or []}.get(
                WAREHOUSE_TAG
            )
            self.log(
                f"  {res['name']} ({exp.experiment_id}): {TRACE_DESTINATION_TAG}="
                f"{dest!r}, {WAREHOUSE_TAG}={tags.get(WAREHOUSE_TAG)!r}"
            )
            # The whole destination, exactly: a substring or prefix test would
            # pass a wrong table prefix or a lookalike schema (lakercm in
            # lakercm_dev), and the alerts would read tables no trace reaches.
            want = f"{catalog}.{schema}.{prefix}"
            if dest != want:
                bad.append(f"{res['name']}: not linked to {want} ({dest!r})")
            if want_wh and tags.get(WAREHOUSE_TAG) != want_wh:
                bad.append(f"{res['name']}: warehouse tag isn't {want_wh}")
            ids[key] = exp.experiment_id
        if bad:
            raise RuntimeError("experiment link check failed: " + "; ".join(bad))
        return ids

    def export_traces_experiment_id(self, name: str) -> str:
        """BUNDLE_VAR_mlflow_traces_experiment_id for the apps deploy.

        The agent sets its experiment by this id and gets CAN_EDIT on it as an
        app resource. Refuses when the experiment doesn't exist: the apps must
        never deploy ahead of their experiment (the agent no longer creates it).
        """
        try:
            exp_id = self.w.experiments.get_by_name(
                experiment_name=name
            ).experiment.experiment_id
        except NotFound:
            raise RuntimeError(
                f"MLflow experiment {name} doesn't exist yet: its bundle deploys "
                "before the apps, so the apps aren't deployed"
            ) from None
        os.environ[TRACES_EXPERIMENT_ID_VAR] = exp_id
        self.log(f"  {TRACES_EXPERIMENT_ID_VAR}={exp_id} ({name})")
        return exp_id

    def ensure_agent_prompt(self) -> None:
        """The apps bundle's agent_prompt step.

        Runs register_agent_prompt.py --ensure for this target's prompt, as
        this process's identity (CD's deployer SP): an existing @champion is
        left as it is and only its version printed; a missing one is aliased
        from the legacy @production, or registered from system_prompt.md. The
        agent only reads the registry, so on a new target this is what makes
        it serve a registered prompt rather than inline v0. Never a slot's:
        factory_preview.py doesn't run the apps bundle's steps. Raises
        RuntimeError on any failure; deploy_all defers it to the end.
        """
        import importlib.util

        name = f"{self.cfg.catalog}.{self.cfg.schema}.{AGENT_PROMPT_LEAF}"
        cmd = [
            sys.executable,
            str(AGENT_PROMPT_SCRIPT),
            "--ensure",
            "--prompt-name",
            name,
        ]
        self.log(f"$ {' '.join(cmd)}")
        if self.dry_run:
            return
        if importlib.util.find_spec("mlflow") is None:
            # Said plainly here, not as the script's ImportError traceback.
            raise RuntimeError(
                "agent_prompt: mlflow is not installed for the deploy, and the "
                "step reads the prompt registry through it "
                "(.github/actions/setup-deploy-tools installs the deploy's Python deps)"
            )
        try:
            subprocess.run(cmd, cwd=REPO_ROOT, check=True)
        except subprocess.CalledProcessError as e:
            raise RuntimeError(
                f"agent_prompt: register_agent_prompt.py --ensure exited "
                f"{e.returncode} for {name} (its FAILED line is above)"
            ) from e

    def move_trace_scorers(self, linked_ids: dict[str, str]) -> dict:
        """CD's scorer step, after the mlflow bundle's link check.

        Every production_schedule() scorer, at its rate, on the new traces
        experiment, as the deployer SP; then the same names stopped on the
        legacy traces experiment, only if all of them registered. The eval
        experiments carry no scorers and aren't touched.
        """
        config = getattr(self, "experiment_config", None) or {}
        legacy = (config.get(MLFLOW_LEGACY_TRACES_KEY) or {}).get("name", "")
        legacy_id = ""
        if legacy:
            try:
                legacy_id = self.w.experiments.get_by_name(
                    experiment_name=legacy
                ).experiment.experiment_id
            except NotFound:
                self.log(f"  {legacy} doesn't exist: no old scorers to stop")
        return self.register_trace_scorers(
            linked_ids[MLFLOW_TRACES_KEY],
            stop_on=legacy_id,
            require_service_principal=True,
        )

    def register_trace_scorers(self, experiment_id: str, **kwargs) -> dict:
        """run_scorer_monitor as this Runner: its client, target, log and dry run."""
        return run_scorer_monitor(
            self.w,
            self.cfg.target,
            experiment_id,
            log=self.log,
            dry_run=self.dry_run,
            **kwargs,
        )

    # ── First-deploy lookup fallback ──────────────────────────────────────

    def _resource_exists_by_name(self, kind: str, name: str) -> bool:
        """Check whether a workspace resource exists by display name.

        kind: 'warehouse' or 'pipeline'.
        Used to detect a "first deploy" where lookup vars would fail
        because the named resource doesn't exist yet.
        """
        if self.dry_run:
            return True
        try:
            if kind == "warehouse":
                for wh in self.w.warehouses.list():
                    if (wh.name or "") == name:
                        return True
                return False
            if kind == "pipeline":
                # list_pipelines is paginated; filter narrows it.
                for p in self.w.pipelines.list_pipelines(filter=f"name LIKE '{name}'"):
                    if (p.name or "") == name:
                        return True
                return False
            raise ValueError(f"unknown kind: {kind!r}")
        except Exception as e:
            self.log(f"  could not check {kind}={name!r}: {e}")
            return False

    def _warehouse_lookups(self) -> tuple[tuple[str, str], ...]:
        """(lookup variable, warehouse name) for each bundle `lookup: warehouse:`.

        The names are the RESOLVED ones, so a targets.yml override is what gets
        checked: an env read with the prod default checked prod's names on a
        dev deploy and left dev's first deploy PENDING.
        """
        return (
            ("app_warehouse_id", self.cfg.app_warehouse_name),
            ("rt_warehouse_id", self.cfg.rt_warehouse_name),
        )

    def prime_lookup_placeholders(self) -> bool:
        """First-deploy fallback: when a warehouse/pipeline doesn't exist yet,
        the bundle's `lookup:` variables fail at validate-time. Prime
        BUNDLE_VAR_app_warehouse_id, BUNDLE_VAR_rt_warehouse_id and
        BUNDLE_VAR_documents_pipeline_id with placeholder values so the first
        bundle deploy can run. After the first deploy succeeds, the
        orchestrator re-resolves the real IDs and writes them to
        variable-overrides.json.

        Returns True if any placeholder was set (caller will need a
        second pass after deploy creates the real resources).
        """
        primed = False

        for var, wh_name in self._warehouse_lookups():
            env = f"BUNDLE_VAR_{var}"
            if env not in os.environ and not self._resource_exists_by_name(
                "warehouse", wh_name
            ):
                self.log(
                    f"First deploy — warehouse {wh_name!r} doesn't exist yet; "
                    f"priming {env}=PENDING"
                )
                os.environ[env] = "PENDING"
                primed = True

        pl_name = self.cfg.documents_pipeline_name
        if (
            "BUNDLE_VAR_documents_pipeline_id" not in os.environ
            and not self._resource_exists_by_name("pipeline", pl_name)
        ):
            self.log(
                f"First deploy — pipeline {pl_name!r} doesn't exist yet; "
                f"priming BUNDLE_VAR_documents_pipeline_id=PENDING"
            )
            os.environ["BUNDLE_VAR_documents_pipeline_id"] = "PENDING"
            primed = True

        return primed

    def reconcile_lookup_ids(self) -> bool:
        """After first bundle deploy, replace any PENDING placeholder IDs
        with the real ones. Writes them to the per-target overrides file
        so subsequent runs (and the render step) see correct values.

        Returns True if any ID was reconciled (caller should redeploy).
        """
        reconciled = False

        for var, wh_name in self._warehouse_lookups():
            env = f"BUNDLE_VAR_{var}"
            if os.environ.get(env) != "PENDING":
                continue
            wh_id = self._warehouse_id(wh_name)
            if wh_id:
                self.log(f"Reconciled {var}: {wh_name!r} -> {wh_id}")
                write_override(self.cfg.target, var, wh_id, bundle_dir=self.bundle_dir)
                os.environ[env] = wh_id
                reconciled = True

        if os.environ.get("BUNDLE_VAR_documents_pipeline_id") == "PENDING":
            pl_name = self.cfg.documents_pipeline_name
            pid = ""
            try:
                for p in self.w.pipelines.list_pipelines(
                    filter=f"name LIKE '{pl_name}'"
                ):
                    if (p.name or "") == pl_name:
                        pid = p.pipeline_id or ""
                        break
            except Exception as e:
                self.log(f"  could not list pipelines post-deploy: {e}")
            if pid:
                self.log(f"Reconciled documents_pipeline_id: {pl_name!r} -> {pid}")
                write_override(
                    self.cfg.target,
                    "documents_pipeline_id",
                    pid,
                    bundle_dir=self.bundle_dir,
                )
                os.environ["BUNDLE_VAR_documents_pipeline_id"] = pid
                reconciled = True

        return reconciled

    def _app_state(self, name: str) -> str:
        """Return the app's compute state ('ACTIVE', 'STOPPED', etc.) or '' if unknown."""
        if self.dry_run:
            return "ACTIVE"
        try:
            app = self.w.apps.get(name=name)
            cs = app.compute_status
            return str(cs.state.value) if cs and cs.state else ""
        except NotFound:
            return ""
        except Exception as e:
            self.log(f"  could not read state for {name}: {e}")
            return ""

    def _read_app_status(self, name: str, timeout_s: float):
        """self.w.apps.get(name=name), or TimeoutError once timeout_s has passed.

        The SDK retries a failing request on its own for up to
        retry_timeout_seconds (300 s by default), each try with its own 60 s
        HTTP timeout. So the read runs on a daemon thread and is abandoned at
        the timeout, which keeps the caller's deadline whatever the SDK does.
        Any token refresh the read needs runs on that same thread, because
        _workspace_client turns the SDK's async refresh pool off. So an
        abandoned read can't hold the process at exit, and it finishes or
        fails in the background.
        """
        box: dict = {}

        def read() -> None:
            try:
                box["app"] = self.w.apps.get(name=name)
            except Exception as e:  # noqa: BLE001 - handed back to the caller
                box["error"] = e

        reader = threading.Thread(target=read, name=f"status-{name}", daemon=True)
        reader.start()
        reader.join(max(timeout_s, 0.0))
        if reader.is_alive():
            raise TimeoutError(f"no answer within {timeout_s:.0f}s")
        if "error" in box:
            raise box["error"]
        return box["app"]

    def _app_health(self, name: str, timeout_s: float) -> tuple[str, str, str]:
        """(app state, compute state, app status message) for `name`; '' if unread."""
        try:
            app = self._read_app_status(name, timeout_s)
        except Exception as e:  # noqa: BLE001
            self.log(f"  could not read {name}'s status: {type(e).__name__}: {e}")
            return "", "", ""
        app_status = getattr(app, "app_status", None)
        message = str(getattr(app_status, "message", "") or "")[:200]
        return (
            _state_value(app_status),
            _state_value(getattr(app, "compute_status", None)),
            message,
        )

    def _wait_rolled_apps_running(
        self,
        rolled: dict[str, float],
        settle_s: float,
        *,
        poll_s: float = ROLL_HEALTH_POLL_S,
        grace_s: float = ROLL_HEALTH_GRACE_S,
    ) -> list[str]:
        """The rolled apps that didn't stay RUNNING after their roll.

        `rolled` maps each app to self._clock() when its roll returned; the
        polls start once the last roll has. An app passes once every poll has
        read it RUNNING for `settle_s`. Any other state restarts that stretch.
        It fails at once on CRASHED, or on compute ERROR, STOPPED or DELETING.
        It also fails if it hasn't passed within settle_s + grace_s of the
        first poll, so the wait is bounded. That's counted from the first poll,
        not from the app's roll, so a slow roll of the other app (the agent's
        can take minutes) doesn't use up this one's time.

        Each read is timed on its own, since an apps.get can be slow: the
        stretch starts when its first RUNNING read returned, and a later read
        counts only from when it was sent. So the window is time actually
        seen RUNNING, never time spent waiting on a read.

        The deadline holds whatever the API does. No read is sent at or past
        it. Each read is cut off at the time left, and at most
        ROLL_HEALTH_READ_TIMEOUT_S, so a hung read of one app doesn't use up
        the other's polls. A cut-off read counts as unknown, and the sleep
        between polls never runs past the deadline.
        """
        running_since: dict[str, float] = {}
        last: dict[str, tuple[str, str]] = {}
        pending = set(rolled)
        failed: list[str] = []
        deadline = self._clock() + settle_s + grace_s

        def unsettled(name: str) -> None:
            app_state, compute_state = last.get(name, ("", ""))
            self.log(
                f"  {name} wasn't RUNNING for {int(settle_s)}s within "
                f"{int(settle_s + grace_s)}s (last read: app "
                f"{app_state or 'unknown'}, compute {compute_state or 'unknown'})"
            )
            failed.append(name)
            pending.discard(name)

        while pending:
            for name in sorted(pending):
                sent = self._clock()
                if sent >= deadline:
                    unsettled(name)
                    continue
                app_state, compute_state, message = self._app_health(
                    name, min(ROLL_HEALTH_READ_TIMEOUT_S, deadline - sent)
                )
                now = self._clock()
                last[name] = (app_state, compute_state)
                if app_state == "CRASHED" or compute_state in _DEAD_COMPUTE_STATES:
                    self.log(
                        f"  {name} is app {app_state or 'unknown'}, compute "
                        f"{compute_state or 'unknown'} {int(now - rolled[name])}s "
                        f"after its roll" + (f": {message}" if message else "")
                    )
                    failed.append(name)
                    pending.discard(name)
                    continue
                if app_state == "RUNNING":
                    since = running_since.setdefault(name, now)
                    if sent - since >= settle_s:
                        self.log(
                            f"  {name} stayed RUNNING for {int(sent - since)}s "
                            f"after its roll"
                        )
                        pending.discard(name)
                        continue
                else:
                    running_since.pop(name, None)
                if now >= deadline:
                    unsettled(name)
            if pending:
                self._sleep(max(0.0, min(poll_s, deadline - self._clock())))
        return failed

    def _app_source_code_path(self, name: str, source_dir: str) -> str:
        """Workspace path where THIS bundle deploy uploaded the app's source.

        ALWAYS the bundle-files path — never the app's prior
        `active_deployment.source_code_path` / `default_source_code_path`.
        Reusing the prior source silently re-deploys STALE code: `bundle
        deploy` updates `<root>/files/<dir>`, but `apps deploy` would otherwise
        snapshot from wherever the last deploy happened to point (e.g. an old
        standalone `/Workspace/Users/<email>/<app>` folder), so working-tree
        changes never reach the pod. See memory `reference_bundle_deploy_rolling`.
        `name` is kept for signature stability / logging.
        """
        from pathlib import Path as _P

        return f"/Workspace/Users/{self._auth_user()}/.bundle/{self.bundle_name}/{self.cfg.target}/files/{_P(source_dir).name}"

    def _auth_user(self) -> str:
        try:
            return self.w.current_user.me().user_name or ""
        except Exception:
            return ""

    def apps_deploy(self, only_dirs: frozenset[str] | None = None) -> None:
        """Roll the app pods for code-only changes.

        `only_dirs` restricts the roll to the apps whose source actually
        changed (scripts/deploy_gating.py decides). None rolls both, which is
        what every caller without a baseline ref gets — rolling an app that did
        not change costs a restart, but NOT rolling one that did leaves
        uploaded-but-not-running code, so the default stays generous.

        `bundle deploy` creates/updates the app *resource* but does not
        roll the running pod on code-only changes. A STOPPED app is rolled
        too, so it runs this deploy's source. It used to be skipped ("it'll
        load the new code on next start"), but start_apps starts it right
        after this step without a deploy, and the apps deploy in SNAPSHOT
        mode, so a start runs the last deployment's copy of the source: the
        run ended with the app on old code. `bundle run` starts a STOPPED app
        itself, then deploys. That holds for a bootstrap_apps shell that was
        never deployed and for a deployed app that was stopped: once stopped,
        the API reports neither with an active or pending deployment (seen
        on a preview slot), so the two can't be told apart and
        don't need to be. A start that fails fails `bundle run`, so the deploy.

        Both apps roll via `databricks bundle run <key>`: their env/command
        live in the bundle app resources' `config:` blocks and are
        DEPLOYMENT-scoped — a raw `databricks apps deploy` creates a
        deployment with NO env_vars and the pod loses its config (verified
        a live spike). Only `bundle run` passes the config through
        the Apps Deploy API; it also always deploys from the bundle-files
        path (no stale-source trap, memory `reference_bundle_deploy_rolling`).

        A failed roll fails the deploy, after both apps have been tried. It
        used to log and continue, so CD could succeed with an app still on old
        code, and CD gates on the last SUCCESSFUL run's commit
        (scripts/cd_gate_baseline.py): a run that succeeded without rolling a
        changed app would leave that change out of every later diff.

        A successful `bundle run` doesn't prove the app came up: the deployment
        is SUCCEEDED once the process starts, before Uvicorn's startup hooks
        run, so an app whose startup raises reads RUNNING, then CRASHED. So
        once the rolls are done, every app that rolled has to read RUNNING on
        every poll for the settle window (roll_settle_s). One that crashes, or
        doesn't settle in time, fails the deploy the same way.
        """
        rolls = [
            (self.cfg.reviewer_app_name, "reviewer_app", "lakercm_app"),
            (self.cfg.agent_app_name, "agent_app", "lakercm_agent_app"),
        ]
        settle_s = roll_settle_s()
        failed: list[str] = []
        rolled: dict[str, float] = {}
        if only_dirs is not None:
            skipped = [d for _n, d, _k in rolls if d not in only_dirs]
            if skipped:
                self.log(f"Not rolling (unchanged): {', '.join(sorted(skipped))}")
            rolls = [r for r in rolls if r[1] in only_dirs]
        for name, source_dir, bundle_key in rolls:
            state = self._app_state(name)
            if state and "STOPPED" in state.upper():
                self.log(
                    f"App {name!r} is STOPPED — `bundle run` starts it, then "
                    f"deploys this source"
                )
            if bundle_key:
                cmd = ["databricks", "bundle", "run", bundle_key, "-t", self.cfg.target]
            else:
                scp = self._app_source_code_path(name, source_dir)
                cmd = ["databricks", "apps", "deploy", name, "--source-code-path", scp]
            self.log(f"$ {' '.join(cmd)}")
            if self.dry_run:
                continue
            try:
                subprocess.run(cmd, cwd=self.bundle_dir, check=True)
            except subprocess.CalledProcessError as e:
                self.log(f"  app roll {name} failed: {e}")
                failed.append(name)
                continue
            rolled[name] = self._clock()
        if rolled:
            self.log(
                f"Checking that {', '.join(rolled)} stay RUNNING for {int(settle_s)}s "
                f"after the roll ({ROLL_SETTLE_ENV}; the deployment succeeds "
                f"before the app's startup runs)"
            )
            failed += self._wait_rolled_apps_running(rolled, settle_s)
        if failed:
            raise RuntimeError(
                f"app roll failed for {', '.join(failed)}: a roll failed, or the "
                f"app didn't stay RUNNING after it, so it may be down or on old "
                f"code. The deploy fails, and the next CD run rolls it again"
            )

    # ── App lifecycle ──────────────────────────────────────────────────────

    def stop_apps(self) -> None:
        for name in (self.cfg.reviewer_app_name, self.cfg.agent_app_name):
            self.log(f"Stopping app {name!r}")
            if self.dry_run:
                continue
            try:
                self.w.apps.stop_and_wait(name=name)
            except NotFound:
                self.log(f"  (app {name!r} not found — skipping)")
            except Exception as e:
                # Already stopped / stopping — OK.
                self.log(f"  stop returned: {e} — continuing")

    def start_apps(self) -> None:
        for name in (self.cfg.reviewer_app_name, self.cfg.agent_app_name):
            state = self._app_state(name)
            if state and "ACTIVE" in state.upper():
                self.log(f"App {name!r} already ACTIVE — skipping start")
                continue
            if state and "STARTING" in state.upper():
                self.log(f"App {name!r} already STARTING — waiting")
                if not self.dry_run:
                    self.w.apps.wait_get_app_active(name=name)
                continue
            self.log(f"Starting app {name!r} (current state: {state or 'unknown'})")
            if self.dry_run:
                continue
            try:
                self.w.apps.start_and_wait(name=name)
            except NotFound:
                self.log(f"  (app {name!r} not found — skipping)")

    # ── Volume management ─────────────────────────────────────────────────

    def wipe_volume(self, root: str) -> None:
        self.log(f"Wiping volume {root}")
        if self.dry_run:
            return
        self._recursive_delete(root, keep_root=True)

    def _recursive_delete(self, path: str, *, keep_root: bool) -> None:
        try:
            entries = list(self.w.files.list_directory_contents(directory_path=path))
        except NotFound:
            return
        for entry in entries:
            if entry.is_directory:
                self._recursive_delete(entry.path, keep_root=False)
            else:
                self.w.files.delete(file_path=entry.path)
        if not keep_root:
            try:
                self.w.files.delete_directory(directory_path=path)
            except NotFound:
                pass

    # ── Lakebase ───────────────────────────────────────────────────────────

    def delete_branch(self) -> None:
        name = self.cfg.branch_name
        self.log(f"Deleting Lakebase branch {name}")
        if self.dry_run:
            return
        try:
            op = self.w.postgres.delete_branch(name=name)
        except NotFound:
            self.log(f"  branch {name} already gone")
            return
        op.wait()
        for _ in range(30):
            try:
                self.w.postgres.get_branch(name=name)
            except NotFound:
                return
            time.sleep(2)
        raise RuntimeError(f"Branch {name} still present after delete")

    def read_new_pg_host(self, host_wait_s: float = 300.0, poll_s: float = 10.0) -> str:
        """Fetch the current Lakebase endpoint hostname for this target's branch."""
        self.log(f"Reading endpoints under {self.cfg.branch_name}")
        if self.dry_run:
            return self.cfg.pg_host
        # A project this deploy just created can list its branch's endpoint
        # before the endpoint has a host, so wait for it (bounded).
        deadline = time.monotonic() + host_wait_s
        while True:
            endpoints = list(
                self.w.postgres.list_endpoints(parent=self.cfg.branch_name)
            )
            target = next(
                (
                    e
                    for e in endpoints
                    if e.name and e.name.endswith(f"/endpoints/{self.cfg.endpoint_id}")
                ),
                endpoints[0] if endpoints else None,
            )
            host = (
                target
                and target.status
                and target.status.hosts
                and target.status.hosts.host
            )
            if host:
                return host
            if time.monotonic() > deadline:
                if target is None:
                    raise RuntimeError(
                        f"No endpoints found under {self.cfg.branch_name} after deploy"
                    )
                raise RuntimeError(f"Endpoint {target.name} has no host yet")
            time.sleep(poll_s)

    def sync_pg_host(self) -> tuple[bool, str]:
        """Reconcile the Lakebase host: write the live value into overrides.

        Returns (changed, new_host). If `changed` is True, the caller
        should redeploy so the new host propagates into config.env.
        """
        new_host = self.read_new_pg_host()
        if new_host == self.cfg.pg_host:
            self.log(f"PG host unchanged ({new_host}) — no override write")
            return (False, new_host)
        self.log(
            f"PG host drift: {self.cfg.pg_host or '<unset>'} -> {new_host}; "
            f"writing to {overrides_path(self.cfg.target, bundle_dir=self.bundle_dir)}"
        )
        if self.dry_run:
            return (True, new_host)
        write_override(
            self.cfg.target, "lakebase_pg_host", new_host, bundle_dir=self.bundle_dir
        )
        # Mutate cfg so subsequent calls see the new host.
        self.cfg.pg_host = new_host
        # Set env so any subsequent `bundle deploy` in this process
        # picks up the value without re-reading the JSON.
        os.environ["BUNDLE_VAR_lakebase_pg_host"] = new_host
        # ...and persist it for every bundle that interpolates the host, so a
        # later single-bundle run (`--only apps`) does not fall back to a stale
        # env-file value. The env var above only covers THIS process.
        for key in PG_HOST_CONSUMER_BUNDLES:
            other = BUNDLES_ROOT / key
            if other == self.bundle_dir or not other.exists():
                continue
            write_override(
                self.cfg.target, "lakebase_pg_host", new_host, bundle_dir=other
            )
            self.log(f"  also recorded the host for the {key} bundle")
        return (True, new_host)

    # ── SP drift detection (app SPs change out of band) ──────────────────

    def _live_sp_client_ids_by_app(self) -> dict[str, str]:
        """Read service_principal_client_id for the bundle-managed apps.

        Returns ``{"reviewer": "<uuid>", "agent": "<uuid>"}`` keyed by role.
        Empty values indicate the app doesn't exist or the read failed —
        callers must treat absence as "skip, don't drift-correct".
        """
        out: dict[str, str] = {}
        apps = (
            ("reviewer", self.cfg.reviewer_app_name),
            ("agent", self.cfg.agent_app_name),
        )
        for role, name in apps:
            try:
                app = self.w.apps.get(name=name)
            except NotFound:
                continue
            except Exception as e:
                self.log(f"  could not read app {name!r}: {e}")
                continue
            sp = getattr(app, "service_principal_client_id", "") or ""
            if sp:
                out[role] = sp
        return out

    def ensure_checkpoint_group(self) -> str | None:
        """Create the target's checkpoint group if missing, with the agent SP in it.

        Group membership is what lets a principal session-as the group-backed
        Postgres role that owns the checkpointer tables, so a group shared by two
        targets lets either target's agent into the other's role. When the target
        names its own group (checkpoint_group_name), this makes the group and the
        agent SP's membership exist, then exports checkpoint_role_name and
        checkpoint_group_id from it. The export beats CI's values: the dev CI
        environment names prod's group.

        Runs after sync_sp_client_ids, which resolves the live agent SP. Returns
        the group id, or None when the target names no group.
        """
        from databricks.sdk.service import iam

        name = self.cfg.checkpoint_group_name
        if not name:
            return None
        agent = self.cfg.agent_sp_client_id
        if not agent or agent == "PENDING":
            raise RuntimeError(
                f"cannot add the agent SP to {name!r}: its client id is not known "
                "yet (sync_sp_client_ids runs first)"
            )
        self.log(f"Ensuring checkpoint group {name!r} with agent SP {agent}")
        if self.dry_run:
            return None
        groups = list(self.w.groups.list(filter=f'displayName eq "{name}"'))
        if groups:
            # A list response can leave members out; read the group itself.
            group = self.w.groups.get(groups[0].id)
        else:
            self.log(f"  creating workspace group {name!r}")
            group = self.w.groups.create(display_name=name)
        sps = list(self.w.service_principals.list(filter=f'applicationId eq "{agent}"'))
        if not sps:
            raise RuntimeError(f"agent SP {agent} not found in the workspace")
        member_ids = {m.value for m in (group.members or [])}
        if sps[0].id not in member_ids:
            self.log(f"  adding agent SP {agent} to {name!r}")
            self.w.groups.patch(
                group.id,
                operations=[
                    iam.Patch(
                        op=iam.PatchOp.ADD,
                        path="members",
                        value=[{"value": sps[0].id}],
                    )
                ],
                schemas=[
                    iam.PatchSchema.URN_IETF_PARAMS_SCIM_API_MESSAGES_2_0_PATCH_OP
                ],
            )
        self.cfg.checkpoint_role_name = name
        os.environ["BUNDLE_VAR_checkpoint_role_name"] = name
        os.environ["BUNDLE_VAR_checkpoint_group_id"] = str(group.id)
        return str(group.id)

    def sync_sp_client_ids(self) -> bool:
        """Reconcile reviewer/agent SP UUIDs in bundle vars against live apps.

        The SPs that run our apps change out of band: a recreated app gets
        a new one. When that happens, the env file (or the GitHub
        Environment's variables) goes stale and the bundle's
        ``${var.*sp_client_id}`` references resolve to deleted UUIDs —
        the next deploy stamps grants for those orphans into Databricks
        state and every subsequent deploy fails on the resulting grant
        update. Mirrors ``sync_pg_host``: read live → compare → on drift
        write to ``variable-overrides.json`` so this and future deploys
        use the live UUIDs without a process restart or env-file edit.
        """
        live = self._live_sp_client_ids_by_app()
        if not live:
            self.log("Could not read live app SPs — skipping SP-drift sync")
            return False

        pairs = (
            ("reviewer_sp_client_id", "reviewer", self.cfg.reviewer_sp_client_id),
            ("agent_sp_client_id", "agent", self.cfg.agent_sp_client_id),
        )
        changed = False
        for var_name, role, current in pairs:
            new = live.get(role, "")
            if not new or new == current:
                continue
            self.log(
                f"SP drift for {role}: {current or '<unset>'} -> {new}; "
                f"writing to {overrides_path(self.cfg.target, bundle_dir=self.bundle_dir)}"
            )
            if self.dry_run:
                changed = True
                continue
            write_override(self.cfg.target, var_name, new, bundle_dir=self.bundle_dir)
            os.environ[f"BUNDLE_VAR_{var_name}"] = new
            if role == "reviewer":
                self.cfg.reviewer_sp_client_id = new
            else:
                self.cfg.agent_sp_client_id = new
            changed = True

        if changed and not self.dry_run:
            self.log(
                "NOTE: also update your env file (or CI variables) so future runs "
                "pick up the new UUIDs without re-running this scrub:"
            )
            self.log(
                f"  export BUNDLE_VAR_reviewer_sp_client_id="
                f"{self.cfg.reviewer_sp_client_id}"
            )
            self.log(
                f"  export BUNDLE_VAR_agent_sp_client_id="
                f"{self.cfg.agent_sp_client_id}"
            )
        elif not changed:
            self.log("SP UUIDs match live apps — no override write")
        return changed

    # ── Fresh-workspace app bootstrap (app SPs must exist before grants) ──

    def bootstrap_apps(self) -> list[str]:
        """Create each app WITHOUT compute when it does not exist yet.

        Five bundles deploy before `apps` and grant to the two app service
        principals: the schema grants, the warehouse CAN_USE, the experiment
        and pipeline permissions. On a brand-new workspace those principals do
        not exist until the apps bundle creates the apps, so the first deploy
        failed at the very first bundle ("Principal: ServicePrincipalName(
        PENDING) does not exist"). Creating each app first gives it its service
        principal, which sync_sp_client_ids then exports for every bundle; the
        apps bundle adopts the app with `bundle deployment bind`
        (bind_existing_apps) rather than failing to create it again.

        A no-op where both apps exist. Returns the names it created.
        """
        from databricks.sdk.service.apps import App

        created: list[str] = []
        for name in (self.cfg.reviewer_app_name, self.cfg.agent_app_name):
            try:
                self.w.apps.get(name=name)
                continue
            except NotFound:
                pass
            self.log(
                f"Fresh workspace: creating app {name!r} without compute, so its "
                "service principal exists before the bundles grant to it"
            )
            created.append(name)
            if self.dry_run:
                continue
            # Not create_and_wait: that polls for compute ACTIVE, which never
            # comes for an app created without compute. The apps bundle deploys
            # and starts it later in the run.
            self.w.apps.create(app=App(name=name), no_compute=True)
        if created and not self.dry_run:
            self._wait_for_app_service_principals(created)
        return created

    def _wait_for_app_service_principals(
        self, names: list[str], timeout_s: float = 300.0, poll_s: float = 5.0
    ) -> None:
        """Block until every app in `names` reports its service principal."""
        deadline = time.monotonic() + timeout_s
        pending = set(names)
        while pending:
            for name in sorted(pending):
                try:
                    app = self.w.apps.get(name=name)
                except NotFound:
                    continue
                if getattr(app, "service_principal_client_id", ""):
                    pending.discard(name)
            if not pending:
                return
            if time.monotonic() >= deadline:
                raise SystemExit(
                    f"apps {sorted(pending)} were created but report no service "
                    f"principal after {int(timeout_s)}s"
                )
            time.sleep(poll_s)

    def bind_existing_apps(self) -> list[str]:
        """Adopt apps that exist in the workspace but not in this bundle's state.

        An app this bundle already manages carries an `id` in `bundle summary`;
        one it would create does not. Deploying over an app that exists but is
        unmanaged fails with "already exists", which is what a bootstrapped app
        (see bootstrap_apps) looks like, including on a rerun after a first
        deploy that stopped partway. Returns the names it bound.
        """
        summary = _bundle_summary(self.cfg.target, self.bundle_dir)
        apps = (summary.get("resources") or {}).get("apps") or {}
        bound: list[str] = []
        for key, spec in apps.items():
            spec = spec or {}
            name = spec.get("name")
            if not name or spec.get("id"):
                continue
            try:
                self.w.apps.get(name=name)
            except NotFound:
                continue  # absent: the deploy creates it
            cmd = [
                "databricks",
                "bundle",
                "deployment",
                "bind",
                key,
                name,
                "-t",
                self.cfg.target,
                "--auto-approve",
            ]
            self.log(f"$ (cd {self.bundle_dir}) {' '.join(cmd)}")
            bound.append(name)
            if not self.dry_run:
                subprocess.run(cmd, cwd=self.bundle_dir, check=True)
        return bound

    # ── Orphan-grant scrub (terraform refuses to update grants whose ──────
    # ── existing principal no longer resolves in the workspace) ───────────

    def _live_sp_uuids(self) -> set[str]:
        """All currently-resolvable workspace SP application_ids.

        Used to identify principals on grants/permissions that have been
        rotated out and now block ``terraform apply``.
        """
        try:
            return {
                sp.application_id
                for sp in self.w.service_principals.list()
                if sp.application_id
            }
        except Exception as e:
            self.log(f"  could not list workspace service principals: {e}")
            return set()

    def _scrub_uc_grants(
        self,
        securable_type: SecurableType,
        full_name: str,
        live_sps: set[str],
    ) -> int:
        """Revoke UUID-shaped principal grants on a UC securable when the
        principal is no longer in the workspace. Returns count revoked.

        ``GrantsAPI.get`` types ``securable_type`` as ``str`` and f-strings
        it into the URL path. Passing the enum directly works on Python
        3.10/3.11 (where ``str(SecurableType.SCHEMA) == "SCHEMA"``) but
        breaks on 3.14 where ``str()`` returns ``"SecurableType.SCHEMA"``.
        Always send ``.value`` to be safe across Python versions.
        """
        st = securable_type.value
        try:
            perms = self.w.grants.get(securable_type=st, full_name=full_name)
        except NotFound:
            self.log(f"  {full_name}: not found, skipping")
            return 0
        except Exception as e:
            self.log(f"  could not read grants on {full_name}: {e}")
            return 0

        orphans: list[PermissionsChange] = []
        for assignment in perms.privilege_assignments or []:
            principal = assignment.principal or ""
            if not _looks_like_uuid(principal):
                continue
            if principal in live_sps:
                continue
            orphans.append(
                PermissionsChange(
                    principal=principal,
                    remove=list(assignment.privileges or []),
                )
            )

        if not orphans:
            self.log(f"  {full_name}: no orphan grants")
            return 0
        self.log(
            f"  {full_name}: revoking {len(orphans)} orphan principal(s): "
            + ", ".join(o.principal for o in orphans if o.principal)
        )
        if self.dry_run:
            return len(orphans)
        try:
            self.w.grants.update(
                securable_type=st,
                full_name=full_name,
                changes=orphans,
            )
        except Exception as e:
            self.log(f"  WARNING: revoke on {full_name} failed: {e}")
            return 0
        return len(orphans)

    def _scrub_workspace_perms(
        self,
        request_object_type: str,
        request_object_id: str,
        live_sps: set[str],
    ) -> int:
        """Strip UUID-shaped orphan SP entries from a workspace object's
        permissions ACL, preserving every non-orphan, non-inherited entry.
        Returns count of orphan entries removed."""
        if not request_object_id:
            return 0
        try:
            current = self.w.permissions.get(
                request_object_type=request_object_type,
                request_object_id=request_object_id,
            )
        except NotFound:
            self.log(
                f"  {request_object_type}/{request_object_id}: not found, " "skipping"
            )
            return 0
        except Exception as e:
            self.log(
                f"  could not read perms on {request_object_type}/"
                f"{request_object_id}: {e}"
            )
            return 0

        keep: list[AccessControlRequest] = []
        orphan_principals: list[str] = []
        for entry in current.access_control_list or []:
            sp_id = entry.service_principal_name or ""
            user = entry.user_name or ""
            grp = entry.group_name or ""
            is_orphan_sp = sp_id and _looks_like_uuid(sp_id) and sp_id not in live_sps
            if is_orphan_sp:
                orphan_principals.append(sp_id)
                continue
            # Preserve every non-inherited explicit permission this entry
            # holds. `permissions.set` replaces the explicit ACL with what
            # we send, so we have to send the full keep-list back.
            for ap in entry.all_permissions or []:
                if ap.inherited:
                    continue
                req = AccessControlRequest(permission_level=ap.permission_level)
                if sp_id:
                    req.service_principal_name = sp_id
                elif user:
                    req.user_name = user
                elif grp:
                    req.group_name = grp
                keep.append(req)

        if not orphan_principals:
            self.log(f"  {request_object_type}/{request_object_id}: no orphan perms")
            return 0
        self.log(
            f"  {request_object_type}/{request_object_id}: removing "
            f"{len(orphan_principals)} orphan principal(s) "
            f"({', '.join(orphan_principals)}); keeping {len(keep)} entries"
        )
        if self.dry_run:
            return len(orphan_principals)
        try:
            self.w.permissions.set(
                request_object_type=request_object_type,
                request_object_id=request_object_id,
                access_control_list=keep,
            )
        except Exception as e:
            self.log(
                f"  WARNING: revoke on {request_object_type}/"
                f"{request_object_id} failed: {e}"
            )
            return 0
        return len(orphan_principals)

    def _mlflow_experiment_id(self, path: str) -> str:
        try:
            resp = self.w.experiments.get_by_name(experiment_name=path)
        except NotFound:
            return ""
        except Exception as e:
            self.log(f"  could not resolve experiment {path}: {e}")
            return ""
        exp = getattr(resp, "experiment", None)
        return (exp and exp.experiment_id) or ""

    def _pipeline_id(self, name: str) -> str:
        try:
            for p in self.w.pipelines.list_pipelines(filter=f"name LIKE '{name}'"):
                if p.name == name:
                    return p.pipeline_id or ""
        except Exception as e:
            self.log(f"  could not resolve pipeline {name}: {e}")
        return ""

    def _warehouse_id(self, name: str) -> str:
        try:
            for wh in self.w.warehouses.list():
                if wh.name == name:
                    return wh.id or ""
        except Exception as e:
            self.log(f"  could not resolve warehouse {name}: {e}")
        return ""

    def ensure_experiment_parents(
        self,
        *,
        mlflow_experiment_paths: tuple[str, ...] = MLFLOW_EXPERIMENT_PATHS,
    ) -> None:
        """Create the workspace folder the MLflow experiments live in.

        `POST /api/2.0/mlflow/experiments/create` does NOT create missing parent
        directories — it 404s with "Parent directory does not exist" — and a
        workspace folder is not a DAB resource type, so nothing in the bundle
        makes it. On a workspace where the folder happens to exist already this
        never shows up; it surfaced the moment the experiments moved to a new
        path, where all three failed and took the mlflow bundle with them.

        mkdirs is idempotent and creates intermediates, so this is a no-op on
        every subsequent deploy.
        """
        parents = sorted({posixpath.dirname(p) for p in mlflow_experiment_paths if p})
        for parent in parents:
            if not parent or parent == "/":
                continue
            self.log(f"Ensuring workspace folder {parent} (MLflow experiment parent)")
            if self.dry_run:
                continue
            try:
                self.w.workspace.mkdirs(parent)
            except Exception as e:  # noqa: BLE001
                # Never fail the deploy here: if the folder exists but is not
                # readable by this principal, the create below will say so with
                # a better message than a mkdirs error would.
                self.log(f"  could not create {parent}: {e}")

    def scrub_orphan_grants(
        self,
        *,
        mlflow_experiment_paths: tuple[str, ...] | None = None,
        registered_model_name: str | None = None,
    ) -> int:
        """Revoke UUID grants/permissions whose principal no longer exists.

        The SPs that run our apps change. Old grants linger on the
        UC and workspace permissions APIs even after the SP itself is
        gone, and Terraform's ``databricks_grants`` / ``databricks_permissions``
        resources fail on the next plan with "Could not find principal
        with name <uuid>". This scrub iterates the bundle's managed
        surface, identifies UUID-shaped principals that aren't in the
        live SP list, and revokes them — making subsequent
        ``terraform apply`` succeed without manual REVOKE or
        ``terraform state rm``. Idempotent.

        Only THIS target's objects. The experiments and the model carry the
        target's name_suffix (bundles/mlflow/resources/mlflow.yml). Scrubbing
        the unsuffixed paths made every dev deploy rewrite prod's experiment
        ACLs (permissions.set replaces the whole list), and it would have made
        staging's do the same; the model lookup never found dev's own.
        """
        suffix = self.cfg.name_suffix
        if mlflow_experiment_paths is None:
            mlflow_experiment_paths = tuple(
                f"{path}{suffix}" for path in MLFLOW_EXPERIMENT_PATHS
            )
        if registered_model_name is None:
            registered_model_name = f"lakercm_agent{suffix}"
        live_sps = self._live_sp_uuids()
        if not live_sps:
            self.log("Skipping orphan-grant scrub: workspace SP list unavailable")
            return 0
        self.log(f"Scrubbing orphan grants (live workspace SP count: {len(live_sps)})")

        total = 0

        # 1. UC schema
        total += self._scrub_uc_grants(
            SecurableType.SCHEMA,
            f"{self.cfg.catalog}.{self.cfg.schema}",
            live_sps,
        )
        # 2. UC registered model — bundle declares grants under FUNCTION
        total += self._scrub_uc_grants(
            SecurableType.FUNCTION,
            f"{self.cfg.catalog}.{self.cfg.schema}.{registered_model_name}",
            live_sps,
        )
        # 3. MLflow experiments (legacy inert + prod + eval — SP grants live on
        #    all three; a stale UUID on any one would fail `terraform apply`).
        #    Paths that don't resolve in this workspace return an empty id
        #    and no-op.
        for _exp_path in mlflow_experiment_paths:
            exp_id = self._mlflow_experiment_id(_exp_path)
            total += self._scrub_workspace_perms("experiments", exp_id, live_sps)
        # 4. DLT pipeline (the documents pipeline; analytics pipeline has
        #    no SP grants attached today, so we skip it).
        pipeline_id = self._pipeline_id(self.cfg.documents_pipeline_name)
        total += self._scrub_workspace_perms("pipelines", pipeline_id, live_sps)
        # 5. SQL warehouses — both bundle-managed ones, by their RESOLVED names
        #    (a hardcoded default made a dev deploy scrub prod's warehouse).
        for wh_name in (self.cfg.app_warehouse_name, self.cfg.rt_warehouse_name):
            warehouse_id = self._warehouse_id(wh_name)
            total += self._scrub_workspace_perms(
                "sql/warehouses", warehouse_id, live_sps
            )

        self.log(f"Orphan-grant scrub complete: {total} entries removed")
        return total

    # ── Catalog GRANTs ────────────────────────────────────────────────────

    def provision_catalog_grants(self) -> None:
        """Reconcile the UC grants the bundle can't declare (grant_catalog_perms).

        Two, both idempotent SQL via the app warehouse: USE_CATALOG for the
        reviewer + agent SPs (the catalog is workspace-managed, so declaring it
        as a bundle resource would risk Terraform touching other catalog
        properties we don't own), and ALL PRIVILEGES on THIS schema for the
        deploying principal — the write access the post-deploy provisioning
        (reference-table MERGE, semantic-layer CREATE OR REPLACE) needs when a
        different identity owns the schema (a laptop rebuild adopted into CD's
        state). The UC-privilege sibling of adopt_preexisting_resources. Wired
        here so every deploy reconciles grants.
        """
        if not self.cfg.reviewer_sp_client_id or not self.cfg.agent_sp_client_id:
            self.log(
                "Skipping catalog GRANTs: reviewer_sp_client_id or "
                "agent_sp_client_id is empty"
            )
            return
        cmd = [
            sys.executable,
            str(REPO_ROOT / "scripts" / "grant_catalog_perms.py"),
            "--catalog",
            self.cfg.catalog,
            "--schema",
            # So the deployer self-grants ALL PRIVILEGES on THIS schema (see
            # grant_catalog_perms) — the write access the seed/semantic-layer
            # provisioning needs when a different identity owns the schema.
            self.cfg.schema,
            "--warehouse-name",
            # The standard warehouse: GRANT cannot run on the RT one.
            self.cfg.app_warehouse_name,
            "--reviewer-sp",
            self.cfg.reviewer_sp_client_id,
            "--agent-sp",
            self.cfg.agent_sp_client_id,
        ]
        self.log(f"$ {' '.join(cmd)}")
        if self.dry_run:
            return
        subprocess.run(cmd, cwd=REPO_ROOT, check=True)

    # ── Payer-policy corpus on Lakebase ──────────────────────────────

    def seed_policy_corpus(self) -> None:
        """Seed public.policy_chunks on this target's branch, strictly.

        The agent's search_payer_policy reads the corpus from Lakebase only,
        and no deploy step builds a Vector Search index. The reviewer's
        boot seeds the corpus too, bounded and never fatal. This is the strict
        half: it waits for the
        table the reviewer's boot migration creates, is a no-op when the loaded
        revision is current, and otherwise embeds and loads as the deployer. Any
        failure exits non-zero, so a bad seed fails the deploy.

        It grants nothing. The deployer's own write is checked (verify_self),
        not assumed, and the agent's SELECT is the reviewer boot's reconcile
        (reviewer_app/migrations/checkpoint_reads.py).

        Never on a preview slot (no worker Postgres connection):
        factory_preview.py rolls a slot's apps itself and doesn't run this, and
        policy_corpus.py refuses a pvN branch.
        """
        cmd = [
            sys.executable,
            str(REPO_ROOT / "reviewer_app" / "services" / "policy_corpus.py"),
            "--endpoint",
            self.cfg.endpoint_name,
            "--strict",
        ]
        host = (self.cfg.pg_host or "").strip()
        if host and host != "PENDING":
            cmd += ["--host", host]
        # The deployer connects as itself: a PGUSER left in this process's env
        # (a laptop's reviewer settings) must not stand in for it.
        env = dict(os.environ)
        env.pop("PGUSER", None)
        self.log(f"$ {' '.join(cmd)}")
        if self.dry_run:
            return
        subprocess.run(cmd, cwd=REPO_ROOT, env=env, check=True)

    # ── Semantic layer (metric views) ─────────────────────────────────────

    def provision_semantic_layer(self, *, if_missing: bool = False) -> None:
        """Create/refresh the review_metrics + document_ops_metrics +
        claims_coding_metrics metric views and the trusted Genie TVFs.

        Metric views are not a DAB resource type, so they can't ride the
        pipelines bundle. Shells out to scripts/create_semantic_layer.py
        (idempotent CREATE OR REPLACE; triggers one documents- and one
        analytics-pipeline update first so the source tables — gold_claim_codes
        and the fact_* tables — exist before the views compile).

        `if_missing` is the apps bundle's run: on a new environment the
        pipelines bundle skips the analytics objects (the Lakebase mirrors they
        need come from reverse_cdf, after the apps start), and this adds them.
        It is a no-op once they exist.

        Both passes carry the resolved auto_verdict_threshold, which
        pending_queue_breakdown's confidence columns use. A blank value
        is refused here, dry run included, before anything runs.
        """
        threshold = (self.cfg.auto_verdict_threshold or "").strip()
        if not threshold:
            raise RuntimeError(
                f"variable 'auto_verdict_threshold' is empty in target "
                f"{self.cfg.target!r}: the semantic layer's pending_queue_breakdown "
                "needs it (bundles/_shared/variables.yml)."
            )
        cmd = [
            sys.executable,
            str(REPO_ROOT / "scripts" / "create_semantic_layer.py"),
            "--catalog",
            self.cfg.catalog,
            "--schema",
            self.cfg.schema,
            "--warehouse-name",
            self.cfg.app_warehouse_name,
            "--analytics-pipeline-name",
            self.cfg.analytics_pipeline_name,
            "--documents-pipeline-name",
            self.cfg.documents_pipeline_name,
            "--auto-verdict-threshold",
            threshold,
        ]
        if if_missing:
            cmd.append("--if-missing")
        self.log(f"$ {' '.join(cmd)}")
        if self.dry_run:
            return
        subprocess.run(cmd, cwd=REPO_ROOT, check=True)

    # ── UC -> Lakebase forward sync (the copy of gold the apps read) ───────

    def refresh_forward_sync(self) -> None:
        """Update the Lakebase copy of gold_extraction_labels, then grant the apps.

        dev's copy is TRIGGERED (bundles/lakebase_sync), so a deploy asks for the
        update that fills it; and the sync service owns the schema and table it
        creates, so the app grants must be re-asserted afterwards. Shells out to
        scripts/refresh_forward_sync.py (idempotent; a grant it cannot make is a
        warning, not a failed deploy).
        """
        cmd = [
            sys.executable,
            str(REPO_ROOT / "scripts" / "refresh_forward_sync.py"),
            "--catalog",
            self.cfg.catalog,
            "--schema",
            self.cfg.schema,
            # The target's own endpoint. Without it the script fell back to the
            # prod project/branch, because those come from the target block and
            # never reach the env file.
            "--endpoint",
            self.cfg.endpoint_name,
        ]
        self.log(f"$ {' '.join(cmd)}")
        if self.dry_run:
            return
        subprocess.run(cmd, cwd=REPO_ROOT, check=True)

    # ── Lakebase -> UC change data feed (the analytics pipeline's sources) ─

    def provision_reverse_cdf(self) -> None:
        """Create the change data feed from the reviewer app's Postgres tables
        to the lb_*_history mirror tables the analytics pipeline reads.

        A CDF config has API, CLI and terraform support but no DAB resource
        type, and it needs the tables the reviewer app's migrations create, so
        it runs after the apps start. Shells out to scripts/create_reverse_cdf.py
        (idempotent; waits for the mirror tables).
        """
        cmd = [
            sys.executable,
            str(REPO_ROOT / "scripts" / "create_reverse_cdf.py"),
            "--project",
            self.cfg.project_id,
            "--branch",
            self.cfg.branch_id,
            "--catalog",
            self.cfg.catalog,
            "--schema",
            self.cfg.schema,
        ]
        self.log(f"$ {' '.join(cmd)}")
        if self.dry_run:
            return
        subprocess.run(cmd, cwd=REPO_ROOT, check=True)

    # ── PHI governance layer (mask UDFs + secure view) ────────────────────

    def provision_governance_layer(self, *, if_missing: bool = False) -> None:
        """Create/refresh the PHI mask UDFs + the gold_claim_codes_secure and
        dim_document_secure dynamic views.

        UC functions and views are not DAB resource types, so — like the
        semantic layer — they're CREATEd via idempotent SQL through the app
        warehouse. Runs after the pipelines bundle because the view reads the
        DLT-materialized gold_claim_codes. Shells out to
        scripts/create_governance_layer.py.

        `if_missing` is the apps bundle's run, after its analytics_layer: on a
        new environment dim_document doesn't exist at the pipelines bundle's
        run, so dim_document_secure is added here, before the genie bundle
        needs it. It is a no-op once the view exists.
        """
        cmd = [
            sys.executable,
            str(REPO_ROOT / "scripts" / "create_governance_layer.py"),
            "--catalog",
            self.cfg.catalog,
            "--schema",
            self.cfg.schema,
            "--warehouse-name",
            self.cfg.app_warehouse_name,
        ]
        cmd += ["--phi-group", self.cfg.phi_reader_group]
        if if_missing:
            cmd.append("--if-missing")
        self.log(f"$ {' '.join(cmd)}")
        if self.dry_run:
            return
        subprocess.run(cmd, cwd=REPO_ROOT, check=True)

    def run_layer_script(self, stem: str) -> None:
        """The generic `layer:<stem>` deploy step.

        Runs scripts/<stem>.py the way provision_governance_layer runs its
        script: with --catalog, --schema, --warehouse-name and --phi-group, and
        the script resolves anything else itself. A new layer script then needs
        only a `layer:<stem>` entry in its bundle's pre or post steps
        (bundle_registry.py). A stem that isn't ^[a-z0-9_]+$, or names no
        script, exits 2 before anything runs, in a dry run too.
        """
        script = REPO_ROOT / "scripts" / f"{stem}.py"
        if not LAYER_STEM.fullmatch(stem):
            problem = f"{stem!r} must match {LAYER_STEM.pattern}"
        elif not script.is_file():
            problem = f"scripts/{stem}.py does not exist"
        else:
            problem = ""
        if problem:
            print(f"error: deploy step layer:{stem}: {problem}", file=sys.stderr)
            raise SystemExit(2)
        cmd = [
            sys.executable,
            str(script),
            "--catalog",
            self.cfg.catalog,
            "--schema",
            self.cfg.schema,
            "--warehouse-name",
            self.cfg.app_warehouse_name,
            "--phi-group",
            self.cfg.phi_reader_group,
        ]
        self.log(f"$ {' '.join(cmd)}")
        if self.dry_run:
            return
        subprocess.run(cmd, cwd=REPO_ROOT, check=True)

    # ── Reference data (code-set tables) ──────────────────────────────────

    def provision_reference_data(self) -> None:
        """Seed the synthetic ICD-10-CM / CPT-HCPCS code-set reference tables
        the code-grounding silver step validates against.

        Reference tables are plain UC Delta tables, not a DAB resource type,
        so — like the semantic layer — they're CREATEd via idempotent SQL
        through the app warehouse. Shells out to scripts/seed_reference_data.py.
        """
        cmd = [
            sys.executable,
            str(REPO_ROOT / "scripts" / "seed_reference_data.py"),
            "--catalog",
            self.cfg.catalog,
            "--schema",
            self.cfg.schema,
            "--warehouse-name",
            self.cfg.app_warehouse_name,
        ]
        self.log(f"$ {' '.join(cmd)}")
        if self.dry_run:
            return
        subprocess.run(cmd, cwd=REPO_ROOT, check=True)

    # ── The Denial Trends demo (scripts/denials_demo.py) ──────────────

    def seed_denials_demo(self) -> None:
        """reference_data's seed_denials_demo post step: claim_outcomes and the
        denial_metrics metric view, each only if missing, wherever this bundle
        declares the demo schema (dev). After seed_reference_data, whose
        ref_cpt_hcpcs and ref_carc the generator reads. The deployer's grant
        on the schema comes first (grant_demo_schema_to_deployer)."""
        if self.dry_run:
            self.log("$ scripts/denials_demo.py seed (dry run, no grant check)")
            return
        schemas = (
            _bundle_summary(self.cfg.target, self.bundle_dir).get("resources") or {}
        ).get("schemas") or {}
        if "denials_demo" not in schemas:
            self.log(f"No denials demo schema on {self.cfg.target}: seed skipped")
            return
        self.grant_demo_schema_to_deployer()
        cmd = [
            sys.executable,
            str(REPO_ROOT / "scripts" / "denials_demo.py"),
            "seed",
            "--catalog",
            self.cfg.catalog,
            "--ref-schema",
            self.cfg.schema,
            "--warehouse-name",
            self.cfg.app_warehouse_name,
        ]
        self.log(f"$ {' '.join(cmd)}")
        subprocess.run(cmd, cwd=REPO_ROOT, check=True)

    def grant_demo_schema_to_deployer(self) -> None:
        """Before the seed: when the demo schema's owner isn't the
        deployer, the deployer grants ITSELF denials_demo.DEPLOYER_SCHEMA_PRIVILEGES
        on it, through the catalog MANAGE it holds (and its USE_CATALOG, which
        exercising MANAGE needs).

        The demo schema was made by hand and keeps its owner: the adopt pass
        binds it, nothing transfers it. Before this, the seed's first
        CREATE TABLE IF NOT EXISTS failed with PERMISSION_DENIED: MANAGE
        "doesn't automatically grant all privileges".

        One PermissionsChange, adding to the deployer's own direct grants on
        this schema and nobody else's. Adding a privilege it holds changes
        nothing, so every deploy can run it. An owner the deployer is changes
        nothing either. Any failure to read the owner or to grant stops the
        deploy before the seed, naming the schema and the privileges.
        """
        full_name = f"{self.cfg.catalog}.{denials_demo.SCHEMA}"
        names = ", ".join(denials_demo.DEPLOYER_SCHEMA_PRIVILEGES)
        try:
            deployer = self.w.current_user.me().user_name or ""
            owner = self.w.schemas.get(full_name=full_name).owner or ""
        except Exception as e:
            raise RuntimeError(
                f"could not read the deploying identity or the owner of "
                f"{full_name}, so {names} weren't granted and its seed didn't "
                f"run: {e}"
            ) from e
        if not deployer:
            raise RuntimeError(
                f"the deploying identity has no user name, so {names} on "
                f"{full_name} can't be granted and its seed didn't run"
            )
        if owner == deployer:
            self.log(f"  {full_name}: the deployer owns it, so nothing is granted")
            return
        self.log(
            f"  {full_name}: not owned by the deployer; granting the deployer "
            f"({deployer}) {names}"
        )
        try:
            self.w.grants.update(
                securable_type=SecurableType.SCHEMA.value,
                full_name=full_name,
                changes=[
                    PermissionsChange(
                        principal=deployer,
                        add=[
                            Privilege(p)
                            for p in denials_demo.DEPLOYER_SCHEMA_PRIVILEGES
                        ],
                    )
                ],
            )
        except Exception as e:
            raise RuntimeError(
                f"could not grant {names} on {full_name} to the deployer "
                f"({deployer}), so its seed didn't run: {e}"
            ) from e

    def _demo_live_title(self, rtype: str, object_id: str) -> str | None:
        """The live title of a pinned demo object, or None when there's none
        (missing, or in the trash)."""
        try:
            if rtype == "genie_spaces":
                obj = self.w.genie.get_space(space_id=object_id)
                title = obj.title
            elif rtype == "dashboards":
                obj = self.w.lakeview.get(dashboard_id=object_id)
                title = obj.display_name
            elif rtype == "alerts":
                obj = self.w.alerts_v2.get_alert(id=object_id)
                title = obj.display_name
            else:
                raise ValueError(f"no live read for {rtype}")
        except NotFound:
            return None
        state = str(getattr(obj, "lifecycle_state", "") or "").upper()
        if "TRASH" in state or "DELETE" in state:
            return None
        return title or ""

    def plan_guard(self) -> None:
        """Stop this bundle's deploy if its plan deletes or recreates anything.

        Binds what the adopt pass can first, so the plan compares against the
        live objects, then reads `bundle plan -o json`: any action but skip,
        create or update fails the deploy before it writes, as does
        any action but skip on the demo alert, and so does output the
        guard can't read: blank, not JSON, no `plan` object, or a declared
        resource missing from it (denials_demo.plan_problems). A bundle
        that declares no resources on this target isn't planned.
        """
        if self.dry_run:
            self.log("plan guard (dry run): not planned")
            return
        summary = _bundle_summary(self.cfg.target, self.bundle_dir)
        resources = summary.get("resources") or {}
        if not any(resources.values()):
            return
        self.adopt_preexisting_resources()
        cmd = ["databricks", "bundle", "plan", "-t", self.cfg.target, "-o", "json"]
        self.log(f"$ (cd {self.bundle_dir}) {' '.join(cmd)}")
        proc = subprocess.run(
            cmd, cwd=self.bundle_dir, capture_output=True, text=True, check=False
        )
        if proc.returncode != 0:
            sys.stderr.write(proc.stderr)
            raise RuntimeError(
                f"plan guard: `bundle plan` failed (exit {proc.returncode}), so "
                f"{self.bundle_name} isn't deployed"
            )
        problems = denials_demo.plan_problems(
            proc.stdout, denials_demo.declared_plan_keys(resources)
        )
        if problems:
            raise RuntimeError(
                f"plan guard: {self.bundle_name}'s plan would delete or recreate "
                "something or write the demo alert, or the guard can't read it, "
                "so nothing was deployed:"
                "\n  - " + "\n  - ".join(problems)
            )
        self.log("plan guard: no delete or recreate")

    def bind_demo_objects(self) -> None:
        """The demos bundle's demos_bind pre step.

        Binds the Genie space, the dashboard and the alert by their pinned ids
        (scripts/denials_demo.py PINNED), each only when state lacks it and its
        live title is the declared one; refuses, binding nothing, on an empty
        owner variable, an empty or unknown id, or a title mismatch. Then the
        plan guard. A failure fails the deploy before `demos` deploys.
        """
        if self.dry_run:
            self.log("demos_bind (dry run): nothing bound")
            return
        summary = _bundle_summary(self.cfg.target, self.bundle_dir)
        binds = denials_demo.check_pins(
            summary.get("resources") or {}, _vars(summary), self._demo_live_title
        )
        for key, object_id in binds:
            cmd = [
                "databricks",
                "bundle",
                "deployment",
                "bind",
                key,
                object_id,
                "-t",
                self.cfg.target,
                "--auto-approve",
            ]
            self.log(f"  demos_bind: binding {key} -> {object_id}")
            subprocess.run(cmd, cwd=self.bundle_dir, check=True)
        if not binds:
            self.log("  demos_bind: all three are in state already")
        self.plan_guard()

    def build_site_app(self) -> None:
        """The demos bundle's site_build pre step: site/ into the app's
        gitignored site/ folder, which the bundle syncs (bundles/demos)."""
        out = self.bundle_dir / "site_app" / "site"
        cmd = [
            sys.executable,
            str(REPO_ROOT / "site" / "build.py"),
            "--out",
            str(out),
            "--ref",
            "dev",
        ]
        self.log(f"$ {' '.join(cmd)}")
        subprocess.run(cmd, cwd=REPO_ROOT, check=True)

    def roll_site_app(self) -> None:
        """The demos bundle's site_roll post step: deploy lakercm-site-dev's new
        source with `bundle run`, then start it if it isn't running. A failed
        roll fails the deploy, as the ontobricks roll does."""
        cmd = ["databricks", "bundle", "run", "lakercm_site", "-t", self.cfg.target]
        self.log(f"$ {' '.join(cmd)}")
        if self.dry_run:
            return
        try:
            subprocess.run(cmd, cwd=self.bundle_dir, check=True)
        except subprocess.CalledProcessError as e:
            raise RuntimeError(f"site app roll failed: {e}") from e
        name = "lakercm-site-dev"
        state = self._app_state(name)
        if state and "ACTIVE" in state.upper():
            return
        self.log(f"Starting app {name!r} (current state: {state or 'unknown'})")
        self.w.apps.start_and_wait(name=name)

    def bootstrap_ontobricks(
        self, rebuild: bool = False, reimport: bool = False
    ) -> None:
        """Make a freshly deployed OntoBricks app into a queryable graph.

        The app's own SP must hold CAN_MANAGE on the app before OntoBricks'
        permission middleware can resolve ANY admin, and DAB cannot declare that
        (an app's service_principal_client_id is a read-only API output with no
        bundle-schema field, and the SP does not exist until the app does). The
        registry's Postgres tables likewise only exist after an HTTP initialise.
        Shells out to scripts/bootstrap_ontobricks.py, which is idempotent: it
        re-runs to a no-op once the domain is published.

        That no-op is why `reimport` exists. The script distinguishes two
        reasons to do work again: `--rebuild` when the DATA changed (new
        documents landed) and `--reimport` when the ONTOLOGY DEFINITION changed
        (a new class or relationship in lakercm_domain_content.py). Only rebuild
        was ever reachable from a deploy, so adding a class -- as the Patient
        node did -- deployed to a silent no-op: the code shipped, the graph kept
        its old shape, and nothing said so. An ontology change now has a path
        through CD instead of depending on someone remembering a manual run.
        """
        cmd = [
            sys.executable,
            str(REPO_ROOT / "scripts" / "bootstrap_ontobricks.py"),
            "--catalog",
            self.cfg.catalog,
            "--schema",
            self.cfg.schema,
            "--app-name",
            self.cfg.ontobricks_app_name,
            # The registry schema is a target-scoped bundle variable
            # (ontobricks_registry_dev), so it does NOT reach a shelled-out
            # script through the environment — pass it, or the script falls back
            # to the unsuffixed default and grants against a schema that does
            # not exist.
            "--registry-schema",
            self.cfg.ontobricks_registry_schema,
        ]
        if rebuild:
            cmd.append("--rebuild")
        if reimport:
            cmd.append("--reimport")
        self.log(f"$ {' '.join(cmd)}")
        if self.dry_run:
            return
        subprocess.run(cmd, cwd=REPO_ROOT, check=True)

    def verify_corpus_integrity(self, warn_only: bool = False) -> None:
        """Assert the documents in the schema are the ones the demo is built for.

        The reference terminology is a closed world (seed_reference_data), and a
        document carrying a code outside it can never auto-verify however well
        it was extracted. Nothing used to say so: a foreign corpus read as an
        extraction failure. Shells out to scripts/verify_corpus_integrity.py,
        which also rejects real insurer names — those become Payer nodes in the
        knowledge graph.

        Non-fatal when *warn_only*: an empty schema (a first deploy, before the
        generator has run) has nothing to verify and must not fail the deploy.
        """
        cmd = [
            sys.executable,
            str(REPO_ROOT / "scripts" / "verify_corpus_integrity.py"),
            "--catalog",
            self.cfg.catalog,
            "--schema",
            self.cfg.schema,
            "--warehouse-name",
            self.cfg.app_warehouse_name,
        ]
        if warn_only:
            cmd.append("--warn-only")
        self.log(f"$ {' '.join(cmd)}")
        if self.dry_run:
            return
        subprocess.run(cmd, cwd=REPO_ROOT, check=True)

    # ── Observability alerts ──────────────────────────────────────────────

    def trace_alert_pause_status(self) -> str:
        """UNPAUSED when the trace alerts may run on this target, else PAUSED.

        UNPAUSED needs both: the target's schedule_pause_status is UNPAUSED
        (dev and staging keep them PAUSED, as before), and a read-only check
        finds every TRACE_ALERT_TABLES table under the same catalog and schema
        the alert queries use. A missing table, an answer that isn't a plain
        True, or any error in the check gives PAUSED: an alert over a missing
        table is in ERROR on every run, and every run emails.
        """
        if self.cfg.schedule_pause_status != "UNPAUSED":
            self.log(
                f"Trace alerts: PAUSED (schedule_pause_status is "
                f"{self.cfg.schedule_pause_status!r} on {self.cfg.target})"
            )
            return "PAUSED"
        if self.dry_run:
            self.log("Trace alerts: PAUSED (dry run: the trace tables aren't checked)")
            return "PAUSED"
        missing = []
        for table in TRACE_ALERT_TABLES:
            full_name = f"{self.cfg.catalog}.{self.cfg.schema}.{table}"
            try:
                found = self.w.tables.exists(full_name=full_name).table_exists
            except Exception as e:  # noqa: BLE001 - any failure fails closed
                self.log(
                    f"Trace alerts: PAUSED (checking {full_name} failed: "
                    f"{type(e).__name__}: {e})"
                )
                return "PAUSED"
            if found is not True:
                missing.append(full_name)
        if missing:
            self.log(
                f"Trace alerts: PAUSED (missing: {', '.join(missing)}; the first "
                "deploy after they all exist unpauses them)"
            )
            return "PAUSED"
        # exists() can answer True while a read still fails: a VIEW, or a
        # missing grant. The alerts read through the app warehouse, so
        # each object is read there once, with no rows, before they run.
        warehouse_id = self._warehouse_id(self.cfg.app_warehouse_name)
        if not warehouse_id:
            self.log(
                f"Trace alerts: PAUSED (warehouse {self.cfg.app_warehouse_name} "
                "not found, so the trace tables can't be read)"
            )
            return "PAUSED"
        for table in TRACE_ALERT_TABLES:
            full_name = f"{self.cfg.catalog}.{self.cfg.schema}.{table}"
            problem = self._read_problem(warehouse_id, full_name)
            if problem:
                self.log(
                    f"Trace alerts: PAUSED (reading {full_name} failed: {problem})"
                )
                return "PAUSED"
        self.log(
            "Trace alerts: UNPAUSED (every trace table they read exists and reads)"
        )
        return "UNPAUSED"

    def _read_problem(self, warehouse_id: str, full_name: str) -> str:
        """Why `SELECT 1 FROM <full_name> LIMIT 0` failed on the warehouse, or "".

        Anything but a plain SUCCEEDED is a problem, a raise included.
        """
        from databricks.sdk.service.sql import ExecuteStatementRequestOnWaitTimeout

        quoted = ".".join(
            "`" + p.replace("`", "``") + "`" for p in full_name.split(".")
        )
        try:
            resp = self.w.statement_execution.execute_statement(
                warehouse_id=warehouse_id,
                statement=f"SELECT 1 FROM {quoted} LIMIT 0",
                wait_timeout="50s",
                on_wait_timeout=ExecuteStatementRequestOnWaitTimeout.CANCEL,
            )
        except Exception as e:  # noqa: BLE001 - any failure fails closed
            return f"{type(e).__name__}: {e}"
        status = getattr(resp, "status", None)
        state = getattr(status, "state", None)
        state = getattr(state, "value", state)
        if state == "SUCCEEDED":
            return ""
        message = getattr(getattr(status, "error", None), "message", None)
        return f"state {state}" + (f": {message}" if message else "")

    def gate_trace_alerts(self) -> str:
        """Export the trace alerts' pause_status for this bundle's deploy.

        Always sets the variable, PAUSED first, so neither a value inherited
        from the environment nor a raise in the check can unpause them past it.
        Returns what it set.
        """
        os.environ[TRACE_ALERT_PAUSE_VAR] = "PAUSED"
        status = self.trace_alert_pause_status()
        os.environ[TRACE_ALERT_PAUSE_VAR] = status
        return status

    # ── Genie space ───────────────────────────────────────────────────────

    def missing_genie_tables(self, bundle: str = MAIN_BUNDLE) -> list[str]:
        """The tables (and functions) a bundle's rendered Genie spaces register
        that do not exist.

        The Genie API refuses to create or update a space over a missing table
        (403 "Table ... does not exist"). A new environment has none of the
        analytics tables, or the metric views over them, until the Lakebase
        change data feed exists, and the refusal stopped every bundle after
        genie.

        `bundle` picks the registered spaces (scripts/genie_space_registry.py):
        the main space reads GENIE_SPACE_JSON, any other its registry `out`.
        Each `instructions.sql_functions` identifier is looked up too: NotFound
        counts as missing, and any other error raises.
        """
        if self.dry_run:
            return []
        missing: list[str] = []
        for entry in _registered_spaces(bundle):
            path = GENIE_SPACE_JSON if bundle == MAIN_BUNDLE else REPO_ROOT / entry.out
            space = json.loads(path.read_text())
            tables = [
                t["identifier"]
                for t in (space.get("data_sources") or {}).get("tables", [])
            ]
            missing += [
                t for t in tables if not self.w.tables.exists(full_name=t).table_exists
            ]
            functions = (space.get("instructions") or {}).get("sql_functions") or []
            for fn in functions:
                try:
                    self.w.functions.get(fn["identifier"])
                except NotFound:
                    missing.append(fn["identifier"])
        return missing

    def verify_genie_space(self, bundle: str = MAIN_BUNDLE) -> None:
        """Verify the Genie space the genie bundle just deployed.

        The space itself is a native `genie_spaces` resource (bundles/genie,
        direct engine, CLI >= 1.3.0); content is rendered by the genie_render
        pre-step (see render_genie_space). This post-step covers what a
        declarative deploy can't: permissions/round-trip asserts, smoke
        conversations, benchmark eval (scripts/verify_genie_space.py). The
        space id comes from the bundle's own summary — authoritative right
        after deploy, and dev-mode title prefixes make find-by-title unsafe.

        Only the deterministic half runs here; see GENIE_VERIFY_FULL below.

        `bundle` picks the registered spaces (scripts/genie_space_registry.py),
        verified in registry order. The main space's command is unchanged; any
        other adds `--content <module>`. Fails closed: a registered space with
        no id in the summary, or a summary space the registry doesn't list
        (there's no content module to verify it against).
        """
        entries = _registered_spaces(bundle)
        live: dict = {}
        if not self.dry_run:
            summary = _bundle_summary(self.cfg.target, self.bundle_dir)
            live = (summary.get("resources") or {}).get("genie_spaces", {}) or {}
            unregistered = sorted(set(live) - {e.resource for e in entries})
            if unregistered:
                raise SystemExit(
                    f"error: bundles/{bundle} deploys the Genie space(s) "
                    f"{', '.join(unregistered)}, which scripts/genie_space_registry.py "
                    "doesn't list, so there is no content module to verify them against"
                )
        # The LLM-driven half of the verification — known-answer smoke
        # conversations and the benchmark eval-run — dominated CD: 6.4 min of a
        # 23.6 min deploy, paid on EVERY push, re-scoring a space whose content
        # usually did not change. It measures model answer quality, which a
        # deploy cannot regress; the two checks that a deploy CAN regress
        # (permissions + content round-trip) are unconditional inside the script
        # and cost seconds. So the scoring moves out of the deploy path.
        # GENIE_VERIFY_FULL=1 restores the full gate for an out-of-band run
        # (nightly, or by hand before promoting to prod).
        skip_scoring = os.getenv("GENIE_VERIFY_FULL", "").strip().lower() not in (
            "1",
            "true",
            "yes",
        )
        for entry in entries:
            space_id = title = None
            if not self.dry_run:
                space = live.get(entry.resource, {}) or {}
                space_id = space.get("id")
                # The title this target deploys (dev's carries var.name_suffix,
                # so it does not collide with prod's in a shared workspace; the
                # Genie API timestamps a duplicate title instead of refusing it).
                title = space.get("title")
                if not space_id:
                    raise SystemExit(
                        "error: no genie space id in bundle summary — did "
                        "`bundle deploy` (or the one-time `bundle deployment "
                        f"bind`) run for bundles/{bundle}?"
                    )
            cmd = [
                sys.executable,
                str(REPO_ROOT / "scripts" / "verify_genie_space.py"),
                "--catalog",
                self.cfg.catalog,
                "--schema",
                self.cfg.schema,
            ]
            if bundle != MAIN_BUNDLE:
                cmd += ["--content", entry.content]
            if space_id:
                cmd += ["--space-id", space_id]
            if title:
                cmd += ["--title", title]
            if skip_scoring:
                cmd += ["--skip-smoke", "--skip-eval"]
            self.log(f"$ {' '.join(cmd)}")
            if self.dry_run:
                continue
            subprocess.run(cmd, cwd=REPO_ROOT, check=True)

    # ── Lakebase Postgres role registration ──────────────────────────────

    def provision_lakebase_roles(self) -> None:
        """Register/reconcile reviewer + agent SP UUIDs as Lakebase Postgres roles.

        Shells out to scripts/add_lakebase_roles.py so the same code path runs
        from the deploy orchestrators (deploy.py / deploy_all.py) and after a
        destructive reset (reset_demo.py). The script is drift-aware: if a
        role_id is bound to a stale UUID, it's deleted and re-registered.
        """
        if not self.cfg.reviewer_sp_client_id or not self.cfg.agent_sp_client_id:
            if self.cfg.target == "staging":
                # Skipping would skip the inventory and the hand-over of
                # production's copied roles too.
                self._refuse_unresolved_sp_ids("the Lakebase roles step")
            self.log(
                "Skipping Lakebase role provisioning: reviewer_sp_client_id "
                "or agent_sp_client_id is empty"
            )
            return
        cmd = [
            sys.executable,
            str(REPO_ROOT / "scripts" / "add_lakebase_roles.py"),
            "--project",
            self.cfg.project_id,
            "--branch",
            self.cfg.branch_id,
        ]
        env = self._lakebase_roles_env()
        cmd += self._inherited_group_role_args()
        self.log(f"$ {' '.join(cmd)}")
        if self.dry_run:
            return
        # Staging: refuse before any role change if the branch holds objects
        # the hand-over can't place (orphans, unexpected owners).
        self._staging_inventory("--check")
        subprocess.run(cmd, cwd=REPO_ROOT, env=env, check=True)

    def _lakebase_roles_env(self) -> dict[str, str]:
        """The environment add_lakebase_roles.py needs, from this run's config.

        That module checks REVIEWER_SP_CLIENT_ID and AGENT_SP_CLIENT_ID when it
        is imported, and CD exports only the BUNDLE_VAR_* names. Both values
        come from the resolved config (load_config, then the SP-drift sync), so
        the roles step and the staging inventory, which imports the module,
        get the same ones.
        """
        env = dict(os.environ)
        env["REVIEWER_SP_CLIENT_ID"] = self.cfg.reviewer_sp_client_id
        env["AGENT_SP_CLIENT_ID"] = self.cfg.agent_sp_client_id
        # Optional group-backed role for the LangGraph checkpointer. The
        # add_lakebase_roles.py script no-ops on missing/empty value, so
        # older targets without checkpoint_role_name configured continue
        # to work — they just keep using MemorySaver fallback.
        if self.cfg.checkpoint_role_name:
            env["CHECKPOINT_ROLE_NAME"] = self.cfg.checkpoint_role_name
        return env

    def _refuse_unresolved_sp_ids(self, what: str) -> None:
        missing = [
            f"BUNDLE_VAR_{name}"
            for name in ("reviewer_sp_client_id", "agent_sp_client_id")
            if not getattr(self.cfg, name)
        ]
        raise RuntimeError(
            f"{self.cfg.target}: {what} needs both app service principals' client "
            f"ids, and {', '.join(missing)} resolved to nothing (the GitHub "
            "Environment's REVIEWER_SP_CLIENT_ID / AGENT_SP_CLIENT_ID, "
            "docs/deploy-with-github-actions.md). The deploy stops here, having "
            "changed no Postgres role."
        )

    def _staging_inherited_group(self) -> str:
        """Production's checkpoint group role, when this run is staging's.

        Staging's branch is a child of production, so it starts with
        production's checkpoint group role and the LangGraph tables that role
        owns, while staging's agent sessions as staging's own group. The
        deployer is a member of neither, so the checkpointer migration could
        not re-own them (error 42501 "must be owner of table
        checkpoint_migrations"). Empty on every other target, and on staging
        unless the branch is exactly staging's declared one.
        """
        if self.cfg.target != "staging" or not self.cfg.checkpoint_role_name:
            return ""
        import staging_preflight

        # The exact branch: staging's own, as staging declares it.
        declared = staging_preflight.declared_vars(target="staging")
        if (self.cfg.project_id, self.cfg.branch_id) != (
            declared.get("lakebase_project_id"),
            declared.get("lakebase_branch_id"),
        ):
            return ""
        # The exact inherited role: production's checkpoint group, by name.
        parent = staging_preflight.declared_vars(target="prod").get(
            "checkpoint_group_name", ""
        )
        if parent == self.cfg.checkpoint_role_name:
            return ""
        return parent

    def _inherited_group_role_args(self) -> list[str]:
        """Staging only: hand production's copied roles' objects to staging's.

        add_lakebase_roles.py retires the copied checkpoint group role through
        the Lakebase API, its objects reassigned to staging's group role, and
        replaces the copied app SP roles successor-first, so the reviewer's
        tables reach staging's reviewer instead of going wherever a bare role
        delete sends them (the API documents no default). Every other target
        gets no flag.
        """
        parent = self._staging_inherited_group()
        if not parent:
            return []
        return ["--retire-inherited-group-role", parent, "--hand-over-stale-roles"]

    def _staging_inventory(self, mode: str) -> None:
        """Staging only: scripts/staging_branch_inventory.py, read-only.

        "--check" runs before the roles step and fails the deploy, having
        changed nothing, when a required relation is missing or an owner in
        public is an orphan or unexpected. "--verify" runs after the
        checkpointer migration and fails the deploy unless staging's own roles
        own everything. A no-op on every other target.
        """
        parent = self._staging_inherited_group()
        if not parent:
            return
        if not self.cfg.reviewer_sp_client_id or not self.cfg.agent_sp_client_id:
            # They are expected owners, and --check imports add_lakebase_roles.
            self._refuse_unresolved_sp_ids(f"the inventory ({mode})")
        cmd = [
            sys.executable,
            str(REPO_ROOT / "scripts" / "staging_branch_inventory.py"),
            "--project",
            self.cfg.project_id,
            "--branch",
            self.cfg.branch_id,
            mode,
        ]
        owners = [
            self.cfg.reviewer_sp_client_id,
            self.cfg.agent_sp_client_id,
            self.cfg.checkpoint_role_name,
        ]
        if mode == "--check":
            # Before: production's copies are expected too, as the objects the
            # hand-over moves. Widening this list needs a review.
            for owner in owners + [parent]:
                cmd += ["--allow", owner]
            for role_id in ("lakercm-reviewer-sp", "lakercm-agent-sp"):
                cmd += ["--stale-role-id", role_id]
        else:
            # After: staging's own roles, and nothing else.
            for owner in owners:
                cmd += ["--allow", owner]
            cmd += ["--agent-role", self.cfg.agent_sp_client_id]
            cmd += ["--group-role", self.cfg.checkpoint_role_name]
        # --check imports add_lakebase_roles (stale_bindings), which wants the
        # bare SP id names CD doesn't export: the roles step's.
        env = self._lakebase_roles_env()
        env["BUNDLE_VAR_lakebase_pg_host"] = self.cfg.pg_host
        self.log(f"$ {' '.join(cmd)}")
        if self.dry_run:
            return
        subprocess.run(cmd, cwd=REPO_ROOT, env=env, check=True)

    def _active_deployment_env_names(self, app_name: str) -> tuple[str, set[str], str]:
        """The app's ACTIVE deployment's id, its env var names and create_time.

        Names only: the Apps API returns each env var as {"name": ...} with no
        value (all 52 of the agent's), so a value can't
        be read here. An empty list falls back to the deployment itself. Raises
        when there is no active deployment or it has not SUCCEEDED.
        """
        app = self.w.apps.get(name=app_name)
        dep = getattr(app, "active_deployment", None)
        dep_id = getattr(dep, "deployment_id", None) or ""
        if not dep_id:
            raise RuntimeError(
                f"{app_name} has no active deployment, so the agent's reads "
                "can't be checked; the deploy stops"
            )
        state = getattr(getattr(dep, "status", None), "state", None)
        state = getattr(state, "value", state)
        if state != "SUCCEEDED":
            raise RuntimeError(
                f"{app_name}'s active deployment {dep_id} is {state or 'unknown'}, "
                "not SUCCEEDED; the deploy stops"
            )
        created = getattr(dep, "create_time", None) or "unknown"
        env = getattr(dep, "env_vars", None) or []
        if not env:
            dep = self.w.apps.get_deployment(app_name=app_name, deployment_id=dep_id)
            env = getattr(dep, "env_vars", None) or []
        return dep_id, {getattr(var, "name", None) for var in env} - {None}, created

    def _staging_inventory_cmd(self, *args: str) -> tuple[list[str], dict]:
        """scripts/staging_branch_inventory.py on this branch, and its env."""
        cmd = [
            sys.executable,
            str(REPO_ROOT / "scripts" / "staging_branch_inventory.py"),
            "--project",
            self.cfg.project_id,
            "--branch",
            self.cfg.branch_id,
            *args,
        ]
        env = dict(os.environ)
        env["BUNDLE_VAR_lakebase_pg_host"] = self.cfg.pg_host
        return cmd, env

    def _staging_agent_pg_appname(self) -> str:
        """The agent's tagged application_name for this run: its app name plus
        the tag scripts/deploy_all.py set. Raises when the tag is missing or the
        name isn't ASCII or wouldn't fit PG_APPNAME_MAX_BYTES."""
        tag = (os.environ.get(PG_APPNAME_TAG_ENV) or "").strip()
        name = f"{self.cfg.agent_app_name}{tag}"
        if not tag:
            raise RuntimeError(
                f"{PG_APPNAME_TAG_ENV} is not set, so this run's agent sessions "
                "can't be told from an earlier deployment's (deploy_all sets it "
                "on staging); the deploy stops"
            )
        if not name.isascii() or len(name.encode()) > PG_APPNAME_MAX_BYTES:
            raise RuntimeError(
                f"the agent's application_name {name!r} must be ASCII and at most "
                f"{PG_APPNAME_MAX_BYTES} bytes, or Postgres cuts it and the "
                "check can't match it; the deploy stops"
            )
        return name

    def _deployment_ids(self, app_name: str) -> set[str]:
        return {
            d.deployment_id
            for d in self.w.apps.list_deployments(app_name=app_name)
            if getattr(d, "deployment_id", None)
        }

    def _deployment_states(self, app_name: str, timeout_s: float) -> dict[str, str]:
        """The app's deployments: id -> state ('SUCCEEDED', ...; '' if unread).

        TimeoutError once timeout_s has passed. list_deployments pages lazily
        and the SDK retries each page on its own for minutes, so the whole
        listing runs on a daemon thread and is abandoned at the timeout, as
        _read_app_status does for apps.get.
        """
        box: dict = {}

        def read() -> None:
            try:
                box["states"] = {
                    d.deployment_id: _state_value(getattr(d, "status", None))
                    for d in self.w.apps.list_deployments(app_name=app_name)
                    if getattr(d, "deployment_id", None)
                }
            except Exception as e:  # noqa: BLE001 - handed back to the caller
                box["error"] = e

        reader = threading.Thread(
            target=read, name=f"deployments-{app_name}", daemon=True
        )
        reader.start()
        reader.join(max(timeout_s, 0.0))
        if reader.is_alive():
            raise TimeoutError(f"no deployment list within {timeout_s:.0f}s")
        if "error" in box:
            raise box["error"]
        return box["states"]

    def start_stopped_staging_agent(self) -> None:
        """Staging only, before the apps bundle uploads: start a stopped agent.

        `bundle run` starts an app whose compute isn't ACTIVE, then deploys
        (apps_deploy). The start makes a deployment of its own, from the files
        and config there when it starts. After this run's upload, a start could carry
        this run's files and tag: two deployments for one tag. Staging's apps are
        STOPPED after every prod deploy (cd.yml's stop-staging job), so that is
        the usual case. So on staging a stopped agent is started here, as the
        apps bundle's last pre step, before its `bundle validate` and `bundle
        deploy` (deploy_all.deploy_bundle), when the only files, config and tag
        there are the previous run's.

        The wait ends when compute is ACTIVE, no deployment is in progress, and
        every deployment the start made is terminal. A FAILED one counts, so a
        broken previous snapshot can't block a fix forward. A start whose
        compute fails (ERROR or DELETING, or STOPPED again after the start got
        going: _start_agent_and_settle), or that hasn't settled within
        AGENT_START_SETTLE_S, fails the deploy before anything is uploaded.
        Then the baseline (record_staging_agent_deployments), so `bundle run`
        meets an ACTIVE agent and only deploys, and verify_staging_agent_reads
        needs exactly one new deployment. A missing tag refuses before the
        start. Dev, prod and the slots never get here.
        """
        if not self._staging_inherited_group():
            return
        app = self.cfg.agent_app_name
        self.log(
            f"Before the upload: {app} must be running, so no start takes this run's files"
        )
        if self.dry_run:
            return
        # Refuse a missing or overlong tag before anything is started.
        self._staging_agent_pg_appname()
        try:
            current = self.w.apps.get(name=app)
        except NotFound:
            self.log(f"  {app} doesn't exist yet: the bundle deploy creates it")
            current = None
        compute = _state_value(getattr(current, "compute_status", None))
        if current is None:
            pass
        elif compute == "ACTIVE":
            self.log(f"  {app}'s compute is ACTIVE: nothing to start")
        else:
            self._start_agent_and_settle(app, compute)
        self.record_staging_agent_deployments()

    def _start_agent_and_settle(self, app: str, compute: str) -> None:
        """apps.start, then wait for compute ACTIVE and the start's deployment.

        The POST only, not start_and_wait: its waiter returns at compute ACTIVE,
        before the start's pending deployment is done (the CLI waits on that
        separately), and fails on a STOPPED read the platform may not have moved
        off yet. Here compute STOPPED counts as a failed start only once compute
        has been seen off STOPPED (the POST's own answer included) or a
        deployment the start made has ended; until then it waits, within the
        deadline. ERROR and DELETING fail at once.

        Each poll reads the app, then lists its deployments, and both are
        bounded by the time left (_read_app_status, _deployment_states). A
        failure the app read shows is decided before the listing, so a listing
        that fails or hangs can't hold it up. A read or listing that fails
        counts as unknown until the deadline. The start counts as settled only
        if the listing that shows it came back before the deadline. The listing
        before the POST is bounded too, and if it fails nothing is started.
        """
        try:
            before = self._deployment_states(app, ROLL_HEALTH_READ_TIMEOUT_S)
        except Exception as e:  # noqa: BLE001 - fails closed before the start
            raise RuntimeError(
                f"could not list {app}'s deployments before its start "
                f"({type(e).__name__}: {e}). Nothing was started or uploaded; "
                "the deploy stops"
            ) from e
        self.log(
            f"  {app}'s compute is {compute or 'unknown'}, with {len(before)} "
            "deployment(s): starting it before this run's upload"
        )
        posted = self.w.apps.start(name=app)
        started = self._clock()
        deadline = started + AGENT_START_SETTLE_S

        def time_left() -> float:
            return max(0.0, min(ROLL_HEALTH_READ_TIMEOUT_S, deadline - self._clock()))

        def start_failed(seen: str) -> RuntimeError:
            return RuntimeError(
                f"{app}'s start failed ({seen}). Nothing was uploaded; "
                "the deploy stops"
            )

        answer = _state_value(
            getattr(getattr(posted, "response", None), "compute_status", None)
        )
        left_stopped = bool(answer) and answer != "STOPPED"
        seen = "no read yet"
        listing = "no deployment list since the start yet"
        while True:
            try:
                current = self._read_app_status(app, time_left())
            except Exception as e:  # noqa: BLE001 - unknown until the deadline
                self.log(f"  could not read {app}: {type(e).__name__}: {e}")
            else:
                compute = _state_value(getattr(current, "compute_status", None))
                pending = getattr(current, "pending_deployment", None)
                pending_id = getattr(pending, "deployment_id", None) or ""
                pending_state = _state_value(getattr(pending, "status", None))
                active_id = getattr(
                    getattr(current, "active_deployment", None), "deployment_id", None
                )
                app_seen = (
                    f"compute {compute or 'unknown'}, pending deployment "
                    f"{pending_id or 'none'}"
                    + (f" {pending_state or 'unknown'}" if pending_id else "")
                    + f", active deployment {active_id or 'none'}"
                )
                seen = f"{app_seen}, {listing}"
                left_stopped = left_stopped or compute not in ("", "STOPPED")
                if compute in _START_FAILED_COMPUTE_STATES or (
                    compute == "STOPPED" and left_stopped
                ):
                    raise start_failed(seen)
                try:
                    states = self._deployment_states(app, time_left())
                except Exception as e:  # noqa: BLE001 - unknown until the deadline
                    self.log(
                        f"  could not list {app}'s deployments: "
                        f"{type(e).__name__}: {e}"
                    )
                else:
                    listed_at = self._clock()
                    new = {i: s for i, s in states.items() if i not in before}
                    listing = (
                        "deployment(s) new since the start ["
                        + ", ".join(
                            f"{i} {s or 'unknown'}" for i, s in sorted(new.items())
                        )
                        + f"] at {int(listed_at - started)}s"
                    )
                    seen = f"{app_seen}, {listing}"
                    ended = any(s in _TERMINAL_DEPLOYMENT_STATES for s in new.values())
                    if compute == "STOPPED" and ended:
                        raise start_failed(seen)
                    settled = (
                        compute == "ACTIVE"
                        and not (
                            pending_id
                            and pending_state not in _TERMINAL_DEPLOYMENT_STATES
                        )
                        and all(s in _TERMINAL_DEPLOYMENT_STATES for s in new.values())
                        # An app with deployments gets one from its start; wait
                        # to see it (or an active one), so it can't land after
                        # the baseline.
                        and (not before or new or active_id)
                    )
                    if settled and listed_at < deadline:
                        self.log(
                            f"  {app} is running {int(listed_at - started)}s after "
                            f"its start ({seen})"
                        )
                        return
                    if settled:
                        self.log(
                            f"  {app} looked settled only {int(listed_at - started)}s "
                            f"after its start, past the {int(AGENT_START_SETTLE_S)}s "
                            "bound: not accepted"
                        )
            now = self._clock()
            if now >= deadline:
                raise RuntimeError(
                    f"{app}'s start didn't settle within {int(AGENT_START_SETTLE_S)}s "
                    f"(last read: {seen}). Nothing was uploaded; the deploy stops"
                )
            self._sleep(max(0.0, min(ROLL_HEALTH_POLL_S, deadline - now)))

    def record_staging_agent_deployments(self) -> None:
        """Staging only, before the apps upload: the agent's deployments so far.

        verify_staging_agent_reads then requires an active deployment that is
        none of these, and exactly one new one: this run's, whose sessions carry
        this run's tagged application_name. A STOPPED app reports no active
        deployment (see apps_deploy), so the list, not the active id, is the
        baseline. start_stopped_staging_agent calls it once a stopped agent's
        start has settled, so the start's own deployment is in the baseline.
        An agent the bundle deploy has yet to create has none. It also refuses a
        missing or overlong tag here, before the roll. Dev, prod and the slots
        never get here.
        """
        self._staging_agent_pre_roll_ids = None
        if not self._staging_inherited_group():
            return
        app = self.cfg.agent_app_name
        self.log(f"Before the roll: recording {app}'s deployments")
        if self.dry_run:
            return
        name = self._staging_agent_pg_appname()
        try:
            before = self._deployment_ids(app)
        except NotFound:
            before = set()
        self.log(
            f"  {app} has {len(before)} deployment(s) from before this roll; this "
            f"run's agent sessions are application_name {name!r}"
        )
        self._staging_agent_pre_roll_ids = before

    def verify_staging_agent_reads(self) -> None:
        """Staging only, after the apps roll: the deployed agent can read.

        The reviewer's boot re-grants the agent's PGUSER its reads
        (reviewer_app/migrations/checkpoint_reads.py), and a reviewer whose
        reconcile raised never settles RUNNING. This checks the result from
        the deployer's side, on what the deployment runs, never re-derived from
        config. The active deployment must be SUCCEEDED, the only deployment
        new since record_staging_agent_deployments, and set PGUSER (without it
        the agent connects as its own SP) and PGAPPNAME. The Apps API returns
        env names without values, so the role itself is read from the agent's
        Postgres sessions under this run's tagged application_name, which no
        earlier deployment carries (a start of a STOPPED app runs its last
        deployment first): scripts/staging_branch_inventory.py --agent-reads-app
        finds the one role they connect as, fails unless it is the declared
        group, then retries read-only has_schema_privilege / has_table_privilege
        for it within the roll settle window. Then the same deployment must
        still be the active one. Anything else fails the deploy and names it.
        """
        if not self._staging_inherited_group():
            return
        app = self.cfg.agent_app_name
        self.log(f"Reading {app}'s active deployment")
        if self.dry_run:
            return
        before = getattr(self, "_staging_agent_pre_roll_ids", None)
        if before is None:
            raise RuntimeError(
                f"{app}'s deployments weren't recorded before the roll, so its "
                "sessions can't be tied to the new deployment; the deploy stops"
            )
        name = self._staging_agent_pg_appname()
        dep_id, names, created = self._active_deployment_env_names(app)
        new = self._deployment_ids(app) - before
        if dep_id in before or new != {dep_id}:
            raise RuntimeError(
                f"{app}'s active deployment is {dep_id}, and the deployments new "
                f"since the roll began are {sorted(new)}: the check needs exactly "
                "one, the active one; the deploy stops"
            )
        unset = sorted({"PGUSER", "PGAPPNAME"} - names)
        if unset:
            raise RuntimeError(
                f"{app}'s active deployment {dep_id} sets no {' or '.join(unset)}: "
                "without PGUSER the agent connects as its own SP, and without "
                "PGAPPNAME its sessions can't be found; the deploy stops"
            )
        self.log(
            f"  active deployment {dep_id} (created {created}) is this roll's "
            "and sets PGUSER and PGAPPNAME (the Apps API returns env names, not "
            f"values); reading the role from its sessions, application_name {name!r}"
        )
        cmd, env = self._staging_inventory_cmd(
            "--agent-reads-app",
            name,
            # A cross-check on the role found, never a stand-in for it.
            "--expect-role",
            self.cfg.checkpoint_role_name,
            "--timeout",
            str(int(roll_settle_s())),
        )
        self.log(f"$ {' '.join(cmd)}")
        subprocess.run(cmd, cwd=REPO_ROOT, env=env, check=True)
        again, _, _ = self._active_deployment_env_names(app)
        if again != dep_id:
            raise RuntimeError(
                f"{app}'s active deployment changed from {dep_id} to {again} "
                "during the reads check; the deploy stops"
            )
        self.log(f"  {app}'s active deployment is still {dep_id}, SUCCEEDED")

    def migrate_checkpointer_owner(self) -> None:
        """One-time cutover of public.checkpoint_* tables to the group role.

        See scripts/migrate_checkpointer_to_group_role.py for rationale.
        Idempotent — short-circuits when ownership is already correct.
        Skipped silently when checkpoint_role_name is empty (transitional
        deploys still on per-SP roles).
        """
        if not self.cfg.checkpoint_role_name:
            self.log(
                "Skipping checkpointer owner migration: checkpoint_role_name "
                "is empty (transitional / older target)"
            )
            return
        cmd = [
            sys.executable,
            str(REPO_ROOT / "scripts" / "migrate_checkpointer_to_group_role.py"),
            "--project",
            self.cfg.project_id,
            "--branch",
            self.cfg.branch_id,
        ]
        env = dict(os.environ)
        env["CHECKPOINT_ROLE_NAME"] = self.cfg.checkpoint_role_name
        env["BUNDLE_VAR_lakebase_pg_host"] = self.cfg.pg_host
        self.log(f"$ {' '.join(cmd)}")
        if self.dry_run:
            return
        subprocess.run(cmd, cwd=REPO_ROOT, env=env, check=True)
        self._staging_inventory("--verify")

    # ── Pipelines ─────────────────────────────────────────────────────────

    def full_refresh_pipelines(self) -> list[tuple[str, str]]:
        results: list[tuple[str, str]] = []
        for pipeline_name in (
            self.cfg.documents_pipeline_name,
            self.cfg.analytics_pipeline_name,
        ):
            self.log(f"Looking up pipeline {pipeline_name!r}")
            if self.dry_run:
                results.append((pipeline_name, "<dry-run>"))
                continue
            matches = [
                p
                for p in self.w.pipelines.list_pipelines(
                    filter=f"name LIKE '{pipeline_name}'"
                )
                if p.name == pipeline_name
            ]
            if not matches:
                self.log(f"  WARN: no pipeline matches {pipeline_name!r} — skipping")
                continue
            pid = matches[0].pipeline_id
            self.log(f"  triggering full refresh on {pid}")
            self.w.pipelines.start_update(pipeline_id=pid, full_refresh=True)
            results.append((pipeline_name, pid))
        return results

    # ── Health ────────────────────────────────────────────────────────────

    def app_url(self, name: str) -> str:
        if self.dry_run:
            return f"<dry-run-url-for-{name}>"
        return self.w.apps.get(name=name).url or ""

    # ── OntoBricks knowledge graph ────────────────────────────────────────

    def ontobricks_app_is_current(self) -> bool:
        """True when the OntoBricks app is ACTIVE on a SUCCEEDED deployment with
        nothing pending, so skipping its `bundle deploy` leaves it as it is
        (deploy_all._ontobricks_unchanged). A missing app, an API error or
        any other state means deploy it."""
        name = self.cfg.ontobricks_app_name
        if not name:
            return False
        try:
            app = self.w.apps.get(name=name)
        except Exception as e:  # noqa: BLE001 - any doubt means deploy
            self.log(
                f"  could not read app {name!r} ({type(e).__name__}); deploying it"
            )
            return False

        def _state(obj) -> str:
            state = getattr(obj, "state", None) if obj is not None else None
            return str(getattr(state, "value", state) or "").upper()

        compute = _state(getattr(app, "compute_status", None))
        active = _state(
            getattr(getattr(app, "active_deployment", None), "status", None)
        )
        pending = getattr(app, "pending_deployment", None)
        return compute == "ACTIVE" and active == "SUCCEEDED" and pending is None

    def ontobricks_start(self, roll: bool = True) -> None:
        """Roll + start the one OntoBricks app so the bootstrap can reach it.

        Mirrors the apps bundle's apps_deploy + start_apps for the lone
        `ontobricks_app` resource. `bundle deploy` creates/updates the app
        resource but does not roll the pod, and the app's env/command are
        DEPLOYMENT-scoped in the resource `config:` block, so the roll MUST go
        through `databricks bundle run` — a raw `apps deploy` would drop the
        bundle-managed env and the pod would boot env-less (AGENTS.md, verified
        live for the reviewer/agent apps). Then start_and_wait so the HTTP
        registry bootstrap that follows has a RUNNING app to call. Idempotent.
        A failed roll fails the deploy: it used to log and continue, but the
        roll is gated on CD's last successful run (scripts/cd_gate_baseline.py),
        so a run that succeeded without it would drop the change from every
        later diff and the app would keep its old source.

        `roll=False` skips the roll only — scripts/deploy_gating.py gates it on
        the ontobricks inputs, since this app's source is the gitignored
        build/ontobricks tree and so cannot be attributed through APP_SOURCES.
        The start still runs: it no-ops on an ACTIVE app, and the bootstrap
        needs the app up.
        """
        name = self.cfg.ontobricks_app_name
        if not name:
            self.log("Skipping ontobricks start: ontobricks_app_name is empty")
            return
        if roll:
            cmd = [
                "databricks",
                "bundle",
                "run",
                "ontobricks_app",
                "-t",
                self.cfg.target,
            ]
            self.log(f"$ {' '.join(cmd)}")
            if not self.dry_run:
                try:
                    subprocess.run(cmd, cwd=self.bundle_dir, check=True)
                except subprocess.CalledProcessError as e:
                    raise RuntimeError(
                        f"ontobricks app roll failed for {name!r}: {e}; the deploy "
                        f"fails so the next CD run rolls it again"
                    ) from e
        else:
            self.log(f"App {name!r} roll skipped (gated: no ontobricks inputs changed)")
        state = self._app_state(name)
        if state and "ACTIVE" in state.upper():
            self.log(f"App {name!r} already ACTIVE — skipping start")
            return
        if state and "STARTING" in state.upper():
            self.log(f"App {name!r} already STARTING — waiting")
            if not self.dry_run:
                self.w.apps.wait_get_app_active(name=name)
            return
        self.log(f"Starting app {name!r} (current state: {state or 'unknown'})")
        if self.dry_run:
            return
        try:
            self.w.apps.start_and_wait(name=name)
        except NotFound:
            self.log(f"  (app {name!r} not found — skipping)")
