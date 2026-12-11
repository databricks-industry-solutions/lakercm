#!/usr/bin/env python3
"""Factory preview slots: deploy this checkout's two apps to slot pvN in the dev workspace.

  scripts/factory_preview.sh <deploy|destroy|status|validate|stop|regrant> <slot>
                             [--only apps] [--fault none|checkpointer_init|startup]

The factory's preview launcher runs it from a pushed
factory/* branch, with:
  DATABRICKS_CONFIG_PROFILE  the dev workspace's CLI profile
  FACTORY_PREVIEW_SLOT       the slot the supervisor leased to the caller
  FACTORY_GITHUB_VARS        JSON of the dev GitHub Environment's variables (no secrets)

A slot:
  - two apps, lakercm-pvN and lakercm-agent-pvN, from the pvN targets in
    bundles/apps/databricks.yml. The reviewer finds the agent by name, so
    they're wired to each other the way dev's are.
  - dev's data plane, read only: dev's catalog and schema, warehouses and agent
    model services. The slot SPs get read grants there (USE, SELECT, READ
    VOLUME, EXECUTE) and nothing else. Each grant is recorded under the slot's
    bundle root before it's made, and destroy revokes exactly the records.
  - its own Lakebase branch projects/<dev project>/branches/pvN, a child of
    dev's branch with its own endpoint. Both slot apps connect only to it, so the
    reviewer's alembic run and writes and the agent's checkpoints and store land
    on the slot's copy. The slot SPs are Postgres roles on that branch only.
    A deploy refuses unless the resolved PGHOST is exactly the host the
    Lakebase API reports for the slot's endpoint, and never dev's.

Nothing here runs dev's workspace-wide deploy steps: no SP-drift sync, no
checkpoint group, no orphan-grant scrub, no catalog grants, no Lakebase role,
grant or migration on dev's branch, no reverse CDF or semantic layer, and no
bundle but apps and the slot's own experiment bundle (bundles/slots/mlflow):
deploy deploys that one first, through the experiment plan guard, and
destroy never touches it, so the slot's linked experiment keeps its id.

Actions:
  deploy    Create the branch (or reuse it and extend its expiry), wait until
            the branch and its endpoint are ready, create the two apps (their
            SPs), the SPs' roles on the branch and their read grants. Then
            `bundle deploy -t pvN`, and roll and start both apps with CD's own
            apps_deploy and start_apps (a STOPPED app is started, then
            rolled, and a failed roll fails the deploy).
  status    The apps (state, URL, deployment), the branch and its endpoint, and
            the recorded grants: each one recorded for an app's current SP is
            looked up in effect (inherited counts), and a missing one exits 1.
            Records for an app's older SPs are listed apart, as history. Read only.
  validate  The guards, then `bundle validate -t pvN`. Creates nothing.
  stop      Stop both slot apps. The branch's endpoint suspends by itself.
  regrant   Re-apply the recorded grants of the apps' current SPs, after dev's
            CD reset its grant lists. Every record is checked against
            the grant plan a deploy would apply now before anything is granted;
            one stale, off-slot or protected record refuses the whole run.
            Older SPs' records are skipped. No bundle deploy: the plan is
            resolved by deploy's own config path, whose one command is a
            read-only `bundle summary -t pvN`. grants.json is left as it is.
  destroy   Revoke the recorded grants, destroy the slot's bundle (its apps),
            then delete the slot's branch and its endpoint.

--fault sets the agent's preview fault switch (LAKERCM_PREVIEW_FAULT) for
one deploy. The launcher forwards only `<action> <slot> [--only <bundle>]`,
so through it the value comes from build/factory_preview/<slot>.fault
(gitignored), which the deploy reads, logs and deletes.

The reviewer's warehouse fault switch (LAKERCM_PREVIEW_WAREHOUSE_FAULT)
has no flag: its value comes only from
build/factory_preview/<slot>.warehouse-fault, exactly `none` or `slow`, which
the deploy reads, logs as `preview warehouse fault: <value> (from <path>)`
and deletes before anything else runs. Each switch reads only its own file.
"""

from __future__ import annotations

import argparse
import fcntl
import json
import os
import re
import shutil
import subprocess
import sys
import time
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parent
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

import export_bundle_vars  # noqa: E402

REPO_ROOT = SCRIPTS.parent
APPS_DIR = REPO_ROOT / "bundles" / "apps"
SHARED_TARGETS = REPO_ROOT / "bundles" / "_shared" / "targets.yml"
# The slot targets live in the apps bundle's own databricks.yml.
PREVIEW_TARGETS = APPS_DIR / "databricks.yml"
BUNDLE_NAME = "lakercm-apps"
# The slots' linked MLflow experiments, in their own bundle
# one level below bundles/, so CI's bundles/*/ loop and CD never see it, and
# destroy (which destroys only the apps bundle) keeps them.
SLOT_EXPERIMENT_DIR = REPO_ROOT / "bundles" / "slots" / "mlflow"
SLOT_EXPERIMENT_BUNDLE = "lakercm-mlflow-slots"
SLOT_EXPERIMENT_KEY = "slot_traces_experiment"
# The slot experiment's name, as bundles/slots/mlflow declares it
# (test_slot_experiments.py pins the two together).
SLOT_EXPERIMENT_PATH = "/Shared/lakercm/slot-traces_{slot}"
# The grants a slot made, recorded under the slot's bundle root in the
# workspace (destroy revokes exactly these, before `bundle destroy` removes the
# root), so any checkout of the same deploying identity can destroy the slot.
LEDGER_FILE = "factory_preview/grants.json"
LEDGER_SECURABLES = frozenset({"CATALOG", "SCHEMA", "MODEL_SERVICE"})

ACTIONS = ("deploy", "destroy", "status", "validate", "stop", "regrant")
SLOT_RE = re.compile(r"^pv[1-3]$")
# The one bundle a slot deploys; --only takes nothing else.
SLOT_BUNDLE = "apps"
FAULTS = ("none", "checkpointer_init", "startup")
FAULT_DIR = REPO_ROOT / "build" / "factory_preview"
# Each switch has its own file under FAULT_DIR, read by its own resolver, so
# neither file can arm the other switch.
FAULT_SUFFIX = ".fault"
# The reviewer's warehouse fault (LAKERCM_PREVIEW_WAREHOUSE_FAULT).
WAREHOUSE_FAULTS = ("none", "slow")
WAREHOUSE_FAULT_SUFFIX = ".warehouse-fault"

# Branch ids that are never a slot's, whatever a target file says. "staging" is
# the staging target's long-lived branch of prod's project (bundles/_shared/
# targets.yml).
RESERVED_BRANCH_IDS = frozenset(
    {"production", "prod", "staging", "dev", "main", "master"}
)
# A slot's branch: about a week, so a slot nobody destroys deletes itself, and
# an expiring branch is billed for the data that changes on it only.
BRANCH_TTL_S = 7 * 24 * 3600
# Its endpoint: the smallest compute, suspended after five idle minutes.
ENDPOINT_ID = "primary"
ENDPOINT_MIN_CU = 0.5
ENDPOINT_MAX_CU = 1.0
ENDPOINT_SUSPEND_S = 300
HOST_WAIT_S = 600
SP_WAIT_S = 300
APP_GONE_WAIT_S = 600
# The states the Lakebase API reports once each is usable (databricks-sdk
# BranchStatusState, EndpointStatusState). Any other state, an unknown one (the
# SDK reads it as None) or none at all keeps the wait polling to its timeout.
BRANCH_READY_STATES = ("READY",)
# IDLE is a suspended endpoint, which wakes on the first connection.
ENDPOINT_READY_STATES = ("ACTIVE", "IDLE")
# Two branch states that polling never ends. Lakebase archives an
# idle branch, and only an access (a connection, a query, viewing its tables)
# unarchives it: get_branch isn't one, and a preview deploy makes no Postgres
# connection from where it runs. DELETED ends by an undelete or the
# purge. ARCHIVED with a pending_state is already on its way back: it polls.
BRANCH_ARCHIVED = "ARCHIVED"
BRANCH_DELETED = "DELETED"

# Set from live state at deploy time, never from the GitHub Environment.
RUNTIME_VARS = (
    "lakebase_pg_host",
    "lakebase_endpoint_id",
    "reviewer_sp_client_id",
    "agent_sp_client_id",
    "checkpoint_role_name",
)
# dev's checkpoint group: a slot never uses or joins it. checkpoint_group_id
# has no default, and nothing in the apps bundle reads it, so a slot sets it to
# PENDING rather than carry dev's group id.
DROPPED_VARS = ("checkpoint_group_name", "checkpoint_group_id")
SLOT_PLACEHOLDERS = {"checkpoint_group_id": "PENDING"}
# Credentials the profile replaces: with any of these set, the CLI or SDK could
# authenticate as something other than the profile, or to another host.
CREDENTIAL_ENV = (
    "DATABRICKS_HOST",
    "DATABRICKS_TOKEN",
    "DATABRICKS_CLIENT_ID",
    "DATABRICKS_CLIENT_SECRET",
    "DATABRICKS_AUTH_TYPE",
    "DATABRICKS_TOKEN_AUDIENCE",
    "GH_TOKEN",
    "GITHUB_TOKEN",
)
PENDING = "PENDING"
_UUID_RE = re.compile(r"^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$")
_ID_RE = re.compile(r"^[a-z]([a-z0-9-]{0,61}[a-z0-9])?$")


class Refused(Exception):
    """A guard said no. Nothing in the workspace was changed by this action yet."""


class BranchUnusable(RuntimeError):
    """The slot's branch is in a state this deploy can't move it out of. The
    message names the state and the operator's next step."""


def log(msg: str) -> None:
    print(f"[preview] {msg}", flush=True)


# ── Pure guards and planning (unit-tested, no workspace) ─────────────────────


def check_slot(slot: str, launcher_slot: str = "") -> str:
    """The slot, if it is one; dev, prod and anything else are refused."""
    if not SLOT_RE.match(slot or ""):
        raise Refused(
            f"{slot!r} is not a preview slot (pv1, pv2 or pv3); dev and prod "
            "belong to CD"
        )
    if launcher_slot and launcher_slot != slot:
        raise Refused(
            f"the launcher leased slot {launcher_slot!r}, not {slot!r} "
            "(FACTORY_PREVIEW_SLOT)"
        )
    return slot


def check_only(only: str | None) -> None:
    if only is not None and only != SLOT_BUNDLE:
        raise Refused(
            f"a slot deploys the {SLOT_BUNDLE} bundle only, not "
            f"{only!r}: no per-slot pipelines, jobs, warehouses or Lakebase project"
        )


def _yaml(path: Path) -> dict:
    import yaml

    return yaml.safe_load(path.read_text()) or {}


def target_vars(path: Path, target: str) -> dict[str, str]:
    targets = _yaml(path).get("targets") or {}
    return {
        k: str(v)
        for k, v in ((targets.get(target) or {}).get("variables") or {}).items()
    }


@dataclass(frozen=True)
class Slot:
    slot: str
    reviewer_app: str
    agent_app: str
    project_id: str
    branch_id: str
    source_branch_id: str

    @property
    def project(self) -> str:
        return f"projects/{self.project_id}"

    @property
    def branch(self) -> str:
        return f"{self.project}/branches/{self.branch_id}"

    @property
    def source_branch(self) -> str:
        return f"{self.project}/branches/{self.source_branch_id}"

    def role_id(self, app_role: str) -> str:
        return f"lakercm-{self.slot}-{app_role}-sp"

    @property
    def apps(self) -> dict[str, str]:
        return {"reviewer": self.reviewer_app, "agent": self.agent_app}


def check_plan(
    s: Slot, *, dev_project: str, prod_project: str, prod_branch: str
) -> None:
    """Refuse a slot whose names or Lakebase branch could be dev's or prod's."""
    if (
        s.reviewer_app != f"lakercm-{s.slot}"
        or s.agent_app != f"lakercm-agent-{s.slot}"
    ):
        raise Refused(
            f"slot {s.slot}'s apps must be lakercm-{s.slot} and lakercm-agent-{s.slot}, "
            f"not {s.reviewer_app!r} and {s.agent_app!r}"
        )
    if not dev_project or not s.source_branch_id:
        raise Refused(
            "dev's Lakebase project or branch isn't set in bundles/_shared/targets.yml"
        )
    if s.project_id != dev_project:
        raise Refused(
            f"slot {s.slot} branches dev's Lakebase project {dev_project!r}, "
            f"not {s.project_id!r}"
        )
    if s.project_id == prod_project:
        raise Refused(f"{s.project_id!r} is prod's Lakebase project")
    if (
        s.branch_id != s.slot
        or s.branch_id in RESERVED_BRANCH_IDS
        or s.branch_id in (s.source_branch_id, prod_branch)
    ):
        raise Refused(
            f"slot {s.slot}'s Lakebase branch must be {s.slot!r}, never dev's "
            f"({s.source_branch_id!r}) or prod's; got {s.branch_id!r}"
        )


def plan_slot(
    slot: str,
    *,
    shared_targets: Path = SHARED_TARGETS,
    preview_targets: Path = PREVIEW_TARGETS,
) -> Slot:
    pv = target_vars(preview_targets, slot)
    dev = target_vars(shared_targets, "dev")
    prod = target_vars(shared_targets, "prod")
    s = Slot(
        slot=slot,
        reviewer_app=pv.get("app_name", ""),
        agent_app=pv.get("agent_app_name", ""),
        project_id=pv.get("lakebase_project_id", ""),
        branch_id=pv.get("lakebase_branch_id", ""),
        source_branch_id=dev.get("lakebase_branch_id", ""),
    )
    check_plan(
        s,
        dev_project=dev.get("lakebase_project_id", ""),
        prod_project=prod.get("lakebase_project_id", ""),
        prod_branch=prod.get("lakebase_branch_id", ""),
    )
    return s


def check_endpoint(s: Slot, endpoint_name: str) -> str:
    """The endpoint id, if the endpoint is on the slot's branch."""
    prefix = f"{s.branch}/endpoints/"
    endpoint_id = (
        endpoint_name[len(prefix) :] if endpoint_name.startswith(prefix) else ""
    )
    if not _ID_RE.match(endpoint_id):
        raise Refused(
            f"endpoint {endpoint_name!r} isn't on slot {s.slot}'s branch {s.branch}"
        )
    return endpoint_id


def check_branch(s: Slot, branch, *, created: bool = False) -> None:
    """Refuse a branch that isn't the slot's own child of dev's branch.

    A branch read back from the API must name dev's branch as its
    status.source_branch: one with none (None or "") has unknown lineage and
    is refused like one from elsewhere. created is the create
    call's own answer, the operation's response rather than a read (SDK 0.138.0
    CreateBranchOperation.wait), which no SDK field promises carries a status;
    the request named dev's branch, so only a different source refuses it.
    """
    status = getattr(branch, "status", None)
    name = getattr(branch, "name", "") or ""
    if name and name != s.branch:
        raise Refused(f"branch {name!r} isn't {s.branch}")
    if status is not None and getattr(status, "default", False):
        raise Refused(f"{s.branch} is the project's default branch")
    if status is not None and getattr(status, "is_protected", False):
        raise Refused(f"{s.branch} is protected; a slot's branch never is")
    source = getattr(status, "source_branch", None) if status is not None else None
    if not source and not created:
        raise Refused(
            f"{s.branch} exists but its status.source_branch is {source!r}, not "
            f"dev's {s.source_branch}; destroy it by hand after checking what it is"
        )
    if source and source != s.source_branch:
        raise Refused(
            f"{s.branch} exists but was branched from {source}, not dev's "
            f"{s.source_branch}; destroy it by hand after checking what it is"
        )


def _norm_host(host: str) -> str:
    return (host or "").strip().lower().rstrip(".")


def check_config(
    cfg,
    s: Slot,
    *,
    slot_host: str,
    require_host: bool = True,
    dev_checkpoint_roles: tuple[str, ...] = (),
    dev_hosts: tuple[str, ...] = (),
) -> None:
    """Refuse a resolved bundle config that points anywhere but the slot.

    slot_host is the host the Lakebase API reported for the slot's own endpoint,
    read apart from the bundle. The resolved PGHOST must be exactly that host:
    the reviewer's first Postgres connection (its boot migration, as a superuser
    member) goes to PGHOST. With require_host (deploy), no host refuses. Without
    it (validate and destroy, which connect to nothing), a slot whose endpoint
    has no host yet must resolve to PENDING. dev's host always refuses. dev's
    PENDING placeholder (before dev's first deploy) isn't a host, so it denies
    nothing; a deploy still needs the slot's real host.
    """
    problems = []
    host = slot_host or ""
    if host in ("", PENDING):
        if require_host:
            problems.append(f"Postgres host (slot {s.slot}'s endpoint reported none)")
        elif cfg.pg_host != PENDING:
            problems.append(
                f"Postgres host {cfg.pg_host!r} (slot {s.slot}'s endpoint has none yet)"
            )
    elif cfg.pg_host != host:
        problems.append(
            f"Postgres host {cfg.pg_host!r} (slot {s.slot}'s endpoint is {host!r})"
        )
    denied = {_norm_host(h) for h in dev_hosts} - {"", _norm_host(PENDING)}
    if denied & {_norm_host(cfg.pg_host), _norm_host(host)}:
        problems.append("Postgres host is dev's")
    if cfg.target != s.slot:
        problems.append(f"target {cfg.target!r}")
    if cfg.reviewer_app_name != s.reviewer_app or cfg.agent_app_name != s.agent_app:
        problems.append(f"apps {cfg.reviewer_app_name!r}/{cfg.agent_app_name!r}")
    if cfg.project_id != s.project_id or cfg.branch_id != s.branch_id:
        problems.append(
            f"Lakebase branch projects/{cfg.project_id}/branches/{cfg.branch_id}"
        )
    if not cfg.endpoint_name.startswith(f"{s.branch}/endpoints/"):
        problems.append(f"endpoint {cfg.endpoint_name!r}")
    role = cfg.checkpoint_role_name
    if role in dev_checkpoint_roles or not (role == PENDING or _UUID_RE.match(role)):
        problems.append(f"agent PGUSER {role!r} (must be the slot agent's own SP)")
    if cfg.checkpoint_group_name:
        problems.append(f"checkpoint group {cfg.checkpoint_group_name!r}")
    if problems:
        raise Refused(
            f"slot {s.slot}'s resolved config isn't the slot's: " + "; ".join(problems)
        )


def check_workspace(profile_host: str, github_vars: dict) -> str:
    """dev's workspace host, if the profile points at it."""
    want = export_bundle_vars.resolve(github_vars, {"workspace_host"}).get(
        "workspace_host", ""
    )

    def norm(h: str) -> str:
        return re.sub(r"^https?://", "", (h or "").strip().lower()).rstrip("/")

    if not want:
        raise Refused(
            "the dev Environment's variables name no workspace (WORKSPACE_HOST or "
            "DATABRICKS_HOST); is FACTORY_GITHUB_VARS set?"
        )
    if norm(profile_host) != norm(want):
        raise Refused(
            f"the profile's workspace {profile_host!r} isn't dev's ({want!r}); "
            "a slot deploys to dev's workspace only"
        )
    return want


def resolve_fault(flag: str | None, slot: str, fault_dir: Path | None = None):
    """(value, file it came from) for this deploy's preview fault, or (None, None).

    Only the file named for this slot is read; another slot's file is logged and
    left alone. The value is one of FAULTS exactly (surrounding whitespace, such
    as echo's newline, aside); anything else refuses.
    """
    path = _slot_switch_file(slot, FAULT_SUFFIX, fault_dir or FAULT_DIR)
    if flag is not None:
        value, source = flag.strip(), None
    elif path.is_file():
        value, source = path.read_text().strip(), path
    else:
        return None, None
    if value not in FAULTS:
        raise Refused(f"preview fault {value!r} isn't one of {', '.join(FAULTS)}")
    return value, source


def resolve_warehouse_fault(slot: str, fault_dir: Path | None = None):
    """(value, file it came from) for this deploy's warehouse fault, or (None, None).

    The reviewer's LAKERCM_PREVIEW_WAREHOUSE_FAULT, from
    FAULT_DIR/<slot>.warehouse-fault only: the launcher forwards no flag.
    Same rules as resolve_fault: another slot's file is logged and left alone,
    and the value is one of WAREHOUSE_FAULTS exactly (surrounding whitespace
    aside), or the deploy refuses before anything runs.
    """
    path = _slot_switch_file(slot, WAREHOUSE_FAULT_SUFFIX, fault_dir or FAULT_DIR)
    if not path.is_file():
        return None, None
    value = path.read_text().strip()
    if value not in WAREHOUSE_FAULTS:
        raise Refused(
            f"preview warehouse fault {value!r} isn't one of "
            f"{', '.join(WAREHOUSE_FAULTS)}"
        )
    return value, path


def _slot_switch_file(slot: str, suffix: str, fault_dir: Path) -> Path:
    """FAULT_DIR/<slot><suffix>, after logging every other slot's file of the
    same switch, which is left alone."""
    path = fault_dir / f"{slot}{suffix}"
    if fault_dir.is_dir():
        for other in sorted(fault_dir.iterdir()):
            if other.name.endswith(suffix) and other.name != path.name:
                log(f"ignoring {other} (only {path.name} is read for slot {slot})")
    return path


def runtime_vars(host: str, endpoint_id: str, sps: dict[str, str]) -> dict[str, str]:
    agent = sps.get("agent") or PENDING
    return {
        "lakebase_pg_host": host or PENDING,
        "lakebase_endpoint_id": endpoint_id or ENDPOINT_ID,
        "reviewer_sp_client_id": sps.get("reviewer") or PENDING,
        "agent_sp_client_id": agent,
        # The agent's PGUSER: its own SP's role on the slot's branch.
        "checkpoint_role_name": agent,
    }


def slot_environment(
    base_env: dict[str, str],
    github_vars: dict[str, str],
    slot_vars: dict[str, str],
    runtime: dict[str, str],
    variables: dict[str, dict],
    fault: str | None = None,
    warehouse_fault: str | None = None,
) -> dict[str, str]:
    """The deploy process's environment for one slot.

    Every BUNDLE_VAR_* comes from here: the dev Environment's variables, minus
    what the slot's target sets (an environment variable beats a target's
    value), minus dev's checkpoint group, plus the values read from the slot's
    live branch and apps. Inherited BUNDLE_VAR_* and credentials are dropped,
    so the profile is the only way in.
    """
    env = {
        k: v
        for k, v in base_env.items()
        if not k.startswith("BUNDLE_VAR_") and k not in CREDENTIAL_ENV
    }
    values = export_bundle_vars.resolve(github_vars, set(variables))
    for name in list(values):
        if name in slot_vars or name in RUNTIME_VARS or name in DROPPED_VARS:
            del values[name]
    if set(runtime) != set(RUNTIME_VARS):
        raise ValueError(f"runtime vars must be exactly {RUNTIME_VARS}")
    values.update(runtime)
    values.update({k: v for k, v in SLOT_PLACEHOLDERS.items() if k in variables})
    # Only this deploy's <slot>.fault file sets the agent's fault: an
    # AGENT_PREVIEW_FAULT in the dev Environment never reaches a slot, as for the warehouse fault below.
    values.pop("agent_preview_fault", None)
    if fault is not None:
        if "agent_preview_fault" not in variables:
            raise Refused(
                "this checkout has no agent_preview_fault variable (the agent's fault "
                "switch); merge it in before asking for a fault"
            )
        values["agent_preview_fault"] = fault
    # Only this deploy's file sets the warehouse fault: a REVIEWER_PREVIEW_FAULT
    # in the dev Environment never reaches a slot.
    values.pop("reviewer_preview_fault", None)
    if warehouse_fault is not None:
        if "reviewer_preview_fault" not in variables:
            raise Refused(
                "this checkout has no reviewer_preview_fault variable (the reviewer's "
                "warehouse fault switch); merge it in before asking for one"
            )
        values["reviewer_preview_fault"] = warehouse_fault
    missing = sorted(
        export_bundle_vars.required_names(variables) - set(values) - set(slot_vars)
    )
    if missing:
        raise Refused(
            "the dev Environment is missing: "
            + ", ".join(export_bundle_vars.github_name(n) for n in missing)
        )
    for name, value in values.items():
        env[f"BUNDLE_VAR_{name}"] = value
    return env


@dataclass(frozen=True)
class Grant:
    securable_type: str
    full_name: str
    app_role: str
    privileges: tuple[str, ...]


# Read privileges only. scripts/tests/test_factory_preview.py fails if a write
# privilege ever appears here.
READ_PRIVILEGES = frozenset(
    {"USE_CATALOG", "USE_SCHEMA", "SELECT", "READ_VOLUME", "EXECUTE"}
)
# In effect, ALL_PRIVILEGES on a securable (or inherited from its parent)
# covers every privilege there. A slot never grants it; status counts it.
ALL_PRIVILEGES = "ALL_PRIVILEGES"


def grant_plan(v: dict[str, str]) -> list[Grant]:
    """What the slot SPs need to read dev's data plane, from resolved bundle vars."""
    catalog = v["catalog"]
    schema = f"{catalog}.{v.get('lakercm_schema') or 'lakercm'}"
    plan = [
        Grant("CATALOG", catalog, "reviewer", ("USE_CATALOG",)),
        Grant("CATALOG", catalog, "agent", ("USE_CATALOG",)),
        Grant("SCHEMA", schema, "reviewer", ("USE_SCHEMA", "SELECT", "READ_VOLUME")),
        Grant(
            "SCHEMA",
            schema,
            "agent",
            ("USE_SCHEMA", "SELECT", "READ_VOLUME", "EXECUTE"),
        ),
    ]
    registry = v.get("ontobricks_registry_schema") or ""
    if v.get("kg_enabled") == "true" and registry:
        for role in ("reviewer", "agent"):
            plan.append(
                Grant("SCHEMA", f"{catalog}.{registry}", role, ("USE_SCHEMA", "SELECT"))
            )
    services = [v.get("agent_llm_endpoint", "")]
    if v.get("agent_routing_enabled") == "true":
        services += [
            v.get(f"agent_llm_endpoint_{t}", "") for t in ("low", "med", "high")
        ]
    for svc in services:
        if svc and svc.count(".") == 2 and "${" not in svc:
            plan.append(Grant("MODEL_SERVICE", svc, "agent", ("EXECUTE",)))
    return plan


def _entry_key(e: dict) -> tuple:
    return (e["securable_type"], e["full_name"], e["principal"], e["privilege"])


def ledger_entries(s: Slot, plan: list[Grant], sps: dict[str, str]) -> list[dict]:
    """One record per (securable, slot SP, privilege) the plan grants."""
    out = []
    for g in plan:
        sp = sps.get(g.app_role, "")
        if not _UUID_RE.match(sp or ""):
            continue
        for p in g.privileges:
            if p not in READ_PRIVILEGES or g.securable_type not in LEDGER_SECURABLES:
                raise Refused(
                    f"refusing to grant {p} on {g.securable_type} {g.full_name}"
                )
            out.append(
                {
                    "securable_type": g.securable_type,
                    "full_name": g.full_name,
                    "principal": sp,
                    "privilege": p,
                    "app": s.apps[g.app_role],
                }
            )
    return out


def merge_ledger(old: list[dict], new: list[dict]) -> list[dict]:
    seen, out = set(), []
    for e in list(old) + list(new):
        if _entry_key(e) not in seen:
            seen.add(_entry_key(e))
            out.append(e)
    return out


def is_slot_record(s: Slot, e, protected: set[str]) -> bool:
    """A record of the shape the slot makes: a slot app, an SP, a read privilege."""
    return bool(
        isinstance(e, dict)
        and e.get("app") in s.apps.values()
        and _UUID_RE.match(str(e.get("principal", "")))
        and e.get("principal") not in protected
        and e.get("privilege") in READ_PRIVILEGES
        and e.get("securable_type") in LEDGER_SECURABLES
        and e.get("full_name")
    )


def revocable(s: Slot, ledger: list[dict], protected: set[str]) -> list[dict]:
    """The recorded grants destroy may revoke: a slot app's SP, read privileges.

    A record naming anything else (a dev or prod SP, a write privilege, another
    app) is skipped and logged, never revoked, whatever the file says.
    """
    out = []
    for e in ledger:
        if is_slot_record(s, e, protected):
            out.append(e)
        else:
            log(f"WARNING: not revoking a record that isn't the slot's: {e!r}")
    return out


def split_ledger(
    s: Slot, ledger: list, live_sps: dict[str, str], protected: set[str]
) -> tuple[list[dict], list[dict], list]:
    """(current, history, not the slot's) records.

    The record keeps every SP a slot app ever had, so destroy can clean up
    after an app was recreated (merge_ledger). Only a record whose principal is
    its app's SP now, read live, is current. A record for an older SP is
    history: never re-granted, kept for destroy.
    """
    roles = {name: role for role, name in s.apps.items()}
    current, history, other = [], [], []
    for e in ledger:
        if not is_slot_record(s, e, protected):
            other.append(e)
        elif e["principal"] == (live_sps.get(roles[e["app"]]) or ""):
            current.append(e)
        else:
            history.append(e)
    return current, history, other


def regrant_plan(
    s: Slot,
    ledger: list,
    live_sps: dict[str, str],
    plan_rows: list[dict],
    protected: set[str],
) -> tuple[list[dict], list[dict], list[tuple[object, str]]]:
    """(to re-grant, history skipped, refused with why) for `regrant`.

    plan_rows are the records a deploy would make now (ledger_entries of the
    current grant plan and the live SPs). A current record must be one of them;
    any record that isn't the slot's, or names a live slot SP under the other
    app, is refused too. One refusal means nothing is granted.
    """
    current, history, other = split_ledger(s, ledger, live_sps, protected)
    refused: list[tuple[object, str]] = [
        (
            e,
            "not a slot record (another app, a protected or non-SP principal, "
            "or a privilege or securable a slot never grants)",
        )
        for e in other
    ]
    live = {sp for sp in live_sps.values() if sp}
    skipped = []
    for e in history:
        if e["principal"] in live:
            refused.append((e, "a live slot SP recorded under the other app"))
        else:
            skipped.append(e)
    planned = {_entry_key(e) + (e["app"],) for e in plan_rows}
    apply = []
    for e in current:
        if _entry_key(e) + (e["app"],) in planned:
            apply.append(e)
        else:
            refused.append((e, "not in the grant plan a deploy would apply now"))
    return apply, skipped, refused


def dev_principals(github_vars: dict) -> set[str]:
    """dev's own app SPs, as the dev Environment names them: never revoked."""
    v = export_bundle_vars.resolve(
        github_vars, {"agent_sp_client_id", "reviewer_sp_client_id"}
    )
    return {x for x in v.values() if x}


def dev_pg_hosts(github_vars: dict) -> tuple[str, ...]:
    """dev's Postgres host, as the dev Environment names it: never a slot's.

    The PENDING placeholder (.env.example) isn't a host, so it isn't returned.
    """
    v = export_bundle_vars.resolve(github_vars, {"lakebase_pg_host"})
    return tuple(x for x in v.values() if x and x.strip().upper() != PENDING)


# ── Workspace operations ──────────────────────────────────────────────────────


class SlotOps:
    def __init__(self, w, s: Slot):
        self.w = w
        self.s = s

    # Lakebase branch and endpoint

    def find_branch(self):
        from databricks.sdk.errors import NotFound

        try:
            return self.w.postgres.get_branch(name=self.s.branch)
        except NotFound:
            return None

    def ensure_branch(self):
        from databricks.sdk.service.postgres import Branch, BranchSpec
        from google.protobuf.duration_pb2 import Duration

        branch = self.find_branch()
        if branch is not None:
            check_branch(self.s, branch)
            log(f"Reusing Lakebase branch {self.s.branch} (expires {_expiry(branch)})")
            self.extend_expiry()
            return branch
        log(
            f"Creating Lakebase branch {self.s.branch} from {self.s.source_branch} "
            f"(a copy of dev's data now; expires in {BRANCH_TTL_S // 86400} days)"
        )
        started = time.monotonic()

        def create(ttl):
            return self.w.postgres.create_branch(
                parent=self.s.project,
                branch=Branch(
                    spec=BranchSpec(source_branch=self.s.source_branch, ttl=ttl)
                ),
                branch_id=self.s.branch_id,
            ).wait()

        try:
            branch = create(Duration(seconds=BRANCH_TTL_S))
        except Exception as e:  # noqa: BLE001 — only an expiry refusal is retried
            if "ttl" not in str(e).lower() and "expir" not in str(e).lower():
                raise
            log(f"  the expiry was refused ({e}); creating it without one")
            branch = create(None)
        log(f"  created in {time.monotonic() - started:.0f}s")
        check_branch(self.s, branch, created=True)
        return branch

    def extend_expiry(self) -> bool:
        """Move a reused branch's expiry to a week from now, if the API allows it."""
        from databricks.sdk.common.types.fieldmask import FieldMask
        from databricks.sdk.service.postgres import Branch, BranchSpec
        from google.protobuf.timestamp_pb2 import Timestamp

        until = Timestamp(seconds=int(time.time()) + BRANCH_TTL_S)
        try:
            self.w.postgres.update_branch(
                name=self.s.branch,
                branch=Branch(name=self.s.branch, spec=BranchSpec(expire_time=until)),
                update_mask=FieldMask(["spec.expire_time"]),
            ).wait()
        except Exception as e:  # noqa: BLE001 — the expiry is a backstop, not a gate
            log(f"  WARNING: the expiry wasn't extended ({type(e).__name__}: {e})")
            return False
        log(f"  expiry extended to {until.ToJsonString()}")
        return True

    def wait_branch_ready(self, timeout_s: float = HOST_WAIT_S):
        """The branch, once the API reports it READY.

        ARCHIVED with no pending_state, and DELETED, fail at once, naming the
        states and the operator's next step (unusable_branch): polling never
        ends them. Any other state, or none, keeps polling to the timeout.
        """
        deadline = time.monotonic() + timeout_s
        while True:
            branch = self.find_branch()
            st = getattr(branch, "status", None)
            state = str(getattr(getattr(st, "current_state", None), "value", "") or "")
            if branch is not None and state in BRANCH_READY_STATES:
                log(f"Branch {self.s.branch}: {state}")
                return branch
            why = unusable_branch(self.s, branch) if branch is not None else ""
            if why:
                raise BranchUnusable(why)
            if time.monotonic() > deadline:
                raise RuntimeError(
                    f"branch {self.s.branch} isn't READY after {timeout_s:.0f}s "
                    f"(state {state or 'missing'})"
                )
            time.sleep(10)

    def _rw_endpoints(self) -> list:
        out = []
        for e in self.w.postgres.list_endpoints(parent=self.s.branch):
            kind = getattr(
                getattr(e, "status", None), "endpoint_type", None
            ) or getattr(getattr(e, "spec", None), "endpoint_type", None)
            if kind is None or "READ_WRITE" in str(getattr(kind, "value", kind)):
                out.append(e)
        return out

    def find_endpoint(self):
        eps = self._rw_endpoints() if self.find_branch() is not None else []
        return eps[0] if eps else None

    def ensure_endpoint(self):
        from databricks.sdk.service.postgres import Endpoint, EndpointSpec, EndpointType
        from google.protobuf.duration_pb2 import Duration

        eps = self._rw_endpoints()
        if eps:
            check_endpoint(self.s, eps[0].name or "")
            log(f"Reusing endpoint {eps[0].name}")
            return eps[0]
        log(
            f"Creating endpoint {self.s.branch}/endpoints/{ENDPOINT_ID} "
            f"({ENDPOINT_MIN_CU}-{ENDPOINT_MAX_CU} CU, suspends after {ENDPOINT_SUSPEND_S}s idle)"
        )
        ep = self.w.postgres.create_endpoint(
            parent=self.s.branch,
            endpoint=Endpoint(
                spec=EndpointSpec(
                    endpoint_type=EndpointType.ENDPOINT_TYPE_READ_WRITE,
                    autoscaling_limit_min_cu=ENDPOINT_MIN_CU,
                    autoscaling_limit_max_cu=ENDPOINT_MAX_CU,
                    suspend_timeout_duration=Duration(seconds=ENDPOINT_SUSPEND_S),
                )
            ),
            endpoint_id=ENDPOINT_ID,
        ).wait()
        check_endpoint(self.s, ep.name or "")
        return ep

    def wait_host(self, endpoint_name: str, timeout_s: float = HOST_WAIT_S) -> str:
        """The endpoint's host once it has one and the API reports it ACTIVE or IDLE."""
        check_endpoint(self.s, endpoint_name)
        deadline = time.monotonic() + timeout_s
        while True:
            ep = self.w.postgres.get_endpoint(name=endpoint_name)
            st = getattr(ep, "status", None)
            host = getattr(getattr(st, "hosts", None), "host", None)
            state = str(getattr(getattr(st, "current_state", None), "value", "") or "")
            if host and state in ENDPOINT_READY_STATES:
                log(f"Endpoint {endpoint_name}: {state}, host {host}")
                return host
            if time.monotonic() > deadline:
                raise RuntimeError(
                    f"endpoint {endpoint_name} has no usable host after {timeout_s:.0f}s "
                    f"(state {state or 'missing'}, host {host or 'none'}; "
                    f"ready is {' or '.join(ENDPOINT_READY_STATES)} with a host)"
                )
            time.sleep(10)

    def delete_branch(self) -> None:
        branch = self.find_branch()
        if branch is None:
            log(f"Lakebase branch {self.s.branch} is already gone")
            return
        check_branch(self.s, branch)
        log(f"Deleting Lakebase branch {self.s.branch} and its endpoint")
        self.w.postgres.delete_branch(name=self.s.branch).wait()

    # Apps and their service principals

    def find_app(self, name: str):
        from databricks.sdk.errors import NotFound

        if name not in self.s.apps.values():
            raise Refused(f"{name!r} isn't one of slot {self.s.slot}'s apps")
        try:
            return self.w.apps.get(name=name)
        except NotFound:
            return None

    def app_sp(self, name: str) -> str:
        app = self.find_app(name)
        return (getattr(app, "service_principal_client_id", "") or "") if app else ""

    def ensure_app(self, name: str) -> str:
        """The app's SP client id, creating the app without compute if it's missing."""
        from databricks.sdk.service.apps import App

        if self.find_app(name) is None:
            log(f"Creating app {name} without compute, so its service principal exists")
            self.w.apps.create(app=App(name=name), no_compute=True)
        deadline = time.monotonic() + SP_WAIT_S
        while True:
            sp = self.app_sp(name)
            if sp:
                return sp
            if time.monotonic() > deadline:
                raise RuntimeError(
                    f"app {name} reports no service principal after {SP_WAIT_S}s"
                )
            time.sleep(5)

    # Postgres roles, on the slot's branch only

    def ensure_role(self, app_role: str, sp: str) -> None:
        """The SP's Postgres role on the slot's branch, through add_lakebase_roles.py.

        Superuser on the branch, like dev's reviewer: the branch's tables are
        copies owned by dev's roles, and the reviewer's migrations GRANT. It
        reaches nothing outside the branch.
        """
        if not _UUID_RE.match(sp or ""):
            raise Refused(f"{sp!r} isn't a service principal client id")
        roles = _lakebase_roles_module()
        roles.ensure_role(
            self.w, self.s.branch, sp, role_id=self.s.role_id(app_role), superuser=True
        )

    # Unity Catalog read grants for the slot SPs, recorded in the slot's state

    def ledger_path(self) -> str:
        user = self.w.current_user.me().user_name
        return (
            f"/Workspace/Users/{user}/.bundle/{BUNDLE_NAME}/{self.s.slot}/{LEDGER_FILE}"
        )

    def read_ledger(self) -> list[dict]:
        from databricks.sdk.errors import NotFound
        from databricks.sdk.service.workspace import ExportFormat

        try:
            raw = self.w.workspace.download(
                self.ledger_path(), format=ExportFormat.AUTO
            )
            data = json.loads(raw.read() or b"[]")
        except NotFound:
            return []
        if not isinstance(data, list):
            raise RuntimeError(f"{self.ledger_path()} isn't a list of grants")
        return data

    def write_ledger(self, entries: list[dict]) -> None:
        from databricks.sdk.service.workspace import ImportFormat

        path = self.ledger_path()
        self.w.workspace.mkdirs(path.rsplit("/", 1)[0])
        self.w.workspace.upload(
            path,
            json.dumps(entries, indent=2).encode(),
            format=ImportFormat.AUTO,
            overwrite=True,
        )
        log(f"Recorded {len(entries)} grant(s) in {path}")

    def apply_entries(self, entries: list[dict], *, revoke: bool) -> list[dict]:
        """Add (or remove) recorded grants, one call per securable and SP.

        Returns the records that failed. Only read privileges ever pass. A
        revoke on a securable or principal that no longer exists has nothing
        left to remove, so it counts as done.
        """
        from databricks.sdk.service.catalog import PermissionsChange, Privilege

        grouped: dict[tuple, list[dict]] = {}
        for e in entries:
            if e["privilege"] not in READ_PRIVILEGES:
                raise Refused(
                    f"refusing to change {e['privilege']} on {e['full_name']}"
                )
            key = (e["securable_type"], e["full_name"], e["principal"])
            grouped.setdefault(key, []).append(e)
        failed: list[dict] = []
        for (stype, full_name, sp), group in grouped.items():
            privs = [e["privilege"] for e in group]
            p = [Privilege(x) for x in privs]
            change = (
                PermissionsChange(principal=sp, remove=p)
                if revoke
                else PermissionsChange(principal=sp, add=p)
            )
            verb = "Revoking" if revoke else "Granting"
            log(f"{verb} {', '.join(privs)} on {stype} {full_name} for SP {sp}")
            try:
                self.w.grants.update(
                    securable_type=stype, full_name=full_name, changes=[change]
                )
            except Exception as e:  # noqa: BLE001 — report every failure, then decide
                if revoke and _already_gone(e):
                    log(f"  nothing left to revoke ({type(e).__name__}: {e})")
                    continue
                log(f"  WARNING: {type(e).__name__}: {e}")
                failed.extend(group)
        return failed

    def effective_privileges(self, stype: str, full_name: str, sp: str) -> set[str]:
        """The SP's privileges in effect on a securable, inherited ones included."""
        have: set[str] = set()
        token = None
        while True:
            res = self.w.grants.get_effective(
                securable_type=stype,
                full_name=full_name,
                principal=sp,
                page_token=token,
            )
            for a in getattr(res, "privilege_assignments", None) or []:
                if getattr(a, "principal", None) != sp:
                    continue
                for p in getattr(a, "privileges", None) or []:
                    v = getattr(p, "privilege", None)
                    v = getattr(v, "value", v)
                    if v:
                        have.add(str(v))
            token = getattr(res, "next_page_token", None)
            if not token:
                return have

    def missing_grants(self, entries: list[dict]) -> tuple[list[dict], list[dict]]:
        """(missing, unreadable) among records: one read per securable and SP.

        Read only. A record is missing when its privilege isn't in effect for
        its SP, directly or inherited (dev's CD resets dev's schema and model
        service grants to dev's list). One whose securable or SP couldn't
        be read is unreadable, which isn't a pass either.
        """
        grouped: dict[tuple, list[dict]] = {}
        for e in entries:
            key = (e["securable_type"], e["full_name"], e["principal"])
            grouped.setdefault(key, []).append(e)
        missing: list[dict] = []
        unreadable: list[dict] = []
        for (stype, full_name, sp), group in grouped.items():
            try:
                have = self.effective_privileges(stype, full_name, sp)
            except Exception as e:  # noqa: BLE001 — report it, never call it a pass
                log(
                    f"WARNING: couldn't read the grants in effect on {stype} "
                    f"{full_name} for SP {sp} ({type(e).__name__}: {e})"
                )
                unreadable.extend(group)
                continue
            if ALL_PRIVILEGES in have:
                continue
            missing.extend(e for e in group if e["privilege"] not in have)
        return missing, unreadable


def describe(entries: list[dict]) -> str:
    seen = []
    for e in entries:
        d = f"{e['securable_type']} {e['full_name']} ({e['principal']})"
        if d not in seen:
            seen.append(d)
    return "; ".join(seen)


def _already_gone(e: Exception) -> bool:
    """A grants error that means the securable or the principal no longer exists."""
    from databricks.sdk.errors import NotFound

    if isinstance(e, NotFound):
        return True
    msg = str(e).lower()
    return any(s in msg for s in ("does not exist", "not found", "could not find"))


def _lakebase_roles_module():
    """scripts/add_lakebase_roles.py, for its role helpers.

    The module reads two SP ids from the environment at import, for its own
    main(); its helpers take every value as an argument. Set placeholders only
    for the import, so they never reach a deploy command.
    """
    if "add_lakebase_roles" in sys.modules:
        return sys.modules["add_lakebase_roles"]
    keys = ("REVIEWER_SP_CLIENT_ID", "AGENT_SP_CLIENT_ID")
    saved = {k: os.environ.get(k) for k in keys}
    try:
        for k in keys:
            os.environ[k] = os.environ.get(k) or "unused-by-the-role-helpers"
        import add_lakebase_roles
    finally:
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
    return add_lakebase_roles


def _expiry(branch) -> str:
    t = getattr(getattr(branch, "status", None), "expire_time", None)
    try:
        return t.ToJsonString() if t is not None else "never"
    except Exception:  # noqa: BLE001
        return str(t)


def _when(ts) -> str:
    """A branch status timestamp (a protobuf Timestamp from the SDK) as text."""
    if not ts:
        return "unknown"
    to_json = getattr(ts, "ToJsonString", None)
    return to_json() if callable(to_json) else str(ts)


def _state(value) -> str:
    """An SDK enum's string ("" for none, or a value the SDK doesn't know)."""
    return str(getattr(value, "value", "") or "")


def unusable_branch(s: Slot, branch) -> str:
    """Why a deploy can't wait for this branch to be READY, or "" if it can.

    ARCHIVED with no pending_state, and DELETED, don't end by polling. Each
    message names the slot, the branch's current_state, pending_state and
    state_change_time, and what an operator does next.
    """
    st = getattr(branch, "status", None)
    state = _state(getattr(st, "current_state", None))
    pending = _state(getattr(st, "pending_state", None))
    states = (
        f"current_state {state}, pending_state {pending or 'none'}, since "
        f"{_when(getattr(st, 'state_change_time', None))}"
    )
    if state == BRANCH_ARCHIVED and not pending:
        return (
            f"slot {s.slot}'s Lakebase branch {s.branch} is ARCHIVED ({states}). "
            "Polling never unarchives a branch, and a preview deploy doesn't "
            "connect to it. Operator: open the branch's tables in the Lakebase "
            "UI (an access unarchives it), wait until it reads READY, then "
            f"deploy slot {s.slot} again"
        )
    if state == BRANCH_DELETED:
        return (
            f"slot {s.slot}'s Lakebase branch {s.branch} is DELETED ({states}; "
            f"deleted at {_when(getattr(st, 'delete_time', None))}, purged at "
            f"{_when(getattr(st, 'purge_time', None))}). A slot's branch expires "
            f"{BRANCH_TTL_S // 86400} days after its last deploy. Operator: "
            f"undelete it with `databricks postgres undelete-branch {s.branch}` "
            f"and deploy slot {s.slot} again, or deploy it after the purge time: "
            f"the deploy then makes a new branch from {s.source_branch}, and the "
            "slot's checkpoints are gone"
        )
    return ""


# ── Actions ───────────────────────────────────────────────────────────────────


@contextmanager
def slot_lock(slot: str):
    d = APPS_DIR / ".databricks"
    d.mkdir(parents=True, exist_ok=True)
    with open(d / f"factory_preview_{slot}.lock", "w") as f:
        try:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise Refused(
                f"another {slot} action is running from this checkout"
            ) from None
        try:
            yield
        finally:
            fcntl.flock(f, fcntl.LOCK_UN)


def _context():
    profile = os.environ.get("DATABRICKS_CONFIG_PROFILE", "")
    if not profile:
        raise Refused(
            "DATABRICKS_CONFIG_PROFILE isn't set (the launcher sets dev's profile)"
        )
    try:
        github_vars = json.loads(os.environ.get("FACTORY_GITHUB_VARS") or "{}")
    except json.JSONDecodeError as e:
        raise Refused(f"FACTORY_GITHUB_VARS isn't JSON: {e}") from None
    if not isinstance(github_vars, dict) or not github_vars:
        raise Refused(
            "FACTORY_GITHUB_VARS is empty (the launcher passes dev's Environment variables)"
        )
    from databricks.sdk import WorkspaceClient

    try:
        w = WorkspaceClient(profile=profile)
    except ValueError as e:
        # The SDK raises ValueError when no credential strategy works: the
        # profile exists, but there's no usable login for it on this host.
        raise Refused(
            f"profile {profile!r} has no usable login here ({e}); a person runs "
            f"`databricks auth login --profile {profile}` on this host"
        ) from None
    host = check_workspace(w.config.host, github_vars)
    log(f"workspace {host} (profile {profile}), as {w.current_user.me().user_name}")
    return w, github_vars


def _dev_checkpoint_roles() -> tuple[str, ...]:
    dev = target_vars(SHARED_TARGETS, "dev")
    prod = target_vars(SHARED_TARGETS, "prod")
    return tuple(
        r
        for r in (dev.get("checkpoint_group_name"), prod.get("checkpoint_group_name"))
        if r
    )


def _configure(
    s: Slot,
    github_vars: dict,
    runtime: dict,
    fault: str | None,
    *,
    slot_host: str,
    require_host: bool,
    warehouse_fault: str | None = None,
):
    """Point this process at the slot, then resolve and check the bundle config.

    slot_host is the slot endpoint's host as the Lakebase API reported it; the
    resolved config must carry exactly that host (check_config).
    """
    from _deploy_lib import _bundle_summary, _vars, load_config

    variables = export_bundle_vars.load_bundle_variables()
    env = slot_environment(
        dict(os.environ),
        github_vars,
        target_vars(PREVIEW_TARGETS, s.slot),
        runtime,
        variables,
        fault,
        warehouse_fault,
    )
    os.environ.clear()
    os.environ.update(env)
    cfg = load_config(s.slot, bundle_dir=APPS_DIR)
    check_config(
        cfg,
        s,
        slot_host=slot_host,
        require_host=require_host,
        dev_checkpoint_roles=_dev_checkpoint_roles(),
        dev_hosts=dev_pg_hosts(github_vars),
    )
    resolved = _vars(_bundle_summary(s.slot, APPS_DIR))
    return cfg, resolved


def _live(ops: SlotOps) -> tuple[str, str, dict[str, str]]:
    """(host, endpoint id, SPs) as they are now, without creating anything."""
    ep = ops.find_endpoint()
    host, endpoint_id = "", ""
    if ep is not None:
        endpoint_id = check_endpoint(ops.s, ep.name or "")
        host = (
            getattr(getattr(getattr(ep, "status", None), "hosts", None), "host", "")
            or ""
        )
    sps = {role: ops.app_sp(name) for role, name in ops.s.apps.items()}
    return host, endpoint_id, sps


def do_deploy(s: Slot, args) -> int:
    # Both switches are read, and a bad value in either refuses, before either
    # file is consumed or anything else runs.
    fault, fault_file = resolve_fault(args.fault, s.slot)
    warehouse_fault, warehouse_fault_file = resolve_warehouse_fault(s.slot)
    if fault is not None:
        log(f"preview fault: {fault} (from {fault_file or '--fault'})")
    if warehouse_fault is not None:
        log(f"preview warehouse fault: {warehouse_fault} (from {warehouse_fault_file})")
    # Consumed by the deploy that reads them, whatever happens next, so a
    # refused or failed deploy leaves no fault armed for the one after.
    for consumed in (fault_file, warehouse_fault_file):
        if consumed is not None:
            consumed.unlink()
    w, github_vars = _context()
    # Every refusal the configuration can raise, before anything is created.
    slot_environment(
        dict(os.environ),
        github_vars,
        target_vars(PREVIEW_TARGETS, s.slot),
        runtime_vars("", "", {}),
        export_bundle_vars.load_bundle_variables(),
        fault,
        warehouse_fault,
    )
    # After the fault file is consumed, so a failed build leaves none armed.
    build_frontend()
    from _deploy_lib import Runner

    with slot_lock(s.slot):
        ops = SlotOps(w, s)
        ops.ensure_branch()
        ops.wait_branch_ready()
        ep = ops.ensure_endpoint()
        host = ops.wait_host(ep.name)
        sps = {role: ops.ensure_app(name) for role, name in s.apps.items()}
        for role, sp in sps.items():
            ops.ensure_role(role, sp)
        # host is the API's, from wait_host: the guard compares the resolved
        # config with it, so a deploy goes to no Postgres host but this one.
        cfg, resolved = _configure(
            s,
            github_vars,
            runtime_vars(host, check_endpoint(s, ep.name), sps),
            fault,
            slot_host=host,
            require_host=True,
            warehouse_fault=warehouse_fault,
        )
        # Record the grants before making them, so destroy can always find them.
        entries = ledger_entries(s, grant_plan(resolved), sps)
        ops.write_ledger(merge_ledger(ops.read_ledger(), entries))
        failed = ops.apply_entries(entries, revoke=False)
        # The slot's linked experiment first: its own bundle,
        # through the plan guard, then its id for the agent's app resource.
        deploy_slot_experiment(cfg)
        r = Runner(cfg, bundle_dir=APPS_DIR, bundle_name=BUNDLE_NAME)
        r.bind_existing_apps()
        # The apps bundle's own read-only preflight (syntax, built frontend).
        subprocess.run([sys.executable, str(SCRIPTS / "preflight_apps.py")], check=True)
        subprocess.run(
            ["databricks", "bundle", "validate", "-t", s.slot], cwd=APPS_DIR, check=True
        )
        r.bundle_deploy()
        r.apps_deploy(None)
        r.start_apps()
        print_status(ops)
        if failed:
            log(
                "WARNING: these grants failed, so the slot may not read them: "
                + describe(failed)
            )
    return 0


def deploy_slot_experiment(cfg) -> str:
    """Deploy bundles/slots/mlflow for this slot, then export its experiment id.

    Through the plan guard (scripts/bundle_plan.py): plan, check, then apply that
    same plan. A create is allowed only while the slot has no state in that
    bundle; a create with state, or a create whose name already exists, is a
    lost experiment, and the deploy stops for review. Nothing is
    adopted. After the deploy, the experiment must be linked to the slot's
    tables in dev's schema. Its id goes to the apps deploy as
    mlflow_traces_experiment_id. Destroy never touches this bundle.
    """
    from _deploy_lib import Runner

    r = Runner(cfg, bundle_dir=SLOT_EXPERIMENT_DIR, bundle_name=SLOT_EXPERIMENT_BUNDLE)
    linked = r.guarded_experiment_deploy(
        (SLOT_EXPERIMENT_KEY,), create_needs_no_state=True, adopt=False
    )
    ids = r.check_experiment_links(linked)
    os.environ["BUNDLE_VAR_mlflow_traces_experiment_id"] = ids[SLOT_EXPERIMENT_KEY]
    log(
        f"slot experiment {linked[SLOT_EXPERIMENT_KEY]['name']}: {ids[SLOT_EXPERIMENT_KEY]}"
    )
    # CD's own scorer step, with only the 5 names the alerts
    # read, at 1.0. A slot holds them only while it's up: stop and destroy
    # stop them (stop_slot_scorers). The registrant is whoever deploys the slot.
    from _deploy_lib import ALERT_SCORER_NAMES

    r.register_trace_scorers(
        ids[SLOT_EXPERIMENT_KEY], names=ALERT_SCORER_NAMES, sample_rate=1.0
    )
    return ids[SLOT_EXPERIMENT_KEY]


def stop_slot_scorers(w, slot: str) -> None:
    """Stop the slot proof's scorers on the slot's experiment, if it has one.

    Before the apps stop or go (slot scorers run only for a proof). A
    failure here only warns: it must never keep a slot from stopping.
    """
    from databricks.sdk.errors import NotFound

    from _deploy_lib import ALERT_SCORER_NAMES, run_scorer_monitor

    name = SLOT_EXPERIMENT_PATH.format(slot=slot)
    try:
        exp_id = w.experiments.get_by_name(
            experiment_name=name
        ).experiment.experiment_id
    except NotFound:
        log(f"{name}: no experiment, so no scorers to stop")
        return
    except Exception as e:  # noqa: BLE001 - the lookup is best effort too
        log(
            f"WARNING: stopping the scorers on {name} failed: the experiment "
            f"lookup raised {type(e).__name__}: {e}"
        )
        return
    try:
        run_scorer_monitor(
            w, slot, exp_id, names=ALERT_SCORER_NAMES, stop=True, log=log
        )
    except Exception as e:  # noqa: BLE001 - warn, never block the stop
        log(f"WARNING: stopping the scorers on {name} failed: {e}")


def validate_slot_experiment(cfg, w) -> None:
    """`bundle validate` of the slot's experiment bundle, and its id if it exists."""
    from _deploy_lib import Runner

    r = Runner(cfg, bundle_dir=SLOT_EXPERIMENT_DIR, bundle_name=SLOT_EXPERIMENT_BUNDLE)
    res = r._validated_config()["resources"]["experiments"][SLOT_EXPERIMENT_KEY]
    log(f"slot experiment {res['name']}: trace_location {res.get('trace_location')}")
    try:
        exp = w.experiments.get_by_name(experiment_name=res["name"]).experiment
        os.environ["BUNDLE_VAR_mlflow_traces_experiment_id"] = exp.experiment_id
    except Exception as e:  # noqa: BLE001 - validate creates nothing
        log(
            f"slot experiment not created yet ({type(e).__name__}); a deploy creates it"
        )


def build_frontend() -> None:
    """Build the reviewer frontend the apps bundle ships (SKIP_FRONTEND_BUILD=1 skips)."""
    frontend = REPO_ROOT / "reviewer_app" / "frontend"
    if os.environ.get("SKIP_FRONTEND_BUILD") or not frontend.is_dir():
        log("Skipping the reviewer frontend build")
        return
    log("Building the reviewer frontend (SKIP_FRONTEND_BUILD=1 skips it)")
    if not (frontend / "node_modules").is_dir():
        subprocess.run(["npm", "ci"], cwd=frontend, check=True)
    subprocess.run(["npm", "run", "build"], cwd=frontend, check=True)


def do_validate(s: Slot, args) -> int:
    fault, fault_file = resolve_fault(args.fault, s.slot)
    # Read and checked, never consumed: validate leaves the file for the deploy.
    warehouse_fault, warehouse_fault_file = resolve_warehouse_fault(s.slot)
    w, github_vars = _context()
    ops = SlotOps(w, s)
    branch = ops.find_branch()
    if branch is not None:
        check_branch(s, branch)
    host, endpoint_id, sps = _live(ops)
    # Read-only: a slot with no endpoint yet resolves to PENDING, which only a
    # deploy (require_host) would refuse.
    cfg, resolved = _configure(
        s,
        github_vars,
        runtime_vars(host, endpoint_id, sps),
        fault,
        slot_host=host,
        require_host=False,
        warehouse_fault=warehouse_fault,
    )
    validate_slot_experiment(cfg, w)
    subprocess.run(
        ["databricks", "bundle", "validate", "-t", s.slot], cwd=APPS_DIR, check=True
    )
    log(
        f"apps {s.reviewer_app} and {s.agent_app}: "
        + ", ".join(
            f"{n} {'exists' if sps[r] else 'would be created'}"
            for r, n in s.apps.items()
        )
    )
    log(
        f"branch {s.branch}: {'exists' if branch is not None else 'would be created from ' + s.source_branch}"
    )
    log(
        f"agent ENDPOINT_NAME {cfg.endpoint_name}, PGHOST {cfg.pg_host}, "
        f"PGUSER {cfg.checkpoint_role_name}"
    )
    for g in grant_plan(resolved):
        log(
            f"would grant {', '.join(g.privileges)} on {g.securable_type} {g.full_name} to the {g.app_role} SP"
        )
    log(f"{len(ops.read_ledger())} grant(s) recorded for the slot now")
    if fault is not None:
        log(
            f"preview fault for the next deploy: {fault} (from {fault_file or '--fault'})"
        )
    if warehouse_fault is not None:
        log(
            f"preview warehouse fault for the next deploy: {warehouse_fault} "
            f"(from {warehouse_fault_file})"
        )
    log("validate: OK (nothing was created or changed)")
    return 0


def print_status(ops: SlotOps) -> None:
    s = ops.s
    print(f"\n=== slot {s.slot} ===", flush=True)
    for role, name in s.apps.items():
        app = ops.find_app(name)
        if app is None:
            print(f"{role:9} {name}: not deployed")
            continue
        cs = getattr(getattr(app, "compute_status", None), "state", None)
        st = getattr(getattr(app, "app_status", None), "state", None)
        dep = getattr(app, "active_deployment", None)
        url = getattr(app, "url", "") or ""
        print(
            f"{role:9} {name}: compute {getattr(cs, 'value', cs)}, app {getattr(st, 'value', st)}"
        )
        print(
            f"          url {url or '-'}   health {url + '/health' if url else '-'}   me {url + '/api/me' if url else '-'}"
        )
        print(
            f"          service principal {getattr(app, 'service_principal_client_id', '') or '-'}"
        )
        if dep is not None:
            dst = getattr(getattr(dep, "status", None), "state", None)
            print(
                f"          deployment {getattr(dep, 'deployment_id', '-')} "
                f"{getattr(dst, 'value', dst)} at {getattr(dep, 'create_time', '-')}"
            )
    branch = ops.find_branch()
    if branch is None:
        print(f"branch    {s.branch}: none")
    else:
        bst = getattr(branch, "status", None)
        state = getattr(getattr(bst, "current_state", None), "value", None)
        print(
            f"branch    {s.branch}: {state}, from {getattr(bst, 'source_branch', '?')}, "
            f"expires {_expiry(branch)}"
        )
        for ep in ops._rw_endpoints():
            est = getattr(ep, "status", None)
            print(
                f"endpoint  {ep.name}: {getattr(getattr(est, 'current_state', None), 'value', None)}, "
                f"host {getattr(getattr(est, 'hosts', None), 'host', None)}, "
                f"{getattr(est, 'autoscaling_limit_min_cu', '?')}-{getattr(est, 'autoscaling_limit_max_cu', '?')} CU"
            )
    pending = FAULT_DIR / f"{s.slot}{FAULT_SUFFIX}"
    if pending.is_file():
        print(
            f"pending preview fault for the next deploy: {pending.read_text().strip()}"
        )
    pending = FAULT_DIR / f"{s.slot}{WAREHOUSE_FAULT_SUFFIX}"
    if pending.is_file():
        print(
            "pending preview warehouse fault for the next deploy: "
            f"{pending.read_text().strip()}"
        )
    sys.stdout.flush()


def _grant_line(e: dict) -> str:
    return (
        f"{e['privilege']} on {e['securable_type']} {e['full_name']} "
        f"for SP {e['principal']} ({e['app']})"
    )


def print_grants(ops: SlotOps, protected: set[str]) -> int:
    """The recorded grants against the grants in effect; 1 if any is missing.

    Read only. Only records for the apps' current SPs are checked. An older
    SP's records (history, kept for destroy) and records that aren't the
    slot's are listed, and fail nothing.
    """
    s = ops.s
    sps = {role: ops.app_sp(name) for role, name in s.apps.items()}
    ledger = ops.read_ledger()
    current, history, other = split_ledger(s, ledger, sps, protected)
    missing, unreadable = ops.missing_grants(current)
    print(
        f"grants    {len(ledger)} recorded: {len(current)} for the apps' current "
        f"SPs ({len(current) - len(missing) - len(unreadable)} in effect, "
        f"{len(missing)} missing, {len(unreadable)} unreadable), "
        f"{len(history)} history, {len(other)} not the slot's"
    )
    for e in missing:
        print(f"  MISSING     {_grant_line(e)}")
    for e in unreadable:
        print(f"  UNREADABLE  {_grant_line(e)}")
    olds: dict[tuple[str, str], int] = {}
    for e in history:
        olds[(e["app"], e["principal"])] = olds.get((e["app"], e["principal"]), 0) + 1
    for (app, sp), n in olds.items():
        print(
            f"  history     SP {sp} ({app}, not the app's SP now): {n} record(s), "
            "kept for destroy, never re-granted"
        )
    for e in other:
        print(f"  not slot's  {e!r}")
    sys.stdout.flush()
    if missing or unreadable:
        log(
            f"status: {len(missing) + len(unreadable)} recorded grant(s) aren't "
            f"confirmed in effect. `regrant {s.slot}` re-applies the missing ones "
            f"(through the launcher, `deploy {s.slot}` does too)"
        )
        return 1
    return 0


def do_status(s: Slot, args) -> int:
    w, github_vars = _context()
    ops = SlotOps(w, s)
    print_status(ops)
    return print_grants(ops, dev_principals(github_vars))


def do_regrant(s: Slot, args) -> int:
    """Re-apply the recorded grants of the apps' current SPs.

    Every read comes first: the live SPs, the grant plan a deploy would apply
    now (through the slot-guarded config) and the record. Any refused record
    stops the run before the first grant, with nothing changed. Then only the
    current SPs' records are granted, and checked in effect. The record is
    never written.

    No bundle deploy, run or destroy. The plan comes from _configure, the
    path deploy uses, so the regrant plan is the deploy plan. Its only
    command is the read-only `databricks bundle summary -t pvN -o json`, run
    twice: load_config's own (for the Config check_config guards), then
    _configure's (for the raw variables grant_plan reads, which Config
    doesn't carry). A summary that fails stops the run with nothing granted.
    """
    w, github_vars = _context()
    ops = SlotOps(w, s)
    with slot_lock(s.slot):
        host, endpoint_id, sps = _live(ops)
        _, resolved = _configure(
            s,
            github_vars,
            runtime_vars(host, endpoint_id, sps),
            None,
            slot_host=host,
            require_host=False,
        )
        plan_rows = ledger_entries(s, grant_plan(resolved), sps)
        ledger = ops.read_ledger()
        apply, skipped, refused = regrant_plan(
            s, ledger, sps, plan_rows, dev_principals(github_vars)
        )
        for e in skipped:
            log(f"skipping history (an older SP of {e['app']}): {_grant_line(e)}")
        if refused:
            for e, why in refused:
                log(f"REFUSED: {why}: {e!r}")
            log(
                f"ERROR: {len(refused)} record(s) refused, so nothing was granted. A "
                "stale record needs `destroy` then `deploy`, which records afresh"
            )
            return 1
        if not apply:
            log(
                f"ERROR: nothing is recorded for the apps' current SPs "
                f"({len(ledger)} record(s)); `deploy {s.slot}` grants and records"
            )
            return 1
        failed = ops.apply_entries(apply, revoke=False)
        if failed:
            log(f"ERROR: these grants failed: {describe(failed)}")
            return 1
        missing, unreadable = ops.missing_grants(apply)
        if missing or unreadable:
            log(
                "ERROR: granted, but not confirmed in effect: "
                + describe(missing + unreadable)
            )
            return 1
        log(
            f"regrant: OK. {len(apply)} recorded grant(s) re-applied and in effect, "
            f"{len(skipped)} history record(s) skipped; the record is unchanged"
        )
    return 0


def do_stop(s: Slot, args) -> int:
    from databricks.sdk.errors import NotFound

    w, _ = _context()
    ops = SlotOps(w, s)
    with slot_lock(s.slot):
        stop_slot_scorers(w, s.slot)
        for name in s.apps.values():
            if ops.find_app(name) is None:
                log(f"{name}: not deployed")
                continue
            log(f"Stopping {name}")
            try:
                w.apps.stop_and_wait(name=name)
            except NotFound:
                log(f"  {name} is gone")
            except Exception as e:  # noqa: BLE001 — already stopped or stopping
                log(f"  stop returned: {e}")
    print_status(ops)
    return 0


def do_destroy(s: Slot, args) -> int:
    w, github_vars = _context()
    ops = SlotOps(w, s)
    with slot_lock(s.slot):
        branch = ops.find_branch()
        if branch is not None:
            check_branch(s, branch)
        # The experiment stays (destroy never touches it); its scorers stop.
        stop_slot_scorers(w, s.slot)
        host, endpoint_id, sps = _live(ops)
        # Revoke exactly the grants the slot recorded, and nothing else: no
        # recomputed plan, no grant the record doesn't hold.
        ledger = ops.read_ledger()
        entries = revocable(s, ledger, dev_principals(github_vars))
        if entries:
            failed = ops.apply_entries(entries, revoke=True)
            if failed:
                # Keep the records that failed where the next destroy finds
                # them, and stop before anything that would delete them (the
                # record lives under the bundle root that destroy removes).
                ops.write_ledger(failed)
                log(
                    f"ERROR: couldn't revoke {describe(failed)}. Nothing else was "
                    "destroyed; fix the cause and run destroy again, which retries "
                    "only these."
                )
                return 1
            ops.write_ledger([])
        else:
            log("No recorded grants to revoke")
        # The bundle is destroyed only through a config that passed the slot
        # guards; without one, the apps are deleted by their slot names.
        config_ok = False
        try:
            _configure(
                s,
                github_vars,
                runtime_vars(host, endpoint_id, sps),
                None,
                slot_host=host,
                require_host=False,
            )
            config_ok = True
        except Exception as e:  # noqa: BLE001 — destroy carries on without the config
            log(
                f"WARNING: no usable bundle config ({type(e).__name__}: {e}); skipping "
                "bundle destroy and deleting the slot's apps by name"
            )
        if config_ok:
            cmd = ["databricks", "bundle", "destroy", "-t", s.slot, "--auto-approve"]
            log(f"$ (cd {APPS_DIR}) {' '.join(cmd)}")
            if subprocess.run(cmd, cwd=APPS_DIR).returncode != 0:
                log("WARNING: bundle destroy failed; deleting the slot's apps directly")
        deleting = []
        for name in s.apps.values():
            app = ops.find_app(name)
            if app is not None and start_app_delete(w, name, app):
                deleting.append(name)
        ops.delete_branch()
        state = APPS_DIR / ".databricks" / "bundle" / s.slot
        if state.is_dir():
            shutil.rmtree(state)
        left = wait_apps_gone(ops, deleting)
    print_status(ops)
    if left:
        log(
            f"ERROR: {', '.join(left)} still listed after the {APP_GONE_WAIT_S}s "
            "wait; run destroy again once the delete finishes"
        )
        return 1
    return 0


def _app_compute_state(app) -> str:
    cs = getattr(getattr(app, "compute_status", None), "state", None)
    return str(getattr(cs, "value", cs) or "")


def start_app_delete(w, name: str, app) -> bool:
    """Start deleting one slot app; False if it turned out to be gone already.

    bundle destroy deletes the apps asynchronously: each stays listed with
    compute DELETING for a minute or two, and the API refuses a second delete
    with a 400 ("not terminal with state DELETING"). An app in that state is
    left to finish, not deleted again.
    """
    from databricks.sdk.errors import BadRequest, NotFound

    if _app_compute_state(app) == "DELETING":
        log(f"App {name} is already being deleted")
        return True
    log(f"Deleting app {name}")
    try:
        w.apps.delete(name=name)
    except NotFound:
        return False
    except BadRequest as e:
        if "DELETING" not in str(e):
            raise
        log(f"  {name} is already being deleted")
    return True


def wait_apps_gone(
    ops: SlotOps, names: list[str], timeout_s: float | None = None
) -> list[str]:
    """The apps among names still listed after timeout_s; [] once all are gone."""
    timeout_s = APP_GONE_WAIT_S if timeout_s is None else timeout_s
    deadline = time.monotonic() + timeout_s
    left = list(names)
    while left:
        left = [n for n in left if ops.find_app(n) is not None]
        if not left:
            break
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return left
        # Never past the deadline: the last poll lands on it, not up to 10 s after.
        time.sleep(min(10.0, remaining))
    if names:
        log(f"Apps gone: {', '.join(names)}")
    return []


DISPATCH = {
    "deploy": do_deploy,
    "destroy": do_destroy,
    "status": do_status,
    "validate": do_validate,
    "stop": do_stop,
    "regrant": do_regrant,
}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("action", choices=ACTIONS)
    ap.add_argument("slot")
    ap.add_argument("--only", help=f"the one bundle a slot deploys: {SLOT_BUNDLE}")
    ap.add_argument(
        "--fault",
        choices=FAULTS,
        help="the agent's preview fault, for this deploy only",
    )
    args = ap.parse_args(argv)
    for k in CREDENTIAL_ENV:
        os.environ.pop(k, None)
    try:
        slot = check_slot(args.slot, os.environ.get("FACTORY_PREVIEW_SLOT", ""))
        check_only(args.only)
        if args.fault is not None and args.action not in ("deploy", "validate"):
            raise Refused("--fault applies to deploy (and validate) only")
        s = plan_slot(slot)
        log(f"{args.action} {s.slot}: {s.reviewer_app} + {s.agent_app} on {s.branch}")
        return DISPATCH[args.action](s, args)
    except Refused as e:
        print(f"factory_preview: refused: {e}", file=sys.stderr, flush=True)
        return 2


if __name__ == "__main__":
    sys.exit(main())
