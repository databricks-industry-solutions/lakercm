#!/usr/bin/env python3
"""CD's read-only pre-deploy check: engine, state and plan for every bundle.

.github/workflows/deploy.yml runs this on the target being deployed, after the
CLI is installed and before scripts/deploy.sh deploys the first bundle. For each
bundle that deploys to the target (scripts/bundle_registry.py), in deploy order:

1. `databricks bundle validate -o json -t <target>`: the resolved config, which
   gives the bundle's `engine:` (when it sets one) and workspace.state_path.
2. `databricks workspace list <state_path> -o json`: the state kind the target
   holds. terraform.tfstate is the terraform engine's, resources.json the direct
   engine's.
3. `databricks bundle plan -o json -t <target>`.
4. The state list again.

Before the first bundle, `databricks version` and `databricks bundle plan
--help` must both succeed, and the help must be plan's own: a CLI without
`bundle plan` fails the whole check, since it can't be planned.

A bundle FAILS when:
- the engine the CLI deploys it with (its `engine:`, else DATABRICKS_BUNDLE_ENGINE,
  else the CLI's default, direct) isn't the state kind present: the migration
  case. Both kinds at once, or state files of neither kind, fail too, because
  the check can't tell which state the CLI would use. Its plan isn't run then.
  A folder holding only deployment.json and/or metadata.json passes in two
  cases: (a) the bundle declares no resources, or (b) every resource
  it declares on the target is in its bind set, which a trusted fail-closed
  pre step binds before the deploy (bundle_registry bind_step/bound_keys,
  FAIL_CLOSED_BIND_STEPS). Under (b) the plan must show each bound
  key as a create, listed as "bound by <step> before deploy"; any other action
  on one, or one missing from the plan, fails.
- the state list changed between the two lists (a file added, removed or
  rewritten while only reads ran).
- its plan deletes or recreates a resource, or has an action this check
  doesn't know, or has no entry for a resource the config declares, or can't
  be read.
- a call fails or times out, or prints output in a shape this check doesn't
  read (blank or malformed state lists included).
Creates and updates are listed, not failed. Every bundle is checked, and the
script exits 1 at the end if any failed, before anything has been written.

The CLI is called only through _run_cli, which refuses everything but
`version`, `bundle validate`, `bundle plan` and `workspace list`
(scripts/tests/test_cd_precheck.py pins that). The local writes are the JSON
under --out, the step summary, and the two pre-config renders deploy_all runs
before it loads a bundle's config (genie_render, ontobricks_source).

    python3 scripts/cd_precheck.py --target dev --out "$RUNNER_TEMP/cd-precheck"

The out folder holds, per bundle, <key>.validate.json, <key>.state-before.json,
<key>.plan.json and <key>.state-after.json (each the CLI's own stdout), plus
<key>.log (the commands and their stderr) and summary.json (the table's rows).
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path

from bundle_registry import (
    BUNDLES,
    BY_KEY,
    REPO_ROOT,
    BundleSpec,
    MissingBundle,
    in_tree,
)

# The only CLI commands this check may run: a command's argv must start with
# one of these after "databricks". Nothing here deploys, destroys, binds,
# unbinds, runs, syncs or writes to the workspace.
ALLOWED_CALLS: tuple[tuple[str, ...], ...] = (
    ("version",),
    ("bundle", "validate"),
    ("bundle", "plan"),
    ("workspace", "list"),
)

# The remote state files under workspace.state_path, by engine.
STATE_FILES = {"terraform.tfstate": "terraform", "resources.json": "direct"}
ENGINES = ("direct", "terraform")
ENGINE_ENV = "DATABRICKS_BUNDLE_ENGINE"
# What the CLI deploys a bundle with when nothing sets an engine
# (bundles/apps/databricks.yml: "No `engine:` pin: this deploys on the CLI's
# default direct engine"). A target whose state is terraform then fails here:
# the CLI would migrate it.
DEFAULT_ENGINE = "direct"

# Plan actions (`bundle plan -o json`: plan.<resource key>.action). Unchanged
# resources are "skip". The listed ones are reported, not failed.
LISTED_ACTIONS = ("create", "update", "update_id", "resize")
SAFE_ACTIONS = frozenset({"skip", *LISTED_ACTIONS})
DESTRUCTIVE_ACTIONS = ("delete", "recreate")

# `workspace list` on a state path that was never deployed.
NOT_FOUND = re.compile(r"RESOURCE_DOES_NOT_EXIST|does(?: not|n't) exist", re.I)

# The pre steps deploy_all runs before it loads a bundle's config
# (deploy_all.deploy_bundle): local renders that `bundle validate` needs.
PRE_CONFIG = {
    "genie_render": ("scripts", "render_genie_space.py"),
    "ontobricks_source": ("scripts", "fetch_ontobricks_source.py"),
}

DEFAULT_TIMEOUT_S = 900.0


class RefusedCall(Exception):
    """A CLI command outside ALLOWED_CALLS."""


class CallFailed(Exception):
    """A command exited non-zero, timed out, or printed no readable JSON."""


def check_call(argv: list[str]) -> None:
    """Raise RefusedCall unless argv is one of the read-only ALLOWED_CALLS."""
    if not argv or argv[0] != "databricks":
        raise RefusedCall(f"not a databricks CLI call: {argv!r}")
    for allowed in ALLOWED_CALLS:
        if tuple(argv[1 : 1 + len(allowed)]) == allowed:
            return
    raise RefusedCall(
        f"refused {' '.join(argv)!r}: the pre-deploy check runs only "
        + ", ".join(" ".join(a) for a in ALLOWED_CALLS)
    )


@dataclass
class Call:
    argv: list[str]
    returncode: int
    stdout: str
    stderr: str


def _run_cli(argv: list[str], *, cwd: Path, timeout: float) -> Call:
    """Run one allowed CLI command. The only place this module calls the CLI."""
    check_call(argv)
    try:
        proc = subprocess.run(
            argv, cwd=cwd, capture_output=True, text=True, timeout=timeout
        )
    except subprocess.TimeoutExpired as e:
        raise CallFailed(f"`{' '.join(argv)}` timed out after {timeout:.0f} s") from e
    except OSError as e:
        raise CallFailed(f"`{' '.join(argv)}` could not start: {e}") from e
    return Call(argv, proc.returncode, proc.stdout, proc.stderr)


def _run_local(step: str, *, timeout: float) -> None:
    """Run one PRE_CONFIG render, as deploy_all does before load_config."""
    script = REPO_ROOT.joinpath(*PRE_CONFIG[step])
    try:
        subprocess.run(
            [sys.executable, str(script)], cwd=REPO_ROOT, check=True, timeout=timeout
        )
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired, OSError) as e:
        raise CallFailed(f"{step} ({script.name}) failed: {e}") from e


def parse_json(text: str):
    """The JSON value in a command's stdout, skipping any notice before it."""
    text = text.strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    starts = [i for i in (text.find("{"), text.find("[")) if i >= 0]
    if starts:
        try:
            return json.JSONDecoder().raw_decode(text[min(starts) :])[0]
        except json.JSONDecodeError:
            pass
    raise CallFailed("its output isn't JSON")


def cli_version(text: str) -> str:
    m = re.search(r"v?(\d+\.\d+\.\d+)", text)
    return m.group(1) if m else ""


def plan_supported(help_text: str) -> bool:
    """True when `bundle plan --help` is plan's own help, with -o/--output.

    The Usage line has to name `bundle plan`: help for anything else (another
    command's, or the bundle group's) doesn't count.
    """
    usage = re.search(r"^Usage:\s*\n\s*databricks bundle plan\b", help_text, re.M)
    return bool(usage) and "--output" in help_text


def config_engine(config: dict) -> str:
    return str(((config.get("bundle") or {}).get("engine")) or "").strip().lower()


def state_path(config: dict) -> tuple[str, bool]:
    """workspace.state_path, else the CLI's default <root_path>/state.

    The bool says whether it was the fallback.
    """
    workspace = config.get("workspace") or {}
    path = str(workspace.get("state_path") or "")
    if path:
        return path, False
    root = str(workspace.get("root_path") or "").rstrip("/")
    return (f"{root}/state", True) if root else ("", False)


def resource_count(config: dict) -> int:
    resources = config.get("resources") or {}
    return sum(len(v) for v in resources.values() if isinstance(v, dict))


def state_objects(listing) -> list[dict]:
    """`workspace list -o json` as a sorted list of objects.

    The CLI prints a JSON list of the folder's objects (`[]` when it's empty);
    the API's {"objects": [...]} envelope is read too. Anything else fails
    rather than reading as no state: an object without an `objects` list ({}
    included), and an entry that isn't an object with a non-empty string
    `path`. A folder that was never deployed is the CLI's not-found error
    (Checker._state), not empty output.
    """
    if isinstance(listing, dict):
        if not isinstance(listing.get("objects"), list):
            raise CallFailed("the state list is a JSON object with no `objects` list")
        listing = listing["objects"]
    if not isinstance(listing, list):
        raise CallFailed("the state list isn't a JSON list")
    for o in listing:
        path = o.get("path") if isinstance(o, dict) else None
        if not isinstance(path, str) or not path.strip():
            raise CallFailed(
                f"the state list has an entry that isn't an object with a path: "
                f"{json.dumps(o)[:120]}"
            )
    return sorted(listing, key=lambda o: o["path"])


def state_names(objects: list[dict]) -> list[str]:
    return [str(o.get("path", "")).rsplit("/", 1)[-1] for o in objects]


def resolve_engine(configured: str, env_engine: str) -> tuple[str, str, str | None]:
    """(engine, where it came from, problem or None)."""
    if configured and env_engine and configured != env_engine:
        return (
            configured,
            "bundle engine:",
            f"the bundle sets engine: {configured} but {ENGINE_ENV}={env_engine}",
        )
    if configured:
        engine, source = configured, "bundle engine:"
    elif env_engine:
        engine, source = env_engine, ENGINE_ENV
    else:
        engine, source = DEFAULT_ENGINE, "CLI default"
    if engine not in ENGINES:
        return engine, source, f"unknown engine {engine!r} (from {source})"
    return engine, source, None


def state_kind(names: list[str]) -> str:
    """none, direct, terraform, both, or unknown (files, but no engine state)."""
    kinds = {STATE_FILES[n] for n in names if n in STATE_FILES}
    if len(kinds) == 2:
        return "both"
    if kinds:
        return kinds.pop()
    return "unknown" if names else "none"


# What a deploy of a bundle that declares no resources leaves in its state
# folder (seen live on dev, staging and prod): the deployment record
# and its metadata, and no engine state, since there's nothing to track.
DEPLOYMENT_ONLY_FILES = frozenset({"deployment.json", "metadata.json"})

# The bind pre steps this check trusts to make case (b) safe:
# each binds its bundle's bound_keys(target) to existing objects before the
# deploy, and binds nothing and fails the deploy on a missing object or a spec
# mismatch. A step listed here lets a bundle with no engine state pass, so
# adding one goes through this file's own review.
FAIL_CLOSED_BIND_STEPS: tuple[str, ...] = ("vs_bind",)


def deployment_record_only(kind: str, names: list[str]) -> bool:
    """An "unknown" state folder holding nothing but deployment.json and/or
    metadata.json: a deploy happened, but no engine state was written."""
    return kind == "unknown" and bool(names) and set(names) <= DEPLOYMENT_ONLY_FILES


def empty_bundle_state(kind: str, names: list[str], resources: int) -> bool:
    """True for an "unknown" state folder that's a zero-resource bundle's: the
    config declares no resources and the folder holds nothing but
    deployment.json and/or metadata.json. Every other "unknown"
    stays a problem."""
    return resources == 0 and deployment_record_only(kind, names)


def declared_keys(config: dict) -> frozenset[str]:
    """The plan keys ("resources.<type>.<name>") of what the config declares."""
    resources = config.get("resources") or {}
    return frozenset(
        f"resources.{rtype}.{name}"
        for rtype, items in resources.items()
        if isinstance(items, dict)
        for name in items
    )


def bind_pass_problem(
    spec: BundleSpec, target: str, declared: frozenset[str]
) -> str | None:
    """Why case (b), declared resources with only the deployment record in
    state, can't pass under the bind rule; None when it can.

    It passes only when a bind step this check trusts (FAIL_CLOSED_BIND_STEPS)
    is one of the bundle's pre steps, so it runs before the deploy, and the
    target's bind set (tracked config: bundle_registry bound_keys) is exactly
    what the bundle declares. A declared resource it doesn't bind, a bound key
    the bundle doesn't declare, or an empty set keeps (b) a stop.
    """
    step = spec.bind_step
    if not step:
        return "the bundle has no bind step (bundle_registry bind_step)"
    if step not in FAIL_CLOSED_BIND_STEPS:
        return (
            f"its bind step {step} isn't one this check trusts "
            f"({', '.join(FAIL_CLOSED_BIND_STEPS)})"
        )
    if step not in spec.pre:
        return f"{step} isn't one of its pre steps, so nothing binds before the deploy"
    bound = spec.bound_keys(target)
    if not bound:
        return f"{step} binds nothing on {target}"
    parts = []
    unbound = sorted(declared - bound)
    if unbound:
        parts.append(f"declared but not bound by {step}: {', '.join(unbound)}")
    stale = sorted(bound - declared)
    if stale:
        parts.append(f"bound by {step} but not declared: {', '.join(stale)}")
    return "; ".join(parts) or None


def engine_problem(
    engine: str, kind: str, names: list[str], resources: int = -1
) -> str | None:
    if kind == "none" or kind == engine:
        return None
    if empty_bundle_state(kind, names, resources):
        return None
    if kind == "both":
        return (
            "the state holds both terraform.tfstate and resources.json, so which "
            "one the CLI reads can't be checked"
        )
    if kind == "unknown":
        return (
            "the state folder has neither terraform.tfstate nor resources.json "
            f"({', '.join(names)}), so its engine can't be checked"
        )
    return (
        f"the CLI deploys this bundle on the {engine} engine, but its state is "
        f"{kind}'s: the deploy would migrate the state"
    )


def plan_actions(doc) -> list[tuple[str, str]]:
    """(resource key, action) for each entry of `bundle plan -o json`.

    The one shape read (the one the plan guard reads on CLI 1.17.0 and
    1.30.0): a JSON object whose `plan` is an object of entries keyed by
    resource ("resources.<type>.<name>"), each an object with a non-empty string
    `action`. Keys are only required to start with "resources.", not to have
    exactly three parts, so an entry the engine keys under its parent (a
    resource's permissions or grants) is read and its action checked. A `plan`
    that's absent or null has no entries. That passes only for a bundle that
    declares nothing: Checker._plan fails every declared resource that has no
    entry, so a plan in another shape can't pass as empty.
    """
    if not isinstance(doc, dict):
        raise CallFailed("the plan isn't a JSON object")
    entries = doc.get("plan")
    if entries is None:
        return []
    if not isinstance(entries, dict):
        raise CallFailed("the plan's `plan` isn't an object of resources")
    out = []
    for key, entry in entries.items():
        if not key.startswith("resources."):
            raise CallFailed(
                f"plan entry {key} isn't keyed by resource "
                "(resources.<type>.<name>), so it isn't a plan this check reads"
            )
        action = entry.get("action") if isinstance(entry, dict) else None
        if not isinstance(action, str) or not action:
            raise CallFailed(f"plan entry {key} has no action")
        out.append((str(key), action.strip().lower()))
    return out


@dataclass
class BundleResult:
    key: str
    bundle_name: str
    engine_config: str = ""
    engine: str = ""
    engine_source: str = ""
    state_path: str = ""
    state_files: list[str] = field(default_factory=list)
    state_kind: str = ""
    state_unchanged: bool | None = None
    resources: int | None = None
    plan_run: bool = False
    plan_counts: dict[str, int] = field(default_factory=dict)
    plan_listed: list[list[str]] = field(default_factory=list)
    # Case (b) passed under the bind rule: the step and the keys it binds.
    bind_step: str = ""
    bound: list[str] = field(default_factory=list)
    problems: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    @property
    def passed(self) -> bool:
        return not self.problems


class Checker:
    def __init__(
        self,
        target: str,
        out: Path,
        *,
        run_cli=_run_cli,
        run_local=_run_local,
        environ=os.environ,
        timeout: float = DEFAULT_TIMEOUT_S,
    ):
        self.target = target
        self.out = out
        self.run_cli = run_cli
        self.run_local = run_local
        self.environ = environ
        self.timeout = timeout
        self.version = ""
        self.has_plan = False

    def _log(self, key: str, call: Call) -> None:
        with open(self.out / f"{key}.log", "a", encoding="utf-8") as f:
            f.write(f"$ {' '.join(call.argv)}\nexit {call.returncode}\n{call.stderr}\n")

    def _cli(self, key: str, argv: list[str], cwd: Path) -> Call:
        call = self.run_cli(argv, cwd=cwd, timeout=self.timeout)
        self._log(key, call)
        return call

    def _json(self, key: str, argv: list[str], cwd: Path, save_as: str):
        call = self._cli(key, argv, cwd)
        (self.out / f"{key}.{save_as}.json").write_text(call.stdout, encoding="utf-8")
        if call.returncode != 0:
            last = (call.stderr.strip().splitlines() or [""])[-1]
            raise CallFailed(f"`{' '.join(argv)}` exited {call.returncode}: {last}")
        try:
            return parse_json(call.stdout)
        except CallFailed as e:
            raise CallFailed(f"`{' '.join(argv)}`: {e}") from None

    def _state(self, key: str, spec: BundleSpec, path: str, save_as: str):
        argv = ["databricks", "workspace", "list", path, "-o", "json"]
        call = self._cli(key, argv, spec.dir)
        (self.out / f"{key}.{save_as}.json").write_text(call.stdout, encoding="utf-8")
        if call.returncode != 0:
            if NOT_FOUND.search(call.stderr + call.stdout):
                return []
            last = (call.stderr.strip().splitlines() or [""])[-1]
            raise CallFailed(f"`{' '.join(argv)}` exited {call.returncode}: {last}")
        if not call.stdout.strip():
            raise CallFailed(
                f"`{' '.join(argv)}` printed nothing: an empty state folder lists "
                "as `[]`, so this isn't read as no state"
            )
        try:
            return state_objects(parse_json(call.stdout))
        except CallFailed as e:
            raise CallFailed(f"`{' '.join(argv)}`: {e}") from None

    def preamble(self) -> None:
        call = self.run_cli(
            ["databricks", "version"], cwd=REPO_ROOT, timeout=self.timeout
        )
        self.version = cli_version(call.stdout)
        if call.returncode != 0 or not self.version:
            raise CallFailed(f"`databricks version` gave no version: {call.stdout!r}")
        argv = ["databricks", "bundle", "plan", "--help"]
        call = self.run_cli(argv, cwd=REPO_ROOT, timeout=self.timeout)
        if call.returncode != 0:
            last = (call.stderr.strip().splitlines() or [""])[-1]
            raise CallFailed(f"`{' '.join(argv)}` exited {call.returncode}: {last}")
        # No fallback: CD's CLIs, 1.17.0 and 1.30.0, both have `bundle plan`
        # (a CI job checks its Usage line on both real binaries),
        # and a check that can't plan can't vouch for no delete.
        if not plan_supported(call.stdout):
            raise CallFailed(
                f"`{' '.join(argv)}` didn't print plan's own help (Usage "
                "`databricks bundle plan`, with --output), and this check can't "
                "run without `bundle plan`"
            )
        self.has_plan = True

    def check(self, spec: BundleSpec) -> BundleResult:
        r = BundleResult(spec.key, spec.bundle_name)
        key, t = spec.key, self.target
        try:
            for step in spec.pre:
                if step in PRE_CONFIG:
                    self.run_local(step, timeout=self.timeout)
            config = self._json(
                key,
                ["databricks", "bundle", "validate", "-o", "json", "-t", t],
                spec.dir,
                "validate",
            )
            if not isinstance(config, dict):
                raise CallFailed("`bundle validate -o json` isn't a JSON object")
            r.resources = resource_count(config)
            r.engine_config = config_engine(config)
            env_engine = (self.environ.get(ENGINE_ENV) or "").strip().lower()
            r.engine, r.engine_source, problem = resolve_engine(
                r.engine_config, env_engine
            )
            if problem:
                r.problems.append(problem)
            r.state_path, fallback = state_path(config)
            if not r.state_path:
                raise CallFailed("`bundle validate` gave no workspace.state_path")
            if fallback:
                r.warnings.append(
                    "`bundle validate` gave no workspace.state_path: listed "
                    "<root_path>/state, the CLI's default"
                )
            before = self._state(key, spec, r.state_path, "state-before")
            r.state_files = state_names(before)
            r.state_kind = state_kind(r.state_files)
            problem = engine_problem(r.engine, r.state_kind, r.state_files, r.resources)
            if problem and deployment_record_only(r.state_kind, r.state_files):
                # (b): resources declared, no engine state. Only the bind rule
                # lets it pass.
                why = bind_pass_problem(spec, t, declared_keys(config))
                if why:
                    problem += f"; the bind pass doesn't apply: {why}"
                else:
                    problem = None
                    r.bind_step = spec.bind_step
                    r.bound = sorted(spec.bound_keys(t))
                    r.warnings.append(
                        f"no engine state yet: all {len(r.bound)} declared "
                        f"resources are bound by {r.bind_step} before the deploy"
                    )
            if problem:
                r.problems.append(problem)
            elif empty_bundle_state(r.state_kind, r.state_files, r.resources):
                r.warnings.append(
                    "the state holds only "
                    f"{', '.join(sorted(r.state_files))} and the bundle declares no "
                    "resources: no engine state to check"
                )
            if not r.problems:
                self._plan(spec, r, declared_keys(config))
            after = self._state(key, spec, r.state_path, "state-after")
            r.state_unchanged = after == before
            if not r.state_unchanged:
                r.problems.append(
                    "the state list changed during the check: "
                    f"{', '.join(r.state_files) or 'nothing'} before, "
                    f"{', '.join(state_names(after)) or 'nothing'} after (or a "
                    "file's size or modified time)"
                )
        except (CallFailed, RefusedCall) as e:
            r.problems.append(str(e))
        return r

    def _plan(
        self, spec: BundleSpec, r: BundleResult, declared: frozenset[str]
    ) -> None:
        doc = self._json(
            spec.key,
            ["databricks", "bundle", "plan", "-o", "json", "-t", self.target],
            spec.dir,
            "plan",
        )
        r.plan_run = True
        counts = {a: 0 for a in ("skip", *LISTED_ACTIONS, *DESTRUCTIVE_ACTIONS)}
        bound = set(r.bound)
        if bound:
            counts["bound"] = 0
        planned_bound = set()
        planned = set()
        for resource, action in plan_actions(doc):
            planned.add(resource)
            if resource in bound:
                # The plan runs before the bind, so with no state a bound key
                # plans as a create, which the bind step turns into a bind.
                planned_bound.add(resource)
                if action == "create":
                    counts["bound"] += 1
                    r.plan_listed.append(
                        [f"bound by {r.bind_step} before deploy:", resource]
                    )
                else:
                    r.problems.append(
                        f"the plan would {action} {resource}, which {r.bind_step} "
                        "binds: with no engine state only a create is expected"
                    )
                continue
            counts[action] = counts.get(action, 0) + 1
            if action in DESTRUCTIVE_ACTIONS:
                r.problems.append(f"the plan would {action} {resource}")
            elif action not in SAFE_ACTIONS:
                r.problems.append(
                    f"the plan has an action this check doesn't know: {action} "
                    f"{resource}"
                )
            if action != "skip":
                r.plan_listed.append([action, resource])
        for resource in sorted(bound - planned_bound):
            r.problems.append(
                f"{resource}, which {r.bind_step} binds, isn't in the plan, so "
                "the bind can't be checked"
            )
        # Every declared resource has an entry, "skip" when unchanged. One
        # missing means a plan this check can't read, not a safe one.
        for resource in sorted(declared - bound - planned):
            r.problems.append(
                f"{resource} is declared but isn't in the plan, so its action "
                "can't be checked"
            )
        r.plan_counts = counts

    def run(self, bundles: list[BundleSpec]) -> list[BundleResult]:
        self.out.mkdir(parents=True, exist_ok=True)
        self.preamble()
        print(
            f"Pre-deploy check of {len(bundles)} bundles on {self.target}, "
            f"Databricks CLI v{self.version}",
            flush=True,
        )
        results = []
        for spec in bundles:
            r = self.check(spec)
            print(
                f"  {spec.key}: {'pass' if r.passed else 'FAIL'} (deploys on "
                f"{r.engine or '?'}, state {r.state_kind or '?'}, plan "
                f"{_counts(r)})",
                flush=True,
            )
            results.append(r)
        return results


def bundles_for(target: str) -> list[BundleSpec]:
    return [b for b in BUNDLES if b.deploys_to(target)]


def _counts(r: BundleResult) -> str:
    if not r.plan_run:
        return "not run"
    c = r.plan_counts
    updates = c.get("update", 0) + c.get("update_id", 0) + c.get("resize", 0)
    bound = f", {c['bound']} bound by {r.bind_step}" if "bound" in c else ""
    return (
        f"{c.get('create', 0)} / {updates} / {c.get('delete', 0)} / "
        f"{c.get('recreate', 0)}, {c.get('skip', 0)} unchanged{bound}"
    )


def summary_markdown(target: str, version: str, results: list[BundleResult]) -> str:
    failed = [r for r in results if not r.passed]
    lines = [
        f"### Pre-deploy check: {target}, Databricks CLI v{version}",
        "",
        (
            f"**FAILED** for {len(failed)} of {len(results)} bundles: nothing was deployed."
            if failed
            else f"Passed for all {len(results)} bundles."
        ),
        "",
        "| Bundle | `engine:` | Deploys on | State files | Plan: create / update / delete / recreate | Result |",
        "|---|---|---|---|---|---|",
    ]
    for r in results:
        lines.append(
            f"| {r.key} | {r.engine_config or '(none)'} | "
            f"{r.engine or '?'} ({r.engine_source or '?'}) | "
            f"{', '.join(r.state_files) or '(none)'} | {_counts(r)} | "
            f"{'pass' if r.passed else 'FAIL'} |"
        )
    for r in results:
        notes = [f"FAIL: {p}" for p in r.problems] + [f"note: {w}" for w in r.warnings]
        notes += [f"{action} {resource}" for action, resource in r.plan_listed]
        if notes:
            lines += ["", f"**{r.key}**", ""] + [f"- {n}" for n in notes]
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None, *, checker_factory=Checker) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--target", required=True, help="the target CD deploys")
    ap.add_argument("--out", required=True, type=Path, help="folder for the JSON")
    ap.add_argument("--timeout", type=float, default=DEFAULT_TIMEOUT_S)
    args = ap.parse_args(argv)
    step_summary = os.environ.get("GITHUB_STEP_SUMMARY")
    # As deploy_all: an optional bundle this tree doesn't have is skipped, a
    # missing required one fails the check (bundle_registry.in_tree).
    try:
        keys, absent = in_tree(b.key for b in bundles_for(args.target))
    except MissingBundle as e:
        print(f"::error title=Pre-deploy check::{e}", flush=True)
        if step_summary:
            with open(step_summary, "a", encoding="utf-8") as f:
                f.write(f"### Pre-deploy check: {args.target}\n\n**FAILED**: {e}\n")
        return 1
    if absent:
        print(f"Not in this tree (optional): {', '.join(absent)}", flush=True)
    bundles = [BY_KEY[k] for k in keys]
    checker = checker_factory(args.target, args.out, timeout=args.timeout)
    try:
        results = checker.run(bundles)
    except (CallFailed, RefusedCall) as e:
        print(f"::error title=Pre-deploy check::{e}", flush=True)
        if step_summary:
            with open(step_summary, "a", encoding="utf-8") as f:
                f.write(f"### Pre-deploy check: {args.target}\n\n**FAILED**: {e}\n")
        return 1
    rows = [{**asdict(r), "passed": r.passed} for r in results]
    (args.out / "summary.json").write_text(
        json.dumps(
            {
                "target": args.target,
                "cli_version": checker.version,
                "default_engine": DEFAULT_ENGINE,
                "engine_env": checker.environ.get(ENGINE_ENV, ""),
                "plan_supported": checker.has_plan,
                "bundles": rows,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    text = summary_markdown(args.target, checker.version, results)
    print(text, flush=True)
    if step_summary:
        with open(step_summary, "a", encoding="utf-8") as f:
            f.write(text)
    for r in results:
        for p in r.problems:
            print(f"::error title=Pre-deploy check ({r.key})::{p}", flush=True)
        for w in r.warnings:
            print(f"::warning title=Pre-deploy check ({r.key})::{w}", flush=True)
    return 0 if all(r.passed for r in results) else 1


if __name__ == "__main__":
    sys.exit(main())
