"""vs_bind: adopt the payer-policy Vector Search objects before their deploy.

bundles/vector_search declares the existing
payer-policy endpoint and index so that they can be deleted through that
bundle's state. Declaring them isn't adoption: with nothing in state, `bundle
deploy` would try to CREATE both. This step binds each declared key to its
live object first (`bundle deployment bind`), then requires the plan to be
unchanged, so the deploy that follows creates, updates and deletes nothing.

deploy_all runs it in bind_phase, before its first bundle deploy, not in the
bundle's own turn, so a refusal leaves no bundle deployed. Its name
stays in the bundle's `pre`, where it only hands back that answer.

The bind set comes from tracked config only: BundleSpec.bound_keys(target) in
scripts/bundle_registry.py, never a workflow input or an env var. Each check
below runs BEFORE any bind, and a failure binds nothing and fails the deploy:
  - the declared keys must be exactly the target's bind set (set equality, not
    empty), and each a type this step knows;
  - every declared field must be one this step compares with the live object,
    and every ${...} one it can resolve;
  - every bound key's live object must exist. Some live and some missing fails,
    and so does a key in state whose object is missing;
  - each live object must match its declaration, field by field;
  - a key already in state must hold the id this step would bind (the object's
    name); the same id is left as it is, a different one fails.
After the binds, `bundle plan` must show every bound key as `skip`. Anything
else, or a plan it can't read, fails before the deploy.

The one case that binds nothing and doesn't fail: every bound key's
object is missing and none is in state. That's a workspace that never had them,
such as a fresh public deploy, so there's nothing to adopt. It prints one line
naming the target and the keys, and returns False, which makes deploy_all skip
the bundle, so nothing is created.

On success it prints "vs_bind: <target>: bound N of N ...", the line CD's
acceptance reads on dev, staging and prod.
"""

from __future__ import annotations

import json
import re
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

STEP = "vs_bind"
ENDPOINTS = "vector_search_endpoints"
INDEXES = "vector_search_indexes"
# Bind order: an index lives on its endpoint.
TYPE_ORDER = (ENDPOINTS, INDEXES)

# Keys `bundle summary` adds to a resource. They aren't part of its spec.
SUMMARY_KEYS = frozenset({"id", "url", "modified_status"})
# The declared fields vs_bind compares with the live object (the API's `get`
# JSON). A declared field outside these fails: vs_bind can't vouch for it.
FIELDS = {
    ENDPOINTS: frozenset({"name", "endpoint_type", "budget_policy_id"}),
    INDEXES: frozenset(
        {
            "name",
            "endpoint_name",
            "primary_key",
            "index_type",
            "index_subtype",
            "delta_sync_index_spec",
        }
    ),
}
DELTA_SYNC_FIELDS = frozenset(
    {
        "source_table",
        "pipeline_type",
        "columns_to_sync",
        "embedding_source_columns",
        "embedding_writeback_table",
    }
)
EMBEDDING_SOURCE_FIELDS = frozenset({"name", "embedding_model_endpoint_name"})

# The one interpolation the summary may leave unresolved here: the index's
# endpoint_name names the declared endpoint.
_NAME_REF = re.compile(r"^\$\{resources\.([a-z_]+)\.([A-Za-z0-9_]+)\.name\}$")


class VsBindError(Exception):
    """vs_bind refused: nothing more is bound and the deploy stops."""


@dataclass
class Declared:
    """One resource the bundle declares on this target, from `bundle summary`."""

    key: str  # the plan key, resources.<type>.<resource key>
    rtype: str
    resource_key: str  # what `bundle deployment bind` takes
    spec: dict[str, Any]  # declared fields, references resolved
    state_id: str  # the id in this target's state; "" when there's none

    @property
    def object_name(self) -> str:
        return self.spec["name"]


def plan_key(rtype: str, resource_key: str) -> str:
    return f"resources.{rtype}.{resource_key}"


def declared_resources(summary: dict) -> dict[str, Declared]:
    """Every resource the summary declares, keyed by plan key."""
    out: dict[str, Declared] = {}
    resources = summary.get("resources") or {}
    if not isinstance(resources, dict):
        raise VsBindError("the bundle summary's resources aren't an object")
    for rtype, entries in resources.items():
        if not isinstance(entries, dict):
            raise VsBindError(f"the bundle summary's {rtype} aren't an object")
        for resource_key, spec in entries.items():
            spec = spec if isinstance(spec, dict) else {}
            state_id = spec.get("id") or ""
            fields = {k: v for k, v in spec.items() if k not in SUMMARY_KEYS}
            key = plan_key(rtype, resource_key)
            out[key] = Declared(key, rtype, resource_key, fields, str(state_id))
    return out


def _resolve(value: Any, names: dict[tuple[str, str], str], where: str) -> Any:
    if isinstance(value, dict):
        return {k: _resolve(v, names, f"{where}.{k}") for k, v in value.items()}
    if isinstance(value, list):
        return [_resolve(v, names, f"{where}[{i}]") for i, v in enumerate(value)]
    if isinstance(value, str) and "${" in value:
        ref = _NAME_REF.match(value)
        if ref and (ref.group(1), ref.group(2)) in names:
            return names[(ref.group(1), ref.group(2))]
        raise VsBindError(f"{where} is {value!r}, which vs_bind can't resolve")
    return value


def _check_fields(d: Declared) -> None:
    unknown = sorted(set(d.spec) - FIELDS[d.rtype])
    if unknown:
        raise VsBindError(
            f"{d.key} declares {', '.join(unknown)}, which vs_bind doesn't "
            "compare with the live object"
        )
    name = d.spec.get("name")
    if not isinstance(name, str) or not name:
        raise VsBindError(f"{d.key} declares no name")
    sync = d.spec.get("delta_sync_index_spec")
    if sync is None:
        return
    if not isinstance(sync, dict):
        raise VsBindError(f"{d.key}.delta_sync_index_spec isn't an object")
    unknown = sorted(set(sync) - DELTA_SYNC_FIELDS)
    if unknown:
        raise VsBindError(
            f"{d.key}.delta_sync_index_spec declares {', '.join(unknown)}, which "
            "vs_bind doesn't compare with the live object"
        )
    for i, column in enumerate(sync.get("embedding_source_columns") or []):
        where = f"{d.key}.delta_sync_index_spec.embedding_source_columns[{i}]"
        if not isinstance(column, dict):
            raise VsBindError(f"{where} isn't an object")
        extra = sorted(set(column) - EMBEDDING_SOURCE_FIELDS)
        if extra:
            raise VsBindError(
                f"{where} declares {', '.join(extra)}, which vs_bind doesn't "
                "compare with the live object"
            )


def _diff(declared: Any, live: Any, path: str) -> list[str]:
    """How `live` differs from `declared`, on the declared fields only.

    A live object carries more than its spec (ids, status, timestamps), so only
    declared keys count. Lists compare as multisets: the API may reorder them,
    and the plan after the bind is the order-sensitive check.
    """
    if isinstance(declared, dict):
        if not isinstance(live, dict):
            return [f"{path}: declared {declared!r}, live {live!r}"]
        out: list[str] = []
        for k, v in declared.items():
            out += _diff(v, live.get(k), f"{path}.{k}")
        return out
    if isinstance(declared, list):
        if isinstance(live, list) and len(live) == len(declared):
            remaining = list(live)
            for item in declared:
                hit = next(
                    (i for i, x in enumerate(remaining) if not _diff(item, x, "")), None
                )
                if hit is None:
                    break
                del remaining[hit]
            else:
                return []
        return [f"{path}: declared {declared!r}, live {live!r}"]
    if declared != live:
        return [f"{path}: declared {declared!r}, live {live!r}"]
    return []


def mismatches(d: Declared, live: dict) -> list[str]:
    out: list[str] = []
    for field_name, value in d.spec.items():
        out += _diff(value, live.get(field_name), f"{d.key}.{field_name}")
    return out


def fetch_live(w, d: Declared) -> dict | None:
    """The live object as its API JSON, or None when it doesn't exist.

    Only a 404 means missing. Any other error (permissions, a timeout) fails:
    guessing "missing" there could skip a bundle whose objects are live.
    """
    from databricks.sdk.errors import NotFound

    try:
        if d.rtype == ENDPOINTS:
            obj = w.vector_search_endpoints.get_endpoint(d.object_name)
        else:
            obj = w.vector_search_indexes.get_index(d.object_name)
    except NotFound:
        return None
    except Exception as e:  # noqa: BLE001 — anything but a 404 fails closed
        raise VsBindError(f"couldn't read {d.key} ({d.object_name}): {e}") from e
    live = obj.as_dict() if hasattr(obj, "as_dict") else obj
    if not isinstance(live, dict):
        raise VsBindError(f"{d.key} ({d.object_name}) read back as {live!r}")
    return live


def plan_actions(stdout: str) -> dict[str, str]:
    """`bundle plan -o json`'s action per plan key. Fails on anything else."""
    text = (stdout or "").strip()
    start = text.find("{")
    if start < 0:
        raise VsBindError("`bundle plan -o json` printed no JSON")
    try:
        doc = json.loads(text[start:])
    except ValueError as e:
        raise VsBindError(f"`bundle plan -o json` isn't JSON ({e})") from e
    plan = doc.get("plan") if isinstance(doc, dict) else None
    if not isinstance(plan, dict):
        raise VsBindError("`bundle plan -o json` has no `plan` object")
    actions: dict[str, str] = {}
    for key, entry in plan.items():
        action = entry.get("action") if isinstance(entry, dict) else None
        if not isinstance(action, str) or not action:
            raise VsBindError(f"the plan entry for {key} has no action")
        actions[key] = action
    return actions


def vs_bind(
    *,
    target: str,
    bound: frozenset[str],
    summary: dict,
    w,
    bundle_dir: Path,
    dry_run: bool = False,
    run: Callable[..., subprocess.CompletedProcess] = subprocess.run,
    log: Callable[[str], None] = print,
) -> bool:
    """Bind the bound keys to their live objects. False skips the bundle."""
    try:
        ordered, live = _checked(target, bound, summary, w, log)
    except VsBindError as e:
        raise VsBindError(f"{e}. Nothing was bound") from None
    if live is None:
        return False
    return _bind_and_plan(target, ordered, bundle_dir, dry_run, run, log)


def _checked(
    target: str, bound: frozenset[str], summary: dict, w, log: Callable[[str], None]
) -> tuple[list[Declared], dict[str, dict] | None]:
    """Every check that runs before a bind. live is None for the skip."""
    decl = declared_resources(summary)
    keys = set(decl)
    if not bound:
        raise VsBindError(
            f"bundle_registry binds nothing on {target}, and the bundle declares "
            f"{', '.join(sorted(keys)) or 'nothing'}; a deploy would create them"
        )
    if keys != bound:
        parts = []
        if keys - bound:
            parts.append(f"declared but not bound: {', '.join(sorted(keys - bound))}")
        if bound - keys:
            parts.append(f"bound but not declared: {', '.join(sorted(bound - keys))}")
        raise VsBindError("; ".join(parts))
    for d in decl.values():
        if d.rtype not in FIELDS:
            raise VsBindError(f"{d.key}: vs_bind doesn't bind {d.rtype}")
    names = {(d.rtype, d.resource_key): d.spec.get("name") for d in decl.values()}
    for d in decl.values():
        d.spec = _resolve(d.spec, names, d.key)
        _check_fields(d)
    ordered = sorted(decl.values(), key=lambda d: (TYPE_ORDER.index(d.rtype), d.key))
    listed = ", ".join(d.key for d in ordered)

    live = {d.key: fetch_live(w, d) for d in ordered}
    missing = [d for d in ordered if live[d.key] is None]
    if len(missing) == len(ordered) and not any(d.state_id for d in ordered):
        log(
            f"  WARNING: {STEP}: {target}: skipping the bundle, nothing to adopt: "
            f"no live object and nothing in state for {listed}"
        )
        return ordered, None
    if missing:
        present = [d.key for d in ordered if live[d.key] is not None]
        raise VsBindError(
            "; ".join(
                f"{d.key} ({d.object_name}) "
                + ("is in state but " if d.state_id else "")
                + "doesn't exist"
                for d in missing
            )
            + (f", while {', '.join(present)} does" if present else "")
        )
    problems: list[str] = []
    for d in ordered:
        problems += mismatches(d, live[d.key])
        if d.state_id and d.state_id != d.object_name:
            problems.append(
                f"{d.key} is in state as {d.state_id!r}, not {d.object_name!r}"
            )
    if problems:
        raise VsBindError("; ".join(problems))
    return ordered, live


def _bind_and_plan(
    target: str,
    ordered: list[Declared],
    bundle_dir: Path,
    dry_run: bool,
    run: Callable[..., subprocess.CompletedProcess],
    log: Callable[[str], None],
) -> bool:
    """Bind what isn't in state yet, then require an unchanged plan."""
    listed = ", ".join(d.key for d in ordered)
    keys = {d.key for d in ordered}
    to_bind = [d for d in ordered if not d.state_id]
    done_keys: list[str] = []
    for d in to_bind:
        cmd = [
            "databricks",
            "bundle",
            "deployment",
            "bind",
            d.resource_key,
            d.object_name,
            "-t",
            target,
            "--auto-approve",
        ]
        log(f"$ (cd {bundle_dir}) {' '.join(cmd)}")
        if dry_run:
            continue
        done = run(cmd, cwd=bundle_dir)
        if done.returncode != 0:
            raise VsBindError(
                f"binding {d.key} exited {done.returncode} (bound before it, "
                f"and left in state: {', '.join(done_keys) or 'none'})"
            )
        done_keys.append(d.key)
    n = len(ordered)
    counts = f"{len(to_bind)} bound now, {n - len(to_bind)} already in state"
    if dry_run:
        log(f"{STEP}: {target}: would bind {n} of {n} ({counts}): {listed}")
        return True

    cmd = ["databricks", "bundle", "plan", "-t", target, "-o", "json"]
    log(f"$ (cd {bundle_dir}) {' '.join(cmd)}")
    done = run(cmd, cwd=bundle_dir, capture_output=True, text=True)
    if done.returncode != 0:
        raise VsBindError(
            f"after binding ({counts}), `bundle plan` exited {done.returncode}: "
            f"{(done.stderr or '').strip()[-500:]}"
        )
    try:
        actions = plan_actions(done.stdout)
    except VsBindError as e:
        raise VsBindError(f"after binding ({counts}): {e}") from None
    changed = [
        f"{key} would {actions[key]}"
        for key in sorted(actions)
        if actions[key] != "skip"
    ]
    absent = sorted(keys - set(actions))
    changed += [f"{key} isn't in the plan" for key in absent]
    if changed:
        raise VsBindError(
            f"after binding ({counts}) the plan isn't unchanged: " + "; ".join(changed)
        )
    log(
        f"{STEP}: {target}: bound {n} of {n} ({counts}), plan unchanged "
        f"({n} skip): {listed}"
    )
    return True


def run_step(spec, r, target: str, summary: dict) -> bool:
    """deploy_all's entry, from bind_phase (before any bundle deploys).

    A refusal raises VsBindError, prefixed "vs_bind FAILED (<target>)";
    bind_phase adds what was deployed (nothing) and exits.
    """
    try:
        return vs_bind(
            target=target,
            bound=spec.bound_keys(target),
            summary=summary,
            w=r.w,
            bundle_dir=r.bundle_dir,
            dry_run=r.dry_run,
            log=r.log,
        )
    except VsBindError as e:
        raise VsBindError(f"{STEP} FAILED ({target}): {e}") from None
