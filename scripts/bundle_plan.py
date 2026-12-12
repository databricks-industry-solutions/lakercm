"""Read a direct-engine `bundle plan -o json` and guard what it does to experiments.

Before any deploy that can touch MLflow
experiments (the mlflow bundle in CD, the slot bundle bundles/slots/mlflow in
factory_preview), the deploy plans, this module checks the plan, and
`bundle deploy --plan <that file>` applies exactly what was checked. The plan
is made after the deploy's own pre-steps (SP-id sync, experiment parents), so
it carries the values the deploy would use.

The plan's shape, as the direct engine writes it (and as the CD
pre-check, scripts/cd_precheck.py, reads it): a JSON object whose "plan" maps
"resources.<type>.<key>[.<sub>]" to an entry with an "action". "skip" is an
unchanged resource. Anything else (blank output, an absent or null "plan", an
unknown action) is a format this guard doesn't know, and it fails on it
rather than guess. `read_plan` is the
one reader both guards are meant to share.

The experiment rules:
  - a legacy key: any action but skip fails, its sub-resources included;
  - any experiment delete, recreate or id change fails;
  - a create is allowed only for an inventoried new key whose name doesn't
    exist in the workspace yet, and, where the caller says so (a slot), only
    while that target has no state: otherwise it would re-create a lost
    experiment, which is a decision for a person, never for the deploy;
  - a key outside the inventory: any action but skip fails.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Callable

# Every action the direct engine's plan can name (bundle/deployplan). Anything
# else is a format this guard doesn't know.
KNOWN_ACTIONS = frozenset(
    {"skip", "create", "update", "update_id", "recreate", "delete", "resize"}
)
# Actions that change or end an experiment's identity.
IDENTITY_ACTIONS = frozenset({"delete", "recreate", "update_id", "resize"})
EXPERIMENTS = "resources.experiments."


class PlanFormatError(ValueError):
    """The plan isn't the shape this module knows."""


def read_plan(raw: str) -> dict[str, str]:
    """{resource key: action} from `bundle plan -o json`'s stdout.

    Fails closed: blank output, non-JSON, a top level that isn't an
    object, and a `plan` that is absent, null or not an object are all refused.
    An absent `plan` isn't read as an empty plan: nothing shows the pinned CLI
    writes an empty plan that way, and an unrelated JSON envelope looks the same.
    """
    if not (raw or "").strip():
        raise PlanFormatError("the plan output is empty")
    try:
        data = json.loads(raw)
    except json.JSONDecodeError as e:
        raise PlanFormatError(f"the plan isn't JSON: {e}") from None
    if not isinstance(data, dict):
        raise PlanFormatError("the plan isn't a JSON object")
    if "plan" not in data:
        raise PlanFormatError("the plan has no 'plan' key")
    entries = data["plan"]
    if not isinstance(entries, dict):
        raise PlanFormatError("the plan's 'plan' isn't an object")
    actions: dict[str, str] = {}
    for key, entry in entries.items():
        if not isinstance(key, str) or not key.startswith("resources."):
            raise PlanFormatError(f"unknown plan key {key!r}")
        action = entry.get("action") if isinstance(entry, dict) else None
        if action not in KNOWN_ACTIONS:
            raise PlanFormatError(f"{key}: unknown action {action!r}")
        actions[key] = action
    return actions


@dataclass(frozen=True)
class ExperimentInventory:
    """What a bundle target may do to experiments.

    new: key -> resolved experiment name, for the linked keys this bundle owns.
    legacy: keys that must never change (the frozen experiments).
    create_needs_no_state: a create is allowed only while the target has no
    state (the slot bundle).
    """

    new: dict[str, str]
    legacy: frozenset[str] = frozenset()
    create_needs_no_state: bool = False


def _split(key: str) -> tuple[str, str]:
    """('lakercm_traces_experiment', 'permissions') from a plan key."""
    rest = key[len(EXPERIMENTS) :]
    name, _, sub = rest.partition(".")
    return name, sub


def experiment_problems(
    actions: dict[str, str],
    inventory: ExperimentInventory,
    *,
    name_exists: Callable[[str], bool],
    state_present: bool,
) -> list[str]:
    """Every reason the plan mustn't be applied; empty when it may be.

    Every inventoried key (new and legacy) must be in the plan, with any
    action: an unchanged one shows as skip. A plan that doesn't name them is
    for something else, or a format this guard doesn't know.
    """
    problems: list[str] = []
    named = {_split(k)[0] for k in actions if k.startswith(EXPERIMENTS)}
    for key in sorted((set(inventory.new) | set(inventory.legacy)) - named):
        problems.append(f"{EXPERIMENTS}{key} isn't in the plan at all")
    for key, action in sorted(actions.items()):
        if not key.startswith(EXPERIMENTS) or action == "skip":
            continue
        name, sub = _split(key)
        where = f"{key}: {action}"
        if name in inventory.legacy:
            problems.append(f"{where} on a legacy experiment (frozen: no action)")
        elif name not in inventory.new:
            problems.append(f"{where} on an experiment outside the inventory")
        elif action in IDENTITY_ACTIONS:
            problems.append(f"{where} would lose or replace the experiment")
        elif action == "create" and not sub:
            if inventory.create_needs_no_state and state_present:
                problems.append(
                    f"{where} while the target has state: a lost experiment, "
                    "a person decides (never an automatic re-create)"
                )
            elif name_exists(inventory.new[name]):
                problems.append(
                    f"{where}, but {inventory.new[name]} already exists in the "
                    "workspace: lost state or an unmanaged copy, a person decides"
                )
    return problems


def unknown_field_warnings(stderr: str) -> list[str]:
    """`bundle validate`'s unknown-field diagnostics (an old CLI drops the field)."""
    return [
        line.strip() for line in stderr.splitlines() if "unknown field" in line.lower()
    ]


def trace_location(resource: dict) -> tuple[str, str, str] | None:
    """(catalog, schema, table_prefix) of a resolved experiment, None without one."""
    loc = (resource.get("trace_location") or {}).get("uc_trace_location") or {}
    if not loc:
        return None
    return (loc.get("catalog", ""), loc.get("schema", ""), loc.get("table_prefix", ""))
