"""The experiment plan guard (scripts/bundle_plan.py), offline.

The fixtures are plans in the direct engine's shape ("plan" ->
"resources.<type>.<key>[.<sub>]" -> {"action": ...}), built here: there is no
CLI on the PR runner, so the real plans come from a preview slot's deploy
log, and the guard fails on any shape it doesn't know rather than pass it.
Mutations covered: a legacy key deleted, given a
location, renamed through a shared variable; an explicit recreate; a legacy
create (lost state); an unknown format; a create where state exists.
"""

from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import bundle_plan as bp  # noqa: E402

LEGACY = frozenset(
    {
        "lakercm_agent_experiment",
        "lakercm_agent_traces_experiment",
        "lakercm_agent_eval_experiment",
    }
)
NEW = {
    "lakercm_traces_experiment": "/Shared/lakercm/traces_dev",
    "lakercm_eval_experiment": "/Shared/lakercm/eval_dev",
}
CD = bp.ExperimentInventory(new=NEW, legacy=LEGACY)
SLOT = bp.ExperimentInventory(
    new={"slot_traces_experiment": "/Shared/lakercm/slot-traces_pv3"},
    create_needs_no_state=True,
)


def plan(**actions) -> str:
    """A plan JSON with entries resources.experiments.<key> -> action."""
    entries = {}
    for key, action in actions.items():
        key = key.replace("__", ".")
        full = key if key.startswith("resources.") else f"resources.experiments.{key}"
        entries[full] = {"action": action}
    return json.dumps({"plan_version": 2, "cli_version": "1.17.0", "plan": entries})


def problems(raw, inventory=CD, *, exists=(), state=True, fill=True):
    """The guard's problems. `fill` adds a skip for each inventoried key the
    test's plan leaves out; the not-in-the-plan rule has its own test."""
    actions = bp.read_plan(raw)
    if fill:
        for key in [*inventory.new, *inventory.legacy]:
            actions.setdefault(f"{bp.EXPERIMENTS}{key}", "skip")
    return bp.experiment_problems(
        actions,
        inventory,
        name_exists=lambda name: name in exists,
        state_present=state,
    )


FIXTURES = Path(__file__).resolve().parent / "fixtures"


class LivePlanTests(unittest.TestCase):
    """The first real plans: a preview slot's bundle, CLI 1.30.0.

    Create on empty state, then skip with the same id. Copied as the CLI wrote
    them, with the workspace's values (catalog, warehouse, ids, owner) replaced
    and the skip's changes.tags.remote list cut to one tag.
    """

    KEY = "resources.experiments.slot_traces_experiment"

    def raw(self, name: str) -> str:
        return (FIXTURES / f"w19_plan_slot_{name}.json").read_text()

    def test_the_create_reads_as_one_create_and_passes_on_empty_state(self):
        self.assertEqual(bp.read_plan(self.raw("create")), {self.KEY: "create"})
        self.assertEqual(problems(self.raw("create"), SLOT, state=False), [])

    def test_the_skip_reads_as_one_skip_not_its_changes_actions(self):
        # changes.<field>.action is also "skip" here; it must never be read as
        # an entry of its own.
        self.assertEqual(bp.read_plan(self.raw("skip")), {self.KEY: "skip"})
        self.assertEqual(problems(self.raw("skip"), SLOT, state=True), [])

    def test_the_create_is_refused_with_state_or_over_an_existing_name(self):
        self.assertTrue(problems(self.raw("create"), SLOT, state=True))
        exists = {"/Shared/lakercm/slot-traces_pv3"}
        self.assertTrue(problems(self.raw("create"), SLOT, state=False, exists=exists))


class ReadPlanTests(unittest.TestCase):
    def test_actions_by_key(self):
        raw = plan(lakercm_traces_experiment="create", lakercm_agent_experiment="skip")
        self.assertEqual(
            bp.read_plan(raw),
            {
                "resources.experiments.lakercm_traces_experiment": "create",
                "resources.experiments.lakercm_agent_experiment": "skip",
            },
        )

    def test_blank_null_or_absent_plans_fail_closed(self):
        # None of these is an empty plan.
        cases = {
            "blank": "",
            "whitespace": "   ",
            "plan null": json.dumps({"plan": None}),
            "plan absent": json.dumps({"cli_version": "1.17.0"}),
            "an unrelated envelope": json.dumps({"results": [], "ok": True}),
        }
        for name, raw in cases.items():
            with self.subTest(name), self.assertRaises(bp.PlanFormatError):
                bp.read_plan(raw)
        self.assertEqual(bp.read_plan(json.dumps({"plan": {}})), {})

    def test_a_plan_that_names_none_of_the_inventory_fails(self):
        found = problems(json.dumps({"plan": {}}), fill=False)
        self.assertEqual(len(found), len(NEW) + len(LEGACY))
        self.assertTrue(all("in the plan at all" in p for p in found))
        raw = plan(slot_traces_experiment="skip")
        self.assertEqual(problems(raw, SLOT, fill=False), [])

    def test_unknown_formats_fail(self):
        cases = {
            "not JSON": "Plan: 1 to add",
            "a list": "[]",
            "plan not an object": json.dumps({"plan": []}),
            "a key outside resources": json.dumps(
                {"plan": {"x.y": {"action": "skip"}}}
            ),
            "an entry not an object": json.dumps(
                {"plan": {"resources.jobs.j": "create"}}
            ),
            "no action": json.dumps({"plan": {"resources.jobs.j": {}}}),
            "an unknown action": json.dumps(
                {"plan": {"resources.jobs.j": {"action": "migrate"}}}
            ),
        }
        for name, raw in cases.items():
            with self.subTest(name), self.assertRaises(bp.PlanFormatError):
                bp.read_plan(raw)


class ExperimentGuardTests(unittest.TestCase):
    def test_the_first_cd_deploy_creates_the_two_new_keys(self):
        raw = plan(
            lakercm_agent_experiment="skip",
            lakercm_agent_traces_experiment="skip",
            lakercm_agent_eval_experiment="skip",
            lakercm_traces_experiment="create",
            lakercm_traces_experiment__permissions="create",
            lakercm_eval_experiment="create",
        )
        self.assertEqual(problems(raw), [])

    def test_a_second_deploy_of_the_same_head_is_all_skip(self):
        raw = plan(**{k: "skip" for k in [*LEGACY, *NEW]})
        self.assertEqual(problems(raw, fill=False), [])

    def test_a_tag_or_permission_update_on_a_new_key_is_allowed(self):
        raw = plan(
            lakercm_traces_experiment="update",
            lakercm_traces_experiment__permissions="update",
        )
        self.assertEqual(problems(raw), [])

    def test_any_action_on_a_legacy_key_fails(self):
        # Deleted, given a location (recreate), renamed through a shared
        # variable (update or recreate), re-created after lost state, or its
        # permissions changed.
        for key in sorted(LEGACY):
            for action in ("delete", "recreate", "update", "update_id", "create"):
                with self.subTest(key=key, action=action):
                    found = problems(plan(**{key: action}))
                    self.assertEqual(len(found), 1)
                    self.assertIn("legacy", found[0])
            with self.subTest(key=key, sub="permissions"):
                self.assertTrue(problems(plan(**{f"{key}__permissions": "update"})))

    def test_a_new_key_is_never_deleted_recreated_or_given_a_new_id(self):
        for action in sorted(bp.IDENTITY_ACTIONS):
            with self.subTest(action=action):
                found = problems(plan(lakercm_traces_experiment=action))
                self.assertEqual(len(found), 1)
                self.assertIn("lose or replace", found[0])

    def test_a_create_whose_name_exists_fails(self):
        found = problems(
            plan(lakercm_traces_experiment="create"),
            exists={"/Shared/lakercm/traces_dev"},
        )
        self.assertEqual(len(found), 1)
        self.assertIn("already exists", found[0])

    def test_an_experiment_outside_the_inventory_fails(self):
        found = problems(plan(lakercm_w9_judge="create"))
        self.assertIn("outside the inventory", found[0])
        self.assertEqual(problems(plan(lakercm_w9_judge="skip")), [])

    def test_other_resource_types_are_not_this_guards(self):
        raw = plan(**{"resources.jobs.lakercm_bind_experiments": "delete"})
        self.assertEqual(problems(raw), [])

    def test_the_slot_creates_only_while_it_has_no_state(self):
        raw = plan(slot_traces_experiment="create")
        self.assertEqual(problems(raw, SLOT, state=False), [])
        found = problems(raw, SLOT, state=True)
        self.assertEqual(len(found), 1)
        self.assertIn("lost experiment", found[0])
        # No state, but the name is taken: an unmanaged copy, also a stop.
        found = problems(
            raw, SLOT, state=False, exists={"/Shared/lakercm/slot-traces_pv3"}
        )
        self.assertIn("already exists", found[0])
        self.assertEqual(problems(plan(slot_traces_experiment="skip"), SLOT), [])


class ValidateOutputTests(unittest.TestCase):
    def test_unknown_field_lines(self):
        stderr = (
            "Warning: unknown field: trace_location\n"
            "  at resources.experiments.slot_traces_experiment\n"
            "Validation OK!\n"
        )
        self.assertEqual(
            bp.unknown_field_warnings(stderr),
            ["Warning: unknown field: trace_location"],
        )
        self.assertEqual(bp.unknown_field_warnings("Validation OK!\n"), [])

    def test_trace_location(self):
        res = {
            "trace_location": {
                "uc_trace_location": {
                    "catalog": "c",
                    "schema": "s",
                    "table_prefix": "pv3_agent_traces",
                }
            }
        }
        self.assertEqual(bp.trace_location(res), ("c", "s", "pv3_agent_traces"))
        self.assertIsNone(bp.trace_location({"name": "x"}))


if __name__ == "__main__":
    unittest.main()
