"""Complexity-tiered routing must be enabled for dev and ONLY for dev.

This is a blast-radius test, and it exists because the obvious place to turn
routing on is the wrong one. `bundles/_shared/variables.yml` holds the defaults
for EVERY target. `bundles/ai_gateway` declares the three per-tier model services
under `targets.dev`, so they exist in dev and nowhere else. Raising the defaults
there would deploy prod's agent app with LLM_ROUTING_ENABLED=true and
LLM_ENDPOINT_* naming three UC model services prod does not have — the per-tier
graphs still compile at boot (compiling does not validate an endpoint), and then
every routed prod turn fails.

Nothing else catches that. `bundle validate` passes, the app deploys, the tests
pass, and the failure appears on the first prod chat turn. So it is pinned here,
where a one-line YAML edit trips it.

Pure YAML parsing — no workspace, no credentials. Run from the repo root:
  python3 -m pytest scripts/tests/test_routing_target_scope.py
"""

from __future__ import annotations

import os
import unittest

import yaml

_REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
_SHARED = os.path.join(_REPO, "bundles", "_shared")
_VARIABLES = os.path.join(_SHARED, "variables.yml")
_TARGETS = os.path.join(_SHARED, "targets.yml")
_MODEL_SERVICES = os.path.join(
    _REPO, "bundles", "ai_gateway", "resources", "model_services.yml"
)

_ENDPOINT_VARS = (
    "agent_llm_endpoint_low",
    "agent_llm_endpoint_med",
    "agent_llm_endpoint_high",
)
_FLAG = "agent_routing_enabled"


def _load(path: str) -> dict:
    with open(path) as fh:
        return yaml.safe_load(fh) or {}


def _target_vars(name: str) -> dict:
    targets = _load(_TARGETS).get("targets") or {}
    return (targets.get(name) or {}).get("variables") or {}


def _defaults() -> dict:
    return _load(_VARIABLES).get("variables") or {}


class RoutingTargetScopeTests(unittest.TestCase):
    def test_the_shared_defaults_keep_routing_off(self):
        """prod inherits these. They are the prod configuration."""
        defaults = _defaults()
        self.assertEqual(
            str(defaults[_FLAG]["default"]).lower(),
            "false",
            "enabling routing in the SHARED defaults enables it in prod, which "
            "has no per-tier model services (bundles/ai_gateway declares them "
            "for dev only)",
        )
        for var in _ENDPOINT_VARS:
            self.assertEqual(
                str(defaults[var]["default"]).lower(),
                "none",
                f"{var} must stay the 'none' sentinel in the shared defaults",
            )

    def test_prod_overrides_none_of_the_routing_variables(self):
        prod = _target_vars("prod")
        for var in (_FLAG,) + _ENDPOINT_VARS:
            self.assertNotIn(
                var,
                prod,
                f"prod must not set {var}: its tier services do not exist",
            )

    def test_dev_enables_routing_with_all_three_endpoints(self):
        """The flag alone is not enough, and is worse than nothing.

        With routing on but the endpoints unset, tier_to_endpoint_effort falls
        back to the blend for every tier and LOW silently collapses into MED — the
        model split the migration exists to deliver is gone, while the traces claim
        a tier was chosen. Enabling without the endpoints is a misconfiguration,
        not a partial rollout.
        """
        dev = _target_vars("dev")
        self.assertEqual(str(dev.get(_FLAG)).lower(), "true")
        for var in _ENDPOINT_VARS:
            self.assertIn(var, dev, f"dev sets the flag but not {var}")
            self.assertNotEqual(str(dev[var]).lower(), "none")

    def test_dev_endpoint_names_match_the_declared_services(self):
        """A typo here 404s at runtime on one tier only, which is the hardest
        version of this failure to notice."""
        dev_resources = (
            (_load(_MODEL_SERVICES).get("targets") or {}).get("dev") or {}
        ).get("resources") or {}
        services = dev_resources.get("model_services") or {}
        # The service's own id, not the DABs resource key: the resource key is
        # agent_llm_tier_low while the deployed object is lakercm-agent-llm-low,
        # and the endpoint variable has to name the latter.
        declared = {
            str(body["model_service_id"])
            for body in services.values()
            if isinstance(body, dict) and body.get("model_service_id")
        }
        self.assertTrue(declared, "no model service names found to compare against")

        dev = _target_vars("dev")
        for var in _ENDPOINT_VARS:
            leaf = str(dev[var]).rsplit(".", 1)[-1]
            self.assertIn(
                leaf,
                declared,
                f"{var} names {leaf!r}, which model_services.yml does not declare",
            )

    def test_no_tier_is_named_by_two_endpoint_variables(self):
        dev = _target_vars("dev")
        leaves = [str(dev[v]).rsplit(".", 1)[-1] for v in _ENDPOINT_VARS]
        self.assertEqual(
            len(set(leaves)), len(leaves), f"duplicate tier endpoint: {leaves}"
        )


if __name__ == "__main__":
    unittest.main()
