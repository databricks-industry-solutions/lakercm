"""The agent only reads the prompt registry (agent/graph.py).

CD's apps agent_prompt step (scripts/register_agent_prompt.py --ensure, as the
deployer) makes @champion exist before the agent rolls, so the agent's cold
start no longer registers a prompt or sets an alias. These pin, offline, on
every bootstrap branch:
  - @champion loads: served, no write;
  - only the legacy @production loads: served as it is, tagged "production",
    champion NOT aliased to it;
  - nothing loads (missing, or a read the agent SP can't make): inline v0;
  - neither write helper is left in graph.py, and nothing in it calls
    register_prompt or set_prompt_alias.

Run from the repo root:
  pytest agent_app/tests/test_prompt_bootstrap_read_only.py
"""

from __future__ import annotations

import re
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

_AGENT_APP_DIR = Path(__file__).resolve().parents[1]
if str(_AGENT_APP_DIR) not in sys.path:
    sys.path.insert(0, str(_AGENT_APP_DIR))


class _Denied(Exception):
    error_code = "PERMISSION_DENIED"


class BootstrapReadOnlyTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from agent import graph

        cls.graph = graph

    def setUp(self):
        self.graph._champion_cache = None
        self.addCleanup(setattr, self.graph, "_champion_cache", None)

    def _resolve(self, versions: dict, *, raises: Exception | None = None):
        """_resolve_champion on a cold pod, the registry holding `versions`
        (alias -> version); every write call is a mock that must stay unused."""
        loaded: list[str] = []

        def load_prompt(uri):
            alias = uri.rsplit("@", 1)[1]
            loaded.append(alias)
            if raises is not None:
                raise raises
            if alias not in versions:
                # UC's missing prompt/alias: load_prompt returns None, and
                # graph's `.template` raises.
                return None
            return SimpleNamespace(
                template=f"prompt v{versions[alias]}", version=str(versions[alias])
            )

        with (
            mock.patch("mlflow.genai.load_prompt", side_effect=load_prompt),
            mock.patch("mlflow.genai.register_prompt") as register,
            mock.patch("mlflow.genai.set_prompt_alias") as set_alias,
            mock.patch("mlflow.MlflowClient") as client,
        ):
            got = self.graph._resolve_champion()
        register.assert_not_called()
        set_alias.assert_not_called()
        client.assert_not_called()
        return got, loaded

    def test_champion_is_served_with_no_write(self):
        got, loaded = self._resolve({"champion": 1, "production": 9})
        self.assertEqual((got.alias_used, got.version), ("champion", 1))
        self.assertEqual(loaded, ["champion"])

    def test_only_production_is_served_as_production_without_aliasing(self):
        got, loaded = self._resolve({"production": 4})
        self.assertEqual((got.alias_used, got.version), ("production", 4))
        self.assertEqual(got.template, "prompt v4")
        self.assertEqual(loaded, ["champion", "production"])

    def test_nothing_in_the_registry_is_inline_v0(self):
        got, _ = self._resolve({})
        self.assertEqual((got.alias_used, got.version), ("inline_fallback", 0))
        self.assertEqual(got.template, self.graph.DEFAULT_SYSTEM_PROMPT_TEMPLATE)

    def test_a_read_it_cant_make_is_inline_v0(self):
        # A slot's agent SP today (16/16 inline_fallback/0).
        got, loaded = self._resolve({}, raises=_Denied("PERMISSION_DENIED: no"))
        self.assertEqual((got.alias_used, got.version), ("inline_fallback", 0))
        self.assertEqual(loaded, ["champion", "production"])

    def test_with_the_legacy_alias_equal_to_champion_it_isnt_read_twice(self):
        with mock.patch.object(self.graph, "LEGACY_ALIAS", "champion"):
            got, loaded = self._resolve({})
        self.assertEqual(got.alias_used, "inline_fallback")
        self.assertEqual(loaded, ["champion"])

    def test_a_later_champion_replaces_the_cold_start_prompt(self):
        # Cold start on production; CD's step then sets champion; the next
        # refresh after the TTL serves it, still with no agent write.
        self._resolve({"production": 4})
        with mock.patch.object(self.graph, "_ttl_seconds", return_value=0.0):
            got, _ = self._resolve({"champion": 5, "production": 4})
        self.assertEqual((got.alias_used, got.version), ("champion", 5))


class NoWriteHelperLeftTest(unittest.TestCase):
    def test_both_helpers_are_gone_and_nothing_writes(self):
        from agent import graph

        for helper in ("_register_default_and_alias", "register_default_prompt"):
            with self.subTest(helper=helper):
                self.assertFalse(hasattr(graph, helper))
        src = (_AGENT_APP_DIR / "agent" / "graph.py").read_text()
        for call in (
            "register_prompt",
            "set_prompt_alias",
            "delete_prompt_alias",
            "create_prompt",
        ):
            with self.subTest(call=call):
                self.assertIsNone(re.search(rf"\b{call}\s*\(", src))


if __name__ == "__main__":
    unittest.main()
