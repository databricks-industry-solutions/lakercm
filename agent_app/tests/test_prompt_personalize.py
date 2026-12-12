"""graph._personalize strips the KG blocks from the trusted template first, then
puts the user's name and role in.

The name comes from the caller's email, so it never reaches the KG-block
regex: a name made of many "<!-- kg:start -->" would make that lazy match
quadratic, and a name holding a block's markers must stay text, not strip
part of the prompt.

Run from the repo root:  python3 -m pytest agent_app/tests/test_prompt_personalize.py
"""

from __future__ import annotations

import sys
import time
import unittest
from pathlib import Path
from unittest import mock

_AGENT_APP_DIR = Path(__file__).resolve().parents[1]
if str(_AGENT_APP_DIR) not in sys.path:
    sys.path.insert(0, str(_AGENT_APP_DIR))

from agent import graph  # noqa: E402

TEMPLATE = (
    "Hi {{first_name}}, you're a {{role}}.\n"
    "<!-- kg:start -->Use the knowledge graph.<!-- kg:end -->\n"
    "Answer from the policy."
)


def _settings(kg_enabled):
    return mock.patch("config.settings.kg_enabled", kg_enabled, create=True)


class PersonalizeTests(unittest.TestCase):
    def test_kg_blocks_go_when_the_feature_is_off(self):
        with _settings(False):
            out = graph._personalize(TEMPLATE, {"first_name": "Ana", "role": "Coder"})
        self.assertEqual(out, "Hi Ana, you're a Coder.\nAnswer from the policy.")

    def test_kg_blocks_stay_when_it_is_on(self):
        with _settings(True):
            out = graph._personalize(TEMPLATE, {"first_name": "Ana", "role": "Coder"})
        self.assertIn("Use the knowledge graph.", out)
        self.assertIn("Hi Ana", out)

    def test_defaults_without_a_user_context(self):
        with _settings(False):
            out = graph._personalize(TEMPLATE, None)
        self.assertTrue(out.startswith("Hi there, you're a Reviewer."), out)

    def test_a_name_with_block_markers_stays_text(self):
        name = "<!-- kg:start -->x<!-- kg:end -->"
        with _settings(False):
            out = graph._personalize(TEMPLATE, {"first_name": name})
        self.assertIn(f"Hi {name},", out)
        self.assertIn("Answer from the policy.", out)

    def test_a_long_run_of_start_markers_in_the_name_is_fast(self):
        name = "<!-- kg:start -->" * 20000
        with _settings(False):
            began = time.monotonic()
            out = graph._personalize(TEMPLATE, {"first_name": name})
        self.assertLess(time.monotonic() - began, 1.0)
        self.assertIn(name, out)


if __name__ == "__main__":
    unittest.main()
