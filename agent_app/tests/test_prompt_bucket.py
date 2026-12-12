"""The champion/candidate traffic bucket (agent/graph.py `_bucket`).

CodeQL flagged the bucket's SHA-1 over (user_email, thread_id) as
py/weak-sensitive-data-hashing. The bucket is in-process only (compared with
CANDIDATE_TRAFFIC_PCT and dropped), so it moved to SHA-256 with the same
4-byte slice. These tests pin what that means:

- the value for a known input is SHA-256's, not SHA-1's, so a later change
  to the hash is deliberate;
- it stays deterministic and in 0-99;
- with the traffic at 0 (every target's setting) the bucket is never
  computed, which is why the switch moved no one between arms.

Run from the repo root:
  pytest agent_app/tests/test_prompt_bucket.py
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

_AGENT_APP_DIR = Path(__file__).resolve().parents[1]
if str(_AGENT_APP_DIR) not in sys.path:
    sys.path.insert(0, str(_AGENT_APP_DIR))

_REPO = _AGENT_APP_DIR.parent


class TestBucket(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from agent import graph

        cls.graph = graph

    def test_a_known_input_lands_in_its_sha256_bucket(self):
        # sha256(b"reviewer@example.com|thread-1")[:4] % 100 == 49 (SHA-1 gave 89).
        self.assertEqual(self.graph._bucket("reviewer@example.com", "thread-1"), 49)
        # Missing parts hash as empty strings: sha256(b"|")[:4] % 100 == 7.
        self.assertEqual(self.graph._bucket(None, None), 7)

    def test_it_is_deterministic_and_in_range(self):
        for email, thread in [
            ("a@example.com", "t1"),
            ("b@example.com", None),
            (None, "t2"),
        ]:
            first = self.graph._bucket(email, thread)
            self.assertEqual(first, self.graph._bucket(email, thread))
            self.assertGreaterEqual(first, 0)
            self.assertLess(first, 100)

    def test_no_sha1_is_left_in_the_bucket(self):
        import inspect

        source = inspect.getsource(self.graph._bucket)
        self.assertIn("hashlib.sha256(", source)
        self.assertNotIn("sha1", source)

    def test_with_the_traffic_at_zero_the_bucket_is_never_computed(self):
        champion = SimpleNamespace(name="champion")
        with (
            patch.object(self.graph, "CANDIDATE_TRAFFIC_PCT", 0),
            patch.object(self.graph, "_resolve_champion", return_value=champion),
            patch.object(self.graph, "_resolve_candidate") as candidate,
            patch.object(self.graph, "_bucket") as bucket,
        ):
            got = self.graph.resolve_prompt({"user_email": "a@example.com"}, "t1")
        self.assertIs(got, champion)
        candidate.assert_not_called()
        bucket.assert_not_called()


class TestEveryTargetPinsTheTrafficToZero(unittest.TestCase):
    """The reason the switch reassigned no one: no deployed app runs the split."""

    def test_the_agent_app_resource_sets_zero(self):
        import yaml

        doc = yaml.safe_load(
            (_REPO / "bundles/apps/resources/agent_app.yml").read_text()
        )
        envs = [
            env
            for app in doc["resources"]["apps"].values()
            for env in app.get("config", {}).get("env", [])
            if env.get("name") == "LAKERCM_CANDIDATE_TRAFFIC_PCT"
        ]
        self.assertTrue(
            envs, "LAKERCM_CANDIDATE_TRAFFIC_PCT is not set on the agent app"
        )
        self.assertEqual({str(env.get("value")) for env in envs}, {"0"})


if __name__ == "__main__":
    unittest.main()
