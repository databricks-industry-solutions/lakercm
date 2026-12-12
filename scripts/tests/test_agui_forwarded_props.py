"""The in-document assistant scopes the agent to the open document, and the only
channel for that is AG-UI `forwardedProps.document_id`.

Run from the repo root:
    python3 -m unittest scripts.tests.test_agui_forwarded_props

Why a source-level test. AG-UI's `AbstractAgent.prepareRunAgentInput()` builds the
request body from the `runAgent(parameters)` ARGUMENT for `forwardedProps`, `tools`
and `context`, and from the INSTANCE only for `state` and `messages`. So
`agent.forwardedProps = {...}` type-checks, lints, builds, and streams a perfectly
healthy turn — while silently sending `forwardedProps: {}`. The agent then parks
None in its contextvar and every reviewer-action tool
(get_active_review_context, the correction and verdict proposals) answers "no
document is open" in a pane that plainly has one.

Nothing catches that: not eslint, not the vite build, not the browser console. It
was found by reading the outgoing request body by hand, against a deployed app,
after the feature had looked fine in review. The repo has no JS test harness, so
this pins the contract where a test can exist — the same idiom as
test_workflow_gates.py pinning workflow wiring.
"""

from __future__ import annotations

import re
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
CHAT_API = REPO_ROOT / "reviewer_app" / "frontend" / "src" / "api" / "chatApi.js"
AGENT_MAIN = REPO_ROOT / "agent_app" / "main.py"


class TestForwardedPropsReachTheAgent(unittest.TestCase):
    def setUp(self) -> None:
        self.source = CHAT_API.read_text()

    def test_forwarded_props_are_passed_to_run_agent(self) -> None:
        """Document scoping must travel as a runAgent() parameter."""
        calls = re.findall(r"runAgent\(\s*\{([^}]*)\}", self.source)
        self.assertTrue(calls, f"no runAgent({{...}}) call found in {CHAT_API.name}")
        self.assertTrue(
            any("forwardedProps" in call for call in calls),
            "no runAgent() call passes forwardedProps — the in-document assistant "
            "cannot scope the agent to the open document. Pass it as a runAgent "
            "parameter; assigning agent.forwardedProps is silently ignored.",
        )

    def test_forwarded_props_are_not_assigned_to_the_agent(self) -> None:
        """The assignment form is a no-op; fail loudly if it comes back."""
        self.assertNotRegex(
            self.source,
            r"\.forwardedProps\s*=",
            "assigning .forwardedProps on the agent is dropped by "
            "prepareRunAgentInput() — pass it to runAgent({ forwardedProps }) instead.",
        )

    def test_agent_reads_the_same_key(self) -> None:
        """The key the client sends is the key the agent parks in its contextvar."""
        self.assertIn(
            "document_id",
            self.source,
            "the client must send forwardedProps.document_id",
        )
        self.assertRegex(
            AGENT_MAIN.read_text(),
            r"""fp\.get\(\s*["']document_id["']""",
            "agent_app/main.py must read forwardedProps['document_id']; if that key "
            "moves, update the client in the same change.",
        )


if __name__ == "__main__":
    unittest.main()
