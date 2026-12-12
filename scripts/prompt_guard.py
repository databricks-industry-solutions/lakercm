#!/usr/bin/env python3
"""
Pre-merge prompt guard (static, no Databricks required).

Blocks the class of prompt regressions that don't need a live eval to catch:
an emptied/truncated prompt, or one missing the personalization placeholders
that `graph.py:_personalize` substitutes (`{{first_name}}`, `{{role}}`). A
missing placeholder silently ships a prompt that addresses every user as a raw
"{{role}}" — exactly the kind of thing a human reviewer skims past.

This is the offline half of the prompt-CI story. The *online* smoke eval
(running the 13-case smoke set through the agent and gating on the composite
CI) requires Databricks credentials + the eval dataset and runs as a
dev-environment job, not on every fork PR.

Exit non-zero on any violation so the CI check fails and blocks merge.

    python scripts/prompt_guard.py
"""

from __future__ import annotations

import sys
from pathlib import Path

# Placeholders graph.py substitutes at render time. Keep in sync with
# agent_app/agent/graph.py:_personalize.
REQUIRED_PLACEHOLDERS = ["{{first_name}}", "{{role}}"]
MIN_PROMPT_CHARS = 400

PROMPT_PATH = (
    Path(__file__).resolve().parent.parent / "agent_app" / "agent" / "system_prompt.md"
)


def check_prompt(path: Path) -> list[str]:
    """Return a list of violations (empty list = pass)."""
    problems: list[str] = []

    if not path.exists():
        return [f"system prompt not found at {path}"]

    text = path.read_text(encoding="utf-8")

    if len(text.strip()) < MIN_PROMPT_CHARS:
        problems.append(
            f"prompt is only {len(text.strip())} chars (min {MIN_PROMPT_CHARS}) — "
            f"looks emptied or truncated"
        )

    for placeholder in REQUIRED_PLACEHOLDERS:
        if placeholder not in text:
            problems.append(
                f"missing required placeholder {placeholder} — personalization "
                f"in graph.py._personalize would leave it literal or blank"
            )

    # After substituting the known placeholders, no other {{...}} should remain
    # (a typo'd variable name would never be filled in).
    rendered = text
    for placeholder in REQUIRED_PLACEHOLDERS:
        rendered = rendered.replace(placeholder, "X")
    if "{{" in rendered:
        idx = rendered.index("{{")
        snippet = rendered[idx : idx + 40].replace("\n", " ")
        problems.append(
            f"unrecognized template placeholder near: '{snippet}...' — "
            f"only {REQUIRED_PLACEHOLDERS} are substituted"
        )

    return problems


def main() -> int:
    problems = check_prompt(PROMPT_PATH)
    if problems:
        print("PROMPT GUARD FAILED:")
        for p in problems:
            print(f"  - {p}")
        return 1
    print(f"Prompt guard passed: {PROMPT_PATH.name} is well-formed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
