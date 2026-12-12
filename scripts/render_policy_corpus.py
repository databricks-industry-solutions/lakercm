"""Render the payer-policy corpus snapshot that the reviewer app ships.

scripts/payer_policy_content.POLICIES is the corpus's single source of truth.
The reviewer app can't import it at runtime: an app deploys only its own folder
(bundles/apps/resources/app.yml, source_code_path ../../../reviewer_app). So the
reviewer ships a generated copy, reviewer_app/policy_corpus/payer_policies.json,
and its policy materializer (reviewer_app/services/policy_corpus.py) seeds
public.policy_chunks from that copy at boot.

The copy is checked in on purpose. A change under scripts/ rolls neither app
(scripts/deploy_gating.py APP_SOURCES), but a change under reviewer_app/ rolls
the reviewer, so an edit to POLICIES reaches every target only once this file is
regenerated and committed with it. scripts/tests/test_policy_corpus_snapshot.py
fails CI when the two disagree, byte for byte.

Usage (from the repo root):
    python3 scripts/render_policy_corpus.py          # rewrite the snapshot
    python3 scripts/render_policy_corpus.py --check  # exit 1 if it is stale
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SNAPSHOT_PATH = REPO_ROOT / "reviewer_app" / "policy_corpus" / "payer_policies.json"

sys.path.insert(0, str(REPO_ROOT / "scripts"))

from payer_policy_content import POLICIES, REQUIRED_KEYS  # noqa: E402


def render() -> str:
    """The snapshot's exact text: every POLICIES entry, in order, every key."""
    for policy in POLICIES:
        missing = REQUIRED_KEYS - set(policy)
        if missing:
            raise ValueError(f"{policy.get('policy_id')}: missing {sorted(missing)}")
    doc = {
        "_generated_by": "scripts/render_policy_corpus.py",
        "_source": "scripts/payer_policy_content.py POLICIES",
        "_note": "Generated. Edit POLICIES, then rerun the script.",
        "policies": [{k: policy[k] for k in sorted(policy)} for policy in POLICIES],
    }
    return json.dumps(doc, indent=2, ensure_ascii=False) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--check",
        action="store_true",
        help="exit 1 when the committed snapshot differs from POLICIES",
    )
    args = parser.parse_args(argv)
    text = render()
    current = (
        SNAPSHOT_PATH.read_text(encoding="utf-8") if SNAPSHOT_PATH.exists() else ""
    )
    if args.check:
        if current != text:
            print(
                f"{SNAPSHOT_PATH.relative_to(REPO_ROOT)} is stale: "
                "run python3 scripts/render_policy_corpus.py",
                file=sys.stderr,
            )
            return 1
        print("policy corpus snapshot is current")
        return 0
    SNAPSHOT_PATH.parent.mkdir(parents=True, exist_ok=True)
    SNAPSHOT_PATH.write_text(text, encoding="utf-8")
    print(f"wrote {SNAPSHOT_PATH.relative_to(REPO_ROOT)} ({len(POLICIES)} policies)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
