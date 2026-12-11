"""The reviewer's payer-policy snapshot is exactly scripts/payer_policy_content.

The reviewer app seeds public.policy_chunks from
reviewer_app/policy_corpus/payer_policies.json, a generated copy of POLICIES
(scripts/render_policy_corpus.py explains why a copy). If the copy drifts, the
agent cites policy text that the corpus no longer says, or misses a policy
entirely, with nothing failing. So CI pins it: the committed file is
byte-for-byte what the renderer emits now, and ids, labels and content match
POLICIES field by field.

The agent's retrieval gate hashes a backend's rows with its own copy of the
corpus hash (it can't import reviewer code). The last test checks the two copies
agree on the real corpus, so the gate's "same corpus" check means the same thing
the materializer's revision does.

Run from the repo root:
    python3 -m pytest scripts/tests/test_policy_corpus_snapshot.py
"""

from __future__ import annotations

import importlib.util
import json
import sys
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "scripts"))

import render_policy_corpus  # noqa: E402
from payer_policy_content import POLICIES  # noqa: E402

SNAPSHOT = REPO_ROOT / "reviewer_app" / "policy_corpus" / "payer_policies.json"


def _load_by_path(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module  # dataclasses look the module up
    spec.loader.exec_module(module)
    return module


class TestPolicyCorpusSnapshot(unittest.TestCase):
    def test_snapshot_is_byte_equal_to_the_renderer(self):
        self.assertEqual(
            SNAPSHOT.read_text(encoding="utf-8"),
            render_policy_corpus.render(),
            "reviewer_app/policy_corpus/payer_policies.json is stale: run "
            "python3 scripts/render_policy_corpus.py and commit the result",
        )

    def test_check_mode_passes_on_the_committed_file(self):
        self.assertEqual(render_policy_corpus.main(["--check"]), 0)

    def test_ids_labels_and_content_match_policies(self):
        shipped = json.loads(SNAPSHOT.read_text(encoding="utf-8"))["policies"]
        self.assertEqual(
            [p["policy_id"] for p in shipped], [p["policy_id"] for p in POLICIES]
        )
        for want, got in zip(POLICIES, shipped):
            with self.subTest(policy_id=want["policy_id"]):
                for key in want:
                    self.assertEqual(got[key], want[key], key)
                self.assertEqual(set(got), set(want))

    def test_materializer_reads_the_same_rows(self):
        mod = _load_by_path(
            "reviewer_policy_corpus",
            REPO_ROOT / "reviewer_app" / "services" / "policy_corpus.py",
        )
        rows = mod.load_corpus()
        self.assertEqual(len(rows), len(POLICIES))
        for want, got in zip(POLICIES, rows):
            for key in mod.STORED_FIELDS:
                self.assertEqual(got[key], want[key], key)

    def test_gate_and_materializer_hash_the_corpus_identically(self):
        reviewer = _load_by_path(
            "reviewer_policy_corpus",
            REPO_ROOT / "reviewer_app" / "services" / "policy_corpus.py",
        )
        gate = _load_by_path(
            "agent_policy_gate",
            REPO_ROOT / "agent_app" / "eval" / "policy_retrieval_gate.py",
        )
        rows = reviewer.load_corpus()
        self.assertEqual(reviewer.corpus_hash(rows), gate.corpus_hash(rows))
        # A one-character edit moves both.
        edited = [dict(r) for r in rows]
        edited[0]["content"] += "."
        self.assertNotEqual(reviewer.corpus_hash(rows), reviewer.corpus_hash(edited))
        self.assertEqual(reviewer.corpus_hash(edited), gate.corpus_hash(edited))


if __name__ == "__main__":
    unittest.main()
