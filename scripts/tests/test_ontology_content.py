"""Unit tests for the Genie ontology (Domains & Pages).

Run from the repo root:
  python3 -m unittest scripts.tests.test_ontology_content

Pure stdlib — genie_space_content / ontology_content / render_genie_space import
with no third-party deps, so no stubbing is needed. The key test asserts the
ontology folds into the space WITHOUT breaking the serialized-space v2
invariants (one text_instructions entry, all-hex ids) — i.e. it stays
deploy-safe.
"""

from __future__ import annotations

import os
import sys
import unittest

_SCRIPTS_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, _SCRIPTS_DIR)

import ontology_content  # noqa: E402
import render_genie_space  # noqa: E402
from genie_space_content import SPACE_CONTENT, build_serialized_space  # noqa: E402


def _space_table_short_names() -> set[str]:
    return {
        t["identifier"].split(".")[-1] for t in SPACE_CONTENT["data_sources"]["tables"]
    }


class OntologyContentTests(unittest.TestCase):
    def test_validate_passes_against_real_tables(self):
        errors = ontology_content.validate_ontology(_space_table_short_names())
        self.assertEqual(errors, [], f"unexpected ontology errors: {errors}")

    def test_validate_flags_unknown_table(self):
        bad = [
            {
                "key": "d",
                "name": "D",
                "description": "x",
                "tables": ["not_a_real_table"],
                "pages": [{"key": "p", "title": "P", "content": ["c"]}],
            }
        ]
        errors = ontology_content.validate_ontology({"review_metrics"}, bad)
        self.assertTrue(any("not_a_real_table" in e for e in errors))

    def test_ids_are_32_hex_and_unique(self):
        sidecar = ontology_content.build_ontology_sidecar("cat", "sch")
        ids = []
        for d in sidecar["domains"]:
            ids.append(d["id"])
            ids.extend(p["id"] for p in d["pages"])
        self.assertTrue(all(len(i) == 32 for i in ids))
        self.assertTrue(all(c in "0123456789abcdef" for i in ids for c in i))
        self.assertEqual(len(ids), len(set(ids)), "duplicate ontology ids")

    def test_sidecar_fqn_qualifies_tables(self):
        sidecar = ontology_content.build_ontology_sidecar("mycat", "mysch")
        d0 = sidecar["domains"][0]
        self.assertTrue(all(t.startswith("mycat.mysch.") for t in d0["tables"]))

    def test_instruction_lines_cover_every_domain_and_page(self):
        lines = "".join(ontology_content.render_ontology_instruction_lines())
        self.assertIn("[ONTOLOGY]", lines)
        for d in ontology_content.DOMAINS:
            self.assertIn(d["name"], lines)
            for p in d["pages"]:
                self.assertIn(p["title"], lines)

    def test_ontology_keeps_space_deploy_safe(self):
        # The crux: folding the ontology in must NOT break serialized-space v2.
        space = build_serialized_space("testcat", "testsch")
        # _validate_space sys.exit()s on any violation (one text_instructions
        # entry, 32-hex ids, sorted tables, ...). No exit == valid.
        render_genie_space._validate_space(space)
        instr = space["instructions"]["text_instructions"]
        self.assertEqual(len(instr), 1, "must remain a single instruction block")
        content = "".join(instr[0]["content"])
        self.assertIn("[ONTOLOGY]", content)
        # FQN rewrite reached the ontology's short table names' domain lines
        self.assertIn("Review Quality", content)


if __name__ == "__main__":
    unittest.main()
