"""gold_extraction_fidelity must stay an OBSERVABILITY dataset, never a routing input.

Run from the repo root:
    python3 -m unittest scripts.tests.test_extraction_fidelity_sql

Why these particular invariants. The dataset scores extracted codes against
synthetic_document_manifest, which only exists for generated corpora. A real
document has no manifest row. If that signal ever reached review_reasons or
is_automated, routing would depend on a column real documents cannot carry, and
the demo would auto-verify production traffic for the wrong reason. The medallion
path (silver_validate_codes, gold_extraction_labels) must therefore never read
this table, and it lives in the analytics pipeline where the other
manifest-scored dataset (gold_fact_agent_proposal) already lives.

The get()-vs-element_at() assertion pins a bug that reached a live warehouse:
element_at(array, 1) raises INVALID_ARRAY_INDEX on an empty array, and "this
planted code has no confusable counterpart" is the COMMON case, so the whole
materialization failed. get() is 0-based and returns NULL out of bounds, which
is the sentinel both codes_rewritten and codes_dropped branch on.
"""

from __future__ import annotations

import re
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
FIDELITY_SQL = REPO_ROOT / "pipelines" / "gold" / "gold_extraction_fidelity.sql"
ANALYTICS_YML = (
    REPO_ROOT / "bundles" / "pipelines" / "resources" / "analytics_pipeline.yml"
)
DOCUMENTS_YML = (
    REPO_ROOT / "bundles" / "pipelines" / "resources" / "documents_pipeline.yml"
)
VALIDATE_SQL = REPO_ROOT / "pipelines" / "silver" / "silver_validate_codes.sql"
LABELS_SQL = REPO_ROOT / "pipelines" / "gold" / "gold_extraction_labels.sql"


def strip_sql_comments(sql: str) -> str:
    """Drop `-- ...` comment text so assertions read CODE, not prose.

    The header of gold_extraction_fidelity.sql explains at length why it uses
    get() instead of element_at(), which means it necessarily contains the
    string "element_at(" — and a naive substring check on the raw file fails on
    its own documentation.
    """
    return "\n".join(line.split("--", 1)[0] for line in sql.splitlines())


class TestFidelityIsObservabilityOnly(unittest.TestCase):
    def setUp(self) -> None:
        self.raw = FIDELITY_SQL.read_text()
        self.sql = strip_sql_comments(self.raw)

    def test_medallion_path_does_not_read_fidelity(self) -> None:
        """Routing must not depend on a manifest-only signal."""
        for path in (VALIDATE_SQL, LABELS_SQL):
            self.assertNotIn(
                "gold_extraction_fidelity",
                path.read_text(),
                f"{path.name} reads gold_extraction_fidelity. That dataset is "
                "scored against synthetic ground truth and is empty for real "
                "documents — routing on it would misroute production traffic.",
            )

    def test_registered_in_the_analytics_pipeline_only(self) -> None:
        """It needs ${manifest_table}, which only the analytics pipeline defines."""
        self.assertIn(
            "gold_extraction_fidelity.sql",
            ANALYTICS_YML.read_text(),
            "gold_extraction_fidelity.sql is not in the analytics pipeline's "
            "libraries — it will never materialize.",
        )
        self.assertNotIn(
            "gold_extraction_fidelity.sql",
            DOCUMENTS_YML.read_text(),
            "gold_extraction_fidelity.sql must not be in the documents pipeline: "
            "${manifest_table} is undefined there, and the medallion path must "
            "stay free of synthetic ground truth.",
        )

    def test_every_substituted_config_key_is_declared(self) -> None:
        """An undeclared ${key} fails the pipeline at analysis, not at runtime."""
        used = set(re.findall(r"\$\{([a-z_]+)\}", self.sql))
        declared = ANALYTICS_YML.read_text()
        for key in sorted(used):
            self.assertIn(
                f"{key}:",
                declared,
                f"gold_extraction_fidelity.sql substitutes ${{{key}}} but the "
                "analytics pipeline does not declare it.",
            )

    def test_uses_get_not_element_at(self) -> None:
        """element_at throws on the empty array this query hits constantly."""
        self.assertNotIn(
            "element_at(",
            self.sql,
            "element_at(array, 1) raises INVALID_ARRAY_INDEX when a planted code "
            "has no confusable counterpart — the common case. Use get(array, 0), "
            "which returns NULL out of bounds.",
        )
        self.assertIn("get(", self.sql)

    def test_confusable_fold_is_symmetric(self) -> None:
        """Both sides of the comparison must fold, or nothing ever matches."""
        folds = re.findall(r"translate\([^,]+,\s*'([A-Z]+)',\s*'([0-9]+)'\)", self.sql)
        self.assertTrue(folds, "no confusable-fold translate() found")
        for letters, digits in folds:
            self.assertEqual(
                len(letters),
                len(digits),
                f"translate('{letters}', '{digits}') has mismatched lengths — "
                "Spark silently drops the unpaired trailing characters.",
            )
        self.assertEqual(
            len(set(folds)),
            1,
            f"the fold must be identical on both sides of the comparison, got {set(folds)}",
        )

    def test_status_values_match_the_constraint(self) -> None:
        """The CASE arms and the EXPECT list must not drift apart."""
        expect = re.search(r"fidelity_status IN \(([^)]*)\)", self.sql, re.DOTALL)
        self.assertIsNotNone(expect, "known_fidelity_status constraint not found")
        allowed = set(re.findall(r"'([a-z_]+)'", expect.group(1)))
        emitted = set(
            re.findall(r"THEN '([a-z_]+)'", self.sql)
            + re.findall(r"ELSE '([a-z_]+)'\s*\n\s*END\s+AS fidelity_status", self.sql)
        )
        self.assertTrue(
            emitted <= allowed,
            f"fidelity_status emits {sorted(emitted - allowed)} which the "
            f"known_fidelity_status constraint does not allow ({sorted(allowed)}).",
        )


if __name__ == "__main__":
    unittest.main()
