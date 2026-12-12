"""silver_uncaptured_codes must not repeat the mistakes its neighbours already made.

Run from the repo root:
    python3 -m unittest scripts.tests.test_uncaptured_codes_sql

Three of these pin bugs that this repo has actually shipped or nearly shipped, and
one pins a measured number:

* LEFT JOIN to silver_validate_codes. 28 of 2,197 documents have NO row there,
  because they captured zero classified codes — and those are precisely the worst
  documents (one auto-verified having stored nothing while three codes were
  printed on it). An INNER JOIN silently drops the population the dataset exists
  to surface, and the query still runs and still looks right.

* Dotted ICD-10 only. silver_validate_codes' header records a ZIP code and a
  5-digit payer id (60054) being read as CPT codes. In free page text there is no
  field name to gate on at all, so bare-digit shapes must not be scanned here.

* No backslash escapes in the regex. Spark and DuckDB (the execution-test
  harness) read them differently, so the whole pipeline uses [.] instead of an
  escaped dot.

* Not a routing input. Precision is 87.4% — reference-context codes on payer
  policy tables are the known false positive — so review_reasons must not grow an
  entry from this dataset without that being a deliberate, separate decision.
"""

from __future__ import annotations

import re
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
UNCAPTURED_SQL = REPO_ROOT / "pipelines" / "silver" / "silver_uncaptured_codes.sql"
LABELS_SQL = REPO_ROOT / "pipelines" / "gold" / "gold_extraction_labels.sql"
DOCUMENTS_YML = (
    REPO_ROOT / "bundles" / "pipelines" / "resources" / "documents_pipeline.yml"
)


def strip_sql_comments(sql: str) -> str:
    """Drop `-- ...` text so assertions read CODE, not the header's prose."""
    return "\n".join(line.split("--", 1)[0] for line in sql.splitlines())


class TestUncapturedCodes(unittest.TestCase):
    def setUp(self) -> None:
        self.raw = UNCAPTURED_SQL.read_text()
        self.sql = strip_sql_comments(self.raw)

    def test_registered_in_the_documents_pipeline(self) -> None:
        self.assertIn(
            "silver_uncaptured_codes.sql",
            DOCUMENTS_YML.read_text(),
            "silver_uncaptured_codes.sql is not in the documents pipeline's "
            "libraries — it will never materialize.",
        )

    def test_captured_codes_are_left_joined(self) -> None:
        """An inner join drops the documents that captured nothing at all."""
        self.assertRegex(
            self.sql,
            r"LEFT JOIN\s+captured",
            "the join to captured codes must be a LEFT JOIN: 28 documents have no "
            "silver_validate_codes row because they captured zero codes, and they "
            "are the worst cases this dataset exists to surface.",
        )

    def test_only_dotted_icd10_is_scanned(self) -> None:
        """Bare-digit shapes are unsafe in free text — ZIPs and payer ids share them."""
        patterns = re.findall(r"regexp_extract_all\([^,]+,\s*'([^']+)'", self.sql)
        self.assertTrue(patterns, "no regexp_extract_all pattern found")
        for pat in patterns:
            self.assertIn(
                "[.]",
                pat,
                f"pattern {pat!r} does not require a dot. Only the dotted, "
                "self-identifying ICD-10 shape is safe to scan from page text "
                "where there is no field name to gate on.",
            )
            self.assertNotRegex(
                pat,
                r"^\^?\[0-9\]",
                f"pattern {pat!r} starts with a digit class — a 5-digit ZIP or "
                "payer id would be read as a clinical code.",
            )

    def test_regex_uses_no_backslash_escapes(self) -> None:
        """Spark and DuckDB disagree on them; the pipeline uses [.] throughout."""
        patterns = re.findall(r"regexp_extract_all\([^,]+,\s*'([^']+)'", self.sql)
        for pat in patterns:
            self.assertNotIn(
                "\\",
                pat,
                f"pattern {pat!r} contains a backslash escape. Use a character "
                "class instead so the DuckDB execution tests agree with Spark.",
            )

    def test_terminology_is_joined_not_assumed(self) -> None:
        """Shape alone is not a code; it has to be in ref_icd10_cm."""
        self.assertIn(
            "ref_icd10_cm",
            self.sql,
            "candidates must be validated against ref_icd10_cm, or any "
            "code-shaped token on the page counts as a dropped diagnosis.",
        )

    def test_it_is_not_a_routing_input(self) -> None:
        """87.4% precision is not good enough to hold documents on, yet."""
        self.assertNotIn(
            "silver_uncaptured_codes",
            LABELS_SQL.read_text(),
            "gold_extraction_labels reads silver_uncaptured_codes. That would "
            "route documents on a signal measured at 87.4% precision — a "
            "deliberate decision to take separately, with the number in hand.",
        )

    def test_every_substituted_config_key_is_declared(self) -> None:
        used = set(re.findall(r"\$\{([a-z_]+)\}", self.sql))
        declared = DOCUMENTS_YML.read_text()
        for key in sorted(used):
            self.assertIn(
                f"{key}:",
                declared,
                f"silver_uncaptured_codes.sql substitutes ${{{key}}} but the "
                "documents pipeline does not declare it.",
            )


if __name__ == "__main__":
    unittest.main()
