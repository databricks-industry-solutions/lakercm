"""Unit tests for the corpus-integrity guard (scripts/verify_corpus_integrity.py).

Run from the repo root:
    python3 -m unittest scripts.tests.test_corpus_integrity
"""

from __future__ import annotations

import importlib.util
import sys
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "scripts"))
sys.path.insert(0, str(REPO_ROOT / "synthetic_data"))

import verify_corpus_integrity as V  # noqa: E402
from docgen import REAL_INSURER_PATTERN, lakehouse_document_path  # noqa: E402


class TestLakehouseDocumentPath(unittest.TestCase):
    def test_a_volume_path_gains_the_scheme_the_pipeline_records(self):
        self.assertEqual(
            lakehouse_document_path("/Volumes/cat/schema/documents_input/a.pdf"),
            "dbfs:/Volumes/cat/schema/documents_input/a.pdf",
        )

    def test_a_path_that_already_has_a_scheme_is_left_alone(self):
        for already in (
            "dbfs:/Volumes/cat/schema/documents_input/a.pdf",
            "s3://bucket/a.pdf",
        ):
            self.assertEqual(lakehouse_document_path(already), already)

    def test_a_relative_path_is_left_alone(self):
        self.assertEqual(lakehouse_document_path("a.pdf"), "a.pdf")


class TestManifestKey(unittest.TestCase):
    def test_the_recorded_key_is_used_when_present(self):
        self.assertEqual(
            V.manifest_key_expr({"doc_id", "file_path", "document_path"}),
            "m.document_path",
        )

    def test_an_older_manifest_has_its_key_rebuilt(self):
        # Without this fallback the guard fails on a missing column instead of
        # verifying a schema seeded before docgen recorded the key.
        self.assertEqual(
            V.manifest_key_expr({"doc_id", "file_path"}),
            "concat('dbfs:', m.file_path)",
        )


class TestSqlRegexEscaping(unittest.TestCase):
    def test_backslashes_are_doubled_for_the_spark_literal(self):
        # Spark eats one level of backslash inside a string literal, so a bare
        # \b would reach the regex engine as a backspace and match nothing —
        # a guard that silently always passes. (The sample word is deliberately
        # not a real insurer: the repo-wide hygiene test scans this file too.)
        self.assertEqual(V._sql_regex(r"\bexample\b"), r"\\bexample\\b")

    def test_single_quotes_are_escaped(self):
        # \', not '': inside a Databricks SQL literal '' ends the literal and
        # drops the quote. TestSqlRegexReadsBack reads the result back.
        self.assertEqual(V._sql_regex("it's"), "it\\'s")

    def test_the_real_insurer_pattern_survives_escaping(self):
        # Asserted against the pattern object rather than any brand spelled
        # here, so this file stays clean for the hygiene test.
        escaped = V._sql_regex(REAL_INSURER_PATTERN.pattern)
        self.assertEqual(escaped, REAL_INSURER_PATTERN.pattern.replace("\\", "\\\\"))
        self.assertNotIn(r"\b", escaped.replace(r"\\b", ""))


@unittest.skipUnless(
    importlib.util.find_spec("sqlglot") and importlib.util.find_spec("duckdb"),
    "sqlglot / duckdb not installed",
)
class TestSqlRegexReadsBack(unittest.TestCase):
    """The regex text the engine reads from the RLIKE literal is the pattern.

    The literal is parsed with sqlglot's databricks dialect and read back on
    DuckDB. test_seed_reference_data.TestSeedLiteralsReadBack, in this same
    suite, pins that parse to what the dev warehouse returned for the same
    literals. Whether RLIKE then matches is the warehouse's regex engine, which
    this does not test.
    """

    # Patterns the read-back must keep, backslashes included. None names an
    # insurer: the repo-wide hygiene test scans this file too.
    PATTERNS = [
        "it's",
        r"\bo'brien\b",
        r"a\'b",  # a regex-escaped quote: the backslash must survive too
        "''",
        r"ends in \\",  # a regex for a literal trailing backslash
    ]

    @staticmethod
    def _read_back(databricks_literal: str) -> str:
        import duckdb
        import sqlglot

        duck = sqlglot.transpile(
            f"SELECT {databricks_literal}", read="databricks", write="duckdb"
        )[0]
        return duckdb.connect().execute(duck).fetchone()[0]

    def _patterns(self):
        return [*self.PATTERNS, REAL_INSURER_PATTERN.pattern]

    def test_the_escaped_pattern_reads_back_unchanged(self):
        for pattern in self._patterns():
            with self.subTest(pattern=pattern):
                got = self._read_back(f"'{V._sql_regex(pattern)}'")
                self.assertEqual(got, pattern)

    def test_the_payer_query_hands_rlike_the_pattern(self):
        # The literal as real_payers_sql sends it, (?i) prefix and all.
        import sqlglot
        from sqlglot import exp

        for pattern in self._patterns():
            with self.subTest(pattern=pattern):
                tree = sqlglot.parse_one(
                    V.real_payers_sql("cat", "sch", pattern), read="databricks"
                )
                (rlike,) = list(tree.find_all(exp.RegexpLike))
                got = self._read_back(rlike.expression.sql(dialect="databricks"))
                self.assertEqual(got, "(?i)" + pattern)


class TestUnpopulatedSchema(unittest.TestCase):
    """A first deploy runs this before any document exists."""

    def test_every_table_the_checks_read_is_declared_required(self):
        key = "m.document_path"
        sql = " ".join(
            (
                V.untracked_documents_sql("cat", "sch", key),
                V.unknown_codes_sql("cat", "sch", key),
                V.real_payers_sql("cat", "sch", REAL_INSURER_PATTERN.pattern),
            )
        )
        for table in V.REQUIRED_TABLES:
            self.assertIn(table, sql, f"{table} is required but never read")
        for table in (
            "gold_extraction_labels",
            "gold_claim_codes",
            "synthetic_document_manifest",
        ):
            self.assertIn(table, V.REQUIRED_TABLES)

    def test_the_existence_probe_asks_information_schema(self):
        # Probing each table directly would RAISE on the missing one, which is
        # what made the guard fail a first deploy instead of skipping it.
        sql = V.existing_tables_sql("cat", "SCH")
        self.assertIn("cat.information_schema.tables", sql)
        self.assertIn("'sch'", sql, "the schema must be compared lower-cased")


class TestQueries(unittest.TestCase):
    def test_every_query_is_schema_qualified_and_parameterised(self):
        key = "m.document_path"
        for sql in (
            V.untracked_documents_sql("cat", "sch", key),
            V.unknown_codes_sql("cat", "sch", key),
            V.real_payers_sql("cat", "sch", REAL_INSURER_PATTERN.pattern),
        ):
            self.assertIn("cat.sch.", sql)
            self.assertNotIn("{", sql, "an unevaluated placeholder survived")

    def test_the_untracked_query_anti_joins_on_the_projected_key(self):
        # The key may be an expression, so it is projected in a CTE first; a
        # bare `WHERE m.document_path IS NULL` would name a column an older
        # manifest does not have.
        sql = V.untracked_documents_sql("cat", "sch", "concat('dbfs:', m.file_path)")
        self.assertIn("concat('dbfs:', m.file_path) AS document_path", sql)
        self.assertIn("WHERE t.document_path IS NULL", sql)

    def test_a_planted_code_quirk_is_excused(self):
        sql = V.unknown_codes_sql("cat", "sch", "m.document_path")
        self.assertIn("malformed_code|non_billable_code", sql)
        self.assertIn("q.document_path IS NULL", sql)

    def test_the_payer_check_is_case_insensitive(self):
        sql = V.real_payers_sql("cat", "sch", REAL_INSURER_PATTERN.pattern)
        self.assertIn("(?i)", sql)


class TestEhrClosure(unittest.TestCase):
    """`EHR closure: <n> unknown codes`. The
    SQL itself runs on DuckDB in test_ehr_pipeline_sql.py."""

    def _check(self, present, rows=()):
        from unittest import mock

        out = []
        with mock.patch.object(V, "fetch_rows", return_value=[list(r) for r in rows]) as fr, \
                mock.patch("builtins.print", side_effect=lambda *a, **k: out.append(" ".join(map(str, a)))):  # fmt: skip
            failure = V.check_ehr_closure(object(), "wh", "cat", "sch", set(present))
        return failure, out, fr

    def test_the_query_reads_every_table_it_requires_qualified(self):
        sql = V.ehr_unknown_codes_sql("cat", "sch")
        for table in V.EHR_CLOSURE_TABLES:
            self.assertIn(f"cat.sch.{table} ", sql)
        self.assertNotIn("{", sql)
        self.assertEqual(sql.count("LEFT ANTI JOIN"), 4)

    def test_absent_tables_mean_nothing_to_verify_and_no_query(self):
        failure, out, fr = self._check(present=V.EHR_CLOSURE_TABLES[1:])
        self.assertIsNone(failure)
        self.assertEqual(
            out, ["EHR closure: nothing to verify yet (gold_ehr_conditions missing)"]
        )
        fr.assert_not_called()

    def test_zero_prints_the_cd_line(self):
        rows = [("ICD-10-CM", 0), ("CPT/HCPCS", 0), ("LOINC", 0), ("RxNorm", 0)]
        failure, out, _fr = self._check(V.EHR_CLOSURE_TABLES, rows)
        self.assertIsNone(failure)
        self.assertEqual(out, ["EHR closure: 0 unknown codes"])

    def test_unknown_codes_are_a_breach_named_per_code_set(self):
        rows = [("ICD-10-CM", 1), ("CPT/HCPCS", "2"), ("LOINC", 0), ("RxNorm", None)]
        failure, out, _fr = self._check(V.EHR_CLOSURE_TABLES, rows)
        self.assertEqual(failure, "3 EHR row(s) outside the terminology")
        self.assertEqual(out[0], "EHR closure: 3 unknown codes")
        self.assertTrue(any("ICD-10-CM: 1 row(s)" in line for line in out))
        self.assertFalse(any("LOINC" in line for line in out))

    def test_the_verdict_keeps_an_ehr_breach_when_no_document_exists(self):
        import io
        from contextlib import redirect_stderr, redirect_stdout

        with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            self.assertEqual(
                V._verdict(["3 EHR row(s) outside the terminology"], True), 0
            )
            self.assertEqual(
                V._verdict(["3 EHR row(s) outside the terminology"], False), 1
            )
            self.assertEqual(V._verdict([], False), 0)
        src = (REPO_ROOT / "scripts" / "verify_corpus_integrity.py").read_text()
        main = src.split("def main()", 1)[1]
        self.assertLess(
            main.index("check_ehr_closure("),
            main.index("missing = [t for t in REQUIRED_TABLES"),
        )
        self.assertIn(
            "return _verdict(failures, args.warn_only)",
            main.split("Run the generator job", 1)[1][:200],
        )


if __name__ == "__main__":
    unittest.main()
