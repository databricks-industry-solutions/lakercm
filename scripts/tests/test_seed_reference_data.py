"""Unit tests for the code-set reference seed (scripts/seed_reference_data.py).

Covers the pure SQL builders + the curated reference universe. Deterministic,
no workspace calls. Run:

    python3 -m unittest scripts.tests.test_seed_reference_data
"""

from __future__ import annotations

import datetime
import decimal
import importlib.util
import re
import sys
import types
import unittest
from decimal import Decimal
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import ehr_reference_content  # noqa: E402
import seed_reference_data as seed  # noqa: E402

ICD10_RE = re.compile(r"^[A-Z][0-9][0-9A-Z]([.][0-9A-Z]{1,4})?$")
CPT_RE = re.compile(r"^[0-9]{5}$")
HCPCS_RE = re.compile(r"^[A-Z][0-9]{4}$")


class TestSqlEscaping(unittest.TestCase):
    def test_sql_str_wraps_and_escapes(self):
        self.assertEqual(seed.sql_str("plain"), "'plain'")
        # Databricks SQL reads 'o''brien' as 'o' 'brien', concatenated: obrien.
        self.assertEqual(seed.sql_str("o'brien"), "'o\\'brien'")
        self.assertEqual(seed.sql_str("a\\b"), "'a\\\\b'")
        # The backslash is doubled BEFORE the quote is escaped, so a quote after
        # a backslash and a trailing backslash both stay inside the literal.
        self.assertEqual(seed.sql_str("a\\'b"), "'a\\\\\\'b'")
        self.assertEqual(seed.sql_str("x\\"), "'x\\\\'")

    def test_the_probe_holds_every_case(self):
        probe = seed.SQL_STR_PROBE
        self.assertIn("'", probe)
        self.assertIn("\\", probe)
        self.assertIn("\\'", probe)
        self.assertTrue(probe.endswith("\\"), "no trailing backslash")
        self.assertEqual(
            seed.sql_str_probe_sql(), f"SELECT {seed.sql_str(probe)} AS probe"
        )

    def test_sql_bool(self):
        self.assertEqual(seed.sql_bool(True), "TRUE")
        self.assertEqual(seed.sql_bool(False), "FALSE")


class TestReferenceUniverse(unittest.TestCase):
    def test_icd10_rows_nonempty_unique_and_patterned(self):
        codes = [row[0] for row in seed.ICD10_ROWS]
        self.assertGreater(len(codes), 10)
        self.assertEqual(len(codes), len(set(codes)), "duplicate ICD-10 codes")
        for code in codes:
            self.assertRegex(code, ICD10_RE, f"{code} is not ICD-10-CM shaped")

    def test_icd10_has_a_non_billable_demo_code(self):
        # At least one non-billable parent code so the demo can show the flag.
        self.assertTrue(any(row[3] is False for row in seed.ICD10_ROWS))

    def test_cpt_hcpcs_rows_nonempty_unique_and_patterned(self):
        codes = [row[0] for row in seed.CPT_HCPCS_ROWS]
        self.assertGreater(len(codes), 10)
        self.assertEqual(len(codes), len(set(codes)), "duplicate CPT/HCPCS codes")
        for code, _desc, ctype, _cat in seed.CPT_HCPCS_ROWS:
            if ctype == "CPT":
                self.assertRegex(code, CPT_RE, f"{code} is not CPT shaped")
            else:
                self.assertEqual(ctype, "HCPCS")
                self.assertRegex(code, HCPCS_RE, f"{code} is not HCPCS shaped")


class TestMergeBuilders(unittest.TestCase):
    def test_icd10_merge_has_a_row_per_code(self):
        sql = seed.icd10_merge_sql("cat", "sch")
        self.assertIn("MERGE INTO cat.sch.ref_icd10_cm AS t", sql)
        self.assertEqual(sql.count("'ICD-10-CM'"), len(seed.ICD10_ROWS))

    def test_cpt_merge_has_a_row_per_code(self):
        sql = seed.cpt_hcpcs_merge_sql("cat", "sch")
        self.assertIn("MERGE INTO cat.sch.ref_cpt_hcpcs AS t", sql)
        self.assertEqual(sql.count("'CPT/HCPCS'"), len(seed.CPT_HCPCS_ROWS))

    def test_no_unescaped_apostrophes_break_values(self):
        # Once the backslash escapes are removed, an odd count of quotes would
        # mean an apostrophe ended a literal early. TestSeedLiteralsReadBack
        # checks the values themselves.
        for builder in (
            seed.icd10_merge_sql,
            seed.cpt_hcpcs_merge_sql,
            seed.carc_merge_sql,
            seed.payer_policy_merge_sql,
            seed.payer_policy_pending_changes_sql,
        ):
            sql = re.sub(r"\\.", "", builder("cat", "sch"))
            self.assertEqual(sql.count("'") % 2, 0, builder.__name__)


class TestCodeSetSeedIsAtomic(unittest.TestCase):
    """No deploy may leave a code-set table empty, even briefly (fifth review),
    or rewrite it when nothing changed (ninth review).

    CREATE OR REPLACE then INSERT is two commits with an empty table between
    them; a documents-pipeline refresh in that window marks every code invalid.
    INSERT OVERWRITE fixed that but rewrote every row on every deploy, forcing a
    full recompute of the materialized views that read these tables. A
    change-only MERGE is one commit and writes nothing for an unchanged set.
    """

    CASES = [
        (seed.ICD10_DDL, seed.icd10_merge_sql, seed.ICD10_COLUMNS, "ref_icd10_cm"),
        (
            seed.CPT_HCPCS_DDL,
            seed.cpt_hcpcs_merge_sql,
            seed.CPT_HCPCS_COLUMNS,
            "ref_cpt_hcpcs",
        ),
        (seed.CARC_DDL, seed.carc_merge_sql, seed.CARC_COLUMNS, "ref_carc"),
    ]

    def test_tables_are_created_once_and_never_replaced(self):
        for ddl, _merge, _columns, table in self.CASES:
            self.assertIn(
                f"CREATE TABLE IF NOT EXISTS {{catalog}}.{{schema}}.{table}", ddl
            )
            self.assertNotIn("CREATE OR REPLACE", ddl, table)

    def test_rows_are_reconciled_in_one_statement(self):
        for _ddl, merge, _columns, table in self.CASES:
            sql = merge("c", "s")
            self.assertTrue(sql.startswith(f"MERGE INTO c.s.{table} AS t\n"), table)
            self.assertIn("WHEN NOT MATCHED BY SOURCE THEN DELETE", sql)
            self.assertNotIn("OVERWRITE", sql)

    def test_change_detection_covers_every_column_of_the_table(self):
        for ddl, _merge, columns, table in self.CASES:
            ddl_columns = re.findall(
                r"^\s+(\w+) (?:STRING|BOOLEAN|INT)", ddl, re.MULTILINE
            )
            self.assertEqual(tuple(ddl_columns), columns, table)


@unittest.skipUnless(
    importlib.util.find_spec("sqlglot") and importlib.util.find_spec("duckdb"),
    "sqlglot / duckdb not installed",
)
class TestCodeSetMergeExecution(unittest.TestCase):
    """Run each code-set MERGE (transpiled to DuckDB) and count what it touches."""

    # (DDL, rows constant the builder reads, builder)
    CASES = [
        (seed.ICD10_DDL, "ICD10_ROWS", seed.icd10_merge_sql),
        (seed.CPT_HCPCS_DDL, "CPT_HCPCS_ROWS", seed.cpt_hcpcs_merge_sql),
        (seed.CARC_DDL, "CARC_RULES", seed.carc_merge_sql),
    ]

    @staticmethod
    def _merge(con, builder, rows_attr, rows) -> int:
        """Rows the MERGE touched when the seed holds `rows`."""
        import sqlglot
        from unittest import mock

        with mock.patch.object(seed, rows_attr, rows):
            sql = builder("c", "s").replace("c.s.", "")
        duck = sqlglot.transpile(sql, read="databricks", write="duckdb")[0]
        return con.execute(duck).fetchone()[0]

    def test_an_unchanged_reseed_touches_nothing_and_an_edit_touches_one_row(self):
        import duckdb

        for ddl, rows_attr, builder in self.CASES:
            with self.subTest(rows=rows_attr):
                con = duckdb.connect()
                create = re.sub(r"COMMENT '(?:[^']|'')*'", "", ddl)
                con.execute(create.replace("{catalog}.{schema}.", ""))
                rows = list(getattr(seed, rows_attr))
                self.assertEqual(self._merge(con, builder, rows_attr, rows), len(rows))
                self.assertEqual(
                    self._merge(con, builder, rows_attr, rows), 0, "rows rewritten"
                )
                edited = [(rows[0][0], rows[0][1] + " (revised)", *rows[0][2:])]
                edited += rows[1:]
                self.assertEqual(self._merge(con, builder, rows_attr, edited), 1)
                self.assertEqual(
                    self._merge(con, builder, rows_attr, edited[1:]), 1, "not deleted"
                )


class TestPayerPolicySeed(unittest.TestCase):
    """ref_payer_policy feeds a DELTA_SYNC index, which reads its change feed.

    Two properties matter on every deploy (fourth review): CDF is on even for a
    table that predates this code, and a re-seed of an unchanged corpus writes
    NOTHING, so the index does not re-embed every policy.
    """

    def test_cdf_is_enforced_separately_from_create_if_not_exists(self):
        self.assertIn("CREATE TABLE IF NOT EXISTS", seed.PAYER_POLICY_DDL)
        alter = seed.PAYER_POLICY_CDF_SQL.format(catalog="c", schema="s")
        self.assertEqual(
            alter,
            "ALTER TABLE c.s.ref_payer_policy "
            "SET TBLPROPERTIES ('delta.enableChangeDataFeed' = 'true')",
        )

    def test_change_detection_covers_every_non_key_column(self):
        ddl_columns = re.findall(
            r"^\s+(\w+) (?:STRING|DATE)", seed.PAYER_POLICY_DDL, re.MULTILINE
        )
        self.assertEqual(ddl_columns[0], "policy_id")
        self.assertEqual(tuple(ddl_columns[1:]), seed._POLICY_VALUE_COLUMNS)

    def test_the_index_syncs_only_seeded_columns(self):
        # The columns the DELTA_SYNC index syncs must be columns the seed
        # creates. A third list once nested inside them, the columns the
        # agent's Vector Search arm requested. That arm was removed, and the
        # agent now reads public.policy_chunks. This half goes with
        # create_vector_index.py when that file is retired. Read from source,
        # no imports.
        import ast

        repo = Path(__file__).resolve().parents[2]

        def list_constant(path: Path, name: str) -> list[str]:
            tree = ast.parse(path.read_text(encoding="utf-8"))
            for node in tree.body:
                if isinstance(node, ast.Assign) and any(
                    getattr(t, "id", "") == name for t in node.targets
                ):
                    return ast.literal_eval(node.value)
            raise AssertionError(f"{name} not found in {path}")

        synced = list_constant(
            repo / "scripts/create_vector_index.py", "COLUMNS_TO_SYNC"
        )
        seeded = re.findall(
            r"^\s+(\w+) (?:STRING|DATE)", seed.PAYER_POLICY_DDL, re.MULTILINE
        )
        self.assertLessEqual(set(synced), set(seeded), "synced but not seeded")

    def test_merge_shape(self):
        sql = seed.payer_policy_merge_sql("c", "s")
        self.assertTrue(sql.startswith("MERGE INTO c.s.ref_payer_policy AS t"))
        self.assertIn("WHEN NOT MATCHED BY SOURCE THEN DELETE", sql)
        self.assertNotIn("OVERWRITE", sql)
        ids = [pol["policy_id"] for pol in seed.POLICIES]
        self.assertEqual(len(ids), len(set(ids)), "duplicate policy_id breaks MERGE")
        for pid in ids:
            self.assertEqual(sql.count(f"('{pid}', "), 1, pid)


@unittest.skipUnless(
    importlib.util.find_spec("sqlglot") and importlib.util.find_spec("duckdb"),
    "sqlglot / duckdb not installed",
)
class TestPayerPolicyMergeExecution(unittest.TestCase):
    """Run the real MERGE (transpiled to DuckDB) and count what it touches."""

    def setUp(self):
        import duckdb

        self.con = duckdb.connect()
        self.con.execute(
            "CREATE TABLE ref_payer_policy (policy_id VARCHAR, payer VARCHAR, "
            "policy_type VARCHAR, title VARCHAR, content VARCHAR, "
            "citation_label VARCHAR, effective_date DATE, related_codes VARCHAR)"
        )

    def _merge(self, policies) -> int:
        import sqlglot
        from unittest import mock

        with mock.patch.object(seed, "POLICIES", policies):
            sql = seed.payer_policy_merge_sql("c", "s").replace("c.s.", "")
        duck = sqlglot.transpile(sql, read="databricks", write="duckdb")[0]
        return self.con.execute(duck).fetchone()[0]

    def _rows(self) -> int:
        return self.con.execute("SELECT count(*) FROM ref_payer_policy").fetchone()[0]

    def test_reseeding_an_unchanged_corpus_touches_nothing(self):
        corpus = list(seed.POLICIES)
        self.assertEqual(self._merge(corpus), len(corpus))
        self.assertEqual(self._merge(corpus), 0, "unchanged rows were rewritten")
        self.assertEqual(self._rows(), len(corpus))

    def test_edits_removals_and_additions_touch_only_those_rows(self):
        corpus = list(seed.POLICIES)
        self._merge(corpus)
        edited = [dict(corpus[0], content=corpus[0]["content"] + " Revised.")]
        edited += corpus[1:]
        self.assertEqual(self._merge(edited), 1)
        got = self.con.execute(
            "SELECT content FROM ref_payer_policy WHERE policy_id = ?",
            [corpus[0]["policy_id"]],
        ).fetchone()[0]
        self.assertTrue(got.endswith(" Revised."))
        self.assertEqual(self._merge(edited[:-1]), 1, "removed policy not deleted")
        self.assertEqual(self._rows(), len(corpus) - 1)
        self.assertEqual(self._merge(edited), 1)
        self.assertEqual(self._rows(), len(corpus))

    def _pending(self, policies) -> int:
        import sqlglot
        from unittest import mock

        with mock.patch.object(seed, "POLICIES", policies):
            sql = seed.payer_policy_pending_changes_sql("c", "s").replace("c.s.", "")
        duck = sqlglot.transpile(sql, read="databricks", write="duckdb")[0]
        return self.con.execute(duck).fetchone()[0]

    def test_the_pending_count_matches_what_the_merge_would_touch(self):
        # The seed skips a MERGE this counts as 0: an unchanged MERGE writes no
        # rows but still commits an empty version, and the payer-policy index
        # never syncs past those, so 7 days of them broke its sync on dev.
        corpus = list(seed.POLICIES)
        self.assertEqual(self._pending(corpus), len(corpus))
        self._merge(corpus)
        self.assertEqual(self._pending(corpus), 0)
        edited = [dict(corpus[0], title=corpus[0]["title"] + " (rev)")] + corpus[2:]
        self.assertEqual(self._pending(edited), 2, "one edit + one removal")


class TestPayerPolicySeedCommitsOnlyChanges(unittest.TestCase):
    """seed_payer_policy issues the ALTER and the MERGE only when they change
    something, so the index's source table gains no empty versions."""

    def _seed(self, *, cdf, pending):
        from unittest import mock

        statements = []

        def fetch(w, wh, sql, label):
            if sql.startswith("SHOW TBLPROPERTIES"):
                return [["delta.enableChangeDataFeed", cdf]]
            return [[pending]]

        with (
            mock.patch.object(
                seed, "execute", lambda w, wh, sql, label: statements.append(sql)
            ),
            mock.patch.object(seed, "fetch_rows", side_effect=fetch),
        ):
            seed.seed_payer_policy(None, "wh", "c", "s")
        return statements

    def test_an_unchanged_corpus_with_cdf_on_commits_nothing_new(self):
        statements = self._seed(cdf="true", pending=0)
        self.assertEqual(len(statements), 1)
        self.assertIn("CREATE TABLE IF NOT EXISTS", statements[0])

    def test_cdf_off_is_switched_on(self):
        statements = self._seed(cdf="false", pending=0)
        self.assertIn(
            seed.PAYER_POLICY_CDF_SQL.format(catalog="c", schema="s"), statements
        )

    def test_a_changed_corpus_is_merged(self):
        statements = self._seed(cdf="true", pending=3)
        self.assertTrue(statements[-1].startswith("MERGE INTO c.s.ref_payer_policy"))


class TestSqlStrProbeGatesTheSeed(unittest.TestCase):
    """seed_all checks sql_str on the warehouse before it sends anything else,
    and a mismatch stops it with no MERGE."""

    PROBE_SQL = seed.sql_str_probe_sql()

    def _seed(self, probe_rows):
        """seed_all against a fake warehouse: every statement in order."""
        from unittest import mock

        calls = []

        def fetch(w, wh, sql, label):
            calls.append(sql)
            if sql == self.PROBE_SQL:
                return probe_rows
            if sql.startswith("SHOW TBLPROPERTIES"):
                return [["delta.enableChangeDataFeed", "true"]]
            return [[5]]  # the payer-policy pending count

        with (
            mock.patch.object(
                seed, "execute", lambda w, wh, sql, label: calls.append(sql)
            ),
            mock.patch.object(seed, "fetch_rows", side_effect=fetch),
        ):
            try:
                seed.seed_all(None, "wh", "c", "s")
            except RuntimeError as e:
                return calls, e
        return calls, None

    def test_a_matching_probe_runs_first_then_the_seed(self):
        calls, error = self._seed([[seed.SQL_STR_PROBE]])
        self.assertIsNone(error)
        self.assertEqual(calls[0], self.PROBE_SQL)
        self.assertEqual(calls.count(self.PROBE_SQL), 1)
        merged = [c.split(" AS t")[0] for c in calls if c.startswith("MERGE INTO")]
        self.assertEqual(
            merged[:4],
            [
                "MERGE INTO c.s.ref_icd10_cm",
                "MERGE INTO c.s.ref_cpt_hcpcs",
                "MERGE INTO c.s.ref_carc",
                "MERGE INTO c.s.ref_payer_policy",
            ],
        )
        names = [e["name"] for e in seed.seed_tables()]
        self.assertEqual(merged, [f"MERGE INTO c.s.{n}" for n in names])

    def test_a_mismatch_raises_and_sends_nothing_else(self):
        # What an engine that left backslashes alone would return: the
        # literal's text between the quotes, as written.
        reply = seed.sql_str(seed.SQL_STR_PROBE)[1:-1]
        self.assertNotEqual(reply, seed.SQL_STR_PROBE)
        calls, error = self._seed([[reply]])
        self.assertIsInstance(error, RuntimeError)
        self.assertIn(repr(seed.SQL_STR_PROBE), str(error))
        self.assertIn(repr(reply), str(error))
        self.assertEqual(calls, [self.PROBE_SQL], "sent more than the probe")

    def test_an_empty_reply_is_a_mismatch(self):
        for rows in ([], [[]], [[None]]):
            with self.subTest(rows=rows):
                calls, error = self._seed(rows)
                self.assertIsInstance(error, RuntimeError)
                self.assertIn("got None", str(error))
                self.assertEqual(calls, [self.PROBE_SQL])

    @unittest.skipUnless(
        importlib.util.find_spec("databricks")
        and importlib.util.find_spec("databricks.sdk"),
        "databricks-sdk not installed",
    )
    def test_main_seeds_through_seed_all(self):
        from unittest import mock

        argv = ["seed_reference_data.py", "--catalog", "c", "--schema", "s"]
        with (
            mock.patch("databricks.sdk.WorkspaceClient"),
            mock.patch.object(seed, "find_warehouse_id", return_value="wh"),
            mock.patch.object(seed, "seed_all") as seed_all,
            mock.patch.object(sys, "argv", argv),
            mock.patch("builtins.print"),
        ):
            self.assertEqual(seed.main(), 0)
        seed_all.assert_called_once()
        self.assertEqual(seed_all.call_args.args[1:], ("wh", "c", "s"))


def _old_sql_str(value: str) -> str:
    """sql_str before 2026-11-24, kept to show what it did to the tables."""
    return "'" + value.replace("'", "''") + "'"


@unittest.skipUnless(
    importlib.util.find_spec("sqlglot") and importlib.util.find_spec("duckdb"),
    "sqlglot / duckdb not installed",
)
class TestSeedLiteralsReadBack(unittest.TestCase):
    """Every seeded value reads back as written, apostrophes included.

    The old `''` escape stored "member's" as "members" in five payer policies,
    and the pending-changes check, built from the same literals, never noticed.

    No Spark parser is in the test deps (no pyspark, no JVM). So the SQL is
    parsed with sqlglot's databricks dialect and run on DuckDB, as in the MERGE
    tests above. test_the_dialect_matches_the_live_warehouse pins that parse to
    what lakercm_sql_warehouse_dev, the warehouse the seed runs on, returned for
    the same literals on 2026-11-24. The round trips below rest on that.
    """

    # (literal SQL text, the value the dev app warehouse returned for it)
    LIVE_WAREHOUSE = [
        ("'member\\'s'", "member's"),
        ("'member''s'", "members"),  # the old escape: two literals, concatenated
        ("'a\\b'", "a\x08"),  # a single backslash is an escape: \b is a backspace
        ("'a\\\\b'", "a\\b"),
        ("'x\\\\' || 'y\\''", "x\\y'"),
    ]

    # Values sql_str must carry through unchanged.
    VALUES = [
        "member's",
        "a\\b",
        "a\\\\b",
        "x\\",  # a trailing backslash
        "a\\'b",  # a quote right after a backslash
        "'",
        "''",
        "it's \\n, not a newline",
        "plain",
        "",
    ]

    # The policies whose content has an apostrophe (payer_policy_content.py).
    POSSESSIVE_POLICIES = {
        "POL-KS-INJ-017",
        "POL-SH-AWV-009",
        "POL-SH-ECG-015",
        "POL-SV-ELIG-040",
        "POL-VD-PA-014",
    }

    APOSTROPHE_POLICY_IDS_SQL = (
        "SELECT policy_id FROM ref_payer_policy WHERE instr(content, chr(39)) > 0"
    )

    @staticmethod
    def _run(con, databricks_sql: str):
        import sqlglot

        duck = sqlglot.transpile(databricks_sql, read="databricks", write="duckdb")[0]
        return con.execute(duck).fetchall()

    @staticmethod
    def _tables():
        """A DuckDB holding the four seeded tables, empty."""
        import duckdb

        con = duckdb.connect()
        for ddl in (seed.ICD10_DDL, seed.CPT_HCPCS_DDL, seed.CARC_DDL):
            create = re.sub(r"COMMENT '(?:[^']|'')*'", "", ddl)
            con.execute(create.replace("{catalog}.{schema}.", ""))
        con.execute(
            "CREATE TABLE ref_payer_policy (policy_id VARCHAR, payer VARCHAR, "
            "policy_type VARCHAR, title VARCHAR, content VARCHAR, "
            "citation_label VARCHAR, effective_date DATE, related_codes VARCHAR)"
        )
        return con

    MERGES = [
        ("ref_icd10_cm", seed.icd10_merge_sql),
        ("ref_cpt_hcpcs", seed.cpt_hcpcs_merge_sql),
        ("ref_carc", seed.carc_merge_sql),
        ("ref_payer_policy", seed.payer_policy_merge_sql),
    ]

    def _seed_all(self, con) -> dict[str, int]:
        """Run the four MERGEs the seed runs; rows each one touched."""
        return {
            table: self._run(con, merge("c", "s").replace("c.s.", ""))[0][0]
            for table, merge in self.MERGES
        }

    @staticmethod
    def _source_rows() -> dict[str, list[tuple]]:
        import datetime

        return {
            "ref_icd10_cm": [(*r, "ICD-10-CM") for r in seed.ICD10_ROWS],
            "ref_cpt_hcpcs": [(*r, "CPT/HCPCS") for r in seed.CPT_HCPCS_ROWS],
            "ref_carc": [(*r, "CARC") for r in seed.CARC_RULES],
            "ref_payer_policy": [
                (
                    p["policy_id"],
                    p["payer"],
                    p["policy_type"],
                    p["title"],
                    p["content"],
                    p["citation_label"],
                    datetime.date.fromisoformat(p["effective_date"]),
                    p["related_codes"],
                )
                for p in seed.POLICIES
            ],
        }

    def test_the_dialect_matches_the_live_warehouse(self):
        import duckdb

        con = duckdb.connect()
        for literal, live_value in self.LIVE_WAREHOUSE:
            with self.subTest(literal=literal):
                self.assertEqual(self._run(con, f"SELECT {literal}")[0][0], live_value)

    def test_sql_str_round_trips_quotes_and_backslashes(self):
        import duckdb

        con = duckdb.connect()
        for value in self.VALUES:
            with self.subTest(value=value):
                got = self._run(con, f"SELECT {seed.sql_str(value)}")[0][0]
                self.assertEqual(got, value)

    def test_the_deploy_probe_reads_back(self):
        # The SELECT check_sql_str_round_trip sends to the warehouse.
        import duckdb

        got = self._run(duckdb.connect(), seed.sql_str_probe_sql())
        self.assertEqual(got, [(seed.SQL_STR_PROBE,)])

    def test_every_seeded_value_is_stored_verbatim(self):
        con = self._tables()
        self._seed_all(con)
        for table, want in self._source_rows().items():
            with self.subTest(table=table):
                got = con.execute(f"SELECT * FROM {table} ORDER BY 1").fetchall()
                self.assertEqual(got, sorted(want))

    def test_the_five_possessive_policies_keep_their_apostrophe(self):
        con = self._tables()
        self._seed_all(con)
        got = {r[0] for r in con.execute(self.APOSTROPHE_POLICY_IDS_SQL).fetchall()}
        self.assertEqual(got, self.POSSESSIVE_POLICIES)
        # The same check finds none in a table the old escape seeded.
        from unittest import mock

        old = self._tables()
        with mock.patch.object(seed, "sql_str", _old_sql_str):
            self._seed_all(old)
        self.assertEqual(old.execute(self.APOSTROPHE_POLICY_IDS_SQL).fetchall(), [])

    def test_reseeding_over_the_old_seed_changes_only_those_five_policies(self):
        # What the next deploy does to a table the old escape seeded (dev,
        # staging and prod all were): five policy rows change, nothing else.
        from unittest import mock

        con = self._tables()
        with mock.patch.object(seed, "sql_str", _old_sql_str):
            self._seed_all(con)
            stale = seed.payer_policy_pending_changes_sql("c", "s")
            self.assertEqual(self._run(con, stale.replace("c.s.", ""))[0][0], 0)
        pending = seed.payer_policy_pending_changes_sql("c", "s").replace("c.s.", "")
        self.assertEqual(self._run(con, pending)[0][0], 5)
        self.assertEqual(
            self._seed_all(con),
            {
                "ref_icd10_cm": 0,
                "ref_cpt_hcpcs": 0,
                "ref_carc": 0,
                "ref_payer_policy": 5,
            },
        )
        self.assertEqual(self._run(con, pending)[0][0], 0)


# =============================================================================
# Keys, ownership and the SEED_TABLES registry
# =============================================================================

_HAS_DUCKDB = importlib.util.find_spec("sqlglot") and importlib.util.find_spec("duckdb")


def _dev_change_only_merge_sql(target, columns, rows):
    """The MERGE builder from before the keys fix, frozen: the first column is
    the key, and the DELETE is unconditional."""
    key = columns[0]
    changed = "\n    OR ".join(f"NOT (t.{c} <=> s.{c})" for c in columns[1:])
    values = ",\n    ".join(rows)
    return (
        f"MERGE INTO {target} AS t\n"
        "USING (\n"
        f"  SELECT * FROM VALUES\n    {values}\n  AS v({', '.join(columns)})\n"
        ") AS s\n"
        f"ON t.{key} = s.{key}\n"
        f"WHEN MATCHED AND (\n    {changed}\n) THEN UPDATE SET *\n"
        "WHEN NOT MATCHED THEN INSERT *\n"
        "WHEN NOT MATCHED BY SOURCE THEN DELETE"
    )


def _dev_pending_changes_sql(target, columns, rows):
    """The pending-changes count from before the keys fix, frozen."""
    key = columns[0]
    changed = "\n    OR ".join(f"NOT (t.{c} <=> s.{c})" for c in columns[1:])
    values = ",\n    ".join(rows)
    return (
        "SELECT count(*) FROM (\n"
        f"  SELECT * FROM VALUES\n    {values}\n  AS v({', '.join(columns)})\n"
        ") AS s\n"
        f"FULL OUTER JOIN {target} AS t ON t.{key} = s.{key}\n"
        f"WHERE t.{key} IS NULL OR s.{key} IS NULL\n    OR {changed}"
    )


def _dev_rows(table):
    """The row literals the four builders wrote, frozen."""
    s, b = seed.sql_str, seed.sql_bool
    if table == "ref_icd10_cm":
        return [
            f"({s(code)}, {s(desc)}, {s(cat)}, {b(billable)}, 'ICD-10-CM')"
            for code, desc, cat, billable in seed.ICD10_ROWS
        ]
    if table == "ref_cpt_hcpcs":
        return [
            f"({s(code)}, {s(desc)}, {s(ctype)}, {s(cat)}, 'CPT/HCPCS')"
            for code, desc, ctype, cat in seed.CPT_HCPCS_ROWS
        ]
    if table == "ref_carc":
        return [
            f"({s(code)}, {s(desc)}, {s(cat)}, {s(pattern)}, {int(prio)}, 'CARC')"
            for code, desc, cat, pattern, prio in seed.CARC_RULES
        ]
    return [
        "("
        + ", ".join(
            [
                s(p["policy_id"]),
                s(p["payer"]),
                s(p["policy_type"]),
                s(p["title"]),
                s(p["content"]),
                s(p["citation_label"]),
                f"DATE {s(p['effective_date'])}",
                s(p["related_codes"]),
            ]
        )
        + ")"
        for p in seed.POLICIES
    ]


_DEV_COLUMNS = {
    "ref_icd10_cm": seed.ICD10_COLUMNS,
    "ref_cpt_hcpcs": seed.CPT_HCPCS_COLUMNS,
    "ref_carc": seed.CARC_COLUMNS,
    "ref_payer_policy": ("policy_id", *seed._POLICY_VALUE_COLUMNS),
}

# A composite-key fixture, the shape of the (payer, cpt_code) rule tables.
# Synthetic ids only. The COMMENT holds parentheses and a comma on purpose.
RULE_DDL = """\
CREATE TABLE IF NOT EXISTS {catalog}.{schema}.ref_test_unit_rule (
  payer_id STRING COMMENT 'Synthetic payer id (payer-<slug>, test only).',
  cpt_code STRING COMMENT 'CPT code.',
  max_units INT COMMENT 'Most units per claim line.',
  note STRING
)
COMMENT 'Test fixture: a composite-key rule table.'
"""
RULE_COLUMNS = (
    ("payer_id", "STRING"),
    ("cpt_code", "STRING"),
    ("max_units", "INT"),
    ("note", "STRING"),
)
RULE_ROWS = [
    ("payer-alpha", "97110", 4, "per 15 minutes"),
    ("payer-alpha", "72148", 1, None),
    ("payer-beta", "97110", 2, "per 15 minutes"),
]

# Every column a key: one row per (cpt_code, icd10_code) pair. One line, so the
# DDL parser is checked on that layout too.
PAIR_DDL = (
    "CREATE TABLE IF NOT EXISTS {catalog}.{schema}.ref_test_code_pair "
    "(cpt_code STRING, icd10_code STRING) COMMENT 'Test fixture.'"
)
PAIR_ROWS = [("97110", "M54.50"), ("97110", "M25.561"), ("72148", "M54.50")]

# One column, which is the key: dev's builder wrote `AND ()` for this.
CODE_DDL = "CREATE TABLE IF NOT EXISTS {catalog}.{schema}.ref_test_code (code STRING)"

# Every column type an entry may declare, NULLs included.
TYPED_DDL = """\
CREATE TABLE IF NOT EXISTS {catalog}.{schema}.ref_test_typed (
  code STRING,
  units INT,
  active BOOLEAN,
  effective_date DATE,
  ref_low DOUBLE,
  unit_charge DECIMAL(10, 2)
)
"""
TYPED_COLUMNS = (
    ("code", "STRING"),
    ("units", "INT"),
    ("active", "BOOLEAN"),
    ("effective_date", "DATE"),
    ("ref_low", "DOUBLE"),
    ("unit_charge", "DECIMAL(10,2)"),
)
TYPED_ROWS = [
    ("A1", 4, True, "2026-01-01", 3.5, Decimal("1950.00")),
    ("A2", None, False, datetime.date(2025, 7, 1), None, Decimal("25.5")),
    ("A3", -1, None, None, 0.1, None),
]


# A DECIMAL in the key, and DECIMALs at the 38-digit limit.
AMOUNT_DDL = (
    "CREATE TABLE IF NOT EXISTS {catalog}.{schema}.ref_test_amount "
    "(code STRING, amount DECIMAL(10,2), note STRING)"
)
WIDE_DDL = """\
CREATE TABLE IF NOT EXISTS {catalog}.{schema}.ref_test_wide (
  code STRING,
  whole DECIMAL(38,0) COMMENT 'All 38 digits before the point.',
  fine DECIMAL(38,30) COMMENT 'Eight digits, then 30 after the point.'
)
"""
WIDE_COLUMNS = (
    ("code", "STRING"),
    ("whole", "DECIMAL(38,0)"),
    ("fine", "DECIMAL(38,30)"),
)
NINES_38 = Decimal("9" * 38)
# Not -NINES_38: unary minus rounds to Python's default 28 digits.
MINUS_NINES_38 = Decimal("-" + "9" * 38)


def _entry(name, ddl, columns, keys, rows, owns_table=True):
    return {
        "name": name,
        "ddl": ddl,
        "columns": columns,
        "key_columns": keys,
        "owns_table": owns_table,
        "rows": list(rows),
    }


def _rule_entry(rows=RULE_ROWS, owns_table=True):
    return _entry(
        "ref_test_unit_rule",
        RULE_DDL,
        RULE_COLUMNS,
        ("payer_id", "cpt_code"),
        rows,
        owns_table,
    )


def _pair_entry(rows=PAIR_ROWS):
    return _entry(
        "ref_test_code_pair",
        PAIR_DDL,
        (("cpt_code", "STRING"), ("icd10_code", "STRING")),
        ("cpt_code", "icd10_code"),
        rows,
    )


def _amount_entry(rows):
    return _entry(
        "ref_test_amount",
        AMOUNT_DDL,
        (("code", "STRING"), ("amount", "DECIMAL(10,2)"), ("note", "STRING")),
        ("code", "amount"),
        rows,
    )


def _wide_entry(rows):
    return _entry("ref_test_wide", WIDE_DDL, WIDE_COLUMNS, ("code",), rows)


def _module(name, tables):
    """A stand-in content module: pure data, exporting SEED_TABLES."""
    module = types.ModuleType(name)
    module.SEED_TABLES = tables
    return module


def _seed_all_calls(*, modules=(), pending=5):
    """seed_all against a fake warehouse, with `modules` registered.

    Returns ([(kind, sql, label), ...] in order, the SeedSourceError or None).
    """
    calls = []

    def fetch(w, wh, sql, label):
        calls.append(("fetch", sql, label))
        if sql == seed.sql_str_probe_sql():
            return [[seed.SQL_STR_PROBE]]
        if sql.startswith("SHOW TBLPROPERTIES"):
            return [["delta.enableChangeDataFeed", "true"]]
        return [[pending]]  # the payer-policy pending count

    def execute(w, wh, sql, label):
        calls.append(("execute", sql, label))

    with (
        mock.patch.object(seed, "execute", execute),
        mock.patch.object(seed, "fetch_rows", side_effect=fetch),
        mock.patch.object(seed, "SEED_CONTENT_MODULES", tuple(modules)),
    ):
        try:
            seed.seed_all(None, "wh", "c", "s")
        except seed.SeedSourceError as e:
            return calls, e
    return calls, None


class TestTheSeedRegistry(unittest.TestCase):
    """T1: every seeded table is one registry entry that names its key and
    whether it owns the table, and no table has two writers (41 R1)."""

    def test_the_built_in_tables_in_seeding_order(self):
        entries = seed.builtin_seed_tables()
        self.assertEqual(
            [e["name"] for e in entries],
            ["ref_icd10_cm", "ref_cpt_hcpcs", "ref_carc", "ref_payer_policy"],
        )
        for entry in entries:
            with self.subTest(table=entry["name"]):
                self.assertIs(entry["owns_table"], True)
                want = ("policy_id",) if "policy" in entry["name"] else ("code",)
                self.assertEqual(entry["key_columns"], want)
        self.assertIsInstance(seed.SEED_CONTENT_MODULES, tuple)
        self.assertEqual(seed.seed_tables()[: len(entries)], entries)

    def test_every_entry_declares_its_key_and_ownership(self):
        module = _module("fake_content", [_rule_entry(), _pair_entry()])
        with mock.patch.object(seed, "SEED_CONTENT_MODULES", (module,)):
            entries = seed.seed_tables()
        self.assertEqual(len(entries), 6)
        for entry in entries:
            with self.subTest(table=entry["name"]):
                self.assertEqual(set(entry), set(seed.SEED_ENTRY_KEYS))
                self.assertIs(type(entry["owns_table"]), bool)
                columns = [c for c, _t in entry["columns"]]
                self.assertTrue(entry["key_columns"])
                self.assertLessEqual(set(entry["key_columns"]), set(columns))
                table = seed.prepare_seed_table(entry)
                self.assertEqual(len(table.rows), len(entry["rows"]))

    def test_each_ddl_declares_exactly_the_entry_s_columns(self):
        typed = _entry("ref_test_typed", TYPED_DDL, TYPED_COLUMNS, ("code",), [])
        for entry in seed.builtin_seed_tables() + [
            _rule_entry(),
            _pair_entry(),
            typed,
        ]:
            with self.subTest(table=entry["name"]):
                want = [(c, seed._normal_type(t)) for c, t in entry["columns"]]
                self.assertEqual(seed._ddl_columns(entry["ddl"]), (entry["name"], want))

    def test_a_ddl_that_disagrees_with_its_entry_is_refused(self):
        cases = {
            "a type": RULE_DDL.replace("max_units INT", "max_units STRING"),
            "a missing column": RULE_DDL.replace(",\n  note STRING", ""),
            "another table": RULE_DDL.replace("ref_test_unit_rule", "ref_other"),
            "a REPLACE": RULE_DDL.replace("TABLE IF NOT EXISTS", "OR REPLACE TABLE"),
        }
        for case, ddl in cases.items():
            with self.subTest(case=case):
                entry = dict(_rule_entry(), ddl=ddl)
                with self.assertRaisesRegex(seed.SeedSourceError, "the DDL"):
                    seed.prepare_seed_table(entry)

    def test_one_writer_per_table(self):
        names = [e["name"] for e in seed.seed_tables()]
        self.assertEqual(len(names), len(set(names)))
        carc = dict(_rule_entry(), name="ref_carc")
        rule_a = _module("fake_a", [_rule_entry()])
        rule_b = _module("fake_b", [_rule_entry()])
        twice = [
            ((_module("fake_a", [carc]),), "seed_reference_data", "fake_a"),
            ((rule_a, rule_b), "fake_a", "fake_b"),
            ((_module("fake_a", [_rule_entry(), _rule_entry()]),), "fake_a", "fake_a"),
        ]
        for modules, first, second in twice:
            with self.subTest(owners=(first, second)):
                with mock.patch.object(seed, "SEED_CONTENT_MODULES", modules):
                    with self.assertRaises(seed.SeedSourceError) as cm:
                        seed.seed_tables()
                self.assertIn(f"both {first} and {second}", str(cm.exception))
                calls, error = _seed_all_calls(modules=modules)
                self.assertIsInstance(error, seed.SeedSourceError)
                self.assertEqual(calls, [], "sent SQL before refusing")

    def test_a_module_without_a_seed_tables_list_is_refused(self):
        for value in (None, "ref_x", {"name": "ref_x"}):
            with self.subTest(value=value):
                module = _module("fake_content", value)
                calls, error = _seed_all_calls(modules=[module])
                self.assertIsInstance(error, seed.SeedSourceError)
                self.assertIn("fake_content has no SEED_TABLES list", str(error))
                self.assertEqual(calls, [])

    def test_registered_content_modules_never_import_the_seed(self):
        # The seed imports them; an import back would be a cycle.
        self.assertIsInstance(seed.SEED_CONTENT_MODULES, tuple)
        self.assertTrue(seed.SEED_CONTENT_MODULES, "WS1 S1 registers one")
        for module in seed.SEED_CONTENT_MODULES:
            with self.subTest(module=module.__name__):
                source = Path(module.__file__).read_text(encoding="utf-8")
                self.assertNotRegex(
                    source,
                    re.compile(r"^\s*(?:import|from)\s+seed_reference_data\b", re.M),
                )
                self.assertIsInstance(module.SEED_TABLES, (list, tuple))


class TestTodaysSqlIsUnchanged(unittest.TestCase):
    """T2: the four MERGEs and the payer-policy pending count are byte-for-byte
    what dev's builders wrote, so CD logs the same four MERGE lines."""

    BUILDERS = {
        "ref_icd10_cm": seed.icd10_merge_sql,
        "ref_cpt_hcpcs": seed.cpt_hcpcs_merge_sql,
        "ref_carc": seed.carc_merge_sql,
        "ref_payer_policy": seed.payer_policy_merge_sql,
    }

    def test_the_four_merges_are_byte_identical(self):
        for table, builder in self.BUILDERS.items():
            for catalog, schema in (("c", "s"), ("lakercm_dev_cat", "lakercm_dev")):
                with self.subTest(table=table, catalog=catalog):
                    want = _dev_change_only_merge_sql(
                        f"{catalog}.{schema}.{table}",
                        _DEV_COLUMNS[table],
                        _dev_rows(table),
                    )
                    self.assertEqual(builder(catalog, schema), want)

    def test_the_payer_policy_pending_count_is_byte_identical(self):
        want = _dev_pending_changes_sql(
            "c.s.ref_payer_policy",
            _DEV_COLUMNS["ref_payer_policy"],
            _dev_rows("ref_payer_policy"),
        )
        self.assertEqual(seed.payer_policy_pending_changes_sql("c", "s"), want)

    def test_with_no_module_seed_all_sends_what_it_sent_before(self):
        def dev_merge(table):
            return _dev_change_only_merge_sql(
                f"c.s.{table}", _DEV_COLUMNS[table], _dev_rows(table)
            )

        fmt = dict(catalog="c", schema="s")
        want = [
            ("fetch", seed.sql_str_probe_sql()),
            ("execute", seed.ICD10_DDL.format(**fmt)),
            ("execute", dev_merge("ref_icd10_cm")),
            ("execute", seed.CPT_HCPCS_DDL.format(**fmt)),
            ("execute", dev_merge("ref_cpt_hcpcs")),
            ("execute", seed.CARC_DDL.format(**fmt)),
            ("execute", dev_merge("ref_carc")),
            ("execute", seed.PAYER_POLICY_DDL.format(**fmt)),
            ("fetch", seed.PAYER_POLICY_CDF_CHECK_SQL.format(**fmt)),
            (
                "fetch",
                _dev_pending_changes_sql(
                    "c.s.ref_payer_policy",
                    _DEV_COLUMNS["ref_payer_policy"],
                    _dev_rows("ref_payer_policy"),
                ),
            ),
            ("execute", dev_merge("ref_payer_policy")),
        ]
        calls, error = _seed_all_calls()
        self.assertIsNone(error)
        self.assertEqual([(kind, sql) for kind, sql, _label in calls], want)
        labels = [label for kind, _sql, label in calls if kind == "execute"]
        self.assertEqual(
            labels[:6],
            [
                "CREATE IF NOT EXISTS ref_icd10_cm",
                f"MERGE {len(seed.ICD10_ROWS)} ICD-10-CM rows (writes only changes)",
                "CREATE IF NOT EXISTS ref_cpt_hcpcs",
                f"MERGE {len(seed.CPT_HCPCS_ROWS)} CPT/HCPCS rows (writes only "
                "changes)",
                "CREATE IF NOT EXISTS ref_carc",
                f"MERGE {len(seed.CARC_RULES)} CARC coding rules (writes only "
                "changes)",
            ],
        )


class TestDuplicateKeysAreRefusedBeforeAnySql(unittest.TestCase):
    """T3: a duplicate full key raises while the SQL is built. Into an empty
    table both rows would be inserted, and the next MERGE would match one
    target row from two source rows, which Delta refuses."""

    CONSTANTS = [
        ("ref_icd10_cm", "ICD10_ROWS", seed.icd10_merge_sql, "code"),
        ("ref_cpt_hcpcs", "CPT_HCPCS_ROWS", seed.cpt_hcpcs_merge_sql, "code"),
        ("ref_carc", "CARC_RULES", seed.carc_merge_sql, "code"),
        ("ref_payer_policy", "POLICIES", seed.payer_policy_merge_sql, "policy_id"),
    ]

    def test_each_built_in_table_refuses_a_repeated_row(self):
        for table, attr, builder, key in self.CONSTANTS:
            rows = list(getattr(seed, attr))
            first = rows[0]
            value = first[key] if isinstance(first, dict) else first[0]
            with self.subTest(table=table):
                with mock.patch.object(seed, attr, [first, *rows]):
                    with self.assertRaises(seed.SeedSourceError) as cm:
                        builder("c", "s")
                    calls, error = _seed_all_calls()
                message = str(cm.exception)
                self.assertIn(table, message)
                self.assertIn(f"({key}) = ({seed.sql_str(value)})", message)
                self.assertIn("rows 0 and 1", message)
                self.assertIsInstance(error, seed.SeedSourceError)
                self.assertEqual(calls, [], "sent SQL before refusing")

    def test_a_composite_key_repeated_with_other_values_is_refused(self):
        rows = [*RULE_ROWS, ("payer-alpha", "97110", 9, "a second copy")]
        with self.assertRaises(seed.SeedSourceError) as cm:
            seed.merge_sql(_rule_entry(rows), "c", "s")
        self.assertIn(
            "rows 0 and 3 share the key (payer_id, cpt_code) = "
            "('payer-alpha', '97110')",
            str(cm.exception),
        )
        # The same payer with another code, or another payer with the same
        # code, is a different key.
        seed.merge_sql(_rule_entry(RULE_ROWS), "c", "s")

    def test_a_duplicate_in_the_last_module_sends_nothing_at_all(self):
        bad = _pair_entry([*PAIR_ROWS, PAIR_ROWS[0]])
        modules = [_module("fake_a", [_rule_entry()]), _module("fake_b", [bad])]
        calls, error = _seed_all_calls(modules=modules)
        self.assertIsInstance(error, seed.SeedSourceError)
        self.assertIn("ref_test_code_pair", str(error))
        self.assertEqual(calls, [], "not even the literal probe")


class TestBadSourcesAreRefused(unittest.TestCase):
    """T4: an empty key, a row of the wrong width, a value of the wrong type,
    or a malformed entry raises before any SQL is built."""

    def test_an_empty_key_is_refused(self):
        for bad in (None, "", "   "):
            for position in (0, 1):
                row = list(RULE_ROWS[1])
                row[position] = bad
                rows = [RULE_ROWS[0], tuple(row)]
                with self.subTest(value=bad, column=position):
                    with self.assertRaisesRegex(
                        seed.SeedSourceError, "row 1 has an empty key"
                    ):
                        seed.prepare_seed_table(_rule_entry(rows))

    def test_a_row_of_the_wrong_width_is_refused(self):
        for row in (RULE_ROWS[1][:3], (*RULE_ROWS[1], "extra"), "payer-x"):
            with self.subTest(row=row):
                with self.assertRaisesRegex(seed.SeedSourceError, "row 1 is not"):
                    seed.prepare_seed_table(_rule_entry([RULE_ROWS[0], row]))

    def test_the_builder_checks_its_own_literals(self):
        columns = ("a", "b")

        def build(rows, keys=("a",), owns=True):
            for builder in (seed._change_only_merge_sql, seed._pending_changes_sql):
                builder("c.s.t", columns, rows, key_columns=keys, owns_table=owns)

        cases = {
            "NULL key": ([("NULL", "'x'")], ("a",), "empty key a"),
            "typed NULL key": ([("CAST(NULL AS STRING)", "'x'")], ("a",), "empty"),
            "empty key": ([("''", "'x'")], ("a",), "empty key a"),
            "duplicate": ([("'k'", "'x'"), ("'k'", "'y'")], ("a",), "share the key"),
            "width": ([("'k'",)], ("a",), "row 0 has 1 values for 2 columns"),
            "no rows": ([], ("a",), "no rows"),
            "no key": ([("'k'", "'x'")], (), "no key columns"),
            "stray key": ([("'k'", "'x'")], ("z",), r"key columns \['z'\]"),
            "repeated key": ([("'k'", "'x'")], ("a", "a"), "repeats"),
        }
        for case, (rows, keys, message) in cases.items():
            with self.subTest(case=case):
                with self.assertRaisesRegex(seed.SeedSourceError, message):
                    build(rows, keys)
        build([("'k'", "NULL")])  # a NULL outside the key is fine

    def test_a_value_of_the_wrong_type_is_refused(self):
        cases = [
            ("STRING", 5),
            ("STRING", b"bytes"),
            ("INT", True),
            ("INT", 1.0),
            ("INT", "4"),
            ("INT", 2**31),
            ("BOOLEAN", 1),
            ("BOOLEAN", "TRUE"),
            ("DATE", "2026-1-1"),
            ("DATE", "2026-02-30"),
            ("DATE", "20260101"),
            ("DATE", datetime.datetime(2026, 1, 1)),
            ("DOUBLE", float("nan")),
            ("DOUBLE", float("inf")),
            ("DOUBLE", True),
            ("DOUBLE", Decimal("1.5")),
            ("DECIMAL(10,2)", 1.5),
            ("DECIMAL(10,2)", 2),
            ("DECIMAL(10,2)", Decimal("1.555")),
            ("DECIMAL(10,2)", Decimal("100000000")),
            ("DECIMAL(10,2)", Decimal("NaN")),
        ]
        for sql_type, value in cases:
            with self.subTest(type=sql_type, value=value):
                with self.assertRaises(seed.SeedSourceError):
                    seed._render_value(value, sql_type, "t.c row 0")

    def test_an_unknown_type_is_refused(self):
        for sql_type in ("VARCHAR", "BIGINT", "DECIMAL(2,3)", "DECIMAL(39,2)", ""):
            entry = _entry(
                "ref_test_x",
                "CREATE TABLE IF NOT EXISTS {catalog}.{schema}.ref_test_x (k STRING)",
                (("k", sql_type),),
                ("k",),
                [("a",)],
            )
            with self.subTest(type=sql_type):
                with self.assertRaisesRegex(seed.SeedSourceError, "is not one of"):
                    seed.prepare_seed_table(entry)

    def test_a_malformed_entry_is_refused(self):
        good = _rule_entry()
        cases = {
            "not a dict": ([good],),
            "missing key": {k: v for k, v in good.items() if k != "owns_table"},
            "unknown key": dict(good, owns_tables=True),
            "owns_table 1": dict(good, owns_table=1),
            "owns_table str": dict(good, owns_table="yes"),
            "qualified name": dict(good, name="s.ref_test_unit_rule"),
            "upper-case name": dict(good, name="Ref_Test"),
            "no columns": dict(good, columns=()),
            "bad column pair": dict(good, columns=(("payer_id",),)),
            "key as a str": dict(good, key_columns="payer_id"),
            "rows not a list": dict(good, rows=None),
            "ddl not a str": dict(good, ddl=None),
        }
        for case, entry in cases.items():
            with self.subTest(case=case):
                with self.assertRaises(seed.SeedSourceError):
                    seed.prepare_seed_table(entry)


class TestTypedValues(unittest.TestCase):
    """A content module's rows are Python values; the seed writes each one the
    one way its column type allows."""

    def test_each_type_has_one_spelling(self):
        cases = [
            ("STRING", "it's", "'it\\'s'"),
            ("BOOLEAN", True, "TRUE"),
            ("BOOLEAN", False, "FALSE"),
            ("INT", 7, "7"),
            ("INT", -(2**31), "-2147483648"),
            ("DATE", "2026-01-01", "DATE '2026-01-01'"),
            ("DATE", datetime.date(2026, 1, 1), "DATE '2026-01-01'"),
            ("DOUBLE", 3.5, "CAST(3.5 AS DOUBLE)"),
            ("DOUBLE", 4, "CAST(4.0 AS DOUBLE)"),
            ("DOUBLE", -0.0, "CAST(0.0 AS DOUBLE)"),
            ("DECIMAL(10,2)", Decimal("1950"), "CAST(1950.00 AS DECIMAL(10,2))"),
            ("DECIMAL(10,2)", Decimal("25.5"), "CAST(25.50 AS DECIMAL(10,2))"),
            ("DECIMAL(10,2)", Decimal("-0.10"), "CAST(-0.10 AS DECIMAL(10,2))"),
            ("INT", None, "CAST(NULL AS INT)"),
            ("DECIMAL(10,2)", None, "CAST(NULL AS DECIMAL(10,2))"),
        ]
        for sql_type, value, want in cases:
            with self.subTest(type=sql_type, value=value):
                self.assertEqual(seed._render_value(value, sql_type, "t.c"), want)

    def test_type_spellings_normalize(self):
        self.assertEqual(seed._normal_type("decimal(10, 2)"), "DECIMAL(10,2)")
        self.assertEqual(seed._normal_type(" string "), "STRING")

    def test_strings_go_through_sql_str_at_call_time(self):
        # The renderer reads sql_str at call time, like the old builders, so
        # TestSeedLiteralsReadBack's old-escape comparison still reaches it.
        with mock.patch.object(seed, "sql_str", lambda v: f"<{v}>"):
            self.assertEqual(seed._render_value("x", "STRING", "t.c"), "<x>")


def _refused(test, entry) -> str:
    """seed_all with `entry` in a module: it must raise SeedSourceError having
    sent nothing at all, not even the literal probe. Returns the message."""
    calls, error = _seed_all_calls(modules=[_module("fake_content", [entry])])
    test.assertIsInstance(error, seed.SeedSourceError)
    test.assertEqual(calls, [], "sent SQL before refusing")
    return str(error)


class TestKeysCompareAsSqlValues(unittest.TestCase):
    """Two keys are duplicates when SQL holds them as
    one value, whatever their Python spelling, and each value has one
    literal."""

    def test_zero_and_negative_zero_are_one_decimal_key(self):
        pairs = [
            ("0.00", "-0.00"),
            ("-0.00", "0.00"),
            ("0", "-0"),
            ("-0.0", "0.000"),
            ("1.5", "1.50"),
        ]
        for first, second in pairs:
            rows = [("A", Decimal(first), "one"), ("A", Decimal(second), "two")]
            with self.subTest(first=first, second=second):
                message = _refused(self, _amount_entry(rows))
                self.assertIn("ref_test_amount: rows 0 and 1 share the key", message)
                self.assertIn("(code, amount) = ('A', CAST(", message)

    def test_negative_zero_is_written_as_zero(self):
        cases = [
            ("DECIMAL(10,2)", "-0.00", "CAST(0.00 AS DECIMAL(10,2))"),
            ("DECIMAL(10,2)", "-0", "CAST(0.00 AS DECIMAL(10,2))"),
            ("DECIMAL(5,0)", "-0", "CAST(0 AS DECIMAL(5,0))"),
            ("DECIMAL(38,30)", "-0", f"CAST(0.{'0' * 30} AS DECIMAL(38,30))"),
        ]
        for sql_type, value, want in cases:
            with self.subTest(type=sql_type, value=value):
                self.assertEqual(
                    seed._render_value(Decimal(value), sql_type, "t.c"), want
                )
        table = seed.prepare_seed_table(_amount_entry([("A", Decimal("-0.00"), "x")]))
        self.assertEqual(table.rows[0][1], "CAST(0.00 AS DECIMAL(10,2))")
        self.assertIn("CAST(0.00 AS DECIMAL(10,2))", seed.merge_sql(table, "c", "s"))
        self.assertNotIn("-0", seed.merge_sql(table, "c", "s"))

    def test_different_values_are_different_keys(self):
        rows = [
            ("A", Decimal("0.00"), "zero"),
            ("A", Decimal("0.01"), "a cent"),
            ("A", Decimal("-0.01"), "minus a cent"),
            ("B", Decimal("0.00"), "another code"),
        ]
        table = seed.prepare_seed_table(_amount_entry(rows))
        self.assertEqual(len(table.rows), 4)

    def test_a_date_key_compares_as_a_date(self):
        ddl = (
            "CREATE TABLE IF NOT EXISTS {catalog}.{schema}.ref_test_dated "
            "(code STRING, effective_date DATE)"
        )
        rows = [("A", "2026-01-01"), ("A", datetime.date(2026, 1, 1))]
        entry = _entry(
            "ref_test_dated",
            ddl,
            (("code", "STRING"), ("effective_date", "DATE")),
            ("code", "effective_date"),
            rows,
        )
        message = _refused(self, entry)
        self.assertIn("rows 0 and 1 share the key", message)

    def test_a_double_key_column_is_refused(self):
        ddl = (
            "CREATE TABLE IF NOT EXISTS {catalog}.{schema}.ref_test_level "
            "(code STRING, level DOUBLE)"
        )
        entry = _entry(
            "ref_test_level",
            ddl,
            (("code", "STRING"), ("level", "DOUBLE")),
            ("code", "level"),
            [("A", 0.0), ("B", 1.5)],
        )
        message = _refused(self, entry)
        self.assertIn("ref_test_level: key column level is DOUBLE", message)
        # A DOUBLE outside the key is still fine.
        seed.prepare_seed_table(dict(entry, key_columns=("code",)))

    def test_the_duplicate_check_compares_the_typed_keys(self):
        # Distinct literals, one typed key: the typed keys decide.
        rows = [("'x'", "1"), ("'y'", "2")]
        with self.assertRaisesRegex(seed.SeedSourceError, "rows 0 and 1 share"):
            seed._check_rows("t", ("a", "b"), rows, ("a",), [(1,), (1,)])
        seed._check_rows("t", ("a", "b"), rows, ("a",), [(1,), (2,)])
        with self.assertRaisesRegex(seed.SeedSourceError, "1 keys for 2 rows"):
            seed._check_rows("t", ("a", "b"), rows, ("a",), [(1,)])


class TestTheDdlParsesInFull(unittest.TestCase):
    """A DDL field the parser can't read is an error
    naming the table and the field, raised before any warehouse call, never a
    column silently left out of the comparison with the entry."""

    def test_a_field_it_cannot_parse_is_refused(self):
        note = "  note STRING\n"
        cases = {
            "a backticked extra column": (
                RULE_DDL.replace(note, "  note STRING,\n  `extra` STRING\n"),
                "`extra` STRING",
            ),
            "a backticked entry column": (
                RULE_DDL.replace(note, "  `note` STRING\n"),
                "`note` STRING",
            ),
            "a CONSTRAINT line": (
                RULE_DDL.replace(
                    note,
                    "  note STRING,\n  CONSTRAINT pk PRIMARY KEY (payer_id, cpt_code)\n",
                ),
                "CONSTRAINT pk PRIMARY KEY (payer_id, cpt_code)",
            ),
            "a PRIMARY KEY line": (
                RULE_DDL.replace(note, "  note STRING,\n  PRIMARY KEY (payer_id)\n"),
                "PRIMARY KEY (payer_id)",
            ),
            "NOT NULL": (
                RULE_DDL.replace("note STRING", "note STRING NOT NULL"),
                "note STRING NOT NULL",
            ),
            "a DEFAULT": (
                RULE_DDL.replace("note STRING", "note STRING DEFAULT 'n/a'"),
                "note STRING DEFAULT ''",
            ),
            "a generated column": (
                RULE_DDL.replace(
                    note,
                    "  note STRING,\n  twice INT GENERATED ALWAYS AS (max_units)\n",
                ),
                "twice INT GENERATED ALWAYS AS (max_units)",
            ),
            "a double-quoted COMMENT": (
                RULE_DDL.replace("note STRING", 'note STRING COMMENT "A note."'),
                'note STRING COMMENT "A note."',
            ),
            "a line comment": (
                RULE_DDL.replace("cpt_code STRING", "cpt_code STRING -- the code"),
                "cpt_code STRING -- the code COMMENT ''",
            ),
            "a trailing comma": (RULE_DDL.replace(note, "  note STRING,\n"), ""),
            "a type with no scale": (
                AMOUNT_DDL.replace("DECIMAL(10,2)", "DECIMAL(10)"),
                "amount DECIMAL(10)",
            ),
        }
        for case, (ddl, field) in cases.items():
            with self.subTest(case=case):
                self.assertNotIn(
                    ddl, (RULE_DDL, AMOUNT_DDL), "the case changed nothing"
                )
                if "ref_test_amount" in ddl:
                    entry = dict(_amount_entry([("A", Decimal("1"), "x")]), ddl=ddl)
                else:
                    entry = dict(_rule_entry(), ddl=ddl)
                message = _refused(self, entry)
                self.assertIn(
                    f"{entry['name']}: the DDL field {field!r} is not", message
                )

    def test_a_column_list_that_never_closes_is_refused(self):
        ddl = RULE_DDL.replace("  note STRING\n)", "  note STRING\n")
        self.assertNotEqual(ddl, RULE_DDL)
        message = _refused(self, dict(_rule_entry(), ddl=ddl))
        self.assertIn("ref_test_unit_rule: the DDL's column list never closes", message)

    def test_every_layout_the_seam_allows_still_parses(self):
        lower = RULE_DDL.replace("COMMENT", "comment").replace("STRING", "string")
        tight = RULE_DDL.replace("COMMENT '", "COMMENT'")
        spaced = AMOUNT_DDL.replace("DECIMAL(10,2)", "DECIMAL( 10 , 2 )")
        for case, entry in {
            "lower case": dict(_rule_entry(), ddl=lower),
            "COMMENT'...'": dict(_rule_entry(), ddl=tight),
            "spaced DECIMAL": dict(
                _amount_entry([("A", Decimal("1"), "x")]), ddl=spaced
            ),
            "38-digit DECIMALs": _wide_entry([("A", NINES_38, Decimal("1"))]),
        }.items():
            with self.subTest(case=case):
                want = [(c, seed._normal_type(t)) for c, t in entry["columns"]]
                self.assertEqual(seed._ddl_columns(entry["ddl"]), (entry["name"], want))
                seed.prepare_seed_table(entry)


class TestDecimalsUpTo38Digits(unittest.TestCase):
    """A DECIMAL(p,s) column takes every value that
    fits it, up to p = 38, whatever Python's own decimal context is, and
    refuses the first one that doesn't, before any warehouse call."""

    def test_decimal_38_30_accepts_1(self):
        for value in ("1", "1.0", "-1", "99999999." + "9" * 30, "0." + "0" * 29 + "1"):
            with self.subTest(value=value):
                literal = seed._render_value(Decimal(value), "DECIMAL(38,30)", "t.c")
                self.assertEqual(
                    Decimal(literal.removeprefix("CAST(").split(" AS ")[0]),
                    Decimal(value),
                )
        self.assertEqual(
            seed._render_value(Decimal("1"), "DECIMAL(38,30)", "t.c"),
            f"CAST(1.{'0' * 30} AS DECIMAL(38,30))",
        )

    def test_decimal_38_0_accepts_38_nines(self):
        self.assertEqual(
            seed._render_value(NINES_38, "DECIMAL(38,0)", "t.c"),
            f"CAST({'9' * 38} AS DECIMAL(38,0))",
        )
        self.assertEqual(
            seed._render_value(MINUS_NINES_38, "DECIMAL(38,0)", "t.c"),
            f"CAST(-{'9' * 38} AS DECIMAL(38,0))",
        )
        rows = [("A", NINES_38, Decimal("1")), ("B", MINUS_NINES_38, Decimal("-1"))]
        calls, error = _seed_all_calls(modules=[_module("fake", [_wide_entry(rows)])])
        self.assertIsNone(error)
        self.assertIn(f"CAST({'9' * 38} AS DECIMAL(38,0))", calls[-1][1])

    def test_39_digits_are_refused(self):
        cases = [
            ("whole", "1" + "0" * 38),
            ("whole", "9" * 39),
            ("whole", "-" + "9" * 39),
            ("whole", "9" * 38 + ".1"),
            ("fine", "100000000"),
            ("fine", "1." + "0" * 30 + "1"),
        ]
        for column, value in cases:
            row = {"code": "A", "whole": Decimal("1"), "fine": Decimal("1")}
            row[column] = Decimal(value)
            with self.subTest(column=column, value=value):
                entry = _wide_entry([tuple(row.values())])
                message = _refused(self, entry)
                self.assertIn(f"ref_test_wide.{column} row 0", message)
                self.assertIn("does not fit DECIMAL(38,", message)

    def test_the_process_decimal_context_does_not_matter(self):
        # The seed uses its own context: a narrow one in the caller changes
        # nothing, and the caller's is left as it was.
        before = decimal.getcontext().prec
        with decimal.localcontext() as ctx:
            ctx.prec = 5
            self.assertEqual(
                seed._render_value(NINES_38, "DECIMAL(38,0)", "t.c"),
                f"CAST({'9' * 38} AS DECIMAL(38,0))",
            )
            self.assertEqual(
                seed._render_value(Decimal("1"), "DECIMAL(38,30)", "t.c"),
                f"CAST(1.{'0' * 30} AS DECIMAL(38,30))",
            )
            with self.assertRaises(seed.SeedSourceError):
                seed._render_value(Decimal("9" * 39), "DECIMAL(38,0)", "t.c")
            self.assertEqual(decimal.getcontext().prec, 5)
        self.assertEqual(decimal.getcontext().prec, before)


@unittest.skipUnless(_HAS_DUCKDB, "sqlglot / duckdb not installed")
class TestKeyedMergeExecution(unittest.TestCase):
    """T5-T7: the MERGEs run (transpiled to DuckDB, as above), counting what
    each one touches, and the pending count always agrees with it."""

    @staticmethod
    def _con(*ddls):
        import duckdb

        con = duckdb.connect()
        for ddl in ddls:
            create = re.sub(r"COMMENT '(?:[^'\\]|\\.)*'", "", ddl)
            create = re.sub(r"TBLPROPERTIES \([^)]*\)", "", create)
            con.execute(create.replace("{catalog}.{schema}.", ""))
        return con

    @staticmethod
    def _run(con, databricks_sql) -> int:
        import sqlglot

        sql = databricks_sql.replace("c.s.", "")
        duck = sqlglot.transpile(sql, read="databricks", write="duckdb")[0]
        return con.execute(duck).fetchone()[0]

    def _merge(self, con, entry) -> int:
        pending = self._run(con, seed.pending_changes_sql(entry, "c", "s"))
        touched = self._run(con, seed.merge_sql(entry, "c", "s"))
        self.assertEqual(pending, touched, f"{entry['name']}: pending != touched")
        return touched

    @staticmethod
    def _count(con, table) -> int:
        return con.execute(f"SELECT count(*) FROM {table}").fetchone()[0]

    def test_a_composite_key_reseeds_change_only(self):
        con = self._con(RULE_DDL)
        self.assertEqual(self._merge(con, _rule_entry()), 3)
        self.assertEqual(self._merge(con, _rule_entry()), 0, "rows rewritten")
        edited = [("payer-alpha", "97110", 5, "per 15 minutes"), *RULE_ROWS[1:]]
        self.assertEqual(self._merge(con, _rule_entry(edited)), 1)
        self.assertEqual(self._merge(con, _rule_entry(edited[:-1])), 1, "kept")
        self.assertEqual(self._count(con, "ref_test_unit_rule"), 2)
        got = con.execute(
            "SELECT max_units FROM ref_test_unit_rule "
            "WHERE payer_id = 'payer-alpha' AND cpt_code = '97110'"
        ).fetchone()[0]
        self.assertEqual(got, 5)

    def test_dev_s_first_column_key_never_settles_on_a_composite_key(self):
        # What the keys fix changes, on the same fixture: the old builder keyed
        # on payer_id alone, so the unchanged rerun still touched rows.
        con = self._con(RULE_DDL)
        table = seed.prepare_seed_table(_rule_entry())
        rows = ["(" + ", ".join(row) + ")" for row in table.rows]
        sql = _dev_change_only_merge_sql("ref_test_unit_rule", table.columns, rows)
        self.assertEqual(self._run(con, sql), 3)
        self.assertGreater(self._run(con, sql), 0, "dev's rerun touched nothing")

    def _extra_row(self, entry):
        """The entry's first row under a key no list holds, as DuckDB values."""
        types_ = dict(entry["columns"])
        row = []
        for (column, _t), value in zip(entry["columns"], entry["rows"][0]):
            if column in entry["key_columns"]:
                value = f"{value}-EXTRA"
            elif types_[column] == "DATE" and isinstance(value, str):
                value = datetime.date.fromisoformat(value)
            row.append(value)
        return row

    def test_an_owned_table_deletes_a_row_another_writer_added(self):
        for entry in [
            *seed.builtin_seed_tables(),
            *ehr_reference_content.SEED_TABLES,
            _rule_entry(),
            _pair_entry(),
        ]:
            name = entry["name"]
            with self.subTest(table=name):
                con = self._con(entry["ddl"])
                self.assertEqual(self._merge(con, entry), len(entry["rows"]))
                extra = self._extra_row(entry)
                marks = ", ".join("?" * len(extra))
                con.execute(f"INSERT INTO {name} VALUES ({marks})", extra)
                self.assertEqual(self._merge(con, entry), 1, "extra row kept")
                self.assertEqual(self._merge(con, entry), 0)
                self.assertEqual(self._count(con, name), len(entry["rows"]))

    def test_a_shared_table_keeps_rows_another_writer_added(self):
        entry = _rule_entry(owns_table=False)
        self.assertNotIn("NOT MATCHED BY SOURCE", seed.merge_sql(entry, "c", "s"))
        self.assertIn("LEFT JOIN", seed.pending_changes_sql(entry, "c", "s"))
        con = self._con(RULE_DDL)
        self.assertEqual(self._merge(con, entry), 3)
        con.execute(
            "INSERT INTO ref_test_unit_rule VALUES ('payer-gamma', '97110', 1, NULL)"
        )
        self.assertEqual(self._merge(con, entry), 0, "another writer's row touched")
        self.assertEqual(self._count(con, "ref_test_unit_rule"), 4)
        edited = [("payer-alpha", "97110", 6, "per 15 minutes"), *RULE_ROWS[1:]]
        self.assertEqual(self._merge(con, _rule_entry(edited, owns_table=False)), 1)
        # Dropping a row from a shared list leaves it: nothing is deleted.
        self.assertEqual(
            self._merge(con, _rule_entry(edited[:-1], owns_table=False)), 0
        )
        self.assertEqual(self._count(con, "ref_test_unit_rule"), 4)

    def test_a_table_whose_columns_are_all_keys(self):
        code = _entry(
            "ref_test_code",
            CODE_DDL,
            (("code", "STRING"),),
            ("code",),
            [("a",), ("b",)],
        )
        for entry in (_pair_entry(), code):
            with self.subTest(table=entry["name"]):
                self.assertNotIn("WHEN MATCHED", seed.merge_sql(entry, "c", "s"))
                con = self._con(entry["ddl"])
                rows = entry["rows"]
                self.assertEqual(self._merge(con, entry), len(rows))
                self.assertEqual(self._merge(con, entry), 0)
                smaller = dict(entry, rows=rows[1:])
                self.assertEqual(self._merge(con, smaller), 1)
        # dev's builder wrote an empty change test for a one-column table.
        self.assertIn(
            "WHEN MATCHED AND (\n    \n)",
            _dev_change_only_merge_sql("t", ("code",), ["('a')"]),
        )

    def test_every_type_round_trips_and_reseeds_at_zero(self):
        entry = _entry(
            "ref_test_typed", TYPED_DDL, TYPED_COLUMNS, ("code",), TYPED_ROWS
        )
        con = self._con(TYPED_DDL)
        self.assertEqual(self._merge(con, entry), 3)
        self.assertEqual(self._merge(con, entry), 0, "a typed value compared unequal")
        got = con.execute("SELECT * FROM ref_test_typed ORDER BY code").fetchall()
        self.assertEqual(
            got,
            [
                ("A1", 4, True, datetime.date(2026, 1, 1), 3.5, Decimal("1950.00")),
                ("A2", None, False, datetime.date(2025, 7, 1), None, Decimal("25.50")),
                ("A3", -1, None, None, 0.1, None),
            ],
        )
        edited = [TYPED_ROWS[0][:5] + (Decimal("1950.01"),), *TYPED_ROWS[1:]]
        self.assertEqual(self._merge(con, dict(entry, rows=edited)), 1)

    def test_38_digit_decimals_round_trip_and_reseed_at_zero(self):
        low = Decimal("-99999999." + "9" * 30)
        rows = [
            ("A", NINES_38, Decimal("1")),
            ("B", MINUS_NINES_38, low),
            ("C", Decimal("-0"), Decimal("-0.0")),
        ]
        con = self._con(WIDE_DDL)
        self.assertEqual(self._merge(con, _wide_entry(rows)), 3)
        self.assertEqual(self._merge(con, _wide_entry(rows)), 0, "a value drifted")
        got = con.execute("SELECT * FROM ref_test_wide ORDER BY code").fetchall()
        self.assertEqual(
            got,
            [("A", NINES_38, Decimal("1")), ("B", MINUS_NINES_38, low), ("C", 0, 0)],
        )


class TestSeedAllWalksTheRegistry(unittest.TestCase):
    """T8: seed_all merges each registered table exactly once, in registry
    order, each module table's DDL right before its MERGE, and the
    payer-policy skip still holds."""

    MODULE_TABLES = ("ref_test_unit_rule", "ref_test_code_pair")

    def _merged(self, calls):
        return [
            sql.split(" AS t")[0].removeprefix("MERGE INTO c.s.")
            for kind, sql, _label in calls
            if kind == "execute" and sql.startswith("MERGE INTO")
        ]

    def test_every_table_is_merged_once_in_registry_order(self):
        module = _module("fake_content", [_rule_entry(), _pair_entry()])
        calls, error = _seed_all_calls(modules=[module])
        self.assertIsNone(error)
        self.assertEqual(calls[0][1], seed.sql_str_probe_sql())
        self.assertEqual(
            self._merged(calls),
            [
                "ref_icd10_cm",
                "ref_cpt_hcpcs",
                "ref_carc",
                "ref_payer_policy",
                *self.MODULE_TABLES,
            ],
        )
        executed = [(sql, label) for kind, sql, label in calls if kind == "execute"]
        for entry in module.SEED_TABLES:
            with self.subTest(table=entry["name"]):
                ddl = entry["ddl"].format(catalog="c", schema="s")
                i = executed.index((ddl, f"CREATE IF NOT EXISTS {entry['name']}"))
                self.assertEqual(
                    executed[i + 1],
                    (
                        seed.merge_sql(entry, "c", "s"),
                        f"MERGE {len(entry['rows'])} "
                        f"{entry['name'][4:].replace('_', ' ')} rows (writes only "
                        "changes)",
                    ),
                )

    def test_a_module_table_s_log_label(self):
        # The log line reads "MERGE 5 claim payer profile rows (writes only changes)".
        self.assertEqual(
            seed._merge_noun("ref_claim_payer_profile"), "claim payer profile rows"
        )
        self.assertEqual(seed._merge_noun("ref_carc"), "CARC coding rules")
        entry = _entry(
            "ref_claim_payer_profile",
            "CREATE TABLE IF NOT EXISTS {catalog}.{schema}.ref_claim_payer_profile "
            "(payer_id STRING)",
            (("payer_id", "STRING"),),
            ("payer_id",),
            [(f"payer-{n}",) for n in "abcde"],
        )
        calls, error = _seed_all_calls(modules=[_module("fake_claims", [entry])])
        self.assertIsNone(error)
        self.assertEqual(
            calls[-1][2], "MERGE 5 claim payer profile rows (writes only changes)"
        )

    def test_the_payer_policy_skip_still_holds(self):
        module = _module("fake_content", [_rule_entry(), _pair_entry()])
        calls, error = _seed_all_calls(modules=[module], pending=0)
        self.assertIsNone(error)
        self.assertEqual(
            self._merged(calls),
            ["ref_icd10_cm", "ref_cpt_hcpcs", "ref_carc", *self.MODULE_TABLES],
        )

    def test_modules_seed_in_their_registered_order(self):
        first = _module("fake_b", [_pair_entry()])
        second = _module("fake_a", [_rule_entry()])
        calls, error = _seed_all_calls(modules=[first, second])
        self.assertIsNone(error)
        self.assertEqual(
            self._merged(calls)[-2:], ["ref_test_code_pair", "ref_test_unit_rule"]
        )


# =============================================================================
# ehr_reference_content's three tables
# =============================================================================

EHR_TABLES = ("ref_charge_master", "ref_loinc", "ref_rxnorm")
# The CD log lines (_warehouse_sql prints "  $ <label>", then "    ok").
EHR_MERGE_LABELS = (
    "MERGE 25 chargemaster rows (writes only changes)",
    "MERGE 19 LOINC rows (writes only changes)",
    "MERGE 19 RxNorm rows (writes only changes)",
)


class TestTheEhrReferenceTablesAreSeeded(unittest.TestCase):
    """The seed writes ehr_reference_content's 3 tables, first among the
    content modules: one DDL, then one MERGE line, per table."""

    def test_the_module_is_registered_first(self):
        self.assertIs(seed.SEED_CONTENT_MODULES[0], ehr_reference_content)
        names = [e["name"] for e in seed.seed_tables()]
        self.assertEqual(names[4:7], list(EHR_TABLES))
        self.assertEqual(len(names), len(set(names)))

    def test_seed_all_logs_one_merge_line_per_table(self):
        calls, error = _seed_all_calls(modules=seed.SEED_CONTENT_MODULES)
        self.assertIsNone(error)
        labels = [label for kind, _sql, label in calls if kind == "execute"]
        carc = labels.index(
            f"MERGE {len(seed.CARC_RULES)} CARC coding rules (writes only changes)"
        )
        at = []
        for name, label in zip(EHR_TABLES, EHR_MERGE_LABELS):
            with self.subTest(table=name):
                self.assertEqual(labels.count(label), 1)
                i = labels.index(label)
                self.assertEqual(labels[i - 1], f"CREATE IF NOT EXISTS {name}")
                at.append(i)
        self.assertEqual(at, sorted(at), "not in module order")
        self.assertLess(carc, at[0], "a module table seeded before the built-ins")

    def test_every_merge_owns_its_table(self):
        for entry in ehr_reference_content.SEED_TABLES:
            with self.subTest(table=entry["name"]):
                sql = seed.merge_sql(entry, "c", "s")
                self.assertTrue(sql.startswith(f"MERGE INTO c.s.{entry['name']} AS t"))
                self.assertIn("WHEN NOT MATCHED BY SOURCE THEN DELETE", sql)
                self.assertNotIn("OVERWRITE", sql)


@unittest.skipUnless(_HAS_DUCKDB, "sqlglot / duckdb not installed")
class TestTheEhrReferenceMergesAreChangeOnly(unittest.TestCase):
    """Each of the 3 MERGEs, run through the DuckDB harness, writes every
    row once, nothing on a rerun and one row for one edit; the values read
    back as written; and the pending count agrees with what it touched."""

    def _merge(self, con, entry) -> int:
        run = TestKeyedMergeExecution._run
        pending = run(con, seed.pending_changes_sql(entry, "c", "s"))
        touched = run(con, seed.merge_sql(entry, "c", "s"))
        self.assertEqual(pending, touched, f"{entry['name']}: pending != touched")
        return touched

    @staticmethod
    def _edited(value):
        if isinstance(value, Decimal):
            return value + Decimal("1.00")
        return f"{value} (revised)"

    def test_each_table_reseeds_change_only(self):
        for entry in ehr_reference_content.SEED_TABLES:
            name, rows = entry["name"], entry["rows"]
            with self.subTest(table=name):
                con = TestKeyedMergeExecution._con(entry["ddl"])
                self.assertEqual(self._merge(con, entry), len(rows))
                self.assertEqual(self._merge(con, entry), 0, "rows rewritten")
                got = con.execute(f"SELECT * FROM {name} ORDER BY 1").fetchall()
                self.assertEqual(got, sorted(rows, key=lambda r: r[0]))
                first = (rows[0][0], self._edited(rows[0][1]), *rows[0][2:])
                edited = dict(entry, rows=[first, *rows[1:]])
                self.assertEqual(self._merge(con, edited), 1)
                self.assertEqual(self._merge(con, edited), 0)
                self.assertEqual(self._merge(con, entry), 1, "edit not reverted")


if __name__ == "__main__":
    unittest.main()
