"""The denials RCA reader objects.

scripts/denials_rca_sql.py holds the DDL, and create_denials_rca_layer.py runs
it after the ensure step. Four layers:

1. **Statements.** Seven reader objects, each CREATE OR REPLACE VIEW followed
   at once by its GRANT SELECT to `account users`, with the CD log labels.
   Identifiers are checked, the templates are format-safe and
   their comments apostrophe-free.
2. **Metric view definitions.** The YAML parses, has exactly the fields and
   measures listed for it, and every column it names exists in its fact.
3. **Measure formulas over fixtures.** Each measure expression runs
   (sqlglot -> DuckDB) over a hand-built fact with the view's filter, and
   equals the value worked out by hand: denial rates by lines, claims and
   dollars, first-pass yield, overturn rate with open denials excluded,
   write-off rate, days to resolve, and the appeal rates over decided appeals.
4. **The views over the real feed.** S1b's pipeline SQL runs in DuckDB (the
   harness of test_denials_pipeline_sql.py), then the dims, the secure views
   and every measure run over it: the secure views carry claim_ref and no
   withheld column, keep service_date, and join line to
   appeal on (claim_ref, line_number).

    python3 -m pytest scripts/tests/test_denials_metric_views.py
"""

from __future__ import annotations

import importlib.util
import re
import sys
import unittest
from datetime import date
from pathlib import Path
from unittest import mock

import yaml

REPO = Path(__file__).resolve().parents[2]
for _p in (REPO / "scripts", REPO / "synthetic_data", Path(__file__).resolve().parent):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import create_denials_rca_layer as LAYER  # noqa: E402
import denials_rca_sql as SQL  # noqa: E402
import seed_reference_data as SEED  # noqa: E402
from docgen import REAL_INSURER_PATTERN  # noqa: E402

_HAVE_SQLGLOT = importlib.util.find_spec("sqlglot") is not None
_HAVE_DUCKDB = _HAVE_SQLGLOT and importlib.util.find_spec("duckdb") is not None
if _HAVE_DUCKDB:
    import test_denials_pipeline_sql as FEED  # noqa: E402 - S1b's DuckDB harness

needs_duckdb = unittest.skipUnless(_HAVE_DUCKDB, "sqlglot and duckdb not installed")

# The fields, in order.
CLAIM_FIELDS = [
    "remit_date",
    "remit_week",
    "remit_month",
    "remit_quarter",
    "remit_year",
    "service_month",
    "payer",
    "plan_type",
    "department",
    "service_line",
    "place_of_service",
    "procedure",
    "cpt_code",
    "rendering_provider",
    "carc_code",
    "carc_label",
    "group_code",
    "rarc_code",
    "denial_category",
    "root_cause_group",
    "cycle_stage",
    "controllability",
    "prior_auth_status",
    "final_status",
    "recommended_action",
    "policy_id",
    "source_system",
]
CLAIM_MEASURES = [
    "claim_line_count",
    "claim_count",
    "billed_amount",
    "denied_line_count",
    "denied_claim_count",
    "denial_rate_pct",
    "claim_denial_rate_pct",
    "denied_billed_amount",
    "denial_rate_usd_pct",
    "denied_expected_amount",
    "first_pass_claim_count",
    "first_pass_yield_pct",
    "resolved_denial_count",
    "recovered_denial_count",
    "denial_overturn_rate_pct",
    "recovered_amount",
    "written_off_amount",
    "write_off_rate_usd_pct",
    "transferred_to_patient_amount",
    "open_denial_count",
    "open_at_risk_amount",
    "avg_days_to_resolve",
    "median_days_to_resolve",
    "controllable_denied_billed_amount",
    "controllable_share_usd_pct",
    "avg_adjudication_days",
]
APPEAL_FIELDS = [
    "filed_month",
    "decision_month",
    "decision_quarter",
    "payer",
    "plan_type",
    "service_line",
    "department",
    "procedure",
    "carc_code",
    "carc_label",
    "root_cause_group",
    "appeal_level",
    "appeal_outcome",
    "evidence_type",
]
APPEAL_MEASURES = [
    "appeal_count",
    "decided_appeal_count",
    "overturned_appeal_count",
    "appeal_overturn_rate_pct",
    "appealed_amount",
    "appeal_recovered_amount",
    "appeal_recovery_rate_usd_pct",
    "avg_days_to_decision",
    "median_days_to_decision",
    "pending_appeal_count",
]
DIM_COLUMNS = {
    "dim_denial_reason": [
        "carc_code",
        "carc_label",
        "carc_description",
        "denial_category",
        "root_cause_group",
        "cycle_stage",
        "controllability",
        "is_denial",
        "appealable",
        "correctable",
        "evidence_needed",
        "typical_rarc_code",
        "typical_rarc_description",
        "owner_function",
        "default_action",
        "prevention_tip",
    ],
    "dim_payer_plan": [
        "plan_id",
        "payer",
        "payer_id",
        "plan_type",
        "plan_name",
        "timely_filing_days",
        "appeal_window_days",
        "corrected_claim_window_days",
    ],
    "dim_payer_policy": [
        "policy_id",
        "payer",
        "policy_type",
        "title",
        "citation_label",
        "effective_date",
        "related_codes",
    ],
}
SEVEN = [
    "dim_denial_reason",
    "dim_payer_plan",
    "dim_payer_policy",
    "fact_claim_line_secure",
    "fact_denial_appeal_secure",
    "claim_denial_metrics",
    "denial_appeal_metrics",
]
DDL = {name: ddl for name, _kind, ddl in SQL.READER_OBJECTS}


def _yaml(name: str) -> dict:
    return yaml.safe_load(
        SQL.metric_view_yaml(DDL[name]).format(catalog="cat", schema="sch")
    )


def _exprs(name: str, section: str) -> dict[str, str]:
    return {f["name"]: str(f["expr"]) for f in _yaml(name)[section]}


def _columns_in(expr: str) -> set[str]:
    import sqlglot
    from sqlglot import exp

    tree = sqlglot.parse_one(expr, read="databricks")
    return {c.name for c in tree.find_all(exp.Column)}


def _duck(sql: str) -> str:
    import sqlglot

    (out,) = sqlglot.transpile(sql, read="databricks", write="duckdb")
    return out


def _local(ddl: str) -> str:
    """A view's SELECT for DuckDB: the catalog and schema prefix dropped."""
    return SQL.view_body(ddl.format(catalog="cat", schema="sch")).replace(
        "cat.sch.", ""
    )


# The non-member branch of governance_layer's mask_identifier
# (create_governance_layer.py MASK_IDENTIFIER_DDL).
MASK_MACRO = (
    "CREATE MACRO mask_identifier(identifier) AS CASE WHEN identifier IS NULL "
    "THEN NULL ELSE concat('ID-', substr(sha256(identifier), 1, 12)) END"
)


def _measure(con, view: str, name: str, table: str, group_by: str = ""):
    """Evaluate one measure's expression over `table` with the view's filter.

    With `group_by`, returns {group key tuple: value}.
    """
    spec = _yaml(view)
    expr = _exprs(view, "measures")[name]
    where = f" WHERE {spec['filter']}" if spec.get("filter") else ""
    if group_by:
        sql = f"SELECT {group_by}, {expr} AS m FROM {table}{where} GROUP BY {group_by}"
        return {tuple(r[:-1]): r[-1] for r in con.execute(_duck(sql)).fetchall()}
    return con.execute(_duck(f"SELECT {expr} AS m FROM {table}{where}")).fetchone()[0]


# =============================================================================
# 1. Statements
# =============================================================================


class TestTheStatements(unittest.TestCase):
    def test_seven_views_each_created_then_granted_to_account_users(self):
        stmts = SQL.reader_statements("cat", "lakercm_dev")
        self.assertEqual(list(SQL.READER_VIEWS), SEVEN)
        expected = []
        for name in SEVEN:
            expected += [
                f"CREATE OR REPLACE VIEW {name}",
                f"GRANT SELECT ON {name} TO account users",
            ]
        self.assertEqual([label for label, _ in stmts], expected)
        for i, name in enumerate(SEVEN):
            create, grant = stmts[2 * i][1], stmts[2 * i + 1][1]
            with self.subTest(view=name):
                self.assertTrue(
                    create.startswith(f"CREATE OR REPLACE VIEW cat.lakercm_dev.{name}")
                )
                self.assertEqual(
                    grant,
                    f"GRANT SELECT ON VIEW cat.lakercm_dev.{name} TO `account users`",
                )

    def test_identifiers_are_checked(self):
        for catalog, schema in (("cat", "s;"), ("c a", "s"), ("", "s"), ("c", "")):
            with self.subTest(catalog=catalog, schema=schema):
                with self.assertRaises(ValueError):
                    SQL.reader_statements(catalog, schema)

    def test_templates_are_format_safe_and_comments_apostrophe_free(self):
        for name, ddl in DDL.items():
            text = ddl.format(catalog="cat", schema="sch")
            with self.subTest(view=name):
                self.assertNotRegex(text, r"[{}\\]")
                self.assertEqual(text.count("'") % 2, 0)
                comments = re.findall(r"COMMENT '([^']*)'", text)
                for comment in comments:
                    self.assertGreater(len(comment), 20)
                if name in SQL.METRIC_VIEWS:
                    spec = _yaml(name)
                    comments = [spec["comment"]]
                    comments += [f["comment"] for f in spec["fields"]]
                    comments += [m["comment"] for m in spec["measures"]]
                for comment in comments:
                    self.assertNotIn("'", comment)
                    self.assertNotIn('"', comment)

    def test_no_real_insurer_or_payer_literal(self):
        source = (REPO / "scripts" / "denials_rca_sql.py").read_text()
        self.assertIsNone(REAL_INSURER_PATTERN.search(source))
        for payer in ("Veridane", "Solvara", "Kestrel", "Oakhollow", "Silver Harbor"):
            self.assertNotIn(payer, source)

    def test_the_layer_runs_them_in_order_through_execute(self):
        with mock.patch.object(LAYER, "execute") as execute:
            LAYER.create_reader_objects("w", "wh", "cat", "sch")
        self.assertEqual(
            [c.args for c in execute.call_args_list],
            [("w", "wh", s, label) for label, s in SQL.reader_statements("cat", "sch")],
        )

    def test_the_cd_log_shows_each_create_then_its_grant(self):
        printed = []

        def execute(w, wh_id, statement, label):
            printed.append(f"  $ {label}")  # _warehouse_sql.execute's line

        with mock.patch.object(LAYER, "execute", execute):
            LAYER.create_reader_objects("w", "wh", "cat", "sch")
        self.assertEqual(len(printed), 14)
        self.assertEqual(printed[0], "  $ CREATE OR REPLACE VIEW dim_denial_reason")
        self.assertEqual(
            printed[-1], "  $ GRANT SELECT ON denial_appeal_metrics TO account users"
        )

    def test_secure_view_column_lists_match_their_select_lists(self):
        for name, columns in (
            ("fact_claim_line_secure", SQL.CLAIM_LINE_SECURE_COLUMNS),
            ("fact_denial_appeal_secure", SQL.APPEAL_SECURE_COLUMNS),
        ):
            ddl = DDL[name]
            header = ddl.split("(\n", 1)[1].split("\n)\nCOMMENT", 1)[0]
            names = [line.split()[0].rstrip(",") for line in header.splitlines()]
            selected = [
                line.strip().rstrip(",").split()[-1]
                for line in SQL.view_body(ddl).splitlines()[1:-1]
            ]
            with self.subTest(view=name):
                self.assertEqual(names, ["claim_ref", *columns])
                self.assertEqual(selected, ["claim_ref", *columns])
                self.assertIn(
                    "{catalog}.{schema}.mask_identifier(claim_id) AS claim_ref", ddl
                )
                # claim_id is read only inside the mask.
                self.assertEqual(len(re.findall(r"\bclaim_id\b", ddl)), 1)


# =============================================================================
# 2. Metric view definitions
# =============================================================================


class TestMetricViewDefinitions(unittest.TestCase):
    def test_claim_denial_metrics_shape(self):
        spec = _yaml("claim_denial_metrics")
        self.assertEqual(str(spec["version"]), "1.1")
        self.assertEqual(spec["source"], "cat.sch.fact_claim_line")
        self.assertEqual(spec["filter"], "is_adjudicated")
        self.assertEqual([f["name"] for f in spec["fields"]], CLAIM_FIELDS)
        self.assertEqual([m["name"] for m in spec["measures"]], CLAIM_MEASURES)

    def test_denial_appeal_metrics_shape(self):
        spec = _yaml("denial_appeal_metrics")
        self.assertEqual(str(spec["version"]), "1.1")
        self.assertEqual(spec["source"], "cat.sch.fact_denial_appeal")
        self.assertNotIn("filter", spec)
        self.assertEqual([f["name"] for f in spec["fields"]], APPEAL_FIELDS)
        self.assertEqual([m["name"] for m in spec["measures"]], APPEAL_MEASURES)

    def test_every_entry_has_a_comment_and_measures_aggregate(self):
        for view in SQL.METRIC_VIEWS:
            spec = _yaml(view)
            for f in spec["fields"]:
                with self.subTest(view=view, field=f["name"]):
                    self.assertTrue(f["comment"].strip())
                    self.assertNotRegex(
                        str(f["expr"]), r"(?i)\b(count|sum|avg|median)\s*\("
                    )
            for m in spec["measures"]:
                with self.subTest(view=view, measure=m["name"]):
                    self.assertTrue(m["comment"].strip())
                    self.assertRegex(
                        str(m["expr"]), r"(?i)\b(count|count_if|sum|avg|median)\s*\("
                    )
                    self.assertNotRegex(str(m["expr"]), r"(?i)\bmeasure\s*\(")

    def test_the_two_overturn_rates_are_41_appendix_a_s(self):
        m = _exprs("claim_denial_metrics", "measures")
        self.assertEqual(
            " ".join(m["denial_overturn_rate_pct"].split()),
            "ROUND(100.0 * COUNT_IF(is_recovered) / "
            "NULLIF(COUNT_IF(is_initially_denied AND NOT is_open_denial), 0), 1)",
        )
        a = _exprs("denial_appeal_metrics", "measures")
        self.assertEqual(
            a["appeal_overturn_rate_pct"],
            "ROUND(100.0 * COUNT_IF(appeal_outcome = 'overturned') / "
            "NULLIF(COUNT_IF(is_decided), 0), 1)",
        )

    @unittest.skipUnless(_HAVE_SQLGLOT, "sqlglot not installed")
    def test_claim_id_is_only_counted(self):
        # Dimensions never name it; measures only count it (distinct).
        for view in SQL.METRIC_VIEWS:
            for name, expr in _exprs(view, "fields").items():
                self.assertNotIn("claim_id", _columns_in(expr), name)
            for name, expr in _exprs(view, "measures").items():
                if "claim_id" in _columns_in(expr):
                    self.assertRegex(expr, r"COUNT\(DISTINCT ", name)


# =============================================================================
# 3. Measure formulas over fixtures
# =============================================================================

# One fact_claim_line per row. C5 is still pending, so the view's filter drops
# it; C4L1 is an open denial, so the overturn and resolve measures leave it out.
CLAIM_FIXTURE_COLUMNS = (
    "claim_id",
    "line_number",
    "is_adjudicated",
    "is_initially_denied",
    "billed_amount",
    "denied_billed_amount",
    "denied_expected_amount",
    "claim_first_pass_paid",
    "is_open_denial",
    "is_recovered",
    "recovered_amount",
    "written_off_amount",
    "transferred_to_patient_amount",
    "open_at_risk_amount",
    "days_to_resolve",
    "controllability",
    "adjudication_lag_days",
)
CLAIM_FIXTURE = [
    ("C1", 1, True, False, 100, 0, 0, True, False, False, 0, 0, 0, 0, 0, None, 10),
    ("C1", 2, True, False, 200, 0, 0, True, False, False, 0, 0, 0, 0, 0, None, 20),
    ("C2", 1, True, True, 300, 300, 150, False, False, True, 150, 0, 0, 0, 30, "controllable", 14),
    ("C2", 2, True, False, 100, 0, 0, False, False, False, 0, 0, 0, 0, 0, None, 14),
    ("C3", 1, True, True, 400, 400, 240, False, False, False, 0, 240, 0, 0, 60, "uncontrollable", 30),
    ("C4", 1, True, True, 500, 500, 250, False, True, False, 0, 0, 0, 250, None, "controllable", 16),
    ("C4", 2, True, True, 50, 50, 40, False, False, False, 0, 0, 40, 0, 5, "partially_controllable", 16),
    ("C5", 1, False, False, 1000, 0, 0, False, False, False, 0, 0, 0, 0, None, None, None),
]  # fmt: skip
CLAIM_EXPECTED = {
    "claim_line_count": 7,  # C5 filtered out
    "claim_count": 4,
    "billed_amount": 1650,
    "denied_line_count": 4,
    "denied_claim_count": 3,
    "denial_rate_pct": 57.1,  # 4 / 7
    "claim_denial_rate_pct": 75.0,  # 3 / 4
    "denied_billed_amount": 1250,
    "denial_rate_usd_pct": 75.8,  # 1250 / 1650
    "denied_expected_amount": 680,
    "first_pass_claim_count": 1,
    "first_pass_yield_pct": 25.0,  # C1 / 4
    "resolved_denial_count": 3,
    "recovered_denial_count": 1,
    "denial_overturn_rate_pct": 33.3,  # 1 / 3 resolved; 25.0 if the open one counted
    "recovered_amount": 150,
    "written_off_amount": 240,
    "write_off_rate_usd_pct": 35.3,  # 240 / 680
    "transferred_to_patient_amount": 40,
    "open_denial_count": 1,
    "open_at_risk_amount": 250,
    "avg_days_to_resolve": 31.7,  # (30 + 60 + 5) / 3
    "median_days_to_resolve": 30,
    "controllable_denied_billed_amount": 800,  # 300 + 500; partially_controllable is not
    "controllable_share_usd_pct": 64.0,  # 800 / 1250
    "avg_adjudication_days": 17.1,  # 120 / 7
}

APPEAL_FIXTURE_COLUMNS = (
    "payer",
    "appeal_outcome",
    "is_decided",
    "appealed_amount",
    "recovered_amount",
    "days_to_decision",
)
APPEAL_FIXTURE = [
    ("P1", "overturned", True, 300, 300, 20),
    ("P1", "upheld", True, 400, 0, 40),
    ("P2", "pending", False, 500, 0, None),
    ("P2", "overturned", True, 100, 100, 30),
]
APPEAL_EXPECTED = {
    "appeal_count": 4,
    "decided_appeal_count": 3,
    "overturned_appeal_count": 2,
    "appeal_overturn_rate_pct": 66.7,  # 2 / 3 decided; 50.0 if pending counted
    "appealed_amount": 1300,
    "appeal_recovered_amount": 400,
    "appeal_recovery_rate_usd_pct": 50.0,  # 400 / 800 decided; 30.8 over all
    "avg_days_to_decision": 30.0,
    "median_days_to_decision": 30,
    "pending_appeal_count": 1,
}


def _fixture_type(column: str) -> str:
    """The gold SQL's type for a fixture column (DuckDB spelling)."""
    if column in ("claim_id", "controllability", "payer", "appeal_outcome"):
        return "VARCHAR"
    if column.startswith("is_") or column == "claim_first_pass_paid":
        return "BOOLEAN"
    if column.endswith("_amount"):
        return "DECIMAL(12, 2)"
    return "INTEGER"


def _fixture_con():
    import duckdb

    con = duckdb.connect()

    def table(name, columns, rows):
        cols = ", ".join(f"{c} {_fixture_type(c)}" for c in columns)
        con.execute(f"CREATE TABLE {name} ({cols})")
        marks = ", ".join("?" for _ in columns)
        con.executemany(f"INSERT INTO {name} VALUES ({marks})", rows)

    table("claim_fixture", CLAIM_FIXTURE_COLUMNS, CLAIM_FIXTURE)
    table("appeal_fixture", APPEAL_FIXTURE_COLUMNS, APPEAL_FIXTURE)
    return con


@needs_duckdb
class TestMeasureFormulas(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.con = _fixture_con()

    def test_every_claim_measure_has_a_worked_value(self):
        self.assertEqual(list(CLAIM_EXPECTED), CLAIM_MEASURES)
        self.assertEqual(list(APPEAL_EXPECTED), APPEAL_MEASURES)

    def test_claim_denial_metrics(self):
        for name, want in CLAIM_EXPECTED.items():
            with self.subTest(measure=name):
                got = _measure(self.con, "claim_denial_metrics", name, "claim_fixture")
                self.assertAlmostEqual(float(got), want, places=6)

    def test_denial_appeal_metrics(self):
        for name, want in APPEAL_EXPECTED.items():
            with self.subTest(measure=name):
                got = _measure(
                    self.con, "denial_appeal_metrics", name, "appeal_fixture"
                )
                self.assertAlmostEqual(float(got), want, places=6)

    def test_rates_by_a_dimension(self):
        got = _measure(
            self.con,
            "denial_appeal_metrics",
            "appeal_overturn_rate_pct",
            "appeal_fixture",
            group_by="payer",
        )
        self.assertEqual(
            {k: float(v) for k, v in got.items()}, {("P1",): 50.0, ("P2",): 100.0}
        )

    def test_empty_denominators_give_null_not_an_error(self):
        self.con.execute(
            "CREATE OR REPLACE TABLE no_denials AS SELECT * FROM claim_fixture "
            "WHERE NOT is_initially_denied"
        )
        for name in (
            "denial_overturn_rate_pct",
            "write_off_rate_usd_pct",
            "controllable_share_usd_pct",
        ):
            with self.subTest(measure=name):
                self.assertIsNone(
                    _measure(self.con, "claim_denial_metrics", name, "no_denials")
                )


# =============================================================================
# 4. The views over the real feed (S1b's pipeline SQL in DuckDB)
# =============================================================================


def _columns(con, table: str) -> list[str]:
    return [r[0] for r in con.execute(f"DESCRIBE {table}").fetchall()]


@needs_duckdb
class TestTheViewsOverTheFeed(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.con = FEED._pipeline()
        cls.con.execute(MASK_MACRO)
        for name, kind, ddl in SQL.READER_OBJECTS:
            if kind != "metric":
                cls.con.execute(
                    f"CREATE OR REPLACE VIEW {name} AS {_duck(_local(ddl))}"
                )

    def test_the_secure_columns_are_the_fact_s_minus_the_withheld_ones(self):
        line = _columns(self.con, "fact_claim_line")
        self.assertEqual(
            list(SQL.CLAIM_LINE_SECURE_COLUMNS),
            [c for c in line if c not in SQL.WITHHELD_COLUMNS],
        )
        self.assertLessEqual(set(SQL.WITHHELD_COLUMNS), set(line))
        appeal = _columns(self.con, "fact_denial_appeal")
        self.assertEqual(
            list(SQL.APPEAL_SECURE_COLUMNS), [c for c in appeal if c != "claim_id"]
        )

    def test_r9_describe_has_service_date_and_no_raw_id(self):
        cols = _columns(self.con, "fact_claim_line_secure")
        self.assertEqual(cols, ["claim_ref", *SQL.CLAIM_LINE_SECURE_COLUMNS])
        self.assertIn("service_date", cols)
        self.assertIn("service_month", cols)
        for banned in ("claim_id", "patient_token", "encounter_id", "provider_key"):
            self.assertNotIn(banned, cols)
        appeal = _columns(self.con, "fact_denial_appeal_secure")
        self.assertEqual(appeal[0], "claim_ref")
        self.assertNotIn("claim_id", appeal)

    def _seeded(self, table: str) -> list[dict]:
        (entry,) = [e for e in SEED.seed_tables() if e["name"] == table]
        names = [c for c, _t in entry["columns"]]
        return [dict(zip(names, row)) for row in entry["rows"]]

    def test_dim_denial_reason_values_are_the_seeded_rows(self):
        carc = {r["code"]: r for r in self._seeded("ref_carc")}
        rca = {r["carc_code"]: r for r in self._seeded("ref_carc_rca")}
        rarc = {r["code"]: r["description"] for r in self._seeded("ref_rarc")}
        copied = (
            "root_cause_group",
            "cycle_stage",
            "controllability",
            "is_denial",
            "appealable",
            "correctable",
            "evidence_needed",
            "owner_function",
            "default_action",
            "prevention_tip",
        )
        for row in FEED._rows(self.con, "SELECT * FROM dim_denial_reason"):
            code, r = row["carc_code"], rca[row["carc_code"]]
            want = {c: r[c] for c in copied}
            want["carc_description"] = carc[code]["description"]
            want["denial_category"] = carc[code]["denial_category"]
            want["typical_rarc_code"] = r["default_rarc_code"]
            want["typical_rarc_description"] = rarc.get(r["default_rarc_code"])
            with self.subTest(carc=code):
                self.assertEqual({k: row[k] for k in want}, want)

    def test_dim_payer_plan_windows_are_the_payer_s(self):
        profile = {r["payer_id"]: r for r in self._seeded("ref_claim_payer_profile")}
        terms = {r["payer_id"]: r for r in self._seeded("ref_payer_claim_terms")}
        plans = {r["plan_id"]: r for r in self._seeded("ref_claim_plan")}
        rows = FEED._rows(self.con, "SELECT * FROM dim_payer_plan")
        self.assertEqual(sorted(r["plan_id"] for r in rows), sorted(plans))
        for row in rows:
            plan = plans[row["plan_id"]]
            want = {c: plan[c] for c in ("payer", "payer_id", "plan_type", "plan_name")}
            want["timely_filing_days"] = profile[plan["payer_id"]]["timely_filing_days"]
            for c in ("appeal_window_days", "corrected_claim_window_days"):
                want[c] = terms[plan["payer_id"]][c]
            with self.subTest(plan=row["plan_id"]):
                self.assertEqual({k: row[k] for k in want}, want)

    def test_dim_payer_policy_is_the_seeded_rows_without_the_text(self):
        seeded = {r["policy_id"]: r for r in self._seeded("ref_payer_policy")}
        rows = FEED._rows(self.con, "SELECT * FROM dim_payer_policy")
        self.assertEqual(sorted(r["policy_id"] for r in rows), sorted(seeded))
        for row in rows:
            want = {k: v for k, v in seeded[row["policy_id"]].items() if k != "content"}
            with self.subTest(policy=row["policy_id"]):
                self.assertEqual(
                    {k: str(row[k]) for k in want}, {k: str(v) for k, v in want.items()}
                )

    def test_claim_refs_are_pseudonyms_for_a_non_member(self):
        for view, fact in (
            ("fact_claim_line_secure", "fact_claim_line"),
            ("fact_denial_appeal_secure", "fact_denial_appeal"),
        ):
            total, pseudo, raw = self.con.execute(
                f"SELECT count(*), count_if(regexp_full_match(claim_ref, 'ID-[0-9a-f]{{12}}')), "
                f"count_if(claim_ref LIKE 'SYN-%') FROM {view}"
            ).fetchone()
            with self.subTest(view=view):
                (n,) = self.con.execute(f"SELECT count(*) FROM {fact}").fetchone()
                self.assertGreater(n, 0)
                self.assertEqual((total, pseudo, raw), (n, n, 0))

    def test_appeals_join_exactly_one_secure_line(self):
        dupes, orphans = self.con.execute(
            "SELECT (SELECT count(*) FROM (SELECT claim_ref, line_number FROM fact_claim_line_secure "
            "GROUP BY ALL HAVING count(*) > 1)), "
            "(SELECT count(*) FROM fact_denial_appeal_secure a LEFT JOIN fact_claim_line_secure l "
            "ON l.claim_ref = a.claim_ref AND l.line_number = a.line_number WHERE l.claim_ref IS NULL)"
        ).fetchone()
        self.assertEqual((dupes, orphans), (0, 0))

    def test_dim_columns_are_41_s(self):
        for name, cols in DIM_COLUMNS.items():
            with self.subTest(view=name):
                self.assertEqual(_columns(self.con, name), cols)
        self.assertNotIn("content", _columns(self.con, "dim_payer_policy"))

    def test_dim_denial_reason_has_one_row_per_carc(self):
        rows = FEED._rows(self.con, "SELECT * FROM dim_denial_reason")
        carcs = [r[0] for r in self.con.execute("SELECT code FROM ref_carc").fetchall()]
        self.assertEqual(sorted(r["carc_code"] for r in rows), sorted(carcs))
        self.assertEqual(len(rows), 22)
        not_denials = {r["carc_code"] for r in rows if not r["is_denial"]}
        self.assertEqual(not_denials, {"1", "2", "3", "45"})
        for r in rows:
            with self.subTest(carc=r["carc_code"]):
                if r["is_denial"]:
                    self.assertTrue(r["root_cause_group"] and r["controllability"])
                if r["typical_rarc_code"]:
                    self.assertTrue(r["typical_rarc_description"])

    def test_the_dim_label_is_the_fact_s_label_on_every_denied_line(self):
        (mismatch,) = self.con.execute(
            "SELECT count(*) FROM fact_claim_line f JOIN dim_denial_reason d ON d.carc_code = f.carc_code "
            "WHERE f.is_initially_denied AND f.carc_label <> d.carc_label"
        ).fetchone()
        self.assertEqual(mismatch, 0)

    def test_every_plan_and_policy_on_a_line_is_in_its_dim(self):
        plans, policies, windows = self.con.execute(
            "SELECT (SELECT count(*) FROM dim_payer_plan), (SELECT count(*) FROM dim_payer_policy), "
            "(SELECT count(*) FROM dim_payer_plan WHERE timely_filing_days IS NULL "
            "OR appeal_window_days IS NULL OR corrected_claim_window_days IS NULL)"
        ).fetchone()
        self.assertEqual((plans, policies, windows), (15, 15, 0))
        orphans = self.con.execute(
            "SELECT count_if(p.plan_id IS NULL), count_if(f.policy_id IS NOT NULL AND q.policy_id IS NULL) "
            "FROM fact_claim_line f LEFT JOIN dim_payer_plan p ON p.plan_id = f.plan_id "
            "LEFT JOIN dim_payer_policy q ON q.policy_id = f.policy_id"
        ).fetchone()
        self.assertEqual(orphans, (0, 0))

    def test_every_metric_view_column_exists_in_its_fact(self):
        for view, fact in (
            ("claim_denial_metrics", "fact_claim_line"),
            ("denial_appeal_metrics", "fact_denial_appeal"),
        ):
            have = set(_columns(self.con, fact))
            spec = _yaml(view)
            used = set()
            for entry in spec["fields"] + spec["measures"]:
                used |= _columns_in(str(entry["expr"]))
            used |= _columns_in(spec.get("filter", "TRUE"))
            with self.subTest(view=view):
                self.assertEqual(used - have, set())

    def test_every_measure_runs_by_payer_and_month(self):
        for view, fact, month in (
            ("claim_denial_metrics", "fact_claim_line", "remit_month"),
            ("denial_appeal_metrics", "fact_denial_appeal", "filed_month"),
        ):
            for name, expr in _exprs(view, "measures").items():
                with self.subTest(view=view, measure=name):
                    got = _measure(
                        self.con, view, name, fact, group_by=f"payer, {month}"
                    )
                    self.assertGreater(len(got), 5 * 6)
                    if name.endswith("_pct"):
                        values = [float(v) for v in got.values() if v is not None]
                        self.assertTrue(values)
                        self.assertTrue(all(0 <= v <= 100 for v in values), name)

    def test_line_rates_by_payer_match_the_rows(self):
        got = _measure(
            self.con,
            "claim_denial_metrics",
            "denial_rate_pct",
            "fact_claim_line",
            "payer",
        )
        rows = FEED._rows(
            self.con,
            "SELECT payer, count(*) AS n, count_if(is_initially_denied) AS d "
            "FROM fact_claim_line WHERE is_adjudicated GROUP BY payer",
        )
        self.assertEqual(len(rows), 5)
        for r in rows:
            with self.subTest(payer=r["payer"]):
                self.assertAlmostEqual(
                    float(got[(r["payer"],)]),
                    round(100.0 * r["d"] / r["n"], 1),
                    places=6,
                )

    def test_no_reader_view_value_names_a_real_insurer(self):
        for name in ("dim_denial_reason", "dim_payer_plan", "dim_payer_policy"):
            for row in self.con.execute(f"SELECT * FROM {name}").fetchall():
                for value in row:
                    if isinstance(value, str):
                        self.assertIsNone(REAL_INSURER_PATTERN.search(value), value)

    def test_the_feed_clock_is_the_one_the_s1b_tests_use(self):
        (as_of,) = self.con.execute(
            "SELECT max(as_of_date) FROM fact_claim_line"
        ).fetchone()
        self.assertEqual(as_of, date.fromisoformat(FEED.CLOCK))


if __name__ == "__main__":
    unittest.main()
