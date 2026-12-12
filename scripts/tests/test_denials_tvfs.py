"""The five trusted denials functions.

scripts/denials_rca_sql.py holds the DDL; create_denials_rca_layer.py creates
each function and grants EXECUTE right after it. Each body runs here in
DuckDB, inlined by `inline_call` (the parameters become literals) and
transpiled by sqlglot, over hand-built facts and over S1b's real feed:

1. **Statements and rules.** Five CREATE + GRANT EXECUTE pairs with the CD log
   labels; the signatures; the rules (STRING dates
   through try_to_date, TRUSTED: comments with sample questions, no
   MEASURE(), ROW_NUMBER caps and no LIMIT, no parameter named like a fact
   column).
2. **The decomposition** (denial_change_drivers): the identity |volume + sum
   mix + sum rate - total| < 1e-9 for count and dollars, population and
   reason dimensions; parity with a pure-Python implementation of the
   formulas to 1e-6. Both run on the returned rows of the unchanged body,
   including a case where 4-place rounding would break the identity. Also: new
   and vanished segments, empty periods, the z-score sign and NULL cases, the
   segment_by fallback and a hand-worked example.
3. **denial_rca:** excess over the cell baseline, the payer x CARC fallback,
   the 90-day default baseline, the documentation shares, the row cap.
4. **emerging_denial_shifts:** each threshold, as_of_week and its default.
5. **The overturn pair:** the overturnable rule per action, expected recovery
   = at risk x rate with both fallbacks, the filters and the listing cap.
6. **Optional parameters:** NULL, 'NULL', 'null', '' and blanks give the
   default for every optional STRING parameter, and NULL does for every INT.
7. **Over the real feed:** the identity and parity for every segment_by and
   both measures, and the R5-R7 expectations.

    python3 -m pytest scripts/tests/test_denials_tvfs.py
"""

from __future__ import annotations

import importlib.util
import math
import re
import sys
import unittest
from collections import Counter, defaultdict
from datetime import date, datetime, timedelta
from decimal import Decimal
from pathlib import Path
from unittest import mock

REPO = Path(__file__).resolve().parents[2]
for _p in (REPO / "scripts", REPO / "synthetic_data", Path(__file__).resolve().parent):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import create_denials_rca_layer as LAYER  # noqa: E402
import denials_rca_sql as SQL  # noqa: E402
from payer_policy_content import FICTIONAL_PAYERS  # noqa: E402

_HAVE_SQLGLOT = importlib.util.find_spec("sqlglot") is not None
_HAVE_DUCKDB = _HAVE_SQLGLOT and importlib.util.find_spec("duckdb") is not None
if _HAVE_DUCKDB:
    import test_denials_metric_views as MV  # noqa: E402 - S2a's view helpers
    import test_denials_pipeline_sql as FEED  # noqa: E402 - S1b's DuckDB harness

needs_sqlglot = unittest.skipUnless(_HAVE_SQLGLOT, "sqlglot not installed")
needs_duckdb = unittest.skipUnless(_HAVE_DUCKDB, "sqlglot and duckdb not installed")

FIVE = [
    "denial_change_drivers",
    "denial_rca",
    "emerging_denial_shifts",
    "overturn_opportunity_summary",
    "overturnable_denials",
]

# The signatures: (name, type, DEFAULT text).
SIGNATURES = {
    "denial_change_drivers": [
        ("period_a_start", "STRING", None),
        ("period_a_end", "STRING", None),
        ("period_b_start", "STRING", None),
        ("period_b_end", "STRING", None),
        ("payer_filter", "STRING", "NULL"),
        ("segment_by", "STRING", "'service_line'"),
        ("measure", "STRING", "'count'"),
    ],
    "denial_rca": [
        ("start_date", "STRING", None),
        ("end_date", "STRING", None),
        ("payer_filter", "STRING", "NULL"),
        ("baseline_start", "STRING", "NULL"),
        ("baseline_end", "STRING", "NULL"),
        ("max_rows", "INT", "15"),
    ],
    "emerging_denial_shifts": [
        ("weeks_current", "INT", "2"),
        ("weeks_baseline", "INT", "12"),
        ("min_denials", "INT", "8"),
        ("as_of_week", "STRING", "NULL"),
    ],
    "overturn_opportunity_summary": [
        ("payer_filter", "STRING", "NULL"),
        ("start_date", "STRING", "NULL"),
        ("end_date", "STRING", "NULL"),
    ],
    "overturnable_denials": [
        ("payer_filter", "STRING", "NULL"),
        ("action_filter", "STRING", "NULL"),
        ("max_rows", "INT", "50"),
    ],
}

# Every column the signatures name (plus the ones the R6 check and the
# benchmarks read), which each function must return; the DDL may return more.
SPEC_COLUMNS = {
    "denial_change_drivers": [
        "dimension", "segment", "lines_a", "lines_b", "volume_a", "volume_b",
        "denials_a", "denials_b", "denial_rate_a_pct", "denial_rate_b_pct",
        "mix_effect", "rate_effect", "segment_effect", "z_score", "top_carc_b",
        "top_carc_share_pct", "volume_effect_total", "mix_effect_total",
        "rate_effect_total", "total_change",
    ],
    "denial_rca": [
        "driver_rank", "lines", "denials", "denial_rate_pct", "baseline_rate_pct",
        "expected_denials", "excess_denials", "excess_denied_billed_amount",
        "top_rarc_code", "root_cause_group", "cycle_stage", "controllability",
        "auth_missing_pct", "auth_on_file_pct", "notes_on_file_pct",
        "top_policy_id", "recommended_action", "payer", "service_line",
        "department", "procedure", "carc_code", "carc_label",
    ],
    "emerging_denial_shifts": [
        "segment_level", "segment", "baseline_rate_pct", "current_rate_pct",
        "rate_change_pts", "current_denials", "excess_denials",
        "current_denied_billed_amount", "top_carc", "is_emerging",
    ],
    "overturn_opportunity_summary": [
        "payer", "recommended_action", "evidence_on_file", "is_overturnable",
        "open_denials", "open_at_risk_amount", "historical_success_rate_pct",
        "expected_recovery_amount", "nearest_deadline", "median_days_to_deadline",
    ],
    "overturnable_denials": [
        "claim_ref", "line_number", "payer", "plan_type", "service_line",
        "procedure", "carc_label", "rarc_code", "denial_date", "appeal_deadline",
        "days_to_deadline", "recommended_action", "evidence_on_file",
        "denied_billed_amount", "open_at_risk_amount", "expected_recovery_amount",
    ],
}  # fmt: skip

SEGMENT_BY = {
    "service_line": "service_line",
    "department": "department",
    "procedure": "procedure",
    "provider": "rendering_provider",
    "place_of_service": "place_of_service",
    "plan_type": "plan_type",
    "payer": "payer",
    "carc": "carc_label",
    "root_cause_group": "root_cause_group",
}
REASON_DIMS = ("carc", "root_cause_group")
BLANKS = (None, "NULL", "null", " Null ", "", "   ")
FACT_COLUMNS = {"claim_id", "claim_ref", *SQL.CLAIM_LINE_SECURE_COLUMNS}
FACT_COLUMNS |= set(SQL.WITHHELD_COLUMNS)


def _ddl(name: str) -> str:
    return SQL.FUNCTION_DDL[name]


def _body(name: str) -> str:
    return SQL.function_body(_ddl(name).format(catalog="cat", schema="sch"))


def _default_value(sql_type: str, default: str):
    if default == "NULL":
        return None
    return int(default) if sql_type == "INT" else default.strip("'")


# =============================================================================
# 1. Statements and rules
# =============================================================================


class TestTheStatements(unittest.TestCase):
    def test_five_functions_each_created_then_granted_execute(self):
        stmts = SQL.function_statements("cat", "lakercm_dev")
        self.assertEqual(list(SQL.FUNCTION_NAMES), FIVE)
        expected = []
        for name in FIVE:
            expected += [
                f"CREATE OR REPLACE FUNCTION {name}",
                f"GRANT EXECUTE ON {name} TO account users",
            ]
        self.assertEqual([label for label, _ in stmts], expected)
        for i, name in enumerate(FIVE):
            create, grant = stmts[2 * i][1], stmts[2 * i + 1][1]
            with self.subTest(function=name):
                self.assertTrue(
                    create.startswith(
                        f"CREATE OR REPLACE FUNCTION cat.lakercm_dev.{name}(\n"
                    )
                )
                self.assertEqual(
                    grant,
                    f"GRANT EXECUTE ON FUNCTION cat.lakercm_dev.{name} TO `account users`",
                )

    def test_identifiers_are_checked(self):
        for catalog, schema in (("cat", "s;"), ("c a", "s"), ("", "s"), ("c", "")):
            with self.subTest(catalog=catalog, schema=schema):
                with self.assertRaises(ValueError):
                    SQL.function_statements(catalog, schema)
                with self.assertRaises(ValueError):
                    SQL.inline_call("denial_rca", catalog, schema, "2026-01-01", "x")

    def test_the_signatures_are_41_s(self):
        for name in FIVE:
            with self.subTest(function=name):
                self.assertEqual(SQL.function_params(_ddl(name)), SIGNATURES[name])

    def test_every_column_41_names_is_returned_and_types_are_spark_s(self):
        for name in FIVE:
            returned = SQL.function_returns(_ddl(name))
            names = [c for c, _t in returned]
            with self.subTest(function=name):
                self.assertEqual(len(names), len(set(names)))
                self.assertEqual(set(SPEC_COLUMNS[name]) - set(names), set())
                for _c, sql_type in returned:
                    self.assertRegex(
                        sql_type,
                        r"^(STRING|BIGINT|INT|DOUBLE|DATE|BOOLEAN|DECIMAL\(12,2\))$",
                    )

    def test_templates_are_format_safe_and_comments_follow_41_2_4(self):
        for name in FIVE:
            text = _ddl(name).format(catalog="cat", schema="sch")
            with self.subTest(function=name):
                self.assertNotRegex(text, r"[{}\\@\"]")
                self.assertEqual(text.count("'") % 2, 0)
                head = text.split("\nRETURN\n", 1)[0]
                (comment,) = re.findall(r"\n\)\nCOMMENT '([^']*)'$", head)
                self.assertTrue(comment.startswith("TRUSTED: certified "))
                self.assertIn("Answers questions like: ", comment)
                self.assertGreaterEqual(comment.count("?"), 3)
                lines = head.split("\n")[1:-1]
                described = [ln for ln in lines if re.match(r"^  \w+ ", ln)]
                self.assertEqual(
                    len(described),
                    len(SIGNATURES[name]) + len(SQL.function_returns(_ddl(name))),
                )
                for line in described:
                    self.assertRegex(line, r" COMMENT '[^']{12,}',?$")

    def test_the_payer_comment_names_the_five_fictional_payers(self):
        self.assertEqual(
            SQL.PAYER_NAMES_TEXT,
            ", ".join(FICTIONAL_PAYERS[:4]) + " or " + FICTIONAL_PAYERS[4],
        )
        for name in FIVE:
            for line in _ddl(name).splitlines():
                if line.startswith("  payer_filter "):
                    with self.subTest(function=name):
                        self.assertIn(SQL.PAYER_NAMES_TEXT, line)
                        self.assertIn("NULL means all payers", line)
        source = (REPO / "scripts" / "denials_rca_sql.py").read_text()
        for payer in FICTIONAL_PAYERS:
            self.assertNotIn(payer, source)

    def test_bodies_follow_the_trusted_function_rules(self):
        for name in FIVE:
            body = _body(name)
            with self.subTest(function=name):
                self.assertNotRegex(body, r"(?i)\bmeasure\s*\(")
                self.assertNotRegex(body, r"(?i)\blimit\b")
                self.assertNotRegex(body, r"--")
                self.assertNotRegex(
                    body, r"(?i)\b(current_date|current_timestamp|now)\b"
                )
                for param, sql_type, default in SQL.function_params(_ddl(name)):
                    uses = len(re.findall(rf"\b{param}\b", body))
                    self.assertGreater(uses, 0, param)
                    if param.endswith(("_start", "_end", "_date", "_week")):
                        # Read only through try_to_date: a bad date is NULL.
                        self.assertEqual(sql_type, "STRING", param)
                        self.assertEqual(body.count(f"try_to_date({param})"), uses)
                    if sql_type == "INT":
                        # Read only through coalesce with its own default.
                        self.assertEqual(
                            body.count(f"coalesce({param}, {default})"), uses
                        )
        for name in ("denial_rca", "overturnable_denials"):
            with self.subTest(cap=name):
                self.assertIn("ROW_NUMBER() OVER (ORDER BY", _body(name))
                self.assertRegex(_body(name), r"WHERE \w+\.rn <= p\.cap\n")

    def test_no_parameter_is_named_like_a_fact_column(self):
        # In a SQL function body a column of the same name wins over the
        # parameter, so a clash would silently ignore the argument.
        for name in FIVE:
            params = {p for p, _t, _d in SQL.function_params(_ddl(name))}
            with self.subTest(function=name):
                self.assertFalse(params & FACT_COLUMNS)

    @needs_sqlglot
    def test_each_parameter_is_read_only_as_a_bare_identifier(self):
        # So inline_call's word replacement is the same as Spark's binding.
        import sqlglot
        from sqlglot import exp

        for name in FIVE:
            body = _body(name)
            tree = sqlglot.parse_one(body, read="databricks")
            for param, _t, _d in SQL.function_params(_ddl(name)):
                bare = [
                    c
                    for c in tree.find_all(exp.Column)
                    if c.name == param and not c.table
                ]
                with self.subTest(function=name, param=param):
                    self.assertGreater(len(bare), 0)
                    self.assertEqual(
                        len(bare),
                        len(re.findall(rf"(?<![\w.']){param}(?![\w'])", body)),
                    )

    def test_sources_are_the_fact_or_its_secure_view_only(self):
        reads = {}
        for name in FIVE:
            reads[name] = set(re.findall(r"\bcat\.sch\.(\w+)", _body(name)))
        self.assertEqual(reads["overturnable_denials"], {"fact_claim_line_secure"})
        for name in FIVE[:4]:
            self.assertEqual(reads[name], {"fact_claim_line"}, name)

    def test_inline_call_fills_defaults_and_refuses_bad_values(self):
        sql = SQL.inline_call("denial_rca", "cat", "sch", "2026-10-01", "2026-10-31")
        self.assertIn("coalesce(15, 15) AS cap", sql)
        self.assertIn("CAST(NULL AS STRING) IS NULL", sql)
        self.assertNotRegex(sql, r"\b(max_rows|payer_filter|baseline_start)\b")
        for bad in (("x'y",), ("a\\b",), (1,)):
            with self.subTest(value=bad):
                with self.assertRaises(ValueError):
                    SQL.inline_call("overturn_opportunity_summary", "c", "s", *bad)
        with self.assertRaises(ValueError):
            SQL.inline_call("denial_rca", "c", "s", "2026-10-01")  # end_date missing
        with self.assertRaises(ValueError):
            SQL.inline_call("overturnable_denials", "c", "s", None, None, "5")
        with self.assertRaises(ValueError):
            SQL.inline_call("overturnable_denials", "c", "s", None, None, 5, 6)

    def test_the_layer_creates_them_after_the_reader_objects(self):
        with mock.patch.object(LAYER, "execute") as execute:
            LAYER.create_trusted_functions("w", "wh", "cat", "sch")
        self.assertEqual(
            [c.args for c in execute.call_args_list],
            [
                ("w", "wh", s, label)
                for label, s in SQL.function_statements("cat", "sch")
            ],
        )
        printed = []

        def record(w, wh_id, statement, label):
            printed.append(f"  $ {label}")  # _warehouse_sql.execute's line

        steps = mock.Mock()
        with (
            mock.patch.object(LAYER, "execute", record),
            mock.patch.object(LAYER, "find_warehouse_id", return_value="wh"),
            mock.patch.object(LAYER, "ensure_feed_current", steps.ensure),
        ):
            self.assertEqual(LAYER.main(["--catalog", "cat"], w=object()), 0)
        self.assertEqual(len(printed), 14 + 10)
        self.assertEqual(
            printed[13], "  $ GRANT SELECT ON denial_appeal_metrics TO account users"
        )
        self.assertEqual(
            printed[14], "  $ CREATE OR REPLACE FUNCTION denial_change_drivers"
        )
        self.assertEqual(
            printed[15], "  $ GRANT EXECUTE ON denial_change_drivers TO account users"
        )
        self.assertEqual(
            printed[-1], "  $ GRANT EXECUTE ON overturnable_denials TO account users"
        )
        self.assertLess(
            printed.index("  $ CREATE OR REPLACE VIEW fact_claim_line_secure"),
            printed.index("  $ CREATE OR REPLACE FUNCTION overturnable_denials"),
        )


# =============================================================================
# DuckDB helpers and fixtures
# =============================================================================

# Databricks' try_to_date(s): NULL for NULL, blank or unreadable text.
TRY_TO_DATE_MACRO = "CREATE MACRO try_to_date(s) AS TRY_CAST(s AS DATE)"

# One DuckDB thread. With 8, duckdb 1.5.5 raised "INTERNAL Error: Attempted to
# access index 1 within vector of size 1" about once in 190 runs of
# denial_change_drivers by carc or root_cause_group over the feed, and the
# error invalidates the whole database. With 1 thread, 0 in 1800 runs.
ONE_THREAD = "SET threads TO 1"

FIXTURE_TYPES = {
    "claim_id": "VARCHAR",
    "claim_ref": "VARCHAR",
    "line_number": "INTEGER",
    "payer": "VARCHAR",
    "plan_type": "VARCHAR",
    "department": "VARCHAR",
    "service_line": "VARCHAR",
    "procedure": "VARCHAR",
    "rendering_provider": "VARCHAR",
    "place_of_service": "VARCHAR",
    "carc_code": "VARCHAR",
    "carc_label": "VARCHAR",
    "rarc_code": "VARCHAR",
    "root_cause_group": "VARCHAR",
    "cycle_stage": "VARCHAR",
    "controllability": "VARCHAR",
    "is_adjudicated": "BOOLEAN",
    "is_initially_denied": "BOOLEAN",
    "first_remit_date": "DATE",
    "remit_week": "DATE",
    "as_of_date": "DATE",
    "billed_amount": "DECIMAL(12, 2)",
    "denied_billed_amount": "DECIMAL(12, 2)",
    "prior_auth_status": "VARCHAR",
    "auth_on_file": "BOOLEAN",
    "clinical_notes_on_file": "BOOLEAN",
    "policy_id": "VARCHAR",
    "recommended_action": "VARCHAR",
    "evidence_on_file": "VARCHAR",
    "is_open_denial": "BOOLEAN",
    "open_at_risk_amount": "DECIMAL(12, 2)",
    "appeal_deadline": "DATE",
    "days_to_appeal_deadline": "INTEGER",
    "final_status": "VARCHAR",
    "resolution_date": "DATE",
    "is_recovered": "BOOLEAN",
}
LABELS = {"197": "CO-197 Auth absent", "16": "CO-16 Missing info", "4": "CO-4 Modifier"}
GROUPS = {"197": "authorization", "16": "claim_data_quality", "4": "coding_modifier"}


def _d(text: str) -> date:
    return date.fromisoformat(text)


class Lines:
    """Builds fixture fact rows; each call adds n identical lines."""

    def __init__(self, as_of: str = "2026-12-10"):
        self.as_of = _d(as_of)
        self.rows: list[dict] = []

    def add(self, n: int, remit: str, carc: str | None = None, **kw) -> None:
        remit_day = _d(remit)
        for _ in range(n):
            i = len(self.rows) + 1
            denied = carc is not None
            billed = Decimal(str(kw.get("billed", 100)))
            deadline = kw.get("deadline")
            deadline = _d(deadline) if deadline else None
            row = {
                "claim_id": f"C{i:05d}",
                "claim_ref": f"ID-{i:012x}",
                "line_number": 1,
                "payer": kw.get("payer", "Payer A"),
                "plan_type": kw.get("plan_type", "PPO"),
                "department": kw.get("department", "Dept 1"),
                "service_line": kw.get("service_line", "Line 1"),
                "procedure": kw.get("procedure", "P1"),
                "rendering_provider": kw.get("provider", "Provider 1"),
                "place_of_service": kw.get("pos", "Office"),
                "carc_code": carc,
                "carc_label": LABELS.get(carc, f"CO-{carc} Other") if denied else None,
                "rarc_code": kw.get("rarc"),
                "root_cause_group": GROUPS.get(carc, "other") if denied else None,
                "cycle_stage": "front_end" if denied else None,
                "controllability": "controllable" if denied else None,
                "is_adjudicated": kw.get("adjudicated", True),
                "is_initially_denied": denied,
                "first_remit_date": remit_day,
                "remit_week": remit_day - timedelta(days=remit_day.weekday()),
                "as_of_date": self.as_of,
                "billed_amount": billed,
                "denied_billed_amount": billed if denied else Decimal("0"),
                "prior_auth_status": kw.get("auth", "not_required"),
                "auth_on_file": kw.get("auth", "not_required").startswith("obtained"),
                "clinical_notes_on_file": kw.get("notes", False),
                "policy_id": kw.get("policy"),
                "recommended_action": kw.get("action", "none" if not denied else "x"),
                "evidence_on_file": kw.get("evidence", "none"),
                "is_open_denial": kw.get("open", False),
                "open_at_risk_amount": Decimal(str(kw.get("at_risk", 0))),
                "appeal_deadline": deadline,
                "days_to_appeal_deadline": (
                    (deadline - self.as_of).days
                    if deadline and kw.get("open")
                    else None
                ),
                "final_status": kw.get(
                    "status", "paid_first_pass" if not denied else "open_denial"
                ),
                "resolution_date": _d(kw["resolved"]) if kw.get("resolved") else None,
                "is_recovered": kw.get("recovered", False),
            }
            self.rows.append(row)

    def con(self):
        import duckdb

        con = duckdb.connect()
        con.execute(ONE_THREAD)
        con.execute(TRY_TO_DATE_MACRO)
        cols = list(FIXTURE_TYPES)
        for table in ("fact_claim_line", "fact_claim_line_secure"):
            names = [
                c
                for c in cols
                if c != ("claim_ref" if table == "fact_claim_line" else "claim_id")
            ]
            con.execute(
                f"CREATE TABLE {table} ("
                + ", ".join(f"{c} {FIXTURE_TYPES[c]}" for c in names)
                + ")"
            )
            marks = ", ".join("?" for _ in names)
            con.executemany(
                f"INSERT INTO {table} VALUES ({marks})",
                [[r[c] for c in names] for r in self.rows],
            )
        return con


def _duck(sql: str) -> str:
    import sqlglot

    (out,) = sqlglot.transpile(sql, read="databricks", write="duckdb")
    return out


def run(con, name: str, *args) -> list[dict]:
    """The function's body, unchanged, as inline_call gives it."""
    body = SQL.inline_call(name, "cat", "sch", *args).replace("cat.sch.", "")
    cur = con.execute(_duck(body))
    cols = [d[0] for d in cur.description]
    return [dict(zip(cols, r)) for r in cur.fetchall()]


def _day(value) -> date | None:
    return value.date() if isinstance(value, datetime) else value


# =============================================================================
# The pure-Python reference (formulas written from the text)
# =============================================================================


def reference_drivers(
    rows, a, b, payer=None, segment_by="service_line", measure="count"
):
    """{segment: {...}} plus the scope totals, from fact rows (dicts)."""
    a0, a1, b0, b1 = (_d(x) for x in (*a, *b))
    col = SEGMENT_BY.get(segment_by, "service_line")
    reason = segment_by in REASON_DIMS
    dollars = measure == "dollars"
    V, D, N = Counter(), Counter(), Counter()
    v, d, n = defaultdict(Counter), defaultdict(Counter), defaultdict(Counter)
    for r in rows:
        when = _day(r["first_remit_date"])
        if not r["is_adjudicated"] or when is None:
            continue
        if payer is not None and r["payer"].lower() != payer.lower():
            continue
        if a0 <= when <= a1:
            per = "a"
        elif b0 <= when <= b1:
            per = "b"
        else:
            continue
        vol = float(r["billed_amount"]) if dollars else 1.0
        den = vol if r["is_initially_denied"] else 0.0
        V[per] += vol
        D[per] += den
        N[per] += 1
        if reason and not r["is_initially_denied"]:
            continue
        seg = r[col]
        v[seg][per] += vol
        d[seg][per] += den
        n[seg][per] += 1
    R_A = D["a"] / V["a"] if V["a"] else 0.0
    out = {}
    for seg in v:
        if reason:
            mix = 0.0
            rate = d[seg]["b"] - V["b"] * (d[seg]["a"] / V["a"] if V["a"] else 0.0)
            va, vb = V["a"], V["b"]
        else:
            va, vb = v[seg]["a"], v[seg]["b"]
            r_a = d[seg]["a"] / va if va else R_A
            r_b = d[seg]["b"] / vb if vb else 0.0
            share_a = va / V["a"] if V["a"] else 0.0
            mix = (vb - V["b"] * share_a) * r_a
            rate = vb * (r_b - r_a)
        z = None
        if not dollars and va > 0 and vb > 0:
            pooled = (d[seg]["a"] + d[seg]["b"]) / (va + vb)
            se = math.sqrt(pooled * (1 - pooled) * (1 / va + 1 / vb))
            if se > 0:
                z = (d[seg]["b"] / vb - d[seg]["a"] / va) / se
        out["unassigned" if seg is None else seg] = {
            "mix_effect": mix,
            "rate_effect": rate,
            "volume_a": va,
            "volume_b": vb,
            "denials_a": d[seg]["a"],
            "denials_b": d[seg]["b"],
            "lines_a": N["a"] if reason else n[seg]["a"],
            "lines_b": N["b"] if reason else n[seg]["b"],
            "z_score": z,
        }
    totals = {
        "volume_effect_total": (V["b"] - V["a"]) * R_A,
        "mix_effect_total": sum(s["mix_effect"] for s in out.values()),
        "rate_effect_total": sum(s["rate_effect"] for s in out.values()),
        "total_change": D["b"] - D["a"],
    }
    return out, totals


def _identity_gap(rows: list[dict], places: int | None = None) -> float:
    """|volume + sum mix + sum rate - total|; with `places`, after rounding
    each value to `places` decimals first."""

    def v(x):
        return x if places is None else round(x, places)

    first = rows[0]
    return abs(
        v(first["volume_effect_total"])
        + sum(v(r["mix_effect"]) for r in rows)
        + sum(v(r["rate_effect"]) for r in rows)
        - v(first["total_change"])
    )


SEP, OCT = ("2026-09-01", "2026-09-30"), ("2026-10-01", "2026-10-31")


def drivers_fixture() -> Lines:
    """The hand-worked example: segments X (rate up), Y (share up), W (gone in
    B) and Z (new in B), plus a second payer and a non-adjudicated line that
    must stay out."""
    f = Lines()
    f.add(9, "2026-09-10", service_line="X", billed=100)
    f.add(1, "2026-09-11", "197", service_line="X", billed=300)
    f.add(9, "2026-09-12", service_line="Y", billed=50)
    f.add(1, "2026-09-13", "16", service_line="Y", billed=50)
    f.add(5, "2026-09-14", service_line="W", billed=80)
    f.add(5, "2026-10-10", service_line="X", billed=100)
    f.add(4, "2026-10-11", "197", service_line="X", billed=300)
    f.add(1, "2026-10-11", "4", service_line="X", billed=120)
    f.add(18, "2026-10-12", service_line="Y", billed=50)
    f.add(2, "2026-10-13", "16", service_line="Y", billed=50)
    f.add(4, "2026-10-14", service_line="Z", billed=200)
    f.add(1, "2026-10-15", "197", service_line="Z", billed=200)
    f.add(30, "2026-10-16", "197", payer="Payer B", service_line="X")
    f.add(3, "2026-10-17", "197", service_line="X", adjudicated=False)
    f.add(7, "2026-11-02", "197", service_line="X")  # outside both periods
    return f


# =============================================================================
# 2. The decomposition
# =============================================================================


@needs_duckdb
class TestTheDecomposition(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.f = drivers_fixture()
        cls.con = cls.f.con()

    def _run(self, *args, **kw):
        return run(self.con, "denial_change_drivers", *SEP, *OCT, *args, **kw)

    def test_the_hand_worked_example(self):
        rows = {r["segment"]: r for r in self._run("payer a")}
        self.assertEqual(set(rows), {"X", "Y", "W", "Z"})
        first = next(iter(rows.values()))
        # V_A 25, D_A 2, R_A 0.08; V_B 35, D_B 8.
        self.assertAlmostEqual(first["volume_effect_total"], 0.8, places=9)
        self.assertAlmostEqual(first["mix_effect_total"], 0.6, places=9)
        self.assertAlmostEqual(first["rate_effect_total"], 4.6, places=9)
        self.assertEqual(first["total_change"], 6.0)
        want = {  # mix, rate
            "X": (-0.4, 4.0),  # share 0.40 -> 0.29 at 10%; rate 10% -> 50%
            "Y": (0.6, 0.0),  # share up at an unchanged 10%
            "W": (0.0, 0.0),  # vanished, with no denials
            "Z": (0.4, 0.6),  # new: R_A 8% as its baseline rate
        }
        for seg, (mix, rate) in want.items():
            with self.subTest(segment=seg):
                self.assertAlmostEqual(rows[seg]["mix_effect"], mix, places=9)
                self.assertAlmostEqual(rows[seg]["rate_effect"], rate, places=9)
                self.assertAlmostEqual(
                    rows[seg]["segment_effect"], mix + rate, places=9
                )
        # 0.4 / sqrt(.3 x .7 x .2) = 1.9518, unrounded.
        self.assertAlmostEqual(
            rows["X"]["z_score"], 0.4 / math.sqrt(0.3 * 0.7 * 0.2), places=9
        )
        self.assertEqual(rows["Y"]["z_score"], 0.0)
        self.assertIsNone(rows["W"]["z_score"])  # no B volume
        self.assertIsNone(rows["Z"]["z_score"])  # no A volume
        self.assertEqual(rows["X"]["top_carc_b"], "CO-197 Auth absent")
        self.assertEqual(rows["X"]["top_carc_share_pct"], 80.0)
        self.assertEqual(
            (rows["X"]["lines_a"], rows["X"]["lines_b"], rows["W"]["lines_b"]),
            (10, 10, 0),
        )
        self.assertEqual([r["segment"] for r in self._run("Payer A")][0], "X")

    def test_the_reason_dimension_example(self):
        rows = {r["segment"]: r for r in self._run("Payer A", "carc")}
        self.assertEqual(
            set(rows), {"CO-197 Auth absent", "CO-16 Missing info", "CO-4 Modifier"}
        )
        # rate_k = d_kB - V_B x d_kA / V_A, with V_B / V_A = 35 / 25.
        self.assertAlmostEqual(rows["CO-197 Auth absent"]["rate_effect"], 3.6, places=9)
        self.assertAlmostEqual(rows["CO-16 Missing info"]["rate_effect"], 0.6, places=9)
        self.assertAlmostEqual(rows["CO-4 Modifier"]["rate_effect"], 1.0, places=9)
        for r in rows.values():
            with self.subTest(segment=r["segment"]):
                self.assertEqual(r["mix_effect"], 0.0)
                self.assertEqual((r["lines_a"], r["lines_b"]), (25, 35))
                self.assertIsNone(r["top_carc_b"])

    def test_the_identity_for_count_and_dollars_population_and_reason(self):
        for payer in (None, "Payer A"):
            for segment_by in SEGMENT_BY:
                for measure in ("count", "dollars"):
                    rows = self._run(payer, segment_by, measure)
                    with self.subTest(
                        payer=payer, segment_by=segment_by, measure=measure
                    ):
                        self.assertTrue(rows)
                        self.assertLess(_identity_gap(rows), 1e-9)
                        self.assertEqual(rows[0]["dimension"], segment_by)

    def test_the_identity_holds_where_four_place_rounding_breaks_it(self):
        # Review r1: thirds and sixths. A: P 1 line, 1 denied; Q 2 lines, 1
        # denied. B: P 1 line, none denied; Q 1 line, denied. Volume -2/3,
        # mix 1/3 and -1/6, rate -1 and 1/2, total -1. Rounded to 4 places
        # the parts add to -1.0001.
        f = Lines()
        f.add(1, "2026-09-10", "197", service_line="P")
        f.add(1, "2026-09-10", service_line="Q")
        f.add(1, "2026-09-11", "197", service_line="Q")
        f.add(1, "2026-10-10", service_line="P")
        f.add(1, "2026-10-11", "197", service_line="Q")
        rows = run(f.con(), "denial_change_drivers", *SEP, *OCT)
        by = {r["segment"]: r for r in rows}
        self.assertAlmostEqual(rows[0]["volume_effect_total"], -2 / 3, places=12)
        self.assertAlmostEqual(by["P"]["mix_effect"], 1 / 3, places=12)
        self.assertAlmostEqual(by["Q"]["mix_effect"], -1 / 6, places=12)
        self.assertAlmostEqual(by["P"]["rate_effect"], -1.0, places=12)
        self.assertAlmostEqual(by["Q"]["rate_effect"], 0.5, places=12)
        self.assertEqual(rows[0]["total_change"], -1.0)
        self.assertLess(_identity_gap(rows), 1e-9)
        self.assertGreater(_identity_gap(rows, places=4), 9e-5)

    def test_parity_with_the_python_reference(self):
        for payer in (None, "payer a"):
            for segment_by in SEGMENT_BY:
                for measure in ("count", "dollars"):
                    rows = self._run(payer, segment_by, measure)
                    ref, totals = reference_drivers(
                        self.f.rows, SEP, OCT, payer, segment_by, measure
                    )
                    with self.subTest(
                        payer=payer, segment_by=segment_by, measure=measure
                    ):
                        _assert_parity(self, rows, ref, totals)

    def test_empty_periods_return_rows_without_error(self):
        none_in_a = run(
            self.con,
            "denial_change_drivers",
            "2025-01-01",
            "2025-01-31",
            *OCT,
            "Payer A",
        )
        self.assertEqual({r["segment"] for r in none_in_a}, {"X", "Y", "Z"})
        self.assertLess(_identity_gap(none_in_a), 1e-9)
        self.assertEqual(none_in_a[0]["volume_effect_total"], 0.0)
        self.assertEqual(none_in_a[0]["total_change"], 8.0)
        none_in_b = run(
            self.con,
            "denial_change_drivers",
            *SEP,
            "2027-01-01",
            "2027-01-31",
            "Payer A",
        )
        self.assertLess(_identity_gap(none_in_b), 1e-9)
        self.assertEqual(none_in_b[0]["volume_effect_total"], -2.0)
        self.assertEqual(none_in_b[0]["total_change"], -2.0)
        for args in (
            ("2025-01-01", "2025-01-31", "2027-01-01", "2027-01-31"),
            ("bad", "2026-09-30", "2026-10-01", "nope"),
        ):
            with self.subTest(args=args):
                self.assertEqual(run(self.con, "denial_change_drivers", *args), [])

    def test_the_segment_by_and_measure_fallbacks(self):
        default = self._run("Payer A")
        for value in ("bogus", "SERVICE_LINE", " service_line ", "NULL", ""):
            with self.subTest(segment_by=value):
                self.assertEqual(self._run("Payer A", value), default)
        for value in ("count", "COUNT", "lines", "NULL", ""):
            with self.subTest(measure=value):
                self.assertEqual(self._run("Payer A", "service_line", value), default)
        dollars = self._run("Payer A", "service_line", " Dollars ")
        self.assertNotEqual(dollars, default)
        self.assertTrue(all(r["z_score"] is None for r in dollars))
        self.assertEqual(
            {r["dimension"] for r in self._run("Payer A", "Root_Cause_Group")},
            {"root_cause_group"},
        )

    def test_the_z_score_sign(self):
        rows = {r["segment"]: r for r in self._run("Payer A")}
        self.assertGreater(rows["X"]["z_score"], 0)  # 10% -> 50%
        reverse = {
            r["segment"]: r
            for r in run(self.con, "denial_change_drivers", *OCT, *SEP, "Payer A")
        }
        self.assertLess(reverse["X"]["z_score"], 0)
        self.assertEqual(reverse["X"]["z_score"], -rows["X"]["z_score"])

    def test_largest_contribution_first(self):
        rows = self._run(None, "service_line", "count")
        effects = [abs(r["segment_effect"]) for r in rows]
        self.assertEqual(effects, sorted(effects, reverse=True))


def _assert_parity(test, rows, ref, totals):
    """The function's own output against the reference, to 1e-6."""
    test.assertEqual({r["segment"] for r in rows}, set(ref))
    for r in rows:
        want = ref[r["segment"]]
        for key in (
            "mix_effect",
            "rate_effect",
            "volume_a",
            "volume_b",
            "denials_a",
            "denials_b",
        ):
            test.assertLess(abs(r[key] - want[key]), 1e-6, (r["segment"], key))
        test.assertEqual(
            (r["lines_a"], r["lines_b"]), (want["lines_a"], want["lines_b"])
        )
        test.assertLess(
            abs(r["segment_effect"] - (want["mix_effect"] + want["rate_effect"])), 1e-6
        )
        if want["z_score"] is None:
            test.assertIsNone(r["z_score"])
        else:
            test.assertLess(abs(r["z_score"] - want["z_score"]), 1e-6)
        for key, value in totals.items():
            test.assertLess(abs(r[key] - value), 1e-6, key)
        # The display columns (rounded in the body) against the reference rounded
        # the same way: 2 places, so within half a unit of the last place.
        for side in ("a", "b"):
            volume, denials = want[f"volume_{side}"], want[f"denials_{side}"]
            pct = r[f"denial_rate_{side}_pct"]
            if volume:
                test.assertLessEqual(abs(pct - 100.0 * denials / volume), 0.005 + 1e-9)
            else:
                test.assertIsNone(pct)


# =============================================================================
# 3. denial_rca
# =============================================================================


def rca_fixture() -> Lines:
    f = Lines()
    cell = dict(service_line="Imaging", department="Radiology", procedure="P1")
    # Window (October): 20 lines in the cell, 8 denied 197 and 2 denied 16.
    f.add(10, "2026-10-05", **cell)
    f.add(
        3,
        "2026-10-06",
        "197",
        auth="not_obtained",
        rarc="M62",
        policy="POL-1",
        action="request_retro_authorization",
        **cell,
    )
    f.add(
        3,
        "2026-10-07",
        "197",
        auth="obtained_not_on_claim",
        rarc="N54",
        policy="POL-1",
        action="appeal_with_authorization",
        notes=True,
        **cell,
    )
    f.add(
        2,
        "2026-10-08",
        "197",
        auth="obtained_on_claim",
        rarc="M62",
        policy="POL-2",
        action="appeal_with_authorization",
        notes=True,
        **cell,
    )
    f.add(2, "2026-10-09", "16", rarc="N290", action="submit_corrected_claim", **cell)
    # Baseline (July to September): 40 lines in the cell, 2 denied 197.
    f.add(38, "2026-08-05", **cell)
    f.add(2, "2026-08-06", "197", auth="not_obtained", **cell)
    # A cell with no baseline lines: 10 lines, 3 denied 197 -> payer x CARC rate.
    f.add(7, "2026-10-12", service_line="Ortho", department="Surgery", procedure="P2")
    f.add(
        3,
        "2026-10-13",
        "197",
        service_line="Ortho",
        department="Surgery",
        procedure="P2",
    )
    # The default baseline is the 90 days before start: 2026-07-03 .. 2026-09-30.
    f.add(4, "2026-07-02", "197", **cell)  # outside it
    f.add(1, "2026-07-03", **cell)  # inside it
    # Another payer, filtered out by payer_filter.
    f.add(5, "2026-10-14", "197", payer="Payer B", **cell)
    return f


@needs_duckdb
class TestDenialRca(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.con = rca_fixture().con()

    def _run(self, *args, **kw):
        return run(self.con, "denial_rca", *OCT, *args, **kw)

    def test_excess_over_the_cell_baseline_ranks_the_drivers(self):
        rows = self._run("Payer A", "2026-07-03", "2026-09-30")
        got = [
            (r["driver_rank"], r["procedure"], r["carc_code"], r["baseline_basis"])
            for r in rows
        ]
        self.assertEqual(
            got,
            [
                (1, "P1", "197", "cell"),
                (2, "P2", "197", "payer"),
                (3, "P1", "16", "cell"),
            ],
        )
        top = rows[0]
        # 41 baseline lines (40 + the 2026-07-03 one), 2 of them denied 197.
        self.assertEqual(
            (top["lines"], top["denials"], top["baseline_lines"]), (20, 8, 41)
        )
        self.assertEqual(top["denial_rate_pct"], 40.0)
        self.assertEqual(top["baseline_rate_pct"], round(100 * 2 / 41, 2))
        self.assertAlmostEqual(top["expected_denials"], round(20 * 2 / 41, 2))
        self.assertAlmostEqual(top["excess_denials"], round(8 - 20 * 2 / 41, 2))
        self.assertEqual(top["denied_billed_amount"], 800.0)
        self.assertAlmostEqual(
            top["excess_denied_billed_amount"], round((8 - 20 * 2 / 41) * 100, 2)
        )
        # The documentation shares of the cell's 8 denials.
        self.assertEqual(
            top["auth_missing_pct"], 75.0
        )  # 3 not obtained + 3 not on claim
        self.assertEqual(top["auth_on_file_pct"], 62.5)  # 3 + 2 obtained
        self.assertEqual(top["notes_on_file_pct"], 62.5)
        self.assertEqual(
            (top["top_rarc_code"], top["top_policy_id"], top["recommended_action"]),
            ("M62", "POL-1", "appeal_with_authorization"),
        )
        self.assertEqual(top["carc_label"], "CO-197 Auth absent")
        self.assertEqual(top["root_cause_group"], "authorization")

    def test_a_cell_without_baseline_lines_uses_the_payer_and_carc_rate(self):
        rows = {
            (r["procedure"], r["carc_code"]): r
            for r in self._run("Payer A", "2026-07-03", "2026-09-30")
        }
        fallback = rows[("P2", "197")]
        # Payer A baseline: 41 lines, 2 denied 197.
        self.assertEqual(fallback["baseline_lines"], 0)
        self.assertEqual(fallback["baseline_rate_pct"], round(100 * 2 / 41, 2))
        self.assertAlmostEqual(fallback["excess_denials"], round(3 - 10 * 2 / 41, 2))
        zero = rows[("P1", "16")]  # no baseline 16 denials in the cell
        self.assertEqual(
            (zero["baseline_rate_pct"], zero["excess_denials"]), (0.0, 2.0)
        )

    def test_the_default_baseline_is_the_90_days_before_the_window(self):
        explicit = self._run("Payer A", "2026-07-03", "2026-09-30")
        self.assertEqual(self._run("Payer A"), explicit)
        self.assertEqual(self._run("Payer A", None, "2026-09-30"), explicit)
        wider = self._run("Payer A", "2026-07-01", "2026-09-30")
        self.assertEqual(wider[0]["baseline_lines"], 45)  # + the 4 on 2026-07-02

    def test_the_payer_filter_and_all_payers(self):
        everyone = self._run()
        self.assertEqual({r["payer"] for r in everyone}, {"Payer A", "Payer B"})
        self.assertEqual(self._run(" PAYER a "), self._run("Payer A"))

    def test_the_row_cap(self):
        self.assertEqual(len(self._run("Payer A", None, None, 2)), 2)
        self.assertEqual(len(self._run("Payer A", None, None, 0)), 0)
        self.assertEqual(self._run("Payer A", None, None, None), self._run("Payer A"))
        big = Lines()
        for i in range(20):
            big.add(1, "2026-10-02", "197", procedure=f"P{i:02d}")
        con = big.con()
        self.assertEqual(len(run(con, "denial_rca", *OCT)), 15)
        self.assertEqual(len(run(con, "denial_rca", *OCT, None, None, None, 18)), 18)

    def test_an_empty_or_unreadable_window_returns_nothing(self):
        self.assertEqual(run(self.con, "denial_rca", "2027-01-01", "2027-01-31"), [])
        self.assertEqual(run(self.con, "denial_rca", "October", "2026-10-31"), [])


# =============================================================================
# 4. emerging_denial_shifts
# =============================================================================


def emerging_fixture() -> Lines:
    # The clock is Thursday 2026-11-05, so the latest complete remit week is the
    # week of Monday 2026-10-26. Current = weeks of 10-19 and 10-26; baseline =
    # the 12 weeks from 2026-07-27 to the week of 2026-10-12.
    f = Lines(as_of="2026-11-05")
    monday = _d("2026-07-27")
    for week in range(12):
        day = (monday + timedelta(weeks=week)).isoformat()
        f.add(10, day, payer="Payer A")
        f.add(10, day, payer="Payer B")
        f.add(10, day, payer="Payer C")
    for day in (
        "2026-08-03",
        "2026-08-10",
        "2026-08-17",
        "2026-08-24",
        "2026-08-31",
        "2026-09-07",
    ):
        f.add(1, day, "197", payer="Payer A")  # 6 baseline denials: 6 / 126 lines
    # Payer A: 30 current lines, 9 denied (30%) -> emerging.
    f.add(11, "2026-10-20", payer="Payer A")
    f.add(10, "2026-10-27", payer="Payer A")
    f.add(5, "2026-10-21", "197", payer="Payer A", billed=200)
    f.add(4, "2026-10-28", "16", payer="Payer A", billed=50)
    # Payer B: 25 current lines, 1 denial (4% against a 2% floor) -> too few denials.
    f.add(24, "2026-10-22", payer="Payer B")
    f.add(1, "2026-10-29", "197", payer="Payer B")
    # Payer C: 10 denials but only 15 current lines.
    f.add(5, "2026-10-23", payer="Payer C")
    f.add(10, "2026-10-30", "197", payer="Payer C")
    # Outside every window: before the baseline and after the current window.
    f.add(50, "2026-07-20", "197", payer="Payer B")
    f.add(50, "2026-11-02", "197", payer="Payer B")
    return f


@needs_duckdb
class TestEmergingDenialShifts(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.con = emerging_fixture().con()

    def _rows(self, *args):
        return {
            (r["segment_level"], r["segment"]): r
            for r in run(self.con, "emerging_denial_shifts", *args)
        }

    def test_the_windows_and_the_payer_rows(self):
        rows = self._rows(2, 12, 8, "2026-10-26")
        a = rows[("payer", "Payer A")]
        self.assertEqual(
            (
                _day(a["current_start_week"]),
                _day(a["current_end_week"]),
                _day(a["baseline_start_week"]),
            ),
            (_d("2026-10-19"), _d("2026-10-26"), _d("2026-07-27")),
        )
        self.assertEqual((a["baseline_lines"], a["baseline_denials"]), (126, 6))
        self.assertEqual((a["current_lines"], a["current_denials"]), (30, 9))
        self.assertEqual(a["baseline_rate_pct"], round(100 * 6 / 126, 2))
        self.assertEqual(a["current_rate_pct"], 30.0)
        self.assertEqual(a["rate_change_pts"], round(100 * (9 / 30 - 6 / 126), 2))
        self.assertEqual(a["excess_denials"], round(9 - 30 * 6 / 126, 1))
        self.assertEqual(a["current_denied_billed_amount"], 1200.0)
        self.assertEqual(a["top_carc"], "CO-197 Auth absent")
        self.assertTrue(a["is_emerging"])
        b, c = rows[("payer", "Payer B")], rows[("payer", "Payer C")]
        self.assertEqual(
            (b["current_lines"], b["current_denials"], b["baseline_denials"]),
            (25, 1, 0),
        )
        self.assertFalse(b["is_emerging"])  # 1 < min_denials
        self.assertEqual((c["current_lines"], c["current_denials"]), (15, 10))
        self.assertFalse(c["is_emerging"])  # 15 lines < 20
        self.assertEqual(list(rows)[0], ("payer", "Payer A"))  # emerging first

    def test_each_threshold(self):
        self.assertTrue(
            self._rows(2, 12, 9, "2026-10-26")[("payer", "Payer A")]["is_emerging"]
        )
        self.assertFalse(
            self._rows(2, 12, 10, "2026-10-26")[("payer", "Payer A")]["is_emerging"]
        )
        # Payer B with min_denials 1: 4% is exactly 2 x the 2% floor.
        self.assertTrue(
            self._rows(2, 12, 1, "2026-10-26")[("payer", "Payer B")]["is_emerging"]
        )
        f = emerging_fixture()
        f.add(1, "2026-10-22", payer="Payer B")  # 1 of 26 = 3.8%, under 4%
        rows = {
            (r["segment_level"], r["segment"]): r
            for r in run(f.con(), "emerging_denial_shifts", 2, 12, 1, "2026-10-26")
        }
        self.assertFalse(rows[("payer", "Payer B")]["is_emerging"])

    def test_root_cause_segments_use_all_the_payer_lines(self):
        rows = self._rows(2, 12, 8, "2026-10-26")
        auth = rows[("payer x root cause", "Payer A / authorization")]
        self.assertEqual((auth["current_lines"], auth["current_denials"]), (30, 5))
        self.assertEqual((auth["baseline_lines"], auth["baseline_denials"]), (126, 6))
        quality = rows[("payer x root cause", "Payer A / claim_data_quality")]
        self.assertEqual(
            (quality["current_denials"], quality["baseline_denials"]), (4, 0)
        )
        self.assertEqual(
            rows[("payer x service line", "Payer A / Line 1")]["current_lines"], 30
        )
        self.assertEqual(
            rows[("payer x procedure", "Payer A / P1")]["current_denials"], 9
        )
        self.assertEqual(
            {level for level, _s in rows},
            {
                "payer",
                "payer x service line",
                "payer x procedure",
                "payer x root cause",
            },
        )

    def test_as_of_week_and_its_default(self):
        pinned = self._rows(2, 12, 8, "2026-10-26")
        self.assertEqual(self._rows(2, 12, 8, "2026-10-28"), pinned)  # its Monday
        self.assertEqual(self._rows(2, 12, 8), pinned)  # latest complete week
        self.assertEqual(self._rows(), pinned)
        earlier = self._rows(2, 12, 8, "2026-10-12")
        self.assertEqual(earlier[("payer", "Payer A")]["current_denials"], 0)
        one_week = self._rows(1, 12, 8, "2026-10-26")
        self.assertEqual(one_week[("payer", "Payer A")]["current_lines"], 14)  # 10 + 4

    def test_a_week_without_baseline_lines_is_never_emerging(self):
        f = Lines(as_of="2026-11-05")
        f.add(10, "2026-10-27")
        f.add(15, "2026-10-28", "197")
        rows = run(f.con(), "emerging_denial_shifts")
        self.assertTrue(rows)
        for r in rows:
            with self.subTest(segment=r["segment"]):
                self.assertFalse(r["is_emerging"])
                self.assertIsNone(r["baseline_rate_pct"])


# =============================================================================
# 5. The overturn pair
# =============================================================================


def overturn_fixture() -> Lines:
    f = Lines(as_of="2026-12-10")
    o = dict(open=True, status="open_denial")
    # Open lines.
    f.add(
        1,
        "2026-11-01",
        "197",
        action="appeal_with_authorization",
        evidence="approved authorization",
        at_risk=100,
        deadline="2027-01-09",
        **o,
    )
    f.add(
        1,
        "2026-06-01",
        "197",
        action="appeal_with_authorization",
        evidence="approved authorization",
        at_risk=90,
        deadline="2026-12-09",
        **o,
    )  # deadline passed
    f.add(
        1,
        "2026-11-02",
        "197",
        action="request_retro_authorization",
        at_risk=50,
        deadline="2027-01-10",
        **o,
    )
    f.add(
        1,
        "2026-11-03",
        "16",
        action="submit_corrected_claim",
        at_risk=200,
        deadline="2026-12-20",
        **o,
    )
    f.add(
        1,
        "2026-11-04",
        "50",
        action="appeal_with_clinical_notes",
        evidence="signed clinical notes",
        at_risk=80,
        deadline="2027-02-01",
        **o,
    )
    f.add(
        1,
        "2026-11-05",
        "50",
        action="appeal_with_clinical_notes",
        at_risk=40,
        deadline="2027-02-02",
        **o,
    )
    f.add(
        1,
        "2026-10-01",
        "29",
        payer="Payer B",
        action="appeal_with_timely_filing_proof",
        evidence="clearinghouse acceptance report",
        at_risk=60,
        deadline="2027-03-01",
        **o,
    )
    # History: resolved denials.
    r = dict(status="overturned_on_appeal", recovered=True, resolved="2026-09-01")
    f.add(15, "2026-07-01", "197", action="appeal_with_authorization", **r)
    f.add(
        5,
        "2026-07-01",
        "197",
        action="appeal_with_authorization",
        status="written_off",
        resolved="2026-09-01",
    )
    f.add(12, "2026-07-01", "16", action="submit_corrected_claim", **r)
    f.add(
        3,
        "2026-07-01",
        "16",
        action="submit_corrected_claim",
        status="written_off",
        resolved="2026-09-01",
    )
    f.add(4, "2026-07-01", "16", payer="Payer B", action="submit_corrected_claim", **r)
    f.add(
        6,
        "2026-07-01",
        "16",
        payer="Payer B",
        action="submit_corrected_claim",
        status="written_off",
        resolved="2026-09-01",
    )
    # Not history: a void, and denials resolved more than 365 days before the clock.
    f.add(
        30,
        "2026-07-01",
        "18",
        action="appeal_with_authorization",
        status="voided_duplicate",
        resolved="2026-08-01",
    )
    f.add(
        30,
        "2025-10-01",
        "197",
        action="appeal_with_clinical_notes",
        status="written_off",
        resolved="2025-12-09",
    )
    return f


@needs_duckdb
class TestTheOverturnPair(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.con = overturn_fixture().con()

    def _summary(self, *args):
        return {
            (
                r["payer"],
                r["recommended_action"],
                r["evidence_on_file"],
                r["is_overturnable"],
            ): r
            for r in run(self.con, "overturn_opportunity_summary", *args)
        }

    def test_overturnable_per_action_and_deadline(self):
        rows = self._summary()
        flags = {(k[1], k[2], k[3]) for k in rows if k[0] == "Payer A"}
        self.assertEqual(
            flags,
            {
                ("appeal_with_authorization", "approved authorization", True),
                (
                    "appeal_with_authorization",
                    "approved authorization",
                    False,
                ),  # past deadline
                ("request_retro_authorization", "none", False),
                ("submit_corrected_claim", "none", True),
                ("appeal_with_clinical_notes", "signed clinical notes", True),
                ("appeal_with_clinical_notes", "none", True),
            },
        )
        self.assertEqual(sum(r["open_denials"] for r in rows.values()), 7)

    def test_expected_recovery_with_both_fallbacks(self):
        rows = self._summary()
        want = {
            # payer and action: 15 of 20 resolved in the last 365 days
            ("Payer A", "appeal_with_authorization", "approved authorization", True): (75.0, 100.0, 75.0, "payer_action"),
            # Payer A has 15 corrected claims (thin): all payers 16 of 25
            ("Payer A", "submit_corrected_claim", "none", True): (64.0, 200.0, 128.0, "action"),
            # no history at all: the feed's prior, by evidence
            ("Payer A", "appeal_with_clinical_notes", "signed clinical notes", True): (60.0, 80.0, 48.0, "prior"),
            ("Payer A", "appeal_with_clinical_notes", "none", True): (10.0, 40.0, 4.0, "prior"),
            ("Payer B", "appeal_with_timely_filing_proof", "clearinghouse acceptance report", True): (70.0, 60.0, 42.0, "prior"),
            ("Payer A", "appeal_with_authorization", "approved authorization", False): (75.0, 90.0, 0.0, "payer_action"),
            ("Payer A", "request_retro_authorization", "none", False): (0.0, 50.0, 0.0, "prior"),
        }  # fmt: skip
        self.assertEqual(set(rows), set(want))
        for key, (rate, at_risk, recovery, basis) in want.items():
            r = rows[key]
            with self.subTest(group=key):
                self.assertEqual(r["historical_success_rate_pct"], rate)
                self.assertEqual(r["open_at_risk_amount"], at_risk)
                self.assertEqual(r["expected_recovery_amount"], recovery)
                self.assertEqual(r["success_rate_basis"], basis)
        ordered = [
            r["expected_recovery_amount"]
            for r in run(self.con, "overturn_opportunity_summary")
        ]
        self.assertEqual(ordered, sorted(ordered, reverse=True))

    def test_the_deadlines(self):
        r = self._summary()[("Payer A", "submit_corrected_claim", "none", True)]
        self.assertEqual(
            (_day(r["nearest_deadline"]), r["median_days_to_deadline"]),
            (_d("2026-12-20"), 10.0),
        )

    def test_the_filters(self):
        self.assertEqual({k[0] for k in self._summary("payer b")}, {"Payer B"})
        window = self._summary(None, "2026-11-02", "2026-11-04")
        self.assertEqual(sum(r["open_denials"] for r in window.values()), 3)
        self.assertEqual(
            sum(r["open_denials"] for r in self._summary(None, "2026-11-04").values()),
            2,
        )
        self.assertEqual(self._summary(None, "not a date", "NULL"), self._summary())

    def test_the_listing_is_the_overturnable_lines_by_expected_recovery(self):
        rows = run(self.con, "overturnable_denials")
        self.assertEqual(
            [r["expected_recovery_amount"] for r in rows],
            [128.0, 75.0, 48.0, 42.0, 4.0],
        )
        self.assertEqual(
            [r["historical_success_rate_pct"] for r in rows],
            [64.0, 75.0, 60.0, 70.0, 10.0],
        )
        top = rows[0]
        self.assertRegex(top["claim_ref"], r"^ID-[0-9a-f]{12}$")
        self.assertEqual((top["line_number"], top["days_to_deadline"]), (1, 10))
        self.assertEqual(_day(top["denial_date"]), _d("2026-11-03"))
        self.assertEqual(top["open_at_risk_amount"], Decimal("200.00"))
        summary = self._summary()
        for payer, action in {(r["payer"], r["recommended_action"]) for r in rows}:
            listed = sum(
                r["expected_recovery_amount"]
                for r in rows
                if (r["payer"], r["recommended_action"]) == (payer, action)
            )
            summed = sum(
                v["expected_recovery_amount"]
                for k, v in summary.items()
                if k[:2] == (payer, action)
            )
            self.assertAlmostEqual(listed, summed, places=6)

    def test_the_listing_filters_and_cap(self):
        self.assertEqual(len(run(self.con, "overturnable_denials", None, None, 2)), 2)
        self.assertEqual(
            len(run(self.con, "overturnable_denials", None, None, None)), 5
        )
        corrected = run(
            self.con, "overturnable_denials", None, " SUBMIT_corrected_claim "
        )
        self.assertEqual(
            [r["recommended_action"] for r in corrected], ["submit_corrected_claim"]
        )
        self.assertEqual(
            {r["payer"] for r in run(self.con, "overturnable_denials", "PAYER B")},
            {"Payer B"},
        )
        self.assertEqual(run(self.con, "overturnable_denials", None, "write_off"), [])
        many = Lines()
        for i in range(60):
            many.add(
                1,
                "2026-11-01",
                "16",
                action="submit_corrected_claim",
                open=True,
                at_risk=10 + i,
                deadline="2027-01-01",
            )
        listed = run(many.con(), "overturnable_denials")
        self.assertEqual(len(listed), 50)
        self.assertEqual(listed[0]["open_at_risk_amount"], Decimal("69.00"))
        ties = Lines()
        ties.add(
            3,
            "2026-11-01",
            "16",
            action="submit_corrected_claim",
            open=True,
            at_risk=10,
            deadline="2027-01-05",
        )
        ties.add(
            2,
            "2026-11-01",
            "16",
            action="submit_corrected_claim",
            open=True,
            at_risk=10,
            deadline="2027-01-02",
        )
        days = [r["days_to_deadline"] for r in run(ties.con(), "overturnable_denials")]
        self.assertEqual(days, sorted(days))


# =============================================================================
# 6. Optional parameters: NULL, 'NULL', '' and blanks
# =============================================================================

REQUIRED = {
    "denial_change_drivers": (*SEP, *OCT),
    "denial_rca": OCT,
    "emerging_denial_shifts": (),
    "overturn_opportunity_summary": (),
    "overturnable_denials": (),
}
FIXTURES = {
    "denial_change_drivers": drivers_fixture,
    "denial_rca": rca_fixture,
    "emerging_denial_shifts": emerging_fixture,
    "overturn_opportunity_summary": overturn_fixture,
    "overturnable_denials": overturn_fixture,
}


@needs_duckdb
class TestOptionalParameters(unittest.TestCase):
    def test_every_optional_parameter_tolerates_null_and_the_string_null(self):
        for name in FIVE:
            con = FIXTURES[name]().con()
            params = SQL.function_params(_ddl(name))
            required = REQUIRED[name]
            optional = params[len(required) :]
            self.assertTrue(all(d is not None for _p, _t, d in optional))
            defaults = [_default_value(t, d) for _p, t, d in optional]
            baseline = run(con, name, *required)
            self.assertTrue(baseline, name)
            self.assertEqual(run(con, name, *required, *defaults), baseline)
            for i, (param, sql_type, _d) in enumerate(optional):
                # A typed INT parameter can only be given NULL: a string such as
                # 'NULL' is a type error at the call, in Spark as in DuckDB.
                values = (None,) if sql_type == "INT" else BLANKS
                if sql_type == "STRING" and defaults[i] is not None:
                    values += ("unknown value",)
                for value in values:
                    args = [*required, *defaults[:i], value]
                    with self.subTest(function=name, param=param, value=value):
                        self.assertEqual(run(con, name, *args), baseline)


# =============================================================================
# 7. Over the real feed (S1b's pipeline SQL in DuckDB)
# =============================================================================


@needs_duckdb
class TestOverTheFeed(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # A connection of our own, not FEED._pipeline()'s cached one, so
        # nothing run here can touch the database other test files share.
        cls.con = FEED._connect(FEED.CLOCK)
        FEED._run_pipeline(cls.con)
        cls.con.execute(ONE_THREAD)
        cls.con.execute(MV.MASK_MACRO)
        cls.con.execute(TRY_TO_DATE_MACRO)
        for name, kind, ddl in SQL.READER_OBJECTS:
            if kind != "metric":
                cls.con.execute(
                    f"CREATE OR REPLACE VIEW {name} AS {MV._duck(MV._local(ddl))}"
                )
        cur = cls.con.execute("SELECT * FROM fact_claim_line")
        cols = [d[0] for d in cur.description]
        cls.rows = [dict(zip(cols, r)) for r in cur.fetchall()]

    def test_every_function_returns_its_declared_columns(self):
        calls = {
            "denial_change_drivers": (*SEP, *OCT),
            "denial_rca": OCT,
            "emerging_denial_shifts": (),
            "overturn_opportunity_summary": (),
            "overturnable_denials": (),
        }
        for name, args in calls.items():
            body = SQL.inline_call(name, "cat", "sch", *args).replace("cat.sch.", "")
            cur = self.con.execute(_duck(body))
            names = [d[0] for d in cur.description]
            with self.subTest(function=name):
                self.assertEqual(
                    names, [c for c, _t in SQL.function_returns(_ddl(name))]
                )
                self.assertTrue(cur.fetchall())

    def test_the_identity_and_parity_for_every_dimension_and_measure(self):
        rounded_gaps = []
        for payer in (None, FICTIONAL_PAYERS[0]):
            for segment_by in SEGMENT_BY:
                for measure in ("count", "dollars"):
                    rows = run(
                        self.con,
                        "denial_change_drivers",
                        *SEP,
                        *OCT,
                        payer,
                        segment_by,
                        measure,
                    )
                    ref, totals = reference_drivers(
                        self.rows, SEP, OCT, payer, segment_by, measure
                    )
                    with self.subTest(
                        payer=payer, segment_by=segment_by, measure=measure
                    ):
                        self.assertLess(_identity_gap(rows), 1e-9)
                        _assert_parity(self, rows, ref, totals)
                    rounded_gaps.append(_identity_gap(rows, places=4))
        # The feed is sensitive to rounding: rounding the effects to 4 places
        # would break the 1e-9 identity.
        self.assertGreater(max(rounded_gaps), 1e-9)

    def test_r5_the_veridane_october_increase_is_advanced_imaging(self):
        rows = run(
            self.con,
            "denial_change_drivers",
            *SEP,
            *OCT,
            FICTIONAL_PAYERS[0],
            "service_line",
            "count",
        )
        top = max(rows, key=lambda r: r["segment_effect"])
        self.assertEqual(top["segment"], "Advanced Imaging")
        self.assertGreater(top["rate_effect"], 0)
        self.assertGreaterEqual(top["top_carc_share_pct"], 50)
        self.assertTrue(top["top_carc_b"].startswith("CO-197 "))
        self.assertGreaterEqual(abs(top["z_score"]), 2)

    def test_r6_the_rca_top_driver_is_197_in_advanced_imaging(self):
        rows = run(
            self.con,
            "denial_rca",
            *OCT,
            FICTIONAL_PAYERS[0],
            "2026-07-01",
            "2026-09-30",
            3,
        )
        self.assertEqual(len(rows), 3)
        self.assertEqual(
            (rows[0]["carc_code"], rows[0]["service_line"]), ("197", "Advanced Imaging")
        )
        self.assertEqual([r["driver_rank"] for r in rows], [1, 2, 3])

    def test_r7_veridane_authorization_appeals_are_overturnable(self):
        rows = run(self.con, "overturn_opportunity_summary", None, None, None)
        hits = [
            r
            for r in rows
            if r["is_overturnable"]
            and r["payer"] == FICTIONAL_PAYERS[0]
            and r["recommended_action"] == "appeal_with_authorization"
        ]
        self.assertTrue(hits)
        self.assertGreater(sum(r["open_denials"] for r in hits), 0)
        self.assertGreater(sum(r["expected_recovery_amount"] for r in hits), 0)
        for r in rows:
            with self.subTest(
                group=(r["payer"], r["recommended_action"], r["evidence_on_file"])
            ):
                self.assertTrue(0 <= r["historical_success_rate_pct"] <= 100)
                if not r["is_overturnable"]:
                    self.assertEqual(r["expected_recovery_amount"], 0)

    def test_the_listing_is_pseudonymized_and_matches_the_summary(self):
        listed = run(self.con, "overturnable_denials", None, None, 100000)
        self.assertTrue(listed)
        self.assertTrue(
            all(re.fullmatch(r"ID-[0-9a-f]{12}", r["claim_ref"]) for r in listed)
        )
        summary = run(self.con, "overturn_opportunity_summary")
        open_overturnable = sum(
            r["open_denials"] for r in summary if r["is_overturnable"]
        )
        self.assertEqual(len(listed), open_overturnable)
        self.assertLess(
            abs(
                sum(r["expected_recovery_amount"] for r in listed)
                - sum(r["expected_recovery_amount"] for r in summary)
            ),
            0.01 * len(summary) + 0.005 * len(listed),
        )

    def test_the_emerging_scan_flags_the_planted_authorization_shift(self):
        rows = run(self.con, "emerging_denial_shifts", 2, 12, 8, "2026-10-26")
        flagged = {(r["segment_level"], r["segment"]) for r in rows if r["is_emerging"]}
        self.assertIn(
            ("payer x root cause", f"{FICTIONAL_PAYERS[0]} / authorization"), flagged
        )
        self.assertIn(
            ("payer x service line", f"{FICTIONAL_PAYERS[0]} / Advanced Imaging"),
            flagged,
        )
        self.assertEqual(
            run(self.con, "emerging_denial_shifts"),
            run(self.con, "emerging_denial_shifts", None, None, None, "NULL"),
        )


if __name__ == "__main__":
    unittest.main()
