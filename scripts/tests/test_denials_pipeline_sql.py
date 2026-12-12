"""The denials feed pipeline.

Three layers:

1. **Wiring and shape.** The pipeline resource and the refresh job in
   bundles/pipelines/resources/denials_pipeline.yml, the six SQL files under
   pipelines/denials/, and the SQL's determinism rules (no rand(), no
   current_date(), every draw from xxhash64).
2. **Resolution (sqlglot qualify).** Each dataset is qualified in dependency
   order against the seeded reference tables' real columns, so an unresolved
   column fails here and not on a deploy.
3. **Execution (sqlglot -> DuckDB).** The REAL pipeline SQL runs on the rows the
   deploy seeds, with the clock at 2026-12-10. Two stand-ins: xxhash64 is a
   DuckDB macro over hash() and pmod a macro over %, so the draws differ from
   Spark's and the assertions are invariants with tolerances, not exact
   numbers (R6). The exact numbers come from Spark: a run of
   scripts/denials_preview_sql.py --print-select on dev's warehouse.

    python3 -m pytest scripts/tests/test_denials_pipeline_sql.py
"""

from __future__ import annotations

import functools
import importlib.util
import re
import sys
import unittest
from collections import Counter
from datetime import date, datetime, timedelta
from decimal import Decimal
from pathlib import Path
from unittest import mock

import yaml

REPO = Path(__file__).resolve().parents[2]
for _p in (REPO / "scripts", REPO / "synthetic_data"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import denials_preview_sql as P  # noqa: E402
import seed_reference_data as SEED  # noqa: E402
from docgen import REAL_INSURER_PATTERN  # noqa: E402

_HAVE_SQLGLOT = importlib.util.find_spec("sqlglot") is not None
_HAVE_DUCKDB = _HAVE_SQLGLOT and importlib.util.find_spec("duckdb") is not None

DENIALS_DIR = REPO / "pipelines" / "denials"
RESOURCE = REPO / "bundles" / "pipelines" / "resources" / "denials_pipeline.yml"
DATASETS = P.DATASETS + (("fact_denial_appeal", "gold/gold_fact_denial_appeal.sql"),)
CLOCK = "2026-12-10"
FEED_START = date(2025, 10, 1)
STATUSES = {
    "paid_first_pass",
    "paid_after_correction",
    "overturned_on_appeal",
    "written_off",
    "transferred_to_patient",
    "voided_duplicate",
    "open_denial",
    "open_correction",
    "open_appeal",
    "pending_adjudication",
}


def _sql(rel: str) -> str:
    return (DENIALS_DIR / rel).read_text(encoding="utf-8")


def _engine_body(rel: str) -> str:
    """The dataset's query with the pipeline settings filled for a local engine."""
    body = P.query_body(_sql(rel))
    body = body.replace("${ref_catalog}.${ref_schema}.", "")
    return body.replace("${denials_clock_table}", "denials_feed_clock")


def _constraints(rel: str) -> list[tuple[str, str]]:
    """(name, expression) of every CONSTRAINT ... EXPECT (expr) ON VIOLATION in a file."""
    sql = re.sub(r"--[^\n]*", "", _sql(rel))
    out = []
    for m in re.finditer(r"CONSTRAINT\s+(\w+)\s+EXPECT\s*\(", sql):
        depth, i = 1, m.end()
        while depth:
            depth += {"(": 1, ")": -1}.get(sql[i], 0)
            i += 1
        out.append((m.group(1), sql[m.end() : i - 1]))
        if not re.match(r"\s*ON\s+VIOLATION\s+FAIL\s+UPDATE", sql[i:]):
            raise AssertionError(f"{rel}: {m.group(1)} must FAIL UPDATE")
    return out


def _duck_type(sql_type: str) -> str:
    return {"STRING": "VARCHAR", "INT": "INTEGER"}.get(sql_type.upper(), sql_type)


def _seed(con, schema: str = "main") -> None:
    if schema != "main":
        con.execute(f"CREATE SCHEMA {schema}")
    for entry in SEED.seed_tables():
        cols = ", ".join(f"{c} {_duck_type(t)}" for c, t in entry["columns"])
        con.execute(f"CREATE TABLE {schema}.{entry['name']} ({cols})")
        if entry["rows"]:
            marks = ", ".join("?" for _ in entry["columns"])
            con.executemany(
                f"INSERT INTO {schema}.{entry['name']} VALUES ({marks})",
                [list(r) for r in entry["rows"]],
            )


def _connect(as_of: str | None = CLOCK):
    """DuckDB with the stand-in macros, the seeded ref tables and the clock."""
    import duckdb

    con = duckdb.connect()
    con.execute("CREATE MACRO xxhash64(s) AS CAST(hash(s) // 2 AS BIGINT)")
    con.execute("CREATE MACRO pmod(a, b) AS ((a % b) + b) % b")
    _seed(con)
    con.execute(
        "CREATE TABLE denials_feed_clock (as_of_date DATE, set_at TIMESTAMP, set_by VARCHAR)"
    )
    if as_of:
        con.execute(
            f"INSERT INTO denials_feed_clock VALUES (DATE '{as_of}', TIMESTAMP '{as_of} 05:30:00', 'test')"
        )
    return con


def _duck(sql: str) -> str:
    import sqlglot

    (out,) = sqlglot.transpile(sql, read="databricks", write="duckdb")
    return out


def _run_pipeline(con) -> None:
    for name, rel in DATASETS:
        con.execute(f"CREATE TABLE {name} AS {_duck(_engine_body(rel))}")


@functools.lru_cache(maxsize=None)
def _pipeline(as_of: str = CLOCK):
    con = _connect(as_of)
    _run_pipeline(con)
    return con


def _rows(con, sql: str) -> list[dict]:
    cur = con.execute(sql)
    cols = [d[0] for d in cur.description]
    return [dict(zip(cols, r)) for r in cur.fetchall()]


def _one(con, sql: str):
    return con.execute(sql).fetchone()


# =============================================================================
# 1. Wiring and shape
# =============================================================================


class TestPipelineResource(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.doc = yaml.safe_load(RESOURCE.read_text(encoding="utf-8"))
        cls.pipe = cls.doc["resources"]["pipelines"]["denials_pipeline"]
        cls.job = cls.doc["resources"]["jobs"]["lakercm_denials_refresh"]

    def test_the_pipeline_s_name_is_the_prefix_the_layer_finds(self):
        import create_denials_rca_layer as LAYER

        self.assertEqual(
            self.pipe["name"], LAYER.PIPELINE_PREFIX + "${var.name_suffix}"
        )

    def test_it_writes_to_the_lakercm_schema_serverless(self):
        self.assertEqual(self.pipe["catalog"], "${var.catalog}")
        self.assertEqual(self.pipe["target"], "${var.lakercm_schema}")
        for key, value in (
            ("serverless", True),
            ("edition", "ADVANCED"),
            ("channel", "CURRENT"),
            ("photon", True),
            ("continuous", False),
            ("development", True),
        ):
            self.assertEqual(self.pipe[key], value, key)
        self.assertEqual(self.pipe["event_log"]["name"], "denials_pipeline_events")

    def test_its_libraries_are_exactly_the_six_denials_files(self):
        paths = [
            (RESOURCE.parent / lib["file"]["path"]).resolve()
            for lib in self.pipe["libraries"]
        ]
        self.assertEqual(paths, [(DENIALS_DIR / rel).resolve() for _n, rel in DATASETS])
        self.assertEqual(
            sorted(paths), sorted(p.resolve() for p in DENIALS_DIR.rglob("*.sql"))
        )

    def test_configuration(self):
        self.assertEqual(
            self.pipe["configuration"],
            {
                "pipelines.environmentVersion": "4",
                "ref_catalog": "${var.catalog}",
                "ref_schema": "${var.lakercm_schema}",
                "denials_clock_table": "${var.catalog}.${var.lakercm_schema}.denials_feed_clock",
            },
        )

    def test_targets_development_and_the_dev_event_log(self):
        targets = self.doc["targets"]
        dev = targets["dev"]["resources"]["pipelines"]["denials_pipeline"]
        self.assertTrue(dev["development"])
        self.assertEqual(dev["event_log"]["name"], "denials_pipeline_events_dev")
        for target in ("staging", "prod"):
            spec = targets[target]["resources"]["pipelines"]["denials_pipeline"]
            self.assertEqual(spec, {"development": False}, target)

    def test_the_job_sets_the_clock_then_refreshes_the_pipeline(self):
        self.assertEqual(self.job["name"], "lakercm-denials-refresh${var.name_suffix}")
        set_clock, refresh = self.job["tasks"]
        self.assertEqual(set_clock["task_key"], "set_clock")
        task = set_clock["spark_python_task"]
        self.assertEqual(
            (RESOURCE.parent / task["python_file"]).resolve(),
            (REPO / "scripts" / "denials_feed_clock.py").resolve(),
        )
        self.assertEqual(
            task["parameters"],
            ["--catalog", "${var.catalog}", "--schema", "${var.lakercm_schema}"],
        )
        env = {e["environment_key"]: e["spec"] for e in self.job["environments"]}
        self.assertEqual(
            env[set_clock["environment_key"]], {"environment_version": "4"}
        )
        self.assertEqual(refresh["task_key"], "refresh")
        self.assertEqual(refresh["depends_on"], [{"task_key": "set_clock"}])
        self.assertEqual(
            refresh["pipeline_task"],
            {
                "pipeline_id": "${resources.pipelines.denials_pipeline.id}",
                "full_refresh": False,
            },
        )

    def test_the_job_runs_daily_at_0530_eastern_paused_by_the_target(self):
        self.assertEqual(
            self.job["schedule"],
            {
                "quartz_cron_expression": "0 30 5 * * ?",
                "timezone_id": "America/New_York",
                "pause_status": "${var.schedule_pause_status}",
            },
        )
        self.assertEqual(self.job["max_concurrent_runs"], 1)
        self.assertEqual(
            self.job["email_notifications"],
            {"on_failure": ["${var.notifications_email}"]},
        )


class TestSqlShape(unittest.TestCase):
    def test_each_file_defines_its_dataset_as_a_materialized_view(self):
        for name, rel in DATASETS:
            with self.subTest(rel):
                self.assertRegex(
                    _sql(rel), rf"CREATE OR REFRESH MATERIALIZED VIEW {name}\b"
                )

    def test_no_clock_or_random_function(self):
        for _name, rel in DATASETS:
            body = P.query_body(_sql(rel)).lower()
            for banned in (
                "current_date",
                "current_timestamp",
                "now(",
                "rand(",
                "random(",
                "uuid(",
            ):
                with self.subTest(rel=rel, banned=banned):
                    self.assertNotIn(banned, body)

    def test_every_draw_is_xxhash64_over_concat_ws(self):
        body = P.query_body(_sql("bronze/bronze_remit_feed_synth.sql"))
        calls = re.findall(r"xxhash64\(([^)]*)", body)
        self.assertGreater(len(calls), 30)
        for call in calls:
            self.assertTrue(call.startswith("concat_ws(':', "), call)
        salts = re.findall(r"'(\w+)'\)\), 1000000\) AS r_\w+", body)
        self.assertEqual(len(salts), len(set(salts)), Counter(salts).most_common(3))

    def test_only_bronze_reads_the_clock(self):
        for _name, rel in DATASETS:
            with self.subTest(rel):
                reads = "${denials_clock_table}" in P.query_body(_sql(rel))
                self.assertEqual(reads, rel.startswith("bronze/"))

    def test_cte_names_are_unique_across_the_files(self):
        # The preview nests each body as a CTE of one SELECT.
        names = Counter()
        for _name, rel in DATASETS:
            names.update(
                re.findall(
                    r"^\s*(?:WITH\s+)?(\w+)\s+AS\s*\(\s*$",
                    P.query_body(_sql(rel)),
                    re.M,
                )
            )
        self.assertEqual([n for n, c in names.items() if c > 1], [])
        self.assertFalse({n for n, _r in DATASETS} & set(names))

    def test_no_backslash_and_balanced_quotes(self):
        for _name, rel in DATASETS:
            body = P.query_body(_sql(rel))
            with self.subTest(rel):
                self.assertNotIn("\\", body)
                self.assertEqual(body.count("'") % 2, 0)

    def test_every_constraint_fails_the_update(self):
        counted = {rel: len(_constraints(rel)) for _n, rel in DATASETS}
        self.assertEqual(counted["bronze/bronze_remit_feed_synth.sql"], 0)
        for rel in DATASETS[1:]:
            self.assertGreater(counted[rel[1]], 0, rel)


# =============================================================================
# 2. Resolution
# =============================================================================


@unittest.skipUnless(_HAVE_SQLGLOT, "sqlglot not installed")
class TestColumnResolution(unittest.TestCase):
    def test_each_dataset_resolves_against_its_inputs(self):
        import sqlglot
        from sqlglot.optimizer.qualify import qualify

        schema = {
            e["name"]: {c: t.split("(")[0].lower() for c, t in e["columns"]}
            for e in SEED.seed_tables()
        }
        schema["denials_feed_clock"] = {
            "as_of_date": "date",
            "set_at": "timestamp",
            "set_by": "string",
        }
        for name, rel in DATASETS:
            with self.subTest(name):
                expr = qualify(
                    sqlglot.parse_one(_engine_body(rel), dialect="databricks"),
                    schema=schema,
                    dialect="databricks",
                    validate_qualify_columns=True,
                )
                schema[name] = dict.fromkeys(expr.named_selects, "string")
        fact = schema["fact_claim_line"]
        for col in (
            "claim_id",
            "line_number",
            "payer",
            "service_line",
            "remit_month",
            "carc_label",
            "root_cause_group",
            "final_status",
            "recovered_amount",
            "open_at_risk_amount",
            "recommended_action",
            "claim_first_pass_paid",
        ):
            self.assertIn(col, fact)


# =============================================================================
# 3. Execution
# =============================================================================


@unittest.skipUnless(_HAVE_DUCKDB, "sqlglot / duckdb not installed")
class TestTheFeed(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.con = _pipeline()

    def test_volume(self):
        lines, claims = _one(
            self.con, "SELECT count(*), count(DISTINCT claim_id) FROM fact_claim_line"
        )
        self.assertGreaterEqual(lines, 80_000)
        self.assertLessEqual(lines, 120_000)
        self.assertGreaterEqual(claims, 52_000)
        self.assertLessEqual(claims, 75_000)

    def test_every_silver_and_gold_expectation_holds_on_every_row(self):
        for name, rel in DATASETS[1:]:
            for constraint, expr in _constraints(rel):
                with self.subTest(dataset=name, constraint=constraint):
                    bad = _one(
                        self.con,
                        f"SELECT count(*) FROM {name} WHERE NOT coalesce({_duck(expr)}, FALSE)",
                    )
                    self.assertEqual(bad[0], 0)

    def test_keys_are_unique(self):
        for name, key in (
            ("bronze_remit_feed_synth", "claim_id, line_number"),
            ("silver_claim_lines", "claim_id, line_number"),
            ("silver_remit_adjudications", "claim_id, line_number, submission_seq"),
            ("silver_denial_appeals", "claim_id, line_number, appeal_level"),
            ("fact_claim_line", "claim_id, line_number"),
            ("fact_denial_appeal", "claim_id, line_number, appeal_level"),
        ):
            with self.subTest(name):
                total, distinct = _one(
                    self.con, f"SELECT count(*), count(DISTINCT ({key})) FROM {name}"
                )
                self.assertEqual(total, distinct)

    def test_ids(self):
        bad = _one(
            self.con,
            "SELECT count_if(NOT regexp_matches(claim_id, '^SYN-RCM-[0-9]{8}-[0-9]{5}$')), "
            "count_if(NOT regexp_matches(patient_token, '^SYN-PT-[0-9]{6}$')), "
            "count_if(NOT regexp_matches(provider_key, '^PRV-[A-Z]{3}-0[1-8]$')), "
            "count_if(encounter_id IS NOT NULL), count_if(source_system <> 'synthetic_feed_v1'), "
            "count_if(NOT is_synthetic), count_if(as_of_date <> DATE '2026-12-10') FROM fact_claim_line",
        )
        self.assertEqual(bad, (0,) * 7)

    def test_payers_and_plans_come_from_the_reference_rows(self):
        profile = {r[0]: r[1] for r in SEED_ROWS["ref_claim_payer_profile"]}
        plans = {r[0]: (r[1], r[3], r[4]) for r in SEED_ROWS["ref_claim_plan"]}
        seen = _rows(
            self.con,
            "SELECT DISTINCT payer_id, payer, plan_id, plan_type, plan_name FROM fact_claim_line",
        )
        self.assertEqual({r["payer_id"] for r in seen}, set(profile))
        self.assertEqual({r["plan_id"] for r in seen}, set(plans))
        for r in seen:
            self.assertEqual(profile[r["payer_id"]], r["payer"])
            self.assertEqual(
                plans[r["plan_id"]], (r["payer_id"], r["plan_type"], r["plan_name"])
            )

    def test_codes_are_in_the_closed_world(self):
        cpt = {r[0] for r in SEED_ROWS["ref_cpt_hcpcs"]}
        icd = {r[0] for r in SEED_ROWS["ref_icd10_cm"]}
        carc = {r[0] for r in SEED_ROWS["ref_carc"]}
        rarc = {r[0] for r in SEED_ROWS["ref_rarc"]}
        got = _rows(
            self.con,
            "SELECT DISTINCT cpt_code, primary_dx_code, carc_code, rarc_code, group_code FROM fact_claim_line",
        )
        self.assertLessEqual({r["cpt_code"] for r in got}, cpt)
        self.assertLessEqual({r["primary_dx_code"] for r in got}, icd)
        self.assertLessEqual({r["carc_code"] for r in got} - {None}, carc)
        self.assertLessEqual({r["rarc_code"] for r in got} - {None}, rarc)
        self.assertLessEqual(
            {r["group_code"] for r in got} - {None}, {"CO", "PR", "OA", "PI"}
        )
        # Contractual and patient-responsibility codes are never a denial.
        self.assertFalse({r["carc_code"] for r in got} & {"45", "1", "2", "3"})

    def test_group_and_rarc_are_ref_carc_rca_s_defaults(self):
        rca = {r[0]: (r[1], r[2]) for r in SEED_ROWS["ref_carc_rca"]}
        for r in _rows(
            self.con,
            "SELECT DISTINCT carc_code, group_code, rarc_code FROM fact_claim_line WHERE is_initially_denied",
        ):
            self.assertEqual(rca[r["carc_code"]], (r["group_code"], r["rarc_code"]), r)

    def test_final_status_and_resolution_path(self):
        got = dict(
            self.con.execute(
                "SELECT final_status, count(*) FROM fact_claim_line GROUP BY 1"
            ).fetchall()
        )
        self.assertEqual(set(got), STATUSES)
        paths = {
            r["final_status"]: r["paths"]
            for r in _rows(
                self.con,
                "SELECT final_status, list(DISTINCT resolution_path ORDER BY resolution_path) AS paths "
                "FROM fact_claim_line GROUP BY 1",
            )
        }
        self.assertEqual(paths["paid_after_correction"], ["corrected_claim", "rebill"])
        self.assertEqual(paths["overturned_on_appeal"], ["appeal"])
        self.assertEqual(paths["written_off"], ["write_off"])
        self.assertEqual(paths["voided_duplicate"], ["void"])
        self.assertEqual(paths["pending_adjudication"], ["none"])

    def test_the_money_invariants_hold_on_every_line(self):
        bad = _one(
            self.con,
            "SELECT count_if(final_status = 'paid_first_pass' AND billed_amount <> paid_amount "
            "+ expected_patient_resp_amount + contractual_adjustment_amount), "
            "count_if(is_initially_denied AND final_status <> 'voided_duplicate' AND recovered_amount "
            "+ written_off_amount + transferred_to_patient_amount + open_at_risk_amount <> expected_payment_amount), "
            "count_if(is_initially_denied AND final_status <> 'voided_duplicate' AND (CAST(recovered_amount > 0 AS INT) "
            "+ CAST(written_off_amount > 0 AS INT) + CAST(transferred_to_patient_amount > 0 AS INT) "
            "+ CAST(open_at_risk_amount > 0 AS INT)) <> 1), "
            "count_if(expected_payment_amount <= 0), "
            "count_if(final_status = 'voided_duplicate' AND (denied_expected_amount <> 0 OR recovered_amount "
            "+ written_off_amount + transferred_to_patient_amount + open_at_risk_amount <> 0)), "
            "count_if(expected_payment_amount <> expected_allowed_amount - expected_patient_resp_amount), "
            "count_if(contractual_adjustment_amount <> billed_amount - expected_allowed_amount) "
            "FROM fact_claim_line",
        )
        self.assertEqual(bad, (0,) * 7)

    def test_billed_is_the_chargemaster_price_times_units(self):
        price = {r[0]: r[1] for r in SEED_ROWS["ref_charge_master"]}
        for r in _rows(
            self.con,
            "SELECT DISTINCT cpt_code, units, billed_amount FROM fact_claim_line",
        ):
            self.assertEqual(r["billed_amount"], price[r["cpt_code"]] * r["units"], r)

    def test_every_remit_pass_balances(self):
        bad = _one(
            self.con,
            "SELECT count_if(billed_amount <> paid_amount + patient_resp_amount "
            "+ contractual_adjustment_amount + denied_amount) FROM silver_remit_adjudications",
        )
        self.assertEqual(bad[0], 0)

    def test_no_event_is_dated_on_or_after_the_clock(self):
        clock = date.fromisoformat(CLOCK)
        for name in (
            "silver_claim_lines",
            "silver_remit_adjudications",
            "silver_denial_appeals",
            "fact_claim_line",
            "fact_denial_appeal",
        ):
            cols = [
                r[0]
                for r in self.con.execute(
                    f"SELECT column_name FROM information_schema.columns WHERE table_name = '{name}' "
                    "AND (data_type LIKE 'DATE%' OR data_type LIKE 'TIMESTAMP%') "
                    "AND column_name NOT IN ('as_of_date', 'appeal_deadline')"
                ).fetchall()
            ]
            self.assertTrue(cols, name)
            for col in cols:
                with self.subTest(table=name, column=col):
                    latest = _one(self.con, f"SELECT max({col}) FROM {name}")[0]
                    if isinstance(latest, datetime):
                        latest = latest.date()
                    self.assertTrue(latest is None or latest < clock, latest)

    def test_service_dates_run_from_the_start_through_the_day_before_the_clock(self):
        # DuckDB's date + interval is a TIMESTAMP (Spark's date_add is a DATE).
        first, last = _one(
            self.con,
            "SELECT CAST(min(service_date) AS DATE), CAST(max(service_date) AS DATE) FROM fact_claim_line",
        )
        self.assertEqual(first, FEED_START)
        self.assertEqual(last, date.fromisoformat(CLOCK) - timedelta(days=1))

    def test_per_payer_denial_rate_is_four_to_thirteen_percent(self):
        for r in _rows(
            self.con,
            "SELECT payer, avg(CAST(is_initially_denied AS INT)) AS rate FROM fact_claim_line "
            "WHERE is_adjudicated GROUP BY payer",
        ):
            with self.subTest(r["payer"]):
                self.assertGreaterEqual(r["rate"], 0.04)
                self.assertLessEqual(r["rate"], 0.13)

    def test_no_string_value_names_a_real_insurer(self):
        for name, _rel in DATASETS:
            cols = [
                r[0]
                for r in self.con.execute(
                    f"SELECT column_name FROM information_schema.columns WHERE table_name = '{name}' "
                    "AND data_type = 'VARCHAR'"
                ).fetchall()
            ]
            for col in cols:
                for (value,) in self.con.execute(
                    f"SELECT DISTINCT {col} FROM {name}"
                ).fetchall():
                    if value is not None and len(value) < 200:
                        self.assertIsNone(
                            REAL_INSURER_PATTERN.search(value), f"{name}.{col}: {value}"
                        )

    def test_no_column_is_named_like_a_person_s_details(self):
        banned = re.compile(
            r"(^|_)(name|first_name|last_name|full_name|dob|birth\w*|address\w*|street|zip\w*|postal\w*|"
            r"phone|email|ssn|member\w*|mrn|subscriber\w*)(_|$)"
        )
        allowed = {"plan_name"}
        for name, _rel in DATASETS:
            cols = [
                r[0]
                for r in self.con.execute(
                    f"SELECT column_name FROM information_schema.columns WHERE table_name = '{name}'"
                ).fetchall()
            ]
            for col in cols:
                with self.subTest(table=name, column=col):
                    self.assertTrue(col in allowed or not banned.search(col))

    def test_every_denial_has_a_path_and_the_closed_vocabulary(self):
        bad = _one(
            self.con,
            "SELECT count_if(carc_code IS NOT NULL AND planted_rule IS NULL), "
            "count_if(carc_code IS NULL AND planted_rule IS NOT NULL) FROM bronze_remit_feed_synth",
        )
        self.assertEqual(bad, (0, 0))
        actions = {
            r[0]
            for r in self.con.execute(
                "SELECT DISTINCT recommended_action FROM fact_claim_line"
            ).fetchall()
        }
        self.assertLessEqual(
            actions,
            {
                "none",
                "appeal_with_authorization",
                "appeal_with_clinical_notes",
                "appeal_with_timely_filing_proof",
                "submit_corrected_claim",
                "verify_eligibility_and_rebill",
                "bill_patient",
                "write_off",
                "void_duplicate",
                "request_retro_authorization",
            },
        )

    def test_appeals_match_the_lines(self):
        bad = _one(
            self.con,
            "SELECT count_if(f.appeal_levels <> coalesce(a.n, 0)), count_if(f.appeal_filed <> (coalesce(a.n, 0) > 0)) "
            "FROM fact_claim_line f LEFT JOIN (SELECT claim_id, line_number, count(*) AS n FROM fact_denial_appeal "
            "GROUP BY ALL) a USING (claim_id, line_number)",
        )
        self.assertEqual(bad, (0, 0))
        levels = dict(
            self.con.execute(
                "SELECT appeal_level, count(*) FROM fact_denial_appeal GROUP BY 1"
            ).fetchall()
        )
        self.assertGreater(levels.get(1, 0), levels.get(2, 0))
        self.assertGreater(levels.get(2, 0), 0)


def _rate(con, where: str, denied: str) -> float:
    n, k = _one(
        con,
        f"SELECT count(*), count_if({denied}) FROM bronze_remit_feed_synth WHERE {where}",
    )
    if not n:
        raise AssertionError(f"no lines where {where}")
    return k / n


@unittest.skipUnless(_HAVE_DUCKDB, "sqlglot / duckdb not installed")
class TestThePlantedCauses(unittest.TestCase):
    """Each planted story (S1-S6) is at least 3x its own baseline in its window."""

    @classmethod
    def setUpClass(cls):
        cls.con = _pipeline()

    def assertAtLeast3x(self, window: float, baseline: float):
        self.assertGreater(window, 0)
        self.assertGreaterEqual(window, 3 * baseline, (window, baseline))

    def test_s1_veridane_advanced_imaging_authorization(self):
        imaging = (
            "payer_id = 'payer-veridane' AND cpt_code IN ('70551', '72148', '73721')"
        )
        self.assertAtLeast3x(
            _rate(
                self.con,
                f"{imaging} AND service_date >= DATE '2026-09-14'",
                "carc_code = '197'",
            ),
            _rate(
                self.con,
                f"{imaging} AND service_date BETWEEN DATE '2026-02-15' AND DATE '2026-09-13'",
                "carc_code = '197'",
            ),
        )
        # 60% lack the auth number in the window (a few lines go to earlier
        # rules first), and 45% of those have the approved auth on file.
        window = f"{imaging} AND service_date >= DATE '2026-09-14'"
        self.assertGreaterEqual(_rate(self.con, window, "carc_code = '197'"), 0.45)
        on_file = _rate(
            self.con,
            f"{window} AND carc_code = '197'",
            "prior_auth_status = 'obtained_not_on_claim'",
        )
        self.assertGreater(on_file, 0.35)
        self.assertLess(on_file, 0.55)
        self.assertEqual(
            _rate(
                self.con,
                f"{imaging} AND service_date < DATE '2026-02-15'",
                "carc_code = '197'",
            ),
            0,
        )

    def test_s2_kestrel_orthopedics_modifier_and_mix(self):
        em = "payer_id = 'payer-kestrel' AND template_id = 'T14' AND line_number = 1"
        self.assertAtLeast3x(
            _rate(
                self.con,
                f"{em} AND service_date >= DATE '2026-08-01'",
                "carc_code = '4'",
            ),
            _rate(
                self.con,
                f"{em} AND service_date < DATE '2026-08-01'",
                "carc_code = '4'",
            ),
        )
        mix = "template_id IN ('T14', 'T15')"
        after = _rate(
            self.con,
            "payer_id = 'payer-kestrel' AND service_date >= DATE '2026-08-01'",
            mix,
        )
        before = _rate(
            self.con,
            "payer_id = 'payer-kestrel' AND service_date < DATE '2026-08-01'",
            mix,
        )
        self.assertGreater(after, 1.8 * before)

    def test_s3_oakhollow_physical_therapy_benefit_maximum(self):
        pt = "payer_id = 'payer-oakhollow' AND cpt_code = '97110'"
        self.assertAtLeast3x(
            _rate(
                self.con,
                f"{pt} AND service_date >= DATE '2026-10-01'",
                "carc_code = '119'",
            ),
            _rate(
                self.con,
                f"{pt} AND service_date BETWEEN DATE '2026-04-15' AND DATE '2026-05-31'",
                "carc_code = '119'",
            ),
        )
        # The rise itself, not only the ratio (the counts are small): the
        # planted P(PR-119) is 0.21-0.25 from October and 0.03-0.06 in
        # April-May; a few lines go to earlier rules first.
        late = _rate(
            self.con, f"{pt} AND service_date >= DATE '2026-10-01'", "carc_code = '119'"
        )
        self.assertGreaterEqual(late, 0.12)
        early = _rate(
            self.con,
            f"{pt} AND service_date BETWEEN DATE '2026-04-15' AND DATE '2026-05-31'",
            "carc_code = '119'",
        )
        self.assertLessEqual(early, 0.09)
        self.assertEqual(
            _rate(
                self.con,
                f"{pt} AND service_date < DATE '2026-04-15'",
                "carc_code = '119'",
            ),
            0,
        )
        self.assertEqual(
            _rate(
                self.con,
                "payer_id <> 'payer-oakhollow'",
                "planted_rule = 'pt_benefit_maximum'",
            ),
            0,
        )

    def test_s4_charge_entry_backlog_hits_only_the_90_day_payers(self):
        dept = "department IN ('Emergency', 'Imaging') AND payer_id IN ('payer-veridane', 'payer-oakhollow')"
        self.assertAtLeast3x(
            _rate(
                self.con,
                f"{dept} AND service_date BETWEEN DATE '2026-02-15' AND DATE '2026-03-31'",
                "carc_code = '29'",
            ),
            _rate(
                self.con,
                f"{dept} AND service_date BETWEEN DATE '2026-04-01' AND DATE '2026-05-31'",
                "carc_code = '29'",
            ),
        )
        backlog_denied_elsewhere = _one(
            self.con,
            "SELECT count(*) FROM bronze_remit_feed_synth WHERE carc_code = '29' "
            "AND submission_lag_days BETWEEN 95 AND 119 "
            "AND payer_id NOT IN ('payer-veridane', 'payer-oakhollow')",
        )[0]
        self.assertEqual(backlog_denied_elsewhere, 0)
        # And the backlog window doesn't raise CO-29 at the longer-window
        # payers (Kestrel's is 120 days): only the ordinary 0.3% long tail.
        for payer in ("payer-kestrel", "payer-solvara", "payer-silver-harbor"):
            with self.subTest(payer):
                self.assertLessEqual(
                    _rate(
                        self.con,
                        f"department IN ('Emergency', 'Imaging') AND payer_id = '{payer}' "
                        "AND service_date BETWEEN DATE '2026-02-15' AND DATE '2026-03-31'",
                        "carc_code = '29'",
                    ),
                    0.02,
                )

    def test_s5_silver_harbor_plan_year_eligibility(self):
        sh = "payer_id = 'payer-silver-harbor'"
        self.assertAtLeast3x(
            _rate(
                self.con,
                f"{sh} AND service_date BETWEEN DATE '2026-01-02' AND DATE '2026-02-15'",
                "carc_code IN ('27', '31')",
            ),
            _rate(
                self.con,
                f"{sh} AND service_date NOT BETWEEN DATE '2026-01-02' AND DATE '2026-02-15'",
                "carc_code IN ('27', '31')",
            ),
        )
        # Claim level: every line of an eligibility-denied claim is denied the
        # same, unless a line-level duplicate (CO-18, first in the cascade) came first.
        mixed = _one(
            self.con,
            "SELECT count(*) FROM (SELECT claim_id FROM bronze_remit_feed_synth GROUP BY claim_id "
            "HAVING count_if(planted_rule = 'eligibility') > 0 "
            "AND count_if(planted_rule IN ('eligibility', 'duplicate')) < count(*))",
        )[0]
        self.assertEqual(mixed, 0)

    def test_s6_diagnosis_specificity(self):
        parent = "primary_dx_code IN ('M54.5', 'M25.56', 'J45.9')"
        self.assertAtLeast3x(
            _rate(self.con, parent, "carc_code = '146'"),
            _rate(self.con, f"NOT ({parent})", "carc_code = '146'"),
        )
        sh = _rate(
            self.con,
            f"{parent} AND payer_id = 'payer-silver-harbor'",
            "planted_rule = 'diagnosis_specificity'",
        )
        others = _rate(
            self.con,
            f"{parent} AND payer_id <> 'payer-silver-harbor'",
            "planted_rule = 'diagnosis_specificity'",
        )
        self.assertGreater(sh, others)

    def test_the_veridane_volume_story(self):
        # One row per claim (its first line), weekdays only (2025-09-28 is a Sunday).
        share = (
            "SELECT avg(CAST(payer_id = 'payer-veridane' AS INT)) FROM bronze_remit_feed_synth "
            "WHERE line_number = 1 AND pmod(datediff('day', DATE '2025-09-28', service_date), 7) BETWEEN 1 AND 5 "
            "AND service_date {} DATE '2026-10-01'"
        )
        after = _one(self.con, share.format(">="))[0]
        before = _one(self.con, share.format("<"))[0]
        # 6 of 186 weekday slots: 0.22 -> about 0.245.
        self.assertGreater(after, before + 0.01)

    def test_the_residual_mix_follows_ref_denial_base_rates(self):
        expected = Counter()
        for payer_id, _payer, _carc, rate in SEED_ROWS["ref_denial_base_rates"]:
            expected[payer_id] += rate
        for r in _rows(
            self.con,
            "SELECT payer_id, avg(CAST(coalesce(planted_rule = 'residual', FALSE) AS INT)) AS rate "
            "FROM bronze_remit_feed_synth GROUP BY payer_id",
        ):
            with self.subTest(r["payer_id"]):
                # Earlier rules take some lines first, so the residual share is
                # at most its rate and not far below it.
                self.assertLessEqual(r["rate"], expected[r["payer_id"]] * 1.15)
                self.assertGreaterEqual(r["rate"], expected[r["payer_id"]] * 0.6)


@unittest.skipUnless(_HAVE_DUCKDB, "sqlglot / duckdb not installed")
class TestDeterminismAndHistory(unittest.TestCase):
    def _digest(self, con, table: str = "fact_claim_line") -> str:
        return _one(
            con,
            f"SELECT md5(string_agg(CAST(t AS VARCHAR), '|' ORDER BY CAST(t AS VARCHAR))) FROM {table} t",
        )[0]

    def test_two_runs_are_identical(self):
        again = _connect(CLOCK)
        _run_pipeline(again)
        for table in (
            "bronze_remit_feed_synth",
            "fact_claim_line",
            "fact_denial_appeal",
        ):
            with self.subTest(table):
                self.assertEqual(
                    self._digest(_pipeline(), table), self._digest(again, table)
                )

    def test_moving_the_clock_30_days_leaves_old_lines_unchanged(self):
        later = (date.fromisoformat(CLOCK) + timedelta(days=30)).isoformat()
        cutoff = (date.fromisoformat(CLOCK) - timedelta(days=200)).isoformat()
        old = _pipeline()
        new = _pipeline(later)
        cols = [
            r[0]
            for r in old.execute(
                "SELECT column_name FROM information_schema.columns WHERE table_name = 'fact_claim_line' "
                "AND column_name <> 'as_of_date' ORDER BY ordinal_position"
            ).fetchall()
        ]
        query = (
            f"SELECT {', '.join(cols)} FROM fact_claim_line WHERE first_remit_date < DATE '{cutoff}' "
            "ORDER BY claim_id, line_number"
        )
        before = old.execute(query).fetchall()
        after = new.execute(query).fetchall()
        self.assertGreater(len(before), 30_000)
        # Count the changed rows rather than diffing two 40k-row lists
        # (unittest's list diff is quadratic).
        changed = [a for a, b in zip(before, after) if a != b]
        self.assertEqual(len(after), len(before))
        self.assertEqual(len(changed), 0, changed[:2])
        grew = (
            _one(new, "SELECT count(*) FROM fact_claim_line")[0]
            - _one(old, "SELECT count(*) FROM fact_claim_line")[0]
        )
        self.assertGreater(grew, 5_000)

    def test_an_empty_clock_makes_an_empty_feed(self):
        con = _connect(None)
        _run_pipeline(con)
        for name, _rel in DATASETS:
            with self.subTest(name):
                self.assertEqual(_one(con, f"SELECT count(*) FROM {name}")[0], 0)


@unittest.skipUnless(_HAVE_DUCKDB, "sqlglot / duckdb not installed")
class TestThePreviewSelect(unittest.TestCase):
    """scripts/denials_preview_sql.py --print-select: the pre-merge read."""

    @classmethod
    def setUpClass(cls):
        import duckdb

        cls.con = duckdb.connect()
        cls.con.execute("CREATE MACRO xxhash64(s) AS CAST(hash(s) // 2 AS BIGINT)")
        cls.con.execute("CREATE MACRO pmod(a, b) AS ((a % b) + b) % b")
        _seed(cls.con, "lakercm_dev")

    def _preview(self, read: str) -> list[tuple]:
        text = P.compose("memory", "lakercm_dev", CLOCK, read)
        return self.con.execute(_duck(text)).fetchall()

    def test_each_read_equals_the_same_read_over_the_pipeline_s_tables(self):
        for read in sorted(P.READS):
            with self.subTest(read):
                direct = P.READS[read].format(ref="main")
                self.assertEqual(
                    self._preview(read), _pipeline().execute(_duck(direct)).fetchall()
                )

    def test_the_reads_answer(self):
        (r1,) = self._preview("r1")
        self.assertEqual(r1[0], date.fromisoformat(CLOCK))
        self.assertEqual(
            r1[1].date() if isinstance(r1[1], datetime) else r1[1], date(2026, 12, 9)
        )
        self.assertEqual(len(self._preview("r2")), 55)
        self.assertEqual(self._preview("r3"), [(0, 0)])
        self.assertEqual(self._preview("r4"), [(0, 0, 0)])

    def test_every_read_is_guard_clean_and_names_the_schema(self):
        for read in sorted(P.READS):
            text = P.compose("dev_catalog", "lakercm_dev", "2026-12-11", read)
            with self.subTest(read):
                self.assertEqual(P.guard_problems(text, "lakercm_dev"), [])
                self.assertTrue(text.startswith("WITH\nbronze_remit_feed_synth AS ("))
                self.assertIn("dev_catalog.lakercm_dev.ref_claim_payer_profile", text)
                self.assertIn(
                    "(SELECT DATE'2026-12-11' AS as_of_date) AS preview_clock", text
                )
                self.assertNotIn("${", text)
                self.assertNotIn(";", text)

    def test_the_guard_check_catches_each_problem(self):
        good = P.compose("c", "lakercm_dev", CLOCK, "r1")
        for bad, why in (
            (good + ";", "semicolon"),
            (good.replace("SELECT max(", "SELECT -- x\nmax(", 1), "comment"),
            (good.replace("'synthetic_feed_v1'", "'it\\'s'", 1), "backslash"),
            (good.replace("trim(", "replace(", 1), "replace("),
            (
                good.replace(
                    "FROM fact_claim_line LIMIT 1",
                    "FROM fact_claim_line UNION SELECT 1 AS update",
                    1,
                ),
                "update",
            ),
            (good.replace("count(*) AS lines", "count(*) AS set", 1), "set"),
            ("SELECT 1 FROM lakercm_dev.x", "WITH"),
            (good.replace("lakercm_dev", "lakercm_prod"), "schema"),
        ):
            with self.subTest(why):
                self.assertNotEqual(P.guard_problems(bad, "lakercm_dev"), [])

    def test_compose_refuses_bad_arguments(self):
        for args in (
            ("bad-catalog", "lakercm_dev", CLOCK, "r2"),
            ("c", "lakercm dev", CLOCK, "r2"),
            ("c", "lakercm_dev", "20261210", "r2"),
            ("c", "lakercm_dev", "2026-13-40", "r2"),
            ("c", "lakercm_dev", CLOCK, "r9"),
        ):
            with self.subTest(args):
                with self.assertRaises(ValueError):
                    P.compose(*args)

    def test_main_prints_one_select_or_exits_2(self):
        import contextlib
        import io

        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            rc = P.main(
                [
                    "--print-select",
                    "--catalog",
                    "c",
                    "--schema",
                    "lakercm_dev",
                    "--as-of",
                    CLOCK,
                ]
            )
        self.assertEqual(rc, 0)
        self.assertTrue(out.getvalue().startswith("WITH\n"))
        self.assertIn("count_if(carc_code = '197') AS co197", out.getvalue())
        err = io.StringIO()
        with contextlib.redirect_stderr(err), contextlib.redirect_stdout(io.StringIO()):
            rc = P.main(
                ["--print-select", "--catalog", "c;", "--schema", "lakercm_dev"]
            )
        self.assertEqual(rc, 2)
        self.assertIn("catalog", err.getvalue())

    def test_a_pipeline_setting_the_preview_can_t_fill_is_refused(self):
        real = P.query_body

        def body_with_a_new_setting(sql: str) -> str:
            return real(sql).replace(
                "FROM bronze_remit_feed_synth b", "FROM ${other_table} b", 1
            )

        with mock.patch.object(P, "query_body", body_with_a_new_setting):
            with self.assertRaisesRegex(P.PreviewError, "pipeline setting"):
                P.compose("c", "lakercm_dev", CLOCK, "r1")


SEED_ROWS = {e["name"]: [tuple(r) for r in e["rows"]] for e in SEED.seed_tables()}
# The money tests compare DECIMALs exactly: the seeded prices are Decimals.
assert all(isinstance(r[1], Decimal) for r in SEED_ROWS["ref_charge_master"])


if __name__ == "__main__":
    unittest.main()
