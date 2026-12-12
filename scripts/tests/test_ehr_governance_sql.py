"""The EHR reader views: scripts/ehr_governance_sql.py and its call
from create_governance_layer.py.

* 13 CREATE + GRANT pairs, each GRANT right after its CREATE;
* exactly the masks below; no birth date, death date, birth year, member_key,
  raw claim number, timestamp or batch column in any reader view;
* every view COMMENT says synthetic data with pseudonymization and claims no
  de-identification;
* every view runs on DuckDB over the gold tables the real gold SQL builds from
  a generated population, and returns the columns it lists;
* ehr_claim_identity_secure is one row per billable encounter and its
  claim_ref is the masked claim number;
* create_governance_layer.py runs them after the mask UDFs, and only once all
  12 gold tables exist; no view DDL lands in its file (the leak scorer's scan);
* gold_ehr_encounter_context_secure passes the MV's 18 columns through, and the
  MV's age ladder is the patients view's.

Run from the repo root:
    python3 -m unittest scripts.tests.test_ehr_governance_sql
"""

from __future__ import annotations

import re
import sys
import unittest
from pathlib import Path
from unittest import mock

REPO = Path(__file__).resolve().parents[2]
TESTS = Path(__file__).resolve().parent
for _p in (REPO / "scripts", REPO / "synthetic_data", TESTS):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import create_governance_layer as gov  # noqa: E402
import ehr_governance_sql as ehr  # noqa: E402
from test_ehr_pipeline_sql import _HAVE  # noqa: E402

C, S = "cat", "sch"
CLAIM_VIEW = "ehr_claim_identity_secure"
# What no EHR reader view may return.
NEVER_OUT = {
    "birth_date", "deceased_date", "birth_year", "member_key", "claim_id",
    "last_updated", "source_batch_id", "start_ts", "end_ts", "performed_ts",
    "effective_ts", "source_file",
}  # fmt: skip
# The masks (output column -> UDF).
MASKS = {
    "gold_ehr_patients_secure": {
        "mrn": "mask_patient_id",
        "given_name": "mask_free_text",
        "family_name": "mask_free_text",
        "address_line": "mask_free_text",
        "city": "mask_free_text",
        "zip5": "mask_free_text",
    },
    "gold_ehr_encounters_secure": {"claim_ref": "mask_identifier"},
    "gold_ehr_coverage_secure": {"member_id": "mask_patient_id"},
    CLAIM_VIEW: {"claim_ref": "mask_identifier"},
}
# The non-PHI-reader branch of each mask, as DuckDB macros. A test keeps each
# one equal to the ELSE branch of the real UDF in create_governance_layer.py.
MASK_STUBS = {
    "mask_patient_id": ("concat('PSEUDO-', substr(sha2(patient_id, 256), 1, 12))",
                        "x IS NULL THEN NULL ELSE 'PSEUDO-' || substr(sha256(x), 1, 12)"),
    "mask_identifier": ("concat('ID-', substr(sha2(identifier, 256), 1, 12))",
                        "x IS NULL THEN NULL ELSE 'ID-' || substr(sha256(x), 1, 12)"),
    "mask_free_text": ("'[REDACTED]'", "x IS NULL THEN NULL ELSE '[REDACTED]'"),
}  # fmt: skip


def _output_columns(view: str, ddl: str) -> list[str]:
    if view == CLAIM_VIEW:
        return ["encounter_id", "claim_ref"]
    listed = ddl.split(" (\n", 1)[1].split("\n)\nCOMMENT", 1)[0]
    return [ln.strip().split(" ", 1)[0].rstrip(",") for ln in listed.splitlines()]


class TestStatements(unittest.TestCase):
    def setUp(self):
        self.stmts = ehr.reader_ddl(C, S)
        self.labels = [label for label, _ in self.stmts]
        self.ddl = {
            label.removeprefix("CREATE OR REPLACE VIEW "): sql
            for label, sql in self.stmts
            if label.startswith("CREATE")
        }

    def test_thirteen_create_and_grant_pairs_each_grant_right_after_its_create(self):
        views = ehr.reader_views()
        self.assertEqual(
            views, [f"{t}_secure" for t in ehr.GOLD_EHR_TABLES] + [CLAIM_VIEW]
        )
        self.assertEqual(len(views), 13)
        self.assertEqual(views[-2:], ["gold_ehr_encounter_context_secure", CLAIM_VIEW])
        self.assertEqual(len(self.stmts), 26)
        for i, view in enumerate(views):
            with self.subTest(view=view):
                create, grant = self.stmts[2 * i], self.stmts[2 * i + 1]
                self.assertEqual(create[0], f"CREATE OR REPLACE VIEW {view}")
                self.assertTrue(
                    create[1].startswith(f"CREATE OR REPLACE VIEW {C}.{S}.{view}")
                )
                self.assertEqual(grant[0], f"GRANT SELECT ON {view} TO account users")
                self.assertEqual(
                    grant[1],
                    gov.GRANT_SELECT_VIEW_TMPL.format(catalog=C, schema=S, view=view),
                )
        self.assertEqual(ehr.GRANT_SELECT_VIEW_TMPL, gov.GRANT_SELECT_VIEW_TMPL)

    def test_each_view_reads_only_its_gold_table_and_the_mask_udfs(self):
        udfs = {name for name, _ in gov.GOVERNANCE_OBJECTS}
        for view, ddl in self.ddl.items():
            source = (
                "gold_ehr_encounters"
                if view == CLAIM_VIEW
                else view.removesuffix("_secure")
            )
            refs = set(re.findall(rf"\b{C}\.{S}\.(\w+)", ddl)) - {view}
            with self.subTest(view=view):
                self.assertIn(f"FROM {C}.{S}.{source}", ddl)
                self.assertEqual(refs - udfs, {source})

    def test_the_masks_are_exactly_spec_5_3s(self):
        for view, ddl in self.ddl.items():
            got = {
                col: fn
                for fn, _arg, col in re.findall(
                    rf"{C}\.{S}\.(mask_\w+)\((\w+)\) AS (\w+)", ddl
                )
            }
            with self.subTest(view=view):
                self.assertEqual(got, MASKS.get(view, {}))
        self.assertIn(
            "mask_identifier(claim_id)      AS claim_id",
            gov.GOLD_CLAIM_CODES_SECURE_DDL,
        )

    def test_no_view_returns_dates_of_birth_or_death_member_key_raw_claim_or_timestamps(
        self,
    ):
        from test_w30_reader_grants import RAW_IDENTIFIERS

        for view, ddl in self.ddl.items():
            out = set(_output_columns(view, ddl))
            with self.subTest(view=view):
                self.assertFalse(out & NEVER_OUT)
                self.assertFalse(out & set(RAW_IDENTIFIERS))
        self.assertIn(
            "age_band", _output_columns("x", self.ddl["gold_ehr_patients_secure"])
        )

    def test_every_comment_says_synthetic_with_pseudonymization_and_nothing_more(self):
        for view, ddl in self.ddl.items():
            comments = re.findall(r"COMMENT '([^']*)'", ddl)
            (view_comment,) = re.findall(r"^COMMENT '([^']*)'$", ddl, re.M)
            with self.subTest(view=view):
                self.assertIn(
                    "synthetic data with pseudonymization", view_comment.lower()
                )
                for text in comments:
                    self.assertNotRegex(
                        text, r"(?i)de-?identified|safe\s+harbor|hipaa[- ]compliant"
                    )

    def test_service_line_carries_fes_department_comment(self):
        for view in ("gold_ehr_encounters_secure", "gold_ehr_providers_secure",
                     "gold_ehr_encounter_context_secure"):  # fmt: skip
            with self.subTest(view=view):
                self.assertRegex(
                    self.ddl[view],
                    r"\n  service_line COMMENT '[^']*department vocabulary: equals "
                    r"ref_cpt_service_line\.department",
                )

    def test_the_claim_identity_view_is_w51_step0_d(self):
        sql = self.ddl[CLAIM_VIEW]
        self.assertIn(
            f"AS SELECT encounter_id, {C}.{S}.mask_identifier(claim_id) AS claim_ref\n"
            f"FROM {C}.{S}.gold_ehr_encounters\nWHERE billable AND claim_id IS NOT NULL",
            sql,
        )
        self.assertIn("Synthetic data with pseudonymization.", sql)

    def test_the_gold_list_is_the_pipelines_gold_folder(self):
        folder = sorted(p.stem for p in (REPO / "pipelines/ehr/gold").glob("*.sql"))
        self.assertEqual(sorted(ehr.GOLD_EHR_TABLES), folder)
        self.assertEqual(len(folder), 12)

    def test_the_context_view_passes_the_mvs_18_columns_through(self):
        from test_ehr_pipeline_sql import CONTEXT_COLUMNS

        view = "gold_ehr_encounter_context_secure"
        (spec,) = [s for s in ehr.SECURE_VIEWS if s[0] == view]
        self.assertEqual(spec[1], "gold_ehr_encounter_context")
        self.assertEqual([c[0] for c in spec[3]], [n for n, _t in CONTEXT_COLUMNS])
        self.assertTrue(all(expr is None for _n, expr, _note in spec[3]))
        self.assertIsNone(spec[4])
        self.assertIn(
            f"\nFROM {C}.{S}.gold_ehr_encounter_context", self.ddl[view] + "\n"
        )

    def test_the_patients_age_ladder_ends_at_0_17_and_keeps_null(self):
        # An earlier ladder stopped at 18-34, so an under-18 got NULL. The MV
        # uses the same ladder on the service date (test_ehr_pipeline_sql).
        self.assertEqual(
            re.findall(r"WHEN age_years >= (\d+) THEN '([^']+)'", ehr._AGE_BAND),
            [("80", "80+"), ("65", "65-79"), ("50", "50-64"), ("35", "35-49"),
             ("18", "18-34"), ("0", "0-17")],
        )  # fmt: skip
        self.assertTrue(ehr._AGE_BAND.endswith(" END"))
        self.assertNotIn("ELSE", ehr._AGE_BAND)

    def test_the_stubs_are_the_real_masks_non_reader_branch(self):
        ddls = dict(gov.GOVERNANCE_OBJECTS)
        for fn, (else_expr, _stub) in MASK_STUBS.items():
            with self.subTest(fn=fn):
                self.assertIn(f"ELSE {else_expr}\nEND", ddls[fn])


class TestGovernanceRunsThem(unittest.TestCase):
    """create_governance_layer.create_ehr_reader_views and its place in main()."""

    def _run(self, present):
        from types import SimpleNamespace as NS

        calls, checked = [], []

        def exists(full_name):
            checked.append(full_name)
            return NS(table_exists=full_name.rsplit(".", 1)[1] in present)

        w = NS(tables=NS(exists=exists))
        with mock.patch.object(
            gov, "execute", side_effect=lambda _w, _wh, _sql, label: calls.append(label)
        ):
            ran = gov.create_ehr_reader_views(w, "wh", C, S)
        self.assertEqual(checked, [f"{C}.{S}.{t}" for t in ehr.GOLD_EHR_TABLES])
        return ran, calls

    def test_all_twelve_present_runs_the_thirteen_pairs_in_order(self):
        ran, calls = self._run(ehr.GOLD_EHR_TABLES)
        self.assertTrue(ran)
        self.assertEqual(calls, [label for label, _ in ehr.reader_ddl(C, S)])

    def test_one_missing_warns_and_runs_nothing(self):
        out = []
        with mock.patch(
            "builtins.print",
            side_effect=lambda *a, **k: out.append(" ".join(map(str, a))),
        ):
            ran, calls = self._run(ehr.GOLD_EHR_TABLES[1:])
        self.assertFalse(ran)
        self.assertEqual(calls, [])
        self.assertIn("1 of 12 gold_ehr tables do not exist yet", out[0])
        self.assertIn("gold_ehr_patients", out[0])

    def test_a_warm_environment_without_the_context_mv_warns_and_runs_nothing(self):
        # The first deploy, had ehr_bootstrap not run: the 11 tables exist.
        out = []
        with mock.patch(
            "builtins.print",
            side_effect=lambda *a, **k: out.append(" ".join(map(str, a))),
        ):
            ran, calls = self._run(ehr.GOLD_EHR_TABLES[:-1])
        self.assertFalse(ran)
        self.assertEqual(calls, [])
        self.assertIn("1 of 12 gold_ehr tables do not exist yet", out[0])
        self.assertIn("(gold_ehr_encounter_context)", out[0])

    def test_main_runs_them_after_every_mask_udf(self):
        src = (REPO / "scripts" / "create_governance_layer.py").read_text(
            encoding="utf-8"
        )
        body = src.split("def main()", 1)[1]
        self.assertLess(
            body.index("governance_ddl("), body.index("create_ehr_reader_views(")
        )
        self.assertEqual(body.count("create_ehr_reader_views("), 1)
        self.assertNotIn(
            "if_missing", body.split("create_ehr_reader_views(", 1)[0][-200:]
        )

    def test_no_view_ddl_lands_in_the_scanned_governance_file(self):
        # The leak scorer reads create_governance_layer.py; the EHR
        # names must not reach it there.
        src = (REPO / "scripts" / "create_governance_layer.py").read_text(
            encoding="utf-8"
        )
        for name in ehr.reader_views() + ["claim_ref", "age_band", "performed_date"]:
            with self.subTest(name=name):
                code = re.sub(r'"""[\s\S]*?"""', "", src)
                self.assertNotIn(name, code)


from test_governance_layer import _Main  # noqa: E402


class TestMainWithTheGoldTables(_Main):
    """gov.main() with the workspace mocked (test_governance_layer's harness)."""

    def test_the_ehr_pairs_follow_every_other_governance_statement(self):
        labels = self._main(existing=ehr.GOLD_EHR_TABLES)
        ehr_labels = [label for label, _ in ehr.reader_ddl(C, S)]
        self.assertEqual(labels[-len(ehr_labels) :], ehr_labels)
        before = labels[: -len(ehr_labels)]
        for name, _ in gov.GOVERNANCE_OBJECTS:
            self.assertIn(f"CREATE OR REPLACE FUNCTION {name}", before)

    def test_a_cold_environment_without_gold_skips_them(self):
        labels = self._main(existing=())
        self.assertFalse(
            [label for label in labels if "gold_ehr" in label or "ehr_claim" in label]
        )
        self.assertIn("CREATE OR REPLACE VIEW gold_claim_codes_secure", labels)

    def test_the_if_missing_pass_never_touches_them(self):
        labels = self._main("--if-missing", existing=ehr.GOLD_EHR_TABLES)
        self.assertFalse([label for label in labels if "ehr" in label])


@unittest.skipUnless(_HAVE, "duckdb / sqlglot / pyyaml / faker not installed")
class TestViewsOnGold(unittest.TestCase):
    """Every view, transpiled to DuckDB, over the gold tables the real gold SQL
    builds from the 25-patient population (test_ehr_pipeline_sql's harness)."""

    @classmethod
    def setUpClass(cls):
        import sqlglot
        from test_ehr_pipeline_sql import _population, _rows, _run

        _batch, _bid, files, _m = _population()
        cls.con = con = _run(files)
        for fn, (_else, stub) in MASK_STUBS.items():
            con.execute(f"CREATE MACRO {fn}(x) AS CASE WHEN {stub} END")
        cls.views = {}
        for label, ddl in ehr.reader_ddl(C, S):
            if not label.startswith("CREATE"):
                continue
            view = label.removeprefix("CREATE OR REPLACE VIEW ")
            select = "SELECT " + re.split(r"\nAS SELECT\s", ddl, maxsplit=1)[1]
            select = select.replace(f"{C}.{S}.", "")
            select = re.sub(r"\bfrom_utc_timestamp\s*\(", "ehr_from_utc(", select)
            duck = sqlglot.transpile(select, read="databricks", write="duckdb")[0]
            con.execute(f"CREATE VIEW {view} AS {duck}")
            cls.views[view] = ddl
        cls.rows = {v: _rows(con, v) for v in cls.views}
        cls.gold = {
            t: _rows(con, t)
            for t in ("gold_ehr_patients", "gold_ehr_encounters", "gold_ehr_coverage")
        }

    def test_every_view_runs_and_returns_the_columns_it_lists(self):
        for view, ddl in self.views.items():
            described = self.con.execute(f"DESCRIBE {view}").fetchall()
            with self.subTest(view=view):
                self.assertEqual([c[0] for c in described], _output_columns(view, ddl))
                self.assertTrue(self.rows[view], "no rows")

    def test_no_timestamp_column_in_any_view(self):
        for view in self.views:
            types = {
                c[0]: c[1] for c in self.con.execute(f"DESCRIBE {view}").fetchall()
            }
            with self.subTest(view=view):
                self.assertFalse([c for c, t in types.items() if "TIMESTAMP" in t])
        dates = {
            c[0]: c[1]
            for c in self.con.execute("DESCRIBE gold_ehr_procedures_secure").fetchall()
        }
        self.assertEqual(dates["performed_date"], "DATE")

    def test_the_claim_identity_view_is_one_row_per_billable_encounter(self):
        import ehrgen

        rows = self.rows[CLAIM_VIEW]
        billable = [e for e in self.gold["gold_ehr_encounters"] if e["billable"]]
        self.assertEqual(len(rows), len(billable))
        self.assertEqual(len({r["encounter_id"] for r in rows}), len(rows))
        masked = {
            r[0]: r[1]
            for r in self.con.execute(
                "SELECT x, mask_identifier(x) FROM (SELECT unnest(?) AS x)",
                [[ehrgen.claim_id_for(e["encounter_id"]) for e in billable]],
            ).fetchall()
        }
        for r in rows:
            with self.subTest(encounter=r["encounter_id"]):
                self.assertEqual(
                    r["claim_ref"], masked[ehrgen.claim_id_for(r["encounter_id"])]
                )
                self.assertRegex(r["claim_ref"], r"^ID-[0-9a-f]{12}$")

    def test_encounters_claim_ref_equals_the_identity_views(self):
        ident = {r["encounter_id"]: r["claim_ref"] for r in self.rows[CLAIM_VIEW]}
        for r in self.rows["gold_ehr_encounters_secure"]:
            self.assertEqual(r["claim_ref"], ident.get(r["encounter_id"]))

    def test_age_band_is_from_the_raw_birth_date(self):
        import datetime as dt

        today = self.con.execute("SELECT current_date").fetchone()[0]
        bands = {
            r["patient_id"]: r["age_band"]
            for r in self.rows["gold_ehr_patients_secure"]
        }
        for p in self.gold["gold_ehr_patients"]:
            b = p["birth_date"]
            age = today.year - b.year - ((today.month, today.day) < (b.month, b.day))
            want = next(
                (band for low, band in ((80, "80+"), (65, "65-79"), (50, "50-64"),
                                        (35, "35-49"), (18, "18-34"), (0, "0-17"))
                 if age >= low),
                None,
            )  # fmt: skip
            with self.subTest(patient=p["patient_id"]):
                self.assertEqual(bands[p["patient_id"]], want)
        self.assertIsInstance(today, dt.date)

    def test_age_band_under_18_null_and_on_the_birthday(self):
        import datetime as dt

        import duckdb
        import sqlglot

        con = duckdb.connect()
        for fn, (_else, stub) in MASK_STUBS.items():
            con.execute(f"CREATE MACRO {fn}(x) AS CASE WHEN {stub} END")
        today = con.execute("SELECT current_date").fetchone()[0]

        def years_ago(n, days=0):
            try:
                d = today.replace(year=today.year - n)
            except ValueError:  # 29 February
                d = today.replace(year=today.year - n, day=28)
            return d + dt.timedelta(days=days)

        births = {
            "ten": years_ago(10),
            "seventeen-tomorrow-eighteen": years_ago(18, days=1),
            "eighteen-today": years_ago(18),
            "no-birth-date": None,
        }
        con.execute(
            "CREATE TABLE gold_ehr_patients (patient_id VARCHAR, mrn VARCHAR, "
            "given_name VARCHAR, family_name VARCHAR, birth_date DATE, sex VARCHAR, "
            "address_line VARCHAR, city VARCHAR, state VARCHAR, zip5 VARCHAR, "
            "zip3 VARCHAR, payer_id VARCHAR, plan_id VARCHAR, pcp_provider_id VARCHAR)"
        )
        con.executemany(
            "INSERT INTO gold_ehr_patients (patient_id, birth_date) VALUES (?, ?)",
            list(births.items()),
        )
        ddl = self.views["gold_ehr_patients_secure"]
        select = "SELECT " + re.split(r"\nAS SELECT\s", ddl, maxsplit=1)[1]
        duck = sqlglot.transpile(
            select.replace(f"{C}.{S}.", ""), read="databricks", write="duckdb"
        )[0]
        got = dict(con.execute(f"SELECT patient_id, age_band FROM ({duck})").fetchall())
        self.assertEqual(
            got,
            {
                "ten": "0-17",
                "seventeen-tomorrow-eighteen": "0-17",
                "eighteen-today": "18-34",
                "no-birth-date": None,
            },
        )

    def test_the_context_view_returns_the_mvs_rows(self):
        from test_ehr_pipeline_sql import _rows

        mv = _rows(self.con, "gold_ehr_encounter_context")
        view = self.rows["gold_ehr_encounter_context_secure"]
        self.assertGreater(len(mv), 100)
        key = lambda r: r["encounter_id"]  # noqa: E731
        self.assertEqual(sorted(view, key=key), sorted(mv, key=key))

    def test_masked_columns_hide_the_raw_values(self):
        raw = {p["patient_id"]: p for p in self.gold["gold_ehr_patients"]}
        for r in self.rows["gold_ehr_patients_secure"]:
            p = raw[r["patient_id"]]
            with self.subTest(patient=r["patient_id"]):
                for col in (
                    "given_name",
                    "family_name",
                    "address_line",
                    "city",
                    "zip5",
                ):
                    self.assertEqual(
                        r[col], "[REDACTED]" if p[col] is not None else None
                    )
                self.assertNotEqual(r["mrn"], p["mrn"])
                self.assertTrue(r["mrn"].startswith("PSEUDO-"))
        cov = {c["coverage_id"]: c for c in self.gold["gold_ehr_coverage"]}
        for r in self.rows["gold_ehr_coverage_secure"]:
            self.assertNotEqual(r["member_id"], cov[r["coverage_id"]]["member_id"])


if __name__ == "__main__":
    unittest.main()
