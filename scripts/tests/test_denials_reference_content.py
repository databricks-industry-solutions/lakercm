"""Content tests for the denials RCA reference tables.

scripts/denials_reference_content.py is pure data: 4 tables in the SEED_TABLES
seam the reference seed consumes. These tests pin that shape and the seed's
registration of the module, the 1:1 covers (ref_carc, ref_cpt_hcpcs,
FICTIONAL_PAYERS), the closed vocabularies and rows, the residual denial mix,
and the one CARC -> (group, RARC) mapping shared with ref_claim_denial_rule.
No workspace calls. Run:

    python3 -m unittest scripts.tests.test_denials_reference_content
"""

from __future__ import annotations

import ast
import importlib.util
import math
import re
import sys
import unittest
from collections import defaultdict
from pathlib import Path
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "scripts"))
sys.path.insert(0, str(REPO_ROOT / "synthetic_data"))

import claims_reference_content as C  # noqa: E402
import denials_reference_content as D  # noqa: E402
import docgen  # noqa: E402
import ehr_reference_content  # noqa: E402
import seed_reference_data as seed  # noqa: E402
from denial_code_content import CARC_RULES  # noqa: E402
from payer_policy_content import FICTIONAL_PAYERS, POLICIES  # noqa: E402

MODULE_PATH = REPO_ROOT / "scripts" / "denials_reference_content.py"

# name -> (key columns, row count).
EXPECTED_TABLES = {
    "ref_carc_rca": (("carc_code",), 22),
    "ref_cpt_service_line": (("cpt_code",), 25),
    "ref_payer_claim_terms": (("payer_id",), 5),
    "ref_denial_base_rates": (("payer_id", "carc_code"), 33),
}
# The MERGE log line each table prints in the CD's reference_data section
# (default nouns).
EXPECTED_MERGE_LABELS = {
    "ref_carc_rca": "MERGE 22 carc rca rows (writes only changes)",
    "ref_cpt_service_line": "MERGE 25 cpt service line rows (writes only changes)",
    "ref_payer_claim_terms": "MERGE 5 payer claim terms rows (writes only changes)",
    "ref_denial_base_rates": "MERGE 33 denial base rates rows (writes only changes)",
}
SEAM_KEYS = {"name", "ddl", "columns", "key_columns", "owns_table", "rows"}
PYTHON_TYPE = {"STRING": str, "INT": int, "BOOLEAN": bool, "DOUBLE": float}

# Transcribed: (group, RARC, root_cause_group, cycle_stage,
# controllability, appealable, correctable, evidence_needed, default_action).
# CARC 50 has no RARC: its default is "CO-50, no RARC".
SPEC_CARC_RCA = {
    "197": ("CO", "M62", "authorization", "front_end", "controllable", True, False, "approved authorization", "appeal_with_authorization"),
    "27": ("CO", "N30", "eligibility", "front_end", "controllable", False, True, "active coverage", "verify_eligibility_and_rebill"),
    "31": ("CO", "N382", "registration", "front_end", "controllable", False, True, "corrected claim data", "submit_corrected_claim"),
    "22": ("OA", "MA04", "coordination_of_benefits", "front_end", "controllable", False, True, "active coverage", "verify_eligibility_and_rebill"),
    "4": ("CO", "N822", "coding_modifier", "mid_cycle", "controllable", False, True, "corrected claim data", "submit_corrected_claim"),
    "11": ("CO", "M76", "coding_diagnosis", "mid_cycle", "controllable", True, True, "corrected claim data", "submit_corrected_claim"),
    "146": ("CO", "M81", "coding_diagnosis", "mid_cycle", "controllable", False, True, "corrected claim data", "submit_corrected_claim"),
    "16": ("CO", "N290", "claim_data_quality", "mid_cycle", "controllable", False, True, "corrected claim data", "submit_corrected_claim"),
    "97": ("CO", "N20", "bundling", "mid_cycle", "partially_controllable", True, True, "corrected claim data", "submit_corrected_claim"),
    "252": ("CO", "M127", "documentation", "mid_cycle", "controllable", True, False, "signed clinical notes", "appeal_with_clinical_notes"),
    "50": ("CO", None, "medical_necessity", "mid_cycle", "partially_controllable", True, False, "signed clinical notes", "appeal_with_clinical_notes"),
    "55": ("CO", None, "medical_necessity", "payer", "uncontrollable", True, False, "signed clinical notes", "appeal_with_clinical_notes"),
    "151": ("CO", "N640", "frequency_limit", "mid_cycle", "partially_controllable", True, False, "signed clinical notes", "appeal_with_clinical_notes"),
    "119": ("PR", "N130", "benefit_maximum", "payer", "uncontrollable", False, False, "none", "bill_patient"),
    "96": ("CO", "N130", "non_covered", "payer", "uncontrollable", False, False, "none", "write_off"),
    "204": ("PR", "N130", "non_covered", "payer", "uncontrollable", False, False, "none", "bill_patient"),
    "18": ("CO", "M86", "duplicate", "back_end", "controllable", False, False, "none", "void_duplicate"),
    "29": ("CO", None, "timely_filing", "back_end", "controllable", True, False, "clearinghouse acceptance report", "appeal_with_timely_filing_proof"),
    "45": ("CO", None, "contractual", None, None, False, False, "none", "none"),
    "1": ("PR", None, "patient_responsibility", None, None, False, False, "none", "none"),
    "2": ("PR", None, "patient_responsibility", None, None, False, False, "none", "none"),
    "3": ("PR", None, "patient_responsibility", None, None, False, False, "none", "none"),
}  # fmt: skip

# The closed vocabularies; every value is used by some row.
ROOT_CAUSE_GROUPS = {
    "authorization", "eligibility", "registration", "coordination_of_benefits",
    "coding_modifier", "coding_diagnosis", "claim_data_quality", "bundling",
    "documentation", "medical_necessity", "frequency_limit", "benefit_maximum",
    "non_covered", "duplicate", "timely_filing", "contractual",
    "patient_responsibility",
}  # fmt: skip
CYCLE_STAGES = {"front_end", "mid_cycle", "back_end", "payer"}
CONTROLLABILITY = {"controllable", "partially_controllable", "uncontrollable"}
EVIDENCE = {
    "approved authorization", "signed clinical notes",
    "clearinghouse acceptance report", "corrected claim data", "active coverage",
    "none",
}  # fmt: skip
OWNER_FUNCTIONS = {
    "Patient access (scheduling and authorization)",
    "Patient access (registration)", "Coding", "Clinical documentation",
    "Billing (charge entry)", "Billing (claims follow-up)",
    "Patient financial services", "Contracting",
}  # fmt: skip
ACTIONS = {
    "appeal_with_authorization", "appeal_with_clinical_notes",
    "appeal_with_timely_filing_proof", "submit_corrected_claim",
    "verify_eligibility_and_rebill", "bill_patient", "write_off",
    "void_duplicate", "none",
}  # fmt: skip
# The evidence each action rests on.
ACTION_EVIDENCE = {
    "appeal_with_authorization": "approved authorization",
    "appeal_with_clinical_notes": "signed clinical notes",
    "appeal_with_timely_filing_proof": "clearinghouse acceptance report",
    "submit_corrected_claim": "corrected claim data",
    "verify_eligibility_and_rebill": "active coverage",
    "bill_patient": "none",
    "write_off": "none",
    "void_duplicate": "none",
    "none": "none",
}
NOT_DENIALS = {"45", "1", "2", "3"}
_ACCESS = "Patient access (registration)"
_CLINICAL = "Clinical documentation"
_FOLLOW_UP = "Billing (claims follow-up)"
_PFS = "Patient financial services"
OWNER_BY_ROOT_CAUSE = {
    "authorization": "Patient access (scheduling and authorization)",
    "eligibility": _ACCESS,
    "registration": _ACCESS,
    "coordination_of_benefits": _ACCESS,
    "coding_modifier": "Coding",
    "coding_diagnosis": "Coding",
    "bundling": "Coding",
    "claim_data_quality": "Billing (charge entry)",
    "documentation": _CLINICAL,
    "medical_necessity": _CLINICAL,
    "frequency_limit": _CLINICAL,
    "duplicate": _FOLLOW_UP,
    "timely_filing": _FOLLOW_UP,
    "benefit_maximum": _PFS,
    "patient_responsibility": _PFS,
    "contractual": "Contracting",
    "non_covered": {"write_off": "Contracting", "bill_patient": _PFS},
}

# code -> (service_line, department).
SPEC_SERVICE_LINES = {
    **dict.fromkeys(("70551", "72148", "73721"), ("Advanced Imaging", "Imaging")),
    "71046": ("Standard Imaging", "Imaging"),
    **dict.fromkeys(
        ("99203", "99204", "99213", "99214", "J1885", "J3420"),
        ("Primary Care", "Primary Care"),
    ),
    **dict.fromkeys(("G0439", "G0008", "90471"), ("Preventive", "Primary Care")),
    **dict.fromkeys(
        ("36415", "80053", "80061", "83036", "85025"), ("Laboratory", "Laboratory")
    ),
    "93000": ("Cardiology", "Cardiology"),
    "97110": ("Rehabilitation", "Physical Therapy"),
    "20610": ("Orthopedics", "Orthopedics"),
    "45378": ("Gastroenterology", "Gastroenterology"),
    **dict.fromkeys(("99283", "99285"), ("Emergency", "Emergency")),
    "A0428": ("Transport", "Ambulance"),
}
# The department vocabulary, matching the encounter service_line values.
DEPARTMENTS = {
    "Primary Care", "Emergency", "Imaging", "Laboratory", "Cardiology",
    "Gastroenterology", "Orthopedics", "Physical Therapy", "Ambulance",
}  # fmt: skip

# payer -> (appeal window, corrected-claim window, adjudication lag
# min, max, appeal decision lag min, max). The lags equal the payer_ref
# adj_min/adj_max values.
SPEC_TERMS = {
    "Veridane": (180, 90, 12, 30, 20, 60),
    "Solvara": (180, 90, 10, 25, 20, 60),
    "Kestrel": (120, 90, 14, 35, 25, 60),
    "Oakhollow": (90, 60, 10, 28, 20, 45),
    "Silver Harbor": (180, 120, 15, 40, 30, 60),
}
# The one row with a source: Solvara's appeals policy.
SOLVARA_APPEALS_POLICY = "POL-SV-DEN-031"

# payer_ref: payer -> (residual rate, the 7 slots).
SPEC_RESIDUAL = {
    "Veridane": (0.026, ("96", "151", "16", "252", "50", "204", "11")),
    "Solvara": (0.040, ("16", "16", "11", "18", "252", "96", "146")),
    "Kestrel": (0.030, ("252", "252", "151", "50", "96", "16", "204")),
    "Oakhollow": (0.028, ("16", "96", "252", "11", "18", "50", "97")),
    "Silver Harbor": (0.022, ("96", "4", "16", "252", "50", "204", "11")),
}

# The (CARC, field) pairs where ref_carc_rca and
# ref_claim_denial_rule differ on purpose. Every other shared field is equal.
EXEMPT = {
    ("151", "rarc"): "D443: WS3 plants units over the maximum (N362), WS2 the "
    "frequency case (N640).",
    ("119", "group"): "D472: WS2 resolves 119 to the patient (PR, bill_patient); "
    "WS3 plants only CO or OA (claims_reference_content.py:849-850, :860).",
    ("204", "group"): "D472: WS2 resolves 204 to the patient (PR, bill_patient); "
    "WS3 plants only CO or OA (claims_reference_content.py:849-850, :860).",
}
# field -> (ref_carc_rca column, ref_claim_denial_rule column)
MAPPING_FIELDS = {
    "group": ("default_group_code", "group_code"),
    "rarc": ("default_rarc_code", "rarc_code"),
}


def rows(name: str) -> list[dict]:
    """A table's rows as dicts keyed by column name."""
    table = D.SEED_TABLES_BY_NAME[name]
    cols = [c for c, _t in table["columns"]]
    return [dict(zip(cols, r)) for r in table["rows"]]


def ws3_rows(name: str) -> list[dict]:
    table = C.SEED_TABLES_BY_NAME[name]
    cols = [c for c, _t in table["columns"]]
    return [dict(zip(cols, r)) for r in table["rows"]]


def all_strings():
    """Every STRING value in every table, with where it sits."""
    for table in D.SEED_TABLES:
        for row in table["rows"]:
            for (col, typ), value in zip(table["columns"], row):
                if typ == "STRING" and value is not None:
                    yield table["name"], col, value


def rca() -> dict[str, dict]:
    return {r["carc_code"]: r for r in rows("ref_carc_rca")}


def payer_of(payer_id: str) -> str:
    (payer,) = [p for p, pid in C.PAYER_IDS.items() if pid == payer_id]
    return payer


def seed_all_labels() -> list[str]:
    """The labels seed_all logs, in order, against a fake warehouse."""
    labels = []

    def fetch(w, wh, sql, label):
        if sql == seed.sql_str_probe_sql():
            return [[seed.SQL_STR_PROBE]]
        if sql.startswith("SHOW TBLPROPERTIES"):
            return [["delta.enableChangeDataFeed", "true"]]
        return [[0]]  # the payer-policy pending count

    def execute(w, wh, sql, label):
        labels.append(label)

    with (
        mock.patch.object(seed, "execute", execute),
        mock.patch.object(seed, "fetch_rows", side_effect=fetch),
    ):
        seed.seed_all(None, "wh", "c", "s")
    return labels


class TestRegistration(unittest.TestCase):
    """The seed writes the 4 tables, last among the content modules."""

    def test_the_module_is_registered_last(self):
        self.assertIs(seed.SEED_CONTENT_MODULES[-1], D)
        self.assertEqual(
            seed.SEED_CONTENT_MODULES,
            (ehr_reference_content, C, D),
            "the content modules' seeding order",
        )
        names = [e["name"] for e in seed.seed_tables()]
        self.assertEqual(names[-4:], list(EXPECTED_TABLES))
        self.assertEqual(len(names), len(set(names)), "a table with two writers")

    def test_seed_all_creates_then_merges_each_table_after_the_claims_tables(self):
        labels = seed_all_labels()
        last_claims = C.SEED_TABLES[-1]
        claims_label = (
            f"MERGE {len(last_claims['rows'])} "
            f"{seed._merge_noun(last_claims['name'])} (writes only changes)"
        )
        at = [labels.index(claims_label)]
        for name, label in EXPECTED_MERGE_LABELS.items():
            with self.subTest(table=name):
                self.assertEqual(labels.count(label), 1)
                i = labels.index(label)
                self.assertEqual(labels[i - 1], f"CREATE IF NOT EXISTS {name}")
                at.append(i)
        self.assertEqual(at, sorted(at), "not after the claims tables, in order")
        self.assertEqual(labels[-1], EXPECTED_MERGE_LABELS["ref_denial_base_rates"])

    def test_every_merge_owns_its_table(self):
        for entry in D.SEED_TABLES:
            with self.subTest(table=entry["name"]):
                sql = seed.merge_sql(entry, "c", "s")
                self.assertTrue(sql.startswith(f"MERGE INTO c.s.{entry['name']} AS t"))
                self.assertIn("WHEN NOT MATCHED BY SOURCE THEN DELETE", sql)
                self.assertNotIn("OVERWRITE", sql)


class TestSeam(unittest.TestCase):
    """The SEED_TABLES shape the seed consumes."""

    def test_the_four_tables_with_their_keys_and_counts(self):
        self.assertEqual([t["name"] for t in D.SEED_TABLES], list(EXPECTED_TABLES))
        self.assertEqual(set(D.SEED_TABLES_BY_NAME), set(EXPECTED_TABLES))
        for table in D.SEED_TABLES:
            keys, count = EXPECTED_TABLES[table["name"]]
            with self.subTest(table=table["name"]):
                self.assertEqual(table["key_columns"], keys)
                self.assertEqual(len(table["rows"]), count)

    def test_each_entry_has_exactly_the_seam_keys(self):
        for table in D.SEED_TABLES:
            with self.subTest(table=table["name"]):
                self.assertEqual(set(table), SEAM_KEYS)
                self.assertIs(table["owns_table"], True)
                names = [c for c, _t in table["columns"]]
                self.assertEqual(len(names), len(set(names)), "duplicate column")
                self.assertLessEqual(set(table["key_columns"]), set(names))
                for _c, typ in table["columns"]:
                    self.assertIn(typ, D.SEED_TYPES)
                self.assertLessEqual(D.SEED_TYPES, set(PYTHON_TYPE))

    def test_rows_match_arity_and_types(self):
        for table in D.SEED_TABLES:
            for row in table["rows"]:
                with self.subTest(table=table["name"], row=row[:2]):
                    self.assertIsInstance(row, tuple)
                    self.assertEqual(len(row), len(table["columns"]))
                    for (col, typ), value in zip(table["columns"], row):
                        if value is None:
                            continue
                        self.assertIs(type(value), PYTHON_TYPE[typ], col)
                        if typ == "STRING":
                            self.assertTrue(value.strip(), f"{col} is blank")
                            self.assertEqual(value, value.strip(), col)

    def test_the_seed_accepts_every_entry(self):
        for table in D.SEED_TABLES:
            with self.subTest(table=table["name"]):
                checked = seed.prepare_seed_table(table)
                self.assertEqual(len(checked.rows), len(table["rows"]))

    def test_no_table_is_one_another_writer_already_writes(self):
        # One writer per table: the seed's own 4 tables and the other modules'
        # tables are not this module's.
        others = {e["name"] for e in seed.builtin_seed_tables()}
        for module in (ehr_reference_content, C):
            others |= {e["name"] for e in module.SEED_TABLES}
        self.assertFalse(others & set(D.SEED_TABLES_BY_NAME))

    def test_the_module_is_pure_and_never_imports_the_seed(self):
        tree = ast.parse(MODULE_PATH.read_text())
        imported = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imported |= {a.name.split(".")[0] for a in node.names}
            elif isinstance(node, ast.ImportFrom):
                imported.add((node.module or "").split(".")[0])
        self.assertEqual(
            imported,
            {"__future__", "claims_reference_content", "payer_policy_content"},
        )


@unittest.skipUnless(importlib.util.find_spec("sqlglot"), "sqlglot not installed")
class TestDdl(unittest.TestCase):
    """Each DDL is valid Databricks SQL whose columns are the entry's columns,
    each with a comment (the Genie-optimized metadata)."""

    def test_ddl_parses_and_its_columns_are_the_entrys(self):
        import sqlglot
        from sqlglot import exp

        for table in D.SEED_TABLES:
            with self.subTest(table=table["name"]):
                sql = table["ddl"].format(catalog="cat", schema="sch")
                tree = sqlglot.parse_one(sql, read="databricks")
                self.assertIsInstance(tree, exp.Create)
                self.assertEqual(tree.args.get("kind"), "TABLE")
                self.assertTrue(tree.args.get("exists"), "not IF NOT EXISTS")
                target = tree.this.this
                self.assertEqual(
                    (target.catalog, target.db, target.name),
                    ("cat", "sch", table["name"]),
                )
                defs = [
                    e for e in tree.this.expressions if isinstance(e, exp.ColumnDef)
                ]
                self.assertEqual(
                    [(d.name, d.args["kind"].sql("databricks").upper()) for d in defs],
                    list(table["columns"]),
                )
                for d in defs:
                    comments = [
                        c
                        for c in d.args.get("constraints") or []
                        if isinstance(c.kind, exp.CommentColumnConstraint)
                    ]
                    self.assertEqual(len(comments), 1, f"{d.name} has no COMMENT")
                props = tree.args["properties"].expressions
                table_comment = [
                    p for p in props if isinstance(p, exp.SchemaCommentProperty)
                ]
                self.assertEqual(len(table_comment), 1)
                self.assertIn("SYNTHETIC", table_comment[0].this.name)
                self.assertIn("Grain:", table_comment[0].this.name)

    def test_ddl_never_replaces_a_table(self):
        for table in D.SEED_TABLES:
            with self.subTest(table=table["name"]):
                self.assertTrue(
                    table["ddl"].startswith(
                        f"CREATE TABLE IF NOT EXISTS {{catalog}}.{{schema}}.{table['name']} ("
                    )
                )
                self.assertNotIn("REPLACE", table["ddl"].upper())

    def test_a_comment_that_would_break_the_ddl_is_refused(self):
        for bad in ("it's", "a\\b", "{catalog}", "}"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                D._comment(bad)


class TestHygiene(unittest.TestCase):
    """Strings the seed writes and the reader SQL will print: no apostrophe
    or backslash."""

    def test_no_apostrophe_or_backslash_in_any_value(self):
        for name, col, value in all_strings():
            with self.subTest(table=name, column=col, value=value[:40]):
                self.assertNotIn("'", value)
                self.assertNotIn("\\", value)

    def test_no_real_insurer_name_anywhere(self):
        for name, col, value in all_strings():
            self.assertIsNone(
                docgen.REAL_INSURER_PATTERN.search(value), f"{name}.{col}: {value}"
            )
        for table in D.SEED_TABLES:
            self.assertIsNone(docgen.REAL_INSURER_PATTERN.search(table["ddl"]))

    def test_the_module_holds_no_payer_literal(self):
        # Payer names and ids are imported, so a renamed payer can't leave a
        # stale copy here.
        needles = {p.lower() for p in FICTIONAL_PAYERS} | {
            p.lower().replace(" ", "-") for p in FICTIONAL_PAYERS
        }
        tree = ast.parse(MODULE_PATH.read_text())
        for node in ast.walk(tree):
            if isinstance(node, ast.Constant) and isinstance(node.value, str):
                for needle in needles:
                    self.assertNotIn(needle, node.value.lower(), node.value[:60])

    def test_119_and_204_are_never_written_as_co(self):
        # 119 and 204 are patient responsibility (PR), so the content says
        # PR-119 / PR-204 or the bare CARC.
        source = MODULE_PATH.read_text()
        self.assertIsNone(re.search(r"\bCO[- ]?(119|204)\b", source))
        for name, col, value in all_strings():
            self.assertIsNone(re.search(r"\bCO[- ]?(119|204)\b", value), col)

    @unittest.skipUnless(
        importlib.util.find_spec("sqlglot") and importlib.util.find_spec("duckdb"),
        "sqlglot / duckdb not installed",
    )
    def test_every_string_round_trips_through_sql_str(self):
        import duckdb
        import sqlglot

        con = duckdb.connect()
        for value in sorted({v for _t, _c, v in all_strings()}):
            duck = sqlglot.transpile(
                f"SELECT {seed.sql_str(value)}", read="databricks", write="duckdb"
            )[0]
            with self.subTest(value=value):
                self.assertEqual(con.execute(duck).fetchone()[0], value)


class TestCarcRca(unittest.TestCase):
    """ref_carc_rca: the RCA taxonomy, one row per ref_carc code."""

    def test_one_row_per_ref_carc_code(self):
        codes = [r["carc_code"] for r in rows("ref_carc_rca")]
        self.assertEqual(sorted(codes), sorted(code for code, *_ in CARC_RULES))
        self.assertEqual(len(codes), 22)

    def test_the_rows_are_41s_table(self):
        got = {
            code: (
                r["default_group_code"],
                r["default_rarc_code"],
                r["root_cause_group"],
                r["cycle_stage"],
                r["controllability"],
                r["appealable"],
                r["correctable"],
                r["evidence_needed"],
                r["default_action"],
            )
            for code, r in rca().items()
        }
        self.assertEqual(set(got), set(SPEC_CARC_RCA))
        for code, want in SPEC_CARC_RCA.items():
            with self.subTest(carc=code):
                self.assertEqual(got[code], want)

    def test_every_default_rarc_is_a_ref_rarc_row(self):
        rarcs = {r[0] for r in C.RARC_ROWS}
        for code, r in rca().items():
            with self.subTest(carc=code):
                if r["default_rarc_code"] is not None:
                    self.assertIn(r["default_rarc_code"], rarcs)
        # The 4 rows added for these RARC codes are all used here.
        used = {r["default_rarc_code"] for r in rows("ref_carc_rca")}
        self.assertLessEqual(set(C.WS2_RARC_CODES), used)

    def test_closed_vocabularies_each_value_used(self):
        table = rows("ref_carc_rca")
        for col, vocab in (
            ("root_cause_group", ROOT_CAUSE_GROUPS),
            ("evidence_needed", EVIDENCE),
            ("owner_function", OWNER_FUNCTIONS),
            ("default_action", ACTIONS),
        ):
            with self.subTest(column=col):
                self.assertEqual({r[col] for r in table}, vocab)
        for col, vocab in (
            ("cycle_stage", CYCLE_STAGES),
            ("controllability", CONTROLLABILITY),
        ):
            with self.subTest(column=col):
                self.assertEqual({r[col] for r in table} - {None}, vocab)
        self.assertLessEqual(
            {r["default_group_code"] for r in table}, {"CO", "PR", "OA", "PI"}
        )

    def test_non_denials_are_45_and_1_2_3_with_no_stage(self):
        for code, r in rca().items():
            with self.subTest(carc=code):
                self.assertIs(r["is_denial"], code not in NOT_DENIALS)
                if code in NOT_DENIALS:
                    self.assertIsNone(r["cycle_stage"])
                    self.assertIsNone(r["controllability"])
                    self.assertEqual(r["default_action"], "none")
                    self.assertIs(r["appealable"], False)
                    self.assertIs(r["correctable"], False)
                else:
                    self.assertIsNotNone(r["cycle_stage"])
                    self.assertIsNotNone(r["controllability"])
                    self.assertNotEqual(r["default_action"], "none")

    def test_action_evidence_and_flags_agree(self):
        for code, r in rca().items():
            action = r["default_action"]
            with self.subTest(carc=code, action=action):
                self.assertEqual(r["evidence_needed"], ACTION_EVIDENCE[action])
                if action.startswith("appeal_with_"):
                    self.assertIs(r["appealable"], True)
                if action in (
                    "submit_corrected_claim",
                    "verify_eligibility_and_rebill",
                ):
                    self.assertIs(r["correctable"], True)
                if action in ("bill_patient", "write_off", "void_duplicate", "none"):
                    self.assertIs(r["appealable"], False)
                    self.assertIs(r["correctable"], False)

    def test_patient_responsibility_is_pr_and_billed_to_the_patient(self):
        # PR rows are 1/2/3 (not denials) and 119/204 (bill_patient).
        pr = {c for c, r in rca().items() if r["default_group_code"] == "PR"}
        self.assertEqual(pr, {"1", "2", "3", "119", "204"})
        for code in pr - NOT_DENIALS:
            self.assertEqual(rca()[code]["default_action"], "bill_patient")
        self.assertEqual(
            {c for c, r in rca().items() if r["default_action"] == "bill_patient"},
            {"119", "204"},
        )

    def test_owner_follows_the_root_cause(self):
        # One owner per root cause group, except non_covered: a CO-96 write-off
        # is the
        # contract's, a PR-204 bill goes to the patient's account.
        for code, r in rca().items():
            group = r["root_cause_group"]
            want = OWNER_BY_ROOT_CAUSE[group]
            if group == "non_covered":
                want = want[r["default_action"]]
            with self.subTest(carc=code):
                self.assertEqual(r["owner_function"], want)

    def test_each_prevention_tip_is_one_sentence(self):
        for code, r in rca().items():
            tip = r["prevention_tip"]
            with self.subTest(carc=code):
                self.assertTrue(tip.endswith("."), tip)
                self.assertEqual(tip.count("."), 1, tip)
                self.assertTrue(tip[0].isupper(), tip)
                self.assertLessEqual(len(tip), 140, tip)


class TestTheMappingSharedWithWs3(unittest.TestCase):
    """On every CARC in both ref_carc_rca and ref_claim_denial_rule, group
    and RARC are equal, except the named EXEMPT fields. An exempt field that
    now matches fails too, so the list can't go stale."""

    def test_shared_carcs_agree_except_the_named_fields(self):
        ws2 = rca()
        ws3 = {r["carc_code"]: r for r in ws3_rows("ref_claim_denial_rule")}
        shared = sorted(set(ws2) & set(ws3), key=int)
        self.assertEqual(len(shared), 18, "WS3's 18 assignable CARCs are all here")
        for code in shared:
            for field, (ws2_col, ws3_col) in MAPPING_FIELDS.items():
                with self.subTest(carc=code, field=field):
                    if (code, field) in EXEMPT:
                        self.assertNotEqual(
                            ws2[code][ws2_col],
                            ws3[code][ws3_col],
                            f"stale exemption: {EXEMPT[(code, field)]}",
                        )
                    else:
                        self.assertEqual(ws2[code][ws2_col], ws3[code][ws3_col])

    def test_the_exemptions_are_d443_and_d472s_three(self):
        self.assertEqual(
            set(EXEMPT), {("151", "rarc"), ("119", "group"), ("204", "group")}
        )
        ws3 = {r["carc_code"] for r in ws3_rows("ref_claim_denial_rule")}
        for code, field in EXEMPT:
            self.assertIn(code, ws3, "an exemption for a CARC WS3 doesn't assign")
            self.assertIn(field, MAPPING_FIELDS)

    def test_carc_50_has_no_rarc(self):
        # CARC 50 is CO with no RARC.
        self.assertEqual(rca()["50"]["default_group_code"], "CO")
        self.assertIsNone(rca()["50"]["default_rarc_code"])


class TestServiceLine(unittest.TestCase):
    """ref_cpt_service_line: one row per ref_cpt_hcpcs code."""

    def test_covers_every_seeded_procedure_code(self):
        codes = [r["cpt_code"] for r in rows("ref_cpt_service_line")]
        self.assertEqual(sorted(codes), sorted(row[0] for row in seed.CPT_HCPCS_ROWS))

    def test_the_rows_are_41s_table(self):
        got = {
            r["cpt_code"]: (r["service_line"], r["department"])
            for r in rows("ref_cpt_service_line")
        }
        self.assertEqual(got, SPEC_SERVICE_LINES)
        self.assertEqual({d for _s, d in got.values()}, DEPARTMENTS)

    def test_advanced_imaging_is_ws3s_advanced_imaging(self):
        advanced = {
            r["cpt_code"]
            for r in rows("ref_cpt_service_line")
            if r["service_line"] == "Advanced Imaging"
        }
        self.assertEqual(advanced, set(C.ADVANCED_IMAGING))

    def test_each_label_starts_with_its_code(self):
        for r in rows("ref_cpt_service_line"):
            label = r["procedure_label"]
            with self.subTest(code=r["cpt_code"]):
                self.assertTrue(label.startswith(r["cpt_code"] + " "), label)
                self.assertGreater(len(label), len(r["cpt_code"]) + 3)
                self.assertLessEqual(len(label), 60)
        labels = [r["procedure_label"] for r in rows("ref_cpt_service_line")]
        self.assertEqual(len(labels), len(set(labels)))
        self.assertIn("72148 lumbar spine MRI", labels)


class TestPayerClaimTerms(unittest.TestCase):
    """ref_payer_claim_terms: one row per fictional payer, keyed on
    payer_id."""

    def test_payers_are_fictional_payers_exactly(self):
        table = rows("ref_payer_claim_terms")
        self.assertEqual([r["payer"] for r in table], list(FICTIONAL_PAYERS))
        for r in table:
            self.assertEqual(r["payer_id"], C.PAYER_IDS[r["payer"]])

    def test_the_windows_and_lags_are_41s(self):
        for r in rows("ref_payer_claim_terms"):
            with self.subTest(payer=r["payer"]):
                got = (
                    r["appeal_window_days"],
                    r["corrected_claim_window_days"],
                    r["adjudication_lag_min_days"],
                    r["adjudication_lag_max_days"],
                    r["appeal_decision_min_days"],
                    r["appeal_decision_max_days"],
                )
                self.assertEqual(got, SPEC_TERMS[r["payer"]])
                self.assertLess(got[2], got[3])
                self.assertLess(got[4], got[5])

    def test_solvara_cites_its_appeals_policy_and_the_rest_are_invented(self):
        policies = {p["policy_id"]: p for p in POLICIES}
        for r in rows("ref_payer_claim_terms"):
            with self.subTest(payer=r["payer"]):
                if r["payer"] == "Solvara":
                    self.assertTrue(r["basis"].startswith(SOLVARA_APPEALS_POLICY))
                    policy = policies[SOLVARA_APPEALS_POLICY]
                    self.assertEqual(policy["payer"], r["payer"])
                    self.assertEqual(policy["policy_type"], "appeals")
                    # The two numbers the row takes from the policy.
                    for days in (
                        r["appeal_window_days"],
                        r["appeal_decision_max_days"],
                    ):
                        self.assertIn(f"{days} calendar days", policy["content"])
                        self.assertIn(f"{days} calendar days", r["basis"])
                else:
                    self.assertEqual(r["basis"], D.INVENTED_BASIS)
                    self.assertNotIn("POL-", r["basis"])


class TestDenialBaseRates(unittest.TestCase):
    """ref_denial_base_rates: the residual (unplanted) denial mix and
    payer_ref.noise_carcs."""

    def test_keys_cover_each_payers_seven_slot_list(self):
        got = defaultdict(set)
        for r in rows("ref_denial_base_rates"):
            got[payer_of(r["payer_id"])].add(r["carc_code"])
            self.assertEqual(r["payer"], payer_of(r["payer_id"]))
        self.assertEqual(list(got), list(FICTIONAL_PAYERS))
        for payer, (_rate, slots) in SPEC_RESIDUAL.items():
            with self.subTest(payer=payer):
                self.assertEqual(got[payer], set(slots))

    def test_a_repeated_slot_is_a_weight(self):
        for r in rows("ref_denial_base_rates"):
            payer = payer_of(r["payer_id"])
            rate, slots = SPEC_RESIDUAL[payer]
            with self.subTest(payer=payer, carc=r["carc_code"]):
                want = rate * slots.count(r["carc_code"]) / 7
                self.assertTrue(math.isclose(r["base_rate"], want, abs_tol=1e-15))

    def test_each_payers_rates_sum_to_its_residual(self):
        total = defaultdict(float)
        for r in rows("ref_denial_base_rates"):
            total[payer_of(r["payer_id"])] += r["base_rate"]
        for payer, (rate, _slots) in SPEC_RESIDUAL.items():
            with self.subTest(payer=payer):
                self.assertTrue(math.isclose(total[payer], rate, abs_tol=1e-12))

    def test_residual_carcs_are_denials_never_29_or_197(self):
        # 29 comes from the lags and 197 from the prior-auth rules.
        table = rca()
        for r in rows("ref_denial_base_rates"):
            with self.subTest(carc=r["carc_code"]):
                self.assertNotIn(r["carc_code"], ("29", "197"))
                self.assertIs(table[r["carc_code"]]["is_denial"], True)
                self.assertGreater(r["base_rate"], 0)


@unittest.skipUnless(
    importlib.util.find_spec("sqlglot") and importlib.util.find_spec("duckdb"),
    "sqlglot / duckdb not installed",
)
class TestTheMergesAreChangeOnly(unittest.TestCase):
    """Each of the 4 MERGEs, run through the DuckDB harness (as in
    test_seed_reference_data.py): every row once, nothing on a
    rerun, one row per edit, and the values read back as written."""

    @staticmethod
    def _con(ddl):
        import duckdb

        con = duckdb.connect()
        create = re.sub(r"COMMENT '(?:[^'\\]|\\.)*'", "", ddl)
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
    def _edited(row, columns, keys):
        """The row with its first non-key column changed."""
        out = list(row)
        for i, (col, typ) in enumerate(columns):
            if col in keys:
                continue
            value = out[i]
            if typ == "BOOLEAN":
                out[i] = not value
            elif typ == "INT":
                out[i] = value + 1
            elif typ == "DOUBLE":
                out[i] = value * 2
            else:
                out[i] = f"{value} (revised)"
            return tuple(out)
        raise AssertionError("no non-key column")

    def test_each_table_reseeds_change_only(self):
        for entry in D.SEED_TABLES:
            name, data = entry["name"], entry["rows"]
            with self.subTest(table=name):
                con = self._con(entry["ddl"])
                self.assertEqual(self._merge(con, entry), len(data))
                self.assertEqual(self._merge(con, entry), 0, "rows rewritten")
                got = con.execute(f"SELECT * FROM {name}").fetchall()
                self.assertEqual(sorted(got, key=repr), sorted(data, key=repr))
                first = self._edited(data[0], entry["columns"], entry["key_columns"])
                edited = dict(entry, rows=[first, *data[1:]])
                self.assertEqual(self._merge(con, edited), 1)
                self.assertEqual(self._merge(con, edited), 0)
                self.assertEqual(self._merge(con, entry), 1, "edit not reverted")


if __name__ == "__main__":
    unittest.main()
