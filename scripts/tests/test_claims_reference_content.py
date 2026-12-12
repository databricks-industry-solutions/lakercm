"""Content tests for the claims generator reference tables.

scripts/claims_reference_content.py is pure data: 12 tables in the SEED_TABLES
seam shape the reference seed consumes. These tests pin
that shape, the closed world (every code is a seeded CPT/HCPCS, ICD-10-CM, CARC,
RARC, POS or modifier), the payer contract consumers use (payer-<slug> ids,
PPO/HMO/EPO plans, names imported from FICTIONAL_PAYERS), and the medical
coherence a generated paid claim depends on. No workspace calls. Run:

    python3 -m unittest scripts.tests.test_claims_reference_content
"""

from __future__ import annotations

import ast
import importlib.util
import math
import random
import re
import sys
import unittest
from collections import defaultdict
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "scripts"))
sys.path.insert(0, str(REPO_ROOT / "synthetic_data"))

import claims_reference_content as C  # noqa: E402
import docgen  # noqa: E402
from denial_code_content import CARC_RULES  # noqa: E402
from payer_policy_content import FICTIONAL_PAYERS, POLICIES  # noqa: E402
from seed_reference_data import CPT_HCPCS_ROWS, ICD10_ROWS, sql_str  # noqa: E402

MODULE_PATH = REPO_ROOT / "scripts" / "claims_reference_content.py"
SEED_PATH = REPO_ROOT / "scripts" / "seed_reference_data.py"

# name -> (key columns, row count).
EXPECTED_TABLES = {
    "ref_claim_payer_profile": (("payer_id",), 5),
    "ref_claim_plan": (("plan_id",), 15),
    "ref_claim_specialty": (("specialty",), 9),
    "ref_claim_template": (("template_id",), 21),
    "ref_claim_template_line": (("template_id", "line_seq"), 37),
    "ref_claim_dx_support": (("cpt_code", "icd10_code"), None),
    "ref_claim_auth_rule": (("payer_id", "cpt_code"), 18),
    "ref_claim_denial_rule": (("carc_code",), 18),
    "ref_rarc": (("code",), 17),
    "ref_place_of_service": (("pos_code",), 10),
    "ref_claim_modifier": (("modifier",), 8),
    "ref_claim_billing_rule": (("cpt_code",), 25),
}
SEAM_KEYS = {"name", "ddl", "columns", "key_columns", "owns_table", "rows"}

CPT_CODES = {row[0] for row in CPT_HCPCS_ROWS}
CPT_CATEGORY = {row[0]: row[3] for row in CPT_HCPCS_ROWS}
ICD_BILLABLE = {row[0]: row[3] for row in ICD10_ROWS}
CARC_CATEGORY = {code: cat for code, _d, cat, _p, _prio in CARC_RULES}
POLICY_BY_ID = {p["policy_id"]: p for p in POLICIES}

# The 18 assignable CARCs.
DENIAL_CARCS = set("197 11 146 4 16 18 29 31 27 22 50 55 96 204 119 151 252 97".split())


def rows(name: str) -> list[dict]:
    """A table's rows as dicts keyed by column name."""
    table = C.SEED_TABLES_BY_NAME[name]
    cols = [c for c, _t in table["columns"]]
    return [dict(zip(cols, r)) for r in table["rows"]]


def dx_support() -> dict[str, set[str]]:
    out: dict[str, set[str]] = defaultdict(set)
    for r in rows("ref_claim_dx_support"):
        out[r["cpt_code"]].add(r["icd10_code"])
    return out


def policy_codes(policy_id: str) -> set[str]:
    return {
        c.strip()
        for c in POLICY_BY_ID[policy_id]["related_codes"].split(",")
        if c.strip()
    }


def all_strings():
    """Every STRING value in every table, with where it sits."""
    for table in C.SEED_TABLES:
        for row in table["rows"]:
            for (col, typ), value in zip(table["columns"], row):
                if typ == "STRING" and value is not None:
                    yield table["name"], col, value


class TestSeam(unittest.TestCase):
    """The SEED_TABLES shape the reference seed consumes."""

    def test_the_twelve_tables_with_their_keys_and_counts(self):
        self.assertEqual(
            [t["name"] for t in C.SEED_TABLES], list(EXPECTED_TABLES), "names/order"
        )
        for table in C.SEED_TABLES:
            keys, count = EXPECTED_TABLES[table["name"]]
            with self.subTest(table=table["name"]):
                self.assertEqual(table["key_columns"], keys)
                if count is not None:
                    self.assertEqual(len(table["rows"]), count)
        self.assertGreaterEqual(
            len(C.SEED_TABLES_BY_NAME["ref_claim_dx_support"]["rows"]), 90
        )

    def test_each_entry_has_exactly_the_seam_keys(self):
        for table in C.SEED_TABLES:
            with self.subTest(table=table["name"]):
                self.assertEqual(set(table), SEAM_KEYS)
                self.assertIs(table["owns_table"], True)
                names = [c for c, _t in table["columns"]]
                self.assertEqual(len(names), len(set(names)), "duplicate column")
                self.assertTrue(table["key_columns"])
                self.assertEqual(
                    len(table["key_columns"]), len(set(table["key_columns"]))
                )
                self.assertLessEqual(set(table["key_columns"]), set(names))
                for _c, typ in table["columns"]:
                    self.assertIn(typ, C.SEED_TYPES)

    def test_rows_match_arity_and_types(self):
        python_type = {"STRING": str, "INT": int, "DOUBLE": float}
        for table in C.SEED_TABLES:
            for row in table["rows"]:
                with self.subTest(table=table["name"], row=row[:2]):
                    self.assertIsInstance(row, tuple)
                    self.assertEqual(len(row), len(table["columns"]))
                    for (col, typ), value in zip(table["columns"], row):
                        if value is None:
                            continue
                        self.assertIs(type(value), python_type[typ], col)
                        if typ == "STRING":
                            self.assertTrue(value.strip(), f"{col} is blank")
                            self.assertEqual(value, value.strip(), col)

    def test_keys_are_unique_and_never_null_or_blank(self):
        for table in C.SEED_TABLES:
            cols = [c for c, _t in table["columns"]]
            idx = [cols.index(k) for k in table["key_columns"]]
            keys = [tuple(r[i] for i in idx) for r in table["rows"]]
            with self.subTest(table=table["name"]):
                self.assertEqual(len(keys), len(set(keys)), "duplicate full key")
                for key in keys:
                    for part in key:
                        self.assertIsNotNone(part)
                        self.assertNotEqual(str(part).strip(), "")

    def test_no_table_is_one_the_seed_already_writes(self):
        # One writer per table: none of these is a seed table.
        seeded = set(
            re.findall(
                r"TABLE(?:\s+IF\s+NOT\s+EXISTS)?\s+\{catalog\}\.\{schema\}\.(\w+)",
                SEED_PATH.read_text(),
            )
        )
        self.assertIn("ref_cpt_hcpcs", seeded, "seed table parser drifted")
        self.assertFalse(seeded & set(C.SEED_TABLES_BY_NAME))

    def test_the_module_is_pure_and_never_imports_the_seed(self):
        # The seed imports this module, so the reverse import would be a cycle.
        tree = ast.parse(MODULE_PATH.read_text())
        imported = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imported |= {a.name.split(".")[0] for a in node.names}
            elif isinstance(node, ast.ImportFrom):
                imported.add((node.module or "").split(".")[0])
        self.assertEqual(imported, {"__future__", "payer_policy_content"})


@unittest.skipUnless(importlib.util.find_spec("sqlglot"), "sqlglot not installed")
class TestDdl(unittest.TestCase):
    """Each DDL is valid Databricks SQL whose columns are the entry's columns."""

    def test_ddl_parses_and_its_columns_are_the_entrys(self):
        import sqlglot
        from sqlglot import exp

        for table in C.SEED_TABLES:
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

    def test_ddl_never_replaces_a_table(self):
        for table in C.SEED_TABLES:
            with self.subTest(table=table["name"]):
                self.assertTrue(
                    table["ddl"].startswith(
                        f"CREATE TABLE IF NOT EXISTS {{catalog}}.{{schema}}.{table['name']} ("
                    )
                )
                self.assertNotIn("REPLACE", table["ddl"].upper())

    def test_a_comment_that_would_break_the_ddl_is_refused(self):
        for bad in ("it's", "a\\b", "{catalog}"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                C._comment(bad)


@unittest.skipUnless(
    importlib.util.find_spec("sqlglot") and importlib.util.find_spec("duckdb"),
    "sqlglot / duckdb not installed",
)
class TestStringsReadBack(unittest.TestCase):
    """Every string reads back unchanged through sql_str, the seed's
    literal writer. test_seed_reference_data pins that parse to the warehouse."""

    def test_every_string_round_trips(self):
        import duckdb
        import sqlglot

        con = duckdb.connect()
        values = sorted({v for _t, _c, v in all_strings()})
        self.assertTrue(any("'" in v for v in values), "no apostrophe exercised")
        for value in values:
            duck = sqlglot.transpile(
                f"SELECT {sql_str(value)}", read="databricks", write="duckdb"
            )[0]
            with self.subTest(value=value):
                self.assertEqual(con.execute(duck).fetchone()[0], value)


class TestPayers(unittest.TestCase):
    """The payer contract the claims generator consumes."""

    def test_payers_are_fictional_payers_exactly(self):
        self.assertEqual(
            [r["payer"] for r in rows("ref_claim_payer_profile")],
            list(FICTIONAL_PAYERS),
        )

    def test_ids_and_member_prefixes_are_derived(self):
        for r in rows("ref_claim_payer_profile"):
            with self.subTest(payer=r["payer"]):
                slug = r["payer"].lower().replace(" ", "-")
                self.assertEqual(r["payer_id"], f"payer-{slug}")
                self.assertRegex(r["payer_id"], r"^payer-[a-z]+(-[a-z]+)*$")
                # docgen's member id rule: the first 3 letters, upper-case.
                member = docgen._member_id(r["payer"], random.Random(0))
                self.assertEqual(r["member_prefix"], member[:3])

    def test_payer_weights_and_rates(self):
        profile = rows("ref_claim_payer_profile")
        self.assertTrue(math.isclose(sum(r["mix_weight"] for r in profile), 1.0))
        for r in profile:
            with self.subTest(payer=r["payer"]):
                self.assertGreater(r["mix_weight"], 0)
                self.assertTrue(0 < r["base_denial_rate"] < 0.2)
                self.assertTrue(0 < r["allowed_factor"] < 1)
                self.assertIn(r["timely_filing_days"], (90, 120, 180, 365))

    def test_every_payer_offers_ppo_hmo_epo(self):
        profile = {r["payer_id"]: r["payer"] for r in rows("ref_claim_payer_profile")}
        plans = defaultdict(list)
        for r in rows("ref_claim_plan"):
            plans[r["payer_id"]].append(r)
        self.assertEqual(set(plans), set(profile))
        for payer_id, payer_plans in plans.items():
            payer = profile[payer_id]
            with self.subTest(payer=payer):
                self.assertEqual(
                    sorted(p["plan_type"] for p in payer_plans), ["EPO", "HMO", "PPO"]
                )
                self.assertTrue(
                    math.isclose(sum(p["mix_weight"] for p in payer_plans), 1.0)
                )
                for p in payer_plans:
                    slug = payer_id.removeprefix("payer-")
                    self.assertEqual(
                        p["plan_id"], f"plan-{slug}-{p['plan_type'].lower()}"
                    )
                    self.assertRegex(
                        p["plan_id"], r"^plan-[a-z]+(-[a-z]+)*-(ppo|hmo|epo)$"
                    )
                    self.assertEqual(p["payer"], payer)
                    self.assertEqual(p["plan_name"], f"{payer} {p['plan_type']}")

    def test_the_module_holds_no_payer_literal(self):
        # Payer names are imported (FICTIONAL_PAYERS is frozen),
        # so a renamed payer can't leave a stale copy here.
        needles = {p.lower() for p in FICTIONAL_PAYERS} | {
            p.lower().replace(" ", "-") for p in FICTIONAL_PAYERS
        }
        tree = ast.parse(MODULE_PATH.read_text())
        for node in ast.walk(tree):
            if isinstance(node, ast.Constant) and isinstance(node.value, str):
                for needle in needles:
                    self.assertNotIn(needle, node.value.lower(), node.value[:60])

    def test_no_real_insurer_name_anywhere(self):
        for name, col, value in all_strings():
            self.assertIsNone(
                docgen.REAL_INSURER_PATTERN.search(value), f"{name}.{col}: {value}"
            )
        for table in C.SEED_TABLES:
            self.assertIsNone(docgen.REAL_INSURER_PATTERN.search(table["ddl"]))


class TestCodes(unittest.TestCase):
    """The closed world: every code is one the reference seed writes."""

    def test_every_procedure_and_diagnosis_code_is_seeded(self):
        cpts = {
            ("ref_claim_template_line", r["cpt_code"])
            for r in rows("ref_claim_template_line")
        } | {
            ("ref_claim_dx_support", r["cpt_code"])
            for r in rows("ref_claim_dx_support")
        }
        cpts |= {
            ("ref_claim_auth_rule", r["cpt_code"]) for r in rows("ref_claim_auth_rule")
        }
        cpts |= {
            ("ref_claim_billing_rule", r["cpt_code"])
            for r in rows("ref_claim_billing_rule")
        }
        for table, cpt in sorted(cpts):
            self.assertIn(cpt, CPT_CODES, f"{table}: {cpt}")
        for r in rows("ref_claim_dx_support"):
            self.assertIn(r["icd10_code"], ICD_BILLABLE, r["icd10_code"])

    def test_dx_support_uses_billable_codes_only(self):
        # The non-billable parents (M54.5, M25.56, J45.9) are CARC 146's defect.
        for r in rows("ref_claim_dx_support"):
            self.assertTrue(ICD_BILLABLE[r["icd10_code"]], r["icd10_code"])

    def test_billing_rule_covers_every_code_and_holds_no_price(self):
        self.assertEqual(
            {r["cpt_code"] for r in rows("ref_claim_billing_rule")}, CPT_CODES
        )
        cols = [
            c for c, _t in C.SEED_TABLES_BY_NAME["ref_claim_billing_rule"]["columns"]
        ]
        self.assertEqual(cols, ["cpt_code", "unit_label", "max_units"])
        for table in C.SEED_TABLES:
            for col, _t in table["columns"]:
                self.assertIsNone(
                    re.search(r"charge|price|amount|fee|cost", col),
                    f"{table['name']}.{col}: prices are ref_charge_master's",
                )
        caps = {r["cpt_code"]: r["max_units"] for r in rows("ref_claim_billing_rule")}
        self.assertEqual(
            {c: n for c, n in caps.items() if n != 1}, {"97110": 4, "J1885": 8}
        )

    def test_every_carc_is_an_assignable_rule(self):
        mixes = [
            code
            for r in rows("ref_claim_payer_profile")
            for code in r["carc_mix"].split(",")
        ]
        rules = rows("ref_claim_denial_rule")
        used = set(mixes) | {r["carc_code"] for r in rules}
        used |= {r["fallback_carc"] for r in rules if r["fallback_carc"]}
        for code in sorted(used):
            with self.subTest(carc=code):
                self.assertIn(code, CARC_CATEGORY)
                self.assertNotEqual(CARC_CATEGORY[code], "patient_responsibility")
        self.assertEqual({r["carc_code"] for r in rules}, DENIAL_CARCS)
        self.assertLessEqual(set(mixes), DENIAL_CARCS)

    def test_carc_mix_is_a_comma_string_of_seven(self):
        # A STRING the functions split(), not an ARRAY.
        for r in rows("ref_claim_payer_profile"):
            self.assertRegex(r["carc_mix"], r"^[0-9]+(,[0-9]+){6}$")

    def test_denial_rule_vocabulary_and_fallbacks(self):
        rules = {r["carc_code"]: r for r in rows("ref_claim_denial_rule")}
        for code, r in rules.items():
            with self.subTest(carc=code):
                self.assertIn(r["group_code"], ("CO", "OA"))
                self.assertIn(r["scope"], ("claim", "line"))
                self.assertIn(r["needs"], C.NEEDS)
                self.assertRegex(r["evidence"], r"^[a-z_]+(,[a-z_]+)*$")
                if r["fallback_carc"] is not None:
                    # A fallback can always land, so a CARC never fails to place.
                    self.assertEqual(rules[r["fallback_carc"]]["needs"], "any")
                else:
                    self.assertEqual(r["needs"], "any")

    def test_every_remark_code_is_listed_with_ws2s_four(self):
        rarcs = {r["code"] for r in rows("ref_rarc")}
        for r in rows("ref_claim_denial_rule"):
            if r["rarc_code"] is not None:
                self.assertIn(r["rarc_code"], rarcs)
        self.assertLessEqual({"M62", "N30", "N822", "N640"}, rarcs)
        self.assertEqual(set(C.WS2_RARC_CODES), {"M62", "N30", "N822", "N640"})
        self.assertEqual({r["code_system"] for r in rows("ref_rarc")}, {"RARC"})
        for code in rarcs:
            self.assertRegex(code, r"^(M|N|MA)[0-9]{1,3}$")
        # N54 stays listed: benchmark 11 and example cc06 look it up.
        self.assertIn("N54", rarcs)

    def test_group_and_remark_codes_match_ws2s_mapping(self):
        # One CARC -> (group, RARC) mapping for the denials and claims code.
        # 151 is the one named exception: the claims generator plants units
        # over the maximum (N362), the denials feed the frequency case (N640).
        expected = {
            "197": ("CO", "M62"),
            "4": ("CO", "N822"),
            "27": ("CO", "N30"),
            "151": ("CO", "N362"),
            "146": ("CO", "M81"),
            "16": ("CO", "N290"),
            "97": ("CO", "N20"),
            "252": ("CO", "M127"),
            "18": ("CO", "M86"),
            "22": ("OA", "MA04"),
            "31": ("CO", "N382"),
            "119": ("CO", "N130"),
            "96": ("CO", "N130"),
            "204": ("CO", "N130"),
            "11": ("CO", "M76"),
        }
        got = {
            r["carc_code"]: (r["group_code"], r["rarc_code"])
            for r in rows("ref_claim_denial_rule")
        }
        for carc, pair in expected.items():
            self.assertEqual(got[carc], pair, carc)

    def test_places_of_service(self):
        pos = {r["pos_code"] for r in rows("ref_place_of_service")}
        self.assertIn("20", pos, "urgent care (42:605) needs POS 20")
        for code in pos:
            self.assertRegex(code, r"^[0-9]{2}$")
        for r in rows("ref_claim_template"):
            self.assertIn(r["pos_code"], pos, r["template_id"])

    def test_modifiers(self):
        mods = {r["modifier"]: r for r in rows("ref_claim_modifier")}
        literal = {
            r["modifier_rule"]
            for r in rows("ref_claim_template_line")
            if r["modifier_rule"] not in (None, "SIDE")
        }
        self.assertLessEqual(literal, set(mods))
        self.assertLessEqual({"RT", "LT"}, set(mods), "SIDE resolves to RT or LT")
        for m, r in mods.items():
            self.assertEqual(r["modifier_type"], "cpt" if m.isdigit() else "hcpcs", m)
        # Benchmark 25's invariant: the description names a separately
        # identifiable E/M service.
        desc = mods["25"]["description"].lower()
        self.assertIn("separately identifiable", desc)
        self.assertIn("evaluation and management", desc)


class TestTemplates(unittest.TestCase):
    """Visit shapes: every generated paid claim is coherent by construction."""

    def setUp(self):
        self.templates = {r["template_id"]: r for r in rows("ref_claim_template")}
        self.lines = defaultdict(list)
        for r in rows("ref_claim_template_line"):
            self.lines[r["template_id"]].append(r)
        self.support = dx_support()

    def test_lines_belong_to_templates_and_number_from_one(self):
        self.assertEqual(set(self.lines), set(self.templates))
        for tid, lines in self.lines.items():
            self.assertEqual(
                sorted(r["line_seq"] for r in lines),
                list(range(1, len(lines) + 1)),
                tid,
            )

    def test_the_anchor_line_exists_and_is_always_billed(self):
        for tid, t in self.templates.items():
            anchor = [r for r in self.lines[tid] if r["line_seq"] == t["anchor_line"]]
            self.assertEqual(len(anchor), 1, tid)
            self.assertEqual(anchor[0]["include_prob"], 1.0, tid)

    def test_weights_and_the_advanced_imaging_share(self):
        weights = [t["mix_weight"] for t in self.templates.values()]
        self.assertTrue(all(w > 0 for w in weights))
        self.assertTrue(math.isclose(sum(weights), 1.0))
        # About 15%, near the Denial Trends feed's 17.5%.
        imaging = sum(
            self.templates[tid]["mix_weight"]
            for tid, lines in self.lines.items()
            if any(r["cpt_code"] in C.ADVANCED_IMAGING for r in lines)
        )
        self.assertTrue(0.13 <= imaging <= 0.18, imaging)

    def test_specialties_resolve_both_ways(self):
        specialties = {r["specialty"] for r in rows("ref_claim_specialty")}
        self.assertEqual({t["specialty"] for t in self.templates.values()}, specialties)

    def test_units_fit_the_billing_cap(self):
        caps = {r["cpt_code"]: r["max_units"] for r in rows("ref_claim_billing_rule")}
        for r in rows("ref_claim_template_line"):
            with self.subTest(line=(r["template_id"], r["line_seq"])):
                self.assertTrue(
                    1 <= r["units_min"] <= r["units_max"] <= caps[r["cpt_code"]]
                )
                self.assertTrue(0 < r["include_prob"] <= 1)
                self.assertIn(r["modifier_rule"], C.MODIFIER_RULES | {None})

    def test_every_billed_code_has_dx_support(self):
        for r in rows("ref_claim_template_line"):
            self.assertTrue(self.support.get(r["cpt_code"]), r["cpt_code"])

    def test_one_principal_diagnosis_fits_the_visit(self):
        # The claim's principal diagnosis comes from the anchor
        # line, and the other lines point to it when it supports them. When the
        # anchor is the procedure (ECG, injection, lab test), every always-billed
        # line supports every anchor diagnosis, so no line of the visit has to
        # draw an unrelated one (the prototype's pharyngitis on an injection
        # visit). When the anchor is an E/M visit, the other always-billed lines
        # share at least one diagnosis with it.
        for tid, t in self.templates.items():
            anchor = next(
                r for r in self.lines[tid] if r["line_seq"] == t["anchor_line"]
            )
            anchor_dx = self.support[anchor["cpt_code"]]
            for r in self.lines[tid]:
                if r is anchor or r["include_prob"] < 1:
                    continue
                with self.subTest(template=tid, cpt=r["cpt_code"]):
                    if CPT_CATEGORY[anchor["cpt_code"]] == "E&M":
                        self.assertTrue(self.support[r["cpt_code"]] & anchor_dx)
                    else:
                        self.assertLessEqual(anchor_dx, self.support[r["cpt_code"]])

    def test_a_side_line_can_always_resolve_a_side(self):
        for r in rows("ref_claim_template_line"):
            if r["modifier_rule"] == "SIDE":
                for icd in self.support[r["cpt_code"]]:
                    self.assertIn(icd, C.LATERALITY, (r["cpt_code"], icd))


class TestDxSupport(unittest.TestCase):
    """Diagnoses follow the synthetic payer policies."""

    # (policy, CPT, ICD-10) pairs a policy names and the generator must support.
    POLICY_PAIRS = [
        ("POL-VD-MRI-001", "72148", "M54.50"),
        ("POL-KS-COL-008", "45378", "D64.9"),
        ("POL-KS-INJ-017", "20610", "M17.11"),
        ("POL-KS-INJ-017", "20610", "M25.561"),
        ("POL-OK-LAB-005", "83036", "E11.9"),
        ("POL-OK-LAB-005", "80061", "E78.5"),
        ("POL-OK-LAB-005", "80053", "E11.9"),
        ("POL-SH-AWV-009", "G0439", "Z00.00"),
        ("POL-OK-PT-021", "97110", "M54.50"),
        ("POL-OK-PT-021", "97110", "M25.561"),
        ("POL-SH-ECG-015", "93000", "R07.9"),
        ("POL-SH-ECG-015", "93000", "I48.91"),
        ("POL-SH-ECG-015", "93000", "I25.10"),
        ("POL-KS-RESP-019", "71046", "J44.9"),
        ("POL-KS-RESP-019", "71046", "J45.909"),
    ]

    def test_policy_named_pairs_are_supported(self):
        support = dx_support()
        for policy_id, cpt, icd in self.POLICY_PAIRS:
            with self.subTest(policy=policy_id, pair=(cpt, icd)):
                self.assertLessEqual({cpt, icd}, policy_codes(policy_id))
                self.assertIn(icd, support[cpt])

    def test_a_chest_xray_is_never_supported_by_bronchitis_or_pharyngitis(self):
        # POL-KS-RESP-019: chest imaging for uncomplicated acute bronchitis or
        # pharyngitis is not covered, so a paid 71046 never carries them.
        codes = policy_codes("POL-KS-RESP-019")
        self.assertLessEqual({"71046", "J20.9", "J02.9"}, codes)
        self.assertFalse(dx_support()["71046"] & {"J20.9", "J02.9"})

    def test_the_wellness_visit_is_supported_by_the_exam_code_only(self):
        self.assertEqual(dx_support()["G0439"], {"Z00.00"})

    def test_laterality_is_only_on_the_three_sided_codes(self):
        self.assertEqual(
            C.LATERALITY, {"M25.561": "RT", "M25.562": "LT", "M17.11": "RT"}
        )
        for r in rows("ref_claim_dx_support"):
            with self.subTest(pair=(r["cpt_code"], r["icd10_code"])):
                self.assertEqual(r["laterality"], C.LATERALITY.get(r["icd10_code"]))
                self.assertGreater(r["weight"], 0)


class TestAuthRules(unittest.TestCase):
    """Which payer needs an authorization or a referral."""

    def setUp(self):
        self.ids = {r["payer"]: r["payer_id"] for r in rows("ref_claim_payer_profile")}
        self.rules = {
            (r["payer_id"], r["cpt_code"]): r for r in rows("ref_claim_auth_rule")
        }

    def test_advanced_imaging_needs_prior_auth_at_every_payer(self):
        for payer, payer_id in self.ids.items():
            for cpt in ("70551", "72148", "73721"):
                with self.subTest(payer=payer, cpt=cpt):
                    r = self.rules[(payer_id, cpt)]
                    self.assertEqual(r["requirement"], "prior_authorization")
                    expected = (
                        "POL-VD-PA-014" if payer == "Veridane" else "denials_demo"
                    )
                    self.assertEqual(r["source"], expected)

    def test_oakhollow_pt_auth_and_specialist_referral(self):
        oak = self.ids["Oakhollow"]
        self.assertEqual(
            self.rules[(oak, "97110")]["requirement"], "prior_authorization"
        )
        self.assertEqual(self.rules[(oak, "97110")]["source"], "POL-OK-PT-021")
        for cpt in ("99203", "99204"):
            self.assertEqual(self.rules[(oak, cpt)]["requirement"], "referral")
            self.assertEqual(self.rules[(oak, cpt)]["source"], "POL-OK-SPEC-012")

    def test_a_policy_source_is_that_payers_policy_for_that_code(self):
        payer_of = {v: k for k, v in self.ids.items()}
        for (payer_id, cpt), r in self.rules.items():
            self.assertIn(payer_id, payer_of)
            if r["source"] == "denials_demo":
                continue
            with self.subTest(rule=(payer_id, cpt)):
                self.assertEqual(POLICY_BY_ID[r["source"]]["payer"], payer_of[payer_id])
                self.assertIn(cpt, policy_codes(r["source"]))


class TestSpecialtiesAndColumns(unittest.TestCase):
    def test_synonyms_are_a_comma_string_and_each_word_names_one_specialty(self):
        owner = {}
        for r in rows("ref_claim_specialty"):
            words = r["synonyms"].split(",")
            for word in words:
                with self.subTest(specialty=r["specialty"], word=word):
                    self.assertEqual(word, word.strip().lower())
                    self.assertTrue(word)
                    self.assertNotIn(word, owner, f"also {owner.get(word)}")
                    owner[word] = r["specialty"]

    def test_practice_labels_are_docgens(self):
        labels = {
            name for names in docgen._SPECIALTIES_BY_CODE.values() for name in names
        }
        labels |= {
            name for names in docgen._SPECIALTIES_BY_CATEGORY.values() for name in names
        }
        for r in rows("ref_claim_specialty"):
            self.assertIn(r["practice_label"], labels, r["specialty"])

    def test_no_column_names_a_person_or_a_raw_ehr_key(self):
        # Age bands only, no names, no raw EHR keys.
        banned = re.compile(
            r"\b(birth_date|date_of_birth|dob|birth_year|death_date|deceased_date"
            r"|deceased|encounter_id|mrn|patient_name|member_name|first_name"
            r"|last_name|full_name|ssn|address|zip)\b",
            re.I,
        )
        for table in C.SEED_TABLES:
            for col, _t in table["columns"]:
                self.assertIsNone(banned.search(col), f"{table['name']}.{col}")


if __name__ == "__main__":
    unittest.main()
