"""The EHR reference content (scripts/ehr_reference_content.py).

Pins the three tables: the chargemaster
holds exactly the CPT/HCPCS codes with positive 2-decimal prices, every LOINC
code carries a valid check digit, every panel and indication sits inside the
closed code sets, and the module is pure data naming no real insurer. The seed
side (registration, change-only MERGEs, log lines) is in
test_seed_reference_data.py. Deterministic, no workspace calls. Run:

    python3 -m unittest scripts.tests.test_ehr_reference_content
"""

from __future__ import annotations

import ast
import datetime
import re
import sys
import unittest
from decimal import Decimal
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(SCRIPTS))
sys.path.insert(0, str(SCRIPTS.parent / "synthetic_data"))

import ehr_reference_content as ehr  # noqa: E402
import seed_reference_data as seed  # noqa: E402
from docgen import REAL_INSURER_PATTERN  # noqa: E402

MODULE_PATH = SCRIPTS / "ehr_reference_content.py"

# Charge per unit, in USD.
A8_CHARGES = {
    "99213": 180,
    "99214": 260,
    "99203": 210,
    "99204": 320,
    "99283": 650,
    "99285": 1450,
    "93000": 95,
    "71046": 240,
    "70551": 2100,
    "72148": 1950,
    "73721": 1800,
    "80053": 85,
    "85025": 55,
    "80061": 70,
    "83036": 60,
    "45378": 2600,
    "20610": 320,
    "36415": 25,
    "90471": 45,
    "97110": 65,
    "J1885": 25,
    "J3420": 30,
    "G0439": 210,
    "G0008": 40,
    "A0428": 850,
}

# code -> UCUM unit (None = text answer), and the panels.
A6_UNITS = {
    "8480-6": "mm[Hg]",
    "8462-4": "mm[Hg]",
    "29463-7": "kg",
    "8302-2": "cm",
    "39156-5": "kg/m2",
    "72166-2": None,
    "4548-4": "%",
    "2345-7": "mg/dL",
    "2160-0": "mg/dL",
    "33914-3": "mL/min/{1.73_m2}",
    "2951-2": "mmol/L",
    "2823-3": "mmol/L",
    "2093-3": "mg/dL",
    "2571-8": "mg/dL",
    "2085-9": "mg/dL",
    "18262-6": "mg/dL",
    "718-7": "g/dL",
    "6690-2": "10*3/uL",
    "777-3": "10*3/uL",
}
A6_PANELS = {
    "80053": {"2345-7", "2160-0", "33914-3", "2951-2", "2823-3"},
    "80061": {"2093-3", "2571-8", "2085-9", "18262-6"},
    "83036": {"4548-4"},
    "85025": {"718-7", "6690-2", "777-3"},
}
VITALS = {"8480-6", "8462-4", "29463-7", "8302-2", "39156-5"}
SOCIAL_HISTORY = {"72166-2"}

# RxCUI -> SCD name.
A7_DRUGS = {
    "861007": "metformin hydrochloride 500 MG Oral Tablet",
    "314076": "lisinopril 10 MG Oral Tablet",
    "197361": "amlodipine 5 MG Oral Tablet",
    "979492": "losartan potassium 50 MG Oral Tablet",
    "617310": "atorvastatin 20 MG Oral Tablet",
    "866427": "24 HR metoprolol succinate 25 MG Extended Release Oral Tablet",
    "1364445": "apixaban 5 MG Oral Tablet",
    "310429": "furosemide 20 MG Oral Tablet",
    "200224": "montelukast 10 MG Oral Tablet",
    "485032": "tiotropium 0.018 MG Inhalation Powder",
    "312941": "sertraline 50 MG Oral Tablet",
    "198051": "omeprazole 20 MG Delayed Release Oral Capsule",
    "197806": "ibuprofen 600 MG Oral Tablet",
    "198014": "naproxen 500 MG Oral Tablet",
    "310325": "ferrous sulfate 325 MG Oral Tablet",
    "308191": "amoxicillin 500 MG Oral Capsule",
    "1648759": "nitrofurantoin, macrocrystals 100 MG Oral Capsule",
    "313161": "sumatriptan 50 MG Oral Tablet",
    "876193": "polyethylene glycol 3350 17000 MG Powder for Oral Solution",
}

LOINC_RE = re.compile(r"^\d{1,5}-\d$")


def loinc_check_digit(number: str) -> int:
    """LOINC's mod-10 check digit for the part before the hyphen.

    Doubling every second digit from the right, starting with the rightmost,
    then summing the digits of the products and the other digits (Luhn).
    """
    total = 0
    for i, ch in enumerate(reversed(number)):
        d = int(ch)
        if i % 2 == 0:
            d *= 2
            d = d - 9 if d > 9 else d
        total += d
    return (10 - total % 10) % 10


def _entry(name: str) -> dict:
    (entry,) = [t for t in ehr.SEED_TABLES if t["name"] == name]
    return entry


def _dicts(name: str) -> list[dict]:
    entry = _entry(name)
    columns = [c for c, _t in entry["columns"]]
    return [dict(zip(columns, row)) for row in entry["rows"]]


def _table_comment(ddl: str) -> str:
    """The table COMMENT's text as SQL reads it (backslash escapes undone)."""
    m = re.search(r"\)\s*COMMENT '((?:[^'\\]|\\.)*)'\s*\Z", ddl)
    assert m, "no table COMMENT after the column list"
    return re.sub(r"\\(.)", r"\1", m.group(1))


_BILLABLE_ICD10 = {code for code, _d, _c, billable in seed.ICD10_ROWS if billable}
_CPT_HCPCS = [row[0] for row in seed.CPT_HCPCS_ROWS]


class TestTheThreeTables(unittest.TestCase):
    def test_seed_tables_in_order_with_their_keys(self):
        self.assertEqual(
            [(t["name"], t["key_columns"], t["owns_table"]) for t in ehr.SEED_TABLES],
            [
                ("ref_charge_master", ("code",), True),
                ("ref_loinc", ("code",), True),
                ("ref_rxnorm", ("rxcui",), True),
            ],
        )

    def test_every_entry_passes_the_seed_s_checks(self):
        for entry in ehr.SEED_TABLES:
            with self.subTest(table=entry["name"]):
                table = seed.prepare_seed_table(entry)
                self.assertEqual(len(table.rows), len(entry["rows"]))

    def test_every_table_carries_its_code_system(self):
        want = {
            "ref_charge_master": "CPT/HCPCS",
            "ref_loinc": "LOINC",
            "ref_rxnorm": "RxNorm",
        }
        for name, system in want.items():
            with self.subTest(table=name):
                self.assertEqual({r["code_system"] for r in _dicts(name)}, {system})
                self.assertEqual(_entry(name)["columns"][-1], ("code_system", "STRING"))


class TestTheChargemaster(unittest.TestCase):
    def test_its_codes_are_the_cpt_hcpcs_codes_exactly(self):
        codes = [r["code"] for r in _dicts("ref_charge_master")]
        self.assertEqual(len(codes), 25)
        self.assertEqual(len(codes), len(set(codes)), "a code priced twice")
        self.assertEqual(codes, _CPT_HCPCS, "not ref_cpt_hcpcs's codes, in order")

    def test_every_price_is_positive_with_two_decimals(self):
        for row in _dicts("ref_charge_master"):
            charge = row["unit_charge"]
            with self.subTest(code=row["code"]):
                self.assertIsInstance(charge, Decimal)
                self.assertGreater(charge, 0)
                self.assertEqual(charge.as_tuple().exponent, -2, "not 2 decimals")
                self.assertLess(charge, Decimal("1e8"), "over DECIMAL(10,2)")

    def test_the_prices_are_spec_40_a8(self):
        got = {r["code"]: r["unit_charge"] for r in _dicts("ref_charge_master")}
        self.assertEqual(
            got,
            {c: Decimal(v).quantize(Decimal("0.01")) for c, v in A8_CHARGES.items()},
        )
        # A benchmark reads 72148 from here.
        self.assertEqual(got["72148"], Decimal("1950.00"))

    def test_one_dated_usd_price_per_code(self):
        for row in _dicts("ref_charge_master"):
            with self.subTest(code=row["code"]):
                self.assertEqual(row["currency"], "USD")
                self.assertIsInstance(row["effective_date"], datetime.date)
                self.assertEqual(
                    row["effective_date"], ehr.CHARGE_MASTER_EFFECTIVE_DATE
                )

    def test_the_table_says_the_prices_are_synthetic(self):
        comment = _table_comment(ehr.CHARGE_MASTER_DDL)
        self.assertIn(
            "synthetic chargemaster, not any provider's or payer's prices", comment
        )


class TestTheLoincCodes(unittest.TestCase):
    def test_the_check_digit_rule_itself(self):
        # Known codes pass and a changed digit fails, so the rule isn't vacuous.
        for code in ("8480-6", "718-7", "4548-4", "18262-6", "33914-3"):
            number, check = code.split("-")
            self.assertEqual(loinc_check_digit(number), int(check), code)
        self.assertNotEqual(loinc_check_digit("8480"), 5)
        self.assertNotEqual(loinc_check_digit("8840"), 6, "a swap went unseen")

    def test_every_code_is_shaped_and_check_digit_valid(self):
        codes = [r["code"] for r in _dicts("ref_loinc")]
        self.assertEqual(len(codes), 19)
        self.assertEqual(len(codes), len(set(codes)), "duplicate LOINC codes")
        for code in codes:
            with self.subTest(code=code):
                self.assertRegex(code, LOINC_RE)
                number, check = code.split("-")
                self.assertEqual(loinc_check_digit(number), int(check))

    def test_codes_and_units_are_spec_40_a6(self):
        got = {r["code"]: r["unit"] for r in _dicts("ref_loinc")}
        self.assertEqual(got, A6_UNITS)

    def test_panels_are_the_billed_cpt_codes_of_a6(self):
        rows = _dicts("ref_loinc")
        panels: dict[str, set[str]] = {}
        for row in rows:
            if row["panel_cpt_code"] is not None:
                panels.setdefault(row["panel_cpt_code"], set()).add(row["code"])
        self.assertEqual(panels, A6_PANELS)
        self.assertLessEqual(set(panels), set(_CPT_HCPCS), "a panel outside CPT")
        for row in rows:
            with self.subTest(code=row["code"]):
                if row["category"] == "laboratory":
                    self.assertIsNotNone(row["panel_cpt_code"], "a lab nobody bills")
                else:
                    self.assertIsNone(row["panel_cpt_code"])

    def test_categories_are_fhir_observation_categories(self):
        by_code = {r["code"]: r["category"] for r in _dicts("ref_loinc")}
        labs = set().union(*A6_PANELS.values())
        self.assertEqual({c for c, k in by_code.items() if k == "vital-signs"}, VITALS)
        self.assertEqual(
            {c for c, k in by_code.items() if k == "social-history"}, SOCIAL_HISTORY
        )
        self.assertEqual({c for c, k in by_code.items() if k == "laboratory"}, labs)

    def test_reference_ranges_are_ordered_numbers(self):
        for row in _dicts("ref_loinc"):
            low, high = row["ref_low"], row["ref_high"]
            with self.subTest(code=row["code"]):
                for bound in (low, high):
                    self.assertTrue(bound is None or type(bound) is float, bound)
                if low is not None and high is not None:
                    self.assertLess(low, high)
                if row["unit"] is None:
                    self.assertEqual((low, high), (None, None), "a text answer")
                if row["category"] == "laboratory":
                    self.assertFalse(low is None and high is None, "no bound to flag")

    def test_descriptions_are_present(self):
        for row in _dicts("ref_loinc"):
            with self.subTest(code=row["code"]):
                self.assertTrue(row["description"].strip())


class TestTheRxNormDrugs(unittest.TestCase):
    def test_rxcuis_and_names_are_spec_40_a7(self):
        rows = _dicts("ref_rxnorm")
        self.assertEqual(len(rows), 19)
        self.assertEqual({r["rxcui"]: r["name"] for r in rows}, A7_DRUGS)
        rxcuis = [r["rxcui"] for r in rows]
        self.assertEqual(len(rxcuis), len(set(rxcuis)), "duplicate RxCUIs")

    def test_every_rxcui_is_all_digits(self):
        for row in _dicts("ref_rxnorm"):
            with self.subTest(rxcui=row["rxcui"]):
                self.assertRegex(row["rxcui"], r"^[0-9]+$")
                self.assertNotEqual(row["rxcui"][0], "0")

    def test_every_indication_is_a_billable_icd10_code(self):
        for row in _dicts("ref_rxnorm"):
            with self.subTest(rxcui=row["rxcui"]):
                self.assertIn(row["typical_indication_icd10"], _BILLABLE_ICD10)

    def test_every_drug_has_a_class(self):
        for row in _dicts("ref_rxnorm"):
            with self.subTest(rxcui=row["rxcui"]):
                self.assertTrue(row["drug_class"].strip())
        classes = {r["drug_class"] for r in _dicts("ref_rxnorm")}
        # The example classes are among them.
        self.assertLessEqual({"NSAID", "statin", "ACE inhibitor"}, classes)


class TestTheModuleIsPureData(unittest.TestCase):
    def test_it_names_no_real_insurer(self):
        source = MODULE_PATH.read_text(encoding="utf-8")
        self.assertIsNone(REAL_INSURER_PATTERN.search(source))
        for entry in ehr.SEED_TABLES:
            for row in entry["rows"]:
                for value in row:
                    if isinstance(value, str):
                        self.assertIsNone(REAL_INSURER_PATTERN.search(value), value)

    def test_it_imports_only_the_standard_library(self):
        tree = ast.parse(MODULE_PATH.read_text(encoding="utf-8"))
        imported = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imported |= {a.name.split(".")[0] for a in node.names}
            elif isinstance(node, ast.ImportFrom):
                imported.add((node.module or "").split(".")[0])
        self.assertLessEqual(imported, {"__future__", "datetime", "decimal"})

    def test_the_ddls_format_with_only_catalog_and_schema(self):
        # seed_all fills each DDL with str.format, so no other brace may appear.
        for entry in ehr.SEED_TABLES:
            with self.subTest(table=entry["name"]):
                ddl = entry["ddl"].format(catalog="c", schema="s")
                self.assertIn(f"TABLE IF NOT EXISTS c.s.{entry['name']} (", ddl)
                self.assertNotIn("CREATE OR REPLACE", ddl)


if __name__ == "__main__":
    unittest.main()
