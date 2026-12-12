"""LakeRCM EHR reference content: pure data, stdlib only.

WHY THIS EXISTS:
    The synthetic EHR bills procedures, records lab results
    and vitals, and prescribes drugs. Three small reference tables give those
    codes their meaning, and this module is their one content source:
        ref_charge_master  the synthetic billed list price of each of the 25
                           CPT/HCPCS codes in ref_cpt_hcpcs. It
                           is the only billed-price table: gold's
                           charge_amount is unit_charge * units, and the claims
                           generator's claim lines read it too. Payer allowed amounts are
                           not here.
        ref_loinc          the 19 LOINC observation codes the generator emits
                           (A.6), with a UCUM unit, a demo adult reference
                           range and the CPT panel that reports each lab.
        ref_rxnorm         the 19 RxNorm drugs (semantic clinical drugs) the
                           generator prescribes (A.7), with a coarse drug
                           class and the billable ICD-10-CM code each is
                           typically prescribed for.

HOW IT IS SEEDED:
    seed_reference_data.py lists this module in SEED_CONTENT_MODULES and runs
    one change-only MERGE per SEED_TABLES entry on every reference_data deploy.
    An entry is a plain dict (name, ddl, columns, key_columns, owns_table,
    rows); the seed checks the rows, renders the values and refuses a bad
    source before any SQL is sent. Each list here is the whole table
    (owns_table=True). This module never imports the seed (the seed imports
    it), so the EHR generator can import it on its own.

SOURCES:
    Code numbers are real. LOINC codes and units were checked against dev's
    RWE observations, and the RxNorm SCDs on NLM RxNav (both 2026-12-10). LOINC is copyright Regenstrief Institute, Inc., and RxNorm
    comes from the U.S. National Library of Medicine; NOTICE.md carries both
    attributions. The descriptions are short readable names, not LOINC's
    official long names. Prices, reference ranges, drug classes and
    indications are demo content: invented or simplified, not clinical
    guidance and not any provider's or payer's prices.
"""

from __future__ import annotations

import datetime
from decimal import Decimal

# =============================================================================
# ref_charge_master: one row per CPT/HCPCS code (key code)
# =============================================================================
# The date this synthetic list took effect. One price per code in v1: several
# dated prices per code would change the key to (code, effective_date), which
# is a contract change.
CHARGE_MASTER_EFFECTIVE_DATE = datetime.date(2026, 1, 1)

# (code, unit_charge in USD). Same codes, same order as ref_cpt_hcpcs. What one
# unit means (97110 per 15 minutes, J-codes per dose unit) is a billing rule,
# not a price, so it isn't here.
CHARGE_MASTER_ROWS: list[tuple[str, Decimal]] = [
    ("99213", Decimal("180.00")),
    ("99214", Decimal("260.00")),
    ("99203", Decimal("210.00")),
    ("99204", Decimal("320.00")),
    ("99283", Decimal("650.00")),
    ("99285", Decimal("1450.00")),
    ("93000", Decimal("95.00")),
    ("71046", Decimal("240.00")),
    ("70551", Decimal("2100.00")),
    ("72148", Decimal("1950.00")),
    ("73721", Decimal("1800.00")),
    ("80053", Decimal("85.00")),
    ("85025", Decimal("55.00")),
    ("80061", Decimal("70.00")),
    ("83036", Decimal("60.00")),
    ("45378", Decimal("2600.00")),
    ("20610", Decimal("320.00")),
    ("36415", Decimal("25.00")),
    ("90471", Decimal("45.00")),
    ("97110", Decimal("65.00")),
    ("J1885", Decimal("25.00")),
    ("J3420", Decimal("30.00")),
    ("G0439", Decimal("210.00")),
    ("G0008", Decimal("40.00")),
    ("A0428", Decimal("850.00")),
]

CHARGE_MASTER_DDL = """\
CREATE TABLE IF NOT EXISTS {catalog}.{schema}.ref_charge_master (
  code STRING COMMENT 'CPT (5 digit) or HCPCS Level II (letter + 4 digit) code, one row per code: the codes of ref_cpt_hcpcs.',
  unit_charge DECIMAL(10,2) COMMENT 'Synthetic billed list price of one unit, in currency. A line charge is unit_charge times units; what one unit means (97110 per 15 minutes, J-codes per dose unit) is a billing rule, not a price.',
  effective_date DATE COMMENT 'The date this synthetic price list took effect. One price per code.',
  currency STRING COMMENT 'ISO 4217 currency code of unit_charge (USD).',
  code_system STRING COMMENT 'Terminology system identifier.'
)
COMMENT 'SYNTHETIC demo reference: synthetic chargemaster, not any provider\\'s or payer\\'s prices. Invented list prices in USD for the CPT/HCPCS codes of ref_cpt_hcpcs, and the only billed-price table. Payer allowed amounts are not here. Seeded by seed_reference_data.py from scripts/ehr_reference_content.py. No PHI.'
"""

# =============================================================================
# ref_loinc: one row per LOINC observation code (key code)
# =============================================================================
# The CPT panels that report the labs (A.6). Vitals and social history are
# recorded at the visit and billed with no panel.
CMP_PANEL, LIPID_PANEL, HBA1C_TEST, CBC_PANEL = "80053", "80061", "83036", "85025"

# (code, description, category, unit, ref_low, ref_high, panel_cpt_code).
# category is the FHIR Observation category; unit is UCUM, None for a coded
# text answer. The ranges are demo adult ranges (one range for every sex and
# age, None where there is no bound) for flagging H and L; they are not
# clinical guidance.
LOINC_ROWS: list[tuple] = [
    # Vitals
    ("8480-6", "Systolic blood pressure", "vital-signs", "mm[Hg]", 90.0, 120.0, None),
    ("8462-4", "Diastolic blood pressure", "vital-signs", "mm[Hg]", 60.0, 80.0, None),
    ("29463-7", "Body weight", "vital-signs", "kg", None, None, None),
    ("8302-2", "Body height", "vital-signs", "cm", None, None, None),
    ("39156-5", "Body mass index", "vital-signs", "kg/m2", 18.5, 24.9, None),
    ("72166-2", "Tobacco smoking status", "social-history", None, None, None, None),
    # Labs
    ("4548-4", "Hemoglobin A1c", "laboratory", "%", 4.0, 5.6, HBA1C_TEST),
    (
        "2345-7",
        "Glucose, serum or plasma",
        "laboratory",
        "mg/dL",
        70.0,
        99.0,
        CMP_PANEL,
    ),
    (
        "2160-0",
        "Creatinine, serum or plasma",
        "laboratory",
        "mg/dL",
        0.6,
        1.3,
        CMP_PANEL,
    ),
    (
        "33914-3",
        "Estimated glomerular filtration rate (creatinine-based)",
        "laboratory",
        "mL/min/{1.73_m2}",
        60.0,
        None,
        CMP_PANEL,
    ),
    (
        "2951-2",
        "Sodium, serum or plasma",
        "laboratory",
        "mmol/L",
        136.0,
        145.0,
        CMP_PANEL,
    ),
    (
        "2823-3",
        "Potassium, serum or plasma",
        "laboratory",
        "mmol/L",
        3.5,
        5.1,
        CMP_PANEL,
    ),
    (
        "2093-3",
        "Total cholesterol, serum or plasma",
        "laboratory",
        "mg/dL",
        None,
        200.0,
        LIPID_PANEL,
    ),
    (
        "2571-8",
        "Triglycerides, serum or plasma",
        "laboratory",
        "mg/dL",
        None,
        150.0,
        LIPID_PANEL,
    ),
    (
        "2085-9",
        "HDL cholesterol, serum or plasma",
        "laboratory",
        "mg/dL",
        40.0,
        None,
        LIPID_PANEL,
    ),
    (
        "18262-6",
        "LDL cholesterol (direct assay), serum or plasma",
        "laboratory",
        "mg/dL",
        None,
        100.0,
        LIPID_PANEL,
    ),
    ("718-7", "Hemoglobin, blood", "laboratory", "g/dL", 12.0, 17.5, CBC_PANEL),
    (
        "6690-2",
        "Leukocytes (white blood cell count), blood",
        "laboratory",
        "10*3/uL",
        4.5,
        11.0,
        CBC_PANEL,
    ),
    ("777-3", "Platelets, blood", "laboratory", "10*3/uL", 150.0, 450.0, CBC_PANEL),
]

LOINC_DDL = """\
CREATE TABLE IF NOT EXISTS {catalog}.{schema}.ref_loinc (
  code STRING COMMENT 'LOINC code: up to 5 digits, a hyphen and its mod-10 check digit.',
  description STRING COMMENT 'Short readable name of the observation (not the LOINC long name).',
  category STRING COMMENT 'FHIR Observation category: vital-signs, laboratory or social-history.',
  unit STRING COMMENT 'UCUM unit of the value; NULL for a coded text answer.',
  ref_low DOUBLE COMMENT 'Lower bound of the demo adult reference range, in unit; NULL when there is no lower bound. Not clinical guidance.',
  ref_high DOUBLE COMMENT 'Upper bound of the demo adult reference range, in unit; NULL when there is no upper bound. Not clinical guidance.',
  panel_cpt_code STRING COMMENT 'CPT code of the billed lab panel that reports this result (80053, 80061, 83036 or 85025); NULL for vitals and social history.',
  code_system STRING COMMENT 'Terminology system identifier.'
)
COMMENT 'SYNTHETIC demo reference: the LOINC observation codes the synthetic EHR records, with UCUM units, demo reference ranges and the billed panel. LOINC is copyright Regenstrief Institute, Inc. (see NOTICE.md). Seeded by seed_reference_data.py from scripts/ehr_reference_content.py. No PHI.'
"""

# =============================================================================
# ref_rxnorm: one row per RxNorm semantic clinical drug (key rxcui)
# =============================================================================
# (rxcui, name, drug_class, typical_indication_icd10). Names are the RxNorm SCD
# names (A.7). typical_indication_icd10 is a billable code in ref_icd10_cm,
# the condition the generator's modules prescribe it for (A.1).
RXNORM_ROWS: list[tuple[str, str, str, str]] = [
    ("861007", "metformin hydrochloride 500 MG Oral Tablet", "biguanide", "E11.9"),
    ("314076", "lisinopril 10 MG Oral Tablet", "ACE inhibitor", "I10"),
    ("197361", "amlodipine 5 MG Oral Tablet", "calcium channel blocker", "I10"),
    (
        "979492",
        "losartan potassium 50 MG Oral Tablet",
        "angiotensin receptor blocker",
        "I10",
    ),
    ("617310", "atorvastatin 20 MG Oral Tablet", "statin", "E78.5"),
    (
        "866427",
        "24 HR metoprolol succinate 25 MG Extended Release Oral Tablet",
        "beta blocker",
        "I25.10",
    ),
    ("1364445", "apixaban 5 MG Oral Tablet", "anticoagulant", "I48.91"),
    ("310429", "furosemide 20 MG Oral Tablet", "loop diuretic", "I50.9"),
    (
        "200224",
        "montelukast 10 MG Oral Tablet",
        "leukotriene receptor antagonist",
        "J45.909",
    ),
    (
        "485032",
        "tiotropium 0.018 MG Inhalation Powder",
        "anticholinergic bronchodilator",
        "J44.9",
    ),
    ("312941", "sertraline 50 MG Oral Tablet", "SSRI", "F32.9"),
    (
        "198051",
        "omeprazole 20 MG Delayed Release Oral Capsule",
        "proton pump inhibitor",
        "K21.9",
    ),
    ("197806", "ibuprofen 600 MG Oral Tablet", "NSAID", "M54.50"),
    ("198014", "naproxen 500 MG Oral Tablet", "NSAID", "M17.11"),
    ("310325", "ferrous sulfate 325 MG Oral Tablet", "iron supplement", "D64.9"),
    ("308191", "amoxicillin 500 MG Oral Capsule", "penicillin antibiotic", "J02.9"),
    (
        "1648759",
        "nitrofurantoin, macrocrystals 100 MG Oral Capsule",
        "urinary anti-infective",
        "N39.0",
    ),
    ("313161", "sumatriptan 50 MG Oral Tablet", "triptan", "G43.909"),
    (
        "876193",
        "polyethylene glycol 3350 17000 MG Powder for Oral Solution",
        "osmotic laxative",
        "K59.00",
    ),
]

RXNORM_DDL = """\
CREATE TABLE IF NOT EXISTS {catalog}.{schema}.ref_rxnorm (
  rxcui STRING COMMENT 'RxNorm concept unique identifier (RxCUI) of a semantic clinical drug: digits only.',
  name STRING COMMENT 'RxNorm semantic clinical drug name: ingredient, strength and dose form.',
  drug_class STRING COMMENT 'Coarse therapeutic class for analytics, for example NSAID, statin or ACE inhibitor.',
  typical_indication_icd10 STRING COMMENT 'A billable ICD-10-CM code in ref_icd10_cm that the synthetic EHR prescribes this drug for.',
  code_system STRING COMMENT 'Terminology system identifier.'
)
COMMENT 'SYNTHETIC demo reference: the RxNorm drugs the synthetic EHR prescribes, with a drug class and a typical indication. RxNorm is from the U.S. National Library of Medicine (see NOTICE.md). Seeded by seed_reference_data.py from scripts/ehr_reference_content.py. No PHI.'
"""

# =============================================================================
# SEED_TABLES: what seed_reference_data.py writes from this module, in order
# =============================================================================
SEED_TABLES: list[dict] = [
    {
        "name": "ref_charge_master",
        "ddl": CHARGE_MASTER_DDL,
        "columns": (
            ("code", "STRING"),
            ("unit_charge", "DECIMAL(10,2)"),
            ("effective_date", "DATE"),
            ("currency", "STRING"),
            ("code_system", "STRING"),
        ),
        "key_columns": ("code",),
        "owns_table": True,
        "rows": [
            (code, charge, CHARGE_MASTER_EFFECTIVE_DATE, "USD", "CPT/HCPCS")
            for code, charge in CHARGE_MASTER_ROWS
        ],
    },
    {
        "name": "ref_loinc",
        "ddl": LOINC_DDL,
        "columns": (
            ("code", "STRING"),
            ("description", "STRING"),
            ("category", "STRING"),
            ("unit", "STRING"),
            ("ref_low", "DOUBLE"),
            ("ref_high", "DOUBLE"),
            ("panel_cpt_code", "STRING"),
            ("code_system", "STRING"),
        ),
        "key_columns": ("code",),
        "owns_table": True,
        "rows": [(*row, "LOINC") for row in LOINC_ROWS],
    },
    {
        "name": "ref_rxnorm",
        "ddl": RXNORM_DDL,
        "columns": (
            ("rxcui", "STRING"),
            ("name", "STRING"),
            ("drug_class", "STRING"),
            ("typical_indication_icd10", "STRING"),
            ("code_system", "STRING"),
        ),
        "key_columns": ("rxcui",),
        "owns_table": True,
        "rows": [(*row, "RxNorm") for row in RXNORM_ROWS],
    },
]
