"""LakeRCM claims generator reference content: pure data, stdlib only.

WHY THIS EXISTS:
    The claims generator makes fictional professional claims on
    request from SQL table functions. Those functions compute every claim from
    small reference tables: which fictional payers and plans exist, which visit
    shapes each specialty bills, which diagnoses support which procedure, which
    payer needs an authorization for which code, and how each CARC denial is
    planted coherently in the claim. This module is the single content source
    for those 12 tables.

HOW IT IS SEEDED:
    The module exports SEED_TABLES in the seam shape agreed with
    seed_reference_data.py: one dict per table with
    `name`, `ddl`, `columns` ((name, type) pairs in DDL order), `key_columns`,
    `owns_table` and `rows` (Python values in column order; None is SQL NULL and
    never appears in a key). The seed renders the values, validates arity, NULL,
    empty and duplicate keys before any SQL is sent, and runs one change-only
    MERGE per table. This module never imports the seed (the seed imports it).

WHAT IS DELIBERATELY NOT HERE:
    * Prices. ref_charge_master (ehr content) is the only billed-price
      table. ref_claim_billing_rule holds unit labels and unit caps only.
    * Payer names as literals. They come from payer_policy_content's
      FICTIONAL_PAYERS (frozen); ids and prefixes are derived.
    * ARRAY columns. carc_mix and synonyms are comma-separated STRINGs that the
      functions split(): the seam's types have no ARRAY.

SYNTHETIC: every payer, plan, weight, rate and rule below is invented for this
demo. CARC, RARC, POS, CPT/HCPCS and ICD-10 code NUMBERS are real; their
descriptions here are paraphrases, not the X12, CMS or AMA text, and code lists
are revised often, so re-verify before quoting any of them to a customer.
"""

from __future__ import annotations

from payer_policy_content import FICTIONAL_PAYERS

# =============================================================================
# Helpers
# =============================================================================

# The column types this module uses: a subset of what the seed renders
# (STRING, INT, BOOLEAN, DATE, DECIMAL(p,s), DOUBLE).
SEED_TYPES = frozenset({"STRING", "INT", "DOUBLE"})

# Characters a DDL COMMENT can't hold here: a quote ends the literal, a
# backslash is an escape in Databricks SQL, and braces collide with the
# {catalog}/{schema} placeholders the seed fills in with str.format.
_COMMENT_FORBIDDEN = ("'", "\\", "{", "}")


def payer_slug(payer: str) -> str:
    """`Two Words` -> `two-words`: the id stem of a payer's rows."""
    return payer.lower().replace(" ", "-")


def member_prefix(payer: str) -> str:
    """The first three letters of the payer, upper-case: docgen's _member_id rule."""
    return "".join(ch for ch in payer.upper() if ch.isalpha())[:3]


def _comment(text: str) -> str:
    for ch in _COMMENT_FORBIDDEN:
        if ch in text:
            raise ValueError(f"DDL comment holds {ch!r}: {text!r}")
    return f"'{text}'"


def _table(
    name: str,
    comment: str,
    columns: tuple[tuple[str, str, str], ...],
    key_columns: tuple[str, ...],
    rows: list[tuple],
) -> dict:
    """One SEED_TABLES entry. The DDL is built from the same column list, so the
    DDL and `columns` can't drift apart."""
    body = ",\n".join(
        f"  {col} {typ} COMMENT {_comment(text)}" for col, typ, text in columns
    )
    ddl = (
        f"CREATE TABLE IF NOT EXISTS {{catalog}}.{{schema}}.{name} (\n{body}\n)\n"
        f"COMMENT {_comment(comment)}\n"
    )
    return {
        "name": name,
        "ddl": ddl,
        "columns": tuple((col, typ) for col, typ, _text in columns),
        "key_columns": key_columns,
        "owns_table": True,
        "rows": rows,
    }


_SEEDED = (
    "Seeded on every reference_data deploy by seed_reference_data.py, a "
    "change-only MERGE from scripts/claims_reference_content.py."
)
_SENSITIVITY = "Synthetic demo content, no PHI and no real payer data."

# =============================================================================
# ref_claim_payer_profile: one row per fictional payer
# =============================================================================
# Keyed by member prefix, never by payer name, so the module holds no payer
# literal (the names come from FICTIONAL_PAYERS). Weights, denial rates and the
# CARC mixes are the Denial Trends feed's (denials_demo.py:155-189); timely
# filing and allowed factors are invented.
# carc_mix keeps the feed's 7 slots, repeats included: a repeat is a weight.
_PAYER_PARAMS: dict[str, tuple[float, float, int, float, tuple[str, ...]]] = {
    #      mix,  base rate, filing, allowed, carc_mix
    "VER": (0.22, 0.065, 90, 0.62, ("96", "151", "16", "31", "50", "252", "29")),
    "SOL": (0.22, 0.090, 180, 0.55, ("16", "16", "11", "18", "29", "31", "96")),
    "KES": (0.19, 0.070, 120, 0.58, ("252", "252", "151", "50", "96", "16", "31")),
    "OAK": (0.18, 0.070, 90, 0.60, ("16", "96", "31", "29", "18", "50", "97")),
    "SIL": (0.19, 0.060, 365, 0.65, ("119", "96", "4", "16", "31", "50", "252")),
}

PAYER_IDS: dict[str, str] = {p: f"payer-{payer_slug(p)}" for p in FICTIONAL_PAYERS}
_PAYER_BY_PREFIX: dict[str, str] = {member_prefix(p): p for p in FICTIONAL_PAYERS}

PAYER_PROFILE_ROWS: list[tuple] = [
    (
        PAYER_IDS[payer],
        payer,
        member_prefix(payer),
        _PAYER_PARAMS[member_prefix(payer)][0],
        _PAYER_PARAMS[member_prefix(payer)][1],
        _PAYER_PARAMS[member_prefix(payer)][2],
        _PAYER_PARAMS[member_prefix(payer)][3],
        ",".join(_PAYER_PARAMS[member_prefix(payer)][4]),
    )
    for payer in FICTIONAL_PAYERS
]

_PAYER_PROFILE = _table(
    "ref_claim_payer_profile",
    "SYNTHETIC claims generator reference: one row per fictional payer, with the "
    "claim mix weight, baseline denial rate, timely filing limit, illustrative "
    "allowed-amount factor and CARC mix the generator functions draw from. Grain: "
    "payer. Joins: ref_claim_plan and ref_claim_auth_rule on payer_id. "
    + _SEEDED
    + " "
    + _SENSITIVITY
    + " Every payer and value is invented.",
    (
        ("payer_id", "STRING", "Key. payer- plus the payer name slug."),
        ("payer", "STRING", "Fictional payer display name, one of FICTIONAL_PAYERS."),
        (
            "member_prefix",
            "STRING",
            "First 3 letters of the payer, upper-case; member tokens start SYN- plus this prefix.",
        ),
        (
            "mix_weight",
            "DOUBLE",
            "Share of generated claims for this payer when no payer is named; the 5 weights sum to 1.",
        ),
        (
            "base_denial_rate",
            "DOUBLE",
            "Baseline probability a claim from this payer is denied, before the prior-auth add-on.",
        ),
        (
            "timely_filing_days",
            "INT",
            "Days after the service date within which a claim must be submitted; later is a CARC 29 denial.",
        ),
        (
            "allowed_factor",
            "DOUBLE",
            "Illustrative allowed amount = line charge x this factor on paid lines. Not a real contract rate.",
        ),
        (
            "carc_mix",
            "STRING",
            "Comma-separated CARC codes drawn uniformly for a non-auth denial; a repeated code is a weight. split() it.",
        ),
    ),
    ("payer_id",),
    PAYER_PROFILE_ROWS,
)

# =============================================================================
# ref_claim_plan: every payer offers PPO, HMO and EPO (15 plans)
# =============================================================================
PLAN_TYPES: tuple[tuple[str, float], ...] = (("PPO", 0.5), ("HMO", 0.3), ("EPO", 0.2))

PLAN_ROWS: list[tuple] = [
    (
        f"plan-{payer_slug(payer)}-{plan_type.lower()}",
        PAYER_IDS[payer],
        payer,
        plan_type,
        f"{payer} {plan_type}",
        weight,
    )
    for payer in FICTIONAL_PAYERS
    for plan_type, weight in PLAN_TYPES
]

_PLAN = _table(
    "ref_claim_plan",
    "SYNTHETIC claims generator reference: the invented health plans each fictional "
    "payer offers (PPO, HMO and EPO for every payer). Grain: plan. Joins: "
    "ref_claim_payer_profile on payer_id. " + _SEEDED + " " + _SENSITIVITY,
    (
        (
            "plan_id",
            "STRING",
            "Key. plan- plus the payer slug plus the plan type, lower-case.",
        ),
        (
            "payer_id",
            "STRING",
            "The payer offering the plan; ref_claim_payer_profile.payer_id.",
        ),
        ("payer", "STRING", "Fictional payer display name, denormalized for readers."),
        ("plan_type", "STRING", "PPO, HMO or EPO."),
        ("plan_name", "STRING", "Display name: the payer name and the plan type."),
        (
            "mix_weight",
            "DOUBLE",
            "Share of the payer claims on this plan; the 3 weights of a payer sum to 1.",
        ),
    ),
    ("plan_id",),
    PLAN_ROWS,
)

# =============================================================================
# ref_claim_specialty
# =============================================================================
# practice_label is a practice name docgen prints for the specialty
# (synthetic_data/docgen.py _SPECIALTIES_BY_CODE / _SPECIALTIES_BY_CATEGORY).
SPECIALTY_ROWS: list[tuple] = [
    (
        "primary_care",
        "Primary care",
        "primary care,family medicine,internal medicine,office visit,checkup,"
        "wellness,telehealth",
        "Family Medicine",
    ),
    (
        "cardiology",
        "Cardiology",
        "cardiology,cardiac,heart,ecg,ekg",
        "Cardiology Group",
    ),
    ("radiology", "Radiology", "radiology,imaging,mri,x-ray,xray,ct", "Imaging Center"),
    (
        "laboratory",
        "Laboratory",
        "laboratory,lab,labs,blood work,blood test",
        "Diagnostic Laboratory",
    ),
    (
        "orthopedics",
        "Orthopedics",
        "orthopedics,orthopedic,ortho,joint injection,knee injection",
        "Orthopedic Associates",
    ),
    (
        "physical_therapy",
        "Physical therapy",
        "physical therapy,pt,therapy,rehab,rehabilitation,therapeutic exercise",
        "Physical Therapy",
    ),
    (
        "gastroenterology",
        "Gastroenterology",
        "gastroenterology,gi,gastro,colonoscopy",
        "Gastroenterology Associates",
    ),
    (
        "emergency",
        "Emergency department",
        "emergency,ed,er,emergency department,emergency room",
        "Emergency Physicians",
    ),
    ("ambulance", "Ambulance", "ambulance,ems,transport,bls", "Ambulance Services"),
]

_SPECIALTY = _table(
    "ref_claim_specialty",
    "SYNTHETIC claims generator reference: the 9 specialties the generator bills, "
    "with the words a request may use for each. Grain: specialty. Joins: "
    "ref_claim_template on specialty. " + _SEEDED + " " + _SENSITIVITY,
    (
        ("specialty", "STRING", "Key. Specialty id, lower-case snake case."),
        ("display_name", "STRING", "Human-readable specialty name."),
        (
            "synonyms",
            "STRING",
            "Comma-separated lower-case words a request may use for this specialty; each belongs to one specialty only. split() it.",
        ),
        (
            "practice_label",
            "STRING",
            "Practice name the synthetic document generator prints for this specialty.",
        ),
    ),
    ("specialty",),
    SPECIALTY_ROWS,
)

# =============================================================================
# ref_claim_template + ref_claim_template_line: visit shapes
# =============================================================================
# Template weights are global: with no specialty named, the generator draws a
# template over all 21. Advanced imaging (70551, 72148, 73721) is 15% of
# claims, close to the Denial Trends feed's 17.5% (denials_demo.py:157-161).
# anchor_line is the line whose diagnosis becomes the claim's principal one.
# It is the reason for the visit: the ECG on card_ecg, the injection on
# ortho_inj, the lab test (not the blood draw) on the lab templates.
TEMPLATE_ROWS: list[tuple] = [
    (
        "pc_est_low",
        "primary_care",
        0.13,
        "11",
        1,
        "Established patient office visit, low complexity",
    ),
    (
        "pc_est_mod",
        "primary_care",
        0.07,
        "11",
        1,
        "Established patient office visit, moderate complexity",
    ),
    (
        "pc_new_low",
        "primary_care",
        0.04,
        "11",
        1,
        "New patient office visit, low complexity",
    ),
    (
        "pc_new_mod",
        "primary_care",
        0.04,
        "11",
        1,
        "New patient office visit, moderate complexity",
    ),
    (
        "pc_tele",
        "primary_care",
        0.03,
        "10",
        1,
        "Telehealth visit in the patient's home, established patient",
    ),
    (
        "pc_labs",
        "primary_care",
        0.05,
        "11",
        1,
        "Office visit with an in-office blood draw and lab tests",
    ),
    ("pc_awv", "primary_care", 0.03, "11", 1, "Annual wellness visit"),
    (
        "card_ecg",
        "cardiology",
        0.04,
        "11",
        2,
        "Cardiology office visit with an electrocardiogram",
    ),
    (
        "card_lipid",
        "cardiology",
        0.02,
        "11",
        3,
        "Cardiology follow-up with a lipid panel",
    ),
    ("img_lumbar", "radiology", 0.06, "11", 1, "MRI of the lumbar spine"),
    ("img_brain", "radiology", 0.05, "11", 1, "MRI of the brain"),
    ("img_chest", "radiology", 0.05, "11", 1, "Two-view chest X-ray"),
    (
        "img_knee",
        "radiology",
        0.04,
        "11",
        1,
        "MRI of the knee, side from the diagnosis",
    ),
    (
        "lab_panel",
        "laboratory",
        0.07,
        "81",
        2,
        "Independent lab: blood draw and metabolic panel",
    ),
    (
        "lab_a1c",
        "laboratory",
        0.04,
        "81",
        2,
        "Independent lab: blood draw and hemoglobin A1c",
    ),
    (
        "ortho_inj",
        "orthopedics",
        0.04,
        "11",
        2,
        "Orthopedic visit with a knee joint injection",
    ),
    (
        "pt_visit",
        "physical_therapy",
        0.05,
        "11",
        1,
        "Physical therapy session, therapeutic exercise",
    ),
    (
        "gi_colo",
        "gastroenterology",
        0.03,
        "24",
        1,
        "Diagnostic colonoscopy at an ambulatory surgical center",
    ),
    (
        "ed_mod",
        "emergency",
        0.06,
        "23",
        1,
        "Emergency department visit, moderate complexity",
    ),
    (
        "ed_high",
        "emergency",
        0.04,
        "23",
        1,
        "Emergency department visit, high complexity",
    ),
    (
        "amb_bls",
        "ambulance",
        0.02,
        "41",
        1,
        "Non-emergency basic life support ambulance transport",
    ),
]

# (template_id, line_seq, cpt_code, modifier_rule, units_min, units_max,
# include_prob). modifier_rule: None, a literal modifier (25, 95, GP), or SIDE
# (RT or LT from the pointed diagnosis's laterality). The anchor line always
# appears (include_prob 1.0); other lines appear when the draw is under it.
TEMPLATE_LINE_ROWS: list[tuple] = [
    ("pc_est_low", 1, "99213", None, 1, 1, 1.0),
    ("pc_est_mod", 1, "99214", None, 1, 1, 1.0),
    ("pc_new_low", 1, "99203", None, 1, 1, 1.0),
    ("pc_new_mod", 1, "99204", None, 1, 1, 1.0),
    ("pc_tele", 1, "99213", "95", 1, 1, 1.0),
    ("pc_labs", 1, "99214", None, 1, 1, 1.0),
    ("pc_labs", 2, "36415", None, 1, 1, 1.0),
    ("pc_labs", 3, "80053", None, 1, 1, 0.6),
    ("pc_labs", 4, "83036", None, 1, 1, 0.4),
    ("pc_labs", 5, "80061", None, 1, 1, 0.3),
    ("pc_awv", 1, "G0439", None, 1, 1, 1.0),
    ("card_ecg", 1, "99214", None, 1, 1, 1.0),
    ("card_ecg", 2, "93000", None, 1, 1, 1.0),
    ("card_lipid", 1, "99213", None, 1, 1, 1.0),
    ("card_lipid", 2, "36415", None, 1, 1, 1.0),
    ("card_lipid", 3, "80061", None, 1, 1, 1.0),
    ("img_lumbar", 1, "72148", None, 1, 1, 1.0),
    ("img_brain", 1, "70551", None, 1, 1, 1.0),
    ("img_chest", 1, "71046", None, 1, 1, 1.0),
    ("img_knee", 1, "73721", "SIDE", 1, 1, 1.0),
    ("lab_panel", 1, "36415", None, 1, 1, 1.0),
    ("lab_panel", 2, "80053", None, 1, 1, 1.0),
    ("lab_panel", 3, "85025", None, 1, 1, 0.5),
    ("lab_panel", 4, "80061", None, 1, 1, 0.3),
    ("lab_a1c", 1, "36415", None, 1, 1, 1.0),
    ("lab_a1c", 2, "83036", None, 1, 1, 1.0),
    ("ortho_inj", 1, "99213", "25", 1, 1, 1.0),
    ("ortho_inj", 2, "20610", "SIDE", 1, 1, 1.0),
    ("pt_visit", 1, "97110", "GP", 2, 4, 1.0),
    ("gi_colo", 1, "45378", None, 1, 1, 1.0),
    ("ed_mod", 1, "99283", None, 1, 1, 1.0),
    ("ed_mod", 2, "71046", None, 1, 1, 0.3),
    ("ed_mod", 3, "93000", None, 1, 1, 0.3),
    ("ed_high", 1, "99285", None, 1, 1, 1.0),
    ("ed_high", 2, "93000", None, 1, 1, 0.6),
    ("ed_high", 3, "71046", None, 1, 1, 0.4),
    ("amb_bls", 1, "A0428", None, 1, 1, 1.0),
]

MODIFIER_RULES = frozenset({"25", "95", "GP", "SIDE"})

_TEMPLATE = _table(
    "ref_claim_template",
    "SYNTHETIC claims generator reference: the visit shapes (templates) a generated "
    "claim is built from. Grain: template. Joins: ref_claim_template_line on "
    "template_id, ref_claim_specialty on specialty, ref_place_of_service on "
    "pos_code. " + _SEEDED + " " + _SENSITIVITY,
    (
        ("template_id", "STRING", "Key. Template id."),
        (
            "specialty",
            "STRING",
            "The specialty billing this visit shape; ref_claim_specialty.specialty.",
        ),
        (
            "mix_weight",
            "DOUBLE",
            "Draw weight over all templates when no specialty is named; renormalized within a specialty.",
        ),
        ("pos_code", "STRING", "Place of service; ref_place_of_service.pos_code."),
        (
            "anchor_line",
            "INT",
            "line_seq of the line whose diagnosis is the principal one; that line is always billed.",
        ),
        ("description", "STRING", "What the visit is."),
    ),
    ("template_id",),
    TEMPLATE_ROWS,
)

_TEMPLATE_LINE = _table(
    "ref_claim_template_line",
    "SYNTHETIC claims generator reference: the service lines of each visit template. "
    "Grain: template and line_seq. Joins: ref_claim_template on template_id, "
    "ref_cpt_hcpcs on cpt_code. " + _SEEDED + " " + _SENSITIVITY,
    (
        ("template_id", "STRING", "Key part 1; ref_claim_template.template_id."),
        ("line_seq", "INT", "Key part 2. Line order within the template, from 1."),
        (
            "cpt_code",
            "STRING",
            "CPT or HCPCS code billed on the line; ref_cpt_hcpcs.code.",
        ),
        (
            "modifier_rule",
            "STRING",
            "NULL, a modifier billed as is (25, 95, GP), or SIDE for RT or LT from the diagnosis laterality.",
        ),
        ("units_min", "INT", "Fewest units the line bills."),
        (
            "units_max",
            "INT",
            "Most units a paid line bills; never above ref_claim_billing_rule.max_units.",
        ),
        (
            "include_prob",
            "DOUBLE",
            "Probability the line appears; 1.0 on the anchor line.",
        ),
    ),
    ("template_id", "line_seq"),
    TEMPLATE_LINE_ROWS,
)

# =============================================================================
# ref_claim_dx_support: which diagnoses support which billed code
# =============================================================================
# Only billable ICD-10 codes: the non-billable parents (M54.5, M25.56, J45.9)
# are CARC 146's planted defect, never support. Policy-named pairs are kept
# (payer_policy_content.py): POL-VD-MRI-001, POL-KS-COL-008, POL-KS-INJ-017,
# POL-OK-LAB-005, POL-SH-AWV-009, POL-OK-PT-021, POL-SH-ECG-015. POL-KS-RESP-019
# says a chest X-ray for uncomplicated bronchitis or pharyngitis is NOT
# covered, so 71046 is never supported by J20.9 or J02.9. An E/M line billed
# with a procedure supports the procedure's diagnoses, so the whole claim
# can sit on one principal diagnosis (the prototype put pharyngitis on an
# injection visit's E/M line).
LATERALITY: dict[str, str] = {"M25.561": "RT", "M25.562": "LT", "M17.11": "RT"}

_DX_SUPPORT: dict[str, tuple[tuple[str, float], ...]] = {
    "99213": (
        ("E11.9", 3.0),
        ("I10", 3.0),
        ("E78.5", 2.0),
        ("J02.9", 2.0),
        ("J20.9", 2.0),
        ("M54.50", 2.0),
        ("J45.909", 1.0),
        ("J44.9", 1.0),
        ("N39.0", 1.0),
        ("K21.9", 1.0),
        ("F41.1", 1.0),
        ("F32.9", 1.0),
        ("G47.33", 1.0),
        ("I25.10", 1.0),
        ("R10.9", 1.0),
        ("M25.561", 1.0),
        ("M25.562", 1.0),
        ("M17.11", 1.0),
    ),
    "99214": (
        ("E11.9", 3.0),
        ("I10", 3.0),
        ("E11.65", 2.0),
        ("E78.5", 2.0),
        ("I25.10", 1.0),
        ("I48.91", 1.0),
        ("I50.9", 1.0),
        ("R07.9", 1.0),
        ("J44.9", 1.0),
        ("N18.9", 1.0),
        ("F32.9", 1.0),
        ("F41.1", 1.0),
        ("E66.9", 1.0),
        ("G47.33", 1.0),
    ),
    "99203": (
        ("J02.9", 2.0),
        ("J20.9", 2.0),
        ("M54.50", 2.0),
        ("R51.9", 1.0),
        ("K21.9", 1.0),
        ("F41.1", 1.0),
        ("I10", 1.0),
        ("E66.9", 1.0),
        ("G43.909", 1.0),
        ("R10.9", 1.0),
    ),
    "99204": (
        ("M54.50", 2.0),
        ("E11.9", 1.0),
        ("I10", 1.0),
        ("G43.909", 1.0),
        ("R07.9", 1.0),
        ("K21.9", 1.0),
        ("F32.9", 1.0),
        ("G47.33", 1.0),
        ("N18.9", 1.0),
        ("E66.9", 1.0),
    ),
    "G0439": (("Z00.00", 1.0),),
    "36415": (
        ("E11.9", 1.0),
        ("E11.65", 1.0),
        ("E78.5", 1.0),
        ("I10", 1.0),
        ("N18.9", 1.0),
        ("D64.9", 1.0),
        ("I25.10", 1.0),
        ("E66.9", 1.0),
        ("Z00.00", 1.0),
    ),
    "80053": (
        ("E11.9", 2.0),
        ("I10", 2.0),
        ("N18.9", 1.0),
        ("E66.9", 1.0),
        ("Z00.00", 1.0),
    ),
    "80061": (("E78.5", 3.0), ("I25.10", 1.0), ("E11.9", 1.0), ("I10", 1.0)),
    "83036": (("E11.9", 2.0), ("E11.65", 1.0)),
    "85025": (("D64.9", 2.0), ("N18.9", 1.0), ("Z00.00", 1.0)),
    "93000": (
        ("R07.9", 2.0),
        ("I48.91", 1.0),
        ("I25.10", 1.0),
        ("I10", 1.0),
        ("I50.9", 1.0),
    ),
    "71046": (
        ("R07.9", 2.0),
        ("J44.9", 1.0),
        ("J45.909", 1.0),
        ("I50.9", 1.0),
        ("U07.1", 1.0),
    ),
    "72148": (("M54.50", 1.0),),
    "70551": (("G43.909", 1.0), ("R51.9", 1.0)),
    "73721": (("M25.561", 1.0), ("M25.562", 1.0), ("M17.11", 1.0)),
    "20610": (("M25.561", 1.0), ("M25.562", 1.0), ("M17.11", 1.0)),
    "97110": (("M54.50", 2.0), ("M25.561", 1.0), ("M25.562", 1.0), ("M17.11", 1.0)),
    "45378": (("D64.9", 1.0), ("R10.9", 1.0), ("K59.00", 1.0)),
    "99283": (
        ("R10.9", 2.0),
        ("R07.9", 1.0),
        ("R51.9", 1.0),
        ("J20.9", 1.0),
        ("J45.909", 1.0),
        ("N39.0", 1.0),
        ("M54.50", 1.0),
        ("U07.1", 1.0),
        ("G43.909", 1.0),
    ),
    "99285": (
        ("R07.9", 2.0),
        ("I48.91", 1.0),
        ("I50.9", 1.0),
        ("J44.9", 1.0),
        ("R10.9", 1.0),
        ("U07.1", 1.0),
        ("I25.10", 1.0),
    ),
    "A0428": (("N18.9", 1.0), ("I50.9", 1.0)),
}

DX_SUPPORT_ROWS: list[tuple] = [
    (cpt, icd, weight, LATERALITY.get(icd))
    for cpt, pairs in _DX_SUPPORT.items()
    for icd, weight in pairs
]

_DX_SUPPORT_TABLE = _table(
    "ref_claim_dx_support",
    "SYNTHETIC claims generator reference: the ICD-10-CM diagnoses that support each "
    "billed CPT or HCPCS code, so paid claims are medically coherent. Grain: code "
    "and diagnosis. Joins: ref_cpt_hcpcs on cpt_code, ref_icd10_cm on icd10_code. "
    "Pairs follow the synthetic payer policies where a policy names them. "
    + _SEEDED
    + " "
    + _SENSITIVITY,
    (
        ("cpt_code", "STRING", "Key part 1. CPT or HCPCS code; ref_cpt_hcpcs.code."),
        (
            "icd10_code",
            "STRING",
            "Key part 2. Billable ICD-10-CM code supporting it; ref_icd10_cm.code.",
        ),
        (
            "weight",
            "DOUBLE",
            "Relative draw weight among the diagnoses supporting this code.",
        ),
        (
            "laterality",
            "STRING",
            "RT or LT for a sided diagnosis, else NULL; drives the SIDE modifier rule.",
        ),
    ),
    ("cpt_code", "icd10_code"),
    DX_SUPPORT_ROWS,
)

# =============================================================================
# ref_claim_auth_rule: (payer, code) needing prior auth or a referral
# =============================================================================
ADVANCED_IMAGING = ("70551", "72148", "73721")

AUTH_RULE_ROWS: list[tuple] = [
    (
        PAYER_IDS[payer],
        cpt,
        "prior_authorization",
        "POL-VD-PA-014" if member_prefix(payer) == "VER" else "denials_demo",
    )
    for payer in FICTIONAL_PAYERS
    for cpt in ADVANCED_IMAGING
] + [
    (
        PAYER_IDS[_PAYER_BY_PREFIX["OAK"]],
        "97110",
        "prior_authorization",
        "POL-OK-PT-021",
    ),
    (PAYER_IDS[_PAYER_BY_PREFIX["OAK"]], "99203", "referral", "POL-OK-SPEC-012"),
    (PAYER_IDS[_PAYER_BY_PREFIX["OAK"]], "99204", "referral", "POL-OK-SPEC-012"),
]

_AUTH_RULE = _table(
    "ref_claim_auth_rule",
    "SYNTHETIC claims generator reference: which payer needs a prior authorization or "
    "a referral for which code. A missing one is planted as CARC 197. Grain: payer "
    "and code. Joins: ref_claim_payer_profile on payer_id, ref_cpt_hcpcs on "
    "cpt_code, ref_payer_policy on source. " + _SEEDED + " " + _SENSITIVITY,
    (
        ("payer_id", "STRING", "Key part 1; ref_claim_payer_profile.payer_id."),
        ("cpt_code", "STRING", "Key part 2. CPT or HCPCS code; ref_cpt_hcpcs.code."),
        ("requirement", "STRING", "prior_authorization or referral."),
        (
            "source",
            "STRING",
            "The synthetic policy_id the rule follows, or denials_demo for the Denial Trends feed rule.",
        ),
    ),
    ("payer_id", "cpt_code"),
    AUTH_RULE_ROWS,
)

# =============================================================================
# ref_claim_denial_rule: how each CARC is planted coherently
# =============================================================================
# needs: what a claim must have to carry the CARC (any, auth_or_referral_line,
# region = a diagnosis with a non-billable parent, modifier_line, two_lines).
# fallback_carc replaces the CARC on a claim that can't carry it; a fallback
# always needs only `any`. evidence is a comma list: the first token applies
# when its condition holds, else the next (197: auth, else referral; 151:
# units over max on a unit line, else a frequency repeat).
# Remark codes follow the mapping shared with the denials space: 197
# M62 (a missing authorization, not N54's "inconsistent with the
# authorization"), 4 N822, 27 N30. 151 keeps N362, because the claims
# generator plants units over the maximum and N640 is the frequency case.
NEEDS = frozenset(
    {"any", "auth_or_referral_line", "region", "modifier_line", "two_lines"}
)

DENIAL_RULE_ROWS: list[tuple] = [
    (
        "197",
        "CO",
        "M62",
        "claim",
        "prior_auth_missing,referral_missing",
        "auth_or_referral_line",
        "16",
    ),
    ("11", "CO", "M76", "line", "dx_does_not_support_procedure", "any", None),
    ("146", "CO", "M81", "line", "nonbillable_parent_code", "region", "11"),
    ("4", "CO", "N822", "line", "modifier_missing", "modifier_line", "16"),
    ("16", "CO", "N290", "claim", "rendering_provider_id_missing", "any", None),
    ("18", "CO", "M86", "claim", "already_adjudicated", "any", None),
    ("29", "CO", None, "claim", "filed_after_limit", "any", None),
    ("31", "CO", "N382", "claim", "member_not_found", "any", None),
    ("27", "CO", "N30", "claim", "coverage_terminated", "any", None),
    ("22", "OA", "MA04", "claim", "other_payer_primary", "any", None),
    ("50", "CO", None, "claim", "not_medically_necessary", "any", None),
    ("55", "CO", None, "line", "experimental_or_investigational", "any", None),
    ("96", "CO", "N130", "line", "non_covered_service", "any", None),
    ("204", "CO", "N130", "line", "not_covered_under_plan", "any", None),
    ("119", "CO", "N130", "line", "benefit_maximum_reached", "any", None),
    (
        "151",
        "CO",
        "N362",
        "line",
        "units_exceed_maximum,frequency_limit_exceeded",
        "any",
        None,
    ),
    ("252", "CO", "M127", "claim", "documentation_requested", "any", None),
    ("97", "CO", "N20", "line", "bundled_with_other_line", "two_lines", "16"),
]

_DENIAL_RULE = _table(
    "ref_claim_denial_rule",
    "SYNTHETIC claims generator reference: for each CARC the generator assigns, its "
    "group code, remark code and the evidence planted in the claim so the denial is "
    "visible in the claim itself. Grain: CARC. Joins: ref_carc on carc_code, ref_rarc "
    "on rarc_code. Patient-responsibility CARCs are never assigned. "
    + _SEEDED
    + " "
    + _SENSITIVITY,
    (
        (
            "carc_code",
            "STRING",
            "Key. CARC number without leading zeros; ref_carc.code.",
        ),
        ("group_code", "STRING", "Claim adjustment group code: CO or OA."),
        (
            "rarc_code",
            "STRING",
            "Remark code sent with the CARC, or NULL; ref_rarc.code.",
        ),
        (
            "scope",
            "STRING",
            "claim when the whole claim is denied, line when one line is.",
        ),
        (
            "evidence",
            "STRING",
            "Comma-separated evidence tokens planted in the claim; the first applies when its condition holds, else the next.",
        ),
        (
            "needs",
            "STRING",
            "What a claim must have to carry this CARC: any, auth_or_referral_line, region, modifier_line or two_lines.",
        ),
        (
            "fallback_carc",
            "STRING",
            "CARC used instead when the claim cannot carry this one, or NULL when it always can.",
        ),
    ),
    ("carc_code",),
    DENIAL_RULE_ROWS,
)

# =============================================================================
# ref_rarc: remark codes (plus the 4 rows the denials space adds)
# =============================================================================
# Paraphrases, not the X12 text; re-verify against the current X12 list before
# quoting. One list for both spaces (two lists for one table would
# delete each other's rows on every deploy).
RARC_ROWS: list[tuple] = [
    (
        "N54",
        "Claim details don't match the services that were pre-certified or authorized.",
        "RARC",
    ),
    ("M81", "The diagnosis must be coded to the highest level of specificity.", "RARC"),
    (
        "N362",
        "The days or units of service billed exceed the accepted maximum.",
        "RARC",
    ),
    (
        "M86",
        "Already paid for the same or a similar procedure within the set time frame.",
        "RARC",
    ),
    (
        "N290",
        "The rendering provider's primary identifier is missing, incomplete or invalid.",
        "RARC",
    ),
    ("N382", "The patient identifier is missing, incomplete or invalid.", "RARC"),
    ("M127", "The patient medical record for this service is missing.", "RARC"),
    (
        "N130",
        "See the plan's benefit documents or guidelines for this service's restrictions.",
        "RARC",
    ),
    ("N20", "Not payable with another service billed on the same date.", "RARC"),
    (
        "MA04",
        "Secondary payment needs the primary payer's identity or payment information.",
        "RARC",
    ),
    ("M76", "The diagnosis or condition is missing, incomplete or invalid.", "RARC"),
    ("M51", "The procedure code is missing, incomplete or invalid.", "RARC"),
    ("N657", "Bill these services with the appropriate code.", "RARC"),
    (
        "M62",
        "The treatment authorization code is missing, incomplete or invalid.",
        "RARC",
    ),
    ("N30", "The patient is not eligible for this service.", "RARC"),
    ("N822", "A procedure modifier is missing.", "RARC"),
    (
        "N640",
        "Exceeds the number or frequency of services allowed in the time period.",
        "RARC",
    ),
]

WS2_RARC_CODES = ("M62", "N30", "N822", "N640")

_RARC = _table(
    "ref_rarc",
    "SYNTHETIC demo reference: X12 remittance advice remark codes (RARC) used by the "
    "claims generator and the denials RCA space. Grain: remark code. Code numbers "
    "are real; descriptions are paraphrases, not the X12 text, and X12 revises the "
    "list several times a year, so re-verify before quoting. " + _SEEDED,
    (
        ("code", "STRING", "Key. RARC code."),
        (
            "description",
            "STRING",
            "Paraphrase of the remark, not the X12 published text.",
        ),
        ("code_system", "STRING", "Terminology system identifier: RARC."),
    ),
    ("code",),
    RARC_ROWS,
)

# =============================================================================
# ref_place_of_service (plus 20 for urgent care)
# =============================================================================
# Code numbers from the CMS place-of-service code set (public domain);
# descriptions paraphrased.
POS_ROWS: list[tuple] = [
    ("02", "Telehealth provided somewhere other than the patient's home", "telehealth"),
    ("10", "Telehealth provided in the patient's home", "telehealth"),
    ("11", "Office", "office"),
    ("12", "Home", "home"),
    ("20", "Urgent care facility", "urgent_care"),
    ("22", "On-campus outpatient hospital", "outpatient_hospital"),
    ("23", "Hospital emergency room", "emergency"),
    ("24", "Ambulatory surgical center", "ambulatory_surgery"),
    ("41", "Land ambulance", "ambulance"),
    ("81", "Independent laboratory", "laboratory"),
]

_POS = _table(
    "ref_place_of_service",
    "SYNTHETIC demo reference: CMS place-of-service codes used on generated "
    "professional claims. Grain: POS code. Code numbers are the public CMS set; "
    "descriptions are paraphrases. " + _SEEDED,
    (
        ("pos_code", "STRING", "Key. Two-digit place-of-service code."),
        ("description", "STRING", "Paraphrased description."),
        ("setting", "STRING", "Coarse care setting, lower-case snake case."),
    ),
    ("pos_code",),
    POS_ROWS,
)

# =============================================================================
# ref_claim_modifier
# =============================================================================
MODIFIER_ROWS: list[tuple] = [
    (
        "25",
        "A significant, separately identifiable evaluation and management service "
        "by the same provider on the same day as a procedure.",
        "cpt",
        "Generated on the E/M line of an orthopedic injection visit (99213-25 with "
        "20610); a claim missing it can carry CARC 4.",
    ),
    (
        "59",
        "A procedure distinct from the other services billed on the same day.",
        "cpt",
        "Lookup only; the generator does not apply it.",
    ),
    (
        "95",
        "A synchronous telemedicine service over real-time audio and video.",
        "cpt",
        "Generated on telehealth visits (POS 10).",
    ),
    (
        "26",
        "The professional component of a service (the interpretation).",
        "cpt",
        "Lookup only; the generator does not apply it.",
    ),
    (
        "TC",
        "The technical component of a service (the equipment and staff).",
        "hcpcs",
        "Lookup only; the generator does not apply it.",
    ),
    (
        "GP",
        "A service delivered under an outpatient physical therapy plan of care.",
        "hcpcs",
        "Generated on every physical therapy line (97110); a claim missing it can "
        "carry CARC 4.",
    ),
    (
        "RT",
        "Right side of the body.",
        "hcpcs",
        "Generated on knee MRI and knee injection lines with a right-sided diagnosis.",
    ),
    (
        "LT",
        "Left side of the body.",
        "hcpcs",
        "Generated on knee MRI and knee injection lines with a left-sided diagnosis.",
    ),
]

_MODIFIER = _table(
    "ref_claim_modifier",
    "SYNTHETIC claims generator reference: the procedure modifiers generated claims "
    "can carry, and when the generator applies each. Grain: modifier. Descriptions "
    "are paraphrases, not AMA CPT text. " + _SEEDED + " " + _SENSITIVITY,
    (
        ("modifier", "STRING", "Key. Two-character modifier."),
        ("description", "STRING", "Paraphrased meaning, not the AMA CPT descriptor."),
        (
            "modifier_type",
            "STRING",
            "cpt for a CPT modifier, hcpcs for a HCPCS Level II modifier.",
        ),
        ("use_rule", "STRING", "When the generator applies the modifier."),
    ),
    ("modifier",),
    MODIFIER_ROWS,
)

# =============================================================================
# ref_claim_billing_rule: unit labels and caps, NO price
# =============================================================================
# One row per ref_cpt_hcpcs code (seed_reference_data.CPT_HCPCS_ROWS; a test
# pins the set). Prices are ref_charge_master's. max_units is the most a
# paid line bills; CARC 151 plants max_units + 1 to 3.
BILLING_RULE_ROWS: list[tuple] = [
    ("99213", "per visit", 1),
    ("99214", "per visit", 1),
    ("99203", "per visit", 1),
    ("99204", "per visit", 1),
    ("99283", "per visit", 1),
    ("99285", "per visit", 1),
    ("93000", "per study", 1),
    ("71046", "per study", 1),
    ("70551", "per study", 1),
    ("72148", "per study", 1),
    ("73721", "per study", 1),
    ("80053", "per test", 1),
    ("85025", "per test", 1),
    ("80061", "per test", 1),
    ("83036", "per test", 1),
    ("45378", "per procedure", 1),
    ("20610", "per procedure", 1),
    ("36415", "per draw", 1),
    ("90471", "per administration", 1),
    ("97110", "per 15 minutes", 4),
    ("J1885", "per 15 mg", 8),
    ("J3420", "per 1,000 mcg", 1),
    ("G0439", "per visit", 1),
    ("G0008", "per administration", 1),
    ("A0428", "per transport", 1),
]

_BILLING_RULE = _table(
    "ref_claim_billing_rule",
    "SYNTHETIC claims generator reference: the billing unit and the most units a paid "
    "line may bill, per code. It holds no price: ref_charge_master is the only "
    "billed-price table. Grain: code. Joins: ref_cpt_hcpcs on cpt_code, "
    "ref_charge_master on code. " + _SEEDED + " " + _SENSITIVITY,
    (
        ("cpt_code", "STRING", "Key. CPT or HCPCS code; ref_cpt_hcpcs.code."),
        ("unit_label", "STRING", "What one unit of the code is."),
        (
            "max_units",
            "INT",
            "Most units a paid line bills; more is a CARC 151 denial.",
        ),
    ),
    ("cpt_code",),
    BILLING_RULE_ROWS,
)

# =============================================================================
# The seam: every table this module owns, in seed order
# =============================================================================
SEED_TABLES: list[dict] = [
    _PAYER_PROFILE,
    _PLAN,
    _SPECIALTY,
    _TEMPLATE,
    _TEMPLATE_LINE,
    _DX_SUPPORT_TABLE,
    _AUTH_RULE,
    _DENIAL_RULE,
    _RARC,
    _POS,
    _MODIFIER,
    _BILLING_RULE,
]

SEED_TABLES_BY_NAME: dict[str, dict] = {t["name"]: t for t in SEED_TABLES}
