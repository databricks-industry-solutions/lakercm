"""LakeRCM denials RCA reference content: pure data.

WHY THIS EXISTS:
    The denials RCA Genie space explains why claims were
    denied, who owns the fix and what to do next. Its feed, views and table
    functions read four small reference tables: the RCA taxonomy per CARC, the
    service line per procedure code, each payer's appeal and adjudication
    timing, and the residual (unplanted) denial mix per payer. This module is
    the single content source for those 4 tables.

HOW IT IS SEEDED:
    The module exports SEED_TABLES in the seam shape seed_reference_data.py
    consumes: one dict per table with `name`, `ddl`, `columns`
    ((name, type) pairs in DDL order), `key_columns`, `owns_table` and `rows`
    (Python values in column order; None is SQL NULL and never appears in a
    key). The seed checks every row before any SQL is sent and runs one
    change-only MERGE per table. This module never imports the seed (the seed
    imports it), and it is registered last in SEED_CONTENT_MODULES.

ONE MAPPING WITH THE CLAIMS CONTENT:
    ref_carc_rca's (default_group_code, default_rarc_code) per CARC is the
    unified mapping. The claims content's ref_claim_denial_rule
    (claims_reference_content.py) agrees with it on every shared CARC except
    three named fields: 151's RARC (the claims content plants units over the
    maximum, N362; here the frequency case is N640) and the group code of 119 and
    204, which this module resolves to the patient (PR, bill_patient) while
    the claims content plants only CO or OA. CARC 50 carries no RARC in both. In this module's content, 119 and
    204 are PR-119 and PR-204 or the bare CARC.

WHAT IS DELIBERATELY NOT HERE:
    * Prices. ref_charge_master (ehr content) is the only billed price.
    * Payer names or ids as literals. Names come from payer_policy_content's
      FICTIONAL_PAYERS and ids from claims_reference_content's PAYER_IDS;
      per-payer values are keyed by member prefix.
    * Apostrophes and backslashes in any value, so every SELECT a
      reader prints from these rows needs no escape.

SYNTHETIC: every payer, window, lag, rate, owner and tip below is invented for
this demo, except one payer's appeal window and decision lag, which restate its
fictional appeals policy POL-SV-DEN-031. CARC, RARC and CPT/HCPCS code NUMBERS are
real; nothing here is X12, CMS or AMA text, and code lists are revised often,
so re-verify before quoting any of them to a customer.
"""

from __future__ import annotations

from claims_reference_content import PAYER_IDS, member_prefix
from payer_policy_content import FICTIONAL_PAYERS

# =============================================================================
# Helpers
# =============================================================================

# The column types this module uses: a subset of what the seed renders.
SEED_TYPES = frozenset({"STRING", "INT", "BOOLEAN", "DOUBLE"})

# Characters a DDL COMMENT can't hold here: a quote ends the literal, a
# backslash is an escape in Databricks SQL, and braces collide with the
# {catalog}/{schema} placeholders the seed fills in with str.format.
_COMMENT_FORBIDDEN = ("'", "\\", "{", "}")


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
    "change-only MERGE from scripts/denials_reference_content.py."
)
_SENSITIVITY = "Synthetic demo content, no PHI and no real payer data."

# =============================================================================
# ref_carc_rca: the RCA taxonomy, one row per ref_carc code
# =============================================================================
_SCHED_AUTH = "Patient access (scheduling and authorization)"
_REGISTRATION = "Patient access (registration)"
_CODING = "Coding"
_CLINICAL = "Clinical documentation"
_CHARGE_ENTRY = "Billing (charge entry)"
_FOLLOW_UP = "Billing (claims follow-up)"
_PFS = "Patient financial services"
_CONTRACTING = "Contracting"

_AUTH = "approved authorization"
_NOTES = "signed clinical notes"
_ACK = "clearinghouse acceptance report"
_CORRECTED = "corrected claim data"
_COVERAGE = "active coverage"
_NONE = "none"

# carc, group, RARC, root cause group, cycle stage, controllability, is_denial,
# appealable, correctable, evidence needed, owner, default action, tip.
# The per-CARC RCA table, with CARC 50's RARC NULL.
CARC_RCA_ROWS: list[tuple] = [
    ("197", "CO", "M62", "authorization", "front_end", "controllable", True, True, False, _AUTH, _SCHED_AUTH, "appeal_with_authorization",
     "Confirm an approved authorization is on file before scheduling a service that needs one."),
    ("27", "CO", "N30", "eligibility", "front_end", "controllable", True, False, True, _COVERAGE, _REGISTRATION, "verify_eligibility_and_rebill",
     "Verify active coverage at scheduling and again on the day of service."),
    ("31", "CO", "N382", "registration", "front_end", "controllable", True, False, True, _CORRECTED, _REGISTRATION, "submit_corrected_claim",
     "Copy the member ID from the insurance card and match it to the eligibility response."),
    ("22", "OA", "MA04", "coordination_of_benefits", "front_end", "controllable", True, False, True, _COVERAGE, _REGISTRATION, "verify_eligibility_and_rebill",
     "Ask about other coverage at every visit and bill the primary payer first."),
    ("4", "CO", "N822", "coding_modifier", "mid_cycle", "controllable", True, False, True, _CORRECTED, _CODING, "submit_corrected_claim",
     "Check that every procedure that needs a modifier carries it before the claim is released."),
    ("11", "CO", "M76", "coding_diagnosis", "mid_cycle", "controllable", True, True, True, _CORRECTED, _CODING, "submit_corrected_claim",
     "Code a diagnosis that supports each billed procedure and check the pairing before release."),
    ("146", "CO", "M81", "coding_diagnosis", "mid_cycle", "controllable", True, False, True, _CORRECTED, _CODING, "submit_corrected_claim",
     "Code every diagnosis to its billable level of specificity, never to a parent code."),
    ("16", "CO", "N290", "claim_data_quality", "mid_cycle", "controllable", True, False, True, _CORRECTED, _CHARGE_ENTRY, "submit_corrected_claim",
     "Run claim edits for missing provider and claim fields before submission."),
    ("97", "CO", "N20", "bundling", "mid_cycle", "partially_controllable", True, True, True, _CORRECTED, _CODING, "submit_corrected_claim",
     "Check bundling edits before release and bill a separate service only with a supporting modifier."),
    ("252", "CO", "M127", "documentation", "mid_cycle", "controllable", True, True, False, _NOTES, _CLINICAL, "appeal_with_clinical_notes",
     "Send the requested medical records with the claim or within the payer request window."),
    ("50", "CO", None, "medical_necessity", "mid_cycle", "partially_controllable", True, True, False, _NOTES, _CLINICAL, "appeal_with_clinical_notes",
     "Document medical necessity against the payer policy criteria before the service."),
    ("55", "CO", None, "medical_necessity", "payer", "uncontrollable", True, True, False, _NOTES, _CLINICAL, "appeal_with_clinical_notes",
     "Check payer coverage policy for investigational services and get a signed waiver first."),
    ("151", "CO", "N640", "frequency_limit", "mid_cycle", "partially_controllable", True, True, False, _NOTES, _CLINICAL, "appeal_with_clinical_notes",
     "Track visit and unit counts against the payer frequency limits before scheduling."),
    ("119", "PR", "N130", "benefit_maximum", "payer", "uncontrollable", True, False, False, _NONE, _PFS, "bill_patient",
     "Check remaining benefits at scheduling and tell the patient their share before the service."),
    ("96", "CO", "N130", "non_covered", "payer", "uncontrollable", True, False, False, _NONE, _CONTRACTING, "write_off",
     "Check plan coverage before the service and get a signed waiver when it is not covered."),
    ("204", "PR", "N130", "non_covered", "payer", "uncontrollable", True, False, False, _NONE, _PFS, "bill_patient",
     "Check plan benefits before the service and tell the patient when it is not covered."),
    ("18", "CO", "M86", "duplicate", "back_end", "controllable", True, False, False, _NONE, _FOLLOW_UP, "void_duplicate",
     "Check claim status before resubmitting so the same claim is never sent twice."),
    ("29", "CO", None, "timely_filing", "back_end", "controllable", True, True, False, _ACK, _FOLLOW_UP, "appeal_with_timely_filing_proof",
     "Submit claims well inside each payer filing limit and keep the clearinghouse acceptance report."),
    ("45", "CO", None, "contractual", None, None, False, False, False, _NONE, _CONTRACTING, "none",
     "No action is needed, as the adjustment is the agreed gap between charge and allowed amount."),
    ("1", "PR", None, "patient_responsibility", None, None, False, False, False, _NONE, _PFS, "none",
     "No action is needed beyond collecting the deductible from the patient."),
    ("2", "PR", None, "patient_responsibility", None, None, False, False, False, _NONE, _PFS, "none",
     "No action is needed beyond collecting the coinsurance from the patient."),
    ("3", "PR", None, "patient_responsibility", None, None, False, False, False, _NONE, _PFS, "none",
     "No action is needed beyond collecting the copay from the patient."),
]  # fmt: skip

_CARC_RCA = _table(
    "ref_carc_rca",
    "SYNTHETIC denials RCA reference: the root-cause taxonomy for each CARC, with "
    "the group and remark code the denials feed uses, the revenue-cycle stage, who "
    "owns the fix, whether an appeal or a corrected claim can recover it, the "
    "evidence that needs and the default next action. Grain: CARC. Joins: ref_carc "
    "on carc_code = code, ref_rarc on default_rarc_code = code. Filter is_denial "
    "for denial analysis: 45 and 1, 2, 3 are adjustments, not denials. "
    + _SEEDED
    + " "
    + _SENSITIVITY,
    (
        (
            "carc_code",
            "STRING",
            "Key. CARC number without leading zeros; ref_carc.code.",
        ),
        (
            "default_group_code",
            "STRING",
            "Claim adjustment group code the feed uses with this CARC: CO, PR, OA or PI.",
        ),
        (
            "default_rarc_code",
            "STRING",
            "Remark code the feed sends with this CARC, or NULL; ref_rarc.code.",
        ),
        (
            "root_cause_group",
            "STRING",
            "RCA root cause: authorization, eligibility, registration, "
            "coordination_of_benefits, coding_modifier, coding_diagnosis, "
            "claim_data_quality, bundling, documentation, medical_necessity, "
            "frequency_limit, benefit_maximum, non_covered, duplicate, "
            "timely_filing, contractual or patient_responsibility.",
        ),
        (
            "cycle_stage",
            "STRING",
            "Revenue-cycle stage where the cause starts: front_end, mid_cycle, "
            "back_end or payer. NULL when not a denial.",
        ),
        (
            "controllability",
            "STRING",
            "Whether the provider can prevent it: controllable, "
            "partially_controllable or uncontrollable. NULL when not a denial.",
        ),
        (
            "is_denial",
            "BOOLEAN",
            "FALSE for 45 (contractual) and 1, 2, 3 (patient responsibility), TRUE otherwise.",
        ),
        (
            "appealable",
            "BOOLEAN",
            "TRUE when an appeal with the evidence_needed can reverse the denial.",
        ),
        (
            "correctable",
            "BOOLEAN",
            "TRUE when a corrected claim (frequency code 7) or a rebill fixes it.",
        ),
        (
            "evidence_needed",
            "STRING",
            "Evidence a recovery needs: approved authorization, signed clinical "
            "notes, clearinghouse acceptance report, corrected claim data, active "
            "coverage or none.",
        ),
        (
            "owner_function",
            "STRING",
            "Team that owns the fix, for example Coding or Patient access (registration).",
        ),
        (
            "default_action",
            "STRING",
            "Default next step: appeal_with_authorization, "
            "appeal_with_clinical_notes, appeal_with_timely_filing_proof, "
            "submit_corrected_claim, verify_eligibility_and_rebill, bill_patient, "
            "write_off, void_duplicate or none.",
        ),
        (
            "prevention_tip",
            "STRING",
            "One sentence on how to prevent this denial upstream.",
        ),
    ),
    ("carc_code",),
    CARC_RCA_ROWS,
)

# =============================================================================
# ref_cpt_service_line: one row per ref_cpt_hcpcs code
# =============================================================================
# department is the EHR encounter service_line vocabulary;
# service_line is a finer split of it.
_SERVICE_LINES: tuple[tuple[str, str, tuple[tuple[str, str], ...]], ...] = (
    ("Advanced Imaging", "Imaging", (
        ("70551", "brain MRI"),
        ("72148", "lumbar spine MRI"),
        ("73721", "lower extremity joint MRI"),
    )),
    ("Standard Imaging", "Imaging", (("71046", "chest X-ray, two views"),)),
    ("Primary Care", "Primary Care", (
        ("99203", "new patient office visit, low complexity"),
        ("99204", "new patient office visit, moderate complexity"),
        ("99213", "established patient office visit, low complexity"),
        ("99214", "established patient office visit, moderate complexity"),
        ("J1885", "ketorolac injection"),
        ("J3420", "vitamin B-12 injection"),
    )),
    ("Preventive", "Primary Care", (
        ("G0439", "annual wellness visit"),
        ("G0008", "flu vaccine administration"),
        ("90471", "immunization administration"),
    )),
    ("Laboratory", "Laboratory", (
        ("36415", "venous blood draw"),
        ("80053", "comprehensive metabolic panel"),
        ("80061", "lipid panel"),
        ("83036", "hemoglobin A1c"),
        ("85025", "complete blood count"),
    )),
    ("Cardiology", "Cardiology", (("93000", "electrocardiogram"),)),
    ("Rehabilitation", "Physical Therapy", (("97110", "therapeutic exercise"),)),
    ("Orthopedics", "Orthopedics", (("20610", "major joint injection"),)),
    ("Gastroenterology", "Gastroenterology", (("45378", "diagnostic colonoscopy"),)),
    ("Emergency", "Emergency", (
        ("99283", "emergency visit, moderate complexity"),
        ("99285", "emergency visit, high complexity"),
    )),
    ("Transport", "Ambulance", (("A0428", "non-emergency basic life support ambulance"),)),
)  # fmt: skip

SERVICE_LINE_ROWS: list[tuple] = [
    (code, service_line, department, f"{code} {label}")
    for service_line, department, codes in _SERVICE_LINES
    for code, label in codes
]

_SERVICE_LINE = _table(
    "ref_cpt_service_line",
    "SYNTHETIC denials RCA reference: the service line and department of each "
    "seeded CPT or HCPCS code, the default for claims that carry no feed "
    "template. Grain: procedure code. Joins: ref_cpt_hcpcs on cpt_code = code. "
    + _SEEDED
    + " "
    + _SENSITIVITY,
    (
        ("cpt_code", "STRING", "Key. CPT or HCPCS code; ref_cpt_hcpcs.code."),
        (
            "service_line",
            "STRING",
            "Service line, finer than department: Advanced Imaging, Standard "
            "Imaging, Primary Care, Preventive, Laboratory, Cardiology, "
            "Rehabilitation, Orthopedics, Gastroenterology, Emergency or Transport.",
        ),
        (
            "department",
            "STRING",
            "Department, the EHR encounter vocabulary: Primary Care, Emergency, "
            "Imaging, Laboratory, Cardiology, Gastroenterology, Orthopedics, "
            "Physical Therapy or Ambulance.",
        ),
        (
            "procedure_label",
            "STRING",
            "Short label, the code then a plain name, for example 72148 lumbar spine MRI. "
            "Not the AMA descriptor.",
        ),
    ),
    ("cpt_code",),
    SERVICE_LINE_ROWS,
)

# =============================================================================
# ref_payer_claim_terms: one row per fictional payer
# =============================================================================
INVENTED_BASIS = "Invented for this demo; no payer policy states it."
# The one row restating a policy: Solvara appeals within 180 calendar days of
# the remittance advice, decided within 60 for post-service.
_SOLVARA_POLICY = "POL-SV-DEN-031"

# member prefix -> appeal window, corrected-claim window, adjudication lag
# min/max, appeal decision lag min/max (days), and the policy the row restates.
_TERMS: dict[str, tuple[int, int, int, int, int, int, str | None]] = {
    "VER": (180, 90, 12, 30, 20, 60, None),
    "SOL": (180, 90, 10, 25, 20, 60, _SOLVARA_POLICY),
    "KES": (120, 90, 14, 35, 25, 60, None),
    "OAK": (90, 60, 10, 28, 20, 45, None),
    "SIL": (180, 120, 15, 40, 30, 60, None),
}


def _basis(appeal: int, decision_max: int, policy: str | None) -> str:
    if policy is None:
        return INVENTED_BASIS
    return (
        f"{policy}: appeal within {appeal} calendar days of the remittance advice "
        f"date; post-service appeals decided within {decision_max} calendar days."
    )


PAYER_CLAIM_TERMS_ROWS: list[tuple] = [
    (
        PAYER_IDS[payer],
        payer,
        *_TERMS[member_prefix(payer)][:6],
        _basis(
            _TERMS[member_prefix(payer)][0],
            _TERMS[member_prefix(payer)][5],
            _TERMS[member_prefix(payer)][6],
        ),
    )
    for payer in FICTIONAL_PAYERS
]

_PAYER_CLAIM_TERMS = _table(
    "ref_payer_claim_terms",
    "SYNTHETIC denials RCA reference: per fictional payer, the appeal and "
    "corrected-claim windows and the adjudication and appeal-decision lags the "
    "denials feed draws from. Grain: payer. Joins: ref_claim_payer_profile and "
    "ref_denial_base_rates on payer_id. " + _SEEDED + " " + _SENSITIVITY,
    (
        ("payer_id", "STRING", "Key. payer- plus the payer name slug."),
        ("payer", "STRING", "Fictional payer display name, one of FICTIONAL_PAYERS."),
        (
            "appeal_window_days",
            "INT",
            "Days after the remittance date within which an appeal must be filed.",
        ),
        (
            "corrected_claim_window_days",
            "INT",
            "Days after the remittance date within which a corrected claim is accepted.",
        ),
        (
            "adjudication_lag_min_days",
            "INT",
            "Fewest days from claim submission to the remittance.",
        ),
        (
            "adjudication_lag_max_days",
            "INT",
            "Most days from claim submission to the remittance.",
        ),
        (
            "appeal_decision_min_days",
            "INT",
            "Fewest days from an appeal to its decision.",
        ),
        (
            "appeal_decision_max_days",
            "INT",
            "Most days from an appeal to its decision.",
        ),
        (
            "basis",
            "STRING",
            "Where the values come from: the fictional payer policy they restate, "
            "or invented.",
        ),
    ),
    ("payer_id",),
    PAYER_CLAIM_TERMS_ROWS,
)

# =============================================================================
# ref_denial_base_rates: the residual denial mix, payer x CARC
# =============================================================================
# member prefix -> (residual denial rate per adjudicated line, the
# 7-slot noise_carcs list). Each slot holds residual / 7, so a
# CARC listed twice carries twice the rate. The lists are the arrays without
# 29 (timely filing comes from the lags) or 197 (from the prior-auth rules).
_RESIDUAL: dict[str, tuple[float, tuple[str, ...]]] = {
    "VER": (0.026, ("96", "151", "16", "252", "50", "204", "11")),
    "SOL": (0.040, ("16", "16", "11", "18", "252", "96", "146")),
    "KES": (0.030, ("252", "252", "151", "50", "96", "16", "204")),
    "OAK": (0.028, ("16", "96", "252", "11", "18", "50", "97")),
    "SIL": (0.022, ("96", "4", "16", "252", "50", "204", "11")),
}
_SLOTS = 7

DENIAL_BASE_RATE_ROWS: list[tuple] = [
    (
        PAYER_IDS[payer],
        payer,
        carc,
        _RESIDUAL[member_prefix(payer)][0]
        * _RESIDUAL[member_prefix(payer)][1].count(carc)
        / _SLOTS,
    )
    for payer in FICTIONAL_PAYERS
    for carc in dict.fromkeys(_RESIDUAL[member_prefix(payer)][1])
]

_DENIAL_BASE_RATES = _table(
    "ref_denial_base_rates",
    "SYNTHETIC denials RCA reference: the residual denial mix, the probability "
    "per adjudicated line that a payer denies with a CARC outside the planted "
    "rules. Each payer sums to its residual rate. Grain: payer and CARC. Joins: "
    "ref_payer_claim_terms on payer_id, ref_carc_rca on carc_code. "
    + _SEEDED
    + " "
    + _SENSITIVITY,
    (
        ("payer_id", "STRING", "Key part. payer- plus the payer name slug."),
        ("payer", "STRING", "Fictional payer display name, one of FICTIONAL_PAYERS."),
        (
            "carc_code",
            "STRING",
            "Key part. CARC number; ref_carc_rca.carc_code, always a denial.",
        ),
        (
            "base_rate",
            "DOUBLE",
            "Probability per adjudicated line of a residual denial with this CARC; "
            "a fraction, not a percent.",
        ),
    ),
    ("payer_id", "carc_code"),
    DENIAL_BASE_RATE_ROWS,
)

SEED_TABLES: list[dict] = [
    _CARC_RCA,
    _SERVICE_LINE,
    _PAYER_CLAIM_TERMS,
    _DENIAL_BASE_RATES,
]

SEED_TABLES_BY_NAME: dict[str, dict] = {t["name"]: t for t in SEED_TABLES}
