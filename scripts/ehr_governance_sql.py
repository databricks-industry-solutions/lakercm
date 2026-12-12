"""The EHR reader objects: gold_ehr_*_secure views and ehr_claim_identity_secure.

Includes
gold_ehr_encounter_context_secure. Pure: SQL text and the
statement list. create_governance_layer.py, the one governance owner, imports
this module and runs reader_ddl() after the mask UDFs exist, once every
GOLD_EHR_TABLES table does (the pipelines bundle's layer:ehr_bootstrap step
makes sure they do on a cold environment).

Why a separate module: agent_app/tests/_ddl_names.py reads the view DDL
in create_governance_layer.py (PY_DDL_SOURCES), and every name it finds there
joins the leak scorer's banned set. The EHR names stay out of that set until
the first slice that gives the review agent a read path to them;
that slice adds this file to PY_DDL_SOURCES and regenerates the literal.

What readers see (account users; raw values only for the PHI-reader group,
through the existing mask UDFs):
* names, street address, city and ZIP5: mask_free_text; MRN and member ID:
  mask_patient_id; the claim number: mask_identifier, as claim_ref;
* no birth date, death date or birth year: age_band instead,
  computed at query time from the raw date;
* dates at day precision only: no TIMESTAMP column. start_ts and end_ts are
  dropped (service_date and los_days carry them), performed_ts becomes
  performed_date and effective_ts becomes effective_date (America/New_York);
* member_key, last_updated and source_batch_id are in no view;
* every view COMMENT says the data is synthetic data with pseudonymization.

Each GRANT SELECT follows its CREATE (the GRANT_SELECT_VIEW_TMPL pattern). No
base gold_ehr_* table, silver or bronze table, ground-truth table or volume is
ever granted (scripts/tests/test_w30_reader_grants.py).
"""

from __future__ import annotations

# The pipeline's gold tables (pipelines/ehr/gold/*.sql), one secure view each.
GOLD_EHR_TABLES: tuple[str, ...] = (
    "gold_ehr_patients",
    "gold_ehr_encounters",
    "gold_ehr_coverage",
    "gold_ehr_conditions",
    "gold_ehr_procedures",
    "gold_ehr_medications",
    "gold_ehr_observations",
    "gold_ehr_providers",
    "gold_ehr_organizations",
    "gold_ehr_payers",
    "gold_ehr_plans",
    # Derived from the gold tables above.
    "gold_ehr_encounter_context",
)
CLAIM_IDENTITY_VIEW = "ehr_claim_identity_secure"

# The same text as create_governance_layer.GRANT_SELECT_VIEW_TMPL (a test
# keeps them equal; importing it here would make the two modules circular).
GRANT_SELECT_VIEW_TMPL = (
    "GRANT SELECT ON VIEW {catalog}.{schema}.{view} TO `account users`"
)

_SENSITIVITY = (
    "Synthetic data with pseudonymization: masked columns return raw values only "
    "to the PHI-reader group; dates are at day precision"
)
_SERVICE_LINE = (
    "Service line in the department vocabulary: equals ref_cpt_service_line.department "
    "(not the finer ref_cpt_service_line.service_line)."
)

# Exact age in whole years at query time, from the raw birth date (which no
# view exposes). month/day arithmetic, not months_between, so a birthday is
# counted on the day.
_AGE_YEARS = (
    "year(current_date()) - year(birth_date) - CASE WHEN month(current_date()) "
    "< month(birth_date) OR (month(current_date()) = month(birth_date) AND "
    "day(current_date()) < day(birth_date)) THEN 1 ELSE 0 END"
)
# The same ladder as gold_ehr_encounter_context.sql's age_band (age on the
# service date there); a test keeps the two equal. A NULL birth date stays NULL.
_AGE_BAND = (
    "CASE WHEN age_years >= 80 THEN '80+' WHEN age_years >= 65 THEN '65-79' "
    "WHEN age_years >= 50 THEN '50-64' WHEN age_years >= 35 THEN '35-49' "
    "WHEN age_years >= 18 THEN '18-34' WHEN age_years >= 0 THEN '0-17' END"
)


def _ny_date(ts: str) -> str:
    return f"to_date(from_utc_timestamp({ts}, 'America/New_York'))"


def _mask(fn: str, col: str) -> str:
    return f"{{q}}.{fn}({col})"


def _plain(*names: str) -> list[tuple[str, str | None, str | None]]:
    return [(n, None, None) for n in names]


# Each view: (name, source table, view comment, [(column, expression or None
# for a pass-through, column comment or None)], FROM override or None). The
# expressions use {q} for catalog.schema.
SECURE_VIEWS: list[tuple[str, str, str, list, str | None]] = [
    (
        "gold_ehr_patients_secure",
        "gold_ehr_patients",
        "Synthetic EHR patients for readers: one row per patient_id. Names, street "
        "address, city and ZIP5 masked, MRN pseudonymized; no birth or death date, "
        "age_band instead.",
        [
            *_plain("patient_id"),
            ("mrn", _mask("mask_patient_id", "mrn"), "Pseudonymized MRN (raw for PHI readers)."),
            ("given_name", _mask("mask_free_text", "given_name"), "Masked."),
            ("family_name", _mask("mask_free_text", "family_name"), "Masked."),
            *_plain("sex"),
            (
                "age_band",
                _AGE_BAND,
                "0-17, 18-34, 35-49, 50-64, 65-79 or 80+, from the birth date at "
                "query time.",
            ),
            ("address_line", _mask("mask_free_text", "address_line"), "Masked."),
            ("city", _mask("mask_free_text", "city"), "Masked."),
            *_plain("state"),
            ("zip5", _mask("mask_free_text", "zip5"), "Masked."),
            *_plain("zip3", "payer_id", "plan_id", "pcp_provider_id"),
        ],
        f"(SELECT *, {_AGE_YEARS} AS age_years FROM {{q}}.gold_ehr_patients) AS p",
    ),
    (
        "gold_ehr_encounters_secure",
        "gold_ehr_encounters",
        "Synthetic EHR encounters for readers: one row per encounter_id, with coverage "
        "at service, billing diagnoses and charges. claim_ref is the masked claim "
        "number; no member_key, no timestamps.",
        [
            *_plain(
                "encounter_id", "patient_id", "episode_id", "provider_id",
                "provider_npi", "organization_id", "encounter_class", "fhir_class_code",
            ),  # fmt: skip
            ("service_line", None, _SERVICE_LINE),
            *_plain(
                "visit_cpt_code", "service_date", "los_days", "status", "reason_code",
                "reason_description", "primary_dx_code", "dx_codes", "coverage_id",
                "payer_id", "plan_id", "billable",
            ),  # fmt: skip
            (
                "claim_ref",
                _mask("mask_identifier", "claim_id"),
                "Original claim number through mask_identifier: raw for PHI readers, "
                "ID-<12 hex> otherwise. The same mask as gold_claim_codes_secure.claim_id.",
            ),
            *_plain("total_charge", "procedure_count"),
        ],
        None,
    ),
    (
        "gold_ehr_coverage_secure",
        "gold_ehr_coverage",
        "Synthetic EHR coverage for readers: one row per coverage_id. Member ID "
        "pseudonymized; no member_key.",
        [
            *_plain("coverage_id", "patient_id", "payer_id", "plan_id"),
            (
                "member_id",
                _mask("mask_patient_id", "member_id"),
                "Pseudonymized member ID (raw for PHI readers).",
            ),
            *_plain(
                "relationship", "coverage_order", "status", "start_date", "end_date"
            ),
        ],
        None,
    ),
    (
        "gold_ehr_conditions_secure",
        "gold_ehr_conditions",
        "Synthetic EHR conditions for readers: one row per condition_id, in the closed "
        "ICD-10-CM terminology.",
        _plain(
            "condition_id", "patient_id", "encounter_id", "icd10_code", "description",
            "icd10_category", "is_billable", "is_chronic", "clinical_status",
            "onset_date", "abatement_date", "recorded_date", "source_system",
            "source_code", "code_mapped",
        ),  # fmt: skip
        None,
    ),
    (
        "gold_ehr_procedures_secure",
        "gold_ehr_procedures",
        "Synthetic EHR procedures for readers: one row per procedure_id, with units, "
        "laterality and chargemaster charges.",
        [
            *_plain(
                "procedure_id", "patient_id", "encounter_id", "cpt_hcpcs_code",
                "code_type", "description", "category",
            ),  # fmt: skip
            (
                "performed_date",
                _ny_date("performed_ts"),
                "Day performed (America/New_York).",
            ),
            *_plain(
                "units", "laterality", "reason_icd10_code", "performer_id",
                "charge_amount", "is_visit_code", "status",
            ),  # fmt: skip
        ],
        None,
    ),
    (
        "gold_ehr_medications_secure",
        "gold_ehr_medications",
        "Synthetic EHR medication orders for readers: one row per "
        "medication_request_id, in the closed RxNorm set.",
        _plain(
            "medication_request_id", "patient_id", "encounter_id", "rxnorm_code",
            "medication_name", "drug_class", "reason_icd10_code", "prescriber_id",
            "status", "authored_on", "start_date", "end_date",
        ),  # fmt: skip
        None,
    ),
    (
        "gold_ehr_observations_secure",
        "gold_ehr_observations",
        "Synthetic EHR observations for readers: one row per observation_id (vitals, "
        "labs, social history), in the closed LOINC set.",
        [
            *_plain(
                "observation_id", "patient_id", "encounter_id", "loinc_code",
                "description", "category", "value_numeric", "value_text", "unit",
                "reference_low", "reference_high", "interpretation",
            ),  # fmt: skip
            (
                "effective_date",
                _ny_date("effective_ts"),
                "Day observed (America/New_York).",
            ),
            *_plain("panel_cpt_code"),
        ],
        None,
    ),
    (
        "gold_ehr_providers_secure",
        "gold_ehr_providers",
        "Synthetic EHR providers for readers: one row per provider_id; fictional NPIs.",
        [
            *_plain("provider_id", "npi", "display_name", "specialty"),
            ("service_line", None, _SERVICE_LINE),
            *_plain("organization_id", "active"),
        ],
        None,
    ),
    (
        "gold_ehr_organizations_secure",
        "gold_ehr_organizations",
        "Synthetic EHR facilities for readers: one row per organization_id.",
        _plain(
            "organization_id", "name", "facility_type", "address_line", "city",
            "state", "zip5", "zip3",
        ),  # fmt: skip
        None,
    ),
    (
        "gold_ehr_payers_secure",
        "gold_ehr_payers",
        "Synthetic EHR payers for readers: the five fictional payers.",
        _plain("payer_id", "payer_name", "member_id_prefix", "address"),
        None,
    ),
    (
        "gold_ehr_plans_secure",
        "gold_ehr_plans",
        "Synthetic EHR insurance plans for readers: one row per plan_id.",
        _plain("plan_id", "payer_id", "plan_name", "plan_type"),
        None,
    ),
    # Every column passes through. The MV has no
    # raw identifier (encounter_id and patient_id are random surrogates, as in
    # every view above), no timestamp and no birth date: age_band is the age on
    # service_date, computed in the MV.
    (
        "gold_ehr_encounter_context_secure",
        "gold_ehr_encounter_context",
        "Synthetic EHR encounter context for readers: one row per encounter_id. RCA "
        "evidence (therapy, prior visits, symptom onset, applicable payer policies), "
        "not verdicts.",
        [
            *_plain("encounter_id", "patient_id", "service_date", "payer_id"),
            ("service_line", None, _SERVICE_LINE),
            *_plain(
                "procedure_codes", "dx_codes", "age_band", "chronic_condition_count",
                "symptom_onset_date", "symptom_duration_days", "pt_visits_prior_90d",
                "nsaid_prior_90d", "conservative_therapy_days",
                "same_procedure_prior_365d", "awv_prior_365d", "applicable_policy_ids",
                "prior_auth_required",
            ),  # fmt: skip
        ],
        None,
    ),
]

# The join and display key for a billable
# encounter's claim. Reader SQL joins this on encounter_id and never rebuilds
# a claim number (the formula lives only in gold_ehr_encounters.sql).
CLAIM_IDENTITY_DDL = """\
CREATE OR REPLACE VIEW {catalog}.{schema}.ehr_claim_identity_secure
COMMENT 'One row per billable original EHR encounter: its claim reference. claim_ref = mask_identifier(canonical claim id): raw for lakercm-phi-readers, ID-<12 hex> for everyone else. Synthetic data with pseudonymization. Join key and display key only; reader SQL never rebuilds a claim number from encounter_id.'
AS SELECT encounter_id, {catalog}.{schema}.mask_identifier(claim_id) AS claim_ref
FROM {catalog}.{schema}.gold_ehr_encounters
WHERE billable AND claim_id IS NOT NULL"""


def view_ddl(spec, catalog: str, schema: str) -> str:
    """CREATE OR REPLACE VIEW for one SECURE_VIEWS entry."""
    view, source, comment, columns, from_sql = spec
    q = f"{catalog}.{schema}"
    listed = ",\n".join(
        f"  {name}" + (f" COMMENT '{note}'" if note else "")
        for name, _expr, note in columns
    )
    picked = ",\n".join(
        f"  {expr.format(q=q)} AS {name}" if expr else f"  {name}"
        for name, expr, _note in columns
    )
    src = (from_sql or "{q}." + source).format(q=q)
    return (
        f"CREATE OR REPLACE VIEW {q}.{view} (\n{listed}\n)\n"
        f"COMMENT '{comment} {_SENSITIVITY}.'\n"
        f"AS SELECT\n{picked}\nFROM {src}"
    )


def reader_views() -> list[str]:
    """Every EHR reader view, in creation order."""
    return [spec[0] for spec in SECURE_VIEWS] + [CLAIM_IDENTITY_VIEW]


def reader_ddl(catalog: str, schema: str) -> list[tuple[str, str]]:
    """[(label, statement)]: each view's CREATE, then its GRANT right after.

    Labels are what CD logs ("  $ <label>"): one pair per
    reader_views() entry (13 in total).
    """
    fmt = dict(catalog=catalog, schema=schema)
    creates = [(spec[0], view_ddl(spec, catalog, schema)) for spec in SECURE_VIEWS]
    creates.append((CLAIM_IDENTITY_VIEW, CLAIM_IDENTITY_DDL.format(**fmt)))
    out: list[tuple[str, str]] = []
    for view, ddl in creates:
        out.append((f"CREATE OR REPLACE VIEW {view}", ddl))
        out.append(
            (
                f"GRANT SELECT ON {view} TO account users",
                GRANT_SELECT_VIEW_TMPL.format(view=view, **fmt),
            )
        )
    return out
