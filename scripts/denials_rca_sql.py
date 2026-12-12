"""DDL for the denials RCA reader objects.

Pure data and string building: no SDK, no warehouse. create_denials_rca_layer.py
runs `reader_statements(catalog, schema)` after its ensure step, so the facts
exist before the views over them are created, and then
`function_statements(catalog, schema)`, the five trusted functions (at the
end of this module), which read those facts and fact_claim_line_secure.

Seven reader objects, each granted SELECT to `account users` right after its
CREATE (the schema grant is USE_SCHEMA only, so the script that
creates a reader object grants it):

- three reference views over the seeded ref tables: dim_denial_reason,
  dim_payer_plan, dim_payer_policy (no long policy text);
- two secure views over the gold facts: fact_claim_line_secure and
  fact_denial_appeal_secure. Claims are identified only by claim_ref, the
  governance layer's mask_identifier(claim_id): raw for the PHI-reader account
  group, ID-xxxxxxxxxxxx for everyone else. patient_token, encounter_id and
  provider_key are left out. service_date stays, for date-of-service questions
  only (the time axis is the first remit date);
- two metric views over the base facts: claim_denial_metrics and
  denial_appeal_metrics. A metric view reads its source with
  its owner's rights, so the base facts themselves are never granted.

The five trusted functions are each granted EXECUTE to `account users`
right after their CREATE. A function reads with its owner's rights, so what a
reader can EXECUTE is exactly what it returns: four return aggregates, and the
listing, overturnable_denials, reads only fact_claim_line_secure, so its
claim_ref is a pseudonym outside the PHI-reader group.

Nothing here grants the bronze, silver or gold tables, the feed clock or a ref
table. The templates use only {catalog} and {schema}; every comment is
apostrophe-free and brace-free, so str.format() is safe on them.
"""

from __future__ import annotations

import re

from payer_policy_content import FICTIONAL_PAYERS

_IDENT = re.compile(r"^[A-Za-z0-9_]+$")

# The facts the views read (the pipeline's datasets), and the columns of
# fact_claim_line a reader object never carries.
CLAIM_LINE_FACT = "fact_claim_line"
APPEAL_FACT = "fact_denial_appeal"
WITHHELD_COLUMNS = ("claim_id", "patient_token", "encounter_id", "provider_key")

# fact_claim_line's columns, in the gold SQL's order, minus WITHHELD_COLUMNS
# (pipelines/denials/gold/gold_fact_claim_line.sql; pinned to it by
# scripts/tests/test_denials_metric_views.py, so a new gold column fails CI
# until it is placed here or withheld on purpose).
CLAIM_LINE_SECURE_COLUMNS = (
    "line_number",
    "source_system",
    "is_synthetic",
    "as_of_date",
    "feed_version",
    "payer",
    "payer_id",
    "plan_id",
    "plan_type",
    "plan_name",
    "department",
    "service_line",
    "place_of_service_code",
    "place_of_service",
    "rendering_provider",
    "cpt_code",
    "cpt_description",
    "procedure",
    "modifiers",
    "units",
    "primary_dx_code",
    "primary_dx_description",
    "claim_line_count",
    "service_date",
    "service_month",
    "first_submit_date",
    "submission_lag_days",
    "first_remit_date",
    "remit_week",
    "remit_month",
    "remit_quarter",
    "remit_year",
    "adjudication_lag_days",
    "is_adjudicated",
    "billed_amount",
    "expected_allowed_amount",
    "expected_patient_resp_amount",
    "expected_payment_amount",
    "paid_amount",
    "contractual_adjustment_amount",
    "initial_outcome",
    "is_initially_denied",
    "group_code",
    "carc_code",
    "carc_description",
    "carc_label",
    "rarc_code",
    "rarc_description",
    "denial_category",
    "root_cause_group",
    "cycle_stage",
    "controllability",
    "denied_billed_amount",
    "denied_expected_amount",
    "prior_auth_required",
    "prior_auth_status",
    "auth_on_file",
    "clinical_notes_on_file",
    "necessity_supported",
    "timely_filing_proof_on_file",
    "policy_id",
    "policy_citation",
    "final_status",
    "resolution_path",
    "corrected_claim_submitted",
    "appeal_filed",
    "appeal_levels",
    "resolution_date",
    "days_to_resolve",
    "recovered_amount",
    "written_off_amount",
    "transferred_to_patient_amount",
    "open_at_risk_amount",
    "is_recovered",
    "is_written_off",
    "is_open_denial",
    "appeal_deadline",
    "days_to_appeal_deadline",
    "recommended_action",
    "evidence_on_file",
    "claim_first_pass_paid",
)

# fact_denial_appeal's columns, in the gold SQL's order, minus claim_id.
APPEAL_SECURE_COLUMNS = (
    "line_number",
    "appeal_level",
    "source_system",
    "as_of_date",
    "filed_date",
    "decision_date",
    "appeal_outcome",
    "evidence_type",
    "appealed_amount",
    "recovered_amount",
    "days_to_decision",
    "is_decided",
    "filed_month",
    "decision_month",
    "decision_quarter",
    "payer",
    "payer_id",
    "plan_type",
    "service_line",
    "department",
    "procedure",
    "carc_code",
    "carc_label",
    "root_cause_group",
)

CLAIM_REF_COMMENT = (
    "Pseudonymized claim reference: the claim number for the PHI-reader account "
    "group, otherwise ID- and 12 hex characters. Stable, so it joins and counts."
)
SECURE_COLUMN_COMMENTS = {
    "service_date": (
        "Date of service. Use for date-of-service questions only; the time axis "
        "for denial trends is first_remit_date (remit_month)."
    ),
    "line_number": "Line number within the claim; claim_ref plus line_number identifies a line.",
}

DIM_DENIAL_REASON_DDL = """\
CREATE OR REPLACE VIEW {catalog}.{schema}.dim_denial_reason
COMMENT 'Denial reason reference, one row per CARC: the CARC label and description, the root-cause group, cycle stage and controllability, whether it is a denial at all (patient responsibility 1-3 and the contractual adjustment 45 are not), the typical RARC, the owner function, the default next action and a prevention tip. Join fact_claim_line_secure on carc_code.'
AS SELECT
  c.code AS carc_code,
  CASE WHEN r.default_group_code IS NULL THEN concat(c.code, ' ', c.description)
       ELSE concat(r.default_group_code, '-', c.code, ' ', c.description) END AS carc_label,
  c.description AS carc_description,
  c.denial_category,
  r.root_cause_group,
  r.cycle_stage,
  r.controllability,
  r.is_denial,
  r.appealable,
  r.correctable,
  r.evidence_needed,
  r.default_rarc_code AS typical_rarc_code,
  x.description AS typical_rarc_description,
  r.owner_function,
  r.default_action,
  r.prevention_tip
FROM {catalog}.{schema}.ref_carc c
LEFT JOIN {catalog}.{schema}.ref_carc_rca r ON r.carc_code = c.code
LEFT JOIN {catalog}.{schema}.ref_rarc x ON x.code = r.default_rarc_code
"""

DIM_PAYER_PLAN_DDL = """\
CREATE OR REPLACE VIEW {catalog}.{schema}.dim_payer_plan
COMMENT 'SYNTHETIC payer plan reference, one row per plan of the five fictional payers: the payer, plan type (PPO, HMO or EPO) and plan name, with the payer timely filing, appeal and corrected-claim windows in days. Join fact_claim_line_secure on plan_id.'
AS SELECT
  p.plan_id,
  p.payer,
  p.payer_id,
  p.plan_type,
  p.plan_name,
  pr.timely_filing_days,
  t.appeal_window_days,
  t.corrected_claim_window_days
FROM {catalog}.{schema}.ref_claim_plan p
LEFT JOIN {catalog}.{schema}.ref_claim_payer_profile pr ON pr.payer_id = p.payer_id
LEFT JOIN {catalog}.{schema}.ref_payer_claim_terms t ON t.payer_id = p.payer_id
"""

DIM_PAYER_POLICY_DDL = """\
CREATE OR REPLACE VIEW {catalog}.{schema}.dim_payer_policy
COMMENT 'SYNTHETIC payer policy reference, one row per fictional payer policy: policy_id, payer, policy type, title, citation label, effective date and the related codes. The long policy text is not here. Join fact_claim_line_secure on policy_id.'
AS SELECT
  policy_id,
  payer,
  policy_type,
  title,
  citation_label,
  effective_date,
  related_codes
FROM {catalog}.{schema}.ref_payer_policy
"""

CLAIM_LINE_SECURE_COMMENT = (
    "SYNTHETIC. Reader view over fact_claim_line, one row per claim line of the "
    "synthetic 835-style feed for five fictional payers. Claims are identified "
    "only by claim_ref, pseudonymized unless the reader belongs to the PHI-reader "
    "account group. The patient token, encounter id and provider key are left "
    "out. service_date is kept for date-of-service questions only; the time "
    "axis is first_remit_date (remit_month). Synthetic data with "
    "pseudonymization, not de-identification."
)
APPEAL_SECURE_COMMENT = (
    "SYNTHETIC. Reader view over fact_denial_appeal, one row per appeal level. "
    "The claim is identified only by claim_ref (pseudonymized unless the reader "
    "belongs to the PHI-reader account group); claim_ref plus line_number joins "
    "fact_claim_line_secure."
)

CLAIM_DENIAL_METRICS_DDL = """\
CREATE OR REPLACE VIEW {catalog}.{schema}.claim_denial_metrics
WITH METRICS LANGUAGE YAML AS $$
version: 1.1
comment: >-
  SYNTHETIC denial and resolution semantics over adjudicated 835-style claim
  lines (fact_claim_line, one row per claim line, five fictional payers). A line
  enters on its first remittance (remit_date), when its denial becomes visible.
  Initial denial means the first adjudication denied the line. Rates use
  adjudicated lines in the same remit period as the denominator (HFMA uses
  submitted claims over a prior three-month average). Denied dollars are gross
  billed charges.
source: {catalog}.{schema}.fact_claim_line
filter: is_adjudicated
fields:
  - name: remit_date
    comment: UTC date of the first remittance (835). The time axis for denial trends.
    expr: first_remit_date
  - name: remit_week
    comment: Monday of the remit week.
    expr: remit_week
  - name: remit_month
    comment: First day of the remit month.
    expr: remit_month
  - name: remit_quarter
    comment: Remit quarter, for example 2026-Q4.
    expr: remit_quarter
  - name: remit_year
    comment: Remit calendar year.
    expr: remit_year
  - name: service_month
    comment: First day of the month of service. Use only for date-of-service questions.
    expr: service_month
  - name: payer
    comment: One of the five fictional payers (dim_payer_plan lists them).
    expr: payer
  - name: plan_type
    comment: Plan product type, PPO, HMO or EPO.
    expr: plan_type
  - name: department
    comment: Department that delivered the service.
    expr: department
  - name: service_line
    comment: Service line, for example Advanced Imaging, Primary Care, Orthopedics, Rehabilitation.
    expr: service_line
  - name: place_of_service
    comment: Place of service name from the CMS place-of-service code set.
    expr: place_of_service
  - name: procedure
    comment: CPT or HCPCS code with a short label, for example 72148 lumbar spine MRI.
    expr: procedure
  - name: cpt_code
    comment: CPT or HCPCS procedure code on the line.
    expr: cpt_code
  - name: rendering_provider
    comment: Synthetic rendering provider label, for example Orthopedics provider 03.
    expr: rendering_provider
  - name: carc_code
    comment: CARC of the initial denial; NULL when paid. 197 = prior authorization absent.
    expr: carc_code
  - name: carc_label
    comment: Group code, CARC and description, for example CO-197 Precertification, authorization or notification absent.
    expr: carc_label
  - name: group_code
    comment: CO, PR, OA or PI; NULL when paid.
    expr: group_code
  - name: rarc_code
    comment: RARC paired with the denial, for example M62; NULL when none.
    expr: rarc_code
  - name: denial_category
    comment: Coarse CARC category from ref_carc.
    expr: denial_category
  - name: root_cause_group
    comment: RCA root-cause group from ref_carc_rca (authorization, eligibility, coding_modifier, and so on).
    expr: root_cause_group
  - name: cycle_stage
    comment: front_end, mid_cycle, back_end or payer.
    expr: cycle_stage
  - name: controllability
    comment: controllable, partially_controllable or uncontrollable.
    expr: controllability
  - name: prior_auth_status
    comment: obtained_on_claim, obtained_not_on_claim, not_obtained or not_required.
    expr: prior_auth_status
  - name: final_status
    comment: >-
      Resolution as of yesterday: paid_first_pass, paid_after_correction,
      overturned_on_appeal, written_off, transferred_to_patient,
      voided_duplicate, open_denial, open_correction, open_appeal.
    expr: final_status
  - name: recommended_action
    comment: Next step for the line, for example appeal_with_authorization.
    expr: recommended_action
  - name: policy_id
    comment: Fictional payer policy implicated by the denial or the authorization rule; join dim_payer_policy.
    expr: policy_id
  - name: source_system
    comment: synthetic_feed_v1; ehr_encounters_v1 after the EHR slice.
    expr: source_system
measures:
  - name: claim_line_count
    comment: Adjudicated claim lines.
    expr: COUNT(1)
  - name: claim_count
    comment: Adjudicated claims.
    expr: COUNT(DISTINCT claim_id)
  - name: billed_amount
    comment: Gross billed charges, USD.
    expr: SUM(billed_amount)
  - name: denied_line_count
    comment: Lines denied on their first adjudication.
    expr: COUNT_IF(is_initially_denied)
  - name: denied_claim_count
    comment: Claims with at least one initially denied line.
    expr: COUNT(DISTINCT CASE WHEN is_initially_denied THEN claim_id END)
  - name: denial_rate_pct
    comment: Initial denial rate by lines, percent.
    expr: ROUND(100.0 * COUNT_IF(is_initially_denied) / NULLIF(COUNT(1), 0), 1)
  - name: claim_denial_rate_pct
    comment: Initial denial rate by claims, percent.
    expr: >-
      ROUND(100.0 * COUNT(DISTINCT CASE WHEN is_initially_denied THEN claim_id END)
        / NULLIF(COUNT(DISTINCT claim_id), 0), 1)
  - name: denied_billed_amount
    comment: Denied dollars, the gross billed charges on initially denied lines.
    expr: SUM(denied_billed_amount)
  - name: denial_rate_usd_pct
    comment: Initial denial rate by dollars, percent.
    expr: ROUND(100.0 * SUM(denied_billed_amount) / NULLIF(SUM(billed_amount), 0), 1)
  - name: denied_expected_amount
    comment: Expected payment at risk on initially denied lines.
    expr: SUM(denied_expected_amount)
  - name: first_pass_claim_count
    comment: Claims whose every line was paid on the first adjudication.
    expr: COUNT(DISTINCT CASE WHEN claim_first_pass_paid THEN claim_id END)
  - name: first_pass_yield_pct
    comment: First-pass yield, percent of claims.
    expr: >-
      ROUND(100.0 * COUNT(DISTINCT CASE WHEN claim_first_pass_paid THEN claim_id END)
        / NULLIF(COUNT(DISTINCT claim_id), 0), 1)
  - name: resolved_denial_count
    comment: Initial denials that are resolved.
    expr: COUNT_IF(is_initially_denied AND NOT is_open_denial)
  - name: recovered_denial_count
    comment: Initial denials later paid by a corrected claim, rebill or appeal.
    expr: COUNT_IF(is_recovered)
  - name: denial_overturn_rate_pct
    comment: Recovered over resolved initial denials, percent (open denials excluded).
    expr: >-
      ROUND(100.0 * COUNT_IF(is_recovered)
        / NULLIF(COUNT_IF(is_initially_denied AND NOT is_open_denial), 0), 1)
  - name: recovered_amount
    comment: Payments recovered on initially denied lines.
    expr: SUM(recovered_amount)
  - name: written_off_amount
    comment: Expected payment written off on denied lines.
    expr: SUM(written_off_amount)
  - name: write_off_rate_usd_pct
    comment: Written off over expected payment at risk, percent.
    expr: ROUND(100.0 * SUM(written_off_amount) / NULLIF(SUM(denied_expected_amount), 0), 1)
  - name: transferred_to_patient_amount
    comment: Denied expected payment moved to patient responsibility.
    expr: SUM(transferred_to_patient_amount)
  - name: open_denial_count
    comment: Initial denials not yet resolved.
    expr: COUNT_IF(is_open_denial)
  - name: open_at_risk_amount
    comment: Expected payment on open denials.
    expr: SUM(open_at_risk_amount)
  - name: avg_days_to_resolve
    comment: Mean days from the denial remit to resolution, resolved denials only.
    expr: ROUND(AVG(CASE WHEN is_initially_denied AND NOT is_open_denial THEN days_to_resolve END), 1)
  - name: median_days_to_resolve
    comment: Median days from the denial remit to resolution, resolved denials only.
    expr: MEDIAN(CASE WHEN is_initially_denied AND NOT is_open_denial THEN days_to_resolve END)
  - name: controllable_denied_billed_amount
    comment: Denied dollars our own process could have prevented.
    expr: SUM(CASE WHEN controllability = 'controllable' THEN denied_billed_amount ELSE 0 END)
  - name: controllable_share_usd_pct
    comment: Controllable share of denied dollars, percent.
    expr: >-
      ROUND(100.0 * SUM(CASE WHEN controllability = 'controllable' THEN denied_billed_amount ELSE 0 END)
        / NULLIF(SUM(denied_billed_amount), 0), 1)
  - name: avg_adjudication_days
    comment: Mean days from submission to the first remit.
    expr: ROUND(AVG(adjudication_lag_days), 1)
$$
"""

DENIAL_APPEAL_METRICS_DDL = """\
CREATE OR REPLACE VIEW {catalog}.{schema}.denial_appeal_metrics
WITH METRICS LANGUAGE YAML AS $$
version: 1.1
comment: >-
  SYNTHETIC appeal semantics over fact_denial_appeal, one row per appeal level
  filed before the feed clock, with the denied line payer, plan type, service
  line, department, procedure, CARC and root cause. Appeal overturn rate is
  appeals overturned over appeals decided; pending appeals are counted apart.
source: {catalog}.{schema}.fact_denial_appeal
fields:
  - name: filed_month
    comment: First day of the month the appeal was filed.
    expr: filed_month
  - name: decision_month
    comment: First day of the month the payer decided the appeal; NULL while pending.
    expr: decision_month
  - name: decision_quarter
    comment: Decision quarter, for example 2026-Q4; NULL while pending.
    expr: decision_quarter
  - name: payer
    comment: One of the five fictional payers (dim_payer_plan lists them).
    expr: payer
  - name: plan_type
    comment: Plan product type, PPO, HMO or EPO.
    expr: plan_type
  - name: service_line
    comment: Service line of the appealed line.
    expr: service_line
  - name: department
    comment: Department that delivered the appealed service.
    expr: department
  - name: procedure
    comment: CPT or HCPCS code with a short label.
    expr: procedure
  - name: carc_code
    comment: CARC of the initial denial being appealed.
    expr: carc_code
  - name: carc_label
    comment: Group code, CARC and description of the initial denial.
    expr: carc_label
  - name: root_cause_group
    comment: RCA root-cause group of the initial denial.
    expr: root_cause_group
  - name: appeal_level
    comment: Appeal level, 1 for the first appeal, 2 for the second.
    expr: appeal_level
  - name: appeal_outcome
    comment: overturned, upheld or pending.
    expr: appeal_outcome
  - name: evidence_type
    comment: Evidence sent with the appeal, for example approved authorization.
    expr: evidence_type
measures:
  - name: appeal_count
    comment: Appeal levels filed.
    expr: COUNT(1)
  - name: decided_appeal_count
    comment: Appeals the payer decided.
    expr: COUNT_IF(is_decided)
  - name: overturned_appeal_count
    comment: Appeals decided in our favor.
    expr: COUNT_IF(appeal_outcome = 'overturned')
  - name: appeal_overturn_rate_pct
    comment: Appeals overturned over appeals decided, percent.
    expr: ROUND(100.0 * COUNT_IF(appeal_outcome = 'overturned') / NULLIF(COUNT_IF(is_decided), 0), 1)
  - name: appealed_amount
    comment: Amount appealed, USD.
    expr: SUM(appealed_amount)
  - name: appeal_recovered_amount
    comment: Amount recovered by overturned appeals, USD.
    expr: SUM(recovered_amount)
  - name: appeal_recovery_rate_usd_pct
    comment: Recovered over the amount appealed in decided appeals, percent.
    expr: >-
      ROUND(100.0 * SUM(recovered_amount)
        / NULLIF(SUM(CASE WHEN is_decided THEN appealed_amount END), 0), 1)
  - name: avg_days_to_decision
    comment: Mean days from filing to the payer decision, decided appeals only.
    expr: ROUND(AVG(CASE WHEN is_decided THEN days_to_decision END), 1)
  - name: median_days_to_decision
    comment: Median days from filing to the payer decision, decided appeals only.
    expr: MEDIAN(CASE WHEN is_decided THEN days_to_decision END)
  - name: pending_appeal_count
    comment: Appeals still waiting on a payer decision.
    expr: COUNT_IF(NOT is_decided)
$$
"""


def _check_identifier(kind: str, value: str) -> str:
    if not value or not _IDENT.fullmatch(value):
        raise ValueError(f"{kind} {value!r} must match {_IDENT.pattern}")
    return value


def _secure_view_ddl(
    name: str, source: str, columns: tuple[str, ...], comment: str
) -> str:
    """CREATE OR REPLACE VIEW over a gold fact: claim_ref first, then `columns`.

    The column list carries the comments (one entry per output column, so the
    counts always match); the select list masks claim_id and passes the rest.
    """
    header = [f"  claim_ref COMMENT '{CLAIM_REF_COMMENT}'"]
    for column in columns:
        note = SECURE_COLUMN_COMMENTS.get(column)
        header.append(f"  {column} COMMENT '{note}'" if note else f"  {column}")
    select = ["  {catalog}.{schema}.mask_identifier(claim_id) AS claim_ref"]
    select += [f"  {column}" for column in columns]
    return (
        f"CREATE OR REPLACE VIEW {{catalog}}.{{schema}}.{name} (\n"
        + ",\n".join(header)
        + f"\n)\nCOMMENT '{comment}'\nAS SELECT\n"
        + ",\n".join(select)
        + f"\nFROM {{catalog}}.{{schema}}.{source}\n"
    )


FACT_CLAIM_LINE_SECURE_DDL = _secure_view_ddl(
    "fact_claim_line_secure",
    CLAIM_LINE_FACT,
    CLAIM_LINE_SECURE_COLUMNS,
    CLAIM_LINE_SECURE_COMMENT,
)
FACT_DENIAL_APPEAL_SECURE_DDL = _secure_view_ddl(
    "fact_denial_appeal_secure",
    APPEAL_FACT,
    APPEAL_SECURE_COLUMNS,
    APPEAL_SECURE_COMMENT,
)

# (name, kind, ddl template) in creation order: the reference views read only
# seeded tables, the secure views call governance_layer's mask_identifier, and
# the metric views read the facts the ensure step just made current.
READER_OBJECTS: tuple[tuple[str, str, str], ...] = (
    ("dim_denial_reason", "dim", DIM_DENIAL_REASON_DDL),
    ("dim_payer_plan", "dim", DIM_PAYER_PLAN_DDL),
    ("dim_payer_policy", "dim", DIM_PAYER_POLICY_DDL),
    ("fact_claim_line_secure", "secure", FACT_CLAIM_LINE_SECURE_DDL),
    ("fact_denial_appeal_secure", "secure", FACT_DENIAL_APPEAL_SECURE_DDL),
    ("claim_denial_metrics", "metric", CLAIM_DENIAL_METRICS_DDL),
    ("denial_appeal_metrics", "metric", DENIAL_APPEAL_METRICS_DDL),
)
READER_VIEWS = tuple(name for name, _kind, _ddl in READER_OBJECTS)
METRIC_VIEWS = tuple(name for name, kind, _ddl in READER_OBJECTS if kind == "metric")

GRANT_SELECT_VIEW_TMPL = (
    "GRANT SELECT ON VIEW {catalog}.{schema}.{view} TO `account users`"
)


def view_body(ddl: str) -> str:
    """The SELECT of a reference or secure view (everything after its AS line)."""
    return "SELECT\n" + ddl.split("\nAS SELECT\n", 1)[1]


def metric_view_yaml(ddl: str) -> str:
    """The YAML between a metric view's $$ markers."""
    return ddl.split("$$", 2)[1]


def reader_statements(catalog: str, schema: str) -> list[tuple[str, str]]:
    """[(label, statement)]: each reader object's CREATE, then its grant.

    The labels are what _warehouse_sql.execute prints in the CD log.
    """
    fmt = dict(
        catalog=_check_identifier("catalog", catalog),
        schema=_check_identifier("schema", schema),
    )
    out: list[tuple[str, str]] = []
    for name, _kind, ddl in READER_OBJECTS:
        out.append((f"CREATE OR REPLACE VIEW {name}", ddl.format(**fmt)))
        out.append(
            (
                f"GRANT SELECT ON {name} TO account users",
                GRANT_SELECT_VIEW_TMPL.format(view=name, **fmt),
            )
        )
    return out


# =============================================================================
# The five trusted functions
# =============================================================================
# The rules of create_semantic_layer.py's trusted functions: dates are
# STRING YYYY-MM-DD read with try_to_date; an optional text parameter treats
# NULL, '' and the string NULL (any case) as not given, because Genie may pass
# the literal string; the bodies read the base facts (no MEASURE()); comments
# start with TRUSTED: and carry sample questions; row caps use ROW_NUMBER, not
# a parameterized LIMIT. A payer or action filter is matched after trim and
# lower. No parameter is named like a fact column: inside a SQL function body
# a column of that name would win over the parameter (pinned by
# scripts/tests/test_denials_tvfs.py, which also inlines the bodies with
# inline_call() to run them).
#
# @PAYERS@, @RATES@ and @RATE_*@ are filled in once, below, before the
# templates are used; only {catalog} and {schema} are left for str.format().

# The five fictional payers as one phrase ("A, B, C, D or E"), and the first
# of them for the sample questions, both from the one list.
PAYER_NAMES_TEXT = ", ".join(FICTIONAL_PAYERS[:-1]) + " or " + FICTIONAL_PAYERS[-1]
SAMPLE_PAYER = FICTIONAL_PAYERS[0]

# An open denial is overturnable when its recommended action is one
# of these and its appeal deadline has not passed.
OVERTURN_ACTIONS = (
    "appeal_with_authorization",
    "appeal_with_clinical_notes",
    "appeal_with_timely_filing_proof",
    "submit_corrected_claim",
)
# Expected recovery = open at-risk dollars x the success rate of the payer and
# action over denials resolved in the 365 days before the clock; with fewer
# than MIN_HISTORY such denials, the action rate over all payers; with fewer
# than that too, the feed's prior (197 with authorization
# 0.85, clinical notes 0.60 with notes on file else 0.10, timely filing proof
# 0.70, a worked corrected claim 0.85).
MIN_HISTORY = 20
PRIOR_SUCCESS = {
    "appeal_with_authorization": 0.85,
    "appeal_with_clinical_notes": (0.60, 0.10),
    "appeal_with_timely_filing_proof": 0.70,
    "submit_corrected_claim": 0.85,
}

_OPTIONAL_TEXT = (
    "CASE WHEN {p} IS NULL OR upper(trim({p})) IN ('', 'NULL') "
    "THEN NULL ELSE lower(trim({p})) END"
)


def _optional_text(param: str) -> str:
    return _OPTIONAL_TEXT.replace("{p}", param)


_ACTIONS_SQL = ", ".join(f"'{a}'" for a in OVERTURN_ACTIONS)
_PRIOR_SQL = (
    "CASE f.recommended_action"
    " WHEN 'appeal_with_authorization' THEN 0.85"
    " WHEN 'appeal_with_timely_filing_proof' THEN 0.70"
    " WHEN 'submit_corrected_claim' THEN 0.85"
    " WHEN 'appeal_with_clinical_notes' THEN CASE WHEN f.evidence_on_file = 'signed clinical notes'"
    " THEN 0.60 ELSE 0.10 END"
    " ELSE 0.0 END"
)


def _rate_ctes(source: str) -> str:
    """h (payer x action) and ha (action) resolution history over `source`."""
    return f"""\
  h AS (
    SELECT payer, recommended_action, COUNT(*) AS n, COUNT_IF(is_recovered) AS won
    FROM {{catalog}}.{{schema}}.{source}
    WHERE is_initially_denied AND NOT is_open_denial AND final_status <> 'voided_duplicate'
      AND resolution_date >= date_sub(as_of_date, 365)
    GROUP BY payer, recommended_action
  ),
  ha AS (
    SELECT recommended_action, SUM(n) AS n, SUM(won) AS won
    FROM h
    GROUP BY recommended_action
  )"""


_RATE_SQL = (
    f"CAST(CASE WHEN h.n >= {MIN_HISTORY} THEN CAST(h.won AS DOUBLE) / h.n"
    f" WHEN ha.n >= {MIN_HISTORY} THEN CAST(ha.won AS DOUBLE) / ha.n"
    f" ELSE {_PRIOR_SQL} END AS DOUBLE)"
)
_RATE_BASIS_SQL = (
    f"CASE WHEN h.n >= {MIN_HISTORY} THEN 'payer_action'"
    f" WHEN ha.n >= {MIN_HISTORY} THEN 'action' ELSE 'prior' END"
)
_RATE_JOINS = (
    "LEFT JOIN h ON h.payer = f.payer AND h.recommended_action = f.recommended_action\n"
    "    LEFT JOIN ha ON ha.recommended_action = f.recommended_action"
)

# The decomposition. The effects, totals, volumes, denials and z_score
# come back unrounded (rounding happens on display), so volume + mix + rate equals
# total_change to 1e-9 in the returned rows, as the acceptance check requires; a
# reader rounds for display. Only the three percent columns are rounded here.
DENIAL_CHANGE_DRIVERS_DDL = """\
CREATE OR REPLACE FUNCTION {catalog}.{schema}.denial_change_drivers(
  period_a_start STRING COMMENT 'Baseline period start: inclusive UTC remit date as YYYY-MM-DD, for example 2026-09-01.',
  period_a_end   STRING COMMENT 'Baseline period end: inclusive UTC remit date as YYYY-MM-DD, for example 2026-09-30.',
  period_b_start STRING COMMENT 'Comparison period start: inclusive UTC remit date as YYYY-MM-DD, for example 2026-10-01.',
  period_b_end   STRING COMMENT 'Comparison period end: inclusive UTC remit date as YYYY-MM-DD, for example 2026-10-31.',
  payer_filter   STRING DEFAULT NULL COMMENT 'Optional payer, matched case-insensitively: @PAYERS@. NULL means all payers.',
  segment_by     STRING DEFAULT 'service_line' COMMENT 'service_line, department, procedure, provider, place_of_service, plan_type, payer, carc or root_cause_group. Anything else means service_line.',
  measure        STRING DEFAULT 'count' COMMENT 'count compares denied lines over adjudicated lines; dollars compares denied billed dollars over billed dollars.'
)
RETURNS TABLE(
  dimension STRING COMMENT 'The dimension used, after defaulting.',
  segment STRING COMMENT 'Segment value; unassigned when NULL.',
  lines_a BIGINT COMMENT 'Adjudicated lines in the segment in period A; all lines in scope for carc and root_cause_group.',
  lines_b BIGINT COMMENT 'The same for period B.',
  volume_a DOUBLE COMMENT 'Period A denominator: lines or billed dollars.',
  volume_b DOUBLE COMMENT 'Period B denominator.',
  denials_a DOUBLE COMMENT 'Period A denied lines or denied billed dollars.',
  denials_b DOUBLE COMMENT 'Period B denied lines or denied billed dollars.',
  denial_rate_a_pct DOUBLE COMMENT 'denials_a over volume_a, percent, 2 decimals.',
  denial_rate_b_pct DOUBLE COMMENT 'denials_b over volume_b, percent, 2 decimals.',
  mix_effect DOUBLE COMMENT 'Change explained by the segment share of volume moving, at its period A rate. 0 for carc and root_cause_group.',
  rate_effect DOUBLE COMMENT 'Change explained by the segment rate moving, at its period B share.',
  segment_effect DOUBLE COMMENT 'mix_effect plus rate_effect.',
  z_score DOUBLE COMMENT 'Two-proportion z statistic of the rate change; NULL for dollars. Below 2 in absolute value is normal variation.',
  top_carc_b STRING COMMENT 'Most frequent denial reason in the segment in period B; population dimensions only.',
  top_carc_share_pct DOUBLE COMMENT 'Share of the segment period B denials carrying top_carc_b, percent.',
  volume_effect_total DOUBLE COMMENT 'Scope change explained by total volume at the period A rate. Same on every row.',
  mix_effect_total DOUBLE COMMENT 'Sum of mix_effect. Same on every row.',
  rate_effect_total DOUBLE COMMENT 'Sum of rate_effect. Same on every row.',
  total_change DOUBLE COMMENT 'Denials in B minus denials in A for the scope; equals the three totals added together.'
)
COMMENT 'TRUSTED: certified decomposition of the change in initial denials between two remit-date periods into volume, mix and rate effects by segment, largest contribution first. Rate effects show where the denial rate itself moved; mix effects show where the share of work shifted. Answers questions like: Why did @PAYER@ denials rise in October 2026 compared with September? Which service line drove the increase? How much of the change was volume, mix or rate? Which denial reason increased most?'
RETURN
  WITH p AS (
    SELECT try_to_date(period_a_start) AS a0, try_to_date(period_a_end) AS a1,
           try_to_date(period_b_start) AS b0, try_to_date(period_b_end) AS b1,
           @PF:payer_filter@ AS pf,
           CASE lower(trim(coalesce(segment_by, '')))
             WHEN 'department' THEN 'department' WHEN 'procedure' THEN 'procedure' WHEN 'provider' THEN 'provider'
             WHEN 'place_of_service' THEN 'place_of_service' WHEN 'plan_type' THEN 'plan_type' WHEN 'payer' THEN 'payer'
             WHEN 'carc' THEN 'carc' WHEN 'root_cause_group' THEN 'root_cause_group' ELSE 'service_line' END AS seg_by,
           CASE WHEN lower(trim(coalesce(measure, ''))) = 'dollars' THEN 'dollars' ELSE 'count' END AS meas
  ),
  l AS (
    SELECT CASE WHEN f.first_remit_date BETWEEN p.a0 AND p.a1 THEN 'a' ELSE 'b' END AS period,
           p.seg_by IN ('carc', 'root_cause_group') AS reason_dim,
           CASE p.seg_by WHEN 'department' THEN f.department WHEN 'procedure' THEN f.procedure
             WHEN 'provider' THEN f.rendering_provider WHEN 'place_of_service' THEN f.place_of_service
             WHEN 'plan_type' THEN f.plan_type WHEN 'payer' THEN f.payer WHEN 'carc' THEN f.carc_label
             WHEN 'root_cause_group' THEN f.root_cause_group ELSE f.service_line END AS seg,
           CAST(CASE WHEN p.meas = 'dollars' THEN f.billed_amount ELSE 1 END AS DOUBLE) AS vol,
           CAST(CASE WHEN f.is_initially_denied THEN CASE WHEN p.meas = 'dollars' THEN f.billed_amount ELSE 1 END ELSE 0 END AS DOUBLE) AS den,
           f.is_initially_denied, f.carc_label
    FROM {catalog}.{schema}.fact_claim_line f CROSS JOIN p
    WHERE f.is_adjudicated AND (p.pf IS NULL OR lower(f.payer) = p.pf)
      AND (f.first_remit_date BETWEEN p.a0 AND p.a1 OR f.first_remit_date BETWEEN p.b0 AND p.b1)
  ),
  t AS (
    SELECT COUNT_IF(period = 'a') AS n_a, COUNT_IF(period = 'b') AS n_b,
           SUM(CASE WHEN period = 'a' THEN vol ELSE 0 END) AS v_a, SUM(CASE WHEN period = 'b' THEN vol ELSE 0 END) AS v_b,
           SUM(CASE WHEN period = 'a' THEN den ELSE 0 END) AS d_a, SUM(CASE WHEN period = 'b' THEN den ELSE 0 END) AS d_b
    FROM l
  ),
  s AS (
    SELECT seg, MAX(CAST(reason_dim AS INT)) = 1 AS reason_dim,
           COUNT_IF(period = 'a') AS n_a_s, COUNT_IF(period = 'b') AS n_b_s,
           SUM(CASE WHEN period = 'a' THEN vol ELSE 0 END) AS v_a_s, SUM(CASE WHEN period = 'b' THEN vol ELSE 0 END) AS v_b_s,
           SUM(CASE WHEN period = 'a' THEN den ELSE 0 END) AS d_a_s, SUM(CASE WHEN period = 'b' THEN den ELSE 0 END) AS d_b_s
    FROM l WHERE NOT reason_dim OR is_initially_denied
    GROUP BY seg
  ),
  e AS (
    SELECT s.seg, s.reason_dim, t.v_a, t.v_b, t.d_a, t.d_b, s.d_a_s, s.d_b_s,
           CASE WHEN s.reason_dim THEN t.n_a ELSE s.n_a_s END AS lines_a,
           CASE WHEN s.reason_dim THEN t.n_b ELSE s.n_b_s END AS lines_b,
           CASE WHEN s.reason_dim THEN t.v_a ELSE s.v_a_s END AS v_a_s,
           CASE WHEN s.reason_dim THEN t.v_b ELSE s.v_b_s END AS v_b_s,
           coalesce(try_divide(s.d_a_s, CASE WHEN s.reason_dim THEN t.v_a ELSE s.v_a_s END), try_divide(t.d_a, t.v_a), 0) AS r_a,
           coalesce(try_divide(s.d_b_s, CASE WHEN s.reason_dim THEN t.v_b ELSE s.v_b_s END), 0) AS r_b
    FROM s CROSS JOIN t
  ),
  x AS (
    SELECT e.*,
           CASE WHEN e.reason_dim THEN CAST(0 AS DOUBLE) ELSE (e.v_b_s - e.v_b * coalesce(try_divide(e.v_a_s, e.v_a), 0)) * e.r_a END AS mix_effect,
           CASE WHEN e.reason_dim THEN e.d_b_s - e.v_b * coalesce(try_divide(e.d_a_s, e.v_a), 0)
                ELSE e.v_b_s * (e.r_b - e.r_a) END AS rate_effect
    FROM e
  ),
  tc AS (
    SELECT seg, carc_label, cnt, seg_den, ROW_NUMBER() OVER (PARTITION BY seg ORDER BY cnt DESC, carc_label) AS rn
    FROM (SELECT seg, carc_label, COUNT(*) AS cnt, SUM(COUNT(*)) OVER (PARTITION BY seg) AS seg_den
          FROM l WHERE period = 'b' AND is_initially_denied AND NOT reason_dim GROUP BY seg, carc_label)
  )
  SELECT p.seg_by AS dimension, coalesce(x.seg, 'unassigned') AS segment, x.lines_a, x.lines_b,
         x.v_a_s AS volume_a, x.v_b_s AS volume_b, x.d_a_s AS denials_a, x.d_b_s AS denials_b,
         ROUND(100.0 * try_divide(x.d_a_s, x.v_a_s), 2) AS denial_rate_a_pct, ROUND(100.0 * try_divide(x.d_b_s, x.v_b_s), 2) AS denial_rate_b_pct,
         x.mix_effect, x.rate_effect, x.mix_effect + x.rate_effect AS segment_effect,
         CASE WHEN p.meas = 'count' AND x.v_a_s > 0 AND x.v_b_s > 0 THEN try_divide(
              try_divide(x.d_b_s, x.v_b_s) - try_divide(x.d_a_s, x.v_a_s),
              sqrt(try_divide(x.d_a_s + x.d_b_s, x.v_a_s + x.v_b_s) * (1 - try_divide(x.d_a_s + x.d_b_s, x.v_a_s + x.v_b_s))
                   * (1.0 / x.v_a_s + 1.0 / x.v_b_s))) END AS z_score,
         tc.carc_label AS top_carc_b, ROUND(100.0 * try_divide(tc.cnt, tc.seg_den), 1) AS top_carc_share_pct,
         (x.v_b - x.v_a) * coalesce(try_divide(x.d_a, x.v_a), 0) AS volume_effect_total,
         SUM(x.mix_effect) OVER () AS mix_effect_total, SUM(x.rate_effect) OVER () AS rate_effect_total,
         x.d_b - x.d_a AS total_change
  FROM x CROSS JOIN p LEFT JOIN tc ON tc.seg <=> x.seg AND tc.rn = 1
  ORDER BY abs(x.mix_effect + x.rate_effect) DESC, segment
"""

DENIAL_RCA_DDL = """\
CREATE OR REPLACE FUNCTION {catalog}.{schema}.denial_rca(
  start_date     STRING COMMENT 'Window start: inclusive UTC remit date as YYYY-MM-DD, for example 2026-10-01.',
  end_date       STRING COMMENT 'Window end: inclusive UTC remit date as YYYY-MM-DD, for example 2026-10-31.',
  payer_filter   STRING DEFAULT NULL COMMENT 'Optional payer, matched case-insensitively: @PAYERS@. NULL means all payers.',
  baseline_start STRING DEFAULT NULL COMMENT 'Optional baseline start: inclusive UTC remit date as YYYY-MM-DD. NULL means 90 days before start_date. Must not overlap the window.',
  baseline_end   STRING DEFAULT NULL COMMENT 'Optional baseline end: inclusive UTC remit date as YYYY-MM-DD. NULL means the day before start_date.',
  max_rows       INT DEFAULT 15 COMMENT 'Maximum driver cells to return, largest excess first. NULL means 15.'
)
RETURNS TABLE(
  driver_rank INT COMMENT 'Rank by excess denials, 1 for the largest.',
  payer STRING COMMENT 'Payer of the cell.',
  service_line STRING COMMENT 'Service line of the cell.',
  department STRING COMMENT 'Department of the cell.',
  procedure STRING COMMENT 'CPT or HCPCS code with a short label.',
  carc_code STRING COMMENT 'CARC of the initial denials in the cell, for example 197.',
  carc_label STRING COMMENT 'Group code, CARC and description, for example CO-197 Precertification, authorization or notification absent.',
  lines BIGINT COMMENT 'Adjudicated lines of the payer, service line, department and procedure in the window.',
  denials BIGINT COMMENT 'Those lines initially denied with this CARC in the window.',
  denial_rate_pct DOUBLE COMMENT 'denials over lines, percent, 2 decimals.',
  baseline_lines BIGINT COMMENT 'Adjudicated lines of the payer, service line, department and procedure in the baseline.',
  baseline_rate_pct DOUBLE COMMENT 'This CARC baseline denials over the cell baseline lines, percent; the payer and CARC baseline rate when the cell had no baseline lines.',
  baseline_basis STRING COMMENT 'cell, or payer when the cell had no baseline lines and the payer and CARC rate was used.',
  expected_denials DOUBLE COMMENT 'lines times the baseline rate.',
  excess_denials DOUBLE COMMENT 'denials minus expected_denials; the ranking key.',
  denied_billed_amount DOUBLE COMMENT 'Gross billed charges on the cell denials in the window, USD.',
  excess_denied_billed_amount DOUBLE COMMENT 'excess_denials at the average denied billed amount of the cell, USD.',
  top_rarc_code STRING COMMENT 'Most frequent RARC on the cell denials; NULL when none.',
  root_cause_group STRING COMMENT 'RCA root-cause group of the CARC.',
  cycle_stage STRING COMMENT 'front_end, mid_cycle, back_end or payer.',
  controllability STRING COMMENT 'controllable, partially_controllable or uncontrollable.',
  auth_missing_pct DOUBLE COMMENT 'Share of the cell denials with no authorization on the claim (not obtained, or obtained but not on the claim), percent.',
  auth_on_file_pct DOUBLE COMMENT 'Share of the cell denials with an approved authorization on file, percent.',
  notes_on_file_pct DOUBLE COMMENT 'Share of the cell denials with signed clinical notes on file, percent.',
  top_policy_id STRING COMMENT 'Most frequent payer policy implicated by the cell denials; join dim_payer_policy. NULL when none.',
  recommended_action STRING COMMENT 'Most frequent recommended next step for the cell denials.'
)
COMMENT 'TRUSTED: certified root-cause ranking of initial denials in a remit-date window: cells of payer, service line, department, procedure and CARC ranked by excess denials over the baseline rate of the same cell, with the RARC, root-cause group, controllability, documentation on file, implicated policy and recommended action. Answers questions like: Which denial reason explains most of the @PAYER@ increase in October 2026 against its July to September baseline? What are the top root-cause drivers this month? Which procedure and CARC are denied far above normal?'
RETURN
  WITH p AS (
    SELECT try_to_date(start_date) AS w0, try_to_date(end_date) AS w1,
           coalesce(try_to_date(baseline_start), date_sub(try_to_date(start_date), 90)) AS b0,
           coalesce(try_to_date(baseline_end), date_sub(try_to_date(start_date), 1)) AS b1,
           @PF:payer_filter@ AS pf,
           coalesce(max_rows, 15) AS cap
  ),
  l AS (
    SELECT CASE WHEN f.first_remit_date BETWEEN p.w0 AND p.w1 THEN 'w' ELSE 'b' END AS period,
           f.payer, f.service_line, f.department, f.procedure, f.is_initially_denied,
           f.carc_code, f.carc_label, f.rarc_code, f.root_cause_group, f.cycle_stage, f.controllability,
           CAST(f.denied_billed_amount AS DOUBLE) AS denied_billed,
           f.prior_auth_status IN ('not_obtained', 'obtained_not_on_claim') AS auth_missing,
           f.auth_on_file, f.clinical_notes_on_file, f.policy_id, f.recommended_action
    FROM {catalog}.{schema}.fact_claim_line f CROSS JOIN p
    WHERE f.is_adjudicated AND (p.pf IS NULL OR lower(f.payer) = p.pf)
      AND (f.first_remit_date BETWEEN p.w0 AND p.w1 OR f.first_remit_date BETWEEN p.b0 AND p.b1)
  ),
  pop AS (
    SELECT payer, service_line, department, procedure,
           COUNT_IF(period = 'w') AS lines, COUNT_IF(period = 'b') AS baseline_lines
    FROM l
    GROUP BY payer, service_line, department, procedure
  ),
  pay AS (
    SELECT payer, COUNT_IF(period = 'b') AS baseline_lines FROM l GROUP BY payer
  ),
  pay_carc AS (
    SELECT payer, carc_code, COUNT_IF(period = 'b') AS baseline_denials
    FROM l WHERE is_initially_denied
    GROUP BY payer, carc_code
  ),
  d AS (
    SELECT payer, service_line, department, procedure, carc_code,
           MAX(carc_label) AS carc_label, MAX(root_cause_group) AS root_cause_group,
           MAX(cycle_stage) AS cycle_stage, MAX(controllability) AS controllability,
           COUNT_IF(period = 'w') AS denials, COUNT_IF(period = 'b') AS baseline_denials,
           SUM(CASE WHEN period = 'w' THEN denied_billed ELSE 0 END) AS denied_billed,
           COUNT_IF(period = 'w' AND auth_missing) AS n_auth_missing,
           COUNT_IF(period = 'w' AND auth_on_file) AS n_auth_on_file,
           COUNT_IF(period = 'w' AND clinical_notes_on_file) AS n_notes_on_file
    FROM l WHERE is_initially_denied
    GROUP BY payer, service_line, department, procedure, carc_code
  ),
  m AS (
    SELECT payer, service_line, department, procedure, carc_code, kind, val,
           ROW_NUMBER() OVER (PARTITION BY payer, service_line, department, procedure, carc_code, kind
                              ORDER BY n DESC, val) AS rn
    FROM (
      SELECT payer, service_line, department, procedure, carc_code, kind, val, COUNT(*) AS n
      FROM (
        SELECT payer, service_line, department, procedure, carc_code, 'rarc' AS kind, rarc_code AS val
        FROM l WHERE period = 'w' AND is_initially_denied
        UNION ALL
        SELECT payer, service_line, department, procedure, carc_code, 'policy', policy_id
        FROM l WHERE period = 'w' AND is_initially_denied
        UNION ALL
        SELECT payer, service_line, department, procedure, carc_code, 'action', recommended_action
        FROM l WHERE period = 'w' AND is_initially_denied
      ) u
      WHERE val IS NOT NULL
      GROUP BY payer, service_line, department, procedure, carc_code, kind, val
    ) g
  ),
  mm AS (
    SELECT payer, service_line, department, procedure, carc_code,
           MAX(CASE WHEN kind = 'rarc' THEN val END) AS top_rarc_code,
           MAX(CASE WHEN kind = 'policy' THEN val END) AS top_policy_id,
           MAX(CASE WHEN kind = 'action' THEN val END) AS recommended_action
    FROM m WHERE rn = 1
    GROUP BY payer, service_line, department, procedure, carc_code
  ),
  c AS (
    SELECT d.*, pp.lines, pp.baseline_lines,
           CASE WHEN pp.baseline_lines > 0 THEN 'cell' ELSE 'payer' END AS baseline_basis,
           CASE WHEN pp.baseline_lines > 0 THEN CAST(d.baseline_denials AS DOUBLE) / pp.baseline_lines
                ELSE coalesce(try_divide(CAST(pc.baseline_denials AS DOUBLE), py.baseline_lines), 0) END AS base_rate
    FROM d
    JOIN pop pp ON pp.payer <=> d.payer AND pp.service_line <=> d.service_line
      AND pp.department <=> d.department AND pp.procedure <=> d.procedure
    JOIN pay py ON py.payer <=> d.payer
    LEFT JOIN pay_carc pc ON pc.payer <=> d.payer AND pc.carc_code <=> d.carc_code
    WHERE d.denials > 0
  ),
  r AS (
    SELECT c.*, c.lines * c.base_rate AS expected, c.denials - c.lines * c.base_rate AS excess,
           ROW_NUMBER() OVER (ORDER BY c.denials - c.lines * c.base_rate DESC, c.denials DESC, c.payer,
                              c.service_line, c.department, c.procedure, c.carc_code) AS rn
    FROM c
  )
  SELECT CAST(r.rn AS INT) AS driver_rank, r.payer, r.service_line, r.department, r.procedure,
         r.carc_code, r.carc_label, r.lines, r.denials,
         ROUND(100.0 * CAST(r.denials AS DOUBLE) / r.lines, 2) AS denial_rate_pct,
         r.baseline_lines, ROUND(100.0 * r.base_rate, 2) AS baseline_rate_pct, r.baseline_basis,
         ROUND(r.expected, 2) AS expected_denials, ROUND(r.excess, 2) AS excess_denials,
         ROUND(r.denied_billed, 2) AS denied_billed_amount,
         ROUND(r.excess * r.denied_billed / r.denials, 2) AS excess_denied_billed_amount,
         mm.top_rarc_code, r.root_cause_group, r.cycle_stage, r.controllability,
         ROUND(100.0 * CAST(r.n_auth_missing AS DOUBLE) / r.denials, 1) AS auth_missing_pct,
         ROUND(100.0 * CAST(r.n_auth_on_file AS DOUBLE) / r.denials, 1) AS auth_on_file_pct,
         ROUND(100.0 * CAST(r.n_notes_on_file AS DOUBLE) / r.denials, 1) AS notes_on_file_pct,
         mm.top_policy_id, mm.recommended_action
  FROM r CROSS JOIN p
  LEFT JOIN mm ON mm.payer <=> r.payer AND mm.service_line <=> r.service_line
    AND mm.department <=> r.department AND mm.procedure <=> r.procedure AND mm.carc_code <=> r.carc_code
  WHERE r.rn <= p.cap
  ORDER BY r.rn
"""

EMERGING_DENIAL_SHIFTS_DDL = """\
CREATE OR REPLACE FUNCTION {catalog}.{schema}.emerging_denial_shifts(
  weeks_current  INT DEFAULT 2 COMMENT 'Remit weeks in the current window, ending with as_of_week. NULL means 2.',
  weeks_baseline INT DEFAULT 12 COMMENT 'Remit weeks in the baseline, the weeks just before the current window. NULL means 12.',
  min_denials    INT DEFAULT 8 COMMENT 'Fewest current denials a segment needs to be flagged emerging. NULL means 8.',
  as_of_week     STRING DEFAULT NULL COMMENT 'Optional Monday as YYYY-MM-DD, for example 2026-10-26: the last remit week of the current window; another date means its week. NULL means the latest complete remit week.'
)
RETURNS TABLE(
  segment_level STRING COMMENT 'payer, payer x service line, payer x procedure or payer x root cause.',
  segment STRING COMMENT 'The payer, or the payer and its service line, procedure or root-cause group joined by a slash.',
  current_start_week DATE COMMENT 'Monday of the first remit week of the current window.',
  current_end_week DATE COMMENT 'Monday of the last remit week of the current window.',
  baseline_start_week DATE COMMENT 'Monday of the first remit week of the baseline; the baseline ends the week before current_start_week.',
  baseline_lines BIGINT COMMENT 'Adjudicated lines in the baseline; all the payer lines for payer x root cause.',
  current_lines BIGINT COMMENT 'Adjudicated lines in the current window; all the payer lines for payer x root cause.',
  baseline_denials BIGINT COMMENT 'Initial denials in the baseline.',
  current_denials BIGINT COMMENT 'Initial denials in the current window.',
  baseline_rate_pct DOUBLE COMMENT 'Baseline denials over baseline lines, percent; NULL without baseline lines.',
  current_rate_pct DOUBLE COMMENT 'Current denials over current lines, percent.',
  rate_change_pts DOUBLE COMMENT 'current_rate_pct minus baseline_rate_pct, percentage points.',
  excess_denials DOUBLE COMMENT 'Current denials minus current lines at the baseline rate.',
  current_denied_billed_amount DOUBLE COMMENT 'Gross billed charges on the current denials, USD.',
  top_carc STRING COMMENT 'Most frequent denial reason in the current window, as the CARC label.',
  is_emerging BOOLEAN COMMENT 'TRUE when current_denials is at least min_denials, current_lines at least 20, there are baseline lines, and the current rate is at least twice the larger of the baseline rate and 2 percent.'
)
COMMENT 'TRUSTED: certified emerging denial shift scan: for each payer and each payer service line, procedure and root-cause group, the denial rate in the last remit weeks against the weeks before, with excess denials, denied dollars, the top CARC and an emerging flag (at least 8 denials, 20 lines and twice the baseline rate, with a 2 percent floor). Answers questions like: Which payer segments show an emerging denial shift in the last two weeks? What changed recently in our denials? For the two weeks ending the week of 2026-10-26, which segments spiked against the prior 12 weeks?'
RETURN
  WITH p AS (
    SELECT greatest(coalesce(weeks_current, 2), 1) AS wc, greatest(coalesce(weeks_baseline, 12), 1) AS wb,
           coalesce(min_denials, 8) AS md,
           CAST(date_trunc('WEEK', try_to_date(as_of_week)) AS DATE) AS aw
  ),
  k AS (
    SELECT CAST(date_trunc('WEEK', date_sub(MAX(as_of_date), 7)) AS DATE) AS latest
    FROM {catalog}.{schema}.fact_claim_line
  ),
  w AS (
    SELECT coalesce(p.aw, k.latest) AS cur_end, p.md,
           CAST(date_sub(coalesce(p.aw, k.latest), 7 * (p.wc - 1)) AS DATE) AS cur_start,
           CAST(date_sub(coalesce(p.aw, k.latest), 7 * (p.wc + p.wb - 1)) AS DATE) AS base_start
    FROM p CROSS JOIN k
  ),
  l AS (
    SELECT CASE WHEN f.remit_week >= w.cur_start THEN 'c' ELSE 'b' END AS win,
           f.payer, f.service_line, f.procedure, f.root_cause_group, f.is_initially_denied, f.carc_label,
           CAST(f.denied_billed_amount AS DOUBLE) AS denied_billed
    FROM {catalog}.{schema}.fact_claim_line f CROSS JOIN w
    WHERE f.is_adjudicated AND f.remit_week BETWEEN w.base_start AND w.cur_end
  ),
  pl AS (
    SELECT payer, COUNT_IF(win = 'c') AS c_lines, COUNT_IF(win = 'b') AS b_lines FROM l GROUP BY payer
  ),
  seg AS (
    SELECT 'payer' AS segment_level, payer AS segment, payer, FALSE AS by_reason, win,
           is_initially_denied AS denied, denied_billed, carc_label
    FROM l
    UNION ALL
    SELECT 'payer x service line', concat(payer, ' / ', coalesce(service_line, 'unassigned')), payer, FALSE, win,
           is_initially_denied, denied_billed, carc_label
    FROM l
    UNION ALL
    SELECT 'payer x procedure', concat(payer, ' / ', coalesce(procedure, 'unassigned')), payer, FALSE, win,
           is_initially_denied, denied_billed, carc_label
    FROM l
    UNION ALL
    SELECT 'payer x root cause', concat(payer, ' / ', coalesce(root_cause_group, 'unassigned')), payer, TRUE, win,
           TRUE, denied_billed, carc_label
    FROM l WHERE is_initially_denied
  ),
  a AS (
    SELECT segment_level, segment, payer, by_reason,
           COUNT_IF(win = 'c') AS c_n, COUNT_IF(win = 'b') AS b_n,
           COUNT_IF(win = 'c' AND denied) AS c_d, COUNT_IF(win = 'b' AND denied) AS b_d,
           SUM(CASE WHEN win = 'c' AND denied THEN denied_billed ELSE 0 END) AS c_usd
    FROM seg
    GROUP BY segment_level, segment, payer, by_reason
  ),
  tc AS (
    SELECT segment_level, segment, carc_label,
           ROW_NUMBER() OVER (PARTITION BY segment_level, segment ORDER BY COUNT(*) DESC, carc_label) AS rn
    FROM seg WHERE win = 'c' AND denied
    GROUP BY segment_level, segment, carc_label
  ),
  z AS (
    SELECT a.segment_level, a.segment, a.c_d, a.b_d, a.c_usd,
           CASE WHEN a.by_reason THEN pl.c_lines ELSE a.c_n END AS c_lines,
           CASE WHEN a.by_reason THEN pl.b_lines ELSE a.b_n END AS b_lines,
           try_divide(CAST(a.c_d AS DOUBLE), CASE WHEN a.by_reason THEN pl.c_lines ELSE a.c_n END) AS c_rate,
           try_divide(CAST(a.b_d AS DOUBLE), CASE WHEN a.by_reason THEN pl.b_lines ELSE a.b_n END) AS b_rate
    FROM a JOIN pl ON pl.payer = a.payer
  )
  SELECT z.segment_level, z.segment, w.cur_start AS current_start_week, w.cur_end AS current_end_week,
         w.base_start AS baseline_start_week, z.b_lines AS baseline_lines, z.c_lines AS current_lines,
         z.b_d AS baseline_denials, z.c_d AS current_denials,
         ROUND(100.0 * z.b_rate, 2) AS baseline_rate_pct, ROUND(100.0 * z.c_rate, 2) AS current_rate_pct,
         ROUND(100.0 * (z.c_rate - z.b_rate), 2) AS rate_change_pts,
         ROUND(z.c_d - z.c_lines * coalesce(z.b_rate, 0), 1) AS excess_denials,
         ROUND(z.c_usd, 2) AS current_denied_billed_amount,
         tc.carc_label AS top_carc,
         coalesce(z.c_d >= w.md AND z.c_lines >= 20 AND z.b_lines > 0
                  AND z.c_rate >= 2 * greatest(z.b_rate, 0.02), FALSE) AS is_emerging
  FROM z CROSS JOIN w
  LEFT JOIN tc ON tc.segment_level = z.segment_level AND tc.segment = z.segment AND tc.rn = 1
  WHERE z.c_lines > 0
  ORDER BY is_emerging DESC, excess_denials DESC, segment_level, segment
"""

OVERTURN_OPPORTUNITY_SUMMARY_DDL = """\
CREATE OR REPLACE FUNCTION {catalog}.{schema}.overturn_opportunity_summary(
  payer_filter STRING DEFAULT NULL COMMENT 'Optional payer, matched case-insensitively: @PAYERS@. NULL means all payers.',
  start_date   STRING DEFAULT NULL COMMENT 'Optional earliest first remit date of the open denials, YYYY-MM-DD. NULL means no lower bound.',
  end_date     STRING DEFAULT NULL COMMENT 'Optional latest first remit date of the open denials, YYYY-MM-DD. NULL means no upper bound.'
)
RETURNS TABLE(
  payer STRING COMMENT 'Payer of the open denials.',
  recommended_action STRING COMMENT 'Recommended next step, for example appeal_with_authorization or submit_corrected_claim.',
  evidence_on_file STRING COMMENT 'Documentation on file for the appeal, for example approved authorization; none when there is none.',
  is_overturnable BOOLEAN COMMENT 'TRUE when the action is an appeal or a corrected claim and the appeal deadline has not passed.',
  open_denials BIGINT COMMENT 'Open initial denials in the group.',
  open_at_risk_amount DOUBLE COMMENT 'Expected payment still at risk on them, USD.',
  historical_success_rate_pct DOUBLE COMMENT 'Share of the same payer and action denials resolved in the last 365 days that were recovered, percent; see success_rate_basis.',
  success_rate_basis STRING COMMENT 'payer_action, action when the payer history is under 20 resolved denials (all payers), or prior when that is thin too.',
  expected_recovery_amount DOUBLE COMMENT 'open_at_risk_amount times the success rate for overturnable denials; 0 otherwise. USD.',
  nearest_deadline DATE COMMENT 'Earliest appeal or correction deadline in the group.',
  median_days_to_deadline DOUBLE COMMENT 'Median days from the feed clock to the deadline.'
)
COMMENT 'TRUSTED: certified overturn and correction opportunity: open initial denials by payer, recommended action and documentation on file, with the dollars at risk, the historical success rate, the expected recovery and the nearest deadline. Overturnable means an open denial whose action is an appeal or a corrected claim, before its deadline. Counts and dollars only. Answers questions like: How many open denials can we still overturn or correct, and how much could we recover? Which appeals are worth working first? How much is at risk by payer and action?'
RETURN
  WITH p AS (
    SELECT @PF:payer_filter@ AS pf, try_to_date(start_date) AS d0, try_to_date(end_date) AS d1
  ),
@RATES:fact_claim_line@,
  o AS (
    SELECT f.payer, f.recommended_action, f.evidence_on_file,
           coalesce(f.recommended_action IN (@ACTIONS@) AND f.days_to_appeal_deadline >= 0, FALSE) AS is_overturnable,
           CAST(f.open_at_risk_amount AS DOUBLE) AS at_risk, f.appeal_deadline, f.days_to_appeal_deadline,
           @RATE@ AS rate, @RATE_BASIS@ AS basis
    FROM {catalog}.{schema}.fact_claim_line f CROSS JOIN p
    @RATE_JOINS@
    WHERE f.is_open_denial AND (p.pf IS NULL OR lower(f.payer) = p.pf)
      AND (p.d0 IS NULL OR f.first_remit_date >= p.d0) AND (p.d1 IS NULL OR f.first_remit_date <= p.d1)
  )
  SELECT payer, recommended_action, evidence_on_file, is_overturnable,
         COUNT(*) AS open_denials, ROUND(SUM(at_risk), 2) AS open_at_risk_amount,
         ROUND(100.0 * MAX(rate), 1) AS historical_success_rate_pct, MAX(basis) AS success_rate_basis,
         ROUND(SUM(CASE WHEN is_overturnable THEN at_risk * rate ELSE 0 END), 2) AS expected_recovery_amount,
         MIN(appeal_deadline) AS nearest_deadline,
         CAST(median(days_to_appeal_deadline) AS DOUBLE) AS median_days_to_deadline
  FROM o
  GROUP BY payer, recommended_action, evidence_on_file, is_overturnable
  ORDER BY expected_recovery_amount DESC, open_at_risk_amount DESC, payer, recommended_action, evidence_on_file
"""

OVERTURNABLE_DENIALS_DDL = """\
CREATE OR REPLACE FUNCTION {catalog}.{schema}.overturnable_denials(
  payer_filter  STRING DEFAULT NULL COMMENT 'Optional payer, matched case-insensitively: @PAYERS@. NULL means all payers.',
  action_filter STRING DEFAULT NULL COMMENT 'Optional recommended action: appeal_with_authorization, appeal_with_clinical_notes, appeal_with_timely_filing_proof or submit_corrected_claim. NULL means all four.',
  max_rows      INT DEFAULT 50 COMMENT 'Maximum lines to return, highest expected recovery first. NULL means 50.'
)
RETURNS TABLE(
  claim_ref STRING COMMENT 'Pseudonymized claim reference: ID- and 12 hex characters unless the reader belongs to the PHI-reader account group.',
  line_number INT COMMENT 'Line number within the claim.',
  payer STRING COMMENT 'Payer of the line.',
  plan_type STRING COMMENT 'PPO, HMO or EPO.',
  service_line STRING COMMENT 'Service line of the line.',
  procedure STRING COMMENT 'CPT or HCPCS code with a short label.',
  carc_label STRING COMMENT 'Group code, CARC and description of the initial denial.',
  rarc_code STRING COMMENT 'RARC paired with the denial; NULL when none.',
  denial_date DATE COMMENT 'First remit date, when the denial arrived.',
  appeal_deadline DATE COMMENT 'Last day to appeal or send the corrected claim.',
  days_to_deadline INT COMMENT 'Days from the feed clock to the deadline.',
  recommended_action STRING COMMENT 'Recommended next step.',
  evidence_on_file STRING COMMENT 'Documentation on file for the appeal; none when there is none.',
  denied_billed_amount DECIMAL(12,2) COMMENT 'Gross billed charges on the line, USD.',
  open_at_risk_amount DECIMAL(12,2) COMMENT 'Expected payment still at risk, USD.',
  historical_success_rate_pct DOUBLE COMMENT 'Success rate used for the expected recovery, percent (as in overturn_opportunity_summary).',
  expected_recovery_amount DOUBLE COMMENT 'open_at_risk_amount times the success rate, USD.'
)
COMMENT 'TRUSTED: certified worklist of open initial denials that can still be overturned or corrected: an appeal or corrected-claim action before its deadline, highest expected recovery first, then the nearest deadline. Reads the PHI-safe secure view, so claim references are pseudonymized for readers outside the PHI group. Answers questions like: Which open @PAYER@ denials should we work first? Which open denials can we appeal with the authorization on file? Which corrected claims are due soonest?'
RETURN
  WITH p AS (
    SELECT @PF:payer_filter@ AS pf, @PF:action_filter@ AS af, coalesce(max_rows, 50) AS cap
  ),
@RATES:fact_claim_line_secure@,
  o AS (
    SELECT f.claim_ref, f.line_number, f.payer, f.plan_type, f.service_line, f.procedure, f.carc_label,
           f.rarc_code, f.first_remit_date, f.appeal_deadline, f.days_to_appeal_deadline, f.recommended_action,
           f.evidence_on_file, f.denied_billed_amount, f.open_at_risk_amount,
           @RATE@ AS rate
    FROM {catalog}.{schema}.fact_claim_line_secure f CROSS JOIN p
    @RATE_JOINS@
    WHERE f.is_open_denial AND f.recommended_action IN (@ACTIONS@) AND f.days_to_appeal_deadline >= 0
      AND (p.pf IS NULL OR lower(f.payer) = p.pf) AND (p.af IS NULL OR lower(f.recommended_action) = p.af)
  ),
  ranked AS (
    SELECT o.*, CAST(o.open_at_risk_amount AS DOUBLE) * o.rate AS expected,
           ROW_NUMBER() OVER (ORDER BY CAST(o.open_at_risk_amount AS DOUBLE) * o.rate DESC, o.appeal_deadline,
                              o.claim_ref, o.line_number) AS rn
    FROM o
  )
  SELECT ranked.claim_ref, CAST(ranked.line_number AS INT) AS line_number, ranked.payer, ranked.plan_type,
         ranked.service_line, ranked.procedure, ranked.carc_label, ranked.rarc_code,
         ranked.first_remit_date AS denial_date, ranked.appeal_deadline,
         CAST(ranked.days_to_appeal_deadline AS INT) AS days_to_deadline, ranked.recommended_action,
         ranked.evidence_on_file, ranked.denied_billed_amount, ranked.open_at_risk_amount,
         ROUND(100.0 * ranked.rate, 1) AS historical_success_rate_pct,
         ROUND(ranked.expected, 2) AS expected_recovery_amount
  FROM ranked CROSS JOIN p
  WHERE ranked.rn <= p.cap
  ORDER BY ranked.rn
"""


def _fill(template: str) -> str:
    """Resolve the @TOKENS@ of a function template (import time only)."""
    out = template.replace("@PAYERS@", PAYER_NAMES_TEXT)
    out = out.replace("@PAYER@", SAMPLE_PAYER)
    out = out.replace("@ACTIONS@", _ACTIONS_SQL)
    out = out.replace("@RATE_JOINS@", _RATE_JOINS)
    out = out.replace("@RATE_BASIS@", _RATE_BASIS_SQL)
    out = out.replace("@RATE@", _RATE_SQL)
    out = re.sub(r"@RATES:(\w+)@", lambda m: _rate_ctes(m.group(1)), out)
    out = re.sub(r"@PF:(\w+)@", lambda m: _optional_text(m.group(1)), out)
    if "@" in out:
        raise ValueError(f"unfilled token in {out[:80]!r}")
    return out


# (name, ddl template) in creation order. overturnable_denials reads
# fact_claim_line_secure, which reader_statements creates first.
# The name avoids "trusted" on purpose, as create_semantic_layer.py's
# GENIE_FUNCTIONS does: CodeQL's sensitive-name heuristic reads it as a secret,
# and these names are printed as step labels (scripts/_warehouse_sql.py).
DENIALS_FUNCTIONS: tuple[tuple[str, str], ...] = (
    ("denial_change_drivers", _fill(DENIAL_CHANGE_DRIVERS_DDL)),
    ("denial_rca", _fill(DENIAL_RCA_DDL)),
    ("emerging_denial_shifts", _fill(EMERGING_DENIAL_SHIFTS_DDL)),
    ("overturn_opportunity_summary", _fill(OVERTURN_OPPORTUNITY_SUMMARY_DDL)),
    ("overturnable_denials", _fill(OVERTURNABLE_DENIALS_DDL)),
)
FUNCTION_NAMES = tuple(name for name, _ddl in DENIALS_FUNCTIONS)
FUNCTION_DDL = dict(DENIALS_FUNCTIONS)

GRANT_EXECUTE_TMPL = (
    "GRANT EXECUTE ON FUNCTION {catalog}.{schema}.{fn} TO `account users`"
)

_PARAM_LINE = re.compile(
    r"^  (\w+) +(STRING|INT)(?: DEFAULT (NULL|'\w*'|\d+))? COMMENT '[^']*',?$"
)
_RETURN_LINE = re.compile(r"^  (\w+) ([A-Z]+(?:\(\d+,\d+\))?) COMMENT '[^']*',?$")


def function_params(ddl: str) -> list[tuple[str, str, str | None]]:
    """[(name, type, DEFAULT text or None)] of a function template."""
    head = ddl.split("(\n", 1)[1].split("\n)\nRETURNS TABLE(", 1)[0]
    out = []
    for line in head.splitlines():
        m = _PARAM_LINE.match(line)
        if not m:
            raise ValueError(f"unparsed parameter line {line!r}")
        out.append((m.group(1), m.group(2), m.group(3)))
    return out


def function_returns(ddl: str) -> list[tuple[str, str]]:
    """[(column, type)] of a function template RETURNS TABLE(...)."""
    body = ddl.split("\nRETURNS TABLE(\n", 1)[1].split("\n)\nCOMMENT '", 1)[0]
    out = []
    for line in body.splitlines():
        m = _RETURN_LINE.match(line)
        if not m:
            raise ValueError(f"unparsed return line {line!r}")
        out.append((m.group(1), m.group(2)))
    return out


def function_body(ddl: str) -> str:
    """The query after RETURN (WITH ... SELECT ... ORDER BY ...)."""
    return ddl.split("\nRETURN\n", 1)[1]


def sql_literal(value, sql_type: str) -> str:
    """A parameter value as a SQL literal; text with a quote or backslash is refused."""
    if value is None:
        return f"CAST(NULL AS {sql_type})"
    if sql_type == "INT":
        if isinstance(value, bool) or not isinstance(value, int):
            raise ValueError(f"INT parameter needs an int, got {value!r}")
        return str(value)
    if not isinstance(value, str) or re.search(r"['\\\n]", value):
        raise ValueError(f"STRING parameter refused: {value!r}")
    return f"'{value}'"


def inline_call(name: str, catalog: str, schema: str, *args) -> str:
    """The body of `name` as a plain query, each parameter replaced by its literal.

    Positional arguments as in a call; omitted trailing ones take their
    DEFAULT. This is the read-only SELECT the preview read and the DuckDB
    tests run: no function needs to exist.
    """
    ddl = FUNCTION_DDL[name].format(
        catalog=_check_identifier("catalog", catalog),
        schema=_check_identifier("schema", schema),
    )
    params = function_params(FUNCTION_DDL[name])
    if len(args) > len(params):
        raise ValueError(f"{name} takes {len(params)} arguments, got {len(args)}")
    body = function_body(ddl)
    for i, (param, sql_type, default) in enumerate(params):
        if i < len(args):
            literal = sql_literal(args[i], sql_type)
        elif default is None:
            raise ValueError(f"{name}: {param} has no default")
        elif default == "NULL":
            literal = f"CAST(NULL AS {sql_type})"
        else:
            literal = default
        body = re.sub(rf"(?<![\w.']){param}(?![\w'])", literal, body)
    return body


def function_statements(catalog: str, schema: str) -> list[tuple[str, str]]:
    """[(label, statement)]: each trusted function's CREATE, then its EXECUTE grant.

    The labels are the CD log lines: CREATE OR REPLACE FUNCTION <name>,
    then GRANT EXECUTE ON <name> TO account users.
    """
    fmt = dict(
        catalog=_check_identifier("catalog", catalog),
        schema=_check_identifier("schema", schema),
    )
    out: list[tuple[str, str]] = []
    for name, ddl in DENIALS_FUNCTIONS:
        out.append((f"CREATE OR REPLACE FUNCTION {name}", ddl.format(**fmt)))
        out.append(
            (
                f"GRANT EXECUTE ON {name} TO account users",
                GRANT_EXECUTE_TMPL.format(fn=name, **fmt),
            )
        )
    return out
