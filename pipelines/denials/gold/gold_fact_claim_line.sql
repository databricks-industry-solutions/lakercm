-- =============================================================================
-- Denials feed, gold: fact_claim_line
-- =============================================================================
-- The analytics fact, one row per claim line: the line, its first
-- adjudication (the initial denial), its resolution as of the clock, the RCA
-- attributes and the money. Built only from the three silver contracts and the
-- reference tables, so a second source feeding silver needs no change here.
--
-- Resolution, first match wins: no first remit = pending_adjudication; paid
-- on the first pass = paid_first_pass; then voided_duplicate (the provider's
-- void), paid_after_correction (a paid second pass), overturned_on_appeal,
-- written_off, transferred_to_patient (the provider's closing actions),
-- open_appeal (a filed level is undecided), open_correction (a second
-- submission without its remit) and open_denial.
--
-- Money invariants, enforced below so a violation fails the update:
--   paid_first_pass: billed = paid + expected_patient_resp + contractual_adj;
--   an initially denied line, except a voided duplicate:
--     recovered + written_off + transferred_to_patient + open_at_risk
--     = expected_payment, with exactly one of the four non-zero.
-- A duplicate (CO-18) puts no revenue at risk: denied_expected_amount is 0.
--
-- Base table: never granted to readers. fact_claim_line_secure is
-- the reader object (claim_ref masked; no patient_token, encounter_id or
-- provider_key).
-- =============================================================================

CREATE OR REFRESH MATERIALIZED VIEW fact_claim_line (
  CONSTRAINT status_valid EXPECT (final_status IN ('paid_first_pass', 'paid_after_correction', 'overturned_on_appeal',
    'written_off', 'transferred_to_patient', 'voided_duplicate', 'open_denial', 'open_correction', 'open_appeal',
    'pending_adjudication')) ON VIOLATION FAIL UPDATE,
  CONSTRAINT paid_balances EXPECT (final_status <> 'paid_first_pass'
    OR abs(billed_amount - paid_amount - expected_patient_resp_amount - contractual_adjustment_amount) < 0.01)
    ON VIOLATION FAIL UPDATE,
  CONSTRAINT denial_balances EXPECT (NOT is_initially_denied OR final_status = 'voided_duplicate'
    OR abs(recovered_amount + written_off_amount + transferred_to_patient_amount + open_at_risk_amount
           - expected_payment_amount) < 0.01) ON VIOLATION FAIL UPDATE,
  CONSTRAINT resolved_before_clock EXPECT (resolution_date IS NULL OR resolution_date < as_of_date)
    ON VIOLATION FAIL UPDATE
)
COMMENT 'SYNTHETIC. Denials analytics fact: one row per claim line (claim_id, line_number) of the synthetic 835-style feed for five fictional payers, from 2025-10-01 to the day before the feed clock (as_of_date). Holds the payer and plan, service line and procedure, the first adjudication (initial denial with group/CARC/RARC and its root cause), the resolution as of the clock, the documentation on file and the money (DECIMAL(12,2) USD). The time axis is the first remit date (remit_month). Base table: never granted; readers use fact_claim_line_secure.'
TBLPROPERTIES (
  'quality' = 'gold',
  'pipelines.autoOptimize.managed' = 'true'
)
AS
WITH
line_remits AS (
  SELECT claim_id, line_number,
    max(CASE WHEN submission_seq = 1 THEN remit_date END) AS first_remit_date,
    max(CASE WHEN submission_seq = 1 THEN group_code END) AS group_code,
    max(CASE WHEN submission_seq = 1 THEN carc_code END) AS carc_code,
    max(CASE WHEN submission_seq = 1 THEN rarc_code END) AS rarc_code,
    max(CASE WHEN submission_seq = 2 THEN remit_date END) AS second_remit_date,
    max(CASE WHEN submission_seq = 2 THEN outcome END) AS second_outcome
  FROM silver_remit_adjudications
  GROUP BY claim_id, line_number
),
line_appeals AS (
  SELECT claim_id, line_number, count(*) AS appeal_levels,
    max(CASE WHEN appeal_outcome = 'overturned' THEN decision_date END) AS overturned_date,
    max(CASE WHEN appeal_outcome = 'pending' THEN 1 ELSE 0 END) AS pending_appeals
  FROM silver_denial_appeals
  GROUP BY claim_id, line_number
),
line_base AS (
  SELECT l.*, r.first_remit_date, r.group_code, r.carc_code, r.rarc_code, r.second_remit_date, r.second_outcome,
    coalesce(a.appeal_levels, 0) AS appeal_levels, a.overturned_date, coalesce(a.pending_appeals, 0) AS pending_appeals
  FROM silver_claim_lines l
  LEFT JOIN line_remits r ON r.claim_id = l.claim_id AND r.line_number = l.line_number
  LEFT JOIN line_appeals a ON a.claim_id = l.claim_id AND a.line_number = l.line_number
),
line_status AS (
  SELECT b.*,
    CASE
      WHEN b.first_remit_date IS NULL THEN 'pending_adjudication'
      WHEN b.carc_code IS NULL THEN 'paid_first_pass'
      WHEN b.ar_action = 'void' THEN 'voided_duplicate'
      WHEN b.second_outcome = 'paid' THEN 'paid_after_correction'
      WHEN b.overturned_date IS NOT NULL THEN 'overturned_on_appeal'
      WHEN b.ar_action = 'write_off' THEN 'written_off'
      WHEN b.ar_action = 'transfer_to_patient' THEN 'transferred_to_patient'
      WHEN b.pending_appeals > 0 THEN 'open_appeal'
      WHEN b.second_submit_date IS NOT NULL AND b.second_remit_date IS NULL THEN 'open_correction'
      ELSE 'open_denial'
    END AS final_status
  FROM line_base b
),
line_ref AS (
  SELECT s.*,
    carc.description AS carc_description,
    carc.denial_category,
    rca.root_cause_group,
    rca.cycle_stage,
    rca.controllability,
    rca.default_action,
    rarc.description AS rarc_description,
    cpt.description AS cpt_description,
    sl.procedure_label AS procedure,
    icd.description AS primary_dx_description,
    pos.description AS place_of_service,
    pol.citation_label AS policy_citation,
    tm.appeal_window_days,
    tm.corrected_claim_window_days
  FROM line_status s
  LEFT JOIN ${ref_catalog}.${ref_schema}.ref_carc carc ON carc.code = s.carc_code
  LEFT JOIN ${ref_catalog}.${ref_schema}.ref_carc_rca rca ON rca.carc_code = s.carc_code
  LEFT JOIN ${ref_catalog}.${ref_schema}.ref_rarc rarc ON rarc.code = s.rarc_code
  LEFT JOIN ${ref_catalog}.${ref_schema}.ref_cpt_hcpcs cpt ON cpt.code = s.cpt_code
  LEFT JOIN ${ref_catalog}.${ref_schema}.ref_cpt_service_line sl ON sl.cpt_code = s.cpt_code
  LEFT JOIN ${ref_catalog}.${ref_schema}.ref_icd10_cm icd ON icd.code = s.primary_dx_code
  LEFT JOIN ${ref_catalog}.${ref_schema}.ref_place_of_service pos ON pos.pos_code = s.place_of_service_code
  LEFT JOIN ${ref_catalog}.${ref_schema}.ref_payer_policy pol ON pol.policy_id = s.policy_id AND s.carc_code IS NOT NULL
  LEFT JOIN ${ref_catalog}.${ref_schema}.ref_payer_claim_terms tm ON tm.payer_id = s.payer_id
),
line_resolution AS (
  SELECT r.*,
    r.carc_code IS NOT NULL AS is_initially_denied,
    r.final_status IN ('open_denial', 'open_correction', 'open_appeal') AS is_open,
    CASE r.final_status
      WHEN 'paid_first_pass' THEN r.first_remit_date
      WHEN 'voided_duplicate' THEN r.ar_action_date
      WHEN 'paid_after_correction' THEN r.second_remit_date
      WHEN 'overturned_on_appeal' THEN r.overturned_date
      WHEN 'written_off' THEN r.ar_action_date
      WHEN 'transferred_to_patient' THEN r.ar_action_date
    END AS resolution_date,
    CASE WHEN r.carc_code IS NULL OR r.final_status = 'voided_duplicate' THEN NULL
         WHEN r.default_action IN ('submit_corrected_claim', 'verify_eligibility_and_rebill')
           THEN date_add(r.first_remit_date, r.corrected_claim_window_days)
         WHEN r.default_action LIKE 'appeal_with_%' THEN date_add(r.first_remit_date, r.appeal_window_days)
    END AS appeal_deadline,
    CAST(CASE WHEN r.final_status IN ('paid_first_pass', 'paid_after_correction', 'overturned_on_appeal')
              THEN r.expected_payment_amount ELSE 0 END AS DECIMAL(12, 2)) AS paid_amount,
    CAST(CASE WHEN r.final_status IN ('paid_after_correction', 'overturned_on_appeal')
              THEN r.expected_payment_amount ELSE 0 END AS DECIMAL(12, 2)) AS recovered_amount,
    CAST(CASE WHEN r.final_status = 'written_off' THEN r.expected_payment_amount ELSE 0 END AS DECIMAL(12, 2))
      AS written_off_amount,
    CAST(CASE WHEN r.final_status = 'transferred_to_patient' THEN r.expected_payment_amount ELSE 0 END
         AS DECIMAL(12, 2)) AS transferred_to_patient_amount,
    CAST(CASE WHEN r.final_status IN ('open_denial', 'open_correction', 'open_appeal')
              THEN r.expected_payment_amount ELSE 0 END AS DECIMAL(12, 2)) AS open_at_risk_amount
  FROM line_ref r
)
SELECT
  claim_id,
  line_number,
  patient_token,
  encounter_id,
  source_system,
  is_synthetic,
  as_of_date,
  feed_version,
  payer,
  payer_id,
  plan_id,
  plan_type,
  plan_name,
  department,
  service_line,
  place_of_service_code,
  place_of_service,
  provider_key,
  rendering_provider,
  cpt_code,
  cpt_description,
  procedure,
  modifiers,
  units,
  primary_dx_code,
  primary_dx_description,
  CAST(count(*) OVER (PARTITION BY claim_id) AS INT) AS claim_line_count,
  service_date,
  CAST(date_trunc('MONTH', service_date) AS DATE) AS service_month,
  first_submit_date,
  datediff(first_submit_date, service_date) AS submission_lag_days,
  first_remit_date,
  CAST(date_trunc('WEEK', first_remit_date) AS DATE) AS remit_week,
  CAST(date_trunc('MONTH', first_remit_date) AS DATE) AS remit_month,
  CASE WHEN first_remit_date IS NOT NULL
       THEN concat(CAST(year(first_remit_date) AS STRING), '-Q', CAST(quarter(first_remit_date) AS STRING)) END
    AS remit_quarter,
  year(first_remit_date) AS remit_year,
  datediff(first_remit_date, first_submit_date) AS adjudication_lag_days,
  first_remit_date IS NOT NULL AS is_adjudicated,
  billed_amount,
  expected_allowed_amount,
  expected_patient_resp_amount,
  expected_payment_amount,
  paid_amount,
  contractual_adjustment_amount,
  CASE WHEN first_remit_date IS NULL THEN 'pending' WHEN carc_code IS NULL THEN 'paid' ELSE 'denied' END
    AS initial_outcome,
  is_initially_denied,
  group_code,
  carc_code,
  carc_description,
  CASE WHEN carc_code IS NOT NULL THEN concat(group_code, '-', carc_code, ' ', carc_description) END AS carc_label,
  rarc_code,
  rarc_description,
  denial_category,
  root_cause_group,
  cycle_stage,
  controllability,
  CAST(CASE WHEN is_initially_denied THEN billed_amount ELSE 0 END AS DECIMAL(12, 2)) AS denied_billed_amount,
  CAST(CASE WHEN is_initially_denied AND carc_code <> '18' THEN expected_payment_amount ELSE 0 END AS DECIMAL(12, 2))
    AS denied_expected_amount,
  prior_auth_required,
  prior_auth_status,
  auth_on_file,
  clinical_notes_on_file,
  necessity_supported,
  timely_filing_proof_on_file,
  CASE WHEN is_initially_denied THEN policy_id END AS policy_id,
  policy_citation,
  final_status,
  CASE
    WHEN final_status IN ('pending_adjudication', 'paid_first_pass', 'open_denial') THEN 'none'
    WHEN final_status = 'voided_duplicate' THEN 'void'
    WHEN final_status IN ('paid_after_correction', 'open_correction')
      THEN CASE WHEN second_frequency_code = '1' THEN 'rebill' ELSE 'corrected_claim' END
    WHEN final_status IN ('overturned_on_appeal', 'open_appeal') THEN 'appeal'
    WHEN final_status = 'written_off' THEN 'write_off'
    WHEN final_status = 'transferred_to_patient' THEN 'patient'
  END AS resolution_path,
  coalesce(second_frequency_code = '7', FALSE) AS corrected_claim_submitted,
  appeal_levels > 0 AS appeal_filed,
  CAST(appeal_levels AS INT) AS appeal_levels,
  resolution_date,
  datediff(resolution_date, first_remit_date) AS days_to_resolve,
  recovered_amount,
  written_off_amount,
  transferred_to_patient_amount,
  open_at_risk_amount,
  final_status IN ('paid_after_correction', 'overturned_on_appeal') AS is_recovered,
  final_status = 'written_off' AS is_written_off,
  is_open AS is_open_denial,
  appeal_deadline,
  CASE WHEN is_open THEN datediff(appeal_deadline, as_of_date) END AS days_to_appeal_deadline,
  CASE WHEN carc_code IS NULL THEN 'none'
       WHEN carc_code = '197' AND NOT auth_on_file THEN 'request_retro_authorization'
       WHEN carc_code = '29' AND NOT timely_filing_proof_on_file THEN 'write_off'
       ELSE default_action END AS recommended_action,
  CASE WHEN carc_code = '197' AND auth_on_file THEN 'approved authorization'
       WHEN carc_code IN ('50', '55', '151', '252') AND clinical_notes_on_file THEN 'signed clinical notes'
       WHEN carc_code = '29' AND timely_filing_proof_on_file THEN 'clearinghouse acceptance report'
       ELSE 'none' END AS evidence_on_file,
  min(CASE WHEN final_status = 'paid_first_pass' THEN 1 ELSE 0 END) OVER (PARTITION BY claim_id) = 1
    AS claim_first_pass_paid
FROM line_resolution
