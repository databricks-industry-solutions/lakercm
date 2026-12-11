-- =============================================================================
-- Denials feed, silver: silver_claim_lines
-- =============================================================================
-- The 837 side, one row per claim line: the claim header and line attributes,
-- codes, units, the billed and expected amounts, the prior-authorization
-- requirement and status, the documentation inventory and the policy behind a
-- planted denial. Plus the practice-management system's own events on the
-- line: the second submission (frequency 7 = corrected claim, 1 = rebill after
-- an eligibility or COB fix) and the patient-accounting action that closes a
-- denial without payment (void, write_off, transfer_to_patient).
--
-- This column set is the input boundary of the denials gold layer: a
-- later source (EHR encounters) produces these columns with its own
-- source_system, and gold doesn't change.
--
-- The expectations fail the update, so gold is trusted: a payer outside the
-- payer profile, a code outside the closed world (corpus integrity's
-- ref_cpt_hcpcs and ref_icd10_cm), or a submission dated before the service.
-- =============================================================================

CREATE OR REFRESH MATERIALIZED VIEW silver_claim_lines (
  CONSTRAINT payer_known EXPECT (payer_known) ON VIOLATION FAIL UPDATE,
  CONSTRAINT cpt_known EXPECT (cpt_known) ON VIOLATION FAIL UPDATE,
  CONSTRAINT primary_dx_known EXPECT (primary_dx_known) ON VIOLATION FAIL UPDATE,
  CONSTRAINT billed_positive EXPECT (billed_amount > 0) ON VIOLATION FAIL UPDATE,
  CONSTRAINT submitted_after_service
    EXPECT (first_submit_date IS NULL OR first_submit_date >= service_date) ON VIOLATION FAIL UPDATE,
  CONSTRAINT resubmitted_after_submit
    EXPECT (second_submit_date IS NULL OR second_submit_date > first_submit_date) ON VIOLATION FAIL UPDATE,
  CONSTRAINT action_dated
    EXPECT ((ar_action IS NULL) = (ar_action_date IS NULL)) ON VIOLATION FAIL UPDATE
)
COMMENT 'SYNTHETIC. The 837 side of the denials feed: one row per claim line (claim_id, line_number), with the payer and plan, codes, units, billed and expected amounts, the prior-authorization status, the documentation on file, the second submission (corrected claim or rebill) and the provider-side closing action, as of the feed clock. Read by the denials gold layer; never granted.'
TBLPROPERTIES (
  'quality' = 'silver',
  'pipelines.autoOptimize.managed' = 'true'
)
AS
SELECT
  b.claim_id,
  b.line_number,
  b.patient_token,
  b.encounter_id,
  b.source_system,
  b.is_synthetic,
  b.as_of_date,
  b.feed_version,
  b.payer_id,
  b.payer,
  b.plan_id,
  b.plan_type,
  b.plan_name,
  b.department,
  b.service_line,
  b.place_of_service_code,
  b.provider_key,
  b.rendering_provider,
  b.cpt_code,
  b.modifiers,
  b.units,
  b.primary_dx_code,
  b.service_date,
  b.first_submit_date,
  b.billed_amount,
  b.expected_allowed_amount,
  b.expected_patient_resp_amount,
  b.expected_payment_amount,
  b.contractual_adjustment_amount,
  b.prior_auth_required,
  b.prior_auth_status,
  b.auth_on_file,
  b.clinical_notes_on_file,
  b.necessity_supported,
  b.timely_filing_proof_on_file,
  b.policy_id,
  b.second_submit_date,
  b.second_frequency_code,
  b.ar_action,
  b.ar_action_date,
  pp.payer_id IS NOT NULL AS payer_known,
  cpt.code IS NOT NULL AS cpt_known,
  icd.code IS NOT NULL AS primary_dx_known
FROM bronze_remit_feed_synth b
LEFT JOIN ${ref_catalog}.${ref_schema}.ref_claim_payer_profile pp ON pp.payer_id = b.payer_id AND pp.payer = b.payer
LEFT JOIN ${ref_catalog}.${ref_schema}.ref_cpt_hcpcs cpt ON cpt.code = b.cpt_code
LEFT JOIN ${ref_catalog}.${ref_schema}.ref_icd10_cm icd ON icd.code = b.primary_dx_code
