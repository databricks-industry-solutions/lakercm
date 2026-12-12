-- =============================================================================
-- Denials feed, silver: silver_remit_adjudications
-- =============================================================================
-- The 835 side: one row per adjudication pass of a claim line with a remit
-- dated before the clock. submission_seq 1 is the original claim; 2 is the
-- second submission (a corrected claim, frequency 7, or a rebill, frequency 1).
--
-- Amounts per pass balance the way an 835 line does:
--   billed = paid + patient_resp + contractual_adj + denied.
-- A paid pass pays the expected payment. A denied pass pays nothing: the
-- contractual adjustment stays, and the allowed amount is denied, except under
-- group PR (CO-119, CO-204 never occur; PR-119 and PR-204 do), where the
-- allowed amount is the patient's responsibility.
--
-- Reads bronze once: explode(sequence(1, 2)) makes the two candidate passes,
-- and the WHERE keeps the ones with a remit.
-- =============================================================================

CREATE OR REFRESH MATERIALIZED VIEW silver_remit_adjudications (
  CONSTRAINT carc_known EXPECT (carc_code IS NULL OR carc_known) ON VIOLATION FAIL UPDATE,
  CONSTRAINT rarc_known EXPECT (rarc_code IS NULL OR rarc_known) ON VIOLATION FAIL UPDATE,
  CONSTRAINT group_code_valid
    EXPECT (outcome = 'paid' OR group_code IN ('CO', 'PR', 'OA', 'PI')) ON VIOLATION FAIL UPDATE,
  CONSTRAINT denial_has_carc EXPECT ((outcome = 'denied') = (carc_code IS NOT NULL)) ON VIOLATION FAIL UPDATE,
  CONSTRAINT remit_balances
    EXPECT (abs(billed_amount - paid_amount - patient_resp_amount - contractual_adjustment_amount - denied_amount) < 0.01)
    ON VIOLATION FAIL UPDATE,
  CONSTRAINT dated_in_order
    EXPECT (remit_date >= submit_date AND submit_date >= service_date AND remit_date < as_of_date)
    ON VIOLATION FAIL UPDATE
)
COMMENT 'SYNTHETIC. The 835 side of the denials feed: one row per adjudication pass (claim_id, line_number, submission_seq) with a remit dated before the feed clock. submission_seq 1 = the original claim, 2 = the corrected claim (frequency 7) or rebill (frequency 1). Holds the outcome, group/CARC/RARC and the balanced amounts. Read by the denials gold layer; never granted.'
TBLPROPERTIES (
  'quality' = 'silver',
  'pipelines.autoOptimize.managed' = 'true'
)
AS
WITH
remit_passes AS (
  SELECT b.*, explode(sequence(1, 2)) AS submission_seq
  FROM bronze_remit_feed_synth b
),
remit_rows AS (
  SELECT
    p.claim_id,
    p.line_number,
    p.submission_seq,
    p.source_system,
    p.as_of_date,
    p.payer_id,
    p.payer,
    p.service_date,
    CASE p.submission_seq WHEN 1 THEN '1' ELSE p.second_frequency_code END AS claim_frequency_code,
    CASE p.submission_seq WHEN 1 THEN p.first_submit_date ELSE p.second_submit_date END AS submit_date,
    CASE p.submission_seq WHEN 1 THEN p.first_remit_date ELSE p.second_remit_date END AS remit_date,
    CASE p.submission_seq WHEN 1 THEN CASE WHEN p.carc_code IS NULL THEN 'paid' ELSE 'denied' END
         ELSE p.second_outcome END AS outcome,
    p.carc_code AS line_carc_code,
    p.group_code AS line_group_code,
    p.rarc_code AS line_rarc_code,
    p.billed_amount,
    p.expected_allowed_amount,
    p.expected_patient_resp_amount,
    p.expected_payment_amount,
    p.contractual_adjustment_amount
  FROM remit_passes p
),
remit_amounts AS (
  SELECT r.*,
    CASE WHEN r.outcome = 'denied' THEN r.line_group_code END AS group_code,
    CASE WHEN r.outcome = 'denied' THEN r.line_carc_code END AS carc_code,
    CASE WHEN r.outcome = 'denied' THEN r.line_rarc_code END AS rarc_code,
    CAST(CASE WHEN r.outcome = 'paid' THEN r.expected_payment_amount ELSE 0 END AS DECIMAL(12, 2)) AS paid_amount,
    CAST(CASE WHEN r.outcome = 'paid' THEN r.expected_patient_resp_amount
              WHEN r.line_group_code = 'PR' THEN r.expected_allowed_amount ELSE 0 END AS DECIMAL(12, 2))
      AS patient_resp_amount,
    CAST(CASE WHEN r.outcome = 'denied' AND r.line_group_code <> 'PR' THEN r.expected_allowed_amount ELSE 0 END
         AS DECIMAL(12, 2)) AS denied_amount
  FROM remit_rows r
  WHERE r.remit_date IS NOT NULL
)
SELECT
  a.claim_id,
  a.line_number,
  a.submission_seq,
  a.claim_frequency_code,
  a.source_system,
  a.as_of_date,
  a.payer_id,
  a.payer,
  a.service_date,
  a.submit_date,
  a.remit_date,
  a.outcome,
  a.group_code,
  a.carc_code,
  a.rarc_code,
  a.billed_amount,
  a.paid_amount,
  a.patient_resp_amount,
  a.contractual_adjustment_amount,
  a.denied_amount,
  c.code IS NOT NULL AS carc_known,
  x.code IS NOT NULL AS rarc_known
FROM remit_amounts a
LEFT JOIN ${ref_catalog}.${ref_schema}.ref_carc c ON c.code = a.carc_code
LEFT JOIN ${ref_catalog}.${ref_schema}.ref_rarc x ON x.code = a.rarc_code
