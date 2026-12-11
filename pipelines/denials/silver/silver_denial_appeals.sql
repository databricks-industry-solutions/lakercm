-- =============================================================================
-- Denials feed, silver: silver_denial_appeals
-- =============================================================================
-- The appeal work queue: one row per appeal level filed before the clock.
-- decision_date is NULL and appeal_outcome is 'pending' until the payer's
-- decision is dated before the clock. Level 2 follows an upheld level 1 when
-- the evidence is on file (35%).
--
-- Reads bronze once: explode(sequence(1, 2)) makes the two candidate levels,
-- and the WHERE keeps the filed ones.
-- =============================================================================

CREATE OR REFRESH MATERIALIZED VIEW silver_denial_appeals (
  CONSTRAINT outcome_valid
    EXPECT (appeal_outcome IN ('overturned', 'upheld', 'pending')) ON VIOLATION FAIL UPDATE,
  CONSTRAINT decided_iff_dated
    EXPECT ((appeal_outcome = 'pending') = (decision_date IS NULL)) ON VIOLATION FAIL UPDATE,
  CONSTRAINT dated_in_order
    EXPECT (filed_date < as_of_date AND (decision_date IS NULL OR (decision_date > filed_date AND decision_date < as_of_date)))
    ON VIOLATION FAIL UPDATE
)
COMMENT 'SYNTHETIC. The denials appeal work queue: one row per appeal level (claim_id, line_number, appeal_level) filed before the feed clock, with the evidence sent, the amount appealed and recovered, and the decision (pending until dated). Read by the denials gold layer; never granted.'
TBLPROPERTIES (
  'quality' = 'silver',
  'pipelines.autoOptimize.managed' = 'true'
)
AS
WITH
appeal_levels AS (
  SELECT b.*, explode(sequence(1, 2)) AS appeal_level
  FROM bronze_remit_feed_synth b
  WHERE b.appeal1_filed_date IS NOT NULL
),
appeal_rows AS (
  SELECT
    a.claim_id,
    a.line_number,
    a.appeal_level,
    a.source_system,
    a.as_of_date,
    a.carc_code,
    CASE a.appeal_level WHEN 1 THEN a.appeal1_filed_date ELSE a.appeal2_filed_date END AS filed_date,
    CASE a.appeal_level WHEN 1 THEN a.appeal1_decision_date ELSE a.appeal2_decision_date END AS decision_date,
    CASE a.appeal_level WHEN 1 THEN a.appeal1_outcome ELSE a.appeal2_outcome END AS decided_outcome,
    CASE WHEN NOT a.has_evidence THEN 'none'
         WHEN a.carc_code = '197' THEN 'approved authorization'
         WHEN a.carc_code = '29' THEN 'clearinghouse acceptance report'
         ELSE 'signed clinical notes' END AS evidence_type,
    a.expected_payment_amount
  FROM appeal_levels a
)
SELECT
  r.claim_id,
  r.line_number,
  r.appeal_level,
  r.source_system,
  r.as_of_date,
  r.carc_code,
  r.filed_date,
  r.decision_date,
  coalesce(r.decided_outcome, 'pending') AS appeal_outcome,
  r.evidence_type,
  r.expected_payment_amount AS appealed_amount,
  CAST(CASE WHEN r.decided_outcome = 'overturned' THEN r.expected_payment_amount ELSE 0 END AS DECIMAL(12, 2))
    AS recovered_amount
FROM appeal_rows r
WHERE r.filed_date IS NOT NULL
