-- =============================================================================
-- Denials feed, gold: fact_denial_appeal
-- =============================================================================
-- One row per appeal level filed before the clock, with the line's payer,
-- plan type, service line, department, procedure, CARC and root cause
-- denormalized from fact_claim_line, so the appeal metric view
-- needs no join. Base table: never granted.
-- =============================================================================

CREATE OR REFRESH MATERIALIZED VIEW fact_denial_appeal (
  CONSTRAINT line_found EXPECT (payer IS NOT NULL) ON VIOLATION FAIL UPDATE,
  CONSTRAINT recovered_only_if_overturned
    EXPECT ((appeal_outcome = 'overturned') = (recovered_amount > 0)) ON VIOLATION FAIL UPDATE
)
COMMENT 'SYNTHETIC. Denials appeal fact: one row per appeal level (claim_id, line_number, appeal_level) filed before the feed clock, with the filed and decision dates, outcome (overturned, upheld, pending), evidence sent, the amounts appealed and recovered, and the line payer, plan type, service line, department, procedure, CARC and root cause. Base table: never granted.'
TBLPROPERTIES (
  'quality' = 'gold',
  'pipelines.autoOptimize.managed' = 'true'
)
AS
SELECT
  a.claim_id,
  a.line_number,
  a.appeal_level,
  a.source_system,
  a.as_of_date,
  a.filed_date,
  a.decision_date,
  a.appeal_outcome,
  a.evidence_type,
  a.appealed_amount,
  a.recovered_amount,
  datediff(a.decision_date, a.filed_date) AS days_to_decision,
  a.decision_date IS NOT NULL AS is_decided,
  CAST(date_trunc('MONTH', a.filed_date) AS DATE) AS filed_month,
  CAST(date_trunc('MONTH', a.decision_date) AS DATE) AS decision_month,
  CASE WHEN a.decision_date IS NOT NULL
       THEN concat(CAST(year(a.decision_date) AS STRING), '-Q', CAST(quarter(a.decision_date) AS STRING)) END
    AS decision_quarter,
  f.payer,
  f.payer_id,
  f.plan_type,
  f.service_line,
  f.department,
  f.procedure,
  f.carc_code,
  f.carc_label,
  f.root_cause_group
FROM silver_denial_appeals a
LEFT JOIN fact_claim_line f ON f.claim_id = a.claim_id AND f.line_number = a.line_number
