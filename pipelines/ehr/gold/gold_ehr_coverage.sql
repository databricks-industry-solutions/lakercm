-- =============================================================================
-- Gold Layer: synthetic EHR coverage
-- =============================================================================
-- One row per Coverage, with member_key: the digest of the member ID, written
-- EXACTLY as gold_extraction_labels.sql writes patient_key, so the two join
-- (a test reads both expressions). The rules every EHR gold table follows are
-- in gold_ehr_patients.sql.
-- =============================================================================

CREATE OR REFRESH MATERIALIZED VIEW gold_ehr_coverage (
  coverage_id STRING NOT NULL COMMENT 'Coverage key: cov- plus 12 hex. Primary key.',
  patient_id STRING NOT NULL COMMENT 'The covered patient. FK gold_ehr_patients.patient_id.',
  payer_id STRING NOT NULL COMMENT 'FK gold_ehr_payers.payer_id.',
  plan_id STRING NOT NULL COMMENT 'FK gold_ehr_plans.plan_id.',
  member_id STRING COMMENT 'Raw synthetic member ID (payer prefix plus 9 digits). Masked in gold_ehr_coverage_secure.',
  member_key STRING COMMENT 'substr(sha2(normalized member_id), 1, 16): equals gold_extraction_labels.patient_key for the same member. Pseudonymization, not de-identification; in no secure view.',
  relationship STRING COMMENT 'Subscriber relationship: self in v1.',
  coverage_order INT COMMENT '1 = primary (the only order in v1).',
  status STRING COMMENT 'active, or cancelled once the coverage has ended.',
  start_date DATE COMMENT 'First covered day.',
  end_date DATE COMMENT 'Last covered day; NULL means open-ended.',
  last_updated TIMESTAMP COMMENT 'FHIR meta.lastUpdated of the newest Coverage version, UTC.',
  source_batch_id STRING COMMENT 'Generator batch that wrote that version.',
  CONSTRAINT has_coverage_id EXPECT (coverage_id IS NOT NULL) ON VIOLATION DROP ROW,
  CONSTRAINT has_patient_id EXPECT (patient_id IS NOT NULL) ON VIOLATION DROP ROW,
  CONSTRAINT has_payer_id EXPECT (payer_id IS NOT NULL) ON VIOLATION DROP ROW,
  CONSTRAINT has_plan_id EXPECT (plan_id IS NOT NULL) ON VIOLATION DROP ROW,
  CONSTRAINT gold_ehr_coverage_pk PRIMARY KEY (coverage_id)
)
CLUSTER BY (patient_id)
COMMENT 'Synthetic EHR coverage (test data, HTEST). Purpose: which payer and plan covered a patient when. Grain: one row per coverage_id. Source: silver_ehr_coverage. Refresh: each EHR pipeline update. Join keys: coverage_id; patient_id, payer_id, plan_id; member_key to gold_extraction_labels.patient_key. Sensitivity: raw synthetic member IDs and their digest, never granted; readers use gold_ehr_coverage_secure.'
TBLPROPERTIES ('quality' = 'gold')
AS
SELECT
  coverage_id,
  patient_id,
  payer_id,
  plan_id,
  member_id,
  substr(sha2(upper(regexp_replace(trim(member_id), '[^A-Za-z0-9]', '')), 256), 1, 16) AS member_key,
  relationship,
  coverage_order,
  status,
  start_date,
  end_date,
  last_updated,
  source_batch_id
FROM silver_ehr_coverage
