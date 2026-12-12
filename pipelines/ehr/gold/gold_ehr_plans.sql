-- =============================================================================
-- Gold Layer: synthetic EHR insurance plans
-- =============================================================================
-- One row per InsurancePlan. The rules every EHR gold table follows are in
-- gold_ehr_patients.sql.
-- =============================================================================

CREATE OR REFRESH MATERIALIZED VIEW gold_ehr_plans (
  plan_id STRING NOT NULL COMMENT 'Plan key: plan-<payer slug>-<ppo, hmo or epo>. Primary key.',
  payer_id STRING COMMENT 'The payer that offers it. FK gold_ehr_payers.payer_id.',
  plan_name STRING COMMENT 'Fictional plan name.',
  plan_type STRING COMMENT 'PPO, HMO or EPO.',
  last_updated TIMESTAMP COMMENT 'FHIR meta.lastUpdated of the newest InsurancePlan version, UTC.',
  source_batch_id STRING COMMENT 'Generator batch that wrote that version.',
  CONSTRAINT has_plan_id EXPECT (plan_id IS NOT NULL) ON VIOLATION DROP ROW,
  CONSTRAINT gold_ehr_plans_pk PRIMARY KEY (plan_id)
)
COMMENT 'Synthetic EHR insurance plans (test data, HTEST). Purpose: the plan dimension. Grain: one row per plan_id. Source: silver_ehr_insurance_plans. Refresh: each EHR pipeline update. Join keys: plan_id; payer_id. Sensitivity: fictional plans only. Never granted; readers use gold_ehr_plans_secure.'
TBLPROPERTIES ('quality' = 'gold')
AS
SELECT
  plan_id,
  payer_id,
  plan_name,
  plan_type,
  last_updated,
  source_batch_id
FROM silver_ehr_insurance_plans
