-- =============================================================================
-- Silver Layer: synthetic EHR insurance plans
-- =============================================================================
-- One row per FHIR InsurancePlan, newest version: the 15 fictional plans (ids
-- plan-<payer slug>-<type>, from claims_reference_content.PLAN_ROWS), each
-- owned by a payer Organization. The rules every EHR silver view follows are
-- in silver_ehr_patients.sql.
-- =============================================================================

CREATE OR REFRESH MATERIALIZED VIEW silver_ehr_insurance_plans (
  CONSTRAINT has_payer EXPECT (payer_id IS NOT NULL),
  CONSTRAINT known_plan_type EXPECT (plan_type IN ('PPO', 'HMO', 'EPO'))
)
COMMENT 'Synthetic EHR insurance plans (test data, HTEST): one row per FHIR InsurancePlan, newest version. Grain: plan_id. Source: bronze_ehr_fhir. Refresh: each EHR pipeline update. Joins: payer_id to silver_ehr_organizations. Never granted.'
TBLPROPERTIES ('quality' = 'silver')
AS
SELECT
  resource_id AS plan_id,
  resource:name::string AS plan_name,
  CASE
    WHEN resource:type[0].coding[0].system::string = 'https://example.org/lakercm/fhir/CodeSystem/plan-type'
    THEN resource:type[0].coding[0].code::string
  END AS plan_type,
  nullif(
    regexp_extract(resource:ownedBy.reference::string, '^Organization/(.+)$', 1), ''
  ) AS payer_id,
  resource:status::string AS status,
  last_updated,
  batch_id AS source_batch_id,
  source_file
FROM bronze_ehr_fhir
WHERE resource_type = 'InsurancePlan'
QUALIFY row_number() OVER (
  PARTITION BY resource_id ORDER BY last_updated DESC, ingested_at DESC, source_file DESC
) = 1
