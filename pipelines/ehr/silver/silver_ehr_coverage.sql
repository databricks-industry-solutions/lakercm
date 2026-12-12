-- =============================================================================
-- Silver Layer: synthetic EHR coverage
-- =============================================================================
-- One row per FHIR Coverage, newest version: a patient's member id with one
-- fictional payer and plan over a period. An earlier coverage that ended
-- (status cancelled, period.end set) stays: the gold layer picks the coverage in force
-- on each encounter's service date, and a planted coverage gap has none. The
-- rules every EHR silver view follows are in silver_ehr_patients.sql.
-- =============================================================================

CREATE OR REFRESH MATERIALIZED VIEW silver_ehr_coverage (
  CONSTRAINT has_patient EXPECT (patient_id IS NOT NULL),
  CONSTRAINT has_payer EXPECT (payer_id IS NOT NULL),
  CONSTRAINT has_plan EXPECT (plan_id IS NOT NULL),
  CONSTRAINT has_member_id EXPECT (member_id IS NOT NULL),
  CONSTRAINT has_start EXPECT (start_date IS NOT NULL)
)
COMMENT 'Synthetic EHR coverage (test data, HTEST): one row per FHIR Coverage, newest version. Grain: coverage_id. Source: bronze_ehr_fhir. Refresh: each EHR pipeline update. Joins: patient_id, payer_id (silver_ehr_organizations), plan_id (silver_ehr_insurance_plans). Raw synthetic member_id: never granted.'
TBLPROPERTIES ('quality' = 'silver')
AS
SELECT
  resource_id AS coverage_id,
  nullif(regexp_extract(resource:beneficiary.reference::string, '^Patient/(.+)$', 1), '') AS patient_id,
  nullif(regexp_extract(resource:payor[0].reference::string, '^Organization/(.+)$', 1), '') AS payer_id,
  CASE
    WHEN resource:class[0].type.coding[0].code::string = 'plan'
    THEN resource:class[0].value::string
  END AS plan_id,
  resource:class[0].name::string AS plan_name,
  CASE
    WHEN resource:identifier[0].system::string = 'https://example.org/lakercm/fhir/identifier/member-id'
    THEN resource:identifier[0].value::string
  END AS member_id,
  resource:subscriberId::string AS subscriber_id,
  resource:relationship.coding[0].code::string AS relationship,
  resource:['order']::int AS coverage_order,
  resource:status::string AS status,
  try_cast(resource:period.start::string AS DATE) AS start_date,
  try_cast(resource:period.end::string AS DATE) AS end_date,
  last_updated,
  batch_id AS source_batch_id,
  source_file
FROM bronze_ehr_fhir
WHERE resource_type = 'Coverage'
QUALIFY row_number() OVER (
  PARTITION BY resource_id ORDER BY last_updated DESC, ingested_at DESC, source_file DESC
) = 1
