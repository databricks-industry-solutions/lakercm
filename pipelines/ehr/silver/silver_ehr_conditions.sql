-- =============================================================================
-- Silver Layer: synthetic EHR conditions
-- =============================================================================
-- One row per FHIR Condition, newest version. category is problem-list-item
-- for a chronic condition and encounter-diagnosis for an acute one. The code
-- keeps three columns: source_system and source_code as received, and
-- icd10_code only when the system is ICD-10-CM (a SNOMED-coded row keeps its
-- code in source_code and gets icd10_code NULL; the gold layer sets code_mapped
-- from it). The rules every EHR silver view follows are in
-- silver_ehr_patients.sql.
-- =============================================================================

CREATE OR REFRESH MATERIALIZED VIEW silver_ehr_conditions (
  CONSTRAINT has_patient EXPECT (patient_id IS NOT NULL),
  CONSTRAINT has_code EXPECT (source_code IS NOT NULL)
)
COMMENT 'Synthetic EHR conditions (test data, HTEST): one row per FHIR Condition, newest version. Grain: condition_id. Source: bronze_ehr_fhir. Refresh: each EHR pipeline update. icd10_code is NULL when the source system is not ICD-10-CM. Joins: patient_id, encounter_id. Never granted.'
TBLPROPERTIES ('quality' = 'silver')
AS
SELECT
  resource_id AS condition_id,
  nullif(regexp_extract(resource:subject.reference::string, '^Patient/(.+)$', 1), '') AS patient_id,
  nullif(regexp_extract(resource:encounter.reference::string, '^Encounter/(.+)$', 1), '') AS encounter_id,
  resource:code.coding[0].system::string AS source_system,
  resource:code.coding[0].code::string AS source_code,
  resource:code.coding[0].display::string AS source_display,
  CASE
    WHEN resource:code.coding[0].system::string = 'http://hl7.org/fhir/sid/icd-10-cm'
    THEN resource:code.coding[0].code::string
  END AS icd10_code,
  resource:category[0].coding[0].code::string AS category,
  resource:clinicalStatus.coding[0].code::string AS clinical_status,
  try_cast(resource:onsetDateTime::string AS DATE) AS onset_date,
  try_cast(resource:abatementDateTime::string AS DATE) AS abatement_date,
  try_cast(resource:recordedDate::string AS DATE) AS recorded_date,
  last_updated,
  batch_id AS source_batch_id,
  source_file
FROM bronze_ehr_fhir
WHERE resource_type = 'Condition'
QUALIFY row_number() OVER (
  PARTITION BY resource_id ORDER BY last_updated DESC, ingested_at DESC, source_file DESC
) = 1
