-- =============================================================================
-- Silver Layer: synthetic EHR patients
-- =============================================================================
-- One row per FHIR Patient: typed columns, newest version per id (an increment
-- may re-emit a patient with a newer meta.lastUpdated). Every EHR silver view
-- follows the same rules:
--   * filter bronze_ehr_fhir by resource_type, extract with resource:path::type;
--   * QUALIFY the newest row per resource_id (last_updated, then ingested_at,
--     then source_file, so a tie still picks one row deterministically);
--   * a reference keeps only its id: regexp_extract(ref, '^<Type>/(.+)$', 1),
--     NULL when absent or of another type;
--   * an identifier or code is ours only when its system is: otherwise the
--     typed column is NULL and the as-received system and value stay visible.
-- An MV, not AUTO CDC: small tables, and the offline DuckDB harness can run it
-- (the repo's MV rationale, gold_claim_codes.sql). Never granted:
-- readers see gold_ehr_patients_secure.
-- =============================================================================

CREATE OR REFRESH MATERIALIZED VIEW silver_ehr_patients (
  CONSTRAINT has_mrn EXPECT (mrn IS NOT NULL),
  CONSTRAINT has_birth_date EXPECT (birth_date IS NOT NULL)
)
COMMENT 'Synthetic EHR patients (test data, HTEST): one row per FHIR Patient, newest version. Grain: patient_id. Source: bronze_ehr_fhir. Refresh: each EHR pipeline update. Raw synthetic identifiers (MRN, name, address): never granted.'
TBLPROPERTIES ('quality' = 'silver')
AS
SELECT
  resource_id AS patient_id,
  CASE
    WHEN resource:identifier[0].system::string = 'https://example.org/lakercm/fhir/identifier/mrn'
    THEN resource:identifier[0].value::string
  END AS mrn,
  resource:name[0].given[0]::string AS given_name,
  resource:name[0].family::string AS family_name,
  resource:gender::string AS sex,
  try_cast(resource:birthDate::string AS DATE) AS birth_date,
  try_cast(resource:deceasedDateTime::string AS DATE) AS deceased_date,
  resource:address[0].line[0]::string AS address_line,
  resource:address[0].city::string AS city,
  resource:address[0].state::string AS state,
  resource:address[0].postalCode::string AS postal_code,
  nullif(
    regexp_extract(resource:generalPractitioner[0].reference::string, '^Practitioner/(.+)$', 1), ''
  ) AS pcp_provider_id,
  last_updated,
  batch_id AS source_batch_id,
  source_file
FROM bronze_ehr_fhir
WHERE resource_type = 'Patient'
QUALIFY row_number() OVER (
  PARTITION BY resource_id ORDER BY last_updated DESC, ingested_at DESC, source_file DESC
) = 1
