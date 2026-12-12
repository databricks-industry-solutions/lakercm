-- =============================================================================
-- Silver Layer: synthetic EHR medication requests
-- =============================================================================
-- One row per FHIR MedicationRequest, newest version: chronic medications
-- started at diagnosis and renewed at follow-ups, and short acute courses. The
-- supply period is dispenseRequest.validityPeriod. rxnorm_code is set only
-- when the system is RxNorm. The rules every EHR silver view follows are in
-- silver_ehr_patients.sql.
-- =============================================================================

CREATE OR REFRESH MATERIALIZED VIEW silver_ehr_medication_requests (
  CONSTRAINT has_patient EXPECT (patient_id IS NOT NULL),
  CONSTRAINT has_code EXPECT (source_code IS NOT NULL)
)
COMMENT 'Synthetic EHR medication requests (test data, HTEST): one row per FHIR MedicationRequest, newest version. Grain: medication_request_id. Source: bronze_ehr_fhir. Refresh: each EHR pipeline update. rxnorm_code is NULL when the source system is not RxNorm. Joins: patient_id, encounter_id, prescriber_id. Never granted.'
TBLPROPERTIES ('quality' = 'silver')
AS
SELECT
  resource_id AS medication_request_id,
  nullif(regexp_extract(resource:subject.reference::string, '^Patient/(.+)$', 1), '') AS patient_id,
  nullif(regexp_extract(resource:encounter.reference::string, '^Encounter/(.+)$', 1), '') AS encounter_id,
  resource:medicationCodeableConcept.coding[0].system::string AS source_system,
  resource:medicationCodeableConcept.coding[0].code::string AS source_code,
  resource:medicationCodeableConcept.coding[0].display::string AS source_display,
  CASE
    WHEN resource:medicationCodeableConcept.coding[0].system::string = 'http://www.nlm.nih.gov/research/umls/rxnorm'
    THEN resource:medicationCodeableConcept.coding[0].code::string
  END AS rxnorm_code,
  resource:reasonCode[0].coding[0].system::string AS reason_source_system,
  resource:reasonCode[0].coding[0].code::string AS reason_source_code,
  CASE
    WHEN resource:reasonCode[0].coding[0].system::string = 'http://hl7.org/fhir/sid/icd-10-cm'
    THEN resource:reasonCode[0].coding[0].code::string
  END AS reason_icd10_code,
  nullif(regexp_extract(resource:requester.reference::string, '^Practitioner/(.+)$', 1), '') AS prescriber_id,
  resource:status::string AS status,
  resource:intent::string AS intent,
  try_to_timestamp(resource:authoredOn::string) AS authored_ts,
  try_cast(resource:dispenseRequest.validityPeriod.start::string AS DATE) AS start_date,
  try_cast(resource:dispenseRequest.validityPeriod.end::string AS DATE) AS end_date,
  last_updated,
  batch_id AS source_batch_id,
  source_file
FROM bronze_ehr_fhir
WHERE resource_type = 'MedicationRequest'
QUALIFY row_number() OVER (
  PARTITION BY resource_id ORDER BY last_updated DESC, ingested_at DESC, source_file DESC
) = 1
