-- =============================================================================
-- Silver Layer: synthetic EHR encounters
-- =============================================================================
-- One row per FHIR Encounter, newest version. Columns and their sources:
-- class (v3 ActCode AMB, EMER or IMP); type[0] (LakeRCM's encounter
-- class: wellness, ambulatory, outpatient, urgentcare, emergency or inpatient);
-- type[1] (the visit CPT/HCPCS code, when there is one); serviceType.text
-- (service line); reasonCode (ICD-10-CM); participant[0].individual (the
-- rendering practitioner); serviceProvider (the facility). The ranked billing
-- diagnoses are one row each in silver_ehr_encounter_diagnoses. The rules
-- every EHR silver view follows are in silver_ehr_patients.sql.
-- =============================================================================

CREATE OR REFRESH MATERIALIZED VIEW silver_ehr_encounters (
  CONSTRAINT has_patient EXPECT (patient_id IS NOT NULL),
  CONSTRAINT has_start EXPECT (start_ts IS NOT NULL),
  CONSTRAINT ends_after_start EXPECT (end_ts IS NULL OR end_ts >= start_ts),
  CONSTRAINT known_class EXPECT (encounter_class IS NOT NULL)
)
COMMENT 'Synthetic EHR encounters (test data, HTEST): one row per FHIR Encounter, newest version. Grain: encounter_id. Source: bronze_ehr_fhir. Refresh: each EHR pipeline update. Joins: patient_id, episode_id, provider_id, organization_id; diagnoses in silver_ehr_encounter_diagnoses. Times are UTC. Never granted.'
TBLPROPERTIES ('quality' = 'silver')
AS
SELECT
  resource_id AS encounter_id,
  nullif(regexp_extract(resource:subject.reference::string, '^Patient/(.+)$', 1), '') AS patient_id,
  nullif(
    regexp_extract(resource:episodeOfCare[0].reference::string, '^EpisodeOfCare/(.+)$', 1), ''
  ) AS episode_id,
  nullif(
    regexp_extract(resource:participant[0].individual.reference::string, '^Practitioner/(.+)$', 1), ''
  ) AS provider_id,
  nullif(
    regexp_extract(resource:serviceProvider.reference::string, '^Organization/(.+)$', 1), ''
  ) AS organization_id,
  CASE
    WHEN resource:type[0].coding[0].system::string = 'https://example.org/lakercm/fhir/CodeSystem/encounter-class'
    THEN resource:type[0].coding[0].code::string
  END AS encounter_class,
  resource:class.system::string AS fhir_class_system,
  resource:class.code::string AS fhir_class_code,
  resource:type[1].coding[0].system::string AS visit_source_system,
  resource:type[1].coding[0].code::string AS visit_source_code,
  CASE
    WHEN resource:type[1].coding[0].system::string IN (
      'http://www.ama-assn.org/go/cpt', 'urn:oid:2.16.840.1.113883.6.285'
    )
    THEN resource:type[1].coding[0].code::string
  END AS visit_cpt_code,
  resource:serviceType.text::string AS service_line,
  try_to_timestamp(resource:period.start::string) AS start_ts,
  try_to_timestamp(resource:period.end::string) AS end_ts,
  resource:status::string AS status,
  resource:reasonCode[0].coding[0].system::string AS reason_source_system,
  resource:reasonCode[0].coding[0].code::string AS reason_source_code,
  CASE
    WHEN resource:reasonCode[0].coding[0].system::string = 'http://hl7.org/fhir/sid/icd-10-cm'
    THEN resource:reasonCode[0].coding[0].code::string
  END AS reason_code,
  last_updated,
  batch_id AS source_batch_id,
  source_file
FROM bronze_ehr_fhir
WHERE resource_type = 'Encounter'
QUALIFY row_number() OVER (
  PARTITION BY resource_id ORDER BY last_updated DESC, ingested_at DESC, source_file DESC
) = 1
