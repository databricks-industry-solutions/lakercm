-- =============================================================================
-- Silver Layer: synthetic EHR observations
-- =============================================================================
-- One row per FHIR Observation, newest version: vitals at every visit, labs
-- per panel, and smoking status as text. A numeric value is valueQuantity
-- (UCUM unit), a text one valueString. The reference range and the H/L/N flag
-- come with numeric labs only. loinc_code is set only when the system is
-- LOINC. The rules every EHR silver view follows are in
-- silver_ehr_patients.sql.
-- =============================================================================

CREATE OR REFRESH MATERIALIZED VIEW silver_ehr_observations (
  CONSTRAINT has_patient EXPECT (patient_id IS NOT NULL),
  CONSTRAINT has_code EXPECT (source_code IS NOT NULL),
  CONSTRAINT has_value EXPECT (value_numeric IS NOT NULL OR value_text IS NOT NULL)
)
COMMENT 'Synthetic EHR observations (test data, HTEST): one row per FHIR Observation, newest version. Grain: observation_id. Source: bronze_ehr_fhir. Refresh: each EHR pipeline update. loinc_code is NULL when the source system is not LOINC. Joins: patient_id, encounter_id. Never granted.'
TBLPROPERTIES ('quality' = 'silver')
AS
SELECT
  resource_id AS observation_id,
  nullif(regexp_extract(resource:subject.reference::string, '^Patient/(.+)$', 1), '') AS patient_id,
  nullif(regexp_extract(resource:encounter.reference::string, '^Encounter/(.+)$', 1), '') AS encounter_id,
  resource:code.coding[0].system::string AS source_system,
  resource:code.coding[0].code::string AS source_code,
  resource:code.coding[0].display::string AS source_display,
  CASE
    WHEN resource:code.coding[0].system::string = 'http://loinc.org'
    THEN resource:code.coding[0].code::string
  END AS loinc_code,
  resource:category[0].coding[0].code::string AS category,
  resource:valueQuantity.value::double AS value_numeric,
  resource:valueString::string AS value_text,
  resource:valueQuantity.code::string AS unit,
  resource:referenceRange[0].low.value::double AS reference_low,
  resource:referenceRange[0].high.value::double AS reference_high,
  resource:interpretation[0].coding[0].code::string AS interpretation,
  try_to_timestamp(resource:effectiveDateTime::string) AS effective_ts,
  resource:status::string AS status,
  last_updated,
  batch_id AS source_batch_id,
  source_file
FROM bronze_ehr_fhir
WHERE resource_type = 'Observation'
QUALIFY row_number() OVER (
  PARTITION BY resource_id ORDER BY last_updated DESC, ingested_at DESC, source_file DESC
) = 1
