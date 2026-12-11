-- =============================================================================
-- Gold Layer: synthetic EHR observations
-- =============================================================================
-- One row per Observation (vital signs, labs, social history), mapped to the
-- closed LOINC set (ref_loinc), with the CPT panel each lab is billed under.
-- The rules every EHR gold table follows are in gold_ehr_patients.sql.
-- =============================================================================

CREATE OR REFRESH MATERIALIZED VIEW gold_ehr_observations (
  observation_id STRING NOT NULL COMMENT 'Observation key: obs- plus 12 hex. Primary key.',
  patient_id STRING NOT NULL COMMENT 'FK gold_ehr_patients.patient_id.',
  encounter_id STRING COMMENT 'FK gold_ehr_encounters.encounter_id.',
  loinc_code STRING COMMENT 'LOINC code when the source system is LOINC, else NULL. Joins ref_loinc.code.',
  description STRING COMMENT 'ref_loinc.description; the source display when the code is not in the set.',
  category STRING COMMENT 'vital-signs, laboratory or social-history.',
  value_numeric DOUBLE COMMENT 'Numeric result.',
  value_text STRING COMMENT 'Text result (social history).',
  unit STRING COMMENT 'UCUM unit.',
  reference_low DOUBLE COMMENT 'Low end of the reference range.',
  reference_high DOUBLE COMMENT 'High end of the reference range.',
  interpretation STRING COMMENT 'N, H or L.',
  effective_ts TIMESTAMP COMMENT 'When it was observed, UTC. Readers get effective_date.',
  panel_cpt_code STRING COMMENT 'The billed panel from ref_loinc: 80053, 80061, 83036 or 85025; NULL for vitals.',
  last_updated TIMESTAMP COMMENT 'FHIR meta.lastUpdated of the newest Observation version, UTC.',
  source_batch_id STRING COMMENT 'Generator batch that wrote that version.',
  CONSTRAINT has_observation_id EXPECT (observation_id IS NOT NULL) ON VIOLATION DROP ROW,
  CONSTRAINT has_patient_id EXPECT (patient_id IS NOT NULL) ON VIOLATION DROP ROW,
  CONSTRAINT gold_ehr_observations_pk PRIMARY KEY (observation_id)
)
CLUSTER BY (patient_id, loinc_code)
COMMENT 'Synthetic EHR observations (test data, HTEST). Purpose: vitals and lab results in the closed LOINC set. Grain: one row per observation_id. Source: silver_ehr_observations, ref_loinc. Refresh: each EHR pipeline update. Join keys: observation_id; patient_id, encounter_id; loinc_code to ref_loinc.code; panel_cpt_code to ref_cpt_hcpcs.code. Sensitivity: synthetic clinical data, never granted; readers use gold_ehr_observations_secure.'
TBLPROPERTIES ('quality' = 'gold')
AS
SELECT
  o.observation_id,
  o.patient_id,
  o.encounter_id,
  o.loinc_code,
  coalesce(r.description, o.source_display) AS description,
  o.category,
  o.value_numeric,
  o.value_text,
  o.unit,
  o.reference_low,
  o.reference_high,
  o.interpretation,
  o.effective_ts,
  r.panel_cpt_code,
  o.last_updated,
  o.source_batch_id
FROM silver_ehr_observations o
LEFT JOIN ${ref_catalog}.${ref_schema}.ref_loinc r ON r.code = o.loinc_code
