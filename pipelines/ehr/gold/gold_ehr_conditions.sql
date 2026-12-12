-- =============================================================================
-- Gold Layer: synthetic EHR conditions
-- =============================================================================
-- One row per Condition, mapped to the closed ICD-10-CM terminology
-- (ref_icd10_cm). A code from another system (SNOMED, say) keeps its source
-- columns and gets icd10_code NULL and code_mapped false. The rules every EHR
-- gold table follows are in gold_ehr_patients.sql.
-- =============================================================================

CREATE OR REFRESH MATERIALIZED VIEW gold_ehr_conditions (
  condition_id STRING NOT NULL COMMENT 'Condition key: cond- plus 12 hex. Primary key.',
  patient_id STRING NOT NULL COMMENT 'FK gold_ehr_patients.patient_id.',
  encounter_id STRING COMMENT 'Encounter where it was recorded. FK gold_ehr_encounters.encounter_id.',
  icd10_code STRING COMMENT 'Dotted ICD-10-CM code when the source system is ICD-10-CM, else NULL. Joins ref_icd10_cm.code.',
  description STRING COMMENT 'ref_icd10_cm.description; the source display when the code is not in the terminology.',
  icd10_category STRING COMMENT 'ref_icd10_cm.category (chapter or body-system grouping).',
  is_billable BOOLEAN COMMENT 'ref_icd10_cm.is_billable.',
  is_chronic BOOLEAN COMMENT 'True for a problem-list item (FHIR category problem-list-item).',
  clinical_status STRING COMMENT 'active or resolved.',
  onset_date DATE COMMENT 'Onset day.',
  abatement_date DATE COMMENT 'Day it resolved; NULL while active.',
  recorded_date DATE COMMENT 'Day it was recorded.',
  source_system STRING COMMENT 'Code system as received.',
  source_code STRING COMMENT 'Code as received.',
  code_mapped BOOLEAN COMMENT 'True when icd10_code is in the closed terminology (ref_icd10_cm).',
  last_updated TIMESTAMP COMMENT 'FHIR meta.lastUpdated of the newest Condition version, UTC.',
  source_batch_id STRING COMMENT 'Generator batch that wrote that version.',
  CONSTRAINT has_condition_id EXPECT (condition_id IS NOT NULL) ON VIOLATION DROP ROW,
  CONSTRAINT has_patient_id EXPECT (patient_id IS NOT NULL) ON VIOLATION DROP ROW,
  CONSTRAINT gold_ehr_conditions_pk PRIMARY KEY (condition_id)
)
CLUSTER BY (patient_id)
COMMENT 'Synthetic EHR conditions (test data, HTEST). Purpose: diagnoses and problem-list items in the closed ICD-10-CM terminology. Grain: one row per condition_id. Source: silver_ehr_conditions, ref_icd10_cm. Refresh: each EHR pipeline update. Join keys: condition_id; patient_id, encounter_id; icd10_code to ref_icd10_cm.code. Sensitivity: synthetic clinical data, never granted; readers use gold_ehr_conditions_secure.'
TBLPROPERTIES ('quality' = 'gold')
AS
SELECT
  c.condition_id,
  c.patient_id,
  c.encounter_id,
  c.icd10_code,
  coalesce(r.description, c.source_display) AS description,
  r.category AS icd10_category,
  r.is_billable,
  coalesce(c.category = 'problem-list-item', false) AS is_chronic,
  c.clinical_status,
  c.onset_date,
  c.abatement_date,
  c.recorded_date,
  c.source_system,
  c.source_code,
  r.code IS NOT NULL AS code_mapped,
  c.last_updated,
  c.source_batch_id
FROM silver_ehr_conditions c
LEFT JOIN ${ref_catalog}.${ref_schema}.ref_icd10_cm r ON r.code = c.icd10_code
