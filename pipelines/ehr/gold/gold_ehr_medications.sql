-- =============================================================================
-- Gold Layer: synthetic EHR medication orders
-- =============================================================================
-- One row per MedicationRequest, mapped to the closed RxNorm set (ref_rxnorm).
-- authored_on is the order day in America/New_York, like service_date. The
-- rules every EHR gold table follows are in gold_ehr_patients.sql.
-- =============================================================================

CREATE OR REFRESH MATERIALIZED VIEW gold_ehr_medications (
  medication_request_id STRING NOT NULL COMMENT 'Medication order key: med- plus 12 hex. Primary key.',
  patient_id STRING NOT NULL COMMENT 'FK gold_ehr_patients.patient_id.',
  encounter_id STRING COMMENT 'Encounter that ordered it. FK gold_ehr_encounters.encounter_id.',
  rxnorm_code STRING COMMENT 'RxCUI when the source system is RxNorm, else NULL. Joins ref_rxnorm.rxcui.',
  medication_name STRING COMMENT 'ref_rxnorm.name (the RxNorm SCD name); the source display when the code is not in the set.',
  drug_class STRING COMMENT 'ref_rxnorm.drug_class, for example NSAID, statin or ACE inhibitor.',
  reason_icd10_code STRING COMMENT 'The ICD-10-CM indication.',
  prescriber_id STRING COMMENT 'FK gold_ehr_providers.provider_id.',
  status STRING COMMENT 'active, completed or stopped.',
  authored_on DATE COMMENT 'Order day (America/New_York).',
  start_date DATE COMMENT 'First day of the dispense validity period.',
  end_date DATE COMMENT 'Last day of the dispense validity period.',
  last_updated TIMESTAMP COMMENT 'FHIR meta.lastUpdated of the newest MedicationRequest version, UTC.',
  source_batch_id STRING COMMENT 'Generator batch that wrote that version.',
  CONSTRAINT has_medication_request_id EXPECT (medication_request_id IS NOT NULL) ON VIOLATION DROP ROW,
  CONSTRAINT has_patient_id EXPECT (patient_id IS NOT NULL) ON VIOLATION DROP ROW,
  CONSTRAINT gold_ehr_medications_pk PRIMARY KEY (medication_request_id)
)
CLUSTER BY (patient_id)
COMMENT 'Synthetic EHR medication orders (test data, HTEST). Purpose: prescriptions in the closed RxNorm set, for conservative-therapy and RCA evidence. Grain: one row per medication_request_id. Source: silver_ehr_medication_requests, ref_rxnorm. Refresh: each EHR pipeline update. Join keys: medication_request_id; patient_id, encounter_id, prescriber_id; rxnorm_code to ref_rxnorm.rxcui. Sensitivity: synthetic clinical data, never granted; readers use gold_ehr_medications_secure.'
TBLPROPERTIES ('quality' = 'gold')
AS
SELECT
  m.medication_request_id,
  m.patient_id,
  m.encounter_id,
  m.rxnorm_code,
  coalesce(r.name, m.source_display) AS medication_name,
  r.drug_class,
  m.reason_icd10_code,
  m.prescriber_id,
  m.status,
  to_date(from_utc_timestamp(m.authored_ts, 'America/New_York')) AS authored_on,
  m.start_date,
  m.end_date,
  m.last_updated,
  m.source_batch_id
FROM silver_ehr_medication_requests m
LEFT JOIN ${ref_catalog}.${ref_schema}.ref_rxnorm r ON r.rxcui = m.rxnorm_code
