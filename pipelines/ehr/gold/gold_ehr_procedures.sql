-- =============================================================================
-- Gold Layer: synthetic EHR procedures
-- =============================================================================
-- One row per Procedure: the CPT/HCPCS code with its reference description
-- and category, billing units, laterality, and the charge from the synthetic
-- chargemaster (ref_charge_master.unit_charge x units). The rules every EHR
-- gold table follows are in gold_ehr_patients.sql.
-- =============================================================================

CREATE OR REFRESH MATERIALIZED VIEW gold_ehr_procedures (
  procedure_id STRING NOT NULL COMMENT 'Procedure key: proc- plus 12 hex. Primary key.',
  patient_id STRING NOT NULL COMMENT 'FK gold_ehr_patients.patient_id.',
  encounter_id STRING NOT NULL COMMENT 'FK gold_ehr_encounters.encounter_id.',
  cpt_hcpcs_code STRING COMMENT 'CPT or HCPCS code when the source system is CPT or HCPCS, else NULL. Joins ref_cpt_hcpcs.code, ref_charge_master.code and ref_cpt_service_line.cpt_code (the per-code department).',
  code_type STRING COMMENT 'CPT or HCPCS (ref_cpt_hcpcs.code_type).',
  description STRING COMMENT 'ref_cpt_hcpcs.description, a generic paraphrase (not the AMA descriptor).',
  category STRING COMMENT 'ref_cpt_hcpcs.category: E&M, Lab, Radiology, Procedure, Cardiology, Therapy, Drug, Immunization or Transport.',
  performed_ts TIMESTAMP COMMENT 'When it was performed, UTC. Readers get performed_date.',
  units INT COMMENT 'Billing units, at least 1 (97110 is 15-minute units; J-codes are dose units).',
  laterality STRING COMMENT 'left, right or bilateral from the body site, else NULL. Claims derive RT and LT modifiers from it.',
  reason_icd10_code STRING COMMENT 'The ICD-10-CM diagnosis that justifies it.',
  performer_id STRING COMMENT 'FK gold_ehr_providers.provider_id.',
  charge_amount DECIMAL(12,2) COMMENT 'Billed charge: ref_charge_master.unit_charge x units (a synthetic chargemaster, not any provider or payer price).',
  is_visit_code BOOLEAN COMMENT 'True for the encounter visit row (its E&M or wellness code).',
  status STRING COMMENT 'completed.',
  last_updated TIMESTAMP COMMENT 'FHIR meta.lastUpdated of the newest Procedure version, UTC.',
  source_batch_id STRING COMMENT 'Generator batch that wrote that version.',
  CONSTRAINT has_procedure_id EXPECT (procedure_id IS NOT NULL) ON VIOLATION DROP ROW,
  CONSTRAINT has_patient_id EXPECT (patient_id IS NOT NULL) ON VIOLATION DROP ROW,
  CONSTRAINT has_encounter_id EXPECT (encounter_id IS NOT NULL) ON VIOLATION DROP ROW,
  CONSTRAINT gold_ehr_procedures_pk PRIMARY KEY (procedure_id)
)
CLUSTER BY (encounter_id)
COMMENT 'Synthetic EHR procedures (test data, HTEST). Purpose: billed services with units, laterality and charges, for claim lines and denials root-cause analysis. Grain: one row per procedure_id. Source: silver_ehr_procedures, silver_ehr_encounters, ref_cpt_hcpcs, ref_charge_master. Refresh: each EHR pipeline update. Join keys: procedure_id; patient_id, encounter_id, performer_id; cpt_hcpcs_code to the ref code sets. Sensitivity: synthetic clinical data, never granted; readers use gold_ehr_procedures_secure.'
TBLPROPERTIES ('quality' = 'gold')
AS
SELECT
  p.procedure_id,
  p.patient_id,
  p.encounter_id,
  p.cpt_hcpcs_code,
  r.code_type,
  r.description,
  r.category,
  p.performed_ts,
  coalesce(p.units, 1) AS units,
  nullif(regexp_extract(lower(p.body_site), '^(left|right|bilateral)\\b', 1), '') AS laterality,
  p.reason_icd10_code,
  p.performer_id,
  CAST(m.unit_charge * coalesce(p.units, 1) AS DECIMAL(12,2)) AS charge_amount,
  coalesce(p.cpt_hcpcs_code = e.visit_cpt_code, false) AS is_visit_code,
  p.status,
  p.last_updated,
  p.source_batch_id
FROM silver_ehr_procedures p
LEFT JOIN silver_ehr_encounters e ON e.encounter_id = p.encounter_id
LEFT JOIN ${ref_catalog}.${ref_schema}.ref_cpt_hcpcs r ON r.code = p.cpt_hcpcs_code
LEFT JOIN ${ref_catalog}.${ref_schema}.ref_charge_master m ON m.code = p.cpt_hcpcs_code
