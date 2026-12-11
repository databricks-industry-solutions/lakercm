-- =============================================================================
-- Gold Layer: synthetic EHR patients
-- =============================================================================
-- One row per patient, with the current primary coverage's payer and plan.
-- Every EHR gold table follows the same rules:
--   * a MATERIALIZED VIEW over the silver_ehr_* views (and other gold_ehr_*
--     tables) in this pipeline, plus the seeded ref_* code sets;
--   * the full column list, typed as in 5.2, each with a COMMENT, and an
--     informational PRIMARY KEY (not enforced). Foreign keys are named in the
--     column COMMENTs ("FK gold_ehr_x.y"), not declared: a declared FK needs
--     its parent's key at create time, and this pipeline orders tables by what
--     they read, not by REFERENCES;
--   * every NOT NULL column (the key, and 5.2's NOT NULL foreign keys) also has
--     a DROP ROW expectation, so a NULL can never fail the write; a test
--     checks 0 dropped records;
--   * last_updated (FHIR meta.lastUpdated) and source_batch_id on every table;
--   * never granted: readers get gold_ehr_<x>_secure (create_governance_layer.py
--     with scripts/ehr_governance_sql.py).
-- The names and types here are a contract with the downstream layers:
-- append a column if needed, never rename or retype one without a decision.
-- =============================================================================

CREATE OR REFRESH MATERIALIZED VIEW gold_ehr_patients (
  patient_id STRING NOT NULL COMMENT 'Patient key: pt- plus 12 hex, a random surrogate. Primary key. Equals synthetic_document_manifest.patient_key for EHR-sourced documents.',
  mrn STRING COMMENT 'Synthetic medical record number (MRN plus 8 digits). Raw identifier: masked in gold_ehr_patients_secure.',
  given_name STRING COMMENT 'Synthetic given name (Faker). Masked in the secure view.',
  family_name STRING COMMENT 'Synthetic family name (Faker). Masked in the secure view.',
  birth_date DATE COMMENT 'Synthetic date of birth. Not in any secure view: readers get age_band.',
  birth_year INT COMMENT 'Year of birth_date. Not in any secure view.',
  sex STRING COMMENT 'FHIR administrative gender: female or male.',
  address_line STRING COMMENT 'Synthetic street address. Masked in the secure view.',
  city STRING COMMENT 'Synthetic city. Masked in the secure view.',
  state STRING COMMENT 'USPS two-letter state.',
  zip5 STRING COMMENT 'Five-digit ZIP code. Masked in the secure view.',
  zip3 STRING COMMENT 'First three digits of the ZIP code.',
  payer_id STRING COMMENT 'Payer of the coverage with the latest start_date (the current primary). FK gold_ehr_payers.payer_id.',
  plan_id STRING COMMENT 'Plan of that same coverage. FK gold_ehr_plans.plan_id.',
  pcp_provider_id STRING COMMENT 'Primary care provider. FK gold_ehr_providers.provider_id.',
  deceased_date DATE COMMENT 'Date of death; NULL in v1. Not in any secure view.',
  last_updated TIMESTAMP COMMENT 'FHIR meta.lastUpdated of the newest Patient version, UTC.',
  source_batch_id STRING COMMENT 'Generator batch that wrote that version (the fhir/<batch_id>/ folder).',
  CONSTRAINT has_patient_id EXPECT (patient_id IS NOT NULL) ON VIOLATION DROP ROW,
  CONSTRAINT gold_ehr_patients_pk PRIMARY KEY (patient_id)
)
CLUSTER BY (patient_id)
COMMENT 'Synthetic EHR patients (test data, HTEST). Purpose: the patient dimension for EHR analytics, denials and root-cause analysis. Grain: one row per patient_id. Source: silver_ehr_patients, silver_ehr_coverage. Refresh: each EHR pipeline update. Join keys: patient_id; payer_id, plan_id, pcp_provider_id. Sensitivity: synthetic identifiers (MRN, names, address, birth date), never granted; readers use gold_ehr_patients_secure.'
TBLPROPERTIES ('quality' = 'gold')
AS
WITH current_coverage AS (
  SELECT patient_id, payer_id, plan_id
  FROM silver_ehr_coverage
  WHERE patient_id IS NOT NULL
  QUALIFY row_number() OVER (
    PARTITION BY patient_id ORDER BY start_date DESC, coverage_order, coverage_id
  ) = 1
)
SELECT
  p.patient_id,
  p.mrn,
  p.given_name,
  p.family_name,
  p.birth_date,
  CAST(year(p.birth_date) AS INT) AS birth_year,
  p.sex,
  p.address_line,
  p.city,
  p.state,
  substr(p.postal_code, 1, 5) AS zip5,
  substr(p.postal_code, 1, 3) AS zip3,
  c.payer_id,
  c.plan_id,
  p.pcp_provider_id,
  p.deceased_date,
  p.last_updated,
  p.source_batch_id
FROM silver_ehr_patients p
LEFT JOIN current_coverage c ON c.patient_id = p.patient_id
