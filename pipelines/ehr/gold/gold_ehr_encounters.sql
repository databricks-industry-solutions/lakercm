-- =============================================================================
-- Gold Layer: synthetic EHR encounters
-- =============================================================================
-- One row per encounter, with what billing needs:
--   * service_date: the start, in America/New_York, as a DATE;
--   * dx_codes: the billing diagnoses in rank order (up to 12, the 837 HI
--     limit), ICD-10-CM only; primary_dx_code is the first of them;
--   * coverage at service: the primary coverage in force on service_date
--     (start_date <= service_date <= end_date, end_date NULL = open). NULL in a
--     planted coverage gap; member_key comes from that coverage;
--   * billable: finished with at least one procedure; total_charge and
--     procedure_count from gold_ehr_procedures;
--   * claim_id: the encounter original claim. This is the ONLY
--     place the formula is written (contract item (d)): readers join
--     ehr_claim_identity_secure on encounter_id and never rebuild it, and
--     scripts/tests/test_ehrgen.py reads it from here to check claim_id_for.
-- The rules every EHR gold table follows are in gold_ehr_patients.sql.
-- =============================================================================

CREATE OR REFRESH MATERIALIZED VIEW gold_ehr_encounters (
  encounter_id STRING NOT NULL COMMENT 'Encounter key: enc- plus 12 hex. Primary key.',
  patient_id STRING NOT NULL COMMENT 'FK gold_ehr_patients.patient_id.',
  episode_id STRING COMMENT 'Care pathway or episode (FHIR EpisodeOfCare). Equals synthetic_document_manifest.episode_key for EHR-sourced documents.',
  provider_id STRING COMMENT 'Rendering practitioner. FK gold_ehr_providers.provider_id.',
  provider_npi STRING COMMENT 'Fictional NPI of the rendering practitioner, denormalized (a provider identifier, not a patient one).',
  organization_id STRING COMMENT 'Facility. FK gold_ehr_organizations.organization_id.',
  encounter_class STRING COMMENT 'wellness, ambulatory, outpatient, urgentcare, emergency or inpatient (Synthea vocabulary).',
  fhir_class_code STRING COMMENT 'FHIR v3 ActCode: AMB, EMER or IMP.',
  service_line STRING COMMENT 'Encounter service line, in the department vocabulary: equals ref_cpt_service_line.department (Primary Care, Emergency, Imaging, Laboratory, Cardiology, Gastroenterology, Orthopedics, Physical Therapy, Ambulance), not the finer ref_cpt_service_line.service_line. Per-code departments come from ref_cpt_service_line on gold_ehr_procedures.cpt_hcpcs_code.',
  visit_cpt_code STRING COMMENT 'E&M or wellness visit code, when there is one.',
  start_ts TIMESTAMP COMMENT 'Start, UTC. Not in the secure view (service_date and los_days carry it).',
  end_ts TIMESTAMP COMMENT 'End, UTC. Not in the secure view.',
  service_date DATE COMMENT 'Day of service: the start in America/New_York.',
  los_days INT COMMENT 'Inpatient length of stay in days; 0 otherwise.',
  status STRING COMMENT 'finished.',
  reason_code STRING COMMENT 'Reason for visit, ICD-10-CM (closed set).',
  reason_description STRING COMMENT 'ref_icd10_cm.description of reason_code.',
  primary_dx_code STRING COMMENT 'The rank-1 billing diagnosis (the first of dx_codes).',
  dx_codes ARRAY<STRING> COMMENT 'Billing diagnoses in rank order, ICD-10-CM, up to 12 (the 837 HI limit).',
  coverage_id STRING COMMENT 'Primary coverage in force on service_date. NULL in a coverage gap. FK gold_ehr_coverage.coverage_id.',
  payer_id STRING COMMENT 'That coverage payer. FK gold_ehr_payers.payer_id.',
  plan_id STRING COMMENT 'That coverage plan. FK gold_ehr_plans.plan_id.',
  member_key STRING COMMENT 'That coverage member_key (joins gold_extraction_labels.patient_key). Pseudonymization; in no secure view.',
  billable BOOLEAN COMMENT 'Finished with at least one procedure.',
  claim_id STRING COMMENT 'Original claim number of a billable encounter: CLM- plus 12 hex of sha2(encounter_id #1); NULL when not billable. Printed on EOB and denial documents. Readers get claim_ref (masked) from the secure views.',
  total_charge DECIMAL(12,2) COMMENT 'Sum of the encounter gold_ehr_procedures.charge_amount; 0.00 when it has none.',
  procedure_count INT COMMENT 'Number of gold_ehr_procedures rows.',
  last_updated TIMESTAMP COMMENT 'FHIR meta.lastUpdated of the newest Encounter version, UTC.',
  source_batch_id STRING COMMENT 'Generator batch that wrote that version.',
  CONSTRAINT has_encounter_id EXPECT (encounter_id IS NOT NULL) ON VIOLATION DROP ROW,
  CONSTRAINT has_patient_id EXPECT (patient_id IS NOT NULL) ON VIOLATION DROP ROW,
  CONSTRAINT gold_ehr_encounters_pk PRIMARY KEY (encounter_id)
)
CLUSTER BY (patient_id, service_date)
COMMENT 'Synthetic EHR encounters (test data, HTEST). Purpose: the encounter fact with coverage at service, billing diagnoses, charges and the original claim number. Grain: one row per encounter_id. Source: silver_ehr_encounters, silver_ehr_encounter_diagnoses, silver_ehr_conditions, silver_ehr_practitioners, gold_ehr_coverage, gold_ehr_procedures, ref_icd10_cm. Refresh: each EHR pipeline update. Join keys: encounter_id; patient_id, episode_id, provider_id, organization_id, coverage_id, payer_id, plan_id; claim_id to gold_claim_codes.claim_id. Sensitivity: synthetic clinical data and member_key, never granted; readers use gold_ehr_encounters_secure and ehr_claim_identity_secure.'
TBLPROPERTIES ('quality' = 'gold')
AS
WITH enc AS (
  SELECT
    e.*,
    to_date(from_utc_timestamp(e.start_ts, 'America/New_York')) AS service_date
  FROM silver_ehr_encounters e
),
dx AS (
  SELECT
    d.encounter_id,
    transform(
      sort_array(
        collect_list(named_struct('diagnosis_rank', d.diagnosis_rank, 'icd10_code', c.icd10_code))
      ),
      x -> x.icd10_code
    ) AS codes
  FROM silver_ehr_encounter_diagnoses d
  JOIN silver_ehr_conditions c ON c.condition_id = d.condition_id
  WHERE d.diagnosis_use = 'billing' AND d.diagnosis_rank IS NOT NULL AND c.icd10_code IS NOT NULL
  GROUP BY d.encounter_id
),
charges AS (
  SELECT
    encounter_id,
    CAST(sum(charge_amount) AS DECIMAL(12,2)) AS total_charge,
    CAST(count(*) AS INT) AS procedure_count
  FROM gold_ehr_procedures
  GROUP BY encounter_id
),
at_service AS (
  SELECT e.encounter_id, c.coverage_id, c.payer_id, c.plan_id, c.member_key
  FROM enc e
  JOIN gold_ehr_coverage c
    ON c.patient_id = e.patient_id
    AND c.start_date <= e.service_date
    AND (c.end_date IS NULL OR c.end_date >= e.service_date)
    AND coalesce(c.coverage_order, 1) = 1
  QUALIFY row_number() OVER (
    PARTITION BY e.encounter_id ORDER BY c.start_date DESC, c.coverage_id
  ) = 1
),
billed AS (
  SELECT
    e.*,
    coalesce(e.status = 'finished' AND ch.procedure_count > 0, false) AS billable,
    coalesce(ch.total_charge, CAST(0 AS DECIMAL(12,2))) AS total_charge,
    coalesce(ch.procedure_count, 0) AS procedure_count
  FROM enc e
  LEFT JOIN charges ch ON ch.encounter_id = e.encounter_id
),
claimed AS (
  -- The claim id formula; test_ehrgen.py reads it from the lines below.
  SELECT
    *,
    CASE
      WHEN billable THEN concat('CLM-', upper(substr(sha2(concat(encounter_id, '#1'), 256), 1, 12)))
    END AS claim_id
  FROM billed
)
SELECT
  b.encounter_id,
  b.patient_id,
  b.episode_id,
  b.provider_id,
  v.npi AS provider_npi,
  b.organization_id,
  b.encounter_class,
  b.fhir_class_code,
  b.service_line,
  b.visit_cpt_code,
  b.start_ts,
  b.end_ts,
  b.service_date,
  CAST(
    CASE
      WHEN b.encounter_class = 'inpatient'
      THEN datediff(to_date(from_utc_timestamp(b.end_ts, 'America/New_York')), b.service_date)
      ELSE 0
    END AS INT
  ) AS los_days,
  b.status,
  b.reason_code,
  r.description AS reason_description,
  element_at(dx.codes, 1) AS primary_dx_code,
  slice(dx.codes, 1, 12) AS dx_codes,
  s.coverage_id,
  s.payer_id,
  s.plan_id,
  s.member_key,
  b.billable,
  b.claim_id,
  b.total_charge,
  b.procedure_count,
  b.last_updated,
  b.source_batch_id
FROM claimed b
LEFT JOIN dx ON dx.encounter_id = b.encounter_id
LEFT JOIN at_service s ON s.encounter_id = b.encounter_id
LEFT JOIN silver_ehr_practitioners v ON v.provider_id = b.provider_id
LEFT JOIN ${ref_catalog}.${ref_schema}.ref_icd10_cm r ON r.code = b.reason_code
