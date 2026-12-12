-- =============================================================================
-- Silver Layer: synthetic EHR encounter diagnoses
-- =============================================================================
-- One row per entry of Encounter.diagnosis on each encounter's NEWEST version:
-- the billing diagnoses in rank order (rank 1 is the primary; at most 12, the
-- 837 HI limit). The code itself is on the Condition the entry points at, so
-- The gold layer joins condition_id to silver_ehr_conditions for dx_codes.
--
-- variant_explode (DBR 15.3+) needs the comma-LATERAL form here: a CROSS JOIN
-- would read as a table named LATERAL to test_pipeline_sql.py's read check.
-- The rules every EHR silver view follows are in silver_ehr_patients.sql.
-- =============================================================================

CREATE OR REFRESH MATERIALIZED VIEW silver_ehr_encounter_diagnoses (
  CONSTRAINT has_condition EXPECT (condition_id IS NOT NULL),
  CONSTRAINT has_rank EXPECT (diagnosis_rank IS NOT NULL)
)
COMMENT 'Synthetic EHR encounter diagnoses (test data, HTEST): one row per Encounter.diagnosis entry of the newest encounter version. Grain: (encounter_id, diagnosis_rank). Source: bronze_ehr_fhir. Refresh: each EHR pipeline update. Joins: encounter_id to silver_ehr_encounters, condition_id to silver_ehr_conditions. Never granted.'
TBLPROPERTIES ('quality' = 'silver')
AS
WITH latest AS (
  SELECT resource_id, resource, last_updated, batch_id, source_file
  FROM bronze_ehr_fhir
  WHERE resource_type = 'Encounter'
  QUALIFY row_number() OVER (
    PARTITION BY resource_id ORDER BY last_updated DESC, ingested_at DESC, source_file DESC
  ) = 1
)
SELECT
  e.resource_id AS encounter_id,
  nullif(regexp_extract(e.resource:subject.reference::string, '^Patient/(.+)$', 1), '') AS patient_id,
  d.value:rank::int AS diagnosis_rank,
  nullif(regexp_extract(d.value:condition.reference::string, '^Condition/(.+)$', 1), '') AS condition_id,
  d.value:use.coding[0].code::string AS diagnosis_use,
  e.last_updated,
  e.batch_id AS source_batch_id,
  e.source_file
FROM latest e, LATERAL variant_explode(e.resource:diagnosis) AS d
