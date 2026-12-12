-- =============================================================================
-- Silver Layer: synthetic EHR episodes of care
-- =============================================================================
-- One row per FHIR EpisodeOfCare, newest version: a care pathway or episode
-- (its kind in type[0].text). Encounters point at it through episodeOfCare,
-- and synthetic_ehr_pathways (ground truth) keys pathway instances by it. The
-- rules every EHR silver view follows are in silver_ehr_patients.sql.
-- =============================================================================

CREATE OR REFRESH MATERIALIZED VIEW silver_ehr_episodes (
  CONSTRAINT has_patient EXPECT (patient_id IS NOT NULL),
  CONSTRAINT has_start EXPECT (start_date IS NOT NULL)
)
COMMENT 'Synthetic EHR episodes of care (test data, HTEST): one row per FHIR EpisodeOfCare, newest version. Grain: episode_id. Source: bronze_ehr_fhir. Refresh: each EHR pipeline update. Joins: patient_id, managing_organization_id, care_manager_id. Never granted.'
TBLPROPERTIES ('quality' = 'silver')
AS
SELECT
  resource_id AS episode_id,
  nullif(regexp_extract(resource:patient.reference::string, '^Patient/(.+)$', 1), '') AS patient_id,
  resource:type[0].text::string AS episode_type,
  resource:status::string AS status,
  nullif(
    regexp_extract(resource:managingOrganization.reference::string, '^Organization/(.+)$', 1), ''
  ) AS managing_organization_id,
  nullif(
    regexp_extract(resource:careManager.reference::string, '^Practitioner/(.+)$', 1), ''
  ) AS care_manager_id,
  try_cast(resource:period.start::string AS DATE) AS start_date,
  try_cast(resource:period.end::string AS DATE) AS end_date,
  last_updated,
  batch_id AS source_batch_id,
  source_file
FROM bronze_ehr_fhir
WHERE resource_type = 'EpisodeOfCare'
QUALIFY row_number() OVER (
  PARTITION BY resource_id ORDER BY last_updated DESC, ingested_at DESC, source_file DESC
) = 1
