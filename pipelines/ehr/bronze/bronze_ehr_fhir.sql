-- =============================================================================
-- Bronze Layer: synthetic EHR, raw FHIR R4 resources
-- =============================================================================
-- One row per NDJSON line under the ehr_input volume, by Auto Loader.
-- synthetic_data/generate_ehr.py writes fhir/<batch_id>/<ResourceType>.ndjson
-- (each file as .ndjson.tmp first, then renamed, so the *.ndjson glob never
-- reads a partial file). Files are never moved or deleted.
--
-- It reads the volume ROOT, not fhir/: a fresh environment whose volume has no
-- fhir/ folder yet still resolves, and read_files recurses into the batch
-- folders. Format text has a fixed schema (value STRING), so nothing is
-- inferred and a new resource type needs no schema change. `raw` is kept so
-- the offline harness (scripts/tests/test_ehr_pipeline_sql.py) and anyone
-- debugging can see the line as received.
--
-- A line that isn't JSON, or has no resourceType or id, is DROPPED (its count
-- is in the event log's dropped_records, which QA's C11 read expects to be 0).
-- An unknown resource type is only WARNED, so it stays visible here instead of
-- vanishing; no silver view reads it.
-- =============================================================================

CREATE OR REFRESH STREAMING TABLE bronze_ehr_fhir (
  CONSTRAINT parsed_json       EXPECT (resource IS NOT NULL)                          ON VIOLATION DROP ROW,
  CONSTRAINT has_resource_type EXPECT (resource_type IS NOT NULL)                     ON VIOLATION DROP ROW,
  CONSTRAINT has_id            EXPECT (resource_id IS NOT NULL AND resource_id != '') ON VIOLATION DROP ROW,
  CONSTRAINT known_type EXPECT (resource_type IN ('Patient', 'Practitioner', 'PractitionerRole',
    'Organization', 'InsurancePlan', 'Coverage', 'EpisodeOfCare', 'Encounter', 'Condition',
    'Procedure', 'MedicationRequest', 'Observation'))
)
COMMENT 'Raw synthetic FHIR R4 resources (test data, HTEST), one row per NDJSON line, from the ehr_input volume (Auto Loader). Grain: one line of one file. Source: synthetic_data/generate_ehr.py. Refresh: each run of the generator job (ehr_refresh). Never granted.'
TBLPROPERTIES ('quality' = 'bronze', 'pipelines.autoOptimize.managed' = 'true')
AS
SELECT
  source_file,
  source_modified_at,
  batch_id,
  raw,
  resource,
  resource:resourceType::string AS resource_type,
  resource:id::string AS resource_id,
  try_to_timestamp(resource:meta.lastUpdated::string) AS last_updated,
  current_timestamp() AS ingested_at
FROM (
  SELECT
    _metadata.file_path AS source_file,
    _metadata.file_modification_time AS source_modified_at,
    regexp_extract(_metadata.file_path, '/fhir/([^/]+)/', 1) AS batch_id,
    value AS raw,
    try_parse_json(value) AS resource
  FROM STREAM read_files(
    '${ehr_input_volume_path}',
    format => 'text',
    pathGlobFilter => '*.ndjson',
    includeExistingFiles => true
  )
)
