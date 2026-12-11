-- =============================================================================
-- Silver Layer: synthetic EHR practitioners
-- =============================================================================
-- One row per FHIR Practitioner, newest version. The NPI is fictional: every
-- value fails the check digit (synthetic_data/identifiers.py). The rules every
-- EHR silver view follows are in silver_ehr_patients.sql.
-- =============================================================================

CREATE OR REFRESH MATERIALIZED VIEW silver_ehr_practitioners (
  CONSTRAINT has_npi EXPECT (npi IS NOT NULL)
)
COMMENT 'Synthetic EHR practitioners (test data, HTEST): one row per FHIR Practitioner, newest version. Grain: provider_id. Source: bronze_ehr_fhir. Refresh: each EHR pipeline update. npi is fictional (fails the check digit). Never granted.'
TBLPROPERTIES ('quality' = 'silver')
AS
SELECT
  resource_id AS provider_id,
  CASE
    WHEN resource:identifier[0].system::string = 'http://hl7.org/fhir/sid/us-npi'
    THEN resource:identifier[0].value::string
  END AS npi,
  resource:name[0].given[0]::string AS given_name,
  resource:name[0].family::string AS family_name,
  resource:active::boolean AS active,
  last_updated,
  batch_id AS source_batch_id,
  source_file
FROM bronze_ehr_fhir
WHERE resource_type = 'Practitioner'
QUALIFY row_number() OVER (
  PARTITION BY resource_id ORDER BY last_updated DESC, ingested_at DESC, source_file DESC
) = 1
