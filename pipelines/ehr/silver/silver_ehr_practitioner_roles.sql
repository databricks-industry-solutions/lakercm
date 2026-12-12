-- =============================================================================
-- Silver Layer: synthetic EHR practitioner roles
-- =============================================================================
-- One row per FHIR PractitionerRole, newest version: which organization a
-- practitioner works at, with their specialty and service line. The gold
-- layer's gold_ehr_providers folds it into one row per provider. The rules
-- every EHR silver view follows are in silver_ehr_patients.sql.
-- =============================================================================

CREATE OR REFRESH MATERIALIZED VIEW silver_ehr_practitioner_roles (
  CONSTRAINT has_practitioner EXPECT (provider_id IS NOT NULL),
  CONSTRAINT has_organization EXPECT (organization_id IS NOT NULL)
)
COMMENT 'Synthetic EHR practitioner roles (test data, HTEST): one row per FHIR PractitionerRole, newest version. Grain: practitioner_role_id. Source: bronze_ehr_fhir. Refresh: each EHR pipeline update. Joins: provider_id to silver_ehr_practitioners, organization_id to silver_ehr_organizations. Never granted.'
TBLPROPERTIES ('quality' = 'silver')
AS
SELECT
  resource_id AS practitioner_role_id,
  nullif(
    regexp_extract(resource:practitioner.reference::string, '^Practitioner/(.+)$', 1), ''
  ) AS provider_id,
  nullif(
    regexp_extract(resource:organization.reference::string, '^Organization/(.+)$', 1), ''
  ) AS organization_id,
  resource:specialty[0].text::string AS specialty,
  resource:code[0].text::string AS service_line,
  resource:active::boolean AS active,
  last_updated,
  batch_id AS source_batch_id,
  source_file
FROM bronze_ehr_fhir
WHERE resource_type = 'PractitionerRole'
QUALIFY row_number() OVER (
  PARTITION BY resource_id ORDER BY last_updated DESC, ingested_at DESC, source_file DESC
) = 1
