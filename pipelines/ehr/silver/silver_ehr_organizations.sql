-- =============================================================================
-- Silver Layer: synthetic EHR organizations
-- =============================================================================
-- One row per FHIR Organization, newest version: the facilities (type from
-- LakeRCM's facility-type system) and the five fictional payers (HL7
-- organization-type `pay`, with their member-id prefix). The gold layer splits them
-- into gold_ehr_organizations and gold_ehr_payers. The rules every EHR silver
-- view follows are in silver_ehr_patients.sql.
-- =============================================================================

CREATE OR REFRESH MATERIALIZED VIEW silver_ehr_organizations (
  CONSTRAINT facility_or_payer EXPECT (facility_type IS NOT NULL OR is_payer)
)
COMMENT 'Synthetic EHR organizations (test data, HTEST): facilities and the fictional payers, one row per FHIR Organization, newest version. Grain: organization_id. Source: bronze_ehr_fhir. Refresh: each EHR pipeline update. Never granted.'
TBLPROPERTIES ('quality' = 'silver')
AS
SELECT
  resource_id AS organization_id,
  resource:name::string AS name,
  resource:type[0].coding[0].system::string AS type_system,
  resource:type[0].coding[0].code::string AS type_code,
  CASE
    WHEN resource:type[0].coding[0].system::string = 'https://example.org/lakercm/fhir/CodeSystem/facility-type'
    THEN resource:type[0].coding[0].code::string
  END AS facility_type,
  coalesce(
    resource:type[0].coding[0].system::string = 'http://terminology.hl7.org/CodeSystem/organization-type'
    AND resource:type[0].coding[0].code::string = 'pay',
    false
  ) AS is_payer,
  CASE
    WHEN resource:identifier[0].system::string = 'https://example.org/lakercm/fhir/identifier/member-id-prefix'
    THEN resource:identifier[0].value::string
  END AS member_id_prefix,
  resource:address[0].line[0]::string AS address_line,
  resource:address[0].city::string AS city,
  resource:address[0].state::string AS state,
  resource:address[0].postalCode::string AS postal_code,
  resource:active::boolean AS active,
  last_updated,
  batch_id AS source_batch_id,
  source_file
FROM bronze_ehr_fhir
WHERE resource_type = 'Organization'
QUALIFY row_number() OVER (
  PARTITION BY resource_id ORDER BY last_updated DESC, ingested_at DESC, source_file DESC
) = 1
