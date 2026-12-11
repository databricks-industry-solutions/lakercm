-- =============================================================================
-- Gold Layer: synthetic EHR facilities
-- =============================================================================
-- One row per facility Organization. Payer Organizations (type pay) go to
-- gold_ehr_payers instead. The rules every EHR gold table follows are in
-- gold_ehr_patients.sql.
-- =============================================================================

CREATE OR REFRESH MATERIALIZED VIEW gold_ehr_organizations (
  organization_id STRING NOT NULL COMMENT 'Facility key: org- plus 12 hex. Primary key.',
  name STRING COMMENT 'Synthetic facility name.',
  facility_type STRING COMMENT 'clinic, hospital, imaging_center, laboratory, therapy_clinic or ambulance_service.',
  address_line STRING COMMENT 'Synthetic facility street address (a business address, not a patient one).',
  city STRING COMMENT 'Facility city.',
  state STRING COMMENT 'USPS two-letter state.',
  zip5 STRING COMMENT 'Five-digit ZIP code of the facility.',
  zip3 STRING COMMENT 'First three digits of the ZIP code.',
  last_updated TIMESTAMP COMMENT 'FHIR meta.lastUpdated of the newest Organization version, UTC.',
  source_batch_id STRING COMMENT 'Generator batch that wrote that version.',
  CONSTRAINT has_organization_id EXPECT (organization_id IS NOT NULL) ON VIOLATION DROP ROW,
  CONSTRAINT gold_ehr_organizations_pk PRIMARY KEY (organization_id)
)
CLUSTER BY (organization_id)
COMMENT 'Synthetic EHR facilities (test data, HTEST). Purpose: where encounters happen. Grain: one row per organization_id (facilities only). Source: silver_ehr_organizations. Refresh: each EHR pipeline update. Join keys: organization_id. Sensitivity: no patient data. Never granted; readers use gold_ehr_organizations_secure.'
TBLPROPERTIES ('quality' = 'gold')
AS
SELECT
  organization_id,
  name,
  facility_type,
  address_line,
  city,
  state,
  substr(postal_code, 1, 5) AS zip5,
  substr(postal_code, 1, 3) AS zip3,
  last_updated,
  source_batch_id
FROM silver_ehr_organizations
WHERE NOT is_payer
