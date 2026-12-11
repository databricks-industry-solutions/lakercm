-- =============================================================================
-- Gold Layer: synthetic EHR providers
-- =============================================================================
-- One row per practitioner, with the specialty, service line and facility of
-- its role (one PractitionerRole per practitioner in the generator; the
-- newest active one wins if there are more). The rules every EHR gold table
-- follows are in gold_ehr_patients.sql.
-- =============================================================================

CREATE OR REFRESH MATERIALIZED VIEW gold_ehr_providers (
  provider_id STRING NOT NULL COMMENT 'Provider key: prv- plus 12 hex. Primary key.',
  npi STRING COMMENT 'Fictional 10-digit NPI that fails the check digit (never a real provider). A provider identifier, not a patient one.',
  display_name STRING COMMENT 'Synthetic provider name: given then family name.',
  specialty STRING COMMENT 'Family Medicine, Internal Medicine, Emergency Medicine, Radiology, Gastroenterology, Orthopedic Surgery, Physical Therapy, Cardiology, Laboratory Medicine or Emergency Medical Services.',
  service_line STRING COMMENT 'The service line of the provider role, in the department vocabulary: equals ref_cpt_service_line.department (Primary Care, Emergency, Imaging, Laboratory, Cardiology, Gastroenterology, Orthopedics, Physical Therapy, Ambulance), not the finer ref_cpt_service_line.service_line.',
  organization_id STRING COMMENT 'Facility of the role. FK gold_ehr_organizations.organization_id.',
  active BOOLEAN COMMENT 'FHIR Practitioner.active.',
  last_updated TIMESTAMP COMMENT 'FHIR meta.lastUpdated of the newest Practitioner version, UTC.',
  source_batch_id STRING COMMENT 'Generator batch that wrote that version.',
  CONSTRAINT has_provider_id EXPECT (provider_id IS NOT NULL) ON VIOLATION DROP ROW,
  CONSTRAINT gold_ehr_providers_pk PRIMARY KEY (provider_id)
)
CLUSTER BY (provider_id)
COMMENT 'Synthetic EHR providers (test data, HTEST). Purpose: rendering, prescribing and performing practitioners. Grain: one row per provider_id. Source: silver_ehr_practitioners, silver_ehr_practitioner_roles. Refresh: each EHR pipeline update. Join keys: provider_id; organization_id. Sensitivity: no patient data; fictional NPIs. Never granted; readers use gold_ehr_providers_secure.'
TBLPROPERTIES ('quality' = 'gold')
AS
WITH role AS (
  SELECT provider_id, organization_id, specialty, service_line
  FROM silver_ehr_practitioner_roles
  WHERE provider_id IS NOT NULL
  QUALIFY row_number() OVER (
    PARTITION BY provider_id
    ORDER BY coalesce(active, false) DESC, last_updated DESC, practitioner_role_id
  ) = 1
)
SELECT
  p.provider_id,
  p.npi,
  concat_ws(' ', p.given_name, p.family_name) AS display_name,
  r.specialty,
  r.service_line,
  r.organization_id,
  p.active,
  p.last_updated,
  p.source_batch_id
FROM silver_ehr_practitioners p
LEFT JOIN role r ON r.provider_id = p.provider_id
