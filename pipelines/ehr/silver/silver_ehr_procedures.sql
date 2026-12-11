-- =============================================================================
-- Silver Layer: synthetic EHR procedures
-- =============================================================================
-- One row per FHIR Procedure, newest version: every billed line, the visit's
-- E&M or wellness code included. units comes from LakeRCM's billing-units
-- extension (97110 is 15-minute units, J-codes are dose units); body_site is
-- the laterality text ("right knee"), which the gold layer turns into left, right or
-- bilateral. cpt_hcpcs_code is set only when the system is CPT or HCPCS. The
-- rules every EHR silver view follows are in silver_ehr_patients.sql.
-- =============================================================================

CREATE OR REFRESH MATERIALIZED VIEW silver_ehr_procedures (
  CONSTRAINT has_patient EXPECT (patient_id IS NOT NULL),
  CONSTRAINT has_encounter EXPECT (encounter_id IS NOT NULL),
  CONSTRAINT has_code EXPECT (source_code IS NOT NULL),
  CONSTRAINT positive_units EXPECT (units IS NULL OR units >= 1)
)
COMMENT 'Synthetic EHR procedures (test data, HTEST): one row per FHIR Procedure, newest version. Grain: procedure_id. Source: bronze_ehr_fhir. Refresh: each EHR pipeline update. cpt_hcpcs_code is NULL when the source system is not CPT or HCPCS. Joins: patient_id, encounter_id, performer_id. Never granted.'
TBLPROPERTIES ('quality' = 'silver')
AS
SELECT
  resource_id AS procedure_id,
  nullif(regexp_extract(resource:subject.reference::string, '^Patient/(.+)$', 1), '') AS patient_id,
  nullif(regexp_extract(resource:encounter.reference::string, '^Encounter/(.+)$', 1), '') AS encounter_id,
  resource:code.coding[0].system::string AS source_system,
  resource:code.coding[0].code::string AS source_code,
  CASE
    WHEN resource:code.coding[0].system::string IN (
      'http://www.ama-assn.org/go/cpt', 'urn:oid:2.16.840.1.113883.6.285'
    )
    THEN resource:code.coding[0].code::string
  END AS cpt_hcpcs_code,
  try_to_timestamp(resource:performedDateTime::string) AS performed_ts,
  CASE
    WHEN resource:extension[0].url::string = 'https://example.org/lakercm/fhir/StructureDefinition/billing-units'
    THEN resource:extension[0].valueInteger::int
  END AS units,
  resource:bodySite[0].text::string AS body_site,
  resource:reasonCode[0].coding[0].system::string AS reason_source_system,
  resource:reasonCode[0].coding[0].code::string AS reason_source_code,
  CASE
    WHEN resource:reasonCode[0].coding[0].system::string = 'http://hl7.org/fhir/sid/icd-10-cm'
    THEN resource:reasonCode[0].coding[0].code::string
  END AS reason_icd10_code,
  nullif(
    regexp_extract(resource:performer[0].actor.reference::string, '^Practitioner/(.+)$', 1), ''
  ) AS performer_id,
  resource:status::string AS status,
  last_updated,
  batch_id AS source_batch_id,
  source_file
FROM bronze_ehr_fhir
WHERE resource_type = 'Procedure'
QUALIFY row_number() OVER (
  PARTITION BY resource_id ORDER BY last_updated DESC, ingested_at DESC, source_file DESC
) = 1
