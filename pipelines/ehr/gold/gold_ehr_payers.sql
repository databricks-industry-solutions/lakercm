-- =============================================================================
-- Gold Layer: synthetic EHR payers
-- =============================================================================
-- One row per payer Organization (type pay): the five fictional payers. The
-- rules every EHR gold table follows are in gold_ehr_patients.sql.
-- =============================================================================

CREATE OR REFRESH MATERIALIZED VIEW gold_ehr_payers (
  payer_id STRING NOT NULL COMMENT 'Payer key: payer- plus a slug (payer-veridane, payer-solvara, payer-kestrel, payer-oakhollow, payer-silver-harbor). Primary key.',
  payer_name STRING COMMENT 'One of the five fictional payers. Equals gold_claim_codes.payer after lower(trim()).',
  member_id_prefix STRING COMMENT 'The three letters that start this payer member IDs.',
  address STRING COMMENT 'Fictional payer mailing address, one line.',
  last_updated TIMESTAMP COMMENT 'FHIR meta.lastUpdated of the newest Organization version, UTC.',
  source_batch_id STRING COMMENT 'Generator batch that wrote that version.',
  CONSTRAINT has_payer_id EXPECT (payer_id IS NOT NULL) ON VIOLATION DROP ROW,
  CONSTRAINT gold_ehr_payers_pk PRIMARY KEY (payer_id)
)
COMMENT 'Synthetic EHR payers (test data, HTEST). Purpose: the payer dimension; joins the document corpus on payer name. Grain: one row per payer_id. Source: silver_ehr_organizations (type pay). Refresh: each EHR pipeline update. Join keys: payer_id; payer_name to gold_claim_codes.payer and ref_payer_policy.payer. Sensitivity: fictional payers only. Never granted; readers use gold_ehr_payers_secure.'
TBLPROPERTIES ('quality' = 'gold')
AS
SELECT
  organization_id AS payer_id,
  name AS payer_name,
  member_id_prefix,
  concat_ws(', ', address_line, city, concat_ws(' ', state, postal_code)) AS address,
  last_updated,
  source_batch_id
FROM silver_ehr_organizations
WHERE is_payer
