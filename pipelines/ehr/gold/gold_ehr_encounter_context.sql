-- =============================================================================
-- Gold Layer: synthetic EHR encounter context
-- =============================================================================
-- One row per gold_ehr_encounters row: the clinical and policy evidence the
-- root-cause analysis reads next to a denial. Evidence, not verdicts: whether
-- a denial is overturnable is decided by the denial review.
--
-- It follows the gold rules in gold_ehr_patients.sql, with one difference:
-- it is derived from other gold tables, so it carries no last_updated or
-- source_batch_id (the contract lists 18 columns). Readers get
-- gold_ehr_encounter_context_secure (scripts/ehr_governance_sql.py).
--
-- The rules:
--   * deterministic: no current_date(). age_band is the age ON service_date,
--     on the patients view's ladder plus 0-17;
--   * every look-back window excludes the service day itself:
--     pt_visits_prior_90d and nsaid_prior_90d cover 1-90 days before,
--     same_procedure_prior_365d and awv_prior_365d 1-364 days before (fewer
--     than 365, so a yearly visit exactly 365 days on is not a repeat);
--   * conservative_therapy_days counts within the encounter's episode, from
--     its first 97110 visit or NSAID order on or before service_date; NULL
--     when the episode has neither (NULL means under 6 weeks). Background
--     encounters sit in the patient's primary-care episode, so read it behind
--     a procedure gate (72148 for lumbar MRI);
--   * symptom_onset_date: the earliest onset among conditions active on
--     service_date in the primary diagnosis's 3-character ICD-10 category
--     (not ref_icd10_cm.category, which is a body system);
--   * the policy columns use the denials feed rule
--     (pipelines/denials/bronze/bronze_remit_feed_synth.sql): the payer's
--     ref_payer_policy rows with effective_date on or before service_date
--     whose related_codes (comma lists, trimmed) overlap the encounter's
--     codes; prior authorization is keyed on the procedure codes only. No
--     payer (a coverage gap) gives an empty list and false, never NULL.
-- =============================================================================

CREATE OR REFRESH MATERIALIZED VIEW gold_ehr_encounter_context (
  encounter_id STRING NOT NULL COMMENT 'Encounter key. Primary key; one row per encounter. FK gold_ehr_encounters.encounter_id.',
  patient_id STRING NOT NULL COMMENT 'FK gold_ehr_patients.patient_id.',
  service_date DATE COMMENT 'Day of service (America/New_York), as gold_ehr_encounters.service_date.',
  payer_id STRING COMMENT 'Payer of the coverage in force on service_date; NULL in a coverage gap. FK gold_ehr_payers.payer_id.',
  service_line STRING COMMENT 'Encounter service line, in the department vocabulary: equals ref_cpt_service_line.department (not the finer ref_cpt_service_line.service_line).',
  procedure_codes ARRAY<STRING> COMMENT 'Distinct CPT/HCPCS codes billed on the encounter, visit codes included, sorted. Empty when none.',
  dx_codes ARRAY<STRING> COMMENT 'Billing diagnoses in rank order, as gold_ehr_encounters.dx_codes.',
  age_band STRING COMMENT 'Age on service_date: 0-17, 18-34, 35-49, 50-64, 65-79 or 80+.',
  chronic_condition_count INT COMMENT 'Distinct chronic ICD-10 codes (is_chronic) active on service_date: onset on or before it, not abated before it.',
  symptom_onset_date DATE COMMENT 'Earliest onset of a condition active on service_date in the primary diagnosis 3-character ICD-10 category; NULL without one.',
  symptom_duration_days INT COMMENT 'service_date minus symptom_onset_date, in days; NULL without an onset.',
  pt_visits_prior_90d INT COMMENT 'Encounters billing 97110 (therapeutic exercise) 1 to 90 days before service_date.',
  nsaid_prior_90d BOOLEAN COMMENT 'An NSAID order (drug_class NSAID) in effect at some point 1 to 90 days before service_date.',
  conservative_therapy_days INT COMMENT 'Days from the first 97110 visit or NSAID order of the encounter episode, on or before service_date, to service_date; NULL when the episode has neither.',
  same_procedure_prior_365d INT COMMENT 'Earlier encounters 1 to 364 days before service_date billing one of this encounter non-visit codes.',
  awv_prior_365d INT COMMENT 'Encounters billing G0439 (subsequent annual wellness visit) 1 to 364 days before service_date.',
  applicable_policy_ids ARRAY<STRING> COMMENT 'policy_id of the payer ref_payer_policy rows in effect on service_date whose related_codes overlap procedure_codes or dx_codes, sorted. Empty when none or without a payer.',
  prior_auth_required BOOLEAN COMMENT 'True when an applicable prior_authorization policy lists one of procedure_codes (the denials feed rule). False otherwise, also without a payer.',
  CONSTRAINT has_encounter_id EXPECT (encounter_id IS NOT NULL) ON VIOLATION DROP ROW,
  CONSTRAINT has_patient_id EXPECT (patient_id IS NOT NULL) ON VIOLATION DROP ROW,
  CONSTRAINT gold_ehr_encounter_context_pk PRIMARY KEY (encounter_id)
)
CLUSTER BY (patient_id, service_date)
COMMENT 'Synthetic EHR encounter context (test data, HTEST). Purpose: root-cause analysis evidence per encounter, evidence not verdicts. Grain: one row per encounter_id. Source: gold_ehr_encounters, gold_ehr_procedures, gold_ehr_conditions, gold_ehr_medications, gold_ehr_patients, gold_ehr_payers, ref_payer_policy. Refresh: each EHR pipeline update. Join keys: encounter_id; patient_id, payer_id. Sensitivity: synthetic clinical data, never granted; readers use gold_ehr_encounter_context_secure.'
TBLPROPERTIES ('quality' = 'gold')
AS
WITH enc AS (
  SELECT
    e.encounter_id,
    e.patient_id,
    e.episode_id,
    e.service_date,
    e.payer_id,
    e.service_line,
    e.primary_dx_code,
    e.dx_codes,
    year(e.service_date) - year(p.birth_date) - CASE
      WHEN month(e.service_date) < month(p.birth_date)
        OR (month(e.service_date) = month(p.birth_date) AND day(e.service_date) < day(p.birth_date))
      THEN 1 ELSE 0
    END AS age_years
  FROM gold_ehr_encounters e
  LEFT JOIN gold_ehr_patients p ON p.patient_id = e.patient_id
),
billed AS (
  SELECT x.encounter_id, x.patient_id, x.cpt_hcpcs_code AS code, x.is_visit_code, e.service_date, e.episode_id
  FROM gold_ehr_procedures x
  JOIN gold_ehr_encounters e ON e.encounter_id = x.encounter_id
  WHERE x.cpt_hcpcs_code IS NOT NULL
),
codes AS (
  SELECT encounter_id, array_sort(collect_set(code)) AS procedure_codes
  FROM billed
  GROUP BY encounter_id
),
nsaid AS (
  SELECT m.patient_id, e.episode_id, m.authored_on, m.start_date, m.end_date
  FROM gold_ehr_medications m
  LEFT JOIN gold_ehr_encounters e ON e.encounter_id = m.encounter_id
  WHERE m.drug_class = 'NSAID'
),
pt_prior AS (
  SELECT e.encounter_id, CAST(count(DISTINCT b.encounter_id) AS INT) AS n
  FROM enc e
  JOIN billed b
    ON b.patient_id = e.patient_id AND b.code = '97110'
    AND b.service_date >= date_sub(e.service_date, 90) AND b.service_date < e.service_date
  GROUP BY e.encounter_id
),
awv_prior AS (
  SELECT e.encounter_id, CAST(count(DISTINCT b.encounter_id) AS INT) AS n
  FROM enc e
  JOIN billed b
    ON b.patient_id = e.patient_id AND b.code = 'G0439'
    AND b.service_date > date_sub(e.service_date, 365) AND b.service_date < e.service_date
  GROUP BY e.encounter_id
),
-- In effect: started before the service day, and not ended more than 90 days
-- before it (an order without an end date is open-ended).
nsaid_prior AS (
  SELECT DISTINCT e.encounter_id
  FROM enc e
  JOIN nsaid m
    ON m.patient_id = e.patient_id
    AND coalesce(m.start_date, m.authored_on) < e.service_date
    AND (m.end_date IS NULL OR m.end_date >= date_sub(e.service_date, 90))
),
therapy AS (
  SELECT episode_id, service_date AS day FROM billed WHERE code = '97110' AND episode_id IS NOT NULL
  UNION ALL
  SELECT episode_id, authored_on AS day FROM nsaid WHERE episode_id IS NOT NULL
),
conservative AS (
  SELECT e.encounter_id, CAST(datediff(e.service_date, min(t.day)) AS INT) AS days
  FROM enc e
  JOIN therapy t ON t.episode_id = e.episode_id AND t.day <= e.service_date
  GROUP BY e.encounter_id, e.service_date
),
same_proc AS (
  SELECT b.encounter_id, CAST(count(DISTINCT q.encounter_id) AS INT) AS n
  FROM billed b
  JOIN billed q
    ON q.patient_id = b.patient_id AND q.code = b.code AND q.encounter_id <> b.encounter_id
    AND q.service_date > date_sub(b.service_date, 365) AND q.service_date < b.service_date
  WHERE NOT b.is_visit_code
  GROUP BY b.encounter_id
),
active_conditions AS (
  SELECT e.encounter_id, c.icd10_code, c.is_chronic, c.onset_date, e.primary_dx_code
  FROM enc e
  JOIN gold_ehr_conditions c
    ON c.patient_id = e.patient_id
    AND c.onset_date <= e.service_date
    AND (c.abatement_date IS NULL OR c.abatement_date >= e.service_date)
),
chronic AS (
  SELECT encounter_id, CAST(count(DISTINCT icd10_code) AS INT) AS n
  FROM active_conditions
  WHERE is_chronic
  GROUP BY encounter_id
),
onset AS (
  SELECT encounter_id, min(onset_date) AS symptom_onset_date
  FROM active_conditions
  WHERE substr(icd10_code, 1, 3) = substr(primary_dx_code, 1, 3)
  GROUP BY encounter_id
),
policy_codes AS (
  SELECT y.payer_id, p.policy_id, p.policy_type, p.effective_date, trim(p.code) AS code
  FROM (
    SELECT payer, policy_id, policy_type, CAST(effective_date AS DATE) AS effective_date,
      explode(split(related_codes, ',')) AS code
    FROM ${ref_catalog}.${ref_schema}.ref_payer_policy
  ) p
  JOIN gold_ehr_payers y ON y.payer_name = p.payer
),
enc_codes AS (
  SELECT encounter_id, code, true AS is_procedure FROM billed
  UNION
  SELECT e.encounter_id, d.code, false AS is_procedure
  FROM enc e LATERAL VIEW explode(e.dx_codes) d AS code
),
policies AS (
  SELECT
    e.encounter_id,
    array_sort(collect_set(pc.policy_id)) AS policy_ids,
    bool_or(pc.policy_type = 'prior_authorization' AND c.is_procedure) AS prior_auth
  FROM enc e
  JOIN enc_codes c ON c.encounter_id = e.encounter_id
  JOIN policy_codes pc
    ON pc.payer_id = e.payer_id AND pc.code = c.code AND pc.effective_date <= e.service_date
  GROUP BY e.encounter_id
)
SELECT
  e.encounter_id,
  e.patient_id,
  e.service_date,
  e.payer_id,
  e.service_line,
  coalesce(k.procedure_codes, CAST(array() AS ARRAY<STRING>)) AS procedure_codes,
  e.dx_codes,
  CASE
    WHEN e.age_years >= 80 THEN '80+'
    WHEN e.age_years >= 65 THEN '65-79'
    WHEN e.age_years >= 50 THEN '50-64'
    WHEN e.age_years >= 35 THEN '35-49'
    WHEN e.age_years >= 18 THEN '18-34'
    WHEN e.age_years >= 0 THEN '0-17'
  END AS age_band,
  coalesce(ch.n, 0) AS chronic_condition_count,
  o.symptom_onset_date,
  CAST(datediff(e.service_date, o.symptom_onset_date) AS INT) AS symptom_duration_days,
  coalesce(pt.n, 0) AS pt_visits_prior_90d,
  np.encounter_id IS NOT NULL AS nsaid_prior_90d,
  cv.days AS conservative_therapy_days,
  coalesce(sp.n, 0) AS same_procedure_prior_365d,
  coalesce(aw.n, 0) AS awv_prior_365d,
  coalesce(pol.policy_ids, CAST(array() AS ARRAY<STRING>)) AS applicable_policy_ids,
  coalesce(pol.prior_auth, false) AS prior_auth_required
FROM enc e
LEFT JOIN codes k ON k.encounter_id = e.encounter_id
LEFT JOIN chronic ch ON ch.encounter_id = e.encounter_id
LEFT JOIN onset o ON o.encounter_id = e.encounter_id
LEFT JOIN pt_prior pt ON pt.encounter_id = e.encounter_id
LEFT JOIN nsaid_prior np ON np.encounter_id = e.encounter_id
LEFT JOIN conservative cv ON cv.encounter_id = e.encounter_id
LEFT JOIN same_proc sp ON sp.encounter_id = e.encounter_id
LEFT JOIN awv_prior aw ON aw.encounter_id = e.encounter_id
LEFT JOIN policies pol ON pol.encounter_id = e.encounter_id
