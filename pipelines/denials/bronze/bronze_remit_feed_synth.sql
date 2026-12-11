-- =============================================================================
-- Denials feed, bronze: bronze_remit_feed_synth
-- =============================================================================
-- SYNTHETIC. The source-system emulator: what the practice-management system,
-- the clearinghouse and the payers' 835 remits hold AS OF the feed clock, one
-- row per claim line, for five fictional payers.
--
-- Determinism. Every draw is pmod(xxhash64(concat_ws(':', key, salt)), 1e6):
-- the key is (service_date, seq) for a claim and (service_date, seq, line) for
-- a line. No rand(), no current_date(): the clock table holds the as-of date
-- (scripts/denials_feed_clock.py), so a recompute is a pure function of the
-- reference tables and the clock. A line's attributes never depend on the
-- clock; only which events have happened does (an event happened when its date
-- is before as_of_date), so history is stable as the clock moves.
--
-- Weighted choices (payer, plan, template, residual CARC) compare integer
-- draws against integer cumulative weights, so every draw lands in exactly one
-- range: no float sums at the range edges.
--
-- The planted root causes (S1-S6) and the denial cascade are the
-- CASE in lines_rule, in the payer's edit order: the first match wins. Each
-- line keeps the rule that fired (planted_rule) as ground truth for the tests;
-- silver and gold don't carry it.
--
-- Prices come from ref_charge_master (one chargemaster), timing from
-- ref_payer_claim_terms, payers and plans from ref_claim_payer_profile
-- and ref_claim_plan, the policies from ref_payer_policy, and the residual
-- denial mix from ref_denial_base_rates.
-- =============================================================================

CREATE OR REFRESH MATERIALIZED VIEW bronze_remit_feed_synth
COMMENT 'SYNTHETIC. One row per claim line of the synthetic 835-style remittance feed for five fictional payers, as of the denials feed clock: the 837 claim line, its documentation inventory, its remits and appeals, and the provider-side resolution. Events dated on or after as_of_date are NULL. Read by the silver denials datasets only; never granted.'
TBLPROPERTIES (
  'quality' = 'bronze',
  'pipelines.autoOptimize.managed' = 'true'
)
AS
WITH
clock AS (
  SELECT max(as_of_date) AS as_of_date
  FROM ${denials_clock_table}
),
day_index AS (
  SELECT as_of_date, explode(sequence(0, datediff(as_of_date, DATE'2025-10-01') - 1)) AS day_no
  FROM clock
  WHERE as_of_date > DATE'2025-10-01'
),
days AS (
  -- 2025-10-01 is a Wednesday, so pmod(day_no + 3, 7) is 0 on Sundays and 6 on
  -- Saturdays. From 2026-10-01, 6 extra weekday slots are always Veridane (the
  -- new employer group, about +15% of its volume).
  SELECT as_of_date, date_add(DATE'2025-10-01', day_no) AS service_date,
    CASE pmod(day_no + 3, 7) WHEN 0 THEN 15 WHEN 6 THEN 40 ELSE 180 END AS base_n,
    CASE WHEN date_add(DATE'2025-10-01', day_no) >= DATE'2026-10-01' AND pmod(day_no + 3, 7) BETWEEN 1 AND 5
         THEN 6 ELSE 0 END AS extra_n
  FROM day_index
),
slots AS (
  SELECT as_of_date, service_date, base_n, explode(sequence(1, base_n + extra_n)) AS seq
  FROM days
),
claim_keys AS (
  SELECT s.*, concat_ws(':', CAST(s.service_date AS STRING), CAST(s.seq AS STRING)) AS claim_key
  FROM slots s
),
claim_draws AS (
  SELECT k.*,
    pmod(xxhash64(concat_ws(':', k.claim_key, 'payer')), 1000000) AS r_payer,
    pmod(xxhash64(concat_ws(':', k.claim_key, 'plan')), 1000000) AS r_plan,
    pmod(xxhash64(concat_ws(':', k.claim_key, 'tmpl')), 1000000) AS r_tmpl,
    pmod(xxhash64(concat_ws(':', k.claim_key, 'elig')), 1000000) AS r_elig,
    pmod(xxhash64(concat_ws(':', k.claim_key, 'cob')), 1000000) AS r_cob,
    pmod(xxhash64(concat_ws(':', k.claim_key, 'sublag')), 1000000) AS r_sublag,
    pmod(xxhash64(concat_ws(':', k.claim_key, 'sublag2')), 1000000) AS r_sublag2,
    pmod(xxhash64(concat_ws(':', k.claim_key, 'backlog')), 1000000) AS r_backlog,
    pmod(xxhash64(concat_ws(':', k.claim_key, 'adjlag')), 1000000) AS r_adjlag,
    pmod(xxhash64(concat_ws(':', k.claim_key, 'patient')), 1000000) AS r_patient,
    pmod(xxhash64(concat_ws(':', k.claim_key, 'provider')), 1000000) AS r_provider
  FROM claim_keys k
),
payer_rng AS (
  SELECT payer_id, payer, timely_filing_days, CAST(allowed_factor AS DECIMAL(6, 4)) AS allowed_factor,
    CAST(round(mix_weight * 10000) AS BIGINT) AS w,
    sum(CAST(round(mix_weight * 10000) AS BIGINT)) OVER (ORDER BY payer_id) AS hi,
    sum(CAST(round(mix_weight * 10000) AS BIGINT)) OVER () AS tot
  FROM ${ref_catalog}.${ref_schema}.ref_claim_payer_profile
),
claims_payer AS (
  SELECT d.*, p.payer_id, p.payer, p.timely_filing_days, p.allowed_factor
  FROM claim_draws d
  JOIN payer_rng p
    ON CASE WHEN d.seq > d.base_n THEN p.payer_id = 'payer-veridane'
            ELSE d.r_payer * p.tot >= (p.hi - p.w) * 1000000 AND d.r_payer * p.tot < p.hi * 1000000 END
),
plan_rng AS (
  SELECT plan_id, payer_id, plan_type, plan_name,
    CAST(round(mix_weight * 10000) AS BIGINT) AS w,
    sum(CAST(round(mix_weight * 10000) AS BIGINT)) OVER (PARTITION BY payer_id ORDER BY plan_id) AS hi,
    sum(CAST(round(mix_weight * 10000) AS BIGINT)) OVER (PARTITION BY payer_id) AS tot
  FROM ${ref_catalog}.${ref_schema}.ref_claim_plan
),
claims_plan AS (
  SELECT c.*, pl.plan_id, pl.plan_type, pl.plan_name
  FROM claims_payer c
  JOIN plan_rng pl
    ON pl.payer_id = c.payer_id
   AND c.r_plan * pl.tot >= (pl.hi - pl.w) * 1000000 AND c.r_plan * pl.tot < pl.hi * 1000000
),
tmpl AS (
  -- Encounter templates. w_kst is Kestrel's weight from 2026-08-01
  -- (story S2: a new orthopedics group, T14/T15 x2.5).
  SELECT *
  FROM (VALUES
    ('T01', 3, 3, 'Imaging', 'IMG', 'Advanced Imaging', '22', 1, '70551', NULL, NULL),
    ('T02', 4, 4, 'Imaging', 'IMG', 'Advanced Imaging', '22', 1, '72148', NULL, NULL),
    ('T03', 3, 3, 'Imaging', 'IMG', 'Advanced Imaging', '22', 1, '73721', NULL, NULL),
    ('T04', 4, 4, 'Imaging', 'IMG', 'Standard Imaging', '22', 1, '71046', NULL, NULL),
    ('T05', 14, 14, 'Primary Care', 'PCP', 'Primary Care', '11', 1, '99213', NULL, NULL),
    ('T06', 8, 8, 'Primary Care', 'PCP', 'Primary Care', '11', 3, '99214', '36415', '80053'),
    ('T07', 4, 4, 'Primary Care', 'PCP', 'Primary Care', '11', 1, '99203', NULL, NULL),
    ('T08', 3, 3, 'Primary Care', 'PCP', 'Primary Care', '11', 1, '99204', NULL, NULL),
    ('T09', 4, 4, 'Primary Care', 'PCP', 'Preventive', '11', 3, 'G0439', '36415', '80061'),
    ('T10', 3, 3, 'Primary Care', 'PCP', 'Preventive', '11', 2, '99213', 'G0008', NULL),
    ('T11', 6, 6, 'Laboratory', 'LAB', 'Laboratory', '81', 3, '36415', '85025', '83036'),
    ('T12', 4, 4, 'Cardiology', 'CAR', 'Cardiology', '11', 2, '99214', '93000', NULL),
    ('T13', 7, 7, 'Physical Therapy', 'PTH', 'Rehabilitation', '11', 1, '97110', NULL, NULL),
    ('T14', 4, 10, 'Orthopedics', 'ORT', 'Orthopedics', '11', 2, '99213', '20610', NULL),
    ('T15', 2, 5, 'Orthopedics', 'ORT', 'Orthopedics', '11', 1, '20610', NULL, NULL),
    ('T16', 2, 2, 'Gastroenterology', 'GAS', 'Gastroenterology', '24', 1, '45378', NULL, NULL),
    ('T17', 4, 4, 'Emergency', 'EMR', 'Emergency', '23', 2, '99283', '71046', NULL),
    ('T18', 2, 2, 'Emergency', 'EMR', 'Emergency', '23', 1, '99285', NULL, NULL),
    ('T19', 2, 2, 'Primary Care', 'PCP', 'Primary Care', '11', 2, '99213', 'J3420', NULL),
    ('T20', 1, 1, 'Ambulance', 'AMB', 'Transport', '41', 1, 'A0428', NULL, NULL)
  ) AS t(template_id, w_base, w_kst, department, dept_code, service_line, place_of_service_code, n_lines, cpt1, cpt2, cpt3)
),
tmpl_rng AS (
  SELECT t.*,
    sum(w_base) OVER (ORDER BY template_id) AS hi_base, sum(w_base) OVER () AS tot_base,
    sum(w_kst) OVER (ORDER BY template_id) AS hi_kst, sum(w_kst) OVER () AS tot_kst
  FROM tmpl t
),
claims_tmpl AS (
  SELECT c.*, t.template_id, t.department, t.dept_code, t.service_line, t.place_of_service_code, t.n_lines,
    t.cpt1, t.cpt2, t.cpt3
  FROM claims_plan c
  JOIN tmpl_rng t
    ON CASE WHEN c.payer_id = 'payer-kestrel' AND c.service_date >= DATE'2026-08-01'
            THEN c.r_tmpl * t.tot_kst >= (t.hi_kst - t.w_kst) * 1000000 AND c.r_tmpl * t.tot_kst < t.hi_kst * 1000000
            ELSE c.r_tmpl * t.tot_base >= (t.hi_base - t.w_base) * 1000000 AND c.r_tmpl * t.tot_base < t.hi_base * 1000000 END
),
claims_terms AS (
  SELECT c.*, tm.appeal_window_days, tm.corrected_claim_window_days,
    tm.adjudication_lag_min_days, tm.adjudication_lag_max_days, tm.appeal_decision_min_days, tm.appeal_decision_max_days
  FROM claims_tmpl c
  JOIN ${ref_catalog}.${ref_schema}.ref_payer_claim_terms tm ON tm.payer_id = c.payer_id
),
claims_dated AS (
  -- Story S4 (charge-entry backlog): 35% of Emergency and Imaging claims for
  -- services 2026-02-15 to 2026-03-31 go out 95-119 days after service. Only
  -- the 90-day payers deny them (CO-29); Kestrel's window is 120 days.
  -- Story S5 (Silver Harbor plan-year eligibility): 7% of its claims for
  -- services 2026-01-02 to 2026-02-15 are denied CO-27 (60%) or CO-31 (40%).
  SELECT c.*,
    CASE WHEN c.department IN ('Emergency', 'Imaging')
              AND c.service_date BETWEEN DATE'2026-02-15' AND DATE'2026-03-31' AND c.r_backlog < 350000
           THEN 95 + CAST(floor(c.r_sublag2 * 25 / 1000000) AS INT)
         WHEN c.r_sublag < 950000 THEN 1 + CAST(floor(c.r_sublag2 * 6 / 1000000) AS INT)
         WHEN c.r_sublag < 997000 THEN 7 + CAST(floor(c.r_sublag2 * 34 / 1000000) AS INT)
         ELSE 100 + CAST(floor(c.r_sublag2 * 101 / 1000000) AS INT) END AS submission_lag_days,
    c.adjudication_lag_min_days
      + CAST(floor(c.r_adjlag * (c.adjudication_lag_max_days - c.adjudication_lag_min_days + 1) / 1000000) AS INT)
      AS adjudication_lag_days,
    CASE WHEN c.payer_id = 'payer-silver-harbor'
              AND c.service_date BETWEEN DATE'2026-01-02' AND DATE'2026-02-15' AND c.r_elig < 70000
           THEN CASE WHEN c.r_elig < 42000 THEN '27' ELSE '31' END
         WHEN c.r_elig < 6000 THEN CASE WHEN c.r_elig < 3600 THEN '27' ELSE '31' END END AS claim_elig_carc,
    c.r_cob < CASE WHEN c.payer_id = 'payer-solvara' AND c.service_date >= DATE'2026-03-15' THEN 12000 ELSE 3000 END
      AS claim_cob_denial,
    concat('SYN-RCM-', date_format(c.service_date, 'yyyyMMdd'), '-', lpad(CAST(c.seq AS STRING), 5, '0')) AS claim_id,
    concat('SYN-PT-', lpad(CAST(pmod(c.r_patient, 40000) AS STRING), 6, '0')) AS patient_token,
    lpad(CAST(1 + pmod(c.r_provider, 8) AS STRING), 2, '0') AS provider_no
  FROM claims_terms c
),
line_slots AS (
  SELECT c.*, explode(sequence(1, c.n_lines)) AS line_number
  FROM claims_dated c
),
line_keys AS (
  SELECT l.*,
    CASE l.line_number WHEN 1 THEN l.cpt1 WHEN 2 THEN l.cpt2 ELSE l.cpt3 END AS cpt_code,
    concat_ws(':', l.claim_key, CAST(l.line_number AS STRING)) AS line_key
  FROM line_slots l
),
line_draws AS (
  SELECT l.*,
    pmod(xxhash64(concat_ws(':', l.line_key, 'dx')), 1000000) AS r_dx,
    pmod(xxhash64(concat_ws(':', l.line_key, 'auth')), 1000000) AS r_auth,
    pmod(xxhash64(concat_ws(':', l.line_key, 'modifier')), 1000000) AS r_modifier,
    pmod(xxhash64(concat_ws(':', l.line_key, 'units')), 1000000) AS r_units,
    pmod(xxhash64(concat_ws(':', l.line_key, 'specificity')), 1000000) AS r_specificity,
    pmod(xxhash64(concat_ws(':', l.line_key, 'bundling')), 1000000) AS r_bundling,
    pmod(xxhash64(concat_ws(':', l.line_key, 'necessity')), 1000000) AS r_necessity,
    pmod(xxhash64(concat_ws(':', l.line_key, 'frequency')), 1000000) AS r_frequency,
    pmod(xxhash64(concat_ws(':', l.line_key, 'wellness')), 1000000) AS r_wellness,
    pmod(xxhash64(concat_ws(':', l.line_key, 'noise')), 1000000) AS r_noise,
    pmod(xxhash64(concat_ws(':', l.line_key, 'duplicate')), 1000000) AS r_duplicate,
    pmod(xxhash64(concat_ws(':', l.line_key, 'copay')), 1000000) AS r_copay,
    pmod(xxhash64(concat_ws(':', l.line_key, 'notes')), 1000000) AS r_notes,
    pmod(xxhash64(concat_ws(':', l.line_key, 'supported')), 1000000) AS r_supported,
    pmod(xxhash64(concat_ws(':', l.line_key, 'tfproof')), 1000000) AS r_tfproof,
    pmod(xxhash64(concat_ws(':', l.line_key, 'work')), 1000000) AS r_work,
    pmod(xxhash64(concat_ws(':', l.line_key, 'worklag')), 1000000) AS r_worklag,
    pmod(xxhash64(concat_ws(':', l.line_key, 'fix')), 1000000) AS r_fix,
    pmod(xxhash64(concat_ws(':', l.line_key, 'fixlag')), 1000000) AS r_fixlag,
    pmod(xxhash64(concat_ws(':', l.line_key, 'file')), 1000000) AS r_file,
    pmod(xxhash64(concat_ws(':', l.line_key, 'filelag')), 1000000) AS r_filelag,
    pmod(xxhash64(concat_ws(':', l.line_key, 'decision')), 1000000) AS r_decision,
    pmod(xxhash64(concat_ws(':', l.line_key, 'overturn')), 1000000) AS r_overturn,
    pmod(xxhash64(concat_ws(':', l.line_key, 'level2')), 1000000) AS r_level2,
    pmod(xxhash64(concat_ws(':', l.line_key, 'level2lag')), 1000000) AS r_level2lag,
    pmod(xxhash64(concat_ws(':', l.line_key, 'level2decision')), 1000000) AS r_level2decision,
    pmod(xxhash64(concat_ws(':', l.line_key, 'level2overturn')), 1000000) AS r_level2overturn,
    pmod(xxhash64(concat_ws(':', l.line_key, 'patientlag')), 1000000) AS r_patientlag
  FROM line_keys l
),
dx_ref AS (
  -- Diagnosis lists per CPT (41 Appendix C, dx_ref); a repeat is a weight.
  -- 72148 and 97110 carry the non-billable parent M54.5 on 10% and 12.5% of
  -- lines, and the E&M lines carry J45.9 on 10% (story S6).
  SELECT *
  FROM (VALUES
    ('70551', 'G43.909,R51.9'),
    ('72148', 'M54.50,M54.50,M54.50,M54.50,M54.50,M54.50,M54.50,M54.50,M54.50,M54.5'),
    ('73721', 'M25.561,M25.562,M17.11'),
    ('71046', 'J20.9,J44.9,J45.909,R07.9'),
    ('99213', 'I10,E11.9,E78.5,J02.9,F41.1,K21.9,N39.0,E66.9,J45.909,J45.9'),
    ('99214', 'I10,E11.9,E78.5,J02.9,F41.1,K21.9,N39.0,E66.9,J45.909,J45.9'),
    ('99203', 'I10,E11.9,E78.5,J02.9,F41.1,K21.9,N39.0,E66.9,J45.909,J45.9'),
    ('99204', 'I10,E11.9,E78.5,J02.9,F41.1,K21.9,N39.0,E66.9,J45.909,J45.9'),
    ('G0439', 'Z00.00'),
    ('36415', 'E11.9,E78.5,D64.9,N18.9'),
    ('80053', 'E11.9,E78.5,D64.9,N18.9'),
    ('80061', 'E11.9,E78.5,D64.9,N18.9'),
    ('83036', 'E11.9,E78.5,D64.9,N18.9'),
    ('85025', 'E11.9,E78.5,D64.9,N18.9'),
    ('93000', 'R07.9,I48.91,I25.10,I10'),
    ('97110', 'M54.50,M54.50,M25.561,M17.11,M54.50,M54.5,M25.562,M54.50'),
    ('20610', 'M17.11,M25.561,M25.562,M17.11'),
    ('45378', 'K59.00,R10.9,D64.9'),
    ('99283', 'R07.9,R10.9,J20.9,N39.0,I50.9'),
    ('99285', 'R07.9,R10.9,J20.9,N39.0,I50.9'),
    ('G0008', 'Z23'),
    ('J3420', 'D64.9'),
    ('A0428', 'R07.9,I50.9')
  ) AS d(cpt_code, dx_list)
),
lines_dx AS (
  SELECT l.*,
    element_at(split(d.dx_list, ','), CAST(floor(l.r_dx * size(split(d.dx_list, ',')) / 1000000) AS INT) + 1)
      AS primary_dx_code
  FROM line_draws l
  LEFT JOIN dx_ref d ON d.cpt_code = l.cpt_code
),
policy_codes AS (
  SELECT p.payer, p.policy_id, p.policy_type, p.effective_date, trim(p.code) AS code
  FROM (
    SELECT payer, policy_id, policy_type, CAST(effective_date AS DATE) AS effective_date,
      explode(split(related_codes, ',')) AS code
    FROM ${ref_catalog}.${ref_schema}.ref_payer_policy
  ) p
),
pa_policy AS (
  SELECT payer, code AS cpt_code, min(policy_id) AS pa_policy_id, min(effective_date) AS pa_effective_date
  FROM policy_codes
  WHERE policy_type = 'prior_authorization' AND code RLIKE '^([0-9]{5}|[A-Z][0-9]{4})$'
  GROUP BY payer, code
),
mn_policy AS (
  SELECT payer, code AS cpt_code, min(policy_id) AS mn_policy_id, min(effective_date) AS mn_effective_date
  FROM policy_codes
  WHERE policy_type = 'medical_necessity' AND code RLIKE '^([0-9]{5}|[A-Z][0-9]{4})$'
  GROUP BY payer, code
),
mn_dx AS (
  SELECT policy_id, code AS dx_code
  FROM policy_codes
  WHERE policy_type = 'medical_necessity' AND NOT code RLIKE '^([0-9]{5}|[A-Z][0-9]{4})$'
  GROUP BY policy_id, code
),
lines_policy AS (
  SELECT l.*,
    coalesce(pa.pa_policy_id IS NOT NULL AND l.service_date >= pa.pa_effective_date, FALSE) AS prior_auth_required,
    pa.pa_policy_id,
    coalesce(mn.mn_policy_id IS NOT NULL AND l.service_date >= mn.mn_effective_date, FALSE) AS mn_policy_applies,
    mn.mn_policy_id,
    x.dx_code IS NOT NULL AS dx_covered
  FROM lines_dx l
  LEFT JOIN pa_policy pa ON pa.payer = l.payer AND pa.cpt_code = l.cpt_code
  LEFT JOIN mn_policy mn ON mn.payer = l.payer AND mn.cpt_code = l.cpt_code
  LEFT JOIN mn_dx x ON x.policy_id = mn.mn_policy_id AND x.dx_code = l.primary_dx_code
),
lines_ref AS (
  SELECT l.*, icd.is_billable AS dx_is_billable, cpt.category AS cpt_category, cm.unit_charge
  FROM lines_policy l
  LEFT JOIN ${ref_catalog}.${ref_schema}.ref_icd10_cm icd ON icd.code = l.primary_dx_code
  LEFT JOIN ${ref_catalog}.${ref_schema}.ref_cpt_hcpcs cpt ON cpt.code = l.cpt_code
  LEFT JOIN ${ref_catalog}.${ref_schema}.ref_charge_master cm ON cm.code = l.cpt_code
),
lines_attr AS (
  -- Story S1 (Veridane advanced imaging authorization): from service date
  -- 2026-09-14, 60% of 70551/72148/73721 lines reach the payer without the
  -- auth number (3% otherwise); 45% of those have an approved auth on file.
  -- Story S2 (Kestrel orthopedics): the T14 E&M line needs modifier 25 and
  -- lacks it on 5% of claims, 55% at Kestrel from 2026-08-01.
  SELECT l.*,
    CASE WHEN l.cpt_code = '97110' THEN 2 + CAST(floor(l.r_units * 3 / 1000000) AS INT) ELSE 1 END AS units,
    (l.template_id = 'T14' AND l.line_number = 1) AS modifier_25_required,
    CASE WHEN l.template_id = 'T14' AND l.line_number = 1
           THEN CASE WHEN l.r_modifier < CASE WHEN l.payer_id = 'payer-kestrel' AND l.service_date >= DATE'2026-08-01'
                                              THEN 550000 ELSE 50000 END
                     THEN NULL ELSE '25' END
         WHEN l.cpt_code = '97110' THEN 'GP' END AS modifiers,
    CASE WHEN NOT l.prior_auth_required THEN 'not_required'
         WHEN l.r_auth < 0.45 * CASE WHEN l.payer_id = 'payer-veridane' AND l.cpt_code IN ('70551', '72148', '73721')
                                          AND l.service_date >= DATE'2026-09-14' THEN 600000 ELSE 30000 END
           THEN 'obtained_not_on_claim'
         WHEN l.r_auth < CASE WHEN l.payer_id = 'payer-veridane' AND l.cpt_code IN ('70551', '72148', '73721')
                                   AND l.service_date >= DATE'2026-09-14' THEN 600000 ELSE 30000 END
           THEN 'not_obtained'
         ELSE 'obtained_on_claim' END AS prior_auth_status,
    l.r_notes < 700000 AS clinical_notes_on_file,
    l.r_supported < 600000 AS necessity_supported,
    l.r_tfproof < 300000 AS timely_filing_proof_on_file,
    -- Story S3 (Oakhollow physical therapy benefit maximum, POL-OK-PT-021):
    -- P(PR-119) = min(0.03 x months since April 2026 + 0.03, 0.25) on 97110.
    least(0.03 * ((year(l.service_date) - 2026) * 12 + month(l.service_date) - 4) + 0.03, 0.25) AS pt_benefit_max_p
  FROM lines_ref l
),
noise_rng AS (
  -- The residual (unplanted) mix: each payer's ref_denial_base_rates in
  -- integer parts per million, as cumulative ranges ordered by CARC.
  SELECT payer_id, carc_code,
    sum(CAST(round(base_rate * 1000000) AS BIGINT)) OVER (PARTITION BY payer_id ORDER BY carc_code)
      - CAST(round(base_rate * 1000000) AS BIGINT) AS lo,
    sum(CAST(round(base_rate * 1000000) AS BIGINT)) OVER (PARTITION BY payer_id ORDER BY carc_code) AS hi
  FROM ${ref_catalog}.${ref_schema}.ref_denial_base_rates
),
lines_rule AS (
  -- The initial denial cascade: the first match wins.
  SELECT l.*,
    CASE
      WHEN l.r_duplicate < 3000 THEN 'duplicate'
      WHEN l.submission_lag_days > l.timely_filing_days THEN 'timely_filing'
      WHEN l.claim_elig_carc IS NOT NULL THEN 'eligibility'
      WHEN l.claim_cob_denial THEN 'coordination_of_benefits'
      WHEN l.prior_auth_status IN ('not_obtained', 'obtained_not_on_claim') THEN 'prior_authorization'
      WHEN NOT coalesce(l.dx_is_billable, TRUE)
           AND l.r_specificity < CASE WHEN l.payer_id = 'payer-silver-harbor' THEN 900000 ELSE 500000 END
        THEN 'diagnosis_specificity'
      WHEN l.payer_id = 'payer-kestrel' AND l.modifier_25_required AND l.modifiers IS NULL THEN 'missing_modifier_25'
      WHEN l.payer_id = 'payer-oakhollow' AND l.cpt_code = '36415' AND l.r_bundling < 250000 THEN 'lab_bundling'
      WHEN l.mn_policy_applies AND NOT l.dx_covered AND l.r_necessity < 250000 THEN 'medical_necessity'
      WHEN l.payer_id = 'payer-kestrel' AND l.cpt_code = '20610' AND l.service_date >= DATE'2026-04-01'
           AND l.r_frequency < 80000 THEN 'injection_frequency'
      WHEN l.payer_id = 'payer-kestrel' AND l.cpt_code = '20610' AND l.service_date >= DATE'2026-04-01'
           AND l.r_frequency < 120000 THEN 'injection_documentation'
      WHEN l.payer_id = 'payer-oakhollow' AND l.cpt_code = '97110' AND l.service_date >= DATE'2026-04-15'
           AND l.r_frequency < 1000000 * l.pt_benefit_max_p THEN 'pt_benefit_maximum'
      WHEN l.payer_id = 'payer-oakhollow' AND l.cpt_code = '97110' AND l.service_date >= DATE'2026-04-15'
           AND l.r_frequency < 1000000 * (l.pt_benefit_max_p + 0.03) THEN 'pt_frequency'
      WHEN l.payer_id = 'payer-silver-harbor' AND l.cpt_code = 'G0439' AND l.r_wellness < 60000 THEN 'wellness_frequency'
      WHEN nz.carc_code IS NOT NULL THEN 'residual'
    END AS planted_rule,
    nz.carc_code AS residual_carc_code
  FROM lines_attr l
  LEFT JOIN noise_rng nz ON nz.payer_id = l.payer_id AND l.r_noise >= nz.lo AND l.r_noise < nz.hi
),
lines_carc AS (
  SELECT l.*,
    CASE l.planted_rule
      WHEN 'duplicate' THEN '18'
      WHEN 'timely_filing' THEN '29'
      WHEN 'eligibility' THEN l.claim_elig_carc
      WHEN 'coordination_of_benefits' THEN '22'
      WHEN 'prior_authorization' THEN '197'
      WHEN 'diagnosis_specificity' THEN '146'
      WHEN 'missing_modifier_25' THEN '4'
      WHEN 'lab_bundling' THEN '97'
      WHEN 'medical_necessity' THEN '50'
      WHEN 'injection_frequency' THEN '151'
      WHEN 'injection_documentation' THEN '252'
      WHEN 'pt_benefit_maximum' THEN '119'
      WHEN 'pt_frequency' THEN '151'
      WHEN 'wellness_frequency' THEN '204'
      WHEN 'residual' THEN l.residual_carc_code
    END AS carc_code,
    CASE l.planted_rule
      WHEN 'prior_authorization' THEN l.pa_policy_id
      WHEN 'medical_necessity' THEN l.mn_policy_id
      WHEN 'diagnosis_specificity' THEN CASE WHEN l.payer_id = 'payer-silver-harbor' THEN 'POL-SH-SPEC-002' END
      WHEN 'lab_bundling' THEN 'POL-OK-LAB-005'
      WHEN 'injection_frequency' THEN l.mn_policy_id
      WHEN 'injection_documentation' THEN l.mn_policy_id
      WHEN 'pt_benefit_maximum' THEN l.pa_policy_id
      WHEN 'pt_frequency' THEN l.pa_policy_id
      WHEN 'wellness_frequency' THEN l.mn_policy_id
      WHEN 'coordination_of_benefits'
        THEN CASE WHEN l.payer_id = 'payer-solvara' AND l.service_date >= DATE'2026-03-15' THEN 'POL-SV-ELIG-040' END
    END AS policy_id
  FROM lines_rule l
),
lines_rca AS (
  SELECT l.*, r.default_group_code AS group_code, r.default_rarc_code AS rarc_code,
    CASE WHEN l.carc_code IS NULL THEN NULL
         WHEN r.default_action = 'submit_corrected_claim' THEN 'correct'
         WHEN r.default_action = 'verify_eligibility_and_rebill' THEN 'rebill'
         WHEN r.default_action = 'bill_patient' THEN 'patient'
         WHEN r.default_action = 'write_off' THEN 'write_off'
         WHEN r.default_action = 'void_duplicate' THEN 'void'
         WHEN r.default_action LIKE 'appeal_with_%' THEN 'appeal' END AS denial_path
  FROM lines_carc l
  LEFT JOIN ${ref_catalog}.${ref_schema}.ref_carc_rca r ON r.carc_code = l.carc_code
),
lines_money AS (
  -- Billed = ref_charge_master.unit_charge x units. Allowed = billed x the
  -- payer's allowed_factor, x 0.95 on HMO and 0.90 on EPO plans. Patient
  -- responsibility: a $25-40 copay on HMO E&M lines (at most half the
  -- allowed), else coinsurance (20% PPO, 10% otherwise), plus a 25% deductible
  -- share on January-March services.
  SELECT l.*,
    l.prior_auth_status IN ('obtained_on_claim', 'obtained_not_on_claim') AS auth_on_file,
    CAST(l.unit_charge * l.units AS DECIMAL(12, 2)) AS billed_amount,
    CAST(round(CAST(l.unit_charge * l.units AS DECIMAL(12, 2)) * l.allowed_factor
               * CASE l.plan_type WHEN 'PPO' THEN 1.00 WHEN 'HMO' THEN 0.95 ELSE 0.90 END, 2)
         AS DECIMAL(12, 2)) AS expected_allowed_amount
  FROM lines_rca l
),
lines_resp AS (
  SELECT l.*,
    CAST(CASE WHEN l.plan_type = 'HMO' AND l.cpt_category = 'E&M'
                THEN least(CAST(25 + floor(l.r_copay * 16 / 1000000) AS DECIMAL(12, 2)),
                           round(l.expected_allowed_amount * 0.50, 2))
              ELSE round(l.expected_allowed_amount * CASE l.plan_type WHEN 'PPO' THEN 0.20 ELSE 0.10 END, 2) END
         + CASE WHEN month(l.service_date) <= 3 THEN round(l.expected_allowed_amount * 0.25, 2) ELSE 0 END
         AS DECIMAL(12, 2)) AS expected_patient_resp_amount
  FROM lines_money l
),
lines_evidence AS (
  SELECT l.*,
    CAST(l.expected_allowed_amount - l.expected_patient_resp_amount AS DECIMAL(12, 2)) AS expected_payment_amount,
    CASE WHEN l.carc_code = '197' THEN l.auth_on_file
         WHEN l.carc_code = '29' THEN l.timely_filing_proof_on_file
         WHEN l.carc_code IN ('50', '55', '151', '252') THEN l.clinical_notes_on_file
         ELSE FALSE END AS has_evidence,
    CASE WHEN l.carc_code = '197' THEN CASE WHEN l.auth_on_file THEN 0.85 ELSE 0.10 END
         WHEN l.carc_code = '29' THEN CASE WHEN l.timely_filing_proof_on_file THEN 0.70 ELSE 0.05 END
         WHEN l.carc_code IN ('50', '55', '151', '252')
           THEN CASE WHEN l.clinical_notes_on_file AND l.necessity_supported THEN 0.60 ELSE 0.10 END
         ELSE 0.0 END AS overturn_p,
    date_add(l.service_date, l.submission_lag_days) AS first_submit_at,
    date_add(l.service_date, l.submission_lag_days + l.adjudication_lag_days) AS first_remit_at
  FROM lines_resp l
),
lines_second AS (
  -- The scheduled lifecycle after a denial. d0 = the first remit.
  -- Correctable denials: 80% worked, corrected claim (frequency 7) at d0 +
  -- 5-25, 85% then paid. Eligibility and COB: 50% rebilled (frequency 1) at
  -- d0 + 15-40 and paid. Appeals: filed with p 0.85 when the evidence is on
  -- file (else 0.15) at d0 + 10-45, decided after the payer's decision lag.
  SELECT l.*,
    l.r_fix < 850000 AS fixed,
    l.r_overturn < 1000000 * l.overturn_p AS overturned_1,
    l.has_evidence AND l.r_level2 < 350000 AS escalated,
    l.r_level2overturn < 1000000 * 0.6 * l.overturn_p AS overturned_2,
    CASE WHEN l.denial_path = 'correct' AND l.r_work < 800000
           THEN date_add(l.first_remit_at, 5 + CAST(floor(l.r_worklag * 21 / 1000000) AS INT))
         WHEN l.denial_path = 'rebill' AND l.r_work < 500000
           THEN date_add(l.first_remit_at, 15 + CAST(floor(l.r_worklag * 26 / 1000000) AS INT)) END AS second_submit_at,
    CASE WHEN l.denial_path = 'appeal'
              AND l.r_file < CASE WHEN l.has_evidence THEN 850000 ELSE 150000 END
           THEN date_add(l.first_remit_at, 10 + CAST(floor(l.r_filelag * 36 / 1000000) AS INT)) END AS appeal1_filed_at
  FROM lines_evidence l
),
lines_third AS (
  SELECT l.*,
    date_add(l.second_submit_at, l.adjudication_lag_min_days
      + CAST(floor(l.r_fixlag * (l.adjudication_lag_max_days - l.adjudication_lag_min_days + 1) / 1000000) AS INT))
      AS second_remit_at,
    date_add(l.appeal1_filed_at, l.appeal_decision_min_days
      + CAST(floor(l.r_decision * (l.appeal_decision_max_days - l.appeal_decision_min_days + 1) / 1000000) AS INT))
      AS appeal1_decided_at
  FROM lines_second l
),
lines_fourth AS (
  SELECT l.*,
    CASE WHEN l.second_submit_at IS NULL THEN NULL
         WHEN l.denial_path = 'rebill' OR l.fixed THEN 'paid' ELSE 'denied' END AS second_outcome,
    CASE WHEN l.appeal1_decided_at IS NULL THEN NULL WHEN l.overturned_1 THEN 'overturned' ELSE 'upheld' END
      AS appeal1_result,
    CASE WHEN l.appeal1_decided_at IS NOT NULL AND NOT l.overturned_1 AND l.escalated
           THEN date_add(l.appeal1_decided_at, 10 + CAST(floor(l.r_level2lag * 21 / 1000000) AS INT)) END
      AS appeal2_filed_at
  FROM lines_third l
),
lines_fifth AS (
  SELECT l.*,
    date_add(l.appeal2_filed_at, l.appeal_decision_min_days
      + CAST(floor(l.r_level2decision * (l.appeal_decision_max_days - l.appeal_decision_min_days + 1) / 1000000) AS INT))
      AS appeal2_decided_at,
    CASE WHEN l.appeal2_filed_at IS NULL THEN NULL WHEN l.overturned_2 THEN 'overturned' ELSE 'upheld' END
      AS appeal2_result
  FROM lines_fourth l
),
lines_ar AS (
  -- The provider-side (patient accounting) action that closes a denial
  -- without payment, and when. A duplicate is voided on the day its remit
  -- arrives (the original line was paid; nothing is at risk).
  SELECT l.*,
    CASE l.denial_path
      WHEN 'void' THEN 'void'
      WHEN 'write_off' THEN 'write_off'
      WHEN 'patient' THEN 'transfer_to_patient'
      WHEN 'rebill' THEN CASE WHEN l.second_submit_at IS NULL THEN 'transfer_to_patient' END
      WHEN 'correct' THEN CASE WHEN l.second_submit_at IS NULL OR l.second_outcome = 'denied' THEN 'write_off' END
      WHEN 'appeal'
        THEN CASE WHEN l.appeal1_filed_at IS NULL THEN 'write_off'
                  WHEN l.appeal1_result = 'upheld' AND l.appeal2_filed_at IS NULL THEN 'write_off'
                  WHEN l.appeal2_result = 'upheld' THEN 'write_off' END
    END AS ar_action_planned,
    CASE l.denial_path
      WHEN 'void' THEN l.first_remit_at
      WHEN 'write_off' THEN date_add(l.first_remit_at, 30)
      WHEN 'patient' THEN date_add(l.first_remit_at, 10 + CAST(floor(l.r_patientlag * 21 / 1000000) AS INT))
      WHEN 'rebill'
        THEN CASE WHEN l.second_submit_at IS NULL
                  THEN date_add(l.first_remit_at, 15 + CAST(floor(l.r_worklag * 26 / 1000000) AS INT)) END
      WHEN 'correct'
        THEN CASE WHEN l.second_submit_at IS NULL THEN date_add(l.first_remit_at, l.corrected_claim_window_days)
                  WHEN l.second_outcome = 'denied' THEN date_add(l.second_remit_at, 30) END
      WHEN 'appeal'
        THEN CASE WHEN l.appeal1_filed_at IS NULL THEN date_add(l.first_remit_at, l.appeal_window_days)
                  WHEN l.appeal1_result = 'upheld' AND l.appeal2_filed_at IS NULL THEN l.appeal1_decided_at
                  WHEN l.appeal2_result = 'upheld' THEN l.appeal2_decided_at END
    END AS ar_action_planned_at
  FROM lines_fifth l
)
SELECT
  claim_id,
  line_number,
  patient_token,
  CAST(NULL AS STRING) AS encounter_id,
  'synthetic_feed_v1' AS source_system,
  TRUE AS is_synthetic,
  as_of_date,
  'synthetic_feed_v1' AS feed_version,
  payer_id,
  payer,
  plan_id,
  plan_type,
  plan_name,
  template_id,
  department,
  service_line,
  place_of_service_code,
  concat('PRV-', dept_code, '-', provider_no) AS provider_key,
  concat(department, ' provider ', provider_no) AS rendering_provider,
  cpt_code,
  modifiers,
  units,
  primary_dx_code,
  service_date,
  submission_lag_days,
  billed_amount,
  expected_allowed_amount,
  expected_patient_resp_amount,
  expected_payment_amount,
  CAST(billed_amount - expected_allowed_amount AS DECIMAL(12, 2)) AS contractual_adjustment_amount,
  prior_auth_required,
  prior_auth_status,
  auth_on_file,
  clinical_notes_on_file,
  necessity_supported,
  timely_filing_proof_on_file,
  policy_id,
  planted_rule,
  carc_code,
  group_code,
  rarc_code,
  has_evidence,
  CASE WHEN first_submit_at < as_of_date THEN first_submit_at END AS first_submit_date,
  CASE WHEN first_remit_at < as_of_date THEN first_remit_at END AS first_remit_date,
  CASE WHEN second_submit_at < as_of_date THEN second_submit_at END AS second_submit_date,
  CASE WHEN second_submit_at < as_of_date THEN CASE WHEN denial_path = 'rebill' THEN '1' ELSE '7' END END
    AS second_frequency_code,
  CASE WHEN second_remit_at < as_of_date THEN second_remit_at END AS second_remit_date,
  CASE WHEN second_remit_at < as_of_date THEN second_outcome END AS second_outcome,
  CASE WHEN appeal1_filed_at < as_of_date THEN appeal1_filed_at END AS appeal1_filed_date,
  CASE WHEN appeal1_decided_at < as_of_date THEN appeal1_decided_at END AS appeal1_decision_date,
  CASE WHEN appeal1_decided_at < as_of_date THEN appeal1_result END AS appeal1_outcome,
  CASE WHEN appeal2_filed_at < as_of_date THEN appeal2_filed_at END AS appeal2_filed_date,
  CASE WHEN appeal2_decided_at < as_of_date THEN appeal2_decided_at END AS appeal2_decision_date,
  CASE WHEN appeal2_decided_at < as_of_date THEN appeal2_result END AS appeal2_outcome,
  CASE WHEN ar_action_planned_at < as_of_date THEN ar_action_planned END AS ar_action,
  CASE WHEN ar_action_planned_at < as_of_date THEN ar_action_planned_at END AS ar_action_date
FROM lines_ar
