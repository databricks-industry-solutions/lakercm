#!/usr/bin/env python3
"""Create the LakeRCM metric views (semantic layer) on top of the
analytics gold tables.

WHY THIS EXISTS:
    Metric views (`CREATE VIEW ... WITH METRICS LANGUAGE YAML`) are not a
    Databricks Asset Bundle resource type, so they can't ride the pipelines
    bundle. Same pattern as scripts/grant_catalog_perms.py: idempotent SQL
    issued via the app warehouse, wired as a deploy post-step
    (bundle_registry.py: pipelines.post += semantic_layer).

WHAT IT CREATES (all CREATE OR REPLACE — safe to re-run):
    review_metrics        over fact_review — accuracy semantics for the
                          Physician dashboard /summary + /trend and Genie.
                          Time dims are query-time only (no monthly
                          pre-aggregation, by design).
    document_ops_metrics  over fact_document_processing — auto-verification
                          rate, failure rate, pipeline latency stats, and
                          pending-backlog health.
    claims_coding_metrics over gold_claim_codes — claims-lifecycle KPIs:
                          clean-claim rate, invalid-code rate, coding
                          specificity (non-billable) rate, denial mix by
                          payer, prior-auth approval rate.
    7 trusted TVFs        review_accuracy_between, accuracy_by_document_type,
                          reviewer_performance, pending_review_backlog,
                          document_review_lookup, coding_quality_by_payer,
                          pending_queue_breakdown — certified computations
                          for direct SQL (the Genie space registers none
                          today; it reaches pending_queue_breakdown through an
                          example SQL). The 4 that return only aggregates get
                          an `account users` EXECUTE grant; the 3 whose output
                          carries raw names or emails get a REVOKE
                          (RAW_OUTPUT_FUNCTIONS). pending_queue_breakdown's
                          confidence columns use --auto-verdict-threshold.
    SELECT grants         `account users` SELECT on the metric views whose
                          dimensions expose no raw identifier
                          (READER_METRIC_VIEWS).
                          (invalid_code_detail lists documents, so it reads
                          the PHI-safe secure view and is created by
                          scripts/create_governance_layer.py instead.)

PREREQS:
    The analytics pipeline must have materialized fact_review and
    fact_document_processing, and the documents pipeline must have
    materialized gold_claim_codes, at least once (the view compiler resolves
    the source table). By default this script triggers one analytics update
    and waits. The documents pipeline runs only when gold_claim_codes is
    missing a current column, and then refreshes just the code-grounding
    tables, so a deploy never pushes a document backlog through
    ai_parse_document / ai_extract. --skip-pipeline-run skips both when the
    tables are known to exist.
    The analytics pipeline reads the lb_* mirror tables that the Lakebase
    change data feed writes. The feed needs the tables the reviewer app's
    migrations create, so on a new environment scripts/create_reverse_cdf.py
    creates it after the apps start, and the pipelines bundle's run of this
    script comes too early. Until the mirrors exist, this script skips the
    analytics pipeline run and the objects over its tables, and creates the
    rest. The apps bundle then re-runs it with --if-missing, which adds the
    skipped objects and does nothing once they exist.

Usage:
    source ~/.lakercm/<target>.env
    python3 scripts/create_semantic_layer.py [--skip-pipeline-run] [--if-missing] \\
        [--auto-verdict-threshold <bundle value>]
"""

from __future__ import annotations

import argparse
import math
import os
import sys

from databricks.sdk import WorkspaceClient

# Moved to _pipeline_run.py so the generator job's ehr_refresh task
# shares them. The old names stay: the call sites and tests use them.
from _pipeline_run import find_pipeline_id as _find_pipeline_id
from _pipeline_run import run_pipeline_update as _run_pipeline_update
from _warehouse_sql import execute, find_warehouse_id, table_columns

REVIEW_METRICS_DDL = """\
CREATE OR REPLACE VIEW {catalog}.{schema}.review_metrics
WITH METRICS LANGUAGE YAML AS $$
version: 1.1
comment: >-
  Review accuracy semantics for the Physician dashboard, Genie, and AI/BI.
  Source fact already excludes soft-deleted documents. Auto-verified rows are
  synthesized verdicts (always 'correct'); human/auto splits matter more than
  the blended numbers. Override metrics accrue from the Lakebase CDF mirror
  going forward (change-detection over CDC events).
source: {catalog}.{schema}.fact_review
fields:
  - name: review_date
    comment: UTC calendar date of the verdict.
    expr: to_date(convert_timezone('UTC', reviewed_at))
  - name: review_month
    comment: UTC month (yyyy-MM) of the verdict.
    expr: date_format(convert_timezone('UTC', reviewed_at), 'yyyy-MM')
  - name: verdict
    comment: correct | partially_correct | incorrect; automated rows are always correct.
    expr: verdict
  - name: is_automated
    comment: TRUE = system auto-verification, FALSE = human review.
    expr: is_automated
  - name: reviewer_email
    comment: Raw reviewer identity; <automated> for system rows; legacy rows may be numeric SCIM ids.
    expr: reviewer_email
  - name: document_type
    comment: Business document category; NULL = untyped.
    expr: document_type
measures:
  - name: review_count
    comment: Verdict rows across both channels (not distinct documents).
    expr: COUNT(1)
  - name: documents_reviewed
    comment: Distinct documents - use for document counts.
    expr: COUNT(DISTINCT document_id)
  - name: correct_count
    comment: Verdicts marked correct.
    expr: COUNT_IF(verdict = 'correct')
  - name: partially_correct_count
    comment: Verdicts marked partially_correct.
    expr: COUNT_IF(verdict = 'partially_correct')
  - name: incorrect_count
    comment: Verdicts marked incorrect.
    expr: COUNT_IF(verdict = 'incorrect')
  - name: accuracy_pct
    comment: Blended pct correct across channels; inflated by automated rows - prefer human_accuracy_pct.
    expr: ROUND(100.0 * COUNT_IF(verdict = 'correct') / NULLIF(COUNT(1), 0), 1)
  - name: human_review_count
    comment: Count of human reviews.
    expr: COUNT_IF(NOT is_automated)
  - name: auto_review_count
    comment: Count of automated verdicts.
    expr: COUNT_IF(is_automated)
  - name: human_accuracy_pct
    comment: Pct of human reviews marked correct - the default accuracy.
    expr: ROUND(100.0 * COUNT_IF(verdict = 'correct' AND NOT is_automated)
          / NULLIF(COUNT_IF(NOT is_automated), 0), 1)
  - name: auto_accuracy_pct
    comment: Always 100 by construction; sanity check only.
    expr: ROUND(100.0 * COUNT_IF(verdict = 'correct' AND is_automated)
          / NULLIF(COUNT_IF(is_automated), 0), 1)
  - name: override_rate_pct
    comment: Pct of human reviews later overridden; accrues only since 2026-06-10.
    expr: ROUND(100.0 * COUNT_IF(was_overridden AND NOT is_automated)
          / NULLIF(COUNT_IF(NOT is_automated), 0), 1)
  - name: avg_fields_corrected
    comment: Avg fields corrected per imperfect human review.
    expr: ROUND(AVG(CASE WHEN NOT is_automated AND verdict <> 'correct'
          THEN COALESCE(fields_corrected_count, 0) END), 2)
  - name: correction_rate_pct
    comment: Pct of human reviews with at least one field correction.
    expr: ROUND(100.0 * COUNT_IF(COALESCE(fields_corrected_count, 0) > 0)
          / NULLIF(COUNT_IF(NOT is_automated), 0), 1)
  - name: avg_turnaround_seconds
    comment: Mean extraction-to-first-review latency, seconds (human only).
    expr: ROUND(AVG(turnaround_seconds), 1)
  - name: median_turnaround_seconds
    comment: Median human review turnaround, seconds.
    expr: ROUND(MEDIAN(turnaround_seconds), 1)
  - name: p90_turnaround_seconds
    comment: 90th-percentile human review turnaround, seconds.
    expr: ROUND(percentile(turnaround_seconds, 0.9), 1)
$$
"""

DOCUMENT_OPS_METRICS_DDL = """\
CREATE OR REPLACE VIEW {catalog}.{schema}.document_ops_metrics
WITH METRICS LANGUAGE YAML AS $$
version: 1.1
comment: >-
  Document lifecycle operations: auto-verification rate (share of extracted
  documents that skipped human review), failure rate, extraction-pipeline
  latency, and pending-review backlog health. Source fact already excludes
  soft-deleted documents. 'Extracted' means a terminal status
  (auto_verified / pending / failed).
source: {catalog}.{schema}.fact_document_processing
fields:
  - name: processed_date
    comment: UTC calendar date extraction completed.
    expr: to_date(convert_timezone('UTC', processing_timestamp))
  - name: current_status
    comment: processing | pending (backlog) | auto_verified | failed.
    expr: current_status
  - name: document_type
    comment: Business document category; NULL = untyped.
    expr: document_type
  - name: uploader_email
    comment: Email of the uploading user.
    expr: uploader_email
measures:
  - name: document_count
    comment: Live documents (soft-deleted excluded upstream).
    expr: COUNT(1)
  - name: auto_verification_rate_pct
    comment: Auto-verified share of extracted docs (terminal statuses only).
    expr: ROUND(100.0 * COUNT_IF(current_status = 'auto_verified')
          / NULLIF(COUNT_IF(current_status IN ('auto_verified', 'pending', 'failed')), 0), 1)
  - name: failure_rate_pct
    comment: Failed share of extracted docs (terminal statuses only).
    expr: ROUND(100.0 * COUNT_IF(current_status = 'failed')
          / NULLIF(COUNT_IF(current_status IN ('auto_verified', 'pending', 'failed')), 0), 1)
  - name: pipeline_total
    comment: Documents with a measurable upload-to-extraction latency.
    expr: COUNT(pipeline_seconds)
  - name: pipeline_avg_seconds
    comment: Mean upload-to-extraction latency, seconds.
    expr: ROUND(AVG(pipeline_seconds), 1)
  - name: pipeline_min_seconds
    comment: Fastest upload-to-extraction latency, seconds.
    expr: ROUND(MIN(pipeline_seconds), 1)
  - name: pipeline_max_seconds
    comment: Slowest upload-to-extraction latency, seconds.
    expr: ROUND(MAX(pipeline_seconds), 1)
  - name: pipeline_median_seconds
    comment: Median (typical) upload-to-extraction latency, seconds.
    expr: ROUND(MEDIAN(pipeline_seconds), 1)
  - name: pipeline_p90_seconds
    comment: 90th-percentile upload-to-extraction latency, seconds.
    expr: ROUND(percentile(pipeline_seconds, 0.9), 1)
  - name: pending_backlog_count
    comment: Documents awaiting human review.
    expr: COUNT_IF(current_status = 'pending')
  - name: oldest_pending_age_hours
    comment: Age of the oldest pending document, hours.
    expr: MAX(CASE WHEN current_status = 'pending'
          THEN ROUND(timestampdiff(MINUTE, processing_timestamp, current_timestamp()) / 60.0, 1) END)
$$
"""

AGENT_PROPOSAL_METRICS_DDL = """\
CREATE OR REPLACE VIEW {catalog}.{schema}.agent_proposal_metrics
WITH METRICS LANGUAGE YAML AS $$
version: 1.1
comment: >-
  Whether agent-assisted review is working. Acceptance rate alone is
  self-confirming: a plausible suggestion beside an Approve button manufactures
  agreement, so a high rate is equally consistent with a good assistant and with
  reviewers who stopped reading. The correctness measures separate them, and
  automation_bias_pct is the one that matters. Correctness is available only
  where ground truth exists (scoreable_count) - missing_member_id has no code
  answer, so prefer the _pct measures, which are already scoped to gradeable
  rows. Withheld rows are the deliberate control arm and are INCLUDED here;
  filter on was_shown to model what a reviewer actually saw.
source: {catalog}.{schema}.fact_agent_proposal
fields:
  - name: proposed_date
    comment: UTC calendar date the proposal was made.
    expr: to_date(convert_timezone('UTC', proposed_at))
  - name: proposed_month
    comment: UTC month (yyyy-MM) the proposal was made.
    expr: date_format(convert_timezone('UTC', proposed_at), 'yyyy-MM')
  - name: review_reason
    comment: Why the pipeline held the document - invalid_code | non_billable_code | missing_member_id | agent_initiated.
    expr: review_reason
  - name: resolution
    comment: deterministic (one option) | needs_judgment (document decides) | not_resolvable (nothing to propose).
    expr: resolution
  - name: disposition
    comment: pending | accepted | modified | rejected | declined | superseded.
    expr: disposition
  - name: source
    comment: agent_triage (batch first pass) | agent_pane (in-document assistant).
    expr: source
  - name: was_shown
    comment: FALSE = withheld as the control arm; its document was reviewed unassisted.
    expr: was_shown
  - name: document_type
    comment: Business document category; NULL = untyped.
    expr: document_type
  - name: model
    comment: Serving endpoint that produced the proposal; NULL for shortlist-only triage rows.
    expr: model
measures:
  - name: proposal_count
    comment: Proposal rows, including withheld and declined ones.
    expr: COUNT(1)
  - name: documents_with_proposals
    comment: Distinct documents that received at least one proposal.
    expr: COUNT(DISTINCT document_id)
  - name: shown_count
    comment: Proposals a reviewer could actually see (excludes the control arm).
    expr: COUNT_IF(was_shown)
  - name: declined_count
    comment: Proposals where the agent correctly refused to supply a value.
    expr: COUNT_IF(was_declined)
  - name: dispositioned_count
    comment: Proposals a reviewer acted on - the acceptance denominator.
    expr: COUNT_IF(was_dispositioned)
  - name: accepted_count
    comment: Applied as proposed.
    expr: COUNT_IF(disposition = 'accepted')
  - name: modified_count
    comment: Applied, but the reviewer changed the value - the finding was kept, the answer was not.
    expr: COUNT_IF(disposition = 'modified')
  - name: rejected_count
    comment: Declined by the reviewer.
    expr: COUNT_IF(disposition = 'rejected')
  - name: acceptance_pct
    comment: Pct of acted-on proposals applied as proposed. The WEAK measure - read it with automation_bias_pct.
    expr: ROUND(100.0 * COUNT_IF(disposition = 'accepted')
          / NULLIF(COUNT_IF(was_dispositioned), 0), 1)
  - name: scoreable_count
    comment: Proposals with ground truth, so correctness can be judged at all.
    expr: COUNT_IF(is_scoreable)
  - name: proposal_correct_pct
    comment: Pct of gradeable proposals that were actually right, regardless of what the reviewer did.
    expr: ROUND(100.0 * COUNT_IF(proposal_correct)
          / NULLIF(COUNT_IF(is_scoreable), 0), 1)
  - name: outcome_correct_pct
    comment: Pct of gradeable proposals whose FINAL value was right - includes reviewer fixes.
    expr: ROUND(100.0 * COUNT_IF(outcome_correct)
          / NULLIF(COUNT_IF(is_scoreable), 0), 1)
  - name: automation_bias_pct
    comment: Pct of gradeable acted-on proposals ACCEPTED WHILE WRONG. The headline risk measure - rubber-stamping.
    expr: ROUND(100.0 * COUNT_IF(automation_bias)
          / NULLIF(COUNT_IF(is_scoreable AND was_dispositioned), 0), 1)
  - name: human_caught_it_pct
    comment: Pct of gradeable acted-on proposals that were wrong AND rejected or modified - the reviewer working.
    expr: ROUND(100.0 * COUNT_IF(human_caught_it)
          / NULLIF(COUNT_IF(is_scoreable AND was_dispositioned), 0), 1)
  - name: reviewer_overcorrected_pct
    comment: Pct of gradeable acted-on proposals that were right but rejected or modified anyway.
    expr: ROUND(100.0 * COUNT_IF(reviewer_overcorrected)
          / NULLIF(COUNT_IF(is_scoreable AND was_dispositioned), 0), 1)
  - name: avg_seconds_to_disposition
    comment: Avg seconds between the proposal and the reviewer acting on it.
    expr: ROUND(AVG(seconds_to_disposition), 1)
$$
"""


CLAIMS_CODING_METRICS_DDL = """\
CREATE OR REPLACE VIEW {catalog}.{schema}.claims_coding_metrics
WITH METRICS LANGUAGE YAML AS $$
version: 1.1
comment: >-
  Claims-lifecycle coding semantics over the grounded code-validation facts.
  Every extracted ICD-10-CM / CPT-HCPCS code is matched against the reference
  terminology (ref_icd10_cm / ref_cpt_hcpcs), so these measures describe
  submit-readiness rather than extraction confidence. Rate measures whose name
  ends in _rate_pct count only CODED documents (those carrying at least one
  code-shaped identifier); documents with no codes are excluded from those
  denominators by construction.
source: {catalog}.{schema}.gold_claim_codes
fields:
  - name: processed_date
    comment: UTC calendar date extraction completed.
    expr: to_date(convert_timezone('UTC', extracted_at))
  - name: document_type
    comment: ai_classify document category (denial_management, prior_authorization, ...).
    expr: document_type
  - name: payer
    comment: Payer / insurer plucked from the extracted identifiers; NULL when absent.
    expr: payer
  - name: auth_status
    comment: Lower-cased authorization status (approved, pending, denied); NULL when absent.
    expr: auth_status
  - name: coding_outcome
    comment: clean | invalid_code | non_billable_only | no_codes - submit-readiness bucket.
    expr: CASE WHEN codes_total = 0 THEN 'no_codes'
               WHEN codes_invalid > 0 THEN 'invalid_code'
               WHEN codes_non_billable > 0 THEN 'non_billable_only'
               ELSE 'clean' END
  - name: denial_category
    comment: >-
      CARC-coded denial category (authorization, medical_necessity,
      coding_billing, eligibility, timely_filing, ...). NULL when the document
      carries no denial reason; other when a reason is present but uncoded. The
      structured, non-PHI substitute for the free-text denial_reason.
    expr: denial_category
  - name: denial_carc_code
    comment: CARC (X12 835 Claim Adjustment Reason Code) the denial reason was coded to; NULL when uncoded.
    expr: denial_carc_code
measures:
  - name: document_count
    comment: Documents in scope, coded or not.
    expr: COUNT(1)
  - name: coded_document_count
    comment: Documents carrying at least one grounded code - the rate denominator.
    expr: COUNT_IF(codes_total > 0)
  - name: clean_claim_rate_pct
    comment: Pct of coded documents whose every code is valid and billable. The headline submit-readiness KPI.
    expr: ROUND(100.0 * COUNT_IF(is_clean_claim) / NULLIF(COUNT_IF(codes_total > 0), 0), 1)
  - name: invalid_code_rate_pct
    comment: Pct of coded documents carrying at least one code absent from the reference terminology.
    expr: ROUND(100.0 * COUNT_IF(has_invalid_code) / NULLIF(COUNT_IF(codes_total > 0), 0), 1)
  - name: non_billable_rate_pct
    comment: Pct of coded documents carrying a non-billable parent code - a coding-specificity denial driver.
    expr: ROUND(100.0 * COUNT_IF(codes_non_billable > 0) / NULLIF(COUNT_IF(codes_total > 0), 0), 1)
  - name: codes_extracted
    comment: Total distinct grounded codes across all documents in scope - a code named by several fields of one document counts once.
    expr: SUM(codes_total)
  - name: codes_invalid_total
    comment: Total distinct codes that failed terminology validation.
    expr: SUM(codes_invalid)
  - name: avg_codes_per_document
    comment: Mean distinct grounded codes per coded document.
    expr: ROUND(SUM(codes_total) / NULLIF(COUNT_IF(codes_total > 0), 0), 2)
  - name: denial_count
    comment: Documents classified as denial_management.
    expr: COUNT_IF(document_type = 'denial_management')
  - name: denial_rate_pct
    comment: Pct of all documents in scope that are denials.
    expr: ROUND(100.0 * COUNT_IF(document_type = 'denial_management') / NULLIF(COUNT(1), 0), 1)
  - name: denial_reason_count
    comment: Documents carrying a denial reason (coded or not) - the denominator for denial_coding_rate_pct.
    expr: COUNT(denial_category)
  - name: denial_coding_rate_pct
    comment: >-
      Pct of documents with a denial reason that were coded to a CARC (i.e. not
      category other). Low values mean the coding rules need extending, not that
      denials are rare.
    expr: >-
      ROUND(100.0 * COUNT_IF(denial_category IS NOT NULL AND denial_category <> 'other')
        / NULLIF(COUNT(denial_category), 0), 1)
  - name: prior_auth_count
    comment: Documents carrying an authorization status.
    expr: COUNT(auth_status)
  - name: prior_auth_approval_rate_pct
    comment: >-
      Pct of documents carrying an auth status where that status is an approval.
      auth_status is free text plucked verbatim from documents, so the match is
      ANCHORED and excludes negations - an unanchored 'approv' substring counts
      'not approved', 'pending approval' and 'approval denied' as approvals and
      materially overstates this KPI.
    expr: >-
      ROUND(100.0 * COUNT_IF(auth_status RLIKE '^approv'
        AND NOT (auth_status RLIKE
          '(^|[^a-z])(denied|denial|deny|rejected|reject|not|never|revoked)([^a-z]|$)'))
        / NULLIF(COUNT(auth_status), 0), 1)
  - name: billed_amount_total
    comment: Sum of plucked billed amounts; NULL-safe, only parseable amounts contribute.
    expr: ROUND(SUM(billed_amount), 2)
  - name: auto_verified_count
    comment: Documents auto-verified by the confidence threshold (no human review).
    expr: COUNT_IF(is_automated)
$$
"""

# =============================================================================
# Trusted UC SQL functions (Genie trusted assets)
# =============================================================================
# Certified table-valued functions over the gold tables. Each function COMMENT
# starts with TRUSTED: + purpose + sample questions — that text is Genie's
# matching surface. Bodies restate the metric-view formulas verbatim (plain
# SQL over fact/dim tables; MEASURE() inside a TVF body is undocumented, so
# the metric views are deliberately not used here). Space viewers need
# EXECUTE per function (the schema grant lacks it) — granted after each
# CREATE below. DDL comments must stay apostrophe-free and .format()-safe
# (no stray braces). Genie certified-answer functions reject DATE-typed
# arguments (INVALID_CERTIFIED_ANSWER_FUNCTION at question time) — date
# params are STRING in YYYY-MM-DD form, cast in the body; numeric
# thresholds are INT. Genie may invoke OPTIONAL params with the literal
# string 'NULL' (not SQL NULL) — optional-param bodies must tolerate
# NULL/'NULL'/''/malformed via try_to_date()/explicit guards or the
# message FAILs with CAST_INVALID_INPUT.
# =============================================================================

REVIEW_ACCURACY_BETWEEN_DDL = """\
CREATE OR REPLACE FUNCTION {catalog}.{schema}.review_accuracy_between(
  start_date STRING COMMENT 'Window start - inclusive UTC review date as YYYY-MM-DD. For a whole month use the first day, e.g. 2026-04-01.',
  end_date   STRING COMMENT 'Window end - inclusive UTC review date as YYYY-MM-DD. For a whole month use the last day, e.g. 2026-04-30.'
)
RETURNS TABLE(
  human_reviews              BIGINT COMMENT 'Human review verdicts in the window (one current verdict per human-reviewed document).',
  documents_reviewed         BIGINT COMMENT 'Distinct documents with a human review in the window.',
  human_accuracy_pct         DOUBLE COMMENT 'Percent of human reviews with verdict correct, 1 decimal. NULL when the window has no human reviews.',
  correct_verdicts           BIGINT COMMENT 'Human verdicts marked correct.',
  partially_correct_verdicts BIGINT COMMENT 'Human verdicts marked partially_correct.',
  incorrect_verdicts         BIGINT COMMENT 'Human verdicts marked incorrect.'
)
COMMENT 'TRUSTED: certified human review accuracy for a date window - review volume, distinct documents, accuracy percent and full verdict mix. Human channel only; automated verdicts are excluded because they are always correct by construction. Answers questions like: What was our review accuracy in April 2026? How many documents did physicians review last month? How many incorrect verdicts did we get between two dates?'
RETURN
  SELECT
    COUNT(*)                                AS human_reviews,
    COUNT(DISTINCT document_id)             AS documents_reviewed,
    CAST(ROUND(100.0 * COUNT_IF(verdict = 'correct') / NULLIF(COUNT(*), 0), 1) AS DOUBLE) AS human_accuracy_pct,
    COUNT_IF(verdict = 'correct')           AS correct_verdicts,
    COUNT_IF(verdict = 'partially_correct') AS partially_correct_verdicts,
    COUNT_IF(verdict = 'incorrect')         AS incorrect_verdicts
  FROM {catalog}.{schema}.fact_review
  WHERE NOT is_automated
    AND to_date(convert_timezone('UTC', reviewed_at)) BETWEEN to_date(start_date) AND to_date(end_date)
"""

ACCURACY_BY_DOCUMENT_TYPE_DDL = """\
CREATE OR REPLACE FUNCTION {catalog}.{schema}.accuracy_by_document_type(
  start_date STRING DEFAULT NULL COMMENT 'Optional window start - inclusive UTC review date as YYYY-MM-DD. NULL = no lower bound (all time).',
  end_date   STRING DEFAULT NULL COMMENT 'Optional window end - inclusive UTC review date as YYYY-MM-DD. NULL = no upper bound (all time).'
)
RETURNS TABLE(
  document_type              STRING COMMENT 'Business document category; documents with no type are reported as untyped. Values are case-sensitive: referral, Medical Record, Insurance Document, Other.',
  human_reviews              BIGINT COMMENT 'Human review verdicts for this type in the window.',
  documents_reviewed         BIGINT COMMENT 'Distinct human-reviewed documents for this type.',
  human_accuracy_pct         DOUBLE COMMENT 'Percent of human reviews with verdict correct, 1 decimal.',
  partially_correct_verdicts BIGINT COMMENT 'Human verdicts marked partially_correct.',
  incorrect_verdicts         BIGINT COMMENT 'Human verdicts marked incorrect.'
)
COMMENT 'TRUSTED: certified human review accuracy broken down by document type, worst type first, for an optional inclusive UTC review-date window (defaults = all time). NULL document types are grouped as untyped. Human channel only - automated verdicts are excluded. Answers questions like: Which document types have the lowest extraction accuracy? Break down review accuracy by document type for May 2026. How many referral reviews were marked incorrect?'
RETURN
  SELECT
    COALESCE(document_type, 'untyped')      AS document_type,
    COUNT(*)                                AS human_reviews,
    COUNT(DISTINCT document_id)             AS documents_reviewed,
    CAST(ROUND(100.0 * COUNT_IF(verdict = 'correct') / NULLIF(COUNT(*), 0), 1) AS DOUBLE) AS human_accuracy_pct,
    COUNT_IF(verdict = 'partially_correct') AS partially_correct_verdicts,
    COUNT_IF(verdict = 'incorrect')         AS incorrect_verdicts
  FROM {catalog}.{schema}.fact_review
  WHERE NOT is_automated
    AND (try_to_date(start_date) IS NULL
         OR to_date(convert_timezone('UTC', reviewed_at)) >= try_to_date(start_date))
    AND (try_to_date(end_date) IS NULL
         OR to_date(convert_timezone('UTC', reviewed_at)) <= try_to_date(end_date))
  GROUP BY COALESCE(document_type, 'untyped')
  ORDER BY human_accuracy_pct ASC, human_reviews DESC
"""

REVIEWER_PERFORMANCE_DDL = """\
CREATE OR REPLACE FUNCTION {catalog}.{schema}.reviewer_performance(
  reviewer_email_filter STRING DEFAULT NULL COMMENT 'Optional exact reviewer email to filter to, matched case-insensitively. NULL (default) = all human reviewers. The automated channel is never included.'
)
RETURNS TABLE(
  reviewer_email            STRING COMMENT 'Raw reviewer identity; legacy rows may hold a numeric SCIM id instead of an email (display as Legacy reviewer #<id>).',
  reviews                   BIGINT COMMENT 'Human review verdicts by this reviewer.',
  documents_reviewed        BIGINT COMMENT 'Distinct documents this reviewer reviewed.',
  pct_marked_correct        DOUBLE COMMENT 'Percent of reviews by this reviewer with verdict correct, 1 decimal. Measures extraction quality on the documents they reviewed, not reviewer skill.',
  correction_rate_pct       DOUBLE COMMENT 'Percent of their reviews that submitted at least one field correction, 1 decimal.',
  median_turnaround_minutes DOUBLE COMMENT 'Median extraction-to-first-review latency in minutes, 1 decimal.',
  avg_turnaround_minutes    DOUBLE COMMENT 'Mean extraction-to-first-review latency in minutes, 1 decimal.'
)
COMMENT 'TRUSTED: certified per-reviewer performance table - review volume, distinct documents, percent marked correct, correction rate, and median plus average turnaround in minutes. Human reviews only; the automated channel is excluded. Most active reviewer first. Answers questions like: How many reviews has a given physician completed and what share did they mark correct? Who are our most active reviewers? What is the median review turnaround per reviewer?'
RETURN
  SELECT
    reviewer_email,
    COUNT(*)                    AS reviews,
    COUNT(DISTINCT document_id) AS documents_reviewed,
    CAST(ROUND(100.0 * COUNT_IF(verdict = 'correct') / NULLIF(COUNT(*), 0), 1) AS DOUBLE)                     AS pct_marked_correct,
    CAST(ROUND(100.0 * COUNT_IF(COALESCE(fields_corrected_count, 0) > 0) / NULLIF(COUNT(*), 0), 1) AS DOUBLE) AS correction_rate_pct,
    CAST(ROUND(MEDIAN(turnaround_seconds) / 60.0, 1) AS DOUBLE) AS median_turnaround_minutes,
    CAST(ROUND(AVG(turnaround_seconds) / 60.0, 1) AS DOUBLE)    AS avg_turnaround_minutes
  FROM {catalog}.{schema}.fact_review
  WHERE NOT is_automated
    AND reviewer_email <> '<automated>'
    AND (reviewer_email_filter IS NULL
         OR trim(upper(reviewer_email_filter)) IN ('NULL', '')
         OR lower(reviewer_email) = lower(reviewer_email_filter))
  GROUP BY reviewer_email
  ORDER BY reviews DESC
"""

PENDING_REVIEW_BACKLOG_DDL = """\
CREATE OR REPLACE FUNCTION {catalog}.{schema}.pending_review_backlog(
  min_age_hours INT DEFAULT 0 COMMENT 'Only return documents whose backlog age is at least this many whole hours, e.g. 48 for older than two days. 0 (default) = the whole backlog.'
)
RETURNS TABLE(
  document_id    STRING    COMMENT 'Document UUID; join key to dim_document.',
  document_name  STRING    COMMENT 'Human-readable file name of the waiting document.',
  document_type  STRING    COMMENT 'Business document category; untyped when no type is set.',
  uploader_email STRING    COMMENT 'Email of the user who uploaded the document.',
  extracted_at   TIMESTAMP COMMENT 'UTC timestamp extraction completed - backlog age is measured from this milestone.',
  age_hours      DOUBLE    COMMENT 'Hours the document has been awaiting human review, 1 decimal.',
  age_days       DOUBLE    COMMENT 'Days the document has been awaiting human review, 1 decimal.'
)
COMMENT 'TRUSTED: certified pending-review backlog listing - every live document with status pending (extracted, awaiting human review), with age in hours and days measured from extraction completion, oldest first. Optional minimum-age filter in hours. Answers questions like: Which documents have been waiting for review for more than 48 hours? What is sitting in the review queue right now? Which pending documents are the oldest?'
RETURN
  SELECT
    p.document_id,
    d.document_name,
    COALESCE(p.document_type, 'untyped') AS document_type,
    p.uploader_email,
    p.processing_timestamp               AS extracted_at,
    CAST(ROUND(timestampdiff(MINUTE, p.processing_timestamp, current_timestamp()) / 60.0, 1) AS DOUBLE) AS age_hours,
    CAST(ROUND(timestampdiff(HOUR, p.processing_timestamp, current_timestamp()) / 24.0, 1) AS DOUBLE)   AS age_days
  FROM {catalog}.{schema}.fact_document_processing p
  JOIN {catalog}.{schema}.dim_document d
    ON d.document_id = p.document_id
  WHERE p.current_status = 'pending'
    AND timestampdiff(MINUTE, p.processing_timestamp, current_timestamp()) / 60.0 >= COALESCE(min_age_hours, 0)
  ORDER BY p.processing_timestamp ASC
"""

DOCUMENT_REVIEW_LOOKUP_DDL = """\
CREATE OR REPLACE FUNCTION {catalog}.{schema}.document_review_lookup(
  name_search STRING COMMENT 'Full or partial document name, matched case-insensitively anywhere in the file name. Pass any distinctive fragment of the name.'
)
RETURNS TABLE(
  document_id        STRING    COMMENT 'Document UUID; join key to dim_document.',
  document_name      STRING    COMMENT 'Human-readable file name.',
  document_type      STRING    COMMENT 'Business document category; untyped when no type is set.',
  current_status     STRING    COMMENT 'Lifecycle status: processing, pending, auto_verified, or failed.',
  uploader_email     STRING    COMMENT 'Email of the uploading user.',
  uploaded_at        TIMESTAMP COMMENT 'UTC upload milestone.',
  extracted_at       TIMESTAMP COMMENT 'UTC extraction-complete milestone; NULL while still processing.',
  pipeline_minutes   DOUBLE    COMMENT 'Upload-to-extraction latency in minutes, 1 decimal; NULL when not measurable.',
  human_verdict      STRING    COMMENT 'Current human verdict (correct, partially_correct, incorrect); NULL when never human-reviewed.',
  reviewer           STRING    COMMENT 'Human reviewer identity; legacy numeric SCIM ids shown as Legacy reviewer #<id>; NULL when never human-reviewed.',
  human_reviewed_at  TIMESTAMP COMMENT 'UTC timestamp of the human verdict; NULL when never human-reviewed.',
  turnaround_minutes DOUBLE    COMMENT 'Extraction-to-first-human-review latency in minutes, 1 decimal; NULL when never human-reviewed.',
  reviewer_reasoning STRING    COMMENT 'Free-text explanation of the human verdict; NULL when never human-reviewed or not provided.'
)
COMMENT 'TRUSTED: certified per-document lookup by full or partial document name (case-insensitive). One row per matching live document with lifecycle status, uploader, milestone timestamps, pipeline latency, and - when a human review exists - the verdict, reviewer, turnaround and reasoning. Newest upload first; live documents only. Answers questions like: What is the status of a specific document? Who reviewed a given document and what was the verdict? Was a particular document auto-verified or human reviewed?'
RETURN
  SELECT
    d.document_id,
    d.document_name,
    COALESCE(d.document_type, 'untyped') AS document_type,
    p.current_status,
    d.uploader_email,
    d.upload_timestamp                   AS uploaded_at,
    p.processing_timestamp               AS extracted_at,
    CAST(ROUND(p.pipeline_seconds / 60.0, 1) AS DOUBLE)    AS pipeline_minutes,
    fr.verdict                           AS human_verdict,
    CASE WHEN fr.reviewer_email RLIKE '^[0-9]+$'
         THEN CONCAT('Legacy reviewer #', fr.reviewer_email)
         ELSE fr.reviewer_email END      AS reviewer,
    fr.reviewed_at                       AS human_reviewed_at,
    CAST(ROUND(fr.turnaround_seconds / 60.0, 1) AS DOUBLE) AS turnaround_minutes,
    fr.reasoning                         AS reviewer_reasoning
  FROM {catalog}.{schema}.dim_document d
  LEFT JOIN {catalog}.{schema}.fact_document_processing p
    ON p.document_id = d.document_id
  LEFT JOIN {catalog}.{schema}.fact_review fr
    ON fr.document_id = d.document_id
   AND NOT fr.is_automated
  WHERE d.is_deleted = FALSE
    AND d.document_name ILIKE '%' || name_search || '%'
  ORDER BY d.upload_timestamp DESC
"""

CODING_QUALITY_BY_PAYER_DDL = """\
CREATE OR REPLACE FUNCTION {catalog}.{schema}.coding_quality_by_payer(
  start_date STRING DEFAULT NULL COMMENT 'Optional window start - inclusive UTC extraction date as YYYY-MM-DD. NULL = no lower bound (all time).',
  end_date   STRING DEFAULT NULL COMMENT 'Optional window end - inclusive UTC extraction date as YYYY-MM-DD. NULL = no upper bound (all time).'
)
RETURNS TABLE(
  payer                 STRING COMMENT 'Payer or insurer plucked from the extracted identifiers; documents with none are grouped as unknown.',
  coded_documents       BIGINT COMMENT 'Documents for this payer carrying at least one grounded code.',
  clean_claim_rate_pct  DOUBLE COMMENT 'Percent of coded documents whose every code is valid and billable, 1 decimal. Higher is better.',
  invalid_code_rate_pct DOUBLE COMMENT 'Percent of coded documents carrying at least one code absent from the reference terminology, 1 decimal.',
  non_billable_rate_pct DOUBLE COMMENT 'Percent of coded documents carrying a non-billable parent code, 1 decimal - a coding-specificity denial driver.',
  codes_extracted       BIGINT COMMENT 'Total grounded codes across this payer documents.',
  denial_documents      BIGINT COMMENT 'Documents for this payer classified as denial_management.'
)
COMMENT 'TRUSTED: certified claim coding quality by payer - clean-claim rate, invalid-code rate, coding-specificity rate and denial volume, worst clean-claim rate first, for an optional inclusive UTC extraction-date window (defaults = all time). Only documents carrying at least one grounded ICD-10 or CPT code are counted. Answers questions like: Which payer has the worst clean-claim rate? Break down coding quality by payer. Which payers send us the most invalid diagnosis codes?'
RETURN
  SELECT
    COALESCE(payer, 'unknown')  AS payer,
    COUNT_IF(codes_total > 0)   AS coded_documents,
    CAST(ROUND(100.0 * COUNT_IF(is_clean_claim) / NULLIF(COUNT_IF(codes_total > 0), 0), 1) AS DOUBLE)        AS clean_claim_rate_pct,
    CAST(ROUND(100.0 * COUNT_IF(has_invalid_code) / NULLIF(COUNT_IF(codes_total > 0), 0), 1) AS DOUBLE)      AS invalid_code_rate_pct,
    CAST(ROUND(100.0 * COUNT_IF(codes_non_billable > 0) / NULLIF(COUNT_IF(codes_total > 0), 0), 1) AS DOUBLE) AS non_billable_rate_pct,
    SUM(codes_total)            AS codes_extracted,
    COUNT_IF(document_type = 'denial_management') AS denial_documents
  FROM {catalog}.{schema}.gold_claim_codes
  WHERE (try_to_date(start_date) IS NULL
         OR to_date(convert_timezone('UTC', extracted_at)) >= try_to_date(start_date))
    AND (try_to_date(end_date) IS NULL
         OR to_date(convert_timezone('UTC', extracted_at)) <= try_to_date(end_date))
  GROUP BY COALESCE(payer, 'unknown')
  HAVING COUNT_IF(codes_total > 0) > 0
  ORDER BY clean_claim_rate_pct ASC, coded_documents DESC
"""

# The whole review queue as one row of counts:
# the question "why are these documents pending" without a document list, and
# without a document join key in gold_claim_codes_secure.
#   * Pending is the reviewer app's queue (reviewer_app/services/
#     lakehouse_db.py _STATUS_CASE_SQL, pending = effective_status pending AND
#     no review row), not fact_document_processing.current_status, which
#     still says pending after a human review.
#   * One gold_claim_codes row per path, newest extraction first. The tie keys
#     are a total order over every value the counts read (the SQL
#     comment on them says why the last one is a no-op today).
#   * COUNT(CASE ...) rather than COUNT_IF: COUNT gives 0 over an empty queue in
#     both Spark and the DuckDB harness (scripts/tests).
#   * {auto_verdict_threshold} is the deploy's configured value
#     (--auto-verdict-threshold); the template carries no number.
#   * The body reads base tables under the owner and returns counts only, so it
#     is granted like the other aggregate functions (not RAW_OUTPUT_FUNCTIONS).
PENDING_QUEUE_BREAKDOWN_DDL = """\
CREATE OR REPLACE FUNCTION {catalog}.{schema}.pending_queue_breakdown()
RETURNS TABLE(
  pending_documents     BIGINT COMMENT 'Live documents in the review queue: not failed, not auto-verified and not yet reviewed. Includes documents whose stored status is pending but that have no claim coding row (no_claim_row).',
  no_claim_row          BIGINT COMMENT 'Pending documents with no claim coding row: no extraction row matches their file path, and their stored status is pending. Counted in pending_documents.',
  with_claim_row        BIGINT COMMENT 'Pending documents with a claim coding row. no_claim_row + with_claim_row = pending_documents.',
  confidence_null       BIGINT COMMENT 'Of with_claim_row: no confidence score could be computed.',
  below_threshold       BIGINT COMMENT 'Of with_claim_row: confidence below threshold_used.',
  at_or_above_threshold BIGINT COMMENT 'Of with_claim_row: confidence at or above threshold_used, held for another review reason. confidence_null + below_threshold + at_or_above_threshold = with_claim_row.',
  invalid_codes         BIGINT COMMENT 'Of with_claim_row: at least one code absent from the reference terminology. Overlaps the three confidence columns.',
  threshold_used        DOUBLE COMMENT 'The configured auto-verify confidence threshold the confidence columns use.'
)
COMMENT 'TRUSTED: certified breakdown of the whole pending review queue as one row of document counts - how many pending documents have a claim coding row, how many of those have no confidence score, a score below the auto-verify threshold or a score at or above it, and how many carry an invalid code. Pending is the review queue definition: not failed, not auto-verified and not yet reviewed, including documents with a stored pending status and no claim coding row. Counts only, no document list. It reads the lakehouse, so it trails the live queue by the analytics refresh (minutes). Answers questions like: Why are documents sitting in the review queue? How many pending documents are below the confidence threshold? How many queued documents have no claim coding row?'
RETURN
  WITH claim AS (
    SELECT document_path, is_automated, confidence_score, codes_invalid
    FROM {catalog}.{schema}.gold_claim_codes
    QUALIFY ROW_NUMBER() OVER (
      PARTITION BY document_path
      ORDER BY extracted_at DESC NULLS LAST,
               confidence_score DESC NULLS LAST,
               -- A tie counts as held, never hidden as auto-verified. codes_invalid
               -- is one value per path (silver_validate_codes.sql:267,
               -- gold_claim_codes.sql:299-300), so the last key is a no-op today
               -- and keeps the pick deterministic if that changes.
               is_automated ASC NULLS FIRST,
               codes_invalid DESC NULLS LAST
    ) = 1
  ),
  queue AS (
    SELECT c.document_path, c.confidence_score, c.codes_invalid
    FROM {catalog}.{schema}.dim_document d
    LEFT JOIN claim c
      ON c.document_path = d.file_path
    WHERE NOT d.is_deleted
      AND NOT EXISTS (
        SELECT 1 FROM {catalog}.{schema}.silver_reviews r
        WHERE r.document_id = d.document_id
      )
      AND CASE
            WHEN d.processing_status = 'failed' THEN 'failed'
            WHEN c.document_path IS NULL THEN COALESCE(d.processing_status, 'processing')
            WHEN c.is_automated THEN 'auto_verified'
            ELSE 'pending'
          END = 'pending'
  )
  SELECT
    COUNT(*)                                                                  AS pending_documents,
    COUNT(CASE WHEN document_path IS NULL THEN 1 END)                         AS no_claim_row,
    COUNT(CASE WHEN document_path IS NOT NULL THEN 1 END)                     AS with_claim_row,
    COUNT(CASE WHEN document_path IS NOT NULL
                AND confidence_score IS NULL THEN 1 END)                      AS confidence_null,
    COUNT(CASE WHEN document_path IS NOT NULL
                AND confidence_score < {auto_verdict_threshold} THEN 1 END)   AS below_threshold,
    COUNT(CASE WHEN document_path IS NOT NULL
                AND confidence_score >= {auto_verdict_threshold} THEN 1 END)  AS at_or_above_threshold,
    COUNT(CASE WHEN document_path IS NOT NULL AND codes_invalid > 0 THEN 1 END) AS invalid_codes,
    CAST({auto_verdict_threshold} AS DOUBLE)                                  AS threshold_used
  FROM queue
"""

# Created in identifier-sorted order; each paired with a viewer EXECUTE grant,
# or a REVOKE for the RAW_OUTPUT_FUNCTIONS below.
# Genie's trusted assets. The name avoids "trusted" on purpose: CodeQL's
# sensitive-name heuristic reads it as a secret, and the function names this
# list carries are printed as step labels (scripts/_warehouse_sql.py).
GENIE_FUNCTIONS: list = [
    ("accuracy_by_document_type", ACCURACY_BY_DOCUMENT_TYPE_DDL),
    ("coding_quality_by_payer", CODING_QUALITY_BY_PAYER_DDL),
    ("document_review_lookup", DOCUMENT_REVIEW_LOOKUP_DDL),
    ("pending_queue_breakdown", PENDING_QUEUE_BREAKDOWN_DDL),
    ("pending_review_backlog", PENDING_REVIEW_BACKLOG_DDL),
    ("review_accuracy_between", REVIEW_ACCURACY_BETWEEN_DDL),
    ("reviewer_performance", REVIEWER_PERFORMANCE_DDL),
]
GRANT_EXECUTE_TMPL = (
    "GRANT EXECUTE ON FUNCTION {catalog}.{schema}.{fn} TO `account users`"
)

# The trusted functions whose OUTPUT carries a raw identifier:
# document_review_lookup and pending_review_backlog return raw
# document names and uploader emails, and document_review_lookup the reviewer
# and their free-text reasoning too; reviewer_performance returns raw reviewer
# emails. A SQL function body reads its tables with the function OWNER's
# privileges, so EXECUTE alone would hand any account user that output. They
# stay in the catalog for the owner's direct SQL use, and the Genie space
# registers none of them (genie_space_content.py). Each deploy REVOKEs instead
# of granting: only stopping the grant would leave the one earlier deploys made.
RAW_OUTPUT_FUNCTIONS = frozenset(
    {"document_review_lookup", "pending_review_backlog", "reviewer_performance"}
)
REVOKE_EXECUTE_TMPL = (
    "REVOKE EXECUTE ON FUNCTION {catalog}.{schema}.{fn} FROM `account users`"
)

# The metric views `account users` may SELECT. The foundation
# schema grant gives account users USE_SCHEMA only, so each object a Genie asker
# reads is granted here, by the script that creates it. Only views whose
# dimensions expose no raw identifier qualify: review_metrics has a raw
# reviewer_email dimension and document_ops_metrics a raw uploader_email one,
# so neither is granted (scripts/tests/test_w30_reader_grants.py pins both).
READER_METRIC_VIEWS = frozenset({"agent_proposal_metrics", "claims_coding_metrics"})
GRANT_SELECT_VIEW_TMPL = (
    "GRANT SELECT ON VIEW {catalog}.{schema}.{view} TO `account users`"
)


def create_metric_view(w, wh_id: str, name: str, ddl: str, fmt: dict) -> None:
    """CREATE OR REPLACE one metric view, then grant it if readers may SELECT it."""
    execute(w, wh_id, ddl.format(**fmt), f"CREATE OR REPLACE {name}")
    if name in READER_METRIC_VIEWS:
        execute(
            w,
            wh_id,
            GRANT_SELECT_VIEW_TMPL.format(view=name, **fmt),
            f"GRANT SELECT ON {name} TO account users",
        )


# Every column gold_claim_codes produces, pinned to the pipeline SQL by
# scripts/tests/test_pipeline_sql_execution.py. When the live table already has
# all of them it is current enough to compile the views against, so a deploy
# does NOT re-run the documents pipeline: that run would push any document
# backlog through ai_parse_document / ai_extract inside the deploy and could
# outlast its timeout (fourth review). The pipeline's own schedule keeps the
# table fresh.
GOLD_CLAIM_CODES_COLUMNS = frozenset(
    {
        "auth_status",
        "billed_amount",
        "claim_id",
        "codes_invalid",
        "codes_non_billable",
        "codes_total",
        "codes_valid",
        "confidence_score",
        "denial_carc_code",
        "denial_carc_description",
        "denial_category",
        "denial_coding_method",
        "denial_reason",
        "document_name",
        "document_path",
        "document_type",
        "extracted_at",
        "has_invalid_code",
        "is_automated",
        "is_clean_claim",
        "patient_mrn",
        "payer",
        "user_email",
        "validated_codes",
    }
)
# When a run IS needed (first deploy, or new columns), refresh only the
# code-grounding tables. That needs their streaming upstream to exist already;
# on a brand-new workspace it does not, and a full update runs instead (with
# nothing uploaded yet, that is quick).
CODE_GROUNDING_TABLES = ["silver_validate_codes", "gold_claim_codes"]
CODE_GROUNDING_UPSTREAM = "silver_extract_identifiers"

# The analytics pipeline's sources (its cdc_docs_table / cdc_reviews_table),
# written by the Lakebase change data feed. On a new environment the feed does
# not exist yet when the pipelines bundle deploys: it needs the tables the
# reviewer app's migrations create, and the apps deploy later. The apps bundle's
# post-steps then create it (create_reverse_cdf.py) and re-run this script with
# --if-missing to add what was skipped.
CDC_MIRROR_TABLES = (
    "lb_medical_documents_history",
    "lb_document_extraction_reviews_history",
    "lb_document_review_proposals_history",
)
# The metric views over the analytics gold tables. --if-missing does nothing
# when they exist.
ANALYTICS_VIEWS = (
    "review_metrics",
    "document_ops_metrics",
    "agent_proposal_metrics",
)
# The trusted functions over gold_claim_codes rather than the analytics tables.
DOCUMENTS_FUNCTIONS = frozenset({"coding_quality_by_payer"})


# Ground truth for the analytics pipeline's two scoring tables lives in the
# synthetic manifest: gold_fact_agent_proposal reads document_path, doc_id,
# quirks and expected_fix, and gold_extraction_fidelity reads document_path,
# doc_id, quirks, diagnosis_codes and procedure_codes. SDP fails the WHOLE
# analytics update if that source table is absent or ANY column it selects is
# unresolved, so every one of them has to exist before the update runs.
#
# On a brand-new environment the manifest does not exist at all until documents
# are generated, and columns arrive piecemeal as features land (expected_fix
# came with agent-assisted review). Both cases used to be covered for
# fact_agent_proposal's four columns only, which is what failed LakeRCM prod's
# first deploy: the empty manifest resolved fact_agent_proposal and then
# gold_extraction_fidelity could not resolve `diagnosis_codes`, so the update
# failed and took the deploy with it.
#
# So the full set is created, and any missing member is added to an existing
# table. The generator's mergeSchema append fills in the rest, and rows with a
# NULL expected_fix are correctly treated as ungradeable.
#
# archived_at is the other reader's column. scripts/archive_ingested_documents.py
# sets it on a document whose file it moved out of the input volume, and the
# ingest alert (bundles/observability) skips those rows. The alert evaluates
# every 15 minutes on every environment and fails on an unresolved column, so
# this runs on EVERY deploy, not only when the analytics pipeline is about to
# read the manifest.
MANIFEST_TABLE = "synthetic_document_manifest"
MANIFEST_SCORING_COLUMNS = (
    "document_path",
    "doc_id",
    "quirks",
    "expected_fix",
    "diagnosis_codes",
    "procedure_codes",
)
MANIFEST_ARCHIVED_COLUMN = "archived_at"


def _ensure_manifest(w: WorkspaceClient, wh_id: str, catalog: str, schema: str) -> None:
    have = table_columns(w, wh_id, catalog, schema, MANIFEST_TABLE)
    fq = f"{catalog}.{schema}.{MANIFEST_TABLE}"
    if not have:
        # Fresh environment: no documents generated yet. Create an empty,
        # minimal manifest so fact_agent_proposal resolves; the generator later
        # appends the full schema (mergeSchema). All proposals score as
        # ungradeable until real ground truth arrives, which is correct.
        cols = ", ".join(f"{c} STRING" for c in MANIFEST_SCORING_COLUMNS)
        cols += f", {MANIFEST_ARCHIVED_COLUMN} TIMESTAMP"
        execute(
            w,
            wh_id,
            f"CREATE TABLE IF NOT EXISTS {fq} ({cols})",
            f"create empty {MANIFEST_TABLE} (ground-truth scoring)",
        )
        return
    for column in MANIFEST_SCORING_COLUMNS:
        if column not in have:
            execute(
                w,
                wh_id,
                f"ALTER TABLE {fq} ADD COLUMN {column} STRING",
                f"add {column} to {MANIFEST_TABLE}",
            )
    if MANIFEST_ARCHIVED_COLUMN not in have:
        execute(
            w,
            wh_id,
            f"ALTER TABLE {fq} ADD COLUMN {MANIFEST_ARCHIVED_COLUMN} TIMESTAMP",
            f"add {MANIFEST_ARCHIVED_COLUMN} to {MANIFEST_TABLE}",
        )


def _ensure_gold_claim_codes(
    w: WorkspaceClient, wh_id: str, catalog: str, schema: str, pipeline_name: str
) -> None:
    """Make sure gold_claim_codes exists with every current column, cheaply."""
    have = table_columns(w, wh_id, catalog, schema, "gold_claim_codes")
    missing = GOLD_CLAIM_CODES_COLUMNS - have
    if not missing:
        print("gold_claim_codes is current; not re-running the documents pipeline")
        return
    pid = _find_pipeline_id(w, pipeline_name)
    upstream = table_columns(w, wh_id, catalog, schema, CODE_GROUNDING_UPSTREAM)
    selection = CODE_GROUNDING_TABLES if upstream else None
    why = f"missing {sorted(missing)}" if have else "not created yet"
    scope = f"refreshing {', '.join(selection)}" if selection else "full update"
    print(f"gold_claim_codes {why}: running {pipeline_name} ({pid}), {scope}")
    _run_pipeline_update(w, pid, label="documents", refresh_selection=selection)
    still = GOLD_CLAIM_CODES_COLUMNS - table_columns(
        w, wh_id, catalog, schema, "gold_claim_codes"
    )
    if still:
        sys.exit(
            f"error: gold_claim_codes still lacks {sorted(still)} after the update. "
            "An update that started before this deploy finishes with the old "
            "pipeline definition; re-run scripts/create_semantic_layer.py."
        )


def _threshold_literal(raw: str | None) -> str:
    """The configured auto_verdict_threshold as a SQL number, or exit.

    The deploy passes the bundle's resolved value (_deploy_lib.py
    provision_semantic_layer). There is no fallback: a blank or malformed value
    would bucket the queue against a number nobody configured.
    """
    try:
        value = float((raw or "").strip())
    except ValueError:
        value = math.nan
    if not (math.isfinite(value) and 0 < value <= 1):
        sys.exit(
            f"error: --auto-verdict-threshold must be a number in (0, 1], got {raw!r} "
            "(or set BUNDLE_VAR_auto_verdict_threshold)"
        )
    return repr(value)


def _parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--catalog", default=os.getenv("BUNDLE_VAR_catalog"))
    ap.add_argument(
        "--schema", default=os.getenv("BUNDLE_VAR_lakercm_schema", "lakercm")
    )
    ap.add_argument(
        "--warehouse-name",
        default=os.getenv("BUNDLE_VAR_app_warehouse_name")
        or os.getenv("BUNDLE_VAR_warehouse_name", "lakercm_sql_warehouse"),
    )
    ap.add_argument(
        "--analytics-pipeline-name",
        default=os.getenv(
            "BUNDLE_VAR_analytics_pipeline_name", "lakercm-analytics-pipeline"
        ),
    )
    ap.add_argument(
        "--documents-pipeline-name",
        default=os.getenv(
            "BUNDLE_VAR_medical_documents_pipeline_name",
            "lakercm-documents-pipeline",
        ),
    )
    ap.add_argument(
        "--skip-pipeline-run",
        action="store_true",
        help="don't trigger/wait the documents + analytics pipeline updates first",
    )
    ap.add_argument(
        "--if-missing",
        action="store_true",
        help="do nothing when the analytics metric views already exist (the apps "
        "bundle's post-step, which finishes a new environment's first deploy)",
    )
    ap.add_argument(
        "--auto-verdict-threshold",
        default=os.getenv("BUNDLE_VAR_auto_verdict_threshold"),
        help="the bundle's auto_verdict_threshold, which pending_queue_breakdown's "
        "confidence columns use (required unless --if-missing has nothing to add)",
    )
    return ap.parse_args()


def main() -> int:
    args = _parse_args()

    if not args.catalog:
        sys.exit("error: --catalog is required (or set BUNDLE_VAR_catalog)")

    w = WorkspaceClient()

    def exists(name: str) -> bool:
        full_name = f"{args.catalog}.{args.schema}.{name}"
        return bool(w.tables.exists(full_name=full_name).table_exists)

    if args.if_missing and all(exists(v) for v in ANALYTICS_VIEWS):
        print("The analytics metric views already exist; nothing to add.")
        return 0

    # Before the first write, so a bad value never leaves a half-run deploy.
    threshold = _threshold_literal(args.auto_verdict_threshold)
    wh_id = find_warehouse_id(w, args.warehouse_name)
    # Before anything that can skip: the ingest alert reads this table too.
    _ensure_manifest(w, wh_id, args.catalog, args.schema)
    analytics = True
    if not args.skip_pipeline_run:
        # gold_claim_codes (documents pipeline) backs claims_coding_metrics and
        # coding_quality_by_payer; fact_review / fact_document_processing
        # (analytics pipeline) back the other views. Each must have
        # materialized before the view compiler can resolve it.
        _ensure_gold_claim_codes(
            w, wh_id, args.catalog, args.schema, args.documents_pipeline_name
        )
        missing = [t for t in CDC_MIRROR_TABLES if not exists(t)]
        if missing:
            analytics = False
            print(
                f"  WARNING: {', '.join(missing)} not there yet, so the analytics "
                "pipeline cannot run. Skipping it and the objects over its "
                "tables; the apps bundle's post-steps create the Lakebase change "
                "data feed (scripts/create_reverse_cdf.py) and then add them."
            )
        else:
            # fact_agent_proposal reads the synthetic manifest for ground truth;
            # _ensure_manifest made that source resolvable above.
            pl_name = args.analytics_pipeline_name
            pid = _find_pipeline_id(w, pl_name)
            print(f"Ensuring analytics gold tables exist: running {pl_name} ({pid})")
            _run_pipeline_update(w, pid, label="analytics")
    print(
        f"Creating metric views in {args.catalog}.{args.schema} "
        f"via warehouse {args.warehouse_name!r} ({wh_id})"
    )
    fmt = dict(
        catalog=args.catalog, schema=args.schema, auto_verdict_threshold=threshold
    )
    if analytics:
        create_metric_view(w, wh_id, "review_metrics", REVIEW_METRICS_DDL, fmt)
        create_metric_view(
            w, wh_id, "document_ops_metrics", DOCUMENT_OPS_METRICS_DDL, fmt
        )
        create_metric_view(
            w, wh_id, "agent_proposal_metrics", AGENT_PROPOSAL_METRICS_DDL, fmt
        )
    create_metric_view(
        w, wh_id, "claims_coding_metrics", CLAIMS_CODING_METRICS_DDL, fmt
    )

    print(
        f"Creating trusted SQL functions in {args.catalog}.{args.schema} "
        f"(+ EXECUTE grants for space viewers)"
    )
    for fn_name, ddl in GENIE_FUNCTIONS:
        if not analytics and fn_name not in DOCUMENTS_FUNCTIONS:
            continue
        execute(w, wh_id, ddl.format(**fmt), f"CREATE OR REPLACE FUNCTION {fn_name}")
        if fn_name in RAW_OUTPUT_FUNCTIONS:
            execute(
                w,
                wh_id,
                REVOKE_EXECUTE_TMPL.format(fn=fn_name, **fmt),
                f"REVOKE EXECUTE ON {fn_name} FROM account users",
            )
            continue
        execute(
            w,
            wh_id,
            GRANT_EXECUTE_TMPL.format(fn=fn_name, **fmt),
            f"GRANT EXECUTE ON {fn_name} TO account users",
        )

    print("\nDone." if analytics else "\nDone, without the analytics objects.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
