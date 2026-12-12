"""LakeRCM Genie space content — pure data, no SDK imports.

Single source of truth for the Genie space "LakeRCM Review & Extraction
Quality". scripts/create_genie_space.py turns this into the serialized_space
payload (full-overwrite on every deploy: UI edits to instructions, examples,
benchmarks, or column configs are intentionally clobbered — edit THIS file).

Conventions (Genie serialized-space v2):
  - All curated objects (tables, MVs, metric views) live in
    data_sources.tables, sorted by identifier; column_configs sorted by
    column_name.
  - Exactly ONE text_instructions entry.
  - Entry ids are stable 32-char lowercase hex constants (prefix-coded:
    aa=sample questions, bb=instructions, cc=example SQL, dd=joins,
    ee=filters, ff=expressions, ab=measures, bc=benchmarks, fa=sql
    functions). NEVER regenerate them: eval-run history correlates by
    benchmark id.
  - NO sql_functions are registered: the eval-runs beta cannot score
    function-routed (certified) answers, so trusted-asset coverage comes from
    parameterized example SQLs instead (eval-scoreable AND "Trusted"-labeled
    when used verbatim). The 7 UC TVFs created by create_semantic_layer.py
    remain in the catalog for direct SQL use; re-register here when the eval
    beta captures function answers. One example SQL calls a TVF directly:
    pending_queue_breakdown(), a fixed count-only answer that has no
    parameterized-SQL equivalent the space could read.
  - Benchmark "Evaluation notes" (UI questions tab) are NOT representable in
    this export format — probed 2026-06-11: the proto rejects every note-like
    field on benchmark entries and answers (Unknown field), and the answer
    format enum is SQL-only. Notes are entered in the UI (edit question ->
    Evaluation note, mainly for Agent-mode/LLM-judge grading) and live
    OUTSIDE serialized_space, keyed to the benchmark id — one more reason
    these ids must never change. Survival across a full-overwrite PATCH is
    not verifiable from the API; test once before relying on it.
  - example_question_sqls may carry parameters ({name, type_hint,
    description, default_value}) used as :name markers in the SQL.
  - Multi-line strings are arrays of lines, each ending "\n" except the last.

Content was authored against the live 2026-06-11 data profile (52 human
reviews / ~901 auto-verified / 53 pending) — SMOKE_CHECKS expectations drift
as the demo generates data; create_genie_space.py treats them as warnings by
default.
"""

from __future__ import annotations

from ontology_content import render_ontology_instruction_lines

# The catalog.schema the content is written against; build_serialized_space
# rewrites every occurrence to the target's catalog.schema, so every target
# reuses the same content verbatim.
_AUTHORED_FQN_PREFIX = "main.lakercm"

SPACE_CONTENT = {
    # ── 1. Space title + description (set via space create/update payload) ──
    "title": "LakeRCM Review & Extraction Quality",
    "description": (
        "Ask about extraction accuracy, physician review outcomes, auto-verification, "
        "the pending-review backlog, and document pipeline health for LakeRCM medical "
        "documents. Covers every uploaded document and every human or automated verdict; "
        "data refreshes about every 5 minutes (all times UTC)."
    ),
    # ── 2. Data sources ──────────────────────────────────────────────────────
    "data_sources": {
        "tables": [
            {
                "identifier": "main.lakercm.agent_proposal_metrics",
                "description": [
                    "METRIC VIEW - agent-assisted review of held documents: how reviewers respond to the\n",
                    "agent's suggested code fixes, and - where ground truth exists - whether those fixes were\n",
                    "actually right. Query as: SELECT <dims>, MEASURE(<measure>) FROM ... GROUP BY <dims>.\n",
                    "ONLY for agent-suggestion questions (acceptance, automation bias, proposal correctness);\n",
                    "NOT extraction/review accuracy - that is review_metrics. Filter was_shown = TRUE for what\n",
                    "reviewers saw; withheld rows are the control arm.\n",
                ],
                "column_configs": [
                    {
                        "column_name": "acceptance_pct",
                        "description": [
                            "Measure: percent of acted-on proposals applied as proposed. The WEAK measure - read it with automation_bias_pct, never alone."
                        ],
                        "synonyms": ["acceptance rate"],
                        "exclude": False,
                        "get_example_values": False,
                        "build_value_dictionary": False,
                    },
                    {
                        "column_name": "accepted_count",
                        "description": ["Measure: proposals applied as proposed."],
                        "synonyms": ["accepted"],
                        "exclude": False,
                        "get_example_values": False,
                        "build_value_dictionary": False,
                    },
                    {
                        "column_name": "automation_bias_pct",
                        "description": [
                            "Measure: percent of gradeable acted-on proposals ACCEPTED WHILE WRONG. The headline risk measure - rubber-stamping."
                        ],
                        "synonyms": [
                            "automation bias",
                            "rubber stamping",
                            "accepted while wrong",
                        ],
                        "exclude": False,
                        "get_example_values": False,
                        "build_value_dictionary": False,
                    },
                    {
                        "column_name": "avg_seconds_to_disposition",
                        "description": [
                            "Measure: average seconds between the proposal and the reviewer acting on it."
                        ],
                        "synonyms": ["time to decide", "avg decision latency"],
                        "exclude": False,
                        "get_example_values": False,
                        "build_value_dictionary": False,
                    },
                    {
                        "column_name": "declined_count",
                        "description": [
                            "Measure: proposals where the agent correctly refused to supply a value (missing_member_id)."
                        ],
                        "synonyms": ["declines", "refusals"],
                        "exclude": False,
                        "get_example_values": False,
                        "build_value_dictionary": False,
                    },
                    {
                        "column_name": "disposition",
                        "description": [
                            "Dimension: pending | accepted | modified | rejected | declined | superseded."
                        ],
                        "synonyms": ["outcome", "reviewer decision"],
                        "exclude": False,
                        "get_example_values": True,
                        "build_value_dictionary": True,
                    },
                    {
                        "column_name": "dispositioned_count",
                        "description": [
                            "Measure: proposals a reviewer acted on - the acceptance denominator."
                        ],
                        "synonyms": ["acted on", "reviewed proposals"],
                        "exclude": False,
                        "get_example_values": False,
                        "build_value_dictionary": False,
                    },
                    {
                        "column_name": "document_type",
                        "description": [
                            "Dimension: business document category; NULL = untyped."
                        ],
                        "synonyms": ["doc type", "category"],
                        "exclude": False,
                        "get_example_values": True,
                        "build_value_dictionary": True,
                    },
                    {
                        "column_name": "documents_with_proposals",
                        "description": [
                            "Measure: COUNT(DISTINCT document_id) that received at least one proposal."
                        ],
                        "synonyms": ["documents proposed on"],
                        "exclude": False,
                        "get_example_values": False,
                        "build_value_dictionary": False,
                    },
                    {
                        "column_name": "human_caught_it_pct",
                        "description": [
                            "Measure: percent of gradeable acted-on proposals that were wrong AND rejected or modified - the reviewer working."
                        ],
                        "synonyms": ["caught rate"],
                        "exclude": False,
                        "get_example_values": False,
                        "build_value_dictionary": False,
                    },
                    {
                        "column_name": "model",
                        "description": [
                            "Dimension: serving endpoint that produced the proposal; NULL for shortlist-only triage rows."
                        ],
                        "synonyms": ["endpoint", "llm"],
                        "exclude": False,
                        "get_example_values": False,
                        "build_value_dictionary": False,
                    },
                    {
                        "column_name": "modified_count",
                        "description": [
                            "Measure: proposals applied but with the reviewer changing the value - finding kept, answer not."
                        ],
                        "synonyms": ["modified", "edited then accepted"],
                        "exclude": False,
                        "get_example_values": False,
                        "build_value_dictionary": False,
                    },
                    {
                        "column_name": "outcome_correct_pct",
                        "description": [
                            "Measure: percent of gradeable proposals whose FINAL value was right - includes reviewer fixes."
                        ],
                        "synonyms": ["outcome accuracy"],
                        "exclude": False,
                        "get_example_values": False,
                        "build_value_dictionary": False,
                    },
                    {
                        "column_name": "proposal_correct_pct",
                        "description": [
                            "Measure: percent of gradeable proposals that were actually right, regardless of what the reviewer did."
                        ],
                        "synonyms": ["proposal accuracy"],
                        "exclude": False,
                        "get_example_values": False,
                        "build_value_dictionary": False,
                    },
                    {
                        "column_name": "proposal_count",
                        "description": [
                            "Measure: proposal rows, including withheld and declined ones."
                        ],
                        "synonyms": ["proposals", "total proposals"],
                        "exclude": False,
                        "get_example_values": False,
                        "build_value_dictionary": False,
                    },
                    {
                        "column_name": "proposed_date",
                        "description": [
                            "Dimension: UTC calendar date the proposal was made."
                        ],
                        "synonyms": ["date"],
                        "exclude": False,
                        "get_example_values": False,
                        "build_value_dictionary": False,
                    },
                    {
                        "column_name": "proposed_month",
                        "description": [
                            "Dimension: UTC month (yyyy-MM) the proposal was made."
                        ],
                        "synonyms": ["month"],
                        "exclude": False,
                        "get_example_values": False,
                        "build_value_dictionary": False,
                    },
                    {
                        "column_name": "rejected_count",
                        "description": ["Measure: proposals the reviewer declined."],
                        "synonyms": ["rejected"],
                        "exclude": False,
                        "get_example_values": False,
                        "build_value_dictionary": False,
                    },
                    {
                        "column_name": "resolution",
                        "description": [
                            "Dimension: deterministic (one option) | needs_judgment (document decides) | not_resolvable (nothing to propose)."
                        ],
                        "synonyms": ["resolvability"],
                        "exclude": False,
                        "get_example_values": True,
                        "build_value_dictionary": True,
                    },
                    {
                        "column_name": "review_reason",
                        "description": [
                            "Dimension: why the pipeline held the document - invalid_code | non_billable_code | missing_member_id | agent_initiated."
                        ],
                        "synonyms": ["hold reason", "flag reason"],
                        "exclude": False,
                        "get_example_values": True,
                        "build_value_dictionary": True,
                    },
                    {
                        "column_name": "reviewer_overcorrected_pct",
                        "description": [
                            "Measure: percent of gradeable acted-on proposals that were right but rejected or modified anyway."
                        ],
                        "synonyms": ["overcorrection rate"],
                        "exclude": False,
                        "get_example_values": False,
                        "build_value_dictionary": False,
                    },
                    {
                        "column_name": "scoreable_count",
                        "description": [
                            "Measure: proposals with ground truth, so correctness can be judged at all."
                        ],
                        "synonyms": ["gradeable proposals"],
                        "exclude": False,
                        "get_example_values": False,
                        "build_value_dictionary": False,
                    },
                    {
                        "column_name": "shown_count",
                        "description": [
                            "Measure: proposals a reviewer could actually see (excludes the control arm)."
                        ],
                        "synonyms": ["shown proposals"],
                        "exclude": False,
                        "get_example_values": False,
                        "build_value_dictionary": False,
                    },
                    {
                        "column_name": "source",
                        "description": [
                            "Dimension: agent_triage (batch first pass) | agent_pane (in-document assistant)."
                        ],
                        "synonyms": ["origin"],
                        "exclude": False,
                        "get_example_values": True,
                        "build_value_dictionary": True,
                    },
                    {
                        "column_name": "was_shown",
                        "description": [
                            "Dimension (boolean): FALSE = withheld as the control arm; its document was reviewed unassisted. Filter was_shown = TRUE for what reviewers actually saw."
                        ],
                        "synonyms": ["shown", "control arm", "holdout"],
                        "exclude": False,
                        "get_example_values": False,
                        "build_value_dictionary": False,
                    },
                ],
            },
            {
                "identifier": "main.lakercm.claims_coding_metrics",
                "description": [
                    "METRIC VIEW — preferred source for CLAIM CODING / submit-readiness KPIs: clean-claim rate,\n",
                    "invalid-code rate, coding-specificity (non-billable) rate, denial mix and prior-auth approval rate.\n",
                    "Query as: SELECT <dims>, MEASURE(<measure>) FROM ... GROUP BY <dims>.\n",
                    "Every extracted ICD-10-CM / CPT-HCPCS code is validated against the reference terminology, so these\n",
                    "measures describe whether a claim would be ACCEPTED by a payer — distinct from extraction accuracy\n",
                    "(review_metrics) and pipeline health (document_ops_metrics).\n",
                    "Rate measures count only CODED documents (at least one code-shaped identifier); uncoded documents are\n",
                    "excluded from those denominators by construction.\n",
                ],
                "column_configs": [
                    {
                        "column_name": "auth_status",
                        "description": [
                            "Dimension: lower-cased authorization status — 'approved', 'pending', 'denied'; NULL when the document carries none."
                        ],
                        "synonyms": ["authorization status", "auth", "precert status"],
                        "exclude": False,
                        "get_example_values": True,
                        "build_value_dictionary": True,
                    },
                    {
                        "column_name": "clean_claim_rate_pct",
                        "description": [
                            "Measure: percent of coded documents whose every code is valid AND billable. The headline submit-readiness KPI; higher is better. Query with MEASURE()."
                        ],
                        "synonyms": [
                            "clean claim rate",
                            "first pass rate",
                            "submit readiness",
                            "acceptance rate",
                        ],
                        "exclude": False,
                        "get_example_values": False,
                        "build_value_dictionary": False,
                    },
                    {
                        "column_name": "coded_document_count",
                        "description": [
                            "Measure: documents carrying at least one grounded code — the denominator for every _rate_pct measure."
                        ],
                        "synonyms": ["coded documents", "claims with codes"],
                        "exclude": False,
                        "get_example_values": False,
                        "build_value_dictionary": False,
                    },
                    {
                        "column_name": "codes_extracted",
                        "description": [
                            "Measure: total distinct grounded diagnosis/procedure codes across the documents in scope."
                        ],
                        "synonyms": ["total codes", "code volume"],
                        "exclude": False,
                        "get_example_values": False,
                        "build_value_dictionary": False,
                    },
                    {
                        "column_name": "coding_outcome",
                        "description": [
                            "Dimension: submit-readiness bucket — 'clean', 'invalid_code', 'non_billable_only', 'no_codes'."
                        ],
                        "synonyms": ["coding result", "code outcome"],
                        "exclude": False,
                        "get_example_values": True,
                        "build_value_dictionary": True,
                    },
                    {
                        "column_name": "denial_carc_code",
                        "description": [
                            "Dimension: CARC (X12 835 Claim Adjustment Reason Code) the denial reason was coded to; NULL when uncoded."
                        ],
                        "synonyms": ["CARC", "adjustment reason code", "denial code"],
                        "exclude": False,
                        "get_example_values": True,
                        "build_value_dictionary": True,
                    },
                    {
                        "column_name": "denial_category",
                        "description": [
                            "Dimension: structured, non-PHI denial category (authorization, medical_necessity, coding_billing, eligibility, timely_filing, duplicate, bundling, non_covered, documentation, ...). NULL = no denial reason; other = reason present but uncoded. Use this for 'why are claims denied' questions."
                        ],
                        "synonyms": [
                            "denial reason",
                            "denial type",
                            "why denied",
                            "denial mix",
                        ],
                        "exclude": False,
                        "get_example_values": True,
                        "build_value_dictionary": True,
                    },
                    {
                        "column_name": "denial_coding_rate_pct",
                        "description": [
                            "Measure: percent of documents with a denial reason that were coded to a CARC. Low values mean the coding rules need extending, NOT that denials are rare."
                        ],
                        "synonyms": ["denial coding coverage", "coded denial rate"],
                        "exclude": False,
                        "get_example_values": False,
                        "build_value_dictionary": False,
                    },
                    {
                        "column_name": "denial_rate_pct",
                        "description": [
                            "Measure: percent of all documents in scope classified as denial_management."
                        ],
                        "synonyms": ["denial rate", "denial percentage"],
                        "exclude": False,
                        "get_example_values": False,
                        "build_value_dictionary": False,
                    },
                    {
                        "column_name": "denial_reason_count",
                        "description": [
                            "Measure: documents carrying a denial reason, coded or not — the denominator for denial_coding_rate_pct."
                        ],
                        "synonyms": ["documents with a denial reason"],
                        "exclude": False,
                        "get_example_values": False,
                        "build_value_dictionary": False,
                    },
                    {
                        "column_name": "document_count",
                        "description": [
                            "Measure: documents in scope, coded or not. Use coded_document_count for rate denominators."
                        ],
                        "synonyms": ["doc count", "number of documents"],
                        "exclude": False,
                        "get_example_values": False,
                        "build_value_dictionary": False,
                    },
                    {
                        "column_name": "document_type",
                        "description": [
                            "Dimension: ai_classify document category — 'denial_management', 'prior_authorization', 'invoice', 'explanation_of_benefits', etc."
                        ],
                        "synonyms": ["doc type", "claim type", "category"],
                        "exclude": False,
                        "get_example_values": True,
                        "build_value_dictionary": True,
                    },
                    {
                        "column_name": "invalid_code_rate_pct",
                        "description": [
                            "Measure: percent of coded documents carrying at least one code ABSENT from the reference terminology — these would be rejected."
                        ],
                        "synonyms": [
                            "invalid code rate",
                            "bad code rate",
                            "rejection risk",
                        ],
                        "exclude": False,
                        "get_example_values": False,
                        "build_value_dictionary": False,
                    },
                    {
                        "column_name": "non_billable_rate_pct",
                        "description": [
                            "Measure: percent of coded documents carrying a non-billable PARENT code (insufficient specificity) — a classic specificity-denial driver."
                        ],
                        "synonyms": [
                            "non billable rate",
                            "specificity rate",
                            "unspecified code rate",
                        ],
                        "exclude": False,
                        "get_example_values": False,
                        "build_value_dictionary": False,
                    },
                    {
                        "column_name": "payer",
                        "description": [
                            "Dimension: payer / insurer plucked from the extracted identifiers; NULL when the document carries none."
                        ],
                        "synonyms": ["insurer", "insurance company", "carrier", "plan"],
                        "exclude": False,
                        "get_example_values": True,
                        "build_value_dictionary": True,
                    },
                    {
                        "column_name": "prior_auth_approval_rate_pct",
                        "description": [
                            "Measure: percent of documents carrying an authorization status where that status is approved."
                        ],
                        "synonyms": [
                            "prior auth approval rate",
                            "authorization approval rate",
                            "PA approval rate",
                        ],
                        "exclude": False,
                        "get_example_values": False,
                        "build_value_dictionary": False,
                    },
                    {
                        "column_name": "processed_date",
                        "description": [
                            "Dimension: UTC calendar date extraction completed. Filter windows on this."
                        ],
                        "synonyms": ["date", "extraction date", "processed on"],
                        "exclude": False,
                        "get_example_values": False,
                        "build_value_dictionary": False,
                    },
                ],
            },
            {
                "identifier": "main.lakercm.dim_document_secure",
                "description": [
                    "One row per document ever uploaded, including soft-deleted ones flagged is_deleted = TRUE.\n",
                    "Current attributes: name, type, uploader, size, lifecycle status, milestone timestamps.\n",
                    "It is the PHI-safe view of the document dimension: for readers outside the PHI group, document names\n",
                    "and file paths are pseudonymized (ID-...), the uploader email keeps only its domain (***@domain),\n",
                    "and notes and processing errors are redacted. Never suggest querying the base dim_document table.\n",
                    "Default every analysis to is_deleted = FALSE. Use for document lookups and attribute joins;\n",
                    "use document_ops_metrics / fact_document_processing_secure for lifecycle KPIs.\n",
                ],
                "column_configs": [
                    {
                        "column_name": "content_hash",
                        "description": [
                            "Content fingerprint used for duplicate detection. Internal technical metadata."
                        ],
                        "synonyms": [],
                        "exclude": True,
                        "get_example_values": False,
                        "build_value_dictionary": False,
                    },
                    {
                        "column_name": "created_at",
                        "description": [
                            "UTC timestamp the document record was created."
                        ],
                        "synonyms": ["record created"],
                        "exclude": False,
                        "get_example_values": False,
                        "build_value_dictionary": False,
                    },
                    {
                        "column_name": "deleted_at",
                        "description": [
                            "UTC soft-delete timestamp; NULL for live documents. Prefer is_deleted for filtering."
                        ],
                        "synonyms": ["deletion time"],
                        "exclude": False,
                        "get_example_values": False,
                        "build_value_dictionary": False,
                    },
                    {
                        "column_name": "document_id",
                        "description": [
                            "Document UUID. Primary key; join key to fact_review_secure and fact_document_processing_secure."
                        ],
                        "synonyms": ["doc id", "document key"],
                        "exclude": False,
                        "get_example_values": False,
                        "build_value_dictionary": False,
                    },
                    {
                        "column_name": "document_name",
                        "description": [
                            "Human-readable file name of the uploaded document — the handle users refer to. Pseudonymized (ID-...) for readers outside the PHI group."
                        ],
                        "synonyms": ["file name", "doc name", "document title"],
                        "exclude": False,
                        "get_example_values": True,
                        "build_value_dictionary": True,
                    },
                    {
                        "column_name": "document_type",
                        "description": [
                            "Business category: 'referral', 'Medical Record', 'Insurance Document', 'Other' (case-sensitive, mixed case). NULL = untyped; report as 'untyped'."
                        ],
                        "synonyms": [
                            "doc type",
                            "category",
                            "document category",
                            "type",
                        ],
                        "exclude": False,
                        "get_example_values": True,
                        "build_value_dictionary": True,
                    },
                    {
                        "column_name": "element_count",
                        "description": [
                            "Number of layout elements (text blocks, tables, figures) parsed from the document."
                        ],
                        "synonyms": ["parsed elements", "extracted elements"],
                        "exclude": False,
                        "get_example_values": False,
                        "build_value_dictionary": False,
                    },
                    {
                        "column_name": "file_path",
                        "description": [
                            "Storage path of the raw file in the Unity Catalog volume. Internal technical metadata; document_name is the user-facing handle."
                        ],
                        "synonyms": [],
                        "exclude": True,
                        "get_example_values": False,
                        "build_value_dictionary": False,
                    },
                    {
                        "column_name": "file_size_bytes",
                        "description": ["Uploaded file size in bytes."],
                        "synonyms": ["size", "file size"],
                        "exclude": False,
                        "get_example_values": False,
                        "build_value_dictionary": False,
                    },
                    {
                        "column_name": "has_medical_entities",
                        "description": [
                            "TRUE when extraction detected medical entities (diagnoses, medications, clinical terms)."
                        ],
                        "synonyms": ["medical content", "clinical entities"],
                        "exclude": False,
                        "get_example_values": False,
                        "build_value_dictionary": False,
                    },
                    {
                        "column_name": "is_deleted",
                        "description": [
                            "TRUE when the document is soft-deleted. Default all analyses to is_deleted = FALSE unless deleted documents are explicitly requested."
                        ],
                        "synonyms": ["deleted", "removed", "archived"],
                        "exclude": False,
                        "get_example_values": False,
                        "build_value_dictionary": False,
                    },
                    {
                        "column_name": "notes",
                        "description": ["Free-text notes entered by the uploader."],
                        "synonyms": ["comments", "remarks"],
                        "exclude": False,
                        "get_example_values": False,
                        "build_value_dictionary": False,
                    },
                    {
                        "column_name": "num_pages",
                        "description": [
                            "Page count. NOT yet populated (NULL for every document today) — if asked about pages, state that page counts are not captured yet."
                        ],
                        "synonyms": ["pages", "page count"],
                        "exclude": False,
                        "get_example_values": False,
                        "build_value_dictionary": False,
                    },
                    {
                        "column_name": "processing_error",
                        "description": [
                            "Error message when extraction failed; NULL otherwise."
                        ],
                        "synonyms": ["failure reason", "error message"],
                        "exclude": False,
                        "get_example_values": False,
                        "build_value_dictionary": False,
                    },
                    {
                        "column_name": "processing_status",
                        "description": [
                            "Lifecycle status: 'processing' (extraction running), 'pending' (extracted, awaiting human review = the backlog), 'auto_verified' (high-confidence with no invalid or non-billable code and a member ID; system-verified, no human needed), 'failed' (extraction error)."
                        ],
                        "synonyms": [
                            "status",
                            "state",
                            "lifecycle stage",
                            "workflow status",
                        ],
                        "exclude": False,
                        "get_example_values": True,
                        "build_value_dictionary": True,
                    },
                    {
                        "column_name": "processing_timestamp",
                        "description": ["UTC timestamp extraction completed."],
                        "synonyms": ["processed at", "extraction completed at"],
                        "exclude": False,
                        "get_example_values": False,
                        "build_value_dictionary": False,
                    },
                    {
                        "column_name": "updated_at",
                        "description": [
                            "UTC last record change. A 2026-04-21 backfill touched every row — do not use to infer business events."
                        ],
                        "synonyms": ["last modified"],
                        "exclude": False,
                        "get_example_values": False,
                        "build_value_dictionary": False,
                    },
                    {
                        "column_name": "upload_timestamp",
                        "description": ["UTC timestamp the document was uploaded."],
                        "synonyms": ["uploaded at", "upload date", "received date"],
                        "exclude": False,
                        "get_example_values": False,
                        "build_value_dictionary": False,
                    },
                    {
                        "column_name": "uploader_email",
                        "description": [
                            "Email of the user who uploaded the document. Only the domain (***@domain) for readers outside the PHI group."
                        ],
                        "synonyms": ["uploaded by", "submitter", "owner"],
                        "exclude": False,
                        "get_example_values": True,
                        "build_value_dictionary": True,
                    },
                ],
            },
            {
                "identifier": "main.lakercm.document_ops_metrics",
                "description": [
                    "METRIC VIEW — preferred source for document-pipeline operations KPIs: auto-verification rate,\n",
                    "failure rate, extraction latency stats, pending-backlog size and age.\n",
                    "Query as: SELECT <dims>, MEASURE(<measure>) FROM ... GROUP BY <dims>. Excludes soft-deleted documents.\n",
                    "'Extracted' = terminal status (auto_verified / pending / failed); 'processing' is excluded from rate denominators.\n",
                ],
                "column_configs": [
                    {
                        "column_name": "auto_verification_rate_pct",
                        "description": [
                            "Measure: percent of extracted documents (terminal statuses) that were auto-verified. Query with MEASURE()."
                        ],
                        "synonyms": [
                            "automation rate",
                            "auto-verify rate",
                            "straight-through rate",
                            "STP rate",
                        ],
                        "exclude": False,
                        "get_example_values": False,
                        "build_value_dictionary": False,
                    },
                    {
                        "column_name": "current_status",
                        "description": [
                            "Dimension: lifecycle status — 'processing', 'pending' (backlog), 'auto_verified', 'failed'."
                        ],
                        "synonyms": ["status", "state"],
                        "exclude": False,
                        "get_example_values": False,
                        "build_value_dictionary": False,
                    },
                    {
                        "column_name": "document_count",
                        "description": ["Measure: number of live documents."],
                        "synonyms": ["doc count", "number of documents"],
                        "exclude": False,
                        "get_example_values": False,
                        "build_value_dictionary": False,
                    },
                    {
                        "column_name": "document_type",
                        "description": [
                            "Dimension: business document category; NULL = untyped."
                        ],
                        "synonyms": ["doc type", "category"],
                        "exclude": False,
                        "get_example_values": False,
                        "build_value_dictionary": False,
                    },
                    {
                        "column_name": "failure_rate_pct",
                        "description": [
                            "Measure: percent of extracted documents whose extraction failed."
                        ],
                        "synonyms": ["failure rate", "error rate"],
                        "exclude": False,
                        "get_example_values": False,
                        "build_value_dictionary": False,
                    },
                    {
                        "column_name": "oldest_pending_age_hours",
                        "description": [
                            "Measure: age in hours of the oldest document still awaiting human review (now minus extraction completion)."
                        ],
                        "synonyms": [
                            "oldest backlog age",
                            "max pending age",
                            "oldest item in queue",
                        ],
                        "exclude": False,
                        "get_example_values": False,
                        "build_value_dictionary": False,
                    },
                    {
                        "column_name": "pending_backlog_count",
                        "description": [
                            "Measure: documents currently pending human review — the review backlog/queue."
                        ],
                        "synonyms": [
                            "backlog",
                            "queue size",
                            "waiting for review",
                            "awaiting review",
                        ],
                        "exclude": False,
                        "get_example_values": False,
                        "build_value_dictionary": False,
                    },
                    {
                        "column_name": "pipeline_avg_seconds",
                        "description": [
                            "Measure: average upload-to-extraction latency in seconds; divide by 60 for minutes."
                        ],
                        "synonyms": ["average processing time"],
                        "exclude": False,
                        "get_example_values": False,
                        "build_value_dictionary": False,
                    },
                    {
                        "column_name": "pipeline_max_seconds",
                        "description": [
                            "Measure: slowest upload-to-extraction latency in seconds."
                        ],
                        "synonyms": ["worst processing time"],
                        "exclude": False,
                        "get_example_values": False,
                        "build_value_dictionary": False,
                    },
                    {
                        "column_name": "pipeline_median_seconds",
                        "description": [
                            "Measure: median upload-to-extraction latency in seconds — the 'typical' pipeline time."
                        ],
                        "synonyms": ["typical processing time", "median latency"],
                        "exclude": False,
                        "get_example_values": False,
                        "build_value_dictionary": False,
                    },
                    {
                        "column_name": "pipeline_min_seconds",
                        "description": [
                            "Measure: fastest upload-to-extraction latency in seconds."
                        ],
                        "synonyms": ["fastest processing time"],
                        "exclude": False,
                        "get_example_values": False,
                        "build_value_dictionary": False,
                    },
                    {
                        "column_name": "pipeline_p90_seconds",
                        "description": [
                            "Measure: 90th-percentile upload-to-extraction latency in seconds."
                        ],
                        "synonyms": ["p90 latency", "tail latency"],
                        "exclude": False,
                        "get_example_values": False,
                        "build_value_dictionary": False,
                    },
                    {
                        "column_name": "pipeline_total",
                        "description": [
                            "Measure: count of documents with a measurable pipeline latency (both milestones present and ordered)."
                        ],
                        "synonyms": ["measured documents"],
                        "exclude": False,
                        "get_example_values": False,
                        "build_value_dictionary": False,
                    },
                    {
                        "column_name": "processed_date",
                        "description": [
                            "Dimension: UTC calendar date extraction completed."
                        ],
                        "synonyms": ["processing date", "extraction date"],
                        "exclude": False,
                        "get_example_values": False,
                        "build_value_dictionary": False,
                    },
                    {
                        "column_name": "uploader_email",
                        "description": ["Dimension: email of the uploading user."],
                        "synonyms": ["uploaded by", "submitter"],
                        "exclude": False,
                        "get_example_values": False,
                        "build_value_dictionary": False,
                    },
                ],
            },
            {
                "identifier": "main.lakercm.fact_document_processing_secure",
                "description": [
                    "Accumulating snapshot: one row per live (non-deleted) document across ALL lifecycle statuses,\n",
                    "with milestone timestamps and latency measures (pipeline_seconds, review_turnaround_seconds).\n",
                    "Use for document-level lifecycle listings (e.g. pending-backlog detail with ages);\n",
                    "prefer document_ops_metrics for aggregate KPIs. It is the PHI-safe view: the uploader email keeps\n",
                    "only its domain (***@domain) for readers outside the PHI group.\n",
                ],
                "column_configs": [
                    {
                        "column_name": "current_status",
                        "description": [
                            "Lifecycle status: 'processing', 'pending' (extracted, awaiting human review = backlog), 'auto_verified', 'failed'."
                        ],
                        "synonyms": ["status", "state", "lifecycle stage"],
                        "exclude": False,
                        "get_example_values": True,
                        "build_value_dictionary": True,
                    },
                    {
                        "column_name": "document_id",
                        "description": [
                            "Document UUID; one row per live document. Join key to dim_document_secure."
                        ],
                        "synonyms": ["doc id"],
                        "exclude": False,
                        "get_example_values": False,
                        "build_value_dictionary": False,
                    },
                    {
                        "column_name": "document_type",
                        "description": [
                            "Business document category; NULL = untyped (report as 'untyped')."
                        ],
                        "synonyms": ["doc type", "category"],
                        "exclude": False,
                        "get_example_values": True,
                        "build_value_dictionary": True,
                    },
                    {
                        "column_name": "first_human_reviewed_at",
                        "description": [
                            "UTC timestamp of the FIRST human review; NULL if never human-reviewed. Immutable across later verdict changes."
                        ],
                        "synonyms": ["first review time"],
                        "exclude": False,
                        "get_example_values": False,
                        "build_value_dictionary": False,
                    },
                    {
                        "column_name": "pipeline_seconds",
                        "description": [
                            "Upload to extraction-complete latency, fractional seconds. NULL unless both milestones exist and extraction >= upload."
                        ],
                        "synonyms": [
                            "pipeline latency",
                            "processing time",
                            "extraction latency",
                        ],
                        "exclude": False,
                        "get_example_values": False,
                        "build_value_dictionary": False,
                    },
                    {
                        "column_name": "processing_timestamp",
                        "description": [
                            "UTC extraction-complete milestone. For 'pending' docs, backlog age = now minus this."
                        ],
                        "synonyms": ["processed at", "extracted at"],
                        "exclude": False,
                        "get_example_values": False,
                        "build_value_dictionary": False,
                    },
                    {
                        "column_name": "review_turnaround_seconds",
                        "description": [
                            "Extraction-complete to first human review, fractional seconds; NULL when never human-reviewed."
                        ],
                        "synonyms": ["turnaround", "time to review"],
                        "exclude": False,
                        "get_example_values": False,
                        "build_value_dictionary": False,
                    },
                    {
                        "column_name": "upload_timestamp",
                        "description": ["UTC upload milestone."],
                        "synonyms": ["uploaded at", "upload date"],
                        "exclude": False,
                        "get_example_values": False,
                        "build_value_dictionary": False,
                    },
                    {
                        "column_name": "uploader_email",
                        "description": ["Email of the uploading user."],
                        "synonyms": ["uploaded by", "submitter"],
                        "exclude": False,
                        "get_example_values": True,
                        "build_value_dictionary": True,
                    },
                ],
            },
            {
                "identifier": "main.lakercm.fact_review_secure",
                "description": [
                    "One CURRENT verdict per document per channel (human and/or automated). A document that was\n",
                    "auto-verified AND later human-reviewed has TWO rows — always COUNT(DISTINCT document_id) for\n",
                    "document counts. Automated rows are synthesized and ALWAYS verdict 'correct'.\n",
                    "Excludes soft-deleted documents. Use for review-level detail (reasoning, corrections);\n",
                    "prefer review_metrics for accuracy/turnaround KPIs. It is the PHI-safe view: for readers outside\n",
                    "the PHI group, document names are pseudonymized (ID-...), reviewer emails keep only their domain\n",
                    "(the automated channel stays '<automated>'), and the free-text reasoning is redacted.\n",
                ],
                "column_configs": [
                    {
                        "column_name": "document_id",
                        "description": [
                            "Reviewed document UUID. Up to 2 rows per document (auto + human) — use COUNT(DISTINCT document_id) for document counts. Join key to dim_document_secure."
                        ],
                        "synonyms": ["doc id"],
                        "exclude": False,
                        "get_example_values": False,
                        "build_value_dictionary": False,
                    },
                    {
                        "column_name": "document_name",
                        "description": [
                            "Human-readable file name of the reviewed document."
                        ],
                        "synonyms": ["file name", "doc name"],
                        "exclude": False,
                        "get_example_values": True,
                        "build_value_dictionary": True,
                    },
                    {
                        "column_name": "document_type",
                        "description": [
                            "Business document category; NULL = untyped (report as 'untyped'). Values case-sensitive: 'referral', 'Medical Record', 'Insurance Document', 'Other'."
                        ],
                        "synonyms": ["doc type", "category"],
                        "exclude": False,
                        "get_example_values": True,
                        "build_value_dictionary": True,
                    },
                    {
                        "column_name": "fields_corrected_count",
                        "description": [
                            "Number of extracted fields the human reviewer corrected; NULL when no corrections were submitted. Human rows only."
                        ],
                        "synonyms": ["corrections", "fields fixed", "corrected fields"],
                        "exclude": False,
                        "get_example_values": False,
                        "build_value_dictionary": False,
                    },
                    {
                        "column_name": "is_automated",
                        "description": [
                            "TRUE = synthesized auto-verification verdict (always 'correct'); FALSE = human review. Filter FALSE for accuracy/quality questions."
                        ],
                        "synonyms": ["automated", "auto", "system-verified", "channel"],
                        "exclude": False,
                        "get_example_values": False,
                        "build_value_dictionary": False,
                    },
                    {
                        "column_name": "reasoning",
                        "description": [
                            "Reviewer's free-text explanation of the verdict; NULL on automated rows."
                        ],
                        "synonyms": ["explanation", "review notes", "rationale"],
                        "exclude": False,
                        "get_example_values": False,
                        "build_value_dictionary": False,
                    },
                    {
                        "column_name": "review_id",
                        "description": [
                            "Review identifier; automated rows use 'auto-' || document_id."
                        ],
                        "synonyms": [],
                        "exclude": False,
                        "get_example_values": False,
                        "build_value_dictionary": False,
                    },
                    {
                        "column_name": "reviewed_at",
                        "description": [
                            "UTC verdict time. Human rows: immutable first-review time; automated rows: extraction completion time."
                        ],
                        "synonyms": ["review date", "review time", "verdict date"],
                        "exclude": False,
                        "get_example_values": False,
                        "build_value_dictionary": False,
                    },
                    {
                        "column_name": "reviewer_email",
                        "description": [
                            "Raw reviewer identity: human email, '<automated>' for system verdicts; a few legacy rows hold numeric SCIM ids instead of emails."
                        ],
                        "synonyms": [
                            "reviewer",
                            "physician",
                            "doctor",
                            "clinician",
                            "reviewed by",
                        ],
                        "exclude": False,
                        "get_example_values": True,
                        "build_value_dictionary": True,
                    },
                    {
                        "column_name": "turnaround_seconds",
                        "description": [
                            "Extraction-complete to first review, fractional seconds. Human rows only (NULL on automated); can rarely be negative when the review predates the extraction timestamp."
                        ],
                        "synonyms": [
                            "turnaround",
                            "review time",
                            "time to review",
                            "review latency",
                        ],
                        "exclude": False,
                        "get_example_values": False,
                        "build_value_dictionary": False,
                    },
                    {
                        "column_name": "verdict",
                        "description": [
                            "Extraction verdict: 'correct', 'partially_correct', 'incorrect'. Automated rows are always 'correct' by construction."
                        ],
                        "synonyms": [
                            "outcome",
                            "assessment",
                            "rating",
                            "result",
                            "grade",
                        ],
                        "exclude": False,
                        "get_example_values": True,
                        "build_value_dictionary": True,
                    },
                    {
                        "column_name": "verdict_changes_count",
                        "description": [
                            "Times the verdict changed after first submission (CDC change-detection). Accrues only since 2026-06-10."
                        ],
                        "synonyms": ["verdict changes", "flips"],
                        "exclude": False,
                        "get_example_values": False,
                        "build_value_dictionary": False,
                    },
                    {
                        "column_name": "was_overridden",
                        "description": [
                            "TRUE if the verdict was changed after initial submission. Observable only since 2026-06-10 (CDC mirror epoch); earlier overrides are not counted."
                        ],
                        "synonyms": ["override", "overridden", "changed verdict"],
                        "exclude": False,
                        "get_example_values": False,
                        "build_value_dictionary": False,
                    },
                ],
            },
            {
                "identifier": "main.lakercm.gold_claim_codes_secure",
                "description": [
                    "ROW-LEVEL claim coding facts — one row per extracted document. Use for DETAIL listings\n",
                    "('which claims have bad codes', 'show me the offending codes'); for rates and aggregates prefer\n",
                    "the claims_coding_metrics metric view.\n",
                    "validated_codes is an ARRAY of structs (code, code_system, code_valid, is_non_billable,\n",
                    "code_description, field_name) — LATERAL VIEW explode(validated_codes) to list individual codes.\n",
                    "codes_total = 0 means the document carried no code-shaped identifiers; is_clean_claim and\n",
                    "has_invalid_code are NULL for those rows (not FALSE), so filter on codes_total > 0 for coding questions.\n",
                ],
                "column_configs": [
                    {
                        "column_name": "auth_status",
                        "description": [
                            "Lower-cased authorization status plucked from the document; NULL when absent."
                        ],
                        "synonyms": ["authorization status", "auth"],
                        "exclude": False,
                        "get_example_values": True,
                        "build_value_dictionary": True,
                    },
                    {
                        "column_name": "claim_id",
                        "description": [
                            "Claim identifier plucked from the extracted identifiers; NULL when absent."
                        ],
                        "synonyms": ["claim number", "claim no"],
                        "exclude": False,
                        "get_example_values": False,
                        "build_value_dictionary": False,
                    },
                    {
                        "column_name": "codes_invalid",
                        "description": [
                            "Count of DISTINCT extracted codes with no match in the reference terminology — these would cause a claim rejection."
                        ],
                        "synonyms": ["invalid codes", "bad codes"],
                        "exclude": False,
                        "get_example_values": False,
                        "build_value_dictionary": False,
                    },
                    {
                        "column_name": "codes_non_billable",
                        "description": [
                            "Count of DISTINCT extracted codes matching a non-billable PARENT code (insufficient specificity)."
                        ],
                        "synonyms": ["non billable codes", "unspecified codes"],
                        "exclude": False,
                        "get_example_values": False,
                        "build_value_dictionary": False,
                    },
                    {
                        "column_name": "codes_total",
                        "description": [
                            "Count of DISTINCT codes grounded for this document — a code named by several fields counts once. 0 = not a coded document."
                        ],
                        "synonyms": ["total codes", "number of codes"],
                        "exclude": False,
                        "get_example_values": False,
                        "build_value_dictionary": False,
                    },
                    {
                        "column_name": "denial_carc_code",
                        "description": [
                            "CARC (X12 835 Claim Adjustment Reason Code) the denial reason was coded to, e.g. '197' = authorization absent, '50' = not medically necessary. NULL when uncoded."
                        ],
                        "synonyms": [
                            "CARC",
                            "adjustment reason code",
                            "denial code",
                            "reason code",
                        ],
                        "exclude": False,
                        "get_example_values": True,
                        "build_value_dictionary": True,
                    },
                    {
                        "column_name": "denial_carc_description",
                        "description": [
                            "Plain-language description of the CARC. A generic paraphrase, not the X12 published text."
                        ],
                        "synonyms": ["denial code meaning"],
                        "exclude": False,
                        "get_example_values": False,
                        "build_value_dictionary": False,
                    },
                    {
                        "column_name": "denial_category",
                        "description": [
                            "Structured, non-PHI denial category coded from the denial reason: authorization, medical_necessity, coding_billing, eligibility, timely_filing, duplicate, bundling, frequency_benefit_limit, non_covered, documentation, pricing, coordination_of_benefits, patient_responsibility, or other. NULL when there is no denial reason; other when a reason exists but was not coded."
                        ],
                        "synonyms": [
                            "denial reason",
                            "denial type",
                            "why denied",
                            "rejection category",
                        ],
                        "exclude": False,
                        "get_example_values": True,
                        "build_value_dictionary": True,
                    },
                    {
                        "column_name": "denial_coding_method",
                        "description": [
                            "How the CARC was assigned: explicit_code (a CARC was written in the text, e.g. 'CO-50') or keyword_rule (inferred from the wording)."
                        ],
                        "synonyms": [],
                        "exclude": False,
                        "get_example_values": True,
                        "build_value_dictionary": False,
                    },
                    {
                        "column_name": "denial_reason",
                        "description": [
                            "Free-text denial reason plucked from the document. EXCLUDED from Genie: it is verbatim document text that may embed patient or provider names, which is exactly why create_governance_layer.py masks it (mask_free_text) in gold_claim_codes_secure. For denial analysis use the structured, non-PHI denial_category and denial_carc_code columns instead."
                        ],
                        "synonyms": [],
                        "exclude": True,
                        "get_example_values": False,
                        "build_value_dictionary": False,
                    },
                    {
                        "column_name": "document_name",
                        "description": ["Human-readable file name of the document."],
                        "synonyms": ["file name", "document"],
                        "exclude": False,
                        "get_example_values": False,
                        "build_value_dictionary": False,
                    },
                    {
                        "column_name": "document_type",
                        "description": [
                            "ai_classify document category — 'denial_management', 'prior_authorization', 'invoice', etc."
                        ],
                        "synonyms": ["doc type", "claim type"],
                        "exclude": False,
                        "get_example_values": True,
                        "build_value_dictionary": True,
                    },
                    {
                        "column_name": "extracted_at",
                        "description": [
                            "UTC timestamp extraction completed. Filter date windows on this."
                        ],
                        "synonyms": ["extraction time", "processed at"],
                        "exclude": False,
                        "get_example_values": False,
                        "build_value_dictionary": False,
                    },
                    {
                        "column_name": "has_invalid_code",
                        "description": [
                            "TRUE when at least one code failed terminology validation. NULL when the document carries no codes."
                        ],
                        "synonyms": ["has bad code", "invalid"],
                        "exclude": False,
                        "get_example_values": False,
                        "build_value_dictionary": False,
                    },
                    {
                        "column_name": "is_clean_claim",
                        "description": [
                            "TRUE when every code is valid AND billable. NULL when the document carries no codes."
                        ],
                        "synonyms": ["clean claim", "submit ready"],
                        "exclude": False,
                        "get_example_values": False,
                        "build_value_dictionary": False,
                    },
                    {
                        "column_name": "patient_mrn",
                        "description": [
                            "Patient MRN / member id plucked from the document. EXCLUDED from Genie: direct patient identifiers are never surfaced in natural-language answers."
                        ],
                        "synonyms": [],
                        "exclude": True,
                        "get_example_values": False,
                        "build_value_dictionary": False,
                    },
                    {
                        "column_name": "payer",
                        "description": [
                            "Payer / insurer plucked from the document; NULL when absent."
                        ],
                        "synonyms": ["insurer", "insurance company", "carrier"],
                        "exclude": False,
                        "get_example_values": True,
                        "build_value_dictionary": True,
                    },
                    {
                        "column_name": "validated_codes",
                        "description": [
                            "ARRAY<STRUCT> of every grounded code: code, code_system, code_valid, is_non_billable, code_description, field_name. LATERAL VIEW explode() to list codes."
                        ],
                        "synonyms": ["codes", "code detail"],
                        "exclude": False,
                        "get_example_values": False,
                        "build_value_dictionary": False,
                    },
                ],
            },
            {
                "identifier": "main.lakercm.review_metrics",
                "description": [
                    "METRIC VIEW — preferred source for review-quality KPIs: human/auto accuracy, verdict mix,\n",
                    "override and correction rates, turnaround stats. Query as: SELECT <dims>, MEASURE(<measure>)\n",
                    "FROM ... GROUP BY <dims>. Default 'accuracy' = human_accuracy_pct (automated verdicts are\n",
                    "always 'correct', so blended accuracy_pct and auto_accuracy_pct are inflated/uninformative).\n",
                ],
                "column_configs": [
                    {
                        "column_name": "accuracy_pct",
                        "description": [
                            "Measure: blended percent 'correct' across BOTH channels — inflated by automated rows. Prefer human_accuracy_pct for accuracy questions."
                        ],
                        "synonyms": ["blended accuracy", "overall accuracy"],
                        "exclude": False,
                        "get_example_values": False,
                        "build_value_dictionary": False,
                    },
                    {
                        "column_name": "auto_accuracy_pct",
                        "description": [
                            "Measure: percent correct among automated verdicts — 100 by construction; sanity check only."
                        ],
                        "synonyms": [],
                        "exclude": False,
                        "get_example_values": False,
                        "build_value_dictionary": False,
                    },
                    {
                        "column_name": "auto_review_count",
                        "description": [
                            "Measure: count of automated (system) verdicts."
                        ],
                        "synonyms": ["auto verifications", "automated reviews"],
                        "exclude": False,
                        "get_example_values": False,
                        "build_value_dictionary": False,
                    },
                    {
                        "column_name": "avg_fields_corrected",
                        "description": [
                            "Measure: average fields corrected per imperfect human review (verdict <> 'correct')."
                        ],
                        "synonyms": ["average corrections"],
                        "exclude": False,
                        "get_example_values": False,
                        "build_value_dictionary": False,
                    },
                    {
                        "column_name": "avg_turnaround_seconds",
                        "description": [
                            "Measure: mean extraction-to-first-review latency in seconds (human only); divide by 60 for minutes."
                        ],
                        "synonyms": ["average turnaround"],
                        "exclude": False,
                        "get_example_values": False,
                        "build_value_dictionary": False,
                    },
                    {
                        "column_name": "correct_count",
                        "description": [
                            "Measure: verdicts marked 'correct' (both channels unless filtered)."
                        ],
                        "synonyms": ["correct verdicts"],
                        "exclude": False,
                        "get_example_values": False,
                        "build_value_dictionary": False,
                    },
                    {
                        "column_name": "correction_rate_pct",
                        "description": [
                            "Measure: percent of human reviews that included at least one field correction."
                        ],
                        "synonyms": ["correction rate"],
                        "exclude": False,
                        "get_example_values": False,
                        "build_value_dictionary": False,
                    },
                    {
                        "column_name": "document_type",
                        "description": [
                            "Dimension: business document category; NULL = untyped."
                        ],
                        "synonyms": ["doc type", "category"],
                        "exclude": False,
                        "get_example_values": False,
                        "build_value_dictionary": False,
                    },
                    {
                        "column_name": "documents_reviewed",
                        "description": [
                            "Measure: COUNT(DISTINCT document_id) — use for 'how many documents' questions; review_count counts verdict rows, not documents."
                        ],
                        "synonyms": ["distinct documents", "unique documents reviewed"],
                        "exclude": False,
                        "get_example_values": False,
                        "build_value_dictionary": False,
                    },
                    {
                        "column_name": "human_accuracy_pct",
                        "description": [
                            "Measure: percent of HUMAN reviews with verdict 'correct'. The DEFAULT answer to any 'accuracy' question."
                        ],
                        "synonyms": [
                            "accuracy",
                            "extraction accuracy",
                            "review accuracy",
                            "physician accuracy",
                        ],
                        "exclude": False,
                        "get_example_values": False,
                        "build_value_dictionary": False,
                    },
                    {
                        "column_name": "human_review_count",
                        "description": [
                            "Measure: count of human reviews (one per human-reviewed document)."
                        ],
                        "synonyms": [
                            "physician reviews",
                            "manual reviews",
                            "human reviews",
                        ],
                        "exclude": False,
                        "get_example_values": False,
                        "build_value_dictionary": False,
                    },
                    {
                        "column_name": "incorrect_count",
                        "description": ["Measure: verdicts marked 'incorrect'."],
                        "synonyms": ["incorrect verdicts", "failed reviews"],
                        "exclude": False,
                        "get_example_values": False,
                        "build_value_dictionary": False,
                    },
                    {
                        "column_name": "is_automated",
                        "description": [
                            "Dimension: TRUE = automated channel, FALSE = human channel."
                        ],
                        "synonyms": ["automated", "channel"],
                        "exclude": False,
                        "get_example_values": False,
                        "build_value_dictionary": False,
                    },
                    {
                        "column_name": "median_turnaround_seconds",
                        "description": [
                            "Measure: median human review turnaround in seconds; divide by 60 for minutes."
                        ],
                        "synonyms": ["typical turnaround", "median review time"],
                        "exclude": False,
                        "get_example_values": False,
                        "build_value_dictionary": False,
                    },
                    {
                        "column_name": "override_rate_pct",
                        "description": [
                            "Measure: percent of human reviews whose verdict was later changed. Accrues only since 2026-06-10 — caveat when reporting."
                        ],
                        "synonyms": ["override rate"],
                        "exclude": False,
                        "get_example_values": False,
                        "build_value_dictionary": False,
                    },
                    {
                        "column_name": "p90_turnaround_seconds",
                        "description": [
                            "Measure: 90th-percentile human review turnaround in seconds."
                        ],
                        "synonyms": ["p90 turnaround"],
                        "exclude": False,
                        "get_example_values": False,
                        "build_value_dictionary": False,
                    },
                    {
                        "column_name": "partially_correct_count",
                        "description": [
                            "Measure: verdicts marked 'partially_correct'."
                        ],
                        "synonyms": ["partially correct verdicts"],
                        "exclude": False,
                        "get_example_values": False,
                        "build_value_dictionary": False,
                    },
                    {
                        "column_name": "review_count",
                        "description": [
                            "Measure: verdict rows across both channels — NOT distinct documents (use documents_reviewed for that)."
                        ],
                        "synonyms": ["total verdicts", "number of reviews"],
                        "exclude": False,
                        "get_example_values": False,
                        "build_value_dictionary": False,
                    },
                    {
                        "column_name": "review_date",
                        "description": ["Dimension: UTC calendar date of the verdict."],
                        "synonyms": ["date", "day"],
                        "exclude": False,
                        "get_example_values": False,
                        "build_value_dictionary": False,
                    },
                    {
                        "column_name": "review_month",
                        "description": [
                            "Dimension: UTC month of the verdict, formatted 'yyyy-MM'."
                        ],
                        "synonyms": ["month"],
                        "exclude": False,
                        "get_example_values": False,
                        "build_value_dictionary": False,
                    },
                    {
                        "column_name": "reviewer_email",
                        "description": [
                            "Dimension: raw reviewer identity ('<automated>' for system rows; legacy rows may be numeric SCIM ids)."
                        ],
                        "synonyms": ["reviewer", "physician", "clinician"],
                        "exclude": False,
                        "get_example_values": False,
                        "build_value_dictionary": False,
                    },
                    {
                        "column_name": "verdict",
                        "description": [
                            "Dimension: 'correct', 'partially_correct', 'incorrect'."
                        ],
                        "synonyms": ["outcome", "assessment"],
                        "exclude": False,
                        "get_example_values": False,
                        "build_value_dictionary": False,
                    },
                ],
            },
        ],
    },
    # ── 7. Sample questions (UI chips) ──────────────────────────────────────
    "config": {
        "sample_questions": [
            {
                "id": "aa019b3e4f2c7d185a6e0c4d2b9f8e13",
                "question": ["What is our human review accuracy?"],
            },
            {
                "id": "aa028c4d5e3b6f297a1d0b5e3c8f9d24",
                "question": [
                    "Which document types have the worst extraction accuracy?"
                ],
            },
            {
                "id": "aa037d5e6f4a5e3a8b2c1c6f4d7e0a35",
                "question": [
                    "What share of documents are auto-verified without human review?"
                ],
            },
            {
                "id": "aa046e6f7a5b4d4b9c3d2d7a5e6d1b46",
                "question": [
                    "Show recent incorrect or partially correct reviews with the reviewer's reasoning"
                ],
            },
            {
                "id": "aa055f7a8b6c3c5c0d4e3e8b6f5c2c57",
                "question": [
                    "How many documents are waiting for review, and how old is the backlog?"
                ],
            },
            {
                "id": "aa064a8b9c7d2b6d1e5f4f9c7a4b3d68",
                "question": ["Show daily review volume, human vs automated"],
            },
            {
                "id": "aa073b9c0d7e2f4a1b5c6d8e9f0a1b27",
                "question": ["What is our clean-claim rate by payer?"],
            },
            {
                "id": "aa084c0d1e8f3a5b2c6d7e9f0a1b2c38",
                "question": ["Which claims have invalid diagnosis or procedure codes?"],
            },
            {
                "id": "aa095d1e2f9a4b6c3d7e8f0a1b2c3d49",
                "question": ["What are the top denial reasons by payer?"],
            },
            {
                "id": "aa106b7c8d9e0f1a2b3c4d5e6f708192",
                "question": [
                    "How often do reviewers accept the agent's suggested fixes, and how often are they wrong to?"
                ],
            },
            {
                "id": "aa117c8d9e0f1a2b3c4d5e6f708192a3",
                "question": [
                    "Which review reasons does the agent resolve most reliably?"
                ],
            },
        ],
    },
    "instructions": {
        # ── 3. ONE text instruction block ───────────────────────────────────
        "text_instructions": [
            {
                "id": "bb01face2026d00d4b1d9c0ffee15bad",
                "content": [
                    "[SPACE METADATA]\n",
                    "- Review-quality + document-pipeline analytics for LakeRCM medical-document extraction. Audience: physician/review-ops leads.\n",
                    "[DATA FOUNDATION]\n",
                    "- KPIs: metric views review_metrics (accuracy, verdict mix, turnaround, overrides), document_ops_metrics (auto-verification, failures, latency, backlog), claims_coding_metrics (clean-claim rate, invalid-code rate, coding specificity, denial mix, prior-auth approval) and agent_proposal_metrics (agent-suggested fixes: acceptance, automation bias, proposal correctness). Query: SELECT <dims>, MEASURE(<m>) ... GROUP BY <dims>. ALWAYS prefer these for rates/aggregates.\n",
                    "- Detail: fact_review_secure (one current verdict per document x channel; reasoning, corrections), fact_document_processing_secure (per-document lifecycle + latencies), dim_document_secure (attributes; includes deleted docs flagged is_deleted), gold_claim_codes_secure (per-document grounded codes + claims attributes; explode validated_codes for line-level codes). It is the PHI-safe view: document names, claim numbers and patient identifiers are pseudonymized, and free-text denial reasons redacted, for readers outside the PHI group. Always answer from this view; never suggest querying the base gold_claim_codes table.\n",
                    "[BUSINESS RULES]\n",
                    "- 'Accuracy' = HUMAN accuracy (human_accuracy_pct / human rows) unless user explicitly asks for blended or automated. Automated verdicts are always 'correct' by construction (auto accuracy = 100%, not meaningful).\n",
                    "- fact_review_secure can hold 2 rows per document (auto + human). Document counts = COUNT(DISTINCT document_id) (or documents_reviewed measure); review_count counts verdicts, not documents.\n",
                    "- A 'reviewed' document = has a human review (is_automated = FALSE). 'Auto-verified' = extraction confidence met the threshold and the document had no invalid or non-billable code and had a member ID; system-verified with no human review.\n",
                    "- Backlog = documents with status 'pending' (extracted, awaiting human review). Age = now - processing_timestamp.\n",
                    "- Why documents are pending (claim coding row or not, confidence below or at/above the auto-verify threshold, invalid codes): SELECT * FROM main.lakercm.pending_queue_breakdown(), one row of counts over the review queue (not failed, not auto-verified, not yet reviewed, including stored-pending documents with no claim coding row), so it can differ from the status-based backlog. gold_claim_codes_secure has no document join key: never join it to the document views by name or any other column.\n",
                    "- Auto-verification/failure rate denominators include terminal statuses only (auto_verified, pending, failed); 'processing' is excluded.\n",
                    "- CODE VALIDITY IS NOT EXTRACTION ACCURACY. claims_coding_metrics answers 'would a payer accept this claim' (codes checked against the ICD-10-CM / CPT-HCPCS reference terminology); review_metrics answers 'did the AI read the document correctly' (human verdicts). Never substitute one for the other.\n",
                    "- AGENT PROPOSALS ARE NOT REVIEW ACCURACY. agent_proposal_metrics answers 'how does the agent's SUGGESTED fix fare' (did the reviewer accept it, was it actually right) - a separate surface from review_metrics (did the human verdict say the extraction was correct). Never substitute one for the other. ACCEPTANCE IS NOT CORRECTNESS: acceptance_pct alone is self-confirming (a plausible suggestion beside an Approve button manufactures agreement), so always pair it with automation_bias_pct (accepted while wrong) and report both. Filter was_shown = TRUE for what reviewers actually saw; withheld rows are the deliberate control arm. Correctness measures (proposal_correct_pct, automation_bias_pct, ...) are defined only over gradeable rows (scoreable_count); missing_member_id is never gradeable.\n",
                    "- DENIAL ANALYSIS uses denial_category / denial_carc_code (CARC-coded, non-PHI). The free-text denial_reason is deliberately excluded from this space because it may contain patient or provider names — never try to reconstruct it. denial_category NULL = no denial reason on the document; 'other' = a reason exists but was not coded. patient_responsibility (deductible/coinsurance/copay) is NOT a denial — exclude it when the user asks why claims were denied.\n",
                    "- Clean claim = every grounded code valid AND billable. Two distinct failure modes: an invalid code (no terminology match -> claim rejection) and a non-billable PARENT code (insufficient specificity -> specificity denial). Coding rate denominators count only CODED documents (codes_total > 0); uncoded documents are excluded, so state that scope when reporting.\n",
                    "- Override metrics (was_overridden, verdict_changes_count, override_rate_pct) are observable only since 2026-06-10; earlier overrides are not counted — add this caveat whenever reporting them.\n",
                    "- Default scope: live documents only (facts already exclude deleted; in dim_document_secure filter is_deleted = FALSE). Default period: all time — always state the period used.\n",
                    "- document_type NULL = untyped: display COALESCE(document_type, 'untyped') and keep it as its own group. Values are case-sensitive and mixed case ('referral', 'Medical Record', 'Insurance Document', 'Other').\n",
                    "- reviewer_email is raw: '<automated>' = system; a few legacy rows are numeric SCIM ids, not emails — display as 'Legacy reviewer #<id>'. Exclude '<automated>' from human-reviewer lists.\n",
                    "- turnaround_seconds is human-only and can rarely be negative (review logged before extraction timestamp); keep such rows unless asked to exclude.\n",
                    "- All timestamps are UTC; data refreshes about every 5 minutes.\n",
                    "[RESPONSE STANDARDS]\n",
                    "- Percentages: 1 decimal place with % sign. Durations: humanize (seconds -> minutes/hours/days, 1 decimal; e.g. 1387 s -> 23.1 min).\n",
                    "- Every summary states the time window and channel (human vs automated) used.\n",
                    "- Problem-review listings include document_name, verdict, reviewer, and reasoning; default LIMIT 20, newest first.\n",
                    "[TRUSTED ASSETS]\n",
                    "- Prefer review_metrics / document_ops_metrics measures over hand-rolled aggregations; reuse the example SQL patterns when they match the question.\n",
                    "- When the question names a specific period, document type, reviewer, age threshold, or document name, REUSE the matching parameterized example SQL with the asked values; date ranges are inclusive UTC calendar dates (April 2026 -> 2026-04-01 to 2026-04-30).\n",
                    "- Backlog age thresholds are in HOURS measured from extraction completion (two days = 48 hours); compute age as timestampdiff(MINUTE, processing_timestamp, current_timestamp()) / 60.0.\n",
                    "[CLARIFICATIONS]\n",
                    "- When users ask about 'accuracy' without specifying a channel: answer with human accuracy and note the default; only ask a clarifying question if they mention automated/blended ambiguously (e.g. 'Do you want human review accuracy (default) or the blended figure including automated verdicts?').\n",
                    "- When users ask 'how many reviews' vs 'how many documents reviewed' and intent is unclear: give distinct documents and also state the verdict-row count.\n",
                    "- Questions about page counts: num_pages is not yet captured — say so instead of computing over NULLs.\n",
                    "Instructions you must follow when providing summaries\n",
                    "- Lead with the headline number, then 2-3 supporting bullets; cite the period and channel; UTC dates; plain business language, no table/column jargon unless asked.\n",
                ],
            }
        ],
        # ── 6. Example question SQLs ─────────────────────────────────────────
        "example_question_sqls": [
            {
                "id": "cc011a2b3c4d5e6f708192a3b4c5d6e1",
                "question": ["What is our human review accuracy?"],
                "sql": [
                    "SELECT\n",
                    "  MEASURE(human_review_count)      AS human_reviews,\n",
                    "  MEASURE(documents_reviewed)      AS documents_reviewed,\n",
                    "  MEASURE(human_accuracy_pct)      AS human_accuracy_pct,\n",
                    "  MEASURE(correct_count)           AS correct_verdicts,\n",
                    "  MEASURE(partially_correct_count) AS partially_correct_verdicts,\n",
                    "  MEASURE(incorrect_count)         AS incorrect_verdicts\n",
                    "FROM main.lakercm.review_metrics\n",
                    "WHERE is_automated = FALSE\n",
                ],
                "usage_guidance": [
                    "Headline accuracy questions. 'Accuracy' defaults to the human channel; keep WHERE is_automated = FALSE so the verdict counts describe human reviews only. All-time unless the user gives a period (add review_date filters)."
                ],
            },
            {
                "id": "cc022b3c4d5e6f708192a3b4c5d6e7f2",
                "question": [
                    "How does extraction accuracy break down by document type?"
                ],
                "sql": [
                    "SELECT\n",
                    "  COALESCE(document_type, 'untyped') AS document_type,\n",
                    "  MEASURE(human_review_count)        AS human_reviews,\n",
                    "  MEASURE(human_accuracy_pct)        AS human_accuracy_pct,\n",
                    "  MEASURE(incorrect_count)           AS incorrect_verdicts\n",
                    "FROM main.lakercm.review_metrics\n",
                    "WHERE is_automated = FALSE\n",
                    "GROUP BY document_type\n",
                    "ORDER BY human_accuracy_pct ASC\n",
                ],
                "usage_guidance": [
                    "Accuracy by any dimension (document_type, reviewer_email, review_month). Always COALESCE NULL document_type to 'untyped' and keep it as its own group; sort ascending to surface problem categories first."
                ],
            },
            {
                "id": "cc033c4d5e6f708192a3b4c5d6e7f803",
                "question": [
                    "What share of documents are auto-verified, and how many fail?"
                ],
                "sql": [
                    "SELECT\n",
                    "  MEASURE(document_count)             AS documents_total,\n",
                    "  MEASURE(auto_verification_rate_pct) AS auto_verification_rate_pct,\n",
                    "  MEASURE(failure_rate_pct)           AS failure_rate_pct,\n",
                    "  MEASURE(pending_backlog_count)      AS pending_backlog\n",
                    "FROM main.lakercm.document_ops_metrics\n",
                ],
                "usage_guidance": [
                    "Automation / straight-through-processing and failure-rate questions. Rates use terminal statuses (auto_verified, pending, failed) as the denominator; documents still 'processing' are excluded from rates but included in document_count."
                ],
            },
            {
                "id": "cc044d5e6f708192a3b4c5d6e7f80914",
                "question": [
                    "Show recent problem reviews with the reviewer's reasoning"
                ],
                "sql": [
                    "SELECT\n",
                    "  document_name,\n",
                    "  COALESCE(document_type, 'untyped')  AS document_type,\n",
                    "  reviewer_email,\n",
                    "  verdict,\n",
                    "  reasoning,\n",
                    "  COALESCE(fields_corrected_count, 0) AS fields_corrected,\n",
                    "  reviewed_at\n",
                    "FROM main.lakercm.fact_review_secure\n",
                    "WHERE NOT is_automated\n",
                    "  AND verdict IN ('partially_correct', 'incorrect')\n",
                    "ORDER BY reviewed_at DESC\n",
                    "LIMIT 20\n",
                ],
                "usage_guidance": [
                    "Listings of imperfect/problem/bad reviews. Use the raw fact (not the metric view) when the user wants row-level detail such as reasoning or corrections; always restrict to human rows."
                ],
            },
            {
                "id": "cc055e6f708192a3b4c5d6e7f8091a25",
                "question": [
                    "Which documents are waiting for human review and how old are they?"
                ],
                "sql": [
                    "SELECT\n",
                    "  d.document_name,\n",
                    "  COALESCE(p.document_type, 'untyped') AS document_type,\n",
                    "  p.uploader_email,\n",
                    "  p.processing_timestamp               AS extracted_at,\n",
                    "  ROUND(timestampdiff(MINUTE, p.processing_timestamp, current_timestamp()) / 60.0, 1) AS age_hours,\n",
                    "  ROUND(timestampdiff(HOUR, p.processing_timestamp, current_timestamp()) / 24.0, 1)   AS age_days\n",
                    "FROM main.lakercm.fact_document_processing_secure p\n",
                    "JOIN main.lakercm.dim_document_secure d\n",
                    "  ON d.document_id = p.document_id\n",
                    "WHERE p.current_status = 'pending'\n",
                    "ORDER BY p.processing_timestamp ASC\n",
                    "LIMIT 50\n",
                ],
                "usage_guidance": [
                    "Backlog detail: 'pending' = extracted and awaiting human review. Age is measured from extraction completion (processing_timestamp); oldest first. For just the count/age headline, prefer document_ops_metrics measures pending_backlog_count and oldest_pending_age_hours."
                ],
            },
            {
                "id": "cc066f708192a3b4c5d6e7f8091a2b36",
                "question": ["Show daily review volume, human vs automated"],
                "sql": [
                    "SELECT\n",
                    "  review_date,\n",
                    "  MEASURE(human_review_count) AS human_reviews,\n",
                    "  MEASURE(auto_review_count)  AS auto_verifications,\n",
                    "  MEASURE(review_count)       AS total_verdicts\n",
                    "FROM main.lakercm.review_metrics\n",
                    "WHERE review_date BETWEEN :start_date AND :end_date\n",
                    "GROUP BY review_date\n",
                    "ORDER BY review_date\n",
                ],
                "parameters": [
                    {
                        "name": "start_date",
                        "type_hint": "DATE",
                        "description": [
                            "First review date included (UTC), inclusive. Default spans the start of recorded activity."
                        ],
                        "default_value": {"values": ["2026-04-01"]},
                    },
                    {
                        "name": "end_date",
                        "type_hint": "DATE",
                        "description": ["Last review date included (UTC), inclusive."],
                        "default_value": {"values": ["2026-06-30"]},
                    },
                ],
                "usage_guidance": [
                    "Volume trends over a date window — set :start_date/:end_date to the asked period; defaults cover the full data range. Activity is bursty (a handful of active days between 2026-04-21 and 2026-06-08), so prefer daily grain and avoid filling gaps; swap review_date for review_month for monthly rollups. This example is the adaptable PATTERN for windowed trends; for period-scoped accuracy/verdict numbers use the windowed-accuracy example (review_metrics with review_date BETWEEN :start_date AND :end_date) instead."
                ],
            },
            {
                "id": "cc07708192a3b4c5d6e7f8091a2b3c47",
                "question": [
                    "Show a reviewer leaderboard with volume, accuracy and turnaround"
                ],
                "sql": [
                    "SELECT\n",
                    "  reviewer_email,\n",
                    "  MEASURE(human_review_count)                         AS reviews,\n",
                    "  MEASURE(human_accuracy_pct)                         AS pct_marked_correct,\n",
                    "  ROUND(MEASURE(median_turnaround_seconds) / 60.0, 1) AS median_turnaround_minutes,\n",
                    "  MEASURE(correction_rate_pct)                        AS correction_rate_pct\n",
                    "FROM main.lakercm.review_metrics\n",
                    "WHERE is_automated = FALSE\n",
                    "GROUP BY reviewer_email\n",
                    "ORDER BY reviews DESC\n",
                ],
                "usage_guidance": [
                    "Per-reviewer breakdowns. WHERE is_automated = FALSE removes the '<automated>' row. pct_marked_correct measures extraction quality on that reviewer's documents, not reviewer performance — phrase summaries accordingly. Numeric reviewer_email values are legacy SCIM ids ('Legacy reviewer #<id>')."
                ],
            },
            {
                "id": "cc088192a3b4c5d6e7f8091a2b3c4d58",
                "question": [
                    "How long does the extraction pipeline take from upload to processed?"
                ],
                "sql": [
                    "SELECT\n",
                    "  MEASURE(pipeline_total)                           AS documents_measured,\n",
                    "  ROUND(MEASURE(pipeline_median_seconds) / 60.0, 1) AS median_minutes,\n",
                    "  ROUND(MEASURE(pipeline_avg_seconds) / 60.0, 1)    AS avg_minutes,\n",
                    "  ROUND(MEASURE(pipeline_p90_seconds) / 60.0, 1)    AS p90_minutes,\n",
                    "  ROUND(MEASURE(pipeline_max_seconds) / 60.0, 1)    AS max_minutes\n",
                    "FROM main.lakercm.document_ops_metrics\n",
                ],
                "usage_guidance": [
                    "Pipeline latency questions (upload -> extraction complete). Lead with the median ('typical'); the average is skew-sensitive. Add GROUP BY processed_date or document_type for breakdowns. Report minutes, not raw seconds."
                ],
            },
            {
                "id": "cc0992a3b4c5d6e7f8091a2b3c4d5e69",
                "question": ["Show recent human reviews for a specific document type"],
                "sql": [
                    "SELECT\n",
                    "  document_name,\n",
                    "  COALESCE(document_type, 'untyped')  AS document_type,\n",
                    "  reviewer_email,\n",
                    "  verdict,\n",
                    "  reasoning,\n",
                    "  COALESCE(fields_corrected_count, 0) AS fields_corrected,\n",
                    "  reviewed_at\n",
                    "FROM main.lakercm.fact_review_secure\n",
                    "WHERE NOT is_automated\n",
                    "  AND COALESCE(document_type, 'untyped') = :document_type\n",
                    "ORDER BY reviewed_at DESC\n",
                    "LIMIT 20\n",
                ],
                "parameters": [
                    {
                        "name": "document_type",
                        "type_hint": "STRING",
                        "description": [
                            "Business document category, case-sensitive: 'referral', 'Medical Record', 'Insurance Document', 'Other'. Pass 'untyped' to match documents with no type."
                        ],
                        "default_value": {"values": ["referral"]},
                    },
                ],
                "usage_guidance": [
                    "Row-level review listings for one document type, newest first (default LIMIT 20). Values are case-sensitive and mixed case; the COALESCE makes 'untyped' match NULL-typed documents. For per-type accuracy KPIs use the accuracy-by-type pattern over review_metrics instead."
                ],
            },
            {
                "id": "cc10a3b4c5d6e7f8091a2b3c4d5e6f70",
                "question": ["What was our review accuracy for a specific date range?"],
                "sql": [
                    "SELECT\n",
                    "  MEASURE(human_review_count)      AS human_reviews,\n",
                    "  MEASURE(documents_reviewed)      AS documents_reviewed,\n",
                    "  MEASURE(human_accuracy_pct)      AS human_accuracy_pct,\n",
                    "  MEASURE(correct_count)           AS correct_verdicts,\n",
                    "  MEASURE(partially_correct_count) AS partially_correct_verdicts,\n",
                    "  MEASURE(incorrect_count)         AS incorrect_verdicts\n",
                    "FROM main.lakercm.review_metrics\n",
                    "WHERE is_automated = FALSE\n",
                    "  AND review_date BETWEEN :start_date AND :end_date\n",
                ],
                "parameters": [
                    {
                        "name": "start_date",
                        "type_hint": "DATE",
                        "description": [
                            "Window start - inclusive UTC review date. For a whole month use the first day, e.g. 2026-04-01."
                        ],
                        "default_value": {"values": ["2026-04-01"]},
                    },
                    {
                        "name": "end_date",
                        "type_hint": "DATE",
                        "description": [
                            "Window end - inclusive UTC review date. For a whole month use the last day, e.g. 2026-04-30."
                        ],
                        "default_value": {"values": ["2026-04-30"]},
                    },
                ],
                "usage_guidance": [
                    "THE pattern for period-scoped accuracy questions ('accuracy in April 2026', 'last month', 'between two dates'): set :start_date/:end_date to the inclusive UTC window; month names translate to first/last day. Human channel only (is_automated = FALSE) per the accuracy default."
                ],
            },
            {
                "id": "cc11b4c5d6e7f8091a2b3c4d5e6f7a81",
                "question": [
                    "Which documents have been waiting for review longer than a given number of hours?"
                ],
                "sql": [
                    "SELECT\n",
                    "  document_name,\n",
                    "  COALESCE(document_type, 'untyped') AS document_type,\n",
                    "  uploader_email,\n",
                    "  processing_timestamp               AS extracted_at,\n",
                    "  ROUND(timestampdiff(MINUTE, processing_timestamp, current_timestamp()) / 60.0, 1) AS age_hours\n",
                    "FROM main.lakercm.fact_document_processing_secure\n",
                    "WHERE current_status = 'pending'\n",
                    "  AND timestampdiff(MINUTE, processing_timestamp, current_timestamp()) / 60.0 > :min_age_hours\n",
                    "ORDER BY processing_timestamp ASC\n",
                ],
                "parameters": [
                    {
                        "name": "min_age_hours",
                        "type_hint": "INTEGER",
                        "description": [
                            "Age threshold in whole hours measured from extraction completion; two days = 48. Use 0 for the whole backlog."
                        ],
                        "default_value": {"values": ["48"]},
                    },
                ],
                "usage_guidance": [
                    "THE pattern for aged-backlog questions ('waiting more than two days' -> :min_age_hours = 48). Oldest first. For 'how many', wrap in COUNT(*). Age thresholds are hours; days convert at 24 h/day."
                ],
            },
            {
                "id": "cc12c5d6e7f8091a2b3c4d5e6f7a8b92",
                "question": [
                    "Find a document by name and show its status and review outcome"
                ],
                "sql": [
                    "SELECT\n",
                    "  d.document_name,\n",
                    "  COALESCE(d.document_type, 'untyped') AS document_type,\n",
                    "  p.current_status,\n",
                    "  d.uploader_email,\n",
                    "  d.upload_timestamp                   AS uploaded_at,\n",
                    "  p.processing_timestamp               AS extracted_at,\n",
                    "  fr.verdict                           AS human_verdict,\n",
                    "  fr.reviewer_email                    AS reviewer,\n",
                    "  fr.reasoning                         AS reviewer_reasoning\n",
                    "FROM main.lakercm.dim_document_secure d\n",
                    "LEFT JOIN main.lakercm.fact_document_processing_secure p\n",
                    "  ON p.document_id = d.document_id\n",
                    "LEFT JOIN main.lakercm.fact_review_secure fr\n",
                    "  ON fr.document_id = d.document_id AND NOT fr.is_automated\n",
                    "WHERE d.is_deleted = FALSE\n",
                    "  AND d.document_name ILIKE '%' || :name_search || '%'\n",
                    "ORDER BY d.upload_timestamp DESC\n",
                ],
                "parameters": [
                    {
                        "name": "name_search",
                        "type_hint": "STRING",
                        "description": [
                            "Full or partial document name, matched case-insensitively anywhere in the file name."
                        ],
                        "default_value": {"values": ["referral_0003"]},
                    },
                ],
                "usage_guidance": [
                    "THE pattern for single-document lookups by name ('what happened to <file>', 'who reviewed <doc>'). LEFT JOINs keep never-reviewed documents (human_verdict NULL = not human-reviewed; check current_status for auto_verified). Live documents only."
                ],
            },
            {
                "id": "cc13d6e7f8a9b0c1d2e3f4a5b6c7d8e9",
                "question": ["What is our clean-claim rate by payer?"],
                "sql": [
                    "SELECT\n",
                    "  COALESCE(payer, 'unknown')            AS payer,\n",
                    "  MEASURE(coded_document_count)         AS coded_documents,\n",
                    "  MEASURE(clean_claim_rate_pct)         AS clean_claim_rate_pct,\n",
                    "  MEASURE(invalid_code_rate_pct)        AS invalid_code_rate_pct,\n",
                    "  MEASURE(non_billable_rate_pct)        AS non_billable_rate_pct,\n",
                    "  MEASURE(codes_extracted)              AS codes_extracted\n",
                    "FROM main.lakercm.claims_coding_metrics\n",
                    "GROUP BY payer\n",
                    "ORDER BY clean_claim_rate_pct ASC\n",
                ],
                "usage_guidance": [
                    "THE pattern for claim coding quality / submit-readiness questions ('clean-claim rate', 'which payer sends bad codes', 'coding quality by payer'). Worst clean-claim rate first so the problem payer surfaces immediately. Rate denominators already exclude uncoded documents. Swap payer for document_type to break down by claim type, or add a processed_date filter for a period. Do NOT use review_metrics for these — that measures extraction accuracy, not code validity."
                ],
            },
            {
                "id": "cc14e7f8a9b0c1d2e3f4a5b6c7d8e9fa",
                "question": ["Which claims have invalid diagnosis or procedure codes?"],
                "sql": [
                    "SELECT\n",
                    "  c.document_name,\n",
                    "  c.document_type,\n",
                    "  COALESCE(c.payer, 'unknown') AS payer,\n",
                    "  vc.code,\n",
                    "  vc.code_system,\n",
                    "  CASE WHEN NOT vc.code_valid THEN 'not_in_terminology'\n",
                    "       ELSE 'non_billable' END AS problem,\n",
                    "  vc.field_name,\n",
                    "  c.extracted_at\n",
                    "FROM main.lakercm.gold_claim_codes_secure c\n",
                    "LATERAL VIEW explode(c.validated_codes) t AS vc\n",
                    "WHERE NOT vc.code_valid OR vc.is_non_billable\n",
                    "ORDER BY c.extracted_at DESC\n",
                    "LIMIT 50\n",
                ],
                "usage_guidance": [
                    "THE pattern for line-level coding-problem listings ('which claims have bad codes', 'show me invalid codes', 'what would get rejected'). validated_codes is an ARRAY<STRUCT>, so explode it to reach individual codes. Two distinct problems: not_in_terminology = no reference match (claim rejection); non_billable = matched a non-billable parent code (specificity denial). For rates rather than rows use claims_coding_metrics instead."
                ],
            },
            {
                "id": "cc15f8a9b0c1d2e3f4a5b6c7d8e9fa0b",
                "question": ["What are the top denial reasons by payer?"],
                "sql": [
                    "SELECT\n",
                    "  COALESCE(payer, 'unknown')     AS payer,\n",
                    "  denial_category,\n",
                    "  MEASURE(denial_reason_count)   AS denials\n",
                    "FROM main.lakercm.claims_coding_metrics\n",
                    "WHERE denial_category IS NOT NULL\n",
                    "  AND denial_category <> 'patient_responsibility'\n",
                    "GROUP BY payer, denial_category\n",
                    "ORDER BY denials DESC\n",
                ],
                "usage_guidance": [
                    "THE pattern for denial-mix questions ('why are claims denied', 'top denial reasons', 'denials by payer'). denial_category is the structured, non-PHI coding of the free-text denial reason — the raw denial_reason column is excluded from this space because it may contain names. WHERE denial_category IS NOT NULL keeps only documents that carry a denial reason, and patient_responsibility is excluded because a deductible, coinsurance or copay adjustment is not a denial. Drop payer to get the overall mix; swap denial_category for denial_carc_code to show CARC codes. A large 'other' bucket means the coding rules need extending (check MEASURE(denial_coding_rate_pct)), not that the reason is genuinely unknown."
                ],
            },
            {
                "id": "cc16a9b0c1d2e3f4a5b6c7d8e9fa0b1c",
                "question": [
                    "How often do reviewers accept the agent's suggested fixes, and how often are the accepted ones wrong?"
                ],
                "sql": [
                    "SELECT\n",
                    "  review_reason,\n",
                    "  MEASURE(dispositioned_count) AS acted_on,\n",
                    "  MEASURE(acceptance_pct)      AS acceptance_pct,\n",
                    "  MEASURE(automation_bias_pct) AS automation_bias_pct\n",
                    "FROM main.lakercm.agent_proposal_metrics\n",
                    "WHERE was_shown = TRUE\n",
                    "GROUP BY review_reason\n",
                    "ORDER BY acted_on DESC\n",
                ],
                "usage_guidance": [
                    "THE pattern for 'is the agent helping' questions. acceptance_pct is the WEAK number and self-confirming, so always report automation_bias_pct (accepted while wrong) beside it - that is the rubber-stamping risk. was_shown = TRUE excludes the withheld control arm. Drop the GROUP BY for the overall figure; automation_bias_pct is defined only over gradeable rows."
                ],
            },
            {
                "id": "cc17b0c1d2e3f4a5b6c7d8e9fa0b1c2d",
                "question": [
                    "Which review reasons does the agent resolve most reliably?"
                ],
                "sql": [
                    "SELECT\n",
                    "  review_reason,\n",
                    "  MEASURE(scoreable_count)      AS gradeable,\n",
                    "  MEASURE(proposal_correct_pct) AS proposal_correct_pct,\n",
                    "  MEASURE(outcome_correct_pct)  AS outcome_correct_pct\n",
                    "FROM main.lakercm.agent_proposal_metrics\n",
                    "WHERE was_shown = TRUE\n",
                    "GROUP BY review_reason\n",
                    "ORDER BY gradeable DESC\n",
                ],
                "usage_guidance": [
                    "Proposal CORRECTNESS (against ground truth), distinct from acceptance. proposal_correct_pct is the agent's own hit rate; outcome_correct_pct is what the document ended up coded as after any reviewer fix. Both are defined only over gradeable rows (scoreable_count > 0); missing_member_id has no gradeable proposals, so it will not appear. was_shown = TRUE keeps it to what reviewers saw."
                ],
            },
            {
                "id": "cc18c1d2e3f4a5b6c7d8e9fa0b1c2d3e",
                "question": [
                    "Why are documents sitting in the review queue, and how many are below the confidence threshold?"
                ],
                "sql": [
                    "SELECT * FROM main.lakercm.pending_queue_breakdown()\n",
                ],
                "usage_guidance": [
                    "Whole-queue breakdown, counts only: no document list and no filters. Pending here is the review queue (not failed, not auto-verified, not yet reviewed), so it can differ from pending_backlog_count, which follows the stored status. no_claim_row + with_claim_row = pending_documents; with_claim_row = confidence_null + below_threshold + at_or_above_threshold; invalid_codes overlaps those three; threshold_used is the configured cutoff. Report the counts in words, and say the numbers trail the live queue by minutes."
                ],
            },
        ],
        # ── 4. Join specs ────────────────────────────────────────────────────
        "join_specs": [
            {
                "id": "dd019a8b7c6d5e4f3a2b1c0de9f8a7b1",
                "left": {
                    "identifier": "main.lakercm.fact_review_secure",
                    "alias": "fr",
                },
                "right": {
                    "identifier": "main.lakercm.dim_document_secure",
                    "alias": "dd",
                },
                "sql": [
                    "`fr`.`document_id` = `dd`.`document_id`\n",
                    "--rt=FROM_RELATIONSHIP_TYPE_MANY_TO_ONE--",
                ],
                "comment": [
                    "Each verdict row belongs to exactly one document; a document can have up to two verdict rows (auto + human). Join to pull document attributes (uploader, size, notes, status) onto reviews."
                ],
            },
            {
                "id": "dd028b7c6d5e4f3a2b1c0de9f8a7b6c2",
                "left": {
                    "identifier": "main.lakercm.fact_document_processing_secure",
                    "alias": "fdp",
                },
                "right": {
                    "identifier": "main.lakercm.dim_document_secure",
                    "alias": "dd",
                },
                "sql": [
                    "`fdp`.`document_id` = `dd`.`document_id`\n",
                    "--rt=FROM_RELATIONSHIP_TYPE_ONE_TO_ONE--",
                ],
                "comment": [
                    "One lifecycle row per live document matches its dimension row one-to-one (dim_document_secure additionally holds soft-deleted documents that have no processing row). Join to add document_name and other attributes to lifecycle listings."
                ],
            },
        ],
        # ── 5. SQL snippets ──────────────────────────────────────────────────
        "sql_snippets": {
            "filters": [
                {
                    "id": "ee010f1e2d3c4b5a69788796a5b4c3d1",
                    "sql": ["fact_review_secure.is_automated = FALSE"],
                    "display_name": "Human reviews only",
                    "synonyms": ["human", "physician reviews", "manual reviews"],
                    "comment": "Restricts fact_review_secure to human verdicts.",
                    "instruction": "Apply for any accuracy, turnaround, corrections, override, or reviewer question unless the user explicitly asks about automated verdicts.",
                },
                {
                    "id": "ee021e2d3c4b5a697887 96a5b4c3d2e2".replace(" ", ""),
                    "sql": ["fact_review_secure.is_automated = TRUE"],
                    "display_name": "Automated verifications only",
                    "synonyms": ["auto-verified", "system-verified", "automated"],
                    "comment": "Restricts fact_review_secure to synthesized auto-verification rows (always verdict 'correct').",
                    "instruction": "Use only when the user explicitly asks about the automated channel.",
                },
                {
                    "id": "ee032d3c4b5a69788796a5b4c3d2e1f3",
                    "sql": ["dim_document_secure.is_deleted = FALSE"],
                    "display_name": "Live documents only",
                    "synonyms": [
                        "active documents",
                        "not deleted",
                        "current documents",
                    ],
                    "comment": "Excludes soft-deleted documents from dim_document_secure.",
                    "instruction": "Default for every dim_document_secure query; drop it only when the user asks about deleted/removed documents. The fact tables already exclude deleted documents.",
                },
                {
                    "id": "ee043c4b5a69788796a5b4c3d2e1f0a4",
                    "sql": [
                        "fact_document_processing_secure.current_status = 'pending'"
                    ],
                    "display_name": "Pending review backlog",
                    "synonyms": [
                        "backlog",
                        "queue",
                        "awaiting review",
                        "waiting for review",
                    ],
                    "comment": "Documents extracted but not yet human-reviewed — the review backlog.",
                    "instruction": "Use for backlog/queue questions; age = now - processing_timestamp.",
                },
                {
                    "id": "ee054b5a69788796a5b4c3d2e1f0a9b5",
                    "sql": [
                        "fact_review_secure.is_automated = FALSE AND fact_review_secure.verdict IN ('partially_correct', 'incorrect')"
                    ],
                    "display_name": "Problem reviews",
                    "synonyms": [
                        "bad reviews",
                        "imperfect reviews",
                        "errors",
                        "failed extractions",
                    ],
                    "comment": "Human reviews where extraction was not fully correct.",
                    "instruction": "Use for 'what went wrong' listings; include reasoning and fields_corrected_count in output.",
                },
                {
                    "id": "ee065a69788796a5b4c3d2e1f0a9b8c6",
                    "sql": [
                        "fact_review_secure.reviewed_at >= date_sub(current_date(), 30)"
                    ],
                    "display_name": "Reviews in the last 30 days",
                    "synonyms": ["recent", "last month", "past 30 days"],
                    "comment": "Rolling 30-day window on verdict time (UTC).",
                    "instruction": "Only apply when the user asks for a recent window; the default period is all time. Activity is bursty, so recent windows can legitimately be empty — say so rather than widening silently.",
                },
            ],
            "expressions": [
                {
                    "id": "ff0169788796a5b4c3d2e1f0a9b8c7d1",
                    "alias": "document_type_display",
                    "sql": "COALESCE(fact_review_secure.document_type, 'untyped')",
                    "display_name": "Document type (untyped-safe)",
                    "synonyms": ["doc type", "category"],
                    "comment": "Displays NULL document_type as 'untyped'. Apply the same COALESCE pattern on dim_document_secure and fact_document_processing_secure.",
                },
                {
                    "id": "ff027887 96a5b4c3d2e1f0a9b8c7d6e2".replace(" ", ""),
                    "alias": "reviewer_display",
                    "sql": "CASE WHEN fact_review_secure.reviewer_email = '<automated>' THEN 'Automated' WHEN fact_review_secure.reviewer_email RLIKE '^[0-9]+$' THEN CONCAT('Legacy reviewer #', fact_review_secure.reviewer_email) ELSE fact_review_secure.reviewer_email END",
                    "display_name": "Reviewer (display name)",
                    "synonyms": ["reviewer name", "physician"],
                    "comment": "Cleans raw reviewer_email: '<automated>' becomes 'Automated'; legacy numeric SCIM ids become 'Legacy reviewer #<id>'.",
                },
                {
                    "id": "ff0387 96a5b4c3d2e1f0a9b8c7d6e5f3".replace(" ", ""),
                    "alias": "turnaround_minutes",
                    "sql": "ROUND(fact_review_secure.turnaround_seconds / 60.0, 1)",
                    "display_name": "Review turnaround (minutes)",
                    "synonyms": ["turnaround minutes", "review time in minutes"],
                    "comment": "Human review turnaround expressed in minutes (1 decimal); NULL on automated rows.",
                },
            ],
            "measures": [
                {
                    "id": "ab0196a5b4c3d2e1f0a9b8c7d6e5f4a1",
                    "alias": "human_accuracy_pct",
                    "sql": "ROUND(100.0 * COUNT_IF(fact_review_secure.verdict = 'correct' AND NOT fact_review_secure.is_automated) / NULLIF(COUNT_IF(NOT fact_review_secure.is_automated), 0), 1)",
                    "display_name": "Human review accuracy %",
                    "synonyms": [
                        "accuracy",
                        "extraction accuracy",
                        "review accuracy",
                        "physician accuracy",
                    ],
                    "comment": "Percent of human reviews with verdict 'correct'. Mirrors review_metrics.human_accuracy_pct.",
                    "instruction": "The default 'accuracy' metric when querying fact_review_secure directly; prefer MEASURE(human_accuracy_pct) on review_metrics when possible.",
                },
                {
                    "id": "ab02a5b4c3d2e1f0a9b8c7d6e5f4a3b2",
                    "alias": "auto_verification_rate_pct",
                    "sql": "ROUND(100.0 * COUNT_IF(fact_document_processing_secure.current_status = 'auto_verified') / NULLIF(COUNT_IF(fact_document_processing_secure.current_status IN ('auto_verified', 'pending', 'failed')), 0), 1)",
                    "display_name": "Auto-verification rate %",
                    "synonyms": [
                        "automation rate",
                        "straight-through rate",
                        "auto-verify rate",
                    ],
                    "comment": "Auto-verified share of extracted documents (terminal statuses only; 'processing' excluded). Mirrors document_ops_metrics.auto_verification_rate_pct.",
                    "instruction": "Use this exact denominator for any automation-rate question on the raw table.",
                },
                {
                    "id": "ab03b4c3d2e1f0a9b8c7d6e5f4a3b2c3",
                    "alias": "documents_reviewed",
                    "sql": "COUNT(DISTINCT CASE WHEN NOT fact_review_secure.is_automated THEN fact_review_secure.document_id END)",
                    "display_name": "Documents reviewed (human)",
                    "synonyms": [
                        "documents reviewed",
                        "reviewed documents",
                        "docs with human review",
                    ],
                    "comment": "Distinct documents with a human review. Never COUNT(*) on fact_review_secure for document counts — auto+human documents have two rows.",
                    "instruction": "Use for any 'how many documents were reviewed' question.",
                },
                {
                    "id": "ab04c3d2e1f0a9b8c7d6e5f4a3b2c1d4",
                    "alias": "median_turnaround_minutes",
                    "sql": "ROUND(MEDIAN(fact_review_secure.turnaround_seconds) / 60.0, 1)",
                    "display_name": "Median review turnaround (minutes)",
                    "synonyms": ["typical turnaround", "median review time"],
                    "comment": "Median extraction-to-first-review latency in minutes; human rows only (turnaround_seconds is NULL on automated rows).",
                    "instruction": "Prefer the median over the average for turnaround headlines; report in minutes.",
                },
                {
                    "id": "ab05d2e1f0a9b8c7d6e5f4a3b2c1d0e5",
                    "alias": "correction_rate_pct",
                    "sql": "ROUND(100.0 * COUNT_IF(COALESCE(fact_review_secure.fields_corrected_count, 0) > 0) / NULLIF(COUNT_IF(NOT fact_review_secure.is_automated), 0), 1)",
                    "display_name": "Correction rate %",
                    "synonyms": [
                        "corrections rate",
                        "share of reviews with corrections",
                    ],
                    "comment": "Percent of human reviews that submitted at least one field correction. Mirrors review_metrics.correction_rate_pct.",
                    "instruction": "fields_corrected_count is NULL when no corrections were submitted — keep the COALESCE.",
                },
                {
                    "id": "ab06e1f0a9b8c7d6e5f4a3b2c1d0e9f6",
                    "alias": "override_rate_pct",
                    "sql": "ROUND(100.0 * COUNT_IF(fact_review_secure.was_overridden AND NOT fact_review_secure.is_automated) / NULLIF(COUNT_IF(NOT fact_review_secure.is_automated), 0), 1)",
                    "display_name": "Verdict override rate %",
                    "synonyms": ["override rate", "changed verdicts"],
                    "comment": "Percent of human reviews whose verdict was later changed. Observable only since 2026-06-10 (CDC epoch).",
                    "instruction": "Always caveat that overrides accrue only since 2026-06-10.",
                },
            ],
        },
    },
    # ── 8. Benchmarks ────────────────────────────────────────────────────────
    "benchmarks": {
        "questions": [
            {  # business-rule test: bare "accuracy" must resolve to HUMAN accuracy (80.8)
                "id": "bc01f0a9b8c7d6e5f4a3b2c1d0e9f8a1",
                "question": ["What's our accuracy?"],
                "answer": [
                    {
                        "format": "SQL",
                        "content": [
                            "SELECT MEASURE(human_accuracy_pct) AS human_accuracy_pct\n",
                            "FROM main.lakercm.review_metrics\n",
                        ],
                    }
                ],
            },
            {  # paraphrase of bc01 (80.8)
                "id": "bc02a9b8c7d6e5f4a3b2c1d0e9f8a7b2",
                "question": [
                    "How accurate is our document extraction according to physician reviews?"
                ],
                "answer": [
                    {
                        "format": "SQL",
                        "content": [
                            "SELECT MEASURE(human_accuracy_pct) AS human_accuracy_pct\n",
                            "FROM main.lakercm.review_metrics\n",
                        ],
                    }
                ],
            },
            {  # business-rule test: COUNT DISTINCT documents, human channel (52)
                "id": "bc03b8c7d6e5f4a3b2c1d0e9f8a7b6c3",
                "question": ["How many documents have been reviewed?"],
                "answer": [
                    {
                        "format": "SQL",
                        "content": [
                            "SELECT MEASURE(documents_reviewed) AS documents_reviewed\n",
                            "FROM main.lakercm.review_metrics\n",
                            "WHERE is_automated = FALSE\n",
                        ],
                    }
                ],
            },
            {  # live-document scope (955)
                "id": "bc04c7d6e5f4a3b2c1d0e9f8a7b6c5d4",
                "question": ["How many active documents do we have in the system?"],
                "answer": [
                    {
                        "format": "SQL",
                        "content": [
                            "SELECT COUNT(*) AS live_documents\n",
                            "FROM main.lakercm.dim_document_secure\n",
                            "WHERE is_deleted = FALSE\n",
                        ],
                    }
                ],
            },
            {  # auto-verification rate (94.4)
                "id": "bc05d6e5f4a3b2c1d0e9f8a7b6c5d4e5",
                "question": ["What percentage of documents are auto-verified?"],
                "answer": [
                    {
                        "format": "SQL",
                        "content": [
                            "SELECT MEASURE(auto_verification_rate_pct) AS auto_verification_rate_pct\n",
                            "FROM main.lakercm.document_ops_metrics\n",
                        ],
                    }
                ],
            },
            {  # paraphrase of bc05 (94.4)
                "id": "bc06e5f4a3b2c1d0e9f8a7b6c5d4e3f6",
                "question": [
                    "What share of documents go straight through without needing a human review?"
                ],
                "answer": [
                    {
                        "format": "SQL",
                        "content": [
                            "SELECT MEASURE(auto_verification_rate_pct) AS auto_verification_rate_pct\n",
                            "FROM main.lakercm.document_ops_metrics\n",
                        ],
                    }
                ],
            },
            {  # backlog count (53)
                "id": "bc07f4a3b2c1d0e9f8a7b6c5d4e3f2a7",
                "question": [
                    "How many documents are waiting for human review right now?"
                ],
                # Ground truth matches the literal question (count only) — the
                # first eval run flagged RESULT_MISSING_COLUMNS when this also
                # expected oldest_pending_age_hours the question never asked for.
                "answer": [
                    {
                        "format": "SQL",
                        "content": [
                            "SELECT MEASURE(pending_backlog_count) AS pending_backlog\n",
                            "FROM main.lakercm.document_ops_metrics\n",
                        ],
                    }
                ],
            },
            {  # worst document type (untyped, 50.0)
                "id": "bc08a3b2c1d0e9f8a7b6c5d4e3f2a1b8",
                "question": ["Which document type has the lowest review accuracy?"],
                "answer": [
                    {
                        "format": "SQL",
                        "content": [
                            "SELECT\n",
                            "  COALESCE(document_type, 'untyped') AS document_type,\n",
                            "  MEASURE(human_accuracy_pct)        AS human_accuracy_pct,\n",
                            "  MEASURE(human_review_count)        AS human_reviews\n",
                            "FROM main.lakercm.review_metrics\n",
                            "WHERE is_automated = FALSE\n",
                            "GROUP BY document_type\n",
                            "ORDER BY human_accuracy_pct ASC\n",
                            "LIMIT 1\n",
                        ],
                    }
                ],
            },
            {  # median turnaround (23.1 minutes)
                "id": "bc09b2c1d0e9f8a7b6c5d4e3f2a1b0c9",
                "question": ["What is the median turnaround time for a human review?"],
                "answer": [
                    {
                        "format": "SQL",
                        "content": [
                            "SELECT ROUND(MEASURE(median_turnaround_seconds) / 60.0, 1) AS median_turnaround_minutes\n",
                            "FROM main.lakercm.review_metrics\n",
                        ],
                    }
                ],
            },
            {  # median pipeline latency (3.3 minutes)
                "id": "bc10c1d0e9f8a7b6c5d4e3f2a1b0c9d0",
                "question": ["How long does the extraction pipeline typically take?"],
                "answer": [
                    {
                        "format": "SQL",
                        "content": [
                            "SELECT ROUND(MEASURE(pipeline_median_seconds) / 60.0, 1) AS median_pipeline_minutes\n",
                            "FROM main.lakercm.document_ops_metrics\n",
                        ],
                    }
                ],
            },
            {  # windowed accuracy (cc10 pattern) (April 2026: 37 reviews, 34 correct -> 91.9)
                "id": "bc11d0e9f8a7b6c5d4e3f2a1b0c9d8e1",
                "question": ["What was our review accuracy in April 2026?"],
                "answer": [
                    {
                        "format": "SQL",
                        "content": [
                            "SELECT MEASURE(human_accuracy_pct) AS human_accuracy_pct\n",
                            "FROM main.lakercm.review_metrics\n",
                            "WHERE is_automated = FALSE\n",
                            "  AND review_date BETWEEN DATE '2026-04-01' AND DATE '2026-04-30'\n",
                        ],
                    }
                ],
            },
            {  # per-type breakdown (cc02 pattern) (worst row first: untyped, 14 reviews, 50.0)
                "id": "bc12e9f8a7b6c5d4e3f2a1b0c9d8e7f2",
                "question": [
                    "Show human review accuracy by document type with review counts, worst first"
                ],
                "answer": [
                    {
                        "format": "SQL",
                        "content": [
                            "SELECT\n",
                            "  COALESCE(document_type, 'untyped') AS document_type,\n",
                            "  MEASURE(human_review_count)        AS human_reviews,\n",
                            "  MEASURE(human_accuracy_pct)        AS human_accuracy_pct\n",
                            "FROM main.lakercm.review_metrics\n",
                            "WHERE is_automated = FALSE\n",
                            "GROUP BY document_type\n",
                            "ORDER BY human_accuracy_pct ASC\n",
                        ],
                    }
                ],
            },
            {  # reviewer filter (cc07 pattern). The address is a placeholder: the
                #   benchmark checks the filter shape, not one reviewer's numbers.
                "id": "bc13f8a7b6c5d4e3f2a1b0c9d8e7f6a3",
                "question": [
                    "How many reviews has reviewer@example.com completed, and what share did they mark correct?"
                ],
                "answer": [
                    {
                        "format": "SQL",
                        "content": [
                            "SELECT\n",
                            "  MEASURE(human_review_count) AS reviews,\n",
                            "  MEASURE(human_accuracy_pct) AS pct_marked_correct\n",
                            "FROM main.lakercm.review_metrics\n",
                            "WHERE is_automated = FALSE\n",
                            "  AND reviewer_email = 'reviewer@example.com'\n",
                        ],
                    }
                ],
            },
            {  # aged backlog (cc11 pattern). COUNT form on purpose — per-row age_hours
                #   uses current_timestamp() and drifts between the ground-truth and Genie
                #   executions inside one eval run (bc07 lesson). Hours phrasing on purpose —
                #   'two days' is threshold-ambiguous (Genie once chose DAY > 2 = 72h).
                "id": "bc14a7b6c5d4e3f2a1b0c9d8e7f6a5b4",
                "question": [
                    "How many documents have been waiting for human review for more than 48 hours?"
                ],
                "answer": [
                    {
                        "format": "SQL",
                        "content": [
                            "SELECT COUNT(*) AS docs_waiting\n",
                            "FROM main.lakercm.fact_document_processing_secure\n",
                            "WHERE current_status = 'pending'\n",
                            "  AND timestampdiff(MINUTE, processing_timestamp, current_timestamp()) / 60.0 > 48\n",
                        ],
                    }
                ],
            },
            {  # parameterized-example-shaped (cc06 pattern, explicit April window; sum(human)=37)
                "id": "bc15b6c5d4e3f2a1b0c9d8e7f6a5b4c5",
                "question": [
                    "Show daily review volume for April 2026, human vs automated"
                ],
                "answer": [
                    {
                        "format": "SQL",
                        "content": [
                            "SELECT\n",
                            "  review_date,\n",
                            "  MEASURE(human_review_count) AS human_reviews,\n",
                            "  MEASURE(auto_review_count)  AS auto_verifications,\n",
                            "  MEASURE(review_count)       AS total_verdicts\n",
                            "FROM main.lakercm.review_metrics\n",
                            "WHERE review_date BETWEEN DATE '2026-04-01' AND DATE '2026-04-30'\n",
                            "GROUP BY review_date\n",
                            "ORDER BY review_date\n",
                        ],
                    }
                ],
            },
            {
                "id": "bc16a1b2c3d4e5f6a7b8c9d0e1f2a3b4",
                "question": ["What is the agent proposal acceptance rate?"],
                "answer": [
                    {
                        "format": "SQL",
                        "content": [
                            "SELECT MEASURE(acceptance_pct) AS acceptance_pct\n",
                            "FROM main.lakercm.agent_proposal_metrics\n",
                            "WHERE was_shown = TRUE\n",
                        ],
                    }
                ],
            },
            {
                "id": "bc17b2c3d4e5f6a7b8c9d0e1f2a3b4c5",
                "question": ["How often do reviewers accept a wrong agent suggestion?"],
                "answer": [
                    {
                        "format": "SQL",
                        "content": [
                            "SELECT MEASURE(automation_bias_pct) AS automation_bias_pct\n",
                            "FROM main.lakercm.agent_proposal_metrics\n",
                            "WHERE was_shown = TRUE\n",
                        ],
                    }
                ],
            },
            {
                "id": "bc18c3d4e5f6a7b8c9d0e1f2a3b4c5d6",
                "question": [
                    "How many agent proposals are still waiting for a reviewer?"
                ],
                "answer": [
                    {
                        "format": "SQL",
                        "content": [
                            "SELECT MEASURE(proposal_count) AS pending_proposals\n",
                            "FROM main.lakercm.agent_proposal_metrics\n",
                            "WHERE disposition = 'pending' AND was_shown = TRUE\n",
                        ],
                    }
                ],
            },
        ],
    },
}

SPACE_TITLE: str = SPACE_CONTENT["title"]
SPACE_DESCRIPTION: str = SPACE_CONTENT["description"]


def _rewrite(obj, old: str, new: str):
    if isinstance(obj, str):
        return obj.replace(old, new)
    if isinstance(obj, list):
        return [_rewrite(v, old, new) for v in obj]
    if isinstance(obj, dict):
        return {k: _rewrite(v, old, new) for k, v in obj.items()}
    return obj


# Fields the serialized-space v2 API requires as ARRAYS of lines (a bare
# string is rejected: 'Expected an array for comment but found "..."').
# display_name / alias / synonym items stay scalar strings per the schema.
_ARRAY_TEXT_KEYS = {
    "comment",
    "content",
    "description",
    "instruction",
    "question",
    "sql",
    "usage_guidance",
}


# column_configs flag names changed between export versions; the API rejects
# the v1 names on a version-2 space. Map: get_example_values -> format
# assistance (example values feed literal formatting), build_value_dictionary
# -> entity matching (the value dictionary powers it).
_V1_TO_V2_COLUMN_FLAGS = {
    "get_example_values": "enable_format_assistance",
    "build_value_dictionary": "enable_entity_matching",
}


def _normalize(obj):
    if isinstance(obj, dict):
        return {
            _V1_TO_V2_COLUMN_FLAGS.get(k, k): (
                [v] if k in _ARRAY_TEXT_KEYS and isinstance(v, str) else _normalize(v)
            )
            for k, v in obj.items()
        }
    if isinstance(obj, list):
        return [_normalize(v) for v in obj]
    return obj


def build_serialized_space(catalog: str, schema: str) -> dict:
    """Assemble the full serialized_space dict (version 2) for catalog.schema."""
    fqn = f"{catalog}.{schema}"
    space = _normalize(
        {
            "version": 2,
            "config": SPACE_CONTENT["config"],
            "data_sources": SPACE_CONTENT["data_sources"],
            "instructions": SPACE_CONTENT["instructions"],
            "benchmarks": SPACE_CONTENT["benchmarks"],
        }
    )
    if fqn != _AUTHORED_FQN_PREFIX:
        space = _rewrite(space, _AUTHORED_FQN_PREFIX, fqn)

    # Fold the ontology (Domains & Pages) into the single text_instructions
    # block. Appending here (post-normalize, on the per-call copy) keeps the
    # serialized space valid v2 — still ONE text_instructions entry, no new
    # id-bearing entries — and never mutates SPACE_CONTENT. The lines use short
    # table names, so they are unaffected by the FQN rewrite above.
    text_blocks = space.get("instructions", {}).get("text_instructions") or []
    if text_blocks:
        text_blocks[0].setdefault("content", []).extend(
            render_ontology_instruction_lines()
        )
    return space


# Known-answer smoke questions for post-deploy verification. expected_value is
# compared within tolerance_pct against numbers found in Genie's answer
# (text + query result cells); sql_must_reference asserts source routing.
SMOKE_CHECKS: list[dict] = [
    {
        "question": "What is our human review accuracy?",
        "expected_value": 80.8,
        "tolerance_pct": 10.0,
        "sql_must_reference": "review_metrics",
    },
    {
        "question": "How many documents are waiting for human review?",
        "expected_value": 53,
        "tolerance_pct": 15.0,
        "sql_must_reference": "document_ops_metrics",
    },
    {
        "question": "What share of documents are auto-verified without human review?",
        "expected_value": 94.4,
        "tolerance_pct": 5.0,
        "sql_must_reference": "document_ops_metrics",
    },
    {
        # Closed historical window — drifts only if an April verdict is overridden.
        "question": "What was our human review accuracy in April 2026?",
        "expected_value": 91.9,
        "tolerance_pct": 5.0,
        "sql_must_reference": "review_metrics",
    },
    {
        # Forces the parameterized trusted function (no metric-view measure can
        # apply an age threshold). Generous tolerance: the demo moves the backlog.
        "question": "How many documents have been waiting for human review for more than 48 hours?",
        "expected_value": 53,
        "tolerance_pct": 25.0,
        "sql_must_reference": "fact_document_processing_secure",
    },
    {
        "question": "Which document type has the lowest review accuracy?",
        "expected_value": 50.0,
        "tolerance_pct": 5.0,
        "sql_must_reference": "review_metrics",
    },
]
