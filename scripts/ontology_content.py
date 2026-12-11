"""Domains & Pages for the LakeRCM Genie semantic layer.

"Domains" group the semantic-layer tables/metrics into business areas; "Pages"
are curated ontology snippets (definitions, taxonomies, business rules) attached
to a domain. Together they document the vocabulary a Genie question maps onto.

Two consumers, one source of truth (`DOMAINS`):

  1. `render_ontology_instruction_lines()` folds the domains + pages into the
     Genie space's SINGLE `text_instructions` block (see
     genie_space_content.build_serialized_space). This keeps the deployed space
     a valid serialized-space v2 — no new top-level keys, no new id-bearing
     entries — while giving Genie the ontology as grounding text.

  2. `build_ontology_sidecar()` emits a machine-readable catalog written to
     bundles/genie/lakercm.ontology.json (a SIDECAR, never merged into
     lakercm.geniespace.json), for docs/tooling.

Deploy-safety: nothing here adds unknown keys or non-hex ids to the geniespace
JSON the Genie API reads. Referential integrity (every domain table exists in
the space) is checked at render time by `validate_ontology`, which the caller
feeds the space's real table names.
"""

from __future__ import annotations

import hashlib
from typing import Any


def _oid(kind: str, key: str) -> str:
    """Stable 32-hex id for a domain/page.

    sha256 truncated to 32 lowercase hex chars: FIPS-safe (md5 is disabled on
    FIPS hosts, and the bundle render pre-step may run on one), consistent with
    the space's 32-hex id convention, and deterministic so re-renders are
    byte-stable. These live only in the sidecar (not the geniespace JSON), so
    regenerating on a key rename is harmless — no eval-run history correlates.
    """
    return hashlib.sha256(f"{kind}:{key}".encode()).hexdigest()[:32]


# -----------------------------------------------------------------------------
# The domains. `tables` reference semantic-layer tables by SHORT name (the last
# segment of the data_sources identifier); render/validate resolves them against
# the live space. Page `content` lines are the ontology snippets themselves.
# -----------------------------------------------------------------------------
DOMAINS: list[dict[str, Any]] = [
    {
        "key": "review_quality",
        "name": "Review Quality",
        "description": (
            "Human and automated extraction-review outcomes: verdict mix, "
            "accuracy, turnaround, and overrides."
        ),
        "tables": ["review_metrics", "fact_review_secure"],
        "measures": ["human_accuracy_pct", "override_rate_pct", "turnaround_seconds"],
        "pages": [
            {
                "key": "verdict_semantics",
                "title": "Verdict semantics",
                "content": [
                    "Verdicts are one of: correct, partially_correct, incorrect.",
                    "Automated verdicts are 'correct' by construction (auto "
                    "accuracy = 100% and is not a meaningful quality signal).",
                    "Accuracy figures default to HUMAN accuracy unless the user "
                    "asks for blended or automated.",
                ],
            },
            {
                "key": "review_vs_document_counts",
                "title": "Reviews vs documents",
                "content": [
                    "fact_review_secure may hold two rows per document (auto + human).",
                    "Document counts use COUNT(DISTINCT document_id); review_count "
                    "counts verdict rows, not documents.",
                    "A 'reviewed' document has a human review (is_automated = FALSE).",
                ],
            },
            {
                "key": "override_metrics",
                "title": "Override metrics caveat",
                "content": [
                    "Override metrics (was_overridden, verdict_changes_count, "
                    "override_rate_pct) are observable only since 2026-06-10; "
                    "earlier overrides are not counted — always add this caveat.",
                ],
            },
        ],
    },
    {
        "key": "document_operations",
        "name": "Document Operations",
        "description": (
            "Pipeline health and throughput: auto-verification, failures, "
            "latency, and the pending-review backlog."
        ),
        "tables": ["document_ops_metrics", "fact_document_processing_secure"],
        "measures": [
            "auto_verification_rate_pct",
            "pending_backlog_count",
            "pipeline_median_seconds",
        ],
        "pages": [
            {
                "key": "status_lifecycle",
                "title": "Processing status lifecycle",
                "content": [
                    "Statuses: processing -> pending -> (auto_verified | failed).",
                    "'pending' = extracted, awaiting human review. 'auto_verified' "
                    "= extraction confidence met threshold, no human review.",
                    "'reviewed' is derived (a human verdict exists), not a stored "
                    "status.",
                ],
            },
            {
                "key": "backlog_and_age",
                "title": "Backlog & age",
                "content": [
                    "Backlog = documents with status 'pending'.",
                    "Age is measured from processing_timestamp; thresholds are in "
                    "HOURS (two days = 48 hours).",
                ],
            },
            {
                "key": "rate_denominators",
                "title": "Rate denominators",
                "content": [
                    "Auto-verification and failure rate denominators include "
                    "terminal statuses only (auto_verified, pending, failed); "
                    "'processing' is excluded.",
                ],
            },
        ],
    },
    {
        "key": "extraction_coding",
        "name": "Extraction & Coding",
        "description": (
            "Document attributes and the extracted-identifier vocabulary that "
            "feeds review."
        ),
        "tables": ["dim_document_secure"],
        "measures": [],
        "pages": [
            {
                "key": "document_type_taxonomy",
                "title": "Document type taxonomy",
                "content": [
                    "document_type is case-sensitive, mixed case: 'referral', "
                    "'Medical Record', 'Insurance Document', 'Other'.",
                    "NULL document_type = untyped: display COALESCE(document_type, "
                    "'untyped') and keep it as its own group.",
                ],
            },
            {
                "key": "identifier_vocabulary",
                "title": "Extraction identifier vocabulary",
                "content": [
                    "Extracted identifiers are ai_extract name/value pairs with "
                    "snake_case names (e.g. patient_name, diagnosis_code, "
                    "auth_status).",
                    "There is no fixed ICD/CPT ontology in the schema — medical "
                    "entities are free-text extracted values, not codes from a "
                    "controlled list.",
                ],
            },
            {
                "key": "deleted_documents",
                "title": "Deleted documents",
                "content": [
                    "dim_document_secure includes soft-deleted rows flagged is_deleted; "
                    "the fact tables already exclude deleted documents.",
                    "Default scope is live documents only (filter is_deleted = "
                    "FALSE on dim_document_secure).",
                ],
            },
        ],
    },
]


def render_ontology_instruction_lines(domains: list[dict] = DOMAINS) -> list[str]:
    """Render domains + pages as `[ONTOLOGY]` instruction lines (each ends \\n).

    Compact but complete: one bullet per domain (name + tables + description),
    then one indented bullet per page (title: snippet). Short table names match
    the rest of the instruction block.
    """
    lines: list[str] = ["[ONTOLOGY]\n"]
    lines.append(
        "- Domains group the semantic layer into business areas; each lists its "
        "tables and the ontology snippets (Pages) that define its vocabulary.\n"
    )
    for d in domains:
        tbls = ", ".join(d["tables"])
        lines.append(f"- Domain '{d['name']}' (tables {tbls}): {d['description']}\n")
        for p in d["pages"]:
            snippet = " ".join(p["content"])
            lines.append(f"  - {p['title']}: {snippet}\n")
    return lines


def build_ontology_sidecar(
    catalog: str, schema: str, domains: list[dict] = DOMAINS
) -> dict:
    """Machine-readable ontology catalog (written to the sidecar JSON).

    Tables are FQN-qualified for the target catalog.schema. Deterministic:
    stable ids + fixed ordering keep re-renders byte-stable.
    """
    out_domains = []
    for d in domains:
        out_domains.append(
            {
                "id": _oid("domain", d["key"]),
                "key": d["key"],
                "name": d["name"],
                "description": d["description"],
                "tables": [f"{catalog}.{schema}.{t}" for t in d["tables"]],
                "measures": list(d.get("measures", [])),
                "pages": [
                    {
                        "id": _oid("page", f"{d['key']}.{p['key']}"),
                        "key": p["key"],
                        "title": p["title"],
                        "content": list(p["content"]),
                    }
                    for p in d["pages"]
                ],
            }
        )
    return {
        "version": 1,
        "catalog": catalog,
        "schema": schema,
        "domains": out_domains,
    }


def validate_ontology(
    table_short_names: set[str], domains: list[dict] = DOMAINS
) -> list[str]:
    """Return a list of error strings (empty = valid).

    Checks: non-empty domains/pages; unique domain keys, page keys (per domain),
    and computed ids (across all domains + pages); every referenced table exists
    in the space; page content non-empty.
    """
    errors: list[str] = []
    if not domains:
        errors.append("no domains defined")

    seen_domain_keys: set[str] = set()
    seen_ids: set[str] = set()

    def _check_id(kind: str, key: str) -> None:
        oid = _oid(kind, key)
        if oid in seen_ids:
            errors.append(f"duplicate id for {kind} {key!r}")
        seen_ids.add(oid)

    for d in domains:
        dkey = d.get("key", "")
        if not dkey:
            errors.append("domain missing key")
            continue
        if dkey in seen_domain_keys:
            errors.append(f"duplicate domain key: {dkey}")
        seen_domain_keys.add(dkey)
        _check_id("domain", dkey)

        if not d.get("tables"):
            errors.append(f"domain {dkey}: no tables")
        for t in d.get("tables", []):
            if t not in table_short_names:
                errors.append(
                    f"domain {dkey}: table {t!r} not in the space's tables "
                    f"({sorted(table_short_names)})"
                )

        if not d.get("pages"):
            errors.append(f"domain {dkey}: no pages")
        seen_page_keys: set[str] = set()
        for p in d.get("pages", []):
            pkey = p.get("key", "")
            if not pkey:
                errors.append(f"domain {dkey}: page missing key")
                continue
            if pkey in seen_page_keys:
                errors.append(f"domain {dkey}: duplicate page key {pkey}")
            seen_page_keys.add(pkey)
            _check_id("page", f"{dkey}.{pkey}")
            if not p.get("title"):
                errors.append(f"domain {dkey}/{pkey}: missing title")
            if not p.get("content"):
                errors.append(f"domain {dkey}/{pkey}: empty content")

    return errors
