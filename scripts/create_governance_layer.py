#!/usr/bin/env python3
"""Create the LakeRCM PHI governance layer: mask UDFs + a dynamic secure view.

WHY THIS EXISTS:
    The demo had no fine-grained access control — every reader of the gold
    tables saw every column, including the patient identifiers plucked into
    gold_claim_codes. This adds the Unity Catalog governance story healthcare
    buyers ask about first: the SAME data read by two personas, with PHI
    columns pseudonymized for the unprivileged one by UC mask functions rather
    than by application code. It becomes an enforcement BOUNDARY only once the
    schema-wide SELECT grant is narrowed — see "NOT YET AN ENFORCEMENT
    BOUNDARY" below.

WHY A DYNAMIC VIEW (and not ALTER TABLE ... SET MASK):
    Row filters and column masks attach to a BASE TABLE. gold_claim_codes is a
    DLT-managed materialized view — the pipeline owns its lifecycle, and a
    CREATE OR REFRESH / full refresh would drop an out-of-band mask. So the
    live persona surface is a dynamic view (the documented alternative when you
    cannot attach policies to the base table), which composes the SAME reusable
    mask UDFs. Those UDFs are real UC governance functions: to demonstrate
    base-table enforcement on any NON-DLT table, attach them directly:

        ALTER TABLE <cat>.<sch>.<table> ALTER COLUMN patient_mrn
          SET MASK <cat>.<sch>.mask_patient_id;
        ALTER TABLE <cat>.<sch>.<table>
          SET ROW FILTER <cat>.<sch>.row_filter_own_documents ON (user_email);

WHAT IT CREATES (all CREATE OR REPLACE — safe to re-run):
    mask_patient_id           PSEUDONYMIZES an MRN/member id for unprivileged
                              readers: a stable SHA-256 prefix, so analysts can
                              still COUNT DISTINCT and join on the pseudonym
                              while the raw identifier is withheld.

                              THIS IS PSEUDONYMIZATION, NOT HIPAA DE-IDENTIFICATION.
                              Say so in a customer conversation. Safe Harbor
                              (45 CFR 164.514(b)(2)) requires that any assigned
                              code NOT be derived from information about the
                              individual and not be capable of being translated
                              back — a hash OF the MRN is derived from it and is
                              brute-forceable over a small MRN space. Stable
                              joinability and de-identification are in direct
                              tension: this UDF deliberately chooses
                              joinability, which makes it a risk-reduction
                              control for INTERNAL analytics (and a defensible
                              deterministic backstop alongside content
                              redaction), not a release/sharing posture.
    mask_free_text            Redacts a free-text column that may embed names.
    mask_internal_email       Redacts staff email (domain kept for grouping).
    row_filter_own_documents  Row filter UDF: privileged group sees all rows,
                              everyone else only their own uploads. CREATED BUT
                              DEPLOYED UNATTACHED — see the safety note below.
    gold_claim_codes_secure   Dynamic view over gold_claim_codes with the masks
                              applied. Grant analysts THIS, not the base table.
    dim_document_secure       The same over the analytics tables the Genie
    fact_review_secure        space reads: dim_document, fact_review and
    fact_document_processing_ fact_document_processing. Each is created only
      secure                  once its source exists; see --if-missing.

READER GRANTS — WHAT IS AND ISN'T ENFORCED:
    A dynamic view only protects readers who go THROUGH it. The
    foundation bundle (bundles/foundation/resources/infrastructure.yml) gives
    `account users` USE_SCHEMA only, with no schema-wide SELECT, READ_VOLUME or
    WRITE_VOLUME. Account users get SELECT per object instead: the *_secure
    views here, and the metric views create_semantic_layer.py grants
    (READER_METRIC_VIEWS), but NOT gold_claim_codes, dim_document, the facts
    or the other base tables. The apps and jobs read with their own explicit
    grants. A view or SQL function reads its sources with its OWNER's
    privileges, so what a reader can see is exactly what the object returns.
    Before calling it enforced PHI protection to a customer, check what it
    still rests on: the catalog-level grants (workspace-managed, not in this
    repo), the TVFs that account users may EXECUTE (their output is what they
    return), and `account users` itself, which becomes a managed reader group.

SAFETY — MASKS FAIL CLOSED, ROW FILTERS FAIL EMPTY:
    is_account_group_member('<group>') returns FALSE when the group does not
    exist. For a column mask that is safe (you see a pseudonym). For a row
    filter it is destructive — an unattached-by-default policy avoids a fresh
    deploy silently returning ZERO rows and looking broken. Attach the row
    filter only after the group exists (command above).

DEMO SETUP (one-time, in the Databricks UI):
    Create the account group named by --phi-group (default
    lakercm-phi-readers) and add yourself to see the UNMASKED side. With no
    group, every reader sees the masked/pseudonymized view — which is itself a
    legitimate demo of the default-deny posture.

THE EHR READER VIEWS:
    After the mask UDFs, and once every gold_ehr_* table exists, this also
    creates a gold_ehr_*_secure view per gold table and ehr_claim_identity_secure,
    each followed by its GRANT SELECT. Their SQL lives in scripts/ehr_governance_sql.py,
    outside the leak scorer's DDL scan, and is run from here.

Usage:
    source ~/.lakercm/<target>.env
    python3 scripts/create_governance_layer.py [--phi-group NAME] [--if-missing]
"""

from __future__ import annotations

import argparse
import os
import sys

# databricks-sdk is imported lazily (in main(), and inside the shared
# _warehouse_sql helpers) so the pure DDL builders below stay importable —
# and unit-testable — without it.
import ehr_governance_sql as ehr
from _warehouse_sql import execute, find_warehouse_id, table_columns

DEFAULT_PHI_GROUP = "lakercm-phi-readers"

# =============================================================================
# Governance UDFs
# =============================================================================
# Each is a one-expression SQL UDF gated on account-group membership. Account
# groups (is_account_group_member) — NOT workspace-local groups (is_member).
# Every body is NULL-safe: a NULL input stays NULL so counts/joins behave.

MASK_PATIENT_ID_DDL = """\
CREATE OR REPLACE FUNCTION {catalog}.{schema}.mask_patient_id(patient_id STRING)
RETURNS STRING
COMMENT 'PHI column mask: returns the raw MRN/member id to members of the PHI-reader account group, otherwise a stable SHA-256 pseudonym (PSEUDO-xxxxxxxxxxxx). Deterministic, so pseudonymized data still joins and COUNT(DISTINCT) still works. This is PSEUDONYMIZATION for internal analytics, NOT HIPAA Safe Harbor de-identification - the code is derived from the identifier, which Safe Harbor does not permit.'
RETURN CASE
  WHEN patient_id IS NULL THEN NULL
  WHEN is_account_group_member('{phi_group}') THEN patient_id
  ELSE concat('PSEUDO-', substr(sha2(patient_id, 256), 1, 12))
END
"""

MASK_IDENTIFIER_DDL = """\
CREATE OR REPLACE FUNCTION {catalog}.{schema}.mask_identifier(identifier STRING)
RETURNS STRING
COMMENT 'Identifier mask for document names and claim numbers: raw value for the PHI-reader account group, otherwise a stable SHA-256 pseudonym (ID-xxxxxxxxxxxx). Uploaded file names routinely embed patient names, and claim numbers are HIPAA identifiers, so neither may pass through the persona view in the clear. Deterministic, so pseudonymized rows still join and count. Pseudonymization, not Safe Harbor de-identification.'
RETURN CASE
  WHEN identifier IS NULL THEN NULL
  WHEN is_account_group_member('{phi_group}') THEN identifier
  ELSE concat('ID-', substr(sha2(identifier, 256), 1, 12))
END
"""

MASK_FREE_TEXT_DDL = """\
CREATE OR REPLACE FUNCTION {catalog}.{schema}.mask_free_text(txt STRING)
RETURNS STRING
COMMENT 'PHI column mask for free-text columns that may embed patient or provider names: raw text for the PHI-reader account group, [REDACTED] for everyone else. NULL stays NULL so NULL-vs-present analytics are unaffected.'
RETURN CASE
  WHEN txt IS NULL THEN NULL
  WHEN is_account_group_member('{phi_group}') THEN txt
  ELSE '[REDACTED]'
END
"""

MASK_INTERNAL_EMAIL_DDL = """\
CREATE OR REPLACE FUNCTION {catalog}.{schema}.mask_internal_email(email STRING)
RETURNS STRING
COMMENT 'Staff-identity mask: raw email for the PHI-reader account group, otherwise the local part is replaced but the domain is kept so per-organization grouping still works.'
RETURN CASE
  WHEN email IS NULL THEN NULL
  WHEN is_account_group_member('{phi_group}') THEN email
  WHEN email LIKE '%@%' THEN concat('***@', split_part(email, '@', 2))
  ELSE '***'
END
"""

ROW_FILTER_OWN_DOCUMENTS_DDL = """\
CREATE OR REPLACE FUNCTION {catalog}.{schema}.row_filter_own_documents(uploader_email STRING)
RETURNS BOOLEAN
COMMENT 'Row filter: members of the PHI-reader account group see every row; everyone else sees only documents they uploaded. Created but intentionally NOT attached by this script - is_account_group_member returns FALSE for a missing group, so attaching before the group exists would return zero rows. Attach with ALTER TABLE ... SET ROW FILTER ... ON (user_email).'
RETURN
  is_account_group_member('{phi_group}')
  OR lower(coalesce(uploader_email, '')) = lower(current_user())
"""

# =============================================================================
# Dynamic secure view
# =============================================================================
# Mirrors gold_claim_codes column-for-column, swapping the three PHI-bearing
# columns for their masked equivalents. No row predicate — see the row-filter
# safety note in the module docstring.

GOLD_CLAIM_CODES_SECURE_DDL = """\
CREATE OR REPLACE VIEW {catalog}.{schema}.gold_claim_codes_secure
COMMENT 'PHI-safe persona view over gold_claim_codes: patient identifiers, document names and claim numbers are pseudonymized, and free-text/staff-identity columns redacted, unless the reader belongs to the PHI-reader account group. Grant analysts, Genie and dashboards SELECT on THIS view rather than on gold_claim_codes. Column semantics are otherwise identical to the base table.'
AS SELECT
  -- Document names routinely embed patient names ("jane_doe_denial.pdf") and
  -- claim numbers are HIPAA identifiers, so both are pseudonymized.
  {catalog}.{schema}.mask_identifier(document_name) AS document_name,
  document_type,
  payer,
  {catalog}.{schema}.mask_identifier(claim_id)      AS claim_id,
  auth_status,
  billed_amount,
  codes_total,
  codes_valid,
  codes_invalid,
  codes_non_billable,
  validated_codes,
  is_clean_claim,
  has_invalid_code,
  confidence_score,
  is_automated,
  extracted_at,
  -- CARC-coded denial columns are structured and NON-PHI, so they pass through
  -- unmasked: they are how a masked-persona analyst does denial analysis
  -- without ever seeing the free-text denial_reason (masked below).
  denial_carc_code,
  denial_carc_description,
  denial_category,
  denial_coding_method,
  {catalog}.{schema}.mask_patient_id(patient_mrn)   AS patient_mrn,
  {catalog}.{schema}.mask_free_text(denial_reason)  AS denial_reason,
  {catalog}.{schema}.mask_internal_email(user_email) AS uploader_email
FROM {catalog}.{schema}.gold_claim_codes
"""

# A trusted TVF that LISTS documents, so it reads the SECURE view: a reader
# outside the PHI group gets pseudonymized document names instead of raw ones.
# It lives here (not in create_semantic_layer.py) because a SQL function body
# is validated at CREATE time and the secure view must already exist — and the
# governance post-step runs after the semantic layer's.
INVALID_CODE_DETAIL_DDL = """\
CREATE OR REPLACE FUNCTION {catalog}.{schema}.invalid_code_detail(
  max_rows INT DEFAULT 100 COMMENT 'Maximum offending code rows to return, newest document first. Defaults to 100.'
)
RETURNS TABLE(
  document_name   STRING    COMMENT 'Document carrying the problem code; pseudonymized for readers outside the PHI group.',
  document_type   STRING    COMMENT 'ai_classify document category.',
  payer           STRING    COMMENT 'Payer or insurer plucked from the document; unknown when absent.',
  code            STRING    COMMENT 'The offending code, normalized to the reference form (undotted ICD-10 is dotted).',
  code_system     STRING    COMMENT 'Terminology the code was classified into: ICD-10-CM or CPT/HCPCS.',
  problem         STRING    COMMENT 'not_in_terminology = no reference match; non_billable = matched a non-billable parent code.',
  field_name      STRING    COMMENT 'Extracted identifier field the code came from.',
  extracted_at    TIMESTAMP COMMENT 'UTC timestamp extraction completed.'
)
COMMENT 'TRUSTED: certified line-level listing of every extracted diagnosis or procedure code that failed terminology grounding - either absent from the reference code set or matched to a non-billable parent code - newest document first. Reads the PHI-safe secure view, so document names are pseudonymized for readers outside the PHI group. Answers questions like: Which claims have invalid diagnosis codes? Show me the bad codes we extracted. Which documents would be rejected for coding errors?'
RETURN
  -- Row cap via ROW_NUMBER, not LIMIT max_rows: a SQL UDF body is analyzed at
  -- CREATE time with the parameter unresolved, and LIMIT needs a foldable
  -- integer (INVALID_LIMIT_LIKE_EXPRESSION.IS_UNFOLDABLE).
  SELECT
    document_name, document_type, payer, code, code_system, problem,
    field_name, extracted_at
  FROM (
    SELECT
      c.document_name,
      c.document_type,
      COALESCE(c.payer, 'unknown') AS payer,
      vc.code,
      vc.code_system,
      CASE WHEN NOT vc.code_valid THEN 'not_in_terminology'
           ELSE 'non_billable' END AS problem,
      vc.field_name,
      c.extracted_at,
      ROW_NUMBER() OVER (ORDER BY c.extracted_at DESC) AS rn
    FROM {catalog}.{schema}.gold_claim_codes_secure c
    LATERAL VIEW explode(c.validated_codes) t AS vc
    WHERE NOT vc.code_valid OR vc.is_non_billable
  )
  WHERE rn <= COALESCE(max_rows, 100)
  ORDER BY extracted_at DESC
"""

# The Genie space's document dimension. dim_document is an
# analytics gold table with the uploaded file's raw name and the uploader's
# email, and account users lost the schema-wide SELECT that let Genie askers
# read it. Same column names as dim_document, so the space's instructions,
# joins and example SQL only change the table name. Masked: document_name
# (the file name embeds patient names, as above), file_path (the volume path
# ends in that same name), uploader_email (staff identity), and the two
# free-text columns, notes (typed by the uploader) and processing_error (an
# error message, which can quote the path).
DIM_DOCUMENT_SECURE = "dim_document_secure"
DIM_DOCUMENT_SECURE_DDL = """\
CREATE OR REPLACE VIEW {catalog}.{schema}.dim_document_secure
COMMENT 'PHI-safe persona view over dim_document: document names and file paths are pseudonymized, the uploader email keeps only its domain, and the free-text notes and processing errors are redacted, unless the reader belongs to the PHI-reader account group. Grant analysts and Genie SELECT on THIS view rather than on dim_document. Column names and semantics are otherwise identical to the base table.'
AS SELECT
  document_id,
  {catalog}.{schema}.mask_identifier(document_name)      AS document_name,
  document_type,
  {catalog}.{schema}.mask_internal_email(uploader_email) AS uploader_email,
  {catalog}.{schema}.mask_identifier(file_path)          AS file_path,
  file_size_bytes,
  {catalog}.{schema}.mask_free_text(notes)               AS notes,
  content_hash,
  processing_status,
  {catalog}.{schema}.mask_free_text(processing_error)    AS processing_error,
  num_pages,
  element_count,
  has_medical_entities,
  upload_timestamp,
  processing_timestamp,
  created_at,
  updated_at,
  deleted_at,
  is_deleted
FROM {catalog}.{schema}.dim_document
"""

# The Genie space's two analytics facts, the same way. The
# '<automated>' reviewer is the auto-verification channel's fixed marker
# (pipelines/gold/gold_fact_review.sql), not a person, so it passes through:
# masked, it would read '***' and look like a human reviewer.
FACT_REVIEW_SECURE_DDL = """\
CREATE OR REPLACE VIEW {catalog}.{schema}.fact_review_secure
COMMENT 'PHI-safe persona view over fact_review: document names are pseudonymized, the reviewer email keeps only its domain (the automated channel stays <automated>), and the free-text reasoning is redacted, unless the reader belongs to the PHI-reader account group. Grant analysts and Genie SELECT on THIS view rather than on fact_review. Column names and semantics are otherwise identical to the base table.'
AS SELECT
  review_id,
  document_id,
  {catalog}.{schema}.mask_identifier(document_name)      AS document_name,
  document_type,
  CASE WHEN reviewer_email = '<automated>' THEN reviewer_email
       ELSE {catalog}.{schema}.mask_internal_email(reviewer_email) END AS reviewer_email,
  verdict,
  {catalog}.{schema}.mask_free_text(reasoning)           AS reasoning,
  is_automated,
  reviewed_at,
  turnaround_seconds,
  fields_corrected_count,
  verdict_changes_count,
  was_overridden
FROM {catalog}.{schema}.fact_review
"""

FACT_DOCUMENT_PROCESSING_SECURE_DDL = """\
CREATE OR REPLACE VIEW {catalog}.{schema}.fact_document_processing_secure
COMMENT 'PHI-safe persona view over fact_document_processing: the uploader email keeps only its domain unless the reader belongs to the PHI-reader account group. Grant analysts and Genie SELECT on THIS view rather than on fact_document_processing. Column names and semantics are otherwise identical to the base table.'
AS SELECT
  document_id,
  document_type,
  {catalog}.{schema}.mask_internal_email(uploader_email) AS uploader_email,
  current_status,
  upload_timestamp,
  processing_timestamp,
  first_human_reviewed_at,
  pipeline_seconds,
  review_turnaround_seconds
FROM {catalog}.{schema}.fact_document_processing
"""

# (view, source table, ddl): the secure views over ANALYTICS tables. On a new
# environment their sources don't exist yet when the pipelines bundle runs
# this script; the apps bundle's second pass (--if-missing) adds them.
ANALYTICS_SECURE_VIEWS: list[tuple[str, str, str]] = [
    (DIM_DOCUMENT_SECURE, "dim_document", DIM_DOCUMENT_SECURE_DDL),
    (
        "fact_document_processing_secure",
        "fact_document_processing",
        FACT_DOCUMENT_PROCESSING_SECURE_DDL,
    ),
    ("fact_review_secure", "fact_review", FACT_REVIEW_SECURE_DDL),
]

# (identifier, ddl) in creation order: UDFs first, then the view that calls them.
GOVERNANCE_OBJECTS: list[tuple[str, str]] = [
    ("mask_patient_id", MASK_PATIENT_ID_DDL),
    ("mask_identifier", MASK_IDENTIFIER_DDL),
    ("mask_free_text", MASK_FREE_TEXT_DDL),
    ("mask_internal_email", MASK_INTERNAL_EMAIL_DDL),
    ("row_filter_own_documents", ROW_FILTER_OWN_DOCUMENTS_DDL),
]

# Space/dashboard viewers need EXECUTE on the UDFs the views call (the schema
# grant lacks it) and SELECT on each view itself (the schema grant is
# USE_SCHEMA only).
GRANT_EXECUTE_TMPL = (
    "GRANT EXECUTE ON FUNCTION {catalog}.{schema}.{fn} TO `account users`"
)
GRANT_SELECT_VIEW_TMPL = (
    "GRANT SELECT ON VIEW {catalog}.{schema}.{view} TO `account users`"
)


def analytics_secure_ddl(
    catalog: str, schema: str, views=None
) -> list[tuple[str, str]]:
    """[(label, statement)] for each analytics secure view, then its reader grant.

    `views` limits it to those view names (None = all of ANALYTICS_SECURE_VIEWS).
    """
    fmt = dict(catalog=catalog, schema=schema)
    out: list[tuple[str, str]] = []
    for view, _source, ddl in ANALYTICS_SECURE_VIEWS:
        if views is not None and view not in views:
            continue
        out.append((f"CREATE OR REPLACE VIEW {view}", ddl.format(**fmt)))
        out.append(
            (
                f"GRANT SELECT ON {view}",
                GRANT_SELECT_VIEW_TMPL.format(view=view, **fmt),
            )
        )
    return out


def governance_ddl(
    catalog: str, schema: str, phi_group: str, *, analytics_views=None
) -> list[tuple[str, str]]:
    """Return [(label, statement)] for every governance object, in order.

    `analytics_views` limits the analytics secure views to those names (the ones
    whose source table exists); None means all of them. Pure — unit-tested in
    scripts/tests/test_governance_layer.py.
    """
    fmt = dict(catalog=catalog, schema=schema, phi_group=phi_group)
    out: list[tuple[str, str]] = []
    for name, ddl in GOVERNANCE_OBJECTS:
        out.append((f"CREATE OR REPLACE FUNCTION {name}", ddl.format(**fmt)))
        out.append(
            (
                f"GRANT EXECUTE ON {name}",
                GRANT_EXECUTE_TMPL.format(fn=name, **fmt),
            )
        )
    out.append(
        (
            "CREATE OR REPLACE VIEW gold_claim_codes_secure",
            GOLD_CLAIM_CODES_SECURE_DDL.format(**fmt),
        )
    )
    out.append(
        (
            "GRANT SELECT ON gold_claim_codes_secure",
            GRANT_SELECT_VIEW_TMPL.format(view="gold_claim_codes_secure", **fmt),
        )
    )
    # After the view: the TVF body references it and is validated at CREATE.
    out.append(
        (
            "CREATE OR REPLACE FUNCTION invalid_code_detail",
            INVALID_CODE_DETAIL_DDL.format(**fmt),
        )
    )
    out.append(
        (
            "GRANT EXECUTE ON invalid_code_detail",
            GRANT_EXECUTE_TMPL.format(fn="invalid_code_detail", **fmt),
        )
    )
    # After the mask UDFs they call.
    out += analytics_secure_ddl(catalog, schema, analytics_views)
    return out


# =============================================================================
# Warehouse execution (mirrors scripts/create_semantic_layer.py)
# =============================================================================


def create_ehr_reader_views(w, wh_id: str, catalog: str, schema: str) -> bool:
    """The EHR reader views and their grants, once every gold_ehr table exists.

    Runs after governance_ddl(), so the mask UDFs the views call exist. On a
    cold environment the pipelines bundle's layer:ehr_bootstrap step has just
    run the EHR pipeline; if a gold table is still missing, warn and skip
    rather than fail on TABLE_OR_VIEW_NOT_FOUND. Returns whether it ran.
    """
    missing = [
        t
        for t in ehr.GOLD_EHR_TABLES
        if not w.tables.exists(full_name=f"{catalog}.{schema}.{t}").table_exists
    ]
    if missing:
        print(
            f"  WARNING: {len(missing)} of {len(ehr.GOLD_EHR_TABLES)} gold_ehr tables "
            f"do not exist yet in {catalog}.{schema} ({', '.join(missing)}), so the "
            "EHR secure views are skipped. The pipelines bundle's layer:ehr_bootstrap "
            "step runs the EHR pipeline that creates them; re-run this after it."
        )
        return False
    for label, statement in ehr.reader_ddl(catalog, schema):
        execute(w, wh_id, statement, label)
    return True


def add_missing_analytics_objects(w, args) -> int:
    """The --if-missing pass: add each analytics secure view once its source exists.

    A no-op on every deploy after the first: the views already exist, so this
    costs three existence checks and no warehouse statement.
    """

    def exists(name: str) -> bool:
        full_name = f"{args.catalog}.{args.schema}.{name}"
        return bool(w.tables.exists(full_name=full_name).table_exists)

    todo = []
    for view, source, _ddl in ANALYTICS_SECURE_VIEWS:
        if exists(view):
            continue
        if not exists(source):
            print(
                f"  WARNING: {args.catalog}.{args.schema}.{source} still does not "
                f"exist, so {view} can't be created yet, and the genie bundle "
                "will skip itself until it is. Re-run once the analytics "
                f"pipeline has materialized {source}."
            )
            continue
        todo.append(view)
    if not todo:
        print("No analytics secure view to add.")
        return 0
    wh_id = find_warehouse_id(w, args.warehouse_name)
    print(f"Adding {', '.join(todo)} in {args.catalog}.{args.schema}")
    for label, statement in analytics_secure_ddl(args.catalog, args.schema, todo):
        execute(w, wh_id, statement, label)
    return 0


def main() -> int:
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
        "--phi-group",
        default=os.getenv("BUNDLE_VAR_phi_reader_group", DEFAULT_PHI_GROUP),
        help="account group whose members see unmasked PHI",
    )
    ap.add_argument(
        "--if-missing",
        action="store_true",
        help="only add the analytics secure views that don't exist yet but whose "
        "source tables do (the apps bundle's post-step, which finishes a new "
        "environment's first deploy after the analytics tables appear)",
    )
    args = ap.parse_args()

    if not args.catalog:
        sys.exit("error: --catalog is required (or set BUNDLE_VAR_catalog)")

    from databricks.sdk import WorkspaceClient

    w = WorkspaceClient()

    if args.if_missing:
        return add_missing_analytics_objects(w, args)

    wh_id = find_warehouse_id(w, args.warehouse_name)
    print(
        f"Creating PHI governance layer in {args.catalog}.{args.schema} "
        f"via warehouse {args.warehouse_name!r} ({wh_id})\n"
        f"  PHI-reader account group: {args.phi_group!r} "
        f"(non-members see pseudonymized/redacted values)"
    )

    # The secure view reads the DLT-materialized gold_claim_codes. Without it the
    # CREATE VIEW fails with a bare TABLE_OR_VIEW_NOT_FOUND; say what to do
    # instead (e.g. a first deploy run with --skip-semantic-layer, the step that
    # materializes it).
    if not table_columns(w, wh_id, args.catalog, args.schema, "gold_claim_codes"):
        sys.exit(
            f"error: {args.catalog}.{args.schema}.gold_claim_codes does not exist "
            "yet. The documents pipeline materializes it: run "
            "scripts/create_semantic_layer.py (which runs that pipeline when "
            "needed), then re-run this script."
        )

    # The analytics tables: a new environment's pipelines bundle runs this
    # before they exist, and the apps bundle's --if-missing pass adds their
    # secure views once they do.
    analytics_views = []
    for view, source, _ddl in ANALYTICS_SECURE_VIEWS:
        if table_columns(w, wh_id, args.catalog, args.schema, source):
            analytics_views.append(view)
        else:
            print(
                f"  WARNING: {args.catalog}.{args.schema}.{source} does not exist "
                f"yet, so {view} is skipped. The apps bundle's post-steps add it "
                "after the analytics tables appear."
            )
    for label, statement in governance_ddl(
        args.catalog, args.schema, args.phi_group, analytics_views=analytics_views
    ):
        execute(w, wh_id, statement, label)
    create_ehr_reader_views(w, wh_id, args.catalog, args.schema)

    print(
        "\nDone. To demo the UNMASKED side, create the account group "
        f"{args.phi_group!r} and add yourself.\n"
        "The row filter row_filter_own_documents was created but NOT attached "
        "(see the module docstring for the ALTER TABLE command)."
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
