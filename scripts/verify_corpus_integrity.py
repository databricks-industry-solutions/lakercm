#!/usr/bin/env python3
"""Assert the document corpus in a deployed schema is the one the demo is built for.

WHY THIS EXISTS:
    The reference terminology (scripts/seed_reference_data.py) is a CLOSED
    WORLD on purpose: a curated ~50-code ICD-10-CM / CPT-HCPCS universe, not
    the full CMS release. silver_validate_codes grades any code outside it
    `invalid_code`, and gold_extraction_labels then withholds auto-verification
    from that document (auto_verified needs confidence >= threshold AND
    size(review_reasons) = 0). That is correct behaviour for documents the
    generator produced, whose code universe IS a subset of the seed — asserted
    by scripts/tests/test_synthetic_docgen.py.

    It is badly wrong for documents from anywhere else. A batch of 1000 real
    EHR screenshots was once loaded into dev; their genuine, high-specificity
    ICD-10 codes (S72.001A, M19.011, ...) were absent from the curated seed, so
    634 documents were flagged `invalid_code` and the corpus-wide
    auto-verification rate collapsed to 0.59%. Every signal pointed at the
    extractor. The extractor was perfect — 12/12 labels and 38/38 codes against
    ground truth. The REFERENCE DATA was the thing that did not match the
    documents, and nothing in the system said so.

    Seeding those 38 codes would have been the wrong repair: it treats the
    symptom, inflates a curated teaching terminology with codes chosen by
    whatever happened to be uploaded, and would have quietly legitimised the
    deliberately-malformed code the generator plants on purpose. The right
    repair is to keep the closed world closed and make a breach LOUD. That is
    this script.

WHAT IT CHECKS (each independently, all of them before reporting):
    1. Ground-truth traceability — every document in gold traces to a
       synthetic_document_manifest row. An untracked document is one nothing
       can grade, and is the first symptom of a foreign corpus.
    2. Terminology closure — every distinct extracted code is either in the
       reference tables or is explained by a code quirk its manifest row
       declares (malformed_code / non_billable_code, planted deliberately).
       Anything else means the documents and the terminology have drifted.
    3. Payer hygiene — no payer reaching gold matches a real insurer or public
       programme. The generator cannot emit one (docgen rejects a narrative
       naming one, and the repo-wide hygiene test guards the corpus), so a hit
       here means data arrived from outside the generator. This matters beyond
       tidiness: these rows become Payer nodes in the LakeRCM knowledge graph.

    The real-insurer regex is imported from docgen, the same object the hygiene
    test uses, so the three cannot drift apart.

Usage:
    python3 scripts/verify_corpus_integrity.py                 # fail on breach
    python3 scripts/verify_corpus_integrity.py --warn-only     # report only
    python3 scripts/verify_corpus_integrity.py --max-unknown-codes 5
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "synthetic_data"))

from _warehouse_sql import fetch_rows, find_warehouse_id, table_columns  # noqa: E402

# The same compiled pattern the repo-wide hygiene test asserts against, so the
# ingested-data guard and the source-tree guard can never disagree.
from docgen import REAL_INSURER_PATTERN  # noqa: E402


def _sql_regex(pattern: str) -> str:
    """Embed a Python regex in a Spark SQL string literal.

    Spark processes backslash escapes inside string literals, so an unescaped
    ``\\b`` would reach the regex engine as a backspace and silently match
    nothing — a guard that always passes. Double them, then write a quote as
    ``\\'``. Not ``''``: that ends the literal, and the engine joins the halves,
    so the quote never reaches the regex. Not bound: _warehouse_sql.fetch_rows
    takes no parameters.
    """
    return pattern.replace("\\", "\\\\").replace("'", "\\'")


# Everything the three checks read. A schema that lacks any of them has not
# been populated yet, which is not a breach — see main().
REQUIRED_TABLES = (
    "gold_extraction_labels",
    "gold_claim_codes",
    "ref_icd10_cm",
    "ref_cpt_hcpcs",
    "synthetic_document_manifest",
)


def existing_tables_sql(catalog: str, schema: str) -> str:
    """The tables that exist in *schema*, via information_schema.

    Asking information_schema rather than probing each table means a schema that
    is empty (or absent) answers with zero rows instead of raising, so a first
    deploy can tell "nothing to verify" apart from "the check is broken".
    """
    return (
        f"SELECT lower(table_name) FROM {catalog}.information_schema.tables "
        f"WHERE lower(table_schema) = '{schema.lower()}'"
    )


def manifest_key_expr(columns: set[str]) -> str:
    """How to reach the pipeline's document key on the manifest, as `m`.

    Manifests written before docgen recorded `document_path` only have the
    volume path it wrote to, which the pipeline stores with its scheme. Rebuild
    the key for those so this verifier works against an existing schema instead
    of failing on a missing column.
    """
    if "document_path" in columns:
        return "m.document_path"
    return "concat('dbfs:', m.file_path)"


def untracked_documents_sql(catalog: str, schema: str, manifest_key: str) -> str:
    """Documents in gold with no ground-truth row.

    Joins on manifest.document_path, which docgen records as the key the
    pipeline uses (see docgen.lakehouse_document_path). Before that column
    existed this join needed replace(document_path, 'dbfs:', '') and returned
    zero rows without it — indistinguishable from 0% accuracy.
    """
    return f"""
    WITH truth AS (
      SELECT {manifest_key} AS document_path
      FROM {catalog}.{schema}.synthetic_document_manifest m
    )
    SELECT g.document_name, g.document_path
    FROM {catalog}.{schema}.gold_extraction_labels g
    LEFT JOIN truth t ON t.document_path = g.document_path
    WHERE t.document_path IS NULL
    ORDER BY g.document_name
    LIMIT 50
    """


def unknown_codes_sql(catalog: str, schema: str, manifest_key: str) -> str:
    """Extracted codes that are neither in the terminology nor a planted quirk."""
    return f"""
    WITH extracted AS (
      SELECT c.code AS code, c.code_system AS code_system, g.document_path AS document_path
      FROM {catalog}.{schema}.gold_claim_codes g
      LATERAL VIEW explode(g.validated_codes) t AS c
      WHERE c.code IS NOT NULL
    ),
    -- A document whose ground truth declares a code quirk is SUPPOSED to carry
    -- a code the terminology rejects; that is the case being demonstrated.
    quirked AS (
      SELECT {manifest_key} AS document_path
      FROM {catalog}.{schema}.synthetic_document_manifest m
      WHERE m.quirks RLIKE 'malformed_code|non_billable_code'
    )
    SELECT e.code_system, e.code, count(DISTINCT e.document_path) AS documents
    FROM extracted e
    LEFT JOIN {catalog}.{schema}.ref_icd10_cm  i ON i.code = e.code
    LEFT JOIN {catalog}.{schema}.ref_cpt_hcpcs p ON p.code = e.code
    LEFT JOIN quirked q ON q.document_path = e.document_path
    WHERE i.code IS NULL AND p.code IS NULL AND q.document_path IS NULL
    GROUP BY e.code_system, e.code
    ORDER BY documents DESC, e.code
    """


def real_payers_sql(catalog: str, schema: str, pattern: str) -> str:
    """Payers reaching gold that name a real insurer or public programme."""
    return f"""
    SELECT payer, count(*) AS documents
    FROM {catalog}.{schema}.gold_claim_codes
    WHERE payer IS NOT NULL AND payer RLIKE '(?i){_sql_regex(pattern)}'
    GROUP BY payer
    ORDER BY documents DESC
    """


# The EHR closure check: every coded row
# in the EHR gold tables carries a code from the closed terminology. It reads
# no document table, so it runs whenever these exist, documents or not.
EHR_CLOSURE_TABLES = (
    "gold_ehr_conditions",
    "gold_ehr_procedures",
    "gold_ehr_observations",
    "gold_ehr_medications",
    "ref_icd10_cm",
    "ref_cpt_hcpcs",
    "ref_loinc",
    "ref_rxnorm",
)


def ehr_unknown_codes_sql(catalog: str, schema: str) -> str:
    """Per code set, the EHR gold rows whose code is not in the reference.

    A code from another system (mapped column NULL) counts too: gold keeps the
    row and flags it, and the terminology stays closed.
    """
    q = f"{catalog}.{schema}"
    return f"""
    SELECT 'ICD-10-CM' AS code_set, count(*) AS unknown
    FROM {q}.gold_ehr_conditions x LEFT ANTI JOIN {q}.ref_icd10_cm r ON r.code = x.icd10_code
    UNION ALL
    SELECT 'CPT/HCPCS', count(*)
    FROM {q}.gold_ehr_procedures x LEFT ANTI JOIN {q}.ref_cpt_hcpcs r ON r.code = x.cpt_hcpcs_code
    UNION ALL
    SELECT 'LOINC', count(*)
    FROM {q}.gold_ehr_observations x LEFT ANTI JOIN {q}.ref_loinc r ON r.code = x.loinc_code
    UNION ALL
    SELECT 'RxNorm', count(*)
    FROM {q}.gold_ehr_medications x LEFT ANTI JOIN {q}.ref_rxnorm r ON r.rxcui = x.rxnorm_code
    """


def check_ehr_closure(
    w, wh_id: str, catalog: str, schema: str, present: set[str]
) -> str | None:
    """Print the `EHR closure: <n> unknown codes` line; return a failure or None."""
    absent = [t for t in EHR_CLOSURE_TABLES if t not in present]
    if absent:
        print(f"EHR closure: nothing to verify yet ({', '.join(absent)} missing)")
        return None
    rows = fetch_rows(
        w,
        wh_id,
        ehr_unknown_codes_sql(catalog, schema),
        "EHR codes outside the terminology",
    )
    unknown = sum(int(n or 0) for _set, n in rows)
    print(f"EHR closure: {unknown} unknown codes")
    if not unknown:
        return None
    for code_set, n in rows:
        if int(n or 0):
            print(f"    - {code_set}: {n} row(s) with a code outside the terminology")
    print("    A new code goes through seed_reference_data.py first.")
    return f"{unknown} EHR row(s) outside the terminology"


def _verdict(failures: list[str], warn_only: bool) -> int:
    if failures:
        summary = "; ".join(failures)
        if warn_only:
            print(
                f"\nWARNING: corpus integrity breached ({summary}) — --warn-only, continuing"
            )
            return 0
        print(f"\nFAILED: corpus integrity breached ({summary})", file=sys.stderr)
        return 1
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
        "--warn-only",
        action="store_true",
        help="report breaches without failing (exit 0)",
    )
    ap.add_argument(
        "--max-unknown-codes",
        type=int,
        default=0,
        help="tolerated distinct out-of-terminology codes (default 0)",
    )
    ap.add_argument(
        "--max-untracked-documents",
        type=int,
        default=0,
        help="tolerated gold documents with no ground-truth row (default 0)",
    )
    args = ap.parse_args()

    if not args.catalog:
        sys.exit("error: --catalog is required (or set BUNDLE_VAR_catalog)")

    from databricks.sdk import WorkspaceClient

    w = WorkspaceClient()
    wh_id = find_warehouse_id(w, args.warehouse_name)

    # A freshly deployed schema has no documents and no manifest. The deploy
    # runs this as a post-step, so "the tables are not there yet" has to mean
    # "nothing to verify" — not a failure, and not a breach either.
    present = {
        str(r[0]).lower()
        for r in fetch_rows(
            w,
            wh_id,
            existing_tables_sql(args.catalog, args.schema),
            f"tables in {args.schema}",
        )
        if r and r[0]
    }
    failures: list[str] = []

    # --- 0. EHR terminology closure: reads no document table --------
    ehr_failure = check_ehr_closure(w, wh_id, args.catalog, args.schema, present)
    if ehr_failure:
        failures.append(ehr_failure)

    missing = [t for t in REQUIRED_TABLES if t not in present]
    if missing:
        print(
            f"\nNothing to verify in {args.catalog}.{args.schema}: "
            f"{', '.join(missing)} {'does' if len(missing) == 1 else 'do'} not exist yet."
        )
        print("  Run the generator job (lakercm-generate-synthetic-documents) and the")
        print("  documents pipeline, then re-run this to grade the corpus.")
        return _verdict(failures, args.warn_only)

    manifest_key = manifest_key_expr(
        table_columns(
            w, wh_id, args.catalog, args.schema, "synthetic_document_manifest"
        )
    )
    where = f"{args.catalog}.{args.schema}"
    print(
        f"Verifying corpus integrity in {where} via {args.warehouse_name!r} ({wh_id})"
    )
    print(f"  ground-truth key: {manifest_key}")

    # --- 1. ground-truth traceability -------------------------------------
    untracked = fetch_rows(
        w,
        wh_id,
        untracked_documents_sql(args.catalog, args.schema, manifest_key),
        "documents with no ground-truth row",
    )
    if untracked:
        print(
            f"\n  {len(untracked)} document(s) have no synthetic_document_manifest row:"
        )
        for name, _path in untracked[:10]:
            print(f"    - {name}")
        if len(untracked) > 10:
            print(f"    ... and {len(untracked) - 10} more")
        print("    These cannot be graded. They did not come from the generator job")
        print("    (lakercm-generate-synthetic-documents).")
        if len(untracked) > args.max_untracked_documents:
            failures.append(f"{len(untracked)} untracked document(s)")
    else:
        print("  OK  every gold document traces to a ground-truth row")

    # --- 2. terminology closure -------------------------------------------
    unknown = fetch_rows(
        w,
        wh_id,
        unknown_codes_sql(args.catalog, args.schema, manifest_key),
        "out-of-terminology codes",
    )
    if unknown:
        print(
            f"\n  {len(unknown)} distinct code(s) are outside the reference terminology"
        )
        print("  and are not explained by a planted quirk:")
        for system, code, docs in unknown[:15]:
            print(f"    - {code:<12} {str(system):<12} {docs} document(s)")
        if len(unknown) > 15:
            print(f"    ... and {len(unknown) - 15} more")
        print("    Each one makes silver_validate_codes flag `invalid_code`, which")
        print("    withholds auto-verification however good the extraction was.")
        print("    Fix the CORPUS (generate documents instead of importing foreign")
        print("    ones); do not widen the seed to match whatever was uploaded.")
        if len(unknown) > args.max_unknown_codes:
            failures.append(f"{len(unknown)} out-of-terminology code(s)")
    else:
        print("  OK  every extracted code is in the terminology or a planted quirk")

    # --- 3. payer hygiene --------------------------------------------------
    real = fetch_rows(
        w,
        wh_id,
        real_payers_sql(args.catalog, args.schema, REAL_INSURER_PATTERN.pattern),
        "real insurer names in gold",
    )
    if real:
        print(
            f"\n  {len(real)} payer value(s) name a real insurer or public programme:"
        )
        for payer, docs in real[:15]:
            print(f"    - {payer!r}  {docs} document(s)")
        if len(real) > 15:
            print(f"    ... and {len(real) - 15} more")
        print("    The generator cannot produce these, so this data came from")
        print("    elsewhere. They also become Payer nodes in the knowledge graph.")
        failures.append(f"{len(real)} real-insurer payer value(s)")
    else:
        print("  OK  every payer in gold is fictional")

    if failures:
        return _verdict(failures, args.warn_only)

    print("\nCorpus integrity verified.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
