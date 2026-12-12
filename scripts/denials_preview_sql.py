"""Print the denials feed as ONE read-only SELECT, for a pre-merge read.

The denials pipeline's datasets (pipelines/denials/) can't run anywhere before
merge: preview slots are apps-only. So this composes the REAL pipeline SQL,
bronze through fact_claim_line, into a single SELECT over the reference tables
already on the target schema, with the feed clock replaced by a literal date,
and ends it with one of the acceptance reads:

  r1  freshness and volume       r2  planted causes by payer and remit month
  r3  money invariants           r4  closed vocabulary

The text is guard-clean by construction, and the script refuses to print it
otherwise: one statement, starting WITH, no semicolon, no comment, no
backslash, no replace(, no write keyword outside a string literal, and the
schema named in it.

    python3 scripts/denials_preview_sql.py --print-select --catalog <catalog> --schema lakercm_dev
        [--as-of 2026-12-11] [--read r1|r2|r3|r4]
"""

from __future__ import annotations

import argparse
import datetime
import re
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
DENIALS_SQL = REPO / "pipelines" / "denials"

# The datasets fact_claim_line needs, in dependency order (fact_denial_appeal
# isn't needed by any read).
DATASETS: tuple[tuple[str, str], ...] = (
    ("bronze_remit_feed_synth", "bronze/bronze_remit_feed_synth.sql"),
    ("silver_claim_lines", "silver/silver_claim_lines.sql"),
    ("silver_remit_adjudications", "silver/silver_remit_adjudications.sql"),
    ("silver_denial_appeals", "silver/silver_denial_appeals.sql"),
    ("fact_claim_line", "gold/gold_fact_claim_line.sql"),
)

READS: dict[str, str] = {
    "r1": (
        "SELECT max(as_of_date) AS fact_as_of, max(first_remit_date) AS last_remit, count(*) AS lines, "
        "count(DISTINCT claim_id) AS claims, count_if(is_adjudicated) AS adjudicated "
        "FROM fact_claim_line LIMIT 1"
    ),
    "r2": (
        "SELECT payer, remit_month, count(*) AS lines, count_if(is_initially_denied) AS denials, "
        "count_if(carc_code = '197') AS co197, count_if(carc_code = '4') AS co4, "
        "count_if(carc_code = '29') AS co29, count_if(carc_code IN ('27', '31')) AS eligibility, "
        "count_if(carc_code = '119') AS co119 "
        "FROM fact_claim_line "
        "WHERE is_adjudicated AND remit_month BETWEEN DATE'2026-01-01' AND DATE'2026-11-01' "
        "GROUP BY payer, remit_month ORDER BY payer, remit_month LIMIT 100"
    ),
    "r3": (
        "SELECT count_if(is_initially_denied AND final_status <> 'voided_duplicate' "
        "AND abs(recovered_amount + written_off_amount + transferred_to_patient_amount + open_at_risk_amount "
        "- expected_payment_amount) > 0.01) AS unbalanced_denials, "
        "count_if(final_status = 'paid_first_pass' "
        "AND abs(billed_amount - paid_amount - expected_patient_resp_amount - contractual_adjustment_amount) > 0.01) "
        "AS unbalanced_paid "
        "FROM fact_claim_line LIMIT 1"
    ),
    "r4": (
        "SELECT count_if(f.carc_code IS NOT NULL AND c.code IS NULL) AS unknown_carc, "
        "count_if(f.rarc_code IS NOT NULL AND r.code IS NULL) AS unknown_rarc, "
        "count_if(p.payer_id IS NULL) AS unknown_payer "
        "FROM fact_claim_line f "
        "LEFT JOIN {ref}.ref_carc c ON c.code = f.carc_code "
        "LEFT JOIN {ref}.ref_rarc r ON r.code = f.rarc_code "
        "LEFT JOIN {ref}.ref_claim_payer_profile p ON p.payer_id = f.payer_id AND p.payer = f.payer LIMIT 1"
    ),
}

# The write keywords the two seat guards refuse outside string literals
# (ai-factory agent_guard.py and orchestrator_guard.py, read 2026-12-11). The
# union is checked, so the text passes either seat.
_AGENT_WRITE = re.compile(
    r"\b(insert|update|delete|merge|create|drop|alter|grant|revoke|truncate|copy|optimize|vacuum|"
    r"refresh|call|replace(?!\s*\()|set|use|msck|restore|clone|comment|undrop|deny|repair|cache|"
    r"uncache)\b",
    re.I,
)
_ORCH_WRITE = re.compile(
    r"\b(insert|update|delete|merge|create|drop|alter|grant|revoke|truncate|copy|optimize|vacuum|"
    r"replace|restore|clone|undrop|repair)\b",
    re.I,
)
_IDENT = re.compile(r"^[A-Za-z0-9_]+$")
_LITERAL = re.compile(r"'[^']*'")


class PreviewError(ValueError):
    pass


def query_body(sql: str) -> str:
    """A pipeline file's query, after `CREATE OR REFRESH ... AS`, without comments."""
    sql = re.sub(r"--[^\n]*", "", sql)
    m = re.search(r"\bAS\s*\n\s*(WITH|SELECT)\b", sql)
    if not m:
        raise PreviewError("no `AS` followed by WITH or SELECT")
    return sql[m.start(1) :].strip()


def guard_problems(text: str, schema: str) -> list[str]:
    """Why the seat guards would refuse `text` (empty when it is clean)."""
    problems = []
    blanked = _LITERAL.sub("''", text)
    if not text.lstrip().upper().startswith("WITH"):
        problems.append("does not start with WITH")
    for bad, why in (
        (";", "a semicolon"),
        ("--", "a comment"),
        ("/*", "a comment"),
        ("\\", "a backslash"),
    ):
        if bad in text:
            problems.append(f"has {why}")
    if re.search(r"\breplace\s*\(", text, re.I):
        problems.append("calls replace(")
    if blanked.count("'") % 2:
        problems.append("has an unbalanced quote")
    hits = sorted({m.group(0).lower() for m in _AGENT_WRITE.finditer(blanked)})
    hits += sorted(
        {m.group(0).lower() for m in _ORCH_WRITE.finditer(blanked)} - set(hits)
    )
    if hits:
        problems.append("has write keywords outside literals: " + ", ".join(hits))
    if schema not in text:
        problems.append(f"does not name the schema {schema}")
    return problems


def compose(catalog: str, schema: str, as_of: str, read: str) -> str:
    for kind, value in (("catalog", catalog), ("schema", schema)):
        if not _IDENT.fullmatch(value or ""):
            raise PreviewError(f"{kind} {value!r} must match {_IDENT.pattern}")
    if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", as_of or ""):
        raise PreviewError(f"as-of {as_of!r} must be YYYY-MM-DD")
    datetime.date.fromisoformat(as_of)
    if read not in READS:
        raise PreviewError(f"read {read!r} is not one of {', '.join(READS)}")
    ref = f"{catalog}.{schema}"
    ctes = []
    for name, rel in DATASETS:
        body = query_body((DENIALS_SQL / rel).read_text(encoding="utf-8"))
        body = body.replace("${ref_catalog}.${ref_schema}.", f"{ref}.")
        body = body.replace(
            "${denials_clock_table}",
            f"(SELECT DATE'{as_of}' AS as_of_date) AS preview_clock",
        )
        if "${" in body:
            raise PreviewError(
                f"{rel} uses a pipeline setting the preview doesn't fill"
            )
        ctes.append(f"{name} AS (\n{body}\n)")
    text = "WITH\n" + ",\n".join(ctes) + "\n" + READS[read].format(ref=ref)
    text = "\n".join(line.rstrip() for line in text.splitlines() if line.strip())
    problems = guard_problems(text, schema)
    if problems:
        raise PreviewError(
            "the composed SELECT is not guard-clean: " + "; ".join(problems)
        )
    return text


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--print-select", action="store_true", required=True)
    ap.add_argument("--catalog", required=True)
    ap.add_argument("--schema", required=True)
    ap.add_argument(
        "--as-of",
        default=datetime.datetime.now(datetime.timezone.utc).date().isoformat(),
        help="the feed clock (default: today, UTC)",
    )
    ap.add_argument("--read", default="r2", choices=sorted(READS))
    args = ap.parse_args(argv)
    try:
        print(compose(args.catalog, args.schema, args.as_of, args.read))
    except (PreviewError, ValueError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
