#!/usr/bin/env python3
"""Seed the LakeRCM synthetic healthcare code-set reference tables.

WHY THIS EXISTS:
    The extraction pipeline pulls raw ``diagnosis_code`` / ``procedure_code``
    strings out of documents but never checks them against a terminology. The
    code-grounding silver step (pipelines/silver/silver_validate_codes.sql)
    validates each extracted code against these reference tables — turning
    "OCR" into "claims intelligence" (valid / invalid / non-billable flags +
    human-readable descriptions).

    Reference tables are plain UC Delta tables, not a Databricks Asset Bundle
    resource type, so — exactly like the metric views in
    scripts/create_semantic_layer.py — they're CREATEd via idempotent SQL
    issued through the app warehouse, wired as the ``reference_data`` bundle's
    deploy post-step (bundle_registry.py: reference_data.post += seed_reference_data).

WHAT IT CREATES (idempotent, safe to re-run). Every table is created once
(CREATE TABLE IF NOT EXISTS) and its rows are reconciled ATOMICALLY on each
run by a change-only MERGE (_change_only_merge_sql). CREATE OR REPLACE followed
by a separate INSERT left a window in which the tables existed but were EMPTY,
and a pipeline refresh landing in it graded every code invalid (fifth review).
The INSERT OVERWRITE that replaced it rewrote every row on every deploy, so the
materialized views reading these tables recomputed in full on the next refresh
even when nothing had changed (ninth review); an unchanged MERGE writes
no rows, though it still commits a table version (ref_payer_policy skips it;
see seed_payer_policy). Because the tables are never replaced, a schema change needs a DROP or
ALTER; the column-listed MERGE fails loudly rather than silently if one is
missed.

Every seeded table is one entry in a registry (seed_tables()): the four below,
then each content module's SEED_TABLES (SEED_CONTENT_MODULES). An entry names
its key columns, and the MERGE matches rows on all of them. It says whether its
list is the whole table (owns_table): if so, rows the list doesn't hold are
deleted; if not, rows another writer added are left alone. Before anything
reaches the warehouse, every source is checked: no duplicate or empty key, no
row of the wrong width, every value of its column's type, and the DDL declares
exactly the entry's columns. A failure raises SeedSourceError and nothing is
sent, not even the literal probe.
    ref_icd10_cm    Common ICD-10-CM diagnosis codes (real codes, public
                    domain per CMS/NCHS) with a is_billable flag.
    ref_cpt_hcpcs   Common CPT / HCPCS procedure codes. Descriptions here are
                    GENERIC paraphrases written for this demo — NOT the
                    AMA CPT official descriptors (which are AMA-copyrighted).
    ref_carc        CARC denial-reason coding rules (authored in
                    scripts/denial_code_content.py): real CARC code numbers,
                    generic paraphrased descriptions, a denial_category, and a
                    lower-case match pattern + priority that
                    gold_claim_codes.sql joins against to code free-text
                    denial reasons into a structured, non-PHI dimension.
    ref_payer_policy Synthetic payer medical-policy corpus (content authored in
                    scripts/payer_policy_content.py). Backs the Vector Search
                    index the agent's search_payer_policy retriever cites, so
                    the agent can explain WHY a payer would accept or deny a
                    claim. Change Data Feed is enabled because the Vector
                    Search DELTA_SYNC index requires it on its source table.
    ref_charge_master, ref_loinc, ref_rxnorm
                    The synthetic EHR's chargemaster (invented prices), LOINC
                    observation codes and RxNorm drugs, from
                    scripts/ehr_reference_content.py (its SEED_TABLES; the
                    DDLs live there too).

DATA NOTE:
    This is a curated SYNTHETIC-for-demo reference universe embedded as code
    (same spirit as the DDL constants in create_semantic_layer.py and the
    content constants in genie_space_content.py) — it is generator/seed code,
    not a committed data fixture. Keep it aligned with the code universe the
    external document generator emits so the demo shows genuine valid matches.

Usage:
    source ~/.lakercm/<target>.env
    python3 scripts/seed_reference_data.py [--rows-note]
"""

from __future__ import annotations

import argparse
import datetime
import decimal
import math
import os
import re
import sys
from dataclasses import dataclass
from decimal import Decimal

# databricks-sdk is imported lazily (in main(), and inside the shared
# _warehouse_sql helpers) so the pure SQL builders below stay importable —
# and unit-testable — in an environment without the SDK.
from _warehouse_sql import execute, fetch_rows, find_warehouse_id
import claims_reference_content
from denial_code_content import CARC_RULES
import denials_reference_content
import ehr_reference_content
from payer_policy_content import POLICIES

# Content modules whose SEED_TABLES this seed also writes, in seeding order.
# Each one is pure data and never imports this module (this module imports it).
# Registering one is two lines here: its import above, and its name in this
# tuple.
SEED_CONTENT_MODULES: tuple = (
    ehr_reference_content,
    claims_reference_content,
    denials_reference_content,
)

# =============================================================================
# Curated reference universe (synthetic-for-demo; see DATA NOTE above)
# =============================================================================
# ICD-10-CM: (code, description, category, is_billable). Descriptions are the
# public-domain CMS/NCHS descriptors. M54.5 is intentionally is_billable=False
# — it was split into M54.50/51/59 in FY2022, so it demonstrates a "code exists
# but is not billable at this specificity → route to review" case.
ICD10_ROWS: list[tuple[str, str, str, bool]] = [
    ("E11.9", "Type 2 diabetes mellitus without complications", "Endocrine", True),
    ("E11.65", "Type 2 diabetes mellitus with hyperglycemia", "Endocrine", True),
    ("E78.5", "Hyperlipidemia, unspecified", "Endocrine", True),
    ("E66.9", "Obesity, unspecified", "Endocrine", True),
    ("I10", "Essential (primary) hypertension", "Circulatory", True),
    (
        "I25.10",
        "Atherosclerotic heart disease of native coronary artery",
        "Circulatory",
        True,
    ),
    ("I48.91", "Unspecified atrial fibrillation", "Circulatory", True),
    ("I50.9", "Heart failure, unspecified", "Circulatory", True),
    ("J45.909", "Unspecified asthma, uncomplicated", "Respiratory", True),
    (
        "J44.9",
        "Chronic obstructive pulmonary disease, unspecified",
        "Respiratory",
        True,
    ),
    ("J20.9", "Acute bronchitis, unspecified", "Respiratory", True),
    ("J02.9", "Acute pharyngitis, unspecified", "Respiratory", True),
    ("N18.9", "Chronic kidney disease, unspecified", "Genitourinary", True),
    ("N39.0", "Urinary tract infection, site not specified", "Genitourinary", True),
    ("M54.5", "Low back pain (parent code, not billable)", "Musculoskeletal", False),
    # Two more unspecific parents, each with a billable child already in this
    # set (M25.561, J45.909). Real ICD-10 category headers that cannot be
    # billed, and the generator needs more than one of them: with M54.5 the
    # only non-billable code in the terminology, the "parent code billed where
    # its child belongs" case could plausibly land on just 2 of the 15 payer
    # policies, so it almost never appeared in a generated batch.
    ("M25.56", "Pain in knee (parent code, not billable)", "Musculoskeletal", False),
    (
        "J45.9",
        "Other and unspecified asthma (parent code, not billable)",
        "Respiratory",
        False,
    ),
    ("M54.50", "Low back pain, unspecified", "Musculoskeletal", True),
    ("M25.561", "Pain in right knee", "Musculoskeletal", True),
    # Laterality pair. Every other non-billable parent here resolves to a
    # SINGLE billable child, which makes "replace the parent with its child"
    # a lookup with one answer. With both knees present, M25.56 has two
    # equally valid children and the correct one can only come from the
    # document — the case remediation classes as NEEDS_JUDGMENT, and the
    # reason a reviewer (or the agent) has to read the chart rather than
    # apply a mapping.
    ("M25.562", "Pain in left knee", "Musculoskeletal", True),
    (
        "M17.11",
        "Unilateral primary osteoarthritis, right knee",
        "Musculoskeletal",
        True,
    ),
    (
        "K21.9",
        "Gastro-esophageal reflux disease without esophagitis",
        "Digestive",
        True,
    ),
    ("K59.00", "Constipation, unspecified", "Digestive", True),
    ("F41.1", "Generalized anxiety disorder", "Mental", True),
    ("F32.9", "Major depressive disorder, single episode, unspecified", "Mental", True),
    ("G47.33", "Obstructive sleep apnea (adult) (pediatric)", "Nervous", True),
    ("G43.909", "Migraine, unspecified, not intractable", "Nervous", True),
    ("R07.9", "Chest pain, unspecified", "Symptoms", True),
    ("R51.9", "Headache, unspecified", "Symptoms", True),
    ("R10.9", "Unspecified abdominal pain", "Symptoms", True),
    (
        "Z00.00",
        "Encounter for general adult exam without abnormal findings",
        "Factors",
        True,
    ),
    ("Z23", "Encounter for immunization", "Factors", True),
    ("D64.9", "Anemia, unspecified", "Blood", True),
    # Chapter 22, codes for special purposes: the U prefix the code check once
    # excluded as reserved.
    ("U07.1", "COVID-19", "Special purposes", True),
    ("U09.9", "Post COVID-19 condition, unspecified", "Special purposes", True),
]

# CPT/HCPCS: (code, description, code_type, category). Descriptions are GENERIC
# paraphrases authored for this demo — deliberately NOT the AMA CPT descriptors.
CPT_HCPCS_ROWS: list[tuple[str, str, str, str]] = [
    (
        "99213",
        "Office/outpatient visit, established patient, low complexity",
        "CPT",
        "E&M",
    ),
    (
        "99214",
        "Office/outpatient visit, established patient, moderate complexity",
        "CPT",
        "E&M",
    ),
    ("99203", "Office/outpatient visit, new patient, low complexity", "CPT", "E&M"),
    (
        "99204",
        "Office/outpatient visit, new patient, moderate complexity",
        "CPT",
        "E&M",
    ),
    ("99283", "Emergency department visit, moderate complexity", "CPT", "E&M"),
    ("99285", "Emergency department visit, high complexity", "CPT", "E&M"),
    ("93000", "Routine electrocardiogram with interpretation", "CPT", "Cardiology"),
    ("71046", "Chest X-ray, two views", "CPT", "Radiology"),
    ("70551", "MRI of the brain without contrast", "CPT", "Radiology"),
    ("72148", "MRI of the lumbar spine without contrast", "CPT", "Radiology"),
    ("73721", "MRI of a lower extremity joint without contrast", "CPT", "Radiology"),
    ("80053", "Comprehensive metabolic panel", "CPT", "Lab"),
    ("85025", "Complete blood count with differential", "CPT", "Lab"),
    ("80061", "Lipid panel", "CPT", "Lab"),
    ("83036", "Hemoglobin A1c measurement", "CPT", "Lab"),
    ("45378", "Diagnostic colonoscopy", "CPT", "Procedure"),
    ("20610", "Aspiration or injection of a major joint", "CPT", "Procedure"),
    ("36415", "Routine venous blood draw", "CPT", "Procedure"),
    ("90471", "Immunization administration, single", "CPT", "Immunization"),
    ("97110", "Therapeutic exercise, per 15 minutes", "CPT", "Therapy"),
    ("J1885", "Injection, ketorolac tromethamine, per unit", "HCPCS", "Drug"),
    ("J3420", "Injection, vitamin B-12, per unit", "HCPCS", "Drug"),
    ("G0439", "Annual wellness visit, subsequent", "HCPCS", "E&M"),
    ("G0008", "Administration of influenza vaccine", "HCPCS", "Immunization"),
    (
        "A0428",
        "Ambulance service, basic life support, non-emergency",
        "HCPCS",
        "Transport",
    ),
]


# =============================================================================
# Pure SQL builders (unit-tested in scripts/tests/test_seed_reference_data.py)
# =============================================================================


def sql_str(value: str) -> str:
    """Return a Databricks SQL string literal that reads back as `value`.

    Databricks SQL processes backslash escapes inside a string literal, and it
    reads `'member''s'` as two adjacent literals, concatenated: `members`.
    Both were checked live on the app warehouse (2026-11-24), where `'a\\b'`
    also came back as `a` plus a backspace. So the backslash is doubled first,
    then the quote is written `\\'`.

    The old `''` escape dropped every seeded apostrophe, so five payer policies
    lost theirs ("member's" was stored as "members"). The pending-changes check
    builds its literals here too, so it saw no difference, and no reseed
    repaired them.
    """
    return "'" + value.replace("\\", "\\\\").replace("'", "\\'") + "'"


# Synthetic. Holds each case sql_str must get right on the warehouse: an
# apostrophe, a backslash, a backslash before a quote, and a trailing backslash.
SQL_STR_PROBE = "seed probe: it's a\\b, a\\'b, ends in \\"


def sql_str_probe_sql() -> str:
    """SELECT the probe as sql_str writes it (see check_sql_str_round_trip)."""
    return f"SELECT {sql_str(SQL_STR_PROBE)} AS probe"


def sql_bool(value: bool) -> str:
    return "TRUE" if value else "FALSE"


class SeedSourceError(ValueError):
    """A seeded table's declaration or rows can't be merged safely.

    Raised while the SQL is built, before anything is sent. The message names
    the table, and for a key problem the key columns and values. Every seeded
    value is synthetic reference data, so it carries no PHI.
    """


# The column types a SEED_TABLES entry may declare, and how a Python value of
# each is written as SQL (_render_value).
_SIMPLE_TYPES = frozenset({"STRING", "INT", "BOOLEAN", "DATE", "DOUBLE"})
_DECIMAL_TYPE = re.compile(r"DECIMAL\((\d+),(\d+)\)\Z")
_DECIMAL_MAX_PRECISION = 38
_INT_MIN, _INT_MAX = -(2**31), 2**31 - 1
# Every DECIMAL check and literal runs in this context, not Python's default
# one, whose 28 digits can't even quantize 1 to DECIMAL(38,30)'s 30 places. A
# value under DECIMAL(p,s)'s bound is at most p <= 38 digits at s places, 39
# when a round-up carries; with 38 more digits of headroom no quantize here
# overflows the context, so a value is refused only because it doesn't fit.
_DECIMAL_CONTEXT = decimal.Context(
    prec=2 * _DECIMAL_MAX_PRECISION, rounding=decimal.ROUND_HALF_EVEN
)


def _normal_type(sql_type) -> str:
    """`decimal(10, 2)` -> `DECIMAL(10,2)`: one spelling per type."""
    return re.sub(r"\s+", "", str(sql_type)).upper()


def _check_type(sql_type: str, where: str) -> str:
    normal = _normal_type(sql_type)
    if normal in _SIMPLE_TYPES:
        return normal
    m = _DECIMAL_TYPE.match(normal)
    if (
        m
        and 0 < int(m.group(1)) <= _DECIMAL_MAX_PRECISION
        and int(m.group(2)) <= int(m.group(1))
    ):
        return normal
    raise SeedSourceError(
        f"{where}: type {sql_type!r} is not one of STRING, INT, BOOLEAN, DATE, "
        "DOUBLE or DECIMAL(p,s)"
    )


def _decimal_value(value: Decimal, sql_type: str, where: str) -> Decimal:
    """`value` at its DECIMAL(p,s) column's s places, if it fits exactly.

    Zero has one sign: -0.00 comes back as 0.00, the value SQL stores for both.
    """
    m = _DECIMAL_TYPE.match(sql_type)
    precision, scale = int(m.group(1)), int(m.group(2))
    with decimal.localcontext(_DECIMAL_CONTEXT):
        # copy_abs, scaleb and the comparisons are exact. Below the bound,
        # quantize fits the context; an inexact value rounds, and is refused.
        if not value.is_finite() or value.copy_abs() >= Decimal(1).scaleb(
            precision - scale
        ):
            raise SeedSourceError(f"{where}: {value!r} does not fit {sql_type}")
        try:
            placed = value.quantize(Decimal(1).scaleb(-scale))
        except decimal.InvalidOperation:
            placed = None
        if placed is None or placed != value:
            raise SeedSourceError(f"{where}: {value!r} does not fit {sql_type}")
        return placed.copy_abs() if placed.is_zero() else placed


def _typed_value(value, sql_type: str, where: str):
    """One Python value, checked against its column's type, as the value SQL
    holds: None, or a str, bool, int, float, datetime.date, or a Decimal at
    the column's scale.

    Two values are one SQL value exactly when these are equal, so duplicate
    keys are found by comparing them (prepare_seed_table). A value of the
    wrong Python type raises rather than being coerced: an int in a STRING
    column, a float in a DECIMAL one, a bool in an INT one.
    """
    if value is None:
        return None
    kind = type(value)
    if sql_type == "STRING" and kind is str:
        return value
    if sql_type == "BOOLEAN" and kind is bool:
        return value
    if sql_type == "INT" and kind is int:
        if not _INT_MIN <= value <= _INT_MAX:
            raise SeedSourceError(f"{where}: {value} does not fit an INT")
        return value
    if sql_type == "DATE" and kind in (str, datetime.date):
        if kind is datetime.date:
            return value
        try:
            day = datetime.date.fromisoformat(value)
        except ValueError:
            day = None
        if day is None or day.isoformat() != value:
            raise SeedSourceError(f"{where}: {value!r} is not a YYYY-MM-DD date")
        return day
    if sql_type == "DOUBLE" and kind in (int, float):
        number = float(value) + 0.0  # -0.0 and 0.0 are one value in SQL
        if not math.isfinite(number):
            raise SeedSourceError(f"{where}: {value!r} is not a finite DOUBLE")
        return number
    if _DECIMAL_TYPE.match(sql_type) and kind is Decimal:
        return _decimal_value(value, sql_type, where)
    raise SeedSourceError(
        f"{where}: a {kind.__name__} value ({value!r}) for a {sql_type} column"
    )


def _literal(typed, sql_type: str) -> str:
    """A _typed_value as the SQL literal of its column's type: one spelling
    per value, so equal values are equal literals too."""
    if typed is None:
        return f"CAST(NULL AS {sql_type})"
    if sql_type == "STRING":
        return sql_str(typed)
    if sql_type == "BOOLEAN":
        return sql_bool(typed)
    if sql_type == "INT":
        return str(typed)
    if sql_type == "DATE":
        return f"DATE {sql_str(typed.isoformat())}"
    if sql_type == "DOUBLE":
        return f"CAST({typed!r} AS DOUBLE)"
    with decimal.localcontext(_DECIMAL_CONTEXT):
        return f"CAST({typed:f} AS {sql_type})"


def _render_value(value, sql_type: str, where: str) -> str:
    """One Python value as the SQL literal of its column's type (checked by
    _typed_value, spelled by _literal)."""
    return _literal(_typed_value(value, sql_type, where), sql_type)


def _is_empty_literal(literal: str) -> bool:
    """A key literal that holds no value: NULL or the empty string."""
    text = literal.strip()
    return (
        text.upper() == "NULL" or text.upper().startswith("CAST(NULL ") or text == "''"
    )


def _check_rows(
    target: str,
    columns: tuple[str, ...],
    rows: list[tuple[str, ...]],
    key_columns: tuple[str, ...],
    key_values: list[tuple] | None = None,
) -> None:
    """Refuse a MERGE source that can't merge cleanly, before any SQL exists.

    A duplicate full key into an empty table inserts both rows, and on the
    next run Delta refuses the MERGE (two source rows matching one target
    row). A NULL key never matches, so its row would be inserted again on
    every run.

    `key_values`, one tuple per row, are the keys as SQL compares them
    (_typed_value), and duplicates are found among those. Without them
    (the built-in builders' literal rows) the key literals are compared.
    """
    if not key_columns:
        raise SeedSourceError(f"{target}: no key columns")
    if len(set(columns)) != len(columns):
        raise SeedSourceError(f"{target}: a column is named twice in {columns}")
    if len(set(key_columns)) != len(key_columns):
        raise SeedSourceError(f"{target}: a key column repeats in {key_columns}")
    stray = [k for k in key_columns if k not in columns]
    if stray:
        raise SeedSourceError(f"{target}: key columns {stray} are not in {columns}")
    if not rows:
        raise SeedSourceError(f"{target}: no rows")
    if key_values is not None and len(key_values) != len(rows):
        raise SeedSourceError(f"{target}: {len(key_values)} keys for {len(rows)} rows")
    positions = [columns.index(k) for k in key_columns]
    seen: dict[tuple, int] = {}
    for i, row in enumerate(rows):
        if len(row) != len(columns):
            raise SeedSourceError(
                f"{target}: row {i} has {len(row)} values for {len(columns)} columns"
            )
        key = tuple(row[p] for p in positions)
        for name, literal in zip(key_columns, key):
            if _is_empty_literal(literal):
                raise SeedSourceError(f"{target}: row {i} has an empty key {name}")
        compared = key if key_values is None else key_values[i]
        if compared in seen:
            raise SeedSourceError(
                f"{target}: rows {seen[compared]} and {i} share the key "
                f"({', '.join(key_columns)}) = ({', '.join(key)})"
            )
        seen[compared] = i


def _values(rows: list[tuple[str, ...]]) -> str:
    return ",\n    ".join("(" + ", ".join(row) + ")" for row in rows)


def _on(key_columns: tuple[str, ...]) -> str:
    return " AND ".join(f"t.{k} = s.{k}" for k in key_columns)


def _changed(columns: tuple[str, ...], key_columns: tuple[str, ...]) -> str:
    return "\n    OR ".join(
        f"NOT (t.{c} <=> s.{c})" for c in columns if c not in key_columns
    )


ICD10_DDL = """\
CREATE TABLE IF NOT EXISTS {catalog}.{schema}.ref_icd10_cm (
  code STRING COMMENT 'ICD-10-CM diagnosis code (normalized upper-case, dot form).',
  description STRING COMMENT 'Public-domain CMS/NCHS descriptor.',
  category STRING COMMENT 'ICD-10 chapter / body-system grouping.',
  is_billable BOOLEAN COMMENT 'TRUE when billable at full specificity; FALSE for non-billable parent/header codes.',
  code_system STRING COMMENT 'Terminology system identifier.'
)
COMMENT 'SYNTHETIC demo reference: common ICD-10-CM diagnosis codes. Code grounding source for silver_validate_codes. ICD-10-CM is public domain (CMS/NCHS).'
"""

CPT_HCPCS_DDL = """\
CREATE TABLE IF NOT EXISTS {catalog}.{schema}.ref_cpt_hcpcs (
  code STRING COMMENT 'CPT (5 digit) or HCPCS Level II (letter + 4 digit) procedure code.',
  description STRING COMMENT 'GENERIC demo paraphrase — NOT the AMA CPT official descriptor.',
  code_type STRING COMMENT 'CPT or HCPCS.',
  category STRING COMMENT 'Coarse service category.',
  code_system STRING COMMENT 'Terminology system identifier.'
)
COMMENT 'SYNTHETIC demo reference: common CPT/HCPCS procedure codes with GENERIC (non-AMA) descriptions. Code grounding source for silver_validate_codes.'
"""


def _change_only_merge_sql(
    target: str,
    columns: tuple[str, ...],
    rows: list[tuple[str, ...]],
    *,
    key_columns: tuple[str, ...],
    owns_table: bool,
) -> str:
    """MERGE `rows` into `target`, writing only what changed.

    `rows` holds one tuple of SQL literals per row, in `columns` order. A row
    matches on every column in `key_columns`, and the other columns are
    compared NULL-safely to find edits. New rows are inserted, edited rows
    updated, and unchanged rows not touched, so re-seeding an unchanged set
    commits no data change. With `owns_table` the list is the whole table, so
    target rows it doesn't hold are deleted. Without it, rows another writer
    added stay. One statement, so readers never see a half-seeded table.

    A table whose columns are all keys has nothing to update, so it gets no
    WHEN MATCHED clause. The source is checked first (_check_rows).
    """
    _check_rows(target, columns, rows, key_columns)
    lines = [
        f"MERGE INTO {target} AS t",
        "USING (",
        f"  SELECT * FROM VALUES\n    {_values(rows)}\n  AS v({', '.join(columns)})",
        ") AS s",
        f"ON {_on(key_columns)}",
    ]
    changed = _changed(columns, key_columns)
    if changed:
        lines.append(f"WHEN MATCHED AND (\n    {changed}\n) THEN UPDATE SET *")
    lines.append("WHEN NOT MATCHED THEN INSERT *")
    if owns_table:
        lines.append("WHEN NOT MATCHED BY SOURCE THEN DELETE")
    return "\n".join(lines)


ICD10_COLUMNS = ("code", "description", "category", "is_billable", "code_system")


def icd10_merge_sql(catalog: str, schema: str) -> str:
    return merge_sql(_builtin_table("ref_icd10_cm"), catalog, schema)


CARC_DDL = """\
CREATE TABLE IF NOT EXISTS {catalog}.{schema}.ref_carc (
  code STRING COMMENT 'CARC (Claim Adjustment Reason Code) number, normalized without leading zeros.',
  description STRING COMMENT 'GENERIC demo paraphrase - NOT the X12 published CARC text.',
  denial_category STRING COMMENT 'Coarse denial category for dashboards (authorization, medical_necessity, coding_billing, ...).',
  match_pattern STRING COMMENT 'Lower-case Java/Spark regex matched against the lower-cased free-text denial reason. Contains no backslashes by design.',
  match_priority INT COMMENT 'Lowest priority wins when several patterns match; an explicit CARC in the text beats every pattern.',
  code_system STRING COMMENT 'Terminology system identifier.'
)
COMMENT 'SYNTHETIC demo reference: CARC denial-reason coding rules. gold_claim_codes joins free-text denial reasons against these to produce a structured, non-PHI denial_category. Code numbers are real CARC codes; descriptions are paraphrases and X12 revises the list several times a year - re-verify before quoting.'
"""


CARC_COLUMNS = (
    "code",
    "description",
    "denial_category",
    "match_pattern",
    "match_priority",
    "code_system",
)


def carc_merge_sql(catalog: str, schema: str) -> str:
    return merge_sql(_builtin_table("ref_carc"), catalog, schema)


# CREATE TABLE IF NOT EXISTS — never `CREATE OR REPLACE`, like every table in
# this module (see the module docstring), and for one more reason here: this
# table is the source of a DELTA_SYNC Vector Search index whose TRIGGERED sync
# reads Change Data Feed. A REPLACE commits a new table identity and breaks
# that CDF lineage, so the next `sync_index` errors
# instead of refreshing and the agent quietly serves a stale (or empty) policy
# index. The seed post-step runs on EVERY deploy, so this would have broken
# retrieval on the second deploy. Rows are reconciled by the MERGE below, which
# preserves table identity and CDF. Because IF NOT EXISTS never touches an
# existing table, CDF is also switched on by a separate, idempotent ALTER
# (PAYER_POLICY_CDF_SQL): a table created without it, by hand or by an earlier
# version, would otherwise keep it off and fail index creation (fourth review).
PAYER_POLICY_DDL = """\
CREATE TABLE IF NOT EXISTS {catalog}.{schema}.ref_payer_policy (
  policy_id STRING COMMENT 'Stable policy identifier; also the citation anchor the agent quotes.',
  payer STRING COMMENT 'Issuing payer. A real payer name, matching the demo documents; the policy itself is invented.',
  policy_type STRING COMMENT 'medical_necessity | prior_authorization | coding_billing | appeals.',
  title STRING COMMENT 'Short human-readable policy name.',
  content STRING COMMENT 'Full policy text. This is the column the Vector Search index embeds.',
  citation_label STRING COMMENT 'Exactly how the agent must cite this policy in an answer.',
  effective_date DATE COMMENT 'Date this policy version took effect.',
  related_codes STRING COMMENT 'Comma-separated CPT/HCPCS/ICD-10 codes this policy governs; cross-references ref_cpt_hcpcs and ref_icd10_cm.'
)
COMMENT 'SYNTHETIC demo reference: payer medical-policy corpus. Source table for the Vector Search index behind the agent search_payer_policy retriever tool. Every policy id, criterion and line of policy text is INVENTED for this demo; payer names are real only so retrieval matches the demo documents. Never present these as real payer policy.'
TBLPROPERTIES ('delta.enableChangeDataFeed' = 'true')
"""

PAYER_POLICY_CDF_SQL = (
    "ALTER TABLE {catalog}.{schema}.ref_payer_policy "
    "SET TBLPROPERTIES ('delta.enableChangeDataFeed' = 'true')"
)

# Every column except the key, for MERGE change detection.
_POLICY_VALUE_COLUMNS = (
    "payer",
    "policy_type",
    "title",
    "content",
    "citation_label",
    "effective_date",
    "related_codes",
)


def _pending_changes_sql(
    target: str,
    columns: tuple[str, ...],
    rows: list[tuple[str, ...]],
    *,
    key_columns: tuple[str, ...],
    owns_table: bool,
) -> str:
    """Count the rows _change_only_merge_sql would insert, update or delete.

    The same comparison as the MERGE, as a SELECT, so a caller can skip a MERGE
    that would change nothing: that MERGE writes no rows but still commits a
    table version. Source keys are never NULL (_check_rows), so a NULL first
    key column marks the side a row is missing from. Without `owns_table` the
    MERGE deletes nothing, so rows only the target holds don't count.
    """
    _check_rows(target, columns, rows, key_columns)
    first = key_columns[0]
    if owns_table:
        join = "FULL OUTER JOIN"
        where = f"t.{first} IS NULL OR s.{first} IS NULL"
    else:
        join = "LEFT JOIN"
        where = f"t.{first} IS NULL"
    changed = _changed(columns, key_columns)
    if changed:
        where += f"\n    OR {changed}"
    return (
        "SELECT count(*) FROM (\n"
        f"  SELECT * FROM VALUES\n    {_values(rows)}\n  AS v({', '.join(columns)})\n"
        ") AS s\n"
        f"{join} {target} AS t ON {_on(key_columns)}\n"
        f"WHERE {where}"
    )


def payer_policy_pending_changes_sql(catalog: str, schema: str) -> str:
    return pending_changes_sql(_builtin_table("ref_payer_policy"), catalog, schema)


def payer_policy_merge_sql(catalog: str, schema: str) -> str:
    """MERGE the synthetic policy corpus into ref_payer_policy.

    The seed runs on every deploy. A plain INSERT would duplicate all 15 rows
    each time (the index would return the same policy several times), and the
    earlier INSERT OVERWRITE rewrote every row, so each deploy emitted a delete +
    insert for the whole corpus into the change feed and forced a full re-embed
    (fourth review). The change-only MERGE writes only what changed. Content is
    embedded by the index, so it is written verbatim.
    """
    return merge_sql(_builtin_table("ref_payer_policy"), catalog, schema)


PAYER_POLICY_CDF_CHECK_SQL = (
    "SHOW TBLPROPERTIES {catalog}.{schema}.ref_payer_policy "
    "('delta.enableChangeDataFeed')"
)


def seed_payer_policy(w, wh_id: str, catalog: str, schema: str) -> None:
    """Create ref_payer_policy, keep its Change Data Feed on, reconcile its rows.

    Commits only when something changes. This table is the source of the
    DELTA_SYNC payer-policy index, which reads its Change Data Feed from the last
    version it synced. A no-op ALTER and an unchanged MERGE each commit an empty
    version, and the index never syncs past those: once the oldest aged out of
    the default 7-day file retention, every later sync failed with
    VECTOR_SEARCH_SOURCE_HISTORY_OUT_OF_RETENTION. dev hit that exactly 7 days
    after its last real change (2026-10-05). With no empty commits, the table
    only gains a version when a policy changes, and the deploy's sync reads it
    straight away.
    """
    fmt = dict(catalog=catalog, schema=schema)
    execute(
        w,
        wh_id,
        PAYER_POLICY_DDL.format(**fmt),
        "CREATE IF NOT EXISTS ref_payer_policy",
    )
    cdf = fetch_rows(
        w,
        wh_id,
        PAYER_POLICY_CDF_CHECK_SQL.format(**fmt),
        "read Change Data Feed setting on ref_payer_policy",
    )
    if not (cdf and len(cdf[0]) > 1 and str(cdf[0][1]).lower() == "true"):
        execute(
            w,
            wh_id,
            PAYER_POLICY_CDF_SQL.format(**fmt),
            "ensure Change Data Feed on ref_payer_policy",
        )
    pending = fetch_rows(
        w,
        wh_id,
        payer_policy_pending_changes_sql(catalog, schema),
        "count payer-policy rows that differ",
    )
    changed = int(pending[0][0]) if pending and pending[0] else -1
    if changed == 0:
        print(f"  {len(POLICIES)} payer-policy rows unchanged; no MERGE, no commit")
        return
    execute(
        w,
        wh_id,
        payer_policy_merge_sql(catalog, schema),
        f"MERGE {len(POLICIES)} payer-policy rows (changed rows only)",
    )


CPT_HCPCS_COLUMNS = ("code", "description", "code_type", "category", "code_system")


def cpt_hcpcs_merge_sql(catalog: str, schema: str) -> str:
    return merge_sql(_builtin_table("ref_cpt_hcpcs"), catalog, schema)


# =============================================================================
# The registry: every table the seed writes (SEED_TABLES entries)
# =============================================================================
# An entry is a plain dict, so a content module needn't import this one:
#   name         the table, unqualified (lower-case snake_case)
#   ddl          its IF NOT EXISTS DDL, with {catalog} and {schema} left to fill;
#                each column `name TYPE [COMMENT '...']`, nothing else
#   columns      (column, type) pairs in DDL order; types STRING, INT, BOOLEAN,
#                DATE, DOUBLE or DECIMAL(p,s)
#   key_columns  the columns that identify a row; never NULL or empty, and
#                never a DOUBLE column
#   owns_table   True: the list is the whole table, and rows it doesn't hold
#                are deleted. False: rows another writer added stay.
#   rows         one tuple of Python values per row, in `columns` order: str,
#                int, bool, a datetime.date or YYYY-MM-DD str, float, a Decimal
#                with at most the column's scale, or None for NULL.
SEED_ENTRY_KEYS = ("name", "ddl", "columns", "key_columns", "owns_table", "rows")
_TABLE_NAME = re.compile(r"[a-z][a-z0-9_]*\Z")
# Where a DDL names its table; TABLE IF NOT EXISTS is the only form allowed.
_DDL_TARGET = re.compile(r"\bTABLE IF NOT EXISTS \{catalog\}\.\{schema\}\.(\w+)\s*\(")
# One field of the column list, in full: `name TYPE`, then at most a COMMENT
# (its text already blanked to ''). Nothing else parses, so a quoted name, a
# constraint, NOT NULL, DEFAULT or a generated column is refused, not skipped.
_DDL_COLUMN = re.compile(
    r"\s*(\w+)\s+(\w+(?:\s*\(\s*\d+\s*,\s*\d+\s*\))?)(?:\s+COMMENT\s*'')?\s*\Z",
    re.IGNORECASE,
)
_DDL_NOT_A_COLUMN = ("CONSTRAINT", "PRIMARY", "FOREIGN")


def _ddl_columns(ddl: str) -> tuple[str | None, list[tuple[str, str]]]:
    """The table a DDL declares and its (column, TYPE) pairs, in order.

    Quoted text (COMMENTs, which may hold parentheses and commas) is blanked
    first, then the column list is split on its top-level commas. Each field
    must be `name TYPE [COMMENT '...']`; any other field, or a list that never
    closes, raises SeedSourceError naming the table and the field, so the
    entry is refused before anything is sent.
    """
    text = re.sub(r"'(?:[^'\\]|\\.)*'", "''", ddl)
    m = _DDL_TARGET.search(text)
    if not m:
        return None, []
    table = m.group(1)
    parts, depth, start = [], 1, m.end()
    for i in range(m.end(), len(text)):
        if text[i] == "(":
            depth += 1
        elif text[i] == ")":
            depth -= 1
            if depth == 0:
                parts.append(text[start:i])
                break
        elif text[i] == "," and depth == 1:
            parts.append(text[start:i])
            start = i + 1
    if depth:
        raise SeedSourceError(f"{table}: the DDL's column list never closes")
    columns = []
    for part in parts:
        col = _DDL_COLUMN.match(part)
        if not col or col.group(1).upper() in _DDL_NOT_A_COLUMN:
            raise SeedSourceError(
                f"{table}: the DDL field {part.strip()!r} is not `name TYPE "
                "[COMMENT '...']` (quoted names, constraints, NOT NULL, DEFAULT "
                "and generated columns aren't supported)"
            )
        columns.append((col.group(1), _normal_type(col.group(2))))
    return table, columns


@dataclass(frozen=True)
class SeedTable:
    """A checked SEED_TABLES entry, its rows rendered as SQL literals."""

    name: str
    ddl: str
    columns: tuple[str, ...]
    key_columns: tuple[str, ...]
    owns_table: bool
    rows: tuple[tuple[str, ...], ...]


def prepare_seed_table(entry) -> SeedTable:
    """Check one SEED_TABLES entry and render its rows. Raises SeedSourceError."""
    if not isinstance(entry, dict):
        raise SeedSourceError(f"a seed entry is a {type(entry).__name__}, not a dict")
    name = entry.get("name")
    if not isinstance(name, str) or not _TABLE_NAME.match(name):
        raise SeedSourceError(f"seed table name {name!r} is not lower_snake_case")
    missing = [k for k in SEED_ENTRY_KEYS if k not in entry]
    extra = sorted(set(entry) - set(SEED_ENTRY_KEYS))
    if missing or extra:
        raise SeedSourceError(f"{name}: missing keys {missing}, unknown keys {extra}")
    if type(entry["owns_table"]) is not bool:
        raise SeedSourceError(f"{name}: owns_table must be True or False")
    declared = entry["columns"]
    if not isinstance(declared, (list, tuple)) or not declared:
        raise SeedSourceError(f"{name}: columns must be a non-empty list of pairs")
    columns, types = [], []
    for pair in declared:
        if not (
            isinstance(pair, (list, tuple))
            and len(pair) == 2
            and isinstance(pair[0], str)
            and _TABLE_NAME.match(pair[0])
        ):
            raise SeedSourceError(f"{name}: column {pair!r} is not a (name, type) pair")
        columns.append(pair[0])
        types.append(_check_type(pair[1], f"{name}.{pair[0]}"))
    columns = tuple(columns)
    keys = entry["key_columns"]
    if not isinstance(keys, (list, tuple)) or not all(isinstance(k, str) for k in keys):
        raise SeedSourceError(f"{name}: key_columns must be a list of column names")
    keys = tuple(keys)
    ddl = entry["ddl"]
    if not isinstance(ddl, str):
        raise SeedSourceError(f"{name}: ddl must be a string")
    table, ddl_columns = _ddl_columns(ddl)
    if table != name:
        raise SeedSourceError(
            f"{name}: the DDL must declare {{catalog}}.{{schema}}.{name} with IF NOT "
            f"EXISTS (it declares {table!r})"
        )
    if ddl_columns != list(zip(columns, types)):
        raise SeedSourceError(
            f"{name}: the DDL declares {ddl_columns}, the entry "
            f"{list(zip(columns, types))}"
        )
    rows = entry["rows"]
    if not isinstance(rows, (list, tuple)):
        raise SeedSourceError(f"{name}: rows must be a list of tuples")
    key_positions = [columns.index(k) for k in keys if k in columns]
    for p in key_positions:
        # Float equality makes a poor key, and none is needed: an exact
        # number key is DECIMAL(p,s) or INT.
        if types[p] == "DOUBLE":
            raise SeedSourceError(
                f"{name}: key column {columns[p]} is DOUBLE; a key must compare "
                "exactly (use DECIMAL(p,s), INT or STRING)"
            )
    rendered, key_values = [], []
    for i, row in enumerate(rows):
        if not isinstance(row, (list, tuple)) or len(row) != len(columns):
            raise SeedSourceError(
                f"{name}: row {i} is not a tuple of {len(columns)} values: {row!r}"
            )
        for p in key_positions:
            if row[p] is None or (isinstance(row[p], str) and not row[p].strip()):
                raise SeedSourceError(
                    f"{name}: row {i} has an empty key {columns[p]}: {row[p]!r}"
                )
        typed = tuple(
            _typed_value(value, sql_type, f"{name}.{column} row {i}")
            for value, sql_type, column in zip(row, types, columns)
        )
        rendered.append(tuple(_literal(v, t) for v, t in zip(typed, types)))
        key_values.append(tuple(typed[p] for p in key_positions))
    _check_rows(name, columns, rendered, keys, key_values)
    return SeedTable(name, ddl, columns, keys, entry["owns_table"], tuple(rendered))


def _as_table(entry_or_table) -> SeedTable:
    if isinstance(entry_or_table, SeedTable):
        return entry_or_table
    return prepare_seed_table(entry_or_table)


def merge_sql(entry_or_table, catalog: str, schema: str) -> str:
    """The change-only MERGE for one SEED_TABLES entry (checked first)."""
    t = _as_table(entry_or_table)
    return _change_only_merge_sql(
        f"{catalog}.{schema}.{t.name}",
        t.columns,
        list(t.rows),
        key_columns=t.key_columns,
        owns_table=t.owns_table,
    )


def pending_changes_sql(entry_or_table, catalog: str, schema: str) -> str:
    """The count of rows merge_sql's MERGE would touch, for one entry."""
    t = _as_table(entry_or_table)
    return _pending_changes_sql(
        f"{catalog}.{schema}.{t.name}",
        t.columns,
        list(t.rows),
        key_columns=t.key_columns,
        owns_table=t.owns_table,
    )


_ICD10_TYPES = ("STRING", "STRING", "STRING", "BOOLEAN", "STRING")
_CPT_HCPCS_TYPES = ("STRING",) * 5
_CARC_TYPES = ("STRING", "STRING", "STRING", "STRING", "INT", "STRING")
_POLICY_TYPES = ("STRING",) * 6 + ("DATE", "STRING")

# The MERGE log line's noun for three built-in tables, as deploy logs show them
# (seed_payer_policy logs its own), and for the EHR's three, whose names hold
# acronyms. Any other table: _merge_noun.
_MERGE_NOUNS = {
    "ref_icd10_cm": "ICD-10-CM rows",
    "ref_cpt_hcpcs": "CPT/HCPCS rows",
    "ref_carc": "CARC coding rules",
    "ref_charge_master": "chargemaster rows",
    "ref_loinc": "LOINC rows",
    "ref_rxnorm": "RxNorm rows",
}


def _merge_noun(name: str) -> str:
    """ref_claim_payer_profile -> "claim payer profile rows"."""
    if name in _MERGE_NOUNS:
        return _MERGE_NOUNS[name]
    return name.removeprefix("ref_").replace("_", " ") + " rows"


def builtin_seed_tables() -> list[dict]:
    """The four tables this module writes, as SEED_TABLES entries.

    Built on each call from the row constants as they are now, so a caller
    (or a test) that swaps a constant sees it. Each list is the whole table.
    """
    policy_columns = ("policy_id", *_POLICY_VALUE_COLUMNS)
    return [
        {
            "name": "ref_icd10_cm",
            "ddl": ICD10_DDL,
            "columns": tuple(zip(ICD10_COLUMNS, _ICD10_TYPES)),
            "key_columns": ("code",),
            "owns_table": True,
            "rows": [(*row, "ICD-10-CM") for row in ICD10_ROWS],
        },
        {
            "name": "ref_cpt_hcpcs",
            "ddl": CPT_HCPCS_DDL,
            "columns": tuple(zip(CPT_HCPCS_COLUMNS, _CPT_HCPCS_TYPES)),
            "key_columns": ("code",),
            "owns_table": True,
            "rows": [(*row, "CPT/HCPCS") for row in CPT_HCPCS_ROWS],
        },
        {
            "name": "ref_carc",
            "ddl": CARC_DDL,
            "columns": tuple(zip(CARC_COLUMNS, _CARC_TYPES)),
            "key_columns": ("code",),
            "owns_table": True,
            "rows": [(*row, "CARC") for row in CARC_RULES],
        },
        {
            "name": "ref_payer_policy",
            "ddl": PAYER_POLICY_DDL,
            "columns": tuple(zip(policy_columns, _POLICY_TYPES)),
            "key_columns": ("policy_id",),
            "owns_table": True,
            "rows": [tuple(pol[c] for c in policy_columns) for pol in POLICIES],
        },
    ]


def _builtin_table(name: str) -> dict:
    (entry,) = [e for e in builtin_seed_tables() if e["name"] == name]
    return entry


def _registry() -> list[tuple[str, dict]]:
    """(source, entry) for every seeded table, in seeding order."""
    out = [("seed_reference_data", e) for e in builtin_seed_tables()]
    for module in SEED_CONTENT_MODULES:
        source = getattr(module, "__name__", repr(module))
        tables = getattr(module, "SEED_TABLES", None)
        if not isinstance(tables, (list, tuple)):
            raise SeedSourceError(f"{source} has no SEED_TABLES list")
        out.extend((source, entry) for entry in tables)
    owner: dict[str, str] = {}
    for source, entry in out:
        name = entry.get("name") if isinstance(entry, dict) else None
        if name in owner:
            raise SeedSourceError(
                f"{name} is claimed by both {owner[name]} and {source}: one writer "
                "per table"
            )
        owner[name] = source
    return out


def seed_tables() -> list[dict]:
    """Every SEED_TABLES entry the seed writes, in seeding order: the four
    built-ins, then each module in SEED_CONTENT_MODULES. Raises
    SeedSourceError if two entries claim one table."""
    return [entry for _source, entry in _registry()]


# =============================================================================
# Warehouse execution (mirrors scripts/create_semantic_layer.py)
# =============================================================================


def check_sql_str_round_trip(w, wh_id: str) -> None:
    """Stop the seed if this warehouse doesn't read sql_str's literals back.

    The unit tests check sql_str with sqlglot's Databricks parser. This is the
    same check on the engine the MERGEs run on: one SELECT of SQL_STR_PROBE, no
    commit, no retry. If it fails, the seed raises before the pending-changes
    check and every MERGE, so a misread literal is never written into the
    reference tables or compared against them.
    """
    rows = fetch_rows(
        w, wh_id, sql_str_probe_sql(), "check that sql_str round-trips here"
    )
    got = rows[0][0] if rows and rows[0] else None
    if got != SQL_STR_PROBE:
        raise RuntimeError(
            "sql_str does not round-trip on this warehouse: sent "
            f"{SQL_STR_PROBE!r}, got {got!r}. Nothing was merged."
        )


def seed_all(w, wh_id: str, catalog: str, schema: str) -> None:
    """Create and reconcile every registered table, after the literal check.

    Every entry is checked and its MERGE built first, so a bad row in the last
    table sends nothing at all, not even the probe. Then, in registry order:
    the four built-in tables as before (ref_payer_policy through
    seed_payer_policy, which skips an unchanged MERGE), then each content
    module's tables, each one's DDL followed by its MERGE.
    """
    fmt = dict(catalog=catalog, schema=schema)
    plan = []
    for entry in seed_tables():
        table = prepare_seed_table(entry)
        plan.append((table, table.ddl.format(**fmt), merge_sql(table, catalog, schema)))
    check_sql_str_round_trip(w, wh_id)
    for table, ddl, merge in plan:
        if table.name == "ref_payer_policy":
            seed_payer_policy(w, wh_id, catalog, schema)
            continue
        noun = _merge_noun(table.name)
        execute(w, wh_id, ddl, f"CREATE IF NOT EXISTS {table.name}")
        execute(
            w, wh_id, merge, f"MERGE {len(table.rows)} {noun} (writes only changes)"
        )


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
    args = ap.parse_args()

    if not args.catalog:
        sys.exit("error: --catalog is required (or set BUNDLE_VAR_catalog)")

    from databricks.sdk import WorkspaceClient

    w = WorkspaceClient()
    wh_id = find_warehouse_id(w, args.warehouse_name)
    print(
        f"Seeding code-set reference tables in {args.catalog}.{args.schema} "
        f"via warehouse {args.warehouse_name!r} ({wh_id})"
    )

    seed_all(w, wh_id, args.catalog, args.schema)

    print("\nDone.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
