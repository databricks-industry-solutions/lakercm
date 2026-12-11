"""Offline RESOLUTION and EXECUTION tests for the pipeline SQL and its consumers.

Two layers, because each catches bugs the other cannot:

1. **Column resolution (sqlglot qualifier).** Every documents-pipeline dataset is
   qualified in dependency order, each schema DERIVED from its upstream's own
   select list, so only true externals (the seeded reference tables) are
   declared. Then every CONSUMER is resolved against its PRODUCER: the secure
   view against gold_claim_codes, the listing TVF against the secure view, the
   metric-view expressions against gold_claim_codes, and every Genie column
   config against the object it describes. This layer exists because an
   unresolved-column bug (`icd.code = c.code`, a select alias an ON clause
   cannot see) survived two code reviews in silver_validate_codes — it would
   have failed pipeline analysis on first deploy.

2. **Execution (sqlglot -> DuckDB).** The REAL pipeline SQL is transpiled and run
   on fixture rows, so the tests assert ANSWERS, not just shapes: undotted ICD-10
   normalization, ZIP-code exclusion, name-ranked attribute plucking, CARC
   coding, and the certified KPI arithmetic. Several review findings were logic
   bugs of exactly this kind (payer plucked as 'PO Box 981106'), reproduced by
   executing the SQL here before being fixed.

Caveat, stated plainly: DuckDB is not Spark. Transpilation covers the constructs
these files use (verified by the results below), and every regex stays in the
subset Java and RE2 interpret identically — but a clean run here is strong
evidence, not proof, of identical Spark behavior. A real deploy remains the final
check.

Skips cleanly without sqlglot / duckdb / pyyaml. Run from the repo root:
    python3 -m unittest scripts.tests.test_pipeline_sql_execution
"""

from __future__ import annotations

import importlib.util
import re
import sys
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
SCRIPTS = REPO / "scripts"
TESTS = Path(__file__).resolve().parent
# scripts/ for the modules under test; scripts/tests/ for test_semantic_layer_kpis,
# whose import helper loads create_semantic_layer without leaking SDK stubs.
for _p in (SCRIPTS, TESTS):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))


def _have(*mods: str) -> bool:
    return all(importlib.util.find_spec(m) is not None for m in mods)


_HAVE_SQLGLOT = _have("sqlglot", "yaml")
_HAVE_DUCKDB = _HAVE_SQLGLOT and _have("duckdb")

# Documents pipeline, in dependency order.
_DOCUMENTS_PIPELINE = [
    ("bronze", "bronze_doc_parsed"),
    ("silver", "silver_classify_label"),
    ("silver", "silver_extract_identifiers"),
    ("silver", "silver_validate_codes"),
    ("silver", "silver_uncaptured_codes"),
    ("gold", "gold_extraction_labels"),
    ("gold", "gold_claim_codes"),
]


def _read(path: Path) -> str:
    with open(path, encoding="utf-8") as fh:
        return fh.read()


def _query_body(sql: str) -> str:
    """The query after a DLT `CREATE OR REFRESH ... AS`, with DLT-only syntax removed."""
    sql = re.sub(r"--[^\n]*", "", sql)
    m = re.search(r"\bAS\s*\n\s*(WITH|SELECT)\b", sql)
    q = sql[m.start(1) :]
    q = re.sub(r"\$\{ref_catalog\}\.\$\{ref_schema\}\.", "", q)
    q = re.sub(r"\$\{auto_verdict_threshold\}", "0.92", q)
    # A ${config} var used in ARITHMETIC needs its own numeric substitution here,
    # BEFORE the generic fallback below rewrites it to the string 'placeholder' --
    # which DuckDB either errors on or silently coerces, and in the coercing case
    # the blend these tests pin is not the blend that ships.
    q = re.sub(r"\$\{classify_confidence_ceiling\}", "0.80", q)
    # Quoted refs ('${path}') already sit inside a literal; bare ones need quotes.
    q = re.sub(r"'\$\{\w+\}'", "'placeholder'", q)
    q = re.sub(r"\$\{\w+\}", "'placeholder'", q)
    q = re.sub(r"STREAM\s*\(\s*(\w+)\s*\)", r"\1", q)
    # Read options on a TABLE stream: FROM STREAM(t) WITH (maxFilesPerTrigger = 1).
    # Verified live 2026-09-30 by a validate-only pipeline update that BOTH the
    # bare `STREAM t WITH (...)` and the function `STREAM(t) WITH (...)` compile
    # on Databricks -- and verified locally that sqlglot 30.18.0 parses NEITHER.
    # So this is stripped, not rewritten. It is safe to strip because a read
    # option bounds how much data arrives per micro-batch and never which rows
    # come out, so removing it cannot change an ANSWER these tests assert.
    # Their PRESENCE is asserted by test_pipeline_sql.py, deliberately not here.
    # The option names are enumerated rather than matched as `[^)]*` so an
    # undocumented option fails loudly instead of being silently discarded.
    q = re.sub(
        r"\bWITH\s*\(\s*(?:maxFilesPerTrigger|maxBytesPerTrigger|startingVersion"
        r"|startingTimestamp|readChangeFeed|withEventTimeOrder|skipChangeCommits)"
        r"\b[^)]*\)",
        "",
        q,
        flags=re.I,
    )
    return re.sub(r"STREAM\s+read_files", "read_files", q)


def _dataset_sql(layer: str, name: str) -> str:
    return _query_body(_read(REPO / "pipelines" / layer / f"{name}.sql"))


def _ref_schema() -> dict[str, dict[str, str]]:
    """Seeded reference tables — the only true externals the pipeline reads."""
    s = "string"
    return {
        "ref_icd10_cm": dict.fromkeys(
            ["code", "description", "category", "is_billable", "code_system"], s
        ),
        "ref_cpt_hcpcs": dict.fromkeys(
            ["code", "description", "code_type", "category", "code_system"], s
        ),
        "ref_carc": dict.fromkeys(
            [
                "code",
                "description",
                "denial_category",
                "match_pattern",
                "match_priority",
                "code_system",
            ],
            s,
        ),
    }


def _derive_documents_schema() -> dict[str, dict[str, str]]:
    """Qualify every documents-pipeline dataset in order; return all schemas.

    Raises (with the dataset name) on the first unresolved column.
    """
    import sqlglot
    from sqlglot.optimizer.qualify import qualify

    schema = _ref_schema()
    for layer, name in _DOCUMENTS_PIPELINE:
        q = _dataset_sql(layer, name)
        expr = sqlglot.parse_one(q, dialect="databricks")
        if name == "bronze_doc_parsed":
            # FROM read_files(...) is an untyped TVF: take its select-list names.
            schema[name] = dict.fromkeys(expr.named_selects, "string")
            continue
        try:
            expr = qualify(
                expr,
                schema=schema,
                dialect="databricks",
                validate_qualify_columns=True,
            )
        except Exception as e:  # noqa: BLE001
            raise AssertionError(f"{name}: {type(e).__name__}: {e}") from e
        schema[name] = dict.fromkeys(expr.named_selects, "string")
    return schema


def _unqualify(sql: str) -> str:
    """Strip the {catalog}.{schema}. prefix from tables and UDF calls."""
    return sql.replace("cat.sch.", "")


def _qualify_query(sql: str, schema: dict) -> list[str]:
    import sqlglot
    from sqlglot.optimizer.qualify import qualify

    expr = qualify(
        sqlglot.parse_one(sql, dialect="databricks"),
        schema=schema,
        dialect="databricks",
        validate_qualify_columns=True,
    )
    return list(expr.named_selects)


# =============================================================================
# 1. Column resolution
# =============================================================================


@unittest.skipUnless(_HAVE_SQLGLOT, "sqlglot / pyyaml not installed")
class TestColumnResolution(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import create_governance_layer as gov

        cls.gov = gov
        cls.schema = _derive_documents_schema()
        # Secure view columns, derived by qualifying the view against the table.
        view_sql = gov.GOLD_CLAIM_CODES_SECURE_DDL.format(
            catalog="cat", schema="sch", phi_group="g"
        )
        view_select = _unqualify(view_sql[view_sql.index("AS SELECT") + 3 :])
        cls.secure_view_cols = _qualify_query(view_select, cls.schema)
        cls.schema["gold_claim_codes_secure"] = dict.fromkeys(
            cls.secure_view_cols, "string"
        )

    def test_documents_pipeline_qualifies_in_dependency_order(self):
        for _layer, name in _DOCUMENTS_PIPELINE:
            self.assertIn(name, self.schema, f"{name} was not derived")
        self.assertIn("denial_category", self.schema["gold_claim_codes"])

    def test_semantic_layer_pins_every_gold_claim_codes_column(self):
        # create_semantic_layer skips the deploy-time documents-pipeline run when
        # the live table already has these columns. A stale list either skips a
        # run the new views need or forces one that pushes the backlog through
        # ai_parse_document (fourth review).
        import test_semantic_layer_kpis

        self.assertEqual(
            set(test_semantic_layer_kpis.sl.GOLD_CLAIM_CODES_COLUMNS),
            set(self.schema["gold_claim_codes"]),
        )

    def test_checker_is_discriminating(self):
        # Guard the guard: the exact bug class this layer exists for — joining
        # on a select-list alias — must be rejected, or every other test here
        # could be passing vacuously.
        bad = (
            "SELECT c.raw AS code FROM (SELECT raw FROM t) c "
            "JOIN r ON r.code = c.code"
        )
        with self.assertRaises(Exception):
            _qualify_query(bad, {"t": {"raw": "string"}, "r": {"code": "string"}})

    def test_secure_view_resolves_and_keeps_the_denial_coding(self):
        for col in ("denial_category", "denial_carc_code", "patient_mrn", "claim_id"):
            self.assertIn(col, self.secure_view_cols)

    def test_invalid_code_detail_tvf_resolves_against_the_secure_view(self):
        ddl = self.gov.INVALID_CODE_DETAIL_DDL.format(
            catalog="cat", schema="sch", phi_group="g"
        )
        body = _unqualify(ddl[ddl.index("\nRETURN\n") + len("\nRETURN\n") :])
        body = re.sub(r"--[^\n]*", "", body).replace("max_rows", "100")
        cols = _qualify_query(body, self.schema)
        self.assertIn("document_name", cols)

    def test_coding_quality_by_payer_tvf_resolves(self):
        import test_semantic_layer_kpis  # noqa: F401 — imports the module safely

        sl = test_semantic_layer_kpis.sl
        ddl = sl.CODING_QUALITY_BY_PAYER_DDL.format(catalog="cat", schema="sch")
        body = _unqualify(ddl[ddl.index("\nRETURN\n") + len("\nRETURN\n") :])
        body = re.sub(r"\b(start_date|end_date)\b", "NULL", body)
        self.assertIn("clean_claim_rate_pct", _qualify_query(body, self.schema))

    def test_metric_view_expressions_resolve_against_gold_claim_codes(self):
        for name, expr in self._metric_exprs().items():
            with self.subTest(member=name):
                _qualify_query(f"SELECT {expr} AS v FROM gold_claim_codes", self.schema)

    def test_genie_column_configs_name_real_columns(self):
        import genie_space_content as g

        metric_members = set(self._metric_exprs())
        known = {
            "gold_claim_codes_secure": set(self.secure_view_cols),
            "claims_coding_metrics": metric_members,
        }
        for table in g.SPACE_CONTENT["data_sources"]["tables"]:
            short = table["identifier"].rsplit(".", 1)[-1]
            if short not in known:
                continue  # pre-existing sources, owned elsewhere
            for cfg in table.get("column_configs", []):
                self.assertIn(
                    cfg["column_name"],
                    known[short],
                    f"Genie config on {short} names a column that does not exist",
                )

    def test_genie_reads_the_secure_view_not_the_base_table(self):
        import genie_space_content as g

        shorts = {
            t["identifier"].rsplit(".", 1)[-1]
            for t in g.SPACE_CONTENT["data_sources"]["tables"]
        }
        self.assertIn("gold_claim_codes_secure", shorts)
        self.assertNotIn("gold_claim_codes", shorts)

    @staticmethod
    def _metric_exprs() -> dict[str, str]:
        import yaml

        import test_semantic_layer_kpis

        ddl = test_semantic_layer_kpis.sl.CLAIMS_CODING_METRICS_DDL.format(
            catalog="cat", schema="sch"
        )
        doc = yaml.safe_load(re.search(r"\$\$(.*)\$\$", ddl, re.S).group(1))
        return {m["name"]: m["expr"] for m in doc["fields"] + doc["measures"]}


# =============================================================================
# 2. Execution
# =============================================================================


def _ident(name: str, value: str) -> str:
    return f"{{'name': '{name}', 'value': '{value}', 'confidence': 0.9}}"


def _run_dataset(con, layer: str, name: str) -> dict:
    """Transpile one pipeline dataset to DuckDB, create it, return rows by key."""
    import sqlglot

    q = sqlglot.transpile(_dataset_sql(layer, name), read="databricks", write="duckdb")[
        0
    ]
    con.execute(f"CREATE TABLE {name} AS {q}")
    cur = con.execute(f"SELECT * FROM {name}")
    cols = [c[0] for c in cur.description]
    return {r[0]: dict(zip(cols, r)) for r in cur.fetchall()}


def _seed_reference(con) -> None:
    """The three seeded reference tables, from the same constants the deploy uses."""
    import denial_code_content as dc
    import seed_reference_data as seed

    con.execute(
        "CREATE TABLE ref_icd10_cm (code VARCHAR, description VARCHAR, "
        "category VARCHAR, is_billable BOOLEAN, code_system VARCHAR)"
    )
    con.executemany(
        "INSERT INTO ref_icd10_cm VALUES (?, ?, ?, ?, 'ICD-10-CM')",
        [list(r) for r in seed.ICD10_ROWS],
    )
    con.execute(
        "CREATE TABLE ref_cpt_hcpcs (code VARCHAR, description VARCHAR, "
        "code_type VARCHAR, category VARCHAR, code_system VARCHAR)"
    )
    con.executemany(
        "INSERT INTO ref_cpt_hcpcs VALUES (?, ?, ?, ?, 'CPT/HCPCS')",
        [list(r) for r in seed.CPT_HCPCS_ROWS],
    )
    con.execute(
        "CREATE TABLE ref_carc (code VARCHAR, description VARCHAR, "
        "denial_category VARCHAR, match_pattern VARCHAR, "
        "match_priority INTEGER, code_system VARCHAR)"
    )
    con.executemany(
        "INSERT INTO ref_carc VALUES (?, ?, ?, ?, ?, 'CARC')",
        [list(r) for r in dc.CARC_RULES],
    )


def _execute_documents_pipeline(docs: dict[str, list[str]]):
    """Seed the reference tables, load `docs` as extracted identifiers, and run the
    REAL silver_validate_codes + gold_claim_codes SQL in a fresh DuckDB.

    Returns (connection, silver rows by document, gold rows by document). Each
    test class gets its own database, so a new fixture set cannot move another
    class's pinned KPI arithmetic.
    """
    import duckdb

    con = duckdb.connect()
    _seed_reference(con)
    rows = ",\n".join(
        f"('{d}', '{d}.pdf', 'u@x.org', [{', '.join(ids)}])" for d, ids in docs.items()
    )
    con.execute(
        "CREATE TABLE silver_extract_identifiers AS SELECT * FROM (VALUES "
        f"{rows}) t(document_path, document_name, user_email, identifiers)"
    )
    gold_rows = ",\n".join(
        f"('{d}', '{d}.pdf', 'u@x.org', 'denial_management', [{', '.join(ids)}],"
        " NULL, 0.95, TIMESTAMP '2026-09-01 00:00:00', TRUE)"
        for d, ids in docs.items()
    )
    con.execute(
        "CREATE TABLE gold_extraction_labels AS SELECT * FROM (VALUES "
        f"{gold_rows}) t(document_path, document_name, user_email, label, "
        "identifiers, elements, confidence_score, extracted_at, is_automated)"
    )
    return (
        con,
        _run_dataset(con, "silver", "silver_validate_codes"),
        _run_dataset(con, "gold", "gold_claim_codes"),
    )


def _execute_through_gold(docs: dict[str, tuple[str, list[str], float]]):
    """Like _execute_documents_pipeline, but gold_extraction_labels is the REAL
    SQL too, so routing is exercised: silver_validate_codes, then
    gold_extraction_labels (which reads the code check), then gold_claim_codes.

    `docs` maps a document to (label, identifiers, confidence). The confidence is
    either one number standing in for all four signals the gold blend reads, or a
    tuple to set them apart — (extract, parse, completeness), which is how the
    all-zero extraction case is reproduced, or the full
    (extract, parse, completeness, classify).

    A 3-tuple leaves classify_confidence NULL, which is exactly the shape of a row
    classified before ai_classify v2.1 — so every pre-existing fixture doubles as
    the regression guard that such a row still scores the way it always did.

    Returns (connection, code check rows, gold_extraction_labels rows,
    gold_claim_codes rows), each by document.
    """
    import duckdb

    def signals(conf):
        if not isinstance(conf, tuple):
            return (conf, conf, conf, conf)
        return conf if len(conf) == 4 else (*conf, None)

    def sql_number(value):
        return "NULL" if value is None else repr(float(value))

    con = duckdb.connect()
    _seed_reference(con)
    rows = ",\n".join(
        f"('{d}', '{d}.pdf', 'u@x.org', NULL, [{', '.join(ids)}], NULL, "
        # The first three signals only; classify lives on silver_classify_label.
        + ", ".join(sql_number(v) for v in signals(conf)[:3])
        + ", TIMESTAMP '2026-09-25 04:59:00')"
        for d, (_label, ids, conf) in docs.items()
    )
    con.execute(
        "CREATE TABLE silver_extract_identifiers AS SELECT * FROM (VALUES "
        f"{rows}) t(document_path, document_name, user_email, page_images, "
        "identifiers, elements, extract_confidence_mean, parse_confidence_mean, "
        "completeness_score, extracted_at)"
    )
    # Explicit CASTs: a fixture set whose every document leaves classify NULL
    # makes the column all-NULL, and DuckDB types an all-NULL VALUES column such
    # that `classify_confidence / 0.80` is at best fragile.
    labels = ",\n".join(
        f"('{d}', '{label}', CAST({sql_number(signals(conf)[3])} AS DOUBLE), "
        + (
            "CAST(NULL AS VARCHAR))"
            if signals(conf)[3] is None
            else f"CAST('{label} rationale' AS VARCHAR))"
        )
        for d, (label, _i, conf) in docs.items()
    )
    con.execute(
        "CREATE TABLE silver_classify_label AS SELECT * FROM (VALUES "
        f"{labels}) t(document_path, label, classify_confidence, classify_rationale)"
    )
    return (
        con,
        _run_dataset(con, "silver", "silver_validate_codes"),
        _run_dataset(con, "gold", "gold_extraction_labels"),
        _run_dataset(con, "gold", "gold_claim_codes"),
    )


@unittest.skipUnless(_HAVE_DUCKDB, "sqlglot / duckdb / pyyaml not installed")
class TestPipelineExecution(unittest.TestCase):
    """Run the real pipeline SQL on fixtures and assert the answers."""

    @classmethod
    def setUpClass(cls):
        # doc_a: clean claim (undotted ICD, 4-char ICD, CPT, HCPCS) + a ZIP code
        #        and a vitamin-B12 lab value that must NOT be read as codes.
        # doc_b: a non-billable parent code (undotted M545 -> M54.5) + an
        #        invalid CPT; explicit CARC denial.
        # doc_c: no codes at all; an uncodeable denial reason.
        docs = {
            "doc_a": [
                _ident("diagnosis_code", "M5450"),
                _ident("diagnosis_code_2", "E119"),
                _ident("procedure_code", "99213"),
                _ident("drug_code", "J3420"),
                _ident("zip_code", "60601"),
                _ident("lab_item", "B12"),
                _ident("payer_name", "Kestrel"),
                _ident("payer_address", "PO Box 981106"),
                _ident("payer_phone", "800-555-0100"),
                _ident("total_charge", "1,200.00"),
                _ident("balance_due", "300.00"),
                _ident("claim_number", "CLM-1"),
                _ident("auth_status", "Approved"),
                # third review: DIAGNOSTIC procedure fields are not diagnosis
                # fields — a CPT and a HCPCS code that must stay procedures.
                _ident("diagnostic_procedure_code", "93000"),
                _ident("diagnostic_service_code", "G0439"),
            ],
            "doc_b": [
                _ident("diagnosis_code", "M545"),
                _ident("procedure_code", "99999"),
                _ident("insurer", "Solvara"),
                _ident("denial_reason", "CO-197 prior authorization missing"),
                _ident("auth_status", "not approved"),
            ],
            "doc_c": [
                _ident("insurer_address", "1 Main St"),
                _ident("denial_reason", "Reviewer note: see attached letter"),
            ],
            # third review: separate code and text fields. The reason TEXT must
            # survive as denial_reason, and the code field must still drive CARC.
            "doc_d": [
                _ident("denial_code", "CO-50"),
                _ident("denial_reason", "Not medically necessary per policy"),
            ],
        }
        cls.con, cls.codes, cls.gold = _execute_documents_pipeline(docs)

    # --- silver_validate_codes ------------------------------------------------
    def _code(self, doc, raw):
        # Look up by the ORIGINAL extracted value. Falls back to `code` when the
        # struct has no raw_code (older SQL), so a regression surfaces as a clean
        # assertion failure rather than a KeyError.
        for c in self.codes.get(doc, {}).get("validated_codes") or []:
            if c.get("raw_code", c.get("code")) == raw:
                return c
        return None

    def test_undotted_icd10_is_normalized_and_valid(self):
        c = self._code("doc_a", "M5450")
        self.assertIsNotNone(c, "undotted M5450 was not classified")
        self.assertEqual(
            (c["code"], c["code_system"], c["code_valid"]),
            ("M54.50", "ICD-10-CM", True),
        )

    def test_four_char_icd10_is_not_silently_dropped(self):
        c = self._code("doc_a", "E119")
        self.assertIsNotNone(c, "E119 was dropped")
        self.assertEqual((c["code"], c["code_valid"]), ("E11.9", True))

    def test_zip_code_is_not_read_as_cpt(self):
        self.assertIsNone(self._code("doc_a", "60601"))

    def test_bare_lab_value_is_not_read_as_a_diagnosis(self):
        self.assertIsNone(self._code("doc_a", "B12"))

    def test_hcpcs_in_a_drug_field_is_valid(self):
        c = self._code("doc_a", "J3420")
        self.assertEqual((c["code_system"], c["code_valid"]), ("CPT/HCPCS", True))

    def test_clean_document_counts(self):
        # M5450, E119, 99213, J3420 + the two diagnostic-procedure codes.
        r = self.codes["doc_a"]
        self.assertEqual(
            (r["codes_total"], r["codes_valid"], r["codes_invalid"]), (6, 6, 0)
        )

    def test_diagnostic_procedure_fields_stay_procedures(self):
        # 'diagnostic_*' is a procedure field, not a diagnosis field: the CPT code
        # must not be dropped and the HCPCS code must not be read as ICD-10.
        cpt = self._code("doc_a", "93000")
        self.assertIsNotNone(cpt, "CPT in diagnostic_procedure_code was dropped")
        self.assertEqual((cpt["code_system"], cpt["code_valid"]), ("CPT/HCPCS", True))
        hcpcs = self._code("doc_a", "G0439")
        self.assertEqual(
            (hcpcs["code_system"], hcpcs["code"], hcpcs["code_valid"]),
            ("CPT/HCPCS", "G0439", True),
            "HCPCS in diagnostic_service_code was misread as ICD-10",
        )

    def test_non_billable_parent_and_invalid_code_counted(self):
        r = self.codes["doc_b"]
        self.assertEqual(r["codes_non_billable"], 1)  # M545 -> M54.5
        self.assertEqual(r["codes_invalid"], 1)  # 99999
        self.assertTrue(r["has_invalid_code"])

    def test_document_without_codes_has_no_row(self):
        self.assertNotIn("doc_c", self.codes)

    # --- gold_claim_codes -----------------------------------------------------
    def test_payer_is_the_name_field_not_the_address(self):
        self.assertEqual(self.gold["doc_a"]["payer"], "Kestrel")
        self.assertEqual(self.gold["doc_b"]["payer"], "Solvara")
        # an address is never a payer, even when it is the only candidate
        self.assertIsNone(self.gold["doc_c"]["payer"])

    def test_billed_amount_is_the_charge_not_the_balance(self):
        self.assertEqual(self.gold["doc_a"]["billed_amount"], 1200.0)

    def test_claim_id_and_lowercased_auth_status(self):
        self.assertEqual(self.gold["doc_a"]["claim_id"], "CLM-1")
        self.assertEqual(self.gold["doc_a"]["auth_status"], "approved")

    def test_explicit_carc_is_coded(self):
        g = self.gold["doc_b"]
        self.assertEqual(
            (g["denial_carc_code"], g["denial_category"], g["denial_coding_method"]),
            ("197", "authorization", "explicit_code"),
        )

    def test_separate_code_field_keeps_the_reason_text_and_drives_carc(self):
        g = self.gold["doc_d"]
        self.assertEqual(g["denial_reason"], "Not medically necessary per policy")
        self.assertEqual(
            (g["denial_carc_code"], g["denial_category"], g["denial_coding_method"]),
            ("50", "medical_necessity", "explicit_code"),
        )

    def test_uncodeable_denial_is_other_and_no_denial_is_null(self):
        self.assertEqual(self.gold["doc_c"]["denial_category"], "other")
        self.assertIsNone(self.gold["doc_c"]["denial_carc_code"])
        self.assertIsNone(self.gold["doc_a"]["denial_category"])

    def test_clean_claim_flags(self):
        self.assertIs(self.gold["doc_a"]["is_clean_claim"], True)
        self.assertIs(self.gold["doc_b"]["is_clean_claim"], False)
        # NULL, not FALSE, for a document with no codes — so rates exclude it.
        self.assertIsNone(self.gold["doc_c"]["is_clean_claim"])
        self.assertEqual(self.gold["doc_c"]["codes_total"], 0)

    # --- certified KPI arithmetic --------------------------------------------
    def _measure(self, name):
        import sqlglot

        expr = TestColumnResolution._metric_exprs()[name]
        q = sqlglot.transpile(
            f"SELECT {expr} AS v FROM gold_claim_codes",
            read="databricks",
            write="duckdb",
        )[0]
        return self.con.execute(q).fetchone()[0]

    def test_kpis_compute_the_expected_values(self):
        # Coded docs = a, b.  Clean: a.  Invalid: b.  Non-billable: b.
        # Auth statuses: a 'approved', b 'not approved' -> 1 of 2 approvals.
        # Denial reasons: b (authorization), c (other), d (medical_necessity)
        #   -> 2 of 3 coded (66.7).
        expected = {
            "coded_document_count": 2,
            "clean_claim_rate_pct": 50.0,
            "invalid_code_rate_pct": 50.0,
            "non_billable_rate_pct": 50.0,
            "prior_auth_approval_rate_pct": 50.0,
            "denial_reason_count": 3,
            "denial_coding_rate_pct": 66.7,
        }
        for name, want in expected.items():
            with self.subTest(measure=name):
                self.assertEqual(float(self._measure(name)), float(want))


@unittest.skipUnless(_HAVE_DUCKDB, "sqlglot / duckdb / pyyaml not installed")
class TestFieldPrecisionExecution(unittest.TestCase):
    """Field-name and value-shape precision, run through the real SQL (fifth review).

    Its own fixture set, so these cases cannot move TestPipelineExecution's
    pinned KPI values.
    """

    @classmethod
    def setUpClass(cls):
        docs = {
            # Modifiers are routine on billed lines; a prior-auth PROCEDURE field
            # and a planned procedure are procedure codes, not identifiers.
            "doc_mod": [
                _ident("procedure_code", "99213-25"),
                _ident("procedure_code_2", "J3420 JW"),
                _ident("planned_procedure_code", "99214"),
                _ident("prior_auth_procedure_code", "72148"),
                # An authorization NUMBER in a code-ish field stays excluded.
                _ident("prior_auth_code", "12345"),
            ],
            # Seventh review: 'claim' / 'group' as bare substrings dropped real
            # procedure fields; only a claim or group IDENTIFIER is excluded.
            "doc_claimfields": [
                _ident("claim_line_procedure_code", "36415"),
                _ident("claim_cpt_code", "80053"),
                _ident("group_code", "54321"),
                _ident("claim_number_code", "67890"),
            ],
            # Ninth review: several codes in one value were all dropped, and a
            # payer, facility or provider id in a *_code field read as CPT.
            "doc_multi": [
                _ident("procedure_codes", "99213, 36415"),
                _ident("diagnosis_codes", "M54.50; I10"),
                _ident("diagnosis_notes", "Vitamin B12 deficiency, stable"),
                _ident("procedure_description", "Office visit, est. patient"),
            ],
            "doc_ids": [
                _ident("payer_code", "60054"),
                _ident("facility_code", "12345"),
                _ident("provider_code", "J1234"),
                _ident("billing_code", "99214"),
            ],
            # Eighth review: the U range was excluded as "reserved", which
            # dropped COVID-19 (U07.1) and post-COVID condition (U09.9).
            "doc_covid": [
                _ident("diagnosis_code", "U07.1"),
                _ident("diagnosis_code_2", "U099"),
            ],
            # Substring look-alikes must not be plucked, and a bare CARC in the
            # dedicated code field is an explicit code.
            "doc_attr": [
                _ident("claim_notes", "Pt called re: balance"),
                _ident("carcinoma_stage", "Stage II"),
                _ident("member_identity_verified", "yes"),
                _ident("reason_code", "197"),
                _ident("denial_reason", "Denied per payer review"),
            ],
        }
        cls.con, cls.codes, cls.gold = _execute_documents_pipeline(docs)

    def _codes(self, doc):
        return {
            c["raw_code"]: c
            for c in self.codes.get(doc, {}).get("validated_codes") or []
        }

    def test_modifiers_are_stripped_and_the_base_code_validated(self):
        codes = self._codes("doc_mod")
        for raw in ("99213-25", "J3420 JW"):
            self.assertIn(raw, codes, f"code with a modifier was dropped: {raw}")
        self.assertEqual(
            (codes["99213-25"]["code"], codes["99213-25"]["code_valid"]),
            ("99213", True),
        )
        self.assertEqual(
            (codes["J3420 JW"]["code"], codes["J3420 JW"]["code_valid"]),
            ("J3420", True),
        )

    def test_planned_and_prior_auth_procedure_fields_are_procedures(self):
        codes = self._codes("doc_mod")
        self.assertIn("99214", codes, "planned_procedure_code was dropped")
        self.assertIn("72148", codes, "prior_auth_procedure_code was dropped")

    def test_claim_and_group_procedure_fields_are_procedures(self):
        codes = self._codes("doc_claimfields")
        for raw in ("36415", "80053"):
            self.assertIn(raw, codes, f"procedure code {raw} was dropped")
            self.assertTrue(codes[raw]["code_valid"], raw)

    def test_claim_and_group_identifiers_are_still_excluded(self):
        codes = self._codes("doc_claimfields")
        self.assertNotIn("54321", codes, "group_code read as a procedure")
        self.assertNotIn("67890", codes, "claim_number_code read as a procedure")

    def test_an_authorization_number_is_still_not_a_procedure(self):
        self.assertNotIn("12345", self._codes("doc_mod"))

    def test_each_code_in_a_list_value_is_validated(self):
        codes = self._codes("doc_multi")
        for raw, system in (
            ("99213", "CPT/HCPCS"),
            ("36415", "CPT/HCPCS"),
            ("M54.50", "ICD-10-CM"),
            ("I10", "ICD-10-CM"),
        ):
            self.assertIn(raw, codes, f"{raw} in a list value was dropped")
            self.assertEqual(
                (codes[raw]["code_system"], codes[raw]["code_valid"]), (system, True)
            )
        # Descriptions split into words-with-commas stay prose: no B12.
        self.assertEqual(self.codes["doc_multi"]["codes_total"], 4)

    def test_payer_facility_and_provider_ids_are_not_procedure_codes(self):
        codes = self._codes("doc_ids")
        for raw in ("60054", "12345", "J1234"):
            self.assertNotIn(raw, codes, f"identifier {raw} read as a procedure code")
        self.assertTrue(codes["99214"]["code_valid"], "billing_code was dropped")
        self.assertIs(self.gold["doc_ids"]["is_clean_claim"], True)

    def test_covid_diagnosis_codes_are_validated_not_dropped(self):
        codes = self._codes("doc_covid")
        for raw, code in (("U07.1", "U07.1"), ("U099", "U09.9")):
            self.assertIn(raw, codes, f"{raw} was dropped")
            self.assertEqual(
                (
                    codes[raw]["code"],
                    codes[raw]["code_system"],
                    codes[raw]["code_valid"],
                ),
                (code, "ICD-10-CM", True),
            )
        self.assertIs(self.gold["doc_covid"]["is_clean_claim"], True)

    def test_substring_lookalike_fields_are_not_plucked(self):
        g = self.gold["doc_attr"]
        self.assertIsNone(g["claim_id"], "claim_notes text became the claim id")
        self.assertIsNone(g["patient_mrn"], "member_identity_verified became an MRN")

    def test_bare_carc_in_the_code_field_is_explicit(self):
        g = self.gold["doc_attr"]
        self.assertEqual(
            (g["denial_carc_code"], g["denial_category"], g["denial_coding_method"]),
            ("197", "authorization", "explicit_code"),
        )


@unittest.skipUnless(_HAVE_DUCKDB, "sqlglot / duckdb / pyyaml not installed")
class TestFirstSyntheticBatchExecution(unittest.TestCase):
    """The fields ai_extract returned for the first synthetic batch (seed
    20280318, 2026-09-25), run through the real SQL from the code check to gold.

    That batch found three faults: a code written 'code — description' was never
    checked (9 of 18 codes, including the planted non-billable M54.5), the
    truncated CPT code 9921 was skipped, and the 'Denial reason' heading hid the
    denial's CARC. All six documents also auto-verified, because routing looked
    at confidence alone.
    """

    @classmethod
    def setUpClass(cls):
        docs = {
            # Progress note with a truncated visit code (the planted problem).
            "note_1": (
                "clinical_notes",
                [
                    _ident(
                        "row_8_diagnosis_codes",
                        "G43.909 — Migraine, unspecified, not intractable\n"
                        "M17.11 — Unilateral primary osteoarthritis, right knee",
                    ),
                    _ident(
                        "row_9_procedure_codes",
                        "9921 — Office/outpatient visit, established patient",
                    ),
                    _ident("row_3_member_id", "KES478225685"),
                    _ident("row_4_payer", "Kestrel"),
                    # Prose mentions of the same codes are not code fields.
                    _ident(
                        "assessment_content",
                        "Dr. Adam Kim saw Mr. Terry today for an established"
                        " patient office visit (9921).",
                    ),
                    _ident(
                        "plans_list",
                        "• Migraine, unspecified, not intractable (G43.909). His"
                        " pattern is stable and long-standin",
                    ),
                    _ident("page_footer_demo", "Synthetic document generated"),
                ],
                1.0,
            ),
            # EOB with no member ID (the planted problem).
            "eob_2": (
                "explanation_of_benefits",
                [
                    _ident("diagnosis_code_1", "R07.9 — Chest pain, unspecified"),
                    _ident(
                        "diagnosis_code_2",
                        "M17.11 — Unilateral primary osteoarthritis, right knee",
                    ),
                    _ident(
                        "procedure_code",
                        "99283 — Emergency department visit, moderate complexity",
                    ),
                    _ident("payer", "Oakhollow"),
                    _ident("title", "Oakhollow Health Plan"),
                    # A heading that merely mentions members is not a member ID.
                    _ident("section_header_member_notes", "Member notes"),
                    _ident("patient_name", "Jesse Mitchell"),
                ],
                1.0,
            ),
            # Denial with a non-billable code (the planted problem).
            "denial_3": (
                "denial_management",
                [
                    _ident(
                        "row_9_diagnosis_codes",
                        "M54.5 — Low back pain (parent code, not billable)",
                    ),
                    _ident(
                        "row_10_procedure_codes",
                        "72148 — MRI of the lumbar spine without contrast",
                    ),
                    _ident(
                        "row_12_denial_reason",
                        "CARC 204: Service not covered under the current benefit plan",
                    ),
                    _ident("section_header_denial_reason", "Denial reason"),
                    _ident("row_3_member_id", "VER679304357"),
                    _ident("row_4_payer", "Veridane"),
                    _ident("page_header", "Veridane Health Plan"),
                ],
                1.0,
            ),
            # Clean referral: two codes with descriptions in ONE value.
            "referral_4": (
                "referral_workqueue",
                [
                    _ident(
                        "diagnosis_codes",
                        "Z00.00 — Encounter for general adult exam without"
                        " abnormal findings E78.5 — Hyperlipidemia, unspecified",
                    ),
                    _ident(
                        "procedure_codes",
                        "99214 — Office/outpatient visit, established patient,"
                        " moderate complexity",
                    ),
                    _ident("condition_code", "E78.5"),
                    _ident("exam_code", "Z00.00"),
                    _ident("member_id", "SOL800694342"),
                    _ident("payer", "Solvara"),
                ],
                1.0,
            ),
            # Clean too, but not confident: confidence still routes on its own.
            "unsure_5": (
                "referral_workqueue",
                [
                    _ident("diagnosis_codes", "I10 — Essential (primary) hypertension"),
                    _ident("member_id", "SOL100200300"),
                ],
                0.5,
            ),
        }
        cls.con, cls.codes, cls.labels, cls.claims = _execute_through_gold(docs)

    def _codes(self, doc):
        return {
            c["raw_code"]: c
            for c in self.codes.get(doc, {}).get("validated_codes") or []
        }

    # --- code check ---------------------------------------------------------------
    def test_a_code_written_with_its_description_is_checked(self):
        codes = self._codes("eob_2")
        for raw in ("R07.9", "M17.11", "99283"):
            self.assertIn(raw, codes, f"{raw} written with its description was dropped")
            self.assertTrue(codes[raw]["code_valid"], raw)
        self.assertEqual(self.codes["eob_2"]["codes_total"], 3)

    def test_codes_on_separate_lines_of_one_value_are_each_checked(self):
        codes = self._codes("note_1")
        for raw in ("G43.909", "M17.11"):
            self.assertIn(raw, codes, f"{raw} on its own line was dropped")
            self.assertTrue(codes[raw]["code_valid"], raw)

    def test_two_codes_with_descriptions_in_one_value_are_each_checked(self):
        codes = {
            (c["field_name"], c["raw_code"]): c
            for c in self.codes["referral_4"]["validated_codes"]
        }
        for key in (
            ("diagnosis_codes", "Z00.00"),
            ("diagnosis_codes", "E78.5"),
            ("procedure_codes", "99214"),
        ):
            self.assertIn(key, codes, f"{key} was dropped")
            self.assertTrue(codes[key]["code_valid"], key)
        self.assertEqual(self.codes["referral_4"]["codes_invalid"], 0)

    def test_a_truncated_cpt_code_is_an_invalid_code(self):
        c = self._codes("note_1").get("9921")
        self.assertIsNotNone(c, "the 4-digit procedure code was skipped")
        self.assertEqual(
            (c["code"], c["code_system"], c["code_valid"]),
            ("9921", "CPT/HCPCS", False),
        )
        self.assertEqual(self.codes["note_1"]["codes_invalid"], 1)

    def test_prose_mentions_of_codes_are_not_counted(self):
        # G43.909, M17.11 and 9921 from the code fields; the parenthesized
        # mentions in assessment_content and plans_list add nothing.
        self.assertEqual(self.codes["note_1"]["codes_total"], 3)

    def test_the_non_billable_code_with_its_description_is_flagged(self):
        c = self._codes("denial_3").get("M54.5")
        self.assertIsNotNone(c, "M54.5 written with its description was dropped")
        self.assertEqual((c["code_valid"], c["is_non_billable"]), (True, True))
        self.assertEqual(self.codes["denial_3"]["codes_non_billable"], 1)

    # --- denial coding ------------------------------------------------------------
    def test_the_denial_heading_does_not_hide_the_reason(self):
        g = self.claims["denial_3"]
        self.assertEqual(
            g["denial_reason"],
            "CARC 204: Service not covered under the current benefit plan",
        )
        self.assertEqual(
            (g["denial_carc_code"], g["denial_category"], g["denial_coding_method"]),
            ("204", "non_covered", "explicit_code"),
        )

    def test_a_page_header_is_not_the_payer(self):
        self.assertEqual(self.claims["denial_3"]["payer"], "Veridane")
        self.assertEqual(self.claims["eob_2"]["payer"], "Oakhollow")

    # --- routing ------------------------------------------------------------------
    def test_each_planted_problem_sends_its_document_to_review(self):
        for doc, reason in (
            ("note_1", "invalid_code"),
            ("eob_2", "missing_member_id"),
            ("denial_3", "non_billable_code"),
        ):
            with self.subTest(doc=doc):
                row = self.labels[doc]
                self.assertEqual(list(row["review_reasons"]), [reason])
                self.assertIs(row["is_automated"], False)
                self.assertIsNone(row["verdict"])
                self.assertIsNone(row["reviewer_email"])

    def test_a_clean_confident_document_is_still_auto_verified(self):
        row = self.labels["referral_4"]
        self.assertEqual(list(row["review_reasons"]), [])
        self.assertEqual(
            (row["is_automated"], row["verdict"], row["reviewer_email"]),
            (True, "correct", "<automated>"),
        )

    def test_a_confidence_hold_now_NAMES_low_confidence(self):
        """This assertion used to expect an EMPTY list, and that emptiness was
        the bug. Every consumer had to guess what it meant; the reviewer app
        guessed "the score was low" and rendered "confidence was 100%, below the
        92% threshold" on a document measuring 99.96%. The reason is now
        recorded where the decision is made.
        """
        row = self.labels["unsure_5"]
        self.assertEqual(list(row["review_reasons"]), ["low_confidence"])
        self.assertIs(row["is_automated"], False)

    def test_the_routing_decision_and_the_reason_list_cannot_disagree(self):
        """The invariant the whole change buys: held <=> at least one reason.

        `auto_verified` is now literally `size(review_reasons) = 0`, so this
        holds by construction — which is the point. It is asserted over every
        fixture anyway, because the previous definition also looked obviously
        correct while admitting a held document that named nothing.
        """
        for name, row in self.labels.items():
            with self.subTest(document=name):
                self.assertEqual(
                    row["is_automated"],
                    len(list(row["review_reasons"])) == 0,
                    f"{name}: is_automated={row['is_automated']} "
                    f"reasons={list(row['review_reasons'])}",
                )


@unittest.skipUnless(_HAVE_DUCKDB, "sqlglot / duckdb / pyyaml not installed")
class TestDistinctCodesAndConfidenceGuard(unittest.TestCase):
    """The fields ai_extract returned for the SECOND synthetic batch (seed
    20268701, 2026-09-25), which exposed two more faults.

    ai_extract names the same code in every field that carries it, so a prior
    authorization whose low-back-pain code sat in three fields counted three
    non-billable codes; and it returned 0.0 for every field of a cleanly parsed
    denial, which the blend read as no confidence and sent to review.
    """

    @classmethod
    def setUpClass(cls):
        docs = {
            # One code (M54.5) named by three fields, and E11.9 by two.
            "prior_auth_4": (
                "prior_authorization",
                [
                    _ident("primary_diagnosis", "M54.5"),
                    _ident("pain_code", "M54.5"),
                    _ident("comorbidity_diagnosis", "E11.9"),
                    _ident(
                        "table_row_8_diagnosis_codes",
                        "M54.5 — Low back pain E11.9 — Type 2 diabetes mellitus"
                        " without complications",
                    ),
                    _ident(
                        "table_row_9_procedure_codes",
                        "70551 — MRI brain without contrast 72148 — MRI of the"
                        " lumbar spine without contrast 73721 — MRI of a lower"
                        " extremity joint",
                    ),
                    _ident("member_id", "VER100200300"),
                ],
                1.0,
            ),
            # Clean and complete, but every per-field score came back 0.0.
            "denial_3": (
                "denial_management",
                [
                    _ident("diagnosis_code_i10", "I10"),
                    _ident("procedure_code_20610", "20610"),
                    _ident("member_id", "SIL100200300"),
                    _ident("denial_code", "4"),
                    _ident(
                        "denial_reason",
                        "Procedure code inconsistent with the modifier, or"
                        " modifier missing",
                    ),
                ],
                (0.0, 0.999, 1.0),
            ),
            # The same document with no scores at all: the long-standing case,
            # which must keep behaving exactly as it did.
            "denial_no_scores": (
                "denial_management",
                [
                    _ident("diagnosis_code_i10", "I10"),
                    _ident("procedure_code_20610", "20610"),
                    _ident("member_id", "SIL100200301"),
                ],
                (None, 0.999, 1.0),
            ),
            # A genuinely unsure document still goes to review.
            "unsure_low": (
                "referral_workqueue",
                [
                    _ident("diagnosis_code", "I10"),
                    _ident("member_id", "SOL100200300"),
                ],
                (0.3, 0.4, 0.5),
            ),
            # No signal of any kind, so the blend cannot produce a score. This
            # is a DIFFERENT state from "the score was low" and now says so.
            "no_signals_at_all": (
                "referral_workqueue",
                [
                    _ident("diagnosis_code", "I10"),
                    _ident("member_id", "SOL100200301"),
                ],
                (None, None, None),
            ),
        }
        cls.con, cls.codes, cls.labels, cls.claims = _execute_through_gold(docs)

    def test_a_code_named_by_three_fields_counts_once(self):
        row = self.codes["prior_auth_4"]
        self.assertEqual(row["codes_non_billable"], 1, "M54.5 counted per field")
        # Distinct codes: M54.5, E11.9, 70551, 72148, 73721.
        self.assertEqual((row["codes_total"], row["codes_valid"]), (5, 5))
        self.assertEqual(row["codes_invalid"], 0)

    def test_every_field_occurrence_is_still_listed(self):
        # The counts dedupe; validated_codes does not, because the invalid-code
        # TVF and the reviewer UI name the field a code was found in.
        occurrences = [
            c["field_name"]
            for c in self.codes["prior_auth_4"]["validated_codes"]
            if c["code"] == "M54.5"
        ]
        self.assertEqual(
            sorted(occurrences),
            ["pain_code", "primary_diagnosis", "table_row_8_diagnosis_codes"],
        )

    def test_the_document_is_still_routed_to_review_once(self):
        row = self.labels["prior_auth_4"]
        self.assertEqual(list(row["review_reasons"]), ["non_billable_code"])
        self.assertIs(row["is_automated"], False)

    def test_no_signals_at_all_is_distinguished_from_a_low_score(self):
        """ "Unscorable" and "scored badly" are different facts about a document
        and get different reasons, so a reviewer is never told a score was below
        the threshold when there was no score to compare.
        """
        row = self.labels["no_signals_at_all"]
        self.assertIsNone(row["confidence_score"])
        self.assertEqual(list(row["review_reasons"]), ["confidence_unavailable"])
        self.assertIs(row["is_automated"], False)

    def test_the_routing_decision_and_the_reason_list_cannot_disagree(self):
        for name, row in self.labels.items():
            with self.subTest(document=name):
                self.assertEqual(
                    row["is_automated"],
                    len(list(row["review_reasons"])) == 0,
                    f"{name}: is_automated={row['is_automated']} "
                    f"reasons={list(row['review_reasons'])}",
                )

    def test_an_all_zero_extraction_score_falls_back_like_a_missing_one(self):
        zero, none = self.labels["denial_3"], self.labels["denial_no_scores"]
        # An all-zero extract score is treated as "no score", so its 0.50 drops
        # out of the blend and the remaining weight renormalizes: classify is
        # NULL here too, so it is (0.15 * parse + 0.15 * completeness) / 0.30.
        # Same answer the old two-branch fallback gave, now by one rule.
        self.assertAlmostEqual(zero["confidence_score"], 0.9995, places=4)
        self.assertAlmostEqual(
            zero["confidence_score"], none["confidence_score"], places=6
        )
        self.assertIs(zero["is_automated"], True)
        self.assertEqual(list(zero["review_reasons"]), [])

    def test_a_real_low_score_is_untouched(self):
        # Renormalized over the three signals present -- classify is NULL here, as
        # it is on every row classified before ai_classify v2.1:
        #   (0.50 * 0.3 + 0.15 * 0.4 + 0.15 * 0.5) / 0.80 = 0.285 / 0.80
        # The old three-signal blend read 0.36. The difference is renormalization,
        # not a change in what was measured, and the document is still held.
        row = self.labels["unsure_low"]
        self.assertAlmostEqual(row["confidence_score"], 0.35625, places=6)
        self.assertIs(row["is_automated"], False)

    def test_the_denials_carc_is_coded(self):
        g = self.claims["denial_3"]
        self.assertEqual(
            (g["denial_carc_code"], g["denial_category"], g["denial_coding_method"]),
            ("4", "coding_billing", "explicit_code"),
        )


@unittest.skipUnless(_HAVE_DUCKDB, "sqlglot / duckdb / pyyaml not installed")
class TestPrintedMalformedCodeRouting(unittest.TestCase):
    """A malformed code that reaches the pipeline is held under the value
    as printed.

    On dev a planted 'I1O' auto-verified as 'I10'. Nothing in this SQL rewrote it:
    the parser had already read the letter O as a zero (synthetic_data/docgen.py
    now plants malformations that survive OCR). These tests pin the half that IS
    ours: whatever text extraction hands over, raw_code keeps it character for
    character, validation looks it up as is, and routing holds it. Every
    document scores a perfect 1.0 and has a member id, so the code check is the
    only rule that can fire.
    """

    @classmethod
    def setUpClass(cls):
        docs = {
            # The parsed text kept the letter O.
            "dx_letter_o": (
                "referral_workqueue",
                [
                    _ident("diagnosis_codes", "I1O — Essential (primary) hypertension"),
                    _ident("member_id", "VER100200400"),
                ],
                1.0,
            ),
            # The same document with the digit: a valid code, auto-verified.
            "dx_digit_zero": (
                "referral_workqueue",
                [
                    _ident("diagnosis_codes", "I10 — Essential (primary) hypertension"),
                    _ident("member_id", "VER100200401"),
                ],
                1.0,
            ),
            # The generator's replacement malformation: a stray trailing digit.
            "dx_stray_digit": (
                "referral_workqueue",
                [
                    _ident(
                        "diagnosis_codes",
                        "J44.97 — Chronic obstructive pulmonary disease, unspecified",
                    ),
                    _ident("member_id", "VER100200402"),
                ],
                1.0,
            ),
            # The narrative printed the true code next to the malformed one. The
            # valid mention does not cancel the invalid one.
            "dx_both_printed": (
                "referral_workqueue",
                [
                    _ident(
                        "diagnosis_codes",
                        "J44.97 — Chronic obstructive pulmonary disease, unspecified",
                    ),
                    _ident("assessment_diagnosis", "J44.9"),
                    _ident("member_id", "VER100200403"),
                ],
                1.0,
            ),
        }
        cls.con, cls.codes, cls.labels, cls.claims = _execute_through_gold(docs)

    def _dx(self, doc):
        return [
            c
            for c in self.codes[doc]["validated_codes"]
            if c["code_system"] == "ICD-10-CM"
        ]

    def test_a_letter_o_stays_a_letter_o(self):
        (dx,) = self._dx("dx_letter_o")
        self.assertEqual((dx["raw_code"], dx["code"]), ("I1O", "I1O"))
        self.assertIs(dx["code_valid"], False)
        self.assertEqual(self.codes["dx_letter_o"]["codes_invalid"], 1)

    def test_a_letter_o_goes_to_review_as_invalid_code(self):
        row = self.labels["dx_letter_o"]
        self.assertEqual(list(row["review_reasons"]), ["invalid_code"])
        self.assertIs(row["is_automated"], False)
        self.assertIsNone(row["verdict"])

    def test_the_digit_zero_still_auto_verifies(self):
        (dx,) = self._dx("dx_digit_zero")
        self.assertEqual((dx["raw_code"], dx["code"]), ("I10", "I10"))
        self.assertIs(dx["code_valid"], True)
        row = self.labels["dx_digit_zero"]
        self.assertEqual(list(row["review_reasons"]), [])
        self.assertIs(row["is_automated"], True)

    def test_a_stray_trailing_digit_is_held(self):
        (dx,) = self._dx("dx_stray_digit")
        self.assertEqual((dx["raw_code"], dx["code"]), ("J44.97", "J44.97"))
        self.assertIs(dx["code_valid"], False)
        row = self.labels["dx_stray_digit"]
        self.assertEqual(list(row["review_reasons"]), ["invalid_code"])
        self.assertIs(row["is_automated"], False)

    def test_a_valid_mention_does_not_cancel_an_invalid_one(self):
        raw = sorted(c["raw_code"] for c in self._dx("dx_both_printed"))
        self.assertEqual(raw, ["J44.9", "J44.97"])
        self.assertEqual(self.codes["dx_both_printed"]["codes_invalid"], 1)
        row = self.labels["dx_both_printed"]
        self.assertEqual(list(row["review_reasons"]), ["invalid_code"])
        self.assertIs(row["is_automated"], False)


@unittest.skipUnless(_HAVE_DUCKDB, "sqlglot / duckdb / pyyaml not installed")
class TestClassifyConfidenceBlend(unittest.TestCase):
    """The four-signal blend, and the ceiling normalization that makes the
    classification signal usable at all.

    ai_classify v2.1's confidence is not on the same scale as the other three
    signals: it is a calibrated posterior over 11 mutually-exclusive labels, where
    ai_extract's is a per-span score that saturates at 1.0. Measured over 60 real
    documents it ran 0.55 to 0.78 across twelve distinct values. Blended raw it
    capped a flawless document at 0.956 and let an UNSCORED document outscore a
    confidently scored one. gold divides by ${classify_confidence_ceiling} and
    clamps. Own fixture set, so none of these can move another class's pinned
    arithmetic.
    """

    CLEAN = [_ident("diagnosis_code", "I10"), _ident("member_id", "SOL100200300")]

    @classmethod
    def setUpClass(cls):
        docs = {
            # (extract, parse, completeness, classify)
            "median": ("invoice", cls.CLEAN, (0.95, 0.98, 1.00, 0.68)),
            "median_unscored": ("invoice", cls.CLEAN, (0.95, 0.98, 1.00, None)),
            "at_ceiling": ("invoice", cls.CLEAN, (1.00, 1.00, 1.00, 0.80)),
            "above_ceiling": ("invoice", cls.CLEAN, (1.00, 1.00, 1.00, 0.90)),
            "unscored": ("invoice", cls.CLEAN, (1.00, 1.00, 1.00, None)),
            "at_floor": ("invoice", cls.CLEAN, (1.00, 1.00, 1.00, 0.55)),
            "zero_classify": ("invoice", cls.CLEAN, (1.00, 1.00, 1.00, 0.00)),
            "parse_missing": ("invoice", cls.CLEAN, (0.90, None, 1.00, 0.68)),
        }
        cls.con, cls.codes, cls.labels, cls.claims = _execute_through_gold(docs)

    def _conf(self, doc):
        return self.labels[doc]["confidence_score"]

    def test_the_median_document_scores_what_was_measured(self):
        # 0.50*0.95 + 0.20*(0.68/0.80) + 0.15*0.98 + 0.15*1.00, over a full 1.0 of
        # weight = 0.475 + 0.170 + 0.147 + 0.150. That matches the 0.9422 median
        # measured over the real corpus, which is what makes this the blend that
        # was signed off rather than a plausible-looking rewrite of it.
        self.assertAlmostEqual(self._conf("median"), 0.942, places=6)
        self.assertIs(self.labels["median"]["is_automated"], True)

    def test_a_confidence_above_the_ceiling_saturates_instead_of_inflating(self):
        # 0.90 / 0.80 is 1.125. Unclamped that contributes 0.225 against a 0.20
        # weight and puts a perfect document at 1.025 -- out of range, with the
        # valid_confidence EXPECT the only thing that would notice.
        self.assertAlmostEqual(self._conf("above_ceiling"), 1.0, places=6)
        self.assertLessEqual(self._conf("above_ceiling"), 1.0)

    def test_the_blend_can_still_reach_1_0(self):
        # The raw four-signal blend could not: a flawless document capped at
        # 0.956, which the reviewer UI renders as 96% on a document with nothing
        # wrong with it.
        self.assertAlmostEqual(self._conf("at_ceiling"), 1.0, places=6)

    def test_a_confidence_at_the_ceiling_costs_the_document_nothing(self):
        # The "unscored beats scored" defect, bounded. Renormalization drops an
        # absent signal's weight, so an unscored document can never be BEATEN by a
        # scored one -- but at the ceiling it is exactly TIED, and below it the
        # penalty is at most the classify weight.
        self.assertAlmostEqual(
            self._conf("at_ceiling"), self._conf("unscored"), places=6
        )

    def test_an_absent_classify_signal_leaves_the_denominator_not_the_numerator(self):
        # (0.475 + 0.147 + 0.150) / 0.80 = 0.965. Read as zero confidence instead,
        # the same document would score 0.772 and be held -- which is the whole
        # reason the blend renormalizes rather than defaulting to zero.
        self.assertAlmostEqual(self._conf("median_unscored"), 0.965, places=6)
        self.assertIs(self.labels["median_unscored"]["is_automated"], True)

    def test_the_measured_classify_floor_still_clears_the_threshold(self):
        # 0.55 is the lowest classify confidence seen over 60 real documents. On a
        # document perfect in every other respect it yields 0.9375 -- above 0.92 by
        # 0.0175. That margin is why auto_verdict_threshold survives this change
        # unchanged, and why it is worth re-measuring once dev holds real
        # documents.
        self.assertAlmostEqual(self._conf("at_floor"), 0.9375, places=6)
        self.assertIs(self.labels["at_floor"]["is_automated"], True)

    def test_an_unconfident_classification_alone_can_hold_a_document(self):
        # 1.0 - 0.20: the worst case the classify weight can impose. A document
        # flawless on extraction, parsing and completeness is held because the
        # classifier had no idea what it was. Intended, and the exact size of the
        # lever this change adds. The hold is NAMED, not inferred from an empty
        # list: this is exactly the population feat/hold-reasons made legible, so
        # low_confidence is what the reviewer UI attributes it to. Held with no
        # reason at all is now a defect the banner reports as one.
        self.assertAlmostEqual(self._conf("zero_classify"), 0.80, places=6)
        self.assertIs(self.labels["zero_classify"]["is_automated"], False)
        self.assertEqual(
            list(self.labels["zero_classify"]["review_reasons"]), ["low_confidence"]
        )

    def test_a_missing_parse_score_renormalizes_rather_than_borrowing_extract(self):
        # The old blend had parse borrow extract's value; the new one drops parse's
        # weight instead. (0.450 + 0.170 + 0.150) / 0.85 = 0.9059, so this document
        # is now held where the old rule scored it 0.920 and auto-verified it.
        # Deliberate, and the only routing change in here that is not about
        # classification.
        self.assertAlmostEqual(self._conf("parse_missing"), 0.905882, places=5)
        self.assertIs(self.labels["parse_missing"]["is_automated"], False)

    def test_the_rationale_and_raw_confidence_reach_gold_unrescaled(self):
        # The UI shows the RAW score; only the blend sees the rescaled form. If
        # gold carried the rescaled value instead, a 0.68 classification would
        # display to a reviewer as 85%.
        row = self.labels["median"]
        self.assertAlmostEqual(row["classify_confidence"], 0.68, places=6)
        self.assertIsNotNone(row["classify_rationale"])

    def test_gold_only_ever_appends_columns(self):
        # The Lakebase synced table takes a new TRAILING column additively; a
        # column inserted mid-list is a destroy + create of the table the reviewer
        # app, the agent's document tools and the embedding job all read, which
        # needs lifecycle.prevent_destroy lowered on purpose. Pinning the tail
        # makes "append only" checkable instead of remembered.
        cols = list(self.labels["median"])
        self.assertEqual(
            cols[-4:],
            [
                "review_reasons",
                "classify_confidence",
                "classify_rationale",
                # Appended for the patient graph. If a future column lands ahead
                # of this one, that is the destroy + create this test exists to
                # catch -- move it to the tail rather than relaxing the check.
                "patient_key",
            ],
        )

    def test_the_numeric_pipeline_config_refs_are_pinned_in_the_harness(self):
        # A ${config} var used in ARITHMETIC needs its own numeric substitution in
        # _query_body. The generic fallback turns it into the STRING 'placeholder',
        # which DuckDB either errors on or silently coerces -- and in the coercing
        # case the blend these tests pin is not the blend that ships. gold uses no
        # string-typed config, so any 'placeholder' here means one was missed.
        self.assertNotIn("placeholder", _dataset_sql("gold", "gold_extraction_labels"))


# =============================================================================
# 3. pending_queue_breakdown
# =============================================================================
# The one-row counts over the app's review queue (P1): not failed, not
# auto-verified, no review row, where a document with no claim row keeps its
# stored status. Rebuilt in UC from dim_document, one gold_claim_codes row per
# path and silver_reviews, joined on file_path = document_path.

PQB_COLUMNS = [
    "pending_documents",
    "no_claim_row",
    "with_claim_row",
    "confidence_null",
    "below_threshold",
    "at_or_above_threshold",
    "invalid_codes",
    "threshold_used",
]
# A test threshold, not the configured one: the function must take its value
# from the deploy, so nothing here should look like the shipped default.
PQB_T = "0.85"


def _pqb_body(threshold: str = PQB_T) -> str:
    import test_semantic_layer_kpis

    ddl = test_semantic_layer_kpis.sl.PENDING_QUEUE_BREAKDOWN_DDL.format(
        catalog="cat", schema="sch", auto_verdict_threshold=threshold
    )
    return _unqualify(ddl[ddl.index("\nRETURN\n") + len("\nRETURN\n") :])


# The owner baseline: the same counts straight from the base tables,
# written independently of the function's text: boolean per-document flags, a
# LEFT JOIN instead of NOT EXISTS, and SUM instead of COUNT(CASE). The pick rule
# is the one thing it must share, since it is the definition. Run a copy on
# dev back to back with the function, fully qualified.
PQB_BASELINE = """
WITH ranked AS (
  SELECT document_path, is_automated, confidence_score, codes_invalid,
         ROW_NUMBER() OVER (
           PARTITION BY document_path
           ORDER BY extracted_at DESC NULLS LAST, confidence_score DESC NULLS LAST,
                    is_automated ASC NULLS FIRST, codes_invalid DESC NULLS LAST
         ) AS rn
  FROM gold_claim_codes
),
reviewed AS (
  SELECT DISTINCT document_id FROM silver_reviews
),
per_document AS (
  SELECT
    r.document_path IS NOT NULL AS has_claim,
    r.confidence_score,
    COALESCE(r.codes_invalid, 0) > 0 AS has_invalid,
    rv.document_id IS NULL
      AND COALESCE(d.processing_status, '') <> 'failed'
      AND CASE WHEN r.document_path IS NULL
               THEN COALESCE(d.processing_status, 'processing') = 'pending'
               ELSE NOT COALESCE(r.is_automated, FALSE) END AS in_queue
  FROM dim_document d
  LEFT JOIN ranked r ON r.document_path = d.file_path AND r.rn = 1
  LEFT JOIN reviewed rv ON rv.document_id = d.document_id
  WHERE d.is_deleted = FALSE
)
SELECT
  COALESCE(SUM(CASE WHEN in_queue THEN 1 ELSE 0 END), 0) AS pending_documents,
  COALESCE(SUM(CASE WHEN in_queue AND NOT has_claim THEN 1 ELSE 0 END), 0) AS no_claim_row,
  COALESCE(SUM(CASE WHEN in_queue AND has_claim THEN 1 ELSE 0 END), 0) AS with_claim_row,
  COALESCE(SUM(CASE WHEN in_queue AND has_claim AND confidence_score IS NULL
                    THEN 1 ELSE 0 END), 0) AS confidence_null,
  COALESCE(SUM(CASE WHEN in_queue AND has_claim AND confidence_score < {t}
                    THEN 1 ELSE 0 END), 0) AS below_threshold,
  COALESCE(SUM(CASE WHEN in_queue AND has_claim AND confidence_score >= {t}
                    THEN 1 ELSE 0 END), 0) AS at_or_above_threshold,
  COALESCE(SUM(CASE WHEN in_queue AND has_claim AND has_invalid
                    THEN 1 ELSE 0 END), 0) AS invalid_codes,
  CAST({t} AS DOUBLE) AS threshold_used
FROM per_document
"""


def _doc(doc_id, path, status="pending", deleted=False, name=None):
    return (doc_id, name or path.rsplit("/", 1)[-1], path, status, deleted)


def _claim(path, auto=False, conf=0.5, invalid=0, at="2026-12-09 10:00:00"):
    return (path, path.rsplit("/", 1)[-1], auto, conf, invalid, at)


# One case per rule. Expected (threshold 0.85): pending d1-d7 = 7; no claim row
# d3; with a claim row d1 d2 d4 d5 d6 d7 = 6; NULL confidence d4; below d1 d6 d7;
# at or above d2 d5 (d5 exactly at the threshold); invalid d2 d4 d6.
PQB_DOCS = [
    # The stored names differ from the gold row's (upload prefix): the path joins.
    # Stored 'processing' with a held gold row is pending in the app's queue (P1).
    _doc("d1", "/v/u_20261209_101010_claim.pdf", "processing", name="claim.pdf"),
    # Two documents with the same name and different paths stay apart.
    _doc("d2", "/v/a/dup.pdf", name="dup.pdf"),
    _doc("d3", "/v/b/dup.pdf", name="dup.pdf"),  # stored pending, no gold row
    _doc("d4", "/v/nullconf.pdf"),
    _doc("d5", "/v/exact.pdf"),
    _doc("d6", "/v/below_invalid.pdf"),
    _doc("d7", "/v/newest_held.pdf"),  # two gold rows: the newer is held
    _doc("d8", "/v/newest_auto.pdf"),  # two gold rows: the newer is auto-verified
    _doc("d9", "/v/reviewed.pdf"),
    _doc("d10", "/v/auto.pdf"),
    _doc("d11", "/v/failed.pdf", "failed"),
    _doc("d12", "/v/deleted.pdf", deleted=True),
    _doc("d13", "/v/processing_no_gold.pdf", "processing"),
    _doc("d14", "/v/null_status_no_gold.pdf", None),
]
PQB_CLAIMS = [
    _claim("/v/u_20261209_101010_claim.pdf", conf=0.5),
    _claim("/v/a/dup.pdf", conf=0.95, invalid=1),
    _claim("/v/nullconf.pdf", conf=None, invalid=2),
    _claim("/v/exact.pdf", conf=0.85),
    _claim("/v/below_invalid.pdf", conf=0.1, invalid=3),
    _claim("/v/newest_held.pdf", auto=True, conf=0.99, at="2026-12-09 09:00:00"),
    _claim("/v/newest_held.pdf", conf=0.6, at="2026-12-09 10:00:00"),
    _claim("/v/newest_auto.pdf", conf=0.3, at="2026-12-09 09:00:00"),
    _claim("/v/newest_auto.pdf", auto=True, conf=0.99, at="2026-12-09 10:00:00"),
    _claim("/v/reviewed.pdf", conf=0.4),
    _claim("/v/auto.pdf", auto=True, conf=0.99),
    _claim("/v/failed.pdf", conf=0.4),
    _claim("/v/deleted.pdf", conf=0.4),
    _claim("/v/orphan.pdf", conf=0.4),  # a claim with no document: never counted
]
PQB_REVIEWS = [("r9", "d9")]
PQB_EXPECTED = dict(
    pending_documents=7,
    no_claim_row=1,
    with_claim_row=6,
    confidence_null=1,
    below_threshold=3,
    at_or_above_threshold=2,
    invalid_codes=3,
    threshold_used=0.85,
)

# Rows that tie on extracted_at AND confidence_score but differ on a value
# the counts read. is_automated ASC NULLS FIRST, then codes_invalid DESC, settle
# the pick, so a tie counts the document as held (in the queue), never hidden as
# auto-verified. (In gold, codes_invalid is one value per path, from
# silver_validate_codes' GROUP BY document_path; the fixture varies it anyway.)
PQB_TIE_DOCS = [
    _doc("t1", "/v/tie_auto.pdf"),
    _doc("t2", "/v/tie_invalid.pdf"),
    _doc("t3", "/v/tie_null.pdf"),
]
PQB_TIE_CLAIMS = [
    _claim("/v/tie_auto.pdf", auto=True, conf=0.95),
    _claim("/v/tie_auto.pdf", auto=False, conf=0.95),
    _claim("/v/tie_invalid.pdf", conf=0.5, invalid=0),
    _claim("/v/tie_invalid.pdf", conf=0.5, invalid=4),
    _claim("/v/tie_null.pdf", auto=True, conf=0.7),
    _claim("/v/tie_null.pdf", auto=None, conf=0.7),
]
PQB_TIE_EXPECTED = dict(
    pending_documents=3,
    no_claim_row=0,
    with_claim_row=3,
    confidence_null=0,
    below_threshold=2,
    at_or_above_threshold=1,
    invalid_codes=1,
    threshold_used=0.85,
)


def _pqb_run(docs, claims, reviews, sql: str) -> dict:
    """Load the three sources into DuckDB, run `sql` (Databricks dialect), return its one row."""
    import duckdb
    import sqlglot

    con = duckdb.connect()
    con.execute(
        "CREATE TABLE dim_document (document_id VARCHAR, document_name VARCHAR,"
        " file_path VARCHAR, processing_status VARCHAR, is_deleted BOOLEAN)"
    )
    con.execute(
        "CREATE TABLE gold_claim_codes (document_path VARCHAR, document_name VARCHAR,"
        " is_automated BOOLEAN, confidence_score DOUBLE, codes_invalid BIGINT,"
        " extracted_at TIMESTAMP)"
    )
    con.execute("CREATE TABLE silver_reviews (id VARCHAR, document_id VARCHAR)")
    for table, rows in (
        ("dim_document", docs),
        ("gold_claim_codes", claims),
        ("silver_reviews", reviews),
    ):
        for row in rows:
            marks = ", ".join("?" * len(row))
            con.execute(f"INSERT INTO {table} VALUES ({marks})", list(row))
    q = sqlglot.transpile(sql, read="databricks", write="duckdb")[0]
    cur = con.execute(q)
    cols = [c[0] for c in cur.description]
    rows = cur.fetchall()
    assert len(rows) == 1, rows
    return dict(zip(cols, rows[0]))


@unittest.skipUnless(_HAVE_SQLGLOT, "sqlglot / pyyaml not installed")
class TestPendingQueueBreakdownResolves(unittest.TestCase):
    def test_the_body_resolves_against_the_three_sources(self):
        import sqlglot

        schema = _derive_documents_schema()
        # The analytics sources: silver_documents reads a CDC placeholder, so its
        # select list is its schema; dim_document is qualified over it.
        for name in ("silver_documents", "silver_reviews"):
            expr = sqlglot.parse_one(_dataset_sql("silver", name), dialect="databricks")
            schema[name] = dict.fromkeys(expr.named_selects, "string")
        schema["dim_document"] = dict.fromkeys(
            _qualify_query(_dataset_sql("gold", "gold_dim_document"), schema), "string"
        )
        self.assertEqual(_qualify_query(_pqb_body(), schema), PQB_COLUMNS)


@unittest.skipUnless(_HAVE_DUCKDB, "sqlglot / duckdb / pyyaml not installed")
class TestPendingQueueBreakdownExecution(unittest.TestCase):
    def test_every_rule_on_one_fixture(self):
        got = _pqb_run(PQB_DOCS, PQB_CLAIMS, PQB_REVIEWS, _pqb_body())
        self.assertEqual(got, PQB_EXPECTED)

    def test_the_columns_partition_the_queue(self):
        got = _pqb_run(PQB_DOCS, PQB_CLAIMS, PQB_REVIEWS, _pqb_body())
        self.assertEqual(
            got["no_claim_row"] + got["with_claim_row"], got["pending_documents"]
        )
        self.assertEqual(
            got["confidence_null"]
            + got["below_threshold"]
            + got["at_or_above_threshold"],
            got["with_claim_row"],
        )

    def test_the_owner_baseline_gives_the_same_counts(self):
        baseline = PQB_BASELINE.format(t=PQB_T)
        for name, docs, claims, reviews in (
            ("rules", PQB_DOCS, PQB_CLAIMS, PQB_REVIEWS),
            ("ties", PQB_TIE_DOCS, PQB_TIE_CLAIMS, []),
            ("ties reversed", PQB_TIE_DOCS, PQB_TIE_CLAIMS[::-1], []),
            ("empty", [], [], []),
        ):
            with self.subTest(fixture=name):
                self.assertEqual(
                    _pqb_run(docs, claims, reviews, _pqb_body()),
                    _pqb_run(docs, claims, reviews, baseline),
                )

    def test_ties_on_time_and_confidence_pick_the_same_row_in_either_order(self):
        for name, claims in (
            ("as written", PQB_TIE_CLAIMS),
            ("reversed", PQB_TIE_CLAIMS[::-1]),
        ):
            with self.subTest(order=name):
                got = _pqb_run(PQB_TIE_DOCS, claims, [], _pqb_body())
                self.assertEqual(got, PQB_TIE_EXPECTED)

    def test_the_buckets_follow_the_rendered_threshold(self):
        # Pending membership comes from the stored is_automated, so only the
        # buckets move: at 0.5, d1 (0.5, exactly) and d7 (0.6) leave "below".
        got = _pqb_run(PQB_DOCS, PQB_CLAIMS, PQB_REVIEWS, _pqb_body("0.5"))
        self.assertEqual(
            got,
            dict(
                PQB_EXPECTED,
                below_threshold=1,
                at_or_above_threshold=4,
                threshold_used=0.5,
            ),
        )

    def test_an_empty_queue_is_one_row_of_zeros(self):
        got = _pqb_run([], [], [], _pqb_body())
        self.assertEqual(
            got, dict.fromkeys(PQB_COLUMNS[:-1], 0) | {"threshold_used": 0.85}
        )


if __name__ == "__main__":
    unittest.main()
