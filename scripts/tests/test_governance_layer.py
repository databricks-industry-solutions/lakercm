"""Unit tests for the PHI governance layer (scripts/create_governance_layer.py).

Covers the pure DDL builder: statement ordering, fully-qualified naming, the
account-group gate, and the safety invariants the module docstring promises.
Deterministic, no workspace calls. Run:

    python3 -m unittest scripts.tests.test_governance_layer
"""

from __future__ import annotations

import re
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import create_governance_layer as gov

CATALOG = "cat"
SCHEMA = "sch"
GROUP = "phi-readers"


class TestGovernanceDdl(unittest.TestCase):
    def setUp(self):
        self.stmts = gov.governance_ddl(CATALOG, SCHEMA, GROUP)
        self.labels = [label for label, _ in self.stmts]
        self.sql = [sql for _, sql in self.stmts]
        self.joined = "\n".join(self.sql)

    def test_every_object_is_created_and_granted(self):
        for name, _ in gov.GOVERNANCE_OBJECTS:
            self.assertIn(f"CREATE OR REPLACE FUNCTION {name}", self.labels)
            self.assertIn(f"GRANT EXECUTE ON {name}", self.labels)
        self.assertIn("CREATE OR REPLACE VIEW gold_claim_codes_secure", self.labels)
        self.assertIn("GRANT SELECT ON gold_claim_codes_secure", self.labels)

    def test_udfs_are_created_before_the_view_that_calls_them(self):
        view_idx = self.labels.index("CREATE OR REPLACE VIEW gold_claim_codes_secure")
        for name, _ in gov.GOVERNANCE_OBJECTS:
            self.assertLess(
                self.labels.index(f"CREATE OR REPLACE FUNCTION {name}"),
                view_idx,
                f"{name} must be created before the view references it",
            )

    def test_all_objects_fully_qualified(self):
        # Nothing may rely on an ambient catalog/schema — the warehouse has none.
        for name, _ in gov.GOVERNANCE_OBJECTS:
            self.assertIn(f"{CATALOG}.{SCHEMA}.{name}", self.joined)
        self.assertIn(f"{CATALOG}.{SCHEMA}.gold_claim_codes_secure", self.joined)
        self.assertIn(f"{CATALOG}.{SCHEMA}.gold_claim_codes", self.joined)

    def test_group_gate_uses_account_groups_everywhere(self):
        # Account groups, never workspace-local is_member().
        self.assertIn(f"is_account_group_member('{GROUP}')", self.joined)
        self.assertNotIn("is_member(", self.joined)

    def test_every_mask_udf_is_gated_and_null_safe(self):
        for name, ddl in gov.GOVERNANCE_OBJECTS:
            body = ddl.format(catalog=CATALOG, schema=SCHEMA, phi_group=GROUP)
            self.assertIn(
                f"is_account_group_member('{GROUP}')",
                body,
                f"{name} is not gated on group membership",
            )
            if name.startswith("mask_"):
                self.assertIn("IS NULL THEN NULL", body, f"{name} is not NULL-safe")

    def test_patient_id_mask_pseudonymizes_rather_than_truncates(self):
        body = gov.MASK_PATIENT_ID_DDL.format(
            catalog=CATALOG, schema=SCHEMA, phi_group=GROUP
        )
        # A stable hash preserves joinability; a RIGHT()-style tail would leak
        # part of the real identifier.
        self.assertIn("sha2(patient_id, 256)", body)
        self.assertNotIn("right(patient_id", body.lower())

    def test_row_filter_is_created_but_never_attached(self):
        # Attaching a fail-closed row filter before the group exists would
        # return zero rows; the module ships it unattached on purpose.
        # Assert on the STATEMENT VERB, not on substrings — the UDF's COMMENT
        # legitimately documents the ALTER TABLE ... SET ROW FILTER command.
        self.assertIn("row_filter_own_documents", self.joined)
        for label, sql in self.stmts:
            verb = sql.lstrip().split(maxsplit=2)[:2]
            self.assertNotEqual(
                [v.upper() for v in verb],
                ["ALTER", "TABLE"],
                f"{label} issues an ALTER TABLE — no policy may be attached here",
            )

    # Every identifying column and the mask that must wrap it. document_name and
    # claim_id were added after review: file names routinely embed patient names
    # ("jane_doe_denial.pdf") and claim numbers are HIPAA identifiers.
    PHI_MASKS = {
        "patient_mrn": "mask_patient_id",
        "denial_reason": "mask_free_text",
        "user_email": "mask_internal_email",
        "document_name": "mask_identifier",
        "claim_id": "mask_identifier",
    }

    def _view(self):
        return gov.GOLD_CLAIM_CODES_SECURE_DDL.format(
            catalog=CATALOG, schema=SCHEMA, phi_group=GROUP
        )

    def test_secure_view_masks_every_identifying_column(self):
        view = self._view()
        for column, mask in self.PHI_MASKS.items():
            self.assertIn(f"{mask}({column})", view, f"{column} is not masked")

    def test_secure_view_does_not_leak_a_raw_phi_column(self):
        # No identifying column may be projected bare (i.e. as its own line).
        select_body = self._view().split("\nFROM ")[0]
        for column in self.PHI_MASKS:
            bare = re.search(rf"^\s*{column},?\s*$", select_body, re.M)
            self.assertIsNone(bare, f"raw {column} is projected unmasked")

    def test_identifier_mask_pseudonymizes(self):
        body = gov.MASK_IDENTIFIER_DDL.format(
            catalog=CATALOG, schema=SCHEMA, phi_group=GROUP
        )
        self.assertIn("sha2(identifier, 256)", body)
        self.assertIn("IS NULL THEN NULL", body)


class TestInvalidCodeDetailTvf(unittest.TestCase):
    """The listing TVF must read the SECURE view, and be created after it."""

    def setUp(self):
        self.stmts = gov.governance_ddl(CATALOG, SCHEMA, GROUP)
        self.labels = [label for label, _ in self.stmts]

    def test_reads_the_secure_view_not_the_base_table(self):
        tvf = gov.INVALID_CODE_DETAIL_DDL.format(
            catalog=CATALOG, schema=SCHEMA, phi_group=GROUP
        )
        self.assertIn(f"{CATALOG}.{SCHEMA}.gold_claim_codes_secure", tvf)
        self.assertNotRegex(tvf, rf"{CATALOG}\.{SCHEMA}\.gold_claim_codes\b(?!_)")

    def test_created_after_the_view_it_reads(self):
        # A SQL function body is validated at CREATE time.
        self.assertLess(
            self.labels.index("CREATE OR REPLACE VIEW gold_claim_codes_secure"),
            self.labels.index("CREATE OR REPLACE FUNCTION invalid_code_detail"),
        )

    def test_granted_to_viewers(self):
        self.assertIn("GRANT EXECUTE ON invalid_code_detail", self.labels)

    def test_not_also_defined_by_the_semantic_layer(self):
        # Defined in exactly one place, or the two scripts fight over it.
        path = Path(__file__).resolve().parent.parent / "create_semantic_layer.py"
        with open(path, encoding="utf-8") as fh:
            src = fh.read()
        self.assertNotIn("FUNCTION {catalog}.{schema}.invalid_code_detail", src)

    def test_group_name_is_threaded_not_hardcoded(self):
        other = gov.governance_ddl(CATALOG, SCHEMA, "different-group")
        joined = "\n".join(s for _, s in other)
        self.assertIn("is_account_group_member('different-group')", joined)
        self.assertNotIn(f"'{GROUP}'", joined)

    def test_default_group_constant_present(self):
        self.assertTrue(gov.DEFAULT_PHI_GROUP)
        self.assertNotIn(" ", gov.DEFAULT_PHI_GROUP)


REPO = Path(__file__).resolve().parents[2]


def _select_aliases(body: str) -> list[str]:
    """The output names of a SELECT list: split on top-level commas, take each
    item's alias (after the last AS), else its bare column name."""
    body = "\n".join(line.split("--", 1)[0] for line in body.splitlines())
    items, depth, cur = [], 0, ""
    for ch in body:
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
        if ch == "," and depth == 0:
            items.append(cur)
            cur = ""
        else:
            cur += ch
    items.append(cur)
    names = []
    for item in (i.strip() for i in items):
        if item:
            name = re.split(r"\s+AS\s+", item, flags=re.I)[-1].strip()
            names.append(name.rsplit(".", 1)[-1])
    return names


def _pipeline_columns(path: str) -> list[str]:
    """The output columns of a gold pipeline's (first top-level) SELECT."""
    sql = (REPO / path).read_text()
    return _select_aliases(sql.split("\nSELECT\n", 1)[1].split("\nFROM ", 1)[0])


def _view_columns(ddl: str) -> list[str]:
    """The output column names of a CREATE VIEW ... AS SELECT ... FROM."""
    return _select_aliases(ddl.split("AS SELECT", 1)[1].split("\nFROM ", 1)[0])


class TestAnalyticsSecureViews(unittest.TestCase):
    """The Genie space reads the analytics tables
    through these views."""

    # view -> (its source's pipeline SQL, {identifying column: the mask on it})
    VIEWS = {
        "dim_document_secure": (
            "pipelines/gold/gold_dim_document.sql",
            {
                "document_name": "mask_identifier",
                "file_path": "mask_identifier",
                "uploader_email": "mask_internal_email",
                "notes": "mask_free_text",
                "processing_error": "mask_free_text",
            },
        ),
        "fact_review_secure": (
            "pipelines/gold/gold_fact_review.sql",
            {
                "document_name": "mask_identifier",
                "reviewer_email": "mask_internal_email",
                "reasoning": "mask_free_text",
            },
        ),
        "fact_document_processing_secure": (
            "pipelines/gold/gold_fact_document_processing.sql",
            {"uploader_email": "mask_internal_email"},
        ),
    }

    def setUp(self):
        self.stmts = gov.governance_ddl(CATALOG, SCHEMA, GROUP)
        self.labels = [label for label, _ in self.stmts]
        self.ddl = {
            view: ddl.format(catalog=CATALOG, schema=SCHEMA)
            for view, _source, ddl in gov.ANALYTICS_SECURE_VIEWS
        }

    def test_these_are_the_analytics_secure_views(self):
        self.assertEqual(set(self.ddl), set(self.VIEWS))
        self.assertEqual(gov.DIM_DOCUMENT_SECURE, "dim_document_secure")

    def test_each_has_its_sources_columns_in_the_same_order(self):
        # Genie's instructions, joins and example SQL only swap the table name.
        for view, (pipeline, _masks) in self.VIEWS.items():
            with self.subTest(view=view):
                self.assertEqual(
                    _view_columns(self.ddl[view]), _pipeline_columns(pipeline)
                )

    def test_every_identifying_column_is_masked(self):
        for view, (_pipeline, masks) in self.VIEWS.items():
            for column, mask in masks.items():
                with self.subTest(view=view, column=column):
                    self.assertIn(
                        f"{CATALOG}.{SCHEMA}.{mask}({column})", self.ddl[view]
                    )

    def test_no_identifying_column_is_projected_bare(self):
        for view, (_pipeline, masks) in self.VIEWS.items():
            body = self.ddl[view].split("AS SELECT", 1)[1].split("\nFROM ", 1)[0]
            for column in masks:
                with self.subTest(view=view, column=column):
                    bare = re.search(rf"^\s*{column},?\s*$", body, re.M)
                    self.assertIsNone(bare, f"raw {column} is projected unmasked")

    def test_only_the_automated_marker_passes_the_reviewer_through(self):
        body = self.ddl["fact_review_secure"]
        self.assertIn(
            "CASE WHEN reviewer_email = '<automated>' THEN reviewer_email", body
        )

    def test_each_reads_its_own_source(self):
        for view, source, _ddl in gov.ANALYTICS_SECURE_VIEWS:
            with self.subTest(view=view):
                self.assertEqual(view, f"{source}_secure")
                self.assertIn(f"FROM {CATALOG}.{SCHEMA}.{source}\n", self.ddl[view])

    def test_created_after_the_masks_they_call_and_granted_to_readers(self):
        for view, (_pipeline, masks) in self.VIEWS.items():
            with self.subTest(view=view):
                view_idx = self.labels.index(f"CREATE OR REPLACE VIEW {view}")
                for mask in set(masks.values()):
                    self.assertLess(
                        self.labels.index(f"CREATE OR REPLACE FUNCTION {mask}"),
                        view_idx,
                    )
                grant_idx = self.labels.index(f"GRANT SELECT ON {view}")
                self.assertEqual(grant_idx, view_idx + 1)

    def test_a_missing_source_leaves_only_its_view_out(self):
        some = ["fact_review_secure"]
        stmts = gov.governance_ddl(CATALOG, SCHEMA, GROUP, analytics_views=some)
        labels = [label for label, _ in stmts]
        self.assertIn("CREATE OR REPLACE VIEW fact_review_secure", labels)
        for view in ("dim_document_secure", "fact_document_processing_secure"):
            self.assertNotIn(f"CREATE OR REPLACE VIEW {view}", labels)
            self.assertNotIn(f"GRANT SELECT ON {view}", labels)
        none = gov.governance_ddl(CATALOG, SCHEMA, GROUP, analytics_views=[])
        self.assertEqual(len(none), len(self.labels) - 2 * len(self.VIEWS))
        # Everything else is unchanged.
        self.assertEqual([label for label, _ in none], self.labels[: len(none)])

    def test_each_view_grant_names_its_own_view(self):
        grants = {
            label: sql
            for label, sql in self.stmts
            if label.startswith("GRANT SELECT ON ")
        }
        self.assertEqual(
            grants,
            {
                f"GRANT SELECT ON {view}": (
                    f"GRANT SELECT ON VIEW {CATALOG}.{SCHEMA}.{view} TO `account users`"
                )
                for view in ["gold_claim_codes_secure", *self.VIEWS]
            },
        )

    def test_no_base_table_is_granted(self):
        joined = "\n".join(sql for _, sql in self.stmts if sql.startswith("GRANT"))
        for table in ("gold_claim_codes", "dim_document", "fact_review"):
            self.assertNotRegex(joined, rf"\.{table}\s+TO\b", table)
        self.assertNotRegex(joined, r"\.fact_document_processing\s+TO\b")


VIEWS = [view for view, _source, _ddl in gov.ANALYTICS_SECURE_VIEWS]
SOURCES = [source for _view, source, _ddl in gov.ANALYTICS_SECURE_VIEWS]


class _Main(unittest.TestCase):
    """Runs gov.main() with the workspace and the warehouse mocked."""

    def _main(self, *flags, columns=None, existing=()):
        from unittest import mock

        try:
            import databricks.sdk  # noqa: F401
        except ImportError:
            self.skipTest("databricks-sdk not installed")
        from types import SimpleNamespace

        w = SimpleNamespace(
            tables=SimpleNamespace(
                exists=lambda full_name: SimpleNamespace(
                    table_exists=full_name.rsplit(".", 1)[-1] in existing
                )
            )
        )
        have = columns if columns is not None else {"gold_claim_codes", *SOURCES}
        argv = ["create_governance_layer.py", "--catalog", "cat", "--schema", "sch"]
        with (
            mock.patch.object(sys, "argv", argv + list(flags)),
            mock.patch("databricks.sdk.WorkspaceClient", return_value=w),
            mock.patch.object(gov, "find_warehouse_id", return_value="wh") as wh,
            mock.patch.object(
                gov,
                "table_columns",
                side_effect=lambda _w, _wh, _c, _s, t: {"x"} if t in have else set(),
            ),
            mock.patch.object(gov, "execute") as execute,
        ):
            self.assertEqual(gov.main(), 0)
        self.warehouse = wh
        return [c.args[3] for c in execute.call_args_list]


class TestMainCreatesTheAnalyticsSecureViews(_Main):
    def test_a_full_run_creates_each_when_its_source_exists(self):
        labels = self._main()
        for view in VIEWS:
            self.assertIn(f"CREATE OR REPLACE VIEW {view}", labels)
            self.assertIn(f"GRANT SELECT ON {view}", labels)

    def test_a_full_run_skips_only_the_ones_whose_source_is_missing(self):
        # A new environment's pipelines bundle: the analytics tables come later.
        labels = self._main(columns={"gold_claim_codes", "fact_review"})
        self.assertIn("CREATE OR REPLACE VIEW fact_review_secure", labels)
        self.assertNotIn("CREATE OR REPLACE VIEW dim_document_secure", labels)
        self.assertNotIn(
            "CREATE OR REPLACE VIEW fact_document_processing_secure", labels
        )
        self.assertIn("CREATE OR REPLACE VIEW gold_claim_codes_secure", labels)


class TestIfMissing(_Main):
    """The apps bundle's second pass (bundle_registry: governance_analytics)."""

    def test_a_no_op_once_the_views_exist(self):
        labels = self._main("--if-missing", existing={*SOURCES, *VIEWS})
        self.assertEqual(labels, [])
        self.warehouse.assert_not_called()

    def test_a_no_op_while_the_sources_are_still_missing(self):
        self.assertEqual(self._main("--if-missing", existing=set()), [])
        self.warehouse.assert_not_called()

    def test_adds_only_the_missing_views_and_their_grants(self):
        labels = self._main("--if-missing", existing={*SOURCES, "fact_review_secure"})
        self.assertEqual(
            labels,
            [
                "CREATE OR REPLACE VIEW dim_document_secure",
                "GRANT SELECT ON dim_document_secure",
                "CREATE OR REPLACE VIEW fact_document_processing_secure",
                "GRANT SELECT ON fact_document_processing_secure",
            ],
        )


class TestMissingSourceTable(unittest.TestCase):
    def test_exits_with_guidance_before_any_ddl(self):
        # A first deploy with --skip-semantic-layer reaches this step before the
        # documents pipeline ever materialized gold_claim_codes (fourth review).
        from unittest import mock

        try:
            import databricks.sdk  # noqa: F401
        except ImportError:
            self.skipTest("databricks-sdk not installed")
        argv = ["create_governance_layer.py", "--catalog", "cat", "--schema", "sch"]
        with (
            mock.patch.object(sys, "argv", argv),
            mock.patch("databricks.sdk.WorkspaceClient"),
            mock.patch.object(gov, "find_warehouse_id", return_value="wh"),
            mock.patch.object(gov, "table_columns", return_value=set()),
            mock.patch.object(gov, "execute") as execute,
        ):
            with self.assertRaises(SystemExit) as ctx:
                gov.main()
        self.assertIn("gold_claim_codes does not exist", str(ctx.exception))
        self.assertIn("create_semantic_layer.py", str(ctx.exception))
        execute.assert_not_called()


if __name__ == "__main__":
    unittest.main()
