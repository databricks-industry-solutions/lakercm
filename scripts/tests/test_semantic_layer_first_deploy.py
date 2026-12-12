"""The semantic layer on a new environment (scripts/create_semantic_layer.py).

The analytics pipeline reads the lb_*_history tables the Lakebase change data
feed writes, and a new environment has no feed when the pipelines bundle
deploys. The step ran the analytics pipeline anyway, the update failed with
TABLE_OR_VIEW_NOT_FOUND, and the first dev deploy stopped there. It now skips
the analytics pipeline and the objects over its tables, and still creates the
objects over gold_claim_codes.

Run from the repo root:
    python3 -m unittest scripts.tests.test_semantic_layer_first_deploy
"""

from __future__ import annotations

import os
import re
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))

from test_semantic_layer_kpis import sl  # noqa: E402 — imports without leaking stubs

DOCUMENTS_OBJECTS = {"claims_coding_metrics", "coding_quality_by_payer"}
ANALYTICS_OBJECTS = {
    "review_metrics",
    "document_ops_metrics",
    # Over fact_agent_proposal, which is built from the proposals CDC mirror —
    # so it is gated on the same first-deploy ordering as the other two.
    "agent_proposal_metrics",
    "accuracy_by_document_type",
    "document_review_lookup",
    "pending_review_backlog",
    "review_accuracy_between",
    "reviewer_performance",
    # Reads gold_claim_codes AND dim_document / silver_reviews (analytics),
    # so it waits for the analytics pass like the others.
    "pending_queue_breakdown",
}

# The tables the analytics pipeline creates, read from its own SQL files, so a
# function reading any of them is gated on the analytics pass.
_ANALYTICS_PIPELINE = (
    Path(__file__).resolve().parents[2]
    / "bundles/pipelines/resources/analytics_pipeline.yml"
)


def _analytics_tables() -> set[str]:
    repo = _ANALYTICS_PIPELINE.parents[3]
    out = set()
    for rel in re.findall(
        r"path:\s*\.\./\.\./\.\./(\S+\.sql)", _ANALYTICS_PIPELINE.read_text()
    ):
        sql = (repo / rel).read_text()
        out |= set(
            re.findall(
                r"CREATE OR REFRESH (?:MATERIALIZED VIEW|STREAMING TABLE) (\w+)", sql
            )
        )
    return out


class TestManifestCoversEveryGroundTruthColumn(unittest.TestCase):
    """The minimal manifest a fresh environment gets must resolve EVERY column
    the analytics pipeline selects from it.

    A first prod deploy failed here: the
    empty manifest carried fact_agent_proposal's four columns, and then
    gold_extraction_fidelity could not resolve `diagnosis_codes`. SDP fails the
    whole update when one column of one flow is unresolved, so the deploy died
    on its last post-step with prod otherwise up. This reads the requirement
    out of the SQL, so the next ground-truth column added to a pipeline fails
    here instead of on a fresh deploy.
    """

    GOLD = Path(__file__).resolve().parents[2] / "pipelines" / "gold"

    def _required(self):
        """Manifest columns the gold SQL selects, per file.

        Every ${manifest_table} occurrence is examined and the results unioned:
        gold_extraction_fidelity.sql names it in a header comment BEFORE the
        real read, so taking the first occurrence found no columns at all and
        this test passed while the bug it exists for was live.
        """
        wanted = {}
        for sql_file in sorted(self.GOLD.glob("*.sql")):
            text = sql_file.read_text()
            parts = text.split("${manifest_table}")
            cols = set()
            for preceding in parts[:-1]:
                block = preceding.rsplit("SELECT", 1)[-1]
                cols |= set(re.findall(r"max_by\(\s*(\w+)\s*,", block))
            if not cols:
                continue
            # Both readers group by document_path and disambiguate with doc_id.
            cols |= {"document_path", "doc_id"}
            wanted[sql_file.name] = cols
        return wanted

    def test_the_sql_reads_the_manifest_at_all(self):
        required = self._required()
        self.assertEqual(
            set(required),
            {"gold_extraction_fidelity.sql", "gold_fact_agent_proposal.sql"},
            "a gold file started or stopped reading the manifest",
        )

    def test_every_column_the_sql_selects_is_created_on_a_fresh_deploy(self):
        for name, cols in self._required().items():
            missing = cols - set(sl.MANIFEST_SCORING_COLUMNS)
            self.assertEqual(
                missing,
                set(),
                f"{name} selects {sorted(missing)} from the manifest, which "
                "MANIFEST_SCORING_COLUMNS does not create -- a fresh "
                "environment's analytics update would fail to analyze it",
            )

    def test_diagnosis_and_procedure_codes_are_covered(self):
        # The two that were missing, pinned by name so a refactor of the parser
        # above cannot quietly stop checking them.
        self.assertLessEqual(
            {"diagnosis_codes", "procedure_codes"},
            set(sl.MANIFEST_SCORING_COLUMNS),
        )


class TestFirstDeploy(unittest.TestCase):
    def _run(self, existing: set[str], *flags: str, threshold: str | None = "0.85"):
        w = SimpleNamespace(
            tables=SimpleNamespace(
                exists=lambda full_name: SimpleNamespace(
                    table_exists=full_name.rsplit(".", 1)[-1] in existing
                )
            )
        )
        argv = ["create_semantic_layer.py", "--catalog", "cat", "--schema", "sch"]
        if threshold is not None:
            argv += ["--auto-verdict-threshold", threshold]
        argv += list(flags)
        env = {k: v for k, v in os.environ.items() if k != THRESHOLD_ENV}
        with (
            mock.patch.dict(os.environ, env, clear=True),
            mock.patch.object(sys, "argv", argv),
            mock.patch.object(sl, "WorkspaceClient", return_value=w),
            mock.patch.object(sl, "find_warehouse_id", return_value="wh"),
            mock.patch.object(sl, "_ensure_gold_claim_codes") as documents,
            mock.patch.object(sl, "_ensure_manifest") as manifest,
            mock.patch.object(sl, "_find_pipeline_id", return_value="pid"),
            mock.patch.object(sl, "_run_pipeline_update") as analytics,
            mock.patch.object(sl, "execute") as execute,
        ):
            self.assertEqual(sl.main(), 0)
        self.manifest = manifest
        self.execute = execute
        created = {
            label.split()[-1]
            for (_w, _wh, _ddl, label) in (c.args for c in execute.call_args_list)
            if label.startswith("CREATE OR REPLACE")
        }
        return created, documents, analytics

    def test_without_the_mirrors_only_the_documents_objects_are_created(self):
        created, documents, analytics = self._run(existing=set())
        documents.assert_called_once()
        analytics.assert_not_called()
        self.assertEqual(created, DOCUMENTS_OBJECTS)

    def test_the_manifest_is_ensured_even_before_the_mirrors_exist(self):
        # The ingest alert reads the manifest's archived_at every 15 minutes on
        # every environment; it must not wait for the analytics pipeline's turn.
        self._run(existing=set())
        self.manifest.assert_called_once()
        self.assertEqual(self.manifest.call_args.args[1:], ("wh", "cat", "sch"))

    def test_one_missing_mirror_is_enough_to_skip_the_analytics_pipeline(self):
        created, _documents, analytics = self._run(
            existing={"lb_medical_documents_history"}
        )
        analytics.assert_not_called()
        self.assertEqual(created, DOCUMENTS_OBJECTS)

    def test_with_the_mirrors_everything_is_created_after_the_analytics_run(self):
        created, _documents, analytics = self._run(existing=set(sl.CDC_MIRROR_TABLES))
        analytics.assert_called_once()
        self.assertEqual(created, DOCUMENTS_OBJECTS | ANALYTICS_OBJECTS)

    def test_if_missing_does_nothing_once_the_analytics_views_exist(self):
        # The apps bundle's run: steady-state deploys must not re-run the
        # analytics pipeline the pipelines bundle already ran.
        existing = set(sl.CDC_MIRROR_TABLES) | set(sl.ANALYTICS_VIEWS)
        created, documents, analytics = self._run(existing, "--if-missing")
        self.assertEqual(created, set())
        documents.assert_not_called()
        analytics.assert_not_called()

    def test_if_missing_finishes_a_first_deploy_once_the_mirrors_stream(self):
        created, _documents, analytics = self._run(
            set(sl.CDC_MIRROR_TABLES), "--if-missing"
        )
        analytics.assert_called_once()
        self.assertEqual(created, DOCUMENTS_OBJECTS | ANALYTICS_OBJECTS)

    def test_the_mirror_names_are_the_analytics_pipeline_sources(self):
        pipeline = (
            Path(__file__).resolve().parents[2]
            / "bundles/pipelines/resources/analytics_pipeline.yml"
        ).read_text()
        for table in sl.CDC_MIRROR_TABLES:
            self.assertIn(f"${{var.lakercm_schema}}.{table}", pipeline)

    def test_every_trusted_function_is_classified(self):
        names = {name for name, _ddl in sl.GENIE_FUNCTIONS}
        # The metric views are subtracted from ANALYTICS_VIEWS rather than a
        # hand-listed set, so adding a metric view does not need this test
        # edited — it just stops being expected as a function.
        metric_views = set(sl.ANALYTICS_VIEWS) | {"claims_coding_metrics"}
        self.assertEqual(
            names,
            (DOCUMENTS_OBJECTS | ANALYTICS_OBJECTS) - metric_views,
        )
        analytics_tables = _analytics_tables()
        self.assertLessEqual({"dim_document", "silver_reviews"}, analytics_tables)
        for name, ddl in sl.GENIE_FUNCTIONS:
            reads_documents = ".gold_claim_codes" in ddl
            reads_analytics = any(
                f".{t}\n" in ddl or f".{t} " in ddl for t in analytics_tables
            )
            self.assertEqual(
                name in sl.DOCUMENTS_FUNCTIONS,
                reads_documents and not reads_analytics,
                name,
            )


THRESHOLD_ENV = "BUNDLE_VAR_auto_verdict_threshold"


class TestThreshold(unittest.TestCase):
    """Pending_queue_breakdown's buckets use the configured
    auto_verdict_threshold, passed in by the deploy; there is no default."""

    _run = TestFirstDeploy._run

    def _breakdown_sql(self) -> str:
        [sql] = [
            c.args[2]
            for c in self.execute.call_args_list
            if c.args[3] == "CREATE OR REPLACE FUNCTION pending_queue_breakdown"
        ]
        return sql

    def test_the_template_has_the_placeholder_and_no_number(self):
        ddl = sl.PENDING_QUEUE_BREAKDOWN_DDL
        self.assertEqual(ddl.count("{auto_verdict_threshold}"), 3)
        self.assertNotRegex(ddl, r"\b0\.\d")

    def test_the_value_passed_is_the_value_rendered(self):
        self._run(set(sl.CDC_MIRROR_TABLES), threshold="0.85")
        sql = self._breakdown_sql()
        self.assertRegex(sql, r"confidence_score\s*<\s*0\.85\b")
        self.assertRegex(sql, r"confidence_score\s*>=\s*0\.85\b")
        self.assertIn("CAST(0.85 AS DOUBLE)", sql)
        self.assertNotIn("{", sql)

    def test_the_env_var_is_the_hand_run_default(self):
        argv = ["create_semantic_layer.py", "--catalog", "cat"]
        with (
            mock.patch.dict(os.environ, {THRESHOLD_ENV: "0.7"}),
            mock.patch.object(sys, "argv", argv),
        ):
            self.assertEqual(sl._parse_args().auto_verdict_threshold, "0.7")

    def test_a_missing_or_bad_value_stops_before_any_write(self):
        for bad in (None, "", " ", "abc", "0", "-0.1", "1.5", "nan", "inf"):
            with self.subTest(value=bad):
                with self.assertRaises(SystemExit) as ctx:
                    self._run(set(sl.CDC_MIRROR_TABLES), threshold=bad)
                self.assertIn("auto-verdict-threshold", str(ctx.exception.code))

    def test_a_missing_value_still_lets_if_missing_be_a_no_op(self):
        existing = set(sl.CDC_MIRROR_TABLES) | set(sl.ANALYTICS_VIEWS)
        created, _documents, _analytics = self._run(
            existing, "--if-missing", threshold=None
        )
        self.assertEqual(created, set())

    def test_one_is_allowed(self):
        self._run(set(sl.CDC_MIRROR_TABLES), threshold="1")
        self.assertIn("CAST(1.0 AS DOUBLE)", self._breakdown_sql())


if __name__ == "__main__":
    unittest.main()
