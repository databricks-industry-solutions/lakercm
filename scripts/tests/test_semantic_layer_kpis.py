"""Unit tests for KPI logic in the metric views (scripts/create_semantic_layer.py).

These KPIs are exposed to Genie as CERTIFIED numbers, so a wrong match rule is a
wrong answer delivered with authority. The prior-auth approval rate has already
been wrong twice:

  1. `RLIKE 'approv'` counted "not approved", "pending approval" and
     "approval denied" as approvals.
  2. The first fix excluded any value containing the substring `den`, which also
     dropped "approved, see addendum".

So the rule is pinned here against real auth-status phrasings. The regexes are
read OUT OF THE DDL rather than duplicated, so this test cannot drift from what
actually ships. Spark RLIKE is Java regex; the patterns stay in the subset Python
`re` interprets identically (no backslashes, no `(?` groups).

Run from the repo root (databricks-sdk is stubbed):
    python3 -m unittest scripts.tests.test_semantic_layer_kpis
"""

from __future__ import annotations

import re
import sys
import types
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


def _import_semantic_layer():
    """Import create_semantic_layer, stubbing the SDK ONLY if it is absent.

    create_semantic_layer imports the SDK at module scope. An earlier version
    always inserted stubs via sys.modules.setdefault — which, whenever the real
    SDK was installed but not yet imported, planted the STUB for every later test
    in the same process (test_deploy_lib then failed on databricks.sdk.errors).
    Now: prefer the real SDK; if it must be stubbed, remove the stubs again right
    after this one import so nothing leaks.
    """
    try:
        import databricks.sdk  # noqa: F401
        import databricks.sdk.service.sql  # noqa: F401

        import create_semantic_layer

        return create_semantic_layer
    except ImportError:
        pass

    names = (
        "databricks",
        "databricks.sdk",
        "databricks.sdk.service",
        "databricks.sdk.service.sql",
    )
    inserted = [n for n in names if n not in sys.modules]
    for n in inserted:
        sys.modules[n] = types.ModuleType(n)
    sys.modules["databricks.sdk"].WorkspaceClient = object
    sys.modules["databricks.sdk.service.sql"].StatementState = object
    try:
        import create_semantic_layer

        return create_semantic_layer
    finally:
        for n in inserted:
            sys.modules.pop(n, None)


sl = _import_semantic_layer()


def _measure_expr(name: str) -> str:
    """Return one measure's `expr` from the claims_coding_metrics YAML body."""
    ddl = sl.CLAIMS_CODING_METRICS_DDL
    start = ddl.index(f"- name: {name}")
    nxt = ddl.find("\n  - name:", start + 1)
    block = ddl[start : nxt if nxt != -1 else len(ddl)]
    return " ".join(block.split("expr:", 1)[1].split())


def _rlike_patterns(expr: str) -> list[str]:
    """All single-quoted RLIKE patterns in an expression, in order."""
    return re.findall(r"RLIKE\s+'([^']*)'", expr)


class TestPriorAuthApproval(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        expr = _measure_expr("prior_auth_approval_rate_pct")
        pats = _rlike_patterns(expr)
        assert len(pats) == 2, f"expected 2 RLIKE patterns, got {pats}"
        cls.approve_pat, cls.negation_pat = pats

    def is_approval(self, status: str) -> bool:
        """Mirror of: RLIKE approve_pat AND NOT RLIKE negation_pat."""
        s = status.lower()
        return bool(re.search(self.approve_pat, s)) and not re.search(
            self.negation_pat, s
        )

    def test_approvals_counted(self):
        for s in (
            "approved",
            "approve",
            "approved with modification",
            "approved, see addendum",  # regression: the `den` substring rule
            "approved - valid 60 days",
        ):
            self.assertTrue(self.is_approval(s), f"approval not counted: {s!r}")

    def test_non_approvals_excluded(self):
        for s in (
            "not approved",  # regression: unanchored 'approv'
            "pending approval",  # regression: unanchored 'approv'
            "approval denied",  # regression: unanchored 'approv'
            "approved - denied on appeal",
            "approved (revoked)",
            "denied",
            "pending",
            "rejected",
            "approval never issued",
        ):
            self.assertFalse(self.is_approval(s), f"non-approval counted: {s!r}")

    def test_patterns_are_portable(self):
        for pat in (self.approve_pat, self.negation_pat):
            self.assertNotIn("\\", pat)
            self.assertNotIn("(?", pat)

    def test_denominator_is_documents_with_an_auth_status(self):
        self.assertIn(
            "NULLIF(COUNT(auth_status), 0)",
            _measure_expr("prior_auth_approval_rate_pct"),
        )


class TestDenialCodingRate(unittest.TestCase):
    def test_other_and_null_are_not_counted_as_coded(self):
        expr = _measure_expr("denial_coding_rate_pct")
        self.assertIn("denial_category IS NOT NULL", expr)
        self.assertIn("denial_category <> 'other'", expr)
        # Denominator = documents that carry a denial reason at all.
        self.assertIn("NULLIF(COUNT(denial_category), 0)", expr)


class TestRateDenominators(unittest.TestCase):
    """Coding rates must exclude uncoded documents from the denominator."""

    def test_coding_rates_use_coded_document_denominator(self):
        for name in (
            "clean_claim_rate_pct",
            "invalid_code_rate_pct",
            "non_billable_rate_pct",
        ):
            self.assertIn(
                "NULLIF(COUNT_IF(codes_total > 0), 0)",
                _measure_expr(name),
                f"{name} does not divide by coded documents only",
            )


class TestDocumentsPipelineRun(unittest.TestCase):
    """The deploy re-runs the documents pipeline only when it must, and cheaply.

    A full documents update pushes any document backlog through
    ai_parse_document / ai_extract inside the deploy, and could outlast its
    900s timeout (fourth review).
    """

    CURRENT = set(sl.GOLD_CLAIM_CODES_COLUMNS)

    def _ensure(self, gold_columns, upstream_columns, after=None):
        """Run _ensure_gold_claim_codes against fake table states."""
        from unittest import mock

        states = {
            "gold_claim_codes": [
                gold_columns,
                after if after is not None else self.CURRENT,
            ],
            sl.CODE_GROUNDING_UPSTREAM: [upstream_columns],
        }

        def fake_columns(_w, _wh, _cat, _sch, table):
            return set(states[table].pop(0))

        with (
            mock.patch.object(sl, "table_columns", side_effect=fake_columns),
            mock.patch.object(sl, "_find_pipeline_id", return_value="pid"),
            mock.patch.object(sl, "_run_pipeline_update") as run,
        ):
            sl._ensure_gold_claim_codes(object(), "wh", "cat", "sch", "docs")
        return run

    def test_current_table_skips_the_run(self):
        run = self._ensure(self.CURRENT, {"x"})
        run.assert_not_called()

    def test_new_columns_refresh_only_the_code_grounding_tables(self):
        run = self._ensure(self.CURRENT - {"denial_category"}, {"document_path"})
        run.assert_called_once()
        self.assertEqual(
            run.call_args.kwargs["refresh_selection"], sl.CODE_GROUNDING_TABLES
        )

    def test_brand_new_workspace_runs_a_full_update(self):
        run = self._ensure(set(), set())
        run.assert_called_once()
        self.assertIsNone(run.call_args.kwargs["refresh_selection"])

    def test_still_stale_after_the_update_fails_loudly(self):
        stale = self.CURRENT - {"denial_category"}
        with self.assertRaises(SystemExit) as ctx:
            self._ensure(stale, {"document_path"}, after=stale)
        self.assertIn("denial_category", str(ctx.exception))

    def test_refresh_selection_reaches_start_update(self):
        from unittest import mock

        w = mock.MagicMock()
        w.pipelines.get_update.return_value.update.state.value = "COMPLETED"
        sl._run_pipeline_update(w, "pid", refresh_selection=["gold_claim_codes"])
        w.pipelines.start_update.assert_called_once_with(
            "pid", refresh_selection=["gold_claim_codes"]
        )


if __name__ == "__main__":
    unittest.main()
