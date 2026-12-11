"""Unit tests for scripts/create_reverse_cdf.py (the Lakebase -> UC change data feed).

Run from the repo root:
    python3 -m unittest scripts.tests.test_create_reverse_cdf
"""

from __future__ import annotations

import ast
import importlib.util
import re
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))  # test_deploy_lib

_HAVE_SDK = importlib.util.find_spec("databricks.sdk") is not None

DB = "projects/p/branches/dev/databases/databricks-postgres"


def _config(postgres_schema="public", catalog="cat", schema="sch"):
    return SimpleNamespace(
        name=f"{DB}/cdf-configs/{postgres_schema}",
        postgres_schema=postgres_schema,
        catalog=catalog,
        schema=schema,
    )


@unittest.skipUnless(_HAVE_SDK, "databricks-sdk not installed")
class TestEnsureConfig(unittest.TestCase):
    def setUp(self):
        import create_reverse_cdf as cdf
        from databricks.sdk.errors import NotFound

        self.cdf, self.NotFound = cdf, NotFound

    def test_the_database_is_found_by_its_postgres_name(self):
        w = mock.Mock()
        w.postgres.list_databases.return_value = [
            SimpleNamespace(
                name=f"{DB}x", status=SimpleNamespace(postgres_database="other")
            ),
            SimpleNamespace(
                name=DB, status=SimpleNamespace(postgres_database="databricks_postgres")
            ),
        ]
        self.assertEqual(self.cdf.find_database(w, "projects/p/branches/dev"), DB)

    def test_a_missing_config_is_created_with_prods_id(self):
        w = mock.Mock()
        w.postgres.list_cdf_configs.side_effect = self.NotFound("none")
        w.postgres.create_cdf_config.return_value.wait.return_value = _config()
        self.assertEqual(
            self.cdf.ensure_config(w, DB, "cat", "sch"), f"{DB}/cdf-configs/public"
        )
        kwargs = w.postgres.create_cdf_config.call_args.kwargs
        self.assertEqual(kwargs["parent"], DB)
        self.assertEqual(kwargs["cdf_config_id"], "public")
        created = kwargs["cdf_config"]
        self.assertEqual(
            (created.catalog, created.schema, created.postgres_schema),
            ("cat", "sch", "public"),
        )

    def test_an_existing_config_for_the_same_schema_is_left_alone(self):
        w = mock.Mock()
        w.postgres.list_cdf_configs.return_value = [_config()]
        self.assertEqual(
            self.cdf.ensure_config(w, DB, "cat", "sch"), f"{DB}/cdf-configs/public"
        )
        w.postgres.create_cdf_config.assert_not_called()

    def test_a_config_feeding_another_schema_is_an_error_not_a_replacement(self):
        # Immutable: replacing it would drop the other schema's feed.
        w = mock.Mock()
        w.postgres.list_cdf_configs.return_value = [_config(schema="lakercm")]
        with self.assertRaises(SystemExit) as ctx:
            self.cdf.ensure_config(w, DB, "cat", "sch")
        self.assertIn("immutable", str(ctx.exception))
        w.postgres.create_cdf_config.assert_not_called()
        w.postgres.delete_cdf_config.assert_not_called()

    def test_a_config_for_another_postgres_schema_does_not_count(self):
        w = mock.Mock()
        w.postgres.list_cdf_configs.return_value = [_config(postgres_schema="audit")]
        w.postgres.create_cdf_config.return_value.wait.return_value = _config()
        self.cdf.ensure_config(w, DB, "cat", "sch")
        w.postgres.create_cdf_config.assert_called_once()


@unittest.skipUnless(_HAVE_SDK, "databricks-sdk not installed")
class TestWaitForMirrors(unittest.TestCase):
    def setUp(self):
        import create_reverse_cdf as cdf
        from databricks.sdk.errors import NotFound

        self.cdf, self.NotFound = cdf, NotFound

    def _client(self, states, exists=True):
        def get_cdf_status(name):
            table = name.rsplit("/", 1)[-1]
            state = states.get(table)
            if state is None:
                raise self.NotFound(table)
            return SimpleNamespace(state=state, status_detail="detail")

        w = mock.Mock()
        w.postgres.get_cdf_status.side_effect = get_cdf_status
        w.tables.exists.return_value = SimpleNamespace(table_exists=exists)
        return w

    def test_every_fed_table_streaming_is_done(self):
        """Derived from FED_TABLES, not hardcoded: adding a fed table should
        widen what this asserts, not break it."""
        w = self._client({t: "CDF_STATE_STREAMING" for t in self.cdf.FED_TABLES})
        self.cdf.wait_for_mirrors(w, f"{DB}/cdf-configs/public", "cat", "sch", 0)
        checked = {c.kwargs["full_name"] for c in w.tables.exists.call_args_list}
        self.assertEqual(
            checked,
            {f"cat.sch.lb_{t}_history" for t in self.cdf.FED_TABLES},
        )
        self.assertIn("cat.sch.lb_document_review_proposals_history", checked)

    def test_a_skipped_table_fails_at_once_with_its_detail(self):
        w = self._client({"medical_documents": "CDF_STATE_SKIPPED"})
        with self.assertRaises(SystemExit) as ctx:
            self.cdf.wait_for_mirrors(w, f"{DB}/cdf-configs/public", "cat", "sch", 600)
        self.assertIn("CDF_STATE_SKIPPED", str(ctx.exception))
        self.assertIn("REPLICA IDENTITY FULL", str(ctx.exception))

    def test_a_table_that_never_appears_times_out_naming_the_reviewer_app(self):
        # The feed only sees tables the reviewer app's migrations created.
        w = self._client({"medical_documents": "CDF_STATE_STREAMING"})
        with self.assertRaises(SystemExit) as ctx:
            self.cdf.wait_for_mirrors(w, f"{DB}/cdf-configs/public", "cat", "sch", 0)
        message = str(ctx.exception)
        self.assertIn("lb_document_extraction_reviews_history", message)
        self.assertIn("reviewer app", message)

    def test_streaming_before_its_mirror_table_exists_is_not_done(self):
        w = self._client(
            {t: "CDF_STATE_STREAMING" for t in self.cdf.FED_TABLES}, exists=False
        )
        with self.assertRaises(SystemExit):
            self.cdf.wait_for_mirrors(w, f"{DB}/cdf-configs/public", "cat", "sch", 0)


class TestPrivateTablesStayOutOfTheFeed(unittest.TestCase):
    """Reviewer-private tables must not stream into the analytics layer.

    The CDF config covers the WHOLE `public` schema, so FED_TABLES is a wait-list
    for the deploy, not a filter -- being absent from it excludes nothing. What
    actually excludes a table is REPLICA IDENTITY: migration 000014 records that
    tables without REPLICA IDENTITY FULL are skipped by the sync.

    So adding `ALTER TABLE ... REPLICA IDENTITY FULL` to a private table is
    sufficient, on its own, to start streaming it. These two tables hold
    unsubmitted and personal reviewer work:

      * review_drafts  -- in-progress verdicts that would violate
        silver_reviews.sql's verdict CHECK and pollute the accuracy stats
      * document_notes -- a personal scratch pad, never analytic input
    """

    PRIVATE = ("review_drafts", "document_notes")

    # Table name out of a real ALTER, so the assertion is about the STATEMENT
    # rather than about a table being mentioned near the clause.
    _ALTER = re.compile(
        r"ALTER\s+TABLE\s+(?:IF\s+EXISTS\s+)?(?:public\.)?([A-Za-z_][A-Za-z0-9_]*)"
        r"\s+REPLICA\s+IDENTITY\s+FULL",
        re.IGNORECASE,
    )

    def _migrations(self):
        root = Path(__file__).resolve().parents[2]
        versions = root / "reviewer_app" / "migrations" / "versions"
        return sorted(versions.glob("*.py"))

    def _executed_sql(self, path):
        """Every string literal this migration actually hands to op.execute().

        AST, not a text scan: these migrations discuss REPLICA IDENTITY and name
        other tables at length in their docstrings and comments, and a substring
        search happily matches that prose. An earlier cut of this test did
        exactly that and reported three false offenders.
        """
        tree = ast.parse(path.read_text())
        out = []
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            fn = node.func
            name = getattr(fn, "attr", None) or getattr(fn, "id", None)
            if name not in ("execute", "exec_driver_sql"):
                continue
            for arg in node.args:
                if isinstance(arg, ast.Constant) and isinstance(arg.value, str):
                    out.append(arg.value)
                # f-strings / concatenations: take their literal parts, which is
                # where a hardcoded table name would sit.
                elif isinstance(arg, ast.JoinedStr):
                    out.extend(
                        v.value
                        for v in arg.values
                        if isinstance(v, ast.Constant) and isinstance(v.value, str)
                    )
        return out

    def test_private_tables_never_get_replica_identity_full(self):
        offenders = []
        for path in self._migrations():
            for sql in self._executed_sql(path):
                for table in self._ALTER.findall(sql):
                    if table in self.PRIVATE:
                        offenders.append((path.name, table))
        self.assertEqual(
            offenders,
            [],
            "a reviewer-private table was given REPLICA IDENTITY FULL, which is "
            "enough to start streaming it into silver/gold: "
            f"{offenders}",
        )

    def test_the_matcher_would_actually_catch_one(self):
        # Guards the guard: a regex that matches nothing passes vacuously, which
        # is how a privacy check quietly stops checking.
        found = self._ALTER.findall(
            "ALTER TABLE public.review_drafts REPLICA IDENTITY FULL"
        )
        self.assertEqual(found, ["review_drafts"])

    def test_private_tables_are_not_listed_as_fed_tables(self):
        # Listing one would make the deploy BLOCK waiting for a mirror that can
        # never appear (no REPLICA IDENTITY FULL), so this is a liveness guard as
        # much as a privacy one.
        import create_reverse_cdf as cdf

        for table in self.PRIVATE:
            self.assertNotIn(table, cdf.FED_TABLES)


class TestDeployWiring(unittest.TestCase):
    def test_the_feed_follows_the_apps_start_and_precedes_the_analytics_layer(self):
        import bundle_registry as R

        post = R.BY_KEY["apps"].post
        self.assertLess(post.index("start_apps"), post.index("reverse_cdf"))
        self.assertLess(post.index("reverse_cdf"), post.index("analytics_layer"))

    def test_genie_deploys_after_the_analytics_layer(self):
        import bundle_registry as R

        self.assertIn("apps", R.BY_KEY["genie"].needs)
        self.assertLess(R.DEPLOY_ORDER.index("apps"), R.DEPLOY_ORDER.index("genie"))

    def test_the_runner_passes_the_targets_lakebase_branch(self):
        import _deploy_lib as L

        from test_deploy_lib import _make_runner

        r = _make_runner(lambda kind, name: True)
        r.cfg.project_id, r.cfg.branch_id = "lakercm-dev", "production"
        r.dry_run = False
        with mock.patch.object(L.subprocess, "run") as run:
            r.provision_reverse_cdf()
            r.provision_semantic_layer(if_missing=True)
        cdf_cmd, layer_cmd = (c.args[0] for c in run.call_args_list)
        self.assertEqual(cdf_cmd[cdf_cmd.index("--project") + 1], "lakercm-dev")
        self.assertEqual(cdf_cmd[cdf_cmd.index("--branch") + 1], "production")
        self.assertIn("--if-missing", layer_cmd)


if __name__ == "__main__":
    unittest.main()
