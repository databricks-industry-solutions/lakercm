"""The Lakebase copy of gold_extraction_labels: where it deploys, and the refresh.

dev's reviewer app and agent showed no documents because dev's Lakebase project
had no copy of gold_extraction_labels — the table every document tool reads.
bundles/lakebase_sync declares it for every target, and scripts/refresh_forward_sync.py
fills it and re-asserts the grants the sync service's ownership drops.

Run from the repo root:
    python3 -m unittest scripts.tests.test_forward_sync
"""

from __future__ import annotations

import importlib.util
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

REPO = Path(__file__).resolve().parents[2]
for _p in (REPO / "scripts", Path(__file__).resolve().parent):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import bundle_registry as R  # noqa: E402
import refresh_forward_sync as F  # noqa: E402

_HAVE_YAML = importlib.util.find_spec("yaml") is not None
BUNDLE = REPO / "bundles" / "lakebase_sync"


class TestWhereItDeploys(unittest.TestCase):
    def setUp(self):
        (self.spec,) = [s for s in R.BUNDLES if s.key == "lakebase_sync"]

    def test_every_target(self):
        # It was dev-only while prod read a hand-made copy in another project's
        # database; LakeRCM prod has its own project and needs its own copy.
        self.assertEqual(self.spec.targets, ())
        self.assertTrue(self.spec.deploys_to("dev"))
        self.assertTrue(self.spec.deploys_to("prod"))

    def test_after_the_pipeline_that_writes_its_source_and_before_the_apps(self):
        order = [s.key for s in R.BUNDLES]
        self.assertLess(order.index("pipelines"), order.index("lakebase_sync"))
        self.assertLess(order.index("lakebase_sync"), order.index("apps"))
        self.assertIn("pipelines", self.spec.needs)

    def test_it_refreshes_the_copy_after_deploying_it(self):
        self.assertIn("forward_sync", self.spec.post)

    @unittest.skipUnless(_HAVE_YAML, "pyyaml not installed")
    def test_the_resource_is_continuous_and_accelerated(self):
        import yaml

        doc = yaml.safe_load((BUNDLE / "resources" / "forward_sync.yml").read_text())
        table = doc["resources"]["postgres_synced_tables"][
            "gold_extraction_labels_sync"
        ]
        # CONTINUOUS: a triggered update spent 26-166s acquiring compute for 8.5s
        # of data movement, and nothing outside a deploy ever triggered it.
        self.assertEqual(table["scheduling_policy"], "CONTINUOUS")
        # LTAP Direct Writes. On a continuous copy this covers the initial load
        # only, so it is the create that benefits.
        self.assertTrue(table["accelerated_sync"])
        self.assertTrue(table["create_database_objects_if_missing"])

    @unittest.skipUnless(_HAVE_YAML, "pyyaml not installed")
    def test_the_destroy_guard_is_up_in_the_steady_state(self):
        """A synced table cannot be updated in place, so any spec change is a
        destroy + create of the table the apps read, and the guard refuses it.

        It comes down only in the commit that changes the spec, and goes back up
        in the next one — the CONTINUOUS + accelerated_sync switch is what it was
        lowered for, and that copy is online.
        """
        import yaml

        doc = yaml.safe_load((BUNDLE / "resources" / "forward_sync.yml").read_text())
        table = doc["resources"]["postgres_synced_tables"][
            "gold_extraction_labels_sync"
        ]
        self.assertTrue(table["lifecycle"]["prevent_destroy"])
        self.assertEqual(table["primary_key_columns"], ["document_path"])
        # Both names follow the target's schema, never a literal.
        for key in ("synced_table_id", "source_table_full_name"):
            self.assertIn("${var.lakercm_schema}", table[key], key)
        self.assertTrue(
            table["synced_table_id"].endswith(".gold_extraction_labels_sync")
        )
        self.assertTrue(
            table["source_table_full_name"].endswith(".gold_extraction_labels")
        )


class TestRefresh(unittest.TestCase):
    """The script drives the SDK shapes this SDK actually returns."""

    def _table(
        self,
        state: str,
        pipeline_id: str | None = "pipe-1",
        policy: str = "TRIGGERED",
    ):
        # The database api returns the status under this name, not `status`.
        return SimpleNamespace(
            data_synchronization_status=SimpleNamespace(
                detailed_state=SimpleNamespace(name=state), pipeline_id=pipeline_id
            ),
            spec=SimpleNamespace(scheduling_policy=SimpleNamespace(name=policy)),
        )

    def _update(self, state: str):
        return SimpleNamespace(
            update=SimpleNamespace(state=SimpleNamespace(name=state))
        )

    def test_it_triggers_the_pipeline_and_waits_for_the_copy(self):
        w = mock.MagicMock()
        w.database.get_synced_database_table.side_effect = [
            self._table("SYNCED_TABLE_ONLINE_NO_PENDING_UPDATE"),
            self._table("SYNCED_TABLE_ONLINE_NO_PENDING_UPDATE"),
        ]
        w.pipelines.get_update.side_effect = [self._update("COMPLETED")]
        with mock.patch.object(F, "POLL_SECONDS", 0):
            state = F.refresh(w, "c.s.gold_extraction_labels_sync", wait_seconds=30)
        self.assertEqual(state, "SYNCED_TABLE_ONLINE_NO_PENDING_UPDATE")
        w.pipelines.start_update.assert_called_once_with(pipeline_id="pipe-1")

    def test_it_waits_for_the_update_it_started_not_the_tables_state(self):
        """The regression that made this step lie.

        A TRIGGERED copy sits in ONLINE_NO_PENDING_UPDATE between updates and
        start_update returns BEFORE the state flips, so the live table reports a
        "ready" state throughout — exactly what is mocked here. Reading the state
        returned immediately and declared the copy current before the update had
        begun. Only the update's own id settles it.
        """
        w = mock.MagicMock()
        w.database.get_synced_database_table.return_value = self._table(
            "SYNCED_TABLE_ONLINE_NO_PENDING_UPDATE"
        )
        w.pipelines.get_update.side_effect = [
            self._update("WAITING_FOR_RESOURCES"),
            self._update("INITIALIZING"),
            self._update("RUNNING"),
            self._update("COMPLETED"),
        ]
        with mock.patch.object(F, "POLL_SECONDS", 0):
            F.refresh(w, "c.s.gold_extraction_labels_sync", wait_seconds=30)
        # It polled the update through every in-flight state rather than
        # returning on the first ready-looking table state.
        self.assertEqual(w.pipelines.get_update.call_count, 4)
        self.assertEqual(
            w.pipelines.get_update.call_args.kwargs,
            {
                "pipeline_id": "pipe-1",
                "update_id": w.pipelines.start_update.return_value.update_id,
            },
        )

    def test_a_failed_update_stops_the_deploy(self):
        w = mock.MagicMock()
        w.database.get_synced_database_table.return_value = self._table(
            "SYNCED_TABLE_ONLINE_NO_PENDING_UPDATE"
        )
        w.pipelines.get_update.side_effect = [self._update("FAILED")]
        with mock.patch.object(F, "POLL_SECONDS", 0), self.assertRaises(SystemExit):
            F.refresh(w, "c.s.gold_extraction_labels_sync", wait_seconds=30)

    def test_a_failed_copy_stops_the_deploy(self):
        w = mock.MagicMock()
        w.database.get_synced_database_table.side_effect = [
            self._table("SYNCED_TABLE_ONLINE_NO_PENDING_UPDATE"),
            self._table("SYNCED_TABLE_ONLINE_PIPELINE_FAILED"),
        ]
        w.pipelines.get_update.side_effect = [self._update("COMPLETED")]
        with mock.patch.object(F, "POLL_SECONDS", 0), self.assertRaises(SystemExit):
            F.refresh(w, "c.s.gold_extraction_labels_sync", wait_seconds=30)

    def test_a_slow_update_is_a_warning_not_a_failure(self):
        # The apps read whatever has landed, so a long initial snapshot must not
        # fail the deploy.
        w = mock.MagicMock()
        w.database.get_synced_database_table.return_value = self._table(
            "SYNCED_TABLE_PROVISIONING_INITIAL_SNAPSHOT"
        )
        w.pipelines.get_update.return_value = self._update("RUNNING")
        with mock.patch.object(F, "POLL_SECONDS", 0):
            state = F.refresh(w, "c.s.gold_extraction_labels_sync", wait_seconds=0)
        self.assertEqual(state, "SYNCED_TABLE_PROVISIONING_INITIAL_SNAPSHOT")

    def test_a_continuous_copy_is_never_triggered(self):
        """start_update is not how a continuous copy is refreshed.

        The sync service keeps its own pipeline resident and applies each Change
        Data Feed commit, so the step only confirms the stream is healthy before
        the grants run. Both targets are continuous now.
        """
        w = mock.MagicMock()
        w.database.get_synced_database_table.return_value = self._table(
            "SYNCED_TABLE_ONLINE_CONTINUOUS_UPDATE", policy="CONTINUOUS"
        )
        with mock.patch.object(F, "POLL_SECONDS", 0):
            state = F.refresh(w, "c.s.gold_extraction_labels_sync", wait_seconds=30)
        self.assertEqual(state, "SYNCED_TABLE_ONLINE_CONTINUOUS_UPDATE")
        w.pipelines.start_update.assert_not_called()
        w.pipelines.get_update.assert_not_called()

    def test_a_broken_continuous_stream_stops_the_deploy(self):
        w = mock.MagicMock()
        w.database.get_synced_database_table.return_value = self._table(
            "SYNCED_TABLE_ONLINE_PIPELINE_FAILED", policy="CONTINUOUS"
        )
        with mock.patch.object(F, "POLL_SECONDS", 0), self.assertRaises(SystemExit):
            F.refresh(w, "c.s.gold_extraction_labels_sync", wait_seconds=30)

    def test_a_missing_copy_names_the_bundle_that_creates_it(self):
        from databricks.sdk.errors import NotFound

        w = mock.MagicMock()
        w.database.get_synced_database_table.side_effect = NotFound("nope")
        with mock.patch.object(F, "REGISTRATION_WAIT_SECONDS", 0):
            with self.assertRaises(SystemExit) as ctx:
                F.refresh(w, "c.s.gold_extraction_labels_sync", wait_seconds=1)
        self.assertIn("lakebase_sync", str(ctx.exception))

    def test_a_missing_copy_reports_what_the_platform_said(self):
        """A route error and a missing table both arrive as NotFound.

        Reading one as the other is what made this step report a healthy copy
        as absent, so the platform's own message has to reach the log.
        """
        from databricks.sdk.errors import NotFound

        w = mock.MagicMock()
        w.database.get_synced_database_table.side_effect = NotFound(
            "No API found for 'GET /postgres/c.s.gold_extraction_labels_sync'"
        )
        with mock.patch.object(F, "REGISTRATION_WAIT_SECONDS", 0):
            with self.assertRaises(SystemExit) as ctx:
                F.refresh(w, "c.s.gold_extraction_labels_sync", wait_seconds=1)
        self.assertIn("No API found", str(ctx.exception))

    def test_it_waits_for_a_copy_that_is_not_registered_yet(self):
        """`bundle deploy` returns before Unity Catalog can read the copy."""
        from databricks.sdk.errors import NotFound

        w = mock.MagicMock()
        w.database.get_synced_database_table.side_effect = [
            NotFound("not yet"),
            self._table("SYNCED_TABLE_ONLINE_NO_PENDING_UPDATE"),
            self._table("SYNCED_TABLE_ONLINE_NO_PENDING_UPDATE"),
        ]
        w.pipelines.get_update.side_effect = [self._update("COMPLETED")]
        with mock.patch.object(F, "POLL_SECONDS", 0):
            state = F.refresh(w, "c.s.gold_extraction_labels_sync", wait_seconds=30)
        self.assertEqual(state, "SYNCED_TABLE_ONLINE_NO_PENDING_UPDATE")
        w.pipelines.start_update.assert_called_once_with(pipeline_id="pipe-1")


class TestItReadsTheApiThatExists(unittest.TestCase):
    """Pinned against the installed SDK, not a mock.

    A MagicMock invents any attribute asked of it, so the suite passed happily
    while the script called `w.postgres.get_synced_table` — a method the SDK
    ships and the workspace has no route for. Only the real classes can say
    which call and which field are the right ones.
    """

    def test_the_getter_is_on_the_database_api(self):
        from databricks.sdk.service.database import DatabaseAPI

        self.assertTrue(hasattr(DatabaseAPI, "get_synced_database_table"))

    def test_the_status_field_is_the_database_models(self):
        import dataclasses

        from databricks.sdk.service.database import (
            SyncedDatabaseTable,
            SyncedTableStatus,
        )

        fields = {f.name for f in dataclasses.fields(SyncedDatabaseTable)}
        self.assertIn("data_synchronization_status", fields)
        self.assertNotIn("status", fields)
        status = {f.name for f in dataclasses.fields(SyncedTableStatus)}
        self.assertLessEqual({"detailed_state", "pipeline_id"}, status)

    def test_the_script_never_reaches_for_the_postgres_route(self):
        source = (REPO / "scripts" / "refresh_forward_sync.py").read_text()
        offenders = [
            line
            for line in source.splitlines()
            if "postgres.get_synced_table" in line
            and not line.lstrip().startswith("#")
            and "`" not in line
        ]
        self.assertEqual(offenders, [])


class TestGrantsAndNaming(unittest.TestCase):
    """The sync service owns what it creates, so grants follow every update."""

    def test_the_grants_name_the_deploys_own_schema(self):
        w = mock.MagicMock()
        w.current_user.me.return_value = SimpleNamespace(user_name="me@example.com")
        conn = mock.MagicMock()
        cursor = conn.__enter__.return_value.cursor.return_value.__enter__.return_value
        env = {
            "BUNDLE_VAR_lakebase_pg_host": "ep-x.database.example.com",
            "BUNDLE_VAR_lakebase_project_id": "lakercm-dev",
            "BUNDLE_VAR_lakebase_branch_id": "production",
        }
        with (
            mock.patch.dict(F.os.environ, env, clear=False),
            mock.patch.object(F, "psycopg", create=True),
            mock.patch.dict(
                sys.modules,
                {"psycopg": mock.MagicMock(connect=mock.MagicMock(return_value=conn))},
            ),
        ):
            F.grant_app_access(w, "lakercm_dev")
        statements = [c.args[0] for c in cursor.execute.call_args_list]
        self.assertEqual(
            statements,
            [
                'GRANT USAGE ON SCHEMA "lakercm_dev" TO PUBLIC',
                'GRANT SELECT ON ALL TABLES IN SCHEMA "lakercm_dev" TO PUBLIC',
            ],
        )
        endpoint = w.postgres.generate_database_credential.call_args.kwargs["endpoint"]
        self.assertEqual(
            endpoint,
            "projects/lakercm-dev/branches/production/endpoints/primary",
        )

    def test_it_skips_the_grants_before_the_host_exists(self):
        # The first dev deploy runs before sync_pg_host has a real host.
        w = mock.MagicMock()
        with mock.patch.dict(
            F.os.environ, {"BUNDLE_VAR_lakebase_pg_host": "PENDING"}, clear=False
        ):
            F.grant_app_access(w, "lakercm_dev")
        w.postgres.generate_database_credential.assert_not_called()

    def test_the_table_id_follows_the_schema(self):
        self.assertEqual(
            F.synced_table_id("cat", "lakercm_dev"),
            "cat.lakercm_dev.gold_extraction_labels_sync",
        )


if __name__ == "__main__":
    unittest.main()
