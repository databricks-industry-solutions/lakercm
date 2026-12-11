"""Unit tests for scripts/create_vector_index.py's existing-index path.

Run from the repo root:
    python3 -m unittest scripts.tests.test_create_vector_index
"""

from __future__ import annotations

import importlib.util
import sys
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

_HAVE_SDK = importlib.util.find_spec("databricks.sdk") is not None


@unittest.skipUnless(_HAVE_SDK, "databricks-sdk not installed")
class TestExistingIndex(unittest.TestCase):
    """A healthy index still syncing read as unavailable (seventh review), and a
    FAILED one then read as still syncing (eighth review)."""

    def setUp(self):
        import create_vector_index as cvi

        self.cvi = cvi

    def _run(self, *, ready, sync_error=None, raw_status=None, message=None):
        w = mock.MagicMock()
        status = w.vector_search_indexes.get_index.return_value.status
        status.ready = ready
        status.message = message
        if raw_status is None:
            w.api_client.do.side_effect = Exception("raw status unavailable")
        else:
            w.api_client.do.return_value = {"name": "c.s.idx", "status": raw_status}
        if sync_error is not None:
            w.vector_search_indexes.sync_index.side_effect = Exception(sync_error)
        ok = self.cvi.ensure_index(w, "c.s.idx", "endpoint", "c.s.ref_payer_policy")
        return ok, w.vector_search_indexes.sync_index

    def test_an_index_still_on_its_initial_sync_is_healthy_and_not_resynced(self):
        ok, sync = self._run(ready=False)
        self.assertTrue(ok)
        sync.assert_not_called()

    def test_a_building_index_with_a_detailed_state_is_still_healthy(self):
        ok, sync = self._run(
            ready=False,
            raw_status={
                "ready": False,
                "detailed_state": "PROVISIONING_INITIAL_SNAPSHOT",
                "message": "Index is being provisioned",
            },
        )
        self.assertTrue(ok)
        sync.assert_not_called()

    def test_a_failed_index_is_not_reported_as_still_syncing(self):
        # Eighth review: status.ready is False for a FAILED index too, so a
        # permanently broken index passed every deploy, --strict included.
        ok, sync = self._run(
            ready=False,
            raw_status={"ready": False, "detailed_state": "OFFLINE_FAILED"},
        )
        self.assertFalse(ok)
        sync.assert_not_called()

    def test_a_failure_message_counts_when_the_raw_status_is_unreadable(self):
        ok, _sync = self._run(
            ready=False, message="Index creation failed: embedding endpoint 403"
        )
        self.assertFalse(ok)

    def test_a_serving_index_whose_last_sync_failed_is_resynced_and_flagged(self):
        # Ninth review: a READY index keeps serving its last good sync after a
        # later sync fails, so the freshly merged policies may never reach it.
        ok, sync = self._run(
            ready=True,
            raw_status={"ready": True, "detailed_state": "ONLINE_PIPELINE_FAILED"},
        )
        self.assertFalse(ok)
        sync.assert_called_once_with("c.s.idx")

    def test_a_healthy_serving_index_is_resynced(self):
        ok, sync = self._run(
            ready=True,
            raw_status={"ready": True, "detailed_state": "ONLINE_NO_PENDING_UPDATE"},
        )
        self.assertTrue(ok)
        sync.assert_called_once_with("c.s.idx")

    def test_the_failure_check_reads_the_rest_status_of_this_index(self):
        w = mock.MagicMock()
        w.vector_search_indexes.get_index.return_value.status.ready = False
        w.api_client.do.return_value = {"status": {"detailed_state": "ONLINE"}}
        self.cvi.ensure_index(w, "c.s.idx", "endpoint", "c.s.ref_payer_policy")
        w.api_client.do.assert_called_once_with(
            "GET", "/api/2.0/vector-search/indexes/c.s.idx"
        )

    def test_a_ready_index_is_resynced(self):
        ok, sync = self._run(ready=True)
        self.assertTrue(ok)
        sync.assert_called_once_with("c.s.idx")

    def test_a_sync_already_in_progress_is_not_a_failure(self):
        ok, _sync = self._run(ready=True, sync_error="A sync is already in progress")
        self.assertTrue(ok)

    def test_an_initial_sync_still_initializing_is_not_a_failure(self):
        # The dev deploy after the one that created the index got this back.
        ok, _sync = self._run(
            ready=True,
            sync_error=(
                "Index is not ready to sync yet. Pipeline is in state "
                "INITIALIZING and needs to be in one of the following states "
                "to sync: COMPLETED, FAILED, CANCELED."
            ),
        )
        self.assertTrue(ok)

    def test_any_other_sync_error_still_fails(self):
        ok, _sync = self._run(ready=True, sync_error="PERMISSION_DENIED: no access")
        self.assertFalse(ok)


@unittest.skipUnless(_HAVE_SDK, "databricks-sdk not installed")
@unittest.skipUnless(_HAVE_SDK, "databricks-sdk not installed")
@unittest.skipUnless(_HAVE_SDK, "databricks-sdk not installed")
class TestLostSourceHistory(unittest.TestCase):
    """dev's index failed every sync from 2026-10-05 with
    VECTOR_SEARCH_SOURCE_HISTORY_OUT_OF_RETENTION, and every deploy re-requested
    a sync that failed the same way. Only recreating the index recovers it."""

    def setUp(self):
        import create_vector_index as cvi
        from databricks.sdk.errors import NotFound

        self.cvi, self.NotFound = cvi, NotFound

    def _client(self, error_message, *, delete_error=None):
        w = mock.MagicMock()
        index = mock.MagicMock()
        index.status.ready = True
        index.delta_sync_index_spec.pipeline_id = "pipe-1"
        # Present until deleted, then gone for the post-delete poll.
        w.vector_search_indexes.get_index.side_effect = [
            index,
            self.NotFound("gone"),
        ]
        w.api_client.do.return_value = {
            "status": {"ready": True, "detailed_state": "ONLINE_PIPELINE_FAILED"}
        }
        # The shape the SDK returns: the code sits in error.exceptions, while
        # the message is generic (the first version read only the message).
        exception = mock.MagicMock()
        exception.message = error_message
        event = mock.MagicMock()
        event.message = "Update 7a61c3 has failed. Failed to analyze flow."
        event.error.exceptions = [exception]
        w.pipelines.list_pipeline_events.return_value = iter([event])
        if delete_error is not None:
            w.vector_search_indexes.delete_index.side_effect = Exception(delete_error)
        return w

    def test_lost_history_recreates_the_index(self):
        w = self._client(
            "[DLT ERROR CODE: VECTOR_SEARCH_SOURCE_HISTORY_OUT_OF_RETENTION] Vector "
            "Search sync failed for index index-8514b9c3: the source table's change "
            "history is no longer available"
        )
        self.assertTrue(self.cvi.ensure_index(w, "c.s.idx", "ep", "c.s.t"))
        w.vector_search_indexes.delete_index.assert_called_once_with("c.s.idx")
        w.vector_search_indexes.create_index.assert_called_once()
        w.vector_search_indexes.sync_index.assert_not_called()

    def test_any_other_sync_failure_is_resynced_not_recreated(self):
        w = self._client("Embedding endpoint unavailable")
        self.assertFalse(self.cvi.ensure_index(w, "c.s.idx", "ep", "c.s.t"))
        w.vector_search_indexes.delete_index.assert_not_called()
        w.vector_search_indexes.sync_index.assert_called_once_with("c.s.idx")

    def test_a_failed_delete_reports_retrieval_unavailable(self):
        w = self._client(
            "VECTOR_SEARCH_SOURCE_HISTORY_OUT_OF_RETENTION", delete_error="denied"
        )
        self.assertFalse(self.cvi.ensure_index(w, "c.s.idx", "ep", "c.s.t"))
        w.vector_search_indexes.create_index.assert_not_called()


class TestEndpointCanUseGrant(unittest.TestCase):
    """The endpoint is a workspace object no UC grant reaches, so without this
    the agent queries a ready index and gets a permission error. It used to be a
    manual step on the grounds that mis-granting is worse than not granting --
    so the tests that matter are the ones pinning what it REFUSES to do.
    """

    def setUp(self):
        import create_vector_index as cvi

        self.cvi = cvi

    def _client(self, *, sp_exists=True, acl=None, ep_id="ep-1"):
        w = mock.MagicMock()
        w.vector_search_endpoints.get_endpoint.return_value.id = ep_id
        found = mock.MagicMock()
        found.application_id = "sp-agent" if sp_exists else "someone-else"
        w.service_principals.list.return_value = [found]
        w.permissions.get.return_value.access_control_list = acl or []
        return w

    def _entry(self, sp, *levels):
        e = mock.MagicMock()
        e.service_principal_name = sp
        e.all_permissions = [mock.MagicMock(permission_level=lv) for lv in levels]
        return e

    def test_it_grants_can_use_when_the_sp_has_nothing(self):
        w = self._client()
        self.cvi.ensure_endpoint_can_use(w, "ep", "sp-agent")
        w.permissions.update.assert_called_once()
        args, kwargs = w.permissions.update.call_args
        self.assertEqual(args[0], "vector-search-endpoints")
        self.assertEqual(args[1], "ep-1")
        acl = kwargs["access_control_list"]
        self.assertEqual(len(acl), 1)
        self.assertEqual(acl[0].service_principal_name, "sp-agent")
        self.assertEqual(str(acl[0].permission_level.value), "CAN_USE")

    def test_it_patches_rather_than_sets(self):
        # set() replaces the whole ACL and would strip the creator's CAN_MANAGE,
        # locking the object away from whoever re-runs this script.
        w = self._client()
        self.cvi.ensure_endpoint_can_use(w, "ep", "sp-agent")
        w.permissions.set.assert_not_called()

    def test_a_nonexistent_sp_is_refused_not_granted(self):
        # The real failure this guards: a target's AGENT_SP_CLIENT_ID named a
        # principal that is not a service principal in the workspace.
        # A phantom ACL entry looks like a successful grant forever.
        w = self._client(sp_exists=False)
        self.cvi.ensure_endpoint_can_use(w, "ep", "sp-agent")
        w.permissions.update.assert_not_called()

    def test_an_unverifiable_sp_is_refused(self):
        w = self._client()
        w.service_principals.list.side_effect = Exception("scim unavailable")
        self.cvi.ensure_endpoint_can_use(w, "ep", "sp-agent")
        w.permissions.update.assert_not_called()

    def test_no_sp_id_is_a_warning_not_a_grant(self):
        w = self._client()
        self.cvi.ensure_endpoint_can_use(w, "ep", "")
        w.permissions.update.assert_not_called()
        w.service_principals.list.assert_not_called()

    def test_an_existing_can_use_is_a_no_op(self):
        w = self._client(acl=[self._entry("sp-agent", "CAN_USE")])
        self.cvi.ensure_endpoint_can_use(w, "ep", "sp-agent")
        w.permissions.update.assert_not_called()

    def test_can_manage_subsumes_can_use(self):
        w = self._client(acl=[self._entry("sp-agent", "CAN_MANAGE")])
        self.cvi.ensure_endpoint_can_use(w, "ep", "sp-agent")
        w.permissions.update.assert_not_called()

    def test_another_principals_grant_does_not_count(self):
        w = self._client(acl=[self._entry("sp-someone-else", "CAN_MANAGE")])
        self.cvi.ensure_endpoint_can_use(w, "ep", "sp-agent")
        w.permissions.update.assert_called_once()

    def test_a_failed_grant_never_raises(self):
        # Advisory: the deploy already succeeded and the agent degrades to an
        # explicit "retrieval unavailable", so a permissions blip must not fail it.
        w = self._client()
        w.permissions.update.side_effect = Exception("403")
        self.cvi.ensure_endpoint_can_use(w, "ep", "sp-agent")  # must not raise

    def test_an_endpoint_without_an_id_is_skipped(self):
        w = self._client(ep_id=None)
        self.cvi.ensure_endpoint_can_use(w, "ep", "sp-agent")
        w.permissions.update.assert_not_called()


class TestOnlyNotFoundMeansAbsent(unittest.TestCase):
    """Ninth review: ANY lookup error read as "absent", so a permission error or
    an exhausted retry on an endpoint that exists tried to create it, failed
    with "already exists", and reported retrieval unavailable."""

    def setUp(self):
        import create_vector_index as cvi
        from databricks.sdk.errors import NotFound, PermissionDenied

        self.cvi, self.NotFound, self.PermissionDenied = cvi, NotFound, PermissionDenied

    def test_a_missing_endpoint_is_created(self):
        w = mock.MagicMock()
        online = mock.MagicMock()
        online.endpoint_status.state = "ONLINE"
        w.vector_search_endpoints.get_endpoint.side_effect = [
            self.NotFound("no such endpoint"),
            online,
        ]
        self.assertTrue(self.cvi.ensure_endpoint(w, "ep", wait_seconds=30))
        w.vector_search_endpoints.create_endpoint.assert_called_once()

    def test_an_unreadable_endpoint_is_not_recreated(self):
        w = mock.MagicMock()
        w.vector_search_endpoints.get_endpoint.side_effect = self.PermissionDenied(
            "no access"
        )
        self.assertFalse(self.cvi.ensure_endpoint(w, "ep", wait_seconds=30))
        w.vector_search_endpoints.create_endpoint.assert_not_called()

    def test_a_missing_index_is_created(self):
        w = mock.MagicMock()
        w.vector_search_indexes.get_index.side_effect = self.NotFound("no such index")
        self.assertTrue(self.cvi.ensure_index(w, "c.s.idx", "ep", "c.s.t"))
        w.vector_search_indexes.create_index.assert_called_once()

    def test_an_unreadable_index_is_not_recreated(self):
        w = mock.MagicMock()
        w.vector_search_indexes.get_index.side_effect = self.PermissionDenied(
            "no access"
        )
        self.assertFalse(self.cvi.ensure_index(w, "c.s.idx", "ep", "c.s.t"))
        w.vector_search_indexes.create_index.assert_not_called()


if __name__ == "__main__":
    unittest.main()
