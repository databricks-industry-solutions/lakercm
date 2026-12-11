"""/health reports the ingest poll's last tick under details.ingest_poll.

Run from reviewer_app/ as the working directory:
  python3 -m unittest tests.test_health_ingest_poll

This block is read on a slot (the poll must say disabled there) and on dev
(oldest_waiting_age_s is the raw-drop SLO). It comes from memory: /health makes
no extra API call for it, and it is there even before the poll exists. Its
prep_holes are load_chunks' standing count and when it checked.
"""

from __future__ import annotations

import asyncio
import os
import sys
import types
import unittest
from unittest.mock import MagicMock

_REVIEWER_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REVIEWER_DIR not in sys.path:
    sys.path.insert(0, _REVIEWER_DIR)

from tests._isolation import IsolatedModules  # noqa: E402

_ISOLATION = IsolatedModules()
health = None
deps = None
ingest_poll = None


def _install_config_stub() -> None:
    cfg = types.ModuleType("config")

    class _Settings:
        catalog = "test_catalog"
        lakercm_schema = "test_schema"
        # Required by services.lakehouse_db at import time (routes.health ->
        # dependencies -> lakehouse_db); this test never reads them.
        auto_verdict_threshold = 0.85
        automated_reviewer_email = "<automated>"

    cfg.settings = _Settings()  # type: ignore[attr-defined]
    sys.modules["config"] = cfg


def setUpModule():
    global health, deps, ingest_poll
    _ISOLATION.start(purge_first_party=True)
    _install_config_stub()
    import dependencies as _deps
    import routes.health as _health
    import services.ingest_poll as _ip

    health, deps, ingest_poll = _health, _deps, _ip


def tearDownModule():
    _ISOLATION.stop()


def _db():
    db = MagicMock()
    db.health_check.return_value = True
    db.gold_sync_available.return_value = True
    return db


class HealthIngestPollTest(unittest.TestCase):
    def tearDown(self):
        deps.ingest_poll = None

    def _details(self):
        response = asyncio.run(health.health_check(db=_db(), workspace=MagicMock()))
        return response.status, response.details

    def test_a_slot_s_poll_says_disabled_and_why(self):
        client = MagicMock()
        deps.ingest_poll = ingest_poll.IngestPoll(
            client,
            job_id=4242,
            directory="/Volumes/c/s/documents_input",
            interval_s=120,
            disabled_reason="preview slot: its service principal can't run dev's job",
        )
        status, details = self._details()
        self.assertEqual(status, "healthy")
        block = details["ingest_poll"]
        self.assertFalse(block["enabled"])
        self.assertIn("preview slot", block["disabled_reason"])
        self.assertEqual(block["interval_s"], 0)
        client.jobs.list_runs.assert_not_called()
        client.files.list_directory_contents.assert_not_called()

    def test_an_enabled_poll_shows_its_last_tick(self):
        poll = ingest_poll.IngestPoll(
            MagicMock(),
            job_id=4242,
            directory="/Volumes/c/s/documents_input",
            interval_s=120,
        )
        poll._status.update(files_waiting=2, oldest_waiting_age_s=95.0)
        deps.ingest_poll = poll
        _status, details = self._details()
        block = details["ingest_poll"]
        self.assertTrue(block["enabled"])
        self.assertEqual(block["interval_s"], 120)
        self.assertEqual(block["files_waiting"], 2)
        self.assertEqual(block["oldest_waiting_age_s"], 95.0)
        # Where the watermark stands and how many runs failed in a row.
        self.assertIn("watermark_at", block)
        self.assertIn("consecutive_failures", block)

    def test_the_standing_prep_holes_and_when_they_were_checked(self):
        # From the latest finished run's load_chunks output, which the
        # poll's tick reads (Jobs API); /health itself makes no call for it.
        client = MagicMock()
        poll = ingest_poll.IngestPoll(
            client,
            job_id=4242,
            directory="/Volumes/c/s/documents_input",
            interval_s=120,
        )
        poll._status["prep_holes"].update(
            standing=1,
            new=None,
            new_hole_check="skipped",
            repaired=2,
            run_id=7,
            checked_at="2026-11-24T16:00:00+00:00",
        )
        deps.ingest_poll = poll
        response = asyncio.run(health.health_check(db=_db(), workspace=client))
        holes = response.details["ingest_poll"]["prep_holes"]
        self.assertEqual(holes["standing"], 1)
        self.assertIsNone(holes["new"])
        self.assertEqual(holes["new_hole_check"], "skipped")
        self.assertEqual(holes["checked_at"], "2026-11-24T16:00:00+00:00")
        self.assertIn('"prep_holes":{"standing":1', response.model_dump_json())
        client.jobs.get_run.assert_not_called()
        client.jobs.get_run_output.assert_not_called()

    def test_before_the_poll_exists_health_still_answers(self):
        deps.ingest_poll = None
        status, details = self._details()
        self.assertEqual(status, "healthy")
        self.assertEqual(
            details["ingest_poll"], {"enabled": False, "disabled_reason": "not started"}
        )


if __name__ == "__main__":
    unittest.main()
