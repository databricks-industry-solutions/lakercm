"""The Lakebase monitor makes no DB call while the endpoint is idle.

Run from reviewer_app/ as the working directory:
  python3 -m unittest tests.test_lakebase_monitor_idle

Why this exists. lakebase_monitor polls the endpoint every 30 s and records
each state change in public.lakebase_events. It wrote the ACTIVE -> IDLE event
the moment it saw IDLE. That write opened a Postgres connection, and a
connection is what wakes a suspended endpoint. So the reviewer re-woke its own
endpoint within one poll of every suspend, and the endpoint rarely stayed at
zero. The cold-start history it recorded was mostly its own doing.

The monitor now holds an event seen while the compute isn't known to be up. It
writes the event, with the time it was seen, before the wake event, on the
next poll that sees ACTIVE or INIT. A failed API read, a missing state and
DEGRADED don't count as up. An event stays held until its INSERT succeeds. A
write that fails during the wake, which is when the flush runs, is retried in
order on a later awake poll, and the queue is capped. The cold-start clock
starts at the last IDLE poll, so cold_start_seconds is the wake time, not the
idle period.
"""

from __future__ import annotations

import asyncio
import json
import os
import sys
import types
import unittest
from datetime import datetime, timedelta, timezone
from unittest import mock

_APP_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _APP_DIR not in sys.path:
    sys.path.insert(0, _APP_DIR)

from tests._isolation import IsolatedModules  # noqa: E402

ENDPOINT = "projects/p/branches/pv1/endpoints/e"
T0 = datetime(2026, 11, 20, 22, 0, 0, tzinfo=timezone.utc)

_ISOLATION = IsolatedModules()
lakebase_monitor = None
_deps = None


def setUpModule():
    global lakebase_monitor, _deps
    _ISOLATION.start(fresh=("dependencies", "services.lakebase_monitor"))
    # The real dependencies module builds the app's clients. The monitor only
    # reads dependencies.lakercm_db.
    _deps = types.ModuleType("dependencies")
    _deps.lakercm_db = None  # type: ignore[attr-defined]
    sys.modules["dependencies"] = _deps
    import services.lakebase_monitor as _mod

    lakebase_monitor = _mod


def tearDownModule():
    _ISOLATION.stop()


class _FakeDb:
    """Records every query. The monitor only checks that a pool exists.

    `attempts` has every call, `calls` only the ones that succeeded. Set
    `fail_next` to fail that many calls, the way a write during a wake can.
    """

    pool = object()

    def __init__(self):
        self.attempts = []
        self.calls = []
        self.timeouts = []  # each attempt's timeout_s
        self.fail_next = 0

    def _execute_query(self, query, params=None, fetch=True, *, timeout_s=None):
        self.attempts.append((query, params, fetch))
        self.timeouts.append(timeout_s)
        if self.fail_next > 0:
            self.fail_next -= 1
            raise RuntimeError("couldn't get a connection after 30.00 sec")
        self.calls.append((query, params, fetch))
        return []


def _endpoint(state):
    current = types.SimpleNamespace(value=state) if state else None
    status = types.SimpleNamespace(
        current_state=current,
        autoscaling_limit_min_cu=0.5,
        autoscaling_limit_max_cu=2.0,
    )
    spec = types.SimpleNamespace(
        endpoint_type=types.SimpleNamespace(value="ENDPOINT_TYPE_READ_WRITE"),
        disabled=False,
    )
    return types.SimpleNamespace(status=status, spec=spec)


class MonitorIdleTests(unittest.TestCase):
    def setUp(self):
        self.db = _FakeDb()
        _deps.lakercm_db = self.db
        self.addCleanup(setattr, _deps, "lakercm_db", None)
        self.ws = mock.MagicMock()
        self.monitor = lakebase_monitor.LakebaseMonitor(
            workspace_client=self.ws, endpoint_name=ENDPOINT
        )

    def _tick(self, state, *, at_s, error=None):
        """One poll, `at_s` seconds after T0, on both the wall and monotonic clocks."""
        if error is not None:
            self.ws.postgres.get_endpoint.side_effect = error
        else:
            self.ws.postgres.get_endpoint.side_effect = None
            self.ws.postgres.get_endpoint.return_value = _endpoint(state)
        clock = types.SimpleNamespace(monotonic=lambda: 1000.0 + at_s)
        with (
            mock.patch.object(lakebase_monitor, "time", clock),
            mock.patch.object(
                lakebase_monitor,
                "_utcnow",
                return_value=T0 + timedelta(seconds=at_s),
                create=True,  # so the same tests also run against the old monitor
            ),
        ):
            asyncio.run(self.monitor._tick())

    def _inserts(self):
        out = []
        for query, params, fetch in self.db.calls:
            self.assertIn("INSERT INTO public.lakebase_events", query)
            self.assertIn("(ts, endpoint_name,", " ".join(query.split()))
            self.assertFalse(fetch)
            ts, endpoint, prev_state, new_state, cold_start, metadata = params
            self.assertEqual(endpoint, ENDPOINT)
            self.assertEqual(json.loads(metadata)["min_cu"], 0.5)
            out.append((ts, prev_state, new_state, cold_start))
        return out

    def test_an_active_to_idle_poll_makes_no_db_call(self):
        self.monitor._last_state = "ACTIVE"

        self._tick("IDLE", at_s=0)
        self._tick("IDLE", at_s=30)
        self._tick("IDLE", at_s=60)

        self.assertEqual(self.db.attempts, [])

    def test_the_next_awake_poll_writes_the_idle_event_first_with_its_own_time(
        self,
    ):
        self.monitor._last_state = "ACTIVE"

        self._tick("IDLE", at_s=0)
        self._tick("IDLE", at_s=600)
        self._tick("IDLE", at_s=630)
        self.assertEqual(self.db.attempts, [])
        self._tick("ACTIVE", at_s=645)

        self.assertEqual(
            self._inserts(),
            [
                (T0, "ACTIVE", "IDLE", None),
                # The wake is timed from the last IDLE poll (630 s), not the
                # first (0 s): 15 s, not 645 s.
                (T0 + timedelta(seconds=645), "IDLE", "ACTIVE", 15.0),
            ],
        )

    def test_an_api_error_or_an_unknown_state_does_not_flush(self):
        self.monitor._last_state = "ACTIVE"
        self._tick("IDLE", at_s=0)

        with self.assertRaises(RuntimeError):
            self._tick(None, at_s=30, error=RuntimeError("503 from the API"))
        self._tick(None, at_s=60)  # a response with no current_state
        self._tick("DEGRADED", at_s=90)
        self.assertEqual(self.db.attempts, [])

        self._tick("INIT", at_s=120)  # INIT counts: the compute is starting

        self.assertEqual(
            [(prev, new) for _, prev, new, _ in self._inserts()],
            [("ACTIVE", "IDLE"), ("IDLE", "DEGRADED"), ("DEGRADED", "INIT")],
        )
        self.assertEqual(
            [ts for ts, _, _, _ in self._inserts()],
            [T0, T0 + timedelta(seconds=90), T0 + timedelta(seconds=120)],
        )

    def test_a_change_while_awake_is_written_at_once(self):
        self.monitor._last_state = None  # a fresh table: no event yet

        self._tick("ACTIVE", at_s=0)

        self.assertEqual(self._inserts(), [(T0, None, "ACTIVE", None)])

    def test_the_monitor_s_reads_and_writes_carry_its_own_bound(self):
        # Db_monitor_timeout_seconds, not the request bound.
        with mock.patch.object(
            lakebase_monitor.settings, "db_monitor_timeout_seconds", 4.25
        ):
            self.monitor._read_last_state_from_db()
            self.monitor._last_state = None
            self._tick("ACTIVE", at_s=0)

        self.assertEqual(len(self.db.attempts), 2)
        self.assertIn("SELECT new_state", self.db.attempts[0][0])
        self.assertIn("INSERT INTO public.lakebase_events", self.db.attempts[1][0])
        self.assertEqual(self.db.timeouts, [4.25, 4.25])

    def test_a_held_event_is_written_once(self):
        self.monitor._last_state = "ACTIVE"
        self._tick("IDLE", at_s=0)
        self._tick("ACTIVE", at_s=30)
        self._tick("ACTIVE", at_s=60)

        self.assertEqual(len(self.db.attempts), 2)
        self.assertEqual(len(self.db.calls), 2)
        self.assertEqual(self.monitor._pending, [])

    def test_a_write_that_fails_during_the_wake_is_retried_in_order(self):
        self.monitor._last_state = "ACTIVE"
        self._tick("IDLE", at_s=0)

        self.db.fail_next = 1  # the endpoint is still waking
        self._tick("INIT", at_s=600)
        self.assertEqual(len(self.db.attempts), 1)  # stopped at the failure
        self.assertEqual(self.db.calls, [])

        self._tick("ACTIVE", at_s=630)

        self.assertEqual(
            [(ts, prev, new) for ts, prev, new, _ in self._inserts()],
            [
                (T0, "ACTIVE", "IDLE"),  # the first-seen time, not the retry's
                (T0 + timedelta(seconds=600), "IDLE", "INIT"),
                (T0 + timedelta(seconds=630), "INIT", "ACTIVE"),
            ],
        )
        self.assertEqual(self.monitor._pending, [])

    def test_an_unchanged_active_poll_retries_held_events(self):
        self.monitor._last_state = "ACTIVE"
        self._tick("IDLE", at_s=0)
        self.db.fail_next = 1
        self._tick("ACTIVE", at_s=30)
        self.assertEqual(self.db.calls, [])

        self._tick("ACTIVE", at_s=60)  # no state change

        self.assertEqual(
            [(prev, new) for _, prev, new, _ in self._inserts()],
            [("ACTIVE", "IDLE"), ("IDLE", "ACTIVE")],
        )

    def test_held_events_are_not_retried_unless_the_compute_is_up(self):
        self.monitor._last_state = "ACTIVE"
        self._tick("IDLE", at_s=0)
        self.db.fail_next = 1
        self._tick("INIT", at_s=30)
        self.assertEqual(len(self.db.attempts), 1)

        self._tick("DEGRADED", at_s=60)
        with self.assertRaises(RuntimeError):
            self._tick(None, at_s=90, error=RuntimeError("503 from the API"))
        self._tick(None, at_s=120)  # no current_state
        self._tick("IDLE", at_s=150)
        self.assertEqual(len(self.db.attempts), 1)  # no retry on any of them

        self._tick("ACTIVE", at_s=180)

        self.assertEqual(
            [(prev, new) for _, prev, new, _ in self._inserts()],
            [
                ("ACTIVE", "IDLE"),
                ("IDLE", "INIT"),
                ("INIT", "DEGRADED"),
                ("DEGRADED", "IDLE"),
                ("IDLE", "ACTIVE"),
            ],
        )

    def test_events_wait_for_the_pool(self):
        _deps.lakercm_db = None  # the reviewer's DB layer isn't up yet
        self.monitor._last_state = "ACTIVE"
        self._tick("IDLE", at_s=0)
        self._tick("ACTIVE", at_s=30)
        self.assertEqual(len(self.monitor._pending), 2)

        _deps.lakercm_db = self.db
        self._tick("ACTIVE", at_s=60)

        self.assertEqual(
            [(prev, new) for _, prev, new, _ in self._inserts()],
            [("ACTIVE", "IDLE"), ("IDLE", "ACTIVE")],
        )

    def test_the_held_queue_is_capped_and_drops_the_oldest(self):
        self.monitor._last_state = "ACTIVE"
        with mock.patch.object(lakebase_monitor, "MAX_HELD_EVENTS", 3):
            with self.assertLogs("services.lakebase_monitor", "WARNING") as logs:
                for i, state in enumerate(["IDLE", "DEGRADED", "IDLE", "DEGRADED"]):
                    self._tick(state, at_s=30 * i)

        self.assertEqual(
            [(e["prev_state"], e["new_state"]) for e in self.monitor._pending],
            [("IDLE", "DEGRADED"), ("DEGRADED", "IDLE"), ("IDLE", "DEGRADED")],
        )
        self.assertIn("dropped the oldest (ACTIVE -> IDLE", logs.output[0])
        self.assertEqual(self.db.attempts, [])


if __name__ == "__main__":
    unittest.main()
