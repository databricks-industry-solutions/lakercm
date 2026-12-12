"""Unit tests for scripts/_warehouse_sql.py.

Run from the repo root:

  python3 -m unittest scripts.tests.test_warehouse_sql

find_warehouse_id is the one gate every provisioning script (grants, seeds,
semantic and governance layers) passes through, so it must refuse the read-only
Lakehouse//RT warehouse. The workspace client is a fake: no network.
"""

from __future__ import annotations

import os
import sys
import types
import unittest

_SCRIPTS_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, _SCRIPTS_DIR)

import _warehouse_sql as W  # noqa: E402


def _client(warehouses: dict[str, str]):
    """A fake WorkspaceClient over {name: raw warehouse_type}."""
    listed = [types.SimpleNamespace(name=name, id=f"id-{name}") for name in warehouses]
    by_id = {f"id-{name}": kind for name, kind in warehouses.items()}
    return types.SimpleNamespace(
        warehouses=types.SimpleNamespace(list=lambda: listed),
        api_client=types.SimpleNamespace(
            do=lambda method, path: {"warehouse_type": by_id[path.rsplit("/", 1)[1]]}
        ),
    )


class TestFindWarehouseId(unittest.TestCase):
    def test_a_standard_warehouse_resolves(self):
        w = _client({"std": "PRO", "classic": "CLASSIC"})
        self.assertEqual(W.find_warehouse_id(w, "std"), "id-std")
        self.assertEqual(W.find_warehouse_id(w, "classic"), "id-classic")

    def test_the_rt_warehouse_is_refused(self):
        # It reads back as REALTIME, and runs some writes it should reject.
        w = _client({"rt": "REALTIME"})
        with self.assertRaises(SystemExit) as caught:
            W.find_warehouse_id(w, "rt")
        self.assertIn("REALTIME", str(caught.exception.code))

    def test_an_unknown_type_is_refused(self):
        w = _client({"odd": ""})
        with self.assertRaises(SystemExit):
            W.find_warehouse_id(w, "odd")

    def test_a_missing_warehouse_exits_with_guidance(self):
        with self.assertRaises(SystemExit) as caught:
            W.find_warehouse_id(_client({}), "nope")
        self.assertIn("foundation bundle deploy", str(caught.exception.code))


if __name__ == "__main__":
    unittest.main()
