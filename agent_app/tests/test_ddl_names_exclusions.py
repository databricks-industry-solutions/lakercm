"""The drift guard's pipeline-folder exclusions (tests/_ddl_names.py).

no_raw_text_leak's banned names come from the repo's DDL, and the drift guard
(test_leak_code_scorer.DriftGuards) fails when a pipeline file adds a name the
scorer's literal lacks. A folder in SCAN_EXCLUSIONS is skipped, with its
reason, until its names are reviewed. These tests pin that:

  * each entry is one existing folder under pipelines/ with a reason;
  * the exclusion is what keeps the guard green today: with it removed, the
    guard goes red on the denials names;
  * on a copy of the repo's DDL sources, a new SQL file inside an excluded
    folder leaves the guard green, and a new SQL file anywhere else under
    pipelines/ turns it red (a sibling folder whose name starts the same, or a
    folder of the same name elsewhere, included).

Run from agent_app/:  python3 -m pytest tests/test_ddl_names_exclusions.py
"""

from __future__ import annotations

import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

_AGENT_APP = Path(__file__).resolve().parents[1]
REPO = _AGENT_APP.parent
if str(_AGENT_APP) not in sys.path:
    sys.path.insert(0, str(_AGENT_APP))

import tests.test_leak_code_scorer as leak  # noqa: E402
from tests import _ddl_names  # noqa: E402
from tests._ddl_names import (  # noqa: E402
    PY_DDL_SOURCES,
    SCAN_EXCLUSIONS,
    ddl_names,
    pipeline_sql_files,
    sql_names,
)

DENIALS = "pipelines/denials"
DENIALS_REASON = (
    "denials names reach the banned set only once the review agent gets a "
    "read path to them"
)
GUARD = "test_the_table_names_are_the_repos_ddl_names_minus_the_allowed"

# A new pipeline file with names no literal holds.
PROBE_SQL = (
    "CREATE OR REFRESH MATERIALIZED VIEW zz_probe_table AS\n"
    "SELECT s.zz_probe_column AS zz_probe_alias FROM zz_probe_source s\n"
)
PROBE_NAMES = {"zz_probe_table", "zz_probe_column", "zz_probe_alias", "zz_probe_source"}


def run_guard(repo: Path) -> None:
    """test_leak_code_scorer's drift guard, reading `repo`'s DDL sources."""
    with mock.patch.object(leak, "ddl_names", lambda: ddl_names(repo)):
        getattr(leak.DriftGuards(GUARD), GUARD)()


def copy_ddl_sources(dst: Path) -> None:
    """The files ddl_names reads: pipelines/ and the PY_DDL_SOURCES files."""
    shutil.copytree(REPO / "pipelines", dst / "pipelines")
    for pattern in PY_DDL_SOURCES:
        for f in REPO.glob(pattern):
            target = dst / f.relative_to(REPO)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(f, target)


class TheEntries(unittest.TestCase):
    def test_the_denials_folder_is_excluded_with_d485s_reason(self):
        self.assertEqual(SCAN_EXCLUSIONS.get(DENIALS), DENIALS_REASON)

    def test_each_entry_is_one_existing_folder_under_pipelines_with_a_reason(self):
        self.assertTrue(SCAN_EXCLUSIONS)
        for folder, reason in SCAN_EXCLUSIONS.items():
            with self.subTest(folder=folder):
                self.assertRegex(folder, r"^pipelines(/[a-z0-9_]+)+$")
                self.assertTrue((REPO / folder).is_dir(), "a stale entry")
                self.assertTrue(list((REPO / folder).rglob("*.sql")), "no SQL")
                self.assertGreater(len(reason.split()), 5, "the reason says why")

    def test_the_scan_skips_the_denials_sql_and_reads_the_rest(self):
        scanned = set(pipeline_sql_files())
        denials = set((REPO / DENIALS).rglob("*.sql"))
        self.assertGreaterEqual(len(denials), 6)
        self.assertEqual(scanned & denials, set())
        outside = {
            f
            for f in (REPO / "pipelines").rglob("*.sql")
            if not any(f.is_relative_to(REPO / d) for d in SCAN_EXCLUSIONS)
        }
        self.assertEqual(scanned, outside)
        self.assertIn(REPO / "pipelines" / "silver" / "silver_doc_chunks.sql", scanned)


class TheRealRepo(unittest.TestCase):
    def test_the_denials_names_are_not_in_the_literal(self):
        files = sorted((REPO / DENIALS).rglob("*.sql"))
        names = set().union(*(sql_names(f.read_text(encoding="utf-8")) for f in files))
        missing = names - leak.CONSTANTS["TABLES_AND_COLUMNS"]
        for name in ("fact_claim_line", "ref_carc_rca", "claims_payer"):
            self.assertIn(name, missing)
        self.assertGreater(len(missing), 200)
        self.assertEqual(missing & ddl_names(), set())

    def test_without_the_exclusion_the_guard_is_red(self):
        run_guard(REPO)  # green as the repo stands
        with mock.patch.dict(_ddl_names.SCAN_EXCLUSIONS, clear=True):
            with self.assertRaises(AssertionError) as caught:
                run_guard(REPO)
        self.assertIn("'fact_claim_line'", str(caught.exception))


class ANewFile(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.repo = Path(tmp.name)
        copy_ddl_sources(self.repo)

    def add(self, rel: str) -> None:
        path = self.repo / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(PROBE_SQL, encoding="utf-8")

    def test_the_copy_reads_the_same_names_as_the_repo(self):
        self.assertEqual(ddl_names(self.repo), ddl_names())
        run_guard(self.repo)

    def test_inside_an_excluded_folder_leaves_the_guard_green(self):
        for rel in (f"{DENIALS}/zz_probe.sql", f"{DENIALS}/gold/sub/zz_probe.sql"):
            with self.subTest(rel=rel):
                self.add(rel)
                self.assertEqual(ddl_names(self.repo) & PROBE_NAMES, set())
                run_guard(self.repo)

    def test_at_once_only_the_excluded_folders_names_are_missing(self):
        # ag's 6232 (4): one file per place, each with its own names.
        places = {
            "pipelines/denials/zz_a.sql": "zz_in_denials",
            "pipelines/silver/zz_b.sql": "zz_in_silver",
            "pipelines/denials_more/zz_c.sql": "zz_in_denials_more",
            "pipelines/silver/denials/zz_d.sql": "zz_in_silver_denials",
        }
        for rel, table in places.items():
            path = self.repo / rel
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(
                f"CREATE OR REFRESH MATERIALIZED VIEW {table} AS\n"
                f"SELECT s.{table}_col FROM {table}_src s\n",
                encoding="utf-8",
            )
        added = ddl_names(self.repo) - ddl_names()
        want = {
            f"{t}{suffix}"
            for t in places.values()
            if t != "zz_in_denials"
            for suffix in ("", "_col", "_src")
        }
        self.assertEqual(added, want)

    def test_anywhere_else_under_pipelines_turns_the_guard_red(self):
        for rel in (
            "pipelines/silver/zz_probe.sql",
            "pipelines/zz_probe.sql",
            "pipelines/new_area/zz_probe.sql",
            "pipelines/denials_extra/zz_probe.sql",
            "pipelines/denials_more/zz_probe.sql",
            "pipelines/gold/denials/zz_probe.sql",
            "pipelines/silver/denials/zz_probe.sql",
        ):
            with self.subTest(rel=rel):
                self.add(rel)
                self.assertEqual(ddl_names(self.repo) & PROBE_NAMES, PROBE_NAMES)
                with self.assertRaises(AssertionError) as caught:
                    run_guard(self.repo)
                self.assertIn("zz_probe_table", str(caught.exception))
                (self.repo / rel).unlink()
                run_guard(self.repo)


if __name__ == "__main__":
    unittest.main()
