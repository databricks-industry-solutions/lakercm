"""Unit tests for scripts/archive_ingested_documents.py.

Run from the repo root:
    python3 -m unittest scripts.tests.test_archive_ingested_documents

The guard worth testing is the DESTINATION. bronze reads
`STREAM read_files('<documents_input>/', pathGlobFilter => '*.{pdf,png,...}')`:
read_files recurses and the glob matches the FILENAME, not the path, so an archive
folder inside the input volume still matches it. Auto Loader keys its checkpoint on
the file PATH, so every moved file would look brand new and be re-parsed through
ai_parse_document -- archiving into the input volume costs MORE than leaving the
files alone. A script that got this wrong would look like it worked.
"""

from __future__ import annotations

import importlib.util
import io
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT = REPO_ROOT / "scripts" / "archive_ingested_documents.py"

_spec = importlib.util.spec_from_file_location("archive_ingested_documents", SCRIPT)
arch = importlib.util.module_from_spec(_spec)
sys.modules["archive_ingested_documents"] = arch
_spec.loader.exec_module(arch)


def _entry(name, directory=False):
    return SimpleNamespace(
        name=name, path=f"/Volumes/c/s/documents_input/{name}", is_directory=directory
    )


class TestTheDestinationGuard(unittest.TestCase):
    def test_an_archive_inside_the_ingest_path_is_refused(self):
        argv = [
            "prog",
            "--catalog",
            "c",
            "--schema",
            "s",
            "--warehouse-id",
            "w1",
            "--archive-volume",
            "documents_input/_archive",
            "--apply",
        ]
        with mock.patch.object(sys, "argv", argv):
            rc = arch.main()
        self.assertEqual(rc, 2, "a nested archive must abort, not proceed")

    def test_a_separate_volume_is_accepted(self):
        self.assertFalse(
            arch._volume_path("c", "s", "documents_archive").startswith(
                arch._volume_path("c", "s", "documents_input") + "/"
            )
        )


class TestItOnlyMovesIngestedFiles(unittest.TestCase):
    """A document bronze has NOT parsed must never leave the landing zone."""

    def setUp(self):
        # These cover the moves; TestTheManifestRecordsTheMove covers the marker.
        patcher = mock.patch.object(arch, "ensure_archived_column", return_value=False)
        patcher.start()
        self.addCleanup(patcher.stop)

    def _run(self, listed, ingested, extra=()):
        w = mock.MagicMock()
        w.files.list_directory_contents.return_value = listed
        argv = [
            "prog",
            "--catalog",
            "c",
            "--schema",
            "s",
            "--warehouse-id",
            "w1",
            *extra,
        ]
        with (
            mock.patch.object(arch, "WorkspaceClient", create=True, return_value=w),
            mock.patch("databricks.sdk.WorkspaceClient", return_value=w),
            mock.patch.object(arch, "ingested_basenames", return_value=ingested),
            mock.patch.object(sys, "argv", argv),
        ):
            rc = arch.main()
        return rc, w

    def test_a_dry_run_moves_nothing(self):
        rc, w = self._run([_entry("a.pdf"), _entry("b.pdf")], {"a.pdf", "b.pdf"})
        self.assertEqual(rc, 0)
        w.files.delete.assert_not_called()
        w.files.upload.assert_not_called()

    def test_apply_moves_only_the_ingested_one(self):
        rc, w = self._run(
            [_entry("ingested.pdf"), _entry("brand_new.pdf")],
            {"ingested.pdf"},
            extra=("--apply",),
        )
        self.assertEqual(rc, 0)
        deleted = [c.args[0] for c in w.files.delete.call_args_list]
        self.assertEqual(len(deleted), 1)
        self.assertIn("ingested.pdf", deleted[0])
        self.assertTrue(all("brand_new" not in d for d in deleted))

    def test_it_deletes_only_after_a_successful_upload(self):
        # Copy-then-delete: an interrupted run must leave the file readable in ONE
        # place, never neither.
        w = mock.MagicMock()
        w.files.list_directory_contents.return_value = [_entry("a.pdf")]
        w.files.upload.side_effect = RuntimeError("upload died")
        argv = [
            "prog",
            "--catalog",
            "c",
            "--schema",
            "s",
            "--warehouse-id",
            "w1",
            "--apply",
        ]
        with (
            mock.patch("databricks.sdk.WorkspaceClient", return_value=w),
            mock.patch.object(arch, "ingested_basenames", return_value={"a.pdf"}),
            mock.patch.object(sys, "argv", argv),
        ):
            rc = arch.main()
        self.assertEqual(rc, 1, "a failed move must be reported as failure")
        w.files.delete.assert_not_called()

    def test_directories_are_skipped(self):
        rc, w = self._run(
            [_entry("sub", directory=True), _entry("a.pdf")],
            {"a.pdf", "sub"},
            extra=("--apply",),
        )
        deleted = [c.args[0] for c in w.files.delete.call_args_list]
        self.assertEqual(len(deleted), 1)
        self.assertIn("a.pdf", deleted[0])

    def test_limit_caps_the_batch(self):
        rc, w = self._run(
            [_entry(f"{i}.pdf") for i in range(10)],
            {f"{i}.pdf" for i in range(10)},
            extra=("--apply", "--limit", "3"),
        )
        self.assertEqual(len(w.files.delete.call_args_list), 3)

    def test_copy_still_precedes_delete_under_parallelism(self):
        # The ordering guarantee must survive the thread pool: a file may only be
        # deleted after its upload succeeded, or an interrupted run loses it.
        order = []
        w = mock.MagicMock()
        w.files.list_directory_contents.return_value = [
            _entry(f"{i}.pdf") for i in range(6)
        ]
        w.files.upload.side_effect = lambda *a, **k: order.append(("upload", a[0]))
        w.files.delete.side_effect = lambda p: order.append(("delete", p))
        argv = [
            "prog",
            "--catalog",
            "c",
            "--schema",
            "s",
            "--warehouse-id",
            "w1",
            "--apply",
            "--workers",
            "4",
        ]
        with (
            mock.patch("databricks.sdk.WorkspaceClient", return_value=w),
            mock.patch.object(
                arch, "ingested_basenames", return_value={f"{i}.pdf" for i in range(6)}
            ),
            mock.patch.object(sys, "argv", argv),
        ):
            rc = arch.main()
        self.assertEqual(rc, 0)
        self.assertEqual(len([o for o in order if o[0] == "delete"]), 6)
        # For each file, its upload is recorded before its delete.
        for i in range(6):
            ups = [
                n
                for n, (kind, path) in enumerate(order)
                if kind == "upload" and f"{i}.pdf" in path
            ]
            dels = [
                n
                for n, (kind, path) in enumerate(order)
                if kind == "delete" and f"{i}.pdf" in path
            ]
            self.assertTrue(
                ups and dels and ups[0] < dels[0], f"{i}.pdf deleted before upload"
            )

    def test_workers_is_floored_at_one(self):
        # --workers 0 must not produce a pool of zero threads.
        w = mock.MagicMock()
        w.files.list_directory_contents.return_value = [_entry("a.pdf")]
        argv = [
            "prog",
            "--catalog",
            "c",
            "--schema",
            "s",
            "--warehouse-id",
            "w1",
            "--apply",
            "--workers",
            "0",
        ]
        with (
            mock.patch("databricks.sdk.WorkspaceClient", return_value=w),
            mock.patch.object(arch, "ingested_basenames", return_value={"a.pdf"}),
            mock.patch.object(sys, "argv", argv),
        ):
            rc = arch.main()
        self.assertEqual(rc, 0)

    def test_a_missing_catalog_aborts(self):
        with (
            mock.patch.object(sys, "argv", ["prog", "--schema", "s"]),
            mock.patch.dict("os.environ", {"BUNDLE_VAR_catalog": ""}, clear=False),
        ):
            rc = arch.main()
        self.assertEqual(rc, 2)


def _volumes(input_names, archive_names):
    """A fake client whose two volumes list the given file names."""
    w = mock.MagicMock()

    def listing(path):
        names = input_names if path.endswith("/documents_input") else archive_names
        return [
            SimpleNamespace(name=n, path=f"{path}/{n}", is_directory=False)
            for n in names
        ]

    w.files.list_directory_contents.side_effect = listing
    return w


class TestTheManifestRecordsTheMove(unittest.TestCase):
    """dev, 2026-10-07: a full refresh rebuilt bronze from the input volume
    alone, and the ingest alert read all 5,810 archived documents as generated
    but never ingested. The manifest now records the move itself."""

    ARGV = ["prog", "--catalog", "c", "--schema", "s", "--warehouse-id", "w1"]

    def _main(self, w, extra, ingested=frozenset(), has_manifest=True):
        with (
            mock.patch("databricks.sdk.WorkspaceClient", return_value=w),
            mock.patch.object(arch, "ingested_basenames", return_value=set(ingested)),
            mock.patch.object(
                arch, "ensure_archived_column", return_value=has_manifest
            ) as ensure,
            mock.patch.object(arch, "mark_manifest") as mark,
            mock.patch.object(sys, "argv", [*self.ARGV, *extra]),
        ):
            rc = arch.main()
        return rc, ensure, mark

    def test_moved_documents_are_marked_archived(self):
        w = _volumes(["done.pdf", "new.pdf"], [])
        rc, _ensure, mark = self._main(w, ("--apply",), ingested={"done.pdf"})
        self.assertEqual(rc, 0)
        mark.assert_called_once()
        self.assertEqual(sorted(mark.call_args.args[4]), ["done.pdf"])
        self.assertIs(mark.call_args.kwargs["archived"], True)

    def test_a_dry_run_marks_nothing(self):
        w = _volumes(["done.pdf"], [])
        _rc, ensure, mark = self._main(w, (), ingested={"done.pdf"})
        ensure.assert_not_called()
        mark.assert_not_called()

    def test_a_failed_move_is_not_marked(self):
        w = _volumes(["done.pdf"], [])
        w.files.upload.side_effect = RuntimeError("upload died")
        rc, _ensure, mark = self._main(w, ("--apply",), ingested={"done.pdf"})
        self.assertEqual(rc, 1)
        mark.assert_not_called()

    def test_an_environment_without_a_manifest_moves_and_marks_nothing_else(self):
        w = _volumes(["done.pdf"], [])
        rc, _ensure, mark = self._main(
            w, ("--apply",), ingested={"done.pdf"}, has_manifest=False
        )
        self.assertEqual(rc, 0)
        w.files.delete.assert_called_once()
        mark.assert_not_called()

    def test_a_failed_mark_says_how_to_recover(self):
        w = _volumes(["done.pdf"], [])
        err = io.StringIO()
        with (
            mock.patch("databricks.sdk.WorkspaceClient", return_value=w),
            mock.patch.object(arch, "ingested_basenames", return_value={"done.pdf"}),
            mock.patch.object(arch, "ensure_archived_column", return_value=True),
            mock.patch.object(arch, "mark_manifest", side_effect=SystemExit(1)),
            mock.patch.object(sys, "argv", [*self.ARGV, "--apply"]),
            mock.patch.object(sys, "stderr", err),
        ):
            with self.assertRaises(SystemExit):
                arch.main()
        self.assertIn("--reconcile-manifest --apply", err.getvalue())

    def test_reconcile_marks_archive_only_files_and_clears_restored_ones(self):
        # The 100 restored family documents sit in both volumes: they are back
        # in the input volume, so they must read as not archived.
        w = _volumes(["restored.pdf"], ["restored.pdf", "gone.pdf", "gone2.pdf"])
        rc, _ensure, mark = self._main(w, ("--reconcile-manifest", "--apply"))
        self.assertEqual(rc, 0)
        calls = [(sorted(c.args[4]), c.kwargs["archived"]) for c in mark.call_args_list]
        self.assertEqual(
            calls, [(["gone.pdf", "gone2.pdf"], True), (["restored.pdf"], False)]
        )
        w.files.delete.assert_not_called()
        w.files.upload.assert_not_called()

    def test_reconcile_is_a_dry_run_without_apply(self):
        w = _volumes(["a.pdf"], ["b.pdf"])
        rc, ensure, mark = self._main(w, ("--reconcile-manifest",))
        self.assertEqual(rc, 0)
        ensure.assert_not_called()
        mark.assert_not_called()


class TestTheMarkerSql(unittest.TestCase):
    def test_each_statement_touches_only_rows_whose_marker_is_wrong(self):
        (setting,) = arch.mark_archived_sql("c", "s", ["a.pdf"], archived=True)
        (clearing,) = arch.mark_archived_sql("c", "s", ["a.pdf"], archived=False)
        self.assertIn(
            "SET archived_at = current_timestamp() WHERE archived_at IS NULL", setting
        )
        self.assertIn("SET archived_at = NULL WHERE archived_at IS NOT NULL", clearing)

    def test_names_are_batched(self):
        names = [f"{i}.pdf" for i in range(arch.MARK_BATCH * 2 + 1)]
        self.assertEqual(len(arch.mark_archived_sql("c", "s", names, True)), 3)

    def test_quotes_and_backslashes_are_escaped(self):
        # The quote is written \', not '': see TestBasenamesReadBack.
        (sql,) = arch.mark_archived_sql("c", "s", ["o'brien\\x.pdf"], True)
        self.assertIn("'o\\'brien\\\\x.pdf'", sql)

    def test_it_runs_and_matches_on_basename(self):
        import duckdb
        import sqlglot

        con = duckdb.connect()
        con.execute(
            "CREATE TABLE synthetic_document_manifest "
            "(document_path VARCHAR, archived_at TIMESTAMP)"
        )
        con.execute(
            "INSERT INTO synthetic_document_manifest VALUES "
            "('dbfs:/Volumes/c/s/documents_input/gone.pdf', NULL), "
            "('dbfs:/Volumes/c/s/documents_input/kept.pdf', NULL)"
        )
        for sql in arch.mark_archived_sql("c", "s", ["gone.pdf"], archived=True):
            sql = sql.replace("`c`.`s`.", "")
            con.execute(sqlglot.transpile(sql, read="databricks", write="duckdb")[0])
        got = dict(
            con.execute(
                "SELECT split_part(document_path, '/', -1), archived_at IS NOT NULL "
                "FROM synthetic_document_manifest"
            ).fetchall()
        )
        self.assertEqual(got, {"gone.pdf": True, "kept.pdf": False})


@unittest.skipUnless(
    importlib.util.find_spec("sqlglot") and importlib.util.find_spec("duckdb"),
    "sqlglot / duckdb not installed",
)
class TestBasenamesReadBack(unittest.TestCase):
    """A basename reaches the engine as written, apostrophes included.

    An upload keeps the user's file name (reviewer_app/routes/documents.py), so
    O'Brien.pdf can reach the manifest. Inside a Databricks SQL literal `''`
    ends the literal and the engine joins the two halves, so the old escape sent
    OBrien.pdf and the UPDATE missed the row.

    The SQL is parsed with sqlglot's databricks dialect and run on DuckDB.
    test_seed_reference_data.TestSeedLiteralsReadBack, in this same suite, pins
    that parse to what the dev warehouse returned for the same literals.
    """

    NAMES = [
        "O'Brien.pdf",
        "ends in \\",  # a trailing backslash
        "a\\'b.pdf",  # a quote right after a backslash
        "a\\b.pdf",
        "'",
        "''",
        "plain.pdf",
    ]

    @staticmethod
    def _run(con, databricks_sql: str):
        import sqlglot

        duck = sqlglot.transpile(databricks_sql, read="databricks", write="duckdb")[0]
        return con.execute(duck).fetchall()

    def test_the_literal_text(self):
        for value, literal in (
            ("O'Brien.pdf", "'O\\'Brien.pdf'"),
            ("ends in \\", "'ends in \\\\'"),
            ("a\\'b", "'a\\\\\\'b'"),
        ):
            with self.subTest(value=value):
                self.assertEqual(arch._sql_literal(value), literal)

    def test_each_literal_reads_back_as_the_name(self):
        import duckdb

        con = duckdb.connect()
        for name in self.NAMES:
            with self.subTest(name=name):
                got = self._run(con, f"SELECT {arch._sql_literal(name)}")
                self.assertEqual(got, [(name,)])

    def test_the_update_marks_exactly_those_names(self):
        # OBrien.pdf is the row the old escape matched instead of O'Brien.pdf.
        import duckdb

        con = duckdb.connect()
        con.execute(
            "CREATE TABLE synthetic_document_manifest "
            "(document_path VARCHAR, archived_at TIMESTAMP)"
        )
        decoy = "OBrien.pdf"
        con.executemany(
            "INSERT INTO synthetic_document_manifest VALUES (?, NULL)",
            [(f"dbfs:/Volumes/c/s/documents_input/{n}",) for n in [*self.NAMES, decoy]],
        )
        for sql in arch.mark_archived_sql("c", "s", self.NAMES, archived=True):
            self._run(con, sql.replace("`c`.`s`.", ""))
        got = dict(
            con.execute(
                "SELECT split_part(document_path, '/', -1), archived_at IS NOT NULL "
                "FROM synthetic_document_manifest"
            ).fetchall()
        )
        self.assertEqual(got, {**{n: True for n in self.NAMES}, decoy: False})


if __name__ == "__main__":
    unittest.main()
