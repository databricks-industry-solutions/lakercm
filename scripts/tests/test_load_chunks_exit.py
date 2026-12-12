"""load_chunks fails when it leaves a document unindexed (jobs/load_document_chunks.py).

The reviewer app's ingest poll reads a SUCCESS of lakercm-documents-refresh
as "every document parsed and prepped is indexed". The loader used to exit
green after skipping a document whose embed or write failed, and silently left
everything past max_docs for some later run. Now it commits every good
document, then fails. These tests run the real notebook against fake dbutils,
Spark, Postgres and embeddings:

  * all documents loaded: the task succeeds and exits with its counts;
  * an embed that failed, or a write that failed: the other documents are
    committed, then the task fails;
  * more stale documents than max_docs: the first max_docs are committed, then
    the task fails;
  * no source table yet: still a clean notebook exit, not a failure;
  * nothing stale: success, nothing written;
  * prep holes: a document bronze parsed
    with no chunk row, or only chunks older than its newest parse, compared at
    full precision (.900 after .100 in the same second is a hole). A hole
    THIS run parsed fails it; an older hole doesn't, but every run, green or
    red, reports the standing count and the first 20 paths. A blank run start
    skips the new-hole check with a warning and reports it as skipped (null,
    never 0); a run start that doesn't parse fails;
  * the repair: a hole is re-prepped with the pipeline's own
    ai_prep_search call, loaded, and leaves the standing count; a re-prep that
    fails again keeps the hole named with its reason; max_repairs bounds it,
    newest first; the query text matches silver_doc_chunks.sql; a repair
    newer than silver's chunks is never reloaded over, full_refresh included,
    whether the re-prep is off, capped or failing, until silver has a newer
    generation (compared in µs: .700 after a repair at .300 of the same second
    replaces it); a naive silver time is written as the same instant;
  * The kept paths split at the run's start into kept_repairs (a
    bronze or a silver row) and lakebase_only (neither, never touched, not a
    full refresh's business); a hole whose newest parse is blank is a blank
    parse, fail closed on its shape, never re-prepped and never failing a run;
    both queries read the NEWEST generation, NULL or not (the loader's
    real SQL text runs on DuckDB over two generations of one path);
    work past max_docs or max_repairs waits least recently written first, so
    repeated runs get through it, while holes stay newest parse first;
  * After a refresh that succeeded, every file under
    documents_input (through the real SDK pager, every page, subfolders too)
    with no bronze row is counted and named with its reason, report only; odd
    names match bronze raw or URI-encoded; a file too new to judge waits, and
    any missing input skips the check with its reason and null counts;
  * Bronze's glob reads pdf, png, jpg and jpeg in any case (scan.Pdf
    too), and the drop check and the ingest poll agree with it name by name;
  * the ingest poll reads these counts back for /health, from a green run's
    exit JSON and from a red run's error.

Run from the repo root:
    python3 -m unittest scripts.tests.test_load_chunks_exit
"""

from __future__ import annotations

import ast
import contextlib
import importlib.util
import io
import itertools
import json
import os
import posixpath
import re
import sys
import time
import types
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Optional
from unittest import mock
from urllib.parse import quote, unquote

try:  # the real pager, behind a fake transport (_Volume)
    from databricks.sdk.service.files import FilesAPI
except ImportError:  # pragma: no cover - CI installs the apps' requirements
    FilesAPI = None

REPO = Path(__file__).resolve().parents[2]
LOADER = REPO / "jobs" / "load_document_chunks.py"
SILVER_SQL = REPO / "pipelines" / "silver" / "silver_doc_chunks.sql"
BRONZE_SQL = REPO / "pipelines" / "bronze" / "bronze_doc_parsed.sql"
INGEST_POLL = REPO / "reviewer_app" / "services" / "ingest_poll.py"
DOCUMENTS_ROUTE = REPO / "reviewer_app" / "routes" / "documents.py"
# This run started at STARTED; its refresh parsed at PARSED and prepped at
# PREPPED. An OLD parse belongs to an earlier run.
PREPPED = datetime(2026, 11, 23, 19, 0, 0, tzinfo=timezone.utc)
PARSED = PREPPED - timedelta(minutes=5)
STARTED = PREPPED - timedelta(minutes=10)
STARTED_MS = int(STARTED.timestamp() * 1000)
OLD = PARSED - timedelta(days=1)
GOOD = [0.1, 0.2, 0.3]
EPOCH = datetime(1970, 1, 1, tzinfo=timezone.utc)
# A `parses` value: BLANK_SQL returns no row for the path (it has no bronze
# row by the time the check runs). A NULL newest parse returns a row whose
# content_lengths is NULL, like any other non-array: None.
_NO_ROW = object()


def _us(when: datetime) -> int:
    """Epoch microseconds, exactly (no float), like Spark's unix_micros.

    A naive time is local, as collect() returns a Spark TIMESTAMP.
    """
    if when.tzinfo is None:
        when = when.astimezone(timezone.utc)
    return (when - EPOCH) // timedelta(microseconds=1)


class _NotebookExit(Exception):
    pass


class _Widgets:
    def __init__(self, values):
        self.values = values

    def text(self, name, default="", label=""):
        self.values.setdefault(name, default)

    def dropdown(self, name, default, choices, label=""):
        self.values.setdefault(name, default)

    def get(self, name):
        return self.values.get(name, "")


class _DbUtils:
    """No `fs`: the loader lists documents_input through the Files API."""

    def __init__(self, widgets):
        self.widgets = _Widgets(widgets)
        self.notebook = types.SimpleNamespace(exit=self._exit)

    @staticmethod
    def _exit(value):
        raise _NotebookExit(value)


class _Expr:
    def alias(self, _name):
        return self


class _Col:
    def __init__(self, name):
        self.name = name

    def isin(self, values):
        return list(values)


class _Rows:
    def __init__(self, rows):
        self.rows = rows

    def collect(self):
        return list(self.rows)

    def withColumn(self, name, _expr):
        """The one column the loader adds to silver's rows: unix_micros."""
        assert name == "prepped_us", name
        return _Rows(
            [
                {
                    **r,
                    name: None if r.get("prepped_at") is None else _us(r["prepped_at"]),
                }
                for r in self.rows
            ]
        )


class _Frame:
    """A table: groupBy/agg/select for each path's latest time, filter for rows.

    silver_doc_chunks reports its newest prepped_at as prepped_us,
    bronze_doc_parsed its newest extracted_at as parsed_us, as the loader's
    selects name them; its rows carry prepped_us too once the loader adds it.
    """

    def __init__(self, rows, time_key, latest):
        self.rows = rows
        self.time_key = time_key
        self.latest = latest

    def groupBy(self, *_):
        return self

    def agg(self, *_):
        return self

    def select(self, *_):
        newest = {}
        for r in self.rows:
            path = r["document_path"]
            if path not in newest or r[self.time_key] > newest[path]:
                newest[path] = r[self.time_key]
        return _Rows([self.latest(p, at) for p, at in newest.items()])

    def filter(self, paths):
        return _Rows([r for r in self.rows if r["document_path"] in paths])


class _Spark:
    """The two tables, plus spark.sql for the loader's re-prep and blank queries.

    `reprep` maps a path to the chunk rows ai_prep_search returns for its
    newest parse (none: it returned nothing again); `reprep_error` makes the
    query itself fail. `parses` maps a path to what BLANK_SQL returns for its
    newest parse, one trimmed length per element (None: not an array, no
    elements key, or NULL); a path not in it has one non-blank element.
    `blank_error` makes the blank check fail. sql_calls records the re-prep
    queries only, blank_calls the blank checks. With `sql_runner`, both run
    there instead (_DuckBronze: the loader's own SQL text on DuckDB), and
    `reprep` / `parses` are unused.
    """

    def __init__(
        self,
        chunks,
        bronze,
        table_exists=True,
        bronze_exists=True,
        reprep=None,
        reprep_error=None,
        parses=None,
        blank_error=None,
        during_reprep=None,
        sql_runner=None,
    ):
        """`during_reprep`: called while the re-prep query runs (a parse lands)."""
        self.during_reprep = during_reprep
        self.sql_runner = sql_runner
        self.frames = {
            "silver_doc_chunks": _Frame(
                chunks,
                "prepped_at",
                lambda p, at: {"document_path": p, "prepped_us": _us(at)},
            ),
            "bronze_doc_parsed": _Frame(
                bronze,
                "extracted_at",
                lambda p, at: {"document_path": p, "parsed_us": _us(at)},
            ),
        }
        exists = {"silver_doc_chunks": table_exists, "bronze_doc_parsed": bronze_exists}
        self.catalog = types.SimpleNamespace(
            tableExists=lambda name: exists[name.rsplit(".", 1)[-1]]
        )
        self.reprep = reprep or {}
        self.reprep_error = reprep_error
        self.parses = parses or {}
        self.blank_error = blank_error
        self.sql_calls: list[tuple[str, dict]] = []
        self.blank_calls: list[tuple[str, dict]] = []

    def table(self, name):
        return self.frames[name.rsplit(".", 1)[-1]]

    def sql(self, query, args=None):
        if "content_lengths" in query:
            self.blank_calls.append((query, dict(args or {})))
            if self.blank_error is not None:
                raise self.blank_error
            if self.sql_runner is not None:
                return _Rows(self.sql_runner(query, args or {}))
            return _Rows(
                [
                    {"document_path": p, "content_lengths": self.parses.get(p, [12])}
                    for p in (args or {}).values()
                    if self.parses.get(p) is not _NO_ROW
                ]
            )
        assert "ai_prep_search" in query, query
        self.sql_calls.append((query, dict(args or {})))
        if self.during_reprep is not None:
            self.during_reprep()
        if self.reprep_error is not None:
            raise self.reprep_error
        if self.sql_runner is not None:
            return _Rows(self.sql_runner(query, args or {}))
        return _Rows(
            [row for path in (args or {}).values() for row in self.reprep.get(path, [])]
        )


class _Cursor:
    def __init__(self, conn):
        self.conn = conn
        self.rowcount = 0
        self._last = ""

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def execute(self, sql, params=None):
        self._last = sql
        if sql.startswith("REINDEX"):
            self.conn.reindexed.append(sql)
        if "DELETE FROM public.document_chunks" in sql:
            # Every DELETE issued, rolled back or not.
            self.conn.deleted.append(params[0])
            self.conn.ops.append((params[0], None, None))
        if "INSERT INTO public.document_chunks" in sql:
            path = params[0]
            if path in self.conn.fail_writes:
                raise RuntimeError(f"write failed for {path}")
            self.conn.pending.add(path)
            self.conn.pending_prepped_at[path] = params[12]
            # (path, chunk_id, chunk_to_embed), as insert_sql orders them.
            self.conn.ops.append((path, params[1], params[7]))

    def fetchall(self):
        if "FROM public.document_chunks" in self._last:
            # (path, MAX(prepped_at)[, MIN(created_at)]) in floor epoch µs,
            # the columns the loader's SELECT names.
            with_written = "MIN(created_at)" in self._last
            return [
                (path, _us(at))
                + ((_us(self.conn.written.get(path, at)),) if with_written else ())
                for path, at in self.conn.loaded.items()
            ]
        return []

    def fetchone(self):
        # The BM25 index lookup (pg_class): absent unless the test gives one.
        if self.conn.bm25 and "pg_class" in self._last:
            return (1,)
        return None


class _Conn:
    def __init__(
        self, loaded=None, fail_writes=(), bm25=False, rows=None, written=None
    ):
        """`loaded`: {path: its newest prepped_at in Lakebase}.

        `written`: {path: when its rows were written (MIN(created_at))}; a
        loaded path not in it was written at its prepped_at.
        `rows`: {path: {chunk_id: chunk_to_embed}} already in Lakebase. The
        committed DELETEs and INSERTs change it as Postgres would: a DELETE
        empties the path, and an INSERT on an existing (path, chunk_id)
        replaces its text (insert_sql's ON CONFLICT DO UPDATE).
        """
        self.loaded = dict(loaded or {})
        self.written = dict(written or {})
        self.fail_writes = set(fail_writes)
        self.bm25 = bm25
        self.rows = {path: dict(chunks) for path, chunks in (rows or {}).items()}
        self.ops: list[tuple] = []
        self.reindexed: list[str] = []
        self.pending: set[str] = set()
        self.pending_prepped_at: dict[str, datetime] = {}
        self.deleted: list[str] = []
        self.committed: set[str] = set()
        self.prepped_at: dict[str, datetime] = {}
        self.autocommit = False
        self.closed = False

    def cursor(self):
        return _Cursor(self)

    def commit(self):
        self.committed |= self.pending
        self.prepped_at.update(self.pending_prepped_at)
        for path, chunk_id, text in self.ops:
            if chunk_id is None:
                self.rows[path] = {}
            else:
                self.rows.setdefault(path, {})[chunk_id] = text
        self.ops = []
        self.pending = set()
        self.pending_prepped_at = {}

    def rollback(self):
        self.ops = []
        self.pending = set()
        self.pending_prepped_at = {}

    def close(self):
        self.closed = True


INPUT = "/Volumes/cat/sch/documents_input"
# An input file's mtime: well before this run's start less 120 s.
LISTED_MS = STARTED_MS - 3_600_000


class _NoSuchDirectory(Exception):
    """What the Files API's 404 for a missing directory raises, in short."""


class _Volume:
    """The Files API's directory listing, as an ApiClient for the SDK's FilesAPI.

    `files` maps each file's /Volumes path to (bytes, mtime ms). A directory
    lists its files and subfolders, page_size entries a page, with a
    next_page_token while more are left, so the loader goes through the real
    SDK pager and its path escaping. A directory path comes back with a
    trailing "/". `calls` records (directory, page_token) per request.
    """

    def __init__(self, files, page_size=1000, error=None):
        self.files = dict(files)
        self.page_size = page_size
        self.error = error
        self.calls: list[tuple[str, object]] = []
        self._cfg = types.SimpleNamespace(workspace_id=None)

    def _entries(self, directory):
        directory = directory.rstrip("/")
        entries = {}
        for path, (size, mtime) in self.files.items():
            if not path.startswith(directory + "/"):
                continue
            first, _, rest = path[len(directory) + 1 :].partition("/")
            if rest:
                entries[first] = {
                    "path": f"{directory}/{first}/",
                    "name": first,
                    "is_directory": True,
                }
            else:
                entries[first] = {
                    "path": path,
                    "name": first,
                    "is_directory": False,
                    "file_size": size,
                    "last_modified": mtime,
                }
        if not entries and directory != INPUT:
            raise _NoSuchDirectory(directory)
        return [entries[name] for name in sorted(entries)]

    def do(self, method, path, query=None, headers=None):
        prefix = "/api/2.0/fs/directories"
        assert method == "GET" and path.startswith(prefix), (method, path)
        # The SDK percent-encodes the directory; the service decodes it.
        directory = unquote(path[len(prefix) :])
        token = (query or {}).get("page_token")
        self.calls.append((directory, token))
        if self.error is not None:
            raise self.error
        entries = self._entries(directory)
        start = int(token or 0)
        page = entries[start : start + self.page_size]
        out = {"contents": page} if page else {}
        if start + self.page_size < len(entries):
            out["next_page_token"] = str(start + self.page_size)
        return out


def _chunk(path, text="some text", at=PREPPED, chunk_id=None):
    return {
        "document_path": path,
        "prepped_at": at,
        "chunk_id": chunk_id or f"{path}#0",
        "document_name": path.rsplit("/", 1)[-1],
        "user_email": "u@x.com",
        "chunk_position": 0,
        "chunk_to_retrieve": text,
        "chunk_to_embed": text,
        "page_id": 0,
        "image_uri": None,
    }


def _reprepped(path, text="re-prepped text"):
    """A row of the loader's re-prep query: a chunk with no prepped_at."""
    row = _chunk(path, text)
    del row["prepped_at"]
    return row


def _parsed(path, at=PARSED):
    """A bronze_doc_parsed row: only the columns the loader selects."""
    return {"document_path": path, "extracted_at": at}


# A synthetic Lakebase endpoint host, the job's lakebase_pg_host in every run
# that doesn't name one: the loader refuses a blank host before it mints a token.
LAKEBASE_HOST = "ep-synthetic-a1b2c3d4.database.us-east-1.cloud.databricks.com"


def _run_loader(
    chunks,
    *,
    bronze=None,
    started=str(STARTED_MS),
    conn=None,
    zero_texts=(),
    max_docs="5000",
    max_repairs=None,
    full_refresh="false",
    table=True,
    bronze_table=True,
    reprep=None,
    reprep_error=None,
    parses=None,
    blank_error=None,
    during_reprep=None,
    sql_runner=None,
    spark_out=None,
    volume=None,
    documents_input=None,
    refresh_result=None,
    extra_widgets=None,
    connects=None,
    mints=None,
):
    """Execute jobs/load_document_chunks.py; returns (conn, exception, stdout).

    By default bronze parsed every document the chunks name, in this run, and
    a re-prep returns no chunks (ai_prep_search failed again). Pass a list as
    spark_out to get the fake Spark back. With a `volume` (_Volume), the job's
    two bronze-drop parameters default to what the bundle passes after a
    refresh that succeeded (documents_input with its trailing "/", "success");
    without one they're blank, and listing anything fails the test.
    """
    if bronze is None:
        bronze = [_parsed(p) for p in dict.fromkeys(c["document_path"] for c in chunks)]
    if volume is not None:
        documents_input = INPUT + "/" if documents_input is None else documents_input
        refresh_result = "success" if refresh_result is None else refresh_result
    conn = conn or _Conn()
    psycopg = types.ModuleType("psycopg")

    def _connect(**kw):
        if connects is not None:
            connects.append(kw)
        return conn

    psycopg.connect = _connect
    sdk = types.ModuleType("databricks.sdk")

    class _Unlisted:
        def list_directory_contents(self, directory):
            raise AssertionError(f"listed {directory} with no volume given")

    def _mint(endpoint):
        if mints is not None:
            mints.append(endpoint)
        return types.SimpleNamespace(token="t")

    class _W:
        postgres = types.SimpleNamespace(generate_database_credential=_mint)
        current_user = types.SimpleNamespace(
            me=lambda: types.SimpleNamespace(user_name="deployer-sp")
        )
        files = _Unlisted() if volume is None else FilesAPI(volume)

    sdk.WorkspaceClient = _W
    functions = types.ModuleType("pyspark.sql.functions")
    functions.col = _Col
    functions.max = lambda _c: _Expr()
    functions.expr = lambda _s: _Expr()
    pyspark_sql = types.ModuleType("pyspark.sql")
    pyspark_sql.functions = functions
    services = types.ModuleType("services")
    embeddings = types.ModuleType("services.embeddings")
    embeddings.EMBEDDING_MODEL = "databricks-gte-large-en"
    embeddings.embed_texts = lambda texts: [
        [0.0, 0.0, 0.0] if t in zero_texts else GOOD for t in texts
    ]
    services.embeddings = embeddings
    fakes = {
        "psycopg": psycopg,
        "databricks.sdk": sdk,
        "pyspark": types.ModuleType("pyspark"),
        "pyspark.sql": pyspark_sql,
        "pyspark.sql.functions": functions,
        "services": services,
        "services.embeddings": embeddings,
    }
    widgets = {
        "catalog": "cat",
        "schema": "sch",
        "max_docs": max_docs,
        "run_started_ms": started,
        "full_refresh": full_refresh,
        "lakebase_pg_host": LAKEBASE_HOST,
    }
    if max_repairs is not None:
        widgets["max_repairs"] = max_repairs
    if documents_input is not None:
        widgets["documents_input"] = documents_input
    if refresh_result is not None:
        widgets["refresh_result"] = refresh_result
    widgets.update(extra_widgets or {})
    spark = _Spark(
        chunks,
        bronze,
        table_exists=table,
        bronze_exists=bronze_table,
        reprep=reprep,
        reprep_error=reprep_error,
        parses=parses,
        blank_error=blank_error,
        during_reprep=during_reprep,
        sql_runner=sql_runner,
    )
    if spark_out is not None:
        spark_out.append(spark)
    namespace = {
        "__name__": "load_document_chunks_under_test",
        "dbutils": _DbUtils(widgets),
        "spark": spark,
    }
    saved_path = list(sys.path)
    error = None
    out = io.StringIO()
    try:
        with (
            mock.patch.dict(sys.modules, fakes),
            mock.patch.dict(os.environ, {}),
            mock.patch("os.chdir"),
            contextlib.redirect_stdout(out),
        ):
            exec(compile(LOADER.read_text(), str(LOADER), "exec"), namespace)
    except Exception as e:  # noqa: BLE001 - the test inspects it
        error = e
    finally:
        sys.path[:] = saved_path
    return conn, error, out.getvalue()


A, B, C, D = (f"dbfs:/Volumes/cat/sch/documents_input/{n}.pdf" for n in "abcd")


class _Case(unittest.TestCase):
    def assertSucceeded(self, error) -> dict:
        """A green run ends in dbutils.notebook.exit with its counts as JSON."""
        self.assertIsInstance(error, _NotebookExit, error)
        return json.loads(str(error))


class LoadChunksExitTest(_Case):
    def test_every_document_loaded_succeeds(self):
        conn, error, _ = _run_loader([_chunk(A), _chunk(B)])
        summary = self.assertSucceeded(error)
        self.assertEqual(summary["documents_written"], 2)
        self.assertEqual(summary["standing_prep_holes"], 0)
        self.assertEqual(summary["new_prep_holes"], 0)
        self.assertEqual(summary["new_hole_check"], "ran")
        self.assertEqual(summary["prep_holes_repaired"], 0)
        self.assertEqual(conn.committed, {A, B})
        self.assertTrue(conn.closed)

    def test_a_failed_embed_commits_the_rest_then_fails(self):
        conn, error, out = _run_loader(
            [_chunk(A), _chunk(B, "cannot embed")], zero_texts={"cannot embed"}
        )
        self.assertIsInstance(error, RuntimeError)
        self.assertIn("1 document(s) skipped", str(error))
        self.assertIn(f"SKIP {B}: embedding failed", out)
        self.assertEqual(conn.committed, {A})

    def test_a_failed_write_commits_the_rest_then_fails(self):
        conn, error, out = _run_loader(
            [_chunk(A), _chunk(B), _chunk(C)], conn=_Conn(fail_writes={B})
        )
        self.assertIsInstance(error, RuntimeError)
        self.assertIn("1 document(s) skipped", str(error))
        self.assertIn(f"SKIP {B}: write failed", out)
        self.assertEqual(conn.committed, {A, C})

    def test_documents_past_max_docs_fail_the_task_after_the_first_load(self):
        conn, error, _ = _run_loader([_chunk(A), _chunk(B), _chunk(C)], max_docs="2")
        self.assertIsInstance(error, RuntimeError)
        self.assertIn("1 past max_docs=2", str(error))
        self.assertEqual(len(conn.committed), 2)

    def test_no_source_table_is_still_a_clean_exit(self):
        conn, error, _ = _run_loader([_chunk(A)], table=False)
        self.assertIsInstance(error, _NotebookExit)
        self.assertEqual(str(error), "no-source-table")
        self.assertEqual(conn.committed, set())

    def test_nothing_stale_succeeds_and_writes_nothing(self):
        conn, error, _ = _run_loader(
            [_chunk(A), _chunk(B)], conn=_Conn(loaded={A: PREPPED, B: PREPPED})
        )
        summary = self.assertSucceeded(error)
        self.assertEqual(summary["documents_written"], 0)
        # Lakebase holds exactly silver's generation: nothing is kept.
        self.assertEqual(summary["kept_repairs"], 0)
        self.assertEqual(summary["kept_beside_silver"], [])
        self.assertEqual(conn.committed, set())


class PrepHoleTest(_Case):
    """A document bronze parsed with no chunk row (silver_doc_chunks.sql:115).

    The re-prep returns nothing here (the default), so every hole stays.
    """

    def test_the_reviewers_repro_an_empty_silver_table_fails(self):
        # silver_doc_chunks exists and is empty: ai_prep_search returned nothing
        # for B, and silver's explode dropped it. This used to succeed, and the
        # ingest poll then forgot B (reviewer_app/tests/test_ingest_poll.py
        # pins that a failed run keeps it waiting).
        _, error, out = _run_loader([], bronze=[_parsed(B)])
        self.assertIsInstance(error, RuntimeError)
        self.assertIn("1 new prep hole(s)", str(error))
        self.assertIn(B, str(error))
        self.assertIn("or the refresh task failed before prep", str(error))
        self.assertIn("--full-refresh-selection silver_doc_chunks", str(error))
        # The counts lead the message, where the ingest poll reads them.
        self.assertTrue(
            str(error).startswith(
                "load_chunks left documents unindexed "
                "(standing prep holes: 1, new: 1, repaired: 0): "
            ),
            str(error),
        )
        self.assertIn("1 standing, 1 new in this run", out)

    def test_a_new_hole_fails_after_the_others_commit(self):
        conn, error, _ = _run_loader([_chunk(A)], bronze=[_parsed(A), _parsed(B)])
        self.assertIsInstance(error, RuntimeError)
        self.assertIn(
            f"failed too: {B} (ai_prep_search returned no chunks again).", str(error)
        )
        self.assertNotIn(A, str(error))
        self.assertEqual(conn.committed, {A})
        self.assertTrue(conn.closed)

    def test_a_re_parse_whose_prep_failed_is_a_hole(self):
        # A was prepped (at OLD + 1 min) and loaded. This run parsed it again,
        # and that prep returned nothing, so silver's newest row is older than
        # the newest parse.
        first_prep = OLD + timedelta(minutes=1)
        conn, error, _ = _run_loader(
            [_chunk(A, at=first_prep)],
            bronze=[_parsed(A, OLD), _parsed(A, PARSED)],
            conn=_Conn(loaded={A: first_prep}),
        )
        self.assertIsInstance(error, RuntimeError)
        self.assertIn("1 new prep hole(s)", str(error))
        self.assertIn(A, str(error))
        self.assertEqual(conn.committed, set())

    def test_a_parse_in_the_same_microsecond_as_its_prep_is_not_a_hole(self):
        _, error, _ = _run_loader([_chunk(A)], bronze=[_parsed(A, PREPPED)])
        self.assertEqual(self.assertSucceeded(error)["standing_prep_holes"], 0)

    def test_the_compare_is_at_full_precision_not_floored_to_seconds(self):
        # Floored to seconds, a parse at .900 after a
        # prep at .100 of the same second compared equal, and the hole was
        # missed. Both orders, against silver and against Lakebase.
        point_one = PREPPED + timedelta(milliseconds=100)
        point_nine = PREPPED + timedelta(milliseconds=900)
        for where in ("silver", "lakebase"):
            for prep, parse, hole in (
                (point_one, point_nine, True),
                (point_nine, point_one, False),
            ):
                with self.subTest(where=where, prep=prep, parse=parse):
                    chunks = [_chunk(A, at=prep)] if where == "silver" else []
                    _, error, _ = _run_loader(
                        chunks,
                        bronze=[_parsed(A, parse)],
                        conn=_Conn(loaded={A: prep}),
                        started="",
                    )
                    summary = self.assertSucceeded(error)
                    self.assertEqual(summary["standing_prep_holes"], int(hole))

    def test_an_older_hole_passes_and_is_counted_and_named(self):
        # B was parsed by an earlier run, whose load_chunks already failed on it.
        _, error, out = _run_loader([_chunk(A)], bronze=[_parsed(A), _parsed(B, OLD)])
        summary = self.assertSucceeded(error)
        self.assertEqual(summary["standing_prep_holes"], 1)
        self.assertEqual(summary["standing_prep_holes_first"], [B])
        self.assertEqual(summary["new_prep_holes"], 0)
        self.assertEqual(summary["new_hole_check"], "ran")
        self.assertEqual(summary["prep_holes_repair_failed"], 1)
        self.assertIn("1 standing, 0 new in this run", out)
        self.assertIn(f"standing: {B}", out)

    def test_a_red_run_names_the_standing_holes_too(self):
        _, error, _ = _run_loader(
            [_chunk(A), _chunk(B, "cannot embed")],
            bronze=[_parsed(A), _parsed(B), _parsed(C, OLD)],
            zero_texts={"cannot embed"},
        )
        self.assertIsInstance(error, RuntimeError)
        self.assertIn("1 document(s) skipped", str(error))
        self.assertNotIn("new prep hole", str(error))
        self.assertIn("(standing prep holes: 1, new: 0, repaired: 0)", str(error))
        self.assertTrue(str(error).endswith(f". Standing: {C}"), str(error))

    def test_the_window_is_the_run_start_less_120_s(self):
        start = STARTED
        for parsed, new in (
            (start - timedelta(seconds=119), True),
            (start - timedelta(seconds=120), True),
            (start - timedelta(seconds=120, microseconds=1), False),
            (start - timedelta(seconds=122), False),
        ):
            with self.subTest(parsed=parsed):
                _, error, _ = _run_loader([], bronze=[_parsed(B, parsed)])
                if new:
                    self.assertIsInstance(error, RuntimeError)
                else:
                    self.assertEqual(
                        self.assertSucceeded(error)["standing_prep_holes"], 1
                    )

    def test_a_blank_run_start_skips_the_new_hole_check_and_says_so(self):
        # A skipped check is null / "skipped", never 0.
        _, error, out = _run_loader([], bronze=[_parsed(B)], started="")
        summary = self.assertSucceeded(error)
        self.assertEqual(summary["standing_prep_holes"], 1)
        self.assertIsNone(summary["new_prep_holes"])
        self.assertEqual(summary["new_hole_check"], "skipped")
        self.assertIn("WARNING: run_started_ms is blank", out)
        self.assertIn(
            "1 standing, new-hole check skipped (run_started_ms is blank).", out
        )

    def test_a_run_start_that_does_not_parse_fails_before_any_work(self):
        for started in ("{{job.start_time.timestamp_ms}}", "soon", "12:00"):
            with self.subTest(started=started):
                conn, error, _ = _run_loader([_chunk(A)], started=started)
                self.assertIsInstance(error, ValueError)
                self.assertIn("run_started_ms", str(error))
                self.assertEqual(conn.committed, set())

    def test_an_iso_run_start_is_utc_with_or_without_an_offset(self):
        for started in (
            STARTED.isoformat(),  # +00:00
            STARTED.replace(tzinfo=None).isoformat(),  # read as UTC
            STARTED.strftime("%Y-%m-%dT%H:%M:%SZ"),
            STARTED.astimezone(timezone(timedelta(hours=-5))).isoformat(),
        ):
            with self.subTest(started=started):
                _, error, _ = _run_loader(
                    [],
                    bronze=[_parsed(B, STARTED - timedelta(seconds=119))],
                    started=started,
                )
                self.assertIsInstance(error, RuntimeError)
                _, error, _ = _run_loader(
                    [],
                    bronze=[_parsed(B, STARTED - timedelta(seconds=122))],
                    started=started,
                )
                self.assertIsInstance(error, _NotebookExit)

    def test_the_output_names_at_most_20_paths_newest_parse_first(self):
        paths = [
            f"dbfs:/Volumes/cat/sch/documents_input/d{i:02}.pdf" for i in range(25)
        ]
        bronze = [_parsed(p, OLD + timedelta(minutes=i)) for i, p in enumerate(paths)]
        _, error, out = _run_loader([], bronze=bronze)
        summary = self.assertSucceeded(error)
        self.assertEqual(summary["standing_prep_holes"], 25)
        self.assertEqual(summary["standing_prep_holes_first"], paths[::-1][:20])
        self.assertIn("(+5 more)", out)

    def test_no_bronze_table_skips_the_check(self):
        _, error, out = _run_loader([_chunk(A)], bronze_table=False)
        summary = self.assertSucceeded(error)
        self.assertEqual(summary["standing_prep_holes"], 0)
        self.assertIsNone(summary["new_prep_holes"])
        self.assertEqual(summary["new_hole_check"], "skipped")
        self.assertIn("no prep-hole check", out)


class PrepHoleRepairTest(_Case):
    """Load_chunks re-preps a hole itself."""

    def test_a_new_hole_is_re_prepped_loaded_and_leaves_the_standing_count(self):
        spark = []
        conn, error, out = _run_loader(
            [_chunk(A)],
            bronze=[_parsed(A), _parsed(B)],
            reprep={B: [_reprepped(B)]},
            spark_out=spark,
        )
        summary = self.assertSucceeded(error)
        self.assertEqual(summary["standing_prep_holes"], 0)
        self.assertEqual(summary["new_prep_holes"], 0)
        self.assertEqual(summary["prep_holes_repaired"], 1)
        self.assertEqual(summary["prep_holes_repair_failed"], 0)
        self.assertEqual(summary["chunks_written"], 2)
        self.assertEqual(conn.committed, {A, B})
        # prepped_at is the parse it covers + 1 µs, tz-aware.
        self.assertEqual(conn.prepped_at[B], PARSED + timedelta(microseconds=1))
        self.assertIsNotNone(conn.prepped_at[B].tzinfo)
        # A loaded from silver keeps silver's own prepped_at.
        self.assertEqual(conn.prepped_at[A], PREPPED)
        self.assertIn("Prep holes found: 1; re-prepped and loaded: 1", out)
        self.assertIn(f"re-prepped: {B}", out)
        self.assertIn("0 standing, 0 new in this run.", out)
        ((query, args),) = spark[0].sql_calls
        self.assertEqual(args, {"p0": B})

    def test_a_repaired_hole_stays_repaired_on_the_next_run(self):
        # The run after: Lakebase holds B's re-prepped chunks, silver still has
        # none, so B is neither a hole nor stale, and nothing is re-prepped.
        spark = []
        repaired_at = PREPPED + timedelta(minutes=1)
        conn, error, _ = _run_loader(
            [_chunk(A)],
            bronze=[_parsed(A), _parsed(B)],
            conn=_Conn(loaded={A: PREPPED, B: repaired_at}),
            spark_out=spark,
        )
        summary = self.assertSucceeded(error)
        self.assertEqual(summary["standing_prep_holes"], 0)
        self.assertEqual(summary["documents_written"], 0)
        self.assertEqual(conn.committed, set())
        self.assertEqual(spark[0].sql_calls, [])

    def test_a_repair_survives_beside_an_older_silver_generation(self):
        # A was prepped at FIRST and loaded, re-parsed at PARSED, that prep
        # failed, and the loader repaired it at REPAIRED.
        # Silver still holds only FIRST. The next run must not reload FIRST
        # over the repair (the only DELETE is the reload of a stale path), and
        # A is not a hole.
        first = OLD + timedelta(minutes=1)
        repaired = PREPPED + timedelta(minutes=1)
        spark = []
        conn, error, _ = _run_loader(
            [_chunk(A, at=first)],
            bronze=[_parsed(A, OLD), _parsed(A, PARSED)],
            conn=_Conn(loaded={A: repaired}),
            spark_out=spark,
        )
        summary = self.assertSucceeded(error)
        self.assertEqual(summary["standing_prep_holes"], 0)
        self.assertEqual(summary["documents_written"], 0)
        # Counted and named on every run, not only a full refresh.
        self.assertEqual(summary["kept_repairs"], 1)
        self.assertEqual(summary["kept_beside_silver"], [A])
        self.assertEqual(conn.committed, set())
        self.assertEqual(conn.deleted, [])
        self.assertEqual(spark[0].sql_calls, [])

    def test_the_kept_repairs_are_counted_and_at_most_20_named(self):
        # Kept_beside_silver names paths like the other _first lists,
        # capped at 20. lone has no silver and no bronze row, so it is
        # lakebase_only, not a kept repair; it used to be the 26th kept repair.
        first = OLD + timedelta(minutes=1)
        repaired = PREPPED + timedelta(minutes=1)
        paths = [
            f"dbfs:/Volumes/cat/sch/documents_input/k{i:02}.pdf" for i in range(25)
        ]
        lone = "dbfs:/Volumes/cat/sch/documents_input/lone.pdf"
        conn, error, out = _run_loader(
            [_chunk(p, at=first) for p in paths],
            bronze=[_parsed(p, OLD) for p in paths],
            conn=_Conn(loaded={**{p: repaired for p in paths}, lone: repaired}),
        )
        summary = self.assertSucceeded(error)
        self.assertEqual(summary["kept_repairs"], 25)
        self.assertEqual(summary["lakebase_only"], 1)
        self.assertEqual(summary["lakebase_only_first"], [lone])
        self.assertEqual(summary["kept_beside_silver"], paths[:20])
        self.assertEqual(summary["documents_written"], 0)
        self.assertEqual(conn.deleted, [])
        self.assertIn(
            "25 document(s) hold chunks newer than silver's (25 beside an older "
            "silver generation)",
            out,
        )
        self.assertIn("(+5 more)", out)

    def test_a_full_refresh_keeps_a_repair_its_re_prep_does_not_replace(self):
        # A case from review (1677/1678). A and B hold repairs newer than
        # their older silver generation; C is an older hole; D is a plain
        # silver document.
        # full_refresh used to reload A and B from older silver and count on the
        # re-prep to restore them, so a repair that was off, past max_repairs,
        # or failing lost them. Now it never reloads them from silver: it
        # re-preps them after the holes, and one it doesn't replace keeps its
        # rows and prepped_at, named in full_refresh_kept, never as a hole.
        first = OLD + timedelta(minutes=1)
        repaired = PREPPED + timedelta(minutes=1)
        cap = "not re-prepped: past max_repairs"
        query = "re-prep query failed: RuntimeError: AI_FUNCTION_NOT_FOUND"
        all_chunks = {p: [_reprepped(p)] for p in (A, B, C)}
        for why, kwargs, replaced, kept, standing in (
            ("repair off", {"max_repairs": "0"}, [], {A: cap, B: cap}, [C]),
            # The cap below the repairs held: C (a hole) first, then A.
            (
                "past max_repairs",
                {"max_repairs": "2", "reprep": all_chunks},
                [A],
                {B: cap},
                [],
            ),
            (
                "the query fails",
                {"reprep_error": RuntimeError("AI_FUNCTION_NOT_FOUND")},
                [],
                {A: query, B: query},
                [C],
            ),
            (
                "no chunks",
                {"reprep": {C: [_reprepped(C)]}},
                [],
                {
                    A: "ai_prep_search returned no chunks",
                    B: "ai_prep_search returned no chunks",
                },
                [],
            ),
            (
                "a write fails",
                {"reprep": all_chunks, "conn_fail": {A}},
                [B],
                {A: f"write failed: write failed for {A}"},
                [],
            ),
        ):
            with self.subTest(why):
                spark = []
                conn = _Conn(
                    loaded={A: repaired, B: repaired, D: PREPPED},
                    fail_writes=kwargs.pop("conn_fail", ()),
                )
                conn, error, out = _run_loader(
                    [_chunk(A, at=first), _chunk(B, at=first), _chunk(D)],
                    bronze=[
                        *(_parsed(p, at) for p in (A, B) for at in (OLD, PARSED)),
                        _parsed(C, OLD),
                        _parsed(D),
                    ],
                    conn=conn,
                    full_refresh="true",
                    spark_out=spark,
                    **kwargs,
                )
                summary = self.assertSucceeded(error)
                # Kept: the rows and their prepped_at are unchanged, and no
                # DELETE was issued unless it rolled back (a failed write).
                for path in kept:
                    self.assertNotIn(path, conn.prepped_at)
                    if "write failed" not in kept[path]:
                        self.assertNotIn(path, conn.deleted)
                # Replaced: a kept target isn't a hole, so it keeps the
                # repair-time stamp, after the repair it replaced.
                for path in replaced:
                    self.assertGreater(conn.prepped_at[path], repaired)
                self.assertEqual(summary["full_refresh_reprepped"], len(replaced))
                self.assertEqual(summary["full_refresh_kept"], len(kept))
                self.assertEqual(summary["full_refresh_kept_first"], list(kept))
                for path, reason in kept.items():
                    self.assertIn(f"{path} ({reason}", out)
                # Not prep holes: only C ever counts as one.
                self.assertEqual(summary["standing_prep_holes_first"], standing)
                self.assertEqual(summary["new_prep_holes"], 0)
                # D reloads from silver as before.
                self.assertEqual(summary["documents_written"], 1)
                self.assertEqual(conn.prepped_at[D], PREPPED)
                self.assertIn(
                    "2 document(s) hold chunks newer than silver's (2 beside an "
                    "older silver generation), so no run reloads them from "
                    f"silver; this full refresh re-preps them, after the holes: {A}, {B}",
                    out,
                )

    def test_a_full_refresh_re_preps_and_re_embeds_what_silver_cannot_reload(self):
        # A holds a repair beside an older silver generation, B one with no
        # silver rows at all (silver dropped the document); both are re-prepped
        # from their newest parse and re-embedded. C is in Lakebase only (no
        # silver, no bronze row), so there is nothing to re-prep it from: it
        # stays, and it isn't a refresh target or named as kept by
        # the refresh; it's lakebase_only.
        first = OLD + timedelta(minutes=1)
        repaired = PREPPED + timedelta(minutes=1)
        spark = []
        conn, error, out = _run_loader(
            [_chunk(A, at=first)],
            bronze=[_parsed(A, PARSED), _parsed(B, OLD)],
            conn=_Conn(loaded={A: repaired, B: repaired, C: repaired}),
            reprep={A: [_reprepped(A)], B: [_reprepped(B)]},
            full_refresh="true",
            spark_out=spark,
        )
        summary = self.assertSucceeded(error)
        # Re-embedded, at the repair time: kept targets, not holes.
        self.assertGreater(conn.prepped_at[A], repaired)
        self.assertGreater(conn.prepped_at[B], repaired)
        self.assertNotIn(C, conn.prepped_at)
        self.assertNotIn(C, conn.deleted)
        self.assertEqual(summary["full_refresh_reprepped"], 2)
        self.assertEqual(summary["full_refresh_kept"], 0)
        self.assertEqual(summary["full_refresh_kept_first"], [])
        # As read at the start: A and B held chunks newer than silver's, only
        # A beside an older silver generation; the re-preps don't change it.
        self.assertEqual(summary["kept_repairs"], 2)
        self.assertEqual(summary["kept_beside_silver"], [A])
        self.assertEqual(summary["lakebase_only"], 1)
        self.assertEqual(summary["lakebase_only_first"], [C])
        self.assertNotIn(f"{C} (no bronze row to re-prep from)", out)
        # Newest parse first, one query; none of it is a prep hole.
        ((_, args),) = spark[0].sql_calls
        self.assertEqual(args, {"p0": A, "p1": B})
        self.assertEqual(summary["standing_prep_holes"], 0)
        self.assertEqual(summary["prep_holes_repaired"], 0)
        # documents_written counts silver loads only; chunks_written counts the
        # re-preps' chunks too.
        self.assertEqual(summary["documents_written"], 0)
        self.assertEqual(summary["chunks_written"], 2)

    def test_only_a_full_refresh_re_preps_a_kept_repair(self):
        repaired = PREPPED + timedelta(minutes=1)
        spark = []
        _, error, _ = _run_loader(
            [_chunk(A, at=OLD)],
            bronze=[_parsed(A, PARSED)],
            conn=_Conn(loaded={A: repaired}),
            reprep={A: [_reprepped(A)]},
            spark_out=spark,
        )
        summary = self.assertSucceeded(error)
        self.assertEqual(spark[0].sql_calls, [])
        # null, not 0: this run wasn't a full refresh.
        self.assertIsNone(summary["full_refresh_reprepped"])
        self.assertIsNone(summary["full_refresh_kept"])
        self.assertEqual(summary["full_refresh_kept_first"], [])

    def test_a_newer_silver_generation_replaces_a_repair(self):
        # The repair (after PARSED) is superseded once silver preps a later
        # generation (PREPPED + 1 min): every run loads it, full_refresh too.
        repaired = PARSED + timedelta(minutes=1)
        later = PREPPED + timedelta(minutes=1)
        for full_refresh in ("false", "true"):
            with self.subTest(full_refresh=full_refresh):
                conn, error, out = _run_loader(
                    [_chunk(A, at=later)],
                    bronze=[_parsed(A)],
                    conn=_Conn(loaded={A: repaired}),
                    full_refresh=full_refresh,
                )
                summary = self.assertSucceeded(error)
                self.assertEqual(summary["documents_written"], 1)
                self.assertEqual(conn.prepped_at[A], later)
                self.assertNotIn("hold chunks newer than silver's", out)

    def test_a_newer_silver_generation_in_the_repairs_second_replaces_it(self):
        # The stale compare is in µs, like kept.
        # The repair is at .300, silver's later generation at .700 of the same
        # second. In seconds it was neither kept nor stale, so a normal run
        # never loaded it and the hole check saw silver's .700 as covering the
        # parse. Silver's own generation, already in Lakebase to the µs, is
        # still not reloaded.
        repaired = PREPPED + timedelta(minutes=1, milliseconds=300)
        later = repaired + timedelta(milliseconds=400)
        self.assertEqual(int(later.timestamp()), int(repaired.timestamp()))
        for full_refresh in ("false", "true"):
            with self.subTest("newer in the same second", full_refresh=full_refresh):
                conn, error, out = _run_loader(
                    [_chunk(A, at=later)],
                    bronze=[_parsed(A)],
                    conn=_Conn(loaded={A: repaired}),
                    full_refresh=full_refresh,
                )
                summary = self.assertSucceeded(error)
                self.assertEqual(summary["documents_written"], 1)
                self.assertEqual(conn.prepped_at[A], later)
                self.assertNotIn("hold chunks newer than silver's", out)
                self.assertEqual(summary["standing_prep_holes"], 0)
        with self.subTest("the same generation, to the µs"):
            conn, error, out = _run_loader(
                [_chunk(A, at=later)],
                bronze=[_parsed(A)],
                conn=_Conn(loaded={A: later}),
            )
            summary = self.assertSucceeded(error)
            self.assertEqual(summary["documents_written"], 0)
            self.assertEqual(conn.deleted, [])
            self.assertIn("0 document(s) need (re)loading.", out)

    def test_two_silver_generations_in_the_repairs_second_load_only_the_newest(self):
        # Silver appended
        # .100 then .700 of one second, and Lakebase holds a repair at .300. The
        # µs stale check reloads A, so the row filter has to be in µs too: in
        # seconds it took the whole second, .100's own ids survived, and a
        # shared id took whichever generation's text came last.
        second = PREPPED + timedelta(minutes=1)
        older = second + timedelta(milliseconds=100)
        repaired = second + timedelta(milliseconds=300)
        newer = second + timedelta(milliseconds=700)
        self.assertEqual(int(older.timestamp()), int(newer.timestamp()))
        shared, old_id, new_id = (f"{A}#{n}" for n in ("shared", "old", "new"))
        old_rows = [
            _chunk(A, "old shared text", older, chunk_id=shared),
            _chunk(A, "old only text", older, chunk_id=old_id),
        ]
        new_rows = [
            _chunk(A, "new shared text", newer, chunk_id=shared),
            _chunk(A, "new only text", newer, chunk_id=new_id),
        ]
        for full_refresh in ("false", "true"):
            for order, chunks in (
                ("older rows first", old_rows + new_rows),
                ("newer rows first", new_rows + old_rows),
            ):
                with self.subTest(order, full_refresh=full_refresh):
                    conn, error, out = _run_loader(
                        chunks,
                        bronze=[_parsed(A)],
                        conn=_Conn(
                            loaded={A: repaired}, rows={A: {f"{A}#r": "repair text"}}
                        ),
                        full_refresh=full_refresh,
                    )
                    summary = self.assertSucceeded(error)
                    self.assertEqual(summary["documents_written"], 1)
                    self.assertEqual(summary["chunks_written"], 2)
                    # Only .700's chunks: no .100 id, the shared id has .700's
                    # text, and the repair's own row is gone with the DELETE.
                    self.assertEqual(
                        conn.rows[A],
                        {shared: "new shared text", new_id: "new only text"},
                    )
                    self.assertEqual(conn.prepped_at[A], newer)
                    self.assertIn(
                        "skipped 2 chunk row(s) from superseded prep generations", out
                    )
                    self.assertEqual(summary["kept_repairs"], 0)
                    self.assertEqual(summary["standing_prep_holes"], 0)

    def test_an_older_silver_generation_in_the_repairs_second_replaces_nothing(self):
        # The base case: silver holds only .100, Lakebase a repair at .300
        # of the same second. The repair is newer, so it's kept in both modes.
        # A full refresh re-preps it, and here the re-prep returns nothing, so
        # its rows stay.
        second = PREPPED + timedelta(minutes=1)
        older = second + timedelta(milliseconds=100)
        repaired = second + timedelta(milliseconds=300)
        for full_refresh in ("false", "true"):
            with self.subTest(full_refresh=full_refresh):
                conn, error, _ = _run_loader(
                    [_chunk(A, "old text", older, chunk_id=f"{A}#old")],
                    bronze=[_parsed(A)],
                    conn=_Conn(
                        loaded={A: repaired}, rows={A: {f"{A}#r": "repair text"}}
                    ),
                    full_refresh=full_refresh,
                )
                summary = self.assertSucceeded(error)
                self.assertEqual(summary["documents_written"], 0)
                self.assertEqual(summary["chunks_written"], 0)
                self.assertEqual(conn.deleted, [])
                self.assertEqual(conn.rows[A], {f"{A}#r": "repair text"})
                self.assertNotIn(A, conn.prepped_at)
                self.assertEqual(summary["kept_beside_silver"], [A])
                self.assertEqual(summary["standing_prep_holes"], 0)

    def test_a_naive_silver_time_is_written_as_the_same_instant(self):
        # collect() returns a Spark TIMESTAMP naive, in the driver's local
        # zone. The loader writes it tz-aware, so Postgres stores the instant
        # the generation filter read, whatever the session's TimeZone.
        tzset = getattr(time, "tzset", None)
        if tzset is None:
            self.skipTest("time.tzset is Unix-only")
        self.addCleanup(tzset)
        with mock.patch.dict(os.environ, {"TZ": "America/New_York"}):
            tzset()
            naive = PREPPED.astimezone().replace(tzinfo=None)
            self.assertEqual(naive.hour, 14)  # 19:00 UTC, as New York's wall clock
            conn, error, _ = _run_loader([_chunk(A, at=naive)])
        self.assertEqual(self.assertSucceeded(error)["documents_written"], 1)
        self.assertIsNotNone(conn.prepped_at[A].tzinfo)
        self.assertEqual(conn.prepped_at[A], PREPPED)

    def test_a_repair_only_run_rebuilds_the_bm25_index(self):
        # BM25's statistics are build-time only, so a run
        # whose only writes are re-preps must still REINDEX. A run that writes
        # nothing doesn't.
        repaired = PREPPED + timedelta(minutes=1)
        reindex = ["REINDEX INDEX CONCURRENTLY public.idx_document_chunks_bm25"]
        for why, kwargs, expected in (
            ("a hole re-prepped", {"bronze": [_parsed(A), _parsed(B, OLD)]}, reindex),
            (
                "a full refresh re-prep",
                {
                    "bronze": [_parsed(A), _parsed(B, OLD)],
                    "full_refresh": "true",
                    "loaded": {B: repaired},
                },
                reindex,
            ),
            ("nothing to write", {"bronze": [_parsed(A)]}, []),
        ):
            with self.subTest(why):
                loaded = {A: PREPPED, **kwargs.pop("loaded", {})}
                full = kwargs.get("full_refresh") == "true"
                conn, error, _ = _run_loader(
                    [] if full else [_chunk(A)],
                    conn=_Conn(loaded=loaded, bm25=True),
                    reprep={B: [_reprepped(B)]},
                    **kwargs,
                )
                summary = self.assertSucceeded(error)
                self.assertEqual(summary["documents_written"], 0)
                self.assertEqual(conn.reindexed, expected)

    def test_a_repair_is_stamped_at_the_parse_it_covers_plus_1_us(self):
        # In the pipeline's clock, whatever this driver's
        # says, ahead or behind.
        for parse in (
            datetime.now(timezone.utc) + timedelta(hours=1),
            PARSED,
            PARSED + timedelta(microseconds=999_999),
        ):
            with self.subTest(parse=parse):
                conn, error, _ = _run_loader(
                    [], bronze=[_parsed(B, parse)], reprep={B: [_reprepped(B)]}
                )
                self.assertSucceeded(error)
                self.assertEqual(conn.prepped_at[B], parse + timedelta(microseconds=1))

    def test_a_parse_that_lands_during_the_re_prep_is_a_hole_next_run(self):
        # The stamp race. The run read B's newest parse T1 at its start;
        # T2 landed while the re-prep query ran (the query reads each path's
        # newest row). A repair stamped with the wall clock after the query
        # would be newer than T2 and hide it as a kept path. At
        # T1 + 1 µs it's older, so the next run sees T2 as a hole.
        t1 = PARSED
        t2 = PARSED + timedelta(seconds=1)
        bronze = [_parsed(B, t1)]
        conn, error, _ = _run_loader(
            [],
            bronze=bronze,
            reprep={B: [_reprepped(B)]},
            during_reprep=lambda: bronze.append(_parsed(B, t2)),
        )
        self.assertEqual(self.assertSucceeded(error)["prep_holes_repaired"], 1)
        stamp = conn.prepped_at[B]
        self.assertEqual(stamp, t1 + timedelta(microseconds=1))
        self.assertLess(stamp, t2)
        # The next run: B is a hole again (re-prepped), not a kept repair.
        spark = []
        _, error, out = _run_loader(
            [],
            bronze=bronze,
            conn=_Conn(loaded={B: stamp}),
            reprep={B: [_reprepped(B)]},
            started="",
            spark_out=spark,
        )
        summary = self.assertSucceeded(error)
        ((_, args),) = spark[0].sql_calls
        self.assertEqual(args, {"p0": B})
        self.assertEqual(summary["prep_holes_repaired"], 1)
        self.assertEqual(summary["kept_repairs"], 1)
        self.assertIn("Prep holes found: 1; re-prepped and loaded: 1", out)

    def test_a_full_refresh_kept_target_keeps_the_repair_time_stamp(self):
        # A kept target isn't a hole. Its parse P is
        # older than silver's generation S, which is older than the repair L
        # (P + 1 µs < S < L). Stamped at P + 1 µs, the next normal run saw
        # silver newer than Lakebase and loaded S over the refreshed repair.
        parse, silver, repair = PARSED, PREPPED, REPAIRED
        self.assertLess(parse + timedelta(microseconds=1), silver)
        self.assertLess(silver, repair)
        chunks = [_chunk(A, "silver text", silver, chunk_id=f"{A}#s")]
        bronze = [_parsed(A, parse)]
        conn, error, _ = _run_loader(
            chunks,
            bronze=bronze,
            conn=_Conn(loaded={A: repair}, rows={A: {f"{A}#r": "repair text"}}),
            reprep={A: [_reprepped(A, "refreshed text")]},
            full_refresh="true",
        )
        summary = self.assertSucceeded(error)
        self.assertEqual(summary["full_refresh_reprepped"], 1)
        refreshed_rows = dict(conn.rows[A])
        self.assertEqual(list(refreshed_rows.values()), ["refreshed text"])
        stamp = conn.prepped_at[A]
        self.assertGreater(stamp, repair)
        # The next normal run keeps the refreshed repair: no silver load.
        conn, error, out = _run_loader(
            chunks,
            bronze=bronze,
            conn=_Conn(loaded={A: stamp}, rows={A: refreshed_rows}),
        )
        summary = self.assertSucceeded(error)
        self.assertEqual(summary["documents_written"], 0)
        self.assertEqual(conn.deleted, [])
        self.assertEqual(conn.rows[A], refreshed_rows)
        self.assertEqual(summary["kept_beside_silver"], [A])
        self.assertIn("0 document(s) need (re)loading.", out)

    def test_in_one_full_refresh_a_hole_gets_the_parse_stamp_a_kept_target_not(self):
        # A is kept AND a hole (parsed after its repair), so it gets
        # the hole stamp; B is only kept, so it keeps the repair time.
        later_parse = REPAIRED + timedelta(minutes=1)
        conn, error, _ = _run_loader(
            [],
            bronze=[_parsed(A, later_parse), _parsed(B, OLD)],
            conn=_Conn(loaded={A: REPAIRED, B: REPAIRED}),
            reprep={A: [_reprepped(A)], B: [_reprepped(B)]},
            full_refresh="true",
        )
        summary = self.assertSucceeded(error)
        self.assertEqual(summary["prep_holes_repaired"], 1)
        self.assertEqual(summary["full_refresh_reprepped"], 1)
        self.assertEqual(conn.prepped_at[A], later_parse + timedelta(microseconds=1))
        self.assertGreater(
            conn.prepped_at[B], datetime.now(timezone.utc) - timedelta(minutes=5)
        )

    def test_a_re_prep_that_fails_again_keeps_the_hole_named(self):
        for kwargs, why in (
            ({}, "ai_prep_search returned no chunks again"),
            (
                {"reprep": {B: [_reprepped(B, "cannot embed")]}},
                "embedding failed for at least one chunk",
            ),
            (
                {"reprep": {B: [_reprepped(B)]}, "conn": _Conn(fail_writes={B})},
                f"write failed: write failed for {B}",
            ),
            (
                {"reprep_error": RuntimeError("AI_FUNCTION_NOT_FOUND ai_prep_search")},
                "re-prep query failed: RuntimeError: AI_FUNCTION_NOT_FOUND",
            ),
        ):
            with self.subTest(why=why):
                # An old hole: the run stays green, and names it with the reason.
                conn, error, out = _run_loader(
                    [_chunk(A)],
                    bronze=[_parsed(A), _parsed(B, OLD)],
                    zero_texts={"cannot embed"},
                    **kwargs,
                )
                summary = self.assertSucceeded(error)
                self.assertEqual(summary["standing_prep_holes"], 1)
                self.assertEqual(summary["standing_prep_holes_first"], [B])
                self.assertEqual(summary["prep_holes_repaired"], 0)
                self.assertEqual(summary["prep_holes_repair_failed"], 1)
                self.assertEqual(conn.committed, {A})
                self.assertIn(f"failed again: {B} ({why}", out)
                # A new one: the run fails and names it, with the same reason.
                kwargs.pop("conn", None)
                _, error, _ = _run_loader(
                    [_chunk(A)],
                    bronze=[_parsed(A), _parsed(B)],
                    zero_texts={"cannot embed"},
                    conn=_Conn(fail_writes={B}) if "write" in why else None,
                    **kwargs,
                )
                self.assertIsInstance(error, RuntimeError)
                self.assertIn(f"failed too: {B} ({why}", str(error))

    def test_max_repairs_bounds_it_newest_parse_first(self):
        spark = []
        bronze = [_parsed(A, OLD), _parsed(B, OLD + timedelta(minutes=1)), _parsed(C)]
        reprep = {p: [_reprepped(p)] for p in (A, B, C)}
        _, error, out = _run_loader(
            [], bronze=bronze, reprep=reprep, max_repairs="2", spark_out=spark
        )
        summary = self.assertSucceeded(error)
        self.assertEqual(summary["prep_holes_repaired"], 2)
        self.assertEqual(summary["standing_prep_holes_first"], [A])
        ((_, args),) = spark[0].sql_calls
        self.assertEqual(args, {"p0": C, "p1": B})
        self.assertIn("past max_repairs=2: 1.", out)

    def test_a_new_hole_past_max_repairs_still_fails(self):
        _, error, _ = _run_loader([], bronze=[_parsed(B)], max_repairs="0")
        self.assertIsInstance(error, RuntimeError)
        self.assertIn(f"{B} (not re-prepped: past max_repairs)", str(error))

    def test_max_repairs_0_turns_the_repair_off(self):
        spark = []
        _, error, _ = _run_loader(
            [], bronze=[_parsed(B, OLD)], max_repairs="0", spark_out=spark
        )
        self.assertEqual(self.assertSucceeded(error)["standing_prep_holes"], 1)
        self.assertEqual(spark[0].sql_calls, [])

    def test_no_path_is_pasted_into_the_query(self):
        quoted = "dbfs:/Volumes/cat/sch/documents_input/o'neil.pdf"
        spark = []
        self.assertSucceeded(
            _run_loader(
                [],
                bronze=[_parsed(quoted, OLD)],
                reprep={quoted: [_reprepped(quoted)]},
                spark_out=spark,
            )[1]
        )
        ((query, args),) = spark[0].sql_calls
        self.assertNotIn("o'neil", query)
        self.assertIn("WHERE document_path IN (:p0)", query)
        self.assertIn("FROM cat.sch.bronze_doc_parsed", query)
        self.assertEqual(args, {"p0": quoted})

    def test_the_re_prep_query_is_the_pipelines_own(self):
        """REPREP_SQL repeats silver_doc_chunks.sql's prep, typing and filter."""
        loader = LOADER.read_text()
        silver = SILVER_SQL.read_text()
        shared = [
            "ai_prep_search(parsed_content, map('version', '2.0')) AS prep",
            "to_json(prep:document:contents)",
            re.search(r"'ARRAY<STRUCT<chunk_id.*?>>>>'", silver).group(0),
            "chunk.pages[0].page_id AS page_id",
            "chunk.pages[0].image_uri AS image_uri",
            "LATERAL VIEW explode(contents) c AS chunk",
            "WHERE chunk.chunk_to_embed IS NOT NULL\n"
            "  AND length(trim(chunk.chunk_to_embed)) > 0",
        ]
        for text in shared:
            with self.subTest(text=text[:40]):
                self.assertIn(text, silver)
                self.assertIn(text, loader)
        # The newest parse of each hole, not every parse.
        self.assertIn(
            "QUALIFY row_number() OVER (PARTITION BY document_path "
            "ORDER BY extracted_at DESC) = 1",
            loader,
        )


E, L, M, N = (f"dbfs:/Volumes/cat/sch/documents_input/{n}.pdf" for n in "elmn")
REPAIRED = PREPPED + timedelta(minutes=1)
FIRST = OLD + timedelta(minutes=1)


def _loader_sql(name: str) -> str:
    """A query constant's text, from the notebook's source."""
    return re.search(rf'^{name} = """(.*?)"""', LOADER.read_text(), re.S | re.M).group(
        1
    )


class KeptSplitTest(_Case):
    """The kept paths, split at the start.

    kept_repairs have a bronze or a silver row; lakebase_only have neither.
    """

    def test_kept_repairs_have_a_bronze_or_silver_row_lakebase_only_neither(self):
        # A: a repair with a bronze row and no silver rows. B: a repair beside
        # an older silver generation. E: newer than silver with no bronze row
        # (only a bronze-only full refresh makes one). L, M: Lakebase only.
        # D: silver's own generation, not kept.
        conn, error, out = _run_loader(
            [_chunk(B, at=FIRST), _chunk(E, at=FIRST), _chunk(D)],
            bronze=[_parsed(A, OLD), _parsed(B, OLD), _parsed(D, OLD)],
            conn=_Conn(
                loaded={
                    A: REPAIRED,
                    B: REPAIRED,
                    E: REPAIRED,
                    L: REPAIRED,
                    M: REPAIRED,
                    D: PREPPED,
                }
            ),
        )
        summary = self.assertSucceeded(error)
        self.assertEqual(summary["kept_repairs"], 3)
        self.assertEqual(summary["kept_beside_silver"], [B, E])
        self.assertEqual(summary["lakebase_only"], 2)
        self.assertEqual(summary["lakebase_only_first"], [L, M])
        # The sum is what kept_repairs counted before the split.
        self.assertEqual(summary["kept_repairs"] + summary["lakebase_only"], 5)
        self.assertEqual(summary["documents_written"], 0)
        self.assertEqual(conn.deleted, [])
        lines = out.splitlines()
        (kept_line,) = [x for x in lines if "hold chunks newer than silver's" in x]
        self.assertTrue(
            kept_line.startswith(
                "3 document(s) hold chunks newer than silver's (2 beside an older "
                "silver generation)"
            ),
            kept_line,
        )
        self.assertTrue(kept_line.endswith(f": {A}, {B}, {E}"), kept_line)
        # The lakebase_only line doesn't use the phrase AGENTS.md's no-silver-
        # refresh rule quotes, so that rule fires for kept repairs only.
        (lake_line,) = [x for x in lines if "in Lakebase only" in x]
        self.assertTrue(
            lake_line.startswith(
                "2 document(s) are in Lakebase only, with no silver or bronze row"
            ),
            lake_line,
        )
        self.assertTrue(lake_line.endswith(f": {L}, {M}"), lake_line)

    def test_devs_baseline_reads_1_plus_lakebase_only(self):
        # Dev's first run after the CD, P plus the Lakebase-only
        # documents (3419 there; 30 here, to see the cap of 20).
        lake = [
            f"dbfs:/Volumes/cat/sch/documents_input/old{i:02}.pdf" for i in range(30)
        ]
        _, error, out = _run_loader(
            [_chunk(D)],
            bronze=[_parsed(A, OLD), _parsed(D, OLD)],
            conn=_Conn(loaded={A: REPAIRED, D: PREPPED, **{p: OLD for p in lake}}),
        )
        summary = self.assertSucceeded(error)
        self.assertEqual(summary["kept_repairs"], 1)
        self.assertEqual(summary["kept_beside_silver"], [])
        self.assertEqual(summary["lakebase_only"], 30)
        self.assertEqual(summary["lakebase_only_first"], sorted(lake)[:20])
        self.assertIn("(+10 more)", out)

    def test_no_bronze_table_skips_the_split(self):
        _, error, out = _run_loader(
            [],
            bronze_table=False,
            conn=_Conn(loaded={A: REPAIRED, L: REPAIRED}),
        )
        summary = self.assertSucceeded(error)
        # Every kept path, with no split; the split is null, never 0.
        self.assertEqual(summary["kept_repairs"], 2)
        self.assertIsNone(summary["lakebase_only"])
        self.assertEqual(summary["lakebase_only_first"], [])
        self.assertIsNone(summary["blank_parses"])
        self.assertIn("split is skipped", out)
        self.assertNotIn("in Lakebase only", out)

    def test_a_full_refresh_leaves_lakebase_only_alone(self):
        # A: a kept repair with a bronze row, re-prepped. E: a kept repair with
        # a silver row and no bronze row, kept and named. L: Lakebase only,
        # neither a target nor named, and its rows untouched.
        spark = []
        conn, error, out = _run_loader(
            [_chunk(E, at=FIRST)],
            bronze=[_parsed(A, OLD)],
            conn=_Conn(loaded={A: REPAIRED, E: REPAIRED, L: REPAIRED}),
            reprep={p: [_reprepped(p)] for p in (A, E, L)},
            full_refresh="true",
            spark_out=spark,
        )
        summary = self.assertSucceeded(error)
        ((_, args),) = spark[0].sql_calls
        self.assertEqual(args, {"p0": A})
        self.assertEqual(summary["full_refresh_reprepped"], 1)
        self.assertEqual(summary["full_refresh_kept"], 1)
        self.assertEqual(summary["full_refresh_kept_first"], [E])
        self.assertIn(f"{E} (no bronze row to re-prep from)", out)
        self.assertEqual(summary["lakebase_only_first"], [L])
        self.assertNotIn(L, conn.deleted)
        self.assertNotIn(L, conn.prepped_at)
        self.assertNotIn(E, conn.prepped_at)


class BlankParseTest(_Case):
    """A blank newest parse isn't a hole, fail closed."""

    def test_the_shapes(self):
        for shape, lengths, blank in (
            ("zero elements", [], True),
            ("every element blank", [0, 0, 0], True),
            ("one non-blank element", [0, 7, 0], False),
            (
                "not an array: a NULL parse, a missing key, NULL elements, another "
                "shape",
                None,
                False,
            ),
            ("an element with no content field, or not an object", [0, None], False),
            ("no row: the path has no bronze row by the check", _NO_ROW, False),
        ):
            with self.subTest(shape):
                spark = []
                conn, error, out = _run_loader(
                    [_chunk(A)],
                    bronze=[_parsed(A, OLD), _parsed(B)],
                    parses={B: lengths},
                    spark_out=spark,
                )
                ((_, blank_args),) = spark[0].blank_calls
                self.assertEqual(blank_args, {"p0": B})
                self.assertEqual(conn.committed, {A})
                if blank:
                    summary = self.assertSucceeded(error)
                    self.assertEqual(summary["blank_parses"], 1)
                    self.assertEqual(summary["blank_parses_first"], [B])
                    self.assertEqual(summary["standing_prep_holes"], 0)
                    self.assertEqual(summary["new_prep_holes"], 0)
                    self.assertEqual(summary["prep_holes_repair_failed"], 0)
                    # Never re-prepped.
                    self.assertEqual(spark[0].sql_calls, [])
                    self.assertIn(f"never fail a run): 1: {B}", out)
                    self.assertIn("0 standing, 0 new in this run.", out)
                else:
                    # A hole on the normal path: re-prepped, and as a new hole
                    # whose re-prep returned nothing, it fails the run.
                    self.assertIsInstance(error, RuntimeError)
                    self.assertIn("1 new prep hole(s)", str(error))
                    ((_, args),) = spark[0].sql_calls
                    self.assertEqual(args, {"p0": B})
                    self.assertNotIn("Blank parses", out)

    def test_a_blank_upload_no_longer_fails_its_run(self):
        # A blank-page upload used to be a new hole whose re-prep found no
        # chunks again, so the run failed, and both retries did too.
        _, error, _ = _run_loader([], bronze=[_parsed(B)], parses={B: []})
        summary = self.assertSucceeded(error)
        self.assertEqual(summary["blank_parses_first"], [B])
        self.assertEqual(summary["new_hole_check"], "ran")

    def test_a_blank_parse_takes_no_repair_slot(self):
        spark = []
        _, error, _ = _run_loader(
            [],
            bronze=[_parsed(B), _parsed(C, OLD)],
            parses={B: []},
            reprep={C: [_reprepped(C)]},
            max_repairs="1",
            spark_out=spark,
        )
        summary = self.assertSucceeded(error)
        ((_, args),) = spark[0].sql_calls
        self.assertEqual(args, {"p0": C})
        self.assertEqual(summary["prep_holes_repaired"], 1)
        self.assertEqual(summary["standing_prep_holes"], 0)
        self.assertEqual(summary["blank_parses_first"], [B])

    def test_a_failed_check_leaves_every_hole_a_hole(self):
        spark = []
        _, error, out = _run_loader(
            [],
            bronze=[_parsed(B, OLD)],
            parses={B: []},
            blank_error=RuntimeError("UNRESOLVED_ROUTINE"),
            spark_out=spark,
        )
        summary = self.assertSucceeded(error)
        self.assertIsNone(summary["blank_parses"])
        self.assertEqual(summary["blank_parses_first"], [])
        self.assertEqual(summary["standing_prep_holes_first"], [B])
        self.assertIn("WARNING: the blank-parse check failed", out)
        self.assertIn("UNRESOLVED_ROUTINE", out)
        ((_, args),) = spark[0].sql_calls
        self.assertEqual(args, {"p0": B})

    def test_only_hole_paths_are_read_in_bounded_slices(self):
        spark = []
        self.assertSucceeded(_run_loader([_chunk(A)], spark_out=spark)[1])
        self.assertEqual(spark[0].blank_calls, [])
        paths = [
            f"dbfs:/Volumes/cat/sch/documents_input/h{i:03}.pdf" for i in range(201)
        ]
        spark = []
        _, error, out = _run_loader(
            [_chunk(A)],
            bronze=[_parsed(A, OLD)]
            + [_parsed(p, OLD + timedelta(seconds=i)) for i, p in enumerate(paths)],
            parses={p: [] for p in paths},
            spark_out=spark,
        )
        summary = self.assertSucceeded(error)
        self.assertEqual([len(args) for _, args in spark[0].blank_calls], [200, 1])
        asked = [p for _, args in spark[0].blank_calls for p in args.values()]
        self.assertEqual(sorted(asked), paths)
        # Named newest parse first, like the holes.
        self.assertEqual(summary["blank_parses"], 201)
        self.assertEqual(summary["blank_parses_first"], paths[::-1][:20])
        self.assertIn("(+181 more)", out)

    def test_a_kept_repairs_blank_new_parse_is_not_re_prepped_by_a_full_refresh(self):
        # A holds a repair; a later parse (after the repair) came back blank.
        spark = []
        conn, error, _ = _run_loader(
            [],
            bronze=[_parsed(A, OLD), _parsed(A, REPAIRED + timedelta(minutes=1))],
            conn=_Conn(loaded={A: REPAIRED}),
            parses={A: [0]},
            full_refresh="true",
            spark_out=spark,
        )
        summary = self.assertSucceeded(error)
        self.assertEqual(spark[0].sql_calls, [])
        self.assertEqual(conn.deleted, [])
        self.assertEqual(summary["blank_parses_first"], [A])
        self.assertEqual(summary["full_refresh_kept"], 0)
        self.assertEqual(summary["kept_repairs"], 1)

    def test_the_blank_query_reads_the_row_the_re_prep_reads(self):
        blank = _loader_sql("BLANK_SQL")
        reprep = _loader_sql("REPREP_SQL")
        for line in (
            "  WHERE document_path IN ({paths})\n",
            "  QUALIFY row_number() OVER (PARTITION BY document_path "
            "ORDER BY extracted_at DESC) = 1\n",
        ):
            with self.subTest(line=line.strip()[:30]):
                self.assertIn(line, blank)
                self.assertIn(line, reprep)
        # Every generation is ranked, NULL ones too: no filter on the
        # content before row_number() picks the newest. The re-prep skips a
        # NULL newest parse only after it (NewestGenerationSqlTest runs both).
        for name, sql in (("BLANK_SQL", blank), ("REPREP_SQL", reprep)):
            with self.subTest(ranked=name):
                ranking = sql.split("WITH newest AS (", 1)[1].split("\n)", 1)[0]
                self.assertNotIn("parsed_content IS", ranking)
        self.assertIn("  FROM newest\n  WHERE parsed_content IS NOT NULL\n", reprep)
        # The shape silver_extract_identifiers.sql reads, and only an array.
        self.assertIn("parsed_content:document:elements AS elements", blank)
        self.assertIn(
            "parsed_content:document:elements",
            (
                REPO / "pipelines" / "silver" / "silver_extract_identifiers.sql"
            ).read_text(),
        )
        self.assertIn("CASE WHEN left(to_json(elements), 1) = '[' THEN", blank)
        self.assertIn("'ARRAY<STRUCT<content: STRING, description: STRING>>'", blank)
        self.assertIn(
            "e -> length(trim(e.content)) + coalesce(length(trim(e.description)), 0)",
            blank,
        )


_HAVE_DUCKDB = bool(
    importlib.util.find_spec("sqlglot") and importlib.util.find_spec("duckdb")
)


class _DuckBronze:
    """bronze_doc_parsed in DuckDB; the loader's own BLANK_SQL and REPREP_SQL run on it.

    The query text is the loader's, as the loader formatted it, with the
    loader's named parameters bound. sqlglot reads it as Databricks SQL and
    writes DuckDB. Two things are translated by hand, both outside the
    generation selection under test: each from_json schema (Spark's DDL string
    becomes DuckDB's JSON structure; sqlglot keeps the string as is), and
    ai_prep_search (Databricks only), a macro here that returns one chunk whose
    text is the first element's content of the parse it was given, so a test
    sees which generation was read. DuckDB is not Spark.
    """

    SCHEMAS = {
        "'ARRAY<STRUCT<content: STRING, description: STRING>>'": (
            """'[{"content": "VARCHAR", "description": "VARCHAR"}]'"""
        ),
        "'ARRAY<STRUCT<chunk_id: STRING, chunk_position: INT, "
        "chunk_to_retrieve: STRING, chunk_to_embed: STRING, "
        "pages: ARRAY<STRUCT<page_id: INT, image_uri: STRING>>>>'": (
            """'[{"chunk_id": "VARCHAR", "chunk_position": "INTEGER", """
            """"chunk_to_retrieve": "VARCHAR", "chunk_to_embed": "VARCHAR", """
            """"pages": [{"page_id": "INTEGER", "image_uri": "VARCHAR"}]}]'"""
        ),
    }

    def __init__(self, generations):
        """`generations`: (path, extracted_at, elements), elements None = NULL parse."""
        import duckdb

        self.con = duckdb.connect()
        self.con.execute("ATTACH ':memory:' AS cat")
        self.con.execute("CREATE SCHEMA cat.sch")
        self.con.execute(
            "CREATE TABLE cat.sch.bronze_doc_parsed (document_path VARCHAR, "
            "document_name VARCHAR, user_email VARCHAR, parsed_content JSON, "
            "extracted_at TIMESTAMP)"
        )
        self.con.execute(
            "CREATE MACRO ai_prep_search(parsed, options) AS json_object("
            "'document', json_object('contents', json_array(json_object("
            "'chunk_id', 'c0', 'chunk_position', 0, "
            "'chunk_to_retrieve', parsed ->> '$.document.elements[0].content', "
            "'chunk_to_embed', parsed ->> '$.document.elements[0].content', "
            "'pages', json_array()))))"
        )
        for path, at, elements in generations:
            self.con.execute(
                "INSERT INTO cat.sch.bronze_doc_parsed VALUES (?, ?, ?, ?, ?)",
                [
                    path,
                    path.rsplit("/", 1)[-1],
                    "u@x.com",
                    (
                        None
                        if elements is None
                        else json.dumps({"document": {"elements": elements}})
                    ),
                    at.astimezone(timezone.utc).replace(tzinfo=None),
                ],
            )
        self.queries: list[str] = []

    def __call__(self, query, args):
        import sqlglot

        duck = sqlglot.transpile(query, read="databricks", write="duckdb")[0]
        for spark_schema, duck_schema in self.SCHEMAS.items():
            duck = duck.replace(spark_schema, duck_schema)
        assert "ARRAY<STRUCT" not in duck, duck
        self.queries.append(duck)
        cursor = self.con.execute(duck, args)
        names = [d[0] for d in cursor.description]
        return [dict(zip(names, row)) for row in cursor.fetchall()]


@unittest.skipUnless(_HAVE_DUCKDB, "sqlglot / duckdb not installed")
class NewestGenerationSqlTest(_Case):
    """The newest generation, NULL or not.

    Two bronze generations of one path, and the loader's real BLANK_SQL and
    REPREP_SQL text on DuckDB (_DuckBronze) instead of a mocked result set.
    Both queries used to drop NULL parses BEFORE row_number() picked the
    newest, so an older generation stood in for a NULL newest one.
    """

    EMPTY: list = []
    BLANK = [{"content": "  "}, {"content": "", "description": " "}]
    OLD_TEXT = [{"content": "old text"}]
    NEW_TEXT = [{"content": "new text"}]

    def _run(self, older, newest, *, newest_at=PARSED):
        """B parsed twice, older at OLD; no silver rows, nothing in Lakebase.

        Each case runs with the rows inserted in both orders.
        """
        results = []
        for order in ("older first", "newest first"):
            rows = [(B, OLD, older), (B, newest_at, newest)]
            if order == "newest first":
                rows.reverse()
            duck = _DuckBronze(rows)
            spark = []
            conn, error, out = _run_loader(
                [],
                bronze=[_parsed(B, OLD), _parsed(B, newest_at)],
                sql_runner=duck,
                spark_out=spark,
            )
            results.append((order, conn, error, out, spark[0], duck))
        return results

    def test_an_older_empty_parse_and_a_null_newest_one_is_a_hole(self):
        # An earlier version read the older empty array, called B blank and
        # went green. The newest parse is NULL, so B is a hole; there's nothing
        # to re-prep, so as this run's parse it fails the run.
        for order, conn, error, out, spark, duck in self._run(self.EMPTY, None):
            with self.subTest(order):
                self.assertIsInstance(error, RuntimeError, out)
                self.assertIn("1 new prep hole(s)", str(error))
                self.assertIn(
                    f"{B} (ai_prep_search returned no chunks again)", str(error)
                )
                self.assertNotIn("Blank parses", out)
                ((_, blank_args),) = spark.blank_calls
                self.assertEqual(blank_args, {"p0": B})
                ((_, args),) = spark.sql_calls
                self.assertEqual(args, {"p0": B})
                self.assertEqual(conn.committed, set())
                self.assertEqual(len(duck.queries), 2)

    def test_an_older_null_parse_and_a_blank_newest_one_is_blank(self):
        for order, conn, error, out, spark, _ in self._run(None, self.BLANK):
            with self.subTest(order):
                summary = self.assertSucceeded(error)
                self.assertEqual(summary["blank_parses"], 1)
                self.assertEqual(summary["blank_parses_first"], [B])
                self.assertEqual(summary["standing_prep_holes"], 0)
                self.assertEqual(summary["new_prep_holes"], 0)
                # Never re-prepped.
                self.assertEqual(spark.sql_calls, [])
                self.assertEqual(conn.committed, set())

    def test_an_older_blank_parse_and_a_newest_with_text_is_repaired_from_it(self):
        # The base case: the newest generation's text, not the older one's.
        for order, conn, error, out, _, _ in self._run(self.BLANK, self.NEW_TEXT):
            with self.subTest(order):
                summary = self.assertSucceeded(error)
                self.assertEqual(summary["blank_parses"], 0)
                self.assertEqual(summary["prep_holes_repaired"], 1)
                self.assertEqual(conn.committed, {B})
                self.assertEqual(conn.rows, {B: {"c0": "new text"}})

    def test_a_null_newest_parse_is_not_re_prepped_from_an_older_one(self):
        # dbc9547's re-prep took the older parse's text and loaded it as the
        # repair of the NULL one. Now it finds no chunks: the hole stays
        # standing (an older hole, so the run stays green) and nothing loads.
        for order, conn, error, out, spark, _ in self._run(
            self.OLD_TEXT, None, newest_at=OLD + timedelta(hours=1)
        ):
            with self.subTest(order):
                summary = self.assertSucceeded(error)
                self.assertEqual(summary["blank_parses"], 0)
                self.assertEqual(summary["prep_holes_repaired"], 0)
                self.assertEqual(summary["prep_holes_repair_failed"], 1)
                self.assertEqual(summary["standing_prep_holes_first"], [B])
                ((_, args),) = spark.sql_calls
                self.assertEqual(args, {"p0": B})
                self.assertEqual(conn.committed, set())
                self.assertEqual(conn.rows, {})


class ConvergenceOrderTest(_Case):
    """Past a budget, least recently written first."""

    def test_past_max_docs_never_loaded_first_then_least_recently_written(self):
        # A full refresh with max_docs=1, run again and again: N has no rows,
        # then B was written longest ago, then C, then A. It used to take
        # silver's collect order, the same document every time.
        loaded = {A: PREPPED, B: PREPPED, C: PREPPED}
        written = {
            A: PREPPED - timedelta(hours=1),
            B: PREPPED - timedelta(hours=3),
            C: PREPPED - timedelta(hours=2),
        }
        chunks = [_chunk(p) for p in (A, B, C, N)]
        for turn, expected in enumerate((N, B, C, A), start=1):
            with self.subTest(turn=turn):
                conn, error, _ = _run_loader(
                    chunks,
                    conn=_Conn(loaded=loaded, written=written),
                    full_refresh="true",
                    max_docs="1",
                )
                self.assertIsInstance(error, RuntimeError)
                self.assertIn("3 past max_docs=1", str(error))
                self.assertEqual(conn.committed, {expected})
                loaded[expected] = PREPPED
                written[expected] = PREPPED + timedelta(minutes=turn)

    def test_a_repeated_full_refresh_re_preps_every_kept_repair_in_turn(self):
        # Three kept repairs, max_repairs=1. The full refresh used to take
        # the newest parse first, then the path: A on every run.
        written = {
            A: REPAIRED + timedelta(minutes=2),
            B: REPAIRED,
            C: REPAIRED + timedelta(minutes=1),
        }
        for turn, (expected, kept_first) in enumerate(
            ((B, [C, A]), (C, [A, B]), (A, [B, C])), start=1
        ):
            with self.subTest(turn=turn):
                spark = []
                conn, error, out = _run_loader(
                    [],
                    bronze=[_parsed(p, OLD) for p in (A, B, C)],
                    conn=_Conn(
                        loaded={A: REPAIRED, B: REPAIRED, C: REPAIRED},
                        written=written,
                    ),
                    reprep={p: [_reprepped(p)] for p in (A, B, C)},
                    max_repairs="1",
                    full_refresh="true",
                    spark_out=spark,
                )
                summary = self.assertSucceeded(error)
                ((_, args),) = spark[0].sql_calls
                self.assertEqual(args, {"p0": expected})
                self.assertEqual(summary["full_refresh_kept_first"], kept_first)
                self.assertIn(
                    "kept: "
                    + ", ".join(
                        f"{p} (not re-prepped: past max_repairs)" for p in kept_first
                    ),
                    out,
                )
                written[expected] = REPAIRED + timedelta(minutes=10 + turn)

    def test_the_prep_holes_stay_newest_parse_first(self):
        # Unchanged: a hole this run made goes before older ones.
        spark = []
        _, error, _ = _run_loader(
            [],
            bronze=[_parsed(A, OLD), _parsed(B)],
            conn=_Conn(written={}),
            reprep={A: [_reprepped(A)], B: [_reprepped(B)]},
            spark_out=spark,
        )
        self.assertSucceeded(error)
        ((_, args),) = spark[0].sql_calls
        self.assertEqual(args, {"p0": B, "p1": A})


def _uri_keeping_non_ascii(path: str) -> str:
    """java.net.URI's toString form: space, % and the like escaped, é kept."""
    return "".join(c if ord(c) > 127 else quote(c) for c in path)


@unittest.skipIf(FilesAPI is None, "databricks-sdk isn't installed")
class BronzeDropTest(_Case):
    """Files in documents_input with no bronze row.

    Every listed file is matched to bronze_doc_parsed's paths; one with no row
    is counted and named with its reason, newest first. Report only: the run
    stays green and nothing is written. It runs only after a refresh that
    succeeded, with a bronze table, a run start and documents_input; else it
    is skipped with its reason, and its counts are null.
    """

    def _run(self, volume, in_bronze, **kw):
        """`in_bronze`: bronze's document_path values, each fully ingested
        (silver and Lakebase current), so the run has nothing else to do."""
        paths = list(in_bronze)
        spark = []
        conn, error, out = _run_loader(
            [_chunk(p) for p in paths],
            bronze=[_parsed(p, OLD) for p in paths],
            conn=_Conn(loaded={p: PREPPED for p in paths}),
            volume=volume,
            spark_out=spark,
            **kw,
        )
        return self.assertSucceeded(error), out, conn, spark[0]

    def test_a_file_with_no_bronze_row_is_counted_and_named(self):
        volume = _Volume(
            {
                f"{INPUT}/a.pdf": (10, LISTED_MS),
                f"{INPUT}/empty.pdf": (0, LISTED_MS + 2),
                f"{INPUT}/null-parse.pdf": (10, LISTED_MS + 1),
                f"{INPUT}/notes.txt": (5, LISTED_MS),
                f"{INPUT}/scan.Pdf": (9, LISTED_MS),
            }
        )
        result, out, conn, spark = self._run(volume, [f"dbfs:{INPUT}/a.pdf"])
        self.assertEqual(result["bronze_drop_check"], "ran")
        self.assertEqual(result["input_files"], 5)
        self.assertEqual(result["input_files_too_new"], 0)
        self.assertEqual(result["bronze_drops"], 4)
        self.assertEqual(
            result["bronze_drops_first"],
            [
                f"{INPUT}/empty.pdf",
                f"{INPUT}/null-parse.pdf",
                f"{INPUT}/notes.txt",
                f"{INPUT}/scan.Pdf",
            ],
        )
        self.assertIn("4 of 5 listed", out)
        self.assertIn(f"{INPUT}/empty.pdf (empty file (has_content))", out)
        self.assertIn(
            f"{INPUT}/null-parse.pdf (not empty: a NULL parse (has_parsed_content), "
            "or never read)",
            out,
        )
        self.assertIn(
            f"{INPUT}/notes.txt (name outside bronze's glob, never read)", out
        )
        # Bronze's glob reads a suffix in any case, so a mixed-case name
        # with no row is a NULL parse or never read, not outside the glob.
        self.assertIn(
            f"{INPUT}/scan.Pdf (not empty: a NULL parse (has_parsed_content), "
            "or never read)",
            out,
        )
        # Report only: nothing written to Lakebase, no query run on bronze.
        self.assertEqual(conn.committed, set())
        self.assertEqual(conn.deleted, [])
        self.assertEqual(spark.sql_calls, [])
        self.assertEqual(spark.blank_calls, [])

    def test_odd_names_and_subfolders_match_their_bronze_rows(self):
        names = [
            "a b.pdf",
            "100%.pdf",
            "café.pdf",
            "日本.png",
            "a%20b.pdf",
            "sub/x.pdf",
            "sub dir/deeper/y é%.JPG",
        ]
        listed = [f"{INPUT}/{n}" for n in names]
        forms = {
            "raw": lambda p: f"dbfs:{p}",
            "percent-encoded": lambda p: f"dbfs:{quote(p)}",
            "URI, non-ASCII kept": lambda p: f"dbfs:{_uri_keeping_non_ascii(p)}",
            "no dbfs: prefix": lambda p: p,
        }
        for form, to_bronze in forms.items():
            with self.subTest(form=form):
                volume = _Volume({p: (10, LISTED_MS) for p in listed})
                result, _, _, _ = self._run(volume, [to_bronze(p) for p in listed])
                self.assertEqual(result["bronze_drop_check"], "ran")
                self.assertEqual(result["input_files"], len(names))
                self.assertEqual(result["bronze_drops"], 0)
                self.assertEqual(result["bronze_drops_first"], [])
                self.assertEqual(
                    {directory.rstrip("/") for directory, _ in volume.calls},
                    {
                        INPUT,
                        f"{INPUT}/sub",
                        f"{INPUT}/sub dir",
                        f"{INPUT}/sub dir/deeper",
                    },
                )
            with self.subTest(form=form, missing="the deepest one"):
                volume = _Volume({p: (10, LISTED_MS) for p in listed})
                result, _, _, _ = self._run(volume, [to_bronze(p) for p in listed[:-1]])
                self.assertEqual(result["bronze_drops"], 1)
                self.assertEqual(result["bronze_drops_first"], [listed[-1]])

    def test_a_paged_listing_is_read_to_the_end(self):
        files = [f"{INPUT}/{n}.pdf" for n in "abcde"] + [
            f"{INPUT}/sub/{n}.pdf" for n in "xyz"
        ]
        # Two entries a page: the input's 5 files and its folder take 3 pages,
        # the folder's 3 files 2. The last file of each isn't in bronze.
        volume = _Volume({p: (10, LISTED_MS) for p in files}, page_size=2)
        missing = [f"{INPUT}/e.pdf", f"{INPUT}/sub/z.pdf"]
        result, _, _, _ = self._run(
            volume, [f"dbfs:{p}" for p in files if p not in missing]
        )
        self.assertEqual(result["input_files"], 8)
        self.assertEqual(result["bronze_drops"], 2)
        self.assertEqual(sorted(result["bronze_drops_first"]), missing)
        self.assertEqual(
            [token for directory, token in volume.calls if directory == INPUT],
            [None, "2", "4"],
        )
        self.assertEqual(
            [token for directory, token in volume.calls if directory != INPUT],
            [None, "2"],
        )

    def test_an_empty_listing_ran_and_names_nothing(self):
        volume = _Volume({})
        result, out, _, _ = self._run(volume, [f"dbfs:{INPUT}/gone.pdf"])
        self.assertEqual(result["bronze_drop_check"], "ran")
        self.assertEqual(result["input_files"], 0)
        self.assertEqual(result["input_files_too_new"], 0)
        self.assertEqual(result["bronze_drops"], 0)
        self.assertEqual(result["bronze_drops_first"], [])
        self.assertIn("0 of 0 listed.", out)

    def test_no_bronze_table_skips_the_check(self):
        volume = _Volume({f"{INPUT}/a.pdf": (10, LISTED_MS)})
        _, error, out = _run_loader([], bronze_table=False, volume=volume)
        result = self.assertSucceeded(error)
        self.assertEqual(result["bronze_drop_check"], "skipped: no bronze table")
        for field in ("input_files", "input_files_too_new", "bronze_drops"):
            self.assertIsNone(result[field], field)
        self.assertEqual(result["bronze_drops_first"], [])
        self.assertEqual(volume.calls, [])
        self.assertIn("Bronze-drop check skipped (no bronze table).", out)

    def test_it_runs_only_after_a_refresh_that_succeeded(self):
        listed = {f"{INPUT}/a.pdf": (10, LISTED_MS)}
        for result_state in ("failed", "upstream_failed", "canceled", "", "{{x}}"):
            with self.subTest(refresh_result=result_state):
                volume = _Volume(listed)
                result, out, _, _ = self._run(volume, [], refresh_result=result_state)
                self.assertTrue(
                    result["bronze_drop_check"].startswith(
                        "skipped: this run's refresh task result is "
                        f"{result_state or 'blank'}, not success"
                    ),
                    result["bronze_drop_check"],
                )
                self.assertIsNone(result["bronze_drops"])
                self.assertIsNone(result["input_files"])
                self.assertEqual(volume.calls, [])
        with self.subTest(refresh_result="SUCCESS"):
            result, _, _, _ = self._run(_Volume(listed), [], refresh_result="SUCCESS")
            self.assertEqual(result["bronze_drop_check"], "ran")
            self.assertEqual(result["bronze_drops"], 1)
        for kw, why in (
            ({"documents_input": ""}, "documents_input is blank"),
            ({"started": ""}, "run_started_ms is blank"),
        ):
            with self.subTest(**kw):
                volume = _Volume(listed)
                result, _, _, _ = self._run(volume, [], **kw)
                self.assertEqual(result["bronze_drop_check"], f"skipped: {why}")
                self.assertIsNone(result["bronze_drops"])
                self.assertEqual(volume.calls, [])

    def test_a_file_newer_than_the_window_waits_for_the_next_run(self):
        judged_before = STARTED_MS - 120_000
        volume = _Volume(
            {
                f"{INPUT}/at-the-window.pdf": (10, judged_before),
                f"{INPUT}/just-before.pdf": (10, judged_before - 1),
                f"{INPUT}/new-and-parsed.pdf": (10, judged_before + 5_000),
            }
        )
        result, out, _, _ = self._run(volume, [f"dbfs:{INPUT}/new-and-parsed.pdf"])
        self.assertEqual(result["input_files"], 3)
        self.assertEqual(result["input_files_too_new"], 1)
        self.assertEqual(result["bronze_drops"], 1)
        self.assertEqual(result["bronze_drops_first"], [f"{INPUT}/just-before.pdf"])
        self.assertIn("1 newer than this run's start less 120 s wait", out)

    def test_a_failed_listing_is_skipped_and_the_run_stays_green(self):
        volume = _Volume({}, error=_NoSuchDirectory(INPUT))
        result, out, _, _ = self._run(volume, [])
        self.assertEqual(
            result["bronze_drop_check"],
            f"skipped: listing {INPUT}/ failed: _NoSuchDirectory: {INPUT}",
        )
        self.assertIsNone(result["bronze_drops"])
        self.assertIn("WARNING: the bronze-drop check is skipped", out)


# Names bronze must read and the poll must count, and names it must not.
GLOB_READ = (
    "a.pdf",
    "b.PDF",
    "c.Pdf",
    "d.pDF",
    "e.png",
    "f.Png",
    "g.jpg",
    "h.JpG",
    "i.jpeg",
    "j.JPEG",
    "k.Jpeg",
    "scan.Pdf",
    "jane.doe_20261209_110000_Scan.Pdf",  # the upload route's name form
)
GLOB_NOT_READ = ("a.txt", "b.pdf.tmp", "c", "pdf", "d.tiff", "e.gif", "f.pdfx", "g.jpe")
OUTSIDE_THE_GLOB = "name outside bronze's glob, never read"


def _glob_regex(glob: str) -> "re.Pattern[str]":
    """Hadoop's GlobPattern for the subset bronze's glob uses: *, ?, [class] and
    {a,b}, matched case-sensitively like its java regex (no CASE_INSENSITIVE
    flag). Anything outside that subset raises, so a new glob can't be misread.
    """
    out, i, depth = [], 0, 0
    while i < len(glob):
        c = glob[i]
        if c == "*":
            out.append(".*")
        elif c == "?":
            out.append(".")
        elif c == "[":
            j = glob.index("]", i + 1)
            body = glob[i + 1 : j]
            if not body or body[0] in "!^" or "-" in body or "\\" in body:
                raise ValueError(f"class outside the model: [{body}]")
            out.append("[" + re.escape(body) + "]")
            i = j
        elif c == "{":
            if depth:
                raise ValueError("nested braces are outside the model")
            depth += 1
            out.append("(?:")
        elif c == "," and depth:
            out.append("|")
        elif c == "}" and depth:
            depth -= 1
            out.append(")")
        elif c == "\\":
            raise ValueError("escapes are outside the model")
        else:
            out.append(re.escape(c))
        i += 1
    if depth:
        raise ValueError("unclosed brace")
    return re.compile("".join(out))


class BronzeGlobCaseTest(unittest.TestCase):
    """Bronze_doc_parsed.sql's glob reads pdf, png, jpg and jpeg in any
    case, and the loader's drop check and the ingest poll agree with it name by
    name. Before, the glob read only all-lower or all-upper suffixes, so an
    upload of Scan.Pdf got a 200 and stayed 'processing' forever, while the poll
    counted it as waiting.
    """

    MODULE = "_ingest_poll_for_the_glob"

    @classmethod
    def setUpClass(cls):
        found = re.search(r"pathGlobFilter\s*=>\s*'([^']*)'", BRONZE_SQL.read_text())
        assert found, "no pathGlobFilter in bronze_doc_parsed.sql"
        cls.glob_text = found.group(1)
        cls.glob = _glob_regex(cls.glob_text)
        # The loader's BRONZE_SUFFIXES and _drop_reason, cut from its AST: the
        # notebook's other cells need Spark and a workspace.
        tree = ast.parse(LOADER.read_text())
        keep = [
            node
            for node in tree.body
            if (
                isinstance(node, ast.Assign)
                and any(getattr(t, "id", "") == "BRONZE_SUFFIXES" for t in node.targets)
            )
            or (isinstance(node, ast.FunctionDef) and node.name == "_drop_reason")
        ]
        assert len(keep) == 2, [type(node).__name__ for node in keep]
        scope = {"posixpath": posixpath}
        module = ast.Module(body=keep, type_ignores=[])
        exec(compile(module, str(LOADER), "exec"), scope)
        cls.bronze_suffixes = scope["BRONZE_SUFFIXES"]
        cls.drop_reason = staticmethod(scope["_drop_reason"])
        # The poll by path, as IngestPollReadsTheCountsTest does.
        spec = importlib.util.spec_from_file_location(cls.MODULE, INGEST_POLL)
        cls.poll = importlib.util.module_from_spec(spec)
        sys.modules[cls.MODULE] = cls.poll  # @dataclass looks its module up
        spec.loader.exec_module(cls.poll)

    @classmethod
    def tearDownClass(cls):
        sys.modules.pop(cls.MODULE, None)

    def _every_case(self, suffix):
        """Each spelling of the suffix: '.pdf', '.pdF', ..., '.PDF'."""
        letters = [(c.lower(), c.upper()) if c.isalpha() else (c,) for c in suffix]
        return ["".join(chars) for chars in itertools.product(*letters)]

    def test_the_model_reads_globs_case_sensitively(self):
        model = _glob_regex("*.{pdf,PDF}")
        self.assertTrue(model.fullmatch("a.pdf"))
        self.assertTrue(model.fullmatch("a.PDF"))
        self.assertFalse(model.fullmatch("a.Pdf"))
        for outside in ("*.[!p]df", "*.[a-z]df", "*.{p{d,f}}", r"*.\pdf", "*.{pdf"):
            with self.subTest(glob=outside):
                with self.assertRaises(ValueError):
                    _glob_regex(outside)

    def test_the_glob_the_loader_and_the_poll_name_the_same_suffixes(self):
        inner = re.fullmatch(r"\*\.\{([^{}]*)\}", self.glob_text)
        self.assertTrue(inner, self.glob_text)
        # '[pP][dD][fF]' -> '.pdf': each class's first letter, lowercased.
        glob_suffixes = {
            "." + re.sub(r"\[([^\]]+)\]", lambda m: m.group(1)[0], alt).lower()
            for alt in inner.group(1).split(",")
        }
        self.assertEqual(set(self.bronze_suffixes), glob_suffixes)
        self.assertEqual(set(self.poll.INGEST_SUFFIXES), glob_suffixes)

    def test_bronze_reads_every_case_of_each_suffix(self):
        suffixes = sorted({s.lower() for s in self.bronze_suffixes})
        spelled = [f"x{case}" for s in suffixes for case in self._every_case(s)]
        self.assertEqual(len(spelled), 8 + 8 + 8 + 16)  # .jpeg has 16 spellings
        for name in GLOB_READ + tuple(spelled):
            with self.subTest(name=name):
                self.assertTrue(self.glob.fullmatch(name), f"bronze skips {name}")
        for name in GLOB_NOT_READ:
            with self.subTest(name=name):
                self.assertFalse(self.glob.fullmatch(name), f"bronze reads {name}")

    def test_the_poll_counts_exactly_the_files_bronze_reads(self):
        # Whatever the fix: a file the poll waits for is one bronze reads, and
        # the other way round, or an upload sits in 'processing' forever.
        for name in GLOB_READ + GLOB_NOT_READ:
            with self.subTest(name=name):
                self.assertEqual(
                    self.poll.is_ingest_file(name),
                    bool(self.glob.fullmatch(name)),
                    name,
                )

    def test_an_upload_name_cut_to_length_is_still_read_by_bronze(self):
        # The upload route cuts the client's filename to 150 characters. A cut
        # that drops a 155-character PDF name's ".pdf" means bronze never reads
        # the file. The cut must keep each suffix bronze reads, in
        # any case. safe_path_segment is cut from routes/documents.py's AST
        # (the route needs FastAPI and the app's config), with the poll above
        # as its ingest_poll.
        tree = ast.parse(DOCUMENTS_ROUTE.read_text())
        keep = [
            node
            for node in tree.body
            if (
                isinstance(node, ast.Assign)
                and any(
                    getattr(t, "id", "") == "_UNSAFE_NAME_CHARS" for t in node.targets
                )
            )
            or (isinstance(node, ast.FunctionDef) and node.name == "safe_path_segment")
        ]
        self.assertEqual(len(keep), 2, [type(node).__name__ for node in keep])
        scope = {"re": re, "Optional": Optional, "ingest_poll": self.poll}
        module = ast.Module(body=keep, type_ignores=[])
        exec(compile(module, str(DOCUMENTS_ROUTE), "exec"), scope)
        segment = scope["safe_path_segment"]
        for suffix in sorted(self.bronze_suffixes):
            for case in self._every_case(suffix):
                name = "x" * (155 - len(case)) + case
                with self.subTest(name=name):
                    # The route's {local part}_{date}_{time}_{segment}.
                    leaf = f"tester_20261212_050000_{segment(name)}"
                    self.assertTrue(self.glob.fullmatch(leaf), f"bronze skips {leaf}")

    def test_the_drop_check_follows_bronzes_glob(self):
        # The drop check calls a name "outside the glob" exactly when bronze's
        # glob skips it, so input_files = bronze's distinct paths holds.
        for name in GLOB_READ + GLOB_NOT_READ:
            with self.subTest(name=name):
                reason = self.drop_reason(f"{INPUT}/{name}", 10)
                self.assertEqual(
                    reason == OUTSIDE_THE_GLOB, not self.glob.fullmatch(name), name
                )

    def test_a_mixed_case_drop_is_not_called_outside_the_glob(self):
        reason = self.drop_reason(f"{INPUT}/scan.Pdf", 10)
        self.assertEqual(
            reason, "not empty: a NULL parse (has_parsed_content), or never read"
        )
        self.assertEqual(
            self.drop_reason(f"{INPUT}/Scan.PDF", 0), "empty file (has_content)"
        )
        self.assertEqual(self.drop_reason(f"{INPUT}/notes.txt", 10), OUTSIDE_THE_GLOB)


class IngestPollReadsTheCountsTest(_Case):
    """The poll's /health block parses what this notebook writes."""

    MODULE = "_ingest_poll_under_test"

    @classmethod
    def setUpClass(cls):
        # By path: it imports only the standard library, and the reviewer
        # app's own package layout isn't on this suite's path.
        spec = importlib.util.spec_from_file_location(cls.MODULE, INGEST_POLL)
        cls.poll = importlib.util.module_from_spec(spec)
        sys.modules[cls.MODULE] = cls.poll  # @dataclass looks its module up
        spec.loader.exec_module(cls.poll)

    @classmethod
    def tearDownClass(cls):
        sys.modules.pop(cls.MODULE, None)

    def test_a_green_runs_exit_json(self):
        _, error, _ = _run_loader(
            [],
            bronze=[_parsed(A, OLD), _parsed(B, OLD)],
            reprep={A: [_reprepped(A)]},
        )
        self.assertIsInstance(error, _NotebookExit)
        reading = self.poll.parse_load_chunks_output(str(error), None)
        self.assertEqual(
            reading,
            {"standing": 1, "new": 0, "new_hole_check": "ran", "repaired": 1},
        )

    def test_a_skipped_check(self):
        _, error, _ = _run_loader([], bronze=[_parsed(B)], started="")
        reading = self.poll.parse_load_chunks_output(str(error), None)
        self.assertIsNone(reading["new"])
        self.assertEqual(reading["new_hole_check"], "skipped")

    def test_a_red_runs_error(self):
        _, error, _ = _run_loader(
            [],
            bronze=[_parsed(A), _parsed(B, OLD), _parsed(C)],
            reprep={C: [_reprepped(C)]},
        )
        self.assertIsInstance(error, RuntimeError)
        # The Jobs API reports a notebook's exception as "<type>: <message>".
        reading = self.poll.parse_load_chunks_output(
            None, f"{type(error).__name__}: {error}"
        )
        self.assertEqual(
            reading,
            {"standing": 2, "new": 1, "new_hole_check": "ran", "repaired": 1},
        )

    def test_a_red_run_with_a_skipped_check(self):
        _, error, _ = _run_loader(
            [_chunk(A, "cannot embed")], zero_texts={"cannot embed"}, started=""
        )
        self.assertIsInstance(error, RuntimeError)
        reading = self.poll.parse_load_chunks_output(None, str(error))
        self.assertEqual(reading["new_hole_check"], "skipped")
        self.assertIsNone(reading["new"])

    def test_no_source_table_has_no_reading(self):
        _, error, _ = _run_loader([], table=False)
        self.assertIsNone(self.poll.parse_load_chunks_output(str(error), None))


class JobPassesTheRunStartTest(unittest.TestCase):
    """eval_jobs.yml gives load_chunks the run's start as a dynamic reference."""

    def test_load_chunks_base_parameters(self):
        import yaml

        doc = yaml.safe_load(
            (REPO / "bundles" / "jobs" / "resources" / "eval_jobs.yml").read_text()
        )
        job = doc["resources"]["jobs"]["lakercm_documents_refresh"]
        task = next(t for t in job["tasks"] if t["task_key"] == "load_chunks")
        params = task["notebook_task"]["base_parameters"]
        self.assertEqual(params["run_started_ms"], "{{job.start_time.timestamp_ms}}")
        # The check runs after refresh, whatever its result.
        self.assertEqual(task["run_if"], "ALL_DONE")

    def test_the_bronze_drop_check_gets_the_pipelines_volume_and_refresh_result(self):
        import yaml

        jobs = yaml.safe_load(
            (REPO / "bundles" / "jobs" / "resources" / "eval_jobs.yml").read_text()
        )
        pipelines = yaml.safe_load(
            (
                REPO / "bundles" / "pipelines" / "resources" / "documents_pipeline.yml"
            ).read_text()
        )
        job = jobs["resources"]["jobs"]["lakercm_documents_refresh"]
        task = next(t for t in job["tasks"] if t["task_key"] == "load_chunks")
        params = task["notebook_task"]["base_parameters"]
        (pipeline,) = pipelines["resources"]["pipelines"].values()
        # The very volume read_files reads, by the same variable.
        self.assertEqual(
            params["documents_input"],
            pipeline["configuration"]["documents_input_volume_path"],
        )
        self.assertEqual(
            params["documents_input"], "${var.documents_input_volume_path}"
        )
        # A task reference resolves only for a task this one depends on.
        self.assertEqual(params["refresh_result"], "{{tasks.refresh.result_state}}")
        self.assertIn({"task_key": "refresh"}, task["depends_on"])
        refresh = next(t for t in job["tasks"] if t["task_key"] == "refresh")
        self.assertIn("pipeline_task", refresh)


class LakebaseHostTest(_Case):
    """The run's Lakebase token goes only to a Databricks-managed host. The host
    is a job parameter, so a run-now override must not be able to aim the
    connection, and the credential, at a server of its own."""

    def test_a_host_outside_databricks_is_refused_before_any_credential(self):
        for host in (
            "evil.example.com",
            "ep-a-b-c.database.cloud.databricks.com.evil.io",
        ):
            with self.subTest(host=host):
                connects = []
                _conn, error, _out = _run_loader(
                    [_chunk(A)],
                    extra_widgets={"lakebase_pg_host": host},
                    connects=connects,
                )
                self.assertIsInstance(error, ValueError)
                self.assertIn("not a Databricks Lakebase host", str(error))
                self.assertEqual(connects, [])

    def test_a_lakebase_host_is_used_as_given(self):
        host = "ep-example-endpoint-a1b2c3d4.database.us-east-1.cloud.databricks.com"
        connects = []
        _conn, error, _out = _run_loader(
            [_chunk(A)], extra_widgets={"lakebase_pg_host": host}, connects=connects
        )
        self.assertSucceeded(error)
        self.assertEqual([c["host"] for c in connects], [host])

    # psycopg and libpq read a comma in `host` as a list of
    # destinations and try each in turn, so "evil.example.com,<a Lakebase
    # host>" passed a check on the whole string's suffix and still sent the
    # token to evil.example.com first. The host must be ONE DNS name, under a
    # Databricks domain, and nothing else in the task may name another
    # destination, all before any token is minted.

    # Where libpq can find a destination other than the host the loader passes.
    _DESTINATION_ENV = (
        "BUNDLE_VAR_lakebase_pg_host",
        "PGHOST",
        "PGHOSTADDR",
        "PGSERVICE",
    )

    def _load(self, host=None, env=None):
        """One run with lakebase_pg_host=host (None: the harness's synthetic
        Lakebase host) and only `env` of _DESTINATION_ENV set. Returns (error,
        the connect calls, the endpoints a token was minted for)."""
        env = env or {}
        connects, mints = [], []
        widgets = {} if host is None else {"lakebase_pg_host": host}
        with mock.patch.dict(os.environ, env):
            for name in self._DESTINATION_ENV:
                if name not in env:
                    os.environ.pop(name, None)
            _conn, error, _out = _run_loader(
                [_chunk(A)], extra_widgets=widgets, connects=connects, mints=mints
            )
        return error, connects, mints

    def assertRefused(self, run, says):
        error, connects, mints = run
        self.assertIsInstance(error, ValueError, error)
        self.assertIn(says, str(error))
        self.assertIn("refusing", str(error))
        self.assertEqual(mints, [], "a Lakebase token was minted for a refused host")
        self.assertEqual(connects, [])

    def assertConnectsTo(self, run, host):
        error, connects, mints = run
        self.assertSucceeded(error)
        self.assertEqual(mints, ["projects/lakercm/branches/prod/endpoints/primary"])
        self.assertEqual([c["host"] for c in connects], [host])
        self.assertNotIn("hostaddr", connects[0])

    def test_a_host_list_is_refused_before_any_credential(self):
        for host in (
            f"evil.example.com,{LAKEBASE_HOST}",
            f"{LAKEBASE_HOST},evil.example.com",
            f"{LAKEBASE_HOST},{LAKEBASE_HOST}",
            f"{LAKEBASE_HOST},",
            f",{LAKEBASE_HOST}",
            f"{LAKEBASE_HOST},,{LAKEBASE_HOST}",
            f"evil.example.com {LAKEBASE_HOST}",
            f"evil.example.com\t{LAKEBASE_HOST}",
            f"evil.example.com\n{LAKEBASE_HOST}",
        ):
            with self.subTest(host=host):
                self.assertRefused(self._load(host), "more than one destination")

    def test_the_host_from_pghost_is_checked_the_same_way(self):
        # Blank lakebase_pg_host falls back to PGHOST (the loader's own read).
        self.assertRefused(
            self._load("", {"PGHOST": f"evil.example.com,{LAKEBASE_HOST}"}),
            "more than one destination",
        )
        self.assertConnectsTo(self._load("", {"PGHOST": LAKEBASE_HOST}), LAKEBASE_HOST)

    def test_a_blank_host_is_refused_before_any_credential(self):
        # With no host, libpq picks one from its environment or defaults.
        for host in ("", "   "):
            with self.subTest(host=host):
                self.assertRefused(self._load(host), "is blank")

    def test_a_name_that_is_not_one_dns_host_is_refused(self):
        for host in (
            "ep-x..cloud.databricks.com",
            ".cloud.databricks.com",
            "/tmp/ep-x.cloud.databricks.com",
            f"{LAKEBASE_HOST}:5432",
            f"user@{LAKEBASE_HOST}",
            "[2001:db8::1]",
            "-ep-x.cloud.databricks.com",
            "ep-x-.cloud.databricks.com",
            "x" * 64 + ".cloud.databricks.com",
            "ép-x.cloud.databricks.com",
            "ep-K.cloud.databricks.com",  # the Kelvin sign lowers to "k"
            f"{LAKEBASE_HOST}'",
            f"{LAKEBASE_HOST}=",
        ):
            with self.subTest(host=host):
                self.assertRefused(self._load(host), "not one DNS host name")

    def test_only_a_databricks_domain_or_a_name_under_it_is_accepted(self):
        for host in (
            "evil.example.com",
            "evildatabricks.com",
            "databricks.com.evil.io",
            "ep-x.database.eastus2.xazuredatabricks.net",
            "192.0.2.1",
        ):
            with self.subTest(host=host):
                self.assertRefused(self._load(host), "not a Databricks Lakebase host")
        for host in (
            LAKEBASE_HOST,
            LAKEBASE_HOST.upper(),
            LAKEBASE_HOST + ".",
            "ep-synthetic.database.eastus2.azuredatabricks.net",
            "databricks.com",
        ):
            with self.subTest(host=host):
                self.assertConnectsTo(self._load(host), host)

    def test_a_libpq_setting_naming_another_destination_is_refused(self):
        # PGHOSTADDR is where libpq connects when it's set; `host` is then only
        # a name. A PGSERVICE entry can set hostaddr the same way.
        for env in ({"PGHOSTADDR": "192.0.2.1"}, {"PGSERVICE": "synthetic"}):
            with self.subTest(env=env):
                self.assertRefused(self._load(env=env), next(iter(env)))


if __name__ == "__main__":
    unittest.main()
