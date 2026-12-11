"""Unit tests for the RT analytics tier in agent/tools.py.

Run from agent_app/ as the working directory:
  python3 -m unittest tests.test_dbsql_mcp_tool

Covers the read-only guard (_qualify_read_only), the fail-closed pin, the
system.ai.dbsql JSON-RPC client (JSON and SSE bodies, polling, row cap), the two
aggregate tools re-backed onto the gold layer (and their Lakebase fallback), and
query_lakehouse. Heavy deps are stubbed in sys.modules before import, the same
way as tests.test_semantic_search, so this runs offline: the HTTP client and the
workspace client are fakes, and nothing reaches a warehouse.
"""

from __future__ import annotations

import contextlib
import importlib.util
import json
import os
import re
import sys
import types
import unittest
from unittest import mock

_AGENT_APP_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _AGENT_APP_DIR not in sys.path:
    sys.path.insert(0, _AGENT_APP_DIR)

_DB_HOLDER: dict = {"db": None}
_PIN = "00000000abcd1234"


def _install_stubs() -> None:
    lc = types.ModuleType("langchain_core")
    lc_tools = types.ModuleType("langchain_core.tools")
    lc_tools.tool = lambda f: f  # identity → tools become plain callables
    lc.tools = lc_tools
    sys.modules["langchain_core"] = lc
    sys.modules["langchain_core.tools"] = lc_tools

    dbx = types.ModuleType("databricks")
    dbx_sdk = types.ModuleType("databricks.sdk")
    dbx_sdk.WorkspaceClient = object
    dbx.sdk = dbx_sdk
    sys.modules["databricks"] = dbx
    sys.modules["databricks.sdk"] = dbx_sdk

    cfg = types.ModuleType("config")
    cfg.settings = types.SimpleNamespace(
        auto_verdict_threshold=0.92,
        pipeline_id="",
        catalog="cat",
        schema_name="sch",
        dbsql_mcp_warehouse_id=_PIN,
    )
    sys.modules["config"] = cfg

    svc = types.ModuleType("services")
    svc_db = types.ModuleType("services.lakehouse_db")
    svc_db.get_db = lambda: _DB_HOLDER["db"]
    svc.lakehouse_db = svc_db
    sys.modules["services"] = svc
    sys.modules["services.lakehouse_db"] = svc_db


from tests._isolation import IsolatedModules  # noqa: E402

_ISOLATION = IsolatedModules()
tools = None


def setUpModule():
    global tools
    _ISOLATION.start(fresh=("agent.tools",))
    _install_stubs()
    from agent import tools as stubbed_tools

    tools = stubbed_tools


def tearDownModule():
    _ISOLATION.stop()


def _content(state="SUCCEEDED", columns=(), rows=(), statement_id="s-1", error=None):
    """A system.ai.dbsql structuredContent payload, as the live service returns it."""
    status = {"state": state}
    if error:
        status["error"] = {"message": error}
    return {
        "statement_id": statement_id,
        "status": status,
        "manifest": {"schema": {"columns": [{"name": c} for c in columns]}},
        "result": {
            "data_array": [
                {"values": [{} if v is None else {"string_value": v} for v in row]}
                for row in rows
            ]
        },
    }


class _Resp:
    def __init__(self, text):
        self.text = text

    def raise_for_status(self):
        return None


class FakeHttp:
    """Serves queued structuredContent payloads; records every request body."""

    def __init__(self, *contents, sse=False):
        self.contents = list(contents)
        self.sse = sse
        self.bodies = []

    def post(self, url, headers=None, json=None):  # noqa: A002 — httpx's name
        self.bodies.append({"url": url, "headers": headers, "json": json})
        message = {
            "jsonrpc": "2.0",
            "id": json["id"],
            "result": {"isError": False, "structuredContent": self.contents.pop(0)},
        }
        body = __import__("json").dumps(message)
        return _Resp(f"event: message\ndata: {body}\n\n" if self.sse else body)


class _FakeConfig:
    host = "https://ws.example.com/"

    def authenticate(self):
        return {"Authorization": "Bearer t"}


class _TierTest(unittest.TestCase):
    def setUp(self):
        self.http = None
        self._patches = [
            mock.patch.object(
                tools,
                "_get_workspace_client",
                return_value=types.SimpleNamespace(config=_FakeConfig()),
            ),
            mock.patch.object(tools, "_RT_POLL_SECONDS", 0.0),
            # _span imports the real mlflow; imported here under the
            # databricks.sdk stub, it would stay bound to it for later modules.
            mock.patch.object(tools, "_span", lambda name: contextlib.nullcontext()),
            mock.patch.dict(os.environ, {"MLFLOW_TRACING_SQL_WAREHOUSE_ID": "std-wh"}),
        ]
        for p in self._patches:
            p.start()
        tools.settings.dbsql_mcp_warehouse_id = _PIN
        _DB_HOLDER["db"] = None

    def tearDown(self):
        for p in self._patches:
            p.stop()
        tools._dbsql_http = None

    def serve(self, *contents, sse=False):
        self.http = FakeHttp(*contents, sse=sse)
        tools._dbsql_http = self.http
        return self.http


class ReadOnlyGuardTests(unittest.TestCase):
    def q(self, sql):
        return tools._qualify_read_only(sql)

    def test_bare_objects_are_qualified(self):
        out = self.q(
            "SELECT verdict, MEASURE(review_count) FROM review_metrics GROUP BY verdict"
        )
        self.assertIn("FROM `cat`.`sch`.`review_metrics`", out)

    def test_ctes_joins_and_function_from_pass(self):
        out = self.q(
            "WITH m AS (SELECT document_type, EXTRACT(YEAR FROM reviewed_at) AS y "
            "FROM fact_review) SELECT * FROM m JOIN dim_document d "
            "ON m.document_type = d.document_type"
        )
        self.assertIn("FROM `cat`.`sch`.`fact_review`", out)
        self.assertIn("JOIN `cat`.`sch`.`dim_document`", out)
        self.assertIn("FROM m ", out)  # the CTE stays a CTE

    def test_qualified_names_in_this_schema_pass(self):
        for ref in (
            "cat.sch.fact_review",
            "sch.fact_review",
            "`cat`.`sch`.`fact_review`",
        ):
            with self.subTest(ref=ref):
                self.assertIn(
                    "`cat`.`sch`.`fact_review`", self.q(f"SELECT 1 FROM {ref}")
                )

    def test_literals_neither_hide_nor_trip_a_check(self):
        out = self.q(
            "SELECT * FROM fact_review WHERE reasoning = 'drop table x; -- FROM secret'"
        )
        self.assertIn("'drop table x; -- FROM secret'", out)

    def test_writes_and_other_statements_are_refused(self):
        for sql in (
            "INSERT INTO fact_review SELECT * FROM fact_review",
            "CREATE TABLE t AS SELECT * FROM fact_review",
            "WITH x AS (SELECT 1) INSERT INTO t SELECT * FROM x",
            "SELECT 1 FROM fact_review; DROP TABLE fact_review",
            "DESCRIBE TABLE fact_review",
            "UPDATE fact_review SET verdict = 'correct'",
            "SELECT 1 FROM fact_review -- hide",
            "SELECT /* x */ 1 FROM fact_review",
        ):
            with self.subTest(sql=sql):
                with self.assertRaises(tools.ReadOnlyViolation):
                    self.q(sql)

    def test_objects_outside_the_allowlist_are_refused(self):
        for ref in (
            "gold_claim_codes",
            "bronze_doc_parsed",
            "agent_traces_otel_spans",
            "other.sch.fact_review",
            "cat.other.fact_review",
            "system.query.history",
        ):
            with self.subTest(ref=ref):
                with self.assertRaises(tools.ReadOnlyViolation):
                    self.q(f"SELECT * FROM {ref}")

    def test_comma_joins_are_refused(self):
        for sql in (
            "SELECT * FROM fact_review, other.sch.secret",
            "SELECT * FROM fact_review r, dim_document d",
        ):
            with self.subTest(sql=sql):
                with self.assertRaises(tools.ReadOnlyViolation):
                    self.q(sql)

    def test_side_effecting_functions_are_refused(self):
        for fn in ("http_request(", "secret(", "ai_query(", "read_files("):
            with self.subTest(fn=fn):
                with self.assertRaises(tools.ReadOnlyViolation):
                    self.q(f"SELECT {fn}'x') FROM fact_review")

    def test_a_quote_inside_a_backtick_identifier_opens_no_literal(self):
        # A backtick identifier is code. Read as the start of a string, its
        # quote would hide everything up to the next quote from every check.
        for sql in (
            "SELECT `'` AS c, 1 AS n FROM review_metrics UNION ALL SELECT 'a', 2 "
            "FROM sch.gold_claim_codes WHERE `y` = 'z'",
            "SELECT `'` AS c, * FROM read_files('/Volumes/cat/sch/v') WHERE `y` = 'z'",
            "SELECT `'` AS c, http_request('x') WHERE `y` = 'z'",
            "SELECT `'` AS c FROM main.other.gold_claim_codes WHERE `y` = 'z'",
            "SELECT `a''b` FROM fact_review; DROP TABLE fact_review",
        ):
            with self.subTest(sql=sql):
                with self.assertRaises(tools.ReadOnlyViolation):
                    self.q(sql)

    def test_a_raw_string_ends_at_its_own_quote(self):
        # r'\' is a whole literal: a raw string has no escapes. Reading its
        # backslash as one would let the literal run on over the FROM below.
        for sql in (
            r"SELECT r'\' AS x, 1 FROM gold_claim_codes WHERE a = 'b'",
            r'SELECT R"\" AS x, 1 FROM gold_claim_codes WHERE a = "b"',
            r"SELECT r'\', http_request('x') FROM fact_review WHERE a = 'b'",
        ):
            with self.subTest(sql=sql):
                with self.assertRaises(tools.ReadOnlyViolation):
                    self.q(sql)

    def test_backtick_identifiers_still_read_and_qualify(self):
        out = self.q("SELECT `verdict`, `doc id` FROM `fact_review` WHERE x = 'a'")
        self.assertIn("FROM `cat`.`sch`.`fact_review`", out)
        self.assertIn("`doc id`", out)
        out = self.q(r"SELECT r'\d+' AS pattern FROM fact_review")
        self.assertIn(r"r'\d+'", out)
        self.assertIn("FROM `cat`.`sch`.`fact_review`", out)


class QueueBreakdownTests(unittest.TestCase):
    """The whole-queue pending breakdown is a governed TVF the agent calls
    as `FROM pending_queue_breakdown()` (the real parser, not just the
    docstring)."""

    def q(self, sql):
        return tools._qualify_read_only(sql)

    def test_the_bare_call_is_qualified_and_keeps_its_parentheses(self):
        out = self.q("SELECT * FROM pending_queue_breakdown()")
        self.assertEqual(out, "SELECT * FROM `cat`.`sch`.`pending_queue_breakdown`()")

    def test_qualified_and_joined_calls_pass(self):
        for sql in (
            "SELECT * FROM sch.pending_queue_breakdown()",
            "SELECT * FROM cat.sch.pending_queue_breakdown()",
            "SELECT * FROM `cat`.`sch`.`pending_queue_breakdown`()",
            "SELECT q.pending_documents, m.pending_backlog_count FROM "
            "pending_queue_breakdown() q JOIN (SELECT MEASURE(pending_backlog_count) "
            "AS pending_backlog_count FROM document_ops_metrics) m ON TRUE",
        ):
            with self.subTest(sql=sql):
                self.assertIn("`cat`.`sch`.`pending_queue_breakdown`()", self.q(sql))

    def test_an_unlisted_function_is_still_refused(self):
        for sql in (
            "SELECT * FROM other_fn()",
            "SELECT * FROM pending_review_backlog()",
            "SELECT * FROM cat.other.pending_queue_breakdown()",
        ):
            with self.subTest(sql=sql):
                with self.assertRaises(tools.ReadOnlyViolation):
                    self.q(sql)

    def test_the_allowlisted_name_is_the_function_the_deploy_creates(self):
        # Read from scripts/create_semantic_layer.py's AST (as tests/_ddl_names.py
        # reads repo files), so a rename on either side fails here.
        import ast
        from pathlib import Path

        path = Path(_AGENT_APP_DIR).parent / "scripts" / "create_semantic_layer.py"
        tree = ast.parse(path.read_text(encoding="utf-8"))
        [node] = [
            n
            for n in tree.body
            if isinstance(n, ast.AnnAssign)
            and getattr(n.target, "id", "") == "GENIE_FUNCTIONS"
        ]
        created = {elt.elts[0].value for elt in node.value.elts}
        self.assertIn("pending_queue_breakdown", created)
        self.assertIn("pending_queue_breakdown", tools._RT_OBJECTS)
        # It is the only function on the list: every other entry is a table or view.
        self.assertEqual(tools._RT_OBJECTS & created, {"pending_queue_breakdown"})

    def test_the_docstring_routes_the_queue_question_to_the_function(self):
        doc = " ".join(tools.query_lakehouse.__doc__.split())
        self.assertIn("pending_queue_breakdown()", doc)
        self.assertIn("get_documents_by_status", doc)
        self.assertIn("no document join key", doc)
        self.assertIn("in words", doc)

    def test_the_docstring_teaches_no_name_join(self):
        # The fixture records the bad join this guards against:
        # gold_claim_codes_secure matched to the document tables by name.
        doc = " ".join(tools.query_lakehouse.__doc__.split())
        self.assertNotRegex(doc, r"(?i)\bJOIN\s+gold_claim_codes_secure\b")
        self.assertNotRegex(doc, r"(?i)gold_claim_codes_secure\s+\w+\s+ON\b")
        self.assertNotRegex(doc, r"(?i)document_name\s*=\s*\w+\.document_name")


class PinTests(_TierTest):
    def test_no_pin_fails_closed(self):
        tools.settings.dbsql_mcp_warehouse_id = ""
        with self.assertRaises(tools.RtWarehouseUnavailable):
            tools._rt_sql("SELECT 1 FROM fact_review")

    def test_pin_to_the_standard_warehouse_fails_closed(self):
        tools.settings.dbsql_mcp_warehouse_id = "std-wh"
        with self.assertRaises(tools.RtWarehouseUnavailable):
            tools._rt_sql("SELECT 1 FROM fact_review")

    def test_a_refused_statement_never_reaches_the_service(self):
        http = self.serve()
        with self.assertRaises(tools.ReadOnlyViolation):
            tools._rt_sql("DROP TABLE fact_review")
        self.assertEqual(http.bodies, [])


class TransportTests(_TierTest):
    def test_every_call_is_pinned_and_qualified(self):
        http = self.serve(_content(columns=["n"], rows=[["3"]]))
        rows, truncated = tools._rt_sql("SELECT COUNT(*) AS n FROM fact_review")
        self.assertEqual(rows, [{"n": "3"}])
        self.assertFalse(truncated)
        sent = http.bodies[0]
        self.assertEqual(
            sent["url"],
            "https://ws.example.com/ai-gateway/mcp-services/system.ai.dbsql",
        )
        self.assertEqual(sent["headers"]["Authorization"], "Bearer t")
        params = sent["json"]["params"]
        self.assertEqual(params["name"], "execute_sql")
        self.assertEqual(params["_meta"], {"warehouse_id": _PIN})
        self.assertIn("`cat`.`sch`.`fact_review`", params["arguments"]["query"])

    def test_sse_bodies_are_parsed(self):
        self.serve(_content(columns=["n"], rows=[["7"]]), sse=True)
        rows, _ = tools._rt_sql("SELECT COUNT(*) AS n FROM fact_review")
        self.assertEqual(rows, [{"n": "7"}])

    def test_a_running_statement_is_polled(self):
        http = self.serve(
            _content(state="RUNNING", statement_id="s-9"),
            _content(columns=["n"], rows=[["1"]], statement_id="s-9"),
        )
        rows, _ = tools._rt_sql("SELECT 1 AS n FROM fact_review")
        self.assertEqual(rows, [{"n": "1"}])
        poll = http.bodies[1]["json"]["params"]
        self.assertEqual(poll["name"], "poll_sql_result")
        self.assertEqual(poll["arguments"], {"statement_id": "s-9"})
        self.assertEqual(poll["_meta"], {"warehouse_id": _PIN})

    def test_a_failed_statement_raises(self):
        self.serve(_content(state="FAILED", error="[UNSUPPORTED_FEATURE] nope"))
        with self.assertRaises(RuntimeError):
            tools._rt_sql("SELECT 1 FROM fact_review")

    def test_rows_are_capped(self):
        self.serve(_content(columns=["i"], rows=[[str(i)] for i in range(250)]))
        rows, truncated = tools._rt_sql("SELECT i FROM fact_review")
        self.assertEqual(len(rows), tools._RT_MAX_ROWS)
        self.assertTrue(truncated)


def _live(name):
    """A live structuredContent shape (fixtures/n29_rt_result_shapes.json)."""
    path = os.path.join(
        os.path.dirname(os.path.abspath(__file__)),
        "fixtures",
        "n29_rt_result_shapes.json",
    )
    with open(path, encoding="utf-8") as f:
        return json.load(f)[name]


# The fixed text the model gets for an unreadable result (tools._RT_UNREADABLE).
_UNREADABLE = "the analytics result had no rows this tool can read"


class ResultRowsGuardTests(_TierTest):
    """A missing rows field can't read as an empty answer."""

    def _unreadable(self, content):
        """Each caller's view of one unreadable result, and the warning it logs."""
        statement = "SELECT COUNT(*) AS n FROM fact_review"
        self.serve(content)
        with self.assertLogs(tools.logger, "WARNING") as logs:
            # RuntimeError, so dev's code fails here on behavior (0 rows, no
            # raise) rather than on the new class's name.
            with self.assertRaises(RuntimeError) as raised:
                tools._rt_sql(statement)
        self.assertIsInstance(raised.exception, tools.RtResultUnreadable)
        self.serve(content)
        return str(raised.exception), tools.query_lakehouse(statement), logs.output

    def test_the_fixed_text_is_the_tiers(self):
        self.assertEqual(tools._RT_UNREADABLE, _UNREADABLE)

    def test_live_rows_read_as_strings(self):
        self.serve(_live("rows"))
        rows, truncated = tools._rt_sql("SELECT COUNT(*) AS n FROM dim_document")
        self.assertEqual(
            rows,
            [
                {
                    "n": "3972",
                    "nothing": None,
                    "dec": "1.50",
                    "ratio": "0.25",
                    "flag": "true",
                    "d": "2026-12-09",
                    "ts": "2026-12-09T01:02:03.000Z",
                    "s": "x",
                }
            ],
        )
        self.assertFalse(truncated)

    def test_live_zero_rows_are_empty(self):
        content = _live("zero_rows")
        self.assertEqual(content["result"], {})  # no data field at all, live
        self.serve(content)
        rows, truncated = tools._rt_sql("SELECT 1 AS n FROM dim_document WHERE FALSE")
        self.assertEqual((rows, truncated), ([], False))
        self.serve(_live("zero_rows"))
        out = json.loads(
            tools.query_lakehouse("SELECT 1 AS n FROM dim_document WHERE FALSE")
        )
        self.assertEqual(out["rows"], [])

    def test_no_data_and_no_count_is_an_error(self):
        content = _live("zero_rows")
        del content["manifest"]["total_row_count"]
        error, answer, _ = self._unreadable(content)
        self.assertEqual(error, _UNREADABLE)
        self.assertEqual(answer, f"Query failed: {_UNREADABLE}")

    def test_no_data_with_a_count_above_zero_is_an_error(self):
        for count in (1, 3972):
            with self.subTest(count=count):
                content = _live("zero_rows")
                content["manifest"]["total_row_count"] = count
                error, answer, _ = self._unreadable(content)
                self.assertEqual(error, _UNREADABLE)
                self.assertEqual(answer, f"Query failed: {_UNREADABLE}")

    def test_typed_rows_alone_are_an_error_not_converted(self):
        content = _live("rows")
        content["result"]["data_typed_array"] = content["result"].pop("data_array")
        error, answer, _ = self._unreadable(content)
        self.assertEqual(error, _UNREADABLE)
        self.assertEqual(answer, f"Query failed: {_UNREADABLE}")
        # Even a zero count doesn't make typed-only rows an empty answer.
        content["manifest"]["total_row_count"] = 0
        error, _, _ = self._unreadable(content)
        self.assertEqual(error, _UNREADABLE)

    def test_the_text_and_log_carry_no_response_values(self):
        content = _live("rows")
        content["result"]["data_typed_array"] = content["result"].pop("data_array")
        error, answer, logs = self._unreadable(content)
        [line] = logs
        self.assertIn("state=SUCCEEDED", line)
        self.assertIn("data_typed_array", line)  # a key, named
        for value in ("3972", "1.50", "2026-12-09", content["statement_id"]):
            with self.subTest(value=value):
                self.assertNotIn(value, error)
                self.assertNotIn(value, answer)
                self.assertNotIn(value, line)

    def test_a_fixed_tool_falls_back_to_lakebase(self):
        class FakeDB:
            def execute_query(self, query, params=None):
                return [
                    {
                        "total": 5,
                        "avg_seconds": 1.0,
                        "min_seconds": 1.0,
                        "max_seconds": 1.0,
                        "median_seconds": 1.0,
                    }
                ]

        _DB_HOLDER["db"] = FakeDB()
        content = _live("zero_rows")
        content["manifest"]["total_row_count"] = 1
        self.serve(content)
        out = json.loads(tools.get_pipeline_latency_stats(24))
        self.assertEqual(out["count"], 5)
        self.assertEqual(out["source"], "Lakebase (live)")

    def test_the_callers_stay_on_execute_sql(self):
        http = self.serve(_live("zero_rows"))
        tools._rt_sql("SELECT 1 AS n FROM dim_document WHERE FALSE")
        self.assertEqual(http.bodies[0]["json"]["params"]["name"], "execute_sql")


class ReviewStatisticsTests(_TierTest):
    def test_reads_the_metric_view_in_the_lakebase_shape(self):
        http = self.serve(
            _content(
                columns=["verdict", "is_automated", "cnt", "docs", "as_of"],
                rows=[
                    ["correct", "false", "8", "7", "2026-09-25T00:00:00Z"],
                    ["incorrect", "false", "2", "2", "2026-09-25T00:00:00Z"],
                    ["correct", "true", "936", "936", "2026-09-25T00:00:00Z"],
                ],
            )
        )
        out = json.loads(tools.get_review_statistics())
        self.assertEqual(out["total_reviews"], 10)
        self.assertEqual(out["total_documents_reviewed"], 9)
        self.assertEqual(out["correct_count"], 8)
        self.assertEqual(out["incorrect_count"], 2)
        self.assertEqual(out["accuracy_pct"], 80.0)
        self.assertEqual(out["auto_verified_count"], 936)
        self.assertEqual(out["as_of"], "2026-09-25T00:00:00Z")
        self.assertIn("review_metrics", out["source"])
        self.assertIn(
            "MEASURE(review_count)",
            http.bodies[0]["json"]["params"]["arguments"]["query"],
        )

    def test_no_reviews_still_reports_as_of(self):
        self.serve(
            _content(
                columns=["verdict", "is_automated", "cnt", "docs", "as_of"],
                rows=[[None, None, None, None, "2026-08-26T18:35:18Z"]],
            )
        )
        out = json.loads(tools.get_review_statistics())
        self.assertEqual(out["total_reviews"], 0)
        self.assertEqual(out["accuracy_pct"], 0.0)
        self.assertEqual(out["as_of"], "2026-08-26T18:35:18Z")

    def test_a_reviewer_filter_is_a_safe_literal(self):
        http = self.serve(
            _content(columns=["verdict", "is_automated", "cnt", "docs", "as_of"])
        )
        tools.get_review_statistics("o'brien@example.com")
        query = http.bodies[0]["json"]["params"]["arguments"]["query"]
        # Not 'o''brien@example.com': the engine reads that as obrien@example.com.
        self.assertIn("reviewer_email = 'o\\'brien@example.com'", query)

    def test_falls_back_to_lakebase_without_a_pin(self):
        tools.settings.dbsql_mcp_warehouse_id = ""

        class FakeDB:
            def execute_query(self, query, params=None):
                return [{"verdict": "correct", "cnt": 3, "docs": 3}]

            def gold_sync_available(self):
                return False

        _DB_HOLDER["db"] = FakeDB()
        out = json.loads(tools.get_review_statistics())
        self.assertEqual(out["total_reviews"], 3)
        self.assertEqual(out["source"], "Lakebase (live)")


# Values _sql_string must carry through unchanged.
_LITERAL_VALUES = [
    "o'brien@example.com",
    "ends in \\",  # a trailing backslash
    "a\\'b",  # a quote right after a backslash
    "a\\b",
    "'",
    "''",
    "it's \\n, not a newline",
    "x' OR 1=1 -- ; DROP TABLE fact_review",
    "plain",
    "",
]


class SqlStringTests(unittest.TestCase):
    """_sql_string writes a literal the engine reads back as the value.

    The old `''` escape filtered get_review_statistics on obrien@example.com
    when asked for o'brien@example.com: Databricks SQL reads 'o''brien' as two
    adjacent literals, concatenated.
    """

    def test_quotes_and_backslashes_are_backslash_escaped(self):
        for value, literal in (
            ("o'brien@example.com", "'o\\'brien@example.com'"),
            ("ends in \\", "'ends in \\\\'"),
            ("a\\'b", "'a\\\\\\'b'"),
        ):
            with self.subTest(value=value):
                self.assertEqual(tools._sql_string(value), literal)

    def test_the_read_only_guard_sees_one_literal(self):
        # _qualify_read_only masks literals before its checks, so its idea of
        # where a literal ends has to match the engine's.
        for value in _LITERAL_VALUES:
            with self.subTest(value=value):
                literal = tools._sql_string(value)
                self.assertIsNotNone(tools._SQL_LITERAL.fullmatch(literal))
                out = tools._qualify_read_only(
                    f"SELECT 1 FROM fact_review WHERE reasoning = {literal}"
                )
                self.assertTrue(out.endswith(f"= {literal}"), out)


@unittest.skipUnless(
    importlib.util.find_spec("sqlglot") and importlib.util.find_spec("duckdb"),
    "sqlglot / duckdb not installed",
)
class SqlStringReadsBackTests(_TierTest):
    """The literals read back as written, on the engine's own rules.

    No Spark parser is in the test deps, so the SQL is parsed with sqlglot's
    databricks dialect and run on DuckDB, as in
    scripts/tests/test_seed_reference_data.py (TestSeedLiteralsReadBack). The
    first test pins that parse to what the dev app warehouse returned for these
    literals on 2026-11-24 (the same table as that test's LIVE_WAREHOUSE).
    """

    LIVE_WAREHOUSE = [
        ("'member\\'s'", "member's"),
        ("'member''s'", "members"),  # the old escape: two literals, concatenated
        ("'a\\b'", "a\x08"),  # a single backslash is an escape: \b is a backspace
        ("'a\\\\b'", "a\\b"),
        ("'x\\\\' || 'y\\''", "x\\y'"),
    ]

    @staticmethod
    def _select(literal: str):
        import duckdb
        import sqlglot

        duck = sqlglot.transpile(f"SELECT {literal}", read="databricks", write="duckdb")
        return duckdb.connect().execute(duck[0]).fetchall()[0][0]

    def test_the_dialect_matches_the_live_warehouse(self):
        for literal, live_value in self.LIVE_WAREHOUSE:
            with self.subTest(literal=literal):
                self.assertEqual(self._select(literal), live_value)

    def test_every_value_reads_back(self):
        for value in _LITERAL_VALUES:
            with self.subTest(value=value):
                self.assertEqual(self._select(tools._sql_string(value)), value)

    def test_the_reviewer_filter_reads_back_as_asked(self):
        http = self.serve(
            _content(columns=["verdict", "is_automated", "cnt", "docs", "as_of"])
        )
        tools.get_review_statistics("o'brien@example.com")
        query = http.bodies[0]["json"]["params"]["arguments"]["query"]
        sent = re.search(r"reviewer_email = ('(?:[^'\\]|\\.)*')", query).group(1)
        self.assertEqual(self._select(sent), "o'brien@example.com")


class PipelineLatencyTests(_TierTest):
    def test_reads_fact_document_processing_in_the_lakebase_shape(self):
        http = self.serve(
            _content(
                columns=[
                    "total",
                    "avg_seconds",
                    "min_seconds",
                    "max_seconds",
                    "median_seconds",
                    "as_of",
                ],
                rows=[
                    [
                        "1000",
                        "1329.2",
                        "46.8",
                        "1877.6",
                        "1346.8",
                        "2026-08-26T18:35:18Z",
                    ]
                ],
            )
        )
        out = json.loads(tools.get_pipeline_latency_stats(48))
        self.assertEqual(out["hours"], 48)
        self.assertEqual(out["count"], 1000)
        self.assertEqual(out["median_seconds"], 1346.8)
        self.assertIn(
            "INTERVAL 48 HOURS", http.bodies[0]["json"]["params"]["arguments"]["query"]
        )

    def test_an_empty_window_says_so(self):
        self.serve(
            _content(
                columns=[
                    "total",
                    "avg_seconds",
                    "min_seconds",
                    "max_seconds",
                    "median_seconds",
                    "as_of",
                ],
                rows=[["0", None, None, None, None, "2026-08-26T18:35:18Z"]],
            )
        )
        out = json.loads(tools.get_pipeline_latency_stats(24))
        self.assertEqual(out["count"], 0)
        self.assertEqual(out["message"], "No eligible documents in window.")
        self.assertEqual(out["as_of"], "2026-08-26T18:35:18Z")


class QueryLakehouseTests(_TierTest):
    def test_returns_columns_and_rows(self):
        self.serve(_content(columns=["document_type", "n"], rows=[["invoice", "4"]]))
        out = json.loads(
            tools.query_lakehouse(
                "SELECT document_type, MEASURE(review_count) AS n FROM review_metrics "
                "GROUP BY document_type"
            )
        )
        self.assertEqual(out["columns"], ["document_type", "n"])
        self.assertEqual(out["rows"], [["invoice", "4"]])

    def test_a_write_is_refused_in_plain_language(self):
        http = self.serve()
        out = tools.query_lakehouse("CREATE TABLE t AS SELECT * FROM fact_review")
        self.assertTrue(out.startswith("Query refused:"))
        self.assertEqual(http.bodies, [])

    def test_unavailable_points_at_the_other_tools(self):
        tools.settings.dbsql_mcp_warehouse_id = ""
        out = tools.query_lakehouse("SELECT 1 FROM fact_review")
        self.assertIn("not available", out)


class AntiWideningTests(unittest.TestCase):
    """Verify isolation between query_lakehouse and KG tools."""

    def test_triplestore_not_in_default_analytics_allowlist(self):
        """query_lakehouse cannot access the triplestore."""
        with self.assertRaises(tools.ReadOnlyViolation) as cm:
            tools._qualify_read_only("SELECT * FROM triplestore_lakercm_v1")
        self.assertIn("not readable", str(cm.exception))

    def test_kg_objects_not_in_analytics_allowlist(self):
        """KG-scoped allowlist does not permit analytics gold objects."""
        with self.assertRaises(tools.ReadOnlyViolation) as cm:
            tools._qualify_read_only(
                "SELECT * FROM review_metrics",
                schema="ontobricks_registry_dev",
                objects=frozenset({"triplestore_lakercm_v1"}),
            )
        self.assertIn("not readable", str(cm.exception))

    def test_kg_scope_does_admit_the_triplestore(self):
        # The negative cases above pass trivially if the kwargs are ignored, so
        # pin the positive direction too: the same call that refuses gold must
        # qualify the triplestore into the KG schema.
        out = tools._qualify_read_only(
            "SELECT * FROM triplestore_lakercm_v1",
            schema="ontobricks_registry_dev",
            objects=frozenset({"triplestore_lakercm_v1"}),
        )
        self.assertIn("`ontobricks_registry_dev`.`triplestore_lakercm_v1`", out)

    def test_multi_hop_ctes_are_not_mistaken_for_tables(self):
        # Regression: the duplicated guard lost the CTE check, and a generated
        # multi-hop query was rejected with "hop_1 is not readable". Comma
        # separators are what make hop_1+ visible to _CTE_NAME at all.
        sql = (
            "WITH hop_0 AS (SELECT object AS endpoint FROM triplestore_lakercm_v1),"
            " hop_1 AS (SELECT t.object AS endpoint FROM hop_0 p JOIN"
            " triplestore_lakercm_v1 t ON p.endpoint = t.subject)"
            " SELECT endpoint FROM hop_1"
        )
        out = tools._qualify_read_only(
            sql,
            schema="ontobricks_registry_dev",
            objects=frozenset({"triplestore_lakercm_v1"}),
        )
        self.assertIn("`ontobricks_registry_dev`.`triplestore_lakercm_v1`", out)


class RegistrationTests(unittest.TestCase):
    def test_query_lakehouse_is_registered_and_guarded(self):
        mem = types.ModuleType("agent.memory_tools")
        mem.get_memory_tools = lambda: []
        sys.modules["agent.memory_tools"] = mem
        registered = {getattr(t, "__name__", ""): t for t in tools.get_all_tools()}
        self.assertIn("query_lakehouse", registered)
        self.assertTrue(
            getattr(registered["query_lakehouse"], "injection_guarded", False)
        )


if __name__ == "__main__":
    unittest.main()
