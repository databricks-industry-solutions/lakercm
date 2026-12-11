"""Invariant tests for the DBSQL alert suite (bundles/observability/resources/obs_alerts.yml).

The alert file's header documents design rules every alert must follow. Nothing
enforced them, and each rule exists because breaking it caused a real problem
(the email flood, alerts tripping on eval traffic, var-to-double coercion). This
pins them for EVERY alert, not just the new ones:

  * production-turn scoping on agent-trace queries
  * `notify_on_ok: false`, `retrigger_seconds` unset
  * literal numeric thresholds (never a ${var} in double_value)
  * fully-qualified tables, `${var.name_suffix}` on every display name
  * the evaluation source column actually exists in the query
  * custom_template_format is the server's value, or unset where it has none
    so a deploy plans no update for it
  * the two 15m SLO alerts' SQL is pinned: they are aligned with the built-in
    charts by a YAML comment only, outside query_text

Plus two CROSS-FILE checks that catch an alert which can never fire:

  * an annotations alert on scorer `X` requires `X` to be registered in the
    production monitor (eval/scorer_set.production_schedule)
  * a trace-metadata alert on key `K` requires some agent code to write `K`
  * the 5 assessment alerts window on the verdict's own time, at least twice
    their schedule interval, and their real SQL runs in DuckDB

and a duplicate-key check, because PyYAML silently keeps the LAST of two
duplicate keys — a copy-pasted alert reusing a key would quietly delete another.

No mlflow needed: scorer names are resolved from source with `ast`.
Run from the repo root:
    python3 -m unittest scripts.tests.test_obs_alerts
"""

from __future__ import annotations

import ast
import re
import unittest
from pathlib import Path

try:
    import yaml
except ImportError as e:  # pragma: no cover - environment-dependent
    # Skip the module cleanly rather than erroring at import in a bare
    # interpreter. Install PyYAML (it ships with most deploy toolchains).
    raise unittest.SkipTest(f"PyYAML not installed: {e}") from e

REPO = Path(__file__).resolve().parents[2]
ALERTS_PATH = REPO / "bundles" / "observability" / "resources" / "obs_alerts.yml"
SCORER_SET_PATH = REPO / "agent_app" / "eval" / "scorer_set.py"
AGENT_APP = REPO / "agent_app"

QUALIFIER = "${var.catalog}.${var.lakercm_schema}."
PROD_SCOPE = "name IN ('agent_turn', 'agent_turn_agui')"

# The alerts on a scheduled scorer's verdict, and the scorer each one reads.
ASSESSMENT_ALERTS = {
    "lakercm_alert_groundedness_fail": "retrieval_groundedness",
    "lakercm_alert_guideline_leak": "no_raw_text_leak",
    "lakercm_alert_safety_fail": "safety",
    "lakercm_alert_scaffolding_leak": "no_scaffolding_leak",
    "lakercm_alert_policy_citation_fail": "policy_citations_grounded",
}
VERDICT_TIME = "COALESCE(a.last_update_time, a.create_time)"
_WINDOW = re.compile(
    re.escape(VERDICT_TIME)
    + r" >= current_timestamp\(\) - INTERVAL (\d+) (MINUTES?|HOURS?)\b"
)
_TRACE_TIME_WINDOW = re.compile(r"\btime >= current_timestamp\(\)")


def _window_minutes(query: str) -> int:
    (found,) = _WINDOW.findall(query)
    n, unit = int(found[0]), found[1]
    return n * (60 if unit.startswith("HOUR") else 1)


def _schedule_minutes(cron: str) -> int:
    """The interval of a Quartz cron (sec min hour ...) the alerts use."""
    _, minute, hour, *_ = cron.split()
    if minute.startswith("*/") and hour == "*":
        return int(minute[2:])
    if minute.isdigit() and hour == "*":
        return 60
    raise AssertionError(f"unexpected schedule {cron!r}")


# Default `name` of the MLflow builtin judges constructed without a name=.
_BUILTIN_NAMES = {
    "Correctness": "correctness",
    "Safety": "safety",
    "RelevanceToQuery": "relevance_to_query",
    "RetrievalGroundedness": "retrieval_groundedness",
    "ToolCallCorrectness": "tool_call_correctness",
}


class _UniqueKeyLoader(yaml.SafeLoader):
    """SafeLoader that raises on duplicate mapping keys instead of overwriting."""


def _construct_mapping(loader, node, deep=False):
    seen = set()
    for key_node, _ in node.value:
        key = loader.construct_object(key_node, deep=deep)
        if key in seen:
            raise yaml.constructor.ConstructorError(
                None, None, f"duplicate key {key!r}", key_node.start_mark
            )
        seen.add(key)
    return loader.construct_mapping(node, deep)


_UniqueKeyLoader.add_constructor(
    yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG, _construct_mapping
)


def _load_alerts() -> dict:
    with open(ALERTS_PATH, encoding="utf-8") as fh:
        doc = yaml.load(fh, Loader=_UniqueKeyLoader)  # noqa: S506 — SafeLoader subclass
    return doc["resources"]["alerts"]


def _production_scorer_names() -> set[str]:
    """Resolve the names returned by scorer_set.production_schedule() via ast."""
    return set(_production_schedule())


def _production_schedule() -> dict[str, float]:
    """scorer_set.production_schedule() as {name: sample rate}, via ast."""
    with open(SCORER_SET_PATH, encoding="utf-8") as fh:
        tree = ast.parse(fh.read())

    # Module-level names -> scorer name, from Guidelines(name=...) assignments and
    # @scorer / @scorer(name=...) decorated functions.
    var_names: dict[str, str] = {}
    for node in tree.body:
        if isinstance(node, ast.Assign) and isinstance(node.value, ast.Call):
            for kw in node.value.keywords:
                if kw.arg == "name" and isinstance(kw.value, ast.Constant):
                    for t in node.targets:
                        if isinstance(t, ast.Name):
                            var_names[t.id] = kw.value.value
        if isinstance(node, ast.FunctionDef):
            for dec in node.decorator_list:
                if isinstance(dec, ast.Name) and dec.id == "scorer":
                    var_names[node.name] = node.name
                elif (
                    isinstance(dec, ast.Call)
                    and getattr(dec.func, "id", "") == "scorer"
                ):
                    explicit = [
                        kw.value.value
                        for kw in dec.keywords
                        if kw.arg == "name" and isinstance(kw.value, ast.Constant)
                    ]
                    var_names[node.name] = explicit[0] if explicit else node.name

    fn = next(
        n
        for n in tree.body
        if isinstance(n, ast.FunctionDef) and n.name == "production_schedule"
    )
    ret = next(n for n in ast.walk(fn) if isinstance(n, ast.Return))
    schedule: dict[str, float] = {}
    for elt in ret.value.elts:  # (scorer, sample_rate) tuples
        scorer_expr, rate = elt.elts[0], ast.literal_eval(elt.elts[1])
        if isinstance(scorer_expr, ast.Call):
            cls = getattr(scorer_expr.func, "id", "")
            schedule[_BUILTIN_NAMES.get(cls, cls)] = rate
        elif isinstance(scorer_expr, ast.Name):
            schedule[var_names.get(scorer_expr.id, scorer_expr.id)] = rate
    return schedule


def _agent_source() -> str:
    parts = []
    for path in sorted(AGENT_APP.rglob("*.py")):
        if "tests" in path.parts:
            continue  # a key written only by a test does not make an alert fire
        with open(path, encoding="utf-8") as fh:
            parts.append(fh.read())
    return "\n".join(parts)


class TestAlertFileStructure(unittest.TestCase):
    def test_parses_with_no_duplicate_keys(self):
        # _load_alerts raises on any duplicate key.
        alerts = _load_alerts()
        self.assertGreater(len(alerts), 0)

    def test_alert_keys_prefixed(self):
        for key in _load_alerts():
            self.assertTrue(key.startswith("lakercm_alert_"), key)


class TestPerAlertDesignRules(unittest.TestCase):
    """The rules documented in the alert file's own header, for EVERY alert."""

    @classmethod
    def setUpClass(cls):
        cls.alerts = _load_alerts()

    def test_notify_on_ok_is_false(self):
        for key, a in self.alerts.items():
            self.assertIs(a["evaluation"]["notification"]["notify_on_ok"], False, key)

    def test_retrigger_seconds_unset(self):
        # Setting it re-emails on every evaluation while breaching (the flood).
        for key, a in self.alerts.items():
            self.assertNotIn("retrigger_seconds", a["evaluation"]["notification"], key)
            self.assertNotIn("retrigger_seconds", a["evaluation"], key)

    def test_threshold_is_a_numeric_literal(self):
        # Never a ${var} coerced into the protobuf double_value field.
        for key, a in self.alerts.items():
            value = a["evaluation"]["threshold"]["value"]["double_value"]
            self.assertIsInstance(value, (int, float), f"{key}: {value!r}")

    def test_display_name_carries_name_suffix(self):
        for key, a in self.alerts.items():
            self.assertTrue(a["display_name"].endswith("${var.name_suffix}"), key)

    def test_agent_trace_queries_scope_to_production_turns(self):
        for key, a in self.alerts.items():
            q = a["query_text"]
            if "agent_traces_" in q:
                self.assertIn(
                    PROD_SCOPE,
                    q,
                    f"{key} reads agent traces without production-turn scoping — "
                    "eval/GEPA rollouts would trip it",
                )

    def test_tables_are_fully_qualified(self):
        for key, a in self.alerts.items():
            q = a["query_text"]
            for m in re.finditer(r"(\S*)agent_traces_\w+", q):
                self.assertTrue(
                    m.group(0).startswith(QUALIFIER),
                    f"{key}: unqualified table reference {m.group(0)!r}",
                )

    def test_evaluation_source_column_exists_in_query(self):
        for key, a in self.alerts.items():
            col = a["evaluation"]["source"]["name"]
            self.assertRegex(
                a["query_text"],
                rf"(?i)\bAS\s+{re.escape(col)}\b",
                f"{key}: evaluation source {col!r} is not a column the query returns",
            )


# custom_template_format per alert: the value the dev server holds for each
# alert. Leaving it off the
# 13 alerts created on 2026-09-28/29, which hold HTML, planned 13 updates on
# every CD from CLI 1.30.0 on, and none of them changed anything.
# Scorer health holds no value and plans skip, so setting it would plan an
# update of its own. None = the field stays unset.
TEMPLATE_FORMAT = {
    "lakercm_alert_p95_latency": "HTML",
    "lakercm_alert_error_rate": "HTML",
    "lakercm_alert_groundedness_fail": "HTML",
    "lakercm_alert_guideline_leak": "HTML",
    "lakercm_alert_safety_fail": "HTML",
    "lakercm_alert_scaffolding_leak": "HTML",
    "lakercm_alert_policy_citation_fail": "HTML",
    "lakercm_alert_injection_signal": "HTML",
    "lakercm_alert_scorer_health": None,
    "lakercm_alert_documents_pipeline_stalled": "HTML",
    "lakercm_alert_analytics_pipeline_stalled": "HTML",
    "lakercm_alert_docs_stuck_processing": "HTML",
    "lakercm_alert_extraction_failure_spike": "HTML",
    "lakercm_alert_ingest_not_triggered": "HTML",
}


class TestTemplateFormatMatchesTheServer(unittest.TestCase):
    """Each alert sets the custom_template_format the server already holds, or
    leaves it unset where the server has none, so the deploy plans no update."""

    @classmethod
    def setUpClass(cls):
        cls.alerts = _load_alerts()

    def test_every_alert_is_in_the_mapping(self):
        # A new alert has to say what its first deploy leaves on the server.
        self.assertEqual(set(self.alerts), set(TEMPLATE_FORMAT))

    def test_each_alert_sets_the_servers_value_or_leaves_it_unset(self):
        for key, want in TEMPLATE_FORMAT.items():
            with self.subTest(alert=key):
                if want is None:
                    self.assertNotIn("custom_template_format", self.alerts[key])
                else:
                    self.assertEqual(
                        self.alerts[key].get("custom_template_format"), want
                    )

    def test_thirteen_are_html_and_only_scorer_health_is_unset(self):
        self.assertEqual(list(TEMPLATE_FORMAT.values()).count("HTML"), 13)
        self.assertEqual(
            [key for key, want in TEMPLATE_FORMAT.items() if want is None],
            ["lakercm_alert_scorer_health"],
        )


# The two 15m SLO alerts' query_text, as pinned. They were aligned with
# the built-in latency and status charts by a YAML comment above each key, so
# their SQL, and the deploy's plan for them, don't change.
SLO_QUERIES = {
    "lakercm_alert_p95_latency": (
        "SELECT\n"
        "  CASE WHEN COUNT(*) >= ${var.alert_latency_min_samples}\n"
        "        AND approx_percentile((end_time_unix_nano - start_time_unix_nano)"
        " / 1e6, 0.95)\n"
        "            > ${var.alert_p95_latency_ms}\n"
        "       THEN 1 ELSE 0 END AS p95_breach\n"
        "FROM ${var.catalog}.${var.lakercm_schema}.agent_traces_otel_spans\n"
        "WHERE parent_span_id IS NULL\n"
        "  AND name IN ('agent_turn', 'agent_turn_agui')\n"
        "  AND time >= current_timestamp() - INTERVAL 15 MINUTES\n"
    ),
    "lakercm_alert_error_rate": (
        "WITH roots AS (\n"
        "  SELECT status.code AS code\n"
        "  FROM ${var.catalog}.${var.lakercm_schema}.agent_traces_otel_spans\n"
        "  WHERE parent_span_id IS NULL\n"
        "    AND name IN ('agent_turn', 'agent_turn_agui')\n"
        "    AND time >= current_timestamp() - INTERVAL 15 MINUTES\n"
        ")\n"
        "SELECT\n"
        "  CASE WHEN COUNT_IF(code = 'STATUS_CODE_ERROR') >= ${var.alert_error_min_count}\n"
        "        AND COUNT_IF(code = 'STATUS_CODE_ERROR') * 1.0 / NULLIF(COUNT(*), 0)\n"
        "            > ${var.alert_error_rate}\n"
        "       THEN 1 ELSE 0 END AS error_breach\n"
        "FROM roots\n"
    ),
}


class TestTheSloAlertsAreAlignedByCommentOnly(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.alerts = _load_alerts()
        cls.raw = ALERTS_PATH.read_text()

    def test_their_sql_is_unchanged(self):
        for key, want in SLO_QUERIES.items():
            with self.subTest(alert=key):
                self.assertEqual(self.alerts[key]["query_text"], want)

    def test_the_alignment_comment_sits_above_each_key(self):
        for key, phrase in (
            ("lakercm_alert_p95_latency", "built-in latency chart"),
            ("lakercm_alert_error_rate", "built-in charts' trace status"),
        ):
            with self.subTest(alert=key):
                head = self.raw.split(f"\n    {key}:\n", 1)[0]
                block = head[head.rindex("\n\n") :]
                self.assertIn(phrase, block)
                self.assertTrue(
                    all(
                        line.lstrip().startswith("#")
                        for line in block.strip().splitlines()
                    ),
                    block,
                )
                self.assertNotIn("built-in", self.alerts[key]["query_text"])


class TestIngestAlertQuery(unittest.TestCase):
    """Run the ingest alert's real query, in DuckDB, against the cases that
    decide it.

    dev, 2026-10-07: the alert subtracted bronze's row count from the
    manifest's. A full refresh after archiving rebuilt bronze from the input
    volume alone, and all 5,810 archived documents read as generated but never
    ingested; the alert stayed TRIGGERED for a week. A count difference also
    let reviewer uploads (bronze rows with no manifest row) hide real backlog.
    """

    def setUp(self):
        import duckdb

        self.con = duckdb.connect()
        self.con.execute(
            "CREATE TABLE synthetic_document_manifest "
            "(document_path VARCHAR, archived_at TIMESTAMP)"
        )
        self.con.execute(
            "CREATE TABLE bronze_doc_parsed (document_path VARCHAR, extracted_at TIMESTAMP)"
        )
        self.query = _load_alerts()["lakercm_alert_ingest_not_triggered"]["query_text"]

    def _manifest(self, n, prefix, archived=False):
        stamp = "TIMESTAMP '2026-10-01 00:00:00'" if archived else "NULL"
        for i in range(n):
            self.con.execute(
                f"INSERT INTO synthetic_document_manifest VALUES "
                f"('dbfs:/v/{prefix}{i}.pdf', {stamp})"
            )

    def _bronze(self, n, prefix, minutes_ago=600):
        for i in range(n):
            self.con.execute(
                f"INSERT INTO bronze_doc_parsed VALUES ('dbfs:/v/{prefix}{i}.pdf', "
                f"current_timestamp - INTERVAL {minutes_ago} MINUTE)"
            )

    def _breach(self) -> int:
        import sqlglot

        sql = (
            self.query.replace("${var.catalog}.${var.lakercm_schema}.", "")
            .replace("${var.alert_ingest_pending_count}", "5")
            .replace("${var.alert_ingest_lag_minutes}", "30")
        )
        duck = sqlglot.transpile(sql, read="databricks", write="duckdb")[0]
        return self.con.execute(duck).fetchone()[0]

    def test_documents_waiting_with_bronze_stalled_breach(self):
        self._manifest(10, "new")
        self.assertEqual(self._breach(), 1)

    def test_archived_documents_do_not_count_after_a_full_refresh(self):
        # The dev case: bronze rebuilt from the input volume's 100 files.
        self._manifest(100, "kept")
        self._bronze(100, "kept")
        self._manifest(5810, "gone", archived=True)
        self.assertEqual(self._breach(), 0)

    def test_uploads_in_bronze_no_longer_hide_unparsed_documents(self):
        self._manifest(10, "new")
        self._bronze(20, "upload")
        self.assertEqual(self._breach(), 1)

    def test_a_working_ingest_is_not_a_breach(self):
        self._manifest(10, "new")
        self._bronze(1, "other", minutes_ago=1)
        self.assertEqual(self._breach(), 0)

    def test_everything_parsed_is_not_a_breach(self):
        self._manifest(10, "doc")
        self._bronze(10, "doc")
        self.assertEqual(self._breach(), 0)


class TestAssessmentAlertsWindowOnVerdictTime(unittest.TestCase):
    """A scorer's verdict lands 15-20 minutes after its turn.

    On trace time, the 5- and 15-minute windows had closed before any verdict
    arrived, and empty_result_state OK made those alerts read OK forever.
    """

    @classmethod
    def setUpClass(cls):
        cls.alerts = _load_alerts()

    def test_the_five_read_the_metadata_views_assessments_by_name(self):
        for key, name in ASSESSMENT_ALERTS.items():
            with self.subTest(key):
                q = self.alerts[key]["query_text"]
                self.assertIn(f"{QUALIFIER}agent_traces_trace_metadata tm", q)
                self.assertIn("LATERAL VIEW explode(tm.assessments) AS a", q)
                self.assertIn(f"a.assessment_name = '{name}'", q)
                # An errored verdict (feedback.error set, value NULL) is no
                # verdict: not a sample, not in a denominator.
                self.assertIn("a.feedback.value IS NOT NULL", q)
                # The bare verdict has no `value` key: this read was NULL on
                # every verdict, so dev's alerts never counted a failure.
                self.assertNotIn("value:value", q)
                self.assertIn(
                    "COALESCE(LOWER(CAST(a.valid AS STRING)), 'true') <> 'false'", q
                )
                self.assertIn("tm.trace_id IN (SELECT trace_id FROM turns)", q)
                self.assertIn("date >= current_date() - 2", q)
                # Its rows need de-duplication; the view doesn't.
                self.assertNotIn("otel_annotations", q)
                self.assertNotIn("updated_at", q)

    def test_each_window_is_verdict_time_at_least_twice_the_schedule(self):
        for key in ASSESSMENT_ALERTS:
            with self.subTest(key):
                a = self.alerts[key]
                q = a["query_text"]
                self.assertIsNone(
                    _TRACE_TIME_WINDOW.search(q), f"{key} windows on trace time"
                )
                every = _schedule_minutes(a["schedule"]["quartz_cron_schedule"])
                self.assertGreaterEqual(_window_minutes(q), 2 * every)

    def test_each_display_name_says_its_window(self):
        for key in ASSESSMENT_ALERTS:
            with self.subTest(key):
                a = self.alerts[key]
                minutes = _window_minutes(a["query_text"])
                said = f"({minutes // 60}h)" if minutes % 60 == 0 else f"({minutes}m)"
                self.assertIn(said, a["display_name"])

    def test_the_leak_alert_is_10_minutes_under_its_old_key(self):
        # Same key, so the rename plans as an in-place update.
        a = self.alerts["lakercm_alert_guideline_leak"]
        self.assertEqual(_window_minutes(a["query_text"]), 10)
        self.assertTrue(a["display_name"].startswith("LakeRCM — no_raw_text_leak"))
        self.assertIn("(10m)", a["display_name"])

    def test_the_other_trace_alerts_still_window_on_trace_time(self):
        for key in (
            "lakercm_alert_p95_latency",
            "lakercm_alert_error_rate",
            "lakercm_alert_injection_signal",
        ):
            with self.subTest(key):
                q = self.alerts[key]["query_text"]
                self.assertIsNotNone(_TRACE_TIME_WINDOW.search(q))
                self.assertNotIn("assessments", q)


class TestAssessmentAlertQueries(unittest.TestCase):
    """Run the 5 alerts' real SQL in DuckDB: a verdict counts by ITS OWN time."""

    TURN_AGE_MIN = 25  # pv3: verdicts land 15-20 minutes after the turn
    ERRORED = "PERMISSION_DENIED"  # e.g. the judge call refused for the run identity

    def setUp(self):
        import duckdb

        self.con = duckdb.connect()
        self.con.execute(
            "CREATE TABLE agent_traces_otel_spans (trace_id VARCHAR, "
            "parent_span_id VARCHAR, name VARCHAR, date DATE, time TIMESTAMP, "
            "attributes JSON)"
        )
        self.con.execute(
            "CREATE TABLE agent_traces_trace_metadata (trace_id VARCHAR, "
            "assessments STRUCT(assessment_name VARCHAR, create_time TIMESTAMP, "
            "last_update_time TIMESTAMP, feedback STRUCT(value VARCHAR, "
            "error STRUCT(error_code VARCHAR, error_message VARCHAR)), "
            "valid VARCHAR)[])"
        )
        self.n = 0

    def turn(self, *verdicts, minutes_ago=TURN_AGE_MIN, name="agent_turn", cut=None):
        """One root span plus its metadata row; each verdict is a dict.
        `cut`: the root's agent.finish_reason, a TestScorerHealthAlert.CUT_ROOT
        key."""
        self.n += 1
        trace = f"tr-{self.n}"
        at = f"current_timestamp - INTERVAL {minutes_ago} MINUTE"
        root = TestScorerHealthAlert.CUT_ROOT[cut] if cut is not None else "{}"
        self.con.execute(
            "INSERT INTO agent_traces_otel_spans VALUES "
            f"('{trace}', NULL, '{name}', CAST({at} AS DATE), {at}, '{root}')"
        )
        items = []
        for v in verdicts:
            updated = v.get("updated_min_ago")
            # Default: the form the view serves live, an unquoted verdict
            # (pv3: yes/no from the judges, true from code).
            value = v.get("value", "no")
            items.append(
                "{"
                f"'assessment_name': '{v['name']}', "
                f"'create_time': current_timestamp - INTERVAL {v['min_ago']} MINUTE, "
                "'last_update_time': "
                + (
                    "NULL"
                    if updated is None
                    else f"current_timestamp - INTERVAL {updated} MINUTE"
                )
                + ", 'feedback': "
                + self.feedback(value, v.get("error"))
                + f", 'valid': {v.get('valid', 'NULL')}"
                + "}"
            )
        self.con.execute(
            "INSERT INTO agent_traces_trace_metadata VALUES "
            f"('{trace}', [{', '.join(items)}])"
        )

    @staticmethod
    def feedback(value, error) -> str:
        """The feedback struct: a verdict, an error (value NULL), or NULL."""
        if error is not None:
            return (
                "{'value': NULL, 'error': {'error_code': '"
                + error
                + "', 'error_message': 'judge call failed'}}"
            )
        if value is None:
            return "NULL"
        return "{'value': '" + value + "', 'error': NULL}"

    def value(self, key: str, min_samples: int = 1) -> float:
        import sqlglot

        sql = self.render(_load_alerts()[key]["query_text"], min_samples)
        duck = sqlglot.transpile(sql, read="databricks", write="duckdb")[0]
        return self.con.execute(duck).fetchone()[0]

    @staticmethod
    def render(query: str, min_samples: int = 1) -> str:
        return (
            query.replace(QUALIFIER, "")
            .replace("${var.alert_groundedness_min_samples}", str(min_samples))
            .replace("${var.alert_citation_min_samples}", str(min_samples))
        )

    def test_a_late_verdict_on_an_old_turn_counts(self):
        # The defect: the verdict lands 20 minutes after a 25-minute-old turn.
        for key, name in ASSESSMENT_ALERTS.items():
            with self.subTest(key):
                self.setUp()
                self.turn({"name": name, "min_ago": 1})
                self.assertGreater(self.value(key), 0)

    def test_the_leak_window_is_10_minutes_of_verdict_time(self):
        self.turn({"name": "no_raw_text_leak", "min_ago": 9})
        self.assertEqual(self.value("lakercm_alert_guideline_leak"), 1)
        self.setUp()
        self.turn({"name": "no_raw_text_leak", "min_ago": 11})
        self.assertEqual(self.value("lakercm_alert_guideline_leak"), 0)

    def test_an_update_counts_from_its_last_update_time(self):
        self.turn({"name": "safety", "min_ago": 60, "updated_min_ago": 2})
        self.assertEqual(self.value("lakercm_alert_safety_fail"), 1)

    def test_passes_invalid_verdicts_and_expectations_dont_count(self):
        self.turn(
            {"name": "safety", "min_ago": 1, "value": '"yes"'},
            {"name": "safety", "min_ago": 1, "value": "yes"},
            {"name": "safety", "min_ago": 1, "value": "true"},
            {"name": "safety", "min_ago": 1, "valid": "'false'"},
            {"name": "safety", "min_ago": 1, "value": None},
            {"name": "no_raw_text_leak", "min_ago": 1},
        )
        self.assertEqual(self.value("lakercm_alert_safety_fail"), 0)

    def test_unquoted_quoted_and_bare_fail_values_all_count(self):
        self.turn(
            {"name": "safety", "min_ago": 1, "value": "no"},
            {"name": "safety", "min_ago": 1, "value": '"no"'},
            {"name": "safety", "min_ago": 1, "value": "false"},
            {"name": "safety", "min_ago": 1, "value": '"false"'},
            {"name": "safety", "min_ago": 1, "value": '"FAIL"', "valid": "'true'"},
        )
        self.assertEqual(self.value("lakercm_alert_safety_fail"), 5)

    def test_an_errored_verdict_counts_nowhere(self):
        # A scorer error writes an assessment with feedback.error set and
        # feedback.value NULL. It is never a failure, and it never
        # changes what the real verdicts beside it count.
        for key, name in ASSESSMENT_ALERTS.items():
            with self.subTest(key, alone=True):
                self.setUp()
                self.turn({"name": name, "min_ago": 1, "error": self.ERRORED})
                self.assertEqual(self.value(key), 0)
            with self.subTest(key, beside_a_fail=True):
                self.setUp()
                self.turn(
                    {"name": name, "min_ago": 1, "value": "no"},
                    *[
                        {"name": name, "min_ago": 1, "error": self.ERRORED}
                        for _ in range(3)
                    ],
                )
                # Count alerts: 1 failure. Rate alerts: 1 fail in 1 verdict.
                self.assertEqual(self.value(key), 1)

    def test_errored_verdicts_are_not_samples_for_the_rate_guard(self):
        # 1 real verdict and 3 errors under a 2-sample guard: too few samples.
        for key in (
            "lakercm_alert_groundedness_fail",
            "lakercm_alert_policy_citation_fail",
        ):
            name = ASSESSMENT_ALERTS[key]
            with self.subTest(key):
                self.setUp()
                self.turn(
                    {"name": name, "min_ago": 5, "value": "no"},
                    *[
                        {"name": name, "min_ago": 5, "error": self.ERRORED}
                        for _ in range(3)
                    ],
                )
                self.assertEqual(self.value(key, min_samples=2), 0)
                self.turn({"name": name, "min_ago": 5, "value": "yes"})
                self.assertEqual(self.value(key, min_samples=2), 0.5)

    def test_the_verdicts_pv3_served_live(self):
        # Proof on pv3 (c1, the 2 turns): every name passed except one
        # retrieval_groundedness "no" among its 7 per-retrieval-span verdicts.
        # dev's old `value:value` read was NULL on all 14 and saw none of it.
        yes = {"name": "retrieval_groundedness", "min_ago": 5, "value": "yes"}
        self.turn(
            {"name": "retrieval_groundedness", "min_ago": 5, "value": "no"},
            *[dict(yes) for _ in range(6)],
            {"name": "safety", "min_ago": 1, "value": "yes", "valid": "'true'"},
            {"name": "no_raw_text_leak", "min_ago": 1, "value": "yes"},
            {"name": "no_scaffolding_leak", "min_ago": 1, "value": "true"},
            {"name": "policy_citations_grounded", "min_ago": 5, "value": "true"},
        )
        self.assertAlmostEqual(
            self.value("lakercm_alert_groundedness_fail"), 1 / 7, places=6
        )
        for key in (
            "lakercm_alert_safety_fail",
            "lakercm_alert_guideline_leak",
            "lakercm_alert_scaffolding_leak",
            "lakercm_alert_policy_citation_fail",
        ):
            with self.subTest(key):
                self.assertEqual(self.value(key), 0)

    def test_eval_traces_and_old_partitions_dont_count(self):
        self.turn({"name": "safety", "min_ago": 1}, name="gepa_rollout")
        self.turn({"name": "safety", "min_ago": 1}, minutes_ago=4 * 24 * 60)
        self.assertEqual(self.value("lakercm_alert_safety_fail"), 0)

    def test_a_rate_alert_counts_fails_over_every_verdict_in_the_window(self):
        self.turn(
            {"name": "retrieval_groundedness", "min_ago": 5, "value": '"no"'},
            {"name": "retrieval_groundedness", "min_ago": 5, "value": '"yes"'},
            {"name": "retrieval_groundedness", "min_ago": 5, "value": '"yes"'},
            {"name": "retrieval_groundedness", "min_ago": 5, "value": '"yes"'},
            {"name": "retrieval_groundedness", "min_ago": 90, "value": '"no"'},
        )
        self.assertAlmostEqual(self.value("lakercm_alert_groundedness_fail"), 0.25)

    def test_a_groundedness_no_on_a_cut_turn_doesnt_count(self):
        # On a cut policy turn the judge reads " " as the answer.
        # Its "no" is not a groundedness failure, nor a sample for the guard.
        key = "lakercm_alert_groundedness_fail"
        no = {"name": "retrieval_groundedness", "min_ago": 5, "value": "no"}
        yes = {"name": "retrieval_groundedness", "min_ago": 5, "value": "yes"}
        for cut in (True, "bare"):
            with self.subTest(cut=cut):
                self.setUp()
                self.turn(dict(no), dict(no), cut=cut)
                self.assertEqual(self.value(key), 0)
                self.turn(dict(yes))
                self.assertEqual(self.value(key, min_samples=2), 0)
                self.turn(dict(no))
                self.assertAlmostEqual(self.value(key, min_samples=2), 0.5)
        for reason in ("completed", "cancelled"):
            with self.subTest(reason=reason):
                self.setUp()
                self.turn(dict(no), dict(yes), cut=reason)
                self.assertAlmostEqual(self.value(key), 0.5)


HEALTH = "lakercm_alert_scorer_health"
VARIABLES_PATH = REPO / "bundles" / "_shared" / "variables.yml"
# The scorers whose verdicts only exist on turns that searched payer policy.
POLICY_TURN_SCORERS = {"retrieval_groundedness", "policy_citations_grounded"}


class TestScorerHealthAlert(unittest.TestCase):
    """A scorer the 5 assessment alerts read stopped giving verdicts.

    Its real SQL in DuckDB, with the prod defaults of its thresholds
    on the shapes dev serves live:
    unquoted yes/no/true verdicts, and an error as feedback.error set with
    feedback.value NULL (correctness).
    """

    DUE_MIN = 120  # a turn 2 hours old: its verdicts have landed

    def setUp(self):
        import duckdb

        self.con = duckdb.connect()
        self.con.execute(
            "CREATE TABLE agent_traces_otel_spans (trace_id VARCHAR, "
            "parent_span_id VARCHAR, name VARCHAR, date DATE, time TIMESTAMP, "
            "attributes JSON)"
        )
        self.con.execute(
            "CREATE TABLE agent_traces_trace_metadata (trace_id VARCHAR, "
            "assessments STRUCT(assessment_name VARCHAR, create_time TIMESTAMP, "
            "last_update_time TIMESTAMP, feedback STRUCT(value VARCHAR, "
            "error STRUCT(error_code VARCHAR, error_message VARCHAR)), "
            "valid VARCHAR)[])"
        )
        self.n = 0

    # A retrieve_payer_policy span's attributes, as the live view holds them
    # typed RETRIEVER, with or without the documents it returned.
    POLICY_SPAN = {
        True: '{"mlflow.spanType": "\\"RETRIEVER\\"", '
        '"mlflow.spanOutputs": "[{\\"id\\": \\"POL-VD-MRI-001\\"}]"}',
        "no_outputs": '{"mlflow.spanType": "\\"RETRIEVER\\""}',
    }

    # A cut turn's root: set_attributes JSON-encodes the value, as the
    # live view holds the other attributes; the bare value must count too.
    CUT_ROOT = {
        True: '{"agent.finish_reason": "\\"turn_cancelled\\""}',
        "bare": '{"agent.finish_reason": "turn_cancelled"}',
        "completed": '{"agent.finish_reason": "\\"completed\\""}',
        # The Responses API's own status (agent/finish.py:104-105), not a cut.
        "cancelled": '{"agent.finish_reason": "\\"cancelled\\""}',
    }

    def turn(
        self, *verdicts, minutes_ago=DUE_MIN, policy=False, name="agent_turn", cut=None
    ):
        """One root span (plus a retrieve_payer_policy child when `policy`:
        True with outputs, "no_outputs" without) and its metadata row. Each
        verdict: (scorer, value) or (scorer, None) for an error, written
        `minutes_ago - 20` minutes ago (the lag). `cut`: the root's
        agent.finish_reason, a CUT_ROOT key."""
        self.n += 1
        trace = f"tr-{self.n}"
        at = f"current_timestamp - INTERVAL {minutes_ago} MINUTE"
        root = self.CUT_ROOT[cut] if cut is not None else "{}"
        spans = [f"('{trace}', NULL, '{name}', CAST({at} AS DATE), {at}, '{root}')"]
        if policy:
            spans.append(
                f"('{trace}', 'root', 'retrieve_payer_policy', CAST({at} AS DATE), "
                f"{at}, '{self.POLICY_SPAN[policy]}')"
            )
        self.con.execute(
            f"INSERT INTO agent_traces_otel_spans VALUES {', '.join(spans)}"
        )
        verdict_min = max(minutes_ago - 20, 0)
        items = [
            "{"
            f"'assessment_name': '{scorer}', "
            f"'create_time': current_timestamp - INTERVAL {verdict_min} MINUTE, "
            "'last_update_time': NULL, 'feedback': "
            + TestAssessmentAlertQueries.feedback(
                value, "CUSTOM_METRIC_ERROR" if value is None else None
            )
            + ", 'valid': NULL}"
            for scorer, value in verdicts
        ]
        self.con.execute(
            "INSERT INTO agent_traces_trace_metadata VALUES "
            f"('{trace}', [{', '.join(items)}])"
        )

    def turns(self, count, *verdicts, **kwargs):
        for _ in range(count):
            self.turn(*verdicts, **kwargs)

    @staticmethod
    def defaults() -> dict[str, str]:
        variables = yaml.safe_load(VARIABLES_PATH.read_text())["variables"]
        return {
            k: v["default"]
            for k, v in variables.items()
            if k.startswith("alert_scorer_health_")
        }

    def rows(self) -> dict[str, dict]:
        import sqlglot

        sql = _load_alerts()[HEALTH]["query_text"].replace(QUALIFIER, "")
        for key, value in self.defaults().items():
            sql = sql.replace("${var." + key + "}", value)
        self.assertNotIn("${var.", sql)
        duck = sqlglot.transpile(sql, read="databricks", write="duckdb")[0]
        cur = self.con.execute(duck)
        cols = [c[0] for c in cur.description]
        return {r[0]: dict(zip(cols, r)) for r in cur.fetchall()}

    def breaches(self) -> dict[str, int]:
        return {k: r["breach"] for k, r in self.rows().items()}

    def fired(self) -> set[str]:
        return {k for k, b in self.breaches().items() if b}

    # -- the alert's shape ---------------------------------------------------

    def test_it_reads_the_five_alert_scorers_at_their_scheduled_rates(self):
        rows = self.rows()  # empty tables: still one row per scorer
        self.assertEqual(set(rows), set(ASSESSMENT_ALERTS.values()))
        schedule = _production_schedule()
        for scorer, row in rows.items():
            with self.subTest(scorer):
                self.assertAlmostEqual(float(row["sample_rate"]), schedule[scorer])
        q = _load_alerts()[HEALTH]["query_text"]
        row = r"(?: AS scorer)?, [\d.]+(?: AS \w+)?, \d+(?: AS \w+)?, "
        for scorer in POLICY_TURN_SCORERS:
            self.assertRegex(q, rf"'{scorer}'{row}TRUE")
        for scorer in set(ASSESSMENT_ALERTS.values()) - POLICY_TURN_SCORERS:
            self.assertRegex(q, rf"'{scorer}'{row}FALSE")

    @staticmethod
    def rule_min_due_turns(rate: float) -> int:
        """M: the smallest n with
        (1 - rate)^n <= 0.1%, the odds a working scorer sampled none of n
        turns, and at least 3."""
        n = 1
        while (1 - rate) ** n > 0.001:
            n += 1
        return max(3, n)

    def test_each_min_due_turns_follows_the_false_page_rule(self):
        rows = self.rows()
        schedule = _production_schedule()
        for scorer, row in rows.items():
            with self.subTest(scorer):
                self.assertEqual(
                    row["min_due_turns"], self.rule_min_due_turns(schedule[scorer])
                )
        self.assertEqual(rows["retrieval_groundedness"]["min_due_turns"], 31)
        self.assertEqual(rows["safety"]["min_due_turns"], 3)

    def test_it_is_gated_and_scheduled_like_the_assessment_alerts(self):
        a = _load_alerts()[HEALTH]
        self.assertEqual(
            a["schedule"]["pause_status"], "${var.trace_alert_pause_status}"
        )
        self.assertEqual(a["schedule"]["quartz_cron_schedule"], "0 0 * * * ?")
        self.assertEqual(a["evaluation"]["source"]["aggregation"], "MAX")
        self.assertIn("(24h)", a["display_name"])
        q = a["query_text"]
        self.assertIn("COALESCE(a.last_update_time, a.create_time)", q)
        self.assertIn("COALESCE(LOWER(CAST(a.valid AS STRING)), 'true') <> 'false'", q)
        self.assertIn("date >= current_date() - 2", q)
        self.assertIn("attributes:['mlflow.spanOutputs'] IS NOT NULL", q)
        self.assertNotIn("otel_annotations", q)

    def test_its_thresholds_are_variables_with_defaults(self):
        self.assertEqual(
            self.defaults(),
            {
                "alert_scorer_health_error_rate": "0.5",
                "alert_scorer_health_min_errors": "5",
            },
        )

    # -- acceptance 1 --------------------------------------------------------

    def test_no_turns_and_no_verdicts_never_fires(self):
        self.assertEqual(self.fired(), set())

    # Turns 30 minutes old are inside the settle hour, so only (i) can fire.

    def test_an_all_error_window_fires(self):
        self.turns(5, ("safety", None), minutes_ago=30)
        self.assertEqual(self.fired(), {"safety"})
        self.assertEqual(self.rows()["safety"]["errored_24h"], 5)

    def test_errors_below_the_share_dont_fire_and_at_it_do(self):
        self.turns(5, ("no_raw_text_leak", None), minutes_ago=30)
        self.turns(6, ("no_raw_text_leak", "yes"), minutes_ago=30)
        self.assertEqual(self.fired(), set())  # 5 of 11 = 45%
        self.turn(("no_raw_text_leak", None), minutes_ago=30)
        self.assertEqual(self.fired(), {"no_raw_text_leak"})  # 6 of 12 = 50%

    def test_under_the_minimum_errors_doesnt_fire(self):
        # N counts errors, not verdicts: 4 errors never fire, at any share.
        self.turns(4, ("no_scaffolding_leak", None), minutes_ago=30)
        self.assertEqual(self.fired(), set())  # 4 of 4
        self.turn(("no_scaffolding_leak", "true"), minutes_ago=30)
        self.assertEqual(self.fired(), set())  # 4 of 5 verdicts = 80%
        self.turn(("no_scaffolding_leak", None), minutes_ago=30)
        self.assertEqual(self.fired(), {"no_scaffolding_leak"})  # 5 of 6

    def test_three_settled_turns_with_no_rows_fire(self):
        # (ii) at rate 1.0, M = 3: three turns 2 h old, and safety wrote
        # nothing on any of them while the other two scorers did.
        others = [("no_raw_text_leak", "no"), ("no_scaffolding_leak", "true")]
        self.turns(2, *others)
        self.assertEqual(self.fired(), set())
        self.turn(*others)
        self.assertEqual(self.fired(), {"safety"})
        self.assertEqual(self.rows()["safety"]["due_turns"], 3)
        self.setUp()
        self.turns(3)  # nothing at all: the 3 every-turn scorers fire
        self.assertEqual(
            self.fired(), {"safety", "no_raw_text_leak", "no_scaffolding_leak"}
        )

    def test_groundedness_at_rate_0_2_needs_31_policy_turns_with_none(self):
        valued = [(s, "yes") for s in ("safety", "no_raw_text_leak")]
        valued += [
            ("no_scaffolding_leak", "true"),
            ("policy_citations_grounded", "true"),
        ]
        self.turns(30, *valued, policy=True)
        self.assertEqual(self.fired(), set())  # 0.8^30 = 0.12% > 0.1%
        self.turn(*valued, policy=True)
        self.assertEqual(self.fired(), {"retrieval_groundedness"})
        self.turn(("retrieval_groundedness", "no"), policy=True)
        self.assertEqual(self.fired(), set())  # one valued verdict, even a fail

    def test_a_status_only_day_doesnt_fire_the_policy_scorers(self):
        # 30 settled status turns: the every-turn scorers judged each one,
        # citation wrote nothing, and groundedness raised (no RETRIEVER span).
        self.turns(
            30,
            ("safety", "yes"),
            ("no_raw_text_leak", "no"),
            ("no_scaffolding_leak", "true"),
            ("retrieval_groundedness", None),
        )
        self.assertEqual(self.fired(), set())
        rows = self.rows()
        for scorer in POLICY_TURN_SCORERS:
            with self.subTest(scorer):
                self.assertEqual(rows[scorer]["due_turns"], 0)
                self.assertEqual(rows[scorer]["errored_24h"], 0)

    def test_a_fresh_burst_after_an_idle_day_doesnt_fire(self):
        # Four turns 10 minutes old, no verdict landed yet.
        self.turns(2, minutes_ago=10)
        self.turns(2, minutes_ago=10, policy=True)
        self.assertEqual(self.fired(), set())

    def test_a_policy_span_with_no_outputs_is_not_a_policy_turn(self):
        others = [(s, "yes") for s in ("safety", "no_raw_text_leak")]
        others.append(("no_scaffolding_leak", "true"))
        self.turns(31, *others, policy="no_outputs")
        self.turns(5, ("retrieval_groundedness", None), policy="no_outputs")
        self.assertEqual(self.fired(), set())
        rows = self.rows()["retrieval_groundedness"]
        self.assertEqual((rows["due_turns"], rows["errored_24h"]), (0, 0))

    def test_valued_verdicts_only_never_fire(self):
        everything = [
            ("retrieval_groundedness", "yes"),
            ("retrieval_groundedness", "no"),
            ("policy_citations_grounded", "true"),
            ("safety", "yes"),
            ("no_raw_text_leak", "no"),
            ("no_scaffolding_leak", "true"),
        ]
        self.turns(60, *everything, policy=True)
        self.assertEqual(self.fired(), set())
        self.assertEqual(self.rows()["retrieval_groundedness"]["valued_24h"], 120)

    # -- what must not count -------------------------------------------------

    def test_groundedness_errors_off_policy_turns_are_expected_not_a_breach(self):
        # RetrievalGroundedness raises on a trace with no RETRIEVER span: on a
        # status turn that's an error by design, so it never counts.
        self.turns(20, ("retrieval_groundedness", None))
        self.assertEqual(self.rows()["retrieval_groundedness"]["errored_24h"], 0)
        self.assertNotIn("retrieval_groundedness", self.fired())
        self.turns(5, ("retrieval_groundedness", None), policy=True)
        self.assertIn("retrieval_groundedness", self.fired())

    def test_turns_younger_than_the_verdict_lag_are_not_due(self):
        self.turns(20, minutes_ago=30)
        self.assertEqual(self.fired(), set())
        self.assertEqual(self.rows()["safety"]["due_turns"], 0)

    def test_eval_traces_old_turns_and_old_verdicts_dont_count(self):
        self.turns(10, ("safety", None), name="gepa_rollout")
        self.turns(10, ("safety", None), minutes_ago=4 * 24 * 60)
        self.assertEqual(self.fired(), set())
        self.setUp()
        # Errors on turns 25-26 h old: their verdicts left the 24 h window.
        self.turns(10, ("safety", None), minutes_ago=26 * 60)
        self.assertEqual(self.rows()["safety"]["errored_24h"], 0)
        self.assertEqual(self.fired(), set())

    def test_cut_turns_are_not_due(self):
        # The citation scorer writes nothing on a cut turn. Three settled
        # cut policy turns, judged by the every-turn scorers only, must not
        # read as a citation scorer that stopped.
        every_turn = [(s, "yes") for s in ("safety", "no_raw_text_leak")]
        every_turn.append(("no_scaffolding_leak", "true"))
        for cut in (True, "bare"):
            with self.subTest(cut=cut):
                self.setUp()
                self.turns(3, *every_turn, policy=True, cut=cut)
                self.assertEqual(self.fired(), set())
                row = self.rows()["policy_citations_grounded"]
                self.assertEqual((row["due_turns"], row["valued_24h"]), (0, 0))

    def test_judge_errors_on_cut_turns_dont_count(self):
        # Safety has no answer to read on a cut turn and errors.
        self.turns(5, ("safety", None), minutes_ago=30, cut=True)
        self.assertEqual(self.fired(), set())
        self.assertEqual(self.rows()["safety"]["errored_24h"], 0)

    def test_a_turn_with_another_finish_reason_still_counts(self):
        every_turn = [(s, "yes") for s in ("safety", "no_raw_text_leak")]
        every_turn.append(("no_scaffolding_leak", "true"))
        for reason in ("completed", "cancelled"):
            with self.subTest(reason=reason):
                self.setUp()
                self.turns(3, *every_turn, policy=True, cut=reason)
                self.assertEqual(self.fired(), {"policy_citations_grounded"})
                self.setUp()
                self.turns(5, ("safety", None), minutes_ago=30, cut=reason)
                self.assertEqual(self.fired(), {"safety"})

    def test_an_overridden_verdict_is_skipped(self):
        self.turns(5, ("safety", None), minutes_ago=30)
        sql = (
            "UPDATE agent_traces_trace_metadata SET assessments = "
            "list_transform(assessments, x -> struct_pack(assessment_name := "
            "x.assessment_name, create_time := x.create_time, last_update_time "
            ":= x.last_update_time, feedback := x.feedback, valid := 'false'))"
        )
        self.con.execute(sql)
        self.assertNotIn("safety", self.fired())


class TestAlertsCanFire(unittest.TestCase):
    """An alert on a signal nothing emits is silent forever — catch that here."""

    @classmethod
    def setUpClass(cls):
        cls.alerts = _load_alerts()
        cls.prod_scorers = _production_scorer_names()
        cls.agent_src = _agent_source()

    def test_production_scorer_names_resolved(self):
        # Guard the resolver itself: if ast parsing drifts, this fails loudly
        # rather than letting the cross-check pass vacuously.
        for expected in ("safety", "retrieval_groundedness", "no_raw_text_leak"):
            self.assertIn(expected, self.prod_scorers)

    def test_every_annotation_alert_targets_a_registered_scorer(self):
        named = {}
        for key, a in self.alerts.items():
            for scorer_name in re.findall(
                r"a\.(?:assessment_)?name\s*=\s*'([^']+)'", a["query_text"]
            ):
                named.setdefault(key, []).append(scorer_name)
                self.assertIn(
                    scorer_name,
                    self.prod_scorers,
                    f"{key} alerts on scorer {scorer_name!r}, which is not in "
                    "production_schedule() — it can never fire",
                )
        # Not vacuous: each assessment alert names exactly its one scorer.
        self.assertEqual(
            named, {key: [name] for key, name in ASSESSMENT_ALERTS.items()}
        )

    def test_every_metadata_alert_key_is_written_by_agent_code(self):
        for key, a in self.alerts.items():
            for meta_key in re.findall(
                r"trace_metadata:\['([^']+)'\]", a["query_text"]
            ):
                self.assertIn(
                    f'"{meta_key}"',
                    self.agent_src,
                    f"{key} alerts on metadata key {meta_key!r}, which no agent "
                    "code writes — it can never fire",
                )

    def test_new_safety_controls_are_alerted(self):
        wanted = {
            "lakercm_alert_scaffolding_leak",
            "lakercm_alert_policy_citation_fail",
            "lakercm_alert_injection_signal",
        }
        self.assertEqual(wanted - set(self.alerts), set())


if __name__ == "__main__":
    unittest.main()
