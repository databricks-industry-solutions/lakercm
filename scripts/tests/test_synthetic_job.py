"""The daily synthetic-documents job: schedule, mix, ingest and the cap.

bundles/jobs/resources/synthetic_data_jobs.yml runs
synthetic_data/generate_documents.py once a day, then lakercm-documents-refresh
on what it wrote. Pinned here:

  * the schedule is daily and follows schedule_pause_status (PAUSED on dev,
    UNPAUSED on prod), like every other cost-gating cron;
  * the job passes no review_share, mix or seed, so the generator's defaults
    apply: docgen.DEFAULT_MIX and docgen.DEFAULT_REVIEW_SHARE, and a new
    time-based seed per run. The notebook and build_scenarios both take the
    share from docgen rather than from a copy;
  * a sample of default batches keeps the review share within its variance;
  * the last task is a run_job_task on lakercm-documents-refresh, by resource
    key in the same bundle, ALL_DONE after generation;
  * the cap counts synthetic documents by file name across the manifest, the
    input volume and the archive, and trims a run before any scenario is built;
  * a volume the cap can't list, even a missing one, stops the run before it
    samples or writes anything (the notebook is executed up to that point with
    stand-ins for the Databricks runtime);
  * the cap reads whichever of file_path and document_path the manifest has:
    prod's, created empty by create_semantic_layer, has document_path only;
  * a failed generate emails notifications_email even when ALL_DONE ingest
    succeeds and the run ends SUCCESS_WITH_FAILURES;
  * the synthetic EHR: ehr_generate is the first task,
    generate runs ALL_DONE after it, it has its own failure alert, dev sets
    ehr_cap off, its parameters use no lookup: variable, it declares no count or
    review_share widget, and the ehr_input volume it lands in is the
    foundation bundle's.

Run from the repo root:
    python3 -m unittest scripts.tests.test_synthetic_job
"""

from __future__ import annotations

import ast
import importlib.util
import inspect
import math
import re
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

try:
    import yaml
except ImportError as e:  # pragma: no cover - environment-dependent
    raise unittest.SkipTest(f"PyYAML not installed: {e}") from e

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "scripts"))
sys.path.insert(0, str(REPO / "synthetic_data"))

import corpus  # noqa: E402
import docgen  # noqa: E402

JOBS_BUNDLE = REPO / "bundles" / "jobs"
SYNTHETIC_JOBS = JOBS_BUNDLE / "resources" / "synthetic_data_jobs.yml"
EVAL_JOBS = JOBS_BUNDLE / "resources" / "eval_jobs.yml"
SHARED_TARGETS = REPO / "bundles" / "_shared" / "targets.yml"
SHARED_VARIABLES = REPO / "bundles" / "_shared" / "variables.yml"
NOTEBOOK = REPO / "synthetic_data" / "generate_documents.py"
SEMANTIC_LAYER = REPO / "scripts" / "create_semantic_layer.py"

JOB = "lakercm_generate_synthetic_documents"
REFRESH_JOB = "lakercm_documents_refresh"

_HAVE_FAKER = importlib.util.find_spec("faker") is not None


def _load(path: Path) -> dict:
    return yaml.safe_load(path.read_text())


def _job() -> dict:
    return _load(SYNTHETIC_JOBS)["resources"]["jobs"][JOB]


def _task(key: str) -> dict:
    return next(t for t in _job()["tasks"] if t["task_key"] == key)


class TestSchedule(unittest.TestCase):
    def test_runs_daily(self):
        cron = _job()["schedule"]["quartz_cron_expression"].split()
        # sec min hour day-of-month month day-of-week: one fixed time, every day.
        self.assertEqual(len(cron), 6, cron)
        sec, minute, hour, dom, month, dow = cron
        for field in (sec, minute, hour):
            self.assertTrue(field.isdigit(), cron)
        self.assertIn(dom, {"*", "?"})
        self.assertEqual(month, "*")
        self.assertIn(dow, {"*", "?"})
        self.assertNotEqual((dom, dow), ("*", "*"), "quartz needs one '?'")

    def test_at_six_new_york_time(self):
        schedule = _job()["schedule"]
        self.assertEqual(schedule["quartz_cron_expression"], "0 0 6 * * ?")
        self.assertEqual(schedule["timezone_id"], "America/New_York")

    def test_pause_status_follows_the_cost_gating_convention(self):
        self.assertEqual(
            _job()["schedule"]["pause_status"], "${var.schedule_pause_status}"
        )
        self.assertEqual(
            _load(SHARED_TARGETS)["targets"]["dev"]["variables"][
                "schedule_pause_status"
            ],
            "PAUSED",
        )
        self.assertEqual(
            _load(SHARED_VARIABLES)["variables"]["schedule_pause_status"]["default"],
            "UNPAUSED",
        )
        self.assertNotIn(
            "schedule_pause_status",
            _load(SHARED_TARGETS)["targets"]["prod"].get("variables", {}),
        )

    def test_one_run_at_a_time(self):
        self.assertEqual(_job()["max_concurrent_runs"], 1)


class TestTheGeneratorsOwnMix(unittest.TestCase):
    def test_the_job_passes_no_count_mix_share_or_seed(self):
        params = _task("generate")["notebook_task"]["base_parameters"]
        for name in ("count", "review_share", "mix", "seed", "pipeline_id"):
            with self.subTest(param=name):
                self.assertNotIn(name, params)

    def test_the_notebook_defaults_are_twenty_and_blank(self):
        widgets = _widget_defaults(NOTEBOOK.read_text())
        self.assertEqual(widgets["count"], "20")
        self.assertEqual(widgets["review_share"], "")
        self.assertEqual(widgets["cap"], "")
        # The e2e's notebook_params override these by name.
        for name in ("count", "review_share"):
            self.assertIn(name, widgets)

    def test_build_scenarios_defaults_to_the_constant(self):
        default = (
            inspect.signature(docgen.build_scenarios).parameters["review_share"].default
        )
        self.assertIs(default, docgen.DEFAULT_REVIEW_SHARE)
        self.assertEqual(docgen.DEFAULT_REVIEW_SHARE, 0.3)
        self.assertIsNone(
            inspect.signature(docgen.build_scenarios).parameters["mix"].default
        )

    def test_the_notebook_takes_the_share_from_docgen(self):
        source = NOTEBOOK.read_text()
        self.assertIn("docgen.DEFAULT_REVIEW_SHARE", source)
        # No copied number: neither the widget default nor the fallback.
        self.assertNotRegex(source, r"\b0\.3\b")
        widgets = _widget_defaults(source)
        self.assertEqual(widgets["review_share"], "")
        self.assertEqual(widgets["seed"], "")
        self.assertNotIn("mix=", _call_source(source, "build_scenarios"))

    def test_a_blank_seed_is_a_new_time_based_batch(self):
        self.assertIn('seed = int(arg("seed") or time.time())', NOTEBOOK.read_text())

    @unittest.skipUnless(_HAVE_FAKER, "faker not installed")
    def test_default_batches_keep_the_review_share_within_variance(self):
        # Twelve daily-sized batches and one large one, all with the defaults.
        # Each batch's planted-problem count must sit inside 3 sigma of the
        # binomial, and the pooled share close to DEFAULT_REVIEW_SHARE.
        p = docgen.DEFAULT_REVIEW_SHARE
        total = held = 0
        for seed, n in [(1_790_000_000 + 86_400 * d, 20) for d in range(12)] + [
            (1_790_000_000 - 1, 1000)
        ]:
            docs = docgen.build_scenarios(n, seed=seed)
            k = sum(1 for s in docs if s.difficulty == "review")
            sigma = math.sqrt(n * p * (1 - p))
            with self.subTest(seed=seed, n=n, held=k):
                self.assertLessEqual(abs(k - n * p), 3 * sigma + 1)
                self.assertEqual(
                    k, sum(1 for s in docs if s.quirks), "review means a quirk"
                )
            total, held = total + n, held + k
        pooled_sigma = math.sqrt(p * (1 - p) / total)
        self.assertLessEqual(abs(held / total - p), 3 * pooled_sigma)

    @unittest.skipUnless(_HAVE_FAKER, "faker not installed")
    def test_default_batches_draw_every_type_in_the_mix(self):
        docs = docgen.build_scenarios(600, seed=11)
        types = {s.doc_type for s in docs}
        self.assertEqual(types, set(docgen.DEFAULT_MIX))


class TestIngestTask(unittest.TestCase):
    def test_generate_follows_the_ehr_and_ingest_runs_all_done_after_it(self):
        # ehr_generate, then ehr_refresh, then generate, then
        # ingest, each ALL_DONE after the one before.
        tasks = _job()["tasks"]
        self.assertEqual(
            [t["task_key"] for t in tasks],
            ["ehr_generate", "ehr_refresh", "generate", "ingest", "destination_probe"],
        )
        refresh = _task("ehr_refresh")
        self.assertEqual(refresh["depends_on"], [{"task_key": "ehr_generate"}])
        self.assertEqual(refresh["run_if"], "ALL_DONE")
        generate = _task("generate")
        self.assertEqual(generate["depends_on"], [{"task_key": "ehr_refresh"}])
        self.assertEqual(generate["run_if"], "ALL_DONE")
        ingest = _task("ingest")
        self.assertEqual(ingest["depends_on"], [{"task_key": "generate"}])
        self.assertEqual(ingest["run_if"], "ALL_DONE")

    def test_ingest_runs_the_documents_refresh_job_by_resource_key(self):
        run_job = _task("ingest")["run_job_task"]
        self.assertEqual(run_job["job_id"], f"${{resources.jobs.{REFRESH_JOB}.id}}")
        # trigger_source is the job parameter on lakercm-documents-refresh.
        self.assertEqual(run_job["job_parameters"], {"trigger_source": "generator"})
        self.assertEqual(set(run_job), {"job_id", "job_parameters"})

    def test_the_referenced_job_is_in_the_same_bundle(self):
        includes = _load(JOBS_BUNDLE / "databricks.yml")["include"]
        self.assertIn("resources/*.yml", includes)
        self.assertIn(REFRESH_JOB, _load(EVAL_JOBS)["resources"]["jobs"])

    def test_the_notebook_never_starts_the_pipeline_itself(self):
        # The ingest task owns ingestion. The pipeline_id widget stays so an old
        # caller's parameters parse, and is ignored with a log line.
        source = NOTEBOOK.read_text()
        for gone in ("start_update", "get_update", "refresh_forward_sync"):
            with self.subTest(call=gone):
                self.assertNotIn(gone, source)
        self.assertIn("pipeline_id", _widget_defaults(source))
        self.assertIn("is ignored", source)


class TestCorpusCount(unittest.TestCase):
    def test_counts_synthetic_names_from_every_path_shape(self):
        names = corpus.synthetic_names(
            [
                "/Volumes/c/s/documents_input/synthetic-1795228115-0001-referral.pdf",
                "dbfs:/Volumes/c/s/documents_input/synthetic-1795228115-0002-denial.pdf",
                "synthetic-1795228115-0003-lab-results.pdf",
                "/Volumes/c/s/documents_input/upload-3f2a-claim.pdf",
                "",
                None,
            ]
        )
        self.assertEqual(
            names,
            {
                "synthetic-1795228115-0001-referral.pdf",
                "synthetic-1795228115-0002-denial.pdf",
                "synthetic-1795228115-0003-lab-results.pdf",
            },
        )

    def test_the_union_counts_each_document_once(self):
        manifest = [
            "/Volumes/c/s/documents_input/synthetic-1-0001-referral.pdf",
            "/Volumes/c/s/documents_input/synthetic-1-0002-denial.pdf",  # archived
        ]
        staged = ["synthetic-1-0001-referral.pdf", "synthetic-1-0003-denial.pdf"]
        archived = ["synthetic-1-0002-denial.pdf", "synthetic-0-0009-referral.pdf"]
        existing = (
            corpus.synthetic_names(manifest)
            | corpus.synthetic_names(staged)
            | corpus.synthetic_names(archived)
        )
        self.assertEqual(len(existing), 4)

    def test_the_prefix_is_what_the_generator_writes(self):
        default_prefix = (
            inspect.signature(docgen.build_scenarios).parameters["id_prefix"].default
        )
        self.assertEqual(corpus.SYNTHETIC_PREFIX, f"{default_prefix}-")

    @unittest.skipUnless(_HAVE_FAKER, "faker not installed")
    def test_every_generated_file_name_is_counted(self):
        docs = docgen.build_scenarios(30, seed=5)
        names = [docgen.file_name(s) for s in docs]
        self.assertEqual(corpus.synthetic_names(names), set(names))
        self.assertEqual(len(set(names)), 30)

    def test_parse_cap(self):
        self.assertIsNone(corpus.parse_cap(""))
        self.assertIsNone(corpus.parse_cap("  "))
        self.assertIsNone(corpus.parse_cap(None))
        self.assertIsNone(corpus.parse_cap("off"))
        self.assertIsNone(corpus.parse_cap(" OFF "))
        self.assertEqual(corpus.parse_cap("5000"), 5000)
        self.assertEqual(corpus.parse_cap("0"), 0)
        with self.assertRaises(ValueError):
            corpus.parse_cap("-1")
        with self.assertRaises(ValueError):
            corpus.parse_cap("lots")

    def test_admitted(self):
        self.assertEqual(corpus.admitted(20, 10_000, None), 20)
        self.assertEqual(corpus.admitted(20, 100, 5000), 20)
        self.assertEqual(corpus.admitted(20, 4990, 5000), 10)
        self.assertEqual(corpus.admitted(20, 5000, 5000), 0)
        self.assertEqual(corpus.admitted(20, 6000, 5000), 0)


class TestCapPlan(unittest.TestCase):
    def test_no_cap_counts_nothing(self):
        def boom():
            raise AssertionError("counted with no cap")

        self.assertEqual(corpus.plan(20, None, boom), (20, None))

    def test_trims_below_the_cap(self):
        self.assertEqual(corpus.plan(20, 3000, lambda: 2990), (10, 2990))
        self.assertEqual(corpus.plan(20, 3000, lambda: 12), (20, 12))

    def test_zero_at_or_over_the_cap(self):
        self.assertEqual(corpus.plan(20, 3000, lambda: 3000), (0, 3000))
        self.assertEqual(corpus.plan(20, 3000, lambda: 3500), (0, 3500))
        self.assertEqual(corpus.plan(20, 0, lambda: 0), (0, 0))

    def test_fails_closed_when_counting_fails(self):
        def manifest_unreadable():
            raise RuntimeError("TABLE_OR_VIEW_NOT_FOUND / permission denied")

        with self.assertRaises(RuntimeError):
            corpus.plan(20, 3000, manifest_unreadable)

    def test_every_listing_error_propagates_a_missing_folder_included(self):
        # The foundation bundle provisions both volumes, so a root that can't
        # be listed is misconfigured, not empty.
        def denied(path):
            raise PermissionError(path)

        def missing(path):
            raise FileNotFoundError(path)

        for listdir, error in ((denied, PermissionError), (missing, FileNotFoundError)):
            with self.subTest(error=error.__name__):
                with self.assertRaises(error):
                    corpus.listed(listdir, "/Volumes/c/s/documents_archive/")
        self.assertEqual(
            corpus.listed(lambda _path: iter(["synthetic-1-0001-referral.pdf"]), "x"),
            ["synthetic-1-0001-referral.pdf"],
        )

    def test_a_missing_volume_fails_the_plan_closed(self):
        def missing(path):
            raise FileNotFoundError(path)

        def count_existing():
            return corpus.existing_count(
                [], corpus.listed(missing, "/Volumes/c/s/documents_archive/")
            )

        with self.assertRaises(FileNotFoundError):
            corpus.plan(20, 3000, count_existing)

    def test_existing_count_unions_every_source(self):
        self.assertEqual(
            corpus.existing_count(
                ["/Volumes/c/s/documents_input/synthetic-1-0001-referral.pdf"],
                ["synthetic-1-0001-referral.pdf", "synthetic-1-0002-denial.pdf"],
                ["synthetic-1-0003-denial.pdf", "upload-9-claim.pdf"],
            ),
            3,
        )
        self.assertEqual(corpus.existing_count([]), 0)


class TestTheManifestsPathColumns(unittest.TestCase):
    def test_reads_whichever_path_columns_the_manifest_has(self):
        self.assertEqual(corpus.manifest_path_columns(PROD_MANIFEST), ["document_path"])
        self.assertEqual(
            corpus.manifest_path_columns(EVOLVED_MANIFEST),
            ["file_path", "document_path"],
        )
        self.assertEqual(corpus.manifest_path_columns(["file_path"]), ["file_path"])
        for columns in ((), ("doc_id", "quirks", "archived_at")):
            with self.subTest(columns=columns):
                with self.assertRaises(ValueError):
                    corpus.manifest_path_columns(columns)

    def test_the_bootstrap_ddl_has_a_path_column(self):
        # The table create_semantic_layer._ensure_manifest creates on a new
        # environment (prod's, and staging's to come), read from its source.
        columns = _bootstrap_manifest_columns()
        self.assertNotIn("file_path", columns)
        self.assertEqual(corpus.manifest_path_columns(columns), ["document_path"])

    def test_a_row_counts_once_by_either_column(self):
        rows = [
            {
                "file_path": "/Volumes/c/s/i/synthetic-1-0001-a.pdf",
                "document_path": None,
            },
            {
                "file_path": None,
                "document_path": "dbfs:/Volumes/c/s/i/synthetic-1-0002-a.pdf",
            },
            {
                "file_path": "/Volumes/c/s/i/synthetic-1-0003-a.pdf",
                "document_path": "dbfs:/Volumes/c/s/i/synthetic-1-0003-a.pdf",
            },
            {"file_path": None, "document_path": None},
        ]
        paths = corpus.manifest_paths(rows, ["file_path", "document_path"])
        self.assertEqual(len(paths), 8)
        self.assertEqual(corpus.existing_count(paths), 3)
        self.assertEqual(corpus.manifest_paths([], ["document_path"]), [])

    def test_the_generators_rows_append_to_the_bootstrap_manifest(self):
        # _flush appends manifest_row dicts as all-STRING columns with
        # mergeSchema. On the bootstrap table every shared column is STRING,
        # and its only other column, archived_at (TIMESTAMP), is one the
        # generator never writes; mergeSchema adds file_path and the rest.
        keys = _manifest_row_keys()
        for column in corpus.MANIFEST_PATH_COLUMNS:
            with self.subTest(fills=column):
                self.assertIn(column, keys)
        ddl = SEMANTIC_LAYER.read_text()
        self.assertIn('f"{c} STRING" for c in MANIFEST_SCORING_COLUMNS', ddl)
        self.assertIn('f", {MANIFEST_ARCHIVED_COLUMN} TIMESTAMP"', ddl)
        archived = _module_constant(SEMANTIC_LAYER, "MANIFEST_ARCHIVED_COLUMN")
        self.assertNotIn(archived, keys)
        flush = _function_source(NOTEBOOK, "_flush")
        self.assertIn("StructField(f, StringType())", flush)
        self.assertIn('.option("mergeSchema", "true")', flush)
        self.assertIn('write.mode("append")', flush)


class TestCapPerTarget(unittest.TestCase):
    def setUp(self):
        self.bundle = _load(SYNTHETIC_JOBS)

    def test_the_job_passes_the_cap_and_the_archive(self):
        params = _task("generate")["notebook_task"]["base_parameters"]
        self.assertEqual(params["cap"], "${var.synthetic_cap}")
        self.assertEqual(
            params["archive_path"],
            "/Volumes/${var.catalog}/${var.lakercm_schema}/"
            "${var.documents_archive_volume_name}/",
        )

    def test_three_thousand_everywhere_but_dev(self):
        self.assertEqual(self.bundle["variables"]["synthetic_cap"]["default"], "3000")
        self.assertEqual(corpus.parse_cap("3000"), 3000)
        targets = self.bundle["targets"]
        self.assertEqual(set(targets), {"dev"})
        # ehr_cap is the EHR's own cap, off on dev too (TestEhrGenerateTask).
        self.assertEqual(
            targets["dev"]["variables"], {"synthetic_cap": "off", "ehr_cap": "off"}
        )
        self.assertIsNone(
            corpus.parse_cap(targets["dev"]["variables"]["synthetic_cap"])
        )

    def test_the_variable_is_declared_once(self):
        # Declared here, beside the only job that reads it, and nowhere shared.
        self.assertNotIn("synthetic_cap", _load(SHARED_VARIABLES)["variables"])


class TestTheNotebookAppliesTheCap(unittest.TestCase):
    def setUp(self):
        self.source = NOTEBOOK.read_text()

    def _module_stmt(self, needle: str) -> int:
        """Index of the first top-level statement whose source has *needle*."""
        body = ast.parse(self.source).body
        return next(i for i, s in enumerate(body) if needle in ast.unparse(s))

    def test_the_cap_trims_count_before_any_scenario_is_built(self):
        plan = self._module_stmt("corpus.plan(")
        trim = self._module_stmt("count = allowed")
        build = self._module_stmt("docgen.build_scenarios(")
        self.assertLess(plan, trim)
        self.assertLess(trim, build)
        self.assertIn("_count_existing", ast.unparse(ast.parse(self.source).body[plan]))

    def test_it_counts_the_manifest_input_and_archive(self):
        tree = ast.parse(self.source)
        count = next(
            n
            for n in ast.walk(tree)
            if isinstance(n, ast.FunctionDef) and n.name == "_count_existing"
        )
        block = ast.unparse(count)
        for needle in (
            "spark.table(manifest_table)",
            "corpus.listed(os.listdir, output_path)",
            "corpus.listed(os.listdir, archive_path)",
            "corpus.existing_count(",
        ):
            with self.subTest(source=needle):
                self.assertIn(needle, block)
        # Every manifest row, archived ones included: no archived_at filter.
        self.assertNotIn("archived_at", block)
        # No try/except of its own: an error fails the run closed (corpus.plan).
        self.assertFalse([n for n in ast.walk(count) if isinstance(n, ast.Try)])

    def test_a_reached_cap_exits_cleanly_without_generating(self):
        body = ast.parse(self.source).body
        at_cap = body[self._module_stmt("if not allowed:")]
        self.assertIsInstance(at_cap, ast.If)
        block = ast.unparse(at_cap)
        self.assertIn("dbutils.notebook.exit(", block)
        self.assertIn("key='generated', value=0", block)
        self.assertLess(
            self._module_stmt("if not allowed:"),
            self._module_stmt("docgen.build_scenarios("),
        )

    def test_task_values_report_the_cap(self):
        for key in ("cap", "existing", "cap_reached", "generated"):
            with self.subTest(key=key):
                self.assertIn(f'dbutils.jobs.taskValues.set(key="{key}"', self.source)

    def test_pending_rows_flush_in_a_finally(self):
        body = ast.parse(self.source).body
        loop = body[self._module_stmt("ThreadPoolExecutor(max_workers=workers)")]
        self.assertIsInstance(loop, ast.Try)
        self.assertEqual([ast.unparse(s) for s in loop.finalbody], ["_flush(pending)"])
        # And no second, unguarded flush after it.
        flushes = [
            i
            for i, s in enumerate(body)
            if isinstance(s, ast.Expr) and ast.unparse(s) == "_flush(pending)"
        ]
        self.assertEqual(flushes, [])

    def test_the_archive_default_is_the_bundles_archive_volume(self):
        variables = _load(SHARED_VARIABLES)["variables"]
        self.assertEqual(
            variables["documents_archive_volume_name"]["default"], "documents_archive"
        )
        self.assertIn('f"/Volumes/{catalog}/{schema}/documents_archive/"', self.source)


class _NotebookExit(Exception):
    """dbutils.notebook.exit, which stops the notebook as the runtime does."""


class _Sampled(Exception):
    """Raised by the stubbed build_scenarios: the run got as far as sampling."""


class _FakeDbutils:
    def __init__(self, params: dict[str, str]):
        self._params, self._defaults = params, {}
        self.task_values: dict[str, object] = {}
        self.widgets = types.SimpleNamespace(text=self._text, get=self._get)
        self.jobs = types.SimpleNamespace(
            taskValues=types.SimpleNamespace(set=self._set_task_value)
        )
        self.notebook = types.SimpleNamespace(exit=self._exit)

    def _text(self, name, default, _label):
        self._defaults[name] = default

    def _get(self, name):
        return self._params.get(name, self._defaults[name])

    def _set_task_value(self, key, value):
        self.task_values[key] = value

    def _exit(self, value):
        raise _NotebookExit(value)


class _UnresolvedColumn(Exception):
    """Spark's AnalysisException [UNRESOLVED_COLUMN]."""


class _Row(dict):
    """A pyspark Row's two kinds of access: row["name"] and row.name."""

    def __getattr__(self, name):
        try:
            return self[name]
        except KeyError:
            raise AttributeError(name) from None


class _FakeFrame:
    def __init__(self, columns: tuple[str, ...], rows: list[dict]):
        self.columns, self._rows = list(columns), rows

    def select(self, *columns):
        unresolved = [c for c in columns if c not in self.columns]
        if unresolved:
            raise _UnresolvedColumn(f"[UNRESOLVED_COLUMN] {unresolved}")
        return _FakeFrame(columns, [{c: r.get(c) for c in columns} for r in self._rows])

    def collect(self):
        return [_Row(r) for r in self._rows]


class _FakeSpark:
    """A manifest table with *columns* (None: no table) and *rows*; writes fail."""

    def __init__(self, columns: tuple[str, ...] | None, rows: list[dict]):
        self._columns, self._rows = columns, rows
        self.catalog = types.SimpleNamespace(
            tableExists=lambda _name: columns is not None
        )
        self.writes: list[tuple] = []

    def table(self, _name):
        return _FakeFrame(self._columns, self._rows)

    def createDataFrame(self, *args, **_kwargs):  # noqa: N802 - Spark's name
        self.writes.append(args)
        raise AssertionError("the run wrote manifest rows")


# Prod's manifest as qa found it (691, DESCRIBE): create_semantic_layer made it
# empty, before any generator append, so it has document_path and no file_path.
PROD_MANIFEST = ("document_path", "doc_id", "quirks", "expected_fix", "archived_at")
# After a generator append (mergeSchema adds file_path and the rest).
EVOLVED_MANIFEST = PROD_MANIFEST + ("file_path", "doc_type", "model")


def _run_notebook(
    params: dict[str, str],
    rows: list[dict] = (),
    columns: tuple[str, ...] | None = EVOLVED_MANIFEST,
) -> types.SimpleNamespace:
    """Execute generate_documents.py with the Databricks runtime stubbed.

    The manifest table has *columns* (None: there is none) and *rows*.
    build_scenarios raises _Sampled, so a run stops at sampling at the latest;
    the model is never called and nothing is rendered. Returns the stubs and
    the exception that ended the run.
    """
    dbutils, spark = _FakeDbutils(params), _FakeSpark(columns, list(rows))
    sdk = types.ModuleType("databricks.sdk")
    sdk.WorkspaceClient = lambda: object()
    package = types.ModuleType("databricks")
    package.sdk = sdk
    build = mock.Mock(side_effect=_Sampled)
    code = compile(NOTEBOOK.read_text(), str(NOTEBOOK), "exec")
    namespace = {"__name__": "__main__", "dbutils": dbutils, "spark": spark}
    error = None
    with (
        mock.patch.dict(sys.modules, {"databricks": package, "databricks.sdk": sdk}),
        mock.patch.object(sys, "path", list(sys.path)),
        mock.patch.object(docgen, "build_scenarios", build),
        mock.patch.object(
            docgen, "generate_narrative", side_effect=AssertionError("model called")
        ),
    ):
        try:
            exec(code, namespace)  # noqa: S102 - the repo's own notebook
        except Exception as exc:  # noqa: BLE001 - returned for the test to check
            error = exc
    return types.SimpleNamespace(
        error=error, build_scenarios=build, dbutils=dbutils, spark=spark
    )


class _NotebookRunCase(unittest.TestCase):
    """The notebook itself, run up to sampling against real temp folders."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def _volumes(self, name: str, *, input_exists: bool, archive_exists: bool):
        base = self.root / name
        base.mkdir()
        input_dir, archive = base / "documents_input", base / "documents_archive"
        if input_exists:
            input_dir.mkdir()
            (input_dir / "synthetic-1-0001-referral.pdf").write_bytes(b"%PDF-1.4")
        if archive_exists:
            archive.mkdir()
            (archive / "synthetic-1-0002-denial.pdf").write_bytes(b"%PDF-1.4")
        return input_dir, archive

    def _params(self, input_dir: Path, archive: Path, cap: str) -> dict[str, str]:
        return {
            "catalog": "c",
            "schema": "s",
            "cap": cap,
            "output_path": f"{input_dir}/",
            "archive_path": f"{archive}/",
            "seed": "7",
        }

    def _tree(self) -> list[str]:
        return sorted(str(p.relative_to(self.root)) for p in self.root.rglob("*"))

    def assertStoppedBeforeSampling(self, run, error: type[Exception]):  # noqa: N802
        self.assertIsInstance(run.error, error)
        run.build_scenarios.assert_not_called()
        self.assertEqual(run.spark.writes, [])
        # Stopped before reporting a count.
        self.assertEqual(run.dbutils.task_values, {})


class TestAVolumeTheCapCantListStopsTheRun(_NotebookRunCase):
    def test_with_both_volumes_listed_the_run_samples_its_trimmed_count(self):
        # The control: the harness does reach sampling, so the stops below are
        # the cap's doing. Manifest, input and archive hold 3 distinct names.
        input_dir, archive = self._volumes("ok", input_exists=True, archive_exists=True)
        name = "synthetic-1-0003-lab-results.pdf"
        run = _run_notebook(
            self._params(input_dir, archive, cap="5"),
            rows=[
                {
                    "file_path": f"{input_dir}/{name}",
                    "document_path": f"dbfs:{input_dir}/{name}",
                }
            ],
        )
        self.assertIsInstance(run.error, _Sampled)
        run.build_scenarios.assert_called_once()
        self.assertEqual(run.build_scenarios.call_args.args, (2,))
        self.assertEqual(
            run.dbutils.task_values, {"cap": 5, "existing": 3, "cap_reached": False}
        )

    def test_a_missing_volume_stops_before_sampling_or_writing(self):
        for missing in ("input", "archive"):
            with self.subTest(missing=missing):
                input_dir, archive = self._volumes(
                    missing,
                    input_exists=missing != "input",
                    archive_exists=missing != "archive",
                )
                before = self._tree()
                run = _run_notebook(self._params(input_dir, archive, cap="3000"))
                self.assertStoppedBeforeSampling(run, FileNotFoundError)
                gone = input_dir if missing == "input" else archive
                self.assertEqual(run.error.filename, f"{gone}/")
                # And created no folder or file.
                self.assertEqual(self._tree(), before)
                self.assertFalse(gone.exists())

    def test_with_the_cap_off_nothing_is_listed(self):
        # dev: no cap, so no count, and missing folders don't matter here.
        input_dir, archive = self._volumes(
            "off", input_exists=False, archive_exists=False
        )
        run = _run_notebook(self._params(input_dir, archive, cap="off"))
        self.assertIsInstance(run.error, _Sampled)
        self.assertEqual(run.build_scenarios.call_args.args, (20,))
        self.assertEqual(run.dbutils.task_values["existing"], None)


class TestTheCapReadsTheManifestsPathColumns(_NotebookRunCase):
    """Prod's manifest has document_path only; the generator's adds file_path.

    The volumes hold synthetic-1-0001 (input) and synthetic-1-0002 (archive)
    in every case here, so the manifest's own count is existing minus 2.
    """

    def _run(self, name: str, rows: list[dict], columns, cap: str = "3000"):
        input_dir, archive = self._volumes(name, input_exists=True, archive_exists=True)
        return _run_notebook(self._params(input_dir, archive, cap), rows, columns)

    def _doc(self, n: int) -> str:
        return f"dbfs:{self.root}/x/documents_input/synthetic-1-{n:04d}-referral.pdf"

    def _file(self, n: int) -> str:
        return f"{self.root}/x/documents_input/synthetic-1-{n:04d}-referral.pdf"

    def test_prods_empty_five_column_manifest(self):
        run = self._run("prod-empty", [], PROD_MANIFEST)
        self.assertIsInstance(run.error, _Sampled)
        self.assertEqual(run.dbutils.task_values["existing"], 2)
        self.assertEqual(run.build_scenarios.call_args.args, (20,))

    def test_prods_five_column_manifest_with_rows(self):
        rows = [{"document_path": self._doc(n), "doc_id": str(n)} for n in (3, 4, 5)]
        rows.append({"document_path": None, "doc_id": "no path"})
        run = self._run("prod-rows", rows, PROD_MANIFEST, cap="6")
        self.assertIsInstance(run.error, _Sampled)
        self.assertEqual(run.dbutils.task_values["existing"], 5)
        self.assertEqual(run.build_scenarios.call_args.args, (1,))

    def test_an_evolved_manifest_counts_a_row_by_either_column(self):
        rows = [
            {"file_path": self._file(3), "document_path": None},  # file_path only
            {"file_path": None, "document_path": self._doc(4)},  # document_path only
            {"file_path": self._file(5), "document_path": self._doc(5)},  # both: once
            {"file_path": self._file(1), "document_path": None},  # also on the volume
            {"file_path": None, "document_path": None},
        ]
        run = self._run("evolved", rows, EVOLVED_MANIFEST)
        self.assertIsInstance(run.error, _Sampled)
        self.assertEqual(run.dbutils.task_values["existing"], 5)

    def test_no_manifest_table_counts_the_volumes_alone(self):
        run = self._run("none", [], None)
        self.assertIsInstance(run.error, _Sampled)
        self.assertEqual(run.dbutils.task_values["existing"], 2)

    def test_a_manifest_without_a_path_column_stops_the_run(self):
        run = self._run("no-path", [{"doc_id": "1"}], ("doc_id", "quirks"))
        self.assertStoppedBeforeSampling(run, ValueError)
        self.assertIn("file_path, document_path", str(run.error))

    def test_a_manifest_that_cant_be_read_stops_the_run(self):
        with mock.patch.object(
            _FakeFrame, "collect", side_effect=PermissionError("SELECT denied")
        ):
            run = self._run("denied", [], PROD_MANIFEST)
        self.assertStoppedBeforeSampling(run, PermissionError)


def _run_result(job: dict, failed: set[str]) -> str:
    """A finished run's result, by the Lakeflow Jobs rule: the leaf tasks decide.

    A task that failed while every leaf succeeded (here, through ALL_DONE)
    leaves the run SUCCESS_WITH_FAILURES, which job-level on_failure doesn't
    alert on (https://docs.databricks.com/aws/en/jobs/notifications).
    """
    parents = {d["task_key"] for t in job["tasks"] for d in t.get("depends_on", [])}
    leaves = {t["task_key"] for t in job["tasks"]} - parents
    if failed & leaves:
        return "FAILED"
    return "SUCCESS_WITH_FAILURES" if failed else "SUCCESS"


def _failure_emails(job: dict, failed: set[str]) -> set[str]:
    """Who the job's own settings email when the tasks in *failed* fail."""
    to = set()
    if _run_result(job, failed) == "FAILED":
        to |= set(job.get("email_notifications", {}).get("on_failure", []))
    for task in job["tasks"]:
        if task["task_key"] in failed:
            to |= set(task.get("email_notifications", {}).get("on_failure", []))
    return to


class TestFailureAlerts(unittest.TestCase):
    RECIPIENT = "${var.notifications_email}"

    def test_generate_has_its_own_failure_alert(self):
        self.assertEqual(
            _task("generate")["email_notifications"], {"on_failure": [self.RECIPIENT]}
        )

    def test_the_job_level_alert_stays(self):
        self.assertEqual(
            _job()["email_notifications"], {"on_failure": [self.RECIPIENT]}
        )
        self.assertNotIn("email_notifications", _task("ingest"))

    def test_a_generate_failure_under_all_done_is_not_a_failed_run(self):
        self.assertEqual(_task("ingest")["run_if"], "ALL_DONE")
        self.assertEqual(_run_result(_job(), {"generate"}), "SUCCESS_WITH_FAILURES")
        self.assertEqual(_run_result(_job(), {"ingest"}), "FAILED")

    def test_every_failure_emails_the_recipient(self):
        job = _job()
        for failed in (
            {"ehr_generate"},
            {"generate"},
            {"ingest"},
            {"generate", "ingest"},
            {"destination_probe"},
        ):
            with self.subTest(failed=sorted(failed)):
                self.assertEqual(_failure_emails(job, failed), {self.RECIPIENT})
        self.assertEqual(_failure_emails(job, set()), set())

    def test_without_the_task_alert_a_generate_failure_is_silent(self):
        # The gap this alert closes, shown on the same job minus that alert.
        job = _job()
        for task in job["tasks"]:
            task.pop("email_notifications", None)
        self.assertEqual(_failure_emails(job, {"generate"}), set())


EHR_NOTEBOOK = REPO / "synthetic_data" / "generate_ehr.py"
FOUNDATION = REPO / "bundles" / "foundation" / "resources" / "infrastructure.yml"


class TestEhrGenerateTask(unittest.TestCase):
    """The synthetic EHR's task in this job."""

    RECIPIENT = "${var.notifications_email}"
    PARAMS = {
        "catalog": "${var.catalog}",
        "schema": "${var.lakercm_schema}",
        "output_path": "${var.ehr_input_volume_path}fhir/",
        "population": "${var.ehr_population}",
        "population_seed": "${var.ehr_population_seed}",
        "encounters": "${var.ehr_daily_encounters}",
        "new_patients": "${var.ehr_daily_new_patients}",
        "cap": "${var.ehr_cap}",
    }

    def test_it_is_first_and_depends_on_nothing(self):
        task = _job()["tasks"][0]
        self.assertEqual(task["task_key"], "ehr_generate")
        self.assertNotIn("depends_on", task)
        self.assertNotIn("run_if", task)

    def test_it_runs_the_ehr_notebook_with_exactly_these_parameters(self):
        notebook = _task("ehr_generate")["notebook_task"]
        path = (SYNTHETIC_JOBS.parent / notebook["notebook_path"]).resolve()
        self.assertEqual(path, EHR_NOTEBOOK)
        self.assertEqual(notebook["source"], "WORKSPACE")
        # No seed: each increment is a new batch.
        self.assertEqual(notebook["base_parameters"], self.PARAMS)

    def test_every_parameter_is_a_widget_and_count_or_review_share_is_none(self):
        widgets = _widget_defaults(EHR_NOTEBOOK.read_text())
        self.assertLessEqual(set(self.PARAMS), set(widgets))
        # The e2e's run-now sends notebook_params count and review_share to
        # every notebook task (factories/dev/e2e/lakercm.py); this one reads
        # neither, so they can't change the EHR.
        self.assertFalse({"count", "review_share"} & set(widgets))

    def test_its_variables_are_declared_with_the_spec_defaults(self):
        declared = _load(SYNTHETIC_JOBS)["variables"]
        want = {
            "ehr_population": "1000",
            "ehr_population_seed": "20261210",
            "ehr_daily_encounters": "15",
            "ehr_daily_new_patients": "3",
            "ehr_cap": "60000",
        }
        for name, default in want.items():
            with self.subTest(variable=name):
                self.assertEqual(declared[name]["default"], default)
                self.assertNotIn("lookup", declared[name])

    def test_dev_turns_the_cap_off_and_no_other_target_does(self):
        targets = _load(SYNTHETIC_JOBS)["targets"]
        self.assertEqual(targets["dev"]["variables"]["ehr_cap"], "off")
        for name, target in targets.items():
            if name != "dev":
                self.assertNotIn("ehr_cap", (target or {}).get("variables", {}))

    def test_no_parameter_reads_a_lookup_variable(self):
        # A new lookup would need ci.yml's PENDING list (a
        # protected path) and fails CD's pre-check before the pipeline exists.
        self.assertNotIn("lookup:", SYNTHETIC_JOBS.read_text())
        jobs_vars = _load(JOBS_BUNDLE / "databricks.yml").get("variables", {})
        lookups = {
            n for n, v in jobs_vars.items() if isinstance(v, dict) and "lookup" in v
        }
        shared = _load(SHARED_VARIABLES)["variables"]
        local = _load(SYNTHETIC_JOBS)["variables"]
        used = set()
        for value in self.PARAMS.values():
            used |= set(re.findall(r"\$\{var\.(\w+)\}", value))
        for name in sorted(used):
            with self.subTest(variable=name):
                self.assertNotIn(name, lookups)
                self.assertIn(name, set(shared) | set(local))
                spec = shared.get(name) or local.get(name)
                self.assertNotIn("lookup", spec)

    def test_it_has_its_own_failure_alert(self):
        self.assertEqual(
            _task("ehr_generate")["email_notifications"],
            {"on_failure": [self.RECIPIENT]},
        )

    def test_an_ehr_failure_never_skips_the_documents_and_still_alerts(self):
        job = _job()
        # The run ends SUCCESS_WITH_FAILURES (the e2e's synthetic job check
        # wants SUCCESS, so it shows red there), and the task alert emails.
        self.assertEqual(_run_result(job, {"ehr_generate"}), "SUCCESS_WITH_FAILURES")
        self.assertEqual(_failure_emails(job, {"ehr_generate"}), {self.RECIPIENT})
        for task in job["tasks"]:
            task.pop("email_notifications", None)
        self.assertEqual(_failure_emails(job, {"ehr_generate"}), set())

    def test_it_lands_in_the_foundation_ehr_input_volume(self):
        volumes = _load(FOUNDATION)["resources"]["volumes"]
        volume = volumes["ehr_input"]
        self.assertEqual(volume["name"], "${var.ehr_input_volume_name}")
        self.assertEqual(volume["volume_type"], "MANAGED")
        self.assertNotIn("grants", volume)
        shared = _load(SHARED_VARIABLES)["variables"]
        self.assertEqual(shared["ehr_input_volume_name"]["default"], "ehr_input")
        self.assertEqual(
            shared["ehr_input_volume_path"]["default"],
            "/Volumes/${var.catalog}/${var.lakercm_schema}/${var.ehr_input_volume_name}/",
        )
        # Not under documents_input: load_chunks' bronze-drop check lists it.
        self.assertNotEqual(volume["name"], volumes["documents_input"]["name"])


class TestEhrRefreshTask(unittest.TestCase):
    """One EHR pipeline update, by name."""

    RECIPIENT = "${var.notifications_email}"
    SCRIPT = REPO / "scripts" / "run_pipeline_by_name.py"
    PIPELINE = REPO / "bundles" / "pipelines" / "resources" / "ehr_pipeline.yml"

    def test_it_runs_the_script_with_the_pipelines_name_variable(self):
        task = _task("ehr_refresh")["spark_python_task"]
        self.assertEqual(
            task["python_file"], "../../../scripts/run_pipeline_by_name.py"
        )
        self.assertEqual(
            task["parameters"],
            [
                "--name",
                "${var.ehr_pipeline_name}",
                "--catalog",
                "${var.catalog}",
                "--schema",
                "${var.lakercm_schema}",
                "--wait",
                "--timeout",
                "1800",
            ],
        )
        self.assertTrue(self.SCRIPT.exists())

    def test_the_name_is_the_pipelines_own_and_no_lookup(self):
        pipeline = _load(self.PIPELINE)["resources"]["pipelines"]["ehr_pipeline"]
        self.assertEqual(pipeline["name"], "${var.ehr_pipeline_name}")
        shared = _load(SHARED_VARIABLES)["variables"]["ehr_pipeline_name"]
        self.assertNotIn("lookup", shared)
        jobs_vars = _load(JOBS_BUNDLE / "databricks.yml").get("variables", {})
        self.assertNotIn("ehr_pipeline_name", jobs_vars)

    def test_the_script_parses_the_tasks_parameters(self):
        spec = importlib.util.spec_from_file_location("run_by_name", self.SCRIPT)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        args = mod.parse_args(_task("ehr_refresh")["spark_python_task"]["parameters"])
        self.assertEqual(
            (args.name, args.catalog, args.schema, args.wait, args.timeout),
            (
                "${var.ehr_pipeline_name}",
                "${var.catalog}",
                "${var.lakercm_schema}",
                True,
                1800,
            ),
        )

    def test_its_environment_pins_the_repos_sdk(self):
        task = _task("ehr_refresh")
        envs = {e["environment_key"]: e["spec"] for e in _job()["environments"]}
        spec = envs[task["environment_key"]]
        self.assertEqual(spec["environment_version"], "4")
        self.assertEqual(spec["dependencies"], ["databricks-sdk==0.138.0"])
        self.assertIn(
            "databricks-sdk==0.138.0", envs["destination_probe"]["dependencies"]
        )

    def test_a_refresh_failure_never_skips_the_documents_and_still_alerts(self):
        job = _job()
        self.assertEqual(
            _task("ehr_refresh")["email_notifications"],
            {"on_failure": [self.RECIPIENT]},
        )
        self.assertEqual(_run_result(job, {"ehr_refresh"}), "SUCCESS_WITH_FAILURES")
        self.assertEqual(_failure_emails(job, {"ehr_refresh"}), {self.RECIPIENT})


class TestDestinationProbeTask(unittest.TestCase):
    """Daily: the destination probe, independent of the documents."""

    def test_no_depends_on_in_either_direction(self):
        probe = _task("destination_probe")
        self.assertNotIn("depends_on", probe)
        self.assertNotIn("run_if", probe)
        for task in _job()["tasks"]:
            with self.subTest(task=task["task_key"]):
                self.assertNotIn(
                    {"task_key": "destination_probe"}, task.get("depends_on", [])
                )

    def test_it_is_a_leaf_so_a_probe_fail_fails_the_run(self):
        # The job's on_failure is its alert, and it fires only on FAILED.
        self.assertEqual(_run_result(_job(), {"destination_probe"}), "FAILED")
        self.assertNotIn("email_notifications", _task("destination_probe"))

    def test_it_runs_the_probe_script_in_deployed_mode(self):
        task = _task("destination_probe")["spark_python_task"]
        script = (SYNTHETIC_JOBS.parent / task["python_file"]).resolve()
        self.assertEqual(script, REPO / "scripts" / "probe_tier_destinations.py")
        self.assertTrue(script.is_file())
        self.assertEqual(
            task["parameters"],
            [
                "--deployed",
                "${bundle.target}",
                "--catalog",
                "${var.catalog}",
                "--schema",
                "${var.lakercm_schema}",
            ],
        )
        # Default auth (the job's identity), and the floor stays out.
        self.assertNotIn("--profile", task["parameters"])
        self.assertNotIn("--floor", task["parameters"])

    def test_the_catalog_and_schema_are_the_ai_gateway_services_parent(self):
        blend = _load(REPO / "bundles" / "ai_gateway" / "resources" / "agent_llm.yml")
        parent = blend["resources"]["model_services"]["agent_llm"]["parent"]
        params = _task("destination_probe")["spark_python_task"]["parameters"]
        catalog = params[params.index("--catalog") + 1]
        schema = params[params.index("--schema") + 1]
        self.assertEqual(parent, f"schemas/{catalog}.{schema}")

    def test_its_environment_has_the_probes_imports(self):
        key = _task("destination_probe")["environment_key"]
        (env,) = [e for e in _job()["environments"] if e["environment_key"] == key]
        deps = {d.split("==")[0]: d for d in env["spec"]["dependencies"]}
        self.assertEqual(set(deps), {"openai", "databricks-sdk", "pyyaml"})
        for dep in deps.values():
            self.assertRegex(dep, r"==\d", "pinned")
        # The agent's own SDK pin: it has ai_gateway.list_model_services.
        agent = (REPO / "agent_app" / "requirements.txt").read_text().split()
        self.assertIn(deps["databricks-sdk"], agent)
        self.assertTrue(env["spec"]["environment_version"])

    def test_the_job_has_no_run_as(self):
        # It runs as its owner, the deployer that deployed the jobs bundle.
        self.assertNotIn("run_as", _job())


def _module_constant(path: Path, name: str):
    """A module-level literal assignment's value, read without importing."""
    for node in ast.parse(path.read_text()).body:
        if isinstance(node, ast.Assign) and any(
            isinstance(t, ast.Name) and t.id == name for t in node.targets
        ):
            return ast.literal_eval(node.value)
    raise AssertionError(f"no {name} in {path}")


def _bootstrap_manifest_columns() -> tuple[str, ...]:
    """The columns create_semantic_layer creates an empty manifest with."""
    return tuple(_module_constant(SEMANTIC_LAYER, "MANIFEST_SCORING_COLUMNS")) + (
        _module_constant(SEMANTIC_LAYER, "MANIFEST_ARCHIVED_COLUMN"),
    )


def _manifest_row_keys() -> list[str]:
    """The keys of the dict docgen.manifest_row returns."""
    tree = ast.parse(inspect.getsource(docgen.manifest_row))
    returned = next(n for n in ast.walk(tree) if isinstance(n, ast.Return)).value
    return [ast.literal_eval(k) for k in returned.keys]


def _function_source(path: Path, name: str) -> str:
    source = path.read_text()
    node = next(
        n
        for n in ast.walk(ast.parse(source))
        if isinstance(n, ast.FunctionDef) and n.name == name
    )
    return ast.get_source_segment(source, node)


def _widget_defaults(source: str) -> dict[str, str]:
    """name -> default for the notebook's widget table."""
    tree = ast.parse(source)
    loop = next(
        n
        for n in ast.walk(tree)
        if isinstance(n, ast.For) and "dbutils.widgets.text" in ast.unparse(n.body[0])
    )
    return {
        ast.literal_eval(t.elts[0]): ast.literal_eval(t.elts[1]) for t in loop.iter.elts
    }


def _call_source(source: str, name: str) -> str:
    match = re.search(rf"{name}\((.*?)\)\n", source, re.S)
    assert match, name
    return match.group(1)


if __name__ == "__main__":
    unittest.main()
