"""The denials feed clock and the layer's ensure step.

scripts/denials_feed_clock.py (the clock's SQL, and the refresh job's set_clock
task) and scripts/create_denials_rca_layer.py (the pipelines bundle's
`layer:create_denials_rca_layer` post step), with a fake workspace client and
fake warehouse SQL. No workspace, no Spark.

    python3 -m pytest scripts/tests/test_denials_rca_layer.py
"""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import pytest

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "scripts"))

import _deploy_lib as L  # noqa: E402
import bundle_registry as R  # noqa: E402
import create_denials_rca_layer as LAYER  # noqa: E402
import denials_feed_clock as CLOCK  # noqa: E402

TODAY = "2026-12-12"
YESTERDAY = "2026-12-11"
NAME = "lakercm-denials-pipeline_dev"


# ── the clock's SQL ─────────────────────────────────────────────────────────


def test_the_clock_table_is_one_dated_row_with_its_writer():
    sql = CLOCK.create_clock_sql("cat", "lakercm_dev")
    assert sql.startswith(
        "CREATE TABLE IF NOT EXISTS cat.lakercm_dev.denials_feed_clock ("
    )
    assert "as_of_date DATE NOT NULL" in sql
    assert "set_at TIMESTAMP" in sql and "set_by STRING" in sql
    # Four comments (3 columns + the table), none holding an apostrophe.
    assert sql.count("COMMENT '") == 4
    assert sql.count("'") == 8


def test_both_writers_overwrite_it_with_today_in_utc():
    for writer in (CLOCK.JOB_SET_BY, CLOCK.LAYER_SET_BY):
        sql = CLOCK.set_clock_sql("cat", "lakercm_dev", writer)
        assert sql == (
            "INSERT OVERWRITE cat.lakercm_dev.denials_feed_clock SELECT "
            "to_date(to_utc_timestamp(current_timestamp(), current_timezone())) AS as_of_date, "
            f"current_timestamp() AS set_at, '{writer}' AS set_by"
        )
    with pytest.raises(ValueError):
        CLOCK.set_clock_sql("cat", "lakercm_dev", "someone")


def test_the_read_compares_the_clock_with_today_in_utc():
    assert CLOCK.read_clock_sql("cat", "s") == (
        "SELECT CAST(max(as_of_date) AS STRING) AS clock, CAST(to_date(to_utc_timestamp("
        "current_timestamp(), current_timezone())) AS STRING) AS today FROM cat.s.denials_feed_clock"
    )


@pytest.mark.parametrize(
    "catalog,schema",
    [("", "s"), ("c", ""), ("c.d", "s"), ("c", "s;"), ("c", "s s"), ("c`", "s")],
)
def test_identifiers_are_checked(catalog, schema):
    with pytest.raises(ValueError):
        CLOCK.clock_table(catalog, schema)


class FakeSpark:
    def __init__(self, before, after):
        self.statements = []
        self._reads = iter([[(before, after)], [(after, after)]])

    def sql(self, statement):
        self.statements.append(statement)
        rows = next(self._reads) if statement.startswith("SELECT") else []
        return SimpleNamespace(collect=lambda: rows)


def test_the_job_task_creates_then_sets_the_clock(capsys):
    spark = FakeSpark(YESTERDAY, TODAY)
    assert CLOCK.main(["--catalog", "cat", "--schema", "lakercm"], spark=spark) == 0
    assert spark.statements == [
        CLOCK.create_clock_sql("cat", "lakercm"),
        CLOCK.read_clock_sql("cat", "lakercm"),
        CLOCK.set_clock_sql("cat", "lakercm", CLOCK.JOB_SET_BY),
        CLOCK.read_clock_sql("cat", "lakercm"),
    ]
    out = capsys.readouterr().out
    assert (
        out
        == f"denials feed clock cat.lakercm.denials_feed_clock set to {TODAY} (was {YESTERDAY})\n"
    )


def test_the_job_task_on_an_empty_clock(capsys):
    assert (
        CLOCK.main(
            ["--catalog", "cat", "--schema", "lakercm"], spark=FakeSpark(None, TODAY)
        )
        == 0
    )
    assert capsys.readouterr().out.endswith(f"set to {TODAY} (was none)\n")


@pytest.mark.parametrize(
    "argv", [[], ["--catalog", "cat"], ["--catalog", "c.x", "--schema", "s"]]
)
def test_the_job_task_refuses_bad_arguments(argv, capsys, monkeypatch):
    monkeypatch.delenv("BUNDLE_VAR_catalog", raising=False)
    monkeypatch.delenv("BUNDLE_VAR_lakercm_schema", raising=False)
    spark = FakeSpark(None, TODAY)
    assert CLOCK.main(argv, spark=spark) == 2
    assert spark.statements == []
    assert capsys.readouterr().err.startswith("error: ")


# ── the decision ────────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    "clock,fact,expected",
    [
        (None, None, (True, TODAY, True)),  # first deploy
        (YESTERDAY, YESTERDAY, (True, TODAY, True)),  # first deploy of the day
        (TODAY, TODAY, (False, TODAY, False)),  # later deploys the same day
        (TODAY, None, (False, TODAY, True)),  # the fact table is missing
        (TODAY, YESTERDAY, (False, TODAY, True)),  # an earlier update failed
        (
            "2026-12-13",
            "2026-12-13",
            (False, "2026-12-13", False),
        ),  # a clock ahead is left alone
    ],
)
def test_decide(clock, fact, expected):
    assert LAYER.decide(clock, TODAY, fact) == expected


# ── finding the pipeline ──────────────────────────────────────────


class FakePipelines:
    def __init__(self, pipelines, states=("RUNNING", "COMPLETED"), start_error=None):
        self.pipelines = pipelines  # (id, name, catalog, schema)
        self.filters = []
        self.started = []
        self.states = iter(states)
        self.start_error = start_error

    def list_pipelines(self, filter):
        self.filters.append(filter)
        return [
            SimpleNamespace(pipeline_id=i, name=n) for i, n, _c, _s in self.pipelines
        ]

    def get(self, pipeline_id):
        _i, _n, catalog, schema = next(p for p in self.pipelines if p[0] == pipeline_id)
        return SimpleNamespace(
            spec=SimpleNamespace(catalog=catalog, target=schema, schema=None),
            latest_updates=[SimpleNamespace(update_id="u-running")],
        )

    def start_update(self, pipeline_id):
        self.started.append(pipeline_id)
        if self.start_error:
            raise self.start_error
        return SimpleNamespace(update_id="u-1")

    def get_update(self, pipeline_id, update_id):
        state = SimpleNamespace(value=next(self.states))
        return SimpleNamespace(update=SimpleNamespace(state=state, update_id=update_id))


def _w(pipelines, **kw):
    return SimpleNamespace(pipelines=FakePipelines(pipelines, **kw))


def test_the_one_pipeline_writing_to_the_schema_is_found():
    w = _w(
        [
            ("p1", NAME, "cat", "lakercm_dev"),
            ("p2", "lakercm-denials-pipeline", "cat", "lakercm"),
        ]
    )
    assert LAYER.find_denials_pipeline(w, "cat", "lakercm_dev") == ("p1", NAME)
    assert LAYER.find_denials_pipeline(w, "cat", "lakercm") == (
        "p2",
        "lakercm-denials-pipeline",
    )
    assert w.pipelines.filters == ["name LIKE 'lakercm-denials-pipeline%'"] * 2


def test_a_spec_with_schema_instead_of_target_is_read():
    w = _w([("p1", NAME, "cat", "lakercm_dev")])
    w.pipelines.get = lambda pid: SimpleNamespace(
        spec=SimpleNamespace(catalog="cat", schema="lakercm_dev", target=None)
    )
    assert LAYER.find_denials_pipeline(w, "cat", "lakercm_dev") == ("p1", NAME)


@pytest.mark.parametrize(
    "pipelines,count",
    [
        ([], 0),
        ([("p2", "lakercm-denials-pipeline", "cat", "lakercm")], 0),
        ([("p3", "x-lakercm-denials-pipeline_dev", "cat", "lakercm_dev")], 0),
        (
            [
                ("p1", NAME, "cat", "lakercm_dev"),
                ("p4", NAME + "_copy", "cat", "lakercm_dev"),
            ],
            2,
        ),
    ],
)
def test_none_or_two_fail_naming_every_candidate(pipelines, count, capsys):
    with pytest.raises(SystemExit) as e:
        LAYER.find_denials_pipeline(_w(pipelines), "cat", "lakercm_dev")
    assert e.value.code == 1
    err = capsys.readouterr().err
    assert f"writing to cat.lakercm_dev, found {count}." in err
    for pid, name, catalog, schema in pipelines:
        if name.startswith(LAYER.PIPELINE_PREFIX):
            assert f"{name} ({pid}) -> {catalog}.{schema}" in err
    if not [p for p in pipelines if p[1].startswith(LAYER.PIPELINE_PREFIX)]:
        assert "Candidates: none." in err


# ── the ensure step ─────────────────────────────────────────────────────────


class FakeWarehouse:
    """execute / fetch_rows / table_columns over a clock and a fact table."""

    def __init__(self, clock, fact, fact_after=None):
        self.clock, self.fact, self.fact_after = clock, fact, fact_after
        self.labels = []
        self.statements = []
        self.updated = False

    def execute(self, w, wh_id, statement, label):
        print(f"  $ {label}")
        self.labels.append(label)
        self.statements.append(statement)
        if statement.startswith("INSERT OVERWRITE"):
            self.clock = TODAY
        print("    ok")

    def fetch_rows(self, w, wh_id, statement, label):
        self.labels.append(label)
        self.statements.append(statement)
        if "denials_feed_clock" in statement:
            return [[self.clock, TODAY]]
        return [[self.fact_after if self.updated else self.fact]]

    def table_columns(self, w, wh_id, catalog, schema, table):
        assert table == "fact_claim_line"
        current = self.fact_after if self.updated else self.fact
        return {"claim_id"} if current else set()


@pytest.fixture
def warehouse(monkeypatch):
    def make(clock, fact, fact_after=TODAY):
        wh = FakeWarehouse(clock, fact, fact_after)
        for name in ("execute", "fetch_rows", "table_columns"):
            monkeypatch.setattr(LAYER, name, getattr(wh, name))
        return wh

    return make


def _ensure(wh, w):
    real = w.pipelines.get_update

    def get_update(pid, uid):
        out = real(pid, uid)
        if out.update.state.value == "COMPLETED":
            wh.updated = True
        return out

    w.pipelines.get_update = get_update
    with mock.patch.object(LAYER.time, "sleep"):
        LAYER.ensure_feed_current(w, "wh", "cat", "lakercm_dev")


def test_the_first_deploy_sets_the_clock_and_runs_the_pipeline(warehouse, capsys):
    wh = warehouse(None, None)
    w = _w([("p1", NAME, "cat", "lakercm_dev")])
    _ensure(wh, w)
    assert wh.labels == [
        "CREATE IF NOT EXISTS denials_feed_clock",
        "read denials_feed_clock",
        "INSERT OVERWRITE denials_feed_clock",
        "read fact_claim_line as_of_date",
    ]
    assert wh.statements[0] == CLOCK.create_clock_sql("cat", "lakercm_dev")
    assert wh.statements[2] == CLOCK.set_clock_sql(
        "cat", "lakercm_dev", CLOCK.LAYER_SET_BY
    )
    assert w.pipelines.started == ["p1"]
    out = capsys.readouterr().out
    # The CD log lines, in order.
    lines = [
        "  $ CREATE IF NOT EXISTS denials_feed_clock",
        f"denials feed clock set to {TODAY} (was none)",
        f"Ensuring the denials feed is current: running {NAME} (p1)",
        "  started update u-1",
        "  update COMPLETED",
        f"denials feed is current (as of {TODAY})",
    ]
    positions = [out.index(line) for line in lines]
    assert positions == sorted(positions), out


def test_the_first_deploy_of_a_day_moves_the_clock(warehouse, capsys):
    wh = warehouse(YESTERDAY, YESTERDAY)
    w = _w([("p1", NAME, "cat", "lakercm_dev")])
    _ensure(wh, w)
    assert w.pipelines.started == ["p1"]
    assert (
        f"denials feed clock set to {TODAY} (was {YESTERDAY})"
        in capsys.readouterr().out
    )


def test_a_later_deploy_the_same_day_does_not_rerun(warehouse, capsys):
    wh = warehouse(TODAY, TODAY)
    w = _w([("p1", NAME, "cat", "lakercm_dev")])
    _ensure(wh, w)
    assert w.pipelines.started == []
    assert "INSERT OVERWRITE denials_feed_clock" not in wh.labels
    out = capsys.readouterr().out
    assert f"denials feed is current (as of {TODAY}); not re-running {NAME}\n" in out
    assert "set to" not in out and "Ensuring" not in out


@pytest.mark.parametrize("fact", [None, YESTERDAY])
def test_a_missing_or_stale_fact_reruns_without_moving_the_clock(
    warehouse, fact, capsys
):
    wh = warehouse(TODAY, fact)
    w = _w([("p1", NAME, "cat", "lakercm_dev")])
    _ensure(wh, w)
    assert w.pipelines.started == ["p1"]
    assert "INSERT OVERWRITE denials_feed_clock" not in wh.labels
    assert "Ensuring the denials feed is current" in capsys.readouterr().out


def test_an_update_that_leaves_the_fact_behind_fails(warehouse, capsys):
    wh = warehouse(None, None, fact_after=YESTERDAY)
    w = _w([("p1", NAME, "cat", "lakercm_dev")])
    with pytest.raises(SystemExit) as e:
        _ensure(wh, w)
    assert e.value.code == 1
    assert f"is as of {YESTERDAY}, not the clock {TODAY}" in capsys.readouterr().err


@pytest.mark.parametrize("state", ["FAILED", "CANCELED"])
def test_a_failed_update_fails_the_step(warehouse, state, capsys):
    wh = warehouse(None, None)
    w = _w([("p1", NAME, "cat", "lakercm_dev")], states=("RUNNING", state))
    with pytest.raises(SystemExit) as e:
        _ensure(wh, w)
    assert e.value.code == 1
    assert f"{NAME} update u-1 ended {state}" in capsys.readouterr().err


def test_an_update_already_running_is_waited_on(warehouse, capsys):
    wh = warehouse(None, None)
    w = _w(
        [("p1", NAME, "cat", "lakercm_dev")],
        start_error=RuntimeError("409 an update is already active"),
    )
    _ensure(wh, w)
    assert "update already in flight; waiting on u-running" in capsys.readouterr().out


def test_another_start_error_is_raised(warehouse):
    wh = warehouse(None, None)
    w = _w(
        [("p1", NAME, "cat", "lakercm_dev")],
        start_error=RuntimeError("permission denied"),
    )
    with pytest.raises(RuntimeError, match="permission denied"):
        _ensure(wh, w)


def test_an_update_that_never_ends_times_out(capsys):
    w = _w([("p1", NAME, "cat", "lakercm_dev")], states=iter(lambda: "RUNNING", None))
    clock = iter(range(0, 10_000, 600))
    with (
        mock.patch.object(LAYER.time, "monotonic", lambda: next(clock)),
        mock.patch.object(LAYER.time, "sleep"),
    ):
        with pytest.raises(SystemExit) as e:
            LAYER.run_pipeline_update(w, "p1", NAME, timeout_s=1800)
    assert e.value.code == 1
    assert "timed out after 1800 s (RUNNING)" in capsys.readouterr().err


def test_no_pipeline_fails_before_any_sql(warehouse, capsys):
    wh = warehouse(None, None)
    with pytest.raises(SystemExit):
        _ensure(wh, _w([]))
    assert wh.labels == []


# ── the command line, as the deploy step runs it ────────────────────────────


def test_the_deploy_step_runs_this_script_with_the_four_flags():
    cfg = L.Config(
        target="dev",
        project_id="lakercm",
        branch_id="dev",
        endpoint_id="primary",
        pg_host="",
        catalog="cat",
        schema="lakercm_dev",
        reviewer_app_name="lakercm",
        agent_app_name="lakercm-agent",
        reviewer_sp_client_id="",
        agent_sp_client_id="",
        checkpoint_role_name="",
        documents_pipeline_name="d",
        analytics_pipeline_name="a",
        input_volume="/Volumes/cat/lakercm_dev/documents_input",
        output_volume="/Volumes/cat/lakercm_dev/documents_output",
        auto_verdict_threshold="0.85",
    )
    with mock.patch.object(L, "_workspace_client", return_value=object()):
        runner = L.Runner(cfg)
    with mock.patch.object(L.subprocess, "run") as run:
        runner.run_layer_script("create_denials_rca_layer")
    (argv,), _kw = run.call_args
    assert argv[1] == str(REPO / "scripts" / "create_denials_rca_layer.py")
    steps = mock.Mock()
    with (
        mock.patch.object(LAYER, "find_warehouse_id", return_value="wh-1") as find,
        mock.patch.object(LAYER, "ensure_feed_current", steps.ensure),
        mock.patch.object(LAYER, "create_reader_objects", steps.readers),
        mock.patch.object(LAYER, "create_trusted_functions", steps.functions),
    ):
        assert LAYER.main(argv[2:], w=object()) == 0
    find.assert_called_once_with(mock.ANY, "lakercm_sql_warehouse")
    # S2a: the ensure step, then the reader objects over the facts it made
    # current; S2b: then the trusted functions, which read those objects.
    assert steps.mock_calls == [
        mock.call.ensure(
            mock.ANY, "wh-1", "cat", "lakercm_dev", LAYER.UPDATE_TIMEOUT_SECONDS
        ),
        mock.call.readers(mock.ANY, "wh-1", "cat", "lakercm_dev"),
        mock.call.functions(mock.ANY, "wh-1", "cat", "lakercm_dev"),
    ]


def test_skip_refresh_skips_only_the_ensure_step(capsys):
    with (
        mock.patch.object(LAYER, "find_warehouse_id", return_value="wh-1"),
        mock.patch.object(LAYER, "ensure_feed_current") as ensure,
        mock.patch.object(LAYER, "create_reader_objects") as readers,
        mock.patch.object(LAYER, "create_trusted_functions") as functions,
    ):
        argv = ["--catalog", "cat", "--schema", "s", "--skip-refresh"]
        assert LAYER.main(argv, w=object()) == 0
    ensure.assert_not_called()
    readers.assert_called_once_with(mock.ANY, "wh-1", "cat", "s")
    functions.assert_called_once_with(mock.ANY, "wh-1", "cat", "s")
    assert (
        "Skipping the denials feed ensure step (--skip-refresh)"
        in capsys.readouterr().out
    )


@pytest.mark.parametrize(
    "argv", [["--schema", "s"], ["--catalog", "c", "--schema", "s;"]]
)
def test_bad_arguments_exit_2(argv, monkeypatch, capsys):
    monkeypatch.delenv("BUNDLE_VAR_catalog", raising=False)
    with (
        mock.patch.object(LAYER, "ensure_feed_current") as ensure,
        mock.patch.object(LAYER, "create_reader_objects") as readers,
        mock.patch.object(LAYER, "create_trusted_functions") as functions,
    ):
        assert LAYER.main(argv, w=object()) == 2
    ensure.assert_not_called()
    readers.assert_not_called()
    functions.assert_not_called()


# ── the registry ────────────────────────────────────────────────────────────


def test_the_step_runs_after_governance_layer_and_before_corpus_integrity():
    post = R.BY_KEY["pipelines"].post
    step = "layer:create_denials_rca_layer"
    assert post.count(step) == 1
    assert (
        post.index("governance_layer")
        < post.index(step)
        < post.index("corpus_integrity")
    )
    assert all(
        step not in spec.pre + spec.post
        for spec in R.BUNDLES
        if spec.key != "pipelines"
    )
