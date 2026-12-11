"""The agent observability dashboard.

Each traces experiment is linked to Unity Catalog, which gives its Overview
tab built-in latency, token, cost and tool-call charts. The tiles that only
repeated them are retired, and a text tile names each target's traces
experiment. These tests pin that:

- the retired datasets and widgets are gone, and the kept ones are present;
- the kept datasets are byte-identical to the pinned dev state (digests below), except
  ds_kpis, which lost only its two token-total columns (pinned in full);
- every widget reads a dataset that exists, and a column its SQL returns;
- the lookback filter drives every dataset that takes lookback_days;
- no two widgets overlap, and all fit the 12-column grid;
- the link tile names each target's experiment the way the apps' deploy step
  resolves it (mlflow_experiment_path + name_suffix, load_config), states the
  scorers' and the p95 alert's real thresholds, and carries the cost,
  groundedness and population lines.
"""

from __future__ import annotations

import ast
import hashlib
import json
import re
import sys
import unittest
from pathlib import Path
from unittest import mock

import yaml

SCRIPTS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SCRIPTS))

import _deploy_lib as L  # noqa: E402

REPO = SCRIPTS.parent
DASHBOARD = REPO / "bundles" / "observability" / "agent_observability.lvdash.json"
SHARED = REPO / "bundles" / "_shared"
SCORER_SET = REPO / "agent_app" / "eval" / "scorer_set.py"

RETIRED_DATASETS = {"ds_top_tools", "ds_tokens_by_day"}
RETIRED_WIDGETS = {
    "w_top_tools",
    "w_tokens_by_day",
    "w_total_input",
    "w_total_output",
    "w_tokens_note",
    "w_sec_tokens",
}
RETIRED_COLUMNS = {"total_input_tokens", "total_output_tokens"}

# sha256 of json.dumps(dataset, sort_keys=True) for each kept dataset, equal to
# its value at the pinned dev state. ds_kpis is the one kept dataset that
# changes; its
# text is pinned in full below.
KEPT_DIGESTS = {
    "ds_judge_overall": "67327dfe3e74f3bb13bc1ec878639e452e8ea531754f3a9cdcf08743918df054",
    "ds_state_breakdown": "be68c797657f9e550e97e80abebb6a9a53991228dda23cac0e571857fbff9b35",
    "ds_traffic_by_day": "df0e0a9a1898b6a173f10152035ca4cbb7f6cf7c1de31775b0e6d0e8351532cd",
    "ds_judge_by_scorer": "55f3e8628f453389e216d37425f5a35d1927502e3c64bc80ac4e3812d57e30d5",
    "ds_memory_reads": "13894978bf5d86c28979458c605873d7c1a1b47f7fa97449732399af52a9d42c",
    "ds_traffic_by_user": "f8a2a09c50ad6aa8b1796e707fb0d7ad9339763fde008527d617f7fe4539884a",
    "ds_conversations": "0830859cfcea4983049891607f4edf525727d066ef8a1f382d7c4943fe8f981a",
    "ds_window_choices": "ad92e18f2e4e21da86e3b34e8fc05b94863a82537b4fd84f2feac3bfcea277b1",
}

_TOKENS = "parse_json(tm.trace_metadata:['mlflow.trace.tokenUsage']::STRING)"
# The pinned dev ds_kpis minus its total_input_tokens and total_output_tokens
# lines; median_tokens loses its trailing comma. Nothing else differs.
KPIS_SQL = [
    "SELECT\n",
    "  COUNT(*) AS turns,\n",
    "  COALESCE(ROUND(approx_percentile(tu.execution_duration_ms, 0.50) / 1000.0, 2), 0) AS p50_s,\n",
    "  COALESCE(ROUND(approx_percentile(tu.execution_duration_ms, 0.95) / 1000.0, 2), 0) AS p95_s,\n",
    "  COALESCE(ROUND(COUNT_IF(tu.state = 'ERROR') * 1.0 / NULLIF(COUNT(*), 0), 4), 0) AS error_rate,\n",
    f"  COALESCE(approx_percentile(try_cast({_TOKENS}:total_tokens AS BIGINT), 0.50), 0) AS median_tokens\n",
    "FROM agent_traces_trace_unified tu\n",
    "LEFT JOIN agent_traces_trace_metadata tm ON tu.trace_id = tm.trace_id\n",
    "WHERE tu.request_time >= current_timestamp() - make_dt_interval(:lookback_days)",
]

LOOKBACK = "lookback_days"


def _load_dashboard() -> dict:
    return json.loads(DASHBOARD.read_text())


def _digest(dataset: dict) -> str:
    return hashlib.sha256(json.dumps(dataset, sort_keys=True).encode()).hexdigest()


def _target_vars(target: str) -> dict[str, str]:
    """variables.yml defaults under the target's targets.yml values."""
    variables = yaml.safe_load((SHARED / "variables.yml").read_text())["variables"]
    targets = yaml.safe_load((SHARED / "targets.yml").read_text())["targets"]
    values = {k: str(v["default"]) for k, v in variables.items() if "default" in v}
    values.update(
        {k: str(v) for k, v in (targets[target].get("variables") or {}).items()}
    )
    return values


def _traces_experiment(target: str) -> str:
    """The name the apps' traces_experiment_id step looks up (deploy_all.py:317-322).

    load_config builds it as mlflow_experiment_path + name_suffix; the bundle
    summary it reads is stood in by the target's resolved variables.
    """
    values = _target_vars(target)
    values.setdefault("catalog", "test_catalog")
    values["catalog"] = values["catalog"] or "test_catalog"
    summary = {"variables": {k: {"value": v} for k, v in values.items()}}
    with mock.patch.object(L, "_bundle_summary", return_value=summary):
        return L.load_config(target).traces_experiment_name


def _threshold(function: str, left: str) -> int:
    """The literal a scorer compares `left` against with `>`."""
    tree = ast.parse(SCORER_SET.read_text())
    (fn,) = [
        n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == function
    ]
    found = [
        node.comparators[0].value
        for node in ast.walk(fn)
        if isinstance(node, ast.Compare)
        and isinstance(node.ops[0], ast.Gt)
        and ast.unparse(node.left) == left
        and isinstance(node.comparators[0], ast.Constant)
    ]
    assert len(found) == 1, (function, left, found)
    return found[0]


class TestRetiredAndKept(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dash = _load_dashboard()
        cls.datasets = {d["name"]: d for d in cls.dash["datasets"]}
        (cls.page,) = cls.dash["pages"]
        cls.widgets = {w["widget"]["name"]: w for w in cls.page["layout"]}

    def test_the_retired_datasets_and_widgets_are_gone(self):
        self.assertEqual(RETIRED_DATASETS & set(self.datasets), set())
        self.assertEqual(RETIRED_WIDGETS & set(self.widgets), set())
        raw = DASHBOARD.read_text()
        for name in sorted(RETIRED_DATASETS | RETIRED_COLUMNS):
            with self.subTest(name=name):
                self.assertNotIn(name, raw)

    def test_the_kept_datasets_are_exactly_these(self):
        self.assertEqual(set(self.datasets), set(KEPT_DIGESTS) | {"ds_kpis"})

    def test_the_kept_datasets_are_unchanged_from_dev(self):
        for name, want in KEPT_DIGESTS.items():
            with self.subTest(dataset=name):
                self.assertEqual(_digest(self.datasets[name]), want)

    def test_ds_kpis_lost_only_its_token_totals(self):
        kpis = self.datasets["ds_kpis"]
        self.assertEqual(kpis["queryLines"], KPIS_SQL)
        # Its name, title and lookback parameter are as before.
        self.assertEqual(kpis["displayName"], "Headline KPIs")
        self.assertEqual(
            kpis["parameters"], self.datasets["ds_judge_overall"]["parameters"]
        )

    def test_the_kept_tiles_are_there(self):
        for name in (
            "w_kpi_turns",
            "w_kpi_p95",
            "w_kpi_error",
            "w_kpi_judge",
            "w_kpi_tokens",
            "w_traffic_by_day",
            "w_outcome_pie",
            "w_judge_by_scorer",
            "w_judge_overall_counter",
            "w_assessments_counter",
            "w_memory_reads",
            "w_traffic_by_user",
            "w_conversations",
        ):
            with self.subTest(widget=name):
                self.assertIn(name, self.widgets)


class TestWiring(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dash = _load_dashboard()
        cls.datasets = {d["name"]: d for d in cls.dash["datasets"]}
        (cls.page,) = cls.dash["pages"]
        cls.layout = cls.page["layout"]

    def test_every_widget_reads_an_existing_dataset_and_column(self):
        for item in self.layout:
            widget = item["widget"]
            for q in widget.get("queries", []):
                name = q["query"]["datasetName"]
                with self.subTest(widget=widget["name"], dataset=name):
                    self.assertIn(name, self.datasets)
                    sql = "".join(self.datasets[name]["queryLines"])
                    for field in q["query"].get("fields", []):
                        self.assertRegex(sql, rf"\b{re.escape(field['name'])}\b")

    def test_the_lookback_filter_drives_every_dataset_that_takes_it(self):
        (lookback,) = [
            i["widget"] for i in self.layout if i["widget"]["name"] == "w_lookback"
        ]
        takes_it = {
            name
            for name, d in self.datasets.items()
            if any(p["keyword"] == LOOKBACK for p in d.get("parameters", []))
        }
        self.assertEqual(takes_it, set(self.datasets) - {"ds_window_choices"})
        driven = {
            q["name"]: q["query"]["datasetName"]
            for q in lookback["queries"]
            if q["query"].get("parameters")
        }
        self.assertEqual(set(driven.values()), takes_it)
        bound = {
            f["queryName"]
            for f in lookback["spec"]["encodings"]["fields"]
            if f.get("parameterName") == LOOKBACK
        }
        self.assertEqual(bound, set(driven))

    def test_no_widgets_overlap_and_all_fit_the_grid(self):
        names = [i["widget"]["name"] for i in self.layout]
        self.assertEqual(len(names), len(set(names)))
        cells: dict[tuple[int, int], str] = {}
        for item in self.layout:
            p = item["position"]
            with self.subTest(widget=item["widget"]["name"]):
                self.assertGreaterEqual(p["x"], 0)
                self.assertLessEqual(p["x"] + p["width"], 12)
                for x in range(p["x"], p["x"] + p["width"]):
                    for y in range(p["y"], p["y"] + p["height"]):
                        self.assertNotIn((x, y), cells)
                        cells[(x, y)] = item["widget"]["name"]


class TestBuiltInChartsTile(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        layout = _load_dashboard()["pages"][0]["layout"]
        (cls.item,) = [i for i in layout if i["widget"]["name"] == "w_builtin_charts"]
        cls.text = "".join(cls.item["widget"]["multilineTextboxSpec"]["lines"])

    def test_it_sits_under_the_title_at_full_width(self):
        self.assertEqual(
            self.item["position"], {"x": 0, "y": 2, "width": 12, "height": 5}
        )

    def test_it_names_each_targets_traces_experiment(self):
        targets = yaml.safe_load((SHARED / "targets.yml").read_text())["targets"]
        self.assertEqual(set(targets), {"dev", "staging", "prod"})
        paths = {t: _traces_experiment(t) for t in targets}
        # The names the apps' deploy step resolves today.
        self.assertEqual(
            paths,
            {
                "dev": "/Shared/lakercm/traces_dev",
                "staging": "/Shared/lakercm/traces_staging",
                "prod": "/Shared/lakercm/traces",
            },
        )
        for target, path in paths.items():
            with self.subTest(target=target):
                self.assertIn(f"{target} `{path}`", self.text)
        self.assertIn("**Overview** tab", self.text)
        self.assertIn("from **Experiments**", self.text)

    def test_it_carries_no_host_or_experiment_id(self):
        self.assertNotRegex(self.text, r"https?://")
        self.assertNotRegex(self.text, r"/ml/experiments/|\b\d{10,}\b")

    def test_it_states_the_real_thresholds(self):
        seconds = _threshold("latency_under_slo", "duration_ms") / 1000
        tools = _threshold("tool_call_budget", "len(tool_calls)")
        self.assertEqual((seconds, tools), (10, 8))
        p95 = {
            _target_vars(t)["alert_p95_latency_ms"] for t in ("dev", "staging", "prod")
        }
        self.assertEqual(p95, {"8000"})
        self.assertIn(
            f"`latency_under_slo` fails a trace over {seconds:g} s "
            f"(the p95 SLO is {int(p95.pop()) // 1000} s)",
            self.text,
        )
        self.assertIn(
            f"`tool_call_budget` fails a turn with more than {tools} TOOL spans",
            self.text,
        )

    def test_it_carries_the_cost_groundedness_and_population_lines(self):
        for line in (
            "Cost reads $0 for gateway model aliases.",
            "`retrieval_groundedness` errors on turns with no policy retrieval are "
            "expected; read its verdicts on policy turns only.",
            "This dashboard's tiles count every trace in the experiment, as the "
            "built-in charts do with no Trace name filter. The trace alerts count "
            "agent_turn and agent_turn_agui turns only: set the chart's Trace name "
            "filter to those two to compare with an alert.",
        ):
            with self.subTest(line=line[:30]):
                self.assertIn(line, self.text)
        # The population line names this dashboard's tiles, not
        # "these" (which read as the built-in charts above it).
        self.assertNotIn("These tiles", self.text)


if __name__ == "__main__":
    unittest.main()
