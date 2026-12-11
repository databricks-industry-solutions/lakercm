"""The labeled policy questions and the retrieval gate's scoring.

The set (eval/policy_retrieval_set.py) is only useful if each label is right and
each kind means what it says: a "paraphrase" that names the payer, or a
"code_only" question whose code the expected policy doesn't list, would flatter
the score. The gate (eval/policy_retrieval_gate.py) must refuse to compare two
arms that hold different corpora, and must list every question where the arms'
top-4 differ. Its VS side is the archived capture only: the live VS
modes are refused, and no agent source calls Vector Search.

Run from the repo root:
    python3 -m pytest agent_app/tests/test_policy_retrieval_set.py
"""

from __future__ import annotations

import importlib.util
import re
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

_AGENT_APP_DIR = Path(__file__).resolve().parents[1]
_REPO = _AGENT_APP_DIR.parent


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


corpus = _load("w9_corpus", _REPO / "scripts" / "payer_policy_content.py")
qset = _load("w9_qset", _AGENT_APP_DIR / "eval" / "policy_retrieval_set.py")
gate = _load("w9_gate", _AGENT_APP_DIR / "eval" / "policy_retrieval_gate.py")

POLICIES = {p["policy_id"]: p for p in corpus.POLICIES}
QUESTIONS = qset.QUESTIONS


class TestLabeledSet(unittest.TestCase):
    def test_ids_are_unique_and_labels_exist(self):
        qids = [q["qid"] for q in QUESTIONS]
        self.assertEqual(len(qids), len(set(qids)))
        for q in QUESTIONS:
            with self.subTest(qid=q["qid"]):
                self.assertIn(q["expected"], POLICIES)
                for pid in q.get("also_relevant", []):
                    self.assertIn(pid, POLICIES)
                    self.assertNotEqual(pid, q["expected"])
                self.assertIn(q["kind"], qset.KINDS)

    def test_every_policy_has_two_or_three_questions_or_more(self):
        for pid in POLICIES:
            with self.subTest(policy_id=pid):
                n = sum(1 for q in QUESTIONS if q["expected"] == pid)
                self.assertGreaterEqual(n, 2)

    def test_every_kind_is_covered(self):
        for kind in qset.KINDS:
            self.assertGreaterEqual(
                sum(1 for q in QUESTIONS if q["kind"] == kind), 5, kind
            )

    def test_a_paraphrase_names_no_payer_and_no_policy_id(self):
        for q in QUESTIONS:
            if q["kind"] != "paraphrase":
                continue
            with self.subTest(qid=q["qid"]):
                for payer in corpus.FICTIONAL_PAYERS:
                    self.assertNotIn(payer.lower(), q["query"].lower())
                self.assertNotRegex(q["query"], r"POL-")

    def test_a_code_only_question_is_one_code_its_policy_lists(self):
        for q in QUESTIONS:
            if q["kind"] != "code_only":
                continue
            with self.subTest(qid=q["qid"]):
                self.assertRegex(q["query"], r"^[A-Z]?\d{4,5}$")
                codes = {
                    c.strip()
                    for c in POLICIES[q["expected"]]["related_codes"].split(",")
                }
                self.assertIn(q["query"], codes)

    def test_a_two_payer_question_names_its_payer(self):
        for q in QUESTIONS:
            if q["kind"] != "two_payer":
                continue
            with self.subTest(qid=q["qid"]):
                self.assertIn(POLICIES[q["expected"]]["payer"], q["query"])

    def test_no_question_leaks_into_the_corpus_text_verbatim(self):
        # A question copied from the policy text would test string matching.
        for q in QUESTIONS:
            if q["kind"] in ("code_only",):
                continue
            words = re.findall(r"[a-z0-9-]+", q["query"].lower())
            for i in range(len(words) - 7):
                run = " ".join(words[i : i + 8])
                for pol in POLICIES.values():
                    self.assertNotIn(run, pol["content"].lower(), (q["qid"], run))


def _capture(arm, ids_by_qid, corpus_hash="h" * 64, errors=None, scores=None):
    results = []
    for q in QUESTIONS:
        ids = ids_by_qid.get(q["qid"], [q["expected"]])
        rec = {
            "qid": q["qid"],
            "expected": q["expected"],
            "kind": q["kind"],
            "ids": ids,
            "scores": (scores or {}).get(q["qid"], [0.9] * len(ids)),
        }
        if errors and q["qid"] in errors:
            rec.update(ids=[], scores=[], error=errors[q["qid"]])
        results.append(rec)
    return {
        "arm": arm,
        "k": 4,
        "corpus_hash": corpus_hash,
        "corpus_rows": 15,
        "corpus_error": None,
        "results": results,
    }


class TestGateScoring(unittest.TestCase):
    def test_identical_arms_pass_with_nothing_to_explain(self):
        report = gate.compare(
            _capture("vector_search", {}), _capture("lakebase", {}), QUESTIONS
        )
        self.assertEqual(report["verdict"], "pass")
        self.assertEqual(report["explanations_required"], 0)
        self.assertEqual(report["lakebase"]["hit@4"], 1.0)

    def test_a_lower_lakebase_hit_rate_fails_and_is_listed(self):
        miss = {"mri-para": ["POL-VD-PA-014", "POL-OK-PT-021"]}
        report = gate.compare(
            _capture("vector_search", {}), _capture("lakebase", miss), QUESTIONS
        )
        self.assertEqual(report["verdict"], "fail")
        [row] = report["overlap_below_full"]
        self.assertEqual(row["qid"], "mri-para")
        self.assertIsNotNone(row["query"])
        self.assertEqual(row["lakebase"][0][0], "POL-VD-PA-014")

    def test_a_reordered_top4_is_full_overlap(self):
        order = {"mri-direct": ["A", "B", "POL-VD-MRI-001", "C"]}
        rev = {"mri-direct": ["C", "POL-VD-MRI-001", "B", "A"]}
        report = gate.compare(
            _capture("vector_search", order), _capture("lakebase", rev), QUESTIONS
        )
        self.assertEqual(report["explanations_required"], 0)

    def test_a_lakebase_error_fails_even_when_hits_tie(self):
        vs = _capture("vector_search", {}, errors={"mri-para": "PermissionDenied"})
        lb = _capture("lakebase", {}, errors={"mri-para": "embedding_unavailable"})
        report = gate.compare(vs, lb, QUESTIONS)
        self.assertEqual(report["verdict"], "fail")
        self.assertEqual(report["lakebase"]["errors"], 1)

    def test_different_corpora_are_not_compared(self):
        report = gate.compare(
            _capture("vector_search", {}, corpus_hash="a" * 64),
            _capture("lakebase", {}, corpus_hash="b" * 64),
            QUESTIONS,
        )
        self.assertEqual(report["verdict"], "corpus_mismatch")
        self.assertEqual(gate._exit_code(report), 3)
        missing = gate.compare(
            _capture("vector_search", {}, corpus_hash=None),
            _capture("lakebase", {}),
            QUESTIONS,
        )
        self.assertEqual(missing["verdict"], "corpus_mismatch")

    def test_hit_rates_by_kind(self):
        report = gate.compare(
            _capture("vector_search", {}), _capture("lakebase", {}), QUESTIONS
        )
        self.assertEqual(set(report["lakebase"]["by_kind"]), set(qset.KINDS))


class _Doc(SimpleNamespace):
    pass


class FakeTools:
    """Stands in for agent.tools: the seam and the Lakebase corpus read.

    It has no Vector Search client: the gate never asks for one.
    """

    def __init__(self, lb_rows, answer):
        self.lb_rows, self.answer = lb_rows, answer
        self.calls = 0

    def _retrieve_policy_documents(self, query, k):
        self.calls += 1
        ids = self.answer(query)
        if isinstance(ids, Exception):
            raise ids
        return [
            _Doc(metadata={"policy_id": i, "similarity_score": 0.5}) for i in ids[:k]
        ]

    def get_db(self):
        rows = self.lb_rows
        return SimpleNamespace(execute_query_untraced=lambda sql, params: rows)


def _rows():
    return [{f: p[f] for f in gate.STORED_FIELDS} for p in corpus.POLICIES]


def _archived():
    import json

    with open(gate.ARCHIVED_VS_CAPTURE, encoding="utf-8") as f:
        return json.load(f)


class TestGateCapture(unittest.TestCase):
    def _tools(self, lb_answer=None):
        expected = {q["query"]: q["expected"] for q in QUESTIONS}
        return FakeTools(_rows(), lb_answer or (lambda q: [expected[q]]))

    def test_a_lakebase_capture_hashes_its_corpus(self):
        tools = self._tools()
        lb = gate.capture("lakebase", QUESTIONS, tools=tools)
        self.assertEqual((lb["arm"], lb["corpus_rows"]), ("lakebase", 15))
        self.assertEqual(lb["corpus_hash"], gate.corpus_hash(_rows()))
        self.assertEqual(len(lb["results"]), len(QUESTIONS))
        self.assertEqual(tools.calls, len(QUESTIONS))

    def test_an_arm_error_is_recorded_by_class(self):
        class Unavailable(Exception):
            error_class = "empty_corpus"

        tools = self._tools(lb_answer=lambda q: Unavailable())
        lb = gate.capture("lakebase", QUESTIONS[:2], tools=tools)
        self.assertEqual([r["error"] for r in lb["results"]], ["empty_corpus"] * 2)
        self.assertEqual(lb["results"][0]["ids"], [])

    def test_a_stale_lakebase_corpus_is_caught_against_the_archive(self):
        tools = self._tools()
        tools.lb_rows = _rows()
        tools.lb_rows[0] = dict(
            tools.lb_rows[0], content=tools.lb_rows[0]["content"] + " x"
        )
        lb = gate.capture("lakebase", QUESTIONS, tools=tools)
        report = gate.compare(_archived(), lb, QUESTIONS)
        self.assertEqual(report["verdict"], "corpus_mismatch")
        self.assertEqual(gate._exit_code(report), 3)

    def test_harvest_keeps_only_vs_era_policy_spans_with_results(self):
        def span(
            name="retrieve_payer_policy",
            typ="RETRIEVER",
            backend=None,
            ids=("P1",),
            query="q1",
        ):
            attrs = {} if backend is None else {"retrieval.backend": backend}
            outputs = [{"page_content": "x", "metadata": {"policy_id": i}} for i in ids]
            return SimpleNamespace(
                name=name,
                span_type=typ,
                attributes=attrs,
                inputs={"query": query, "num_results": 4},
                outputs=outputs,
            )

        traces = [
            SimpleNamespace(
                info=SimpleNamespace(trace_id="t1"),
                data=SimpleNamespace(
                    spans=[span(), span(name="agent_turn", typ="CHAIN")]
                ),
            ),
            SimpleNamespace(
                info=SimpleNamespace(trace_id="t2"),
                data=SimpleNamespace(spans=[span(backend="lakebase", query="q2")]),
            ),
            SimpleNamespace(
                info=SimpleNamespace(trace_id="t3"),
                data=SimpleNamespace(spans=[span(ids=(), query="q3")]),
            ),
            SimpleNamespace(
                info=SimpleNamespace(trace_id="t4"),
                data=SimpleNamespace(
                    spans=[span(backend="vector_search", query="q4", ids=("P2", "P3"))]
                ),
            ),
        ]
        seen = {}

        def search_traces(**kw):
            seen.update(kw)
            return traces

        out = gate.harvest(
            experiment_ids=["123"],
            mlflow_mod=SimpleNamespace(search_traces=search_traces),
        )
        self.assertEqual(seen["return_type"], "list")
        self.assertEqual(out["traces_scanned"], 4)
        self.assertEqual(
            [(c["trace_id"], c["query"], c["ids"]) for c in out["calls"]],
            [("t1", "q1", ["P1"]), ("t4", "q4", ["P2", "P3"])],
        )

    def test_questions_jsonl(self):
        import contextlib
        import io
        import json

        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            code = gate.main(["questions", "--jsonl"])
        self.assertEqual(code, 0)
        lines = [json.loads(line) for line in buf.getvalue().splitlines()]
        self.assertEqual(len(lines), len(QUESTIONS))
        self.assertEqual(set(lines[0]), {"qid", "query", "expected", "kind"})


class TestArchivedVsCapture(unittest.TestCase):
    """The VS arm's last capture, kept for `compare` once the index is gone.
    It is the gate baseline: dev, after the reseed."""

    def test_it_is_the_capture_w9_passed_against(self):
        vs = _archived()
        self.assertEqual((vs["arm"], vs["k"]), ("vector_search", 4))
        self.assertEqual(vs["corpus_hash"], gate.ARCHIVED_VS_CORPUS_HASH)
        self.assertEqual((vs["corpus_rows"], vs["corpus_error"]), (15, None))
        self.assertEqual(
            sorted(r["qid"] for r in vs["results"]), sorted(q["qid"] for q in QUESTIONS)
        )
        hits = gate._hits(vs["results"], 4)
        self.assertEqual(hits["errors"], 0)
        # Recorded result: hit@1 39/52, hit@4 44/52.
        self.assertEqual(hits["hit@1"], round(39 / 52, 4))
        self.assertEqual(hits["hit@4"], round(44 / 52, 4))

    def test_it_holds_ids_and_scores_only(self):
        # No query text, answers or trace content: the questions live in
        # eval/policy_retrieval_set.py and compare joins them by qid.
        vs = _archived()
        self.assertEqual(
            set(vs),
            {
                "arm",
                "k",
                "captured_at",
                "corpus_hash",
                "corpus_rows",
                "corpus_error",
                "results",
            },
        )
        for r in vs["results"]:
            self.assertEqual(set(r), {"qid", "expected", "kind", "ids", "scores"})

    def test_the_repo_corpus_still_hashes_to_it(self):
        # While this holds, a Lakebase capture of a correctly seeded branch is
        # comparable with the archive. If the corpus changes, compare reports
        # corpus_mismatch (the gate working): there is no VS arm to recapture,
        # so change this pin on purpose, not to make it pass.
        self.assertEqual(gate.corpus_hash(_rows()), gate.ARCHIVED_VS_CORPUS_HASH)

    def test_a_lakebase_capture_compares_offline_against_it(self):
        vs = _archived()
        ids = {r["qid"]: r["ids"] for r in vs["results"]}
        by_query = {q["query"]: ids[q["qid"]] for q in QUESTIONS}
        lb = gate.capture(
            "lakebase", QUESTIONS, tools=FakeTools(_rows(), lambda q: by_query[q])
        )
        report = gate.compare(vs, lb, QUESTIONS)
        self.assertEqual(report["verdict"], "pass", report.get("reason"))
        self.assertEqual(report["explanations_required"], 0)

    def test_compare_runs_on_it_from_the_cli(self):
        import contextlib
        import io
        import json
        import os
        import tempfile

        vs = _archived()
        lb = dict(vs, arm="lakebase")
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "lb.json")
            with open(path, "w", encoding="utf-8") as f:
                json.dump(lb, f)
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                code = gate.main(["compare", gate.ARCHIVED_VS_CAPTURE, path])
        self.assertEqual(code, 0)
        self.assertEqual(json.loads(buf.getvalue())["verdict"], "pass")


class TestLiveVectorSearchModesRetired(unittest.TestCase):
    """The modes that read the live VS index are refused with
    a clear message, before anything is imported or read."""

    def _main(self, argv):
        import contextlib
        import io

        err = io.StringIO()
        with (
            mock.patch.dict(sys.modules, {"agent.tools": None}),
            contextlib.redirect_stderr(err),
        ):
            code = gate.main(argv)
        return code, err.getvalue()

    def test_the_cli_refuses_each_live_vs_mode(self):
        for argv in (
            ["capture", "--arm", "vector_search", "--out", "vs.json"],
            ["paired", "--out", "paired.json"],
            ["replay", "h.json", "--out", "replay.json"],
        ):
            with self.subTest(mode=argv[0]):
                code, err = self._main(argv)
                self.assertEqual(code, gate.RETIRED_EXIT)
                self.assertEqual(code, 2)
                self.assertIn("is retired:", err)
                self.assertIn("w9-vs-capture-dev.json", err)
                self.assertIn("capture --arm lakebase", err)

    def test_the_functions_refuse_too(self):
        tools = FakeTools(_rows(), lambda q: [])
        with self.assertRaises(gate.RetiredMode):
            gate.capture("vector_search", QUESTIONS, tools=tools)
        with self.assertRaises(gate.RetiredMode):
            gate.replay({"calls": []}, tools=tools)
        with self.assertRaises(gate.RetiredMode):
            gate.paired(QUESTIONS, tools=tools)
        self.assertEqual(tools.calls, 0)

    def test_no_vs_reader_is_left_in_the_gate(self):
        for name in ("vector_search_rows", "_vs_value", "_backend"):
            self.assertFalse(hasattr(gate, name), name)


# The live Vector Search SDK surface: the index query and scan, the endpoint API.
_VS_CALL = re.compile(r"\.vector_search_(indexes|endpoints)\b|\b(query|scan)_index\(")


class TestNoAgentCodeReadsVectorSearch(unittest.TestCase):
    """Nothing the agent app ships calls Vector Search. Tests are
    excluded (they assert the absence)."""

    def test_no_vs_call_in_agent_app_sources(self):
        offenders = []
        for path in sorted(_AGENT_APP_DIR.rglob("*.py")):
            rel = path.relative_to(_AGENT_APP_DIR)
            if rel.parts[0] in ("tests", "node_modules", ".venv"):
                continue
            for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
                if _VS_CALL.search(line):
                    offenders.append(f"{rel}:{n}: {line.strip()}")
        self.assertEqual(offenders, [])

    def test_the_pattern_finds_the_retired_calls(self):
        # Proves the scan above can fail.
        for line in (
            "resp = w.vector_search_indexes.query_index(",
            "w.vector_search_indexes.scan_index(index_name=index)",
            "ep = w.vector_search_endpoints.get_endpoint(name)",
        ):
            self.assertRegex(line, _VS_CALL)


if __name__ == "__main__":
    unittest.main()
