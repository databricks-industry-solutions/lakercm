"""The gate's `judge`: the /responses turns' traces, scored offline.

`judge` is how the three arms (VS on dev, Lakebase on the slot, Lakebase on dev)
get their judge counts the same way. These tests build
real MLflow traces in a throwaway sqlite store, in the agent's shape (an
agent_turn root carrying mlflow.trace.session, one retrieve_payer_policy
RETRIEVER span with Document outputs, and the output-less
lakebase.execute_query RETRIEVER spans the agent's other reads emit), then run
the real mlflow.genai.evaluate. Only the two LLM judges are stubbed, with
judges that return what the built-ins return: one assessment per RETRIEVER
span, carrying its span_id. policy_citations_grounded is the real one.

No network. Run from the repo root:
    python3 -m pytest agent_app/tests/test_policy_retrieval_judge.py
"""

from __future__ import annotations

import contextlib
import importlib.util
import io
import json
import os
import shutil
import sys
import tempfile
import unittest
from types import SimpleNamespace
from unittest import mock

_AGENT_APP_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _AGENT_APP_DIR not in sys.path:
    sys.path.insert(0, _AGENT_APP_DIR)


def _missing() -> list[str]:
    out = []
    for mod in ("mlflow", "pandas"):
        try:
            if importlib.util.find_spec(mod) is None:
                out.append(mod)
        except (ImportError, ValueError):
            out.append(mod)
    return out


_MISSING = _missing()

if not _MISSING:
    from eval import policy_retrieval_gate as gate
    from eval.policy_retrieval_set import QUESTIONS


def _fake_groundedness(*, trace):
    """Like RetrievalGroundedness: one feedback per top-level RETRIEVER span."""
    from mlflow.entities import Feedback
    from mlflow.genai.utils.trace_utils import extract_retrieval_context_from_trace

    out = []
    for span_id, chunks in extract_retrieval_context_from_trace(trace).items():
        fb = Feedback(
            name="retrieval_groundedness",
            value="yes" if chunks else "no",
            rationale=f"{len(chunks)} chunks",
        )
        fb.span_id = span_id
        out.append(fb)
    return out


def _fake_relevance(*, trace):
    """Like RetrievalRelevance: per span, a precision feedback then one per
    chunk. Here the first chunk is relevant and the rest aren't."""
    from mlflow.entities import Feedback
    from mlflow.genai.utils.trace_utils import extract_retrieval_context_from_trace

    out = []
    for span_id, chunks in extract_retrieval_context_from_trace(trace).items():
        per_chunk = []
        for i, _ in enumerate(chunks):
            fb = Feedback(
                name="retrieval_relevance",
                value="yes" if i == 0 else "no",
                rationale=f"chunk {i}",
                metadata={"chunk_index": i},
            )
            fb.span_id = span_id
            per_chunk.append(fb)
        if not per_chunk:
            continue
        precision = Feedback(
            name="retrieval_relevance/precision",
            value=sum(f.value == "yes" for f in per_chunk) / len(per_chunk),
        )
        precision.span_id = span_id
        out.extend([precision, *per_chunk])
    return out


@unittest.skipIf(_MISSING, f"needs {_MISSING}")
class TestJudgeOnRealTraces(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import mlflow
        from mlflow.entities import Document, SpanType

        cls._env = mock.patch.dict(os.environ, {"MLFLOW_DISABLE_TELEMETRY": "true"})
        cls._env.start()
        cls.mlflow = mlflow
        cls._prev_uri = mlflow.get_tracking_uri()
        cls._tmp = tempfile.mkdtemp()
        mlflow.set_tracking_uri(f"sqlite:///{cls._tmp}/judge.db")
        # Artifact roots in the temp dir: the sqlite store's default is ./mlruns
        # under the cwd. judge() then finds w9-judge instead of creating it.
        for name in ("agent-traces", "w9-judge"):
            mlflow.create_experiment(name, artifact_location=f"{cls._tmp}/{name}")
        cls.source_id = mlflow.set_experiment("agent-traces").experiment_id

        cls.q = QUESTIONS[:6]
        exp = [q["expected"] for q in cls.q]
        other = next(q["expected"] for q in QUESTIONS if q["expected"] not in exp)

        def turn(cid, answer, policy_outputs, extra_policy_span=False, attrs=None):
            with mlflow.start_span(name="agent_turn", span_type=SpanType.CHAIN) as root:
                mlflow.update_current_trace(metadata={gate.SESSION_KEY: cid})
                root.set_inputs({"input": [{"role": "user", "content": cid}]})
                # The agent's other Lakebase reads: RETRIEVER-typed, no outputs.
                # One before and one after the policy lookup, so taking the
                # first or the last assessment would pick the wrong span.
                with mlflow.start_span(
                    name="lakebase.execute_query", span_type=SpanType.RETRIEVER
                ):
                    pass
                for _ in range(2 if extra_policy_span else 1):
                    with mlflow.start_span(
                        name="retrieve_payer_policy", span_type=SpanType.RETRIEVER
                    ) as span:
                        span.set_inputs({"query": cid, "num_results": 4})
                        span.set_attributes(attrs or {})
                        span.set_outputs(policy_outputs)
                with mlflow.start_span(
                    name="lakebase.execute_query", span_type=SpanType.RETRIEVER
                ):
                    pass
                root.set_outputs(
                    {"messages": [{"role": "assistant", "content": answer}]}
                )

        def docs(*ids):
            return [
                Document(page_content=f"text of {i}", metadata={"policy_id": i})
                for i in ids
            ]

        # q0: cites the expected policy, which ranked first.
        turn(
            "w9-c0",
            f"Per {exp[0]}, prior authorization is required.",
            docs(exp[0], other),
        )
        # q1: cites a policy that was never retrieved (fabricated).
        turn("w9-c1", f"Per {other}, it is covered.", docs(exp[1]))
        # q2: two policy lookups in one turn: listed, not scored.
        turn("w9-c2", f"Per {exp[2]}.", docs(exp[2]), extra_policy_span=True)
        # q3: no trace at all (the turn timed out before the agent ran).
        # q4: the Lakebase arm raised: the span has no documents.
        turn(
            "w9-c4",
            "Policy search is unavailable.",
            [],
            attrs={
                "retrieval.backend": "lakebase",
                "retrieval.error_class": "lakebase_error",
            },
        )
        if hasattr(mlflow, "flush_trace_async_logging"):
            mlflow.flush_trace_async_logging()

        cls.turns_path = os.path.join(cls._tmp, "turns.jsonl")
        lines = [
            {
                "qid": cls.q[0]["qid"],
                "conversation_id": "w9-c0",
                "done": True,
                "seconds": 3.1,
            },
            {"qid": cls.q[1]["qid"], "conversation_id": "w9-c1", "done": True},
            {"qid": cls.q[2]["qid"], "conversation_id": "w9-c2"},
            {"qid": cls.q[3]["qid"], "conversation_id": "w9-c3", "error": "timeout"},
            {"qid": cls.q[4]["qid"], "conversation_id": "w9-c4"},
            {"qid": cls.q[5]["qid"]},
            {"qid": cls.q[0]["qid"], "conversation_id": "w9-c0-again"},
        ]
        with open(cls.turns_path, "w", encoding="utf-8") as f:
            for line in lines:
                f.write(json.dumps(line) + "\n")
            f.write("not json\n")

        judges = {
            "retrieval_groundedness": _fake_groundedness,
            "retrieval_relevance": _fake_relevance,
        }
        with contextlib.redirect_stdout(io.StringIO()):
            cls.report = gate.judge(
                gate.read_turns(cls.turns_path),
                experiment_ids=[cls.source_id],
                eval_experiment="w9-judge",
                judges=judges,
            )
        cls.by_qid = {r["qid"]: r for r in cls.report["results"]}
        cls.skipped = {
            (s["qid"], s["line"]): s["reason"] for s in cls.report["not_scored"]
        }

        # Again with the REAL RetrievalGroundedness / RetrievalRelevance classes;
        # only their model calls are stubbed. The span ids, chunk indexes and
        # precision are then MLflow's own.
        from mlflow.entities import Feedback

        def is_grounded(request, response, context, name, **kw):
            return Feedback(name=name, value="yes" if context else "no")

        def structured(model, chat_invoker, decision_invoke_params):
            doc = decision_invoke_params["state"]["doc"]
            return Feedback(
                name=decision_invoke_params["assessment_name"],
                value="no" if doc == f"text of {other}" else "yes",
            )

        with (
            mock.patch("mlflow.genai.judges.is_grounded", is_grounded),
            mock.patch(
                "mlflow.genai.scorers.builtin_scorers._invoke_structured_builtin_judge",
                structured,
            ),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            cls.builtin_report = gate.judge(
                gate.read_turns(cls.turns_path),
                experiment_ids=[cls.source_id],
                eval_experiment="w9-judge",
            )
        cls.builtin_by_qid = {r["qid"]: r for r in cls.builtin_report["results"]}

    @classmethod
    def tearDownClass(cls):
        cls.mlflow.set_tracking_uri(cls._prev_uri)
        cls._env.stop()
        shutil.rmtree(cls._tmp, ignore_errors=True)

    def test_evaluate_ran_in_its_own_experiment(self):
        self.assertIsNone(self.report["evaluate_error"])
        self.assertIsNotNone(self.report["eval_run_id"])
        self.assertNotEqual(self.report["eval_experiment"]["id"], self.source_id)

    def test_only_the_two_well_formed_turns_are_scored(self):
        self.assertEqual(self.report["turns"], 8)
        self.assertEqual(self.report["scored"], 2)
        self.assertEqual(set(self.by_qid), {self.q[0]["qid"], self.q[1]["qid"]})

    def test_the_turn_carries_its_span_ids_and_expected_id(self):
        r = self.by_qid[self.q[0]["qid"]]
        self.assertEqual(r["conversation_id"], "w9-c0")
        self.assertEqual(r["expected"], self.q[0]["expected"])
        self.assertEqual(r["policy_ids"][0], self.q[0]["expected"])
        self.assertEqual(r["expected_rank"], 1)
        self.assertTrue(r["expected_in_top_k"])
        self.assertEqual(r["turn"], {"done": True, "seconds": 3.1})
        miss = self.by_qid[self.q[1]["qid"]]
        self.assertEqual(miss["policy_ids"], [self.q[1]["expected"]])

    def test_citations_judge_is_the_real_one(self):
        good = self.by_qid[self.q[0]["qid"]]["scores"]["policy_citations_grounded"]
        bad = self.by_qid[self.q[1]["qid"]]["scores"]["policy_citations_grounded"]
        self.assertIs(good["value"], True)
        self.assertIs(bad["value"], False)
        self.assertIn("NOT retrieved", bad["rationale"])

    def test_groundedness_is_read_off_the_policy_span_only(self):
        # The trace's lakebase.execute_query span has no documents, and the
        # stub judges it "no". Taking that one would fail every turn.
        rec = self.by_qid[self.q[0]["qid"]]["scores"]["retrieval_groundedness"]
        self.assertEqual(rec["value"], "yes")
        self.assertEqual(rec["rationale"], "2 chunks")
        self.assertIsNone(rec["error"])

    def test_relevance_precision_and_chunks_map_to_policy_ids(self):
        r = self.by_qid[self.q[0]["qid"]]
        rec = r["scores"]["retrieval_relevance"]
        self.assertEqual(rec["value"], 0.5)
        self.assertEqual([c["policy_id"] for c in rec["chunks"]], r["policy_ids"])
        self.assertEqual([c["value"] for c in rec["chunks"]], ["yes", "no"])

    def test_unscored_turns_are_listed_with_reasons(self):
        reasons = list(self.skipped.values())
        self.assertIn(
            "2 retrieve_payer_policy RETRIEVER spans (need exactly 1)",
            self.skipped[(self.q[2]["qid"], 3)],
        )
        self.assertEqual(
            self.skipped[(self.q[3]["qid"], 4)],
            "no trace with this mlflow.trace.session",
        )
        self.assertEqual(
            self.skipped[(self.q[4]["qid"], 5)],
            "the retrieve_payer_policy span returned no documents",
        )
        self.assertEqual(
            self.skipped[(self.q[5]["qid"], 6)], "missing qid or conversation_id"
        )
        self.assertEqual(self.skipped[(self.q[0]["qid"], 7)], "duplicate qid")
        self.assertTrue(any(r.startswith("not JSON") for r in reasons))
        self.assertEqual(len(self.report["not_scored"]), 6)

    def test_excluded_qids_are_listed_for_the_arm_comparison(self):
        # q0's duplicate line is listed in not_scored, but q0 itself was scored.
        self.assertEqual(
            self.report["excluded_qids"],
            sorted({self.q[i]["qid"] for i in (2, 3, 4, 5)}),
        )

    def test_the_failed_retrieval_keeps_its_error_class(self):
        (row,) = [s for s in self.report["not_scored"] if s["qid"] == self.q[4]["qid"]]
        self.assertEqual(row["error_class"], "lakebase_error")
        self.assertEqual(row["backend"], "lakebase")
        no_trace = [
            s for s in self.report["not_scored"] if s["qid"] == self.q[3]["qid"]
        ]
        self.assertEqual(no_trace[0]["error"], "timeout")

    def test_summary_counts_and_failing_qids(self):
        s = self.report["summary"]
        self.assertEqual(s["policy_citations_grounded"]["scored"], 2)
        self.assertEqual(s["policy_citations_grounded"]["passed"], 1)
        self.assertEqual(
            s["policy_citations_grounded"]["failing_qids"], [self.q[1]["qid"]]
        )
        self.assertEqual(s["retrieval_groundedness"]["passed"], 2)
        self.assertEqual(s["retrieval_groundedness"]["failing_qids"], [])
        self.assertEqual(s["retrieval_relevance"]["passed"], 2)
        # q0: 1 of 2 chunks relevant; q1: 1 of 1.
        self.assertEqual(s["retrieval_relevance"]["mean_precision"], 0.75)

    def test_the_agents_own_traces_get_no_assessments(self):
        traces = self.mlflow.search_traces(
            locations=[self.source_id], return_type="list"
        )
        self.assertEqual(len(traces), 4)
        for t in traces:
            self.assertEqual(t.info.assessments, [], t.info.trace_id)

    def test_the_eval_run_holds_the_judged_clones(self):
        clones = self.mlflow.search_traces(
            locations=[self.report["eval_experiment"]["id"]],
            run_id=self.report["eval_run_id"],
            return_type="list",
        )
        sessions = sorted(c.info.trace_metadata.get(gate.SESSION_KEY) for c in clones)
        self.assertEqual(sessions, ["w9-c0", "w9-c1"])
        names = {a.name for c in clones for a in c.info.assessments}
        self.assertTrue(
            {"policy_citations_grounded", "retrieval_groundedness"} <= names, names
        )

    def test_the_real_builtin_judges_are_read_off_the_policy_span(self):
        self.assertIsNone(self.builtin_report["evaluate_error"])
        r = self.builtin_by_qid[self.q[0]["qid"]]
        # is_grounded said "no" for both empty lakebase.execute_query spans.
        self.assertEqual(r["scores"]["retrieval_groundedness"]["value"], "yes")
        rel = r["scores"]["retrieval_relevance"]
        self.assertEqual(rel["value"], 0.5)
        self.assertEqual(
            [(c["policy_id"], c["value"]) for c in rel["chunks"]],
            [(r["policy_ids"][0], "yes"), (r["policy_ids"][1], "no")],
        )
        s = self.builtin_report["summary"]
        self.assertEqual(s["retrieval_groundedness"]["passed"], 2)
        self.assertEqual(s["retrieval_relevance"]["mean_precision"], 0.75)
        self.assertEqual(s["policy_citations_grounded"]["passed"], 1)

    def test_refuses_to_evaluate_into_the_agents_experiment(self):
        with self.assertRaises(SystemExit):
            gate.judge(
                gate.read_turns(self.turns_path),
                experiment_ids=[self.source_id],
                eval_experiment="agent-traces",
                judges={
                    "retrieval_groundedness": _fake_groundedness,
                    "retrieval_relevance": _fake_relevance,
                },
            )


def _has_rag_eval() -> bool:
    try:
        return importlib.util.find_spec("databricks.rag_eval") is not None
    except (ImportError, ValueError):
        return False


@unittest.skipIf(_MISSING or not _has_rag_eval(), "needs mlflow + databricks-agents")
class TestManagedRelevanceJudge(unittest.TestCase):
    """RetrievalRelevance on its Databricks-managed path (model "databricks", the
    default on dev's tracking URI), as the VS-arm run used it. The real
    databricks.rag_eval code scores each chunk on a thread pool and returns the
    verdicts in the order the calls finish. Only the judge service
    client is stubbed. Its calls finish last chunk first, and it gives no rating
    for the fourth chunk."""

    IDS = ("P-A", "P-B", "P-C", "P-D")

    @classmethod
    def setUpClass(cls):
        import time

        import mlflow
        from databricks.rag_eval import context as rag_context
        from databricks.rag_eval.evaluation import entities
        from mlflow.entities import Document, SpanType
        from mlflow.genai.scorers import RetrievalRelevance

        cls._env = mock.patch.dict(os.environ, {"MLFLOW_DISABLE_TELEMETRY": "true"})
        cls._env.start()
        cls.mlflow = mlflow
        cls._prev_uri = mlflow.get_tracking_uri()
        cls._tmp = tempfile.mkdtemp()
        mlflow.set_tracking_uri(f"sqlite:///{cls._tmp}/judge.db")
        for name in ("agent-traces", "w9-judge"):
            mlflow.create_experiment(name, artifact_location=f"{cls._tmp}/{name}")
        source_id = mlflow.set_experiment("agent-traces").experiment_id

        q = QUESTIONS[0]
        with mlflow.start_span(name="agent_turn", span_type=SpanType.CHAIN) as root:
            mlflow.update_current_trace(metadata={gate.SESSION_KEY: "w9-m0"})
            root.set_inputs({"input": [{"role": "user", "content": "w9-m0"}]})
            with mlflow.start_span(
                name="retrieve_payer_policy", span_type=SpanType.RETRIEVER
            ) as span:
                span.set_inputs({"query": "w9-m0", "num_results": 4})
                span.set_outputs(
                    [
                        Document(page_content=f"text of {i}", metadata={"policy_id": i})
                        for i in cls.IDS
                    ]
                )
            root.set_outputs({"messages": [{"role": "assistant", "content": "ok"}]})
        if hasattr(mlflow, "flush_trace_async_logging"):
            mlflow.flush_trace_async_logging()

        n = len(cls.IDS)

        def get_assessment(eval_item, config, experiment_id=None):
            (chunk,) = eval_item.retrieval_context.chunks
            pos = [f"text of {i}" for i in cls.IDS].index(chunk.content)
            if pos == n - 1:
                return []  # no rating: the judge leaves this chunk out
            time.sleep(0.15 * (n - pos))  # P-C finishes first, P-A last
            rating = entities.Rating.value(
                categorical_value="yes" if cls.IDS[pos] == "P-C" else "no",
                rationale=f"about {chunk.content}",
            )
            return [
                entities.PerChunkAssessmentResult(
                    assessment_name=config.assessment_name,
                    assessment_source=entities.AssessmentSource.builtin(),
                    positional_rating={1: rating},
                )
            ]

        client = SimpleNamespace(get_assessment=get_assessment)
        fake_context = SimpleNamespace(
            build_managed_rag_client=lambda: client,
            get_mlflow_experiment_id=lambda: None,
        )
        cls.raw = []
        judge = RetrievalRelevance()

        def relevance(*, trace):
            out = judge(trace=trace)
            cls.raw.extend(out)
            return out

        with (
            mock.patch(
                "mlflow.genai.scorers.builtin_scorers.get_default_model",
                return_value="databricks",
            ),
            mock.patch.object(rag_context, "_context_singleton", fake_context),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            cls.report = gate.judge(
                [{"_line": 1, "qid": q["qid"], "conversation_id": "w9-m0"}],
                experiment_ids=[source_id],
                eval_experiment="w9-judge",
                judges={
                    "retrieval_groundedness": _fake_groundedness,
                    "retrieval_relevance": relevance,
                },
            )

    @classmethod
    def tearDownClass(cls):
        cls.mlflow.set_tracking_uri(cls._prev_uri)
        cls._env.stop()
        shutil.rmtree(cls._tmp, ignore_errors=True)

    def test_the_judge_really_returned_them_out_of_span_order(self):
        # Otherwise this class proves nothing.
        keys = [
            (fb.metadata or {}).get("span_output_key")
            for fb in self.raw
            if fb.name == "retrieval_relevance"
        ]
        self.assertEqual(keys, ["3", "2", "1"])

    def test_each_verdict_carries_the_policy_id_of_the_chunk_it_scored(self):
        self.assertIsNone(self.report["evaluate_error"])
        (r,) = self.report["results"]
        rel = r["scores"]["retrieval_relevance"]
        self.assertEqual(
            [
                (c["chunk_index"], c["policy_id"], c["value"], c["rationale"])
                for c in rel["chunks"]
            ],
            [
                (0, "P-A", "no", "about text of P-A"),
                (1, "P-B", "no", "about text of P-B"),
                (2, "P-C", "yes", "about text of P-C"),
            ],
        )
        self.assertAlmostEqual(rel["value"], 1 / 3)
        self.assertEqual(r["policy_ids"], list(self.IDS))


@unittest.skipIf(_MISSING, f"needs {_MISSING}")
class TestJudgeUnits(unittest.TestCase):
    def _span(self, name="retrieve_payer_policy", ids=("P-1",), span_id="s1"):
        return SimpleNamespace(
            name=name,
            span_type="RETRIEVER",
            span_id=span_id,
            attributes={},
            outputs=[{"page_content": "x", "metadata": {"policy_id": i}} for i in ids],
        )

    def test_a_uc_stored_trace_is_not_judged(self):
        trace = SimpleNamespace(
            info=SimpleNamespace(
                trace_id="t1",
                trace_location=SimpleNamespace(uc_schema="cat.sch"),
            ),
            data=SimpleNamespace(spans=[self._span()]),
        )
        fake = SimpleNamespace(
            get_experiment_by_name=lambda name: None,
            search_traces=lambda **kw: [trace],
        )
        report = gate.judge(
            [{"_line": 1, "qid": QUESTIONS[0]["qid"], "conversation_id": "c1"}],
            experiment_ids=["1"],
            eval_experiment="w9-judge",
            mlflow_mod=fake,
        )
        self.assertEqual(report["scored"], 0)
        self.assertIn("UC table", report["not_scored"][0]["reason"])

    def test_the_session_filter_is_the_metadata_key(self):
        seen = {}

        def search_traces(**kw):
            seen.update(kw)
            return []

        fake = SimpleNamespace(
            get_experiment_by_name=lambda name: None, search_traces=search_traces
        )
        gate.judge(
            [{"_line": 1, "qid": QUESTIONS[0]["qid"], "conversation_id": "w9-x-1"}],
            experiment_ids=["7"],
            eval_experiment="w9-judge",
            mlflow_mod=fake,
        )
        self.assertEqual(
            seen["filter_string"], "metadata.`mlflow.trace.session` = 'w9-x-1'"
        )
        self.assertEqual(seen["locations"], ["7"])

    def test_a_quote_in_the_conversation_id_is_refused_not_searched(self):
        fake = SimpleNamespace(
            get_experiment_by_name=lambda name: None,
            search_traces=lambda **kw: self.fail("searched"),
        )
        report = gate.judge(
            [{"_line": 1, "qid": QUESTIONS[0]["qid"], "conversation_id": "a' OR 1=1"}],
            experiment_ids=["7"],
            eval_experiment="w9-judge",
            mlflow_mod=fake,
        )
        self.assertIn("quote", report["not_scored"][0]["reason"])

    def _chunk_fb(self, value, **metadata):
        return SimpleNamespace(
            name="retrieval_relevance", value=value, span_id="s1", metadata=metadata
        )

    def test_managed_judge_chunks_map_by_their_position_not_list_order(self):
        # The managed judge returns chunks in the order its calls finished,
        # each with a 1-based span_output_key.
        span = self._span(ids=("P-1", "P-2", "P-3"))
        trace = SimpleNamespace(data=SimpleNamespace(spans=[span]))
        fbs = [
            SimpleNamespace(
                name="retrieval_relevance/precision", value=1 / 3, span_id="s1"
            ),
            self._chunk_fb("yes", span_output_key="3"),
            self._chunk_fb("no", span_output_key="1"),
            self._chunk_fb("no", span_output_key="2"),
        ]
        rec = gate._relevance_record(fbs, trace)
        self.assertEqual(
            [(c["chunk_index"], c["policy_id"], c["value"]) for c in rec["chunks"]],
            [(0, "P-1", "no"), (1, "P-2", "no"), (2, "P-3", "yes")],
        )

    def test_a_chunk_the_judge_left_out_shifts_nothing(self):
        span = self._span(ids=("P-1", "P-2", "P-3"))
        trace = SimpleNamespace(data=SimpleNamespace(spans=[span]))
        fbs = [
            self._chunk_fb("yes", span_output_key="3"),
            self._chunk_fb("no", span_output_key="1"),
        ]
        rec = gate._relevance_record(fbs, trace)
        self.assertEqual(
            [(c["policy_id"], c["value"]) for c in rec["chunks"]],
            [("P-1", "no"), ("P-3", "yes")],
        )

    def test_oss_chunk_index_is_zero_based(self):
        span = self._span(ids=("P-1", "P-2"))
        trace = SimpleNamespace(data=SimpleNamespace(spans=[span]))
        fbs = [
            self._chunk_fb("no", chunk_index=1),
            self._chunk_fb("yes", chunk_index=0),
        ]
        rec = gate._relevance_record(fbs, trace)
        self.assertEqual(
            [(c["policy_id"], c["value"]) for c in rec["chunks"]],
            [("P-1", "yes"), ("P-2", "no")],
        )

    def test_a_chunk_with_no_index_is_not_given_a_policy_id(self):
        span = self._span(ids=("P-1", "P-2"))
        trace = SimpleNamespace(data=SimpleNamespace(spans=[span]))
        fbs = [
            self._chunk_fb("yes"),
            self._chunk_fb("no", span_output_key="x"),
            self._chunk_fb("no", span_output_key="9"),
            self._chunk_fb("no", span_output_key="2"),
        ]
        rec = gate._relevance_record(fbs, trace)
        self.assertEqual(
            [(c["chunk_index"], c["policy_id"]) for c in rec["chunks"]],
            [(1, "P-2"), (None, None), (None, None), (None, None)],
        )

    def test_a_doc_without_a_policy_id_keeps_its_slot(self):
        span = self._span(ids=("P-1", "P-2"))
        span.outputs.insert(0, {"page_content": "x", "metadata": {}})
        trace = SimpleNamespace(data=SimpleNamespace(spans=[span]))
        rec = gate._relevance_record(
            [self._chunk_fb("yes", span_output_key="3")], trace
        )
        self.assertEqual(rec["chunks"][0]["policy_id"], "P-2")

    def test_no_assessment_on_the_policy_span_is_an_error_not_a_pass(self):
        trace = SimpleNamespace(data=SimpleNamespace(spans=[self._span()]))
        other = SimpleNamespace(
            name="retrieval_groundedness", value="yes", span_id="s9"
        )
        rec = gate._groundedness_record([other], trace)
        self.assertIsNone(rec["value"])
        self.assertIn("0 retrieval_groundedness", rec["error"])
        self.assertIsNone(gate._passed("retrieval_groundedness", rec))

    def test_cli_wires_the_judge(self):
        tmp = tempfile.mkdtemp()
        try:
            turns = os.path.join(tmp, "turns.jsonl")
            out = os.path.join(tmp, "judge.json")
            with open(turns, "w", encoding="utf-8") as f:
                f.write(json.dumps({"qid": "q", "conversation_id": "c"}) + "\n")
            with mock.patch.object(
                gate, "judge", return_value={"evaluate_error": None}
            ) as j:
                with contextlib.redirect_stderr(io.StringIO()):
                    code = gate.main(
                        [
                            "judge",
                            turns,
                            "--experiment-id",
                            "42",
                            "--eval-experiment",
                            "/Users/me/w9-judge",
                            "--out",
                            out,
                        ]
                    )
            self.assertEqual(code, 0)
            args, kwargs = j.call_args
            self.assertEqual(
                args[0], [{"_line": 1, "qid": "q", "conversation_id": "c"}]
            )
            self.assertEqual(kwargs["experiment_ids"], ["42"])
            self.assertEqual(kwargs["eval_experiment"], "/Users/me/w9-judge")
            with open(out, encoding="utf-8") as f:
                self.assertEqual(json.load(f)["turns_file"], turns)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)


def _scored(qid, citations, grounded, precision, precision_error=None):
    return {
        "qid": qid,
        "scores": {
            "policy_citations_grounded": {"value": citations, "error": None},
            "retrieval_groundedness": {"value": grounded, "error": None},
            "retrieval_relevance": {
                "value": precision,
                "error": precision_error,
                "chunks": [],
            },
        },
    }


@unittest.skipIf(_MISSING, f"needs {_MISSING}")
class TestJudgeCompare(unittest.TestCase):
    """Arms are compared only on qids both scored."""

    def setUp(self):
        self.vs = {
            "eval_run_id": "r-vs",
            "results": [
                _scored("q1", True, "yes", 0.5),
                _scored("q2", False, "yes", None, precision_error="judge timed out"),
                _scored("q3", True, "yes", 1.0),
            ],
            "not_scored": [{"qid": "q4", "reason": "2 retrieve_payer_policy spans"}],
        }
        self.lb = {
            "eval_run_id": "r-lb",
            "results": [
                _scored("q1", False, "no", 0.25),
                _scored("q2", True, "no", 0.5),
                _scored("q4", True, "yes", 1.0),
            ],
            "not_scored": [{"qid": "q3", "reason": "no trace"}],
        }
        self.out = gate.compare_judges(self.vs, self.lb)

    def test_only_qids_scored_in_both_arms_count(self):
        self.assertEqual(self.out["common_qids"], 2)
        self.assertEqual(self.out["excluded"]["baseline"]["scored_only_here"], ["q3"])
        self.assertEqual(self.out["excluded"]["candidate"]["scored_only_here"], ["q4"])
        self.assertEqual(
            self.out["excluded"]["candidate"]["not_scored"],
            [{"qid": "q3", "reason": "no trace"}],
        )

    def test_a_swap_is_within_tolerance_and_both_qids_are_named(self):
        c = self.out["judges"]["policy_citations_grounded"]
        self.assertEqual((c["baseline_passed"], c["candidate_passed"]), (1, 1))
        self.assertTrue(c["within_tolerance"])
        self.assertEqual(c["newly_failing"], ["q1"])
        self.assertEqual(c["newly_passing"], ["q2"])

    def test_two_lost_questions_are_outside_the_one_question_tolerance(self):
        g = self.out["judges"]["retrieval_groundedness"]
        self.assertEqual(g["delta"], -2)
        self.assertFalse(g["within_tolerance"])
        self.assertEqual(g["newly_failing"], ["q1", "q2"])

    def test_a_judge_error_on_one_arm_drops_that_qid_for_that_judge(self):
        r = self.out["judges"]["retrieval_relevance"]
        self.assertEqual(r["compared"], 1)
        self.assertEqual(r["not_compared_qids"], ["q2"])
        self.assertTrue(r["within_tolerance"])

    def test_cli(self):
        tmp = tempfile.mkdtemp()
        try:
            paths = []
            for name, rep in (("vs", self.vs), ("lb", self.lb)):
                paths.append(os.path.join(tmp, f"{name}.json"))
                with open(paths[-1], "w", encoding="utf-8") as f:
                    json.dump(rep, f)
            out = os.path.join(tmp, "cmp.json")
            with contextlib.redirect_stderr(io.StringIO()):
                code = gate.main(["judge-compare", *paths, "--out", out])
            self.assertEqual(code, 0)
            with open(out, encoding="utf-8") as f:
                self.assertEqual(json.load(f)["candidate_run"], "r-lb")
        finally:
            shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()
