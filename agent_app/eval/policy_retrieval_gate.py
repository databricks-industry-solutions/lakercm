"""Retrieval gate: does the Lakebase arm retrieve at least as well as VS?

Runs every labeled question (eval/policy_retrieval_set.py) through the agent's
own seam, `agent.tools._retrieve_policy_documents(query, k)`, once per backend,
in ONE process with the same query strings, and scores each arm against the
expected policy id.

  pass  =  Lakebase hit@4 >= Vector Search hit@4
           and the two arms hold the same corpus (hashes match)
           and the Lakebase arm raised on no question
  every question whose top-4 sets differ (overlap@4 < 4/4) is listed with both
  rankings and scores, to be explained in the PR; the report flags it.

The Vector Search arm is retired. The agent has no VS backend any
more and the endpoints are being removed, so the modes that read the live index
are refused with a message, exit code 2: `capture --arm vector_search`,
`paired` and `replay`. What stays works offline: the archived VS capture,
ARCHIVED_VS_CAPTURE (baselines/w9-vs-capture-dev.json, corpus hash
ARCHIVED_VS_CORPUS_HASH), `capture --arm lakebase`, `compare` and
`judge-compare`, plus `questions`, `harvest` and `judge`, which never read the
index. To check the Lakebase arm against VS now:
`compare <ARCHIVED_VS_CAPTURE> lb.json`.

The corpus check. The VS index was a frozen baseline once its provision hook
was gone, so a comparison means something only if both arms embed the same 15
rows. Each capture hashes the rows it can retrieve (Lakebase: SELECT over
public.policy_chunks; the VS capture read its index with scan_index) with
corpus_hash below, the same function as
reviewer_app/services/policy_corpus.corpus_hash (a scripts/ test checks they
agree). `compare` refuses when the hashes differ or one is missing, so a
Lakebase capture of a changed corpus can't be scored against the archive.

Real agent queries. `harvest` reads the
search_payer_policy query strings out of recorded traces, from the inputs of
their retrieve_payer_policy RETRIEVER spans, along with the policy ids VS
returned on that turn. Only VS-era spans are taken (retrieval.backend absent or
vector_search). `replay`, which ran each harvested string through both arms, is
retired with the VS arm.

The judges are reported, not gated. The same questions go through
the deployed agent's /responses, one conversation each (the e2e harness's
--ask-file mode sends w9-questions.jsonl's `message` verbatim). `judge` then
scores those turns offline, the same way on every arm:
it finds each turn's trace by mlflow.trace.session = conversation_id, keeps the
turns with exactly one retrieve_payer_policy RETRIEVER span that returned
documents, and runs policy_citations_grounded, RetrievalGroundedness and
RetrievalRelevance through mlflow.genai.evaluate. The two built-in judges score
every RETRIEVER span in a trace, and the agent's other Lakebase reads emit
output-less `lakebase.execute_query` spans typed UNKNOWN, so only the
assessment on the policy span is taken. A turn that can't be scored is
listed with its reason.

`judge` WRITES to --eval-experiment, never to the agent's experiment: evaluate
always starts a run, and because the eval experiment is a different one, it
clones each judged trace into it and logs the assessments on the clones. The
eval experiment is created if it doesn't exist, and `judge` refuses to run
when it is one of the source experiments.

Usage, from agent_app/ with a target's agent environment (DATABRICKS_HOST or a
profile, DATABRICKS_CATALOG, LAKERCM_SCHEMA, and for the Lakebase arm PGHOST,
PGUSER, ENDPOINT_NAME). Read-only on both backends.

  python -m eval.policy_retrieval_gate capture --arm lakebase --out lb.json
  python -m eval.policy_retrieval_gate compare \\
      eval/baselines/w9-vs-capture-dev.json lb.json --out report.json
  python -m eval.policy_retrieval_gate questions --jsonl > questions.jsonl
  python -m eval.policy_retrieval_gate harvest --experiment-name /Shared/... --out h.json
  python -m eval.policy_retrieval_gate judge turns.jsonl \\
      --experiment-name /Shared/... --eval-experiment /Users/<me>/w9-judge \\
      --out judge.json
  python -m eval.policy_retrieval_gate judge-compare vs-judge.json lb-judge.json \\
      --out judge-compare.json

`judge-compare` compares two arms' judge reports only on the qids both scored,
and lists each arm's excluded qids. Within tolerance = the Lakebase arm passes
at most one fewer question per judge.

Exit codes: 0 pass (or a capture, harvest, judge or judge-compare that
finished), 1 fail (or a judge whose evaluate raised), 2 a retired live VS mode
(nothing ran), 3 corpus mismatch or unknown (no comparison made).
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import os
import sys
from typing import Optional, Sequence

K = 4
# The arms a report compares. Only "lakebase" can still be captured.
ARMS = ("vector_search", "lakebase")
LIVE_ARMS = ("lakebase",)

# The VS arm's last capture, kept for `compare`: `capture --arm
# vector_search` on dev on 2026-11-24 after the reseed, 15 rows, 52 results,
# 0 errors. The gate passed against it. Its corpus hash is the
# repo corpus's at the time the VS arm was retired (a test checks both).
ARCHIVED_VS_CAPTURE = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "baselines", "w9-vs-capture-dev.json"
)
ARCHIVED_VS_CORPUS_HASH = (
    "0b92dfec36accd6cab94bb562afaaf093a27ac40f80890b2dd2cf7e6c3dae847"
)
RETIRED_EXIT = 2


class RetiredMode(RuntimeError):
    """A mode that would read the live Vector Search index."""


def _retired(mode: str) -> RetiredMode:
    return RetiredMode(
        f"{mode} is retired: the agent no longer has a Vector Search "
        "arm and its endpoints are being removed, so nothing reads the live "
        "index. The archived VS capture is "
        f"agent_app/eval/baselines/{os.path.basename(ARCHIVED_VS_CAPTURE)} "
        f"(corpus hash {ARCHIVED_VS_CORPUS_HASH[:12]}...). Capture the Lakebase arm with "
        "`capture --arm lakebase --out lb.json`, then run "
        "`compare <that file> lb.json`."
    )


# Must stay identical to reviewer_app/services/policy_corpus.STORED_FIELDS and
# its hashing (scripts/tests/test_policy_corpus_snapshot.py checks).
STORED_FIELDS: tuple[str, ...] = (
    "policy_id",
    "payer",
    "policy_type",
    "title",
    "content",
    "citation_label",
    "related_codes",
)


def _canonical(value) -> bytes:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":")).encode()


def row_hash(row: dict) -> str:
    return hashlib.sha256(
        _canonical([row.get(f) or "" for f in STORED_FIELDS])
    ).hexdigest()


def corpus_hash(rows) -> str:
    pairs = sorted([r["policy_id"], row_hash(r)] for r in rows)
    return hashlib.sha256(_canonical(pairs)).hexdigest()


def _now() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")


def _ensure_agent_on_path() -> None:
    here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    if here not in sys.path:
        sys.path.insert(0, here)


# --- reading the Lakebase corpus -------------------------------------------------


def lakebase_rows(tools) -> list[dict]:
    """Every row the Lakebase arm can retrieve: this model's rows only."""
    from services.embeddings import EMBEDDING_MODEL

    cols = ", ".join(STORED_FIELDS)
    return tools.get_db().execute_query_untraced(
        f"SELECT {cols} FROM public.policy_chunks WHERE embedding_model = %s",
        (EMBEDDING_MODEL,),
    )


# --- one arm -------------------------------------------------------------------


def capture(arm: str, questions: Sequence[dict], tools=None, k: int = K) -> dict:
    """Run every question on the Lakebase arm; errors are recorded.

    Raises RetiredMode, before touching anything, for any other arm.
    """
    if arm not in LIVE_ARMS:
        raise _retired(f"capture --arm {arm}")
    if tools is None:
        _ensure_agent_on_path()
        import agent.tools as tools

    out = {
        "arm": arm,
        "k": k,
        "captured_at": _now(),
        "corpus_hash": None,
        "corpus_rows": None,
        "corpus_error": None,
        "results": [],
    }
    try:
        rows = lakebase_rows(tools)
        out["corpus_rows"] = len(rows)
        out["corpus_hash"] = corpus_hash(rows) if rows else None
    except Exception as e:  # noqa: BLE001 - reported; compare refuses without it
        out["corpus_error"] = f"{type(e).__name__}: {e}"[:300]
    for q in questions:
        rec = {"qid": q["qid"], "expected": q["expected"], "kind": q["kind"]}
        try:
            docs = tools._retrieve_policy_documents(q["query"], k)
            rec["ids"] = [(d.metadata or {}).get("policy_id") for d in docs]
            rec["scores"] = [(d.metadata or {}).get("similarity_score") for d in docs]
        except Exception as e:  # noqa: BLE001 - an arm error is a result
            rec["ids"], rec["scores"] = [], []
            rec["error"] = getattr(e, "error_class", None) or type(e).__name__
        out["results"].append(rec)
    return out


# --- scoring -------------------------------------------------------------------


def _hits(results: Sequence[dict], k: int) -> dict:
    def rate(rs, n):
        if not rs:
            return None
        return round(sum(1 for r in rs if r["expected"] in r["ids"][:n]) / len(rs), 4)

    by_kind = {}
    for kind in sorted({r["kind"] for r in results}):
        rs = [r for r in results if r["kind"] == kind]
        by_kind[kind] = {"n": len(rs), "hit@1": rate(rs, 1), f"hit@{k}": rate(rs, k)}
    return {
        "n": len(results),
        "hit@1": rate(results, 1),
        f"hit@{k}": rate(results, k),
        "errors": sum(1 for r in results if r.get("error")),
        "by_kind": by_kind,
    }


def compare(vs: dict, lb: dict, questions: Optional[Sequence[dict]] = None) -> dict:
    """The report. `verdict` is pass, fail or corpus_mismatch."""
    k = int(vs.get("k") or K)
    report = {
        "compared_at": _now(),
        "k": k,
        "corpus": {
            "vector_search": vs.get("corpus_hash"),
            "lakebase": lb.get("corpus_hash"),
            "vector_search_rows": vs.get("corpus_rows"),
            "lakebase_rows": lb.get("corpus_rows"),
            "errors": [
                e for e in (vs.get("corpus_error"), lb.get("corpus_error")) if e
            ],
        },
        "vector_search": _hits(vs["results"], k),
        "lakebase": _hits(lb["results"], k),
        "overlap_below_full": [],
    }
    hashes = report["corpus"]
    if not hashes["vector_search"] or hashes["vector_search"] != hashes["lakebase"]:
        report["verdict"] = "corpus_mismatch"
        report["reason"] = (
            "the arms do not hold the same corpus (or a hash is missing), so the "
            "comparison means nothing; reseed or recapture first"
        )
        return report

    queries = {q["qid"]: q["query"] for q in (questions or [])}
    lb_by_qid = {r["qid"]: r for r in lb["results"]}
    overlaps = []
    for v in vs["results"]:
        lbr = lb_by_qid.get(v["qid"])
        if lbr is None:
            continue
        a, b = set(v["ids"][:k]), set(lbr["ids"][:k])
        denom = max(len(a), len(b), 1)
        overlap = len(a & b) / denom
        overlaps.append(overlap)
        if overlap < 1.0:
            report["overlap_below_full"].append(
                {
                    "qid": v["qid"],
                    "query": queries.get(v["qid"]),
                    "expected": v["expected"],
                    "overlap": round(overlap, 4),
                    "vector_search": list(zip(v["ids"][:k], v["scores"][:k])),
                    "lakebase": list(zip(lbr["ids"][:k], lbr["scores"][:k])),
                    "vector_search_error": v.get("error"),
                    "lakebase_error": lbr.get("error"),
                    "explanation": None,  # to be filled in the PR
                }
            )
    report["mean_overlap"] = (
        round(sum(overlaps) / len(overlaps), 4) if overlaps else None
    )
    key = f"hit@{k}"
    vs_hit, lb_hit = report["vector_search"][key], report["lakebase"][key]
    ok = (
        lb_hit is not None
        and vs_hit is not None
        and lb_hit >= vs_hit
        and report["lakebase"]["errors"] == 0
    )
    report["verdict"] = "pass" if ok else "fail"
    report["explanations_required"] = len(report["overlap_below_full"])
    return report


def _exit_code(report: dict) -> int:
    return {"pass": 0, "fail": 1}.get(report.get("verdict"), 3)


# --- real agent queries: harvest from traces, replay through both arms -----------

SPAN_NAME = "retrieve_payer_policy"


def _get(obj, key, default=None):
    if isinstance(obj, dict):
        return obj.get(key, default)
    return getattr(obj, key, default)


def _span_record(span) -> Optional[dict]:
    """(query, k, ids) from one retrieve_payer_policy span, or None.

    The span's inputs are the traced call's arguments ({"query", "num_results"});
    its outputs are the Documents, read back as dicts with metadata.policy_id.
    """
    if _get(span, "name") != SPAN_NAME:
        return None
    if str(_get(span, "span_type") or "").upper() != "RETRIEVER":
        return None
    attrs = _get(span, "attributes") or {}
    backend = attrs.get("retrieval.backend") if isinstance(attrs, dict) else None
    if backend not in (None, "vector_search"):
        return None
    inputs = _get(span, "inputs") or {}
    query = inputs.get("query") if isinstance(inputs, dict) else None
    if not query:
        return None
    outputs = _get(span, "outputs")
    if not isinstance(outputs, list) or not outputs:
        return None  # a failed or empty VS call has nothing to compare against
    ids = []
    for doc in outputs:
        meta = _get(doc, "metadata") or {}
        pid = meta.get("policy_id") if isinstance(meta, dict) else None
        if pid:
            ids.append(pid)
    if not ids:
        return None
    k = inputs.get("num_results") if isinstance(inputs, dict) else None
    return {"query": query, "k": int(k) if k else K, "ids": ids}


def harvest(
    *,
    experiment_ids: Sequence[str],
    max_traces: int = 500,
    filter_string: Optional[str] = None,
    mlflow_mod=None,
) -> dict:
    """VS-era search_payer_policy calls recorded in an experiment's traces."""
    if mlflow_mod is None:
        import mlflow as mlflow_mod
    traces = mlflow_mod.search_traces(
        experiment_ids=list(experiment_ids),
        filter_string=filter_string,
        max_results=max_traces,
        return_type="list",
    )
    calls = []
    scanned = 0
    for trace in traces or []:
        scanned += 1
        info = _get(trace, "info")
        trace_id = _get(info, "trace_id") or _get(info, "request_id")
        for span in _get(_get(trace, "data"), "spans") or []:
            rec = _span_record(span)
            if rec:
                calls.append({"trace_id": trace_id, **rec})
    return {
        "harvested_at": _now(),
        "experiment_ids": list(experiment_ids),
        "filter": filter_string,
        "traces_scanned": scanned,
        "traces_with_span": len({c["trace_id"] for c in calls}),
        "calls": calls,
    }


def replay(harvested: dict, tools=None, k: int = K) -> dict:
    """Retired: it ran each harvested query through the live VS index."""
    raise _retired("replay")


def paired(questions: Sequence[dict], tools=None, k: int = K) -> dict:
    """Retired: it captured the live VS arm beside Lakebase."""
    raise _retired("paired")


def _experiment_ids(args, mlflow_mod=None) -> list[str]:
    if args.experiment_id:
        return [args.experiment_id]
    if mlflow_mod is None:
        import mlflow as mlflow_mod
    exp = mlflow_mod.get_experiment_by_name(args.experiment_name)
    if exp is None:
        raise SystemExit(f"no experiment named {args.experiment_name!r}")
    return [exp.experiment_id]


# --- judges: the /responses turns' traces, scored offline --------------------------

SESSION_KEY = "mlflow.trace.session"
CITATIONS = "policy_citations_grounded"
GROUNDEDNESS = "retrieval_groundedness"
RELEVANCE = "retrieval_relevance"
JUDGES = (CITATIONS, GROUNDEDNESS, RELEVANCE)
PASS_RULES = {
    CITATIONS: "value is true; null means not applicable (no policy id retrieved)",
    GROUNDEDNESS: "value is 'yes' on the retrieve_payer_policy span",
    RELEVANCE: (
        "precision > 0 on the retrieve_payer_policy span, i.e. at least one of "
        "the top-k judged relevant; comparison only"
    ),
}
_BAD_ID_CHARS = ("'", "`", "\\", "\n", "\r")


def read_turns(path: str) -> list[dict]:
    """The harness's turns jsonl. A line that isn't a JSON object is kept, as
    {"_line": n, "_error": ...}, so the report can list it."""
    turns = []
    with open(path, encoding="utf-8") as f:
        for n, line in enumerate(f, start=1):
            if not line.strip():
                continue
            try:
                obj = json.loads(line)
            except ValueError as e:
                turns.append({"_line": n, "_error": f"not JSON: {e}"[:200]})
                continue
            if not isinstance(obj, dict):
                turns.append({"_line": n, "_error": "not a JSON object"})
                continue
            turns.append({"_line": n, **obj})
    return turns


def _is_policy_span(span) -> bool:
    if _get(span, "name") != SPAN_NAME:
        return False
    kind = str(_get(span, "span_type") or "").upper()
    if kind != "RETRIEVER":
        attrs = _get(span, "attributes") or {}
        kind = str(attrs.get("mlflow.spanType", "")).upper().strip('"')
    return kind == "RETRIEVER"


def _span_policy_ids(span) -> list[str]:
    outputs = _get(span, "outputs")
    if isinstance(outputs, str):
        try:
            outputs = json.loads(outputs)
        except ValueError:
            return []
    ids = []
    for doc in outputs if isinstance(outputs, list) else []:
        meta = _get(doc, "metadata") or {}
        pid = meta.get("policy_id") if isinstance(meta, dict) else None
        if pid:
            ids.append(pid)
    return ids


def _span_attr(span, key):
    attrs = _get(span, "attributes") or {}
    return attrs.get(key) if isinstance(attrs, dict) else None


def _plain(value):
    """A judge value as JSON: CategoricalRating("yes") -> "yes"."""
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    inner = getattr(value, "value", None)
    return inner if isinstance(inner, (bool, int, float, str)) else str(value)


def _error_text(fb) -> Optional[str]:
    err = _get(fb, "error")
    if err is None:
        return None
    msg = _get(err, "error_message") or str(err)
    code = _get(err, "error_code")
    return f"{code}: {msg}"[:300] if code else str(msg)[:300]


def _record(fb) -> dict:
    if fb is None:
        return {"value": None, "rationale": None, "error": None}
    return {
        "value": _plain(_get(fb, "value")),
        "rationale": _get(fb, "rationale"),
        "error": _error_text(fb),
    }


def _feedbacks(out) -> list:
    if out is None:
        return []
    return list(out) if isinstance(out, (list, tuple)) else [out]


def _policy_span_of(trace):
    spans = [
        s for s in (_get(_get(trace, "data"), "spans") or []) if _is_policy_span(s)
    ]
    return spans[0] if len(spans) == 1 else None


def _groundedness_record(out, trace) -> dict:
    span = _policy_span_of(trace)
    sid = _get(span, "span_id") if span is not None else None
    mine = [fb for fb in _feedbacks(out) if sid and _get(fb, "span_id") == sid]
    if len(mine) != 1:
        return {
            "value": None,
            "rationale": None,
            "error": f"{len(mine)} {GROUNDEDNESS} assessments on the policy span",
        }
    return _record(mine[0])


def _span_chunk_policy_ids(span) -> list[Optional[str]]:
    """The policy_id of each chunk the judge was shown, in span order.

    MLflow builds the judge's chunk list from the span's outputs, keeping every
    dict and dropping anything else (trace_utils._parse_chunk). A chunk's index
    in a relevance feedback counts over that list, so a dict without a policy_id
    keeps its slot here as None."""
    outputs = _get(span, "outputs")
    if isinstance(outputs, str):
        try:
            outputs = json.loads(outputs)
        except ValueError:
            return []
    out = []
    for doc in outputs if isinstance(outputs, list) else []:
        if not isinstance(doc, dict):
            continue
        meta = doc.get("metadata")
        out.append(meta.get("policy_id") if isinstance(meta, dict) else None)
    return out


# The managed judge (model "databricks", the default on a Databricks tracking
# URI) scores the chunks on a thread pool and returns them in the order they
# finish, each tagged with its 1-based position (databricks.rag_eval
# PerChunkAssessmentResult.to_mlflow_assessment). A chunk it got no rating for
# is left out. The OSS path returns them in order with a 0-based chunk_index.
_MANAGED_CHUNK_KEY = "span_output_key"


def _chunk_index(fb) -> Optional[int]:
    """The 0-based index of the chunk a per-chunk feedback scored, or None.
    Never the feedback's place in the list: on the managed path that's the
    order the judge calls finished in."""
    meta = _get(fb, "metadata") or {}
    if not isinstance(meta, dict):
        return None
    for key, base in (("chunk_index", 0), (_MANAGED_CHUNK_KEY, 1)):
        if meta.get(key) is None:
            continue
        try:
            return int(meta[key]) - base
        except (TypeError, ValueError):
            return None
    return None


def _relevance_record(out, trace) -> dict:
    span = _policy_span_of(trace)
    sid = _get(span, "span_id") if span is not None else None
    mine = [fb for fb in _feedbacks(out) if sid and _get(fb, "span_id") == sid]
    precision = [fb for fb in mine if _get(fb, "name") == f"{RELEVANCE}/precision"]
    chunks = [fb for fb in mine if _get(fb, "name") != f"{RELEVANCE}/precision"]
    ids = _span_chunk_policy_ids(span) if span is not None else []
    rec = {"value": None, "rationale": None, "error": None, "chunks": []}
    for fb in chunks:
        idx = _chunk_index(fb)
        known = idx is not None and 0 <= idx < len(ids)
        rec["chunks"].append(
            {
                "chunk_index": idx if known else None,
                "policy_id": ids[idx] if known else None,
                **_record(fb),
            }
        )
    # Span order. A chunk with no known index goes last, with policy_id null.
    rec["chunks"].sort(key=lambda c: (c["chunk_index"] is None, c["chunk_index"] or 0))
    if len(precision) != 1:
        rec["error"] = (
            f"{len(precision)} {RELEVANCE}/precision assessments on the policy span"
        )
        return rec
    rec.update(_record(precision[0]))
    return rec


class _Recorder:
    """What each judge said about each qid, captured as evaluate calls it.

    The per-row result table evaluate returns is rebuilt from a trace read-back
    that comes back empty on UC-bound experiments (eval/gepa_reflection.py
    patch_harness_eval_result_df_from_memory), and it flattens each scorer to
    one value per trace, not per span. So the judge wrappers below record the
    policy span's assessment themselves, keyed by the qid carried in the row's
    expectations.
    """

    def __init__(self):
        import threading

        self._lock = threading.Lock()
        self.by_qid: dict[str, dict] = {}

    def put(self, qid, name, rec) -> None:
        with self._lock:
            self.by_qid.setdefault(qid or "?", {})[name] = rec


def _default_judges() -> dict:
    from mlflow.genai.scorers import RetrievalGroundedness, RetrievalRelevance

    return {GROUNDEDNESS: RetrievalGroundedness(), RELEVANCE: RetrievalRelevance()}


def _judge_scorers(recorder: _Recorder, judges: Optional[dict] = None) -> list:
    """policy_citations_grounded plus the two built-in judges, each wrapped so
    the recorder sees its result. Each wrapper keeps the judge's name and returns
    its feedback unchanged, so the eval run holds the same assessments."""
    from mlflow.genai.scorers import scorer

    from eval.scorer_set import policy_citations_grounded

    judges = judges or _default_judges()
    grounded, relevance = judges[GROUNDEDNESS], judges[RELEVANCE]

    def qid_of(expectations):
        return (expectations or {}).get("w9_qid")

    @scorer(name=CITATIONS)
    def citations(inputs=None, outputs=None, expectations=None, trace=None):
        try:
            fb = policy_citations_grounded(
                inputs=inputs, outputs=outputs, expectations=expectations, trace=trace
            )
        except Exception as e:
            recorder.put(qid_of(expectations), CITATIONS, _raised(e))
            raise
        recorder.put(qid_of(expectations), CITATIONS, _record(fb))
        return fb

    @scorer(name=GROUNDEDNESS)
    def groundedness(expectations=None, trace=None):
        try:
            out = grounded(trace=trace)
        except Exception as e:
            recorder.put(qid_of(expectations), GROUNDEDNESS, _raised(e))
            raise
        recorder.put(
            qid_of(expectations), GROUNDEDNESS, _groundedness_record(out, trace)
        )
        return out

    @scorer(name=RELEVANCE)
    def relevant(expectations=None, trace=None):
        try:
            out = relevance(trace=trace)
        except Exception as e:
            recorder.put(qid_of(expectations), RELEVANCE, {**_raised(e), "chunks": []})
            raise
        recorder.put(qid_of(expectations), RELEVANCE, _relevance_record(out, trace))
        return out

    return [citations, groundedness, relevant]


def _raised(e: Exception) -> dict:
    return {"value": None, "rationale": None, "error": f"{type(e).__name__}: {e}"[:300]}


def _passed(name: str, rec: dict) -> Optional[bool]:
    """True/False per PASS_RULES; None when not applicable or not scored."""
    if rec.get("error"):
        return None
    value = rec.get("value")
    if name == CITATIONS:
        return None if value is None else value is True
    if name == GROUNDEDNESS:
        return None if value is None else str(value).lower() == "yes"
    if value is None:
        return None
    try:
        return float(value) > 0
    except (TypeError, ValueError):
        return None


def _summary(results: Sequence[dict]) -> dict:
    out = {}
    for name in JUDGES:
        recs = [(r["qid"], r["scores"][name]) for r in results]
        verdicts = [(qid, _passed(name, rec), rec) for qid, rec in recs]
        entry = {
            "pass_rule": PASS_RULES[name],
            "scored": sum(1 for _, ok, _ in verdicts if ok is not None),
            "passed": sum(1 for _, ok, _ in verdicts if ok is True),
            "failing_qids": [qid for qid, ok, _ in verdicts if ok is False],
            "error_qids": [qid for qid, _, rec in verdicts if rec.get("error")],
            "not_applicable_qids": [
                qid for qid, ok, rec in verdicts if ok is None and not rec.get("error")
            ],
        }
        if name == RELEVANCE:
            vals = []
            for _, ok, rec in verdicts:
                if ok is not None:
                    vals.append(float(rec["value"]))
            entry["mean_precision"] = round(sum(vals) / len(vals), 4) if vals else None
        out[name] = entry
    return out


def _session_traces(mlflow_mod, experiment_ids, conversation_id, max_results):
    return (
        mlflow_mod.search_traces(
            locations=sorted(experiment_ids),
            filter_string=f"metadata.`{SESSION_KEY}` = '{conversation_id}'",
            max_results=max_results,
            return_type="list",
        )
        or []
    )


def _turn_fields(turn: dict) -> dict:
    keep = ("trace_id", "seconds", "done", "error", "tools")
    return {k: turn[k] for k in keep if k in turn}


def judge(
    turns: Sequence[dict],
    *,
    experiment_ids: Sequence[str],
    eval_experiment: str,
    questions: Optional[Sequence[dict]] = None,
    judges: Optional[dict] = None,
    mlflow_mod=None,
    max_traces_per_turn: int = 10,
    run_name: Optional[str] = None,
    k: int = K,
) -> dict:
    """Score each /responses turn's trace with the three judges (see the module
    docstring). Returns the report; never raises once the turns are read,
    except to refuse an eval experiment that is one of the sources."""
    if mlflow_mod is None:
        import mlflow as mlflow_mod
    sources = {str(e) for e in experiment_ids}
    existing = mlflow_mod.get_experiment_by_name(eval_experiment)
    if existing is not None and str(existing.experiment_id) in sources:
        raise SystemExit(
            f"refusing: --eval-experiment {eval_experiment!r} is a source "
            "experiment; evaluate would log assessments on the agent's own traces"
        )
    labeled = {q["qid"]: q for q in (questions or _questions())}

    report = {
        "judged_at": _now(),
        "experiment_ids": sorted(sources),
        "eval_experiment": {"name": eval_experiment, "id": None},
        "eval_run_id": None,
        "evaluate_error": None,
        "k": k,
        "pass_rules": PASS_RULES,
        "turns": len(turns),
        "scored": 0,
        "not_scored": [],
        "results": [],
    }

    def skip(turn, reason, **extra):
        report["not_scored"].append(
            {
                "line": turn.get("_line"),
                "qid": turn.get("qid"),
                "conversation_id": turn.get("conversation_id"),
                "reason": reason,
                **extra,
            }
        )

    rows = []  # (qid, record, trace)
    seen = set()
    for turn in turns:
        if turn.get("_error"):
            skip(turn, turn["_error"])
            continue
        qid, cid = turn.get("qid"), turn.get("conversation_id")
        if not qid or not cid:
            skip(turn, "missing qid or conversation_id")
            continue
        if any(c in str(cid) for c in _BAD_ID_CHARS):
            skip(turn, "conversation_id has a quote, backslash or newline")
            continue
        if qid in seen:
            skip(turn, "duplicate qid")
            continue
        seen.add(qid)
        if qid not in labeled:
            skip(turn, "qid not in the labeled set")
            continue
        try:
            traces = _session_traces(mlflow_mod, sources, cid, max_traces_per_turn)
        except Exception as e:  # noqa: BLE001 - one bad search lists one turn
            skip(turn, f"trace search failed: {type(e).__name__}: {e}"[:300])
            continue
        trace_ids = [_get(_get(t, "info"), "trace_id") for t in traces]
        if not traces:
            skip(turn, "no trace with this mlflow.trace.session", **_turn_fields(turn))
            continue
        found = [
            (t, s) for t in traces for s in (t.data.spans or []) if _is_policy_span(s)
        ]
        if len(found) != 1:
            skip(
                turn,
                f"{len(found)} {SPAN_NAME} RETRIEVER spans (need exactly 1)",
                trace_ids=trace_ids,
                **_turn_fields(turn),
            )
            continue
        trace, span = found[0]
        if _get(_get(_get(trace, "info"), "trace_location"), "uc_schema") is not None:
            # evaluate never clones a UC-stored trace (harness._should_clone_trace):
            # it would log the assessments on the agent's own trace.
            skip(
                turn,
                "trace is stored in a UC table; evaluate would write on it",
                trace_ids=trace_ids,
                **_turn_fields(turn),
            )
            continue
        ids = _span_policy_ids(span)
        if not ids:
            skip(
                turn,
                f"the {SPAN_NAME} span returned no documents",
                trace_ids=trace_ids,
                error_class=_span_attr(span, "retrieval.error_class"),
                backend=_span_attr(span, "retrieval.backend"),
                **_turn_fields(turn),
            )
            continue
        expected = labeled[qid]["expected"]
        trace_id = _get(trace.info, "trace_id")
        record = {
            "qid": qid,
            "conversation_id": cid,
            "kind": labeled[qid].get("kind"),
            "expected": expected,
            "trace_id": trace_id,
            "traces_in_session": len(traces),
            "backend": _span_attr(span, "retrieval.backend"),
            "policy_ids": ids,
            "expected_rank": ids.index(expected) + 1 if expected in ids else None,
            "expected_in_top_k": expected in ids[:k],
            "turn": _turn_fields(turn),
        }
        if turn.get("trace_id") and turn["trace_id"] != trace_id:
            record["turn_trace_id_differs"] = True
        rows.append((qid, record, trace))

    if rows:
        import pandas as pd

        recorder = _Recorder()
        data = pd.DataFrame(
            {
                "trace": [t for _, _, t in rows],
                "expectations": [
                    {"w9_qid": qid, "expected_policy_id": rec["expected"]}
                    for qid, rec, _ in rows
                ],
            }
        )
        try:
            exp = mlflow_mod.set_experiment(eval_experiment)
            report["eval_experiment"]["id"] = exp.experiment_id
            if str(exp.experiment_id) in sources:  # pragma: no cover - checked above
                raise SystemExit("refusing: the eval experiment is a source")
            with mlflow_mod.start_run(run_name=run_name or "w9-policy-judge") as run:
                report["eval_run_id"] = run.info.run_id
                mlflow_mod.genai.evaluate(
                    data=data, scorers=_judge_scorers(recorder, judges)
                )
        except SystemExit:
            raise
        except Exception as e:  # noqa: BLE001 - reported; partial results stand
            report["evaluate_error"] = f"{type(e).__name__}: {e}"[:500]
        for qid, record, _ in rows:
            got = recorder.by_qid.get(qid, {})
            record["scores"] = {
                name: got.get(name)
                or {
                    "value": None,
                    "rationale": None,
                    "error": "no result recorded for this trace",
                    **({"chunks": []} if name == RELEVANCE else {}),
                }
                for name in JUDGES
            }
            report["results"].append(record)

    report["scored"] = len(report["results"])
    # A duplicate line of a scored qid is in not_scored, but the qid isn't excluded.
    report["excluded_qids"] = sorted(
        {s["qid"] for s in report["not_scored"] if s.get("qid")}
        - {r["qid"] for r in report["results"]}
    )
    report["summary"] = _summary(report["results"])
    return report


JUDGE_TOLERANCE = 1  # One question per judge between arms


def compare_judges(baseline: dict, candidate: dict) -> dict:
    """Two `judge` reports (baseline = VS, candidate = Lakebase), compared only
    on the qids both arms scored. Reported, not
    gated: retrieval is gated by `compare` on the captures."""
    base = {r["qid"]: r for r in baseline.get("results", [])}
    cand = {r["qid"]: r for r in candidate.get("results", [])}
    common = sorted(set(base) & set(cand))

    def excluded(report, scored, other):
        return {
            "not_scored": [
                {"qid": s.get("qid"), "reason": s.get("reason")}
                for s in report.get("not_scored", [])
            ],
            "scored_only_here": sorted(set(scored) - set(other)),
        }

    out = {
        "compared_at": _now(),
        "tolerance": JUDGE_TOLERANCE,
        "baseline_run": baseline.get("eval_run_id"),
        "candidate_run": candidate.get("eval_run_id"),
        "common_qids": len(common),
        "excluded": {
            "baseline": excluded(baseline, base, cand),
            "candidate": excluded(candidate, cand, base),
        },
        "judges": {},
    }
    for name in JUDGES:
        pairs = []
        for qid in common:
            a = _passed(name, base[qid]["scores"][name])
            b = _passed(name, cand[qid]["scores"][name])
            if a is not None and b is not None:
                pairs.append((qid, a, b))
        passed_a = sum(1 for _, a, _ in pairs if a)
        passed_b = sum(1 for _, _, b in pairs if b)
        out["judges"][name] = {
            "compared": len(pairs),
            "not_compared_qids": sorted(set(common) - {q for q, _, _ in pairs}),
            "baseline_passed": passed_a,
            "candidate_passed": passed_b,
            "delta": passed_b - passed_a,
            "within_tolerance": passed_b >= passed_a - JUDGE_TOLERANCE,
            "newly_failing": [q for q, a, b in pairs if a and not b],
            "newly_passing": [q for q, a, b in pairs if b and not a],
        }
    return out


# --- CLI -----------------------------------------------------------------------


def _questions() -> list[dict]:
    from eval.policy_retrieval_set import QUESTIONS

    return QUESTIONS


def _write(obj, path: Optional[str]) -> None:
    text = json.dumps(obj, indent=2, default=str)
    if path:
        with open(path, "w", encoding="utf-8") as f:
            f.write(text + "\n")
        print(f"wrote {path}", file=sys.stderr)
    else:
        print(text)


def main(argv: Optional[list[str]] = None) -> int:
    _ensure_agent_on_path()
    parser = argparse.ArgumentParser(description="Payer-policy retrieval gate")
    sub = parser.add_subparsers(dest="cmd", required=True)
    cap = sub.add_parser(
        "capture",
        help="run every question on the Lakebase arm (vector_search: retired)",
    )
    # vector_search stays a choice so it gets the retirement message, not an
    # argparse "invalid choice".
    cap.add_argument("--arm", choices=ARMS, required=True)
    cap.add_argument("--out")
    pair = sub.add_parser("paired", help="retired: read the live VS index")
    pair.add_argument("--out")
    cmp_ = sub.add_parser(
        "compare",
        help="compare two capture files (VS: eval/baselines/w9-vs-capture-dev.json)",
    )
    cmp_.add_argument("vector_search_file")
    cmp_.add_argument("lakebase_file")
    cmp_.add_argument("--out")
    qs = sub.add_parser("questions", help="print the labeled questions")
    qs.add_argument("--jsonl", action="store_true")
    hv = sub.add_parser("harvest", help="VS-era policy queries from traces")
    src = hv.add_mutually_exclusive_group(required=True)
    src.add_argument("--experiment-id")
    src.add_argument("--experiment-name")
    hv.add_argument("--max-traces", type=int, default=500)
    hv.add_argument("--filter", dest="filter_string")
    hv.add_argument("--out")
    rp = sub.add_parser("replay", help="retired: read the live VS index")
    rp.add_argument("harvest_file")
    rp.add_argument("--out")
    jd = sub.add_parser("judge", help="score the /responses turns' traces offline")
    jd.add_argument(
        "turns_file", help="the harness's turns jsonl (qid, conversation_id)"
    )
    jsrc = jd.add_mutually_exclusive_group(required=True)
    jsrc.add_argument("--experiment-id")
    jsrc.add_argument("--experiment-name")
    jd.add_argument(
        "--eval-experiment",
        required=True,
        help="where evaluate logs its run and the cloned traces (created if absent; "
        "must not be the agent's experiment)",
    )
    jd.add_argument("--run-name")
    jd.add_argument("--max-traces-per-turn", type=int, default=10)
    jd.add_argument("--out")
    jc = sub.add_parser(
        "judge-compare", help="two judge reports, on the qids both arms scored"
    )
    jc.add_argument("baseline_file", help="the VS arm's judge report")
    jc.add_argument("candidate_file", help="the Lakebase arm's judge report")
    jc.add_argument("--out")
    args = parser.parse_args(argv)

    # Refused before anything is read or imported.
    retired = {"paired": "paired", "replay": "replay"}.get(args.cmd)
    if args.cmd == "capture" and args.arm not in LIVE_ARMS:
        retired = f"capture --arm {args.arm}"
    if retired:
        print(f"error: {_retired(retired)}", file=sys.stderr)
        return RETIRED_EXIT

    if args.cmd == "judge-compare":
        with open(args.baseline_file, encoding="utf-8") as f:
            baseline = json.load(f)
        with open(args.candidate_file, encoding="utf-8") as f:
            candidate = json.load(f)
        _write(compare_judges(baseline, candidate), args.out)
        return 0
    if args.cmd == "judge":
        report = judge(
            read_turns(args.turns_file),
            experiment_ids=_experiment_ids(args),
            eval_experiment=args.eval_experiment,
            max_traces_per_turn=args.max_traces_per_turn,
            run_name=args.run_name,
        )
        report["turns_file"] = args.turns_file
        _write(report, args.out)
        return 1 if report["evaluate_error"] else 0
    if args.cmd == "harvest":
        _write(
            harvest(
                experiment_ids=_experiment_ids(args),
                max_traces=args.max_traces,
                filter_string=args.filter_string,
            ),
            args.out,
        )
        return 0

    questions = _questions()
    if args.cmd == "questions":
        if args.jsonl:
            for q in questions:
                print(
                    json.dumps(
                        {
                            "qid": q["qid"],
                            "query": q["query"],
                            "expected": q["expected"],
                            "kind": q["kind"],
                        }
                    )
                )
        else:
            _write(questions, None)
        return 0
    if args.cmd == "capture":
        _write(capture(args.arm, questions), args.out)
        return 0
    with open(args.vector_search_file, encoding="utf-8") as f:
        vs = json.load(f)
    with open(args.lakebase_file, encoding="utf-8") as f:
        lb = json.load(f)
    report = compare(vs, lb, questions)
    _write(report, args.out)
    return _exit_code(report)


if __name__ == "__main__":
    sys.exit(main())
