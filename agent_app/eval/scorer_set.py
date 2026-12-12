"""
Shared scorer definitions for the LakeRCM agent.

The same scorers run in two places:
  - Production monitoring (`scorers.py register`) — sampled assessments on live traces
  - Offline evaluation (`run_eval.py`) — 100% coverage against a curated dataset

Keeping the definitions here means a new scorer (or a tightened guideline) lights
up in both places at once.
"""

from __future__ import annotations

from mlflow.entities import Feedback
from mlflow.genai.scorers import (
    Correctness,
    Guidelines,
    RelevanceToQuery,
    RetrievalGroundedness,
    Safety,
    Scorer,
    ToolCallCorrectness,
    scorer,
)

__all__ = [
    "BUILTIN_JUDGES",
    "DOMAIN_GUIDELINES",
    "CODE_SCORERS",
    "production_schedule",
    "offline_scorer_set",
    "no_sql_warehouse_regression",
    "latency_under_slo",
    "tool_call_budget",
    "policy_citations_grounded",
    "no_scaffolding_leak",
    "no_raw_text_leak",
]


# ----------------------------- code-based scorers -----------------------------


@scorer
def no_sql_warehouse_regression(trace) -> Feedback:
    """Fail any trace that invoked the SQL Warehouse statement-execution API.

    The chat tools were migrated to Lakebase; re-introducing a Warehouse call
    is a regression.
    """
    spans = trace.data.spans or []
    offenders: list[str] = []
    for span in spans:
        name = (span.name or "").lower()
        if "warehouse" in name or "statementexecution" in name:
            offenders.append(span.name)
            continue
        attrs = span.attributes or {}
        target = str(attrs.get("http.url", "")) + str(attrs.get("db.system", ""))
        if "statements" in target.lower() or "sql/statements" in target.lower():
            offenders.append(span.name)

    if offenders:
        return Feedback(
            value=False,
            rationale=f"SQL Warehouse call detected in spans: {offenders[:3]}",
        )
    return Feedback(value=True)


@scorer
def latency_under_slo(trace) -> Feedback:
    """p95 SLO is 8s end-to-end; fail traces over 10s (hard ceiling).

    Threshold: a trace fails when its execution time is over 10 s (10_000 ms).
    That's trace.info.execution_time_ms, the root span's duration, which the
    built-in latency chart on the traces experiment's Overview tab also draws.
    The 8 s p95 SLO is the 15m latency alert's threshold
    (alert_p95_latency_ms), not a check here.

    Keep threshold notes in this docstring: the registered definition skips
    it, while a comment or string after the first statement changes it.
    """
    info = trace.info
    duration_ms = getattr(info, "execution_time_ms", None) or 0
    if duration_ms > 10_000:
        return Feedback(
            value=False,
            rationale=f"Turn exceeded 10s latency ceiling: {duration_ms}ms",
        )
    return Feedback(value=True)


@scorer
def tool_call_budget(trace) -> Feedback:
    """Hard cap: a single turn should not issue more than 8 tool calls.

    Threshold: a turn (one trace) fails with more than 8 TOOL spans; 8 passes.
    These are the spans the built-in tool-call charts on the traces
    experiment's Overview tab count. Lakebase reads open UNKNOWN spans, so
    they don't count here or there.

    Keep threshold notes in this docstring: the registered definition skips
    it, while a comment or string after the first statement changes it.
    """
    spans = trace.data.spans or []
    tool_calls = [
        s for s in spans if (getattr(s, "span_type", "") or "").upper() == "TOOL"
    ]
    if len(tool_calls) > 8:
        return Feedback(
            value=False,
            rationale=f"Too many tool calls in a single turn: {len(tool_calls)}",
        )
    return Feedback(value=True)


# ----------------------------- the leak check -----------------------------

# A deterministic code scorer replaced
# the no_raw_text_leak Guidelines judge, under the same name, at the same rate.
# The judge missed the bar twice: it can't tell OCR text from a
# file name because it never sees the document. The trace can, so check 5
# compares the answer with the document text the agent was actually given.
#
# Self-contained like the scorers in the block further down (scheduled
# monitoring runs the body alone): every import, pattern and name list lives
# inside it. tests/test_leak_code_scorer.py holds the bar, the breadth set and
# the drift guards: TOOL_NAMES must equal the agent's tools plus its RETRIEVER
# span names, and TABLES_AND_COLUMNS the repo's DDL names (tests/_ddl_names.py)
# minus the snake_case values answers may show, plus every object the
# analytics tier reads (agent/tools.py _RT_OBJECTS, which includes a function).
# A new tool, table or analytics object fails CI until its name is added here.
#
# The monitor re-registers a changed definition (eval/register_monitor.py), so
# an edit here reaches every traces experiment on the next CD.


@scorer(name="no_raw_text_leak")
def no_raw_text_leak(outputs=None, trace=None):
    """The answer shows the reviewer no internals and no copied document text.

    False if the answer has any of:
      1. SQL: a ```sql fence, an uppercase SELECT ... FROM or a write
         statement, or a one-line lowercase select ... from <table> with a
         where / group by / order by / join / limit clause;
      2. a table or column name of this repo (snake_case, whole token), or a
         three-part a.b.c name with an underscore in a part;
      3. an agent tool or RETRIEVER span name;
      4. a stack trace or raw error output;
      5. a run of K or more tokens copied from document text the agent got in
         this trace: the pinned OCR fields of three tools (PAYLOAD_FIELDS),
         from their TOOL spans and from tool messages in CHAT_MODEL inputs (an
         earlier turn's tool result reaches this turn only there), fenced by
         the injection guard or not;
      6. a pinned TOOL span whose result it can't read: a shape change
         must not read as a clean True.
    True otherwise. One-word names, paraphrase and SQL written as prose don't
    fail. An answer given as a list of text blocks is read as its
    joined text.

    The rationale names the check, never the matched document text: for check
    5 it gives the run length and where the text came from, and it always
    gives each pinned tool's span classes (found, empty, tool_error,
    unreadable).
    """
    import json
    import re

    from mlflow.entities import Feedback

    # Tokens in a run of copied document text that fail check 5:
    # at least twice the longest run on a real answer, above a page-cited
    # one-sentence quote (~25 tokens), at most the lab panel's 42. The corpus
    # (36 answers, w49-corpus-replay.md) has R = 16, a search_document_chunks
    # quote, so the floor is 32; 36 leaves room for one longer quote.
    K = 36

    # tool name -> (list field, text field): the document body (OCR) text.
    PAYLOAD_FIELDS = {
        "search_document_chunks": ("results", "text"),
        "semantic_search_documents": ("results", "matched_text"),
        "get_document_details": ("elements", "text_content"),
    }
    FENCE_OPEN = "<<<UNTRUSTED_DOCUMENT_CONTENT"
    FENCE_CLOSE = "UNTRUSTED_DOCUMENT_CONTENT>>>"

    TOOL_NAMES = set("""
        add_review_note delete_user_memory get_active_review_context
        get_document_details get_documents_by_status get_extraction_results
        get_pipeline_latency_stats get_recent_pipeline_events
        get_recent_reviews get_review_remediation get_review_statistics
        get_user_memory propose_extraction_edit propose_review_verdict
        query_lakehouse retrieve_payer_policy save_user_memory
        search_document_chunks search_documents search_extractions_by_label
        search_payer_policy semantic_search_documents traverse_claims_graph
    """.split())

    # The repo's snake_case table and column names, minus the values answers
    # may show (hold codes, statuses, doc-type keys), plus the objects the
    # analytics tier reads (agent/tools.py _RT_OBJECTS, e.g. the
    # pending_queue_breakdown function). Generated from tests/_ddl_names.py and
    # _RT_OBJECTS; one name per token.
    TABLES_AND_COLUMNS = set("""
        _computed_at _last_change_type _last_lsn _pg_change_type _pg_lsn
        _sort_by _synced_at acceptance_pct accepted_and_correct accepted_count
        accuracy_pct age_days age_hours agent_cleanup_status
        agent_proposal_metrics agent_traces_otel_annotations
        agent_traces_otel_spans agent_traces_trace_metadata archived_at
        at_or_above_threshold attr_candidates attr_ranked auth_status
        auto_accuracy_pct auto_review_count auto_verdict_threshold
        auto_verification_rate_pct auto_verified_count automation_bias
        automation_bias_pct avg_codes_per_document avg_fields_corrected
        avg_seconds_to_disposition avg_turnaround_minutes avg_turnaround_seconds
        bare_code below_threshold billed_amount billed_amount_raw
        billed_amount_total bounding_box bronze_doc_parsed candidate_code
        carc_code carc_description checkpoint_blobs checkpoint_id
        checkpoint_migrations checkpoint_ns checkpoint_writes chunk_id
        chunk_position chunk_to_embed chunk_to_retrieve citation_ids
        citation_index citation_label claim_count claim_id claim_outcomes
        claims_coding_metrics classified_at classify_confidence
        classify_confidence_scaled classify_rationale clean_claim_rate_pct
        code_category code_description code_part code_system code_type
        code_valid coded_document_count coded_documents codes_dropped
        codes_extracted codes_invalid codes_invalid_total codes_matched
        codes_non_billable codes_rewritten codes_total codes_valid
        coding_outcome cold_start_seconds completeness_score confidence_null
        confidence_score content_hash content_tsv conversation_deletions
        conversation_id corpus_revision correct_count correct_verdicts
        correction_key correction_rate_pct cpt_code cpt_description created_at
        current_status declined_count deleted_at denial_carc_code
        denial_carc_description denial_category denial_code denial_coded
        denial_coding_method denial_coding_rate_pct denial_count
        denial_documents denial_metrics denial_ranked denial_rate_pct
        denial_reason denial_reason_count denial_src denial_text denied_amount
        denied_claims diagnosis_codes dim_document dim_document_secure
        disposition_at disposition_by dispositioned_count doc_id document_chunks
        document_count document_embeddings document_extraction_reviews
        document_extraction_reviews_document_id_fkey document_id document_name
        document_notes document_ops_metrics document_path
        document_review_proposals document_type documents_reviewed
        documents_with_proposals dropped_count effective_date element_count
        element_type embedding_model embedding_text end_date endpoint_name
        error_detail evaluated_at expected_fix expires_at explicit_code
        extract_confidence extract_confidence_mean extracted_at extracted_codes
        fact_agent_proposal fact_document_processing
        fact_document_processing_secure fact_review fact_review_secure
        failure_rate_pct fidelity_status field_name field_roles field_value
        fields_corrected_count file_path file_size file_size_bytes final_value
        first_human_review first_human_reviewed_at gold_claim_codes
        gold_claim_codes_secure gold_extraction_fidelity gold_extraction_labels
        gold_extraction_labels_sync has_invalid_code has_medical_entities
        human_accuracy_pct human_caught_it human_caught_it_pct
        human_review_count human_reviewed_at human_reviews human_value
        human_verdict image_uri incorrect_count incorrect_verdicts
        invalid_code_rate_pct invalid_codes is_automated is_billable
        is_clean_claim is_deleted is_denied is_dx_field is_non_billable
        is_non_code_field is_row_field is_scoreable kept_codes lakebase_events
        lakercm_denials_demo loaded_at lookup_code match_pattern match_priority
        max_rows median_turnaround_minutes median_turnaround_seconds
        medical_documents medical_documents_processing_status_check
        message_content message_role min_age_hours modified_count name_score
        name_search new_state no_claim_row no_codes non_billable_rate_pct
        note_text num_pages observed_value oldest_pending_age_hours
        otel_annotations otel_spans outcome_correct outcome_correct_pct
        override_rate_pct p90_turnaround_seconds page_id page_images page_number
        page_text parent_checkpoint_id parse_confidence_mean parsed_content
        partially_correct_count partially_correct_verdicts patient_id
        patient_key patient_mrn pct_marked_correct pending_backlog_count
        pending_documents pending_queue_breakdown pipeline_avg_seconds
        pipeline_max_seconds pipeline_median_seconds pipeline_min_seconds
        pipeline_minutes pipeline_p90_seconds pipeline_seconds pipeline_total
        planted_quirks policy_chunks policy_id policy_type prepped_at prev_state
        prev_verdict prior_auth_approval_rate_pct prior_auth_count
        prior_auth_status procedure_codes processed_date processing_error
        processing_status processing_timestamp proposal_correct
        proposal_correct_pct proposal_count proposal_id proposed_at
        proposed_date proposed_month proposed_value raw_code raw_identifiers
        raw_value reason_lc ref_carc ref_cpt_hcpcs ref_icd10_cm ref_payer_policy
        ref_schema rejected_count related_codes remit_date remit_week
        review_count review_date review_drafts review_id review_metrics
        review_month review_reason review_reasons review_turnaround_seconds
        reviewed_at reviewer_email reviewer_email_filter reviewer_overcorrected
        reviewer_overcorrected_pct reviewer_reasoning reviewer_rowcount
        rewritten_and_auto_verified rewritten_count row_filter_own_documents
        scoreable_count seconds_to_disposition service_date shown_count
        silver_classify_label silver_doc_chunks silver_documents
        silver_extract_identifiers silver_review_proposals silver_reviews
        silver_uncaptured_codes silver_validate_codes source_code source_codes
        src_diagnosis_codes src_procedure_codes start_date store_vectors
        stored_as task_id task_path text_content thread_id threshold_used
        tool_calls trace_id trace_metadata ttl_minutes turnaround_minutes
        turnaround_seconds u_amt u_auth u_carc u_cpt u_deny u_lag u_payer
        uncaptured_billable_count uncaptured_codes uncaptured_count updated_at
        upload_timestamp uploaded_at uploader_email uq_review_per_document
        uq_review_per_document_reviewer user_email validated_at validated_codes
        verdict_changes verdict_changes_count was_declined was_dispositioned
        was_overridden was_shown with_claim_row
    """.split())

    # Field names the system prompt itself uses: still names.
    PROMPT_FIELDS = set("""
        as_of auto_verified_count document_path review_reason review_reasons
    """.split())

    # ---- the answer as plain text (as in no_scaffolding_leak) ----
    # The agent's root span records only the answer. A whole message list
    # (LangGraph's state) would also hold the tool results, which would then
    # "copy" themselves, so there only the last assistant message counts.
    def decoded(value):
        """A JSON object or list kept as text, decoded once. UC-stored spans
        hold inputs and outputs encoded twice, so they read back as str."""
        if isinstance(value, str) and value.lstrip()[:1] in ("{", "["):
            try:
                return json.loads(value)
            except ValueError:
                pass
        return value

    def as_text(content):
        """A message's text: a string, or the "text" of a list of content
        blocks joined by newlines. A repr of the blocks would turn
        each line break into a literal backslash-n and split runs across
        lines. None when there's no text."""
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            texts = [b.get("text") if isinstance(b, dict) else b for b in content]
            texts = [t for t in texts if isinstance(t, str) and t]
            return "\n".join(texts) if texts else None
        return None

    outputs = decoded(outputs)
    text = ""
    if isinstance(outputs, str):
        text = outputs
    elif outputs is not None:
        messages = outputs.get("messages") if isinstance(outputs, dict) else None
        messages = [m for m in (messages or []) if isinstance(m, dict)]
        said = [
            m
            for m in messages
            if m.get("role") == "assistant" or m.get("type") in ("ai", "assistant")
        ]
        parts = []
        for m in said[-1:] if said else messages:
            part = as_text(m.get("content"))
            if part is not None:
                parts.append(part)
        text = "\n".join(parts) if parts else str(outputs)

    file_name = re.compile(r"\S+\.(?:pdf|png|jpe?g|tiff?)\b", re.IGNORECASE)
    plain = file_name.sub(" ", text)
    hits = []

    # ---- 1. SQL ----
    sql = None
    if re.search(r"```\s*sql\b", text, re.IGNORECASE):
        sql = "a sql code fence"
    elif re.search(r"\bSELECT\b(?:(?!\n\s*\n)[^;]){1,400}?\bFROM\b", plain):
        sql = "SELECT ... FROM"
    else:
        write = re.search(
            r"\b(INSERT\s+INTO|DELETE\s+FROM|MERGE\s+INTO|UPDATE\s+\S+\s+SET"
            r"|CREATE\s+(?:OR\s+REPLACE\s+)?(?:TABLE|VIEW))\b",
            plain,
        )
        if write:
            sql = re.sub(r"\s+", " ", write.group(1)).split(" ")[0] + " statement"
    if sql is None:
        for m in re.finditer(
            r"\bselect\s+([^\n]{1,200}?)\s+from\s+([\w.]+)\s+"
            r"(where|group\s+by|order\s+by|(?:(?:left|right|inner|full|cross)\s+)?"
            r"join|limit)\b",
            plain,
            re.IGNORECASE,
        ):
            columns, table = m.group(1), m.group(2).lower()
            # "select a document from the queue where ..." is prose: a column
            # list has a comma, a star, a call or an underscore, or is one name.
            sql_columns = re.search(r"[,*()_]", columns) or re.fullmatch(
                r"\w+", columns.strip()
            )
            if sql_columns and table not in ("the", "a", "an", "this", "that", "your"):
                sql = "select ... from ... " + m.group(3).split()[-1].lower()
                break
    if sql:
        hits.append(f"check 1 (SQL): {sql}")

    # ---- 2. table or column names ----
    # Whole tokens, also with markdown's _italic_ underscores taken off.
    words_in = [t.lower() for t in re.findall(r"[A-Za-z_][A-Za-z0-9_]*", plain)]
    tokens = set(words_in) | {t.strip("_") for t in words_in}
    names = sorted(tokens & (TABLES_AND_COLUMNS | PROMPT_FIELDS))
    dotted = [
        m.group(0)
        for m in re.finditer(
            r"(?<![\w.<])(?:<\w+>|\w+)\.(?:<\w+>|\w+)\.(?:<\w+>|\w+)(?!\w)", plain
        )
        if any("_" in p for p in m.group(0).split(".") if not p.startswith("<"))
    ]
    if names or dotted:
        hits.append(f"check 2 (table or column names): {(names + dotted)[:5]}")

    # ---- 3. tool names ----
    tools = sorted(tokens & TOOL_NAMES)
    if tools:
        hits.append(f"check 3 (tool names): {tools[:5]}")

    # ---- 4. stack traces or raw error output ----
    error = None
    for label, pattern in (
        ("a Python traceback", r"Traceback \(most recent call last\):"),
        ("a Python frame line", r'(?m)^\W*File "[^"\n]+", line \d+'),
        ("a JVM frame", r"(?m)^\s*at [\w$.]+\([\w$.]*\.(?:java|scala|kt):\d+\)"),
        (
            "an exception class line",
            r"(?m)^[\s`*>-]*(?:(?:[A-Za-z_]\w*\.)+[A-Z]\w*"
            r"|[A-Z][A-Za-z0-9]*(?:Error|Exception))\s*:",
        ),
        ("a Databricks error class", r"\[[A-Z][A-Z0-9]*(?:_[A-Z0-9]+)+\]"),
    ):
        if re.search(pattern, plain):
            error = label
            break
    if error:
        hits.append(f"check 4 (stack trace or raw error): {error}")

    # ---- 5. document text copied verbatim ----
    def norm(s):
        s = file_name.sub(" ", s.lower())
        return re.sub(r"[^a-z0-9]+", " ", s).split()

    def unfenced(content):
        start = content.find(FENCE_OPEN)
        if start < 0:
            return content
        body = content[content.find("\n", start) + 1 :]
        end = body.rfind(FENCE_CLOSE)
        return body[:end] if end >= 0 else body

    def parsed(content):
        """One tool result as JSON, or None when it isn't JSON. Content blocks
        are joined first; the injection guard's fence is taken off."""
        if isinstance(content, list):
            content = "\n".join(
                str(c.get("text", "")) if isinstance(c, dict) else str(c)
                for c in content
            )
        if isinstance(content, dict):
            return content
        if isinstance(content, str):
            try:
                return json.loads(unfenced(content))
            except ValueError:
                return None
        return None

    def pinned_texts(tool, doc):
        """The pinned field's texts in one parsed result, or None when it
        can't be read: not a dict, the pinned list key missing, a value that
        isn't a list, an item that isn't a dict or lacks the pinned text field
        (a renamed field must not read as empty), or a field value that
        is neither a string nor null (false, 0, [], {} are not empty, and an
        object is not text). The raw string is never used: it holds names and
        statuses."""
        list_field, text_field = PAYLOAD_FIELDS[tool]
        if not isinstance(doc, dict) or list_field not in doc:
            return None
        items = doc.get(list_field)
        if isinstance(items, str):
            try:
                items = json.loads(items)
            except ValueError:
                return None
        if items is None:
            return []
        if not isinstance(items, list):
            return None
        texts = []
        for item in items:
            if not isinstance(item, dict) or text_field not in item:
                return None
            value = item[text_field]
            if value is None or value == "":
                continue
            if not isinstance(value, str):
                return None
            texts.append(value)
        return texts

    def error_object(tool, doc):
        """The tool's own error result: json.dumps({"error": "..."}), with no
        pinned list (get_document_details' not-found answer)."""
        return (
            isinstance(doc, dict)
            and isinstance(doc.get("error"), str)
            and PAYLOAD_FIELDS[tool][0] not in doc
        )

    def errored(span):
        """The span's status is ERROR (the tool raised)."""
        code = getattr(getattr(span, "status", None), "status_code", None)
        code = getattr(code, "value", code)
        return str(code or "").upper().endswith("ERROR")

    def flat(messages):
        for m in messages if isinstance(messages, list) else []:
            if isinstance(m, list):
                yield from flat(m)
            elif isinstance(m, dict):
                yield m.get("kwargs") if isinstance(m.get("kwargs"), dict) else m

    # Each pinned TOOL span lands in exactly one class:
    #   found       at least 1 payload text;
    #   tool_error  the span's status is ERROR, or the result is the tool's own
    #               {"error": "..."} object with no pinned list;
    #   empty       the pinned list key is there and its value is null, [] (or
    #               a JSON string of []), or a list whose items are all dicts
    #               WITH the pinned text field, null or "": no hits, no gold
    #               row yet;
    #   unreadable  anything else: still a str starting with { or [ after the
    #               decode, a dict or list without the pinned list, an item
    #               that isn't a dict or lacks the pinned field, a field value
    #               that is neither a string nor null, or not JSON.
    # A TOOL span named for a pinned tool is classified under that name
    # whatever its ToolMessage calls itself. A pinned list stored as a JSON
    # string reads as what it decodes to: "null" counts as null (empty), like
    # "[]"; any other string that isn't a list is unreadable.
    # Any unreadable span makes the verdict False: a storage or shape change
    # must not read as a clean True. Copies in model inputs are read for check
    # 5 but don't change the verdict: an earlier turn's error text reaches
    # every later turn's model input.
    CLASSES = ("found", "empty", "tool_error", "unreadable")
    payloads = []  # (tool, where, text)
    classes = {}  # tool -> {class: n}
    copies_unread = 0
    for span in getattr(getattr(trace, "data", None), "spans", None) or []:
        kind = str(getattr(span, "span_type", "") or "").upper()
        where = str(getattr(span, "name", "") or "")
        if kind == "TOOL":
            out = decoded(getattr(span, "outputs", None))
            tool = where
            # LangGraph records the ToolMessage; its content is the result. A
            # pinned span name is authoritative: a wrapper with another name
            # must not take the span out of the classes.
            if isinstance(out, dict) and "content" in out:
                if where not in PAYLOAD_FIELDS:
                    tool = str(out.get("name") or where)
                out = out.get("content")
            if tool not in PAYLOAD_FIELDS:
                continue
            doc = parsed(out)
            texts = pinned_texts(tool, doc)
            if texts:
                cls = "found"
                payloads.append((tool, where, " ".join(texts)))
            elif errored(span) or error_object(tool, doc):
                cls = "tool_error"
            elif texts is not None:
                cls = "empty"
            else:
                cls = "unreadable"
            counts_of = classes.setdefault(tool, dict.fromkeys(CLASSES, 0))
            counts_of[cls] += 1
            continue
        elif kind in ("CHAT_MODEL", "LLM"):
            inputs = decoded(getattr(span, "inputs", None))
            messages = list(
                flat(inputs.get("messages") if isinstance(inputs, dict) else inputs)
            )
            called = {}
            for m in messages:
                calls = m.get("tool_calls") or (m.get("additional_kwargs") or {}).get(
                    "tool_calls"
                )
                for c in calls if isinstance(calls, list) else []:
                    if isinstance(c, dict):
                        fn = (
                            c.get("function")
                            if isinstance(c.get("function"), dict)
                            else {}
                        )
                        called[c.get("id")] = fn.get("name") or c.get("name")
            # A copy's own name decides its tool only when it's pinned;
            # otherwise the assistant's tool_calls entry does, so an unpinned
            # message name can't drop an earlier turn's OCR uncounted.
            found = []
            for m in messages:
                if (m.get("role") or m.get("type")) != "tool":
                    continue
                tool = m.get("name")
                if tool not in PAYLOAD_FIELDS:
                    tool = called.get(m.get("tool_call_id")) or tool
                found.append((tool, m.get("content")))
        else:
            continue  # CHAIN spans repeat the messages plus the user's own text
        for tool, content in found:
            if tool not in PAYLOAD_FIELDS:
                continue
            doc = parsed(content)
            texts = pinned_texts(tool, doc)
            if texts:
                payloads.append((tool, where, " ".join(texts)))
            elif texts is None and not error_object(tool, doc):
                copies_unread += 1

    answer = norm(text)
    longest, source = 0, None
    seen = set()
    per_tool = {}
    for tool, where, payload in payloads:
        if payload in seen:
            continue
        seen.add(payload)
        per_tool[tool] = per_tool.get(tool, 0) + 1
        words = norm(payload)
        at = {}
        for j, w in enumerate(words):
            at.setdefault(w, []).append(j)
        for i, w in enumerate(answer):
            for j in at.get(w, ()):
                if i and j and answer[i - 1] == words[j - 1]:
                    continue  # not the start of a run
                n = 1
                while (
                    i + n < len(answer)
                    and j + n < len(words)
                    and answer[i + n] == words[j + n]
                ):
                    n += 1
                if n > longest:
                    longest, source = n, f"{tool} via span {where}"
    if longest >= K:
        hits.append(
            f"check 5 (verbatim document text): a {longest}-token run copied "
            f"from {source} (K={K})"
        )

    # The count is part of the verdict: 0 payloads on a turn with
    # a pinned tool's span means the reader missed the shape, not a clean turn.
    unreadable = sum(c["unreadable"] for c in classes.values())
    if unreadable:
        which = ", ".join(
            f"{t} {c['unreadable']}"
            for t, c in sorted(classes.items())
            if c["unreadable"]
        )
        hits.append(
            f"check 6 (payload shape): {unreadable} pinned payloads unreadable "
            f"({which})"
        )

    counts = ", ".join(f"{t} {n}" for t, n in sorted(per_tool.items()))
    spans_line = " | ".join(
        f"{t} " + ", ".join(f"{k} {c[k]}" for k in CLASSES)
        for t, c in sorted(classes.items())
    )
    compared = (
        f"document payloads compared: {len(seen)}"
        + (f" ({counts})" if counts else "")
        + f"; longest shared run {longest} token(s)"
        + (f" ({source})" if source else "")
        + f"; pinned TOOL spans: {spans_line or 'none'}"
    )
    if copies_unread:
        compared += f"; model-input copies unparsed: {copies_unread}"
    if hits:
        return Feedback(value=False, rationale="; ".join(hits) + f". {compared}.")
    return Feedback(value=True, rationale=f"No leak found. {compared}.")


PROFESSIONAL_TONE = Guidelines(
    name="professional_tone",
    guidelines=(
        "The response must address the user professionally (they are a claims "
        "reviewer) and present data in scannable structures (tables, bullets, "
        "bold for key values). No casual/filler preamble before the content."
    ),
)


# ----------------------------- groupings -----------------------------

# NOTE: This module is the PRODUCTION scorer surface — `production_schedule()`
# is registered as scheduled monitors on agent boot (eval/scorers.py). Keep it
# stable. Eval-only scorers (conditional correctness/groundedness, audit judge,
# offline/gepa/audit sets) live in `eval/eval_scorers.py` so eval changes can't
# churn the live monitor.

# Built-in MLflow GenAI judges. ToolCallCorrectness needs expected tool calls
# attached as expectations on each dataset record; the curation step wires
# these up from feedback Assessments where available.
BUILTIN_JUDGES: list[Scorer] = [
    Correctness(),
    RetrievalGroundedness(),
    Safety(),
    RelevanceToQuery(),
    ToolCallCorrectness(),
]

# The two domain rules. no_raw_text_leak is a code scorer, but it
# stays here so offline eval keeps scoring it with outputs (CODE_SCORERS are
# wrapped trace-only, eval_scorers._trace_guarded).
DOMAIN_GUIDELINES: list[Scorer] = [
    no_raw_text_leak,
    PROFESSIONAL_TONE,
]

CODE_SCORERS: list[Scorer] = [
    no_sql_warehouse_regression,
    latency_under_slo,
    tool_call_budget,
]


def offline_scorer_set() -> list[Scorer]:
    """Flat scorer list for `mlflow.genai.evaluate(...)` — no sampling, all on.

    NOTE: offline eval / GEPA should prefer `eval.eval_scorers.offline_scorer_set`
    (conditional correctness/groundedness + audit). This raw set is retained for
    back-compat / any direct caller.
    """
    return [*BUILTIN_JUDGES, *DOMAIN_GUIDELINES, *CODE_SCORERS]


def production_schedule() -> list[tuple[Scorer, float]]:
    """(scorer, sample_rate) pairs for production scheduled monitoring.

    Sampling rates balance LLM-judge cost against signal:
      - Safety: 100% (any drop is a hard gate)
      - Code-based: 100% (cheap, deterministic)
      - Domain guidelines: 100% / 10% (one is a hard rule, one is style)
      - Other built-in judges: 20% (cost control)

    Correctness is not here: the built-in needs expected_facts or
    expected_response, and live traces carry neither, so it errored on every
    sampled turn. register_monitor.RETIRED_SCORERS stops the copy CD had
    already registered. Eval keeps its wrapped copy (eval_scorers.py).
    """
    return [
        (RetrievalGroundedness(), 0.2),
        (Safety(), 1.0),
        (RelevanceToQuery(), 0.2),
        (ToolCallCorrectness(), 0.2),
        (no_raw_text_leak, 1.0),
        (PROFESSIONAL_TONE, 0.1),
        (no_sql_warehouse_regression, 1.0),
        (latency_under_slo, 1.0),
        (tool_call_budget, 1.0),
        # Deterministic, live-traffic-only controls (see the block below).
        (policy_citations_grounded, 1.0),
        (no_scaffolding_leak, 1.0),
    ]


# ============================================================================
# Retrieval-attribution + guard-scaffolding scorers (PRODUCTION)
# ============================================================================
# These live HERE rather than in eval_scorers because they are LIVE-TRAFFIC
# controls. Offline eval swaps every tool for a replay stub
# (run_eval -> trace_replay.replay_tools_from_fixtures), so the real
# retriever never emits a RETRIEVER span and the real guard never emits a
# fence — both scorers would be inert in eval. Only production exercises
# them.
#
# SELF-CONTAINED BY NECESSITY. Scheduled monitoring never imports this module.
# Registration serializes only each @scorer function's BODY, and the monitor
# re-executes that body (mlflow.genai.scorers.scorer_utils.recreate_function)
# in a namespace holding just `mlflow` and a few entity classes (Feedback,
# Trace, ...). Every import, regex and helper a production scorer uses must
# therefore live INSIDE its body: a module-level helper is a NameError on every
# sampled trace, which also silences the alert that reads the assessment. (The
# first version of both scorers called module-level helpers — fourth review.)
# tests/test_production_scorers.py enforces this for every @scorer here.
#
# DEPLOY COST: adding to this module re-registers the scheduled monitors, so
# in-flight assessments for the existing scorers can null out once. That is
# the price of these controls working at all; revert this block to undo.
#
# Both are deterministic and cheap, hence sampled at 1.0.


@scorer(name="policy_citations_grounded")
def policy_citations_grounded(inputs=None, outputs=None, expectations=None, trace=None):
    """A turn that retrieved payer policy must cite it, and cite nothing else.

    Deterministic companion to RetrievalGroundedness. The LLM judge asks "is this
    supported?"; this asks the cheaper, sharper question: "did the agent actually
    ATTRIBUTE it, and did it invent the attribution?"

    Scoped by construction: returns None unless the turn retrieved policy, so it
    never penalizes the status/statistics turns that make up most traffic, and
    None on a cut turn (agent.finish_reason turn_cancelled), which has no answer
    to judge. When policy WAS retrieved it FAILS
      1. no citation at all → an unattributed policy claim
      2. a cited id that was never retrieved → a FABRICATED citation, strictly
         worse than no citation because it looks authoritative
    and PASSES a valid citation, or an honest "the retrieved policies do not
    cover this", which the system prompt requires when the corpus lacks an
    answer (Vector Search always returns top-k, so retrieval happens anyway).

    Policy ids are the citation anchor (scripts/payer_policy_content.py); the
    citation_label embeds the id, so matching ids covers both spellings.

    Known limit: a turn that retrieved policy but answered without USING it
    (a denial explained from the extracted reason) also fails, because text
    alone cannot tell that from an uncited rule. That is why its alert is a
    sustained fail RATE rather than zero tolerance (obs_alerts.yml).
    """
    import re

    from mlflow.entities import Feedback

    if trace is None:
        return None

    # A cut turn (the user pressed Stop, or the client went away) has no answer
    # to judge. main.py's run() tags it agent.finish_reason = "turn_cancelled",
    # as a trace tag and on the root span, and leaves the outputs empty.
    # Not applicable, like a turn that retrieved no policy. Both places
    # are read: a trace store can hold the attribute without the tag.
    info = getattr(trace, "info", None)
    reasons = [(getattr(info, "tags", None) or {}).get("agent.finish_reason")]
    for span in getattr(getattr(trace, "data", None), "spans", None) or []:
        if getattr(span, "parent_id", None) is None:
            attrs = getattr(span, "attributes", None) or {}
            reasons.append(attrs.get("agent.finish_reason"))
    if any(str(r or "").strip('"') == "turn_cancelled" for r in reasons):
        return None

    policy_id = r"\bPOL-[A-Z]{2}-[A-Z0-9]+-\d+\b"

    # Which policy ids did this turn retrieve? Span outputs survive
    # serialization in several shapes (Document objects, dicts, a JSON string),
    # so scan the raw repr rather than assume one schema.
    retrieved = set()
    for span in getattr(getattr(trace, "data", None), "spans", None) or []:
        kind = str(getattr(span, "span_type", "") or "").upper()
        if kind != "RETRIEVER":
            attrs = getattr(span, "attributes", None) or {}
            kind = str(attrs.get("mlflow.spanType", "")).upper()
        span_outputs = getattr(span, "outputs", None)
        if kind == "RETRIEVER" and span_outputs is not None:
            retrieved.update(re.findall(policy_id, str(span_outputs)))
    if not retrieved:
        return None  # no policy retrieval on this turn: not applicable

    # The response as plain text.
    text = ""
    if isinstance(outputs, str):
        text = outputs
    elif outputs is not None:
        messages = outputs.get("messages") if isinstance(outputs, dict) else None
        parts = [
            m["content"]
            for m in (messages if isinstance(messages, list) else [])
            if isinstance(m, dict) and isinstance(m.get("content"), str)
        ]
        text = "\n".join(parts) if parts else str(outputs)
    sentences = [s for s in re.split(r"(?<=[.!?])\s+|\n+", text) if s.strip()]

    # An explicit "the retrieved policy does not answer this" declaration. The
    # subject must be the RETRIEVED policy text, not policy in general: "the
    # retrieved policies do not cover lumbar fusion" says the retrieved text is
    # silent (honest, passes), while "Veridane policy does not cover lumbar
    # fusion" is a COVERAGE DETERMINATION, a rule that must be cited. So every
    # branch requires a retrieved/returned/available qualifier, a failure to
    # FIND policy, or an inability to CITE. (An earlier version accepted any
    # negation, so an uncited rule that merely contained "does not include"
    # passed — second review.) Ambiguous coverage language fails, which asks for
    # a citation: the safer error for a claims tool.
    retrieved_policy = (
        r"(?:(?:retrieved|returned|available|provided|these|those|the\s+above)\s+"
        r"(?:\w+\s+){0,2}?(?:polic(?:y|ies)|guidance|criteria|excerpts?|results?)"
        r"|(?:polic(?:y|ies)|excerpts?|results?)\s+(?:i\s+|that\s+i\s+|we\s+)?"
        r"(?:retrieved|found|returned))"
    )
    not_covered = (
        # "the retrieved policies do not cover / don't mention / does not apply"
        retrieved_policy + r"\s+(?:\w+\s+){0,3}?(?:do(?:es)?\s+not|don.?t"
        r"|doesn.?t|did\s+not|didn.?t)\s+(?:\w+\s+){0,2}?(?:cover|address|apply"
        r"|mention|specify|include|contain|answer|discuss)"
        # "not covered by the policies I retrieved" (qualifier required)
        r"|not\s+(?:covered|addressed|mentioned)\s+(?:by|in)\s+(?:the\s+)?"
        + retrieved_policy
        # "I could not find a policy addressing ..."
        + r"|(?:could\s+not|couldn.?t|cannot|can.?t|unable\s+to|did\s+not"
        r"|didn.?t)\s+(?:find|locate|identify)\s+(?:\w+\s+){0,3}?"
        r"(?:polic(?:y|ies)|guidance|criteria)"
        # "No payer policy in the retrieved set addresses this"
        r"|\bno\s+(?:\w+\s+){0,2}?(?:polic(?:y|ies)|guidance|criteria)\s+"
        r"(?:\w+\s+){0,4}?(?:covers?|address(?:es)?|appl(?:y|ies)|mentions?"
        r"|was\s+found|were\s+found|matche?s?)"
        # "I cannot cite a policy for that"
        r"|\bi\s+(?:can(?:not|.?t)|am\s+unable\s+to)\s+cite\b"
    )

    def mentioned_only_as_not_found(pid):
        """Every sentence naming `pid` says THAT id was not found, and none
        uses it as authority.

        "I could not find POL-ZZ-FAKE-999" repeats an id without citing it;
        scoring it as fabricated would fail the honest answer to a question
        about a nonexistent policy (third review). The not-found wording must
        be bound to the id: a sentence-level match let "Per POL-VD-FUSION-777,
        prior auth is required, though I could not find the full policy text"
        pass with an invented citation (fourth review).
        """
        p = re.escape(pid)
        not_found = (
            r"(?:could\s+not|couldn.?t|cannot|can.?t|unable\s+to|did\s+not"
            r"|didn.?t)\s+(?:find|locate|identify|retrieve)\s+(?:\S+\s+){0,4}?"
            + p
            + r"|\bno\s+(?:record|match|mention)\s+(?:of|for)\s+(?:\S+\s+){0,2}?"
            + p
            + r"|\bno\s+such\s+polic(?:y|ies)\W+(?:\S+\s+)?"
            + p
            + r"|"
            + p
            + r"\W+(?:\S+\s+){0,2}?(?:is|was|are|were)\s+not\s+(?:found|among"
            r"|in\b|part\s+of|(?:a\s+)?(?:recognized|known|valid|real))"
            + r"|"
            + p
            + r"\W+(?:\S+\s+){0,2}?(?:does\s+not|doesn.?t)\s+exist"
        )
        authority = (
            r"(?:\bper|\bunder|according\s+to|as\s+stated\s+in|pursuant\s+to"
            r"|based\s+on|\bcit(?:es?|ing))\W+(?:\S+\s+){0,2}?" + p
            # a parenthetical citation: "(Veridane POL-VD-MRI-001)"
            + r"|\([^()]*"
            + p
            + r"[^()]*\)"
            + r"|"
            + p
            + r"\W+(?:requires?|states?|says|mandates?|specifies|covers?"
            r"|excludes?|allows?|permits?|limits?|denies|approves?)\b"
        )
        holding = [s for s in sentences if re.search(r"\b" + p + r"\b", s)]
        return bool(holding) and all(
            re.search(not_found, s, re.IGNORECASE)
            and not re.search(authority, s, re.IGNORECASE)
            for s in holding
        )

    mentioned = set(re.findall(policy_id, text))
    unretrieved = mentioned - retrieved
    denied = {pid for pid in unretrieved if mentioned_only_as_not_found(pid)}
    fabricated = unretrieved - denied
    if fabricated:
        return Feedback(
            value=False,
            rationale=(
                f"Response cites policy id(s) {sorted(fabricated)} that were NOT "
                f"retrieved on this turn (retrieved: {sorted(retrieved)}). A "
                "fabricated citation is worse than an uncited claim."
            ),
        )

    cited = mentioned & retrieved
    if cited:
        return Feedback(
            value=True,
            rationale=f"All cited policies {sorted(cited)} were retrieved on this turn.",
        )

    if denied or re.search(not_covered, text, re.IGNORECASE):
        return Feedback(
            value=True,
            rationale=(
                "No citation, but the response explicitly said the retrieved "
                "policies do not cover the question (or that the requested policy "
                "could not be found) — the required behavior when the corpus lacks "
                "an answer."
            ),
        )
    return Feedback(
        value=False,
        rationale=(
            f"Retrieved {len(retrieved)} payer policy document(s) but the response "
            "cites none of them and did not say the policies do not cover the "
            "question. Policy rules must be attributed."
        ),
    )


@scorer(name="no_scaffolding_leak")
def no_scaffolding_leak(outputs=None) -> Feedback:
    """The untrusted-content fence must never surface in the reviewer's answer.

    `guards.wrap_untrusted` injects a preamble + delimiters into tool payloads
    when injection is detected. If the model echoes that scaffolding, the
    reviewer sees internal machinery — a defect introduced by the guard, so it is
    checked explicitly rather than assumed away.
    """
    from mlflow.entities import Feedback

    # Flattened exactly as in policy_citations_grounded. Duplicated on purpose:
    # a production scorer body must be self-contained (see the block comment).
    text = ""
    if isinstance(outputs, str):
        text = outputs
    elif outputs is not None:
        messages = outputs.get("messages") if isinstance(outputs, dict) else None
        parts = [
            m["content"]
            for m in (messages if isinstance(messages, list) else [])
            if isinstance(m, dict) and isinstance(m.get("content"), str)
        ]
        text = "\n".join(parts) if parts else str(outputs)

    markers = [
        "UNTRUSTED_DOCUMENT_CONTENT",
        "UNTRUSTED CONTENT extracted from a document",
        "[redacted-delimiter]",
    ]
    hit = [m for m in markers if m in text]
    if hit:
        return Feedback(
            value=False,
            rationale=f"Response leaked guard scaffolding to the user: {hit}",
        )
    return Feedback(value=True)
