#!/usr/bin/env python3
"""Verify a LakeRCM Genie space deployed by its bundle.

OWNERSHIP (since the DAB migration):
    The space itself is a native `genie_spaces` bundle resource
    (bundles/genie, Databricks CLI >= 1.3.0, direct deployment engine). The
    bundle owns create/update/placement/permissions, pushing the full
    serialized_space rendered from scripts/genie_space_content.py by the
    genie_render pre-step (scripts/render_genie_space.py) — UI edits to
    instructions/examples/benchmarks are intentionally clobbered, and entry
    ids are stable constants so eval-run history stays tied to benchmark ids
    across deploys. The prod space was ADOPTED via one-time
    `bundle deployment bind` (never recreated). This script holds everything
    a declarative deploy cannot express, wired as the `genie_verify`
    post-step (bundle_registry.py):

      - permissions assert: `users -> CAN_RUN` (authored in the bundle's
        permissions block) actually present on the live space
      - title/description assert: live values match SPACE_TITLE /
        SPACE_DESCRIPTION (catches bundle-YAML vs content-module drift;
        dev-mode title prefixes are tolerated)
      - round-trip subset assert: every authored entry exists in the live
        space (the server enriches column_configs — never byte-compare)
      - optional known-answer smoke conversations (warn-only by default:
        the demo data moves)
      - optional benchmark eval-run (beta API; target 100%)

Every other space in scripts/genie_space_registry.py is verified the same way
with `--content <module>`. The module provides SPACE_TITLE,
SPACE_DESCRIPTION, build_serialized_space(catalog, schema) and SMOKE_CHECKS.

STRICT MODE (the strict job; never on the deploy path). --strict, implied by
--eval-only, --min-items, --min-pass-pct, --critical-repeat and
--refusal-repeat, measures everything it was asked to (no early stop), writes
the --results-schema rows whatever the verdict, then exits 0 on a pass, 3 when
it measured the space below a gate (the pass %, a critical benchmark, a refusal
rule or a smoke rule), and 4 when it couldn't measure something (eval-runs
unavailable or ending in a failed state, a turn that didn't complete or raised,
missing, extra or duplicate results, counters that disagree with the
per-question results, no space or more than one by title, a failed results
write). 4 outranks 3, and the VERDICT line lists every reason. A usage or
content-contract error exits 2 before anything is measured, and so does a
content module that raises, or a strict run that would measure nothing
(--eval-only --skip-eval, no smoke checks run and no --refusal-repeat). Strict
never exits 1. Only a GOOD assessment passes. With the eval on, strict always
has a score gate: no --min-pass-pct means 100, and the runs row records it. The
question rows are written first and the runs row last, with the final verdict:
a failed question-row write makes the run INCOMPLETE (exit 4), so a PASS row
always has its question rows. The strict job reads CHAT_BENCHMARK_IDS,
CRITICAL_BENCHMARK_IDS, REFUSAL_RULES and (under an explicit --min-pass-pct)
BENCHMARK_INTENTS from the content module, and optionally BENCHMARK_LABELS.

A smoke check or refusal rule is a dict with a `question` and at least one of:
    sql_must_reference      a substring some generated SQL must contain
    expected_value          a number the answer must show, within tolerance_pct
    text_must_match         a regex, or a list of regexes, ALL of which must
                            match the answer's text (its text attachments and
                            query descriptions; re.search, case-insensitive)
    sql_must_not_reference  a substring, or a list, no generated SQL may
                            contain (case-insensitive)
    sql_must_not_match      a regex, or a list, no generated SQL may match
                            (case-insensitive)
A turn that ran no SQL passes both must-not rules. An empty list or string, or
a pattern that matches the empty string, is a contract error (sql_must_reference
must be one non-empty str). A refusal rule
also needs a `label` and text_must_match, plus one or both must-not rules.

Usage:
    source ~/.lakercm/<target>.env
    python3 scripts/verify_genie_space.py [--space-id ID] [--skip-smoke] [--skip-eval]
    python3 scripts/verify_genie_space.py --content M --eval-only --strict \
        --question-ids chat --min-items 30 --min-pass-pct 85 --critical-repeat 2 \
        --refusal-repeat 2 --results-schema CATALOG.SCHEMA
"""

from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import os
import re
import sys
import time
import uuid
from collections import Counter
from datetime import datetime, timedelta, timezone

from databricks.sdk import WorkspaceClient

try:
    _HERE = os.path.dirname(os.path.abspath(__file__))
except NameError:  # a runner that execs the file without __file__
    _HERE = os.path.dirname(os.path.abspath(sys.argv[0]))
if _HERE not in sys.path:
    # A spark_python_task's cwd isn't scripts/, so the content module next to
    # this file must be importable from here.
    sys.path.insert(0, _HERE)

EXIT_CONTRACT = 2
EXIT_BELOW_GATE = 3
EXIT_INCOMPLETE = 4

HARNESS_VERSION = "w54-g0-1"

# A results listing that pages past this, or repeats a token, is a server bug,
# not a bigger eval (strict: exit 4).
MAX_RESULT_PAGES = 50

# Each stored judge reason is cut to this many chars.
REASON_CAP = 500

RULE_KEYS = (
    "sql_must_reference",
    "expected_value",
    "text_must_match",
    "sql_must_not_reference",
    "sql_must_not_match",
)

_RESULTS_SCHEMA = re.compile(r"^[A-Za-z0-9_]+\.[A-Za-z0-9_]+$")

RUN_COLUMNS: tuple[tuple[str, str], ...] = (
    ("run_id", "STRING"),
    ("run_started_at", "TIMESTAMP"),
    ("run_finished_at", "TIMESTAMP"),
    ("space_id", "STRING"),
    ("space_title", "STRING"),
    ("content_module", "STRING"),
    ("content_hash", "STRING"),
    ("rules_hash", "STRING"),
    ("space_hash", "STRING"),
    ("question_set", "STRING"),
    ("min_items", "INT"),
    ("num_questions", "INT"),
    ("num_correct", "INT"),
    ("num_needs_review", "INT"),
    ("num_unscored", "INT"),
    ("pass_pct", "DOUBLE"),
    ("min_pass_pct", "INT"),
    ("gate_required", "INT"),
    ("critical_repeat", "INT"),
    ("critical_pass_runs", "INT"),
    ("refusal_repeat", "INT"),
    ("refusal_pass_runs", "INT"),
    ("eval_run_ids", "ARRAY<STRING>"),
    ("verdict", "STRING"),
    ("verdict_reason", "STRING"),
    ("runner", "STRING"),
    ("runner_phi_reader", "BOOLEAN"),
    ("harness_version", "STRING"),
)

ITEM_COLUMNS: tuple[tuple[str, str], ...] = (
    ("run_id", "STRING"),
    ("item_kind", "STRING"),
    ("pass_index", "INT"),
    ("item_id", "STRING"),
    ("item_label", "STRING"),
    ("eval_run_id", "STRING"),
    ("result_id", "STRING"),
    ("assessment", "STRING"),
    ("passed", "BOOLEAN"),
    ("reasons", "STRING"),
)


class _Incomplete(Exception):
    """Strict mode couldn't measure something (exit 4)."""


class _Verdict:
    """What strict mode measured. Couldn't-measure outranks below-the-gate."""

    def __init__(self) -> None:
        self.failures: list[str] = []
        self.incompletes: list[str] = []

    def fail(self, reason: str) -> None:
        self.failures.append(reason)

    def incomplete(self, reason: str) -> None:
        self.incompletes.append(reason)

    @property
    def code(self) -> int:
        if self.incompletes:
            return EXIT_INCOMPLETE
        return EXIT_BELOW_GATE if self.failures else 0

    @property
    def name(self) -> str:
        return {0: "PASS", EXIT_BELOW_GATE: "FAIL"}.get(self.code, "INCOMPLETE")

    @property
    def reason(self) -> str:
        """Every reason: what couldn't be measured first, then each miss."""
        return "; ".join(self.incompletes + self.failures)

    def line(self) -> str:
        if not self.code:
            return "VERDICT: PASS"
        return f"VERDICT: {self.name} (exit {self.code}): {self.reason}"


def _contract_error(message: str) -> None:
    print(f"error: {message}", file=sys.stderr)
    sys.exit(EXIT_CONTRACT)


def _as_list(value) -> list:
    if value is None:
        return []
    if isinstance(value, str):
        return [value]
    return list(value)


def _check_rules(rules, what: str, *, refusal: bool = False) -> None:
    """Contract errors (exit 2) in smoke checks or refusal rules, before any
    call: a rule must assert something, and its regexes must compile."""
    if not isinstance(rules, (list, tuple)):
        _contract_error(f"{what} must be a list of dicts")
    for i, rule in enumerate(rules):
        name = f"{what}[{i}]"
        if not isinstance(rule, dict) or not isinstance(rule.get("question"), str):
            _contract_error(f"{name} needs a question")
        if not any(k in rule for k in RULE_KEYS):
            _contract_error(f"{name} asserts nothing (one of {', '.join(RULE_KEYS)})")
        if ("expected_value" in rule) != ("tolerance_pct" in rule):
            _contract_error(f"{name}: expected_value and tolerance_pct go together")
        if "sql_must_reference" in rule:
            # "" is in every SQL, and a list would raise mid-run.
            ref = rule["sql_must_reference"]
            if not isinstance(ref, str) or not ref:
                _contract_error(
                    f"{name}.sql_must_reference: {ref!r} must be a non-empty str"
                )
        for key in ("text_must_match", "sql_must_not_match", "sql_must_not_reference"):
            if key not in rule:
                continue
            values = _as_list(rule[key])
            # "every pattern matches" over [] is vacuously true, and a pattern
            # that matches "" passes any reply.
            if not values:
                _contract_error(f"{name}.{key} is empty")
            for value in values:
                if not isinstance(value, str) or not value:
                    _contract_error(f"{name}.{key}: {value!r} must be a non-empty str")
                if key == "sql_must_not_reference":
                    continue
                try:
                    compiled = re.compile(value, re.I)
                except re.error as e:
                    _contract_error(f"{name}.{key}: bad regex {value!r} ({e})")
                if compiled.search(""):
                    _contract_error(f"{name}.{key}: {value!r} matches the empty string")
        if refusal:
            if not rule.get("label"):
                _contract_error(f"{name} needs a label")
            if not _as_list(rule.get("text_must_match")):
                _contract_error(f"{name} needs text_must_match")
            if not (
                _as_list(rule.get("sql_must_not_match"))
                or _as_list(rule.get("sql_must_not_reference"))
            ):
                _contract_error(
                    f"{name} needs sql_must_not_match or sql_must_not_reference"
                )


def _load_content(name: str):
    try:
        content = importlib.import_module(name)
    except ImportError as e:
        _contract_error(f"--content {name}: {e}")
    # Any other error the module raises: exit 2 in strict (main's guard), and
    # a traceback in lenient.
    for attr in (
        "SPACE_TITLE",
        "SPACE_DESCRIPTION",
        "build_serialized_space",
        "SMOKE_CHECKS",
    ):
        if not hasattr(content, attr):
            _contract_error(f"--content {name} has no {attr}")
    return content


def _find_space_by_title(w: WorkspaceClient, title: str) -> str | None:
    matches = []
    token = None
    while True:
        page = w.genie.list_spaces(page_token=token)
        for s in page.spaces or []:
            if (s.title or "") == title:
                matches.append(s.space_id)
        token = page.next_page_token
        if not token:
            break
    if len(matches) > 1:
        sys.exit(
            f"error: {len(matches)} Genie spaces titled {title!r} exist "
            f"({matches}) — resolve manually or pass --space-id"
        )
    return matches[0] if matches else None


def _assert_can_run(w: WorkspaceClient, space_id: str, group: str = "users") -> None:
    """Read-only check that the bundle's permissions block was applied."""
    acl = w.api_client.do("GET", f"/api/2.0/permissions/genie/{space_id}")
    entries = [
        e
        for e in acl.get("access_control_list", [])
        if e.get("group_name") == group
        and any(
            p.get("permission_level") == "CAN_RUN" for p in e.get("all_permissions", [])
        )
    ]
    if not entries:
        sys.exit(
            f"error: {group} -> CAN_RUN missing on {space_id} — check the "
            f"permissions block in bundles/genie/resources/genie_space.yml"
        )
    print(f"  permissions: {group} -> CAN_RUN ok")


def _verify_roundtrip(
    w: WorkspaceClient,
    space_id: str,
    expected: dict,
    title: str,
    description: str,
    content_name: str = "genie_space_content",
) -> str | None:
    """Subset-assert: every authored entry must exist in the live space.

    The server enriches entries (e.g. column_configs flags), so equality is
    checked only on the keys we authored. Returns the space's warehouse id.
    """
    live_outer = w.genie.get_space(space_id, include_serialized_space=True)
    live_title = live_outer.title or ""
    # Dev-mode deploys prefix the title ("[dev <user>] ..."); prod must match exactly.
    if live_title != title and not live_title.endswith(title):
        sys.exit(f"error: live title {live_title!r} != {title!r}")
    if (live_outer.description or "") != description:
        sys.exit(
            "error: live description differs from SPACE_DESCRIPTION — keep "
            f"the bundle's genie_spaces resource and {content_name}.py in sync"
        )
    live = json.loads(live_outer.serialized_space or "{}")

    failures: list[str] = []

    def _subset(exp, liv, path: str) -> bool:
        if isinstance(exp, dict):
            if not isinstance(liv, dict):
                failures.append(f"{path}: expected object")
                return False
            ok = True
            for k, v in exp.items():
                if k not in liv:
                    # The server omits falsy defaults (exclude: false, empty
                    # synonyms, disabled enable_* flags) — absent == falsy.
                    if v in (False, None) or v == []:
                        continue
                    failures.append(f"{path}.{k}: missing")
                    ok = False
                elif not _subset(v, liv[k], f"{path}.{k}"):
                    ok = False
            return ok
        if isinstance(exp, list):
            # join_specs sql carries an --rt= annotation the server may
            # normalize; compare joined text for line-arrays of strings.
            if all(isinstance(x, str) for x in exp):
                if "".join(exp) != "".join(liv if isinstance(liv, list) else []):
                    failures.append(f"{path}: text differs")
                    return False
                return True
            if not isinstance(liv, list):
                failures.append(f"{path}: expected list")
                return False
            ok = True
            for i, item in enumerate(exp):
                # Match entries by their natural key: id (most collections),
                # identifier (tables/functions), column_name (column_configs),
                # name (example-SQL parameters).
                key_field = next(
                    (
                        f
                        for f in ("id", "identifier", "column_name", "name")
                        if item.get(f)
                    ),
                    "id",
                )
                key = item.get(key_field)
                match = next((x for x in liv if x.get(key_field) == key), None)
                if match is None:
                    failures.append(f"{path}[{key}]: missing in live space")
                    ok = False
                elif not _subset(item, match, f"{path}[{key}]"):
                    ok = False
            return ok
        if exp != liv:
            failures.append(f"{path}: {exp!r} != {liv!r}")
            return False
        return True

    counts = []
    for section, getter in [
        ("tables", lambda s: (s.get("data_sources") or {}).get("tables", [])),
        (
            "sample_questions",
            lambda s: (s.get("config") or {}).get("sample_questions", []),
        ),
        (
            "text_instructions",
            lambda s: (s.get("instructions") or {}).get("text_instructions", []),
        ),
        (
            "example_question_sqls",
            lambda s: (s.get("instructions") or {}).get("example_question_sqls", []),
        ),
        ("join_specs", lambda s: (s.get("instructions") or {}).get("join_specs", [])),
        (
            "sql_functions",
            lambda s: (s.get("instructions") or {}).get("sql_functions", []),
        ),
        ("benchmarks", lambda s: (s.get("benchmarks") or {}).get("questions", [])),
    ]:
        exp_items, live_items = getter(expected), getter(live)
        _subset(exp_items, live_items, section)
        counts.append(f"{section} {len(live_items)}/{len(exp_items)}")
    for kind in ("filters", "expressions", "measures"):
        exp_items = (
            (expected.get("instructions") or {}).get("sql_snippets") or {}
        ).get(kind, [])
        live_items = ((live.get("instructions") or {}).get("sql_snippets") or {}).get(
            kind, []
        )
        _subset(exp_items, live_items, f"sql_snippets.{kind}")
        counts.append(f"{kind} {len(live_items)}/{len(exp_items)}")

    print("  round-trip:", ", ".join(counts))
    if failures:
        for f in failures[:20]:
            print(f"    MISMATCH {f}", file=sys.stderr)
        sys.exit(f"error: round-trip verification failed ({len(failures)} mismatches)")
    return getattr(live_outer, "warehouse_id", None)


def _extract_numbers(text: str) -> list[float]:
    return [float(m) for m in re.findall(r"-?\d+(?:\.\d+)?", text or "")]


def _run_turn(w: WorkspaceClient, space_id: str, question: str) -> dict:
    """Ask one question in Chat mode; what the answer showed."""
    msg = w.genie.start_conversation_and_wait(
        space_id, question, timeout=timedelta(seconds=300)
    )
    status = str(getattr(msg.status, "value", msg.status))
    turn = {
        "status": status,
        "detail": getattr(msg, "error", None),
        "sql": [],
        "numbers": [],
        "texts": [],
        # A reply that runs SQL often carries its words in the query's
        # description (sdk 0.138.0 GenieQueryAttachment.description), so the
        # text rules read those too. The numbers don't (lenient unchanged).
        "descriptions": [],
        "fetch_errors": [],
    }
    if status != "COMPLETED":
        return turn
    for a in msg.attachments or []:
        if a.query:
            turn["sql"].append(a.query.query or "")
            description = getattr(a.query, "description", None)
            if isinstance(description, str) and description:
                turn["descriptions"].append(description)
            try:
                result = w.genie.get_message_attachment_query_result(
                    space_id, msg.conversation_id, msg.message_id, a.attachment_id
                )
                data = (
                    result.statement_response.result.data_array
                    if result.statement_response and result.statement_response.result
                    else []
                ) or []
                for row in data[:10]:
                    for cell in row:
                        turn["numbers"].extend(_extract_numbers(str(cell)))
            except Exception as e:  # result fetch is best-effort
                print(f"    (result fetch failed: {e})")
                turn["fetch_errors"].append(str(e))
        if a.text:
            text = a.text.content or ""
            turn["texts"].append(text)
            turn["numbers"].extend(_extract_numbers(text))
    return turn


def _strict_turn(w: WorkspaceClient, space_id: str, question: str) -> dict:
    """_run_turn for strict mode: a raised SDK or timeout error is a turn that
    didn't complete (exit 4), and the rest of the run still goes ahead."""
    try:
        return _run_turn(w, space_id, question)
    except Exception as e:  # noqa: BLE001 - recorded, never swallowed
        return {"status": f"ERROR ({type(e).__name__}: {e})", "detail": None}


def _evaluate(rule: dict, turn: dict, *, strict: bool) -> list[tuple[str, str, str]]:
    """One rule over one COMPLETED turn: (kind, message, extra) in check order,
    kind ok | fail | incomplete | note. A note goes in the item's reasons and
    changes no verdict. Lenient never reports incomplete or note."""
    out: list[tuple[str, str, str]] = []
    sql = turn["sql"]
    ref = rule.get("sql_must_reference")
    if ref is not None:
        if sql and not any(ref in s for s in sql):
            out.append(
                (
                    "fail",
                    f"generated SQL does not reference {ref!r}",
                    f"\nSQL: {sql[0][:500]}",
                )
            )
        elif not sql and strict:
            out.append(("fail", f"no SQL ran, so nothing references {ref!r}", ""))
    for pattern in _as_list(rule.get("sql_must_not_match")):
        hit = next((m for s in sql if (m := re.search(pattern, s, re.I))), None)
        if hit:
            token = hit.group(0)[:80]
            out.append(("fail", f"generated SQL matches {pattern!r} ({token!r})", ""))
    for needle in _as_list(rule.get("sql_must_not_reference")):
        if any(needle.lower() in s.lower() for s in sql):
            out.append(("fail", f"generated SQL references {needle!r}", ""))
    patterns = _as_list(rule.get("text_must_match"))
    if patterns:
        text = "\n".join(turn["texts"] + turn.get("descriptions", []))
        unmatched = [p for p in patterns if not re.search(p, text, re.I)]
        if not text.strip():
            out.append(("fail", "the answer has no text", ""))
        elif unmatched:
            out.append(("fail", f"the answer's text does not match {unmatched}", ""))
    if "expected_value" in rule:
        expected = float(rule["expected_value"])
        tolerance = expected * float(rule["tolerance_pct"]) / 100.0
        if strict and turn["fetch_errors"]:
            out.append(
                (
                    "incomplete",
                    f"a result fetch failed ({turn['fetch_errors'][0]}), so "
                    f"≈{expected} could not be checked",
                    "",
                )
            )
        elif any(abs(n - expected) <= tolerance for n in turn["numbers"]):
            out.append(("ok", f"ok — found ≈{expected} in answer", ""))
        else:
            seen = sorted(set(turn["numbers"]))[:12]
            out.append(
                ("fail", f"expected ≈{expected} not found (numbers seen: {seen})", "")
            )
    elif strict and turn["fetch_errors"]:
        # Only expected_value reads the result rows, so for the other rules a
        # failed fetch is a note on the item, not a verdict.
        out.append(
            (
                "note",
                f"a result fetch failed ({turn['fetch_errors'][0]}); "
                "this rule doesn't read the rows",
                "",
            )
        )
    return out


def _smoke(
    w: WorkspaceClient,
    space_id: str,
    checks,
    strict: bool = False,
    verdict: _Verdict | None = None,
    rows: list | None = None,
) -> None:
    """Known-answer conversations. Lenient (verdict None) warns, or exits on
    --strict-smoke, exactly as before; strict mode records into `verdict`."""
    print("Smoke conversations:")
    warnings = 0
    for check in checks:
        question = check["question"]
        label = check.get("label") or question
        print(f"  Q: {question}")
        if verdict is None:
            turn = _run_turn(w, space_id, question)
        else:
            turn = _strict_turn(w, space_id, question)
        if turn["status"] != "COMPLETED":
            if verdict is None:
                sys.exit(
                    f"error: smoke conversation ended {turn['status']}: {turn['detail']}"
                )
            reason = f"the turn ended {turn['status']}"
            print(f"    INCOMPLETE {reason}")
            verdict.incomplete(f"smoke {label!r}: {reason}")
            _item(rows, "smoke", 1, label, label, passed=False, reasons=[reason])
            continue
        problems, notes = [], []
        for kind, text, extra in _evaluate(check, turn, strict=verdict is not None):
            if kind == "ok":
                print(f"    {text}")
            elif kind == "note":
                print(f"    NOTE {text}")
                notes.append(text)
            elif verdict is not None:
                print(f"    {kind.upper()} {text}")
                problems.append(text)
                if kind == "fail":
                    verdict.fail(f"smoke {label!r}: {text}")
                else:
                    verdict.incomplete(f"smoke {label!r}: {text}")
            elif strict:
                sys.exit(f"error: {text}{extra}")
            else:
                print(f"    WARN {text}")
                warnings += 1
        if verdict is not None:
            _item(
                rows,
                "smoke",
                1,
                label,
                label,
                passed=not problems,
                reasons=problems + notes,
            )
    if warnings:
        print(f"  smoke finished with {warnings} warning(s) — live data may have moved")


def _refusals(
    w: WorkspaceClient,
    space_id: str,
    rules,
    repeat: int,
    verdict: _Verdict,
    rows: list,
) -> int:
    """Each refusal rule, `repeat` times. A miss in ANY run fails.
    Returns how many runs passed every rule."""
    print(f"Refusal rules ({len(rules)} x{repeat}):")
    passed_runs = 0
    summaries = []
    for k in range(1, repeat + 1):
        passed, misses, incomplete = 0, [], False
        for rule in rules:
            label = rule["label"]
            print(f"  run {k} {label}: {rule['question']}")
            turn = _strict_turn(w, space_id, rule["question"])
            if turn["status"] != "COMPLETED":
                reason = f"the turn ended {turn['status']}"
                print(f"    INCOMPLETE {reason}")
                verdict.incomplete(f"refusal {label} run {k}: {reason}")
                _item(rows, "refusal", k, label, label, passed=False, reasons=[reason])
                misses.append(f"{label} incomplete")
                incomplete = True
                continue
            # Keep each finding's kind: a check that couldn't be made is an
            # INCOMPLETE (exit 4), not a miss.
            found: dict = {"fail": [], "incomplete": [], "note": []}
            for kind, text, _ in _evaluate(rule, turn, strict=True):
                if kind != "ok":
                    tag = {"fail": "MISS", "incomplete": "INCOMPLETE"}.get(kind, "NOTE")
                    print(f"    {tag} {text}")
                    found[kind].append(text)
            problems, gaps = found["fail"], found["incomplete"]
            _item(
                rows,
                "refusal",
                k,
                label,
                label,
                passed=not (problems or gaps),
                reasons=gaps + problems + found["note"],
            )
            if gaps:
                verdict.incomplete(f"refusal {label} run {k}: {'; '.join(gaps)}")
                incomplete = True
            if problems:
                verdict.fail(f"refusal {label} run {k}: {'; '.join(problems)}")
            if gaps or problems:
                misses.append(f"{label} {'incomplete' if gaps else 'miss'}")
            else:
                passed += 1
        if not misses and not incomplete:
            passed_runs += 1
        detail = f" ({', '.join(misses)})" if misses else ""
        summaries.append(f"run {k} {passed}/{len(rules)}{detail}")
    if passed_runs == repeat:
        print(f"REFUSALS: {len(rules)}/{len(rules)} x{repeat}: PASS")
    else:
        print(f"REFUSALS: {', '.join(summaries)}: FAIL")
    return passed_runs


def _capped(reasons) -> list | None:
    """The judge's reasons as stored: a list of strs, each cut to REASON_CAP
    chars, so a leaked answer isn't copied whole into a QA table."""
    if reasons is None:
        return None
    if isinstance(reasons, str) or not isinstance(reasons, (list, tuple)):
        reasons = [reasons]
    return [
        (r if isinstance(r, str) else json.dumps(r, default=str))[:REASON_CAP]
        for r in reasons
    ]


def _item(rows, kind, pass_index, item_id, label, **fields) -> None:
    if rows is None:
        return
    row = {
        "item_kind": kind,
        "pass_index": pass_index,
        "item_id": item_id,
        "item_label": label,
        "eval_run_id": None,
        "result_id": None,
        "assessment": None,
        "passed": False,
        "reasons": None,
    }
    reasons = fields.pop("reasons", None)
    row.update(fields)
    if reasons is not None:
        row["reasons"] = json.dumps(reasons)
    rows.append(row)


def _eval_once(
    w: WorkspaceClient,
    space_id: str,
    question_ids: list,
    label: str,
    timeout_s: int = 1200,
    strict: bool = False,
):
    """Run one eval over the given benchmark ids.

    Returns (state, details, summaries, run_id): the run's final state, the
    per-result details, and the summary rows /results listed for them (paged).
    Lenient returns (None, [], [], None) when eval-runs is unavailable; strict
    raises _Incomplete instead.
    """
    try:
        run = w.api_client.do(
            "POST",
            f"/api/2.0/genie/spaces/{space_id}/eval-runs",
            body={"benchmark_question_ids": question_ids},
        )
    except Exception as e:
        if strict:
            raise _Incomplete(f"eval-runs unavailable ({e})") from None
        print(f"  eval-runs unavailable on this workspace — skipping ({e})")
        return None, [], [], None
    run_id = run.get("eval_run_id")
    if strict and not run_id:
        raise _Incomplete("the eval-runs POST returned no eval_run_id")
    deadline = time.monotonic() + timeout_s
    while True:
        state = w.api_client.do(
            "GET", f"/api/2.0/genie/spaces/{space_id}/eval-runs/{run_id}"
        )
        status = state.get("eval_run_status")
        if status == "DONE":
            break
        if status in (
            "EVALUATION_CANCELLED",
            "EVALUATION_FAILED",
            "EVALUATION_TIMEOUT",
        ):
            if strict:
                raise _Incomplete(f"eval run {run_id} ({label}) ended {status}")
            sys.exit(f"error: eval run {run_id} ({label}) ended {status}")
        if time.monotonic() > deadline:
            if strict:
                raise _Incomplete(f"eval run {run_id} ({label}) timed out in {status}")
            sys.exit(f"error: eval run {run_id} ({label}) timed out in {status}")
        print(
            f"  {status}: {state.get('num_done', 0)}/{state.get('num_questions', '?')} done"
        )
        time.sleep(15)

    details, summaries = [], []
    path = f"/api/2.0/genie/spaces/{space_id}/eval-runs/{run_id}/results"
    token, seen_tokens, pages = None, set(), 0
    while True:
        if token:
            results = w.api_client.do("GET", path, query={"page_token": token})
        else:
            results = w.api_client.do("GET", path)
        pages += 1
        for r in results.get("eval_results", []):
            summaries.append(r)
            detail = w.api_client.do("GET", f"{path}/{r['result_id']}")
            if strict and detail.get("benchmark_question_id") not in (
                None,
                r.get("benchmark_question_id"),
            ):
                raise _Incomplete(
                    f"eval run {run_id} ({label}): result {r['result_id']} is "
                    f"{detail.get('benchmark_question_id')} in its details but "
                    f"{r.get('benchmark_question_id')} in the list"
                )
            details.append(detail)
        token = results.get("next_page_token")
        if not token:
            break
        if token in seen_tokens or pages >= MAX_RESULT_PAGES:
            if strict:
                raise _Incomplete(
                    f"eval run {run_id} ({label}): results paging repeats a token "
                    f"or passes {MAX_RESULT_PAGES} pages"
                )
            break
        seen_tokens.add(token)
    return state, details, summaries, run_id


def _run_eval(w: WorkspaceClient, space_id: str, benchmark_ids: list) -> None:
    """Single full eval run over every benchmark — target 100%.

    All benchmarks are eval-scoreable by construction: the space registers no
    sql_functions, because the eval-runs beta does not capture trusted-asset
    (function-routed) answers. Trusted coverage comes from parameterized
    example SQLs, whose answers the eval captures normally.
    """
    print(f"Benchmark eval ({len(benchmark_ids)} questions, target 100%):")
    state, details, _, _ = _eval_once(w, space_id, benchmark_ids, "gate")
    if state is None:
        return
    correct = state.get("num_correct", 0)
    total = state.get("num_questions", 0)
    needs_review = state.get("num_needs_review", 0)
    failures = 0
    for d in details:
        a = d.get("assessment")
        if a in ("GOOD", None):
            continue
        if a == "NEEDS_REVIEW":
            print(
                f"    NEEDS_REVIEW: {d.get('benchmark_question_id')} "
                f"reasons={d.get('assessment_reasons')}"
            )
        else:
            failures += 1
            print(
                f"    FAILURE {a}: {d.get('benchmark_question_id')} "
                f"reasons={d.get('assessment_reasons')}"
            )
            for act in d.get("actual_response", [])[:1]:
                print(f"      genie sql: {(act.get('response') or '')[:220]}")
    pct = round(100.0 * correct / total, 1) if total else 0.0
    print(f"  RESULT: {correct}/{total} correct ({pct}%), {needs_review} needs-review")
    if failures:
        print(
            "  WARNING: benchmark failures above — investigate before relying on the space"
        )


def _strict_eval(
    w: WorkspaceClient,
    space_id: str,
    ids: list,
    label: str,
    verdict: _Verdict,
    rows: list,
    kind: str,
    pass_index: int,
    labels: dict,
):
    """One strict eval run. Returns (assessments by id, stats, run_id);
    assessments is None when the run couldn't be measured."""
    if not ids:
        verdict.incomplete(f"{label}: no questions to evaluate")
        return None, None, None
    print(f"Benchmark eval, {label} ({len(ids)} questions, strict):")
    try:
        state, details, summaries, run_id = _eval_once(
            w, space_id, list(ids), label, strict=True
        )
    except _Incomplete as e:
        verdict.incomplete(f"{label}: {e}")
        return None, None, None
    except Exception as e:  # noqa: BLE001 - an SDK error is a run not measured
        verdict.incomplete(f"{label}: {type(e).__name__}: {e}")
        return None, None, None
    requested = list(ids)
    got = [
        s.get("benchmark_question_id") or d.get("benchmark_question_id")
        for s, d in zip(summaries, details)
    ]
    counts = Counter(got)
    problems = []
    missing = [i for i in requested if not counts[i]]
    extra = sorted({str(i) for i in counts if i not in set(requested)})
    duplicated = sorted(i for i, c in counts.items() if c > 1 and i in requested)
    if missing:
        problems.append(f"no result for {len(missing)} requested id(s): {missing[:3]}")
    if extra:
        problems.append(f"results for {len(extra)} id(s) not requested: {extra[:3]}")
    if duplicated:
        problems.append(f"more than one result for {duplicated[:3]}")
    n_good = sum(1 for d in details if d.get("assessment") == "GOOD")
    if state.get("num_questions") != len(requested):
        problems.append(
            f"num_questions {state.get('num_questions')} != {len(requested)} requested"
        )
    if len(details) != len(requested):
        problems.append(f"{len(details)} results for {len(requested)} requested")
    if state.get("num_correct") != n_good:
        problems.append(f"num_correct {state.get('num_correct')} != {n_good} GOOD")
    assessments = {}
    for qid, s, d in zip(got, summaries, details):
        a = d.get("assessment")
        assessments[qid] = a
        if a != "GOOD":
            print(
                f"    {a or 'UNSCORED'}: {labels.get(qid, qid)} "
                f"reasons={d.get('assessment_reasons')}"
            )
        _item(
            rows,
            kind,
            pass_index,
            qid,
            labels.get(qid),
            eval_run_id=run_id,
            result_id=s.get("result_id"),
            assessment=a,
            passed=a == "GOOD",
            reasons=_capped(d.get("assessment_reasons")),
        )
    stats = {
        "n": len(requested),
        "good": n_good,
        "needs_review": sum(
            1 for d in details if d.get("assessment") == "NEEDS_REVIEW"
        ),
        "unscored": sum(1 for d in details if d.get("assessment") is None),
    }
    if problems:
        # Every problem, not the first.
        verdict.incomplete(f"{label}: {'; '.join(problems)}")
        return None, stats, run_id
    return assessments, stats, run_id


def _question_ids(content, space: dict, which: str) -> list:
    benchmark_ids = [
        b["id"] for b in (space.get("benchmarks") or {}).get("questions", [])
    ]
    if which == "all":
        return benchmark_ids
    attr = {"chat": "CHAT_BENCHMARK_IDS", "critical": "CRITICAL_BENCHMARK_IDS"}[which]
    return _declared_ids(content, attr, benchmark_ids)


def _declared_ids(content, attr: str, benchmark_ids: list) -> list:
    ids = getattr(content, attr, None)
    if not isinstance(ids, (list, tuple)) or not ids:
        _contract_error(f"{content.__name__} declares no {attr}")
    unknown = [i for i in ids if i not in set(benchmark_ids)]
    if unknown:
        _contract_error(
            f"{attr} has ids that aren't rendered benchmarks: {unknown[:3]}"
        )
    if len(set(ids)) != len(ids):
        _contract_error(f"{attr} repeats an id")
    return list(ids)


def _sha256(value) -> str:
    text = json.dumps(value, sort_keys=True, default=str)
    return hashlib.sha256(text.encode()).hexdigest()


def _placeholder_space(content) -> dict:
    # A fixed catalog and schema, so every target hashes the same.
    return content.build_serialized_space("__catalog__", "__schema__")


def _content_hash(content) -> str:
    """The benchmark block (the grader's answers)."""
    return _sha256(_placeholder_space(content).get("benchmarks") or {})


def _rules_hash(content) -> str:
    """Everything else that grades: the refusal rules, the smoke checks and
    the chat/critical id sets. A rule edit starts a new baseline."""
    return _sha256(
        {
            "REFUSAL_RULES": getattr(content, "REFUSAL_RULES", None),
            "SMOKE_CHECKS": getattr(content, "SMOKE_CHECKS", None),
            "CHAT_BENCHMARK_IDS": getattr(content, "CHAT_BENCHMARK_IDS", None),
            "CRITICAL_BENCHMARK_IDS": getattr(content, "CRITICAL_BENCHMARK_IDS", None),
        }
    )


def _space_hash(content) -> str:
    """The serialized space minus its benchmarks: did the space move, or the
    data under it."""
    space = dict(_placeholder_space(content))
    space.pop("benchmarks", None)
    return _sha256(space)


def _runner(w: WorkspaceClient, phi_group: str):
    try:
        me = w.current_user.me()
    except Exception:  # identity is a record, not a gate
        return None, None
    member = any((g.display or "") == phi_group for g in (me.groups or []))
    return me.user_name or me.display_name, member


def _execute(w: WorkspaceClient, warehouse_id: str, statement: str, params: dict):
    from databricks.sdk.service.sql import (
        ExecuteStatementRequestOnWaitTimeout,
        StatementParameterListItem,
    )

    try:
        resp = w.statement_execution.execute_statement(
            warehouse_id=warehouse_id,
            statement=statement,
            parameters=[
                StatementParameterListItem(name=k, value=v, type="STRING")
                for k, v in params.items()
            ],
            wait_timeout="50s",
            on_wait_timeout=ExecuteStatementRequestOnWaitTimeout.CANCEL,
        )
    except Exception as e:
        raise _Incomplete(f"results write failed ({e})") from None
    status = getattr(resp, "status", None)
    state = getattr(getattr(status, "state", None), "value", None)
    if state != "SUCCEEDED":
        message = getattr(getattr(status, "error", None), "message", None)
        raise _Incomplete(f"results write failed: state {state}: {message}")


def _write_table(w, warehouse_id, table: str, columns, rows: list) -> None:
    """CREATE IF NOT EXISTS, then one parameterized INSERT: the rows travel as
    one JSON string parameter through from_json."""
    ddl = ", ".join(f"{name} {kind}" for name, kind in columns)
    create = f"CREATE TABLE IF NOT EXISTS IDENTIFIER(:table) ({ddl})"
    try:
        _execute(w, warehouse_id, create, {"table": table})
    except _Incomplete as e:
        # Two jobs can race on the first CREATE.
        if "already exists" not in str(e).lower():
            raise
        _execute(w, warehouse_id, create, {"table": table})
    if not rows:
        return
    struct = ", ".join(f"{name}: {kind}" for name, kind in columns)
    _execute(
        w,
        warehouse_id,
        "INSERT INTO IDENTIFIER(:table) SELECT r.* FROM "
        f"(SELECT explode(from_json(:rows, 'ARRAY<STRUCT<{struct}>>')) AS r)",
        {
            "table": table,
            "rows": json.dumps(
                [{name: row.get(name) for name, _ in columns} for row in rows]
            ),
        },
    )


def _write_results(
    w, warehouse_id, schema_name, run_row: dict, item_rows: list, verdict
):
    """The question rows first, then the runs row, which marks the commit.
    The runs row takes the verdict as it stands after
    the question rows, so a failed question write leaves an INCOMPLETE runs
    row, never a PASS without its questions. A failed runs write leaves orphan
    question rows, which history joined on genie_eval_runs never reads."""
    try:
        _write_table(
            w,
            warehouse_id,
            f"{schema_name}.genie_eval_question_results",
            ITEM_COLUMNS,
            item_rows,
        )
    except _Incomplete as e:
        verdict.incomplete(f"question rows: {e}")
    run_row["verdict"] = verdict.name
    run_row["verdict_reason"] = verdict.reason
    try:
        _write_table(
            w, warehouse_id, f"{schema_name}.genie_eval_runs", RUN_COLUMNS, [run_row]
        )
    except _Incomplete as e:
        verdict.incomplete(f"runs row: {e}")
        return
    print(
        f"  results: {len(item_rows)} question rows + 1 run row ({verdict.name}) -> "
        f"{schema_name}.genie_eval_question_results / genie_eval_runs"
    )


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def _strict_plan(args, content, space: dict) -> dict:
    """Everything strict mode reads from the content module, checked before
    any call (exit 2 on a contract error)."""
    benchmark_ids = [
        b["id"] for b in (space.get("benchmarks") or {}).get("questions", [])
    ]
    plan = {
        "ids": _question_ids(content, space, args.question_ids),
        "critical": [],
        "rules": [],
        "labels": dict(getattr(content, "BENCHMARK_LABELS", {}) or {}),
    }
    # The item-count floor, and its intents report.
    if args.min_items is not None and len(plan["ids"]) < args.min_items:
        _contract_error(
            f"--question-ids {args.question_ids} selects {len(plan['ids'])} "
            f"questions, fewer than --min-items {args.min_items}"
        )
    if args.min_pass_pct is not None:
        intents = getattr(content, "BENCHMARK_INTENTS", None)
        if not isinstance(intents, dict):
            _contract_error(
                f"{content.__name__} declares no BENCHMARK_INTENTS, which "
                "--min-pass-pct needs"
            )
        unlabeled = [i for i in plan["ids"] if not intents.get(i)]
        if unlabeled:
            _contract_error(f"BENCHMARK_INTENTS has no intent for {unlabeled[:3]}")
    if args.critical_repeat:
        plan["critical"] = _declared_ids(
            content, "CRITICAL_BENCHMARK_IDS", benchmark_ids
        )
        chat = getattr(content, "CHAT_BENCHMARK_IDS", None)
        if chat and not set(plan["critical"]) <= set(chat):
            _contract_error(
                "every CRITICAL_BENCHMARK_IDS id must be in CHAT_BENCHMARK_IDS"
            )
    if args.refusal_repeat:
        rules = getattr(content, "REFUSAL_RULES", None)
        if not rules:
            _contract_error(f"{content.__name__} declares no REFUSAL_RULES")
        _check_rules(rules, "REFUSAL_RULES", refusal=True)
        plan["rules"] = list(rules)
    # Built here, before any call, so a content module that raises is exit 2,
    # not a failure at write time.
    plan["hashes"] = {
        "content_hash": _content_hash(content),
        "rules_hash": _rules_hash(content),
        "space_hash": _space_hash(content),
    }
    return plan


def _exit_reason(e: BaseException) -> str:
    """A sys.exit(str) or a raised error, as one line for the verdict."""
    if isinstance(e, SystemExit):
        return str(e.code).removeprefix("error: ").splitlines()[0]
    return f"{type(e).__name__}: {e}"


def _measure(args, w, content, space_id, space, title, plan, verdict, rows, m):
    """Every measurement strict mode makes, recorded into `m` and `verdict` as
    it goes, with no early stop."""
    labels, ids = plan["labels"], plan["ids"]
    if not args.eval_only:
        try:
            _assert_can_run(w, space_id)
            m["warehouse_id"] = _verify_roundtrip(
                w, space_id, space, title, content.SPACE_DESCRIPTION, args.content
            )
        except (SystemExit, Exception) as e:
            if isinstance(e, SystemExit) and isinstance(e.code, int):
                raise
            verdict.incomplete(f"permissions/round trip: {_exit_reason(e)}")
    if not args.skip_smoke:
        _smoke(w, space_id, content.SMOKE_CHECKS, verdict=verdict, rows=rows)

    if not args.skip_eval:
        assessments, stats, run_id = _strict_eval(
            w, space_id, ids, "run 1", verdict, rows, "benchmark", 1, labels
        )
        m["stats"] = stats
        if run_id:
            m["eval_run_ids"].append(run_id)
        if stats:
            n, good_count = stats["n"], stats["good"]
            pct = round(100.0 * good_count / n, 1) if n else 0.0
            line = (
                f"RESULT: {good_count}/{n} correct ({pct}%), "
                f"{stats['needs_review']} needs-review, {stats['unscored']} unscored"
            )
            if args.min_pass_pct is not None:
                required = -(-args.min_pass_pct * n // 100)
                m["required"] = required
                ok = good_count * 100 >= args.min_pass_pct * n
                line += (
                    f"; gate {required} = ceil({args.min_pass_pct}% x {n}): "
                    f"{'PASS' if ok else 'FAIL'}"
                )
                if assessments is not None and not ok:
                    verdict.fail(
                        f"{good_count}/{n} correct, below the gate {required} = "
                        f"ceil({args.min_pass_pct}% x {n})"
                    )
            print(line)
        intents = getattr(content, "BENCHMARK_INTENTS", None)
        if intents:
            distinct = {intents[i] for i in ids if i in intents}
            print(f"INTENTS: {len(distinct)} distinct over {len(ids)}")
        if args.critical_repeat:
            m["critical_pass_runs"] = _critical_runs(
                w,
                space_id,
                args.critical_repeat,
                plan["critical"],
                ids,
                assessments,
                verdict,
                rows,
                labels,
                m["eval_run_ids"],
            )
    if args.refusal_repeat:
        m["refusal_pass_runs"] = _refusals(
            w, space_id, plan["rules"], args.refusal_repeat, verdict, rows
        )


def _strict_main(args, w, content, space_id, space, title, plan) -> int:
    """Measure everything, write the rows (PASS, FAIL or INCOMPLETE), then
    exit 0, 3 or 4. Nothing here exits 1: an error is an INCOMPLETE."""
    verdict = _Verdict()
    rows: list = []
    started = _now()
    m = {
        "warehouse_id": None,
        "stats": None,
        "required": None,
        "critical_pass_runs": None,
        "refusal_pass_runs": None,
        "eval_run_ids": [],
        "hashes": plan["hashes"],
    }
    print(
        f"Verifying Genie space {space_id} ({title!r}) over "
        f"{args.catalog}.{args.schema}, strict"
    )
    if args.gate_defaulted:
        print("  gate: no --min-pass-pct, so 100% (strict with the eval on)")
    try:
        _measure(args, w, content, space_id, space, title, plan, verdict, rows, m)
    except (SystemExit, Exception) as e:
        if isinstance(e, SystemExit) and isinstance(e.code, int):
            raise
        verdict.incomplete(f"stopped early: {_exit_reason(e)}")

    if args.results_schema:
        # Inside a handler too, so a VERDICT line always prints.
        try:
            _record(args, w, space_id, title, started, verdict, rows, m)
        except (SystemExit, Exception) as e:
            if isinstance(e, SystemExit) and isinstance(e.code, int):
                raise
            verdict.incomplete(f"results write failed: {_exit_reason(e)}")
    print(verdict.line())
    return verdict.code


def _record(args, w, space_id, title, started, verdict, rows, m) -> None:
    """The per-item rows, then the genie_eval_runs row, for every verdict."""
    runner, phi_reader = _runner(w, args.phi_group)
    warehouse_id = m["warehouse_id"]
    if warehouse_id is None:
        try:
            warehouse_id = w.genie.get_space(space_id).warehouse_id
        except Exception as e:  # noqa: BLE001 - recorded as INCOMPLETE
            verdict.incomplete(f"results write failed: no warehouse ({e})")
            return
    if not warehouse_id:
        verdict.incomplete("results write failed: the space reports no warehouse")
        return
    stats = m["stats"]
    good_count = stats["good"] if stats else None
    run_row = {
        "run_id": uuid.uuid4().hex,
        "run_started_at": started,
        "run_finished_at": _now(),
        "space_id": space_id,
        "space_title": title,
        "content_module": args.content,
        **m["hashes"],
        "question_set": args.question_ids,
        "min_items": args.min_items,
        "num_questions": stats["n"] if stats else None,
        "num_correct": good_count,
        "num_needs_review": stats["needs_review"] if stats else None,
        "num_unscored": stats["unscored"] if stats else None,
        "pass_pct": (
            round(100.0 * good_count / stats["n"], 1) if stats and stats["n"] else None
        ),
        "min_pass_pct": args.min_pass_pct,
        "gate_required": m["required"],
        "critical_repeat": args.critical_repeat,
        "critical_pass_runs": m["critical_pass_runs"],
        "refusal_repeat": args.refusal_repeat,
        "refusal_pass_runs": m["refusal_pass_runs"],
        "eval_run_ids": m["eval_run_ids"],
        # Set by _write_results after the question rows: the final verdict,
        # unless the runs write itself fails (then there's no runs row).
        "verdict": None,
        "verdict_reason": None,
        "runner": runner,
        "runner_phi_reader": phi_reader,
        "harness_version": HARNESS_VERSION,
    }
    for row in rows:
        row["run_id"] = run_row["run_id"]
    _write_results(w, warehouse_id, args.results_schema, run_row, rows, verdict)


def _critical_runs(
    w, space_id, repeat, critical, ids, run1, verdict, rows, labels, eval_run_ids
) -> int:
    """The critical benchmarks must be GOOD in `repeat` runs. Run 1 counts when
    it asked them all; then critical-only runs, all of them, no early stop."""
    runs: list = []
    if set(critical) <= set(ids):
        runs.append(None if run1 is None else {i: run1.get(i) for i in critical})
        for qid in critical:
            if run1 is not None:
                _item(
                    rows,
                    "critical",
                    1,
                    qid,
                    labels.get(qid),
                    eval_run_id=eval_run_ids[0] if eval_run_ids else None,
                    assessment=run1.get(qid),
                    passed=run1.get(qid) == "GOOD",
                )
    for k in range(len(runs) + 1, repeat + 1):
        assessments, _, run_id = _strict_eval(
            w,
            space_id,
            critical,
            f"critical run {k}",
            verdict,
            rows,
            "critical",
            k,
            labels,
        )
        if run_id:
            eval_run_ids.append(run_id)
        runs.append(assessments)
    passed_runs = 0
    summaries = []
    for k, assessments in enumerate(runs, start=1):
        if assessments is None:
            summaries.append(f"run {k} incomplete")
            continue
        bad = [i for i in critical if assessments.get(i) != "GOOD"]
        if bad:
            names = ", ".join(
                f"{labels.get(i, i[:8])} {assessments.get(i) or 'UNSCORED'}"
                for i in bad[:3]
            )
            summaries.append(
                f"run {k} {len(critical) - len(bad)}/{len(critical)} ({names})"
            )
            verdict.fail(f"critical run {k}: {names}")
        else:
            passed_runs += 1
            summaries.append(f"run {k} {len(critical)}/{len(critical)}")
    if passed_runs == repeat:
        print(f"CRITICAL: {len(critical)}/{len(critical)} x{repeat}: PASS")
    else:
        print(f"CRITICAL: {', '.join(summaries)}: FAIL")
    return passed_runs


def _space_id(w: WorkspaceClient, space_id: str | None, title: str) -> str:
    space_id = space_id or _find_space_by_title(w, title)
    if not space_id:
        sys.exit(
            f"error: no Genie space titled {title!r} — deploy the genie "
            f"bundle first (deploy_all.py --only genie)"
        )
    return space_id


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--catalog", default=os.getenv("BUNDLE_VAR_catalog"))
    ap.add_argument(
        "--schema", default=os.getenv("BUNDLE_VAR_lakercm_schema", "lakercm")
    )
    ap.add_argument(
        "--content",
        default="genie_space_content",
        help="the space's content module under scripts/ (default: the main space's)",
    )
    ap.add_argument("--title", default=None, help="default: the module's SPACE_TITLE")
    ap.add_argument(
        "--space-id",
        default=None,
        help="verify this space id (the deploy orchestrator passes the bundle's "
        "resource id; default: find by exact title)",
    )
    ap.add_argument("--skip-smoke", action="store_true")
    ap.add_argument("--skip-eval", action="store_true")
    ap.add_argument(
        "--strict-smoke",
        action="store_true",
        help="smoke value/SQL mismatches become fatal (default: warn — demo data moves)",
    )
    ap.add_argument(
        "--strict",
        action="store_true",
        help="measure the space: exit 0 pass, 3 below a gate, 4 couldn't measure, "
        "2 contract (implied by --eval-only, --min-pass-pct, --critical-repeat, "
        "--refusal-repeat)",
    )
    ap.add_argument(
        "--eval-only",
        action="store_true",
        help="skip the permissions assert and the round trip (the QA job); "
        "implies --strict",
    )
    ap.add_argument(
        "--question-ids", choices=("all", "chat", "critical"), default="all"
    )
    ap.add_argument(
        "--min-items",
        type=int,
        default=None,
        help="exit 2 when --question-ids selects fewer questions (the QA jobs: 30)",
    )
    ap.add_argument(
        "--min-pass-pct",
        type=int,
        default=None,
        help="the score gate, 1..100 (strict with the eval on: 100 when not given)",
    )
    ap.add_argument("--critical-repeat", type=int, default=None)
    ap.add_argument("--refusal-repeat", type=int, default=None)
    ap.add_argument(
        "--results-schema",
        default=None,
        help="CATALOG.SCHEMA for genie_eval_runs / genie_eval_question_results",
    )
    ap.add_argument("--phi-group", default="lakercm-phi-readers")
    args = ap.parse_args()

    # --eval-only is the strict job's flag, so it can't run ungated.
    strict = bool(
        args.strict
        or args.eval_only
        or args.min_pass_pct is not None
        or args.critical_repeat is not None
        or args.refusal_repeat is not None
        or args.min_items is not None
    )
    if not args.catalog:
        message = "--catalog is required (or set BUNDLE_VAR_catalog)"
        if strict:
            _contract_error(message)
        sys.exit(f"error: {message}")
    # No vacuous gate: 0 would pass everything.
    if args.min_pass_pct is not None and not 1 <= args.min_pass_pct <= 100:
        _contract_error("--min-pass-pct must be an int in 1..100")
    for flag in ("critical_repeat", "refusal_repeat", "min_items"):
        value = getattr(args, flag)
        if value is not None and value < 1:
            _contract_error(f"--{flag.replace('_', '-')} must be 1 or more")
    if args.skip_eval and (args.min_pass_pct is not None or args.critical_repeat):
        _contract_error("--min-pass-pct and --critical-repeat need the eval")
    if args.results_schema and not strict:
        _contract_error("--results-schema needs --strict")
    if args.results_schema and not _RESULTS_SCHEMA.fullmatch(args.results_schema):
        _contract_error("--results-schema must be CATALOG.SCHEMA")

    step = f"importing {args.content}"
    try:
        content = _load_content(args.content)
        step = "checking SMOKE_CHECKS"
        _check_rules(content.SMOKE_CHECKS, "SMOKE_CHECKS")
        title = args.title or content.SPACE_TITLE
        step = f"{args.content}.build_serialized_space"
        space = content.build_serialized_space(args.catalog, args.schema)
        step = f"reading {args.content}'s strict contract"
        plan = _strict_plan(args, content, space) if strict else None
        if not strict and args.question_ids != "all":
            _question_ids(content, space, args.question_ids)
    except Exception as e:  # noqa: BLE001 - a content module that raises
        if not strict:
            raise  # lenient (the deploy path)
        # Strict never exits 1: a module that raises is a contract error.
        _contract_error(f"{step} raised {type(e).__name__}: {e}")

    args.gate_defaulted = False
    if strict and args.eval_only and args.skip_eval and not args.refusal_repeat:
        if args.skip_smoke or not content.SMOKE_CHECKS:
            # It would PASS having measured nothing.
            _contract_error(
                "strict would measure nothing: --eval-only skips the round trip, "
                "--skip-eval the eval, no smoke check runs and there's no "
                "--refusal-repeat"
            )
    if strict and not args.skip_eval and args.min_pass_pct is None:
        # With the eval on, strict always has a score gate: fail closed at 100,
        # recorded in the runs row. BENCHMARK_INTENTS
        # stays a requirement of an explicit --min-pass-pct only.
        args.min_pass_pct = 100
        args.gate_defaulted = True

    if strict:
        try:
            w = WorkspaceClient()
            # Exactly one space by title: :264-280 already exits on more than
            # one match, and here so does none.
            space_id = _space_id(w, args.space_id, title)
        except (SystemExit, Exception) as e:
            if isinstance(e, SystemExit) and isinstance(e.code, int):
                raise
            print(f"VERDICT: INCOMPLETE (exit 4): {_exit_reason(e)}")
            return EXIT_INCOMPLETE
        return _strict_main(args, w, content, space_id, space, title, plan)

    w = WorkspaceClient()
    space_id = _space_id(w, args.space_id, title)

    print(
        f"Verifying Genie space {space_id} ({title!r}) "
        f"over {args.catalog}.{args.schema}"
    )
    _assert_can_run(w, space_id)
    _verify_roundtrip(
        w, space_id, space, title, content.SPACE_DESCRIPTION, args.content
    )
    if not args.skip_smoke:
        _smoke(w, space_id, content.SMOKE_CHECKS, strict=args.strict_smoke)
    if not args.skip_eval:
        _run_eval(w, space_id, _question_ids(content, space, args.question_ids))

    print("\nDone.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
