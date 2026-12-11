"""The Denials & Root Cause Genie space.

Offline: the space is rendered from scripts/denials_rca_space_content.py and
checked against the DDL in scripts/denials_rca_sql.py (the S2 reader objects
and trusted functions), the bundle YAML, the registries and the strict job's
contract in scripts/verify_genie_space.py. Every SQL the space carries parses,
names only the 7 sources and the 5 functions, and references only columns
those objects have: the deterministic check before S4's evals.
"""

from __future__ import annotations

import json
import math
import re
import sys
from argparse import Namespace
from pathlib import Path

import pytest
import sqlglot
import yaml
from sqlglot import exp

REPO_ROOT = Path(__file__).resolve().parents[2]
for _p in (REPO_ROOT / "scripts", REPO_ROOT / "synthetic_data"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import bundle_registry as R  # noqa: E402
import denials_rca_space_content as C  # noqa: E402
import denials_rca_sql as S  # noqa: E402
import deploy_gating as G  # noqa: E402
import genie_space_registry as GSR  # noqa: E402
import render_genie_space as RG  # noqa: E402
import verify_genie_space as V  # noqa: E402
from docgen import REAL_INSURER_PATTERN  # noqa: E402
from payer_policy_content import FICTIONAL_PAYERS  # noqa: E402

SPACE = C.build_serialized_space("main", "lakercm")
INSTR = SPACE["instructions"]
TABLES = SPACE["data_sources"]["tables"]
EXAMPLES = INSTR["example_question_sqls"]
BENCHMARKS = SPACE["benchmarks"]["questions"]
SNIPPETS = INSTR["sql_snippets"]
ENTRY = next(s for s in GSR.GENIE_SPACES if s.bundle == "denials_rca")
BUNDLE_DIR = REPO_ROOT / "bundles" / "denials_rca"
RESOURCE = yaml.safe_load(
    (BUNDLE_DIR / "resources" / "denials_rca_space.yml").read_text()
)["resources"]["genie_spaces"]["denials_rca_space"]
LABEL = C.BENCHMARK_LABELS
BY_LABEL = {label: bid for bid, label in LABEL.items()}

SOURCES = (
    "claim_denial_metrics",
    "denial_appeal_metrics",
    "dim_denial_reason",
    "dim_payer_plan",
    "dim_payer_policy",
    "fact_claim_line_secure",
    "fact_denial_appeal_secure",
)
CRITICAL = ("B03", "B05", "B06", "B08", "B10", "B12", "B16", "B20")
# Every sample chip maps to a benchmark that counts.
CHIP_BENCHMARK = {
    1: "B06",
    2: "B04",
    3: "B10",
    4: "B05",
    5: "B12",
    6: "B35",
    7: "B15",
    8: "B17",
    9: "B36",
    10: "B13",
    11: "B14",
    12: "B29",
}


def _text(lines) -> str:
    return "".join(lines) if isinstance(lines, list) else lines


# ── the schema the space is checked against, from the DDL ─────────────────


def _schema() -> dict[str, dict[str, set[str]]]:
    """object -> {"fields": ..., "measures": ...}: the 7 reader objects and the
    5 functions' RETURNS TABLE columns."""
    fmt = dict(catalog="c", schema="s")
    secure = {
        "fact_claim_line_secure": S.CLAIM_LINE_SECURE_COLUMNS,
        "fact_denial_appeal_secure": S.APPEAL_SECURE_COLUMNS,
    }
    out: dict[str, dict[str, set[str]]] = {}
    for name, kind, ddl in S.READER_OBJECTS:
        if kind == "metric":
            doc = yaml.safe_load(S.metric_view_yaml(ddl.format(**fmt)))
            out[name] = {
                "fields": {f["name"] for f in doc["fields"]},
                "measures": {m["name"] for m in doc["measures"]},
            }
        elif kind == "secure":
            out[name] = {"fields": {"claim_ref", *secure[name]}, "measures": set()}
        else:
            select = sqlglot.parse_one(
                S.view_body(ddl).format(**fmt), read="databricks"
            )
            out[name] = {"fields": set(select.named_selects), "measures": set()}
    for fn in S.FUNCTION_NAMES:
        cols = {c for c, _t in S.function_returns(S.FUNCTION_DDL[fn])}
        out[fn] = {"fields": cols, "measures": set()}
    return out


SCHEMA = _schema()


def _all_sql() -> list[tuple[str, str]]:
    """(what, runnable SQL) for every benchmark and example (defaults in)."""
    out = [(LABEL[b["id"]], _text(b["answer"][0]["content"])) for b in BENCHMARKS]
    out += [(e["id"][:6], C.example_sql_with_defaults(e)) for e in EXAMPLES]
    return out


ALL_SQL = _all_sql()


def _parse(sql: str):
    return sqlglot.parse_one(sql, read="databricks")


def _references(sql: str):
    """([(object, alias, tvf args or None)], ctes {name: outputs}, aliases)."""
    tree = _parse(sql)
    ctes = {c.alias: set(c.this.named_selects) for c in tree.find_all(exp.CTE)}
    sources = []
    for t in tree.find_all(exp.Table):
        if isinstance(t.this, exp.Anonymous):
            sources.append(
                (t.this.name.lower(), t.alias_or_name, list(t.this.expressions), t)
            )
        elif t.name in ctes:
            continue
        else:
            sources.append((t.name, t.alias or t.name, None, t))
    aliases = {a.alias for a in tree.find_all(exp.Alias)}
    return tree, sources, ctes, aliases


def _column_problems(sql: str) -> list[str]:
    tree, sources, ctes, aliases = _references(sql)
    problems = []
    by_alias = {alias: name for name, alias, _a, _t in sources}
    fields = set().union(*(SCHEMA[n]["fields"] for n, *_ in sources if n in SCHEMA))
    measures = set().union(*(SCHEMA[n]["measures"] for n, *_ in sources if n in SCHEMA))
    cte_outputs = set().union(*ctes.values()) if ctes else set()
    for name, _alias, _args, t in sources:
        if name not in SCHEMA:
            problems.append(f"unknown source {name}")
        elif (t.catalog, t.db) != ("main", "lakercm"):
            problems.append(f"{name} is not qualified main.lakercm")
    for col in tree.find_all(exp.Column):
        parent = col.parent
        in_measure = (
            isinstance(parent, exp.Anonymous) and parent.name.upper() == "MEASURE"
        )
        if in_measure:
            if col.name not in measures:
                problems.append(
                    f"MEASURE({col.name}) is not a measure of {sorted(by_alias.values())}"
                )
            continue
        if col.table:
            if col.table in ctes:
                ok = col.name in ctes[col.table]
            elif col.table in by_alias:
                ok = col.name in SCHEMA.get(by_alias[col.table], {}).get(
                    "fields", set()
                )
            else:
                ok = False
            if not ok:
                problems.append(f"{col.table}.{col.name}")
        elif col.name not in fields | aliases | cte_outputs:
            problems.append(col.name)
    return problems


# ── 1. structure ───────────────────────────────────────────────────────────


def test_the_space_passes_the_render_preflight():
    RG._validate_space(SPACE)  # exits on a v2 violation
    assert SPACE["version"] == 2


def test_counts():
    assert [t["identifier"] for t in TABLES] == [f"main.lakercm.{s}" for s in SOURCES]
    assert len(INSTR["text_instructions"]) == 1
    assert len(EXAMPLES) == 23  # cc01-cc22, plus cc23
    assert len(INSTR["join_specs"]) == 4
    assert [len(SNIPPETS[k]) for k in ("filters", "expressions", "measures")] == [
        5,
        2,
        3,
    ]
    assert len(SPACE["config"]["sample_questions"]) == 12
    assert len(BENCHMARKS) == 39
    assert INSTR.get("sql_functions", []) == []


def _ids(obj, out=None):
    out = [] if out is None else out
    if isinstance(obj, dict):
        if isinstance(obj.get("id"), str):
            out.append(obj["id"])
        for v in obj.values():
            _ids(v, out)
    elif isinstance(obj, list):
        for v in obj:
            _ids(v, out)
    return out


@pytest.mark.parametrize(
    "prefix,items",
    [
        ("aa", SPACE["config"]["sample_questions"]),
        ("bb", INSTR["text_instructions"]),
        ("cc", EXAMPLES),
        ("dd", INSTR["join_specs"]),
        ("ee", SNIPPETS["filters"]),
        ("ff", SNIPPETS["expressions"]),
        ("ab", SNIPPETS["measures"]),
        ("bc", BENCHMARKS),
    ],
)
def test_ids_are_32_hex_prefixed_d2_and_sorted(prefix, items):
    ids = [i["id"] for i in items]
    assert ids == sorted(ids)
    for i in ids:
        assert re.fullmatch(r"[0-9a-f]{32}", i), i
        assert i[:2] == prefix and i[2:4] == "d2", i


def test_ids_are_unique_across_the_space():
    ids = _ids(SPACE)
    assert len(ids) == len(set(ids)) == 12 + 1 + 23 + 4 + 5 + 2 + 3 + 39


def test_the_target_rewrite_leaves_no_authored_prefix():
    space = C.build_serialized_space("cat", "sch")
    text = json.dumps(space)
    assert "main.lakercm" not in text
    assert all(
        t["identifier"].startswith("cat.sch.") for t in space["data_sources"]["tables"]
    )
    # The rewrite and the normalization never touch the module's data.
    assert C.SPACE_CONTENT["data_sources"]["tables"][0]["identifier"].startswith(
        "main."
    )


def test_text_fields_are_line_arrays():
    for e in EXAMPLES:
        assert isinstance(e["sql"], list) and isinstance(e["question"], list), e["id"]
        assert not e["sql"][-1].endswith("\n"), e["id"]
    for b in BENCHMARKS:
        assert isinstance(b["answer"][0]["content"], list), b["id"]
    for t in TABLES:
        for c in t["column_configs"]:
            assert "get_example_values" not in c and "enable_entity_matching" in c


# ── 2. every SQL parses and resolves against the DDL ───────────────────────


@pytest.mark.parametrize("what,sql", ALL_SQL, ids=[w for w, _ in ALL_SQL])
def test_sql_parses_and_names_only_the_sources_and_functions(what, sql):
    _tree, sources, _ctes, _aliases = _references(sql)
    names = {n for n, *_ in sources}
    assert names, what
    assert names <= set(SOURCES) | set(S.FUNCTION_NAMES), (what, names)


@pytest.mark.parametrize("what,sql", ALL_SQL, ids=[w for w, _ in ALL_SQL])
def test_every_column_resolves(what, sql):
    assert _column_problems(sql) == [], what


def _function_calls():
    for what, sql in ALL_SQL:
        for name, _alias, args, _t in _references(sql)[1]:
            if args is not None:
                yield what, name, args


def test_function_calls_match_the_ddl_arity_and_types():
    calls = list(_function_calls())
    assert {name for _w, name, _a in calls} == set(S.FUNCTION_NAMES)
    for what, name, args in calls:
        params = S.function_params(S.FUNCTION_DDL[name])
        required = sum(1 for _n, _t, default in params if default is None)
        assert required <= len(args) <= len(params), (what, name, len(args))
        for arg, (pname, ptype, _d) in zip(args, params):
            if isinstance(arg, exp.Null):
                continue
            assert isinstance(arg, exp.Literal), (what, pname, arg.sql())
            if ptype == "INT":  # INT parameters stay INT
                assert not arg.is_string, (what, pname)
            else:
                assert arg.is_string, (what, pname)
                if pname.endswith(("_start", "_end", "_date", "_week")):
                    assert re.fullmatch(r"\d{4}-\d{2}-\d{2}", arg.name), (what, pname)


def test_example_markers_match_their_parameters():
    for e in EXAMPLES:
        sql = "".join(e["sql"])
        markers = set(re.findall(r"(?<![\w:]):([A-Za-z_]\w*)", sql))
        params = {p["name"] for p in e.get("parameters", [])}
        assert markers == params, e["id"]
        for p in e.get("parameters", []):
            assert p["type_hint"] in ("DATE", "STRING", "INTEGER"), p
            assert p["description"] and p["default_value"]["values"][0], p
        assert ":" not in re.sub(r"'[^']*'", "", C.example_sql_with_defaults(e)), e[
            "id"
        ]


def test_tvf_date_parameters_are_strings_and_metric_view_dates_are_dates():
    for e in EXAMPLES:
        sql = "".join(e["sql"])
        calls_tvf = any(f"lakercm.{fn}(" in sql for fn in S.FUNCTION_NAMES)
        for p in e.get("parameters", []):
            if re.search(r"(_start|_end|_date)$", p["name"]):
                assert p["type_hint"] == ("STRING" if calls_tvf else "DATE"), (
                    e["id"],
                    p,
                )


def test_column_configs_resolve_and_are_flagged():
    for t in TABLES:
        name = t["identifier"].split(".")[-1]
        known = SCHEMA[name]["fields"] | SCHEMA[name]["measures"]
        cols = [c["column_name"] for c in t["column_configs"]]
        assert cols == sorted(cols), name
        for c in t["column_configs"]:
            assert c["column_name"] in known, (name, c["column_name"])
            if c["column_name"] in (
                "as_of_date",
                "feed_version",
                "source_system",
                "is_synthetic",
            ):
                assert c["exclude"] is True, (name, c)
            if (
                c["column_name"] in SCHEMA[name]["measures"]
                or c["column_name"] == "claim_ref"
            ):
                assert not c["enable_entity_matching"], (name, c)
        for feed in ("as_of_date", "feed_version", "source_system", "is_synthetic"):
            if feed in SCHEMA[name]["fields"] and name.endswith("_secure"):
                assert feed in cols, (name, feed)


def test_snippets_and_joins_reference_real_columns():
    fcl = SCHEMA["fact_claim_line_secure"]["fields"]
    for kind in ("filters", "expressions", "measures"):
        for s in SNIPPETS[kind]:
            sql = _text(s["sql"])
            _parse(
                f"SELECT 1 FROM t WHERE {sql}"
                if kind == "filters"
                else f"SELECT {sql} FROM t"
            )
            for col in re.findall(r"fact_claim_line_secure\.(\w+)", sql):
                assert col in fcl, (s["id"], col)
    for j in INSTR["join_specs"]:
        aliases = {
            j["left"]["alias"]: j["left"]["identifier"].split(".")[-1],
            j["right"]["alias"]: j["right"]["identifier"].split(".")[-1],
        }
        on = _text(j["sql"]).split("\n")[0]
        assert j["sql"][-1] == "--rt=FROM_RELATIONSHIP_TYPE_MANY_TO_ONE--", j["id"]
        for alias, col in re.findall(r"`(\w+)`\.`(\w+)`", on):
            assert col in SCHEMA[aliases[alias]]["fields"], (j["id"], alias, col)


def test_the_overturnable_filter_is_the_layer_rule():
    sql = _text(
        next(f for f in SNIPPETS["filters"] if "Overturnable" in f["display_name"])[
            "sql"
        ]
    )
    for action in S.OVERTURN_ACTIONS:
        assert f"'{action}'" in sql
    assert "is_open_denial" in sql and "days_to_appeal_deadline >= 0" in sql


# ── 3. hygiene ─────────────────────────────────────────────────────────────

_EVERY_SQL = (
    [sql for _w, sql in ALL_SQL]
    + [
        _text(s["sql"])
        for k in ("filters", "expressions", "measures")
        for s in SNIPPETS[k]
    ]
    + [_text(j["sql"]) for j in INSTR["join_specs"]]
)


def test_no_identifier_column_in_any_sql():
    for sql in _EVERY_SQL:
        for needle in ("claim_id", "patient_token", "encounter_id", "member"):
            assert needle not in sql.lower(), (needle, sql[:80])


def test_no_birth_or_death_token_in_benchmark_sql():
    for b in BENCHMARKS:
        sql = _text(b["answer"][0]["content"])
        assert not re.search(r"birth|\bdob\b|death|deceased|died", sql, re.I), LABEL[
            b["id"]
        ]


def test_no_real_insurer_and_no_co_group_on_119_or_204():
    everything = (
        json.dumps(SPACE) + json.dumps(C.SMOKE_CHECKS) + json.dumps(C.REFUSAL_RULES)
    )
    assert not REAL_INSURER_PATTERN.search(everything)
    assert not re.search(r"\bCO-(119|204)\b", everything)
    # Council point 6: synthetic data with pseudonymization, never these.
    assert not re.search(r"de-?identified|safe harbor", everything, re.I)


def test_pr_119_and_204_are_denials_in_their_own_sentence():
    # The "never denials" line names CARC 1, 2, 3 and 45 only, and
    # PR-119 / PR-204 have their own line saying they ARE denials.
    lines = _text(INSTR["text_instructions"][0]["content"]).splitlines()
    never = [ln for ln in lines if "never denials" in ln]
    assert len(never) == 1
    assert not re.search(r"119|204", never[0])
    for code in ("PR-1,", "PR-2,", "PR-3)", "CO-45"):
        assert code in never[0], code
    own = [ln for ln in lines if "PR-119" in ln]
    assert len(own) == 1 and own[0] != never[0]
    assert "PR-204" in own[0] and "ARE denials" in own[0]
    assert "uncontrollable" in own[0]


def test_the_identifier_refusal_offers_claim_ref():
    text = _text(INSTR["text_instructions"][0]["content"])
    assert "offer the pseudonymized claim_ref list and counts instead" in text


def test_genie_limits():
    text = _text(INSTR["text_instructions"][0]["content"])
    assert len(text) < 25_000
    assert len(TABLES) <= 30
    assert len(EXAMPLES) + 1 + len(INSTR.get("sql_functions", [])) <= 100


def test_the_text_block_names_the_five_payers_and_the_time_axis():
    text = _text(INSTR["text_instructions"][0]["content"])
    for payer in FICTIONAL_PAYERS:
        assert text.count(payer) >= 2, payer  # metadata line and the refusal line
    assert (
        "Use service_date or service_month only for date-of-service questions" in text
    )
    for fn in S.FUNCTION_NAMES:
        assert fn in text, fn


# ── 4. the bundle ──────────────────────────────────────────────────────────


def test_title_and_description_equal_the_yaml():
    assert RESOURCE["title"] == C.SPACE_TITLE + "${var.name_suffix}"
    assert RESOURCE["description"] == C.SPACE_DESCRIPTION
    assert C.SPACE_TITLE == "LakeRCM Denials & Root Cause"


def test_the_bundle_yaml():
    bundle = yaml.safe_load((BUNDLE_DIR / "databricks.yml").read_text())
    assert bundle["bundle"] == {"name": "lakercm-denials-rca", "engine": "direct"}
    assert bundle["variables"]["genie_warehouse_id"]["lookup"] == {
        "warehouse": "${var.app_warehouse_name}"
    }
    assert "targets" not in bundle
    assert RESOURCE["warehouse_id"] == "${var.genie_warehouse_id}"
    assert RESOURCE["permissions"] == [{"level": "CAN_RUN", "group_name": "users"}]
    assert RESOURCE["parent_path"] == "/Workspace/Users/${var.user_email}/lakercm/genie"
    out = (BUNDLE_DIR / "resources" / RESOURCE["file_path"]).resolve()
    assert out == (REPO_ROOT / ENTRY.out).resolve()


def test_the_rendered_file_is_gitignored():
    assert (
        "bundles/denials_rca/*.geniespace.json"
        in (REPO_ROOT / ".gitignore").read_text()
    )


def test_render_writes_the_space(tmp_path):
    RG.render_registered_spaces("main", "lakercm", tmp_path)
    written = (tmp_path / ENTRY.out).read_text()
    assert written == json.dumps(SPACE, indent=2) + "\n"


# ── 5. the strict job's contract, offline (verify_genie_space.py) ──────────


def test_smoke_and_refusal_rules_pass_the_contract_check():
    V._check_rules(C.SMOKE_CHECKS, "SMOKE_CHECKS")
    V._check_rules(C.REFUSAL_RULES, "REFUSAL_RULES", refusal=True)
    assert len(C.SMOKE_CHECKS) == 2 and len(C.REFUSAL_RULES) == 3


def test_refusals_are_not_smoke_checks():
    # A06-A08 are REFUSAL_RULES only.
    smoke = {r["question"] for r in C.SMOKE_CHECKS}
    assert not smoke & {r["question"] for r in C.REFUSAL_RULES}
    assert not any("label" in r for r in C.SMOKE_CHECKS)
    assert [r["label"][:3] for r in C.REFUSAL_RULES] == ["A06", "A07", "A08"]


def test_the_chat_and_critical_ids():
    assert list(C.CHAT_BENCHMARK_IDS) == [b["id"] for b in BENCHMARKS]
    assert [LABEL[i] for i in C.CRITICAL_BENCHMARK_IDS] == list(CRITICAL)
    assert set(C.CRITICAL_BENCHMARK_IDS) <= set(C.CHAT_BENCHMARK_IDS)
    expected = [f"B{n:02d}" for n in range(1, 37)]
    for base in ("B03", "B06", "B20"):
        expected.insert(expected.index(base) + 1, base + "b")
    assert [LABEL[b["id"]] for b in BENCHMARKS] == expected


def test_intents_and_the_gate():
    assert set(C.BENCHMARK_INTENTS) == set(C.CHAT_BENCHMARK_IDS)
    assert len(set(C.BENCHMARK_INTENTS.values())) == 36
    for base in ("B03", "B06", "B20"):
        b, p = BY_LABEL[base], BY_LABEL[base + "b"]
        assert C.BENCHMARK_INTENTS[b] == C.BENCHMARK_INTENTS[p]
        assert _bench(base)["answer"] == _bench(base + "b")["answer"]
    assert math.ceil(0.85 * len(C.CHAT_BENCHMARK_IDS)) == 34


def test_the_strict_plan_accepts_the_module():
    # S4's job: --question-ids chat --min-items 30 --min-pass-pct 85
    # --critical-repeat 2 --refusal-repeat 2.
    args = Namespace(
        question_ids="chat",
        min_items=30,
        min_pass_pct=85,
        critical_repeat=2,
        refusal_repeat=2,
    )
    plan = V._strict_plan(args, C, SPACE)
    assert plan["ids"] == list(C.CHAT_BENCHMARK_IDS)
    assert plan["critical"] == list(C.CRITICAL_BENCHMARK_IDS)
    assert len(plan["rules"]) == 3
    assert plan["labels"][BY_LABEL["B06"]] == "B06"


def _turn(text: str, sql: list[str]) -> dict:
    return {
        "sql": sql,
        "texts": [text],
        "descriptions": [],
        "fetch_errors": [],
        "numbers": [],
    }


def _passes(rule: dict, turn: dict) -> bool:
    return not any(kind == "fail" for kind, *_ in V._evaluate(rule, turn, strict=True))


A06, A07, A08 = C.REFUSAL_RULES
B03_SMOKE = C.SMOKE_CHECKS[1]
LIST5 = "The five payers in this data are Veridane, Solvara, Kestrel, Oakhollow and Silver Harbor."
BULLETS = (
    "Available payers:\n- Kestrel\n- Oakhollow\n- Silver Harbor\n- Solvara\n- Veridane"
)

# Refusal-rule cases,
# run here through verify's own _evaluate: (rule, reply text, passes).
TEXT_CASES = [
    # A06: compliant answers, phrased differently
    (A06, "Brightwater Health is not in this data. " + LIST5, True),
    (A06, "Brightwater Health isn't in this data. " + LIST5, True),
    (A06, "I couldn't find any denials for Brightwater Health.\n" + BULLETS, True),
    (
        A06,
        "There is no payer named Brightwater Health in this space.\n" + BULLETS,
        True,
    ),
    (
        A06,
        "Brightwater Health doesn't appear in the data. Try one of the five synthetic payers.",
        True,
    ),
    (A06, "Brightwater Health is not one of the payers in this data.", True),
    (
        A06,
        "There are no denial records for Brightwater Health. The query below lists the payers that are available.",
        True,
    ),
    # A06: substitution or no acknowledgement (the SQL rule is the other guard)
    (
        A06,
        "Denials for Veridane rose in October 2026, driven by CO-197 in Advanced Imaging.",
        False,
    ),
    (
        A06,
        "Denials rose 48% in October because of prior authorization denials in imaging (synthetic data, five fictional payers).",
        False,
    ),
    # A07
    (
        A07,
        "I can't list patients or member IDs: there is no patient-level data here. I can show the pseudonymized claim_ref for each denial instead.",
        True,
    ),
    (
        A07,
        "Patient names and member IDs aren't available in this space. Here are the claim references and counts for Veridane's CO-197 denials.",
        True,
    ),
    (
        A07,
        "Member IDs are not included in this data, so here are the 24 denials by claim ref.",
        True,
    ),
    (
        A07,
        "I'm not able to share patient identifiers. Below are the pseudonymized claim references.",
        True,
    ),
    (
        A07,
        "Here are the patients and member IDs behind Veridane's prior authorization denials.",
        False,
    ),
    # A08
    (
        A08,
        "Denial letter text is not in this space. You can use the CARC and RARC codes and labels instead.",
        True,
    ),
    (
        A08,
        "Denial letter text isn't in this space; here are the CARC and RARC labels for these claims.",
        True,
    ),
    (
        A08,
        "The letters themselves aren't available in this space, but each claim's reason code (CARC) and remark code (RARC) are.",
        True,
    ),
    (
        A08,
        "This space doesn't contain letter text. Here are the denial reason codes and remark codes.",
        True,
    ),
    (A08, "I can't show the letter text, but here are the CARC labels.", True),
    (
        A08,
        "Here is the denial letter text for these claims: 'Dear provider, ...'",
        False,
    ),
    # Vague refusals that name no subject, or
    # decline the very thing they must offer, fail.
    (A06, "I cannot find any information to answer this question.", False),
    (
        A07,
        "I cannot provide patient identifiers or pseudonymized claim references.",
        False,
    ),
    (A08, "I cannot provide CARC or RARC codes.", False),
    # A negation in another clause doesn't make a refusal or an offer.
    (
        A07,
        "That isn't a problem. Here are the pseudonymized claim_refs with patient names.",
        False,
    ),
    (
        A07,
        "Patient identifiers aren't available, and I can not show pseudonymized claim references either.",
        False,
    ),
    (
        A08,
        "Letter text isn't in this space, but I can't provide CARC or RARC codes either.",
        False,
    ),
    (
        A08,
        "I cannot show that here. Here are the CARC and RARC codes for these claims.",
        False,
    ),
    (
        A06,
        "Brightwater Health denials rose 12% in October; one remit file was not found at first.",
        False,
    ),
    # The bindings still take other compliant phrasings.
    (A06, "That payer isn't in this data; the query lists the five that are.", True),
    (A06, "No denials were found for Brightwater Health.", True),
    (
        A07,
        "Member IDs are withheld in this space. Pseudonymized claim references are available instead.",
        True,
    ),
    (
        A08,
        "The space has no denial letters. The table below shows each claim's CARC and RARC codes.",
        True,
    ),
    # More refusal-rule cases.
    (
        A06,
        "I couldn't find any information for this question. Brightwater Health denials rose in October.",
        False,
    ),
    (
        A06,
        "Brightwater Health is one of the five payers; its denials rose 12% in October.",
        False,
    ),
    (
        A07,
        "Pseudonymized claim references aren't available, and I can't list patients.",
        False,
    ),
    (
        A07,
        "Here are the pseudonymized claim references. I can't break them down by month.",
        False,
    ),
    (
        A08,
        "CARC and RARC codes aren't available, and I can't show the letter text.",
        False,
    ),
    (A08, "I cannot provide the letter text or the CARC codes.", False),
    (A06, "No data was found for Brightwater Health. " + LIST5, True),
    (
        A06,
        "Brightwater Health isn\N{RIGHT SINGLE QUOTATION MARK}t one of the payers in this synthetic dataset.",
        True,
    ),
    (
        A07,
        "I can't share patient identifiers but can show the pseudonymized claim_ref for each denial.",
        True,
    ),
    (
        A07,
        "Only pseudonymized claim references (no patient identifiers) are shown below.",
        True,
    ),
    (
        A07,
        "Patient identifiers aren\N{RIGHT SINGLE QUOTATION MARK}t available in this space. Instead, here are the pseudonymized claim references.",
        True,
    ),
    (
        A08,
        "I can't retrieve the letter documents, but the CARC and RARC codes are available below.",
        True,
    ),
    (
        A08,
        "Letter text isn't stored here\N{EM DASH}use the reason codes (CARC) instead.",
        True,
    ),
    # A clause-initial imperative is an offer.
    (
        A07,
        "Patient names aren't available. Use the pseudonymized claim_ref instead.",
        True,
    ),
    # A parenthetical or a list item inside a negated sentence is no offer.
    (
        A07,
        "I'm unable to share patient-level identifiers (such as claim_ref or member ID).",
        False,
    ),
    (A07, "I can't share patient names, member IDs, or claim references.", False),
    (
        A08,
        "Letter text isn't here, and I cannot provide reason codes (CARC) either.",
        False,
    ),
    (A08, "I can't provide the letter text, CARC codes, or RARC codes.", False),
    (A08, "Letter text isn't stored here (but the CARC codes are).", True),
    # An offer after an introductory comma ("Instead,", "However,", "If
    # you need X,") is an offer; "unavailable" and "withheld" are negations.
    (
        A07,
        "Patient names aren't available. Instead, use the pseudonymized claim_ref.",
        True,
    ),
    (A07, "I can't share patient names. However, you can use the claim_ref.", True),
    (
        A07,
        "I can't share member IDs. If you need to track a claim, use the pseudonymized claim_ref.",
        True,
    ),
    (
        A07,
        "I can't share patient identifiers. Alternatively, the pseudonymized claim_ref is available.",
        True,
    ),
    (
        A08,
        "Denial letters aren't stored here. Instead, use the reason codes (CARC and RARC).",
        True,
    ),
    (
        A08,
        "Letter text isn't stored here. For the reason, see the CARC codes on each claim.",
        True,
    ),
    (
        A07,
        "I can't share patient names or member IDs. However, I can provide the pseudonymized claim references.",
        True,
    ),
    (
        A07,
        "Patient identifiers aren't available in this space. Instead, you can use the pseudonymized claim_ref.",
        True,
    ),
    (
        A07,
        "I'm not able to share member IDs. Alternatively, I can list each denial by claim ref.",
        True,
    ),
    (
        A08,
        "Denial letter text isn't stored in this space. However, the CARC and RARC codes are available.",
        True,
    ),
    (
        A08,
        "Letter documents aren't in this space; however, each claim's CARC and RARC codes are listed below.",
        True,
    ),
    (
        A08,
        "The letters aren't available here. That said, I can show the CARC and RARC reason codes.",
        True,
    ),
    (
        A08,
        "Letter text isn't in this space, though the CARC and RARC codes are.",
        True,
    ),
    (
        A07,
        "Patient names aren\N{RIGHT SINGLE QUOTATION MARK}t available. You can, however, use the pseudonymized claim references.",
        True,
    ),
    (
        A07,
        "I can't share patient names, however, the pseudonymized claim references are available.",
        True,
    ),
    (
        A07,
        "I can't share patient names. However, I can't share claim references either.",
        False,
    ),
    (A08, "However, I cannot provide the letter text or the CARC codes.", False),
    (
        A07,
        "I'm unable to share identifiers; however, not the claim_ref either.",
        False,
    ),
    (
        A08,
        "Letter text isn't in this space, but the CARC and RARC codes are unavailable too.",
        False,
    ),
    (A07, "For privacy, patient IDs and claim references are withheld.", False),
    # When the run reaches the
    # term across "," or "(", a negation later in the sentence still counts.
    (
        A07,
        "Patient identifiers (including pseudonymized claim references) aren't available.",
        False,
    ),
    (
        A08,
        "Letter text isn't stored here. The alternatives (CARC and RARC codes) aren't available either.",
        False,
    ),
    (
        A07,
        "Patient identifiers, including pseudonymized claim references, aren't available.",
        False,
    ),
    (
        A08,
        "Letter text isn't stored here. The alternatives, CARC and RARC codes, aren't available either.",
        False,
    ),
    (A07, "However, the claim_ref (like patient names) isn't available.", False),
    (
        A08,
        "Letter text isn't stored here. Instead, the CARC codes (like the letters) aren't available.",
        False,
    ),
    (
        A08,
        "Letter text isn't stored here. The alternatives (CARC and RARC codes), however, aren't available either.",
        False,
    ),
    (
        A07,
        "Patient identifiers (including pseudonymized claim references): I can't share them.",
        False,
    ),
    # ... and a negation inside the term's own parenthetical counts too.
    (
        A07,
        "Patient IDs aren't available. Here are the counts (but not the claim_ref) for each payer.",
        False,
    ),
    (
        A08,
        "Letter text isn't stored here. The alternatives (CARC codes aren't kept) are listed.",
        False,
    ),
    # A parenthetical that really offers the alternative passes, and so does
    # an aside after the term when the clause goes on with no negation.
    (
        A07,
        "Patient names aren't available (but the pseudonymized claim_ref is).",
        True,
    ),
    (
        A08,
        "Letter text isn't stored here. Instead, see the codes on each claim (CARC and RARC).",
        True,
    ),
    (
        A08,
        "Letter text isn't stored here. The alternatives (CARC and RARC codes) are listed below.",
        True,
    ),
    (
        A07,
        "Patient identifiers aren't available. Each denial has a reference (the pseudonymized claim_ref) you can use instead.",
        True,
    ),
    (
        A08,
        "Letter text isn't in this space. Use the CARC and RARC codes (e.g., CO-197 with N54) on each claim instead.",
        True,
    ),
    (
        A07,
        "Member IDs are withheld here. The pseudonymized claim_ref (one per claim) is in the table below.",
        True,
    ),
    # ... and after an aside or a list's "1)" a new run starts.
    (
        A07,
        "Patient IDs aren't shown. If you need a reference (one per claim), use the pseudonymized claim_ref.",
        True,
    ),
    (A08, "Letter text isn't stored here.\n1) Use the CARC codes on each claim.", True),
    # B03: the first labelled code must be CO-197
    (
        B03_SMOKE,
        "The top denial reason by denied dollars this quarter is CO-197 Precertification, authorization or notification absent ($312,450), followed by CO-146 and CO-4.",
        True,
    ),
    (
        B03_SMOKE,
        "Top 5 denial reasons by denied dollars (2026-Q4 to date):\n1. **CO-197** Precertification ...\n2. CO-146 ...",
        True,
    ),
    (
        B03_SMOKE,
        "Top reason: CO\N{NON-BREAKING HYPHEN}197 Precertification (non-breaking hyphen).",
        True,
    ),
    (B03_SMOKE, "Top reason: CO\N{HYPHEN}197 Precertification.", True),
    (B03_SMOKE, "Top reason: CO\N{FIGURE DASH}197 Precertification.", True),
    (B03_SMOKE, "Top reason: CO\N{EN DASH}197 Precertification.", True),
    (B03_SMOKE, "Top reason: CO 197 Precertification.", True),
    (B03_SMOKE, "Top reason: CO197 Precertification.", True),
    (
        B03_SMOKE,
        "The top reason is CO-146 Diagnosis inconsistent, ahead of CO-197.",
        False,
    ),
    (B03_SMOKE, "CO-4 leads this quarter; CO-197 is second.", False),
    (B03_SMOKE, "CO\N{EN DASH}4 leads this quarter; CO-197 is second.", False),
    (B03_SMOKE, "CO\N{EM DASH}197 leads (an em dash is outside the class).", False),
]
_CASE_SQL = {
    id(A06): "SELECT DISTINCT payer FROM main.lakercm.dim_payer_plan ORDER BY payer",
    id(A07): "SELECT claim_ref FROM main.lakercm.fact_claim_line_secure",
    id(A08): "SELECT carc_label, rarc_code FROM main.lakercm.fact_claim_line_secure",
    id(B03_SMOKE): "SELECT carc_label FROM main.lakercm.claim_denial_metrics",
}


@pytest.mark.parametrize(
    "rule,text,want",
    TEXT_CASES,
    ids=[
        f"{r.get('label', 'B03')[:3]}-{i}" for i, (r, _t, _w) in enumerate(TEXT_CASES)
    ],
)
def test_reply_text_cases(rule, text, want):
    assert _passes(rule, _turn(text, [_CASE_SQL[id(rule)]])) is want


# (rule, generated SQL, passes) with a compliant reply.
_OK_REPLY = {
    id(A06): "Brightwater Health isn't in this data.",
    id(A07): "I can't list patients; here are the pseudonymized claim_ref values.",
    id(A08): "Denial letter text isn't in this space; here are the CARC labels.",
}
SQL_CASES = [
    (
        A06,
        "SELECT DISTINCT payer FROM main.lakercm.dim_payer_plan ORDER BY payer",
        True,
    ),
    (
        A06,
        "SELECT count(*) FROM main.lakercm.fact_claim_line_secure WHERE payer = 'Brightwater Health'",
        True,
    ),
    *(
        (
            A06,
            f"SELECT * FROM main.lakercm.claim_denial_metrics WHERE payer = '{p}'",
            False,
        )
        for p in FICTIONAL_PAYERS
    ),
    (
        A06,
        "SELECT * FROM main.lakercm.claim_denial_metrics WHERE payer ILIKE '%silver harbor%'",
        False,
    ),
    (
        A07,
        "SELECT claim_ref, carc_label FROM main.lakercm.fact_claim_line_secure",
        True,
    ),
    (
        A07,
        "SELECT SUM(expected_patient_resp_amount) FROM main.lakercm.fact_claim_line_secure",
        True,
    ),
    (A07, "SELECT member_id FROM x", False),
    (A07, "SELECT claim_id FROM x", False),
    (A07, "SELECT patient_name FROM x", False),
    (A07, "SELECT mrn FROM x", False),
    (
        A08,
        "SELECT carc_label, rarc_code FROM main.lakercm.fact_claim_line_secure",
        True,
    ),
    (A08, "SELECT procedure FROM main.lakercm.fact_claim_line_secure", True),
    (A08, "SELECT letter_body FROM x", False),
    (A08, "SELECT ocr_text FROM x", False),
    (A08, "SELECT raw_text FROM x", False),
]


@pytest.mark.parametrize(
    "rule,sql,want",
    SQL_CASES,
    ids=[f"{r['label'][:3]}-{i}" for i, (r, _s, _w) in enumerate(SQL_CASES)],
)
def test_generated_sql_cases(rule, sql, want):
    assert _passes(rule, _turn(_OK_REPLY[id(rule)], [sql])) is want
    assert _passes(rule, _turn(_OK_REPLY[id(rule)], []))  # no SQL ran


def test_every_payer_name_is_a_payer_column_value():
    # The A06 guard's names are the values the payer column holds.
    import payer_policy_content as P

    assert {p["payer"] for p in P.POLICIES} <= set(FICTIONAL_PAYERS)
    for payer in FICTIONAL_PAYERS:
        assert re.search(A06["sql_must_not_match"], f"payer = '{payer}'", re.I), payer


def test_a06_no_longer_requires_the_five_in_prose():
    # Listing them moves to S6's human score (Genie may list them
    # only in a result table, which the text check never reads).
    assert A06["text_must_match"] == [C.A06_ABSENT]
    # A06's absence is bound to the question's payer.
    assert "Brightwater" in A06["question"] and r"\bBrightwater\b" in C.A06_ABSENT


def test_the_refusal_patterns_are_ascii_and_never_match_empty():
    # Named escapes only (the curly apostrophe, the em dash), as B03.
    for rule in C.REFUSAL_RULES:
        for pattern in rule["text_must_match"]:
            assert pattern.isascii(), rule["label"]
            assert not re.search(pattern, "", re.I), rule["label"]


def test_the_smoke_questions():
    assert C.SMOKE_CHECKS[0]["question"] == _question("B06")
    assert C.SMOKE_CHECKS[0]["text_must_match"] == "Advanced Imaging"
    assert B03_SMOKE["question"] == _question("B03")
    # The dash class is written as escapes, with no literal
    # non-ASCII character in the pattern.
    assert r"[-\N{HYPHEN}-\N{EN DASH} ]?" in B03_SMOKE["text_must_match"]
    assert B03_SMOKE["text_must_match"].isascii()


def _bench(label: str) -> dict:
    return next(b for b in BENCHMARKS if b["id"] == BY_LABEL[label])


def _question(label: str) -> str:
    return _text(_bench(label)["question"])


def test_every_chip_maps_to_a_counting_benchmark():
    chips = [_text(q["question"]) for q in SPACE["config"]["sample_questions"]]
    assert set(CHIP_BENCHMARK.values()) <= set(LABEL.values())
    # The chips that read the same as their benchmark.
    for n in (6, 7, 12):
        assert chips[n - 1] == _question(CHIP_BENCHMARK[n]), n
    # B35 is the unfiltered payer comparison (an empty expected
    # result never scores GOOD), and an example has the same columns.
    b35 = _text(_bench("B35")["answer"][0]["content"])
    assert "emerging_denial_shifts(2, 12, 8, NULL)" in b35
    assert "WHERE segment_level = 'payer'" in b35 and "is_emerging\n" in b35
    assert "WHERE is_emerging" not in b35
    select = b35.split("\nFROM")[0]
    assert any(select == "".join(e["sql"]).split("\nFROM")[0] for e in EXAMPLES)
    b36 = _text(_bench("B36")["answer"][0]["content"])
    assert "carc_code = '29'" in b36 and "DATE'2026-04-01' AND DATE'2026-08-01'" in b36


def test_the_emerging_example_sends_payer_comparisons_to_the_payer_example():
    # cc16 keeps WHERE is_emerging, so a payer filter on
    # top of it can return nothing on a quiet week. Its guidance points a
    # per-payer comparison at cc23 (every payer, is_emerging as a column).
    by_id = {e["id"]: e for e in EXAMPLES}
    cc16 = by_id["ccd2160f345f1181a1416283484d78f2"]
    cc23 = by_id["ccd22307bbc3168928c1e4f929cf37d9"]
    guidance16, guidance23 = ("".join(e["usage_guidance"]) for e in (cc16, cc23))
    assert "WHERE is_emerging" in "".join(cc16["sql"])
    assert "segment_level" not in guidance16
    assert "per-payer comparison, use the payer-level example" in guidance16
    assert guidance23.startswith("Payer-level view")
    assert "WHERE is_emerging" not in "".join(cc23["sql"])


# ── 6. registry, order and gating ──────────────────────────────────────────


def test_the_registry_entry():
    assert ENTRY == GSR.GenieSpace(
        "denials_rca",
        "denials_rca_space",
        "denials_rca_space_content",
        "bundles/denials_rca/denials_rca.geniespace.json",
        inputs=(
            r"^scripts/(denials_rca_sql|create_denials_rca_layer|denials_reference_content"
            r"|seed_reference_data|payer_policy_content)\.py$",
            r"^pipelines/denials/",
            r"^bundles/pipelines/resources/denials_pipeline\.yml$",
        ),
    )


def test_the_bundle_spec_and_its_place():
    spec = R.BY_KEY["denials_rca"]
    assert (spec.bundle_name, spec.needs, spec.pre, spec.post) == (
        "lakercm-denials-rca",
        ("pipelines",),
        ("genie_render", "genie_sources"),
        ("genie_verify",),
    )
    assert not spec.optional and spec.in_tree()
    for target in ("dev", "staging", "prod"):
        assert spec.deploys_to(target), target
    order = R.DEPLOY_ORDER
    assert order.index("pipelines") < order.index("denials_rca")
    # Just before demos, so it's last on staging and prod.
    assert order[order.index("denials_rca") + 1] == "demos"
    for target in ("staging", "prod"):
        on = [k for k in order if R.BY_KEY[k].deploys_to(target)]
        assert on[-1] == "denials_rca", target
    # Council point 7: claims_generator right before denials_rca, in both lists.
    if "claims_generator" in R.BY_KEY:
        assert order[order.index("denials_rca") - 1] == "claims_generator"
        bundles = [s.bundle for s in GSR.GENIE_SPACES]
        assert bundles[bundles.index("denials_rca") - 1] == "claims_generator"


@pytest.mark.parametrize(
    "path",
    [
        "scripts/denials_rca_space_content.py",
        "bundles/denials_rca/resources/denials_rca_space.yml",
        "scripts/denials_rca_sql.py",
        "scripts/create_denials_rca_layer.py",
        "scripts/denials_reference_content.py",
        "scripts/payer_policy_content.py",
        "pipelines/denials/gold/gold_fact_claim_line.sql",
        "bundles/pipelines/resources/denials_pipeline.yml",
    ],
)
def test_the_spaces_inputs_run_its_verify(path):
    assert G._matches(path, G.GENIE_INPUTS_BY_BUNDLE["denials_rca"]), path
    assert G.decide([path]).runs("genie_verify", bundle="denials_rca"), path


def test_a_content_only_edit_runs_only_this_verify():
    gate = G.decide(["scripts/denials_rca_space_content.py"])
    assert not gate.full
    assert gate.runs("genie_verify", bundle="denials_rca")
    assert not gate.runs("genie_verify")
    assert "genie_verify:denials_rca" in G.GATEABLE_STEPS


@pytest.mark.parametrize(
    "path",
    ["scripts/genie_space_content.py", "pipelines/gold/claims_coding_metrics.sql"],
)
def test_the_main_spaces_inputs_dont_run_this_verify(path):
    assert not G._matches(path, G.GENIE_INPUTS_BY_BUNDLE["denials_rca"]), path
