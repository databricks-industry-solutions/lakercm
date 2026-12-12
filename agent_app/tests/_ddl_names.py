"""The repo's snake_case table and column names, read from its DDL.

no_raw_text_leak (eval/scorer_set.py) fails an answer that names a table or
column. Production monitoring runs the scorer's body alone, so it carries those
names as a literal. This collector derives the same set from the DDL, and
test_leak_code_scorer.py checks that the two are equal: a new table or column
fails CI until its name joins the scorer's literal.

Sources:
  * pipelines/**/*.sql: the Lakeflow tables, their columns, aliases and struct
    fields, except the folders in SCAN_EXCLUSIONS;
  * the Python files in PY_DDL_SOURCES: each string that holds a CREATE or
    ALTER statement (Lakebase migrations, reference and demo tables, metric and
    secure views). An f-string's `{NAME}` resolves to the module's string
    constant of that name;
  * TRACE_TABLES: the tables MLflow's trace export creates (_deploy_lib.py
    TRACE_ALERT_TABLES, plus the annotations table), with and without their
    `agent_traces_` prefix;
  * SYNCED_TABLES: the Lakebase synced table (lakebase_sync forward_sync.yml);
  * LANGGRAPH_TABLES: the checkpointer's and store's own tables and columns,
    which LangGraph creates at boot rather than a migration.

Only names with an underscore count. One-word names (status, label) are
English words, so the scorer never matches them.
"""

from __future__ import annotations

import ast
import re
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]

# Pipeline folders the scan skips (repo-relative, one folder per entry, no
# globs), each with the reason. Their names stay out of the banned set until
# the entry is dropped and the literal rewritten. Every other SQL file under
# pipelines/ is still read, so a new one there fails the drift guard.
SCAN_EXCLUSIONS = {
    "pipelines/denials": (
        "denials names reach the banned set only once the review agent gets a "
        "read path to them"
    ),
    "pipelines/ehr": (
        "EHR names reach the banned set in the first change that gives the "
        "review agent a read path to them (a tools._RT_OBJECTS entry or an "
        "agent tool), not when a Genie space appears"
    ),
}

PY_DDL_SOURCES = (
    "reviewer_app/migrations/versions/*.py",
    "scripts/seed_reference_data.py",
    "scripts/denials_demo.py",
    "scripts/create_semantic_layer.py",
    "scripts/create_governance_layer.py",
)

TRACE_TABLES = ("otel_spans", "trace_metadata", "otel_annotations")

SYNCED_TABLES = ("gold_extraction_labels_sync",)

# langgraph-checkpoint-postgres (checkpoint/postgres/base.py MIGRATIONS) and
# langgraph's PostgresStore (store/postgres/base.py): their snake_case tables
# and columns. test_leak_code_scorer checks this against the installed copies.
LANGGRAPH_TABLES = (
    "checkpoint_migrations",
    "checkpoint_blobs",
    "checkpoint_writes",
    "store_vectors",
    "thread_id",
    "checkpoint_ns",
    "checkpoint_id",
    "parent_checkpoint_id",
    "task_id",
    "task_path",
    "created_at",
    "updated_at",
    "expires_at",
    "ttl_minutes",
    "field_name",
)

# Snake_case SQL words and functions that aren't followed by "(".
_SQL_WORDS = frozenset(
    {
        "current_timestamp",
        "current_date",
        "current_user",
        "session_user",
        "double_precision",
        "timestamp_ntz",
        "timestamp_ltz",
        "if_not_exists",
    }
)

_CREATE_OR_ALTER = re.compile(
    r"\b(?:CREATE|ALTER)\s+(?:OR\s+(?:REFRESH|REPLACE)\s+)?"
    r"(?:UNIQUE\s+)?(?:STREAMING\s+|TEMP(?:ORARY)?\s+|MATERIALIZED\s+)?"
    r"(?:TABLE|VIEW)\b",
    re.IGNORECASE,
)
_STRUCT_FIELD = re.compile(
    r"\b([A-Za-z_]\w*)\s*:\s*(?:STRING|INT|INTEGER|BIGINT|DOUBLE|FLOAT|BOOLEAN|"
    r"TIMESTAMP|DATE|ARRAY|STRUCT|MAP|DECIMAL|LONG|VARIANT)\b",
    re.IGNORECASE,
)
# A quoted name followed by a value that isn't another literal: named_struct's
# field names ('page_number', COALESCE(...)), not map('version', '2.1').
_QUOTED_FIELD = re.compile(r"'([A-Za-z_]\w*)'\s*,\s*(?!')")
_YAML_NAME = re.compile(r"^\s*-?\s*name:\s*([A-Za-z_]\w*)\s*$", re.MULTILINE)
_YAML_EXPR = re.compile(r"^\s*(?:expr|source):\s*(.+)$", re.MULTILINE)
_METRIC_BODY = re.compile(r"\$\$(.*?)\$\$", re.DOTALL)
_METRIC_YAML = re.compile(r"^\s*(?:measures|dimensions|fields):\s*$", re.MULTILINE)
# The object a CREATE names (the last part of a qualified name).
_CREATE_TARGET = re.compile(
    r"\b(?:TABLE|VIEW)\s+(?:IF\s+NOT\s+EXISTS\s+)?(?:[\w{}$]+\.)*([A-Za-z_]\w*)",
    re.IGNORECASE,
)
_IDENT = re.compile(r"(?<![\w$])([A-Za-z_]\w*)\b(?!\s*\()")
# Not table or column names: constraint names, CTE names (`x AS (`), and
# ${...} pipeline parameters.
_CONSTRAINT = re.compile(r"\bCONSTRAINT\s+\w+", re.IGNORECASE)
_CTE = re.compile(r"\b\w+\s+AS\s*\(", re.IGNORECASE)
_PARAM = re.compile(r"\$\{[^}]*\}|%\(\w+\)s")


def _strip_sql(sql: str) -> str:
    """The SQL with comments and quoted literals blanked out."""
    sql = re.sub(r"--[^\n]*", " ", sql)
    sql = re.sub(r"/\*.*?\*/", " ", sql, flags=re.DOTALL)
    sql = re.sub(r"'(?:[^']|'')*'", " ", sql)
    return re.sub(r'"(?:[^"\\]|\\.)*"', " ", sql)


def _yaml_names(body: str) -> set[str]:
    """A metric view's field and measure names, and the names its expressions
    and source read. Its comments are prose, so they're skipped."""
    names = set(_YAML_NAME.findall(body))
    for expr in _YAML_EXPR.findall(body):
        names |= sql_names(expr.strip().strip("\"'"))
    return names


def sql_names(sql: str) -> set[str]:
    """Table, column, alias and struct-field names in one SQL text."""
    names: set[str] = set()
    for body in _METRIC_BODY.findall(sql):
        names |= _yaml_names(body)
    sql = _METRIC_BODY.sub(" ", sql)
    if _METRIC_YAML.search(sql):
        return {n.lower() for n in names | _yaml_names(sql) if "_" in n.strip("_")}
    sql = _PARAM.sub(" ", sql)
    names.update(_CREATE_TARGET.findall(_strip_sql(sql)))
    names.update(_STRUCT_FIELD.findall(sql))
    names.update(_QUOTED_FIELD.findall(re.sub(r"--[^\n]*", " ", sql)))
    bare = _CTE.sub(" ", _CONSTRAINT.sub(" ", _strip_sql(sql)))
    names.update(_IDENT.findall(bare))
    return {n.lower() for n in names if "_" in n.strip("_")} - _SQL_WORDS


def _module_constants(tree: ast.Module) -> dict[str, str]:
    return {
        t.id: node.value.value
        for node in tree.body
        if isinstance(node, ast.Assign)
        and isinstance(node.value, ast.Constant)
        and isinstance(node.value.value, str)
        for t in node.targets
        if isinstance(t, ast.Name)
    }


def _docstring_nodes(tree: ast.Module) -> set[int]:
    ids = set()
    for node in ast.walk(tree):
        if isinstance(
            node, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)
        ):
            body = node.body
            if (
                body
                and isinstance(body[0], ast.Expr)
                and isinstance(body[0].value, ast.Constant)
                and isinstance(body[0].value.value, str)
            ):
                ids.add(id(body[0].value))
    return ids


def python_sql_strings(path: Path) -> list[str]:
    """Every string in `path` that holds a CREATE or ALTER statement.

    Adjacent literals are already one Constant. An f-string is rebuilt with
    each `{NAME}` replaced by the module's string constant NAME, or a blank.
    Docstrings are skipped: they describe DDL, they don't run it.
    """
    tree = ast.parse(path.read_text(encoding="utf-8"))
    constants = _module_constants(tree)
    skip = _docstring_nodes(tree)
    inner = set()
    out = []
    for node in ast.walk(tree):
        if isinstance(node, ast.JoinedStr):
            parts = []
            for v in node.values:
                inner.add(id(v))
                if isinstance(v, ast.Constant):
                    parts.append(str(v.value))
                elif isinstance(v, ast.FormattedValue) and isinstance(
                    v.value, ast.Name
                ):
                    parts.append(constants.get(v.value.id, "{x}"))
                else:
                    parts.append("{x}")
            out.append("".join(parts))
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Constant)
            and isinstance(node.value, str)
            and id(node) not in skip
            and id(node) not in inner
        ):
            out.append(node.value)
    keep = [s for s in out if _CREATE_OR_ALTER.search(s)]
    # SQL kept in a module constant and formatted into the CREATE later
    # (denials_demo's GENERATOR_SQL and METRIC_VIEW_YAML).
    keep += [v for k, v in constants.items() if k.endswith(("_SQL", "_DDL", "_YAML"))]
    return keep


def pipeline_sql_files(repo: Path = REPO) -> list[Path]:
    """pipelines/**/*.sql, minus the folders in SCAN_EXCLUSIONS."""
    skip = [repo / folder for folder in SCAN_EXCLUSIONS]
    return [
        f
        for f in sorted((repo / "pipelines").rglob("*.sql"))
        if not any(f.is_relative_to(folder) for folder in skip)
    ]


def ddl_names(repo: Path = REPO) -> set[str]:
    """The snake_case table and column names the repo's DDL defines."""
    names: set[str] = set()
    for f in pipeline_sql_files(repo):
        names |= sql_names(f.read_text(encoding="utf-8"))
    for pattern in PY_DDL_SOURCES:
        for f in sorted(repo.glob(pattern)):
            for sql in python_sql_strings(f):
                names |= sql_names(sql)
    for suffix in TRACE_TABLES:
        names |= {suffix, f"agent_traces_{suffix}"}
    names |= set(SYNCED_TABLES) | set(LANGGRAPH_TABLES)
    return names
