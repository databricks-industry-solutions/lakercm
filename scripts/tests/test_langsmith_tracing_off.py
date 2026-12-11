"""LangSmith tracing stays off: no bundle env turns it on, no agent code calls it.

Why:
orjson 3.13.0 ships in the agent app (pulled in by langsmith, langgraph-sdk and
langgraph-checkpoint-postgres) with PYSEC-2026-4403, PYSEC-2026-4404,
PYSEC-2026-4405 and PYSEC-2026-4406 open and no fixed release. The dated
pip-audit exemption for those four ids (in the development repository's
security workflow) rests on that read: with today's config nothing in the agent app calls
orjson.loads or orjson.dumps. The one live path is LangSmith tracing, which
serializes every traced step (user text, model output, tool I/O, retrieved
text) with orjson.dumps (langsmith/_internal/_serde.py:268). It is off only
because nothing sets LANGSMITH_TRACING[_V2] / LANGCHAIN_TRACING[_V2] and no code
turns it on (langsmith/utils.py tracing_is_enabled; langchain_core
callbacks/manager.py adds the LangChainTracer only then).

These tests turn "it's off today" into a check that fails if someone turns it on:
  1. no env block the bundles set (app `config.env`, app.yaml `env`, cluster
     `spark_env_vars`, serving `environment_vars`, ...) sets a LANGSMITH_*
     variable or LANGCHAIN_TRACING, LANGCHAIN_TRACING_V2, LANGCHAIN_API_KEY,
     LANGCHAIN_ENDPOINT or LANGCHAIN_PROJECT, and no other bundle YAML key
     names one, or value is one or sets one (NAME=...);
  2. no agent_app/ code outside tests, and no notebook or file a bundle job
     runs (the eval jobs), imports langsmith, calls tracing_v2_enabled(),
     tracing_context(), langsmith/ls.configure() or LangChainTracer(), has a
     string that is one of those variables (os.environ[...] = ...) or sets one
     (NAME=...), or names one in a notebook magic (%env, %sh).
Prose doesn't count: YAML `description:` / `comment:` values, docstrings, log,
warning and exception messages, comments, and %md cells may name a variable.
Each check has a negative control below (and the prose a clean one), and the
real runs assert they read the agent app's env block and the agent and
eval-job sources, so they can't pass by reading nothing.

Want LangSmith on? First land a fixed orjson and drop the
--ignore-vuln entries from security.yml, then change this test with them.

Run from the repo root:
    python3 -m pytest scripts/tests/test_langsmith_tracing_off.py
"""

from __future__ import annotations

import ast
import json
import re
import tempfile
import textwrap
import unittest
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[2]

# A variable LangSmith reads (every LANGSMITH_*), or a LANGCHAIN_* one that
# turns tracing on or points it somewhere. Case-insensitive on purpose: a fence.
_ENV_NAME = r"LANGSMITH_\w*|LANGCHAIN_(?:TRACING_V2|TRACING|API_KEY|ENDPOINT|PROJECT)"
FORBIDDEN_ENV_NAME = re.compile(_ENV_NAME, re.IGNORECASE)
FORBIDDEN_ENV_IN_TEXT = re.compile(
    rf"(?<![A-Za-z0-9_])(?:{_ENV_NAME})(?![A-Za-z0-9_])", re.IGNORECASE
)
# `NAME=value` inside a string: a shell command or an env list built in code.
FORBIDDEN_ENV_ASSIGN = re.compile(
    rf"(?<![A-Za-z0-9_])(?:{_ENV_NAME})(?![A-Za-z0-9_])\s*=", re.IGNORECASE
)
# Databricks source notebooks: the header, the cell break, a `# MAGIC` line
# (a magic cell's lines), and the magics whose cell is markdown, not run.
NOTEBOOK_HEADER = "# Databricks notebook source"
CELL_BREAK = "# COMMAND ----------"
MAGIC_LINE = re.compile(r"^# MAGIC(?:\s(.*))?$")
DOC_MAGICS = frozenset({"%md", "%md-sandbox"})

# Bundle keys whose value is a {NAME: value} env map (jobs/pipelines clusters,
# model serving entities). Apps use `env:` as a list of {name, value}.
ENV_MAP_KEYS = frozenset(
    {"spark_env_vars", "environment_vars", "environment_variables", "env_vars"}
)
# Bundle keys whose string value is prose for people (variables, UC objects).
DOC_KEYS = frozenset({"description", "comment"})
# Calls whose string arguments are a message, not config: logging, warnings,
# print (to stdout), and exception constructors (names ending Error, ...).
MESSAGE_CALLS = frozenset(
    {"debug", "info", "warning", "warn", "error", "exception", "critical", "print"}
)
EXCEPTION_SUFFIXES = ("Error", "Exception", "Warning")
# Bundle keys that point a job task at a source file the job runs.
JOB_SOURCE_KEYS = frozenset({"notebook_path", "python_file"})
# Calls (and imported names) that turn LangSmith tracing on in code.
TRACING_CALLS = frozenset({"tracing_v2_enabled", "tracing_context", "LangChainTracer"})
LANGSMITH_ALIASES = frozenset({"langsmith", "ls"})

AGENT_APP_RESOURCE = Path("bundles/apps/resources/agent_app.yml")
AGENT_ENV_PATH = ("resources", "apps", "lakercm_agent_app", "config", "env")


def is_forbidden_env_name(name: object) -> bool:
    return bool(FORBIDDEN_ENV_NAME.fullmatch(str(name).strip()))


def sets_forbidden_env(text: str) -> bool:
    """`text` is a variable's name or sets one; a mention in prose isn't."""
    return is_forbidden_env_name(text) or bool(FORBIDDEN_ENV_ASSIGN.search(text))


def _rel(repo: Path, path: Path) -> str:
    try:
        return path.relative_to(repo).as_posix()
    except ValueError:
        return path.as_posix()


def _hidden(repo: Path, path: Path) -> bool:
    """Bundle deploy state (.databricks/) and other dot dirs aren't config."""
    return any(part.startswith(".") for part in path.relative_to(repo).parts)


# ── 1. bundle and app.yaml env ──────────────────────────────────────────────


def env_entries(node, path=()):
    """Yield (path, NAME) for every env var a bundle or app.yaml tree sets."""
    if isinstance(node, dict):
        for key, value in node.items():
            here = path + (str(key),)
            if key == "env" and isinstance(value, list):
                for entry in value:
                    if isinstance(entry, dict) and "name" in entry:
                        yield here, str(entry["name"])
            elif key in ENV_MAP_KEYS and isinstance(value, dict):
                for name in value:
                    yield here, str(name)
            yield from env_entries(value, here)
    elif isinstance(node, list):
        for i, item in enumerate(node):
            yield from env_entries(item, path + (str(i),))


def forbidden_scalars(node, path=()):
    """Yield (path, text) for a key that names a variable, or a string that is
    one or sets one, anywhere in the tree.

    The backstop for env set through a shape env_entries doesn't know, e.g. a
    `command: [env, LANGSMITH_TRACING=true, uvicorn, ...]`, a variable whose
    value is a name, or a new resource. Prose passes: `description:` and
    `comment:` strings aren't read, and a string that only mentions a name
    ("LANGSMITH_TRACING stays unset") doesn't count.
    """
    if isinstance(node, dict):
        for key, value in node.items():
            here = path + (str(key),)
            if isinstance(key, str) and FORBIDDEN_ENV_IN_TEXT.search(key):
                yield here, key
            if key in DOC_KEYS and isinstance(value, str):
                continue
            yield from forbidden_scalars(value, here)
    elif isinstance(node, list):
        for i, item in enumerate(node):
            yield from forbidden_scalars(item, path + (str(i),))
    elif isinstance(node, str) and sets_forbidden_env(node):
        yield path, node


def _app_source_dirs(yml: Path, doc) -> list[Path]:
    apps = ((doc or {}).get("resources") or {}).get("apps") or {}
    dirs = []
    for app in apps.values():
        src = (app or {}).get("source_code_path")
        if isinstance(src, str) and "${" not in src and not src.startswith("/"):
            dirs.append((yml.parent / src).resolve())
    return dirs


def scan_env(repo: Path) -> dict:
    """Read every bundle YAML file and every bundled app's app.yaml."""
    bundles = repo / "bundles"
    files = sorted(
        p
        for p in bundles.rglob("*")
        if p.suffix in (".yml", ".yaml") and p.is_file() and not _hidden(repo, p)
    )
    docs = {p: yaml.safe_load(p.read_text()) for p in files}
    for yml, doc in list(docs.items()):
        for src in _app_source_dirs(yml, doc):
            for name in ("app.yaml", "app.yml"):
                app_yaml = src / name
                # A fetched app tree (ontobricks' build/) may be absent: skip.
                if app_yaml.is_file() and app_yaml not in docs:
                    docs[app_yaml] = yaml.safe_load(app_yaml.read_text())
    env, violations = [], []
    for path, doc in docs.items():
        rel = _rel(repo, path)
        for where, name in env_entries(doc):
            env.append((rel, where, name))
            if is_forbidden_env_name(name):
                violations.append(f"{rel}: {'.'.join(where)} sets {name}")
        for where, text in forbidden_scalars(doc):
            violations.append(f"{rel}: {'.'.join(where)} names {text!r}")
    return {
        "files": sorted(_rel(repo, p) for p in docs),
        "env": env,
        "violations": sorted(set(violations)),
    }


def agent_env_names(scan: dict) -> list[str]:
    return [
        name
        for rel, where, name in scan["env"]
        if rel == AGENT_APP_RESOURCE.as_posix() and where == AGENT_ENV_PATH
    ]


# ── 2. agent and eval-job source ────────────────────────────────────────────


def _job_sources(repo: Path, scan_files: list[str]) -> list[Path]:
    """Files the bundle's job tasks run, resolved like the bundle does."""
    found = []

    def walk(node, yml):
        if isinstance(node, dict):
            for key, value in node.items():
                if key in JOB_SOURCE_KEYS and isinstance(value, str):
                    if "${" not in value and not value.startswith("/"):
                        found.append((yml, value))
                walk(value, yml)
        elif isinstance(node, list):
            for item in node:
                walk(item, yml)

    for rel in scan_files:
        if rel.startswith("bundles/"):
            walk(yaml.safe_load((repo / rel).read_text()), repo / rel)
    sources = []
    for yml, value in found:
        base = (yml.parent / value).resolve()
        candidates = [base, base.with_suffix(".py"), base.with_suffix(".ipynb")]
        hit = next((c for c in candidates if c.is_file()), None)
        # A job that points at a missing file fails here, not silently.
        sources.append(hit if hit is not None else base)
    return sources


def source_files(repo: Path) -> list[Path]:
    agent = repo / "agent_app"
    files = {
        p
        for p in agent.rglob("*")
        if p.suffix in (".py", ".ipynb")
        and p.is_file()
        and not _hidden(repo, p)
        and "tests" not in p.relative_to(agent).parts
        and "__pycache__" not in p.parts
    }
    files.update(_job_sources(repo, scan_env(repo)["files"]))
    return sorted(files)


def _read_source(path: Path) -> tuple[str, list[tuple[int, str]]]:
    """(the Python text, the notebook magic lines as (line number, text)).

    A magic is a line the notebook runs that isn't Python: an .ipynb code-cell
    line starting with % or !, or a `# MAGIC` line of a Databricks source
    notebook outside its %md cells. A plain comment (`# ! ...`) isn't one.
    """
    if path.suffix == ".ipynb":
        lines, magics = [], []
        for cell in json.loads(path.read_text()).get("cells") or []:
            if cell.get("cell_type") != "code":
                continue
            src = cell.get("source") or ""
            text = "".join(src) if isinstance(src, list) else str(src)
            for line in text.splitlines():
                if line.lstrip()[:1] in ("%", "!"):
                    magics.append((len(lines) + 1, line))
                    line = "# " + line  # not Python: keep the line numbers
                lines.append(line)
        return "\n".join(lines), magics
    text = path.read_text()
    lines = text.splitlines()
    if not lines or lines[0].strip() != NOTEBOOK_HEADER:
        return text, []
    magics, cell_magic = [], None
    for lineno, line in enumerate(lines, 1):
        if line.strip() == CELL_BREAK:
            cell_magic = None
        elif match := MAGIC_LINE.match(line):
            body = match.group(1) or ""
            if cell_magic is None:  # a magic cell's first line names its kind
                cell_magic = (body.split() or [""])[0]
            if cell_magic not in DOC_MAGICS:
                magics.append((lineno, body))
    return text, magics


def _callee(func) -> str | None:
    if isinstance(func, ast.Name):
        return func.id
    if isinstance(func, ast.Attribute):
        return func.attr
    return None


def _prose_strings(tree) -> set[int]:
    """ids of the string constants that are prose: a docstring (any bare string
    statement) or a message argument of a log, warning, print or exception
    call. Only direct arguments, so a call nested in a message still counts."""
    prose = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Expr):
            prose.append(node.value)
        elif isinstance(node, ast.Call):
            name = _callee(node.func) or ""
            to_stdout = name != "print" or not any(
                k.arg == "file" for k in node.keywords
            )
            if (name in MESSAGE_CALLS and to_stdout) or name.endswith(
                EXCEPTION_SUFFIXES
            ):
                prose.extend(node.args)
    ids = set()
    for node in prose:
        parts = node.values if isinstance(node, ast.JoinedStr) else [node]
        ids.update(id(part) for part in parts if isinstance(part, ast.Constant))
    return ids


def langsmith_uses(source: str, label: str) -> list[str]:
    """Every import, call or env name in `source` that could turn LangSmith on."""
    hits = []
    tree = ast.parse(source, label)
    prose = _prose_strings(tree)
    for node in ast.walk(tree):
        at = f"{label}:{getattr(node, 'lineno', '?')}"
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.split(".")[0] == "langsmith":
                    hits.append(f"{at}: import {alias.name}")
        elif isinstance(node, ast.ImportFrom):
            module = node.module or ""
            if node.level == 0 and module.split(".")[0] == "langsmith":
                hits.append(f"{at}: from {module} import ...")
            for alias in node.names:
                if alias.name in TRACING_CALLS:
                    hits.append(f"{at}: from {module} import {alias.name}")
        elif isinstance(node, ast.Call):
            name = _callee(node.func)
            if name in TRACING_CALLS:
                hits.append(f"{at}: calls {name}(")
            elif (
                name == "configure"
                and isinstance(node.func, ast.Attribute)
                and isinstance(node.func.value, ast.Name)
                and node.func.value.id in LANGSMITH_ALIASES
            ):
                hits.append(f"{at}: calls {node.func.value.id}.configure(")
            elif name in ("import_module", "__import__") and any(
                isinstance(arg, ast.Constant)
                and isinstance(arg.value, str)
                and arg.value.split(".")[0] == "langsmith"
                for arg in node.args
            ):
                hits.append(f"{at}: imports langsmith dynamically")
        elif (
            isinstance(node, ast.Constant)
            and isinstance(node.value, str)
            and id(node) not in prose
        ):
            if is_forbidden_env_name(node.value):
                hits.append(f"{at}: names env var {node.value}")
            elif FORBIDDEN_ENV_ASSIGN.search(node.value):
                hits.append(f"{at}: sets an env var in a string {node.value!r}")
    return hits


def magic_env_uses(magics: list[tuple[int, str]], label: str) -> list[str]:
    """Magics are comments to ast: `%env LANGSMITH_TRACING=true`, a %sh cell."""
    hits = []
    for lineno, line in magics:
        match = FORBIDDEN_ENV_IN_TEXT.search(line)
        if match:
            hits.append(f"{label}:{lineno}: a notebook magic names {match.group(0)}")
    return hits


def scan_sources(repo: Path) -> dict:
    files = source_files(repo)
    violations = []
    for path in files:
        rel = _rel(repo, path)
        if not path.is_file():
            violations.append(f"{rel}: a bundle job runs it, but it doesn't exist")
            continue
        text, magics = _read_source(path)
        violations.extend(langsmith_uses(text, rel))
        violations.extend(magic_env_uses(magics, rel))
    return {"files": [_rel(repo, p) for p in files], "violations": violations}


# ── the checks ──────────────────────────────────────────────────────────────

WHY = (
    "LangSmith tracing must stay off: it runs orjson.dumps on user and model "
    "text, and the pip-audit exemption for PYSEC-2026-4403..4406 depends on "
    "that path being unreachable."
)


def assert_none(test: unittest.TestCase, violations: list[str]) -> None:
    test.assertEqual(violations, [], WHY)


def assert_read_agent_env(test: unittest.TestCase, scan: dict) -> None:
    names = agent_env_names(scan)
    test.assertIn(AGENT_APP_RESOURCE.as_posix(), scan["files"])
    test.assertGreaterEqual(
        len(names), 10, f"the agent app's config env wasn't read: {names}"
    )
    test.assertIn("MLFLOW_TRACKING_URI", names)


class TestBundleEnvKeepsLangSmithOff(unittest.TestCase):
    def test_no_bundle_or_app_env_turns_langsmith_on(self):
        assert_none(self, scan_env(REPO)["violations"])

    def test_the_scan_read_the_agent_env_and_the_eval_jobs(self):
        scan = scan_env(REPO)
        assert_read_agent_env(self, scan)
        for rel in (
            "agent_app/app.yaml",  # via the agent resource's source_code_path
            "bundles/jobs/resources/eval_jobs.yml",
            "bundles/_shared/variables.yml",
            "bundles/_shared/targets.yml",
        ):
            self.assertIn(rel, scan["files"])
        self.assertFalse([f for f in scan["files"] if "/.databricks/" in f])


class TestAgentCodeKeepsLangSmithOff(unittest.TestCase):
    def test_no_agent_or_job_code_imports_or_turns_on_langsmith(self):
        assert_none(self, scan_sources(REPO)["violations"])

    def test_the_scan_read_the_agent_and_eval_job_sources(self):
        files = scan_sources(REPO)["files"]
        for rel in (
            "agent_app/main.py",
            "agent_app/agent/graph.py",
            "agent_app/services/tracing.py",
            "agent_app/eval/run_eval.py",
            "agent_app/notebooks/register_scorers.py",
            "jobs/generate_eval_dataset.py",  # eval_jobs.yml notebook_path
            "jobs/gepa_optimize.py",
        ):
            self.assertIn(rel, files)
        self.assertFalse([f for f in files if f.startswith("agent_app/tests/")])


# ── negative controls: the same functions, on trees that turn it on ─────────


def _tree(root: Path, files: dict[str, str]) -> Path:
    for rel, text in files.items():
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(textwrap.dedent(text).lstrip())
    return root


AGENT_RESOURCE_WITH_TRACING = """
resources:
  apps:
    lakercm_agent_app:
      source_code_path: ../../../agent_app
      config:
        command: ["env", "LANGSMITH_TRACING=true", "uvicorn", "main:app"]
        env:
          - name: LOG_LEVEL
            value: "INFO"
          - name: LANGCHAIN_CALLBACKS_BACKGROUND
            value: "true"
          - name: langsmith_api_key
            value_from: langsmith-key
          - name: LANGCHAIN_TRACING_V2
            value: "true"
"""

EVAL_JOB_WITH_TRACING = """
resources:
  jobs:
    eval_job:
      job_clusters:
        - job_cluster_key: main
          new_cluster:
            spark_env_vars:
              LANGCHAIN_PROJECT: lakercm-eval
              PYSPARK_PYTHON: /databricks/python3/bin/python3
      tasks:
        - task_key: run
          notebook_task:
            notebook_path: ../../../jobs/eval_notebook
"""

SERVING_WITH_TRACING = """
resources:
  model_serving_endpoints:
    ep:
      config:
        served_entities:
          - environment_vars:
              LANGCHAIN_ENDPOINT: http://127.0.0.1:9
"""

TARGET_VARIABLE_WITH_TRACING = """
variables:
  tracing_flag:
    description: Only this field is prose; the default is still read.
    default: LANGSMITH_TRACING
targets:
  dev:
    variables:
      tracing_flag_name: LANGSMITH_TRACING_V2
"""

APP_YAML_WITH_TRACING = """
command: [uvicorn, main:app]
env:
  - name: LANGCHAIN_API_KEY
    valueFrom: langsmith-key
  - name: PGPORT
    value: "5432"
"""

# Clean: docs that name a variable (the review's YAML sample).
PROSE_YAML = """
variables:
  agent_log_level:
    description: Never set LANGSMITH_TRACING=true on the agent app (fence test).
    default: INFO
resources:
  schemas:
    lakercm:
      name: lakercm
      comment: "LANGCHAIN_API_KEY stays unset; export LANGCHAIN_API_KEY=x isn't run"
  jobs:
    eval_job:
      tags:
        note: LangSmith is off, LANGSMITH_TRACING is unset
"""

PROSE_PY = '''
"""Never set LANGSMITH_TRACING=true: see the fence test."""
# ! Never set LANGSMITH_TRACING
# %env LANGSMITH_TRACING=true in a .py comment is not a magic
import logging

log = logging.getLogger(__name__)


def run(flag):
    """Callers must not export LANGSMITH_TRACING=true."""
    log.warning("LANGSMITH_TRACING=%s would send traces out", flag)
    print(f"LANGCHAIN_TRACING_V2={flag} is ignored here")
    raise RuntimeError("unset LANGCHAIN_API_KEY=... first")
'''

PROSE_NOTEBOOK = """
# Databricks notebook source
# MAGIC %md
# MAGIC # Docs only
# MAGIC Never set LANGSMITH_TRACING=true in this job.

# COMMAND ----------

# MAGIC %md-sandbox LANGCHAIN_TRACING_V2=true is not set here either

# COMMAND ----------

# MAGIC %pip install mlflow

# COMMAND ----------

# ! Never set LANGSMITH_TRACING
import os
"""

PROSE_JOB = """
resources:
  jobs:
    doc_job:
      tasks:
        - task_key: run
          notebook_task:
            notebook_path: ../../../jobs/doc_notebook
"""

PROSE_IPYNB = json.dumps(
    {
        "cells": [
            {"cell_type": "markdown", "source": ["Never set LANGSMITH_TRACING=true"]},
            {
                "cell_type": "code",
                "source": ["# ! Never set LANGSMITH_TRACING\n", "x = 1\n"],
            },
        ]
    }
)


class TestNegativeControls(unittest.TestCase):
    maxDiff = None

    def test_the_env_check_catches_each_shape(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = _tree(
                Path(tmp),
                {
                    AGENT_APP_RESOURCE.as_posix(): AGENT_RESOURCE_WITH_TRACING,
                    "bundles/jobs/resources/eval_jobs.yml": EVAL_JOB_WITH_TRACING,
                    "bundles/ai_gateway/resources/serving.yml": SERVING_WITH_TRACING,
                    "bundles/_shared/targets.yml": TARGET_VARIABLE_WITH_TRACING,
                    "agent_app/app.yaml": APP_YAML_WITH_TRACING,
                    # deploy state isn't config: never read
                    "bundles/apps/.databricks/state.yml": "env: [{name: LANGSMITH_X}]",
                },
            )
            scan = scan_env(root)
        self.assertEqual(
            scan["violations"],
            sorted(
                [
                    "agent_app/app.yaml: env sets LANGCHAIN_API_KEY",
                    "agent_app/app.yaml: env.0.name names 'LANGCHAIN_API_KEY'",
                    "bundles/_shared/targets.yml: targets.dev.variables.tracing_flag_name"
                    " names 'LANGSMITH_TRACING_V2'",
                    "bundles/_shared/targets.yml: variables.tracing_flag.default"
                    " names 'LANGSMITH_TRACING'",
                    "bundles/ai_gateway/resources/serving.yml: resources."
                    "model_serving_endpoints.ep.config.served_entities.0.environment_vars"
                    ".LANGCHAIN_ENDPOINT names 'LANGCHAIN_ENDPOINT'",
                    "bundles/ai_gateway/resources/serving.yml: resources."
                    "model_serving_endpoints.ep.config.served_entities.0.environment_vars"
                    " sets LANGCHAIN_ENDPOINT",
                    "bundles/apps/resources/agent_app.yml: resources.apps."
                    "lakercm_agent_app.config.command.1 names 'LANGSMITH_TRACING=true'",
                    "bundles/apps/resources/agent_app.yml: resources.apps."
                    "lakercm_agent_app.config.env sets LANGCHAIN_TRACING_V2",
                    "bundles/apps/resources/agent_app.yml: resources.apps."
                    "lakercm_agent_app.config.env sets langsmith_api_key",
                    "bundles/apps/resources/agent_app.yml: resources.apps."
                    "lakercm_agent_app.config.env.3.name names 'LANGCHAIN_TRACING_V2'",
                    "bundles/apps/resources/agent_app.yml: resources.apps."
                    "lakercm_agent_app.config.env.2.name names 'langsmith_api_key'",
                    "bundles/jobs/resources/eval_jobs.yml: resources.jobs.eval_job."
                    "job_clusters.0.new_cluster.spark_env_vars sets LANGCHAIN_PROJECT",
                    "bundles/jobs/resources/eval_jobs.yml: resources.jobs.eval_job."
                    "job_clusters.0.new_cluster.spark_env_vars.LANGCHAIN_PROJECT"
                    " names 'LANGCHAIN_PROJECT'",
                ]
            ),
        )
        # LOG_LEVEL and LANGCHAIN_CALLBACKS_BACKGROUND are read, not flagged.
        names = [name for _, _, name in scan["env"]]
        self.assertIn("LANGCHAIN_CALLBACKS_BACKGROUND", names)
        self.assertIn("PYSPARK_PYTHON", names)
        with self.assertRaises(AssertionError):
            assert_none(self, scan["violations"])

    def test_prose_that_names_a_variable_passes_the_env_check(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = _tree(Path(tmp), {"bundles/_shared/variables.yml": PROSE_YAML})
            scan = scan_env(root)
        self.assertIn("bundles/_shared/variables.yml", scan["files"])
        self.assertEqual(scan["violations"], [])
        assert_none(self, scan["violations"])

    def test_the_read_check_fails_when_the_agent_env_is_missing(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = _tree(
                Path(tmp),
                {AGENT_APP_RESOURCE.as_posix(): "resources: {apps: {}}\n"},
            )
            scan = scan_env(root)
        self.assertEqual(agent_env_names(scan), [])
        with self.assertRaises(AssertionError):
            assert_read_agent_env(self, scan)

    def test_the_source_check_catches_each_use(self):
        bad = {
            "agent_app/a_import.py": "import langsmith\n",
            "agent_app/b_import_sub.py": "import langsmith.run_helpers as rh\n",
            "agent_app/c_from.py": "from langsmith import traceable\n",
            "agent_app/d_v2.py": """
                from langchain_core.tracers.context import tracing_v2_enabled
                with tracing_v2_enabled():
                    pass
            """,
            "agent_app/e_context.py": """
                import langchain_core.tracers.context as ctx
                with ctx.tracing_context(enabled=True):
                    pass
            """,
            "agent_app/f_configure.py": "ls.configure(enabled=True)\n",
            "agent_app/g_configure.py": "langsmith.configure(enabled=True)\n",
            "agent_app/h_env.py": """
                import os
                os.environ["LANGSMITH_TRACING"] = "true"
                os.environ.setdefault("LANGCHAIN_TRACING_V2", "true")
                os.system("LANGSMITH_TRACING=true python worker.py")
            """,
            "agent_app/i_tracer.py": """
                from langchain_core.tracers.langchain import LangChainTracer
                callbacks = [LangChainTracer()]
            """,
            "agent_app/j_dynamic.py": """
                import importlib
                importlib.import_module("langsmith")
            """,
            # A message's own strings are prose; a call inside it isn't, and
            # print to a file writes config.
            "agent_app/l_message.py": """
                import os
                log.info("tracing %s", os.environ.setdefault("LANGSMITH_TRACING", "1"))
                print("LANGCHAIN_TRACING_V2=true", file=env_file)
            """,
            # A %md cell first (as in every real notebook), then a %sh cell:
            # every line of a non-markdown magic cell is read.
            "agent_app/notebooks/m_setup.py": """
                # Databricks notebook source
                # MAGIC %md
                # MAGIC Setup
                # COMMAND ----------
                # MAGIC %sh
                # MAGIC export LANGSMITH_ENDPOINT=http://127.0.0.1:9
            """,
            "agent_app/sub/k_nb.ipynb": json.dumps(
                {
                    "cells": [
                        {"cell_type": "markdown", "source": ["import langsmith"]},
                        {
                            "cell_type": "code",
                            "source": [
                                "%pip install x\n",
                                "import langsmith\n",
                                "%env LANGCHAIN_TRACING_V2=true\n",
                            ],
                        },
                    ]
                }
            ),
            "jobs/eval_notebook.py": """
                # Databricks notebook source
                # MAGIC %pip install mlflow
                # MAGIC %env LANGSMITH_TRACING=true
                import os
                os.environ["LANGCHAIN_API_KEY"] = dbutils.secrets.get("s", "k")
            """,
            "bundles/jobs/resources/eval_jobs.yml": EVAL_JOB_WITH_TRACING,
        }
        clean = {
            # Tests may import it (e.g. to probe); they don't run in the app.
            "agent_app/tests/test_probe.py": "import langsmith\n",
            "agent_app/z_clean.py": '''
                """Never set LANGSMITH_TRACING on the app (see the fence test)."""
                from langchain_core.messages import AIMessage
                client.configure(enabled=True)
                log.info("LANGCHAIN_TRACING_V2 is off")
                os.environ["LANGCHAIN_CALLBACKS_BACKGROUND"] = "false"
                # !important: a comment, not a magic, and it names nothing
                # MAGIC %pip install mlflow
            ''',
        }
        with tempfile.TemporaryDirectory() as tmp:
            root = _tree(Path(tmp), {**bad, **clean})
            scan = scan_sources(root)
        self.assertEqual(
            scan["violations"],
            [
                "agent_app/a_import.py:1: import langsmith",
                "agent_app/b_import_sub.py:1: import langsmith.run_helpers",
                "agent_app/c_from.py:1: from langsmith import ...",
                "agent_app/d_v2.py:1: from langchain_core.tracers.context"
                " import tracing_v2_enabled",
                "agent_app/d_v2.py:2: calls tracing_v2_enabled(",
                "agent_app/e_context.py:2: calls tracing_context(",
                "agent_app/f_configure.py:1: calls ls.configure(",
                "agent_app/g_configure.py:1: calls langsmith.configure(",
                "agent_app/h_env.py:2: names env var LANGSMITH_TRACING",
                "agent_app/h_env.py:3: names env var LANGCHAIN_TRACING_V2",
                "agent_app/h_env.py:4: sets an env var in a string"
                " 'LANGSMITH_TRACING=true python worker.py'",
                "agent_app/i_tracer.py:1: from langchain_core.tracers.langchain"
                " import LangChainTracer",
                "agent_app/i_tracer.py:2: calls LangChainTracer(",
                "agent_app/j_dynamic.py:2: imports langsmith dynamically",
                "agent_app/l_message.py:3: sets an env var in a string"
                " 'LANGCHAIN_TRACING_V2=true'",
                "agent_app/l_message.py:2: names env var LANGSMITH_TRACING",
                "agent_app/notebooks/m_setup.py:6: a notebook magic names"
                " LANGSMITH_ENDPOINT",
                "agent_app/sub/k_nb.ipynb:2: import langsmith",
                "agent_app/sub/k_nb.ipynb:3: a notebook magic names"
                " LANGCHAIN_TRACING_V2",
                "jobs/eval_notebook.py:5: names env var LANGCHAIN_API_KEY",
                "jobs/eval_notebook.py:3: a notebook magic names LANGSMITH_TRACING",
            ],
        )
        self.assertIn("jobs/eval_notebook.py", scan["files"])
        self.assertNotIn("agent_app/tests/test_probe.py", scan["files"])
        with self.assertRaises(AssertionError):
            assert_none(self, scan["violations"])

    def test_prose_that_names_a_variable_passes_the_source_check(self):
        # The review's samples: a docstring "Never set
        # LANGSMITH_TRACING=true", a "# ! Never set LANGSMITH_TRACING" comment;
        # plus log, print and exception messages, and %md notebook cells.
        prose = {
            "agent_app/docs_only.py": PROSE_PY,
            "agent_app/nb_docs.ipynb": PROSE_IPYNB,
            "jobs/doc_notebook.py": PROSE_NOTEBOOK,
            "bundles/jobs/resources/doc_jobs.yml": PROSE_JOB,
        }
        with tempfile.TemporaryDirectory() as tmp:
            root = _tree(Path(tmp), prose)
            scan = scan_sources(root)
        for rel in prose:
            if not rel.startswith("bundles/"):
                self.assertIn(rel, scan["files"])
        self.assertEqual(scan["violations"], [])
        assert_none(self, scan["violations"])

    def test_a_job_pointing_at_a_missing_file_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = _tree(
                Path(tmp),
                {"bundles/jobs/resources/eval_jobs.yml": EVAL_JOB_WITH_TRACING},
            )
            scan = scan_sources(root)
        self.assertEqual(
            scan["violations"],
            ["jobs/eval_notebook: a bundle job runs it, but it doesn't exist"],
        )


if __name__ == "__main__":
    unittest.main()
