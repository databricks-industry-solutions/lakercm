"""Invariant tests for the SDP pipeline SQL (pipelines/) and its bundle wiring.

Every check here targets a mistake that fails a pipeline at ANALYSIS time — the
documents pipeline then never starts, gold tables never materialize, and the
deploy's semantic/governance post-steps abort behind it. None of them needs a
workspace to detect:

  1. **Streaming tables must not aggregate.** Streaming tables are append-only;
     GROUP BY / DISTINCT / collect_list over a stream fails analysis. This exact
     bug shipped once (silver_validate_codes) and was caught only in review.
  2. **Every SQL file is registered in exactly one pipeline**, and every
     registered path exists. An unregistered file is a silent no-op.
  3. **Every ${key} a file uses is defined in its pipeline's configuration.**
  4. **Every unqualified dataset a file reads is defined in the SAME pipeline.**
     A cross-pipeline read (e.g. analytics reading gold_claim_codes) fails.
  5. **Every ${ref_catalog}.${ref_schema}.X table is one the seed creates**, so
     renaming a reference table cannot silently break the pipeline.

Run from the repo root:
    python3 -m unittest scripts.tests.test_pipeline_sql
"""

from __future__ import annotations

import re
import sys
import unittest
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[2]
PIPELINES_DIR = REPO / "pipelines"
PIPELINE_RESOURCES = REPO / "bundles" / "pipelines" / "resources"
SEED_PATH = REPO / "scripts" / "seed_reference_data.py"

# Table-valued functions a FROM may name; not datasets.
_TVFS = {"read_files", "cloud_files", "read_kafka", "read_stream"}
# Streaming-incompatible operations (append-only violation).
_AGGREGATION_RE = re.compile(
    r"\bGROUP\s+BY\b|\bSELECT\s+DISTINCT\b|\bcollect_(?:list|set)\s*\(", re.I
)
_DATASET_DEF_RE = re.compile(
    r"CREATE\s+OR\s+REFRESH\s+(STREAMING\s+TABLE|MATERIALIZED\s+VIEW)\s+(\w+)", re.I
)
_CTE_RE = re.compile(r"^\s*(?:WITH\s+)?([A-Za-z_]\w*)\s+AS\s*\(\s*$", re.M)
_READ_RE = re.compile(
    r"\b(?:FROM|JOIN)\s+(?:STREAM\s*\(\s*|STREAM\s+)?([A-Za-z_$][\w.${}]*)", re.I
)
_CONFIG_REF_RE = re.compile(r"\$\{(\w+)\}")
_REF_TABLE_RE = re.compile(r"\$\{ref_catalog\}\.\$\{ref_schema\}\.(\w+)")


def _seed_module():
    """scripts/seed_reference_data.py, imported (it needs no SDK to import)."""
    scripts = str(REPO / "scripts")
    if scripts not in sys.path:
        sys.path.insert(0, scripts)
    import seed_reference_data

    return seed_reference_data


def _seeded_reference_tables() -> set[str]:
    """Every table the reference seed writes, read from its registry: the
    built-in tables and each registered content module's SEED_TABLES."""
    return {entry["name"] for entry in _seed_module().seed_tables()}


def _strip_comments(sql: str) -> str:
    """Drop `--` line comments so prose like 'reads from X' is not parsed."""
    return re.sub(r"--[^\n]*", "", sql)


def _strip_string_literals(sql: str) -> str:
    """Blank out single-quoted literals ('' escapes included).

    Needed for read resolution: a table COMMENT like 'output from the volume'
    would otherwise parse as `FROM the`. NOT applied for the ${config} check —
    config refs legitimately live inside quotes ('${documents_input_volume_path}').
    """
    return re.sub(r"'(?:[^']|'')*'", "''", sql)


def _load_pipelines() -> dict[str, dict]:
    """pipeline key -> {'files': [Path], 'config': set[str]}"""
    out: dict[str, dict] = {}
    for yml in sorted(PIPELINE_RESOURCES.glob("*.yml")):
        with open(yml, encoding="utf-8") as fh:
            doc = yaml.safe_load(fh)
        for key, spec in (doc.get("resources", {}).get("pipelines") or {}).items():
            files = []
            for lib in spec.get("libraries", []):
                entry = lib.get("file") or lib.get("notebook")
                if entry:
                    files.append((yml.parent / entry["path"]).resolve())
            out[key] = {
                "files": files,
                "config": set((spec.get("configuration") or {}).keys()),
            }
    return out


def _read(path: Path) -> str:
    with open(path, encoding="utf-8") as fh:
        return fh.read()


class TestPipelineRegistration(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.pipelines = _load_pipelines()
        cls.sql_files = sorted(p.resolve() for p in PIPELINES_DIR.rglob("*.sql"))

    def test_every_registered_path_exists(self):
        for key, p in self.pipelines.items():
            for f in p["files"]:
                self.assertTrue(f.exists(), f"{key} registers missing file {f}")

    def test_every_sql_file_registered_exactly_once(self):
        owners: dict[Path, list[str]] = {f: [] for f in self.sql_files}
        for key, p in self.pipelines.items():
            for f in p["files"]:
                owners.setdefault(f, []).append(key)
        problems = {
            str(f.relative_to(REPO)): ks for f, ks in owners.items() if len(ks) != 1
        }
        self.assertEqual(
            problems,
            {},
            "each pipeline SQL file must belong to exactly one pipeline "
            "(an unregistered file is silently never run)",
        )


class TestPipelineSql(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.pipelines = _load_pipelines()

    def _files(self):
        for key, p in self.pipelines.items():
            for f in p["files"]:
                yield key, p, f, _strip_comments(_read(f))

    def test_streaming_tables_do_not_aggregate(self):
        for _key, _p, f, sql in self._files():
            m = _DATASET_DEF_RE.search(sql)
            if m and m.group(1).upper().startswith("STREAMING"):
                agg = _AGGREGATION_RE.search(sql)
                self.assertIsNone(
                    agg,
                    f"{f.name} is a STREAMING TABLE but aggregates "
                    f"({agg.group(0) if agg else ''!r}); streaming tables are "
                    "append-only — make it a MATERIALIZED VIEW",
                )

    def test_every_config_reference_is_defined(self):
        for key, p, f, sql in self._files():
            for ref in set(_CONFIG_REF_RE.findall(sql)):
                self.assertIn(
                    ref,
                    p["config"],
                    f"{f.name} uses ${{{ref}}} but pipeline {key} does not define "
                    "it in `configuration`",
                )

    def test_every_ai_function_call_pins_a_version(self):
        # A bare ai_* call takes whatever version the workspace defaults to, so the
        # output SHAPE can change under the pipeline with no commit to blame. The
        # legacy bare ai_classify sat in silver for months precisely because
        # nothing asserted this, and the v2.1 response nests each label in an
        # object -- a pipeline silently following a default would start storing
        # that object where a label string used to go.
        #
        # prep_search is in this list for a sharper version of the same reason:
        # its 1.0 and 2.0 contracts share no top-level key (2.0 is
        # {document, error_status}, 1.0 is {error_message, response}), so a
        # default flip would not corrupt one field -- it would empty the whole
        # chunk table with no error raised anywhere.
        for _key, _p, f, sql in self._files():
            if re.search(
                r"\bai_(classify|extract|parse_document|query|prep_search)\s*\(",
                sql,
                re.I,
            ):
                self.assertIn(
                    "'version'",
                    sql,
                    f"{f.name} calls an ai_* function without pinning 'version' in "
                    "its options map",
                )

    def test_ai_extract_requests_precision_mode(self):
        # 'mode' lives inside an options map: no schema reflects it and no
        # execution test can see it, so dropping it is invisible everywhere else
        # while quietly changing extraction quality on every document.
        sql = _read(PIPELINES_DIR / "silver" / "silver_extract_identifiers.sql")
        self.assertRegex(sql, r"'mode'\s*,\s*'precision'")

    def test_streaming_ai_functions_bound_input_rate(self):
        # A STREAMING TABLE that invokes expensive ai_* functions (ai_extract,
        # ai_classify, ai_prep_search, ai_parse_document, ai_query) without
        # bounding its input rate will create unbounded micro-batches. Measured
        # live: a 2,091-doc backlog fit in ONE micro-batch (3h28m with ZERO
        # progress events). Streaming tables reading STREAM(...) must bound the
        # read with maxFilesPerTrigger or maxBytesPerTrigger via a WITH clause.
        #
        # The guard fires on:
        #   - Any file defining a STREAMING TABLE
        #   - That calls one of the expensive functions
        #   - But does NOT contain maxFilesPerTrigger or maxBytesPerTrigger
        for _key, _p, f, sql in self._files():
            m = _DATASET_DEF_RE.search(sql)
            if not m or not m.group(1).upper().startswith("STREAMING"):
                continue
            # Check if this streaming table calls an expensive ai_* function.
            if not re.search(
                r"\bai_(classify|extract|parse_document|query|prep_search)\s*\(",
                sql,
                re.I,
            ):
                continue
            # It does: assert it bounds the STREAM read with maxFilesPerTrigger
            # or maxBytesPerTrigger. The WITH clause is the only documented way
            # to apply read options to a STREAM. Check for the option names
            # (case-insensitive because SQL is case-insensitive).
            self.assertTrue(
                re.search(r"\bmaxFilesPerTrigger\b|\bmaxBytesPerTrigger\b", sql, re.I),
                f"{f.name} defines a STREAMING TABLE calling expensive ai_* "
                f"functions but does not bound its input rate with "
                f"maxFilesPerTrigger or maxBytesPerTrigger — unbounded micro-"
                f"batches will cause multi-hour commits with no progress events",
            )

    def test_unqualified_reads_resolve_within_the_same_pipeline(self):
        for key, p in self.pipelines.items():
            sqls = {
                f: _strip_string_literals(_strip_comments(_read(f))) for f in p["files"]
            }
            defined = {
                m.group(2)
                for sql in sqls.values()
                for m in _DATASET_DEF_RE.finditer(sql)
            }
            for f, sql in sqls.items():
                ctes = set(_CTE_RE.findall(sql))
                for name in _READ_RE.findall(sql):
                    if name.startswith("$") or "." in name:
                        continue  # config-qualified / fully-qualified external
                    if name.lower() in _TVFS or name in ctes:
                        continue
                    self.assertIn(
                        name,
                        defined,
                        f"{f.name} reads {name!r}, which pipeline {key} does not "
                        "define — cross-pipeline unqualified reads fail analysis",
                    )

    def test_reference_tables_are_seeded(self):
        seeded = _seeded_reference_tables()
        self.assertTrue(seeded, "no seeded reference tables found")
        # Every table a DDL in the seed file names is in its registry, so a
        # DDL left out of seed_tables() fails here, not on a deploy.
        in_file = set(
            re.findall(
                r"TABLE(?:\s+IF\s+NOT\s+EXISTS)?\s+\{catalog\}\.\{schema\}\.(\w+)",
                _read(SEED_PATH),
            )
        )
        self.assertTrue(in_file, "no DDL found in the seed file: parser drifted")
        self.assertLessEqual(in_file, seeded, "a seed DDL outside the registry")
        for _key, _p, f, sql in self._files():
            for table in set(_REF_TABLE_RE.findall(sql)):
                self.assertIn(
                    table,
                    seeded,
                    f"{f.name} reads reference table {table!r}, which "
                    "seed_reference_data.py does not create",
                )

    def test_a_content_module_s_table_counts_as_seeded(self):
        # W51-1: a content module (seed_reference_data.SEED_CONTENT_MODULES)
        # holds its own DDL, so the seed file's text no longer lists every
        # seeded table. The registry does.
        import types
        from unittest import mock

        seed = _seed_module()
        module = types.ModuleType("fake_content")
        module.SEED_TABLES = [{"name": "ref_test_module_table"}]
        with mock.patch.object(seed, "SEED_CONTENT_MODULES", (module,)):
            seeded = _seeded_reference_tables()
        self.assertIn("ref_test_module_table", seeded)
        self.assertNotIn("ref_test_module_table", _read(SEED_PATH))
        self.assertNotIn("ref_test_module_table", _seeded_reference_tables())

    def test_the_ehr_reference_tables_count_as_seeded(self):
        # Their DDLs live in scripts/ehr_reference_content.py, not in
        # the seed file, so only the registry finds them.
        seeded = _seeded_reference_tables()
        in_seed_file = set(
            re.findall(
                r"TABLE(?:\s+IF\s+NOT\s+EXISTS)?\s+\{catalog\}\.\{schema\}\.(\w+)",
                _read(SEED_PATH),
            )
        )
        for table in ("ref_charge_master", "ref_loinc", "ref_rxnorm"):
            with self.subTest(table=table):
                self.assertIn(table, seeded)
                self.assertNotIn(table, in_seed_file)


if __name__ == "__main__":
    unittest.main()
