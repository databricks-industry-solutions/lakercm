"""The apps and jobs must read the Lakebase copy of gold from THEIR schema.

A synced table takes its Postgres schema from its Unity Catalog schema, so the
dev deploy's copy is `lakercm_dev.gold_extraction_labels_sync` and prod's is
`lakercm.…`. Hardcoding one means dev sees no documents at all, which is
exactly what happened: dev processed 12 documents that never reached the app.

Two guards, because each catches a different mistake:

1. no hardcoded schema in app or job SQL;
2. no plain (non-f) string carrying a `{…}` placeholder — a replaced table name
   in a string that was never an f-string ships the braces to Postgres, and the
   query fails at runtime inside a try/except that reports "not available".

Run from the repo root:
    python3 -m unittest scripts.tests.test_schema_parameterization
"""

from __future__ import annotations

import ast
import re
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
SYNC_TABLE = "gold_extraction_labels_sync"
# Where the reader lives: the two apps' data layers and the agent's tools.
# (jobs/embed_documents.py was the fourth until the chunk index replaced it.)
# Tests may name a schema (they create the fixture), and a migration comment
# may mention prod's.
SOURCES = (
    "reviewer_app/services/lakehouse_db.py",
    "reviewer_app/routes",
    "agent_app/services/lakehouse_db.py",
    "agent_app/agent/tools.py",
)
# The interpolations that carry the schema at runtime. Bare GOLD_SYNC is a
# .format() key, whose braces are deliberate.
PLACEHOLDERS = ("self.GOLD_SYNC", "_gold_sync()", "settings.schema_name", "GOLD_SYNC")
# Only these make sense inside an f-string, so finding one in a plain string is
# the missing-f bug — unlike a .format() key, which is filled later.
F_STRING_ONLY = ("self.GOLD_SYNC", "_gold_sync()", "settings.schema_name")


def _python_files() -> list[Path]:
    out: list[Path] = []
    for rel in SOURCES:
        path = REPO / rel
        out.extend(sorted(path.rglob("*.py")) if path.is_dir() else [path])
    return out


def _code_only(text: str) -> str:
    """The source with whole-line comments dropped, so prose can mention a table."""
    return "\n".join(line.split("#", 1)[0] for line in text.splitlines())


class TestSchemaIsNeverHardcoded(unittest.TestCase):
    def test_no_source_names_a_schema_before_the_synced_table(self):
        # A literal schema ('lakercm.gold_…'), as opposed to an interpolated
        # one ('{settings.schema_name}.gold_…', whose prefix ends in a brace).
        hardcoded = re.compile(r"(?<![}\)])\b[A-Za-z_]\w*\." + SYNC_TABLE)
        offenders = []
        for path in _python_files():
            for n, line in enumerate(path.read_text().splitlines(), start=1):
                if hardcoded.search(line.split("#", 1)[0]):
                    offenders.append(f"{path.relative_to(REPO)}:{n}: {line.strip()}")
        self.assertEqual(
            offenders,
            [],
            "read the copy from the deploy's own schema (settings.lakercm_schema "
            "/ settings.schema_name), not a hardcoded one",
        )

    def test_the_synced_table_is_always_reached_through_a_placeholder(self):
        # Every mention should be an interpolation, so a schema change reaches
        # every query at once.
        for path in _python_files():
            text = _code_only(path.read_text())
            if SYNC_TABLE not in text:
                continue
            with self.subTest(file=str(path.relative_to(REPO))):
                self.assertTrue(
                    any(p in text for p in PLACEHOLDERS),
                    f"{path.name} names the synced table but interpolates no schema",
                )

    def test_no_plain_string_carries_an_unevaluated_placeholder(self):
        # The bug this catches: adding {self.GOLD_SYNC} to a triple-quoted string
        # that is not an f-string. Postgres then sees the braces, the query
        # raises, and the caller reports the data as unavailable.
        offenders = []
        for path in _python_files():
            for node in ast.walk(ast.parse(path.read_text())):
                if not (isinstance(node, ast.Constant) and isinstance(node.value, str)):
                    continue
                if any(p in node.value for p in F_STRING_ONLY):
                    offenders.append(f"{path.relative_to(REPO)}:{node.lineno}")
        self.assertEqual(
            offenders, [], "these strings need an f prefix, or lose the braces"
        )


if __name__ == "__main__":
    unittest.main()
