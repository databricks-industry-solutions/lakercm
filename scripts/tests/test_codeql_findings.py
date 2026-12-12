"""scripts/codeql_findings.py: the CodeQL check fails on errors and warnings, not notes,
and fails closed when the analysis left no SARIF.

    python3 -m unittest scripts.tests.test_codeql_findings
"""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import codeql_findings  # noqa: E402


def sarif(results, rules=()):
    return {
        "runs": [{"tool": {"driver": {"rules": list(rules)}}, "results": list(results)}]
    }


def result(rule, level=None, uri="app.py", line=3):
    r = {
        "ruleId": rule,
        "message": {"text": "found it"},
        "locations": [
            {
                "physicalLocation": {
                    "artifactLocation": {"uri": uri},
                    "region": {"startLine": line},
                }
            }
        ],
    }
    if level:
        r["level"] = level
    return r


class TestCodeqlFindings(unittest.TestCase):
    def run_on(self, doc):
        with tempfile.TemporaryDirectory() as d:
            if doc is not None:
                Path(d, "python.sarif").write_text(json.dumps(doc), encoding="utf-8")
            return codeql_findings.main(["codeql_findings.py", d])

    def test_no_results_pass(self):
        self.assertEqual(self.run_on(sarif([])), 0)

    def test_an_error_or_a_warning_fails(self):
        self.assertEqual(self.run_on(sarif([result("py/sql-injection", "error")])), 1)
        self.assertEqual(self.run_on(sarif([result("py/weak-crypto", "warning")])), 1)

    def test_a_note_alone_passes(self):
        self.assertEqual(self.run_on(sarif([result("py/unused-import", "note")])), 0)

    def test_the_level_falls_back_to_the_rule_default(self):
        rules = [
            {
                "id": "js/xss",
                "defaultConfiguration": {"level": "error"},
                "properties": {"security-severity": "6.1"},
            }
        ]
        self.assertEqual(self.run_on(sarif([result("js/xss")], rules)), 1)
        rules = [{"id": "js/note", "defaultConfiguration": {"level": "note"}}]
        self.assertEqual(self.run_on(sarif([result("js/note")], rules)), 0)

    def test_no_sarif_fails_closed(self):
        self.assertEqual(self.run_on(None), 1)

    def test_report_only_lists_but_passes(self):
        doc = sarif([result("py/stack-trace-exposure", "error")])
        with tempfile.TemporaryDirectory() as d:
            Path(d, "python.sarif").write_text(json.dumps(doc), encoding="utf-8")
            self.assertEqual(codeql_findings.main(["x", d, "--report-only"]), 0)
            self.assertEqual(codeql_findings.main(["x", d]), 1)
        with tempfile.TemporaryDirectory() as d:  # still fails closed with no SARIF
            self.assertEqual(codeql_findings.main(["x", d, "--report-only"]), 1)


if __name__ == "__main__":
    unittest.main()
