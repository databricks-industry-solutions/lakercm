#!/usr/bin/env python3
"""
Fail the CodeQL check on findings, without GitHub code scanning.

The repository is internal and GitHub Code Security is off for it, so CodeQL's
results can't be uploaded to the Security tab. The CodeQL job therefore runs the
analysis with `upload: never`, writes its SARIF files to a folder, and this
script reads them: it lists every result in the job log and the run's summary,
and exits non-zero when any result is an error or a warning. Notes (the
lowest level) are listed but don't fail the check.

A false positive is fixed in the code or, when the code is right, excluded in
.github/codeql/codeql-config.yml with a comment saying why.

With --report-only it lists the same results, as warnings, and exits 0. The
full scans on dev and main (CD, weekly) run that way while the findings that
were already there when the scan started (2026-11-25) get fixed; pull requests
always fail on findings. The repository variable CODEQL_GATE_ALL=true makes
every scan fail again.

    python scripts/codeql_findings.py <sarif-dir> [--report-only]
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

FAILING = ("error", "warning")


def results(sarif_dir: Path) -> list[dict]:
    """Every result in the folder's SARIF files, flattened."""
    out = []
    for f in sorted(sarif_dir.glob("*.sarif")):
        doc = json.loads(f.read_text(encoding="utf-8"))
        for run in doc.get("runs") or []:
            rules = {}
            for r in ((run.get("tool") or {}).get("driver") or {}).get("rules") or []:
                rules[r.get("id")] = r
            for res in run.get("results") or []:
                rule = rules.get(res.get("ruleId")) or {}
                level = (
                    res.get("level")
                    or (rule.get("defaultConfiguration") or {}).get("level")
                    or "warning"
                )
                loc = (res.get("locations") or [{}])[0].get("physicalLocation") or {}
                out.append(
                    {
                        "rule": res.get("ruleId") or "?",
                        "level": level,
                        "severity": (rule.get("properties") or {}).get(
                            "security-severity"
                        ),
                        "file": (loc.get("artifactLocation") or {}).get("uri", "?"),
                        "line": (loc.get("region") or {}).get("startLine"),
                        "message": (
                            (res.get("message") or {}).get("text") or ""
                        ).splitlines()[0][:200],
                    }
                )
    return out


def main(argv: list[str]) -> int:
    report_only = "--report-only" in argv
    argv = [a for a in argv if a != "--report-only"]
    if len(argv) != 2:
        print(__doc__)
        return 2
    sarif_dir = Path(argv[1])
    if not sarif_dir.is_dir() or not list(sarif_dir.glob("*.sarif")):
        print(f"::error::no SARIF files in {sarif_dir}: the analysis didn't run")
        return 1
    found = results(sarif_dir)
    failing = [r for r in found if r["level"] in FAILING]
    lines = [
        f"CodeQL: {len(found)} result(s), {len(failing)} failing (error or warning)",
        "",
    ]
    for r in found:
        sev = f" severity {r['severity']}" if r["severity"] else ""
        lines.append(
            f"- {r['level']}{sev} {r['rule']} at {r['file']}:{r['line']}: {r['message']}"
        )
    print("\n".join(lines))
    summary = os.environ.get("GITHUB_STEP_SUMMARY")
    if summary:
        with open(summary, "a", encoding="utf-8") as fh:
            fh.write("\n".join(["### " + lines[0]] + lines[2:]) + "\n")
    level = "warning" if report_only else "error"
    for r in failing:
        print(
            f"::{level} file={r['file']},line={r['line'] or 1}::{r['rule']}: {r['message']}"
        )
    return 1 if failing and not report_only else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
