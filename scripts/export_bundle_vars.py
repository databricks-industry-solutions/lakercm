#!/usr/bin/env python3
"""Export a GitHub Environment's variables as the BUNDLE_VAR_* a deploy reads.

CD and CI configure a deploy with GitHub Environment variables instead of an env
file (.env.example documents both). A variable whose lower-cased name is a
bundle variable in bundles/_shared/variables.yml becomes BUNDLE_VAR_<name>:
CATALOG -> BUNDLE_VAR_catalog. DATABRICKS_HOST also supplies workspace_host. A
variable that names no bundle variable is ignored, so an Environment can hold
other settings, and overriding any bundle variable for one Environment takes
only a new variable there.

A workflow step hands every variable over as JSON and appends the output to
$GITHUB_ENV:

    env:
      GITHUB_VARS: ${{ toJSON(vars) }}
    run: python3 scripts/export_bundle_vars.py >> "$GITHUB_ENV"

It exits non-zero, naming the GitHub variables to add, when a required bundle
variable (no default, no lookup) would be left unset.
"""

from __future__ import annotations

import json
import os
import secrets
import sys
from pathlib import Path

VARIABLES_YML = (
    Path(__file__).resolve().parent.parent / "bundles" / "_shared" / "variables.yml"
)
# workspace_host has no GitHub variable of its own: DATABRICKS_HOST, which the
# workflows authenticate against, is the same URL.
ALIASES = {"DATABRICKS_HOST": "workspace_host"}


def load_bundle_variables(path: Path = VARIABLES_YML) -> dict[str, dict]:
    import yaml

    doc = yaml.safe_load(path.read_text())
    return {name: spec or {} for name, spec in doc["variables"].items()}


def required_names(variables: dict[str, dict]) -> set[str]:
    return {n for n, s in variables.items() if "default" not in s and "lookup" not in s}


def github_name(bundle_name: str) -> str:
    for alias, target in ALIASES.items():
        if target == bundle_name:
            return alias
    return bundle_name.upper()


def resolve(github_vars: dict[str, str], names: set[str]) -> dict[str, str]:
    """Map GitHub variable names to bundle variable values.

    An explicit variable (WORKSPACE_HOST) wins over its alias (DATABRICKS_HOST).
    Empty values are skipped: they would override a bundle default with "".
    """
    out: dict[str, str] = {}
    for key, value in github_vars.items():
        alias = ALIASES.get(key.upper())
        if alias in names and value != "" and alias not in out:
            out[alias] = value
    for key, value in github_vars.items():
        name = key.lower()
        if key.upper() not in ALIASES and name in names and value != "":
            out[name] = value
    return out


def env_file_lines(values: dict[str, str]) -> list[str]:
    """$GITHUB_ENV lines; a multi-line value uses the heredoc form."""
    lines: list[str] = []
    for name in sorted(values):
        value = values[name]
        if "\n" in value:
            delimiter = f"EOF_{secrets.token_hex(8)}"
            lines += [f"BUNDLE_VAR_{name}<<{delimiter}", value, delimiter]
        else:
            lines.append(f"BUNDLE_VAR_{name}={value}")
    return lines


def main() -> int:
    raw = os.environ.get("GITHUB_VARS", "")
    if not raw:
        print(
            "GITHUB_VARS is empty; pass ${{ toJSON(vars) }} to this step.",
            file=sys.stderr,
        )
        return 1
    variables = load_bundle_variables()
    values = resolve(json.loads(raw), set(variables))
    missing = sorted(required_names(variables) - set(values))
    if missing:
        wanted = ", ".join(github_name(n) for n in missing)
        print(f"::error::The GitHub Environment is missing: {wanted}", file=sys.stderr)
        return 1
    print("\n".join(env_file_lines(values)))
    print(
        f"exported {len(values)} bundle variables: {', '.join(sorted(values))}",
        file=sys.stderr,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
