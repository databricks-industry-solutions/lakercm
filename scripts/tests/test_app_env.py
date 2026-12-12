"""No app env var may resolve to an empty value by default.

The Apps deployment API rejects an env entry with neither a value nor a
value_from, and the CLI drops an empty value: the dev agent app's first deploy
failed with "Must specify environment variable source using either `value` or
`valueFrom`" on four variables whose defaults were "".

Run from the repo root:
    python3 -m unittest scripts.tests.test_app_env
"""

from __future__ import annotations

import re
import unittest
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[2]
APP_RESOURCES = sorted((REPO / "bundles" / "apps" / "resources").glob("*.yml"))
VAR_REF = re.compile(r"\$\{var\.([A-Za-z0-9_]+)\}")


def _defaults() -> dict:
    variables = yaml.safe_load(
        (REPO / "bundles" / "_shared" / "variables.yml").read_text()
    )["variables"]
    return {name: spec.get("default") for name, spec in variables.items()}


def _resolve(value: str, defaults: dict, depth: int = 0) -> str | None:
    """The default a `${var.*}` value resolves to; None if a var is required."""

    def sub(match):
        default = defaults.get(match.group(1))
        if default is None:
            raise LookupError(match.group(1))
        return str(default)

    try:
        resolved = VAR_REF.sub(sub, value)
    except LookupError:
        return None  # a required variable: the deploy fails loudly if unset
    if VAR_REF.search(resolved) and depth < 5:
        return _resolve(resolved, defaults, depth + 1)
    return resolved


class TestNoEmptyAppEnv(unittest.TestCase):
    def test_every_env_var_has_a_non_empty_default(self):
        defaults = _defaults()
        empty = []
        for path in APP_RESOURCES:
            doc = yaml.safe_load(path.read_text()) or {}
            apps = (doc.get("resources") or {}).get("apps") or {}
            for key, app in apps.items():
                for entry in (app.get("config") or {}).get("env") or []:
                    if "value_from" in entry:
                        continue
                    value = entry.get("value")
                    resolved = (
                        _resolve(str(value), defaults) if value is not None else ""
                    )
                    if resolved is not None and resolved.strip() == "":
                        empty.append(f"{path.name}: {key}.{entry['name']}")
        self.assertEqual(empty, [])

    def test_the_resolver_catches_an_empty_default(self):
        self.assertEqual(_resolve("${var.x}", {"x": ""}), "")
        self.assertEqual(_resolve("${var.x}", {"x": "${var.y}", "y": "v"}), "v")
        self.assertIsNone(_resolve("${var.x}", {"x": None}))


if __name__ == "__main__":
    unittest.main()
