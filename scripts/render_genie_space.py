#!/usr/bin/env python3
"""Render the Genie space serialized_space JSON for the genie bundle, and for
every other space in scripts/genie_space_registry.py.

The genie bundle (bundles/genie) deploys the space as a native DAB
`genie_spaces` resource (Databricks CLI >= 1.3.0, direct deployment engine).
The resource's `file_path` is read VERBATIM — no variable interpolation inside
the file — so this script materializes scripts/genie_space_content.py for the
target catalog/schema before `bundle deploy`. Wired as the `genie_render`
pre-step (bundle_registry.py); the rendered artifact is gitignored.

Determinism matters: the direct engine stores the serialized_space string it
sent in deployment state and `bundle plan` compares it against the rendered
file, so a byte-stable render keeps re-plans clean. dicts in the content
module have stable insertion order and json.dumps(indent=2) is deterministic
for fixed content.

Every other registered space renders the same way from its own content
module, to its registry `out` under --out-root, after the main space. A
registry entry whose bundle isn't in bundle_registry exits 2. The main space's
--out and the demos render below are unchanged.

Usage:
    python3 scripts/render_genie_space.py --catalog X [--schema Y] [--out PATH]
"""

from __future__ import annotations

import argparse
import importlib
import json
import os
import re
import sys
from pathlib import Path

import denials_demo
from bundle_registry import BY_KEY
from genie_space_content import build_serialized_space
from genie_space_registry import GENIE_SPACES, MAIN_BUNDLE
from ontology_content import build_ontology_sidecar, validate_ontology

_HEX32 = re.compile(r"^[0-9a-f]{32}$")

_REPO_ROOT = Path(__file__).resolve().parents[1]
_DEFAULT_OUT = _REPO_ROOT / "bundles/genie/lakercm.geniespace.json"


def _write_if_changed(out: Path, rendered: str, what: str) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists() and out.read_text() == rendered:
        print(f"{what} unchanged: {out}")
    else:
        out.write_text(rendered)
        print(f"rendered {what} -> {out} ({len(rendered)} bytes)")


def render_registered_spaces(catalog: str, schema: str, out_root: Path) -> None:
    """Render every registered space but the main one, in registry order."""
    for entry in GENIE_SPACES:
        if entry.bundle == MAIN_BUNDLE:
            continue
        spec = BY_KEY.get(entry.bundle)
        if spec is None:
            print(
                f"error: genie_space_registry lists {entry.bundle!r}, which is "
                "not a bundle in bundle_registry.py",
                file=sys.stderr,
            )
            sys.exit(2)
        if not spec.in_tree():
            print(f"bundles/{entry.bundle} is not in this tree: no space to render")
            continue
        content = importlib.import_module(entry.content)
        space = content.build_serialized_space(catalog, schema)
        _validate_space(space)
        _write_if_changed(
            out_root / entry.out,
            json.dumps(space, indent=2) + "\n",
            f"{entry.bundle} genie space JSON for {catalog}.{schema}",
        )


def _validate_space(space: dict) -> None:
    """Local pre-flight for the serialized-space v2 invariants."""
    errors: list[str] = []
    if space.get("version") != 2:
        errors.append("version must be 2")

    tables = (space.get("data_sources") or {}).get("tables")
    if not isinstance(tables, list) or not tables:
        errors.append("data_sources.tables must be a non-empty list")
    else:
        idents = [t.get("identifier", "") for t in tables]
        if idents != sorted(idents):
            errors.append("data_sources.tables must be sorted by identifier")
        if len(set(idents)) != len(idents):
            errors.append("data_sources.tables has duplicate identifiers")
        for t in tables:
            cols = [c.get("column_name", "") for c in t.get("column_configs", [])]
            if cols != sorted(cols):
                errors.append(f"{t.get('identifier')}: column_configs not sorted")

    instructions = space.get("instructions") or {}
    if len(instructions.get("text_instructions") or []) > 1:
        errors.append("at most one text_instructions entry is allowed")

    ids: list[str] = []

    def _collect(obj) -> None:
        if isinstance(obj, dict):
            entry_id = obj.get("id")
            if isinstance(entry_id, str):
                ids.append(entry_id)
            for v in obj.values():
                _collect(v)
        elif isinstance(obj, list):
            for v in obj:
                _collect(v)

    _collect(space)
    malformed = [i for i in ids if not _HEX32.fullmatch(i)]
    if malformed:
        errors.append(f"non 32-hex entry ids: {malformed[:3]}")
    if len(set(ids)) != len(ids):
        errors.append("duplicate entry ids")

    if errors:
        sys.exit(
            "error: serialized_space validation failed:\n  - " + "\n  - ".join(errors)
        )


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--catalog", default=os.getenv("BUNDLE_VAR_catalog"))
    ap.add_argument(
        "--schema", default=os.getenv("BUNDLE_VAR_lakercm_schema", "lakercm")
    )
    ap.add_argument("--out", type=Path, default=_DEFAULT_OUT)
    ap.add_argument("--demos-out", type=Path, default=denials_demo.SPACE_JSON)
    ap.add_argument(
        "--out-root",
        type=Path,
        default=_REPO_ROOT,
        help="where the other registered spaces' repo-relative `out` paths "
        "start (default: the repo root)",
    )
    args = ap.parse_args()

    if not args.catalog:
        sys.exit("error: --catalog is required (or set BUNDLE_VAR_catalog)")

    space = build_serialized_space(args.catalog, args.schema)
    _validate_space(space)

    # Ontology (Domains & Pages) referential integrity, against the space's
    # real table names. The ontology is grounding text inside the space's single
    # instruction block; the structured catalog is written to a SIDECAR next to
    # the geniespace JSON (never merged into it, so it can't affect the deploy).
    table_short_names = {
        t.get("identifier", "").split(".")[-1]
        for t in (space.get("data_sources") or {}).get("tables", [])
    }
    ontology_errors = validate_ontology(table_short_names)
    if ontology_errors:
        sys.exit(
            "error: ontology validation failed:\n  - " + "\n  - ".join(ontology_errors)
        )

    rendered = json.dumps(space, indent=2) + "\n"
    args.out.parent.mkdir(parents=True, exist_ok=True)
    if args.out.exists() and args.out.read_text() == rendered:
        print(f"genie space JSON unchanged: {args.out}")
    else:
        args.out.write_text(rendered)
        print(
            f"rendered genie space JSON for {args.catalog}.{args.schema} "
            f"-> {args.out} ({len(rendered)} bytes)"
        )

    # Sidecar: machine-readable ontology catalog (Domains & Pages).
    ontology = build_ontology_sidecar(args.catalog, args.schema)
    ontology_out = args.out.parent / "lakercm.ontology.json"
    ontology_rendered = json.dumps(ontology, indent=2) + "\n"
    if ontology_out.exists() and ontology_out.read_text() == ontology_rendered:
        print(f"ontology sidecar unchanged: {ontology_out}")
    else:
        ontology_out.write_text(ontology_rendered)
        n_domains = len(ontology["domains"])
        n_pages = sum(len(d["pages"]) for d in ontology["domains"])
        print(
            f"rendered ontology sidecar ({n_domains} domains, {n_pages} pages) "
            f"-> {ontology_out}"
        )

    render_registered_spaces(args.catalog, args.schema, args.out_root)

    # The demos bundle's Denial Trends space is rendered here too, so the
    # callers that render this one before a validate (deploy_all's genie_render
    # and CI's "Render genie space" step) have both files. The bundle is
    # optional: a tree without it (the release copy) has no space to render.
    if BY_KEY["demos"].in_tree():
        denials_demo.render_space(args.catalog, out=args.demos_out)
    else:
        print("bundles/demos is not in this tree: no denial-trends space to render")
    return 0


if __name__ == "__main__":
    sys.exit(main())
