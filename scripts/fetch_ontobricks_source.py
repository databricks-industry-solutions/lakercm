#!/usr/bin/env python3
"""Fetch the pinned OntoBricks source into the gitignored build/ontobricks/.

OntoBricks is a Databricks Labs project under the Databricks License, so its
source is never committed here. This script materializes the exact pinned
commit (bundles/ontobricks/ontobricks.lock.json) into build/ontobricks/ and
drops our combined_app.py entrypoint in, so the ontobricks bundle's app has a
source_code_path to sync. It is the `ontobricks_source` pre-step and also runs
in CI before `bundle validate` (like scripts/render_genie_space.py).

Idempotent: if build/ontobricks is already at the pinned SHA, it only refreshes
the entrypoint. Usage:

    python3 scripts/fetch_ontobricks_source.py            # fetch + verify + copy
    python3 scripts/fetch_ontobricks_source.py --check    # verify only, exit 1 on drift
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
LOCK = REPO_ROOT / "bundles" / "ontobricks" / "ontobricks.lock.json"
ENTRYPOINT = REPO_ROOT / "bundles" / "ontobricks" / "app" / "combined_app.py"
DEST = REPO_ROOT / "build" / "ontobricks"


def _git(*args: str, cwd: Path | None = None, check: bool = True) -> str:
    out = subprocess.run(
        ["git", *args],
        cwd=str(cwd) if cwd else None,
        check=check,
        capture_output=True,
        text=True,
    )
    return out.stdout.strip()


def _load_lock() -> dict:
    lock = json.loads(LOCK.read_text())
    for key in ("repo", "ref", "sha"):
        if not lock.get(key):
            sys.exit(f"error: {LOCK} is missing {key!r}")
    return lock


def _head_sha() -> str | None:
    if not (DEST / ".git").is_dir():
        return None
    try:
        return _git("rev-parse", "HEAD", cwd=DEST)
    except subprocess.CalledProcessError:
        return None


def _copy_entrypoint() -> None:
    if not ENTRYPOINT.is_file():
        sys.exit(f"error: {ENTRYPOINT} not found")
    shutil.copy2(ENTRYPOINT, DEST / "combined_app.py")


def fetch(check_only: bool = False) -> str:
    lock = _load_lock()
    sha = lock["sha"]
    current = _head_sha()
    if current == sha:
        if not check_only:
            _copy_entrypoint()
        print(f"ontobricks source at pinned {sha[:12]} (ok)")
        return sha
    if check_only:
        sys.exit(
            f"error: build/ontobricks at {current or '<absent>'} != pinned {sha[:12]}"
        )

    DEST.mkdir(parents=True, exist_ok=True)
    if not (DEST / ".git").is_dir():
        _git("init", "-q", str(DEST))
        _git("remote", "add", "origin", lock["repo"], cwd=DEST)
    else:
        _git("remote", "set-url", "origin", lock["repo"], cwd=DEST)

    # Fetch the exact commit; fall back to fetching the ref then checking out.
    try:
        _git("fetch", "--depth", "1", "origin", sha, cwd=DEST)
        _git("checkout", "-q", "--detach", "FETCH_HEAD", cwd=DEST)
    except subprocess.CalledProcessError:
        _git("fetch", "--depth", "50", "origin", lock["ref"], cwd=DEST)
        _git("checkout", "-q", "--detach", sha, cwd=DEST)

    got = _head_sha()
    if got != sha:
        sys.exit(f"error: checked out {got} but lock pins {sha}")
    _copy_entrypoint()
    print(f"fetched ontobricks {lock['ref']} @ {sha[:12]} -> {DEST}")
    return sha


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true", help="verify only; exit 1 on drift")
    fetch(check_only=ap.parse_args().check)


if __name__ == "__main__":
    main()
