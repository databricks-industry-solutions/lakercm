#!/usr/bin/env python3
"""Pre-deploy gate for the apps bundle — read-only, fails fast, no server boot.

Catches the two classes of app-pod boot failure that `bundle validate` cannot
see (it only checks bundle YAML):

  1. Python syntax errors anywhere in reviewer_app/ or agent_app/ — the pod
     would crash-loop on import.
  2. Missing/empty reviewer frontend build (frontend/dist/index.html) — the
     pod boots but serves nothing.
     A dist older than the newest frontend source is a WARNING only, because
     backend-only deploys legitimately skip the rebuild (SKIP_FRONTEND_BUILD).

Deliberately does NOT boot the apps locally: reviewer startup runs
`alembic upgrade head` against the live Lakebase, so a "preflight" boot from a
laptop would mutate prod. Adapted from the agent-openai-advanced template's
preflight pattern (see memory: reference-agent-openai-advanced-practices).

Usage:
    python3 scripts/preflight_apps.py            # checks both apps
Wired as the first `pre` step of the apps bundle in scripts/deploy_all.py
(skip with --skip-preflight).
"""

from __future__ import annotations

import compileall
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent

APP_DIRS = ("reviewer_app", "agent_app")
# Non-app python (frontend tooling, node_modules) is outside these dirs; venvs
# and caches inside them are excluded by pattern.
COMPILE_EXCLUDE = r"(node_modules|frontend/dist|\.venv|__pycache__)"

DIST_INDEX = REPO_ROOT / "reviewer_app" / "frontend" / "dist" / "index.html"
FRONTEND_SRC = REPO_ROOT / "reviewer_app" / "frontend" / "src"


def check_compile() -> bool:
    ok = True
    for app in APP_DIRS:
        target = REPO_ROOT / app
        print(f"preflight: compiling {app}/ ...", flush=True)
        if not compileall.compile_dir(
            str(target), quiet=1, rx=__import__("re").compile(COMPILE_EXCLUDE)
        ):
            print(f"preflight: FAIL — syntax error in {app}/ (see above)")
            ok = False
    return ok


def check_dist() -> bool:
    if not DIST_INDEX.is_file() or DIST_INDEX.stat().st_size == 0:
        print(
            "preflight: FAIL — reviewer_app/frontend/dist/index.html missing or "
            "empty. The reviewer pod would boot with no UI. Run "
            "`npm run build` in reviewer_app/frontend (or deploy via "
            "scripts/deploy.sh, which builds it)."
        )
        return False
    # Freshness is advisory: backend-only deploys may intentionally skip the build.
    dist_mtime = DIST_INDEX.stat().st_mtime
    newest_src = max(
        (p.stat().st_mtime for p in FRONTEND_SRC.rglob("*") if p.is_file()),
        default=0.0,
    )
    if newest_src > dist_mtime:
        print(
            "preflight: WARN — frontend/src is newer than dist/ "
            "(stale build; fine only if this deploy is backend-only)."
        )
    return True


def main() -> int:
    ok = check_compile()
    ok = check_dist() and ok
    if not ok:
        print("preflight: FAILED — fix the above before deploying the apps bundle.")
        return 1
    print("preflight: OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
