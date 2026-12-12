"""Run LakeRCM Alembic migrations against Lakebase Postgres (offline runner).

NOTE: normal deploys do NOT need this — the reviewer app applies migrations on
boot (reviewer_app/main.py:_run_alembic_upgrade -> `alembic upgrade head`), so a
deploy (apps roll -> boot) migrates automatically. This standalone wrapper is for
running migrations OUT of band (before the app boots, or to a specific rev) from
a laptop: source ~/.lakercm/<target>.env first for the env below.

reviewer_app/migrations/env.py handles credential generation via
WorkspaceClient.postgres.generate_database_credential(); this wrapper just sets
the required env vars and shells out to `alembic upgrade <rev>` from the
reviewer_app/migrations/ directory (where alembic.ini lives, with
`script_location = .` — running it from reviewer_app/ fails with
"No 'script_location' key found in configuration").

Required env:
    PGHOST                 — Lakebase endpoint hostname (BUNDLE_VAR_lakebase_pg_host)
    REVIEWER_SP_CLIENT_ID  — UUID of the reviewer SP (also the Postgres role)
    AGENT_SP_CLIENT_ID     — UUID of the agent SP (read by 2 migration files)
    DATABRICKS_HOST        — workspace URL
    DATABRICKS_TOKEN       — PAT for the deployer SP

Optional:
    PGDATABASE   (default databricks_postgres)
    PGPORT       (default 5432)
    PGSSLMODE    (default require)
    ENDPOINT_NAME (default projects/lakercm/branches/prod/endpoints/primary)
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

# scripts/run_migrations.py -> scripts/ -> repo root
REPO_ROOT = Path(__file__).resolve().parent.parent
REVIEWER_APP = REPO_ROOT / "reviewer_app"
# alembic.ini lives here with `script_location = .`, so alembic must be
# invoked from this directory (the app's boot path instead passes absolute
# paths to AlembicConfig, so it is unaffected -- see reviewer_app/main.py).
MIGRATIONS_DIR = REVIEWER_APP / "migrations"


def _require(*names: str) -> None:
    missing = [n for n in names if not os.environ.get(n)]
    if missing:
        sys.exit(f"ERROR: required env vars not set: {missing}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--revision", default="head", help="alembic revision (default: head)"
    )
    args = ap.parse_args()

    _require(
        "PGHOST",
        "REVIEWER_SP_CLIENT_ID",
        "AGENT_SP_CLIENT_ID",
        "DATABRICKS_HOST",
        "DATABRICKS_TOKEN",
    )

    env = dict(os.environ)

    # PGUSER = the reviewer SP's client_id (Postgres role name).
    env.setdefault("PGUSER", env["REVIEWER_SP_CLIENT_ID"])
    env.setdefault("PGDATABASE", "databricks_postgres")
    env.setdefault("PGPORT", "5432")
    env.setdefault("PGSSLMODE", "require")
    env.setdefault(
        "ENDPOINT_NAME",
        "projects/lakercm/branches/prod/endpoints/primary",
    )
    # The group-role grant migrations (20260528_000027, 20260530_000028)
    # read CHECKPOINT_ROLE_NAME and SKIP-and-mark-applied when it's unset —
    # which would permanently strand the agent's public.* SELECT grants if
    # CI runs migrations without it. Default to the stable group-role
    # constant so the CI path always grants. (The reviewer-app boot path
    # already sets this from the bundle app config.)
    env.setdefault("CHECKPOINT_ROLE_NAME", "lakercm-checkpoint-runtime")

    # Make sure alembic env.py and the migrations themselves can find
    # AGENT_SP_CLIENT_ID (the GRANT migrations require it).
    if "AGENT_SP_CLIENT_ID" not in env:
        sys.exit("ERROR: AGENT_SP_CLIENT_ID is required by 2 migration files")

    cmd = ["alembic", "upgrade", args.revision]
    print(f"$ (cd {MIGRATIONS_DIR} && {' '.join(cmd)})", flush=True)
    subprocess.run(cmd, cwd=MIGRATIONS_DIR, env=env, check=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
