#!/usr/bin/env python3
"""Reset the LakeRCM demo end-to-end.

Deletes the Lakebase prod branch (cascading its endpoint), wipes both UC
volumes, redeploys the bundle to recreate the branch, syncs the new endpoint
hostname into the per-target variable-overrides.json, redeploys once more so
the apps pick up the new PGHOST, rolls + starts the apps, and full-refreshes
both pipelines.

Usage:
    python scripts/reset_demo.py --target prod --yes
    python scripts/reset_demo.py --target prod --dry-run

Required env (export before running, e.g. via ~/.lakercm/<target>.env):
    BUNDLE_VAR_workspace_host, BUNDLE_VAR_catalog,
    BUNDLE_VAR_lakebase_pg_host, BUNDLE_VAR_user_email,
    BUNDLE_VAR_reviewer_sp_client_id, BUNDLE_VAR_agent_sp_client_id,
    BUNDLE_VAR_warehouse_name, DATABRICKS_CONFIG_PROFILE
"""

from __future__ import annotations

import argparse
import sys

from _deploy_lib import Config, Runner, load_config


def confirm(cfg: Config) -> bool:
    banner = (
        f"About to RESET target={cfg.target}:\n"
        f"  - Stop apps: {cfg.reviewer_app_name}, {cfg.agent_app_name}\n"
        f"  - Wipe volumes: {cfg.input_volume}, {cfg.output_volume}\n"
        f"  - DELETE Lakebase branch: {cfg.branch_name}\n"
        f"  - bundle deploy (recreates branch) + sync PGHOST + bundle deploy\n"
        f"  - apps deploy (rolls pods) + start apps\n"
        f"  - Full-refresh pipelines: {cfg.documents_pipeline_name}, "
        f"{cfg.analytics_pipeline_name}\n"
    )
    print(banner)
    print(f'Type "reset {cfg.target}" to proceed:')
    return input().strip() == f"reset {cfg.target}"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--target", default="prod", help="bundle target (default: prod)")
    ap.add_argument("--yes", action="store_true", help="skip interactive confirm")
    ap.add_argument(
        "--dry-run",
        action="store_true",
        help="print actions without executing side effects",
    )
    args = ap.parse_args()

    # NOT YET UPDATED for the multi-bundle architecture. Two things broke it:
    #   1. The monolith bundle (root databricks.yml) was retired, so
    #      load_config(target) from the repo root no longer resolves.
    #   2. The Lakebase postgres project/branch are no longer DAB-managed
    #      (dropped from bundles/lakebase), so "delete_branch -> bundle_deploy
    #      recreates it" is invalid — the branch is managed via the
    #      `databricks database` CLI now.
    # A rewrite must: load_config from a bundle dir (e.g. bundles/lakebase),
    # recreate the branch via the CLI, and replace bundle_deploy() with
    # scripts/deploy_all.py. Refusing to run rather than do something
    # destructive-and-wrong.
    sys.exit(
        "reset_demo.py is disabled: it predates the multi-bundle split + "
        "CLI-managed Lakebase. It needs a rewrite before use (see the comment "
        "in main()). For a normal redeploy use ./scripts/deploy.sh."
    )

    cfg = load_config(args.target)

    if not args.dry_run and not args.yes and not confirm(cfg):
        print("aborted.")
        return 1

    r = Runner(cfg, dry_run=args.dry_run)

    r.stop_apps()
    r.wipe_volume(cfg.input_volume)
    r.wipe_volume(cfg.output_volume)
    r.delete_branch()

    r.log("Redeploying bundle to recreate branch + endpoint")
    r.bundle_deploy()

    host_changed, new_host = r.sync_pg_host()
    if host_changed:
        r.log("Redeploying bundle to propagate new PGHOST to apps")
        r.bundle_deploy()

    # New branches always need fresh Postgres role registrations.
    r.provision_lakebase_roles()

    r.apps_deploy()
    r.start_apps()
    pipeline_runs = r.full_refresh_pipelines()

    print("\n=== Reset complete ===")
    print(f"  branch:       {cfg.branch_name}")
    print(f"  pg host:      {new_host}")
    print(f"  volumes:      {cfg.input_volume}, {cfg.output_volume} (wiped)")
    print(f"  apps:         {cfg.reviewer_app_name}, {cfg.agent_app_name} (running)")
    for name, pid in pipeline_runs:
        print(f"  pipeline run: {name} ({pid})")
    print(
        "\nFollow-up: confirm the Lakebase->UC change data feed for\n"
        "  public.document_extraction_reviews -> "
        f"{cfg.catalog}.{cfg.schema}.lb_document_extraction_reviews_history\n"
        "is still streaming (scripts/create_reverse_cdf.py checks and creates it;\n"
        "a deploy runs it after the apps start) before the analytics pipeline\n"
        "runs against it."
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
