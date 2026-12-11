#!/usr/bin/env python3
"""Reconcile the UC grants the bundle can't declare, via idempotent SQL.

Two grants, both issued through the app SQL warehouse (the standard one —
GRANT cannot run on the read-only RT warehouse):

1. USE_CATALOG for the reviewer + agent service principals.
   The bundle's foundation/resources/infrastructure.yml grants schema-level
   perms (USE_SCHEMA, SELECT, MODIFY, ...) on the lakercm schema, but not
   catalog-level USE_CATALOG. Unity Catalog requires the full hierarchy
   (USE_CATALOG -> USE_SCHEMA -> SELECT) for any read. The catalog is
   workspace-managed and not owned by the bundle, so we can't declare grants on
   it via `resources.catalogs.X.grants` without risking the bundle trying to
   manage other catalog properties.

2. ALL PRIVILEGES on the schema for the DEPLOYING principal.
   The post-deploy provisioning steps WRITE this schema — seed_reference_data
   runs a MERGE (needs MODIFY) and the semantic layer CREATE OR REPLACEs its
   views. The bundle declares schema grants for the app SPs and the owner
   (user_email) but NOT for the deployer, which historically OWNED the schema
   it created. When a *different* identity created the schema — e.g. a laptop
   `rebuild dev from empty`, later adopted into CD's Terraform state by
   adopt_preexisting_resources — the deployer owns nothing and only inherits
   catalog MANAGE, which does not carry data privileges. MANAGE does let it
   grant itself what it needs, so we reconcile that here on every deploy. This
   is the UC-privilege sibling of the state reconciliation in
   adopt_preexisting_resources: state alone was not enough because the
   reference tables aren't a bundle resource type.

Every GRANT is idempotent (re-granting is a no-op), so this is safe to run on
every deploy.

REQUIRED PERMS for the deployer:
    - MANAGE on the catalog (or be the catalog owner) — required to issue GRANT
      statements, and (via cascade to the schema) to self-grant on the schema.

REQUIRED ENV:
    BUNDLE_VAR_catalog
    BUNDLE_VAR_lakercm_schema
    BUNDLE_VAR_app_warehouse_name
    BUNDLE_VAR_reviewer_sp_client_id
    BUNDLE_VAR_agent_sp_client_id

Usage:
    source ~/.lakercm/<target>.env
    python3 scripts/grant_catalog_perms.py
"""

from __future__ import annotations

import argparse
import os
import sys

# databricks-sdk is imported lazily (in main()) so the pure SQL builders below
# stay importable — and unit-testable — in an environment without the SDK, the
# same way seed_reference_data.py and _warehouse_sql.py do it.
from _warehouse_sql import execute, find_warehouse_id

# =============================================================================
# Pure SQL builders (unit-tested in scripts/tests/test_grant_catalog_perms.py)
# =============================================================================


def _ident(name: str) -> str:
    """Backtick-quote one identifier part, escaping any embedded backtick.

    SP application-id UUIDs and the catalog/schema names are all valid quoted
    identifiers; quoting keeps a name with a hyphen or reserved word safe too.
    """
    return "`" + name.replace("`", "``") + "`"


def catalog_use_grant_sql(catalog: str, principal: str) -> str:
    """GRANT USE CATALOG on `catalog` to `principal` (idempotent)."""
    return f"GRANT USE CATALOG ON CATALOG {_ident(catalog)} TO {_ident(principal)}"


def deployer_schema_grant_sql(catalog: str, schema: str, principal: str) -> str:
    """GRANT ALL PRIVILEGES on the schema to the DEPLOYING principal.

    ALL PRIVILEGES so the one grant covers every post-deploy provisioning step
    (MODIFY for the reference-table MERGE, CREATE + the rest for the
    semantic-layer / governance objects) rather than enumerating a set that
    drifts as steps are added. See the module docstring for why the deployer
    needs this at all.
    """
    return (
        f"GRANT ALL PRIVILEGES ON SCHEMA {_ident(catalog)}.{_ident(schema)} "
        f"TO {_ident(principal)}"
    )


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--catalog",
        default=os.getenv("BUNDLE_VAR_catalog"),
        help="UC catalog (default: $BUNDLE_VAR_catalog)",
    )
    ap.add_argument(
        "--schema",
        default=os.getenv("BUNDLE_VAR_lakercm_schema", "lakercm"),
        help="UC schema to self-grant the deployer on "
        "(default: $BUNDLE_VAR_lakercm_schema)",
    )
    ap.add_argument(
        "--warehouse-name",
        default=os.getenv("BUNDLE_VAR_app_warehouse_name"),
        help="SQL warehouse to run GRANTs from (default: $BUNDLE_VAR_app_warehouse_name)",
    )
    ap.add_argument(
        "--reviewer-sp",
        default=os.getenv("BUNDLE_VAR_reviewer_sp_client_id")
        or os.getenv("REVIEWER_SP_CLIENT_ID"),
    )
    ap.add_argument(
        "--agent-sp",
        default=os.getenv("BUNDLE_VAR_agent_sp_client_id")
        or os.getenv("AGENT_SP_CLIENT_ID"),
    )
    args = ap.parse_args()

    if not args.catalog:
        sys.exit("error: --catalog is required (or set BUNDLE_VAR_catalog)")
    if not args.warehouse_name:
        sys.exit(
            "error: --warehouse-name is required (or set BUNDLE_VAR_app_warehouse_name)"
        )
    if not args.reviewer_sp or not args.agent_sp:
        sys.exit("error: --reviewer-sp and --agent-sp are required")

    from databricks.sdk import WorkspaceClient

    w = WorkspaceClient()
    wh_id = find_warehouse_id(w, args.warehouse_name)
    print(
        f"Granting USE_CATALOG on catalog={args.catalog!r} "
        f"via warehouse={args.warehouse_name!r} (id={wh_id})"
    )

    for principal in (args.reviewer_sp, args.agent_sp):
        stmt = catalog_use_grant_sql(args.catalog, principal)
        execute(w, wh_id, stmt, stmt)

    # The deploying principal needs to WRITE this schema in the post-deploy
    # provisioning steps. Resolve it from the live identity so the grant is
    # correct whether CD (the deployer SP) or a laptop (the user) is deploying.
    # Best-effort: if the deployer lacks MANAGE to self-grant, the provisioning
    # step fails with its own clearer, specific error — don't mask that here.
    try:
        deployer = getattr(w.current_user.me(), "user_name", None)
    except Exception as e:  # noqa: BLE001
        deployer = None
        print(f"  warning: could not resolve the deploying principal ({e})")
    if deployer:
        stmt = deployer_schema_grant_sql(args.catalog, args.schema, deployer)
        print(f"Granting ALL PRIVILEGES on schema to deployer {deployer!r}")
        try:
            execute(w, wh_id, stmt, stmt)
        except Exception as e:  # noqa: BLE001
            print(f"  warning: deployer schema self-grant failed ({e})")

    print("\nDone.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
