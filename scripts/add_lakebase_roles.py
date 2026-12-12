#!/usr/bin/env python3
"""Register the reviewer + agent service principals as Postgres roles on a
Lakebase branch. Run this after recreating a branch — it re-establishes the
IAM bindings that allow the apps to authenticate via OAuth.

Idempotent + drift-aware: if a role with the target role_id already exists
but is bound to a *different* SP UUID (e.g., apps were re-created under new
SPs), this script deletes the stale role and re-registers with the live
UUID. Same role_id, different postgres_role.

Usage:
    export REVIEWER_SP_CLIENT_ID=<reviewer-sp-uuid>
    export AGENT_SP_CLIENT_ID=<agent-sp-uuid>
    python3 scripts/add_lakebase_roles.py --project lakercm --branch prod

Get the live UUIDs from `databricks apps list` (each app's
`service_principal_client_id`), NOT from variables.yml — the bundle's
SP-id variables can drift from the SPs that actually run the deployed apps.
"""

from __future__ import annotations

import argparse
import os
import sys
import time

from databricks.sdk import WorkspaceClient
from databricks.sdk.errors import AlreadyExists, BadRequest, NotFound
from databricks.sdk.service.postgres import (
    Role,
    RoleAuthMethod,
    RoleIdentityType,
    RoleMembershipRole,
    RoleRoleSpec,
)


def _require_env(name: str) -> str:
    value = os.getenv(name)
    if not value:
        sys.exit(
            f"error: ${name} is not set. Export the SP client_id "
            f"from `databricks apps list` before running."
        )
    return value


REVIEWER_SP = _require_env("REVIEWER_SP_CLIENT_ID")
AGENT_SP = _require_env("AGENT_SP_CLIENT_ID")

# Group-backed role: the LangGraph PostgresSaver checkpoint tables
# (public.checkpoint_*) need a stable owner that outlives any individual
# agent-SP rotation. We register a Lakebase Postgres role bound to a
# workspace group; the agent_app connection sets PGUSER to this group
# name so its session role IS the group role, and tables it creates are
# owned by the group role. Future SP rotations just need the new SP
# added to the group — no schema migration, no orphan tables.
#
# Per `databricks.sdk.service.postgres.RoleRoleSpec`, for IdentityType.GROUP
# the `postgres_role` field must be the *group display name* (not a
# free-form Postgres identifier). That's why CHECKPOINT_ROLE_NAME below
# matches the group's display name verbatim.
CHECKPOINT_ROLE_NAME = os.getenv("CHECKPOINT_ROLE_NAME", "").strip()


def _bound_postgres_role(existing) -> str | None:
    """Read the postgres_role binding off an existing Role.

    CRITICAL: `create_role` takes the binding under `spec` (RoleRoleSpec),
    but `get_role` returns it under `status` (RoleRoleStatus) — `spec` is
    None on read-back. Reading `spec.postgres_role` therefore always yields
    None, which the reconcilers below misread as "stale" and delete+recreate
    the role on EVERY deploy. For the group-backed checkpointer role that
    recreate drops its Postgres GRANTs (USAGE/CREATE on public + SELECT on
    the agent-read tables), which is what caused the recurring
    `InsufficientPrivilege: permission denied for table
    document_extraction_reviews`. Read `status` first, fall back to `spec`.
    """
    for attr in ("status", "spec"):
        obj = getattr(existing, attr, None)
        if obj is not None:
            pr = getattr(obj, "postgres_role", None)
            if pr:
                return pr
    return None


def _existing_role(w: WorkspaceClient, parent: str, role_id: str):
    """Return the existing Role object for `role_id` under `parent`, or None."""
    full = f"{parent}/roles/{role_id}"
    try:
        return w.postgres.get_role(name=full)
    except NotFound:
        return None
    except BadRequest:
        return None


def _role_bound_to(w: WorkspaceClient, parent: str, postgres_role: str) -> str | None:
    """The resource name of a role under `parent` bound to `postgres_role`."""
    for role in w.postgres.list_roles(parent=parent):
        if _bound_postgres_role(role) == postgres_role:
            return role.name
    return None


def _delete_role(w: WorkspaceClient, parent: str, role_id: str) -> None:
    full = f"{parent}/roles/{role_id}"
    print(f"  deleting stale role {role_id} ({full})")
    op = w.postgres.delete_role(name=full)
    op.wait()
    # Belt-and-suspenders: poll until 404.
    for _ in range(15):
        if _existing_role(w, parent, role_id) is None:
            return
        time.sleep(2)
    raise RuntimeError(f"Role {full} still present after delete")


def _create_role(
    w: WorkspaceClient, parent: str, sp_uuid: str, role_id: str, superuser: bool
) -> None:
    membership = [RoleMembershipRole.DATABRICKS_SUPERUSER] if superuser else None
    spec = RoleRoleSpec(
        identity_type=RoleIdentityType.SERVICE_PRINCIPAL,
        auth_method=RoleAuthMethod.LAKEBASE_OAUTH_V1,
        membership_roles=membership,
        postgres_role=sp_uuid,
    )
    print(
        f"  creating role {role_id} -> postgres_role={sp_uuid} (superuser={superuser})"
    )
    op = w.postgres.create_role(parent=parent, role=Role(spec=spec), role_id=role_id)
    op.wait()
    print("    done")


def _create_group_role(
    w: WorkspaceClient, parent: str, group_name: str, role_id: str
) -> None:
    """Register a Lakebase Postgres role bound to a workspace group.

    Per SDK contract, `postgres_role` must equal the group's display name
    for IdentityType.GROUP. `auth_method` is ignored (NO_LOGIN is
    implicit) — group roles can't be logged into directly; only their
    members can session-as them.
    """
    spec = RoleRoleSpec(
        identity_type=RoleIdentityType.GROUP,
        postgres_role=group_name,
    )
    print(f"  creating GROUP role {role_id} -> postgres_role={group_name}")
    op = w.postgres.create_role(parent=parent, role=Role(spec=spec), role_id=role_id)
    op.wait()
    print("    done")


def ensure_group_role(
    w: WorkspaceClient, parent: str, group_name: str, role_id: str
) -> None:
    """Idempotent group-backed role registration.

    Group-backed roles don't drift the same way SP-backed roles do (no
    UUID rotation), so the reconciliation logic is simpler: if it exists
    with the matching postgres_role we skip; if it exists but is bound to
    a different group, we delete + recreate; if it's missing we create.
    """
    existing = _existing_role(w, parent, role_id)
    if existing is None:
        _create_group_role(w, parent, group_name, role_id)
        return

    bound_name = _bound_postgres_role(existing)
    if bound_name == group_name:
        print(f"  group role {role_id} already bound to {group_name!r} — skipping")
        return

    print(
        f"  group role {role_id} bound to STALE postgres_role={bound_name!r}, "
        f"reconciling to {group_name!r}"
    )
    _delete_role(w, parent, role_id)
    time.sleep(2)
    try:
        _create_group_role(w, parent, group_name, role_id)
    except (AlreadyExists, BadRequest) as e:
        if "already exists" in str(e).lower() or "must be unique" in str(e).lower():
            print(f"    recreate raced with caching: {e} — sleeping 5s + retrying")
            time.sleep(5)
            _create_group_role(w, parent, group_name, role_id)
        else:
            raise


# Branch ids that are production's. Nothing here may retire a role on them.
PRODUCTION_BRANCH_IDS = frozenset({"production", "prod"})
# The only branch a copied parent role is ever retired on: staging, a child of
# production (scripts/staging_preflight.py). Exact, not "any child branch".
RETIRE_ON_BRANCH_ID = "staging"


def _bound_identity(existing) -> str | None:
    """The identity type (GROUP, SERVICE_PRINCIPAL, USER) of an existing Role.

    Read like the binding (see _bound_postgres_role): get_role fills `status`,
    not `spec`.
    """
    for attr in ("status", "spec"):
        obj = getattr(existing, attr, None)
        kind = getattr(obj, "identity_type", None) if obj is not None else None
        if kind is not None:
            return str(getattr(kind, "value", kind))
    return None


def retire_inherited_group_role(
    w: WorkspaceClient, parent: str, inherited: str, reassign_to: str
) -> bool:
    """Retire a parent's group role that a child branch copied, keeping its data.

    A child branch starts with its parent's Postgres roles and tables. Staging,
    a child of production, so inherits production's checkpoint group role and
    the LangGraph tables it owns, while its own agent sessions as staging's
    group role. The deployer is not a member of production's role, so the
    checkpointer migration's ALTER OWNER fails there (42501, "must be owner").

    The Lakebase API does the hand-over instead: deleting the copied role with
    `reassign_owned_to` reassigns every object it owns on THIS branch to
    `reassign_to`, run by the platform, so no role is granted to the deployer and
    nothing needs revoking. It also removes the parent group's login to the child
    branch. The role and its tables on the parent branch are untouched.

    `reassign_owned_to` takes the successor's role RESOURCE PATH, which must
    already exist: "Format: projects/{project_id}/branches/{branch_id}/roles/
    {role_id}" (REST reference, DELETE /api/2.0/postgres/{name}; the SDK 0.138.0
    docstring omits the format). `reassign_to` is that role's role_id; for the
    checkpoint group role the role_id is its group name (main below).

    Refuses on any branch but staging's, on a role that is not a group role
    bound to `inherited`, and when `reassign_to` is missing on the branch.
    Returns True when it retired the role, False when the branch has no such
    role (a rerun).
    """
    branch_id = parent.rstrip("/").rsplit("/", 1)[-1]
    if branch_id in PRODUCTION_BRANCH_IDS or branch_id != RETIRE_ON_BRANCH_ID:
        raise RuntimeError(
            f"refusing to retire a role on {parent}: only on branch "
            f"{RETIRE_ON_BRANCH_ID!r}"
        )
    if not inherited or not reassign_to or inherited == reassign_to:
        raise RuntimeError(
            f"refusing to retire {inherited!r} in favour of {reassign_to!r}: "
            "both must be set and differ"
        )

    existing = _existing_role(w, parent, inherited)
    if existing is None:
        print(f"  no inherited role {inherited} on {parent} — nothing to retire")
        return False
    kind, bound = _bound_identity(existing), _bound_postgres_role(existing)
    if kind != "GROUP" or bound != inherited:
        raise RuntimeError(
            f"refusing to retire {parent}/roles/{inherited}: it is {kind} bound to "
            f"{bound!r}, not the GROUP role {inherited!r} a parent branch leaves"
        )
    if _existing_role(w, parent, reassign_to) is None:
        raise RuntimeError(
            f"refusing to retire {inherited}: {reassign_to} has no role on {parent} "
            "to take its objects"
        )

    full = f"{parent}/roles/{inherited}"
    successor = f"{parent}/roles/{reassign_to}"
    print(
        f"  retiring inherited group role {inherited} ({full}); its objects on "
        f"this branch go to {successor}"
    )
    w.postgres.delete_role(name=full, reassign_owned_to=successor).wait()
    for _ in range(15):
        if _existing_role(w, parent, inherited) is None:
            print("    done")
            return True
        time.sleep(2)
    raise RuntimeError(f"Role {full} still present after delete")


def _require_staging_branch(parent: str) -> str:
    branch_id = parent.rstrip("/").rsplit("/", 1)[-1]
    if branch_id in PRODUCTION_BRANCH_IDS or branch_id != RETIRE_ON_BRANCH_ID:
        raise RuntimeError(
            f"refusing to hand over a role's objects on {parent}: only on branch "
            f"{RETIRE_ON_BRANCH_ID!r}"
        )
    return branch_id


def hand_over_stale_role(
    w: WorkspaceClient, parent: str, sp_uuid: str, role_id: str, superuser: bool
) -> str:
    """Replace a stale SP role on staging's branch without losing what it owns.

    Staging's branch copies production's roles, so `role_id` arrives bound to
    production's SP while staging's app runs as another. ensure_role's plain
    path deletes the stale role with no successor for its objects (the API
    documents no default for them), then recreates it. Here the live SP's role
    comes FIRST, as `<role_id>-<branch>`, and the stale role is deleted with
    `reassign_owned_to` set to it (a role resource path that must already
    exist), so the reviewer's tables reach staging's reviewer. A rerun finds the
    live SP's role through ensure_role's existing "already has role" path.

    Returns the successor's resource path.
    """
    branch_id = _require_staging_branch(parent)
    successor = _role_bound_to(w, parent, sp_uuid)
    if successor is None:
        successor_id = f"{role_id}-{branch_id}"
        _create_role(w, parent, sp_uuid, successor_id, superuser)
        successor = f"{parent}/roles/{successor_id}"
    full = f"{parent}/roles/{role_id}"
    print(f"  deleting stale role {role_id} ({full}); its objects go to {successor}")
    w.postgres.delete_role(name=full, reassign_owned_to=successor).wait()
    for _ in range(15):
        if _existing_role(w, parent, role_id) is None:
            print("    done")
            return successor
        time.sleep(2)
    raise RuntimeError(f"Role {full} still present after delete")


def ensure_role(
    w: WorkspaceClient,
    parent: str,
    sp_uuid: str,
    role_id: str,
    superuser: bool,
    *,
    hand_over: bool = False,
) -> None:
    """Idempotent role registration with drift detection.

    - role_id absent           → create with target UUID
    - role_id present, UUID matches → skip
    - role_id present, UUID differs → delete + recreate with live UUID, or,
      with hand_over (staging's branch only), hand_over_stale_role
    """
    existing = _existing_role(w, parent, role_id)
    if existing is None:
        # A principal that created the project already has the owner role,
        # bound to the same Postgres role name, so a second one cannot be made.
        # On a project the deploy itself creates, that is the deployer SP.
        other = _role_bound_to(w, parent, sp_uuid)
        if other is not None:
            print(f"  {sp_uuid} already has role {other} — skipping {role_id}")
            return
        _create_role(w, parent, sp_uuid, role_id, superuser)
        return

    bound_uuid = _bound_postgres_role(existing)
    if bound_uuid == sp_uuid:
        print(f"  role {role_id} already bound to {sp_uuid} — skipping")
        return

    print(
        f"  role {role_id} bound to STALE postgres_role={bound_uuid!r}, "
        f"reconciling to live {sp_uuid!r}"
    )
    if hand_over:
        hand_over_stale_role(w, parent, sp_uuid, role_id, superuser)
        return
    _delete_role(w, parent, role_id)
    # Brief pause before recreating to ensure the delete propagates.
    time.sleep(2)
    try:
        _create_role(w, parent, sp_uuid, role_id, superuser)
    except (AlreadyExists, BadRequest) as e:
        if "already exists" in str(e).lower() or "must be unique" in str(e).lower():
            print(f"    recreate raced with caching: {e} — sleeping 5s + retrying")
            time.sleep(5)
            _create_role(w, parent, sp_uuid, role_id, superuser)
        else:
            raise


def deploying_service_principal(w: WorkspaceClient) -> str | None:
    """Application id of the identity running this script, if it is a service
    principal; None for a user (the project owner already has a role)."""
    try:
        name = getattr(w.current_user.me(), "user_name", "") or ""
    except Exception as e:  # noqa: BLE001 — best-effort; the caller skips
        print(f"  could not read the deploying identity: {e}")
        return None
    if not name or "@" in name:
        return None
    try:
        found = list(w.service_principals.list(filter=f'applicationId eq "{name}"'))
    except Exception as e:  # noqa: BLE001
        print(f"  could not look up service principal {name}: {e}")
        return None
    return name if found else None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--project", default="lakercm")
    ap.add_argument("--branch", default="prod")
    ap.add_argument(
        "--retire-inherited-group-role",
        default="",
        help="a group role this branch copied from its parent; deleted with its "
        "objects reassigned to CHECKPOINT_ROLE_NAME (staging only, via the deploy)",
    )
    ap.add_argument(
        "--hand-over-stale-roles",
        action="store_true",
        help="replace a stale app SP role successor-first, its objects reassigned "
        "(staging only, via the deploy)",
    )
    args = ap.parse_args()

    parent = f"projects/{args.project}/branches/{args.branch}"
    if args.hand_over_stale_roles:
        _require_staging_branch(parent)
    w = WorkspaceClient()
    print(f"Registering roles on {parent} (workspace: {w.config.host})")

    # role_id is a Databricks-managed identifier for the role and must match
    # ^[a-z]([a-z0-9-]{0,61}[a-z0-9])?$ — i.e., start with a letter. SP UUIDs
    # that start with a digit fail this validation, so we always use a
    # deterministic name. postgres_role stays the SP UUID — that's the
    # Postgres role name the Lakebase OAuth flow uses.
    hand_over = args.hand_over_stale_roles
    ensure_role(
        w,
        parent,
        REVIEWER_SP,
        role_id="lakercm-reviewer-sp",
        superuser=True,
        hand_over=hand_over,
    )
    ensure_role(
        w,
        parent,
        AGENT_SP,
        role_id="lakercm-agent-sp",
        superuser=False,
        hand_over=hand_over,
    )

    # The deploying identity itself. The next deploy step,
    # migrate_checkpointer_to_group_role.py, connects to Postgres AS it and
    # reassigns table ownership, which takes a superuser role. A laptop
    # deployer is the project owner and has one; the CI deployer, a service
    # principal, had none on a new branch, so its first deploy there failed
    # with "password authentication failed for user '<sp>'".
    deployer = deploying_service_principal(w)
    if deployer and deployer not in (REVIEWER_SP, AGENT_SP):
        ensure_role(w, parent, deployer, role_id="lakercm-deployer-sp", superuser=True)

    # Group-backed checkpointer role. Optional during the transition —
    # if CHECKPOINT_ROLE_NAME isn't set yet (older deploys), we skip and
    # the agent continues on MemorySaver fallback.
    if CHECKPOINT_ROLE_NAME:
        # role_id must match ^[a-z]([a-z0-9-]{0,61}[a-z0-9])?$, same
        # constraint as SP roles. We use the same value for role_id and
        # postgres_role (the group display name) when it's valid; if the
        # group name happened to violate the role_id regex you'd pass
        # them separately.
        ensure_group_role(
            w,
            parent,
            group_name=CHECKPOINT_ROLE_NAME,
            role_id=CHECKPOINT_ROLE_NAME,
        )

    # After the target's own group role exists, so it can take the objects.
    if args.retire_inherited_group_role:
        if not CHECKPOINT_ROLE_NAME:
            sys.exit(
                "error: --retire-inherited-group-role needs CHECKPOINT_ROLE_NAME, "
                "the role that takes its objects"
            )
        retire_inherited_group_role(
            w, parent, args.retire_inherited_group_role, CHECKPOINT_ROLE_NAME
        )

    print("\nDone. Redeploy / restart the apps so Alembic retries.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
