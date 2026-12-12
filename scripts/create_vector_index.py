#!/usr/bin/env python3
"""Create/refresh the LakeRCM payer-policy Vector Search endpoint + index.

WHY THIS EXISTS:
    The agent's `search_payer_policy` retriever tool (agent_app/agent/tools.py)
    queries this index. Two things ride on it:

      1. The agent can explain WHY a payer would accept or deny a claim, citing
         the governing policy — not just what was extracted.
      2. It is what finally makes `RetrievalGroundedness` fire. That MLflow
         judge is already registered in the production scorer set
         (agent_app/eval/scorer_set.py) and sampled at 20%, but it REQUIRES a
         RETRIEVER span and the Lakebase query tools only emit TOOL spans — so
         it has always returned None. A real retriever emits the span and the
         dormant judge starts scoring live traffic.

    Vector Search endpoints and indexes are not Databricks Asset Bundle
    resource types, so — like the metric views (create_semantic_layer.py) and
    the code-set tables (seed_reference_data.py) — they are provisioned by
    this script, wired as the ``vector_search`` bundle's deploy post-step.

SOURCE TABLE:
    {catalog}.{schema}.ref_payer_policy, created by seed_reference_data.py with
    Change Data Feed enabled (DELTA_SYNC requires CDF). Run that seed first —
    the reference_data bundle deploys before this one.

BEST-EFFORT BY DESIGN:
    Every failure here is a WARNING, not an error, and the script exits 0
    unless --strict is passed. Vector Search may not be enabled on a given
    demo workspace, and endpoint provisioning is asynchronous and slow (several
    minutes). A demo deploy must not hard-fail on it: the agent tool degrades
    gracefully to an explicit "policy retrieval unavailable" message, every
    other tool keeps working, and the groundedness scorer simply stays dormant
    as it is today. Re-run this script once the endpoint finishes provisioning.

AGENT SP ACCESS (granted here, idempotently):
    The DELTA_SYNC index is a UC securable inside the project schema, so the
    agent SP's schema-level SELECT (bundles/foundation) covers reading it. The
    Vector Search ENDPOINT, however, is a workspace object that NO UC grant
    covers, so without an explicit ACL entry the agent app queries the index and
    gets a permission error while this script reports success — which is exactly
    what happened in dev: the endpoint sat ONLINE with the index ready, and
    `search_payer_policy` could not use it.

    This used to be a documented manual step, deliberately, on the grounds that
    "silently mis-granting a workspace object is worse than a clear one-time
    manual step". The objection is to *silent* and to *mis-*, not to granting:
    so ensure_endpoint_can_use() grants exactly CAN_USE, to exactly one named
    principal (the agent app's own SP, from the same bundle variable the app is
    deployed with), via PATCH so every existing ACL entry is preserved, and
    prints what it did. It is a no-op when the SP already has CAN_USE or
    CAN_MANAGE, and best-effort like the rest of this script: a failure warns and
    leaves the manual path open rather than blocking a demo deploy.

    Pass --agent-sp, or set BUNDLE_VAR_agent_sp_client_id. With neither, the
    grant is skipped with a warning naming the manual step.

Usage:
    source ~/.lakercm/<target>.env
    python3 scripts/create_vector_index.py [--strict] [--wait-seconds N]
"""

from __future__ import annotations

import argparse
import os
import sys
import time

# Endpoint provisioning is asynchronous; we poll at most this long before
# leaving the index for a later run rather than blocking the deploy.
DEFAULT_WAIT_SECONDS = 300
EMBEDDING_MODEL = "databricks-gte-large-en"

# Only synced columns come back from a query, so list every column the
# retriever tool needs to render a citation.
COLUMNS_TO_SYNC = [
    "policy_id",
    "payer",
    "policy_type",
    "title",
    "content",
    "citation_label",
    "effective_date",
    "related_codes",
]


def warn(msg: str) -> None:
    print(f"  WARNING: {msg}")


def _endpoint_ready(w, name: str) -> bool:
    """True when the endpoint exists and reports ONLINE."""
    try:
        ep = w.vector_search_endpoints.get_endpoint(name)
    except Exception:
        return False
    state = getattr(getattr(ep, "endpoint_status", None), "state", None)
    return str(getattr(state, "value", state) or "").upper() == "ONLINE"


def ensure_endpoint(w, name: str, wait_seconds: int) -> bool:
    """Create the endpoint if absent, then wait (bounded) for ONLINE."""
    from databricks.sdk.errors import NotFound
    from databricks.sdk.service.vectorsearch import EndpointType

    try:
        w.vector_search_endpoints.get_endpoint(name)
        print(f"  endpoint {name!r} already exists")
    except NotFound:
        print(f"  creating endpoint {name!r} (STANDARD) — this can take minutes")
        try:
            w.vector_search_endpoints.create_endpoint(
                name=name, endpoint_type=EndpointType.STANDARD
            )
        except Exception as e:  # noqa: BLE001 — best-effort by design
            warn(f"could not create endpoint {name!r}: {e}")
            return False
    except Exception as e:  # noqa: BLE001
        # Only a 404 means absent. Treating a permission error or an exhausted
        # retry as absence tried to CREATE an endpoint that exists, failed with
        # "already exists", and reported retrieval unavailable (ninth review).
        warn(f"could not read endpoint {name!r}: {e}")
        return False

    deadline = time.monotonic() + wait_seconds
    while time.monotonic() < deadline:
        if _endpoint_ready(w, name):
            print(f"  endpoint {name!r} is ONLINE")
            return True
        time.sleep(15)
    warn(
        f"endpoint {name!r} is not ONLINE after {wait_seconds}s — "
        "leaving the index for a later run (re-run this script)"
    )
    return False


# Error text of a sync_index call rejected only because a sync is running. The
# last is the initial sync of an index the previous run created ("Index is not
# ready to sync yet. Pipeline is in state INITIALIZING ...").
_SYNC_IN_PROGRESS = (
    "in progress",
    "already running",
    "already syncing",
    "not ready to sync",
)


def _index_failure(w, index_name: str, status) -> str | None:
    """The failure an index reports, or None when it reports none.

    Through the SDK a FAILED index looks exactly like one still on its initial
    sync: `status.ready` is False either way. Treating every not-ready index as
    "still syncing" let a permanently failed one (a broken embedding endpoint,
    lost CDF lineage) pass every deploy, --strict included, with retrieval down
    (eighth review). A READY index can report one too: it keeps serving its last
    good sync after a later sync fails (ninth review). The REST status carries a
    `detailed_state` (such as OFFLINE_FAILED), which the SDK's VectorIndexStatus
    dataclass drops, so it is read raw; the SDK's `message` is the fallback.
    """
    detail = None
    message = getattr(status, "message", None)
    try:
        raw = w.api_client.do("GET", f"/api/2.0/vector-search/indexes/{index_name}")
    except Exception:  # noqa: BLE001 — fall back to the SDK's message
        raw = None
    raw_status = raw.get("status") if isinstance(raw, dict) else None
    if isinstance(raw_status, dict):
        detail = raw_status.get("detailed_state")
        message = raw_status.get("message") or message
    for text in (detail, message):
        if isinstance(text, str) and "FAIL" in text.upper():
            return text
    return None


def _sp_exists(w, client_id: str) -> bool:
    """True when client_id is the applicationId of a live SP in this workspace.

    Filtered server-side rather than listing every SP: these workspaces carry a
    lot of them, and an unfiltered list is both slow and paged.
    """
    found = w.service_principals.list(filter=f'applicationId eq "{client_id}"')
    return any(getattr(sp, "application_id", None) == client_id for sp in found)


def ensure_endpoint_can_use(w, endpoint_name: str, sp_client_id: str) -> None:
    """Grant the agent SP CAN_USE on the endpoint, idempotently.

    Advisory: never raises and never returns failure. The index is still usable
    by anyone who already had access, and the agent degrades to an explicit
    "policy retrieval unavailable" rather than breaking, so a permissions blip
    must not fail a deploy that otherwise succeeded.

    Uses PATCH (permissions.update), NOT PUT (permissions.set): set() replaces
    the whole ACL, which would drop the endpoint creator's CAN_MANAGE and lock
    the object away from the very person re-running this script.
    """
    from databricks.sdk.service.iam import AccessControlRequest, PermissionLevel

    if not sp_client_id:
        warn(
            "no agent SP id (pass --agent-sp or set "
            "BUNDLE_VAR_agent_sp_client_id); skipping the endpoint CAN_USE "
            "grant. If the agent logs a permission error querying payer "
            f"policy, grant it CAN_USE on {endpoint_name!r} by hand."
        )
        return

    # Refuse to grant a principal that does not exist. This is the whole reason
    # the grant used to be a manual step -- "silently mis-granting a workspace
    # object is worse than a clear one-time manual step" -- and the risk is real,
    # not hypothetical: a target's variables once named an AGENT_SP_CLIENT_ID that
    # was not a service principal in that workspace at all. The deploy's
    # sync_sp_client_ids() corrects that from the live app before this runs, so
    # the value arriving here should already be right; this check is what makes
    # "should" unnecessary. A phantom ACL entry would look like a successful
    # grant forever while the agent stayed locked out.
    try:
        if not _sp_exists(w, sp_client_id):
            warn(
                f"{sp_client_id} is not a service principal in this workspace; "
                f"NOT granting it CAN_USE on {endpoint_name!r}. Check the agent "
                "app's live service_principal_client_id (databricks apps get "
                "<agent-app>) and the deploy's BUNDLE_VAR_agent_sp_client_id."
            )
            return
    except Exception as e:  # noqa: BLE001 - if we cannot verify, do not guess
        warn(f"could not verify SP {sp_client_id} exists ({e}); skipping grant")
        return

    try:
        ep = w.vector_search_endpoints.get_endpoint(endpoint_name)
        ep_id = getattr(ep, "id", None)
        if not ep_id:
            warn(f"endpoint {endpoint_name!r} reported no id; skipping grant")
            return

        current = w.permissions.get("vector-search-endpoints", ep_id)
        for entry in getattr(current, "access_control_list", None) or []:
            if getattr(entry, "service_principal_name", None) != sp_client_id:
                continue
            levels = {
                str(getattr(p.permission_level, "value", p.permission_level))
                for p in (getattr(entry, "all_permissions", None) or [])
            }
            # CAN_MANAGE subsumes CAN_USE; re-granting would be noise.
            if levels & {"CAN_USE", "CAN_MANAGE"}:
                print(f"    agent SP already has {'/'.join(sorted(levels))}")
                return

        w.permissions.update(
            "vector-search-endpoints",
            ep_id,
            access_control_list=[
                AccessControlRequest(
                    service_principal_name=sp_client_id,
                    permission_level=PermissionLevel.CAN_USE,
                )
            ],
        )
        print(f"    granted CAN_USE to agent SP {sp_client_id}")
    except Exception as e:  # noqa: BLE001 - advisory, never break the deploy
        warn(
            f"could not grant CAN_USE on {endpoint_name!r} to {sp_client_id}: "
            f"{e}. Grant it by hand (Compute > Vector Search > endpoint > "
            "Permissions) or search_payer_policy will report retrieval "
            "unavailable."
        )


# The sync error a DELTA_SYNC index cannot recover from by syncing again: the
# source table's change history it would resume from is gone. The platform's own
# message says to recreate the index. A source table that only gained empty
# commits for 7 days did this to dev's index (seed_reference_data.py:
# seed_payer_policy now avoids those commits).
_LOST_SOURCE_HISTORY = "VECTOR_SEARCH_SOURCE_HISTORY_OUT_OF_RETENTION"


def _lost_source_history(w, index) -> bool:
    """True when the index's sync pipeline last failed on lost source history."""
    import itertools

    spec = getattr(index, "delta_sync_index_spec", None)
    pipeline_id = getattr(spec, "pipeline_id", None)
    if not pipeline_id:
        return False
    try:
        events = w.pipelines.list_pipeline_events(
            pipeline_id=pipeline_id, filter="level='ERROR'", max_results=5
        )
        for event in itertools.islice(events, 5):
            # The code is in the event's exceptions, not its message: the
            # message reads only "Update <id> has failed. Failed to analyze
            # flow '__online_index_view'." (dev, 2026-10-07).
            error = getattr(event, "error", None)
            texts = [getattr(event, "message", "") or ""]
            texts += [
                getattr(x, "message", "") or ""
                for x in (getattr(error, "exceptions", None) or [])
            ]
            if any(_LOST_SOURCE_HISTORY in t for t in texts):
                return True
    except Exception as e:  # noqa: BLE001 — unreadable means "not this failure"
        warn(f"could not read the sync pipeline's errors for the index: {e}")
    return False


def _delete_index(w, index_name: str, wait_seconds: int = 300) -> bool:
    """Delete the index and wait until it is gone, so its name can be reused."""
    from databricks.sdk.errors import NotFound

    try:
        w.vector_search_indexes.delete_index(index_name)
    except NotFound:
        return True
    except Exception as e:  # noqa: BLE001
        warn(f"could not delete index {index_name!r}: {e}")
        return False
    deadline = time.monotonic() + wait_seconds
    while time.monotonic() < deadline:
        try:
            w.vector_search_indexes.get_index(index_name)
        except NotFound:
            return True
        except Exception:  # noqa: BLE001 — keep polling until the deadline
            pass
        time.sleep(10)
    warn(f"index {index_name!r} was still present {wait_seconds}s after delete")
    return False


def ensure_index(w, index_name: str, endpoint_name: str, source_table: str) -> bool:
    """Create the DELTA_SYNC index if absent; otherwise trigger a re-sync."""
    from databricks.sdk.service.vectorsearch import (
        DeltaSyncVectorIndexSpecRequest,
        EmbeddingSourceColumn,
        PipelineType,
        VectorIndexType,
    )

    from databricks.sdk.errors import NotFound

    try:
        index = w.vector_search_indexes.get_index(index_name)
        exists = True
    except NotFound:
        index, exists = None, False
    except Exception as e:  # noqa: BLE001 — only a 404 means absent (as above)
        warn(f"could not read index {index_name!r}: {e}")
        return False

    if exists:
        status = getattr(index, "status", None)
        failure = _index_failure(w, index_name, status)
        # Re-syncing never fixes lost source history; every deploy since dev hit
        # it requested a sync that failed the same way. Recreate it instead, as
        # the platform's error says. Retrieval is down until the new index's
        # initial sync finishes (the 15-policy corpus takes minutes).
        if failure and _lost_source_history(w, index):
            print(
                f"  index {index_name!r} lost its source table's change history "
                f"({_LOST_SOURCE_HISTORY}); recreating it"
            )
            if not _delete_index(w, index_name):
                return False
            exists = False

    if exists:
        # Not READY yet usually means it is still provisioning or running its
        # initial sync, which is healthy, and sync_index would be rejected.
        # Reporting that as "retrieval NOT available" (and failing --strict) on
        # the deploy right after the one that created it was a false alarm
        # (seventh review). The next run syncs again. A not-ready index that
        # reports a FAILURE is the real thing, though, and fails the run.
        if status is not None and getattr(status, "ready", None) is False:
            if failure:
                warn(
                    f"index {index_name!r} is not ready and reports a failure "
                    f"({failure}). Check its sync pipeline (Catalog Explorer > "
                    "the index), fix the cause, then re-run this script."
                )
                return False
            print(
                f"  index {index_name!r} exists and is still syncing "
                "(not ready yet); skipping this run's sync"
            )
            return True
        # The seed refreshes ref_payer_policy in place (MERGE, NOT
        # CREATE OR REPLACE — a REPLACE breaks the table identity/CDF lineage the
        # DELTA_SYNC index reads and the sync then errors instead of refreshing).
        print(f"  index {index_name!r} already exists — triggering sync")
        synced = True
        try:
            w.vector_search_indexes.sync_index(index_name)
            print("    sync triggered")
        except Exception as e:  # noqa: BLE001
            # A sync that is already running will pick up the seeded rows or be
            # followed by the next run's; that is not a failure.
            if any(s in str(e).lower() for s in _SYNC_IN_PROGRESS):
                print(f"    a sync is already running ({e}); leaving it to finish")
            else:
                # Anything else MUST propagate. Returning True here reported
                # "Done." + exit 0 while the agent silently served a stale or
                # empty policy index, the failure --strict exists to surface.
                warn(f"could not sync index {index_name!r}: {e}")
                synced = False
        if failure:
            # Still serving, but on its last GOOD sync: the policies the seed
            # just merged may never have reached it.
            warn(
                f"index {index_name!r} serves queries, but its last sync reports "
                f"a failure ({failure}). A new sync was requested; until one "
                "succeeds the agent may cite superseded policy text."
            )
            return False
        return synced

    print(f"  creating index {index_name!r} over {source_table!r}")
    try:
        w.vector_search_indexes.create_index(
            name=index_name,
            endpoint_name=endpoint_name,
            primary_key="policy_id",
            index_type=VectorIndexType.DELTA_SYNC,
            delta_sync_index_spec=DeltaSyncVectorIndexSpecRequest(
                source_table=source_table,
                pipeline_type=PipelineType.TRIGGERED,
                columns_to_sync=COLUMNS_TO_SYNC,
                embedding_source_columns=[
                    EmbeddingSourceColumn(
                        name="content",
                        embedding_model_endpoint_name=EMBEDDING_MODEL,
                    )
                ],
            ),
        )
    except Exception as e:  # noqa: BLE001
        warn(f"could not create index {index_name!r}: {e}")
        return False
    print("    created (initial sync runs automatically)")
    return True


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--catalog", default=os.getenv("BUNDLE_VAR_catalog"))
    ap.add_argument(
        "--schema", default=os.getenv("BUNDLE_VAR_lakercm_schema", "lakercm")
    )
    ap.add_argument(
        "--endpoint-name",
        default=os.getenv(
            "BUNDLE_VAR_vector_search_endpoint", "lakercm-policy-endpoint"
        ),
    )
    ap.add_argument(
        "--agent-sp",
        default=os.getenv("BUNDLE_VAR_agent_sp_client_id"),
        help="agent app's SP client id, granted CAN_USE on the endpoint "
        "(a workspace object no UC grant covers)",
    )
    ap.add_argument(
        "--wait-seconds",
        type=int,
        default=DEFAULT_WAIT_SECONDS,
        help="max seconds to wait for endpoint provisioning before deferring",
    )
    ap.add_argument(
        "--strict",
        action="store_true",
        help="exit non-zero on failure (default: warn and exit 0 so a demo "
        "deploy is never blocked by Vector Search availability)",
    )
    args = ap.parse_args()

    if not args.catalog:
        sys.exit("error: --catalog is required (or set BUNDLE_VAR_catalog)")

    source_table = f"{args.catalog}.{args.schema}.ref_payer_policy"
    index_name = f"{args.catalog}.{args.schema}.payer_policy_index"

    print(
        f"Provisioning payer-policy Vector Search\n"
        f"  endpoint : {args.endpoint_name}\n"
        f"  index    : {index_name}\n"
        f"  source   : {source_table}"
    )

    try:
        from databricks.sdk import WorkspaceClient

        w = WorkspaceClient()
    except Exception as e:  # noqa: BLE001
        warn(f"could not create a WorkspaceClient: {e}")
        return 1 if args.strict else 0

    ok = ensure_endpoint(w, args.endpoint_name, args.wait_seconds)
    if ok:
        # Before the index: the grant is what makes a ready index reachable, and
        # it is cheap enough to re-assert on every deploy.
        ensure_endpoint_can_use(w, args.endpoint_name, args.agent_sp)
        ok = ensure_index(w, index_name, args.endpoint_name, source_table)

    if not ok:
        warn(
            "payer-policy retrieval is NOT available. The agent degrades "
            "gracefully (search_payer_policy reports retrieval unavailable) and "
            "RetrievalGroundedness stays dormant. Re-run this script later."
        )
        return 1 if args.strict else 0

    print("\nDone.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
