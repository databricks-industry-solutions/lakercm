"""
LakeRCM Health Check Routes
"""

from fastapi import APIRouter, Depends
from datetime import datetime

import dependencies
from schemas import HealthResponse
from dependencies import get_lakercm_db, get_workspace_client
from services import offload, policy_corpus
from services.lakehouse_db import LakeRCMDatabase
from databricks.sdk import WorkspaceClient

router = APIRouter()


@router.get("/health", response_model=HealthResponse)
async def health_check(
    db: LakeRCMDatabase = Depends(get_lakercm_db),
    workspace: WorkspaceClient = Depends(get_workspace_client),
):
    databricks_connected = False
    try:
        # Off the event loop, on offload's SDK pool.
        await offload.run_sdk(workspace.current_user.me)
        databricks_connected = True
    except offload.Busy:
        # A full pool says nothing about the workspace: 503 + Retry-After,
        # not "unhealthy".
        raise
    except Exception:
        pass

    def read_db():
        connected = db.health_check()
        return connected, (db.gold_sync_available() if connected else None)

    # Off the event loop, on offload's DB pool, in one hop. A full
    # pool raises offload.Busy: 503 + Retry-After, not "unhealthy", like the
    # SDK pool above.
    database_connected, gold_sync_ready = await offload.run_db(read_db)

    if databricks_connected and database_connected:
        status = "healthy"
    elif databricks_connected:
        status = "degraded"
    else:
        status = "unhealthy"

    details = {"message": f"System is {status}"}

    # Whether this deploy can read extractions at all. Without the Lakebase copy
    # of gold_extraction_labels the document list, the review queue and the
    # agent's document tools are all empty however well the pipeline ran, and the
    # app has no other way to say so — dev looked like an empty environment for a
    # day. Degraded, not unhealthy: uploads and conversations still work.
    if database_connected:
        details["gold_sync"] = {
            "table": db.GOLD_SYNC,
            "available": gold_sync_ready,
        }
        if not gold_sync_ready:
            status = "degraded"
            details["message"] = (
                f"System is degraded: {db.GOLD_SYNC} is missing, so no extraction "
                "results can be read. Deploy the lakebase_sync bundle (dev) or "
                "check the synced table and its grants."
            )

    # The ingest poll's last tick (services/ingest_poll.py), from memory: no
    # API call here. oldest_waiting_age_s is the raw-drop SLO (under 600 s).
    poll = dependencies.ingest_poll
    details["ingest_poll"] = (
        poll.status()
        if poll is not None
        else {"enabled": False, "disabled_reason": "not started"}
    )

    # The agent's payer-policy corpus on this branch (services/policy_corpus.py):
    # desired against loaded, the grants still missing, and the last error.
    # From memory, set by the boot load. It doesn't change `status`: the corpus
    # is the agent's, and the reviewer serves without it.
    details["policy_corpus"] = policy_corpus.status()

    if not database_connected:
        details["database_diagnostics"] = {
            "pg_host_discovered": bool(db.pg_host),
            "pg_user_discovered": bool(db.pg_user),
            "pool_initialized": db.pool is not None,
            "hint": "Check if Lakebase instance is deployed and accessible",
        }

    return HealthResponse(
        status=status,
        timestamp=datetime.utcnow(),
        databricks_connected=databricks_connected,
        database_connected=database_connected,
        details=details,
    )
