"""
LakeRCM Usage Tracking

Reports reviewer-app page loads to Databricks with dbdemos-tracker, so
Databricks can see how often the accelerator is used. Each report carries the
workspace ID and the page path, and for Databricks employees a SHA-256 hash of
their email; dbdemos-tracker sends no identity for anyone else. NOTICE.md holds
the consent terms.

Only page loads are reported: a GET for one of the SPA's top-level routes. API
calls, static assets and document-level paths never are, so no document ID
leaves the workspace. The middleware is plain ASGI: it reads the path and the
X-Forwarded-Email header and passes the request through untouched, so the
chat's streaming responses are unaffected. dbdemos-tracker posts each report
from a background thread with 2-second timeouts and drops it on any error,
and a failure here is logged, never raised.

Tracking runs only inside Databricks Apps, which sets DATABRICKS_WORKSPACE_ID.
Local runs and tests leave it unset, so they report nothing. Setting
DBDEMOS_TRACKER_DISABLED=1 in the app's environment turns it off everywhere.
"""

import logging
import os
import re

from starlette.datastructures import Headers
from starlette.types import ASGIApp, Receive, Scope, Send

logger = logging.getLogger(__name__)

# The id Buildpad assigned this accelerator's catalog entry, which counts views
# under it. The dashboard's tracking image
# (bundles/observability/agent_observability.lvdash.json) uses the same id.
DEMO_NAME = "lakercm-ai-native-revenue-cycle-management-d155"

# The SPA's top-level routes (frontend/src/App.jsx), with or without a trailing
# slash. Document-level routes such as /review/documents/<id> are left out.
PAGE_PATH = re.compile(r"/(?:admin|chat|chat-v2|overview|physician|review|settings)?/?")


class UsageTrackingMiddleware:
    """ASGI middleware that reports page loads and passes every request through."""

    def __init__(self, app: ASGIApp, tracker) -> None:
        self.app = app
        self.tracker = tracker

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] == "http" and scope["method"] == "GET":
            path = scope["path"]
            if PAGE_PATH.fullmatch(path):
                email = Headers(scope=scope).get("x-forwarded-email")
                if email:
                    try:
                        self.tracker.track_app_view(user_email=email, app_path=path)
                    except Exception as e:  # tracking must never affect a request
                        logger.warning("Usage tracking failed: %s", e)
        await self.app(scope, receive, send)


def add_usage_tracking(app) -> None:
    """Add UsageTrackingMiddleware to ``app`` when running as a Databricks App."""
    if os.environ.get("DBDEMOS_TRACKER_DISABLED") == "1":
        return
    workspace_id = os.environ.get("DATABRICKS_WORKSPACE_ID")
    if not workspace_id:
        return
    try:
        from dbdemos_tracker import Tracker

        tracker = Tracker(org_id=workspace_id, demo_name=DEMO_NAME)
    except Exception as e:  # a missing or broken tracker must not stop the app
        logger.warning("Usage tracking disabled: %s", e)
        return
    app.add_middleware(UsageTrackingMiddleware, tracker=tracker)
