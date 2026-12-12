"""
Preview-only fault switch, for live failure tests on factory preview slots.

LAKERCM_PREVIEW_FAULT makes the agent fail on purpose, so a test can show
what a real failure looks like on a deployed app, then recover by redeploying
without it:

  checkpointer_init  Every Lakebase checkpointer init attempt fails, sync and
                     async. The agent still serves, on its MemorySaver, and
                     /health reads degraded with conversation_durability
                     ephemeral / checkpointer_init_failed after the startup
                     retry's 3 attempts (about 7s). This is the state a broken
                     grant, role or endpoint gives.
  startup            The startup hook raises before Uvicorn serves anything,
                     so the process exits non-zero and the app never reaches
                     RUNNING.

Honored only on a preview slot's agent app: the DATABRICKS_APP_NAME that the
Databricks Apps platform injects must match ^lakercm-agent-pv[1-3]$. Anywhere
else (dev, prod, a local run, a test) the switch is ignored, whatever its
value, and one WARNING says so. Unset, empty or "none" is off everywhere, and
an unknown value is ignored the same way. The bundle never sets
DATABRICKS_APP_NAME (tests/test_preview_fault.py checks agent_app.yml), so a
dev or prod app cannot pass the gate.

The deploy sets the variable through the apps bundle's agent_preview_fault
variable, default "none" (the Apps deployment API rejects an empty env value);
only scripts/factory_preview.sh overrides it, and only for a pvN slot.
"""

from __future__ import annotations

import logging
import os
import re
from typing import Mapping, Optional

logger = logging.getLogger(__name__)

ENV_FAULT = "LAKERCM_PREVIEW_FAULT"
ENV_APP_NAME = "DATABRICKS_APP_NAME"

FAULT_CHECKPOINTER_INIT = "checkpointer_init"
FAULT_STARTUP = "startup"
FAULTS = frozenset({FAULT_CHECKPOINTER_INIT, FAULT_STARTUP})
# "none" is the bundle default: an app env var can't be empty.
FAULT_OFF = "none"

# The preview slots' agent apps, and nothing else. Anchored at both ends, so
# lakercm-agent-dev, lakercm-agent, lakercm-agent-pv1-dev or lakercm-agent-pv4
# never match.
PREVIEW_AGENT_APP_RE = re.compile(r"\Alakercm-agent-pv[1-3]\Z")

# One WARNING per distinct ignored setting, not one per /health probe.
_warned: set = set()


class PreviewFaultError(RuntimeError):
    """Raised by an injected preview fault. Its type name is what logs show."""


def _warn_once(key: tuple, msg: str, *args) -> None:
    if key in _warned:
        return
    _warned.add(key)
    logger.warning(msg, *args)


def active_fault(environ: Optional[Mapping[str, str]] = None) -> Optional[str]:
    """The injected fault in force in this process, or None.

    None unless LAKERCM_PREVIEW_FAULT names a known fault AND this is a preview
    slot's agent app. Reads the environment on every call (no I/O otherwise),
    so /health reports what the hooks see.
    """
    env = os.environ if environ is None else environ
    raw = (env.get(ENV_FAULT) or "").strip()
    if not raw or raw == FAULT_OFF:
        return None
    app_name = env.get(ENV_APP_NAME) or ""
    shown = raw[:40]
    if not PREVIEW_AGENT_APP_RE.match(app_name):
        _warn_once(
            ("not_preview", raw, app_name),
            "%s=%r ignored: honored only on a preview slot's agent app "
            "(lakercm-agent-pv1..pv3), and %s is %r",
            ENV_FAULT,
            shown,
            ENV_APP_NAME,
            app_name[:60] or None,
        )
        return None
    if raw not in FAULTS:
        _warn_once(
            ("unknown", raw, app_name),
            "%s=%r ignored: not one of %s",
            ENV_FAULT,
            shown,
            ", ".join(sorted(FAULTS)),
        )
        return None
    return raw


def checkpointer_init_faulted() -> bool:
    """Whether checkpointer init must fail on purpose (preview slots only)."""
    fault = active_fault()
    if fault == FAULT_CHECKPOINTER_INIT:
        _warn_once(
            ("active", fault),
            "Preview fault %s=%s is on: Lakebase checkpointer init will fail",
            ENV_FAULT,
            fault,
        )
        return True
    return False


def raise_if_startup_fault() -> None:
    """Fail the agent's startup on purpose (preview slots only).

    For a FastAPI startup hook: Starlette reports lifespan.startup.failed,
    Uvicorn logs "Application startup failed. Exiting." and exits non-zero
    before it serves a request.
    """
    if active_fault() == FAULT_STARTUP:
        logger.error(
            "Preview fault %s=%s is on: failing the agent's startup on purpose",
            ENV_FAULT,
            FAULT_STARTUP,
        )
        raise PreviewFaultError(f"{ENV_FAULT}={FAULT_STARTUP}")
