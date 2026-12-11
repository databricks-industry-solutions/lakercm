"""
Preview-only warehouse fault switch, for the live proof of the statement
deadline on a factory preview slot.

The reviewer's own statements finish in under 3 s, so the deadline in
services/warehouse.run_statement (INTERACTIVE_DEADLINE_S) can't be seen on a
deployed app without a statement that runs longer. With
LAKERCM_PREVIEW_WAREHOUSE_FAULT=slow, one analytics statement, the one behind
GET /api/analytics/processing-metrics, is swapped for SLOW_STATEMENT: a fixed
read-only SELECT over 10^12 generated rows,
which takes no user input and reads no table. The route then answers 504
"Warehouse query timed out" at the deadline, and system.query.history shows
the statement CANCELED with the app's query tags. Nothing else changes: every
other statement, route and deadline is as it is with the switch off.

Honored only on a preview slot's reviewer app: the DATABRICKS_APP_NAME that
the Databricks Apps platform injects must match ^lakercm-pv[1-3]$. Anywhere
else (dev, staging, prod, a local run, a test) the switch is ignored, whatever
its value, and one WARNING says so. Unset, empty or "none" is off everywhere,
and an unknown value is ignored with a WARNING too. The bundle never sets
DATABRICKS_APP_NAME (tests/test_preview_warehouse_fault.py checks app.yml and
app.yaml), so a dev, staging or prod app cannot pass the gate.

The deploy sets the variable through the apps bundle's reviewer_preview_fault
variable, default "none" (the Apps deployment API rejects an empty env value).
Only scripts/factory_preview.py overrides it, for one pvN deploy, from the
gitignored build/factory_preview/<slot>.warehouse-fault file.
"""

from __future__ import annotations

import logging
import os
import re
from typing import Mapping, Optional

logger = logging.getLogger(__name__)

ENV_FAULT = "LAKERCM_PREVIEW_WAREHOUSE_FAULT"
ENV_APP_NAME = "DATABRICKS_APP_NAME"

FAULT_SLOW = "slow"
FAULTS = frozenset({FAULT_SLOW})
# "none" is the bundle default: an app env var can't be empty.
FAULT_OFF = "none"

# The preview slots' reviewer apps, and nothing else. Anchored at both ends, so
# lakercm, lakercm-dev, lakercm-staging, lakercm-pv1-dev, lakercm-pv4 or the
# agent's lakercm-agent-pv1 never match.
PREVIEW_REVIEWER_APP_RE = re.compile(r"\Alakercm-pv[1-3]\Z")

# This statement generates 10^12 rows, so it can't finish
# inside any deadline here, on any warehouse size. Fixed text, no parameters.
SLOW_STATEMENT = (
    "SELECT sum(hash(a.id, b.id)) AS n "
    "FROM range(1000000) a CROSS JOIN range(1000000) b"
)

# One WARNING per distinct ignored setting, not one per request.
_warned: set = set()


def _warn_once(key: tuple, msg: str, *args) -> None:
    if key in _warned:
        return
    _warned.add(key)
    logger.warning(msg, *args)


def active_fault(environ: Optional[Mapping[str, str]] = None) -> Optional[str]:
    """The warehouse fault in force in this process, or None.

    None unless LAKERCM_PREVIEW_WAREHOUSE_FAULT names a known fault AND this is
    a preview slot's reviewer app. Reads the environment on every call (no I/O
    otherwise).
    """
    env = os.environ if environ is None else environ
    raw = (env.get(ENV_FAULT) or "").strip()
    if not raw or raw == FAULT_OFF:
        return None
    app_name = env.get(ENV_APP_NAME) or ""
    shown = raw[:40]
    if not PREVIEW_REVIEWER_APP_RE.match(app_name):
        _warn_once(
            ("not_preview", raw, app_name),
            "%s=%r ignored: honored only on a preview slot's reviewer app "
            "(lakercm-pv1..pv3), and %s is %r",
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


def processing_metrics_statement(query: str) -> str:
    """The statement /api/analytics/processing-metrics runs: `query`, or
    SLOW_STATEMENT while the slow fault is on (preview slots only)."""
    if active_fault() != FAULT_SLOW:
        return query
    _warn_once(
        ("active", FAULT_SLOW),
        "Preview fault %s=%s is on: /api/analytics/processing-metrics runs a "
        "statement that can't finish, so it answers 504 at the deadline",
        ENV_FAULT,
        FAULT_SLOW,
    )
    return SLOW_STATEMENT
