"""The pipelines bundle's layer:ehr_bootstrap post-step.

The EHR secure views (create_governance_layer.py, the governance_layer step
right after this one) can only be created over gold tables that exist. On a
cold environment (a new dev, staging or prod) the EHR pipeline has just been
created and never run, so this step:

* checks the gold_ehr_* tables (ehr_governance_sql.GOLD_EHR_TABLES: 12, including
  gold_ehr_encounter_context);
* all present: logs "ehr_bootstrap: all <n> gold_ehr tables exist; nothing to
  run" and starts nothing (every deploy after the first);
* any missing: runs ONE update of the EHR pipeline and waits for it (an
  update already running is waited out first, then ours starts; see
  _pipeline_run.run_fresh_update), with a 20-minute budget. FAILED, CANCELED
  or the timeout fails the deploy step. An empty ehr_input volume still gives
  empty tables, which is all governance needs. A warm environment that gains a
  new gold table (its first deploy) takes this branch once too.

The generic layer contract (_deploy_lib.Runner.run_layer_script) passes only
--catalog, --schema, --warehouse-name and --phi-group, never the target. So
the pipeline is found by its name PREFIX, lakercm-ehr-pipeline (dev's is
lakercm-ehr-pipeline-dev, staging's -staging, prod's the bare name), and must
be the only such pipeline writing to --catalog.--schema; anything else (none,
or two) fails closed naming every candidate.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

_HERE = Path(globals().get("__file__") or sys.argv[0]).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

from _pipeline_run import (  # noqa: E402
    PipelineRunError,
    find_pipeline,
    run_fresh_update,
)
from ehr_governance_sql import GOLD_EHR_TABLES  # noqa: E402

PIPELINE_PREFIX = "lakercm-ehr-pipeline"
TIMEOUT_S = 1200
HINT = (
    "The update's event log names the failing flow. A cold environment's first "
    "update reads an empty or new ehr_input volume; a gold failure is more often "
    "a missing ref_* code set (the reference_data bundle seeds them)."
)


def missing_gold_tables(w, catalog: str, schema: str) -> list[str]:
    return [
        t
        for t in GOLD_EHR_TABLES
        if not w.tables.exists(full_name=f"{catalog}.{schema}.{t}").table_exists
    ]


def bootstrap(
    w, catalog: str, schema: str, *, timeout_s: int = TIMEOUT_S
) -> str | None:
    """Run one EHR pipeline update if any gold table is missing.

    Returns the update id it ran, or None when there was nothing to run.
    """
    total = len(GOLD_EHR_TABLES)
    missing = missing_gold_tables(w, catalog, schema)
    if not missing:
        print(f"ehr_bootstrap: all {total} gold_ehr tables exist; nothing to run")
        return None
    pipeline_id = find_pipeline(
        w, PIPELINE_PREFIX, catalog=catalog, schema=schema, prefix=True
    )
    name = w.pipelines.get(pipeline_id).name or PIPELINE_PREFIX
    print(
        f"ehr_bootstrap: {len(missing)} of {total} gold_ehr tables missing "
        f"({', '.join(missing)}); running one update of {name} ({pipeline_id})"
    )
    update_id = run_fresh_update(
        w, pipeline_id, name=name, timeout_s=timeout_s, hint=HINT
    )
    print(f"ehr_bootstrap: update {update_id} COMPLETED")
    return update_id


def main(argv: list[str] | None = None, w=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--catalog", default=os.getenv("BUNDLE_VAR_catalog"))
    ap.add_argument(
        "--schema", default=os.getenv("BUNDLE_VAR_lakercm_schema", "lakercm")
    )
    # The layer contract's other two arguments; this step needs neither.
    ap.add_argument("--warehouse-name", default=None)
    ap.add_argument("--phi-group", default=None)
    ap.add_argument("--timeout", type=int, default=TIMEOUT_S)
    args = ap.parse_args(argv)
    if not args.catalog:
        print(
            "error: --catalog is required (or set BUNDLE_VAR_catalog)", file=sys.stderr
        )
        return 2
    if w is None:
        from databricks.sdk import WorkspaceClient

        w = WorkspaceClient()
    try:
        bootstrap(w, args.catalog, args.schema, timeout_s=args.timeout)
    except PipelineRunError as e:
        print(f"error: ehr_bootstrap: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
