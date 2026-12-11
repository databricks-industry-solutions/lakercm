"""Run one update of a Lakeflow pipeline found by name, and wait for it.

The generator job's ehr_refresh task runs it after
ehr_generate, so the EHR pipeline ingests the batch just written:

    python3 scripts/run_pipeline_by_name.py --name lakercm-ehr-pipeline-dev \\
        --catalog C --schema S --wait --timeout 1800

* The pipeline is found by NAME at run time (no bundle lookup:, see
  _pipeline_run.py), and must be the only one with that name writing to
  --catalog.--schema; otherwise it fails naming every candidate.
* An update already running is waited out, then a new one starts, because
  the running one may have started before the new files landed. The log says
  which path ran: "waited on <id>, started <id>" or "started <id>".
* The verdict is that new update: FAILED, CANCELED or the timeout fails the
  task (an exception, so the job marks it failed on any runner). One --timeout
  covers the whole run, both waits included. Without --wait it only starts
  the update.

It runs as the job's identity (the deployer that owns the pipeline).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# A spark_python_task may not put the script's folder on sys.path, and
# _pipeline_run.py sits next to this file.
_HERE = Path(globals().get("__file__") or sys.argv[0]).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

from _pipeline_run import (  # noqa: E402
    PipelineRunError,
    find_pipeline,
    run_fresh_update,
)

HINT = (
    "The update's event log names the failing flow. For the EHR pipeline: a "
    "malformed batch under ehr_input/fhir/ (bronze drops bad lines, so a failure "
    "is more often a silver cast), or the volume missing (the foundation bundle "
    "creates ehr_input)."
)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--name", required=True, help="the pipeline's exact name")
    ap.add_argument("--catalog", help="the catalog the pipeline writes to")
    ap.add_argument("--schema", help="the schema the pipeline writes to")
    ap.add_argument(
        "--wait", action="store_true", help="wait for the update to complete"
    )
    ap.add_argument(
        "--timeout", type=int, default=1800, help="seconds to wait (default 1800)"
    )
    args = ap.parse_args(argv)
    if bool(args.catalog) != bool(args.schema):
        ap.error("--catalog and --schema go together")
    if args.timeout < 1:
        ap.error("--timeout must be at least 1 second")
    return args


def main(argv: list[str] | None = None, w=None) -> int:
    args = parse_args(argv)
    if w is None:
        from databricks.sdk import WorkspaceClient

        w = WorkspaceClient()
    pipeline_id = find_pipeline(w, args.name, catalog=args.catalog, schema=args.schema)
    print(f"{args.name}: pipeline {pipeline_id}")
    if not args.wait:
        update_id = w.pipelines.start_update(pipeline_id).update_id
        print(f"  {args.name}: started update {update_id} (not waiting)")
        return 0
    run_fresh_update(w, pipeline_id, name=args.name, timeout_s=args.timeout, hint=HINT)
    return 0


if __name__ == "__main__":
    try:
        main()
    except PipelineRunError as e:
        print(f"error: {e}", file=sys.stderr)
        raise
