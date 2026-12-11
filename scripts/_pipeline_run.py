"""Find a Lakeflow pipeline by name and run one update of it.

Shared by create_semantic_layer.py (the deploy's post-step, which keeps its
names _find_pipeline_id and _run_pipeline_update and their sys.exit behavior)
and run_pipeline_by_name.py (the generator job's ehr_refresh task).

Pipelines are found by NAME at run time rather than by a bundle `lookup:`:
CD's pre-check validates the jobs bundle before the pipelines bundle has
created a new pipeline, so a lookup would fail the first deploy of every
environment.

find_pipeline follows create_denials_rca_layer.py's rule: list by
name prefix, keep exact name matches, check the catalog and schema the
pipeline writes to when asked, and fail closed naming every candidate.
"""

from __future__ import annotations

import sys
import time

POLL_SECONDS = 10
TERMINAL_STATES = ("COMPLETED", "FAILED", "CANCELED")


class PipelineRunError(RuntimeError):
    """A pipeline couldn't be found, or its update didn't complete."""


def _spec_schema(spec) -> str | None:
    return getattr(spec, "schema", None) or getattr(spec, "target", None)


def find_pipeline(
    w,
    name: str,
    *,
    catalog: str | None = None,
    schema: str | None = None,
    prefix: bool = False,
) -> str:
    """The id of the one pipeline named exactly `name` (and, when given,
    writing to catalog.schema). None or more than one raises, naming every
    pipeline whose name starts with `name`.

    prefix=True matches any name that STARTS with `name` (ehr_bootstrap's
    deploy step gets no target, so it can't build the exact name); give it
    catalog and schema so only the environment's own pipeline matches."""
    candidates = []
    for info in w.pipelines.list_pipelines(filter=f"name LIKE '{name}%'"):
        pname = info.name or ""
        if not pname.startswith(name):
            continue
        cat = sch = None
        if catalog is not None or schema is not None:
            spec = w.pipelines.get(info.pipeline_id).spec
            cat, sch = getattr(spec, "catalog", None), _spec_schema(spec)
        candidates.append((info.pipeline_id, pname, cat, sch))
    matches = [
        c
        for c in candidates
        if (prefix or c[1] == name)
        and (catalog is None or c[2] == catalog)
        and (schema is None or c[3] == schema)
    ]
    if len(matches) != 1:
        where = f" writing to {catalog}.{schema}" if catalog or schema else ""
        listed = (
            "; ".join(
                f"{n} ({i})" + (f" -> {c}.{s}" if catalog or schema else "")
                for i, n, c, s in candidates
            )
            or "none"
        )
        named = "whose name starts with" if prefix else "named"
        raise PipelineRunError(
            f"expected exactly one pipeline {named} {name!r}{where}, found "
            f"{len(matches)}. Candidates: {listed}. The pipelines bundle deploys it."
        )
    return matches[0][0]


def update_state(w, pipeline_id: str, update_id: str) -> str:
    state = w.pipelines.get_update(pipeline_id, update_id).update.state
    return str(getattr(state, "value", state))


def wait_for_update(
    w,
    pipeline_id: str,
    update_id: str,
    *,
    name: str,
    deadline: float,
    timeout_s: int,
) -> str:
    """Poll until the update ends; return COMPLETED, FAILED or CANCELED.

    `deadline` is a time.monotonic() value shared by the whole run, and
    `timeout_s` the run's whole budget, named in the timeout error."""
    while True:
        state = update_state(w, pipeline_id, update_id)
        if state in TERMINAL_STATES:
            return state
        if time.monotonic() >= deadline:
            raise PipelineRunError(
                f"{name} update {update_id} timed out after {timeout_s} s ({state})"
            )
        time.sleep(min(POLL_SECONDS, max(0.0, deadline - time.monotonic())))


def _in_flight_update(w, pipeline_id: str) -> str | None:
    latest = (w.pipelines.get(pipeline_id).latest_updates or [None])[0]
    return latest.update_id if latest else None


def _is_conflict(e: Exception) -> bool:
    return "already" in str(e).lower() or "409" in str(e)


def run_fresh_update(
    w, pipeline_id: str, *, name: str, timeout_s: int, hint: str = ""
) -> str:
    """Run one update that STARTS NOW and wait for it to complete.

    An update already running started before this caller's input landed (the
    generator's new files), so it may not include it. That one is waited out,
    whatever its outcome, and then a new update starts; a second refusal gives
    up. The verdict is this caller's own update: FAILED or CANCELED raises
    with `hint`. One `timeout_s` covers the whole run, both waits included.
    Returns the update id.
    """
    deadline = time.monotonic() + timeout_s
    waited = None
    try:
        update_id = w.pipelines.start_update(pipeline_id).update_id
    except Exception as e:  # noqa: BLE001 - the SDK raises a generic error on 409
        if not _is_conflict(e):
            raise
        waited = _in_flight_update(w, pipeline_id)
        if not waited:
            raise PipelineRunError(
                f"{name} refused a new update and has no update to wait on: {e}"
            ) from e
        print(f"  {name}: update {waited} already running; waiting for it to end")
        state = wait_for_update(
            w, pipeline_id, waited, name=name, deadline=deadline, timeout_s=timeout_s
        )
        print(f"  {name}: update {waited} ended {state} (not ours)")
        if time.monotonic() >= deadline:
            raise PipelineRunError(
                f"{name} timed out after {timeout_s} s waiting on update {waited}; "
                "not starting another"
            ) from None
        try:
            update_id = w.pipelines.start_update(pipeline_id).update_id
        except Exception as e2:  # noqa: BLE001
            if not _is_conflict(e2):
                raise
            raise PipelineRunError(
                f"{name} still had an update running after waiting on {waited}; "
                f"not starting another: {e2}"
            ) from e2
    if waited:
        print(f"  {name}: waited on {waited}, started {update_id}")
    else:
        print(f"  {name}: started {update_id}")
    state = wait_for_update(
        w, pipeline_id, update_id, name=name, deadline=deadline, timeout_s=timeout_s
    )
    if state != "COMPLETED":
        raise PipelineRunError(
            f"{name} update {update_id} ended {state}.{(' ' + hint) if hint else ''}"
        )
    print(f"  {name}: update {update_id} COMPLETED")
    return update_id


# ---- create_semantic_layer.py's helpers, moved here unchanged ----------------
def find_pipeline_id(w, name: str) -> str:
    for p in w.pipelines.list_pipelines(filter=f"name LIKE '{name}'"):
        if (p.name or "") == name:
            return p.pipeline_id or ""
    sys.exit(f"error: pipeline {name!r} not found — deploy the pipelines bundle first")


def run_pipeline_update(
    w,
    pipeline_id: str,
    timeout_s: int = 900,
    label: str = "pipeline",
    refresh_selection: list[str] | None = None,
) -> None:
    """Trigger one update (or latch onto the in-flight one — the 5-min cron
    may already be running it) and wait for completion.

    `label` names WHICH pipeline, so a failure message points at the right one:
    this is called for both the documents and analytics pipelines, whose failure
    modes are entirely different. `refresh_selection` limits the update to
    those tables (None refreshes the whole pipeline).
    """
    update_id = None
    try:
        update_id = w.pipelines.start_update(
            pipeline_id, refresh_selection=refresh_selection
        ).update_id
        print(f"  started update {update_id}")
    except Exception as e:
        if "already" not in str(e).lower() and "409" not in str(e):
            raise
        latest = (w.pipelines.get(pipeline_id).latest_updates or [None])[0]
        update_id = latest.update_id if latest else None
        print(f"  update already in flight — waiting on {update_id}")
    if not update_id:
        sys.exit("error: could not start or find a pipeline update")

    deadline = time.monotonic() + timeout_s
    while True:
        state = str(w.pipelines.get_update(pipeline_id, update_id).update.state.value)
        if state == "COMPLETED":
            print("  update COMPLETED")
            return
        if state in ("FAILED", "CANCELED"):
            # Hints are per-pipeline: the Lakebase CDC advice only applies to the
            # analytics pipeline, and attributing a documents-pipeline failure to
            # it sends whoever is debugging in the wrong direction.
            if label == "analytics":
                hint = (
                    " If the failure is a missing lb_*_history table, the "
                    "Lakebase change data feed is not streaming it: run "
                    "scripts/create_reverse_cdf.py."
                )
            elif label == "documents":
                hint = (
                    " Common causes: the code-set reference tables are missing "
                    "(run scripts/seed_reference_data.py — the reference_data "
                    "bundle deploys before pipelines), or an ai_parse_document / "
                    "ai_extract error on an input document."
                )
            else:
                hint = ""
            sys.exit(f"error: {label} pipeline update {update_id} ended {state}.{hint}")
        if time.monotonic() > deadline:
            sys.exit(f"error: pipeline update {update_id} timed out ({state})")
        time.sleep(10)
