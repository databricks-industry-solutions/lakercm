"""Register (or stop) LakeRCM's scheduled scorers on one experiment.

Run as a one-time serverless job by scripts/_deploy_lib.Runner.register_trace_scorers,
next to an uploaded copy of eval/scorer_set.py, from the deploying commit:

    register_monitor.py --module-dir DIR --experiment-id ID
        [--names a,b] [--sample-rate R] [--stop-on LEGACY_ID] [--stop]

Register (the default): every production_schedule() scorer, or only --names, is
registered and started on ID, or updated in place if it's already there, at
its scheduled rate or --sample-rate. Only when every one of them succeeds are
the same names stopped on --stop-on (the experiment they ran on before). With
--stop: the names are stopped on ID instead (a slot's proof ends).

Definitions: update() changes only the sampling of a name that is
already there, never its definition (mlflow 3.18 DatabricksStore
.update_registered_scorer). So an existing name whose stored definition
differs from scorer_set's is first registered again: register() upserts by
name and keeps the stored sample_rate, filter_string and scorer_version. Then
update() runs as before. The same definition means no register call. Each
name gets one line, "definition updated: <name>" or "definition unchanged:
<name>". An updated one is read back with get_scorer (and its pinned
scorer_version, if any): a server that kept the old definition fails the run.
No delete and no rename.

Retire: every registration (not --stop) also stops each name in
RETIRED_SCORERS on ID. Registering never stops a name that has left
production_schedule(), so a dropped scorer kept running on the experiment it
was registered on. Only those names are stopped, never "whatever isn't in the
schedule", and never on --stop-on's experiment.

The scorers' monitoring job runs as whoever registered them first, so the run's
identity is printed and returned: the caller checks it. One line per scorer
(name, rate, registered / updated / stopped / already stopped / not registered
/ failed; a retired name's line ends "retired"), then
one RESULT line of JSON the caller reads back from the run's output. Exit 1 if
anything failed.

Imports only mlflow, the Databricks SDK (an mlflow[databricks] dependency) and
scorer_set. The run's environment is the agent's mlflow and databricks-agents
pins: mlflow's Databricks scorer store imports databricks.agents itself.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys

RESULT_PREFIX = "LAKERCM_MONITOR_RESULT "

# Serialization metadata, not the definition: an mlflow pin bump alone must not
# re-register every scorer.
NOT_DEFINITION = ("mlflow_version", "serialization_version")

# Fields mlflow 3.18 declares as sets (the builtins' required_columns). The
# dump lists them in set iteration order, which two equal scorers needn't
# share, so they are compared sorted.
SET_FIELDS = ("required_columns",)

# Names that left production_schedule() after CD registered them on the traces
# experiments (dev, staging, prod). Every registration stops each one by name
# . Never add a name that is still scheduled: run() refuses that.
RETIRED_SCORERS = (
    # The built-in Correctness needs expected_facts or expected_response, and
    # live traces carry neither, so it errored on every sampled turn
    # (CUSTOM_METRIC_ERROR, value NULL). Eval keeps its own wrapped copy
    # (eval_scorers.correctness_when_referenced).
    "correctness",
)


def _args(argv):
    ap = argparse.ArgumentParser()
    ap.add_argument("--module-dir", default="")
    ap.add_argument("--experiment-id", required=True)
    ap.add_argument("--names", default="")
    ap.add_argument("--sample-rate", type=float, default=None)
    ap.add_argument("--stop-on", default="")
    ap.add_argument("--stop", action="store_true")
    return ap.parse_args(argv)


def _identity() -> str:
    from databricks.sdk import WorkspaceClient

    return WorkspaceClient().current_user.me().user_name or ""


def _schedule(production_schedule, names: list[str]):
    schedule = production_schedule()
    if not names:
        return schedule
    by_name = {s.name: (s, rate) for s, rate in schedule}
    unknown = [n for n in names if n not in by_name]
    if unknown:
        raise SystemExit(f"not in production_schedule(): {', '.join(unknown)}")
    return [by_name[n] for n in names]


def _stop(mlflow, experiment_id: str, names: list[str], lines: list, failed: list):
    existing = {
        s.name: s
        for s in mlflow.genai.scorers.list_scorers(experiment_id=experiment_id)
    }
    for name in names:
        if name not in existing:
            lines.append({"name": name, "rate": 0.0, "action": "not registered"})
            continue
        try:
            existing[name].stop(experiment_id=experiment_id)
            lines.append({"name": name, "rate": 0.0, "action": "stopped"})
        except Exception as e:  # noqa: BLE001 - reported, then exit 1
            failed.append(f"stop {name} on {experiment_id}: {type(e).__name__}: {e}")
            lines.append({"name": name, "rate": 0.0, "action": "failed"})


def _sets_sorted(value):
    if isinstance(value, dict):
        return {
            k: (
                sorted(v)
                if k in SET_FIELDS and isinstance(v, (list, set, tuple))
                else _sets_sorted(v)
            )
            for k, v in value.items()
        }
    if isinstance(value, list):
        return [_sets_sorted(v) for v in value]
    return value


def _definition(scorer) -> str:
    """The scorer's serialized definition, in the form compared with the stored one."""
    dump = {k: v for k, v in scorer.model_dump().items() if k not in NOT_DEFINITION}
    return json.dumps(_sets_sorted(dump), sort_keys=True, default=str)


def _digest(definition: str) -> str:
    return hashlib.sha256(definition.encode()).hexdigest()[:12]


def _read_back(mlflow, experiment_id: str, name: str, want: str):
    """What the server holds for `name` after a definition update.

    Returns (fields for the RESULT row, a problem or None). The current config
    must carry the new definition, and so must the scorer_version it pins, if
    it pins one: register() keeps the stored version number.
    """
    get_scorer = mlflow.genai.scorers.get_scorer
    current = get_scorer(name=name, experiment_id=experiment_id)
    version = getattr(current, "scorer_version", None)
    seen = {
        "sample_rate": getattr(current, "sample_rate", None),
        "filter_string": getattr(current, "filter_string", None),
        "scorer_version": version,
        "definition": _digest(_definition(current)),
    }
    if _definition(current) != want:
        return seen, (
            f"definition not taken: {name} (the server still has "
            f"{seen['definition']}, scorer_set has {_digest(want)})"
        )
    if version is not None:
        pinned = get_scorer(name=name, experiment_id=experiment_id, version=version)
        if _definition(pinned) != want:
            return seen, (
                f"definition not taken: {name} (scorer_version {version} still "
                f"has {_digest(_definition(pinned))})"
            )
    return seen, None


def _not_found(e: Exception) -> bool:
    return type(e).__name__ in ("NotFound", "ResourceDoesNotExist") or (
        getattr(e, "error_code", None) == "RESOURCE_DOES_NOT_EXIST"
    )


def _retire(existing: dict, experiment_id: str, lines: list, failed: list):
    """Stop each RETIRED_SCORERS name on `experiment_id`, and nothing else.

    Not registered, already stopped (rate 0) or gone by the time stop() runs
    (NotFound) are fine. Any other error fails the run, as --stop-on does.
    """
    for name in RETIRED_SCORERS:
        registered = existing.get(name)
        if registered is None:
            lines.append({"name": name, "rate": 0.0, "action": "not registered"})
            continue
        if getattr(registered, "sample_rate", None) == 0:
            lines.append({"name": name, "rate": 0.0, "action": "already stopped"})
            continue
        try:
            registered.stop(experiment_id=experiment_id)
            action = "stopped"
        except Exception as e:  # noqa: BLE001 - reported, then exit 1
            if _not_found(e):
                action = "not registered"
            else:
                failed.append(
                    f"retire {name} on {experiment_id}: {type(e).__name__}: {e}"
                )
                action = "failed"
        lines.append({"name": name, "rate": 0.0, "action": action})


def run(argv=None, *, identity=_identity) -> dict:
    a = _args(argv)
    here = a.module_dir or os.path.dirname(os.path.abspath(__file__))
    if here not in sys.path:
        sys.path.insert(0, here)
    import mlflow
    from mlflow.genai.scorers import ScorerSamplingConfig
    from scorer_set import production_schedule

    mlflow.set_tracking_uri("databricks")
    still_scheduled = sorted(
        set(RETIRED_SCORERS) & {s.name for s, _ in production_schedule()}
    )
    if still_scheduled:
        raise SystemExit(
            f"retired but still in production_schedule(): {', '.join(still_scheduled)}"
        )
    names = [n for n in a.names.split(",") if n]
    schedule = _schedule(production_schedule, names)
    names = [s.name for s, _ in schedule]
    result = {
        "identity": identity(),
        "experiment_id": a.experiment_id,
        "registered_on": [] if a.stop else names,
        "stop_on": a.experiment_id if a.stop else a.stop_on,
        "scorers": [],
        "stopped": [],
        "retired": [],
        "failed": [],
    }
    if a.stop:
        _stop(mlflow, a.experiment_id, names, result["stopped"], result["failed"])
        return result
    existing = {
        s.name: s
        for s in mlflow.genai.scorers.list_scorers(experiment_id=a.experiment_id)
    }
    for scorer_obj, rate in schedule:
        rate = a.sample_rate if a.sample_rate is not None else rate
        config = ScorerSamplingConfig(sample_rate=rate)
        name = scorer_obj.name
        row = {"name": name, "rate": rate}
        definition = "unknown"  # what a failure before the compare leaves
        try:
            if name in existing:
                want = _definition(scorer_obj)
                definition = "unchanged"
                if _definition(existing[name]) != want:
                    # update() alone would keep the stored definition.
                    scorer_obj.register(experiment_id=a.experiment_id)
                    definition = "updated"
                existing[name].update(
                    experiment_id=a.experiment_id, sampling_config=config
                )
                action = "updated"
                if definition == "updated":
                    row["read_back"], problem = _read_back(
                        mlflow, a.experiment_id, name, want
                    )
                    if problem:
                        result["failed"].append(problem)
                        definition = "not taken"
            else:
                registered = scorer_obj.register(experiment_id=a.experiment_id)
                definition = "new"
                registered.start(experiment_id=a.experiment_id, sampling_config=config)
                action = "registered"
        except Exception as e:  # noqa: BLE001 - reported, then exit 1
            result["failed"].append(f"register {name}: {type(e).__name__}: {e}")
            action = "failed"
        row.update(action=action, definition=definition)
        result["scorers"].append(row)
    # A retired name is stopped whether or not the others registered: it is
    # never coming back, so nothing waits on it.
    _retire(existing, a.experiment_id, result["retired"], result["failed"])
    # The old experiment's scorers stop only once every new one runs.
    if a.stop_on and not result["failed"]:
        _stop(mlflow, a.stop_on, names, result["stopped"], result["failed"])
    return result


def definition_lines(result: dict) -> list[str]:
    """One "definition <state>: <name>" line per registered scorer, plus a
    read-back line for each one whose definition was updated.

    scripts/_deploy_lib.run_scorer_monitor prints the same lines from the
    RESULT JSON into the CD log, so keep the two in step.
    """
    lines = []
    for row in result.get("scorers", []):
        if "definition" not in row:
            continue
        lines.append(f"  definition {row['definition']}: {row['name']}")
        seen = row.get("read_back")
        if seen:
            lines.append(
                f"  read back {row['name']}: rate={seen['sample_rate']} "
                f"filter={seen['filter_string']} version={seen['scorer_version']} "
                f"definition={seen['definition']}"
            )
    return lines


def main(argv=None) -> int:
    result = run(argv)
    print(f"identity: {result['identity']}", flush=True)
    for where, rows in (
        (result["experiment_id"], result["scorers"]),
        (result["stop_on"], result["stopped"]),
    ):
        for row in rows:
            print(f"  {row['name']} rate={row['rate']} {row['action']} ({where})")
    for line in definition_lines(result):
        print(line)
    for row in result.get("retired", []):
        print(
            f"  {row['name']} rate={row['rate']} {row['action']} "
            f"({result['experiment_id']}, retired)"
        )
    for problem in result["failed"]:
        print(f"  FAILED {problem}")
    print(RESULT_PREFIX + json.dumps(result, sort_keys=True), flush=True)
    return 1 if result["failed"] else 0


if __name__ == "__main__":
    # Raise only on failure: a serverless Python task runs under IPython, where
    # even SystemExit(0) fails the task (pv3, 02:4xZ: every scorer updated, the
    # run still ended INTERNAL_ERROR with "SystemExit: 0").
    if main():
        raise SystemExit(1)
