"""eval/register_monitor.py, the serverless run that registers the scheduled scorers.

The deploy lib uploads it next to eval/scorer_set.py and runs it as a one-time
job (scripts/_deploy_lib.run_scorer_monitor). These pin what it does with a
fake schedule and fake registered scorers: register or update on the new
experiment at the scheduled rate, stop the same names on the old one only when
every one succeeded, --stop for a slot's proof, and a RESULT line the caller
reads back. Plus: both files import nothing the run's environment (just the
mlflow pin) lacks.
"""

from __future__ import annotations

import ast
import contextlib
import io
import json
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

_AGENT_APP = Path(__file__).resolve().parents[1]
if str(_AGENT_APP) not in sys.path:
    sys.path.insert(0, str(_AGENT_APP))

# Imported before any test patches sys.modules: patch.dict restores the dict as
# it was, and numpy can't be imported twice in one process.
import mlflow.genai.scorers  # noqa: E402, F401

from eval import register_monitor as M  # noqa: E402

NEW, OLD = "111", "222"


class NotFound(Exception):
    """Named like the SDK's: a scorer deleted between list and stop."""


class _Scorer:
    # (mlflow_version, serialization_version) a copy was serialized with.
    LOCAL_STAMP = ("3.18.0", 2)
    STORED_STAMP = ("3.17.0", 1)

    def __init__(
        self,
        name,
        calls,
        fail=(),
        sample_rate=None,
        guideline="v1",
        server=None,
        stamp=LOCAL_STAMP,
    ):
        self.name, self.calls, self.fail = name, calls, fail
        self.sample_rate = sample_rate
        self.guideline = guideline
        # {(experiment id, name): guideline}: what register() stored, for the
        # read-back. None = this fake ignores registrations.
        self.server = server
        self.filter_string = None
        self.scorer_version = None
        self.stamp = stamp

    def model_dump(self):
        # A stored copy always carries another mlflow_version and
        # serialization_version than the local one: they aren't the definition.
        return {
            "name": self.name,
            "guidelines": self.guideline,
            "mlflow_version": self.stamp[0],
            "serialization_version": self.stamp[1],
        }

    def _call(self, what, *args):
        self.calls.append((what, self.name, *args))
        if (what, self.name, "gone") in self.fail:
            raise NotFound(f"{self.name} does not exist")
        if (what, self.name) in self.fail:
            raise RuntimeError(f"{what} {self.name} refused")
        return self

    def register(self, *, experiment_id):
        registered = self._call("register", experiment_id)
        if self.server is not None:
            self.server[(experiment_id, self.name)] = self.guideline
        return registered

    def start(self, *, experiment_id, sampling_config):
        return self._call("start", experiment_id, sampling_config.sample_rate)

    def update(self, *, experiment_id, sampling_config):
        return self._call("update", experiment_id, sampling_config.sample_rate)

    def stop(self, *, experiment_id):
        return self._call("stop", experiment_id)


class RunTests(unittest.TestCase):
    SCHEDULE = (("safety", 1.0), ("relevance_to_query", 0.1), ("no_raw_text_leak", 1.0))

    def run_monitor(
        self,
        argv,
        *,
        existing=None,
        fail=(),
        local=None,
        stored=None,
        ignores_registers=False,
        pinned=None,
    ):
        """Run with a fake schedule; `existing` maps experiment id -> names
        there (or -> {name: registered sample rate}).

        Definitions: `local` maps a name to scorer_set's guideline and
        `stored` maps (experiment id, name) to the server's, both "v1" when
        absent. A fake server keeps what register() stores, unless
        `ignores_registers`. `pinned` maps (experiment id, name) to
        (scorer_version, that version's guideline).
        """
        self.calls = []
        existing = existing or {}
        local = local or {}
        self.server = dict(stored or {})
        pinned = pinned or {}
        sink = {} if ignores_registers else self.server
        schedule = [
            (_Scorer(n, self.calls, fail, guideline=local.get(n, "v1"), server=sink), r)
            for n, r in self.SCHEDULE
        ]
        fake_set = types.ModuleType("scorer_set")
        fake_set.production_schedule = lambda: schedule

        def stored_scorer(experiment_id, name, rate):
            s = _Scorer(
                name,
                self.calls,
                fail,
                rate,
                guideline=self.server.get((experiment_id, name), "v1"),
                stamp=_Scorer.STORED_STAMP,
            )
            if (experiment_id, name) in pinned:
                s.scorer_version = pinned[(experiment_id, name)][0]
            return s

        def list_scorers(*, experiment_id):
            there = existing.get(experiment_id, ())
            rates = there if isinstance(there, dict) else dict.fromkeys(there, 0.5)
            return [stored_scorer(experiment_id, n, r) for n, r in rates.items()]

        def get_scorer(*, name, experiment_id, version=None):
            self.calls.append(("get", name, experiment_id, version))
            there = existing.get(experiment_id, ())
            rate = there.get(name, 0.5) if isinstance(there, dict) else 0.5
            s = stored_scorer(experiment_id, name, rate)
            if version is not None:
                s.guideline = pinned[(experiment_id, name)][1]
            return s

        with (
            tempfile.TemporaryDirectory() as empty,
            mock.patch.dict(sys.modules, {"scorer_set": fake_set}),
            mock.patch("mlflow.set_tracking_uri"),
            mock.patch("mlflow.genai.scorers.list_scorers", side_effect=list_scorers),
            mock.patch("mlflow.genai.scorers.get_scorer", side_effect=get_scorer),
        ):
            return M.run(["--module-dir", empty, *argv], identity=lambda: "sp-1")

    def test_it_registers_every_scorer_at_its_rate_then_stops_them_on_the_old_one(self):
        result = self.run_monitor(
            ["--experiment-id", NEW, "--stop-on", OLD],
            existing={OLD: ("safety", "relevance_to_query")},
        )
        self.assertEqual(
            self.calls,
            [
                ("register", "safety", NEW),
                ("start", "safety", NEW, 1.0),
                ("register", "relevance_to_query", NEW),
                ("start", "relevance_to_query", NEW, 0.1),
                ("register", "no_raw_text_leak", NEW),
                ("start", "no_raw_text_leak", NEW, 1.0),
                ("stop", "safety", OLD),
                ("stop", "relevance_to_query", OLD),
            ],
        )
        self.assertEqual(
            [(r["name"], r["action"]) for r in result["stopped"]],
            [
                ("safety", "stopped"),
                ("relevance_to_query", "stopped"),
                ("no_raw_text_leak", "not registered"),
            ],
        )
        self.assertEqual(result["failed"], [])
        self.assertEqual(result["identity"], "sp-1")

    def test_a_scorer_already_there_is_updated_in_place(self):
        result = self.run_monitor(["--experiment-id", NEW], existing={NEW: ("safety",)})
        self.assertIn(("update", "safety", NEW, 1.0), self.calls)
        self.assertNotIn(("register", "safety", NEW), self.calls)
        self.assertEqual(
            result["scorers"][0],
            {
                "name": "safety",
                "rate": 1.0,
                "action": "updated",
                "definition": "unchanged",
            },
        )

    def test_one_failed_registration_stops_nothing_on_the_old_one(self):
        for fail in (("register", "relevance_to_query"), ("start", "no_raw_text_leak")):
            with self.subTest(fail=fail):
                result = self.run_monitor(
                    ["--experiment-id", NEW, "--stop-on", OLD],
                    existing={
                        OLD: ("safety", "relevance_to_query", "no_raw_text_leak")
                    },
                    fail=(fail,),
                )
                self.assertFalse([c for c in self.calls if c[0] == "stop"])
                self.assertEqual(result["stopped"], [])
                self.assertEqual(len(result["failed"]), 1)

    def test_a_failed_stop_on_the_old_one_is_a_failure(self):
        result = self.run_monitor(
            ["--experiment-id", NEW, "--stop-on", OLD],
            existing={OLD: ("safety",)},
            fail=(("stop", "safety"),),
        )
        self.assertEqual(len(result["failed"]), 1)
        self.assertIn("stop safety on 222", result["failed"][0])

    def test_names_and_a_rate_register_only_those_at_that_rate(self):
        result = self.run_monitor(
            [
                "--experiment-id",
                NEW,
                "--names",
                "no_raw_text_leak,safety",
                "--sample-rate",
                "1.0",
            ]
        )
        self.assertEqual(
            [(r["name"], r["rate"]) for r in result["scorers"]],
            [("no_raw_text_leak", 1.0), ("safety", 1.0)],
        )
        self.assertNotIn("relevance_to_query", [c[1] for c in self.calls])

    def test_stop_stops_the_names_on_the_experiment_and_registers_nothing(self):
        result = self.run_monitor(
            ["--experiment-id", NEW, "--names", "safety,relevance_to_query", "--stop"],
            existing={NEW: ("safety", "relevance_to_query")},
        )
        self.assertEqual(
            self.calls, [("stop", "safety", NEW), ("stop", "relevance_to_query", NEW)]
        )
        self.assertEqual(result["scorers"], [])
        self.assertEqual(result["stop_on"], NEW)

    def test_an_unknown_name_is_refused(self):
        with self.assertRaises(SystemExit):
            self.run_monitor(
                ["--experiment-id", NEW, "--names", "safety,no_such_scorer"]
            )

    def test_main_prints_one_line_per_scorer_and_a_result_line(self):
        out = io.StringIO()
        ran = self.run_monitor(
            ["--experiment-id", NEW], fail=(("register", "relevance_to_query"),)
        )
        with (
            mock.patch.object(M, "run", return_value=ran),
            contextlib.redirect_stdout(out),
        ):
            code = M.main(["--experiment-id", NEW])
        self.assertEqual(code, 1)
        lines = out.getvalue().splitlines()
        self.assertIn("identity: sp-1", lines)
        self.assertIn("  relevance_to_query rate=0.1 failed (111)", lines)
        (result_line,) = [ln for ln in lines if ln.startswith(M.RESULT_PREFIX)]
        result = json.loads(result_line[len(M.RESULT_PREFIX) :])
        self.assertEqual(
            [r["action"] for r in result["scorers"]],
            ["registered", "failed", "registered"],
        )


class DefinitionTests(unittest.TestCase):
    """Update() keeps the stored definition, so a changed one is
    registered again first (register() upserts by name in mlflow 3.18)."""

    run_monitor = RunTests.run_monitor
    SCHEDULE = RunTests.SCHEDULE

    def leak_calls(self):
        return [c for c in self.calls if c[1] == "no_raw_text_leak"]

    def test_a_changed_definition_is_registered_before_the_update(self):
        result = self.run_monitor(
            ["--experiment-id", NEW],
            existing={NEW: {"no_raw_text_leak": 1.0, "safety": 1.0}},
            local={"no_raw_text_leak": "v2"},
        )
        self.assertEqual(
            self.leak_calls(),
            [
                ("register", "no_raw_text_leak", NEW),
                ("update", "no_raw_text_leak", NEW, 1.0),
                ("get", "no_raw_text_leak", NEW, None),
            ],
        )
        self.assertEqual(self.server[(NEW, "no_raw_text_leak")], "v2")
        rows = {r["name"]: r for r in result["scorers"]}
        self.assertEqual(rows["no_raw_text_leak"]["definition"], "updated")
        self.assertEqual(rows["no_raw_text_leak"]["action"], "updated")
        self.assertEqual(rows["no_raw_text_leak"]["read_back"]["sample_rate"], 1.0)
        self.assertEqual(result["failed"], [])
        # Only the name just registered again is read back, not the
        # unchanged one (safety) or the new one (relevance_to_query).
        self.assertEqual(
            [c for c in self.calls if c[0] == "get"],
            [("get", "no_raw_text_leak", NEW, None)],
        )
        self.assertNotIn("read_back", rows["safety"])
        self.assertNotIn("read_back", rows["relevance_to_query"])

    def test_the_read_back_compares_the_definition_only(self):
        # The read-back uses the update decision's compare. The
        # server's copy carries another mlflow_version and serialization_version
        # than scorer_set's, and the run still passes. Counting those two would
        # fail every name registered again as "not taken".
        self.assertNotEqual(_Scorer.LOCAL_STAMP, _Scorer.STORED_STAMP)
        args = {
            "existing": {NEW: ("no_raw_text_leak",)},
            "local": {"no_raw_text_leak": "v2"},
        }
        result = self.run_monitor(["--experiment-id", NEW], **args)
        self.assertEqual(result["failed"], [])
        self.assertEqual(result["scorers"][2]["definition"], "updated")
        with mock.patch.object(M, "NOT_DEFINITION", ()):
            result = self.run_monitor(["--experiment-id", NEW], **args)
        self.assertEqual(result["scorers"][2]["definition"], "not taken")

    def test_the_same_definition_is_never_registered_again(self):
        # The serialization metadata differs between the two copies on purpose.
        result = self.run_monitor(
            ["--experiment-id", NEW],
            existing={NEW: ("safety", "relevance_to_query", "no_raw_text_leak")},
        )
        self.assertFalse([c for c in self.calls if c[0] in ("register", "get")])
        self.assertEqual(
            [(r["name"], r["definition"]) for r in result["scorers"]],
            [
                ("safety", "unchanged"),
                ("relevance_to_query", "unchanged"),
                ("no_raw_text_leak", "unchanged"),
            ],
        )

    def test_a_different_mlflow_version_alone_is_unchanged(self):
        # Mlflow_version and serialization_version are stamped at
        # serialize time. A pin bump must not re-register every scorer.
        self.assertNotEqual(_Scorer.LOCAL_STAMP[0], _Scorer.STORED_STAMP[0])
        self.assertNotEqual(_Scorer.LOCAL_STAMP[1], _Scorer.STORED_STAMP[1])
        self.assertEqual(M.NOT_DEFINITION, ("mlflow_version", "serialization_version"))
        result = self.run_monitor(
            ["--experiment-id", NEW], existing={NEW: ("no_raw_text_leak",)}
        )
        self.assertNotIn(("register", "no_raw_text_leak", NEW), self.calls)
        self.assertEqual(result["scorers"][2]["definition"], "unchanged")

    def test_the_real_scorers_survive_the_round_trip_at_another_mlflow_version(self):
        # The real 3.18 objects: a stored copy (serialized JSON, read back the
        # way list_scorers does) at another mlflow_version compares equal, the
        # code scorer included (so a second deploy says "unchanged" and
        # the read-back passes). The Guidelines judge the traces experiments
        # hold today compares unequal to it (so the kind change is
        # "definition updated").
        import os

        from mlflow.genai.scorers import Guidelines, Scorer

        from eval.scorer_set import no_raw_text_leak, production_schedule

        def stored(s, **stamp):
            dump = {**s.model_dump(), **stamp}
            return Scorer.model_validate_json(json.dumps(dump))

        # @scorer copies deserialize outside Databricks only with this set.
        with mock.patch.dict(
            os.environ, {"MLFLOW_SERVER_ENABLE_CUSTOM_SCORERS": "true"}
        ):
            for s, _ in production_schedule():
                with self.subTest(scorer=s.name):
                    back = stored(s, mlflow_version="3.17.0")
                    self.assertEqual(M._definition(back), M._definition(s))
            # dev 3bec3c4's guideline: what CD registered on traces_dev.
            old = Guidelines(
                name="no_raw_text_leak",
                guidelines=(
                    "The response must NOT include raw OCR text dumps from documents, "
                    "raw SQL queries, database table or column names, internal tool "
                    "names, or verbatim stack traces. It should surface only "
                    "synthesized, user-readable information."
                ),
            )
            self.assertNotEqual(
                M._definition(stored(old)), M._definition(no_raw_text_leak)
            )
            back = stored(no_raw_text_leak, mlflow_version="3.17.0")
            self.assertEqual(M._definition(back), M._definition(no_raw_text_leak))
            self.assertTrue(no_raw_text_leak.model_dump().get("call_source"))

    def test_a_set_field_in_another_order_is_the_same_definition(self):
        # mlflow's builtins declare required_columns as a set, and the dump
        # lists it in set iteration order. Seen locally: retrieval_groundedness
        # dumped ["trace", "inputs"] on one copy and ["inputs", "trace"] on the
        # other, so the compare would re-register it and the read-back would
        # call it "not taken".
        class Dumped:
            def __init__(self, columns):
                self.columns = columns

            def model_dump(self):
                return {
                    "name": "retrieval_groundedness",
                    "builtin_scorer_pydantic_data": {"required_columns": self.columns},
                }

        self.assertEqual(M.SET_FIELDS, ("required_columns",))
        self.assertEqual(
            M._definition(Dumped(["trace", "inputs"])),
            M._definition(Dumped(["inputs", "trace"])),
        )
        self.assertNotEqual(
            M._definition(Dumped(["trace"])), M._definition(Dumped(["inputs", "trace"]))
        )

    def test_a_new_name_takes_todays_path(self):
        result = self.run_monitor(["--experiment-id", NEW], existing={NEW: ("safety",)})
        self.assertEqual(
            self.leak_calls(),
            [
                ("register", "no_raw_text_leak", NEW),
                ("start", "no_raw_text_leak", NEW, 1.0),
            ],
        )
        self.assertEqual(result["scorers"][2]["definition"], "new")
        self.assertNotIn("read_back", result["scorers"][2])

    def test_a_server_that_keeps_the_old_definition_fails_the_run(self):
        result = self.run_monitor(
            ["--experiment-id", NEW, "--stop-on", OLD],
            existing={NEW: ("no_raw_text_leak",), OLD: ("safety",)},
            local={"no_raw_text_leak": "v2"},
            ignores_registers=True,
        )
        row = result["scorers"][2]
        self.assertEqual(row["definition"], "not taken")
        (problem,) = result["failed"]
        self.assertTrue(problem.startswith("definition not taken: no_raw_text_leak"))
        # A failed run stops nothing on the old experiment.
        self.assertEqual(result["stopped"], [])

    def test_a_pinned_version_with_the_old_definition_fails_the_run(self):
        result = self.run_monitor(
            ["--experiment-id", NEW],
            existing={NEW: ("no_raw_text_leak",)},
            local={"no_raw_text_leak": "v2"},
            pinned={(NEW, "no_raw_text_leak"): (3, "v1")},
        )
        self.assertIn(("get", "no_raw_text_leak", NEW, 3), self.calls)
        (problem,) = result["failed"]
        self.assertIn("scorer_version 3 still has", problem)
        self.assertEqual(result["scorers"][2]["definition"], "not taken")

    def test_a_pinned_version_with_the_new_definition_passes(self):
        result = self.run_monitor(
            ["--experiment-id", NEW],
            existing={NEW: ("no_raw_text_leak",)},
            local={"no_raw_text_leak": "v2"},
            pinned={(NEW, "no_raw_text_leak"): (4, "v2")},
        )
        self.assertEqual(result["failed"], [])
        self.assertEqual(result["scorers"][2]["read_back"]["scorer_version"], 4)

    def test_a_failed_register_leaves_the_sampling_alone(self):
        result = self.run_monitor(
            ["--experiment-id", NEW],
            existing={NEW: ("no_raw_text_leak",)},
            local={"no_raw_text_leak": "v2"},
            fail=(("register", "no_raw_text_leak"),),
        )
        self.assertEqual(self.leak_calls(), [("register", "no_raw_text_leak", NEW)])
        self.assertEqual(result["scorers"][2]["action"], "failed")
        self.assertEqual(len(result["failed"]), 1)

    def test_no_delete_and_no_rename(self):
        source = (_AGENT_APP / "eval" / "register_monitor.py").read_text()
        calls = {
            ast.unparse(n.func).rsplit(".", 1)[-1]
            for n in ast.walk(ast.parse(source))
            if isinstance(n, ast.Call)
        }
        self.assertFalse(calls & {"delete_scorer", "delete"})
        tree = ast.parse(source)
        register_calls = [
            n
            for n in ast.walk(tree)
            if isinstance(n, ast.Call) and ast.unparse(n.func).endswith(".register")
        ]
        self.assertTrue(register_calls)
        for call in register_calls:
            self.assertEqual([k.arg for k in call.keywords], ["experiment_id"])

    def test_main_prints_one_definition_line_per_scorer(self):
        ran = self.run_monitor(
            ["--experiment-id", NEW],
            existing={NEW: {"safety": 1.0, "no_raw_text_leak": 1.0}},
            local={"no_raw_text_leak": "v2"},
        )
        out = io.StringIO()
        with (
            mock.patch.object(M, "run", return_value=ran),
            contextlib.redirect_stdout(out),
        ):
            self.assertEqual(M.main(["--experiment-id", NEW]), 0)
        lines = [ln for ln in out.getvalue().splitlines() if "definition" in ln]
        self.assertEqual(
            lines[:3],
            [
                "  definition unchanged: safety",
                "  definition new: relevance_to_query",
                "  definition updated: no_raw_text_leak",
            ],
        )
        self.assertTrue(
            lines[3].startswith(
                "  read back no_raw_text_leak: rate=1.0 filter=None version=None "
                "definition="
            ),
            lines[3],
        )


class RetireTests(unittest.TestCase):
    """Every registration stops RETIRED_SCORERS on the experiment.

    Registering never stopped a name that left production_schedule(), so
    correctness, dropped from it, kept running on traces_dev/staging/prod.
    """

    run_monitor = RunTests.run_monitor
    SCHEDULE = RunTests.SCHEDULE

    def stops(self):
        return [c for c in self.calls if c[0] == "stop"]

    def test_the_retired_names_are_correctness_and_it_left_the_schedule(self):
        from eval.scorer_set import production_schedule

        scheduled = {s.name for s, _ in production_schedule()}
        self.assertEqual(M.RETIRED_SCORERS, ("correctness",))
        self.assertNotIn("correctness", scheduled)
        self.assertEqual(set(M.RETIRED_SCORERS) & scheduled, set())
        # The 5 names the alerts read are all still scheduled.
        for name in (
            "safety",
            "retrieval_groundedness",
            "policy_citations_grounded",
            "no_scaffolding_leak",
            "no_raw_text_leak",
        ):
            self.assertIn(name, scheduled)

    def test_a_full_registration_stops_exactly_the_retired_names(self):
        result = self.run_monitor(
            ["--experiment-id", NEW, "--stop-on", OLD],
            existing={
                NEW: {
                    "correctness": 0.1,
                    "safety": 1.0,
                    # Registered on the experiment, not ours, not retired.
                    "professional_tone": 0.1,
                    "someone_elses_judge": 0.5,
                },
                # The legacy experiment: --stop-on stops the scheduled names
                # there; the retire step never reaches it.
                OLD: ("safety", "correctness"),
            },
        )
        self.assertEqual(
            self.stops(), [("stop", "correctness", NEW), ("stop", "safety", OLD)]
        )
        self.assertEqual(
            result["retired"],
            [{"name": "correctness", "rate": 0.0, "action": "stopped"}],
        )
        self.assertEqual(result["failed"], [])

    def test_not_registered_already_stopped_or_gone_are_fine(self):
        gone = (("stop", "correctness", "gone"),)
        cases = {
            # label: (existing, fail, expected stop calls, expected action)
            "others only": ({NEW: ("safety",)}, (), [], "not registered"),
            "empty experiment": ({}, (), [], "not registered"),
            "rate 0": ({NEW: {"correctness": 0.0}}, (), [], "already stopped"),
            "gone by stop()": (
                {NEW: ("correctness",)},
                gone,
                [("stop", "correctness", NEW)],
                "not registered",
            ),
        }
        for label, (existing, fail, stops, action) in cases.items():
            with self.subTest(label):
                result = self.run_monitor(
                    ["--experiment-id", NEW], existing=existing, fail=fail
                )
                self.assertEqual(self.stops(), stops)
                self.assertEqual([r["action"] for r in result["retired"]], [action])
                self.assertEqual(result["failed"], [])

    def test_a_failed_retire_fails_the_run(self):
        result = self.run_monitor(
            ["--experiment-id", NEW],
            existing={NEW: ("correctness",)},
            fail=(("stop", "correctness"),),
        )
        self.assertEqual(result["retired"][0]["action"], "failed")
        (problem,) = result["failed"]
        self.assertIn("retire correctness on 111: RuntimeError", problem)
        with mock.patch.object(M, "run", return_value=result):
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(M.main(["--experiment-id", NEW]), 1)

    def test_a_retire_runs_even_when_a_registration_failed(self):
        result = self.run_monitor(
            ["--experiment-id", NEW],
            existing={NEW: ("correctness",)},
            fail=(("register", "safety"),),
        )
        self.assertIn(("stop", "correctness", NEW), self.calls)
        self.assertEqual(result["retired"][0]["action"], "stopped")

    def test_a_names_registration_retires_too_but_a_stop_never_does(self):
        # A slot registers only the alert names (--names): it retires as CD
        # does, so the slot's proof runs the step live. Its teardown (--stop)
        # stops only the names it was given.
        result = self.run_monitor(
            ["--experiment-id", NEW, "--names", "safety", "--sample-rate", "1.0"],
            existing={NEW: ("correctness", "safety")},
        )
        self.assertEqual(self.stops(), [("stop", "correctness", NEW)])
        self.assertEqual(result["retired"][0]["action"], "stopped")
        for argv in (["--names", "safety", "--stop"], ["--stop"]):
            with self.subTest(argv=argv):
                result = self.run_monitor(
                    ["--experiment-id", NEW, *argv],
                    existing={NEW: ("correctness", "safety")},
                )
                self.assertNotIn(("stop", "correctness", NEW), self.calls)
                self.assertEqual(result["retired"], [])

    def test_a_retired_name_still_scheduled_is_refused_before_any_call(self):
        with mock.patch.object(M, "RETIRED_SCORERS", ("safety",)):
            with self.assertRaises(SystemExit) as stop:
                self.run_monitor(["--experiment-id", NEW], existing={NEW: ("safety",)})
        self.assertIn("safety", str(stop.exception))
        self.assertEqual(self.calls, [])

    def test_main_prints_one_line_per_retired_name(self):
        ran = self.run_monitor(
            ["--experiment-id", NEW], existing={NEW: ("correctness",)}
        )
        out = io.StringIO()
        with (
            mock.patch.object(M, "run", return_value=ran),
            contextlib.redirect_stdout(out),
        ):
            self.assertEqual(M.main(["--experiment-id", NEW]), 0)
        lines = out.getvalue().splitlines()
        self.assertIn("  correctness rate=0.0 stopped (111, retired)", lines)


class EntryPointTests(unittest.TestCase):
    """Serverless runs the file under IPython, where any SystemExit fails the task."""

    def test_only_a_failure_raises_and_success_never_calls_exit(self):
        tree = ast.parse((_AGENT_APP / "eval" / "register_monitor.py").read_text())
        (block,) = [
            n
            for n in tree.body
            if isinstance(n, ast.If) and ast.unparse(n.test) == "__name__ == '__main__'"
        ]
        self.assertEqual(
            [ast.unparse(s) for s in block.body],
            ["if main():\n    raise SystemExit(1)"],
        )
        calls = {ast.unparse(n.func) for n in ast.walk(tree) if isinstance(n, ast.Call)}
        self.assertFalse(calls & {"sys.exit", "exit", "quit", "os._exit"})


_FAKES = {
    # Just enough of mlflow and the SDK for the runner, so the real file runs
    # offline in its own process. --module-dir goes first on sys.path.
    "mlflow/__init__.py": "def set_tracking_uri(uri):\n    pass\n",
    "mlflow/genai/__init__.py": "",
    "mlflow/genai/scorers.py": (
        "class ScorerSamplingConfig:\n"
        "    def __init__(self, sample_rate):\n"
        "        self.sample_rate = sample_rate\n"
        "def list_scorers(*, experiment_id):\n"
        "    return []\n"
    ),
    "databricks/__init__.py": "",
    "databricks/sdk/__init__.py": (
        "from types import SimpleNamespace\n"
        "class WorkspaceClient:\n"
        "    current_user = SimpleNamespace(\n"
        "        me=lambda: SimpleNamespace(user_name='sp-1'))\n"
    ),
    "scorer_set.py": (
        "import os\n"
        "class _S:\n"
        "    def __init__(self, name):\n"
        "        self.name = name\n"
        "    def register(self, *, experiment_id):\n"
        "        if self.name == os.environ.get('FAKE_REFUSE'):\n"
        "            raise RuntimeError('registration refused')\n"
        "        return self\n"
        "    def start(self, *, experiment_id, sampling_config):\n"
        "        return self\n"
        "def production_schedule():\n"
        "    return [(_S('safety'), 1.0), (_S('relevance_to_query'), 0.1)]\n"
    ),
}


class ProcessExitTests(unittest.TestCase):
    """The file run the way the job runs it, in its own process.

    The fix for SystemExit(0) must not cost the other direction: a failed
    registration still ends the process non-zero, so the task fails and the
    deploy lib's result-state check (scripts/_deploy_lib.py run_scorer_monitor)
    fails the step.
    """

    def run_file(self, refuse: str):
        import os
        import subprocess

        with tempfile.TemporaryDirectory() as d:
            for rel, text in _FAKES.items():
                path = Path(d, rel)
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(text)
            proc = subprocess.run(
                [
                    sys.executable,
                    "-I",
                    str(_AGENT_APP / "eval" / "register_monitor.py"),
                    "--module-dir",
                    d,
                    "--experiment-id",
                    NEW,
                ],
                capture_output=True,
                text=True,
                timeout=120,
                env={**os.environ, "FAKE_REFUSE": refuse},
            )
        (line,) = [
            ln for ln in proc.stdout.splitlines() if ln.startswith(M.RESULT_PREFIX)
        ]
        return proc, json.loads(line[len(M.RESULT_PREFIX) :])

    def test_a_failed_registration_ends_the_process_non_zero(self):
        proc, result = self.run_file(refuse="relevance_to_query")
        self.assertEqual(proc.returncode, 1, proc.stderr)
        self.assertEqual(len(result["failed"]), 1)
        self.assertIn("register relevance_to_query: RuntimeError", result["failed"][0])
        self.assertIn("  FAILED register relevance_to_query", proc.stdout)

    def test_every_registration_succeeding_ends_it_zero_with_no_traceback(self):
        proc, result = self.run_file(refuse="")
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertEqual(result["failed"], [])
        self.assertEqual(
            [r["action"] for r in result["scorers"]], ["registered", "registered"]
        )
        self.assertNotIn("Traceback", proc.stderr)


class EnvironmentTests(unittest.TestCase):
    """The run installs only the mlflow pin, so neither file may import more."""

    ALLOWED = {
        "__future__",
        "argparse",
        "json",
        "os",
        "sys",
        "mlflow",
        "databricks",
        "scorer_set",
    }

    def imported(self, path: Path) -> set[str]:
        roots = set()
        for node in ast.walk(ast.parse(path.read_text())):
            if isinstance(node, ast.Import):
                roots |= {a.name.split(".")[0] for a in node.names}
            elif isinstance(node, ast.ImportFrom) and node.level == 0:
                roots.add(node.module.split(".")[0])
        return roots

    def test_the_runner_and_the_scorer_set_import_nothing_else(self):
        for rel in ("eval/register_monitor.py", "eval/scorer_set.py"):
            with self.subTest(file=rel):
                extra = (
                    self.imported(_AGENT_APP / rel)
                    - self.ALLOWED
                    - set(sys.stdlib_module_names)
                )
                self.assertEqual(extra, set())

    def test_the_result_prefix_is_the_one_the_deploy_lib_reads(self):
        lib = (_AGENT_APP.parent / "scripts" / "_deploy_lib.py").read_text()
        self.assertIn(f'MONITOR_RESULT_PREFIX = "{M.RESULT_PREFIX}"', lib)


if __name__ == "__main__":
    unittest.main()
