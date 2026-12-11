"""CD's read-only pre-deploy check (scripts/cd_precheck.py).

Before the first bundle deploys, deploy.yml validates, lists the state of,
plans, and lists again every bundle the target deploys. It fails on an engine
that doesn't match the state present, a state list that changed during the
check, or a plan that deletes or recreates anything, and it runs no CLI command
but version, bundle validate, bundle plan and workspace list.

These tests drive it with a fake CLI: in-process for the rules, and as a fake
`databricks` executable on PATH for the end-to-end run, which records every
argv the check sends.

    python3 -m unittest scripts.tests.test_cd_precheck
"""

from __future__ import annotations

import ast
import contextlib
import dataclasses
import io
import json
import os
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import yaml

REPO = Path(__file__).resolve().parents[2]
for _p in (REPO / "scripts",):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import cd_precheck as P  # noqa: E402
from bundle_registry import BUNDLES, BY_KEY  # noqa: E402

WORKFLOWS = REPO / ".github" / "workflows"

PLAN_HELP = """Show the deployment plan.

Usage:
  databricks bundle plan [flags]

Flags:
  -h, --help   help for plan

Global Flags:
  -o, --output type    output type: text or json (default text)
"""
# The bundle group's own help: not plan's, so the check fails on it.
PARENT_HELP = """Declarative Automation Bundles

Usage:
  databricks bundle [command]

Global Flags:
  -o, --output type    output type: text or json (default text)
"""

# Verbs that write, deploy or run: none may reach the CLI.
FORBIDDEN_CALLS = (
    ["databricks", "bundle", "deploy", "-t", "dev"],
    ["databricks", "bundle", "deploy", "--plan", "plan.json", "-t", "dev"],
    ["databricks", "bundle", "destroy", "-t", "dev", "--auto-approve"],
    ["databricks", "bundle", "deployment", "bind", "app", "lakercm-dev"],
    ["databricks", "bundle", "deployment", "unbind", "app"],
    ["databricks", "bundle", "deployment", "migrate", "-t", "dev"],
    ["databricks", "bundle", "run", "lakercm_app", "-t", "dev"],
    ["databricks", "bundle", "sync", "-t", "dev"],
    ["databricks", "sync", ".", "/Workspace/x"],
    ["databricks", "workspace", "import", "/Workspace/x", "--file", "f"],
    ["databricks", "workspace", "import-dir", ".", "/Workspace/x"],
    ["databricks", "workspace", "mkdirs", "/Workspace/x"],
    ["databricks", "workspace", "delete", "/Workspace/x/state/resources.json"],
    ["databricks", "workspace", "export-dir", "/Workspace/x", "."],
    ["databricks", "apps", "deploy", "lakercm-dev"],
    ["databricks", "fs", "cp", "a", "dbfs:/b"],
    ["databricks", "api", "post", "/api/2.0/workspace/delete"],
    ["bash", "-c", "databricks bundle deploy"],
    ["databricks"],
    [],
)
FORBIDDEN_VERBS = {
    "deploy",
    "destroy",
    "bind",
    "unbind",
    "migrate",
    "run",
    "sync",
    "import",
    "import-dir",
    "mkdirs",
    "delete",
}


def _sp(key: str, target: str = "dev") -> str:
    return f"/Workspace/Users/deployer/.bundle/lakercm-{key}/{target}/state"


def _objects(path: str, names, modified: int = 1700000000000) -> list[dict]:
    return [
        {
            "path": f"{path}/{n}",
            "object_type": "FILE",
            "size": 10,
            "modified_at": modified,
        }
        for n in names
    ]


class FakeCli:
    """In-process stand-in for _run_cli: canned output per bundle, every argv
    recorded. Overrides per bundle key:
      engine            the config's bundle.engine
      validate          (rc, stdout, stderr) instead of the config
      no_state_path     drop workspace.state_path (root_path stays)
      state             state file names (default deployment.json, resources.json)
      state_error       a failed list's stderr
      state_after       names for the second list
      state_after_newer the second list's files have a newer modified_at
      state_raw         (rc, stdout, stderr) instead of every state list
      plan              the plan document
      plan_raw          (rc, stdout, stderr) instead of the plan
    help_call, if set, is `bundle plan --help`'s (rc, stdout, stderr).
    """

    def __init__(
        self,
        overrides=None,
        *,
        version="Databricks CLI v1.17.0",
        help_text=PLAN_HELP,
        help_call=None,
    ):
        self.overrides = overrides or {}
        self.version = version
        self.help_text = help_text
        self.help_call = help_call
        self.calls: list[tuple[str, list[str]]] = []
        self.lists: dict[str, int] = {}

    def __call__(self, argv, *, cwd, timeout):
        P.check_call(argv)
        key = Path(cwd).name
        self.calls.append((key, list(argv)))
        o = self.overrides.get(key, {})
        args = argv[1:]
        ok = lambda out: P.Call(argv, 0, out, "")  # noqa: E731
        if args == ["version"]:
            return ok(self.version + "\n")
        if args == ["bundle", "plan", "--help"]:
            if self.help_call:
                return P.Call(argv, *self.help_call)
            return ok(self.help_text)
        if args[:2] == ["bundle", "validate"]:
            if "validate" in o:
                return P.Call(argv, *o["validate"])
            workspace = {"root_path": _sp(key).rsplit("/", 1)[0]}
            if not o.get("no_state_path"):
                workspace["state_path"] = _sp(key)
            bundle = {"name": f"lakercm-{key}", "target": args[-1]}
            if o.get("engine"):
                bundle["engine"] = o["engine"]
            config = {
                "bundle": bundle,
                "workspace": workspace,
                "resources": o.get("resources", {"jobs": {"j": {}}}),
            }
            return ok(json.dumps(config))
        if args[:2] == ["workspace", "list"]:
            n = self.lists[key] = self.lists.get(key, 0) + 1
            if "state_error" in o:
                return P.Call(argv, 1, "", o["state_error"])
            if "state_raw" in o:
                return P.Call(argv, *o["state_raw"])
            # As live has it: every state folder has metadata.json.
            names = o.get(
                "state", ["deployment.json", "metadata.json", "resources.json"]
            )
            modified = 1700000000000
            if n == 2:
                names = o.get("state_after", names)
                if o.get("state_after_newer"):
                    modified += 1
            return ok(json.dumps(_objects(args[2], names, modified)))
        if args[:2] == ["bundle", "plan"]:
            if "plan_raw" in o:
                return P.Call(argv, *o["plan_raw"])
            doc = o.get(
                "plan",
                {"plan_version": 2, "plan": {"resources.jobs.j": {"action": "skip"}}},
            )
            return ok(json.dumps(doc))
        raise AssertionError(f"unexpected call {argv}")

    def verbs(self, key: str) -> list[str]:
        return [" ".join(a[1:3]) for k, a in self.calls if k == key]


def _check(
    keys=("foundation", "apps", "genie"),
    overrides=None,
    environ=None,
    cli=None,
    specs=None,
):
    cli = cli or FakeCli(overrides)
    local: list[str] = []
    with tempfile.TemporaryDirectory() as tmp:
        checker = P.Checker(
            "dev",
            Path(tmp),
            run_cli=cli,
            run_local=lambda step, timeout: local.append(step),
            environ=environ or {},
        )
        with contextlib.redirect_stdout(io.StringIO()):
            results = checker.run(specs or [BY_KEY[k] for k in keys])
        saved = sorted(p.name for p in Path(tmp).iterdir())
    return {r.key: r for r in results}, cli, local, saved


class TestOnlyReadsReachTheCli(unittest.TestCase):
    def test_the_four_read_only_calls_pass(self):
        for argv in (
            ["databricks", "version"],
            ["databricks", "bundle", "validate", "-o", "json", "-t", "dev"],
            ["databricks", "bundle", "plan", "-o", "json", "-t", "prod"],
            ["databricks", "bundle", "plan", "--help"],
            ["databricks", "workspace", "list", _sp("apps"), "-o", "json"],
        ):
            with self.subTest(argv=argv):
                P.check_call(argv)

    def test_every_deploy_destroy_bind_run_sync_or_workspace_write_is_refused(self):
        for argv in FORBIDDEN_CALLS:
            with self.subTest(argv=argv):
                with self.assertRaises(P.RefusedCall):
                    P.check_call(argv)

    def test_a_refused_call_never_starts_a_process(self):
        with mock.patch.object(P.subprocess, "run") as run:
            with self.assertRaises(P.RefusedCall):
                P._run_cli(
                    ["databricks", "bundle", "deploy", "-t", "dev"], cwd=REPO, timeout=1
                )
        run.assert_not_called()

    def test_the_module_starts_processes_only_in_its_two_runners(self):
        tree = ast.parse((REPO / "scripts" / "cd_precheck.py").read_text())
        spawners = {
            "run",
            "Popen",
            "call",
            "check_call",
            "check_output",
            "system",
            "popen",
        }
        found = []
        for fn in ast.walk(tree):
            if not isinstance(fn, ast.FunctionDef):
                continue
            for node in ast.walk(fn):
                if (
                    isinstance(node, ast.Call)
                    and isinstance(node.func, ast.Attribute)
                    and isinstance(node.func.value, ast.Name)
                    and node.func.value.id in {"subprocess", "os"}
                    and node.func.attr in spawners
                ):
                    found.append(fn.name)
        self.assertEqual(sorted(found), ["_run_cli", "_run_local"])
        # Nothing at module level either.
        module_level = [
            n
            for n in tree.body
            if not isinstance(n, (ast.FunctionDef, ast.ClassDef))
            and "subprocess." in ast.unparse(n)
        ]
        self.assertEqual(module_level, [])

    def test_the_local_runner_runs_only_what_deploy_all_renders_before_config(self):
        # deploy_all.deploy_bundle runs these pre steps before load_config,
        # because `bundle validate` needs their files. The check runs the same.
        source = (REPO / "scripts" / "deploy_all.py").read_text()
        pre_config = set(re.findall(r'if "(\w+)" in spec\.pre:', source))
        self.assertEqual(set(P.PRE_CONFIG), pre_config)
        # The same scripts: deploy_all runs fetch_ontobricks_source.py itself
        # and render_genie_space.py through _deploy_lib.render_genie_space.
        runs = source + (REPO / "scripts" / "_deploy_lib.py").read_text()
        for step, parts in P.PRE_CONFIG.items():
            with self.subTest(step=step):
                self.assertTrue((REPO.joinpath(*parts)).is_file())
                self.assertIn(f'"{parts[-1]}"', runs)
        with mock.patch.object(P.subprocess, "run") as run:
            with self.assertRaises(KeyError):
                P._run_local("bind_existing_apps", timeout=1)
        run.assert_not_called()

    def test_end_to_end_the_cli_sees_only_reads(self):
        # A fake `databricks` on PATH logs every argv the real _run_cli sends.
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            log = tmp / "argv.log"
            fake = tmp / "databricks"
            fake.write_text(FAKE_DATABRICKS.replace("PYTHON", sys.executable))
            fake.chmod(0o755)
            summary = tmp / "summary.md"
            out = tmp / "out"
            local: list[str] = []

            def factory(target, out_dir, timeout):
                return P.Checker(
                    target,
                    out_dir,
                    run_local=lambda step, timeout: local.append(step),
                    environ={},
                    timeout=timeout,
                )

            env = {
                "PATH": f"{tmp}{os.pathsep}{os.environ.get('PATH', '')}",
                "FAKE_LOG": str(log),
                "GITHUB_STEP_SUMMARY": str(summary),
            }
            with mock.patch.dict(os.environ, env):
                with contextlib.redirect_stdout(io.StringIO()) as stdout:
                    code = P.main(
                        ["--target", "dev", "--out", str(out)], checker_factory=factory
                    )
            calls = [json.loads(line) for line in log.read_text().splitlines()]
            rows = json.loads((out / "summary.json").read_text())["bundles"]
            table = summary.read_text()
        self.assertEqual(code, 0, stdout.getvalue())
        for call in calls:
            with self.subTest(call=call):
                P.check_call(call["argv"])
                self.assertFalse(FORBIDDEN_VERBS & set(call["argv"][1:4]))
        verbs = [" ".join(c["argv"][1:3]) for c in calls]
        # The bundles this tree has: 15 on a checkout, 14 in the release copy,
        # which leaves the optional demos out and so skips it here.
        demos = BY_KEY["demos"].in_tree()
        present = [b for b in BUNDLES if b.in_tree()]
        n = len(present)
        self.assertEqual(n, 15 if demos else 14)
        self.assertEqual(verbs[:2], ["version", "bundle plan"])
        self.assertEqual(verbs.count("bundle validate"), n)
        self.assertEqual(verbs.count("workspace list"), 2 * n)
        self.assertEqual(verbs.count("bundle plan"), n + 1)  # + the --help
        # Each bundle in deploy order: validate, list, plan, list, from its dir.
        per_bundle = [c for c in calls[2:]]
        for i, spec in enumerate(present):
            got = per_bundle[4 * i : 4 * i + 4]
            with self.subTest(bundle=spec.key):
                self.assertEqual({c["cwd"] for c in got}, {str(spec.dir)})
                self.assertEqual(
                    [" ".join(c["argv"][1:3]) for c in got],
                    [
                        "bundle validate",
                        "workspace list",
                        "bundle plan",
                        "workspace list",
                    ],
                )
        self.assertEqual([r["key"] for r in rows], [b.key for b in present])
        self.assertTrue(all(r["passed"] for r in rows))
        # denials_rca and demos render their spaces through
        # genie_render too.
        renders = ["genie_render", "ontobricks_source", "genie_render"] + (
            ["genie_render"] if demos else []
        )
        self.assertEqual(local, renders)
        self.assertIn(f"Passed for all {n} bundles", table)
        self.assertIn("| ai_gateway | direct | direct (bundle engine:) |", table)
        self.assertIn("| apps | (none) | direct (CLI default) |", table)


# The fake CLI for the end-to-end test: logs argv + cwd, answers like the CLI.
FAKE_DATABRICKS = r"""#!PYTHON
import json, os, sys
args = sys.argv[1:]
with open(os.environ["FAKE_LOG"], "a") as f:
    f.write(json.dumps({"argv": ["databricks", *args], "cwd": os.getcwd()}) + "\n")
key = os.path.basename(os.getcwd())
if args == ["version"]:
    print("Databricks CLI v1.17.0")
elif args == ["bundle", "plan", "--help"]:
    print("Usage:\n  databricks bundle plan [flags]\n\nGlobal Flags:\n  -o, --output type")
elif args[:2] == ["bundle", "validate"]:
    engine = {"ai_gateway": "direct", "genie": "direct"}.get(key)
    bundle = {"name": key, "target": args[-1], **({"engine": engine} if engine else {})}
    sp = "/Workspace/Users/deployer/.bundle/" + key + "/" + args[-1] + "/state"
    print(json.dumps({"bundle": bundle, "workspace": {"state_path": sp},
                      "resources": {"jobs": {"j": {}}}}))
elif args[:2] == ["workspace", "list"]:
    print(json.dumps([{"path": args[2] + "/" + n, "object_type": "FILE", "size": 1}
                      for n in ("deployment.json", "resources.json")]))
elif args[:2] == ["bundle", "plan"]:
    print(json.dumps({"plan": {"resources.jobs.j": {"action": "skip"}}}))
else:
    sys.exit("unexpected " + " ".join(args))
"""


class TestEngineAgainstState(unittest.TestCase):
    def test_a_bundle_with_no_engine_on_direct_state_passes_on_the_default(self):
        got, cli, _, _ = _check(keys=("apps",))
        r = got["apps"]
        self.assertTrue(r.passed, r.problems)
        self.assertEqual((r.engine, r.engine_source), ("direct", "CLI default"))
        self.assertEqual(r.state_kind, "direct")
        self.assertEqual(
            cli.verbs("apps"),
            ["bundle validate", "workspace list", "bundle plan", "workspace list"],
        )

    def test_a_pinned_direct_engine_on_direct_state_passes(self):
        got, *_ = _check(keys=("genie",), overrides={"genie": {"engine": "direct"}})
        r = got["genie"]
        self.assertTrue(r.passed, r.problems)
        self.assertEqual(
            (r.engine_config, r.engine_source), ("direct", "bundle engine:")
        )

    def test_terraform_state_under_the_direct_default_is_the_migration_case(self):
        over = {"apps": {"state": ["deployment.json", "terraform.tfstate"]}}
        got, cli, _, _ = _check(keys=("apps", "genie"), overrides=over)
        r = got["apps"]
        self.assertFalse(r.passed)
        self.assertIn("would migrate the state", r.problems[0])
        # Not planned, but listed twice; the next bundle is still checked.
        self.assertEqual(
            cli.verbs("apps"), ["bundle validate", "workspace list", "workspace list"]
        )
        self.assertTrue(got["genie"].passed)

    def test_a_pinned_engine_that_isnt_the_states_fails(self):
        for engine, state in (
            ("direct", "terraform.tfstate"),
            ("terraform", "resources.json"),
        ):
            with self.subTest(engine=engine):
                over = {
                    "genie": {"engine": engine, "state": ["deployment.json", state]}
                }
                got, cli, _, _ = _check(keys=("genie",), overrides=over)
                self.assertFalse(got["genie"].passed)
                self.assertNotIn("bundle plan", cli.verbs("genie"))

    def test_both_state_kinds_fail(self):
        names = ["deployment.json", "metadata.json", "resources.json"]
        got, cli, _, _ = _check(
            keys=("apps",),
            overrides={"apps": {"state": names + ["terraform.tfstate"]}},
        )
        self.assertFalse(got["apps"].passed)
        self.assertIn("both", got["apps"].problems[0])
        self.assertNotIn("bundle plan", cli.verbs("apps"))

    def test_a_zero_resource_bundle_with_only_its_deployment_record_passes(self):
        # (a) vector-search on every target, reference-data on staging
        # and prod (dev's declares the demo schema), and lakebase on
        # staging declare nothing, and their folders hold only these.
        # One note in the summary, and it's planned.
        for names in (
            ["deployment.json", "metadata.json"],
            ["deployment.json"],
            ["metadata.json"],
        ):
            with self.subTest(names=names):
                got, cli, _, _ = _check(
                    keys=("apps",),
                    overrides={"apps": {"state": names, "resources": {}}},
                )
                r = got["apps"]
                self.assertTrue(r.passed, r.problems)
                self.assertEqual(r.state_kind, "unknown")
                self.assertEqual(
                    [w for w in r.warnings if "no engine state" in w],
                    [
                        f"the state holds only {', '.join(sorted(names))} and the "
                        "bundle declares no resources: no engine state to check"
                    ],
                )
                self.assertIn("bundle plan", cli.verbs("apps"))

    def test_resources_with_only_the_deployment_record_fail(self):
        # (b) The config declares a resource, but the state tracks none.
        got, cli, _, _ = _check(
            keys=("apps",),
            overrides={"apps": {"state": ["deployment.json", "metadata.json"]}},
        )
        self.assertFalse(got["apps"].passed)
        self.assertIn("neither", got["apps"].problems[0])
        self.assertNotIn("bundle plan", cli.verbs("apps"))

    def test_zero_resources_with_any_other_file_fail(self):
        # (c) Anything beside the deployment record is still unknown.
        for names in (
            ["deployment.json", "metadata.json", "deploy.lock"],
            ["deploy.lock"],
            ["deployment.json", "terraform.tfstate.backup"],
        ):
            with self.subTest(names=names):
                got, cli, _, _ = _check(
                    keys=("apps",),
                    overrides={"apps": {"state": names, "resources": {}}},
                )
                self.assertFalse(got["apps"].passed)
                self.assertIn("neither", got["apps"].problems[0])
                self.assertNotIn("bundle plan", cli.verbs("apps"))

    def test_no_state_yet_is_a_new_bundle_and_is_planned(self):
        for over in (
            {"state": []},
            {"state_error": "Error: Path (/x/state) doesn't exist."},
        ):
            with self.subTest(over=over):
                got, cli, _, _ = _check(keys=("apps",), overrides={"apps": over})
                r = got["apps"]
                self.assertTrue(r.passed, r.problems)
                self.assertEqual(r.state_kind, "none")
                self.assertIn("bundle plan", cli.verbs("apps"))

    def test_a_state_list_that_fails_otherwise_fails_closed(self):
        over = {"apps": {"state_error": "Error: PERMISSION_DENIED: no access"}}
        got, cli, _, _ = _check(keys=("apps",), overrides=over)
        self.assertFalse(got["apps"].passed)
        self.assertIn("PERMISSION_DENIED", got["apps"].problems[0])
        self.assertNotIn("bundle plan", cli.verbs("apps"))

    def test_a_blank_or_malformed_state_list_isnt_read_as_no_state(self):
        # Each of these used to list as no state, so the engine check had
        # nothing to check.
        for stdout, words in (
            ("", "printed nothing"),
            ("  \n", "printed nothing"),
            ("{}", "no `objects` list"),
            ('{"objects": null}', "no `objects` list"),
            ('{"objects": {"path": "/x/resources.json"}}', "no `objects` list"),
            ('"resources.json"', "isn't a JSON list"),
            ("[1]", "isn't an object with a path"),
            ('["/x/state/resources.json"]', "isn't an object with a path"),
            ('[{"object_type": "FILE", "size": 1}]', "isn't an object with a path"),
            ('[{"path": ""}]', "isn't an object with a path"),
            ('[{"path": 7}]', "isn't an object with a path"),
        ):
            with self.subTest(stdout=stdout):
                over = {"apps": {"state_raw": (0, stdout, "")}}
                got, cli, _, _ = _check(keys=("apps",), overrides=over)
                r = got["apps"]
                self.assertFalse(r.passed)
                self.assertIn("`databricks workspace list", r.problems[0])
                self.assertIn(words, r.problems[0])
                self.assertNotIn("bundle plan", cli.verbs("apps"))

    def test_the_apis_objects_envelope_reads_like_the_clis_list(self):
        names = ["deployment.json", "metadata.json", "resources.json"]
        for listing in (
            {"objects": _objects(_sp("apps"), names)},
            _objects(_sp("apps"), names),
        ):
            with self.subTest(shape=type(listing).__name__):
                over = {"apps": {"state_raw": (0, json.dumps(listing), "")}}
                got, *_ = _check(keys=("apps",), overrides=over)
                self.assertTrue(got["apps"].passed, got["apps"].problems)
                self.assertEqual(got["apps"].state_kind, "direct")
                self.assertEqual(got["apps"].state_files, names)

    def test_the_engine_env_var_counts_and_may_not_contradict_the_bundle(self):
        env = {P.ENGINE_ENV: "terraform"}
        got, *_ = _check(keys=("apps",), environ=env)
        self.assertFalse(got["apps"].passed)
        self.assertEqual(got["apps"].engine_source, P.ENGINE_ENV)
        got, cli, _, _ = _check(
            keys=("genie",), overrides={"genie": {"engine": "direct"}}, environ=env
        )
        self.assertFalse(got["genie"].passed)
        self.assertIn(
            "but DATABRICKS_BUNDLE_ENGINE=terraform", got["genie"].problems[0]
        )
        self.assertNotIn("bundle plan", cli.verbs("genie"))

    def test_an_unknown_engine_fails(self):
        got, *_ = _check(keys=("genie",), overrides={"genie": {"engine": "tf"}})
        self.assertFalse(got["genie"].passed)
        self.assertIn("unknown engine 'tf'", got["genie"].problems[0])

    def test_a_validate_that_fails_stops_that_bundle_only(self):
        over = {
            "apps": {"validate": (1, "", "Error: failed to resolve app_warehouse_id")}
        }
        got, cli, _, _ = _check(keys=("foundation", "apps", "genie"), overrides=over)
        self.assertFalse(got["apps"].passed)
        self.assertIn("app_warehouse_id", got["apps"].problems[0])
        self.assertEqual(cli.verbs("apps"), ["bundle validate"])
        self.assertTrue(got["foundation"].passed and got["genie"].passed)

    def test_without_state_path_it_lists_the_clis_default(self):
        got, cli, _, _ = _check(
            keys=("apps",), overrides={"apps": {"no_state_path": True}}
        )
        r = got["apps"]
        self.assertTrue(r.passed, r.problems)
        self.assertEqual(r.state_path, _sp("apps"))
        self.assertIn("no workspace.state_path", r.warnings[0])

    def test_the_pre_config_renders_run_before_their_bundles_validate(self):
        _, _, local, _ = _check(keys=("foundation", "genie", "ontobricks"))
        self.assertEqual(local, ["genie_render", "ontobricks_source"])


# Shape: one endpoint and one index per target.
VS_KEYS = (
    "resources.vector_search_endpoints.policy_endpoint",
    "resources.vector_search_indexes.payer_policy_index",
)
VS_RESOURCES = {
    "vector_search_endpoints": {"policy_endpoint": {}},
    "vector_search_indexes": {"payer_policy_index": {}},
}
DEPLOYMENT_RECORD = ["deployment.json", "metadata.json"]


def _vs_spec(**changes):
    """vector_search as the registry declares it: vs_bind binds both keys on
    every target before the deploy."""
    base = dict(
        bind_step="vs_bind",
        pre=("vs_bind",),
        bound=tuple((t, VS_KEYS) for t in ("dev", "staging", "prod")),
    )
    return dataclasses.replace(BY_KEY["vector_search"], **{**base, **changes})


def _creates(*keys, action="create"):
    return {"plan": {k: {"action": action} for k in keys}}


class TestCaseBBindRule(unittest.TestCase):
    """Declared resources and only the deployment record in
    state pass only when a trusted fail-closed bind step binds exactly them."""

    def _run(self, spec=None, *, resources=None, state=None, plan=None, cli=None):
        over = {
            "resources": VS_RESOURCES if resources is None else resources,
            "state": DEPLOYMENT_RECORD if state is None else state,
            "plan": _creates(*VS_KEYS) if plan is None else plan,
        }
        cli = cli or FakeCli({"vector_search": over})
        got, cli, _, _ = _check(specs=[spec or _vs_spec()], cli=cli)
        return got["vector_search"], cli

    def test_all_bound_passes_with_a_summary_line(self):
        for state in (DEPLOYMENT_RECORD, ["deployment.json"], ["metadata.json"]):
            with self.subTest(state=state):
                r, cli = self._run(state=state)
                self.assertTrue(r.passed, r.problems)
                self.assertEqual((r.bind_step, r.bound), ("vs_bind", sorted(VS_KEYS)))
                self.assertIn(
                    "no engine state yet: all 2 declared resources are bound by "
                    "vs_bind before the deploy",
                    r.warnings,
                )
                self.assertEqual(
                    sorted(map(tuple, r.plan_listed)),
                    [("bound by vs_bind before deploy:", k) for k in sorted(VS_KEYS)],
                )
                self.assertEqual(r.plan_counts["create"], 0)
                self.assertEqual(
                    P._counts(r), "0 / 0 / 0 / 0, 0 unchanged, 2 bound by vs_bind"
                )
                self.assertIn("bundle plan", cli.verbs("vector_search"))
        table = P.summary_markdown("dev", "1.17.0", [r])
        self.assertIn("| vector_search |", table)
        self.assertIn("2 bound by vs_bind | pass |", table)
        self.assertIn(
            "- bound by vs_bind before deploy: "
            "resources.vector_search_endpoints.policy_endpoint",
            table,
        )

    def _refused(self, r, cli, words):
        self.assertFalse(r.passed)
        self.assertIn("neither terraform.tfstate nor resources.json", r.problems[0])
        self.assertIn(f"the bind pass doesn't apply: {words}", r.problems[0])
        self.assertEqual(r.bound, [])
        self.assertNotIn("bundle plan", cli.verbs("vector_search"))

    def test_one_unbound_resource_fails(self):
        resources = {**VS_RESOURCES, "jobs": {"j": {}}}
        r, cli = self._run(resources=resources)
        self._refused(r, cli, "declared but not bound by vs_bind: resources.jobs.j")

    def test_an_empty_bind_set_fails(self):
        for bound in ((), (("staging", VS_KEYS), ("prod", VS_KEYS)), (("dev", ()),)):
            with self.subTest(bound=bound):
                r, cli = self._run(_vs_spec(bound=bound))
                self._refused(r, cli, "vs_bind binds nothing on dev")

    def test_a_bound_key_the_bundle_doesnt_declare_fails(self):
        stale = (("dev", (*VS_KEYS, "resources.vector_search_indexes.old")),)
        r, cli = self._run(_vs_spec(bound=stale))
        self._refused(
            r,
            cli,
            "bound by vs_bind but not declared: resources.vector_search_indexes.old",
        )

    def test_only_a_trusted_bind_step_that_runs_before_the_deploy_counts(self):
        for changes, words in (
            ({"bind_step": "", "pre": ()}, "the bundle has no bind step"),
            (
                {"bind_step": "adopt", "pre": ("adopt",)},
                "its bind step adopt isn't one this check trusts (vs_bind)",
            ),
            ({"pre": ()}, "vs_bind isn't one of its pre steps"),
        ):
            with self.subTest(changes=changes):
                r, cli = self._run(_vs_spec(**changes))
                self._refused(r, cli, words)
        self.assertEqual(P.FAIL_CLOSED_BIND_STEPS, ("vs_bind",))

    def test_any_other_state_file_still_fails(self):
        for state in (
            [*DEPLOYMENT_RECORD, "deploy.lock"],
            ["deploy.lock"],
            ["deployment.json", "terraform.tfstate.backup"],
        ):
            with self.subTest(state=state):
                r, cli = self._run(state=state)
                self.assertFalse(r.passed)
                self.assertNotIn("bind pass", r.problems[0])
                self.assertNotIn("bundle plan", cli.verbs("vector_search"))

    def test_any_other_action_on_a_bound_key_fails(self):
        for action in ("skip", "update", "update_id", "delete", "recreate", "bind"):
            with self.subTest(action=action):
                r, _ = self._run(
                    plan={
                        "plan": {
                            VS_KEYS[0]: {"action": "create"},
                            VS_KEYS[1]: {"action": action},
                        }
                    }
                )
                self.assertFalse(r.passed)
                self.assertEqual(
                    r.problems,
                    [
                        f"the plan would {action} {VS_KEYS[1]}, which vs_bind binds: "
                        "with no engine state only a create is expected"
                    ],
                )

    def test_a_bound_key_missing_from_the_plan_fails(self):
        for plan in (_creates(VS_KEYS[0]), {"plan": {}}, {"plan_version": 2}):
            with self.subTest(plan=plan):
                r, _ = self._run(plan=plan)
                self.assertFalse(r.passed)
                self.assertIn(
                    f"{VS_KEYS[1]}, which vs_bind binds, isn't in the plan",
                    r.problems[-1],
                )

    def test_with_engine_state_the_bind_set_changes_nothing(self):
        # resources.json present: not case (b), so creates are plain creates.
        r, _ = self._run(state=[*DEPLOYMENT_RECORD, "resources.json"])
        self.assertTrue(r.passed, r.problems)
        self.assertEqual(r.bound, [])
        self.assertEqual(
            sorted(map(tuple, r.plan_listed)), [("create", k) for k in sorted(VS_KEYS)]
        )
        self.assertNotIn("bound", r.plan_counts)

    def test_the_registry_binds_only_vector_search_since_w29_pr_2(self):
        # Vs_bind binds both keys on every target; (b) still stops
        # every other bundle as before.
        self.assertEqual(
            [b.key for b in BUNDLES if b.bind_step or b.bound], ["vector_search"]
        )
        for target in ("dev", "staging", "prod"):
            self.assertEqual(
                BY_KEY["vector_search"].bound_keys(target), frozenset(VS_KEYS)
            )
        got, cli, _, _ = _check(
            keys=("vector_search",),
            overrides={
                "vector_search": {
                    "resources": VS_RESOURCES,
                    "state": DEPLOYMENT_RECORD,
                    "plan": _creates(*VS_KEYS),
                }
            },
        )
        r = got["vector_search"]
        self.assertTrue(r.passed, r.problems)
        self.assertEqual((r.bind_step, r.bound), ("vs_bind", sorted(VS_KEYS)))
        self.assertIn("bundle plan", cli.verbs("vector_search"))


class TestTheBindContractInTheRegistry(unittest.TestCase):
    """Bound_keys reads the set; the registry stays
    consistent with what the pre-check trusts."""

    def test_bound_keys_reads_the_targets_set(self):
        spec = _vs_spec(bound=(("dev", VS_KEYS), ("prod", VS_KEYS[:1])))
        self.assertEqual(spec.bound_keys("dev"), frozenset(VS_KEYS))
        self.assertEqual(spec.bound_keys("prod"), frozenset(VS_KEYS[:1]))
        self.assertEqual(spec.bound_keys("staging"), frozenset())
        self.assertEqual(BY_KEY["apps"].bound_keys("dev"), frozenset())

    def test_every_bind_set_is_well_formed(self):
        for spec in BUNDLES:
            with self.subTest(bundle=spec.key):
                targets = [t for t, _ in spec.bound]
                self.assertEqual(len(targets), len(set(targets)))
                for target in targets:
                    self.assertTrue(spec.deploys_to(target), target)
                if spec.bound:
                    self.assertIn(spec.bind_step, spec.pre)
                if spec.bind_step:
                    self.assertIn(spec.bind_step, P.FAIL_CLOSED_BIND_STEPS)
                for _, keys in spec.bound:
                    for key in keys:
                        self.assertRegex(key, r"^resources\.[a-z_]+\.[A-Za-z0-9_]+$")


class TestPlan(unittest.TestCase):
    def _plan(self, plan=None, raw=None, help_text=PLAN_HELP, resources=None):
        over = {"plan_raw": raw} if raw else {"plan": plan}
        if resources is not None:
            over["resources"] = resources
        cli = FakeCli({"apps": over}, help_text=help_text)
        got, cli, _, _ = _check(keys=("apps",), cli=cli)
        return got["apps"], cli

    def test_creates_and_updates_are_listed_not_failed(self):
        r, _ = self._plan(
            {
                "plan": {
                    "resources.apps.reviewer": {"action": "update"},
                    "resources.jobs.new": {"action": "create"},
                    "resources.volumes.v": {"action": "update_id"},
                    "resources.jobs.same": {"action": "skip"},
                }
            },
            resources={
                "apps": {"reviewer": {}},
                "jobs": {"new": {}, "same": {}},
                "volumes": {"v": {}},
            },
        )
        self.assertTrue(r.passed, r.problems)
        self.assertEqual(
            sorted(map(tuple, r.plan_listed)),
            [
                ("create", "resources.jobs.new"),
                ("update", "resources.apps.reviewer"),
                ("update_id", "resources.volumes.v"),
            ],
        )
        self.assertEqual(r.plan_counts["skip"], 1)
        self.assertEqual(P._counts(r), "1 / 2 / 0 / 0, 1 unchanged")

    def test_a_delete_or_recreate_fails(self):
        for action in ("delete", "recreate", "Delete"):
            with self.subTest(action=action):
                r, _ = self._plan(
                    {"plan": {"resources.postgres_projects.p": {"action": action}}}
                )
                self.assertFalse(r.passed)
                self.assertIn(
                    f"would {action.lower()} resources.postgres_projects.p",
                    r.problems[0],
                )

    def test_an_action_it_doesnt_know_fails(self):
        r, _ = self._plan({"plan": {"resources.jobs.j": {"action": "replace"}}})
        self.assertFalse(r.passed)
        self.assertIn("doesn't know: replace", r.problems[0])

    def test_an_unreadable_plan_fails(self):
        for doc, words in (
            ({"plan": {"resources.jobs.j": {}}}, "no action"),
            ({"plan": {"resources.jobs.j": "create"}}, "no action"),
            ({"plan": [{"action": "delete"}]}, "isn't an object"),
            ([], "isn't a JSON object"),
            # Entries grouped by type, not keyed by resource: not this shape.
            (
                {"plan": {"jobs": {"j": {"action": "delete"}}}},
                "isn't keyed by resource",
            ),
            ({"plan": {"jobs.j": {"action": "skip"}}}, "isn't keyed by resource"),
            (
                {
                    "plan": {
                        "resources.jobs.j": {"action": "skip"},
                        "summary": {"action": "skip"},
                    }
                },
                "isn't keyed by resource",
            ),
        ):
            with self.subTest(doc=doc):
                r, _ = self._plan(doc)
                self.assertFalse(r.passed)
                self.assertIn(words, r.problems[0])

    def test_a_plan_that_errors_or_prints_no_json_fails(self):
        for raw, words in (
            ((1, "", "Error: cannot plan"), "exited 1: Error: cannot plan"),
            ((0, "Plan: 1 to add", ""), "isn't JSON"),
        ):
            with self.subTest(raw=raw):
                r, _ = self._plan(raw=raw)
                self.assertFalse(r.passed)
                self.assertIn(words, r.problems[0])

    def test_a_notice_before_the_json_is_skipped(self):
        body = json.dumps({"plan": {"resources.jobs.j": {"action": "delete"}}})
        r, _ = self._plan(raw=(0, "Warning: a newer CLI exists\n" + body, ""))
        self.assertIn("would delete resources.jobs.j", r.problems[0])

    def test_a_declared_resource_with_no_entry_fails(self):
        # These all passed for a
        # bundle that declares resources, so a plan in a shape this check
        # doesn't read (or none) slipped past the delete/recreate check.
        missing = (
            "resources.jobs.j is declared but isn't in the plan, so its action "
            "can't be checked"
        )
        for doc in (
            {},
            {"plan": None},
            {"plan": {}},
            {"plan_version": 2, "cli_version": "1.17.0"},
            {"plan_version": 3, "changes": {"resources.jobs.j": {"action": "delete"}}},
            {"plan": {"resources.jobs.other": {"action": "skip"}}},
        ):
            with self.subTest(doc=doc):
                r, _ = self._plan(doc)
                self.assertFalse(r.passed)
                self.assertTrue(r.plan_run)
                self.assertEqual(r.problems, [missing])

    def test_an_entry_keyed_under_its_resource_is_read_and_checked(self):
        # A resource's permissions or grants keyed under it: not refused for
        # having four parts, and its action counts like any other entry.
        for action, passed in (("update", True), ("delete", False)):
            with self.subTest(action=action):
                r, _ = self._plan(
                    {
                        "plan": {
                            "resources.jobs.j": {"action": "skip"},
                            "resources.jobs.j.permissions": {"action": action},
                        }
                    }
                )
                self.assertEqual(r.passed, passed, r.problems)
                self.assertIn([action, "resources.jobs.j.permissions"], r.plan_listed)

    def test_every_declared_resource_is_reported_missing(self):
        r, _ = self._plan(
            {"plan": {"resources.jobs.a": {"action": "skip"}}},
            resources={"jobs": {"a": {}, "b": {}}, "volumes": {"v": {}}},
        )
        self.assertEqual(
            [p.split(" ", 1)[0] for p in r.problems],
            ["resources.jobs.b", "resources.volumes.v"],
        )

    def test_an_empty_bundles_plan_may_have_no_entries(self):
        for doc in ({}, {"plan": None}, {"plan": {}}, {"plan_version": 2}):
            with self.subTest(doc=doc):
                r, _ = self._plan(doc, resources={})
                self.assertTrue(r.passed, r.problems)
                self.assertTrue(r.plan_run)
        # Its entries are still checked: state it no longer declares.
        r, _ = self._plan(
            {"plan": {"resources.jobs.gone": {"action": "delete"}}}, resources={}
        )
        self.assertEqual(r.problems, ["the plan would delete resources.jobs.gone"])

    def test_plan_supported_reads_only_plans_own_help(self):
        self.assertTrue(P.plan_supported(PLAN_HELP))
        self.assertFalse(P.plan_supported(PARENT_HELP))
        self.assertFalse(P.plan_supported("Usage:\n  databricks bundle plan [flags]\n"))

    def test_a_plan_help_that_fails_or_isnt_plans_stops_the_check(self):
        # A failing `bundle plan
        # --help` turned planning off, so a pending delete passed unplanned.
        # No fallback now. The CLI at 1.17.0 and 1.30.0 both have plan,
        # and a CLI without it (its help is the bundle group's) fails too.
        no_output = "Usage:\n  databricks bundle plan [flags]\n"
        for call, words in (
            ((1, "", "Error: exec format error"), "exited 1: Error: exec format error"),
            ((1, PLAN_HELP, ""), "exited 1"),
            ((-9, "", ""), "exited -9"),
            ((0, "", ""), "didn't print plan's own help"),
            ((0, no_output, ""), "didn't print plan's own help"),
            ((0, PARENT_HELP, ""), "didn't print plan's own help"),
        ):
            with self.subTest(call=call):
                delete = {"plan": {"resources.jobs.j": {"action": "delete"}}}
                cli = FakeCli({"apps": {"plan": delete}}, help_call=call)
                with tempfile.TemporaryDirectory() as tmp:
                    checker = P.Checker(
                        "dev",
                        Path(tmp),
                        run_cli=cli,
                        run_local=lambda step, timeout: None,
                        environ={},
                    )
                    with self.assertRaises(P.CallFailed) as cm:
                        with contextlib.redirect_stdout(io.StringIO()):
                            checker.run([BY_KEY["apps"]])
                self.assertIn("`databricks bundle plan --help`", str(cm.exception))
                self.assertIn(words, str(cm.exception))
                self.assertEqual(cli.verbs("apps"), [])


class TestStateListAgain(unittest.TestCase):
    def test_a_file_added_or_rewritten_during_the_check_fails(self):
        for over in (
            {"state_after": ["deployment.json", "resources.json", "terraform.tfstate"]},
            {"state_after": ["deployment.json"]},
            {"state_after_newer": True},
        ):
            with self.subTest(over=over):
                got, *_ = _check(keys=("apps",), overrides={"apps": over})
                self.assertFalse(got["apps"].passed)
                self.assertIs(got["apps"].state_unchanged, False)
                self.assertIn("state list changed", got["apps"].problems[0])

    def test_the_same_list_twice_passes(self):
        got, *_ = _check(keys=("apps",))
        self.assertIs(got["apps"].state_unchanged, True)


class TestTargetsAndOutput(unittest.TestCase):
    def test_each_target_checks_the_bundles_it_deploys_in_deploy_order(self):
        self.assertEqual(
            [b.key for b in P.bundles_for("dev")], [b.key for b in BUNDLES]
        )
        for target in ("staging", "prod"):
            with self.subTest(target=target):
                keys = [b.key for b in P.bundles_for(target)]
                self.assertEqual(len(keys), 13)
                self.assertNotIn("ontobricks", keys)

    def test_the_out_folder_keeps_each_calls_json(self):
        _, _, _, saved = _check(keys=("apps",))
        self.assertEqual(
            saved,
            [
                "apps.log",
                "apps.plan.json",
                "apps.state-after.json",
                "apps.state-before.json",
                "apps.validate.json",
            ],
        )

    def _tree(self, *without):
        """bundle_registry.BUNDLES_ROOT on a tree with every bundle but `without`."""
        import bundle_registry as R

        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name) / "bundles"
        for key in R.DEPLOY_ORDER:
            if key not in without:
                (root / key).mkdir(parents=True)
        patcher = mock.patch.object(R, "BUNDLES_ROOT", root)
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_an_absent_optional_bundle_is_skipped_with_one_line(self):
        # The release copy leaves demos out, as deploy_all skips it.
        self._tree("demos")
        cli = FakeCli()
        code, stdout, table, data = self._main(cli, target="dev")
        self.assertEqual(code, 0, stdout)
        keys = [r["key"] for r in data["bundles"]]
        self.assertEqual(keys, [b.key for b in BUNDLES if b.key != "demos"])
        self.assertEqual(stdout.count("Not in this tree (optional): demos\n"), 1)
        self.assertEqual(cli.verbs("demos"), [])

    def test_a_missing_required_bundle_fails_before_any_call(self):
        self._tree("apps", "demos")
        cli = FakeCli()
        code, stdout, table, data = self._main(cli, target="dev")
        self.assertEqual(code, 1)
        self.assertIsNone(data)
        self.assertEqual(cli.calls, [])
        self.assertIn("::error title=Pre-deploy check::no folder for apps (", stdout)
        self.assertIn("**FAILED**: no folder for apps (", table)

    def _main(self, cli, target="prod"):
        with tempfile.TemporaryDirectory() as tmp:
            summary = Path(tmp) / "summary.md"
            out = Path(tmp) / "out"

            def factory(target, out_dir, timeout):
                return P.Checker(
                    target,
                    out_dir,
                    run_cli=cli,
                    run_local=lambda step, timeout: None,
                    environ={},
                )

            with mock.patch.dict(os.environ, {"GITHUB_STEP_SUMMARY": str(summary)}):
                with contextlib.redirect_stdout(io.StringIO()) as stdout:
                    code = P.main(
                        ["--target", target, "--out", str(out)], checker_factory=factory
                    )
            data = (
                json.loads((out / "summary.json").read_text())
                if (out / "summary.json").exists()
                else None
            )
            return code, stdout.getvalue(), summary.read_text(), data

    def test_one_failed_bundle_fails_the_run_after_every_bundle_is_checked(self):
        cli = FakeCli(
            {"jobs": {"plan": {"plan": {"resources.jobs.old": {"action": "delete"}}}}}
        )
        code, stdout, table, data = self._main(cli)
        self.assertEqual(code, 1)
        self.assertEqual(len(data["bundles"]), 13)
        self.assertEqual(
            [r["key"] for r in data["bundles"] if not r["passed"]], ["jobs"]
        )
        self.assertEqual(data["cli_version"], "1.17.0")
        self.assertIn("**FAILED** for 1 of 13 bundles: nothing was deployed.", table)
        self.assertIn("- FAIL: the plan would delete resources.jobs.old", table)
        self.assertIn(
            "::error title=Pre-deploy check (jobs)::the plan would delete resources.jobs.old",
            stdout,
        )
        # Every bundle after the failing one was still checked.
        self.assertIn("bundle plan", cli.verbs("observability"))

    def test_all_passing_exits_0_and_lists_the_creates(self):
        cli = FakeCli(
            {
                "mlflow": {
                    "resources": {"experiments": {"e": {}}},
                    "plan": {"plan": {"resources.experiments.e": {"action": "create"}}},
                }
            }
        )
        code, _, table, data = self._main(cli)
        self.assertEqual(code, 0)
        self.assertIn("Passed for all 13 bundles.", table)
        self.assertIn("- create resources.experiments.e", table)
        self.assertTrue(data["plan_supported"])

    def test_no_cli_version_fails_before_any_bundle(self):
        code, stdout, table, data = self._main(FakeCli(version="garbage"))
        self.assertEqual(code, 1)
        self.assertIsNone(data)
        self.assertIn("**FAILED**", table)
        self.assertIn("::error title=Pre-deploy check::", stdout)


@unittest.skipUnless(
    WORKFLOWS.is_dir(), "no CI in this copy: release archives leave .github/ out"
)
class TestDeployWorkflowRunsTheCheck(unittest.TestCase):
    def setUp(self):
        workflow = yaml.safe_load((WORKFLOWS / "deploy.yml").read_text())
        self.steps = workflow["jobs"]["deploy"]["steps"]
        self.names = [s.get("name", "") for s in self.steps]

    def _index(self, prefix: str) -> int:
        return next(i for i, n in enumerate(self.names) if n.startswith(prefix))

    def test_the_check_runs_after_the_tools_and_before_the_deploy(self):
        check = self._index("Pre-deploy check")
        deploy = self._index("Deploy (the laptop path")
        for before in (
            "Build reviewer frontend",
            "Setup deploy tools",
            "Export bundle variables",
            "Check no registry credential",
            "Check the extra arguments",
        ):
            with self.subTest(before=before):
                self.assertLess(self._index(before), check)
        # Only the artifact and the stop come between the check and the deploy.
        self.assertEqual(
            self.names[check + 1 : deploy],
            [
                "Keep the pre-deploy check's JSON with the run",
                "Stop unless the pre-deploy check passed",
            ],
        )

    def test_the_check_step_runs_only_the_script(self):
        step = self.steps[self._index("Pre-deploy check")]
        self.assertEqual(
            step["run"].strip(),
            'python3 scripts/cd_precheck.py --target "$PRECHECK_TARGET" --out "$RUNNER_TEMP/cd-precheck"',
        )
        self.assertNotIn("databricks", step["run"])
        self.assertEqual(step["env"]["PRECHECK_TARGET"], "${{ inputs.target }}")
        self.assertEqual(step["id"], "precheck")
        self.assertIs(step["continue-on-error"], True)
        self.assertEqual(step["if"], "inputs.args != '--stop-apps'")

    def test_the_check_signs_in_exactly_as_the_deploy_does(self):
        check = self.steps[self._index("Pre-deploy check")]["env"]
        deploy = self.steps[self._index("Deploy (the laptop path")]["env"]
        creds = {k: v for k, v in deploy.items() if k.startswith("DATABRICKS_")}
        self.assertEqual(len(creds), 6)
        self.assertEqual(
            {k: v for k, v in check.items() if k.startswith("DATABRICKS_")}, creds
        )

    def test_a_failed_check_keeps_its_json_and_stops_the_job_before_the_deploy(self):
        keep = self.steps[self._index("Keep the pre-deploy check's JSON")]
        stop = self.steps[self._index("Stop unless the pre-deploy check passed")]
        security = yaml.safe_load((WORKFLOWS / "security.yml").read_text())
        pinned = {
            s["uses"]
            for job in security["jobs"].values()
            for s in job.get("steps", [])
            if "upload-artifact" in str(s.get("uses", ""))
        }
        self.assertEqual({keep["uses"]}, pinned)
        self.assertEqual(keep["with"]["path"], "${{ runner.temp }}/cd-precheck")
        self.assertIn("${{ github.run_attempt }}", keep["with"]["name"])
        self.assertEqual(keep["if"], "inputs.args != '--stop-apps'")
        self.assertEqual(
            stop["if"],
            "inputs.args != '--stop-apps' && steps.precheck.outcome != 'success'",
        )
        self.assertNotIn("continue-on-error", stop)
        for outcome in ("failure", "skipped", ""):
            with self.subTest(outcome=outcome):
                proc = subprocess.run(
                    ["bash", "-c", stop["run"]],
                    capture_output=True,
                    text=True,
                    env={
                        "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
                        "OUTCOME": outcome,
                    },
                )
                self.assertEqual(proc.returncode, 1)
                self.assertIn("nothing deploys", proc.stdout)

    def test_only_the_stop_apps_job_skips_it(self):
        cd = yaml.safe_load((WORKFLOWS / "cd.yml").read_text())
        args = {
            key: job["with"]["args"]
            for key, job in cd["jobs"].items()
            if job.get("uses") == "./.github/workflows/deploy.yml"
        }
        self.assertEqual(args.pop("stop-staging"), "--stop-apps")
        self.assertEqual(set(args.values()), {"${{ inputs.args || '' }}"})


if __name__ == "__main__":
    unittest.main()
