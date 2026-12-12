"""The apps bundle's agent_prompt step.

  python3 -m pytest scripts/tests/test_agent_prompt_step.py

CD makes the agent's prompt resolve @champion, as the deployer, before the
agent rolls; the agent only reads the registry (agent_app/agent/graph.py,
pinned by agent_app/tests/test_prompt_bootstrap_read_only.py). What these pin,
all offline:
  * register_agent_prompt.py --ensure: an existing @champion is never moved
    and nothing is written; a missing one is aliased from the legacy
    @production, else registered from system_prompt.md; a read it can't make
    (PERMISSION_DENIED) writes nothing and fails; output carries versions,
    never template text; a failure is one line, class + error code, never
    the exception's message.
  * Runner.ensure_agent_prompt: the target's prompt name, as this process's
    identity, checked exit; a plain reason when mlflow isn't installed.
  * deploy_all: the step is the apps bundle's, before its upload and roll; a
    failure is deferred to the end (CD red, the later bundles still deploy).
  * the name and aliases are the agent's own.
  * factory_preview never runs it (also DeployOrderTest in
    test_factory_preview.py).
"""

from __future__ import annotations

import io
import os
import re
import subprocess
import sys
import unittest
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest import mock

_SCRIPTS_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, _SCRIPTS_DIR)

import _deploy_lib as L  # noqa: E402
import bundle_registry as R  # noqa: E402
import deploy_all as D  # noqa: E402
import register_agent_prompt as RP  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
NAME = "cat.lakercm_dev.agent_system_prompt"
# A template no log line may ever carry.
TEMPLATE = "SENTINEL-TEMPLATE-TEXT you are the LakeRCM agent {{first_name}}"


class _Missing(Exception):
    def __init__(self, code):
        super().__init__(f"{code}: no such thing")
        self.error_code = code


class FakeClient:
    """MlflowClient's three prompt calls --ensure makes, with a call log."""

    def __init__(self, aliases=None, *, raises=None, next_version=3):
        self.aliases = dict(aliases or {})
        self.raises = dict(raises or {})
        self.next_version = next_version
        self.calls: list[tuple] = []

    def get_prompt_version_by_alias(self, name, alias):
        self.calls.append(("get", name, alias))
        if alias in self.raises:
            raise self.raises[alias]
        v = self.aliases.get(alias)
        return None if v is None else SimpleNamespace(version=str(v), template=TEMPLATE)

    def set_prompt_alias(self, name, alias, version):
        self.calls.append(("alias", name, alias, version))
        self.aliases[alias] = version

    def register_prompt(self, *, name, template, commit_message):
        self.calls.append(("register", name, template, commit_message))
        return SimpleNamespace(version=str(self.next_version), template=template)

    def writes(self):
        return [c for c in self.calls if c[0] != "get"]


def _ensure(client):
    lines: list[str] = []
    result = RP.ensure_champion(client, NAME, TEMPLATE, log=lines.append)
    return result, lines


class EnsureTest(unittest.TestCase):
    def test_an_existing_champion_is_left_alone(self):
        # Dev today: champion=1, and @candidate / @production may exist too.
        client = FakeClient({"champion": 1, "production": 7, "candidate": 2})
        result, lines = _ensure(client)
        self.assertEqual(result, {"action": "unchanged", "version": 1})
        self.assertEqual(client.writes(), [])
        self.assertEqual(client.calls, [("get", NAME, "champion")])
        self.assertEqual(lines, [f"agent_prompt: {NAME}@champion=1 unchanged"])

    def test_it_never_moves_champion_even_when_production_differs(self):
        # A promotion or rollback set champion=5; production still says 2.
        client = FakeClient({"champion": 5, "production": 2})
        result, _ = _ensure(client)
        self.assertEqual(result["version"], 5)
        self.assertEqual(client.aliases["champion"], 5)
        self.assertEqual(client.writes(), [])

    def test_a_missing_champion_takes_productions_version(self):
        client = FakeClient({"production": 4})
        result, lines = _ensure(client)
        self.assertEqual(result, {"action": "aliased_from_legacy", "version": 4})
        self.assertEqual(client.writes(), [("alias", NAME, "champion", 4)])
        self.assertIn("v4", lines[0])

    def test_with_neither_it_registers_the_file_and_aliases_champion(self):
        client = FakeClient({}, next_version=1)
        result, lines = _ensure(client)
        self.assertEqual(result, {"action": "registered", "version": 1})
        self.assertEqual(
            client.writes(),
            [
                ("register", NAME, TEMPLATE, RP.ENSURE_COMMIT_MESSAGE),
                ("alias", NAME, "champion", 1),
            ],
        )
        self.assertIn("registered v1", lines[0])

    def test_missing_error_codes_count_as_missing(self):
        for code in ("RESOURCE_DOES_NOT_EXIST", "NOT_FOUND"):
            with self.subTest(code=code):
                client = FakeClient(
                    {"production": 2}, raises={"champion": _Missing(code)}
                )
                result, _ = _ensure(client)
                self.assertEqual(result["action"], "aliased_from_legacy")

    def test_a_read_it_cant_make_writes_nothing_and_raises(self):
        for alias in ("champion", "production"):
            with self.subTest(failing=alias):
                denied = _Missing("PERMISSION_DENIED")
                client = FakeClient({}, raises={alias: denied})
                with self.assertRaises(_Missing):
                    _ensure(client)
                self.assertEqual(client.writes(), [])
        # INVALID_PARAMETER_VALUE isn't "missing" on UC (only file/sql
        # registries use it for a missing alias): raise, don't register.
        client = FakeClient(
            {}, raises={"champion": _Missing("INVALID_PARAMETER_VALUE")}
        )
        with self.assertRaises(_Missing):
            _ensure(client)
        self.assertEqual(client.writes(), [])

    def test_no_branch_logs_the_template(self):
        for aliases in ({"champion": 1}, {"production": 2}, {}):
            with self.subTest(aliases=aliases):
                _, lines = _ensure(FakeClient(aliases))
                self.assertTrue(lines)
                for line in lines:
                    self.assertNotIn("SENTINEL", line)
                    self.assertNotIn("{{first_name}}", line)


class EnsureCliTest(unittest.TestCase):
    """main() --ensure, with a fake mlflow module (no MLflow call is made)."""

    def _main(self, argv, client=None, *, client_raises=None, err=None):
        fake = ModuleType("mlflow")
        fake.MlflowClient = mock.Mock(
            return_value=client or FakeClient({"champion": 1}),
            side_effect=client_raises,
        )
        template = Path(self.enterContext(_tmpdir())) / "system_prompt.md"
        template.write_text(TEMPLATE, encoding="utf-8")
        out = io.StringIO()
        with (
            mock.patch.dict(sys.modules, {"mlflow": fake}),
            mock.patch.object(
                sys,
                "argv",
                ["register_agent_prompt.py", "--template", str(template)] + argv,
            ),
            mock.patch("sys.stdout", out),
            mock.patch("sys.stderr", err if err is not None else sys.stderr),
        ):
            code = RP.main()
        return code, out.getvalue(), fake.MlflowClient

    def _failed(self, exc, **kw):
        """--ensure's whole output and stderr when reading @champion raises `exc`."""
        err = io.StringIO()
        client = FakeClient({}, raises={"champion": exc})
        code, out, _ = self._main(
            ["--ensure", "--prompt-name", NAME], client, err=err, **kw
        )
        self.assertEqual(code, 1)
        self.assertEqual(client.writes(), [])
        return out, err.getvalue()

    def test_a_rest_exception_is_one_line_with_no_message(self):
        # The reviewer's probe. A real MLflow RestException whose backend
        # message has a newline and template text: one line, class + code.
        from mlflow.exceptions import RestException

        exc = RestException(
            {
                "error_code": "PERMISSION_DENIED",
                "message": f"User lacks EXECUTE.\nTemplate was: {TEMPLATE}",
            }
        )
        self.assertIn("\n", str(exc))
        self.assertIn("SENTINEL", str(exc))
        out, err = self._failed(exc)
        self.assertEqual(
            out.splitlines(),
            [
                f"agent_prompt: ensure {NAME}@champion",
                f"agent_prompt: FAILED on {NAME}: RestException PERMISSION_DENIED",
            ],
        )
        for text in (out, err):
            self.assertNotIn("SENTINEL", text)
            self.assertNotIn("{{first_name}}", text)
            self.assertNotIn("EXECUTE", text)
        self.assertEqual(err, "")

    def test_a_plain_exception_gives_its_class_and_none(self):
        out, err = self._failed(RuntimeError(f"boom\n{TEMPLATE}"))
        self.assertEqual(
            out.splitlines()[1:],
            [f"agent_prompt: FAILED on {NAME}: RuntimeError none"],
        )
        self.assertNotIn("SENTINEL", out + err)
        self.assertNotIn("boom", out + err)

    def test_an_error_code_not_shaped_like_one_is_none(self):
        # A non-MLflow exception's error_code is backend text too: kept only
        # when it looks like an ErrorCode name.
        for bad in (f"PERMISSION_DENIED\n{TEMPLATE}", "denied: see docs", "", 403):
            with self.subTest(error_code=bad):
                exc = RuntimeError("x")
                exc.error_code = bad
                out, _ = self._failed(exc)
                self.assertEqual(
                    out.splitlines()[1:],
                    [f"agent_prompt: FAILED on {NAME}: RuntimeError none"],
                )

    def test_a_client_that_cant_be_built_is_the_same_one_line(self):
        err = io.StringIO()
        code, out, _ = self._main(
            ["--ensure", "--prompt-name", NAME],
            client_raises=ValueError(f"bad host\n{TEMPLATE}"),
            err=err,
        )
        self.assertEqual(code, 1)
        self.assertEqual(
            out.splitlines()[1:],
            [f"agent_prompt: FAILED on {NAME}: ValueError none"],
        )
        self.assertNotIn("SENTINEL", out + err.getvalue())
        self.assertNotIn("Traceback", err.getvalue())

    def test_ensure_reads_uc_as_the_ambient_identity(self):
        code, out, cls = self._main(["--ensure", "--prompt-name", NAME])
        self.assertEqual(code, 0)
        cls.assert_called_once_with(
            tracking_uri="databricks", registry_uri="databricks-uc"
        )
        self.assertIn(f"{NAME}@champion=1 unchanged", out)
        self.assertNotIn("SENTINEL", out)
        # No chars count, file path or message lines on the ensure path.
        self.assertNotIn("chars)", out)

    def test_a_failure_is_one_line_and_exit_1(self):
        out, _ = self._failed(_Missing("PERMISSION_DENIED"))
        self.assertEqual(
            out.splitlines()[1:],
            [f"agent_prompt: FAILED on {NAME}: _Missing PERMISSION_DENIED"],
        )
        self.assertNotIn("no such thing", out)  # the message is left out
        self.assertNotIn("SENTINEL", out)

    def test_dry_run_makes_no_mlflow_call(self):
        code, out, cls = self._main(["--ensure", "--dry-run", "--prompt-name", NAME])
        self.assertEqual(code, 0)
        cls.assert_not_called()
        self.assertIn("DRY RUN", out)

    def test_ensure_takes_no_alias(self):
        with (
            mock.patch("sys.stderr", io.StringIO()),
            self.assertRaises(SystemExit) as e,
        ):
            self._main(["--ensure", "--alias", "candidate", "--prompt-name", NAME])
        self.assertEqual(e.exception.code, 2)


def _tmpdir():
    import tempfile

    return tempfile.TemporaryDirectory()


def _runner(*, dry_run=False):
    cfg = SimpleNamespace(target="dev", catalog="cat", schema="lakercm_dev")
    with mock.patch.object(L, "_workspace_client", return_value=object()):
        return L.Runner(cfg, dry_run=dry_run)


class RunnerTest(unittest.TestCase):
    def test_it_runs_ensure_for_the_targets_prompt_and_checks_the_exit(self):
        r = _runner()
        with (
            mock.patch.object(L.subprocess, "run") as run,
            mock.patch("sys.stdout", io.StringIO()),
        ):
            r.ensure_agent_prompt()
        (call,) = run.call_args_list
        self.assertEqual(
            call.args[0],
            [
                sys.executable,
                str(REPO / "scripts" / "register_agent_prompt.py"),
                "--ensure",
                "--prompt-name",
                NAME,
            ],
        )
        self.assertIs(call.kwargs["check"], True)
        # No --profile and no --alias: the deploy's own identity, champion only.
        self.assertNotIn("--profile", call.args[0])
        self.assertNotIn("--alias", call.args[0])

    def test_dry_run_makes_no_call(self):
        r = _runner(dry_run=True)
        with (
            mock.patch.object(L.subprocess, "run") as run,
            mock.patch("sys.stdout", io.StringIO()),
        ):
            r.ensure_agent_prompt()
        run.assert_not_called()

    def test_a_failed_exit_raises_runtime_error(self):
        r = _runner()
        with (
            mock.patch.object(
                L.subprocess, "run", side_effect=subprocess.CalledProcessError(1, ["x"])
            ),
            mock.patch("sys.stdout", io.StringIO()),
            self.assertRaises(RuntimeError) as e,
        ):
            r.ensure_agent_prompt()
        self.assertIn("exited 1", str(e.exception))
        self.assertIn(NAME, str(e.exception))

    def test_without_mlflow_it_gives_a_reason_not_a_traceback(self):
        import importlib.util

        r = _runner()
        with (
            mock.patch.object(importlib.util, "find_spec", return_value=None),
            mock.patch.object(L.subprocess, "run") as run,
            mock.patch("sys.stdout", io.StringIO()),
            self.assertRaises(RuntimeError) as e,
        ):
            r.ensure_agent_prompt()
        run.assert_not_called()
        self.assertIn("mlflow is not installed", str(e.exception))
        self.assertIn("setup-deploy-tools", str(e.exception))


class DispatchTest(unittest.TestCase):
    def _step(self, *, effect=None, skip=False):
        r = mock.Mock()
        r.ensure_agent_prompt.side_effect = effect
        args = SimpleNamespace(dry_run=False, skip_agent_prompt=skip)
        with mock.patch("sys.stdout", new_callable=io.StringIO) as out:
            got = D._run_step("agent_prompt", R.BY_KEY["apps"], r, None, "dev", args)
        self.assertIsNone(got)  # never skips the apps bundle
        return r, args, out.getvalue()

    def test_a_pass_records_nothing(self):
        r, args, _ = self._step()
        r.ensure_agent_prompt.assert_called_once_with()
        self.assertEqual(D.deferred_failures(args), [])

    def test_a_failure_is_recorded_for_the_end_not_raised(self):
        _, args, out = self._step(effect=RuntimeError("agent_prompt: exited 1"))
        self.assertEqual(D.deferred_failures(args), ["agent_prompt: exited 1"])
        self.assertIn("ERROR: agent_prompt: exited 1", out)
        self.assertIn("exits 1 at the end", out)

    def test_skip_makes_no_call(self):
        r, args, _ = self._step(skip=True)
        r.ensure_agent_prompt.assert_not_called()
        self.assertEqual(D.deferred_failures(args), [])

    def test_the_flag_parses(self):
        ap_args = ["deploy_all.py", "--target", "dev", "--skip-agent-prompt"]
        with (
            mock.patch.object(sys, "argv", ap_args),
            # CI runs under GITHUB_ACTIONS, where an unpinned target is refused.
            mock.patch.object(D, "pinned_target_error", return_value=None),
            mock.patch.object(D, "select_bundles", side_effect=SystemExit(7)) as sel,
            self.assertRaises(SystemExit),
        ):
            D.main()
        self.assertIs(sel.call_args.args[0].skip_agent_prompt, True)


class PlacementTest(unittest.TestCase):
    def test_it_is_the_apps_bundles_pre_step_and_no_one_elses(self):
        owners = [s.key for s in R.BUNDLES if "agent_prompt" in s.pre + s.post]
        self.assertEqual(owners, ["apps"])
        self.assertEqual(R.BY_KEY["apps"].targets, ())  # every target

    def test_after_the_experiment_and_before_the_upload_and_roll(self):
        pre = R.BY_KEY["apps"].pre
        self.assertLess(pre.index("preflight"), pre.index("agent_prompt"))
        self.assertLess(pre.index("traces_experiment_id"), pre.index("agent_prompt"))
        # start_stopped_staging_agent stays last (test_slot_experiments.py).
        self.assertEqual(pre[-1], "start_stopped_staging_agent")
        # pre steps run before deploy_bundle's upload; apps_deploy is a post.
        self.assertIn("apps_deploy", R.BY_KEY["apps"].post)

    def test_the_bundle_runs_it_before_its_deploy(self):
        calls: list[str] = []
        r = mock.Mock()
        r.ensure_agent_prompt.side_effect = lambda: calls.append("agent_prompt")
        r.bundle_deploy.side_effect = lambda: calls.append("bundle_deploy")
        r.apps_deploy.side_effect = lambda only: calls.append("apps_deploy")
        cfg = SimpleNamespace(traces_experiment_name="/Shared/lakercm/traces_dev")
        args = SimpleNamespace(
            dry_run=False,
            skip_validate=True,
            skip_preflight=True,
            skip_app_roll=False,
            skip_agent_prompt=False,
            skip_semantic_layer=True,
            skip_governance_layer=True,
            skip_reverse_cdf=True,
        )
        with (
            mock.patch.object(D, "load_config", return_value=cfg),
            mock.patch.object(D, "Runner", return_value=r),
            mock.patch.object(D, "apply_bundle_state_isolation"),
            mock.patch("sys.stdout", io.StringIO()),
        ):
            self.assertTrue(D.deploy_bundle(R.BY_KEY["apps"], "dev", args))
        self.assertEqual(calls, ["agent_prompt", "bundle_deploy", "apps_deploy"])


class TheAgentsOwnNamesTest(unittest.TestCase):
    def test_the_prompt_name_is_the_agents_default(self):
        graph = (REPO / "agent_app/agent/graph.py").read_text()
        self.assertIn(
            'f"{settings.catalog}.{settings.schema_name}.' + L.AGENT_PROMPT_LEAF + '"',
            graph,
        )
        # No bundle points the agent at another prompt.
        for path in sorted((REPO / "bundles").rglob("*.yml")):
            with self.subTest(path=path.relative_to(REPO)):
                self.assertNotIn("LAKERCM_PROMPT_NAME", path.read_text())

    def test_the_aliases_are_the_agents(self):
        import yaml

        doc = yaml.safe_load(
            (REPO / "bundles/apps/resources/agent_app.yml").read_text()
        )
        values = {
            str(env.get("value"))
            for app in doc["resources"]["apps"].values()
            for env in app.get("config", {}).get("env", [])
            if env.get("name") == "LAKERCM_CHAMPION_ALIAS"
        }
        self.assertEqual(values, {RP.CHAMPION_ALIAS})
        graph = (REPO / "agent_app/agent/graph.py").read_text()
        self.assertIn(f'os.getenv("LAKERCM_PROMPT_ALIAS", "{RP.LEGACY_ALIAS}")', graph)


class SlotsNeverRunItTest(unittest.TestCase):
    """factory_preview deploys as the owner user, who could write dev's shared
    prompt: it must never run the step."""

    def test_factory_preview_has_no_path_to_it(self):
        src = (REPO / "scripts/factory_preview.py").read_text()
        for needle in ("ensure_agent_prompt", "register_agent_prompt", "agent_prompt"):
            with self.subTest(needle=needle):
                self.assertNotIn(needle, src)
        # It doesn't dispatch deploy_all's steps at all.
        self.assertIsNone(re.search(r"^\s*(from|import) deploy_all\b", src, re.M))
        self.assertNotIn("_run_step", src)


class DeployToolsInstallMlflowTest(unittest.TestCase):
    """CD's deploy tools install the mlflow the step imports, at the agent's
    version: without it every CD fails the step ("mlflow is not installed")."""

    def test_setup_deploy_tools_pins_the_agents_mlflow_skinny(self):
        action = REPO / ".github/actions/setup-deploy-tools/action.yml"
        if not action.exists():
            self.skipTest("no CI in this copy: release archives leave .github/ out")
        (agent_pin,) = re.findall(
            r"^mlflow(?:\[[^\]]*\])?==(\S+)$",
            (REPO / "agent_app/requirements.txt").read_text(),
            re.M,
        )
        pins = re.findall(r'"mlflow-skinny==([^"]+)"', action.read_text())
        self.assertEqual(pins, [agent_pin])
        # The skinny build only: full mlflow pulls the tracking server's deps.
        self.assertNotRegex(action.read_text(), r'"mlflow(\[[^\]]*\])?==')


if __name__ == "__main__":
    unittest.main()
