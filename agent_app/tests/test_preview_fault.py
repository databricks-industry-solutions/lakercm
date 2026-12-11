"""The preview-only fault switch: on for a preview slot's agent app, never else.

LAKERCM_PREVIEW_FAULT (services/preview_fault.py) makes the agent fail on
purpose, so a live test on a preview slot can show a real failure state:
checkpointer_init (the agent serves, conversations ephemeral) and startup (the
app never reaches RUNNING). These tests cover:
  - the gate: off by default; honored only when the platform-set
    DATABRICKS_APP_NAME is lakercm-agent-pv1..pv3; ignored on dev, prod, a
    near-miss name or no name, whatever the value; unknown values ignored;
  - the startup fault, in a real Uvicorn process: it exits non-zero before
    serving on a slot, and serves on dev with the same setting;
  - the bundle: the variable defaults to "none" and the agent app's env never
    sets DATABRICKS_APP_NAME, so dev and prod can't pass the gate.
The hooks in checkpointer.py and main.py are covered in
test_conversation_durability.py (TestPreviewFault).

Run from agent_app/:  python3 -m pytest tests/test_preview_fault.py
"""

from __future__ import annotations

import os
import socket
import subprocess
import sys
import textwrap
import time
import unittest
import urllib.request
from pathlib import Path
from unittest.mock import patch

_AGENT_APP_DIR = Path(__file__).resolve().parents[1]
_REPO = _AGENT_APP_DIR.parent
if str(_AGENT_APP_DIR) not in sys.path:
    sys.path.insert(0, str(_AGENT_APP_DIR))

from services import preview_fault as pf  # noqa: E402

_PF_LOGGER = "services.preview_fault"
_SLOTS = ("lakercm-agent-pv1", "lakercm-agent-pv2", "lakercm-agent-pv3")
# Every name that is not a slot's agent app: dev, prod, the reviewer apps, and
# names one character away from a slot.
_NOT_SLOTS = (
    "lakercm-agent-dev",
    "lakercm-agent-prod",
    "lakercm-agent",
    "lakercm-pv1",
    "lakercm-dev",
    "lakercm-agent-pv0",
    "lakercm-agent-pv4",
    "lakercm-agent-pv12",
    "lakercm-agent-pv1-dev",
    "dev-lakercm-agent-pv1",
    "xlakercm-agent-pv1",
    "lakercm-agent-pv1\n",
    " lakercm-agent-pv1",
    "LAKERCM-AGENT-PV1",
    "lakercm-agent-pvN",
    "",
)
_VALUES = (pf.FAULT_CHECKPOINTER_INIT, pf.FAULT_STARTUP)


def _env(fault=None, app=None) -> dict:
    env = {}
    if fault is not None:
        env[pf.ENV_FAULT] = fault
    if app is not None:
        env[pf.ENV_APP_NAME] = app
    return env


class _Fresh(unittest.TestCase):
    def setUp(self):
        self._warned = set(pf._warned)
        pf._warned.clear()

    def tearDown(self):
        pf._warned.clear()
        pf._warned.update(self._warned)


class TestGate(_Fresh):
    def test_off_by_default_everywhere(self):
        for app in (*_SLOTS, "lakercm-agent-dev", None):
            for fault in (None, "", "  ", "none"):
                with self.subTest(app=app, fault=fault):
                    with self.assertNoLogs(_PF_LOGGER, level="WARNING"):
                        self.assertIsNone(pf.active_fault(_env(fault, app)))

    def test_honored_on_each_preview_slot_agent_app(self):
        for app in _SLOTS:
            for fault in _VALUES:
                with self.subTest(app=app, fault=fault):
                    self.assertEqual(pf.active_fault(_env(fault, app)), fault)

    def test_ignored_outside_the_preview_slots_whatever_the_value(self):
        for app in _NOT_SLOTS:
            for fault in _VALUES:
                with self.subTest(app=app, fault=fault):
                    with self.assertLogs(_PF_LOGGER, level="WARNING") as logs:
                        self.assertIsNone(pf.active_fault(_env(fault, app)))
                    self.assertIn("ignored", logs.output[0])
                    pf._warned.clear()

    def test_ignored_with_no_app_name_at_all(self):
        # A local run or a test: the platform sets the name only on Apps.
        for fault in _VALUES:
            with self.subTest(fault=fault):
                with self.assertLogs(_PF_LOGGER, level="WARNING"):
                    self.assertIsNone(pf.active_fault(_env(fault)))

    def test_an_unknown_value_is_ignored_on_a_slot(self):
        for fault in ("crash", "CHECKPOINTER_INIT", "startup,checkpointer_init"):
            with self.subTest(fault=fault):
                with self.assertLogs(_PF_LOGGER, level="WARNING") as logs:
                    self.assertIsNone(pf.active_fault(_env(fault, "lakercm-agent-pv3")))
                self.assertIn("not one of", logs.output[0])

    def test_surrounding_whitespace_in_the_value_is_tolerated(self):
        env = _env(" checkpointer_init ", "lakercm-agent-pv3")
        self.assertEqual(pf.active_fault(env), pf.FAULT_CHECKPOINTER_INIT)

    def test_an_ignored_setting_warns_once_not_per_probe(self):
        env = _env(pf.FAULT_CHECKPOINTER_INIT, "lakercm-agent-dev")
        with self.assertLogs(_PF_LOGGER, level="WARNING") as logs:
            for _ in range(5):
                pf.active_fault(env)
        self.assertEqual(len(logs.records), 1)

    def test_reads_the_process_environment_by_default(self):
        env = _env(pf.FAULT_STARTUP, "lakercm-agent-pv1")
        with patch.dict(os.environ, env, clear=False):
            self.assertEqual(pf.active_fault(), pf.FAULT_STARTUP)
        with patch.dict(os.environ, {pf.ENV_APP_NAME: "lakercm-agent-dev"}):
            with self.assertLogs(_PF_LOGGER, level="WARNING"):
                os.environ[pf.ENV_FAULT] = pf.FAULT_STARTUP
                self.assertIsNone(pf.active_fault())


class TestHooks(_Fresh):
    def test_checkpointer_init_faulted_only_for_its_own_value_on_a_slot(self):
        cases = {
            (pf.FAULT_CHECKPOINTER_INIT, "lakercm-agent-pv3"): True,
            (pf.FAULT_STARTUP, "lakercm-agent-pv3"): False,
            ("none", "lakercm-agent-pv3"): False,
            (pf.FAULT_CHECKPOINTER_INIT, "lakercm-agent-dev"): False,
            (pf.FAULT_CHECKPOINTER_INIT, "lakercm-agent-prod"): False,
        }
        for (fault, app), expected in cases.items():
            with self.subTest(fault=fault, app=app):
                pf._warned.clear()
                with patch.dict(os.environ, _env(fault, app)):
                    if not expected:
                        self.assertIs(pf.checkpointer_init_faulted(), False)
                        continue
                    with self.assertLogs(_PF_LOGGER, level="WARNING") as logs:
                        self.assertIs(pf.checkpointer_init_faulted(), True)
                    self.assertIn("is on", logs.output[0])

    def test_startup_fault_raises_only_on_a_slot(self):
        with patch.dict(os.environ, _env(pf.FAULT_STARTUP, "lakercm-agent-pv2")):
            with self.assertLogs(_PF_LOGGER, level="ERROR"):
                with self.assertRaises(pf.PreviewFaultError):
                    pf.raise_if_startup_fault()
        for app in ("lakercm-agent-dev", "lakercm-agent-prod", None):
            with self.subTest(app=app):
                with patch.dict(os.environ, _env(pf.FAULT_STARTUP, app)):
                    if app is None:
                        os.environ.pop(pf.ENV_APP_NAME, None)
                    pf.raise_if_startup_fault()  # no raise
        with patch.dict(
            os.environ, _env(pf.FAULT_CHECKPOINTER_INIT, "lakercm-agent-pv2")
        ):
            pf.raise_if_startup_fault()  # the other fault doesn't stop startup


# --------------------------------------------------------------------------
# The startup fault in a real Uvicorn process
# --------------------------------------------------------------------------

# A minimal app with main.py's startup hook, run by Uvicorn as the Apps
# platform runs main:app. Importing main itself would compile every graph.
_APP_SCRIPT = textwrap.dedent("""
    import sys
    sys.path.insert(0, sys.argv[2])
    import uvicorn
    from fastapi import FastAPI
    from services.preview_fault import raise_if_startup_fault

    app = FastAPI()

    @app.on_event("startup")
    async def _preview_startup_fault():
        raise_if_startup_fault()

    @app.get("/health")
    async def health():
        return {"status": "healthy"}

    uvicorn.run(app, host="127.0.0.1", port=int(sys.argv[1]), log_level="info")
""")


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class TestStartupFaultInUvicorn(unittest.TestCase):
    def _launch(self, app_name: str, tmp: Path):
        script = tmp / "fault_app.py"
        script.write_text(_APP_SCRIPT)
        port = _free_port()
        env = {
            k: v
            for k, v in os.environ.items()
            if k not in (pf.ENV_FAULT, pf.ENV_APP_NAME)
        }
        env.update(_env(pf.FAULT_STARTUP, app_name))
        proc = subprocess.Popen(
            [sys.executable, str(script), str(port), str(_AGENT_APP_DIR)],
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
        return proc, port

    def setUp(self):
        import tempfile

        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)

    def tearDown(self):
        self._tmp.cleanup()

    def test_a_slot_exits_non_zero_before_serving(self):
        proc, _port = self._launch("lakercm-agent-pv3", self.tmp)
        try:
            out, _ = proc.communicate(timeout=60)
        finally:
            proc.kill()
        self.assertNotEqual(proc.returncode, 0, out)
        self.assertIn("Application startup failed", out)
        self.assertIn("PreviewFaultError", out)
        self.assertNotIn("Uvicorn running", out)

    def test_dev_serves_with_the_same_setting(self):
        proc, port = self._launch("lakercm-agent-dev", self.tmp)
        try:
            body, deadline = None, time.monotonic() + 60
            while body is None and time.monotonic() < deadline:
                if proc.poll() is not None:
                    break
                try:
                    with urllib.request.urlopen(
                        f"http://127.0.0.1:{port}/health", timeout=2
                    ) as response:
                        body = response.read().decode()
                except OSError:
                    time.sleep(0.2)
        finally:
            proc.terminate()
            out, _ = proc.communicate(timeout=30)
        self.assertEqual(body, '{"status":"healthy"}', out)
        self.assertIn("ignored", out)


# --------------------------------------------------------------------------
# The bundle that carries it
# --------------------------------------------------------------------------


def _yaml(path: Path):
    import yaml

    return yaml.safe_load(path.read_text()) or {}


# Every file that declares bundle targets: the shared dev/prod targets, and
# each bundle's own databricks.yml (the pv1..pv3 targets live in the apps one).
_TARGET_FILES = sorted(
    [
        *(_REPO / "bundles").glob("*/databricks.yml"),
        _REPO / "bundles" / "_shared" / "targets.yml",
    ]
)


def _targets():
    """(file, target name, target) for every target in every bundle file."""
    for path in _TARGET_FILES:
        for name, target in (_yaml(path).get("targets") or {}).items():
            yield path, name, target or {}


def _app_env_names(apps):
    """(app key, env name) for every env entry of a bundle `apps:` mapping."""
    for key, app in (apps or {}).items():
        for entry in ((app or {}).get("config") or {}).get("env") or []:
            yield key, entry.get("name")


class TestBundleWiring(unittest.TestCase):
    def test_the_fault_variable_defaults_to_off(self):
        variables = _yaml(_REPO / "bundles" / "_shared" / "variables.yml")
        self.assertEqual(
            variables["variables"]["agent_preview_fault"]["default"], "none"
        )
        doc = _yaml(_REPO / "bundles" / "apps" / "resources" / "agent_app.yml")
        env = doc["resources"]["apps"]["lakercm_agent_app"]["config"]["env"]
        entries = [e for e in env if e["name"] == pf.ENV_FAULT]
        self.assertEqual(
            entries, [{"name": pf.ENV_FAULT, "value": "${var.agent_preview_fault}"}]
        )

    def test_no_app_env_sets_the_app_name_the_gate_reads(self):
        # The platform injects DATABRICKS_APP_NAME from the app's real name. An
        # env entry for it, in an app resource, a target's resource override or
        # the agent's app.yaml, would let a dev or prod deploy pass the gate.
        resources = sorted((_REPO / "bundles" / "apps" / "resources").glob("*.yml"))
        self.assertTrue(resources)
        for path in resources:
            apps = (_yaml(path).get("resources") or {}).get("apps")
            for key, name in _app_env_names(apps):
                with self.subTest(path=path.name, app=key):
                    self.assertNotEqual(name, pf.ENV_APP_NAME)
        for path, target_name, target in _targets():
            apps = (target.get("resources") or {}).get("apps")
            for key, name in _app_env_names(apps):
                with self.subTest(
                    path=str(path.relative_to(_REPO)), target=target_name
                ):
                    self.assertNotEqual(name, pf.ENV_APP_NAME)
        app_yaml = _AGENT_APP_DIR / "app.yaml"
        self.assertTrue(app_yaml.exists())
        for entry in _yaml(app_yaml).get("env") or []:
            self.assertNotEqual(entry.get("name"), pf.ENV_APP_NAME)

    def test_no_target_sets_the_fault_variable(self):
        # The preview deploy sets it for one deploy (BUNDLE_VAR_agent_preview_fault
        # from scripts/factory_preview.sh --fault). No target pins it: not dev or
        # prod, and not a pvN slot either, so a plain redeploy is fault-off.
        seen = set()
        for path, name, target in _targets():
            seen.add(name)
            with self.subTest(path=str(path.relative_to(_REPO)), target=name):
                self.assertNotIn("agent_preview_fault", target.get("variables") or {})
        self.assertTrue({"dev", "prod"} <= seen, seen)


if __name__ == "__main__":
    unittest.main()
