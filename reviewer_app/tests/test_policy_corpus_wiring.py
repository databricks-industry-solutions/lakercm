"""The policy corpus's reviewer wiring.

services/policy_corpus.py is tested on its own in test_policy_corpus.py. This
file pins how the reviewer app calls it and what the bundle gives it:

  * main.py's lifespan runs the boot load right after `alembic upgrade head`
    (which creates public.policy_chunks) and before anything else touches
    Lakebase, with the app's WorkspaceClient;
  * /health carries the load's status under details.policy_corpus, from memory,
    and a failed load doesn't change the reviewer's own status;
  * the reviewer app has a CAN_QUERY resource on the embedding endpoint, the
    materializer takes the model name from it, and that name is the agent's
    query-embedding default, so stored and query vectors come from one model;
  * DEPLOYER_SP_CLIENT_ID is the identity that deployed the bundle.

Run from the repo root:
    python3 -m pytest reviewer_app/tests/test_policy_corpus_wiring.py
"""

from __future__ import annotations

import ast
import asyncio
import re
import sys
import types
import unittest
from pathlib import Path
from unittest.mock import MagicMock

_REVIEWER_DIR = Path(__file__).resolve().parents[1]
_REPO_ROOT = _REVIEWER_DIR.parent
if str(_REVIEWER_DIR) not in sys.path:
    sys.path.insert(0, str(_REVIEWER_DIR))

from tests._isolation import IsolatedModules  # noqa: E402

_ISOLATION = IsolatedModules()
health = None
deps = None
pc = None

APP_YML = _REPO_ROOT / "bundles" / "apps" / "resources" / "app.yml"
MAIN = _REVIEWER_DIR / "main.py"
_EMBEDDING_DEFAULT = re.compile(
    r'os\.getenv\(\s*"LAKERCM_EMBEDDING_ENDPOINT"\s*,\s*"([^"]+)"\s*\)'
)


def _install_config_stub() -> None:
    cfg = types.ModuleType("config")

    class _Settings:
        catalog = "test_catalog"
        lakercm_schema = "test_schema"
        # Required by services.lakehouse_db at import time (routes.health ->
        # dependencies -> lakehouse_db); this test never reads them.
        auto_verdict_threshold = 0.85
        automated_reviewer_email = "<automated>"

    cfg.settings = _Settings()  # type: ignore[attr-defined]
    sys.modules["config"] = cfg


def setUpModule():
    global health, deps, pc
    _ISOLATION.start(purge_first_party=True)
    _install_config_stub()
    import dependencies as _deps
    import routes.health as _health
    import services.policy_corpus as _pc

    health, deps, pc = _health, _deps, _pc


def tearDownModule():
    _ISOLATION.stop()


def _db():
    db = MagicMock()
    db.health_check.return_value = True
    db.gold_sync_available.return_value = True
    return db


def _reviewer_app() -> dict:
    import yaml

    doc = yaml.safe_load(APP_YML.read_text())
    return doc["resources"]["apps"]["lakercm_app"]


class HealthPolicyCorpusTest(unittest.TestCase):
    def setUp(self):
        self._saved = dict(pc._STATUS)
        deps.ingest_poll = None

    def tearDown(self):
        with pc._STATUS_LOCK:
            pc._STATUS.clear()
            pc._STATUS.update(self._saved)

    def _health(self):
        response = asyncio.run(health.health_check(db=_db(), workspace=MagicMock()))
        return response.status, response.details

    def test_before_the_boot_load_the_block_says_not_run(self):
        with pc._STATUS_LOCK:
            pc._STATUS.clear()
            pc._STATUS["status"] = "not_run"
        status, details = self._health()
        self.assertEqual(status, "healthy")
        self.assertEqual(details["policy_corpus"]["state"], "not_run")

    def test_a_loaded_corpus_is_ok_with_desired_against_loaded(self):
        pc._record(
            pc.MaterializeResult(
                status="loaded",
                desired_revision="a" * 64,
                desired_rows=15,
                loaded_revision="a" * 64,
                loaded_rows=15,
                embedding_model="databricks-gte-large-en",
            )
        )
        status, details = self._health()
        self.assertEqual(status, "healthy")
        block = details["policy_corpus"]
        self.assertEqual(block["state"], "ok")
        self.assertEqual(block["desired_revision"], block["loaded_revision"])
        self.assertEqual(block["loaded_rows"], 15)
        self.assertIsNotNone(block["last_success_at"])

    def test_a_failed_load_shows_but_leaves_the_reviewer_healthy(self):
        # The reviewer keeps serving; the corpus is the agent's.
        pc._record(
            pc.MaterializeResult(
                status="failed",
                error_class="embedding_unavailable",
                error="zero vector for POL-1",
            )
        )
        status, details = self._health()
        self.assertEqual(status, "healthy")
        block = details["policy_corpus"]
        self.assertEqual(block["state"], "degraded")
        self.assertEqual(block["error_class"], "embedding_unavailable")
        self.assertIsNotNone(block["last_error_at"])

    def test_a_grant_gap_is_degraded(self):
        pc._record(
            pc.MaterializeResult(
                status="current",
                grants_missing=[
                    {"label": "deployer", "role": "d", "lacking": ["INSERT"]}
                ],
            )
        )
        status, details = self._health()
        self.assertEqual(status, "healthy")
        self.assertEqual(details["policy_corpus"]["state"], "degraded")


class BootOrderTest(unittest.TestCase):
    """main.py: the boot load runs between Alembic and the first Lakebase user."""

    @classmethod
    def setUpClass(cls):
        tree = ast.parse(MAIN.read_text())
        cls.lifespan = next(
            n
            for n in ast.walk(tree)
            if isinstance(n, ast.AsyncFunctionDef) and n.name == "lifespan"
        )
        cls.tree = tree

    def _calls(self, dotted: str) -> list[ast.Call]:
        return [
            n
            for n in ast.walk(self.lifespan)
            if isinstance(n, ast.Call) and ast.unparse(n.func) == dotted
        ]

    def test_it_runs_once_right_after_alembic(self):
        (boot,) = self._calls("policy_corpus.run_at_boot")
        (alembic,) = self._calls("_run_alembic_upgrade")
        (db,) = self._calls("LakeRCMDatabase")
        self.assertLess(alembic.lineno, boot.lineno)
        self.assertLess(boot.lineno, db.lineno)

    def test_it_gets_the_app_s_workspace_client(self):
        (boot,) = self._calls("policy_corpus.run_at_boot")
        self.assertEqual(
            [ast.unparse(a) for a in boot.args], ["dependencies.workspace_client"]
        )
        # The module defaults stand: BOOT_TIMEOUT_S, and the grants from env.
        self.assertEqual(boot.keywords, [])

    def test_it_is_imported_from_the_services_package(self):
        imported = {
            (n.module, a.name)
            for n in ast.walk(self.tree)
            if isinstance(n, ast.ImportFrom)
            for a in n.names
        }
        self.assertIn(("services", "policy_corpus"), imported)


class BundleWiringTest(unittest.TestCase):
    def setUp(self):
        self.app = _reviewer_app()
        self.env = {e["name"]: e for e in self.app["config"]["env"]}
        self.resources = {r["name"]: r for r in self.app["resources"]}

    def test_the_reviewer_can_query_the_embedding_endpoint(self):
        endpoint = self.resources["embedding-endpoint"]["serving_endpoint"]
        self.assertEqual(endpoint["permission"], "CAN_QUERY")
        self.assertEqual(
            self.env["LAKERCM_EMBEDDING_ENDPOINT"],
            {"name": "LAKERCM_EMBEDDING_ENDPOINT", "value_from": "embedding-endpoint"},
        )

    def test_stored_and_query_vectors_come_from_one_model(self):
        # The agent filters `embedding_model = <its model>`, so a reviewer that
        # embedded with another one would leave the agent zero rows.
        name = self.resources["embedding-endpoint"]["serving_endpoint"]["name"]
        sources = [
            _REVIEWER_DIR / "services" / "policy_corpus.py",
            _REPO_ROOT / "agent_app" / "services" / "embeddings.py",
        ]
        for path in sources:
            with self.subTest(path=path.name):
                self.assertEqual(
                    _EMBEDDING_DEFAULT.findall(path.read_text()), [name], path
                )
        # The agent app doesn't set the variable, so its default is what it uses.
        import yaml

        agent = yaml.safe_load((APP_YML.parent / "agent_app.yml").read_text())[
            "resources"
        ]["apps"]["lakercm_agent_app"]
        self.assertNotIn(
            "LAKERCM_EMBEDDING_ENDPOINT", {e["name"] for e in agent["config"]["env"]}
        )

    def test_the_deployer_is_whoever_deployed_the_bundle(self):
        self.assertEqual(
            self.env["DEPLOYER_SP_CLIENT_ID"]["value"],
            "${workspace.current_user.userName}",
        )

    def test_a_slot_s_deployer_is_dropped(self):
        env = {
            "REVIEWER_SP_CLIENT_ID": "reviewer-sp",
            "DEPLOYER_SP_CLIENT_ID": "someone@example.com",
        }
        for endpoint, deployer in (
            ("projects/lakercm/branches/pv2/endpoints/primary", ""),
            ("projects/lakercm/branches/dev/endpoints/primary", "someone@example.com"),
            ("projects/lakercm/branches/prod/endpoints/primary", "someone@example.com"),
        ):
            with self.subTest(endpoint=endpoint):
                grants = pc.grant_roles_from_env({**env, "ENDPOINT_NAME": endpoint})
                self.assertEqual(
                    [(g.label, g.role, g.required) for g in grants],
                    [("reviewer", "reviewer-sp", True), ("deployer", deployer, False)],
                )


if __name__ == "__main__":
    unittest.main()
