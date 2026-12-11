"""DELETE /threads/{thread_id} deletes a thread only for its owner.

The reviewer app checks ownership before it calls this endpoint; the agent
repeats the check as a second line. These tests run main.py's real handler (cut
from its AST, as test_conversation_durability does for /health, because
importing main compiles every graph) against an in-memory public.conversations
and checkpointer, plus the helpers in services/thread_owner.py.
"""

from __future__ import annotations

import ast
import logging
import os
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

_AGENT_APP_DIR = Path(__file__).resolve().parents[1]
if str(_AGENT_APP_DIR) not in sys.path:
    sys.path.insert(0, str(_AGENT_APP_DIR))

from fastapi import FastAPI, HTTPException, Request  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from tests._isolation import IsolatedModules  # noqa: E402

ALICE = "alice@example.com"
BOB = "bob@example.com"
# What the Apps proxy forwards for an app-to-app call: the calling app's SP id.
REVIEWER_SP = "6f1c2a9e-0000-4000-8000-000000000001"
OTHER_SP = "0b7d3c11-0000-4000-8000-000000000002"  # some other authorized app
CONV = "conv-alice-1"

_ISOLATION = IsolatedModules()
thread_owner = None


def setUpModule():
    global thread_owner
    _ISOLATION.start(fresh=("services.thread_owner",))
    import importlib

    thread_owner = importlib.import_module("services.thread_owner")


def tearDownModule():
    _ISOLATION.stop()


class _FakeDB:
    """execute_query over (conversation_id, user_email) rows, answering the two
    queries in services/thread_owner.py by their WHERE clause."""

    def __init__(self, world):
        self.world = world
        self.queries: list[tuple[str, tuple]] = []
        self.fail = False

    def execute_query(self, query, params=None, fetch=True):
        flat = " ".join(query.split())
        self.queries.append((flat, params))
        if self.fail:
            raise RuntimeError("connection refused at 10.0.0.7")
        cid, email = params
        rows = self.world.rows
        if "AND user_email = %s" in flat:
            hit = any(row == (cid, email) for row in rows)
        elif "AND lower(user_email) <> lower(%s)" in flat:
            hit = any(c == cid and e.lower() != email.lower() for c, e in rows)
        else:  # pragma: no cover - a new query needs a new branch here
            raise AssertionError(f"unexpected query: {flat}")
        return [{"?column?": 1}] if hit else []


class _World:
    def __init__(self, rows, threads):
        self.rows = list(rows)
        self.threads = set(threads)
        self.deleted: list[str] = []
        self.db = _FakeDB(self)

    def delete_checkpointer_thread(self, thread_id):
        self.deleted.append(thread_id)
        self.threads.discard(thread_id)
        return {"status": "deleted", "method": "PostgresSaver.delete_thread"}


def _app(world) -> FastAPI:
    """main.py's delete_thread_endpoint, run as written."""
    main_py = _AGENT_APP_DIR / "main.py"
    tree = ast.parse(main_py.read_text())
    handler = next(
        node
        for node in tree.body
        if isinstance(node, ast.AsyncFunctionDef)
        and node.name == "delete_thread_endpoint"
    )
    handler.decorator_list = []
    namespace = {
        "HTTPException": HTTPException,
        "Request": Request,
        "logger": logging.getLogger("test_delete_thread_owner"),
        "delete_checkpointer_thread": world.delete_checkpointer_thread,
        # main.py's module-level get_db (services.lakehouse_db) opens a pool.
        "get_db": lambda: world.db,
    }
    module = ast.Module(body=[handler], type_ignores=[])
    exec(compile(module, str(main_py), "exec"), namespace)  # noqa: S102
    app = FastAPI()
    app.delete("/threads/{thread_id}")(namespace["delete_thread_endpoint"])
    return app


def _delete(world, thread_id=CONV, body=None, header=REVIEWER_SP, headers=None):
    if headers is None:
        headers = {"x-forwarded-email": header} if header else {}
    with TestClient(_app(world)) as client:
        return client.request(
            "DELETE", f"/threads/{thread_id}", headers=headers, json=body
        )


class TestTheEndpoint(unittest.TestCase):
    def setUp(self):
        env = patch.dict(os.environ, {"REVIEWER_SP_CLIENT_ID": REVIEWER_SP})
        env.start()
        self.addCleanup(env.stop)

    def test_the_owner_named_by_the_reviewer_app_deletes_the_thread(self):
        world = _World(rows=[(CONV, ALICE)], threads={CONV, "other"})
        resp = _delete(world, body={"user_email": ALICE})
        self.assertEqual(resp.status_code, 200)
        self.assertEqual(resp.json()["status"], "ok")
        self.assertEqual(resp.json()["checkpointer"]["status"], "deleted")
        self.assertEqual(world.deleted, [CONV])
        self.assertEqual(world.threads, {"other"})

    def test_another_users_email_is_404_and_the_thread_survives(self):
        world = _World(rows=[(CONV, ALICE)], threads={CONV})
        resp = _delete(world, body={"user_email": BOB})
        self.assertEqual(resp.status_code, 404)
        self.assertEqual(resp.json(), {"detail": "thread not found"})
        self.assertEqual(world.deleted, [])
        self.assertIn(CONV, world.threads)

    def test_no_owner_email_is_404(self):
        # An old reviewer app (header only, which the platform overwrites with
        # its SP id) is refused; the reviewer fails closed and keeps its rows.
        for body in (None, {}, {"user_email": "not-an-email"}):
            with self.subTest(body=body):
                world = _World(rows=[(CONV, ALICE)], threads={CONV})
                resp = _delete(world, body=body)
                self.assertEqual(resp.status_code, 404)
                self.assertEqual(world.deleted, [])
                self.assertEqual(world.db.queries, [])

    def test_another_app_principal_cant_name_an_owner(self):
        # Review s2354: only the reviewer app's SP may delegate.
        for headers in (
            {"x-forwarded-email": OTHER_SP},
            {"x-forwarded-preferred-username": OTHER_SP},
            {
                "x-forwarded-email": OTHER_SP,
                "x-forwarded-user": "4242@0000000000000000",
            },
        ):
            with self.subTest(headers=headers):
                world = _World(rows=[(CONV, ALICE)], threads={CONV})
                with self.assertLogs("test_delete_thread_owner", "WARNING") as logs:
                    resp = _delete(world, body={"user_email": ALICE}, headers=headers)
                self.assertEqual(resp.status_code, 404)
                self.assertEqual(world.deleted, [])
                self.assertIn(CONV, world.threads)
                self.assertEqual(world.db.queries, [])
                self.assertIn("untrusted_caller", logs.output[0])
                self.assertIn(OTHER_SP, logs.output[0])

    def test_no_identity_at_all_is_404(self):
        world = _World(rows=[(CONV, ALICE)], threads={CONV})
        resp = _delete(world, body={"user_email": ALICE}, headers={})
        self.assertEqual(resp.status_code, 404)
        self.assertEqual(world.deleted, [])
        self.assertEqual(world.db.queries, [])

    def test_an_unconfigured_reviewer_sp_trusts_no_body(self):
        # Fail closed: the reviewer's own delete is refused (it answers 502
        # "retry" and keeps its rows) rather than any caller being believed.
        for value in ("", "PENDING", "  "):
            with self.subTest(value=value):
                world = _World(rows=[(CONV, ALICE)], threads={CONV})
                with patch.dict(os.environ, {"REVIEWER_SP_CLIENT_ID": value}):
                    with self.assertLogs("test_delete_thread_owner", "WARNING") as logs:
                        resp = _delete(world, body={"user_email": ALICE})
                self.assertEqual(resp.status_code, 404)
                self.assertEqual(world.deleted, [])
                self.assertIn("reviewer SP configured: False", logs.output[0])
        with patch.dict(os.environ, {}, clear=True):
            world = _World(rows=[(CONV, ALICE)], threads={CONV})
            self.assertEqual(
                _delete(world, body={"user_email": ALICE}).status_code, 404
            )
            self.assertEqual(world.deleted, [])

    def test_the_reviewer_sp_is_recognized_in_any_identity_header(self):
        for headers in (
            {"x-forwarded-email": REVIEWER_SP.upper()},
            {"x-forwarded-preferred-username": REVIEWER_SP},
            {"x-forwarded-user": REVIEWER_SP},
        ):
            with self.subTest(headers=headers):
                world = _World(rows=[(CONV, ALICE)], threads={CONV})
                resp = _delete(world, body={"user_email": ALICE}, headers=headers)
                self.assertEqual(resp.status_code, 200)
                self.assertEqual(world.deleted, [CONV])

    def test_a_person_calling_directly_may_only_name_themself(self):
        world = _World(rows=[(CONV, ALICE)], threads={CONV})
        resp = _delete(world, body={"user_email": ALICE}, header=BOB)
        self.assertEqual(resp.status_code, 404)
        self.assertEqual(world.deleted, [])
        self.assertEqual(world.db.queries, [])

    def test_a_person_calling_directly_deletes_their_own_thread(self):
        world = _World(rows=[(CONV, ALICE)], threads={CONV})
        for body in (None, {"user_email": ALICE}):
            with self.subTest(body=body):
                world.threads = {CONV}
                world.deleted = []
                resp = _delete(world, body=body, header=ALICE)
                self.assertEqual(resp.status_code, 200)
                self.assertEqual(world.deleted, [CONV])

    def test_a_thread_with_another_users_rows_is_404(self):
        world = _World(rows=[(CONV, ALICE), (CONV, BOB)], threads={CONV})
        resp = _delete(world, body={"user_email": ALICE})
        self.assertEqual(resp.status_code, 404)
        self.assertEqual(world.deleted, [])

    def test_an_owner_lookup_failure_is_503_with_a_generic_detail(self):
        world = _World(rows=[(CONV, ALICE)], threads={CONV})
        world.db.fail = True
        resp = _delete(world, body={"user_email": ALICE})
        self.assertEqual(resp.status_code, 503)
        self.assertEqual(resp.json(), {"detail": "could not check the thread's owner"})
        self.assertNotIn("10.0.0.7", resp.text)
        self.assertEqual(world.deleted, [])

    def test_an_invalid_thread_id_is_still_400_before_any_lookup(self):
        world = _World(rows=[], threads=set())
        resp = _delete(world, thread_id="x" * 65, body={"user_email": ALICE})
        self.assertEqual(resp.status_code, 400)
        self.assertEqual(world.db.queries, [])


class TestOwnerEmail(unittest.TestCase):
    def test_sources(self):
        rv = {"x-forwarded-email": REVIEWER_SP}
        cases = [
            # (headers, body, configured reviewer SP, want)
            (rv, {"user_email": ALICE}, REVIEWER_SP, (ALICE, "reviewer_app")),
            (rv, None, REVIEWER_SP, (None, "missing")),
            (rv, {"user_email": "x"}, REVIEWER_SP, (None, "missing")),
            (rv, {"user_email": ALICE}, None, (None, "untrusted_body")),
            ({}, {"user_email": ALICE}, REVIEWER_SP, (None, "untrusted_body")),
            (
                {"x-forwarded-email": OTHER_SP},
                {"user_email": ALICE},
                REVIEWER_SP,
                (None, "untrusted_body"),
            ),
            ({"x-forwarded-email": ALICE}, None, REVIEWER_SP, (ALICE, "header")),
            ({"x-forwarded-user": ALICE}, [], REVIEWER_SP, (ALICE, "header")),
            (
                {"x-forwarded-email": ALICE},
                {"user_email": ALICE.upper()},
                REVIEWER_SP,
                (ALICE, "header"),
            ),
            (
                {"x-forwarded-email": ALICE},
                {"user_email": BOB},
                REVIEWER_SP,
                (None, "mismatch"),
            ),
            ({}, {"user_email": 7}, REVIEWER_SP, (None, "missing")),
            ({}, None, None, (None, "missing")),
        ]
        for headers, body, sp, want in cases:
            with self.subTest(headers=headers, body=body, sp=sp):
                self.assertEqual(
                    thread_owner.requested_owner_email(headers, body, sp), want
                )

    def test_the_configured_reviewer_sp(self):
        for value, want in (
            (REVIEWER_SP, REVIEWER_SP),
            (f"  {REVIEWER_SP}\n", REVIEWER_SP),
            ("PENDING", None),
            ("pending", None),
            ("", None),
        ):
            with self.subTest(value=value):
                with patch.dict(os.environ, {"REVIEWER_SP_CLIENT_ID": value}):
                    self.assertEqual(thread_owner.reviewer_sp_client_id(), want)
        with patch.dict(os.environ, {}, clear=True):
            self.assertIsNone(thread_owner.reviewer_sp_client_id())


class TestOwnerStatus(unittest.TestCase):
    def test_the_two_queries(self):
        world = _World(rows=[(CONV, ALICE)], threads=set())
        status = thread_owner.thread_owner_status(world.db, CONV, ALICE, "body")
        self.assertEqual(status, thread_owner.OWNED)
        self.assertEqual(
            world.db.queries,
            [
                (
                    "SELECT 1 FROM public.conversations "
                    "WHERE conversation_id = %s AND user_email = %s LIMIT 1",
                    (CONV, ALICE),
                ),
                (
                    "SELECT 1 FROM public.conversations "
                    "WHERE conversation_id = %s AND lower(user_email) <> lower(%s) "
                    "LIMIT 1",
                    (CONV, ALICE),
                ),
            ],
        )

    def test_statuses(self):
        rows = [(CONV, ALICE), ("shared", ALICE), ("shared", BOB)]
        cases = [
            (CONV, ALICE, "body", thread_owner.OWNED),
            (CONV, ALICE.upper(), "body", thread_owner.NOT_OWNED),
            (CONV, BOB, "body", thread_owner.NOT_OWNED),
            ("missing", ALICE, "body", thread_owner.NOT_OWNED),
            ("shared", ALICE, "body", thread_owner.SHARED),
            (CONV, None, "missing", thread_owner.NO_OWNER_EMAIL),
            (CONV, None, "mismatch", thread_owner.EMAIL_MISMATCH),
            (CONV, None, "untrusted_body", thread_owner.UNTRUSTED_CALLER),
        ]
        for thread_id, email, source, want in cases:
            with self.subTest(thread_id=thread_id, email=email):
                world = _World(rows=rows, threads=set())
                got = thread_owner.thread_owner_status(
                    world.db, thread_id, email, source
                )
                self.assertEqual(got, want)

    def test_a_lookup_error_is_lookup_failed_and_logged(self):
        world = _World(rows=[(CONV, ALICE)], threads=set())
        world.db.fail = True
        with self.assertLogs(thread_owner.logger, "ERROR"):
            got = thread_owner.thread_owner_status(world.db, CONV, ALICE, "body")
        self.assertEqual(got, thread_owner.LOOKUP_FAILED)


class TestTheAgentKnowsTheReviewerSP(unittest.TestCase):
    """The agent app's REVIEWER_SP_CLIENT_ID comes from the bundle variable on
    every target. On a slot, factory_preview sets that variable to the slot's own
    reviewer SP (scripts/tests/test_factory_preview.py, BUNDLE_VAR_reviewer_sp_
    client_id == the slot's reviewer SP)."""

    def test_agent_app_yml_sets_it_from_the_bundle_variable(self):
        import yaml

        path = _AGENT_APP_DIR.parent / "bundles/apps/resources/agent_app.yml"
        doc = yaml.safe_load(path.read_text())
        (app,) = doc["resources"]["apps"].values()
        env = {e["name"]: e.get("value") for e in app["config"]["env"]}
        self.assertEqual(env["REVIEWER_SP_CLIENT_ID"], "${var.reviewer_sp_client_id}")


class TestTheCheckRunsBeforeTheDelete(unittest.TestCase):
    def test_statement_order(self):
        tree = ast.parse((_AGENT_APP_DIR / "main.py").read_text())
        handler = next(
            n
            for n in tree.body
            if isinstance(n, ast.AsyncFunctionDef)
            and n.name == "delete_thread_endpoint"
        )
        lines = {}
        for node in ast.walk(handler):
            if isinstance(node, ast.Call):
                lines.setdefault(ast.unparse(node.func), node.lineno)
        self.assertLess(
            lines["thread_owner_status"], lines["delete_checkpointer_thread"]
        )


if __name__ == "__main__":
    unittest.main()
