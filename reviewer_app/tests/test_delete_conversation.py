"""Unit tests for the cascade-delete route handler in routes.chat.

Run from reviewer_app/ as the working directory:
  python3 -m unittest tests.test_delete_conversation

Exercises the owner check (another user's conversation is a 404 and
nothing is deleted on either side), the order of operations, fail-closed
behavior, and the audit row on every path: refused, failed and deleted. All
external collaborators (DB, agent HTTP client, Databricks SDK) are faked.
"""

from __future__ import annotations

import asyncio
import os
import sys
import types
import unittest
from unittest.mock import MagicMock, patch

_REVIEWER_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REVIEWER_DIR not in sys.path:
    sys.path.insert(0, _REVIEWER_DIR)


def _install_stubs() -> None:
    """Stub heavy deps (fastapi, httpx, databricks sdk, settings, db layer) so
    importing routes.chat works without a full environment."""
    if "httpx" not in sys.modules:
        httpx_mod = types.ModuleType("httpx")
        httpx_mod.AsyncClient = MagicMock()  # type: ignore[attr-defined]
        httpx_mod.Timeout = MagicMock()  # type: ignore[attr-defined]
        sys.modules["httpx"] = httpx_mod

    if "config" not in sys.modules:
        cfg = types.ModuleType("config")

        class _Settings:
            lakercm_schema = "lakercm"
            agent_app_url = "https://agent.example/"
            # Read by services.lakehouse_db at import time (routes.chat →
            # dependencies → lakehouse_db). Missing, every test here failed with
            # AttributeError; nothing ran them in isolation to notice.
            auto_verdict_threshold = 0.92
            automated_reviewer_email = "<automated>"

        cfg.settings = _Settings()  # type: ignore[attr-defined]
        sys.modules["config"] = cfg

    if "databricks" not in sys.modules:
        dbx = types.ModuleType("databricks")
        sdk = types.ModuleType("databricks.sdk")

        class _WorkspaceClient:
            class config:
                @staticmethod
                def _header_factory():
                    return {}

        sdk.WorkspaceClient = _WorkspaceClient  # type: ignore[attr-defined]
        sys.modules["databricks"] = dbx
        sys.modules["databricks.sdk"] = sdk


from tests._isolation import IsolatedModules  # noqa: E402

# The stubs are live only while this module's tests run (setUpModule ..
# tearDownModule); installed at import time they leaked into every other module
# of a single pytest run.
_ISOLATION = IsolatedModules()


def setUpModule():
    _ISOLATION.start(purge_first_party=True)
    _install_stubs()


def tearDownModule():
    _ISOLATION.stop()


def _fresh_chat_module():
    for name in ("routes.chat", "services.agent_client"):
        sys.modules.pop(name, None)
    import importlib

    return importlib.import_module("routes.chat")


class FakeRequest:
    def __init__(self, email: str = "alice@example.com"):
        self.headers = {"x-forwarded-email": email}


ALICE = "alice@example.com"
BOB = "bob@example.com"


class _Store:
    """public.conversations rows, the agent's checkpointer threads and the
    audit table, in memory. The db methods mirror LakeRCMDatabase's SQL
    (their SQL is pinned in OwnerQueryTests); the agent fake drops a thread."""

    def __init__(self, rows, threads):
        self.rows = list(rows)  # (conversation_id, user_email)
        self.threads = set(threads)
        self.audit: list[dict] = []
        self.agent_calls: list[tuple] = []

    def db(self):
        store = self
        db = MagicMock()

        def belongs(cid, email):
            return any(row == (cid, email) for row in store.rows)

        def other_owner(cid, email):
            return any(c == cid and e.lower() != email.lower() for c, e in store.rows)

        def delete(cid, email):
            kept = [row for row in store.rows if row != (cid, email)]
            n = len(store.rows) - len(kept)
            store.rows = kept
            return n

        db.conversation_belongs_to.side_effect = belongs
        db.conversation_has_other_owner.side_effect = other_owner
        db.delete_conversation.side_effect = delete
        db.log_conversation_deletion.side_effect = lambda **kw: store.audit.append(kw)
        return db

    async def agent(self, thread_id, email):
        self.agent_calls.append((thread_id, email))
        self.threads.discard(thread_id)
        return {"status": "ok", "checkpointer": {"status": "deleted"}}


class OwnerCheckTests(unittest.TestCase):
    """Acceptance 1: B deleting A's conversation gets 404 and A's checkpointer
    state and rows survive; A deleting it works as before; both write audit."""

    CONV = "conv-alice-1"

    def _delete(self, store, caller):
        chat = _fresh_chat_module()
        with (
            patch.object(chat, "agent_delete_thread", side_effect=store.agent),
            patch.object(chat, "get_current_user_email", return_value=caller),
        ):
            return chat, asyncio.run(
                chat.delete_conversation(self.CONV, FakeRequest(caller), store.db())
            )

    def _refused(self, store, caller):
        chat = _fresh_chat_module()
        with (
            patch.object(chat, "agent_delete_thread", side_effect=store.agent),
            patch.object(chat, "get_current_user_email", return_value=caller),
        ):
            with self.assertRaises(chat.HTTPException) as ctx:
                asyncio.run(
                    chat.delete_conversation(self.CONV, FakeRequest(caller), store.db())
                )
        return ctx.exception

    def test_another_users_conversation_is_404_and_nothing_is_deleted(self) -> None:
        store = _Store(
            rows=[(self.CONV, ALICE), (self.CONV, ALICE)], threads={self.CONV}
        )
        exc = self._refused(store, BOB)

        self.assertEqual(exc.status_code, 404)
        self.assertEqual(exc.detail, "conversation not found")
        self.assertEqual(store.agent_calls, [])  # the agent was never asked
        self.assertIn(self.CONV, store.threads)  # A's checkpointer state
        self.assertEqual(store.rows, [(self.CONV, ALICE)] * 2)  # A's rows
        self.assertEqual(
            store.audit,
            [
                {
                    "conversation_id": self.CONV,
                    "user_email": BOB,
                    "agent_cleanup_status": "refused_not_owner",
                    "reviewer_rowcount": 0,
                    "error_detail": None,
                }
            ],
        )

    def test_the_owner_deletes_both_halves_and_is_audited(self) -> None:
        store = _Store(
            rows=[(self.CONV, ALICE), (self.CONV, ALICE), ("other", BOB)],
            threads={self.CONV, "other"},
        )
        _, result = self._delete(store, ALICE)

        self.assertEqual(result["status"], "deleted")
        self.assertEqual(result["rows"], 2)
        self.assertEqual(store.agent_calls, [(self.CONV, ALICE)])
        self.assertNotIn(self.CONV, store.threads)
        self.assertEqual(store.threads, {"other"})
        self.assertEqual(store.rows, [("other", BOB)])
        self.assertEqual(len(store.audit), 1)
        self.assertEqual(store.audit[0]["agent_cleanup_status"], "deleted")
        self.assertEqual(store.audit[0]["user_email"], ALICE)
        self.assertEqual(store.audit[0]["reviewer_rowcount"], 2)

    def test_b_then_a_a_still_deletes_after_bs_refusal(self) -> None:
        store = _Store(rows=[(self.CONV, ALICE)], threads={self.CONV})
        self.assertEqual(self._refused(store, BOB).status_code, 404)
        _, result = self._delete(store, ALICE)
        self.assertEqual(result["rows"], 1)
        self.assertEqual(store.threads, set())
        self.assertEqual(
            [a["agent_cleanup_status"] for a in store.audit],
            ["refused_not_owner", "deleted"],
        )

    def test_a_conversation_shared_with_another_user_is_refused(self) -> None:
        # Rows under two users can only predate the relay's owner check. Its
        # checkpointer thread is both users', so neither may wipe it here.
        store = _Store(rows=[(self.CONV, BOB), (self.CONV, ALICE)], threads={self.CONV})
        exc = self._refused(store, BOB)

        self.assertEqual(exc.status_code, 404)
        self.assertEqual(store.agent_calls, [])
        self.assertIn(self.CONV, store.threads)
        self.assertEqual(len(store.rows), 2)
        self.assertEqual(store.audit[0]["agent_cleanup_status"], "refused_shared")
        self.assertEqual(
            store.audit[0]["error_detail"], "conversation has rows under another user"
        )

    def test_the_same_email_in_another_case_is_not_another_owner(self) -> None:
        store = _Store(
            rows=[(self.CONV, ALICE), (self.CONV, ALICE.upper())], threads={self.CONV}
        )
        _, result = self._delete(store, ALICE)
        self.assertEqual(result["rows"], 1)
        self.assertEqual(store.agent_calls, [(self.CONV, ALICE)])

    def test_a_missing_conversation_is_404_and_audited(self) -> None:
        # Refusing someone else's id is a 404, not a 200 that looks like a
        # delete: {"rows": 0, "agent": "skipped"}.
        store = _Store(rows=[], threads=set())
        exc = self._refused(store, ALICE)
        self.assertEqual(exc.status_code, 404)
        self.assertEqual(store.agent_calls, [])
        self.assertEqual(store.audit[0]["agent_cleanup_status"], "refused_not_owner")
        self.assertEqual(store.audit[0]["user_email"], ALICE)

    def test_an_id_longer_than_the_audit_column_is_still_audited(self) -> None:
        long_id = "x" * 80
        chat = _fresh_chat_module()
        store = _Store(rows=[], threads=set())
        with (
            patch.object(chat, "agent_delete_thread", side_effect=store.agent),
            patch.object(chat, "get_current_user_email", return_value=BOB),
        ):
            with self.assertRaises(chat.HTTPException) as ctx:
                asyncio.run(
                    chat.delete_conversation(long_id, FakeRequest(BOB), store.db())
                )
        self.assertEqual(ctx.exception.status_code, 404)
        self.assertEqual(store.audit[0]["conversation_id"], "x" * 64)
        self.assertEqual(
            store.audit[0]["error_detail"], "conversation_id cut from 80 chars"
        )

    def test_an_owner_lookup_failure_is_503_and_deletes_nothing(self) -> None:
        store = _Store(rows=[(self.CONV, ALICE)], threads={self.CONV})
        db = store.db()
        db.conversation_belongs_to.side_effect = RuntimeError("pg down at 10.0.0.7")
        chat = _fresh_chat_module()
        with (
            patch.object(chat, "agent_delete_thread", side_effect=store.agent),
            patch.object(chat, "get_current_user_email", return_value=ALICE),
        ):
            with self.assertRaises(chat.HTTPException) as ctx:
                asyncio.run(chat.delete_conversation(self.CONV, FakeRequest(), db))

        self.assertEqual(ctx.exception.status_code, 503)
        self.assertNotIn("10.0.0.7", ctx.exception.detail)
        self.assertEqual(store.agent_calls, [])
        self.assertEqual(store.rows, [(self.CONV, ALICE)])
        db.delete_conversation.assert_not_called()
        self.assertEqual(store.audit[0]["agent_cleanup_status"], "owner_check_failed")
        self.assertIn("RuntimeError", store.audit[0]["error_detail"])

    def test_a_refusal_audit_failure_still_answers_404(self) -> None:
        store = _Store(rows=[(self.CONV, ALICE)], threads={self.CONV})
        db = store.db()
        db.log_conversation_deletion.side_effect = RuntimeError("audit down")
        chat = _fresh_chat_module()
        with (
            patch.object(chat, "agent_delete_thread", side_effect=store.agent),
            patch.object(chat, "get_current_user_email", return_value=BOB),
        ):
            with self.assertRaises(chat.HTTPException) as ctx:
                asyncio.run(chat.delete_conversation(self.CONV, FakeRequest(BOB), db))
        self.assertEqual(ctx.exception.status_code, 404)
        self.assertIn(self.CONV, store.threads)


class OwnerQueryTests(unittest.TestCase):
    """The SQL the route's owner check runs ."""

    def _db(self, rows):
        from services import lakehouse_db

        calls = []
        db = lakehouse_db.LakeRCMDatabase.__new__(lakehouse_db.LakeRCMDatabase)

        def _execute_query(query, params=None, fetch=True):
            calls.append((" ".join(query.split()), params))
            return rows

        db._execute_query = _execute_query  # type: ignore[attr-defined]
        db._connection_pool = None  # type: ignore[attr-defined]
        return db, calls

    def test_it_reads_this_conversations_rows_under_exactly_this_email(self) -> None:
        _fresh_chat_module()
        db, calls = self._db(rows=[])
        self.assertFalse(db.conversation_belongs_to("conv-1", ALICE))
        self.assertEqual(
            calls,
            [
                (
                    "SELECT 1 FROM public.conversations "
                    "WHERE conversation_id = %s AND user_email = %s LIMIT 1",
                    ("conv-1", ALICE),
                )
            ],
        )

    def test_a_row_means_it_belongs(self) -> None:
        _fresh_chat_module()
        db, _ = self._db(rows=[{"?column?": 1}])
        self.assertTrue(db.conversation_belongs_to("conv-1", ALICE))


class DeleteConversationTests(unittest.TestCase):
    CONV = "conv-abc-123"
    EMAIL = "alice@example.com"

    def _run(self, coro):
        return asyncio.run(coro)

    @staticmethod
    def _owned_db() -> MagicMock:
        db = MagicMock()
        db.conversation_belongs_to.return_value = True
        db.conversation_has_other_owner.return_value = False
        return db

    def test_success_calls_agent_before_reviewer_and_audits(self) -> None:
        chat = _fresh_chat_module()
        db = self._owned_db()
        db.delete_conversation.return_value = 2

        call_order: list[str] = []

        async def fake_agent(thread_id, email):
            call_order.append("agent")
            self.assertEqual(thread_id, self.CONV)
            self.assertEqual(email, self.EMAIL)
            return {"status": "ok", "checkpointer": {"status": "deleted"}}

        def fake_reviewer_delete(conv, email):
            call_order.append("reviewer")
            return 2

        db.delete_conversation.side_effect = fake_reviewer_delete

        with (
            patch.object(chat, "agent_delete_thread", side_effect=fake_agent),
            patch.object(chat, "get_current_user_email", return_value=self.EMAIL),
        ):
            result = self._run(chat.delete_conversation(self.CONV, FakeRequest(), db))

        self.assertEqual(call_order, ["agent", "reviewer"])
        self.assertEqual(result["status"], "deleted")
        self.assertEqual(result["rows"], 2)
        db.log_conversation_deletion.assert_called_once()
        audit_kwargs = db.log_conversation_deletion.call_args.kwargs
        self.assertEqual(audit_kwargs["agent_cleanup_status"], "deleted")
        self.assertEqual(audit_kwargs["reviewer_rowcount"], 2)
        self.assertEqual(audit_kwargs["conversation_id"], self.CONV)

    def test_agent_failure_fails_closed_and_audits_failure(self) -> None:
        chat = _fresh_chat_module()
        db = self._owned_db()

        async def failing_agent(thread_id, email):
            raise RuntimeError("agent boom")

        with (
            patch.object(chat, "agent_delete_thread", side_effect=failing_agent),
            patch.object(chat, "get_current_user_email", return_value=self.EMAIL),
        ):
            with self.assertRaises(chat.HTTPException) as ctx:
                self._run(chat.delete_conversation(self.CONV, FakeRequest(), db))

        self.assertEqual(ctx.exception.status_code, 502)
        # Reviewer DELETE must NOT run when the agent fails.
        db.delete_conversation.assert_not_called()
        # Audit row recorded with agent_cleanup_status=failed and error_detail set.
        db.log_conversation_deletion.assert_called_once()
        audit_kwargs = db.log_conversation_deletion.call_args.kwargs
        self.assertEqual(audit_kwargs["agent_cleanup_status"], "failed")
        self.assertIn("agent boom", audit_kwargs["error_detail"])
        self.assertEqual(audit_kwargs["reviewer_rowcount"], 0)

    def test_audit_failure_does_not_break_success_response(self) -> None:
        """If the success-path audit INSERT fails, the delete still succeeds —
        the row is already gone, so a 5xx would mislead the user."""
        chat = _fresh_chat_module()
        db = self._owned_db()
        db.delete_conversation.return_value = 1
        db.log_conversation_deletion.side_effect = RuntimeError("audit down")

        async def fake_agent(thread_id, email):
            return {"status": "ok"}

        with (
            patch.object(chat, "agent_delete_thread", side_effect=fake_agent),
            patch.object(chat, "get_current_user_email", return_value=self.EMAIL),
        ):
            result = self._run(chat.delete_conversation(self.CONV, FakeRequest(), db))

        self.assertEqual(result["status"], "deleted")
        self.assertEqual(result["rows"], 1)


class AgentClientDeleteThreadTests(unittest.TestCase):
    """services.agent_client.delete_thread names the owner for the agent's own
    check: in the JSON body, because Databricks Apps app-to-app calls
    overwrite x-forwarded-email with the calling app's SP id."""

    def _call(self, thread_id, status=200, payload=None):
        _fresh_chat_module()
        from services import agent_client

        sent = {}

        class _Resp:
            status_code = status
            text = "refused"

            def json(self):
                return payload or {"status": "ok"}

        class _Client:
            def __init__(self, *a, **kw):
                pass

            async def __aenter__(self):
                return self

            async def __aexit__(self, *exc):
                return False

            async def request(self, method, url, headers=None, json=None):
                sent.update(method=method, url=url, headers=headers, json=json)
                return _Resp()

        with (
            patch.object(agent_client.httpx, "AsyncClient", _Client),
            patch.object(agent_client, "_get_agent_app_url", return_value="https://a"),
            patch.object(agent_client, "_get_auth_headers", return_value={}),
        ):
            result = asyncio.run(agent_client.delete_thread(thread_id, ALICE))
        return sent, result

    def test_the_owner_is_in_the_body_and_the_header(self) -> None:
        sent, result = self._call("conv-1")
        self.assertEqual(sent["method"], "DELETE")
        self.assertEqual(sent["url"], "https://a/threads/conv-1")
        self.assertEqual(sent["json"], {"user_email": ALICE})
        self.assertEqual(sent["headers"]["X-Forwarded-Email"], ALICE)
        self.assertEqual(result, {"status": "ok"})

    def test_the_thread_id_is_one_quoted_path_segment(self) -> None:
        sent, _ = self._call("a?b#c d")
        self.assertEqual(sent["url"], "https://a/threads/a%3Fb%23c%20d")

    def test_a_refusal_raises_so_the_route_fails_closed(self) -> None:
        with self.assertRaises(RuntimeError):
            self._call("conv-1", status=404)


if __name__ == "__main__":
    unittest.main()
