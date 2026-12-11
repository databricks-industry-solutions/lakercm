"""No SDK, warehouse or SCIM call blocks the event loop.

The reviewer app is one uvicorn process, so one event loop. A blocking call
inside an `async def` route stalls every other request, every /copilotkit
stream and /health until it returns. A probe on dev measured
it: a /health sent during an analytics poll answered 1.96 s late.

Each test here runs the REAL route on the test's own loop through httpx's
ASGITransport, as uvicorn would, with only the outside world faked: the
Statement Execution API, SCIM, Files, current_user.me(), the experiment lookup
and the SDK's auth header. Each fake call blocks for SLOW seconds, the way the
real ones do. While the request runs, a ticker samples the loop (the worst
overshoot of a 10 ms sleep), and a ping to a trivial route is due PING_AFTER
seconds in. Both have to stay under MAX_STALL. Without offload, both equal the slow
call (SLOW and up), so every test in the stall classes fails there.

Also here: after boot, no route that relays to the agent or the FM endpoint
builds a WorkspaceClient per call (chat.py:439, :927, agent_client.py:25,
transcription.py:47 did). They use the boot client, dependencies.
workspace_client: the same environment principal, the app's service principal,
so who calls doesn't change.

Pins that pass before and after: a contextvar set around the request reaches
the offloaded call (OTel's span parent travels that way), and an HTTPException
raised inside it keeps its status (the analytics poll's 504).

Run from reviewer_app/ as the working directory:
  python3 -m pytest tests/test_event_loop_offload.py
"""

from __future__ import annotations

import asyncio
import concurrent.futures
import contextlib
import contextvars
import gc
import importlib
import importlib.util
import io
import json
import os
import subprocess
import sys
import threading
import time
import unittest
from types import SimpleNamespace
from unittest import mock

_REVIEWER_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REVIEWER_DIR not in sys.path:
    sys.path.insert(0, _REVIEWER_DIR)

from tests._isolation import IsolatedModules  # noqa: E402

_HAVE_DEPS = all(
    importlib.util.find_spec(m) is not None
    for m in ("httpx", "fastapi", "databricks.sdk", "psycopg", "pydantic_settings")
)

# How long each faked outside call blocks its thread.
SLOW = 0.4
# The loop may stall this long at most while a slow call is in flight. Without
# offload the stall is SLOW or more.
MAX_STALL = 0.1
TICK = 0.01
PING_AFTER = 0.05

AGENT = "https://agent.example"
HOST = "https://workspace.example"
ME = "reviewer@example.com"
DOC_ID = "00000000-0000-0000-0000-000000000001"
# The signed-in reviewer's own token, as the Apps proxy forwards it. The app's
# service principal signs as "Bearer boot" (the boot client's sentinel).
USER_TOKEN = "user-token-sentinel"

_ISOLATION = IsolatedModules()
httpx = None
fastapi = None
StatementState = None
config = None
dependencies = None
analytics = None
kg = None
proposals = None
documents = None
health = None
chat = None
transcription_route = None
transcription_svc = None
agent_client = None
admin_auth = None
cd = None  # services.conversation_durability
warehouse_svc = None
offload = None  # services.offload
admin = None  # routes.admin
lakehouse_db = None  # services.lakehouse_db
lakebase_monitor = None  # services.lakebase_monitor

# Set around each request by _ContextMiddleware; read by the fakes in their
# own thread, so a test can see whether the request's context reached them.
REQUEST_PATH: contextvars.ContextVar = contextvars.ContextVar(
    "n17_request_path", default=None
)


def setUpModule():
    global httpx, fastapi, StatementState, config, dependencies, analytics, kg
    global proposals, documents, health, chat, transcription_route
    global transcription_svc, agent_client, admin_auth, cd, warehouse_svc, offload
    global admin, lakehouse_db, lakebase_monitor
    if not _HAVE_DEPS:
        return
    _ISOLATION.start(purge_first_party=True)
    warehouse_svc = importlib.import_module("services.warehouse")
    if importlib.util.find_spec("services.offload") is not None:
        offload = importlib.import_module("services.offload")
    httpx = importlib.import_module("httpx")
    fastapi = importlib.import_module("fastapi")
    StatementState = importlib.import_module(
        "databricks.sdk.service.sql"
    ).StatementState
    config = importlib.import_module("config")
    dependencies = importlib.import_module("dependencies")
    analytics = importlib.import_module("routes.analytics")
    kg = importlib.import_module("routes.kg")
    proposals = importlib.import_module("routes.proposals")
    documents = importlib.import_module("routes.documents")
    health = importlib.import_module("routes.health")
    chat = importlib.import_module("routes.chat")
    transcription_route = importlib.import_module("routes.transcription")
    transcription_svc = importlib.import_module("services.transcription")
    agent_client = importlib.import_module("services.agent_client")
    admin_auth = importlib.import_module("services.admin_auth")
    cd = importlib.import_module("services.conversation_durability")
    admin = importlib.import_module("routes.admin")
    lakehouse_db = importlib.import_module("services.lakehouse_db")
    lakebase_monitor = importlib.import_module("services.lakebase_monitor")


def tearDownModule():
    _ISOLATION.stop()


# -- the outside world -------------------------------------------------------


def _statement(state, rows=None):
    """A Statement Execution answer: rows is a list of dicts, or None."""
    cols = list(rows[0]) if rows else []
    return SimpleNamespace(
        statement_id="st-1",
        status=SimpleNamespace(state=state, error=None),
        result=(
            SimpleNamespace(
                data_array=[[r[c] for c in cols] for r in rows], row_count=len(rows)
            )
            if rows is not None
            else None
        ),
        manifest=SimpleNamespace(
            schema=SimpleNamespace(columns=[SimpleNamespace(name=c) for c in cols])
        ),
    )


class FakeWorkspace:
    """The SDK client the routes get. Every call can block, and each one
    records (call, the request path its context carried)."""

    def __init__(
        self,
        *,
        sql_s=0.0,
        polls=0,
        rows=None,
        scim_s=0.0,
        files_s=0.0,
        me_s=0.0,
        experiment_s=0.0,
        header_s=0.0,
        endpoint_s=0.0,
        authorization="Bearer boot",
    ):
        self.sql_s = sql_s
        self.endpoint_s = endpoint_s
        self.polls = polls
        self.rows = rows or (lambda statement: [])
        self.scim_s = scim_s
        self.files_s = files_s
        self.me_s = me_s
        self.experiment_s = experiment_s
        self.header_s = header_s
        self.authorization = authorization
        self.calls: list[tuple[str, object]] = []
        self.uploads: list[str] = []
        self._left = 0
        self._last = ""
        self.statement_execution = SimpleNamespace(
            execute_statement=self._execute, get_statement=self._get_statement
        )
        self.users = SimpleNamespace(list=self._users_list, get=self._users_get)
        self.files = SimpleNamespace(upload=self._upload, download=self._download)
        self.current_user = SimpleNamespace(me=self._me)
        self.experiments = SimpleNamespace(get_by_name=self._get_experiment)
        self.postgres = SimpleNamespace(get_endpoint=self._get_endpoint)
        self.config = SimpleNamespace(host=HOST, _header_factory=self._headers)

    def _block(self, name, seconds):
        self.calls.append((name, REQUEST_PATH.get()))
        if seconds:
            time.sleep(seconds)

    def _execute(self, *, statement, **_kw):
        self._block("execute_statement", self.sql_s)
        self._last = statement
        self._left = self.polls
        if self._left:
            return _statement(StatementState.RUNNING)
        return _statement(StatementState.SUCCEEDED, self.rows(statement))

    def _get_statement(self, _statement_id):
        self._block("get_statement", 0)
        self._left -= 1
        if self._left > 0:
            return _statement(StatementState.RUNNING)
        return _statement(StatementState.SUCCEEDED, self.rows(self._last))

    def _users_list(self, *, filter="", **_kw):
        self._block("users.list", self.scim_s)
        email = filter.split('"')[1] if '"' in filter else "x@example.com"
        return iter(
            [SimpleNamespace(user_name=email, display_name=f"Name {email}", groups=[])]
        )

    def _users_get(self, raw_id):
        self._block("users.get", self.scim_s)
        return SimpleNamespace(user_name=f"{raw_id}@example.com", display_name=None)

    def _upload(self, *, file_path, contents, overwrite):
        self._block("files.upload", self.files_s)
        self.uploads.append(file_path)

    def _download(self, path):
        self._block("files.download", self.files_s)
        return SimpleNamespace(contents=io.BytesIO(b"\x89PNG page"))

    def _me(self):
        self._block("current_user.me", self.me_s)
        return SimpleNamespace(user_name="app-sp", groups=[])

    def _get_experiment(self, *, experiment_name):
        self._block("experiments.get_by_name", self.experiment_s)
        return SimpleNamespace(experiment=SimpleNamespace(experiment_id="42"))

    def _headers(self):
        self._block("_header_factory", self.header_s)
        return {"Authorization": self.authorization}

    def _get_endpoint(self, name):
        self._block("postgres.get_endpoint", self.endpoint_s)
        return SimpleNamespace(name=name, parent="projects/p/branches/b", status=None)


class PerCallClient:
    """Stands in for databricks.sdk.WorkspaceClient: counts constructions."""

    built = 0

    def __init__(self, *a, **kw):
        type(self).built += 1
        self.config = SimpleNamespace(
            host=HOST, _header_factory=lambda: {"Authorization": "Bearer per-call"}
        )


def _frame(event: dict) -> bytes:
    return f"data: {json.dumps(event)}\n\n".encode()


class FakeAgent:
    """The agent app and the FM serving endpoint, behind every httpx client
    the routes open. Records each request's Authorization by path."""

    def __init__(self):
        self.auth: dict[str, list[str]] = {}
        self.header_values: list[str] = []

    async def handler(self, request):
        path = request.url.path
        self.auth.setdefault(path, []).append(request.headers.get("authorization"))
        self.header_values.extend(request.headers.values())
        if path == "/health":
            return httpx.Response(
                200,
                json={
                    "status": "healthy",
                    "conversation_durability": {"state": "durable", "reason": None},
                },
            )
        if path == "/copilotkit":
            sse = _frame({"type": "RUN_STARTED", "threadId": "t-1", "runId": "r-1"})
            sse += _frame({"type": "RUN_FINISHED", "threadId": "t-1", "runId": "r-1"})
            return httpx.Response(
                200, headers={"content-type": "text/event-stream"}, content=sse
            )
        if path == "/feedback" and request.method == "GET":
            return httpx.Response(200, json={"tr-1": True})
        if path == "/feedback":
            return httpx.Response(200, json={"status": "ok"})
        if path.startswith("/threads/"):
            return httpx.Response(200, json={"deleted": True})
        if path.endswith("/invocations"):
            return httpx.Response(
                200, json={"choices": [{"message": {"content": "hello there"}}]}
            )
        return httpx.Response(404)


def _fake_db():
    db = mock.MagicMock()
    db.health_check.return_value = True
    db.gold_sync_available.return_value = True
    db.GOLD_SYNC = "public.gold_extraction_labels_sync"
    db.get_document_by_id.return_value = {
        "id": DOC_ID,
        "file_path": "dbfs:/Volumes/c/s/v/doc.pdf",
        "document_name": "doc.png",
        "extracted_label": "denial_management",
    }
    db.get_documents_by_names.return_value = {}
    db.get_document_page_images.return_value = []
    db.find_document_by_content_hash.return_value = None
    db.create_document_record.return_value = DOC_ID
    db.conversation_has_other_owner.return_value = False
    db.conversation_belongs_to.return_value = True
    db.trace_owner_conversation.return_value = "t-1"
    db.get_conversation_history.return_value = [
        {
            "message_role": "assistant",
            "message_content": "hi",
            "trace_id": "tr-1",
            "created_at": None,
        }
    ]
    db.delete_conversation.return_value = 2
    return db


def _documents(n):
    """n documents, each last reviewed by its own reviewer (one SCIM call each)."""
    ids = [f"00000000-0000-0000-0000-0000000000{i:02d}" for i in range(n)]
    docs = [
        {
            "id": doc_id,
            "user_email": "uploader@example.com",
            "document_name": f"n{i}.pdf",
            "file_path": f"dbfs:/Volumes/c/s/v/n{i}.pdf",
            "file_size": 1,
            "document_type": None,
            "notes": None,
            "processing_status": "pending",
            "created_at": "2026-12-09T00:00:00Z",
            "updated_at": "2026-12-09T00:00:00Z",
        }
        for i, doc_id in enumerate(ids)
    ]
    reviews = {
        doc_id: {"verdict": "correct", "reviewer_email": f"rev{i}@example.com"}
        for i, doc_id in enumerate(ids)
    }
    return docs, reviews


def _reviewer_rows(n):
    """Warehouse rows naming n distinct reviewers: the distinct-reviewer read
    and the recent-reviews page both answer with them."""

    def rows(statement):
        if "DISTINCT reviewer_email" in statement:
            return [{"reviewer_email": f"rev{i}@example.com"} for i in range(n)]
        if "fact_review" in statement and "review_id AS id" in statement:
            return [
                {
                    "id": f"r{i}",
                    "document_id": f"d{i}",
                    "document_name": f"n{i}.pdf",
                    "reviewer_email": f"rev{i}@example.com",
                    "verdict": "correct",
                    "reasoning": None,
                    "is_automated": "false",
                    "created_at": "2026-12-09T00:00:00Z",
                    "total_count": str(n),
                }
                for i in range(n)
            ]
        return []

    return rows


class _ContextMiddleware:
    """Pure ASGI, like OTel's: sets REQUEST_PATH for the request's run."""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        token = REQUEST_PATH.set(scope.get("path"))
        try:
            await self.app(scope, receive, send)
        finally:
            REQUEST_PATH.reset(token)


@unittest.skipUnless(_HAVE_DEPS, "reviewer app dependencies not installed")
class _LoopCase(unittest.IsolatedAsyncioTestCase):
    """The real routers on this test's loop, with the outside world faked."""

    def setUp(self):
        self.ws = FakeWorkspace()
        self.db = _fake_db()
        self.agent = FakeAgent()
        dependencies._user_identity_cache.clear()
        saved = dependencies.workspace_client
        dependencies.workspace_client = self.ws
        self.addCleanup(setattr, dependencies, "workspace_client", saved)
        admin_auth.invalidate_admin_cache()
        self.addCleanup(admin_auth.invalidate_admin_cache)
        cd._probe.reset()
        self.addCleanup(cd._probe.reset)
        transcription_route._hits.clear()
        self.addCleanup(transcription_route._hits.clear)
        analytics._reviewers_cache["ts"] = 0.0
        analytics._reviewers_cache["values"] = []
        PerCallClient.built = 0
        self.cancelled: list = []

        app = fastapi.FastAPI()
        for module in (health, documents, analytics, proposals, kg):
            app.include_router(module.router)
        app.include_router(chat.router, prefix="/api")
        app.include_router(transcription_route.router)
        app.dependency_overrides[dependencies.get_workspace_client] = lambda: self.ws
        app.dependency_overrides[dependencies.get_lakercm_db] = lambda: self.db

        @app.get("/__ping")
        async def ping():
            return {"ok": True}

        self.app = app

    def use(self, ws: FakeWorkspace):
        """Swap the outside world (the boot client too) for this test."""
        self.ws = ws
        dependencies.workspace_client = ws

    @contextlib.contextmanager
    def outside_world(self):
        """The fake agent and FM endpoint behind every httpx client the routes
        open, the warehouse and KG settings the routes read, and a counting
        stand-in for every per-call WorkspaceClient. Yields the real client
        class, for the test's own client."""
        real_client = httpx.AsyncClient
        transport = httpx.MockTransport(self.agent.handler)
        settings = config.settings
        with contextlib.ExitStack() as stack:
            for attr, value in (
                ("sql_warehouse_id", "wh-test"),
                ("agent_app_url", AGENT),
                ("kg_enabled", True),
                ("kg_schema", "kg"),
                ("transcription_engine", "fm"),
            ):
                stack.enter_context(mock.patch.object(settings, attr, value))
            stack.enter_context(
                mock.patch.dict(os.environ, {"DATABRICKS_APP_NAME": "lakercm-dev"})
            )
            stack.enter_context(
                mock.patch("databricks.sdk.WorkspaceClient", PerCallClient)
            )
            # These modules bind WorkspaceClient at import.
            for module in (agent_client, transcription_svc):
                stack.enter_context(
                    mock.patch.object(
                        module, "WorkspaceClient", PerCallClient, create=True
                    )
                )
            # The statement cancels are recorded, never sent (unless a test
            # sets real_cancel and patches requests.post itself).
            if not getattr(self, "real_cancel", False):
                stack.enter_context(
                    mock.patch.object(
                        warehouse_svc,
                        "cancel_statement",
                        lambda _ws, statement_id, **_kw: self.cancelled.append(
                            statement_id
                        ),
                        create=True,
                    )
                )
            # Production submits with one bounded POST; here
            # the submit goes to the fake SDK, as before (unless a test sets
            # real_submit and patches requests.post itself).
            if not getattr(self, "real_submit", False):
                stack.enter_context(
                    mock.patch.object(
                        warehouse_svc,
                        "_submit_statement",
                        lambda ws, _timeout, **kw: (
                            ws.statement_execution.execute_statement(**kw)
                        ),
                        create=True,
                    )
                )
            # Production polls with one bounded GET; here a poll
            # goes to the fake SDK, as before (unless a test sets real_poll).
            if not getattr(self, "real_poll", False):
                stack.enter_context(
                    mock.patch.object(
                        warehouse_svc,
                        "_fetch_statement",
                        lambda ws, statement_id, _timeout: (
                            ws.statement_execution.get_statement(statement_id)
                        ),
                        create=True,
                    )
                )
            stack.enter_context(
                mock.patch.object(
                    httpx,
                    "AsyncClient",
                    lambda *a, **kw: real_client(*a, transport=transport, **kw),
                )
            )
            yield real_client

    async def measure(self, method, path, **kwargs):
        """Send one request; return (response, worst loop stall, how late a
        ping due PING_AFTER seconds in was answered)."""
        with self.outside_world() as real_client:
            async with real_client(
                transport=httpx.ASGITransport(app=_ContextMiddleware(self.app)),
                base_url="http://reviewer",
            ) as c:
                headers = {
                    "x-forwarded-email": ME,
                    **getattr(self, "request_headers", {}),
                    **kwargs.pop("headers", {}),
                }
                stop = asyncio.Event()
                worst = [0.0]

                async def ticker():
                    while not stop.is_set():
                        t = time.monotonic()
                        await asyncio.sleep(TICK)
                        worst[0] = max(worst[0], time.monotonic() - t - TICK)

                # A garbage collection late in a full test run can pause the
                # loop ~0.1 s on its own. Collect now and hold it off while
                # measuring, so the stall measured is the route's.
                gc.collect()
                gc.disable()
                try:
                    tick = asyncio.create_task(ticker())
                    t0 = time.monotonic()
                    request = asyncio.create_task(
                        c.request(method, path, headers=headers, **kwargs)
                    )
                    await asyncio.sleep(PING_AFTER)
                    pong = await c.get("/__ping")
                    ping_late = time.monotonic() - (t0 + PING_AFTER)
                    resp = await request
                    stop.set()
                    await tick
                finally:
                    gc.enable()
        self.assertEqual(pong.status_code, 200)
        return resp, worst[0], ping_late

    def assert_loop_free(self, what, stall, ping_late):
        self.assertLess(
            stall,
            MAX_STALL,
            f"{what}: the event loop stalled {stall:.2f} s (a slow call ran on it)",
        )
        self.assertLess(
            ping_late,
            MAX_STALL,
            f"{what}: a request sent meanwhile answered {ping_late:.2f} s late",
        )

    async def assert_route_leaves_loop_free(self, method, path, status=200, **kw):
        resp, stall, ping_late = await self.measure(method, path, **kw)
        self.assertEqual(resp.status_code, status, resp.text[:300])
        self.assert_loop_free(f"{method} {path}", stall, ping_late)
        return resp


# -- W: warehouse reads ------------------------------------------------------


class TestWarehouseReads(_LoopCase):
    """analytics.py:102-121 and services/warehouse.py:60-80: a statement the
    warehouse holds (wait_timeout 30 s) and the time.sleep poll after it."""

    async def test_a_statement_still_running_on_the_warehouse_leaves_the_loop_free(
        self,
    ):
        # 8 RUNNING answers, 0.05 s apart: the poll loop's time.sleep (:118).
        self.use(FakeWorkspace(polls=8))
        with mock.patch.object(warehouse_svc, "_POLL_INTERVAL_S", SLOW / 8):
            await self.assert_route_leaves_loop_free(
                "GET", "/api/analytics/processing-metrics"
            )

    async def test_every_analytics_route_leaves_the_loop_free(self):
        for path in (
            "/api/analytics/summary",
            "/api/analytics/trend",
            "/api/analytics/processing-metrics",
            "/api/analytics/reviewers",
            "/api/analytics/recent-reviews",
            f"/api/analytics/recent-reviews?reviewer={ME}",
            f"/api/analytics/summary?reviewer={ME}",
        ):
            with self.subTest(path=path):
                self.use(FakeWorkspace(sql_s=SLOW))
                analytics._reviewers_cache["ts"] = 0.0
                await self.assert_route_leaves_loop_free("GET", path)

    async def test_the_kg_neighbourhood_reads_leave_the_loop_free(self):
        # kg.py:318, :335 and :382: three statements, one after another.
        self.use(FakeWorkspace(sql_s=SLOW))
        await self.assert_route_leaves_loop_free(
            "GET", f"/api/kg/document/{DOC_ID}/neighbourhood"
        )
        self.assertEqual(
            [c for c, _ in self.ws.calls].count("execute_statement"),
            3,
            "the three KG reads ran",
        )

    async def test_the_review_panes_warehouse_reads_leave_the_loop_free(self):
        # proposals.py's rp.* calls: hold-reasons (:163, :200, :203),
        # remediation (:89) and fidelity (:290).
        def rows(statement):
            if "g.is_automated AS is_automated" in statement:
                return [
                    {
                        "is_automated": "false",
                        "confidence_score": "0.5",
                        "review_reasons": "[]",
                        "validated_codes": "[]",
                    }
                ]
            return []

        for path in (
            f"/api/documents/{DOC_ID}/hold-reasons",
            f"/api/documents/{DOC_ID}/remediation",
            f"/api/documents/{DOC_ID}/fidelity",
        ):
            with self.subTest(path=path):
                self.use(FakeWorkspace(sql_s=SLOW, rows=rows))
                await self.assert_route_leaves_loop_free("GET", path)

    async def test_hold_reasons_runs_all_three_reads_off_the_loop(self):
        def rows(statement):
            if "g.is_automated AS is_automated" in statement:
                return [
                    {
                        "is_automated": "false",
                        "confidence_score": "0.5",
                        "review_reasons": "[]",
                        "validated_codes": "[]",
                    }
                ]
            return []

        self.use(FakeWorkspace(sql_s=SLOW, rows=rows))
        await self.assert_route_leaves_loop_free(
            "GET", f"/api/documents/{DOC_ID}/hold-reasons"
        )
        self.assertEqual([c for c, _ in self.ws.calls].count("execute_statement"), 3)


# -- S: SCIM, files, /health, /api/me ----------------------------------------


class TestScimLookups(_LoopCase):
    """resolve_user_identity (dependencies.py:40-75): one SCIM call per new
    reviewer, from documents.py:240, analytics.py:232 and :577."""

    async def test_the_document_list_resolves_its_reviewers_off_the_loop(self):
        docs, reviews = _documents(6)
        self.db.list_all_documents.side_effect = lambda **_kw: [dict(d) for d in docs]
        self.db.count_all_documents.return_value = len(docs)
        self.db.get_latest_review_per_document.return_value = reviews
        self.use(FakeWorkspace(scim_s=SLOW / 3))
        resp = await self.assert_route_leaves_loop_free("GET", "/api/documents/")
        self.assertEqual(
            [c for c, _ in self.ws.calls].count("users.list"), 6, "one per reviewer"
        )
        names = {d["review_reviewer_name"] for d in resp.json()["documents"]}
        self.assertEqual(names, {f"Name rev{i}@example.com" for i in range(6)})

    async def test_the_reviewer_list_resolves_its_reviewers_off_the_loop(self):
        self.use(FakeWorkspace(scim_s=SLOW / 3, rows=_reviewer_rows(6)))
        await self.assert_route_leaves_loop_free("GET", "/api/analytics/reviewers")

    async def test_recent_reviews_resolve_their_reviewers_off_the_loop(self):
        self.use(FakeWorkspace(scim_s=SLOW / 3, rows=_reviewer_rows(6)))
        resp = await self.assert_route_leaves_loop_free(
            "GET", "/api/analytics/recent-reviews"
        )
        self.assertEqual(len(resp.json()["reviews"]), 6)


class TestFiles(_LoopCase):
    """documents.py:147 (files.upload of up to 10 MB) and :363-368 (download)."""

    async def test_an_upload_writes_the_volume_off_the_loop(self):
        self.use(FakeWorkspace(files_s=SLOW))
        with mock.patch.object(documents.ingest_poll, "kick_for_upload"):
            resp = await self.assert_route_leaves_loop_free(
                "POST",
                "/api/documents/upload",
                files={"file": ("a.pdf", b"%PDF-1.4 tiny", "application/pdf")},
            )
        self.assertEqual(resp.json()["id"], DOC_ID)
        self.assertEqual(len(self.ws.uploads), 1)
        self.db.create_document_record.assert_called_once()

    async def test_a_page_image_downloads_off_the_loop(self):
        self.use(FakeWorkspace(files_s=SLOW))
        resp = await self.assert_route_leaves_loop_free(
            "GET", f"/api/documents/{DOC_ID}/image"
        )
        self.assertEqual(resp.content, b"\x89PNG page")


class TestHealth(_LoopCase):
    """health.py:25: current_user.me() on every /health (every 30 s per tab)."""

    async def test_health_checks_the_workspace_off_the_loop(self):
        self.use(FakeWorkspace(me_s=SLOW))
        resp = await self.assert_route_leaves_loop_free("GET", "/health")
        self.assertTrue(resp.json()["databricks_connected"])


class TestApiMe(_LoopCase):
    """/api/me (main.py:321-330) on a cache miss: a SCIM users.list, the OBO
    admin check (admin_auth.py:40-57: a client on the user's token, then
    current_user.me()) and the experiment lookup (main.py:299)."""

    def setUp(self):
        super().setUp()
        self.main = importlib.import_module("main")
        self.app.add_api_route("/api/me", self.main.get_current_user, methods=["GET"])
        self.main._TRACE_LINK_META = None
        self.addCleanup(setattr, self.main, "_TRACE_LINK_META", None)
        self.obo = FakeWorkspace()
        self.obo_config = mock.MagicMock()
        stack = contextlib.ExitStack()
        self.addCleanup(stack.close)
        stack.enter_context(mock.patch.object(admin_auth, "Config", self.obo_config))
        stack.enter_context(
            mock.patch.object(admin_auth, "WorkspaceClient", lambda **_kw: self.obo)
        )
        stack.enter_context(
            mock.patch.object(
                cd,
                "current",
                mock.AsyncMock(return_value={"state": "durable", "reason": None}),
            )
        )
        stack.enter_context(
            mock.patch.dict(os.environ, {"MLFLOW_EXPERIMENT_NAME": "/x/lakercm"})
        )

    async def me(self):
        return await self.assert_route_leaves_loop_free(
            "GET", "/api/me", headers={"x-forwarded-access-token": USER_TOKEN}
        )

    async def test_a_slow_scim_lookup_leaves_the_loop_free(self):
        self.use(FakeWorkspace(scim_s=SLOW))
        resp = await self.me()
        self.assertEqual(resp.json()["display_name"], f"Name {ME}")

    async def test_a_slow_obo_admin_check_leaves_the_loop_free(self):
        self.obo = FakeWorkspace(me_s=SLOW)
        resp = await self.me()
        self.assertFalse(resp.json()["is_admin"])
        self.assertIn("current_user.me", [c for c, _ in self.obo.calls])

    async def test_the_admin_check_still_runs_on_the_users_own_token(self):
        # admin_auth.py:50: Config(host, token=<x-forwarded-access-token>,
        # auth_type="pat"). Never the app's boot client.
        await self.me()
        self.obo_config.assert_called_once_with(
            host=HOST, token=USER_TOKEN, auth_type="pat"
        )
        self.assertIn("current_user.me", [c for c, _ in self.obo.calls])
        self.assertNotIn("current_user.me", [c for c, _ in self.ws.calls])

    async def test_a_slow_experiment_lookup_leaves_the_loop_free(self):
        self.use(FakeWorkspace(experiment_s=SLOW))
        resp = await self.me()
        self.assertEqual(resp.json()["experiment_id"], "42")


# -- item 14: no WorkspaceClient per call ------------------------------------


class TestNoWorkspaceClientPerCall(_LoopCase):
    """chat.py:439 (every chat turn), :927 (every thumb), agent_client.py:25
    (conversation open and delete) and transcription.py:47 (every phrase)
    built a WorkspaceClient per call: a host-metadata GET, OIDC discovery and a
    token mint, on the loop. They now read the boot client's header
    (dependencies.workspace_client, the same app service principal), off the
    loop: its token source can still block while it refreshes."""

    def setUp(self):
        super().setUp()
        # The boot client's header read blocks, as a token refresh does.
        self.use(FakeWorkspace(header_s=SLOW))
        # The Apps proxy forwards the reviewer's own token on every request.
        self.request_headers = {"x-forwarded-access-token": USER_TOKEN}

    def assert_boot_principal(self, path):
        self.assertEqual(PerCallClient.built, 0, "no WorkspaceClient per call")
        self.assertTrue(self.agent.auth.get(path), f"nothing reached {path}")
        # The app's service principal (the boot client's sentinel), never the
        # signed-in user's token.
        self.assertEqual(set(self.agent.auth[path]), {"Bearer boot"})
        self.assertFalse(
            [v for v in self.agent.header_values if USER_TOKEN in v],
            "the user's token reached the agent or the FM endpoint",
        )

    async def test_a_chat_turn(self):
        body = {
            "threadId": "t-1",
            "runId": "r-1",
            "messages": [{"id": "u-1", "role": "user", "content": "hello"}],
            "state": {},
            "tools": [],
            "context": [],
            "forwardedProps": {},
        }
        resp = await self.assert_route_leaves_loop_free(
            "POST", "/api/copilotkit", json=body
        )
        self.assertIn(b"RUN_FINISHED", resp.content)
        self.assert_boot_principal("/copilotkit")

    async def test_a_thumb(self):
        resp = await self.assert_route_leaves_loop_free(
            "POST", "/api/chat/feedback", json={"trace_id": "tr-1", "value": True}
        )
        self.assertEqual(resp.json(), {"status": "ok"})
        self.assert_boot_principal("/feedback")

    async def test_a_conversation_open(self):
        resp = await self.assert_route_leaves_loop_free("GET", "/api/conversations/t-1")
        self.assertTrue(resp.json()["messages"][0]["feedback"])
        self.assert_boot_principal("/feedback")

    async def test_a_conversation_delete(self):
        await self.assert_route_leaves_loop_free("DELETE", "/api/conversations/t-1")
        self.assert_boot_principal("/threads/t-1")

    async def test_a_transcription(self):
        resp = await self.assert_route_leaves_loop_free(
            "POST",
            "/api/transcribe",
            files={"audio": ("a.wav", b"RIFF....WAVEfmt ", "audio/wav")},
        )
        self.assertEqual(resp.json()["text"], "hello there")
        endpoint = config.settings.transcription_endpoint
        self.assert_boot_principal(f"/serving-endpoints/{endpoint}/invocations")


# -- the pool the SDK calls run on -------------------------------------------


class TestOwnPool(_LoopCase):
    """The SDK calls don't run on asyncio's default executor, which the relay's
    owner check, user row and turn save already use (chat.py:493, :524, :737).
    With every default worker held, an analytics route still answers, and the
    loop stays free while it does."""

    async def test_an_analytics_route_answers_with_the_default_executor_full(self):
        loop = asyncio.get_running_loop()
        loop.set_default_executor(concurrent.futures.ThreadPoolExecutor(2))
        release = threading.Event()
        held = [loop.run_in_executor(None, release.wait) for _ in range(2)]
        try:
            self.use(FakeWorkspace(sql_s=SLOW))
            resp, stall, ping_late = await asyncio.wait_for(
                self.measure("GET", "/api/analytics/summary"), timeout=5 * SLOW
            )
            self.assertEqual(resp.status_code, 200)
            self.assert_loop_free(
                "summary with the default executor full", stall, ping_late
            )
        finally:
            release.set()
            await asyncio.gather(*held)


# -- bounded admission -------------------------------------------------------


class _HeldPool:
    """Fill a pool: every worker running a call that waits on `release`, and
    every waiting slot taken. Released (and drained) on exit."""

    def __init__(self, pool):
        self.pool = pool
        self.release = threading.Event()
        self.running = 0
        self._lock = threading.Lock()
        self.all_running = threading.Event()
        self.futures = []

    def _hold(self):
        with self._lock:
            self.running += 1
            if self.running == self.pool.workers:
                self.all_running.set()
        self.release.wait(10)

    def __enter__(self):
        for _ in range(self.pool.capacity):
            future, _stop = self.pool.submit(self._hold)
            self.futures.append(future)
        assert self.all_running.wait(5), "the pool's workers didn't start"
        return self

    def __exit__(self, *exc):
        self.release.set()
        concurrent.futures.wait(self.futures, timeout=10)
        deadline = time.monotonic() + 5
        while self.pool.in_use and time.monotonic() < deadline:
            time.sleep(0.01)


class TestAdmission(_LoopCase):
    async def test_a_full_warehouse_pool_refuses_with_a_503_and_submits_nothing(self):
        self.use(FakeWorkspace())
        with _HeldPool(offload.WAREHOUSE) as held:
            self.assertEqual(offload.WAREHOUSE.in_use, 2 * offload.WAREHOUSE_WORKERS)
            resp, _, _ = await self.measure("GET", "/api/analytics/summary")
            self.assertEqual(resp.status_code, 503)
            self.assertEqual(resp.json()["detail"], offload.BUSY_DETAIL)
            self.assertEqual(resp.headers["retry-after"], str(offload.RETRY_AFTER_S))
            # Refused before submission: the warehouse was never called, and
            # the pool still holds only the calls that filled it.
            self.assertEqual(self.ws.calls, [])
            self.assertEqual(offload.WAREHOUSE.in_use, len(held.futures))

            # The short calls have their own pool: chat auth and /api/me answer.
            thumb = await self.assert_route_leaves_loop_free(
                "POST", "/api/chat/feedback", json={"trace_id": "tr-1", "value": True}
            )
            self.assertEqual(thumb.json(), {"status": "ok"})
            main = importlib.import_module("main")
            self.app.add_api_route("/api/me", main.get_current_user, methods=["GET"])
            with mock.patch.object(
                cd, "current", mock.AsyncMock(return_value={"state": "durable"})
            ):
                me, _, _ = await self.measure("GET", "/api/me")
            self.assertEqual(me.status_code, 200)
            self.assertEqual(me.json()["email"], ME)
        self.assertEqual(offload.WAREHOUSE.in_use, 0)

    async def test_the_advisory_reads_degrade_as_they_did_on_a_full_pool(self):
        # The review pane's routes keep their own contracts for a refusal:
        # the KG panel's fixed error, no fidelity badge.
        self.use(FakeWorkspace())
        with _HeldPool(offload.WAREHOUSE):
            kg_resp, _, _ = await self.measure(
                "GET", f"/api/kg/document/{DOC_ID}/neighbourhood"
            )
            fidelity, _, _ = await self.measure(
                "GET", f"/api/documents/{DOC_ID}/fidelity"
            )
            held, _, _ = await self.measure(
                "GET", f"/api/documents/{DOC_ID}/hold-reasons"
            )
        self.assertEqual(kg_resp.status_code, 200)
        self.assertEqual(kg_resp.json()["error"], kg.KG_NEIGHBOURHOOD_ERROR)
        self.assertEqual(fidelity.status_code, 200)
        self.assertFalse(fidelity.json()["has_finding"])
        # The blocking read couldn't be made: 503 + Retry-After, not "nothing
        # is wrong with this document".
        self.assertEqual(held.status_code, 503)
        self.assertIn("retry-after", held.headers)
        self.assertEqual(self.ws.calls, [])

    async def test_a_full_sdk_pool_refuses_the_document_list_with_a_503(self):
        docs, reviews = _documents(2)
        self.db.list_all_documents.side_effect = lambda **_kw: [dict(d) for d in docs]
        self.db.count_all_documents.return_value = len(docs)
        self.db.get_latest_review_per_document.return_value = reviews
        with _HeldPool(offload.SDK):
            resp, _, _ = await self.measure("GET", "/api/documents/")
        # Not the list's own 500 ("Failed to list documents: ...").
        self.assertEqual(resp.status_code, 503)
        self.assertEqual(resp.json()["detail"], offload.BUSY_DETAIL)

    async def test_a_cancelled_call_keeps_its_slot_until_its_thread_ends(self):
        started, release = threading.Event(), threading.Event()

        def blocking():
            started.set()
            release.wait(10)
            return "done"

        task = asyncio.create_task(offload.run_warehouse(blocking))
        self.assertTrue(await asyncio.to_thread(started.wait, 5))
        task.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await task
        # The awaiting coroutine is gone; the thread isn't.
        self.assertEqual(offload.WAREHOUSE.in_use, 1)
        release.set()
        deadline = time.monotonic() + 5
        while offload.WAREHOUSE.in_use and time.monotonic() < deadline:
            await asyncio.sleep(0.01)
        self.assertEqual(offload.WAREHOUSE.in_use, 0)

    async def test_a_cancelled_call_that_had_not_started_never_runs(self):
        ran = []
        with _HeldPool(offload.WAREHOUSE) as held:
            # Free one waiting slot, then queue a call behind the held workers.
            held.futures.pop().cancel()
            self.assertEqual(offload.WAREHOUSE.in_use, offload.WAREHOUSE.capacity - 1)
            task = asyncio.create_task(offload.run_warehouse(ran.append, "ran"))
            await asyncio.sleep(0.05)
            task.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await task
            self.assertEqual(offload.WAREHOUSE.in_use, offload.WAREHOUSE.capacity - 1)
        self.assertEqual(ran, [])

    async def test_shutdown_returns_at_once_and_tells_running_calls_to_stop(self):
        pool = offload.Pool("test", 1)
        started = threading.Event()
        stopped = []

        def poll():
            started.set()
            for _ in range(500):
                if call_stop_module().requested():
                    stopped.append(True)
                    return
                time.sleep(0.01)

        future, _stop = pool.submit(poll)
        self.assertTrue(await asyncio.to_thread(started.wait, 5))
        t = time.monotonic()
        pool.shutdown()
        self.assertLess(time.monotonic() - t, MAX_STALL)
        await asyncio.wrap_future(future)
        self.assertEqual(stopped, [True])


def call_stop_module():
    return importlib.import_module("services.call_stop")


# -- a statement we give up on is cancelled -----------------------------------


class TestStatementCancel(_LoopCase):
    async def test_a_poll_past_its_deadline_cancels_its_statement_once(self):
        self.use(FakeWorkspace(polls=10**6))
        with (
            mock.patch.object(warehouse_svc, "_POLL_INTERVAL_S", 0.01),
            mock.patch.object(warehouse_svc, "_default_deadline_s", 0.05),
        ):
            resp, _, _ = await self.measure("GET", "/api/analytics/summary")
        self.assertEqual(resp.status_code, 504)
        self.assertEqual(self.cancelled, ["st-1"])

    async def test_a_cancel_whose_header_read_hangs_holds_no_warehouse_slot(self):
        # The real cancel_statement, with a header read that doesn't
        # return (a token refresh with no timeout). The 504 comes back with the
        # deadline, the warehouse slot is free, and the next read is admitted.
        release = threading.Event()
        posts = []
        ws = FakeWorkspace(polls=10**6)

        def headers():
            release.wait(30)
            return {"Authorization": "Bearer boot"}

        ws.config._header_factory = headers
        self.use(ws)
        self.real_cancel = True
        deadline_s = 0.05
        try:
            with (
                mock.patch.object(warehouse_svc, "_POLL_INTERVAL_S", 0.01),
                mock.patch.object(warehouse_svc, "_default_deadline_s", deadline_s),
                mock.patch.object(
                    warehouse_svc.requests,
                    "post",
                    lambda url, **kw: posts.append(url)
                    or SimpleNamespace(status_code=200),
                ),
            ):
                t = time.monotonic()
                resp, _, _ = await asyncio.wait_for(
                    self.measure("GET", "/api/analytics/summary"), timeout=5
                )
                took = time.monotonic() - t
                self.assertEqual(resp.status_code, 504)
                # With the cancel on the poll's own thread, the 504
                # waits for the header read, which here never returns, so
                # wait_for above fails at 5 s. The bound is loose on purpose:
                # `took` includes measure()'s gc.collect() and ping, which took
                # 0.14 s on CI's runner .
                self.assertLess(took, 1.0)
                self.assertEqual(offload.WAREHOUSE.in_use, 0, "the slot is free")
                self.assertEqual(warehouse_svc.cancels_in_flight(), 1)
                self.assertEqual(posts, [], "the cancel is still in its header read")

                ws.polls = 0
                nxt, _, _ = await self.measure("GET", "/api/analytics/summary")
                self.assertEqual(nxt.status_code, 200, "the next read is admitted")

                release.set()
                end = time.monotonic() + 5
                while warehouse_svc.cancels_in_flight() and time.monotonic() < end:
                    await asyncio.sleep(0.01)
                self.assertEqual(posts, [f"{HOST}/api/2.0/sql/statements/st-1/cancel"])
        finally:
            release.set()

    async def test_four_deadlines_at_once_send_four_cancels_and_skip_none(self):
        # The warehouse pool's 4 polls time out together. Each
        # cancel POST waits until all 4 are in flight at once, so a cap below
        # 4 would skip some and break the barrier.
        workers = offload.WAREHOUSE_WORKERS
        barrier = threading.Barrier(workers, timeout=5)
        posts = []

        def post(url, **kw):
            posts.append(url)
            barrier.wait()
            return SimpleNamespace(status_code=200)

        counter = iter(range(10**6))

        class _EachOwnId(FakeWorkspace):
            def _execute(self, **kw):
                resp = super()._execute(**kw)
                resp.statement_id = f"st-{next(counter)}"
                return resp

            def _get_statement(self, statement_id):
                resp = super()._get_statement(statement_id)
                resp.statement_id = statement_id
                return resp

        self.use(_EachOwnId(polls=10**6))
        self.real_cancel = True
        with (
            mock.patch.object(warehouse_svc, "_POLL_INTERVAL_S", 0.01),
            mock.patch.object(warehouse_svc, "_default_deadline_s", 0.1),
            mock.patch.object(warehouse_svc.requests, "post", post),
            self.outside_world() as real_client,
            self.assertNoLogs(warehouse_svc.logger, "WARNING"),
        ):
            async with real_client(
                transport=httpx.ASGITransport(app=self.app), base_url="http://r"
            ) as c:
                answers = await asyncio.gather(
                    *(c.get("/api/analytics/summary") for _ in range(workers))
                )
                end = time.monotonic() + 5
                while warehouse_svc.cancels_in_flight() and time.monotonic() < end:
                    await asyncio.sleep(0.01)
        self.assertEqual([a.status_code for a in answers], [504] * workers)
        self.assertEqual(len(posts), workers, "every cancel was sent")
        self.assertEqual(len(set(posts)), workers, "one per statement")

    async def test_a_warehouse_read_past_its_deadline_cancels_its_statement_once(self):
        self.use(FakeWorkspace(polls=10**6))
        with (
            mock.patch.object(warehouse_svc, "_POLL_INTERVAL_S", 0.01),
            mock.patch.object(warehouse_svc, "_default_deadline_s", 0.05),
        ):
            resp, _, _ = await self.measure("GET", f"/api/documents/{DOC_ID}/fidelity")
        self.assertEqual(resp.status_code, 200)
        self.assertEqual(self.cancelled, ["st-1"])

    async def _cancel_while(self, ws, call, path, when):
        """Start `path`, cancel the awaiting request once `when()` holds, and
        wait for the offloaded thread to finish."""
        self.use(ws)
        with self.outside_world() as real_client:
            async with real_client(
                transport=httpx.ASGITransport(app=self.app), base_url="http://r"
            ) as c:
                task = asyncio.create_task(c.get(path))
                deadline = time.monotonic() + 5
                while not when() and time.monotonic() < deadline:
                    await asyncio.sleep(0.005)
                self.assertTrue(when(), f"{call} never happened")
                task.cancel()
                with self.assertRaises(asyncio.CancelledError):
                    await task
                deadline = time.monotonic() + 5
                while offload.WAREHOUSE.in_use and time.monotonic() < deadline:
                    await asyncio.sleep(0.01)
        self.assertEqual(offload.WAREHOUSE.in_use, 0)

    async def test_a_cancelled_request_stops_polling_cancels_and_runs_no_later_statement(
        self,
    ):
        # summary with a reviewer filter: the distinct-reviewer read, then the
        # summary read. Cancelled during the first one's polls.
        ws = FakeWorkspace(polls=10**6)
        with mock.patch.object(warehouse_svc, "_POLL_INTERVAL_S", 0.02):
            await self._cancel_while(
                ws,
                "polling",
                f"/api/analytics/summary?reviewer={ME}",
                lambda: [c for c, _ in ws.calls].count("get_statement") >= 2,
            )
        names = [c for c, _ in ws.calls]
        self.assertEqual(names.count("execute_statement"), 1, "no later statement")
        self.assertEqual(self.cancelled, ["st-1"])
        polls = names.count("get_statement")
        await asyncio.sleep(0.1)
        self.assertEqual([c for c, _ in ws.calls].count("get_statement"), polls)

    async def test_a_submit_that_returns_after_the_request_went_is_cancelled(self):
        # The request goes while execute_statement is still held (its
        # wait_timeout); the statement it returns is cancelled, never polled.
        ws = FakeWorkspace(sql_s=0.3, polls=10**6)
        await self._cancel_while(
            ws,
            "execute_statement",
            "/api/analytics/processing-metrics",
            lambda: bool(ws.calls),
        )
        self.assertEqual([c for c, _ in ws.calls], ["execute_statement"])
        self.assertEqual(self.cancelled, ["st-1"])


class TestCancelStatementRequest(unittest.TestCase):
    """services/warehouse.cancel_statement: the SDK's cancel request,
    made once with a bound, on its own daemon thread. It returns at once,
    whatever the header read or the POST does, and never raises. At most
    CANCEL_SLOTS are in flight; past that a cancel is skipped and logged."""

    def setUp(self):
        if not _HAVE_DEPS:
            self.skipTest("reviewer app dependencies not installed")
        self.ws = FakeWorkspace()
        self.ws.config.workspace_id = "1234"
        self.release = threading.Event()
        self.posts: list = []
        self.answer = SimpleNamespace(status_code=200)
        patcher = mock.patch.object(warehouse_svc.requests, "post", self._post)
        patcher.start()
        # Cleanups run last-in first-out: release and drain, then unpatch.
        self.addCleanup(patcher.stop)
        self.addCleanup(self._drain)

    def _post(self, url, **kwargs):
        self.posts.append((url, kwargs))
        if isinstance(self.answer, Exception):
            raise self.answer
        return self.answer

    def _drain(self):
        self.release.set()
        deadline = time.monotonic() + 5
        while warehouse_svc.cancels_in_flight() and time.monotonic() < deadline:
            time.sleep(0.01)
        self.assertEqual(warehouse_svc.cancels_in_flight(), 0)

    def _wait_done(self):
        deadline = time.monotonic() + 5
        while warehouse_svc.cancels_in_flight() and time.monotonic() < deadline:
            time.sleep(0.01)

    def _blocking_headers(self, seconds=30.0):
        def headers():
            self.release.wait(seconds)
            return {"Authorization": "Bearer boot"}

        self.ws.config._header_factory = headers

    def _returns_at_once(self, statement_id="st-9"):
        t = time.monotonic()
        self.assertIsNone(warehouse_svc.cancel_statement(self.ws, statement_id))
        took = time.monotonic() - t
        self.assertLess(
            took, MAX_STALL, f"cancel_statement held its caller {took:.2f} s"
        )

    def test_one_bounded_post_to_the_cancel_endpoint(self):
        warehouse_svc.cancel_statement(self.ws, "st-9")
        self._wait_done()
        self.assertEqual(len(self.posts), 1)
        url, kwargs = self.posts[0]
        args = (url,)
        self.assertEqual(args, (f"{HOST}/api/2.0/sql/statements/st-9/cancel",))
        self.assertEqual(kwargs["json"], {})
        self.assertEqual(kwargs["timeout"], (3.0, 5.0))
        self.assertEqual(
            kwargs["headers"],
            {
                "Authorization": "Bearer boot",
                "Content-Type": "application/json",
                "X-Databricks-Workspace-Id": "1234",
            },
        )

    def test_a_failed_cancel_is_logged_and_never_raises(self):
        self.answer = OSError("refused")
        with self.assertLogs(warehouse_svc.logger, "WARNING") as logs:
            self._returns_at_once()
            self._wait_done()
        self.assertIn("cancel of statement st-9 failed: OSError", logs.output[0])
        self.assertNotIn("refused", logs.output[0])

    def test_an_error_answer_is_logged(self):
        self.answer = SimpleNamespace(status_code=500)
        with self.assertLogs(warehouse_svc.logger, "WARNING") as logs:
            warehouse_svc.cancel_statement(self.ws, "st-9")
            self._wait_done()
        self.assertIn("answered HTTP 500", logs.output[0])

    def test_no_statement_id_sends_nothing(self):
        warehouse_svc.cancel_statement(self.ws, None)
        self.assertEqual(warehouse_svc.cancels_in_flight(), 0)
        self.assertEqual(self.posts, [])

    def test_a_header_read_that_never_returns_holds_nothing(self):
        # The reviewer's case: an expired token, refreshed with no timeout
        # (databricks/sdk/oauth.py:209). It blocks until this test ends.
        self._blocking_headers()
        self._returns_at_once()
        self.assertEqual(warehouse_svc.cancels_in_flight(), 1)
        self.assertEqual(self.posts, [])

    def test_a_10_s_token_refresh_holds_nothing(self):
        self._blocking_headers(seconds=10.0)
        self._returns_at_once()

    def test_a_response_trickled_past_its_timeouts_holds_nothing(self):
        # (3, 5) bounds the connect and each read, not the total.
        def trickle(url, **kwargs):
            self.posts.append((url, kwargs))
            self.release.wait(30)
            return SimpleNamespace(status_code=200)

        with mock.patch.object(warehouse_svc.requests, "post", trickle):
            self._returns_at_once()
            deadline = time.monotonic() + 5
            while not self.posts and time.monotonic() < deadline:
                time.sleep(0.01)
            self.assertEqual(len(self.posts), 1)
            self.assertEqual(warehouse_svc.cancels_in_flight(), 1)
            self._drain()

    def test_the_cancel_slots_match_the_warehouse_pool(self):
        # At most WAREHOUSE_WORKERS polls exist at once, so a burst of
        # deadlines never skips a healthy cancel.
        self.assertEqual(warehouse_svc.CANCEL_SLOTS, offload.WAREHOUSE_WORKERS)
        self.assertEqual(warehouse_svc.CANCEL_SLOTS, 4)

    def test_with_every_slot_hung_a_cancel_is_skipped_and_logged(self):
        self._blocking_headers()
        slots = warehouse_svc.CANCEL_SLOTS
        for i in range(slots):
            warehouse_svc.cancel_statement(self.ws, f"st-{i}")
        self.assertEqual(warehouse_svc.cancels_in_flight(), slots)
        with self.assertLogs(warehouse_svc.logger, "WARNING") as logs:
            self._returns_at_once("st-skipped")
        self.assertIn(
            f"cancel of statement st-skipped skipped: {slots} cancels already "
            "in flight",
            logs.output[0],
        )
        self._drain()
        posted = sorted(url.rsplit("/", 2)[1] for url, _ in self.posts)
        self.assertEqual(
            posted, [f"st-{i}" for i in range(slots)], "no POST for the skipped one"
        )

    def test_the_triage_job_still_imports_it_without_fastapi_or_httpx(self):
        # jobs/triage_review_queue.py:37 installs neither; it imports
        # services.review_proposals, which imports services.warehouse.
        program = (
            "import sys\n"
            "sys.modules['fastapi'] = None\n"
            "sys.modules['httpx'] = None\n"
            f"sys.path.insert(0, {_REVIEWER_DIR!r})\n"
            "from services import warehouse\n"
            "assert warehouse.CANCEL_SLOTS == 4, warehouse.CANCEL_SLOTS\n"
            "assert 'services.offload' not in sys.modules\n"
            "print('imported')\n"
        )
        done = subprocess.run(
            [sys.executable, "-c", program], capture_output=True, text=True, timeout=60
        )
        self.assertEqual(done.returncode, 0, done.stderr[-2000:])
        self.assertIn("imported", done.stdout)

    def test_a_hung_cancel_does_not_hold_up_process_exit(self):
        # concurrent.futures joins its workers at exit; these threads are
        # daemons, so a cancel stuck in its header read can't keep the
        # process alive.
        program = (
            "import sys, threading, types\n"
            f"sys.path.insert(0, {_REVIEWER_DIR!r})\n"
            "from services import warehouse\n"
            "config = types.SimpleNamespace(host='https://x.example',\n"
            "    _header_factory=lambda: threading.Event().wait())\n"
            "warehouse.cancel_statement(types.SimpleNamespace(config=config), 'st-1')\n"
            "assert warehouse.cancels_in_flight() == 1\n"
            "print('exiting')\n"
        )
        t = time.monotonic()
        done = subprocess.run(
            [sys.executable, "-c", program],
            capture_output=True,
            text=True,
            timeout=60,
        )
        self.assertEqual(done.returncode, 0, done.stderr[-2000:])
        self.assertIn("exiting", done.stdout)
        self.assertLess(time.monotonic() - t, 30)


# -- one upload at a time per content hash -------------------------------------


class TestUploadPerContentHash(_LoopCase):
    def setUp(self):
        super().setUp()
        rows = {}

        def find(content_hash):
            return rows.get(content_hash)

        def create(data):
            rows[data["content_hash"]] = {
                "document_name": data["document_name"],
                "upload_timestamp": "2026-12-09",
            }
            return DOC_ID

        self.db.find_document_by_content_hash.side_effect = find
        self.db.create_document_record.side_effect = create

    async def _upload_two(self, first: bytes, second: bytes, users=(ME, ME)):
        self.use(FakeWorkspace(files_s=SLOW))
        with (
            self.outside_world() as real_client,
            mock.patch.object(documents.ingest_poll, "kick_for_upload"),
        ):
            async with real_client(
                transport=httpx.ASGITransport(app=self.app), base_url="http://r"
            ) as c:

                def send(name, body, user):
                    return c.post(
                        "/api/documents/upload",
                        headers={"x-forwarded-email": user},
                        files={"file": (name, body, "application/pdf")},
                    )

                t = time.monotonic()
                results = await asyncio.gather(
                    send("a.pdf", first, users[0]), send("b.pdf", second, users[1])
                )
                return results, time.monotonic() - t

    def assert_one_document_and_one_409(self, a, b):
        self.assertEqual(sorted([a.status_code, b.status_code]), [200, 409])
        self.assertEqual(len(self.ws.uploads), 1, "exactly one files.upload")
        self.assertEqual(self.db.create_document_record.call_count, 1)
        self.assertEqual(documents._upload_locks, {}, "the lock is dropped after")

    async def test_one_user_uploading_the_same_bytes_twice_at_once(self):
        # Without the lock: 200 + a 500 from the per-user UNIQUE index
        # (migration 20260220_000001:74-76), and a second file in the volume.
        (a, b), _ = await self._upload_two(b"%PDF same", b"%PDF same")
        self.assert_one_document_and_one_409(a, b)

    async def test_two_users_uploading_the_same_bytes_at_once(self):
        # Without the lock: two rows and two files. The index is per user, the
        # route's duplicate check is global (lakehouse_db.py:834-843).
        (a, b), _ = await self._upload_two(
            b"%PDF same", b"%PDF same", users=(ME, "other.reviewer@example.com")
        )
        self.assert_one_document_and_one_409(a, b)

    async def test_different_files_still_upload_at_the_same_time(self):
        (a, b), took = await self._upload_two(b"%PDF one", b"%PDF two")
        self.assertEqual([a.status_code, b.status_code], [200, 200])
        self.assertEqual(len(self.ws.uploads), 2)
        self.assertLess(took, 2 * SLOW, "the two uploads overlapped")
        self.assertEqual(documents._upload_locks, {})


# -- the Lakebase calls ---------------------------------------------

# How long each faked Lakebase call blocks its thread in the per-route sweep.
# Twice MAX_STALL: on the loop, each one would stall it that long.
DB_SLOW = 0.2
_NOW = "2026-12-09T00:00:00Z"
_DOC = f"/api/documents/{DOC_ID}"


class SlowDb:
    """The routes' LakeRCMDatabase: each method call blocks its thread for
    `seconds`, then answers as `fake` (a MagicMock) does. Records every call
    with the name of the thread it ran on."""

    _PLAIN = frozenset({"pg_host", "pg_user", "pool"})

    def __init__(self, fake, seconds):
        self._fake = fake
        self._seconds = seconds
        self.calls: list[tuple[str, str]] = []

    def __getattr__(self, name):
        attr = getattr(self._fake, name)
        if name.isupper() or name in self._PLAIN or not callable(attr):
            return attr

        def call(*args, **kwargs):
            self.calls.append((name, threading.current_thread().name))
            if self._seconds:
                time.sleep(self._seconds)
            return attr(*args, **kwargs)

        return call


def _db_answers(db):
    """Answers every route below can render."""
    db.get_document_by_id.return_value = {
        "id": DOC_ID,
        "user_email": "uploader@example.com",
        "file_path": "dbfs:/Volumes/c/s/v/doc.pdf",
        "document_name": "doc.png",
        "file_size": 1,
        "document_type": None,
        "notes": None,
        "extracted_label": "denial_management",
        "processing_status": "pending",
        "created_at": _NOW,
        "updated_at": _NOW,
    }
    db.list_all_documents.return_value = []
    db.count_all_documents.return_value = 0
    db.get_latest_review_per_document.return_value = {}
    db.get_status_counts.return_value = {}
    db.list_review_draft_ids.return_value = [DOC_ID]
    db.get_document_elements.return_value = []
    db.get_document_extractions.return_value = {}
    db.get_extraction_comparisons.return_value = []
    review = {
        "id": "r-1",
        "document_id": DOC_ID,
        "reviewer_email": ME,
        "verdict": "correct",
        "created_at": _NOW,
        "updated_at": _NOW,
    }
    db.upsert_extraction_review.return_value = review
    db.get_extraction_review.return_value = review
    db.get_document_notes.return_value = None
    db.upsert_document_notes.return_value = {
        "document_id": DOC_ID,
        "user_email": ME,
        "note_text": "n",
    }
    db.get_review_draft.return_value = None
    db.upsert_review_draft.return_value = {"document_id": DOC_ID, "user_email": ME}
    db.delete_review_draft.return_value = True
    db.get_pending_documents.return_value = [
        {"id": DOC_ID, "file_path": "dbfs:/Volumes/c/s/v/doc.pdf"}
    ]
    db.get_documents_needing_timestamp_resync.return_value = []
    db.get_unreviewed_ready_documents.return_value = []
    db.get_gold_labels_by_paths.return_value = [
        {
            "document_path": "dbfs:/Volumes/c/s/v/doc.pdf",
            "extracted_at": _NOW,
            "is_automated": False,
        }
    ]
    db.update_document_status_with_timestamp.return_value = True
    proposal = {
        "id": "p-1",
        "document_id": DOC_ID,
        "review_reason": "invalid_icd10",
        "resolution": "deterministic",
        "source": "pane",
        "disposition": "pending",
    }
    db.list_review_proposals.return_value = [proposal]
    db.insert_review_proposal.return_value = proposal
    db.set_proposal_disposition.return_value = {**proposal, "disposition": "accepted"}
    db.list_conversations.return_value = [
        {"conversation_id": "c-1", "title": "t", "message_count": 1}
    ]
    db.get_documents_by_names.return_value = {
        "n1.pdf": {"id": DOC_ID, "status": "pending", "label": "denial_management"}
    }
    db._execute_query.return_value = []
    db.session_statement_timeout.return_value = "5s"


def _kg_rows(on_linked=None):
    """Warehouse rows: the KG panel's linked-documents read names one other
    document (so the panel asks Lakebase for its id); every other read is
    empty. on_linked runs, in the warehouse thread, when that read is made."""

    def rows(statement):
        if "ranked AS" in statement:
            if on_linked is not None:
                on_linked()
            return [
                {
                    "edge": "hasDiagnosis",
                    "neighbour": "M54.50",
                    "document_name": "n1.pdf",
                    "total": "1",
                }
            ]
        return []

    return rows


# (label, method, path, request kwargs, status): the 37 route handlers that
# call Lakebase.
_DB_ROUTES = (
    (
        "upload",
        "POST",
        "/api/documents/upload",
        {"files": {"file": ("a.pdf", b"%PDF one", "application/pdf")}},
        200,
    ),
    ("document list", "GET", "/api/documents/", {}, 200),
    ("status counts", "GET", "/api/documents/status-counts", {}, 200),
    ("draft ids", "GET", "/api/documents/drafts", {}, 200),
    ("document", "GET", _DOC, {}, 200),
    ("image", "GET", f"{_DOC}/image", {}, 200),
    ("comparisons", "GET", f"{_DOC}/comparisons", {}, 200),
    ("submit review", "POST", f"{_DOC}/review", {"json": {"verdict": "correct"}}, 200),
    ("review", "GET", f"{_DOC}/review", {}, 200),
    ("notes", "GET", f"{_DOC}/notes", {}, 200),
    ("save notes", "POST", f"{_DOC}/notes", {"json": {"note_text": "n"}}, 200),
    ("draft", "GET", f"{_DOC}/draft", {}, 200),
    ("save draft", "POST", f"{_DOC}/draft", {"json": {"verdict": "correct"}}, 200),
    ("discard draft", "DELETE", f"{_DOC}/draft", {}, 200),
    ("delete document", "DELETE", _DOC, {}, 200),
    ("sync status", "POST", "/api/documents/sync-status", {}, 200),
    ("remediation", "GET", f"{_DOC}/remediation", {}, 200),
    ("hold reasons", "GET", f"{_DOC}/hold-reasons", {}, 200),
    ("fidelity", "GET", f"{_DOC}/fidelity", {}, 200),
    ("proposals", "GET", f"{_DOC}/proposals", {}, 200),
    (
        "create proposal",
        "POST",
        f"{_DOC}/proposals",
        {
            "json": {
                "review_reason": "invalid_icd10",
                "resolution": "deterministic",
                "proposed_value": "M54.5",
            }
        },
        201,
    ),
    (
        "disposition",
        "PATCH",
        "/api/proposals/p-1",
        {"json": {"disposition": "accepted"}},
        200,
    ),
    ("conversations", "GET", "/api/conversations", {}, 200),
    ("conversation", "GET", "/api/conversations/c-1", {}, 200),
    ("delete conversation", "DELETE", "/api/conversations/c-1", {}, 200),
    ("kg neighbourhood", "GET", f"/api/kg/document/{DOC_ID}/neighbourhood", {}, 200),
    ("health", "GET", "/health", {}, 200),
    ("admin instance", "GET", "/api/admin/lakebase/instance", {}, 200),
    ("admin metrics", "GET", "/api/admin/lakebase/metrics", {}, 200),
    ("admin sessions", "GET", "/api/admin/lakebase/sessions", {}, 200),
    ("admin slow queries", "GET", "/api/admin/lakebase/slow_queries", {}, 200),
    ("admin top tables", "GET", "/api/admin/lakebase/top_tables", {}, 200),
    ("admin replication", "GET", "/api/admin/lakebase/replication", {}, 200),
    ("admin indexes", "GET", "/api/admin/lakebase/indexes", {}, 200),
    ("admin events", "GET", "/api/admin/lakebase/events", {}, 200),
    ("admin runtime", "GET", "/api/admin/runtime", {}, 200),
    ("admin health", "GET", "/api/admin/health", {}, 200),
)


class _LakebaseCase(_LoopCase):
    """_LoopCase with every Lakebase route mounted (admin too) and the routes'
    database a SlowDb over _fake_db()."""

    def setUp(self):
        super().setUp()
        _db_answers(self.db)
        self.slow = SlowDb(self.db, DB_SLOW)
        self.app.dependency_overrides[dependencies.get_lakercm_db] = lambda: self.slow
        self.app.include_router(admin.router, prefix="/api/admin")
        self.app.dependency_overrides[admin_auth.require_admin] = lambda: ME
        # admin's alembic head reads the boot database, not the dependency.
        saved = dependencies.lakercm_db
        dependencies.lakercm_db = self.slow
        self.addCleanup(setattr, dependencies, "lakercm_db", saved)
        self.use(FakeWorkspace(rows=_kg_rows()))
        for target in (
            (documents.ingest_poll, "kick_for_upload"),
            (documents, "trigger_analytics_pipeline"),
            (proposals, "trigger_analytics_pipeline"),
        ):
            patch = mock.patch.object(*target)
            patch.start()
            self.addCleanup(patch.stop)

    def assert_on_the_db_pool(self, what):
        self.assertTrue(self.slow.calls, f"{what}: no Lakebase call was made")
        where = sorted({thread for _, thread in self.slow.calls})
        self.assertTrue(
            all(t.startswith("offload-db") for t in where),
            f"{what}: Lakebase calls ran on {where}, not offload's DB pool",
        )

    async def loop_stall_while(self, coro):
        """The worst loop stall while coro runs (measure()'s ticker)."""
        stop = asyncio.Event()
        worst = [0.0]

        async def ticker():
            while not stop.is_set():
                t = time.monotonic()
                await asyncio.sleep(TICK)
                worst[0] = max(worst[0], time.monotonic() - t - TICK)

        gc.collect()
        gc.disable()
        try:
            tick = asyncio.create_task(ticker())
            await asyncio.sleep(TICK)
            await coro
            stop.set()
            await tick
        finally:
            gc.enable()
        return worst[0]


class TestLakebaseCallSites(_LakebaseCase):
    """Every route handler's Lakebase calls run on offload's DB
    pool, off the loop."""

    async def test_every_route_s_lakebase_calls_run_off_the_loop(self):
        self.assertEqual(len(_DB_ROUTES), 37)
        for label, method, path, kwargs, status in _DB_ROUTES:
            with self.subTest(route=label):
                self.slow.calls.clear()
                await self.assert_route_leaves_loop_free(
                    method, path, status=status, **dict(kwargs)
                )
                self.assert_on_the_db_pool(label)

    async def test_a_sync_with_200_status_writes_leaves_the_loop_free(self):
        # L10: one write per changed document, no cap. 200
        # short writes add up on the loop like one long call.
        paths = [f"dbfs:/Volumes/c/s/v/n{i}.pdf" for i in range(200)]
        self.db.get_pending_documents.return_value = [
            {"id": f"d{i}", "file_path": p} for i, p in enumerate(paths)
        ]
        self.db.get_gold_labels_by_paths.return_value = [
            {"document_path": p, "extracted_at": _NOW, "is_automated": False}
            for p in paths
        ]
        self.slow = SlowDb(self.db, 0.003)
        resp = await self.assert_route_leaves_loop_free(
            "POST", "/api/documents/sync-status"
        )
        self.assertEqual(resp.json()["pending"], 200)
        self.assert_on_the_db_pool("sync status")

    async def test_the_admin_routes_sdk_calls_leave_the_loop_free(self):
        # The boot client makes them, as
        # before: get_workspace_client, the app's service principal.
        self.slow = SlowDb(self.db, 0)
        self.use(FakeWorkspace(me_s=SLOW, endpoint_s=SLOW))
        for path, call in (
            ("/api/admin/health", "current_user.me"),
            ("/api/admin/lakebase/instance", "postgres.get_endpoint"),
        ):
            with self.subTest(path=path):
                self.ws.calls.clear()
                await self.assert_route_leaves_loop_free("GET", path)
                self.assertEqual([c for c, _ in self.ws.calls], [call])

    async def test_the_monitor_s_boot_read_leaves_the_loop_free(self):
        self.db.pool = object()
        self.db._execute_query.return_value = [{"new_state": "ACTIVE"}]
        monitor = lakebase_monitor.LakebaseMonitor(self.ws, "ep")
        monitor._stop.set()  # the boot read only, no ticks
        stall = await self.loop_stall_while(monitor._run())
        self.assertLess(stall, MAX_STALL, f"the loop stalled {stall:.2f} s")
        self.assertEqual(monitor._last_state, "ACTIVE")
        self.assertEqual([c for c, _ in self.slow.calls], ["_execute_query"])

    async def test_one_upload_s_lakebase_calls_run_inside_its_hash_lock(self):
        # The duplicate check and the row, off the loop, and still
        # one at a time per content hash (TestUploadPerContentHash).
        held: list[bool] = []

        def find(content_hash):
            held.append(content_hash in documents._upload_locks)
            return None

        self.db.find_document_by_content_hash.side_effect = find
        await self.assert_route_leaves_loop_free(
            "POST",
            "/api/documents/upload",
            files={"file": ("a.pdf", b"%PDF two", "application/pdf")},
        )
        self.assertEqual(held, [True])
        self.assertEqual(
            [c for c, _ in self.slow.calls],
            ["find_document_by_content_hash", "create_document_record"],
        )
        self.assert_on_the_db_pool("upload")


class TestLakebaseAdmission(_LakebaseCase):
    """run_db is sized db_pool_max_connections, and a full pool
    refuses with a fixed 503 + Retry-After, nothing run."""

    def setUp(self):
        super().setUp()
        self.slow = SlowDb(self.db, 0)

    def assert_busy(self, resp):
        self.assertEqual(resp.status_code, 503, resp.text[:300])
        self.assertEqual(resp.json()["detail"], offload.BUSY_DETAIL)
        self.assertEqual(resp.headers["retry-after"], str(offload.RETRY_AFTER_S))

    def test_the_db_pool_is_sized_by_db_pool_max_connections(self):
        importlib.import_module("main")  # sizes it at import, before serving
        self.assertEqual(offload.DB.workers, config.settings.db_pool_max_connections)
        self.assertEqual(offload.DB.capacity, 2 * offload.DB.workers)
        pool = offload.Pool("test", 10)
        pool.resize(3)
        self.assertEqual((pool.workers, pool.capacity), (3, 6))

    async def test_a_full_db_pool_refuses_with_a_503_and_runs_nothing(self):
        with _HeldPool(offload.DB) as held:
            for path in (
                "/api/documents/status-counts",
                _DOC,
                "/api/conversations",
                "/health",
                "/api/admin/lakebase/metrics",
            ):
                with self.subTest(path=path):
                    self.slow.calls.clear()
                    resp, _, _ = await self.measure("GET", path)
                    self.assert_busy(resp)
                    self.assertEqual(self.slow.calls, [], "refused before it ran")
            self.assertEqual(offload.DB.in_use, len(held.futures))

            # The relay's feedback lookup runs on asyncio's default executor
            # (chat.py:908), not this pool: a thumbs still answers.
            thumb = await self.assert_route_leaves_loop_free(
                "POST", "/api/chat/feedback", json={"trace_id": "tr-1", "value": True}
            )
            self.assertEqual(thumb.json(), {"status": "ok"})
        self.assertEqual(offload.DB.in_use, 0)

    async def test_a_refused_conversation_delete_does_nothing(self):
        # Refused before the owner check: no agent cleanup, no audit row (the
        # audit insert would need the same full pool).
        with _HeldPool(offload.DB):
            resp, _, _ = await self.measure("DELETE", "/api/conversations/c-1")
        self.assert_busy(resp)
        self.assertEqual(self.slow.calls, [])
        self.assertFalse([p for p in self.agent.auth if p.startswith("/threads/")])

    async def test_the_draft_badges_stay_cosmetic_on_a_full_pool(self):
        # list_review_drafts never fails the list page (documents.py).
        with _HeldPool(offload.DB):
            resp, _, _ = await self.measure("GET", "/api/documents/drafts")
        self.assertEqual(resp.status_code, 200)
        self.assertEqual(resp.json(), {"document_ids": []})

    async def test_the_kg_panel_lists_linked_documents_unopenable_on_a_full_pool(self):
        # The pool fills while the panel's warehouse reads run. Its Lakebase
        # lookup is advisory (_resolve_documents): listed, not openable.
        held: list = []

        def fill():
            if not held:
                pool = _HeldPool(offload.DB)
                pool.__enter__()
                held.append(pool)

        self.use(FakeWorkspace(rows=_kg_rows(on_linked=fill)))
        try:
            resp, _, _ = await self.measure(
                "GET", f"/api/kg/document/{DOC_ID}/neighbourhood"
            )
        finally:
            for pool in held:
                pool.__exit__(None, None, None)
        self.assertEqual(resp.status_code, 200, resp.text[:300])
        (entry,) = resp.json()["linked"].values()
        self.assertEqual(
            entry["documents"],
            [{"name": "n1.pdf", "id": None, "status": None, "label": None}],
        )
        self.assertNotIn("get_documents_by_names", [c for c, _ in self.slow.calls])

    async def test_the_db_and_sdk_pools_never_wait_on_each_other(self):
        # One class per closure: a Lakebase route answers with
        # the SDK pool full, and a warehouse route with the DB pool full.
        with _HeldPool(offload.SDK):
            counts, _, _ = await self.measure("GET", "/api/documents/status-counts")
        self.assertEqual(counts.status_code, 200)
        with _HeldPool(offload.DB):
            summary, _, _ = await self.measure("GET", "/api/analytics/summary")
        self.assertEqual(summary.status_code, 200, summary.text[:300])

    async def test_a_lakebase_route_answers_with_the_default_executor_full(self):
        # The DB calls don't take the relay's
        # workers, and the relay's don't take theirs.
        loop = asyncio.get_running_loop()
        loop.set_default_executor(concurrent.futures.ThreadPoolExecutor(2))
        release = threading.Event()
        held = [loop.run_in_executor(None, release.wait) for _ in range(2)]
        try:
            self.slow = SlowDb(self.db, DB_SLOW)
            resp, stall, ping_late = await asyncio.wait_for(
                self.measure("GET", "/api/documents/status-counts"), timeout=5
            )
            self.assertEqual(resp.status_code, 200)
            self.assert_loop_free(
                "status counts, default executor full", stall, ping_late
            )
        finally:
            release.set()
            await asyncio.gather(*held)


@unittest.skipUnless(_HAVE_DEPS, "reviewer app dependencies not installed")
class TestAQuietLakebasePeer(_LakebaseCase):
    """Over real libpq: a Lakebase peer that ACKs
    and goes quiet, behind /health. The loop stays free until the client
    deadline ends the call."""

    async def test_the_loop_is_free_while_n16_s_deadline_runs_out(self):
        from psycopg_pool.base import AttemptWithBackoff

        from tests._scripted_postgres import _ScriptedPostgres

        server = _ScriptedPostgres(silent_from="SELECT 1")
        self.addCleanup(server.close)
        settings = config.settings
        for patch in (
            mock.patch.dict(os.environ, server.env()),
            mock.patch.object(settings, "db_health_timeout_seconds", 0.4),
            mock.patch.object(settings, "db_query_timeout_seconds", 0.6),
            mock.patch.object(settings, "db_pool_check_timeout_seconds", 0.3),
            mock.patch.object(settings, "db_pool_timeout_seconds", 2.0),
            mock.patch.object(settings, "db_pool_min_connections", 1),
            mock.patch.object(settings, "db_pool_max_connections", 2),
            mock.patch.object(lakehouse_db, "_instrument_psycopg_safely", lambda: None),
            mock.patch.object(AttemptWithBackoff, "INITIAL_DELAY", 0.05),
        ):
            patch.start()
            self.addCleanup(patch.stop)
        ws = mock.MagicMock()
        ws.postgres.generate_database_credential.return_value = SimpleNamespace(
            token="tok"
        )
        db = lakehouse_db.LakeRCMDatabase(workspace_client=ws)
        self.addCleanup(db.close)
        db.pool.wait(timeout=5)
        self.slow = db

        t0 = time.monotonic()
        resp, stall, ping_late = await self.measure("GET", "/health")
        took = time.monotonic() - t0
        self.assertEqual(resp.status_code, 200, resp.text[:300])
        self.assertFalse(resp.json()["database_connected"])
        self.assertIn("SELECT 1", server.statements())
        # The call waited out its health bound plus the reply slack ...
        self.assertGreater(took, 0.4)
        # ... with the loop free all along.
        self.assert_loop_free("/health, quiet Lakebase peer", stall, ping_late)


# -- the 45-minute credential rotation -----------------------------------------


class _PooledConnection:
    """What _execute_query uses of a pooled connection. Its one row is the
    pool it came from. auth_error: every statement fails as an expired
    credential does."""

    def __init__(self, pool, auth_error):
        self.pool = pool
        self.closed = False
        self._auth_error = auth_error
        self.info = SimpleNamespace(
            transaction_status=importlib.import_module(
                "psycopg"
            ).pq.TransactionStatus.IDLE
        )

    def client_deadline(self, _deadline):
        return contextlib.nullcontext()

    @contextlib.contextmanager
    def cursor(self, **_kw):
        yield self

    def execute(self, _query, _params=()):
        if self._auth_error:
            time.sleep(0.1)  # every thread is in here before any retries
            raise importlib.import_module("psycopg").OperationalError(
                "password authentication failed for user"
            )

    def fetchall(self):
        return [{"pool": self.pool}]

    def commit(self):
        pass


@unittest.skipUnless(_HAVE_DEPS, "reviewer app dependencies not installed")
class TestCredentialRotation(unittest.TestCase):
    """lakehouse_db's pool (re)builds happen once, however many DB threads
    reach them together. Only the default executor's few relay
    calls run beside the loop's; with run_db's threads, eight crossing the
    45-minute mark at once each closed the pool, minted a credential and built
    a pool, and some checked out of a pool another had just closed."""

    THREADS = 8
    MINT_S = 0.2

    def setUp(self):
        self.pools: list = []
        self.mints = 0
        self.lock = threading.Lock()
        self.fail_build = False
        self.auth_error_pools: set = set()
        test = self
        psycopg_pool = importlib.import_module("psycopg_pool")

        class FakePool:
            def __init__(self, *_args, **_kwargs):
                if test.fail_build:
                    raise RuntimeError("the endpoint didn't answer")
                time.sleep(0.05)  # psycopg_pool starts its workers
                self.closed = False
                with test.lock:
                    test.pools.append(self)

            def close(self, timeout=5.0):
                time.sleep(0.02)  # psycopg_pool waits for its workers
                self.closed = True

            @contextlib.contextmanager
            def connection(self, timeout=None):
                if self.closed:
                    raise psycopg_pool.PoolClosed("the pool is already closed")
                yield _PooledConnection(self, self in test.auth_error_pools)

        for patch in (
            mock.patch.object(lakehouse_db, "ConnectionPool", FakePool),
            mock.patch.object(lakehouse_db, "_instrument_psycopg_safely", lambda: None),
        ):
            patch.start()
            self.addCleanup(patch.stop)
        self.ws = mock.MagicMock()
        self.ws.postgres.generate_database_credential.side_effect = self._mint

    def _mint(self, endpoint):
        with self.lock:
            self.mints += 1
            n = self.mints
        time.sleep(self.MINT_S)
        return SimpleNamespace(token=f"tok-{n}")

    def _db(self):
        db = lakehouse_db.LakeRCMDatabase(workspace_client=self.ws)
        self.addCleanup(db.close)
        return db

    def _query_together(self, db):
        """THREADS threads run one query each, released at once. Returns the
        pools their rows came from and the errors they raised."""
        start = threading.Barrier(self.THREADS)
        served, errors = [], []

        def one():
            start.wait(5)
            try:
                served.append(db._execute_query("SELECT 1")[0]["pool"])
            except Exception as exc:  # noqa: BLE001 - recorded, asserted below
                errors.append(exc)

        threads = [threading.Thread(target=one) for _ in range(self.THREADS)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(10)
        return served, errors

    def test_threads_crossing_the_45_minute_mark_mint_once_and_build_one_pool(self):
        db = self._db()
        self.assertEqual((self.mints, len(self.pools)), (1, 1))
        db._last_password_refresh -= lakehouse_db.TOKEN_REFRESH_INTERVAL_SECONDS
        served, errors = self._query_together(db)
        self.assertEqual(errors, [])
        self.assertEqual(self.mints, 2, "one credential for the rotation")
        self.assertEqual(len(self.pools), 2, "one new pool")
        self.assertTrue(self.pools[0].closed)
        self.assertEqual({id(p) for p in served}, {id(self.pools[1])})
        self.assertIs(db.pool, self.pools[1])

    def test_threads_that_find_no_pool_build_one(self):
        # The boot connect failed (lazy init on the first request).
        self.fail_build = True
        db = self._db()
        self.assertIsNone(db.pool)
        self.fail_build = False
        served, errors = self._query_together(db)
        self.assertEqual(errors, [])
        self.assertEqual(len(self.pools), 1)
        self.assertEqual({id(p) for p in served}, {id(self.pools[0])})

    def test_auth_errors_on_one_pool_rebuild_it_once(self):
        db = self._db()
        self.auth_error_pools.add(self.pools[0])
        served, errors = self._query_together(db)
        self.assertEqual(errors, [])
        self.assertEqual(len(self.pools), 2, "one rebuild for one failed pool")
        self.assertEqual({id(p) for p in served}, {id(self.pools[1])})

    def test_a_rotation_is_waited_for_no_longer_than_the_pool_wait(self):
        # A mint that hangs holds the rotation, not every other DB call: they
        # give up at their pool wait, as on a full pool.
        psycopg_pool = importlib.import_module("psycopg_pool")
        db = self._db()
        minting, release = threading.Event(), threading.Event()

        def hung_mint(endpoint):
            minting.set()
            release.wait(5)
            return SimpleNamespace(token="tok-late")

        self.ws.postgres.generate_database_credential.side_effect = hung_mint
        db._last_password_refresh -= lakehouse_db.TOKEN_REFRESH_INTERVAL_SECONDS
        rotating = threading.Thread(target=db._execute_query, args=("SELECT 1",))
        rotating.start()
        self.addCleanup(rotating.join, 10)
        self.addCleanup(release.set)
        self.assertTrue(minting.wait(5))
        t0 = time.monotonic()
        with self.assertRaises(psycopg_pool.PoolTimeout):
            db._execute_query("SELECT 1", timeout_s=0.3)
        self.assertLess(time.monotonic() - t0, 2.0)


# -- one pending proposal per target ------------------------------

_PROPOSAL_BODY = {
    "review_reason": "invalid_icd10",
    "resolution": "deterministic",
    "correction_key": "id:3",
    "proposed_value": "M54.5",
}


def _as_uuid(value) -> str:
    """How Postgres compares a uuid column: one canonical value per spelling."""
    import uuid

    return str(uuid.UUID(str(value)))


class _ProposalServer:
    """The Postgres behaviour the one-pending rule rests on, under the REAL
    LakeRCMDatabase._execute_query, at READ COMMITTED:
    - every statement of one _execute_query runs on one connection, in order;
    - pg_advisory_xact_lock is held from its statement until that
      connection's COMMIT or ROLLBACK returns;
    - an UPDATE matches the rows committed when it runs, and its changes, like
      an INSERT's row, show to others only at COMMIT; ROLLBACK drops them;
    - document_id compares as uuid (any spelling of one id is one document).
    Each INSERT takes INSERT_S, so creates that nothing serializes overlap.
    hold_commits makes the next COMMIT wait for commit_go before it applies
    anything or releases its locks; fail_inserts makes that many INSERTs fail."""

    INSERT_S = 0.2

    def __init__(self):
        self.rows: list[dict] = []  # committed
        self.statements: list[tuple[int, str]] = []  # (connection, first word)
        self.table = threading.Lock()
        self._locks: dict = {}
        self._locks_guard = threading.Lock()
        self.connections = 0
        self.inserted = 0
        self.hold_commits = threading.Event()
        self.commit_started = threading.Event()
        self.commit_go = threading.Event()
        self.fail_inserts = 0

    def advisory_lock(self, key) -> threading.Lock:
        with self._locks_guard:
            return self._locks.setdefault(key, threading.Lock())

    def seed_pending(self, correction_key="id:3"):
        self.rows.append(
            {
                "id": "00000000-0000-0000-0002-000000000001",
                "document_id": _as_uuid(DOC_ID),
                "correction_key": correction_key,
                "disposition": "pending",
            }
        )

    def pending(self, correction_key="id:3"):
        return [
            r
            for r in self.rows
            if r["correction_key"] == correction_key and r["disposition"] == "pending"
        ]


class _ProposalConnection:
    """One pooled connection to _ProposalServer."""

    def __init__(self, server: _ProposalServer):
        self.server = server
        with server.table:
            server.connections += 1
            self.n = server.connections
        self.closed = False
        self.held: list = []
        self._superseding: list = []  # committed rows this transaction supersedes
        self._inserting: list = []  # rows this transaction inserts
        self._rows: list = []
        self.rowcount = 0
        self._pq = importlib.import_module("psycopg").pq
        self.info = SimpleNamespace(transaction_status=self._pq.TransactionStatus.IDLE)

    def client_deadline(self, _deadline):
        return contextlib.nullcontext()

    @contextlib.contextmanager
    def cursor(self, **_kw):
        yield self

    def execute(self, query, params=()):
        server = self.server
        q = " ".join(query.split())
        self.info.transaction_status = self._pq.TransactionStatus.INTRANS
        server.statements.append((self.n, q.split()[0]))
        if q.startswith("SELECT pg_advisory_xact_lock"):
            lock = server.advisory_lock(params[0])
            lock.acquire()
            self.held.append(lock)
            self._rows = [{"pg_advisory_xact_lock": ""}]
        elif q.startswith(
            "UPDATE public.document_review_proposals SET disposition = 'superseded'"
        ):
            keyed = len(params) == 2
            with server.table:
                hits = [
                    r
                    for r in server.rows
                    if r["document_id"] == _as_uuid(params[0])
                    and r["disposition"] == "pending"
                    and (
                        r["correction_key"] == params[1]
                        if keyed
                        else r["correction_key"] is None
                    )
                ]
            self._superseding.extend(hits)
            self.rowcount, self._rows = len(hits), []
        elif q.startswith("INSERT INTO public.document_review_proposals"):
            time.sleep(server.INSERT_S)
            with server.table:
                if server.fail_inserts:
                    server.fail_inserts -= 1
                    raise importlib.import_module("psycopg").DataError(
                        "the insert failed (simulated)"
                    )
                server.inserted += 1
                row = {
                    "id": f"00000000-0000-0000-0001-{server.inserted:012d}",
                    "document_id": _as_uuid(params[0]),
                    "review_reason": params[1],
                    "resolution": params[2],
                    "source": params[3],
                    "field_name": params[4],
                    "correction_key": params[5],
                    "observed_value": params[6],
                    "proposed_value": params[7],
                    "rationale": params[8],
                    "candidates": [],
                    "model": params[10],
                    "withheld": params[11],
                    "disposition": params[12],
                    "proposed_at": _NOW,
                }
            self._inserting.append(row)
            self.rowcount, self._rows = 1, [dict(row)]
        else:
            raise AssertionError(f"unexpected statement: {q[:80]}")

    def fetchall(self):
        return self._rows

    def _end(self):
        self._superseding, self._inserting = [], []
        while self.held:
            self.held.pop().release()
        self.info.transaction_status = self._pq.TransactionStatus.IDLE

    def commit(self):
        server = self.server
        if server.hold_commits.is_set():
            server.commit_started.set()
            server.commit_go.wait(5)
        with server.table:
            for r in self._superseding:
                if r["disposition"] == "pending":
                    r["disposition"] = "superseded"
            server.rows.extend(self._inserting)
        self._end()

    def rollback(self):
        self._end()

    def close(self):
        self._end()
        self.closed = True


class TestOnePendingProposalPerTarget(_LoopCase):
    """POST /documents/{id}/proposals supersedes the target's pending proposal
    and inserts the new one. On the loop thread both run with no
    await between them, so one process never interleaved two. On run_db's
    threads they can: a probe of an earlier version got 201/201 and two
    pending. The fix holds the target's advisory lock across both, in one
    transaction (lakehouse_db.insert_review_proposal, supersede_pending), keyed
    by the canonical document id."""

    def setUp(self):
        super().setUp()
        self.server = server = _ProposalServer()

        class FakePool:
            def __init__(self, *_args, **_kwargs):
                self.closed = False

            def close(self, timeout=5.0):
                self.closed = True

            @contextlib.contextmanager
            def connection(self, timeout=None):
                yield _ProposalConnection(server)

        for patch in (
            mock.patch.object(lakehouse_db, "ConnectionPool", FakePool),
            mock.patch.object(lakehouse_db, "_instrument_psycopg_safely", lambda: None),
        ):
            patch.start()
            self.addCleanup(patch.stop)
        ws = mock.MagicMock()
        ws.postgres.generate_database_credential.return_value = SimpleNamespace(
            token="tok"
        )
        self.real_db = lakehouse_db.LakeRCMDatabase(workspace_client=ws)
        self.addCleanup(self.real_db.close)
        # The document check's own read isn't what's under test.
        self.real_db.get_document_by_id = lambda _id: {"id": DOC_ID}
        self.app.dependency_overrides[dependencies.get_lakercm_db] = (
            lambda: self.real_db
        )
        self.addCleanup(server.commit_go.set)

    @contextlib.asynccontextmanager
    async def client(self):
        with self.outside_world() as real_client:
            async with real_client(
                transport=httpx.ASGITransport(app=self.app), base_url="http://r"
            ) as c:
                yield c

    def create(self, c, document_id=DOC_ID, **body):
        return c.post(
            f"/api/documents/{document_id}/proposals",
            headers={"x-forwarded-email": ME},
            json={**_PROPOSAL_BODY, **body},
        )

    def statements_per_connection(self):
        per: dict = {}
        for n, word in self.server.statements:
            per.setdefault(n, []).append(word)
        return list(per.values())

    async def test_concurrent_creates_for_one_target_leave_one_pending(self):
        async with self.client() as c:
            results = await asyncio.gather(*(self.create(c) for _ in range(4)))
        self.assertEqual([r.status_code for r in results], [201] * 4)
        self.assertEqual(len(self.server.pending()), 1, "one pending card per target")
        self.assertEqual(
            sorted(r["disposition"] for r in self.server.rows),
            ["pending", "superseded", "superseded", "superseded"],
        )
        # Each create: the lock, the supersede and the insert, on one
        # connection (one transaction, one COMMIT).
        self.assertEqual(
            self.statements_per_connection(), [["SELECT", "UPDATE", "INSERT"]] * 4
        )

    async def test_creates_for_different_targets_still_run_at_once(self):
        async with self.client() as c:
            t = time.monotonic()
            a, b = await asyncio.gather(
                self.create(c, correction_key="id:3"),
                self.create(c, correction_key="id:4"),
            )
            took = time.monotonic() - t
        self.assertEqual([a.status_code, b.status_code], [201, 201])
        self.assertEqual(len(self.server.pending("id:3")), 1)
        self.assertEqual(len(self.server.pending("id:4")), 1)
        self.assertLess(
            took, 2 * _ProposalServer.INSERT_S, "the two inserts overlapped"
        )

    async def test_a_cancelled_create_keeps_its_target_locked_through_its_commit(
        self,
    ):
        # The lock lives in the DB thread's transaction, not in the awaiting
        # request, and it holds until COMMIT returns: the first create's
        # INSERT is done and its COMMIT is held, its request is gone, and the
        # second create still waits at the lock.
        self.server.hold_commits.set()
        async with self.client() as c:
            first = asyncio.create_task(self.create(c))
            self.assertTrue(await asyncio.to_thread(self.server.commit_started.wait, 5))
            self.server.hold_commits.clear()  # only the first COMMIT waits
            first.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await first
            second = asyncio.create_task(self.create(c))
            await asyncio.sleep(0.6)  # past the second's INSERT_S, had it run
            self.assertFalse(second.done(), "the second create waits at the lock")
            self.assertEqual(self.server.rows, [], "nothing committed yet")
            self.server.commit_go.set()  # the first COMMIT goes through
            resp = await asyncio.wait_for(second, 5)
        self.assertEqual(resp.status_code, 201)
        self.assertEqual(
            [r["disposition"] for r in self.server.rows], ["superseded", "pending"]
        )

    async def test_a_create_that_fails_rolls_back_and_frees_its_target(self):
        # One transaction: the INSERT fails, so its supersede doesn't land
        # either (the earlier pending card stays), and the ROLLBACK releases
        # the lock for the next create.
        self.server.seed_pending()
        self.server.fail_inserts = 1
        async with self.client() as c:
            failed = await self.create(c)
            self.assertEqual(failed.status_code, 500)
            self.assertEqual(
                [r["disposition"] for r in self.server.rows],
                ["pending"],
                "the failed create's supersede was rolled back",
            )
            resp = await asyncio.wait_for(self.create(c), 5)
        self.assertEqual(resp.status_code, 201)
        self.assertEqual(
            [r["disposition"] for r in self.server.rows], ["superseded", "pending"]
        )

    async def test_every_spelling_of_one_document_id_takes_one_lock(self):
        # Postgres compares document_id as uuid: dashed, compact and upper case
        # are one document, so they must be one target.
        spellings = (DOC_ID, DOC_ID.replace("-", ""), DOC_ID.upper())
        async with self.client() as c:
            results = await asyncio.gather(
                *(self.create(c, document_id=s) for s in spellings)
            )
        self.assertEqual([r.status_code for r in results], [201] * 3)
        self.assertEqual(len(self.server.pending()), 1, "one pending card per target")

    def test_the_lock_key_is_one_per_target(self):
        key = lakehouse_db.proposal_target_lock_key
        self.assertEqual(key(DOC_ID, "id:3"), key(DOC_ID, "id:3"))
        self.assertNotEqual(key(DOC_ID, "id:3"), key(DOC_ID, "id:4"))
        self.assertNotEqual(key(DOC_ID, "id:3"), key("another-document", "id:3"))
        # Keyless: None and "" are the same target, as in the supersede.
        self.assertEqual(key(DOC_ID, None), key(DOC_ID, ""))
        self.assertTrue(-(2**63) <= key(DOC_ID, "id:3") < 2**63)
        # Every spelling Postgres accepts for one uuid is one key.
        compact = DOC_ID.replace("-", "")
        for spelling in (
            compact,
            DOC_ID.upper(),
            "{" + DOC_ID + "}",
            "-".join(compact[i : i + 4] for i in range(0, 32, 4)),
        ):
            with self.subTest(spelling=spelling):
                self.assertEqual(key(spelling, "id:3"), key(DOC_ID, "id:3"))
        # Not a uuid: hashed as given (Postgres refuses it in the same
        # transaction), never an error here.
        self.assertIsInstance(key("not-a-uuid", "id:3"), int)


# -- pins: true either way ---------------------------------------------------


class TestPins(_LoopCase):
    async def test_the_requests_context_reaches_the_sdk_call(self):
        # OTel's span parent travels in contextvars. run_in_executor alone
        # doesn't carry them into the worker; the offload has to.
        for path, call in (
            ("/api/analytics/summary", "execute_statement"),
            (f"/api/kg/document/{DOC_ID}/neighbourhood", "execute_statement"),
            ("/health", "current_user.me"),
        ):
            with self.subTest(path=path):
                self.use(FakeWorkspace())
                resp, _, _ = await self.measure("GET", path)
                self.assertEqual(resp.status_code, 200)
                seen = {p for c, p in self.ws.calls if c == call}
                self.assertEqual(seen, {path.split("?")[0]})

    async def test_a_poll_past_its_deadline_is_still_a_504(self):
        self.use(FakeWorkspace(polls=10**6))
        with (
            mock.patch.object(warehouse_svc, "_POLL_INTERVAL_S", 0.01),
            mock.patch.object(warehouse_svc, "_default_deadline_s", 0.05),
        ):
            resp, _, _ = await self.measure("GET", "/api/analytics/summary")
        self.assertEqual(resp.status_code, 504)
        self.assertEqual(resp.json()["detail"], "Warehouse query timed out")

    async def test_a_kg_read_past_its_deadline_is_still_the_panels_fixed_error(self):
        # services/warehouse.py:76 raises WarehouseReadError; the panel answers
        # 200 with its fixed error text (kg.py:405-419).
        from services import warehouse

        self.use(FakeWorkspace(polls=10**6))
        with (
            mock.patch.object(warehouse, "_POLL_INTERVAL_S", 0.01),
            mock.patch.object(warehouse, "_default_deadline_s", 0.05),
        ):
            resp, _, _ = await self.measure(
                "GET", f"/api/kg/document/{DOC_ID}/neighbourhood"
            )
        self.assertEqual(resp.status_code, 200, resp.text[:300])
        self.assertEqual(resp.json()["error"], kg.KG_NEIGHBOURHOOD_ERROR)
        self.assertEqual(resp.json()["edges"], [])


# -- a failed submit never reaches a response body ----------------------------

# What a real submit failure carries: the warehouse's words, naming a catalog
# and a table.
_SUBMIT_SECRET = "[TABLE_OR_VIEW_NOT_FOUND] secret_catalog.hidden.gold_claim_codes"


class TestASubmitFailureNeverReachesABody(_LoopCase):
    """Every route that runs a warehouse statement, through the real
    services/warehouse.run_statement and its real submit: only requests.post
    (an error answer) or the SDK's header read (an SDK exception) is faked."""

    real_submit = True

    # path -> (status, detail) for an error answer (WarehouseReadError), then
    # for an SDK exception from inside the submit. detail None: not JSON
    # (Starlette's own 500) or not an error body.
    ROUTES = {
        "/api/analytics/summary": (
            (500, "Warehouse query failed; see the app logs"),
            (500, "Failed to get analytics summary; see the app logs"),
        ),
        "/api/analytics/trend": (
            (500, "Warehouse query failed; see the app logs"),
            (500, "Failed to get analytics trend; see the app logs"),
        ),
        "/api/analytics/processing-metrics": (
            (500, "Warehouse query failed; see the app logs"),
            (500, "Failed to get processing metrics; see the app logs"),
        ),
        "/api/analytics/reviewers": (
            (500, "Warehouse query failed; see the app logs"),
            (500, "Failed to get reviewer list; see the app logs"),
        ),
        "/api/analytics/recent-reviews": (
            (500, "Warehouse query failed; see the app logs"),
            (500, "Failed to get recent reviews; see the app logs"),
        ),
        f"/api/kg/document/{DOC_ID}/neighbourhood": ((200, None), (200, None)),
        f"/api/documents/{DOC_ID}/remediation": (
            (503, "Remediation unavailable; see the app logs"),
            (500, "Failed to build remediation; see the app logs"),
        ),
        f"/api/documents/{DOC_ID}/hold-reasons": (
            (503, "Hold reasons unavailable; see the app logs"),
            (500, None),
        ),
        f"/api/documents/{DOC_ID}/fidelity": ((200, None), (200, None)),
    }

    async def get(self, path):
        with self.outside_world() as real_client:
            async with real_client(
                transport=httpx.ASGITransport(
                    app=_ContextMiddleware(self.app), raise_app_exceptions=False
                ),
                base_url="http://reviewer",
            ) as c:
                return await c.get(path, headers={"x-forwarded-email": ME})

    def assert_nothing_leaks(self, path, response, status, detail):
        self.assertEqual(response.status_code, status, response.text[:300])
        for text in (
            _SUBMIT_SECRET,
            "secret_catalog",
            "gold_claim_codes",
            "BAD_REQUEST",
            "BadRequest",
            "Traceback",
        ):
            self.assertNotIn(text, response.text)
        if detail is not None:
            self.assertEqual(response.json()["detail"], detail)
        if "/neighbourhood" in path:
            self.assertEqual(response.json()["error"], kg.KG_NEIGHBOURHOOD_ERROR)
        if path.endswith("/fidelity"):
            self.assertFalse(response.json()["has_finding"])

    async def test_an_error_answer_from_the_submit_stays_in_the_log(self):
        posts: list[str] = []

        def answer_400(url, **_kw):
            posts.append(url)
            error = {"error_code": "BAD_REQUEST", "message": _SUBMIT_SECRET}
            return SimpleNamespace(
                status_code=400, json=lambda: error, text=json.dumps(error)
            )

        for path, ((status, detail), _) in self.ROUTES.items():
            with self.subTest(path=path):
                self.use(FakeWorkspace())
                analytics._reviewers_cache["ts"] = 0.0
                posts.clear()
                with (
                    mock.patch.object(warehouse_svc.requests, "post", answer_400),
                    self.assertLogs(level="INFO") as logs,
                ):
                    response = await self.get(path)
                self.assert_nothing_leaks(path, response, status, detail)
                self.assertTrue(posts, "the real submit ran")
                self.assertEqual(
                    set(posts), {f"{HOST}/api/2.0/sql/statements"}, "submits only"
                )
                self.assertNotIn(
                    "execute_statement",
                    [c for c, _ in self.ws.calls],
                    "never the SDK's submit",
                )
                self.assertIn(_SUBMIT_SECRET, "\n".join(logs.output))

    async def test_an_sdk_exception_from_inside_the_submit_stays_out_of_the_body(
        self,
    ):
        from databricks.sdk import errors

        def bad_request():
            raise errors.BadRequest(_SUBMIT_SECRET)

        posts: list[str] = []
        for path, (_, (status, detail)) in self.ROUTES.items():
            with self.subTest(path=path):
                ws = FakeWorkspace()
                ws.config = SimpleNamespace(host=HOST, _header_factory=bad_request)
                self.use(ws)
                analytics._reviewers_cache["ts"] = 0.0
                with mock.patch.object(
                    warehouse_svc.requests,
                    "post",
                    lambda url, **_kw: posts.append(url),
                ):
                    response = await self.get(path)
                self.assert_nothing_leaks(path, response, status, detail)
        self.assertEqual(posts, [], "the header read failed before any POST")


if __name__ == "__main__":
    unittest.main()
