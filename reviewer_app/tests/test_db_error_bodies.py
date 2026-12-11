"""A failed documents or proposals route never sends exception text.

Every 500 in routes/documents.py and the three Lakebase-only 500s in
routes/proposals.py. Each test makes a Lakebase call
(or, where the route makes one, a Files SDK call) raise an exception carrying a
planted marker, calls the route over HTTP, and asserts that:
  - the status is the route's 500, as before;
  - the body is exactly {"detail": "<the route's fixed text>"};
  - neither the marker, the exception type nor a traceback is in the body;
  - the marker, the route and the traceback are in the server log instead.
A source guard then covers every module in routes/: inside an except block the
bound exception may be logged, but never put into a response.

Run from reviewer_app/:  python3 -m pytest tests/test_db_error_bodies.py
"""

from __future__ import annotations

import ast
import logging
import os
import sys
import types
import unittest
from types import SimpleNamespace
from unittest import mock

_REVIEWER_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REVIEWER_DIR not in sys.path:
    sys.path.insert(0, _REVIEWER_DIR)

from fastapi import FastAPI  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from tests._isolation import IsolatedModules  # noqa: E402

# What a real psycopg or SDK failure's message can carry: a role, a host, a
# table. The prefix makes a leak easy to spot in a failure message.
_MARKER = (
    "N27-PLANTED password authentication failed for user lakercm-sp "
    "host=pg.internal relation lakercm.document_extraction_reviews"
)

_DOC_ID = "11111111-2222-3333-4444-555555555555"
_PROPOSAL_ID = "66666666-7777-8888-9999-000000000000"
_DOC = {
    "id": _DOC_ID,
    "file_path": "dbfs:/Volumes/c/s/documents_input/tester_20261209_a.png",
    "document_name": "a.png",
    "processing_status": "pending",
}


class _Settings:
    catalog = "test_catalog"
    lakercm_schema = "test_schema"
    documents_refresh_job_id = "4242"
    pipeline_id = "pipeline-must-not-be-started"
    # Read by services.lakehouse_db at import time (routes -> dependencies).
    auto_verdict_threshold = 0.85
    automated_reviewer_email = "<automated>"

    def get_warehouse_id(self):
        return "wh-test"


def _install_config_stub() -> None:
    cfg = types.ModuleType("config")
    cfg.settings = _Settings()  # type: ignore[attr-defined]
    sys.modules["config"] = cfg


_ISOLATION = IsolatedModules()
documents = None
proposals = None
dependencies = None


def setUpModule():
    global documents, proposals, dependencies
    _ISOLATION.start(purge_first_party=True)
    _install_config_stub()
    import dependencies as stubbed_dependencies
    import routes.documents as stubbed_documents
    import routes.proposals as stubbed_proposals

    documents = stubbed_documents
    proposals = stubbed_proposals
    dependencies = stubbed_dependencies


def tearDownModule():
    _ISOLATION.stop()


class _FailingDB:
    """Every Lakebase call raises the marker, except those given an answer."""

    def __init__(self, **answers):
        self._answers = answers
        self.calls: list[str] = []

    def __getattr__(self, name):
        if name.startswith("_"):
            raise AttributeError(name)

        def call(*_args, **_kwargs):
            self.calls.append(name)
            if name in self._answers:
                return self._answers[name]
            raise RuntimeError(_MARKER)

        return call


def _raise_marker(*_args, **_kwargs):
    raise RuntimeError(_MARKER)


class _Workspace:
    """The Files SDK the upload and image routes call."""

    def __init__(self, fail_files=False):
        self.files = SimpleNamespace(
            upload=_raise_marker if fail_files else (lambda **_kw: None),
            download=(
                _raise_marker
                if fail_files
                else (lambda _p: SimpleNamespace(contents=None))
            ),
        )


_UPLOAD = {"files": {"file": ("a.png", b"\x89PNG fake bytes", "image/png")}}


def _route(method, path, what, logged, variants, **request):
    return SimpleNamespace(
        method=method,
        path=path,
        what=what,
        logged=logged,
        variants=variants,
        request=request,
    )


# (fake DB answers, whether the Files SDK fails): each variant makes a
# different call fail, so every call the route makes before its answer is
# covered at least once.
_FIRST_CALL = ({}, False)
_AFTER_THE_DOCUMENT = ({"get_document_by_id": _DOC}, False)

_DOC_PATH = f"/api/documents/{_DOC_ID}"

_DOCUMENT_ROUTES = [
    _route(
        "POST",
        "/api/documents/upload",
        "upload document",
        "POST /api/documents/upload failed",
        {
            "the duplicate check": _FIRST_CALL,
            "the Files upload": ({"find_document_by_content_hash": None}, True),
            "the row": ({"find_document_by_content_hash": None}, False),
        },
        **_UPLOAD,
    ),
    _route(
        "GET",
        "/api/documents/",
        "list documents",
        "GET /api/documents/ failed",
        {"the list read": _FIRST_CALL},
    ),
    _route(
        "GET",
        "/api/documents/status-counts",
        "get status counts",
        "GET /api/documents/status-counts failed",
        {"the counts read": _FIRST_CALL},
    ),
    _route(
        "GET",
        _DOC_PATH,
        "get document",
        f"GET /api/documents/{_DOC_ID} failed",
        {"the document read": _FIRST_CALL, "the elements read": _AFTER_THE_DOCUMENT},
    ),
    _route(
        "GET",
        f"{_DOC_PATH}/image",
        "load document image",
        f"GET /api/documents/{_DOC_ID}/image failed",
        {
            "the document read": _FIRST_CALL,
            "the page images read": _AFTER_THE_DOCUMENT,
            "the Files download": (
                {"get_document_by_id": _DOC, "get_document_page_images": []},
                True,
            ),
        },
    ),
    _route(
        "GET",
        f"{_DOC_PATH}/comparisons",
        "get extraction comparisons",
        f"GET /api/documents/{_DOC_ID}/comparisons failed",
        {"the document read": _FIRST_CALL, "the comparisons read": _AFTER_THE_DOCUMENT},
    ),
    _route(
        "POST",
        f"{_DOC_PATH}/review",
        "submit extraction review",
        f"POST /api/documents/{_DOC_ID}/review failed",
        {"the document read": _FIRST_CALL, "the review upsert": _AFTER_THE_DOCUMENT},
        json={"verdict": "correct"},
    ),
    _route(
        "GET",
        f"{_DOC_PATH}/review",
        "get extraction review",
        f"GET /api/documents/{_DOC_ID}/review failed",
        {"the document read": _FIRST_CALL, "the review read": _AFTER_THE_DOCUMENT},
    ),
    _route(
        "GET",
        f"{_DOC_PATH}/notes",
        "get document notes",
        f"GET /api/documents/{_DOC_ID}/notes failed",
        {"the document read": _FIRST_CALL, "the notes read": _AFTER_THE_DOCUMENT},
    ),
    _route(
        "POST",
        f"{_DOC_PATH}/notes",
        "save document notes",
        f"POST /api/documents/{_DOC_ID}/notes failed",
        {"the document read": _FIRST_CALL, "the notes upsert": _AFTER_THE_DOCUMENT},
        json={"note_text": "a note"},
    ),
    _route(
        "GET",
        f"{_DOC_PATH}/draft",
        "get review draft",
        f"GET /api/documents/{_DOC_ID}/draft failed",
        {"the document read": _FIRST_CALL, "the draft read": _AFTER_THE_DOCUMENT},
    ),
    _route(
        "POST",
        f"{_DOC_PATH}/draft",
        "save review draft",
        f"POST /api/documents/{_DOC_ID}/draft failed",
        {"the document read": _FIRST_CALL, "the draft upsert": _AFTER_THE_DOCUMENT},
        json={"reasoning": "half a thought"},
    ),
    _route(
        "DELETE",
        f"{_DOC_PATH}/draft",
        "discard review draft",
        f"DELETE /api/documents/{_DOC_ID}/draft failed",
        {"the draft delete": _FIRST_CALL},
    ),
    _route(
        "DELETE",
        _DOC_PATH,
        "delete document",
        f"DELETE /api/documents/{_DOC_ID} failed",
        {"the document read": _FIRST_CALL, "the soft delete": _AFTER_THE_DOCUMENT},
    ),
    _route(
        "POST",
        "/api/documents/sync-status",
        "sync document status",
        "POST /api/documents/sync-status failed",
        {"the pending read": _FIRST_CALL},
    ),
]

# The proposal routes read the document (_document_or_404) BEFORE their try,
# so the failing call here is always the one after it.
_PROPOSAL_ROUTES = [
    _route(
        "GET",
        f"{_DOC_PATH}/proposals",
        "list proposals",
        f"GET /api/documents/{_DOC_ID}/proposals failed",
        {"the proposals read": _AFTER_THE_DOCUMENT},
    ),
    _route(
        "POST",
        f"{_DOC_PATH}/proposals",
        "record proposal",
        f"POST /api/documents/{_DOC_ID}/proposals failed",
        {"the proposal insert": _AFTER_THE_DOCUMENT},
        json={
            "review_reason": "invalid_code",
            "resolution": "deterministic",
            "proposed_value": "M17.11",
        },
    ),
    _route(
        "PATCH",
        f"/api/proposals/{_PROPOSAL_ID}",
        "set disposition",
        f"PATCH /api/proposals/{_PROPOSAL_ID} failed",
        {"the disposition update": _FIRST_CALL},
        json={"disposition": "accepted"},
    ),
]


class _RouteCase(unittest.TestCase):
    def setUp(self):
        # Uploads are refused on a preview slot (403) before any DB call.
        env = mock.patch.dict(os.environ, {"DATABRICKS_APP_NAME": "lakercm-dev"})
        env.start()
        self.addCleanup(env.stop)

    def _client(self, db, workspace, *, raise_server_exceptions=True):
        app = FastAPI()
        app.include_router(documents.router)
        app.include_router(proposals.router)
        app.dependency_overrides[dependencies.get_lakercm_db] = lambda: db
        app.dependency_overrides[dependencies.get_workspace_client] = lambda: workspace
        return TestClient(app, raise_server_exceptions=raise_server_exceptions)

    def _call(self, route, answers, fail_files, logger_name):
        db = _FailingDB(**answers)
        client = self._client(db, _Workspace(fail_files=fail_files))
        with self.assertLogs(logger_name, level="ERROR") as logs:
            response = client.request(
                route.method,
                route.path,
                headers={"x-forwarded-email": "reviewer@example.com"},
                **route.request,
            )
        return response, "\n".join(logs.output)

    def assert_fixed_500(self, route, detail, logger_name):
        for variant, (answers, fail_files) in route.variants.items():
            with self.subTest(route=f"{route.method} {route.path}", fails=variant):
                response, log = self._call(route, answers, fail_files, logger_name)
                # The status the route always returned.
                self.assertEqual(response.status_code, 500, response.text)
                # The route's own wording, nothing else.
                self.assertEqual(response.json(), {"detail": detail})
                for text in (_MARKER, "N27-PLANTED", "pg.internal", "RuntimeError"):
                    self.assertNotIn(text, response.text)
                self.assertNotIn("Traceback", response.text)
                # The exception, its traceback and the route stay on the server.
                self.assertIn(_MARKER, log)
                self.assertIn("Traceback", log)
                self.assertIn(route.logged, log)


class TestTheDocumentRoutes(_RouteCase):
    def test_every_500_has_fixed_text_and_logs_the_exception(self):
        for route in _DOCUMENT_ROUTES:
            self.assert_fixed_500(
                route,
                f"Failed to {route.what}; see the app logs",
                documents.logger.name,
            )

    def test_every_500_site_in_the_module_is_called_here(self):
        """One route per `status_code=500` in routes/documents.py: a new 500
        has to come with its own row in _DOCUMENT_ROUTES."""
        source = open(documents.__file__, encoding="utf-8").read()
        self.assertEqual(source.count("status_code=500"), len(_DOCUMENT_ROUTES))


class TestTheProposalRoutes(_RouteCase):
    def test_every_lakebase_500_has_fixed_text_and_logs_the_exception(self):
        for route in _PROPOSAL_ROUTES:
            self.assert_fixed_500(
                route,
                f"Failed to {route.what}; see the app logs",
                proposals.logger.name,
            )

    def test_the_fixed_texts_are_the_modules_constants(self):
        self.assertEqual(
            [
                proposals.LIST_PROPOSALS_FAILED_DETAIL,
                proposals.RECORD_PROPOSAL_FAILED_DETAIL,
                proposals.SET_DISPOSITION_FAILED_DETAIL,
            ],
            [f"Failed to {route.what}; see the app logs" for route in _PROPOSAL_ROUTES],
        )

    def test_a_failed_document_read_before_the_try_is_starlettes_plain_500(self):
        """_document_or_404 runs before the routes' try: its exception isn't
        caught there, so Starlette answers its own plain 500, which carries no
        exception text either."""
        for route in _PROPOSAL_ROUTES[:2]:
            with self.subTest(route=f"{route.method} {route.path}"):
                client = self._client(
                    _FailingDB(), _Workspace(), raise_server_exceptions=False
                )
                response = client.request(route.method, route.path, **route.request)
                self.assertEqual(response.status_code, 500)
                self.assertEqual(response.text, "Internal Server Error")
                self.assertNotIn("N27-PLANTED", response.text)


_RESPONSE_CALLS = frozenset(
    {
        "HTTPException",
        "JSONResponse",
        "Response",
        "HTMLResponse",
        "PlainTextResponse",
        "StreamingResponse",
    }
)


def _sends(node) -> bool:
    if isinstance(node, (ast.Return, ast.Yield, ast.YieldFrom)):
        return True
    if not isinstance(node, ast.Call):
        return False
    func = node.func
    name = func.id if isinstance(func, ast.Name) else getattr(func, "attr", None)
    return name in _RESPONSE_CALLS


def _exception_sent(tree) -> list[str]:
    """Each place an except block's bound exception reaches a response."""
    found = set()
    for handler in ast.walk(tree):
        if not isinstance(handler, ast.ExceptHandler) or not handler.name:
            continue
        for node in ast.walk(handler):
            if not _sends(node):
                continue
            for sub in ast.walk(node):
                if isinstance(sub, ast.Name) and sub.id == handler.name:
                    found.add((sub.lineno, sub.col_offset, handler.name))
    return [f"line {line}: {name!r}" for line, _col, name in sorted(found)]


class TestNoRouteSendsItsException(unittest.TestCase):
    """str(e), repr(e), f"{e}", e.args and type(e).__name__ all reference the
    bound name, so none of them can reach an HTTPException, a response, a
    return or a yield inside an except block of any routes/ module."""

    def test_no_module_in_routes_sends_a_bound_exception(self):
        routes_dir = os.path.join(_REVIEWER_DIR, "routes")
        modules = sorted(
            name
            for name in os.listdir(routes_dir)
            if name.endswith(".py") and name != "__init__.py"
        )
        self.assertIn("documents.py", modules)
        self.assertIn("proposals.py", modules)
        for name in modules:
            with self.subTest(module=name):
                path = os.path.join(routes_dir, name)
                tree = ast.parse(open(path, encoding="utf-8").read())
                self.assertEqual(_exception_sent(tree), [])

    def test_the_guard_sees_the_shapes_it_is_for(self):
        """The guard isn't vacuous: each leak shape it exists for is found."""
        shapes = [
            'raise HTTPException(status_code=500, detail=f"x: {str(e)}")',
            'raise HTTPException(status_code=500, detail=f"x: {e}")',
            "raise HTTPException(status_code=500, detail=e.args[0])",
            'return JSONResponse(status_code=500, content={"error": repr(e)})',
            'return {"error": type(e).__name__}',
        ]
        for shape in shapes:
            with self.subTest(shape=shape):
                tree = ast.parse(
                    "def f():\n    try:\n        pass\n"
                    f"    except Exception as e:\n        {shape}\n"
                )
                self.assertEqual(len(_exception_sent(tree)), 1)
        logged = ast.parse(
            "def f():\n    try:\n        pass\n    except Exception as e:\n"
            "        logger.error('x: %s', e)\n"
            "        raise HTTPException(status_code=500, detail='fixed')\n"
        )
        self.assertEqual(_exception_sent(logged), [])


if __name__ == "__main__":
    logging.basicConfig(level=logging.CRITICAL)
    unittest.main()
