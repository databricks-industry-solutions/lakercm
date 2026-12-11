"""The upload routes' two security headers, on the real app over HTTP.

* A foreign Origin gets no Access-Control-Allow-Origin, on a preflight or on a
  plain GET, with the settings a deploy runs (no CORS_ORIGINS), and the CORS
  middleware never pairs credentials with a wildcard origin.
* The document image is served with X-Content-Type-Options: nosniff, so a
  browser uses the declared type and never sniffs an upload into something it
  would run.

Run from the repo root:
    python3 -m pytest reviewer_app/tests/test_security_headers.py
"""

from __future__ import annotations

import importlib
import importlib.util
import os
import sys
import unittest
from pathlib import Path
from unittest import mock

_REVIEWER_DIR = Path(__file__).resolve().parents[1]
if str(_REVIEWER_DIR) not in sys.path:
    sys.path.insert(0, str(_REVIEWER_DIR))

from tests._isolation import IsolatedModules  # noqa: E402

_HAVE_DEPS = all(
    importlib.util.find_spec(m) is not None
    for m in ("pydantic_settings", "fastapi", "httpx", "databricks.sdk", "psycopg")
)
_ISOLATION = IsolatedModules()
main = dependencies = httpx = None

FOREIGN = "https://qa-probe.example.invalid"


def setUpModule():
    global main, dependencies, httpx
    if not _HAVE_DEPS:
        return
    _ISOLATION.start(purge_first_party=True)
    httpx = importlib.import_module("httpx")
    # main.py builds its CORSMiddleware from config.settings at import: import
    # both with no CORS_ORIGINS, as a deploy runs them.
    with mock.patch.dict(os.environ):
        os.environ.pop("CORS_ORIGINS", None)
        dependencies = importlib.import_module("dependencies")
        main = importlib.import_module("main")


def tearDownModule():
    _ISOLATION.stop()


async def _send(method, path, headers=None):
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=main.app), base_url="http://reviewer"
    ) as client:
        return await client.request(method, path, headers=headers or {})


@unittest.skipUnless(_HAVE_DEPS, "reviewer app dependencies not installed")
class ForeignOriginTest(unittest.IsolatedAsyncioTestCase):
    def test_credentials_never_pair_with_a_wildcard_origin(self):
        cors = [
            m for m in main.app.user_middleware if m.cls.__name__ == "CORSMiddleware"
        ]
        self.assertEqual(len(cors), 1)
        options = cors[0].kwargs
        if options.get("allow_credentials"):
            self.assertNotIn("*", options.get("allow_origins", ()))
            self.assertIsNone(options.get("allow_origin_regex"))

    async def test_a_foreign_preflight_gets_no_allow_origin(self):
        for path in ("/api/me", "/api/documents/status-counts"):
            with self.subTest(path=path):
                resp = await _send(
                    "OPTIONS",
                    path,
                    {
                        "Origin": FOREIGN,
                        "Access-Control-Request-Method": "GET",
                        "Access-Control-Request-Headers": "content-type",
                    },
                )
                self.assertNotIn("access-control-allow-origin", resp.headers)
                self.assertNotEqual(resp.status_code, 200)

    async def test_a_foreign_get_gets_no_allow_origin(self):
        # The middleware sets the same headers on every response, so a path no
        # route serves shows them without faking a route's dependencies.
        for extra in ({}, {"Cookie": "session=synthetic"}):
            with self.subTest(cookie=bool(extra)):
                resp = await _send(
                    "GET", "/api/no-such-route", {"Origin": FOREIGN, **extra}
                )
                self.assertNotIn("access-control-allow-origin", resp.headers)


@unittest.skipUnless(_HAVE_DEPS, "reviewer app dependencies not installed")
class DocumentImageHeadersTest(unittest.IsolatedAsyncioTestCase):
    def _serve(self, document_name):
        db = mock.MagicMock()
        db.get_document_by_id.return_value = {
            "file_path": f"/Volumes/c/s/documents_input/{document_name}",
            "document_name": document_name,
        }
        db.get_document_page_images.return_value = []
        ws = mock.MagicMock()
        ws.files.download.return_value.contents.read.return_value = b"synthetic bytes"
        overrides = main.app.dependency_overrides
        overrides[dependencies.get_workspace_client] = lambda: ws
        overrides[dependencies.get_lakercm_db] = lambda: db
        self.addCleanup(overrides.clear)
        return _send("GET", "/api/documents/doc-1/image")

    async def test_the_image_is_served_with_nosniff(self):
        for name, content_type in (
            ("scan.png", "image/png"),
            ("scan.pdf", "application/pdf"),
            ("page.html", "application/octet-stream"),
        ):
            with self.subTest(name=name):
                resp = await self._serve(name)
                self.assertEqual(resp.status_code, 200, resp.text)
                self.assertEqual(resp.headers["content-type"], content_type)
                self.assertEqual(resp.headers.get("x-content-type-options"), "nosniff")


if __name__ == "__main__":
    unittest.main()
