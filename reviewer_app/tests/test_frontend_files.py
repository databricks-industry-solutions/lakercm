"""The reviewer app's catch-all frontend route never reads outside dist/.

CodeQL py/path-injection flagged main.py's serve_frontend: it resolved the
requested path and checked the file before checking the root, and its prefix
check (`str(requested).startswith(str(root))`) let a sibling folder such as
`dist-old/` through. The route now calls services/frontend_files.py.

What these tests pin, on a temporary dist/ with marker files outside it:
- a file under dist/ is served, and any other path inside it gets index.html
  (client-side routes keep working on reload);
- `..` (plain or percent-encoded), an absolute path, a NUL byte, a sibling
  folder whose name starts with the root's, and a symlink out of the root all
  get a 404, and the outside file's content is never in the body.

Run from the repo root:
  pytest reviewer_app/tests/test_frontend_files.py
"""

from __future__ import annotations

import importlib
import importlib.util
import os
import sys
import tempfile
import unittest
from pathlib import Path

_APP_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _APP_DIR not in sys.path:
    sys.path.insert(0, _APP_DIR)

from tests._isolation import IsolatedModules  # noqa: E402

_HAVE_DEPS = all(importlib.util.find_spec(m) is not None for m in ("fastapi", "httpx"))

_ISOLATION = IsolatedModules()
ff = None

INDEX = "<!doctype html><title>LakeRCM index</title>"
APP_JS = "console.log('lakercm app');"
# Marker text for the files outside the root. Not "secret": CodeQL's
# sensitive-name heuristic reads that name as a secret written in clear text.
OUTSIDE_MARKER = "OUTSIDE-THE-ROOT-MARKER"
SIBLING_MARKER = "SIBLING-FOLDER-MARKER"


def setUpModule():
    global ff
    _ISOLATION.start(purge_first_party=True)
    ff = importlib.import_module("services.frontend_files")


def tearDownModule():
    _ISOLATION.stop()


class _Tree:
    """tmp/dist (the root), tmp/dist-old (a sibling), tmp/outside."""

    def __init__(self):
        self._tmp = tempfile.TemporaryDirectory()
        base = Path(self._tmp.name)
        self.root = base / "dist"
        (self.root / "assets").mkdir(parents=True)
        (self.root / "index.html").write_text(INDEX)
        (self.root / "assets" / "app.js").write_text(APP_JS)
        (base / "dist-old").mkdir()
        (base / "dist-old" / "private.txt").write_text(SIBLING_MARKER)
        (base / "outside").mkdir()
        self.outside = base / "outside" / "private.txt"
        self.outside.write_text(OUTSIDE_MARKER)
        (self.root / "escape.txt").symlink_to(self.outside)
        (self.root / "escape-dir").symlink_to(
            base / "outside", target_is_directory=True
        )

    def close(self):
        self._tmp.cleanup()


class TestResolve(unittest.TestCase):
    def setUp(self):
        self.tree = _Tree()
        self.addCleanup(self.tree.close)
        self.root = str(self.tree.root)

    def resolve(self, path):
        return ff.resolve_frontend_file(self.root, path)

    def test_a_file_under_the_root_resolves_to_itself(self):
        got = self.resolve("assets/app.js")
        self.assertEqual(got, os.path.realpath(self.tree.root / "assets" / "app.js"))

    def test_a_client_route_folder_or_the_root_resolves_to_none(self):
        for path in ("", "documents/123", "assets", "assets/", "missing.js"):
            with self.subTest(path=path):
                self.assertIsNone(self.resolve(path))

    def test_paths_that_leave_the_root_are_refused(self):
        refused = [
            "../outside/private.txt",
            "../../etc/passwd",
            "assets/../../outside/private.txt",
            "assets/../index.html",  # any `..` segment, even one that stays inside
            "..\\outside\\private.txt",
            "../dist-old/private.txt",  # a sibling whose name starts with "dist"
            str(self.tree.outside),  # absolute
            "/etc/passwd",
            "index.html\x00.js",
            "escape.txt",  # a symlink to a file outside
            "escape-dir/private.txt",  # a symlinked folder outside
        ]
        for path in refused:
            with self.subTest(path=path):
                with self.assertRaises(ff.OutsideFrontendRoot):
                    self.resolve(path)

    def test_a_name_with_two_dots_inside_it_is_not_a_dot_dot_segment(self):
        (self.tree.root / "app..min.js").write_text(APP_JS)
        self.assertIsNotNone(self.resolve("app..min.js"))


@unittest.skipUnless(_HAVE_DEPS, "fastapi/httpx not installed")
class TestTheRoute(unittest.IsolatedAsyncioTestCase):
    """The same handler main.py registers, on a test app over a temporary dist/."""

    def setUp(self):
        self.tree = _Tree()
        self.addCleanup(self.tree.close)

    async def _get(self, raw_path: str):
        import httpx
        from fastapi import FastAPI

        app = FastAPI()
        root = self.tree.root

        @app.get("/{full_path:path}")
        async def serve_frontend(full_path: str):
            return ff.frontend_response(root, full_path)

        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://reviewer"
        ) as client:
            return await client.get(raw_path)

    async def test_a_file_and_a_client_route_are_served(self):
        resp = await self._get("/assets/app.js")
        self.assertEqual((resp.status_code, resp.text), (200, APP_JS))
        for path in ("/", "/documents/123", "/chat"):
            with self.subTest(path=path):
                resp = await self._get(path)
                self.assertEqual((resp.status_code, resp.text), (200, INDEX))

    async def test_escapes_are_404_and_serve_nothing_from_outside(self):
        absolute = str(self.tree.outside).replace("/", "%2F")
        for path in (
            "/..%2Foutside%2Fprivate.txt",
            "/%2e%2e/outside/private.txt",
            "/assets/%2e%2e/%2e%2e/outside/private.txt",
            "/..%2Fdist-old%2Fprivate.txt",
            "/" + absolute,
            "/%2Fetc%2Fpasswd",
            "/index.html%00.js",
            "/escape.txt",
            "/escape-dir/private.txt",
        ):
            with self.subTest(path=path):
                resp = await self._get(path)
                self.assertEqual(resp.status_code, 404, resp.text[:200])
                self.assertNotIn(OUTSIDE_MARKER, resp.text)
                self.assertNotIn(SIBLING_MARKER, resp.text)
                self.assertNotIn("root:", resp.text)


class TestMainUsesTheHelper(unittest.TestCase):
    def test_the_catch_all_route_delegates_to_frontend_response(self):
        source = (Path(_APP_DIR) / "main.py").read_text()
        self.assertIn("return frontend_response(frontend_dist, full_path)", source)
        self.assertNotIn("(frontend_dist / full_path)", source)


if __name__ == "__main__":
    unittest.main()
