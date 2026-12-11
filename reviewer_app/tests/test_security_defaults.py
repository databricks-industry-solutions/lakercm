"""Security defaults of the reviewer app that a deploy doesn't override.

* No cross-origin access by default. The app serves its own frontend and the
  Vite dev server proxies /api, so nothing legitimate is cross-origin. With
  credentials allowed, a "*" default would let any website call the API as
  the signed-in reviewer. A "*" set in CORS_ORIGINS, alone or with real
  origins, stops the app from starting.
* A SCIM filter escapes backslashes before quotes, so an identity can't end
  the filter's string early.

Run from the repo root:
    python3 -m pytest reviewer_app/tests/test_security_defaults.py
"""

from __future__ import annotations

import importlib
import importlib.util
import os
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

_REVIEWER_DIR = Path(__file__).resolve().parents[1]
if str(_REVIEWER_DIR) not in sys.path:
    sys.path.insert(0, str(_REVIEWER_DIR))

from tests._isolation import IsolatedModules  # noqa: E402

_HAVE_DEPS = all(
    importlib.util.find_spec(m) is not None
    for m in ("pydantic_settings", "fastapi", "databricks.sdk", "psycopg")
)
_ISOLATION = IsolatedModules()
config = dependencies = None


def setUpModule():
    global config, dependencies
    if not _HAVE_DEPS:
        return
    _ISOLATION.start(purge_first_party=True)
    config = importlib.import_module("config")
    dependencies = importlib.import_module("dependencies")


def tearDownModule():
    _ISOLATION.stop()


@unittest.skipUnless(_HAVE_DEPS, "reviewer app dependencies not installed")
class CorsDefaultTest(unittest.TestCase):
    def test_no_origin_is_allowed_by_default(self):
        with mock.patch.dict(os.environ):
            os.environ.pop("CORS_ORIGINS", None)
            self.assertEqual(config.Settings().cors_origins, [])

    def test_an_origin_can_still_be_configured(self):
        with mock.patch.dict(
            os.environ, {"CORS_ORIGINS": '["https://ui.example.com"]'}
        ):
            self.assertEqual(config.Settings().cors_origins, ["https://ui.example.com"])

    def test_a_wildcard_is_refused_alone_or_mixed_with_a_real_origin(self):
        # Credentials are allowed, and Starlette answers a "*" entry by echoing
        # any Origin, so "*" is refused wherever it sits in the list.
        for value in (
            '["*"]',
            '["https://ui.example.com", "*"]',
            '["*", "https://ui.example.com"]',
            '[" * "]',
        ):
            with self.subTest(CORS_ORIGINS=value):
                with mock.patch.dict(os.environ, {"CORS_ORIGINS": value}):
                    with self.assertRaises(ValueError) as caught:
                        config.Settings()
                self.assertIn(
                    'CORS_ORIGINS must not contain "*"', str(caught.exception)
                )

    def test_the_app_fails_to_start_with_a_wildcard(self):
        # config.py loads settings at import, and main.py imports config before
        # it builds the CORSMiddleware: the app never starts with "*".
        isolation = IsolatedModules()
        with mock.patch.dict(
            os.environ, {"CORS_ORIGINS": '["https://ui.example.com", "*"]'}
        ):
            isolation.start(fresh=("config", "main"))
            try:
                with self.assertRaises(ValueError) as caught:
                    importlib.import_module("main")
            finally:
                isolation.stop()
        self.assertIn('CORS_ORIGINS must not contain "*"', str(caught.exception))


@unittest.skipUnless(_HAVE_DEPS, "reviewer app dependencies not installed")
class ScimFilterEscapingTest(unittest.TestCase):
    def setUp(self):
        self.filters = []
        test = self

        class Users:
            def list(self, filter, count):  # noqa: A002 (the SDK's name)
                test.filters.append(filter)
                return [SimpleNamespace(user_name="x@example.com", display_name="X")]

        self._orig = dependencies.workspace_client
        dependencies.workspace_client = SimpleNamespace(users=Users())
        dependencies._user_identity_cache.clear()

    def tearDown(self):
        dependencies.workspace_client = self._orig
        dependencies._user_identity_cache.clear()

    def test_a_backslash_cannot_end_the_filter_string(self):
        dependencies.resolve_user_identity('a\\" or userName pr or "b')
        self.assertEqual(
            self.filters, ['userName eq "a\\\\\\" or userName pr or \\"b"']
        )
