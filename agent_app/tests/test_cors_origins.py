"""The agent app's CORS origins never include a wildcard.

main.py's CORSMiddleware allows credentials. Starlette answers a "*" entry in
allow_origins, alone or next to real origins, by echoing whatever Origin the
caller sends, so a "*" in CORS_ALLOWED_ORIGINS would let any website call the
agent as the signed-in user. main.py refuses it at import, so the app fails to
start. These tests run main.py's own helper, compiled from the file (importing
main.py would build the agent), and check that the middleware gets its result.

Run from the repo root:  python3 -m pytest agent_app/tests/test_cors_origins.py
"""

from __future__ import annotations

import ast
import unittest
from pathlib import Path

_MAIN_PY = Path(__file__).resolve().parents[1] / "main.py"
_TREE = ast.parse(_MAIN_PY.read_text())
_REFUSED = 'CORS_ALLOWED_ORIGINS must not contain "*"'


def _helper():
    nodes = [
        node
        for node in _TREE.body
        if isinstance(node, ast.FunctionDef) and node.name == "_cors_allowed_origins"
    ]
    if len(nodes) != 1:
        raise AssertionError("main.py defines no _cors_allowed_origins")
    namespace: dict = {}
    exec(  # noqa: S102
        compile(ast.Module(body=nodes, type_ignores=[]), str(_MAIN_PY), "exec"),
        namespace,
    )
    return namespace["_cors_allowed_origins"]


class CorsAllowedOriginsTest(unittest.TestCase):
    def test_unset_allows_no_origin(self):
        self.assertEqual(_helper()(""), [])

    def test_origins_are_split_and_trimmed(self):
        self.assertEqual(
            _helper()(" https://ui.example.com , https://b.example.com,"),
            ["https://ui.example.com", "https://b.example.com"],
        )

    def test_a_wildcard_is_refused_alone_or_mixed_with_a_real_origin(self):
        for raw in ("*", " * ", "https://ui.example.com,*", "*,https://ui.example.com"):
            with self.subTest(CORS_ALLOWED_ORIGINS=raw):
                with self.assertRaises(ValueError) as caught:
                    _helper()(raw)
                self.assertIn(_REFUSED, str(caught.exception))


class CorsMiddlewareWiringTest(unittest.TestCase):
    """At module level the middleware's origins come from the helper, only."""

    def _module_calls(self):
        for node in _TREE.body:
            if isinstance(node, ast.Expr) and isinstance(node.value, ast.Call):
                yield node.value

    def test_the_env_value_goes_through_the_helper(self):
        assigns = [
            node
            for node in _TREE.body
            if isinstance(node, ast.Assign)
            and [ast.unparse(t) for t in node.targets] == ["_cors_origins"]
        ]
        self.assertEqual(len(assigns), 1)
        self.assertEqual(
            ast.unparse(assigns[0].value),
            "_cors_allowed_origins(os.getenv('CORS_ALLOWED_ORIGINS', ''))",
        )

    def test_the_one_cors_middleware_gets_the_checked_origins(self):
        cors = [
            call
            for call in self._module_calls()
            if ast.unparse(call.func) == "app.add_middleware"
            and call.args
            and ast.unparse(call.args[0]) == "CORSMiddleware"
        ]
        self.assertEqual(len(cors), 1)
        options = {kw.arg: ast.unparse(kw.value) for kw in cors[0].keywords}
        self.assertEqual(options["allow_origins"], "_cors_origins")
        self.assertNotIn("allow_origin_regex", options)


if __name__ == "__main__":
    unittest.main()
