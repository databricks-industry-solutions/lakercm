"""A job task cannot log in to Lakebase as a role it is not.

`generate_database_credential()` mints a token for the identity the task RUNS AS.
Postgres then requires the login role to be that identity, or a role it is a
member of. Naming any other role does not drop privilege — it fails the
connection outright, and for a task with retries that means failing forever.

That is what happened to `load_chunks`: the jobs bundle pinned
`pg_user: ${var.reviewer_sp_client_id}` because migration 000034 grants the
reviewer SP the INSERT/UPDATE/DELETE the per-document replace needs, but the job
runs as the DEPLOYER SP, which is not a member of that role. Every attempt died
on `OAuth: User is not authorized`, so `public.document_chunks` stayed empty
while `silver_doc_chunks` filled normally — a silent hole in document search,
visible only in the job's run history.

Run from the repo root:
    python3 -m unittest scripts.tests.test_lakebase_job_identity
"""

from __future__ import annotations

import ast
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
JOBS_RESOURCES = REPO / "bundles" / "jobs" / "resources"
LOADER = REPO / "jobs" / "load_document_chunks.py"

# The SP variables. Either names a principal the deploy does not run as, so
# neither can be a Lakebase login role for a job task.
SP_VARS = ("reviewer_sp_client_id", "agent_sp_client_id")


def _is_docstring(node) -> bool:
    return isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant)


def _connect_identity_fn() -> ast.FunctionDef:
    tree = ast.parse(LOADER.read_text())
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == "_connect_identity":
            return node
    raise AssertionError("jobs/load_document_chunks.py has no _connect_identity()")


def _yaml_sources() -> list[tuple[Path, str]]:
    return [(p, p.read_text()) for p in sorted(JOBS_RESOURCES.glob("*.yml"))]


class TestNoTaskLogsInAsAnotherPrincipal(unittest.TestCase):
    def test_no_job_task_pins_pg_user_to_an_sp_variable(self):
        for path, text in _yaml_sources():
            for line in text.splitlines():
                stripped = line.strip()
                if stripped.startswith("#") or "pg_user" not in stripped:
                    continue
                for var in SP_VARS:
                    self.assertNotIn(
                        f"${{var.{var}}}",
                        stripped,
                        f"{path.name} sets pg_user to ${{var.{var}}}. The Lakebase "
                        "credential belongs to the task's run-as principal, which "
                        "is not that SP, so Postgres rejects the login with "
                        "'OAuth: User is not authorized' on every attempt. Leave "
                        "pg_user unset so the task connects as itself.",
                    )

    def test_the_loader_still_accepts_an_explicit_override(self):
        # Removing the default must not remove the capability: a deliberate role
        # the caller IS a member of remains expressible.
        src = LOADER.read_text()
        self.assertIn('dbutils.widgets.text("pg_user"', src)
        self.assertIn("pg_user_override", src)

    def test_the_loader_does_not_default_to_databricks_client_id(self):
        # It looks like the run-as principal and is not: on serverless it resolves
        # to an ephemeral Spark identity with no Postgres role at all, which failed
        # as `password authentication failed for user 'spark-...'`. It may remain
        # as a last resort, but must not be reached before the resolved identity.
        #
        # Compares CODE positions, via ast with the docstring dropped. A first cut
        # of this test compared raw text offsets and failed on the docstring above,
        # which names DATABRICKS_CLIENT_ID while explaining why it is last.
        fn = _connect_identity_fn()
        body = fn.body[1:] if _is_docstring(fn.body[0]) else fn.body
        code = "\n".join(ast.unparse(node) for node in body)
        self.assertIn("current_user.me()", code)
        self.assertIn("DATABRICKS_CLIENT_ID", code)
        self.assertLess(
            code.index("current_user.me()"),
            code.index("DATABRICKS_CLIENT_ID"),
            "DATABRICKS_CLIENT_ID is consulted before the authenticated "
            "identity; on serverless that is an ephemeral Spark principal.",
        )

    def test_the_loader_reports_a_mismatched_override(self):
        # The failure mode was invisible: a connection error deep in a retrying
        # task. An override that cannot work should say so before connecting.
        src = LOADER.read_text()
        block = src[
            src.index("def _connect_identity") : src.index("pg_user = _connect")
        ]
        self.assertRegex(block, r"WARNING.*differs from")


if __name__ == "__main__":
    unittest.main()
