"""Run scripts/staging_branch_inventory.py as its CLI, against fakes.

test_deploy_lib.py's TestTheInventoryRunsUnderCDsEnvironment starts this as a
real subprocess, with the exact argv and environment the deploy's Runner hands
the inventory. Only the network is faked: the Databricks client and psycopg's
connection. Everything else is real, add_lakebase_roles.py's import-time checks
included. Those checks matter: CD exports BUNDLE_VAR_* names only, and that
import wants REVIEWER_SP_CLIENT_ID / AGENT_SP_CLIENT_ID.

The fake branch is a fresh copy of production: the reviewer's tables at the
chain's head owned by production's reviewer, LangGraph's by production's group,
and the role ids still bound to production's SPs.

    python scripts/tests/_inventory_cli_boot.py <inventory args>
"""

from __future__ import annotations

import runpy
import sys
from pathlib import Path
from types import SimpleNamespace

SCRIPTS = Path(__file__).resolve().parent.parent
# As `python scripts/staging_branch_inventory.py` would have it.
sys.path.insert(0, str(SCRIPTS))

PROD_REVIEWER = "af4628b0-077c-4814-8310-8eb43e296720"
PROD_AGENT = "0d1e2f3a-4b5c-4d6e-8f70-8192a3b4c5d6"
PROD_GROUP = "lakercm-checkpoint-runtime"
BOUND = {"lakercm-reviewer-sp": PROD_REVIEWER, "lakercm-agent-sp": PROD_AGENT}


def _fresh_child() -> tuple[list[tuple], str]:
    import staging_branch_inventory as inv

    parents = {p for ps, _, _ in inv.REVISIONS.values() for p in ps}
    (head,) = set(inv.REVISIONS) - parents
    reviewer = sorted(inv.tables_at(head) | {"alembic_version"})
    rows = [(n, "r", PROD_REVIEWER, None) for n in reviewer]
    rows += [(n, "r", PROD_GROUP, None) for n in inv.LANGGRAPH_TABLES]
    return rows, head


class _Cursor:
    def __init__(self, conn):
        self.conn = conn
        self.rows = []

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def execute(self, sql, params=None):
        flat = " ".join(sql.split())
        self.conn.executed.append(flat)
        if "FROM pg_class" in flat:
            self.rows = self.conn.relations
            print("[boot] read the relations")
        elif "FROM pg_roles" in flat:
            self.rows = []
        elif "FROM public.alembic_version" in flat:
            self.rows = [(self.conn.head,)]
        else:
            self.rows = []

    def fetchall(self):
        return list(self.rows)


class _Conn:
    def __init__(self):
        self.relations, self.head = _fresh_child()
        self.executed = []

    def cursor(self):
        return _Cursor(self)

    def rollback(self):
        pass

    def commit(self):
        raise AssertionError("the inventory never commits")

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def _get_role(name):
    from databricks.sdk.errors import NotFound

    role_id = name.rsplit("/", 1)[-1]
    if role_id not in BOUND:
        raise NotFound(name)
    return SimpleNamespace(status=SimpleNamespace(postgres_role=BOUND[role_id]))


class _Workspace:
    def __init__(self, *args, **kwargs):
        self.current_user = SimpleNamespace(
            me=lambda: SimpleNamespace(user_name="deployer@example.com")
        )
        self.postgres = SimpleNamespace(
            generate_database_credential=lambda endpoint: SimpleNamespace(
                token="fake-token"
            ),
            get_role=_get_role,
        )


def main() -> None:
    import databricks.sdk
    import psycopg

    databricks.sdk.WorkspaceClient = _Workspace
    psycopg.connect = lambda *args, **kwargs: _Conn()
    sys.argv = [str(SCRIPTS / "staging_branch_inventory.py"), *sys.argv[1:]]
    runpy.run_path(sys.argv[0], run_name="__main__")


if __name__ == "__main__":
    main()
