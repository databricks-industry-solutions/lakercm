"""
Alembic Environment Configuration for LakeRCM Lakebase

Connects to Lakebase Autoscaling using postgres.generate_database_credential().
PG* env vars must be set (from app.yaml or manually for local dev).
"""

import os
import sys
import logging
import traceback
from logging.config import fileConfig

from sqlalchemy import pool, create_engine
from alembic import context


def _boot(msg: str) -> None:
    """Print to stderr with flush — survives process exit better than logger."""
    print(f"[alembic.boot] {msg}", file=sys.stderr, flush=True)


sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from databricks.sdk import WorkspaceClient

config = context.config

# Configure logging from alembic.ini only when Alembic owns the process (the
# `alembic` CLI). The reviewer app runs migrations in-process at boot
# (main._run_alembic_upgrade) and sets configure_logger=False, because
# fileConfig would reset the root logger to WARN and, by default, disable every
# logger that already exists: every app module's. Their warnings then never
# reach the app logs, which is how a failed analytics trigger went unseen.
if config.config_file_name is not None and config.attributes.get(
    "configure_logger", True
):
    fileConfig(config.config_file_name, disable_existing_loggers=False)

logger = logging.getLogger("alembic.env")

target_metadata = None


def get_lakebase_connection_url() -> str:
    """
    Build PostgreSQL connection URL for Lakebase Autoscaling.

    Uses postgres.generate_database_credential() for password.
    PG* env vars must be set (PGHOST, PGUSER, PGDATABASE, PGPORT).
    """
    logger.info("Resolving Lakebase connection for migrations...")

    workspace_client = WorkspaceClient()

    pg_host = os.environ.get("PGHOST", "")
    # PGUSER falls back to DATABRICKS_CLIENT_ID (auto-injected by the Apps
    # runtime) — the running SP's client_id IS the Postgres role name for
    # Lakebase OAuth.
    pg_user = os.environ.get("PGUSER") or os.environ.get("DATABRICKS_CLIENT_ID", "")
    pg_database = os.environ.get("PGDATABASE", "databricks_postgres")
    pg_port = os.environ.get("PGPORT", "5432")
    pg_sslmode = os.environ.get("PGSSLMODE", "require")

    if not pg_user:
        logger.info("PGUSER not set, discovering service principal...")
        me = workspace_client.current_user.me()
        pg_user = getattr(me, "user_name", None) or str(getattr(me, "id", ""))

    if not pg_host:
        raise RuntimeError(
            "PGHOST not set. For Lakebase Autoscaling, set PGHOST to the "
            "endpoint hostname from the Lakebase project."
        )

    _boot(
        f"pg_host={pg_host} pg_user={pg_user} pg_database={pg_database} pg_port={pg_port}"
    )

    # Generate credential via Lakebase Autoscaling API
    endpoint_name = os.environ.get(
        "ENDPOINT_NAME",
        "projects/lakercm/branches/prod/endpoints/primary",
    )
    _boot(f"requesting credential for endpoint={endpoint_name}")
    try:
        credential = workspace_client.postgres.generate_database_credential(
            endpoint=endpoint_name
        )
        pg_password = credential.token
        _boot(f"credential acquired (len={len(pg_password) if pg_password else 0})")
    except Exception as e:
        _boot(f"autoscaling credential failed: {type(e).__name__}: {e}")
        _boot("falling back to workspace OAuth token")
        pg_password = workspace_client.config.oauth_token().access_token
        _boot(f"OAuth token acquired (len={len(pg_password) if pg_password else 0})")

    if not pg_password:
        raise RuntimeError("Failed to get credential for Lakebase")

    connection_url = (
        f"postgresql+psycopg://{pg_user}:{pg_password}"
        f"@{pg_host}:{pg_port}/{pg_database}"
        f"?sslmode={pg_sslmode}"
    )

    _boot("connection URL built")
    return connection_url


def upgraded_to_script_head(revision_argument, script_heads, db_heads) -> bool:
    """Whether this run left the database at the migration scripts' head(s).

    Alembic hands env.py the destination already RESOLVED, never the literal:
    `upgrade head` gives "20260930_000038", `upgrade heads` a tuple of ids,
    `base` None (alembic 1.19.2 runtime/environment.py get_revision_argument ->
    script/base.py as_revision_number). Comparing it with "head" was always
    false, so the reconcile below never ran: a staging boot once left no
    grants, and the agent was denied. So: the destination is exactly the script's
    heads, however it was spelled, and after the migrations the database's
    heads are those too. A downgrade, or an upgrade short of head, has another
    destination and skips.
    """
    if isinstance(revision_argument, (tuple, list)):
        destination = set(revision_argument)
    else:
        destination = {revision_argument} if revision_argument else set()
    heads = set(script_heads)
    return bool(heads) and destination == heads and set(db_heads) == heads


def alembic_command(fn) -> str:
    """The alembic.command function running this env.py, or "" if unreadable.

    Every Alembic command reaches env.py through alembic.command, whichever way
    it starts: the `alembic` CLI, main._run_alembic_upgrade at boot, or
    scripts/run_migrations.py's subprocess. Each one hands EnvironmentContext
    an inner function as `fn`, and MigrationContext keeps it in opts["fn"].
    Its qualified name starts with the command's own (alembic 1.19.2
    command.py: upgrade.<locals>.upgrade, downgrade.<locals>.downgrade,
    stamp.<locals>.do_stamp, current.<locals>.display_version). So callers
    pass no flag, and an upgrade reconciles however it was started.
    """
    if getattr(fn, "__module__", None) != "alembic.command":
        return ""
    return getattr(fn, "__qualname__", "").split(".", 1)[0]


# Every alembic.command function that runs env.py other than upgrade (alembic
# 1.19.2 command.py): none of them moves a grant, so none reconciles. A name not listed
# here, upgrade or one a later alembic adds or renames, keeps the at-head rule,
# so a renamed upgrade can't skip a boot's reconcile.
# test_migrations_command_intent.py checks the list against alembic's source.
NOT_AN_UPGRADE = frozenset(
    {
        "check",
        "current",
        "downgrade",
        "edit",
        "ensure_version",
        "history",
        "merge",
        "revision",
        "show",
        "stamp",
    }
)


def reconcile_checkpoint_reads(connection) -> None:
    """Grant and verify CHECKPOINT_ROLE_NAME's reads (migrations/checkpoint_reads.py)."""
    here = os.path.dirname(os.path.abspath(__file__))
    if here not in sys.path:
        sys.path.insert(0, here)
    import checkpoint_reads

    # Alembic's transaction has committed; close an autobegun one before ours.
    if connection.in_transaction():
        connection.commit()
    with connection.begin():
        checkpoint_reads.reconcile(connection, os.environ.get("CHECKPOINT_ROLE_NAME"))


def run_migrations_offline() -> None:
    url = get_lakebase_connection_url()
    context.configure(
        url=url,
        target_metadata=target_metadata,
        literal_binds=True,
        dialect_opts={"paramstyle": "named"},
    )

    with context.begin_transaction():
        context.run_migrations()


def run_migrations_online() -> None:
    _boot("run_migrations_online: start")
    try:
        connection_url = get_lakebase_connection_url()
    except Exception as e:
        _boot(f"FATAL get_lakebase_connection_url raised: {type(e).__name__}: {e}")
        _boot(traceback.format_exc())
        raise

    _boot("creating SQLAlchemy engine")
    connectable = create_engine(connection_url, poolclass=pool.NullPool)

    _boot("opening connection to Lakebase (psycopg connect)")
    try:
        with connectable.connect() as connection:
            _boot("connection opened; configuring alembic context")
            context.configure(
                connection=connection,
                target_metadata=target_metadata,
            )

            with context.begin_transaction():
                _boot("running migrations (context.run_migrations)")
                context.run_migrations()
                _boot("migrations complete")

            # Every upgrade that leaves the database at head, at head already
            # too, after the migrations commit and in its own transaction, so a
            # failed grant never rolls back schema (migrations/checkpoint_reads.py).
            # Never for a command in NOT_AN_UPGRADE: stamp
            # and downgrade move no grants, and current or history has no
            # destination to read.
            opts = context.get_context().opts
            command = alembic_command(opts.get("fn"))
            named = f"alembic {command}" if command else "an unreadable alembic command"
            if command in NOT_AN_UPGRADE:
                _boot(
                    f"not reconciling the checkpoint role's reads: alembic "
                    f"{command} is not an upgrade"
                )
            elif "destination_rev" not in opts:
                # get_revision_argument would raise KeyError, and nothing
                # without a destination can have upgraded to head.
                _boot(
                    f"not reconciling the checkpoint role's reads: {named} "
                    "has no destination"
                )
            else:
                if command != "upgrade":
                    # Never skip a boot's reconcile on a misread: the at-head
                    # rule decides.
                    _boot(
                        f"{named} is not one env.py knows; deciding on the "
                        "destination alone"
                    )
                destination = context.get_revision_argument()
                script_heads = tuple(context.script.get_heads())
                db_heads = tuple(context.get_context().get_current_heads())
                if upgraded_to_script_head(destination, script_heads, db_heads):
                    _boot("reconciling the checkpoint role's reads")
                    reconcile_checkpoint_reads(connection)
                else:
                    _boot(
                        f"not reconciling the checkpoint role's reads: destination "
                        f"{destination!r}, database at {db_heads}, head {script_heads}"
                    )
    except Exception as e:
        _boot(f"FATAL during connect/migrate: {type(e).__name__}: {e}")
        _boot(traceback.format_exc())
        raise


if context.is_offline_mode():
    _boot("entering offline migration mode")
    run_migrations_offline()
else:
    _boot("entering online migration mode")
    run_migrations_online()
