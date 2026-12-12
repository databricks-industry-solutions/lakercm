"""Seed public.policy_chunks, the agent's payer-policy corpus, on this branch.

One materializer, two call sites:

  * reviewer boot, right after `alembic upgrade head` (main.py), on every
    target including preview slots. Bounded, and a failure is logged and kept
    for the reviewer's policy health; the reviewer keeps serving.
  * a strict post-apps deploy step on dev, staging and prod, run as the
    deployer:  python3 reviewer_app/services/policy_corpus.py --endpoint ... --strict
    It waits for the table, is a no-op when the loaded revision is current, and
    exits non-zero otherwise, so a bad seed fails the deploy. Never on a slot:
    no worker process connects to a slot's Postgres.

The corpus is reviewer_app/policy_corpus/payer_policies.json, a generated copy
of scripts/payer_policy_content.POLICIES (see scripts/render_policy_corpus.py;
a CI test pins it byte for byte). Editing POLICIES therefore rolls the
reviewer, whose boot reseeds every branch it runs on.

A load is all or nothing:
  1. Read what is loaded. If every row carries the desired corpus_revision and
     the ids match, stop: nothing is embedded and nothing is written.
  2. Embed every policy's content, raw (no prefix, no truncation), with the same
     model the agent embeds queries with (LAKERCM_EMBEDDING_ENDPOINT, default
     databricks-gte-large-en), and check every vector: the right count, the
     right length, finite, and not all zeros. The agent's embed_texts returns
     zero vectors on any error, and a zero vector's cosine distance is NaN, so a
     stored one would rank arbitrarily. Any bad vector aborts the load here,
     before a single write, and the previous corpus stays.
  3. One transaction, under an advisory lock (per database, so per branch):
     re-check, upsert by policy_id, delete ids no longer in the corpus. The agent
     never reads a half-seeded table.

The revision is a hash of every row's stored fields, the model and the
dimension, so a metadata edit (a title, a citation label) reloads too.

Grants, one owner each. This module re-asserts and checks the reviewer's
and the deployer's DML on policy_chunks at every boot, and reports a gap in
policy health. The agent's SELECT is NOT here: policy_chunks is in
migrations/checkpoint_reads.py AGENT_READ_TABLES, so the boot reconcile grants it
to CHECKPOINT_ROLE_NAME with the agent's other reads, and a gap there stops the
reviewer's boot. Staging's tagged-session check (scripts/staging_branch_inventory.py
--agent-reads-app) proves the deployed agent role reads it.

Heavy imports (psycopg, databricks-sdk) are deferred to the functions that need
them, so scripts/tests can load this file by path to compare corpus hashes.
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import logging
import math
import os
import re
import sys
import threading
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable, Iterable, Optional, Sequence

logger = logging.getLogger(__name__)

CORPUS_PATH = (
    Path(__file__).resolve().parents[1] / "policy_corpus" / "payer_policies.json"
)
TABLE = "public.policy_chunks"

# The columns the agent reads, in the order the corpus hash covers them. The
# agent's gate (agent_app/eval/policy_retrieval_gate.py) hashes with the same
# list; scripts/tests/test_policy_corpus_snapshot.py checks they agree.
STORED_FIELDS: tuple[str, ...] = (
    "policy_id",
    "payer",
    "policy_type",
    "title",
    "content",
    "citation_label",
    "related_codes",
)

# Same env knobs and defaults as agent_app/services/embeddings.py, so the stored
# vectors and the agent's query vectors come from one model.
EMBEDDING_MODEL = os.getenv("LAKERCM_EMBEDDING_ENDPOINT", "databricks-gte-large-en")
EMBEDDING_DIMS = int(os.getenv("LAKERCM_EMBEDDING_DIMS", "1024"))

# pg_advisory_xact_lock key. Postgres advisory locks are per database, and every
# Lakebase branch is its own database, so this serializes loads per branch.
LOCK_KEY = int.from_bytes(
    hashlib.sha256(b"lakercm.policy_chunks").digest()[:8], "big", signed=True
)

WRITE_PRIVS: tuple[str, ...] = ("SELECT", "INSERT", "UPDATE", "DELETE")

BOOT_TIMEOUT_S = 120.0
STATEMENT_TIMEOUT = "30s"


# --- errors -----------------------------------------------------------------


class PolicyCorpusError(RuntimeError):
    """A load that did not happen. The previous corpus, if any, is untouched."""

    error_class = "materialize_failed"


class EmbeddingUnavailable(PolicyCorpusError):
    error_class = "embedding_unavailable"


class TableNotReady(PolicyCorpusError):
    error_class = "table_missing"


class PrivilegeMissing(PolicyCorpusError):
    error_class = "privilege_missing"


# What the policy health block (and the deploy step's printed result) may say
# about an exception: facts that aren't free-form text, i.e. its
# class name and, when it carries one in that shape, its SQLSTATE (psycopg) or
# error code (the Databricks SDK). Its message can name a host, a role or a
# statement, so it goes to the log only. A PolicyCorpusError's own message is
# this module's text, built from such facts. services/ingest_poll.py has the
# same helper: both modules stay stdlib-only and are loaded by path, and
# tests/test_health_error_text.py pins the two copies to one behavior.
_SQLSTATE = re.compile(r"\A[0-9A-Z]{5}\Z")
_ERROR_CODE = re.compile(r"\A[A-Z][A-Z0-9_]{0,63}\Z")


def _error_facts(e: BaseException) -> str:
    """`e`'s class name, plus its SQLSTATE or error code. Never its message."""
    name = type(e).__name__
    facts = name if name.isidentifier() else "an exception"
    sqlstate = getattr(e, "sqlstate", None)
    code = getattr(e, "error_code", None)
    if isinstance(sqlstate, str) and _SQLSTATE.match(sqlstate):
        facts += f", SQLSTATE {sqlstate}"
    elif isinstance(code, str) and _ERROR_CODE.match(code):
        facts += f", error code {code}"
    return facts


# --- the corpus and its revision ---------------------------------------------


def load_corpus(path: Path = CORPUS_PATH) -> list[dict]:
    """The shipped corpus as rows of STORED_FIELDS, in file order."""
    doc = json.loads(Path(path).read_text(encoding="utf-8"))
    rows = []
    for policy in doc["policies"]:
        row = {f: policy[f] for f in STORED_FIELDS}
        row["related_codes"] = row["related_codes"] or ""
        rows.append(row)
    ids = [r["policy_id"] for r in rows]
    if len(set(ids)) != len(ids):
        raise ValueError(f"duplicate policy_id in {path}")
    return rows


def _canonical(value) -> bytes:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":")).encode()


def row_hash(row: dict) -> str:
    """sha256 over one row's STORED_FIELDS values, in order."""
    return hashlib.sha256(
        _canonical([row.get(f) or "" for f in STORED_FIELDS])
    ).hexdigest()


def corpus_hash(rows: Iterable[dict]) -> str:
    """sha256 over the sorted (policy_id, row_hash) pairs. Order-free."""
    pairs = sorted([r["policy_id"], row_hash(r)] for r in rows)
    return hashlib.sha256(_canonical(pairs)).hexdigest()


def corpus_revision(rows: Sequence[dict], model: str, dims: int) -> str:
    """What a branch must carry to be current: corpus, model and dimension."""
    return hashlib.sha256(
        _canonical({"corpus": corpus_hash(rows), "dims": int(dims), "model": model})
    ).hexdigest()


# --- embeddings ---------------------------------------------------------------


def validate_vectors(vectors, expected: int, dims: int) -> list[list[float]]:
    """Every vector present, `dims` long, finite and non-zero, or raise."""
    vectors = list(vectors or [])
    if len(vectors) != expected:
        raise EmbeddingUnavailable(f"{len(vectors)} vectors for {expected} texts")
    out = []
    for i, vec in enumerate(vectors):
        vec = [float(x) for x in (vec or [])]
        if len(vec) != dims:
            raise EmbeddingUnavailable(f"vector {i} has {len(vec)} dims, want {dims}")
        if not all(math.isfinite(x) for x in vec):
            raise EmbeddingUnavailable(f"vector {i} is not finite")
        if not any(x != 0.0 for x in vec):
            raise EmbeddingUnavailable(f"vector {i} is all zeros")
        out.append(vec)
    return out


def embed_strict(
    texts: Sequence[str],
    *,
    model: str = EMBEDDING_MODEL,
    dims: int = EMBEDDING_DIMS,
    client=None,
) -> list[list[float]]:
    """Embed `texts` with the FM endpoint; raise instead of zero-filling."""
    if client is None:
        from databricks.sdk import WorkspaceClient

        client = WorkspaceClient()
    try:
        resp = client.serving_endpoints.query(name=model, input=list(texts))
    except Exception as e:
        logger.warning("policy_corpus: the %s query failed", model, exc_info=True)
        raise EmbeddingUnavailable(
            f"{model} query failed: {_error_facts(e)}; see the logs"
        ) from e
    items = list(getattr(resp, "data", None) or [])

    def _get(item, key):
        value = getattr(item, key, None)
        if value is None and isinstance(item, dict):
            value = item.get(key)
        return value

    # OpenAI-style responses carry each item's input index; honor it.
    if items and all(_get(i, "index") is not None for i in items):
        items.sort(key=lambda i: int(_get(i, "index")))
    return validate_vectors([_get(i, "embedding") for i in items], len(texts), dims)


def _vector_literal(vec: Sequence[float]) -> str:
    return "[" + ",".join(repr(float(x)) for x in vec) + "]"


# --- what is loaded -----------------------------------------------------------


def _fetchone(conn, sql: str, params: tuple = ()):
    with conn.cursor() as cur:
        cur.execute(sql, params)
        return cur.fetchone()


def loaded_state(conn) -> dict:
    """What this branch holds now. Read-only."""
    (regclass,) = _fetchone(conn, "SELECT to_regclass(%s)", (TABLE,))
    if regclass is None:
        return {"exists": False, "rows": 0, "revision": None, "policy_ids": []}
    row = _fetchone(
        conn,
        f"""
        SELECT count(*),
               count(DISTINCT corpus_revision),
               min(corpus_revision),
               max(loaded_at),
               coalesce(array_agg(policy_id::text ORDER BY policy_id), ARRAY[]::text[]),
               coalesce(array_agg(DISTINCT embedding_model::text), ARRAY[]::text[])
        FROM {TABLE}
        """,
    )
    n, n_rev, rev, loaded_at, ids, models = row
    return {
        "exists": True,
        "rows": int(n or 0),
        "revision": (rev.strip() if rev else None) if n_rev == 1 else None,
        "mixed_revisions": int(n_rev or 0) > 1,
        "loaded_at": loaded_at.isoformat() if loaded_at else None,
        "policy_ids": list(ids or []),
        "embedding_models": sorted(m for m in (models or []) if m),
    }


def is_current(state: dict, rows: Sequence[dict], revision: str) -> bool:
    return (
        bool(state.get("exists"))
        and state.get("revision") == revision
        and sorted(state.get("policy_ids") or [])
        == sorted(r["policy_id"] for r in rows)
    )


# --- grants -------------------------------------------------------------------


@dataclass(frozen=True)
class RoleGrant:
    """A role the branch must grant, and whether its absence is a failure."""

    label: str
    role: str
    privs: tuple[str, ...]
    required: bool = True


def _quote_ident(name: str) -> str:
    return '"' + name.replace('"', '""') + '"'


def grant_roles_from_env(env: Optional[dict] = None) -> list[RoleGrant]:
    """The roles that write policy_chunks, from the reviewer app's env.

    The reviewer (the boot seed's identity) and the deployer (the post-deploy
    seed). The bundle sets DEPLOYER_SP_CLIENT_ID to whoever deployed the apps
    (bundles/apps/resources/app.yml). The deployer is optional, and it is
    dropped on a preview slot: a slot has no post-deploy seed, so the
    identity that deployed it writes nothing there. The agent's SELECT
    (CHECKPOINT_ROLE_NAME) is the boot reconcile's, not this list's
    (migrations/checkpoint_reads.py).
    """
    env = os.environ if env is None else env
    deployer = (env.get("DEPLOYER_SP_CLIENT_ID") or "").strip()
    if is_slot_endpoint(env.get("ENDPOINT_NAME") or ""):
        deployer = ""
    return [
        RoleGrant(
            "reviewer", (env.get("REVIEWER_SP_CLIENT_ID") or "").strip(), WRITE_PRIVS
        ),
        RoleGrant("deployer", deployer, WRITE_PRIVS, required=False),
    ]


def _lacking(conn, role: str, privs: Sequence[str]) -> list[str]:
    lacking = []
    (usage,) = _fetchone(
        conn, "SELECT has_schema_privilege(%s, 'public', 'USAGE')", (role,)
    )
    if not usage:
        lacking.append("USAGE ON SCHEMA public")
    for priv in privs:
        (ok,) = _fetchone(
            conn, "SELECT has_table_privilege(%s, %s, %s)", (role, TABLE, priv)
        )
        if not ok:
            lacking.append(priv)
    return lacking


def ensure_grants(conn, grants: Sequence[RoleGrant]) -> list[dict]:
    """Re-assert each grant, then check what each role can actually do (boot).

    GRANT is idempotent, and re-asserting at every boot is what reaches a branch
    that inherited the table: its alembic_version is already at head, so the
    migration's grants never ran there. The GRANT can fail where this session
    does not own the table (a child branch keeps the parent's owner), which is
    why the result is the CHECK, not the GRANT: has_table_privilege counts
    privileges held any way (owner, grant, or a role like pg_read_all_data).
    The schema and table GRANTs are separate transactions, so one refused
    doesn't undo the other. Returns one entry per role that lacks something;
    [] = all good.
    """
    problems: list[dict] = []
    for g in grants:
        if not g.role:
            if g.required:
                problems.append(
                    {
                        "label": g.label,
                        "role": "",
                        "lacking": list(g.privs),
                        "reason": "role not configured",
                    }
                )
            continue
        (exists,) = _fetchone(
            conn, "SELECT count(*) FROM pg_roles WHERE rolname = %s", (g.role,)
        )
        if not exists:
            if g.required:
                problems.append(
                    {
                        "label": g.label,
                        "role": g.role,
                        "lacking": list(g.privs),
                        "reason": "role absent on this branch",
                    }
                )
            continue
        grant_errors = []
        role = _quote_ident(g.role)
        for on, stmt in (
            ("schema public", f"GRANT USAGE ON SCHEMA public TO {role}"),
            (f"table {TABLE}", f"GRANT {', '.join(g.privs)} ON {TABLE} TO {role}"),
        ):
            try:
                with conn.transaction():
                    with conn.cursor() as cur:
                        cur.execute(stmt)
            except Exception as e:  # noqa: BLE001 - the check below decides
                # Health gets the object and the exception's facts; the
                # exception itself goes to the log.
                grant_errors.append(f"GRANT on {on} refused: {_error_facts(e)}")
                logger.info(
                    "policy_corpus: GRANT on %s to %s (%s) refused: %s",
                    on,
                    g.label,
                    g.role,
                    e,
                    exc_info=True,
                )
        grant_error = (
            "; ".join(grant_errors) + "; see the logs" if grant_errors else None
        )
        lacking = _lacking(conn, g.role, g.privs)
        if lacking:
            problems.append(
                {
                    "label": g.label,
                    "role": g.role,
                    "lacking": lacking,
                    "reason": "grant failed" if grant_error else "not effective",
                    "grant_error": grant_error,
                }
            )
        elif grant_error:
            logger.info(
                "policy_chunks: GRANT to %s (%s) failed but privileges are held: %s",
                g.label,
                g.role,
                grant_error,
            )
    return problems


# --- the load -----------------------------------------------------------------


@dataclass
class MaterializeResult:
    status: str = "not_run"  # current | loaded | failed | running | not_run
    desired_revision: Optional[str] = None
    desired_rows: int = 0
    loaded_revision: Optional[str] = None
    loaded_rows: Optional[int] = None
    loaded_at: Optional[str] = None
    embedding_model: Optional[str] = None
    rows_written: int = 0
    rows_deleted: int = 0
    grants_missing: list = field(default_factory=list)
    error_class: Optional[str] = None
    error: Optional[str] = None
    started_at: Optional[str] = None
    duration_ms: Optional[int] = None

    @property
    def ok(self) -> bool:
        return self.status in ("current", "loaded") and not self.grants_missing

    def as_dict(self) -> dict:
        return asdict(self)


_UPSERT = f"""
INSERT INTO {TABLE} (
    policy_id, payer, policy_type, title, content, citation_label,
    related_codes, embedding, embedding_model, content_hash, corpus_revision,
    loaded_at
) VALUES (%s, %s, %s, %s, %s, %s, %s, %s::vector, %s, %s, %s, now())
ON CONFLICT (policy_id) DO UPDATE SET
    payer = EXCLUDED.payer,
    policy_type = EXCLUDED.policy_type,
    title = EXCLUDED.title,
    content = EXCLUDED.content,
    citation_label = EXCLUDED.citation_label,
    related_codes = EXCLUDED.related_codes,
    embedding = EXCLUDED.embedding,
    embedding_model = EXCLUDED.embedding_model,
    content_hash = EXCLUDED.content_hash,
    corpus_revision = EXCLUDED.corpus_revision,
    loaded_at = EXCLUDED.loaded_at
"""


def _now() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")


def materialize(
    conn,
    *,
    rows: Optional[Sequence[dict]] = None,
    model: str = EMBEDDING_MODEL,
    dims: int = EMBEDDING_DIMS,
    embed: Optional[Callable[..., list]] = None,
    grants: Optional[Sequence[RoleGrant]] = None,
    verify_self: bool = False,
    result: Optional[MaterializeResult] = None,
) -> MaterializeResult:
    """Bring this branch's policy_chunks to the shipped corpus. Never partial.

    `conn` is a psycopg 3 connection; it is switched to autocommit so each
    phase's transaction is explicit. `grants` re-asserts and checks role grants
    (the reviewer's boot passes them). `verify_self` fails fast when the session
    user can't write (the deploy step, which can't GRANT). Raises
    PolicyCorpusError subclasses; the caller records them. Pass `result` to keep
    what was learned before a failure (desired and loaded revision) for health.
    """
    rows = list(rows if rows is not None else load_corpus())
    desired = corpus_revision(rows, model, dims)
    if result is None:
        result = MaterializeResult()
    result.desired_revision = desired
    result.desired_rows = len(rows)
    result.embedding_model = model
    if not conn.autocommit:
        # psycopg refuses to switch inside a transaction, and a probe on this
        # connection (wait_for_table) may have opened one.
        conn.rollback()
        conn.autocommit = True
    with conn.cursor() as cur:
        cur.execute(f"SET statement_timeout = '{STATEMENT_TIMEOUT}'")

    state = loaded_state(conn)
    if not state["exists"]:
        raise TableNotReady(f"{TABLE} does not exist (Alembic not at 000039?)")
    result.loaded_revision = state["revision"]
    result.loaded_rows = state["rows"]
    result.loaded_at = state.get("loaded_at")

    if grants:
        result.grants_missing = ensure_grants(conn, grants)
    if verify_self:
        (me,) = _fetchone(conn, "SELECT current_user")
        lacking = _lacking(conn, me, WRITE_PRIVS)
        if lacking:
            raise PrivilegeMissing(f"{me} lacks {', '.join(lacking)} on {TABLE}")

    if is_current(state, rows, desired):
        result.status = "current"
        return result

    vectors = (embed or embed_strict)(
        [r["content"] for r in rows], model=model, dims=dims
    )
    vectors = validate_vectors(vectors, len(rows), dims)

    ids = [r["policy_id"] for r in rows]
    with conn.transaction():
        with conn.cursor() as cur:
            cur.execute("SELECT pg_advisory_xact_lock(%s)", (LOCK_KEY,))
        # Another process (a second reviewer instance, the deploy step) may
        # have loaded this revision while we embedded.
        if is_current(loaded_state(conn), rows, desired):
            result.status = "current"
            result.loaded_revision = desired
            result.loaded_rows = len(rows)
            return result
        with conn.cursor() as cur:
            for r, vec in zip(rows, vectors):
                cur.execute(
                    _UPSERT,
                    (
                        r["policy_id"],
                        r["payer"],
                        r["policy_type"],
                        r["title"],
                        r["content"],
                        r["citation_label"],
                        r["related_codes"] or "",
                        _vector_literal(vec),
                        model,
                        row_hash(r),
                        desired,
                    ),
                )
            cur.execute(f"DELETE FROM {TABLE} WHERE NOT (policy_id = ANY(%s))", (ids,))
            deleted = cur.rowcount if cur.rowcount and cur.rowcount > 0 else 0
    result.status = "loaded"
    result.rows_written = len(rows)
    result.rows_deleted = deleted
    result.loaded_revision = desired
    result.loaded_rows = len(rows)
    result.loaded_at = _now()
    return result


# --- connections --------------------------------------------------------------


def connect(
    *,
    endpoint: Optional[str] = None,
    host: Optional[str] = None,
    user: Optional[str] = None,
    database: Optional[str] = None,
    port: Optional[str] = None,
    sslmode: Optional[str] = None,
    client=None,
    connect_timeout: int = 15,
):
    """A psycopg connection minted the way migrations/env.py mints one."""
    import psycopg

    if client is None:
        from databricks.sdk import WorkspaceClient

        client = WorkspaceClient()
    endpoint = endpoint or os.environ.get(
        "ENDPOINT_NAME", "projects/lakercm/branches/prod/endpoints/primary"
    )
    host = host or os.environ.get("PGHOST", "")
    if not host:
        ep = client.postgres.get_endpoint(name=endpoint)
        host = getattr(getattr(getattr(ep, "status", None), "hosts", None), "host", "")
    if not host:
        raise PolicyCorpusError(f"no Postgres host for {endpoint}")
    user = (
        user or os.environ.get("PGUSER") or os.environ.get("DATABRICKS_CLIENT_ID", "")
    )
    if not user:
        me = client.current_user.me()
        user = getattr(me, "user_name", None) or str(getattr(me, "id", ""))
    token = client.postgres.generate_database_credential(endpoint=endpoint).token
    return psycopg.connect(
        autocommit=True,
        host=host,
        port=port or os.environ.get("PGPORT", "5432"),
        dbname=database or os.environ.get("PGDATABASE", "databricks_postgres"),
        user=user,
        password=token,
        sslmode=sslmode or os.environ.get("PGSSLMODE", "require"),
        application_name="lakercm-policy-materializer",
        connect_timeout=connect_timeout,
    )


# --- boot call site and its health --------------------------------------------

_STATUS_LOCK = threading.Lock()
_STATUS: dict = {"status": "not_run"}


def _record(result: MaterializeResult) -> None:
    with _STATUS_LOCK:
        previous = dict(_STATUS)
        _STATUS.clear()
        _STATUS.update(result.as_dict())
        _STATUS["last_error_at"] = (
            _now() if result.error_class else previous.get("last_error_at")
        )
        _STATUS["last_success_at"] = (
            _now() if result.ok else previous.get("last_success_at")
        )


def status() -> dict:
    """The reviewer's policy health block: desired against loaded, and why not.

    state is ok (current corpus, every required grant effective), degraded
    (a load or a grant failed; the previous corpus, if any, is still served),
    pending (the boot load is still running) or not_run.
    """
    with _STATUS_LOCK:
        s = dict(_STATUS)
    st = s.get("status")
    if st in ("current", "loaded") and not s.get("grants_missing"):
        s["state"] = "ok"
    elif st == "running":
        s["state"] = "pending"
    elif st == "not_run":
        s["state"] = "not_run"
    else:
        s["state"] = "degraded"
    return s


def _run(conn_factory, grants, **kwargs) -> MaterializeResult:
    """One recorded attempt: connect, load, close. Never raises."""
    started = time.monotonic()
    result = MaterializeResult(started_at=_now())
    conn = None
    try:
        conn = conn_factory()
        materialize(conn, grants=grants, result=result, **kwargs)
    except PolicyCorpusError as e:
        result.status, result.error_class, result.error = (
            "failed",
            e.error_class,
            str(e),
        )
    except Exception as e:  # noqa: BLE001 - recorded, never raised at boot
        result.status = "failed"
        result.error_class = "lakebase_error"
        # Fixed text and the exception's facts; the exception to the log.
        result.error = f"the boot load failed: {_error_facts(e)}; see the logs"[:500]
        logger.warning("policy_corpus: the boot load failed: %s", e, exc_info=True)
    finally:
        if conn is not None:
            try:
                conn.close()
            except Exception:  # pragma: no cover - best effort
                pass
    result.duration_ms = int((time.monotonic() - started) * 1000)
    if result.desired_revision is None:
        # The connection failed before materialize() computed it.
        try:
            rows = load_corpus()
            result.desired_rows = len(rows)
            result.desired_revision = corpus_revision(
                rows,
                kwargs.get("model", EMBEDDING_MODEL),
                kwargs.get("dims", EMBEDDING_DIMS),
            )
        except Exception:  # pragma: no cover - a broken snapshot fails CI first
            pass
    return result


def run_at_boot(
    workspace_client=None,
    *,
    timeout_s: float = BOOT_TIMEOUT_S,
    conn_factory: Optional[Callable] = None,
    grants: Optional[Sequence[RoleGrant]] = None,
    **kwargs,
) -> dict:
    """The reviewer's boot call: load, bounded, never raising. Returns status().

    Runs in a daemon thread and waits up to `timeout_s`. If the load is still
    running then (a cold embedding endpoint), boot moves on with state `pending`
    and the thread records the final result when it finishes.
    """
    if conn_factory is None:

        def conn_factory():
            return connect(client=workspace_client)

    if grants is None:
        grants = grant_roles_from_env()
    if workspace_client is not None and "embed" not in kwargs:

        def _embed(texts, **kw):
            return embed_strict(texts, client=workspace_client, **kw)

        kwargs["embed"] = _embed
    done = threading.Event()

    def _target():
        try:
            result = _run(conn_factory, grants, **kwargs)
            _record(result)
            log = logger.info if result.ok else logger.warning
            log(
                "policy corpus: %s (desired %s, loaded %s, rows %s, "
                "grants_missing %d, error_class %s)",
                result.status,
                (result.desired_revision or "")[:12],
                (result.loaded_revision or "")[:12],
                result.loaded_rows,
                len(result.grants_missing),
                result.error_class,
            )
        finally:
            done.set()

    with _STATUS_LOCK:
        _STATUS["status"] = "running"
        _STATUS["started_at"] = _now()
    threading.Thread(target=_target, name="policy-corpus-boot", daemon=True).start()
    if not done.wait(timeout_s):
        logger.warning(
            "policy corpus: still loading after %.0fs; boot continues", timeout_s
        )
    return status()


# --- the deploy step --------------------------------------------------------------


def wait_for_table(conn_factory, timeout_s: float, poll_s: float = 10.0):
    """A connection once policy_chunks exists, i.e. the new reviewer's Alembic ran.

    The app reporting RUNNING does not prove its boot migration finished, so the
    deploy step waits on the table itself.
    """
    deadline = time.monotonic() + timeout_s
    last = None
    while True:
        conn = None
        try:
            conn = conn_factory()
            (regclass,) = _fetchone(conn, "SELECT to_regclass(%s)", (TABLE,))
            if regclass is not None:
                return conn
            last = "table missing"
        except Exception as e:  # noqa: BLE001 - keep waiting until the deadline
            # The raise below carries only the facts; the exception goes
            # to the log, without a traceback: this repeats every poll_s.
            last = _error_facts(e)
            logger.info(
                "policy_corpus: waiting for %s: the probe failed: %s: %s",
                TABLE,
                type(e).__name__,
                e,
            )
        if conn is not None:
            conn.close()
        if time.monotonic() > deadline:
            raise TableNotReady(f"{TABLE} not ready after {timeout_s:.0f}s ({last})")
        time.sleep(poll_s)


def is_slot_endpoint(endpoint: str) -> bool:
    """A preview slot's branch is pvN (scripts/factory_preview.py)."""
    parts = (endpoint or "").split("/")
    try:
        branch = parts[parts.index("branches") + 1]
    except (ValueError, IndexError):
        return False
    return branch.startswith("pv") and branch[2:].isdigit()


def run_deploy_step(args, conn_factory=None) -> MaterializeResult:
    """The strict post-apps step: wait for the table, load as the deployer.

    It grants nothing and checks no other role: verify_self proves the deployer
    can write, and the agent's SELECT is the reviewer boot's reconcile.
    """
    if conn_factory is None:

        def conn_factory():
            return connect(
                endpoint=args.endpoint,
                host=args.host or None,
                user=args.user or None,
            )

    started = time.monotonic()
    result = MaterializeResult(started_at=_now())
    try:
        conn = wait_for_table(conn_factory, args.wait_seconds)
        try:
            materialize(conn, verify_self=True, result=result)
        finally:
            conn.close()
    except PolicyCorpusError as e:
        result.status, result.error_class, result.error = (
            "failed",
            e.error_class,
            str(e),
        )
    except Exception as e:  # noqa: BLE001 - reported, and fails a strict deploy
        result.status, result.error_class = "failed", "lakebase_error"
        # Fixed text and the exception's facts; the exception to the log.
        result.error = f"the deploy step failed: {_error_facts(e)}; see the logs"[:500]
        logger.warning("policy_corpus: the deploy step failed: %s", e, exc_info=True)
    result.duration_ms = int((time.monotonic() - started) * 1000)
    return result


def main(argv: Optional[list[str]] = None, conn_factory=None) -> int:
    parser = argparse.ArgumentParser(
        description="Seed public.policy_chunks on one Lakebase branch (never a slot)."
    )
    parser.add_argument("--endpoint", required=True, help="projects/.../endpoints/...")
    parser.add_argument("--host", default="", help="Postgres host (else resolved)")
    parser.add_argument("--user", default="", help="Postgres role (else this identity)")
    parser.add_argument("--wait-seconds", type=float, default=600.0)
    parser.add_argument("--strict", action="store_true", help="exit 1 on any failure")
    args = parser.parse_args(argv)

    if is_slot_endpoint(args.endpoint):
        print(
            "refusing: a preview slot seeds at reviewer boot only, never from a "
            "worker",
            file=sys.stderr,
        )
        return 2
    result = run_deploy_step(args, conn_factory=conn_factory)
    print(json.dumps(result.as_dict(), indent=2, default=str))
    if result.ok:
        return 0
    return 1 if args.strict else 0


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    sys.exit(main())
