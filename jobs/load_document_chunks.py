# Databricks notebook source
# MAGIC %md
# MAGIC # LakeRCM — Load retrieval chunks into Lakebase pgvector
# MAGIC
# MAGIC Populates `public.document_chunks` (Lakebase) so the agent can answer
# MAGIC "what does THIS document say" and rank documents by their best-matching
# MAGIC passage — hybrid vector + keyword search, **entirely in Lakebase**.
# MAGIC
# MAGIC Source is the pipeline's third parallel branch,
# MAGIC `<catalog>.<schema>.silver_doc_chunks` (`ai_prep_search` off
# MAGIC `bronze_doc_parsed`), which produces chunk TEXT only — `ai_prep_search`
# MAGIC does not embed.
# MAGIC
# MAGIC What it does:
# MAGIC   1. Read each document's already-loaded prep time from Lakebase.
# MAGIC   2. Spark-read `silver_doc_chunks` and pick documents whose prep time is
# MAGIC      newer (or absent) — an anti-join per document, NOT a global
# MAGIC      high-water mark. A global mark would skip a document that was
# MAGIC      prepped earlier but not yet committed when a previous run died.
# MAGIC   3. Embed `chunk_to_embed` via the shared FM helper
# MAGIC      (databricks-gte-large-en, 1024-dim).
# MAGIC   4. Replace each document's chunk SET transactionally (DELETE + INSERT).
# MAGIC      A re-parse renumbers chunk_ids, so a row-wise upsert would leave
# MAGIC      stale chunks behind.
# MAGIC   5. Repair prep holes: a document bronze parsed with no newer chunk
# MAGIC      row is re-prepped here with the pipeline's own ai_prep_search call on
# MAGIC      its newest bronze row, then embedded and loaded like step 4.
# MAGIC   6. Count and name the files in documents_input that bronze has no
# MAGIC      row for (bronze dropped them, or never read them). Report only.
# MAGIC
# MAGIC The text here is RAW parsed document content — that is
# MAGIC the point of this corpus. Access is governed by the Postgres grants, like
# MAGIC every other document table: LakeRCM is a shared review queue, so no search
# MAGIC tool filters by `user_email`.
# MAGIC
# MAGIC Run identity must hold INSERT/UPDATE/**DELETE** on public.document_chunks
# MAGIC (the reviewer SP, granted by migration 000034).
# MAGIC
# MAGIC Triggered by the `load_chunks` task of `lakercm_documents_refresh`, which
# MAGIC every arrival runs (an upload, the reviewer app's ingest poll, the
# MAGIC file-arrival trigger) — there is deliberately no cron. The task FAILS,
# MAGIC after committing what it could, when it skips a document, leaves some
# MAGIC past `max_docs`, or finds a NEW prep hole that its re-prep couldn't
# MAGIC repair: a document this run parsed that still has no chunk row. So every
# MAGIC document parsed and prepped is indexed; holes are re-prepped, counted and
# MAGIC named in every run (the prep-hole cell below says why only new ones fail).

# COMMAND ----------

# MAGIC %pip install -r ../agent_app/requirements-eval.txt -q
# MAGIC dbutils.library.restartPython()

# COMMAND ----------

# ruff: noqa: F821  # `dbutils` and `spark` are injected by the Databricks runtime
import json
import os
import posixpath
import sys
from datetime import datetime, timedelta, timezone
from urllib.parse import unquote

dbutils.widgets.text("batch_size", "128", "Embedding batch size")
dbutils.widgets.text("max_docs", "5000", "Max documents to (re)load per run")
# Prep holes re-prepped per run, newest parse first; 0 turns the repair
# off. Each one is an ai_prep_search call on that document's newest parse.
dbutils.widgets.text("max_repairs", "20", "Max prep holes to re-prep per run")
# Reloads every document from silver, except one holding a repair newer than
# silver's chunks: that one is re-prepped instead, within max_repairs, and
# keeps its rows if it isn't (kept_repairs below).
dbutils.widgets.dropdown(
    "full_refresh", "false", ["false", "true"], "Reload every document"
)
# Optional. Blank (the default, and what the jobs bundle now passes) means "connect
# as whoever this task runs as", which is the only identity the Lakebase credential
# is valid for. A value here is NOT a free choice of role: Postgres still requires
# the run-as principal to be a MEMBER of it, so naming an unrelated role fails with
# "OAuth: User is not authorized" rather than dropping privilege.
dbutils.widgets.text("pg_user", "", "Lakebase role for writes (blank = caller)")
# When this job run started, for the new-hole check at the end: the jobs bundle
# passes {{job.start_time.timestamp_ms}}. Blank (an interactive run) skips that
# check with a WARNING. A value that isn't epoch ms or an ISO datetime fails
# the task here, before any work, so an unresolved reference can't switch the
# check off unnoticed.
dbutils.widgets.text("run_started_ms", "", "Job run start (epoch ms)")
# For the bronze-drop check (near the end): the volume the documents
# pipeline reads (the jobs bundle passes ${var.documents_input_volume_path}, the
# pipeline's own setting) and how this run's refresh task ended (the bundle
# passes {{tasks.refresh.result_state}}: success, failed, canceled, ...). The
# check runs only after a refresh that succeeded. Blank (an interactive run)
# skips it and says so.
dbutils.widgets.text("documents_input", "", "Volume the documents pipeline reads")
dbutils.widgets.text("refresh_result", "", "This run's refresh task result")


def _epoch_ms(raw: str):
    """Epoch ms, or an ISO datetime read as UTC unless it has an offset."""
    raw = (raw or "").strip()
    if not raw:
        return None
    if raw.isdigit():
        return int(raw)
    try:
        when = datetime.fromisoformat(raw.replace("Z", "+00:00"))
    except ValueError:
        raise ValueError(
            f"run_started_ms={raw!r} is neither epoch ms nor an ISO datetime; "
            "the job passes {{job.start_time.timestamp_ms}}"
        ) from None
    if when.tzinfo is None:
        when = when.replace(tzinfo=timezone.utc)
    return int(when.timestamp() * 1000)


run_started_ms = _epoch_ms(dbutils.widgets.get("run_started_ms"))

# Inject the workspace/data-plane config (same idiom as jobs/triage_review_queue.py).
# Set BEFORE importing services (config/embeddings read env at import).
for _env, _wid in (
    ("DATABRICKS_CATALOG", "catalog"),
    ("LAKERCM_SCHEMA", "schema"),
    ("LAKERCM_EMBEDDING_ENDPOINT", "embedding_endpoint"),
    ("BUNDLE_VAR_lakebase_pg_host", "lakebase_pg_host"),
    ("LAKEBASE_PROJECT_ID", "lakebase_project_id"),
    ("LAKEBASE_BRANCH_ID", "lakebase_branch_id"),
    ("LAKEBASE_ENDPOINT_ID", "lakebase_endpoint_id"),
):
    dbutils.widgets.text(_wid, "", _wid)
    _val = dbutils.widgets.get(_wid).strip()
    if _val:
        os.environ[_env] = _val

batch_size = max(1, int(dbutils.widgets.get("batch_size") or "128"))
max_docs = max(1, int(dbutils.widgets.get("max_docs") or "5000"))
max_repairs = max(0, int(dbutils.widgets.get("max_repairs") or "20"))
full_refresh = dbutils.widgets.get("full_refresh") == "true"
pg_user_override = dbutils.widgets.get("pg_user").strip()
documents_input = dbutils.widgets.get("documents_input").strip()
refresh_result = dbutils.widgets.get("refresh_result").strip()

CATALOG = os.environ.get("DATABRICKS_CATALOG", "")
SCHEMA = os.environ.get("LAKERCM_SCHEMA", "lakercm")
CHUNKS_TABLE = f"{CATALOG}.{SCHEMA}.silver_doc_chunks"
BRONZE_TABLE = f"{CATALOG}.{SCHEMA}.bronze_doc_parsed"

# COMMAND ----------

agent_app = os.path.abspath(os.path.join(os.getcwd(), "..", "agent_app"))
if agent_app not in sys.path:
    sys.path.insert(0, agent_app)
os.chdir(agent_app)

import psycopg  # noqa: E402
from databricks.sdk import WorkspaceClient  # noqa: E402
from pyspark.sql import functions as F  # noqa: E402

from services.embeddings import EMBEDDING_MODEL, embed_texts  # noqa: E402

PROJECT = os.environ.get("LAKEBASE_PROJECT_ID", "lakercm")
BRANCH = os.environ.get("LAKEBASE_BRANCH_ID", "prod")
ENDPOINT = os.environ.get("LAKEBASE_ENDPOINT_ID", "primary")
ENDPOINT_NAME = f"projects/{PROJECT}/branches/{BRANCH}/endpoints/{ENDPOINT}"


def _pgvector_literal(vec):
    return "[" + ",".join(repr(float(x)) for x in vec) + "]"


def _is_zero_vector(vec) -> bool:
    """True when the embed call failed.

    services.embeddings.embed_texts never raises — on any error it returns
    zero-vectors of the right shape. Persisting one would mark the document
    loaded at its current prep time, and the per-document anti-join would then
    never retry it. So a zero vector aborts its whole document instead.
    """
    return not any(float(x) != 0.0 for x in vec)


EPOCH = datetime(1970, 1, 1, tzinfo=timezone.utc)
ONE_US = timedelta(microseconds=1)


def _now_us() -> int:
    return (datetime.now(timezone.utc) - EPOCH) // ONE_US


def _utc_from_us(us: int) -> datetime:
    return EPOCH + timedelta(microseconds=us)


def _aware(ts: datetime) -> datetime:
    """The same instant, tz-aware, so Postgres stores it whatever its TimeZone.

    collect() hands back a Spark TIMESTAMP as a naive datetime in this
    process's local zone, and astimezone reads it in that zone. Sent naive,
    psycopg types it TIMESTAMP, and Postgres would read it in the session's
    TimeZone instead, which nothing here pins.
    """
    return ts if ts.tzinfo is not None else ts.astimezone(timezone.utc)


SHOWN = 20


def _first(paths: list) -> str:
    more = len(paths) - SHOWN
    return ", ".join(paths[:SHOWN]) + (f" (+{more} more)" if more > 0 else "")


# COMMAND ----------

# The credential minted below is a Lakebase token for this run's identity, and
# the host it's sent to comes from a job parameter. A run-now override could
# name any server, so the host must be a Databricks-managed one before a token
# is minted for it. Lakebase endpoints are served under these domains only, and
# nobody else can register a name under them: a host is one of them, or a name
# under one (".<domain>").
_LAKEBASE_HOST_DOMAINS = (
    "databricks.com",
    "azuredatabricks.net",
    "databricks.us",
    "databricks.mil",
    "databricks.azure.us",
    "databricks.azure.cn",
)
_DNS_LABEL_CHARS = frozenset("abcdefghijklmnopqrstuvwxyz0123456789-")
# libpq connects to PGHOSTADDR, when it's set, whatever `host` says, and a
# PGSERVICE entry can set hostaddr too. The loader passes neither, so either one
# in this task's environment would send the token somewhere it didn't check.
_PG_DESTINATION_ENV = ("PGHOSTADDR", "PGSERVICE")


def _is_one_dns_name(name: str) -> bool:
    """`name` (lower case, no trailing dot) is a single DNS host name: labels
    of letters, digits and inner hyphens, 1-63 characters each."""
    labels = name.split(".")
    return len(name) <= 253 and all(
        0 < len(label) <= 63
        and set(label) <= _DNS_LABEL_CHARS
        and not label.startswith("-")
        and not label.endswith("-")
        for label in labels
    )


def _lakebase_host() -> str:
    """The one host the token may go to, or ValueError before any is minted.

    psycopg and libpq read a comma in `host` as a list of destinations, tried
    in turn, so "evil.example.com,<a Lakebase host>" ends with an allowed
    suffix and still connects to evil.example.com first.
    So the value must be ONE DNS name, checked whole against the domains.
    """
    raw = os.environ.get("BUNDLE_VAR_lakebase_pg_host") or os.environ.get("PGHOST", "")
    host = raw.strip()
    refusing = "refusing to send it a database credential"
    if not host:
        # With no host, libpq picks one from its environment or its defaults.
        raise ValueError(f"lakebase_pg_host is blank; {refusing}")
    if "," in host or any(c.isspace() for c in host):
        raise ValueError(
            f"lakebase_pg_host={raw!r} names more than one destination (a comma "
            f"or whitespace in it); {refusing}"
        )
    # ASCII is checked on the host as given: "K" (the Kelvin sign) lowers
    # to "k", so the lowered name alone would pass a host it doesn't spell.
    name = host.lower()
    name = name[:-1] if name.endswith(".") else name
    if not host.isascii() or not _is_one_dns_name(name):
        raise ValueError(
            f"lakebase_pg_host={raw!r} is not one DNS host name; {refusing}"
        )
    if not any(name == d or name.endswith("." + d) for d in _LAKEBASE_HOST_DOMAINS):
        raise ValueError(
            f"lakebase_pg_host={raw!r} is not a Databricks Lakebase host; {refusing}"
        )
    for var in _PG_DESTINATION_ENV:
        if os.environ.get(var):
            raise ValueError(
                f"{var} is set in this task's environment, so libpq would connect "
                f"where it says, not to lakebase_pg_host; {refusing}"
            )
    return host


lakebase_host = _lakebase_host()
w = WorkspaceClient()
cred = w.postgres.generate_database_credential(endpoint=ENDPOINT_NAME)


def _connect_identity() -> str:
    """The Postgres role this task can actually authenticate as.

    generate_database_credential() above mints a token for the identity THIS code
    is authenticated as -- the job's run-as principal on a job, the developer on a
    laptop. Postgres then requires the login role to BE that identity (or a role it
    is a member of), so the only safe default is to ask who we are rather than to
    guess.

    Both previous defaults were wrong, and each failed differently:

      * The `pg_user` task parameter named the REVIEWER SP, chosen because
        migration 000034 grants it the INSERT/UPDATE/DELETE this loader needs. But
        the job runs as the DEPLOYER SP, which is not a member of the reviewer
        role, so the credential was rejected outright:
            OAuth: User is not authorized
        Least privilege cannot be expressed by naming a role the caller cannot
        assume; it needs either role membership or a different run-as.

      * Falling back to DATABRICKS_CLIENT_ID looked right but is not set to the
        run-as principal on serverless -- it resolves to an ephemeral Spark
        identity that has no Postgres role at all:
            password authentication failed for user 'spark-d20c4e77-...'

    current_user.me() returns the authenticated principal itself, which is exactly
    who the token belongs to. An explicit override is still honoured for the case
    it was meant for -- a deliberate role the caller IS a member of -- but it is no
    longer the default, and a mismatch is now reported instead of being discovered
    as a connection error.
    """
    me = ""
    try:
        me = (w.current_user.me().user_name or "").strip()
    except Exception as e:  # noqa: BLE001 - fall through to the override/env
        print(f"  WARNING: could not resolve the current identity: {e}")

    if pg_user_override:
        if me and pg_user_override != me:
            print(
                f"  WARNING: pg_user={pg_user_override!r} differs from this task's "
                f"identity {me!r}. The database credential belongs to the latter, so "
                "this only works if that identity is a MEMBER of the former; "
                "otherwise expect 'OAuth: User is not authorized'."
            )
        return pg_user_override

    if me:
        return me
    # Last resort. Known to be an ephemeral Spark identity on serverless, so it is
    # ordered last rather than removed -- it is still correct on runtimes that set
    # it to the run-as principal.
    return os.environ.get("DATABRICKS_CLIENT_ID") or ""


pg_user = _connect_identity()
print(f"  connecting to Lakebase as {pg_user!r}")
conn = psycopg.connect(
    host=lakebase_host,
    port=5432,
    dbname="databricks_postgres",
    user=pg_user,
    password=cred.token,
    sslmode="require",
)
conn.autocommit = False

# Per-document prep time already in Lakebase, as epoch MICROseconds. Comparing
# epoch ints sidesteps tz/precision mismatches between a Postgres TIMESTAMPTZ and
# a Spark timestamp, which an equality test on datetimes would trip over. Every
# compare against it below is at full precision: the stale check, keeping
# a repair newer than silver, and the prep-hole check.
loaded_us: dict[str, int] = {}
# When each document's chunks were last written, in epoch µs: MIN(created_at),
# which every load resets (_replace_document deletes the path's rows and
# inserts new ones) and nothing else changes (the document_id backfill below
# bumps updated_at only). It orders the work past a budget.
written_us: dict[str, int] = {}
with conn.cursor() as cur:
    cur.execute("""
        SELECT document_path,
               FLOOR(EXTRACT(EPOCH FROM MAX(prepped_at)) * 1000000)::BIGINT,
               FLOOR(EXTRACT(EPOCH FROM MIN(created_at)) * 1000000)::BIGINT
        FROM public.document_chunks
        GROUP BY document_path
        """)
    for path, epoch_us, created_us in cur.fetchall():
        if created_us is not None:
            written_us[path] = int(created_us)
        if epoch_us is None:
            continue
        loaded_us[path] = int(epoch_us)


def _least_recently_written(path: str):
    """The order work past a budget waits in.

    A document with no chunk rows first, then the one whose chunks were
    written longest ago, then by path. Every load resets a document's
    created_at, so a run that stops at max_docs or max_repairs leaves the rest
    at the front for the next run, and a repeated full refresh moves through
    every document instead of picking the same ones again.
    """
    return (written_us.get(path, -1), path)


# autocommit is off, so the read above opened a transaction. Close it before the
# Spark collect below, which can run for minutes — otherwise the connection sits
# idle-in-transaction and holds back autovacuum on the chunk table.
conn.commit()

print(f"{len(loaded_us)} document(s) already loaded (full_refresh={full_refresh}).")

# COMMAND ----------

# This task runs on `run_if: ALL_DONE`, so it also runs when the documents
# pipeline FAILED — and on a first deploy, or a workspace where the
# ai_prep_search preview is off, silver_doc_chunks may not exist at all. Without
# this guard spark.table() raises, the task fails, retries twice and emails, on
# every single file arrival. A missing source is a no-op, not an error.
if not spark.catalog.tableExists(CHUNKS_TABLE):
    print(
        f"{CHUNKS_TABLE} does not exist yet — nothing to load. This is expected "
        "before the documents pipeline has created it (first deploy, or the "
        "ai_prep_search preview not enabled). Exiting cleanly."
    )
    dbutils.notebook.exit("no-source-table")

src = spark.table(CHUNKS_TABLE)

doc_times = (
    src.groupBy("document_path")
    .agg(F.max("prepped_at").alias("prepped_at"))
    .select("document_path", F.expr("unix_micros(prepped_at)").alias("prepped_us"))
    .collect()
)

# Per-document target generation, in epoch microseconds. silver_doc_chunks is
# an APPEND-only streaming table, so a re-parse of the same document_path
# appends a second set of chunks alongside the first. Selecting rows by path
# alone would insert the union of both generations, and since each row carries
# its own prepped_at the MAX would then look current — leaving that document
# permanently mixed. So carry the target time and keep only rows that match it
# (the row filter below). The same value is every compare against Lakebase:
# stale, kept and the prep-hole check. All of them are at full precision, so a
# second generation in the same second as the first is still a new one
# .
silver_us: dict[str, int] = {
    r["document_path"]: int(r["prepped_us"])
    for r in doc_times
    if r["prepped_us"] is not None
}

# Each document's newest parse in bronze_doc_parsed, in epoch µs, read here at
# the run's start: the kept split just below needs it, and the prep-hole
# check after the loads uses the same map. bronze_paths is every path bronze
# has a row for, for the bronze-drop check near the end.
parsed_us_by_path: dict[str, int] = {}
bronze_paths: set = set()
bronze_exists = spark.catalog.tableExists(BRONZE_TABLE)
if bronze_exists:
    parsed = (
        spark.table(BRONZE_TABLE)
        .groupBy("document_path")
        .agg(F.max("extracted_at").alias("parsed_at"))
        .select("document_path", F.expr("unix_micros(parsed_at)").alias("parsed_us"))
        .collect()
    )
    parsed_us_by_path = {
        r["document_path"]: int(r["parsed_us"])
        for r in parsed
        if r["parsed_us"] is not None
    }
    bronze_paths = {r["document_path"] for r in parsed}
else:
    print(
        f"{BRONZE_TABLE} does not exist, so there is no prep-hole check, and the "
        "kept / Lakebase-only split is skipped."
    )

# A path whose Lakebase chunks are NEWER than silver's newest generation, or
# that silver has no rows for at all, is kept: no run reloads silver's older
# generation over it, full_refresh included. A refresh that reloaded it first
# and re-prepped after lost the repair whenever the re-prep was off, past
# max_repairs or failed. It stays until
# silver has a newer generation (a later parse, or a full refresh of
# silver_doc_chunks) or a later repair replaces it. Kept paths are two kinds:
#   * kept_repairs: a bronze row or a silver row. Most hold a repair
#     (below), which writes Lakebase only, since silver is a stream this task
#     can't append to. full_refresh re-preps these instead of reloading them
#     (below), and the rules about kept repairs mean these.
#   * lakebase_only: neither, so there is nothing to reload or re-prep them
#     from (on dev, documents loaded before the medallion tables' rows begin).
#     No run reloads, re-preps or deletes them, full_refresh included; they
#     keep their vectors until something re-embeds them.
# With no bronze table there's no split: every kept path is in kept_repairs,
# as before, and lakebase_only is null.
kept = {p for p, us in loaded_us.items() if us > silver_us.get(p, -1)}
lakebase_only = None
kept_repairs = sorted(kept)
if bronze_exists:
    lakebase_only = sorted(
        p for p in kept if p not in parsed_us_by_path and p not in silver_us
    )
    kept_repairs = sorted(kept.difference(lakebase_only))
kept_beside_silver = [p for p in kept_repairs if p in silver_us]
# Stale is in µs too, like kept: in seconds, a newer silver
# generation in the same second as a repair was neither, and never loaded.
all_stale = sorted(
    (
        p
        for p, us in silver_us.items()
        if p not in kept and (full_refresh or loaded_us.get(p, -1) < us)
    ),
    key=_least_recently_written,
)
stale_paths = all_stale[:max_docs]
# Past max_docs, the rest wait for the next run. The task then fails at the end
# (see there), so a job SUCCESS still means every document is indexed.
left_over = len(all_stale) - len(stale_paths)

print(
    f"{len(stale_paths)} document(s) need (re)loading"
    + (f"; {left_over} more past max_docs={max_docs} wait." if left_over else ".")
)
if kept_repairs:
    print(
        f"{len(kept_repairs)} document(s) hold chunks newer than silver's "
        f"({len(kept_beside_silver)} beside an older silver generation), so no run "
        "reloads them from silver"
        + ("; this full refresh re-preps them, after the holes" if full_refresh else "")
        + f": {_first(kept_repairs)}"
    )
if lakebase_only:
    print(
        f"{len(lakebase_only)} document(s) are in Lakebase only, with no silver or "
        "bronze row, so no run reloads, re-preps or deletes them; they keep their "
        f"vectors until re-embedded (AGENTS.md): {_first(lakebase_only)}"
    )

# COMMAND ----------

insert_sql = """
    INSERT INTO public.document_chunks
        (document_path, chunk_id, document_id, document_name, user_email,
         chunk_position, chunk_to_retrieve, chunk_to_embed, embedding,
         page_id, image_uri, embedding_model, prepped_at, updated_at)
    VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s::vector, %s, %s, %s, %s, NOW())
    ON CONFLICT (document_path, chunk_id) DO UPDATE SET
        document_id       = EXCLUDED.document_id,
        document_name     = EXCLUDED.document_name,
        user_email        = EXCLUDED.user_email,
        chunk_position    = EXCLUDED.chunk_position,
        chunk_to_retrieve = EXCLUDED.chunk_to_retrieve,
        chunk_to_embed    = EXCLUDED.chunk_to_embed,
        embedding         = EXCLUDED.embedding,
        page_id           = EXCLUDED.page_id,
        image_uri         = EXCLUDED.image_uri,
        embedding_model   = EXCLUDED.embedding_model,
        prepped_at        = EXCLUDED.prepped_at,
        updated_at        = NOW()
"""

# document_id links a chunk to the reviewer app's own row so the UI can deep-link,
# so the reviewer pane can deep-link a cited chunk.
doc_ids: dict[str, str] = {}
with conn.cursor() as cur:
    cur.execute("SELECT file_path, id FROM public.medical_documents")
    doc_ids = {r[0]: r[1] for r in cur.fetchall()}

documents_written = 0
chunks_written = 0
documents_skipped = 0


def _replace_document(path, chunk_rows, prepped_at=None):
    """Embed one document's chunks and replace its chunk SET in Lakebase.

    Returns (chunks committed, None), or (0, why not) with nothing written.
    prepped_at None keeps each row's own (silver's); the prep-hole repair
    below passes the time it re-prepped the document.
    """
    texts = [(r["chunk_to_embed"] or "") for r in chunk_rows]
    vectors: list[list[float]] = []
    for start in range(0, len(texts), batch_size):
        vectors.extend(embed_texts(texts[start : start + batch_size]))

    if any(_is_zero_vector(v) for v in vectors):
        # Leave the document unloaded so the next run retries it, rather
        # than committing a document whose prep time says it is current.
        return 0, "embedding failed for at least one chunk"

    try:
        with conn.cursor() as cur:
            # Replace the SET: a re-parse renumbers chunk_ids, so deleting
            # first is what prevents orphans. The ON CONFLICT above is a
            # belt-and-braces guard for duplicate chunk_ids within one prep.
            cur.execute(
                "DELETE FROM public.document_chunks WHERE document_path = %s",
                (path,),
            )
            for r, text, vec in zip(chunk_rows, texts, vectors):
                cur.execute(
                    insert_sql,
                    (
                        path,
                        r["chunk_id"],
                        doc_ids.get(path),
                        r["document_name"],
                        r["user_email"],
                        r["chunk_position"],
                        r["chunk_to_retrieve"],
                        text,
                        _pgvector_literal(vec),
                        r["page_id"],
                        r["image_uri"],
                        EMBEDDING_MODEL,
                        prepped_at or _aware(r["prepped_at"]),
                    ),
                )
        conn.commit()
    except Exception as e:
        conn.rollback()
        return 0, f"write failed: {e}"
    return len(chunk_rows), None


# Pull chunks a slice of documents at a time so the IN list and the driver-side
# collect both stay bounded on a large backlog.
DOC_SLICE = 50

for slice_start in range(0, len(stale_paths), DOC_SLICE):
    batch_paths = stale_paths[slice_start : slice_start + DOC_SLICE]
    rows = (
        src.filter(F.col("document_path").isin(batch_paths))
        .withColumn("prepped_us", F.expr("unix_micros(prepped_at)"))
        .collect()
    )

    # Keep only the generation we intend to load (see silver_us above): Spark's
    # own unix_micros on each row, the function silver_us took the max of, so
    # the row filter and the stale check agree to the µs.
    by_doc: dict[str, list] = {}
    dropped_old = 0
    for r in rows:
        path = r["document_path"]
        us = r["prepped_us"]
        if us is None or int(us) != silver_us.get(path):
            dropped_old += 1
            continue
        by_doc.setdefault(path, []).append(r)
    if dropped_old:
        print(f"  skipped {dropped_old} chunk row(s) from superseded prep generations")

    for path, chunk_rows in by_doc.items():
        written, why = _replace_document(path, chunk_rows)
        if why is None:
            documents_written += 1
            chunks_written += written
            # What Lakebase holds now, for the prep-hole check below. Never
            # older than before: a path holding a newer repair is never
            # reloaded (kept_repairs above).
            loaded_us[path] = silver_us.get(path, loaded_us.get(path, -1))
        else:
            print(f"  SKIP {path}: {why}")
            documents_skipped += 1

    print(f"  {documents_written}/{len(stale_paths)} document(s) loaded")

# COMMAND ----------

# Prep holes: documents bronze_doc_parsed parsed that have no chunk row.
# The candidates above come from silver_doc_chunks, so they can't see one, and
# a hole doesn't fail the pipeline update: ai_prep_search returned null or
# empty contents and silver's explode dropped the document without a trace,
# or the refresh task failed before prep (this task runs on ALL_DONE). A path
# is a hole when its newest parse (max extracted_at) is newer than its newest
# chunk row, in silver_doc_chunks OR in Lakebase: the repair below writes
# Lakebase only, since silver is a stream this task can't append to. The
# compare is in epoch microseconds, at full precision: a
# parse at .900 after a prep at .100 of the same second is a hole.
#
# The repair: up to max_repairs holes per run, newest parse first so a
# hole this run made goes first, are re-prepped HERE with the pipeline's own
# call (pipelines/silver/silver_doc_chunks.sql; scripts/tests pin the shared
# text) on each one's newest bronze row, then embedded and loaded like any
# other document, at prepped_at = the parse it covers + 1 µs (a
# full refresh's kept targets keep the repair time; see the stamp below). A
# repaired hole leaves the standing count. One whose re-prep fails
# again (no chunks again, the query failed, an embed or a write failed) stays
# standing and named with its reason, and every run tries it again; this
# task's own retries (max_retries 2, 120 s apart) are the first two of those.
# parsed_content is read only by that query, for at most max_repairs paths,
# and stays in Spark; only the chunks come back.
#
# A NEW hole, one this run's refresh parsed (its newest extracted_at is at or
# after this run's start less NEW_HOLE_WINDOW_MS), fails the task at the end
# if its repair failed. An older one never fails a run, or every later run
# would turn red; instead every run, green or red, prints and exits with the
# STANDING count and the first SHOWN paths. A run queued behind can cover the
# same parse too.
#
# When the re-prep itself can't run here (its reason says so), the fallback is
# the retry: full-refresh silver_doc_chunks ALONE, then
# run this job: `databricks pipelines start-update <documents pipeline id>
# --full-refresh-selection silver_doc_chunks`. That re-runs ai_prep_search
# (Beta) on every bronze row and resets every prepped_at, so the loads that
# follow re-embed every document, max_docs per run. Nothing else in the
# pipeline reads silver_doc_chunks, so gold is untouched. Any hole it opens in
# an old document is re-prepped by the runs after it, like any other.
NEW_HOLE_WINDOW_MS = 120_000

# The body of pipelines/silver/silver_doc_chunks.sql (prepped, typed, the
# explode and its filter) over each hole's newest bronze row, instead of
# STREAM(bronze_doc_parsed). Keep the shared parts identical:
# scripts/tests/test_load_chunks_exit.py compares them.
REPREP_SQL = """
WITH newest AS (
  SELECT document_path, document_name, user_email, parsed_content
  FROM {bronze}
  WHERE document_path IN ({paths})
  QUALIFY row_number() OVER (PARTITION BY document_path ORDER BY extracted_at DESC) = 1
),
prepped AS (
  SELECT
    document_path,
    document_name,
    user_email,
    ai_prep_search(parsed_content, map('version', '2.0')) AS prep
  FROM newest
  WHERE parsed_content IS NOT NULL
),
typed AS (
  SELECT
    document_path,
    document_name,
    user_email,
    from_json(
      to_json(prep:document:contents),
      'ARRAY<STRUCT<chunk_id: STRING, chunk_position: INT, chunk_to_retrieve: STRING, chunk_to_embed: STRING, pages: ARRAY<STRUCT<page_id: INT, image_uri: STRING>>>>'
    ) AS contents
  FROM prepped
)
SELECT
  chunk.chunk_id,
  chunk.chunk_position,
  chunk.chunk_to_embed,
  chunk.chunk_to_retrieve,
  chunk.pages[0].page_id AS page_id,
  chunk.pages[0].image_uri AS image_uri,
  document_path,
  document_name,
  user_email
FROM typed
LATERAL VIEW explode(contents) c AS chunk
WHERE chunk.chunk_to_embed IS NOT NULL
  AND length(trim(chunk.chunk_to_embed)) > 0
"""


# Blank parses. A document whose newest parse has
# no text has nothing for ai_prep_search to chunk, so re-prepping it can only
# fail again. A blank-page upload once failed its run and both
# retries, then took a max_repairs slot every run. So a hole whose newest parse
# is blank isn't a hole: it's counted and named in blank_parses, never
# re-prepped, and never fails a run. The rule fails closed: "blank" ONLY when
# parsed_content's document.elements is a JSON array (the shape
# silver_extract_identifiers.sql reads) and it is empty or every element's
# content (and description, if any) is blank. A NULL parse, a missing key, any
# other shape, an element with no content field, or a failed check leaves the
# document a hole, on the normal path. It reads the newest parse of hole paths
# only (usually none), the same row the re-prep would read, in Spark; only one
# length per element comes back. Both queries rank EVERY generation of a path,
# NULL ones too, and only then look at the newest one's content: a NULL newest
# parse is a hole even when an older one was blank, and isn't re-prepped from
# an older one either (it finds no chunks, so it stays standing, and a new one
# fails its run). bronze_doc_parsed drops NULL parses today
# (has_parsed_content), so this holds without relying on that.
BLANK_SQL = """
WITH newest AS (
  SELECT document_path, parsed_content:document:elements AS elements
  FROM {bronze}
  WHERE document_path IN ({paths})
  QUALIFY row_number() OVER (PARTITION BY document_path ORDER BY extracted_at DESC) = 1
)
SELECT
  document_path,
  CASE WHEN left(to_json(elements), 1) = '[' THEN
    transform(
      from_json(
        to_json(elements),
        'ARRAY<STRUCT<content: STRING, description: STRING>>'
      ),
      e -> length(trim(e.content)) + coalesce(length(trim(e.description)), 0)
    )
  END AS content_lengths
FROM newest
"""
# Hole paths per blank-check query, so the IN list stays bounded.
BLANK_SLICE = 200


def _is_blank(content_lengths) -> bool:
    """True only for a parse BLANK_SQL read as an array of blank elements.

    None (a NULL newest parse, not an array, no elements key, no row) and an
    element whose length is None (no content field, or not an object) are not
    blank: fail closed.
    """
    if not isinstance(content_lengths, (list, tuple)):
        return False
    return all(n is not None and int(n) == 0 for n in content_lengths)


def _first_why(paths: list, why: dict) -> str:
    return _first(
        [f"{p} ({why.get(p, 'not re-prepped: past max_repairs')})" for p in paths]
    )


# (path, newest parse in epoch µs), newest parse first. Against what Lakebase
# holds now, after this run's loads.
holes: list = sorted(
    (
        (path, parsed_us)
        for path, parsed_us in parsed_us_by_path.items()
        if max(silver_us.get(path, -1), loaded_us.get(path, -1)) < parsed_us
    ),
    key=lambda h: (-h[1], h[0]),
)

# null when there was no check (no bronze table, or the check failed).
blank_parses = [] if bronze_exists else None
if holes:
    hole_order = [path for path, _ in holes]
    blank: set = set()
    try:
        for start in range(0, len(hole_order), BLANK_SLICE):
            some = hole_order[start : start + BLANK_SLICE]
            rows = spark.sql(
                BLANK_SQL.format(
                    bronze=BRONZE_TABLE,
                    paths=", ".join(f":p{i}" for i in range(len(some))),
                ),
                args={f"p{i}": path for i, path in enumerate(some)},
            ).collect()
            blank |= {
                r["document_path"] for r in rows if _is_blank(r["content_lengths"])
            }
    except Exception as e:  # noqa: BLE001 - every hole stays a hole
        blank_parses = None
        why = f"{type(e).__name__}: {e}"[:300]
        print(
            f"  WARNING: the blank-parse check failed ({why}), so every hole "
            "stays a hole this run."
        )
    else:
        blank_parses = [path for path in hole_order if path in blank]
        holes = [h for h in holes if h[0] not in blank]
blank_set = set(blank_parses or ())

# full_refresh and kept_repairs above: silver can't
# reload them, so the refresh re-preps each one here from its newest parse,
# which re-embeds it too. They share max_repairs with the holes, after them: a
# hole has no chunks at all, a kept path is already served. So full_refresh
# brings an EMBEDDING_MODEL change to the kept repairs only within max_repairs.
# Past it, the rest are named in refresh_kept and deferred, least recently
# written first (_least_recently_written), so a repeated full refresh takes
# the next ones and gets through them all; one run does them all only with
# max_repairs >= standing holes + kept_repairs. A kept path's rows
# stay until its new chunks are embedded (_replace_document writes in one
# transaction), so one past max_repairs, with no bronze row to re-prep from, or
# whose re-prep fails keeps its rows and is named in its own count
# (refresh_kept), never as a prep hole. A kept path that is also a hole (parsed
# after its repair) is re-prepped as a hole, and one whose newest parse is
# blank isn't re-prepped at all (it's in blank_parses). lakebase_only paths
# aren't refresh targets and aren't named here: there's nothing to re-prep
# them from.
hole_set = {path for path, _ in holes}
refresh_targets: list = []
refresh_kept: dict[str, str] = {}
if full_refresh:
    for path in kept_repairs:
        if path in hole_set or path in blank_set:
            continue
        if path in parsed_us_by_path:
            refresh_targets.append((path, parsed_us_by_path[path]))
        else:
            refresh_kept[path] = "no bronze row to re-prep from"
    refresh_targets.sort(key=lambda h: _least_recently_written(h[0]))

holes_to_repair = holes[:max_repairs]
refresh_to_reprep = refresh_targets[: max_repairs - len(holes_to_repair)]
for path, _ in refresh_targets[len(refresh_to_reprep) :]:
    refresh_kept[path] = "not re-prepped: past max_repairs"
refreshing = {path for path, _ in refresh_to_reprep}
to_repair = holes_to_repair + refresh_to_reprep

repaired: list = []
repair_failed: dict[str, str] = {}
refreshed: list = []
if to_repair:
    # Named parameter markers, one per path: no path is pasted into the SQL.
    markers = ", ".join(f":p{i}" for i in range(len(to_repair)))
    args = {f"p{i}": path for i, (path, _) in enumerate(to_repair)}
    try:
        reprepped = spark.sql(
            REPREP_SQL.format(bronze=BRONZE_TABLE, paths=markers), args=args
        ).collect()
        query_failed = None
    except Exception as e:  # noqa: BLE001 - every path it covered stays named
        query_failed = f"re-prep query failed: {type(e).__name__}: {e}"[:300]
        reprepped = []
    by_hole: dict[str, list] = {}
    for r in reprepped:
        by_hole.setdefault(r["document_path"], []).append(r)
    repaired_at_us = _now_us()
    for path, parsed_us in to_repair:
        refresh = path in refreshing
        failed = refresh_kept if refresh else repair_failed
        if query_failed:
            failed[path] = query_failed
            continue
        chunk_rows = by_hole.get(path)
        if not chunk_rows:
            failed[path] = "ai_prep_search returned no chunks" + (
                "" if refresh else " again"
            )
            continue
        # A hole (silver and Lakebase both older than its newest parse) is
        # stamped at that parse + 1 µs, from the run-start bronze map:
        # in the pipeline's clock, like silver's own prepped_at. The
        # next run sees the row as newer than that parse, and a parse that
        # landed after the map was read (during the query, which reads each
        # path's newest row) as newer than the row: a hole again, never a
        # kept path hiding it, as the wall clock after the query did. A hole
        # has silver older than its parse, so silver can't overtake the stamp.
        # A full refresh's kept target isn't a hole: silver may be newer than
        # its parse, so parse + 1 µs could fall below silver
        # and the next run would reload silver over the repair. It keeps
        # max(now, parse + 1 µs), and its own stamp race stays (lineage).
        if refresh:
            prepped_at = _utc_from_us(max(repaired_at_us, parsed_us + 1))
        else:
            prepped_at = _utc_from_us(parsed_us + 1)
        written, why = _replace_document(path, chunk_rows, prepped_at)
        if why is None:
            (refreshed if refresh else repaired).append(path)
            chunks_written += written
        else:
            failed[path] = why

repaired_set = set(repaired)
standing_holes = [(p, us) for p, us in holes if p not in repaired_set]
hole_paths = [path for path, _ in standing_holes]

# The new-hole check, on the holes the repair left. None = skipped, never 0.
new_holes = None
skipped_because = None
if not bronze_exists:
    skipped_because = "no bronze table"
elif run_started_ms is None:
    skipped_because = "run_started_ms is blank"
    print(
        "  WARNING: run_started_ms is blank (an interactive run?), so no hole "
        "fails this run. The standing count below still counts them all."
    )
else:
    cutoff_us = (run_started_ms - NEW_HOLE_WINDOW_MS) * 1000
    new_holes = [path for path, parsed_us in standing_holes if parsed_us >= cutoff_us]

if holes:
    print(
        f"Prep holes found: {len(holes)}; re-prepped and loaded: {len(repaired)}; "
        f"failed again: {len(repair_failed)}; "
        f"past max_repairs={max_repairs}: {len(holes) - len(holes_to_repair)}."
    )
if repaired:
    print(f"  re-prepped: {_first(repaired)}")
if repair_failed:
    print(f"  failed again: {_first_why(list(repair_failed), repair_failed)}")
# Least recently written first: the ones the next full refresh takes first.
refresh_kept_order = sorted(refresh_kept, key=_least_recently_written)
if full_refresh and (refreshed or refresh_kept):
    print(
        "Full refresh of the documents holding chunks newer than silver's: "
        f"{len(refreshed)} re-prepped and re-embedded, {len(refresh_kept)} kept "
        "as they are (their rows unchanged)."
    )
    if refreshed:
        print(f"  re-prepped: {_first(refreshed)}")
    if refresh_kept:
        print(f"  kept: {_first_why(refresh_kept_order, refresh_kept)}")
if blank_parses:
    print(
        f"Blank parses (the newest parse has no text, so there is nothing to "
        f"prep; not prep holes, never re-prepped, never fail a run): "
        f"{len(blank_parses)}: {_first(blank_parses)}"
    )
print(
    f"Prep holes (parsed, no chunk row): {len(standing_holes)} standing, "
    + (
        f"{len(new_holes)} new in this run."
        if new_holes is not None
        else f"new-hole check skipped ({skipped_because})."
    )
)
if standing_holes:
    print(f"  standing: {_first(hole_paths)}")
if new_holes:
    print(f"  new: {_first(new_holes)}")

# COMMAND ----------

# Bronze drops: files in documents_input that have no
# bronze_doc_parsed row. Bronze drops an empty file (has_content) and a NULL
# ai_parse_document result (has_parsed_content) without a row, and its
# read_files never reads a name outside its glob. None of them is a prep hole,
# since the hole check walks bronze rows only, so before this nothing counted
# or named them. Here every file under documents_input (subfolders included,
# as read_files recurses) is matched to bronze's paths, and each one with no
# bronze row is counted and named with its likely reason. Report only: it
# never fails a run, since a drop is permanent (Auto Loader's checkpoint has
# the file as done, so only a new file or a pipeline full refresh reads it
# again), and it never writes anything.
#
# The match: bronze's document_path is read_files' path, the "dbfs:" form of
# the Files API path (routes/documents.py joins on the same form). A bronze
# path counts as itself and percent-decoded, without "dbfs:", so a name with a
# space, %, or a non-ASCII character matches its listed name whether bronze
# holds it raw or URI-encoded. The miss that leaves: two listed files whose
# names differ only by an encoding (say "a b.pdf" and "a%20b.pdf"), where bronze
# has only the second, raw; the first then isn't named. A missed drop, never a
# false one.
#
# Not judged: a file with no bronze row modified at or after this run's start
# less NEW_HOLE_WINDOW_MS, since the refresh may have listed the volume before
# it landed (the next run judges it), and every file when this run's refresh
# didn't succeed (this task runs on ALL_DONE), or with no bronze table, a blank
# run start or a blank documents_input. Those skip the check and say why; the
# counts are then null, never 0. The cost is one Files API call per directory
# per 1000 entries, plus a set lookup per file.
#
# bronze_doc_parsed.sql's pathGlobFilter, '*.{[pP][dD][fF],[pP][nN][gG],
# [jJ][pP][gG],[jJ][pP][eE][gG]}', is matched against the file name
# case-sensitively (Hadoop's GlobFilter), so it spells each letter as a class:
# these suffixes in any case are read, "scan.Pdf" too. Hence the
# lowercased test below. scripts/tests keeps the glob, this and the poll equal.
BRONZE_SUFFIXES = (".pdf", ".png", ".jpg", ".jpeg")


def _bronze_keys(paths) -> set:
    """Bronze's paths as the Files API lists them: without "dbfs:", raw or decoded."""
    keys = set()
    for path in paths:
        bare = path[len("dbfs:") :] if path.startswith("dbfs:") else path
        keys.add(bare)
        keys.add(unquote(bare))
    return keys


def _list_input(directory: str) -> list:
    """Every file under `directory`, subfolders included: (path, bytes, mtime ms).

    The SDK reads each directory's pages to the end (next_page_token).
    """
    files = []
    todo = [directory.rstrip("/") or "/"]
    while todo:
        here = todo.pop()
        for entry in w.files.list_directory_contents(here):
            path = entry.path or posixpath.join(here, entry.name or "")
            if entry.is_directory:
                todo.append(path)
            else:
                files.append((path, entry.file_size, entry.last_modified))
    return files


def _drop_reason(path: str, size) -> str:
    if not posixpath.basename(path).lower().endswith(BRONZE_SUFFIXES):
        return "name outside bronze's glob, never read"
    if size == 0:
        return "empty file (has_content)"
    return "not empty: a NULL parse (has_parsed_content), or never read"


input_files = None
input_too_new = None
# (path, mtime ms, reason), newest first; None when the check didn't run.
bronze_drops = None
drop_check_skipped = None
if not bronze_exists:
    drop_check_skipped = "no bronze table"
elif not documents_input:
    drop_check_skipped = "documents_input is blank"
elif run_started_ms is None:
    drop_check_skipped = "run_started_ms is blank"
elif refresh_result.lower() != "success":
    drop_check_skipped = (
        f"this run's refresh task result is {refresh_result or 'blank'}, not "
        "success, so files it didn't reach aren't drops"
    )
else:
    try:
        listed = _list_input(documents_input)
    except Exception as e:  # noqa: BLE001 - report only, never fail the run
        drop_check_skipped = (
            f"listing {documents_input} failed: {type(e).__name__}: {e}"[:300]
        )
        print(f"  WARNING: the bronze-drop check is skipped: {drop_check_skipped}")
    else:
        in_bronze = _bronze_keys(bronze_paths)
        judged_before_ms = run_started_ms - NEW_HOLE_WINDOW_MS
        input_files = len(listed)
        input_too_new = 0
        bronze_drops = []
        for path, size, mtime in listed:
            if path in in_bronze:
                continue
            if mtime is None or mtime >= judged_before_ms:
                input_too_new += 1
                continue
            bronze_drops.append((path, mtime, _drop_reason(path, size)))
        bronze_drops.sort(key=lambda d: (-d[1], d[0]))

if bronze_drops is None:
    print(f"Bronze-drop check skipped ({drop_check_skipped}).")
else:
    print(
        f"Files in documents_input with no bronze row (bronze dropped them or "
        f"never read them; report only, never fail a run): {len(bronze_drops)} "
        f"of {input_files} listed"
        + (
            f"; {input_too_new} newer than this run's start less 120 s wait for "
            "the next run"
            if input_too_new
            else ""
        )
        + "."
    )
    if bronze_drops:
        print(
            "  no bronze row, newest first: "
            + _first([f"{path} ({why})" for path, _, why in bronze_drops])
        )

# COMMAND ----------

# Backfill document_id for any chunk whose medical_documents row did not exist
# when it was loaded. A bulk/external drop is parsed as soon as it lands, which
# can precede the reviewer app registering the document — and since prepped_at
# never changes again, the anti-join would leave that link null forever, breaking
# the deep-link the search tools' citations rely on. Idempotent and cheap.
with conn.cursor() as cur:
    cur.execute("""
        UPDATE public.document_chunks c
        SET document_id = d.id, updated_at = NOW()
        FROM public.medical_documents d
        WHERE c.document_id IS NULL AND d.file_path = c.document_path
        """)
    backfilled = cur.rowcount
conn.commit()
if backfilled:
    print(f"Backfilled document_id on {backfilled} previously-unlinked chunk(s).")

# Rebuild the Lakebase Search BM25 index when this run actually added chunks.
#
# THIS IS LOAD-BEARING, not an optimization. lakebase_bm25 computes its corpus
# statistics (term frequency, document length, IDF) at BUILD time, NOT
# incrementally, and the documented order is to create the index AFTER inserting
# data. Migration 000035 necessarily runs at reviewer-app boot, before any chunk
# exists, so that index starts with statistics over an empty corpus. This REINDEX
# is what makes the first load correct and every later load current — without it
# BM25 ranks against nothing and keyword relevance is silently wrong. (The docs
# suggest a nightly reindex at moderate write volumes; per-load is strictly
# fresher and cheap at this corpus size.)
#
# lakebase_ann needs no equivalent: it reflects inserts immediately.
#
# Skipped entirely when Lakebase Search is not enabled on the project (000035
# then created no BM25 index and the agent stays on Postgres FTS).
BM25_INDEX = "idx_document_chunks_bm25"
with conn.cursor() as cur:
    cur.execute(
        "SELECT 1 FROM pg_class WHERE relname = %s AND relkind = 'i'", (BM25_INDEX,)
    )
    has_bm25 = cur.fetchone() is not None
conn.commit()

if has_bm25 and chunks_written:
    # CONCURRENTLY so the rebuild does not take an ACCESS EXCLUSIVE lock on an
    # index the agent is reading live; it cannot run inside a transaction block.
    #
    # Whether lakebase_bm25 (a custom index access method) supports the
    # CONCURRENTLY option is NOT documented anywhere. So fall back to a plain
    # REINDEX rather than giving up: this rebuild is what makes BM25 ranking
    # correct at all, so skipping it silently is much worse than a brief lock on
    # one index of a demo-sized table.
    conn.autocommit = True
    try:
        with conn.cursor() as cur:
            cur.execute(f"REINDEX INDEX CONCURRENTLY public.{BM25_INDEX}")
        print(f"Rebuilt {BM25_INDEX} concurrently (BM25 stats are build-time only).")
    except Exception as e:
        print(f"  CONCURRENTLY reindex failed ({e}); retrying as a plain REINDEX")
        try:
            with conn.cursor() as cur:
                cur.execute(f"REINDEX INDEX public.{BM25_INDEX}")
            print(f"Rebuilt {BM25_INDEX} (plain REINDEX, brief lock).")
        except Exception as e2:
            # Only now give up. Stale statistics degrade ranking; they do not
            # corrupt results, and the next load retries. Never fail the load.
            print(f"  WARNING: BM25 reindex failed, ranking may be stale: {e2}")
    finally:
        conn.autocommit = False
elif not has_bm25:
    print("Lakebase Search BM25 index absent — agent uses Postgres FTS. No reindex.")

conn.close()
print(
    f"\nDone. Loaded {chunks_written} chunk(s) across {documents_written} "
    f"document(s) and {len(repaired)} re-prepped hole(s)"
    + (f" and {len(refreshed)} re-prepped by the full refresh" if refreshed else "")
    + f" into public.document_chunks; {documents_skipped} skipped, {left_over} "
    "left past max_docs."
    + (
        f" {len(refresh_kept)} kept as they are by the full refresh."
        if refresh_kept
        else ""
    )
)

# COMMAND ----------

# Fail the task, AFTER every good document above is committed, when this run
# left a document unindexed: an embed or a write failed for one
# (documents_skipped), there were more than max_docs (left_over), or this run
# parsed one that still has no chunk row after its re-prep (a new hole, above).
# A green task used to hide all three, and the reviewer app's ingest poll reads
# a job SUCCESS as "every document parsed and prepped is indexed"
# (reviewer_app/services/ingest_poll.py). Failing gets the task's retries, the
# job's failure email, and a later run, which retries all three by itself.
# Either way the standing holes are in the output. A missing source table stays
# a clean exit (above): nothing was left undone.
#
# The message starts with the counts in a fixed form, because the ingest poll
# reads them back for /health when a run fails (ingest_poll.PREP_HOLES_IN_ERROR;
# a green run's are in the exit JSON below).
counts = (
    f"standing prep holes: {len(standing_holes)}, "
    f"new: {len(new_holes) if new_holes is not None else 'skipped'}, "
    f"repaired: {len(repaired)}"
)
problems = []
if documents_skipped or left_over:
    problems.append(
        f"{documents_skipped} document(s) skipped and {left_over} past "
        f"max_docs={max_docs}; they stay stale and the next run retries them"
    )
if new_holes:
    problems.append(
        f"{len(new_holes)} new prep hole(s), parsed by this run with no chunk "
        "row (ai_prep_search returned nothing, or the refresh task failed "
        f"before prep), whose re-prep here failed too: "
        f"{_first_why(new_holes, repair_failed)}. Every run re-preps up to "
        f"max_repairs={max_repairs} standing holes, newest first; if the "
        "re-prep can't run here at all, full-refresh silver_doc_chunks alone "
        "(pipelines start-update --full-refresh-selection silver_doc_chunks), "
        "which re-preps and re-embeds every document (AGENTS.md)"
    )
if problems:
    raise RuntimeError(
        f"load_chunks left documents unindexed ({counts}): "
        + "; ".join(problems)
        + (f". Standing: {_first(hole_paths)}" if standing_holes else "")
    )

dbutils.notebook.exit(
    json.dumps(
        {
            # Documents loaded from silver. chunks_written also counts the
            # chunks of every re-prep (holes and the full refresh's).
            "documents_written": documents_written,
            "chunks_written": chunks_written,
            "standing_prep_holes": len(standing_holes),
            "standing_prep_holes_first": hole_paths[:SHOWN],
            # null when the check was skipped: 0 would claim a
            # check that never ran.
            "new_prep_holes": None if new_holes is None else len(new_holes),
            "new_hole_check": "skipped" if new_holes is None else "ran",
            "prep_holes_repaired": len(repaired),
            "prep_holes_repair_failed": len(repair_failed),
            # Read at the run's start, before this run's repairs:
            # how many documents hold chunks newer than silver's, and the ones
            # of them beside an older silver generation, by path. The printed
            # line says the same, but a seat that can't read the job's output
            # reads this.
            # kept_repairs has a bronze or a silver row; lakebase_only has
            # neither, and is null with no bronze table (no
            # split: kept_repairs is then every kept path). Their sum is the
            # kept_repairs count that older runs reported.
            "kept_repairs": len(kept_repairs),
            "kept_beside_silver": kept_beside_silver[:SHOWN],
            "lakebase_only": None if lakebase_only is None else len(lakebase_only),
            "lakebase_only_first": (lakebase_only or [])[:SHOWN],
            # Holes whose newest parse is blank: not in the prep-hole
            # counts above, never re-prepped. null when there was no check
            # (no bronze table, or the check failed).
            "blank_parses": None if blank_parses is None else len(blank_parses),
            "blank_parses_first": (blank_parses or [])[:SHOWN],
            # The full refresh's own work on the documents holding chunks
            # newer than silver's: null when this wasn't a full refresh.
            # Never part of the prep-hole counts above.
            "full_refresh_reprepped": len(refreshed) if full_refresh else None,
            "full_refresh_kept": len(refresh_kept) if full_refresh else None,
            "full_refresh_kept_first": refresh_kept_order[:SHOWN],
            # Files in documents_input with no bronze row, newest
            # first, by their listed (/Volumes/...) path. input_files counts
            # every file listed; the ones with a bronze row are input_files
            # less bronze_drops less input_files_too_new. All null when the
            # check didn't run; bronze_drop_check then says why. Never a
            # failure.
            "bronze_drop_check": (
                "ran" if bronze_drops is not None else f"skipped: {drop_check_skipped}"
            ),
            "input_files": input_files,
            "input_files_too_new": input_too_new,
            "bronze_drops": None if bronze_drops is None else len(bronze_drops),
            "bronze_drops_first": [path for path, _, _ in (bronze_drops or [])][:SHOWN],
        }
    )
)
