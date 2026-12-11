# Databricks notebook source
# MAGIC %md
# MAGIC # Generate synthetic claims documents
# MAGIC
# MAGIC Writes realistic, entirely fictional referrals, prior-authorization requests,
# MAGIC denial notices, explanations of benefits, lab reports and progress notes as
# MAGIC PDFs into the documents input volume, where the LakeRCM pipeline reads
# MAGIC them.
# MAGIC
# MAGIC * **Facts come from code** (`docgen.py`): people, clinics and addresses from
# MAGIC   Faker, NPIs that fail the NPI check digit, payers from the fictional payer
# MAGIC   list, and codes from the same reference sets the pipeline validates against.
# MAGIC   About a third of documents carry a deliberate problem (a non-billable or
# MAGIC   malformed code, or a missing member ID) so they land in the review queue.
# MAGIC * **The narrative comes from Claude Opus 5.5** on the Foundation Model APIs. A
# MAGIC   reply that isn't well-formed JSON, or that names a real insurer, is rejected
# MAGIC   and retried.
# MAGIC * **Ground truth is kept.** Each document gets a row in the manifest table, so
# MAGIC   extraction and classification can be scored against what was generated.
# MAGIC
# MAGIC Run it from the `lakercm-generate-synthetic-documents` job, or here with the
# MAGIC widgets below.

# COMMAND ----------

# MAGIC %pip install -q -r ./requirements.txt
# MAGIC dbutils.library.restartPython()

# COMMAND ----------

# ruff: noqa: F821  # `dbutils`, `spark` and `display` come from the Databricks runtime
import collections
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

for _name, _default, _label in (
    ("catalog", "", "Catalog"),
    ("schema", "lakercm", "Schema"),
    ("count", "20", "Documents to generate"),
    (
        "review_share",
        "",
        "Share with a deliberate problem, 0-1 (blank: the generator's default)",
    ),
    ("model_endpoint", "databricks-claude-opus-5-5", "Model serving endpoint"),
    ("output_path", "", "Output folder (blank: the documents input volume)"),
    (
        "manifest_table",
        "",
        "Manifest table (blank: <catalog>.<schema>.synthetic_document_manifest)",
    ),
    ("pipeline_id", "", "Ignored: the job's ingest task runs the pipeline"),
    (
        "cap",
        "",
        "Stop at this many synthetic documents in all (blank: no cap)",
    ),
    (
        "archive_path",
        "",
        "Archive volume the cap also counts (blank: <catalog>.<schema> documents_archive)",
    ),
    ("seed", "", "Seed (blank: a new batch)"),
    ("workers", "4", "Parallel model calls"),
    ("flush_every", "100", "Append the manifest every N documents"),
):
    dbutils.widgets.text(_name, _default, _label)


def arg(name: str) -> str:
    return dbutils.widgets.get(name).strip()


catalog, schema = arg("catalog"), arg("schema")
if not catalog or not schema:
    raise ValueError("Set the catalog and schema widgets.")
count = int(arg("count") or 20)
model = arg("model_endpoint") or "databricks-claude-opus-5-5"
output_path = arg("output_path") or f"/Volumes/{catalog}/{schema}/documents_input/"
manifest_table = (
    arg("manifest_table") or f"{catalog}.{schema}.synthetic_document_manifest"
)
pipeline_id = arg("pipeline_id")
archive_path = arg("archive_path") or f"/Volumes/{catalog}/{schema}/documents_archive/"
seed = int(arg("seed") or time.time())
workers = max(1, int(arg("workers") or 4))
flush_every = max(1, int(arg("flush_every") or 100))

# The notebook runs from synthetic_data/; docgen imports the reference content
# from scripts/.
here = os.getcwd()
for _path in (here, os.path.abspath(os.path.join(here, "..", "scripts"))):
    if _path not in sys.path:
        sys.path.insert(0, _path)

import corpus  # noqa: E402
import docgen  # noqa: E402

cap = corpus.parse_cap(arg("cap"))

if pipeline_id:
    # Accepted so an old caller's parameters still parse, and ignored: the
    # notebook never starts the pipeline alone. The job's `ingest` task runs the
    # whole lakercm-documents-refresh (pipeline, analytics, chunks), and the
    # Lakebase copy is CONTINUOUS, so there is nothing to refresh by hand either.
    print(
        f"pipeline_id {pipeline_id} is ignored: run the job, whose ingest task "
        "runs lakercm-documents-refresh."
    )

# Blank means the generator's own default (docgen.DEFAULT_REVIEW_SHARE), so the
# scheduled job keeps the good-to-bad mix without copying the number. The e2e
# passes its own share on purpose.
review_share = (
    float(arg("review_share")) if arg("review_share") else docgen.DEFAULT_REVIEW_SHARE
)

print(
    f"Generating {count} documents with {model} (seed {seed}, review_share "
    f"{review_share}) into {output_path}"
)

# COMMAND ----------

from databricks.sdk import WorkspaceClient  # noqa: E402

w = WorkspaceClient()


def _count_existing() -> int:
    """Synthetic documents ever written: manifest (archived rows included),
    input volume and archive volume, by file name (see corpus.py).

    The manifest's path columns are whichever of file_path and document_path it
    has (a manifest created empty by create_semantic_layer has no file_path).
    A manifest that exists but can't be read raises here: no try, so the run
    fails closed in corpus.plan.
    """
    manifest_paths = []
    if spark.catalog.tableExists(manifest_table):
        manifest = spark.table(manifest_table)
        columns = corpus.manifest_path_columns(manifest.columns)
        manifest_paths = corpus.manifest_paths(
            manifest.select(*columns).collect(), columns
        )
    return corpus.existing_count(
        manifest_paths,
        corpus.listed(os.listdir, output_path),
        corpus.listed(os.listdir, archive_path),
    )


# Before any scenario is built, so a trimmed run is still a normal draw of its
# size. Fails closed: an error counting raises here, before anything is written.
allowed, existing = corpus.plan(count, cap, _count_existing)
if cap is not None:
    print(
        f"Cap {cap}: {existing} synthetic documents exist (manifest, input and "
        f"archive); this run may write {allowed} of {count}."
    )
dbutils.jobs.taskValues.set(key="cap", value=cap)
dbutils.jobs.taskValues.set(key="existing", value=existing)
dbutils.jobs.taskValues.set(key="cap_reached", value=not allowed)
if not allowed:
    # A visible no-op, not a failure: the run succeeds and says why. The ingest
    # task after this one still runs, and picks up anything already waiting.
    dbutils.jobs.taskValues.set(key="generated", value=0)
    dbutils.notebook.exit(f"cap reached: {existing} of {cap}, nothing generated")
count = allowed

scenarios = docgen.build_scenarios(count, seed=seed, review_share=review_share)
os.makedirs(output_path, exist_ok=True)


def make(scenario):
    narrative = docgen.generate_narrative(w, scenario, model=model)
    path = os.path.join(output_path, docgen.file_name(scenario))
    # Render BEFORE opening the file: open() creates it, so a render that raised
    # inside the `with` left an empty PDF on the volume with no manifest row,
    # which the pipeline then parsed and nothing counted.
    pdf = docgen.render_pdf(scenario, narrative)
    with open(path, "wb") as fh:
        fh.write(pdf)
    return docgen.manifest_row(scenario, path, model)


from pyspark.sql.types import StringType, StructField, StructType  # noqa: E402


def _flush(batch):
    """Append a batch of manifest rows to the table.

    The manifest is written INCREMENTALLY, in batches, not once at the end.
    make() writes each PDF to the volume before its row is returned, so a run
    that is cut short (the job timeout is a hard SIGKILL that no finally-block
    survives) leaves those PDFs on the volume. If the manifest were written only
    at the end, every one of them would be an untracked orphan — exactly what a
    2000-count run produced, and what verify_corpus_integrity then flags.
    Flushing per batch bounds the orphans to at most one unflushed batch instead
    of the whole run, and keeps the manifest consistent with the volume at every
    batch boundary.
    """
    if not batch:
        return
    fields = list(batch[0])
    df = spark.createDataFrame(
        [[r[f] for f in fields] for r in batch],
        StructType([StructField(f, StringType()) for f in fields]),
    )
    df.write.mode("append").option("mergeSchema", "true").saveAsTable(manifest_table)


rows, failures, pending = [], [], []
by_type = collections.Counter()
try:
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(make, s): s for s in scenarios}
        for future in as_completed(futures):
            scenario = futures[future]
            try:
                row = future.result()
                rows.append(row)
                pending.append(row)
                by_type[(row["doc_type"], row["difficulty"])] += 1
                print(f"wrote {docgen.file_name(scenario)} ({scenario.difficulty})")
                if len(pending) >= flush_every:
                    _flush(pending)
                    print(f"  flushed {len(pending)} manifest rows ({len(rows)} total)")
                    pending = []
            except Exception as exc:  # noqa: BLE001 - report every failure, keep going
                failures.append((scenario.doc_id, str(exc)))
                print(f"FAILED {scenario.doc_id}: {exc}")
finally:
    # The remainder, and on an ordinary exception too: every PDF on the volume
    # whose row is still pending gets it. Only a SIGKILL (the job timeout) skips
    # this, which is why the cap also counts the volumes.
    _flush(pending)

dbutils.jobs.taskValues.set(key="generated", value=len(rows))

if not rows:
    raise RuntimeError(f"No documents were generated: {failures[:3]}")

print(
    f"{len(rows)} documents written, {len(failures)} failed; manifest: {manifest_table}"
)
for (doc_type, difficulty), n in sorted(by_type.items()):
    print(f"  {doc_type:26s} {difficulty:7s} {n}")

display(spark.table(manifest_table))
