# Databricks notebook source
# MAGIC %md
# MAGIC # Generate the synthetic EHR (FHIR R4 Bulk Data NDJSON)
# MAGIC
# MAGIC Writes a fictional patient population, and later one day of activity per run,
# MAGIC as FHIR R4 NDJSON into the `ehr_input` volume:
# MAGIC `fhir/<batch_id>/<ResourceType>.ndjson`, one file per resource type.
# MAGIC
# MAGIC * **Facts come from code** (`ehrgen.py`): codes from LakeRCM's closed
# MAGIC   terminology, payers and plans from the claims reference content, NPIs that
# MAGIC   fail the check digit, Faker names and addresses. No model call.
# MAGIC * **The manifest is the ledger.** `synthetic_ehr_manifest` gets one row per
# MAGIC   batch and type (`line_count`, `new_count`); `synthetic_ehr_pathways` gets the
# MAGIC   care-pathway ground truth. Neither is granted to readers.
# MAGIC * **One population, ever.** The first run builds it. Later runs grow it from
# MAGIC   gold's state; until gold exists they write nothing and say so. A
# MAGIC   population written but missing from gold stops the run.
# MAGIC
# MAGIC Run it from the `lakercm-generate-synthetic-documents` job (task
# MAGIC `ehr_generate`), or here with the widgets below. It reads no `count` or
# MAGIC `review_share`: those are the document generator's.

# COMMAND ----------

# MAGIC %pip install -q -r ./requirements.txt
# MAGIC dbutils.library.restartPython()

# COMMAND ----------

# ruff: noqa: F821  # `dbutils` and `spark` come from the Databricks runtime
import datetime as dt
import json
import os
import shutil
import sys
import time

for _name, _default, _label in (
    ("catalog", "", "Catalog"),
    ("schema", "lakercm", "Schema"),
    ("output_path", "", "Landing folder (blank: the ehr_input volume's fhir/)"),
    ("population", "1000", "Population size (the first run only)"),
    ("population_seed", "20261210", "Population seed"),
    ("history_months", "18", "Months of history in the population"),
    ("encounters", "15", "Encounters per increment"),
    ("new_patients", "3", "New patients per increment"),
    ("cap", "", "Stop at this many encounters in all (blank or off: no cap)"),
    ("seed", "", "Increment seed (blank: a new batch)"),
    (
        "manifest_table",
        "",
        "Manifest table (blank: <catalog>.<schema>.synthetic_ehr_manifest)",
    ),
    (
        "pathways_table",
        "",
        "Pathways table (blank: <catalog>.<schema>.synthetic_ehr_pathways)",
    ),
):
    dbutils.widgets.text(_name, _default, _label)


def arg(name: str) -> str:
    return dbutils.widgets.get(name).strip()


catalog, schema = arg("catalog"), arg("schema")
if not catalog or not schema:
    raise ValueError("Set the catalog and schema widgets.")
output_path = arg("output_path") or f"/Volumes/{catalog}/{schema}/ehr_input/fhir/"
manifest_table = arg("manifest_table") or f"{catalog}.{schema}.synthetic_ehr_manifest"
pathways_table = arg("pathways_table") or f"{catalog}.{schema}.synthetic_ehr_pathways"
population = int(arg("population") or 1000)
population_seed = int(arg("population_seed") or 20261210)
history_months = int(arg("history_months") or 18)
encounters = int(arg("encounters") or 15)
new_patients = int(arg("new_patients") or 3)

# The notebook runs from synthetic_data/; the generator imports the reference
# content from scripts/.
here = os.getcwd()
for _path in (here, os.path.abspath(os.path.join(here, "..", "scripts"))):
    if _path not in sys.path:
        sys.path.insert(0, _path)

import ehrgen  # noqa: E402

cap = ehrgen.parse_cap(arg("cap"))
generated_at = dt.datetime.now(dt.timezone.utc).replace(microsecond=0)
run_date = generated_at.astimezone(ehrgen.TZ).date()

# COMMAND ----------

# The ledger, read before anything is built. No try: a manifest that exists but
# can't be read raises here, and the run writes nothing.
MANIFEST_COLUMNS = ("batch_id", "batch_kind", "resource_type", "new_count")
manifest = []
if spark.catalog.tableExists(manifest_table):
    manifest = spark.table(manifest_table).select(*MANIFEST_COLUMNS).collect()


def _batch_folders(path: str) -> list[str]:
    """The batch folders under the landing folder. A missing fhir/ folder in an
    existing volume is a first run; a missing volume is a misconfiguration."""
    if os.path.isdir(path):
        return sorted(os.listdir(path))
    volume = os.path.dirname(path.rstrip("/"))
    if os.path.isdir(volume):
        return []
    raise FileNotFoundError(
        f"the landing volume {volume} doesn't exist: deploy the foundation bundle"
    )


# A batch is complete only once its manifest rows exist: they're appended last.
# Files or pathway rows of a batch the manifest doesn't list are a run that
# stopped part way, and nothing more is generated until someone looks.
pathway_batches = []
if spark.catalog.tableExists(pathways_table):
    pathway_batches = [
        r["batch_id"]
        for r in spark.table(pathways_table).select("batch_id").distinct().collect()
    ]
unrecorded = ehrgen.unrecorded_batch_folders(
    _batch_folders(output_path) + pathway_batches, manifest
)
if unrecorded:
    raise ehrgen.LedgerError(
        f"batches on {output_path} or in {pathways_table} that {manifest_table} "
        f"doesn't list: {', '.join(sorted(set(unrecorded)))}. A run wrote them and "
        "stopped before its manifest append; check them before generating more."
    )

GOLD = {
    name: f"{catalog}.{schema}.gold_ehr_{name}"
    for name in (
        "patients",
        "coverage",
        "conditions",
        "encounters",
        "providers",
        "organizations",
    )
}
# All six or none: some but not all raises (a lost table isn't "not yet").
gold_exists = ehrgen.gold_present(
    {t: spark.catalog.tableExists(t) for t in GOLD.values()}
)
gold_patients = spark.table(GOLD["patients"]).count() if gold_exists else 0
action = ehrgen.next_action(
    manifest, gold_exists=gold_exists, gold_patients=gold_patients
)
existing = ehrgen.encounters_written(manifest)
print(
    f"{len(ehrgen.population_batches(manifest))} population batch(es), {existing} "
    f"encounters written so far; gold EHR tables "
    f"{'present' if gold_exists else 'absent'}: {action}."
)

dbutils.jobs.taskValues.set(key="batch_kind", value=action)
dbutils.jobs.taskValues.set(key="cap", value=cap)
dbutils.jobs.taskValues.set(key="existing_encounters", value=existing)
if action == "wait":
    # A visible no-op, not a failure: the population is on the volume, and the
    # increments need gold's state, which the EHR pipeline's gold layer
    # creates. Nothing is written until then.
    dbutils.jobs.taskValues.set(key="batch_id", value="")
    dbutils.notebook.exit(
        f"population batch {ehrgen.population_batches(manifest)[0]} is written; "
        "increments start once the gold EHR tables exist. Nothing generated."
    )

# COMMAND ----------


def _rows(sql: str) -> list:
    return spark.sql(sql).collect()


if action == "population":
    batch = ehrgen.build_population(
        population,
        seed=population_seed,
        as_of=run_date,
        history_months=history_months,
    )
    requested = batch.counts()["Encounter"]
    allowed, _existing = ehrgen.plan(requested, cap, lambda: existing)
    if allowed < requested:
        dbutils.jobs.taskValues.set(key="batch_id", value="")
        dbutils.notebook.exit(
            f"cap {cap}: the population needs {requested} encounters and "
            f"{max(0, cap - existing)} are left. Nothing generated."
        )
else:
    seed = int(arg("seed") or time.time())
    requested = encounters + new_patients
    allowed, _existing = ehrgen.plan(requested, cap, lambda: existing)
    if not allowed:
        dbutils.jobs.taskValues.set(key="batch_id", value="")
        dbutils.notebook.exit(
            f"cap reached: {existing} of {cap} encounters. Nothing generated."
        )
    g = GOLD
    state = ehrgen.state_from_rows(
        _rows(
            f"SELECT patient_id, birth_date, sex, pcp_provider_id, state FROM {g['patients']}"
        ),
        _rows(
            "SELECT coverage_id, patient_id, payer_id, plan_id, member_id, status, "
            f"start_date, end_date FROM {g['coverage']}"
        ),
        _rows(
            "SELECT condition_id, patient_id, icd10_code, is_chronic, clinical_status "
            f"FROM {g['conditions']}"
        ),
        _rows(
            "SELECT patient_id, count(*) AS encounter_count FROM "
            f"{g['encounters']} WHERE service_date >= date_sub(current_date(), 365) "
            "GROUP BY patient_id"
        ),
        providers=_rows(
            "SELECT provider_id, specialty, service_line, organization_id "
            f"FROM {g['providers']}"
        ),
        organizations=_rows(
            f"SELECT organization_id, facility_type FROM {g['organizations']}"
        ),
        run_date=run_date,
    )
    batch = ehrgen.build_increment(
        state,
        seed=seed,
        run_date=run_date,
        encounters=max(0, allowed - min(new_patients, allowed)),
        new_patients=min(new_patients, allowed),
        population_seed=population_seed,
    )

# COMMAND ----------

batch_id = ehrgen.batch_id_for(generated_at, batch.seed)
folder = os.path.join(output_path, batch_id)
os.makedirs(folder, exist_ok=False)
paths = {}
for rtype, text in ehrgen.to_ndjson(batch).items():
    final = os.path.join(folder, f"{rtype}.ndjson")
    # Written under a .tmp name, then moved: the pipeline's *.ndjson glob never
    # sees a partial file (the same rule as the documents' render-before-open).
    # shutil.move renames, and copies then deletes where the volume can't.
    with open(final + ".tmp", "w", encoding="utf-8") as fh:
        fh.write(text)
    shutil.move(final + ".tmp", final)
    paths[rtype] = final

MANIFEST_SCHEMA = (
    "batch_id STRING, batch_kind STRING, seed BIGINT, population_seed BIGINT, "
    "generator_version STRING, as_of_date DATE, resource_type STRING, "
    "line_count BIGINT, new_count BIGINT, file_path STRING, generated_at TIMESTAMP, "
    "params STRING"
)
PATHWAYS_SCHEMA = (
    "pathway_instance_id STRING, patient_id STRING, episode_id STRING, pathway STRING, "
    "variant STRING, policy_id STRING, gated_encounter_id STRING, evidence STRING, "
    "batch_id STRING"
)


def _append(rows: list[dict], ddl: str, table: str) -> None:
    if not rows:
        return
    columns = [c.strip().split(" ")[0] for c in ddl.split(",")]
    frame = spark.createDataFrame([tuple(r[c] for c in columns) for r in rows], ddl)
    frame.write.mode("append").option("mergeSchema", "true").saveAsTable(table)


manifest_rows = ehrgen.manifest_rows(
    batch, paths, batch_id=batch_id, generated_at=generated_at
)
# The pathways first, the manifest last: the manifest rows mark the batch
# complete. If either append fails, the batch's folder (and any pathway rows)
# has no manifest row, and the next run stops on it instead of reading a
# half-written batch as done.
_append(ehrgen.pathway_rows(batch, batch_id=batch_id), PATHWAYS_SCHEMA, pathways_table)
_append(manifest_rows, MANIFEST_SCHEMA, manifest_table)

counts = {r["resource_type"]: r["line_count"] for r in manifest_rows}
dbutils.jobs.taskValues.set(key="batch_id", value=batch_id)
dbutils.jobs.taskValues.set(key="counts", value=json.dumps(counts, sort_keys=True))
print(f"{batch.kind} batch {batch_id}: {len(paths)} files in {folder}")
for row in manifest_rows:
    print(
        f"  {row['resource_type']:18s} {row['line_count']:7d} lines "
        f"({row['new_count']} new)"
    )
print(f"{len(batch.pathways)} pathway instances; manifest: {manifest_table}")
