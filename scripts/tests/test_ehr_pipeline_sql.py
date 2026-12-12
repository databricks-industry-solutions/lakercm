"""The synthetic EHR pipeline's SQL, executed offline.

A seeded 25-patient population from synthetic_data/ehrgen.py goes through the
REAL bronze_ehr_fhir and the 13 silver_ehr_* files, transpiled to DuckDB with
test_pipeline_sql_execution's helpers, and the tests assert answers:

* bronze rows per type equal the manifest's line_count, distinct ids equal
  new_count, and each silver view has one row per new id;
* every silver column equals what the generator wrote into that resource;
* a resource re-emitted with a newer meta.lastUpdated wins, an older one loses;
* every reference between silver views resolves (FK integrity 100%);
* a SNOMED-coded or otherwise foreign code keeps its source columns and gets
  NULL in the mapped column;
* a line that isn't JSON or has no id is dropped; an unknown type stays in
  bronze and reaches no silver view.

DuckDB isn't Spark. VARIANT becomes DuckDB JSON: `CAST(x -> '$.p' AS TEXT)`
becomes `x ->> '$.p'` (a JSON string cast to TEXT keeps its quotes),
variant_explode becomes json_each, and try_parse_json / try_to_timestamp are
macros over TRY_CAST. Auto Loader is a table of (value, _metadata) rows, and
the bronze DROP ROW expectations are applied from the file's own text. The
live checks are the C2 and C11 reads on dev. Gold adds its own
tests here.

Skips cleanly without duckdb / sqlglot / pyyaml / faker. Run from the repo root:
    python3 -m unittest scripts.tests.test_ehr_pipeline_sql
"""

from __future__ import annotations

import datetime as dt
import functools
import importlib.util
import json
import re
import sys
import unittest
from decimal import Decimal
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
TESTS = Path(__file__).resolve().parent
for _p in (REPO / "scripts", REPO / "synthetic_data", TESTS):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

_HAVE = all(
    importlib.util.find_spec(m) is not None
    for m in ("duckdb", "sqlglot", "yaml", "faker")
)

PIPELINE_YML = REPO / "bundles" / "pipelines" / "resources" / "ehr_pipeline.yml"
TARGETS_YML = REPO / "bundles" / "_shared" / "targets.yml"
VARIABLES_YML = REPO / "bundles" / "_shared" / "variables.yml"
# Its own folder (like pipelines/denials/), so the leak scorer's DDL-name
# scan can skip it by folder (agent_app/tests/_ddl_names.py).
EHR_SQL = REPO / "pipelines" / "ehr"
BRONZE = EHR_SQL / "bronze" / "bronze_ehr_fhir.sql"

# resource type -> (silver view, its id column)
SILVER = {
    "Patient": ("silver_ehr_patients", "patient_id"),
    "Practitioner": ("silver_ehr_practitioners", "provider_id"),
    "PractitionerRole": ("silver_ehr_practitioner_roles", "practitioner_role_id"),
    "Organization": ("silver_ehr_organizations", "organization_id"),
    "InsurancePlan": ("silver_ehr_insurance_plans", "plan_id"),
    "Coverage": ("silver_ehr_coverage", "coverage_id"),
    "EpisodeOfCare": ("silver_ehr_episodes", "episode_id"),
    "Encounter": ("silver_ehr_encounters", "encounter_id"),
    "Condition": ("silver_ehr_conditions", "condition_id"),
    "Procedure": ("silver_ehr_procedures", "procedure_id"),
    "MedicationRequest": ("silver_ehr_medication_requests", "medication_request_id"),
    "Observation": ("silver_ehr_observations", "observation_id"),
}
DIAGNOSES = "silver_ehr_encounter_diagnoses"
SILVER_VIEWS = sorted([v for v, _ in SILVER.values()] + [DIAGNOSES])

# Gold table -> its key, in an order that builds each one after the
# gold tables it reads (the pipeline itself orders them by their reads).
GOLD = {
    "gold_ehr_coverage": "coverage_id",
    "gold_ehr_patients": "patient_id",
    "gold_ehr_providers": "provider_id",
    "gold_ehr_organizations": "organization_id",
    "gold_ehr_payers": "payer_id",
    "gold_ehr_plans": "plan_id",
    "gold_ehr_conditions": "condition_id",
    "gold_ehr_procedures": "procedure_id",
    "gold_ehr_medications": "medication_request_id",
    "gold_ehr_observations": "observation_id",
    "gold_ehr_encounters": "encounter_id",
    # Reads the gold tables above.
    "gold_ehr_encounter_context": "encounter_id",
}
GOLD_TABLES = sorted(GOLD)
CONTEXT = "gold_ehr_encounter_context"
# The seeded tables gold joins: the code sets, and the payer
# policies S5's context reads. Built from the seed's own registry so the rows
# are the ones CD merges.
GOLD_REFS = (
    "ref_icd10_cm",
    "ref_cpt_hcpcs",
    "ref_loinc",
    "ref_rxnorm",
    "ref_charge_master",
    "ref_payer_policy",
)
_DUCK_TYPES = {"STRING": "VARCHAR", "INT": "INTEGER"}

AS_OF = dt.date(2026, 12, 10)
SEED = 20261210
GENERATED_AT = dt.datetime(2026, 12, 11, 6, 0, 5, tzinfo=dt.timezone.utc)
VOLUME = "dbfs:/Volumes/cat/sch/ehr_input/"


# =============================================================================
# The harness
# =============================================================================
def _sql_file(name: str) -> Path:
    layer = name.split("_", 1)[0]  # bronze, silver or gold
    return EHR_SQL / layer / f"{name}.sql"


def _duckdb_sql(name: str) -> str:
    """One dataset's query, transpiled to DuckDB with the VARIANT rewrites."""
    import sqlglot
    from test_pipeline_sql_execution import _query_body

    q = _query_body(_sql_file(name).read_text(encoding="utf-8"))
    q = re.sub(r"\bread_files\s*\([^)]*\)", "ehr_files", q)
    # sqlglot writes from_utc_timestamp(x, tz) as `x AT TIME ZONE tz`, which
    # DuckDB reads the other way round (x as tz wall time). The macro is
    # Spark's meaning: x is UTC, the result is tz wall time.
    q = re.sub(r"\bfrom_utc_timestamp\s*\(", "ehr_from_utc(", q)
    out = sqlglot.transpile(q, read="databricks", write="duckdb")[0]
    out = re.sub(r"CAST\(([\w.]+) -> ('(?:[^']|'')*') AS TEXT\)", r"(\1 ->> \2)", out)
    return re.sub(r"\bVARIANT_EXPLODE\(", "JSON_EACH(", out)


def _drop_row_expectations(sql: str) -> list[str]:
    return re.findall(r"EXPECT\s*\((.*)\)\s*ON VIOLATION DROP ROW", sql)


def _ndjson_lines(batch) -> dict[str, list[str]]:
    import ehrgen

    return {t: text.splitlines() for t, text in ehrgen.to_ndjson(batch).items()}


def _seed_refs(con, names: tuple[str, ...] = GOLD_REFS) -> None:
    import seed_reference_data as seed

    entries = {e["name"]: e for e in seed.seed_tables()}
    for name in names:
        entry = entries[name]
        cols = ", ".join(f"{c} {_DUCK_TYPES.get(t, t)}" for c, t in entry["columns"])
        con.execute(f"CREATE TABLE {name} ({cols})")
        marks = ", ".join("?" for _ in entry["columns"])
        con.executemany(
            f"INSERT INTO {name} VALUES ({marks})", [list(r) for r in entry["rows"]]
        )


def _build(con, table: str) -> None:
    """CREATE one dataset, then apply its DROP ROW expectations."""
    con.execute(f"CREATE TABLE {table} AS {_duckdb_sql(table)}")
    for expr in _drop_row_expectations(_sql_file(table).read_text(encoding="utf-8")):
        con.execute(f"DELETE FROM {table} WHERE NOT coalesce(({expr}), false)")


def _run(files: dict[str, list[str]], *, gold: bool = True):
    """files: volume-relative path -> lines. Returns the DuckDB connection with
    bronze_ehr_fhir, every silver view and (unless gold=False) the seeded code
    sets and every gold table built."""
    import duckdb

    con = duckdb.connect()
    con.execute("SET TimeZone = 'UTC'")
    con.execute("CREATE MACRO try_parse_json(x) AS TRY_CAST(x AS JSON)")
    con.execute("CREATE MACRO try_to_timestamp(x) AS TRY_CAST(x AS TIMESTAMP)")
    con.execute("CREATE MACRO ehr_from_utc(x, tz) AS timezone(tz, timezone('UTC', x))")
    con.execute(
        "CREATE TABLE ehr_files (value VARCHAR, _metadata STRUCT("
        "file_path VARCHAR, file_modification_time TIMESTAMP))"
    )
    rows = [
        (line, {"file_path": VOLUME + path, "file_modification_time": GENERATED_AT})
        for path, lines in files.items()
        for line in lines
    ]
    if rows:
        con.executemany("INSERT INTO ehr_files VALUES (?, ?)", rows)
    con.execute(f"CREATE TABLE bronze_ehr_fhir AS {_duckdb_sql('bronze_ehr_fhir')}")
    for expr in _drop_row_expectations(BRONZE.read_text(encoding="utf-8")):
        con.execute(f"DELETE FROM bronze_ehr_fhir WHERE NOT coalesce(({expr}), false)")
    for view in SILVER_VIEWS:
        con.execute(f"CREATE TABLE {view} AS {_duckdb_sql(view)}")
    if gold:
        _seed_refs(con)
        for table in GOLD:
            _build(con, table)
    return con


def _rows(con, table: str) -> list[dict]:
    cur = con.execute(f"SELECT * FROM {table}")
    cols = [c[0] for c in cur.description]
    return [dict(zip(cols, r)) for r in cur.fetchall()]


def _by_id(con, rtype: str) -> dict[str, dict]:
    view, key = SILVER[rtype]
    return {r[key]: r for r in _rows(con, view)}


def _batch_files(batch, batch_id: str) -> dict[str, list[str]]:
    return {
        f"fhir/{batch_id}/{rtype}.ndjson": lines
        for rtype, lines in _ndjson_lines(batch).items()
    }


@functools.lru_cache(maxsize=1)
def _population():
    import ehrgen

    batch = ehrgen.build_population(25, seed=SEED, as_of=AS_OF)
    batch_id = ehrgen.batch_id_for(GENERATED_AT, SEED)
    files = _batch_files(batch, batch_id)
    paths = {
        rtype: VOLUME + f"fhir/{batch_id}/{rtype}.ndjson"
        for rtype in _ndjson_lines(batch)
    }
    manifest = ehrgen.manifest_rows(
        batch, paths, batch_id=batch_id, generated_at=GENERATED_AT
    )
    return batch, batch_id, files, manifest


# ---- what the generator wrote, read back in Python ---------------------------
def _ref(value, rtype: str):
    ref = (value or {}).get("reference") or ""
    return ref.split("/", 1)[1] if ref.startswith(f"{rtype}/") else None


def _ts(value):
    return dt.datetime.strptime(value, "%Y-%m-%dT%H:%M:%SZ") if value else None


def _date(value):
    return dt.date.fromisoformat(value[:10]) if value else None


def _coding(cc):
    return ((cc or {}).get("coding") or [{}])[0]


def _first(seq):
    return (seq or [{}])[0]


def _expected(rtype: str, r: dict) -> dict:
    """The silver columns, computed from the resource the generator wrote."""
    import ehrgen

    common = {"last_updated": _ts(r["meta"]["lastUpdated"])}
    if rtype == "Patient":
        return common | {
            "mrn": _first(r.get("identifier"))["value"],
            "given_name": r["name"][0]["given"][0],
            "family_name": r["name"][0]["family"],
            "sex": r["gender"],
            "birth_date": _date(r["birthDate"]),
            "deceased_date": None,
            "address_line": r["address"][0]["line"][0],
            "city": r["address"][0]["city"],
            "state": r["address"][0]["state"],
            "postal_code": r["address"][0]["postalCode"],
            "pcp_provider_id": _ref(r["generalPractitioner"][0], "Practitioner"),
        }
    if rtype == "Practitioner":
        return common | {
            "npi": r["identifier"][0]["value"],
            "given_name": r["name"][0]["given"][0],
            "family_name": r["name"][0]["family"],
            "active": r["active"],
        }
    if rtype == "PractitionerRole":
        return common | {
            "provider_id": _ref(r["practitioner"], "Practitioner"),
            "organization_id": _ref(r["organization"], "Organization"),
            "specialty": r["specialty"][0]["text"],
            "service_line": r["code"][0]["text"],
        }
    if rtype == "Organization":
        kind = _coding(r["type"][0])
        payer = kind["code"] == "pay"
        return common | {
            "name": r["name"],
            "facility_type": None if payer else kind["code"],
            "is_payer": payer,
            "member_id_prefix": (r["identifier"][0]["value"] if payer else None),
            "city": r["address"][0]["city"],
            "postal_code": r["address"][0]["postalCode"],
        }
    if rtype == "InsurancePlan":
        return common | {
            "plan_name": r["name"],
            "plan_type": _coding(r["type"][0])["code"],
            "payer_id": _ref(r["ownedBy"], "Organization"),
            "status": r["status"],
        }
    if rtype == "Coverage":
        return common | {
            "patient_id": _ref(r["beneficiary"], "Patient"),
            "payer_id": _ref(r["payor"][0], "Organization"),
            "plan_id": r["class"][0]["value"],
            "member_id": r["subscriberId"],
            "relationship": "self",
            "coverage_order": 1,
            "status": r["status"],
            "start_date": _date(r["period"]["start"]),
            "end_date": _date(r["period"].get("end")),
        }
    if rtype == "EpisodeOfCare":
        return common | {
            "patient_id": _ref(r["patient"], "Patient"),
            "episode_type": r["type"][0]["text"],
            "status": r["status"],
            "managing_organization_id": _ref(r["managingOrganization"], "Organization"),
            "care_manager_id": _ref(r["careManager"], "Practitioner"),
            "start_date": _date(r["period"]["start"]),
            "end_date": _date(r["period"].get("end")),
        }
    if rtype == "Encounter":
        visit = _coding(r["type"][1]) if len(r["type"]) > 1 else {}
        return common | {
            "patient_id": _ref(r["subject"], "Patient"),
            "episode_id": _ref(_first(r.get("episodeOfCare")), "EpisodeOfCare"),
            "provider_id": _ref(r["participant"][0]["individual"], "Practitioner"),
            "organization_id": _ref(r["serviceProvider"], "Organization"),
            "encounter_class": _coding(r["type"][0])["code"],
            "fhir_class_code": r["class"]["code"],
            "visit_cpt_code": visit.get("code"),
            "service_line": r["serviceType"]["text"],
            "start_ts": _ts(r["period"]["start"]),
            "end_ts": _ts(r["period"]["end"]),
            "status": r["status"],
            "reason_code": _coding(r["reasonCode"][0])["code"],
        }
    if rtype == "Condition":
        return common | {
            "patient_id": _ref(r["subject"], "Patient"),
            "encounter_id": _ref(r.get("encounter"), "Encounter"),
            "source_system": ehrgen.ICD10_SYSTEM,
            "icd10_code": _coding(r["code"])["code"],
            "category": _coding(r["category"][0])["code"],
            "clinical_status": _coding(r["clinicalStatus"])["code"],
            "onset_date": _date(r["onsetDateTime"]),
            "abatement_date": _date(r.get("abatementDateTime")),
            "recorded_date": _date(r["recordedDate"]),
        }
    if rtype == "Procedure":
        return common | {
            "patient_id": _ref(r["subject"], "Patient"),
            "encounter_id": _ref(r["encounter"], "Encounter"),
            "cpt_hcpcs_code": _coding(r["code"])["code"],
            "performed_ts": _ts(r["performedDateTime"]),
            "units": r["extension"][0]["valueInteger"],
            "body_site": _first(r.get("bodySite")).get("text"),
            "reason_icd10_code": _coding(r["reasonCode"][0])["code"],
            "performer_id": _ref(r["performer"][0]["actor"], "Practitioner"),
            "status": r["status"],
        }
    if rtype == "MedicationRequest":
        period = r["dispenseRequest"]["validityPeriod"]
        return common | {
            "patient_id": _ref(r["subject"], "Patient"),
            "encounter_id": _ref(r["encounter"], "Encounter"),
            "rxnorm_code": _coding(r["medicationCodeableConcept"])["code"],
            "reason_icd10_code": _coding(r["reasonCode"][0])["code"],
            "prescriber_id": _ref(r["requester"], "Practitioner"),
            "status": r["status"],
            "authored_ts": _ts(r["authoredOn"]),
            "start_date": _date(period["start"]),
            "end_date": _date(period["end"]),
        }
    if rtype == "Observation":
        qty = r.get("valueQuantity") or {}
        rng = _first(r.get("referenceRange"))
        return common | {
            "patient_id": _ref(r["subject"], "Patient"),
            "encounter_id": _ref(r["encounter"], "Encounter"),
            "loinc_code": _coding(r["code"])["code"],
            "category": _coding(r["category"][0])["code"],
            "value_numeric": qty.get("value"),
            "value_text": r.get("valueString"),
            "unit": qty.get("code"),
            "reference_low": (rng.get("low") or {}).get("value"),
            "reference_high": (rng.get("high") or {}).get("value"),
            "interpretation": (
                _coding(_first(r["interpretation"]))["code"]
                if r.get("interpretation")
                else None
            ),
            "effective_ts": _ts(r["effectiveDateTime"]),
        }
    raise AssertionError(f"no expectation for {rtype}")


def _line(resource: dict) -> str:
    return json.dumps(resource, sort_keys=True, separators=(",", ":"))


# =============================================================================
# 1. The population, end to end
# =============================================================================
@unittest.skipUnless(_HAVE, "duckdb / sqlglot / pyyaml / faker not installed")
class TestPopulationThroughSilver(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.batch, cls.batch_id, files, cls.manifest = _population()
        cls.con = _run(files)

    def test_bronze_rows_and_ids_equal_the_manifest(self):
        got = {
            t: (n, ids)
            for t, n, ids in self.con.execute(
                "SELECT resource_type, count(*), count(DISTINCT resource_id) "
                "FROM bronze_ehr_fhir GROUP BY 1"
            ).fetchall()
        }
        want = {
            m["resource_type"]: (m["line_count"], m["new_count"]) for m in self.manifest
        }
        self.assertEqual(got, want)
        self.assertEqual(set(want), set(SILVER), "the population writes all 12 types")

    def test_each_silver_view_has_one_row_per_new_id(self):
        new = {m["resource_type"]: m["new_count"] for m in self.manifest}
        for rtype, (view, key) in SILVER.items():
            with self.subTest(view=view):
                n, ids = self.con.execute(
                    f"SELECT count(*), count(DISTINCT {key}) FROM {view}"
                ).fetchone()
                self.assertEqual((n, ids), (new[rtype], new[rtype]))

    def test_bronze_carries_the_batch_id_and_source_file(self):
        rows = self.con.execute(
            "SELECT DISTINCT batch_id, source_file LIKE '%/fhir/' || batch_id || '/%' "
            "FROM bronze_ehr_fhir"
        ).fetchall()
        self.assertEqual(rows, [(self.batch_id, True)])

    def test_every_silver_column_equals_the_generated_resource(self):
        for rtype in SILVER:
            silver = _by_id(self.con, rtype)
            resources = self.batch.resources[rtype]
            with self.subTest(rtype=rtype):
                self.assertEqual(set(silver), {r["id"] for r in resources})
                for r in resources:
                    want = _expected(rtype, r)
                    got = {k: silver[r["id"]][k] for k in want}
                    self.assertEqual(got, want, r["id"])

    def test_every_silver_row_names_its_batch(self):
        for view in SILVER_VIEWS:
            with self.subTest(view=view):
                rows = self.con.execute(
                    f"SELECT DISTINCT source_batch_id FROM {view}"
                ).fetchall()
                self.assertEqual(rows, [(self.batch_id,)])

    def test_diagnoses_are_each_encounters_ranked_billing_list(self):
        got: dict[str, list] = {}
        for r in _rows(self.con, DIAGNOSES):
            got.setdefault(r["encounter_id"], []).append(
                (r["diagnosis_rank"], r["condition_id"], r["diagnosis_use"])
            )
        want = {
            e["id"]: [
                (d["rank"], _ref(d["condition"], "Condition"), "billing")
                for d in e["diagnosis"]
            ]
            for e in self.batch.resources["Encounter"]
        }
        self.assertEqual({k: sorted(v) for k, v in got.items()}, want)
        self.assertTrue(all(1 <= len(v) <= 12 for v in want.values()))

    def test_every_reference_resolves(self):
        def ids(view, key):
            return {
                r[0] for r in self.con.execute(f"SELECT {key} FROM {view}").fetchall()
            }

        patients = ids("silver_ehr_patients", "patient_id")
        providers = ids("silver_ehr_practitioners", "provider_id")
        orgs = ids("silver_ehr_organizations", "organization_id")
        payers = {
            r[0]
            for r in self.con.execute(
                "SELECT organization_id FROM silver_ehr_organizations WHERE is_payer"
            ).fetchall()
        }
        plans = ids("silver_ehr_insurance_plans", "plan_id")
        episodes = ids("silver_ehr_episodes", "episode_id")
        encounters = ids("silver_ehr_encounters", "encounter_id")
        conditions = ids("silver_ehr_conditions", "condition_id")
        fks = [
            ("silver_ehr_patients", "pcp_provider_id", providers, False),
            ("silver_ehr_practitioner_roles", "provider_id", providers, False),
            ("silver_ehr_practitioner_roles", "organization_id", orgs - payers, False),
            ("silver_ehr_insurance_plans", "payer_id", payers, False),
            ("silver_ehr_coverage", "patient_id", patients, False),
            ("silver_ehr_coverage", "payer_id", payers, False),
            ("silver_ehr_coverage", "plan_id", plans, False),
            ("silver_ehr_episodes", "patient_id", patients, False),
            ("silver_ehr_episodes", "managing_organization_id", orgs - payers, False),
            ("silver_ehr_episodes", "care_manager_id", providers, False),
            ("silver_ehr_encounters", "patient_id", patients, False),
            ("silver_ehr_encounters", "episode_id", episodes, True),
            ("silver_ehr_encounters", "provider_id", providers, False),
            ("silver_ehr_encounters", "organization_id", orgs - payers, False),
            (DIAGNOSES, "condition_id", conditions, False),
            (DIAGNOSES, "encounter_id", encounters, False),
            ("silver_ehr_conditions", "patient_id", patients, False),
            ("silver_ehr_conditions", "encounter_id", encounters, True),
            ("silver_ehr_procedures", "encounter_id", encounters, False),
            ("silver_ehr_procedures", "performer_id", providers, False),
            ("silver_ehr_medication_requests", "encounter_id", encounters, False),
            ("silver_ehr_medication_requests", "prescriber_id", providers, False),
            ("silver_ehr_observations", "encounter_id", encounters, False),
        ]
        for view, col, parents, nullable in fks:
            with self.subTest(fk=f"{view}.{col}"):
                values = [
                    r[0]
                    for r in self.con.execute(f"SELECT {col} FROM {view}").fetchall()
                ]
                if not nullable:
                    self.assertNotIn(None, values)
                orphans = {v for v in values if v is not None} - parents
                self.assertEqual(orphans, set())

    def test_the_payer_plan_and_facility_sets(self):
        import ehrgen

        payers = self.con.execute(
            "SELECT organization_id, member_id_prefix FROM silver_ehr_organizations "
            "WHERE is_payer ORDER BY 1"
        ).fetchall()
        self.assertEqual([p for p, _ in payers], sorted(ehrgen.PAYER_IDS.values()))
        self.assertTrue(all(prefix for _, prefix in payers))
        facilities = {
            r[0]
            for r in self.con.execute(
                "SELECT DISTINCT facility_type FROM silver_ehr_organizations "
                "WHERE NOT is_payer"
            ).fetchall()
        }
        self.assertNotIn(None, facilities)
        plan_types = {
            r[0]
            for r in self.con.execute(
                "SELECT DISTINCT plan_type FROM silver_ehr_insurance_plans"
            ).fetchall()
        }
        self.assertLessEqual(plan_types, {"PPO", "HMO", "EPO"})


# =============================================================================
# 2. Versions, foreign codes and bad lines
# =============================================================================
@unittest.skipUnless(_HAVE, "duckdb / sqlglot / pyyaml / faker not installed")
class TestVersionsAndEdges(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        batch, batch_id, files, _manifest = _population()
        cls.patient = dict(batch.resources["Patient"][0])
        cls.coverage = dict(batch.resources["Coverage"][0])
        cls.encounter = batch.resources["Encounter"][0]
        cls.condition = batch.resources["Condition"][0]
        cls.procedure = batch.resources["Procedure"][0]

        newer = json.loads(json.dumps(cls.patient))
        newer["meta"]["lastUpdated"] = "2026-12-12T09:00:00Z"
        newer["name"][0]["family"] = "Newer"
        older = json.loads(json.dumps(cls.coverage))
        older["meta"]["lastUpdated"] = "2020-01-01T00:00:00Z"
        older["status"] = "older-version"
        snomed = json.loads(json.dumps(cls.condition))
        snomed["id"] = "cond-snomed000001"
        snomed["code"] = {
            "coding": [{"system": "http://snomed.info/sct", "code": "38341003"}]
        }
        foreign_proc = json.loads(json.dumps(cls.procedure))
        foreign_proc["id"] = "proc-foreign00001"
        foreign_proc["code"] = {
            "coding": [{"system": "http://example.com/local", "code": "X1"}]
        }
        unknown = {
            "resourceType": "Device",
            "id": "dev-000000000001",
            "meta": {"lastUpdated": "2026-12-11T00:00:00Z"},
        }
        later = "fhir/ehr-20261212T090000Z-7/"
        cls.files = dict(files)
        cls.files[later + "Patient.ndjson"] = [_line(newer)]
        cls.files[later + "Coverage.ndjson"] = [_line(older)]
        cls.files[later + "Condition.ndjson"] = [_line(snomed)]
        cls.files[later + "Procedure.ndjson"] = [_line(foreign_proc)]
        cls.files[later + "Device.ndjson"] = [_line(unknown)]
        cls.files[later + "Bad.ndjson"] = [
            "{not json",
            _line({"resourceType": "Patient", "meta": {}}),
            _line({"resourceType": "Patient", "id": "", "meta": {}}),
            _line({"id": "pt-000000000099"}),
        ]
        cls.con = _run(cls.files)
        cls.base_rows = sum(len(v) for v in files.values())

    def test_a_newer_version_wins(self):
        row = _by_id(self.con, "Patient")[self.patient["id"]]
        self.assertEqual(row["family_name"], "Newer")
        self.assertEqual(row["last_updated"], dt.datetime(2026, 12, 12, 9, 0, 0))
        self.assertEqual(row["source_batch_id"], "ehr-20261212T090000Z-7")

    def test_an_older_version_loses(self):
        row = _by_id(self.con, "Coverage")[self.coverage["id"]]
        self.assertEqual(row["status"], self.coverage["status"])

    def test_a_foreign_code_keeps_its_source_and_maps_to_null(self):
        cond = _by_id(self.con, "Condition")["cond-snomed000001"]
        self.assertEqual(
            (cond["source_system"], cond["source_code"], cond["icd10_code"]),
            ("http://snomed.info/sct", "38341003", None),
        )
        proc = _by_id(self.con, "Procedure")["proc-foreign00001"]
        self.assertEqual(
            (proc["source_system"], proc["source_code"], proc["cpt_hcpcs_code"]),
            ("http://example.com/local", "X1", None),
        )

    def test_bad_lines_are_dropped_and_an_unknown_type_stays_in_bronze_only(self):
        n = self.con.execute("SELECT count(*) FROM bronze_ehr_fhir").fetchone()[0]
        # 5 kept (newer patient, older coverage, snomed, foreign proc, device);
        # the 4 bad lines are dropped.
        self.assertEqual(n, self.base_rows + 5)
        types = {
            r[0]
            for r in self.con.execute(
                "SELECT DISTINCT resource_type FROM bronze_ehr_fhir"
            ).fetchall()
        }
        self.assertEqual(types, set(SILVER) | {"Device"})
        for view in SILVER_VIEWS:
            with self.subTest(view=view):
                hits = self.con.execute(
                    f"SELECT count(*) FROM {view} WHERE source_file LIKE '%Device%' "
                    "OR source_file LIKE '%Bad%'"
                ).fetchone()[0]
                self.assertEqual(hits, 0)

    def test_counts_still_one_row_per_id(self):
        for rtype, (view, key) in SILVER.items():
            with self.subTest(view=view):
                n, ids = self.con.execute(
                    f"SELECT count(*), count(DISTINCT {key}) FROM {view}"
                ).fetchone()
                self.assertEqual(n, ids)

    def test_gold_keeps_a_foreign_code_unmapped_and_its_source(self):
        cond = {r["condition_id"]: r for r in _rows(self.con, "gold_ehr_conditions")}[
            "cond-snomed000001"
        ]
        self.assertEqual(
            (cond["source_system"], cond["source_code"], cond["icd10_code"]),
            ("http://snomed.info/sct", "38341003", None),
        )
        self.assertIs(cond["code_mapped"], False)
        self.assertIsNone(cond["icd10_category"])
        proc = {r["procedure_id"]: r for r in _rows(self.con, "gold_ehr_procedures")}[
            "proc-foreign00001"
        ]
        self.assertEqual((proc["cpt_hcpcs_code"], proc["charge_amount"]), (None, None))
        mapped = self.con.execute(
            "SELECT count_if(code_mapped), count_if(NOT code_mapped) FROM gold_ehr_conditions"
        ).fetchone()
        self.assertEqual(mapped[1], 1)
        self.assertGreater(mapped[0], 0)
        # corpus integrity counts both foreign rows as outside the terminology
        closure = _ehr_closure(self.con)
        self.assertEqual((closure["ICD-10-CM"], closure["CPT/HCPCS"]), (1, 1))

    def test_gold_takes_the_newer_patient_version(self):
        row = {r["patient_id"]: r for r in _rows(self.con, "gold_ehr_patients")}[
            self.patient["id"]
        ]
        self.assertEqual(
            (row["family_name"], row["source_batch_id"]),
            ("Newer", "ehr-20261212T090000Z-7"),
        )

    def test_an_empty_volume_gives_empty_tables(self):
        con = _run({})
        for table in ["bronze_ehr_fhir", *SILVER_VIEWS, *GOLD_TABLES]:
            with self.subTest(table=table):
                self.assertEqual(
                    con.execute(f"SELECT count(*) FROM {table}").fetchone()[0], 0
                )


# =============================================================================
# 3. The SQL text and the resource definition
# =============================================================================
class TestPipelineDefinition(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import yaml

        cls.doc = yaml.safe_load(PIPELINE_YML.read_text(encoding="utf-8"))
        cls.spec = cls.doc["resources"]["pipelines"]["ehr_pipeline"]
        cls.sql = {
            p.stem: p.read_text(encoding="utf-8")
            for p in [BRONZE] + [_sql_file(v) for v in SILVER_VIEWS]
        }

    def test_it_registers_bronze_the_13_silver_and_the_12_gold_views_in_order(self):
        paths = [lib["file"]["path"] for lib in self.spec["libraries"]]
        self.assertEqual(paths[0], "../../../pipelines/ehr/bronze/bronze_ehr_fhir.sql")
        silver, gold = paths[1:14], paths[14:]
        for p in silver:
            self.assertRegex(
                p, r"^\.\./\.\./\.\./pipelines/ehr/silver/silver_ehr_\w+\.sql$"
            )
        for p in gold:
            self.assertRegex(
                p, r"^\.\./\.\./\.\./pipelines/ehr/gold/gold_ehr_\w+\.sql$"
            )
        self.assertEqual(
            sorted(Path(p).stem for p in silver), SILVER_VIEWS, "13 silver views"
        )
        self.assertEqual(sorted(Path(p).stem for p in gold), GOLD_TABLES, "12 gold")
        self.assertEqual((len(SILVER_VIEWS), len(GOLD_TABLES)), (13, 12))
        # S5's context reads the other gold tables, so it is listed last.
        self.assertEqual(Path(gold[-1]).stem, CONTEXT)
        # Every SQL file in the folder is one of these: nothing else hides
        # behind the folder's scan exclusion.
        self.assertEqual(
            sorted(str(p.relative_to(EHR_SQL)) for p in EHR_SQL.rglob("*.sql")),
            ["bronze/bronze_ehr_fhir.sql"]
            + [f"gold/{t}.sql" for t in GOLD_TABLES]
            + [f"silver/{v}.sql" for v in SILVER_VIEWS],
        )

    def test_only_this_pipeline_reaches_the_ehr_folder(self):
        # Every pipeline lists its SQL one file at a time (no glob,
        # which would resolve at run time and so never show in the plan line),
        # only this one lists files under pipelines/ehr/, and it lists nothing
        # else.
        import yaml

        ehr = (REPO / "pipelines" / "ehr").resolve()
        seen = {}
        for yml in sorted(PIPELINE_YML.parent.glob("*.yml")):
            doc = yaml.safe_load(yml.read_text(encoding="utf-8")) or {}
            for key, spec in (doc.get("resources", {}).get("pipelines") or {}).items():
                for lib in spec.get("libraries") or []:
                    with self.subTest(pipeline=key, lib=lib):
                        self.assertEqual(list(lib), ["file"], "one file per entry")
                        path = (yml.parent / lib["file"]["path"]).resolve()
                        self.assertTrue(path.is_file(), path)
                        seen.setdefault(key, []).append(path.is_relative_to(ehr))
        self.assertGreaterEqual(
            set(seen),
            {
                "medical_documents_pipeline",
                "review_analytics_pipeline",
                "denials_pipeline",
                "ehr_pipeline",
            },
        )
        for key, under_ehr in seen.items():
            with self.subTest(pipeline=key):
                want = key == "ehr_pipeline"
                self.assertEqual(set(under_ehr), {want})

    def test_settings(self):
        s = self.spec
        self.assertEqual(s["name"], "${var.ehr_pipeline_name}")
        self.assertEqual(
            (s["serverless"], s["edition"], s["channel"], s["photon"], s["continuous"]),
            (True, "ADVANCED", "CURRENT", True, False),
        )
        self.assertEqual(s["event_log"]["name"], "ehr_pipeline_events")
        self.assertEqual(
            s["configuration"],
            {
                "pipelines.environmentVersion": "4",
                "ehr_input_volume_path": "${var.ehr_input_volume_path}",
                "ref_catalog": "${var.catalog}",
                "ref_schema": "${var.lakercm_schema}",
            },
        )
        targets = self.doc["targets"]
        dev = targets["dev"]["resources"]["pipelines"]["ehr_pipeline"]
        self.assertEqual(dev["event_log"]["name"], "ehr_pipeline_events_dev")
        self.assertTrue(dev["development"])
        for t in ("staging", "prod"):
            with self.subTest(target=t):
                spec = targets[t]["resources"]["pipelines"]["ehr_pipeline"]
                self.assertFalse(spec["development"])

    def test_nothing_in_the_apps_can_run_it(self):
        perms = self.spec["permissions"]
        self.assertEqual(
            {(p["level"], p.get("user_name") or p.get("group_name")) for p in perms},
            {("CAN_MANAGE", "${var.user_email}"), ("CAN_VIEW", "users")},
        )
        self.assertFalse(any("service_principal_name" in p for p in perms))

    def test_the_name_is_per_target(self):
        import yaml

        variables = yaml.safe_load(VARIABLES_YML.read_text(encoding="utf-8"))
        self.assertEqual(
            variables["variables"]["ehr_pipeline_name"]["default"],
            "lakercm-ehr-pipeline-${bundle.target}",
        )
        targets = yaml.safe_load(TARGETS_YML.read_text(encoding="utf-8"))["targets"]
        self.assertEqual(
            targets["staging"]["variables"]["ehr_pipeline_name"],
            "lakercm-ehr-pipeline-staging",
        )
        self.assertEqual(
            targets["prod"]["variables"]["ehr_pipeline_name"], "lakercm-ehr-pipeline"
        )

    def test_bronze_reads_the_volume_root_as_text_ndjson_only(self):
        sql = self.sql["bronze_ehr_fhir"]
        self.assertIn("STREAM read_files(\n    '${ehr_input_volume_path}',", sql)
        self.assertIn("format => 'text'", sql)
        self.assertIn("pathGlobFilter => '*.ndjson'", sql)
        self.assertEqual(
            _drop_row_expectations(sql),
            [
                "resource IS NOT NULL",
                "resource_type IS NOT NULL",
                "resource_id IS NOT NULL AND resource_id != ''",
            ],
        )

    def test_the_code_systems_are_the_generators(self):
        # A system URI typed differently in SQL would map every code to NULL
        # with no error anywhere: pin each one to ehrgen's constant.
        if importlib.util.find_spec("faker") is None:
            self.skipTest("faker not installed")
        import ehrgen

        used = {
            "silver_ehr_patients": [ehrgen.MRN_SYSTEM],
            "silver_ehr_practitioners": [ehrgen.NPI_SYSTEM],
            "silver_ehr_organizations": [
                ehrgen.FACILITY_TYPE_SYSTEM,
                ehrgen.MEMBER_PREFIX_SYSTEM,
                f"{ehrgen.HL7}/organization-type",
            ],
            "silver_ehr_insurance_plans": [ehrgen.PLAN_TYPE_SYSTEM],
            "silver_ehr_coverage": [ehrgen.MEMBER_ID_SYSTEM],
            "silver_ehr_encounters": [
                ehrgen.ENCOUNTER_CLASS_SYSTEM,
                ehrgen.CPT_SYSTEM,
                ehrgen.HCPCS_SYSTEM,
                ehrgen.ICD10_SYSTEM,
            ],
            "silver_ehr_conditions": [ehrgen.ICD10_SYSTEM],
            "silver_ehr_procedures": [
                ehrgen.CPT_SYSTEM,
                ehrgen.HCPCS_SYSTEM,
                ehrgen.ICD10_SYSTEM,
                ehrgen.BILLING_UNITS_URL,
            ],
            "silver_ehr_medication_requests": [
                ehrgen.RXNORM_SYSTEM,
                ehrgen.ICD10_SYSTEM,
            ],
            "silver_ehr_observations": [ehrgen.LOINC_SYSTEM],
        }
        for view, systems in used.items():
            for system in systems:
                with self.subTest(view=view, system=system):
                    self.assertIn(f"'{system}'", self.sql[view])

    def test_every_silver_view_keeps_the_newest_version_per_id(self):
        qualify = (
            "QUALIFY row_number() OVER (\n"
            "  PARTITION BY resource_id ORDER BY last_updated DESC, ingested_at DESC, "
            "source_file DESC\n) = 1"
        )
        for view in SILVER_VIEWS:
            with self.subTest(view=view):
                sql = self.sql[view]
                if view == DIAGNOSES:
                    self.assertIn(qualify.replace("\n", "\n  "), sql)
                else:
                    self.assertIn(qualify, sql)
                self.assertRegex(sql, rf"CREATE OR REFRESH MATERIALIZED VIEW {view}\b")
                self.assertIn(
                    "synthetic", sql.split("COMMENT '", 1)[1].split("'")[0].lower()
                )


# =============================================================================
# 4. Gold: answers on the population, then the SQL text
# =============================================================================
NY = __import__("zoneinfo").ZoneInfo("America/New_York")
CPT_SYSTEMS = ("http://www.ama-assn.org/go/cpt", "urn:oid:2.16.840.1.113883.6.285")
# The department vocabulary fe agreed for service_line.
SERVICE_LINE_COMMENT = "department vocabulary: equals ref_cpt_service_line.department"
CLAIM_ID_SQL = (
    "concat('CLM-', upper(substr(sha2(concat(encounter_id, '#1'), 256), 1, 12)))"
)


def _ny_day(ts: dt.datetime) -> dt.date:
    return ts.replace(tzinfo=dt.timezone.utc).astimezone(NY).date()


def _gold_sql(table: str) -> str:
    return _sql_file(table).read_text(encoding="utf-8")


def _ehr_closure(con) -> dict[str, int]:
    import sqlglot
    import verify_corpus_integrity as V

    sql = V.ehr_unknown_codes_sql("cat", "sch").replace("cat.sch.", "")
    duck = sqlglot.transpile(sql, read="databricks", write="duckdb")[0]
    return {s: int(n) for s, n in con.execute(duck).fetchall()}


@unittest.skipUnless(_HAVE, "duckdb / sqlglot / pyyaml / faker not installed")
class TestGoldOnThePopulation(unittest.TestCase):
    """Gold answers on the 25-patient population, against silver (whose every
    column S2b's tests tie to the generator's FHIR) and the generator's own
    key functions."""

    @classmethod
    def setUpClass(cls):
        batch, _batch_id, files, _manifest = _population()
        cls.batch = batch
        cls.con = _run(files)
        cls.silver = {v: _rows(cls.con, v) for v in SILVER_VIEWS}
        cls.gold = {t: _rows(cls.con, t) for t in GOLD}
        cls.by_id = {t: {r[k]: r for r in cls.gold[t]} for t, k in GOLD.items()}
        cls.charge = dict(
            cls.con.execute(
                "SELECT code, unit_charge FROM ref_charge_master"
            ).fetchall()
        )

    def _q(self, sql: str):
        return self.con.execute(sql).fetchall()

    def test_one_row_per_id_in_each_gold_table(self):
        s = self.silver
        orgs = s["silver_ehr_organizations"]
        expected = {
            "gold_ehr_patients": len(s["silver_ehr_patients"]),
            "gold_ehr_encounters": len(s["silver_ehr_encounters"]),
            "gold_ehr_conditions": len(s["silver_ehr_conditions"]),
            "gold_ehr_procedures": len(s["silver_ehr_procedures"]),
            "gold_ehr_medications": len(s["silver_ehr_medication_requests"]),
            "gold_ehr_observations": len(s["silver_ehr_observations"]),
            "gold_ehr_providers": len(s["silver_ehr_practitioners"]),
            "gold_ehr_organizations": sum(not o["is_payer"] for o in orgs),
            "gold_ehr_payers": sum(bool(o["is_payer"]) for o in orgs),
            "gold_ehr_plans": len(s["silver_ehr_insurance_plans"]),
            "gold_ehr_coverage": len(s["silver_ehr_coverage"]),
            CONTEXT: len(s["silver_ehr_encounters"]),
        }
        self.assertEqual(set(expected), set(GOLD))
        for table, n in expected.items():
            with self.subTest(table=table):
                self.assertGreater(n, 0)
                self.assertEqual(len(self.gold[table]), n)
                self.assertEqual(len(self.by_id[table]), n, "duplicate key")

    def test_qa_reads_c3_c4_c5_are_clean(self):
        # C3: no NULL key, no NULL NOT NULL FK, no billable encounter without a
        # claim; C4: no orphan on any FK (including providers/PCPs);
        # C5: every code inside the closed terminology.
        nulls = {
            "gold_ehr_patients": ("patient_id",),
            "gold_ehr_encounters": ("encounter_id", "patient_id", "provider_id",
                                    "organization_id", "service_date"),
            "gold_ehr_conditions": ("condition_id", "patient_id"),
            "gold_ehr_procedures": ("procedure_id", "patient_id", "encounter_id"),
            "gold_ehr_medications": ("medication_request_id", "patient_id"),
            "gold_ehr_observations": ("observation_id", "patient_id"),
            "gold_ehr_coverage": ("coverage_id", "patient_id", "payer_id", "plan_id"),
            CONTEXT: ("encounter_id", "patient_id", "service_date", "procedure_codes",
                      "dx_codes", "applicable_policy_ids", "prior_auth_required",
                      "nsaid_prior_90d"),
        }  # fmt: skip
        for table, cols in nulls.items():
            for col in cols:
                with self.subTest(table=table, col=col):
                    self.assertEqual(
                        self._q(f"SELECT count(*) FROM {table} WHERE {col} IS NULL"),
                        [(0,)],
                    )
        self.assertEqual(
            self._q(
                "SELECT count(*) FROM gold_ehr_encounters WHERE billable AND claim_id IS NULL"
            ),
            [(0,)],
        )
        fks = [
            ("gold_ehr_encounters", "patient_id", "gold_ehr_patients", "patient_id"),
            ("gold_ehr_encounters", "provider_id", "gold_ehr_providers", "provider_id"),
            ("gold_ehr_encounters", "organization_id", "gold_ehr_organizations", "organization_id"),
            ("gold_ehr_encounters", "coverage_id", "gold_ehr_coverage", "coverage_id"),
            ("gold_ehr_encounters", "payer_id", "gold_ehr_payers", "payer_id"),
            ("gold_ehr_encounters", "plan_id", "gold_ehr_plans", "plan_id"),
            ("gold_ehr_conditions", "encounter_id", "gold_ehr_encounters", "encounter_id"),
            ("gold_ehr_procedures", "encounter_id", "gold_ehr_encounters", "encounter_id"),
            ("gold_ehr_procedures", "performer_id", "gold_ehr_providers", "provider_id"),
            ("gold_ehr_medications", "encounter_id", "gold_ehr_encounters", "encounter_id"),
            ("gold_ehr_medications", "prescriber_id", "gold_ehr_providers", "provider_id"),
            ("gold_ehr_observations", "encounter_id", "gold_ehr_encounters", "encounter_id"),
            ("gold_ehr_coverage", "patient_id", "gold_ehr_patients", "patient_id"),
            ("gold_ehr_coverage", "plan_id", "gold_ehr_plans", "plan_id"),
            ("gold_ehr_plans", "payer_id", "gold_ehr_payers", "payer_id"),
            ("gold_ehr_providers", "organization_id", "gold_ehr_organizations", "organization_id"),
            ("gold_ehr_patients", "pcp_provider_id", "gold_ehr_providers", "provider_id"),
            ("gold_ehr_patients", "plan_id", "gold_ehr_plans", "plan_id"),
            (CONTEXT, "encounter_id", "gold_ehr_encounters", "encounter_id"),
            (CONTEXT, "patient_id", "gold_ehr_patients", "patient_id"),
            (CONTEXT, "payer_id", "gold_ehr_payers", "payer_id"),
        ]  # fmt: skip
        for child, col, parent, key in fks:
            with self.subTest(fk=f"{child}.{col}"):
                self.assertEqual(
                    self._q(
                        f"SELECT count(*) FROM {child} c ANTI JOIN {parent} p "
                        f"ON p.{key} = c.{col} WHERE c.{col} IS NOT NULL"
                    ),
                    [(0,)],
                )
        closure = [
            ("gold_ehr_conditions", "icd10_code", "ref_icd10_cm", "code"),
            ("gold_ehr_procedures", "cpt_hcpcs_code", "ref_cpt_hcpcs", "code"),
            ("gold_ehr_observations", "loinc_code", "ref_loinc", "code"),
            ("gold_ehr_medications", "rxnorm_code", "ref_rxnorm", "rxcui"),
        ]
        for table, col, ref, key in closure:
            with self.subTest(closure=table):
                self.assertEqual(
                    self._q(
                        f"SELECT count(*) FROM {table} t ANTI JOIN {ref} r ON r.{key} = t.{col}"
                    ),
                    [(0,)],
                )

    def test_coverage_at_service_follows_the_dates_and_only_gaps_are_uncovered(self):
        covs = {}
        for c in self.silver["silver_ehr_coverage"]:
            covs.setdefault(c["patient_id"], []).append(c)
        uncovered = 0
        for enc in self.gold["gold_ehr_encounters"]:
            day = enc["service_date"]
            live = [
                c
                for c in covs.get(enc["patient_id"], [])
                if c["start_date"] <= day
                and (c["end_date"] is None or c["end_date"] >= day)
                and (c["coverage_order"] or 1) == 1
            ]
            live.sort(key=lambda c: (-c["start_date"].toordinal(), c["coverage_id"]))
            want = live[0] if live else None
            with self.subTest(encounter=enc["encounter_id"]):
                self.assertEqual(enc["coverage_id"], want and want["coverage_id"])
                self.assertEqual(enc["payer_id"], want and want["payer_id"])
                self.assertEqual(enc["plan_id"], want and want["plan_id"])
            uncovered += enc["billable"] and enc["coverage_id"] is None
        planted = sum(p["pathway"] == "coverage_gap" for p in self.batch.pathways)
        self.assertEqual(uncovered, planted, "C7: uncovered billable = planted gaps")

    def test_claim_id_is_spec_5_1_on_billable_encounters_only(self):
        import ehrgen

        encs = self.gold["gold_ehr_encounters"]
        self.assertTrue(all(e["billable"] for e in encs))
        for enc in encs:
            with self.subTest(encounter=enc["encounter_id"]):
                self.assertEqual(
                    enc["claim_id"], ehrgen.claim_id_for(enc["encounter_id"])
                )
        # Not billable (no procedure) -> no claim.
        sql = _duckdb_sql("gold_ehr_encounters")
        con = _run({}, gold=False)
        _seed_refs(con)
        for table in GOLD:
            if table not in ("gold_ehr_encounters", CONTEXT):  # CONTEXT reads it
                _build(con, table)
        con.execute(
            "INSERT INTO silver_ehr_encounters (encounter_id, patient_id, status, "
            "start_ts, encounter_class) VALUES ('enc-000000000001', 'pt-1', "
            "'finished', TIMESTAMP '2026-12-01 15:00:00', 'ambulatory')"
        )
        row = con.execute(
            f"SELECT billable, claim_id, total_charge, procedure_count FROM ({sql})"
        ).fetchall()
        self.assertEqual(row, [(False, None, Decimal("0.00"), 0)])

    def test_member_key_is_the_generators_and_rides_the_coverage_at_service(self):
        import ehrgen

        for cov in self.gold["gold_ehr_coverage"]:
            with self.subTest(coverage=cov["coverage_id"]):
                self.assertEqual(cov["member_key"], ehrgen.member_key(cov["member_id"]))
        cov = self.by_id["gold_ehr_coverage"]
        for enc in self.gold["gold_ehr_encounters"]:
            want = cov[enc["coverage_id"]]["member_key"] if enc["coverage_id"] else None
            self.assertEqual(enc["member_key"], want)

    def test_dx_codes_are_the_ranked_billing_diagnoses(self):
        code = {
            c["condition_id"]: c["icd10_code"]
            for c in self.silver["silver_ehr_conditions"]
        }
        ranked = {}
        for d in self.silver[DIAGNOSES]:
            if d["diagnosis_use"] == "billing" and code.get(d["condition_id"]):
                ranked.setdefault(d["encounter_id"], []).append(
                    (d["diagnosis_rank"], code[d["condition_id"]])
                )
        for enc in self.gold["gold_ehr_encounters"]:
            want = [c for _r, c in sorted(ranked.get(enc["encounter_id"], []))][:12]
            with self.subTest(encounter=enc["encounter_id"]):
                self.assertEqual(list(enc["dx_codes"] or []), want)
                self.assertEqual(enc["primary_dx_code"], want[0] if want else None)
        self.assertTrue(
            any(len(e["dx_codes"]) > 1 for e in self.gold["gold_ehr_encounters"])
        )

    def test_charges_units_and_totals(self):
        visit = {
            e["encounter_id"]: e["visit_cpt_code"]
            for e in self.silver["silver_ehr_encounters"]
        }
        totals, counts = {}, {}
        for p in self.silver["silver_ehr_procedures"]:
            g = self.by_id["gold_ehr_procedures"][p["procedure_id"]]
            units = p["units"] or 1
            charge = (self.charge[p["cpt_hcpcs_code"]] * units).quantize(
                Decimal("0.01")
            )
            with self.subTest(procedure=p["procedure_id"]):
                self.assertEqual(g["units"], units)
                self.assertEqual(g["charge_amount"], charge)
                self.assertEqual(
                    g["is_visit_code"], p["cpt_hcpcs_code"] == visit[p["encounter_id"]]
                )
                side = (p["body_site"] or "").split(" ")[0].lower()
                self.assertEqual(
                    g["laterality"],
                    side if side in ("left", "right", "bilateral") else None,
                )
            totals[p["encounter_id"]] = (
                totals.get(p["encounter_id"], Decimal("0")) + charge
            )
            counts[p["encounter_id"]] = counts.get(p["encounter_id"], 0) + 1
        for enc in self.gold["gold_ehr_encounters"]:
            with self.subTest(encounter=enc["encounter_id"]):
                self.assertEqual(
                    enc["total_charge"],
                    totals.get(enc["encounter_id"], Decimal("0.00")),
                )
                self.assertEqual(
                    enc["procedure_count"], counts.get(enc["encounter_id"], 0)
                )
        units = [g["units"] for g in self.gold["gold_ehr_procedures"]]
        self.assertTrue(min(units) >= 1)

    def test_service_date_is_the_new_york_day_and_los_days(self):
        for e in self.silver["silver_ehr_encounters"]:
            g = self.by_id["gold_ehr_encounters"][e["encounter_id"]]
            day = _ny_day(e["start_ts"])
            los = (
                (_ny_day(e["end_ts"]) - day).days
                if e["encounter_class"] == "inpatient"
                else 0
            )
            with self.subTest(encounter=e["encounter_id"]):
                self.assertEqual(g["service_date"], day)
                self.assertEqual(g["los_days"], los)
                self.assertEqual(g["provider_npi"] is not None, True)

    def test_patients_current_payer_and_derived_columns(self):
        covs = {}
        for c in self.silver["silver_ehr_coverage"]:
            covs.setdefault(c["patient_id"], []).append(c)
        for p in self.silver["silver_ehr_patients"]:
            g = self.by_id["gold_ehr_patients"][p["patient_id"]]
            mine = sorted(
                covs.get(p["patient_id"], []),
                key=lambda c: (
                    -c["start_date"].toordinal(),
                    c["coverage_order"],
                    c["coverage_id"],
                ),
            )
            with self.subTest(patient=p["patient_id"]):
                self.assertEqual(g["payer_id"], mine[0]["payer_id"] if mine else None)
                self.assertEqual(g["plan_id"], mine[0]["plan_id"] if mine else None)
                self.assertEqual(g["birth_year"], p["birth_date"].year)
                self.assertEqual(g["zip5"], p["postal_code"][:5])
                self.assertEqual(g["zip3"], p["postal_code"][:3])

    def test_payers_are_the_five_fictional_ones(self):
        from payer_policy_content import FICTIONAL_PAYERS

        names = sorted(r["payer_name"] for r in self.gold["gold_ehr_payers"])
        self.assertEqual(names, sorted(FICTIONAL_PAYERS))  # C8
        self.assertEqual(
            sorted(r["payer_id"] for r in self.gold["gold_ehr_payers"]),
            sorted(f"payer-{n.lower().replace(' ', '-')}" for n in FICTIONAL_PAYERS),
        )

    def test_corpus_integritys_ehr_closure_sql_counts_zero(self):
        # verify_corpus_integrity.ehr_unknown_codes_sql, the CD line
        # "EHR closure: <n> unknown codes", run on DuckDB.
        self.assertEqual(
            _ehr_closure(self.con),
            {"ICD-10-CM": 0, "CPT/HCPCS": 0, "LOINC": 0, "RxNorm": 0},
        )

    def test_service_line_is_the_department_vocabulary(self):
        from denials_reference_content import SERVICE_LINE_ROWS

        departments = {d for _code, _sl, d, _label in SERVICE_LINE_ROWS}
        for table in ("gold_ehr_encounters", "gold_ehr_providers"):
            with self.subTest(table=table):
                seen = {r["service_line"] for r in self.gold[table]}
                self.assertTrue(seen)
                self.assertLessEqual(seen, departments)


@unittest.skipUnless(_HAVE, "duckdb / sqlglot / pyyaml / faker not installed")
class TestGoldDefinition(unittest.TestCase):
    """The gold SQL text: the 5.2 schema, keys, comments and what it reads."""

    COLUMN = re.compile(
        r"^  (\w+) (\w+(?:\(\d+,\d+\)|<\w+>)?)( NOT NULL)? COMMENT '([^']*)',$", re.M
    )
    # The CLUSTER BY keys, where one is named.
    CLUSTER = {
        "gold_ehr_patients": "patient_id",
        "gold_ehr_encounters": "patient_id, service_date",
        "gold_ehr_conditions": "patient_id",
        "gold_ehr_procedures": "encounter_id",
        "gold_ehr_medications": "patient_id",
        "gold_ehr_observations": "patient_id, loinc_code",
        "gold_ehr_coverage": "patient_id",
        CONTEXT: "patient_id, service_date",
    }

    @classmethod
    def setUpClass(cls):
        cls.sql = {t: _gold_sql(t) for t in GOLD}
        cls.cols = {t: cls.COLUMN.findall(s) for t, s in cls.sql.items()}
        batch, _bid, files, _m = _population()
        cls.con = _run(files)

    @staticmethod
    def _duck(sql_type: str) -> str:
        if sql_type.startswith("ARRAY<"):
            return TestGoldDefinition._duck(sql_type[6:-1]) + "[]"
        return {"STRING": "VARCHAR", "INT": "INTEGER"}.get(sql_type, sql_type)

    def test_the_declared_columns_are_the_query_output_in_order_and_type(self):
        for table in GOLD:
            got = [
                (c[0], c[1]) for c in self.con.execute(f"DESCRIBE {table}").fetchall()
            ]
            want = [(name, self._duck(t)) for name, t, _nn, _c in self.cols[table]]
            with self.subTest(table=table):
                self.assertEqual(got, want)
                if table == CONTEXT:  # derived from gold: no FHIR lineage (5.4)
                    self.assertNotIn("last_updated", [n for n, _t in want])
                    continue
                self.assertEqual(want[-2:], [("last_updated", "TIMESTAMP"),
                                             ("source_batch_id", "VARCHAR")])  # fmt: skip

    def test_each_table_declares_its_primary_key_on_a_not_null_key(self):
        for table, key in GOLD.items():
            sql = self.sql[table]
            with self.subTest(table=table):
                self.assertIn(f"  CONSTRAINT {table}_pk PRIMARY KEY ({key})\n)", sql)
                self.assertEqual(len(re.findall(r"CONSTRAINT \w+ PRIMARY KEY", sql)), 1)
                self.assertEqual(self.cols[table][0][:3], (key, "STRING", " NOT NULL"))
                code = re.sub(r"--[^\n]*|'[^']*'", "", sql)  # comments and COMMENTs
                self.assertNotRegex(code, r"(?i)FOREIGN\s+KEY|\bREFERENCES\b")

    def test_every_not_null_column_has_a_drop_row_expectation(self):
        for table in GOLD:
            sql = self.sql[table]
            not_null = {name for name, _t, nn, _c in self.cols[table] if nn}
            drops = set(
                re.findall(r"EXPECT \((\w+) IS NOT NULL\) ON VIOLATION DROP ROW", sql)
            )
            with self.subTest(table=table):
                self.assertEqual(drops, not_null)
                self.assertEqual(len(_drop_row_expectations(sql)), len(not_null))

    def test_every_column_and_table_has_a_comment(self):
        for table in GOLD:
            sql = self.sql[table]
            body = sql.split(" (\n", 1)[1].split("\n)\n", 1)[0]
            declared = [
                ln for ln in body.splitlines() if not ln.startswith("  CONSTRAINT")
            ]
            (comment,) = re.findall(r"^COMMENT '([^']*)'$", sql, re.M)
            with self.subTest(table=table):
                self.assertEqual(
                    len(declared), len(self.cols[table]), "a column w/o COMMENT"
                )
                self.assertTrue(all(c[3].strip() for c in self.cols[table]))
                for word in ("Purpose:", "Grain:", "Source:", "Refresh:", "Join keys:",
                             "Sensitivity:", "Never granted", "HTEST"):  # fmt: skip
                    self.assertIn(word.lower(), comment.lower())
                if table in self.CLUSTER:
                    self.assertIn(f"\nCLUSTER BY ({self.CLUSTER[table]})\n", sql)

    def test_foreign_keys_named_in_comments_resolve(self):
        cols = {t: {c[0] for c in self.cols[t]} for t in GOLD}
        named = 0
        for table in GOLD:
            for name, _t, _nn, comment in self.cols[table]:
                for parent, key in re.findall(r"FK (gold_ehr_\w+)\.(\w+)", comment):
                    named += 1
                    with self.subTest(fk=f"{table}.{name}"):
                        self.assertIn(parent, GOLD)
                        self.assertIn(key, cols[parent])
        self.assertGreaterEqual(named, 20)

    def test_service_line_carries_fes_department_comment(self):
        for table in ("gold_ehr_encounters", "gold_ehr_providers", CONTEXT):
            (comment,) = [
                c for n, _t, _nn, c in self.cols[table] if n == "service_line"
            ]
            with self.subTest(table=table):
                self.assertIn(SERVICE_LINE_COMMENT, comment)

    def test_gold_reads_only_this_pipeline_and_the_seeded_code_sets(self):
        refs = "|".join(GOLD_REFS)
        allowed = re.compile(
            rf"^(silver_ehr_\w+|gold_ehr_\w+|\$\{{ref_catalog\}}\.\$\{{ref_schema\}}\.({refs}))$"
        )
        for table in GOLD:
            sql = re.sub(r"--[^\n]*", "", self.sql[table])
            ctes = set(re.findall(r"\b(\w+) AS \(\n", sql))
            reads = [
                n
                for n in re.findall(r"\b(?:FROM|JOIN)\s+([\w.${}]+)", sql)
                if n not in ctes
            ]
            with self.subTest(table=table):
                self.assertTrue(reads)
                for name in reads:
                    self.assertRegex(name, allowed)
                    if name.startswith(("silver_", "gold_")):
                        self.assertIn(name, [*SILVER_VIEWS, *GOLD])
                self.assertNotIn(table, reads, "reads itself")

    def test_member_key_is_gold_extraction_labels_expression(self):
        labels = (
            REPO / "pipelines" / "gold" / "gold_extraction_labels.sql"
        ).read_text()
        m = re.search(
            r"substr\(\s*(sha2\(upper\(regexp_replace\(trim\(x\.value\), "
            r"'\[\^A-Za-z0-9\]', ''\)\), 256\)), 1, 16\s*\)",
            labels,
        )
        self.assertIsNotNone(m, "gold_extraction_labels.sql's member digest moved")
        mine = (
            f"substr({m.group(1).replace('x.value', 'member_id')}, 1, 16) AS member_key"
        )
        self.assertIn(mine, self.sql["gold_ehr_coverage"])

    def test_the_claim_formula_is_written_once_in_gold_encounters(self):
        # No view, TVF or content module outside gold
        # rebuilds a claim number from encounter_id. ehrgen.py is the
        # generator's twin of the same formula (claim_id_for, which
        # test_ehrgen pins equal to this SQL), so it is the one exemption.
        self.assertEqual(self.sql["gold_ehr_encounters"].count(CLAIM_ID_SQL), 1)
        needle = "sha2(concat(encounter_id"
        hits = []
        for path in [*REPO.glob("pipelines/**/*.sql"), *REPO.glob("scripts/*.py"),
                     *REPO.glob("synthetic_data/*.py"), *REPO.glob("agent_app/**/*.py")]:  # fmt: skip
            if path.name in ("gold_ehr_encounters.sql", "ehrgen.py"):
                continue
            if needle in path.read_text(encoding="utf-8", errors="replace"):
                hits.append(str(path.relative_to(REPO)))
        self.assertEqual(hits, [])
        for module in ("ehr_governance_sql.py", "create_governance_layer.py",
                       "create_semantic_layer.py"):  # fmt: skip
            with self.subTest(module=module):
                self.assertNotIn("'CLM-", (REPO / "scripts" / module).read_text())


# =============================================================================
# 4. gold_ehr_encounter_context
# =============================================================================
# The 18 columns, in order.
CONTEXT_COLUMNS = [
    ("encounter_id", "STRING"),
    ("patient_id", "STRING"),
    ("service_date", "DATE"),
    ("payer_id", "STRING"),
    ("service_line", "STRING"),
    ("procedure_codes", "ARRAY<STRING>"),
    ("dx_codes", "ARRAY<STRING>"),
    ("age_band", "STRING"),
    ("chronic_condition_count", "INT"),
    ("symptom_onset_date", "DATE"),
    ("symptom_duration_days", "INT"),
    ("pt_visits_prior_90d", "INT"),
    ("nsaid_prior_90d", "BOOLEAN"),
    ("conservative_therapy_days", "INT"),
    ("same_procedure_prior_365d", "INT"),
    ("awv_prior_365d", "INT"),
    ("applicable_policy_ids", "ARRAY<STRING>"),
    ("prior_auth_required", "BOOLEAN"),
]
# The amended C13: LEFT JOIN, in_context, and
# coalesce(..., false), so the NULL therapy days of missing_conservative_therapy
# count as "not compliant" instead of dropping out of count_if.
C13_SQL = """\
SELECT count(*)                                    AS pathway_encounters,
       count(c.encounter_id)                       AS in_context,
       count_if((t.variant = 'compliant') =
                coalesce(c.conservative_therapy_days >= 42
                         AND (c.pt_visits_prior_90d > 0 OR c.nsaid_prior_90d), false)) AS agree
FROM synthetic_ehr_pathways t
LEFT JOIN gold_ehr_encounter_context c ON c.encounter_id = t.gated_encounter_id
WHERE t.pathway = 'lumbar_mri'"""
# C13 as first written (inner JOIN, no coalesce).
C13_AS_WRITTEN_SQL = """\
SELECT count(*) AS pathway_encounters,
       count_if((t.variant = 'compliant') =
                (c.conservative_therapy_days >= 42 AND (c.pt_visits_prior_90d > 0 OR c.nsaid_prior_90d))) AS agree
FROM synthetic_ehr_pathways t
JOIN gold_ehr_encounter_context c ON c.encounter_id = t.gated_encounter_id
WHERE t.pathway = 'lumbar_mri'"""


def _duck(con, sql: str):
    import sqlglot

    return con.execute(
        sqlglot.transpile(sql, read="databricks", write="duckdb")[0]
    ).fetchall()


def _policies() -> list[dict]:
    import seed_reference_data as seed

    (entry,) = [e for e in seed.seed_tables() if e["name"] == "ref_payer_policy"]
    names = [c for c, _t in entry["columns"]]
    rows = [dict(zip(names, r)) for r in entry["rows"]]
    return [
        {**r, "effective_date": dt.date.fromisoformat(r["effective_date"])}
        for r in rows
    ]


class TestContextDefinition(unittest.TestCase):
    """The SQL text's own rules."""

    @classmethod
    def setUpClass(cls):
        cls.sql = _gold_sql(CONTEXT)
        cls.code = re.sub(r"--[^\n]*|'[^']*'", "", cls.sql)

    def test_the_columns_are_spec_5_4s_in_order(self):
        got = [(n, t) for n, t, _nn, _c in TestGoldDefinition.COLUMN.findall(self.sql)]
        self.assertEqual(got, CONTEXT_COLUMNS)
        pk = "  CONSTRAINT gold_ehr_encounter_context_pk PRIMARY KEY (encounter_id)\n)"
        self.assertIn(pk, self.sql)

    def test_it_is_deterministic(self):
        # Age on the service date, not today: the MV gives the same
        # rows on every refresh of the same gold tables.
        for word in ("current_date", "current_timestamp", "now(", "rand", "uuid"):
            with self.subTest(word=word):
                self.assertNotIn(word, self.code.lower())

    def test_the_age_ladder_is_the_secure_views(self):
        import ehr_governance_sql as ehr

        mine = re.findall(r"WHEN e\.age_years >= (\d+) THEN '([^']+)'", self.sql)
        theirs = re.findall(r"WHEN age_years >= (\d+) THEN '([^']+)'", ehr._AGE_BAND)
        self.assertEqual(mine, theirs)
        self.assertEqual(mine[-1], ("0", "0-17"))
        self.assertEqual(len(mine), 6)

    def test_the_policy_codes_are_parsed_as_the_denials_feed_parses_them(self):
        # The denials feed's rule, so the EHR and the feed populations agree
        # on when a policy applies.
        feed = (
            REPO / "pipelines/denials/bronze/bronze_remit_feed_synth.sql"
        ).read_text(encoding="utf-8")
        parse = (
            "    SELECT payer, policy_id, policy_type, CAST(effective_date AS DATE) "
            "AS effective_date,\n      explode(split(related_codes, ',')) AS code\n"
            "    FROM ${ref_catalog}.${ref_schema}.ref_payer_policy\n  ) p\n"
        )
        self.assertIn(parse, feed)
        self.assertIn(parse, self.sql)
        self.assertIn("trim(p.code) AS code", feed)
        self.assertIn("trim(p.code) AS code", self.sql)
        self.assertIn("pc.effective_date <= e.service_date", self.sql)


# ---- hand-built gold rows ---------------------------------------------------
_HAND_TABLES = {
    "gold_ehr_encounters": "encounter_id VARCHAR, patient_id VARCHAR, "
    "episode_id VARCHAR, service_date DATE, payer_id VARCHAR, service_line VARCHAR, "
    "primary_dx_code VARCHAR, dx_codes VARCHAR[]",
    "gold_ehr_patients": "patient_id VARCHAR, birth_date DATE",
    "gold_ehr_procedures": "encounter_id VARCHAR, patient_id VARCHAR, "
    "cpt_hcpcs_code VARCHAR, is_visit_code BOOLEAN",
    "gold_ehr_medications": "patient_id VARCHAR, encounter_id VARCHAR, "
    "drug_class VARCHAR, authored_on DATE, start_date DATE, end_date DATE",
    "gold_ehr_conditions": "patient_id VARCHAR, icd10_code VARCHAR, "
    "is_chronic BOOLEAN, onset_date DATE, abatement_date DATE",
    "gold_ehr_payers": "payer_id VARCHAR, payer_name VARCHAR",
}
D = dt.date(2026, 6, 1)  # every payer policy is in effect by then
VISIT_CODES = {"99213", "99214", "99396", "G0438", "G0439"}


def _day(offset: int) -> dt.date:
    return D + dt.timedelta(days=offset)


class _Hand:
    """A few patients' gold rows, then the real context SQL over them."""

    def __init__(self):
        self.rows = {t: [] for t in _HAND_TABLES}
        self.rows["gold_ehr_payers"] = [
            ("py-vd", "Veridane"),
            ("py-ok", "Oakhollow"),
            ("py-sh", "Silver Harbor"),
        ]
        self.patients = set()

    def enc(
        self,
        eid,
        pid,
        offset,
        codes=(),
        *,
        episode="ep-1",
        payer="py-vd",
        dx=("M54.50",),
        birth=dt.date(1970, 1, 1),
    ):
        if pid not in self.patients:
            self.patients.add(pid)
            self.rows["gold_ehr_patients"].append((pid, birth))
        primary = dx[0] if dx else None
        self.rows["gold_ehr_encounters"].append(
            (eid, pid, episode, _day(offset), payer, "Primary Care", primary, list(dx))
        )
        for code in codes:
            self.rows["gold_ehr_procedures"].append(
                (eid, pid, code, code in VISIT_CODES)
            )
        return eid

    def med(self, pid, eid, authored, start=None, end=None, drug_class="NSAID"):
        first = _day(start if start is not None else authored)
        last = None if end is None else _day(end)
        self.rows["gold_ehr_medications"].append(
            (pid, eid, drug_class, _day(authored), first, last)
        )

    def cond(self, pid, code, onset, abated=None, chronic=False):
        self.rows["gold_ehr_conditions"].append(
            (pid, code, chronic, _day(onset), None if abated is None else _day(abated))
        )

    def build(self) -> dict[str, dict]:
        import duckdb

        self.con = con = duckdb.connect()
        for table, cols in _HAND_TABLES.items():
            con.execute(f"CREATE TABLE {table} ({cols})")
            if self.rows[table]:
                marks = ", ".join("?" for _ in cols.split(", "))
                con.executemany(
                    f"INSERT INTO {table} VALUES ({marks})", self.rows[table]
                )
        _seed_refs(con, ("ref_payer_policy",))
        _build(con, CONTEXT)
        return {r["encounter_id"]: r for r in _rows(con, CONTEXT)}


@unittest.skipUnless(_HAVE, "duckdb / sqlglot / pyyaml / faker not installed")
class TestContextRules(unittest.TestCase):
    """Each column's rule at its boundaries, on hand-built rows
    through the real SQL."""

    def test_pt_visits_count_1_to_90_days_before(self):
        h = _Hand()
        for off in (-91, -90, -1):
            h.enc(f"pt{off}", "p1", off, ["97110"])
        h.enc("pt-same-day", "p1", 0, ["97110"])
        h.enc("mri", "p1", 0, ["72148"])
        h.enc("other-patient", "p2", -10, ["97110"])
        ctx = h.build()
        self.assertEqual(ctx["mri"]["pt_visits_prior_90d"], 2)  # -90 and -1
        self.assertEqual(ctx["pt-90"]["pt_visits_prior_90d"], 1)  # -91 only
        self.assertEqual(ctx["other-patient"]["pt_visits_prior_90d"], 0)

    def test_awv_and_same_procedure_count_1_to_364_days_before(self):
        h = _Hand()
        for off in (-365, -364):
            h.enc(f"awv{off}", "p1", off, ["G0439"])
            h.enc(f"mri{off}", "p1", off, ["72148", "99213"])
        h.enc("visit-only", "p1", -10, ["99213"])
        h.enc("awv-same-day", "p1", 0, ["G0439"])
        h.enc("mri-same-day", "p1", 0, ["72148"])
        gated = h.enc("gated", "p1", 0, ["72148", "99213", "G0439"])
        ctx = h.build()
        self.assertEqual(ctx[gated]["awv_prior_365d"], 1)
        # 72148 at -364 only: the 99213 visits don't count, the same-day 72148
        # is another encounter on the same day, so it doesn't either.
        self.assertEqual(ctx[gated]["same_procedure_prior_365d"], 1)
        self.assertEqual(ctx["visit-only"]["same_procedure_prior_365d"], 0)
        self.assertEqual(ctx["mri-364"]["same_procedure_prior_365d"], 1)  # -365
        self.assertEqual(ctx["mri-365"]["same_procedure_prior_365d"], 0)
        self.assertEqual(ctx["awv-364"]["awv_prior_365d"], 1)  # -365

    def test_nsaid_in_effect_1_to_90_days_before(self):
        h = _Hand()
        cases = {  # patient: (authored, start, end) -> expected
            "ended-91": ((-120, -120, -91), False),
            "ended-90": ((-120, -120, -90), True),
            "chronic": ((-400, -400, 30), True),
            "open-ended": ((-400, -400, None), True),
            "starts-today": ((0, 0, 30), False),
            "starts-tomorrow": ((1, 1, 30), False),
        }
        for pid, ((authored, start, end), _want) in cases.items():
            h.enc(f"{pid}-order", pid, authored)
            h.med(pid, f"{pid}-order", authored, start, end)
            h.enc(f"{pid}-gated", pid, 0, ["72148"])
        h.enc("acetaminophen", "p9", 0, ["72148"])
        h.med("p9", "acetaminophen", -10, end=20, drug_class="Analgesic")
        ctx = h.build()
        for pid, (_dates, want) in cases.items():
            with self.subTest(case=pid):
                self.assertIs(ctx[f"{pid}-gated"]["nsaid_prior_90d"], want)
        self.assertIs(ctx["acetaminophen"]["nsaid_prior_90d"], False)

    def test_conservative_therapy_days_run_from_the_episodes_first_therapy(self):
        h = _Hand()
        h.enc("pt", "p1", -50, ["97110"], episode="ep-back")
        h.enc("nsaid", "p1", -45, ["99213"], episode="ep-back")
        h.med("p1", "nsaid", -45, end=-15)
        h.enc("other-episode-pt", "p1", -200, ["97110"], episode="ep-knee")
        h.enc("mri", "p1", 0, ["72148"], episode="ep-back")
        h.enc("nsaid-first", "p2", -70, ["99213"], episode="ep-2")
        h.med("p2", "nsaid-first", -70, end=-40)
        h.enc("pt-later", "p2", -30, ["97110"], episode="ep-2")
        h.enc("mri2", "p2", 0, ["72148"], episode="ep-2")
        h.enc("untreated", "p3", 0, ["72148"], episode="ep-3")
        h.enc("after", "p4", 0, ["72148"], episode="ep-4")
        h.enc("pt-after", "p4", 5, ["97110"], episode="ep-4")
        ctx = h.build()
        self.assertEqual(ctx["mri"]["conservative_therapy_days"], 50)
        self.assertEqual(ctx["mri2"]["conservative_therapy_days"], 70)
        self.assertIsNone(ctx["untreated"]["conservative_therapy_days"])
        self.assertIsNone(ctx["after"]["conservative_therapy_days"], "therapy later")
        self.assertEqual(ctx["pt-after"]["conservative_therapy_days"], 0)

    def test_policies_follow_the_payer_the_codes_and_the_effective_date(self):
        # POL-VD-PA-014 (prior auth on 72148) takes effect 2026-02-15;
        # POL-VD-MRI-001 (medical necessity, 72148 and M54.5x) on 2026-01-01.
        pol = {p["policy_id"]: p for p in _policies()}
        self.assertEqual(pol["POL-VD-PA-014"]["effective_date"], dt.date(2026, 2, 15))
        self.assertEqual(pol["POL-VD-MRI-001"]["effective_date"], dt.date(2026, 1, 1))
        h = _Hand()
        before = (dt.date(2026, 2, 14) - D).days
        h.enc("before", "p1", before, ["72148"])
        h.enc("on-the-day", "p1", before + 1, ["72148"])
        h.enc("in-2025", "p1", (dt.date(2025, 12, 31) - D).days, ["72148"])
        h.enc("no-payer", "p2", 0, ["72148"], payer=None)
        h.enc("other-payer", "p3", 0, ["72148"], payer="py-sh", dx=("R51.9",))
        # POL-OK-PT-021 lists 97110 and M54.50: prior auth on the procedure
        # only, so a dx-only overlap lists the policy without requiring PA.
        h.enc("ok-dx-only", "p4", 0, ["99213"], payer="py-ok")
        h.enc("ok-pt", "p4", 1, ["97110"], payer="py-ok", dx=("R51.9",))
        h.enc("no-codes", "p5", 0, [], dx=())
        ctx = h.build()
        got = {
            e: (r["applicable_policy_ids"], r["prior_auth_required"])
            for e, r in ctx.items()
        }
        self.assertEqual(got["before"], (["POL-VD-MRI-001"], False))
        self.assertEqual(got["on-the-day"], (["POL-VD-MRI-001", "POL-VD-PA-014"], True))
        self.assertEqual(got["in-2025"], ([], False))
        self.assertEqual(got["no-payer"], ([], False))
        self.assertEqual(got["ok-dx-only"], (["POL-OK-PT-021"], False))
        self.assertEqual(got["ok-pt"], (["POL-OK-PT-021"], True))
        self.assertEqual(got["no-codes"], ([], False))
        self.assertEqual(got["other-payer"], ([], False))  # Silver Harbor
        self.assertEqual(ctx["no-codes"]["procedure_codes"], [])

    def test_age_band_is_the_age_on_the_service_date(self):
        h = _Hand()
        h.enc("seventeen", "p1", 0, birth=dt.date(2008, 6, 2))
        h.enc("eighteen-today", "p2", 0, birth=dt.date(2008, 6, 1))
        h.enc("ten", "p3", 0, birth=dt.date(2016, 1, 1))
        h.enc("sixty-five-tomorrow", "p4", 0, birth=dt.date(1961, 6, 2))
        h.enc("eighty", "p5", 0, birth=dt.date(1946, 6, 1))
        h.enc("no-birth-date", "p6", 0, birth=None)
        ctx = h.build()
        bands = {e: r["age_band"] for e, r in ctx.items()}
        self.assertEqual(
            bands,
            {
                "seventeen": "0-17",
                "eighteen-today": "18-34",
                "ten": "0-17",
                "sixty-five-tomorrow": "50-64",
                "eighty": "80+",
                "no-birth-date": None,
            },
        )

    def test_symptom_onset_uses_the_3_character_category_of_active_conditions(self):
        h = _Hand()
        h.cond("p1", "M54.5", -40)
        h.cond("p1", "M54.50", -30)
        h.cond("p1", "M54.9", -400, abated=-100)  # abated before the visit
        h.cond("p1", "M17.11", -900, chronic=True)  # same body system, other category
        h.cond("p1", "E11.9", -800, chronic=True)
        h.cond("p1", "I10", -700, abated=-1, chronic=True)  # abated
        h.cond("p1", "E78.5", 10, chronic=True)  # not yet
        h.enc("mri", "p1", 0, ["72148"], dx=("M54.50", "E11.9"))
        h.enc("no-match", "p2", 0, ["99213"], dx=("R51.9",))
        ctx = h.build()
        self.assertEqual(ctx["mri"]["symptom_onset_date"], _day(-40))
        self.assertEqual(ctx["mri"]["symptom_duration_days"], 40)
        self.assertEqual(ctx["mri"]["chronic_condition_count"], 2)  # M17.11, E11.9
        self.assertIsNone(ctx["no-match"]["symptom_onset_date"])
        self.assertIsNone(ctx["no-match"]["symptom_duration_days"])
        self.assertEqual(ctx["no-match"]["chronic_condition_count"], 0)

    def test_amended_c13_counts_the_rows_the_first_text_drops(self):
        # (a) An MRI whose episode has no therapy (NULL days) while a
        # 97110 visit in ANOTHER episode is inside 90 days: as first written,
        # NULL AND TRUE is NULL and count_if drops it; coalesce counts it as
        # not compliant. (b) A pathway whose gated encounter has no context row:
        # the inner JOIN drops it; the LEFT JOIN's in_context shows it.
        h = _Hand()
        h.enc("knee-pt", "p1", -10, ["97110"], episode="ep-knee")
        h.enc("mri", "p1", 0, ["72148"], episode="ep-back")
        ctx = h.build()
        self.assertIsNone(ctx["mri"]["conservative_therapy_days"])
        self.assertEqual(ctx["mri"]["pt_visits_prior_90d"], 1)
        h.con.execute(
            "CREATE TABLE synthetic_ehr_pathways AS SELECT * FROM (VALUES "
            "('lumbar_mri', 'missing_conservative_therapy', 'mri'), "
            "('lumbar_mri', 'compliant', 'not-in-context')) "
            "AS t(pathway, variant, gated_encounter_id)"
        )
        ((n, agree),) = _duck(h.con, C13_AS_WRITTEN_SQL)
        # sqlglot writes count_if as a SUM for DuckDB, NULL over no TRUE row
        # (Spark's count_if gives 0).
        self.assertEqual((n, agree or 0), (1, 0))
        self.assertEqual(_duck(h.con, C13_SQL), [(2, 1, 1)])

    def test_procedure_codes_are_distinct_and_sorted_with_visit_codes(self):
        h = _Hand()
        h.enc("e1", "p1", 0, ["99213", "72148", "72148", "97110"])
        ctx = h.build()
        self.assertEqual(ctx["e1"]["procedure_codes"], ["72148", "97110", "99213"])
        self.assertEqual(ctx["e1"]["dx_codes"], ["M54.50"])


@functools.lru_cache(maxsize=1)
def _context_population():
    """200 patients: enough for every lumbar_mri and annual_wellness variant
    (the 25-patient one has a single compliant lumbar MRI)."""
    import ehrgen

    batch = ehrgen.build_population(200, seed=SEED, as_of=AS_OF)
    con = _run(_batch_files(batch, ehrgen.batch_id_for(GENERATED_AT, SEED)))
    con.execute(
        "CREATE TABLE synthetic_ehr_pathways (pathway VARCHAR, variant VARCHAR, "
        "gated_encounter_id VARCHAR)"
    )
    con.executemany(
        "INSERT INTO synthetic_ehr_pathways VALUES (?, ?, ?)",
        [(p["pathway"], p["variant"], p["gated_encounter_id"]) for p in batch.pathways],
    )
    return batch, con


def _oracle(con) -> dict[str, dict]:
    """Every context column recomputed in Python from the gold rows, by the
    rules in the SQL file's header."""
    from collections import defaultdict

    days = dt.timedelta
    enc = _rows(con, "gold_ehr_encounters")
    by_enc = {e["encounter_id"]: e for e in enc}
    birth = {p["patient_id"]: p["birth_date"] for p in _rows(con, "gold_ehr_patients")}
    payer = {y["payer_id"]: y["payer_name"] for y in _rows(con, "gold_ehr_payers")}
    billed = defaultdict(list)  # patient -> (encounter, day, code, visit, episode)
    codes = defaultdict(set)
    for x in _rows(con, "gold_ehr_procedures"):
        if x["cpt_hcpcs_code"] is None:
            continue
        e = by_enc[x["encounter_id"]]
        code = x["cpt_hcpcs_code"]
        row = (e["encounter_id"], e["service_date"], code, x["is_visit_code"])
        billed[e["patient_id"]].append((*row, e["episode_id"]))
        codes[e["encounter_id"]].add(code)
    nsaids = defaultdict(list)
    for m in _rows(con, "gold_ehr_medications"):
        if m["drug_class"] == "NSAID":
            ep = by_enc.get(m["encounter_id"], {}).get("episode_id")
            nsaids[m["patient_id"]].append({**m, "episode_id": ep})
    conds = defaultdict(list)
    for c in _rows(con, "gold_ehr_conditions"):
        conds[c["patient_id"]].append(c)
    policies = [
        {**p, "codes": {c.strip() for c in p["related_codes"].split(",")}}
        for p in _policies()
    ]
    ladder = ((80, "80+"), (65, "65-79"), (50, "50-64"), (35, "35-49"))
    ladder += ((18, "18-34"), (0, "0-17"))

    def encounters_billing(mine, wanted, first: dt.date, last: dt.date) -> int:
        """Distinct encounters in `mine` billing a code in `wanted`, first..last."""
        return len(
            {i for i, day, c, _v, _ep in mine if c in wanted and first <= day <= last}
        )

    def in_effect(m, d: dt.date) -> bool:
        start = m["start_date"] or m["authored_on"]
        ended = m["end_date"] is not None and m["end_date"] < d - days(90)
        return start is not None and start < d and not ended

    out = {}
    for e in enc:
        eid, d, pid, ep = (
            e["encounter_id"],
            e["service_date"],
            e["patient_id"],
            e["episode_id"],
        )
        mine = billed[pid]
        others = [row for row in mine if row[0] != eid]
        b = birth.get(pid)
        age = None
        if b is not None:
            age = d.year - b.year - ((d.month, d.day) < (b.month, b.day))
        active = [
            c
            for c in conds[pid]
            if c["onset_date"] is not None
            and c["onset_date"] <= d
            and (c["abatement_date"] is None or c["abatement_date"] >= d)
        ]
        primary = e["primary_dx_code"]
        onsets = [
            c["onset_date"]
            for c in active
            if primary is not None and c["icd10_code"][:3] == primary[:3]
        ]
        onset = min(onsets) if onsets else None
        therapy = [
            r[1] for r in mine if r[2] == "97110" and ep is not None and r[4] == ep
        ]
        therapy += [
            m["authored_on"]
            for m in nsaids[pid]
            if ep is not None and m["episode_id"] == ep and m["authored_on"] is not None
        ]
        therapy = [t for t in therapy if t <= d]
        procs = codes[eid]
        non_visit = {r[2] for r in mine if r[0] == eid and not r[3]}
        enc_codes = procs | set(e["dx_codes"] or [])
        payer_name = payer.get(e["payer_id"]) if e["payer_id"] is not None else None
        applicable = [
            p
            for p in policies
            if payer_name is not None
            and p["payer"] == payer_name
            and p["effective_date"] <= d
            and p["codes"] & enc_codes
        ]
        out[eid] = {
            "encounter_id": eid,
            "patient_id": pid,
            "service_date": d,
            "payer_id": e["payer_id"],
            "service_line": e["service_line"],
            "procedure_codes": sorted(procs),
            "dx_codes": e["dx_codes"],
            "age_band": next(
                (band for low, band in ladder if age is not None and age >= low), None
            ),
            "chronic_condition_count": len(
                {c["icd10_code"] for c in active if c["is_chronic"]}
            ),
            "symptom_onset_date": onset,
            "symptom_duration_days": None if onset is None else (d - onset).days,
            "pt_visits_prior_90d": encounters_billing(
                mine, {"97110"}, d - days(90), d - days(1)
            ),
            "nsaid_prior_90d": any(in_effect(m, d) for m in nsaids[pid]),
            "conservative_therapy_days": (d - min(therapy)).days if therapy else None,
            "same_procedure_prior_365d": encounters_billing(
                others, non_visit, d - days(364), d - days(1)
            ),
            "awv_prior_365d": encounters_billing(
                mine, {"G0439"}, d - days(364), d - days(1)
            ),
            "applicable_policy_ids": sorted({p["policy_id"] for p in applicable}),
            "prior_auth_required": any(
                p["policy_type"] == "prior_authorization" and p["codes"] & procs
                for p in applicable
            ),
        }
    return out


@unittest.skipUnless(_HAVE, "duckdb / sqlglot / pyyaml / faker not installed")
class TestContextOnThePopulation(unittest.TestCase):
    """The context on a generated 200-patient population: the Python oracle,
    and the generator's own ground truth (C13, AWV)."""

    @classmethod
    def setUpClass(cls):
        cls.batch, cls.con = _context_population()
        cls.ctx = {r["encounter_id"]: r for r in _rows(cls.con, CONTEXT)}
        cls.lumbar = [p for p in cls.batch.pathways if p["pathway"] == "lumbar_mri"]

    def test_one_row_per_gold_encounter(self):
        (n,) = self.con.execute("SELECT count(*) FROM gold_ehr_encounters").fetchone()
        self.assertGreater(n, 1000)
        self.assertEqual(len(self.ctx), n)
        self.assertEqual(
            self.con.execute(f"SELECT count(*) FROM {CONTEXT}").fetchone()[0], n
        )

    def test_every_column_equals_the_python_oracle(self):
        want = _oracle(self.con)
        self.assertEqual(set(self.ctx), set(want))
        for col, _t in CONTEXT_COLUMNS:
            with self.subTest(column=col):
                diff = [e for e in want if self.ctx[e][col] != want[e][col]]
                self.assertEqual(diff[:5], [], f"{len(diff)} encounters differ")
        # The oracle is only worth something if each rule fires somewhere.
        rows = list(self.ctx.values())
        counts = ("pt_visits_prior_90d", "same_procedure_prior_365d", "awv_prior_365d")
        for col in (*counts, "chronic_condition_count"):
            with self.subTest(fires=col):
                self.assertTrue(any(r[col] for r in rows))
        for col in ("nsaid_prior_90d", "prior_auth_required"):
            with self.subTest(fires=col):
                self.assertTrue(any(r[col] for r in rows))
                self.assertFalse(all(r[col] for r in rows))
        self.assertTrue(any(r["age_band"] == "0-17" for r in rows))
        self.assertTrue(any(r["payer_id"] is None for r in rows))
        self.assertTrue(any(r["conservative_therapy_days"] is None for r in rows))

    def test_qa_c13_as_amended_agrees_on_every_lumbar_mri(self):
        variants = {p["variant"] for p in self.lumbar}
        self.assertEqual(
            variants, {"compliant", "missing_conservative_therapy", "early_imaging"}
        )
        ((n, in_context, agree),) = _duck(self.con, C13_SQL)
        self.assertEqual((n, in_context, agree), (len(self.lumbar),) * 3)

    def test_missing_therapy_mris_have_no_therapy_days_and_no_prior_therapy(self):
        # The rules read NULL as "under 6 weeks": the variant has no NSAID and
        # no PT anywhere in its window (ehrgen _lumbar_mri).
        missing = [
            p for p in self.lumbar if p["variant"] == "missing_conservative_therapy"
        ]
        self.assertTrue(missing)
        for p in missing:
            r = self.ctx[p["gated_encounter_id"]]
            with self.subTest(instance=p["pathway_instance_id"]):
                self.assertIsNone(r["conservative_therapy_days"])
                self.assertEqual(r["pt_visits_prior_90d"], 0)
                self.assertIs(r["nsaid_prior_90d"], False)

    def test_awv_prior_365d_marks_exactly_the_repeat_variant(self):
        awv = [p for p in self.batch.pathways if p["pathway"] == "annual_wellness"]
        self.assertEqual(
            {p["variant"] for p in awv}, {"yearly", "repeat_within_12_months"}
        )
        for p in awv:
            with self.subTest(instance=p["pathway_instance_id"]):
                self.assertEqual(
                    self.ctx[p["gated_encounter_id"]]["awv_prior_365d"] > 0,
                    p["variant"] == "repeat_within_12_months",
                )

    def test_appendix_d_d7_counts_the_two_non_compliant_variants(self):
        ((mri, under),) = _duck(
            self.con,
            "SELECT count(*) AS lumbar_mri_encounters, count_if("
            "conservative_therapy_days IS NULL OR conservative_therapy_days < 42) "
            f"AS under_6_weeks FROM {CONTEXT} WHERE array_contains(procedure_codes, "
            "'72148')",
        )
        self.assertEqual(mri, len(self.lumbar))
        self.assertEqual(under, sum(p["variant"] != "compliant" for p in self.lumbar))

    def test_pt_over_12_gated_visits_see_their_twelve_visits(self):
        pt12 = [p for p in self.batch.pathways if p["pathway"] == "pt_over_12"]
        self.assertTrue(pt12)
        for p in pt12:
            with self.subTest(instance=p["pathway_instance_id"]):
                self.assertEqual(
                    self.ctx[p["gated_encounter_id"]]["pt_visits_prior_90d"], 12
                )


if __name__ == "__main__":
    unittest.main()
