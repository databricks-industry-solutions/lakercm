"""The synthetic EHR generator and its notebook.

synthetic_data/ehrgen.py builds a seeded, Synthea-shaped FHIR R4 population and
daily increments; synthetic_data/generate_ehr.py lands them in the ehr_input
volume and appends the manifest and pathway ground truth. Pinned here:

  * determinism: the same inputs give byte-identical NDJSON;
  * ids: the documented formats, no collisions, none derived from an identifier;
  * FHIR shape: every resource carries resourceType, id, meta.lastUpdated and
    HTEST, each type has its fields, and every reference resolves inside the
    batch (plus the state, for an increment);
  * the closed world: codes, payers and plans come from the reference content,
    no real insurer appears anywhere, and no NPI passes the check digit;
  * distributions over 2,000 patients, against the target distributions;
  * time: periods, onsets, medication and observation times, coverage;
  * the cap and the ledger fail closed;
  * claim_id_for and member_key equal their SQL, run on DuckDB;
  * the notebook, run with the Databricks runtime stubbed against a temp volume.

Run from the repo root:
    python -m pytest scripts/tests/test_ehrgen.py
"""

from __future__ import annotations

import collections
import datetime as dt
import functools
import importlib.util
import json
import re
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "scripts"))
sys.path.insert(0, str(REPO / "synthetic_data"))

import corpus  # noqa: E402
import docgen  # noqa: E402
import identifiers  # noqa: E402
from claims_reference_content import PAYER_IDS, PLAN_ROWS  # noqa: E402
from ehr_reference_content import LOINC_ROWS, RXNORM_ROWS  # noqa: E402
from payer_policy_content import FICTIONAL_PAYERS  # noqa: E402
from seed_reference_data import CPT_HCPCS_ROWS, ICD10_ROWS  # noqa: E402

_HAVE_FAKER = importlib.util.find_spec("faker") is not None
_HAVE_SQL = all(importlib.util.find_spec(m) for m in ("duckdb", "sqlglot"))

if _HAVE_FAKER:
    import ehrgen  # noqa: E402

NOTEBOOK = REPO / "synthetic_data" / "generate_ehr.py"
GOLD_EXTRACTION_LABELS = REPO / "pipelines" / "gold" / "gold_extraction_labels.sql"
AS_OF = dt.date(2026, 12, 10)
RUN_DATE = AS_OF + dt.timedelta(days=1)
BIG = 2000  # the distribution tests' population (8.1.1)

# The claim id SQL, read out of gold_ehr_encounters.sql (the only place it
# is written), as member_key's is read out of
# gold_extraction_labels.sql below.
GOLD_EHR_ENCOUNTERS = REPO / "pipelines" / "ehr" / "gold" / "gold_ehr_encounters.sql"
_CLAIM_MATCH = re.search(
    r"concat\('CLM-', upper\(substr\(sha2\(concat\(encounter_id, '#1'\), 256\), 1, 12\)\)\)",
    GOLD_EHR_ENCOUNTERS.read_text(encoding="utf-8"),
)
assert _CLAIM_MATCH, "gold_ehr_encounters.sql's claim id formula moved"
CLAIM_ID_SQL = _CLAIM_MATCH.group(0)

ID_FORMATS = {
    "Patient": r"pt-[0-9a-f]{12}",
    "Practitioner": r"prv-[0-9a-f]{12}",
    "PractitionerRole": r"role-[0-9a-f]{12}",
    "Organization": r"(org-[0-9a-f]{12}|payer-[a-z]+(-[a-z]+)*)",
    "InsurancePlan": r"plan-[a-z]+(-[a-z]+)*-(ppo|hmo|epo)",
    "Coverage": r"cov-[0-9a-f]{12}",
    "EpisodeOfCare": r"ep-[0-9a-f]{12}",
    "Encounter": r"enc-[0-9a-f]{12}",
    "Condition": r"cond-[0-9a-f]{12}",
    "Procedure": r"proc-[0-9a-f]{12}",
    "MedicationRequest": r"med-[0-9a-f]{12}",
    "Observation": r"obs-[0-9a-f]{12}",
}

# The fields each type carries (beyond resourceType, id, meta).
REQUIRED = {
    "Patient": ("identifier", "name", "gender", "birthDate", "address"),
    "Practitioner": ("identifier", "name", "active"),
    "PractitionerRole": ("practitioner", "organization", "specialty", "code"),
    "Organization": ("name", "type", "address"),
    "InsurancePlan": ("name", "type", "ownedBy", "status"),
    "Coverage": (
        "subscriberId",
        "identifier",
        "beneficiary",
        "payor",
        "class",
        "relationship",
        "order",
        "period",
        "status",
    ),
    "EpisodeOfCare": ("status", "type", "patient", "period"),
    "Encounter": (
        "class",
        "type",
        "serviceType",
        "subject",
        "participant",
        "period",
        "reasonCode",
        "diagnosis",
        "serviceProvider",
        "status",
    ),
    "Condition": (
        "category",
        "code",
        "subject",
        "clinicalStatus",
        "onsetDateTime",
        "recordedDate",
    ),
    "Procedure": (
        "code",
        "subject",
        "encounter",
        "performedDateTime",
        "performer",
        "reasonCode",
        "extension",
        "status",
    ),
    "MedicationRequest": (
        "medicationCodeableConcept",
        "subject",
        "encounter",
        "authoredOn",
        "requester",
        "reasonCode",
        "status",
        "intent",
    ),
    "Observation": ("category", "code", "subject", "encounter", "effectiveDateTime"),
}


@functools.lru_cache(maxsize=None)
def population(size: int = 300, seed: int = 20261210, months: int = 18):
    return ehrgen.build_population(size, seed=seed, as_of=AS_OF, history_months=months)


@functools.lru_cache(maxsize=None)
def increment(seed: int = 7):
    state = ehrgen.state_from_batches(population(), run_date=RUN_DATE)
    return ehrgen.build_increment(
        state,
        seed=seed,
        run_date=RUN_DATE,
        encounters=40,
        new_patients=5,
        population_seed=20261210,
    )


def _all(batch):
    for rtype in ehrgen.RESOURCE_TYPES:
        for res in batch.resources.get(rtype, ()):
            yield rtype, res


def _references(node):
    if isinstance(node, dict):
        for key, value in node.items():
            if key == "reference" and isinstance(value, str):
                yield value
            else:
                yield from _references(value)
    elif isinstance(node, list):
        for item in node:
            yield from _references(item)


def _codings(node, system=None):
    if isinstance(node, dict):
        if (
            "system" in node
            and "code" in node
            and (system is None or node["system"] == system)
        ):
            yield node
        for value in node.values():
            yield from _codings(value, system)
    elif isinstance(node, list):
        for item in node:
            yield from _codings(item, system)


def _ts(text: str) -> dt.datetime:
    return dt.datetime.strptime(text, "%Y-%m-%dT%H:%M:%SZ").replace(
        tzinfo=dt.timezone.utc
    )


def _units(proc) -> int:
    return next(
        e["valueInteger"]
        for e in proc["extension"]
        if e["url"] == ehrgen.BILLING_UNITS_URL
    )


@unittest.skipUnless(_HAVE_FAKER, "faker not installed")
class TestDeterminism(unittest.TestCase):
    def test_the_same_population_inputs_give_byte_identical_ndjson(self):
        a = ehrgen.build_population(120, seed=11, as_of=AS_OF, history_months=12)
        b = ehrgen.build_population(120, seed=11, as_of=AS_OF, history_months=12)
        self.assertEqual(ehrgen.to_ndjson(a), ehrgen.to_ndjson(b))
        self.assertEqual(a.pathways, b.pathways)

    def test_another_seed_or_date_gives_another_population(self):
        base = ehrgen.to_ndjson(
            ehrgen.build_population(60, seed=11, as_of=AS_OF, history_months=6)
        )
        for kwargs in ({"seed": 12, "as_of": AS_OF}, {"seed": 11, "as_of": RUN_DATE}):
            with self.subTest(**{k: str(v) for k, v in kwargs.items()}):
                other = ehrgen.build_population(60, history_months=6, **kwargs)
                self.assertNotEqual(ehrgen.to_ndjson(other), base)

    def test_the_same_increment_seed_and_state_give_the_same_increment(self):
        state_a = ehrgen.state_from_batches(population(), run_date=RUN_DATE)
        state_b = ehrgen.state_from_batches(population(), run_date=RUN_DATE)
        kw = dict(run_date=RUN_DATE, encounters=15, new_patients=3, population_seed=1)
        a = ehrgen.build_increment(state_a, seed=5, **kw)
        b = ehrgen.build_increment(state_b, seed=5, **kw)
        self.assertEqual(ehrgen.to_ndjson(a), ehrgen.to_ndjson(b))
        c = ehrgen.build_increment(state_a, seed=6, **kw)
        self.assertNotEqual(ehrgen.to_ndjson(c), ehrgen.to_ndjson(a))

    def test_ndjson_is_one_sorted_compact_resource_per_line(self):
        for rtype, text in ehrgen.to_ndjson(population()).items():
            lines = text.splitlines()
            self.assertEqual(len(lines), len(population().resources[rtype]))
            self.assertTrue(text.endswith("\n"))
            first = json.loads(lines[0])
            self.assertEqual(
                lines[0], json.dumps(first, sort_keys=True, separators=(",", ":"))
            )

    def test_only_non_empty_types_are_written(self):
        files = ehrgen.to_ndjson(increment())
        self.assertNotIn("Practitioner", files)  # increments add no provider
        self.assertEqual(
            set(ehrgen.to_ndjson(population())), set(ehrgen.RESOURCE_TYPES)
        )


@unittest.skipUnless(_HAVE_FAKER, "faker not installed")
class TestIds(unittest.TestCase):
    def test_formats_match_spec_5_1(self):
        for batch in (population(), increment()):
            for rtype, res in _all(batch):
                self.assertRegex(res["id"], f"^{ID_FORMATS[rtype]}$", rtype)
        for p in population().resources["Patient"]:
            self.assertRegex(p["identifier"][0]["value"], r"^MRN\d{8}$")
        for c in population().resources["Coverage"]:
            payer = c["payor"][0]["reference"].split("/")[1]
            name = next(n for n, pid in PAYER_IDS.items() if pid == payer)
            self.assertRegex(
                c["subscriberId"], rf"^{identifiers.member_prefix(name)}\d{{9}}$"
            )
        self.assertRegex(ehrgen.claim_id_for("enc-0123456789ab"), r"^CLM-[0-9A-F]{12}$")

    def test_no_collisions_over_twenty_thousand_ids(self):
        ids = [res["id"] for _t, res in _all(population(BIG))]
        self.assertGreaterEqual(len(ids), 20000)
        self.assertEqual(len(ids), len(set(ids)))
        # An increment's new ids never collide with its state's; only the
        # coverages it re-emits (ended) repeat an id.
        base = [res["id"] for _t, res in _all(population())]
        both = base + [res["id"] for _t, res in _all(increment())]
        self.assertEqual(len(both) - len(increment().reemitted), len(set(both)))
        rows = [p["pathway_instance_id"] for p in population(BIG).pathways]
        self.assertEqual(len(rows), len(set(rows)))
        self.assertFalse(set(rows) & set(ids))

    def test_no_id_derives_from_a_name_dob_or_member_id(self):
        # As docgen's patient key test: a random surrogate must not contain, or
        # be recoverable from, the identifiers it stands for.
        pop = population()
        members = collections.defaultdict(list)
        for c in pop.resources["Coverage"]:
            members[c["beneficiary"]["reference"].split("/")[1]].append(
                c["subscriberId"]
            )
        for p in pop.resources["Patient"]:
            parts = [p["name"][0]["family"], *p["name"][0]["given"]]
            parts += [p["birthDate"].replace("-", ""), p["identifier"][0]["value"]]
            parts += members[p["id"]]
            for part in parts:
                part = part.lower()
                if len(part) >= 3:
                    self.assertNotIn(part, p["id"])
                    self.assertNotIn(part, ehrgen.primary_episode_id(p["id"]))
        # The id draw itself takes nothing but the RNG.
        rng = __import__("random").Random(3)
        self.assertEqual(
            identifiers.surrogate_key("pt", rng),
            "pt-" + format(__import__("random").Random(3).getrandbits(48), "012x"),
        )


@unittest.skipUnless(_HAVE_FAKER, "faker not installed")
class TestFhirShape(unittest.TestCase):
    def test_every_resource_has_type_id_last_updated_and_htest(self):
        for batch in (population(), increment()):
            for rtype, res in _all(batch):
                self.assertEqual(res["resourceType"], rtype)
                self.assertTrue(res["id"])
                _ts(res["meta"]["lastUpdated"])
                self.assertIn(
                    {
                        "system": "http://terminology.hl7.org/CodeSystem/v3-ActReason",
                        "code": "HTEST",
                    },
                    res["meta"]["security"],
                )

    def test_each_type_has_its_4_4_fields(self):
        for batch in (population(), increment()):
            for rtype, res in _all(batch):
                for key in REQUIRED[rtype]:
                    self.assertIn(key, res, f"{rtype} {res['id']}")

    def test_encounters_carry_the_contract_fields(self):
        classes = {
            "wellness",
            "ambulatory",
            "outpatient",
            "urgentcare",
            "emergency",
            "inpatient",
        }
        for e in population().resources["Encounter"]:
            cls = e["type"][0]["coding"][0]
            self.assertEqual(cls["system"], ehrgen.ENCOUNTER_CLASS_SYSTEM)
            self.assertIn(cls["code"], classes)
            self.assertEqual(e["class"]["code"], ehrgen.FHIR_CLASS[cls["code"]])
            self.assertIn(e["serviceType"]["text"], ehrgen.SERVICE_LINES)
            ranks = [d["rank"] for d in e["diagnosis"]]
            self.assertEqual(ranks, list(range(1, len(ranks) + 1)))
            self.assertLessEqual(len(ranks), 12)
            self.assertEqual({c["code"] for c in _codings(e["diagnosis"])}, {"billing"})
            if len(e["type"]) > 1:
                self.assertIn(
                    e["type"][1]["coding"][0]["code"], {r[0] for r in CPT_HCPCS_ROWS}
                )
            if cls["code"] == "inpatient":
                self.assertEqual(
                    len(e["type"]), 1, "inpatient stays bill no visit code"
                )

    def test_procedures_carry_units_and_laterality(self):
        procs = population(BIG).resources["Procedure"]
        sides = collections.Counter()
        for p in procs:
            self.assertGreaterEqual(_units(p), 1)
            if "bodySite" in p:
                sides[p["bodySite"][0]["text"]] += 1
                self.assertIn(p["code"]["coding"][0]["code"], {"20610", "73721"})
        self.assertTrue(sides["right knee"] and sides["left knee"], sides)
        pt = [_units(p) for p in procs if p["code"]["coding"][0]["code"] == "97110"]
        self.assertTrue(pt and max(pt) > 1)

    def test_coverage_holds_member_id_payer_and_plan(self):
        plans = {r[0]: r for r in PLAN_ROWS}
        for c in population().resources["Coverage"]:
            self.assertEqual(c["identifier"][0]["value"], c["subscriberId"])
            plan = plans[c["class"][0]["value"]]
            self.assertEqual(c["payor"][0]["reference"], f"Organization/{plan[1]}")
            self.assertEqual(c["class"][0]["type"]["coding"][0]["code"], "plan")
            self.assertEqual(c["relationship"]["coding"][0]["code"], "self")
            self.assertEqual(c["order"], 1)

    def test_conditions_are_problem_list_or_encounter_diagnosis(self):
        cats = collections.Counter(
            c["category"][0]["coding"][0]["code"]
            for c in population().resources["Condition"]
        )
        self.assertEqual(set(cats), {"problem-list-item", "encounter-diagnosis"})

    def test_every_reference_resolves_inside_the_batch(self):
        pop = population()
        known = {f"{t}/{r['id']}" for t, r in _all(pop)}
        for _t, res in _all(pop):
            for ref in _references(res):
                self.assertIn(ref, known, res["id"])

    def test_an_increments_references_resolve_inside_it_plus_the_state(self):
        pop, inc = population(), increment()
        known = {f"{t}/{r['id']}" for b in (pop, inc) for t, r in _all(b)}
        state = ehrgen.state_from_batches(pop, run_date=RUN_DATE)
        known |= {
            f"EpisodeOfCare/{ehrgen.primary_episode_id(p)}" for p in state.patients
        }
        refs = [ref for _t, res in _all(inc) for ref in _references(res)]
        self.assertTrue(refs)
        for ref in refs:
            self.assertIn(ref, known)


@unittest.skipUnless(_HAVE_FAKER, "faker not installed")
class TestClosedWorld(unittest.TestCase):
    BILLABLE = {code for code, _d, _c, billable in ICD10_ROWS if billable}
    CODES = {code: code_type for code, _d, code_type, _c in CPT_HCPCS_ROWS}

    def _batches(self):
        return (population(BIG), increment())

    def test_icd10_codes_are_billable_rows(self):
        for batch in self._batches():
            for _t, res in _all(batch):
                for coding in _codings(res, ehrgen.ICD10_SYSTEM):
                    self.assertIn(coding["code"], self.BILLABLE, res["id"])

    def test_procedure_codes_are_in_the_cpt_hcpcs_rows_under_the_right_system(self):
        systems = {"CPT": ehrgen.CPT_SYSTEM, "HCPCS": ehrgen.HCPCS_SYSTEM}
        seen = set()
        for batch in self._batches():
            for _t, res in _all(batch):
                for system in systems.values():
                    for coding in _codings(res, system):
                        self.assertIn(coding["code"], self.CODES)
                        self.assertEqual(system, systems[self.CODES[coding["code"]]])
                        seen.add(coding["code"])
        self.assertGreaterEqual(len(seen), 20, sorted(set(self.CODES) - seen))

    def test_loinc_and_rxnorm_codes_are_in_ehr_reference_content(self):
        loinc, rxnorm = {r[0] for r in LOINC_ROWS}, {r[0] for r in RXNORM_ROWS}
        seen_l, seen_r = set(), set()
        for batch in self._batches():
            for _t, res in _all(batch):
                for c in _codings(res, ehrgen.LOINC_SYSTEM):
                    self.assertIn(c["code"], loinc)
                    seen_l.add(c["code"])
                for c in _codings(res, ehrgen.RXNORM_SYSTEM):
                    self.assertIn(c["code"], rxnorm)
                    seen_r.add(c["code"])
        self.assertEqual(seen_l, loinc)
        self.assertEqual(seen_r, rxnorm)

    def test_payers_and_plans_are_the_claims_reference_rows_imported(self):
        pop = population()
        payers = [
            o for o in pop.resources["Organization"] if o["id"].startswith("payer-")
        ]
        self.assertEqual({o["name"] for o in payers}, set(FICTIONAL_PAYERS))
        self.assertEqual({o["id"] for o in payers}, set(PAYER_IDS.values()))
        for o in payers:
            self.assertEqual(o["id"], PAYER_IDS[o["name"]])
        plans = {p["id"]: p for p in pop.resources["InsurancePlan"]}
        # 15 plans (3 types x 5 payers), not 12.
        self.assertEqual(len(plans), 15)
        self.assertEqual(set(plans), {r[0] for r in PLAN_ROWS})
        for plan_id, payer_id, _payer, _t, name, _w in PLAN_ROWS:
            self.assertEqual(
                plans[plan_id]["ownedBy"]["reference"], f"Organization/{payer_id}"
            )
            self.assertEqual(plans[plan_id]["name"], name)

    def test_the_module_mints_no_payer_or_plan_id(self):
        # Consumed by import: no payer- or plan- literal in the code.
        source = (REPO / "synthetic_data" / "ehrgen.py").read_text()
        self.assertIsNone(re.search(r"[\"']payer-[a-z]", source))
        self.assertIsNone(re.search(r"[\"']plan-[a-z]", source))
        for payer in FICTIONAL_PAYERS:
            self.assertNotIn(f'"{payer}"', source)

    def test_nothing_in_the_ndjson_names_a_real_insurer(self):
        for batch in self._batches():
            for rtype, text in ehrgen.to_ndjson(batch).items():
                match = docgen.REAL_INSURER_PATTERN.search(text)
                self.assertIsNone(match, f"{rtype}: {match and match.group(0)}")

    def test_every_practitioner_fails_the_npi_check_digit(self):
        practitioners = population().resources["Practitioner"]
        self.assertGreaterEqual(len(practitioners), 30)
        for p in practitioners:
            npi = p["identifier"][0]
            self.assertEqual(npi["system"], ehrgen.NPI_SYSTEM)
            self.assertRegex(npi["value"], r"^\d{10}$")
            self.assertFalse(identifiers.is_valid_npi(npi["value"]))

    def test_the_directory_sizes_match_c1(self):
        pop = population()
        orgs = [o for o in pop.resources["Organization"] if o["id"].startswith("org-")]
        self.assertTrue(8 <= len(orgs) <= 20, len(orgs))
        self.assertTrue(30 <= len(pop.resources["Practitioner"]) <= 80)
        self.assertEqual(
            len(pop.resources["PractitionerRole"]), len(pop.resources["Practitioner"])
        )


@unittest.skipUnless(_HAVE_FAKER, "faker not installed")
class TestDistributions(unittest.TestCase):
    """Over a 2,000-patient population, against the target distributions."""

    @classmethod
    def setUpClass(cls):
        cls.pop = population(BIG)
        cls.patients = cls.pop.resources["Patient"]
        cls.birth = {
            p["id"]: dt.date.fromisoformat(p["birthDate"]) for p in cls.patients
        }

    def test_female_share(self):
        share = sum(p["gender"] == "female" for p in self.patients) / BIG
        self.assertAlmostEqual(share, ehrgen.FEMALE_SHARE, delta=0.03)

    def test_adult_age_bands(self):
        ages = [ehrgen.age_on(b, AS_OF) for b in self.birth.values()]
        for lo, hi, want in ehrgen.AGE_BANDS:
            share = sum(lo <= a <= hi for a in ages) / BIG
            self.assertAlmostEqual(share, want, delta=0.03, msg=f"{lo}-{hi}")

    def test_background_encounter_rate_per_class(self):
        years = round(18 * 365.25 / 12) / 365.25
        counts = collections.Counter(
            e["type"][0]["coding"][0]["code"]
            for e in self.pop.resources["Encounter"]
            if e["id"] not in self.pop.added_encounter_ids
        )
        for cls, rate in ehrgen.ENCOUNTER_RATES.items():
            got = counts[cls] / BIG / years
            self.assertLess(abs(got - rate) / rate, 0.15, f"{cls}: {got:.3f} vs {rate}")

    def test_chronic_prevalence(self):
        holders = collections.defaultdict(set)
        for c in self.pop.resources["Condition"]:
            if c["category"][0]["coding"][0]["code"] == "problem-list-item":
                code = c["code"]["coding"][0]["code"]
                holders[code].add(c["subject"]["reference"].split("/")[1])
        for module in ehrgen.CHRONIC_MODULES:
            eligible = [
                p
                for p, b in self.birth.items()
                if ehrgen.age_on(b, AS_OF) >= module.min_age
            ]
            codes = {"E11.9", "E11.65"} if module.name == "diabetes" else {module.code}
            have = set().union(*(holders[c] for c in codes))
            share = len(have & set(eligible)) / len(eligible)
            self.assertAlmostEqual(
                share, module.prevalence, delta=0.03, msg=module.name
            )

    def test_pathway_variant_shares(self):
        by = collections.defaultdict(collections.Counter)
        for row in self.pop.pathways:
            by[row["pathway"]][row["variant"]] += 1
        self.assertEqual(set(by), set(ehrgen.PATHWAYS))
        for pathway, spec in ehrgen.PATHWAYS.items():
            total = sum(by[pathway].values())
            self.assertGreaterEqual(total, 10, pathway)
            for variant, want in spec["variants"]:
                share = by[pathway][variant] / total
                self.assertAlmostEqual(
                    share, want, delta=0.05, msg=f"{pathway} {variant}"
                )

    def test_c1_volumes_scale(self):
        n = self.pop.counts()
        self.assertGreaterEqual(n["Encounter"], 4 * BIG)
        self.assertGreaterEqual(n["Procedure"], n["Encounter"])
        self.assertGreaterEqual(n["Observation"], 3 * n["Encounter"])
        self.assertGreaterEqual(n["Condition"], 1.5 * BIG)
        self.assertGreaterEqual(n["MedicationRequest"], 0.5 * BIG)
        self.assertGreaterEqual(n["Coverage"], BIG)


@unittest.skipUnless(_HAVE_FAKER, "faker not installed")
class TestPathwayTruth(unittest.TestCase):
    """The ground truth describes the chart it was planted in."""

    @classmethod
    def setUpClass(cls):
        cls.pop = population(BIG)
        cls.enc = {e["id"]: e for e in cls.pop.resources["Encounter"]}
        cls.procs = collections.defaultdict(list)
        for p in cls.pop.resources["Procedure"]:
            cls.procs[p["encounter"]["reference"].split("/")[1]].append(p)

    def _codes(self, enc_id):
        return {p["code"]["coding"][0]["code"] for p in self.procs[enc_id]}

    def test_every_gated_and_evidence_encounter_exists(self):
        for row in self.pop.pathways:
            self.assertIn(row["gated_encounter_id"], self.enc)
            for eid in row["evidence"]["encounter_ids"]:
                self.assertIn(eid, self.enc)

    def test_lumbar_mri_variants(self):
        for row in self.pop.pathways:
            if row["pathway"] != "lumbar_mri":
                continue
            self.assertIn("72148", self._codes(row["gated_encounter_id"]))
            days = row["evidence"]["days_symptom_to_imaging"]
            if row["variant"] == "early_imaging":
                self.assertLess(days, 42)
            else:
                self.assertGreaterEqual(days, 42)
            if row["variant"] == "missing_conservative_therapy":
                self.assertEqual(row["evidence"]["pt_visits"], 0)
                self.assertFalse(row["evidence"]["nsaid"])

    def test_missing_conservative_therapy_charts_show_none(self):
        # No NSAID order and no 97110 for the patient in the 180 days before the
        # MRI, wherever it came from; compliant charts show both.
        nsaid = collections.defaultdict(list)
        for m in self.pop.resources["MedicationRequest"]:
            if (
                m["medicationCodeableConcept"]["coding"][0]["code"]
                in ehrgen.NSAID_RXCUIS
            ):
                nsaid[m["subject"]["reference"]].append(
                    ehrgen.local_date(m["authoredOn"])
                )
        pt = collections.defaultdict(list)
        for p in self.pop.resources["Procedure"]:
            if p["code"]["coding"][0]["code"] == "97110":
                pt[p["subject"]["reference"]].append(
                    ehrgen.local_date(p["performedDateTime"])
                )
        seen = collections.Counter()
        for row in self.pop.pathways:
            if row["pathway"] != "lumbar_mri":
                continue
            ref = f"Patient/{row['patient_id']}"
            mri = ehrgen.local_date(
                self.enc[row["gated_encounter_id"]]["period"]["start"]
            )
            first = ehrgen.local_date(
                self.enc[row["evidence"]["encounter_ids"][0]]["period"]["start"]
            )
            lo = first - dt.timedelta(days=180)
            had = [d for d in nsaid[ref] + pt[ref] if lo <= d <= mri]
            seen[row["variant"]] += 1
            if row["variant"] == "missing_conservative_therapy":
                self.assertEqual(had, [], row["patient_id"])
            elif row["variant"] == "compliant":
                self.assertTrue(
                    [d for d in nsaid[ref] if lo <= d <= mri], row["patient_id"]
                )
                self.assertTrue(
                    [d for d in pt[ref] if lo <= d <= mri], row["patient_id"]
                )
        self.assertGreaterEqual(seen["missing_conservative_therapy"], 5)

    def test_em_level_variants_follow_the_chronic_count(self):
        for row in self.pop.pathways:
            if row["pathway"] == "em_level":
                n = row["evidence"]["chronic_conditions"]
                if row["variant"] == "supported":
                    self.assertGreaterEqual(n, 2)
                else:
                    self.assertLessEqual(n, 1)

    def test_policy_id_only_where_the_payer_owns_the_policy(self):
        pids = collections.Counter()
        for row in self.pop.pathways:
            modeled = row["evidence"]["modeled_policy_id"]
            self.assertIn(row["policy_id"], (None, modeled))
            pids[row["policy_id"] is not None] += 1
        self.assertTrue(pids[True] and pids[False])

    def _dx(self, enc_id):
        """The complete emitted diagnosis list of an encounter, as codes."""
        if not hasattr(self, "_cond"):
            self._cond = {
                c["id"]: c["code"]["coding"][0]["code"]
                for c in self.pop.resources["Condition"]
            }
        return [
            self._cond[d["condition"]["reference"].split("/")[1]]
            for d in self.enc[enc_id]["diagnosis"]
        ]

    def _rows(self, pathway):
        rows = [r for r in self.pop.pathways if r["pathway"] == pathway]
        self.assertTrue(rows, pathway)
        return rows

    def test_qualifying_dx_are_the_policies_own_codes(self):
        icd = {r[0] for r in ICD10_ROWS}
        policies = {
            p["policy_id"]: p for p in __import__("payer_policy_content").POLICIES
        }
        for pathway, codes in ehrgen.QUALIFYING_DX.items():
            related = policies[ehrgen.PATHWAYS[pathway]["policy"]]["related_codes"]
            want = {c.strip() for c in related.split(",") if c.strip() in icd}
            self.assertEqual(set(codes), want, pathway)

    def test_no_qualifying_dx_variants_hold_none_in_the_whole_diagnosis_list(self):
        planted = {
            ("knee_injection", "no_qualifying_dx"),
            ("respiratory_imaging", "no_respiratory_dx"),
            ("chest_pain_ecg", "screening_no_symptoms"),
        }
        conditions = collections.defaultdict(set)
        for c in self.pop.resources["Condition"]:
            conditions[c["subject"]["reference"].split("/")[1]].add(
                c["code"]["coding"][0]["code"]
            )
        for pathway, variant in sorted(planted):
            qualifying = set(ehrgen.QUALIFYING_DX[pathway])
            for row in self._rows(pathway):
                encs = row["evidence"]["encounter_ids"]
                codes = {c for e in encs for c in self._dx(e)}
                if row["variant"] == variant:
                    self.assertFalse(codes & qualifying, (pathway, row["patient_id"]))
                else:
                    self.assertTrue(codes & qualifying, (pathway, row["variant"]))
        # The knee variant's patient holds no knee osteoarthritis at all.
        for row in self._rows("knee_injection"):
            if row["variant"] == "no_qualifying_dx":
                self.assertNotIn("M17.11", conditions[row["patient_id"]])

    def test_knee_laterality_matches_only_the_compliant_injections(self):
        side_of = {"M17.11": "right", "M25.561": "right", "M25.562": "left"}
        for row in self._rows("knee_injection"):
            gated = row["gated_encounter_id"]
            (inj,) = [
                p
                for p in self.procs[gated]
                if p["code"]["coding"][0]["code"] == "20610"
            ]
            injected = inj["bodySite"][0]["text"].split()[0]
            sides = {side_of[c] for c in self._dx(gated) if c in side_of}
            if row["variant"] == "laterality_mismatch":
                self.assertNotIn(injected, sides, row["patient_id"])
                self.assertIn("M17.11", self._dx(gated))
            else:
                self.assertIn(injected, sides, row["variant"])

    def test_anemia_and_b12_variants_follow_the_d64_9_diagnosis(self):
        for pathway, bad in (
            ("anemia_colonoscopy", "no_anemia_dx"),
            ("office_injectable", "no_qualifying_dx"),
        ):
            for row in self._rows(pathway):
                codes = {
                    c for e in row["evidence"]["encounter_ids"] for c in self._dx(e)
                }
                if row["variant"] == bad:
                    self.assertNotIn("D64.9", codes, pathway)
                else:
                    self.assertIn("D64.9", codes, pathway)

    def test_coverage_gap_encounters_are_the_only_uncovered_ones(self):
        """C7: uncovered billable encounters = planted coverage_gap count."""
        covs = collections.defaultdict(list)
        for c in self.pop.resources["Coverage"]:
            start = dt.date.fromisoformat(c["period"]["start"])
            end = c["period"].get("end")
            covs[c["beneficiary"]["reference"]].append(
                (start, dt.date.fromisoformat(end) if end else None)
            )
        gaps = {
            r["gated_encounter_id"]
            for r in self.pop.pathways
            if r["pathway"] == "coverage_gap"
        }
        uncovered = set()
        for e in self.pop.resources["Encounter"]:
            day = ehrgen.local_date(e["period"]["start"])
            if not any(
                s <= day and (x is None or day <= x)
                for s, x in covs[e["subject"]["reference"]]
            ):
                uncovered.add(e["id"])
        self.assertEqual(uncovered, gaps)
        share = len(gaps) / len(self.enc)
        self.assertAlmostEqual(share, ehrgen.COVERAGE_GAP_SHARE, delta=0.003)


@unittest.skipUnless(_HAVE_FAKER, "faker not installed")
class TestTime(unittest.TestCase):
    def _check(self, batch, last_day: dt.date, ceiling: dt.date):
        enc = {e["id"]: e for e in batch.resources["Encounter"]}
        for e in enc.values():
            start, end = _ts(e["period"]["start"]), _ts(e["period"]["end"])
            self.assertGreaterEqual(end, start)
            self.assertLessEqual(ehrgen.local_date(e["period"]["end"]), last_day)
        for rtype in ("MedicationRequest", "Observation", "Procedure"):
            key = {
                "MedicationRequest": "authoredOn",
                "Observation": "effectiveDateTime",
                "Procedure": "performedDateTime",
            }[rtype]
            for r in batch.resources[rtype]:
                e = enc[r["encounter"]["reference"].split("/")[1]]
                when = _ts(r[key])
                self.assertTrue(
                    _ts(e["period"]["start"]) <= when <= _ts(e["period"]["end"]),
                    r["id"],
                )
        for _t, res in _all(batch):
            self.assertLessEqual(_ts(res["meta"]["lastUpdated"]).date(), ceiling)
        for c in batch.resources["Condition"]:
            self.assertLessEqual(dt.date.fromisoformat(c["onsetDateTime"]), last_day)

    def test_periods_and_clinical_times_sit_inside_their_encounter(self):
        self._check(population(BIG), AS_OF - dt.timedelta(days=1), AS_OF)
        self._check(increment(), RUN_DATE - dt.timedelta(days=1), RUN_DATE)

    def test_increments_are_dated_the_day_before_the_run(self):
        days = {
            ehrgen.local_date(e["period"]["start"])
            for e in increment().resources["Encounter"]
        }
        self.assertEqual(days, {RUN_DATE - dt.timedelta(days=1)})

    def test_onset_is_no_later_than_the_first_encounter_citing_it(self):
        pop = population(BIG)
        onset = {
            c["id"]: dt.date.fromisoformat(c["onsetDateTime"])
            for c in pop.resources["Condition"]
        }
        first: dict[str, dt.date] = {}
        for e in pop.resources["Encounter"]:
            day = ehrgen.local_date(e["period"]["start"])
            for d in e["diagnosis"]:
                cid = d["condition"]["reference"].split("/")[1]
                first[cid] = min(first.get(cid, day), day)
        self.assertTrue(first)
        for cid, day in first.items():
            self.assertLessEqual(onset[cid], day, cid)

    def test_no_primary_coverage_overlap_per_patient(self):
        by = collections.defaultdict(list)
        for c in population(BIG).resources["Coverage"]:
            end = c["period"].get("end")
            by[c["beneficiary"]["reference"]].append(
                (
                    dt.date.fromisoformat(c["period"]["start"]),
                    dt.date.fromisoformat(end) if end else dt.date.max,
                )
            )
        for spans in by.values():
            spans.sort()
            for (_s1, e1), (s2, _e2) in zip(spans, spans[1:]):
                self.assertLess(e1, s2)

    def test_ninety_nine_percent_of_non_gap_encounters_are_covered(self):
        pop = population(BIG)
        covs = collections.defaultdict(list)
        for c in pop.resources["Coverage"]:
            end = c["period"].get("end")
            covs[c["beneficiary"]["reference"]].append(
                (
                    dt.date.fromisoformat(c["period"]["start"]),
                    dt.date.fromisoformat(end) if end else None,
                )
            )
        gaps = {
            r["gated_encounter_id"]
            for r in pop.pathways
            if r["pathway"] == "coverage_gap"
        }
        rest = [e for e in pop.resources["Encounter"] if e["id"] not in gaps]
        covered = sum(
            any(
                s <= ehrgen.local_date(e["period"]["start"])
                and (x is None or ehrgen.local_date(e["period"]["start"]) <= x)
                for s, x in covs[e["subject"]["reference"]]
            )
            for e in rest
        )
        self.assertGreaterEqual(covered / len(rest), 0.99)

    def test_every_patient_is_18_to_90(self):
        for batch, day in ((population(BIG), AS_OF), (increment(), RUN_DATE)):
            for p in batch.resources["Patient"]:
                age = ehrgen.age_on(dt.date.fromisoformat(p["birthDate"]), day)
                self.assertTrue(18 <= age <= 90, age)

    def test_the_history_window_is_eighteen_months(self):
        days = [
            ehrgen.local_date(e["period"]["start"])
            for e in population(BIG).resources["Encounter"]
        ]
        self.assertGreaterEqual(
            min(days), AS_OF - dt.timedelta(days=round(18 * 365.25 / 12))
        )
        self.assertGreater((max(days) - min(days)).days, 500)


@unittest.skipUnless(_HAVE_FAKER, "faker not installed")
class TestIncrement(unittest.TestCase):
    def test_counts_follow_the_parameters(self):
        inc = increment()
        self.assertEqual(inc.kind, "increment")
        self.assertEqual(inc.counts()["Patient"], 5)
        self.assertEqual(
            inc.counts()["Encounter"], 45
        )  # 40 visits + 5 new-patient visits

    def test_new_patients_get_a_new_patient_visit(self):
        inc = increment()
        new = {p["id"] for p in inc.resources["Patient"]}
        codes = {
            e["subject"]["reference"].split("/")[1]: e["type"][1]["coding"][0]["code"]
            for e in inc.resources["Encounter"]
            if e["subject"]["reference"].split("/")[1] in new
        }
        self.assertEqual(set(codes), new)
        self.assertLessEqual(set(codes.values()), {"99203", "99204"})

    def test_a_coverage_change_reemits_the_old_coverage_as_ended(self):
        state = ehrgen.state_from_batches(population(), run_date=RUN_DATE)
        with mock.patch.object(ehrgen, "DAILY_COVERAGE_CHANGE", 1.0):
            inc = ehrgen.build_increment(
                state,
                seed=3,
                run_date=RUN_DATE,
                encounters=0,
                new_patients=0,
                population_seed=1,
            )
        old = [c for c in inc.resources["Coverage"] if c["id"] in inc.reemitted]
        self.assertEqual(len(old), len(state.patients))
        for c in old:
            self.assertEqual(c["status"], "cancelled")
            self.assertEqual(
                c["period"]["end"], (RUN_DATE - dt.timedelta(days=2)).isoformat()
            )
            self.assertGreater(c["meta"]["lastUpdated"], "2026-12-10T00:00:00Z")
        rows = ehrgen.manifest_rows(
            inc, {"Coverage": "x"}, batch_id="b", generated_at=dt.datetime(2026, 12, 11)
        )
        (cov,) = [r for r in rows if r["resource_type"] == "Coverage"]
        self.assertEqual(cov["line_count"], 2 * len(state.patients))
        self.assertEqual(cov["new_count"], len(state.patients))

    def test_state_from_rows_takes_spark_like_rows(self):
        rows = ehrgen.rows_from_batches(population())

        class Row(dict):
            pass

        state = ehrgen.state_from_rows(
            *[
                [Row(r) for r in rows[k]]
                for k in ("patients", "coverage", "conditions", "utilization")
            ],
            providers=[Row(r) for r in rows["providers"]],
            organizations=[Row(r) for r in rows["organizations"]],
            run_date=RUN_DATE,
        )
        self.assertEqual(len(state.patients), 300)
        self.assertTrue(all(p.coverage for p in state.patients.values()))


class TestCapAndLedger(unittest.TestCase):
    POP = [
        {
            "batch_id": "ehr-20261210T060000Z-1",
            "batch_kind": "population",
            "resource_type": "Encounter",
            "new_count": 5000,
        }
    ]

    @unittest.skipUnless(_HAVE_FAKER, "faker not installed")
    def test_the_cap_reuses_corpus(self):
        self.assertIsNone(ehrgen.parse_cap("off"))
        self.assertIsNone(ehrgen.parse_cap(""))
        self.assertEqual(ehrgen.parse_cap("60000"), 60000)
        self.assertIs(ehrgen.parse_cap, corpus.parse_cap)

    @unittest.skipUnless(_HAVE_FAKER, "faker not installed")
    def test_off_means_no_cap_and_counts_nothing(self):
        counted = mock.Mock(return_value=10**9)
        self.assertEqual(ehrgen.plan(18, None, counted), (18, None))
        counted.assert_not_called()

    @unittest.skipUnless(_HAVE_FAKER, "faker not installed")
    def test_at_the_cap_it_admits_nothing(self):
        self.assertEqual(ehrgen.plan(18, 5000, lambda: 5000), (0, 5000))
        self.assertEqual(ehrgen.plan(18, 5010, lambda: 5000), (10, 5000))

    @unittest.skipUnless(_HAVE_FAKER, "faker not installed")
    def test_a_count_that_fails_raises(self):
        def broken():
            raise RuntimeError("manifest unreadable")

        with self.assertRaises(RuntimeError):
            ehrgen.plan(18, 100, broken)

    @unittest.skipUnless(_HAVE_FAKER, "faker not installed")
    def test_encounters_are_counted_from_the_manifest(self):
        rows = self.POP + [
            {
                "batch_id": "x",
                "batch_kind": "increment",
                "resource_type": "Encounter",
                "new_count": 15,
            },
            {
                "batch_id": "x",
                "batch_kind": "increment",
                "resource_type": "Coverage",
                "new_count": 9,
            },
        ]
        self.assertEqual(ehrgen.encounters_written(rows), 5015)

    @unittest.skipUnless(_HAVE_FAKER, "faker not installed")
    def test_next_action(self):
        na = ehrgen.next_action
        self.assertEqual(na([], gold_exists=False, gold_patients=0), "population")
        self.assertEqual(na([], gold_exists=True, gold_patients=0), "population")
        self.assertEqual(na(self.POP, gold_exists=False, gold_patients=0), "wait")
        self.assertEqual(
            na(self.POP, gold_exists=True, gold_patients=1000), "increment"
        )

    @unittest.skipUnless(_HAVE_FAKER, "faker not installed")
    def test_a_population_present_but_not_ingested_raises(self):
        with self.assertRaisesRegex(
            ehrgen.NotIngested, "ehr-20261210T060000Z-1 written but not ingested"
        ):
            ehrgen.next_action(self.POP, gold_exists=True, gold_patients=0)

    @unittest.skipUnless(_HAVE_FAKER, "faker not installed")
    def test_gold_is_all_or_none(self):
        names = (
            "patients",
            "coverage",
            "conditions",
            "encounters",
            "providers",
            "organizations",
        )
        self.assertTrue(ehrgen.gold_present({n: True for n in names}))
        self.assertFalse(ehrgen.gold_present({n: False for n in names}))
        partial = {n: n != "coverage" for n in names}
        with self.assertRaisesRegex(ehrgen.LedgerError, "coverage missing of 6"):
            ehrgen.gold_present(partial)

    @unittest.skipUnless(_HAVE_FAKER, "faker not installed")
    def test_two_populations_raise(self):
        two = self.POP + [dict(self.POP[0], batch_id="ehr-20261211T060000Z-1")]
        with self.assertRaises(ehrgen.LedgerError):
            ehrgen.next_action(two, gold_exists=True, gold_patients=10)

    @unittest.skipUnless(_HAVE_FAKER, "faker not installed")
    def test_a_batch_folder_the_manifest_doesnt_list_is_reported(self):
        self.assertEqual(
            ehrgen.unrecorded_batch_folders(
                ["ehr-20261210T060000Z-1", "ehr-x-2", "notes"], self.POP
            ),
            ["ehr-x-2"],
        )


@unittest.skipUnless(
    _HAVE_FAKER and _HAVE_SQL, "faker, duckdb or sqlglot not installed"
)
class TestKeyFormulas(unittest.TestCase):
    """claim_id_for and member_key equal their SQL on DuckDB, on 100 values."""

    @staticmethod
    def _member_key_sql() -> str:
        sql = GOLD_EXTRACTION_LABELS.read_text()
        match = re.search(
            r"substr\(\s*(sha2\(upper\(regexp_replace\(trim\(x\.value\), '\[\^A-Za-z0-9\]', ''\)\), 256\)), 1, 16\s*\)",
            sql,
        )
        assert match, "gold_extraction_labels.sql's member digest moved"
        return f"substr({match.group(1)}, 1, 16)".replace("x.value", "v")

    def _run(self, expression: str, values: list[str]) -> list[str]:
        import duckdb
        import sqlglot

        con = duckdb.connect()
        con.execute("CREATE TABLE t (i INTEGER, v VARCHAR, encounter_id VARCHAR)")
        con.executemany(
            "INSERT INTO t VALUES (?, ?, ?)", [(i, v, v) for i, v in enumerate(values)]
        )
        q = sqlglot.transpile(
            f"SELECT {expression} AS k FROM t ORDER BY i",
            read="databricks",
            write="duckdb",
        )[0]
        return [r[0] for r in con.execute(q).fetchall()]

    def test_member_key_equals_gold_extraction_labels_expression(self):
        members = [c["subscriberId"] for c in population().resources["Coverage"]][:90]
        members += [
            " ver-123 456 789 ",
            "Sol.000111222",
            "kes 1",
            "\tOAK999\n",
            "SIL-1-2",
        ]
        members += ["abc", "A", "123456789", "VER482913377", "x-y-z"]
        self.assertEqual(len(members), 100)
        self.assertEqual(
            self._run(self._member_key_sql(), members),
            [ehrgen.member_key(m) for m in members],
        )

    def test_claim_id_equals_spec_5_1_expression(self):
        encs = [e["id"] for e in population().resources["Encounter"]][:100]
        self.assertEqual(
            self._run(CLAIM_ID_SQL, encs), [ehrgen.claim_id_for(e) for e in encs]
        )


@unittest.skipUnless(_HAVE_FAKER, "faker not installed")
class TestManifestAndPathwayRows(unittest.TestCase):
    def test_one_manifest_row_per_type_with_line_and_new_counts(self):
        pop = population()
        files = ehrgen.to_ndjson(pop)
        at = dt.datetime(2026, 12, 10, 6, 0, tzinfo=dt.timezone.utc)
        bid = ehrgen.batch_id_for(at, pop.seed)
        self.assertEqual(bid, "ehr-20261210T060000Z-20261210")
        rows = ehrgen.manifest_rows(
            pop,
            {t: f"/v/{bid}/{t}.ndjson" for t in files},
            batch_id=bid,
            generated_at=at,
        )
        self.assertEqual(
            [r["resource_type"] for r in rows], list(ehrgen.RESOURCE_TYPES)
        )
        for r in rows:
            self.assertEqual(r["line_count"], files[r["resource_type"]].count("\n"))
            self.assertEqual(r["new_count"], r["line_count"])
            self.assertEqual(r["batch_kind"], "population")
            self.assertEqual(r["generator_version"], "ehrgen-1")
            self.assertEqual(r["as_of_date"], AS_OF)
            self.assertEqual(json.loads(r["params"])["size"], 300)
        self.assertEqual(
            set(rows[0]),
            {
                "batch_id",
                "batch_kind",
                "seed",
                "population_seed",
                "generator_version",
                "as_of_date",
                "resource_type",
                "line_count",
                "new_count",
                "file_path",
                "generated_at",
                "params",
            },
        )

    def test_pathway_rows_hold_json_evidence(self):
        rows = ehrgen.pathway_rows(population(), batch_id="b")
        self.assertEqual(len(rows), len(population().pathways))
        self.assertEqual(
            set(rows[0]),
            {
                "pathway_instance_id",
                "patient_id",
                "episode_id",
                "pathway",
                "variant",
                "policy_id",
                "gated_encounter_id",
                "evidence",
                "batch_id",
            },
        )
        for r in rows:
            self.assertIsInstance(json.loads(r["evidence"]), dict)


# =============================================================================
# The notebook, run with the Databricks runtime stubbed
# =============================================================================
class _Exit(Exception):
    pass


class _Dbutils:
    def __init__(self, params):
        self._params, self._defaults, self.task_values = params, {}, {}
        self.widgets = types.SimpleNamespace(text=self._text, get=self._get)
        self.jobs = types.SimpleNamespace(
            taskValues=types.SimpleNamespace(set=self._set)
        )
        self.notebook = types.SimpleNamespace(exit=self._exit)

    def _text(self, name, default, _label):
        self._defaults[name] = default

    def _get(self, name):
        return self._params.get(name, self._defaults[name])

    def _set(self, key, value):
        self.task_values[key] = value

    def _exit(self, value):
        raise _Exit(value)


class _Frame:
    def __init__(self, rows, columns=None):
        self.rows, self.columns = rows, columns

    def select(self, *cols):
        return _Frame([{c: r[c] for c in cols} for r in self.rows], cols)

    def collect(self):
        return list(self.rows)

    def distinct(self):
        seen = []
        for r in self.rows:
            if r not in seen:
                seen.append(r)
        return _Frame(seen, self.columns)

    def count(self):
        return len(self.rows)

    @property
    def write(self):
        return self

    def mode(self, _m):
        return self

    def option(self, *_a):
        return self

    def saveAsTable(self, name):  # noqa: N802 - Spark's name
        if name in self.spark.failing:
            raise RuntimeError(f"[DELTA_WRITE_FAILED] {name}")
        self.spark.tables.setdefault(name, []).extend(self.rows)


class _Spark:
    def __init__(self, tables=None, unreadable=(), failing=()):
        self.tables = {k: list(v) for k, v in (tables or {}).items()}
        self.unreadable = set(unreadable)
        self.failing = set(failing)
        self.catalog = types.SimpleNamespace(tableExists=lambda n: n in self.tables)
        self.schemas = {}

    def table(self, name):
        if name in self.unreadable:
            raise RuntimeError(f"[PERMISSION_DENIED] {name}")
        return _Frame(self.tables[name])

    def createDataFrame(self, rows, schema):  # noqa: N802 - Spark's name
        columns = [c.strip().split(" ")[0] for c in schema.split(",")]
        frame = _Frame([dict(zip(columns, r)) for r in rows], columns)
        frame.spark = self
        self.schemas[tuple(columns)] = schema
        return frame

    def sql(self, _q):
        raise AssertionError("gold read in a test that has no gold")


@unittest.skipUnless(_HAVE_FAKER, "faker not installed")
class TestNotebook(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.volume = Path(tmp.name) / "ehr_input"
        self.volume.mkdir()

    def _params(self, **extra):
        return {
            "catalog": "c",
            "schema": "s",
            "output_path": f"{self.volume}/fhir/",
            "population": "40",
            "history_months": "6",
            "cap": "off",
            **extra,
        }

    def _run(self, spark, **extra):
        dbutils = _Dbutils(self._params(**extra))
        code = compile(NOTEBOOK.read_text(), str(NOTEBOOK), "exec")
        error = None
        with mock.patch.object(sys, "path", list(sys.path)):
            try:
                exec(
                    code, {"__name__": "__main__", "dbutils": dbutils, "spark": spark}
                )  # noqa: S102
            except Exception as exc:  # noqa: BLE001 - returned for the test to check
                error = exc
        return types.SimpleNamespace(error=error, dbutils=dbutils, spark=spark)

    def _files(self):
        return sorted(
            str(p.relative_to(self.volume))
            for p in self.volume.rglob("*")
            if p.is_file()
        )

    def test_the_first_run_lands_the_population_and_its_ledger(self):
        run = self._run(_Spark())
        self.assertIsNone(run.error)
        files = self._files()
        self.assertEqual(len(files), 12)
        self.assertFalse([f for f in files if f.endswith(".tmp")])
        (batch,) = {f.split("/")[1] for f in files}
        self.assertRegex(batch, r"^ehr-\d{8}T\d{6}Z-20261210$")
        manifest = run.spark.tables["c.s.synthetic_ehr_manifest"]
        self.assertEqual(len(manifest), 12)
        for row in manifest:
            path = Path(row["file_path"])
            self.assertEqual(path.read_text().count("\n"), row["line_count"])
            self.assertEqual(row["new_count"], row["line_count"])
        self.assertTrue(run.spark.tables["c.s.synthetic_ehr_pathways"])
        self.assertEqual(run.dbutils.task_values["batch_kind"], "population")
        self.assertEqual(run.dbutils.task_values["batch_id"], batch)
        self.assertIn("BIGINT", run.spark.schemas[tuple(manifest[0])])

    def test_a_second_run_before_gold_exists_writes_nothing_and_succeeds(self):
        first = self._run(_Spark())
        before = self._files()
        run = self._run(first.spark)
        self.assertIsInstance(run.error, _Exit)
        self.assertIn("Nothing generated", str(run.error))
        self.assertEqual(self._files(), before)
        self.assertEqual(len(run.spark.tables["c.s.synthetic_ehr_manifest"]), 12)
        self.assertEqual(run.dbutils.task_values["batch_kind"], "wait")

    def test_a_population_gold_doesnt_hold_stops_the_run(self):
        first = self._run(_Spark())
        spark = first.spark
        for name in (
            "patients",
            "coverage",
            "conditions",
            "encounters",
            "providers",
            "organizations",
        ):
            spark.tables[f"c.s.gold_ehr_{name}"] = []
        before = self._files()
        run = self._run(spark)
        self.assertIsInstance(run.error, ehrgen.NotIngested)
        self.assertEqual(self._files(), before)

    def test_partly_present_gold_stops_the_run(self):
        # Reviewer r1: five gold tables and no coverage must not read as "wait".
        first = self._run(_Spark())
        spark = first.spark
        for name in (
            "patients",
            "conditions",
            "encounters",
            "providers",
            "organizations",
        ):
            spark.tables[f"c.s.gold_ehr_{name}"] = [{"patient_id": "pt-1"}]
        before = self._files()
        run = self._run(spark)
        self.assertIsInstance(run.error, ehrgen.LedgerError)
        self.assertIn("gold_ehr_coverage", str(run.error))
        self.assertEqual(self._files(), before)
        self.assertNotIn("batch_kind", run.dbutils.task_values)

    def test_an_interrupted_write_stays_visibly_incomplete(self):
        # Reviewer r1: the manifest marks a batch complete, so it's written
        # last. A failure on either append leaves a batch the manifest doesn't
        # list, and the next run stops on it instead of waiting.
        for failing in ("c.s.synthetic_ehr_pathways", "c.s.synthetic_ehr_manifest"):
            with self.subTest(failing=failing):
                for path in sorted(self.volume.rglob("*"), reverse=True):
                    path.rmdir() if path.is_dir() else path.unlink()
                spark = _Spark(failing={failing})
                first = self._run(spark)
                self.assertIsInstance(first.error, RuntimeError)
                self.assertNotIn("c.s.synthetic_ehr_manifest", spark.tables)
                self.assertEqual(len(self._files()), 12)
                spark.failing.clear()
                files = self._files()
                again = self._run(spark)
                self.assertIsInstance(again.error, ehrgen.LedgerError)
                self.assertIn("doesn't list", str(again.error))
                self.assertEqual(self._files(), files)
                self.assertNotIn("c.s.synthetic_ehr_manifest", spark.tables)

    def test_pathway_rows_of_an_unlisted_batch_stop_the_run(self):
        spark = _Spark(
            {"c.s.synthetic_ehr_pathways": [{"batch_id": "ehr-20261201T000000Z-9"}]}
        )
        run = self._run(spark)
        self.assertIsInstance(run.error, ehrgen.LedgerError)
        self.assertIn("ehr-20261201T000000Z-9", str(run.error))
        self.assertEqual(self._files(), [])

    def test_an_unrecorded_batch_folder_stops_the_run(self):
        (self.volume / "fhir" / "ehr-20261201T000000Z-9").mkdir(parents=True)
        run = self._run(_Spark())
        self.assertIsInstance(run.error, ehrgen.LedgerError)
        self.assertEqual(self._files(), [])
        self.assertEqual(run.spark.tables, {})

    def test_a_manifest_that_cant_be_read_stops_the_run(self):
        spark = _Spark(
            {"c.s.synthetic_ehr_manifest": []},
            unreadable={"c.s.synthetic_ehr_manifest"},
        )
        run = self._run(spark)
        self.assertIsInstance(run.error, RuntimeError)
        self.assertIn("PERMISSION_DENIED", str(run.error))
        self.assertEqual(self._files(), [])

    def test_a_missing_volume_stops_the_run(self):
        run = self._run(_Spark(), output_path=f"{self.volume}-gone/fhir/")
        self.assertIsInstance(run.error, FileNotFoundError)
        self.assertEqual(self._files(), [])

    def test_at_the_cap_it_writes_nothing(self):
        run = self._run(_Spark(), cap="10")
        self.assertIsInstance(run.error, _Exit)
        self.assertIn("Nothing generated", str(run.error))
        self.assertEqual(self._files(), [])
        self.assertNotIn("c.s.synthetic_ehr_manifest", run.spark.tables)

    def test_it_declares_no_count_or_review_share_widget(self):
        # The e2e's run-now passes count and review_share as notebook_params to
        # every notebook task; this one must not read them.
        run = self._run(_Spark())
        self.assertIsNone(run.error)
        self.assertNotIn("count", run.dbutils._defaults)
        self.assertNotIn("review_share", run.dbutils._defaults)
        source = NOTEBOOK.read_text()
        self.assertNotIn('arg("count")', source)
        self.assertNotIn('arg("review_share")', source)


if __name__ == "__main__":
    unittest.main()
