"""Synthetic EHR for LakeRCM: a seeded, Synthea-shaped FHIR R4 generator.

WHAT IT MAKES:
    FHIR R4 Bulk Data NDJSON, one ``<ResourceType>.ndjson`` per type, for 12
    types: Patient, Practitioner, PractitionerRole, Organization (providers and
    payers), InsurancePlan, Coverage, EpisodeOfCare, Encounter, Condition,
    Procedure, MedicationRequest and Observation. First a population (1,000
    adults with 18 months of history by default), then daily increments.

WHERE THE FACTS COME FROM (the closed world):
    * ICD-10-CM and CPT/HCPCS codes from seed_reference_data's ICD10_ROWS and
      CPT_HCPCS_ROWS, so every billed code still validates; LOINC and RxNorm
      from ehr_reference_content;
    * payers and plans from claims_reference_content: payer-<slug> and
      plan-<slug>-<type> rows, imported and never minted here;
      payer names from payer_policy_content.FICTIONAL_PAYERS;
    * NPIs that fail the check digit, member ids and random surrogate keys from
      identifiers.py, the same helpers docgen uses;
    * people and addresses from Faker, every string checked against
      docgen.REAL_INSURER_PATTERN (a surname that matches it is redrawn).

    The calibration (adult age bands, female share, encounters per patient-year
    by class, chronic prevalence) is set out below, measured on the
    Databricks RWE Synthea set (CC BY 4.0) as aggregates only. Shares marked as
    assumptions there are assumptions here too.

HOW IT IS SHAPED:
    Pure functions; the notebook (generate_ehr.py) does all I/O. The same inputs
    and seed give byte-identical NDJSON. Ids are random draws
    (rng.getrandbits(48)), never derived from a name, a birth date or a member
    id. Two ids are derived from other random ids, never from an identifier:
    the claim id (claim_id_for) and a patient's primary-care
    episode (primary_episode_id).

    Background encounters follow the A.2 class rates per patient-year, shaped by
    chronic load and age and renormalized so the population average stays on
    A.2. The 11 care pathways (A.5) come on top, with their variants assigned by
    quota so each share holds exactly, up to rounding. Batch.added_encounter_ids
    names the encounters the pathways added.

WHAT WAITS FOR LATER SLICES (stated, not hidden):
    * Increments read their state from gold (state_from_rows), which the gold layer
      creates. Until then the notebook writes the population once and then a
      visible no-op per run (next_action's "wait").
    * Increments add background visits, new patients and coverage changes. They
      start no new care pathway and renew no chronic medication: that needs
      pathway and medication history in gold (in a later release).

SYNTHETIC: every patient, provider, organization, member id and value below is
invented. Nothing here is PHI, a real provider or a real insurer.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import math
import random
import re
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from zoneinfo import ZoneInfo

import corpus
from claims_reference_content import PAYER_IDS, PAYER_PROFILE_ROWS, PLAN_ROWS
from docgen import REAL_INSURER_PATTERN
from ehr_reference_content import LOINC_ROWS, RXNORM_ROWS
from identifiers import fictional_npi, member_id, member_prefix, surrogate_key
from payer_policy_content import FICTIONAL_PAYERS, POLICIES
from seed_reference_data import CPT_HCPCS_ROWS, ICD10_ROWS

GENERATOR_VERSION = "ehrgen-1"

RESOURCE_TYPES = (
    "Patient",
    "Practitioner",
    "PractitionerRole",
    "Organization",
    "InsurancePlan",
    "Coverage",
    "EpisodeOfCare",
    "Encounter",
    "Condition",
    "Procedure",
    "MedicationRequest",
    "Observation",
)

# =============================================================================
# Code systems
# =============================================================================
ICD10_SYSTEM = "http://hl7.org/fhir/sid/icd-10-cm"
CPT_SYSTEM = "http://www.ama-assn.org/go/cpt"
# HCPCS Level II by its OID, not the CMS URL, whose path names a public program
# that REAL_INSURER_PATTERN and the release hygiene test refuse.
HCPCS_SYSTEM = "urn:oid:2.16.840.1.113883.6.285"
LOINC_SYSTEM = "http://loinc.org"
RXNORM_SYSTEM = "http://www.nlm.nih.gov/research/umls/rxnorm"
UCUM_SYSTEM = "http://unitsofmeasure.org"
NPI_SYSTEM = "http://hl7.org/fhir/sid/us-npi"
HL7 = "http://terminology.hl7.org/CodeSystem"
# RFC 2606 reserves example.org: the local systems can't collide with anyone's.
LOCAL = "https://example.org/lakercm/fhir"
MRN_SYSTEM = f"{LOCAL}/identifier/mrn"
MEMBER_ID_SYSTEM = f"{LOCAL}/identifier/member-id"
MEMBER_PREFIX_SYSTEM = f"{LOCAL}/identifier/member-id-prefix"
ENCOUNTER_CLASS_SYSTEM = f"{LOCAL}/CodeSystem/encounter-class"
FACILITY_TYPE_SYSTEM = f"{LOCAL}/CodeSystem/facility-type"
PLAN_TYPE_SYSTEM = f"{LOCAL}/CodeSystem/plan-type"
BILLING_UNITS_URL = f"{LOCAL}/StructureDefinition/billing-units"

HTEST = {"system": f"{HL7}/v3-ActReason", "code": "HTEST"}

FHIR_CLASS = {
    "wellness": "AMB",
    "ambulatory": "AMB",
    "outpatient": "AMB",
    "urgentcare": "AMB",
    "emergency": "EMER",
    "inpatient": "IMP",
}
SERVICE_LINES = (
    "Primary Care",
    "Emergency",
    "Imaging",
    "Laboratory",
    "Cardiology",
    "Gastroenterology",
    "Orthopedics",
    "Physical Therapy",
    "Ambulance",
)
SPECIALTY_LINE = {
    "Family Medicine": "Primary Care",
    "Internal Medicine": "Primary Care",
    "Emergency Medicine": "Emergency",
    "Radiology": "Imaging",
    "Laboratory Medicine": "Laboratory",
    "Gastroenterology": "Gastroenterology",
    "Orthopedic Surgery": "Orthopedics",
    "Physical Therapy": "Physical Therapy",
    "Cardiology": "Cardiology",
    "Emergency Medical Services": "Ambulance",
}

# Service dates are New York days (gold's service_date); stored UTC.
TZ = ZoneInfo("America/New_York")

# =============================================================================
# Calibration
# =============================================================================
FEMALE_SHARE = 0.526
# (low age, high age, share) at as_of: A.2's adult bands.
AGE_BANDS = (
    (18, 34, 0.307),
    (35, 49, 0.237),
    (50, 64, 0.262),
    (65, 79, 0.140),
    (80, 90, 0.054),
)
# Encounters per active patient-year, by class (A.2, the last 730 days).
ENCOUNTER_RATES = {
    "ambulatory": 1.24,
    "wellness": 0.979,
    "outpatient": 0.418,
    "urgentcare": 0.213,
    "emergency": 0.152,
    "inpatient": 0.061,
}
# A.2 multipliers (assumptions): x1.3 per chronic condition, capped at x3, and
# x1.2 at 65 and over. Renormalized over the population.
CHRONIC_MULTIPLIER, CHRONIC_MULTIPLIER_CAP, SENIOR_MULTIPLIER = 1.3, 3.0, 1.2


@dataclass(frozen=True)
class Module:
    """A chronic condition module (A.1)."""

    name: str
    code: str
    prevalence: float
    min_age: int = 18
    meds: tuple[str, ...] = ()
    # Prevalence rises with age: weighted toward older patients when assigned.
    older: bool = False


CHRONIC_MODULES: tuple[Module, ...] = (
    Module("obesity", "E66.9", 0.29),
    Module("hypertension", "I10", 0.25, meds=("314076", "197361"), older=True),
    Module("anemia", "D64.9", 0.15, meds=("310325",)),
    Module("hyperlipidemia", "E78.5", 0.09, meds=("617310",), older=True),
    Module("diabetes", "E11.9", 0.06, meds=("861007",), older=True),
    Module("knee_osteoarthritis", "M17.11", 0.05, meds=("198014",), older=True),
    Module("migraine", "G43.909", 0.04, meds=("313161",)),
    Module("coronary", "I25.10", 0.03, meds=("617310", "866427"), older=True),
    Module("atrial_fibrillation", "I48.91", 0.025, meds=("1364445",), older=True),
    Module("asthma", "J45.909", 0.08, meds=("200224",)),
    Module("copd", "J44.9", 0.05, min_age=40, meds=("485032",), older=True),
    Module("ckd", "N18.9", 0.05, meds=("979492",), older=True),
    Module("heart_failure", "I50.9", 0.02, min_age=60, meds=("310429",), older=True),
    Module("depression", "F32.9", 0.08, meds=("312941",)),
    Module("anxiety", "F41.1", 0.07, meds=("312941",)),
    Module("gerd", "K21.9", 0.10, meds=("198051",)),
    Module("sleep_apnea", "G47.33", 0.04),
)
DIABETES_HYPERGLYCEMIA_SHARE = 0.15  # E11.65 instead of E11.9
# Knee osteoarthritis (M17.11, right knee) brings a knee pain code: the right
# knee mostly, the other knee for some.
KNEE_PAIN_RIGHT_SHARE = 0.8
# A chronic condition's onset falls inside the history window this often, at a
# visit that then records it; the rest predate the window.
IN_WINDOW_ONSET_SHARE = 0.2

# (code, weight, rxcui or None): acute modules for sick visits (A.1).
ACUTE_MODULES = (
    ("J02.9", 0.18, "308191"),
    ("J20.9", 0.16, None),
    ("N39.0", 0.14, "1648759"),
    ("R51.9", 0.12, None),
    ("R10.9", 0.12, None),
    ("K59.00", 0.10, "876193"),
    ("U07.1", 0.08, None),
    ("U09.9", 0.03, None),
    ("M54.50", 0.07, "197806"),
)
FLU_SEASON_MONTHS = {9, 10, 11, 12, 1, 2}
FLU_SHOT_SHARE = 0.25

# Care pathways (A.5): (variant, share). Shares are A.5's assumptions.
PATHWAYS: dict[str, dict] = {
    "lumbar_mri": {
        "policy": "POL-VD-MRI-001",
        "variants": (
            ("compliant", 0.60),
            ("missing_conservative_therapy", 0.25),
            ("early_imaging", 0.15),
        ),
    },
    "knee_injection": {
        "policy": "POL-KS-INJ-017",
        "variants": (
            ("compliant", 0.70),
            ("no_qualifying_dx", 0.15),
            ("laterality_mismatch", 0.15),
        ),
    },
    "anemia_colonoscopy": {
        "policy": "POL-KS-COL-008",
        "variants": (("compliant", 0.75), ("no_anemia_dx", 0.25)),
    },
    "diabetes_labs": {
        "policy": "POL-OK-LAB-005",
        "variants": (("compliant", 0.80), ("too_frequent", 0.20)),
    },
    "chest_pain_ecg": {
        "policy": "POL-SH-ECG-015",
        "variants": (("symptomatic", 0.85), ("screening_no_symptoms", 0.15)),
    },
    "respiratory_imaging": {
        "policy": "POL-KS-RESP-019",
        "variants": (("compliant", 0.85), ("no_respiratory_dx", 0.15)),
    },
    "pt_over_12": {
        "policy": "POL-OK-PT-021",
        "variants": (("authorized", 0.50), ("over_limit_no_auth", 0.50)),
    },
    "annual_wellness": {
        "policy": "POL-SH-AWV-009",
        "variants": (("yearly", 0.90), ("repeat_within_12_months", 0.10)),
    },
    "office_injectable": {
        "policy": "POL-VD-DRUG-026",
        "variants": (("compliant", 0.80), ("no_qualifying_dx", 0.20)),
    },
    "em_level": {
        "policy": "POL-SV-EM-022",
        "variants": (("supported", 0.80), ("level_not_supported", 0.20)),
    },
    "coverage_gap": {
        "policy": "POL-SV-ELIG-040",
        "variants": (("coverage_gap", 1.0),),
    },
}
# Conservative therapy for back pain (POL-VD-MRI-001): an NSAID order or a
# therapeutic exercise (97110) visit.
NSAID_RXCUIS = frozenset({"197806", "198014"})
# The diagnoses each policy accepts for its gated service (its related_codes).
# A variant planted as "no qualifying diagnosis" carries none of these anywhere
# in the encounter's diagnosis list (the chronic conditions appended after the
# visit's own diagnosis included), and is drawn from patients who hold none.
QUALIFYING_DX = {
    "knee_injection": ("M17.11", "M25.561"),
    "respiratory_imaging": ("J20.9", "J02.9", "J44.9", "J45.909"),
    "chest_pain_ecg": ("R07.9", "I48.91", "I25.10"),
}
# Instances per patient over an 18-month history (assumptions), before the
# eligibility filter each pathway applies.
PATHWAY_INCIDENCE = {
    "lumbar_mri": 0.03,
    "anemia_colonoscopy": 0.02,
    "chest_pain_ecg": 0.02,
    "respiratory_imaging": 0.03,
    "pt_over_12": 0.015,
    "office_injectable": 0.02,
}
# A pathway picks members of the payer whose policy it exercises this many
# times as often, so each policy has instances to deny or overturn.
POLICY_PAYER_WEIGHT = 3.0
COVERAGE_SWITCH_SHARE = 0.08
COVERAGE_GAP_SHARE = 0.01  # of billable encounters (A.5 coverage_gap)
DAILY_COVERAGE_CHANGE = 0.0005

# Directory: (facility type, specialty, org name suffix, number of
# organizations, practitioners per organization). About 45 practitioners.
DIRECTORY = (
    ("clinic", "Family Medicine", "Family Medicine", 3, 4),
    ("clinic", "Internal Medicine", "Internal Medicine", 3, 4),
    ("hospital", "Emergency Medicine", "Regional Hospital", 1, 5),
    ("imaging_center", "Radiology", "Imaging Center", 2, 2),
    ("laboratory", "Laboratory Medicine", "Laboratories", 2, 1),
    ("therapy_clinic", "Physical Therapy", "Physical Therapy", 2, 2),
    ("clinic", "Gastroenterology", "Gastroenterology", 1, 2),
    ("clinic", "Orthopedic Surgery", "Orthopedics", 1, 2),
    ("clinic", "Cardiology", "Cardiology", 1, 2),
    ("ambulance_service", "Emergency Medical Services", "Ambulance Service", 1, 2),
)
HOSPITALISTS = 2  # Internal Medicine at the hospital: the inpatient attendings

# =============================================================================
# Reference lookups
# =============================================================================
_ICD = {code: (desc, billable) for code, desc, _cat, billable in ICD10_ROWS}
_CPT = {code: (desc, code_type) for code, desc, code_type, _cat in CPT_HCPCS_ROWS}
_LOINC = {row[0]: row for row in LOINC_ROWS}
_RXNORM = {row[0]: row for row in RXNORM_ROWS}
_POLICY_PAYER = {p["policy_id"]: p["payer"] for p in POLICIES}
_PAYER_WEIGHT = {row[0]: row[3] for row in PAYER_PROFILE_ROWS}
_PAYER_NAME = {pid: name for name, pid in PAYER_IDS.items()}
_PLANS_BY_PAYER: dict[str, list[tuple]] = {}
for _row in PLAN_ROWS:
    _PLANS_BY_PAYER.setdefault(_row[1], []).append(_row)

PANELS = {
    code: tuple(r[0] for r in LOINC_ROWS if r[6] == code)
    for code in ("80053", "80061", "83036", "85025")
}
VITALS = ("8480-6", "8462-4", "29463-7", "8302-2", "39156-5", "72166-2")
SMOKING_STATUS = (
    ("Never smoker", 0.6),
    ("Former smoker", 0.25),
    ("Current every day smoker", 0.15),
)

for _code in [m.code for m in CHRONIC_MODULES] + [c for c, _w, _rx in ACUTE_MODULES]:
    if not _ICD.get(_code, ("", False))[1]:
        raise ValueError(f"{_code} is not a billable code in ICD10_ROWS")
for _rx in [r for m in CHRONIC_MODULES for r in m.meds] + [
    r for _c, _w, r in ACUTE_MODULES if r
]:
    if _rx not in _RXNORM:
        raise ValueError(f"RxCUI {_rx} is not in ehr_reference_content.RXNORM_ROWS")


# =============================================================================
# Public helpers: the Python twins of the SQL
# =============================================================================
def claim_id_for(encounter_id: str, seq: int = 1) -> str:
    """``concat('CLM-', upper(substr(sha2(concat(encounter_id, '#1'), 256), 1, 12)))``."""
    digest = hashlib.sha256(f"{encounter_id}#{seq}".encode()).hexdigest()
    return "CLM-" + digest[:12].upper()


def member_key(member_id_value: str) -> str:
    """gold_extraction_labels' patient_key expression over a member id.

    ``substr(sha2(upper(regexp_replace(trim(m), '[^A-Za-z0-9]', '')), 256), 1, 16)``.
    Pseudonymization, not de-identification: never in a secure view.
    """
    cleaned = re.sub(r"[^A-Za-z0-9]", "", member_id_value.strip()).upper()
    return hashlib.sha256(cleaned.encode()).hexdigest()[:16]


def primary_episode_id(patient_id: str) -> str:
    """A patient's primary-care EpisodeOfCare: derived from the random patient id
    (never from an identifier), so an increment can reference it without state."""
    digest = hashlib.sha256(f"{patient_id}#primary-care".encode()).hexdigest()
    return "ep-" + digest[:12]


def batch_id_for(generated_at: dt.datetime, seed: int) -> str:
    """``ehr-<yyyymmddThhmmssZ>-<seed>``."""
    stamp = generated_at.astimezone(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return f"ehr-{stamp}-{seed}"


parse_cap = corpus.parse_cap


def plan(
    requested: int, cap: int | None, count_existing: Callable[[], int]
) -> tuple[int, int | None]:
    """(encounters this run may write, encounters that exist) under *cap*.

    corpus.plan's semantics (corpus.admitted): no cap counts nothing; at the cap
    it admits 0; an error counting propagates, so the run fails closed before
    anything is written.
    """
    return corpus.plan(requested, cap, count_existing)


def encounters_written(manifest: Iterable[Mapping]) -> int:
    """Encounters ever written: the manifest's Encounter new_count, summed.

    Counted from the manifest (the ledger), never by listing the volume.
    """
    return sum(
        int(row["new_count"] or 0)
        for row in manifest
        if row["resource_type"] == "Encounter"
    )


# =============================================================================
# The ledger: what a run does next
# =============================================================================
class NotIngested(RuntimeError):
    """A population batch was written but gold has none of it."""


class LedgerError(RuntimeError):
    """The manifest or the landing volume contradicts itself."""


def population_batches(manifest: Iterable[Mapping]) -> list[str]:
    return sorted(
        {row["batch_id"] for row in manifest if row["batch_kind"] == "population"}
    )


def next_action(
    manifest: Sequence[Mapping], *, gold_exists: bool, gold_patients: int
) -> str:
    """``population``, ``increment`` or ``wait``; raises when it must not write.

    * No population batch in the manifest: build the population.
    * A population batch and gold holds patients: build an increment.
    * A population batch, gold's EHR tables exist but hold no patient: the
      population was written but never ingested. Raise (fail closed): a second
      population would duplicate every patient.
    * A population batch and no gold EHR tables yet (before the gold layer is
      deployed): there's no state to grow from, so ``wait``: write nothing,
      succeed, and say why.
    * Two population batches: the ledger is broken. Raise.
    """
    batches = population_batches(manifest)
    if len(batches) > 1:
        raise LedgerError(
            f"the manifest holds {len(batches)} population batches "
            f"({', '.join(batches)}); expected one"
        )
    if not batches:
        return "population"
    if not gold_exists:
        return "wait"
    if gold_patients <= 0:
        raise NotIngested(
            f"population batch {batches[0]} written but not ingested: "
            "run the EHR pipeline"
        )
    return "increment"


def gold_present(exists: Mapping[str, bool]) -> bool:
    """Whether the gold EHR tables an increment reads exist: True when all do,
    False when none does (before the gold layer is deployed).

    Some but not all is a broken deployment, not an undeployed one, so it
    raises: a lost table must never read as "wait" and silently stop the EHR.
    """
    missing = sorted(name for name, ok in exists.items() if not ok)
    if not missing:
        return True
    if len(missing) == len(exists):
        return False
    raise LedgerError(
        f"gold EHR tables partly present: {', '.join(missing)} missing of "
        f"{len(exists)}. Run the EHR pipeline or redeploy it before generating."
    )


def unrecorded_batch_folders(
    folders: Iterable[str], manifest: Iterable[Mapping]
) -> list[str]:
    """Batch folders on the landing volume that the manifest doesn't list.

    A run that wrote files and then died before its manifest append leaves one.
    Building a population over it would land a second population, so the
    notebook stops instead.
    """
    known = {row["batch_id"] for row in manifest}
    return sorted(f for f in folders if f.startswith("ehr-") and f not in known)


# =============================================================================
# Batch and state
# =============================================================================
@dataclass
class Batch:
    """One generated batch: FHIR resources by type plus its ground truth."""

    kind: str  # "population" | "increment"
    seed: int
    population_seed: int
    as_of: dt.date
    params: dict
    resources: dict[str, list[dict]]
    # Ids in this batch that an earlier batch already emitted (an updated
    # Coverage): counted in line_count, not in new_count.
    reemitted: set[str] = field(default_factory=set)
    pathways: list[dict] = field(default_factory=list)
    # Encounters the care pathways added on top of the background rates.
    added_encounter_ids: set[str] = field(default_factory=set)

    def counts(self) -> dict[str, int]:
        return {t: len(self.resources.get(t, ())) for t in RESOURCE_TYPES}


@dataclass
class PatientState:
    patient_id: str
    birth_date: dt.date
    sex: str
    pcp_provider_id: str
    state: str
    chronic: list[tuple[str, str]]  # (condition_id, icd10_code), active
    coverage: dict | None  # the coverage in force on the run date
    utilization: int


@dataclass
class State:
    """What an increment grows from: gold's rows (state_from_rows)."""

    patients: dict[str, PatientState]
    providers: dict[str, dict]
    organizations: dict[str, dict]
    used_ids: set[str]
    home_state: str


def _date(value) -> dt.date | None:
    if value is None or value == "":
        return None
    if isinstance(value, dt.datetime):
        return value.date()
    if isinstance(value, dt.date):
        return value
    return dt.date.fromisoformat(str(value)[:10])


def state_from_rows(
    patients: Iterable[Mapping],
    coverage: Iterable[Mapping],
    conditions: Iterable[Mapping],
    utilization: Iterable[Mapping],
    *,
    providers: Iterable[Mapping],
    organizations: Iterable[Mapping],
    run_date: dt.date | None = None,
) -> State:
    """State from gold rows. Item access only, so
    Spark Rows and dicts both work, like corpus.manifest_paths.

    * patients: patient_id, birth_date, sex, pcp_provider_id, state
    * coverage: coverage_id, patient_id, payer_id, plan_id, member_id, status,
      start_date, end_date
    * conditions: condition_id, patient_id, icd10_code, is_chronic,
      clinical_status
    * utilization: patient_id, encounter_count (the last 365 days)
    * providers: provider_id, specialty, service_line, organization_id
    * organizations: organization_id, facility_type
    """
    used: set[str] = set()
    covs: dict[str, list[dict]] = {}
    for row in coverage:
        cov = {
            "coverage_id": row["coverage_id"],
            "payer_id": row["payer_id"],
            "plan_id": row["plan_id"],
            "member_id": row["member_id"],
            "status": row["status"],
            "start_date": _date(row["start_date"]),
            "end_date": _date(row["end_date"]),
        }
        used.add(cov["coverage_id"])
        covs.setdefault(row["patient_id"], []).append(cov)
    chronic: dict[str, list[tuple[str, str]]] = {}
    for row in conditions:
        used.add(row["condition_id"])
        if row["is_chronic"] and row["clinical_status"] == "active":
            if row["icd10_code"]:
                chronic.setdefault(row["patient_id"], []).append(
                    (row["condition_id"], row["icd10_code"])
                )
    util = {row["patient_id"]: int(row["encounter_count"] or 0) for row in utilization}
    out: dict[str, PatientState] = {}
    states: dict[str, int] = {}
    for row in patients:
        pid = row["patient_id"]
        used.add(pid)
        used.add(primary_episode_id(pid))
        mine = sorted(
            covs.get(pid, []), key=lambda c: (c["start_date"], c["coverage_id"])
        )
        current = None
        for cov in mine:
            if cov["status"] == "active" and (
                run_date is None
                or cov["end_date"] is None
                or cov["end_date"] >= run_date
            ):
                current = cov
        out[pid] = PatientState(
            patient_id=pid,
            birth_date=_date(row["birth_date"]),
            sex=row["sex"],
            pcp_provider_id=row["pcp_provider_id"],
            state=row["state"],
            chronic=sorted(chronic.get(pid, [])),
            coverage=current,
            utilization=util.get(pid, 0),
        )
        states[row["state"]] = states.get(row["state"], 0) + 1
    provs = {}
    for row in providers:
        used.add(row["provider_id"])
        provs[row["provider_id"]] = {
            "specialty": row["specialty"],
            "service_line": row["service_line"],
            "organization_id": row["organization_id"],
        }
    orgs = {}
    for row in organizations:
        used.add(row["organization_id"])
        orgs[row["organization_id"]] = {"facility_type": row["facility_type"]}
    home = max(sorted(states), key=lambda s: states[s]) if states else "NY"
    return State(
        patients=dict(sorted(out.items())),
        providers=dict(sorted(provs.items())),
        organizations=dict(sorted(orgs.items())),
        used_ids=used,
        home_state=home,
    )


def _ref_id(reference: str) -> str:
    return reference.split("/", 1)[1]


def rows_from_batches(*batches: Batch) -> dict[str, list[dict]]:
    """The gold rows state_from_rows takes, built from batches' FHIR (newest
    version of each id wins, as silver does). For tests and the local run;
    gold is the source on a workspace."""
    newest: dict[tuple[str, str], dict] = {}
    for batch in batches:
        for rtype in RESOURCE_TYPES:
            for res in batch.resources.get(rtype, ()):
                key = (rtype, res["id"])
                old = newest.get(key)
                if (
                    old is None
                    or res["meta"]["lastUpdated"] >= old["meta"]["lastUpdated"]
                ):
                    newest[key] = res

    def of(rtype):
        return [r for (t, _i), r in sorted(newest.items()) if t == rtype]

    roles = {_ref_id(r["practitioner"]["reference"]): r for r in of("PractitionerRole")}
    patients = [
        {
            "patient_id": p["id"],
            "birth_date": p["birthDate"],
            "sex": p["gender"],
            "pcp_provider_id": _ref_id(p["generalPractitioner"][0]["reference"]),
            "state": p["address"][0]["state"],
        }
        for p in of("Patient")
    ]
    coverage = [
        {
            "coverage_id": c["id"],
            "patient_id": _ref_id(c["beneficiary"]["reference"]),
            "payer_id": _ref_id(c["payor"][0]["reference"]),
            "plan_id": c["class"][0]["value"],
            "member_id": c["subscriberId"],
            "status": c["status"],
            "start_date": c["period"]["start"],
            "end_date": c["period"].get("end"),
        }
        for c in of("Coverage")
    ]
    conditions = [
        {
            "condition_id": c["id"],
            "patient_id": _ref_id(c["subject"]["reference"]),
            "icd10_code": c["code"]["coding"][0]["code"],
            "is_chronic": c["category"][0]["coding"][0]["code"] == "problem-list-item",
            "clinical_status": c["clinicalStatus"]["coding"][0]["code"],
        }
        for c in of("Condition")
    ]
    counts: dict[str, int] = {}
    for e in of("Encounter"):
        pid = _ref_id(e["subject"]["reference"])
        counts[pid] = counts.get(pid, 0) + 1
    utilization = [
        {"patient_id": k, "encounter_count": v} for k, v in sorted(counts.items())
    ]
    providers = [
        {
            "provider_id": p["id"],
            "specialty": roles[p["id"]]["specialty"][0]["text"],
            "service_line": roles[p["id"]]["code"][0]["text"],
            "organization_id": _ref_id(roles[p["id"]]["organization"]["reference"]),
        }
        for p in of("Practitioner")
    ]
    organizations = [
        {
            "organization_id": o["id"],
            "facility_type": o["type"][0]["coding"][0]["code"],
        }
        for o in of("Organization")
        if o["type"][0]["coding"][0]["system"] == FACILITY_TYPE_SYSTEM
    ]
    return {
        "patients": patients,
        "coverage": coverage,
        "conditions": conditions,
        "utilization": utilization,
        "providers": providers,
        "organizations": organizations,
    }


def state_from_batches(*batches: Batch, run_date: dt.date | None = None) -> State:
    rows = rows_from_batches(*batches)
    used = {r["id"] for b in batches for t in b.resources.values() for r in t}
    state = state_from_rows(
        rows["patients"],
        rows["coverage"],
        rows["conditions"],
        rows["utilization"],
        providers=rows["providers"],
        organizations=rows["organizations"],
        run_date=run_date,
    )
    state.used_ids |= used
    return state


# =============================================================================
# Output: NDJSON, manifest and pathway rows
# =============================================================================
def to_ndjson(batch: Batch) -> dict[str, str]:
    """``{ResourceType: text}`` for every non-empty type, one resource per line.

    ``json.dumps(..., sort_keys=True, separators=(",", ":"))``: byte-identical
    for the same inputs.
    """
    out = {}
    for rtype in RESOURCE_TYPES:
        rows = batch.resources.get(rtype) or []
        if rows:
            out[rtype] = "".join(
                json.dumps(r, sort_keys=True, separators=(",", ":")) + "\n"
                for r in rows
            )
    return out


def manifest_rows(
    batch: Batch,
    paths: Mapping[str, str],
    *,
    batch_id: str,
    generated_at: dt.datetime,
) -> list[dict]:
    """One synthetic_ehr_manifest row per resource type written."""
    params = json.dumps(batch.params, sort_keys=True, separators=(",", ":"))
    rows = []
    for rtype in RESOURCE_TYPES:
        resources = batch.resources.get(rtype) or []
        if not resources:
            continue
        rows.append(
            {
                "batch_id": batch_id,
                "batch_kind": batch.kind,
                "seed": batch.seed,
                "population_seed": batch.population_seed,
                "generator_version": GENERATOR_VERSION,
                "as_of_date": batch.as_of,
                "resource_type": rtype,
                "line_count": len(resources),
                "new_count": sum(
                    1 for r in resources if r["id"] not in batch.reemitted
                ),
                "file_path": paths[rtype],
                "generated_at": generated_at,
                "params": params,
            }
        )
    return rows


def pathway_rows(batch: Batch, *, batch_id: str) -> list[dict]:
    """synthetic_ehr_pathways rows: one per pathway instance."""
    return [
        {
            "pathway_instance_id": p["pathway_instance_id"],
            "patient_id": p["patient_id"],
            "episode_id": p["episode_id"],
            "pathway": p["pathway"],
            "variant": p["variant"],
            "policy_id": p["policy_id"],
            "gated_encounter_id": p["gated_encounter_id"],
            "evidence": json.dumps(
                p["evidence"], sort_keys=True, separators=(",", ":")
            ),
            "batch_id": batch_id,
        }
        for p in batch.pathways
    ]


# =============================================================================
# Small deterministic helpers
# =============================================================================
def _iso(moment: dt.datetime) -> str:
    return moment.astimezone(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _local(day: dt.date, minutes: int) -> dt.datetime:
    """*minutes* after local midnight of *day*, New York time, as UTC."""
    naive = dt.datetime.combine(day, dt.time()) + dt.timedelta(minutes=minutes)
    return naive.replace(tzinfo=TZ).astimezone(dt.timezone.utc)


def local_date(moment_iso: str) -> dt.date:
    """The New York date of a stored UTC timestamp (gold's service_date)."""
    moment = dt.datetime.strptime(moment_iso, "%Y-%m-%dT%H:%M:%SZ").replace(
        tzinfo=dt.timezone.utc
    )
    return moment.astimezone(TZ).date()


def _add_years(day: dt.date, years: int) -> dt.date:
    try:
        return day.replace(year=day.year + years)
    except ValueError:  # 29 February
        return day.replace(year=day.year + years, day=28)


def age_on(birth: dt.date, day: dt.date) -> int:
    return day.year - birth.year - ((day.month, day.day) < (birth.month, birth.day))


def _quota(
    rng: random.Random, n: int, shares: Sequence[tuple[str, float]]
) -> list[str]:
    """*n* labels with each share held exactly (largest remainder), shuffled."""
    raw = [(label, share * n) for label, share in shares]
    counts = {label: int(math.floor(x)) for label, x in raw}
    left = n - sum(counts.values())
    order = sorted(raw, key=lambda lx: (-(lx[1] - math.floor(lx[1])), lx[0]))
    for label, _x in order[:left]:
        counts[label] += 1
    labels = [label for label, _s in shares for _ in range(counts[label])]
    rng.shuffle(labels)
    return labels


def _weighted_sample(
    rng: random.Random, items: Sequence, weights: Sequence[float], k: int
) -> list:
    """k items without replacement, by weight (Efraimidis-Spirakis), in item order."""
    if k <= 0 or not items:
        return []
    keyed = [(rng.random() ** (1.0 / w), i) for i, w in enumerate(weights)]
    keyed.sort(reverse=True)
    chosen = sorted(i for _key, i in keyed[: min(k, len(items))])
    return [items[i] for i in chosen]


def _poisson(rng: random.Random, lam: float) -> int:
    if lam <= 0:
        return 0
    limit, k, p = math.exp(-lam), 0, 1.0
    while True:
        p *= rng.random()
        if p <= limit:
            return k
        k += 1


def _coding(system: str, code: str, display: str | None = None) -> dict:
    out = {"system": system, "code": code}
    if display:
        out["display"] = display
    return out


def _icd(code: str) -> dict:
    return {"coding": [_coding(ICD10_SYSTEM, code, _ICD[code][0])]}


def _proc_code(code: str) -> dict:
    desc, code_type = _CPT[code]
    system = CPT_SYSTEM if code_type == "CPT" else HCPCS_SYSTEM
    return {"coding": [_coding(system, code, desc)]}


def _ref(rtype: str, rid: str) -> dict:
    return {"reference": f"{rtype}/{rid}"}


def _meta(last_updated: str) -> dict:
    return {"lastUpdated": last_updated, "security": [dict(HTEST)]}


# =============================================================================
# The builder (shared by population and increment)
# =============================================================================
@dataclass
class _Chronic:
    condition_id: str
    code: str
    module: str
    onset: dt.date
    in_window: bool
    meds: tuple[str, ...]


@dataclass
class _Patient:
    id: str
    birth_date: dt.date
    sex: str
    pcp: str
    state: str
    chronic: list[_Chronic] = field(default_factory=list)
    coverages: list[dict] = field(default_factory=list)
    seen: set[str] = field(default_factory=set)
    med_last: dict[str, dt.date] = field(default_factory=dict)
    height_cm: float = 170.0
    bmi_base: float = 25.0
    smoking: str = "Never smoker"
    knee_side: str = "right"
    encounters: list[dict] = field(default_factory=list)

    def chronic_on(self, day: dt.date) -> list[_Chronic]:
        return [c for c in self.chronic if c.onset <= day]

    def has(self, module: str) -> bool:
        return any(c.module == module for c in self.chronic)

    def coverage_on(self, day: dt.date) -> dict | None:
        for cov in self.coverages:
            if cov["start"] <= day and (cov["end"] is None or day <= cov["end"]):
                return cov
        return None


class _Builder:
    def __init__(self, rng: random.Random, fake, stamp: str, used_ids: set[str]):
        self.rng = rng
        self.fake = fake
        self.stamp = stamp  # meta.lastUpdated for non-clinical resources
        self.used = set(used_ids)
        self.out: dict[str, list[dict]] = {t: [] for t in RESOURCE_TYPES}
        self.providers: dict[str, dict] = {}  # id -> specialty, line, org, npi
        self.orgs: dict[str, dict] = {}  # id -> facility_type, specialty
        self.patients: dict[str, _Patient] = {}
        self.pathways: list[dict] = []
        self.added: set[str] = set()

    # ---- ids and strings -----------------------------------------------------
    def new_id(self, prefix: str) -> str:
        while True:
            rid = surrogate_key(prefix, self.rng)
            if rid not in self.used:
                self.used.add(rid)
                return rid

    def clean(self, draw: Callable[[], str]) -> str:
        """A Faker string that names no real insurer or public program."""
        for _ in range(50):
            value = draw()
            if not REAL_INSURER_PATTERN.search(value):
                return value
        raise RuntimeError("Faker kept drawing a real insurer's name")

    def address(self, state: str) -> dict:
        return {
            "line": [self.clean(self.fake.street_address)],
            "city": self.clean(self.fake.city),
            "state": state,
            "postalCode": self.fake.zipcode_in_state(state),
        }

    def emit(self, rtype: str, resource: dict) -> dict:
        self.out[rtype].append(resource)
        return resource

    # ---- directory -----------------------------------------------------------
    def build_directory(self, state: str) -> None:
        for facility, specialty, suffix, n_orgs, per_org in DIRECTORY:
            for _ in range(n_orgs):
                org_id = self.new_id("org")
                name = self.clean(lambda: f"{self.fake.last_name()} {suffix}")
                self.emit(
                    "Organization",
                    {
                        "resourceType": "Organization",
                        "id": org_id,
                        "meta": _meta(self.stamp),
                        "active": True,
                        "type": [{"coding": [_coding(FACILITY_TYPE_SYSTEM, facility)]}],
                        "name": name,
                        "address": [self.address(state)],
                    },
                )
                self.orgs[org_id] = {"facility_type": facility, "specialty": specialty}
                staff = [specialty] * per_org
                if facility == "hospital":
                    staff += ["Internal Medicine"] * HOSPITALISTS
                for spec in staff:
                    self.practitioner(spec, org_id)
        for payer in FICTIONAL_PAYERS:
            pid = PAYER_IDS[payer]
            self.used.add(pid)
            self.emit(
                "Organization",
                {
                    "resourceType": "Organization",
                    "id": pid,
                    "meta": _meta(self.stamp),
                    "active": True,
                    "type": [{"coding": [_coding(f"{HL7}/organization-type", "pay")]}],
                    "name": payer,
                    "identifier": [
                        {"system": MEMBER_PREFIX_SYSTEM, "value": member_prefix(payer)}
                    ],
                    "address": [self.address(state)],
                },
            )
        for plan_id, payer_id, _payer, plan_type, plan_name, _w in PLAN_ROWS:
            self.used.add(plan_id)
            self.emit(
                "InsurancePlan",
                {
                    "resourceType": "InsurancePlan",
                    "id": plan_id,
                    "meta": _meta(self.stamp),
                    "status": "active",
                    "type": [{"coding": [_coding(PLAN_TYPE_SYSTEM, plan_type)]}],
                    "name": plan_name,
                    "ownedBy": _ref("Organization", payer_id),
                },
            )

    def practitioner(self, specialty: str, org_id: str) -> str:
        prv = self.new_id("prv")
        given = self.clean(self.fake.first_name)
        family = self.clean(self.fake.last_name)
        npi = fictional_npi(self.rng)
        self.emit(
            "Practitioner",
            {
                "resourceType": "Practitioner",
                "id": prv,
                "meta": _meta(self.stamp),
                "active": True,
                "identifier": [{"system": NPI_SYSTEM, "value": npi}],
                "name": [{"family": family, "given": [given]}],
            },
        )
        line = SPECIALTY_LINE[specialty]
        self.emit(
            "PractitionerRole",
            {
                "resourceType": "PractitionerRole",
                "id": self.new_id("role"),
                "meta": _meta(self.stamp),
                "active": True,
                "practitioner": _ref("Practitioner", prv),
                "organization": _ref("Organization", org_id),
                "specialty": [{"text": specialty}],
                "code": [{"text": line}],
            },
        )
        self.providers[prv] = {
            "specialty": specialty,
            "service_line": line,
            "organization_id": org_id,
            "npi": npi,
        }
        return prv

    def staff(self, specialty: str, facility: str | None = None) -> list[str]:
        return [
            p
            for p, info in self.providers.items()
            if info["specialty"] == specialty
            and (
                facility is None
                or self.orgs[info["organization_id"]]["facility_type"] == facility
            )
        ]

    def pcps(self) -> list[str]:
        return [
            p
            for p, info in self.providers.items()
            if info["specialty"] in ("Family Medicine", "Internal Medicine")
            and self.orgs[info["organization_id"]]["facility_type"] == "clinic"
        ]

    # ---- patients and coverage -------------------------------------------------
    def patient(self, sex: str, birth: dt.date, pcp: str, state: str) -> _Patient:
        pid = self.new_id("pt")
        first = (
            self.fake.first_name_female
            if sex == "female"
            else self.fake.first_name_male
        )
        given = self.clean(first)
        family = self.clean(self.fake.last_name)
        mrn = f"MRN{self.rng.randrange(10**7, 10**8)}"
        while mrn in self.used:
            mrn = f"MRN{self.rng.randrange(10**7, 10**8)}"
        self.used.add(mrn)
        self.emit(
            "Patient",
            {
                "resourceType": "Patient",
                "id": pid,
                "meta": _meta(self.stamp),
                "identifier": [{"system": MRN_SYSTEM, "value": mrn}],
                "name": [{"family": family, "given": [given]}],
                "gender": sex,
                "birthDate": birth.isoformat(),
                "address": [self.address(state)],
                "generalPractitioner": [_ref("Practitioner", pcp)],
            },
        )
        p = _Patient(id=pid, birth_date=birth, sex=sex, pcp=pcp, state=state)
        p.seen.add(pcp)
        p.height_cm = round(
            (
                self.rng.uniform(152, 175)
                if sex == "female"
                else self.rng.uniform(163, 192)
            ),
            1,
        )
        p.smoking = self.rng.choices(
            [s for s, _w in SMOKING_STATUS], weights=[w for _s, w in SMOKING_STATUS]
        )[0]
        self.patients[pid] = p
        return p

    def draw_payer(self, exclude: str | None = None) -> str:
        payers = [pid for pid in _PAYER_WEIGHT if pid != exclude]
        return self.rng.choices(payers, weights=[_PAYER_WEIGHT[p] for p in payers])[0]

    def coverage(
        self,
        patient: _Patient,
        payer_id: str,
        start: dt.date,
        end: dt.date | None,
        member: str | None = None,
    ) -> dict:
        plans = _PLANS_BY_PAYER[payer_id]
        plan_row = self.rng.choices(plans, weights=[r[5] for r in plans])[0]
        if member is None:
            member = member_id(_PAYER_NAME[payer_id], self.rng)
            while member in self.used:
                member = member_id(_PAYER_NAME[payer_id], self.rng)
            self.used.add(member)
        cov = {
            "id": self.new_id("cov"),
            "payer_id": payer_id,
            "plan_id": plan_row[0],
            "plan_name": plan_row[4],
            "member_id": member,
            "start": start,
            "end": end,
        }
        patient.coverages.append(cov)
        return cov

    def coverage_resource(
        self, patient: _Patient, cov: dict, last_updated: str
    ) -> dict:
        period = {"start": cov["start"].isoformat()}
        if cov["end"] is not None:
            period["end"] = cov["end"].isoformat()
        return {
            "resourceType": "Coverage",
            "id": cov["id"],
            "meta": _meta(last_updated),
            "status": "cancelled" if cov["end"] is not None else "active",
            "identifier": [{"system": MEMBER_ID_SYSTEM, "value": cov["member_id"]}],
            "subscriberId": cov["member_id"],
            "beneficiary": _ref("Patient", patient.id),
            "relationship": {
                "coding": [_coding(f"{HL7}/subscriber-relationship", "self")]
            },
            "period": period,
            "payor": [_ref("Organization", cov["payer_id"])],
            "class": [
                {
                    "type": {"coding": [_coding(f"{HL7}/coverage-class", "plan")]},
                    "value": cov["plan_id"],
                    "name": cov["plan_name"],
                }
            ],
            "order": 1,
        }

    def episode(
        self,
        eid: str,
        patient: _Patient,
        kind: str,
        start: dt.date,
        end: dt.date | None,
        org_id: str,
        manager: str,
        last_updated: str,
    ) -> dict:
        period = {"start": start.isoformat()}
        if end is not None:
            period["end"] = end.isoformat()
        return self.emit(
            "EpisodeOfCare",
            {
                "resourceType": "EpisodeOfCare",
                "id": eid,
                "meta": _meta(last_updated),
                "status": "finished" if end is not None else "active",
                "type": [{"text": kind}],
                "patient": _ref("Patient", patient.id),
                "managingOrganization": _ref("Organization", org_id),
                "careManager": _ref("Practitioner", manager),
                "period": period,
            },
        )

    # ---- clinical resources ----------------------------------------------------
    def condition(
        self,
        patient: _Patient,
        code: str,
        *,
        chronic: bool,
        onset: dt.date,
        encounter_id: str | None,
        last_updated: str,
        abatement: dt.date | None = None,
        as_of: dt.date | None = None,
        cid: str | None = None,
    ) -> str:
        cid = cid or self.new_id("cond")
        resolved = abatement is not None and (as_of is None or abatement <= as_of)
        res = {
            "resourceType": "Condition",
            "id": cid,
            "meta": _meta(last_updated),
            "clinicalStatus": {
                "coding": [
                    _coding(
                        f"{HL7}/condition-clinical",
                        "resolved" if resolved else "active",
                    )
                ]
            },
            "category": [
                {
                    "coding": [
                        _coding(
                            f"{HL7}/condition-category",
                            "problem-list-item" if chronic else "encounter-diagnosis",
                        )
                    ]
                }
            ],
            "code": _icd(code),
            "subject": _ref("Patient", patient.id),
            "onsetDateTime": onset.isoformat(),
            "recordedDate": onset.isoformat(),
        }
        if encounter_id:
            res["encounter"] = _ref("Encounter", encounter_id)
        if resolved:
            res["abatementDateTime"] = abatement.isoformat()
        self.emit("Condition", res)
        return cid

    def encounter(
        self,
        patient: _Patient,
        cls: str,
        start: dt.datetime,
        end: dt.datetime,
        *,
        provider: str,
        dx: list[tuple[str, str]],  # (condition_id, code), rank order
        visit_code: str | None,
        episode_id: str | None,
        added: bool = False,
    ) -> dict:
        eid = self.new_id("enc")
        org = self.providers[provider]["organization_id"]
        line = self.providers[provider]["service_line"]
        if cls == "inpatient":
            line = (
                "Cardiology"
                if dx and dx[0][1] in ("I50.9", "I48.91", "I25.10")
                else "Primary Care"
            )
        types = [{"coding": [_coding(ENCOUNTER_CLASS_SYSTEM, cls)]}]
        if visit_code:
            types.append(_proc_code(visit_code))
        res = {
            "resourceType": "Encounter",
            "id": eid,
            "meta": _meta(_iso(end)),
            "status": "finished",
            "class": _coding(f"{HL7}/v3-ActCode", FHIR_CLASS[cls]),
            "type": types,
            "serviceType": {"text": line},
            "subject": _ref("Patient", patient.id),
            "participant": [{"individual": _ref("Practitioner", provider)}],
            "period": {"start": _iso(start), "end": _iso(end)},
            "reasonCode": [_icd(dx[0][1])],
            "diagnosis": [
                {
                    "condition": _ref("Condition", cid),
                    "use": {"coding": [_coding(f"{HL7}/diagnosis-role", "billing")]},
                    "rank": i,
                }
                for i, (cid, _code) in enumerate(dx[:12], 1)
            ],
            "serviceProvider": _ref("Organization", org),
        }
        if episode_id:
            res["episodeOfCare"] = [_ref("EpisodeOfCare", episode_id)]
        self.emit("Encounter", res)
        enc = {
            "id": eid,
            "patient": patient,
            "cls": cls,
            "start": start,
            "end": end,
            "day": start.astimezone(TZ).date(),
            "provider": provider,
            "org": org,
            "dx": list(dx),
            "visit_code": visit_code,
            "resource": res,
            "visit_proc": None,
            "episode": episode_id,
            "added": added,
        }
        patient.encounters.append(enc)
        patient.seen.add(provider)
        if added:
            self.added.add(eid)
        if visit_code:
            enc["visit_proc"] = self.procedure(enc, visit_code)
        return enc

    def procedure(
        self,
        enc: dict,
        code: str,
        *,
        units: int = 1,
        reason: str | None = None,
        side: str | None = None,
        performer: str | None = None,
        offset_min: int = 5,
    ) -> dict:
        when = min(enc["start"] + dt.timedelta(minutes=offset_min), enc["end"])
        res = {
            "resourceType": "Procedure",
            "id": self.new_id("proc"),
            "meta": _meta(_iso(enc["end"])),
            "status": "completed",
            "code": _proc_code(code),
            "subject": _ref("Patient", enc["patient"].id),
            "encounter": _ref("Encounter", enc["id"]),
            "performedDateTime": _iso(when),
            "performer": [
                {"actor": _ref("Practitioner", performer or enc["provider"])}
            ],
            "reasonCode": [_icd(reason or enc["dx"][0][1])],
            "extension": [{"url": BILLING_UNITS_URL, "valueInteger": units}],
        }
        if side:
            res["bodySite"] = [{"text": f"{side} knee"}]
        return self.emit("Procedure", res)

    def medication(
        self,
        enc: dict,
        rxcui: str,
        reason: str,
        *,
        days: int,
        as_of: dt.date,
    ) -> dict:
        start = enc["day"]
        end = start + dt.timedelta(days=days)
        authored = min(enc["start"] + dt.timedelta(minutes=10), enc["end"])
        res = {
            "resourceType": "MedicationRequest",
            "id": self.new_id("med"),
            "meta": _meta(_iso(enc["end"])),
            "status": "completed" if end < as_of else "active",
            "intent": "order",
            "medicationCodeableConcept": {
                "coding": [_coding(RXNORM_SYSTEM, rxcui, _RXNORM[rxcui][1])]
            },
            "subject": _ref("Patient", enc["patient"].id),
            "encounter": _ref("Encounter", enc["id"]),
            "authoredOn": _iso(authored),
            "requester": _ref("Practitioner", enc["provider"]),
            "reasonCode": [_icd(reason)],
            "dispenseRequest": {
                "validityPeriod": {"start": start.isoformat(), "end": end.isoformat()}
            },
        }
        enc["patient"].med_last[rxcui] = start
        return self.emit("MedicationRequest", res)

    def observation(self, enc: dict, code: str, value, offset_min: int = 3) -> dict:
        _c, desc, category, unit, low, high, _panel = _LOINC[code]
        when = min(enc["start"] + dt.timedelta(minutes=offset_min), enc["end"])
        res = {
            "resourceType": "Observation",
            "id": self.new_id("obs"),
            "meta": _meta(_iso(enc["end"])),
            "status": "final",
            "category": [
                {"coding": [_coding(f"{HL7}/observation-category", category)]}
            ],
            "code": {"coding": [_coding(LOINC_SYSTEM, code, desc)]},
            "subject": _ref("Patient", enc["patient"].id),
            "encounter": _ref("Encounter", enc["id"]),
            "effectiveDateTime": _iso(when),
        }
        if isinstance(value, str):
            res["valueString"] = value
        else:
            res["valueQuantity"] = {
                "value": value,
                "unit": unit,
                "system": UCUM_SYSTEM,
                "code": unit,
            }
            if low is not None or high is not None:
                rng_ = {}
                if low is not None:
                    rng_["low"] = {
                        "value": low,
                        "unit": unit,
                        "system": UCUM_SYSTEM,
                        "code": unit,
                    }
                if high is not None:
                    rng_["high"] = {
                        "value": high,
                        "unit": unit,
                        "system": UCUM_SYSTEM,
                        "code": unit,
                    }
                res["referenceRange"] = [rng_]
                # Strict bounds : equal to a bound is N.
                flag = (
                    "H"
                    if high is not None and value > high
                    else ("L" if low is not None and value < low else "N")
                )
                res["interpretation"] = [
                    {"coding": [_coding(f"{HL7}/v3-ObservationInterpretation", flag)]}
                ]
        return self.emit("Observation", res)

    # ---- encounter content -----------------------------------------------------
    def vitals(self, enc: dict) -> None:
        p = enc["patient"]
        rng = self.rng
        htn = p.has("hypertension")
        obese = p.has("obesity")
        sbp = round(rng.uniform(132, 165) if htn else rng.uniform(104, 124))
        dbp = round(rng.uniform(82, 100) if htn else rng.uniform(62, 80))
        bmi = round(p.bmi_base + rng.uniform(-0.8, 0.8), 1)
        bmi = max(30.0, bmi) if obese else min(29.9, max(18.5, bmi))
        weight = round(bmi * (p.height_cm / 100) ** 2, 1)
        for i, (code, value) in enumerate(
            (
                ("8480-6", float(sbp)),
                ("8462-4", float(dbp)),
                ("29463-7", weight),
                ("8302-2", p.height_cm),
                ("39156-5", bmi),
                ("72166-2", p.smoking),
            )
        ):
            self.observation(enc, code, value, offset_min=1 + i)

    def lab_value(self, p: _Patient, code: str, *, anemic: bool | None = None) -> float:
        u = self.rng.uniform
        anemic = p.has("anemia") if anemic is None else anemic
        dm = p.has("diabetes")
        dm_high = any(c.code == "E11.65" for c in p.chronic)
        ckd = p.has("ckd")
        lipids = p.has("hyperlipidemia") or p.has("coronary")
        values = {
            "4548-4": (u(8.0, 10.5) if dm_high else u(6.6, 8.4)) if dm else u(4.6, 5.6),
            "2345-7": u(130, 240) if dm else u(72, 99),
            "2160-0": u(1.4, 2.6) if ckd else u(0.6, 1.2),
            "33914-3": u(30, 59) if ckd else u(62, 115),
            "2951-2": u(136, 145),
            "2823-3": u(4.5, 5.6) if ckd else u(3.6, 5.0),
            "2093-3": u(205, 280) if lipids else u(140, 199),
            "2571-8": u(155, 320) if lipids else u(60, 149),
            "2085-9": u(32, 48) if lipids else u(42, 80),
            "18262-6": u(130, 190) if lipids else u(60, 99),
            "718-7": (
                u(8.5, 11.5)
                if anemic
                else (u(12.2, 15.5) if p.sex == "female" else u(13.5, 17.2))
            ),
            "6690-2": u(4.6, 10.5),
            "777-3": u(160, 420),
        }
        value = values[code]
        return float(round(value)) if value >= 100 else round(value, 1)

    def labs(
        self,
        enc: dict,
        panels: Sequence[str],
        *,
        performer: str | None = None,
        anemic=None,
    ):
        if not panels:
            return
        self.procedure(enc, "36415", performer=performer, offset_min=4)
        for k, panel in enumerate(panels):
            self.procedure(enc, panel, performer=performer, offset_min=6 + k)
            for code in PANELS[panel]:
                value = self.lab_value(enc["patient"], code, anemic=anemic)
                self.observation(enc, code, value, offset_min=8 + k)

    def visit_code(self, p: _Patient, provider: str, day: dt.date) -> str:
        n = len(p.chronic_on(day))
        if provider in p.seen:
            return "99214" if n >= 2 else "99213"
        return "99204" if n >= 2 else "99203"

    def chronic_dx(self, p: _Patient, day: dt.date, first: str | None = None) -> list:
        """The patient's active chronic conditions on *day*, as (id, code)."""
        dx = [(c.condition_id, c.code) for c in p.chronic_on(day) if c.code != first]
        return dx

    def renew(self, enc: dict, as_of: dt.date) -> None:
        """Start or renew each chronic medication at a primary-care visit."""
        p = enc["patient"]
        for c in p.chronic_on(enc["day"]):
            for rx in c.meds:
                last = p.med_last.get(rx)
                if last is None or (enc["day"] - last).days >= 150:
                    self.medication(enc, rx, c.code, days=180, as_of=as_of)


# =============================================================================
# Population
# =============================================================================
def _times(
    rng: random.Random, day: dt.date, cls: str
) -> tuple[dt.datetime, dt.datetime]:
    if cls == "emergency":
        start = rng.randrange(6 * 60, 18 * 60, 5)
        length = rng.randrange(120, 300, 5)
    elif cls == "wellness":
        start, length = rng.randrange(8 * 60, 16 * 60, 15), rng.randrange(30, 61, 5)
    elif cls == "outpatient":
        start, length = rng.randrange(7 * 60, 16 * 60, 15), rng.randrange(15, 61, 5)
    elif cls == "urgentcare":
        start, length = rng.randrange(8 * 60, 18 * 60, 15), rng.randrange(30, 91, 5)
    else:
        start, length = rng.randrange(8 * 60, 16 * 60, 15), rng.randrange(15, 41, 5)
    return _local(day, start), _local(day, start + length)


def build_population(
    size: int,
    *,
    seed: int,
    as_of: dt.date,
    history_months: int = 18,
) -> Batch:
    """A population of *size* adults with *history_months* of history to *as_of*.

    Deterministic: the same (seed, size, as_of, history_months) gives the same
    batch, byte for byte through to_ndjson.
    """
    from faker import Faker

    if size < 1:
        raise ValueError("size must be at least 1")
    rng = random.Random(seed)
    fake = Faker("en_US")
    fake.seed_instance(seed)
    stamp = _iso(dt.datetime.combine(as_of, dt.time(), dt.timezone.utc))
    b = _Builder(rng, fake, stamp, set())
    window_days = round(history_months * 365.25 / 12)
    window_start = as_of - dt.timedelta(days=window_days)
    last_day = as_of - dt.timedelta(days=1)
    years = window_days / 365.25

    home = fake.state_abbr(
        include_territories=False, include_freely_associated_states=False
    )
    b.build_directory(home)
    pcps = b.pcps()

    # ---- patients ----------------------------------------------------------
    sexes = _quota(rng, size, (("female", FEMALE_SHARE), ("male", 1 - FEMALE_SHARE)))
    bands = _quota(rng, size, [(f"{lo}-{hi}", w) for lo, hi, w in AGE_BANDS])
    patients: list[_Patient] = []
    for sex, band in zip(sexes, bands):
        lo, hi = (int(x) for x in band.split("-"))
        age = rng.randint(lo, hi)
        latest = _add_years(as_of, -age)
        earliest = _add_years(as_of, -age - 1) + dt.timedelta(days=1)
        birth = earliest + dt.timedelta(
            days=rng.randrange((latest - earliest).days + 1)
        )
        patients.append(b.patient(sex, birth, rng.choice(pcps), home))

    # ---- chronic modules (exact prevalence among the eligible) -------------
    for module in CHRONIC_MODULES:
        eligible = [
            p for p in patients if age_on(p.birth_date, as_of) >= module.min_age
        ]
        k = round(module.prevalence * len(eligible))
        weights = [
            (0.5 + (age_on(p.birth_date, as_of) - 18) / 24) if module.older else 1.0
            for p in eligible
        ]
        for p in _weighted_sample(rng, eligible, weights, k):
            code = module.code
            if (
                module.name == "diabetes"
                and rng.random() < DIABETES_HYPERGLYCEMIA_SHARE
            ):
                code = "E11.65"
            adult = _add_years(p.birth_date, 18)
            earliest = max(adult, window_start - dt.timedelta(days=3650))
            if earliest >= window_start:
                earliest = adult
            onset = earliest + dt.timedelta(
                days=rng.randrange(max(1, (window_start - earliest).days))
            )
            in_window = rng.random() < IN_WINDOW_ONSET_SHARE
            p.chronic.append(
                _Chronic(
                    b.new_id("cond"), code, module.name, onset, in_window, module.meds
                )
            )
            if module.name == "knee_osteoarthritis":
                p.knee_side = (
                    "right" if rng.random() < KNEE_PAIN_RIGHT_SHARE else "left"
                )
                pain = "M25.561" if p.knee_side == "right" else "M25.562"
                p.chronic.append(
                    _Chronic(b.new_id("cond"), pain, "knee_pain", onset, in_window, ())
                )
    for p in patients:
        obese = p.has("obesity")
        p.bmi_base = rng.uniform(30.5, 40) if obese else rng.uniform(19.5, 29.5)

    # ---- coverage ----------------------------------------------------------
    for p in patients:
        start = window_start - dt.timedelta(days=rng.randrange(30, 1500))
        b.coverage(p, b.draw_payer(), start, None)
    switchers = rng.sample(patients, round(COVERAGE_SWITCH_SHARE * size))
    for p in switchers:
        old = p.coverages[0]
        switch = window_start + dt.timedelta(
            days=rng.randrange(30, max(31, window_days - 30))
        )
        old["end"] = switch - dt.timedelta(days=1)
        b.coverage(p, b.draw_payer(exclude=old["payer_id"]), switch, None)

    # ---- background encounters ---------------------------------------------
    mult = {}
    for p in patients:
        m = min(CHRONIC_MULTIPLIER_CAP, CHRONIC_MULTIPLIER ** len(p.chronic_on(as_of)))
        if age_on(p.birth_date, as_of) >= 65:
            m *= SENIOR_MULTIPLIER
        mult[p.id] = m
    mean_m = sum(mult.values()) / len(mult)
    plans: dict[str, list[tuple[dt.date, str]]] = {}
    for p in patients:
        dates: list[tuple[dt.date, str]] = []
        first = window_start + dt.timedelta(days=rng.randrange(0, 365))
        day = first
        while day <= last_day:
            dates.append((day, "wellness"))
            day = day + dt.timedelta(days=rng.randrange(365, 401))
        for cls, rate in ENCOUNTER_RATES.items():
            if cls == "wellness":
                continue
            n = _poisson(rng, rate * years * mult[p.id] / mean_m)
            for _ in range(n):
                day = window_start + dt.timedelta(days=rng.randrange(window_days))
                dates.append((day, cls))
        dates.sort()
        plans[p.id] = dates
        # In-window onsets land on one of the patient's own sick or wellness visits.
        visit_days = [
            d for d, c in dates if c in ("ambulatory", "wellness", "urgentcare")
        ]
        for c in p.chronic:
            if c.in_window and visit_days and c.module != "knee_pain":
                c.onset = rng.choice(visit_days)
            elif c.in_window:
                c.in_window = False
        for c in p.chronic:
            if c.module == "knee_pain":
                oa = next(x for x in p.chronic if x.module == "knee_osteoarthritis")
                c.onset, c.in_window = oa.onset, oa.in_window

    for p in patients:
        b.episode(
            primary_episode_id(p.id),
            p,
            "primary-care",
            p.coverages[0]["start"],
            None,
            b.providers[p.pcp]["organization_id"],
            p.pcp,
            stamp,
        )
        b.used.add(primary_episode_id(p.id))
        for day, cls in plans[p.id]:
            _background(b, p, cls, day, as_of=as_of, last_day=last_day)

    # ---- care pathways (on top) --------------------------------------------
    ctx = _PathwayContext(b, patients, window_start, last_day, as_of)
    _lumbar_mri(ctx)
    _knee_injection(ctx)
    _anemia_colonoscopy(ctx)
    _diabetes_labs(ctx)
    _chest_pain_ecg(ctx)
    _respiratory_imaging(ctx)
    _pt_over_12(ctx)
    _office_injectable(ctx)
    _annual_wellness(ctx)
    _coverage_gaps(ctx)
    _em_level(ctx)

    # ---- chronic Condition resources, coverage, policy ids -----------------
    for p in patients:
        cited: dict[str, dict] = {}
        for enc in sorted(p.encounters, key=lambda e: e["start"]):
            for cid, _code in enc["dx"]:
                cited.setdefault(cid, enc)
        for c in p.chronic:
            enc = cited.get(c.condition_id) if c.in_window else None
            b.condition(
                p,
                c.code,
                chronic=True,
                onset=c.onset,
                encounter_id=enc["id"] if enc else None,
                last_updated=_iso(enc["end"]) if enc else stamp,
                cid=c.condition_id,
            )
        for cov in p.coverages:
            b.emit("Coverage", b.coverage_resource(p, cov, stamp))
    _finish_pathways(b)

    params = {
        "size": size,
        "seed": seed,
        "as_of": as_of.isoformat(),
        "history_months": history_months,
        "home_state": home,
    }
    return Batch(
        kind="population",
        seed=seed,
        population_seed=seed,
        as_of=as_of,
        params=params,
        resources=_sorted_resources(b),
        pathways=b.pathways,
        added_encounter_ids=set(b.added),
    )


def _sorted_resources(b: _Builder) -> dict[str, list[dict]]:
    """Resources by type in a stable order: by id within each type."""
    return {t: sorted(b.out[t], key=lambda r: r["id"]) for t in RESOURCE_TYPES}


def _pick_acute(
    rng: random.Random, exclude: Iterable[str] = ()
) -> tuple[str, str | None]:
    options = [(c, w, rx) for c, w, rx in ACUTE_MODULES if c not in set(exclude)]
    c, _w, rx = rng.choices(options, weights=[w for _c, w, _r in options])[0]
    return c, rx


def _new_encounter_with_dx(
    b: _Builder,
    p: _Patient,
    cls: str,
    start: dt.datetime,
    end: dt.datetime,
    *,
    provider: str,
    first: list[tuple[str | None, str]],
    as_of: dt.date,
    visit: str | None,
    episode_id: str | None,
    added: bool = False,
    abate: tuple[int, int] = (7, 22),
    exclude: Iterable[str] = (),
) -> dict:
    """An encounter whose leading diagnoses are *first*: (condition_id, code)
    pairs, where a None id means a new acute Condition recorded at it (resolving
    *abate* days later). The patient's active chronic conditions follow, ranked
    after, except any code in *exclude* (a variant whose chart must lack a
    qualifying diagnosis)."""
    day = start.astimezone(TZ).date()
    pre_ids = [b.new_id("cond") if cid is None else cid for cid, _code in first]
    dx = list(zip(pre_ids, [code for _cid, code in first]))
    seen_codes = {code for _cid, code in dx} | set(exclude)
    dx += [(cid, code) for cid, code in b.chronic_dx(p, day) if code not in seen_codes]
    enc = b.encounter(
        p,
        cls,
        start,
        end,
        provider=provider,
        dx=dx[:12],
        visit_code=visit,
        episode_id=episode_id,
        added=added,
    )
    for (cid, code), (orig, _c) in zip(dx, first):
        if orig is None:
            if code in ("Z00.00", "Z23"):
                b.condition(
                    p,
                    code,
                    chronic=False,
                    onset=day,
                    encounter_id=enc["id"],
                    last_updated=_iso(end),
                    abatement=day,
                    as_of=as_of,
                    cid=cid,
                )
            else:
                onset = day - dt.timedelta(days=b.rng.randrange(0, 4))
                b.condition(
                    p,
                    code,
                    chronic=False,
                    onset=onset,
                    encounter_id=enc["id"],
                    last_updated=_iso(end),
                    abatement=day + dt.timedelta(days=b.rng.randrange(*abate)),
                    as_of=as_of,
                    cid=cid,
                )
    return enc


def _background(
    b: _Builder,
    p: _Patient,
    cls: str,
    day: dt.date,
    *,
    as_of: dt.date,
    last_day: dt.date,
) -> None:
    rng = b.rng
    ep = primary_episode_id(p.id)
    chronic_today = p.chronic_on(day)
    if cls == "wellness":
        start, end = _times(rng, day, cls)
        first = [(None, "Z00.00")]
        flu = day.month in FLU_SEASON_MONTHS and rng.random() < FLU_SHOT_SHARE
        if flu:
            first.append((None, "Z23"))
        enc = _new_encounter_with_dx(
            b,
            p,
            cls,
            start,
            end,
            provider=p.pcp,
            first=first,
            as_of=as_of,
            visit="G0439",
            episode_id=ep,
        )
        if flu:
            b.procedure(enc, "G0008", reason="Z23")
            b.procedure(enc, "90471", reason="Z23")
        b.vitals(enc)
        panels = []
        if rng.random() < 0.5 or p.has("anemia"):
            panels.append("85025")
        age = age_on(p.birth_date, day)
        if age >= 50 or p.has("hypertension") or p.has("ckd") or p.has("diabetes"):
            panels.append("80053")
        if (
            p.has("hyperlipidemia")
            or p.has("coronary")
            or (age >= 40 and rng.random() < 0.5)
        ):
            panels.append("80061")
        b.labs(enc, panels)
        b.renew(enc, as_of)
        return
    if cls in ("ambulatory", "urgentcare"):
        start, end = _times(rng, day, cls)
        provider = p.pcp
        if cls == "ambulatory" and rng.random() < 0.25:
            spec = None
            if (
                p.has("coronary")
                or p.has("atrial_fibrillation")
                or p.has("heart_failure")
            ):
                spec = "Cardiology"
            elif p.has("knee_osteoarthritis"):
                spec = "Orthopedic Surgery"
            elif p.has("gerd"):
                spec = "Gastroenterology"
            if spec:
                provider = rng.choice(b.staff(spec))
        if cls == "urgentcare":
            org = b.providers[p.pcp]["organization_id"]
            provider = rng.choice(
                [x for x, i in b.providers.items() if i["organization_id"] == org]
            )
        followup = chronic_today and cls == "ambulatory" and rng.random() < 0.6
        if followup:
            c = rng.choice(chronic_today)
            first = [(c.condition_id, c.code)]
            rx = None
        else:
            code, rx = _pick_acute(rng)
            first = [(None, code)]
        visit = b.visit_code(p, provider, day)
        enc = _new_encounter_with_dx(
            b,
            p,
            cls,
            start,
            end,
            provider=provider,
            first=first,
            as_of=as_of,
            visit=visit,
            episode_id=ep,
        )
        b.vitals(enc)
        if rx:
            b.medication(enc, rx, first[0][1], days=rng.randrange(7, 15), as_of=as_of)
        if provider == p.pcp and cls == "ambulatory":
            b.renew(enc, as_of)
        if b.providers[provider]["specialty"] == "Cardiology" and p.has(
            "atrial_fibrillation"
        ):
            b.procedure(enc, "93000", reason="I48.91")
        return
    if cls == "outpatient":
        start, end = _times(rng, day, cls)
        roll = rng.random()
        if roll < 0.15 and (p.has("copd") or p.has("asthma")):
            provider = rng.choice(b.staff("Radiology"))
            code = "J44.9" if p.has("copd") else "J45.909"
            c = next(x for x in p.chronic if x.code == code)
            if c.onset > day:
                c = None
            first = [(c.condition_id, code)] if c else [(None, "J20.9")]
            enc = _new_encounter_with_dx(
                b,
                p,
                cls,
                start,
                end,
                provider=provider,
                first=first,
                as_of=as_of,
                visit=None,
                episode_id=ep,
            )
            b.procedure(enc, "71046")
            return
        if roll < 0.25 and p.has("knee_osteoarthritis"):
            provider = rng.choice(b.staff("Radiology"))
            pain = next(x for x in p.chronic if x.module == "knee_pain")
            if pain.onset <= day:
                enc = _new_encounter_with_dx(
                    b,
                    p,
                    cls,
                    start,
                    end,
                    provider=provider,
                    first=[(pain.condition_id, pain.code)],
                    as_of=as_of,
                    visit=None,
                    episode_id=ep,
                )
                b.procedure(enc, "73721", side=p.knee_side)
                return
        provider = rng.choice(b.staff("Laboratory Medicine"))
        if chronic_today:
            c = rng.choice(chronic_today)
            first = [(c.condition_id, c.code)]
        else:
            first = [(None, "Z00.00")]
        enc = _new_encounter_with_dx(
            b,
            p,
            cls,
            start,
            end,
            provider=provider,
            first=first,
            as_of=as_of,
            visit=None,
            episode_id=ep,
        )
        panels = ["85025"] if (p.has("anemia") or rng.random() < 0.5) else []
        if p.has("ckd") or p.has("hypertension") or not panels:
            panels.append("80053")
        if p.has("hyperlipidemia") or p.has("coronary"):
            panels.append("80061")
        b.labs(enc, panels)
        return
    if cls == "emergency":
        start, end = _times(rng, day, cls)
        provider = rng.choice(b.staff("Emergency Medicine", "hospital"))
        exacerbation = [
            c
            for c in chronic_today
            if c.code in ("J44.9", "I50.9", "J45.909", "I48.91")
        ]
        if exacerbation and rng.random() < 0.5:
            c = rng.choice(exacerbation)
            first = [(c.condition_id, c.code)]
            visit = "99285" if c.code in ("J44.9", "I50.9") else "99283"
        else:
            code, _rx = _pick_acute(rng, exclude=("U09.9", "M54.50"))
            first = [(None, code)]
            visit = "99283"
        enc = _new_encounter_with_dx(
            b,
            p,
            cls,
            start,
            end,
            provider=provider,
            first=first,
            as_of=as_of,
            visit=visit,
            episode_id=ep,
        )
        b.vitals(enc)
        if rng.random() < 0.2:
            b.procedure(
                enc,
                "A0428",
                performer=rng.choice(b.staff("Emergency Medical Services")),
                offset_min=1,
            )
        if rng.random() < 0.4:
            b.labs(enc, ["85025", "80053"])
        if first[0][1] in ("I48.91", "I50.9"):
            b.procedure(enc, "93000")
        return
    if cls == "inpatient":
        los = rng.randrange(1, 7)
        day = min(day, last_day - dt.timedelta(days=los))
        start = _local(day, rng.randrange(8 * 60, 20 * 60, 15))
        end = _local(day + dt.timedelta(days=los), rng.randrange(10 * 60, 14 * 60, 15))
        provider = rng.choice(b.staff("Internal Medicine", "hospital"))
        chronic_today = p.chronic_on(day)
        serious = [c for c in chronic_today if c.code in ("I50.9", "J44.9", "I48.91")]
        if serious:
            c = rng.choice(serious)
            first = [(c.condition_id, c.code)]
        else:
            code = rng.choice(("N39.0", "U07.1", "J20.9", "R10.9"))
            first = [(None, code)]
        enc = _new_encounter_with_dx(
            b,
            p,
            cls,
            start,
            end,
            provider=provider,
            first=first,
            as_of=as_of,
            visit=None,
            episode_id=ep,
        )
        b.vitals(enc)
        b.labs(enc, ["85025", "80053"])
        if first[0][1] in ("I50.9", "I48.91"):
            b.procedure(enc, "93000")
        if first[0][1] in ("J44.9", "J20.9"):
            b.procedure(enc, "71046")


# =============================================================================
# Care pathways (A.5)
# =============================================================================
@dataclass
class _PathwayContext:
    b: _Builder
    patients: list[_Patient]
    window_start: dt.date
    last_day: dt.date
    as_of: dt.date
    # Patients whose planted variant says "no conservative therapy": no later
    # pathway may give them an NSAID or physical therapy.
    reserved: set[str] = field(default_factory=set)

    @property
    def rng(self) -> random.Random:
        return self.b.rng

    def therapy_days(self, p: _Patient) -> list[dt.date]:
        """Days the patient already has an NSAID order or a 97110 visit."""
        days = [
            local_date(m["authoredOn"])
            for m in self.b.out["MedicationRequest"]
            if m["subject"]["reference"] == f"Patient/{p.id}"
            and m["medicationCodeableConcept"]["coding"][0]["code"] in NSAID_RXCUIS
        ]
        days += [
            local_date(r["performedDateTime"])
            for r in self.b.out["Procedure"]
            if r["subject"]["reference"] == f"Patient/{p.id}"
            and r["code"]["coding"][0]["code"] == "97110"
        ]
        return days

    def choose(self, pathway: str, eligible: list[_Patient], k: int) -> list[_Patient]:
        eligible = [p for p in eligible if p.id not in self.reserved]
        payer = PAYER_IDS[_POLICY_PAYER[PATHWAYS[pathway]["policy"]]]
        weights = [
            POLICY_PAYER_WEIGHT if p.coverages[-1]["payer_id"] == payer else 1.0
            for p in eligible
        ]
        return _weighted_sample(self.rng, eligible, weights, k)

    def variants(self, pathway: str, n: int) -> list[str]:
        return _quota(self.rng, n, PATHWAYS[pathway]["variants"])

    def start_day(self, span: int) -> dt.date | None:
        room = (self.last_day - self.window_start).days - span
        if room < 0:
            return None
        return self.window_start + dt.timedelta(days=self.rng.randrange(room + 1))

    def record(self, pathway, variant, p, episode_id, gated, encounters, **evidence):
        self.b.pathways.append(
            {
                "pathway_instance_id": self.b.new_id("pw"),
                "patient_id": p.id,
                "episode_id": episode_id,
                "pathway": pathway,
                "variant": variant,
                "policy_id": None,  # set by _finish_pathways from the coverage
                "gated_encounter_id": gated["id"],
                "gated_day": gated["day"],
                "patient": p,
                "evidence": {
                    "encounter_ids": [e["id"] for e in encounters],
                    "modeled_policy_id": PATHWAYS[pathway]["policy"],
                    **evidence,
                },
            }
        )

    def visit(self, p, cls, day, provider, first, *, visit, episode_id, exclude=()):
        """A pathway encounter: added on top of the background rates. Its new
        conditions stay active through the pathway (abatement 150-200 days)."""
        start, end = _times(self.rng, day, cls)
        return _new_encounter_with_dx(
            self.b,
            p,
            cls,
            start,
            end,
            provider=provider,
            first=first,
            as_of=self.as_of,
            visit=visit,
            episode_id=episode_id,
            added=True,
            abate=(150, 201),
            exclude=exclude,
        )


def _close_episode(
    ctx: _PathwayContext, eid: str, p: _Patient, kind: str, encs: list[dict]
):
    """The pathway's EpisodeOfCare, from its first to its last encounter."""
    first = min(encs, key=lambda e: e["start"])
    last = max(encs, key=lambda e: e["end"])
    ctx.b.episode(
        eid,
        p,
        kind,
        first["day"],
        last["end"].astimezone(TZ).date(),
        first["org"],
        first["provider"],
        _iso(last["end"]),
    )


def _adults(ctx: _PathwayContext, lo: int = 18, hi: int = 90) -> list[_Patient]:
    return [p for p in ctx.patients if lo <= age_on(p.birth_date, ctx.as_of) <= hi]


def _lumbar_mri(ctx: _PathwayContext) -> None:
    """compliant: NSAID and 4-8 PT visits over 6+ weeks, then the MRI.
    missing_conservative_therapy: no NSAID and no PT anywhere in the 180 days
    before the MRI (a patient without knee osteoarthritis, so no chronic
    naproxen; later pathways skip them). early_imaging: the MRI under 42 days."""
    rng, b = ctx.rng, ctx.b
    labels = ctx.variants(
        "lumbar_mri", round(PATHWAY_INCIDENCE["lumbar_mri"] * len(ctx.patients))
    )
    without = [v for v in labels if v != "missing_conservative_therapy"]
    chosen = ctx.choose("lumbar_mri", _adults(ctx, 25, 80), len(without))
    taken = {p.id for p in chosen}
    no_nsaid = [
        p
        for p in _adults(ctx, 25, 80)
        if p.id not in taken
        and not any(r in NSAID_RXCUIS for c in p.chronic for r in c.meds)
    ]
    untreated = ctx.choose(
        "lumbar_mri", no_nsaid, labels.count("missing_conservative_therapy")
    )
    pairs = list(zip(chosen, without)) + [
        (p, "missing_conservative_therapy") for p in untreated
    ]
    for p, variant in pairs:
        span = {
            "compliant": 110,
            "missing_conservative_therapy": 95,
            "early_imaging": 40,
        }[variant]
        day0 = ctx.start_day(span)
        if day0 is None:
            continue
        if variant == "missing_conservative_therapy":
            busy = ctx.therapy_days(p)
            for _try in range(30):
                lo, hi = day0 - dt.timedelta(days=180), day0 + dt.timedelta(days=span)
                if not any(lo <= d <= hi for d in busy):
                    break
                day0 = ctx.start_day(span)
            else:
                continue
            ctx.reserved.add(p.id)
        ep = b.new_id("ep")
        encs = []
        first = ctx.visit(
            p,
            "ambulatory",
            day0,
            p.pcp,
            [(None, "M54.50")],
            visit=b.visit_code(p, p.pcp, day0),
            episode_id=ep,
        )
        b.vitals(first)
        lbp = first["dx"][0]
        encs.append(first)
        nsaid = variant != "missing_conservative_therapy"
        if nsaid:
            b.medication(first, "197806", "M54.50", days=21, as_of=ctx.as_of)
        pt_visits = []
        if variant == "compliant":
            n_pt = rng.randrange(4, 9)
            therapist = rng.choice(b.staff("Physical Therapy"))
            days = sorted(rng.sample(range(7, 60), n_pt))
            for d in days:
                enc = ctx.visit(
                    p,
                    "outpatient",
                    day0 + dt.timedelta(days=d),
                    therapist,
                    [lbp],
                    visit=None,
                    episode_id=ep,
                )
                b.procedure(enc, "97110", units=rng.randrange(2, 5))
                pt_visits.append(enc)
            mri_day = day0 + dt.timedelta(
                days=max(days[-1] + 7, rng.randrange(60, 101))
            )
        elif variant == "missing_conservative_therapy":
            mri_day = day0 + dt.timedelta(days=rng.randrange(42, 91))
        else:
            for d in sorted(rng.sample(range(5, 20), rng.randrange(0, 3))):
                therapist = rng.choice(b.staff("Physical Therapy"))
                enc = ctx.visit(
                    p,
                    "outpatient",
                    day0 + dt.timedelta(days=d),
                    therapist,
                    [lbp],
                    visit=None,
                    episode_id=ep,
                )
                b.procedure(enc, "97110", units=rng.randrange(2, 5))
                pt_visits.append(enc)
            mri_day = day0 + dt.timedelta(days=rng.randrange(21, 36))
        encs += pt_visits
        radiologist = rng.choice(b.staff("Radiology"))
        mri = ctx.visit(
            p, "outpatient", mri_day, radiologist, [lbp], visit=None, episode_id=ep
        )
        b.procedure(mri, "72148")
        encs.append(mri)
        _close_episode(ctx, ep, p, "lumbar_mri", encs)
        ctx.record(
            "lumbar_mri",
            variant,
            p,
            ep,
            mri,
            encs,
            days_symptom_to_imaging=(mri_day - day0).days,
            pt_visits=len(pt_visits),
            nsaid=nsaid,
        )


def _knee_injection(ctx: _PathwayContext) -> None:
    """compliant: right-knee osteoarthritis, right knee injected.
    laterality_mismatch: right-knee osteoarthritis and right knee pain, LEFT knee
    injected. no_qualifying_dx: a patient without knee osteoarthritis, with left
    knee pain (M25.562, outside POL-KS-INJ-017's codes): the chart holds neither
    qualifying code."""
    rng, b = ctx.rng, ctx.b
    oa_patients = [p for p in ctx.patients if p.has("knee_osteoarthritis")]
    labels = ctx.variants("knee_injection", round(0.7 * len(oa_patients)))
    compliant = ctx.choose("knee_injection", oa_patients, labels.count("compliant"))
    taken = {p.id for p in compliant}
    right = [p for p in oa_patients if p.knee_side == "right" and p.id not in taken]
    mismatch = ctx.choose("knee_injection", right, labels.count("laterality_mismatch"))
    no_oa = [p for p in _adults(ctx, 40) if not p.has("knee_osteoarthritis")]
    no_dx = ctx.choose("knee_injection", no_oa, labels.count("no_qualifying_dx"))
    pairs = (
        [(p, "compliant") for p in compliant]
        + [(p, "laterality_mismatch") for p in mismatch]
        + [(p, "no_qualifying_dx") for p in no_dx]
    )
    ortho = b.staff("Orthopedic Surgery")
    for p, variant in pairs:
        day0 = ctx.start_day(60)
        if day0 is None:
            continue
        exclude: tuple[str, ...] = ()
        if variant == "no_qualifying_dx":
            first = [(None, "M25.562")]
            side = "left"
            exclude = QUALIFYING_DX["knee_injection"]
        else:
            oa = next(c for c in p.chronic if c.module == "knee_osteoarthritis")
            day0 = max(day0, oa.onset)
            if day0 + dt.timedelta(days=60) > ctx.last_day:
                day0 = ctx.last_day - dt.timedelta(days=60)
                if day0 < oa.onset:
                    continue
            first = [(oa.condition_id, "M17.11")]
            side = "right" if variant == "compliant" else "left"
        ep = b.new_id("ep")
        doc = rng.choice(ortho)
        visit1 = ctx.visit(
            p,
            "ambulatory",
            day0,
            doc,
            first,
            visit=b.visit_code(p, doc, day0),
            episode_id=ep,
            exclude=exclude,
        )
        b.vitals(visit1)
        b.medication(visit1, "198014", first[0][1], days=30, as_of=ctx.as_of)
        inj_day = day0 + dt.timedelta(days=rng.randrange(21, 57))
        lead = [visit1["dx"][0]]
        inj = ctx.visit(
            p,
            "ambulatory",
            inj_day,
            doc,
            lead,
            visit=b.visit_code(p, doc, inj_day),
            episode_id=ep,
            exclude=exclude,
        )
        b.procedure(inj, "20610", side=side, reason=lead[0][1])
        encs = [visit1, inj]
        _close_episode(ctx, ep, p, "knee_injection", encs)
        ctx.record(
            "knee_injection",
            variant,
            p,
            ep,
            inj,
            encs,
            injection_side=side,
            dx=lead[0][1],
        )


def _anemia_colonoscopy(ctx: _PathwayContext) -> None:
    rng, b = ctx.rng, ctx.b
    n = round(PATHWAY_INCIDENCE["anemia_colonoscopy"] * len(ctx.patients))
    labels = ctx.variants("anemia_colonoscopy", n)
    anemic = [p for p in _adults(ctx, 45) if p.has("anemia")]
    other = [p for p in _adults(ctx, 45) if not p.has("anemia")]
    picks = ctx.choose("anemia_colonoscopy", anemic, labels.count("compliant"))
    picks_other = ctx.choose("anemia_colonoscopy", other, labels.count("no_anemia_dx"))
    pairs = [(p, "compliant") for p in picks] + [
        (p, "no_anemia_dx") for p in picks_other
    ]
    gi = b.staff("Gastroenterology")
    lab_staff = b.staff("Laboratory Medicine")
    for p, variant in pairs:
        day0 = ctx.start_day(90)
        if day0 is None:
            continue
        if variant == "compliant":
            anemia = next(c for c in p.chronic if c.module == "anemia")
            day0 = max(day0, anemia.onset)
            if day0 + dt.timedelta(days=90) > ctx.last_day:
                continue
            first = [(anemia.condition_id, "D64.9")]
        else:
            first = [(None, rng.choice(("R10.9", "K59.00")))]
        ep = b.new_id("ep")
        lab = ctx.visit(
            p,
            "outpatient",
            day0,
            rng.choice(lab_staff),
            first,
            visit=None,
            episode_id=ep,
        )
        b.labs(lab, ["85025"], anemic=variant == "compliant")
        lead = [lab["dx"][0]]
        doc = rng.choice(gi)
        d1 = day0 + dt.timedelta(days=rng.randrange(7, 31))
        consult = ctx.visit(
            p,
            "ambulatory",
            d1,
            doc,
            lead,
            visit=b.visit_code(p, doc, d1),
            episode_id=ep,
        )
        b.vitals(consult)
        d2 = d1 + dt.timedelta(days=rng.randrange(7, 46))
        scope = ctx.visit(p, "outpatient", d2, doc, lead, visit=None, episode_id=ep)
        b.procedure(scope, "45378")
        encs = [lab, consult, scope]
        _close_episode(ctx, ep, p, "anemia_colonoscopy", encs)
        ctx.record("anemia_colonoscopy", variant, p, ep, scope, encs, dx=lead[0][1])


def _diabetes_labs(ctx: _PathwayContext) -> None:
    rng, b = ctx.rng, ctx.b
    diabetic = [p for p in ctx.patients if p.has("diabetes")]
    lab_staff = b.staff("Laboratory Medicine")
    for p, variant in zip(diabetic, ctx.variants("diabetes_labs", len(diabetic))):
        dm = next(c for c in p.chronic if c.module == "diabetes")
        start = max(ctx.window_start, dm.onset) + dt.timedelta(
            days=rng.randrange(0, 45)
        )
        if start > ctx.last_day:
            continue
        days, short_at = [start], None
        while True:
            gap = rng.randrange(90, 181)
            if variant == "too_frequent" and short_at is None and rng.random() < 0.5:
                gap, short_at = rng.randrange(40, 80), len(days)
            nxt = days[-1] + dt.timedelta(days=gap)
            if nxt > ctx.last_day:
                break
            days.append(nxt)
        if variant == "too_frequent" and (short_at is None or short_at >= len(days)):
            # Force the short interval right after the first test.
            short = days[0] + dt.timedelta(days=rng.randrange(40, 80))
            if short > ctx.last_day:
                continue
            days = [days[0], short] + days[2:]
            short_at = 1
        ep = b.new_id("ep")
        encs = []
        for i, d in enumerate(days):
            enc = ctx.visit(
                p,
                "outpatient",
                d,
                rng.choice(lab_staff),
                [(dm.condition_id, dm.code)],
                visit=None,
                episode_id=ep,
            )
            panels = ["83036"]
            if i == 0 or (d - encs[-1]["day"]).days > 300:
                panels += ["80053", "80061"]
            b.labs(enc, panels)
            encs.append(enc)
        gaps = [(encs[k]["day"] - encs[k - 1]["day"]).days for k in range(1, len(encs))]
        gated = encs[short_at] if short_at is not None else encs[-1]
        _close_episode(ctx, ep, p, "diabetes_labs", encs)
        ctx.record(
            "diabetes_labs",
            variant,
            p,
            ep,
            gated,
            encs,
            min_interval_days=min(gaps) if gaps else None,
        )


def _chest_pain_ecg(ctx: _PathwayContext) -> None:
    """symptomatic: an ED visit for chest pain (R07.9) with an ECG.
    screening_no_symptoms: an office ECG for a patient with no chest pain and no
    rhythm or coronary condition, so no POL-SH-ECG-015 code is in the chart."""
    rng, b = ctx.rng, ctx.b
    n = round(PATHWAY_INCIDENCE["chest_pain_ecg"] * len(ctx.patients))
    labels = ctx.variants("chest_pain_ecg", n)
    symptomatic = ctx.choose(
        "chest_pain_ecg", _adults(ctx, 30), labels.count("symptomatic")
    )
    quiet = [
        p
        for p in _adults(ctx, 30)
        if not (p.has("coronary") or p.has("atrial_fibrillation"))
    ]
    screening = ctx.choose(
        "chest_pain_ecg", quiet, labels.count("screening_no_symptoms")
    )
    pairs = [(p, "symptomatic") for p in symptomatic] + [
        (p, "screening_no_symptoms") for p in screening
    ]
    for p, variant in pairs:
        day = ctx.start_day(0)
        ep = primary_episode_id(p.id)
        if variant == "symptomatic":
            doc = rng.choice(b.staff("Emergency Medicine", "hospital"))
            risk = (
                p.has("coronary")
                or p.has("atrial_fibrillation")
                or p.has("heart_failure")
            )
            start, end = _times(rng, day, "emergency")
            enc = _new_encounter_with_dx(
                b,
                p,
                "emergency",
                start,
                end,
                provider=doc,
                first=[(None, "R07.9")],
                as_of=ctx.as_of,
                visit="99285" if risk else "99283",
                episode_id=ep,
                added=True,
            )
            b.vitals(enc)
            b.procedure(enc, "93000", reason="R07.9")
        else:
            enc = ctx.visit(
                p,
                "ambulatory",
                day,
                p.pcp,
                [(None, "Z00.00")],
                visit=b.visit_code(p, p.pcp, day),
                episode_id=ep,
                exclude=QUALIFYING_DX["chest_pain_ecg"],
            )
            b.vitals(enc)
            b.procedure(enc, "93000", reason="Z00.00")
        ctx.record(
            "chest_pain_ecg", variant, p, ep, enc, [enc], ecg_reason=enc["dx"][0][1]
        )


def _respiratory_imaging(ctx: _PathwayContext) -> None:
    """compliant: an urgent-care respiratory visit, then a chest X-ray for it.
    no_respiratory_dx: a headache visit and a chest X-ray for a patient with no
    respiratory condition, so no POL-KS-RESP-019 code is in the chart."""
    rng, b = ctx.rng, ctx.b
    n = round(PATHWAY_INCIDENCE["respiratory_imaging"] * len(ctx.patients))
    labels = ctx.variants("respiratory_imaging", n)
    compliant = ctx.choose(
        "respiratory_imaging", _adults(ctx), labels.count("compliant")
    )
    clear = [p for p in _adults(ctx) if not (p.has("copd") or p.has("asthma"))]
    no_resp = ctx.choose(
        "respiratory_imaging", clear, labels.count("no_respiratory_dx")
    )
    pairs = [(p, "compliant") for p in compliant] + [
        (p, "no_respiratory_dx") for p in no_resp
    ]
    for p, variant in pairs:
        exclude = (
            QUALIFYING_DX["respiratory_imaging"]
            if variant == "no_respiratory_dx"
            else ()
        )
        day = ctx.start_day(3)
        org = b.providers[p.pcp]["organization_id"]
        doc = rng.choice(
            [x for x, i in b.providers.items() if i["organization_id"] == org]
        )
        ep = b.new_id("ep")
        if variant == "compliant":
            chronic = [c for c in p.chronic_on(day) if c.code in ("J44.9", "J45.909")]
            first = (
                [(chronic[0].condition_id, chronic[0].code)]
                if chronic
                else [(None, rng.choice(("J20.9", "J02.9")))]
            )
        else:
            first = [(None, "R51.9")]
        visit = ctx.visit(
            p,
            "urgentcare",
            day,
            doc,
            first,
            visit=b.visit_code(p, doc, day),
            episode_id=ep,
            exclude=exclude,
        )
        b.vitals(visit)
        lead = [visit["dx"][0]]
        xray_day = day + dt.timedelta(days=rng.randrange(0, 4))
        xray = ctx.visit(
            p,
            "outpatient",
            xray_day,
            rng.choice(b.staff("Radiology")),
            lead,
            visit=None,
            episode_id=ep,
            exclude=exclude,
        )
        b.procedure(xray, "71046", reason=lead[0][1])
        encs = [visit, xray]
        _close_episode(ctx, ep, p, "respiratory_imaging", encs)
        ctx.record("respiratory_imaging", variant, p, ep, xray, encs, dx=lead[0][1])


def _pt_over_12(ctx: _PathwayContext) -> None:
    rng, b = ctx.rng, ctx.b
    n = round(PATHWAY_INCIDENCE["pt_over_12"] * len(ctx.patients))
    chosen = ctx.choose("pt_over_12", _adults(ctx, 25, 85), n)
    for p, variant in zip(chosen, ctx.variants("pt_over_12", len(chosen))):
        n_visits = rng.randrange(13, 17)
        day0 = ctx.start_day(7 * n_visits + 14)
        if day0 is None:
            continue
        ep = b.new_id("ep")
        therapist = rng.choice(b.staff("Physical Therapy"))
        code = "M54.50" if rng.random() < 0.6 else "M25.561"
        encs, lead = [], [(None, code)]
        for i in range(n_visits):
            d = day0 + dt.timedelta(days=7 * i + rng.randrange(0, 3))
            enc = ctx.visit(
                p, "outpatient", d, therapist, lead, visit=None, episode_id=ep
            )
            b.procedure(enc, "97110", units=rng.randrange(2, 5))
            lead = [enc["dx"][0]]
            encs.append(enc)
        _close_episode(ctx, ep, p, "pt_over_12", encs)
        ctx.record(
            "pt_over_12",
            variant,
            p,
            ep,
            encs[12],
            encs,
            visits=n_visits,
            auth_on_file=variant == "authorized",
        )


def _office_injectable(ctx: _PathwayContext) -> None:
    b = ctx.b
    n = round(PATHWAY_INCIDENCE["office_injectable"] * len(ctx.patients))
    labels = ctx.variants("office_injectable", n)
    anemic = ctx.choose(
        "office_injectable",
        [p for p in ctx.patients if p.has("anemia")],
        labels.count("compliant"),
    )
    others = ctx.choose(
        "office_injectable",
        [p for p in ctx.patients if not p.has("anemia")],
        labels.count("no_qualifying_dx"),
    )
    for p, variant in [(p, "compliant") for p in anemic] + [
        (p, "no_qualifying_dx") for p in others
    ]:
        day = ctx.start_day(0)
        ep = primary_episode_id(p.id)
        if variant == "compliant":
            anemia = next(c for c in p.chronic if c.module == "anemia")
            if anemia.onset > day:
                day = max(anemia.onset, day)
                if day > ctx.last_day:
                    continue
            first = [(anemia.condition_id, "D64.9")]
        else:
            first = [(None, "R51.9")]
        enc = ctx.visit(
            p,
            "ambulatory",
            day,
            p.pcp,
            first,
            visit=b.visit_code(p, p.pcp, day),
            episode_id=ep,
        )
        b.vitals(enc)
        b.procedure(enc, "J3420", units=1, reason=first[0][1])
        ctx.record(
            "office_injectable",
            variant,
            p,
            ep,
            enc,
            [enc],
            drug="J3420",
            dx=first[0][1],
        )


def _annual_wellness(ctx: _PathwayContext) -> None:
    rng, b = ctx.rng, ctx.b
    have = []
    for p in ctx.patients:
        wellness = sorted(
            (e for e in p.encounters if e["visit_code"] == "G0439"),
            key=lambda e: e["start"],
        )
        if wellness:
            have.append((p, wellness))
    labels = ctx.variants("annual_wellness", len(have))
    repeat_slots = labels.count("repeat_within_12_months")
    can_repeat = [
        i for i, (_p, w) in enumerate(have) if (ctx.last_day - w[0]["day"]).days >= 331
    ]
    repeat = set(rng.sample(can_repeat, min(repeat_slots, len(can_repeat))))
    for i, (p, wellness) in enumerate(have):
        if i in repeat:
            day = wellness[0]["day"] + dt.timedelta(days=rng.randrange(150, 331))
            start, end = _times(rng, day, "wellness")
            enc = _new_encounter_with_dx(
                b,
                p,
                "wellness",
                start,
                end,
                provider=p.pcp,
                first=[(None, "Z00.00")],
                as_of=ctx.as_of,
                visit="G0439",
                episode_id=primary_episode_id(p.id),
                added=True,
            )
            b.vitals(enc)
            ctx.record(
                "annual_wellness",
                "repeat_within_12_months",
                p,
                enc["episode"],
                enc,
                [wellness[0], enc],
                days_since_previous=(day - wellness[0]["day"]).days,
            )
        else:
            gaps = [
                (wellness[j]["day"] - wellness[j - 1]["day"]).days
                for j in range(1, len(wellness))
            ]
            ctx.record(
                "annual_wellness",
                "yearly",
                p,
                wellness[-1]["episode"],
                wellness[-1],
                wellness,
                days_since_previous=min(gaps) if gaps else None,
            )


def _coverage_gaps(ctx: _PathwayContext) -> None:
    """About 1% of billable encounters fall between two coverages (A.5)."""
    rng, b = ctx.rng, ctx.b
    total = sum(len(p.encounters) for p in ctx.patients)
    target = round(total * COVERAGE_GAP_SHARE / (1 - COVERAGE_GAP_SHARE))
    # Not a reserved patient: the planted visit may order an NSAID.
    switchers = [
        p for p in ctx.patients if len(p.coverages) == 2 and p.id not in ctx.reserved
    ]
    rng.shuffle(switchers)
    planted = 0
    for p in switchers:
        if planted >= target:
            break
        busy = {e["day"] for e in p.encounters} | {
            e["day"] + dt.timedelta(days=k)
            for e in p.encounters
            for k in range((e["end"].astimezone(TZ).date() - e["day"]).days + 1)
        }
        for _try in range(20):
            length = rng.randrange(21, 46)
            g0 = ctx.window_start + dt.timedelta(
                days=rng.randrange(
                    30, max(31, (ctx.last_day - ctx.window_start).days - length - 2)
                )
            )
            g1 = g0 + dt.timedelta(days=length)
            if g1 >= ctx.last_day or any(g0 <= d <= g1 for d in busy):
                continue
            old, new = p.coverages
            old["end"] = g0 - dt.timedelta(days=1)
            new["start"] = g1 + dt.timedelta(days=1)
            day = g0 + dt.timedelta(days=rng.randrange(1, length))
            code, rx = _pick_acute(rng, exclude=("U09.9",))
            enc = ctx.visit(
                p,
                "ambulatory",
                day,
                p.pcp,
                [(None, code)],
                visit=b.visit_code(p, p.pcp, day),
                episode_id=primary_episode_id(p.id),
            )
            b.vitals(enc)
            if rx:
                b.medication(enc, rx, code, days=10, as_of=ctx.as_of)
            ctx.record(
                "coverage_gap",
                "coverage_gap",
                p,
                enc["episode"],
                enc,
                [enc],
                gap_start=g0.isoformat(),
                gap_end=g1.isoformat(),
                previous_payer_id=old["payer_id"],
                next_payer_id=new["payer_id"],
            )
            planted += 1
            break


def _set_visit_code(b: _Builder, enc: dict, code: str) -> None:
    enc["visit_code"] = code
    enc["resource"]["type"][1] = _proc_code(code)
    enc["visit_proc"]["code"] = _proc_code(code)


def _em_level(ctx: _PathwayContext) -> None:
    """Every 99214/99204 visit is an instance; 20% are planted unsupported (A.5)."""
    rng, b = ctx.rng, ctx.b
    encs = [
        e for p in ctx.patients for e in sorted(p.encounters, key=lambda e: e["start"])
    ]
    supported = [e for e in encs if e["visit_code"] in ("99214", "99204")]
    candidates = [
        e for e in encs if e["visit_code"] in ("99213", "99203") and not e["added"]
    ]
    shares = dict(PATHWAYS["em_level"]["variants"])
    want = round(len(supported) * shares["level_not_supported"] / shares["supported"])
    upgraded = rng.sample(candidates, min(want, len(candidates)))
    for e in upgraded:
        _set_visit_code(b, e, "99214" if e["visit_code"] == "99213" else "99204")
    upgraded_ids = {e["id"] for e in upgraded}
    for e in encs:
        if e["visit_code"] not in ("99214", "99204"):
            continue
        p = e["patient"]
        n = len(p.chronic_on(e["day"]))
        variant = "level_not_supported" if e["id"] in upgraded_ids else "supported"
        ctx.record(
            "em_level",
            variant,
            p,
            e["episode"],
            e,
            [e],
            visit_code=e["visit_code"],
            chronic_conditions=n,
        )


def _finish_pathways(b: _Builder) -> None:
    """policy_id: the pathway's policy when the payer covering the gated encounter
    owns it, else NULL (the modeled policy stays in evidence)."""
    for row in b.pathways:
        p, day = row.pop("patient"), row.pop("gated_day")
        policy = PATHWAYS[row["pathway"]]["policy"]
        owner = PAYER_IDS[_POLICY_PAYER[policy]]
        cov = p.coverage_on(day)
        if row["pathway"] == "coverage_gap":
            payer = row["evidence"]["next_payer_id"]
        else:
            payer = cov["payer_id"] if cov else None
        row["policy_id"] = policy if payer == owner else None
    b.pathways.sort(key=lambda r: (r["pathway"], r["gated_encounter_id"]))


# =============================================================================
# Increment
# =============================================================================
def build_increment(
    state: State,
    *,
    seed: int,
    run_date: dt.date,
    encounters: int = 15,
    new_patients: int = 3,
    population_seed: int,
) -> Batch:
    """One day of activity on *state*: *encounters* visits by utilization
    weight, *new_patients* new patients with a new-patient visit, and about
    DAILY_COVERAGE_CHANGE of patients changing coverage. Dated run_date - 1,
    clinic hours, stored UTC. Deterministic for the same state and inputs.
    """
    from faker import Faker

    rng = random.Random(seed)
    fake = Faker("en_US")
    fake.seed_instance(seed)
    stamp = _iso(dt.datetime.combine(run_date, dt.time(), dt.timezone.utc))
    b = _Builder(rng, fake, stamp, state.used_ids)
    day = run_date - dt.timedelta(days=1)
    b.providers = {k: dict(v) for k, v in state.providers.items()}
    b.orgs = {k: dict(v) for k, v in state.organizations.items()}
    pcps = b.pcps()
    reemitted: set[str] = set()

    # Existing patients, rebuilt as builder patients (no resource re-emitted).
    module_of = {m.code: m for m in CHRONIC_MODULES}
    module_of["E11.65"] = module_of["E11.9"]
    known: list[_Patient] = []
    for ps in state.patients.values():
        p = _Patient(ps.patient_id, ps.birth_date, ps.sex, ps.pcp_provider_id, ps.state)
        p.seen.add(ps.pcp_provider_id)
        for cid, code in ps.chronic:
            m = module_of.get(code)
            p.chronic.append(
                _Chronic(cid, code, m.name if m else "other", ps.birth_date, False, ())
            )
        if ps.coverage:
            c = ps.coverage
            p.coverages.append(
                {
                    "id": c["coverage_id"],
                    "payer_id": c["payer_id"],
                    "plan_id": c["plan_id"],
                    "plan_name": next(r[4] for r in PLAN_ROWS if r[0] == c["plan_id"]),
                    "member_id": c["member_id"],
                    "start": c["start_date"],
                    "end": c["end_date"],
                }
            )
        p.height_cm = round(
            rng.uniform(152, 175) if p.sex == "female" else rng.uniform(163, 192), 1
        )
        p.bmi_base = (
            rng.uniform(30.5, 40) if p.has("obesity") else rng.uniform(19.5, 29.5)
        )
        known.append(p)
        b.patients[p.id] = p

    # Coverage changes: end the current one yesterday-but-one, start another.
    for p in known:
        if p.coverages and rng.random() < DAILY_COVERAGE_CHANGE:
            old = p.coverages[-1]
            old["end"] = day - dt.timedelta(days=1)
            reemitted.add(old["id"])
            b.emit("Coverage", b.coverage_resource(p, old, stamp))
            new = b.coverage(p, b.draw_payer(exclude=old["payer_id"]), day, None)
            b.emit("Coverage", b.coverage_resource(p, new, stamp))

    # Visits by utilization weight (no inpatient: a stay can't end the same day).
    classes = [c for c in ENCOUNTER_RATES if c != "inpatient"]
    weights = [ENCOUNTER_RATES[c] for c in classes]
    covered = [p for p in known if p.coverage_on(day)]
    pool = covered or known
    util = [1 + state.patients[p.id].utilization for p in pool]
    for _ in range(encounters if pool else 0):
        p = rng.choices(pool, weights=util)[0]
        cls = rng.choices(classes, weights=weights)[0]
        _increment_visit(b, p, cls, day, run_date)

    # New patients, each with a new-patient visit.
    for _ in range(new_patients):
        sex = "female" if rng.random() < FEMALE_SHARE else "male"
        lo, hi, _w = rng.choices(AGE_BANDS, weights=[w for _l, _h, w in AGE_BANDS])[0]
        age = rng.randint(lo, hi)
        latest = _add_years(run_date, -age)
        earliest = _add_years(run_date, -age - 1) + dt.timedelta(days=1)
        birth = earliest + dt.timedelta(
            days=rng.randrange((latest - earliest).days + 1)
        )
        p = b.patient(sex, birth, rng.choice(pcps), state.home_state)
        p.seen.discard(p.pcp)
        for module in CHRONIC_MODULES:
            if age >= module.min_age and rng.random() < module.prevalence:
                onset = day - dt.timedelta(days=rng.randrange(30, 3650))
                onset = max(onset, _add_years(birth, 18))
                p.chronic.append(
                    _Chronic(
                        b.new_id("cond"),
                        module.code,
                        module.name,
                        onset,
                        False,
                        module.meds,
                    )
                )
        p.bmi_base = (
            rng.uniform(30.5, 40) if p.has("obesity") else rng.uniform(19.5, 29.5)
        )
        cov = b.coverage(
            p, b.draw_payer(), day - dt.timedelta(days=rng.randrange(0, 90)), None
        )
        b.emit("Coverage", b.coverage_resource(p, cov, stamp))
        ep = primary_episode_id(p.id)
        b.used.add(ep)
        b.episode(
            ep,
            p,
            "primary-care",
            day,
            None,
            b.providers[p.pcp]["organization_id"],
            p.pcp,
            stamp,
        )
        start, end = _times(rng, day, "ambulatory")
        first = [(c.condition_id, c.code) for c in p.chronic[:1]] or [(None, "Z00.00")]
        enc = _new_encounter_with_dx(
            b,
            p,
            "ambulatory",
            start,
            end,
            provider=p.pcp,
            first=first,
            as_of=run_date,
            visit=b.visit_code(p, p.pcp, day),
            episode_id=ep,
        )
        b.vitals(enc)
        for c in p.chronic:
            b.condition(
                p,
                c.code,
                chronic=True,
                onset=c.onset,
                encounter_id=None,
                last_updated=stamp,
                cid=c.condition_id,
            )
        b.renew(enc, run_date)

    params = {
        "seed": seed,
        "run_date": run_date.isoformat(),
        "encounters": encounters,
        "new_patients": new_patients,
    }
    return Batch(
        kind="increment",
        seed=seed,
        population_seed=population_seed,
        as_of=run_date,
        params=params,
        resources=_sorted_resources(b),
        reemitted=reemitted,
    )


def _increment_visit(
    b: _Builder, p: _Patient, cls: str, day: dt.date, run_date: dt.date
):
    rng = b.rng
    ep = primary_episode_id(p.id)
    org = b.providers[p.pcp]["organization_id"]
    start, end = _times(rng, day, "ambulatory" if cls == "emergency" else cls)
    if cls == "emergency":
        provider = rng.choice(b.staff("Emergency Medicine", "hospital"))
        code, _rx = _pick_acute(rng, exclude=("U09.9", "M54.50"))
        enc = _new_encounter_with_dx(
            b,
            p,
            cls,
            start,
            end,
            provider=provider,
            first=[(None, code)],
            as_of=run_date,
            visit="99283",
            episode_id=ep,
        )
        b.vitals(enc)
        return
    if cls == "outpatient":
        provider = rng.choice(b.staff("Laboratory Medicine"))
        first = (
            [(p.chronic[0].condition_id, p.chronic[0].code)]
            if p.chronic
            else [(None, "Z00.00")]
        )
        enc = _new_encounter_with_dx(
            b,
            p,
            cls,
            start,
            end,
            provider=provider,
            first=first,
            as_of=run_date,
            visit=None,
            episode_id=ep,
        )
        b.labs(enc, ["85025", "80053"])
        return
    if cls == "wellness":
        enc = _new_encounter_with_dx(
            b,
            p,
            cls,
            start,
            end,
            provider=p.pcp,
            first=[(None, "Z00.00")],
            as_of=run_date,
            visit="G0439",
            episode_id=ep,
        )
        b.vitals(enc)
        return
    provider = (
        p.pcp
        if cls == "ambulatory"
        else rng.choice(
            [x for x, i in b.providers.items() if i["organization_id"] == org]
        )
    )
    if p.chronic and rng.random() < 0.6:
        c = rng.choice(p.chronic)
        first, rx = [(c.condition_id, c.code)], None
    else:
        code, rx = _pick_acute(rng)
        first = [(None, code)]
    enc = _new_encounter_with_dx(
        b,
        p,
        cls,
        start,
        end,
        provider=provider,
        first=first,
        as_of=run_date,
        visit=b.visit_code(p, provider, day),
        episode_id=ep,
    )
    b.vitals(enc)
    if rx:
        b.medication(enc, rx, first[0][1], days=10, as_of=run_date)


__all__ = [
    "Batch",
    "GENERATOR_VERSION",
    "LedgerError",
    "NotIngested",
    "RESOURCE_TYPES",
    "State",
    "batch_id_for",
    "build_increment",
    "build_population",
    "claim_id_for",
    "encounters_written",
    "gold_present",
    "manifest_rows",
    "member_key",
    "next_action",
    "parse_cap",
    "pathway_rows",
    "plan",
    "primary_episode_id",
    "rows_from_batches",
    "state_from_batches",
    "state_from_rows",
    "to_ndjson",
    "unrecorded_batch_folders",
]
