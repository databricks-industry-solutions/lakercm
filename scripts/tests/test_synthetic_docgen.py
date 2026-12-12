"""Unit tests for the synthetic document generator (synthetic_data/docgen.py).

Run from the repo root:
    python3 -m unittest scripts.tests.test_synthetic_docgen
"""

from __future__ import annotations

import datetime as dt
import importlib.util
import json
import sys
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "scripts"))
sys.path.insert(0, str(REPO_ROOT / "synthetic_data"))
sys.path.insert(0, str(Path(__file__).resolve().parent))  # test_denial_coding

import docgen  # noqa: E402
from payer_policy_content import FICTIONAL_PAYERS, POLICIES  # noqa: E402
from seed_reference_data import CPT_HCPCS_ROWS, ICD10_ROWS  # noqa: E402
from test_denial_coding import code_denial  # noqa: E402

_HAVE_FAKER = importlib.util.find_spec("faker") is not None
_HAVE_REPORTLAB = importlib.util.find_spec("reportlab") is not None
_TODAY = dt.date(2026, 9, 1)


def _scenarios(count=60, seed=7, **kw):
    return docgen.build_scenarios(count, seed=seed, today=_TODAY, **kw)


class TestFictionalIdentifiers(unittest.TestCase):
    def test_npis_never_pass_the_check_digit(self):
        import random

        rng = random.Random(1)
        for _ in range(500):
            npi = docgen.fictional_npi(rng)
            self.assertEqual(len(npi), 10)
            self.assertFalse(docgen.is_valid_npi(npi), npi)

    def test_the_check_digit_is_the_real_one(self):
        # CMS's published example NPI.
        self.assertTrue(docgen.is_valid_npi("1234567893"))

    def test_the_identifiers_are_the_shared_modules(self):
        # The helpers moved to identifiers.py, shared with ehrgen.py; docgen
        # keeps its old names.
        import identifiers

        self.assertIs(docgen.fictional_npi, identifiers.fictional_npi)
        self.assertIs(docgen.is_valid_npi, identifiers.is_valid_npi)
        self.assertIs(docgen._member_id, identifiers.member_id)
        self.assertIs(docgen._npi_check_digit, identifiers.npi_check_digit)

    def test_every_denial_reason_maps_back_to_its_carc_code(self):
        rules = docgen._denial_rules()
        self.assertGreaterEqual(len(rules), 5)
        for code, reason in rules:
            self.assertEqual(code_denial(reason)[0], code, reason)
            self.assertEqual(code_denial(f"CARC {code}: {reason}")[0], code, reason)


@unittest.skipUnless(_HAVE_FAKER, "faker not installed")
class TestLegacyOutputIsByteIdentical(unittest.TestCase):
    """The golden: docgen's legacy output for fixed seeds, frozen.

    The identifier helpers live in identifiers.py, and an EHR mode is added
    alongside; neither may move a byte of the legacy output.
    Each digest covers every Scenario field, the file name and the manifest row
    of each document, so an extra or reordered RNG draw anywhere shows up here.
    Regenerate only for a change that means to alter the legacy corpus.

    Two clocks feed these bytes. docgen's `today` is passed in (TODAY), but
    Faker's date_of_birth() reads datetime.now() (faker/providers/date_time), so
    every patient's date of birth, and with it every digest, moves at each
    midnight. The digests were taken on FAKER_DAY, so the test pins Faker's clock
    to that day. Unpinned, the golden passed on 2026-12-11 only.
    """

    TODAY = dt.date(2026, 9, 1)
    FAKER_DAY = dt.date(2026, 12, 11)
    GOLDEN = {
        (
            7,
            60,
            0.3,
        ): "119b7865c8f3d51d0ab4db2e84d2277d0db778b9dc367ce75c68c5e37b077366",
        (
            42,
            150,
            0.5,
        ): "41b8c2d49b2e9ca06ee205c712f70d8be34958d516b4c5c4455368e42ad2cc70",
        (20261210, 200, 0.3): (
            "b64b7722375f9c262224cfa3996f5a3c5a857fdfcef3d6db778423dce59e2819"
        ),
    }

    @staticmethod
    def _faker_clock(day: dt.date):
        """Pin the wall clock Faker's date_of_birth() reads to noon on `day`."""
        from unittest import mock

        import faker.providers.date_time as faker_date_time

        real = faker_date_time.datetime

        class _Pinned(real):
            @classmethod
            def now(cls, tz=None):
                return real(day.year, day.month, day.day, 12, tzinfo=tz)

        return mock.patch.object(faker_date_time, "datetime", _Pinned)

    def test_the_pin_reaches_date_of_birth(self):
        # Far from any real date: if Faker stops reading the patched name, the
        # birth date lands near today and this fails, instead of the golden
        # failing one midnight later.
        from faker import Faker

        day = dt.date(2000, 6, 15)
        with self._faker_clock(day):
            dob = Faker("en_US").date_of_birth(minimum_age=0, maximum_age=0)
        self.assertGreater(dob, dt.date(1999, 6, 15))
        self.assertLessEqual(dob, day)

    def test_the_digests_are_unchanged(self):
        import dataclasses
        import hashlib

        for (seed, count, share), want in self.GOLDEN.items():
            with (
                self.subTest(seed=seed, count=count),
                self._faker_clock(self.FAKER_DAY),
            ):
                scenarios = docgen.build_scenarios(
                    count, seed=seed, review_share=share, today=self.TODAY
                )
                payload = [
                    {
                        "scenario": dataclasses.asdict(s),
                        "file_name": docgen.file_name(s),
                        "manifest_row": docgen.manifest_row(
                            s,
                            f"/Volumes/c/s/documents_input/{docgen.file_name(s)}",
                            "m",
                        ),
                    }
                    for s in scenarios
                ]
                text = json.dumps(payload, sort_keys=True, separators=(",", ":"))
                self.assertEqual(hashlib.sha256(text.encode()).hexdigest(), want)


@unittest.skipUnless(_HAVE_FAKER, "faker not installed")
class TestScenarios(unittest.TestCase):
    def test_same_seed_same_facts(self):
        self.assertEqual(_scenarios(), _scenarios())
        self.assertNotEqual(_scenarios(seed=8), _scenarios())

    def test_payers_are_fictional_and_policies_belong_to_them(self):
        policies = {p["policy_id"]: p for p in POLICIES}
        for s in _scenarios():
            self.assertIn(s.payer, FICTIONAL_PAYERS)
            if s.policy_id:
                self.assertEqual(policies[s.policy_id]["payer"], s.payer)
                self.assertEqual(
                    s.policy_citation, policies[s.policy_id]["citation_label"]
                )
            if s.doc_type in ("prior_authorization", "denial"):
                self.assertIsNotNone(s.policy_id, s.doc_id)

    def test_clean_documents_use_only_reference_codes(self):
        icd = {c for c, *_ in ICD10_ROWS}
        billable = {c for c, _d, _cat, b in ICD10_ROWS if b}
        cpt = {c for c, *_ in CPT_HCPCS_ROWS}
        clean = [s for s in _scenarios() if s.difficulty == "clean"]
        self.assertTrue(clean)
        for s in clean:
            self.assertTrue({c for c, _ in s.diagnosis_codes} <= billable, s.doc_id)
            self.assertTrue({c for c, _ in s.procedure_codes} <= cpt, s.doc_id)
            self.assertTrue({c for c, _ in s.diagnosis_codes} <= icd)
            self.assertIsNotNone(s.member_id)

    def test_review_documents_carry_their_quirk(self):
        non_billable = {c for c, _d, _cat, b in ICD10_ROWS if not b}
        malformed = {c for c, _ in docgen.MALFORMED_CODES}
        review = [s for s in _scenarios(count=120) if s.difficulty == "review"]
        self.assertTrue(review)
        seen = set()
        for s in review:
            (quirk,) = s.quirks
            seen.add(quirk)
            codes = {c for c, _ in s.diagnosis_codes + s.procedure_codes}
            if quirk == "non_billable_code":
                self.assertTrue(codes & non_billable, s.doc_id)
            else:
                self.assertTrue(codes & malformed, s.doc_id)
            # Every quirk is now a CODE defect, so a review document carries a
            # member id exactly like a clean one.
            self.assertIsNotNone(s.member_id, s.doc_id)
        self.assertEqual(seen, set(docgen.QUIRKS))

    def test_procedure_codes_fit_the_document_type(self):
        category = {c: cat for c, _d, _t, cat in CPT_HCPCS_ROWS}
        for s in _scenarios(count=120, review_share=0):
            wanted = docgen._PROCEDURE_CATEGORIES.get(s.doc_type)
            if wanted and not s.policy_id:
                for code, _ in s.procedure_codes:
                    self.assertIn(category[code], wanted, (s.doc_id, code))
            self.assertTrue(s.payer_address and s.facility_address)
            self.assertNotIn("APO", s.facility_address)

    def test_the_provider_fits_the_service_it_bills(self):
        # The first batch billed an emergency visit from a physical-therapy
        # clinic. A document's practice now follows its first procedure code.
        expected = {
            "99283": {"Emergency Physicians"},
            "99285": {"Emergency Physicians"},
            "97110": {"Physical Therapy"},
            "72148": {"Imaging Center"},
            "80053": {"Diagnostic Laboratory"},
            "45378": {"Gastroenterology Associates"},
            "99213": {"Family Medicine", "Internal Medicine"},
        }
        seen = set()
        for s in _scenarios(count=400):
            code = s.procedure_codes[0][0]
            practice = s.facility_name.split(" ", 1)[1]
            if code in expected:
                seen.add(code)
                self.assertIn(practice, expected[code], (s.doc_id, code))
            if practice in ("Physical Therapy", "Emergency Physicians"):
                self.assertIn(practice, expected[code], (s.doc_id, code))
        self.assertGreaterEqual(len(seen), 5, seen)

    def test_a_non_billable_parent_code_only_lands_where_it_fits(self):
        # The first batches put M54.5 (low back pain) on any service, including a
        # colonoscopy prior authorization. The parent code now replaces its own
        # child, or lands on a document whose policy or service is about that
        # condition; anywhere else the document carries a different problem.
        colonoscopy = next(p for p in POLICIES if p["policy_id"] == "POL-KS-COL-008")
        lumbar_mri = next(p for p in POLICIES if p["policy_id"] == "POL-VD-MRI-001")
        cases = {
            # (diagnoses, procedures, policy) -> the index M54.5 may replace
            "its own child is there": (
                [("M54.50", "Low back pain, unspecified"), ("I10", "Hypertension")],
                [("99213", "Office visit")],
                None,
                0,
            ),
            "the policy names the parent": (
                [("D64.9", "Anemia")],
                [("72148", "MRI lumbar spine")],
                lumbar_mri,
                0,
            ),
            "the service is about that region": (
                [("M25.561", "Pain in right knee")],
                [("97110", "Therapeutic exercise")],
                None,
                0,
            ),
            "a colonoscopy has nothing to do with it": (
                [("D64.9", "Anemia")],
                [("45378", "Colonoscopy")],
                colonoscopy,
                None,
            ),
            "nor does a lipid panel": (
                [("E78.5", "Hyperlipidemia")],
                [("80061", "Lipid panel")],
                None,
                None,
            ),
        }
        for name, (dx, px, policy, want) in cases.items():
            with self.subTest(case=name):
                self.assertEqual(
                    docgen._non_billable_target("M54.5", dx, px, policy), want
                )

    def test_a_planted_parent_code_never_contradicts_its_policy(self):
        # The case that started this: a colonoscopy prior authorization whose
        # diagnosis was overwritten with low back pain.
        policies = {p["policy_id"]: p for p in POLICIES}
        parents = {c for c, _d, _cat, billable in ICD10_ROWS if not billable}
        checked = 0
        for seed in (7, 11, 42, 120, 20268701):
            for s in _scenarios(count=120, seed=seed, review_share=1.0):
                if "non_billable_code" not in s.quirks or not s.policy_id:
                    continue
                checked += 1
                parent = next(c for c, _ in s.diagnosis_codes if c in parents)
                related = {
                    c.strip()
                    for c in policies[s.policy_id]["related_codes"].split(",")
                    if c.strip()
                }
                fits = (
                    parent in related
                    or any(c != parent and c.startswith(parent) for c in related)
                    or any(
                        code in docgen._REGION_PROCEDURES.get(parent, ())
                        for code, _d in s.procedure_codes
                    )
                )
                self.assertTrue(
                    fits,
                    f"{s.doc_id}: {parent} planted on {s.policy_id} "
                    f"({[c for c, _ in s.procedure_codes]})",
                )
        self.assertGreater(checked, 0, "no policy document carried the quirk")

    def test_a_non_billable_parent_actually_reaches_the_corpus(self):
        """The quirk has to appear often enough to show up in a demo batch.

        It is drawn as one of three, but it is the only one the generator can
        refuse: a parent code is planted only where it is clinically plausible
        (the test above), and a document whose content cannot carry one gets a
        different problem instead. Two separate bugs made that refusal the norm
        rather than the exception, and both were invisible because review_share
        stayed honest - the documents still needed review, just never for THIS
        reason, so the demo silently lost the parent-code-vs-billable-child case:

          * the quirk was drawn AFTER the policy and codes were fixed, so it
            could not steer the document toward one that fits;
          * one parent was drawn up front and the attempt abandoned when it did
            not fit, so widening the terminology from one parent to three made
            the quirk three times RARER instead of commoner.

        Measured at 12.9-21.7% across these seeds; the floor is set well under
        that to leave the generator room, and well over the ~1-7% the broken
        versions produced.
        """
        for seed in (7, 11, 42, 120, 20268701):
            docs = _scenarios(count=240, seed=seed, review_share=1.0)
            planted = sum(1 for s in docs if "non_billable_code" in s.quirks)
            with self.subTest(seed=seed):
                self.assertGreaterEqual(
                    planted / len(docs),
                    0.10,
                    f"only {planted}/{len(docs)} documents carry a non-billable "
                    "parent; the quirk is being refused, not planted",
                )

    def test_an_unplantable_non_billable_code_becomes_another_problem(self):
        # Swapping the quirk rather than dropping it keeps review_share honest.
        for seed in (7, 11, 42):
            docs = _scenarios(count=120, seed=seed, review_share=1.0)
            with self.subTest(seed=seed):
                self.assertTrue(
                    all(s.quirks for s in docs), "a document lost its quirk"
                )
                self.assertTrue(all(s.difficulty == "review" for s in docs))

    def test_addresses_are_in_a_state_with_a_zip_from_that_state(self):
        # The first batch had a Marshall Islands ('MH') address, and ZIP codes
        # that belonged to other states.
        from faker.providers.address.en_US import Provider

        for s in _scenarios(count=160):
            for address in (s.facility_address, s.payer_address):
                state, zipcode = address.rsplit(", ", 1)[1].split(" ")
                self.assertIn(state, Provider.states_abbr, address)
                low, high = Provider.states_postcode[state]
                self.assertTrue(low <= int(zipcode) <= high, address)

    def test_descriptions_never_give_the_planted_problem_away(self):
        # M54.5's reference description is 'Low back pain (parent code, not
        # billable)'; printed on the page, it announced the problem.
        docs = _scenarios(count=200)
        for s in docs:
            for code, description in s.diagnosis_codes + s.procedure_codes:
                self.assertNotRegex(
                    description.lower(), r"billable|parent code", (s.doc_id, code)
                )
        planted = [s for s in docs if "non_billable_code" in s.quirks]
        self.assertTrue(planted)
        # Whichever parent was planted, its reference note must be stripped on
        # the page. Asserted against the reference row rather than a hardcoded
        # M54.5: the terminology carries several non-billable parents now, so the
        # first planted document is not always the low-back-pain one.
        reference = {c: d for c, d, _cat, billable in ICD10_ROWS if not billable}
        for scenario in planted:
            printed = dict(scenario.diagnosis_codes)
            parents = [c for c in printed if c in reference]
            self.assertTrue(parents, scenario.doc_id)
            for code in parents:
                self.assertEqual(
                    printed[code], docgen._plain(reference[code]), scenario.doc_id
                )

    def test_review_share_zero_means_all_clean(self):
        self.assertTrue(
            all(s.difficulty == "clean" for s in _scenarios(review_share=0))
        )

    def test_denials_carry_a_mappable_reason_that_fits_their_policy(self):
        from denial_code_content import CARC_RULES

        category = {code: cat for code, _d, cat, _p, _pr in CARC_RULES}
        policy_type = {p["policy_id"]: p["policy_type"] for p in POLICIES}
        denials = [s for s in _scenarios(count=160) if s.doc_type == "denial"]
        self.assertTrue(denials)
        for s in denials:
            self.assertEqual(code_denial(s.denial_reason)[0], s.denial_carc)
            cat = category[s.denial_carc]
            self.assertNotEqual(cat, "patient_responsibility", s.doc_id)
            self.assertIn(
                cat, docgen._DENIAL_CATEGORIES[policy_type[s.policy_id]], s.doc_id
            )

    def test_prior_authorizations_cite_a_policy_that_gates_a_service(self):
        policy_type = {p["policy_id"]: p["policy_type"] for p in POLICIES}
        auths = [
            s for s in _scenarios(count=160) if s.doc_type == "prior_authorization"
        ]
        self.assertTrue(auths)
        for s in auths:
            self.assertIn(
                policy_type[s.policy_id], ("prior_authorization", "medical_necessity")
            )

    def test_the_prompt_carries_facts_not_ground_truth_labels(self):
        s = _scenarios(count=1)[0]
        messages = docgen.build_messages(s)
        self.assertEqual([m["role"] for m in messages], ["system", "user"])
        request = json.loads(messages[1]["content"])
        self.assertEqual(request["facts"]["patient_name"], s.patient_name)
        self.assertEqual(request["facts"]["payer"], s.payer)
        for hidden in ("doc_id", "difficulty", "quirks", "expected_label"):
            self.assertNotIn(hidden, request["facts"])
        self.assertEqual(request["sections"], docgen.DOC_TYPES[s.doc_type]["sections"])


class TestPatientFamilies(unittest.TestCase):
    """Documents must group into patients, or a patient graph is pointless.

    Every document used to draw a fresh Faker name and a fresh member id, so
    3,419 documents produced 3,418 distinct patients -- one document each. A
    patient node over that is worse than useless: every traversal from a patient
    finds only the document you started from, and a 1:1 patient:document node is
    k=1, carrying more re-identification risk than no patient node at all.
    """

    def _by_patient(self, scenarios):
        out = {}
        for s in scenarios:
            out.setdefault(s.patient_key, []).append(s)
        return out

    def test_documents_group_into_multi_document_patients(self):
        sc = _scenarios(count=100, seed=7)
        fams = self._by_patient(sc)
        self.assertLess(
            len(fams),
            len(sc),
            "every document still has its own patient -- families did not form",
        )
        self.assertGreater(len(sc) / len(fams), 1.5)

    def test_the_size_distribution_has_a_long_tail(self):
        # Not a uniform 3-per-patient: a minority of patients drive most claim
        # volume, and the interesting case is the patient WITH a history.
        sc = _scenarios(count=100, seed=7)
        sizes = sorted(len(v) for v in self._by_patient(sc).values())
        self.assertEqual(sizes[0], 1, "no single-document patients at all")
        self.assertGreaterEqual(
            sizes[-1],
            6,
            "no family large enough to demonstrate a patient graph; the "
            "_SHOWCASE_EPISODES guarantee is what prevents this",
        )

    def test_one_patient_never_has_two_identities(self):
        # A member id is payer-scoped. Two payers on one patient means two member
        # ids, which splits that patient back into two in the graph -- undoing
        # the whole point.
        for seed in (7, 11, 42):
            for key, docs in self._by_patient(_scenarios(count=120, seed=seed)).items():
                for field in ("payer", "member_id", "patient_name", "date_of_birth"):
                    values = {getattr(d, field) for d in docs}
                    self.assertEqual(
                        len(values), 1, f"{key} has {len(values)} {field}s: {values}"
                    )

    def test_the_surrogate_keys_never_reach_the_document(self):
        # facts() is what the model is given and what gets printed. No real claim
        # form carries these, and the graph's whole PHI argument rests on the key
        # being a surrogate that appears nowhere near the identifiers.
        sc = _scenarios(count=30, seed=7)
        for s in sc:
            facts = s.facts()
            self.assertNotIn("patient_key", facts)
            self.assertNotIn("episode_key", facts)
            self.assertNotIn(s.patient_key, json.dumps(facts))

    def test_the_patient_key_is_not_derived_from_any_identifier(self):
        # A code derived FROM an identifier is pseudonymisation, not
        # de-identification. The key is randomly minted, so it must not contain
        # (or be recoverable from) the name, member id or date of birth.
        for s in _scenarios(count=60, seed=7):
            key = s.patient_key
            for part in s.patient_name.lower().split() + [
                (s.member_id or "").lower(),
                s.date_of_birth.replace("-", ""),
            ]:
                if len(part) >= 3:
                    self.assertNotIn(part, key.lower())

    def test_an_episode_reads_as_a_sequence(self):
        # Lifecycle order and ascending service dates, so a family is an episode
        # of care rather than an unordered bag of documents.
        for seed in (7, 42):
            episodes = {}
            for s in _scenarios(count=150, seed=seed):
                episodes.setdefault(s.episode_key, []).append(s)
            for key, docs in episodes.items():
                dates = [d.service_date for d in docs]
                self.assertEqual(dates, sorted(dates), f"{key} dates out of order")
                ranks = [docgen._LIFECYCLE_RANK.get(d.doc_type, 9) for d in docs]
                self.assertEqual(ranks, sorted(ranks), f"{key} lifecycle out of order")

    def test_a_family_overlaps_on_a_diagnosis(self):
        # Shared patient alone gives a star with no cross-links. A threaded
        # primary condition is what makes two of a patient's documents meet at a
        # DiagnosisCode node.
        fams = [
            v
            for v in self._by_patient(_scenarios(count=150, seed=7)).values()
            if len(v) > 1
        ]
        self.assertGreater(len(fams), 5, "not enough multi-document families to judge")
        overlapping = sum(
            1
            for docs in fams
            if set.intersection(*({c for c, _ in d.diagnosis_codes} for d in docs))
        )
        self.assertGreater(overlapping / len(fams), 0.75)

    def test_same_seed_same_families(self):
        a = _scenarios(count=80, seed=99)
        b = _scenarios(count=80, seed=99)
        self.assertEqual(
            [(s.patient_key, s.episode_key, s.doc_type) for s in a],
            [(s.patient_key, s.episode_key, s.doc_type) for s in b],
        )

    def test_grouping_does_not_shift_the_document_type_mix(self):
        # Types are still drawn from DEFAULT_MIX per document slot; families only
        # change the grouping and the order. If this drifts, the label
        # distribution moves and the extraction/classifier eval baselines move
        # with it -- for a reason unrelated to model quality.
        sc = _scenarios(count=3000, seed=7)
        counts = {}
        for s in sc:
            counts[s.doc_type] = counts.get(s.doc_type, 0) + 1
        for doc_type, target in docgen.DEFAULT_MIX.items():
            actual = counts.get(doc_type, 0) / len(sc)
            self.assertAlmostEqual(
                actual,
                target,
                delta=0.03,
                msg=f"{doc_type}: {actual:.3f} vs DEFAULT_MIX {target:.3f}",
            )

    def test_the_manifest_carries_both_keys(self):
        # gold derives its own patient key from the EXTRACTED member id, the only
        # source that also exists for a real upload. These columns are the ground
        # truth that derivation gets checked against.
        s = _scenarios(count=5, seed=7)[0]
        row = docgen.manifest_row(s, "/Volumes/c/s/v/x.pdf", "model-x")
        self.assertEqual(row["patient_key"], s.patient_key)
        self.assertEqual(row["episode_key"], s.episode_key)


class TestExpectedFix(unittest.TestCase):
    """The ground truth that makes a remediation PROPOSAL scoreable.

    Acceptance and correctness are different measurements, and they diverge
    exactly where it matters — when a reviewer approves a wrong suggestion.
    Separating them needs the right answer recorded at generation time, which is
    the only moment it is known.
    """

    def test_a_clean_document_has_no_expected_fix(self):
        for scenario in _scenarios(review_share=0.0):
            self.assertIsNone(scenario.expected_fix, scenario.doc_id)

    # The OCR lookalike pairs the rules exclude (O/0, I/1/l, S/5, B/8, Z/2, G/6).
    _LOOKALIKE_GLYPHS = set("OIlSBZG")

    @staticmethod
    def _fold(code: str) -> str:
        """gold_extraction_fidelity's confusable-collapse, plus G for 6."""
        return code.upper().translate(str.maketrans("OILSBZG", "0115826"))

    def test_no_lookalike_turns_a_malformed_code_into_a_real_one(self):
        """A planted 'I1O' was read as 'I10' by the parser and auto-verified.

        If a planted code folds to the same string as ANY terminology code, an
        OCR pass can resolve it into that code and the defect never reaches
        validation. 'I1O' and 'I10' both fold to '110'.
        """
        real = {self._fold(c) for c, *_ in ICD10_ROWS + CPT_HCPCS_ROWS}
        real |= {r.replace(".", "") for r in real}
        for code, _description in docgen.MALFORMED_CODES:
            with self.subTest(code=code):
                folded = self._fold(code)
                self.assertNotIn(folded, real)
                self.assertNotIn(folded.replace(".", ""), real)

    def test_a_planted_diagnosis_code_has_no_lookalike_glyph(self):
        """A letter-led (ICD-10) planted code carries no O, I, l, S, B, Z or G and
        no digit that one of them reads as, so OCR has nothing to repair."""
        lookalike = self._LOOKALIKE_GLYPHS | set("015826")
        diagnosis = [c for c, _ in docgen.MALFORMED_CODES if c[0].isalpha()]
        self.assertTrue(diagnosis, "no malformed diagnosis code is planted")
        for code in diagnosis:
            self.assertFalse(set(code) & lookalike, code)

    def test_a_malformed_code_fails_lookup_and_its_true_code_passes(self):
        """Each malformed code must fail the terminology lookup in its printed
        and its undotted form (silver_validate_codes dots an undotted ICD-10
        code before the lookup), or there's nothing to hold the document on."""
        icd = {c for c, *_ in ICD10_ROWS}
        cpt = {c for c, *_ in CPT_HCPCS_ROWS}
        for code, _description in docgen.MALFORMED_CODES:
            with self.subTest(code=code):
                self.assertNotIn(code, icd | cpt)
                self.assertNotIn(
                    code.replace(".", ""), {c.replace(".", "") for c in icd}
                )
                self.assertIn(docgen.MALFORMED_TRUE_CODE[code], icd | cpt)

    def test_the_prompt_asks_for_codes_verbatim(self):
        request = json.loads(
            docgen.build_messages(_scenarios(count=1)[0])[1]["content"]
        )
        self.assertIn("character for character", request["instructions"])

    def test_a_malformed_code_always_has_its_true_code(self):
        found = 0
        for scenario in _scenarios(count=240, review_share=1.0):
            if "malformed_code" not in scenario.quirks:
                continue
            found += 1
            self.assertIn(
                scenario.expected_fix,
                set(docgen.MALFORMED_TRUE_CODE.values()),
                scenario.doc_id,
            )
        self.assertTrue(found, "no malformed_code documents were generated")

    def test_no_document_is_generated_without_a_member_id(self):
        """The generator no longer manufactures missing_member_id.

        It was 51% of the held queue on a 2,097-document corpus and unresolvable
        by construction, which made the review queue look far less tractable than
        the product is. The pipeline still HOLDS a document that genuinely has no
        member id, and remediation still declines it — that contract lives in
        agent_app/tests/test_review_remediation_tool.py. This pins the generator
        side: every synthetic document, clean or review, carries one.
        """
        self.assertNotIn("missing_member_id", docgen.QUIRKS)
        for scenario in _scenarios(count=240, review_share=1.0):
            self.assertIsNotNone(scenario.member_id, scenario.doc_id)
            self.assertNotIn("missing_member_id", scenario.quirks, scenario.doc_id)

    def test_every_expected_fix_is_a_real_billable_code(self):
        """A truth value outside the terminology would mark every correct
        proposal wrong — the resolver can only ever offer terminology codes."""
        billable = {c for c, _d, _cat, b in ICD10_ROWS if b}
        billable |= {row[0] for row in CPT_HCPCS_ROWS}
        for scenario in _scenarios(count=240, review_share=1.0):
            if scenario.expected_fix is None:
                continue
            self.assertIn(scenario.expected_fix, billable, scenario.doc_id)

    def test_a_non_billable_expected_fix_is_a_child_of_the_planted_parent(self):
        """Recorded only for the textbook case.

        _non_billable_target has two fallback paths that overwrite diagnosis 0
        whatever it was, so the displaced code is NOT the parent's child there
        and the document does not determine which child is right. Those stay
        unscoreable rather than being scored against an unrelated code.
        """
        parents = {c for c, _d, _cat, b in ICD10_ROWS if not b}
        checked = 0
        for scenario in _scenarios(count=240, review_share=1.0):
            if "non_billable_code" not in scenario.quirks:
                continue
            if scenario.expected_fix is None:
                continue
            checked += 1
            printed = [c for c, _d in scenario.diagnosis_codes]
            planted = [c for c in printed if c in parents]
            self.assertTrue(
                any(scenario.expected_fix.startswith(p) for p in planted),
                f"{scenario.doc_id}: fix {scenario.expected_fix} is not a child "
                f"of any planted parent {planted}",
            )
        self.assertTrue(checked, "no scoreable non_billable documents")

    def test_most_code_quirks_are_scoreable(self):
        """If this floor slips, correctness stops being measurable for most of
        the corpus and only the weaker acceptance rate survives."""
        code_quirked = scoreable = 0
        for scenario in _scenarios(count=240, review_share=1.0):
            if not ({"malformed_code", "non_billable_code"} & set(scenario.quirks)):
                continue
            code_quirked += 1
            if scenario.expected_fix is not None:
                scoreable += 1
        self.assertGreater(scoreable / code_quirked, 0.9)

    def test_the_manifest_carries_it(self):
        scenario = _scenarios(count=240, review_share=1.0)[0]
        row = docgen.manifest_row(scenario, "/x/a.pdf", "model")
        self.assertIn("expected_fix", row)


class TestParseNarrative(unittest.TestCase):
    BODY = (
        "The patient reports three weeks of worsening pain despite rest and medication."
    )

    def _reply(self, **over):
        data = {
            "sections": [
                {"heading": "Reason for referral", "body": self.BODY},
                {"heading": "Relevant history", "body": self.BODY},
            ],
            "summary": "Referral for evaluation.",
        }
        data.update(over)
        return json.dumps(data)

    def test_accepts_plain_and_fenced_json(self):
        s = None
        self.assertEqual(len(docgen.parse_narrative(self._reply(), s)["sections"]), 2)
        fenced = "```json\n" + self._reply() + "\n```"
        self.assertEqual(
            docgen.parse_narrative(fenced, s)["summary"], "Referral for evaluation."
        )

    def test_accepts_a_list_of_content_blocks(self):
        # Claude on the Foundation Model APIs returns content as blocks; a
        # reasoning block must not leak into the parsed JSON.
        blocks = [
            {"type": "reasoning", "summary": [{"text": "thinking {not json"}]},
            {"type": "text", "text": self._reply()},
        ]
        self.assertEqual(len(docgen.parse_narrative(blocks, None)["sections"]), 2)

    def test_rejects_unusable_replies(self):
        for bad in (
            "no json here",
            "{not json}",
            self._reply(sections=[{"heading": "Only one", "body": self.BODY}]),
            self._reply(
                sections=[
                    {"heading": "A", "body": "short"},
                    {"heading": "B", "body": "x"},
                ]
            ),
        ):
            with self.assertRaises(ValueError, msg=bad[:40]):
                docgen.parse_narrative(bad, None)

    def test_rejects_a_real_insurer(self):
        # Split so the repository-wide hygiene scan doesn't flag the fixture.
        real = "Aet" + "na"
        reply = self._reply(summary=f"Coordinated with {real} for coverage.")
        with self.assertRaisesRegex(ValueError, "real insurer"):
            docgen.parse_narrative(reply, None)


@unittest.skipUnless(_HAVE_FAKER and _HAVE_REPORTLAB, "faker / reportlab not installed")
class TestRenderPdf(unittest.TestCase):
    def test_renders_every_document_type(self):
        body = (
            "Clinical detail written for the demonstration, long enough to be a paragraph.\n\n"
            "The policy requires:\n- the joint and side treated;\n* six weeks of symptoms;\n"
            "1. a failed trial of conservative care."
        )
        narrative = {
            "sections": [{"heading": "Section", "body": body}] * 3,
            "summary": "One sentence.",
        }
        by_type = {}
        for s in _scenarios(count=80):
            by_type.setdefault(s.doc_type, s)
        self.assertEqual(set(by_type), set(docgen.DOC_TYPES))
        for s in by_type.values():
            pdf = docgen.render_pdf(s, narrative)
            self.assertTrue(pdf.startswith(b"%PDF"), s.doc_type)
            self.assertGreater(len(pdf), 1500)
            self.assertTrue(docgen.file_name(s).endswith(".pdf"))
            row = docgen.manifest_row(
                s, f"/Volumes/c/s/documents_input/{docgen.file_name(s)}", "m"
            )
            self.assertEqual(
                row["expected_label"], docgen.DOC_TYPES[s.doc_type]["label"]
            )
            # Ground truth must carry the key the pipeline joins on, not just
            # the path the generator wrote to. Grading extraction against the
            # manifest is otherwise an equality join between
            # '/Volumes/...' and 'dbfs:/Volumes/...', which matches nothing and
            # reads as 0% accuracy rather than as a broken join.
            self.assertEqual(row["document_path"], f"dbfs:{row['file_path']}")


if __name__ == "__main__":
    unittest.main()
