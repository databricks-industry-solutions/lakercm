"""Unit tests for denial-reason CARC coding (scripts/denial_code_content.py).

The pipeline does the matching in SQL (gold_claim_codes.sql), which cannot run
offline. So `code_denial` below re-implements the EXACT SQL semantics in Python:

    explicit code in the curated list  -> wins outright
    else lowest-priority matching rule -> wins (ties by code)
    else                               -> 'other'

and the tests pin the behavior against a realistic denial corpus. The
portability tests are what make the emulation trustworthy: they restrict every
pattern to the regex subset Java (Spark RLIKE) and Python `re` interpret
identically, and forbid backslashes because Spark SQL string literals would
corrupt them when the rules are INSERTed.

Run from the repo root:
    python3 -m unittest scripts.tests.test_denial_coding
"""

from __future__ import annotations

import re
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import denial_code_content as dc  # noqa: E402

_RULES = {code: (desc, cat, pat, prio) for code, desc, cat, pat, prio in dc.CARC_RULES}


def code_denial(
    reason: str | None, denial_code: str | None = None
) -> tuple[str | None, str | None, str | None]:
    """Python mirror of the gold_claim_codes.sql denial CTEs.

    Returns (carc_code, denial_category, method). Mirrors the SQL exactly:
    code and reason joined with '. ' and lower-cased (concat_ws skips NULLs);
    explicit code from the text, else a BARE 1-3 digit value in the code
    field, normalized through INT (so '050' == '50'); explicit code only
    counts if it is in the curated list; otherwise the lowest priority
    matching rule, tie-broken by code; unmatched -> ('other').
    """
    if reason is None and denial_code is None:
        return None, None, None
    text = ". ".join(p for p in (denial_code, reason) if p is not None).lower()

    m = re.search(dc.EXPLICIT_CODE_PATTERN, text)
    bare = (denial_code or "").strip()
    if m:
        explicit = str(int(m.group(3)))
    elif re.fullmatch(r"[0-9]{1,3}", bare):
        explicit = str(int(bare))
    else:
        explicit = None

    candidates = []
    for code, (_desc, cat, pat, prio) in _RULES.items():
        if code == explicit:
            candidates.append((0, code, cat, "explicit_code"))
        elif re.search(pat, text):
            candidates.append((prio, code, cat, "keyword_rule"))
    if not candidates:
        return None, "other", None
    candidates.sort(key=lambda c: (c[0], c[1]))
    _, code, cat, method = candidates[0]
    return code, cat, method


class TestRuleIntegrity(unittest.TestCase):
    def test_codes_unique(self):
        codes = [r[0] for r in dc.CARC_RULES]
        self.assertEqual(len(codes), len(set(codes)))

    def test_priorities_unique(self):
        # Unique priorities make the winner independent of the tie-breaker.
        prios = [r[4] for r in dc.CARC_RULES]
        self.assertEqual(len(prios), len(set(prios)), "duplicate priorities")

    def test_codes_are_numeric_strings(self):
        for code, *_ in dc.CARC_RULES:
            self.assertTrue(code.isdigit(), code)
            # Stored normalized (no leading zero) so the INT round-trip matches.
            self.assertEqual(code, str(int(code)), code)

    def test_categories_in_closed_vocabulary(self):
        for code, _d, cat, _p, _pr in dc.CARC_RULES:
            self.assertIn(cat, dc.DENIAL_CATEGORIES, f"{code}: {cat}")

    def test_every_pattern_compiles(self):
        for code, _d, _c, pat, _pr in dc.CARC_RULES:
            re.compile(pat)  # raises on a bad pattern
        re.compile(dc.EXPLICIT_CODE_PATTERN)


class TestPatternPortability(unittest.TestCase):
    """Restrict patterns to the subset Spark RLIKE and Python re agree on."""

    ALL = [r[3] for r in dc.CARC_RULES] + [dc.EXPLICIT_CODE_PATTERN]

    def test_no_backslashes(self):
        # Spark SQL string literals treat backslash as an escape, so a pattern
        # like `\bcob\b` would be silently corrupted by the seed INSERT.
        for pat in self.ALL:
            self.assertNotIn("\\", pat, f"backslash in pattern: {pat!r}")

    def test_no_extension_groups(self):
        # (?i), (?=...), (?<=...), (?P<...>) differ between Java and Python.
        for pat in self.ALL:
            self.assertNotIn("(?", pat, f"extension group in pattern: {pat!r}")

    def test_no_apostrophes(self):
        for pat in self.ALL:
            self.assertNotIn("'", pat, f"apostrophe in pattern: {pat!r}")

    def test_lowercase_only(self):
        # The pipeline lower-cases the input; an upper-case literal never matches.
        for pat in self.ALL:
            self.assertEqual(pat, pat.lower(), f"upper-case in pattern: {pat!r}")


class TestKeywordRules(unittest.TestCase):
    CASES = [
        ("Exact duplicate of a previously paid claim", "18", "duplicate"),
        ("This service was already paid on a prior claim", "18", "duplicate"),
        ("Claim received after the timely filing limit", "29", "timely_filing"),
        ("Member not found in our records", "31", "eligibility"),
        ("Coverage terminated prior to the date of service", "27", "eligibility"),
        (
            "Other insurance is primary; submit to that payer first",
            "22",
            "coordination_of_benefits",
        ),
        ("COB questionnaire outstanding", "22", "coordination_of_benefits"),
        ("Prior authorization was not obtained", "197", "authorization"),
        ("Missing pre-cert for inpatient stay", "197", "authorization"),
        ("Referral not on file with the plan", "197", "authorization"),
        (
            "Procedure considered experimental for this indication",
            "55",
            "medical_necessity",
        ),
        ("Not medically necessary per plan policy", "50", "medical_necessity"),
        ("Lack of medical necessity documented", "50", "medical_necessity"),
        ("Diagnosis does not support the procedure billed", "11", "coding_billing"),
        ("Diagnosis doesn't match the service", "11", "coding_billing"),
        ("Invalid diagnosis code M54.5; lacks specificity", "146", "coding_billing"),
        ("Missing modifier on the E/M line", "4", "coding_billing"),
        ("Service is bundled into the primary procedure", "97", "bundling"),
        ("Included in the payment for another service", "97", "bundling"),
        (
            "Annual visit limit reached for physical therapy",
            "119",
            "frequency_benefit_limit",
        ),
        ("Frequency exceeds the plan allowance", "151", "frequency_benefit_limit"),
        ("Not covered under the current benefit plan", "204", "non_covered"),
        ("Medical records requested to support this claim", "252", "documentation"),
        ("Claim missing information: invalid NPI", "16", "coding_billing"),
        ("Charge exceeds the fee schedule", "45", "pricing"),
        ("Non-covered service", "96", "non_covered"),
        ("Applied to member deductible", "1", "patient_responsibility"),
        ("Coinsurance applied", "2", "patient_responsibility"),
        ("Co-pay due at time of service", "3", "patient_responsibility"),
    ]

    def test_realistic_denial_corpus(self):
        failures = []
        for text, want_code, want_cat in self.CASES:
            code, cat, method = code_denial(text)
            if (code, cat) != (want_code, want_cat):
                failures.append(
                    f"{text!r}: got {(code, cat)}, want {(want_code, want_cat)}"
                )
            elif method != "keyword_rule":
                failures.append(f"{text!r}: expected keyword_rule, got {method}")
        self.assertEqual(failures, [], "\n" + "\n".join(failures))

    def test_every_rule_is_exercised_by_the_corpus(self):
        # A rule with no test case is an untested rule.
        covered = {want for _t, want, _c in self.CASES}
        missing = set(_RULES) - covered
        self.assertEqual(missing, set(), f"rules without a corpus case: {missing}")


class TestPrecedence(unittest.TestCase):
    def test_authorization_beats_medical_necessity(self):
        # Procedural blocker is primary.
        code, cat, _ = code_denial(
            "Prior authorization required and not medically necessary"
        )
        self.assertEqual((code, cat), ("197", "authorization"))

    def test_medical_necessity_beats_generic_non_covered(self):
        code, cat, _ = code_denial("Non-covered: not medically necessary")
        self.assertEqual((code, cat), ("50", "medical_necessity"))

    def test_specific_plan_exclusion_beats_generic_non_covered(self):
        code, _, _ = code_denial("Not covered under the benefit plan")
        self.assertEqual(code, "204")

    def test_duplicate_beats_everything_else(self):
        code, _, _ = code_denial(
            "Duplicate claim; also not medically necessary and missing auth"
        )
        self.assertEqual(code, "18")


class TestExplicitCodes(unittest.TestCase):
    def test_explicit_group_code_forms(self):
        for text, want in (
            ("CO-50", "50"),
            ("Denied per CARC 197", "197"),
            ("PR-2 coinsurance", "2"),
            ("OA:18 duplicate", "18"),
            ("adjustment co 16", "16"),
            ("CO-050", "50"),  # leading zero normalizes through INT
            ("Denied: CO-50.", "50"),  # sentence-final period is not a decimal
            ("PI-45 payer-initiated reduction", "45"),
        ):
            code, _, method = code_denial(text)
            self.assertEqual(code, want, text)
            self.assertEqual(method, "explicit_code", text)

    def test_explicit_code_overrides_keyword_rules(self):
        # Text says medically necessary, but the explicit code is authoritative.
        code, cat, method = code_denial("CO-18 not medically necessary")
        self.assertEqual((code, cat, method), ("18", "duplicate", "explicit_code"))

    def test_uncurated_explicit_code_falls_back_to_rules(self):
        # CO-5 is not in the curated list; precision over recall means the
        # explicit code is ignored and the keyword rules decide.
        code, _, method = code_denial("CO-5 not medically necessary")
        self.assertEqual((code, method), ("50", "keyword_rule"))


class TestSqlMirrorsEmulation(unittest.TestCase):
    """Tie gold_claim_codes.sql to the Python emulation so they cannot drift.

    Every test above exercises `code_denial`, a Python mirror of the SQL. That is
    only meaningful while the SQL actually does the same thing — if someone edits
    the regex in one place and not the other, every test here keeps passing while
    production codes denials differently. These read the SQL file itself.
    """

    SQL_PATH = (
        Path(__file__).resolve().parents[2]
        / "pipelines"
        / "gold"
        / "gold_claim_codes.sql"
    )

    @classmethod
    def setUpClass(cls):
        with open(cls.SQL_PATH, encoding="utf-8") as fh:
            cls.sql = fh.read()

    def test_explicit_code_regex_matches_the_emulation(self):
        m = re.search(r"regexp_extract\(\s*reason_lc,\s*'([^']*)'", self.sql)
        self.assertIsNotNone(m, "regexp_extract for the explicit code not found")
        self.assertEqual(
            m.group(1),
            dc.EXPLICIT_CODE_PATTERN,
            "SQL explicit-code regex drifted from denial_code_content.py",
        )

    def test_extracts_the_code_capture_group(self):
        # The emulation reads group(3); the SQL must extract the same group.
        m = re.search(r"regexp_extract\(.*?,\s*(\d+)\s*\)", self.sql, re.S)
        self.assertIsNotNone(m)
        self.assertEqual(m.group(1), "3")

    def test_explicit_code_is_normalized_through_int(self):
        # 'CO-050' must match code '50' — the emulation does str(int(...)).
        self.assertRegex(self.sql, r"try_cast\(\s*regexp_extract")
        self.assertIn("AS INT", self.sql)

    def test_uses_priority_then_code_ordering(self):
        self.assertRegex(
            self.sql,
            r"ORDER BY CASE WHEN r\.code = s\.explicit_code THEN 0 "
            r"ELSE r\.match_priority END,\s*r\.code",
        )

    def test_matches_against_lowercased_code_and_reason(self):
        # Code AND text together: the explicit CARC usually sits in denial_code
        # while the words sit in denial_reason (third review), joined as
        # separate clauses (fifth review).
        self.assertIn(
            "lower(concat_ws('. ', denial_code, denial_reason)) AS reason_lc",
            self.sql,
        )

    def test_bare_code_field_is_explicit_in_sql_as_in_the_emulation(self):
        self.assertIn(
            "CASE WHEN trim(denial_code) RLIKE '^[0-9]{1,3}$' THEN trim(denial_code) END",
            self.sql,
        )
        self.assertRegex(self.sql, r"COALESCE\(\s*try_cast\(\s*regexp_extract")
        self.assertIn("try_cast(bare_code AS INT)", self.sql)
        self.assertIn("s.reason_lc RLIKE r.match_pattern", self.sql)

    def test_emulation_codes_a_separate_code_field(self):
        # Mirror of concat_ws(' ', denial_code, denial_reason): an explicit code
        # in its own field still wins over the reason text's keyword rules.
        code, cat, method = code_denial("Duplicate submission", denial_code="CO-50")
        self.assertEqual(
            (code, cat, method), ("50", "medical_necessity", "explicit_code")
        )

    def test_unmatched_reason_becomes_other(self):
        self.assertIn("COALESCE(d.denial_category, 'other')", self.sql)


class TestSeedMerge(unittest.TestCase):
    """The rules survive the seed MERGE unmangled."""

    def test_every_pattern_appears_verbatim_in_the_merge(self):
        import seed_reference_data as seed

        sql = seed.carc_merge_sql("cat", "sch")
        for code, _d, _c, pattern, _p in dc.CARC_RULES:
            self.assertIn(f"'{pattern}'", sql, f"pattern for CARC {code} mangled")

    def test_merge_has_one_row_per_rule_and_balanced_quotes(self):
        import seed_reference_data as seed

        sql = seed.carc_merge_sql("cat", "sch")
        self.assertIn("MERGE INTO cat.sch.ref_carc AS t", sql)
        self.assertEqual(sql.count("'CARC')"), len(dc.CARC_RULES))
        self.assertEqual(sql.count("'") % 2, 0, "unbalanced quotes")


class TestNoFalseCoding(unittest.TestCase):
    """Text that merely contains digits or code-ish fragments must not be coded."""

    def test_digits_without_a_group_prefix_are_not_explicit(self):
        for text in (
            "code 50 was billed",
            "covid-19 related visit",
            "appointment on april 1",
            "claim 2019 resubmitted",
            "co-insurance explained",  # 'co' + 'insurance' is not a code
            "decreased by 20 percent",
            "pipe 3 fitting",
            # Clinical text (fourth review): an explicit match outranks every
            # keyword rule, so each of these would have overridden a correct
            # keyword coding.
            "serum cr 1.8 within normal limits",  # creatinine
            "cr 2 on repeat",  # CR is also not a 5010 group code
            "co2 24 mmol/l",  # the bicarbonate lab value, not CARC 2
            "cardiac output co 4.5 l/min",
            "pi 1.2 on doppler",  # pulsatility index
        ):
            m = re.search(dc.EXPLICIT_CODE_PATTERN, text.lower())
            self.assertIsNone(m, f"false explicit code in {text!r}: {m and m.group(0)}")

    def test_lab_values_leave_the_keyword_coding_intact(self):
        # The reviewer's case: "Cr 1" used to code as CARC 1 (deductible).
        code, cat, method = code_denial(
            "Not medically necessary; serum Cr 1.8 within normal limits"
        )
        self.assertEqual(
            (code, cat, method), ("50", "medical_necessity", "keyword_rule")
        )

    def test_incidental_mentions_do_not_outrank_the_real_reason(self):
        # Fifth review: 'eligibility' (27, priority 13) and 'duplicate' (18,
        # priority 10) used to win on a mere mention.
        for text, want in (
            (
                "Denied: prior authorization not obtained. Member eligibility "
                "verified on 03/01.",
                "197",
            ),
            ("Service denied as not medically necessary; eligibility confirmed.", "50"),
            ("Authorization missing. Please do not submit a duplicate claim.", "197"),
        ):
            self.assertEqual(code_denial(text)[0], want, text)

    def test_an_authorization_in_order_does_not_outrank_the_real_reason(self):
        # Ninth review: any mention of prior authorization coded 197 at
        # priority 20, including one saying it was obtained or approved.
        for text, want in (
            (
                "Prior authorization obtained; however the service is not "
                "medically necessary.",
                "50",
            ),
            ("Prior auth #A12345 approved. Denied: lack of medical necessity.", "50"),
            ("Denied - experimental. Precert on file.", "55"),
            ("Prior authorization not required; not medically necessary.", "50"),
            ("Authorization on file; not medically necessary.", "50"),
        ):
            self.assertEqual(code_denial(text)[0], want, text)
        self.assertNotEqual(
            code_denial("The provider has no authority to bill this service")[0],
            "197",
        )

    def test_authorization_failures_still_code(self):
        for text in (
            "No prior authorization on file",
            "Service requires prior authorization",
            "Precertification not received",
            "Authorization denied",
            "Prior auth expired before the date of service",
            "Service was not pre-authorized",
            "Submitted without prior-auth",
            "Failed to obtain precertification for the admission",
            "Denied: no auth",
        ):
            code, cat, method = code_denial(text)
            self.assertEqual(
                (code, cat, method), ("197", "authorization", "keyword_rule"), text
            )

    def test_real_duplicate_and_eligibility_denials_still_code(self):
        for text, want in (
            ("Duplicate claim", "18"),
            ("Line 2 is a duplicate of line 1", "18"),
            ("Claim denied as duplicate", "18"),
            ("Denied - duplicate submission", "18"),
            ("Eligibility could not be verified for the date of service", "27"),
            ("Member eligibility terminated 12/31", "27"),
            ("No active eligibility on file", "27"),
        ):
            code, _cat, method = code_denial(text)
            self.assertEqual((code, method), (want, "keyword_rule"), text)

    def test_bare_code_in_the_code_field_is_explicit(self):
        # Fifth review: reason_code = '197' with no group prefix fell to 'other'.
        self.assertEqual(
            code_denial("Denied per payer review", denial_code="197"),
            ("197", "authorization", "explicit_code"),
        )
        self.assertEqual(code_denial(None, denial_code="050")[0], "50")
        # A RARC is alphanumeric and is not a CARC.
        self.assertEqual(
            code_denial("Denied per payer review", denial_code="N130")[1], "other"
        )

    def test_unmatched_reason_is_other(self):
        code, cat, method = code_denial("Reviewer note: see attached letter")
        self.assertEqual((code, cat, method), (None, "other", None))

    def test_none_reason_is_uncoded(self):
        self.assertEqual(code_denial(None), (None, None, None))


if __name__ == "__main__":
    unittest.main()
