"""LakeRCM denial-reason coding rules — pure data, no SDK imports.

Maps free-text denial reasons (plucked verbatim from denial documents into
`gold_claim_codes.denial_reason`) to standard **CARC** codes — the X12 Claim
Adjustment Reason Codes carried on an 835 remittance — plus a coarse
`denial_category` for dashboards and Genie.

WHY THIS EXISTS:
    `denial_reason` is free text that may embed patient or provider names, so the
    governance layer masks it and the Genie space excludes it. That left denial
    analysis with no usable dimension at all. Coding it to a CARC gives a
    STRUCTURED, NON-PHI denial category — "denial mix by payer", "what share of
    denials are authorization failures" — without exposing the underlying text.

HOW MATCHING WORKS (mirrored exactly in pipelines/gold/gold_claim_codes.sql and
emulated in scripts/tests/test_denial_coding.py):
    1. An EXPLICIT code in the text ("CO-50", "CARC 197", "PR-2") wins outright,
       but only if that code is in this curated list — precision over recall.
    2. Otherwise every rule whose pattern matches the lower-cased text is a
       candidate, and the LOWEST `priority` wins (ties broken by code).
    3. A reason that matches nothing is categorized `other`.

    This is deterministic TRIAGE CATEGORIZATION, not adjudication. A multi-reason
    denial takes its highest-priority category; the priorities put procedural
    blockers (duplicate, timely filing, eligibility, authorization) ahead of
    clinical ones, and generic "non-covered" last.

PATTERN RULES (enforced by the tests):
    * **No backslashes.** Patterns are stored via a SQL INSERT, and Spark SQL
      string literals treat backslash as an escape — a `\\b` would be silently
      corrupted in storage. Word boundaries are written `(^|[^a-z])...([^a-z]|$)`
      instead, matching the repo's existing RLIKE convention (`[.]` not `\\.`).
    * **No `(?` constructs** (lookaround, inline flags). Spark RLIKE is Java regex
      and the tests emulate with Python `re`; only the shared subset is safe.
    * **Lower-case**, because the pipeline lower-cases the input first.
    * **No apostrophes** — "doesn't" is matched as `doesn.?t`.

DATA NOTE:
    Code numbers are real CARC codes; DESCRIPTIONS are generic paraphrases
    written for this demo, NOT the X12 published text. X12 maintains the CARC list
    and revises it several times a year — ⚠ re-verify codes against the current
    list before quoting them to a customer. Generator/seed code (constants), not a
    committed data fixture — same convention as scripts/payer_policy_content.py.
"""

from __future__ import annotations

# Explicit CARC reference in free text, e.g. "CO-50", "carc 197", "pr 2", "OA:18".
# Group 3 is the code. Emulated by the tests; mirrored in gold_claim_codes.sql.
#
# Tuned for precision, because an explicit match OUTRANKS every keyword rule: a
# false one silently overrides a correct keyword coding (fourth review).
#   * Group codes are the HIPAA 5010 ones (CO, OA, PI, PR). CR was deleted in
#     5010, and "Cr" is creatinine in clinical text ("serum Cr 1.8").
#   * At least one separator between group code and number, so the lab value
#     "CO2 24" is not read as CARC 2.
#   * The number must not continue as a decimal: "CO 4.5 L/min" (cardiac
#     output) and "PI 1.2" are not codes, while a sentence-final "CO-50." is.
# Residual: "knee OA: 3 injections" still reads as CARC 3. The space and colon
# forms stay because remittance printouts write "CO 45".
EXPLICIT_CODE_PATTERN = (
    "(^|[^a-z])(carc|co|pr|oa|pi)[- #:]+([0-9]{1,3})([^0-9.]|[.][^0-9]|[.]$|$)"
)

# Prior authorization / precertification in the forms denials write it:
# "prior authorization", "prior-auth", "preauth", "pre-cert", "precertification".
_AUTH_TERM = "(prior[- ]|pre[- ]?)?(authorization|auth|certification|cert)"

# (code, description, denial_category, match_pattern, priority)
CARC_RULES: list[tuple[str, str, str, str, int]] = [
    (
        "18",
        "Exact duplicate claim or service",
        "duplicate",
        # Denial context only. A bare 'duplicate' also matched the boilerplate
        # "Please do not submit a duplicate claim" appended to OTHER denials,
        # and at priority 10 it outranked the real reason (fifth review).
        "(^|[-:;.,(] *)duplicate|(exact|identical) duplicate"
        "|(^|[^a-z])(is|as) (a |an )?duplicate"
        "|already (been )?(paid|processed|adjudicated)",
        10,
    ),
    (
        "29",
        "Timely filing limit has expired",
        "timely_filing",
        "timely filing|filing (limit|deadline)|time limit for filing|untimely"
        "|(filed|submitted) (too )?late",
        11,
    ),
    (
        "31",
        "Patient cannot be identified as an insured of this payer",
        "eligibility",
        "cannot be identified|unable to identify|(patient|member) not found"
        "|(member|subscriber) id (is )?(invalid|not found)",
        12,
    ),
    (
        "27",
        "Services incurred after coverage terminated",
        "eligibility",
        "coverage (was |has )?(terminated|ended|lapsed|inactive)|after coverage"
        "|not eligible|ineligible|not (an )?(active|enrolled) (member|subscriber)"
        # An eligibility FAILURE, not the word: a bare 'eligibility' matched
        # "Member eligibility verified" on authorization and necessity denials
        # and, at priority 13, recoded them as eligibility (fifth review).
        "|eligibility (was |is )?(denied|terminated|ended|lapsed"
        "|not (verified|confirmed|established))"
        "|eligibility (could not|cannot) be (verified|confirmed|established)"
        "|no (active )?eligibility|failed eligibility",
        13,
    ),
    (
        "22",
        "Care may be covered by another payer under coordination of benefits",
        "coordination_of_benefits",
        "coordination of benefits|(^|[^a-z])cob([^a-z]|$)"
        "|other (payer|insurance|carrier) (is )?primary|bill (the )?primary",
        14,
    ),
    (
        "197",
        "Precertification, authorization or notification absent",
        "authorization",
        # An authorization FAILURE, not the word. "Prior authorization obtained;
        # however, not medically necessary" and "Precert on file" name the
        # authorization only to say it was in order, and at priority 20 a bare
        # mention outranked the real reason, the flaw the eligibility rule had
        # (ninth review). The trailing letter check keeps "no authority" out.
        "(^|[^a-z])(no|missing|without|lacks?|lacking|absent|invalid|expired"
        "|requires?|failed to obtain|did not obtain|never obtained)( an?| the"
        "| valid| required| any)* " + _AUTH_TERM + "([^a-z]|$)"
        "|(^|[^a-z])" + _AUTH_TERM + " (was |is |has been )?(not obtained"
        "|never obtained|missing|absent|required|not on file|not received"
        "|not requested|denied|expired|invalid|not approved|not valid)"
        "|not (prior[- ]|pre[- ]?)?authori[sz]ed"
        "|referral (is )?(missing|required|not on file)",
        20,
    ),
    (
        "55",
        "Procedure or treatment deemed experimental or investigational",
        "medical_necessity",
        "experimental|investigational|unproven",
        21,
    ),
    (
        "50",
        "Non-covered because not deemed medically necessary by the payer",
        "medical_necessity",
        "medical(ly)? necess|lack of (medical )?necessity|not (deemed )?medically",
        22,
    ),
    (
        "11",
        "Diagnosis is inconsistent with the procedure",
        "coding_billing",
        "diagnosis (is )?(inconsistent|not consistent)"
        "|(diagnosis|dx) (does not|doesn.?t) (support|match)"
        "|inconsistent with the (procedure|diagnosis)",
        23,
    ),
    (
        "146",
        "Diagnosis invalid for the date of service",
        "coding_billing",
        "invalid (diagnosis|icd|dx)|(diagnosis|icd|dx)( code)? (is )?invalid"
        "|non.?billable (diagnosis|code)|unspecified (diagnosis|code)"
        "|lacks? specificity|insufficient specificity",
        24,
    ),
    (
        "4",
        "Procedure code inconsistent with the modifier, or modifier missing",
        "coding_billing",
        "modifier (is )?(missing|invalid|inconsistent|required|incorrect)"
        "|(missing|invalid|incorrect|inconsistent) modifier",
        25,
    ),
    (
        "97",
        "Service included in the payment for another service (bundled)",
        "bundling",
        "bundl|included in (the )?(payment|allowance)|incidental to"
        "|mutually exclusive|global (period|surgical)",
        26,
    ),
    (
        "119",
        "Benefit maximum for this period has been reached",
        "frequency_benefit_limit",
        "benefit (maximum|max|limit)|maximum (benefit|visits?)|visit limit"
        "|annual (maximum|limit)",
        27,
    ),
    (
        "151",
        "Submitted information does not support this number or frequency of services",
        "frequency_benefit_limit",
        "frequency|too (many|often)"
        "|exceeds? (the )?(allowed|permitted) (number|units|visits)|units exceed",
        28,
    ),
    (
        "204",
        "Service not covered under the current benefit plan",
        "non_covered",
        "not covered under (the )?(current )?(benefit )?plan"
        "|(plan|benefit) exclusion|excluded (benefit|service)",
        29,
    ),
    (
        "252",
        "Additional documentation or attachment required to adjudicate",
        "documentation",
        "(records|documentation|attachment)s? (is |are )?(required|requested"
        "|needed|missing|not received)|(submit|send|provide) (the )?(medical )?"
        "(records|documentation)|additional information (is )?(required|requested)",
        30,
    ),
    (
        "16",
        "Claim lacks information or has a submission or billing error",
        "coding_billing",
        "missing information|incomplete (claim|information|submission)"
        "|lacks information|billing error|submission error"
        "|invalid (procedure|cpt|hcpcs|npi|provider)|missing (npi|provider|procedure)",
        31,
    ),
    (
        "45",
        "Charge exceeds the fee schedule or maximum allowable amount",
        "pricing",
        "exceeds? (the )?(fee schedule|maximum allowable|allowed amount"
        "|contracted rate)|fee schedule",
        32,
    ),
    (
        "96",
        "Non-covered charge",
        "non_covered",
        "non.?covered|not (a )?covered|not payable|no coverage",
        90,
    ),
    (
        "1",
        "Deductible amount (patient responsibility, not a denial)",
        "patient_responsibility",
        "deductible",
        95,
    ),
    (
        "2",
        "Coinsurance amount (patient responsibility, not a denial)",
        "patient_responsibility",
        "coinsurance",
        96,
    ),
    (
        "3",
        "Copayment amount (patient responsibility, not a denial)",
        "patient_responsibility",
        "co.?pay",
        97,
    ),
]

# The closed vocabulary `denial_category` may take ("other" = reason present but
# unmatched). Kept explicit so dashboards/Genie can rely on it.
DENIAL_CATEGORIES = frozenset(
    {
        "duplicate",
        "timely_filing",
        "eligibility",
        "coordination_of_benefits",
        "authorization",
        "medical_necessity",
        "coding_billing",
        "bundling",
        "frequency_benefit_limit",
        "non_covered",
        "documentation",
        "pricing",
        "patient_responsibility",
        "other",
    }
)
