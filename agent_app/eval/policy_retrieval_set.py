"""Labeled payer-policy retrieval questions for the backend gate.

Every question names the ONE policy a correct retrieval must return
(`expected`). The gate (eval/policy_retrieval_gate.py) runs each through
`agent.tools._retrieve_policy_documents` on both backends and scores hit@1 and
hit@4 against it. Pure data; no imports from the app.

Kinds, so a regression can be located:
  direct      the payer and the topic, the way the tool docstring asks
  paraphrase  no payer name and different wording from the policy text, so a
              hit can't come from shared words
  code_only   a bare CPT/HCPCS code (one each policy lists alone, where it has one)
  two_payer   the same kind of service or rule at another payer's policy; the
              payer name is what tells them apart

`also_relevant` lists policies that share a code or a topic with the question.
They're shown in the report, but only `expected` counts as a hit.

Questions are written against scripts/payer_policy_content.POLICIES, which is
synthetic (every payer and policy is invented). agent_app/tests/
test_policy_retrieval_set.py pins the ids to the corpus and the kinds to their
rules.
"""

from __future__ import annotations

QUESTIONS: list[dict] = [
    # --- POL-VD-MRI-001 Veridane lumbar MRI ---------------------------------
    {
        "qid": "mri-direct",
        "query": "Veridane medical necessity criteria for lumbar spine MRI 72148",
        "expected": "POL-VD-MRI-001",
        "kind": "direct",
        "also_relevant": ["POL-VD-PA-014"],
    },
    {
        "qid": "mri-para",
        "query": (
            "How many weeks of conservative treatment are needed before imaging "
            "the lower back, and when is that requirement waived?"
        ),
        "expected": "POL-VD-MRI-001",
        "kind": "paraphrase",
    },
    {
        "qid": "mri-two-payer",
        "query": (
            "Veridane denial of a lumbar MRI billed with an unspecified low back "
            "pain diagnosis"
        ),
        "expected": "POL-VD-MRI-001",
        "kind": "two_payer",
        "also_relevant": ["POL-SH-SPEC-002"],
    },
    # --- POL-VD-PA-014 Veridane advanced imaging prior auth ------------------
    {
        "qid": "pa-direct",
        "query": "Veridane prior authorization requirements for advanced imaging",
        "expected": "POL-VD-PA-014",
        "kind": "direct",
    },
    {
        "qid": "pa-para",
        "query": (
            "How long does an approved authorization for a CT or MRI scan stay "
            "valid, and how fast is an urgent determination?"
        ),
        "expected": "POL-VD-PA-014",
        "kind": "paraphrase",
    },
    {
        "qid": "pa-code",
        "query": "70551",
        "expected": "POL-VD-PA-014",
        "kind": "code_only",
    },
    {
        "qid": "pa-two-payer",
        "query": (
            "Veridane: what conservative therapy documentation goes in an imaging "
            "authorization request?"
        ),
        "expected": "POL-VD-PA-014",
        "kind": "two_payer",
        "also_relevant": ["POL-VD-MRI-001"],
    },
    # --- POL-SV-EM-022 Solvara E/M level selection ---------------------------
    {
        "qid": "em-direct",
        "query": "Solvara office visit E/M level selection and documentation rules",
        "expected": "POL-SV-EM-022",
        "kind": "direct",
    },
    {
        "qid": "em-para",
        "query": (
            "How many minutes of total time support a level-4 established patient "
            "visit when billing by time?"
        ),
        "expected": "POL-SV-EM-022",
        "kind": "paraphrase",
    },
    {
        "qid": "em-code",
        "query": "99214",
        "expected": "POL-SV-EM-022",
        "kind": "code_only",
    },
    # --- POL-SV-DEN-031 Solvara appeal rights --------------------------------
    {
        "qid": "den-direct",
        "query": "Solvara claim denial appeal filing deadline",
        "expected": "POL-SV-DEN-031",
        "kind": "direct",
    },
    {
        "qid": "den-para",
        "query": (
            "How many days after the remittance advice can a provider contest an "
            "adverse determination, and who reviews the second level?"
        ),
        "expected": "POL-SV-DEN-031",
        "kind": "paraphrase",
    },
    {
        "qid": "den-resubmit",
        "query": (
            "Solvara: is a denial for an invalid procedure code fixed by appeal or "
            "by resubmitting the claim?"
        ),
        "expected": "POL-SV-DEN-031",
        "kind": "direct",
        "also_relevant": ["POL-SH-SPEC-002"],
    },
    # --- POL-KS-COL-008 Kestrel colonoscopy ----------------------------------
    {
        "qid": "col-direct",
        "query": "Kestrel colonoscopy screening coverage age and frequency",
        "expected": "POL-KS-COL-008",
        "kind": "direct",
    },
    {
        "qid": "col-para",
        "query": (
            "At what age is a screening scope of the colon covered for an "
            "average-risk member, and how often?"
        ),
        "expected": "POL-KS-COL-008",
        "kind": "paraphrase",
    },
    {
        "qid": "col-code",
        "query": "45378",
        "expected": "POL-KS-COL-008",
        "kind": "code_only",
    },
    {
        "qid": "col-two-payer-pa",
        "query": "Kestrel: does a colonoscopy need prior authorization?",
        "expected": "POL-KS-COL-008",
        "kind": "two_payer",
        "also_relevant": ["POL-VD-PA-014"],
    },
    {
        "qid": "col-two-payer-modifier",
        "query": (
            "Kestrel modifier when a screening colonoscopy turns therapeutic "
            "because a polyp is removed"
        ),
        "expected": "POL-KS-COL-008",
        "kind": "two_payer",
        "also_relevant": ["POL-SH-AWV-009"],
    },
    # --- POL-KS-INJ-017 Kestrel major joint injection ------------------------
    {
        "qid": "inj-direct",
        "query": "Kestrel major joint injection frequency limit",
        "expected": "POL-KS-INJ-017",
        "kind": "direct",
    },
    {
        "qid": "inj-para",
        "query": (
            "How many knee shots are allowed in a rolling year, and is ultrasound "
            "guidance paid separately for the knee?"
        ),
        "expected": "POL-KS-INJ-017",
        "kind": "paraphrase",
    },
    {
        "qid": "inj-code",
        "query": "20610",
        "expected": "POL-KS-INJ-017",
        "kind": "code_only",
    },
    # --- POL-OK-LAB-005 Oakhollow lab panels ---------------------------------
    {
        "qid": "lab-direct",
        "query": "Oakhollow laboratory panel bundling and frequency rules",
        "expected": "POL-OK-LAB-005",
        "kind": "direct",
    },
    {
        "qid": "lab-para",
        "query": (
            "How often is an A1c test covered for someone with diabetes compared "
            "with prediabetes?"
        ),
        "expected": "POL-OK-LAB-005",
        "kind": "paraphrase",
    },
    {
        "qid": "lab-code",
        "query": "83036",
        "expected": "POL-OK-LAB-005",
        "kind": "code_only",
    },
    # --- POL-OK-SPEC-012 Oakhollow specialist referral -----------------------
    {
        "qid": "ref-direct",
        "query": "Oakhollow specialist referral requirements for a gatekeeper plan",
        "expected": "POL-OK-SPEC-012",
        "kind": "direct",
    },
    {
        "qid": "ref-para",
        "query": (
            "Does a member need a note from their primary doctor before seeing a "
            "specialist, and how long is it good for?"
        ),
        "expected": "POL-OK-SPEC-012",
        "kind": "paraphrase",
    },
    {
        "qid": "ref-retro",
        "query": "Oakhollow retroactive referral after the specialist visit",
        "expected": "POL-OK-SPEC-012",
        "kind": "direct",
    },
    # --- POL-SH-SPEC-002 Silver Harbor code specificity ----------------------
    {
        "qid": "spec-direct",
        "query": "Silver Harbor diagnosis code specificity and unspecified code denials",
        "expected": "POL-SH-SPEC-002",
        "kind": "direct",
    },
    {
        "qid": "spec-para",
        "query": (
            "Is a claim with a non-billable header diagnosis code rejected or "
            "adjudicated, and does correcting it count as an appeal?"
        ),
        "expected": "POL-SH-SPEC-002",
        "kind": "paraphrase",
        "also_relevant": ["POL-SV-DEN-031"],
    },
    {
        "qid": "spec-two-payer",
        "query": "Silver Harbor denial for a diagnosis code missing laterality",
        "expected": "POL-SH-SPEC-002",
        "kind": "two_payer",
        "also_relevant": ["POL-KS-INJ-017", "POL-VD-MRI-001"],
    },
    # --- POL-SH-AWV-009 Silver Harbor annual wellness visit ------------------
    {
        "qid": "awv-direct",
        "query": "Silver Harbor annual wellness visit frequency and required content",
        "expected": "POL-SH-AWV-009",
        "kind": "direct",
    },
    {
        "qid": "awv-para",
        "query": (
            "Can a problem-focused visit be billed at the same encounter as the "
            "yearly prevention visit?"
        ),
        "expected": "POL-SH-AWV-009",
        "kind": "paraphrase",
    },
    {
        "qid": "awv-code",
        "query": "G0439",
        "expected": "POL-SH-AWV-009",
        "kind": "code_only",
    },
    # --- POL-VD-DRUG-026 Veridane office injectables -------------------------
    {
        "qid": "drug-direct",
        "query": "Veridane office-administered ketorolac injection coverage",
        "expected": "POL-VD-DRUG-026",
        "kind": "direct",
    },
    {
        "qid": "drug-para",
        "query": "Is a B12 shot covered for tiredness without a documented deficiency?",
        "expected": "POL-VD-DRUG-026",
        "kind": "paraphrase",
    },
    {
        "qid": "drug-code",
        "query": "J1885",
        "expected": "POL-VD-DRUG-026",
        "kind": "code_only",
    },
    {
        "qid": "drug-two-payer",
        "query": "Veridane: office visit billed on the same date as an injection",
        "expected": "POL-VD-DRUG-026",
        "kind": "two_payer",
        "also_relevant": ["POL-SV-EM-022"],
    },
    # --- POL-SV-ELIG-040 Solvara eligibility and COB -------------------------
    {
        "qid": "elig-direct",
        "query": "Solvara eligibility verification and coordination of benefits",
        "expected": "POL-SV-ELIG-040",
        "kind": "direct",
    },
    {
        "qid": "elig-para",
        "query": (
            "What happens to a claim sent to the secondary insurer without the "
            "primary payer's remittance?"
        ),
        "expected": "POL-SV-ELIG-040",
        "kind": "paraphrase",
    },
    {
        "qid": "elig-para-2",
        "query": (
            "Can a denial because the patient was not enrolled on the date of "
            "service be appealed on clinical grounds?"
        ),
        "expected": "POL-SV-ELIG-040",
        "kind": "paraphrase",
        "also_relevant": ["POL-SV-DEN-031"],
    },
    # --- POL-KS-RESP-019 Kestrel chest imaging -------------------------------
    {
        "qid": "resp-direct",
        "query": "Kestrel chest x-ray coverage for cough and suspected pneumonia",
        "expected": "POL-KS-RESP-019",
        "kind": "direct",
    },
    {
        "qid": "resp-para",
        "query": "Is a chest radiograph covered for uncomplicated acute bronchitis?",
        "expected": "POL-KS-RESP-019",
        "kind": "paraphrase",
    },
    {
        "qid": "resp-code",
        "query": "71046",
        "expected": "POL-KS-RESP-019",
        "kind": "code_only",
    },
    {
        "qid": "resp-two-payer",
        "query": "Kestrel prior authorization for plain chest imaging",
        "expected": "POL-KS-RESP-019",
        "kind": "two_payer",
        "also_relevant": ["POL-VD-PA-014"],
    },
    # --- POL-OK-PT-021 Oakhollow outpatient PT -------------------------------
    {
        "qid": "pt-direct",
        "query": "Oakhollow outpatient physical therapy visit authorization",
        "expected": "POL-OK-PT-021",
        "kind": "direct",
    },
    {
        "qid": "pt-para",
        "query": (
            "How many rehab visits per condition are allowed before approval is "
            "needed, and how are exercise units counted?"
        ),
        "expected": "POL-OK-PT-021",
        "kind": "paraphrase",
    },
    {
        "qid": "pt-code",
        "query": "97110",
        "expected": "POL-OK-PT-021",
        "kind": "code_only",
    },
    {
        "qid": "pt-two-payer",
        "query": (
            "Oakhollow appeal when physical therapy visits exceed the authorized "
            "count"
        ),
        "expected": "POL-OK-PT-021",
        "kind": "two_payer",
        "also_relevant": ["POL-SV-DEN-031"],
    },
    # --- POL-SH-ECG-015 Silver Harbor electrocardiogram ----------------------
    {
        "qid": "ecg-direct",
        "query": "Silver Harbor electrocardiogram covered indications",
        "expected": "POL-SH-ECG-015",
        "kind": "direct",
    },
    {
        "qid": "ecg-para",
        "query": (
            "Is a screening EKG covered for a patient with no symptoms and no "
            "cardiac risk factors?"
        ),
        "expected": "POL-SH-ECG-015",
        "kind": "paraphrase",
    },
    {
        "qid": "ecg-code",
        "query": "93000",
        "expected": "POL-SH-ECG-015",
        "kind": "code_only",
    },
    {
        "qid": "awv-two-payer-modifier",
        "query": (
            "Silver Harbor modifier for a problem visit at the same encounter as "
            "a wellness visit"
        ),
        "expected": "POL-SH-AWV-009",
        "kind": "two_payer",
        "also_relevant": ["POL-KS-COL-008"],
    },
]

KINDS = ("direct", "paraphrase", "code_only", "two_payer")
