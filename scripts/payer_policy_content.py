"""LakeRCM synthetic payer-policy corpus — pure data, no SDK imports.

Single source of truth for the payer medical-policy documents that back:
  - the Vector Search index (scripts/create_vector_index.py)
  - the agent's `search_payer_policy` retriever tool, which cites them
  - the RetrievalGroundedness / policy-citation scorers

WHY THIS EXISTS:
    The agent could report WHAT was extracted but never WHY a payer would
    accept or deny it. These policies give it retrievable, citable authority
    for medical-necessity, prior-authorization, coding and appeals questions —
    the difference between "this claim was denied" and "this claim was denied
    under Veridane POL-VD-MRI-001, which requires 6 weeks of conservative
    therapy before lumbar MRI."

SYNTHETIC — every policy id, criterion and line of policy text below is
INVENTED for this demo. They are written to be *plausible* (they mirror the
shape of real utilization-management policy: criteria, required documentation,
exclusions, citation label) but they are NOT real payer policy and must never
be presented as such. The payers are fictional too (FICTIONAL_PAYERS below);
the synthetic document generator (synthetic_data/) and the eval fixtures
(agent_app/eval/dataset_gen.py) name the same ones, so retrieval lines up with
the claims. Any resemblance to a real organization is coincidental.
`related_codes` deliberately references the same CPT/HCPCS/ICD-10 codes seeded
by scripts/seed_reference_data.py so the code-grounding and policy-retrieval
demos line up on the same claims.

This is generator/seed CODE (constants), not a committed data fixture — the
same convention as scripts/genie_space_content.py and the DDL constants in
scripts/create_semantic_layer.py.

Schema of each entry (see REQUIRED_KEYS):
    policy_id       stable PK, also the citation anchor
    payer           issuing payer (real name; the policy itself is invented)
    policy_type     medical_necessity | prior_authorization | coding_billing | appeals
    title           short human-readable name
    content         the retrievable policy text (what gets embedded)
    citation_label  exactly how the agent must cite this policy
    effective_date  ISO date the version took effect
    related_codes   comma-separated CPT/HCPCS/ICD-10 codes the policy governs
"""

from __future__ import annotations

REQUIRED_KEYS = frozenset(
    {
        "policy_id",
        "payer",
        "policy_type",
        "title",
        "content",
        "citation_label",
        "effective_date",
        "related_codes",
    }
)

# The payers every synthetic artifact names: this corpus, the eval fixtures and
# the document generator (synthetic_data/). All invented.
FICTIONAL_PAYERS: tuple[str, ...] = (
    "Veridane",
    "Solvara",
    "Kestrel",
    "Oakhollow",
    "Silver Harbor",
)

POLICIES: list[dict] = [
    {
        "policy_id": "POL-VD-MRI-001",
        "payer": "Veridane",
        "policy_type": "medical_necessity",
        "title": "Lumbar Spine MRI — Medical Necessity Criteria",
        "content": (
            "Magnetic resonance imaging of the lumbar spine without contrast is "
            "considered medically necessary when ALL of the following are met: "
            "(1) the member has documented low back pain persisting at least 6 weeks; "
            "(2) the member has completed a trial of conservative therapy including "
            "physical therapy, NSAIDs, or a supervised home exercise program, with "
            "the trial documented in the clinical record; and (3) there is no "
            "clinical improvement, or there is objective progressive neurologic "
            "deficit. The 6-week conservative-therapy requirement is WAIVED when red "
            "flag findings are present: suspected malignancy, suspected spinal "
            "infection, cauda equina syndrome, progressive motor weakness, or recent "
            "significant trauma. Imaging ordered solely for member reassurance, or "
            "repeated within 12 months absent a documented change in clinical status, "
            "is not covered. Claims submitted with an unspecified low back pain "
            "diagnosis that lacks laterality or specificity may be denied for "
            "insufficient diagnostic specificity."
        ),
        "citation_label": "Veridane POL-VD-MRI-001 (Lumbar Spine MRI, eff. 2026-01-01)",
        "effective_date": "2026-01-01",
        "related_codes": "72148, M54.5, M54.50",
    },
    {
        "policy_id": "POL-VD-PA-014",
        "payer": "Veridane",
        "policy_type": "prior_authorization",
        "title": "Advanced Imaging — Prior Authorization Requirements",
        "content": (
            "Prior authorization is REQUIRED before all non-emergent advanced "
            "imaging, including MRI, CT, PET and nuclear cardiology studies. "
            "Authorization requests must include the ordering provider NPI, the "
            "requested CPT code, the working diagnosis coded to the highest "
            "available specificity, and documentation of the conservative therapy "
            "already attempted. Standard determinations are issued within 5 business "
            "days of receipt of a complete request; expedited determinations, "
            "available when delay would jeopardize the member's health, are issued "
            "within 72 hours. Authorizations are valid for 60 days from the approval "
            "date. Advanced imaging performed in an emergency department or during an "
            "inpatient admission is exempt from prior authorization. Services "
            "rendered without a required authorization are denied as an "
            "administrative denial, and the member may not be balance-billed for an "
            "administrative denial attributable to the provider."
        ),
        "citation_label": "Veridane POL-VD-PA-014 (Advanced Imaging Prior Auth, eff. 2026-02-15)",
        "effective_date": "2026-02-15",
        "related_codes": "70551, 72148, 73721",
    },
    {
        "policy_id": "POL-SV-EM-022",
        "payer": "Solvara",
        "policy_type": "coding_billing",
        "title": "Office Visit E/M Level Selection and Documentation",
        "content": (
            "Established-patient office visit levels are selected on either total "
            "medical decision making or total practitioner time on the date of "
            "service. A level-4 established visit requires moderate complexity "
            "decision making or 30 to 39 minutes of total time. A level-3 "
            "established visit requires low complexity decision making or 20 to 29 "
            "minutes. Time-based selection requires the total time to be explicitly "
            "documented in the note; a statement of start and stop times or a stated "
            "total-minutes figure satisfies this. Cloned documentation, meaning "
            "notes substantially identical across encounters, does not support the "
            "billed level and is subject to post-payment recovery. Claims billing a "
            "level-4 or level-5 visit at a frequency materially above specialty peer "
            "norms are routed to pre-payment clinical review for upcoding risk."
        ),
        "citation_label": "Solvara POL-SV-EM-022 (E/M Level Selection, eff. 2026-01-01)",
        "effective_date": "2026-01-01",
        "related_codes": "99213, 99214, 99203, 99204",
    },
    {
        "policy_id": "POL-SV-DEN-031",
        "payer": "Solvara",
        "policy_type": "appeals",
        "title": "Claim Denial Appeal Rights and Filing Deadlines",
        "content": (
            "A provider may appeal an adverse determination within 180 calendar days "
            "of the remittance advice date. A first-level appeal must include the "
            "claim number, the denial reason code being contested, and any clinical "
            "documentation not previously submitted. First-level appeals are decided "
            "within 30 calendar days for pre-service requests and 60 calendar days "
            "for post-service requests. A second-level appeal, available after an "
            "upheld first-level determination, is reviewed by a physician who was "
            "not involved in the original decision and who holds a license in the "
            "relevant specialty. Denials attributable to missing or invalid "
            "diagnosis or procedure codes are corrected through claim resubmission "
            "rather than the appeal process, and resubmission does not consume an "
            "appeal level. Appeals filed after the 180-day deadline are dismissed "
            "as untimely absent documented good cause."
        ),
        "citation_label": "Solvara POL-SV-DEN-031 (Appeal Rights, eff. 2026-03-01)",
        "effective_date": "2026-03-01",
        "related_codes": "",
    },
    {
        "policy_id": "POL-KS-COL-008",
        "payer": "Kestrel",
        "policy_type": "medical_necessity",
        "title": "Colonoscopy — Screening and Diagnostic Coverage",
        "content": (
            "Screening colonoscopy is covered for average-risk members beginning at "
            "age 45, at a frequency of once every 10 years. Members at increased "
            "risk, including those with a first-degree relative diagnosed with "
            "colorectal cancer, a personal history of adenomatous polyps, or "
            "inflammatory bowel disease, are eligible at shorter intervals as "
            "clinically indicated and documented. Diagnostic colonoscopy is covered "
            "without an age restriction when the member presents with rectal "
            "bleeding, iron-deficiency anemia, unexplained weight loss, or a "
            "persistent change in bowel habits. When a screening colonoscopy becomes "
            "therapeutic because a polyp is removed, the claim must be submitted "
            "with the appropriate modifier so member cost-sharing is waived under "
            "preventive-services rules. Prior authorization is not required for "
            "either screening or diagnostic colonoscopy."
        ),
        "citation_label": "Kestrel POL-KS-COL-008 (Colonoscopy Coverage, eff. 2026-01-01)",
        "effective_date": "2026-01-01",
        "related_codes": "45378, D64.9",
    },
    {
        "policy_id": "POL-KS-INJ-017",
        "payer": "Kestrel",
        "policy_type": "medical_necessity",
        "title": "Major Joint Injection — Frequency and Documentation Limits",
        "content": (
            "Aspiration or injection of a major joint is considered medically "
            "necessary for symptomatic osteoarthritis or inflammatory arthropathy "
            "when the member has not responded to at least 4 weeks of conservative "
            "management. Injections to any single joint are limited to 4 per rolling "
            "12-month period. The clinical record must document the joint injected, "
            "laterality, the agent and dosage administered, and the member's "
            "functional response to any prior injection of that joint. Claims "
            "exceeding the frequency limit, or lacking documented laterality where "
            "the procedure code requires it, are denied. Image guidance billed "
            "separately is covered only for joints where blind injection is not the "
            "accepted standard of care, and is not separately payable for the knee."
        ),
        "citation_label": "Kestrel POL-KS-INJ-017 (Major Joint Injection, eff. 2026-04-01)",
        "effective_date": "2026-04-01",
        "related_codes": "20610, M17.11, M25.561",
    },
    {
        "policy_id": "POL-OK-LAB-005",
        "payer": "Oakhollow",
        "policy_type": "coding_billing",
        "title": "Routine Laboratory Panels — Bundling and Frequency",
        "content": (
            "A comprehensive metabolic panel and a lipid panel billed on the same "
            "date of service for a routine preventive encounter are both payable. "
            "Individual component chemistry tests billed separately on the same date "
            "as a panel that includes them are bundled into the panel and are not "
            "separately reimbursed; this is an unbundling edit and is applied "
            "pre-payment. Hemoglobin A1c is covered up to 4 times per rolling 12 "
            "months for members with a diabetes diagnosis, and up to twice per 12 "
            "months for members with documented prediabetes. A lipid panel for a "
            "member on stable lipid-lowering therapy is covered annually. Claims for "
            "panel testing that lack a supporting diagnosis, or that repeat a panel "
            "inside the stated frequency window without a documented change in "
            "clinical status, are denied as not medically necessary."
        ),
        "citation_label": "Oakhollow POL-OK-LAB-005 (Routine Lab Panels, eff. 2026-01-01)",
        "effective_date": "2026-01-01",
        "related_codes": "80053, 80061, 83036, 85025, E11.9, E78.5",
    },
    {
        "policy_id": "POL-OK-SPEC-012",
        "payer": "Oakhollow",
        "policy_type": "prior_authorization",
        "title": "Specialist Referral Requirements",
        "content": (
            "Members enrolled in a gatekeeper plan require a referral from their "
            "designated primary care provider before a specialist consultation is "
            "covered. A referral is valid for 90 days from issuance and covers up to "
            "3 visits to the named specialist unless a different visit count is "
            "specified. Referrals are not required for obstetric and gynecologic "
            "care, behavioral health, or any emergency service. Self-referred "
            "specialist visits under a gatekeeper plan are denied, and this denial "
            "is a member-liability denial only where the member was given advance "
            "written notice. Retroactive referrals may be issued within 30 days of "
            "the date of service where the primary care provider attests the "
            "referral was clinically intended and the omission was administrative."
        ),
        "citation_label": "Oakhollow POL-OK-SPEC-012 (Specialist Referral, eff. 2026-02-01)",
        "effective_date": "2026-02-01",
        "related_codes": "99203, 99204",
    },
    {
        "policy_id": "POL-SH-SPEC-002",
        "payer": "Silver Harbor",
        "policy_type": "coding_billing",
        "title": "Diagnosis Code Specificity and Unspecified-Code Denials",
        "content": (
            "Claims must be submitted with the ICD-10-CM diagnosis code carried to "
            "the highest level of specificity supported by the clinical "
            "documentation. A code that is a non-billable parent or header code is "
            "rejected at intake and does not constitute a clean claim; the claim is "
            "returned for correction rather than adjudicated. Where a code set "
            "provides laterality, a code lacking laterality is denied when the "
            "clinical documentation establishes a side. Unspecified codes remain "
            "payable when the documentation genuinely does not support greater "
            "specificity, such as an initial encounter before diagnostic workup "
            "completes, and the record reflects that limitation. A pattern of "
            "unspecified coding materially above peer norms may trigger a "
            "documentation review. Correcting a rejected non-billable code and "
            "resubmitting does not count as an appeal."
        ),
        "citation_label": "Silver Harbor POL-SH-SPEC-002 (Code Specificity, eff. 2026-01-01)",
        "effective_date": "2026-01-01",
        "related_codes": "M54.5, M54.50, J45.909, I10",
    },
    {
        "policy_id": "POL-SH-AWV-009",
        "payer": "Silver Harbor",
        "policy_type": "medical_necessity",
        "title": "Annual Wellness Visit — Eligibility and Content",
        "content": (
            "A subsequent annual wellness visit is covered once per 12-month period, "
            "measured from the month of the last such visit rather than the calendar "
            "year. The visit must include an update to the member's health risk "
            "assessment, a review of current medications and providers, screening "
            "for cognitive impairment, and an updated written personalized "
            "prevention plan. An annual wellness visit is not a problem-oriented "
            "evaluation and management service; when a separately identifiable "
            "problem is addressed at the same encounter, the problem-oriented visit "
            "may be billed in addition with the appropriate modifier and supporting "
            "documentation for each service. Claims billing an annual wellness visit "
            "inside the 12-month window are denied as a frequency-limit denial, and "
            "the member is not liable."
        ),
        "citation_label": "Silver Harbor POL-SH-AWV-009 (Annual Wellness Visit, eff. 2026-01-01)",
        "effective_date": "2026-01-01",
        "related_codes": "G0439, Z00.00",
    },
    {
        "policy_id": "POL-VD-DRUG-026",
        "payer": "Veridane",
        "policy_type": "medical_necessity",
        "title": "Office-Administered Injectable Analgesics",
        "content": (
            "Injectable ketorolac tromethamine administered in the office setting is "
            "covered for acute moderate to severe pain when an oral NSAID is "
            "contraindicated or has failed, and the clinical record documents that "
            "rationale. Total duration of ketorolac therapy across all routes must "
            "not exceed 5 days, and the claim must report the administered dosage in "
            "billable units consistent with the HCPCS descriptor. Injectable vitamin "
            "B-12 is covered for documented deficiency, pernicious anemia, or a "
            "malabsorption condition; it is not covered for fatigue absent a "
            "documented deficiency. Units billed in excess of the administered "
            "dosage are recovered post-payment. An office visit billed on the same "
            "date is separately payable only when a distinct evaluation and "
            "management service is documented beyond the injection itself."
        ),
        "citation_label": "Veridane POL-VD-DRUG-026 (Office Injectables, eff. 2026-05-01)",
        "effective_date": "2026-05-01",
        "related_codes": "J1885, J3420, D64.9",
    },
    {
        "policy_id": "POL-SV-ELIG-040",
        "payer": "Solvara",
        "policy_type": "coding_billing",
        "title": "Eligibility Verification and Coordination of Benefits",
        "content": (
            "Providers are expected to verify member eligibility and benefits on or "
            "within 3 business days before the date of service. Where a member holds "
            "more than one coverage, the primary payer is determined under standard "
            "coordination-of-benefits order of precedence, and the secondary claim "
            "must be submitted with the primary payer's remittance detail attached. "
            "A claim submitted to the secondary payer without primary remittance "
            "detail is denied pending that information. Claims for services "
            "rendered on a date the member was not enrolled are denied as a "
            "member-not-eligible denial and are not appealable on clinical grounds; "
            "the remedy is to bill the correct payer or the member. Retroactive "
            "enrollment changes are honored for 90 days, and clean claims affected "
            "by a retroactive change are reprocessed without provider resubmission."
        ),
        "citation_label": "Solvara POL-SV-ELIG-040 (Eligibility and COB, eff. 2026-03-15)",
        "effective_date": "2026-03-15",
        "related_codes": "",
    },
    {
        "policy_id": "POL-KS-RESP-019",
        "payer": "Kestrel",
        "policy_type": "medical_necessity",
        "title": "Chest Imaging for Respiratory Complaints",
        "content": (
            "A two-view chest radiograph is covered for members presenting with "
            "acute cough accompanied by fever, abnormal lung findings on "
            "examination, hemoptysis, or clinical suspicion of pneumonia. Routine "
            "chest radiography for uncomplicated acute bronchitis or acute "
            "pharyngitis is not covered, as imaging does not alter management in "
            "those presentations. For members with chronic obstructive pulmonary "
            "disease or asthma, chest imaging is covered at an acute exacerbation or "
            "where a complication is suspected, and is not covered for routine "
            "interval monitoring of stable disease. Prior authorization is not "
            "required for plain chest radiography. Claims paired only with an acute "
            "bronchitis or pharyngitis diagnosis and no documented complicating "
            "finding are denied as not medically necessary."
        ),
        "citation_label": "Kestrel POL-KS-RESP-019 (Chest Imaging, eff. 2026-02-01)",
        "effective_date": "2026-02-01",
        "related_codes": "71046, J20.9, J02.9, J44.9, J45.909",
    },
    {
        "policy_id": "POL-OK-PT-021",
        "payer": "Oakhollow",
        "policy_type": "prior_authorization",
        "title": "Outpatient Physical Therapy — Visit Authorization",
        "content": (
            "The first 12 outpatient physical therapy visits per condition per "
            "calendar year do not require prior authorization. Visits beyond 12 "
            "require authorization supported by a current plan of care, objective "
            "functional measures showing interval improvement, and the projected "
            "additional visit count. Therapeutic exercise is billed in 15-minute "
            "increments; billed units must match the documented direct one-on-one "
            "treatment time, and time spent on unsupervised or group activity is not "
            "billable as one-on-one therapeutic exercise. Maintenance therapy, "
            "meaning treatment where no further functional improvement is expected, "
            "is not covered. Claims for visits beyond the authorized count are "
            "denied as exceeding authorization, and the provider may appeal with "
            "interval functional documentation."
        ),
        "citation_label": "Oakhollow POL-OK-PT-021 (Outpatient PT, eff. 2026-04-15)",
        "effective_date": "2026-04-15",
        "related_codes": "97110, M54.50, M25.561",
    },
    {
        "policy_id": "POL-SH-ECG-015",
        "payer": "Silver Harbor",
        "policy_type": "medical_necessity",
        "title": "Electrocardiogram — Covered Indications",
        "content": (
            "A routine electrocardiogram with interpretation and report is covered "
            "when the member presents with chest pain, palpitations, syncope, "
            "dyspnea, or a known arrhythmia requiring assessment, and for "
            "preoperative evaluation where the planned procedure and the member's "
            "cardiac risk profile support it. Screening electrocardiography in an "
            "asymptomatic member without cardiac risk factors is not covered, except "
            "as part of the one-time initial preventive physical examination. The "
            "claim must include the interpretation and written report to be payable "
            "at the global rate; tracing performed without a documented "
            "interpretation is payable only at the technical component. Serial "
            "electrocardiograms on the same date are covered where a documented "
            "change in symptoms justifies repeat testing."
        ),
        "citation_label": "Silver Harbor POL-SH-ECG-015 (Electrocardiogram, eff. 2026-01-01)",
        "effective_date": "2026-01-01",
        "related_codes": "93000, R07.9, I48.91, I25.10",
    },
]
