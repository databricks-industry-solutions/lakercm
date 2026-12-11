# Synthetic claims documents

The documents LakeRCM processes in a demo come from here. The notebook
[`generate_documents.py`](generate_documents.py) writes realistic, entirely
fictional PDFs into the pipeline's input volume:

| Document | The classifier label it should get |
|---|---|
| Specialist referral | `referral_workqueue` |
| Prior authorization request | `prior_authorization` |
| Notice of claim denial | `denial_management` |
| Explanation of benefits | `explanation_of_benefits` |
| Laboratory report | `lab_results` |
| Clinical progress note | `clinical_notes` |

## How a document is made

1. **The facts come from code** ([`docgen.py`](docgen.py)).
   - People, clinics and addresses come from [Faker](https://faker.readthedocs.io/).
   - Provider NPIs deliberately fail the NPI check digit, so none can belong
     to a real provider.
   - Payers are the fictional ones in `scripts/payer_policy_content.py`:
     Veridane, Solvara, Kestrel, Oakhollow and Silver Harbor.
   - Diagnosis and procedure codes come from the reference sets the pipeline
     validates against.
   - Prior authorizations and denials are built around one of those payers'
     policies, and a denial gives a CARC reason that fits the policy and that
     the pipeline's denial coder maps back to its code.
2. **Some documents are hard on purpose.** About 30% carry one deliberate
   problem, so they land in the review queue instead of being auto-verified:
   - a non-billable diagnosis code;
   - an OCR-style malformed code;
   - a missing member ID.
3. **Claude Opus 5.5 writes the narrative.** `databricks-claude-opus-5-5` on the
   Foundation Model APIs writes the reason for referral, the clinical
   justification, the denial rationale and the rest, around the facts it is
   given. A reply is rejected and retried if it isn't well-formed JSON or if it
   names a real insurer.
4. **Ground truth is kept.** Each document gets a row in
   `<catalog>.<schema>.synthetic_document_manifest`: its expected label, payer,
   codes, identifiers and the problem it was given. You can score extraction
   and classification against it.

Every page carries a footer saying it is synthetic and that every name and
identifier is fictional.

## Run it

**As a job.** The jobs bundle deploys `lakercm-generate-synthetic-documents`
(add `_dev` on the dev target). Run it from the Jobs page, or:

```bash
databricks bundle run lakercm_generate_synthetic_documents -t dev -C bundles/jobs
```

It runs every day at 06:00 New York time on prod (the schedule is paused on
dev, like the other cost-gating jobs), and on demand on either target. Each run
writes 20 documents with the generator's own mix (`DEFAULT_MIX`, and
`DEFAULT_REVIEW_SHARE` = 0.3 with a deliberate problem) and a new seed,
records them in the manifest, then runs `lakercm-documents-refresh` on them as
its `ingest` task: pipeline, analytics and document chunks. Change `count` or
`review_share` in the run's parameters.

Growth is capped, not aged out. The `synthetic_cap` bundle variable (3000; off
on dev, where QA's end-to-end test uses this job) is the most synthetic
documents the job writes in all, counted by file name across the manifest,
the input volume and the archive volume ([`corpus.py`](corpus.py)). A run
writes at most what is left under the cap. At the cap it writes nothing, says
so in its output and its task values, and still succeeds. To go on past it,
raise the variable. If the count can't be taken (the manifest can't be read,
or either volume can't be listed, even because it doesn't exist), the run
fails before writing anything, and the `generate` task emails
`notifications_email`.

**As a notebook.** Open `synthetic_data/generate_documents.py` in the workspace,
set the `catalog` and `schema` widgets, and run it.

The reviewer app lists a document once it has been through the pipeline, as
long as the Lakebase synced table `gold_extraction_labels_sync` exists.
Otherwise, the schema's owner can download a
few PDFs from the volume and upload them on the **Reviewer** page. Only the
owner and the apps' own service principals can read the document volumes:
other workspace users have no `READ_VOLUME` there.

## The synthetic EHR

The same job's first task, `ehr_generate`, runs
[`generate_ehr.py`](generate_ehr.py). It writes a fictional patient population
and its chart as FHIR R4 Bulk Data NDJSON into the `ehr_input` volume, at
`fhir/<batch_id>/<ResourceType>.ndjson`. That's one file per type for Patient,
Practitioner, PractitionerRole, Organization, InsurancePlan, Coverage,
EpisodeOfCare, Encounter, Condition, Procedure, MedicationRequest and
Observation. Every resource is tagged `HTEST` (test data).

- **The facts come from code** ([`ehrgen.py`](ehrgen.py)), with no model call.
  Diagnosis and procedure codes come from the same reference sets as the
  documents. LOINC and RxNorm codes come from `scripts/ehr_reference_content.py`.
  Payers and their 15 plans (PPO, HMO and EPO for each) come from
  `scripts/claims_reference_content.py`. NPIs, member IDs and random surrogate
  keys come from [`identifiers.py`](identifiers.py), the helpers `docgen.py`
  uses too.
- **The model follows Synthea's shape.** It has chronic and acute condition
  modules, encounters per patient-year by class, and 11 care pathways tied to
  the payer policies, each with compliant and non-compliant variants. The age
  mix, female share, encounter rates and chronic prevalence are calibrated on
  aggregates of the Databricks RWE Synthea set (CC BY 4.0, see NOTICE.md).
  Shares marked as assumptions stay
  assumptions.
- **Ground truth is kept.** `synthetic_ehr_manifest` gets one row per batch and
  type: `line_count` (every line written) and `new_count` (ids first emitted in
  that batch). `synthetic_ehr_pathways` gets one row per care-pathway instance,
  with its variant and evidence. Neither table is granted to readers.
- **One population per environment.** The first run builds 1,000 adults with 18
  months of history (about 5,700 encounters and 62 MB of NDJSON). Later runs add
  one day of activity, read from the gold EHR tables. Until those tables exist,
  a run after the population writes nothing, says so and succeeds. If a
  population was written but gold holds none of it, the run fails rather than
  build a second one.
- **Capped like the documents.** `ehr_cap` (60,000 encounters; off on dev) is
  counted from the manifest. At the cap a run writes nothing and succeeds.
- The same population seed and run date give byte-identical NDJSON. The task
  reads no `count` or `review_share`: those parameters belong to the documents.

## Dependencies

[`requirements.txt`](requirements.txt) pins every package the notebooks
install: databricks-sdk (Apache-2.0), Faker (MIT) and reportlab (BSD). The
model is set by the `synthetic_data_model` bundle variable (default
`databricks-claude-opus-5-5`). Any Foundation Model chat endpoint works; the
public-release policy lists Llama 4 (`databricks-llama-4-maverick`) among the
approved generators, so a release built on another model says so in its
acknowledgements.
