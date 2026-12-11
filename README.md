<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/lakercm-logo-dark.svg">
    <img src="assets/lakercm-logo.svg" alt="LakeRCM" width="440">
  </picture>
</p>

<p align="center">
  <a href="https://www.databricks.com/solutions/accelerators"><img alt="Databricks Solution Accelerator" src="https://img.shields.io/badge/Databricks-Solution_Accelerator-FF3621?style=for-the-badge&logo=databricks"></a>
  <img alt="Version 0.2.0" src="https://img.shields.io/badge/version-0.2.0-1B3139?style=for-the-badge">
</p>

## Overview

LakeRCM is a revenue cycle management accelerator on Databricks. It reads claims documents as they arrive, checks every diagnosis and procedure code against reference code sets, and sends only the uncertain documents to a clinician, who reviews them next to an agent that answers from the payer's policy and cites it. Alongside the documents it ingests a synthetic EHR (FHIR R4) and a synthetic remittance feed, and a Genie space explains denial trends and their root causes. This is v0.2.0.

Most denials are avoidable. Usually a code wasn't billable or a prior authorization was missing, and the fact that would have caught it was already sitting in a document or a payer policy. LakeRCM keeps the documents, code sets and payer policies on one governed data plane, so the pipeline can check every code and the reviewer can check the policy before the claim goes out. Reviewer decisions land there too, and the agent learns from them.

## How it works

1. A PDF or image lands in a Unity Catalog volume. A Lakeflow pipeline parses it with `ai_parse_document`, labels the document type with `ai_classify`, and pulls out the patient, payer, dates and codes with `ai_extract`.
2. The pipeline marks each ICD-10-CM and CPT/HCPCS code valid, invalid or non-billable, and maps denial reasons to CARC codes.
3. It scores the document by blending four confidence signals: extraction 50%, classification 20%, parsing 15% and completeness 15%. A document scoring 0.92 or higher is auto-verified unless it has an invalid or non-billable code or no member ID. Everything else goes to the review queue with its reasons recorded.
4. In the reviewer app, a clinician sees the extraction next to the source page. A LangGraph agent answers questions about the document, typed or dictated, and cites the payer-policy passage behind each answer. A knowledge graph links the document to its patient, payer, codes and policy; click a node to see the other documents that share it.
5. Lakebase Postgres stores the verdict, and Lakehouse Sync streams it back to Unity Catalog. From there it feeds the audit trail, the metric views, a Genie space, an AI/BI dashboard and SQL alerts.
6. A second pipeline ingests the synthetic EHR, FHIR R4 Bulk Data NDJSON for patients, coverage, encounters, conditions, procedures, medications and observations, into bronze, silver and gold tables. PHI-bearing columns are exposed only through secure views, and each encounter is tied to its claim.
7. A third pipeline turns a synthetic remittance feed (claim lines, 835-style adjudications and appeals for five fictional payers) into denial facts. Metric views and trusted SQL functions over them feed the **LakeRCM Denials & Root Cause** Genie space, which breaks a denial trend down by payer, reason and service line, finds emerging shifts and points to the denials that can be overturned.
8. MLflow traces every agent turn, and reviewer feedback plus scheduled LLM judges score them. GEPA proposes prompt changes, and a new prompt ships only if it beats the current one on held-out data: a composite gain of at least 0.02, no drop in safety, at least 20 paired examples, and a bootstrap confidence interval above zero.

## Architecture

<p align="center">
  <img src="assets/architecture.svg" width="100%" alt="LakeRCM architecture: lakehouse intelligence parses, checks and scores each document; operational insights routes it to auto-verification or a clinician in the reviewer app, backed by Lakebase and the agent; the learning loop syncs reviews back for analytics and Genie and improves the agent through MLflow evaluation and gated GEPA prompt optimization, all on one Unity Catalog data plane.">
</p>

The pipelines, both apps, the agent's tools, the analytics and the evaluations all read the same Unity Catalog tables, so nothing gets copied out for reporting or training.

Lakebase Postgres is the operational database for both apps. It holds one review record per document, the agent's checkpoints and long-term memory (`PostgresSaver`, and `PostgresStore` with pgvector), and a hybrid document index that merges pgvector and full-text results with reciprocal-rank fusion. A synced table keeps it current with the gold extraction table, and Lakehouse Sync streams reviews back the other way. Neither direction needs an ETL job.

| Databricks capability | Used for |
|---|---|
| [Lakeflow Spark Declarative Pipelines](https://docs.databricks.com/aws/en/ldp/) + [AI Functions](https://docs.databricks.com/aws/en/large-language-models/ai-functions) | Parse, classify, extract and validate documents in a streaming medallion pipeline |
| [Unity Catalog](https://docs.databricks.com/en/data-governance/unity-catalog/index.html) | Governs the volumes, tables and models; masks PHI per persona; hosts the metric views |
| [Lakebase](https://docs.databricks.com/aws/en/oltp/) | Postgres for the apps: reviews, audit trail, conversations, agent memory and hybrid document search |
| [Databricks Apps](https://docs.databricks.com/aws/en/dev-tools/databricks-apps/) | Hosts the reviewer app and the agent. Each runs as its own service principal and takes the signed-in user's identity from the headers Databricks Apps forwards |
| [Vector Search](https://docs.databricks.com/aws/en/ai-search/ai-search) | Retrieves the payer-policy passages the agent cites |
| [AI Gateway](https://docs.databricks.com/aws/en/ai-gateway/) + [Foundation Model APIs](https://docs.databricks.com/aws/en/machine-learning/foundation-model-apis/) | Serves the agent's models behind one endpoint with traffic splitting, fallback and a payload table |
| [MLflow 3](https://docs.databricks.com/aws/en/mlflow3/genai/) | Tracing, human feedback, review queues, scheduled judges, evaluation and the prompt registry |
| [Genie](https://docs.databricks.com/aws/en/genie/) + [AI/BI dashboards](https://docs.databricks.com/aws/en/dashboards/) | Plain-English analytics, dashboards and alerts, including the denials root-cause space |
| [Metric views](https://docs.databricks.com/aws/en/metric-views/) | Governed review, coding and denial measures that Genie and the dashboards share |
| [Declarative Automation Bundles](https://docs.databricks.com/aws/en/dev-tools/bundles/) | Declare everything above as code, per target |

## Repository layout

```
bundles/          One bundle per domain, deployed in order; there is no root databricks.yml
pipelines/        Lakeflow pipeline SQL: documents (bronze, silver, gold), ehr/ and denials/
reviewer_app/     Reviewer app: FastAPI backend, React frontend, database migrations
agent_app/        LangGraph agent app, with its evaluation and prompt-optimization code
jobs/             Evaluation, dataset curation, GEPA and prompt-promotion jobs
scripts/          Deploy orchestration and provisioning steps
synthetic_data/   Generators for the fictional documents and the synthetic EHR
infra/ai_gateway/ Terraform for the agent's model service, out of the deploy path (bundles/ai_gateway owns it)
assets/           The logo and the architecture diagram
```

## Deploying

You need a workspace with Unity Catalog, serverless compute, Databricks Apps, Lakebase, Lakehouse//RT, Foundation Model APIs and Vector Search, and a catalog you can create a schema in and grant on. The bundles call Databricks-hosted Foundation Model API endpoints, set as defaults in `bundles/_shared/variables.yml` and in the agent's model service (`bundles/ai_gateway/resources/agent_llm.yml`). The synthetic data generator, for example, writes with `databricks-claude-opus-5-5` (`synthetic_data_model`). If your workspace lacks one, override that variable for the target or edit the blend. Without Lakehouse//RT, set `BUNDLE_VAR_rt_warehouse_type=PRO` and `BUNDLE_VAR_rt_warehouse_size=2X-Small` in the env file. The deploy also creates a workspace group and grants for the apps' service principals, so it's simplest to deploy as a workspace admin. Locally you need Databricks CLI 1.17.0 or later, Python 3.11 and Node.js 20.

### From your machine

```bash
git clone <this repository> lakercm && cd lakercm
databricks auth login --host https://<your-workspace>.cloud.databricks.com --profile lakercm
pip install "databricks-sdk==0.138.0" "psycopg[binary]==3.3.5" "pyyaml==6.0.3"

mkdir -p ~/.lakercm && cp .env.example ~/.lakercm/dev.env
$EDITOR ~/.lakercm/dev.env      # your workspace, CLI profile, catalog and email

./scripts/deploy.sh --target dev
```

The dev target creates everything it needs, including its own Lakebase project and model services, so one run stands up a complete environment. Leave the env file's `PENDING` values as they are: the first deploy fills in the Lakebase host, the apps' service principals and the checkpoint group. [AGENTS.md](AGENTS.md) explains the deploy conventions and every variable.

### Try it

1. Run the `lakercm-generate-synthetic-documents_dev` job. Its first task writes the synthetic EHR (1,000 patients on the first run) and ingests it; the next writes fictional PDFs into the input volume and starts the document pipeline. Or upload a few yourself on the reviewer app's Reviewer page (`databricks apps get lakercm-dev` shows its URL).
2. The confident documents auto-verify and the rest join the review queue. Open one, compare the extraction with the page, and mark it correct or fix it.
3. Ask the Assistant "Which of today's documents have non-billable codes?" or "Would this procedure need prior authorization under the payer's policy?"
4. Ask the Genie space about clean-claim rate, backlog or denials by payer.
5. The deploy builds the denials feed (on prod, the daily `lakercm-denials-refresh` job moves it forward). Ask the **LakeRCM Denials & Root Cause** space "Why did denials for Veridane rise in October 2026?" or "Which denials could we overturn with the documentation we have?"

## Documentation

- [AGENTS.md](AGENTS.md): the deploy conventions, written for coding agents and the people who run them

## Data

Everything is synthetic, and the code that generates it is in this repository. The generator in [`synthetic_data/`](synthetic_data/) builds the demo documents: Faker supplies the patients, clinics and identifiers (provider NPIs deliberately fail the check digit, so none can belong to a real provider), the payers are invented (Veridane, Solvara, Kestrel, Oakhollow and Silver Harbor), and Claude Opus 5.5 on the Foundation Model APIs writes the narrative. The synthetic EHR comes from code alone ([`synthetic_data/ehrgen.py`](synthetic_data/ehrgen.py)): every resource is tagged `HTEST`, and the population mix is calibrated on aggregates of the Databricks RWE Synthea dataset (CC BY 4.0, see [NOTICE.md](NOTICE.md)), with no record copied. The remittance feed is generated in SQL from the same reference tables ([`pipelines/denials/bronze/bronze_remit_feed_synth.sql`](pipelines/denials/bronze/bronze_remit_feed_synth.sql)), with a handful of planted root causes for the Genie space to find.

The reference content is code as well: public-domain ICD-10-CM codes, CPT/HCPCS codes and CARC numbers with paraphrased descriptions, and an invented payer-policy corpus (`scripts/seed_reference_data.py`, `scripts/denial_code_content.py`, `scripts/payer_policy_content.py`). The EHR and denials reference sets add a small set of LOINC and RxNorm codes, used under the terms in [NOTICE.md](NOTICE.md), RARC remark codes, and fictional chargemaster prices and payer terms (`scripts/ehr_reference_content.py`, `scripts/claims_reference_content.py`, `scripts/denials_reference_content.py`). The repository has no documents or data files, and neither it nor the environment it deploys contains real PHI, customer data or proprietary information.

## Access

The bundles grant `CAN_USE` on the reviewer and agent apps to the workspace's `users` group, so every workspace user can open every document, and the agent answers each of them as themselves. Outside the apps, analytics readers get the secure views and metric views, which mask PHI-bearing columns unless the reader is in the `lakercm-phi-readers` account group (`scripts/create_governance_layer.py`). Before you load anything other than the synthetic data, narrow the apps' permissions in `bundles/apps/resources/` (the agent app must stay reachable by the reviewer app's service principal) and review the grants in `bundles/foundation/resources/infrastructure.yml`. Report a security issue as described in [SECURITY.md](SECURITY.md).

## Data collection

To improve users' experience and this asset's quality, the reviewer app reports a usage event when a page is opened, and the AI/BI dashboard captures views (an invisible image at the bottom of its first page). Both use [dbdemos-tracker](https://pypi.org/project/dbdemos-tracker/). An app report carries the workspace ID and the page path, for the app's top-level pages only, so no document ID or content is sent. This information is captured for product improvement only, not for marketing purposes, and doesn't contain PII: the email of Databricks users is hashed, and nobody else's is sent. By using this asset, you consent to this data collection; the terms are in [NOTICE.md](NOTICE.md). If you wish to disable it, set the environment variable `DBDEMOS_TRACKER_DISABLED=1` in the reviewer app's `config.env` in `bundles/apps/resources/app.yml` (the bundle's deployment config replaces `reviewer_app/app.yaml`'s env), or delete the tracking image widget from the dashboard.

## Project support

Please note the code in this project is provided for your exploration only, and are not formally supported by Databricks with Service Level Agreements (SLAs). They are provided AS-IS and we do not make any guarantees of any kind. Please do not submit a support ticket relating to any issues arising from the use of these projects. The source in this project is provided subject to the Databricks [License](./LICENSE.md). All included or referenced third party libraries are subject to the licenses set forth below.

Any issues discovered through the use of this project should be filed as GitHub Issues on the Repo. They will be reviewed as time permits, but there are no formal SLAs for support.

## Disclaimers

Databricks Inc. (“Databricks”) does not dispense medical, diagnosis, or treatment advice. This Solution Accelerator (“tool”) is for informational purposes only and may not be used as a substitute for professional medical advice, treatment, or diagnosis. This tool may not be used within Databricks to process Protected Health Information (“PHI”) as defined in the Health Insurance Portability and Accountability Act of 1996, unless you have executed with Databricks a contract that allows for processing PHI, an accompanying Business Associate Agreement (BAA), and are running this notebook within a HIPAA Account.  Please note that if you run this notebook within Azure Databricks, your contract with Microsoft applies.

## Third-party package licenses

&copy; 2026 Databricks, Inc. All rights reserved. The source in this project is provided subject to the Databricks License [https://databricks.com/db-license-source]. All included or referenced third party libraries are subject to the licenses set forth below.

| Package | License | Source |
|---------|---------|--------|
| databricks-sdk | Apache-2.0 | https://github.com/databricks/databricks-sdk-py |
| mlflow | Apache-2.0 | https://github.com/mlflow/mlflow |
| databricks-agents | Databricks License | https://pypi.org/project/databricks-agents/ |
| dbdemos-tracker | Databricks License | https://pypi.org/project/dbdemos-tracker/ |
| langgraph, langgraph-prebuilt, langgraph-checkpoint-postgres | MIT | https://github.com/langchain-ai/langgraph |
| langchain, langchain-core, langchain-community, langchain-openai | MIT | https://github.com/langchain-ai/langchain |
| ag-ui-langgraph, @ag-ui/client | MIT | https://github.com/ag-ui-protocol/ag-ui |
| gepa | MIT | https://github.com/gepa-ai/gepa |
| fastapi | MIT | https://github.com/fastapi/fastapi |
| pydantic, pydantic-settings | MIT | https://github.com/pydantic/pydantic |
| uvicorn | BSD-3-Clause | https://github.com/Kludex/uvicorn |
| httpx | BSD-3-Clause | https://github.com/encode/httpx |
| sse-starlette | BSD-3-Clause | https://github.com/sysid/sse-starlette |
| SQLAlchemy | MIT | https://github.com/sqlalchemy/sqlalchemy |
| alembic | MIT | https://github.com/sqlalchemy/alembic |
| psycopg, psycopg-pool | LGPL-3.0-only | https://github.com/psycopg/psycopg |
| opentelemetry-distro and instrumentation | Apache-2.0 | https://github.com/open-telemetry/opentelemetry-python-contrib |
| python-multipart | Apache-2.0 | https://github.com/Kludex/python-multipart |
| PyYAML (deploy scripts) | MIT | https://github.com/yaml/pyyaml |
| python-dateutil | Apache-2.0 or BSD-3-Clause | https://github.com/dateutil/dateutil |
| psutil | BSD-3-Clause | https://github.com/giampaolo/psutil |
| cachetools | MIT | https://github.com/tkem/cachetools |
| pytz | MIT | https://pypi.org/project/pytz/ |
| react, react-dom | MIT | https://github.com/react/react |
| react-router | MIT | https://github.com/remix-run/react-router |
| react-markdown, remark-gfm | MIT | https://github.com/remarkjs |
| axios | MIT | https://github.com/axios/axios |
| zod | MIT | https://github.com/colinhacks/zod |
| date-fns | MIT | https://github.com/date-fns/date-fns |
| vite, @vitejs/plugin-react (build only) | MIT | https://github.com/vitejs/vite |
| vitest, jsdom, Testing Library, eslint (test and lint only) | MIT | https://github.com/vitest-dev/vitest |
| faker (synthetic data) | MIT | https://github.com/joke2k/faker |
| reportlab (synthetic data) | BSD | https://www.reportlab.com/opensource/ |

[NOTICE.md](NOTICE.md) groups the same packages by license.

## Maintainers

Makhoul Cassis ([@makhoul-cassis](https://github.com/makhoul-cassis)) at Databricks. Report security issues as described in [SECURITY.md](SECURITY.md).
