Copyright (2026) Databricks, Inc.

This Software includes software developed at Databricks (https://www.databricks.com/) and its use is subject to the included LICENSE file.
By using this repository and the notebooks within, you consent to Databricks collection and use of usage and tracking information in accordance with our privacy policy at www.databricks/privacypolicy.

## Third-party terminology content

`scripts/ehr_reference_content.py` holds a small set of codes from two
terminologies, which the reference-data seed writes to the `ref_loinc` and
`ref_rxnorm` tables of the synthetic EHR. The reference ranges, drug classes and
indications next to them are demo content written for this repository.

- **LOINC.** This material contains content from LOINC (https://loinc.org).
  LOINC is copyright © 1995-2026, Regenstrief Institute, Inc. and the Logical
  Observation Identifiers Names and Codes (LOINC) Committee and is available at
  no cost under the license at https://loinc.org/license. LOINC® is a
  registered United States trademark of Regenstrief Institute, Inc.
- **RxNorm.** This product uses publicly available data courtesy of the U.S.
  National Library of Medicine (NLM), National Institutes of Health, Department
  of Health and Human Services; NLM is not responsible for the product and does
  not endorse or recommend this or any other product. The drug codes and names
  used here are RxNorm's own (source RXNORM) semantic clinical drugs.

## Third-party data used for calibration

`synthetic_data/ehrgen.py`, the synthetic EHR generator, is calibrated on
aggregate figures (the adult age mix, the female share, encounters per
patient-year by class and chronic-condition prevalence) measured on the
Databricks RWE synthetic EHR dataset (`/databricks-datasets/rwe/ehr/`), which is
Synthea output, Copyright 2020 Databricks, licensed under CC BY 4.0
(https://creativecommons.org/licenses/by/4.0/). No record from that dataset is
copied into this repository. The generator writes its own fictional patients.

## Third-party software

This repository redistributes no third-party source code, binaries, fonts or
images. The packages below are installed from PyPI and npm when the apps are
built or deployed, and each is subject to its own license.

### Python (apps, jobs, deploy scripts and the synthetic data generator)

| License | Packages |
|---|---|
| Apache-2.0 | databricks-sdk, mlflow, python-multipart, opentelemetry-distro, opentelemetry-exporter-otlp-proto-grpc, opentelemetry-instrumentation-fastapi, opentelemetry-instrumentation-psycopg |
| Apache-2.0 or BSD-3-Clause | python-dateutil |
| BSD-3-Clause | uvicorn, httpx, sse-starlette, psutil |
| BSD | reportlab (synthetic data generator) |
| MIT | fastapi, pydantic, pydantic-settings, alembic, SQLAlchemy, pytz, cachetools, langchain, langchain-core, langchain-community, langchain-openai, langgraph, langgraph-prebuilt, langgraph-checkpoint-postgres, ag-ui-langgraph, gepa, faker (synthetic data generator), PyYAML (deploy scripts) |
| MIT (tests and lint only) | pytest, black, ruff, sqlglot, duckdb |
| LGPL-3.0-only | psycopg, psycopg-pool (installed from PyPI; not modified or redistributed) |
| Databricks License | databricks-agents, dbdemos-tracker |

### npm (reviewer app frontend)

| License | Packages |
|---|---|
| MIT | react, react-dom, react-router, react-markdown, remark-gfm, axios, date-fns, @ag-ui/client, zod |
| MIT (build, test and lint only) | vite, @vitejs/plugin-react, vitest, jsdom, @testing-library/react, @testing-library/jest-dom, @testing-library/user-event, eslint, @eslint/js, globals, eslint-plugin-react, eslint-plugin-react-hooks, eslint-plugin-react-refresh, @types/react, @types/react-dom |

`ag-ui-langgraph` and `@ag-ui/client` publish no license field in their package
metadata; both come from the MIT-licensed
[ag-ui-protocol/ag-ui](https://github.com/ag-ui-protocol/ag-ui) repository.
