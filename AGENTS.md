# AGENTS.md — LakeRCM deploy convention for AI agents

> Read this first if you are an AI agent (or human) about to deploy
> this bundle. Two conventions matter: (1) **no workspace-specific values are
> committed to YAML** — required vars come from a per-target env file locally,
> or from your CI system's variables; and (2) the project is **split into
> per-domain bundles under `bundles/`** — there is no root `databricks.yml`.
> Deploy via `./scripts/deploy.sh --target <t>` (which drives
> `scripts/deploy_all.py`).

## TL;DR

```bash
# One-time, per developer / per agent runtime (values: the env var table below):
mkdir -p ~/.lakercm
cp .env.example ~/.lakercm/dev.env && chmod 600 ~/.lakercm/dev.env
$EDITOR ~/.lakercm/dev.env

# Every deploy:
./scripts/deploy.sh --target dev      # iteration target
./scripts/deploy.sh --target prod     # reads ~/.lakercm/prod.env
```

In CI, export the same `BUNDLE_VAR_*` names from your CI system's variables
instead of sourcing an env file.

## Why the convention

Every workspace-specific value (catalog, Lakebase host, SP UUIDs,
LLM endpoints, etc.) is a **required** bundle variable in
`bundles/_shared/variables.yml` — declared with no `default:`. The bundle CLI
errors out if any required variable is unset. This makes the same bundles
deploy cleanly to any workspace without committed YAML edits.

### App runtime config lives in the bundle (no render step)

App env vars + commands are declared in the apps bundle's app resources —
`bundles/apps/resources/{app,agent_app}.yml` `config:` blocks — using
`${var.*}` interpolation, `value_from` typed resources (warehouse id,
serving-endpoint names), and bundle-local lookup vars (warehouse/pipeline
ids). The config rides each app DEPLOYMENT via the Apps Deploy API
(CLI >= 0.283.0). The apps bundle needs CLI **>= 1.15.0** overall: it deploys
on the direct engine, whose app updates 400 on 1.14.1
(databricks/cli#6510). The `ai_gateway` bundle (dev's model services) needs
**>= 1.17.0**, the first CLI with the `model_services` resource; 1.15.0
deployed it empty, with only an "unknown field" warning.
`scripts/deploy_all.py` enforces each minimum whenever it deploys that bundle
(`MIN_CLI`).

Two hard rules, both verified live (2026-06-10):

1. **Pod rolls go through `databricks bundle run <app_key>`**
   (`lakercm_app` / `lakercm_agent_app`) — `scripts/deploy_all.py`
   does this. A raw `databricks apps deploy` creates a deployment with NO
   env_vars: the pod boots env-less (even `value_from` injections become
   null) and the pydantic configs fail fast.
2. The committed `reviewer_app/app.yaml` + `agent_app/app.yaml` are minimal
   STATIC files holding only a fallback command. Never put env vars back in
   them; bundle config overrides them wholesale anyway. User authorization
   runs on the platform's default identity scopes (`iam.current-user:read`,
   `iam.access-control:read`), which is all the reviewer app's admin check
   uses. A feature that calls an API as the user adds that API's scope to
   `user_api_scopes` on its app resource in `bundles/apps/resources/`. The
   app.yaml files used to request `all-apis` + `offline_access`. The Apps
   docs never mention that block (they set user scopes only through
   `user_api_scopes`), and on 2026-10-21 the live apps' effective scopes
   were just the two defaults despite it.

## Deploy with the wrapper

```bash
./scripts/deploy.sh --target prod
```

The wrapper sources `~/.lakercm/<target>.env` (or the path in
`$LAKERCM_ENV_FILE`), mints a short-lived token from the env file's
`DATABRICKS_CONFIG_PROFILE`, runs `databricks bundle deploy` for each bundle in
order, auto-corrects the Lakebase PG host if it drifted, then rolls the pods via
`databricks bundle run <app_key>` (which `bundle deploy` alone does **not** do
for code-only changes — and a raw `databricks apps deploy` would drop the
bundle-managed env, see above).

### If you must call the CLI directly

There is no root bundle — each `databricks bundle` command runs against a
per-domain bundle dir under `bundles/` (e.g.
`databricks bundle validate -t prod -C bundles/apps`). Prefer the orchestrator,
which handles dependency ordering + the cross-cutting steps:

```bash
source ~/.lakercm/prod.env
python3 scripts/deploy_all.py --target prod                 # all bundles, in order
python3 scripts/deploy_all.py --target prod --only apps     # just one bundle
```

### Skipping work a change doesn't need

`--changed-since <ref>` lets a deploy skip the two post-steps that cost real
time — the Genie eval (511s of a 895s dev deploy) and the pod roll of an app
whose source didn't change. **Every bundle still deploys** either way:
`bundle deploy` is idempotent, the cheap bundles are seconds each, and running
them is what corrects drift someone introduced in the workspace UI.

`scripts/deploy_gating.py` owns the decision and fails closed — no ref, an
unreadable diff, a touch to `bundles/_shared/**` or the deploy scripts, a
changed `requirements*.txt`, or any path it can't attribute all mean "run
everything". `--full` forces that explicitly. Omitting `--changed-since`
(every laptop deploy, unless you pass it) skips nothing.

The one bundle that doesn't always deploy is dev's OntoBricks app. Its
`bundle deploy` re-uploads about 1,900 files of a pinned upstream tree, and its
roll rebuilds the app, about two minutes each. When none of its inputs changed
(`bundles/ontobricks/`, `scripts/fetch_ontobricks_source.py`,
`bundles/_shared/`), a gated deploy skips both, even when another path forces a
full run. That needs every changed path to be one the gate can attribute, and
the app to be ACTIVE on a successful deployment. When it isn't, the deploy
uploads and rolls it. Upload and roll are skipped together, so the app never
runs code other than what was uploaded. Its start and bootstrap still run, and `--full` deploys it regardless.

A CI deploy can pass it for routine pushes to a development target; keep
production deploys full. Pass the commit last *deployed*, not the previous
push: a CI system that supersedes queued runs may never have deployed the
previous push, and a diff from it then skips rolls the skipped runs needed
(`scripts/cd_gate_baseline.py` resolves it for this repo's CD). A failed app
roll fails the deploy, so a successful deploy is a safe baseline. ⚠ Nothing schedules a full deploy, so drift correction
depends on one happening (any run without `--changed-since`, or any push
touching shared config).

For a brand-new app's *first* deploy and every roll after it,
`databricks bundle run <app_key> -t <target> -C bundles/apps` deploys from
the bundle-files path with the bundle-managed env attached.
`scripts/deploy_all.py` (via `_deploy_lib.py`) handles this automatically.

### Genie bundle is special (direct engine, CLI >= 1.3.0)

`bundles/genie` deploys the Genie space as a native `genie_spaces` resource —
a **direct-deployment-engine-only** resource type, so this bundle declares
`engine: direct`. Requires Databricks CLI **>= 1.3.0**. `bundles/ai_gateway`
pins direct too, for `model_services`. The other bundles pin no engine and so
deploy on the CLI's default, which is direct as of CLI 1.14.0:
a deployment with no state starts on direct, and one whose state is still
terraform deploys on terraform once more, after which the CLI migrates that
state to direct.

Space content is still authored in `scripts/genie_space_content.py`; the
`genie_render` pre-step materializes it to the gitignored
`bundles/genie/lakercm.geniespace.json` the resource's `file_path` reads,
so run `python3 scripts/render_genie_space.py` first if you bypass the
orchestrator. The `genie_verify` post-step (`scripts/verify_genie_space.py`)
asserts permissions + round-trip on every deploy, and **skips** the LLM-driven
smoke conversations + benchmark eval — those measure answer quality, which a
deploy can't regress, and they cost about 6.4 minutes per deploy. Run the full gate
out of band (nightly, or before a prod promotion) with
`GENIE_VERIFY_FULL=1 python3 scripts/deploy_all.py --target <t> --only genie`,
or directly: `python3 scripts/verify_genie_space.py` (no skip flags). To adopt
an existing space instead of creating one, bind it once before the first deploy:
`databricks bundle deployment bind lakercm_genie_space <space-id> -t <target>`.
**Never `bundle destroy` this bundle casually — it trashes the space**
(conversation + eval-run history); `bundle deployment unbind` is the safe
detach.

`bundles/denials_rca` (the Denials & Root Cause space) works the same way, from
`scripts/denials_rca_space_content.py` to the gitignored
`bundles/denials_rca/denials_rca.geniespace.json`. Every space a bundle renders
and verifies this way is listed in `scripts/genie_space_registry.py`.

## Naming convention for env vars

Bundle variables are exposed as `BUNDLE_VAR_<variable_name>`. The
mapping is 1:1 with `bundles/_shared/variables.yml`. Required (no-default) variables
that **must** be set:

| Env var                                | What it is                                                          |
|----------------------------------------|---------------------------------------------------------------------|
| `BUNDLE_VAR_workspace_host`            | Workspace URL (informational; auth comes from profile/PAT)          |
| `BUNDLE_VAR_catalog`                   | UC catalog                                                          |
| `BUNDLE_VAR_user_email`                | Resource owner email                                                |
| `BUNDLE_VAR_lakebase_pg_host`          | Lakebase Postgres endpoint hostname                                 |
| `BUNDLE_VAR_reviewer_sp_client_id`     | Reviewer app's running SP client_id (= Lakebase Postgres role name) |
| `BUNDLE_VAR_agent_sp_client_id`        | Agent app's running SP client_id                                    |
| `BUNDLE_VAR_checkpoint_role_name`      | Group-backed Lakebase Postgres role the agent sessions-as (owns `public.checkpoint_*`) |
| `BUNDLE_VAR_checkpoint_group_id`       | Numeric workspace-group ID for the group above (`add_lakebase_roles.py` input) |

**Models are not deployer settings.** The agent's model services are declared
in the bundles (`agent_llm_endpoint` and the tiers), and the Foundation Model
endpoints the jobs and apps call (`llm_endpoint`, `gepa_reflection_model`,
`transcription_endpoint`) default to Databricks-hosted endpoints in
`bundles/_shared/variables.yml`. Override one per target only if a workspace
lacks it.

**Optional — notification routing** (both have defaults, so unset is fine):

| Env var                                | What it is                                                          |
|----------------------------------------|---------------------------------------------------------------------|
| `BUNDLE_VAR_notifications_email`       | Recipient for alert/job/pipeline email. **Defaults to `user_email`.** Set to a team alias/DL to stop flooding one person and to route per-environment |
| `BUNDLE_VAR_alert_notification_destination_id` | Optional Databricks Notification Destination ID (Slack/PagerDuty/email group). Empty = email only |

**Where to find the live values:**

- `BUNDLE_VAR_reviewer_sp_client_id`, `BUNDLE_VAR_agent_sp_client_id` →
  `databricks apps list --profile <profile> -o json | jq '.[] |
   select(.name|test("^lakercm")) | {name, sp:.service_principal_client_id}'`.
  On a new workspace, `PENDING` works: the deploy creates the apps first and
  uses their live service principals (`bootstrap_apps` + `sync_sp_client_ids`).
- `BUNDLE_VAR_lakebase_pg_host` → stable; the orchestrator's
  `sync_pg_host()` auto-corrects on drift (writes to
  `.databricks/bundle/<target>/variable-overrides.json`).
- `BUNDLE_VAR_workspace_host`, `BUNDLE_VAR_catalog` → workspace-stable;
  `.env.example` explains each.
- `BUNDLE_VAR_checkpoint_role_name`, `BUNDLE_VAR_checkpoint_group_id` →
  See the one-time group setup below.

## One-time: checkpoint group + Postgres role

LangGraph's `PostgresSaver` owns four tables in `public.checkpoint_*`.
On a per-SP grant model, an agent-SP change (a recreated app gets a new SP)
orphans those tables (the old SP owns them; the new SP can't read them) and
the agent silently falls back to `MemorySaver` — conversation state
is lost across pod restarts. The fix is to own the tables with a
**group-backed Postgres role**, so SP rotations are invisible at the
Postgres layer.

DAB can declare `postgres_projects/branches/endpoints` but **not**
`groups`, `postgres_roles`, or group memberships. A target that sets
`checkpoint_group_name` (dev and prod both do) needs no manual step: its deploy
creates the group, adds the live agent SP and exports both values. For a target
that doesn't:

1. **Create the workspace group** (Databricks UI → Settings →
   Identity and access → Groups). Name it `lakercm-checkpoint-runtime`.
   Add the live agent SP as a member.
2. **Capture the numeric group ID** (the UI URL has it, or:
   `databricks groups list --filter "displayName eq 'lakercm-checkpoint-runtime'" -o json | jq -r '.[0].id'`).
3. **Add both values to the target's env file** (or your CI variables).
4. **Run a normal `./scripts/deploy.sh --target prod`.** The
   deploy calls `scripts/add_lakebase_roles.py` (registers the
   group-backed Postgres role via `RoleIdentityType.GROUP`) and
   `scripts/migrate_checkpointer_to_group_role.py` (one-time hand-
   over of any existing checkpoint_* tables to the new role).
   Subsequent deploys are no-ops on the role + migration paths
   (both idempotent).

**SP rotation runbook (after the one-time setup):** add the new
agent SP to the `lakercm-checkpoint-runtime` group in the
Databricks UI; update `BUNDLE_VAR_agent_sp_client_id` to the new SP;
redeploy. No schema migration, no orphan tables. The agent's
connection still authenticates with the SP's OAuth token but
sessions-as the stable group role.

## The dev target's own Lakebase project and checkpoint group

The `dev` target has its own Lakebase **project**, `lakercm-dev`, never a
branch of prod's: `dev` and `prod` can share a workspace, and a branch still
shares the project's settings, roles and blast radius. The lakebase bundle
declares it for `dev` only (`bundles/lakebase/resources/dev_project.yml`:
Postgres 17 for Lakehouse Sync, 1-2 CU with a 5-minute suspend, 7-day
history), so the first dev deploy creates it and there is no manual step. A
new project gets a default branch `production` with a read-write endpoint
`primary`; `bundles/_shared/targets.yml` points dev at them, the deploy's
`sync_pg_host` step picks up the endpoint's host, and the reviewer app's
migrations build the schema on first boot.

dev also has its own checkpoint group, `lakercm-checkpoint-runtime-dev`
(`checkpoint_group_name` in the dev target). Group membership is what lets a
principal session-as the group-backed checkpoint role, so a shared group would
let the dev agent into prod's role. The deploy creates the group, adds the live
agent SP, and exports `checkpoint_role_name` / `checkpoint_group_id` from it
over any values the env file or CI sets.

The `dev` target is deliberately **not** `mode: development`: that mode's
`[dev <user>] ` name prefix cannot be switched off, and it renamed the schema
and warehouse that every pipeline, script and app looks up by name. `dev` sets
the behaviors it needs explicitly instead (paused schedules, development
pipelines) and namespaces with the `_dev` suffix.

### The forward synced table is the one always-on thing in dev

`bundles/lakebase_sync` copies `gold_extraction_labels` into Lakebase as
`<schema>.gold_extraction_labels_sync` — the table the reviewer app's document
list and the agent's document tools read. It is **`CONTINUOUS`**, which is the
single documented exception to dev's no-background-compute convention, and it is
there for a measured reason: as a `TRIGGERED` copy, two updates spent **26s and
166s** of their 35s and 174s wall clock acquiring Lakeflow serverless compute
against **8.5s** of actual data movement, and nothing triggered it outside a
deploy (the documents-refresh job has no forward-sync task). A batch reached
gold and stopped there. Continuous applies each Change Data Feed commit within seconds and needs
no trigger.

Every way a document arrives runs `lakercm-documents-refresh` (pipeline, then
`refresh_analytics` and `load_chunks`), and nothing starts the pipeline alone.
An upload through the reviewer app runs it. The reviewer app's ingest poll
(`reviewer_app/services/ingest_poll.py`, every `INGEST_POLL_SECONDS`, off on
preview slots, state on `/health`) runs it for files that arrive any other way.
Its file-arrival trigger is the same on every target, but file events never
fire in this workspace, so the upload and the poll carry correctness here. The job
queues runs (one at a time). `load_chunks` fails when it skips a document, leaves
some past `max_docs`, or finds a new prep hole it couldn't re-prep, so every
document parsed and prepped is indexed; holes are re-prepped, counted and named
in every run. The
trigger follows `ingest_trigger_pause_status`, which is **`UNPAUSED` on dev as
well as prod** and deliberately not overridden per target, so dev processes
drops like prod while the cost-gating crons stay paused.

**Prep holes**. A hole is a document `bronze_doc_parsed` parsed whose
newest parse is newer than its newest chunk row, in `silver_doc_chunks` or in
Lakebase `document_chunks`, compared in microseconds. `ai_prep_search`
returned null or empty contents and silver's `explode` dropped the document
without a trace, or the refresh task failed before prep. `load_chunks` repairs
holes itself: every run re-preps up to `max_repairs` (20) of them, newest
parse first, with the pipeline's own `ai_prep_search` call on each one's
newest bronze row (`scripts/tests/test_load_chunks_exit.py` keeps the two
queries the same), then embeds and loads the chunks into Lakebase at
`prepped_at` = the parse it covers + 1 µs, in the pipeline's clock like
silver's own `prepped_at`, so a parse that lands while the repair
runs is newer than the repair and the next run sees a hole; a hole's silver is
older than its parse, so silver can't overtake that stamp. A `full_refresh`
re-prep of a kept repair (below) isn't a hole, and its silver may be newer than
its parse, so it keeps `prepped_at` = the repair time (never before the parse);
its concurrent-parse race stays open (lineage). A repaired hole leaves the standing count. Its
chunks live in Lakebase only, and no run reloads silver's older generation
over them, a `full_refresh` of `load_chunks` included, until silver has a newer
one (a later parse, or the full refresh of `silver_doc_chunks` below). A
`load_chunks` `full_refresh` re-preps (and so re-embeds) them instead, after the
holes and within `max_repairs`; one it doesn't replace keeps its rows and is
named in its own count (`full_refresh_kept`), not as a hole. For an
`EMBEDDING_MODEL` change, set `max_repairs` >= standing holes + `kept_repairs`:
past the budget, a full refresh names the rest and defers them, least recently
written first (created_at), so running it again takes the next ones. Work past
`max_docs` waits in the same order, never-loaded documents first. One
whose re-prep fails again stays standing and named with its reason, and the
next run tries again. A document whose newest parse has no text isn't a hole
it is counted and named as `blank_parses`, never re-prepped, and never
fails a run, so a blank-page upload goes green. Only a parse whose
`document.elements` is an array that's empty or all blank counts; a NULL
parse, a missing key or any other shape stays a hole. Both the check and the
re-prep read the newest generation, NULL or not, never an older one. Kept paths come in two
kinds, split at the run's start: `kept_repairs` have a bronze or a silver row,
and `lakebase_only` have neither (on dev, documents loaded before the medallion
tables' rows begin). No run reloads, re-preps or deletes `lakebase_only`
documents, a `full_refresh` included, so they keep their vectors until
re-embedded. Each of their rows keeps `chunk_to_embed` and `embedding_model`,
so a re-embed selects `embedding_model IS DISTINCT FROM` the new model and
replaces each path's rows in one transaction, as `_replace_document` does; no
job does that yet. So an `EMBEDDING_MODEL` change isn't done until
`SELECT count(*) FROM public.document_chunks WHERE embedding_model IS DISTINCT FROM '<new model>'`
returns 0, `lakebase_only` rows included: it ships with the re-embed or it
doesn't ship (agentic). `load_chunks` fails only the run(s) whose window covers
an unrepaired parse, meaning the newest `extracted_at` is at or after the
run's start less 120 s; the task's 2 retries, 120 s apart, are two more
re-preps. Every run, green or red, prints and exits with the standing count and
the first 20 paths; a skipped new-hole check (a blank run start) reports
`new_prep_holes: null`, `new_hole_check: "skipped"`. `/health` shows the
latest finished run's counts under `details.ingest_poll.prep_holes` (the poll
reads them from the Jobs API once per run, at most 3 tries, never Lakebase). If the re-prep
can't run in the task at all (its reason says so), fall back to a full refresh
of `silver_doc_chunks` **alone**, then a run of the job:
`databricks pipelines start-update <documents pipeline id> --full-refresh-selection silver_doc_chunks`.
Not while runs print kept repairs (`kept_repairs` > 0, "hold chunks newer than
silver's"; `lakebase_only` documents don't count, a silver refresh can't touch
them): prep
times aren't parse lineage, so where a path has an older parse and silver's
refresh fails the newer one's prep again, it puts the older parse's chunks over
the repair and reports no hole (parse lineage is not tracked yet). A `load_chunks` `full_refresh`, which
re-preps them, is the supported way out. The silver refresh re-runs `ai_prep_search` (Beta) on every bronze row and resets every
`prepped_at`, so the loads that follow re-embed every document, `max_docs` per
run (past that, a run fails `left_over` and the next continues). Nothing else
in the pipeline reads `silver_doc_chunks`, so gold is untouched.

**Bronze drops**. A file bronze drops (empty, or a NULL `ai_parse_document`
result) or never reads (a name outside its glob: pdf, png, jpg, jpeg, in any
case) has no bronze row, so it isn't a hole. After a
refresh that succeeded, `load_chunks` lists `documents_input` (subfolders
included) and counts and names every file with no bronze row, with its likely
reason: `bronze_drops` and `bronze_drops_first` in the exit, beside
`input_files` (all listed) and `input_files_too_new` (no bronze row yet, but
modified at or after the run's start less 120 s, so the next run judges it).
A listed `/Volumes/...` path matches bronze's `dbfs:/Volumes/...` path raw or
percent-decoded. It is report only: it never fails a run and never writes a
row, and a drop stays dropped (Auto Loader has the file as done), so re-upload
the file under a new name. `bronze_drop_check` is `"ran"`, or `"skipped: <why>"`
with null counts (no bronze table, a blank run start or `documents_input`, a
refresh that didn't succeed, or a failed listing).

Three things to know before touching it:

- **A synced table cannot be updated in place.** The update API is unimplemented
  ("updating a synced database table is not yet supported") and `w.postgres` has
  no update method at all. *Any* spec change — the policy, the primary key,
  `accelerated_sync` — is a destroy + create of the table the apps read, so
  `lifecycle.prevent_destroy` has to be lowered on purpose and restored after.
- **`accelerated_sync: true`** is LTAP Direct Writes (Beta): the bulk load goes
  straight into the branch's storage layer instead of through the live compute
  endpoint. It needs Postgres 17 **and** the *LTAP Direct Writes* preview enabled
  for the workspace (Settings → Previews — there is no CLI or API for it). On a
  continuous copy it covers the **initial load only**; later updates arrive
  incrementally through the CDF, so it is the create that benefits.
- **`scripts/refresh_forward_sync.py` reads the policy off the table**, so one
  code path serves both targets: continuous copies are never triggered, only
  checked for a healthy stream, while a triggered copy starts an update and waits
  for **that update by id**. Never wait on the table's `detailed_state` — a
  triggered copy sits in `ONLINE_NO_PENDING_UPDATE` between updates and
  `start_update` returns before the state flips, so a state poll reports the copy
  current before the update has begun.

⚠ Deploy each target from one place only. Deployment state belongs to the
deploying identity (`root_path` is `~/.bundle/...`, and `~` is whoever
authenticates), so a second deployer plans a CREATE of a table that already
exists.

## Warehouses: Lakehouse//RT for the interactive reads, the standard one for the rest

The foundation bundle creates two SQL warehouses per target, and every consumer
resolves them by name (`lookup: warehouse:`), so neither is a deployer setting:

| Warehouse (bundle variable) | Resource | Serves |
|---|---|---|
| `rt_warehouse_name` (`lakercm_rt_warehouse`) | `bundles/foundation/resources/rt_warehouse.yml` | Reviewer analytics (`reviewer_app/routes/analytics.py`) and the agent's analytics tier (`get_review_statistics`, `get_pipeline_latency_stats`, `query_lakehouse`) |
| `app_warehouse_name` (`lakercm_sql_warehouse`) | `bundles/foundation/resources/app_warehouse.yml` | Every deploy-time SQL step, Genie, MLflow tracing, the DBSQL alerts and the observability dashboard |

`dev` suffixes both names with `_dev`. The rules:

- **No DDL, DML or GRANT ever targets the RT warehouse.** It is a Lakehouse//RT
  warehouse: read-only by contract, but not reliably enforced
  (it executed a `CREATE TABLE AS SELECT` while rejecting `DROP TABLE`).
  `scripts/_warehouse_sql.py` refuses any warehouse that isn't PRO or CLASSIC
  for provisioning, and the agent's `query_lakehouse` sends only a single
  SELECT over an allowlist of gold objects.
- **What stays on the standard warehouse, and why.**
  - Genie: Lakehouse//RT doesn't support it yet.
  - MLflow tracing: its backend runs DDL and writes on the warehouse it is given.
  - The alerts: their 5-minute schedules keep a warehouse warm, so they keep
    that cost where it already is, and RT auto-stops when idle.
  - The dashboard: the MLflow views it reads fail on RT today; see
    `bundles/observability/resources/obs_dashboard.yml`.
- **REYDEN is an API-only warehouse type.** The CLI's enum doesn't list it, so
  `bundle validate` prints one `invalid value "REYDEN" for enum field` warning
  for `resources.sql_warehouses.lakercm_rt_warehouse.warehouse_type`. The
  warning is expected and harmless: the direct engine creates it, and it reads
  back as `REALTIME` without the next plan showing drift. An existing warehouse
  can't be converted to RT or back. Sizes are Small, Medium, Large and X-Large
  (no 2X-Small).
- **The agent reaches RT through the Unity AI Gateway MCP service
  `system.ai.dbsql`.** It pins every call with `_meta.warehouse_id` from its
  `rt-warehouse` app resource (`DBSQL_MCP_WAREHOUSE_ID`), and falls back to
  Lakebase for the two fixed tools when that is unset. Point lookups stay on
  Lakebase.
- **A workspace without Lakehouse//RT** sets `BUNDLE_VAR_rt_warehouse_type=PRO`
  and `BUNDLE_VAR_rt_warehouse_size=2X-Small`, in the env file or as CI
  variables. The workspace
  admin enables RT under Settings → Previews → "Lakehouse RT", once the
  account has the Beta.

## Agent LLM: Unity AI Gateway model service

The agent does not call a bare FM endpoint. It calls a **Unity AI Gateway model
service**, `<catalog>.<schema>.lakercm-agent-llm`, over the gateway
`/responses` API (`LLM_BASE_PATH=/ai-gateway/mlflow/v1`) with one uniform
reasoning effort and a per-conversation `x-session-affinity` header
(`agent_app/agent/llm.py`).

- **Defined in** the `ai_gateway` bundle, for every target:
  `resources/agent_llm.yml` declares each target's blend in its own schema, and
  `resources/model_services.yml` holds the three routing tiers, declared for dev
  only. DABs has a `model_services` resource type (direct engine only), so the
  services are bundle-declared. `infra/ai_gateway/` is a Terraform module for
  adopting a model service that already exists; it is out of the deploy path
  (its README says when to use it).
- **Blend:** an even 25% split across `databricks-claude-opus-5`,
  `databricks-gpt-5-6-sol`, `databricks-glm-5-3` and `databricks-kimi-k3`,
  falling back to Opus 5, then GPT-5.6 Sol (in order). Grok is excluded (its
  Bedrock-backed destination 400s on `/responses`). So is DeepSeek: Databricks
  retired `deepseek-v4-pro-0813` (2026-10-30, a 400) and `deepseek-v4-1-flash`
  (2026-11-19, a 404 "Pay-per-token for this model is disabled", which the
  fallback doesn't cover). Both are in `RETIRED_MODELS`
  (`scripts/tests/test_deploy_lib.py`). An arm that fails is 100% failure for its
  share of traffic, and endpoint health still reads READY, so check a new arm
  with a real call first. See docs/agent-llm-endpoint.md.
  `bundles/ai_gateway/resources/agent_llm.yml` is the source of truth — trust it
  over this list if they disagree.
- **Configured:** traffic routing, fallback, and an inference (payload) table
  `<catalog>.<schema>.lakercm_agent_llm_payload`.
- **NOT configured: gateway guardrails.** There is no PII or safety guardrail on
  the model service. Do not describe the agent's LLM traffic as PII-filtered.
  App-side controls exist instead — `agent_app/agent/guards.py` (prompt-injection
  neutralization of document-derived tool payloads, PHI-shape monitoring of model
  output) — but they are detection/neutralization, not a gateway PII block.
- **No token secret is needed.** Destinations are
  `PAY_PER_TOKEN_FOUNDATION_MODEL`, not external-model wrappers, so nothing in
  `bundles/` or `infra/` references a secret scope. An earlier architecture (a
  DAB serving endpoint whose entities were `databricks-model-serving` external
  models) required a `lakercm/databricks-token` secret; if one still exists
  in a workspace it is unused — removing it is the workspace owner's call.

The app side is bundle-managed too: `var.agent_llm_endpoint`, `agent_llm_base_path`,
`agent_llm_effort`, and `agent_llm_use_responses_api` in
`bundles/_shared/variables.yml`. The app and the model service are still
decoupled: they live in different bundles, and the agent names the service by
its deterministic `<catalog>.<schema>.lakercm-agent-llm`.

## Alternative: `variable-overrides.json`

Instead of an env file, a per-target JSON file at
`.databricks/bundle/<target>/variable-overrides.json` is auto-loaded by
the CLI and supplies the same values as a flat key-value map. Same
content as the env file but as JSON without the `BUNDLE_VAR_` prefix
(use the bare variable name as the JSON key). `.databricks/` is in
`.gitignore` so the file won't be committed.

## Deploy paths

Both paths run the same `scripts/deploy.sh` → `scripts/deploy_all.py`.

- **A laptop.** `scripts/deploy.sh` sources `~/.lakercm/<target>.env` for
  the `BUNDLE_VAR_*` and the CLI profile.
- **CI.** The same `scripts/deploy.sh --target <t>`, with the `BUNDLE_VAR_*`
  exported from the CI system's variables and the CLI authenticated as a
  deployer service principal.

Deploy each target from one place: each deployer keeps its own deployment
state, so two would fight over the same resources.

## Preview slots (pv1, pv2, pv3)

A preview slot runs a branch's two apps in the dev workspace before the branch
merges: `lakercm-pvN` and `lakercm-agent-pvN`. Deploy one with
`scripts/factory_preview.sh <deploy|destroy|status|validate|stop|regrant> <slot>`,
never with `deploy.sh` or `bundle deploy -t pvN` (`deploy_all.py` refuses slot
targets). Set `DATABRICKS_CONFIG_PROFILE`, `FACTORY_PREVIEW_SLOT` (the slot)
and `FACTORY_GITHUB_VARS` (the dev target's variables, as JSON) before you
run it.

- **Apps tier only.** The slots are targets of the apps bundle alone
  (`bundles/apps/databricks.yml`). They read dev's data plane: catalog,
  schema, warehouses and agent model services. The slot apps' service
  principals get read grants there (USE, SELECT, READ VOLUME, EXECUTE). Each
  grant is recorded under the slot's bundle root
  (`~/.bundle/lakercm-apps/pvN/factory_preview/grants.json`) before it's made,
  and `destroy` revokes exactly what's recorded. If a revoke fails, `destroy`
  keeps that record, stops before deleting anything and exits non-zero, so the
  next `destroy` retries it.
- **Their own Lakebase branch.** Each slot gets `projects/lakercm-dev/branches/pvN`,
  a child of dev's `production` branch with its own 0.5-1 CU endpoint that
  suspends after five idle minutes and expires after seven days. Both slot apps
  connect only to it, so the reviewer's migrations and writes and the agent's
  checkpoints stay on the slot. The slot SPs are Postgres roles on that branch
  only, never in dev's checkpoint group. The branch is a copy of dev's Lakebase
  data as of its creation, and synced tables don't refresh on it. `deploy`
  reuses the branch (checkpoints survive redeploys), and `destroy` deletes it.
- **None of dev's workspace-wide steps run:** no SP-drift sync, checkpoint
  group, orphan-grant scrub, catalog grants, Lakebase roles or migrations on
  dev's branch, reverse CDF or semantic layer.
- **Uploads are off on a slot**, since the file would land in dev's documents
  volume. Pipeline triggers are refused by permissions, since the slot SPs get
  no permission on dev's pipelines.
- **The agent's preview fault switch** is set for one deploy with
  `--fault <none|checkpointer_init|startup>`, or through the launcher with the
  gitignored file `build/factory_preview/<slot>.fault`, which the deploy reads
  and deletes.

## Deploy overrides (env vars — all default to the behavior above)

The wrapper reads three optional env vars. **Unset, every one of them
reproduces the exact behavior above** — they exist so a target can be pointed
at a *different* workspace **without editing its target block** in
`bundles/_shared/targets.yml`. Routing is done at deploy time, not in YAML.

| Env var | Effect | Default (unset) |
|---------|--------|-----------------|
| `LAKERCM_ENV_FILE`   | Absolute path to the `BUNDLE_VAR_*` env file. | `~/.lakercm/<target>.env` |
| `LAKERCM_PROFILE`    | CLI profile the deploy token is minted from, over the env file's `DATABRICKS_CONFIG_PROFILE`. The CLI honors the ambient `DATABRICKS_HOST`+`DATABRICKS_TOKEN`, so this reroutes auth to another workspace. | the env file's `DATABRICKS_CONFIG_PROFILE`, else `DEFAULT` |
| `LAKERCM_STATE_ROOT` | Root dir for this deploy's **local** deployment state + reconcile/pg-host/SP override writes. Each bundle gets its own `<root>/<bundle-key>/` subtree, so a rerouted deploy can never read or mutate the default `bundles/<key>/.databricks/bundle/<target>/` state. Resolved to an absolute path. | `bundles/<key>/.databricks/` (per-bundle) |

**Safety guard (host/token pairing):** `setup_deploy_env` checks the chosen
profile's configured host against the env file's `BUNDLE_VAR_workspace_host` so
a token for one workspace is never paired with another's host. It is
**fail-closed when `LAKERCM_PROFILE` is set** (the deliberate
cross-workspace reroute): it aborts unless the profile's host was read
successfully *and* matches — an unreadable or mismatched host is a hard error,
never a warning. Otherwise it is best-effort only: it warns at most and never
aborts a working deploy on an unreadable host.

**Note — the redirected `variable-overrides.json` is not auto-loaded.** Under
`LAKERCM_STATE_ROOT`, the reconcile/pg-host/SP writes land under
`<root>/<bundle-key>/.databricks/...`, but the CLI only auto-loads overrides
from `<bundleroot>/.databricks/...` (`DATABRICKS_BUNDLE_TMP` relocates the state
cache, not the override read). So under isolation that file is a diagnostic /
persistence artifact, **not** a config input: effective values come from the
live-derived `BUNDLE_VAR_*` exported into the process each run (and env beats
the auto-loaded file regardless). This is intentional — every value it holds is
re-derived live each deploy.

### Deploying a target to a second workspace

Create a separate env file for the other workspace (its
`BUNDLE_VAR_workspace_host`, catalog, SP ids and pg host), log in to it with its
own profile, then:

```bash
LAKERCM_ENV_FILE=~/.lakercm/prod-second.env \
LAKERCM_PROFILE=second-workspace \
LAKERCM_STATE_ROOT=~/.lakercm/state/prod-second \
  ./scripts/deploy.sh --target prod
```

The default `./scripts/deploy.sh --target prod` (no overrides) is unaffected:
same profile, same host, same `bundles/<key>/.databricks/` state. On a brand-new
empty workspace the orchestrator also seeds `PENDING` placeholders for the
not-yet-created warehouse/pipeline `lookup:` ids on the first pass (else the
eager lookup resolution in `bundle summary` hard-fails the deploy), then
reconciles the real ids after each producer bundle deploys — this priming is a
no-op on an existing workspace.

## Common failures + fixes

- **"no value assigned to required variable"** → the target's env file
  isn't sourced (or doesn't set that variable). Use `./scripts/deploy.sh`
  (which sources it for you) or `source ~/.lakercm/<target>.env` first. In
  CI, export every required variable before the deploy.
- **`AGENT_SP_CLIENT_ID` KeyError during alembic upgrade** → two
  migrations read this env var. Set it in your env file (it's the same
  value as `BUNDLE_VAR_agent_sp_client_id`); the bundle propagates it
  into the apps' `config.env` automatically for in-app migration runs.
- **Apps show stale code after deploy** → `bundle deploy` alone does
  not roll Apps pods on code-only changes. The wrapper rolls via
  `databricks bundle run <app_key>`. If you bypassed the wrapper, run
  `databricks bundle run lakercm_app -t <target> -C bundles/apps`
  (NEVER raw `databricks apps deploy` — it drops the bundle-managed env
  and the pod boots env-less).
- **Terraform "openpgp: key expired"** → only a bundle whose state is still
  terraform's runs terraform. Put a terraform on `PATH` (the wrapper then
  pins it) or set `DATABRICKS_TF_EXEC_PATH`.

## Pointers

- Deploy scripts: [`scripts/`](scripts/) — multi-bundle deploy (`deploy_all.py`, `bundle_registry.py`)
- Deploy library (Python): [`scripts/_deploy_lib.py`](scripts/_deploy_lib.py)
- The wrapper: [`scripts/deploy.sh`](scripts/deploy.sh) → env/auth setup in [`scripts/_deploy_env.sh`](scripts/_deploy_env.sh)
- Deploy-primitive unit tests: [`scripts/tests/test_deploy_lib.py`](scripts/tests/test_deploy_lib.py) (`python3 -m unittest scripts.tests.test_deploy_lib`) + the host/token guard errexit regression [`scripts/tests/test_deploy_env_errexit.sh`](scripts/tests/test_deploy_env_errexit.sh) (`bash scripts/tests/test_deploy_env_errexit.sh`)
- Variables reference: [`bundles/_shared/variables.yml`](bundles/_shared/variables.yml); template: [`.env.example`](.env.example)
