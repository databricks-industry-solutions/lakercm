# Agent LLM — Unity AI Gateway model service (Terraform)

> **Not in the deploy path.** Every target's blend is declared in
> `bundles/ai_gateway/resources/agent_llm.yml` and deployed with the bundles.
> Use this module only to adopt a model service that already exists (see "Why
> this module is kept"); applying it next to the bundle would create a second
> copy of a service the bundle owns. The destination rule below holds for the
> bundle's services too.

Terraform for the agent's Unity AI Gateway **model service**
(`<catalog>.<schema>.lakercm-agent-llm`) — the governed endpoint that fans
the agent's LLM traffic across several foundation models with per-conversation
session affinity, and which the agent app queries over the `/responses` API with
a uniform reasoning effort.

## Where the services live now

The `ai_gateway` bundle owns them. `resources/agent_llm.yml` declares the blend
for every target, and `resources/model_services.yml` declares dev's three
routing tiers (`…-agent-llm-low`, `…-agent-llm-med` and `…-agent-llm-high`; the
router is `agent_app/agent/routing.py`).
`model_services` is a direct-engine-only resource type, so that bundle pins
`engine: direct` (`bundles/ai_gateway/databricks.yml`). Change the blend's
weights, models or fallback in `agent_llm.yml`, not here.

## Why this module is kept

It covers the one case a bundle can't: adopting a service that already exists,
for example one created with the `databricks ai-gateway` CLI, without
recreating it. `terraform import` on this Beta resource populates only the
derived `name`, not the create-time identity inputs (`parent`,
`model_service_id`), and those are immutable, so `main.tf` marks them
`ignore_changes`. DABs `lifecycle` supports only `prevent_destroy`, so a bundle
that binds the same live service sees null immutable identity and plans a
**REPLACE**, which destroys the service and its payload table. The rule of
thumb: **greenfield services go in the bundle; adopt a pre-existing one here, or
delete it and let the bundle recreate it.**

The provider resource is `databricks_ai_gateway_model_service` (Public Beta,
provider `>= 1.128.0`, the same provider the bundles use).

## Adopting an existing service (import, no recreate)

Import the service into Terraform state instead of recreating it (a recreate
would drop the inference table and cause downtime):

```bash
cd infra/ai_gateway
export TF_VAR_databricks_profile=<profile> TF_VAR_catalog=<catalog>
terraform init
terraform import databricks_ai_gateway_model_service.agent_llm \
  model-services/<catalog>.<schema>.lakercm-agent-llm
terraform plan   # MUST report "No changes" — confirms this config matches live
```

## Destination rule (the bundle's services too)

- Weights must sum to 100 across `destinations`.
- Only add destinations that tool-call **and** accept a uniform `reasoning.effort`
  over the gateway `/responses` API. (Empirically, the Bedrock-backed grok
  destination 400s on `/responses` — "Invalid task type" — so it is excluded;
  re-confirmed for Grok 4.6 on 2026-09-24.) For the tier services,
  `scripts/probe_tier_destinations.py` checks exactly this rule.
- The reasoning effort itself is sent by the **app**, not set in the service
  (`var.agent_llm_effort` in the bundle).

## State backend (caveat)

This module uses **local state** (`terraform.tfstate`, git-ignored). That means
the state lives only on the operator's machine — fine for single-operator
management, but for team/CI use, migrate to a shared backend and have others
re-`import` or pull the shared state. Because the resource is identified by its
UC name and `ignore_changes` covers the identity fields, re-importing on another
machine is safe and idempotent.
