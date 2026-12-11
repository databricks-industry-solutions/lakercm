"""LakeRCM multi-bundle registry: keys, bundle.names, dirs, deploy DAG.

Single source of truth for scripts/deploy_all.py. The list order IS the topological deploy
order; `needs` documents the dependency edges (enforced by ordering since
cross-bundle ${resources.*} refs don't exist — lookups resolve by name).

Cross-cutting post-deploy steps are re-homed to the bundle that owns the
resource they act on (see `post`). The workspace-wide pre steps (SP-drift
sync, orphan-grant scrub) run ONCE in deploy_all before any bundle deploy,
not per-bundle.

A bundle marked `optional` may be missing from the tree: the public release
copy leaves its folder out (.gitattributes export-ignore), and whatever walks
this registry skips it there (in_tree). Every other bundle must be present.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
BUNDLES_ROOT = REPO_ROOT / "bundles"


@dataclass(frozen=True)
class BundleSpec:
    key: str
    bundle_name: str
    needs: tuple[str, ...] = ()
    pre: tuple[str, ...] = ()
    post: tuple[str, ...] = ()
    # The targets this bundle deploys to; empty means every target.
    targets: tuple[str, ...] = ()
    # The release copy leaves this bundle's folder out, so a tree without it
    # skips the bundle instead of failing (in_tree). Dev-only bundles only.
    optional: bool = False
    # The pre step that binds existing objects into this bundle before its
    # deploy, and fails closed (a missing object or a spec mismatch binds
    # nothing and fails the deploy), with what it binds per target: (target,
    # plan keys "resources.<type>.<name>"). Read it through bound_keys. CD's
    # pre-check passes a bundle with declared resources but no engine state
    # only when they are exactly this target's bound keys.
    bind_step: str = ""
    bound: tuple[tuple[str, tuple[str, ...]], ...] = ()

    def deploys_to(self, target: str) -> bool:
        return not self.targets or target in self.targets

    def bound_keys(self, target: str) -> frozenset[str]:
        """The plan keys bind_step binds on `target`; empty if it isn't listed."""
        for listed, keys in self.bound:
            if listed == target:
                return frozenset(keys)
        return frozenset()

    @property
    def dir(self) -> Path:
        return BUNDLES_ROOT / self.key

    def in_tree(self) -> bool:
        """Whether this checkout has the bundle's folder."""
        return self.dir.is_dir()


class MissingBundle(RuntimeError):
    """A bundle that isn't optional has no folder in this tree."""


# vector_search's bind set on each of CD's targets: the
# payer-policy endpoint and its index, as bundles/vector_search declares them.
VS_BOUND_KEYS: tuple[str, ...] = (
    "resources.vector_search_endpoints.policy_endpoint",
    "resources.vector_search_indexes.payer_policy_index",
)

# Topological deploy order.
BUNDLES: list[BundleSpec] = [
    BundleSpec(
        "foundation",
        "lakercm-foundation",
        post=("reconcile_lookup_ids", "catalog_grants"),
    ),
    BundleSpec(
        "reference_data",
        "lakercm-reference-data",
        needs=("foundation",),
        # Synthetic ICD-10-CM / CPT-HCPCS code-set reference tables the
        # code-grounding silver step (silver_validate_codes) validates against.
        # Plain UC tables (not a DAB resource type) → seeded via SQL as a
        # post-step, same pattern as the semantic layer. Ordered right after
        # foundation so the tables exist before the pipelines bundle's
        # documents pipeline runs the validation step.
        # plan_guard: on dev this bundle also declares the Denial Trends demo's
        # schema, bound by the adopt pass; the guard stops the deploy if
        # the plan would delete or recreate it. No resources elsewhere, so no
        # plan there.
        pre=("plan_guard",),
        # seed_denials_demo: that schema's claim_outcomes table and
        # denial_metrics metric view, each only if missing (dev only). After
        # seed_reference_data, whose ref_cpt_hcpcs and ref_carc it reads.
        post=("seed_reference_data", "seed_denials_demo"),
    ),
    BundleSpec(
        "vector_search",
        "lakercm-vector-search",
        needs=("reference_data",),
        # The payer-policy Vector Search endpoint + index over ref_payer_policy
        # used to be provisioned here by a `vector_index` post step. The agent's
        # search_payer_policy reads Lakebase (public.policy_chunks, seeded by
        # apps' policy_corpus step), so nothing creates or syncs them any more.
        # This bundle adopts the existing ones into its state, so they can be
        # deleted through CD.
        # vs_bind (scripts/vs_bind.py): bind both declared objects to the live
        # ones before the deploy, fail closed, and require an unchanged plan.
        # deploy_all runs it in bind_phase, before its first bundle deploy
        # in `pre` it only hands back that answer. It skips the
        # bundle only when neither object exists and neither is in state (a
        # fresh workspace).
        pre=("vs_bind",),
        bind_step="vs_bind",
        bound=tuple((target, VS_BOUND_KEYS) for target in ("dev", "staging", "prod")),
    ),
    BundleSpec(
        "lakebase",
        "lakercm-lakebase",
        needs=("foundation",),
        post=("pg_host_sync", "lakebase_roles", "checkpointer_migration"),
    ),
    BundleSpec(
        "mlflow",
        "lakercm-mlflow",
        needs=("foundation",),
        # The experiments' parent workspace folder is not a DAB resource type and
        # MLflow's create call will not make it — it 404s "Parent directory does
        # not exist" and every experiment in the bundle fails with it.
        pre=("experiment_parents",),
    ),
    BundleSpec(
        "pipelines",
        "lakercm-pipelines",
        # reference_data: silver_validate_codes and gold_claim_codes join the
        # seeded ref_* tables, so the documents pipeline fails without them.
        needs=("foundation", "reference_data"),
        # layer:ehr_bootstrap: one lakercm-ehr-pipeline update when any of the
        # 11 gold_ehr_* tables is missing (a new environment), so governance_layer can
        # create their secure views; once they exist it runs nothing.
        # semantic_layer: metric views over the analytics gold tables — not a
        # DAB resource type, so they're CREATEd via SQL after the pipeline
        # that owns their source tables deploys. Until the Lakebase mirrors
        # the analytics pipeline reads exist, it creates only the objects over
        # gold_claim_codes; apps' analytics_layer adds the rest.
        # governance_layer: PHI mask UDFs + the gold_claim_codes_secure dynamic
        # view. Same reason (not a DAB resource type) and must follow the
        # pipeline that materializes the gold table it reads.
        # layer:create_denials_rca_layer: sets the denials feed clock and
        # runs lakercm-denials-pipeline when the feed is stale. After
        # governance_layer, because the secure views call its mask UDFs.
        # corpus_integrity runs LAST, after the gold tables and the reference
        # terminology both exist: it asserts every document in the schema came
        # from the generator and carries only codes the terminology lists.
        post=(
            "reconcile_lookup_ids",
            "layer:ehr_bootstrap",
            "semantic_layer",
            "governance_layer",
            "layer:create_denials_rca_layer",
            "corpus_integrity",
        ),
    ),
    BundleSpec(
        "lakebase_sync",
        "lakercm-lakebase-sync",
        # The Lakebase copy of gold_extraction_labels that the apps read. AFTER
        # pipelines, because the synced table needs its source table to exist.
        needs=("pipelines",),
        post=("forward_sync",),
    ),
    BundleSpec("jobs", "lakercm-jobs", needs=("pipelines", "mlflow")),
    BundleSpec(
        "ai_gateway",
        "lakercm-ai-gateway",
        # The agent's Unity AI Gateway model services: every target's
        # non-routed blend, and dev's three routing tiers (prod's wait on the
        # routing eval). model_services is direct-engine-only, hence its own
        # bundle.
        needs=("foundation",),
        # destination_probe: one direct call to every model the
        # deployed services route to, arms and fallbacks, each through its own
        # system.ai service, as this run's deployer. A model retires on a date,
        # not at a deploy, so a FAIL here fails the deploy with no code change:
        # at the end, once the later bundles have deployed.
        post=("destination_probe",),
    ),
    BundleSpec(
        "apps",
        "lakercm-apps",
        # ai_gateway: the agent's LLM services exist before it serves. Not
        # vector_search: the agent's search_payer_policy reads
        # Lakebase, which this bundle's own policy_corpus step seeds.
        needs=("foundation", "lakebase", "jobs", "ai_gateway"),
        # bind_existing_apps adopts apps a fresh-workspace deploy pre-created
        # (deploy_all: bootstrap_apps) so their SPs existed for earlier grants.
        # start_stopped_staging_agent (staging only) starts a stopped agent
        # before this bundle uploads, then records its deployments; it's last,
        # so preflight refuses first.
        # traces_experiment_id: the agent's experiment id, from the
        # experiment the mlflow bundle created, for its MLFLOW_EXPERIMENT_ID
        # and CAN_EDIT app resource. Refuses if the experiment is missing.
        # agent_prompt: the agent's prompt resolves @champion, as the
        # deployer, before this bundle uploads and rolls the agent, which
        # only reads the registry. An existing @champion never moves. Its
        # failure is deferred, like destination_probe's.
        pre=(
            "bind_existing_apps",
            "preflight",
            "traces_experiment_id",
            "agent_prompt",
            "start_stopped_staging_agent",
        ),
        # reverse_cdf: the Lakebase change data feed into the lb_*_history
        # tables the analytics pipeline reads. It needs the Postgres tables the
        # reviewer app's migrations create, so it follows the apps' start.
        # analytics_layer: the semantic-layer objects the pipelines bundle
        # skipped because those tables did not exist yet (a no-op otherwise).
        # governance_analytics: likewise dim_document_secure, the governance
        # view over the analytics dim_document. After analytics_layer, which
        # makes dim_document exist, and before the genie bundle, which reads it.
        # policy_corpus: the strict seed of public.policy_chunks, the agent's
        # payer-policy corpus, as the deployer. After the roll
        # and its staging reads check (apps_deploy) and the start, because it
        # waits for the table the reviewer's boot migration creates. Last, so a
        # failed seed fails the deploy without holding back the feed above.
        post=(
            "apps_deploy",
            "start_apps",
            "reverse_cdf",
            "analytics_layer",
            "governance_analytics",
            "policy_corpus",
        ),
    ),
    BundleSpec(
        "genie",
        "lakercm-genie",
        # apps: on a new environment the space's analytics tables and metric
        # views exist only after apps' analytics_layer.
        needs=("pipelines", "apps"),
        # genie_render: materialize scripts/genie_space_content.py into the
        # gitignored lakercm.geniespace.json the genie_spaces resource
        # reads (file_path is verbatim — no in-file variable interpolation).
        # Also asserts CLI >= 1.3.0 (genie_spaces is direct-engine-only).
        # genie_sources: skip the bundle while a table the space registers is
        # missing (the Genie API refuses the space), e.g. when the feed's
        # mirror tables have not appeared.
        pre=("genie_render", "genie_sources"),
        # genie_verify: permissions/round-trip asserts + smoke + benchmark
        # eval — everything a declarative deploy can't express.
        post=("genie_verify",),
    ),
    BundleSpec(
        "observability",
        "lakercm-observability",
        needs=("mlflow", "apps"),
        # trace_alerts_gate: the alerts over the agent's trace tables deploy
        # PAUSED unless every table they read exists (without it they once ran in ERROR
        # and emailed on every run). Before validate and deploy, which read it.
        pre=("trace_alerts_gate",),
    ),
    BundleSpec(
        "ontobricks",
        "lakercm-ontobricks",
        # One Databricks App: OntoBricks' UI/REST/GraphQL + its MCP server
        # mounted at /mcp (bundles/ontobricks/app/combined_app.py). Needs
        # foundation (catalog + standard warehouse), lakebase (the dev registry
        # project), pipelines (the kg_src_* views + kg_finding the build maps),
        # and apps (the reviewer/agent SPs must exist for the CAN_USE grants and
        # domain roles). Placed LAST so an OntoBricks failure blocks nothing
        # else (deploy_all stops at the first failing bundle). dev only for now.
        needs=("foundation", "lakebase", "pipelines", "apps"),
        # ontobricks_source: fetch the pinned OntoBricks source into
        # build/ontobricks (runs pre-config in deploy_all, like genie_render).
        pre=("ontobricks_source",),
        # ontobricks_start: roll + start the one app (bundle run ontobricks_app),
        # the way the apps bundle does; the HTTP registry bootstrap that follows
        # needs the app RUNNING first.
        # ontobricks_bootstrap: everything no DAB resource can express —
        # CAN_MANAGE for the app on ITSELF (without it OntoBricks' middleware
        # resolves no admin at all), narrow privileges on the registry schema
        # plus an assertion that nothing catalog-wide was granted, the HTTP
        # registry initialise, and the LakeRCM domain import + publish + build.
        # Idempotent, so a redeploy is a no-op once the domain is published.
        # The registry's UC schema + volume are ordinary bundle resources now
        # (resources/registry.yml), so they exist before this runs.
        # STILL TO COME: kg_layer — kg_finding secure view + claims_rule_metrics.
        post=("ontobricks_start", "ontobricks_bootstrap"),
        targets=("dev",),
    ),
    BundleSpec(
        "denials_rca",
        "lakercm-denials-rca",
        # The Denials & Root Cause Genie space. Its sources are the
        # reader objects and trusted functions the pipelines bundle's
        # layer:create_denials_rca_layer step creates, so it needs pipelines
        # and goes after every bundle but the dev-only demos: last on staging
        # and prod. genie_render / genie_sources / genie_verify work as the
        # genie bundle's do, per scripts/genie_space_registry.py.
        needs=("pipelines",),
        pre=("genie_render", "genie_sources"),
        post=("genie_verify",),
    ),
    BundleSpec(
        "demos",
        "lakercm-demos",
        # The Denial Trends demo's Genie space, dashboard and alert, bound from
        # the hand-made originals, and the project-site preview app.
        # reference_data: the demo's schema, table and metric view, which the
        # Genie API needs before it accepts the space. Last, so a demo failure
        # holds back nothing else. dev only: dev and prod share a workspace.
        needs=("foundation", "reference_data"),
        # genie_render: render_genie_space.py renders this bundle's space too
        # (pre-config, like the genie bundle's). site_build: site/ into the
        # app's synced folder. demos_bind: the three pinned binds and the plan
        # guard, after which nothing is deleted or recreated.
        pre=("genie_render", "site_build", "demos_bind"),
        # site_roll: deploy the site app's new source (`bundle run`).
        post=("site_roll",),
        targets=("dev",),
        # It pins dev-workspace object ids and builds from site/, so the
        # release copy leaves it out (.gitattributes).
        optional=True,
    ),
]

BY_KEY: dict[str, BundleSpec] = {b.key: b for b in BUNDLES}
DEPLOY_ORDER: list[str] = [b.key for b in BUNDLES]


def in_tree(keys: Iterable[str]) -> tuple[list[str], list[str]]:
    """Split `keys` into (in this tree, optional and absent), order kept.

    Raises MissingBundle, naming each one, if a bundle that isn't optional has
    no folder here: only an optional bundle may be missing.
    """
    present: list[str] = []
    absent: list[str] = []
    missing: list[str] = []
    for key in keys:
        spec = BY_KEY[key]
        if spec.in_tree():
            present.append(key)
        elif spec.optional:
            absent.append(key)
        else:
            missing.append(key)
    if missing:
        raise MissingBundle(
            "no folder for "
            + ", ".join(f"{k} ({BY_KEY[k].dir})" for k in missing)
            + ": only a bundle marked optional in scripts/bundle_registry.py may "
            "be missing from the tree"
        )
    return present, absent
