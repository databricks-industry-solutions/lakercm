#!/usr/bin/env python3
"""Multi-bundle deploy orchestrator for LakeRCM.

Deploys the per-domain bundles (bundles/<key>) in dependency order, running
each bundle's re-homed cross-cutting steps at the right point. Replaces the
retired single-bundle `scripts/deploy.py` + the root monolith bundle (both
deleted). This is the deploy path for the per-domain bundles under `bundles/`.

  python scripts/deploy_all.py --target prod
  python scripts/deploy_all.py --target dev --only observability
  python scripts/deploy_all.py --target prod --from jobs

Cross-cutting placement (see scripts/bundle_registry.py):
  - app bootstrap (fresh workspace) + SP-drift sync + orphan-grant scrub
                                        -> ONCE, before any bundle deploy
  - every bundle's bind_step + its plan check (vs_bind: the adopted Vector
    Search objects)                     -> ONCE, after those and before the
                                           first bundle deploy (bind_phase)
  - bind pre-created apps               -> apps (pre)
  - reconcile lookup ids                -> foundation (warehouse), pipelines (pipeline ids)
  - catalog grants                      -> foundation
  - pg-host sync + lakebase roles + checkpointer migration -> lakebase
  - preflight + apps deploy (bundle run) + start           -> apps
  - the agent's prompt @champion, ensured as the deployer
    before the agent rolls (never moved once set; a failure
    is deferred to the end)                                -> apps (pre)
  - Lakebase change data feed + the analytics layer a new
    environment's pipelines bundle had to skip             -> apps (post)
  - genie render (pre-config) + verify (smoke/eval)        -> genie, and every
    other bundle with a space in genie_space_registry.py
  - `layer:<stem>`: scripts/<stem>.py with --catalog --schema
    --warehouse-name --phi-group (Runner.run_layer_script) -> any bundle
  - destination probe (every model service arm and fallback,
    called directly; a FAIL fails the deploy at the end,
    after the later bundles have deployed)                 -> ai_gateway (post)
App runtime config (env/command) lives in the apps bundle's app resources
(`config:` blocks, with `value_from` typed resources + local lookup vars) and
rides each deployment via `databricks bundle run` — there is no app.yaml
render step or cross-bundle app_vars artifact anymore (CLI >= 0.283.0).

Auth: DATABRICKS_CONFIG_PROFILE (local) or DATABRICKS_HOST+DATABRICKS_TOKEN.
Required BUNDLE_VAR_* must be exported.
"""

from __future__ import annotations

import argparse
import importlib.util
import os
import re
import subprocess
import sys

import staging_preflight
import vs_bind
from _deploy_lib import (
    MLFLOW_LEGACY_EXPERIMENT_KEYS,
    MLFLOW_LINKED_EXPERIMENT_KEYS,
    REPO_ROOT,
    Runner,
    _bundle_summary,
    _vars,
    apply_bundle_state_isolation,
    load_config,
    render_genie_space,
)
from bundle_registry import BY_KEY, DEPLOY_ORDER, BundleSpec, MissingBundle, in_tree
from deploy_gating import Gate, gate_for
from genie_space_registry import MAIN_BUNDLE as MAIN_GENIE_BUNDLE


def _gate(args) -> Gate:
    """This run's gate, defaulting to a full one.

    A caller that never set `gate` (any direct deploy_bundle caller) gets the
    fail-closed answer: run every step.
    """
    return getattr(args, "gate", None) or Gate()


PROBE_SCRIPT = REPO_ROOT / "scripts" / "probe_tier_destinations.py"


class ProbeFailed(Exception):
    """The destination probe FAILed, or couldn't run."""


def deferred_failures(args) -> list[str]:
    """The failures main reports, and exits 1 for, after every bundle has
    deployed. Kept on `args`, so a fresh parse starts with none."""
    failures = getattr(args, "deferred_failures", None)
    if failures is None:
        failures = args.deferred_failures = []
    return failures


def probe_destinations(target: str, cfg, *, dry_run: bool = False) -> None:
    """The ai_gateway bundle's destination_probe step.

    Runs probe_tier_destinations.py --deployed for the target's catalog and
    schema, as this process's identity: in CD that's the Environment's deployer
    SP. It calls every arm and fallback the deployed services route to, once,
    through the model's own system.ai service, and prints a JSON report. A FAIL
    (a retired or misnamed model, or a probe that can't see the services) exits
    1 and raises ProbeFailed; a WARN (429, 5xx, timeout) alone doesn't.
    """
    cmd = [
        sys.executable,
        str(PROBE_SCRIPT),
        "--deployed",
        target,
        "--catalog",
        cfg.catalog,
        "--schema",
        cfg.schema,
    ]
    print(f"$ {' '.join(cmd)}", flush=True)
    if dry_run:
        return
    if importlib.util.find_spec("openai") is None:
        # Said plainly here, not as the probe's ImportError traceback.
        raise ProbeFailed(
            "destination_probe: openai is not installed for the deploy, and the "
            "probe calls each model service through the agent's openai client "
            "(.github/actions/setup-deploy-tools installs the deploy's Python deps)"
        )
    try:
        subprocess.run(cmd, check=True)
    except subprocess.CalledProcessError as e:
        raise ProbeFailed(
            f"destination_probe: the probe exited {e.returncode}, a FAIL or a probe "
            "that couldn't run (its report and FAIL lines are above)"
        ) from e


# The bind steps bind_phase runs (BundleSpec.bind_step). Each adopts live
# objects into its bundle's state, fails closed, and returns False only when
# there is nothing to adopt (scripts/vs_bind.py).
BIND_STEPS = ("vs_bind",)


def bind_results(args) -> dict[str, bool]:
    """bind_phase's answer per bundle key. Kept on `args`, so a fresh parse
    starts with none."""
    results = getattr(args, "bind_results", None)
    if not isinstance(results, dict):
        results = args.bind_results = {}
    return results


def recorded_bind(spec: BundleSpec, args) -> bool:
    """The answer bind_phase recorded for this bundle's bind_step.

    A bundle that reaches its deploy without one fails closed, rather than
    bind after the bundles ahead of it have deployed.
    """
    results = getattr(args, "bind_results", None)
    if not isinstance(results, dict) or spec.key not in results:
        raise SystemExit(
            f"{spec.bind_step} FAILED: the {spec.key} bundle reached its deploy "
            "without a bind from bind_phase, which runs before the first bundle "
            f"deploy. Nothing was bound for {spec.key}, and it isn't deployed."
        )
    return results[spec.key]


def _run_bind_step(spec: BundleSpec, r: Runner, target: str) -> bool:
    """One bundle's bind_step, with its plan check. False skips the bundle."""
    if spec.bind_step == "vs_bind":
        # Bind the declared Vector Search objects to the live
        # ones, fail closed, and require an unchanged plan. False only when
        # neither exists and neither is in state.
        return vs_bind.run_step(spec, r, target, _bundle_summary(target, spec.dir))
    raise ValueError(f"unknown bind step {spec.bind_step!r}")


def bind_phase(order: list[str], target: str, args) -> list[str]:
    """Every bind step in `order`, with its plan check, before any bundle deploys.

    A bind step used to run as its bundle's pre step, so it ran after the
    bundles ahead of it had deployed, and a refused bind left those deployed. Here a refusal stops deploy_all before its first
    bundle deploy; only the workspace-wide steps before it have run. Each
    answer is kept on `args` for the bundle's own pre step (recorded_bind).
    Returns the bundles a bind step skipped (nothing to adopt). The
    deploy loop leaves out those, and only those.
    """
    results = bind_results(args)
    for key in order:
        spec = BY_KEY[key]
        if not spec.bind_step:
            continue
        print(
            f"\n========== bind: {spec.key} ({spec.bind_step}) ==========",
            flush=True,
        )
        # Before the first CLI call for this bundle, as in deploy_bundle.
        apply_bundle_state_isolation(spec.dir)
        cfg = load_config(target, bundle_dir=spec.dir)
        r = Runner(
            cfg,
            dry_run=args.dry_run,
            bundle_dir=spec.dir,
            bundle_name=spec.bundle_name,
        )
        try:
            results[key] = _run_bind_step(spec, r, target)
        except vs_bind.VsBindError as e:
            raise SystemExit(
                f"{e}. No bundle was deployed: deploy_all runs every bind step "
                "before its first bundle deploy."
            ) from None
    return [key for key in order if results.get(key) is False]


def _run_step(
    step: str, spec: BundleSpec, r: Runner, cfg, target: str, args
) -> bool | None:
    """Dispatch one re-homed cross-cutting step for a bundle.

    A pre step returns False to skip the rest of its bundle's deploy.
    """
    if step == "reconcile_lookup_ids":
        if r.reconcile_lookup_ids():
            r.log("Reconciled lookup ids — redeploying so they propagate")
            r.bundle_deploy()
    elif step == "catalog_grants":
        if not args.skip_catalog_grants:
            r.provision_catalog_grants()
    elif step == "seed_reference_data":
        if not args.skip_reference_data:
            r.provision_reference_data()
    elif step == "seed_denials_demo":
        # After seed_reference_data: the generator reads ref_cpt_hcpcs/ref_carc.
        if not args.skip_reference_data:
            r.seed_denials_demo()
    elif step == "plan_guard":
        r.plan_guard()
    elif step == "demos_bind":
        r.bind_demo_objects()
    elif step == "site_build":
        r.build_site_app()
    elif step == "site_roll":
        if not args.skip_app_roll:
            r.roll_site_app()
    elif step == "pg_host_sync":
        if not args.skip_pg_host_sync:
            changed, _ = r.sync_pg_host()
            if changed:
                r.log("PG host changed — redeploying lakebase")
                r.bundle_deploy()
    elif step == "lakebase_roles":
        if not args.skip_lakebase_roles:
            r.provision_lakebase_roles()
    elif step == "checkpointer_migration":
        if not args.skip_lakebase_roles:
            r.migrate_checkpointer_owner()
    elif step == "semantic_layer":
        if not args.skip_semantic_layer:
            r.provision_semantic_layer()
    elif step == "corpus_integrity":
        if not args.skip_corpus_integrity:
            # Warn rather than fail: a freshly rebuilt schema has no documents
            # yet, and the deploy is what makes the generator runnable.
            r.verify_corpus_integrity(warn_only=True)
    elif step == "governance_layer":
        if not args.skip_governance_layer:
            r.provision_governance_layer()
    elif step == "governance_analytics":
        if not args.skip_governance_layer:
            r.provision_governance_layer(if_missing=True)
    elif step == "genie_render":
        pass  # ran pre-config in deploy_bundle (file_path must exist for load_config)
    elif step == "ontobricks_source":
        pass  # ran pre-config in deploy_bundle (build/ontobricks must exist for validate)
    elif step == "ontobricks_start":
        if not args.skip_ontobricks:
            # The roll follows the upload: deploy_bundle made one decision for
            # both. It skipped them together only when the gate skips the
            # roll and the app is up on a successful deployment. Otherwise the
            # bundle was uploaded, and the roll is what runs it: an app that
            # was recreated, stopped or left on a failed deployment has nothing
            # else to start. The start itself stays unconditional: it no-ops on
            # an ACTIVE app, and the registry bootstrap needs the app running.
            r.ontobricks_start(
                roll=not getattr(args, "ontobricks_upload_skipped", False)
            )
    elif step == "experiment_parents":
        r.ensure_experiment_parents()
    elif step == "ontobricks_bootstrap":
        if not args.skip_ontobricks:
            r.bootstrap_ontobricks(
                rebuild=args.ontobricks_rebuild,
                reimport=args.ontobricks_reimport,
            )
    elif step == "genie_sources":
        # The main space's call is unchanged; any other names its bundle.
        if spec.key == MAIN_GENIE_BUNDLE:
            missing = r.missing_genie_tables()
        else:
            missing = r.missing_genie_tables(spec.key)
        if missing and spec.key == MAIN_GENIE_BUNDLE:
            print(
                f"  WARNING: skipping the genie bundle: the space registers "
                f"{', '.join(missing)}, which do not exist yet, and the Genie API "
                "refuses a space over a missing table. The analytics tables need "
                "the Lakebase change data feed's mirror tables (the apps bundle's "
                "reverse_cdf step); redeploy once they stream.",
                flush=True,
            )
            return False
        if missing:
            # CD stays green, and qa's dev e2e greps the deploy
            # log for this exact prefix. An UNMET for a space whose slice has
            # merged is a red build there. Keep the format.
            print(
                f"UNMET: the {spec.key} Genie space did not deploy: it registers "
                f"{', '.join(missing)}, which do not exist yet",
                flush=True,
            )
            return False
    elif step == "genie_verify":
        if args.skip_genie_space:
            pass
        elif not _gate(args).runs("genie_verify", bundle=spec.key):
            if spec.key == MAIN_GENIE_BUNDLE:
                r.log("Nothing the Genie space is built from changed — skipping verify")
            else:
                r.log(
                    f"Nothing the {spec.key} Genie space is built from changed — "
                    "skipping verify"
                )
        elif spec.key == MAIN_GENIE_BUNDLE:
            r.verify_genie_space()
        else:
            r.verify_genie_space(spec.key)
    elif step.startswith("layer:"):
        # Scripts/<stem>.py with the four layer flags. The
        # stem is checked there (exit 2), in a dry run too.
        r.run_layer_script(step[len("layer:") :])
    elif step == "trace_alerts_gate":
        # Exports BUNDLE_VAR_trace_alert_pause_status for this bundle's
        # validate and deploy: UNPAUSED only when the trace tables exist.
        r.gate_trace_alerts()
    elif step == "traces_experiment_id":
        # The agent's experiment id, for its MLFLOW_EXPERIMENT_ID and its
        # CAN_EDIT app resource. The mlflow bundle (deployed earlier in this run)
        # created the experiment; a missing one stops the apps here.
        if not args.dry_run:
            if not cfg.traces_experiment_name:
                raise RuntimeError(
                    "the apps bundle resolves no mlflow_experiment_path, so the "
                    "agent's experiment id can't be found"
                )
            r.export_traces_experiment_id(cfg.traces_experiment_name)
    elif step == "agent_prompt":
        # @champion exists before the agent rolls, as the
        # deployer; the agent itself only reads the registry. Deferred like
        # destination_probe: the apps still deploy (an agent with no prompt to
        # read serves inline v0), and main exits 1 at the end, so CD goes red.
        if not getattr(args, "skip_agent_prompt", False):
            try:
                r.ensure_agent_prompt()
            except RuntimeError as e:
                print(
                    f"  ERROR: {e}. The remaining bundles still deploy, and "
                    "deploy_all exits 1 at the end.",
                    flush=True,
                )
                deferred_failures(args).append(str(e))
    elif step == "bind_existing_apps":
        r.bind_existing_apps()
    elif step in BIND_STEPS:
        # The bind ran in bind_phase, before the first bundle deploy.
        # Here it only hands back that answer (False: nothing to adopt).
        return recorded_bind(spec, args)
    elif step == "preflight":
        if not args.skip_preflight:
            cmd = [sys.executable, str(REPO_ROOT / "scripts" / "preflight_apps.py")]
            print(f"$ {' '.join(cmd)}", flush=True)
            if not args.dry_run:
                subprocess.run(cmd, check=True)
    elif step == "start_stopped_staging_agent":
        # Staging only (a no-op elsewhere), before this bundle uploads: start a
        # stopped agent from the previous run's files and tag, wait for it to
        # settle, then record its deployments, so `bundle run` only deploys and
        # the check after the roll can require this run's one new deployment.
        r.start_stopped_staging_agent()
    elif step == "apps_deploy":
        if not args.skip_app_roll:
            r.apps_deploy(None if _gate(args).full else _gate(args).apps_to_roll)
        # Staging only (a no-op elsewhere): the deployed agent's PGUSER reads
        # what the reviewer's boot re-granted, or the deploy fails.
        r.verify_staging_agent_reads()
    elif step == "start_apps":
        r.start_apps()
    elif step == "policy_corpus":
        # Strict: a failed seed fails the deploy. Never a slot's:
        # factory_preview.py doesn't run the apps bundle's post steps.
        r.seed_policy_corpus()
    elif step == "forward_sync":
        if not args.skip_forward_sync:
            r.refresh_forward_sync()
    elif step == "reverse_cdf":
        if not args.skip_reverse_cdf:
            r.provision_reverse_cdf()
    elif step == "analytics_layer":
        if not args.skip_semantic_layer:
            r.provision_semantic_layer(if_missing=True)
    elif step == "destination_probe":
        if not args.skip_destination_probe:
            try:
                probe_destinations(target, cfg, dry_run=args.dry_run)
            except ProbeFailed as e:
                # Deferred, not raised: a FAIL usually comes from a date (a
                # retired model), not this commit, so the bundles after ai_gateway
                # still deploy rather than leave the target half on each commit.
                # main exits 1 at the end, so CD still goes red.
                print(
                    f"  ERROR: {e}. The remaining bundles still deploy, and "
                    "deploy_all exits 1 at the end.",
                    flush=True,
                )
                deferred_failures(args).append(str(e))
    else:
        raise ValueError(f"unknown step {step!r}")


def deploy_bundle(spec: BundleSpec, target: str, args) -> bool:
    """Deploy one bundle with its steps; False when a pre step skipped it."""
    print(
        f"\n========== bundle: {spec.key} ({spec.bundle_name}) ==========", flush=True
    )
    # Point the CLI's local state cache at this bundle's isolated dir when
    # LAKERCM_STATE_ROOT is set (no-op otherwise). MUST precede the first
    # CLI call for this bundle (load_config -> `bundle summary`).
    apply_bundle_state_isolation(spec.dir)
    # genie_render must run BEFORE load_config: the genie_spaces resource
    # inlines its file_path during config processing, so the very first
    # `bundle summary` fails while the rendered JSON is missing.
    if "genie_render" in spec.pre:
        render_genie_space(dry_run=args.dry_run)
    # ontobricks_source must also run BEFORE load_config: the ontobricks app's
    # source_code_path is build/ontobricks (gitignored, fetched at a pinned
    # SHA), so `bundle validate`/`summary` fail while that tree is absent.
    if "ontobricks_source" in spec.pre:
        cmd = [
            sys.executable,
            str(REPO_ROOT / "scripts" / "fetch_ontobricks_source.py"),
        ]
        print(f"$ {' '.join(cmd)}", flush=True)
        if not args.dry_run:
            subprocess.run(cmd, check=True)
    cfg = load_config(target, bundle_dir=spec.dir)
    r = Runner(
        cfg, dry_run=args.dry_run, bundle_dir=spec.dir, bundle_name=spec.bundle_name
    )
    for step in spec.pre:
        if _run_step(step, spec, r, cfg, target, args) is False:
            return False
    skip_upload = _ontobricks_unchanged(spec, r, args)
    if spec.key == "ontobricks":
        # The one decision the ontobricks_start post-step rolls on.
        args.ontobricks_upload_skipped = skip_upload
    if skip_upload:
        # Its upload alone is ~2 min of an unchanged pinned tree, and skipping
        # it together with the roll can't leave stale code running. The
        # post-steps still run: the start no-ops on an ACTIVE app, and the
        # bootstrap re-checks the grants, the registry and the domain.
        print(
            "bundle deploy skipped (gated: no ontobricks inputs changed, and the "
            "app is ACTIVE on a successful deployment)",
            flush=True,
        )
    else:
        if not args.skip_validate and not args.dry_run:
            subprocess.run(
                ["databricks", "bundle", "validate", "-t", target],
                cwd=spec.dir,
                check=True,
            )
        if spec.key in GUARDED_EXPERIMENT_BUNDLES:
            # Plan after the pre-steps, check what the
            # plan does to experiments, apply that same plan, then check the
            # links.
            linked = r.guarded_experiment_deploy(
                MLFLOW_LINKED_EXPERIMENT_KEYS, MLFLOW_LEGACY_EXPERIMENT_KEYS
            )
            if linked:
                ids = r.check_experiment_links(linked)
                # The scheduled scorers move to the new traces
                # experiment, after its warehouse tag (checked just above), as
                # the deployer SP. Every CD runs it. A failure is deferred, like
                # the destination probe's: the later bundles still deploy (the
                # legacy scorers stay on unless every new one registered), and
                # main exits 1.
                try:
                    r.move_trace_scorers(ids)
                except RuntimeError as e:
                    print(
                        f"  ERROR: {e}. The remaining bundles still deploy, and "
                        "deploy_all exits 1 at the end.",
                        flush=True,
                    )
                    deferred_failures(args).append(str(e))
        else:
            r.bundle_deploy()
    for step in spec.post:
        _run_step(step, spec, r, cfg, target, args)
    return True


def _ontobricks_unchanged(spec: BundleSpec, r, args) -> bool:
    """True when the OntoBricks bundle can skip `bundle deploy`.

    Only when the gate skips its roll, so no input of what its pod runs changed
    since the last successful deploy, AND the app is up on a successful
    deployment. Any doubt (a dry run, --skip-ontobricks, an unreadable app, a
    deployment still pending) deploys it as before.
    """
    if spec.key != "ontobricks" or args.dry_run:
        return False
    if getattr(args, "skip_ontobricks", False) or _gate(args).runs("ontobricks_roll"):
        return False
    return r.ontobricks_app_is_current()


# Bundles whose deploy goes through the experiment guard instead of a plain
# `bundle deploy`. The slot bundle, bundles/slots/mlflow, is
# factory_preview's, never CD's.
GUARDED_EXPERIMENT_BUNDLES = frozenset({"mlflow"})


# Bundles that need a newer CLI than the rest, and why. An older CLI does not
# refuse them; it deploys them wrong or not at all, so check before deploying.
MIN_CLI = {
    # `resources.apps.*.config` rides deployments from 0.283.0 (databricks/cli
    # #4271; older CLIs silently DROP the config and the reviewer pod boots with
    # no env), and on the direct engine app updates sent forward_user_access_token
    # in the update mask and got a 400 until 1.15.0 (a 1.14.1 regression,
    # databricks/cli#6510).
    "apps": (
        (1, 15, 0),
        "app config.env needs 0.283.0, and direct-engine app updates 400 on the "
        "forward_user_access_token update mask before 1.15.0",
    ),
    # The dev model services: 1.15.0 deployed this bundle as empty, with only
    # "Warning: unknown field: model_services".
    "ai_gateway": (
        (1, 17, 0),
        "the model_services resource first ships in 1.17.0; older CLIs skip it "
        "with only an 'unknown field' warning",
    ),
    # The ontobricks app carries resources.apps.*.config like the apps bundle,
    # so it needs the same floor (config rides deployments from 0.283.0; direct-
    # engine app updates 400 on the forward_user_access_token mask before 1.15.0).
    "ontobricks": (
        (1, 15, 0),
        "the ontobricks app uses resources.apps.*.config (needs 0.283.0) and the "
        "direct engine (needs 1.15.0 for app updates)",
    ),
    # The site app is a direct-engine app update too.
    "demos": (
        (1, 15, 0),
        "the site app is updated on the direct engine, which 400s app updates on "
        "the forward_user_access_token mask before 1.15.0",
    ),
}


def _assert_cli_supports(order: list[str]) -> None:
    """Fail before deploying anything if this CLI cannot deploy every bundle."""
    needs = [key for key in order if key in MIN_CLI]
    if not needs:
        return
    out = subprocess.run(
        ["databricks", "version"], capture_output=True, text=True
    ).stdout.strip()
    m = re.search(r"v?(\d+)\.(\d+)\.(\d+)", out)
    if not m:
        raise SystemExit(f"cannot parse databricks CLI version from {out!r}")
    version = tuple(map(int, m.groups()))
    for key in needs:
        minimum, why = MIN_CLI[key]
        if version < minimum:
            raise SystemExit(
                f"databricks CLI {out} is too old for the {key} bundle: it needs "
                f">= {'.'.join(map(str, minimum))} ({why})"
            )


# Targets only CD may deploy (see main). staging is prod's twin in prod's
# workspace; dev and prod keep their laptop paths (docs/deploy-with-github-actions.md).
CD_ONLY_TARGETS = frozenset({"staging"})

# Arguments that let a staging deploy pass without the hand-over of production's
# copied roles or without rolling the reviewer, whose boot re-grants the agent's
# reads (reviewer_app/migrations/checkpoint_reads.py). A staging deploy is
# full, so these refuse there: argparse dest -> the flag a caller typed.
STAGING_PARTIAL_FLAGS = {
    "only": "--only",
    "from_key": "--from",
    "changed_since": "--changed-since",
    "skip_app_roll": "--skip-app-roll",
    "skip_workspace_pre": "--skip-workspace-pre",
    "skip_lakebase_roles": "--skip-lakebase-roles",
}


def staging_partial_flags(args) -> list[str]:
    """The STAGING_PARTIAL_FLAGS this run sets."""
    return [flag for dest, flag in STAGING_PARTIAL_FLAGS.items() if getattr(args, dest)]


# The target a CD job is pinned to: .github/workflows/deploy.yml sets it from
# the same input as the job's GitHub Environment, which holds the credential.
# A manual run's extra arguments follow CD's own --target, and argparse keeps
# the last one (in any spelling: --target=prod, --targ prod). Without the pin, a
# staging-only job given `--target prod` would deploy prod on staging's
# credential, past staging's preflight and prod's approval.
PINNED_TARGET_ENV = "LAKERCM_PINNED_TARGET"


def pinned_target_error(target: str, environ=os.environ) -> str | None:
    """Why this run may not deploy `target`, or None when it may.

    Under GitHub Actions the pin is required, and the parsed --target must
    equal it. A laptop has no Environment, so it has no pin unless one is set
    by hand, which is then honored the same way.
    """
    pinned = (environ.get(PINNED_TARGET_ENV) or "").strip()
    if not pinned:
        if environ.get("GITHUB_ACTIONS") == "true":
            return (
                f"{PINNED_TARGET_ENV} is not set: under GitHub Actions the target "
                "must be pinned to the job's Environment "
                "(.github/workflows/deploy.yml)"
            )
        return None
    if target != pinned:
        return (
            f"--target {target!r}, but this run is pinned to {pinned!r}, its "
            "GitHub Environment: extra arguments can't change the target"
        )
    return None


# The bundle var appended to the agent's PGAPPNAME (bundles/apps/resources/
# agent_app.yml). Empty on every other target.
PG_APPNAME_TAG_VAR = "BUNDLE_VAR_agent_pg_appname_tag"


def staging_pg_appname_tag(environ=os.environ) -> str:
    """ "@<GITHUB_RUN_ID>-<GITHUB_RUN_ATTEMPT>": this run's tag on the agent's
    Postgres application_name, so the check after the roll
    (Runner.verify_staging_agent_reads) counts only sessions of the deployment
    this run made. A stopped agent's start makes a deployment of its own
    (Runner.start_stopped_staging_agent starts it before the upload), so an
    untagged name can't tell the two apart.
    Raises ValueError when either id is missing or isn't a number.
    """
    run_id = (environ.get("GITHUB_RUN_ID") or "").strip()
    attempt = (environ.get("GITHUB_RUN_ATTEMPT") or "").strip()
    if not (run_id.isdigit() and attempt.isdigit()):
        raise ValueError(
            f"GITHUB_RUN_ID={run_id!r} and GITHUB_RUN_ATTEMPT={attempt!r}: staging "
            "tags the agent's Postgres sessions with both, so both must be set"
        )
    return f"@{run_id}-{attempt}"


def preflight(target: str, *, dry_run: bool = False, names_only: bool = False) -> None:
    """staging's isolation preflight, on the foundation bundle's resolved values
    (it declares no lookups, so its summary resolves on a new environment).

    names_only runs G1 alone, for --stop-apps: the app names it stops must be
    staging's, and nothing else is touched.
    """
    found = BY_KEY["foundation"]
    apply_bundle_state_isolation(found.dir)
    resolved = _vars(_bundle_summary(target, found.dir))
    if names_only:
        staging_preflight.check_names(resolved, staging_preflight.declared_vars())
        return
    staging_preflight.run(resolved, dry_run=dry_run)


def stop_apps(target: str, *, dry_run: bool = False) -> int:
    """Stop the target's reviewer and agent apps, and deploy nothing.

    The names come from the foundation bundle's summary, which declares no
    lookups, so it resolves whatever else the target has deployed. A missing or
    already stopped app is not an error (Runner.stop_apps).
    """
    found = BY_KEY["foundation"]
    apply_bundle_state_isolation(found.dir)
    cfg = load_config(target, bundle_dir=found.dir)
    Runner(
        cfg, dry_run=dry_run, bundle_dir=found.dir, bundle_name=found.bundle_name
    ).stop_apps()
    print(f"\n=== stopped {cfg.reviewer_app_name} and {cfg.agent_app_name} ===")
    return 0


def select_bundles(args, ap: argparse.ArgumentParser) -> list[str]:
    """The bundle keys this run deploys, in deploy order: --only or --from,
    then the target's own (BundleSpec.targets), then the ones in this tree.

    Reads only the registry and the checkout, so main calls it before anything
    connects or writes. A required bundle with no folder (bundle_registry.
    in_tree) raises SystemExit("REFUSED: ..."); an optional one is left out.
    """
    order = list(DEPLOY_ORDER)
    if args.only:
        if args.only not in BY_KEY:
            ap.error(f"unknown bundle {args.only!r}; known: {', '.join(order)}")
        order = [args.only]
    elif args.from_key:
        if args.from_key not in BY_KEY:
            ap.error(f"unknown bundle {args.from_key!r}; known: {', '.join(order)}")
        order = order[order.index(args.from_key) :]
    # Bundles scoped to other targets (bundle_registry: BundleSpec.targets).
    elsewhere = [key for key in order if not BY_KEY[key].deploys_to(args.target)]
    if elsewhere:
        print(f"Not for target {args.target!r}: {', '.join(elsewhere)}", flush=True)
        order = [key for key in order if key not in elsewhere]
    # Optional bundles this tree doesn't have (the release copy leaves them
    # out, BundleSpec.optional).
    try:
        order, absent = in_tree(order)
    except MissingBundle as e:
        raise SystemExit(f"REFUSED: {e}") from None
    if absent:
        print(f"Not in this tree (optional): {', '.join(absent)}", flush=True)
    return order


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--target", required=True, help="dev / staging / prod")
    ap.add_argument("--only", help="deploy just this one bundle key")
    ap.add_argument(
        "--from", dest="from_key", help="deploy from this bundle key onward"
    )
    ap.add_argument(
        "--changed-since",
        metavar="REF",
        help="git ref or range to diff against. Every bundle still deploys; "
        "this only lets the expensive post-steps (the Genie eval, an app pod "
        "roll) be skipped when nothing they are built from changed. Omit it "
        "and nothing is skipped.",
    )
    ap.add_argument(
        "--full",
        action="store_true",
        help="ignore --changed-since and run every step (the forced-full escape hatch)",
    )
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--skip-validate", action="store_true")
    ap.add_argument("--skip-sp-sync", action="store_true")
    ap.add_argument(
        "--skip-app-bootstrap",
        action="store_true",
        help="do not pre-create missing apps (their service principals) before "
        "the bundles that grant to them",
    )
    ap.add_argument("--skip-orphan-scrub", action="store_true")
    ap.add_argument("--skip-pg-host-sync", action="store_true")
    ap.add_argument("--skip-lakebase-roles", action="store_true")
    ap.add_argument("--skip-catalog-grants", action="store_true")
    ap.add_argument("--skip-reference-data", action="store_true")
    ap.add_argument("--skip-corpus-integrity", action="store_true")
    ap.add_argument("--skip-semantic-layer", action="store_true")
    ap.add_argument(
        "--skip-forward-sync",
        action="store_true",
        help="skip the Lakebase forward sync (the copy of gold the apps read)",
    )
    ap.add_argument(
        "--skip-reverse-cdf",
        action="store_true",
        help="do not create or wait for the Lakebase change data feed into the "
        "analytics pipeline's lb_*_history tables",
    )
    ap.add_argument("--skip-governance-layer", action="store_true")
    ap.add_argument(
        "--skip-genie-space",
        action="store_true",
        help="skip every Genie space's genie_verify post-step "
        "(round-trip/smoke/eval); the spaces themselves still deploy with "
        "their bundles",
    )
    ap.add_argument(
        "--skip-destination-probe",
        action="store_true",
        help="skip the ai_gateway bundle's destination_probe post-step (a direct "
        "call to every model its services route to); the services still deploy",
    )
    ap.add_argument(
        "--skip-agent-prompt",
        action="store_true",
        help="skip the apps bundle's agent_prompt pre-step (ensure the agent's "
        "prompt resolves @champion, as this deploy's identity); the apps still "
        "deploy",
    )
    ap.add_argument("--skip-app-roll", action="store_true")
    ap.add_argument("--skip-preflight", action="store_true")
    ap.add_argument(
        "--skip-ontobricks",
        action="store_true",
        help="skip the ontobricks post-steps (app roll/start + registry "
        "bootstrap); the app resource still deploys with the bundle",
    )
    ap.add_argument(
        "--ontobricks-rebuild",
        action="store_true",
        help="re-materialise the LakeRCM graph from the already-published "
        "domain: use when the DATA changed (new documents landed). The "
        "bootstrap is otherwise a no-op on a built graph",
    )
    ap.add_argument(
        "--ontobricks-reimport",
        action="store_true",
        help="re-register the LakeRCM domain DEFINITION, then rebuild: use when "
        "lakercm_domain_content.py changed (a new class or relationship). "
        "Without this an ontology change deploys to a silent no-op -- the code "
        "ships and the graph keeps its old shape",
    )
    ap.add_argument(
        "--skip-workspace-pre",
        action="store_true",
        help="skip the once-only SP-sync + orphan-scrub (use for --only re-deploys)",
    )
    ap.add_argument(
        "--stop-apps",
        action="store_true",
        help="stop the target's two apps and deploy nothing. staging only: CD "
        "runs it once prod has deployed the release staging tested",
    )
    args = ap.parse_args()
    # First, before any other check reads the target or anything connects.
    pin_error = pinned_target_error(args.target)
    if pin_error:
        ap.error(pin_error)
    if re.match(r"^pv\d+$", args.target):
        # A preview slot shares dev's data plane: this orchestrator's
        # workspace-wide steps (SP-drift sync, orphan-grant scrub, Lakebase roles
        # and migrations, every bundle) must never run for one.
        ap.error(
            f"{args.target} is a preview slot: deploy it with "
            f"scripts/factory_preview.sh deploy {args.target}"
        )
    if args.target in CD_ONLY_TARGETS and os.environ.get("GITHUB_ACTIONS") != "true":
        # staging shares prod's workspace and Lakebase project, and the deployer
        # is a workspace admin there. Only CD deploys it (.github/workflows/
        # cd.yml), from the commit it tested; a laptop or an agent never does.
        ap.error(
            f"{args.target} deploys only from GitHub Actions (cd.yml), not by hand"
        )
    if args.stop_apps and args.target not in CD_ONLY_TARGETS:
        ap.error(f"--stop-apps is for staging only, not {args.target}")
    if args.target in CD_ONLY_TARGETS and not args.stop_apps:
        partial = staging_partial_flags(args)
        if partial:
            # Before the preflight or anything else connects.
            raise SystemExit(
                f"REFUSED ({args.target}): {', '.join(partial)} would let the "
                "deploy skip the reviewer's roll or the hand-over of production's "
                "copied roles, and the reviewer's boot is what re-grants the "
                "agent's reads. Staging deploys in full: drop them."
            )
        try:
            tag = staging_pg_appname_tag()
        except ValueError as e:
            raise SystemExit(f"REFUSED ({args.target}): {e}") from None
        # Before any bundle renders it; every subprocess inherits it.
        os.environ[PG_APPNAME_TAG_VAR] = tag
        print(f"The agent's Postgres sessions carry the tag {tag!r}", flush=True)
    # The bundle list, and the tree check with it, before staging's preflight
    # or anything else connects or writes: a tree missing a required bundle
    # stops every run here, --stop-apps included.
    order = select_bundles(args, ap)
    if args.target in CD_ONLY_TARGETS:
        # Before anything writes, on every staging run, a reused branch
        # included (scripts/staging_preflight.py).
        try:
            preflight(args.target, dry_run=args.dry_run, names_only=args.stop_apps)
        except staging_preflight.Refused as e:
            raise SystemExit(f"REFUSED ({args.target}): {e}") from None
    if args.stop_apps:
        return stop_apps(args.target, dry_run=args.dry_run)

    # Which expensive post-steps this change needs. Every bundle deploys either
    # way; a Gate only ever removes an app roll or the Genie eval, and it fails
    # closed to "run everything" (scripts/deploy_gating.py).
    args.gate = gate_for(None if args.full else args.changed_since)
    print(f"{args.gate.describe()}", flush=True)
    _assert_cli_supports(order)

    # ── Workspace-wide PRE steps, ONCE (fresh-workspace lookup priming +
    # SP-drift sync + orphan-grant scrub). Bound to the foundation bundle dir:
    # foundation declares NO lookups, so its `bundle summary` (via load_config)
    # succeeds even on a brand-new empty workspace where the warehouse/pipeline
    # don't exist yet. The priming below sets BUNDLE_VAR_* in this process, which
    # every later load_config/deploy inherits (env beats the auto-loaded
    # variable-overrides.json but not a declared lookup — verified), so the
    # downstream bundles that DO declare those lookups can `bundle summary`
    # instead of hard-failing on "failed to resolve warehouse/pipeline".
    #   bundle_dir only affects where SP-drift/reconcile overrides persist —
    # env propagation covers the run.
    if not args.skip_workspace_pre and not args.dry_run:
        found = BY_KEY["foundation"]
        apply_bundle_state_isolation(found.dir)
        cfg0 = load_config(args.target, bundle_dir=found.dir)
        r0 = Runner(cfg0, bundle_dir=found.dir, bundle_name=found.bundle_name)
        # Fresh-workspace FIRST pass: seed PENDING placeholders for lookup ids
        # whose real resource doesn't exist yet. Idempotent + guarded — on an
        # existing workspace (serverless prod, dev) the resources are found and
        # nothing is primed, so this is a no-op there. reconcile_lookup_ids
        # (foundation/pipelines post-steps) later swaps PENDING for the real ids.
        r0.prime_lookup_placeholders()
        # Fresh workspace: create the apps (no compute) FIRST, so their service
        # principals exist before foundation, mlflow and pipelines grant to
        # them; the sync below then exports their real ids. No-op otherwise.
        if not args.skip_app_bootstrap:
            r0.bootstrap_apps()
        if not args.skip_sp_sync:
            r0.sync_sp_client_ids()
        # The target's own checkpoint group, with the (now live) agent SP in it;
        # exports checkpoint_role_name / checkpoint_group_id for every bundle.
        r0.ensure_checkpoint_group()
        if not args.skip_orphan_scrub:
            r0.scrub_orphan_grants()

    # Every bind step, before the first bundle deploy. A refusal exits
    # here; a bundle with nothing to adopt is left out of the loop.
    skipped = bind_phase(order, args.target, args)
    skipped += [
        key
        for key in order
        if key not in skipped and not deploy_bundle(BY_KEY[key], args.target, args)
    ]

    print("\n=== deploy_all complete ===")
    print(f"  target:  {args.target}")
    print(f"  bundles: {', '.join(k for k in order if k not in skipped)}")
    if skipped:
        print(f"  skipped: {', '.join(skipped)} (see the WARNING above)")
    failures = deferred_failures(args)
    for failure in failures:
        print(f"  FAILED:  {failure}")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
