"""Decide which expensive deploy work a change actually needs.

Every bundle but one still deploys on every run: `bundle deploy` is idempotent,
the cheap bundles are seconds each, and running them is what corrects drift
someone introduced in the workspace UI. What this module gates is the handful of
IMPERATIVE post-steps that are not cheap-idempotent — they burn wall clock, LLM
tokens and app downtime:

    genie_verify   511s of a 895s dev deploy: a 15-question benchmark eval plus
                   5 smoke conversations, run even for a docs-only change. One
                   key per Genie space: the main space's is
                   `genie_verify`, every other registered space's
                   `genie_verify:<bundle>` (scripts/genie_space_registry.py).
    app pod rolls  ~40s each plus a restart, and today BOTH apps roll even when
                   only one of them changed.
    ontobricks     the OntoBricks app's upload AND roll, which always go
     _roll         together. Its source is the gitignored build/ontobricks tree
                   at a pinned commit, not a repo dir, so it cannot be
                   attributed through APP_SOURCES. Its `bundle deploy` re-uploads
                   ~1,900 files (2m11s on dev, 2026-12-07) and the roll rebuilds
                   the app (2m22s), so the bundle is the one exception to
                   "every bundle deploys": both are skipped when none of
                   ONTOBRICKS_INPUTS changed, on a forced-full run too, because
                   nothing outside those inputs reaches what its pod runs.
                   A changed path the gate can't attribute rolls it, forced run
                   or not. deploy_all still deploys and rolls it when the app
                   isn't up on a successful deployment.

Two rules make this safe to get wrong:

1. **Fail closed.** Anything this module cannot attribute forces a full run.
   No baseline ref, an unreadable diff, a path that matches nothing it knows
   about: full run.
2. **When in doubt, roll.** `bundle deploy` uploads app source but does NOT
   roll the pod (AGENTS.md lists "Apps show stale code after deploy" as a known
   failure). Uploaded-but-not-running code is worse than a redundant restart,
   so the app patterns are deliberately generous.

Both the laptop path and CD call this, so a deploy behaves the same wherever it
runs. Gating is OFF unless a caller passes a baseline ref. CD passes the commit
it last deployed (scripts/cd_gate_baseline.py), never merely the previous push:
CD supersedes queued runs, so the previous push may never have been deployed.
"""

from __future__ import annotations

import re
import subprocess
from dataclasses import dataclass, field
from pathlib import Path

from genie_space_registry import GENIE_SPACES, MAIN_BUNDLE, GenieSpace

REPO_ROOT = Path(__file__).resolve().parent.parent

# Inputs that reach every bundle, every app's environment, or the orchestration
# itself. A touch here gates nothing.
#
# bundles/_shared holds variables.yml and targets.yml, and app env is declared
# as ${var.*}/value_from, so a variable change genuinely requires a pod roll.
# requirements files change what the pods install.
FORCES_FULL: tuple[str, ...] = (
    r"^bundles/_shared/",
    r"^scripts/(deploy_all|_deploy_lib|bundle_registry|deploy_gating|cd_gate_baseline)\.py$",
    r"^scripts/(deploy|_deploy_env)\.sh$",
    r"^\.github/(workflows|actions)/",
    r"(^|/)requirements[^/]*\.(txt|in)$",
)

# An app rolls when its own source changes. Anything under the apps bundle is
# app config/env, which belongs to both.
APP_SOURCES: dict[str, tuple[str, ...]] = {
    "reviewer_app": (r"^reviewer_app/",),
    "agent_app": (r"^agent_app/",),
}
APP_CONFIG: tuple[str, ...] = (r"^bundles/apps/",)

# What the main Genie space is built from: the bundle, the content/render/verify
# scripts and the space registry, and the gold layer whose tables and metric
# views the space registers — a shape change there can break the space without
# the eval.
GENIE_INPUTS: tuple[str, ...] = (
    r"^bundles/genie/",
    r"^scripts/(genie_space_content|render_genie_space|verify_genie_space"
    r"|genie_space_registry)\.py$",
    r"^scripts/create_semantic_layer\.py$",
    r"^pipelines/gold/",
)


def _space_inputs(space: GenieSpace) -> tuple[str, ...]:
    """A registered space's inputs: its bundle folder and content module, the
    shared render/verify/registry scripts, and whatever else it declares."""
    return (
        rf"^bundles/{re.escape(space.bundle)}/",
        rf"^scripts/({re.escape(space.content)}|render_genie_space"
        r"|verify_genie_space|genie_space_registry)\.py$",
        *space.inputs,
    )


def genie_inputs_by_bundle(
    spaces: tuple[GenieSpace, ...] = GENIE_SPACES,
) -> dict[str, tuple[str, ...]]:
    """Every Genie space's inputs, by bundle. The main space keeps
    GENIE_INPUTS; each other registered space derives its own, so a change to
    one space's content module verifies that space and no other. Two spaces in
    one bundle share that bundle's key, with both sets of inputs."""
    by_bundle: dict[str, tuple[str, ...]] = {MAIN_BUNDLE: GENIE_INPUTS}
    for space in spaces:
        if space.bundle != MAIN_BUNDLE:
            by_bundle[space.bundle] = by_bundle.get(space.bundle, ()) + _space_inputs(
                space
            )
    return by_bundle


GENIE_INPUTS_BY_BUNDLE: dict[str, tuple[str, ...]] = genie_inputs_by_bundle()


def genie_verify_step(bundle: str | None = None) -> str:
    """The gate key of a bundle's genie_verify: the main space keeps the bare
    `genie_verify`, every other space gets `genie_verify:<bundle>`."""
    if bundle in (None, MAIN_BUNDLE):
        return "genie_verify"
    return f"genie_verify:{bundle}"


def gateable_steps(inputs_by_bundle: dict[str, tuple[str, ...]]) -> frozenset[str]:
    """The steps a change can skip: the OntoBricks roll and every space's
    genie_verify key."""
    return frozenset(
        {"ontobricks_roll", *(genie_verify_step(b) for b in inputs_by_bundle)}
    )


# What the OntoBricks app's pod actually runs: its bundle (the app resource's
# config/env, the pinned commit in ontobricks.lock.json, our combined_app.py
# entrypoint) and the fetcher that materializes that commit. `bundle deploy`
# uploads the fetched tree but does not roll the pod, so a change here needs the
# roll or the app keeps serving the old source. Nothing else does — which is the
# point: the OntoBricks app is not in APP_SOURCES (its source is the gitignored
# build/ontobricks tree, not a repo dir), so without this its roll would run on
# every dev deploy, including a docs-only one. bundles/_shared holds the
# variables its app config interpolates, so a change there reaches the pod too.
ONTOBRICKS_INPUTS: tuple[str, ...] = (
    r"^bundles/ontobricks/",
    r"^scripts/fetch_ontobricks_source\.py$",
    r"^bundles/_shared/",
)

# Paths that never justify an expensive step on their own.
IGNORABLE: tuple[str, ...] = (
    r"^docs/",
    r"^README\.md$",
    r"^SECURITY\.md$",
    r"^CONTRIBUTING\.md$",
    r"^NOTICE$",
    r"^LICENSE$",
    r"^CODEOWNERS$",
    r"^AGENTS\.md$",
    r"^\.gitignore$",
    r"(^|/)[^/]*\.md$",
    # The project site publishes through .github/workflows/pages.yml. No bundle
    # deploys it, so a site-only change needs nothing beyond the bundle deploys.
    r"^site/",
)

# Directories whose contents this module can attribute to a bundle, and which
# therefore do not trip the fail-closed "unknown path" branch. Not a claim that a
# change here is cheap -- only that it is understood.
#
# jobs/ holds the task code every bundles/jobs resource points at
# (jobs/load_document_chunks.py, jobs/triage_review_queue.py, ...), exactly as
# pipelines/ holds the SQL the pipelines bundle points at. It was missing here,
# so ANY change under jobs/ landed in `unknown` and forced a full deploy with the
# reason "jobs/<file>.py is not attributable" -- which read as a gap in the map
# rather than as a cost decision, and meant the gate never applied to job code at
# all. Fail-closed was doing its job; the map was incomplete.
ATTRIBUTABLE_DIRS: tuple[str, ...] = (
    r"^bundles/",
    r"^pipelines/",
    r"^scripts/",
    r"^jobs/",
)

GATEABLE_STEPS: frozenset[str] = gateable_steps(GENIE_INPUTS_BY_BUNDLE)


@dataclass(frozen=True)
class Gate:
    """What this change needs. `full` means gate nothing but the OntoBricks
    app, which follows only its own inputs (see the module docstring)."""

    full: bool = True
    apps_to_roll: frozenset[str] = frozenset(APP_SOURCES)
    skip_steps: frozenset[str] = frozenset()
    reasons: tuple[str, ...] = field(default=())

    def runs(self, step: str, bundle: str | None = None) -> bool:
        """Whether `step` runs. genie_verify is per bundle: `bundle` picks the
        space (None or the main bundle is the main space). A bundle with no
        registered inputs is never skipped, so it always verifies."""
        if step == "genie_verify":
            step = genie_verify_step(bundle)
        return step not in self.skip_steps

    def describe(self) -> str:
        if self.full:
            text = "gating off — full deploy (" + "; ".join(self.reasons) + ")"
            if self.skip_steps:
                text += "; still skipping, since none of its inputs changed: "
                text += ", ".join(sorted(self.skip_steps))
            return text
        parts = [
            "rolling: " + (", ".join(sorted(self.apps_to_roll)) or "no apps"),
        ]
        if self.skip_steps:
            parts.append("skipping: " + ", ".join(sorted(self.skip_steps)))
        return "gated deploy — " + "; ".join(parts)


def _matches(path: str, patterns: tuple[str, ...]) -> bool:
    return any(re.search(p, path) for p in patterns)


def _attributable(path: str) -> bool:
    """A path this module can say the work of (FORCES_FULL aside)."""
    return (
        _matches(path, IGNORABLE)
        or _matches(path, APP_CONFIG)
        or any(_matches(path, pats) for pats in GENIE_INPUTS_BY_BUNDLE.values())
        or any(_matches(path, pats) for pats in APP_SOURCES.values())
        or _matches(path, ATTRIBUTABLE_DIRS)
    )


def changed_files(ref: str, repo_root: Path = REPO_ROOT) -> list[str] | None:
    """Files changed between `ref` and HEAD, or None when git cannot say.

    HEAD, not the working tree. A CD step that rewrites a tracked file before
    the deploy step (the registry setup once rewrote the npm lockfile's hosts)
    would otherwise count as a `reviewer_app/` change: the reviewer rolled on
    every CD run whatever the commit held. The gate describes the commit being
    deployed.

    `ref` may be a commit, a range (`a...b`) or a branch. None is the
    fail-closed answer and forces a full deploy.
    """
    if not ref:
        return None
    # A range already names both endpoints; a bare ref needs HEAD, or the
    # working tree leaks into the answer.
    endpoints = [ref] if ".." in ref else [ref, "HEAD"]
    try:
        out = subprocess.run(
            ["git", "diff", "--name-only", *endpoints],
            cwd=repo_root,
            capture_output=True,
            text=True,
            check=True,
        ).stdout
    except (OSError, subprocess.CalledProcessError):
        return None
    return [line for line in out.splitlines() if line.strip()]


def decide(files: list[str] | None) -> Gate:
    """Map a changed-file list onto the work it actually requires."""
    if files is None:
        return Gate(reasons=("no readable baseline",))
    if not files:
        # A deploy with no diff still deploys every bundle; it just needs none
        # of the expensive extras.
        return Gate(
            full=False,
            apps_to_roll=frozenset(),
            skip_steps=GATEABLE_STEPS,
            reasons=("no files changed",),
        )

    forced = [f for f in files if _matches(f, FORCES_FULL)]
    unknown = [
        f for f in files if not _matches(f, FORCES_FULL) and not _attributable(f)
    ]
    if forced:
        # Everything runs except the OntoBricks app's upload and roll: a
        # workflow, deploy-script or requirements change doesn't change what
        # its pod runs. Not when one of its own inputs changed too, and
        # not when any other path is unattributable: that path fails closed
        # here exactly as it does alone.
        onto = frozenset(
            ()
            if unknown or any(_matches(f, ONTOBRICKS_INPUTS) for f in files)
            else ("ontobricks_roll",)
        )
        reasons = (f"{forced[0]} affects every bundle",)
        if unknown:
            reasons += (f"{unknown[0]} is not attributable",)
        return Gate(reasons=reasons, skip_steps=onto)

    if unknown:
        return Gate(reasons=(f"{unknown[0]} is not attributable",))

    if any(_matches(f, APP_CONFIG) for f in files):
        apps = frozenset(APP_SOURCES)
    else:
        apps = frozenset(
            app
            for app, pats in APP_SOURCES.items()
            if any(_matches(f, pats) for f in files)
        )

    skip = frozenset(
        step
        for step, pats in (
            *(
                (genie_verify_step(bundle), pats)
                for bundle, pats in GENIE_INPUTS_BY_BUNDLE.items()
            ),
            ("ontobricks_roll", ONTOBRICKS_INPUTS),
        )
        if not any(_matches(f, pats) for f in files)
    )
    return Gate(full=False, apps_to_roll=apps, skip_steps=skip)


def gate_for(ref: str | None, repo_root: Path = REPO_ROOT) -> Gate:
    """The gate for a baseline ref; no ref means gating is off."""
    if not ref:
        return Gate(reasons=("no --changed-since given",))
    return decide(changed_files(ref, repo_root))
