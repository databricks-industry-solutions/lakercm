"""Every Genie space a bundle deploys from a content module.

Pure data, so the deploy gate, the render, the deploy library and the tests can
all import it without importing each other. One entry per space:

    bundle    the bundle_registry key whose `genie_spaces` resource is the space
    resource  that resource's key in the bundle's summary
    content   the content module under scripts/ (SPACE_TITLE,
              SPACE_DESCRIPTION, build_serialized_space, SMOKE_CHECKS, plus the
              strict job's ids and rules: verify_genie_space.py --content)
    out       the rendered serialized_space file, repo-relative, which the
              resource's file_path reads
    inputs    gating regexes beyond the derived ones (the bundle's folder and
              the content, render, verify and registry scripts). The main space
              declares none: its inputs stay deploy_gating.GENIE_INPUTS.

The Denial Trends space (bundles/demos) is not here. It renders from a
template through denials_demo.render_space, has no genie_verify, and is slated for
retirement.

A new space adds its entry in the same PR as its content module, after the
bundle's BundleSpec exists (render_genie_space.py exits 2 on an entry whose
bundle isn't registered).
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class GenieSpace:
    bundle: str
    resource: str
    content: str
    out: str
    inputs: tuple[str, ...] = ()


MAIN_BUNDLE = "genie"

GENIE_SPACES: tuple[GenieSpace, ...] = (
    GenieSpace(
        MAIN_BUNDLE,
        "lakercm_genie_space",
        "genie_space_content",
        "bundles/genie/lakercm.geniespace.json",
    ),
    # The denials RCA space. Its inputs are what its sources are built
    # from: the reader objects and trusted functions (denials_rca_sql), the
    # layer step that creates them, the reference content they read, and the
    # denials feed (pipelines/denials/ and its pipeline resource).
    GenieSpace(
        "denials_rca",
        "denials_rca_space",
        "denials_rca_space_content",
        "bundles/denials_rca/denials_rca.geniespace.json",
        inputs=(
            r"^scripts/(denials_rca_sql|create_denials_rca_layer|denials_reference_content"
            r"|seed_reference_data|payer_policy_content)\.py$",
            r"^pipelines/denials/",
            r"^bundles/pipelines/resources/denials_pipeline\.yml$",
        ),
    ),
)


def spaces_for(bundle: str) -> tuple[GenieSpace, ...]:
    """The registered spaces a bundle deploys, in registry order."""
    return tuple(s for s in GENIE_SPACES if s.bundle == bundle)
