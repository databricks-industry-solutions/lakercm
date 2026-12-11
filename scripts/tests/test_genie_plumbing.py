"""One Genie plumbing for every space, and the generic layer step.

scripts/genie_space_registry.py lists the spaces. Each is rendered, gated,
checked for its sources and verified per bundle. The main space keeps its
gate key, its inputs and its CD argv; a second space is covered by registering
it, with no other edit. `layer:<stem>` runs scripts/<stem>.py with the four
layer flags.

Offline: subprocess, the workspace client and the bundle summary are stubbed.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import types
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import pytest

_SCRIPTS_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, _SCRIPTS_DIR)

import _deploy_lib as L  # noqa: E402
import bundle_registry as R  # noqa: E402
import deploy_all as D  # noqa: E402
import deploy_gating as G  # noqa: E402
import genie_space_registry as GSR  # noqa: E402
import render_genie_space as RG  # noqa: E402
from databricks.sdk.errors import NotFound  # noqa: E402

MAIN = next(s for s in GSR.GENIE_SPACES if s.bundle == GSR.MAIN_BUNDLE)

FAKE = GSR.GenieSpace(
    "denials_rca",
    "denials_rca_space",
    "denials_rca_space_content",
    "bundles/denials_rca/denials_rca.geniespace.json",
    inputs=(r"^pipelines/denials/",),
)


def _runner(**cfg_overrides):
    cfg = L.Config(
        target="dev",
        project_id="lakercm",
        branch_id="dev",
        endpoint_id="primary",
        pg_host="",
        catalog="cat",
        schema="lakercm",
        reviewer_app_name="lakercm",
        agent_app_name="lakercm-agent",
        reviewer_sp_client_id="",
        agent_sp_client_id="",
        checkpoint_role_name="",
        documents_pipeline_name="lakercm-documents-pipeline",
        analytics_pipeline_name="lakercm-analytics-pipeline",
        input_volume="/Volumes/cat/lakercm/documents_input",
        output_volume="/Volumes/cat/lakercm/documents_output",
        auto_verdict_threshold="0.85",
        **cfg_overrides,
    )
    with mock.patch.object(L, "_workspace_client", return_value=object()):
        r = L.Runner(cfg)
    return r


@pytest.fixture
def two_spaces(monkeypatch):
    """The gate as it is once a second space registers."""
    by_bundle = G.genie_inputs_by_bundle(GSR.GENIE_SPACES + (FAKE,))
    monkeypatch.setattr(G, "GENIE_INPUTS_BY_BUNDLE", by_bundle)
    monkeypatch.setattr(G, "GATEABLE_STEPS", G.gateable_steps(by_bundle))
    return by_bundle


# ── the registry ───────────────────────────────────────────────────────────


def test_registry_main_out_equals_genie_space_json():
    assert L.REPO_ROOT / MAIN.out == L.GENIE_SPACE_JSON
    assert RG._DEFAULT_OUT == L.GENIE_SPACE_JSON
    assert MAIN.content == "genie_space_content"
    assert MAIN.inputs == ()  # its inputs stay deploy_gating.GENIE_INPUTS


def test_registry_bundles_exist_in_bundle_registry():
    for space in GSR.GENIE_SPACES:
        assert space.bundle in R.BY_KEY, space
        doc = "\n".join(
            p.read_text() for p in (R.BY_KEY[space.bundle].dir / "resources").glob("*")
        )
        assert f"{space.resource}:" in doc, space
    # Every bundle with a Genie step has a registered space, so none is
    # verified against the wrong content module.
    for spec in R.BUNDLES:
        steps = spec.pre + spec.post
        if "genie_verify" in steps or "genie_sources" in steps:
            assert GSR.spaces_for(spec.key), spec.key


def test_registry_names_are_plain_identifiers():
    # Bundle and content go into gating regexes and module imports.
    for space in GSR.GENIE_SPACES:
        assert re.fullmatch(r"[a-z0-9_]+", space.bundle), space
        assert re.fullmatch(r"[a-z0-9_]+", space.content), space
        assert re.fullmatch(r"[a-z0-9_]+", space.resource), space


def test_w28_demos_space_is_not_registered():
    assert "demos" not in {s.bundle for s in GSR.GENIE_SPACES}


# ── gating ─────────────────────────────────────────────────────────────────

MATRIX = [
    "bundles/genie/resources/genie_space.yml",
    "scripts/genie_space_content.py",
    "scripts/render_genie_space.py",
    "scripts/verify_genie_space.py",
    "scripts/genie_space_registry.py",
    "scripts/create_semantic_layer.py",
    "pipelines/gold/claims_coding_metrics.sql",
    "pipelines/silver/x.sql",
    "reviewer_app/main.py",
    "agent_app/agent/tools.py",
    "docs/x.md",
    "jobs/load_document_chunks.py",
    "bundles/jobs/resources/x.yml",
    "scripts/deploy_all.py",
    "scripts/denials_rca_space_content.py",
    "bundles/denials_rca/databricks.yml",
]


@pytest.mark.parametrize("path", MATRIX)
def test_main_gate_unchanged(path):
    gate = G.decide([path])
    assert gate.runs("genie_verify") == gate.runs("genie_verify", bundle="genie")
    before = gate.full or G._matches(path, G.GENIE_INPUTS)
    assert gate.runs("genie_verify") == before


def test_main_gate_key_is_unchanged():
    assert G.genie_verify_step() == G.genie_verify_step("genie") == "genie_verify"
    assert G.GENIE_INPUTS_BY_BUNDLE["genie"] is G.GENIE_INPUTS
    assert "genie_verify" in G.GATEABLE_STEPS


@pytest.mark.parametrize("space", [FAKE, *GSR.GENIE_SPACES[1:]], ids=lambda s: s.bundle)
def test_content_only_edit_runs_only_that_spaces_verify(space, monkeypatch):
    by_bundle = G.genie_inputs_by_bundle(GSR.GENIE_SPACES + (space,))
    monkeypatch.setattr(G, "GENIE_INPUTS_BY_BUNDLE", by_bundle)
    monkeypatch.setattr(G, "GATEABLE_STEPS", G.gateable_steps(by_bundle))
    gate = G.decide([f"scripts/{space.content}.py"])
    assert not gate.full
    assert gate.runs("genie_verify", bundle=space.bundle)
    assert not gate.runs("genie_verify")
    assert f"genie_verify:{space.bundle}" not in gate.skip_steps
    assert "genie_verify" in gate.skip_steps


def test_a_new_spaces_bundle_and_declared_inputs_run_its_verify(two_spaces):
    for path in ("bundles/denials_rca/resources/space.yml", "pipelines/denials/a.sql"):
        gate = G.decide([path])
        assert gate.runs("genie_verify", bundle="denials_rca"), path
        assert not gate.runs("genie_verify"), path


def test_a_shared_harness_change_runs_every_space(two_spaces):
    for path in ("scripts/verify_genie_space.py", "scripts/genie_space_registry.py"):
        gate = G.decide([path])
        assert gate.runs("genie_verify") and gate.runs(
            "genie_verify", bundle="denials_rca"
        )


def test_every_registered_space_covers_its_bundle_and_content():
    for space in GSR.GENIE_SPACES:
        for path in (f"scripts/{space.content}.py", f"bundles/{space.bundle}/x.yml"):
            assert G.decide([path]).runs("genie_verify", bundle=space.bundle), path


def test_unregistered_bundle_always_verifies():
    for files in ([], ["docs/x.md"], ["reviewer_app/main.py"]):
        assert G.decide(files).runs("genie_verify", bundle="not_registered")


def test_no_diff_skips_every_space(two_spaces):
    gate = G.decide([])
    assert not gate.runs("genie_verify")
    assert not gate.runs("genie_verify", bundle="denials_rca")
    assert "genie_verify:denials_rca" in G.GATEABLE_STEPS


def test_two_spaces_in_one_bundle_share_its_key():
    second = GSR.GenieSpace("denials_rca", "b", "other_content", "bundles/x.json")
    by_bundle = G.genie_inputs_by_bundle((MAIN, FAKE, second))
    pats = by_bundle["denials_rca"]
    for path in ("scripts/other_content.py", "scripts/denials_rca_space_content.py"):
        assert G._matches(path, pats), path


def test_a_new_spaces_paths_are_attributable(two_spaces):
    assert G._attributable("pipelines/denials/a.sql")


# ── render ─────────────────────────────────────────────────────────────────


def _valid_space(catalog, schema):
    return {
        "version": 2,
        "data_sources": {"tables": [{"identifier": f"{catalog}.{schema}.denials"}]},
        "benchmarks": {"questions": [{"id": "a" * 32, "question": ["q"]}]},
    }


def test_render_writes_every_registered_space_and_w28(monkeypatch, tmp_path):
    mod = types.ModuleType(FAKE.content)
    mod.build_serialized_space = _valid_space
    monkeypatch.setitem(sys.modules, FAKE.content, mod)
    spec = SimpleNamespace(in_tree=lambda: True)
    monkeypatch.setattr(RG, "GENIE_SPACES", GSR.GENIE_SPACES + (FAKE,))
    monkeypatch.setattr(RG, "BY_KEY", dict(RG.BY_KEY, denials_rca=spec))
    render = mock.Mock()
    monkeypatch.setattr(RG.denials_demo, "render_space", render)
    main_out = tmp_path / "main" / "lakercm.geniespace.json"
    argv = ["render_genie_space.py", "--catalog", "c", "--schema", "s"]
    argv += ["--out", str(main_out), "--demos-out", str(tmp_path / "demos.json")]
    argv += ["--out-root", str(tmp_path)]
    monkeypatch.setattr(sys, "argv", argv)
    assert RG.main() == 0
    written = json.loads((tmp_path / FAKE.out).read_text())
    assert written == _valid_space("c", "s")
    main_space = json.loads(main_out.read_text())
    assert main_space["data_sources"]["tables"][0]["identifier"].startswith("c.s.")
    if R.BY_KEY["demos"].in_tree():
        render.assert_called_once_with("c", out=tmp_path / "demos.json")
    # A second render with no change leaves the file alone.
    before = (tmp_path / FAKE.out).stat().st_mtime_ns
    assert RG.main() == 0
    assert (tmp_path / FAKE.out).stat().st_mtime_ns == before


def test_render_of_an_unregistered_bundle_exits_2(monkeypatch, tmp_path, capsys):
    # Not FAKE: denials_rca is a real bundle.
    stray = GSR.GenieSpace("no_such_bundle", "r", "m", "bundles/no_such_bundle/x.json")
    assert stray.bundle not in R.BY_KEY
    monkeypatch.setattr(RG, "GENIE_SPACES", (MAIN, stray))
    with pytest.raises(SystemExit) as e:
        RG.render_registered_spaces("c", "s", tmp_path)
    assert e.value.code == 2
    assert "'no_such_bundle'" in capsys.readouterr().err


def test_render_validates_a_new_space(monkeypatch, tmp_path):
    mod = types.ModuleType(FAKE.content)
    mod.build_serialized_space = lambda c, s: {"version": 1}
    monkeypatch.setitem(sys.modules, FAKE.content, mod)
    monkeypatch.setattr(RG, "GENIE_SPACES", (MAIN, FAKE))
    spec = SimpleNamespace(in_tree=lambda: True)
    monkeypatch.setattr(RG, "BY_KEY", dict(RG.BY_KEY, denials_rca=spec))
    with pytest.raises(SystemExit) as e:
        RG.render_registered_spaces("c", "s", tmp_path)
    assert "version must be 2" in str(e.value.code)
    assert not (tmp_path / FAKE.out).exists()


# ── _deploy_lib: sources and verify per bundle ─────────────────────────────


def _fake_w(existing, functions_missing=(), functions_error=None):
    def get_function(name):
        if functions_error:
            raise functions_error
        if name in functions_missing:
            raise NotFound(f"{name} not found")
        return SimpleNamespace(full_name=name)

    return SimpleNamespace(
        tables=SimpleNamespace(
            exists=lambda full_name: SimpleNamespace(table_exists=full_name in existing)
        ),
        functions=SimpleNamespace(get=get_function),
    )


def test_missing_tables_per_bundle_and_functions(monkeypatch, tmp_path):
    out = tmp_path / "denials.json"
    out.write_text(
        json.dumps(
            {
                "data_sources": {
                    "tables": [{"identifier": "c.s.remit"}, {"identifier": "c.s.gone"}]
                },
                "instructions": {
                    "sql_functions": [
                        {"id": "f" * 32, "identifier": "c.s.denial_rate"},
                        {"id": "e" * 32, "identifier": "c.s.missing_fn"},
                    ]
                },
            }
        )
    )
    entry = GSR.GenieSpace("denials_rca", "r", "m", str(out))  # absolute out
    monkeypatch.setattr(
        L, "spaces_for", lambda b: (entry,) if b == "denials_rca" else ()
    )
    r = _runner()
    r.w = _fake_w({"c.s.remit"}, functions_missing={"c.s.missing_fn"})
    assert r.missing_genie_tables("denials_rca") == ["c.s.gone", "c.s.missing_fn"]
    r.w = _fake_w({"c.s.remit", "c.s.gone"}, functions_error=PermissionError("403"))
    with pytest.raises(PermissionError):
        r.missing_genie_tables("denials_rca")
    with pytest.raises(SystemExit):
        r.missing_genie_tables("unregistered")


def test_the_main_space_still_reads_genie_space_json(monkeypatch, tmp_path):
    rendered = tmp_path / "space.json"
    rendered.write_text(json.dumps({"data_sources": {"tables": [{"identifier": "t"}]}}))
    r = _runner()
    r.w = SimpleNamespace(
        tables=SimpleNamespace(
            exists=lambda full_name: SimpleNamespace(table_exists=False)
        )
    )
    with mock.patch.object(L, "GENIE_SPACE_JSON", rendered):
        assert r.missing_genie_tables() == ["t"]
        assert r.missing_genie_tables("genie") == ["t"]


def _verify_cmds(r, summary, bundle=None, env=None):
    with (
        mock.patch.object(L, "_bundle_summary", return_value=summary),
        mock.patch.object(L.subprocess, "run") as run,
        mock.patch.dict(os.environ, env or {}, clear=False),
    ):
        if env is None:
            os.environ.pop("GENIE_VERIFY_FULL", None)
        r.verify_genie_space(*([bundle] if bundle else []))
    return [c.args[0] for c in run.call_args_list], run


@pytest.mark.parametrize("full", [None, "1"])
def test_cd_argv_for_main_is_byte_identical(full):
    r = _runner()
    r.dry_run = False
    summary = {
        "resources": {
            "genie_spaces": {"lakercm_genie_space": {"id": "sp", "title": "T_dev"}}
        }
    }
    env = {"GENIE_VERIFY_FULL": full} if full else None
    (cmd,), run = _verify_cmds(r, summary, env=env)
    expected = [
        sys.executable,
        str(L.REPO_ROOT / "scripts" / "verify_genie_space.py"),
        "--catalog",
        "cat",
        "--schema",
        "lakercm",
        "--space-id",
        "sp",
        "--title",
        "T_dev",
    ]
    if not full:
        expected += ["--skip-smoke", "--skip-eval"]
    assert cmd == expected
    assert run.call_args.kwargs == {"cwd": L.REPO_ROOT, "check": True}


def test_verify_new_space_passes_content(monkeypatch):
    monkeypatch.setattr(
        L, "spaces_for", lambda b: (FAKE,) if b == "denials_rca" else ()
    )
    r = _runner()
    r.dry_run = False
    summary = {
        "resources": {
            "genie_spaces": {"denials_rca_space": {"id": "sp2", "title": "Denials_dev"}}
        }
    }
    (cmd,), _ = _verify_cmds(r, summary, bundle="denials_rca")
    assert cmd[2:] == [
        "--catalog",
        "cat",
        "--schema",
        "lakercm",
        "--content",
        "denials_rca_space_content",
        "--space-id",
        "sp2",
        "--title",
        "Denials_dev",
        "--skip-smoke",
        "--skip-eval",
    ]


def test_verify_a_registered_space_without_an_id_fails_closed(monkeypatch):
    monkeypatch.setattr(
        L, "spaces_for", lambda b: (FAKE,) if b == "denials_rca" else ()
    )
    r = _runner()
    r.dry_run = False
    with pytest.raises(SystemExit) as e:
        _verify_cmds(r, {"resources": {"genie_spaces": {}}}, bundle="denials_rca")
    assert "bundles/denials_rca" in str(e.value.code)


def test_summary_space_without_registry_entry_fails_closed():
    r = _runner()
    r.dry_run = False
    summary = {
        "resources": {
            "genie_spaces": {
                "lakercm_genie_space": {"id": "sp", "title": "T"},
                "surprise_space": {"id": "sp9", "title": "?"},
            }
        }
    }
    with pytest.raises(SystemExit) as e:
        _verify_cmds(r, summary)
    assert "surprise_space" in str(e.value.code)


def test_verify_dry_run_logs_every_space_and_runs_nothing(monkeypatch, capsys):
    monkeypatch.setattr(L, "spaces_for", lambda b: (FAKE,))
    r = _runner()
    r.dry_run = True
    cmds, run = _verify_cmds(r, {}, bundle="denials_rca")
    run.assert_not_called()
    assert "--content denials_rca_space_content" in capsys.readouterr().out


# ── deploy_all: genie_sources and genie_verify per bundle ──────────────────


def _spec(key):
    return R.BundleSpec(key, f"lakercm-{key}", pre=("genie_render", "genie_sources"))


def test_genie_sources_unmet_line_for_new_space(capsys):
    runner = mock.Mock()
    runner.missing_genie_tables.return_value = ["c.s.remit", "c.s.denial_rate"]
    spec = _spec("denials_rca")
    assert D._run_step("genie_sources", spec, runner, None, "dev", mock.Mock()) is False
    runner.missing_genie_tables.assert_called_once_with("denials_rca")
    out = capsys.readouterr().out
    assert out == (
        "UNMET: the denials_rca Genie space did not deploy: it registers "
        "c.s.remit, c.s.denial_rate, which do not exist yet\n"
    )


def test_genie_sources_main_warning_unchanged(capsys):
    runner = mock.Mock()
    runner.missing_genie_tables.return_value = ["c.s.fact_review"]
    spec = R.BY_KEY["genie"]
    assert D._run_step("genie_sources", spec, runner, None, "dev", mock.Mock()) is False
    runner.missing_genie_tables.assert_called_once_with()  # the call is unchanged
    out = capsys.readouterr().out
    assert out.startswith(
        "  WARNING: skipping the genie bundle: the space registers c.s.fact_review"
    )
    assert "UNMET" not in out


def test_genie_sources_with_every_source_continues():
    runner = mock.Mock()
    runner.missing_genie_tables.return_value = []
    spec = _spec("denials_rca")
    assert D._run_step("genie_sources", spec, runner, None, "dev", mock.Mock()) is None
    runner.missing_genie_tables.assert_called_once_with("denials_rca")


def test_genie_verify_is_gated_per_bundle(capsys, two_spaces):
    spec = _spec("denials_rca")
    args = SimpleNamespace(
        skip_genie_space=False, gate=G.decide(["scripts/genie_space_content.py"])
    )
    runner = mock.Mock()
    D._run_step("genie_verify", spec, runner, None, "dev", args)
    runner.verify_genie_space.assert_not_called()
    runner.log.assert_called_once()
    assert "denials_rca Genie space" in runner.log.call_args.args[0]
    args.gate = G.decide([f"scripts/{FAKE.content}.py"])
    D._run_step("genie_verify", spec, runner, None, "dev", args)
    runner.verify_genie_space.assert_called_once_with("denials_rca")
    main = mock.Mock()
    D._run_step("genie_verify", R.BY_KEY["genie"], main, None, "dev", args)
    main.verify_genie_space.assert_not_called()
    args.gate = G.decide(["scripts/genie_space_content.py"])
    D._run_step("genie_verify", R.BY_KEY["genie"], main, None, "dev", args)
    main.verify_genie_space.assert_called_once_with()


def test_skip_genie_space_skips_every_space():
    args = SimpleNamespace(skip_genie_space=True, gate=G.Gate())
    for spec in (R.BY_KEY["genie"], _spec("denials_rca")):
        runner = mock.Mock()
        D._run_step("genie_verify", spec, runner, None, "dev", args)
        runner.verify_genie_space.assert_not_called()


# ── the generic layer step ──────────────────────────────────────

LAYER = "create_governance_layer"  # an existing script, for the argv


def test_layer_step_runs_the_script_with_the_four_flags():
    r = _runner()
    with mock.patch.object(L.subprocess, "run") as run:
        r.run_layer_script(LAYER)
    run.assert_called_once_with(
        [
            sys.executable,
            str(L.REPO_ROOT / "scripts" / f"{LAYER}.py"),
            "--catalog",
            "cat",
            "--schema",
            "lakercm",
            "--warehouse-name",
            "lakercm_sql_warehouse",
            "--phi-group",
            "lakercm-phi-readers",
        ],
        cwd=L.REPO_ROOT,
        check=True,
    )


def test_layer_step_dry_run_logs_and_does_not_run(capsys):
    r = _runner()
    r.dry_run = True
    with mock.patch.object(L.subprocess, "run") as run:
        r.run_layer_script(LAYER)
    run.assert_not_called()
    out = capsys.readouterr().out
    assert out.startswith("[dry-run] $ ") and f"scripts/{LAYER}.py --catalog cat" in out


@pytest.mark.parametrize("dry_run", [False, True])
@pytest.mark.parametrize("stem", ["", "Gov", "../x", "a-b", "a.b", "a/b", "a\n", " a"])
def test_layer_step_bad_stem_exits_2(stem, dry_run, capsys):
    r = _runner()
    r.dry_run = dry_run
    with mock.patch.object(L.subprocess, "run") as run:
        with pytest.raises(SystemExit) as e:
            r.run_layer_script(stem)
    assert e.value.code == 2
    run.assert_not_called()
    captured = capsys.readouterr()
    assert "must match ^[a-z0-9_]+$" in captured.err
    assert captured.out == ""  # Checked before the dry-run log


@pytest.mark.parametrize("dry_run", [False, True])
def test_layer_step_missing_script_exits_2(dry_run, capsys):
    r = _runner()
    r.dry_run = dry_run
    with mock.patch.object(L.subprocess, "run") as run:
        with pytest.raises(SystemExit) as e:
            r.run_layer_script("no_such_layer_script")
    assert e.value.code == 2
    run.assert_not_called()
    assert "scripts/no_such_layer_script.py does not exist" in capsys.readouterr().err


def test_layer_step_dispatch_from_deploy_all():
    spec = R.BundleSpec("x", "lakercm-x", post=(f"layer:{LAYER}",))
    runner = mock.Mock()
    D._run_step(f"layer:{LAYER}", spec, runner, None, "dev", mock.Mock())
    runner.run_layer_script.assert_called_once_with(LAYER)
    # As a pre step it doesn't skip the bundle.
    assert D._run_step(f"layer:{LAYER}", spec, runner, None, "dev", mock.Mock()) is None
    # `layer:` with no stem reaches the real check.
    real = _runner()
    with pytest.raises(SystemExit) as e:
        D._run_step("layer:", spec, real, real.cfg, "dev", mock.Mock())
    assert e.value.code == 2


def test_layer_step_runs_in_a_bundle_deploy():
    spec = R.BundleSpec(
        "x", "lakercm-x", pre=(f"layer:{LAYER}",), post=(f"layer:{LAYER}",)
    )
    runner = mock.Mock()
    args = mock.Mock(dry_run=False, skip_validate=True)
    with (
        mock.patch.object(D, "apply_bundle_state_isolation"),
        mock.patch.object(D, "load_config"),
        mock.patch.object(D, "Runner", return_value=runner),
    ):
        assert D.deploy_bundle(spec, "dev", args) is True
    assert runner.run_layer_script.call_args_list == [mock.call(LAYER)] * 2
    runner.bundle_deploy.assert_called_once()


def test_layer_script_failure_fails_the_deploy():
    r = _runner()
    boom = subprocess.CalledProcessError(1, ["python", "x"])
    with mock.patch.object(L.subprocess, "run", side_effect=boom):
        with pytest.raises(subprocess.CalledProcessError):
            r.run_layer_script(LAYER)


def _bad_layer_steps(bundles):
    bad = []
    for spec in bundles:
        for step in spec.pre + spec.post:
            if not step.startswith("layer:"):
                continue
            stem = step[len("layer:") :]
            script = L.REPO_ROOT / "scripts" / f"{stem}.py"
            if not L.LAYER_STEM.fullmatch(stem) or not script.is_file():
                bad.append(f"{spec.key}: {step}")
    return bad


def test_every_registered_layer_step_is_valid():
    assert _bad_layer_steps(R.BUNDLES) == []
    # and the walk catches a bad be XS line
    broken = [
        R.BundleSpec("x", "x", post=("layer:Nope", f"layer:{LAYER}", "layer:gone"))
    ]
    assert _bad_layer_steps(broken) == ["x: layer:Nope", "x: layer:gone"]


def test_layer_steps_stay_out_of_cd_precheck():
    import cd_precheck

    assert not any(k.startswith("layer:") for k in cd_precheck.PRE_CONFIG)


def test_rendered_paths_are_repo_relative():
    for space in GSR.GENIE_SPACES:
        assert not Path(space.out).is_absolute(), space
        assert space.out.startswith(f"bundles/{space.bundle}/"), space
