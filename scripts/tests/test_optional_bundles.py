"""Optional bundles: a tree without one skips it; a missing required one fails.

The public release copy leaves the dev-only demos bundle out (.gitattributes
export-ignore; scripts/tests/test_public_release_hygiene.py checks the archive).
bundle_registry marks it optional, and everything that walks the registry skips
it on a tree without its folder: deploy_all's bundle list and the genie_render
step's render of its space. Every other bundle must be there.

These run against throwaway trees (bundle_registry.BUNDLES_ROOT patched), so
they pass the same in this repository and in a release copy.

Run from the repo root:
    python3 -m unittest scripts.tests.test_optional_bundles
"""

from __future__ import annotations

import contextlib
import io
import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

_SCRIPTS_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, _SCRIPTS_DIR)

import bundle_registry as R  # noqa: E402

DEMOS_STEPS = {"site_build", "demos_bind", "site_roll"}


class _Tree(unittest.TestCase):
    """A bundles/ tree with a folder for every registered bundle but `without`."""

    def tree(self, *without: str) -> Path:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name) / "bundles"
        for key in R.DEPLOY_ORDER:
            if key not in without:
                (root / key).mkdir(parents=True)
                (root / key / "databricks.yml").write_text(f"bundle:\n  name: {key}\n")
        patcher = mock.patch.object(R, "BUNDLES_ROOT", root)
        patcher.start()
        self.addCleanup(patcher.stop)
        return root


class TestTheRegistry(_Tree):
    def test_only_the_demos_bundle_is_optional_and_it_is_dev_only(self):
        # Optional means "the release copy may leave it out"; a bundle that
        # deploys beyond dev must always be there.
        self.assertEqual([s.key for s in R.BUNDLES if s.optional], ["demos"])
        for spec in R.BUNDLES:
            if spec.optional:
                self.assertEqual(spec.targets, ("dev",), spec.key)

    def test_a_full_tree_has_every_bundle(self):
        self.tree()
        self.assertEqual(R.in_tree(R.DEPLOY_ORDER), (R.DEPLOY_ORDER, []))

    def test_an_absent_optional_bundle_is_split_off_in_order(self):
        self.tree("demos")
        present, absent = R.in_tree(R.DEPLOY_ORDER)
        self.assertEqual(present, [k for k in R.DEPLOY_ORDER if k != "demos"])
        self.assertEqual(absent, ["demos"])
        self.assertFalse(R.BY_KEY["demos"].in_tree())

    def test_every_absent_required_bundle_fails_by_name(self):
        for key in [s.key for s in R.BUNDLES if not s.optional]:
            with self.subTest(bundle=key):
                self.tree(key, "demos")
                with self.assertRaises(R.MissingBundle) as ctx:
                    R.in_tree(R.DEPLOY_ORDER)
                self.assertIn(f"no folder for {key} (", str(ctx.exception))
                self.assertNotIn("demos", str(ctx.exception))

    def test_a_file_where_the_folder_should_be_is_not_a_bundle(self):
        root = self.tree("apps")
        (root / "apps").write_text("not a folder\n")
        with self.assertRaises(R.MissingBundle):
            R.in_tree(["foundation", "apps"])


class TestDeployAllSkipsAnAbsentOptionalBundle(_Tree):
    """deploy_all.main's bundle list, each bundle's deploy recorded, not run."""

    def main(self, target="dev", *argv):
        import deploy_all as D

        deployed: list[str] = []
        cli_checked: list[list[str]] = []

        def deploy(spec, target, args):
            deployed.append(spec.key)
            return True

        argv = ["deploy_all.py", "--target", target, "--skip-workspace-pre", *argv]
        out = io.StringIO()
        with (
            mock.patch.object(sys, "argv", argv),
            mock.patch.dict(os.environ, {D.PINNED_TARGET_ENV: target}),
            mock.patch.object(
                D, "_assert_cli_supports", side_effect=cli_checked.append
            ),
            mock.patch.object(D, "gate_for", return_value=mock.Mock()),
            mock.patch.object(D, "deploy_bundle", side_effect=deploy),
            mock.patch.object(D, "bind_phase", side_effect=lambda *a: []),
            mock.patch.object(D.subprocess, "run", side_effect=AssertionError),
            mock.patch("sys.stdout", out),
        ):
            try:
                code = D.main()
            except SystemExit as e:
                code = e
        return SimpleNamespace(
            code=code, deployed=deployed, cli=cli_checked, out=out.getvalue()
        )

    @staticmethod
    def _for(target):
        return [k for k in R.DEPLOY_ORDER if R.BY_KEY[k].deploys_to(target)]

    def test_dev_without_demos_deploys_the_rest_and_exits_0(self):
        self.tree("demos")
        run = self.main("dev")
        self.assertEqual(run.code, 0)
        want = [k for k in self._for("dev") if k != "demos"]
        self.assertEqual(run.deployed, want)
        self.assertEqual(run.cli, [want])
        steps = {s for k in run.deployed for s in R.BY_KEY[k].pre + R.BY_KEY[k].post}
        self.assertEqual(steps & DEMOS_STEPS, set())
        self.assertEqual(run.out.count("Not in this tree (optional): demos\n"), 1)
        self.assertNotIn("skipped:", run.out)
        self.assertNotIn("FAILED", run.out)

    def test_dev_with_demos_still_deploys_it_last(self):
        self.tree()
        run = self.main("dev")
        self.assertEqual(run.code, 0)
        self.assertEqual(run.deployed, self._for("dev"))
        self.assertEqual(run.deployed[-1], "demos")
        self.assertNotIn("Not in this tree", run.out)

    def test_a_missing_required_bundle_stops_before_anything_deploys(self):
        self.tree("apps", "demos")
        run = self.main("dev")
        self.assertIsInstance(run.code, SystemExit)
        self.assertTrue(
            str(run.code.code).startswith("REFUSED: no folder for apps ("),
            run.code.code,
        )
        self.assertEqual(run.deployed, [])
        self.assertEqual(run.cli, [])

    def test_a_target_demos_doesnt_deploy_to_never_mentions_it(self):
        self.tree("demos")
        run = self.main("prod")
        self.assertEqual(run.code, 0)
        self.assertEqual(run.deployed, self._for("prod"))
        self.assertNotIn("Not in this tree", run.out)

    def test_only_demos_on_a_tree_without_it_deploys_nothing(self):
        self.tree("demos")
        run = self.main("dev", "--only", "demos")
        self.assertEqual(run.code, 0)
        self.assertEqual(run.deployed, [])
        self.assertIn("Not in this tree (optional): demos\n", run.out)


class TestAMissingRequiredBundleStopsEveryTargetBeforeItConnects(_Tree):
    """The tree check runs before staging's preflight, which can create a
    Lakebase branch and endpoint, and before every other step that connects or
    writes: on every target, and with --stop-apps."""

    # Each deploy_all name that reaches the workspace or writes, recorded and
    # never run. The tag env var a staging run sets is only this process's.
    WORKSPACE = (
        ("preflight", None),
        ("stop_apps", 0),
        ("apply_bundle_state_isolation", None),
        ("_bundle_summary", {}),
        ("load_config", mock.Mock()),
        ("Runner", mock.Mock()),
        ("gate_for", mock.Mock()),
        ("_assert_cli_supports", None),
        ("deploy_bundle", True),
    )
    # Staging first: its preflight is the step the review caught.
    RUNS = (
        ("staging", ()),
        ("staging", ("--full",)),
        ("staging", ("--dry-run",)),
        ("staging", ("--stop-apps",)),
        ("dev", ()),
        ("dev", ("--dry-run",)),
        ("prod", ()),
    )

    def main(self, target, *argv):
        import deploy_all as D

        calls: list[str] = []

        def record(name, result):
            def f(*a, **k):
                calls.append(name)
                return result

            return f

        # A CD job's env: Actions, the Environment's pin, the run ids.
        env = {
            "GITHUB_ACTIONS": "true",
            D.PINNED_TARGET_ENV: target,
            "GITHUB_RUN_ID": "45312248227",
            "GITHUB_RUN_ATTEMPT": "1",
        }
        argv = ["deploy_all.py", "--target", target, *argv]
        out = io.StringIO()
        with contextlib.ExitStack() as stack:
            stack.enter_context(mock.patch.object(sys, "argv", argv))
            stack.enter_context(mock.patch.dict(os.environ, env))
            for name, result in self.WORKSPACE:
                stack.enter_context(
                    mock.patch.object(D, name, side_effect=record(name, result))
                )
            # bind_phase binds live objects (vs_bind): recorded, never run. A
            # fresh list each call, since main extends what it returns.
            stack.enter_context(
                mock.patch.object(
                    D,
                    "bind_phase",
                    side_effect=lambda *a: calls.append("bind_phase") or [],
                )
            )
            for owner, name in (
                (D.staging_preflight, "run"),
                (D.subprocess, "run"),
                (D.subprocess, "check_output"),
            ):
                stack.enter_context(
                    mock.patch.object(
                        owner,
                        name,
                        side_effect=record(f"{owner.__name__}.{name}", None),
                    )
                )
            stack.enter_context(
                mock.patch(
                    "databricks.sdk.WorkspaceClient",
                    side_effect=record("WorkspaceClient", None),
                )
            )
            stack.enter_context(mock.patch("sys.stdout", out))
            try:
                code = D.main()
            except SystemExit as e:
                code = e
        return SimpleNamespace(code=code, calls=calls, out=out.getvalue())

    @staticmethod
    def _required(target):
        return [
            k
            for k in R.DEPLOY_ORDER
            if not R.BY_KEY[k].optional and R.BY_KEY[k].deploys_to(target)
        ]

    def test_staging_refuses_before_its_preflight_and_every_workspace_call(self):
        for target, extra in self.RUNS:
            for key in self._required(target):
                with self.subTest(target=target, extra=extra, missing=key):
                    self.tree(key, "demos")
                    run = self.main(target, *extra)
                    self.assertIsInstance(run.code, SystemExit)
                    self.assertTrue(
                        str(run.code.code).startswith(
                            f"REFUSED: no folder for {key} ("
                        ),
                        run.code.code,
                    )
                    self.assertEqual(run.calls, [])
                    self.assertNotIn("Not in this tree", run.out)

    def test_a_tree_with_every_required_bundle_still_gets_there(self):
        # The control: the same mocks, a tree without only the optional demos
        # bundle. Staging's preflight still comes first, --stop-apps still stops
        # the apps and deploys nothing, and dev and prod deploy.
        for target, extra in self.RUNS:
            with self.subTest(target=target, extra=extra):
                self.tree("demos")
                run = self.main(target, *extra)
                self.assertEqual(run.code, 0, run.out)
                if target == "staging":
                    self.assertEqual(run.calls[0], "preflight")
                    self.assertEqual(run.calls.count("preflight"), 1)
                if "--stop-apps" in extra:
                    self.assertEqual(run.calls, ["preflight", "stop_apps"])
                else:
                    self.assertEqual(
                        run.calls.count("deploy_bundle"), len(self._required(target))
                    )
                self.assertNotIn("staging_preflight.run", run.calls)
                self.assertNotIn("subprocess.run", run.calls)
                self.assertNotIn("WorkspaceClient", run.calls)


class TestTheGenieRenderSkipsTheAbsentDemosSpace(_Tree):
    """render_genie_space.py renders the genie space, and the demos space only
    when the demos bundle is in the tree (the genie bundle's genie_render)."""

    def render(self):
        import denials_demo
        import render_genie_space

        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        out = Path(tmp.name) / "genie" / "lakercm.geniespace.json"
        demos_out = Path(tmp.name) / "demos.geniespace.json"
        argv = [
            "render_genie_space.py",
            "--catalog",
            "cat",
            "--out",
            str(out),
            "--demos-out",
            str(demos_out),
        ]
        stdout = io.StringIO()
        with (
            mock.patch.object(sys, "argv", argv),
            mock.patch.object(denials_demo, "render_space") as render_space,
            mock.patch("sys.stdout", stdout),
        ):
            code = render_genie_space.main()
        self.assertEqual(code, 0)
        self.assertTrue(out.is_file())
        return render_space, demos_out, stdout.getvalue()

    def test_without_demos_only_the_genie_space_is_rendered(self):
        self.tree("demos")
        render_space, _, out = self.render()
        render_space.assert_not_called()
        self.assertIn("bundles/demos is not in this tree", out)

    def test_with_demos_its_space_is_rendered_too(self):
        self.tree()
        render_space, demos_out, out = self.render()
        render_space.assert_called_once_with("cat", out=demos_out)
        self.assertNotIn("not in this tree", out)


if __name__ == "__main__":
    unittest.main()
