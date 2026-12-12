"""What a change is allowed to skip, and what it must never skip.

The deploy still runs every bundle; these tests pin the two expensive
post-steps that gating may remove — the Genie eval and an app pod roll — and,
more importantly, every case that must fall back to running everything.

    python3 -m unittest scripts.tests.test_deploy_gating
"""

from __future__ import annotations

import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

REPO = Path(__file__).resolve().parents[2]
for _p in (REPO / "scripts",):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import deploy_all as D  # noqa: E402
import deploy_gating as G  # noqa: E402


class TestFailsClosed(unittest.TestCase):
    """Anything it cannot attribute runs the whole deploy."""

    def test_no_ref_gates_nothing(self):
        self.assertTrue(G.gate_for(None).full)
        self.assertTrue(G.gate_for("").full)

    def test_an_unreadable_diff_gates_nothing(self):
        self.assertIsNone(G.changed_files("definitely-not-a-ref-xyz"))
        self.assertTrue(G.decide(None).full)

    def test_a_default_gate_runs_everything(self):
        gate = G.Gate()
        self.assertTrue(gate.full)
        self.assertTrue(gate.runs("genie_verify"))
        self.assertEqual(gate.apps_to_roll, frozenset(G.APP_SOURCES))

    def test_a_caller_that_never_set_a_gate_runs_everything(self):
        # Any direct deploy_bundle caller, including the existing tests.
        self.assertTrue(D._gate(SimpleNamespace()).full)

    def test_an_unattributable_path_runs_everything(self):
        gate = G.decide(["some/new/toplevel/thing.conf"])
        self.assertTrue(gate.full)


class TestJobTaskCode(unittest.TestCase):
    """jobs/ holds the task code the bundles/jobs resources point at.

    It was absent from the attributable set, so every change under jobs/ fell
    into the fail-closed branch as "not attributable" and forced a full deploy.
    That was the map being incomplete, not a cost decision about job code.
    """

    def test_job_task_code_is_attributable(self):
        gate = G.decide(["jobs/load_document_chunks.py"])
        self.assertFalse(gate.full)
        self.assertEqual(gate.reasons, ())

    def test_a_job_only_change_rolls_no_app(self):
        # Job code runs on a jobs cluster, not in an app pod.
        gate = G.decide(["jobs/triage_review_queue.py"])
        self.assertEqual(gate.apps_to_roll, frozenset())

    def test_a_job_only_change_does_not_pay_for_the_genie_eval(self):
        gate = G.decide(["jobs/gepa_optimize.py"])
        self.assertFalse(gate.runs("genie_verify"))

    def test_attributable_does_not_mean_undeployed(self):
        # The gate never decides WHICH bundles deploy -- every bundle always
        # does -- so making jobs/ attributable cannot stop job code shipping.
        # It only stops the app rolls and the Genie eval it never needed.
        gate = G.decide(["jobs/load_document_chunks.py"])
        self.assertFalse(gate.full)
        self.assertTrue(set(G.GATEABLE_STEPS).issuperset(gate.skip_steps))

    def test_a_still_unknown_toplevel_dir_keeps_failing_closed(self):
        # Widening the set must not weaken the fallback it lives beside.
        self.assertTrue(G.decide(["terraform/main.tf"]).full)


class TestSharedInputsForceEverything(unittest.TestCase):
    def test_shared_variables_reach_every_bundle_and_every_app_env(self):
        # App env is ${var.*}/value_from, so a variable change needs a roll.
        for path in (
            "bundles/_shared/variables.yml",
            "bundles/_shared/targets.yml",
        ):
            self.assertTrue(G.decide([path]).full, path)

    def test_the_orchestration_itself(self):
        for path in (
            "scripts/deploy_all.py",
            "scripts/_deploy_lib.py",
            "scripts/bundle_registry.py",
            "scripts/deploy_gating.py",
            "scripts/deploy.sh",
            "scripts/_deploy_env.sh",
            ".github/workflows/cd.yml",
            ".github/actions/setup/action.yml",
        ):
            self.assertTrue(G.decide([path]).full, path)

    def test_requirements_change_what_the_pods_install(self):
        for path in (
            "agent_app/requirements.txt",
            "reviewer_app/requirements.txt",
            "dev_tools/requirements-dev.txt",
        ):
            self.assertTrue(G.decide([path]).full, path)


class TestAppRolls(unittest.TestCase):
    def test_only_the_app_that_changed_rolls(self):
        gate = G.decide(["reviewer_app/routes/documents.py"])
        self.assertFalse(gate.full)
        self.assertEqual(gate.apps_to_roll, frozenset({"reviewer_app"}))

        gate = G.decide(["agent_app/agent/tools.py"])
        self.assertEqual(gate.apps_to_roll, frozenset({"agent_app"}))

    def test_both_roll_when_both_changed(self):
        gate = G.decide(["reviewer_app/main.py", "agent_app/main.py"])
        self.assertEqual(gate.apps_to_roll, frozenset({"reviewer_app", "agent_app"}))

    def test_app_config_belongs_to_both_apps(self):
        # config:/env lives in the apps bundle, not in either app's source.
        gate = G.decide(["bundles/apps/resources/app.yml"])
        self.assertEqual(gate.apps_to_roll, frozenset({"reviewer_app", "agent_app"}))

    def test_a_frontend_change_rolls_the_reviewer(self):
        gate = G.decide(["reviewer_app/frontend/src/pages/ChatPage.jsx"])
        self.assertEqual(gate.apps_to_roll, frozenset({"reviewer_app"}))

    def test_nothing_rolls_for_a_docs_only_change(self):
        gate = G.decide(["docs/agent-llm-endpoint.md", "README.md"])
        self.assertEqual(gate.apps_to_roll, frozenset())

    def test_a_site_only_change_gates_like_a_docs_only_one(self):
        # Pages publishes the site; no bundle reads it. Without the entry a
        # site edit fell through to "not attributable" and a full deploy.
        gate = G.decide(["site/index.html", "site/build.py"])
        self.assertFalse(gate.full)
        self.assertEqual(gate.apps_to_roll, frozenset())
        self.assertEqual(gate.skip_steps, G.GATEABLE_STEPS)


class TestGenieVerify(unittest.TestCase):
    """511s of a 895s deploy. It runs when the space's inputs move."""

    def test_it_runs_for_the_spaces_own_inputs(self):
        for path in (
            "bundles/genie/resources/genie_space.yml",
            "scripts/genie_space_content.py",
            "scripts/render_genie_space.py",
            "scripts/verify_genie_space.py",
        ):
            self.assertTrue(G.decide([path]).runs("genie_verify"), path)

    def test_it_runs_when_the_gold_layer_it_reads_moves(self):
        # A shape change in gold or the metric views can break the space's
        # registered tables, which only the verify would catch.
        for path in (
            "pipelines/gold/gold_extraction_labels.sql",
            "scripts/create_semantic_layer.py",
        ):
            self.assertTrue(G.decide([path]).runs("genie_verify"), path)

    def test_it_is_skipped_for_an_app_only_change(self):
        gate = G.decide(["reviewer_app/routes/health.py"])
        self.assertFalse(gate.runs("genie_verify"))

    def test_it_is_skipped_for_a_docs_only_change(self):
        self.assertFalse(G.decide(["docs/plans/whatever.md"]).runs("genie_verify"))

    def test_a_silver_pipeline_change_does_not_pay_for_the_eval(self):
        gate = G.decide(["pipelines/silver/silver_validate_codes.sql"])
        self.assertFalse(gate.runs("genie_verify"))


class TestOntobricksRoll(unittest.TestCase):
    """The OntoBricks app's source is the gitignored build/ontobricks tree, not a
    repo dir, so APP_SOURCES cannot attribute it. Its roll needs its own gate or
    it runs on every dev deploy."""

    def test_its_own_inputs_earn_the_roll(self):
        for f in (
            "bundles/ontobricks/ontobricks.lock.json",
            "bundles/ontobricks/resources/ontobricks_app.yml",
            "bundles/ontobricks/app/combined_app.py",
            "scripts/fetch_ontobricks_source.py",
        ):
            with self.subTest(changed=f):
                self.assertTrue(G.decide([f]).runs("ontobricks_roll"))

    def test_an_unrelated_change_skips_it(self):
        for f in ("docs/foo.md", "reviewer_app/main.py", "pipelines/gold/g.sql"):
            with self.subTest(changed=f):
                self.assertFalse(G.decide([f]).runs("ontobricks_roll"))

    def test_a_full_run_still_rolls_it(self):
        self.assertTrue(
            G.decide(["bundles/_shared/variables.yml"]).runs("ontobricks_roll")
        )
        self.assertTrue(G.decide(None).runs("ontobricks_roll"))

    def test_a_forced_full_run_leaves_it_alone(self):
        """A workflow, deploy-script or requirements change forces a full
        run, but it doesn't change what the OntoBricks pod runs. That run
        re-uploaded ~1,900 files and rebuilt the app for nothing (2026-12-07)."""
        for f in (
            ".github/workflows/cd.yml",
            ".github/actions/setup-deploy-tools/action.yml",
            "scripts/deploy_all.py",
            "scripts/_deploy_lib.py",
            "agent_app/requirements.txt",
        ):
            with self.subTest(changed=f):
                gate = G.decide([f])
                self.assertTrue(gate.full)
                self.assertFalse(gate.runs("ontobricks_roll"))
                # Everything else still runs on a full deploy.
                self.assertTrue(gate.runs("genie_verify"))
                self.assertEqual(gate.apps_to_roll, frozenset(G.APP_SOURCES))

    def test_a_forced_full_run_with_an_unattributable_path_rolls_it(self):
        """Fail closed holds on a forced run too (review s2774). An unknown
        path rolls OntoBricks on its own, so a workflow change beside it
        mustn't turn that into a skip, whatever the order."""
        for files in (
            [".github/workflows/cd.yml", "some/new/toplevel/thing.conf"],
            ["some/new/toplevel/thing.conf", "scripts/deploy_all.py"],
        ):
            with self.subTest(files=files):
                gate = G.decide(files)
                self.assertTrue(gate.full)
                self.assertTrue(gate.runs("ontobricks_roll"))
                self.assertIn(
                    "some/new/toplevel/thing.conf is not attributable",
                    "; ".join(gate.reasons),
                )

    def test_a_forced_full_run_with_only_known_paths_still_leaves_it_alone(self):
        gate = G.decide(
            [".github/workflows/cd.yml", "docs/foo.md", "reviewer_app/main.py"]
        )
        self.assertTrue(gate.full)
        self.assertFalse(gate.runs("ontobricks_roll"))

    def test_a_forced_full_run_with_its_own_input_rolls_it(self):
        gate = G.decide(
            [".github/workflows/cd.yml", "bundles/ontobricks/ontobricks.lock.json"]
        )
        self.assertTrue(gate.full)
        self.assertTrue(gate.runs("ontobricks_roll"))

    def test_shared_variables_are_one_of_its_inputs(self):
        # Its app config interpolates ${var.*}.
        self.assertTrue(
            G.decide(["bundles/_shared/targets.yml"]).runs("ontobricks_roll")
        )

    def test_an_unattributable_path_still_rolls_it(self):
        # Fail closed stays fail closed.
        self.assertTrue(
            G.decide(["some/new/toplevel/thing.conf"]).runs("ontobricks_roll")
        )

    def test_the_log_says_a_full_run_skipped_it(self):
        text = G.decide([".github/workflows/cd.yml"]).describe()
        self.assertIn("full deploy", text)
        self.assertIn("still skipping", text)
        self.assertIn("ontobricks_roll", text)


class TestDescribeSaysWhatItDid(unittest.TestCase):
    """A deploy log has to explain why it skipped something."""

    def test_a_full_run_gives_its_reason(self):
        text = G.decide(["bundles/_shared/variables.yml"]).describe()
        self.assertIn("full deploy", text)
        self.assertIn("variables.yml", text)

    def test_a_gated_run_names_what_it_rolled_and_skipped(self):
        text = G.decide(["agent_app/main.py"]).describe()
        self.assertIn("agent_app", text)
        self.assertIn("genie_verify", text)


class TestItDiffsTheCommitNotTheWorkingTree(unittest.TestCase):
    """The regression that rolled the reviewer on every CD run.

    A CD step that rewrites a tracked file before the deploy step (the registry
    setup once rewrote the npm lockfile's hosts) counted as a `reviewer_app/`
    change when the gate diffed the working tree, so it rolled the reviewer
    whatever the commit held.
    """

    LOCKFILE = "reviewer_app/frontend/package-lock.json"

    def _git(self, *args: str) -> str:
        return subprocess.run(
            ["git", *args],
            cwd=self.repo,
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.repo = Path(tmp.name)
        self._git("init", "-q")
        self._git("config", "user.email", "test@example.com")
        self._git("config", "user.name", "test")
        self._git("config", "commit.gpgsign", "false")
        (self.repo / self.LOCKFILE).parent.mkdir(parents=True)
        (self.repo / self.LOCKFILE).write_text("https://registry.npmjs.org\n")
        (self.repo / "docs").mkdir()
        (self.repo / "docs" / "note.md").write_text("one\n")
        self._git("add", "-A")
        self._git("commit", "-qm", "base")
        self.base = self._git("rev-parse", "HEAD")
        # The commit under deploy: docs only, so nothing should roll.
        (self.repo / "docs" / "note.md").write_text("two\n")
        self._git("commit", "-aqm", "docs only")

    def test_an_uncommitted_rewrite_does_not_roll_the_app(self):
        # A CI-time rewrite of a tracked file, before the gate reads the diff.
        (self.repo / self.LOCKFILE).write_text("https://mirror.example.com/npm\n")
        files = G.changed_files(self.base, repo_root=self.repo)
        self.assertEqual(files, ["docs/note.md"])
        self.assertEqual(G.decide(files).apps_to_roll, frozenset())

    def test_a_committed_app_change_still_rolls(self):
        (self.repo / "reviewer_app" / "main.py").write_text("x\n")
        self._git("add", "-A")
        self._git("commit", "-qm", "app change")
        files = G.changed_files(self.base, repo_root=self.repo)
        self.assertIn("reviewer_app/main.py", files)
        self.assertEqual(G.decide(files).apps_to_roll, frozenset({"reviewer_app"}))

    def test_a_range_ref_is_still_honored(self):
        # A range names both endpoints itself; HEAD must not be appended to it.
        self.assertEqual(
            G.changed_files(f"{self.base}...HEAD", repo_root=self.repo),
            ["docs/note.md"],
        )


class TestRealGitDiff(unittest.TestCase):
    def test_it_reads_this_repos_history(self):
        files = G.changed_files("HEAD~1")
        # Either a real list or None (a shallow clone); never a crash.
        self.assertTrue(files is None or isinstance(files, list))


if __name__ == "__main__":
    unittest.main()
