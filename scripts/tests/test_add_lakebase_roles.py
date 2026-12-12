"""Unit tests for scripts/add_lakebase_roles.py — the deployer's own role.

The first CI deploy to a new Lakebase branch failed in the step after this
script: migrate_checkpointer_to_group_role.py connects to Postgres as the
DEPLOYING identity, and the CI deployer (a service principal) had no role on
the branch ("password authentication failed for user '<sp>'"). A laptop
deployer is the project owner and has one.

Run from the repo root:
    python3 -m unittest scripts.tests.test_add_lakebase_roles
"""

from __future__ import annotations

import importlib.util
import os
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

_HAVE_SDK = importlib.util.find_spec("databricks.sdk") is not None
_DEPLOYER = "11111111-2222-3333-4444-555555555555"


def _import_script():
    env = {"REVIEWER_SP_CLIENT_ID": "sp-reviewer", "AGENT_SP_CLIENT_ID": "sp-agent"}
    with mock.patch.dict(os.environ, env):
        sys.modules.pop("add_lakebase_roles", None)
        import add_lakebase_roles

        return add_lakebase_roles


def _workspace(user_name, is_service_principal):
    return SimpleNamespace(
        config=SimpleNamespace(host="https://example.cloud.databricks.com"),
        current_user=SimpleNamespace(me=lambda: SimpleNamespace(user_name=user_name)),
        service_principals=SimpleNamespace(
            list=lambda filter: [object()] if is_service_principal else []
        ),
    )


@unittest.skipUnless(_HAVE_SDK, "databricks-sdk not installed")
class TestDeployerRole(unittest.TestCase):
    def setUp(self):
        self.mod = _import_script()

    def test_a_service_principal_deployer_is_found(self):
        w = _workspace(_DEPLOYER, is_service_principal=True)
        self.assertEqual(self.mod.deploying_service_principal(w), _DEPLOYER)

    def test_a_user_deployer_needs_no_role(self):
        w = _workspace("someone@example.com", is_service_principal=False)
        self.assertIsNone(self.mod.deploying_service_principal(w))

    def _run_main(self, w):
        with (
            mock.patch.object(self.mod, "WorkspaceClient", return_value=w),
            mock.patch.object(self.mod, "ensure_role") as ensure_role,
            mock.patch.object(self.mod, "ensure_group_role"),
            mock.patch.object(
                sys, "argv", ["add_lakebase_roles.py", "--branch", "dev"]
            ),
        ):
            self.mod.main()
        return {c.kwargs["role_id"]: c for c in ensure_role.call_args_list}

    def test_the_ci_deployer_gets_a_superuser_role_on_the_branch(self):
        calls = self._run_main(_workspace(_DEPLOYER, is_service_principal=True))
        deployer = calls["lakercm-deployer-sp"]
        self.assertEqual(
            deployer.args[1:3], ("projects/lakercm/branches/dev", _DEPLOYER)
        )
        self.assertIs(deployer.kwargs["superuser"], True)

    def test_a_laptop_deploy_registers_only_the_app_roles(self):
        calls = self._run_main(
            _workspace("someone@example.com", is_service_principal=False)
        )
        self.assertEqual(set(calls), {"lakercm-reviewer-sp", "lakercm-agent-sp"})


@unittest.skipUnless(_HAVE_SDK, "databricks-sdk not installed")
class TestProjectOwnerRole(unittest.TestCase):
    """On a project the deploy creates, the deployer SP is the owner and already
    has a role for its identity; a second role for it cannot be created."""

    PARENT = "projects/lakercm-dev/branches/production"

    def setUp(self):
        self.mod = _import_script()

    def _client(self, roles):
        from databricks.sdk.errors import NotFound

        w = mock.Mock()
        w.postgres.get_role.side_effect = NotFound("no such role")
        w.postgres.list_roles.return_value = [
            SimpleNamespace(
                name=f"{self.PARENT}/roles/{rid}",
                status=SimpleNamespace(postgres_role=pr),
                spec=None,
            )
            for rid, pr in roles
        ]
        return w

    def test_an_identity_with_the_owner_role_gets_no_second_role(self):
        w = self._client([("owner-f1828f1c", _DEPLOYER)])
        self.mod.ensure_role(
            w, self.PARENT, _DEPLOYER, role_id="lakercm-deployer-sp", superuser=True
        )
        w.postgres.create_role.assert_not_called()

    def test_an_identity_without_a_role_gets_one(self):
        w = self._client([("owner-someone", "someone@example.com")])
        self.mod.ensure_role(
            w, self.PARENT, _DEPLOYER, role_id="lakercm-deployer-sp", superuser=True
        )
        w.postgres.create_role.assert_called_once()
        self.assertEqual(
            w.postgres.create_role.call_args.kwargs["role_id"],
            "lakercm-deployer-sp",
        )


_PROD_GROUP = "lakercm-checkpoint-runtime"
_STAGING_GROUP = "lakercm-checkpoint-runtime-staging"


@unittest.skipUnless(_HAVE_SDK, "databricks-sdk not installed")
class TestRetireInheritedGroupRole(unittest.TestCase):
    """Staging's branch is a child of production and starts with production's
    checkpoint group role, which owns the LangGraph tables there. Run
    45295152046 stopped on it: the checkpointer migration, connected as the
    deployer, could not ALTER OWNER a table that role owns (42501). The role is
    retired through the API instead, its objects reassigned to staging's role."""

    STAGING = "projects/lakercm/branches/staging"

    def setUp(self):
        self.mod = _import_script()

    def _client(self, roles, failing_deletes=0):
        """roles: role_id -> (identity_type, postgres_role), on self.STAGING.
        The first `failing_deletes` deletes fail in wait(), the role still there."""
        from databricks.sdk.errors import NotFound

        live = dict(roles)
        failures = [failing_deletes]
        w = mock.Mock()

        def get_role(name):
            role_id = name.rsplit("/", 1)[-1]
            if role_id not in live:
                raise NotFound(f"no role {name}")
            kind, pg = live[role_id]
            return SimpleNamespace(
                status=SimpleNamespace(identity_type=kind, postgres_role=pg),
                spec=None,
            )

        def delete_role(name, reassign_owned_to=None):
            op = mock.Mock()
            if failures[0]:
                failures[0] -= 1
                op.wait.side_effect = RuntimeError("operation failed")
                return op
            live.pop(name.rsplit("/", 1)[-1], None)
            return op

        w.postgres.get_role.side_effect = get_role
        w.postgres.delete_role.side_effect = delete_role
        return w

    def _half_deployed_branch(self, failing_deletes=0):
        # Today's staging branch: production's group role, copied, and the
        # staging group role the failed run created.
        from databricks.sdk.service.postgres import RoleIdentityType

        group = RoleIdentityType.GROUP
        return self._client(
            {
                _PROD_GROUP: (group, _PROD_GROUP),
                _STAGING_GROUP: (group, _STAGING_GROUP),
            },
            failing_deletes=failing_deletes,
        )

    def test_a_failed_delete_stops_and_the_rerun_retries_it(self):
        w = self._half_deployed_branch(failing_deletes=1)
        with self.assertRaises(RuntimeError):
            self.mod.retire_inherited_group_role(
                w, self.STAGING, _PROD_GROUP, _STAGING_GROUP
            )
        # The copied role is still there, so the rerun deletes it again, with
        # the same successor.
        self.assertTrue(
            self.mod.retire_inherited_group_role(
                w, self.STAGING, _PROD_GROUP, _STAGING_GROUP
            )
        )
        for call in w.postgres.delete_role.call_args_list:
            self.assertEqual(
                call.kwargs["reassign_owned_to"],
                f"{self.STAGING}/roles/{_STAGING_GROUP}",
            )

    def test_the_inherited_role_is_deleted_with_its_objects_reassigned(self):
        w = self._half_deployed_branch()
        retired = self.mod.retire_inherited_group_role(
            w, self.STAGING, _PROD_GROUP, _STAGING_GROUP
        )
        self.assertTrue(retired)
        # The API takes the successor as a role resource path, not a PG name:
        # "Format: projects/{project_id}/branches/{branch_id}/roles/{role_id}".
        w.postgres.delete_role.assert_called_once_with(
            name=f"{self.STAGING}/roles/{_PROD_GROUP}",
            reassign_owned_to=f"{self.STAGING}/roles/{_STAGING_GROUP}",
        )

    def test_a_rerun_after_the_move_is_a_no_op(self):
        w = self._half_deployed_branch()
        self.mod.retire_inherited_group_role(
            w, self.STAGING, _PROD_GROUP, _STAGING_GROUP
        )
        w.postgres.delete_role.reset_mock()
        again = self.mod.retire_inherited_group_role(
            w, self.STAGING, _PROD_GROUP, _STAGING_GROUP
        )
        self.assertFalse(again)
        w.postgres.delete_role.assert_not_called()

    def test_no_role_is_granted_to_anyone_so_nothing_needs_revoking(self):
        w = self._half_deployed_branch()
        self.mod.retire_inherited_group_role(
            w, self.STAGING, _PROD_GROUP, _STAGING_GROUP
        )
        w.postgres.create_role.assert_not_called()
        w.postgres.update_role.assert_not_called()

    def test_only_on_stagings_branch(self):
        for branch in ("production", "prod", "pv1", "dev", "staging-2"):
            w = self._half_deployed_branch()
            with self.assertRaises(RuntimeError):
                self.mod.retire_inherited_group_role(
                    w,
                    f"projects/lakercm/branches/{branch}",
                    _PROD_GROUP,
                    _STAGING_GROUP,
                )
            w.postgres.delete_role.assert_not_called()

    def test_refuses_a_role_that_is_not_the_copied_group_role(self):
        from databricks.sdk.service.postgres import RoleIdentityType

        sp = RoleIdentityType.SERVICE_PRINCIPAL
        group = RoleIdentityType.GROUP
        cases = {
            "a service principal role": (sp, _PROD_GROUP),
            "a group role bound elsewhere": (group, "someone-elses-group"),
        }
        for label, binding in cases.items():
            with self.subTest(label):
                w = self._client(
                    {_PROD_GROUP: binding, _STAGING_GROUP: (group, _STAGING_GROUP)}
                )
                with self.assertRaises(RuntimeError):
                    self.mod.retire_inherited_group_role(
                        w, self.STAGING, _PROD_GROUP, _STAGING_GROUP
                    )
                w.postgres.delete_role.assert_not_called()

    def test_refuses_when_the_target_role_is_missing_or_the_same(self):
        from databricks.sdk.service.postgres import RoleIdentityType

        w = self._client({_PROD_GROUP: (RoleIdentityType.GROUP, _PROD_GROUP)})
        with self.assertRaises(RuntimeError):
            self.mod.retire_inherited_group_role(
                w, self.STAGING, _PROD_GROUP, _STAGING_GROUP
            )
        with self.assertRaises(RuntimeError):
            self.mod.retire_inherited_group_role(
                w, self.STAGING, _PROD_GROUP, _PROD_GROUP
            )
        w.postgres.delete_role.assert_not_called()

    def _run_main(self, argv, checkpoint_role=_STAGING_GROUP):
        order = []
        w = _workspace("someone@example.com", is_service_principal=False)
        with (
            mock.patch.object(self.mod, "WorkspaceClient", return_value=w),
            mock.patch.object(self.mod, "ensure_role"),
            mock.patch.object(
                self.mod,
                "ensure_group_role",
                side_effect=lambda *a, **k: order.append("ensure_group_role"),
            ),
            mock.patch.object(
                self.mod,
                "retire_inherited_group_role",
                side_effect=lambda *a, **k: order.append(("retire", a[1:])),
            ),
            mock.patch.object(self.mod, "CHECKPOINT_ROLE_NAME", checkpoint_role),
            mock.patch.object(sys, "argv", ["add_lakebase_roles.py", *argv]),
        ):
            self.mod.main()
        return order

    def test_main_retires_only_when_asked_and_after_the_own_group_role(self):
        order = self._run_main(
            ["--branch", "staging", "--retire-inherited-group-role", _PROD_GROUP]
        )
        self.assertEqual(
            order,
            [
                "ensure_group_role",
                ("retire", (self.STAGING, _PROD_GROUP, _STAGING_GROUP)),
            ],
        )

    def test_main_without_the_flag_retires_nothing(self):
        for branch in ("dev", "prod", "staging"):
            with self.subTest(branch):
                order = self._run_main(["--branch", branch])
                self.assertEqual(order, ["ensure_group_role"])

    def test_main_refuses_the_flag_without_a_role_to_take_the_objects(self):
        with self.assertRaises(SystemExit):
            self._run_main(
                ["--branch", "staging", "--retire-inherited-group-role", _PROD_GROUP],
                checkpoint_role="",
            )


_PROD_REVIEWER = "af4628b0-077c-4814-8310-8eb43e296720"
_STAGING_REVIEWER = "4c2ad0c9-e208-44dd-9dfc-fd64edace8d6"


class _FakeRoles:
    """A branch's Lakebase roles, role_id -> postgres_role, with the API calls
    the script makes recorded in order."""

    def __init__(self, parent, roles, failing_deletes=0):
        from databricks.sdk.errors import NotFound

        self.parent = parent
        self.live = dict(roles)
        self.calls = []
        # The first N deletes fail in the operation's wait(), role still there.
        self.failing_deletes = failing_deletes
        w = mock.Mock()

        def get_role(name):
            role_id = name.rsplit("/", 1)[-1]
            if role_id not in self.live:
                raise NotFound(f"no role {name}")
            return SimpleNamespace(
                status=SimpleNamespace(postgres_role=self.live[role_id]), spec=None
            )

        def list_roles(parent):
            return [
                SimpleNamespace(
                    name=f"{parent}/roles/{rid}",
                    status=SimpleNamespace(postgres_role=pg),
                    spec=None,
                )
                for rid, pg in self.live.items()
            ]

        def create_role(parent, role, role_id):
            self.calls.append(("create", role_id, role.spec.postgres_role))
            self.live[role_id] = role.spec.postgres_role
            return mock.Mock()

        def delete_role(name, reassign_owned_to=None):
            self.calls.append(("delete", name.rsplit("/", 1)[-1], reassign_owned_to))
            op = mock.Mock()
            if self.failing_deletes:
                self.failing_deletes -= 1
                op.wait.side_effect = RuntimeError("operation failed")
                return op
            self.live.pop(name.rsplit("/", 1)[-1], None)
            return op

        w.postgres.get_role.side_effect = get_role
        w.postgres.list_roles.side_effect = list_roles
        w.postgres.create_role.side_effect = create_role
        w.postgres.delete_role.side_effect = delete_role
        self.w = w


@unittest.skipUnless(_HAVE_SDK, "databricks-sdk not installed")
class TestHandOverStaleRole(unittest.TestCase):
    """On staging's branch a copied app SP role (bound to production's SP) is
    replaced successor-first, so what it owns, the reviewer's Alembic tables,
    is reassigned to staging's SP instead of left to a bare delete, whose
    effect on owned objects the API does not document."""

    STAGING = "projects/lakercm/branches/staging"

    def setUp(self):
        self.mod = _import_script()

    def _ensure(self, branch, roles, hand_over=True):
        fake = _FakeRoles(branch, roles)
        with mock.patch.object(self.mod.time, "sleep"):
            self.mod.ensure_role(
                fake.w,
                branch,
                _STAGING_REVIEWER,
                role_id="lakercm-reviewer-sp",
                superuser=True,
                hand_over=hand_over,
            )
        return fake

    def test_a_fresh_child_creates_the_successor_then_reassigns_to_it(self):
        fake = self._ensure(self.STAGING, {"lakercm-reviewer-sp": _PROD_REVIEWER})
        successor = f"{self.STAGING}/roles/lakercm-reviewer-sp-staging"
        self.assertEqual(
            fake.calls,
            [
                ("create", "lakercm-reviewer-sp-staging", _STAGING_REVIEWER),
                ("delete", "lakercm-reviewer-sp", successor),
            ],
        )
        self.assertEqual(fake.live, {"lakercm-reviewer-sp-staging": _STAGING_REVIEWER})

    def test_the_successor_keeps_the_roles_superuser_flag(self):
        fake = _FakeRoles(self.STAGING, {"lakercm-reviewer-sp": _PROD_REVIEWER})
        with mock.patch.object(self.mod, "_create_role") as create:
            create.side_effect = lambda w, parent, sp, rid, su: fake.live.update(
                {rid: sp}
            )
            with mock.patch.object(self.mod.time, "sleep"):
                self.mod.hand_over_stale_role(
                    fake.w, self.STAGING, _STAGING_REVIEWER, "lakercm-reviewer-sp", True
                )
        self.assertIs(create.call_args.args[4], True)

    def test_a_failed_delete_stops_and_the_rerun_reuses_the_successor(self):
        fake = _FakeRoles(
            self.STAGING, {"lakercm-reviewer-sp": _PROD_REVIEWER}, failing_deletes=1
        )
        ensure = lambda: self.mod.ensure_role(  # noqa: E731
            fake.w,
            self.STAGING,
            _STAGING_REVIEWER,
            role_id="lakercm-reviewer-sp",
            superuser=True,
            hand_over=True,
        )
        with mock.patch.object(self.mod.time, "sleep"):
            with self.assertRaises(RuntimeError):
                ensure()
            # Successor made, stale role still there: nothing was lost.
            self.assertEqual(
                fake.live,
                {
                    "lakercm-reviewer-sp": _PROD_REVIEWER,
                    "lakercm-reviewer-sp-staging": _STAGING_REVIEWER,
                },
            )
            ensure()
        successor = f"{self.STAGING}/roles/lakercm-reviewer-sp-staging"
        self.assertEqual(
            fake.calls,
            [
                ("create", "lakercm-reviewer-sp-staging", _STAGING_REVIEWER),
                ("delete", "lakercm-reviewer-sp", successor),
                ("delete", "lakercm-reviewer-sp", successor),
            ],
        )
        self.assertEqual(fake.live, {"lakercm-reviewer-sp-staging": _STAGING_REVIEWER})

    def test_a_rerun_is_a_no_op(self):
        fake = self._ensure(self.STAGING, {"lakercm-reviewer-sp": _PROD_REVIEWER})
        fake.calls.clear()
        with mock.patch.object(self.mod.time, "sleep"):
            self.mod.ensure_role(
                fake.w,
                self.STAGING,
                _STAGING_REVIEWER,
                role_id="lakercm-reviewer-sp",
                superuser=True,
                hand_over=True,
            )
        self.assertEqual(fake.calls, [])

    def test_todays_half_deployed_branch_is_left_alone(self):
        # The failed run already rebound the role to staging's SP.
        fake = self._ensure(self.STAGING, {"lakercm-reviewer-sp": _STAGING_REVIEWER})
        self.assertEqual(fake.calls, [])

    def test_never_off_stagings_branch(self):
        for branch in ("production", "prod", "pv1", "dev"):
            with self.subTest(branch):
                parent = f"projects/lakercm/branches/{branch}"
                with self.assertRaises(RuntimeError):
                    self._ensure(parent, {"lakercm-reviewer-sp": _PROD_REVIEWER})

    def test_without_hand_over_dev_and_prod_keep_the_old_path(self):
        fake = self._ensure(
            "projects/lakercm/branches/prod",
            {"lakercm-reviewer-sp": _PROD_REVIEWER},
            hand_over=False,
        )
        self.assertEqual(
            fake.calls,
            [
                ("delete", "lakercm-reviewer-sp", None),
                ("create", "lakercm-reviewer-sp", _STAGING_REVIEWER),
            ],
        )

    def test_main_refuses_the_flag_off_staging_before_any_call(self):
        with (
            mock.patch.object(self.mod, "WorkspaceClient") as client,
            mock.patch.object(
                sys,
                "argv",
                ["add_lakebase_roles.py", "--branch", "dev", "--hand-over-stale-roles"],
            ),
        ):
            with self.assertRaises(RuntimeError):
                self.mod.main()
        client.assert_not_called()

    def test_main_hands_over_both_app_roles_on_staging(self):
        w = _workspace("someone@example.com", is_service_principal=False)
        with (
            mock.patch.object(self.mod, "WorkspaceClient", return_value=w),
            mock.patch.object(self.mod, "ensure_role") as ensure_role,
            mock.patch.object(self.mod, "ensure_group_role"),
            mock.patch.object(
                sys,
                "argv",
                [
                    "add_lakebase_roles.py",
                    "--branch",
                    "staging",
                    "--hand-over-stale-roles",
                ],
            ),
        ):
            self.mod.main()
        flags = {
            c.kwargs["role_id"]: c.kwargs["hand_over"] for c in ensure_role.mock_calls
        }
        self.assertEqual(flags, {"lakercm-reviewer-sp": True, "lakercm-agent-sp": True})


if __name__ == "__main__":
    unittest.main()
