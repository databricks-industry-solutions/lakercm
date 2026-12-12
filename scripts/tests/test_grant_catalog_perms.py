"""Unit tests for the grant reconciliation SQL builders
(scripts/grant_catalog_perms.py).

Pure string builders — deterministic, no workspace calls. Run:

    python3 -m unittest scripts.tests.test_grant_catalog_perms
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import grant_catalog_perms as g  # noqa: E402

# Placeholder identifiers — real workspace/SP values are workspace-specific and
# must never be committed (scripts/tests/test_public_release_hygiene.py). The
# builders are value-agnostic, so a fake UUID / catalog exercises them fully.
SP_UUID = "11111111-1111-1111-1111-111111111111"
CATALOG = "demo_catalog"
SCHEMA = "lakercm_dev"


class TestIdentifierQuoting(unittest.TestCase):
    def test_a_plain_name_is_backtick_wrapped(self):
        self.assertEqual(g._ident("lakercm_dev"), "`lakercm_dev`")

    def test_an_sp_uuid_is_backtick_wrapped(self):
        # A UUID is not a bare SQL identifier (starts with a digit, has
        # hyphens); quoting is what makes it a valid grant target.
        self.assertEqual(g._ident(SP_UUID), f"`{SP_UUID}`")

    def test_an_embedded_backtick_is_doubled(self):
        self.assertEqual(g._ident("a`b"), "`a``b`")


class TestCatalogUseGrant(unittest.TestCase):
    def test_it_grants_use_catalog_to_the_quoted_principal(self):
        self.assertEqual(
            g.catalog_use_grant_sql(CATALOG, SP_UUID),
            f"GRANT USE CATALOG ON CATALOG `{CATALOG}` TO `{SP_UUID}`",
        )


class TestDeployerSchemaGrant(unittest.TestCase):
    def test_it_grants_all_privileges_on_the_qualified_schema(self):
        self.assertEqual(
            g.deployer_schema_grant_sql(CATALOG, SCHEMA, SP_UUID),
            f"GRANT ALL PRIVILEGES ON SCHEMA `{CATALOG}`.`{SCHEMA}` TO `{SP_UUID}`",
        )

    def test_the_grant_target_is_all_privileges_not_a_narrow_set(self):
        """The one grant must cover the whole provisioning surface (MODIFY for
        the MERGE, CREATE for the views); a narrower set would silently drift
        as steps are added."""
        sql = g.deployer_schema_grant_sql(CATALOG, SCHEMA, SP_UUID)
        self.assertIn("ALL PRIVILEGES", sql)
        self.assertIn("ON SCHEMA", sql)

    def test_catalog_and_schema_are_separately_quoted(self):
        """`cat`.`schema`, never `cat.schema` — the dot is a separator, not
        part of either identifier."""
        sql = g.deployer_schema_grant_sql(CATALOG, SCHEMA, SP_UUID)
        self.assertIn(f"`{CATALOG}`.`{SCHEMA}`", sql)
        self.assertNotIn(f"`{CATALOG}.{SCHEMA}`", sql)

    def test_a_human_email_principal_also_quotes(self):
        # A laptop deploy runs as a user; the same builder must produce a valid
        # grant for an email principal (idempotent no-op when they own it).
        sql = g.deployer_schema_grant_sql(CATALOG, SCHEMA, "deployer@example.com")
        self.assertIn("TO `deployer@example.com`", sql)


if __name__ == "__main__":  # pragma: no cover
    unittest.main()
