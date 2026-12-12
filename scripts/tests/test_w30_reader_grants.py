"""What `account users` can read in the lakercm schema, and who re-grants it.

The foundation bundle gives account users USE_SCHEMA only. Everything a Genie
asker reads is granted per object by the script that creates the object, and
only when the object exposes no raw identifier. The OntoBricks SP gets its own
explicit grants, re-asserted after foundation in the same deploy.

    python3 -m pytest scripts/tests/test_w30_reader_grants.py
"""

from __future__ import annotations

import re
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import yaml

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "scripts"))

import bundle_registry as R  # noqa: E402
import create_governance_layer as gov  # noqa: E402
import genie_space_content as genie  # noqa: E402

try:
    import create_semantic_layer as sl  # needs databricks-sdk at import
except ImportError:  # pragma: no cover - the CI env has the SDK
    sl = None

# The columns that are masked in the governed views, plus reviewer_email,
# the same staff-identity class mask_internal_email covers. A reader object
# may not expose any of them raw.
RAW_IDENTIFIERS = (
    "document_name",
    "claim_id",
    "patient_mrn",
    "denial_reason",
    "user_email",
    "uploader_email",
    "reviewer_email",
)

# Genie sources account users are NOT granted, because each exposes a raw
# identifier as a dimension AND something else uses that dimension, so it
# can't simply be dropped (a reviewer decides the follow-up):
# review_metrics.reviewer_email is filtered on by the reviewer app's /summary
# (reviewer_app/routes/analytics.py) and the agent's get_review_statistics
# (agent_app/agent/tools.py), and the agent's query_lakehouse tool documents
# both email dimensions for its own SQL. For a non-owner asker, Genie can't
# read these. A new ungranted source must be added here on purpose.
UNGRANTED_GENIE_SOURCES = {
    "document_ops_metrics",  # uploader_email dimension
    "review_metrics",  # reviewer_email dimension
}

# The analytics base tables the Genie space must reach only through their
# *_secure views.
BASE_TABLES = ("dim_document", "fact_review", "fact_document_processing")


def _account_users_schema_privileges() -> list[str]:
    infra = yaml.safe_load(
        (REPO / "bundles/foundation/resources/infrastructure.yml").read_text()
    )
    schema = infra["resources"]["schemas"]["lakercm_schema"]
    (entry,) = [g for g in schema["grants"] if g["principal"] == "account users"]
    return entry["privileges"]


class TestFoundationSchemaGrant(unittest.TestCase):
    def test_account_users_hold_use_schema_only(self):
        self.assertEqual(_account_users_schema_privileges(), ["USE_SCHEMA"])

    def test_no_volume_declares_its_own_grants(self):
        # A volume grant to account users would bring READ_VOLUME back.
        infra = yaml.safe_load(
            (REPO / "bundles/foundation/resources/infrastructure.yml").read_text()
        )
        for name, volume in infra["resources"]["volumes"].items():
            self.assertNotIn("grants", volume, name)


AGENT_SP = "${var.agent_sp_client_id}"

# The agent SP's schema privileges, exactly. No MODIFY (it
# writes only its trace tables, below), no APPLY_TAG or WRITE_VOLUME (nothing
# in the app uses them). CREATE_FUNCTION, EXECUTE and MANAGE are what the
# prompt registry docs name for viewing or creating prompts
# (agent_app/agent/graph.py loads and, cold, registers agent_system_prompt).
# MANAGE stays until the SP stops needing the registry; with
# it the SP could grant itself MODIFY, so MANAGE is pinned to this one entry.
AGENT_SCHEMA_PRIVILEGES = [
    "USE_SCHEMA",
    "SELECT",
    "READ_VOLUME",
    "EXECUTE",
    "CREATE_FUNCTION",
    "MANAGE",
]

# The one bundle grant that may give the agent SP MANAGE.
AGENT_SCHEMA_GRANT = (
    "bundles/foundation/resources/infrastructure.yml:"
    "resources.schemas.lakercm_schema.grants."
)

# The only tables the agent SP writes: the live-traces experiment's 4 tables
# (prefix agent_traces on dev, staging and prod; bundles/_shared/variables.yml).
AGENT_TRACE_TABLES = {
    "${var.catalog}.${var.lakercm_schema}.${var.prod_table_prefix}_otel_" + suffix
    for suffix in ("spans", "logs", "metrics", "annotations")
}

WRITE_OR_GRANT = {"MODIFY", "MANAGE", "ALL_PRIVILEGES"}


def _principal_grants(node, principal, where=()):
    """Every {principal, privileges} entry for `principal`, at any depth."""
    if isinstance(node, dict):
        if node.get("principal") == principal and "privileges" in node:
            yield ".".join(where), list(node["privileges"])
        for key, value in node.items():
            yield from _principal_grants(value, principal, where + (str(key),))
    elif isinstance(node, list):
        for i, value in enumerate(node):
            yield from _principal_grants(value, principal, where + (str(i),))


def _bundle_grants_to(principal):
    out = []
    for path in sorted((REPO / "bundles").glob("*/resources/*.yml")):
        doc = yaml.safe_load(path.read_text()) or {}
        for where, privileges in _principal_grants(doc, principal):
            out.append((f"{path.relative_to(REPO)}:{where}", privileges))
    return out


def _agent_app_uc_securables():
    """(securable_full_name, permission) for each agent app UC resource. The
    apps deploy grants them to the agent app's SP."""
    doc = yaml.safe_load((REPO / "bundles/apps/resources/agent_app.yml").read_text())
    app = doc["resources"]["apps"]["lakercm_agent_app"]
    return [
        (r["uc_securable"]["securable_full_name"], r["uc_securable"]["permission"])
        for r in app["resources"]
        if "uc_securable" in r
    ]


class TestAgentSpGrants(unittest.TestCase):
    """The agent SP reads the schema and writes only its
    traces."""

    def test_the_agent_sp_schema_list_is_exactly_the_six(self):
        infra = yaml.safe_load(
            (REPO / "bundles/foundation/resources/infrastructure.yml").read_text()
        )
        schema = infra["resources"]["schemas"]["lakercm_schema"]
        (entry,) = [g for g in schema["grants"] if g["principal"] == AGENT_SP]
        self.assertEqual(entry["privileges"], AGENT_SCHEMA_PRIVILEGES)

    def test_no_bundle_grants_the_agent_sp_modify_or_all_privileges(self):
        found = _bundle_grants_to(AGENT_SP)
        # The scan sees the schema, the registered model, the model services
        # and the OntoBricks registry, so a silent miss can't pass it.
        self.assertGreaterEqual(len(found), 4, found)
        for where, privileges in found:
            with self.subTest(where=where):
                self.assertFalse(
                    set(privileges) & {"MODIFY", "ALL_PRIVILEGES"}, privileges
                )

    def test_manage_is_granted_to_the_agent_sp_only_on_the_schema(self):
        found = _bundle_grants_to(AGENT_SP)
        manage = [where for where, privileges in found if "MANAGE" in privileges]
        self.assertEqual(len(manage), 1, manage)
        self.assertTrue(manage[0].startswith(AGENT_SCHEMA_GRANT), manage)

    def test_modify_is_granted_only_on_the_four_trace_tables(self):
        securables = _agent_app_uc_securables()
        modify = {name for name, permission in securables if permission == "MODIFY"}
        self.assertEqual(modify, AGENT_TRACE_TABLES)
        # Writers need SELECT and MODIFY on each (trace-unity-catalog docs).
        select = {name for name, permission in securables if permission == "SELECT"}
        self.assertLessEqual(AGENT_TRACE_TABLES, select)
        self.assertFalse(
            {permission for _name, permission in securables}
            & (WRITE_OR_GRANT - {"MODIFY"})
        )

    def test_the_trace_prefix_is_agent_traces_on_the_shared_targets(self):
        variables = yaml.safe_load(
            (REPO / "bundles/_shared/variables.yml").read_text()
        )["variables"]
        self.assertEqual(variables["prod_table_prefix"]["default"], "agent_traces")


def _metric_view_dims(ddl: str) -> list[dict]:
    body = ddl.split("$$", 2)[1].format(catalog="cat", schema="sch")
    return yaml.safe_load(body)["fields"]


@unittest.skipIf(sl is None, "databricks-sdk not installed")
class TestMetricViewGrants(unittest.TestCase):
    VIEWS = {
        "review_metrics": "REVIEW_METRICS_DDL",
        "document_ops_metrics": "DOCUMENT_OPS_METRICS_DDL",
        "agent_proposal_metrics": "AGENT_PROPOSAL_METRICS_DDL",
        "claims_coding_metrics": "CLAIMS_CODING_METRICS_DDL",
    }

    def test_the_two_clean_views_are_the_reader_views(self):
        self.assertEqual(
            sl.READER_METRIC_VIEWS,
            {"agent_proposal_metrics", "claims_coding_metrics"},
        )

    def test_no_reader_view_has_a_raw_identifier_dimension(self):
        for view in sl.READER_METRIC_VIEWS:
            for field in _metric_view_dims(getattr(sl, self.VIEWS[view])):
                for column in RAW_IDENTIFIERS:
                    with self.subTest(view=view, field=field["name"], column=column):
                        self.assertNotRegex(str(field["expr"]), rf"\b{column}\b")

    def test_the_views_left_out_do_have_one(self):
        # Pins WHY they're ungranted; if the dimension goes, revisit the grant.
        for view in ("review_metrics", "document_ops_metrics"):
            exprs = " ".join(
                str(f["expr"]) for f in _metric_view_dims(getattr(sl, self.VIEWS[view]))
            )
            self.assertRegex(exprs, r"\b(reviewer_email|uploader_email)\b", view)
            self.assertNotIn(view, sl.READER_METRIC_VIEWS)

    def _labels(self, existing):
        w = SimpleNamespace(
            tables=SimpleNamespace(
                exists=lambda full_name: SimpleNamespace(
                    table_exists=full_name.rsplit(".", 1)[-1] in existing
                )
            )
        )
        argv = ["create_semantic_layer.py", "--catalog", "cat", "--schema", "sch"]
        argv += ["--auto-verdict-threshold", "0.85"]
        with (
            mock.patch.object(sys, "argv", argv),
            mock.patch.object(sl, "WorkspaceClient", return_value=w),
            mock.patch.object(sl, "find_warehouse_id", return_value="wh"),
            mock.patch.object(sl, "_ensure_gold_claim_codes"),
            mock.patch.object(sl, "_ensure_manifest"),
            mock.patch.object(sl, "_find_pipeline_id", return_value="pid"),
            mock.patch.object(sl, "_run_pipeline_update"),
            mock.patch.object(sl, "execute") as execute,
        ):
            self.assertEqual(sl.main(), 0)
        return [(c.args[3], c.args[2]) for c in execute.call_args_list]

    def test_each_reader_view_is_granted_right_after_it_is_created(self):
        calls = self._labels(set(sl.CDC_MIRROR_TABLES))
        labels = [label for label, _ in calls]
        for view in sl.READER_METRIC_VIEWS:
            i = labels.index(f"CREATE OR REPLACE {view}")
            self.assertEqual(labels[i + 1], f"GRANT SELECT ON {view} TO account users")
            self.assertEqual(
                calls[i + 1][1],
                f"GRANT SELECT ON VIEW cat.sch.{view} TO `account users`",
            )
        granted = {
            label.split()[3] for label in labels if label.startswith("GRANT SELECT ON")
        }
        self.assertEqual(granted, sl.READER_METRIC_VIEWS)

    def test_without_the_analytics_tables_only_claims_coding_metrics_is_granted(self):
        labels = [label for label, _ in self._labels(set())]
        granted = {
            label.split()[3] for label in labels if label.startswith("GRANT SELECT ON")
        }
        self.assertEqual(granted, {"claims_coding_metrics"})


def _returned_columns(ddl: str) -> list[str]:
    """The column names in a TVF's RETURNS TABLE(...)."""
    body = ddl.split("RETURNS TABLE(", 1)[1].split("\n)\n", 1)[0]
    return [line.split()[0] for line in body.splitlines() if line.strip()]


# A returned column that carries a person or a document name raw.
RAW_OUTPUT_COLUMNS = set(RAW_IDENTIFIERS) | {"reviewer", "reviewer_reasoning"}


@unittest.skipIf(sl is None, "databricks-sdk not installed")
class TestFunctionGrants(unittest.TestCase):
    """A SQL function reads with its OWNER's privileges,
    so what an account user can EXECUTE is exactly what it returns."""

    def test_the_raw_output_functions_are_exactly_the_ones_returning_raw_columns(self):
        raw = {
            name
            for name, ddl in sl.GENIE_FUNCTIONS
            if set(_returned_columns(ddl)) & RAW_OUTPUT_COLUMNS
        }
        self.assertEqual(raw, sl.RAW_OUTPUT_FUNCTIONS)
        self.assertEqual(
            raw,
            {
                "document_review_lookup",
                "pending_review_backlog",
                "reviewer_performance",
            },
        )

    def test_they_are_revoked_and_the_others_granted_on_every_full_run(self):
        calls = TestMetricViewGrants._labels(self, set(sl.CDC_MIRROR_TABLES))
        by_label = dict(calls)
        for name, _ddl in sl.GENIE_FUNCTIONS:
            with self.subTest(function=name):
                grant = f"GRANT EXECUTE ON {name} TO account users"
                revoke = f"REVOKE EXECUTE ON {name} FROM account users"
                if name in sl.RAW_OUTPUT_FUNCTIONS:
                    self.assertNotIn(grant, by_label)
                    self.assertEqual(
                        by_label[revoke],
                        f"REVOKE EXECUTE ON FUNCTION cat.sch.{name} FROM `account users`",
                    )
                else:
                    self.assertIn(grant, by_label)
                    self.assertNotIn(revoke, by_label)

    def test_the_revoke_follows_the_create(self):
        labels = [
            label
            for label, _ in TestMetricViewGrants._labels(
                self, set(sl.CDC_MIRROR_TABLES)
            )
        ]
        for name in sl.RAW_OUTPUT_FUNCTIONS:
            i = labels.index(f"CREATE OR REPLACE FUNCTION {name}")
            self.assertEqual(
                labels[i + 1], f"REVOKE EXECUTE ON {name} FROM account users"
            )

    def test_the_queue_breakdown_returns_counts_only_and_is_granted(self):
        # No parameters, the 8 count columns and nothing else,
        # read under the owner from the base tables (no secure view, no mask
        # UDF), and granted to account users by the aggregate pattern.
        ddl = sl.PENDING_QUEUE_BREAKDOWN_DDL
        self.assertIn("{catalog}.{schema}.pending_queue_breakdown()\n", ddl)
        self.assertEqual(
            _returned_columns(ddl),
            [
                "pending_documents",
                "no_claim_row",
                "with_claim_row",
                "confidence_null",
                "below_threshold",
                "at_or_above_threshold",
                "invalid_codes",
                "threshold_used",
            ],
        )
        self.assertFalse(set(_returned_columns(ddl)) & RAW_OUTPUT_COLUMNS)
        self.assertNotIn("_secure", ddl)
        self.assertNotRegex(ddl, r"\bmask_\w+\(")
        self.assertIn(("pending_queue_breakdown", ddl), sl.GENIE_FUNCTIONS)
        self.assertNotIn("pending_queue_breakdown", sl.RAW_OUTPUT_FUNCTIONS)
        self.assertNotIn("pending_queue_breakdown", sl.DOCUMENTS_FUNCTIONS)
        by_label = dict(TestMetricViewGrants._labels(self, set(sl.CDC_MIRROR_TABLES)))
        self.assertEqual(
            by_label["GRANT EXECUTE ON pending_queue_breakdown TO account users"],
            "GRANT EXECUTE ON FUNCTION cat.sch.pending_queue_breakdown TO `account users`",
        )

    def test_the_governance_listing_function_returns_only_masked_names(self):
        # invalid_code_detail returns document_name, but from the secure view.
        self.assertIn("document_name", _returned_columns(gov.INVALID_CODE_DETAIL_DDL))
        self.assertIn(
            "{catalog}.{schema}.gold_claim_codes_secure", gov.INVALID_CODE_DETAIL_DDL
        )


# --- Synthetic EHR: its rows only ---
class TestEhrReaderGrants(unittest.TestCase):
    """The EHR reader objects (scripts/ehr_governance_sql.py, run by
    create_governance_layer.py): SELECT on exactly the 12 gold_ehr_*_secure
    views (gold_ehr_encounter_context_secure among them) and
    ehr_claim_identity_secure, each right after its CREATE; never on a base
    gold_ehr_* table (the context MV included), bronze or silver EHR table, the
    ground-truth tables, the link base view or the ehr_input volume."""

    NEVER_GRANTED = re.compile(
        r"\.(gold_ehr_\w+(?<!_secure)|silver_ehr_\w+|bronze_ehr_fhir"
        r"|synthetic_ehr_manifest|synthetic_ehr_pathways|ehr_document_link|ehr_input)"
        r" TO "
    )

    def setUp(self):
        import ehr_governance_sql as ehr

        self.ehr = ehr
        self.calls = ehr.reader_ddl("cat", "sch")
        self.stmts = [s for _label, s in self.calls]

    def _targets(self, prefix):
        pattern = rf"^{prefix} cat\.sch\.(\w+) TO `account users`$"
        return [m.group(1) for s in self.stmts if (m := re.match(pattern, s))]

    def test_select_on_exactly_the_thirteen_reader_views(self):
        granted = self._targets("GRANT SELECT ON VIEW")
        self.assertEqual(granted, self.ehr.reader_views())
        self.assertEqual(len(granted), 13)
        self.assertIn("gold_ehr_encounter_context_secure", granted)
        self.assertNotIn("gold_ehr_encounter_context", granted)
        self.assertTrue(
            all(
                v.endswith("_secure") and v.startswith(("gold_ehr_", "ehr_"))
                for v in granted
            )
        )
        grants = [s for s in self.stmts if s.startswith(("GRANT", "REVOKE"))]
        self.assertEqual(len(grants), 13, "no other grant or revoke")

    def test_each_grant_comes_right_after_its_create(self):
        labels = [label for label, _ in self.calls]
        for i, view in enumerate(self.ehr.reader_views()):
            with self.subTest(view=view):
                self.assertEqual(labels[2 * i], f"CREATE OR REPLACE VIEW {view}")
                self.assertEqual(
                    labels[2 * i + 1], f"GRANT SELECT ON {view} TO account users"
                )

    def test_no_base_or_ground_truth_ehr_object_is_ever_granted(self):
        scanned = [s for _l, s in gov.governance_ddl("cat", "sch", "g")] + self.stmts
        self.assertEqual([s for s in scanned if self.NEVER_GRANTED.search(s)], [])
        infra = yaml.safe_load(
            (REPO / "bundles/foundation/resources/infrastructure.yml").read_text()
        )
        self.assertNotIn("grants", infra["resources"]["volumes"]["ehr_input"])

    def test_no_reader_view_returns_a_raw_identifier(self):
        for spec in self.ehr.SECURE_VIEWS:
            names = {name for name, _expr, _note in spec[3]}
            with self.subTest(view=spec[0]):
                self.assertFalse(names & set(RAW_IDENTIFIERS))
                self.assertNotIn("member_key", names)


def _genie_sources() -> set[str]:
    space = genie.build_serialized_space("cat", "sch")
    return {t["identifier"].rsplit(".", 1)[-1] for t in space["data_sources"]["tables"]}


class TestGenieSources(unittest.TestCase):
    def test_it_reads_the_secure_views_not_the_base_tables(self):
        sources = _genie_sources()
        for table in BASE_TABLES:
            with self.subTest(table=table):
                self.assertIn(f"{table}_secure", sources)
                self.assertNotIn(table, sources)
        self.assertNotIn("gold_claim_codes", sources)

    def test_no_instruction_join_or_example_names_a_base_table(self):
        space = genie.build_serialized_space("cat", "sch")
        text = repr(space)
        for table in BASE_TABLES:
            mentions = re.findall(rf"\b{table}\b(?!_secure)", text)
            if table == "dim_document":
                # The only mention allowed is the warning not to query it.
                self.assertEqual(len(mentions), 1, "dim_document outside the warning")
                self.assertIn(
                    "Never suggest querying the base dim_document table", text
                )
            else:
                self.assertEqual(mentions, [], table)

    def test_the_ontology_names_the_secure_views_too(self):
        import ontology_content as onto

        text = repr(onto.render_ontology_instruction_lines())
        for table in BASE_TABLES:
            self.assertNotRegex(text, rf"\b{table}\b(?!_secure)", table)

    def test_every_source_is_granted_to_readers_or_listed_as_not_yet(self):
        granted = {"gold_claim_codes_secure"}
        granted |= {view for view, _src, _ddl in gov.ANALYTICS_SECURE_VIEWS}
        if sl is not None:
            granted |= set(sl.READER_METRIC_VIEWS)
        else:  # pragma: no cover
            granted |= {"agent_proposal_metrics", "claims_coding_metrics"}
        self.assertEqual(_genie_sources() - granted, UNGRANTED_GENIE_SOURCES)

    def test_the_queue_breakdown_is_an_example_sql_not_a_registered_function(self):
        # One example SQL over the function plus one rule
        # line; the space still registers no sql_functions.
        space = genie.build_serialized_space("cat", "sch")
        calls = [
            e
            for e in space["instructions"]["example_question_sqls"]
            if "pending_queue_breakdown" in "".join(e["sql"])
        ]
        self.assertEqual(len(calls), 1)
        self.assertEqual(
            "".join(calls[0]["sql"]).strip(),
            "SELECT * FROM cat.sch.pending_queue_breakdown()",
        )
        self.assertNotIn("sql_functions", space["instructions"])
        rules = "".join(
            line
            for block in space["instructions"]["text_instructions"]
            for line in block["content"]
        )
        self.assertIn("pending_queue_breakdown()", rules)
        self.assertIn("no document join key", rules)

    def test_the_tables_stay_sorted_by_identifier(self):
        # Genie serialized-space v2 convention (genie_space_content.py:10).
        ids = [t["identifier"] for t in genie.SPACE_CONTENT["data_sources"]["tables"]]
        self.assertEqual(ids, sorted(ids))


# --- Denials RCA: its rows only ---
class TestDenialsRcaGrants(unittest.TestCase):
    """The denials RCA reader objects: SELECT on exactly the seven views, each
    granted by create_denials_rca_layer.py right after its CREATE; none carries
    a raw identifier, patient_token, encounter_id or provider_key (service_date
    is allowed); the feed's tables, its clock and the ref
    tables are never granted."""

    BANNED = set(RAW_IDENTIFIERS) | {"patient_token", "encounter_id", "provider_key"}
    VIEWS = {
        "dim_denial_reason",
        "dim_payer_plan",
        "dim_payer_policy",
        "fact_claim_line_secure",
        "fact_denial_appeal_secure",
        "claim_denial_metrics",
        "denial_appeal_metrics",
    }
    # The feed's own tables (pipelines/denials/**) and its clock.
    NEVER_GRANTED = re.compile(
        r"\.(bronze_\w+|silver_\w+|fact_claim_line|fact_denial_appeal"
        r"|denials_feed_clock|ref_\w+) "
    )

    def setUp(self):
        import denials_rca_sql as dr

        self.dr = dr
        self.calls = dr.reader_statements("cat", "sch")
        self.stmts = [s for _label, s in self.calls]

    def _targets(self, prefix):
        pattern = rf"^{prefix} cat\.sch\.(\w+) (?:TO|FROM) `account users`$"
        return {m.group(1) for s in self.stmts if (m := re.match(pattern, s))}

    def test_select_on_exactly_the_seven_views_and_nothing_else(self):
        self.assertEqual(self._targets("GRANT SELECT ON VIEW"), self.VIEWS)
        self.assertEqual(set(self.dr.READER_VIEWS), self.VIEWS)
        grants = [s for s in self.stmts if s.startswith(("GRANT", "REVOKE"))]
        self.assertEqual(len(grants), len(self.VIEWS))
        self.assertFalse([s for s in grants if self.NEVER_GRANTED.search(s)])

    def test_each_grant_follows_its_create(self):
        labels = [label for label, _s in self.calls]
        for view in self.VIEWS:
            with self.subTest(view=view):
                i = labels.index(f"CREATE OR REPLACE VIEW {view}")
                self.assertEqual(
                    labels[i + 1], f"GRANT SELECT ON {view} TO account users"
                )

    def test_no_reader_object_exposes_a_banned_column(self):
        for view, columns in (
            ("fact_claim_line_secure", self.dr.CLAIM_LINE_SECURE_COLUMNS),
            ("fact_denial_appeal_secure", self.dr.APPEAL_SECURE_COLUMNS),
        ):
            with self.subTest(view=view):
                self.assertFalse(set(columns) & self.BANNED)
                ddl = dict((n, d) for n, _k, d in self.dr.READER_OBJECTS)[view]
                # claim_id is read once, inside the mask, as claim_ref.
                self.assertEqual(re.findall(r"\bclaim_id\b", ddl), ["claim_id"])
                self.assertIn(
                    "{catalog}.{schema}.mask_identifier(claim_id) AS claim_ref", ddl
                )
        self.assertIn("service_date", self.dr.CLAIM_LINE_SECURE_COLUMNS)
        for view in ("dim_denial_reason", "dim_payer_plan", "dim_payer_policy"):
            ddl = dict((n, d) for n, _k, d in self.dr.READER_OBJECTS)[view]
            for column in self.BANNED | {"content"}:
                with self.subTest(view=view, column=column):
                    self.assertNotRegex(ddl, rf"\b{column}\b")
        for view in self.dr.METRIC_VIEWS:
            ddl = dict((n, d) for n, _k, d in self.dr.READER_OBJECTS)[view]
            for field in _metric_view_dims(ddl):
                for column in self.BANNED:
                    with self.subTest(view=view, field=field["name"], column=column):
                        self.assertNotEqual(field["name"], column)
                        self.assertNotRegex(str(field["expr"]), rf"\b{column}\b")

    def test_only_the_denials_layer_grants_them(self):
        names = "|".join(sorted(self.VIEWS))
        grant = re.compile(rf"GRANT[^\n]*\b({names})\b")
        for path in sorted((REPO / "scripts").glob("*.py")):
            if path.name == "denials_rca_sql.py":
                continue
            with self.subTest(path=path.name):
                self.assertIsNone(grant.search(path.read_text()))
        for path in sorted((REPO / "bundles").glob("*/resources/*.yml")):
            with self.subTest(path=str(path.relative_to(REPO))):
                self.assertNotRegex(path.read_text(), rf"\b({names})\b")

    def test_the_mask_exists_before_the_secure_views_are_made(self):
        post = R.BY_KEY["pipelines"].post
        self.assertLess(
            post.index("governance_layer"),
            post.index("layer:create_denials_rca_layer"),
        )
        self.assertIn("mask_identifier", dict(gov.GOVERNANCE_OBJECTS))

    def test_the_main_space_s_ungranted_sources_are_unchanged(self):
        self.assertFalse(self.VIEWS & UNGRANTED_GENIE_SOURCES)
        self.assertFalse(self.VIEWS & _genie_sources())


class TestDenialsRcaFunctionGrants(unittest.TestCase):
    """EXECUTE on exactly the five trusted denials functions, each
    granted by create_denials_rca_layer.py right after its CREATE. A function
    reads with its owner's rights, so what it returns is what a reader sees:
    none returns a raw identifier, patient_token, encounter_id, provider_key
    or service_date, and the one listing reads only *_secure views."""

    FUNCTIONS = {
        "denial_change_drivers",
        "denial_rca",
        "emerging_denial_shifts",
        "overturn_opportunity_summary",
        "overturnable_denials",
    }
    BANNED = TestDenialsRcaGrants.BANNED | {"service_date"}

    def setUp(self):
        import denials_rca_sql as dr

        self.dr = dr
        self.calls = dr.function_statements("cat", "sch")
        self.stmts = [s for _label, s in self.calls]

    def test_execute_on_exactly_the_five_and_nothing_else(self):
        pattern = r"^GRANT EXECUTE ON FUNCTION cat\.sch\.(\w+) TO `account users`$"
        granted = {m.group(1) for s in self.stmts if (m := re.match(pattern, s))}
        self.assertEqual(granted, self.FUNCTIONS)
        self.assertEqual(set(self.dr.FUNCTION_NAMES), self.FUNCTIONS)
        grants = [s for s in self.stmts if s.startswith(("GRANT", "REVOKE"))]
        self.assertEqual(len(grants), len(self.FUNCTIONS))
        self.assertFalse(
            [s for s in grants if TestDenialsRcaGrants.NEVER_GRANTED.search(s)]
        )

    def test_each_grant_follows_its_create(self):
        labels = [label for label, _s in self.calls]
        for fn in self.FUNCTIONS:
            with self.subTest(function=fn):
                i = labels.index(f"CREATE OR REPLACE FUNCTION {fn}")
                self.assertEqual(
                    labels[i + 1], f"GRANT EXECUTE ON {fn} TO account users"
                )

    def test_no_function_returns_a_banned_or_raw_column(self):
        for fn, ddl in self.dr.DENIALS_FUNCTIONS:
            returned = set(_returned_columns(ddl))
            with self.subTest(function=fn):
                self.assertTrue(returned)
                self.assertFalse(returned & (self.BANNED | RAW_OUTPUT_COLUMNS))
                if sl is not None:
                    self.assertNotIn(fn, sl.RAW_OUTPUT_FUNCTIONS)

    def test_the_listing_reads_only_secure_views(self):
        body = self.dr.function_body(self.dr.FUNCTION_DDL["overturnable_denials"])
        sources = set(re.findall(r"\{catalog\}\.\{schema\}\.(\w+)", body))
        self.assertEqual(sources, {"fact_claim_line_secure"})
        self.assertIn(
            "claim_ref", _returned_columns(self.dr.FUNCTION_DDL["overturnable_denials"])
        )
        self.assertNotRegex(body, r"\bclaim_id\b")
        # The aggregates read the base fact under the owner and return no
        # claim, patient or line key.
        for fn in self.FUNCTIONS - {"overturnable_denials"}:
            ddl = self.dr.FUNCTION_DDL[fn]
            with self.subTest(function=fn):
                self.assertFalse(
                    set(_returned_columns(ddl))
                    & {"claim_ref", "claim_id", "line_number"}
                )

    def test_only_the_denials_layer_grants_them(self):
        names = "|".join(sorted(self.FUNCTIONS))
        grant = re.compile(rf"(GRANT|REVOKE)[^\n]*\b({names})\b")
        for path in sorted((REPO / "scripts").glob("*.py")):
            if path.name == "denials_rca_sql.py":
                continue
            with self.subTest(path=path.name):
                self.assertIsNone(grant.search(path.read_text()))
        for path in sorted((REPO / "bundles").glob("*/resources/*.yml")):
            with self.subTest(path=str(path.relative_to(REPO))):
                self.assertNotRegex(path.read_text(), rf"\b({names})\b")

    def test_the_main_space_does_not_register_them(self):
        space = genie.build_serialized_space("cat", "sch")
        self.assertFalse(self.FUNCTIONS & _genie_sources())
        self.assertNotIn("sql_functions", space["instructions"])
        self.assertNotRegex(repr(space), rf"\b({'|'.join(sorted(self.FUNCTIONS))})\b")


class TestDeployOrder(unittest.TestCase):
    """The order the grants depend on (scripts/bundle_registry.py)."""

    def setUp(self):
        self.order = R.DEPLOY_ORDER

    def test_governance_runs_before_the_genie_bundle(self):
        self.assertIn("governance_layer", R.BY_KEY["pipelines"].post)
        self.assertLess(self.order.index("pipelines"), self.order.index("genie"))

    def test_the_second_governance_pass_follows_the_analytics_layer(self):
        post = R.BY_KEY["apps"].post
        self.assertLess(
            post.index("analytics_layer"), post.index("governance_analytics")
        )
        self.assertLess(self.order.index("apps"), self.order.index("genie"))

    def test_the_ontobricks_grants_are_reasserted_after_foundation(self):
        # foundation's schema grant list is authoritative, so each deploy drops
        # the OntoBricks SP's USE_SCHEMA; its bootstrap puts it back.
        self.assertLess(self.order.index("foundation"), self.order.index("ontobricks"))
        self.assertIn("ontobricks_bootstrap", R.BY_KEY["ontobricks"].post)

    def test_deploy_all_runs_the_second_pass_with_if_missing(self):
        import deploy_all as D

        r = mock.Mock()
        args = SimpleNamespace(skip_governance_layer=False)
        D._run_step("governance_analytics", R.BY_KEY["apps"], r, None, "dev", args)
        r.provision_governance_layer.assert_called_once_with(if_missing=True)

        r = mock.Mock()
        args = SimpleNamespace(skip_governance_layer=True)
        D._run_step("governance_analytics", R.BY_KEY["apps"], r, None, "dev", args)
        r.provision_governance_layer.assert_not_called()


if __name__ == "__main__":
    unittest.main()
