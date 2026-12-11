"""Unit tests for the LakeRCM knowledge-graph domain (lakercm_domain_content.py).

Run from the repo root:
  python3 -m unittest scripts.tests.test_lakercm_domain_content

The Patient class is the reason this file exists. The module's docstring carried
a standing objection to adding one -- it would "put PHI into a store with a
different access path from the gold tables" -- and the class was only added on
the condition that the objection stays satisfied. A condition nobody checks is
not a condition, so these tests check it: the node is a bare surrogate key, and
no patient identifier reaches the triplestore.
"""

from __future__ import annotations

import json
import re
import sys
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "scripts"))

import lakercm_domain_content as dc  # noqa: E402

CATALOG, SCHEMA = "cat", "lakercm_dev"

# Anything that would make the graph carry an identifier. Substrings, so
# `patient_name`, `subscriber_id` and `date_of_birth` are all caught.
FORBIDDEN = (
    "patient_name",
    "patient_mrn",
    "date_of_birth",
    "member_id",
    "subscriber",
    "insured_id",
    "dob",
    "ssn",
)


class TestPatientNodeCarriesNoIdentifier(unittest.TestCase):
    def setUp(self):
        self.classes = dc.build_classes()
        self.entities, self.relationships = dc.build_mappings(CATALOG, SCHEMA)
        self.by_name = {c["name"]: c for c in self.classes}

    def test_there_is_a_patient_class(self):
        self.assertIn("Patient", self.by_name)

    def test_the_patient_class_declares_no_properties(self):
        # The node is its key and nothing else. Any property here is a new place
        # for an identifier to appear later.
        self.assertEqual(self.by_name["Patient"].get("properties", []), [])

    def test_a_patient_node_requires_more_than_one_document(self):
        """k=1 patients must not become nodes.

        A patient node over a single document adds nothing traversable -- every
        walk from it returns the document you started from -- and it is k=1, so
        it carries MORE re-identification risk than omitting the patient. dev has
        thousands of such documents: every batch generated before families
        existed drew a fresh member id per document, so each derives its own
        unique patient_key.
        """
        patient = next(
            e for e in self.entities if e["ontology_class"].endswith("Patient")
        )
        sql = patient["sql_query"]
        self.assertIn("HAVING COUNT(*) > 1", sql)
        # The bare form that would admit every single-document patient.
        self.assertNotIn("SELECT DISTINCT patient_key AS id", sql)

    def test_the_patient_edge_is_restricted_to_families_too(self):
        # Filtering only the ENTITY would leave dangling edges: documents pointing
        # at a patient id that has no node.
        _entities, relationships = dc.build_mappings(CATALOG, SCHEMA)
        rel = next(
            r for r in relationships if r["property"].endswith("documentsPatient")
        )
        self.assertIn("HAVING COUNT(*) > 1", rel["sql_query"])

    def test_the_patient_entity_is_keyed_on_the_surrogate(self):
        patient = next(
            e for e in self.entities if e["ontology_class"].endswith("Patient")
        )
        sql = patient["sql_query"]
        self.assertIn("patient_key AS id", sql)
        self.assertIn("gold_extraction_labels", sql)
        # A label the UI can show, but only a prefix of the digest -- never a name.
        self.assertIn("substr(patient_key", sql)

    def test_no_entity_sql_selects_a_patient_identifier(self):
        for entity in self.entities:
            sql = entity["sql_query"].lower()
            for term in FORBIDDEN:
                self.assertNotIn(
                    term,
                    sql,
                    f"{entity['ontology_class']} would pull {term!r} into the graph",
                )

    def test_no_relationship_sql_selects_a_patient_identifier(self):
        for rel in self.relationships:
            sql = rel["sql_query"].lower()
            for term in FORBIDDEN:
                self.assertNotIn(term, sql, f"{rel['property']} would pull in {term!r}")

    def test_no_class_or_property_is_named_after_an_identifier(self):
        blob = json.dumps([self.classes, dc.build_properties()], default=str).lower()
        for term in FORBIDDEN:
            self.assertNotIn(term, blob)


class TestTheDocumentPatientEdge(unittest.TestCase):
    """Without this edge every document is an island and the class is decorative."""

    def setUp(self):
        _entities, self.relationships = dc.build_mappings(CATALOG, SCHEMA)
        self.by_prop = {r["property"].rsplit("#", 1)[-1]: r for r in self.relationships}

    def test_the_edge_exists_and_points_document_to_patient(self):
        rel = self.by_prop["documentsPatient"]
        self.assertTrue(rel["source_class"].endswith("Document"))
        self.assertTrue(rel["target_class"].endswith("Patient"))

    def test_the_edge_is_declared_as_an_object_property(self):
        props = {p["name"] for p in dc.build_properties()}
        self.assertIn("documentsPatient", props)

    def test_the_edge_joins_document_name_to_patient_key(self):
        sql = self.by_prop["documentsPatient"]["sql_query"]
        self.assertIn("document_name AS source_id", sql)
        self.assertIn("patient_key AS target_id", sql)
        # Rows without a key must not create an edge to a null patient.
        self.assertIn("patient_key IS NOT NULL", sql)

    def test_the_agent_can_actually_traverse_it(self):
        # _KG_EDGE_DEFS is an allowlist: an edge missing from it is rejected
        # before any SQL runs, so the graph would be built and unreachable.
        src = (REPO_ROOT / "agent_app" / "agent" / "tools.py").read_text()
        block = src.split("_KG_EDGE_DEFS = {", 1)[1].split("}", 1)[0]
        self.assertIn('"documentsPatient": ("Document", "Patient")', block)


class TestGoldSuppliesThePatientKey(unittest.TestCase):
    def setUp(self):
        self.sql = (
            REPO_ROOT / "pipelines" / "gold" / "gold_extraction_labels.sql"
        ).read_text()

    def test_gold_projects_a_patient_key(self):
        self.assertIn("AS patient_key", self.sql)

    def test_it_is_derived_from_the_extracted_member_id_not_the_manifest(self):
        # The manifest only exists for synthetic documents. Deriving from the
        # extracted identifier is what makes this work for a real upload too.
        tail = self.sql.split("AS patient_key")[0][-2000:]
        self.assertIn("sha2(", tail)
        self.assertIn("member", tail)
        self.assertNotIn("synthetic_document_manifest", self.sql)

    def test_it_is_the_last_column(self):
        # The Lakebase synced table takes a trailing column additively; mid-list
        # is a destroy + create of the table the apps read.
        after = self.sql.split("AS patient_key", 1)[1]
        self.assertNotIn(" AS ", after.split("FROM routed")[0])


class TestSourceTables(unittest.TestCase):
    """SOURCE_TABLES is what bootstrap_ontobricks.py grants the app SP SELECT on
    so it must be exactly the tables the mappings read."""

    def test_it_lists_every_table_the_mappings_read_and_nothing_else(self):
        entities, relationships = dc.build_mappings(CATALOG, SCHEMA)
        text = json.dumps([entities, relationships])
        read = set(re.findall(rf"{CATALOG}\.{SCHEMA}\.(\w+)", text))
        self.assertEqual(read, set(dc.SOURCE_TABLES))

    def test_no_duplicates(self):
        self.assertEqual(len(dc.SOURCE_TABLES), len(set(dc.SOURCE_TABLES)))


if __name__ == "__main__":
    unittest.main()
