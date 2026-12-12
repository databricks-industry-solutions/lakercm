#!/usr/bin/env python3
"""The LakeRCM OntoBricks domain: ontology + the SQL that populates it.

Authored as code, the same way scripts/genie_space_content.py authors the Genie
space and scripts/ontology_content.py the semantic ontology. Nothing here talks
to a workspace: `build_domain()` returns the plain dict that
scripts/bootstrap_ontobricks.py POSTs to the running OntoBricks app, so the
whole shape is unit-testable without a deploy.

WHAT THE GRAPH IS FOR
    The agent asks the graph the questions a claims reviewer would ask and a
    single table cannot answer: given a denied claim, what policy governs the
    code, is there a billable child code, who is the payer, and what did that
    payer's policy actually say. Those are joins across six tables and two
    explodes, which is exactly what a graph traversal is good at. The MCP
    server mounted at /mcp is how the agent reaches it.

NO RAW PHI
    Deliberately absent: patient_mrn, patient names, dates of birth, member
    ids. Entities are keyed on document_name, code values, policy ids and a
    slugged payer name — identifiers the reviewer UI already shows.

    There IS now a Patient class, and the original objection to one still
    stands: a patient class must not put PHI into a store whose access path
    differs from the gold tables. It does not. The node's id is
    gold_extraction_labels.patient_key, a SHA-256 digest of the extracted
    member id, and the node carries NO properties at all — no name, no date of
    birth, no member id. The digest is the only thing that crosses into the
    triplestore; the member id it came from stays in gold, in `identifiers`,
    behind gold's own grants.

    Be precise about what that digest is. A hash OF an identifier is
    PSEUDONYMISATION, not HIPAA Safe Harbor de-identification — Safe Harbor's
    re-identification code may not be derived from the individual's own
    information, and this one is. A truly random surrogate would be stronger,
    but it would have to be minted once and remembered, and patient_key is
    computed in a recomputable materialized view: uuid() there would reassign
    every patient on each refresh and churn the entire graph. The corpus is
    synthetic, so there is no real PHI at stake, and the trade is recorded
    rather than papered over. Do not describe this graph as de-identified, and
    do not add a patient property that carries an identifier.

PAYER NODES
    Payer nodes are built from whatever `payer` values reached gold. That makes
    them only as clean as the corpus: a batch of real EHR screenshots once put
    33 nationally-branded insurer and public-programme names into gold, and
    therefore into this graph. Generated documents name only fictional payers,
    and scripts/verify_corpus_integrity.py fails when anything else appears —
    that guard is what keeps this class fictional. (Brands are deliberately not
    spelled out here; the repo-wide hygiene test scans this file.)
"""

from __future__ import annotations

# The ontology's namespace. `.example` is reserved (RFC 2606), so these URIs can
# never collide with a real vocabulary or imply a resolvable document.
BASE_URI = "https://lakercm.example/ontology#"

DOMAIN_NAME = "LakeRCM"
DOMAIN_VERSION = "1"


def _cls(
    name: str, label: str, comment: str, emoji: str, data_properties: list[str]
) -> dict:
    return {
        "uri": BASE_URI + name,
        "name": name,
        "label": label,
        "comment": comment,
        "emoji": emoji,
        "parent": "",
        # Every data property is typed string: the SQL below CASTs numerics and
        # booleans, because OntoBricks renders literals verbatim and a typed
        # mismatch between the mapping and the ontology drops the triple.
        "dataProperties": [{"name": d, "type": "string"} for d in data_properties],
    }


def _op(name: str, label: str, domain: str, range_: str) -> dict:
    return {
        "uri": BASE_URI + name,
        "name": name,
        "label": label,
        "type": "ObjectProperty",
        "domain": domain,
        "range": range_,
    }


def _entity(cls: str, sql: str, id_column: str, label_column: str, attrs: dict) -> dict:
    return {
        "ontology_class": BASE_URI + cls,
        "ontology_class_label": cls,
        "sql_query": sql,
        "id_column": id_column,
        "label_column": label_column,
        "attribute_mappings": attrs,
    }


def _rel(prop: str, label: str, source: str, target: str, sql: str) -> dict:
    return {
        "property": BASE_URI + prop,
        "property_label": label,
        "source_class": BASE_URI + source,
        "source_class_label": source,
        "target_class": BASE_URI + target,
        "target_class_label": target,
        "source_id_column": "source_id",
        "target_id_column": "target_id",
        "sql_query": sql,
        "direction": "forward",
    }


# A payer's node id: the display name slugged, so 'Veridane Health' and
# 'veridane health' are one node. Used by three mappings, so it is written once.
def _payer_id(column: str) -> str:
    return f"regexp_replace(lower(trim({column})), '[^a-z0-9]+', '-')"


DOCUMENT_PROPERTIES = [
    "document_type",
    "confidence_score",
    "is_automated",
    "codes_total",
    "codes_invalid",
    "codes_non_billable",
    "is_clean_claim",
    "has_invalid_code",
    "auth_status",
    "payer_name",
    "review_reasons",
]


def build_classes() -> list[dict]:
    return [
        _cls(
            "Document",
            "Document",
            "A claim document processed by LakeRCM",
            "\U0001f4c4",
            DOCUMENT_PROPERTIES,
        ),
        # NO properties, deliberately. A Patient node carries its surrogate key
        # and nothing else: no name, no date of birth, no member id. See the
        # module docstring.
        _cls(
            "Patient",
            "Patient",
            "A pseudonymous patient, keyed by surrogate only",
            "\U0001fa79",
            [],
        ),
        _cls("Payer", "Payer", "An insurance payer", "\U0001f3e2", []),
        _cls(
            "PayerPolicy",
            "Payer Policy",
            "A payer coverage or coding policy",
            "\U0001f4d5",
            ["policy_type", "title", "citation_label", "effective_date"],
        ),
        _cls(
            "DiagnosisCode",
            "Diagnosis Code",
            "An ICD-10-CM diagnosis code",
            "\U0001fa7a",
            ["description", "category", "is_billable"],
        ),
        _cls(
            "ProcedureCode",
            "Procedure Code",
            "A CPT or HCPCS procedure code",
            "\U0001f489",
            ["description", "code_type", "category"],
        ),
        _cls(
            "DenialReason",
            "Denial Reason",
            "A CARC denial-reason code",
            "\U0001f6ab",
            ["description", "denial_category"],
        ),
    ]


def build_properties() -> list[dict]:
    return [
        _op("documentsPatient", "documents patient", "Document", "Patient"),
        _op("billedTo", "billed to", "Document", "Payer"),
        _op("hasDiagnosis", "has diagnosis", "Document", "DiagnosisCode"),
        _op("hasProcedure", "has procedure", "Document", "ProcedureCode"),
        _op("deniedFor", "denied for", "Document", "DenialReason"),
        _op("issuedBy", "issued by", "PayerPolicy", "Payer"),
        _op("governsDiagnosis", "governs diagnosis", "PayerPolicy", "DiagnosisCode"),
        _op("governsProcedure", "governs procedure", "PayerPolicy", "ProcedureCode"),
    ]


# Every table the mappings below read. The OntoBricks app's SP reads them as
# itself when it builds the graph, so bootstrap_ontobricks.py grants it SELECT
# on exactly these. test_lakercm_domain_content.py checks this list
# against the SQL, so a new mapping source can't be left ungranted.
SOURCE_TABLES: tuple[str, ...] = (
    "gold_claim_codes",
    "gold_extraction_labels",
    "ref_payer_policy",
    "ref_icd10_cm",
    "ref_cpt_hcpcs",
    "ref_carc",
)


def build_mappings(catalog: str, schema: str) -> tuple[list[dict], list[dict]]:
    """The entity + relationship mappings, fully qualified against one schema."""
    q = f"{catalog}.{schema}"
    gcc, gel = f"{q}.gold_claim_codes", f"{q}.gold_extraction_labels"
    pol, icd = f"{q}.ref_payer_policy", f"{q}.ref_icd10_cm"
    cpt, carc = f"{q}.ref_cpt_hcpcs", f"{q}.ref_carc"

    document_sql = (
        "SELECT g.document_name AS id, g.document_name AS label, g.document_type, "
        "CAST(g.confidence_score AS STRING) AS confidence_score, "
        "CAST(g.is_automated AS STRING) AS is_automated, "
        "CAST(g.codes_total AS STRING) AS codes_total, "
        "CAST(g.codes_invalid AS STRING) AS codes_invalid, "
        "CAST(g.codes_non_billable AS STRING) AS codes_non_billable, "
        "CAST(g.is_clean_claim AS STRING) AS is_clean_claim, "
        "CAST(g.has_invalid_code AS STRING) AS has_invalid_code, "
        "coalesce(g.auth_status, '') AS auth_status, "
        "coalesce(g.payer, '') AS payer_name, "
        # review_reasons is why a document did NOT auto-verify, which is the
        # single most useful fact about it for a reviewer.
        "coalesce(concat_ws(',', e.review_reasons), '') AS review_reasons "
        f"FROM {gcc} g LEFT JOIN {gel} e ON e.document_path = g.document_path"
    )

    # Patients come from gold_extraction_labels.patient_key, a SHA-256 digest of
    # the extracted member id. The digest is the whole node: no name, no date of
    # birth, no member id reaches the triplestore. The label is a short prefix,
    # so the graph UI has something readable without becoming an identifier.
    # ONLY patients with more than one document become nodes.
    #
    # A patient node over a single document is worse than no node at all. It adds
    # nothing traversable -- every walk from it returns the document you started
    # from -- and it is k=1, so it carries more re-identification risk than
    # omitting the patient entirely. dev has thousands of such documents: every
    # batch generated before patient families existed drew a fresh member id per
    # document, so each one derives its own unique patient_key.
    #
    # A family is detectable in gold itself (a patient_key shared by 2+
    # documents), so this needs no pipeline change and no generator change --
    # it stays correct as more single-document material lands.
    _families = (
        f"SELECT patient_key FROM {gel} WHERE patient_key IS NOT NULL "
        "GROUP BY patient_key HAVING COUNT(*) > 1"
    )
    patient_sql = (
        "SELECT patient_key AS id, "
        "concat('Patient ', substr(patient_key, 1, 6)) AS label "
        f"FROM {gel} WHERE patient_key IN ({_families}) "
        "GROUP BY patient_key"
    )

    # Payers come from both sides: the documents that name one and the policy
    # corpus that attributes one, so a policy's payer is a node even before any
    # document cites it.
    payer_sql = (
        f"SELECT DISTINCT {_payer_id('payer')} AS id, trim(payer) AS label FROM ("
        f"SELECT payer FROM {gcc} WHERE payer IS NOT NULL AND trim(payer) <> '' "
        f"UNION SELECT payer FROM {pol} WHERE payer IS NOT NULL AND trim(payer) <> '')"
    )

    entities = [
        _entity(
            "Document", document_sql, "id", "label", {k: k for k in DOCUMENT_PROPERTIES}
        ),
        _entity("Patient", patient_sql, "id", "label", {}),
        _entity("Payer", payer_sql, "id", "label", {}),
        _entity(
            "PayerPolicy",
            f"SELECT policy_id AS id, policy_id AS label, policy_type, title, "
            f"citation_label, CAST(effective_date AS STRING) AS effective_date FROM {pol}",
            "id",
            "label",
            {
                k: k
                for k in ["policy_type", "title", "citation_label", "effective_date"]
            },
        ),
        _entity(
            "DiagnosisCode",
            f"SELECT code AS id, code AS label, description, category, "
            f"CAST(is_billable AS STRING) AS is_billable FROM {icd}",
            "id",
            "label",
            {k: k for k in ["description", "category", "is_billable"]},
        ),
        _entity(
            "ProcedureCode",
            f"SELECT code AS id, code AS label, description, code_type, category FROM {cpt}",
            "id",
            "label",
            {k: k for k in ["description", "code_type", "category"]},
        ),
        _entity(
            "DenialReason",
            f"SELECT code AS id, concat('CARC ', code) AS label, description, "
            f"denial_category FROM {carc}",
            "id",
            "label",
            {k: k for k in ["description", "denial_category"]},
        ),
    ]

    # Spark rejects LATERAL VIEW in a FROM clause that also carries a JOIN
    # ("Syntax error at or near 'JOIN'"), so every explode is wrapped in a
    # subquery and joined as a derived table.
    codes = (
        "SELECT g.document_name AS doc, c.code AS code, c.code_system AS sys "
        f"FROM {gcc} g LATERAL VIEW explode(g.validated_codes) t AS c "
        "WHERE c.code IS NOT NULL"
    )
    policy_codes = (
        f"SELECT policy_id, trim(c) AS code FROM {pol} "
        "LATERAL VIEW explode(split(related_codes, ',')) t AS c WHERE trim(c) <> ''"
    )

    relationships = [
        # The edge that makes a patient graph a graph. Without it every one of a
        # patient's documents is an island, and "show me this patient's other
        # documents" has no path to walk.
        _rel(
            "documentsPatient",
            "documents patient",
            "Document",
            "Patient",
            "SELECT document_name AS source_id, patient_key AS target_id "
            f"FROM {gel} WHERE patient_key IN ({_families})",
        ),
        _rel(
            "billedTo",
            "billed to",
            "Document",
            "Payer",
            f"SELECT document_name AS source_id, {_payer_id('payer')} AS target_id "
            f"FROM {gcc} WHERE payer IS NOT NULL AND trim(payer) <> ''",
        ),
        # Joining through the reference tables is what makes a code a NODE
        # rather than a string: a code absent from the terminology has no node,
        # so an out-of-terminology corpus shows up as documents with no
        # diagnosis edges (see verify_corpus_integrity).
        _rel(
            "hasDiagnosis",
            "has diagnosis",
            "Document",
            "DiagnosisCode",
            f"SELECT e.doc AS source_id, i.code AS target_id FROM ({codes}) e "
            f"JOIN {icd} i ON i.code = e.code",
        ),
        _rel(
            "hasProcedure",
            "has procedure",
            "Document",
            "ProcedureCode",
            f"SELECT e.doc AS source_id, p.code AS target_id FROM ({codes}) e "
            f"JOIN {cpt} p ON p.code = e.code",
        ),
        _rel(
            "deniedFor",
            "denied for",
            "Document",
            "DenialReason",
            f"SELECT g.document_name AS source_id, r.code AS target_id FROM {gcc} g "
            f"JOIN {carc} r ON r.code = g.denial_carc_code "
            "WHERE g.denial_carc_code IS NOT NULL AND trim(g.denial_carc_code) <> ''",
        ),
        _rel(
            "issuedBy",
            "issued by",
            "PayerPolicy",
            "Payer",
            f"SELECT policy_id AS source_id, {_payer_id('payer')} AS target_id "
            f"FROM {pol} WHERE payer IS NOT NULL AND trim(payer) <> ''",
        ),
        # These two edges are the ones that answer "why was this denied":
        # policy -> the exact code it governs.
        _rel(
            "governsDiagnosis",
            "governs diagnosis",
            "PayerPolicy",
            "DiagnosisCode",
            f"SELECT pc.policy_id AS source_id, i.code AS target_id "
            f"FROM ({policy_codes}) pc JOIN {icd} i ON i.code = pc.code",
        ),
        _rel(
            "governsProcedure",
            "governs procedure",
            "PayerPolicy",
            "ProcedureCode",
            f"SELECT pc.policy_id AS source_id, p.code AS target_id "
            f"FROM ({policy_codes}) pc JOIN {cpt} p ON p.code = pc.code",
        ),
    ]
    return entities, relationships


def build_domain(catalog: str, schema: str, llm_endpoint: str = "") -> dict:
    """The full domain document, ready to POST to /domain/import."""
    entities, relationships = build_mappings(catalog, schema)
    return {
        "info": {
            "name": DOMAIN_NAME,
            "description": (
                "LakeRCM claims knowledge graph: documents, payers, policies, "
                "diagnosis and procedure codes, and denial reasons."
            ),
            "llm_endpoint": llm_endpoint,
        },
        "versions": {
            DOMAIN_VERSION: {
                "ontology": {
                    "name": "LakeRCMOntology",
                    "base_uri": BASE_URI,
                    "description": "Claims-centric ontology over the LakeRCM gold layer.",
                    "classes": build_classes(),
                    "properties": build_properties(),
                    "constraints": [],
                    "swrl_rules": [],
                    "axioms": [],
                    "expressions": [],
                },
                "assignment": {"entities": entities, "relationships": relationships},
                "design_layout": {"current_view": "default", "views": {}, "map": {}},
            }
        },
    }


if __name__ == "__main__":
    import argparse
    import json

    ap = argparse.ArgumentParser(description="Print the LakeRCM domain document.")
    ap.add_argument("--catalog", required=True)
    ap.add_argument("--schema", required=True)
    ap.add_argument("--llm-endpoint", default="")
    a = ap.parse_args()
    print(json.dumps(build_domain(a.catalog, a.schema, a.llm_endpoint), indent=1))
