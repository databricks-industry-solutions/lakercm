#!/usr/bin/env python3
"""The "LakeRCM Denial Trends (demo)": its seed, its Genie space render, and the
checks that bind the hand-made originals into the demos bundle.

    python3 scripts/denials_demo.py render --catalog C
    python3 scripts/denials_demo.py seed --catalog C --ref-schema S --warehouse-name W

The demo was made by hand in the dev workspace on 2026-11-04: a schema with a
synthetic claim_outcomes table and a denial_metrics metric view, a Genie space,
an AI/BI dashboard and an hourly SQL alert. The bundles declare them without
recreating any of them:

- seed (the reference_data bundle's seed_denials_demo post step, dev only):
  CREATE TABLE IF NOT EXISTS claim_outcomes AS the generator below, then CREATE
  VIEW IF NOT EXISTS denial_metrics. On dev both exist, so this writes nothing;
  on a new workspace it makes the same rows. The generator is the one that made
  the table (query history), deterministic (every draw is an xxhash64 of the
  row's slot), and checked on 2026-12-08 to reproduce dev's 29,146 rows with no
  difference either way. It reads the seeded ref_cpt_hcpcs and ref_carc for
  three text columns, so it runs after seed_reference_data.
- render (genie_render, which render_genie_space.py runs for every bundle that
  lists it): the space's serialized JSON from its template, catalog filled in.
  file_path is read verbatim, so the catalog can't be a ${var} inside it.
- check_pins / plan_problems (the demos bundle's demos_bind pre step): bind the
  space, the dashboard and the alert by their pinned ids, only when the live
  title matches, then stop the deploy if its plan deletes or recreates anything.

Everything here is synthetic. Standard library only, except the SDK that seed
imports lazily.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from collections.abc import Callable, Mapping
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
DEMOS_DIR = REPO_ROOT / "bundles" / "demos"
SPACE_TEMPLATE = DEMOS_DIR / "denials_demo.geniespace.template.json"
# What the space resource's file_path reads (gitignored).
SPACE_JSON = DEMOS_DIR / "denials_demo.geniespace.json"
# The template's stand-in for the catalog.
CATALOG_TOKEN = "__LAKERCM_CATALOG__"

SCHEMA = "lakercm_denials_demo"
TABLE = "claim_outcomes"
METRIC_VIEW = "denial_metrics"

# The bundle variable that names the demo's owner (dev GitHub Environment
# DEMOS_OWNER_USER_NAME). Each object's parent_path and the alert's subscriber
# are built from it. The alert declares no run_as: it runs as its
# owner, as it does today.
OWNER_VAR = "demos_owner_user_name"

# (resource type, resource key, pinned-id variable, title field) for each
# original that demos_bind binds. The adopt pass leaves genie_spaces alone on
# purpose, and it can't find a dashboard or an alert (it matches on a `name`
# they don't have), so these three are bound here, by id.
PINNED = (
    ("genie_spaces", "denials_demo_space", "denials_demo_space_id", "title"),
    (
        "dashboards",
        "denials_demo_dashboard",
        "denials_demo_dashboard_id",
        "display_name",
    ),
    ("alerts", "denials_demo_alert", "denials_demo_alert_id", "display_name"),
)

# Plan actions a demos or reference_data deploy may take. Anything else, a
# delete, a recreate or an action this doesn't know, stops the deploy.
SAFE_PLAN_ACTIONS = frozenset({"skip", "create", "update"})

# Plan keys that may only be skipped: the deploy writes nothing to them.
# The demo alert is declared field for field as it is live (no run_as, its own
# warehouse), so its plan is a skip. An update would have the deployer edit an
# alert that runs as its owner, and that could move its owner or its run-as
# identity; a create would be a second alert. Either one stops the deploy.
SKIP_ONLY_PLAN_KEYS = frozenset({"resources.alerts.denials_demo_alert"})

_CATALOG_RE = re.compile(r"^[A-Za-z0-9_][A-Za-z0-9_-]*$")


class DemoCheckFailed(RuntimeError):
    """A pin, the owner variable or the plan isn't safe to deploy."""


def _identifier(name: str, what: str) -> str:
    if not _CATALOG_RE.match(name or ""):
        raise ValueError(f"{what} {name!r} is not a plain identifier")
    return name


# ── Genie space render ────────────────────────────────────────────────────


def render_space(
    catalog: str, *, template: Path = SPACE_TEMPLATE, out: Path = SPACE_JSON
) -> Path:
    """Write the space JSON for `catalog`; returns the path written."""
    catalog = _identifier(catalog, "catalog")
    text = template.read_text()
    if CATALOG_TOKEN not in text:
        raise ValueError(f"{template} has no {CATALOG_TOKEN} to fill in")
    space = json.loads(text.replace(CATALOG_TOKEN, catalog))
    tables = [t["identifier"] for t in space["data_sources"]["tables"]]
    want = {f"{catalog}.{SCHEMA}.{TABLE}", f"{catalog}.{SCHEMA}.{METRIC_VIEW}"}
    if set(tables) != want:
        raise ValueError(f"the space's tables are {tables}, expected {sorted(want)}")
    rendered = json.dumps(space, indent=2, ensure_ascii=False) + "\n"
    if not (out.exists() and out.read_text() == rendered):
        out.write_text(rendered)
    print(f"rendered the denial-trends space for {catalog} -> {out}")
    return out


# ── Seed ──────────────────────────────────────────────────────────────────

TABLE_COMMENT = (
    "SYNTHETIC 835-style claim outcomes for the LakeRCM denial-trend demo. One "
    "planted shift: from service date 2026-09-14, Veridane advanced-imaging claims "
    "(CPT 70551, 72148, 73721) go out without prior authorization far more often "
    "and are denied CARC 197. Everything else is stationary noise. Not real data."
)

# Verbatim from the statement that made dev's table (2026-11-04, version 1),
# with the catalog and the reference schema as parameters.
GENERATOR_SQL = """\
WITH days AS (
SELECT explode(sequence(DATE'2026-03-23', DATE'2026-11-01', INTERVAL 1 DAY)) AS service_date
),
slots AS (
SELECT service_date, seq
FROM days
LATERAL VIEW explode(sequence(1, CASE WHEN dayofweek(service_date) IN (1, 7) THEN 40 ELSE 200 END)) s AS seq
),
r AS (
SELECT service_date, seq,
pmod(xxhash64(service_date, seq, 'payer'), 1000000) / 1e6 AS u_payer,
pmod(xxhash64(service_date, seq, 'cpt'), 1000000) / 1e6 AS u_cpt,
pmod(xxhash64(service_date, seq, 'auth'), 1000000) / 1e6 AS u_auth,
pmod(xxhash64(service_date, seq, 'deny'), 1000000) / 1e6 AS u_deny,
pmod(xxhash64(service_date, seq, 'carc'), 1000000) / 1e6 AS u_carc,
pmod(xxhash64(service_date, seq, 'amt'), 1000000) / 1e6 AS u_amt,
pmod(xxhash64(service_date, seq, 'lag'), 1000000) / 1e6 AS u_lag
FROM slots
),
base AS (
SELECT *,
CASE WHEN u_payer < 0.22 THEN 'Veridane' WHEN u_payer < 0.44 THEN 'Solvara' WHEN u_payer < 0.62 THEN 'Oakhollow'
WHEN u_payer < 0.81 THEN 'Kestrel' ELSE 'Silver Harbor' END AS payer,
element_at(array('70551','70551','72148','72148','72148','73721','73721','71046','71046',
'99213','99213','99213','99213','99213','99214','99214','99214','99214','99203','99203','99204','99204','G0439',
'36415','36415','36415','80053','80053','80061','83036','85025','85025',
'93000','93000','97110','97110','20610','45378','99283','99285'),
CAST(floor(u_cpt * 40) AS INT) + 1) AS cpt_code,
date_add(service_date, 12 + CAST(floor(u_lag * 19) AS INT)) AS remit_date
FROM r
),
auth AS (
SELECT *,
CASE
WHEN cpt_code IN ('70551','72148','73721') OR (cpt_code = '97110' AND payer = 'Oakhollow') THEN
CASE WHEN u_auth < (CASE WHEN payer = 'Veridane' AND cpt_code IN ('70551','72148','73721')
AND service_date >= DATE'2026-09-14' THEN 0.65 ELSE 0.03 END)
THEN 'missing' ELSE 'obtained' END
ELSE 'not_required'
END AS prior_auth_status
FROM base
),
outcome AS (
SELECT *,
CASE
WHEN prior_auth_status = 'missing' THEN '197'
WHEN u_deny < (CASE payer WHEN 'Solvara' THEN 0.09 WHEN 'Oakhollow' THEN 0.07 WHEN 'Kestrel' THEN 0.07
WHEN 'Silver Harbor' THEN 0.06 ELSE 0.065 END)
THEN element_at(
CASE payer
WHEN 'Solvara'       THEN array('16','16','11','18','29','31','96')
WHEN 'Kestrel'       THEN array('252','252','151','50','96','16','31')
WHEN 'Oakhollow'     THEN array('16','96','31','29','18','50','97')
WHEN 'Silver Harbor' THEN array('119','96','4','16','31','50','252')
ELSE                      array('96','151','16','31','50','252','29')
END, CAST(floor(u_carc * 7) AS INT) + 1)
END AS carc_code
FROM auth
)
SELECT
concat('CLM-', date_format(o.service_date, 'yyyyMMdd'), '-', lpad(CAST(o.seq AS STRING), 3, '0')) AS claim_id,
o.service_date,
o.remit_date,
o.payer,
CASE
WHEN o.cpt_code IN ('70551','72148','73721','71046') THEN 'Imaging'
WHEN o.cpt_code IN ('99213','99214','99203','99204','G0439') THEN 'Primary Care'
WHEN o.cpt_code IN ('36415','80053','80061','83036','85025') THEN 'Laboratory'
WHEN o.cpt_code = '93000' THEN 'Cardiology'
WHEN o.cpt_code = '97110' THEN 'Physical Therapy'
WHEN o.cpt_code = '20610' THEN 'Orthopedics'
WHEN o.cpt_code = '45378' THEN 'Gastroenterology'
ELSE 'Emergency'
END AS department,
o.cpt_code,
cpt.description AS cpt_description,
o.prior_auth_status,
o.carc_code IS NOT NULL AS is_denied,
o.carc_code,
carc.description AS carc_description,
carc.denial_category,
round(m.charge * (0.9 + 0.2 * o.u_amt), 2) AS billed_amount,
CASE WHEN o.carc_code IS NOT NULL THEN round(m.charge * (0.9 + 0.2 * o.u_amt), 2) ELSE 0 END AS denied_amount
FROM outcome o
JOIN (VALUES ('70551', 1850.0), ('72148', 1650.0), ('73721', 1550.0), ('71046', 240.0), ('99213', 145.0),
('99214', 215.0), ('99203', 175.0), ('99204', 290.0), ('G0439', 190.0), ('36415', 15.0),
('80053', 48.0), ('80061', 42.0), ('83036', 38.0), ('85025', 32.0), ('93000', 65.0),
('97110', 115.0), ('20610', 260.0), ('45378', 1250.0), ('99283', 420.0), ('99285', 1150.0)) AS m(code, charge)
ON m.code = o.cpt_code
LEFT JOIN {catalog}.{ref_schema}.ref_cpt_hcpcs cpt ON cpt.code = o.cpt_code
LEFT JOIN {catalog}.{ref_schema}.ref_carc carc ON carc.code = o.carc_code
WHERE o.remit_date BETWEEN DATE'2026-04-27' AND DATE'2026-11-01'
"""

# Verbatim from dev's view (DESCRIBE ... AS JSON, view_text), with the catalog
# as a parameter.
METRIC_VIEW_YAML = """\
version: 1.1

source: {catalog}.lakercm_denials_demo.claim_outcomes

comment: SYNTHETIC denial-trend semantics over seeded 835-style claim outcomes (LakeRCM
  demo). Use remit_week for trends.

dimensions:
  - name: remit_week
    expr: "CAST(DATE_TRUNC('WEEK', remit_date) AS DATE)"
    comment: Monday of the week the remittance (835) arrived. The time axis for denial
      trends.

  - name: remit_date
    expr: remit_date
    comment: Date the remittance arrived.

  - name: service_date
    expr: service_date
    comment: Date of service on the claim.

  - name: payer
    expr: payer
    comment: Payer the claim was billed to.

  - name: department
    expr: department
    comment: "Department that performed the service (Imaging, Primary Care, Laboratory,\\
      \\ ...)."

  - name: cpt_code
    expr: cpt_code
    comment: CPT/HCPCS procedure code on the claim line.

  - name: cpt_description
    expr: cpt_description
    comment: Plain-language CPT/HCPCS description.

  - name: carc_code
    expr: carc_code
    comment: CARC denial reason code on the remittance; NULL when paid. 197 = prior
      authorization absent.

  - name: carc_description
    expr: carc_description
    comment: Plain-language CARC description (generic paraphrase).

  - name: denial_category
    expr: denial_category
    comment: "Denial category from the CARC (authorization, coding_billing, medical_necessity,\\
      \\ ...); NULL when paid."

  - name: prior_auth_status
    expr: prior_auth_status
    comment: "Prior authorization on the claim: obtained, missing, or not_required."

measures:
  - name: claim_count
    expr: COUNT(1)
    comment: Claims remitted.

  - name: denied_claims
    expr: COUNT_IF(is_denied)
    comment: Claims denied.

  - name: denial_rate_pct
    expr: "ROUND(100.0 * COUNT_IF(is_denied) / NULLIF(COUNT(1), 0), 1)"
    comment: Percent of remitted claims that were denied.

  - name: billed_amount
    expr: "ROUND(SUM(billed_amount), 2)"
    comment: Billed dollars.

  - name: denied_amount
    expr: "ROUND(SUM(denied_amount), 2)"
    comment: Billed dollars on denied claims.
"""


def claim_outcomes_sql(catalog: str, ref_schema: str) -> str:
    """CREATE TABLE IF NOT EXISTS claim_outcomes AS the generator."""
    catalog = _identifier(catalog, "catalog")
    ref_schema = _identifier(ref_schema, "reference schema")
    comment = TABLE_COMMENT.replace("'", "\\'")
    return (
        f"CREATE TABLE IF NOT EXISTS {catalog}.{SCHEMA}.{TABLE}\n"
        f"COMMENT '{comment}'\nAS\n"
        + GENERATOR_SQL.format(catalog=catalog, ref_schema=ref_schema)
    )


def metric_view_sql(catalog: str) -> str:
    """CREATE VIEW IF NOT EXISTS denial_metrics, the metric view over the table."""
    catalog = _identifier(catalog, "catalog")
    return (
        f"CREATE VIEW IF NOT EXISTS {catalog}.{SCHEMA}.{METRIC_VIEW}\n"
        "WITH METRICS LANGUAGE YAML AS $$\n"
        + METRIC_VIEW_YAML.format(catalog=catalog)
        + "$$"
    )


# What the deployer grants itself on the demo schema before the seed, and only
# when someone else owns the schema. It does that with the catalog
# MANAGE it already holds: "users with MANAGE can explicitly grant themselves
# these privileges", and MANAGE on a catalog reaches its schemas (UC privileges
# docs, MANAGE). The set is what the deploy itself does with the schema:
# - USE_SCHEMA + CREATE_TABLE: the seed's CREATE TABLE IF NOT EXISTS ... AS and
#   CREATE VIEW IF NOT EXISTS ... WITH METRICS. CREATE TABLE "allows a user to
#   create a table or view", and a metric view needs "CREATE TABLE and USE
#   SCHEMA privileges in the schema". IF NOT EXISTS checks them first, so dev
#   (where both exist) needs them too.
# - SELECT: a metric view needs SELECT on its source (claim_outcomes), the seed
#   counts claim_outcomes, and the demos deploy's Genie space update needs
#   "SELECT privileges on the data used in the agent". Granted on the schema,
#   so the owner's two objects inherit it.
# No MODIFY, MANAGE or ALL PRIVILEGES: nothing here writes an existing object.
DEPLOYER_SCHEMA_PRIVILEGES = ("USE_SCHEMA", "CREATE_TABLE", "SELECT")


def seed_statements(catalog: str, ref_schema: str) -> list[tuple[str, str]]:
    """(label, statement) in the order seed runs them."""
    return [
        (f"{SCHEMA}.{TABLE} (if missing)", claim_outcomes_sql(catalog, ref_schema)),
        (f"{SCHEMA}.{METRIC_VIEW} (if missing)", metric_view_sql(catalog)),
    ]


def seed(w, warehouse_id: str, catalog: str, ref_schema: str) -> None:
    from _warehouse_sql import execute, fetch_rows

    for label, statement in seed_statements(catalog, ref_schema):
        execute(w, warehouse_id, statement, label)
    rows = fetch_rows(
        w,
        warehouse_id,
        f"SELECT COUNT(*) FROM {catalog}.{SCHEMA}.{TABLE}",
        f"count {SCHEMA}.{TABLE}",
    )
    count = rows[0][0] if rows and rows[0] else "unknown"
    # 29146 is what the generator gives; a different count means the table
    # predates it or the reference rows it joins changed.
    print(f"  {SCHEMA}.{TABLE}: {count} rows (the generator gives 29146)")


# ── Bind and plan checks (demos_bind) ─────────────────────────────────────


def check_pins(
    resources: Mapping,
    variables: Mapping[str, str],
    live_title: Callable[[str, str], str | None],
) -> list[tuple[str, str]]:
    """The (resource key, id) binds demos_bind runs, or DemoCheckFailed.

    `resources` and `variables` are this target's `bundle summary`;
    `live_title(rtype, id)` reads the live object's title, or None when there's
    no such object. Every problem is collected before anything is bound, so a
    failed check binds nothing:
    - the owner variable is empty (each object would move to the deployer's
      folder and lose its owner's inherited access);
    - a pinned id is empty, or names no live object;
    - the live title differs from the declared one (a wrong or reused id);
    - state already holds a different id than the pin.
    A resource whose state already holds the pinned id needs no bind.
    """
    problems: list[str] = []
    if not (variables.get(OWNER_VAR) or "").strip():
        problems.append(
            f"{OWNER_VAR} is empty: set DEMOS_OWNER_USER_NAME in the dev GitHub "
            "Environment (or BUNDLE_VAR_demos_owner_user_name on a laptop). It is "
            "the demo's owner, whose folder each object stays in."
        )
    binds: list[tuple[str, str]] = []
    for rtype, key, var, field in PINNED:
        spec = (resources.get(rtype) or {}).get(key)
        if spec is None:
            problems.append(f"{rtype}.{key} is not declared in this bundle")
            continue
        pinned = (variables.get(var) or "").strip()
        in_state = str(spec.get("id") or "")
        if not pinned:
            problems.append(f"{var} is empty, so {rtype}.{key} has no id to bind")
            continue
        if in_state:
            if in_state != pinned:
                problems.append(
                    f"{rtype}.{key} is bound to {in_state} in state, not the pinned "
                    f"{pinned}"
                )
            continue
        want = spec.get(field) or ""
        try:
            live = live_title(rtype, pinned)
        except Exception as e:  # noqa: BLE001 — any read failure refuses the bind
            problems.append(f"could not read {rtype} {pinned}: {e}")
            continue
        if live is None:
            problems.append(f"{rtype} {pinned} ({var}) doesn't exist")
        elif live != want:
            problems.append(
                f"{rtype} {pinned} is titled {live!r}, not {want!r}: a wrong or "
                "reused id, so it isn't bound"
            )
        else:
            binds.append((key, pinned))
    if problems:
        raise DemoCheckFailed(
            "demos_bind refused, nothing was bound:\n  - " + "\n  - ".join(problems)
        )
    return binds


def _json_type(value) -> str:
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "boolean"
    if isinstance(value, (int, float)):
        return "number"
    if isinstance(value, str):
        return "string"
    if isinstance(value, list):
        return "array"
    return type(value).__name__


def declared_plan_keys(resources: Mapping) -> list[str]:
    """The plan key, resources.<type>.<name>, of each resource `bundle summary`
    declares on the target."""
    return sorted(
        f"resources.{rtype}.{name}"
        for rtype, items in resources.items()
        if isinstance(items, Mapping)
        for name in items
    )


def plan_problems(stdout: str | None, declared: list[str]) -> list[str]:
    """What in `bundle plan -o json`'s output stops the deploy.

    The guard plans only a bundle that declares resources, so the one shape it
    reads is a JSON object whose "plan" object has an entry for each declared
    resource, keyed resources.<type>.<name>, and whose every entry has an
    "action" of skip, create or update; a SKIP_ONLY_PLAN_KEYS entry (the demo
    alert) only skip. Everything else stops the deploy:
    blank or whitespace-only output, output that isn't JSON, a top level that
    isn't an object, "plan" absent, null or not an object, a declared resource
    with no entry, and an entry whose action is a delete, a recreate, missing
    or one this doesn't know. An absent "plan" isn't read as an empty plan:
    nothing in this repo shows the CLI's empty-plan output, and a declared
    resource is planned (skip included) anyway.
    """
    if stdout is None or not stdout.strip():
        return ["`bundle plan` printed nothing, so there is no plan to check"]
    try:
        doc = json.loads(stdout)
    except json.JSONDecodeError as e:
        return [f"the plan isn't JSON ({e})"]
    if not isinstance(doc, Mapping):
        return [f"the plan is a JSON {_json_type(doc)}, not an object"]
    if "plan" not in doc:
        return [
            "the plan has no 'plan' entry (top-level keys: "
            f"{sorted(doc) or 'none'}), so it isn't a plan this can read"
        ]
    plan = doc["plan"]
    if plan is None:
        return ["the plan's 'plan' entry is null"]
    if not isinstance(plan, Mapping):
        return [f"the plan's 'plan' entry is a JSON {_json_type(plan)}, not an object"]
    if not declared:
        return ["no declared resources were given to check the plan against"]
    problems = [f"{key}: not in the plan" for key in declared if key not in plan]
    for key in sorted(plan):
        entry = plan[key]
        action = entry.get("action") if isinstance(entry, Mapping) else None
        if action not in SAFE_PLAN_ACTIONS:
            problems.append(f"{key}: {action!r}")
        elif key in SKIP_ONLY_PLAN_KEYS and action != "skip":
            problems.append(
                f"{key}: {action!r}, but the demo alert may only be skipped: the "
                "deploy writes nothing to it"
            )
    return problems


# ── CLI ───────────────────────────────────────────────────────────────────


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("render", help="write the space JSON for a catalog")
    r.add_argument("--catalog", default=os.getenv("BUNDLE_VAR_catalog"))
    r.add_argument("--out", type=Path, default=SPACE_JSON)
    s = sub.add_parser("seed", help="create the table and metric view if missing")
    s.add_argument("--catalog", default=os.getenv("BUNDLE_VAR_catalog"))
    s.add_argument("--ref-schema", required=True)
    s.add_argument("--warehouse-name", required=True)
    args = ap.parse_args(argv)
    if not args.catalog:
        sys.exit("error: --catalog is required (or set BUNDLE_VAR_catalog)")
    if args.cmd == "render":
        render_space(args.catalog, out=args.out)
        return 0
    from databricks.sdk import WorkspaceClient

    from _warehouse_sql import find_warehouse_id

    w = WorkspaceClient()
    warehouse_id = find_warehouse_id(w, args.warehouse_name)
    print(
        f"Seeding the denial-trends demo in {args.catalog}.{SCHEMA} via "
        f"{args.warehouse_name!r} ({warehouse_id})"
    )
    seed(w, warehouse_id, args.catalog, args.ref_schema)
    return 0


if __name__ == "__main__":
    sys.exit(main())
