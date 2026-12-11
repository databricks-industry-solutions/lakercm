#!/usr/bin/env python3
"""Bring a freshly deployed OntoBricks app to a queryable LakeRCM graph.

`bundle deploy` creates the app, its Lakebase registry binding and the UC schema
and volume the registry writes to (bundles/ontobricks/resources/). Four things
remain that no DAB resource can express, and this does them, idempotently:

1. THE APP'S SELF-GRANT. OntoBricks' permission middleware decides who is an
   admin by reading the app's OWN access-control list, which it cannot do unless
   the service principal it runs as holds CAN_MANAGE on the app. Until then
   every principal — including a workspace admin — resolves to no role, and the
   app answers `PermissionDenied: User <id> does not have apps.ruleSets/get on
   .../apps/<uuid>/ruleSets/default`. A chicken-and-egg: the app cannot be
   administered until it can read who administers it.

   DAB cannot declare this. An app's `service_principal_client_id` is a
   read-only API output — it is not in the bundle schema, so there is no
   `${resources.apps.X.service_principal_client_id}` to grant to, and the SP
   does not exist until the app is created. So it is applied here, with PATCH
   (additive) rather than PUT, which would overwrite the ACL the bundle manages.

   Only the UI and the session-scoped `/domain/*` routes are gated this way.
   `/api/`, `/graphql/` and `/mcp` sit AHEAD of that middleware, so the agent's
   MCP path never needed it — the thing that actually kept the agent from
   getting answers was an uninitialised registry (step 3), not this grant.

2. NARROW UC PRIVILEGES, THEN AN ASSERTION. OntoBricks' own bootstrap helper
   (back/core/databricks/lakebase/grants.py: grant_uc_catalog) tries to give its
   SP ALL_PRIVILEGES on the whole catalog, best-effort, and warns when it
   cannot. It cannot here — the SP has no MANAGE on the catalog — so the
   over-grant never lands, and the privileges the app genuinely needs are
   granted on the registry schema and volume only, plus USE_SCHEMA and
   table-level SELECT on the gold tables the graph maps (account users
   no longer carry a schema-wide SELECT the build could ride on, and foundation
   drops the USE_SCHEMA on every deploy, so this re-asserts it). This asserts the outcome
   rather than "defensively revoking" a grant that was never made: a revoke
   would be a no-op that silently stops protecting anything the day the SP does
   get MANAGE, whereas the assertion fails loudly.

3. REGISTRY INITIALISE. `POST /settings/registry/initialize` creates the
   registry's Postgres tables in the Lakebase branch. Before it runs,
   `/api/v1/domains` answers 502 and the agent's MCP tools return nothing at
   all — no error a caller can act on, just an empty graph. Right after a roll
   the Apps gateway answers 502 too, with its own page, until the app's server
   is up, so this first waits (bounded) for the app itself to answer.

4. THE DOMAIN. Import, publish and build the LakeRCM domain
   (scripts/lakercm_domain_content.py) so the triplestore exists.

SESSION HANDLING, which the first attempt got wrong: the `/domain/*` routes are
stateful behind a cookie-based `ontobricks_session`. Driven with a bearer token
and no cookie jar, every call lands in a FRESH session, so the domain-name POST
and the import POST do not see each other: the import saved a domain called
`newdomain` with `has_ontology: false` and publishing it 404'd. This keeps one
cookie jar for the whole run and echoes the `csrf_token` cookie back in the
`X-CSRF-Token` header (double-submit; it only rejects when the cookie is present
and the header disagrees).

Usage:
    python3 scripts/bootstrap_ontobricks.py --catalog C --schema S
    python3 scripts/bootstrap_ontobricks.py --check    # report, change nothing
"""

from __future__ import annotations

import argparse
import http.cookiejar as cookiejar
import json
import os
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from lakercm_domain_content import (
    DOMAIN_NAME,
    DOMAIN_VERSION,
    SOURCE_TABLES,
    build_domain,
)  # noqa: E402

# The domain's folder name in the registry is the lower-cased domain name; the
# publish + load routes address it by that, not by the display name.
DOMAIN_FOLDER = DOMAIN_NAME.lower()

# Privileges the app SP needs on the registry schema. It CREATEs the
# triplestore_* tables, reads them back, and reads/writes the binary volume.
SCHEMA_PRIVILEGES = [
    "USE_SCHEMA",
    "CREATE_TABLE",
    "SELECT",
    "MODIFY",
    "READ_VOLUME",
    "WRITE_VOLUME",
]
# Privileges that must NEVER be held catalog-wide by the app SP.
FORBIDDEN_CATALOG_PRIVILEGES = {"ALL_PRIVILEGES", "MANAGE"}


class AppClient:
    """One cookie-jar-backed session against the running app."""

    def __init__(self, base_url: str, token: str, timeout: int = 300):
        self.base = base_url.rstrip("/")
        self.token = token
        self.timeout = timeout
        self.jar = cookiejar.CookieJar()
        self.opener = urllib.request.build_opener(
            urllib.request.HTTPCookieProcessor(self.jar)
        )

    def _csrf(self) -> str:
        for c in self.jar:
            if c.name == "csrf_token":
                return c.value or ""
        return ""

    def call(
        self, method: str, path: str, body: dict | None = None
    ) -> tuple[int, object]:
        url = f"{self.base}{path}"
        data = json.dumps(body).encode() if body is not None else None
        req = urllib.request.Request(url, data=data, method=method)
        req.add_header("Authorization", f"Bearer {self.token}")
        if data is not None:
            req.add_header("Content-Type", "application/json")
        token = self._csrf()
        if token:
            req.add_header("X-CSRF-Token", token)
        try:
            with self.opener.open(req, timeout=self.timeout) as r:
                raw = r.read().decode("utf-8", "replace")
                status = r.status
        except urllib.error.HTTPError as e:
            raw = e.read().decode("utf-8", "replace")
            status = e.code
        except Exception as e:  # noqa: BLE001
            return 0, str(e)
        try:
            return status, json.loads(raw)
        except ValueError:
            return status, raw


def grant_app_self_manage(w, app_name: str, sp_client_id: str, check: bool) -> bool:
    """Give the app's SP CAN_MANAGE on its own app. Returns True if it now holds it."""
    path = f"/api/2.0/permissions/apps/{app_name}"
    try:
        current = w.api_client.do("GET", path) or {}
    except Exception as e:  # noqa: BLE001
        print(f"  could not read the app ACL: {e}")
        current = {}
    for entry in current.get("access_control_list") or []:
        if (entry.get("service_principal_name") or "") == sp_client_id:
            levels = {
                p.get("permission_level") for p in entry.get("all_permissions") or []
            }
            if "CAN_MANAGE" in levels:
                print(f"  OK  {sp_client_id} already has CAN_MANAGE on {app_name}")
                return True
    if check:
        print(f"  WOULD GRANT CAN_MANAGE on {app_name} to its own SP {sp_client_id}")
        return False
    print(f"  granting CAN_MANAGE on {app_name} to its own SP {sp_client_id}")
    # PATCH is additive. PUT would replace the whole ACL and drop the
    # bundle-managed entries (the user, the reviewer/agent SPs, the users group).
    w.api_client.do(
        "PATCH",
        path,
        body={
            "access_control_list": [
                {
                    "service_principal_name": sp_client_id,
                    "permission_level": "CAN_MANAGE",
                }
            ]
        },
    )
    return True


def grant_registry_privileges(
    w, catalog: str, schema: str, sp: str, check: bool
) -> None:
    """Grant the app SP what it needs on the registry schema — and nothing wider."""
    full = f"{catalog}.{schema}"
    if check:
        print(f"  WOULD GRANT {', '.join(SCHEMA_PRIVILEGES)} on schema {full} to {sp}")
        return
    print(f"  granting {', '.join(SCHEMA_PRIVILEGES)} on schema {full} to {sp}")
    w.api_client.do(
        "PATCH",
        f"/api/2.1/unity-catalog/permissions/schema/{full}",
        body={"changes": [{"principal": sp, "add": SCHEMA_PRIVILEGES}]},
    )
    # USE_CATALOG only — the app reaches the schema through the catalog but has
    # no business reading anything else in it.
    w.api_client.do(
        "PATCH",
        f"/api/2.1/unity-catalog/permissions/catalog/{catalog}",
        body={"changes": [{"principal": sp, "add": ["USE_CATALOG"]}]},
    )


def gold_source_grants(catalog: str, schema: str, sp: str) -> list[tuple[str, dict]]:
    """[(path, body)] for the PATCHes that let the app SP read the graph's sources.

    USE_SCHEMA on the gold schema plus SELECT on each table the domain maps
    (lakercm_domain_content.SOURCE_TABLES), and nothing schema-wide: the SP has
    no business reading the rest of the schema. Pure, for the tests.
    """
    out = [
        (
            f"/api/2.1/unity-catalog/permissions/schema/{catalog}.{schema}",
            {"changes": [{"principal": sp, "add": ["USE_SCHEMA"]}]},
        )
    ]
    for table in SOURCE_TABLES:
        out.append(
            (
                f"/api/2.1/unity-catalog/permissions/table/{catalog}.{schema}.{table}",
                {"changes": [{"principal": sp, "add": ["SELECT"]}]},
            )
        )
    return out


def grant_gold_sources(w, catalog: str, schema: str, sp: str, check: bool) -> list[str]:
    """Grant the app SP read access to the tables the graph build maps.

    The build reads them as the SP. That read used to come from the
    `account users` schema-wide SELECT; that's gone, so it's explicit here.
    USE_SCHEMA is a schema-level grant, and the foundation bundle's grant list
    is authoritative: every deploy drops it again. This bundle deploys after
    foundation in the same CD (scripts/bundle_registry.py), and this step runs
    on every deploy, so it's re-asserted each time. Returns a list of errors.
    """
    errors: list[str] = []
    for path, body in gold_source_grants(catalog, schema, sp):
        securable = path.rsplit("/permissions/", 1)[1]
        privs = ", ".join(body["changes"][0]["add"])
        if check:
            print(f"  WOULD GRANT {privs} on {securable} to {sp}")
            continue
        print(f"  granting {privs} on {securable} to {sp}")
        try:
            w.api_client.do("PATCH", path, body=body)
        except Exception as e:  # noqa: BLE001
            errors.append(f"could not grant {privs} on {securable} to {sp}: {e}")
    return errors


def assert_no_catalog_over_grant(w, catalog: str, sp: str) -> list[str]:
    """Fail if the app SP holds catalog-wide ALL_PRIVILEGES or MANAGE."""
    try:
        got = (
            w.api_client.do(
                "GET",
                f"/api/2.1/unity-catalog/permissions/catalog/{catalog}",
                body={"principal": sp},
            )
            or {}
        )
    except Exception as e:  # noqa: BLE001
        return [f"could not read catalog privileges for {sp}: {e}"]
    held: set[str] = set()
    for a in got.get("privilege_assignments") or []:
        if (a.get("principal") or "") == sp:
            held |= set(a.get("privileges") or [])
    over = held & FORBIDDEN_CATALOG_PRIVILEGES
    print(f"  catalog privileges held by {sp}: {sorted(held) or '(none)'}")
    if over:
        return [
            f"the app SP holds {sorted(over)} on catalog {catalog}; OntoBricks' own "
            f"grant helper asks for ALL_PRIVILEGES and it must not be granted — "
            f"revoke it and re-run"
        ]
    return []


def wait_for_task(
    app: AppClient, task_id: str, label: str, timeout: int = 900
) -> bool | None:
    """Poll /tasks/{id} until it stops running.

    Returns True/False on a definite outcome, or None when the task endpoint
    never reports one — the caller then decides from the OUTCOME (does the graph
    exist) rather than from the task. Without that third answer this spun for
    the whole timeout whenever the response shape was not what it expected,
    long after the build had actually finished.

    CAVEAT on the None path: `has_graph` cannot tell a just-built graph from the
    one that was already there, so on a --rebuild a None outcome means "the
    build was accepted and a graph exists", not "this build finished". That is
    why the unusable-status window below is minutes rather than seconds — long
    enough that a small graph has genuinely finished — and why the message says
    so. Confirming a rebuild exactly would need a build timestamp or a row-count
    delta the task API does not expose.
    """
    deadline = time.time() + timeout
    last = ""
    unknown = 0
    # ~2 minutes of unusable status before falling back to the outcome check.
    unknown_limit = 40
    while time.time() < deadline:
        status, body = app.call("GET", f"/tasks/{task_id}")
        if not isinstance(body, dict):
            unknown += 1
            if unknown >= unknown_limit:
                print(
                    f"    {label}: task endpoint gave no usable status "
                    f"({status}) for {unknown * 3}s; checking the result instead"
                )
                return None
            time.sleep(3)
            continue
        state = str(body.get("status") or body.get("state") or "").lower()
        message = str(body.get("message") or "")
        if not state:
            # A dict with no state field is just as useless as a non-dict, and
            # not counting it here is what made a build wait out the full
            # timeout before falling back to checking the result.
            unknown += 1
            if unknown >= unknown_limit:
                print(
                    f"    {label}: task {task_id} reported no state field for "
                    f"{unknown * 3}s; checking the result instead"
                )
                return None
            time.sleep(3)
            continue
        unknown = 0
        if message and message != last:
            print(f"    {label}: {message}")
            last = message
        if state in ("completed", "success", "succeeded", "done"):
            return True
        if state in ("failed", "error"):
            print(f"    {label} FAILED: {body}")
            return False
        time.sleep(3)
    print(f"    {label}: no terminal status after {timeout}s; checking the result")
    return None


# The Apps gateway's own error page, served while the app's server isn't up yet.
APP_GATEWAY_PAGE = "Databricks App - "


def app_is_starting(status: int, body: object) -> bool:
    """True when the answer came from the Apps gateway rather than the app.

    Right after a roll, `bundle run` reports the app started while its server is
    still starting, and the gateway answers every path with its own 502 page
    until it is up (about 6 s on dev). The app's own answers never
    carry that page, and a failed connection (status 0) means the same thing.
    """
    if status == 0:
        return True
    return (
        status in (502, 503, 504) and isinstance(body, str) and APP_GATEWAY_PAGE in body
    )


def wait_for_app(
    app: AppClient,
    timeout: float = 180,
    interval: float = 5,
    sleep=time.sleep,
    clock=time.time,
) -> bool:
    """Wait, at most `timeout` seconds, until the app itself answers `GET /`.

    Without this, step 3 read the gateway's 502 as an uninitialised registry,
    POSTed initialize to a server that wasn't listening, and failed the deploy
    (a dev deploy did this twice).
    """
    deadline = clock() + timeout
    while True:
        status, body = app.call("GET", "/")
        if not app_is_starting(status, body):
            return True
        if clock() >= deadline:
            print(
                f"  the app still isn't answering after {timeout:.0f}s (GET / -> {status})"
            )
            return False
        print(f"  waiting for the app to finish starting (GET / -> {status})")
        sleep(interval)


def ensure_registry(app: AppClient, check: bool) -> bool:
    """Initialise the Lakebase registry unless it already answers."""
    status, body = app.call("GET", "/api/v1/domains")
    if status == 200:
        print("  OK  registry already initialised (/api/v1/domains answers)")
        return True
    print(f"  registry not ready (/api/v1/domains -> {status})")
    if check:
        print("  WOULD POST /settings/registry/initialize")
        return False
    status, body = app.call("POST", "/settings/registry/initialize", {})
    print(f"  initialize -> {status} {str(body)[:200]}")
    status, _ = app.call("GET", "/api/v1/domains")
    ok = status == 200
    print(f"  /api/v1/domains -> {status}" + ("" if ok else "  (still not ready)"))
    return ok


def domain_is_built(app: AppClient) -> bool:
    """True when the registry already holds this domain WITH a built graph.

    `/api/v1/domains` reports one object per domain carrying `has_graph`; it does
    NOT expose per-version status, so an earlier version of this looked for a
    `versions{...status: PUBLISHED}` shape that never appears and therefore
    always answered False — re-importing and rebuilding the graph on every
    deploy instead of being the no-op the step is documented to be.
    """
    status, body = app.call("GET", "/api/v1/domains")
    if status != 200 or not isinstance(body, dict):
        return False
    for d in body.get("domains") or []:
        if not isinstance(d, dict):
            continue
        if str(d.get("name") or "").lower() != DOMAIN_FOLDER:
            continue
        return bool(d.get("has_graph"))
    return False


def import_and_build(
    app: AppClient,
    catalog: str,
    schema: str,
    llm_endpoint: str,
    rebuild: bool,
    reimport: bool,
    check: bool,
) -> list[str]:
    """Register and/or materialise the LakeRCM domain. Returns a list of errors.

    Three distinct jobs, which an earlier version conflated into one --rebuild
    flag that then died on `409 A domain named "lakercm" already exists`:

      * FIRST RUN — register the domain and build the graph.
      * --rebuild — the DATA changed (new documents landed). Reload the already
        published domain and re-materialise the triplestore. Nothing is
        re-registered, so there is nothing to conflict with. This is the common
        case: the graph maps gold, and gold changes every pipeline run.
      * --reimport — the DEFINITION changed (lakercm_domain_content.py). The
        registry entry has to go before it can be written again, so this deletes
        it first and then registers from scratch.
    """
    built = domain_is_built(app)
    if built and not rebuild and not reimport:
        print(
            f"  OK  {DOMAIN_NAME} v{DOMAIN_VERSION} already published "
            f"(--rebuild to re-materialise, --reimport to re-register)"
        )
        return []
    if check:
        what = (
            "re-register" if reimport else ("re-materialise" if rebuild else "register")
        )
        print(f"  WOULD {what} {DOMAIN_NAME} v{DOMAIN_VERSION}")
        return []

    domain = build_domain(catalog, schema, llm_endpoint)
    version = domain["versions"][DOMAIN_VERSION]

    # Establish the session (and the csrf_token cookie) before anything stateful.
    app.call("GET", "/")

    register = reimport or not built
    if register:
        if reimport:
            status, body = app.call(
                "DELETE", f"/settings/registry/domains/{DOMAIN_FOLDER}"
            )
            print(f"  removed the existing registry entry -> {status}")
            if status >= 400 and status != 404:
                return [
                    f"could not delete the registry entry: {status} {str(body)[:200]}"
                ]
        print(
            f"  importing {DOMAIN_NAME} v{DOMAIN_VERSION}: "
            f"{len(version['ontology']['classes'])} classes, "
            f"{len(version['ontology']['properties'])} properties, "
            f"{len(version['assignment']['entities'])} entity mappings, "
            f"{len(version['assignment']['relationships'])} relationship mappings"
        )
        app.call("POST", "/domain/reset", {})
        # The domain NAME is session state set by its own route. Skipping it is
        # what made the first attempt save a domain called `newdomain`.
        status, body = app.call(
            "POST",
            "/domain/info",
            {
                "name": DOMAIN_NAME,
                "description": domain["info"]["description"],
                "llm_endpoint": llm_endpoint,
                "base_uri": version["ontology"]["base_uri"],
            },
        )
        if status >= 400:
            return [f"/domain/info -> {status} {str(body)[:300]}"]

        status, body = app.call(
            "POST", "/domain/import", {"domain": domain, "version": DOMAIN_VERSION}
        )
        if status >= 400:
            return [f"/domain/import -> {status} {str(body)[:300]}"]
        status, body = app.call("POST", "/domain/save-to-uc", {})
        if status >= 400:
            return [f"/domain/save-to-uc -> {status} {str(body)[:300]}"]

        # A version must pass through IN-REVIEW before it can be PUBLISHED.
        for state in ("IN-REVIEW", "PUBLISHED"):
            status, body = app.call(
                "POST",
                "/domain/set-version-status",
                {
                    "domain_name": DOMAIN_FOLDER,
                    "version": DOMAIN_VERSION,
                    "status": state,
                },
            )
            if status >= 400:
                return [f"set-version-status {state} -> {status} {str(body)[:300]}"]
            print(f"  status -> {state}")
    else:
        print(f"  re-materialising the published {DOMAIN_NAME} v{DOMAIN_VERSION}")

    # Load the published version back, then materialise the triplestore. The
    # parameter is `domain` — not `name`, `project_name` or `folder`.
    status, body = app.call(
        "POST",
        "/domain/load-from-uc",
        {"domain": DOMAIN_FOLDER, "version": DOMAIN_VERSION},
    )
    if status >= 400:
        return [f"/domain/load-from-uc -> {status} {str(body)[:300]}"]

    status, body = app.call("POST", "/dtwin/sync/start", {})
    if status >= 400:
        return [f"/dtwin/sync/start -> {status} {str(body)[:300]}"]
    task_id = ""
    if isinstance(body, dict):
        task_id = str(body.get("task_id") or body.get("id") or "")
    if task_id:
        print(f"  building the graph (task {task_id})")
        outcome = wait_for_task(app, task_id, "build")
        if outcome is False:
            return ["the graph build failed"]
        if outcome is None and not domain_is_built(app):
            return ["the graph build reported no status and no graph exists"]
    if not domain_is_built(app):
        return ["the build finished but the domain reports no graph"]
    print("  graph built")
    return []


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--catalog", default=os.getenv("BUNDLE_VAR_catalog"))
    ap.add_argument(
        "--schema",
        default=os.getenv("BUNDLE_VAR_lakercm_schema", "lakercm"),
        help="the gold schema the graph maps (NOT the registry schema)",
    )
    ap.add_argument(
        "--registry-schema",
        default=os.getenv(
            "BUNDLE_VAR_ontobricks_registry_schema", "ontobricks_registry"
        ),
    )
    ap.add_argument("--app-name", default=os.getenv("BUNDLE_VAR_ontobricks_app_name"))
    ap.add_argument("--llm-endpoint", default=os.getenv("BUNDLE_VAR_llm_endpoint", ""))
    ap.add_argument("--check", action="store_true", help="report only; change nothing")
    ap.add_argument(
        "--rebuild",
        action="store_true",
        help="re-materialise the triplestore from the published "
        "domain (use after new documents land)",
    )
    ap.add_argument(
        "--reimport",
        action="store_true",
        help="re-register the domain from lakercm_domain_content.py, "
        "replacing the registry entry (use after the DEFINITION "
        "changes), then rebuild",
    )
    ap.add_argument(
        "--skip-domain",
        action="store_true",
        help="permissions + registry only, no domain import",
    )
    args = ap.parse_args()

    if not args.catalog or not args.app_name:
        sys.exit(
            "error: --catalog and --app-name are required "
            "(or set BUNDLE_VAR_catalog / BUNDLE_VAR_ontobricks_app_name)"
        )

    from databricks.sdk import WorkspaceClient

    w = WorkspaceClient()
    app_info = w.apps.get(name=args.app_name)
    sp = getattr(app_info, "service_principal_client_id", "") or ""
    url = getattr(app_info, "url", "") or ""
    state = getattr(getattr(app_info, "compute_status", None), "state", "?")
    if not sp or not url:
        sys.exit(f"error: app {args.app_name} has no SP or URL yet (state={state})")
    print(f"OntoBricks app {args.app_name} ({state}) at {url}")
    print(f"  service principal: {sp}")

    errors: list[str] = []

    print("\n[1/4] app self-grant (so the permission middleware can resolve an admin)")
    grant_app_self_manage(w, args.app_name, sp, args.check)

    print("\n[2/4] registry schema privileges, narrowly")
    grant_registry_privileges(w, args.catalog, args.registry_schema, sp, args.check)
    print(f"  ... and read access to the graph's sources in {args.schema}")
    errors += grant_gold_sources(w, args.catalog, args.schema, sp, args.check)
    errors += assert_no_catalog_over_grant(w, args.catalog, sp)

    token = w.config.oauth_token().access_token
    app = AppClient(url, token)

    print("\n[3/4] Lakebase registry")
    if not wait_for_app(app):
        errors.append(
            "the app never started answering; GET / still gets the Apps gateway's page"
        )
    elif not ensure_registry(app, args.check) and not args.check:
        errors.append("the registry did not initialise; /api/v1/domains still fails")

    print(f"\n[4/4] the {DOMAIN_NAME} domain")
    if args.skip_domain:
        print("  skipped (--skip-domain)")
    elif errors:
        print("  skipped: fix the errors above first")
    else:
        errors += import_and_build(
            app,
            args.catalog,
            args.schema,
            args.llm_endpoint,
            args.rebuild,
            args.reimport,
            args.check,
        )

    if errors:
        print("\nFAILED:", file=sys.stderr)
        for e in errors:
            print(f"  - {e}", file=sys.stderr)
        return 1
    print("\nOntoBricks is bootstrapped.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
