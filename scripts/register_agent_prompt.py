"""Push the canonical agent system prompt to MLflow Prompt Registry.

The prompt source of truth is agent_app/agent/system_prompt.md. Editing
that file and running this script is the standard workflow for prompt
iteration — no Python edits and no bundle redeploys are required.

Pods pick up the new version within `PROMPT_RESOLUTION_TTL_SECONDS`
(default 60s) via the TTL refresh in agent_app/agent/graph.py.

Recommended path for non-urgent changes:
    python scripts/register_agent_prompt.py --alias candidate \\
        -m "Tighten guidance on auto-verified vocabulary"
    # then run the eval-gated promotion job (jobs/promote_prompt.py)

Emergency / hot-fix path (skip eval gate):
    python scripts/register_agent_prompt.py --alias champion \\
        -m "Hot-fix: stop hallucinating about auto-verified docs"

Dry run (no MLflow calls):
    python scripts/register_agent_prompt.py --dry-run

Ensure @champion exists, as the caller (CD's apps `agent_prompt` step):
    python scripts/register_agent_prompt.py --ensure --prompt-name <c.s.name>
    If @champion resolves, nothing changes: it prints the version. Otherwise,
    if the legacy @production resolves, champion is aliased to that version.
    Otherwise system_prompt.md is registered and champion aliased to it. It
    never moves an existing @champion, so a promotion or rollback outlives the
    next deploy, and it prints versions only, never a template. A failure
    prints one line, the exception's class and error code, never its message,
    and exits 1. The agent itself only reads the registry (agent/graph.py).

Required env when --prompt-name is not passed:
    DATABRICKS_CATALOG, LAKERCM_SCHEMA (defaults to 'lakercm')

Auth: uses the local Databricks CLI profile (mlflow.set_tracking_uri('databricks')).
In CD, the deployer's environment (the SDK's auth, which MLflow uses).
"""

import argparse
import os
import re
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_TEMPLATE = REPO_ROOT / "agent_app" / "agent" / "system_prompt.md"
# The agent's aliases: LAKERCM_CHAMPION_ALIAS in bundles/apps/resources/
# agent_app.yml, and graph.py's LEGACY_ALIAS default (old registries used it).
CHAMPION_ALIAS = "champion"
LEGACY_ALIAS = "production"
ENSURE_COMMIT_MESSAGE = "initial registration by CD (register_agent_prompt.py --ensure)"
# The error codes that mean "no such prompt or alias" (UC's store already
# returns None for the first). Anything else, PERMISSION_DENIED included,
# raises: --ensure never writes after a read it couldn't make.
_MISSING_CODES = frozenset({"RESOURCE_DOES_NOT_EXIST", "NOT_FOUND"})
# An error code as MLflow's ErrorCode names look (PERMISSION_DENIED).
_ERROR_CODE_SHAPE = re.compile(r"[A-Z][A-Z0-9_]{0,63}")


def _version_by_alias(client, name: str, alias: str):
    """The version `alias` points at, or None when the prompt or alias is missing."""
    try:
        return client.get_prompt_version_by_alias(name, alias)
    except Exception as e:  # noqa: BLE001 - only the missing codes are swallowed
        if getattr(e, "error_code", None) in _MISSING_CODES:
            return None
        raise


def ensure_champion(
    client,
    name: str,
    template: str,
    *,
    champion: str = CHAMPION_ALIAS,
    legacy: str = LEGACY_ALIAS,
    log=print,
) -> dict:
    """Make `name@champion` resolve, without ever moving an existing one.

    Returns {"action": "unchanged" | "aliased_from_legacy" | "registered",
    "version": int}. Logs one line, with versions only.
    """
    current = _version_by_alias(client, name, champion)
    if current is not None:
        version = int(current.version)
        log(f"agent_prompt: {name}@{champion}={version} unchanged")
        return {"action": "unchanged", "version": version}
    if legacy and legacy != champion:
        old = _version_by_alias(client, name, legacy)
        if old is not None:
            version = int(old.version)
            client.set_prompt_alias(name, champion, version)
            log(
                f"agent_prompt: {name}@{champion} was missing; set to "
                f"@{legacy}'s v{version}"
            )
            return {"action": "aliased_from_legacy", "version": version}
    created = client.register_prompt(
        name=name, template=template, commit_message=ENSURE_COMMIT_MESSAGE
    )
    version = int(created.version)
    client.set_prompt_alias(name, champion, version)
    log(
        f"agent_prompt: {name}@{champion} was missing; registered v{version} "
        f"from system_prompt.md and set {champion} to it"
    )
    return {"action": "registered", "version": version}


def _failure_line(name: str, e: BaseException) -> str:
    """--ensure's one failure line: the exception's class and error code only.

    The message is never printed: a registry error can carry backend
    text, newlines and even template text. MlflowException.error_code is
    always an ErrorCode name; any other exception's error_code is kept only
    if it has that shape, else the code is `none`.
    """
    code = getattr(e, "error_code", None)
    if not (isinstance(code, str) and _ERROR_CODE_SHAPE.fullmatch(code)):
        code = "none"
    return f"agent_prompt: FAILED on {name}: {type(e).__name__} {code}"


def _resolve_prompt_name(explicit: str | None) -> str:
    if explicit:
        return explicit
    if os.getenv("LAKERCM_PROMPT_NAME"):
        return os.environ["LAKERCM_PROMPT_NAME"]
    catalog = os.environ.get("DATABRICKS_CATALOG")
    schema = os.environ.get("LAKERCM_SCHEMA", "lakercm")
    if not catalog:
        sys.exit(
            "ERROR: --prompt-name not set and DATABRICKS_CATALOG env is empty. "
            "Either pass --prompt-name explicitly or set DATABRICKS_CATALOG."
        )
    return f"{catalog}.{schema}.agent_system_prompt"


def main() -> int:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument(
        "--template",
        type=Path,
        default=DEFAULT_TEMPLATE,
        help=f"Path to the prompt template file (default: {DEFAULT_TEMPLATE})",
    )
    p.add_argument(
        "--alias",
        default=None,
        help="If set, bump this alias to the new version (e.g. 'candidate', 'champion').",
    )
    p.add_argument(
        "-m",
        "--commit-message",
        default="manual push via scripts/register_agent_prompt.py",
        help="Commit message stored on the new MLflow prompt version.",
    )
    p.add_argument(
        "--dry-run",
        action="store_true",
        help="Show what would be registered without calling MLflow.",
    )
    p.add_argument(
        "--prompt-name",
        default=None,
        help="Fully-qualified UC prompt name. Defaults to "
        "$LAKERCM_PROMPT_NAME or "
        "$DATABRICKS_CATALOG.$LAKERCM_SCHEMA.agent_system_prompt.",
    )
    p.add_argument(
        "--ensure",
        action="store_true",
        help="Make @champion resolve without moving an existing one (see above). "
        "Takes no --alias.",
    )
    args = p.parse_args()

    if args.ensure and args.alias:
        p.error("--ensure takes no --alias: it only ever sets champion")

    if not args.template.exists():
        sys.exit(f"ERROR: prompt file does not exist: {args.template}")

    template = args.template.read_text(encoding="utf-8")
    prompt_name = _resolve_prompt_name(args.prompt_name)

    if args.ensure:
        print(f"agent_prompt: ensure {prompt_name}@{CHAMPION_ALIAS}", flush=True)
        if args.dry_run:
            print("--- DRY RUN: no MLflow calls made ---")
            return 0
        try:
            from mlflow import MlflowClient  # lazily, as below

            client = MlflowClient(
                tracking_uri="databricks", registry_uri="databricks-uc"
            )
            ensure_champion(client, prompt_name, template)
        except Exception as e:  # noqa: BLE001 - reported as one line, exit 1
            print(_failure_line(prompt_name, e), flush=True)
            return 1
        return 0

    print(f"Prompt file: {args.template} ({len(template)} chars)")
    print(f"Prompt name: {prompt_name}")
    print(f"Alias bump:  {args.alias or '(none)'}")
    print(f"Message:     {args.commit_message}")

    if args.dry_run:
        print("--- DRY RUN: no MLflow calls made ---")
        return 0

    import mlflow  # imported lazily so --dry-run / --help work without mlflow installed

    mlflow.set_tracking_uri("databricks")
    prompt = mlflow.genai.register_prompt(
        name=prompt_name,
        template=template,
        commit_message=args.commit_message,
    )
    print(f"Registered version: {prompt.version}")

    if args.alias:
        mlflow.genai.set_prompt_alias(
            name=prompt_name, alias=args.alias, version=prompt.version
        )
        print(f"Alias '{args.alias}' -> v{prompt.version}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
