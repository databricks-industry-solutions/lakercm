# =============================================================================
# Shared deploy env/auth setup — sourceable.  Used by scripts/deploy.sh so the
# target-aware auth lives in one place.
# =============================================================================
# setup_deploy_env <target>
#   - sources the target's env file for the BUNDLE_VAR_*
#     (default ~/.lakercm/<target>.env; template: .env.example)
#   - mints a STATIC token (AUTH_TYPE=pat) from a CLI profile, to dodge the
#     exit-45 OAuth refresh race on alert/dashboard/grant deploys (a fresh access
#     token lasts the run). The profile is DATABRICKS_CONFIG_PROFILE as the env
#     file (or your shell) sets it, else DEFAULT.
#   - points the CLI at a local terraform when there is one, for any bundle
#     whose deployment state is still terraform's
#
# Additive operator overrides (unset == the behavior above):
#   LAKERCM_ENV_FILE  — absolute path to the BUNDLE_VAR_* env file.
#   LAKERCM_PROFILE   — CLI profile to mint the deploy token from, over the
#                           env file's DATABRICKS_CONFIG_PROFILE. Lets a target
#                           deploy through a DIFFERENT workspace without editing
#                           any target block — the CLI honors the ambient
#                           DATABRICKS_HOST+DATABRICKS_TOKEN.
#   LAKERCM_STATE_ROOT — consumed downstream by scripts/deploy_all.py (not
#                           here) to isolate per-bundle local deployment state.
# Safety: the host/token pairing guard below asserts the chosen profile's host
# matches the env file's BUNDLE_VAR_workspace_host, so a token for one
# workspace is never paired with another's host. It is FAIL-CLOSED when
# LAKERCM_PROFILE is set (the deliberate cross-workspace reroute — an
# unverifiable/mismatched host aborts) and best-effort (warn only, never abort)
# otherwise.
# =============================================================================

# Use a local terraform for any bundle whose deployment state is still
# terraform's. Every bundle deploys on the CLI's direct engine; a deployment that
# started on terraform deploys on it once more before the CLI migrates its state,
# and without a local binary the CLI downloads its own. The pin stays 1.13.0,
# the version CI installs when it needs terraform (setup-deploy-tools). A
# caller-set DATABRICKS_TF_EXEC_PATH / DATABRICKS_TF_VERSION wins.
_pin_local_terraform() {
  if [[ -z "${DATABRICKS_TF_EXEC_PATH:-}" ]]; then
    local tf
    tf="$(command -v terraform 2>/dev/null || true)"
    [[ -n "$tf" ]] || return 0
    export DATABRICKS_TF_EXEC_PATH="$tf"
  fi
  export DATABRICKS_TF_VERSION="${DATABRICKS_TF_VERSION:-1.13.0}"
}

setup_deploy_env() {
  local target="${1:?usage: setup_deploy_env <target>}"

  # ── CI / bring-your-own-credential mode ─────────────────────────────────
  # If the caller already provides authentication — DATABRICKS_AUTH_TYPE=oauth-m2m
  # with DATABRICKS_CLIENT_ID + DATABRICKS_CLIENT_SECRET (the deployer SP's OAuth
  # secret; real OAuth, so w.config.oauth_token() works — which the OntoBricks
  # bootstrap needs to call the app's API, and a PAT cannot do), or
  # DATABRICKS_AUTH_TYPE=github-oidc with DATABRICKS_CLIENT_ID (workload identity
  # federation: the CLI and SDK trade the job's GitHub OIDC token for a Databricks
  # one, so no secret exists at all), or a DATABRICKS_TOKEN (a deployer-SP PAT) —
  # skip the profile PAT-mint, the `databricks auth profiles`
  # host-guard, and the local env-file requirement: the caller (the CI
  # workflow) has already exported DATABRICKS_HOST and the BUNDLE_VAR_* set
  # directly. This lets deploy.sh — and therefore the exact same
  # deploy_all.py path used from a laptop — run unchanged in CI.
  #
  # With neither set (every laptop deploy), this block is a no-op and the
  # profile-mint path below runs (guarded by scripts/tests/test_deploy_env_errexit.sh).
  local ci_auth=""
  if [[ "${DATABRICKS_AUTH_TYPE:-}" == "oauth-m2m" \
        && -n "${DATABRICKS_CLIENT_ID:-}" && -n "${DATABRICKS_CLIENT_SECRET:-}" ]]; then
    ci_auth=oauth-m2m
  elif [[ "${DATABRICKS_AUTH_TYPE:-}" == "github-oidc" && -n "${DATABRICKS_CLIENT_ID:-}" ]]; then
    ci_auth=github-oidc
  elif [[ -n "${DATABRICKS_TOKEN:-}" ]]; then
    ci_auth=pat
  fi
  if [[ -n "$ci_auth" ]]; then
    export DATABRICKS_HOST="${DATABRICKS_HOST:-${BUNDLE_VAR_workspace_host:-}}"
    if [[ -z "${DATABRICKS_HOST:-}" ]]; then
      echo "ERROR: CI auth ($ci_auth) is provided but neither DATABRICKS_HOST nor" >&2
      echo "       BUNDLE_VAR_workspace_host is set — cannot target a workspace." >&2
      return 1
    fi
    export DATABRICKS_AUTH_TYPE="$ci_auth"
    # Both OAuth modes must not leave a token in the environment: the SDK prefers
    # a present DATABRICKS_TOKEN and would silently fall back to pat auth, which
    # is exactly the failure this mode exists to avoid.
    if [[ "$ci_auth" == "github-oidc" || "$ci_auth" == "oauth-m2m" ]]; then
      unset DATABRICKS_TOKEN
    fi
    unset DATABRICKS_CONFIG_PROFILE
    _pin_local_terraform
    echo "[deploy] target=$target auth=$ci_auth (CI/BYO) host=${DATABRICKS_HOST%/}" >&2
    return 0
  fi

  # Capture whether the operator EXPLICITLY set a profile override *before*
  # the env file is sourced. This flips the host/token guard below from
  # best-effort to fail-closed (deliberate cross-workspace reroute — an
  # unverifiable host must never mint a token).
  local profile_overridden=0
  if [[ -n "${LAKERCM_PROFILE:-}" ]]; then
    profile_overridden=1
  fi
  # NOTE: do NOT name this local `path` — in zsh, `path` is the special array
  # tied to $PATH, and `local path=...` silently destroys PATH for the whole
  # function (python3/databricks become "command not found" when sourced from
  # a zsh shell; bash callers were unaffected).
  local envpath="${LAKERCM_ENV_FILE:-$HOME/.lakercm/$target.env}"
  if [[ ! -f "$envpath" ]]; then
    echo "ERROR: env file not found at $envpath." >&2
    echo "       Copy .env.example there and fill it in (see AGENTS.md)," >&2
    echo "       or point LAKERCM_ENV_FILE at your file." >&2
    return 1
  fi
  # shellcheck source=/dev/null
  source "$envpath"
  if [[ -z "${BUNDLE_VAR_workspace_host:-}" ]]; then
    echo "ERROR: $envpath does not set BUNDLE_VAR_workspace_host." >&2
    return 1
  fi
  export DATABRICKS_HOST="${BUNDLE_VAR_workspace_host}"
  local profile="${DATABRICKS_CONFIG_PROFILE:-DEFAULT}"
  if [[ "$profile_overridden" == "1" ]]; then
    profile="$LAKERCM_PROFILE"
  fi

  # Pair the token with the matching host: mint the token from $profile ONLY if
  # that profile's configured host matches the env file's workspace_host.
  #
  # errexit-safe capture: the caller (deploy.sh) runs `set -euo pipefail`
  # and sources+calls us in the SAME shell, so a bare `x="$(pipeline)"` whose
  # pipeline fails (e.g. `databricks auth profiles` errors, or pipefail catches
  # a non-zero upstream) would ABORT the function before we reach the branch
  # logic below. Wrapping the capture in `if ! ...; then` disables errexit for
  # that command and swallows pipefail, so an unreadable host deterministically
  # yields an EMPTY $got and flows into the branch logic (fail-closed only when
  # LAKERCM_PROFILE is set; warn + proceed otherwise).
  local profile_host=""
  if ! profile_host="$(databricks auth profiles -o json 2>/dev/null \
    | python3 -c 'import sys,json
try:
    profs = json.load(sys.stdin).get("profiles", [])
except Exception:
    profs = []
name = sys.argv[1]
print(next((p.get("host","") for p in profs if p.get("name")==name), ""))' "$profile")"; then
    profile_host=""
  fi
  local want="${DATABRICKS_HOST%/}"
  local got="${profile_host%/}"
  if [[ "$profile_overridden" == "1" ]]; then
    # Deliberate cross-workspace reroute — FAIL CLOSED. Never mint a token we
    # can't positively verify against the target host: an unreadable host
    # ($got empty) is a hard error here, not a warning.
    if [[ -z "$got" ]]; then
      echo "ERROR: could not read a host for profile '$profile' from" >&2
      echo "       'databricks auth profiles' — refusing to mint a token that" >&2
      echo "       can't be verified against BUNDLE_VAR_workspace_host ($want)." >&2
      echo "       Check that LAKERCM_PROFILE names a valid, logged-in profile." >&2
      return 1
    fi
    if [[ "$got" != "$want" ]]; then
      echo "ERROR: profile '$profile' host ($got) does not match this deploy's" >&2
      echo "       BUNDLE_VAR_workspace_host ($want)." >&2
      echo "       Refusing to pair a token from '$profile' with a different host." >&2
      echo "       Fix LAKERCM_PROFILE and/or LAKERCM_ENV_FILE so they agree." >&2
      return 1
    fi
  else
    # Profile from the env file (or DEFAULT) — best-effort only: warn on a
    # readable mismatch or an unreadable host, but proceed either way.
    if [[ -z "$got" ]]; then
      echo "[deploy] WARNING: could not read host for profile '$profile' from" >&2
      echo "         'databricks auth profiles'; skipping the host/token match check." >&2
    elif [[ -n "$want" && "$got" != "$want" ]]; then
      echo "[deploy] WARNING: profile '$profile' host ($got) does not match" >&2
      echo "         BUNDLE_VAR_workspace_host ($want); proceeding." >&2
    fi
  fi
  echo "[deploy] target=$target profile=$profile host=$want" >&2

  DATABRICKS_TOKEN="$(databricks auth token -p "$profile" 2>/dev/null | python3 -c 'import sys,json;print(json.load(sys.stdin)["access_token"])')"
  export DATABRICKS_TOKEN
  export DATABRICKS_AUTH_TYPE=pat
  unset DATABRICKS_CONFIG_PROFILE
  _pin_local_terraform
}
