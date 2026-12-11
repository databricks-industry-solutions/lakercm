#!/usr/bin/env bash
# =============================================================================
# Regression test for the setup_deploy_env host/token pairing guard under the
# REAL caller conditions: `set -euo pipefail` active, sourced + called as a
# PLAIN statement in the same shell (exactly how scripts/deploy.sh does it).
#
# It pins two behaviors that a Python unit test cannot cover (this is shell
# errexit semantics):
#   1. DEFAULT path (LAKERCM_PROFILE unset) + `databricks auth profiles`
#      failing must NOT abort — the guard's command substitution has to tolerate
#      a failed pipeline (errexit-safe `if ! capture; then`) and fall through to
#      warn + proceed. This is the backward-compat contract: the default path
#      historically had no host check at all.
#   2. OVERRIDDEN path (LAKERCM_PROFILE set) + unreadable host must ABORT
#      (return 1) — fail-closed: never mint a token we can't verify.
#
#   Run:  bash scripts/tests/test_deploy_env_errexit.sh   (exit 0 = pass)
# =============================================================================
set -uo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ENV_SH="$HERE/../_deploy_env.sh"

tmp="$(mktemp -d)"
trap 'rm -rf "$tmp"' EXIT
cat > "$tmp/ws.env" <<'EOF'
export BUNDLE_VAR_workspace_host=https://example-host.cloud.databricks.com
EOF

# `databricks` stub: `auth profiles` FAILS (simulates not-logged-in / CLI hiccup),
# `auth token` SUCCEEDS (so we isolate the guard's capture, not the token mint).
stub_dir="$tmp/bin"
mkdir -p "$stub_dir"
cat > "$stub_dir/databricks" <<'EOF'
#!/usr/bin/env bash
if [[ "${1:-}" == "auth" && "${2:-}" == "profiles" ]]; then exit 1; fi
if [[ "${1:-}" == "auth" && "${2:-}" == "token" ]]; then
  [[ -n "${STUB_TOKEN_ARGS:-}" ]] && echo "$*" > "$STUB_TOKEN_ARGS"
  echo '{"access_token":"STUBTOKEN"}'; exit 0
fi
exit 0
EOF
chmod +x "$stub_dir/databricks"

# A stub whose EVERY call fails — used by the CI/BYO-token case to prove that
# providing DATABRICKS_TOKEN makes setup_deploy_env skip the CLI entirely
# (no `auth token` mint, no `auth profiles` guard).
fail_stub="$tmp/failbin"
mkdir -p "$fail_stub"
cat > "$fail_stub/databricks" <<'EOF'
#!/usr/bin/env bash
exit 1
EOF
chmod +x "$fail_stub/databricks"

# Run setup_deploy_env as a PLAIN statement under `set -euo pipefail`, capturing
# the function's return code without an `if`/`&&` (those would disable errexit
# inside the callee and mask the very bug we're guarding against).
run_case() {  # $1 = LAKERCM_PROFILE value ("" = leave unset)
  local prof="$1"
  (
    export PATH="$stub_dir:$PATH"
    export LAKERCM_ENV_FILE="$tmp/ws.env"
    if [[ -n "$prof" ]]; then
      export LAKERCM_PROFILE="$prof"
    else
      unset LAKERCM_PROFILE
    fi
    bash -c '
      set -euo pipefail
      source "'"$ENV_SH"'"
      setup_deploy_env prod
    ' >/dev/null 2>&1
  )
  echo "$?"
}

run_ci_case() {  # DATABRICKS_TOKEN preset -> CI/BYO-token mode, must NOT call the CLI
  (
    export PATH="$fail_stub:$PATH"
    unset LAKERCM_PROFILE LAKERCM_ENV_FILE
    export DATABRICKS_TOKEN=CITESTTOKEN
    export DATABRICKS_HOST=https://example-host.cloud.databricks.com
    bash -c '
      set -euo pipefail
      source "'"$ENV_SH"'"
      setup_deploy_env prod
    ' >/dev/null 2>&1
  )
  echo "$?"
}

run_oidc_case() {  # github-oidc + client id, no token -> CI mode, keeps github-oidc
  (
    export PATH="$fail_stub:$PATH"
    unset LAKERCM_PROFILE LAKERCM_ENV_FILE
    export DATABRICKS_AUTH_TYPE=github-oidc
    export DATABRICKS_CLIENT_ID=00000000-0000-0000-0000-000000000000
    export DATABRICKS_TOKEN=
    export DATABRICKS_HOST=https://example-host.cloud.databricks.com
    bash -c '
      set -euo pipefail
      source "'"$ENV_SH"'"
      setup_deploy_env prod >/dev/null 2>&1
      echo "$DATABRICKS_AUTH_TYPE ${DATABRICKS_TOKEN-unset}"
    ' 2>/dev/null
  )
}

run_m2m_case() {  # oauth-m2m + client id + secret -> CI mode, keeps oauth-m2m, drops the token
  (
    export PATH="$fail_stub:$PATH"
    unset LAKERCM_PROFILE LAKERCM_ENV_FILE
    export DATABRICKS_AUTH_TYPE=oauth-m2m
    export DATABRICKS_CLIENT_ID=00000000-0000-0000-0000-000000000000
    export DATABRICKS_CLIENT_SECRET=not-a-real-secret
    # A token in scope must be dropped: the SDK would otherwise prefer it and
    # silently fall back to pat auth, which breaks w.config.oauth_token().
    export DATABRICKS_TOKEN=dummy-token-should-be-unset
    export DATABRICKS_HOST=https://example-host.cloud.databricks.com
    bash -c '
      set -euo pipefail
      source "'"$ENV_SH"'"
      setup_deploy_env prod >/dev/null 2>&1
      echo "$DATABRICKS_AUTH_TYPE ${DATABRICKS_TOKEN-unset}"
    ' 2>/dev/null
  )
}

run_profile_case() {  # env file names the profile -> the token is minted from it
  (
    export PATH="$stub_dir:$PATH"
    unset LAKERCM_PROFILE DATABRICKS_CONFIG_PROFILE DATABRICKS_TOKEN DATABRICKS_AUTH_TYPE
    cat > "$tmp/profile.env" <<'ENV'
export BUNDLE_VAR_workspace_host=https://example-host.cloud.databricks.com
export DATABRICKS_CONFIG_PROFILE=from-env-file
ENV
    export LAKERCM_ENV_FILE="$tmp/profile.env"
    export STUB_TOKEN_ARGS="$tmp/token_args"
    bash -c '
      set -euo pipefail
      source "'"$ENV_SH"'"
      setup_deploy_env prod
    ' >/dev/null 2>&1
    cat "$tmp/token_args" 2>/dev/null
  )
}

run_default_path_case() {  # $1 = create the default env file? (yes/no) -> rc
  local make="$1"
  (
    export PATH="$stub_dir:$PATH"
    unset LAKERCM_PROFILE LAKERCM_ENV_FILE DATABRICKS_TOKEN DATABRICKS_AUTH_TYPE
    export HOME="$tmp/home-$make"
    mkdir -p "$HOME/.lakercm"
    if [[ "$make" == "yes" ]]; then
      cp "$tmp/ws.env" "$HOME/.lakercm/dev.env"
    fi
    bash -c '
      set -euo pipefail
      source "'"$ENV_SH"'"
      setup_deploy_env dev
    ' >/dev/null 2>&1
  )
  echo "$?"
}

fail=0

profile_args="$(run_profile_case)"
if [[ "$profile_args" == *"-p from-env-file"* ]]; then
  echo "PASS: the env file's DATABRICKS_CONFIG_PROFILE is the profile the token is minted from"
else
  echo "FAIL: token minted with '$profile_args' (want '-p from-env-file')"
  fail=1
fi

default_env_rc="$(run_default_path_case yes)"
if [[ "$default_env_rc" == "0" ]]; then
  echo "PASS: default env file ~/.lakercm/<target>.env is found -> rc=0"
else
  echo "FAIL: default env file not used (rc=$default_env_rc)"
  fail=1
fi

missing_env_rc="$(run_default_path_case no)"
if [[ "$missing_env_rc" == "1" ]]; then
  echo "PASS: missing env file -> rc=1"
else
  echo "FAIL: missing env file did not fail (rc=$missing_env_rc)"
  fail=1
fi

oidc_out="$(run_oidc_case)"
if [[ "$oidc_out" == "github-oidc unset" ]]; then
  echo "PASS: CI OIDC path (github-oidc + client id) -> keeps github-oidc, no token, no CLI call"
else
  echo "FAIL: CI OIDC path returned '$oidc_out' (want 'github-oidc unset')"
  fail=1
fi

m2m_out="$(run_m2m_case)"
if [[ "$m2m_out" == "oauth-m2m unset" ]]; then
  echo "PASS: CI M2M path (oauth-m2m + client id + secret) -> keeps oauth-m2m, token dropped, no CLI call"
else
  echo "FAIL: CI M2M path returned '$m2m_out' (want 'oauth-m2m unset')"
  fail=1
fi

default_rc="$(run_case "")"
if [[ "$default_rc" == "0" ]]; then
  echo "PASS: default path (override unset) + unreadable profiles -> rc=0 (continues)"
else
  echo "FAIL: default path aborted (rc=$default_rc) — backward-compat regression"
  fail=1
fi

override_rc="$(run_case "some-classic-profile")"
if [[ "$override_rc" == "1" ]]; then
  echo "PASS: overridden path (LAKERCM_PROFILE set) + unreadable host -> rc=1 (fail-closed)"
else
  echo "FAIL: overridden path did not fail closed (rc=$override_rc)"
  fail=1
fi

ci_rc="$(run_ci_case)"
if [[ "$ci_rc" == "0" ]]; then
  echo "PASS: CI/BYO-token path (DATABRICKS_TOKEN preset) -> rc=0 without calling the CLI"
else
  echo "FAIL: CI/BYO-token path aborted (rc=$ci_rc) — should skip the mint and succeed"
  fail=1
fi

if [[ "$fail" == "0" ]]; then
  echo "ALL PASS"
  exit 0
fi
echo "TEST FAILED"
exit 1
