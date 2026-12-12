#!/usr/bin/env bash
# =============================================================================
# Multi-bundle deploy wrapper for LakeRCM (laptop and CI entrypoint).
# =============================================================================
# Sets up target-aware env + auth (scripts/_deploy_env.sh), builds the reviewer
# frontend (the apps bundle force-includes reviewer_app/frontend/dist/), and runs
# the multi-bundle orchestrator scripts/deploy_all.py. CI runs this same script,
# so a laptop deploy and a CI deploy take one path.
#
# Usage:
#   ./scripts/deploy.sh --target dev                  # iteration target
#   ./scripts/deploy.sh --target prod
#   ./scripts/deploy.sh --target prod --only apps     # extra deploy_all args pass through
#   ./scripts/deploy.sh --target dev --dry-run
#   SKIP_FRONTEND_BUILD=1 ./scripts/deploy.sh --target prod   # skip npm build
#
# A laptop deploy reads its BUNDLE_VAR_* from ~/.lakercm/<target>.env
# (template: .env.example; variables: AGENTS.md).
# =============================================================================
set -euo pipefail

DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# Accept `--target <t>` once and pass any other args through to deploy_all.
# CD appends a manual run's extra arguments after its own --target, so a second
# one, --target=<t>, or a prefix argparse would expand to --target (--targ) is
# refused here instead of silently winning (deploy_all.py also
# refuses a target that isn't the CD job's pinned Environment).
TARGET=""
PASS=()
while [[ $# -gt 0 ]]; do
  case "$1" in
    --target)
      if [[ -n "$TARGET" ]]; then
        echo "deploy.sh: --target is given twice ($TARGET, then ${2:-nothing}); give it once" >&2
        exit 2
      fi
      TARGET="${2:?--target needs a value}"; shift 2 ;;
    --t|--t=*|--ta*)
      echo "deploy.sh: give the target once, as --target <t> (got $1)" >&2
      exit 2 ;;
    *) PASS+=("$1"); shift ;;
  esac
done
[[ -n "$TARGET" ]] || { echo "usage: deploy.sh --target <dev|staging|prod> [deploy_all args]" >&2; exit 1; }

# The pin deploy_all.py checks its parsed --target against (LAKERCM_PINNED_TARGET).
# A CD job sets it from its Environment (deploy.yml), and it must agree with
# --target. Otherwise this script's single --target becomes the pin.
if [[ -n "${LAKERCM_PINNED_TARGET:-}" && "$LAKERCM_PINNED_TARGET" != "$TARGET" ]]; then
  echo "deploy.sh: --target $TARGET, but this run is pinned to $LAKERCM_PINNED_TARGET (its GitHub Environment)" >&2
  exit 2
fi
export LAKERCM_PINNED_TARGET="$TARGET"

# shellcheck source=/dev/null
source "$DIR/_deploy_env.sh"
setup_deploy_env "$TARGET"

# Build the reviewer frontend so reviewer_app/frontend/dist/ is fresh (the apps
# bundle force-includes it; a stale/missing dist ships a broken UI).
if [[ -z "${SKIP_FRONTEND_BUILD:-}" && -d "$DIR/../reviewer_app/frontend" ]]; then
  echo "[deploy] building reviewer frontend (set SKIP_FRONTEND_BUILD=1 to skip)"
  ( cd "$DIR/../reviewer_app/frontend" && npm run build )
fi

exec python3 "$DIR/deploy_all.py" --target "$TARGET" ${PASS[@]+"${PASS[@]}"}
