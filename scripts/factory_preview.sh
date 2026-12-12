#!/usr/bin/env bash
# =============================================================================
# Factory preview slots: deploy this checkout's apps to slot pv1, pv2 or pv3.
# =============================================================================
#   scripts/factory_preview.sh <deploy|destroy|status|validate|stop|regrant> <slot> \
#       [--only apps] [--fault none|checkpointer_init|startup]
#
# The factory's preview launcher runs this from the checkout
# with DATABRICKS_CONFIG_PROFILE, FACTORY_PREVIEW_SLOT and FACTORY_GITHUB_VARS
# set. Everything else, the reviewer frontend build included, is in
# scripts/factory_preview.py: a deploy consumes its fault file and runs its
# refusals before it builds anything. This wrapper only picks a Python that has
# the deploy dependencies.
# =============================================================================
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

PY="${LAKERCM_PREVIEW_PYTHON:-}"
if [[ -z "$PY" ]]; then
  if [[ -x "$ROOT/.venv/bin/python" ]]; then
    PY="$ROOT/.venv/bin/python"
  else
    PY="python3"
  fi
fi
if ! "$PY" -c 'import databricks.sdk, yaml' >/dev/null 2>&1; then
  echo "factory_preview: $PY can't import databricks-sdk and pyyaml." >&2
  echo "  uv venv $ROOT/.venv && uv pip install --python $ROOT/.venv/bin/python -r $ROOT/dev_tools/requirements-dev.txt" >&2
  exit 3
fi

exec "$PY" "$ROOT/scripts/factory_preview.py" "$@"
