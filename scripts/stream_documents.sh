#!/usr/bin/env bash
# =============================================================================
# Drip-feed documents at the reviewer app's upload endpoint (throughput test).
# =============================================================================
# Replaces the old stream_referrals.sh, which hardcoded referral_NNNN.png from a
# local screenshot folder. That corpus is gone, and it was the wrong input for
# two reasons:
#
#   * The screenshots were EHR-UI captures whose real ICD-10 codes are absent
#     from the curated demo terminology (scripts/seed_reference_data.py), so
#     every one of them tripped `invalid_code` and could never auto-verify. The
#     reference tables are a closed world on purpose; documents must come from
#     the generator that respects it (synthetic_data/docgen.py, whose emitted
#     code universe is asserted to be a subset of the seed by
#     scripts/tests/test_synthetic_docgen.py).
#   * It sent `document_type=referral` for every file regardless of content,
#     mislabelling the corpus and bypassing what silver_classify_label exists
#     to do. This sends no document_type at all unless you ask for one, so the
#     classifier is exercised the way it is in production.
#
# The documents themselves come from the generator job
# (lakercm-generate-synthetic-documents), which writes PDFs straight into the
# documents input volume — that is the normal ingestion path and needs no
# uploader. Use THIS script only to load-test the app's HTTP upload route.
#
# Usage:
#   APP_URL=https://<reviewer-app-host> DATABRICKS_PROFILE=<profile> \
#     ./scripts/stream_documents.sh
#
#   SRC_DIR       where the documents are (default: ./build/stream_corpus,
#                 populated from the volume by --pull)
#   COUNT         how many to send (default: 25)
#   DELAY_SECONDS pause between uploads (default: 1)
#   DOCUMENT_TYPE optional; omitted by default so the classifier decides
#   VOLUME        UC volume path used by --pull (default: the dev input volume)
#
#   ./scripts/stream_documents.sh --pull    # download COUNT docs from VOLUME first
# =============================================================================
set -euo pipefail

APP_URL="${APP_URL:?set APP_URL to your reviewer app URL, e.g. https://<reviewer-app-host>}"
PROFILE="${DATABRICKS_PROFILE:?set DATABRICKS_PROFILE to your CLI profile name}"
SRC_DIR="${SRC_DIR:-build/stream_corpus}"
COUNT="${COUNT:-25}"
DELAY_SECONDS="${DELAY_SECONDS:-1}"
DOCUMENT_TYPE="${DOCUMENT_TYPE:-}"
VOLUME="${VOLUME:-}"

if [[ "${1:-}" == "--pull" ]]; then
  [[ -n "$VOLUME" ]] || { echo "--pull needs VOLUME=/Volumes/<catalog>/<schema>/documents_input"; exit 2; }
  mkdir -p "$SRC_DIR"
  echo "Pulling up to $COUNT documents from $VOLUME into $SRC_DIR"
  # `databricks fs ls` prints one name per line; take the first COUNT documents.
  databricks fs ls "dbfs:$VOLUME" -p "$PROFILE" \
    | grep -Ei '\.(pdf|png|jpg|jpeg)$' | head -n "$COUNT" | while read -r name; do
      databricks fs cp "dbfs:$VOLUME/$name" "$SRC_DIR/$name" -p "$PROFILE" --overwrite >/dev/null
      echo "  pulled $name"
    done
fi

TOKEN="$(databricks auth token -p "$PROFILE" | jq -r '.access_token')"
[[ -n "$TOKEN" && "$TOKEN" != "null" ]] || { echo "No token from profile $PROFILE"; exit 1; }

# Any document the generator (or --pull) left behind, in a stable order. No
# filename pattern is assumed: the old referral_NNNN.png shape is gone.
mapfile -t DOCS < <(find "$SRC_DIR" -maxdepth 1 -type f \
  \( -iname '*.pdf' -o -iname '*.png' -o -iname '*.jpg' -o -iname '*.jpeg' \) \
  | sort | head -n "$COUNT")

if [[ ${#DOCS[@]} -eq 0 ]]; then
  echo "No documents in $SRC_DIR. Run the generator job first, then --pull," >&2
  echo "or point SRC_DIR at a folder of generated PDFs." >&2
  exit 1
fi

echo "Streaming ${#DOCS[@]} documents from $SRC_DIR to $APP_URL"
[[ -n "$DOCUMENT_TYPE" ]] && echo "  (forcing document_type=$DOCUMENT_TYPE)" \
                          || echo "  (no document_type sent; the classifier labels them)"
echo

ok=0
err=0
for f in "${DOCS[@]}"; do
  case "${f##*.}" in
    pdf|PDF)        ctype=application/pdf ;;
    png|PNG)        ctype=image/png ;;
    jpg|JPG|jpeg|JPEG) ctype=image/jpeg ;;
    *)              ctype=application/octet-stream ;;
  esac
  echo "-> $(basename "$f") ($(wc -c <"$f" | tr -d ' ') bytes)"
  args=(-F "file=@${f};type=${ctype}"
        -F "notes=upload-path load test $(date -u +%FT%TZ)")
  [[ -n "$DOCUMENT_TYPE" ]] && args+=(-F "document_type=${DOCUMENT_TYPE}")
  http_code=$(curl -sS -o /tmp/stream_resp.json -w "%{http_code}" \
    -X POST "$APP_URL/api/documents/upload" \
    -H "Authorization: Bearer $TOKEN" "${args[@]}")
  echo "  status=$http_code body=$(head -c 240 /tmp/stream_resp.json)"
  if [[ "$http_code" =~ ^2 ]]; then ok=$((ok+1)); else
    err=$((err+1)); echo "  WARN: non-2xx, continuing"
  fi
  sleep "$DELAY_SECONDS"
done

echo
echo "Done. ok=$ok err=$err  Check: $APP_URL/overview"
