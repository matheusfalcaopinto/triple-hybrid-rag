#!/usr/bin/env bash
set -euo pipefail

usage() {
  cat <<'USAGE'
Usage: scripts/smoke_p0_staging.sh --base-url URL [--dry-run]

Runs a fail-closed P0 staging smoke. The automated path only probes health,
readiness, and unauthenticated ingest rejection; broader fake-call and browser
evidence remains a manual certification checklist.
USAGE
}

BASE_URL=""
DRY_RUN=false

while [[ $# -gt 0 ]]; do
  case "$1" in
    --base-url)
      BASE_URL="${2:-}"
      shift 2
      ;;
    --dry-run)
      DRY_RUN=true
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "Unknown argument: $1" >&2
      usage >&2
      exit 2
      ;;
  esac
done

if [[ -z "$BASE_URL" || ! "$BASE_URL" =~ ^https?:// ]]; then
  echo "--base-url must be an http(s) URL" >&2
  exit 2
fi

if [[ "$DRY_RUN" == true ]]; then
  cat <<EOF
Dry-run automated probes for $BASE_URL
- GET /healthz
- GET /readyz
- POST /api/v1/ingest/call-events without bearer must return 401

Manual certification checklist not executed by this script:
- Authenticated fake outbound must create product_call_id and engine_call_id
- Duplicate event_id must return duplicate/no-op
- Late event must not regress completed status
- SSE ticket must be one-time and tenant-scoped
- Frontend must run with VITE_ENABLE_MOCK_DATA=false

Status: automated shell probes only; not fake-outbound, replay, SSE, frontend,
or production certification.
EOF
  exit 0
fi

curl --fail --silent --show-error "$BASE_URL/healthz" >/dev/null
curl --fail --silent --show-error "$BASE_URL/readyz" >/dev/null

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
FIXTURE="$SCRIPT_DIR/../contracts/call-engine/v1/fixtures/valid/call.created.json"

status_code="$(
  curl --silent --output /dev/null --write-out '%{http_code}' \
    -X POST "$BASE_URL/api/v1/ingest/call-events" \
    -H 'Content-Type: application/json' \
    --data-binary "@$FIXTURE"
)"

if [[ "$status_code" != "401" ]]; then
  echo "Expected unauthenticated ingest to fail closed, got HTTP $status_code" >&2
  exit 1
fi

echo "Automated smoke shell probes passed. Fake outbound, replay, SSE, frontend,"
echo "and live Twilio certification still require separate evidence."
