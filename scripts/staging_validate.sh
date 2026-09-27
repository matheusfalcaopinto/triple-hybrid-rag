#!/usr/bin/env bash
set -euo pipefail

usage() {
  cat <<'USAGE'
Usage: scripts/staging_validate.sh --env-file PATH --compose PATH [--dry-run]

Validates the P0 staging inputs without using live credentials.
USAGE
}

ENV_FILE=""
COMPOSE_FILE="infrastructure/staging/docker-compose.yml"
DRY_RUN=false

while [[ $# -gt 0 ]]; do
  case "$1" in
    --env-file)
      ENV_FILE="${2:-}"
      shift 2
      ;;
    --compose)
      COMPOSE_FILE="${2:-}"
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

if [[ -z "$ENV_FILE" || ! -f "$ENV_FILE" ]]; then
  echo "--env-file must point to an existing file" >&2
  exit 2
fi

if [[ ! -f "$COMPOSE_FILE" ]]; then
  echo "--compose must point to an existing compose file" >&2
  exit 2
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VALIDATOR="${SCRIPT_DIR}/staging_env_validate.py"
if command -v python3 >/dev/null 2>&1; then
  PYTHON_BIN=python3
elif command -v python >/dev/null 2>&1; then
  PYTHON_BIN=python
else
  echo "python3 is required to validate staging env files" >&2
  exit 2
fi

"$PYTHON_BIN" "$VALIDATOR" --env-file "$ENV_FILE" --compose "$COMPOSE_FILE"

if [[ "$DRY_RUN" == true ]]; then
  echo "Dry-run OK: staging env and rendered compose are valid."
  exit 0
fi

echo "Validation OK. This does not certify live Twilio behavior."
