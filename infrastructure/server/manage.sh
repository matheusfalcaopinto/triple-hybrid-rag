#!/usr/bin/env bash
# Operate the migrated core stack, including CRM trust when configured.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ENV_FILE="${VOICE_AGENT_SERVER_ENV:-/srv/voice-agent/secrets/compose.env}"
if [[ ! -w /var/run/docker.sock ]] && id -nG "$USER" | tr ' ' '\n' | grep -qx docker; then
    printf -v command '%q ' env "VOICE_AGENT_SERVER_ENV=$ENV_FILE" bash "$HERE/manage.sh" "$@"
    exec sg docker -c "$command"
fi
args=(--env-file "$ENV_FILE" -f "$HERE/compose.yml")
if grep -q '^CRM_CA_BUNDLE_FILE=' "$ENV_FILE"; then
    args+=(-f "$HERE/crm/product.override.yml")
fi
if [[ -f "$HERE/edge.frontend.override.yml" ]]; then
    args+=(-f "$HERE/edge.frontend.override.yml")
fi
exec docker compose "${args[@]}" "$@"
