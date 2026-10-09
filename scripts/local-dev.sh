#!/usr/bin/env bash
# Operate the workstation setup documented in docs/development/LOCAL_ENVIRONMENT.md.
set -euo pipefail
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OPENCALL_ROOT="${OPENCALL_ROOT:-$(dirname "$REPO_ROOT")/hermes-call-engine}"
LOCAL_SETTINGS="${XDG_CONFIG_HOME:-$HOME/.config}/voice-agent-dev/environment.sh"
if [[ -f "$LOCAL_SETTINGS" ]]; then
    source "$LOCAL_SETTINGS"
fi
export PATH="$HOME/.local/bin:$PATH"
export VOICE_AGENT_PYTHON="${VOICE_AGENT_PYTHON:-$REPO_ROOT/.venv/bin/python}"
export BACKEND_PYTHON="${BACKEND_PYTHON:-$REPO_ROOT/backend/.venv/bin/python}"
export OPENCALL_ROOT
export OPENCALL_PYTHON="${OPENCALL_PYTHON:-$OPENCALL_ROOT/.venv/bin/python}"
export VOICE_AGENT_SETTINGS_ENV_FILE=__voice_agent_no_implicit_env_file__

docker_cmd() {
    if [[ -w /var/run/docker.sock ]]; then
        docker "$@"
    elif id -nG "$USER" | tr ' ' '\n' | rg -qx docker; then
        local quoted
        printf -v quoted '%q ' docker "$@"
        sg docker -c "$quoted"
    else
        echo 'Docker unavailable: complete install-system.sh and refresh group membership.' >&2
        return 1
    fi
}
compose() {
    docker_cmd compose --env-file "$REPO_ROOT/infrastructure/development/.env" \
        -f "$REPO_ROOT/infrastructure/development/compose.yml" "$@"
}
require_local_database() {
    local interpreter="$1" module="$2" port="$3" database="$4"
    "$interpreter" - "$module" "$port" "$database" <<'PY'
import importlib
import sys
from sqlalchemy.engine import make_url

module, port, database = sys.argv[1:]
settings_module = importlib.import_module(module)
settings = getattr(settings_module, "settings", None)
if settings is None:
    settings = settings_module.Settings()
url = make_url(settings.database_url)
if (url.host, url.port, url.database) != ("127.0.0.1", int(port), database):
    raise SystemExit("Refusing migration/seed: DATABASE_URL is not the dedicated local database.")
PY
}
units=(voice-agent-backend.service voice-agent-engine.service voice-agent-worker.service voice-agent-frontend.service)
case "${1:-status}" in
    up)
        compose up -d --wait
        systemctl --user start "${units[@]}"
        ;;
    down)
        systemctl --user stop "${units[@]}"
        compose stop
        ;;
    restart)
        systemctl --user stop "${units[@]}"
        compose restart
        compose up -d --wait
        systemctl --user start "${units[@]}"
        ;;
    status)
        compose ps
        systemctl --user --no-pager --full status "${units[@]}"
        ;;
    logs)
        service="${2:-backend}"
        case "$service" in
            backend|engine|worker|frontend) journalctl --user -u "voice-agent-$service.service" -n 100 -f ;;
            database) compose logs --tail=100 -f ;;
            *) echo 'Service must be backend, engine, worker, frontend or database.' >&2; exit 2 ;;
        esac
        ;;
    images)
        for image in postgres:16-alpine redis:7-alpine python:3.12-slim nginx:alpine postgrest/postgrest:v13.0.7 testcontainers/ryuk:0.8.1; do
            docker_cmd pull "$image"
        done
        while IFS= read -r image; do
            docker_cmd pull "$image"
        done < <(awk 'toupper($1) == "FROM" { print $2 } $1 == "COPY" && $2 ~ /^--from=.*@sha256:/ { sub(/^--from=/, "", $2); print $2 }' \
            "$REPO_ROOT/Dockerfile" "$REPO_ROOT/backend/Dockerfile" \
            "$REPO_ROOT/frontend/frontend-mookup/Dockerfile" | sort -u)
        ;;
    migrate)
        compose up -d --wait
        (cd "$REPO_ROOT/backend" && require_local_database "$BACKEND_PYTHON" control_plane.config 5432 control_plane && "$BACKEND_PYTHON" -m alembic upgrade head)
        (cd "$OPENCALL_ROOT" && require_local_database "$OPENCALL_PYTHON" opencall_engine.config 5433 hermes_call_engine && "$OPENCALL_PYTHON" -m alembic upgrade head)
        ;;
    seed)
        (cd "$REPO_ROOT/backend" && require_local_database "$BACKEND_PYTHON" control_plane.config 5432 control_plane && "$BACKEND_PYTHON" scripts/seed_demo.py && "$BACKEND_PYTHON" scripts/verify_demo.py)
        ;;
    verify)
        # Test Docker clients need the refreshed supplementary group as well.
        if [[ ! -w /var/run/docker.sock ]] && id -nG "$USER" | tr ' ' '\n' | rg -qx docker; then
            printf -v command '%q ' bash "$REPO_ROOT/scripts/local-dev.sh" verify "${2:-all}"
            exec sg docker -c "$command"
        fi
        # Ordinary tests use their own SQLite/fake fixtures, not the running
        # workstation services inherited through backend/.env.
        export CALL_ENGINE_MODE=fake
        export REDIS_URL=
        export POST_CALL_MODE=fake
        # OpenCall Settings also reads its working-directory .env. Test
        # instances must not dispatch events/tools into the running demo.
        export CONTROL_PLANE_INGEST_URL=
        export CONTROL_PLANE_SERVICE_TOKEN=
        export CONTROL_PLANE_TOOL_GATEWAY_BASE_URL=
        export CONTROL_PLANE_TOOL_GATEWAY_TOKEN=
        cd "$REPO_ROOT"
        exec bash scripts/verify_p0_p1.sh "${2:-all}"
        ;;
    *)
        echo 'Usage: local-dev.sh {up|down|restart|status|logs [service]|images|migrate|seed|verify [target]}' >&2
        exit 2
        ;;
esac
