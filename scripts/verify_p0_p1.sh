#!/usr/bin/env bash

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VOICE_AGENT_PYTHON="${VOICE_AGENT_PYTHON:-${REPO_ROOT}/.venv/bin/python}"
BACKEND_PYTHON="${BACKEND_PYTHON:-${REPO_ROOT}/backend/.venv/bin/python}"
OPENCALL_ROOT="${OPENCALL_ROOT:-$(cd "${REPO_ROOT}/.." && pwd)/hermes-call-engine}"
OPENCALL_PYTHON="${OPENCALL_PYTHON:-${OPENCALL_ROOT}/.venv/bin/python}"
FRONTEND_ROOT="${REPO_ROOT}/frontend/frontend-mookup"

require_executable() {
    local executable="$1"
    local guidance="$2"

    if [[ "${executable}" == */* ]]; then
        if [[ ! -x "${executable}" ]]; then
            echo "Missing executable: ${executable}" >&2
            echo "${guidance}" >&2
            exit 2
        fi
        return
    fi

    if ! command -v "${executable}" >/dev/null 2>&1; then
        echo "Missing executable: ${executable}" >&2
        echo "${guidance}" >&2
        exit 2
    fi
}

run_root() {
    require_executable "${VOICE_AGENT_PYTHON}" \
        "Set VOICE_AGENT_PYTHON to the Python environment installed with the root project."
    (
        cd "${REPO_ROOT}"
        PYTHONPATH=src "${VOICE_AGENT_PYTHON}" -m pytest tests/ -q
        PYTHONPATH=src "${VOICE_AGENT_PYTHON}" -m tool_tests.tool_validator
        sha256sum -c contracts/call-engine/v1/manifest.sha256
        sha256sum -c contracts/call-engine/v2/manifest.sha256
        git diff --check
    )
}

run_release_inputs() {
    require_executable "${VOICE_AGENT_PYTHON}" \
        "Set VOICE_AGENT_PYTHON to the Python environment installed with the root project."
    (
        cd "${REPO_ROOT}"
        "${VOICE_AGENT_PYTHON}" scripts/release_inputs.py
    )
}

run_backend() {
    require_executable "${BACKEND_PYTHON}" \
        "Set BACKEND_PYTHON to the Python environment installed with backend dev dependencies."
    (
        cd "${REPO_ROOT}/backend"
        PYTHONPATH=src "${BACKEND_PYTHON}" -m pytest -q
    )
}

run_static() {
    require_executable "${VOICE_AGENT_PYTHON}" \
        "Set VOICE_AGENT_PYTHON to the Python environment installed with root dev dependencies."
    require_executable "${BACKEND_PYTHON}" \
        "Set BACKEND_PYTHON to the Python environment installed with backend dev dependencies."
    local failed=0
    (
        cd "${REPO_ROOT}"
        "${VOICE_AGENT_PYTHON}" -m ruff check src tests tool_tests scripts
    ) || failed=1
    (
        cd "${REPO_ROOT}"
        "${VOICE_AGENT_PYTHON}" -m mypy src scripts tool_tests
    ) || failed=1
    (
        cd "${REPO_ROOT}/backend"
        "${BACKEND_PYTHON}" -m ruff check .
    ) || failed=1
    (
        cd "${REPO_ROOT}/backend"
        "${BACKEND_PYTHON}" -m mypy src
    ) || failed=1
    return "${failed}"
}

run_integration() {
    require_executable "docker" "Start Docker to verify PostgreSQL, Redis events and nginx upgrades."
    require_executable "${VOICE_AGENT_PYTHON}" \
        "Set VOICE_AGENT_PYTHON to the Python environment installed with root dev dependencies."
    require_executable "${BACKEND_PYTHON}" \
        "Set BACKEND_PYTHON to the Python environment installed with backend dev dependencies."
    docker info >/dev/null
    (
        cd "${REPO_ROOT}"
        RUN_FRONTEND_PROXY_INTEGRATION=1 "${VOICE_AGENT_PYTHON}" -m pytest \
            tests/test_frontend_proxy_integration.py -q
        RUN_PRODUCT_ENGINE_INTEGRATION=1 OPENCALL_ROOT="${OPENCALL_ROOT}" \
            OPENCALL_PYTHON="${OPENCALL_PYTHON}" BACKEND_PYTHON="${BACKEND_PYTHON}" \
            "${VOICE_AGENT_PYTHON}" -m pytest tests/test_product_engine_integration.py \
            tests/test_product_engine_cleanup.py -q
    )
    (
        cd "${REPO_ROOT}/backend"
        RUN_POSTGRES_MIGRATION_INTEGRATION=1 "${BACKEND_PYTHON}" -m pytest \
            tests/test_migrations.py tests/test_postgres_cleanup.py \
            tests/test_campaign_postgres.py \
            tests/test_campaign_enrollment_postgres.py \
            tests/test_agent_versions_postgres.py tests/test_outbound_reconciliation_postgres.py \
            tests/test_session_transactions_postgres.py tests/test_tool_gateway_postgres.py \
            tests/test_agent_simulations_postgres.py \
            tests/test_crm_write_uncertainty.py tests/test_crm_destination_idempotency.py \
            tests/test_crm_postgrest_integration.py \
            tests/test_handoff_fallback_durability.py \
            tests/test_handoff_claim_durability.py \
            tests/test_handoff_media_authorization.py \
            tests/test_simulation_voice_authorization.py \
            tests/test_call_policy_ownership_postgres.py \
            tests/test_handoff_idempotency_postgres.py \
            tests/test_account_postgres.py \
            tests/test_reports_postgres.py -q
        RUN_REDIS_BROKER_INTEGRATION=1 "${BACKEND_PYTHON}" -m pytest \
            tests/test_events.py tests/test_api_keys.py tests/test_login_security.py -q
    )
}

run_release_images() {
    require_executable "${VOICE_AGENT_PYTHON}" \
        "Set VOICE_AGENT_PYTHON to the Python environment installed with root dev dependencies."
    require_executable "docker" "Start Docker to verify release container images."
    docker info >/dev/null
    (
        cd "${REPO_ROOT}"
        RUN_RELEASE_IMAGE_INTEGRATION=1 "${VOICE_AGENT_PYTHON}" -m pytest \
            tests/test_release_images.py -q
    )
}

run_frontend() {
    require_executable "npm" "Install Node.js/npm before verifying the active frontend."
    (
        cd "${FRONTEND_ROOT}"
        npm test
        npm exec tsc -- --noEmit
        npm run build
    )
}

run_opencall() {
    if [[ ! -d "${OPENCALL_ROOT}" ]]; then
        echo "OpenCall checkout not found: ${OPENCALL_ROOT}" >&2
        echo "Set OPENCALL_ROOT to the OpenCall repository." >&2
        exit 2
    fi
    require_executable "${OPENCALL_PYTHON}" \
        "Set OPENCALL_PYTHON to the Python environment installed with OpenCall dev dependencies."
    (
        cd "${OPENCALL_ROOT}"
        "${OPENCALL_PYTHON}" -m pytest -q
        git diff --check
    )
}

usage() {
    echo "Usage: $0 {release-inputs|root|backend|frontend|static|integration|release-images|opencall|all}" >&2
}

target="${1:-all}"
case "${target}" in
    release-inputs)
        run_release_inputs
        ;;
    root)
        run_root
        ;;
    backend)
        run_backend
        ;;
    frontend)
        run_frontend
        ;;
    static)
        run_static
        ;;
    integration)
        run_integration
        ;;
    release-images)
        run_release_images
        ;;
    opencall)
        run_opencall
        ;;
    all)
        run_release_inputs
        run_root
        run_backend
        run_frontend
        run_opencall
        run_static
        run_integration
        run_release_images
        ;;
    *)
        usage
        exit 2
        ;;
esac
