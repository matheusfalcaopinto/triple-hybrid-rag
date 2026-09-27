import os
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory
from textwrap import dedent

ROOT = Path(__file__).resolve().parents[1]
STAGING = ROOT / "infrastructure" / "staging"
FRONTEND = ROOT / "frontend" / "frontend-mookup"


def _valid_staging_env() -> dict[str, str]:
    values = {
        line.split("=", 1)[0]: line.split("=", 1)[1]
        for line in (STAGING / ".env.staging.example").read_text(encoding="utf-8").splitlines()
        if line and not line.startswith("#") and "=" in line
    }
    values.update(
        {
            "CONTROL_PLANE_DB_PASSWORD": "control-plane-db-password-0123456789",
            "CALL_ENGINE_DB_PASSWORD": "call-engine-db-password-012345678901",
            "CONTROL_PLANE_SECRET_KEY": "control-plane-secret-key-0123456789",
            "JWT_SECRET_KEY": "jwt-secret-key-012345678901234567",
            "CALL_ENGINE_SERVICE_BEARER_TOKEN": "call-engine-service-token-0123456789",
            "RUNTIME_SERVICE_BEARER_TOKEN": "runtime-service-token-012345678901",
            "TOOL_GATEWAY_SERVICE_TOKEN": "tool-gateway-service-token-0123456789",
            "TURN_SHARED_SECRET": "turn-shared-secret-01234567890123",
        }
    )
    return values


def _write_stub_docker(bin_dir: Path) -> None:
    docker = bin_dir / "docker"
    docker.write_text(
        dedent(
            """\
            #!/usr/bin/env python3
            import json
            import os
            import sys
            from pathlib import Path

            args = sys.argv[1:]
            if not args or args[0] != "compose":
                sys.exit(2)
            env_file = Path(args[args.index("--env-file") + 1])
            values = {}
            for raw in env_file.read_text(encoding="utf-8").splitlines():
                line = raw.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                key, value = line.split("=", 1)
                values[key] = value.strip().strip("'\\\"")
            for key in tuple(values):
                if key in os.environ:
                    values[key] = os.environ[key]
            control_db_url = (
                "postgresql+asyncpg://control_plane:"
                f"{values.get('CONTROL_PLANE_DB_PASSWORD', '')}"
                "@control-db:5432/control_plane"
            )
            engine_db_url = (
                "postgresql+asyncpg://opencall:"
                f"{values.get('CALL_ENGINE_DB_PASSWORD', '')}"
                "@engine-db:5432/opencall"
            )
            rendered = {
                "services": {
                    "control-db": {
                        "environment": {
                            "POSTGRES_PASSWORD": values.get("CONTROL_PLANE_DB_PASSWORD", "")
                        }
                    },
                    "engine-db": {
                        "environment": {
                            "POSTGRES_PASSWORD": values.get("CALL_ENGINE_DB_PASSWORD", "")
                        }
                    },
                    "coturn": {
                        "environment": {
                            "TURN_SHARED_SECRET": values.get("TURN_SHARED_SECRET", ""),
                            "TURN_REALM": values.get("TURN_REALM", ""),
                            "TURN_EXTERNAL_IP": values.get("TURN_EXTERNAL_IP", ""),
                        }
                    },
                    "call-engine-migrate": {
                        "environment": {
                            "APP_ENV": "staging",
                            "DATABASE_URL": engine_db_url,
                            "API_BEARER_TOKEN": values.get(
                                "CALL_ENGINE_SERVICE_BEARER_TOKEN", ""
                            ),
                        }
                    },
                    "control-plane-migrate": {
                        "environment": {
                            "APP_ENV": "staging",
                            "DATABASE_URL": control_db_url,
                        }
                    },
                    "call-engine": {
                        "environment": {
                            "APP_ENV": "staging",
                            "API_BEARER_TOKEN": values.get(
                                "CALL_ENGINE_SERVICE_BEARER_TOKEN", ""
                            ),
                            "CONTROL_PLANE_SERVICE_TOKEN": values.get(
                                "CALL_ENGINE_SERVICE_BEARER_TOKEN", ""
                            ),
                            "CONTROL_PLANE_TOOL_GATEWAY_TOKEN": values.get(
                                "TOOL_GATEWAY_SERVICE_TOKEN", ""
                            ),
                            "DATABASE_PASSWORD": values.get(
                                "CALL_ENGINE_DB_PASSWORD", ""
                            ),
                            "DATABASE_URL": engine_db_url,
                            "PUBLIC_BASE_URL": values.get(
                                "CALL_ENGINE_PUBLIC_BASE_URL", ""
                            ),
                            "TURN_URLS": values.get("TURN_URLS", ""),
                            "TURN_SHARED_SECRET": values.get("TURN_SHARED_SECRET", ""),
                            "TURN_CREDENTIAL_TTL_SECONDS": values.get(
                                "TURN_CREDENTIAL_TTL_SECONDS", ""
                            ),
                            "WEBRTC_SERVER_ICE_REQUIRED": values.get(
                                "WEBRTC_SERVER_ICE_REQUIRED", ""
                            ),
                            "OUTBOUND_CALLS_ENABLED": values.get(
                                "OUTBOUND_CALLS_ENABLED", ""
                            ),
                            "EMERGENCY_KILL_SWITCH_ENABLED": values.get(
                                "EMERGENCY_KILL_SWITCH_ENABLED", ""
                            ),
                            "ABUSE_LIVE_CALL_APPROVED": values.get(
                                "ABUSE_LIVE_CALL_APPROVED", ""
                            ),
                            "META_WHATSAPP_CALLING_ENABLED": values.get(
                                "META_WHATSAPP_CALLING_ENABLED", ""
                            ),
                            "META_PHONE_NUMBER_ID": values.get(
                                "META_PHONE_NUMBER_ID", ""
                            ),
                            "META_FROM_NUMBER": values.get("META_FROM_NUMBER", ""),
                            "META_ACCESS_TOKEN": values.get("META_ACCESS_TOKEN", ""),
                            "META_APP_SECRET": values.get("META_APP_SECRET", ""),
                            "META_WEBHOOK_VERIFY_TOKEN": values.get(
                                "META_WEBHOOK_VERIFY_TOKEN", ""
                            ),
                            "META_GRAPH_BASE_URL": values.get(
                                "META_GRAPH_BASE_URL", ""
                            ),
                        }
                    },
                    "control-plane": {
                        "environment": {
                            "APP_ENV": "staging",
                            "SECRET_KEY": values.get(
                                "CONTROL_PLANE_SECRET_KEY", ""
                            ),
                            "JWT_SECRET_KEY": values.get("JWT_SECRET_KEY", ""),
                            "CALL_ENGINE_MODE": values.get("CALL_ENGINE_MODE", ""),
                            "CALL_ENGINE_SERVICE_BEARER_TOKEN": values.get(
                                "CALL_ENGINE_SERVICE_BEARER_TOKEN", ""
                            ),
                            "RUNTIME_SERVICE_BEARER_TOKEN": values.get(
                                "RUNTIME_SERVICE_BEARER_TOKEN", ""
                            ),
                            "TOOL_GATEWAY_SERVICE_TOKEN": values.get(
                                "TOOL_GATEWAY_SERVICE_TOKEN", ""
                            ),
                            "CRM_TOOLS_READ_ENABLED": values.get(
                                "CRM_TOOLS_READ_ENABLED", ""
                            ),
                            "CRM_TOOLS_WRITE_ENABLED": values.get(
                                "CRM_TOOLS_WRITE_ENABLED", ""
                            ),
                            "POST_CALL_MODE": values.get("POST_CALL_MODE", ""),
                            "CONTROL_PLANE_PUBLIC_BASE_URL": values.get(
                                "CONTROL_PLANE_PUBLIC_BASE_URL", ""
                            ),
                            "CORS_ORIGINS": values.get("CORS_ORIGINS", ""),
                            "OPERATOR_HANDOFF_ENABLED": values.get(
                                "OPERATOR_HANDOFF_ENABLED", ""
                            ),
                            "HANDOFF_FALLBACK_MAX_ATTEMPTS": values.get(
                                "HANDOFF_FALLBACK_MAX_ATTEMPTS", ""
                            ),
                            "HANDOFF_FALLBACK_RETRY_SECONDS": values.get(
                                "HANDOFF_FALLBACK_RETRY_SECONDS", ""
                            ),
                            "HANDOFF_FALLBACK_LEASE_SECONDS": values.get(
                                "HANDOFF_FALLBACK_LEASE_SECONDS", ""
                            ),
                            "TURN_URLS": values.get("TURN_URLS", ""),
                            "TURN_SHARED_SECRET": values.get("TURN_SHARED_SECRET", ""),
                            "TURN_CREDENTIAL_TTL_SECONDS": values.get(
                                "TURN_CREDENTIAL_TTL_SECONDS", ""
                            ),
                            "WHATSAPP_PERMISSION_REQUESTS_ENABLED": values.get(
                                "WHATSAPP_PERMISSION_REQUESTS_ENABLED", ""
                            ),
                            "CAMPAIGN_DIALER_ENABLED": values.get(
                                "CAMPAIGN_DIALER_ENABLED", ""
                            ),
                            "CAMPAIGN_LIVE_APPROVED": values.get(
                                "CAMPAIGN_LIVE_APPROVED", ""
                            ),
                            "DATABASE_PASSWORD": values.get(
                                "CONTROL_PLANE_DB_PASSWORD", ""
                            ),
                            "DATABASE_URL": control_db_url,
                        }
                    },
                    "control-plane-worker": {
                        "environment": {
                            "APP_ENV": "staging",
                            "SECRET_KEY": values.get(
                                "CONTROL_PLANE_SECRET_KEY", ""
                            ),
                            "JWT_SECRET_KEY": values.get("JWT_SECRET_KEY", ""),
                            "CALL_ENGINE_MODE": values.get("CALL_ENGINE_MODE", ""),
                            "CALL_ENGINE_SERVICE_BEARER_TOKEN": values.get(
                                "CALL_ENGINE_SERVICE_BEARER_TOKEN", ""
                            ),
                            "RUNTIME_SERVICE_BEARER_TOKEN": values.get(
                                "RUNTIME_SERVICE_BEARER_TOKEN", ""
                            ),
                            "TOOL_GATEWAY_SERVICE_TOKEN": values.get(
                                "TOOL_GATEWAY_SERVICE_TOKEN", ""
                            ),
                            "CRM_TOOLS_READ_ENABLED": values.get(
                                "CRM_TOOLS_READ_ENABLED", ""
                            ),
                            "CRM_TOOLS_WRITE_ENABLED": values.get(
                                "CRM_TOOLS_WRITE_ENABLED", ""
                            ),
                            "POST_CALL_MODE": values.get("POST_CALL_MODE", ""),
                            "CORS_ORIGINS": values.get("CORS_ORIGINS", ""),
                            "CAMPAIGN_DIALER_ENABLED": values.get(
                                "CAMPAIGN_DIALER_ENABLED", ""
                            ),
                            "CAMPAIGN_LIVE_APPROVED": values.get(
                                "CAMPAIGN_LIVE_APPROVED", ""
                            ),
                            "HANDOFF_FALLBACK_MAX_ATTEMPTS": values.get(
                                "HANDOFF_FALLBACK_MAX_ATTEMPTS", ""
                            ),
                            "HANDOFF_FALLBACK_RETRY_SECONDS": values.get(
                                "HANDOFF_FALLBACK_RETRY_SECONDS", ""
                            ),
                            "HANDOFF_FALLBACK_LEASE_SECONDS": values.get(
                                "HANDOFF_FALLBACK_LEASE_SECONDS", ""
                            ),
                            "HANDOFF_FALLBACK_WORKER_INTERVAL_SECONDS": values.get(
                                "HANDOFF_FALLBACK_WORKER_INTERVAL_SECONDS", ""
                            ),
                            "DATABASE_PASSWORD": values.get(
                                "CONTROL_PLANE_DB_PASSWORD", ""
                            ),
                            "DATABASE_URL": control_db_url,
                        }
                    },
                }
            }
            print(json.dumps(rendered))
            """
        ),
        encoding="utf-8",
    )
    docker.chmod(0o755)


def _run_staging_validator(
    env_lines: list[str],
    extra_env: dict[str, str] | None = None,
    *,
    stub_compose: bool = True,
) -> subprocess.CompletedProcess[str]:
    with TemporaryDirectory() as tmpdir:
        tmp_path = Path(tmpdir)
        env_file = tmp_path / ".env.staging"
        env_file.write_text("\n".join(env_lines) + "\n", encoding="utf-8")
        env = {
            "PATH": os.environ["PATH"],
            "PYTHONDONTWRITEBYTECODE": "1",
        }
        if stub_compose:
            bin_dir = tmp_path / "bin"
            bin_dir.mkdir()
            _write_stub_docker(bin_dir)
            env["PATH"] = f"{bin_dir}:{env['PATH']}"
        if extra_env:
            env.update(extra_env)
        return subprocess.run(
            [
                "bash",
                str(ROOT / "scripts" / "staging_validate.sh"),
                "--env-file",
                str(env_file),
                "--compose",
                "infrastructure/staging/docker-compose.yml",
                "--dry-run",
            ],
            cwd=ROOT,
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )


def _env_lines(values: dict[str, str]) -> list[str]:
    return [f"{key}={value}" for key, value in values.items()]


def test_staging_declares_pinned_coturn_with_ephemeral_auth() -> None:
    compose = (STAGING / "docker-compose.yml").read_text(encoding="utf-8")
    turn_config = (STAGING / "coturn.conf").read_text(encoding="utf-8")

    assert "coturn/coturn:4.17.2-r0-alpine" in compose
    assert "TURN_SHARED_SECRET:?" in compose
    assert "TURN_EXTERNAL_IP:?" in compose
    assert "49160-49200:49160-49200/udp" in compose
    assert "TURN_SHARED_SECRET: ${TURN_SHARED_SECRET" in compose
    assert "WEBRTC_SERVER_ICE_REQUIRED: ${WEBRTC_SERVER_ICE_REQUIRED:-true}" in compose
    assert "use-auth-secret" in turn_config
    assert "no-cli" in turn_config
    assert "cert=/etc/coturn/certs/tls.crt" in turn_config


def test_staging_example_defaults_live_capabilities_off() -> None:
    env_example = (STAGING / ".env.staging.example").read_text(encoding="utf-8")

    expected_safe_defaults = {
        "APP_ENV": "staging",
        "CALL_ENGINE_MODE": "fake",
        "OUTBOUND_CALLS_ENABLED": "false",
        "EMERGENCY_KILL_SWITCH_ENABLED": "true",
        "ABUSE_LIVE_CALL_APPROVED": "false",
        "OPERATOR_HANDOFF_ENABLED": "false",
        "CRM_TOOLS_WRITE_ENABLED": "false",
        "WHATSAPP_PERMISSION_REQUESTS_ENABLED": "false",
        "CAMPAIGN_DIALER_ENABLED": "false",
        "CAMPAIGN_LIVE_APPROVED": "false",
        "META_WHATSAPP_CALLING_ENABLED": "false",
        "WEBRTC_SERVER_ICE_REQUIRED": "true",
    }
    values = {
        line.split("=", 1)[0]: line.split("=", 1)[1]
        for line in env_example.splitlines()
        if line and not line.startswith("#") and "=" in line
    }

    for key, expected in expected_safe_defaults.items():
        assert values.get(key) == expected


def test_staging_validator_requires_new_security_gates() -> None:
    validator = (ROOT / "scripts" / "staging_env_validate.py").read_text(encoding="utf-8")

    for required_key in (
        "TOOL_GATEWAY_SERVICE_TOKEN",
        "TURN_SHARED_SECRET",
        "TURN_TLS_CERT_FILE",
        "OPERATOR_HANDOFF_ENABLED",
        "WHATSAPP_PERMISSION_REQUESTS_ENABLED",
        "CAMPAIGN_LIVE_APPROVED",
        "HANDOFF_FALLBACK_WORKER_INTERVAL_SECONDS",
        "META_WHATSAPP_CALLING_ENABLED",
        "WEBRTC_SERVER_ICE_REQUIRED",
    ):
        assert required_key in validator


def test_staging_validator_rejects_example_placeholders_without_leaking_values() -> None:
    result = _run_staging_validator(
        (STAGING / ".env.staging.example").read_text(encoding="utf-8").splitlines()
    )

    assert result.returncode == 1
    combined_output = f"{result.stdout}\n{result.stderr}"
    assert "placeholder" in combined_output.lower()
    assert "replace-with-random-control-plane-db-password" not in combined_output


def test_staging_validator_accepts_rendered_non_placeholder_dry_run_env() -> None:
    result = _run_staging_validator(_env_lines(_valid_staging_env()))

    assert result.returncode == 0, result.stderr
    assert "Dry-run OK" in result.stdout


def test_staging_validator_rejects_quoted_placeholder_secret() -> None:
    values = _valid_staging_env()
    values["JWT_SECRET_KEY"] = '"replace-with-32-plus-character-jwt-secret"'

    result = _run_staging_validator(_env_lines(values))

    assert result.returncode == 1
    combined_output = f"{result.stdout}\n{result.stderr}"
    assert "placeholder" in combined_output.lower()
    assert "replace-with-32-plus-character-jwt-secret" not in combined_output


def test_staging_validator_rejects_duplicate_required_keys() -> None:
    values = _valid_staging_env()
    env_lines = _env_lines(values)
    env_lines.append("JWT_SECRET_KEY=another-valid-secret-value-012345")

    result = _run_staging_validator(env_lines)

    assert result.returncode == 1
    assert "Duplicate key in env file: JWT_SECRET_KEY" in result.stderr


def test_staging_validator_rejects_shell_override_placeholder_in_rendered_compose() -> None:
    result = _run_staging_validator(
        _env_lines(_valid_staging_env()),
        extra_env={"JWT_SECRET_KEY": "replace-with-32-plus-character-jwt-secret"},
    )

    assert result.returncode == 1
    combined_output = f"{result.stdout}\n{result.stderr}"
    assert "placeholder" in combined_output.lower()
    assert "replace-with-32-plus-character-jwt-secret" not in combined_output


def test_staging_validator_rejects_shell_override_short_rendered_secret() -> None:
    result = _run_staging_validator(
        _env_lines(_valid_staging_env()),
        extra_env={"JWT_SECRET_KEY": "x"},
    )

    assert result.returncode == 1
    assert "control-plane.JWT_SECRET_KEY must contain at least 32 characters" in result.stderr
    assert "x" not in result.stderr


def test_staging_validator_rejects_shell_override_whitespace_rendered_secret() -> None:
    result = _run_staging_validator(
        _env_lines(_valid_staging_env()),
        extra_env={"CALL_ENGINE_SERVICE_BEARER_TOKEN": "   "},
    )

    assert result.returncode == 1
    assert "call-engine.API_BEARER_TOKEN has an empty value" in result.stderr


def test_staging_smoke_dry_run_names_automated_scope_without_overclaiming() -> None:
    result = subprocess.run(
        [
            "bash",
            str(ROOT / "scripts" / "smoke_p0_staging.sh"),
            "--base-url",
            "https://control-plane.staging.example",
            "--dry-run",
        ],
        capture_output=True,
        text=True,
        check=True,
    )

    assert "Dry-run automated probes" in result.stdout
    assert "GET /healthz" in result.stdout
    assert "GET /readyz" in result.stdout
    assert "without bearer must return 401" in result.stdout
    assert "Manual certification checklist not executed by this script" in result.stdout
    assert "Authenticated fake outbound must create product_call_id" in result.stdout
    assert "Duplicate event_id must return duplicate/no-op" in result.stdout
    assert "SSE ticket must be one-time and tenant-scoped" in result.stdout
    assert "automated shell probes only" in result.stdout
    assert "Dry-run smoke plan" not in result.stdout
    assert "Status: code-complete, not production-certified." not in result.stdout


def test_staging_wires_shared_api_key_rate_limit_and_worker_fallback_dependencies() -> None:
    compose = (STAGING / "docker-compose.yml").read_text(encoding="utf-8")

    assert "redis:7.4-alpine" in compose
    assert compose.count("REDIS_URL: redis://redis:6379/0") == 2
    assert compose.count("CRM_TOOLS_WRITE_ENABLED: ${CRM_TOOLS_WRITE_ENABLED:-false}") == 2
    assert "HANDOFF_FALLBACK_WORKER_INTERVAL_SECONDS" in compose
    assert "META_ACCESS_TOKEN: ${META_ACCESS_TOKEN:-}" in compose


def test_staging_trusts_only_frontend_proxy_for_forwarded_login_source_ips() -> None:
    compose = (STAGING / "docker-compose.yml").read_text(encoding="utf-8")

    assert "FORWARDED_ALLOW_IPS: 172.30.10.10" in compose
    assert "CONTROL_PLANE_TRUSTED_PROXY_IPS" not in compose
    assert "FORWARDED_ALLOW_IPS: '*'" not in compose
    assert "FORWARDED_ALLOW_IPS: 172.30.10.0/24" not in compose
    assert "control-plane-edge:" in compose
    assert "ipv4_address: 172.30.10.10" in compose


def test_frontend_nginx_preserves_api_websocket_upgrades() -> None:
    nginx = (FRONTEND / "nginx.conf").read_text(encoding="utf-8")

    assert "map $http_upgrade $connection_upgrade" in nginx
    assert "default upgrade;" in nginx
    assert "'' close;" in nginx
    assert "proxy_http_version 1.1;" in nginx
    assert "proxy_set_header Upgrade $http_upgrade;" in nginx
    assert "proxy_set_header Connection $connection_upgrade;" in nginx
