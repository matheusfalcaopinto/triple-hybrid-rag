#!/usr/bin/env python3
"""Validate staging env input and rendered Docker Compose configuration.

The validator intentionally does not source the env file. Docker Compose is the
only renderer, so shell overrides and Compose interpolation are checked through
the same effective configuration that would be deployed.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Any
from urllib.parse import unquote, urlsplit

REQUIRED_KEYS = (
    "APP_ENV",
    "CONTROL_PLANE_DB_PASSWORD",
    "CALL_ENGINE_DB_PASSWORD",
    "CONTROL_PLANE_SECRET_KEY",
    "JWT_SECRET_KEY",
    "CONTROL_PLANE_IMAGE",
    "CALL_ENGINE_IMAGE",
    "FRONTEND_IMAGE",
    "CALL_ENGINE_MODE",
    "CALL_ENGINE_PUBLIC_BASE_URL",
    "CONTROL_PLANE_PUBLIC_BASE_URL",
    "CORS_ORIGINS",
    "CALL_ENGINE_SERVICE_BEARER_TOKEN",
    "RUNTIME_SERVICE_BEARER_TOKEN",
    "TOOL_GATEWAY_SERVICE_TOKEN",
    "TURN_REALM",
    "TURN_EXTERNAL_IP",
    "TURN_TLS_CERT_FILE",
    "TURN_TLS_KEY_FILE",
    "TURN_SHARED_SECRET",
    "TURN_URLS",
    "TURN_CREDENTIAL_TTL_SECONDS",
    "TURN_USERNAME_SCOPE",
    "WEBRTC_SERVER_ICE_REQUIRED",
    "POST_CALL_MODE",
    "OUTBOUND_CALLS_ENABLED",
    "EMERGENCY_KILL_SWITCH_ENABLED",
    "ABUSE_LIVE_CALL_APPROVED",
    "OPERATOR_HANDOFF_ENABLED",
    "HANDOFF_FALLBACK_MAX_ATTEMPTS",
    "HANDOFF_FALLBACK_RETRY_SECONDS",
    "HANDOFF_FALLBACK_LEASE_SECONDS",
    "HANDOFF_FALLBACK_WORKER_INTERVAL_SECONDS",
    "CRM_TOOLS_READ_ENABLED",
    "CRM_TOOLS_WRITE_ENABLED",
    "WHATSAPP_PERMISSION_REQUESTS_ENABLED",
    "CAMPAIGN_DIALER_ENABLED",
    "CAMPAIGN_LIVE_APPROVED",
    "META_WHATSAPP_CALLING_ENABLED",
    "META_GRAPH_BASE_URL",
)

OPTIONAL_KEYS = (
    "META_PHONE_NUMBER_ID",
    "META_FROM_NUMBER",
    "META_ACCESS_TOKEN",
    "META_APP_SECRET",
    "META_WEBHOOK_VERIFY_TOKEN",
)

SECRET_KEYS = (
    "CONTROL_PLANE_DB_PASSWORD",
    "CALL_ENGINE_DB_PASSWORD",
    "CONTROL_PLANE_SECRET_KEY",
    "JWT_SECRET_KEY",
    "CALL_ENGINE_SERVICE_BEARER_TOKEN",
    "RUNTIME_SERVICE_BEARER_TOKEN",
    "TOOL_GATEWAY_SERVICE_TOKEN",
    "TURN_SHARED_SECRET",
)

SECRET_ENV_NAMES = {
    "API_BEARER_TOKEN",
    "CONTROL_PLANE_SERVICE_TOKEN",
    "CONTROL_PLANE_TOOL_GATEWAY_TOKEN",
    "JWT_SECRET_KEY",
    "POSTGRES_PASSWORD",
    "RUNTIME_SERVICE_BEARER_TOKEN",
    "SECRET_KEY",
    "TOOL_GATEWAY_SERVICE_TOKEN",
    "TURN_SHARED_SECRET",
}

BOOLEAN_KEYS = (
    "ABUSE_LIVE_CALL_APPROVED",
    "CAMPAIGN_DIALER_ENABLED",
    "CAMPAIGN_LIVE_APPROVED",
    "CRM_TOOLS_READ_ENABLED",
    "CRM_TOOLS_WRITE_ENABLED",
    "EMERGENCY_KILL_SWITCH_ENABLED",
    "META_WHATSAPP_CALLING_ENABLED",
    "OPERATOR_HANDOFF_ENABLED",
    "OUTBOUND_CALLS_ENABLED",
    "WEBRTC_SERVER_ICE_REQUIRED",
    "WHATSAPP_PERMISSION_REQUESTS_ENABLED",
)

INTEGER_KEYS = (
    "HANDOFF_FALLBACK_LEASE_SECONDS",
    "HANDOFF_FALLBACK_MAX_ATTEMPTS",
    "HANDOFF_FALLBACK_RETRY_SECONDS",
    "HANDOFF_FALLBACK_WORKER_INTERVAL_SECONDS",
    "TURN_CREDENTIAL_TTL_SECONDS",
)

RENDERED_SECRET_FIELDS = (
    ("call-engine", "API_BEARER_TOKEN"),
    ("call-engine", "CONTROL_PLANE_SERVICE_TOKEN"),
    ("call-engine", "CONTROL_PLANE_TOOL_GATEWAY_TOKEN"),
    ("call-engine", "DATABASE_URL"),
    ("call-engine", "TURN_SHARED_SECRET"),
    ("call-engine-migrate", "API_BEARER_TOKEN"),
    ("call-engine-migrate", "DATABASE_URL"),
    ("control-db", "POSTGRES_PASSWORD"),
    ("control-plane", "CALL_ENGINE_SERVICE_BEARER_TOKEN"),
    ("control-plane", "DATABASE_URL"),
    ("control-plane", "JWT_SECRET_KEY"),
    ("control-plane", "RUNTIME_SERVICE_BEARER_TOKEN"),
    ("control-plane", "SECRET_KEY"),
    ("control-plane", "TOOL_GATEWAY_SERVICE_TOKEN"),
    ("control-plane", "TURN_SHARED_SECRET"),
    ("control-plane-migrate", "DATABASE_URL"),
    ("control-plane-worker", "CALL_ENGINE_SERVICE_BEARER_TOKEN"),
    ("control-plane-worker", "DATABASE_URL"),
    ("control-plane-worker", "JWT_SECRET_KEY"),
    ("control-plane-worker", "RUNTIME_SERVICE_BEARER_TOKEN"),
    ("control-plane-worker", "SECRET_KEY"),
    ("control-plane-worker", "TOOL_GATEWAY_SERVICE_TOKEN"),
    ("coturn", "TURN_SHARED_SECRET"),
    ("engine-db", "POSTGRES_PASSWORD"),
)

KEY_PATTERN = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
PLACEHOLDER_PATTERN = re.compile(
    r"(^|[^a-z0-9])("
    r"change[-_ ]?me|"
    r"changeme|"
    r"dummy|"
    r"placeholder|"
    r"replace[-_ ]?me|"
    r"replace[-_ ]?with|"
    r"set[-_ ]?me|"
    r"todo"
    r")([^a-z0-9]|$)",
    re.IGNORECASE,
)
WEAK_SECRET_PATTERN = re.compile(r"^(password|secret|token)$", re.IGNORECASE)


class ValidationError(RuntimeError):
    pass


def _strip_inline_comment(value: str) -> str:
    quote: str | None = None
    escaped = False
    for index, char in enumerate(value):
        if escaped:
            escaped = False
            continue
        if char == "\\" and quote == '"':
            escaped = True
            continue
        if quote:
            if char == quote:
                quote = None
            continue
        if char in ("'", '"'):
            quote = char
            continue
        if char == "#" and (index == 0 or value[index - 1].isspace()):
            return value[:index].rstrip()
    return value.strip()


def _unquote(value: str) -> str:
    value = _strip_inline_comment(value.strip())
    if len(value) >= 2 and value[0] == value[-1] and value[0] in ("'", '"'):
        inner = value[1:-1]
        if value[0] == '"':
            inner = (
                inner.replace(r"\n", "\n")
                .replace(r"\r", "\r")
                .replace(r"\t", "\t")
                .replace(r'\"', '"')
                .replace(r"\\", "\\")
            )
        return inner
    return value


def parse_env_file(path: Path) -> tuple[dict[str, str], set[str]]:
    values: dict[str, str] = {}
    duplicates: set[str] = set()
    for line_number, raw_line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[len("export ") :].lstrip()
        if "=" not in line:
            raise ValidationError(f"Invalid env line at {line_number}")
        key, raw_value = line.split("=", 1)
        key = key.strip()
        if not KEY_PATTERN.fullmatch(key):
            raise ValidationError(f"Invalid env key at line {line_number}")
        if key in values:
            duplicates.add(key)
        values[key] = _unquote(raw_value)
    return values, duplicates


def _is_placeholder(value: str, *, secret: bool) -> bool:
    normalized = value.strip().strip("'\"")
    if not normalized:
        return False
    if PLACEHOLDER_PATTERN.search(normalized):
        return True
    return secret and WEAK_SECRET_PATTERN.fullmatch(normalized) is not None


def _credential_value(key: str, value: str) -> str:
    if key == "DATABASE_URL":
        parsed = urlsplit(value)
        if parsed.password is None:
            return ""
        return unquote(parsed.password)
    return value.strip()


def validate_declared_env(values: dict[str, str], duplicates: set[str]) -> None:
    if duplicates:
        key = sorted(duplicates)[0]
        raise ValidationError(f"Duplicate key in env file: {key}")

    for key in REQUIRED_KEYS:
        if key not in values:
            raise ValidationError(f"Missing required key in env file: {key}")
        if values[key] == "":
            raise ValidationError(f"Required key has an empty value: {key}")

    for key in OPTIONAL_KEYS:
        if key not in values:
            raise ValidationError(f"Missing optional key declaration in env file: {key}")

    for key in SECRET_KEYS:
        value = values[key]
        if len(value) < 32:
            raise ValidationError(f"{key} must contain at least 32 characters")
        if _is_placeholder(value, secret=True):
            raise ValidationError(f"{key} contains a placeholder value")

    for key in BOOLEAN_KEYS:
        if values[key] not in {"true", "false"}:
            raise ValidationError(f"{key} must be true or false")

    for key in INTEGER_KEYS:
        if not values[key].isdigit() or int(values[key]) <= 0:
            raise ValidationError(f"{key} must be a positive integer")

    if values["APP_ENV"] != "staging":
        raise ValidationError("APP_ENV must be staging")

    if values["CALL_ENGINE_MODE"] not in {"fake", "http", "disabled"}:
        raise ValidationError("CALL_ENGINE_MODE must be fake, http, or disabled")

    if "*" in values["CORS_ORIGINS"]:
        raise ValidationError(
            "CORS_ORIGINS must list explicit origins and may not contain wildcards"
        )

    if not values["CALL_ENGINE_PUBLIC_BASE_URL"].startswith("https://"):
        raise ValidationError(
            "CALL_ENGINE_PUBLIC_BASE_URL must be https:// for server-side WebRTC in staging"
        )

    if not values["CONTROL_PLANE_PUBLIC_BASE_URL"].startswith("https://"):
        raise ValidationError("CONTROL_PLANE_PUBLIC_BASE_URL must be https:// in staging")

    if not values["TURN_URLS"].startswith(("turn:", "turns:")):
        raise ValidationError("TURN_URLS must start with turn: or turns:")

    if values["META_WHATSAPP_CALLING_ENABLED"] == "true":
        for key in OPTIONAL_KEYS:
            if not values[key]:
                raise ValidationError(f"{key} is required when META_WHATSAPP_CALLING_ENABLED=true")
            if _is_placeholder(values[key], secret=key.endswith(("TOKEN", "SECRET"))):
                raise ValidationError(f"{key} contains a placeholder value")
        if not re.fullmatch(r"\+[1-9][0-9]{7,14}", values["META_FROM_NUMBER"]):
            raise ValidationError(
                "META_FROM_NUMBER must be E.164 when Meta WhatsApp Calling is enabled"
            )


def render_compose(env_file: Path, compose_file: Path) -> dict[str, Any]:
    env_file = env_file.resolve()
    compose_file = compose_file.resolve()
    env = os.environ.copy()
    env["COMPOSE_PROGRESS"] = "quiet"
    try:
        result = subprocess.run(
            [
                "docker",
                "compose",
                "--env-file",
                str(env_file),
                "-f",
                str(compose_file),
                "config",
                "--format",
                "json",
            ],
            cwd=compose_file.parent,
            env=env,
            capture_output=True,
            text=True,
            check=False,
            timeout=30,
        )
    except FileNotFoundError as exc:
        raise ValidationError("Docker Compose executable is not available") from exc
    except OSError as exc:
        raise ValidationError("Docker Compose could not be started") from exc
    except subprocess.TimeoutExpired as exc:
        raise ValidationError("Docker Compose config rendering timed out") from exc
    if result.returncode != 0:
        raise ValidationError("Docker Compose could not render the staging config")
    try:
        rendered = json.loads(result.stdout)
    except json.JSONDecodeError as exc:
        raise ValidationError("Docker Compose returned invalid JSON config") from exc
    if not isinstance(rendered, dict):
        raise ValidationError("Docker Compose returned an invalid config shape")
    return rendered


def _service_env(rendered: dict[str, Any], service_name: str) -> dict[str, str]:
    services = rendered.get("services")
    if not isinstance(services, dict) or service_name not in services:
        raise ValidationError(f"Rendered Compose config is missing service: {service_name}")
    environment = services[service_name].get("environment")
    if not isinstance(environment, dict):
        raise ValidationError(f"Rendered Compose service is missing environment: {service_name}")
    return {str(key): str(value) for key, value in environment.items()}


def validate_rendered_compose(rendered: dict[str, Any]) -> None:
    service_envs = {
        "call-engine": _service_env(rendered, "call-engine"),
        "call-engine-migrate": _service_env(rendered, "call-engine-migrate"),
        "control-db": _service_env(rendered, "control-db"),
        "control-plane": _service_env(rendered, "control-plane"),
        "control-plane-worker": _service_env(rendered, "control-plane-worker"),
        "control-plane-migrate": _service_env(rendered, "control-plane-migrate"),
        "coturn": _service_env(rendered, "coturn"),
        "engine-db": _service_env(rendered, "engine-db"),
    }

    for service_name, environment in service_envs.items():
        for key, value in environment.items():
            if not value:
                continue
            secret = key in SECRET_ENV_NAMES or key.endswith(("_TOKEN", "_SECRET", "_PASSWORD"))
            if _is_placeholder(value, secret=secret):
                raise ValidationError(f"{service_name}.{key} contains a placeholder value")

    for service_name, key in RENDERED_SECRET_FIELDS:
        environment = service_envs[service_name]
        if key not in environment:
            raise ValidationError(f"{service_name}.{key} is missing from rendered Compose config")
        credential = _credential_value(key, environment[key])
        if not credential:
            raise ValidationError(f"{service_name}.{key} has an empty value")
        if len(credential) < 32:
            raise ValidationError(f"{service_name}.{key} must contain at least 32 characters")
        if _is_placeholder(credential, secret=True):
            raise ValidationError(f"{service_name}.{key} contains a placeholder value")

    for service_name in ("call-engine", "control-plane", "control-plane-worker"):
        environment = service_envs[service_name]
        if environment.get("APP_ENV") != "staging":
            raise ValidationError(f"{service_name}.APP_ENV must be staging")
        for key in BOOLEAN_KEYS:
            if key in environment and environment[key] not in {"true", "false"}:
                raise ValidationError(f"{service_name}.{key} must be true or false")
        for key in INTEGER_KEYS:
            if key in environment and (
                not environment[key].isdigit() or int(environment[key]) <= 0
            ):
                raise ValidationError(f"{service_name}.{key} must be a positive integer")
        if "*" in environment.get("CORS_ORIGINS", ""):
            raise ValidationError(f"{service_name}.CORS_ORIGINS may not contain wildcards")
        if "PUBLIC_BASE_URL" in environment and not environment["PUBLIC_BASE_URL"].startswith(
            "https://"
        ):
            raise ValidationError(f"{service_name}.PUBLIC_BASE_URL must be https:// in staging")
        if "CONTROL_PLANE_PUBLIC_BASE_URL" in environment and not environment[
            "CONTROL_PLANE_PUBLIC_BASE_URL"
        ].startswith("https://"):
            raise ValidationError(
                f"{service_name}.CONTROL_PLANE_PUBLIC_BASE_URL must be https:// in staging"
            )
        if "TURN_URLS" in environment and not environment["TURN_URLS"].startswith(
            ("turn:", "turns:")
        ):
            raise ValidationError(f"{service_name}.TURN_URLS must start with turn: or turns:")

    if service_envs["control-plane"].get("CALL_ENGINE_MODE") not in {"fake", "http", "disabled"}:
        raise ValidationError("control-plane.CALL_ENGINE_MODE must be fake, http, or disabled")

    meta_enabled = service_envs["call-engine"].get("META_WHATSAPP_CALLING_ENABLED") == "true"
    if meta_enabled:
        for key in OPTIONAL_KEYS:
            value = service_envs["call-engine"].get(key, "")
            if not value:
                raise ValidationError(
                    f"call-engine.{key} is required when Meta WhatsApp Calling is enabled"
                )
            if _is_placeholder(value, secret=key.endswith(("TOKEN", "SECRET"))):
                raise ValidationError(f"call-engine.{key} contains a placeholder value")
        if not re.fullmatch(r"\+[1-9][0-9]{7,14}", service_envs["call-engine"]["META_FROM_NUMBER"]):
            raise ValidationError(
                "call-engine.META_FROM_NUMBER must be E.164 when Meta WhatsApp Calling is enabled"
            )


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Validate staging env and rendered Compose config."
    )
    parser.add_argument("--env-file", required=True, type=Path)
    parser.add_argument("--compose", required=True, type=Path)
    args = parser.parse_args()

    if not args.env_file.is_file():
        print("--env-file must point to an existing file", file=sys.stderr)
        return 2
    if not args.compose.is_file():
        print("--compose must point to an existing compose file", file=sys.stderr)
        return 2

    try:
        values, duplicates = parse_env_file(args.env_file)
        validate_declared_env(values, duplicates)
        rendered = render_compose(args.env_file, args.compose)
        validate_rendered_compose(rendered)
    except ValidationError as exc:
        print(str(exc), file=sys.stderr)
        return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
