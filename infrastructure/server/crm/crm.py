#!/usr/bin/env python3
"""Operate the pinned Supabase CRM stack without exposing environment secrets."""

from __future__ import annotations

import argparse
import base64
import hashlib
import hmac
import json
import os
import re
import secrets
import subprocess
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
VENDOR = HERE / "vendor"
PROJECT = "voice-agent-crm"
APPLICATION_TABLES = (
    "organizations", "profiles", "agents", "customers", "calls", "customer_facts",
    "action_items", "call_scripts", "knowledge_base", "communication_events",
    "org_calendar_connections",
)


def verify_vendor() -> None:
    manifest = json.loads((HERE / "upstream-lock.json").read_text())
    for item in manifest["files"]:
        actual = hashlib.sha256((VENDOR / item["path"]).read_bytes()).hexdigest()
        if actual != item["sha256"]:
            raise SystemExit(f"Upstream checksum differs: {item['path']}")


def private_path(value: str) -> Path:
    path = Path(value).expanduser().resolve()
    if path.is_relative_to(REPO):
        raise SystemExit("The private environment file must be outside the repository.")
    return path


def env_values(path: Path) -> dict[str, str]:
    values = {}
    for line in path.read_text().splitlines():
        match = re.match(r"^([A-Z][A-Z0-9_]*)=(.*)$", line)
        if match:
            values[match[1]] = match[2].strip().strip('"').strip("'")
    return values


def jwt(role: str, secret: str) -> str:
    def encode(value: bytes) -> str:
        return base64.urlsafe_b64encode(value).rstrip(b"=").decode()

    now = int(time.time())
    header = encode(json.dumps({"alg": "HS256", "typ": "JWT"}).encode())
    payload = encode(json.dumps({
        "role": role, "iss": PROJECT, "iat": now, "exp": now + 10 * 365 * 86400,
    }).encode())
    message = f"{header}.{payload}"
    signature = hmac.new(secret.encode(), message.encode(), hashlib.sha256).digest()
    return f"{message}.{encode(signature)}"


def prepare(path: Path, bind_ip: str, site_url: str) -> None:
    if path.exists():
        raise SystemExit("Environment file already exists; refusing to rotate active secrets.")
    values = env_values(VENDOR / ".env.example")
    values.pop("COMPOSE_FILE", None)
    for key in (
        "POSTGRES_PASSWORD", "JWT_SECRET", "DASHBOARD_PASSWORD", "PG_META_CRYPTO_KEY",
        "LOGFLARE_PUBLIC_ACCESS_TOKEN", "LOGFLARE_PRIVATE_ACCESS_TOKEN",
        "S3_PROTOCOL_ACCESS_KEY_SECRET", "MINIO_ROOT_PASSWORD",
    ):
        values[key] = secrets.token_hex(32)
    values.update({
        "SECRET_KEY_BASE": secrets.token_hex(64),
        "REALTIME_DB_ENC_KEY": secrets.token_hex(8),
        "VAULT_ENC_KEY": secrets.token_hex(16),
        "S3_PROTOCOL_ACCESS_KEY_ID": secrets.token_hex(16),
        "ANON_KEY": jwt("anon", values["JWT_SECRET"]),
        "SERVICE_ROLE_KEY": jwt("service_role", values["JWT_SECRET"]),
        "DASHBOARD_USERNAME": "matheus",
        "CRM_BIND_IP": bind_ip,
        "SUPABASE_PUBLIC_URL": "https://crm.internal:8443",
        "API_EXTERNAL_URL": "https://crm.internal:8443/auth/v1",
        "SITE_URL": site_url,
        "POSTGRES_HOST": "db",
        "POSTGRES_DB": "postgres",
        "POSTGRES_PORT": "5432",
        "POOLER_TENANT_ID": PROJECT,
        "STUDIO_DEFAULT_ORGANIZATION": "Voice Agent",
        "STUDIO_DEFAULT_PROJECT": "CRM",
        "OPENAI_API_KEY": "",
        # Product users authenticate at the control plane, not GoTrue.
        # Enable additional Supabase login methods only with their actual provider config.
        "DISABLE_SIGNUP": "true",
        "ENABLE_EMAIL_SIGNUP": "false",
        "ENABLE_PHONE_SIGNUP": "false",
        "ENABLE_EMAIL_AUTOCONFIRM": "false",
        "ENABLE_PHONE_AUTOCONFIRM": "false",
        "ENABLE_ANONYMOUS_USERS": "false",
        "SMTP_HOST": "", "SMTP_PORT": "587", "SMTP_USER": "", "SMTP_PASS": "",
        "SMTP_ADMIN_EMAIL": "", "SMTP_SENDER_NAME": "",
        "FUNCTIONS_VERIFY_JWT": "true",
        "PGRST_DB_SCHEMAS": "public,graphql_public",
        "GLOBAL_S3_BUCKET": "voice-agent", "STORAGE_TENANT_ID": PROJECT,
        "REGION": "local", "GOOGLE_PROJECT_ID": "", "GOOGLE_PROJECT_NUMBER": "",
    })
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    previous = os.umask(0o077)
    try:
        with path.open("x") as file:
            file.write("# Generated for voice-agent-crm. Keep outside version control.\n")
            for key, value in values.items():
                if "\n" in value or "\r" in value:
                    raise SystemExit(f"Multiline value is not allowed: {key}")
                file.write(f"{key}={value}\n")
    finally:
        os.umask(previous)
    print(f"Private configuration created: {path}")


def compose(path: Path) -> list[str]:
    if not path.is_file():
        raise SystemExit("Create the private environment file with prepare first.")
    if path.stat().st_mode & 0o077:
        raise SystemExit("The private environment file must have mode 600.")
    values = env_values(path)
    if len(values.get("JWT_SECRET", "")) < 32 or not values.get("CRM_BIND_IP"):
        raise SystemExit("Incomplete private environment; refusing to use upstream defaults.")
    return [
        "docker", "compose", "--project-name", PROJECT, "--project-directory", str(VENDOR),
        "--env-file", str(path), "-f", str(VENDOR / "docker-compose.yml"),
        "-f", str(HERE / "compose.override.yml"),
    ]


def bootstrap_schema(command: list[str]) -> None:
    inputs = [REPO / "database/schema.sql"] + [
        REPO / "database/migrations" / name for name in (
            "20260107_add_calendar_connections.sql",
            "20260824_add_crm_tool_idempotency.sql",
            "20260907_fix_crm_tool_idempotency_conflict_targets.sql",
        )
    ]
    tables = ",".join(f"'{table}'" for table in APPLICATION_TABLES)
    sql = f"""BEGIN;
SELECT pg_advisory_xact_lock(804223711);
DO $$ BEGIN
  IF current_database() <> 'postgres' OR current_user <> 'postgres' THEN
    RAISE EXCEPTION 'Unexpected Supabase database or user';
  END IF;
  IF to_regclass('auth.users') IS NULL THEN
    RAISE EXCEPTION 'Supabase auth schema is missing';
  END IF;
  IF EXISTS (SELECT 1 FROM pg_tables WHERE schemaname = 'public'
      AND tablename IN ({tables})) THEN
    RAISE EXCEPTION 'CRM tables already exist: bootstrap is only for a fresh database';
  END IF;
END $$;
SET LOCAL search_path = public, extensions;
CREATE SCHEMA voice_agent_ops;
REVOKE ALL ON SCHEMA voice_agent_ops FROM PUBLIC;
CREATE TABLE voice_agent_ops.schema_migrations (
    path text PRIMARY KEY, sha256 text NOT NULL, applied_at timestamptz NOT NULL DEFAULT now()
);
"""
    for file in inputs:
        content = file.read_bytes()
        sql += content.decode() + "\n"
        sha = hashlib.sha256(content).hexdigest()
        relative = file.relative_to(REPO)
        sql += (
            "INSERT INTO voice_agent_ops.schema_migrations(path,sha256) "
            f"VALUES ('{relative}','{sha}');\n"
        )
    # Service-role access is required by the existing adapter. Keep all existing RLS.
    relations = ",".join(f"public.{table}" for table in APPLICATION_TABLES)
    sql += "GRANT USAGE ON SCHEMA public TO service_role;\n"
    sql += f"GRANT SELECT, INSERT, UPDATE, DELETE ON {relations} TO service_role;\n"
    sql += "NOTIFY pgrst, 'reload schema';\nCOMMIT;\n"
    subprocess.run(command + [
        "exec", "-T", "db", "psql", "-X", "-v", "ON_ERROR_STOP=1",
        "-U", "postgres", "-d", "postgres",
    ], input=sql, text=True, check=True)
    print("Fresh CRM schema and all three existing migrations applied atomically.")


def export_ca(command: list[str], output: Path) -> None:
    root = subprocess.check_output(command + [
        "exec", "-T", "crm-tls", "cat", "/data/caddy/pki/authorities/local/root.crt",
    ])
    if not root.startswith(b"-----BEGIN CERTIFICATE-----"):
        raise SystemExit("Caddy did not return a CA certificate.")
    system = Path("/etc/ssl/certs/ca-certificates.crt").read_bytes()
    output.mkdir(mode=0o700, parents=True, exist_ok=True)
    for name, data in (("crm-root-ca.crt", root), ("crm-ca-bundle.pem", system + b"\n" + root)):
        target = output / name
        target.write_bytes(data)
        # Public certificates must be readable by the non-root application container.
        target.chmod(0o644)
    print(f"Public CA and combined trust bundle exported to {output}; no private key exported.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--env-file", required=True)
    parser.add_argument("action", choices=(
        "prepare", "verify-vendor", "config", "pull", "up", "stop", "status", "logs",
        "bootstrap-schema", "export-ca",
    ))
    parser.add_argument("--bind-ip", default="192.168.20.125")
    parser.add_argument("--site-url", default="https://192.168.20.124")
    args = parser.parse_args()
    verify_vendor()
    path = private_path(args.env_file)
    if args.action == "verify-vendor":
        print("Pinned upstream checksums verified.")
        return
    if args.action == "prepare":
        prepare(path, args.bind_ip, args.site_url)
        return
    command = compose(path)
    if args.action == "bootstrap-schema":
        bootstrap_schema(command)
    elif args.action == "export-ca":
        export_ca(command, path.parent / "crm-tls")
    else:
        suffix = {
            "config": ["config", "--quiet"], "pull": ["pull"],
            "up": ["up", "-d", "--wait", "--wait-timeout", "240"],
            "stop": ["stop"], "status": ["ps"], "logs": ["logs", "--tail", "100"],
        }[args.action]
        subprocess.run(command + suffix, check=True)


if __name__ == "__main__":
    main()
