#!/usr/bin/env python3
"""
Setup Ngrok for Local Development

This script automates the setup of ngrok for the Voice Agent.
It performs the following:
1. Ensures ngrok is running (starts it if pyngrok is installed, or finds existing).
2. Detects the public HTTPS URL of the tunnel.
3. Updates the selected env file with:
    - APP_PUBLIC_DOMAIN (for Twilio WebSockets)
    - WHATSAPP_MEDIA_BASE_URL (for media storage)
    - COMMUNICATION_WEBHOOK_BASE (legacy/compatibility)
4. Updates the Twilio Phone Number's Voice URL to point to this tunnel.

Usage:
    python scripts/setup_ngrok.py --port 5050 \
        --twilio-env ../hermes-call-engine/.env
"""

from __future__ import annotations

import argparse
import base64
import json
import os
import re
import sys
import time
import urllib.request
from pathlib import Path
from typing import Optional
from urllib.parse import urlparse

import requests
from manual_call_config import (
    ManualCallConfigError,
    apply_demo_safety_env,
    load_project_env,
    masked_number,
    overlay_twilio_env,
)

# Default path to .env file (relative to this script: ../.env)
ENV_PATH = Path(__file__).resolve().parent.parent / ".env"

NGROK_API_PORTS = range(4040, 4050)
TWILIO_BASE = "https://api.twilio.com/2010-04-01"


def _h1(msg: str) -> None:
    print("\n" + "=" * len(msg))
    print(msg)
    print("=" * len(msg))


def _info(msg: str) -> None:
    print(f"[INFO] {msg}")


def _warn(msg: str) -> None:
    print(f"[WARN] {msg}")


def _err(msg: str) -> None:
    print(f"[ERROR] {msg}")


def _update_env_file(env_path: Path, entries: dict[str, str]) -> None:
    """Update keys in the .env file, preserving comments and structure."""
    if not env_path.exists():
        _warn(f"Expected env file at {env_path} but file not found. Skipping update.")
        return

    try:
        lines = env_path.read_text().splitlines()
    except OSError as exc:
        _warn(f"Unable to read env file ({exc}). Skipping update.")
        return

    updated_keys = set()
    new_lines: list[str] = []

    for line in lines:
        stripped = line.strip()
        # Keep comments and empty lines
        if not stripped or stripped.startswith("#"):
            new_lines.append(line)
            continue

        key, sep, _ = line.partition("=")
        if key in entries and sep:
            new_value = entries[key]
            new_lines.append(f"{key}={new_value}")
            updated_keys.add(key)
        else:
            new_lines.append(line)

    # Append new keys if they weren't in the file
    for key, value in entries.items():
        if key not in updated_keys:
            new_lines.append(f"{key}={value}")

    try:
        env_path.write_text("\n".join(new_lines) + "\n")
    except OSError as exc:
        _warn(f"Failed writing updated env file ({exc}).")
        return

    for key in entries:
        _info(f"{env_path.name} updated: {key}={entries[key]}")


def _ngrok_addr_matches_port(addr: object, port: int) -> bool:
    """Return whether an ngrok target address resolves to the requested port."""
    if not isinstance(addr, str) or not addr.strip():
        return False
    value = addr.strip()
    if value.isdigit():
        return int(value) == port
    parsed = urlparse(value if "://" in value else f"http://{value}")
    try:
        return parsed.port == port
    except ValueError:
        return False


def _fetch_ngrok_https_url(port: int) -> Optional[str]:
    """Find the HTTPS tunnel that targets ``port`` across local ngrok agents."""
    for api_port in NGROK_API_PORTS:
        api_url = f"http://127.0.0.1:{api_port}/api/tunnels"
        try:
            with urllib.request.urlopen(api_url, timeout=0.5) as resp:
                data = json.load(resp)
        except (OSError, ValueError):
            continue

        for tunnel in data.get("tunnels", []):
            config = tunnel.get("config") or {}
            if (
                tunnel.get("proto") == "https"
                and _ngrok_addr_matches_port(config.get("addr"), port)
            ):
                public_url = tunnel.get("public_url")
                if isinstance(public_url, str) and public_url.startswith("https://"):
                    return public_url
    return None


def _ensure_ngrok_running(port: int) -> bool:
    """Ensure an exact-port tunnel exists and report whether this process started it."""
    if _fetch_ngrok_https_url(port):
        return False

    try:
        from pyngrok import ngrok  # type: ignore
    except ImportError:
        _warn(f"pyngrok not installed. Please run `ngrok http {port}` in another terminal.")
        return False
    except Exception as e:
        _warn(f"Error importing pyngrok: {e}")
        return False

    _info(f"Starting ngrok tunnel on port {port} via pyngrok...")
    try:
        # pyngrok 5+
        ngrok.connect(addr=port, proto="http")
    except TypeError:
        # Older pyngrok signature
        ngrok.connect(port, "http")
    return True


def _twilio_auth_header(account_sid: str, auth_token: str) -> dict[str, str]:
    token = base64.b64encode(f"{account_sid}:{auth_token}".encode()).decode()
    return {"Authorization": f"Basic {token}"}


def _find_twilio_number_sid(account_sid: str, auth_token: str, phone_number: str) -> Optional[str]:
    """Find the SID for a given Twilio phone number."""
    headers = _twilio_auth_header(account_sid, auth_token)
    url = f"{TWILIO_BASE}/Accounts/{account_sid}/IncomingPhoneNumbers.json"
    params = {"PhoneNumber": phone_number}
    try:
        resp = requests.get(url, headers=headers, params=params, timeout=10)
    except requests.RequestException as exc:
        _err(f"Unable to query Twilio incoming numbers ({type(exc).__name__})")
        return None

    if resp.status_code >= 400:
        _err(f"Twilio API returned HTTP {resp.status_code}")
        return None

    try:
        payload = resp.json()
    except ValueError:
        _err("Twilio incoming-number response was not valid JSON")
        return None
    numbers = payload.get("incoming_phone_numbers") if isinstance(payload, dict) else None
    if not isinstance(numbers, list):
        _err("Twilio incoming-number response had an invalid shape")
        return None
    if not numbers:
        _err(f"No Twilio number matched {masked_number(phone_number)}. Check TWILIO_PHONE_NUMBER.")
        return None
    sid = numbers[0].get("sid") if isinstance(numbers[0], dict) else None
    if not isinstance(sid, str) or re.fullmatch(r"PN[0-9a-fA-F]{32}", sid) is None:
        _err("Twilio incoming-number response had no valid SID")
        return None
    return sid


def _update_twilio_webhook(
    account_sid: str,
    auth_token: str,
    number_sid: str,
    webhook_url: str,
) -> bool:
    """Update the voice webhook for the specified number."""
    headers = _twilio_auth_header(account_sid, auth_token)
    url = f"{TWILIO_BASE}/Accounts/{account_sid}/IncomingPhoneNumbers/{number_sid}.json"
    # We set both VoiceUrl (for inbound calls) and ensure method is POST
    data = {
        "VoiceUrl": webhook_url,
        "VoiceMethod": "POST",
    }
    try:
        resp = requests.post(url, headers=headers, data=data, timeout=10)
    except requests.RequestException as exc:
        _err(f"Failed updating Twilio webhook ({type(exc).__name__})")
        return False

    if resp.status_code >= 400:
        _err(f"Twilio update failed with HTTP {resp.status_code}")
        return False
    return True


def main(argv: list[str] | None = None) -> None:
    repo_root = ENV_PATH.parent
    parser = argparse.ArgumentParser(description="Expose the local voice runtime through ngrok")
    parser.add_argument(
        "--port",
        type=int,
        default=None,
        help="Local voice runtime port (default: PORT or 5050)",
    )
    parser.add_argument(
        "--twilio-env",
        type=Path,
        help="Optional dotenv file containing Twilio credentials",
    )
    parser.add_argument("--demo-env", type=Path, help="Explicit isolated demo dotenv file")
    parser.add_argument(
        "--skip-number-webhook",
        action="store_true",
        help="Do not change the inbound Voice URL of the Twilio number",
    )
    args = parser.parse_args(argv)
    try:
        loaded_env_path = load_project_env(repo_root, demo_env=args.demo_env)
    except ManualCallConfigError as exc:
        parser.error(str(exc))

    try:
        port = args.port if args.port is not None else int(os.getenv("PORT", "5050"))
    except ValueError as exc:
        parser.error(f"PORT must be an integer: {exc}")
    if not 1 <= port <= 65535:
        parser.error("--port must be between 1 and 65535")
    try:
        if args.twilio_env is not None:
            overlay_twilio_env(args.twilio_env)
        if args.demo_env is not None:
            apply_demo_safety_env()
    except ManualCallConfigError as exc:
        parser.error(str(exc))

    account_sid = os.getenv("TWILIO_ACCOUNT_SID")
    auth_token = os.getenv("TWILIO_AUTH_TOKEN")
    phone_number = os.getenv("TWILIO_PHONE_NUMBER")

    _h1("Voice Agent Pipecat — Ngrok & Twilio Setup")
    _info(f"Targeting local port: {port}")

    # 1. Start/Find Ngrok
    started_ngrok = _ensure_ngrok_running(port)

    https_url: Optional[str] = None
    _info("Waiting for ngrok tunnel...")

    for _ in range(10):
        https_url = _fetch_ngrok_https_url(port)
        if https_url:
            break
        time.sleep(1.0)

    if not https_url:
        _err("Unable to find an active ngrok HTTPS tunnel.")
        _info(f"Please ensure ngrok is running: `ngrok http {port}`")
        sys.exit(1)

    # 2. Extract domain and build URLs
    # https_url is like "https://1234.ngrok.io"
    base_domain = https_url.replace("https://", "").replace("http://", "")
    webhook_url = f"{https_url}/incoming-call"

    _info(f"Tunnel Active: {https_url}")
    _info(f"Domain:        {base_domain}")
    _info(f"Webhook:       {webhook_url}")

    # 3. Update selected env file so the app knows its own public address.
    env_updates = {
        "APP_PUBLIC_DOMAIN": base_domain,
        "PORT": str(port),
        # Update media URL for WhatsApp (Evolution API requires public URL)
        "WHATSAPP_MEDIA_BASE_URL": f"{https_url}/media/whatsapp",
        # Legacy compatibility (optional)
        "COMMUNICATION_WEBHOOK_BASE": https_url,
    }
    _update_env_file(loaded_env_path, env_updates)

    # 4. Update Twilio
    if args.skip_number_webhook:
        _info("Skipping Twilio inbound-number webhook update as requested.")
    elif not account_sid or not auth_token or not phone_number:
        _warn("Missing Twilio credentials. Skipping Webhook update.")
        print(">> Note: You must manually update your Twilio Number's Voice URL to:")
        print(f"   {webhook_url}")
    else:
        _info(f"Updating Twilio number {masked_number(phone_number)}...")
        number_sid = _find_twilio_number_sid(account_sid, auth_token, phone_number)
        if not number_sid:
            _warn("Could not find Twilio Number SID. Update manually.")
        elif _update_twilio_webhook(account_sid, auth_token, number_sid, webhook_url):
            _info("Twilio webhook updated successfully! ✅")
        else:
            _err("Twilio update failed.")

    # 5. Keep alive if we started it
    if started_ngrok:
        try:
            from pyngrok import ngrok  # type: ignore
        except ImportError:
            return

        _info("ngrok is running in this process.")
        _info("Press Ctrl+C to stop the tunnel.")
        try:
            process = ngrok.get_ngrok_process()
            process.proc.wait()
        except KeyboardInterrupt:
            _info("Stopping ngrok...")
            ngrok.kill()

if __name__ == "__main__":
    main()
