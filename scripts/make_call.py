#!/usr/bin/env python3
"""Place one controlled outbound call through Twilio.

Examples:
    python scripts/make_call.py --twilio-env ../hermes-call-engine/.env --dry-run +5511999999999
    python scripts/make_call.py --twilio-env ../hermes-call-engine/.env +5511999999999
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any, Sequence

import requests
from manual_call_config import (
    ManualCallConfigError,
    TwilioCredentials,
    apply_demo_safety_env,
    load_project_env,
    load_suite_env,
    masked_number,
    normalize_e164,
    normalize_public_domain,
    overlay_twilio_env,
    twilio_credentials_from_env,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))
TWILIO_BASE = "https://api.twilio.com/2010-04-01"


def _check_public_runtime(base_url: str) -> None:
    """Verify that ngrok reaches a runtime ready for a manual Twilio call."""
    try:
        response = requests.get(
            f"{base_url}/info",
            headers={"ngrok-skip-browser-warning": "true"},
            timeout=5,
        )
    except requests.RequestException as exc:
        raise ManualCallConfigError(f"Public runtime is unreachable: {exc}") from exc
    if response.status_code != 200:
        raise ManualCallConfigError(
            f"Public runtime returned HTTP {response.status_code}; check ngrok and port 5050"
        )
    try:
        payload = response.json()
    except ValueError as exc:
        raise ManualCallConfigError("Public URL did not return the voice runtime") from exc
    if payload.get("framework") != "pipecat":
        raise ManualCallConfigError("Public URL is not pointing to the Pipecat voice runtime")
    config = payload.get("config") or {}
    if config.get("manual_twilio_ready") is not True:
        issues = config.get("manual_twilio_issues") or ["readiness_not_reported"]
        raise ManualCallConfigError(
            "Public runtime is not ready for manual Twilio calls: "
            + ", ".join(str(issue) for issue in issues)
        )


def _check_twilio(credentials: TwilioCredentials) -> None:
    """Validate account access, owned number, and voice capability without calling."""
    account_url = f"{TWILIO_BASE}/Accounts/{credentials.account_sid}.json"
    numbers_url = (
        f"{TWILIO_BASE}/Accounts/{credentials.account_sid}/IncomingPhoneNumbers.json"
    )
    try:
        account_response = requests.get(
            account_url,
            auth=(credentials.account_sid, credentials.auth_token),
            timeout=10,
        )
        numbers_response = requests.get(
            numbers_url,
            auth=(credentials.account_sid, credentials.auth_token),
            params={"PhoneNumber": credentials.from_number},
            timeout=10,
        )
    except requests.RequestException as exc:
        raise ManualCallConfigError(f"Twilio preflight failed: {exc}") from exc
    if account_response.status_code >= 400:
        raise ManualCallConfigError(
            f"Twilio authentication failed with HTTP {account_response.status_code}"
        )
    if numbers_response.status_code >= 400:
        raise ManualCallConfigError(
            f"Twilio number lookup failed with HTTP {numbers_response.status_code}"
        )
    try:
        account = account_response.json()
        numbers = numbers_response.json().get("incoming_phone_numbers", [])
    except ValueError as exc:
        raise ManualCallConfigError("Twilio preflight returned invalid JSON") from exc
    if account.get("status") != "active":
        raise ManualCallConfigError("Twilio account is not active")
    if not numbers:
        raise ManualCallConfigError("Configured Twilio number is not owned by this account")
    capabilities = numbers[0].get("capabilities") or {}
    if not capabilities.get("voice"):
        raise ManualCallConfigError("Configured Twilio number is not voice-capable")


def _place_call(
    credentials: TwilioCredentials,
    *,
    to_number: str,
    callback_base_url: str,
) -> dict[str, Any]:
    """Create the outbound call and register bounded lifecycle callbacks."""
    url = f"{TWILIO_BASE}/Accounts/{credentials.account_sid}/Calls.json"
    webhook = f"{callback_base_url}/outbound-call"
    status_callback = f"{callback_base_url}/call-status"
    data: list[tuple[str, str]] = [
        ("To", to_number),
        ("From", credentials.from_number),
        ("Url", webhook),
        ("Method", "POST"),
        ("StatusCallback", status_callback),
        ("StatusCallbackMethod", "POST"),
        ("StatusCallbackEvent", "initiated"),
        ("StatusCallbackEvent", "ringing"),
        ("StatusCallbackEvent", "answered"),
        ("StatusCallbackEvent", "completed"),
    ]
    try:
        response = requests.post(
            url,
            data=data,
            auth=(credentials.account_sid, credentials.auth_token),
            timeout=15,
        )
    except requests.RequestException as exc:
        raise ManualCallConfigError(f"Twilio call creation failed: {exc}") from exc
    if response.status_code >= 400:
        detail = response.text.replace(credentials.account_sid, "<account>")[:500]
        raise ManualCallConfigError(
            f"Twilio call creation returned HTTP {response.status_code}: {detail}"
        )
    try:
        return dict(response.json())
    except ValueError as exc:
        raise ManualCallConfigError("Twilio call creation returned invalid JSON") from exc


def fetch_call_status(credentials: TwilioCredentials, call_sid: str) -> dict[str, Any]:
    """Read one Twilio call status without placing a call."""
    if not call_sid or not call_sid.strip():
        raise ManualCallConfigError("call SID is required")
    url = f"{TWILIO_BASE}/Accounts/{credentials.account_sid}/Calls/{call_sid}.json"
    try:
        response = requests.get(
            url,
            auth=(credentials.account_sid, credentials.auth_token),
            timeout=10,
        )
    except requests.RequestException as exc:
        raise ManualCallConfigError(f"Twilio call status lookup failed: {exc}") from exc
    if response.status_code >= 400:
        detail = response.text.replace(credentials.account_sid, "<account>")[:500]
        raise ManualCallConfigError(
            f"Twilio call status lookup returned HTTP {response.status_code}: {detail}"
        )
    try:
        payload = dict(response.json())
    except ValueError as exc:
        raise ManualCallConfigError("Twilio call status lookup returned invalid JSON") from exc
    return {
        "sid": payload.get("sid"),
        "status": payload.get("status"),
        "duration_seconds": payload.get("duration") or payload.get("call_duration") or "0",
        "direction": payload.get("direction"),
        "start_time": str(payload.get("start_time") or ""),
        "end_time": str(payload.get("end_time") or ""),
        "date_updated": str(payload.get("date_updated") or ""),
        "provider": "twilio",
    }


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Place one manual Twilio outbound call")
    parser.add_argument("phone_number", nargs="?", help="Destination in E.164 format")
    parser.add_argument(
        "--twilio-env",
        type=Path,
        help="Optional dotenv file containing Twilio credentials",
    )
    parser.add_argument("--demo-env", type=Path, help="Explicit isolated demo dotenv file")
    parser.add_argument(
        "--public-domain",
        help="Override APP_PUBLIC_DOMAIN for this call",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Run all read-only checks without creating the call",
    )
    parser.add_argument(
        "--skip-preflight",
        action="store_true",
        help="Skip public-runtime and Twilio read-only checks",
    )
    parser.add_argument(
        "--suite-run",
        type=Path,
        help="Existing v4 call-validation suite run directory for reservation/attempt evidence",
    )
    parser.add_argument(
        "--suite-env",
        type=Path,
        help="Explicit non-secret suite profile dotenv for --suite-run",
    )
    parser.add_argument(
        "--suite-call",
        choices=["V1", "V2", "V3"],
        help="Call label to reserve when --suite-run is provided",
    )
    parser.add_argument(
        "--status",
        metavar="CALL_SID",
        help="Only query Twilio status for one call SID; no call is created",
    )
    return parser


def main_cli(argv: Sequence[str] | None = None) -> None:
    parser = _parser()
    args = parser.parse_args(argv)
    try:
        if bool(args.suite_run) != bool(args.suite_env):
            raise ManualCallConfigError("--suite-run and --suite-env must be provided together")
        if args.suite_run is not None and args.demo_env is not None:
            raise ManualCallConfigError("--suite-run cannot combine with --demo-env")
        if args.suite_env is not None:
            load_suite_env(REPO_ROOT, args.suite_env)
        else:
            load_project_env(REPO_ROOT, demo_env=args.demo_env)
    except ManualCallConfigError as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        raise SystemExit(1) from exc

    try:
        if args.twilio_env is not None:
            overlay_twilio_env(args.twilio_env)
        if args.demo_env is not None:
            apply_demo_safety_env()
        if args.status is None and bool(args.suite_run) != bool(args.suite_call):
            raise ManualCallConfigError("--suite-run and --suite-call must be provided together")
        credentials = twilio_credentials_from_env()
        if args.status is not None:
            payload = fetch_call_status(credentials, args.status)
            if args.suite_run is not None:
                from voice_agent.call_validation.runner import open_run, record_provider_status

                status_suite = open_run(REPO_ROOT, args.suite_run)
                record_provider_status(
                    status_suite,
                    call_sid=args.status,
                    status=str(payload.get("status") or "unknown"),
                    payload=payload,
                )
            print(json.dumps(payload, indent=2, sort_keys=True, default=str))
            return
        if not args.phone_number:
            raise ManualCallConfigError("phone_number is required unless --status is used")
        to_number = normalize_e164(args.phone_number)
        domain_value = args.public_domain or os.getenv("APP_PUBLIC_DOMAIN", "")
        if not domain_value:
            raise ManualCallConfigError(
                "APP_PUBLIC_DOMAIN is missing; run scripts/setup_ngrok.py first"
            )
        public_domain = normalize_public_domain(domain_value)
        callback_base_url = f"https://{public_domain}"

        print("\nVoice Agent — chamada outbound manual")
        print("=" * 38)
        print(f"Origem:  {masked_number(credentials.from_number)}")
        print(f"Destino: {masked_number(to_number)}")
        print(f"Webhook: {callback_base_url}/outbound-call")
        if not args.skip_preflight:
            print("[INFO] Validando runtime público e conta Twilio...")
            _check_public_runtime(callback_base_url)
            _check_twilio(credentials)
            print("[OK] Preflight concluído.")

        suite = None
        reservation = None
        if args.suite_run is not None:
            from voice_agent.call_validation.runner import (
                build_report,
                open_run,
                record_dial_attempt_response,
                reserve_call,
                validate_run_current,
            )

            suite = open_run(REPO_ROOT, args.suite_run)
            validate_run_current(suite)
            readiness = build_report(suite)
            if readiness.get("ready_for_calls") is not True:
                raise ManualCallConfigError(
                    "suite run is not READY_FOR_CALLS; pass gates A4.0-A4.7 before phone calls"
                )
            if args.dry_run:
                print("[DRY-RUN] Suite profile/readiness validated; no reservation was made.")
                print("[DRY-RUN] Nenhuma chamada foi criada.")
                return
            reservation = reserve_call(
                suite,
                call_label=args.suite_call,
                direction="outbound",
                expected_contact=to_number,
            )
            print(f"[INFO] Suite reservation: {reservation['reservation_id']}")
            print(
                "[INFO] Suite attempt counted before Twilio POST: "
                f"{reservation['attempt_number']}/3"
            )

        if args.dry_run:
            print("[DRY-RUN] Nenhuma chamada foi criada.")
            return

        try:
            payload = _place_call(
                credentials,
                to_number=to_number,
                callback_base_url=callback_base_url,
            )
        except ManualCallConfigError as exc:
            if suite is not None and reservation is not None:
                record_dial_attempt_response(
                    suite,
                    reservation_id=str(reservation["reservation_id"]),
                    outcome="outcome_unknown",
                    payload={"error": str(exc)},
                )
            raise
        if suite is not None and reservation is not None:
            record_dial_attempt_response(
                suite,
                reservation_id=str(reservation["reservation_id"]),
                outcome="success_sid",
                payload={"sid": payload.get("sid"), "status": payload.get("status")},
            )
    except ManualCallConfigError as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        raise SystemExit(1) from exc

    print("\n📞 Chamada criada com sucesso.")
    print(f"Call SID: {payload.get('sid')}")
    print(f"Status:   {payload.get('status')}")


if __name__ == "__main__":
    main_cli()
