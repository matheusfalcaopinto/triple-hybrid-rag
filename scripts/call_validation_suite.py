#!/usr/bin/env python3
"""CLI for the v4 voice-agent call validation run store."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Sequence

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from manual_call_config import ManualCallConfigError, load_project_env, load_suite_env  # noqa: E402

from voice_agent.call_validation.runner import (  # noqa: E402
    SuiteRun,
    arm_case,
    build_report,
    calls_missing_provider_status,
    open_run,
    preflight_run,
    prepare_run,
    record_provider_status,
    rehearse_run,
    reserve_call,
    validate_run_current,
)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Manage a v4 call-validation suite run")
    parser.add_argument("--env-file", type=Path, help="Optional dotenv file loaded before commands")
    subparsers = parser.add_subparsers(dest="command", required=True)

    prepare = subparsers.add_parser("prepare", help="Create a new isolated suite run")
    prepare.add_argument("--run-dir", type=Path, help="New output directory; must not exist")
    prepare.add_argument("--phone", required=True, help="Controlled participant phone for this run")
    prepare.add_argument(
        "--expected-llm-model",
        default=None,
        help="Expected LLM model recorded in the prepared profile contract",
    )

    for name in ("preflight", "rehearse", "status", "report"):
        cmd = subparsers.add_parser(name, help=f"{name} an existing suite run")
        cmd.add_argument("--run-dir", type=Path, required=True)
    subparsers.choices["rehearse"].add_argument(
        "--providers",
        action="store_true",
        help="Enable provider rehearsal requests without placing telephone calls",
    )
    subparsers.choices["status"].add_argument(
        "--provider-status",
        action="store_true",
        help="Query Twilio for bound calls that have no provider callback receipt",
    )
    subparsers.choices["status"].add_argument(
        "--twilio-env",
        type=Path,
        help="Optional dotenv file containing Twilio credentials for --provider-status",
    )

    arm = subparsers.add_parser(
        "arm",
        help="Select the current case for a call, optionally arming one bounded fault",
    )
    arm.add_argument("--run-dir", type=Path, required=True)
    arm.add_argument("--call-sid", required=True, help="Already bound call SID")
    arm.add_argument("--case-id", required=True)
    arm.add_argument("--tool", help="Controlled tool to fault; requires --stage")
    arm.add_argument("--stage", help="Controlled fault stage; requires --tool")
    arm.add_argument("--ttl-seconds", type=int, default=60)
    arm.add_argument("--ordinal", type=int, default=1)

    reserve = subparsers.add_parser(
        "reserve",
        help="Reserve one phone window after READY_FOR_CALLS without dialing",
    )
    reserve.add_argument("--run-dir", type=Path, required=True)
    reserve.add_argument("--call", choices=["V1", "V2", "V3"], required=True)
    reserve.add_argument("--direction", choices=["inbound", "outbound"], required=True)
    reserve.add_argument("--phone", required=True, help="Expected controlled participant phone")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _parser()
    args = parser.parse_args(argv)
    try:
        if args.env_file is not None:
            load_suite_env(REPO_ROOT, args.env_file)
        else:
            load_project_env(REPO_ROOT)
        if args.command == "prepare":
            expected_llm_model = args.expected_llm_model or _effective_llm_model()
            suite = prepare_run(
                REPO_ROOT,
                args.run_dir,
                args.phone,
                expected_llm_model=expected_llm_model,
            )
            result = {
                "run_id": suite.run_id,
                "run_dir": str(suite.run_dir),
                "db_path": str(suite.db_path),
                "ready_for_calls": False,
            }
        else:
            suite = open_run(REPO_ROOT, args.run_dir)
            if args.command == "preflight":
                result = preflight_run(suite)
            elif args.command == "rehearse":
                result = rehearse_run(suite, enable_providers=args.providers)
            elif args.command == "arm":
                result = arm_case(
                    suite,
                    call_sid=args.call_sid,
                    case_id=args.case_id,
                    tool_name=args.tool,
                    stage=args.stage,
                    ttl_seconds=args.ttl_seconds,
                    ordinal=args.ordinal,
                )
            elif args.command == "reserve":
                validate_run_current(suite)
                readiness = build_report(suite)
                if readiness.get("ready_for_calls") is not True:
                    raise ManualCallConfigError(
                        "suite run is not READY_FOR_CALLS; pass gates A4.0-A4.7 before phone calls"
                    )
                result = reserve_call(
                    suite,
                    call_label=args.call,
                    direction=args.direction,
                    expected_contact=args.phone,
                )
            elif args.command == "status":
                if args.provider_status:
                    _refresh_provider_statuses(suite, args.twilio_env)
                result = build_report(suite)
            elif args.command == "report":
                result = build_report(suite)
            else:  # pragma: no cover - argparse prevents this
                raise ManualCallConfigError(f"unknown command: {args.command}")
    except (ManualCallConfigError, ValueError) as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        return 2

    if args.command == "report":
        print(f"JSON: {Path(args.run_dir).resolve() / 'report.json'}")
        print(f"Markdown: {Path(args.run_dir).resolve() / 'report.md'}")
    else:
        print(json.dumps(result, indent=2, sort_keys=True, default=str))
    return 0


def _effective_llm_model() -> str:
    from voice_agent.config import Settings

    return Settings().openai_model


def _refresh_provider_statuses(suite: SuiteRun, twilio_env: Path | None) -> None:
    import make_call

    if twilio_env is not None:
        make_call.overlay_twilio_env(twilio_env)
    credentials = make_call.twilio_credentials_from_env()
    for call_sid in calls_missing_provider_status(suite):
        payload = make_call.fetch_call_status(credentials, call_sid)
        record_provider_status(
            suite,
            call_sid=call_sid,
            status=str(payload.get("status") or "unknown"),
            payload=payload,
        )


if __name__ == "__main__":
    raise SystemExit(main())
