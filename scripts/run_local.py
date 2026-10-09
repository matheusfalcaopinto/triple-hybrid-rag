"""Run the Pipecat voice runtime locally.

Usage:
    python scripts/run_local.py --manual-twilio \
        --twilio-env ../hermes-call-engine/.env
"""

from __future__ import annotations

import argparse
import json
import os
import stat
import sys
from pathlib import Path
from typing import Iterable
from urllib.parse import urlparse

if "--check-config" in sys.argv or "--check-runtime-profile" in sys.argv:
    sys.dont_write_bytecode = True

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from manual_call_config import (  # noqa: E402
    DEMO_ALLOWED_TOOLS,
    ManualCallConfigError,
    apply_demo_safety_env,
    load_project_env,
    load_suite_env,
    masked_number,
    normalize_e164,
    normalize_public_domain,
    overlay_twilio_env,
    twilio_credentials_from_env,
)  # noqa: E402


def _configured_prompt_exists(repo_root: Path) -> bool:
    configured = os.getenv("CUSTOM_PROMPT_FILE", "PROMPT.md").strip()
    configured_path = Path(configured).expanduser()
    if configured_path.is_absolute():
        return configured_path.is_file()
    return (repo_root / "prompts" / configured_path).is_file() or configured_path.is_file()


def _prepare_manual_twilio(
    repo_root: Path,
    *,
    twilio_env: Path | None,
    prompt: str | None,
    allow_prompt_fallback: bool = True,
) -> None:
    if twilio_env is not None:
        overlay_twilio_env(twilio_env)
    os.environ["LEGACY_TWILIO_RUNTIME_ENABLED"] = "true"

    if prompt:
        os.environ["CUSTOM_PROMPT_FILE"] = prompt
    elif not _configured_prompt_exists(repo_root):
        if not allow_prompt_fallback:
            raise ManualCallConfigError(
                "suite runtime prompt is missing; refusing implicit fallback"
            )
        fallback = repo_root / "prompts" / "PROMPT_v3.md"
        if not fallback.is_file():
            raise ManualCallConfigError("No usable voice prompt was found")
        os.environ["CUSTOM_PROMPT_FILE"] = fallback.name
        print(
            "[WARN] CUSTOM_PROMPT_FILE was invalid; using prompts/PROMPT_v3.md "
            "for this process."
)

    credentials = twilio_credentials_from_env()
    print(
        "[INFO] Manual Twilio runtime enabled; "
        f"from number {masked_number(credentials.from_number)}."
    )


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run Pipecat voice agent locally")
    parser.add_argument("--port", type=int, help="Local HTTP port (default: PORT or 5050)")
    parser.add_argument("--host", default="0.0.0.0", help="Host to bind to")
    parser.add_argument("--reload", action="store_true", help="Enable auto-reload")
    parser.add_argument(
        "--text-suite", action="store_true",
        help="Run the call-flow text harness with the selected LLM and isolated tool data",
    )
    parser.add_argument(
        "--text-output-dir", type=Path,
        help="New directory for text-suite evidence (existing directories are refused)",
    )
    parser.add_argument(
        "--suite-run",
        type=Path,
        help="Existing v4 call-validation suite run directory for this runtime",
    )
    parser.add_argument(
        "--suite-env",
        type=Path,
        help="Explicit non-secret suite profile dotenv for --suite-run",
    )
    parser.add_argument(
        "--manual-twilio",
        action="store_true",
        help="Enable the legacy Twilio webhook/media runtime for a manual call",
    )
    parser.add_argument(
        "--v1-stt-diagnostic",
        action="store_true",
        help="Capture private incoming/outgoing PCM and guard short acknowledgments for V1",
    )
    parser.add_argument(
        "--twilio-env",
        type=Path,
        help="Optional dotenv file containing Twilio credentials",
    )
    parser.add_argument("--demo-env", type=Path, help="Explicit isolated demo dotenv file")
    parser.add_argument("--runtime-profile", help="Runtime profile: baseline or mvp-core")
    parser.add_argument("--runtime-profile-file", type=Path, help="Versioned mvp-core preset")
    parser.add_argument("--runtime-evidence-dir", type=Path, help="New private evidence directory")
    parser.add_argument(
        "--check-runtime-profile", action="store_true",
        help="Check local profile structure offline; never certifies calls",
    )
    parser.add_argument(
        "--check-config",
        action="store_true",
        help="Validate config offline and exit",
    )
    parser.add_argument("--prompt", help="Prompt filename under prompts/ (or an absolute path)")
    parser.add_argument(
        "--latency-profile", choices=("baseline", "optimized"),
        help="Process-only latency settings for manual A/B calls; preserves model/tools/prompt",
    )
    parser.add_argument(
        "--correlated-turns", action=argparse.BooleanOptionalAction, default=None,
        help="Use correlated STT acknowledgment and Smart Turn completion",
    )
    parser.add_argument(
        "--parallel-startup", action=argparse.BooleanOptionalAction, default=None,
        help="Overlap the first Cartesia STT/TTS connections",
    )
    parser.add_argument(
        "--vad-stop-ms", type=int, choices=(200, 250, 300),
        help="VAD silence window for isolated manual comparisons",
    )
    parser.add_argument(
        "--tts-buffer-ms", type=int, choices=(0, 50, 100),
        help="Cartesia token buffer for isolated manual comparisons",
    )
    parser.add_argument(
        "--latency-viz", action=argparse.BooleanOptionalAction, default=None,
        help="Show per-response latency bars (overrides ENABLE_LATENCY_VIZ)",
    )
    return parser


def _add_src_to_path(repo_root: Path) -> None:
    for path in (repo_root / "src", repo_root):
        path_str = str(path)
        if path_str not in sys.path:
            sys.path.insert(0, path_str)


def _prompt_path(repo_root: Path, configured: str) -> Path:
    path = Path(configured).expanduser()
    if path.is_absolute():
        return path
    candidate = repo_root / "prompts" / path
    if candidate.is_file():
        return candidate
    return path


def _redacted(value: str | None) -> str:
    return "<configured>" if value else "<missing>"


def _csv(value: str | None) -> set[str]:
    return {item.strip() for item in (value or "").split(",") if item.strip()}


def _is_deepseek(model: str, base_url: str) -> bool:
    return model.lower().startswith("deepseek") or "deepseek.com" in base_url.lower()


def _valid_llm_endpoint(value: str) -> bool:
    try:
        parsed = urlparse(value)
    except ValueError:
        return False
    return parsed.scheme in {"http", "https"} and bool(parsed.netloc)


def _recording_path_issue(repo_root: Path, configured: str) -> str | None:
    recording_path = Path(configured).expanduser()
    if recording_path.is_absolute():
        resolved = recording_path.resolve(strict=False)
    else:
        resolved = (repo_root / recording_path).resolve(strict=False)
    protected_targets = {
        repo_root.resolve(strict=False),
        (repo_root / ".env").resolve(strict=False),
    }
    if resolved in protected_targets:
        return "RECORDING_PATH must point to a dedicated recordings directory"
    if resolved.exists() and not resolved.is_dir():
        return "RECORDING_PATH must be a directory, not an existing file"
    parent = resolved if resolved.exists() else resolved.parent
    if not parent.exists() or not parent.is_dir():
        return "RECORDING_PATH parent directory must already exist"
    parent_mode = parent.stat().st_mode
    if not os.access(parent, os.W_OK | os.X_OK) or not parent_mode & (
        stat.S_IWUSR | stat.S_IWGRP | stat.S_IWOTH
    ):
        return "RECORDING_PATH parent directory must be writable"
    return None


def _validate_offline_demo_config(repo_root: Path) -> tuple[bool, list[str], list[str]]:
    from pydantic import ValidationError

    try:
        from voice_agent.config import Settings
        settings = Settings()
    except ValidationError as exc:
        fields = sorted({".".join(str(part) for part in error["loc"]) for error in exc.errors()})
        return False, [f"invalid settings: {', '.join(fields)}"], []
    issues: list[str] = []
    warnings: list[str] = []
    required_values = {
        "TWILIO_ACCOUNT_SID": settings.twilio_account_sid,
        "TWILIO_AUTH_TOKEN": settings.twilio_auth_token,
        "TWILIO_PHONE_NUMBER": settings.twilio_phone_number,
        "APP_PUBLIC_DOMAIN": settings.app_public_domain,
        "LLM_API_KEY": settings.openai_api_key,
        "LLM_MODEL": settings.openai_model,
        "LLM_BASE_URL": settings.openai_base_url,
        "CARTESIA_API_KEY": settings.cartesia_api_key,
        "CARTESIA_STT_MODEL": settings.cartesia_stt_model,
    }
    if settings.tts_provider == "cartesia":
        required_values.update({
            "CARTESIA_VOICE_ID": settings.cartesia_voice_id,
            "CARTESIA_TTS_MODEL": settings.cartesia_tts_model,
        })
    else:
        # Pure request validation only: do not import or construct a TTS provider here.
        from voice_agent.services.local_tts_config import validate_local_tts_settings

        issues.extend(validate_local_tts_settings(settings))
    missing = [name for name, value in required_values.items() if not str(value or "").strip()]
    if missing:
        issues.append("missing settings: " + ", ".join(missing))
    if settings.twilio_phone_number:
        try:
            normalize_e164(settings.twilio_phone_number)
        except ManualCallConfigError:
            issues.append("TWILIO_PHONE_NUMBER must be E.164")
    if settings.app_public_domain:
        try:
            normalize_public_domain(settings.app_public_domain)
        except ManualCallConfigError:
            issues.append("APP_PUBLIC_DOMAIN must contain only a public host")
    if settings.openai_base_url and not _valid_llm_endpoint(settings.openai_base_url):
        issues.append("LLM_BASE_URL must be an http(s) URL")

    prompt = _prompt_path(repo_root, settings.custom_prompt_file)
    if settings.custom_prompt_file != "PROMPT_DEMO.md":
        issues.append("CUSTOM_PROMPT_FILE must be PROMPT_DEMO.md for demo mode")
    if not prompt.is_file():
        issues.append("missing prompt: CUSTOM_PROMPT_FILE")

    expected_tools = set(DEMO_ALLOWED_TOOLS)
    configured_tools = _csv(os.getenv("VOICE_AGENT_TOOL_ALLOWLIST"))
    if configured_tools != expected_tools:
        issues.append("VOICE_AGENT_TOOL_ALLOWLIST must be exactly " + ",".join(DEMO_ALLOWED_TOOLS))

    if not settings.legacy_twilio_runtime_enabled:
        issues.append("LEGACY_TWILIO_RUNTIME_ENABLED must be true")
    if not settings.twilio_validate_signature:
        issues.append("TWILIO_VALIDATE_SIGNATURE must be true")
    if settings.twilio_signature_bypass:
        issues.append("TWILIO_SIGNATURE_BYPASS must be false")
    if settings.crm_default_org_id or settings.establishment_id:
        issues.append("CRM_DEFAULT_ORG_ID and ESTABLISHMENT_ID must be absent for demo mode")
    if settings.auto_save_call_summary:
        issues.append("AUTO_SAVE_CALL_SUMMARY must be false")
    if not settings.recording_enabled:
        issues.append("RECORDING_ENABLED must be true")
    if settings.recording_format.lower() != "wav":
        issues.append("RECORDING_FORMAT must be wav")
    if settings.recording_sample_rate != 16000:
        issues.append("RECORDING_SAMPLE_RATE must be 16000")
    if not settings.recording_path.strip():
        issues.append("RECORDING_PATH is required")
    else:
        recording_issue = _recording_path_issue(repo_root, settings.recording_path)
        if recording_issue:
            issues.append(recording_issue)
    if settings.greeting_audio_enabled:
        warnings.append("GREETING_AUDIO_ENABLED=true will use the repaired prerecorded path")
    if _is_deepseek(settings.openai_model, settings.openai_base_url) and (
        settings.llm_thinking_enabled and configured_tools
    ):
        issues.append("LLM_THINKING_ENABLED is unsupported with DeepSeek tools in demo mode")

    summary = [
        f"demo_env={_redacted(os.getenv('VOICE_AGENT_DEMO_ENV_FILE'))}",
        f"prompt={settings.custom_prompt_file}",
        f"twilio_account_sid={_redacted(settings.twilio_account_sid)}",
        f"twilio_phone_number={_redacted(settings.twilio_phone_number)}",
        f"app_public_domain={_redacted(settings.app_public_domain)}",
        f"llm_model={_redacted(settings.openai_model)}",
        f"tts_provider={settings.tts_provider}",
        f"recording_path={settings.recording_path}",
        f"tools={','.join(DEMO_ALLOWED_TOOLS)}",
    ]
    if settings.tts_provider == "cartesia":
        summary.append(f"cartesia_voice_id={_redacted(settings.cartesia_voice_id)}")
    else:
        summary.extend([
            f"local_tts_model={_redacted(settings.local_tts_model)}",
            f"local_tts_base_url={_redacted(settings.local_tts_base_url)}",
            f"local_tts_reference_audio={_redacted(settings.local_tts_reference_audio)}",
        ])
    return not issues, issues, summary + [f"warning={warning}" for warning in warnings]


def _check_config(repo_root: Path) -> int:
    sys.dont_write_bytecode = True
    _add_src_to_path(repo_root)
    ok, issues, summary = _validate_offline_demo_config(repo_root)
    print("Offline demo configuration summary:")
    for item in summary:
        print(f"  {item}")
    if ok:
        print("offline configuration valid; live services unverified.")
        return 0
    print("offline configuration invalid:")
    for issue in issues:
        print(f"  {issue}")
    return 2


def _prepare_environment(repo_root: Path, args: argparse.Namespace) -> None:
    if args.suite_env is not None:
        load_suite_env(repo_root, args.suite_env)
    else:
        load_project_env(repo_root, demo_env=args.demo_env)
    if args.v1_stt_diagnostic:
        capture_dir = (
            repo_root / "data" / "call-validation"
            / "rodada-v1-diagnostica-20260923" / "stt-input"
        )
        os.environ.update({
            "STT_DIAGNOSTIC_CAPTURE_DIR": str(capture_dir),
            "STT_AMBIGUOUS_ACK_GUARD": "true",
            "RECORDING_ENABLED": "true",
            "RECORDING_INCLUDE_BOT_AUDIO": "false",
        })
    if getattr(args, "latency_viz", None) is not None:
        os.environ["ENABLE_LATENCY_VIZ"] = str(args.latency_viz).lower()
    if args.twilio_env is not None:
        overlay_twilio_env(args.twilio_env)
    if args.demo_env is not None:
        if args.prompt:
            os.environ["CUSTOM_PROMPT_FILE"] = args.prompt
        apply_demo_safety_env()
    _apply_latency_options(args)


def _apply_latency_options(args: argparse.Namespace) -> None:
    """Apply explicit process overrides after dotenv; never rewrite the user's env file."""
    profile = getattr(args, "latency_profile", None)
    if profile is not None:
        optimized = profile == "optimized"
        os.environ.update({
            "LATENCY_CORRELATED_TURNS": str(optimized).lower(),
            "LATENCY_PARALLEL_STARTUP": str(optimized).lower(),
            # Instrument both sides of A/B so results are comparable.
            "LATENCY_PLAYBACK_TELEMETRY": "true",
            "VAD_SILERO_MIN_SILENCE_MS": "300",
            "CARTESIA_MAX_BUFFER_DELAY_MS": "50" if optimized else "100",
        })
    for argument, variable in (
        ("correlated_turns", "LATENCY_CORRELATED_TURNS"),
        ("parallel_startup", "LATENCY_PARALLEL_STARTUP"),
        ("vad_stop_ms", "VAD_SILERO_MIN_SILENCE_MS"),
        ("tts_buffer_ms", "CARTESIA_MAX_BUFFER_DELAY_MS"),
    ):
        value = getattr(args, argument, None)
        if value is not None:
            os.environ[variable] = str(value).lower()


def _prepare_runtime_profile(repo_root: Path, args: argparse.Namespace) -> None:
    from pydantic import ValidationError

    from voice_agent import config
    from voice_agent.runtime_profiles import (
        MVP_CORE_TOOL_NAMES,
        ProfilePreparationError,
        load_runtime_profile,
    )

    for name, value in (
        ("VOICE_AGENT_RUNTIME_PROFILE", args.runtime_profile),
        ("VOICE_AGENT_RUNTIME_PROFILE_FILE", args.runtime_profile_file),
        ("VOICE_AGENT_RUNTIME_EVIDENCE_DIR", args.runtime_evidence_dir),
    ):
        if value is not None:
            os.environ[name] = str(value)
    try:
        settings = config.Settings()
    except ValidationError as exc:
        fields = sorted({".".join(str(part) for part in error["loc"]) for error in exc.errors()})
        raise ManualCallConfigError(f"invalid runtime settings: {', '.join(fields)}") from exc

    profile_id = settings.runtime_profile_id
    preset_path = settings.runtime_profile_file
    evidence_dir = settings.runtime_evidence_dir
    if profile_id == "baseline" and preset_path is not None:
        raise ManualCallConfigError("baseline cannot select a candidate preset")
    if profile_id == "mvp-core" and (
        args.demo_env is not None or args.suite_run is not None
        or args.v1_stt_diagnostic or args.text_suite or args.check_config
    ):
        raise ManualCallConfigError(
            "mvp-core cannot combine --demo-env, --suite-run, "
            "--v1-stt-diagnostic, --text-suite, or --check-config"
        )
    if profile_id == "mvp-core" and evidence_dir is None and not args.check_runtime_profile:
        raise ManualCallConfigError("mvp-core requires a new --runtime-evidence-dir")
    if profile_id == "mvp-core" and args.reload:
        raise ManualCallConfigError("mvp-core does not support --reload")

    if evidence_dir is not None:
        selected = evidence_dir if evidence_dir.is_absolute() else repo_root / evidence_dir
        if selected.exists() or selected.is_symlink():
            raise ManualCallConfigError(f"runtime evidence directory must be new: {selected}")

    if preset_path is not None and not preset_path.is_absolute():
        preset_path = repo_root / preset_path
    if preset_path is None and profile_id == "mvp-core":
        preset_path = repo_root / "profiles" / "voice-runtime" / "mvp-core.json"

    try:
        profile = load_runtime_profile(profile_id, preset_path)
        if profile_id == "mvp-core" and not args.check_runtime_profile:
            from voice_agent.tools.server import MCPToolsServer

            inventory = tuple(
                name for name in MCPToolsServer().tools if name in MVP_CORE_TOOL_NAMES
            )
            profile = load_runtime_profile(
                profile_id, preset_path, required_tool_names=inventory,
            )
    except ProfilePreparationError as exc:
        raise ManualCallConfigError(str(exc)) from exc

    if args.check_runtime_profile:
        print(json.dumps({
            "profile_id": profile.profile_id,
            "structural_status": "valid",
            "call_authorization": "not_checked",
            "ready_for_calls": False,
            "evidence_dir": str(evidence_dir) if evidence_dir is not None else None,
        }, sort_keys=True))
        raise SystemExit(0)

    if evidence_dir is not None:
        selected = evidence_dir if evidence_dir.is_absolute() else repo_root / evidence_dir
        try:
            selected.mkdir(mode=0o700)
        except OSError as exc:
            raise ManualCallConfigError(
                f"runtime evidence directory must be new: {selected}"
            ) from exc
        settings.runtime_evidence_dir = selected

    config.SETTINGS = settings
    config.RUNTIME_PROFILE = profile


def main(argv: Iterable[str] | None = None) -> None:
    repo_root = Path(__file__).resolve().parent.parent

    parser = _parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    latency_options = any(getattr(args, name) is not None for name in (
        "latency_profile", "correlated_turns", "parallel_startup", "vad_stop_ms", "tts_buffer_ms",
    ))
    if latency_options and (
        args.text_suite or args.suite_run is not None or args.demo_env is not None
        or args.check_runtime_profile or args.runtime_profile == "mvp-core"
    ):
        parser.error(
            "latency options require standalone baseline runtime, outside versioned suites"
        )

    if args.text_output_dir is not None and not args.text_suite:
        parser.error("--text-output-dir requires --text-suite")
    if args.v1_stt_diagnostic and (
        not args.manual_twilio or args.suite_run is not None or args.text_suite
        or args.demo_env is not None or args.reload
    ):
        parser.error(
            "--v1-stt-diagnostic requires --manual-twilio and cannot combine "
            "--suite-run, --text-suite, --demo-env, or --reload"
        )
    if args.text_suite and (
        args.manual_twilio or args.demo_env is not None or args.check_config or args.reload
        or args.twilio_env is not None or args.prompt is not None or args.port is not None
        or args.host != "0.0.0.0" or args.latency_viz is not None or args.suite_run is not None
    ):
        parser.error(
            "--text-suite uses the project configuration and cannot combine server/demo flags"
        )
    if bool(args.suite_run) != bool(args.suite_env):
        parser.error("--suite-run and --suite-env must be provided together")
    if args.suite_run is not None and (
        args.demo_env is not None or args.check_config or args.text_suite or args.v1_stt_diagnostic
        or args.prompt is not None
    ):
        parser.error(
            "--suite-run uses a suite profile and cannot combine demo, text, diagnostic, "
            "or prompt override modes"
        )
    if args.check_runtime_profile and args.check_config:
        parser.error("--check-runtime-profile cannot combine --check-config")
    if args.check_runtime_profile and (
        args.demo_env is not None or args.suite_run is not None or args.suite_env is not None
        or args.v1_stt_diagnostic
        or args.text_suite or args.manual_twilio or args.twilio_env is not None
    ):
        parser.error("--check-runtime-profile cannot combine server, demo, or suite flags")
    if args.runtime_profile == "mvp-core" and (
        args.demo_env is not None or args.suite_run is not None or args.suite_env is not None
        or args.v1_stt_diagnostic or args.text_suite or args.check_config
    ):
        parser.error("mvp-core cannot combine demo, suite, text-suite, or V1 diagnostic")

    try:
        _prepare_environment(repo_root, args)
        if (
            latency_options
            and (args.runtime_profile or os.getenv("VOICE_AGENT_RUNTIME_PROFILE", "baseline"))
            != "baseline"
        ):
            raise ManualCallConfigError(
                "latency options cannot override a versioned runtime profile"
            )
        if args.text_suite and (
            args.runtime_profile is not None or args.runtime_profile_file is not None
            or args.runtime_evidence_dir is not None
            or os.getenv("VOICE_AGENT_RUNTIME_PROFILE", "baseline") != "baseline"
            or os.getenv("VOICE_AGENT_RUNTIME_PROFILE_FILE") is not None
            or os.getenv("VOICE_AGENT_RUNTIME_EVIDENCE_DIR") is not None
        ):
            _add_src_to_path(repo_root)
            _prepare_runtime_profile(repo_root, args)
        if args.text_suite:
            from datetime import datetime, timezone

            _add_src_to_path(repo_root)
            from call_text_suite import run_suite

            output_dir = args.text_output_dir or (
                repo_root / "logs" / "validation"
                / datetime.now(timezone.utc).strftime("terminal-%Y%m%dT%H%M%S%fZ")
            )
            print("[INFO] Running call-flow text suite; tools use isolated test data.")
            print("[INFO] This mode does not start audio, telephony, or the HTTP server.")
            print(f"[INFO] Text-suite evidence: {output_dir}")
            result = run_suite(output_dir)
            if result == 0:
                print("[INFO] Capture completed; semantic review is required for approval.")
            raise SystemExit(result)
        try:
            port = args.port if args.port is not None else int(os.getenv("PORT", "5050"))
        except ValueError as exc:
            raise ManualCallConfigError("PORT must be an integer") from exc
        if not 1 <= port <= 65535:
            raise ManualCallConfigError("PORT must be between 1 and 65535")
        if args.demo_env is not None and args.reload:
            raise ManualCallConfigError("--reload is not supported with --demo-env")
        _add_src_to_path(repo_root)
        if args.check_runtime_profile or (
            args.runtime_profile is not None or args.runtime_profile_file is not None
            or args.runtime_evidence_dir is not None
            or os.getenv("VOICE_AGENT_RUNTIME_PROFILE", "baseline") != "baseline"
            or os.getenv("VOICE_AGENT_RUNTIME_PROFILE_FILE") is not None
            or os.getenv("VOICE_AGENT_RUNTIME_EVIDENCE_DIR") is not None
        ):
            _prepare_runtime_profile(repo_root, args)
        if args.check_config:
            raise SystemExit(_check_config(repo_root))
        if args.demo_env is not None:
            ok, issues, _summary = _validate_offline_demo_config(repo_root)
            if not ok:
                raise ManualCallConfigError("; ".join(issues))
        if args.suite_run is not None:
            _add_src_to_path(repo_root)
            from voice_agent.call_validation.runner import open_run, validate_run_current

            suite = open_run(repo_root, args.suite_run)
            validate_run_current(suite)
            os.environ["VOICE_AGENT_SUITE_RUN"] = str(suite.run_dir)
            print(f"[INFO] Suite-run evidence: {suite.run_dir}")
            print(f"[INFO] Suite-run id: {suite.run_id}")
        if args.manual_twilio:
            _prepare_manual_twilio(
                repo_root,
                twilio_env=None,
                prompt=args.prompt,
                allow_prompt_fallback=args.suite_run is None,
            )
    except ManualCallConfigError as exc:
        parser.error(str(exc))

    _add_src_to_path(repo_root)

    # Run with uvicorn
    import uvicorn

    from voice_agent import config
    from voice_agent.logging_config import configure_logging
    from voice_agent.runtime_profiles import load_runtime_profile

    if config.RUNTIME_PROFILE is None:
        config.RUNTIME_PROFILE = load_runtime_profile()
    SETTINGS = config.SETTINGS

    runtime_log_path = configure_logging()

    print(f"[INFO] Starting voice runtime on http://127.0.0.1:{port}")
    runtime_log_label = str(runtime_log_path) if runtime_log_path is not None else "disabled"
    print(f"[INFO] Runtime log: {runtime_log_label}")
    print(f"[INFO] Call transcripts and events: {os.getenv('CALL_EVENTS_DIR', 'logs/calls')}")
    if args.v1_stt_diagnostic:
        print(f"[INFO] V1 incoming/outgoing PCM capture: {SETTINGS.stt_diagnostic_capture_dir}")
        print("[INFO] V1 isolated acknowledgment guard and caller-only recording enabled")
    latency_status = "enabled (INFO level)" if SETTINGS.enable_latency_viz else "disabled"
    print(f"[INFO] Response latency visualization: {latency_status}")
    print(
        "[INFO] Latency settings: "
        f"correlated_turns={SETTINGS.latency_correlated_turns}, "
        f"parallel_startup={SETTINGS.latency_parallel_startup}, "
        f"playback_telemetry={SETTINGS.latency_playback_telemetry}, "
        f"vad_stop_ms={SETTINGS.vad_min_silence_ms}, "
        f"tts_buffer_ms={SETTINGS.cartesia_max_buffer_delay_ms}"
    )
    if args.demo_env is not None:
        uvicorn.run(
            "voice_agent.app:app",
            host=args.host,
            port=port,
            reload=args.reload,
            log_level="info",
            log_config=None,
            workers=1,
        )
    else:
        uvicorn.run(
            "voice_agent.app:app",
            host=args.host,
            port=port,
            reload=args.reload,
            log_level="info",
            log_config=None,
        )


if __name__ == "__main__":
    main()
