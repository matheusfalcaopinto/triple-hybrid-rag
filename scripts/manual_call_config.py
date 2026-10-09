"""Shared configuration helpers for the manual Twilio call scripts."""

from __future__ import annotations

import os
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

from dotenv import dotenv_values, load_dotenv

_SRC_DIR = str(Path(__file__).resolve().parents[1] / "src")
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

from voice_agent.config_env import canonical_env_values, env_names  # noqa: E402

_E164_PATTERN = re.compile(r"^\+[1-9]\d{7,14}$")
_DISABLE_SETTINGS_ENV_FILE = "__voice_agent_no_implicit_env_file__"
DEMO_ALLOWED_TOOLS = ("get_current_time", "calculate", "format_date", "end_call")
DEMO_SAFETY_ENV = {
    "LEGACY_TWILIO_RUNTIME_ENABLED": "true",
    "TWILIO_VALIDATE_SIGNATURE": "true",
    "TWILIO_SIGNATURE_BYPASS": "false",
    "VOICE_AGENT_TOOL_ENV": "production",
    "VOICE_AGENT_TOOL_ALLOWLIST": ",".join(DEMO_ALLOWED_TOOLS),
    "VOICE_AGENT_TOOL_DENYLIST": "",
    "VOICE_AGENT_TOOL_TIERS": "",
    "CRM_DEFAULT_ORG_ID": "",
    "ESTABLISHMENT_ID": "",
    "AUTO_SAVE_CALL_SUMMARY": "false",
    "RECORDING_ENABLED": "true",
    "RECORDING_FORMAT": "wav",
    "RECORDING_SAMPLE_RATE": "16000",
    "PARALLEL_CONTEXT_PREFETCH": "false",
    "RELOAD": "false",
}
DEMO_DEFAULT_ENV = {
    "LLM_MODEL": "",
    "LLM_BASE_URL": "",
    "CARTESIA_TTS_MODEL": "",
    "CARTESIA_STT_MODEL": "",
}
DEMO_SELECTED_OR_DEFAULT_ENV = {
    "CUSTOM_PROMPT_FILE": "PROMPT_DEMO.md",
    "GREETING_AUDIO_ENABLED": "false",
    "RECORDING_PATH": "data/recordings/demo",
}
TWILIO_CREDENTIAL_ENV = (
    "TWILIO_ACCOUNT_SID",
    "TWILIO_AUTH_TOKEN",
    "TWILIO_PHONE_NUMBER",
)
_SCOPED_TOOL_PREFIXES = (
    "VOICE_AGENT_TOOL_ALLOWLIST_TENANT_",
    "VOICE_AGENT_TOOL_ALLOWLIST_AGENT_",
    "VOICE_AGENT_TOOL_DENYLIST_TENANT_",
    "VOICE_AGENT_TOOL_DENYLIST_AGENT_",
)
SUITE_SECRET_KEY_RE = re.compile(
    r"(?:^|_)(?:api_?key|auth_?token|access_?token|refresh_?token|token|password|"
    r"secret|authorization|bearer|account_?sid)$",
    re.IGNORECASE,
)


class ManualCallConfigError(ValueError):
    """Raised when the manual-call environment is incomplete or unsafe."""


@dataclass(frozen=True, slots=True)
class TwilioCredentials:
    """Validated Twilio settings without exposing their values in logs."""

    account_sid: str
    auth_token: str
    from_number: str


def load_project_env(repo_root: Path, demo_env: Path | None = None) -> Path:
    """Load the selected dotenv source for manual scripts.

    Without ``demo_env`` this preserves the historical root ``.env`` behavior.
    With ``demo_env`` the selected file is loaded into process env and the app
    settings layer is told not to implicitly read root ``.env`` later.
    """
    if demo_env is not None:
        return load_demo_env(repo_root, demo_env)
    env_path = repo_root / ".env"
    _remove_case_aliases(dotenv_values(env_path))
    load_dotenv(dotenv_path=str(env_path), override=True)
    os.environ.pop("VOICE_AGENT_SETTINGS_ENV_FILE", None)
    return env_path


def load_demo_env(repo_root: Path, demo_env: Path) -> Path:
    """Load an explicit demo dotenv file and pin non-overridable safety settings."""
    selected = _resolve_demo_env(repo_root, demo_env)
    selected_values = canonical_env_values(dotenv_values(selected))
    _remove_case_aliases(selected_values)
    _remove_case_aliases(DEMO_SAFETY_ENV)
    _remove_case_aliases(DEMO_SELECTED_OR_DEFAULT_ENV)
    _remove_case_aliases(key for key in DEMO_DEFAULT_ENV if key in selected_values)
    load_dotenv(dotenv_path=str(selected), override=True)
    os.environ["VOICE_AGENT_SETTINGS_ENV_FILE"] = _DISABLE_SETTINGS_ENV_FILE
    os.environ["VOICE_AGENT_DEMO_ENV_FILE"] = str(selected)
    for key, default in DEMO_SELECTED_OR_DEFAULT_ENV.items():
        if key in selected_values:
            os.environ[key] = selected_values.get(key) or ""
        else:
            os.environ[key] = default
    for key, default in DEMO_DEFAULT_ENV.items():
        if key in selected_values:
            os.environ[key] = selected_values.get(key) or ""
        elif not _has_case_variant(key):
            os.environ[key] = default
    apply_demo_safety_env()
    return selected


def load_suite_env(repo_root: Path, path: Path) -> Path:
    """Load a non-demo call-suite profile overlay.

    Root ``.env`` is loaded first so credentials remain available from the
    operator's normal local configuration. The explicit suite file then wins
    for profile fields, but it must not contain secrets: generated suite envs
    are expected to carry only non-secret model, prompt, tool and runtime
    selections. The settings layer is pinned away from implicit root ``.env``
    rereads so later ``Settings()`` snapshots see this exact merged process
    environment.
    """
    load_project_env(repo_root)
    selected = _resolve_suite_env(repo_root, path)
    selected_values = canonical_env_values(dotenv_values(selected))
    secret_keys = sorted(str(key).upper() for key in selected_values if _is_secret_key(str(key)))
    if secret_keys:
        raise ManualCallConfigError(
            "Suite env file must not contain secret keys: " + ", ".join(secret_keys)
        )
    _remove_case_aliases(selected_values)
    for key, value in selected_values.items():
        os.environ[str(key)] = "" if value is None else str(value)
    os.environ["VOICE_AGENT_SETTINGS_ENV_FILE"] = _DISABLE_SETTINGS_ENV_FILE
    os.environ["VOICE_AGENT_SUITE_ENV_FILE"] = str(selected)
    os.environ.pop("VOICE_AGENT_DEMO_ENV_FILE", None)
    return selected


def apply_demo_safety_env() -> None:
    """Apply demo-only safety pins after other env overlays or CLI options."""
    for key in list(os.environ):
        upper_key = key.upper()
        if upper_key.startswith(_SCOPED_TOOL_PREFIXES) or upper_key in DEMO_SAFETY_ENV:
            os.environ.pop(key, None)
    for key, value in DEMO_SAFETY_ENV.items():
        if value:
            os.environ[key] = value
        else:
            os.environ.pop(key, None)


def _remove_case_aliases(keys: Iterable[str]) -> None:
    """Remove inherited case variants for keys the demo loader owns."""
    managed = {name for key in keys for name in env_names(str(key))}
    for key in list(os.environ):
        if key.upper() in managed:
            os.environ.pop(key, None)


def _has_case_variant(key: str) -> bool:
    """Return whether any process env spelling already provides ``key``."""
    names = env_names(key)
    return any(existing.upper() in names for existing in os.environ)


def demo_settings_env_disabled_marker() -> str:
    return _DISABLE_SETTINGS_ENV_FILE


def _resolve_demo_env(repo_root: Path, demo_env: Path) -> Path:
    selected = demo_env.expanduser()
    if not selected.is_absolute():
        selected = repo_root / selected
    try:
        resolved = selected.resolve(strict=True)
    except FileNotFoundError as exc:
        raise ManualCallConfigError(f"Demo env file not found: {selected}") from exc
    root_env = (repo_root / ".env").resolve(strict=False)
    if resolved == root_env:
        raise ManualCallConfigError("--demo-env must not point at the repository .env")
    if not resolved.is_file():
        raise ManualCallConfigError(f"Demo env path is not a file: {resolved}")
    return resolved


def _resolve_suite_env(repo_root: Path, suite_env: Path) -> Path:
    selected = suite_env.expanduser()
    if not selected.is_absolute():
        selected = repo_root / selected
    try:
        resolved = selected.resolve(strict=True)
    except FileNotFoundError as exc:
        raise ManualCallConfigError(f"Suite env file not found: {selected}") from exc
    if not resolved.is_file():
        raise ManualCallConfigError(f"Suite env path is not a file: {resolved}")
    return resolved


def _is_secret_key(key: str) -> bool:
    return bool(SUITE_SECRET_KEY_RE.search(key))


def overlay_twilio_env(env_path: Path) -> None:
    """Load only Twilio credentials from another dotenv file.

    OpenCall uses ``TWILIO_FROM_NUMBER`` while this runtime historically uses
    ``TWILIO_PHONE_NUMBER``. Supporting both avoids copying secrets between
    repositories for a local manual smoke call.
    """
    resolved = env_path.expanduser().resolve()
    if not resolved.is_file():
        raise ManualCallConfigError(f"Twilio env file not found: {resolved}")

    values = dotenv_values(resolved)
    account_sid = _nonempty(values.get("TWILIO_ACCOUNT_SID"))
    auth_token = _nonempty(values.get("TWILIO_AUTH_TOKEN"))
    from_number = _nonempty(
        values.get("TWILIO_PHONE_NUMBER") or values.get("TWILIO_FROM_NUMBER")
    )
    missing = [
        name
        for name, value in (
            ("TWILIO_ACCOUNT_SID", account_sid),
            ("TWILIO_AUTH_TOKEN", auth_token),
            ("TWILIO_PHONE_NUMBER/TWILIO_FROM_NUMBER", from_number),
        )
        if not value
    ]
    if missing:
        raise ManualCallConfigError(
            f"Twilio env file is missing: {', '.join(missing)}"
        )

    _remove_case_aliases(TWILIO_CREDENTIAL_ENV)
    os.environ["TWILIO_ACCOUNT_SID"] = account_sid
    os.environ["TWILIO_AUTH_TOKEN"] = auth_token
    os.environ["TWILIO_PHONE_NUMBER"] = normalize_e164(from_number)


def twilio_credentials_from_env() -> TwilioCredentials:
    """Return complete credentials or fail before any external request."""
    account_sid = os.getenv("TWILIO_ACCOUNT_SID", "").strip()
    auth_token = os.getenv("TWILIO_AUTH_TOKEN", "").strip()
    from_number = os.getenv("TWILIO_PHONE_NUMBER", "").strip()
    missing = [
        name
        for name, value in (
            ("TWILIO_ACCOUNT_SID", account_sid),
            ("TWILIO_AUTH_TOKEN", auth_token),
            ("TWILIO_PHONE_NUMBER", from_number),
        )
        if not value
    ]
    if missing:
        raise ManualCallConfigError(f"Missing Twilio settings: {', '.join(missing)}")
    return TwilioCredentials(
        account_sid=account_sid,
        auth_token=auth_token,
        from_number=normalize_e164(from_number),
    )


def normalize_e164(value: str) -> str:
    """Validate a phone number using the bounded E.164 shape Twilio expects."""
    normalized = value.strip().replace(" ", "").replace("-", "")
    if not normalized.startswith("+"):
        normalized = f"+{normalized}"
    if not _E164_PATTERN.fullmatch(normalized):
        raise ManualCallConfigError(
            "Phone number must be E.164, for example +5511999999999"
        )
    return normalized


def normalize_public_domain(value: str) -> str:
    """Normalize APP_PUBLIC_DOMAIN to a host, rejecting paths and query data."""
    normalized = value.strip().removeprefix("https://").removeprefix("http://")
    normalized = normalized.rstrip("/")
    if not normalized or any(char in normalized for char in "/?#"):
        raise ManualCallConfigError("APP_PUBLIC_DOMAIN must contain only a public host")
    return normalized


def masked_number(value: str) -> str:
    """Return a useful but non-sensitive representation for console output."""
    if len(value) < 7:
        return "<configured>"
    return f"{value[:4]}***{value[-2:]}"


def _nonempty(value: object) -> str:
    if not isinstance(value, str):
        return ""
    return value.strip()
