"""Real-provider transport boundary for runtime experiments.

Dry-run planning is side-effect-free: it verifies the grant and computes
expected dispatch counts without constructing any real client or reading live
credentials.  ``build_real_transport`` loads real provider credentials from
``voice_agent.config.SETTINGS`` and builds a transport that makes a single real
HTTP call per dispatch through a single choke point.  Retries are disabled;
every dispatch is counted by :class:`ProviderGate` before any I/O.
"""

from __future__ import annotations

import json
from collections.abc import Awaitable, Callable
from typing import Any

import httpx

from voice_agent.config import Settings

from .authorization import ExperimentGrant, GrantError
from .models import RunManifest, RunPurpose
from .providers import ProviderGate
from .tts_compare import _PADDING_SAMPLES, DEFAULT_MODEL_ID, DEFAULT_VOICE_ID

AsyncTransport = Callable[..., Awaitable[bytes]]

# Per-purpose hard caps.  These literals are the source of truth; a grant that
# exceeds any cap for its purpose is refused before any client is built.
CAP_ASSETS_CONTEXTS = 8
CAP_TTS_GRID = 32
CAP_BENCHMARK_LLM = 48
CAP_BENCHMARK_TTS = 48
CAP_TOOL_SMOKE = 20
CAP_MAX_SECONDS = 600

# Provenance for the plan numbers: fixed by the V2 protocol and the fixed
# utterance catalog.  The plan reports these counts so an operator can review
# them before committing credits.
BENCHMARK_WARM_UP_DISPATCHES = 4
BENCHMARK_MEASURED_DISPATCHES = 40

# Required provider host per purpose.  build_real_transport verifies the grant
# allowlist includes this host before any real transport is built.
_REQUIRED_HOSTS: dict[RunPurpose, str] = {
    RunPurpose.ASSETS: "api.cartesia.ai",
    RunPurpose.TTS: "api.cartesia.ai",
    RunPurpose.BENCHMARK: "api.cartesia.ai",
    RunPurpose.TOOL_SMOKE: "api.openai.com",
}

# Cartesia requires the Cartesia-Version header on every request (probed 2026-09-26).
CARTESIA_API_VERSION = "2026-08-14"


class ProviderTransportError(Exception):
    """Raised when the real-provider transport cannot be built or used."""


class ProviderTransportCapError(Exception):
    """Raised when a grant exceeds a per-purpose cap."""


def _load_settings() -> Settings:
    return Settings()


_ULAW_BIAS = 0x84
_ULAW_CLIP = 32635
_ULAW_SEG_END = (0xFF, 0x1FF, 0x3FF, 0x7FF, 0xFFF, 0x1FFF, 0x3FFF, 0x7FFF)


def _search_segment(value: int, table: tuple[int, ...]) -> int:
    for index, end in enumerate(table):
        if value <= end:
            return index
    return len(table)


def _encode_ulaw_sample(sample: int) -> int:
    if sample < 0:
        biased = _ULAW_BIAS - sample
        mask = 0x7F
    else:
        biased = _ULAW_BIAS + sample
        mask = 0xFF
    if biased > _ULAW_CLIP:
        biased = _ULAW_CLIP
    segment = _search_segment(biased, _ULAW_SEG_END)
    if segment >= 8:
        return 0x7F ^ mask
    encoded = (segment << 4) | ((biased >> (segment + 3)) & 0x0F)
    return encoded ^ mask


def _pcm_s16le_to_mulaw(data: bytes) -> bytes:
    if len(data) % 2:
        data = data[:-1]
    out = bytearray()
    for offset in range(0, len(data), 2):
        sample = int.from_bytes(data[offset : offset + 2], "little", signed=True)
        out.append(_encode_ulaw_sample(sample))
    return bytes(out)


def _strip_readback_prefix(stimulus: str) -> str:
    prefix = "leia exatamente:"
    lowered = stimulus.casefold()
    if lowered.startswith(prefix):
        return stimulus[len(prefix) :].lstrip()
    return stimulus


def _check_grant_caps(grant: ExperimentGrant, purpose: RunPurpose) -> None:
    """Validate that a grant respects the per-purpose caps."""
    if purpose == RunPurpose.ASSETS:
        cap_requests = CAP_ASSETS_CONTEXTS
    elif purpose == RunPurpose.TTS:
        cap_requests = CAP_TTS_GRID
    elif purpose == RunPurpose.BENCHMARK:
        cap_requests = CAP_BENCHMARK_LLM + CAP_BENCHMARK_TTS
    elif purpose == RunPurpose.TOOL_SMOKE:
        cap_requests = CAP_TOOL_SMOKE
    else:
        raise ProviderTransportError(f"purpose {purpose.value} is not provider-facing")

    if grant.max_requests > cap_requests:
        raise ProviderTransportCapError(
            f"grant max_requests {grant.max_requests} exceeds {purpose.value} cap {cap_requests}"
        )
    if grant.max_seconds > CAP_MAX_SECONDS:
        raise ProviderTransportCapError(
            f"grant max_seconds {grant.max_seconds} exceeds cap {CAP_MAX_SECONDS}s"
        )


def _grid_spec_defaults(grid_spec: dict[str, int] | None) -> dict[str, int]:
    """Return a grid spec with sensible defaults for this repo."""
    if grid_spec is None:
        grid_spec = {}
    return {
        "fixed_texts": grid_spec.get("fixed_texts", 4),
        "grid_variants": grid_spec.get("grid_variants", 3),
    }


def plan_dry_run(
    grant: ExperimentGrant,
    manifest: RunManifest,
    purpose: RunPurpose,
    grid_spec: dict[str, int] | None = None,
) -> dict[str, object]:
    """Plan an authorized provider run without constructing any real client.

    Verifies the grant (including manifest-purpose binding) and checks caps
    before any client is created.  Returns a dict with planned dispatch counts
    and the grant's budget ceiling.
    """
    grant.verify(purpose=purpose, manifest=manifest)
    _check_grant_caps(grant, purpose)

    spec = _grid_spec_defaults(grid_spec)
    fixed_texts = spec["fixed_texts"]
    grid_variants = spec["grid_variants"]

    if purpose == RunPurpose.ASSETS:
        return {
            "purpose": purpose.value,
            "mode": "dry-run",
            "dispatch_counts": {
                "synthesis_contexts": fixed_texts,
                "total_dispatches": fixed_texts,
            },
            "caps": {
                "assets_contexts": CAP_ASSETS_CONTEXTS,
            },
            "grant": {
                "max_requests": grant.max_requests,
                "max_seconds": grant.max_seconds,
            },
        }

    if purpose == RunPurpose.TTS:
        total = fixed_texts * grid_variants
        return {
            "purpose": purpose.value,
            "mode": "dry-run",
            "dispatch_counts": {
                "fixed_texts": fixed_texts,
                "variants_per_text": grid_variants,
                "total_dispatches": total,
            },
            "caps": {
                "tts_grid": CAP_TTS_GRID,
            },
            "grant": {
                "max_requests": grant.max_requests,
                "max_seconds": grant.max_seconds,
            },
        }

    if purpose == RunPurpose.BENCHMARK:
        total = BENCHMARK_WARM_UP_DISPATCHES + BENCHMARK_MEASURED_DISPATCHES
        return {
            "purpose": purpose.value,
            "mode": "dry-run",
            "dispatch_counts": {
                "warm_up": BENCHMARK_WARM_UP_DISPATCHES,
                "measured": BENCHMARK_MEASURED_DISPATCHES,
                "total_dispatches": total,
            },
            "caps": {
                "benchmark_llm": CAP_BENCHMARK_LLM,
                "benchmark_tts": CAP_BENCHMARK_TTS,
            },
            "grant": {
                "max_requests": grant.max_requests,
                "max_seconds": grant.max_seconds,
            },
        }

    if purpose == RunPurpose.TOOL_SMOKE:
        return {
            "purpose": purpose.value,
            "mode": "dry-run",
            "dispatch_counts": {
                "tool_smoke": CAP_TOOL_SMOKE,
                "total_dispatches": CAP_TOOL_SMOKE,
            },
            "caps": {
                "tool_smoke": CAP_TOOL_SMOKE,
            },
            "grant": {
                "max_requests": grant.max_requests,
                "max_seconds": grant.max_seconds,
            },
        }

    raise ProviderTransportError(f"purpose {purpose.value} is not provider-facing")


async def _http_post(
    url: str,
    *,
    headers: dict[str, str],
    json: dict[str, Any],  # noqa: A002 - mirrors httpx.AsyncClient.post signature
    timeout: float,
) -> httpx.Response:
    """Single real HTTP POST through a choke point.

    Tests monkeypatch this function so no real network is ever required.
    """
    async with httpx.AsyncClient() as client:
        return await client.post(url, headers=headers, json=json, timeout=timeout)


class _RealProviderTransport:
    """Caller-supplied transport that counts every dispatch through ProviderGate.

    Retries are disabled: each dispatch is attempted once.  Real credentials are
    loaded at construction time and validated before any client is built.
    """

    def __init__(
        self,
        grant: ExperimentGrant,
        purpose: RunPurpose,
        manifest: RunManifest,
        settings: Settings,
    ) -> None:
        self._gate = ProviderGate(grant, manifest)
        self._purpose = purpose
        self._settings = settings

    def _remaining_budget_seconds(self) -> float:
        return max(0.0, self._gate.budget.max_seconds - self._gate.budget.elapsed_seconds)

    def _infer_kind(self, data: bytes) -> str:
        try:
            payload = json.loads(data)
        except (ValueError, TypeError):
            return "unknown"
        if isinstance(payload, dict):
            if "transcript" in payload and "voice" in payload:
                return "tts"
            if "profile" in payload and "case_id" in payload:
                return "benchmark"
            if "messages" in payload or "prompt" in payload:
                return "llm"
        return "unknown"

    async def _call_tts(self, payload: dict[str, Any]) -> bytes:
        """Call Cartesia non-streaming TTS and return a TTS envelope or finished audio."""
        transcript = payload.get("transcript", "")

        model_id = payload.get("model_id", self._settings.cartesia_tts_model)
        if model_id == DEFAULT_MODEL_ID:
            model_id = self._settings.cartesia_tts_model

        voice = payload.get(
            "voice",
            {"mode": "id", "id": self._settings.cartesia_voice_id},
        )
        if (
            isinstance(voice, dict)
            and voice.get("mode") == "id"
            and voice.get("id") == DEFAULT_VOICE_ID
        ):
            voice = {"mode": "id", "id": self._settings.cartesia_voice_id}

        headers = {
            "Authorization": f"Bearer {self._settings.cartesia_api_key}",
            "Content-Type": "application/json",
            "X-Client-Name": "voice-agent-runtime-experiment",
            "Cartesia-Version": CARTESIA_API_VERSION,
        }

        if self._purpose == RunPurpose.ASSETS:
            body: dict[str, Any] = {
                "transcript": transcript,
                "model_id": model_id,
                "voice": voice,
                "output_format": {
                    "container": "raw",
                    "encoding": "pcm_s16le",
                    "sample_rate": self._settings.cartesia_sample_rate,
                },
            }
            if "generation_config" in payload:
                body["generation_config"] = payload["generation_config"]
            if "language" in payload:
                body["language"] = payload["language"]

            timeout = min(self._remaining_budget_seconds(), CAP_MAX_SECONDS)
            response = await _http_post(
                "https://api.cartesia.ai/tts/bytes",
                headers=headers,
                json=body,
                timeout=timeout,
            )
            response.raise_for_status()
            pcm = response.content
            mulaw = _pcm_s16le_to_mulaw(pcm)
            return mulaw + b"\xff" * _PADDING_SAMPLES

        body = {
            "transcript": transcript,
            "model_id": model_id,
            "voice": voice,
            "output_format": payload.get(
                "output_format",
                {
                    "container": "raw",
                    "encoding": "pcm_s16le",
                    "sample_rate": self._settings.cartesia_sample_rate,
                },
            ),
        }
        if "generation_config" in payload:
            body["generation_config"] = payload["generation_config"]
        if "language" in payload:
            body["language"] = payload["language"]

        timeout = min(self._remaining_budget_seconds(), CAP_MAX_SECONDS)
        response = await _http_post(
            "https://api.cartesia.ai/tts/bytes",
            headers=headers,
            json=body,
            timeout=timeout,
        )
        response.raise_for_status()
        audio = response.content
        envelope = {"text": transcript, "pcm_nonempty": len(audio) > 0}
        return json.dumps(envelope).encode("utf-8")

    async def _call_llm(self, payload: dict[str, Any]) -> bytes:
        """Call OpenAI chat completions and return a benchmark envelope."""
        headers = {
            "Authorization": f"Bearer {self._settings.openai_api_key}",
            "Content-Type": "application/json",
        }
        body: dict[str, Any] = {
            "model": payload.get("model", self._settings.openai_model),
            "messages": payload.get("messages", []),
        }
        if "temperature" in payload:
            body["temperature"] = payload["temperature"]

        timeout = min(self._remaining_budget_seconds(), CAP_MAX_SECONDS)
        response = await _http_post(
            f"{self._settings.openai_base_url}/chat/completions",
            headers=headers,
            json=body,
            timeout=timeout,
        )
        response.raise_for_status()
        result = response.json()
        content = result["choices"][0]["message"]["content"]
        envelope = {"text": content, "pcm_nonempty": False}
        return json.dumps(envelope).encode("utf-8")

    async def _call_benchmark(self, payload: dict[str, Any]) -> bytes:
        """Benchmark dispatches are fulfilled as TTS on the case stimulus."""
        tts_payload = {
            "transcript": _strip_readback_prefix(payload.get("stimulus", "")),
            "model_id": self._settings.cartesia_tts_model,
            "voice": {"mode": "id", "id": self._settings.cartesia_voice_id},
        }
        return await self._call_tts(tts_payload)

    async def __call__(self, *, host: str, data: bytes) -> bytes:
        if host not in self._gate.grant.hosts:
            raise GrantError(f"host not approved: {host}")

        kind = self._infer_kind(data)
        if kind == "unknown":
            raise ProviderTransportError(f"unsupported provider payload kind: {kind}")

        async def _raw_transport(*, host: str, data: bytes) -> bytes:
            payload = json.loads(data)
            if kind == "tts":
                return await self._call_tts(payload)
            if kind == "llm":
                return await self._call_llm(payload)
            return await self._call_benchmark(payload)

        receipt = await self._gate.client().dispatch(
            purpose=self._purpose.value,
            host=_REQUIRED_HOSTS[self._purpose],
            kind=kind,
            data=data,
            transport=_raw_transport,
        )
        return receipt.response or b""

    @property
    def transport_identity(self) -> str:
        """Read-only identity declared only by the sanctioned builder path."""
        return f"cartesia.tts-bytes.{CARTESIA_API_VERSION}"

    @property
    def gate(self) -> ProviderGate:
        return self._gate


def build_real_transport(
    grant: ExperimentGrant,
    purpose: RunPurpose,
    manifest: RunManifest,
) -> AsyncTransport:
    """Build a real-provider transport after full verification.

    Loads real credentials from ``voice_agent.config.SETTINGS`` and validates
    them before constructing the transport.  Every dispatch is counted by
    :class:`ProviderGate`/:class:`ProviderBudget` before any network call.
    """
    required_host = _REQUIRED_HOSTS[purpose]
    grant.verify(purpose=purpose, manifest=manifest, host=required_host)

    settings = _load_settings()

    if purpose in (RunPurpose.ASSETS, RunPurpose.TTS, RunPurpose.BENCHMARK):
        if not settings.cartesia_api_key:
            raise ProviderTransportError(
                f"provider credentials not configured for {purpose.value}"
            )
    if purpose in (RunPurpose.BENCHMARK, RunPurpose.TOOL_SMOKE):
        if not settings.openai_api_key:
            raise ProviderTransportError(
                f"provider credentials not configured for {purpose.value}"
            )

    return _RealProviderTransport(grant, purpose, manifest, settings)
