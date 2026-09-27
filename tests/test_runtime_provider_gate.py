from __future__ import annotations

import socket
import time
from datetime import datetime, timedelta, timezone
from uuid import uuid4

import pytest

from voice_agent.runtime_experiments.authorization import (
    ExperimentGrant,
    GrantError,
    ProviderBudget,
)
from voice_agent.runtime_experiments.models import RunManifest, RunPurpose
from voice_agent.runtime_experiments.providers import (
    ProviderClient,
    ProviderDispatchError,
    ProviderGate,
)


def _manifest(**overrides: object) -> RunManifest:
    defaults: dict[str, object] = {
        "run_id": uuid4(),
        "purpose": RunPurpose.OFFLINE,
        "reference_sha256": "a" * 64,
        "source_sha256": "b" * 64,
        "baseline_profile_sha256": "c" * 64,
        "candidate_profile_sha256": "d" * 64,
        "corpus_sha256": "e" * 64,
        "seed": 20260923,
        "llm_model": "test-llm",
        "stt_model": "test-stt",
        "tts_model": "test-tts",
        "voice_sha256": "f" * 64,
        "inputs": (),
    }
    defaults.update(overrides)
    return RunManifest(**defaults)


def _grant(**overrides: object) -> ExperimentGrant:
    now = datetime.now(timezone.utc)
    defaults: dict[str, object] = {
        "grant_id": "grant-test",
        "purpose": RunPurpose.OFFLINE,
        "created_at": now,
        "expires_at": now + timedelta(hours=1),
        "reference_sha256": "a" * 64,
        "source_sha256": "b" * 64,
        "baseline_profile_sha256": "c" * 64,
        "candidate_profile_sha256": "d" * 64,
        "corpus_sha256": "e" * 64,
        "voice_sha256": "f" * 64,
        "llm_model": "test-llm",
        "stt_model": "test-stt",
        "tts_model": "test-tts",
        "hosts": frozenset({"stub.example"}),
        "max_requests": 3,
        "max_seconds": 60.0,
    }
    return ExperimentGrant(**{**defaults, **overrides})


class StubTransport:
    def __init__(self) -> None:
        self.calls: list[dict[str, object]] = []

    async def __call__(self, *, host: str, data: bytes) -> bytes:
        self.calls.append({"host": host, "data": data})
        return b"stub-response"


def _tripwire(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Fail the test if any real socket connect is attempted."""
    triggered: list[str] = []

    def fake_connect(self: socket.socket, *args: object) -> None:
        triggered.append(f"connect({args})")
        raise AssertionError("real socket connect attempted")

    def fake_connect_ex(self: socket.socket, *args: object) -> int:
        triggered.append(f"connect_ex({args})")
        raise AssertionError("real socket connect_ex attempted")

    monkeypatch.setattr(socket.socket, "connect", fake_connect)
    monkeypatch.setattr(socket.socket, "connect_ex", fake_connect_ex)
    return triggered


@pytest.mark.asyncio
async def test_valid_bound_grant_reserves_before_stub_dispatch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    triggered = _tripwire(monkeypatch)
    grant = _grant()
    manifest = _manifest()
    gate = ProviderGate(grant, manifest)
    stub = StubTransport()
    client = gate.client()

    receipt = await client.dispatch(
        purpose="offline",
        host="stub.example",
        kind="stt",
        data=b"test audio",
        transport=stub,
    )

    assert receipt.request_number == 1
    assert receipt.kind == "stt"
    assert receipt.host == "stub.example"
    assert receipt.data_size == 10
    assert receipt.redacted is True
    assert len(stub.calls) == 1
    assert stub.calls[0]["host"] == "stub.example"
    assert not triggered
    assert gate.budget.reserved == 1


@pytest.mark.asyncio
async def test_missing_expired_mismatched_or_exhausted_grant_sends_nothing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    triggered = _tripwire(monkeypatch)
    manifest = _manifest()

    # Missing grant => no client should be created with a real transport.
    with pytest.raises(ProviderDispatchError, match="no transport supplied"):
        await ProviderClient(_grant(), ProviderBudget(1, 60.0), manifest).dispatch(
            purpose="offline", host="stub.example", kind="stt", data=b"x"
        )

    # Expired grant blocks before dispatch.
    expired = _grant(
        expires_at=datetime.now(timezone.utc) - timedelta(seconds=1),
        created_at=datetime.now(timezone.utc) - timedelta(hours=2),
    )
    gate = ProviderGate(expired, manifest)
    stub = StubTransport()
    with pytest.raises(GrantError, match="expired"):
        await gate.client().dispatch(
            purpose="offline",
            host="stub.example",
            kind="stt",
            data=b"x",
            transport=stub,
        )
    assert len(stub.calls) == 0

    # Hash mismatch blocks.
    bad_hash = _grant(reference_sha256="0" * 64)
    gate = ProviderGate(bad_hash, manifest)
    with pytest.raises(GrantError, match="reference hash mismatch"):
        await gate.client().dispatch(
            purpose="offline",
            host="stub.example",
            kind="stt",
            data=b"x",
            transport=stub,
        )
    assert len(stub.calls) == 0

    # Host mismatch blocks.
    bad_host = _grant()
    gate = ProviderGate(bad_host, manifest)
    with pytest.raises(GrantError, match="host not approved"):
        await gate.client().dispatch(
            purpose="offline",
            host="real.provider.example",
            kind="stt",
            data=b"x",
            transport=stub,
        )
    assert len(stub.calls) == 0

    # Model/voice mismatch blocks.
    bad_model = _grant(tts_model="other-tts")
    gate = ProviderGate(bad_model, manifest)
    with pytest.raises(GrantError, match="tts model mismatch"):
        await gate.client().dispatch(
            purpose="offline",
            host="stub.example",
            kind="stt",
            data=b"x",
            transport=stub,
        )
    assert len(stub.calls) == 0

    # Exhausted budget blocks without retry.
    small = _grant(max_requests=1)
    gate = ProviderGate(small, manifest)
    client = gate.client()
    stub = StubTransport()
    await client.dispatch(
        purpose="offline", host="stub.example", kind="stt", data=b"x", transport=stub
    )
    with pytest.raises(GrantError, match="request budget exhausted"):
        await client.dispatch(
            purpose="offline", host="stub.example", kind="stt", data=b"x", transport=stub
        )
    assert len(stub.calls) == 1
    assert not triggered


def test_budget_counts_every_dispatch_and_aborts_without_retry() -> None:
    budget = ProviderBudget(max_requests=2, max_seconds=60.0)
    assert budget.reserve() == 1
    assert budget.reserve() == 2
    with pytest.raises(GrantError, match="request budget exhausted"):
        budget.reserve()


def test_budget_aborts_when_time_exhausted() -> None:
    budget = ProviderBudget(max_requests=10, max_seconds=0.0)
    time.sleep(0.01)
    with pytest.raises(GrantError, match="time budget exhausted"):
        budget.reserve()


@pytest.mark.asyncio
async def test_offline_manifest_with_assets_grant_is_blocked_before_transport(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    triggered = _tripwire(monkeypatch)
    grant = _grant(purpose=RunPurpose.ASSETS)
    manifest = _manifest(purpose=RunPurpose.OFFLINE)
    gate = ProviderGate(grant, manifest)
    stub = StubTransport()
    with pytest.raises(GrantError, match="grant purpose does not match run manifest purpose"):
        await gate.client().dispatch(
            purpose="assets",
            host="stub.example",
            kind="tts",
            data=b"x",
            transport=stub,
        )
    assert len(stub.calls) == 0
    assert not triggered


@pytest.mark.asyncio
async def test_assets_grant_dispatched_with_wrong_call_purpose_is_blocked_before_transport(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    triggered = _tripwire(monkeypatch)
    grant = _grant(purpose=RunPurpose.ASSETS)
    manifest = _manifest(purpose=RunPurpose.ASSETS)
    gate = ProviderGate(grant, manifest)
    stub = StubTransport()
    with pytest.raises(ProviderDispatchError, match="purpose mismatch"):
        await gate.client().dispatch(
            purpose="tts",
            host="stub.example",
            kind="tts",
            data=b"x",
            transport=stub,
        )
    assert len(stub.calls) == 0
    assert not triggered
