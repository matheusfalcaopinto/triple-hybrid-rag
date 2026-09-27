"""WhatsApp call session ownership regressions."""

from __future__ import annotations

import asyncio
import sys
import types
from collections.abc import Awaitable, Callable
from typing import Any

import pytest

from voice_agent import app as app_module


class FakeAcceptResult:
    def __init__(self, *, success: bool = True, error: str | None = None) -> None:
        self.success = success
        self.error = error


class FakeMetaClient:
    def __init__(self, *, success: bool = True) -> None:
        self.accepted: list[tuple[str, str]] = []
        self.rejected: list[tuple[str, str]] = []
        self.success = success

    async def accept_call(self, call_id: str, sdp_answer: str) -> FakeAcceptResult:
        self.accepted.append((call_id, sdp_answer))
        return FakeAcceptResult(success=self.success, error=None if self.success else "boom")

    async def reject_call(self, call_id: str, reason: str) -> None:
        self.rejected.append((call_id, reason))


class FakeTransport:
    def __init__(
        self,
        call_id: str,
        sample_rate: int = 16000,
        *,
        answer: str | None = None,
        close_error: Exception | None = None,
        close_cancel: bool = False,
        close_hangs: bool = False,
        initialize_error: BaseException | None = None,
    ) -> None:
        self.call_id = call_id
        self.sample_rate = sample_rate
        self.answer = answer
        self.closed = False
        self.close_calls = 0
        self.close_error = close_error
        self.close_cancel = close_cancel
        self.close_hangs = close_hangs
        self.initialize_error = initialize_error

    async def initialize(self, sdp_offer: str) -> str | None:
        if self.initialize_error:
            raise self.initialize_error
        if self.answer is not None:
            return self.answer
        return f"answer:{sdp_offer}"

    async def close(self) -> None:
        self.close_calls += 1
        self.closed = True
        if self.close_hangs:
            await asyncio.Event().wait()
        if self.close_cancel:
            raise asyncio.CancelledError
        if self.close_error:
            raise self.close_error


@pytest.fixture(autouse=True)
def reset_app_state(monkeypatch: pytest.MonkeyPatch) -> None:
    app_module.AppState._instance = app_module.AppState()
    monkeypatch.setattr(app_module.SETTINGS, "whatsapp_calling_enabled", True)
    monkeypatch.setattr(app_module, "_WHATSAPP_TRANSPORT_CLOSE_TIMEOUT_SECONDS", 0.01)


def install_fake_whatsapp_modules(
    monkeypatch: pytest.MonkeyPatch,
    *,
    meta_client: FakeMetaClient | None = None,
    transport_factory: Callable[[str, int], FakeTransport] | None = None,
) -> dict[str, Any]:
    transports: dict[str, FakeTransport] = {}
    created: list[FakeTransport] = []
    client = meta_client or FakeMetaClient()

    def default_transport_factory(call_id: str, sample_rate: int = 16000) -> FakeTransport:
        transport = FakeTransport(call_id=call_id, sample_rate=sample_rate)
        created.append(transport)
        return transport

    def create_transport(call_id: str, sample_rate: int = 16000) -> FakeTransport:
        if transport_factory is None:
            return default_transport_factory(call_id, sample_rate)
        transport = transport_factory(call_id, sample_rate)
        created.append(transport)
        return transport

    def register_transport(call_id: str, transport: FakeTransport) -> None:
        transports[call_id] = transport

    def unregister_transport(call_id: str) -> None:
        transports.pop(call_id, None)

    def get_transport(call_id: str) -> FakeTransport | None:
        return transports.get(call_id)

    fake_transport_module = types.SimpleNamespace(
        WhatsAppWebRTCTransport=create_transport,
        register_transport=register_transport,
        unregister_transport=unregister_transport,
        get_transport=get_transport,
    )
    fake_meta_module = types.SimpleNamespace(get_meta_calling_client=lambda: client)
    monkeypatch.setitem(
        sys.modules,
        "voice_agent.transports.whatsapp_webrtc",
        fake_transport_module,
    )
    monkeypatch.setitem(
        sys.modules,
        "voice_agent.services.meta_calling",
        fake_meta_module,
    )
    return {
        "client": client,
        "transports": transports,
        "created": created,
    }


@pytest.mark.asyncio
async def test_duplicate_whatsapp_call_is_not_accepted_or_registered(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fakes = install_fake_whatsapp_modules(monkeypatch)
    state = app_module.AppState.get()
    original_session = await state.add_session("wa-call-1", "+15550001001", "trace-original")

    async def fail_if_started(*_args: object, **_kwargs: object) -> None:
        raise AssertionError("duplicate call must not start a bot task")

    monkeypatch.setattr(app_module, "_run_whatsapp_bot", fail_if_started)

    await app_module._handle_whatsapp_incoming_call(
        {
            "call_id": "wa-call-1",
            "from": "+15550001002",
            "sdp": "offer",
        }
    )

    assert fakes["client"].accepted == []
    assert fakes["client"].rejected == []
    assert fakes["created"] == []
    assert fakes["transports"] == {}
    assert state.get_session("wa-call-1") is original_session


@pytest.mark.asyncio
async def test_whatsapp_bot_duplicate_cleanup_preserves_existing_owned_resources(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fakes = install_fake_whatsapp_modules(monkeypatch)
    state = app_module.AppState.get()
    original_transport = FakeTransport(call_id="wa-call-2")
    duplicate_transport = FakeTransport(call_id="wa-call-2")
    fakes["transports"]["wa-call-2"] = original_transport
    original_session = await state.add_session("wa-call-2", "+15550001001", "trace-original")

    async def fail_if_run(*_args: object, **_kwargs: object) -> None:
        raise AssertionError("duplicate session must not run the bot")

    monkeypatch.setitem(
        sys.modules,
        "voice_agent.bot",
        types.SimpleNamespace(run_bot=fail_if_run),
    )

    await app_module._run_whatsapp_bot(duplicate_transport, "wa-call-2", "+15550001002")

    assert duplicate_transport.closed is True
    assert fakes["transports"]["wa-call-2"] is original_transport
    assert original_transport.closed is False
    assert state.get_session("wa-call-2") is original_session


@pytest.mark.asyncio
async def test_expected_session_cleanup_preserves_replacement_session() -> None:
    state = app_module.AppState.get()
    original = await state.add_session("wa-call-3", "+15550001001", "trace-original")

    removed = await state.remove_session("wa-call-3", expected_session=original)
    replacement = await state.add_session("wa-call-3", "+15550001002", "trace-replacement")
    stale_removed = await state.remove_session("wa-call-3", expected_session=original)

    assert removed is original
    assert stale_removed is None
    assert state.get_session("wa-call-3") is replacement
    assert state.active_calls == 1


@pytest.mark.asyncio
async def test_failed_initialize_close_error_still_releases_reserved_session(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    transport = FakeTransport(call_id="wa-call-4", answer="", close_error=RuntimeError("close"))
    fakes = install_fake_whatsapp_modules(
        monkeypatch,
        transport_factory=lambda _call_id, _sample_rate: transport,
    )

    await app_module._handle_whatsapp_incoming_call(
        {
            "call_id": "wa-call-4",
            "from": "+15550001004",
            "sdp": "offer",
        }
    )

    assert fakes["client"].accepted == []
    assert fakes["client"].rejected == [("wa-call-4", "error")]
    assert transport.close_calls == 1
    assert app_module.AppState.get().get_session("wa-call-4") is None


@pytest.mark.asyncio
async def test_failed_accept_close_error_still_releases_reserved_session(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    transport = FakeTransport(call_id="wa-call-5", close_error=RuntimeError("close"))
    fakes = install_fake_whatsapp_modules(
        monkeypatch,
        meta_client=FakeMetaClient(success=False),
        transport_factory=lambda _call_id, _sample_rate: transport,
    )

    await app_module._handle_whatsapp_incoming_call(
        {
            "call_id": "wa-call-5",
            "from": "+15550001005",
            "sdp": "offer",
        }
    )

    assert fakes["client"].accepted == [("wa-call-5", "answer:offer")]
    assert fakes["transports"] == {}
    assert transport.close_calls == 1
    assert app_module.AppState.get().get_session("wa-call-5") is None


@pytest.mark.asyncio
async def test_cancelled_initialize_closes_transport_and_releases_session(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    transport = FakeTransport(
        call_id="wa-call-6",
        initialize_error=asyncio.CancelledError(),
    )
    fakes = install_fake_whatsapp_modules(
        monkeypatch,
        transport_factory=lambda _call_id, _sample_rate: transport,
    )

    with pytest.raises(asyncio.CancelledError):
        await app_module._handle_whatsapp_incoming_call(
            {
                "call_id": "wa-call-6",
                "from": "+15550001006",
                "sdp": "offer",
            }
        )

    assert fakes["client"].accepted == []
    assert fakes["client"].rejected == []
    assert transport.close_calls == 1
    assert app_module.AppState.get().get_session("wa-call-6") is None


@pytest.mark.asyncio
async def test_successful_whatsapp_handoff_releases_session_when_bot_finishes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fakes = install_fake_whatsapp_modules(monkeypatch)
    created_coroutines: list[Awaitable[None]] = []

    def capture_create_task(coro: Awaitable[None]) -> object:
        created_coroutines.append(coro)
        return object()

    async def run_bot(**_kwargs: object) -> None:
        return None

    monkeypatch.setattr(app_module.asyncio, "create_task", capture_create_task)
    monkeypatch.setitem(sys.modules, "voice_agent.bot", types.SimpleNamespace(run_bot=run_bot))

    await app_module._handle_whatsapp_incoming_call(
        {
            "call_id": "wa-call-7",
            "from": "+15550001007",
            "sdp": "offer",
        }
    )

    assert len(created_coroutines) == 1
    transport = fakes["created"][0]
    assert fakes["client"].accepted == [("wa-call-7", "answer:offer")]
    assert fakes["transports"]["wa-call-7"] is transport
    assert app_module.AppState.get().get_session("wa-call-7") is not None

    await created_coroutines[0]

    assert fakes["transports"] == {}
    assert transport.closed is True
    assert app_module.AppState.get().get_session("wa-call-7") is None


@pytest.mark.asyncio
async def test_reserved_bot_cleanup_preserves_replacement_session_and_transport(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fakes = install_fake_whatsapp_modules(monkeypatch)
    state = app_module.AppState.get()
    old_transport = FakeTransport(call_id="wa-call-8")
    replacement_transport = FakeTransport(call_id="wa-call-8")
    original_session = await state.add_session("wa-call-8", "+15550001008", "trace-original")
    await state.remove_session("wa-call-8", expected_session=original_session)
    replacement_session = await state.add_session(
        "wa-call-8",
        "+15550001009",
        "trace-replacement",
    )
    fakes["transports"]["wa-call-8"] = replacement_transport

    async def run_bot(**_kwargs: object) -> None:
        return None

    monkeypatch.setitem(sys.modules, "voice_agent.bot", types.SimpleNamespace(run_bot=run_bot))

    await app_module._run_whatsapp_bot(
        old_transport,
        "wa-call-8",
        "+15550001008",
        session_reserved=True,
        reserved_session=original_session,
    )

    assert old_transport.closed is True
    assert fakes["transports"]["wa-call-8"] is replacement_transport
    assert replacement_transport.closed is False
    assert state.get_session("wa-call-8") is replacement_session


@pytest.mark.asyncio
async def test_duplicate_direct_bot_call_with_original_transport_does_not_close_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fakes = install_fake_whatsapp_modules(monkeypatch)
    state = app_module.AppState.get()
    original_transport = FakeTransport(call_id="wa-call-9")
    fakes["transports"]["wa-call-9"] = original_transport
    original_session = await state.add_session("wa-call-9", "+15550001008", "trace-original")

    async def fail_if_run(*_args: object, **_kwargs: object) -> None:
        raise AssertionError("duplicate direct bot call must not run the bot")

    monkeypatch.setitem(sys.modules, "voice_agent.bot", types.SimpleNamespace(run_bot=fail_if_run))

    await app_module._run_whatsapp_bot(original_transport, "wa-call-9", "+15550001009")

    assert original_transport.closed is False
    assert fakes["transports"]["wa-call-9"] is original_transport
    assert state.get_session("wa-call-9") is original_session


@pytest.mark.asyncio
async def test_hung_whatsapp_close_times_out_and_releases_owned_session(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fakes = install_fake_whatsapp_modules(monkeypatch)
    state = app_module.AppState.get()
    transport = FakeTransport(call_id="wa-call-10", close_hangs=True)
    fakes["transports"]["wa-call-10"] = transport
    session = await state.add_session("wa-call-10", "+15550001010", "trace-original")

    async def run_bot(**_kwargs: object) -> None:
        return None

    monkeypatch.setitem(sys.modules, "voice_agent.bot", types.SimpleNamespace(run_bot=run_bot))

    await app_module._run_whatsapp_bot(
        transport,
        "wa-call-10",
        "+15550001010",
        session_reserved=True,
        reserved_session=session,
    )

    assert transport.close_calls == 1
    assert fakes["transports"] == {}
    assert state.get_session("wa-call-10") is None


@pytest.mark.asyncio
async def test_close_cancelled_error_releases_ownership_then_propagates_cancel(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fakes = install_fake_whatsapp_modules(monkeypatch)
    state = app_module.AppState.get()
    transport = FakeTransport(call_id="wa-call-11", close_cancel=True)
    fakes["transports"]["wa-call-11"] = transport
    session = await state.add_session("wa-call-11", "+15550001011", "trace-original")

    async def run_bot(**_kwargs: object) -> None:
        return None

    monkeypatch.setitem(sys.modules, "voice_agent.bot", types.SimpleNamespace(run_bot=run_bot))

    with pytest.raises(asyncio.CancelledError):
        await app_module._run_whatsapp_bot(
            transport,
            "wa-call-11",
            "+15550001011",
            session_reserved=True,
            reserved_session=session,
        )

    assert transport.close_calls == 1
    assert fakes["transports"] == {}
    assert state.get_session("wa-call-11") is None


@pytest.mark.asyncio
@pytest.mark.parametrize("close_error", [None, RuntimeError("close failed")])
async def test_call_ended_releases_transport_but_preserves_bot_owned_session(
    monkeypatch: pytest.MonkeyPatch, close_error: Exception | None,
) -> None:
    fakes = install_fake_whatsapp_modules(monkeypatch)
    call_id = "wa-ended"
    transport = FakeTransport(call_id=call_id, close_error=close_error)
    fakes["transports"][call_id] = transport
    state = app_module.AppState.get()
    session = await state.add_session(call_id, "+15550001012", "trace-ended")

    await app_module._handle_whatsapp_call_ended({"call_id": call_id})

    assert transport.close_calls == 1
    assert fakes["transports"] == {}
    assert state.get_session(call_id) is session


@pytest.mark.asyncio
async def test_call_ended_without_transport_is_idempotent(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fakes = install_fake_whatsapp_modules(monkeypatch)

    await app_module._handle_whatsapp_call_ended({"call_id": "wa-missing"})
    await app_module._handle_whatsapp_call_ended({"call_id": "wa-missing"})

    assert fakes["transports"] == {}


@pytest.mark.asyncio
async def test_call_ended_bounds_hung_close_and_unregisters(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fakes = install_fake_whatsapp_modules(monkeypatch)
    transport = FakeTransport(call_id="wa-ended-hung", close_hangs=True)
    fakes["transports"][transport.call_id] = transport
    task = asyncio.create_task(
        app_module._handle_whatsapp_call_ended({"call_id": transport.call_id})
    )
    try:
        # Observe without cancelling the handler: an external wait_for timeout
        # must not masquerade as the handler's own bounded cleanup.
        done, _ = await asyncio.wait({task}, timeout=0.5)
        assert task in done, "call_ended must enforce its own close deadline"
        await task
        assert fakes["transports"] == {}
        assert transport.close_calls == 1
    finally:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)


@pytest.mark.asyncio
async def test_call_ended_preserves_transport_replaced_during_close(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fakes = install_fake_whatsapp_modules(monkeypatch)
    transport = FakeTransport(call_id="wa-ended-replaced")
    replacement = FakeTransport(call_id=transport.call_id)
    close_started = asyncio.Event()
    finish_close = asyncio.Event()
    original_close = transport.close

    async def close() -> None:
        close_started.set()
        await finish_close.wait()
        await original_close()

    monkeypatch.setattr(transport, "close", close)
    fakes["transports"][transport.call_id] = transport
    task = asyncio.create_task(
        app_module._handle_whatsapp_call_ended({"call_id": transport.call_id})
    )
    try:
        await asyncio.wait_for(close_started.wait(), timeout=0.5)
        fakes["transports"][transport.call_id] = replacement
        finish_close.set()
        await task
        assert fakes["transports"].get(transport.call_id) is replacement
        assert replacement.close_calls == 0
        assert transport.close_calls == 1
    finally:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)


@pytest.mark.asyncio
async def test_call_ended_cancellation_unregisters_then_propagates(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fakes = install_fake_whatsapp_modules(monkeypatch)
    transport = FakeTransport(call_id="wa-ended-cancelled", close_hangs=True)
    close_started = asyncio.Event()
    original_close = transport.close

    async def close() -> None:
        close_started.set()
        await original_close()

    monkeypatch.setattr(transport, "close", close)
    fakes["transports"][transport.call_id] = transport
    task = asyncio.create_task(
        app_module._handle_whatsapp_call_ended({"call_id": transport.call_id})
    )
    try:
        await asyncio.wait_for(close_started.wait(), timeout=0.5)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert fakes["transports"] == {}
        assert transport.close_calls == 1
    finally:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
