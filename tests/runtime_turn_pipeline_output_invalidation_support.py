from __future__ import annotations

import json

import anyio
import pytest
from runtime_turn_pipeline_providers import OfflineCartesiaSocket


def hold_receiver_close(
    monkeypatch: pytest.MonkeyPatch,
    socket: OfflineCartesiaSocket,
) -> tuple[anyio.Event, anyio.Event]:
    close_started = anyio.Event()
    release_close = anyio.Event()
    original_send = socket.send

    async def send_with_close_barrier(data: str | bytes) -> None:
        if data == "close":
            close_started.set()
            await release_close.wait()
        await original_send(data)

    monkeypatch.setattr(socket, "send", send_with_close_barrier)
    return close_started, release_close


def wire_events(messages: list[str]) -> tuple[str, ...]:
    events: list[str] = []
    for message in messages:
        event = json.loads(message).get("event")
        assert isinstance(event, str)
        events.append(event)
    return tuple(events)
