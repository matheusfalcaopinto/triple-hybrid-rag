from __future__ import annotations

from typing import Final, final, override

from fastapi import WebSocket
from pipecat.transports.websocket.fastapi import (
    FastAPIWebsocketInputTransport,
    FastAPIWebsocketParams,
    FastAPIWebsocketTransport,
)

from .observed_twilio_client import ObservedTwilioWebsocketClient, _ClientBinding
from .observed_twilio_output import (
    MARK_FRAME_METADATA,
    OUTPUT_EPOCH_METADATA,
    ObservedTwilioOutputTransport,
)
from .observed_twilio_state import TwilioPlaybackObserver

__all__: Final = [
    "MARK_FRAME_METADATA",
    "OUTPUT_EPOCH_METADATA",
    "ObservedTwilioOutputTransport",
    "ObservedTwilioTransport",
    "ObservedTwilioWebsocketClient",
]


@final
class ObservedTwilioTransport(FastAPIWebsocketTransport):
    """FastAPI transport using Pipecat's native input and output implementations."""

    def __init__(
        self,
        websocket: WebSocket,
        params: FastAPIWebsocketParams,
        observer: TwilioPlaybackObserver,
    ) -> None:
        super().__init__(websocket, params)
        client = ObservedTwilioWebsocketClient(
            websocket,
            self._callbacks,
            _ClientBinding(observer, params.ws_close_timeout),
        )
        self._client = client
        self._input = FastAPIWebsocketInputTransport(self, client, params, name=self._input_name)
        self._output = ObservedTwilioOutputTransport(self, client, params)

    @override
    def output(self) -> ObservedTwilioOutputTransport:
        return self._output
