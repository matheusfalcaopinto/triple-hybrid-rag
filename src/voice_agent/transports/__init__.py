"""Transport package exports.

Transport implementations depend on optional runtime packages. Keep imports lazy so
isolated modules, such as WhatsApp WebRTC tests, do not require every telephony
transport dependency to be installed.
"""

from typing import Any

__all__ = ["TwilioWebsocketTransport"]


def __getattr__(name: str) -> Any:
    if name == "TwilioWebsocketTransport":
        from voice_agent.transports.twilio_transport import TwilioWebsocketTransport

        return TwilioWebsocketTransport
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
