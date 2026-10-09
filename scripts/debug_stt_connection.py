"""Probe Cartesia's WebSocket handshake; this does not validate transcription.

Uses CARTESIA_API_KEY from the process environment, never a dotenv file.
Run with the project's installed environment: python scripts/debug_stt_connection.py.
"""

from __future__ import annotations

import asyncio
import logging
import os
from urllib.parse import urlencode

from websockets.asyncio.client import connect

WS_URL = "wss://api.cartesia.ai/stt/websocket"
CARTESIA_VERSION = "2025-04-16"


async def test_connect() -> int:
    api_key = (os.getenv("CARTESIA_API_KEY") or "").strip()
    if not api_key:
        print("Missing CARTESIA_API_KEY")
        return 1

    params = {
        "cartesia_version": CARTESIA_VERSION,
        "model": "ink-whisper",
        "encoding": "pcm_s16le",
        "sample_rate": "8000",
        "language": "pt",
        "max_silence_duration_secs": "0.5",
    }
    url = f"{WS_URL}?{urlencode(params)}"
    # WebSocket DEBUG logs contain authentication headers. Keep this connection's
    # wire logging disabled even when a caller has enabled global DEBUG logging.
    wire_logger = logging.Logger("cartesia.handshake")
    wire_logger.disabled = True
    print(f"Connecting to: {WS_URL}")
    try:
        async with connect(
            url,
            additional_headers={
                "Authorization": f"Bearer {api_key}",
                "X-Cartesia-Version": CARTESIA_VERSION,
            },
            open_timeout=10,
            close_timeout=5,
            logger=wire_logger,
        ):
            pass
    except Exception as exc:
        # Provider/proxy exception text may contain headers or credential-bearing URLs.
        print(f"Connection failed ({type(exc).__name__})")
        return 1

    print("WebSocket handshake completed and closed; transcription was not tested.")
    return 0


def main() -> int:
    return asyncio.run(test_connect())


if __name__ == "__main__":
    raise SystemExit(main())
