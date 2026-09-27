from __future__ import annotations

import math
import struct

from pipecat.frames.frames import InputAudioRawFrame


def synthetic_voice_frame(sample_offset: int) -> InputAudioRawFrame:
    sample_rate = 8000
    audio = bytearray()
    for sample_index in range(sample_offset, sample_offset + 256):
        position = sample_index / sample_rate
        fundamental = 115 + 15 * math.sin(2 * math.pi * 3 * position)
        value = sum(
            (5000 / harmonic**1.2) * math.sin(2 * math.pi * harmonic * fundamental * position)
            for harmonic in range(1, 30)
        )
        value += 3000 * math.sin(2 * math.pi * 700 * position)
        value += 2000 * math.sin(2 * math.pi * 1250 * position)
        audio.extend(struct.pack("<h", int(max(-30000, min(30000, value)))))
    return InputAudioRawFrame(bytes(audio), sample_rate=sample_rate, num_channels=1)


def silence_frame() -> InputAudioRawFrame:
    return InputAudioRawFrame(bytes(512), sample_rate=8000, num_channels=1)
