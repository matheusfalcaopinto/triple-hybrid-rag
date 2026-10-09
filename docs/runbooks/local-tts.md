# Local TTS through ai-local

This integrates the root Pipecat runtime with the public `ai-local` gateway at
`http://127.0.0.1:8000/v1/audio/speech`. It does not modify the ai-local server,
dashboard/control plane, model runtimes, or Twilio configuration. Do not point the
adapter at individual worker ports.

## Model contracts

| `LOCAL_TTS_MODEL` | Canonical model | Modes | Native PCM rate |
| --- | --- | --- | --- |
| `omnivoice` | `k2-fsa/OmniVoice` | auto, clone, design | 24,000 Hz |
| `fish-s2-pro` | `fishaudio/s2-pro` | clone; reference audio **and transcript** required | 44,100 Hz |
| `voxcpm2` | `openbmb/VoxCPM2` | auto, clone, design | 48,000 Hz |
| `qwen3-tts-0.6b-base` | `Qwen/Qwen3-TTS-12Hz-0.6B-Base` | clone; reference audio required | 24,000 Hz |

Canonical model IDs and gateway slot aliases are also accepted. Qwen here is the
**TTS 12Hz 0.6B Base** model, not the Qwen chat or CustomVoice model. Fish and Qwen
Base have no auto/default speaker in this gateway contract. Never silently fall
back to a different model or a cloud provider on configuration/inference failure.

The adapter consumes gateway SSE version 2 with mono signed 16-bit little-endian
PCM. It checks start metadata, sequence, sample offsets, byte/sample counts and
the final completion record. Frames retain their native sample rate; Pipecat's
output transport resamples them for Twilio. OmniVoice is **sentence streaming**;
the other three advertise native incremental streaming. This does not establish
latency, voice quality, or worker readiness for a particular running instance.

The client retains Pipecat sentence aggregation and interruption handling, as
described in the [Pipecat TTS guide](https://docs.pipecat.ai/pipecat/learn/text-to-speech).
It does not implement word timestamps or prove exactly which words a phone caller
heard before an interruption. Speed is fixed to 1.0 because the gateway rejects
other speeds for SSE v2.

## Select a provider in the isolated demo profile

Edit the existing ignored `demo.env.local`, not root `.env`. For example:

```dotenv
TTS_PROVIDER=ai-local
LOCAL_TTS_BASE_URL=http://127.0.0.1:8000/v1
LOCAL_TTS_MODEL=omnivoice
LOCAL_TTS_VOICE_MODE=auto
LOCAL_TTS_LANGUAGE=pt
LOCAL_TTS_API_KEY=
LOCAL_TTS_REFERENCE_AUDIO=
LOCAL_TTS_REFERENCE_TEXT=
LOCAL_TTS_INSTRUCT=
LOCAL_TTS_TIMEOUT_SECONDS=120
```

The gateway is local and normally needs no API key. An optional bearer token can
be supplied through `LOCAL_TTS_API_KEY` if the deployment requires it; do not put
secrets in command arguments or committed examples. Existing installations without
`TTS_PROVIDER` keep Cartesia. To switch back, use `TTS_PROVIDER=cartesia` and supply
its voice/model settings:

```dotenv
TTS_PROVIDER=cartesia
CARTESIA_VOICE_ID=...
CARTESIA_TTS_MODEL=sonic-2
CARTESIA_TTS_SAMPLE_RATE=8000
```

**Only TTS is replaced.** `CARTESIA_API_KEY` and `CARTESIA_STT_MODEL` are still
required for speech recognition. Local TTS does not make the LLM, STT or Twilio
local/offline. `CARTESIA_VOICE_ID` and `CARTESIA_TTS_MODEL` are not required when
using ai-local. The old `CARTESIA_SAMPLE_RATE` name is only a compatibility alias
for Cartesia synthesis; new profiles should use `CARTESIA_TTS_SAMPLE_RATE`.
The full demo still needs its other settings and credentials.

For Fish or Qwen, set `LOCAL_TTS_VOICE_MODE=clone` and
`LOCAL_TTS_REFERENCE_AUDIO` to a readable local WAV/FLAC/MP3/OGG file. Relative
paths resolve against the launch working directory, so launch from the repository
root or use absolute paths. The adapter sends encoded audio, not a path that the
server would need to share. References must be regular files, at most 20 MiB, with
a recognized audio header; URLs, pipes and inline data URIs are not accepted as
configuration inputs. Header validation does not replace server-side decoding.
Use a short sample you are authorized to use; do not
commit private recordings. Set `LOCAL_TTS_REFERENCE_TEXT` to the actual words in
that sample for Fish; it is optional for the other clone-capable models.

Design mode needs `LOCAL_TTS_INSTRUCT` and no reference fields. OmniVoice accepts
the gateway's comma-separated voice tags, for example `female, young adult`;
VoxCPM2 accepts free-form instructions. Only VoxCPM2 permits instructions together
with clone mode. Clear incompatible leftover fields when switching models/modes.

```bash
.venv/bin/python scripts/run_local.py --manual-twilio --demo-env demo.env.local --check-config
```

This remains a **genuinely offline** checker, even for ai-local. Exit 0 means
`offline configuration valid; live services unverified.` It does not contact the
gateway, load models, or write files. `/info` reports the selected TTS provider and
configuration readiness; it is not evidence of successful synthesis.

## TTS-only live smoke test (no calls)

Use `scripts/check_local_tts.py` to exercise the actual adapter without Twilio,
STT, LLM, CRM or root `.env`. This is a **live local inference request**, not an
offline check. The gateway's normal lazy loading may start a worker and consume
GPU memory; the script does not issue admin load/unload/restart operations.

```bash
.venv/bin/python scripts/check_local_tts.py --model omnivoice --timeout 600 --output data/local-tts/omnivoice.wav
.venv/bin/python scripts/check_local_tts.py --model voxcpm2 --timeout 600 --output data/local-tts/voxcpm2.wav
```

For clone-only models, supply an authorized reference and its transcript:

```bash
.venv/bin/python scripts/check_local_tts.py --model fish-s2-pro --voice-mode clone --reference-audio /absolute/path/reference.wav --reference-text "Words spoken in the reference." --timeout 600 --output data/local-tts/fish-s2-pro.wav
.venv/bin/python scripts/check_local_tts.py --model qwen3-tts-0.6b-base --voice-mode clone --reference-audio /absolute/path/reference.wav --timeout 600 --output data/local-tts/qwen3-06b-base.wav
```

The script returns 0 only after complete validated synthesis and WAV writing;
configuration, stream and output failures return 2. Existing output files are
never overwritten: choose a new filename for each run. The default timeout is
120 seconds; the examples allow up to 600 seconds for cold model initialization.
That allowance is for qualification, not an acceptable in-call latency target.

Run models sequentially on the shared GPU. A healthy gateway/model catalog is not
proof that a worker can load or synthesize. Cold startup can exceed a demo's
acceptable wait: warm and qualify the selected model before a real call rather
than making the caller wait for first-time worker initialization. Listen to the
resulting WAV for intelligibility, pronunciation and clipping; nonempty PCM alone
does not prove acoustic quality. Do not weaken stream validation to hide a worker
error or unsupported voice configuration.

Local measurements on 2026-09-12 included a 211-second first-audio wait for Fish
on an initial request, versus 0.91 seconds for one already-warm Qwen request.
These are state-dependent observations, not a comparative benchmark. Switching
models may evict a warm worker. Before a demo, choose one model, synthesize once,
then repeat a short request without switching models and confirm acceptable warm
latency. Stop qualification on timeouts or malformed streams; there is no silent
provider fallback. See the [implementation evidence](../certification/local-tts-adapters-2026-09-12.md).

The installed Pipecat 1.7.0 output path uses a stateful resampler with filter
delay; flushing its output buffer does not explicitly flush the resampler itself.
Native-rate smoke WAVs bypass that conversion. Phone qualification must therefore
check sentence endings, gaps between streamed chunks, interruption recovery and
the saved two-sided recording for clipping or lost tails. The synthetic serializer
tests prove format compatibility, not complete or intelligible phone playback.

After TTS qualification, follow [the standalone call runbook](standalone-demo.md)
for separately authorized tunnel setup, inbound/outbound tests, interruptions,
hangup and two-sided recording inspection.
