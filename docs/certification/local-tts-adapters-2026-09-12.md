# Local TTS adapter implementation — 2026-09-12

Status: implemented and exercised against the running ai-local gateway for all
four requested models. Offline root regression and source static gates pass.
Independent code/spec/security review approved its lane; **independent architecture
review is unavailable, so combined merge approval remains open**. No phone-call,
voice-quality or production certification is implied.

## Delivered scope

The root standalone Pipecat runtime can select `TTS_PROVIDER=ai-local` and one of
OmniVoice, Fish S2 Pro, VoxCPM2 or Qwen3-TTS-12Hz-0.6B-Base. A shared streaming
adapter reuses the gateway's common SSE v2 protocol; model-specific rate, alias
and voice-mode contracts are data, not four duplicated HTTP clients.

The serving project at `/mnt/nvme1tb/repos/ai-local` is the authority for the
request contract: `server/tts_api.py`, `server/tts_endpoint.py` and
`server/streaming.py`. Requests use its public `/v1/audio/speech` endpoint, not
individual model-worker ports. No dependency, gateway implementation, dashboard,
control plane, OpenCall engine, Twilio configuration or root credentials were
changed. This is not an OpenCall model-adapter implementation.

- Default TTS remains Cartesia. Local TTS changes neither Cartesia STT nor the LLM.
  The demo example still requires explicit provider/model selection.
- Model IDs are canonicalized. Fish requires clone audio and its transcript;
  Qwen Base requires clone audio. OmniVoice/VoxCPM2 support auto, clone and design
  according to the gateway's constraints. Unsupported combinations fail locally.
- Reference input is a bounded regular audio file, encoded for the gateway;
  arbitrary URLs, server-side paths and inline data-URI configuration bypasses
  are not accepted. Secrets and reference contents are excluded from diagnostics.
- Start metadata, PCM encoding/rate, sequence, offsets, byte/sample counts and
  terminal totals are checked. Malformed, truncated and failed streams surface
  errors; there is no silent model/cloud fallback. Already-delivered valid audio
  cannot be retracted if a later chunk fails.
- Response/client ownership, interruption, overlapping speech contexts and
  cancellation are covered. Pipecat's three-second idle fallback no longer ends
  a context while the bounded local model request is still loading. Completion
  emits the final stop frame; completion of an older context does not close a
  newer response.
- Native mono PCM16 frames enter the existing Pipecat output/recording path.
  The isolated demo checker remains network-free and does not construct providers.
  A separate TTS-only live script writes a native-rate WAV after complete synthesis.

## Fresh offline evidence

Evidence directory: `.omx/context/local-tts-20260912/`. Acceptance tests ran with
a clean environment, guarded real-dotenv access and an isolated network namespace.
Fixture gateways use mocked HTTP; these results are distinct from live evidence
below. Unguarded exploratory worker runs are not used as acceptance evidence.

| Gate | Result | Evidence artifact |
| --- | --- | --- |
| Focused TTS plus demo regressions | 146 passed, 53 warnings | `focused-final-r4.json` |
| Full root suite, no deselections | 1,308 passed, 10 existing skips, 69 warnings | `full-final-r4.json` |
| Canonical root source Ruff: `src tests tool_tests scripts` | Passed | `ruff-canonical-final-r4.json` |
| Canonical mypy: `src scripts tool_tests` | 83 files passed | `mypy-final-r4.json` |
| Additional new adapter/script/test mypy | 7 files passed | `mypy-tests-final-r4.json` |
| Additional new adapter/script/test basedpyright | 0 errors, 0 warnings | `basedpyright-final-r5.json` |
| Independent reviewer regression run before envelope fix | 98 passed; no blocked dotenv reads | `review-localtts-code-final-r3.json` |
| Final protocol suite, including failed HTTP then next-turn recovery | 38 passed | `http-error-recovery-r3.json` |
| Whitespace | Passed | `whitespace-final-r5.json` |
| Protected state/checkpoint | Matches baseline; 14 manifest entries pass | `preservation.json` |

The full suite's 10 skips are unchanged Docker opt-in lanes: frontend proxy (3),
engine cleanup (2), engine integration (2), release images (3). No skips or
deselections were added. The full-run dotenv guard blocked one legacy default
dotenv attempt rather than reading root credentials. Focused tests blocked none.
Warnings include existing Pipecat compatibility API deprecations, also encountered
by new tests; migrating to Pipecat 2 is not part of this change.

The broader `make lint` command uses `ruff check .`, unlike the canonical source
gate documented in `PROJECT_VERIFICATION.md`. It still reports 86 out-of-scope
diagnostics: 82 in historical checkpoint artifacts and four in
`database/migrations/apply_calendar_migration.py` (`ruff-final-r4.json`). Those
files were preserved, not cleaned up to obtain a repository-wide green result.

Regression failures were captured before repairs for configuration isolation,
provider-aware readiness, malformed SSE, lifecycle timing and bounded references.
The coalesced-event regression separately demonstrated why the size limit must
apply per SSE event, not per HTTP read. Early terminal-error tests incorrectly
required retracting already-streamed valid audio; that test oracle was corrected
to assert an error and stream closure without treating partial synthesis as a
successful WAV. It is not counted as proof of a production defect.

A final RED/GREEN boundary check (`gateway-envelope-red.json`, followed by
`focused-final-r3.json`) confirms a 1 MiB raw PCM chunk is accepted after base64
expansion. The gateway accounts for raw bytes; the client now allows a bounded
2 MiB encoded event rather than rejecting valid larger sentence envelopes.

A subsequent live OmniVoice attempt (`live-omnivoice-release.json`) exposed a
second lifecycle defect: an upstream error before any PCM left Pipecat's audio
context open until the long idle/request deadline. The request eventually failed
after 600 seconds even though network activity had ended. Existing failure tests
checked the error result, not prompt completion. The new latency regression
(`http-error-completion-red.json`) reproduced a four-second wait for an immediate
mocked 503 with a three-second deadline. The adapter now explicitly marks its
HTTP generator complete even when it only yields an error; it does not use
Pipecat's asynchronous WebSocket audio convention. The base turn hook still owns
ordering and final context closure. `http-error-completion-green.json` passes
39 focused cases, including prompt error completion. A further real-pipeline
regression verifies that a mocked pre-audio 503 stops the failed context, allows
the next turn to synthesize and leaves no new owned task pending
(`http-error-recovery-r3.json`, 38 protocol cases). A new actual OmniVoice run
then succeeded (`live-omnivoice-qualified.json`). The failed attempt remains in
the evidence; the underlying upstream error was not diagnosed or fixed by
modifying ai-local.

## Real local inference evidence

Each request ran the actual adapter in a minimal Pipecat pipeline against
`127.0.0.1:8000`. The smoke runner blocked non-loopback network access, root dotenv
reads and unrelated application-settings imports. Gateway-managed lazy worker
loading was allowed; no administrative load/unload/restart calls were made.

All four final runs match the final adapter, configuration and smoke-script source
hashes. WAV headers and PCM were inspected: mono, 16-bit, non-silent, correct native
rates and no full-scale PCM samples. This is structural evidence, not a listening
assessment or a guarantee of intelligibility/absence of acoustic clipping.

| Model / exercised mode | WAV duration | First audio in this run | Sample under ignored `data/local-tts/` |
| --- | --- | --- | --- |
| OmniVoice / auto | 3.140 s at 24 kHz | 46.03 s | `omnivoice-qualified-20260912.wav` |
| Fish S2 Pro / clone | 3.158 s at 44.1 kHz | 168.07 s | `fish-qualified-20260912.wav` |
| VoxCPM2 / auto | 2.400 s at 48 kHz | 75.82 s | `voxcpm2-qualified-20260912.wav` |
| Qwen3 0.6B Base / clone | 3.360 s at 24 kHz | 77.08 s | `qwen-qualified-20260912.wav` |

Evidence: `live-omnivoice-qualified.json`, `live-fish-qualified.json`,
`live-voxcpm2-qualified.json`, `live-qwen-qualified.json`, and
`wav-inspection-qualified.json`.
The first-audio measurements include gateway queueing, any worker initialization
and synthesis; these were not controlled warm-inference benchmarks. An earlier
warm Qwen request took 0.91 seconds (`live-qwen-final.json`); an initial Fish request took 211.04
seconds (`live-fish-initial.json`). Those earlier artifacts used earlier source
revisions and are retained only as historical observations, not final-source proof.

Fish and Qwen used the generated OmniVoice sample
`omnivoice-initial-20260912.wav`, with its requested Portuguese transcript, as a
synthetic reference. No person's recording or credentials were supplied. Design
modes and OmniVoice/VoxCPM2 clone modes have offline contract validation but were
not all synthesized live in this pass.

## Changed files and simplifications

| Files | Change |
| --- | --- |
| `src/voice_agent/services/local_tts.py` | Shared SSE v2 Pipecat service with lifecycle/resource ownership |
| `src/voice_agent/services/local_tts_config.py` | Pure model/mode validation, bounded references and request contract |
| `src/voice_agent/services/__init__.py` | Lazy existing EvolutionClient export avoids unrelated settings/provider imports |
| `src/voice_agent/config.py`, `bot.py`, `app.py` | TTS selection, pipeline wiring and provider-aware configuration readiness |
| `scripts/run_local.py` | Offline local-TTS validation and redacted summary |
| `scripts/check_local_tts.py` | Isolated live TTS smoke; exclusive WAV creation and explicit failures |
| `.env.example`, `demo.env.example` | Secret-free selection fields; no active credentials populated |
| `tests/test_local_tts_service.py`, `test_local_tts_protocol.py` | Model contracts, strict streams, deadlines and interruption regressions |
| `tests/test_local_tts_integration.py`, `test_local_tts_smoke.py` | Demo isolation, pipeline/serializer/recording and CLI behavior |
| `docs/runbooks/local-tts.md`, `standalone-demo.md`, this report | Operation and bounded evidence handoff |

## Preservation and review boundary

Pre-edit Git status, installed dependency versions and changed-file before-images
are recorded in the evidence directory. Installed versions were Pipecat 1.7.0,
httpx 0.28.1, Pydantic 2.13.4 and pytest 9.1.1. Root `.env`, `pyproject.toml`,
`uv.lock` and the staged index match the baseline. The 14-file simulation
authorization manifest still passes. Captured ai-local `server`, `workers` and
`config` Python/YAML hashes are unchanged. This is scoped preservation, not a
whole-filesystem backup. The paused checkpoint certification was not rewritten;
there were no commits, resets, stashes or dependency installs.

`source-hashes.json` and `stabilization.diff` identify this task's delta against
its before-images rather than attributing the repository's large existing dirty
HEAD diff to this task. Live WAVs are generated ignored artifacts, not call
recordings or committed assets.

The independent code-reviewer cleared its code/spec/security lane after fixes to
lifecycle timing, reference validation, logging and test typing. It then reviewed
the raw-PCM/base64 envelope fix, the no-audio HTTP completion repair and the
failed-HTTP/next-turn recovery regression. It confirmed final service hash
`0da7bb945555ceff6cb21a96af31d0e8dd073b18ca2496270cde25eb9975ad75`.
No remaining findings were reported in that lane; see `independent-review.md`
in the evidence directory. The separate architect role failed
because its installed model preset is unsupported on this account. Under the
`code-review` skill, the required independent architecture review is unavailable:
**combined review remains REQUEST CHANGES solely for the missing review lane**,
not a claim of a remaining identified code defect. Author review is not substituted.

## Remaining demo qualification

1. Follow the [local TTS runbook](../runbooks/local-tts.md): select one model,
   prewarm it, then measure a second request without switching models. Shared-GPU
   eviction can make the next request cold again. A 600-second startup allowance
   does not make multi-minute waits suitable for conversation.
2. Listen to the native WAV, then separately qualify STT, LLM and live telephony.
   The [standalone call runbook](../runbooks/standalone-demo.md) covers calls,
   interruptions, tools, hangup and two-sided recording inspection.
3. Check sentence endings and chunk gaps through the real phone output. Installed
   Pipecat 1.7.0 uses a stateful resampler whose filter tail is not explicitly
   flushed at the utterance boundary. Output-buffer flushing is not resampler
   flushing. Synthetic tests establish native-format/serializer compatibility,
   not complete acoustic playback. This upstream transport risk was not repaired
   by changing dependencies or inserting another resampling layer here.
4. Obtain the missing independent architecture review before treating this as
   merge-approved. Dashboard/OpenCall integration, production certification and
   broad unfinished development remain outside this root-runtime adapter slice.
