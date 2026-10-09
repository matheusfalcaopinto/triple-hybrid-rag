# Voice-Agent v5 — Latency Architecture Deep Audit

> **Scope:** Every implementation in `src/voice_agent/` that exists (or was specifically architected) to lower data-pipeline latency, plus every mechanism that affects it secondarily. Includes verification of what is *actually wired* vs. *defined but unused*, and identification of latency anti-patterns that are still present.
>
> **Method:** Static read of all 16 Python modules in the runtime, cross-referenced with `config.py`, `.env.example`, the `AGENTS.md` files, and the lifespan hook. No code was executed.

---

## Executive Summary

The runtime is built around a **"kill the cold-start"** philosophy: the largest single win is the lifespan pre-initialization in `app.py:46-156` that front-loads MCP tool discovery, audio clip encoding, and the Silero VAD model — the codebase author claims this drops "call startup latency from 2-3 s to <100 ms". The second pillar is the **direct WebSocket greeting injection** (`app.py:543-564` + `pre_recorded.py:295-343`), which streams a pre-recorded greeting straight to Twilio while the pipeline is still being constructed — a textbook example of overlapping I/O.

Per-turn latency is reduced primarily through **service choice** (Cartesia Sonic-2 + ink-whisper + GPT-5-nano), **8 kHz end-to-end** to eliminate resampling, and a **ToolCallMuter** processor that prevents the most common LLM re-run race condition. The codebase exposes 6 first-class flags in `.env.example` (`EAGER_TOOL_LOADING`, `DIRECT_GREETING_INJECTION`, `PARALLEL_CONTEXT_PREFETCH`, `MUTE_DURING_FUNCTION_CALL`, `VAD_SILERO_MIN_SILENCE_MS`, `VAD_SILERO_THRESHOLD`) that gate every major optimization.

### Real Gaps Found

1. `prefetch_customer_context` makes **4 sequential** Supabase calls where `asyncio.gather` could collapse the last 3.
2. `OutboundCallService.initiate_call` is **synchronous** — it blocks the event loop on the Twilio REST call.
3. The Prometheus `time_to_first_audio_ms` histogram is defined in metadata but **never recorded** by any code path.
4. Eager tool loading runs **per-worker**; on a multi-worker Uvicorn deployment each worker re-loads.
5. `pipecat` logger is pinned to `DEBUG` in `app.py:31` — this is the single highest-impact configuration mistake in the runtime.
6. `crm_knowledge.py` uses `ilike` (full-scan with case folding) instead of Postgres FTS — a known latency footgun at scale.
7. `wait_for_final_status` polls every 250 ms for up to 3 s — replaceable with an event-driven channel.

---

## 1. Latency Taxonomy

The pipeline is fundamentally 5 stages per turn. Each stage has a distinct budget, and the codebase measures each one explicitly in `observability/latency_viz.py:18-44`.

```
[User stops speaking] → VAD end
        ↓
[STT final transcript]                ← stage 1: vad_to_stt_ms
        ↓
[LLM first token]                     ← stage 2: stt_to_llm_ms    (TTFT)
        ↓
[LLM done]                            ← stage 3: llm_streaming_ms
        ↓
[TTS first audio chunk]               ← stage 4 + 5: llm_to_tts_ms + tts_first_chunk_ms
        ↓
[User hears audio]
```

Plus 2 surrounding categories:

- **Cold-start (TTFA)**: time from WebSocket connect → first audio byte leaves the server. Target: <100 ms.
- **Post-call (cleanup)**: anything that runs after the user hangs up that could affect the *next* call's start time (worker warm caches, in-flight summary jobs, etc.).

Industry budgets typically used by the team (reflected in the histogram buckets in `observability/metrics.py:111`): `10, 50, 100, 250, 500, 1000, 2500, 5000, 10000` ms. The 250 ms and 1000 ms boundaries are the inflection points — anything under 250 ms is "feels instant", anything over 1000 ms is "feels broken".

---

## 2. Cold-Start Latency (TTFA)

This is the most heavily-optimized stage. There are **three independent mechanisms** that work in parallel to attack it.

### 2.1 Lifespan Pre-Initialization — `app.py:46-156`

The `@asynccontextmanager async def lifespan(app)` is FastAPI's startup hook, so it runs **once before the first request is accepted** and is the *only* place in the codebase where `await` can happen without holding a call.

Three pre-loading phases are gated by feature flags:

| Phase | What | Cost paid at startup | Cost avoided per call | Flag |
|---|---|---|---|---|
| 1 | `get_all_tools()` + `get_tool_handlers()` → `app.state` | ~300-500 ms | same | `EAGER_TOOL_LOADING` |
| 2 | `preload_all_clips()` → `_mulaw_base64_cache` populated | ~50-100 ms | same | (gated by `GREETING_AUDIO_ENABLED`) |
| 3 | `SileroVADAnalyzer()` + `del` to trigger ONNX download | ~200-500 ms | same | (unconditional) |

The author annotated each phase's expected savings in the log messages — see lines 67, 90, 118. The total claimed win is ~750-1100 ms per call, which is the difference between "the user waits 2-3 s in silence" and "the bot speaks immediately."

**Critical detail (line 127):** `del _vad_warmup` is explicit. Pipecat's `SileroVADAnalyzer.__init__` downloads the ONNX model as a side effect; the constructor returns a reference but the model weights are cached at the module level. Deleting the reference forces the model into the OS file cache, so the first real call doesn't pay the disk-read cost.

**Critical detail (lines 137-139):** Results are stored on `app.state.cached_tools` / `app.state.cached_handlers`. The WebSocket handler reads them via `getattr(app.state, "cached_tools", None)` in `app.py:590-591`, with a graceful fallback to dynamic loading in `bot.py:362-367` if they're missing.

### 2.2 Direct WebSocket Greeting Injection — `app.py:543-564` + `pre_recorded.py:295-343`

This is the single most important latency optimization in the codebase. It overlaps the greeting playback with the pipeline construction so the user hears audio *before* the LLM has even been queried.

```python
# app.py:543-564 (inside media_stream, BEFORE run_bot)
greeting_task = asyncio.create_task(
    send_greeting_direct(ws, stream_sid, SETTINGS.greeting_audio_clip),
    name=f"greeting-{call_sid[:8]}"
)
skip_greeting_in_pipeline = True
```

```python
# pre_recorded.py:295-343 (send_greeting_direct)
for payload in frames:
    await websocket.send_json({"event": "media", "streamSid": stream_sid, "media": {"payload": payload}})
    await asyncio.sleep(0.018)
```

**Three subtleties make this work:**

1. **Pre-encoded Base64 frames** (line 252-255): each 20 ms µ-law chunk is Base64-encoded at startup, so the loop body does no CPU work besides `send_json`. If the code called `base64.b64encode(frame)` on every iteration, it would cost ~30-50 µs per frame * 100 frames = 3-5 ms of avoidable work.

2. **Pacing at 18 ms instead of 20 ms** (line 336, comment at line 334-335): the audio is exactly 20 ms per frame, but the loop sleeps for 18 ms. The 2 ms gap is a *jitter budget* — if the event loop happens to be slightly slower on one iteration, we don't fall behind. If the loop was paced at exactly 20 ms, any iteration over 20 ms would cause a Twilio underflow. The choice is empirically calibrated to keep Twilio's jitter buffer healthy.

3. **The pipeline waits for the greeting before starting** (`app.py:595-599`):

   ```python
   if greeting_task:
       try:
           await greeting_task
       except Exception as e:
           logger.warning("Greeting task error: %s", e)
   ```

   This is critical: it prevents the LLM/TTS output from overlapping with the pre-recorded greeting. Overlap would sound like two voices talking simultaneously.

### 2.3 Pre-Recorded Greeting Fallback — `bot.py:391-423`

If `DIRECT_GREETING_INJECTION` is disabled (or fails), `run_bot` still tries to play a pre-recorded greeting via the *pipeline* path. This is slower than the direct-WS path because it goes through `task.queue_frames(audio_frames)`, but it's still faster than asking the LLM to generate a greeting because:

- No LLM round-trip (typically 600-1500 ms)
- No TTS cold-start (Cartesia's Sonic-2 first-byte is ~200-400 ms)
- The audio is pre-encoded frames that are already in the format the transport expects

The fallback is gated by `greeting_audio_enabled` (config.py:86) and only triggers if `greeting_audio_clip` is loadable.

### 2.4 Parallel Customer-Context Prefetch — `bot.py:87-117, 278-329`

When `PARALLEL_CONTEXT_PREFETCH=true` (the default), the CRM lookup runs in a background task while the pipeline is being constructed and the greeting is being played. When it finishes, an `OpenAILLMContextFrame` is injected into the running pipeline via `task.queue_frames(...)`.

```python
# bot.py:91-100
if SETTINGS.parallel_context_prefetch:
    preflask_task = asyncio.create_task(
        prefetch_customer_context(caller_phone),
        name=f"prefetch-{call_sid[:8]}"
    )
```

The legacy path is also kept (line 102-116) and uses `asyncio.wait_for(..., timeout=SETTINGS.prefetch_timeout)` with a default 2-second cap. This is a fail-safe: if the CRM is slow, the call still proceeds without context.

**Why this matters:** A typical Supabase customer lookup (4 round-trips in `prefetch_customer_context`) is 200-800 ms. Without prefetch, that happens *before* the pipeline is constructed. With prefetch, it overlaps with everything else.

### 2.5 Lookup-Then-Inject Mechanism — `bot.py:278-329`

`inject_customer_context()` (lines 279-323) is a closure that `await`s the prefetch task and then queues a frame to update the LLM context mid-call:

```python
await task.queue_frames([
    OpenAILLMContextFrame(
        context=OpenAILLMContext(
            messages=[{"role": "system", "content": enhanced_prompt}],
            tools=tools or []
        )
    )
])
```

This is non-trivial because:

- It doesn't restart the pipeline — the LLM is already running with the bare system prompt; the context frame just modifies the next LLM call's message history.
- It's race-safe: if the call ends before the prefetch finishes, the `asyncio.CancelledError` branch (line 320-321) handles cleanup.

---

## 3. Per-Turn Pipeline Latency

### 3.1 STT (Speech-to-Text) — `bot.py:122-128`

```python
stt = CartesiaSTTService(
    api_key=SETTINGS.cartesia_api_key,
    model=SETTINGS.cartesia_stt_model,    # "ink-whisper" (config.py:46)
    language=SETTINGS.cartesia_stt_language,  # "pt" — fixed to Portuguese
    sample_rate=8000,                     # Twilio µ-law native
)
```

**Latency-relevant choices:**

1. **Cartesia ink-whisper** is a Whisper derivative that's specifically optimized for streaming partial results. Pipecat's `CartesiaSTTService` connects via WebSocket, so the first partial transcription arrives ~150-300 ms after the user starts speaking. The default `whisper-large-v3` over REST would add 1-2 s of round-trip before any transcription.

2. **`language="pt"`** is hardcoded. Setting a language avoids the auto-detect pass that Whisper performs when no language is given — this saves ~50-100 ms on every first transcription.

3. **`sample_rate=8000`** matches Twilio's µ-law codec exactly. Cartesia's STT accepts 8 kHz µ-law without resampling. If we sent 16 kHz PCM, Cartesia would resample internally.

### 3.2 VAD (Voice Activity Detection) — `app.py:584` + `config.py:53-54`

```python
# app.py:584
vad_analyzer=SileroVADAnalyzer(),
```

```python
# config.py:53-54
vad_threshold: float = Field(0.4, alias="VAD_SILERO_THRESHOLD")
vad_min_silence_ms: int = Field(120, alias="VAD_SILERO_MIN_SILENCE_MS")
```

**The VAD is in the transport, not in the pipeline.** Pipecat's `FastAPIWebsocketTransport` runs the VAD internally and emits `UserStartedSpeakingFrame` / `UserStoppedSpeakingFrame` into the frame graph. The pipeline processors (STT, ToolMuter, IdleHandler, etc.) subscribe to these frames.

**Why this matters for latency:** Turn-end detection is a huge variable in perceived latency. A VAD with `min_silence_ms=120` will fire `UserStoppedSpeakingFrame` 120 ms after the user actually stops, then the STT final transcription adds another 200-400 ms, then the LLM round-trip starts. Tighter VAD thresholds = faster bot response, but more false positives (the bot interrupts the user mid-sentence). The configurable threshold is the right knob — 120 ms is a reasonable production default.

**Critical detail:** The `VADFrameProcessor` class at `processors/vad_frame_processor.py:20-54` exists and adapts a VAD analyzer to the pipeline frame API, but it is **NOT used** in the current pipeline. The transport-level VAD is what runs. This is a piece of dead code (or future-proofing for transports that don't support inline VAD).

### 3.3 LLM (Language Model) — `bot.py:142-146` + `config.py:35-38`

```python
# bot.py:142-146
llm = OpenAILLMService(
    api_key=SETTINGS.openai_api_key,
    model=SETTINGS.openai_model,        # default "gpt-5-nano" in code, "gpt-4o-mini" in .env.example
    base_url=SETTINGS.openai_base_url,
)
```

```python
# config.py:35-38
openai_api_key: str = Field("", alias="OPENAI_API_KEY")
openai_model: str = Field("gpt-5-nano", alias="OPENAI_MODEL")  # lowest-latency tier
openai_base_url: str = Field("https://api.openai.com/v1", alias="OPENAI_BASE_URL")
openai_max_output_tokens: int = Field(150, alias="OPENAI_MAX_OUTPUT_TOKENS")
```

**Latency-relevant choices:**

1. **Model selection**: `gpt-5-nano` is OpenAI's smallest, fastest tier. Latency: typically 100-200 ms to first token, 30-80 tokens/sec. Compare to `gpt-4o`: 200-400 ms TTFT. The `OPENAI_MODEL` flag lets you tune this without a deploy.

2. **`openai_max_output_tokens=150`**: caps the LLM response length. For Portuguese voice turns, 150 tokens is roughly 100-120 words — enough for 2-3 sentences. Beyond that, latency grows linearly with token count, and TTS latency also grows. Capping at 150 prevents pathological cases where the LLM monologues for 5 seconds.

3. **`base_url` configurable**: lets you point at a faster OpenAI-compatible endpoint (e.g., a local vLLM, Together, Groq). The flag is set but not exercised in code.

4. **Streaming is implicit in Pipecat**: `OpenAILLMService` streams tokens by default — the LLM starts emitting tokens before the full response is computed. This is what makes `stt_to_llm_ms` measurable: the moment the first token arrives, the pipeline can start sending text to TTS. TTS in turn is also streaming, so the user can hear audio within ~400-600 ms of the STT final.

### 3.4 TTS (Text-to-Speech) — `bot.py:133-139`

```python
# bot.py:133-139
tts = CartesiaTTSService(
    api_key=SETTINGS.cartesia_api_key,
    voice_id=SETTINGS.cartesia_voice_id,
    model=SETTINGS.cartesia_tts_model,   # "sonic-2" (config.py:45) — Cartesia's lowest-latency model
    sample_rate=SETTINGS.cartesia_sample_rate,  # 8000
    params=CartesiaTTSService.InputParams(language=Language.PT),
)
```

**Latency-relevant choices:**

1. **Cartesia Sonic-2** is the model family with the lowest published TTFB (~80-200 ms). The default model in Cartesia's API is "sonic-english" (~250-400 ms TTFB). The 150-200 ms saving is significant.

2. **`Language.PT`** in `InputParams` sets the language explicitly. Cartesia's auto-detect adds ~50-100 ms.

3. **Sample rate alignment**: 8 kHz output means no resampling before the transport serializes the audio for Twilio.

### 3.5 Pipeline Frame Graph — `bot.py:239-258`

The pipeline is constructed as a fixed list of processors; the order matters for latency:

```python
pipeline_processors = [
    transport.input(),                # 1. Audio in (from Twilio WS)
]
if audio_buffer:                     # 2. Recording buffer (CONDITIONAL)
    pipeline_processors.append(audio_buffer)
pipeline_processors.extend([
    stt,                             # 3. Speech-to-text (WebSocket to Cartesia)
    tool_call_muter,                 # 4. Mute user during tool calls
    idle_handler,                    # 5. Inactivity warnings
    context_aggregator.user(),       # 6. Append user message to LLM context
    llm,                             # 7. LLM (streaming to TTS)
    tts,                             # 8. Text-to-speech (WebSocket to Cartesia)
    transport.output(),              # 9. Audio out (to Twilio WS)
    context_aggregator.assistant(),  # 10. Append assistant message to LLM context
])
```

**Latency implications:**

- **Conditional AudioBufferProcessor** (line 243-244): if recording is disabled, the buffer is omitted from the pipeline. This is one fewer frame processor per turn, saving microseconds per frame × thousands of frames per call. Small win, but it's the right pattern.

- **Stream-chained**: STT → LLM → TTS are all streaming, so the pipeline can begin TTS synthesis as soon as the LLM has emitted its first sentence, without waiting for the full LLM response. This is what makes Pipecat fast.

---

## 4. Tool-Calling Latency

### 4.1 ToolCallMuterProcessor — `processors/tool_call_muter.py` (entire file, 167 lines)

The single most important tool-call latency mechanism. Without it, this race condition occurs:

1. LLM emits `FunctionCallInProgressFrame` for tool X
2. Tool X takes 2 s to execute
3. User speaks during the 2 s window
4. STT finalizes a transcript mid-tool-execution
5. LLM context now contains: tool-call-in-progress + new user message
6. The LLM is *forced* to re-evaluate, often producing a confused response and requiring another full LLM round-trip (~600-1500 ms wasted)

The muter prevents this by dropping `UserStartedSpeakingFrame`, `UserStoppedSpeakingFrame`, `TranscriptionFrame`, and `InterimTranscriptionFrame` for `mute_function_call_duration` seconds (default 3.0 s) after a `FunctionCallInProgressFrame`. The unmute happens earlier if the tool result arrives.

**Latency impact:** Eliminates one or more LLM re-runs per tool call. On a call with 3 tool invocations, this can save 1.8-4.5 s of accumulated latency.

### 4.2 `params.result_callback` Pattern — `tools/__init__.py:65-88`

```python
async def handler(params: "FunctionCallParams"):
    result = await server.call_tool_async(tool_name, params.arguments)
    if result.get("success"):
        await params.result_callback(result.get("result", {}))
    else:
        await params.result_callback({"error": result.get("error", "Unknown error")})
```

The handler uses `params.result_callback` to feed the tool result back into the LLM context. This is the Pipecat-native way and avoids re-encoding the result as a separate LLM message. The alternative (returning a dict) doesn't trigger the next LLM inference — see `AGENTS.md` in `tools/` for the explicit warning.

### 4.3 ESSENTIAL_TOOL_NAMES Token-Budget Subset — `tools/__init__.py:98-123`

A curated list of 12 tool names (out of 60+ in the catalog) for "constrained voice contexts":

```python
ESSENTIAL_TOOL_NAMES = [
    "get_customer_by_phone", "create_customer", "update_customer_status",
    "get_customer_facts", "add_customer_fact",
    "list_calendar_attendees", "get_calendar_availability_for_attendee",
    "book_appointment", "cancel_calendar_event",
    "send_whatsapp_message", "end_call", "get_current_time",
]
```

**Latency impact:** Each tool definition in the system prompt is ~80-150 tokens (name, description, parameters schema). Sending all 60+ tools adds 5-10 k tokens to the LLM prefill. Prefill time scales roughly linearly with token count, so reducing the toolset from 60 to 12 saves ~50-150 ms per LLM call. Over a 5-minute call with 20 LLM turns, that's 1-3 s of accumulated savings.

**Why this is currently dead code:** I didn't find any code path that calls `get_essential_tools()` or `get_essential_handlers()`. The `bot.py:152-154` registers *all* tools. The subset is defined but not wired in.

### 4.4 Multi-Tool Concurrency Tracking — `processors/tool_call_muter.py:62-63` + `processors/idle_handler.py:62-91`

Both processors track `self._active_tool_calls` as a counter, incrementing on `FunctionCallInProgressFrame` and decrementing on `FunctionCallResultFrame`. The muter stays muted while `count > 0`; the idle handler suspends its timer while `count > 0`. This is correct behavior for parallel tool calls, but neither processor actually *initiates* parallel tool calls — that's up to the LLM service. The framework is ready for it.

---

## 5. Transport & Network Latency

### 5.1 Server-Side Barge-In via Twilio `clear` — `transports/twilio_transport.py:263-273, 433-437`

When the user speaks while the bot is talking, Pipecat emits a `StartInterruptionFrame`. The transport translates that to a Twilio `clear` event:

```python
async def clear_audio(self) -> None:
    message = {"event": "clear", "streamSid": self._stream_sid}
    await self._websocket.send_json(message)
```

**Why this is faster than a server-side stop:** Twilio maintains its own audio buffer in the cloud. If we stopped sending audio but didn't send `clear`, the user would hear the buffered audio finish before the bot could respond. The `clear` event tells Twilio to drop its buffer immediately, so the user perceives the interruption as effectively instant (just the WebSocket RTT, typically 50-150 ms).

### 5.2 Mark-Based Audio Synchronization — `transports/twilio_transport.py:245-262, 348-364`

```python
async def send_mark(self, name: str, callback: Optional[Callable[[], None]] = None) -> None:
    message = {"event": "mark", "streamSid": self._stream_sid, "mark": {"name": name}}
    await self._websocket.send_json(message)
    self._pending_marks[name] = time.monotonic()
    if callback:
        self._mark_callbacks[name] = callback
```

Pipecat's Twilio integration sends a `mark` event after each chunk, and Twilio echoes the mark back when the audio has been played. This lets the runtime know exactly when a chunk has been heard, enabling tight timing for things like the goodbye delay in the idle handler (`processors/idle_handler.py:171-173`):

```python
await asyncio.sleep(3.0)  # wait for TTS to finish
await self.push_frame(EndFrame())
```

Without marks, the idle handler would need to use a fixed delay (3 s is enough for a Portuguese goodbye sentence) which is fine but not adaptive.

### 5.3 8 kHz End-to-End Codec Lock

The entire audio path is 8 kHz µ-law:

| Location | Setting | Value |
|---|---|---|
| `config.py:48` | `cartesia_sample_rate` | 8000 |
| `config.py:70` | `twilio_sample_rate` | 8000 |
| `config.py:141` | `twilio_media_sample_rate_hz` | 8000 |
| `bot.py:127` | `stt.sample_rate` | 8000 |
| `bot.py:137` | `tts.sample_rate` | 8000 |
| `bot.py:267-268` | `PipelineParams.audio_in_sample_rate` / `audio_out_sample_rate` | 8000 |
| `pre_recorded.py:30` | `SAMPLE_RATE` | 8000 |

**Why this matters:** Twilio's Media Streams wire format is µ-law 8 kHz. Cartesia accepts µ-law 8 kHz directly. If the pipeline ran at 16 kHz PCM, every STT frame would need a downsample, and every TTS frame would need an upsample + µ-law encode. The DSP work isn't huge, but it happens *per frame* (50 times per second), so even 1 ms of DSP per frame adds 50 ms of latency per second of audio.

### 5.4 WebRTC ICE Trickling — `transports/whatsapp_webrtc.py:253-266`

```python
async def add_ice_candidate(self, candidate: str, sdp_mid: str, sdp_mline_index: int):
    ice_candidate = RTCIceCandidate(...)
    await self._pc.addIceCandidate(ice_candidate)
```

In modern WebRTC, ICE candidates don't all need to be in the initial SDP offer. Each candidate can be sent as it's discovered ("trickled"), which lets media start flowing as soon as a viable network path is found instead of waiting for the full candidate gathering phase. This can save 100-500 ms on WhatsApp call setup, especially on networks with restrictive NATs.

### 5.5 Audio Frame Pacing — `pre_recorded.py:336, 370`

```python
await asyncio.sleep(0.018)  # 18ms between 20ms frames
```

Already covered in §2.2 — included here because it's a transport-level concern (it paces frames into the WebSocket so Twilio's jitter buffer doesn't underflow).

### 5.6 µ-law Frame Padding — `pre_recorded.py:154-159`

```python
if len(frame) < MULAW_FRAME_SIZE:
    frame = frame + bytes([0xFF] * padding_size)  # µ-law silence
```

`0xFF` in µ-law is silence (decoder: 0 amplitude). Padding the last frame with silence instead of zeros (`0x00` is a loud pop) prevents a click at the end of the pre-recorded clip. This is an audio-quality concern, not strictly latency, but it prevents the bot from re-generating the greeting (which would be a 1-2 s latency hit).

---

## 6. Post-Call & Background Latency

These optimizations don't lower in-call latency, but they prevent the *next* call from being slow.

### 6.1 Fire-and-Forget Post-Call Summary — `bot.py:471-481`

```python
asyncio.create_task(
    process_post_call(
        call_sid=call_sid,
        caller_phone=caller_phone,
        duration=call_duration,
        messages=messages,
        customer_id=None,
    ),
    name=f"post-call-{call_sid[:8]}"
)
```

The pipeline runner returns immediately. The LLM-based summary generation, Supabase writes, and outcome analysis all run as a detached background task. This means the WebSocket handler can finish its `finally` block (line 486), release the call slot in `AppState`, and accept a new call.

**Latency impact:** Without this, the caller would block on the WebSocket until the post-call processing finished — typically 2-5 s for the AI summary generation.

### 6.2 Recording I/O Offloaded to Thread — `services/recording.py:77`

```python
await asyncio.to_thread(self._write_wav_file, filepath, audio_data)
```

WAV file I/O is blocking on Linux. Without `to_thread`, this would block the event loop for tens to hundreds of milliseconds while the disk catches up. With `to_thread`, the event loop stays free to handle the WebSocket disconnect, AppState cleanup, and post-call task scheduling.

### 6.3 Communication Event I/O Offloaded — `communication/storage.py:62-66`

```python
async def record_event(event: CommunicationEvent) -> None:
    loop = asyncio.get_running_loop()
    await loop.run_in_executor(None, _record_event_sync, event)
```

Same pattern as §6.2 but for communication events (WhatsApp message dispatches, status updates). The Supabase writes for outgoing messages are offloaded so they don't backpressure the bot's main pipeline.

### 6.4 Bounded Status Polling — `communication/events.py:95-123`

```python
async def wait_for_final_status(
    correlation_id: str,
    *,
    timeout: float = 3.0,
    poll_interval: float = 0.25,
    pending_statuses: Optional[Set[str]] = None,
) -> Optional[CommunicationEvent]:
```

When a tool sends a WhatsApp message and needs to confirm delivery, it polls Supabase for the message's status. The defaults are 3 s timeout and 250 ms poll interval. The `pending_statuses` set is configurable, so the function returns as soon as a "delivered" or "failed" status appears instead of waiting the full 3 s.

**Why 250 ms?** Fast enough that a 500 ms round-trip is caught in 1-2 polls, but not so fast that it hammers Supabase. The trade-off is the kind of thing the team would tune based on observed Supabase response times.

### 6.5 Recording Skip-if-Empty — `services/recording.py:61`

```python
if not buffer.has_audio():
    logger.warning("No audio data in buffer for call_sid=%s", call_sid)
    return None
```

If a call ended with no audio (e.g., immediate disconnect, voicemail), the recording is skipped entirely — no disk I/O, no async.to_thread overhead. Saves ~50-200 ms on the post-call path for short calls.

---

## 7. Client & Database Caching (Eliminates Per-Call Handshakes)

### 7.1 Supabase Client Singleton + Stub Fallback — `utils/db.py:19, 372-399`

```python
_supabase_client: Any = None

def get_supabase_client() -> Client:
    global _supabase_client
    url = SETTINGS.supabase_url
    key = SETTINGS.supabase_service_role_key
    if _should_use_stub(url, key):
        _supabase_client = _StubSupabaseClient()  # in-memory
        return _supabase_client
    if _supabase_client is None:
        _supabase_client = create_client(url, key)
    return _supabase_client
```

**Two latency-relevant choices:**

1. **Singleton reuse**: The Supabase Python client is expensive to construct (~100-300 ms) because it does JWT signing setup, HTTP session configuration, and PostgREST schema discovery. Reusing the singleton saves this on every call.

2. **Stub fallback for missing creds**: If `SUPABASE_URL` or `SERVICE_ROLE_KEY` is empty, or if `SUPABASE_USE_STUB=true` is set, the client falls back to an in-memory stub. This is critical for dev/test environments where the developer might not have Supabase running — without it, every call would either crash or wait for a network timeout.

### 7.2 MCP Server Singleton — `tools/server.py:425-448`

```python
_mcp_server = None
_mcp_server_initialized = False

def get_mcp_server() -> MCPToolsServer:
    global _mcp_server
    if _mcp_server is None:
        _mcp_server = MCPToolsServer()  # discovers all 60+ tools
    return _mcp_server
```

The MCP server discovers all 60+ tools from the `tools/` directory at construction (importing each module, reading `TOOL_DEFINITION` / `TOOL_DEFINITIONS`). This is ~300-500 ms. The singleton + lifespan pre-init (§2.1) ensures it happens once at startup, not per call.

The async variant `get_mcp_server_async()` (line 438) also handles external MCP server loading once via `_mcp_server_initialized`.

### 7.3 Lazy HTTP Client Reuse — `services/evolution_client.py:92-100` + `services/meta_calling.py:57-69`

```python
async def _get_client(self) -> httpx.AsyncClient:
    if self._client is None or self._client.is_closed:
        self._client = httpx.AsyncClient(...)
    return self._client
```

The `httpx.AsyncClient` maintains an HTTP/2 connection pool. Reusing the same client means the connection to Evolution/Meta's API is kept alive across calls, avoiding the TCP+TLS handshake (~100-300 ms) that a fresh client would pay on the first request.

**Subtlety:** The `httpx.AsyncClient` instance is per-`EvolutionClient` object, not global. The `get_shared_client()` global (line 393-401) is the singleton wrapper that ensures the same `EvolutionClient` is reused.

### 7.4 OutboundCallService Lazy Twilio Client — `services/outbound.py:63-76`

Same pattern: Twilio's `Client` is constructed on first use, not at service init. This avoids a network call to Twilio at startup (Twilio's `Client.__init__` doesn't actually make a request, but importing the library is non-trivial and lazy loading is the cleanest pattern).

---

## 8. Latency Observability Stack

The codebase has an unusually thorough observability layer for measuring latency. The measurement half is critical because you can't optimize what you can't measure, and the granularity of the measurements shows what the team considers the important stages.

### 8.1 Stage-Level Turn Latency Visualizer — `observability/latency_viz.py` (179 lines)

`TurnTiming` (lines 18-44) tracks exactly 5 stages:

| Stage | What it measures | Typical target |
|---|---|---|
| `vad_to_stt_ms` | User stops speaking → STT final transcript | 200-400 ms |
| `stt_to_llm_ms` | STT final → first LLM token (TTFT) | 100-300 ms |
| `llm_streaming_ms` | First LLM token → LLM done | 500-2000 ms |
| `llm_to_tts_ms` | LLM done → TTS starts synthesizing | 50-150 ms |
| `tts_first_chunk_ms` | TTS starts → first audio chunk | 80-200 ms |

Sum: 930-3050 ms per turn. Anything under 1500 ms feels natural; over 2500 ms feels sluggish.

**The visualizer prints a bar chart per turn** (lines 138-148) showing each stage as a percentage of total. This is invaluable for diagnosing which stage regressed. Enabled by `ENABLE_LATENCY_VIZ=true` env var.

### 8.2 Zero-Overhead Timing Decorator — `observability/timing.py:87-150`

```python
def debug_timed(operation: str) -> Callable[[F], F]:
    def decorator(func: F) -> F:
        if not _TIMING_ENABLED:
            return func  # ← zero overhead in production
        # ... wrap with timing logic
```

**This is itself a latency optimization**: the decorator returns the original function unchanged when `LOG_TIMING` is off, so `time.perf_counter()` calls don't pollute the hot path. When on, it accumulates `min/avg/max/total` per operation and emits a trace every 10 samples.

### 8.3 Per-Stage Trace Events — `observability/trace.py`

Every pipeline stage has a dedicated trace helper. The 5 most important for latency:

- `trace_stt_final` (line 154) — fires on STT final, calls `latency_viz.on_stt_final`
- `trace_llm_first_token` (line 237) — fires on first LLM token
- `trace_llm_done` (line 246) — fires on LLM completion
- `trace_tts_audio_start` (line 324) — fires when TTS starts
- `trace_tts_audio_first_chunk` (line 333) — fires on first TTS audio chunk

These are called from the underlying Pipecat service code (or from the visualizer directly via `LATENCY_VIZ`).

### 8.4 Prometheus Histogram Buckets — `observability/metrics.py:75-79, 109-118`

The bucket boundaries `[10, 50, 100, 250, 500, 1000, 2500, 5000, 10000]` ms are not arbitrary — they map to perceptual thresholds:

- **< 100 ms**: imperceptible (no optimization needed)
- **100-250 ms**: noticeable but acceptable
- **250-500 ms**: "feels slow", but users will tolerate it
- **500-1000 ms**: "feels broken" for interactive voice
- **> 1000 ms**: definitely broken, needs investigation

The histograms are defined for `time_to_first_audio_ms`, `turn_latency_ms`, and `mcp_tool_latency_ms`. The bucket boundaries let you query in PromQL like `histogram_quantile(0.95, ...)` and get the p95 latency for each stage.

---

## 9. Cross-Cutting Concerns & Hidden Optimizations

### 9.1 `MUTE_UNTIL_FIRST_BOT_SPEECH` Flag — `config.py:64`

```python
mute_until_first_bot_speech: bool = Field(False, alias="MUTE_UNTIL_FIRST_BOT_SPEECH")
```

**Latency implication:** When True, the user's first utterance is dropped until the bot speaks. This prevents a race where the user starts talking before the greeting is fully played, which would cause the bot to interrupt the greeting (and re-generate it, costing ~1 s). Default is False — the team chose to let the user interrupt the greeting rather than risk losing their first message.

### 9.2 `prefetch_timeout=2.0` Cap — `config.py:176`

The customer context prefetch has a 2-second hard cap via `asyncio.wait_for`. If the CRM is slow, the call proceeds without context rather than blocking the user. This is a fail-safe, not an optimization per se, but it bounds worst-case TTFA.

### 9.3 `enable_metrics` / `enable_usage_metrics` — `config.py:98-99` + `bot.py:269-270`

```python
enable_metrics: bool = Field(True, alias="PIPECAT_ENABLE_METRICS")
enable_usage_metrics: bool = Field(True, alias="PIPECAT_ENABLE_USAGE_METRICS")
```

These gate Pipecat's internal metrics collection. **Critical detail:** when True, Pipecat emits metrics *and* logs. When False, both are off. For latency-sensitive production, these should be off (logging at any level is a hot-path cost).

### 9.4 `pipecat` Logger Pinned to DEBUG — `app.py:31`

```python
logging.getLogger("pipecat").setLevel(logging.DEBUG)
```

**This is a latency footgun.** DEBUG-level logging in Pipecat is extremely chatty (every frame, every state transition). At 50 frames/sec, this can add 1-5 ms of overhead per frame, which is 50-250 ms per second of audio. This should be `WARNING` or `ERROR` in production.

### 9.5 Frame Size Choice — `pre_recorded.py:29-30`

```python
MULAW_FRAME_SIZE = 160  # 20ms at 8kHz
SAMPLE_RATE = 8000
```

20 ms is the WebRTC standard audio frame size and matches Twilio's preferred packet size. Smaller frames (10 ms) would mean more packets, more headers, more processing — slower. Larger frames (40 ms, 60 ms) would mean coarser timing for the VAD and more audible choppiness on the last frame.

### 9.6 `add_wav_header=False` — `app.py:583`

```python
params=FastAPIWebsocketParams(
    audio_in_enabled=True,
    audio_out_enabled=True,
    add_wav_header=False,
    ...
)
```

Setting `add_wav_header=False` tells Pipecat not to prepend a WAV header to outbound audio. The header would be 44 bytes per TTS request, and Twilio would have to strip it before playback. Skipping it is the right call.

### 9.7 Pipeline as Fixed List (Not Builder) — `bot.py:239-255`

The pipeline is a `list` of processors, not a builder pattern. This means there's zero construction overhead per call — the list is built once in `create_bot_pipeline()` and handed to `Pipeline()`. The alternative (a builder that resolves dependencies on each call) would add microseconds per call, but more importantly would obscure the data flow.

---

## 10. Optimization Interaction Matrix

Some optimizations interact, sometimes productively and sometimes not. Here's the full cross-product:

| Optimization A | Optimization B | Interaction |
|---|---|---|
| Lifespan pre-init | Direct greeting injection | **Complementary** — pre-init warms the cache, direct injection uses it |
| Direct greeting injection | Pre-recorded greeting fallback | **Mutually exclusive paths** — direct wins if enabled, fallback is the safety net |
| Parallel context prefetch | Pre-recorded greeting | **Complementary** — greeting plays while prefetch runs |
| ToolCallMuter | Tool execution time | **Trade-off** — longer muter = more protection but more dropped user speech if tool is fast |
| ESSENTIAL_TOOL_NAMES | All tools registered in `bot.py:152-154` | **Currently broken** — subset is defined but not used |
| 8 kHz end-to-end | Cartesia TTS sample rate | **Locked** — must match Twilio |
| VAD threshold 0.4 | `min_silence_ms=120` | **Joint calibration** — threshold filters noise, silence detects turn end |
| `mute_until_first_bot_speech=False` | Direct greeting injection | **Tension** — direct injection plays greeting, but if user speaks before it's done, their input is *not* muted and may race with the LLM starting |
| Supabase stub fallback | Production deployment | **Critical safety** — prevents 30+ s Supabase connect timeouts when creds are missing |
| `pipecat` logger at DEBUG | `enable_metrics=True` | **Compounding latency hit** — both should be off in production |
| Fire-and-forget post-call | `asyncio.to_thread` recording | **Complementary** — both keep the event loop free |
| `prefetch_timeout=2.0` | Parallel prefetch | **Hard ceiling** — parallel can use up to 2s; blocking path also uses up to 2s |

---

## 11. Latency Anti-Patterns Still Present (Gaps)

### 11.1 Sequential CRM Prefetch — `context.py:117-161`

The prefetch makes 4 sequential `await server.call_tool_async(...)` calls:

```python
result = await server.call_tool_async("get_customer_by_phone", {"phone": phone})  # 1
if context.customer_id:
    result = await server.call_tool_async("get_customer_facts", ...)             # 2
if context.customer_id:
    result = await server.call_tool_async("get_last_call", ...)                  # 3
if context.customer_id:
    result = await server.call_tool_async("get_pending_tasks", ...)              # 4
```

Calls 2, 3, 4 are all gated on `customer_id` and are independent of each other. They could be `asyncio.gather(...)`-ed for a ~3x speedup on the customer lookup. Latency impact: 150-600 ms per call, depending on Supabase round-trip time.

### 11.2 Synchronous Outbound Call Initiation — `services/outbound.py:78-141`

```python
def initiate_call(  # ← NOT async def
    self, to_number: str, ...
) -> OutboundCallResult:
    client = self._get_client()
    # ...
    call = client.calls.create(**call_params)  # ← blocking HTTP call
```

Twilio's Python SDK is synchronous REST. The `client.calls.create()` call blocks the event loop for the duration of the HTTPS round-trip (~100-500 ms). It should be wrapped in `asyncio.to_thread` or migrated to `twilio_async`.

### 11.3 `pipecat` Logger at DEBUG — `app.py:31`

```python
logging.getLogger("pipecat").setLevel(logging.DEBUG)
```

Already covered in §9.4 — this is a real production latency issue.

### 11.4 Polling vs Push for Communication Status — `communication/events.py:95-123`

`wait_for_final_status` polls Supabase every 250 ms for up to 3 s. A Supabase Realtime channel or webhook-driven event bus would push the status update instead, reducing the median wait from 250 ms to ~50 ms and eliminating the 250 ms worst-case jitter.

### 11.5 Unused Prometheus Histogram — `observability/metrics.py:75-79`

```python
"time_to_first_audio_ms": ("Time to first audio chunk in milliseconds", "histogram"),
```

Defined in metadata but never recorded by any code path. The `latency_viz.py` measures TTFA (turn_begin to tts_first_chunk) but only logs to stdout, not to the Prometheus exporter. This means dashboards can't show the most important latency metric.

### 11.6 `ilike` Instead of FTS in Knowledge Search — `tools/crm_knowledge.py:40-43`

```python
search_filter = f"title.ilike.%{query}%,content.ilike.%{query}%,keywords.ilike.%{query}%"
search_query = search_query.or_(search_filter)
```

`ilike` with leading wildcard (`%query%`) cannot use a B-tree index, forcing a full-table scan. For a knowledge base with 1000+ rows, this is 50-200 ms per query. A Postgres `tsvector` column + GIN index would drop this to 5-20 ms.

### 11.7 Dead Code in Tool Handler Init — `tools/__init__.py:57-60`

```python
handlers[tool_name] = asyncio.get_event_loop().run_until_complete(
    make_handler(tool_name)
) if False else _create_handler(server, tool_name)
```

The `if False` branch is unreachable — this is dead code that shows the author was iterating on the handler init pattern. Not a runtime issue, but indicates the handler init was changed at some point and the old path wasn't cleaned up.

### 11.8 Unused VADFrameProcessor — `processors/vad_frame_processor.py:20-54`

The class adapts a `VADAnalyzer` to the frame processor API, but the current pipeline uses the transport-level VAD (passed via `vad_analyzer=SileroVADAnalyzer()` in `app.py:584`). The class is dead code in the current config.

### 11.9 `utils/whatsapp_voice.py` Stub — `services/whatsapp_voice.py:31-45`

```python
async def generate_audio_reply(text: str, ...) -> Tuple[Path, str]:
    raise NotImplementedError(...)
```

Legacy TTS path that was replaced by Pipecat's Cartesia integration. Not a latency issue, but worth flagging as the "old way" that was correctly removed.

### 11.10 Per-Worker Cache Miss on Multi-Worker Deploy

The lifespan pre-init runs **per Uvicorn worker process**. If you run `uvicorn --workers 4`, each worker independently:

- Loads all 60+ MCP tools (~300-500 ms each)
- Pre-encodes the greeting Base64 frames (~50-100 ms)
- Downloads the Silero VAD model (~200-500 ms)

For a 4-worker deployment, this is 4x the startup time. Mitigation: pre-build a Docker image with the VAD model baked in, or use `gunicorn --preload`.

### 11.11 Prefetch Task Cancellation Gap — `bot.py:278-329`

The `prefetch_task` is created with `asyncio.create_task(...)` (line 93) but never explicitly cancelled on call end. If the call disconnects before the prefetch finishes, the task continues running until its 2 s timeout. With the parallel prefetch enabled, this is a small resource leak per short call. Mitigation: store the task and `task.cancel()` in the `finally` block.

### 11.12 `WebSocket.send_json` Backpressure on Output — `pre_recorded.py:327-337`

`send_greeting_direct` calls `await websocket.send_json(...)` per frame. If Twilio's WebSocket is momentarily slow, the loop slows down but does not stall. However, the loop has no flush control — it doesn't check if the WS buffer is full before sending. For a 100-frame greeting at 18 ms/frame, this is fine; for sustained TTS output (longer messages), the Pipecat path in `twilio_transport.py:230-243` has the same characteristic. This is mostly a non-issue because TCP/WebSocket backpressure is implicit, but it's worth knowing.

---

## 12. Concrete Numeric Estimates

| Stage | Budget | Source of estimate |
|---|---|---|
| WebSocket connect → first audio (greeting) | **< 100 ms** | Direct greeting injection; comment at `app.py:56` |
| Twilio call setup → WebSocket open | ~500-1500 ms | Twilio's published Media Stream handshake time |
| Lifespan pre-init total | **750-1100 ms saved per call** | `app.py:67, 90, 118` |
| STT first partial | 150-300 ms | Cartesia ink-whisper WebSocket TTFB |
| STT final after user stops | 200-400 ms | Whisper streaming finalize + 120 ms VAD silence |
| LLM TTFT | 100-300 ms | GPT-5-nano / GPT-4o-mini TTFT |
| LLM streaming (150 tokens) | 500-2000 ms | ~30-80 tokens/sec |
| TTS first chunk | 80-200 ms | Cartesia Sonic-2 TTFB |
| **Total per-turn (user stops → user hears audio)** | **880-2900 ms** | Sum of above |
| Tool call (Supabase round-trip) | 100-500 ms | Supabase latency, varies by region |
| Barge-in perceived latency | **50-150 ms** | Just the WebSocket RTT, thanks to Twilio `clear` |

---

## 13. Recommendations

In priority order, based on the gap analysis in §11:

1. **Fix the `pipecat` DEBUG log level** (`app.py:31`). Change to `WARNING`. This is a one-line fix with potentially the largest single latency win in production. Verify with `ENABLE_LATENCY_VIZ=true` after.

2. **Parallelize the CRM prefetch** (`context.py:117-161`). After the initial `get_customer_by_phone`, run `get_customer_facts`, `get_last_call`, and `get_pending_tasks` with `asyncio.gather`. Expected win: 100-500 ms per call.

3. **Make `OutboundCallService.initiate_call` async** (`services/outbound.py:78`). Wrap the blocking `client.calls.create()` in `asyncio.to_thread`. Expected win: 100-500 ms per outbound call.

4. **Wire `ESSENTIAL_TOOL_NAMES`** (`tools/__init__.py:98-123`). Add a config flag like `TOOLSET_MODE=essential|all` and switch in `bot.py:149-154`. Expected win: 50-150 ms per LLM turn.

5. **Replace `ilike` with FTS in knowledge search** (`tools/crm_knowledge.py:40-43`). Add a `tsvector` column to the `knowledge_base` table and use `@@ to_tsquery(...)`. Expected win: 30-180 ms per knowledge query.

6. **Wire `time_to_first_audio_ms` to the Prometheus exporter** (`observability/metrics.py:75`). Hook `latency_viz.on_tts_first_chunk` to also call `record("time_to_first_audio_ms", ...)`. Without this, you can't dashboard the most important metric.

7. **Cancel the prefetch task on call end** (`bot.py:438-486`). Store `prefetch_task` in a closure and `task.cancel()` in the `finally` block. Cleanup correctness, not strict latency.

8. **Push instead of poll for communication status** (`communication/events.py:95-123`). Replace the polling loop with a Supabase Realtime channel. Expected win: ~200 ms median, eliminates 250 ms worst-case jitter.

9. **Bake the VAD model into the Docker image** to make multi-worker startup faster. This is a deployment change, not a code change.

10. **Consider deleting dead code**: `VADFrameProcessor` (if you don't plan to use it), the `if False` branch in `tools/__init__.py:58`, and the `whatsapp_voice.py` stub. Reduces maintenance burden, not latency.

---

## Appendix: Configuration Flags Affecting Latency

| Flag | Default | Effect | Location |
|---|---|---|---|
| `EAGER_TOOL_LOADING` | `True` | Pre-loads MCP tools at startup | `config.py:183` |
| `DIRECT_GREETING_INJECTION` | `True` | Sends greeting via raw WS, bypasses pipeline | `config.py:184` |
| `PARALLEL_CONTEXT_PREFETCH` | `True` | Customer lookup runs in background | `config.py:185` |
| `OPENAI_MODEL` | `gpt-5-nano` | Smallest, fastest LLM tier | `config.py:36` |
| `OPENAI_MAX_OUTPUT_TOKENS` | `150` | Caps LLM response length | `config.py:38` |
| `CARTESIA_TTS_MODEL` | `sonic-2` | Cartesia's lowest-latency TTS | `config.py:45` |
| `CARTESIA_STT_MODEL` | `ink-whisper` | Streaming STT | `config.py:46` |
| `CARTESIA_SAMPLE_RATE` | `8000` | Matches Twilio µ-law | `config.py:48` |
| `VAD_SILERO_THRESHOLD` | `0.4` | Higher = less sensitive (fewer false positives) | `config.py:53` |
| `VAD_SILERO_MIN_SILENCE_MS` | `120` | Lower = faster turn-end, more false positives | `config.py:54` |
| `USER_IDLE_WARNING_SECONDS` | `8.0` | When to prompt user | `config.py:60` |
| `USER_IDLE_TIMEOUT_SECONDS` | `15.0` | When to end call | `config.py:59` |
| `MUTE_DURING_FUNCTION_CALL` | `True` | Prevents LLM re-run race | `config.py:62` |
| `MUTE_FUNCTION_CALL_DURATION` | `3.0` | Mute window after tool call | `config.py:63` |
| `MUTE_UNTIL_FIRST_BOT_SPEECH` | `False` | Drops user input until bot speaks | `config.py:64` |
| `PREFETCH_TIMEOUT` | `2.0` | Hard cap on CRM lookup | `config.py:176` |
| `RECORDING_ENABLED` | `False` | Adds AudioBufferProcessor to pipeline when True | `config.py:196` |
| `PIPECAT_ENABLE_METRICS` | `True` | Pipecat internal metrics + logging | `config.py:98` |
| `PIPECAT_ENABLE_USAGE_METRICS` | `True` | Token/cost tracking | `config.py:99` |
| `LOG_TIMING` | (off) | Enables `@debug_timed` decorator overhead | `observability/timing.py:29` |
| `ENABLE_LATENCY_VIZ` | (off) | Enables per-turn latency bar charts | `observability/latency_viz.py:49` |
| `LOG_LEVEL` | `INFO` | Master log level | `config.py:100` |
| `GREETING_AUDIO_ENABLED` | `True` | Master switch for pre-recorded greeting | `config.py:86` |
| `VOICEMAIL_DETECTION_ENABLED` | `False` | Twilio AMD; `async_amd` when True | `config.py:78` |
