# Standalone demo: source stabilization and later live qualification

This runbook is for the root Pipecat runtime, not the dashboard/OpenCall product
path. The initial milestone verifies source behavior offline. Provider/model
selection, keys, account access, tunnel/webhook changes and real calls are a
separate operator-approved qualification step.

Local OmniVoice, Fish S2 Pro, VoxCPM2 and Qwen3 TTS Base can now be selected through
the ai-local adapter; see [local TTS configuration and smoke tests](local-tts.md).
This changes TTS only: Cartesia STT and the selected LLM remain separate services.

## What this demo includes

- One operator-controlled inbound or outbound Portuguese conversation at a time.
- `get_current_time`, `calculate`, `format_date`, and `end_call` only.
- Interruption, normal hangup, and local mixed two-sided WAV recording.
- No CRM access, customer-history prefetch, automatic CRM summaries, campaigns,
  dashboard projection, email/calendar/WhatsApp actions, or production claims.

Record only with participants aware of and agreeing to the recording. Use short
qualification calls; this in-memory recording path is not a long-call archive or
crash-recovery system. Local recordings are not a provider-confirmed playback log.

## Offline first

Run all commands from the repository root with its existing virtual environment.
`demo.env.example` deliberately contains no selected LLM provider/model, TTS
provider or credentials.
It is a template, not a runnable credential profile. Later preparation uses the
already-ignored `demo.env.local`; keep root `.env` and the paused session untouched.

```bash
.venv/bin/python scripts/run_local.py --manual-twilio --demo-env demo.env.example --check-config
```

An incomplete example must return exit **2** with missing-setting names, not
pretend to be ready. Once the separately selected local profile is complete:

```bash
.venv/bin/python scripts/run_local.py --manual-twilio --demo-env demo.env.local --check-config
```

Exit **0** means **offline configuration valid; live services unverified**. The
checker makes no provider requests, starts no server/tunnel, and writes no files.
It does not establish account permissions, provider model access, voice quality,
or public routing. Invalid configuration returns **2** before runtime startup.

The selected demo file is loaded before application settings. It does not fall
back to root `.env`. Ordinary settings use explicit CLI options, then an explicitly
requested Twilio credential overlay, then the selected file, process environment,
and package defaults. Demo restrictions cannot be widened by inherited settings.
Provider credentials and model identifiers must be selected deliberately later.
Use the canonical `LLM_API_KEY`, `LLM_BASE_URL`, `LLM_MODEL`,
`LLM_MAX_OUTPUT_TOKENS` and `LLM_THINKING_ENABLED`. The thinking preference is
accepted for any model; API translation currently exists only for DeepSeek.
Other providers log that the preference was not applied and keep their API behavior.
Historical `OPENAI_*`, `LLM_DEEPSEEK_THINKING_ENABLED` and `DEEPSEEK_THINKING_ENABLED`
remain compatibility aliases, but should not be used in new demo profiles.

The profile enables recordings, disables CRM persistence, locks the four tools,
requires signed Twilio webhooks, and rejects hot reload. `GREETING_AUDIO_ENABLED`
and `GREETING_AUDIO_CLIP` control the real prerecorded greeting path. The demo
template starts with prerecorded greeting disabled, so opening audio comes from
the normal model/TTS path unless you explicitly enable the clip. A missing clip
logs a fallback to the model/TTS greeting.

`TTS_PROVIDER` selects only synthesis: `cartesia` or `ai-local`. STT remains
Cartesia and still uses `CARTESIA_STT_MODEL`/`CARTESIA_STT_LANGUAGE`. Cartesia
TTS keeps its own `CARTESIA_TTS_MODEL` and `CARTESIA_TTS_SAMPLE_RATE`; the old
`CARTESIA_SAMPLE_RATE` name is only a compatibility alias. Twilio media is fixed
at `TWILIO_MEDIA_SAMPLE_RATE_HZ=8000`, while local mixed recordings stay
independent at `RECORDING_SAMPLE_RATE=16000`. Current interruption sensitivity
also depends on `VAD_SILERO_MIN_VOLUME=0.005`.

## Later live setup: ordering matters

Do not perform these steps as part of offline certification. Once providers,
credentials and a consenting test recipient have been selected:

1. Prepare `demo.env.local` from the example, using a secure local credential
   workflow. Do not put secrets in chat, command-line arguments, or tracked files.
2. Establish the tunnel and final public domain **before** starting the runtime.
   The helper below starts/finds a tunnel and updates only the selected demo file;
   unless skipped, it also changes the Twilio number's inbound Voice URL.
3. Run the offline checker again, then start one runtime process without reload.
4. Confirm the public URL reaches this runtime and signed callbacks work.
5. Run the authenticated, non-dialing preflight before creating an outbound call.

```bash
# External changes: only during the later authorized live-setup phase.
.venv/bin/python scripts/setup_ngrok.py --demo-env demo.env.local

# In another terminal, after the helper has updated the public domain:
.venv/bin/python scripts/run_local.py --manual-twilio --demo-env demo.env.local --check-config
.venv/bin/python scripts/run_local.py --manual-twilio --demo-env demo.env.local
```

`--skip-number-webhook` skips the Twilio number update, but the setup helper still
starts/finds a tunnel and updates the selected file. Do not confuse it with an
offline command. Restart the runtime after changing its effective public domain.

For a selected E.164 test recipient, substitute its actual number below:

```bash
.venv/bin/python scripts/make_call.py --demo-env demo.env.local --dry-run +5511999999999
.venv/bin/python scripts/make_call.py --demo-env demo.env.local +5511999999999
```

**The outbound `--dry-run` performs network requests** to the public runtime and
Twilio account/number APIs, but does not create a call. Do not use `--skip-preflight`
as a readiness workaround. The second command places a real, potentially billable
call. For inbound qualification, call the configured Twilio number from the
consenting test phone.

Protected service APIs require `SERVICE_API_BEARER_TOKEN`; they are not necessary
for script-based outbound calling. Missing that token must not be worked around
by disabling webhook signature checks.

For this CRM-free demo, use `/info` and its `manual_twilio_ready` field. The legacy
`/readyz` endpoint also requires Supabase settings and may return 503 for this
profile; that is not a reason to add CRM credentials or bypass the demo boundary.

## Manual acceptance checklist

Record direction, time, masked recipient, Call SID, selected provider/model/voice,
observed outcome, and local recording path without exposing keys or transcripts.

| Scenario | Pass condition |
| --- | --- |
| Inbound and outbound | Both reach the intended agent, with clear intelligible opening audio |
| Conversation | At least three successive Portuguese exchanges complete |
| Utility tool | Ask a calculation, obtain its result, then complete another conversational turn |
| Barge-in | Speak during bot audio; buffered speech stops and the next response follows the interruption |
| Caller hangup | Runtime returns to zero active calls; recording is finalized |
| Agent termination | Ask to end the call; the correct call ends and does not affect another session |
| Recording | Listen to the WAV and confirm caller and transmitted bot audio, plausible duration, and no doubled greeting speed |
| Repeatability | Repeat short inbound and outbound calls without restarting or accumulating sessions |

Inspect `active_calls` through the runtime's `/info` response and correlate errors
with the Call SID. Listen to the saved file: a `.wav` filename or successful write
alone is not proof of complete audio. Recording failures must be visible even if
the call itself cleans up correctly.

Only after serial calls pass should two simultaneous calls be qualified. Confirm
different recordings, conversation/tool state isolation, and independent hangup.
Provider latency, real microphone behavior, remote playback, and simultaneous-call
capacity remain unqualified until these tests have actually been performed.

## Returning to development

Keep this milestone's closeout separate from the paused simulator authorization
report. The reviewed backend checkpoint is intentionally unchanged. Stopping the
demo does not require resetting Git, deleting recordings, replacing root `.env`,
or resuming the broader goal. A successful standalone call does not complete the
dashboard, managed CRM, engine handoff, hosted CI, or production certification.
