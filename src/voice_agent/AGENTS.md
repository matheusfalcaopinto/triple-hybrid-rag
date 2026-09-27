# VOICE AGENT RUNTIME

## OVERVIEW
This package is the root Pipecat compatibility runtime, with FastAPI webhooks, media sessions, pipeline construction, transports, services, and observability. It is distinct from the product path through the control plane to the separate Hermes/OpenCall engine. Its local tests and call-validation evidence do not certify product or provider readiness. See the [call-engine boundary](../../docs/adr/0001-call-engine-boundary.md) and [verification guide](../../docs/development/PROJECT_VERIFICATION.md) for those boundaries.

## STRUCTURE
```
src/voice_agent/
├── app.py             # FastAPI webhooks, session mapping, suite call binding
├── bot.py             # Pipecat pipeline construction and run lifecycle
├── config.py          # Runtime settings
├── context.py         # Customer prefetch and prompt enrichment
├── call_validation/   # Run store, scope, rehearsal, evidence, reporting
├── processors/        # Pipeline processors, including continuation and DTMF
├── transports/        # Twilio WebSocket and WhatsApp WebRTC
├── services/          # Outbound, recording, post-call and provider adapters
└── observability/     # Call events, metrics, tracing and latency
```

## WHERE TO LOOK
| Task | Location | Notes |
|------|----------|-------|
| Change webhook or call setup | `app.py` | Routes live on the app; suite binding happens after Twilio callback validation |
| Change media session mapping | `app.py`, `media_session.py`, `transports/twilio_transport.py` | Mapping and media stream setup cross these boundaries |
| Change pipeline construction | `bot.py` | `create_bot_pipeline()` validates execution context and wires processors and evidence hooks |
| Change turn continuation or DTMF | `processors/call_continuation.py`, `processors/dtmf.py`, `call_interaction.py` | Follow the interaction/coordinator event seams into the pipeline |
| Change call event capture | `observability/call_events.py`, `observability/pipecat_latency.py` | Event capture and latency reporting are separate concerns |
| Change post-call behavior | `services/post_call.py`, `services/recording.py`, `bot.py` | Keep persistence and recording behavior aligned with pipeline lifecycle |
| Change knowledge lookup | `tools/crm_knowledge.py` | Textual knowledge compatibility seam, not an integrated RAG implementation |
| Validate a compatibility call run | `scripts/call_validation_suite.py`, `call_validation/runner.py` | Isolated run, preflight, rehearsal, receipt-backed report, then gated call reservation |
| Change runtime profile selection | `runtime_profiles.py`, `config.py`, launcher flags in `scripts/run_local.py` | Baseline is the default; `mvp-core` is explicit opt-in with a frozen 12-tool allowlist; rollback is returning to the default selection |
| Change fixed utterances or prepared audio | `services/fixed_utterances.py`, `services/fixed_audio.py`, `processors/fixed_speech.py` | Four texts only; prepared audio, one identical text fallback, `UNAVAILABLE` revocation on TTS failure |
| Change experiment protocol or grants | `runtime_experiments/` (`cli.py`, `store.py`, `authorization.py`, `acceptance.py`) | Offline structure and wiring only; provider commands stay `blocked` without a valid grant |

## CONVENTIONS
- Runtime health and control routes include `/healthz`, `/readyz`, `/metrics`, `/control/drain`, and `/control/resume` in `app.py`.
- `AppState` owns active-call tracking; use its async methods rather than ad hoc globals.
- Pipeline construction requires an open tool execution session with matching authority. Preserve context/prefetch setup when changing call startup.
- The call-validation launcher selects its run with `VOICE_AGENT_SUITE_RUN`; calls bind to that run only after callback signature validation.
- Suite PASS states require receipts. Offline rehearsal substitutes only at provider boundaries; `--providers` opts into provider rehearsal requests but does not place phone calls. Neither lane alone is live-call certification.
- Call-test evidence hooks record continuation, tool delivery, and wait events. Keep event ownership and redaction in their existing seams.
- Brazilian Portuguese is an expected runtime context for prompts, lookup defaults, and voice assets.

## ANTI-PATTERNS
- Do not treat this compatibility runtime as the canonical product engine or introduce its module paths into product entrypoints.
- Do not bypass customer prefetch/prompt enrichment when changing pipeline startup.
- Do not treat rehearsal, local configuration, or a provider rehearsal as proof of a completed phone call or production readiness.
- Do not reintroduce deleted in-repo RAG, ingestion, retrieval, or vector configuration. Keep knowledge lookup usable without RAG credentials and report unconfigured text providers clearly.
- Do not remove downstream frame forwarding from transports; Pipecat frame propagation is required.

## VERIFY
```bash
PYTHONPATH=src python -m pytest tests/test_turn_detection.py tests/test_recording.py -v
PYTHONPATH=src python -m pytest tests/test_knowledge_facade.py -v
python scripts/call_validation_suite.py --help
python scripts/pipecat_chat.py
```

For call-validation commands and evidence interpretation, use the suite CLI help and its run README/report. Do not place calls or enable provider requests as part of routine local verification.

For the `mvp-core` profile, experiment CLI, grant model, latency acceptance boundary, and the pending phone-qualification package, see [docs/testing/voice-runtime-mvp.md](../../docs/testing/voice-runtime-mvp.md). Local evidence from these seams never certifies phone or production readiness.
