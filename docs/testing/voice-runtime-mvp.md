# Voice runtime MVP: operation guide and evidence boundary

Documents the root Pipecat compatibility runtime's opt-in `mvp-core` profile and the
bounded experiment CLI. Every statement below describes implemented, locally evidenced
behavior and cites the file or test that proves it. Nothing here certifies provider
readiness, phone qualification, or production use; see
[PROJECT_VERIFICATION.md](../../docs/development/PROJECT_VERIFICATION.md) and
[p1-readiness-matrix.md](../../docs/certification/p1-readiness-matrix.md) for the
canonical evidence boundaries.

## What this MVP does and does not claim

Implemented and proven offline: profile selection and rollback, the candidate-only
12-tool catalog seam, four fixed utterances with prepared-audio and text-fallback
semantics, the experiment run directory with a tamper-evident receipt chain, the grant
verification gate, the paired benchmark protocol, and the artifact-based acceptance
re-evaluator. The composed-graph and launcher tests listed in each section below are
the evidence.

Not proven, by design:

- No live provider evidence. The offline suites use inert sockets and in-memory peers
  only; see the run notes in the notepad-referenced task artifacts under
  `/tmp/opencode/`.
- Phone qualification is `NOT_RUN`. The pending package is
  `docs/testing/phone-qualification-pending.json` and no item in it implies a call was
  placed. Acceptance of the manual-call suite v4 belongs to the v4 report process, not
  to this document.
- No external RAG. The knowledge tool seam is textual lookup only
  (`src/voice_agent/tools/crm_knowledge.py`); the in-repo RAG packages were
  intentionally removed and must not be reintroduced.
- `technical_accepted` requires an authorized real-provider paired comparison. No
  grant for that comparison exists in this repository yet, so no run in the current
  tree can honestly report `technical_accepted=true`.
- Acceptance run receipts: Task 29 of the plan collects them. They are expected under
  a run directory owned by that task (planned: `/tmp/opencode/task-29-run/`). This
  document intentionally asserts nothing about their content; read the receipts and
  digests when they exist.

## Profiles and launch flags

The launcher is `scripts/run_local.py`. Baseline remains the default; `mvp-core` is an
explicit opt-in. Proven by `tests/test_runtime_mvp_launch.py` and
`tests/test_runtime_mvp_run_bot.py`.

Documented profile ids:

```profiles
baseline
mvp-core
```

Relevant flags (verify against `python scripts/run_local.py --help`):

- `--runtime-profile`: selects `baseline` (default) or `mvp-core`.
- `--runtime-profile-file`: a versioned mvp-core preset; rejected with the baseline
  profile.
- `--runtime-evidence-dir`: a new private evidence directory required for candidate
  startup; existing directories are refused.
- `--check-runtime-profile`: offline structural check only. It reports
  `ready_for_calls=false`, never creates a run, and never certifies calls.

Environment aliases live in `src/voice_agent/config.py`
(`VOICE_AGENT_RUNTIME_PROFILE`, `VOICE_AGENT_RUNTIME_PROFILE_FILE`).

Rollback is a selection, not a migration: start the launcher without opting into
`mvp-core` (the default is baseline) and the previous startup route is retained.
Baseline catalog, prompts, turn policy, and tool behavior are unchanged by this MVP;
the candidate pipeline construction is fail-closed before provider setup when its
required provenance contracts are not satisfied (`src/voice_agent/bot.py` guard,
`tests/test_runtime_turn_pipeline.py`).

## Tool catalog: twelve names, candidate-only, origins separated

`src/voice_agent/runtime_profiles.py` freezes the canonical ordered allowlist. The
facade in `src/voice_agent/tools/__init__.py` recognizes that exact inventory only
when the candidate `run_bot` path supplies it, and asks the server for authorized,
fixture-available definitions in canonical order; any missing name raises
`ProfilePreparationError` (`tests/test_runtime_profile_tools.py`,
`tests/test_runtime_mvp_run_bot.py`).

```tools
calculate
get_current_time
get_customer_by_phone
get_customer_by_id
get_customer_facts
get_last_call
get_call_history
add_customer_fact
get_pending_tasks
create_task
wait_for_user
end_call
```

Internal origins stay origin-specific. Prefetch, LLM, readback, and post-call
operations are distinguished in tool execution context
(`operation_origin` in `src/voice_agent/tools/__init__.py`) and the candidate prompt
keeps them separate from conversation-exposed actions
(`prompts/runtime_mvp_core.md`). Baseline callers without the exact allowlist keep
their existing behavior.

## Four fixed utterances and fallback semantics

`src/voice_agent/services/fixed_utterances.py` freezes exactly four texts:

```fixed-utterances
idle_warning
idle_goodbye
empty_response
clarification
```

`src/voice_agent/services/fixed_audio.py` validates a private asset manifest: voice,
model, config, text digest, mu-law 8 kHz format, sample counts, and byte hashes gate
every read, with a typed miss (manifest, identity, path, unavailable, empty, or
corruption) and an immutable per-identity cache (`tests/test_fixed_audio_catalog.py`).

Dispatch semantics (`src/voice_agent/processors/fixed_speech.py`,
`tests/test_fixed_speech_pipeline.py`, `tests/test_fixed_speech_composed.py`):

1. Prepared audio is staged on the emitter when the asset is valid.
2. On a typed miss the dispatcher emits one identical text-fallback through TTS,
   limited to one pending admission.
3. On TTS failure the pending fallback is revoked as `UNAVAILABLE`; no fabricated
   audio is sent.
4. The goodbye drain resolves on the ACK of the exact mark for the active idle
   output. That is transport evidence, not handset audibility.

## Experiment CLI (scripts/voice_runtime_experiment.py)

The CLI is thin, delegates protocol semantics to `src/voice_agent/runtime_experiments/`,
and prints structured JSON. Local commands never connect to providers; provider-facing
commands are blocked without a valid grant and a caller-supplied transport. Proven by
`tests/test_runtime_experiment_cli.py` and `tests/test_runtime_provider_gate.py`.

```command
python scripts/voice_runtime_experiment.py prepare --run-dir RUN --reference MANIFEST
python scripts/voice_runtime_experiment.py prepare --run-dir RUN --reference MANIFEST --purpose assets --grant GRANT
python scripts/voice_runtime_experiment.py replay --run-dir RUN --profile baseline --partition holdout
python scripts/voice_runtime_experiment.py replay --run-dir RUN --profile mvp-core --partition calibration
python scripts/voice_runtime_experiment.py report --run-dir RUN
python scripts/voice_runtime_experiment.py accept --run-dir RUN
python scripts/voice_runtime_experiment.py accept --run-dir RUN --offline-evidence OFFLINE_RUN --tts-evidence TTS_RUN --asset-evidence ASSET_RUN --tool-evidence TOOL_RUN
python scripts/voice_runtime_experiment.py build-assets --run-dir RUN --grant GRANT --execute
python scripts/voice_runtime_experiment.py tts-compare --run-dir RUN --grant GRANT --execute
python scripts/voice_runtime_experiment.py benchmark --run-dir RUN --grant GRANT --execute
python scripts/voice_runtime_experiment.py build-assets --run-dir RUN --grant GRANT --execute --run
python scripts/voice_runtime_experiment.py tts-compare --run-dir RUN --grant GRANT --execute --run
python scripts/voice_runtime_experiment.py benchmark --run-dir RUN --grant GRANT --execute --run
```

`--providers` is registered on the provider subcommands as a reserved flag; it does
not enable traffic, dial, or grant authority by itself. Every response carries
`ready_for_calls: false`; the CLI has no code path that sets it true. Exit codes
follow the taxonomy below: 0 for `prepared`/`pass`/`reported`/`accepted`/`planned`,
2 for structural `fail`, 3 for blocked structural/evidence failures, and 4 for
blocked provider/authorization. A `prepare` with a provider purpose requires
`--grant`; missing, expired, or mismatched grants are `blocked` before any run
mutation (`tests/test_runtime_tts_experiments.py`).

Provider commands use a three-step ladder so a paid run cannot be started by a
single accidental flag:

1. Without `--execute`: the command preserves its existing fail-closed behavior
   and exits 4 when no caller-supplied transport is provided.
2. With `--execute` and a valid `--grant`: the CLI prints a dry-run plan
   (`status: planned`, `mode: dry-run`, `boundary: provider`,
   `ready_for_calls: false`) and exits 0 without constructing any real client
   or mutating run artifacts.
3. With both `--execute` and `--run` and a valid `--grant`: the CLI first
   dry-runs the plan, then constructs the real provider transport and executes
   the command.

The per-purpose caps are enforced during the dry-run: assets are limited to 8 TTS
contexts, the TTS comparison grid to 32 dispatches, the benchmark to 48 LLM + 48
TTS dispatches, tool-smoke to 20 dispatches, and every authorized run to 600
seconds. A grant that exceeds a cap for its purpose is refused before any client
is built (`src/voice_agent/runtime_experiments/provider_transport.py`).

Passo B operator runbook: issue a grant JSON with the shape recorded in
`/tmp/opencode/task-29-run/provider-comparison-NOT_RUN.json`, run the same
command with `--execute` to review the dry-run plan, then repeat it with
`--execute --run` for the paid attempt. Receipts remain re-evaluable via
`accept`. The real HTTP calls are routed through the single module-level
`_http_post` seam in `provider_transport.py`, so every test can monkeypatch
that seam and never needs real network access.

## Run directories and the receipts chain

`ExperimentStore.prepare` creates a private (mode 0700) run directory containing:

```run-layout
manifest.json
inputs/
artifacts/
seals/
receipts.jsonl
reference.json
run-summary.json
technical-acceptance.json
```

`receipts.jsonl` is an append-only, hash-chained receipt log; `seals/` stores a
per-sequence digest of each receipt line; `reference.json` keeps the verbatim frozen
reference manifest copied in by the CLI. Every `open`, `report`, and `accept`
re-validates the manifest, inputs, chain, and artifact digests, so a tampered or
non-private directory yields `blocked` rather than a partial pass
(`src/voice_agent/runtime_experiments/store.py`,
`tests/test_runtime_experiment_protocol.py`). JSON artifacts intentionally avoid raw
digests and long digit runs so the sensitive-content scanner is not tripped;
provenance stays protected by the chain over the binary artifacts.

## Grants: bounded opt-in authority (none exists yet)

`src/voice_agent/runtime_experiments/authorization.py` defines the frozen
`ExperimentGrant`. `verify()` refuses before any client is created when: the grant is
outside its validity window (purpose expiry), the caller purpose or the run manifest
purpose differ from the grant purpose, any bound hash differs (reference, source,
baseline/candidate profile, corpus, voice), a model name differs, or the host is not
allow-listed. `ProviderBudget` reserves every dispatch up-front and aborts without
retry when request or time caps are exhausted.

```grant-fields
grant_id
purpose
created_at
expires_at
reference_sha256
source_sha256
baseline_profile_sha256
candidate_profile_sha256
corpus_sha256
voice_sha256
llm_model
stt_model
tts_model
hosts
max_requests
max_seconds
```

There are no real grant files in this repository. Test grants exist only inside test
fixtures and are never treated as authorization for a real experiment. Until a
grant is issued through an out-of-band decision with an approved purpose, the provider
commands (`build-assets`, `tts-compare`, `benchmark`) report `blocked` and the
transport is never called.

## Latency metric and the 10% acceptance boundary

The paired protocol (`src/voice_agent/runtime_experiments/benchmark.py`) runs the
frozen V2 primary cases:

```benchmark-cases
P01
P02
P03
P04
```

Two warm-up requests per arm, then five measured rounds of four pairs each
(20 pairs = 40 measured samples per arm).  Alternation order is derived from the
manifest seed and recorded in the artifact.  The pre-declared acceptance rule uses
two V2 conditions applied only to complete pairs with real-provider provenance:

1. Pool raw first-useful-unit values per arm and require
   `median(candidate first-useful-ms) <= 0.90 * median(baseline first-useful-ms)`;
2. In at least four of the five repeated rounds, the candidate per-round median
   is lower than the baseline per-round median.

This document reports no measured values: measured results live in the run's raw-pairs
artifact and can be read from a fresh run directory via `report`/`accept`.

The re-evaluator (`src/voice_agent/runtime_experiments/acceptance.py`) recomputes the
decision from the sealed raw-pairs artifact on every `accept` invocation. It never
trusts a stored bool: a stored PASS that contradicts the recomputed pairs is refused,
a missing or incomplete artifact is refused, and non-benchmark purposes accept only
with `technical_accepted=false` and `phone_qualification=NOT_RUN` explicitly in the
output (`tests/test_runtime_mvp_acceptance.py`). Offline evidence alone can therefore
never produce a technical acceptance.

## Exit taxonomy

- 0: success (`prepared`, `pass`, `reported`, `accepted`).
- 2: invalid input or argument error (`status: fail`).
- 3: evidence failure/inconclusive (`status: blocked`, structural boundary), e.g.
  tampered artifact, reciprocity mismatch, threshold/validity failure, or missing
  required artifact.
- 4: blocking resource/authorization (`status: blocked`, provider boundary), e.g.
  missing, expired or mismatched grant, or provider transport not configured.

## Residual STT and audio limits (explicit)

- Cartesia word timestamps are start-only in the installed integration, so exact
  word-level resume alignment remains unavailable; recovery abstains
  (`resume_unavailable`) rather than guessing (`src/voice_agent/processors/response_units.py`).
- The perceived-cut root cause is still a hypothesis set (TTS, queues, clear,
  transport), not a confirmed cause; see
  `docs/research/voice-runtime-2026-09-23/README.md`.
- VAD/Smart Turn/TTFS defaults are uncalibrated for this channel and speaker.
- Offline suites prove structure and wiring; they do not certify pronunciation,
  handset audibility, or provider behavior.

## Rollback steps

1. Stop the candidate process (no real service restart is implied by the local tests).
2. Launch without `--runtime-profile mvp-core`; the baseline default is restored
   (`tests/test_runtime_mvp_launch.py::test_explicit_profile_and_baseline_default`).
3. Candidate run directories and assets are additive; removing the opt-in flag returns
   the startup route, catalog, and prompts to baseline behavior. Nothing in this MVP
   mutates baseline configuration in place.

## Pending phone qualification package

`docs/testing/phone-qualification-pending.json` lists the 22 telephone cases selected
from the manual call suite v4 (sections V1, V2, V3). Every item is `NOT_RUN`. The
package does not place, reserve, or imply any call, does not change the v4 suite, and
does not inherit any PASS from local or text suites. Completing it requires executing
the three-call v4 round under its own rules and recording results in the v4 report
process, not here.
