# Standalone demo stabilization — 2026-09-12

Status: offline regression/static gates passed; independent code/spec/security
review approved the frozen r3 change set. The separate architecture lane was
unavailable, so combined merge approval remains open. This report
does not certify live services or replace the paused authorization checkpoint.

## Scope and repaired contracts

This pass is limited to the root Pipecat call path and manual launch scripts.
It does not resume product development, modify the control plane or dashboard,
repair CRM infrastructure, choose providers, or change dependencies.

- Prerecorded 8 kHz µ-law is decoded into 16-bit mono PCM before output frames.
  A 160-byte/20 ms raw frame becomes 320 PCM bytes. Raw/base64 greeting helpers
  retain their encoding contracts. Missing audio falls back to the LLM/TTS path.
- The recording buffer follows transport output and precedes assistant context
  aggregation. Separate caller/bot capture supports caller-only export while the
  default remains one mixed mono 16 kHz PCM WAV using the existing filename.
  Caller-only mode fails visibly if the separate caller track is unavailable.
- Disconnect handling is installed before greeting queueing; empty/missing clips
  report the fallback explicitly. Recording-save failures do not prevent session
  cleanup.
- Explicit demo configuration isolates manual scripts from root `.env`, limits
  tools and CRM authority, enforces signed callbacks and one process, and checks
  local settings before runtime/provider construction.
- The offline checker is distinct from outbound `--dry-run`, which still performs
  network preflights. The secret-free example intentionally cannot pass readiness
  until providers, credentials and the public domain are selected later.

## Preservation evidence

Before-images, Git status, dependency versions and protected hashes are stored in
`.omx/context/demo-stabilization-20260912/`. The starting HEAD was
`2961acb77a092ac504241169e7d461eb23d12352`; the existing dirty working tree is not
a new release or a clean checkout. This pass does not commit, stash or reset it.

Installed versions recorded before edits: Pipecat 1.7.0, OpenAI SDK 2.54.0,
Twilio 9.11.0, pydantic-settings 2.15.0, FastAPI 0.141.1 and pytest 9.1.1.

The 14-file protected checkpoint is
`.omx/context/simulation-voice-review-r2-20260912.sha256`. All 14 entries still
match. Root `.env`, `pyproject.toml`, `uv.lock`, the staged index, and the sibling
engine's status/diff also match the baseline. An independent read-only verifier
confirmed these preservation checks. This is not a whole-repository backup or
certification of unrelated dirty files. There were no existing files under
`data/recordings` in this captured scope.

All 13 original before-images match their baseline hashes. The additional
operational-test before-image was captured before updating its mocks and recorded
separately in `baseline-extension.json`; the original baseline was not rewritten.
Root `.env` contents are not included in this report or copied into a demo profile.

## Verification evidence

The execution plan, baseline, red/green test outputs, static checks and final
scoped review snapshot live in `.omx/context/demo-stabilization-20260912/`.
Tests run with a clean process environment, guarded dotenv access and an isolated
network namespace. Configuration subprocesses use temporary fixture repositories
and canary dotenv files, not the real credentials file.

| Gate | Fresh result | Evidence file in the execution directory |
| --- | --- | --- |
| Pre-edit focused baseline | 115 passed | `baseline-focused.json` |
| Expanded integrated selection | 345 passed | `integrated-focused-r3.json` |
| Full root suite, no deselections | 1207 passed, 10 existing skips, 32 warnings | `root-regression-final-r3.json` |
| Canonical Ruff | Passed: `src tests tool_tests scripts` | `static-final-r3.json` |
| Canonical mypy | Passed: 80 files in `src scripts tool_tests` | `static-final-r3.json` |
| Additional acceptance-test mypy | Passed: all 5 modified test files | `static-final-r3.json` |
| Whitespace | `git diff --check` passed | `static-final-r3.json` |
| Protected checkpoint/state | All specified checks passed; 14 manifest entries | `preservation.json` |
| Scoped review delta | 15 files frozen against before-images, not dirty HEAD diff | `review-r3/manifest.json`, `review-r3/stabilization.patch` |

The 10 skips are the existing Docker opt-in lanes: frontend proxy (3), product
engine cleanup (2), product engine integration (2), and release images (3). No
skip or weakened assertion was added to obtain green results. These lanes remain
unverified; the tests do not replace a deployed/provider test.

The first full-root run caught three ngrok test-mock interface mismatches and a
verification-harness loopback restriction. The helper's invalid-port error path
and operational mocks were repaired without dropping their assertions. The
network-isolated runner now enables only its own loopback interface for the
existing synthetic WebSocket fixture; host and external network routes remain
unavailable. The final run includes that fixture and has zero deselections. The
dotenv guard blocked one legacy default-dotenv access; it did not load real
credentials.

Regression chronology: audio/lifecycle and later config-gap failures were
captured before their source repairs. Initial configuration regressions were also
replayed against preserved before-images (`config-before-red-3.json`). The earlier
`config-red.json` contains passing legacy tests and is **not** RED evidence; this
was a process deviation from the requested test-first execution, not evidence that
new behavior had already passed. Some early audio failures exposed fixture setup
and frame-priority assumptions, which were corrected rather than counted as
production defects. Current tests verify the intended contracts.

Initial independent code review: **COMMENT**, 15 files reviewed, no HIGH/CRITICAL
findings. The two MEDIUM findings were repaired: checker regressions now reject
socket creation, provider/app imports and file writes, prove their guard with
deliberately failing child probes, and snapshot the fixture repository/selected
file. All five modified test files also pass direct mypy. A final RED/GREEN
precedence regression fixes inherited mixed-case aliases overriding explicit demo
or Twilio overlay values (`config-precedence-red.json`,
`config-precedence-green.json`). Final independent follow-up: **APPROVE for the
code/spec/security lane**, 15 frozen files reviewed, zero remaining findings.
The reviewer verified the r3 hashes, ran guarded configuration/precedence tests,
and confirmed the final root/static evidence. See `independent-review.md` in the
execution directory. The table above records the final tested r3 snapshot.

The architecture lane could not launch
because its installed model preset is unsupported by the account. Under the
`code-review` skill's two-lane gate, architectural review is unavailable and no
combined merge-ready approval may be issued. The authoring lane is not used as a
substitute review.

## Changed files and simplifications

| Files | Bounded change |
| --- | --- |
| `src/voice_agent/bot.py` | Pipecat codec helper reuse, post-output recording, earlier disconnect callback, clear greeting fallback |
| `src/voice_agent/services/recording.py` | Final merged/track capture and caller-only export |
| `src/voice_agent/config.py` | Explicit suppression of implicit dotenv loading |
| `scripts/manual_call_config.py` | Shared selected-file loading, precedence and case-insensitive safety pins |
| `scripts/run_local.py` | Offline checker, startup gate and one-worker demo launch |
| `scripts/make_call.py`, `scripts/setup_ngrok.py` | Consistent demo-env flag and selected-file tunnel updates |
| `.env.example`, `demo.env.example` | Example pointer and secret-free isolated profile |
| `tests/test_demo_audio.py`, `tests/test_demo_lifecycle.py` | Audio, recording, interruption and termination regressions |
| `tests/test_demo_config.py`, `tests/test_demo_acceptance.py` | Isolation/validation, utility result/next context, timeout and session isolation |
| `tests/test_operational_boundaries.py` | Preserve existing default-path assertions with updated private helper signatures |
| `docs/runbooks/standalone-demo.md`, this report | Operator procedure and separate closeout evidence |

The cleanup skill kept the changes regression-focused: existing codec and manual
configuration helpers were reused, obsolete direct-injection wording was removed,
and no provider adapter, dependency, new configuration framework or broad
refactoring was introduced. `services/pre_recorded.py` itself is unchanged.

## Remaining live prerequisites

No provider was selected or contacted, no credentials were populated, no tunnel
was started, no Twilio webhook was changed, and no call was created in this pass.
Successful synthetic tests do not establish remote playback, real VAD/barge-in,
provider model compatibility or permissions, speech quality, timing under load,
live concurrent-call capacity, or production readiness.

The next milestone must select compatible LLM/STT/TTS models and voice, provision
the ignored local demo profile, establish the public route, and qualify short
consenting inbound/outbound calls using the
[standalone demo runbook](../runbooks/standalone-demo.md). Inspect recordings by
listening, not merely by checking that a WAV file exists. The in-memory recorder
is not a long-call archive or a process-crash recovery mechanism.

CRM, dashboard demos, production certification and broader unfinished development
remain outside this milestone.

Stop point: no further source implementation or live operation is started by this
closeout. The next work is provider/credential/public-route selection and live
qualification, with the architecture-review availability gap recorded separately.
