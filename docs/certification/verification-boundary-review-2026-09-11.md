# Verification-boundary follow-up — 2026-09-11

**Current source requires changes.** This is a bounded diagnostic follow-up to
the repository review, not a new whole-project audit. C09B's existing local
APPROVE/CLEAR remains intact; all its frozen entries still match.

Parent confirmed twelve offline defect observations on unchanged source. The
test count means defects reproduced, not repaired acceptance. Four source areas
were investigated; no live provider, credential, tunnel, CRM or existing DB was
used. Exact source hashes and commands are in the
[intake](/mnt/nvme1tb/repos/voice-agent-v5/.omx/context/c09c-boundary-intake-20260911.md).

## Findings and next repairs

| Priority | Confirmed issue | Impact / required work |
| --- | --- | --- |
| P1 | [Validator EOF success](/mnt/nvme1tb/repos/voice-agent-v5/tool_tests/tool_validator.py:199): empty, failed, incomplete and error streams return success. Empty local catalog also returns zero. | Remote smoke can falsely certify acceptance. Require nonempty catalog and consistent explicit completion; prohibit tool choice. This is the next bounded C09C repair. |
| P1 | [STT key redaction](/mnt/nvme1tb/repos/voice-agent-v5/scripts/debug_stt_connection.py:34): URL-encoded synthetic key remains visible. | A key containing URL-reserved characters can leak in console output. DEBUG handshake logging also exposes path/headers by installed SDK design; no real key exposure was inspected or claimed. Repair import/config/diagnostic handling with synthetic-secret log tests. |
| P1 | [Harness callback payload](/mnt/nvme1tb/repos/voice-agent-v5/tool_tests/harness/context.py:156) omits invocation ID; [initialization](/mnt/nvme1tb/repos/voice-agent-v5/tool_tests/harness/executor.py:82) omits execution session. | Actual generated adapter rejects before dispatch. Signature-based raw fallback and raw Twilio substitutions are not a valid repair. Plan governed harness ownership/identity and explicit C09A snapshot supersession separately. |
| P2 | [Validator client lifetime](/mnt/nvme1tb/repos/voice-agent-v5/tool_tests/tool_validator.py:45) has no owned cleanup; catalog loads twice. Real SDK failed close masks cancellation and loses observed response ID. | One snapshot and one owned client, exact failure/cancellation precedence and real SDK transport tests are required, not only type annotations. |
| P2 | [Twilio response boundary](/mnt/nvme1tb/repos/voice-agent-v5/scripts/setup_ngrok.py:191) returns integer SID and propagates malformed JSON. | Validate response shape and command outcomes with mocked transport before permitting any real webhook operation. No webhook was changed. |

The remaining optional HarnessContext diagnostic also points at deferred restore
through mutable self.context; shutdown clears it. That interleaving risk is
source-backed, not dynamically reproduced by the minimal generated-adapter probe.

## Verification and limitations

- Final diagnostic: **12 observations passed**, 0.95s, zero outside-fixture
  dotenv attempts. Real installed AsyncOpenAI was exercised through HTTPX
  MockTransport for cancellation/stream cleanup; no HTTP socket was used.
- Wider mypy still fails: **14 errors in four files**. No typing error was fixed
  in this planning turn. Canonical src-only mypy is not whole-repo coverage.
- All seven C09B, seven C09A and fifteen unchanged R05A entries match; validator
  and existing validator-test source hashes remain unchanged.
- Disposable diagnostic fixture directories were inspected and removed. No user
  data, dependencies, source/test files, services or repository history changed.

The [C09C PRD](/mnt/nvme1tb/repos/voice-agent-v5/.omx/plans/prd-c09c-responses-validation-20260911.md)
and [test specification](/mnt/nvme1tb/repos/voice-agent-v5/.omx/plans/test-spec-c09c-responses-validation-20260911.md)
define the next two-file repair. Independent planning verdicts and readiness for
execution are recorded in the [review record](/mnt/nvme1tb/repos/voice-agent-v5/.omx/context/c09c-plan-review-20260911.md).
This does not close the harness, STT/Twilio scripts, CI/release, durable recovery,
producer handoff continuity or any outstanding C01–C15/live requirement.
