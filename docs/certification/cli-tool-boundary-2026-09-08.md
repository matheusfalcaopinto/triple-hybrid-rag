# Manual CLI tool boundary — locally repaired

## Current state — 2026-09-11

**Code review: APPROVE. Architecture: CLEAR.** These verdicts apply only to the
bounded C09B CLI repair, with one nonblocking LOW test-annotation follow-up.
The full project still requires changes and live/release certification.

Both manual CLIs now invoke the generated callback adapter through a non-owning
bridge, own one scoped execution session, preserve IDs and uncertain outcomes,
and reject restart after closure. The text chat reuses one typed SDK client,
retains complete ordered tool history and bounds tool rounds/batches. Cleanup
covers partial initialization, cancellation, protocol faults and transcript
failures without replacing uncertain results with cleanup errors. Tester failures
and empty runs return nonzero. Direct isolated script imports pass without dotenv.

Changed source: `scripts/_callback_bridge.py`, `scripts/test_tools.py`,
`scripts/pipecat_chat.py`. Regression coverage is in
`tests/test_script_cli_boundaries.py` and the two CLI initialization cases in
`tests/test_crm_scope_call_sites.py`. Removed unused Pipecat LLM/context setup;
the text shell is not a second full media pipeline. No new dependencies.

Parent verification: **973 root tests passed, 8 opt-in skips; 1075 backend tests
passed, 210 opt-in skips; 201 focused checks passed**. Canonical lint/source
typing and direct four-file strict typing pass. The root guard blocked one
outside-fixture dotenv attempt; no outside file was read by those guarded runs.
Wider script/harness typing still fails with14 diagnostics, down from27; this
does not make the whole repository type-clean. One LOW remains for annotations
if the entire existing CRM call-site test file joins strict typing later.

Frozen manifest: `.omx/context/c09b-review-r1-20260911.sha256`, SHA256
`3a9fd3b1e2b6c9d83a43bfe6fbee476299d5ba8014453a334ec34166c8bdbe4a`.
Detailed [verification](/mnt/nvme1tb/repos/voice-agent-v5/.omx/context/c09b-verification-r1-20260911.md)
and [distinct review evidence](/mnt/nvme1tb/repos/voice-agent-v5/.omx/context/c09b-final-review-r1-20260911.md).
All15 unchanged R05A entries and all7 C09A entries retain their original hashes;
the CLI call-site test is intentionally superseded in the new manifest.

## Historical initial review — 2026-09-08

The following findings, line references and unmodified-source statements describe
the pre-repair snapshot only; they are superseded by the current state above.

Date: 2026-09-08. Current-source review and offline investigation only.
**Code review: REQUEST CHANGES. Architecture: BLOCK.**
No C09B production/project-test changes or functional closure yet. The full
finish-project goal and C01-C15 remain open. Existing R05A/C09A bounded approvals
do not certify these alternate CLI callers.

## Findings

| Severity | Confirmed issue | Evidence | Required repair |
| --- | --- | --- | --- |
| HIGH | Both CLIs invoke callback adapters as raw kwargs functions | [tester](/mnt/nvme1tb/repos/voice-agent-v5/scripts/test_tools.py:212), [chat](/mnt/nvme1tb/repos/voice-agent-v5/scripts/pipecat_chat.py:231); generated adapter src/voice_agent/tools/__init__.py:109-151 | Pass strict params with original invocation ID and collect callback result; no raw-handler fallback |
| MEDIUM | Neither CLI binds handlers to an owned execution session | scripts/test_tools.py:155; scripts/pipecat_chat.py:109; server.py:1524-1533 fails closed for mutations without session | Create one session from validated standalone context per CLI instance; bind/close it and preserve uncertainty fences |
| MEDIUM | Chat drops tool-call/result exchanges from subsequent-turn context | scripts/pipecat_chat.py:198,215,239,182 | Retain complete assistant/tool exchanges with original IDs; history is in-memory, not durable recovery |
| MEDIUM | Chat creates an SDK client each turn without closing it | scripts/pipecat_chat.py:193,304-307 | Explicit owned client lifecycle and awaited cleanup, including failure/cancellation |
| MEDIUM | Default utility tester exits0 even when tools failed | scripts/test_tools.py:379-384 | Propagate failed results to a nonzero command status |

Two additional resilience observations are intentionally not counted as proven
production-effect findings: malformed JSON becomes an empty object
(chat:221-223), and an uncertain payload without an error string can be marked
successful (tester:216). The probe uses a permissive synthetic raw handler to
isolate those cases; current generated callbacks fail earlier at the interface
mismatch, and their controlled failures normally include an error string.
Stale category names and missing tester cleanup ownership are supporting gaps.

## Evidence

The executable diagnostic is
`.omx/context/c09b-cli-baseline-probe-20260908.py`, with full scope/command/source
hashes in `.omx/context/c09b-cli-investigation-20260908.md`.
It reproduced eight observations through unchanged script method bodies; this
is a diagnostic asserting defects, not a repaired-source acceptance test.

- Both callback-only fake handlers had zero body entries and TypeError results.
- A fake SDK client remained unclosed; persisted chat roles lacked tool exchanges.
- A failed default utility run returned0.
- Zero outbound socket attempts; one dotenv load suppressed without reading;
  no voice_agent module imports or script initialization in this probe.
- Parent and independent code reviewer each ran the same isolated probe.
- Existing CRM-call-site plus generated callback tests: **8 passed, 2 warnings,
  0.75s** under preimport Settings and fixture-only DotEnv guards. One outside
  dotenv attempt was blocked. These tests do not cover actual CLI invocation.
- R05A16 and C09A7 manifest entries all still match. No full root/backend/static,
  real SDK HTTP transport, live model/provider/CRM or release gate rerun is claimed.
- The run-owned empty pytest directory was removed and absence verified;
  no user data was removed.

## Independent lanes

Code/spec/security reviewer: `/root/r05a_r5_code_review`. Two primary CLI files
plus generated adapter/server, existing runtime tests and probe supporting
evidence; five issues (0critical,1high,4medium,0low). REQUEST CHANGES.
No architecture or whole-project approval implied. Its optional code-intel
diagnostic reported a skipped TypeScript backend, not Python typing proof.

Architect: `/root/c09b_source_architecture`. Eight files reported, limited to
the two CLIs, callback/session contracts and context artifacts. BLOCK.
Strongest counterargument: lightweight manual shells can justify less plumbing.
It does not justify calling an exported interface incorrectly. Tradeoff: explicit
callback/session ownership increases integration code but restores the advertised
tool workflow. This does not require a full Pipecat runtime in the text CLI.

Both lanes are independent of the diagnostic/plan authors and completed in
parallel. Source synthesis follows REQUEST CHANGES/BLOCK, not green-test counts.

## Repair direction and remaining scope

Dedicated plan: `.omx/plans/c09b-cli-execution-20260908.md`.
Its selected direction is a small non-owning bridge for generated root adapters,
one validated session per CLI instance, typed complete chat history, one owned
SDK client, strict input/ID validation and honest outcome/exit reporting.
The [OpenAI function-calling contract](https://developers.openai.com/api/docs/guides/function-calling)
supports preserving assistant/tool messages and matching result IDs. Installed
SDK source provides the exact close and request types used for planning.

The planning workflow completed independent Architect APPROVE then distinct
Critic APPROVE on revision2 SHA256
`a49b4b9c849daf3044c7558855f6efc0d79ae66360e55e5fdf801b8314abdfbc`.
Review record: `.omx/context/c09b-plan-review-20260908.md`; test-first handoff:
`.omx/plans/c09b-cli-execution-handoff-20260908.json`.
This is only approval of the repair plan: source remains unmodified and blocked until
actual CLI regression tests, implementation, full affected gates and final
independent source reviews pass on the same bytes.

No harness/legacy-v4 migration, managed CRM authorization, process-restart
idempotency, live provider certification, dependency change, deployment or
whole-C09 completion is bundled into this repair. Wider C09 typing debt remains
25scripts/27complete-scope diagnostics from the prior verified baseline.
