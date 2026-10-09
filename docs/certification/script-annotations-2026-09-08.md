# C09A script annotations — 2026-09-08

Status: **APPROVE / CLEAR for bounded C09A revision2**. Implementation, parent
verification and distinct independent code/architecture reviews are complete.
This is a seven-diagnostic cleanup, not complete C09 or project approval.
The broader source check still fails with27 errors.

## Change

| File | Bounded change |
| --- | --- |
| scripts/manual_token_harness.py:112 |Unused frames parameter typed as object|
| tool_tests/harness/scenarios.py:160 |First error-token tuple typed as variable-length tuple; both assignments retained|
| tool_tests/harness/executor.py:47 |Exception parameters typed; one standard-library TracebackType import|
| tool_tests/harness/executor.py:146 |Restoration callback return type|
| tool_tests/harness/executor.py:193 and234 |Unused stub kwargs typed as object|
| tool_tests/harness/executor.py:399 |Handler-restoration callback return type; nullable-context error retained|
| tests/test_script_annotation_contract.py |Nine AST contract assertions, including five deliberate executable mutations|

No executable bodies, defaults, decorators, tool calls, authority, cleanup
lifecycle or legacy imports changed. No new dependencies, suppressions or Any
widening. This improves type clarity; it is not a performance optimization.
The test records a reviewed executable snapshot, so future intentional behavior
changes require deliberate review of its fingerprint update.

## Verification

The parent passed the original9-test baseline before source GO and captured exact
source hashes. A test-only follow-up corrected Python3.12/3.13 ast.dump formatting
differences with structural JSON serialization. Original and edited source plus
all9 assertions now pass the stdlib-only probe on both versions. The ordinary
test module depends only on repository source, not local .omx review artifacts.
Full pytest gates used Python3.13; a full Python3.12 application suite is not claimed.
The code reviewer subsequently found two strict-mypy errors in the new test's
helper return types. A constrained generic method repaired them without changing
test behavior or fingerprints. Parent reproduced the failure, then reran strict
mypy, both-version probes, the complete root suite and canonical static gates.

| Fresh gate | Result |
| --- | --- |
| Full root pytest |853 passed,8 opt-in skips,15 warnings;8.85s on final revision2|
| Full backend pytest |1075 passed,210 opt-in skips,4 warnings;110.12s|
| New contract + CRM call-site initialization |13 passed,2 warnings;0.77s|
| Canonical root/backend static |Both Ruff pass, mypy54/104 source files pass|
| Strict mypy on the new test |Pass,1 source file; reviewer finding resolved|
| Wider scripts mypy |32 ->25 errors; exit1, still failing|
| Complete src/scripts/tool_tests mypy |34 ->27 errors; exit1, still failing|
| Diagnostic comparison |Exactly7 targeted headers removed; zero added|
| Frozen R05A16-file manifest |Unchanged|
| Whitespace check |Pass|

Pytest ran with four Supabase variables unset, pre-import Settings isolation and
a DotEnv stream guard allowing only each run's owned fixture directory. Direct
outside-fixture dotenv attempts were blocked (root2, focused1, backend0).
Integration opt-in flags were explicitly unset. Existing dependency/configuration
deprecation warnings remain; no upgrades or suppression were attempted.

Six parent-owned temporary fixture directories were removed after all their
test processes exited; absence was verified. About650MiB of reconstructible test
fixtures were removed, not user data. Original source copies and review evidence
remain under .omx/context. No live provider/CRM, legacy script main, migration,
Docker integration, sibling repository, commit, remote or deployment action occurred.

## Evidence and limits

- Approved plan: `.omx/plans/c09a-script-annotations-20260908.md`.
- Pre-edit evidence/original hashes: `.omx/context/c09a-pre-edit-evidence-20260908.md`.
- Exact delta: `.omx/context/c09a-source-delta-20260908.diff`.
- Final freeze: `.omx/context/c09a-review-r2-20260908.md` and companion SHA256 manifest; original review retained as history.
- Cross-version probe: `.omx/context/c09a-ast-compatibility-probe-20260908.py`.
- Independent code: `.omx/context/c09a-code-review-r2-20260908.md`, APPROVE, zero issues across4files after1test recheck.
- Independent architecture: `.omx/context/c09a-architecture-r2-20260908.md`, CLEAR across the same bounded change.

The two review lanes ran independently in parallel. Neither authored the code.
Code review's original MEDIUM is preserved in the revision1 record and resolved
by revision2. Final manifest SHA256:
`c0572be9ce64776a2925c9f3ddd859673d680fb62be38de10b5931f976243654`.
Backend verification and wider-mypy diagnostics were not rerun for the final
test-only generic annotation, since their checked source was unchanged; root,
new-test strict typing, both-version assertions and canonical static were rerun.

Still open:27 wider typing diagnostics, CLI callback/session and harness mutation
identity behavior, legacy voice_agent_v4 availability, authenticated managed CRM,
durable R05B recovery, producer handoff continuity, live media/operations, intended
release destination and tracked release/CI. The full C01–C15 ledger and native
project goal remain active. No full-project approval follows from this local pass.
