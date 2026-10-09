# Root tool timeout uncertainty: local verification

Date: 2026-09-08 UTC. **Status: bounded R05A revision6 locally complete; code APPROVE, architecture CLEAR.** This is
evidence for the bounded R05A repair, not release approval or completion of R05,
C07, or the project.

## Problem and scope

The original dispatcher could report a retry-shaped timeout before a background
mutation completed. Cancellation-suppressing async handlers could also exceed
the deadline and later appear successful. Callback and post-call consumers lost
the distinction between definite failure, partial persistence and unknown effect.
These were reproduced with actual dispatcher calls and synthetic held effects
before production changes; the initial three current-API tests failed.

The implementation under review adds a call-owned execution session, explicit
invocation identity, conservative mutation uncertainty and a session-wide write
fence after an unknown outcome. It includes bounded sync/async work ownership,
callback provenance and structured failure propagation, plus typed summary and
transcript phase outcomes with stable same-session replay. Reads and local hangup
have separate effect handling. Existing successful callback inner payloads remain
the compatibility target.

This is deliberately **not durable idempotency**. New sessions/processes do not
share the guard. Provider deadlines, destination keys, durable reservation,
readback/reconciliation and restart recovery remain required R05B work.
Authenticated managed CRM is also still required: standalone scope containment
does not implement that delivery path. No live provider/media/CRM or deployment
certification is inferred from local tests.

## Historical revision1 review scope

The [16-file review manifest](../../.omx/context/r05a-review-20260908.sha256)
pins six production files, nine root regression/consumer files and the actual
SDK/PostgREST consumer test. Existing user changes are preserved; an untracked
file in this scope is not necessarily newly created by this repair.

Production ownership:

- `src/voice_agent/tools/_execution.py`: sessions, attempts, replay/fence and work ownership.
- `src/voice_agent/tools/policy.py`: explicit runtime session carrier.
- `src/voice_agent/tools/server.py`: invocation, deadline and effect-result dispatch.
- `src/voice_agent/tools/__init__.py`: governed Pipecat callbacks and invocation IDs.
- `src/voice_agent/bot.py`: per-call ownership, binding and finalization consumers.
- `src/voice_agent/services/post_call.py`: typed two-phase persistence and replay.

Approved scope and test contracts are linked in the
[independent review brief](../../.omx/context/r05a-final-review-20260908.md).
Their exact approved hashes were rechecked without modifying their bytes.
The earlier [R02 certificate](root-crm-isolation-2026-09-08.md) and its manifest
remain historical; they have not been rewritten to cover this new source.

## Historical verification on frozen revision1

| Gate | Result |
| --- | --- |
| Three new timeout/runtime/post-call regression files | 116 passed; 2 deprecation warnings; 1.38s |
| Required existing policy/post-call/lifecycle/CRM/knowledge regressions | 82 passed; 2 deprecation warnings; 0.99s |
| Complete root suite | 782 passed; 8 opt-in integration skips; 15 warnings; 3.62s |
| Fresh complete backend suite | 1,075 passed; 210 opt-in integration skips; 4 warnings; 113.77s |
| Required real root SDK/PostgREST integration | 12 passed; zero skips; 37.48s |
| Canonical Ruff and mypy | Both Ruff checks pass; 54 root and 104 backend source files pass mypy |
| Frozen-file identity and diff sanity | All 16 hashes match; `git diff --check` passes |

The backend production package was not edited. Its full suite ran before final
root-only typing cleanup; the real SDK/PostgREST consumer was rerun after the
final source freeze. The opt-in skips above are disclosed, not treated as passing
Redis, PostgreSQL, provider or media certification. The mandatory PostgREST file
is independently run with zero skips and preserves same-session phase replay,
one AI summary generation and SQL proof of one persisted summary/transcript row.

Commands and intermediate RED/GREEN evidence are in the
[execution record](../../.omx/plans/root-tool-timeout-execution-20260908.md).
Pytest subprocesses clear the four Supabase credential variables and disable
implicit dotenv loading through a command-local Settings wrapper, while retaining
explicit fixture-owned dotenv tests. Existing PostgreSQL16/PostgREST13.0.7 images
and disposable fixture resources only were used; owned resource cleanup was
verified. No live CRM/provider services were invoked by these gates. The first
independent review's runtime probes omitted the dotenv guard; those runtime
results were superseded by explicitly isolated reruns:116+82tests pass and both
reported defects still reproduce. No secret contents
were inspected or reported, but the omitted guard cannot prove implicit dotenv
loading did not occur during that review's initial application imports.

Additional pre-existing script-only typing issues are outside the canonical
source check and remain open. Existing framework deprecations and backend Ruff
configuration deprecation also remain visible.

## Revision1 independent findings and repair history

Distinct code-reviewer and architect agents reviewed the same frozen bytes.
The first code review found two HIGH contract defects: early tool setup can
leave its newly created session open, and malformed CRM scopes can collapse
into the same comparable invalid authority. Both were reproduced with synthetic
probes despite the passing gates above. See the
[revision1 review](../../.omx/context/r05a-code-review-r1-20260908.md).
The architect returned BLOCK for the same early session-cleanup gap and for
flattening customer lookup failures into `customer_not_found`. A precise
followup confirmed that READ caching is not required. New weakref regressions
then exposed missing process-root ownership of unfinished async work, plus a
cancellation race before a returned task is adopted by the dispatcher.
Regression-backed repairs are in progress; the latest moving-source complete
root checkpoint is798passed/7failed/8opt-in skips, not a replacement for the
frozen revision1 table or an approval. No
approval is recorded until both independent lanes return clean evidence on the
repaired source; the existing green tests are not sufficient closure.

## Historical revision2 verification and independent review

Repairs are frozen in the new
[16-file revision2 manifest](../../.omx/context/r05a-review-r2-20260908.sha256),
SHA256 `121a484ca0fcd5d19ba7f60d9c625afb031cd17a5f3ecd58cb559d7c8d1b8221`.
Revision1 and the approved PRD/test-spec hashes remain preserved. Revision2
covers early session cleanup, rejecting invalid authority before post-call I/O,
distinct failed customer lookup, process-root unfinished-work retention and
returned-task cancellation at the phase transition. It does not add READ caching
or durable idempotency. Twenty-three additional regressions extend the first
review's coverage; failed fixture probes are distinguished in the execution log.

| Fresh parent gate on revision2 | Result |
| --- | --- |
| Focused R05A files |139passed;2warnings;3.87s|
| Existing consumer files |82passed;2warnings;1.20s|
| Complete root |805passed;8opt-in skips;15warnings;7.43s|
| Complete backend |1075passed;210opt-in skips;4warnings;120.12s|
| Required actual SDK/PostgREST |12passed;zero skips;44.87s|
| Canonical Ruff/mypy |bothRuff PASS;54root/104backend typing PASS|
| All16hashes, tracked diff sanity, owned integration resource cleanup |PASS|

These commands use the required command-local dotenv guard and four credential
unsets. Existing images and disposable fixtures only; no live provider/CRM I/O.
Fresh independent `/root/r05a_r2_code_review` and `/root/r05a_r2_architecture`
completed inspection of the same bytes under the
[revision2 review brief](../../.omx/context/r05a-final-review-r2-20260908.md).
Verdicts are **REQUEST CHANGES / WATCH**. Code review found a mandatory PG
transcript false positive (Unknown tool was accepted as foreign-scope denial)
and loss of tenant/agent labels in direct post-call execution. Architecture found
sync dispatch releases ownership of already-running returned Futures. Both
reviewers agree to preserve direct-helper exposure and the sync-only API, fixing
the test/authority/lifetime gaps without new model registration or private loops.
See [code review](../../.omx/context/r05a-code-review-r2-20260908.md) and
[architecture review](../../.omx/context/r05a-architecture-r2-20260908.md).
Behavioral regressions precede bounded repairs and a new frozen revision. Green
gates alone do not close bounded R05A, full R05 or the native project goal.

## Historical revision3: frozen parent verification

The new [16-file manifest](../../.omx/context/r05a-review-r3-20260908.sha256)
has SHA256 `c8404919e6b3bceaab577933b9b1cdc529494c86b302326ee40356cb88256d9b`.
Revision1/revision2 records remain historical, not overwritten approval.
Revision3 corrects direct-helper PG coverage, post-call tenant/agent identity,
sync returned-awaitable rejection/ownership and paused owner-loop retention.
It preserves sync-only dispatch and existing model-tool exposure.

| Fresh parent gate on revision3 | Result |
| --- | --- |
| Focused R05A plus seven consumers |232passed (150+82),2warnings,4.92s|
| Complete root |816passed,8opt-in skips,15warnings,8.24s|
| Complete backend |1075passed,210opt-in skips,4warnings,114.66s|
| Required actual SDK/PostgREST |12passed,zero skips,42.15s|
| Canonical Ruff/mypy |bothRuff PASS,54root/104backend typing PASS|
| Offline lock,16hashes,diff sanity,owned fixture cleanup |PASS|

Proper four-variable and pre-import dotenv isolation was used for every parent
gate. An intermediate owner diagnostic omitted two variables and hung; its owner
terminated the exact process and that run is excluded, with corrected reruns
recorded in the execution log. No secret values were inspected. No live/provider
or existing DB certification follows from these isolated gates.

Fresh independent `/root/r05a_r3_code_review` and `/root/r05a_r3_architecture`
inspect identical bytes under the immutable
[revision3 brief](../../.omx/context/r05a-final-review-r3-20260908.md).
Code review returned REQUEST CHANGES: a queued cancellation can leak an admission
and completed async work can remain rooted after a callback-registration race.
Both are reproduced despite green suites; see the
[revision3 code review](../../.omx/context/r05a-code-review-r3-20260908.md).
The [architecture review](../../.omx/context/r05a-architecture-r3-20260908.md)
returned BLOCK on the same two cleanup failures. Its initial public exception
escape wording was corrected: the wrapper catches it, but internal completed
work remains rooted. Both frozen-source
reviews are complete; test-only revision4 regressions now precede production
repairs. Revision3 manifests and passing gates remain historical evidence, not
source approval or bounded R05A/full R05/project completion.

## Historical revision4: terminal cleanup repair

The new [16-file revision4 manifest](../../.omx/context/r05a-review-r4-20260908.sha256)
has SHA256 `e2cdcd67e8db39547547eced8d7416a8e7c84a05f9b170866ed9d51886873166`.
Only `_execution.py`, `server.py` and `test_tool_timeout_runtime.py` changed since
revision3. Terminal cancellation now releases capacity for queued Futures and
pre-entry Tasks. Retention/late-observer/sync-rejection cleanup rechecks terminal
state around callback registration and loop closure, without private loops,
polling or new tool exposure. Truly unfinished work remains conservatively owned.

Parent independently recorded5pre-fix behavioral failures. Six regressions now
pass; the sixth composed helper case was added during repair and has no recorded
pre-fix RED. The exact registration tests use real Future hook interleavings,
not thread barriers; earlier separate race probes used thread barriers.

| Fresh parent gate on revision4 | Result |
| --- | --- |
| Focused R05A plus seven consumers |238passed(156+82),2warnings,6.88s|
| Complete root |822passed,8opt-in skips,15warnings,10.09s|
| Complete backend |1075passed,210opt-in skips,4warnings,115.50s|
| Required actual SDK/PostgREST |12passed,zero skips,43.08s|
| Canonical Ruff/mypy |bothRuff PASS,54root/104backend typing PASS|
| Offline lock,16hashes,diff sanity,owned fixture cleanup |PASS|

All runtime gates used four-variable plus pre-import dotenv isolation and
fixture-owned data. No live providers/CRM or existing DB migration. Distinct
fresh-context code-reviewer and architect review identical source under the
[revision4 brief](../../.omx/context/r05a-final-review-r4-20260908.md); verdicts
are not clean approval. [Code review](../../.omx/context/r05a-code-review-r4-20260908.md)
returns REQUEST CHANGES: after-entry already-completed task/Future cancellation
can retain capacity and pending state, and direct sync queued-close cancellation
can falsely report uncertainty before entry. Parent independently reproduced
both after-entry variants. Architect's initial CLEAR was reopened against that
new evidence; its [revised verdict](../../.omx/context/r05a-architecture-r4-20260908.md)
is BLOCK after independent reproduction. Both lanes' extended addenda confirm
a second HIGH: Future acquisition before mark_started can be misclassified as
not_started although cancellation failed, allowing late effects and same-ID
redispatch. The architect independently reproduced two effects on retry.
Revision5 test-only matrix has ten cases (terminal task/Future success, exception,
malformed result; sync queued close; sync/async timeout and caller cancellation
in the acquisition gap). Parent independently10failed/60deselected0.44s on
unchanged R4 production. Bounded source repair now follows that RED; revision4
evidence stays immutable and its full16file manifest is not the moving R5 tree.
No earlier verdict is promoted to current approval merely because suites pass.

Supplemental script mypy remains outside canonical src typing:32errors in7files
with13checked. Its scope is not proven equivalent to the historical19count.
The [read-only map](../../.omx/context/c09-script-diagnostics-20260908.md) also
records two CLI callback-shape mismatches; those scripts were not executed or
repaired by R05A.

## Historical revision5: cancellation and acquisition-gap repair

Only `tools/server.py` and `tests/test_tool_timeout_runtime.py` changed from R4.
The [16-file R5 manifest](../../.omx/context/r05a-review-r5-20260908.sha256) has SHA256
`5fb0c34195c09d0ea8b06bae2777ce78e33b111370cfb7c4f22da25f94c759ec`.
The [review brief](../../.omx/context/r05a-final-review-r5-20260908.md) has SHA256
`e9db7a7c9bfc655643c501ef9f8039f00af1b70a3e07bf0eba02bff1d86ca6ba`.

R5 distinguishes queued pre-entry cancellation from potentially acquired work,
retains uncertain/fenced attempts when cancellation cannot prove prevention,
observes completed task/Future results, consumes async wrapper exceptions, and
contains malformed late normalization without replacing caller cancellation.
Cancellation request guards prevent repeats; returned-work ownership remains
until actual completion. No private loop, hard-stop or durability claim added.

Ten regressions had parent RED on unchanged R4 production, including deterministic
unconsumed-wrapper failure after strengthening. Final test scheduling correction
yields for terminal callbacks and narrows wrapper capture; it has GREEN evidence,
not a separately claimed pre-fix RED. Replay/fence is asserted both before and
after late effects. See [execution ledger](../../.omx/plans/root-tool-timeout-execution-20260908.md).

| Fresh parent gate on frozen R5 | Result |
| --- | --- |
| Root suite |832passed,8opt-in skipped,15warnings,9.28s|
| Backend suite |1075passed,210opt-in skipped,4warnings,110.14s|
| Focused plus seven consumers |248passed(166+82),2warnings,6.28s|
| Mandatory actual root SDK/PostgREST |12passed,zero skips,40.39s|
| Canonical static |BothRuff; mypy54root/104backend PASS|
| Offline lock |122packages PASS|
| Identity, whitespace, fixture cleanup |16hashes/diffcheck PASS; owned containers/networks absent|

All runtime gates used exact four Supabase unsets plus pre-import no-dotenv guard.
Existing PG16/PostgREST13.0.7 images and disposable owned data only. Fresh distinct
code-reviewer and architect inspected identical frozen source. [Code review](../../.omx/context/r05a-code-review-r5-20260908.md)
returns REQUEST CHANGES with two HIGH: async foreign-loop returned work is marked
done/released while physically pending, and scoped post-call denylists are omitted
before initial writes and cached replay. [Architecture](../../.omx/context/r05a-architecture-r5-20260908.md)
returns a corrected final BLOCK on both findings, superseding its initial WATCH
and foreign-loop clearance after exact API-path and counter interpretation were
corrected. Parent and code reviewer independently reproduced that early release;
sticky uncertainty remains intact, but physical ownership does not.
No unsupported clearance is used as approval. R6 test-only regressions precede
any production GO; R5 manifest/gates remain historical once those tests move.
Green suites do not clear blockers or approve the source.

## Current revision6: foreign-loop ownership and scoped post-call policy

The [R6 manifest](../../.omx/context/r05a-review-r6-20260908.sha256) freezes16files,
SHA256 dfb4b165cc621e489c2e7ef61b9bf8729596895328c41042e352941456916dfb.
The [immutable review brief](../../.omx/context/r05a-final-review-r6-20260908.md)
has SHA256 0ce325d8d24972d1de1501a3fc3cc8f6e8c5a812f8e1ff528e14fe8f1c276971.
Only server.py and services/post_call.py changed in production relative to R5;
runtime, post-call uncertainty and post-call security regression files changed.

Foreign-loop returned work now bridges owner-loop completion and cancellation,
retains physical source work after local waiter cancellation and preserves the
original budget. Owner-loop completion timestamp is captured before scheduling
local delivery. Post-call policy derives current session authority before scoped
deny collection and keeps its internal allowlist fixed. These changes have
independent bounded review, not production or durable-execution certification.

Parent independently reproduced12newRED before repair: seven foreign-loop cases
(including close as first cancellation, READ and successful Task/Future outcomes),
plus five scoped-policy cases covering tenant/agent before initial writes/replay.
All12 now pass. Test chronology/hashes are in the execution ledger.

| Fresh parent gate on frozen R6 | Result |
| --- | --- |
| Root |844passed,8opt-in skipped,15warnings,9.12s|
| Backend |1075passed,210opt-in skipped,4warnings,119.10s|
| Focused3 plus7 consumers |260passed (177+83),2warnings,6.73s|
| Actual root SDK/PostgREST |12passed,zero skips,42.68s|
| Canonical static |both Ruff, mypy54root104backend PASS|
| Offline lock |122packages,0.67ms PASS|
| Identity/cleanup |all16hashes and diffcheck PASS; owned fixture cleanup verified|

Exact four Supabase unsets and pre-import BaseSettings guard were used for all
runtime checks. Existing PG16/PostgREST13.0.7 only, disposable fixture resources;
no live services targeted, deployments or dependency changes. Existing unrelated
Docker resources were untouched. Broader script-only typing debt remains open.

The fresh code-reviewer returned an initial REQUEST CHANGES with one HIGH about
`get_transcript` not being exposed as a model tool. The absence is confirmed;
the inferred exposure requirement is disputed against the approved direct-helper
boundary and the same explicitly withdrawn R2 interpretation. Current mandatory
PostgREST coverage uses direct own/foreign helper reads. Its independent addendum
withdraws that HIGH and returns **APPROVE with zero issues**. No registration or
approved-plan change was made. See the
[R6 code-review calibration record](../../.omx/context/r05a-code-review-r6-20260908.md).

Fresh architecture review started after the code lane completed and returns
**CLEAR**, confirmed by a precision addendum: classification versus registration
is maintenance caution, not a formal WATCH finding. The addendum also accurately
distinguishes queued concurrent-future and unfinished asyncio-task cancellation,
and root direct-helper PostgREST coverage from canonical backend readback. See the
[R6 architecture record](../../.omx/context/r05a-architecture-r6-20260908.md). Initial
parallel dispatch and subsequent code-lane restoration were capacity-limited,
so this is sequential independent review, not a claimed parallel run. All16
source/test hashes still match. Neither lane was replaced by the author or parent.
Combined recommendation: **APPROVE for bounded, local R05A only**. R5
REQUEST CHANGES/BLOCK and initial R6 calibration remain historical. Closure rests
on passing frozen gates plus both independent verdicts, not green tests alone.

The parent additionally verified retained foreign-loop physical work after the
caller event loop closes, including one cancellation request, one late effect,
permit release only after terminal completion and a persistent same-session
uncertainty fence. The isolated
[supplemental probe](../../.omx/context/r05a-r6-closed-caller-loop-probe-20260908.py)
passed without external I/O; it is not a restart/durability guarantee.

### Verification isolation correction on the unchanged snapshot

Subsequent inspection found that `tests/test_crm_scope_call_sites.py:145` imports
`scripts/pipecat_chat.py`, whose module body directly calls `load_dotenv`.
The original four unsets plus Settings guard do **not** intercept that call;
the earlier root/focused runs cannot prove that repository dotenv loading did
not occur. No secret contents were inspected or reported, and no live-service
execution is inferred, but those runs are not evidence of complete dotenv
isolation.

The new [command-local runner](../../.omx/context/r05a-r6-isolated-pytest-20260908.py)
retains the four unsets/Settings guard and intercepts DotEnv file streams BEFORE
app/test imports. Only files below the newly allocated owned fixture directory
may be read; other dotenv file attempts receive an empty stream. It preserves
explicit fixture-owned dotenv behavior without editing any test module.
Runner SHA256: `0ee5cc6b0333e2a6c71b3eec7eb34e4456be50cfc7733c6a573af835650d1415`.

| Replacement parent gate, same 16 frozen hashes | Result |
| --- | --- |
| Complete root |844 passed,8 opt-in skips,15 warnings,9.31s;2 non-fixture dotenv reads blocked|
| Focused plus consumers |260 passed,2 warnings,6.34s;1 non-fixture dotenv read blocked|

Both replacement runs exit0 and preserve fixture dotenv tests. The initial
runner attempt omitted the repository import path, causing a root collection
error and three focused namespace-import failures; correcting only the runner
restored the same path as the previous `python -c` command. Those failed harness
attempts are not application regressions or passing evidence. Backend/PostgREST
gates and independent source verdicts above were not rerun by this correction;
their source remains unchanged. No product/test/approved-plan bytes moved.

## Remaining project work

The full completion ledger remains authoritative:
[finish-project-20260905.md](../../.omx/plans/finish-project-20260905.md).
All still-open requirements, including R05B, managed CRM, live engine/provider/
media paths, tracked release/CI, deployed operations and the unresolved deferred-
integrations scope choice, are retained. No commit, deployment, external write,
existing database migration, dependency change or unrelated cleanup occurred.
