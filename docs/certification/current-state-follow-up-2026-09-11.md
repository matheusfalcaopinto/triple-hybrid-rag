# Current-state review follow-up — 2026-09-11

Whole-project recommendation: **REQUEST CHANGES**. Independent architecture:
**BLOCK for production**, WATCH only for a constrained single-process candidate
with affected handoff paths disabled. This adds current evidence to the existing
closeout review; it does not reopen locally repaired findings without evidence.

## Findings and current disposition

- **SEP11-S1 / HIGH, C05/C10 — locally repaired; see closure below:** the reviewed
  pre-repair unknown `call.created` projection accepted agent
  and version IDs without tenant/agent/version ownership validation
  (`backend/src/control_plane/services/call_service.py:461-475`, historical lines).
  The gateway selected version policy by ID alone (`services/tool_gateway.py:377-382`,
  historical lines).
  Independent FKs do not establish the missing relationship. A faulty or
  compromised authenticated engine producer could bind a tenant's call to a
  foreign tool policy. This is source-confirmed, not an unauthenticated exploit
  or executed cross-tenant CRM reproduction. The completed S1 repair validates
  the ownership chain at ingestion and fresh tool authorization, with actual
  route/transaction regressions and independent bounded approval below.
- **SEP11-S2 / MEDIUM, C05/C12 — locally repaired; see closure below:** pre-repair
  handoff replay looked up tenant plus caller key but returned the existing
  handoff with the current request's call ID (`backend/src/control_plane/api/routers/calls.py:2143-2151`,
  historical lines). Parent regressions also reproduced public-key event overflow,
  cross-tenant event loss and duplicate-race integrity failures. The completed
  repair validates exact call/mode/reason identity, returns persisted identity,
  recovers only reservation insertion conflicts and gives new requested events
  a handoff-ID-based namespace. Actual local/PostgreSQL acceptance and independent
  bounded approval are recorded below; full C05/C12 remain open.
- **SEP11-S3 / MEDIUM, C10/C12, sibling-engine boundary:** a new warm handoff
  expires at call creation plus ten minutes, not handoff creation
  (`../hermes-call-engine/src/opencall_engine/api/calls.py:120,1446-1449`).
  Product persists returned bridging/expiry at its calls router:1318-1322,
  then rejects expired admission at :768,790-794; engine signaling also rejects
  expiry at its calls router:540-543. An otherwise eligible older call can
  receive an unusable handoff. Source-backed inference, not a live reproduction.
  Anchor new expiry to durable handoff creation and preserve it on retry. Product
  line references were refreshed after S2; sibling evidence is from the preceding
  review, not a new engine inspection or executed reproduction in S2.
- **SEP11-S4 / LOW, C14 — locally repaired; see S4/U1 closure below:** pre-repair
  production configuration readiness omitted the dedicated gateway token.
  `backend/src/control_plane/app.py:79-85` now requires a nonblank token when
  either CRM flag is enabled outside development, before DB/broker startup.
  Dedicated-token admission in `auth/deps.py:146-156` remains unchanged.
- **SEP11-U1 / LOW, C03/C13 — locally repaired; see S4/U1 closure below:**
  pre-repair API key copy marked success before clipboard completion. The
  handler at `frontend/frontend-mookup/src/pages/settings/SettingsApiKeys.tsx:138`
  now awaits success, handles unavailable/rejected clipboard safely and guards
  stale feedback/timers. Showing the newly issued key once is not itself a
  vulnerability. Mock-mode Billing navigation still leads to an explicitly
  unavailable route; that separate lower-priority UI coherence gap remains.

Existing open requirements remain: producer handoff publication/fetch/replay
continuity, process-local tickets, best-effort notifications, governed live
harness execution, R05B and authenticated managed CRM delivery, immutable tracked
release/CI, and all live provider/media/deployed recovery qualifications. The
STT diagnostic credential boundary, bounded ngrok/harness repairs and configured
static gate were subsequently closed in C09D; its report is
`.omx/context/c09d-operational-static-final-20260911.md`, not live certification.
The v2 consumer, replay lock ordering, earlier standalone CRM isolation and
C09B CLI repairs are present and must not be described as wholly absent.

## Simulation voice authorization — 2026-09-12 UTC

The simulation signaling proxy now rechecks the ticket user's current tenant
authority and persisted media/state before connection, after handshake, before
each frame and while idle. Initial lookup/rollback and fresh authorization
sessions are bounded; all relay tasks are canceled and joined. Shared operator
policy preserves active superuser and noncreator-operator access, both active
and ready engine states, and the distinction between operation and voice expiry.

Final frozen evidence: **78 authorization tests passed**, including **39 real
PostgreSQL cases**; **1,317 backend passed/290 opt-in skips**, **1,155 root
passed/10 opt-in skips**. All four canonical static gates and targeted typing
passed. Independent code review: **COMMENT**, zero source findings; architecture:
**WATCH**, no blocker for this repair. Combined bounded **COMMENT**.

Per-frame DB cost, check-to-write races, process-local tickets and independent
WebRTC-media termination remain limitations. No live/hosted/deployed readiness
is implied. Detailed RED/GREEN history, source hashes, test limits and cleanup:
[simulation voice authorization](simulation-voice-authorization-2026-09-12.md).
The full-project **REQUEST CHANGES / production BLOCK** verdict is unchanged.

## Candidate CI scaffold — 2026-09-12 UTC

A manual no-publish GitHub-hosted workflow and stdlib candidate wrapper now exist
locally. They require reviewed explicit engine repository/commit/browser inputs,
tracked clean exact-HEAD snapshots and provisioned runtime paths; the wrapper
reuses the existing `verify_p0_p1.sh all`, with inherited credentials and pytest
bypass flags excluded. No workflow was published/dispatched, and no dependency
installation or Docker provisioning was performed by this continuation.

Final local evidence: **1,155 root tests passed, 10 opt-in skips**, including41
new wrapper/workflow cases; earlier focused73 passed. Four canonical static
checks, strict typing for the two changed Python files, YAML parsing and all
six shell-block syntax checks passed. Regressions caught/fixed venv symlink
identity loss, inherited Git context, inputs-only CLI coupling and ignored Vite
dotenv admission. Local synthetic Git/shell tests do not prove hosted execution.

Independent code/spec/security **APPROVE**, zero findings; architecture **WATCH**
for hosted qualification and runtime provenance. Combined bounded **COMMENT**.
Seven frozen inputs and exact old verification-document bytes are retained in
`.omx/context/ci-candidate-closeout-20260912.md` and its evidence index.

The immutable tracked release, actual reviewed engine/browser composition and
complete hosted all-gate run remain required. Python patches/runner/fixture tags
and external browser provenance are not fully immutable. This advances C09/C15;
it does not close managed CRM, producer handoff, live/deployed qualification or
the overall **REQUEST CHANGES / production BLOCK** verdict.

## CRM filter grammar follow-up — 2026-09-12 UTC

The historical R02 raw-OR input concern has a bounded source repair: one private
helper quotes values in customer lookup/search and call customer resolution.
Real local PostgREST RED reproduced wrong customer identity within the same org,
punctuation failures and broadened search results. No cross-org bypass was
demonstrated. Existing tenant predicates, aliases and ILIKE pattern behavior
are preserved; this is grammar containment, not literal-only search.

Final real PostgREST: **28 passed, zero skips**. Full root: **1,114 passed,
10 opt-in skips**. Full backend: **1,278 passed, 251 opt-in skips**, terminal
exit0. Four configured static gates and targeted strict typing passed.
Independent five-file code/spec/security review: **COMMENT**, zero findings;
architecture: **CLEAR**. The code reviewer withheld APPROVE because the only
available LSP service skipped Python files; those results are not coverage.
Actual Python mypy/Ruff results remain separate passing evidence.

Detailed scope, RED/GREEN logs, nine frozen inputs, review and limits:
`.omx/context/crm-filter-closeout-20260912.md`. All seven fresh scratch roots
are recoverably in Trash; child receipts and raw evidence remain retained.
No fresh frontend, aggregate release, live CRM/provider or deployed proof is
claimed. Historical R02 evidence is preserved, not retroactively rewritten.

The managed CRM inventory is corrected: gateway16 includes request_handoff,
so root36 overlaps fifteen handler names, leaving twenty-one without homonymous
gateway handlers. This is not an approved parity/drop decision. Managed session/
credential/post-call ownership, producer handoff and release/live gates remain
open. Local no-publish CI scaffolding is still a feasible follow-up; remote
qualification requires explicit immutable engine/runtime/destination inputs.
Whole-project **REQUEST CHANGES / production BLOCK** remains unchanged.

## Backend PostgreSQL cleanup closure — locally complete

Bounded R3 code **APPROVE**, independent architecture **CLEAR**; zero remaining
findings across eleven primary files. Ten deficient finalizers and shared startup
now remove exact-owned anonymous volumes, report cleanup errors and preserve
primary failures. Six async fixtures also protect construction/disposal failures.
Independent review reproduced warning-filter exception masking; direct exception
notes resolved it without adding a resource-management framework.

Final backend: **1,277 passed, 236 opt-in skips**, four existing warnings.
Selected integration: **80 passed** (48 fast, three actual cleanup cases,
28 other PostgreSQL cases, one offline SQL case). Four configured static checks,
targeted typing, 11 child-isolation proofs and the unchanged root gate regression
passed. Three final Docker resource sets have exact identity/absence receipts;
all twelve fresh scratch roots are recoverably in Trash. No provider, deployment,
existing database, dependency or Git-publication action occurred.

Full source/evidence/review boundaries:
`.omx/context/backend-pg-cleanup-closeout-20260911.md`.
This is local C09/C10 test-infrastructure progress, not closure of the whole
project, remaining producer handoff defects, managed CRM or release/live gates.

## S4/U1 readiness and clipboard closure — locally complete

Bounded code/spec/security **APPROVE**, independent architecture **CLEAR**,
zero actionable findings. Both reviewed the same39 frozen inputs and verified
them before and after: `.omx/context/s4-u1-review-r1-20260911.sha256`, digest
`7a7028b80ef00a8f7517544df83b3177dd36d79927b6689c36a3b16568fada2a`.
Full source/test scope, diagnostics, raw evidence, limits and cleanup:
`.omx/context/s4-u1-closeout-20260911.md`.

Parent backend regression:27 failures before repair, then166 focused passes
(51 new cases). Fresh full backend:1229 passed,233 opt-in integration skips,
four existing warnings. Eleven child-isolation proofs, four canonical static
checks and new-test strict mypy pass. Browser regression goes RED to GREEN
across ten controlled result snapshots in one test;29 selected frontend static
tests, TypeScript and an isolated production Vite build pass. No real dotenv,
existing DB, clipboard, provider or deployed environment was used.

This verifies token presence and local clipboard feedback ownership, not live
token interoperability, managed CRM delivery, OS permissions or media. Sibling
handoff expiry/continuity and whole C01-C15 remain open. Historical root/full
frontend evidence below and in the ledger is not presented as rerun here. Six
exact scratch roots were moved to Trash and verified recoverable; no user data
or shared cache was removed. No source was committed or published.

## Independent evidence and fresh preceding-turn verification

- `/root/current_code_review_sep11`: REQUEST CHANGES; 36 files/excerpts.
- `/root/current_architecture_sep11`: BLOCK; 28 files/excerpts, including narrow
  read-only sibling integration inspection. Installed architect prompt on a
  separate supported native agent; unavailable preset was not self-substituted.
- `/root/current_frontend_sep11`: COMMENT; 53 files/excerpts. Counts overlap.
- Parent root: 973 passed, 8 opt-in skips, 15 warnings, 10.13s.
- Parent backend: 1075 passed, 210 opt-in skips, 4 warnings, 105.33s.
- Parent frontend: 37 focused client/contract/static tests and `tsc --noEmit`
  passed; full browser/build/live-media tests were not rerun in this follow-up.
- Canonical Ruff and mypy passed (54 root/104 backend files); wider mypy still
  reports 14 errors in four files. Contract manifests and `git diff --check`
  passed. Twelve offline defect observations passed in 1.01s; this demonstrates
  defects, not repaired acceptance.
- All runtime pytest used the pinned preimport dotenv guard. Root blocked one
  outside-fixture attempt before reading; backend/probe had zero. No real
  credentials, provider/CRM/network probe, existing database or deployment used.
  Three exact disposable roots were inspected, removed and verified absent.
- Release inputs remain untracked: both Python locks, frontend manifests/lock,
  contracts and twelve Alembic revisions. No CI workflow was found. Current
  remote naming does not establish intended destination; no remote was changed.

## C09C bounded validator repair — this continuation

Changed only `tool_tests/tool_validator.py` and `tests/test_tool_validator.py`
in source/test scope. Artifact/ledger updates record the result. The validator
now requires consistent completed Responses streams, explicitly forbids tool
execution, uses SDK-native request types, owns one lazy client and one catalog
snapshot, closes resources, preserves cancellation/failure precedence, rejects
empty catalogs, and exports categorical diagnostics rather than provider text.

Parent acceptance went RED before source changes, then a matrix audit reproduced
six additional failures before a second repair. Final **62 targeted tests pass**;
full root **1033 pass, 8 opt-in skips, 15 deprecation warnings**. Strict two-file
mypy, scoped/canonical Ruff, canonical source mypy, protected/contract manifests
and `git diff --check` pass. Wider typing is still nonzero: **12 errors in three
files**, exactly the prior errors minus the validator's two diagnostics.

Independent bounded code review: **APPROVE**. Independent bounded architecture:
**CLEAR**. Both checked the same five-entry manifest, digest
`eb39020721f65556125740c7586d2edc6e27baf5c3b865f9490059b271a51928`.
Evidence: `.omx/context/c09c-execution-20260911.md` and
`.omx/context/c09c-final-review-r1-20260911.md`.

The deliberate SDK-internal frame identity used to recover masked cancellation
is a version-sensitive maintenance seam: rerun the installed-SDK regressions on
upgrades. This repair certifies neither handler execution nor a live provider.
Backend/frontend runtime suites were not rerun within the C09C repair;
preceding results above are separately dated, and later backend runs are recorded
in the S1/S2 closures below. Disposable test fixtures were
removed; existing databases and user data were untouched. Full C01-C15 and the
native goal remain open. This local approval does not approve the whole project.

## S1 owned call-policy repair — locally complete

Bounded review: **APPROVE**. Independent architecture: **CLEAR**. Both reviewers
verified the same 16-entry frozen r2 manifest, digest
`0d21d71b64dd5cbc6e43a4c7785e7634bec0547630a26489f0fa8f8b361d41ff`.
Full evidence: `.omx/context/s1-final-review-r2-20260911.md` and
`.omx/context/s1-execution-20260911.md`.

Production changes are limited to `backend/src/control_plane/services/call_policy.py`,
`call_service.py` and `tool_gateway.py`. One shared read-only resolver checks the
tenant-agent-version relationship. Created events cannot silently change existing
pins, even before the service's stale-sequence shortcut. Fresh tool invocations
on invalid bindings are denied categorically; archived historical policies,
explicit null-version compatibility, durable audit replay and reservation commits
remain intact. No migration, active-policy substitution or historical-row repair.

Parent final full backend: **1146 passed, 215 opt-in skips**, four existing
deprecation warnings. Dedicated actual PostgreSQL: **5 passed**, using fresh
schema-created owned containers, not migrations. r2 focused ownership/gateway/
observability: **102 passed**. Backend source/tests Ruff and source mypy105 pass;
protected historical entries, contract manifests and diff checks pass with
explicit S1 supersession of the old simulator tool_gateway.py hash.

Final runtime gates used the pinned dotenv guard; importing-child tests also used
an independently proven/reviewed command-local bootstrap. No real dotenv reads,
provider/CRM calls or existing database access. Every owned test root/container
was removed and absence verified. One stale observability fixture and missing
response/log/fresh-audit sentinel assertions were fixed before final approval.

This closes S1 only. Root/frontend runtime and wider static gates were not newly
certified; opt-in skips and live qualification remain unverified. Nullable policy
provenance and broader database enforcement remain separate design considerations.
S2 was the next bounded correction at that checkpoint and is now locally closed
below. Whole-project REQUEST CHANGES and production architecture BLOCK remain.

## S2 handoff-idempotency repair — locally complete

Bounded review: **APPROVE**, three changed files, zero findings. Independent
architecture: **CLEAR**. Both reviewers verified all 17 frozen entries before and
after review; parent reverified them before closure. Manifest digest:
`4728be0ac779b20bde9ce372859939f7806029c6156461871413829fa910e41f`.
Evidence: `.omx/context/s2-final-review-r1-20260911.md` and the unchanged frozen
`.omx/context/s2-execution-20260911.md`.

Production changes are limited to `backend/src/control_plane/api/routers/calls.py`
(65 insertions, 10 deletions against the pre-S2 snapshot), with two new tests:
`backend/tests/test_handoff_idempotency.py` and
`backend/tests/test_handoff_idempotency_postgres.py`. Shared route-local lookup
and exact equality cover ordinary replay and the losing concurrent insertion.
Conflicts return categorical 409; replay preserves stored identity, requester
authority and snapshots. Savepoint entry/release, event creation and outer commit
remain outside insertion-conflict recovery. Requested event keys are exactly
`handoff:{handoff.id}:requested`, disjoint from the legacy suffix domain. No
schema/migration, global rollback, new dependency or engine dispatch was added.

Parent final **32 local tests passed** and **18 actual PostgreSQL tests passed,
zero skips**. Full backend: **1178 passed, 233 opt-in skips**, four existing
deprecation warnings. Local32 is included in that full run; PG18 was separately
executed, while other skipped lanes remain unverified. Nine-file preservation:
183 passed/124 opt-in skips. Backend source/tests Ruff, source mypy105, protected
manifests and diff checks passed. Code-review diagnostics that skipped `tsc` are
not Python LSP proof; the executed static gates are the evidence here.

Real PG tests exercise separate backend PIDs, concurrent insertion conflict and
winner reread, first-inserter rollback, subsequent same-session commits and a
real commit followed by an injected acknowledgment error. The tests preserve
durable row/event state and discard pending callbacks without duplicate effects.
They do not turn best-effort broker notifications into guaranteed delivery.
Creation/replay has no engine/CRM/ticket effects; fake claim dispatch is tested,
not live provider behavior. Savepoint-release failure has no dedicated regression;
the independent architect judged this optional because release is outside the catch.

All pytest used the pinned parent guard; importing-child tests also used the
independently proven child bootstrap. Zero outside-fixture dotenv reads. Every
owned root/container/volume was removed and absence verified. PostgreSQL used
fresh schema-created local containers, not migrations or existing databases.
No real credentials, live provider/managed CRM, sibling source or deployment changed.
Root/frontend runtime, wider static checks and live/deployed qualification were
not rerun for S2. The native goal and full C01-C15 remain open.

## What is working well and should be preserved

- The product boundary is coherent: frontend calls the control plane; provider
  and media ownership belongs to the separate engine. Configured-origin signaling
  proxying keeps upstream bearer tokens out of browser-controlled destinations.
- v2 ingest and handoff consumption are real implementations, not placeholders.
  Replay acquires the call lock before rereading authoritative history; campaign
  reservation commits before engine I/O. Do not discard these repaired boundaries.
- CRM execution derives tenant context server-side, rejects model-supplied tenant
  identifiers, and represents uncertain writes explicitly instead of blindly
  retrying a possible side effect.
- Frontend tenant/session race handling, SSE reconciliation and simulator recovery
  have focused regression coverage. The intentionally removed embedded RAG is not
  an accidental missing module and should not be restored as cleanup.

## Optimization assessment

No latency, throughput, memory or load profile was performed in this review.
Consequently, there is no evidence for calling the repository globally optimized
or for promising a quantified speedup. Concrete candidates for later measurement:

- Active calls combine periodic refetch (`CallsActive.tsx:24-29`) with SSE-driven
  invalidation. Measure request duplication and UI freshness before changing the
  fallback polling/reconciliation behavior.
- Large lifecycle modules deserve responsibility-focused extraction only after
  their current transaction, cancellation and retry contracts are protected.
  File size alone is not evidence that an abstraction or rewrite is needed.
- Frontend `strict: false` and the incomplete wider Python gate are maintainability
  risks. Extend effective checks incrementally; a source-only green command does
  not establish coverage of scripts, harnesses or the full frontend contract.

## Recommended order to close the project

1. Preserve the locally approved C09C validation, S1 policy-ownership and S2
   handoff-idempotency boundaries; do not reopen or rewrite them without regression
   evidence. Their local approval does not certify the whole product.
2. Close the producer/consumer handoff sequence and expiry contracts together,
   including replay of already-unmappable records and retries of old requests.
   The sibling engine is a separate write boundary; this report does not authorize
   changing it or deploying it.
3. Finish the governed tool harness, operational scripts and configuration checks;
   retain explicit separation between schema smoke and real handler execution.
4. Capture the intended tracked release inputs and encode complete CI gates.
   Resolve the intended repository destination without assuming its current name
   is wrong. Qualify the exact immutable candidate, not an unrecorded dirty tree.
5. Execute the outstanding provider/media/CRM, database restore/rollback and load
   qualifications for the supported topology. Decide explicitly whether launch is
   single-process or replicated; Redis fanout alone does not make tickets shared.

This ordering is a recommendation, not evidence that any of these open items has
been completed. Product-scope questions and the full completion ledger remain
authoritative.
