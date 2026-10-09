# Simulator durability execution evidence

Status: **bounded local text-simulator durability closure verified**.
Code review **APPROVE**; architecture **CLEAR**. This is not release certification
or completion of the full C12 requirement or aggregate project goal.

## Current outcome

The control plane durably reserves keyed creates/turns before effects, sends each
simulator engine command once, and preserves redacted tool audit/history when a
reply or final database write fails. Database-time fences retain the original
owner/deadline. Parent-first row locking closes the reproduced PostgreSQL deadlock.
Browser reentry and lost-response recovery use scoped opaque IDs and GET readback;
uncertainty and read failures do not become fabricated success or automatic POSTs.

| Final gate | Verified result | Boundary |
| --- | --- | --- |
| Full safe backend | 1075 passed,203 opt-in integration skips | Skips are not passes; PG exercised separately |
| Full root | 348 passed,8 opt-in integration skips | No new live/provider proof |
| Mandatory simulator/gateway/transaction PostgreSQL | 33 passed,0 skipped | Includes real deadlock RED→GREEN |
| Full backend PostgreSQL file-list | 392 passed,0 skipped | Disposable migrated databases only |
| Standard frontend wrapper | 73 passed,0 skipped; TypeScript/build passed | Includes actual API+DB simulator regression |
| Full static | Ruff passed; strict mypy52 root/104 backend source files | LSP/AST MCP unavailable; not claimed |
| Focused simulator/effect-fence/readback | 91 passed | Full safe backend also includes these cases |
| Exact observability command | 8 passed | Coarse signals, no private metric labels |
| Actual client + actual engine-handler lost reply | 1 fake feed,1 attempt, then CallEngineError | MockTransport; no network/provider execution |

Independent code reviewer inspected **30 scoped files/specs/tests, zero remaining
issues**. The architect separately cleared the fixed lock order and final
frontend recovery architecture. Both distinguish their own source/tool checks
from the complete-suite results forwarded by the execution lanes. Earlier
REQUEST CHANGES/BLOCK verdicts below are preserved as history, not current status.

Final source/test/script identity is captured in
`docs/certification/simulator-durability-source-2026-09-07.sha256` (35 files).
Validate from the repository root with `sha256sum -c` against that file. The
approved PRD/test-spec hashes were not changed.

## Changed scope and simplifications

- Backend: simulator service/router/schema/model, simulator-only HTTP retry
  boundary, tool audit identity, metrics, additive migration and demo legacy seed
  (`backend/src/control_plane/demo/seed.py`). Existing simulation/turn rows and
  the existing parent-lock helper were reused; no new recovery subsystem or
  dependency was introduced.
- Frontend: `AgentTest.tsx`, simulator API/hooks, `simulationRecovery.ts` and
  narrow auth-boundary cleanup. Recovery separates durable identity from
  route-local rendering; browser storage contains no prompt/tool payloads.
- Verification: backend durability/PG/effect-fence/readback/engine-boundary/
  migration/fixture tests; rendered and real-API browser recovery; nullable API
  contract and pre-entrypoint navigation regressions. Fixture HMR is disabled;
  bounded fixture startup retry never wraps application assertions or mutations.
- Documentation/gates: `backend/README.md`,
  `docs/development/PROJECT_VERIFICATION.md`, this evidence record, its source
  manifest and native-goal ledger/handoff; `scripts/verify_p0_p1.sh` now includes
  the mandatory PG simulator file and its root fence test enforces inclusion.

Non-blocking maintenance notes: history reconstruction still performs per-turn
audit queries (page cap100); batch these if measured history load warrants it.
The frontend 404 classifier has a message fallback for unstructured errors.
Neither point is a demonstrated remaining durability failure or a performance
benchmark. Initial frontend implementation had no captured executable RED;
the final three reviewer follow-ups do have RED-before-GREEN evidence.

## Historical execution record

The following checkpoints retain the findings, failures and then-current pending
work in chronological order. The current outcome above supersedes their interim
status and counts; the separate remaining-scope section still applies.

The prior turn reproduced an actual-client/actual-engine-handler lost-response
failure: one control-plane invocation completed three fake engine feeds under
one turn ID. Independent source review was REQUEST CHANGES / architecture BLOCK.
The approved bounded repair contract is in
`.omx/plans/prd-simulator-durability-20260907.md` and its test specification;
`.omx/plans/simulator-durability-handoff-20260907.json` pins the approved hashes.
This continuation explicitly transitioned into native-goal execution. The
authoritative full-project ledger remains `.omx/plans/finish-project-20260905.md`.

## RED evidence before backend implementation

Using the backend's installed environment, NVMe TMPDIR, and cleared Supabase
credential variables:

```bash
cd backend
env TMPDIR=/mnt/nvme1tb/voice-agent-review-UmGcpk \
  SUPABASE_URL= SUPABASE_KEY= SUPABASE_SERVICE_ROLE_KEY= SERVICE_ROLE_KEY= \
  .venv/bin/python -m pytest tests/test_agent_simulation_durability.py \
  tests/test_agent_simulations.py tests/test_sse_tickets.py \
  tests/test_engine_signaling.py -q
```

Result: **5 failed, 114 passed, 1 warning**. New failures prove:

- missing create key accepted (201 instead of 422);
- one ambiguous text-turn request dispatched three HTTP attempts instead of one;
- an independent observer saw no committed simulation or queued Call before
  engine start;
- repeated client turn key produced distinct turn IDs and duplicate execution;
- tool success followed by engine failure returned 503 without retained
  uncertain turn history.

These are executable failure proofs, not passing durability coverage. The new
PostgreSQL file initially contained schema checks only and must be expanded to
independent-session execution/race tests before approval.

## Verification infrastructure

- `scripts/verify_p0_p1.sh integration` now includes
  `backend/tests/test_agent_simulations_postgres.py`. Its root command-contract
  test was updated without weakening suite inclusion checks. Fresh root result:
  **348 passed, 8 skipped**; initial stale command expectation failed once before
  being aligned. Scoped Ruff and shell syntax checks pass.
- `backend/tests/simulation_browser_server.py` is an opt-in real-API fixture.
  It requires a migrated SQLite file in its owned temporary directory,
  development/fake mode, live effects and Redis disabled, and loopback
  token-protected test controls. Only the fake engine accessor is replaced;
  product authentication, authorization, DB transactions and routes stay real.
  Counters expose fake executions and stored audit counts, not private payloads.
- Fixture safety tests: **6 passed**. Scoped Ruff and strict mypy pass for the
  fixture and its tests. Actual browser recovery verification is still pending.
- Seed compatibility RED: the new defaults exposed a historical demo simulation
  as `ready` instead of `legacy`. The seed now explicitly retains a historical,
  read-only simulation, sticky prior voice use, turn sequence1 and next sequence2.
  Demo-seed plus fixture checks passed **14 tests**, followed by **2 focused
  legacy tests** proving real authenticated GET detail/history can read the
  older tool-result format without claiming recovered engine state.

## Early independent implementation review

The code/spec/security reviewer inspected the in-progress backend implementation
and returned **REQUEST CHANGES**, not a final frozen-source verdict. Actionable
gaps were fresh authority (no cached membership fallback), atomic database
text/voice admission, closing auth-check transactions before external I/O,
commit-failure uncertainty recovery, parent active-turn fencing during
finalization, and simulation-scoped cursor validation. These findings were
sent to the backend executor and regression-test owner. Final independent
code and architecture reviews are still required after implementation settles.

An independent acceptance-coverage audit returned **PARTIAL**. It identified
missing PostgreSQL expiry/final-commit/legacy coverage, real-API browser recovery,
durable pending-turn browser ownership, and metric assertions. Those gaps were
routed to the implementation/test owners; a passing initial subset is not
acceptance evidence for the complete frozen contract.

The separate authenticated readback suite
`backend/tests/test_simulation_readback_contract.py` initially produced **1 failed,
9 passed**. Current status links, nullable legacy audit identity, scoped/ordered
pagination, missing-auth and current revocation checks passed. The failure
reproduces raw historical nested tool payloads in both response representations,
including credentials/contact data inside lists. It uses synthetic data only.
The backend projection repair then passes all10 readback cases.

`backend/tests/test_simulation_engine_boundary.py` adds28 no-network actual HTTP
client cases: create/text each reject asynchronous202, unexpected statuses,
retryable failures, timeouts, malformed/non-object payloads, wrong identities
and invalid dates with exactly one HTTP attempt. Four additional real-auth API
cases prove202/mismatched identities persist as uncertain, are readable/replayable
with the same representation, and do not issue another engine request.

Combined command using the same isolated environment:
`.venv/bin/python -m pytest tests/test_simulation_engine_boundary.py tests/test_simulation_readback_contract.py -q --tb=short`
passes **42 tests, 2 deprecation warnings in13.47s**. Scoped Ruff and strict mypy
pass for both files. These checks do not prove PostgreSQL races, live engine
behavior, or the separate full regression gates.

## Interim complete backend run

During concurrent implementation, `.venv/bin/python -m pytest tests -q --tb=short`
with the isolated environment finished **4 failed, 1046 passed, 194 skipped,
4 warnings in100.95s**. The skips are integration opt-in gates, not passing
integration evidence. Two expiry tests had used the storage name `failure_code`
instead of the frozen API field `error_code`; the test owner corrected them.
Two real stale-finalization failures raise `MissingGreenlet` when projecting
expired ORM state after a missed finalization fence. Later focused fixes must
not be reported as a rerun of this whole suite.

## Actual PostgreSQL RED evidence

The test lane ran the new PG file against newly owned migrated databases after
capacity checks (root12,790,677,504 bytes; NVMe35,712,925,696 bytes):
`RUN_POSTGRES_MIGRATION_INTEGRATION=1 .venv/bin/python -m pytest tests/test_agent_simulations_postgres.py -q`.
Result: **5 passed, 4 failed in24.65s**, zero skips. Failures reproduced missing
legacy backfill and delayed same-key replay/different-text/voice admission while
an engine request was held. Additional expiry/final-commit/both-order and metric
cases are still being added. The full mandatory PG command including the tool
gateway and session-transaction suites has not yet passed.

## Additive migration repair and rollback guard

The backend executor added the legacy backfill, constraints and consistent
unique names. Root took the remaining downgrade guard and wrote
`test_simulation_migration_safety.py`: initial **3 failed, 1 passed** demonstrates
silent keyed-history loss, late NULL-response failure, and missing offline guard.
The repair refuses to drop recovery state, preserving the complete schema and
migration head; legacy-only downgrade/upgrade preserves IDs/text/tool results.
SQLite safety, PostgreSQL offline SQL, existing offline migration, seed and
fixture checks then pass **20 tests, 4 PG opt-in skips in15.66s**. A subsequent
offline RED additionally requires write exclusion before the guard so another
writer cannot add recovery state between the check and DROP. PostgreSQL uses
transactional table locks; SQLite obtains a write reservation with a zero-row
statement. The lock-order amendment passes **4 tests in12.10s**, with scoped
Ruff/mypy clean. The independent architect returned guard-only **CLEAR** and
confirmed that new durability columns do not overwrite historical source state.
No existing database was migrated.

## Follow-up implementation and review checkpoint

The test lane subsequently reported **20 PostgreSQL durability/migration tests
passed in58.76s**, including real guarded-downgrade refusal. Its preflight showed
12,691,111,936 bytes available on root and34,966,646,784 on NVMe. Owned fixture
teardown completed; the lane found no remaining owned simulation/PG containers
or volumes. This is not the full mandatory integration command.

The backend executor reported **1058 passed, 200 skipped, 4 warnings** in its
full safe local suite, plus scoped source Ruff/mypy. The frontend executor
reported passing TypeScript, build, lifecycle browser and actual API+DB browser
checks. The latter proves GET-only unknown-key recovery, a lost create reply,
one fake dispatch, retained history, storage hygiene and uncertain lockout.
Full frontend runs remained RED:70pass/1fixture-timeout, then69pass/2fixture-timeouts;
the timed-out fixtures passed individually. Harness diagnosis remains open.
No frontend-specific executable RED was captured before implementation.

A fresh independent code reviewer inspected19 scoped files and returned
**REQUEST CHANGES** (3HIGH,2MEDIUM): final persistence errors, missing canonical
audit recovery, database-time/original-deadline fencing, colliding tool audit
identities and prematurely stopped browser polling. Root is resolving these;
the initial architecture CLEAR was not accepted as a settled-source verdict
because it mixed snapshots and inferred passing behavior from test assertions.
Both lanes must recheck the final source and actual evidence.

Root added `tests/test_simulation_effect_fences.py`. Its first run was **7failed**:
expired operations still dispatched; lost owner/deadline/parent after a tool did
not stop later effects; a changed deadline authorized the old worker; failed
expiry CAS blocked a completed parent; worker clock skew expired valid work.
The fixed-fence/database-clock repair makes those7 pass. Three further RED cases
covered DB-read outage after an effect and revoked authority after failed await;
their fixes now pass. The create revocation test was tightened to ensure it
cannot pass merely because a later turn is denied.

The test lane's additional fault probe was **3failed** before repair: DB outage
after independently committed audit leaked RuntimeError, clean final-commit
fallback accessed expired ORM objects, and two tools sharing an invocation ID
received the wrong audit links. Root captures stable fallback identity, retains
the original deadline, returns opaque503 when persistence remains unavailable,
and reconstructs redacted audit outcomes by canonical call/tool/invocation key
without gateway execution. Those three tests now pass.

Latest root combined command (backend cwd, the isolated environment above):
`.venv/bin/python -m pytest tests/test_simulation_effect_fences.py tests/test_agent_simulation_durability.py tests/test_agent_simulations.py tests/test_simulation_engine_boundary.py tests/test_simulation_readback_contract.py -q --tb=line`
passes **88 tests, 2 warnings in18.30s**. This is an intermediate checkpoint, not
the final complete-suite/PG/browser review gate. Tool-progress race checks,
browser deadline handling and final fresh reviews remain in progress.

The next three root RED tests reproduced an unfenced tool-progress write after
ownership loss and missing active-turn expiry in simulation detail/history.
Tool-progress writes now use their own CAS, including the original deadline,
database statement clock and parent claim; manifest attachment uses the exact
ordinal. Authorized detail/history expire the active pending operation. The
combined suite above now passes **91 tests, 2 warnings in19.74s** (14 root-owned
effect-fence tests). Fresh POST stale-worker projection stays pending202 until
authorized GET/replay expiry; this distinction is tested rather than hidden.

Settled-backend verification (all commands use the isolated environment):

- full backend `pytest tests -q --tb=line`: **1075 passed, 202 integration opt-in
  skips, 4 warnings in138.38s**; not a claim of passing skipped integration tests;
- root `PYTHONPATH=src .venv/bin/python -m pytest tests -q --tb=line`:
  **348 passed, 8 integration opt-in skips, 15 warnings in4.71s**;
- `bash scripts/verify_p0_p1.sh static`: both full Ruff gates pass; strict mypy
  passes52 root and104 backend source files;
- both v1/v2 contract checksum manifests and `git diff --check` pass;
- frozen PRD/test-spec hashes still match the planning handoff.

The original composed no-network probe was rerun with the **actual product HTTP
client and actual sibling engine turn handler**, an in-memory counting session,
and MockTransport that loses the reply after the engine feed completes. Current
result: **1 completed fake feed, 1 HTTP attempt, then CallEngineError**, compared
with3 feeds/3 attempts before repair. The first import check required an explicit
synthetic engine API token; the successful probe uses only synthetic settings,
no provider/network or DB execution, and does not edit sibling source. This
proves one-shot behavior, not engine replay/context recovery or live simulation.

Service SHA256 at this checkpoint:
`cdeabf473f3cafa3109c7ac52c34f51c69594439b96ef33b8bd0fb111be40797`.
Mandatory PG and complete frontend gates plus fresh independent final reviews
are still pending; no aggregate release or full C12 approval is claimed.

The exact observability command in the frozen test specification separately
passes **8 tests in0.51s**. The fresh code-reviewer backend recheck reports
**COMMENT,19 scoped files, zero current blockers**; its LSP transport was
unavailable, so only its executed Ruff/mypy/pytest fallback counts as diagnostic
evidence. The fresh architect then returned **BLOCK** for inconsistent parent/
turn lock order: submission/replay locks the simulation first, whereas expiry,
terminal finalization and forced-uncertain recovery update the turn first.
Concurrent expired POST replay and GET recovery can therefore deadlock in PG.
The green tests above do not cover that interleaving. A deterministic real-PG
regression is being added before normalizing every dual-row mutation to the
existing parent-first order. This finding supersedes the earlier backend-only
zero-finding checkpoint as the aggregate acceptance verdict.

## Lock-order follow-through and frontend gate

Before the new overlap test, the exact mandatory three-file PostgreSQL command
passed **32 tests in82.79s**, zero skips. The backend PostgreSQL file-list from
`scripts/verify_p0_p1.sh integration` separately passed **391 tests in607.87s**,
zero skips; nginx, Redis and product-engine stages were not part of that command.
No owned containers/volumes remained after fixture teardown. These results are
historical relative to the lock-order repair below.

The first race harness produced a lock timeout but its acquisition-based barrier
would also block corrected code. Before source repair, the test owner changed it
to observe the POST parent-lock **attempt** through `AsyncSession.scalar`, letting
the corrected order proceed. Direct route status is captured through FastAPI's
`Response`, not an incorrectly assumed service envelope. The corrected test
then reproduced **asyncpg DeadlockDetectedError,1 failed in4.26s**, with PG's
mutual transaction-lock wait evidence. This is the accepted RED reproduction.

Root then added the existing parent-row lock to tool-progress persistence,
terminal finalization, forced-uncertain fallback and expired-turn recovery.
Original owner/deadline snapshots and CAS checks remain; no database lock crosses
external I/O. Combined simulator tests pass **91 in18.98s**, and both full static
gates pass (52 root/104 backend source files). Current service SHA256:
`49a2b5da84f99b1fca1ad57656eee732a82cae8cd9f7976ae666c5892498c1a6`.
The focused PG GREEN, complete PG rerun and final independent reviews are pending.

The frontend owner froze its source after **71/71** tests in both the normal npm
command and a separate process-isolation command, plus TypeScript/build. The
actual API+DB simulator and rendered lifecycle/deadline tests each pass1/1.
Pending create and turn route reentry, retained old identity after explicit New,
tenant isolation and GET-only unresolved-key recovery are exercised. Browser
fixture-entrypoint navigation retry was added after aggregate module-load
failures; independent review is checking that this does not retry product
mutations or hide assertion failures. No frontend test-first RED is claimed.

## Final backend PostgreSQL verification

On the unchanged `49a2b5...` service snapshot, the corrected deadlock regression
passes **1 test in2.84s**. The exact mandatory three-file PG command passes
**33 tests in82.33s**, zero skips or failures. The complete backend PG file-list
from the integration script passes **392 tests in699.98s**, zero skips. These
supersede the earlier32/391 counts and include the new RED-before-GREEN overlap.
The test owner made no implementation/migration changes after the root repair.

Final fixture cleanup found no matching owned test containers or volumes.
Capacity remained9,348,337,664 bytes on root and32,444,522,496 on NVMe. Only
new disposable databases were migrated; no existing database or external service
was changed. Nginx, Redis, image builds and sibling full tests were not part of
this PG command and are not newly certified by these results.

The full safe backend rerun after the same lock repair passes **1075 tests,
203 integration-opt-in skips,4 warnings in127.22s**. The extra skipped case is
the newly added PG deadlock regression, proven separately above. Root348/8,
full Ruff/mypy52/104, contract manifests and whitespace checks retain their
independent passing evidence. The standard frontend wrapper also passed71/71,
TypeScript and build on this backend before the following reviewed amendments.

Independent code review then returned **REQUEST CHANGES**,26 scoped files,
2MEDIUM/1LOW: non404 recovery errors misleadingly presented as not-found,
fixture navigation outside its bounded retry block, and nullable audit-id type
drift. The frontend owner is adding RED-before-GREEN follow-up regressions and
repairing those; previous71-test passes are not final acceptance for this delta.
The architect is reconciling its parent-first source check with the final PG
evidence. Both final independent verdicts remain required.

### Final frontend and independent review follow-through

All three reviewer regressions failed before repair:503 mislabeled as not-found,
initial navigation failure escaping retry, and non-nullable frontend audit type.
After repair all3 pass. Recovery errors preserve opaque IDs, disable text/voice
and issue no replacement create POST. Only404 receives the not-found message;
other errors retain the API evidence. `audit_id` now accepts null. Navigation
and entrypoint installation share a bounded pre-assertion retry, with fixture
HMR disabled to avoid shared development-port contention. Existing product
pending/SSE five-second gates and real API mutations were not retried or weakened.

The owner verified actual API+DB browser1/1, full frontend73/73 and type/build.
Root then reran `bash scripts/verify_p0_p1.sh frontend` uninterrupted on the final
source: **73 passed,0 failed,0 skipped in83.108s**, then TypeScript and build
passed (2277 modules). The root suite was also refreshed: **348 passed,8 skipped,
15 deprecation warnings in3.37s**. No source changed during these final gates.

Final independent code review: **APPROVE,30 files, zero issues**. It reran
TypeScript, the two new Node contract/harness checks, the lifecycle browser case,
84 focused backend tests and scoped Ruff/mypy. LSP/AST MCP attempts remained
unavailable; those are not included in coverage. Final independent architecture:
**CLEAR** for both the parent-first backend and final frontend recovery scope;
it cites current hashes/source and the separately executed PG/browser evidence.
The code-review skill's two-lane synthesis is therefore **APPROVE for this
bounded local implementation**, with the maintenance notes above preserved.

## PostgreSQL capacity and ownership

The previous zero-free-space observation changed externally. Fresh preflight
found 2,424,856,576 available bytes on the root filesystem and 36,207,276,032 on
NVMe, with adequate free inodes. Docker still uses `/var/lib/docker` on root;
NVMe TMPDIR does not relocate Docker data. The required PostgreSQL image already
exists; no pull is needed.

The test lane may run sequential newly owned disposable PostgreSQL fixtures
after rechecking capacity (stop below 1 GB available). The selected fixture
paths remove only their own containers and anonymous volumes and verify volume
removal. No existing database, other container, image, or user data is in scope.
No storage cleanup was performed to obtain the capacity change.
Later readback in this continuation reported 13 GB available on root; this does
not waive fresh preflight or owned-resource cleanup for the actual PG gate.

## Remaining outside this bounded closure

Engine replay/context recovery, producer handoff continuity, negotiated/live
text and media, voice retry lifecycle, CRM/provider certification, onboarding/
account recovery, legacy qualification, release/CI and deployed operations remain
open under the full C01-C15 ledger. Fake simulation is not a sandbox guarantee.
The guarded migration was exercised on disposable fixtures, not an existing
database; deployed snapshots/upgrades/rollback still require evidence.

No dependency change, live database migration, live provider/CRM write, sibling
source edit, deployment, commit, push, remote change or unrelated cleanup occurred.
Native goal `finish the project` remains active. This bounded approval does not
substitute for those requirements or authorize external/release actions.
