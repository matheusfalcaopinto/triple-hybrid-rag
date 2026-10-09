# Handoff recovery progress — 2026-09-07

This is a bounded continuation of the native `finish the project` objective, not
whole-project completion. Full C01–C15 remains in
`.omx/plans/finish-project-20260905.md`. Preserve the dated repository reviews as
historical snapshots; finding numbers are local to each report.

## Implemented boundaries

- Warm-handoff reservation commits before engine I/O without reopening a product
  transaction. The previous post-commit refresh held a SQLite read transaction
  across that I/O and blocked an independent decline.
- A frozen claim snapshot and conditional handoff/operator row locks fence both
  late success and late error. Changed decline/cancel, assignment, claim time,
  lease, queue expiry or operator work cannot be overwritten. A lost result is
  stored as `call.handoff.bridge.reconciliation_required`, with the original
  engine key and accepted bridge IDs when available, then returned as HTTP 409.
- A new claim cannot replace another handoff in the operator session. Same-owner
  replay must still own the original claim and busy operator session before
  dispatch; it no longer unconditionally restores old operator state.
- Replay explicitly reloads a persistent request user and memberships after
  rollback. A same-session auth-style regression exposed `MissingGreenlet` that
  detached fixture users had hidden. Disabled users are rejected before replay
  authorization.
- Engine payload and historical idempotency key are unchanged. Successful result
  persistence precedes ticket issuance. Reservation failure sends no command;
  result commit failure issues no ticket; same-owner recovery uses the identical
  original command.
- The integration target and its exact-command regression now include both
  fallback and warm-claim durability suites. Existing integration checks remain.
- The preceding simulator lifecycle repair keeps pending/error/results owned by
  their route, handles rejections, blocks stale follow-on POSTs after unmount,
  preserves a newer draft and cleans up media. No backend creation/idempotency
  semantics were invented to close route re-entry.

Source anchors: [claim snapshot/fence](../../backend/src/control_plane/api/routers/calls.py#L703),
[reservation/replay](../../backend/src/control_plane/api/routers/calls.py#L1011),
[durability matrix](../../backend/tests/test_handoff_claim_durability.py),
[integration gate](../../scripts/verify_p0_p1.sh),
[simulator lifecycle](../../frontend/frontend-mookup/src/pages/agents/AgentTest.tsx).

## Regression evidence

RED before repair:

- Open product transaction during delayed engine I/O; independently committed
  SQLite decline timed out.
- After fixing the transaction lifetime, late success still overwrote decline
  and cancel in SQLite and actual PostgreSQL; late error returned bridge failure
  instead of preserving the changed decision.
- Fresh claim and same-owner replay both stole another operator task: two SQLite
  failures and two actual-PostgreSQL failures.
- Same-session user on post-result-commit recovery raised `MissingGreenlet` after
  rollback; the reservation-failure path passed.

The matrix uses independent sessions against SQLite and disposable PostgreSQL
with the actual Alembic migration chain. Engine responses are delayed fakes, not
live provider evidence. It checks both accepted/error outcomes for changed
decisions and eight claim/operator fields. Commit-failure cases preserve original
payload/key and assert zero tickets for uncommitted outcomes.

The final database matrix passed; see the continuation checkpoint below for gate
status and limitations. Earlier intermediate passes were 42 durability cases, four commit-failure cases, and
48 focused local passes with 25 opt-in PostgreSQL skips after the final auth fix;
these overlapping runs must not be added into a distinct-test total.

## Recovery and remaining findings

The [warm-handoff runbook](../runbooks/warm-handoff-reconciliation.md) states the
meaning of a lost claim and the limit of readback. Generic call cancellation is
not bridge-only compensation and was not added. Exact lease timestamp matching
preserves claim identity; it does not implement expired-lease takeover.

Still open:

1. Terminal handoffs can retain already-issued media admission; the signaling
   proxy and active connection lifecycle need terminal-state/revocation coverage.
   The already-bridged claim fastpath also issues a fresh ticket without an
   operator-session ownership fence; fixing claim dispatch does not close media
   reconnect admission. See `calls.py:1023` and `calls.py:1261`.
   Qualified bridge-only teardown/reassignment and observation-commit/process-
   termination recovery remain separate requirements.
2. Same-owner overlapping requests still rely on engine idempotency; this patch
   does not promise a single engine request in flight.
3. Producer S02 publish/fetch/replay continuity remains paused. No sibling engine
   implementation or consensus state changed.
4. Simulation durable create/failed-turn history and A→B→A re-entry, campaign
   bounds, legacy CRM/media qualification, onboarding/recovery and tracked
   release/CI remain in the full project scope.
5. Full frontend smoke failed twice during dashboard reload, including without
   a parallel backend suite. A standalone pass is not a root-cause fix. The
   failing pending requests include calls, dashboard KPIs/call-volume and, in the
   second run, an SSE-ticket POST; the SSE stream itself is excluded by the
   pending-request tracker. Do not attribute this solely to parallel test load.

The fallback runbook now reflects the implemented pre-dispatch started audit,
original CRM organization/key, abandoned-running uncertainty and no-blind-
redispatch behavior. This is not historical destination reconciliation or live
Supabase ingress/RLS certification.

## Scope and safety

This continuation changes `calls.py`, adds the warm-claim regression matrix,
aligns the verification fence, and updates recovery/verification documentation
and the completion ledger. The earlier simulator changes are retained. It does
not refactor unrelated code, edit the backup frontend, restore embedded RAG,
install dependencies, migrate an existing database, place live calls, write live
CRM data, build release images, commit, push, change remotes or deploy.

Root storage remained constrained (497 MB free at the pre-gate check); test
temporary files use `/mnt/nvme1tb/voice-agent-review-UmGcpk`. Test fixtures remove
only their exact newly created containers and anonymous volumes. Local locks and
manifests can be consistent while essential release inputs remain untracked.

## Continuation checkpoint

Classification: verified handoff progress; whole-project **REQUEST CHANGES**.
The native goal remains active.

| Gate | Observed result |
| --- | --- |
| Final warm claim + fallback durability + PostgREST matrix | 105 passed, 164.26 seconds; includes all 50 warm-claim SQLite/PostgreSQL cases |
| Focused local handoff/permission/browser-contract suite | 48 passed, 25 opt-in PostgreSQL skips, 5.81 seconds |
| Root pytest, tool validator, contract manifests, diff whitespace | 348 passed, 8 opt-in skips; all companion checks passed |
| Full backend on final reservation/auth source | 782 passed, 111 opt-in skips, 2 deprecation warnings, 72.81 seconds |
| Root/backend Ruff and mypy | Passed; mypy 52/101 source files; changed router/test strict mypy passed |
| Local release inputs | Python locks current; npm direct manifest/lock specifications agree |
| Full frontend attempt 1 | 62 passed, 1 failed, 58.99 seconds; dashboard reload timeout while backend suite also ran |
| Full frontend attempt 2 | 62 passed, 1 failed, 68.33 seconds; same reload timeout with no parallel backend suite |
| Standalone original product browser smoke | 2 passed; the full-app case took 21.33 seconds; not proof the aggregate failure is fixed |
| Separate final frontend TypeScript and Vite build | Both passed; not a full frontend-gate pass |

Database command, from `backend/`:

```bash
TMPDIR=/mnt/nvme1tb/voice-agent-review-UmGcpk \
RUN_POSTGRES_MIGRATION_INTEGRATION=1 \
SUPABASE_URL= SUPABASE_KEY= SUPABASE_SERVICE_ROLE_KEY= SERVICE_ROLE_KEY= \
PYTEST_ADDOPTS='--show-capture=no --tb=short' \
.venv/bin/python -m pytest tests/test_handoff_claim_durability.py \
  tests/test_handoff_fallback_durability.py tests/test_crm_postgrest_integration.py -q
```

The ordinary targets use `bash scripts/verify_p0_p1.sh root|backend|frontend|static`.
Frontend uses installed Playwright at `/usr/local/lib/node_modules/playwright`
and Chrome `/usr/bin/google-chrome` (152.0.7977.82), with the same NVMe `TMPDIR`.
The full frontend failures stop that target before its TypeScript/build commands;
do not infer a fresh full-target pass from an earlier build or standalone smoke.
The separate `npm exec tsc -- --noEmit` and `npm run build` checks above were run
explicitly afterward.

One temporary instrumented smoke ran with the exact empty-Supabase environment.
Its dashboard reload did not reproduce the timeout: initial dashboard requests
completed in 15–38 ms and the expected SSE-open reconciliation requests in
10–11 ms, all HTTP 200 with no pending requests. The redacted evidence is
`/mnt/nvme1tb/voice-agent-review-UmGcpk/product-smoke-diagnostic-3181230.json`.
The copied smoke exited 1 later with `Invalid URL` in its agent-publication
diagnostics, so it is not counted as a smoke pass. The accompanying malformed
allowlist HTTP 422 is intentional negative coverage in the original test, not a
newly confirmed product defect. The temporary copy was removed; primary frontend
tests/source were not changed for this investigation. The next diagnosis needs
request/backend timing at the failing full-gate phase; the cause remains unknown.

Independent code/spec/security review: **APPROVE for the bounded amendment**,
four final files, no actionable findings. It explicitly checked the persistent-
user refresh, conditional operator reservation and replay fence. LSP transport
was unavailable; direct Ruff/mypy results are the static evidence. Independent
architecture review: four files, the claim-steal/auth repairs are accepted, but
the broader handoff surface remains **BLOCK** for media reconnect ownership and
consume-time/active-connection revocation. Therefore the combined review is not
merge-ready approval for the handoff feature or the project. The read-only
documentation fact check found no source mismatch; its missing-checkpoint
finding is addressed by this section.

No fresh aggregate `all` gate, all PostgreSQL/Redis suites, product-engine/proxy
integration, release image build, sibling full suite or live certification is
claimed. Final container inventory found no remaining `voice-agent-v5` test
containers. Root storage still needs operational attention (533 MB free at the
final check); no unrelated service, container, cache or user file was removed.

Final source identity, to distinguish this dirty working-tree result from older
checkpoints:

```text
3480a645c318c57144c7bfd26497537ce22037472434e69c10d5dfc4be9be41f  backend/src/control_plane/api/routers/calls.py
82b6a0032952c869eaffcf0ac4b6eeaf1d2aa4165e5d16f0955b38c7dc791080  backend/tests/test_handoff_claim_durability.py
```
