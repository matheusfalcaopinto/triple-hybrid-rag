# Incremental-ingest follow-through — 2026-09-07

Status: S07 source repair and local regression/integration verification are
complete. Independent code review **APPROVE**, architecture **CLEAR**, for this
bounded patch only. **The project is not production-ready or complete.** The
full C01–C15 completion goal remains active. This
checkpoint supersedes the full-history-ingest finding in the earlier
[source-state review](source-state-review-2026-09-07.md), not its other findings.
The separate S02 producer-handoff consensus remains paused and was not implemented.

## What changed and why

Normal delivery previously loaded every inbox event, then skipped the already
projected prefix. The [projector now reads the first identity anchor, locks and
refreshes the call, then reads only its pending suffix in pages of 100](/mnt/nvme1tb/repos/voice-agent-v5/backend/src/control_plane/services/call_service.py:515).
It stops at a sequence gap and processes a contiguous backlog across page
boundaries in one invocation. The existing composite unique constraint on
`(engine_call_id, sequence)` supports this access pattern; no migration or cache
was added. [Explicit replay still requests the complete stream](/mnt/nvme1tb/repos/voice-agent-v5/backend/src/control_plane/services/call_service.py:570).

This exposed a correctness problem beyond excess reads: acquiring a PostgreSQL
row lock did not refresh a previously cached ORM call, and inbox rows were read
before waiting on that lock. A competing projector could commit a gap-filling
event without the waiter seeing the new watermark or event. The
[locking lookup refreshes cached state](/mnt/nvme1tb/repos/voice-agent-v5/backend/src/control_plane/services/call_service.py:288),
and pending rows are fetched after that lookup completes. Canonical sessions
disable autoflush, so the lookup explicitly flushes pending local writes before
refreshing; a separate regression caught and prevents losing those writes.

## RED-before-GREEN evidence

The [row-count fixture](/mnt/nvme1tb/repos/voice-agent-v5/backend/tests/test_call_engine_ingest.py:580)
counts actual SQL result rows before application filtering, not mocked results
or timing estimates. The [PostgreSQL cases](/mnt/nvme1tb/repos/voice-agent-v5/backend/tests/test_session_transactions_postgres.py:164)
use migrations and canonical independent sessions; the waiter test observes an
actual `pg_stat_activity` lock wait before releasing the competing transaction.

| Regression | Before repair | Passing condition after repair |
| --- | --- | --- |
| 32 ordered projectable events | 528 inbox rows returned | At most 64 rows |
| 96 ordered projectable events | 4,656 inbox rows returned | At most 192 rows |
| 301 events waiting behind missing sequence 2 | 302 rows returned | At most 101 rows, no projection past the gap |
| Gap filled across multiple pages | Protected by new test | 302 pending events projected through sequence 303; every query returns at most 100 rows |
| Caught-up call / explicit replay | Protected by new test | Normal no-op reads at most one row; replay reads all 303, preserving raw data, IDs and associations |
| PostgreSQL stale cached watermark | Incorrectly reprojected one event | No redundant projection; observes committed watermark 2 |
| PostgreSQL blocked projector | Returned count 0, watermark 1 | Projects only event 3 after waiting; returns count 1, watermark 3 |
| Refresh with pending local changes | Initial repair lost the changed field | Field survives refresh and is visible to an independent session after commit |

The two ordered-stream cases, the gap-bound case and the two PostgreSQL cache/
wait cases failed before the production repair. The pending-write case failed
against the initial repair before the explicit flush.
Gap-fill, no-op and full replay checks are compatibility guards. These results
measure returned-row work and transaction correctness, **not** deployed latency,
rows scanned internally by the database, voice performance or load capacity.

## Verification of this continuation

| Gate | Result |
| --- | --- |
| Final focused ingest/replay plus canonical PostgreSQL | 28 passed in 24.57 seconds |
| Backend aggregate | 637 passed, 47 opt-in skips, 2 deprecation warnings in 60.25 seconds |
| PostgreSQL integration fence | 40 passed in 119.76 seconds |
| Redis/events/auth integration fence | 45 passed in 8.78 seconds |
| Actual local product/engine integration | 9 passed in 20.46 seconds |
| Shipped nginx proxy integration | 3 passed in 3.69 seconds |
| Root tests | 348 passed, 8 opt-in skips, 15 deprecation warnings |
| Root/backend static | Ruff passed; mypy passed for 52/101 source files |
| Final changed-file strict typing | mypy and Ruff passed for all 3 source/test files; independently rerun |
| Contract/tool checks | v1/v2 manifests, tool schema validation and whitespace passed |
| Release-input consistency | Both Python locks current; npm direct manifest/lock specifications agree |
| Frontend | 61 passed, 0 skipped in 71.03 seconds; TypeScript and production build passed |

After the backend aggregate, the replay assertion was strengthened to deep-copy
its before-state so in-place mutations cannot evade the comparison; ingest/replay
then passed 22/22. Independent review found a missing non-None assertion in that
test plus three existing generic-dict annotations in its helpers. Root reproduced
the four strict-mypy errors, repaired the test annotations/assertion, then reran
all 28 focused/real-PostgreSQL tests and the three-file strict checks successfully.
Production code did not change between these runs.

Commands use `scripts/verify_p0_p1.sh` targets `root`, `backend`, `static`,
`integration`, `release-inputs` and `frontend`, with Supabase credential variables
cleared. Python failure output uses `PYTEST_ADDOPTS=--show-capture=no`. The first
frontend invocation returned 48 passes/13 failures because Playwright was outside
module discovery; the failures all named that missing test runtime. No code or
dependency was changed. The configured rerun uses the existing
`PLAYWRIGHT_MODULE_PATH=/usr/local/lib/node_modules/playwright` and
`CHROME_EXECUTABLE_PATH=/usr/bin/google-chrome`, as allowed by the verification
guide. All 61 tests passed on that configured rerun. The initial frontend failure
is not presented as a product regression. Owned integration containers were
removed by their fixtures; final readback found no running `voice-agent-v5` test
containers. Unrelated services were not changed.

## Scope, review and remaining risks

The code-review skill required independent code and architecture evidence before
approval. A fresh agent launch returned `agent thread limit reached`. Reuse of
existing independent reviewers succeeded after an older architecture response
was rejected as inapplicable. The fresh architecture review inspected five files,
confirmed the three dirty-file hashes below, and returned **CLEAR** for S07.
The code lane initially inspected nine focused files, independently ran 22 tests,
Ruff and mypy, and returned REQUEST CHANGES for the test-typing finding above.
After repair it rechecked the three current files/hashes and strict diagnostics,
found no remaining issue, and returned **APPROVE** for the bounded code/spec/
security lane. The combined verdict is **APPROVE for S07 only**. Python LSP
diagnostics were unavailable; direct installed strict mypy supplied the typing
evidence. No LSP coverage, whole-tree approval or production certification is claimed.

Preserved boundaries and open work:

- The linear work-count guarantee covers ordinary ordered projectable events.
  Existing terminal lifecycle no-ops can leave a stored suffix behind the
  watermark; this change does not alter reducer semantics or certify that tail.
- Paging bounds each read, not total backlog transaction duration. Per-event
  reduction remains sequential. Explicit replay still loads full history; its
  concurrency and large-stream memory behavior are not optimized here.
- This is not a repair mechanism for corrupted historical inbox associations or
  certification of concurrent creation when no call row exists yet.
- S02 producer publication/fetch/retry/replay continuity remains HIGH and paused
  at its design-review gate. Shared admission tickets, legacy CRM isolation,
  legacy TwiML/topology, uncertain synchronous tool effects, onboarding/recovery,
  release/CI and live provider/media/CRM/operations qualification remain open.
- Current Git readback still finds only `.gitkeep` tracked among migration
  revisions; Python locks, frontend manifests/lock and contracts are not tracked.
  `origin` still points to the triple-hybrid-rag repository. Nothing was staged,
  committed, pushed, deployed or redirected.

No dependency, provider contract, migration, frontend source, sibling engine
source or live external system was changed. No release-image build, sibling
full-suite run, real provider/CRM call, load/soak or restore drill is claimed.

## Changed-file ownership and source identity

This batch owns the projector/locking/query changes in
[call_service.py](/mnt/nvme1tb/repos/voice-agent-v5/backend/src/control_plane/services/call_service.py:288),
the new blocks in [ingest tests](/mnt/nvme1tb/repos/voice-agent-v5/backend/tests/test_call_engine_ingest.py:580)
and [PostgreSQL tests](/mnt/nvme1tb/repos/voice-agent-v5/backend/tests/test_session_transactions_postgres.py:164),
the bounded plan, this checkpoint and its completion-ledger entry. Simplification:
normal ingestion no longer loads and walks the projected history. Existing
helpers are extended instead of adding another projection layer. The large dirty
Git diff includes substantial prior user work and is not this batch's diff.

HEAD: `2961acb77a092ac504241169e7d461eb23d12352` (not a reproducible release identity).
Final SHA-256 at 2026-09-07T18:19:12Z, rechecked unchanged after final verification
and confirmed by both independent lanes:

```text
9ae0f82db26f61afd31139d3b5b969235c2e9421cceff6eb6b047240fdf753f5  backend/src/control_plane/services/call_service.py
a7d7c558d7366a9b13afb07fc1e207a9f1714e31446f47fd6919fecaae90a60b  backend/tests/test_call_engine_ingest.py
efd1a6d266fe5f47d393c56fc329546627fa09e382469dae0bcdf65d3643e75b  backend/tests/test_session_transactions_postgres.py
```
