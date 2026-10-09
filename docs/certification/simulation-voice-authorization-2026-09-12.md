# Simulation voice signaling authorization — local closure

Concrete C05/C12 progress, not whole-project completion. Independent code review:
COMMENT, zero source findings. Independent architecture: WATCH, no scoped blocker.
Combined bounded verdict: COMMENT. Full C01-C15 and production remain
REQUEST CHANGES / BLOCK; the native project goal remains active.

## Repaired boundary

Previously the proxy consumed a tenant/simulation ticket but ignored its stored
user, retained the request read transaction over network I/O, and never checked
revocation after admission. Parent cancellation could leave relay tasks alive.
The exact previous source is retained under
`.omx/context/simulation-voice-before-20260912/`; it is not inferred from the
much broader dirty HEAD diff.

The current [router](../../backend/src/control_plane/api/routers/simulations.py)
checks fresh authorization before connecting, after the engine handshake, before
each text/binary forward in both directions, and periodically while idle.
Initial SELECT plus rollback and subsequent short-lived bound sessions have a
five-second query/transaction scope timeout. The idle check interval is one
second; that is not a one-second end-to-end revocation guarantee.

The [service](../../backend/src/control_plane/services/simulation_service.py)
shares one current operator predicate between existing commands and the new
single-statement voice scope read. The ticket user must be active and a current
tenant admin/operator, or an active global superuser. The user need not be the
simulation creator. Current simulation, tenant, state and media must match;
the immutable scope also fixes engine identity, signaling URL and provider mode.

Both `active` (local fake) and `ready` (current engine) are admitted. Completed
operation deadlines are not voice-session TTLs. The sticky `voice_used` mutation
is not repeated. The live-provider switch is rechecked, and the existing
same-origin URL and service-token transport boundaries are retained. Fake mode
keeps its no-media/unavailable contract with fresh admission only.

Revoked scope closes with 4403; lookup failures/timeouts fail closed with 1011.
Missing simulations, invalid/replayed tickets and scope mismatch retain their
failure classes. The HTTP proxy owns, cancels and joins all three relay/watch
tasks in `finally`, preserving native cancellation.

## Changed files and simplifications

- `backend/src/control_plane/api/routers/simulations.py`: admission, fresh reads,
  relay checks and cancellation ownership; no retained ORM object across I/O.
- `backend/src/control_plane/services/simulation_service.py`: immutable scope
  and one reusable SQL operator predicate, replacing two separate role reads.
- `backend/tests/test_simulation_voice_authorization.py`: new independent-session
  SQLite/PostgreSQL matrix with 39 cases per database.
- `backend/tests/test_agent_simulations.py`: correct persisted voice claim and
  deterministic offer/answer/disconnect events; existing assertions retained.
- `backend/tests/test_readiness_signaling_boundaries.py`: narrow transport-only
  fixture adaptation; real authorization is tested separately.
- `scripts/verify_p0_p1.sh` and `tests/test_verification_fence.py`: new PostgreSQL
  suite is mandatory in the existing gate, with no alternative gate sequence.
- Verification guide, dated follow-up and completion ledger: current evidence
  and remaining boundaries. No dependencies, migrations, handoff implementation,
  frontend source, sibling engine, staging, commits or publication changed.

## Execution evidence

| Check | Observed result |
| --- | --- |
| Final frozen R2 authorization matrix | 78 passed, no skips; 39 SQLite + 39 disposable PostgreSQL, 149.50s |
| Final frozen R2 full backend | 1,317 passed, 290 opt-in skips, 7 warnings, 180.19s; exit 0 |
| Full root | 1,155 passed, 10 opt-in skips, 17 warnings, 31.69s; exit 0 |
| Earlier focused simulation/transport/durability suite | 126 passed, 39 PostgreSQL skips, 12.96s |
| Gate fence and child-isolation proof | 23 passed; 12 fence + 11 isolation cases |
| Canonical root/backend Ruff and mypy | All pass; mypy covers 80 root and 105 backend source files |
| New test strict typing | 1 file passes, imported dependencies checked separately by source gate |
| Shell/whitespace/frozen identity | `bash -n`, `git diff --check`, seven no-index whitespace checks and R2 hashes pass |

No-index whitespace commands return raw status 1 for differing files with empty
diagnostics; this is not mislabeled raw exit 0. Backend warnings comprise four
existing deprecations plus three JUnit-property warnings; root has fifteen
dependency deprecations and two JUnit-property warnings.

Behavioral RED preceded repair: 18 failures/1 pass reproduced missing revocation
and held request transactions; gate RED1 reproduced the missing mandatory target.
First-implementation edge RED2 exposed a nested EXISTS that could accept another
tenant's membership and an initial rollback outside the timeout. Both were
repaired without weakening assertions. Passing a scalar ticket tenant avoids
cross-level SQL correlation; lookup and rollback now share one timeout.

The first PostgreSQL run failed in fixture setup, not product behavior: active
version was referenced before insertion. It was stopped to diagnose one failure;
pytest's interrupted teardown also reported a temporary-path stash KeyError.
The rerun identified the actual FK failure. Agent/version/call insertion order
was repaired without disabling constraints. Two complete 78-case runs then
passed; only the final R2 result above is final frozen evidence.

R1 was superseded when the author removed a redundant typing cast/import during
freeze creation. Both independent reviewers detected/used the corrected R2;
backend and the full authorization matrix were rerun after that final freeze.
No source change or suppressed check was used to bypass an independent finding.

All pytest used unchanged R05A/S1 guards, `env -i`, no bytecode/cache, and fresh
owned scratch roots. Backend, focused, RED and PostgreSQL runs blocked zero
outside-fixture dotenv reads. The root suite blocked one historical attempt
before reading. No actual dotenv/credentials were read. PostgreSQL used cached
`postgres:16-alpine` with `--pull never`, loopback-only ports and disposable
anonymous data, not an existing database or host data mount. Observed image:
`sha256:b97fe41a065781e884f8a23fd3dfd04c3348ce02d7a7c5cb2c0645317b4eb663`.

Fixture teardown checks removed owned containers/volumes. Final matching
container inventory is empty; no independent exhaustive volume audit is claimed.
All thirteen owned scratch roots are recoverably in Trash, with original absence
and Trash file/metadata presence checked. Raw logs/XML remain in the repository.

## Independent review and remaining risks

Code/spec/security inspected seven primary files plus the plan: no CRITICAL,
HIGH, MEDIUM or LOW source findings; COMMENT. Architecture separately inspected
the same frozen delta: WATCH, no must-fix concern. Both checked all fourteen
R2 entries, including six before-images. No unavailable LSP result is counted
as diagnostic coverage; actual Python static checks are listed above.

The code-review skill requires both independent lanes and deterministic verdict
synthesis. COMMENT plus WATCH yields COMMENT, not merge-ready or production
approval. Neither reviewer authored the implementation or ran live services.

The strongest counterargument is the DB cost/availability dependency on every
signaling frame. The query currently loads the full simulation model, including
prompt/config snapshots. Measure query/pool latency before claiming scale;
narrowing projection is a possible follow-up, not measured optimization here.
A commit after the last successful check can race a frame already being sent.
Proxy closure does not terminate independently established engine WebRTC media.
Tickets remain process-local, and restart loss does not justify resetting
`voice_used` or blindly retrying engine voice creation.

Nonblocking test extensions remain: URL/engine/provider changes after admission,
and DB failure with relay loops already running (the current post-connect failure
test injects before loop creation). Current evidence uses inert socket peers;
no browser/microphone, negotiated audio, TURN, provider, CRM, throughput, hosted
all gate, release image, Redis, sibling full-suite or deployed rollback/soak
qualification is claimed by this continuation.

Managed CRM ownership/delivery, producer handoff continuity/expiry, immutable
tracked release and selected engine/browser inputs, account recovery/invitation
policy, live providers and deployed operations remain open in the full ledger.

## Evidence index

Under `.omx/context/`:

- `simulation-voice-review-r2-20260912.sha256`: 14 inputs; manifest digest
  `f4a08ff7637a34dd3c9338ffc2c0789510f9f2263e739ce2ffac40fdb53a6ccd`.
- `simulation-voice-{red,edge-red,gate-red}-20260912.json/.xml`.
- `simulation-voice-{root,focused-r1,fence-isolation}-20260912.json/.xml`.
- `simulation-voice-{postgres-r2,backend-r2}-20260912.json/.xml`: final R2 runs.
- `simulation-voice-postgres-interrupted-20260912.json` and
  `simulation-voice-postgres-diagnosis-20260912.json/.xml`: fixture failure.
- `simulation-voice-static-final-20260912.json` and
  `simulation-voice-whitespace-20260912.json`.
- `simulation-voice-cleanup-20260912.json`: exact owned scratch/resource checks.

Prior CRM9 entries remain unchanged. Prior CI primary code/workflow inputs remain
unchanged; only its verification-guide entry is intentionally superseded, with
exact previous bytes retained (SHA256 `785f7ac92835164bd005deb62204bfa16ec953ca66d2643713837f95b46a9c27`).
The preceding PostgreSQL-cleanup manifest has 23 unchanged entries; its gate,
gate test and verification guide are intentionally superseded with retained
before-images. Historical reports/manifests are not rewritten as current evidence.
