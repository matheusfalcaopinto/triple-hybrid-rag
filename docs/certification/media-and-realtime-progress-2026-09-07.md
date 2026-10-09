# Media authorization and initial-load realtime recovery — 2026-09-07

Continuation of the full `finish the project` objective. The preceding
[handoff claim checkpoint](handoff-recovery-progress-2026-09-07.md) remains a dated
snapshot; this report does not replace the full C01–C15 completion ledger.

Bounded review recommendation: **COMMENT**. Backend code review returned COMMENT
and frontend code review APPROVE; both independent architecture lanes returned
WATCH. Overall project remains **REQUEST CHANGES / not production-ready** for
the explicitly retained engine-origin, deployment, recovery and certification gates.

## Product media boundary

The current patch separates media `bridging`/`connected` states from queue states.
Ticket issuance and signaling share an ownership query: the assigned operator
must still own the busy session for this handoff and tenant; the parent call must
not be terminal. Issuance and consumption both check persisted active-user/role
access. Tickets pin the operator-session identity as well as user and
media identity. Signaling rechecks that access before and
after the engine handshake, before each message and while idle. Every check owns
a short transaction; shutdown cancels and awaits forwarding/watcher tasks.

Decline/cancel use one conditional operator-release helper and cannot erase newer
operator work. No engine cancellation endpoint or customer-call termination was
added. [Runbook and remaining recovery gates](../runbooks/warm-handoff-reconciliation.md).

Source and regression anchors:

- [Media predicate and router](../../backend/src/control_plane/api/routers/calls.py)
- [Operator-session-bound tickets](../../backend/src/control_plane/events/tickets.py)
- [Independent-session regression matrix](../../backend/tests/test_handoff_media_authorization.py)
- [Integration gate](../../scripts/verify_p0_p1.sh) and
  [exact-command regression](../../tests/test_verification_fence.py)

RED evidence before repair: 26 SQLite cases reproduced stale ticket refresh,
revoked/changed media reaching the engine-connect attempt, and concurrent claim
replay issuing a ticket for different operator work. Two additional cases proved
decline and cancel replaced `busy/newer-work` with `available/None`.

Intermediate verification: 34 initial SQLite media cases passed; the first
expanded focused suite passed 129 with 77 opt-in PostgreSQL skips in 13.89 seconds.
The pre-review-amendment actual SQLite/PostgreSQL matrix passed 154 in 239.48
seconds. These are historical intermediate counts, not final-source evidence.

Independent code review found two additional HIGH gaps: late bridge results
could persist after parent-call termination, and media-ticket issuance omitted
fresh user/role checks. Fifteen additional SQLite regressions failed before the
amendment. The result fence now locks handoff, operator and exact parent call
through outcome commit, checking live lifecycle and current operator authority.
Ticket issuance and consumption reuse the same persisted authorization predicate.
Valid-claim test fixtures now persist actual users/memberships.

The focused six-file handoff suite then passed 144 with 92 opt-in PostgreSQL skips
in 17.30 seconds, and the actual database matrix passed 184 in 275.98 seconds.
Review subsequently found the normal first claim still lacked the replay path's
fresh pre-dispatch check. Six SQLite cases reproduced dispatch after user/role
revocation or parent-call termination committed at reservation. Both paths now
run the short fence before dispatch; tests cover reservation, pre-dispatch and
result commit failure independently. Rejection before dispatch emits no engine
command, ticket, claimed event or bridge-reconciliation observation.

Final-source full backend: 856 passed / 185 opt-in integration skips in 95.58
seconds. Focused claim/legacy: 86 passed / 44 PostgreSQL skips in 11.34 seconds.
Changed router/ticket/test strict mypy passed. Full Python static gates passed
(root52/backend101 source files); the root gate passed 348 with eight integration
skips in the final rerun (3.72 seconds), plus tool schema validation, both contract manifests and
`git diff --check`. The final-source handoff media/claim matrix passed all 198
cases (99 SQLite and 99 actual migrated PostgreSQL) in 290.08 seconds. External
engine traffic remains mocked. The final full frontend gate passed all 67 tests
with zero skips in 72.58 seconds, followed by TypeScript and production build.

## Realtime investigation

One actual full frontend diagnostic run still ended 62 passed / 1 failed
(74.186 seconds), but its product smoke passed. The prior dashboard reload
failure did not reproduce; the redacted artifact is
`/mnt/nvme1tb/voice-agent-review-UmGcpk/product-dashboard-reload-diagnostic-3223580.json`.
Dashboard requests finished in 4–30 ms, with no pending requests or backend
stderr. This is non-reproduction, not a fix for the two historical reload failures.

The newly failing `useSSE` terminal-event fixture reproduced independently (6
passed / 1 failed). Call/list/handoff/dashboard state refreshed, while transcript
and recording stayed at their initial values. An initial fetch with no cached
data can be reused by invalidation; an old response can therefore settle after
the terminal event. A deterministic fixture now holds initial artifact responses
across that event rather than waiting the race away. The first focused repair
passed browser7/static11/TypeScript. The strengthened repair attaches replay to
each original query's own promise, guards query identity/active observers/current
scope, and recovers transcript before the held recording response settles.
An unmounted-observer regression proves no follow-on fetch. Focused browser8
passed in 11.7 seconds; static11 and TypeScript also passed. Independent code
review found full credential-bearing URLs in diagnostic buckets; those sinks
now use sanitized paths/text, with node-only regression proof. The follow-up
one-time API-key/aggregate-body sink is also repaired through shared diagnostic
body/error/defect builders. Raw page text remains available to functional
assertions, including the one-time key visibility check. Three node-only cases
pass, covering pending-timeout evidence, listener buckets and aggregate defects.
The final full frontend gate passed 67/67, including the actual isolated-backend
product smoke (21.77 seconds), then TypeScript and Vite build. It ran after all
backend/PostgreSQL test processes finished. Historical dashboard reload failures
did not reproduce; their cause is still not established. Do not infer that the
separately reproduced SSE initial-fetch fix explains those older timeouts.

## Current limits

Independent backend architecture rereview is WATCH for process-local tickets:
cross-worker routing fails closed, creating an availability constraint, not an
authorization bypass. Deployment must remain one API process/replica until a
shared ticket path is implemented and verified. Backend code rereview covered ten
scoped files and returned COMMENT: all HIGH admission/lifecycle findings were
resolved; one MEDIUM remains in `_engine_signaling_ws_url` (`calls.py:641`). It
accepts foreign absolute signaling hosts, and the proxy sends the configured
engine bearer there (`calls.py:1432`). This requires a compromised/misbehaving
engine response or corrupted persisted row, not a demonstrated tenant-direct
write. Follow-up: enforce the configured engine origin (including scheme/port),
reject userinfo and prove foreign-host rejection before network connection.

Frontend architecture rereview is WATCH: initial-fetch replay is sound and
structured diagnostic evidence is preserved, but the smoke intentionally collects
route defects until the final failing assertion instead of failing immediately.
This is an accepted test-diagnostic tradeoff, not a suppressed failure. Final
frontend code rereview covered five files and returned APPROVE with no remaining
findings. Per the two-lane review rule, architecture WATCH keeps this bounded
frontend synthesis at COMMENT. Product signaling
revocation is not evidence of stopped negotiated WebRTC/engine audio. Producer
S02, engine bridge-only recovery, simulation persistence/re-entry, legacy
qualification, onboarding/recovery, reproducible tracked release/CI, live provider
and operational certification remain in the full goal. There is no project or
release approval in this checkpoint.

No dependencies, existing-database migration, live provider/CRM write, deployment,
commit, push, remote change or unrelated cleanup was performed. Database fixtures
are disposable and use existing local images; frontend uses the installed browser.

## Changed scope and preserved boundaries

- Backend production: `api/routers/calls.py`, `events/tickets.py`; shared media
  predicate, session-bound tickets, conditional release, pre/post-dispatch fences
  and short-lived signaling checks replace duplicated or stale admission paths.
- Backend regressions: `test_handoff_media_authorization.py`,
  `test_handoff_claim_durability.py`, `test_handoff_and_whatsapp_permissions.py`,
  `test_handoff_browser_contract.py`, `test_handoff_fallback.py`,
  `test_readiness_signaling_boundaries.py`.
- Frontend: `src/api/hooks/useSSE.ts`, `tests/useSSE.browser.fixture.tsx`,
  `tests/useSSE.browser.test.mjs`, `tests/useSSE.static.test.mjs`,
  `tests/product.browser.test.mjs`. Per-query replay avoids an aggregate wait;
  diagnostic sanitization is centralized without weakening functional assertions.
- Gates/docs: `scripts/verify_p0_p1.sh`, `tests/test_verification_fence.py`, the
  warm-handoff runbook, project verification guide, this report and the two
  `.omx/plans` continuation ledgers. Other pre-existing dirty-tree work is not
  attributed to this patch.

## Commands and environment

Commands ran against the existing installed environments and browser, without
dependency installation. From the repository root:

```bash
export TMPDIR=/mnt/nvme1tb/voice-agent-review-UmGcpk
export SUPABASE_URL= SUPABASE_KEY= SUPABASE_SERVICE_ROLE_KEY= SERVICE_ROLE_KEY=
bash scripts/verify_p0_p1.sh root
bash scripts/verify_p0_p1.sh backend
bash scripts/verify_p0_p1.sh static
```

From `backend/`, after each source amendment:

```bash
RUN_POSTGRES_MIGRATION_INTEGRATION=1 .venv/bin/python -m pytest \
  tests/test_handoff_media_authorization.py tests/test_handoff_claim_durability.py -q
```

After all backend test processes ended, from the repository root:

```bash
PLAYWRIGHT_MODULE_PATH=/usr/local/lib/node_modules/playwright \
CHROME_EXECUTABLE_PATH=/usr/bin/google-chrome bash scripts/verify_p0_p1.sh frontend
```

These gates do not include the full opt-in integration/image/sibling/live matrix.
The media/claim fixture removed only its owned disposable containers and anonymous
volumes; no handoff-media or handoff-claim test containers remained afterward.

## Reviewed source fingerprints

SHA-256, repository-relative paths (verification/reviews refer to this snapshot):

```text
c3ebd45b30c48baf20a3417aa13f129dcd783b92607749fe8d8c86ec3a2bcf2d  backend/src/control_plane/api/routers/calls.py
2d9cf8ad15f05527941349f4b873b24a0af74c806703691cb8cbbac3cab670e8  backend/src/control_plane/events/tickets.py
00ab53dda5ff0e5aa42816b28a3a9ed88d0f8601525db5c5e63d460cba87a5dd  backend/tests/test_handoff_media_authorization.py
a1db586e32778548c3d3ec54ce65aaefa1d7a494c72a14635fd743a4f922b632  backend/tests/test_handoff_claim_durability.py
99f2379ab18a60095e150da30f5e56ffe5571cceb13181044909185cd0e95402  frontend/frontend-mookup/src/api/hooks/useSSE.ts
d50b220fa08014d8e8e01ee1efb2918ea08c8529426ffd9ffcb0d1f1f570dff4  frontend/frontend-mookup/tests/useSSE.browser.fixture.tsx
70ab7bcbf42f30ffe2fc78d543606da1b13735f766b33261e3bc33232f6c2820  frontend/frontend-mookup/tests/useSSE.browser.test.mjs
3b21c0ff80ab2d9ebb034eee4a32870f6968b0ae990d0ee8239927d87c85b32c  frontend/frontend-mookup/tests/useSSE.static.test.mjs
7f948b92a163b17067a10e70b687abcc4e9ec4493d1213e15c480c3b2fdf9ac1  frontend/frontend-mookup/tests/product.browser.test.mjs
```
