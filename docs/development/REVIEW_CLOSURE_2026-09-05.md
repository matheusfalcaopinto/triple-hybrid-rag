# Review closure checkpoint — 2026-09-05

Status: verified local consolidation candidate. Not a finished or
production-certified release.
This checkpoint records repairs after the initial read-only review;
it does not rewrite that review's historical findings or test counts.

Later durability and product-gap verification is tracked in
`../../.omx/plans/review-correctness-closure-20260905.md` and
the [later product-gap checkpoint](PRODUCT_GAP_CLOSURE_2026-09-05.md).
Counts and remaining-mobile
claims below describe this earlier checkpoint, not the latest source snapshot.

## What changed

The product/control-plane and OpenCall engine boundary is preserved. The work
closed integration defects and added executable regression checks; it did not
introduce new provider dependencies, rebuild removed RAG, deploy to staging or
production, place live calls, change the Git remote, commit, or push the user's
working tree.

| Original finding | Current disposition |
| --- | --- |
| 1. Fresh-session `/auth/me` fails | Repaired nested eager loading; real API and browser login/profile regressions. Demo seed identities also use valid reserved email domains. |
| 2. React renders trigger SSE reconnects | Stable semantic subscription keys and current callback refs; rendered lifecycle and browser steady-state assertions. |
| 3. Leads UI/API mismatch | Tenant, limit/offset, phone/status fields and selection aligned. Real CSV import preserves quotes, commas and multiline notes; browser exercises pagination beyond 100 leads. |
| 4. nginx drops WebSocket upgrade | Upgrade headers repaired; isolated nginx HTTP and 101/echo integration verified. Actual WebRTC media remains uncertified. |
| 5. Incomplete outbound fingerprint | Provider/channel participate in idempotency comparison and are forwarded in engine command metadata. Conflicting replays and mismatched provider responses are rejected and tested. |
| 6. Legacy Meta signature fail-open | Missing secret now rejects signatures; this does not certify the separate engine/provider. |
| 7. Wrong selected SSE tenant | UI sends selected establishment; backend prefers a valid default membership; tenant-switch regressions. |
| 8. Ignored handoff switch | Gate enforced at API and internal tool entry points; authorization denial remains explicit. |
| 9. Broken offline migration | Deterministic PostgreSQL SQL and real fresh/legacy upgrade fixtures; representative production snapshot and rollback remain open. |
| 10. Failed tools labeled successful | Bare error results normalize to failure. Missing CRM configuration does not silently create synthetic data. |
| 11. Legacy internal persistence mismatch | Narrow internal allowlist, inherited denylist, trusted call classification and bounded owned shutdown work. |
| 12. Incomplete legacy WhatsApp transport | Real Pipecat input frames repaired, but outbound WebRTC audio remains unavailable. No duplicate engine was built. |
| 13. Incomplete verification gate | Canonical root/backend Ruff/Mypy, all frontend tests/typecheck/build, engine suite and explicit Docker integrations are scripted. CI publication remains open. |
| 14. Local-only/polling realtime | Awaited queue delivery removes the ten-events/second polling ceiling. Redis supplies API/worker fanout; overlapping `all` subscriptions are deduplicated. Tickets remain single-API-process state. |
| 15. Dependency/worktree uncertainty | Root Pipecat floor aligned to tested 1.7 generation, lock checked, stale RAG extra removed, generated caches ignored. User changes preserved; release snapshot/remote unresolved. |
| 16. Inert actions/config/performance | Supported import/config actions wired to real routes and version shapes. Bundle splitting, accessibility and broader visual/mutation coverage remain deferred. |

Further correctness fixes include commit-aware fallback/handoff/permission and
ingest/replay notifications, fresh decline/cancel response state, configured
sentiment-provider failure handling, explicit reusable CRM stub mode, and
concrete Pipecat audio/keypad Frame objects instead of invalid marker casts.

The real PostgreSQL/product-engine follow-through exposed and repaired a demo
seed ordering defect: campaign headers now precede call rows, and enrollment/
attempt references follow those calls. A foreign-key-enforced regression seeds
twice and checks integrity. Manual outbound dispatch now forwards the selected
provider/channel and rejects mismatched provider results before accepting them.
That rejection cannot undo a side effect already performed by an engine; live
provider certification remains necessary. The v1 result does not return channel,
so this change does not claim v2 response validation.

API-key quota increments and expiry now run atomically in Redis, with real
concurrency, missing-TTL repair and outage regressions. The client has bounded
network timeouts and closes at app shutdown; cleanup still reaches the broker
and database if limiter close fails.

Campaign follow-through removed the unused legacy deployment preflight while
preserving tenant, published-version, caller-ID, provider/channel and approval
guards. Active calls remain in progress, terminal attempts schedule retries once,
paused campaigns retain their retry eligibility, and cancelled campaigns cannot
resurrect future work. Successful enrollment counts are derived idempotently;
exhausted running campaigns and their run rows now finish. Older dispatched
enrollments stored as `retry` are recognized, and exhausted abandoned leases
become terminal instead of staying stuck.

Real PostgreSQL reproduced campaign-wide concurrency and rate oversubscription
before repair. Campaign-row coordination and refreshed state now cover independent
transactions, stale pause/cancel state and cancellation during dispatch. Uncertain
engine failures and provider mismatches retain their reserved call/capacity instead
of creating a potentially duplicate fresh-key attempt. These uncertain outcomes
still require authoritative terminal evidence or explicit reconciliation.

The real local-API browser smoke also drives API-key create, disable/enable,
rotate and revoke actions, checks secret-once responses and rejects old/disabled/
revoked credentials. Reports are downloaded as real CSV data; cross-tenant export
is rejected. No frontend/backend product change was needed for this test expansion.

## Agent, media and staging follow-through

The next API audit reproduced an additional tenant breach: a foreign-tenant JWT
could read private agent versions and create/publish/roll back versions even
though the agent-detail endpoint denied access. All version endpoints now reuse
the existing RoleChecker against the agent's stored tenant. Reads retain viewer/
operator/admin access; mutations require that tenant's admin or a superuser.
Forty-three real-JWT API cases cover denial without state change, forged tenant
parameters, sequential rollback and corrupt cross-agent active-version pointers.

Rollback now archives its displaced version; both transitions bind archival to
the owning agent. Independent review also exposed a publication race. Real
PostgreSQL reproduced stale previous-version state and two published versions;
agent-row serialization with refreshed ORM state now passes overlapping publish/
publish and publish/rollback regressions. SQLite tests do not establish that lock
guarantee, and the change does not add multi-replica ticket admission or HA.

The version API previously dropped runtime tool policy, including an explicit
empty allowlist. Typed configuration now preserves deny-all, write permissions
and schema pins. Valid legacy flat policy normalizes to the canonical nested
shape; a nested mapping deliberately wins, including an empty mapping. Literal
booleans are required for writes, matching the gateway's permission semantics.
Malformed persisted policy now fails response validation instead of silently
becoming enabled; such legacy data still needs explicit correction.

Agent configuration now exposes draft creation, explicit publication and rollback
through existing hooks. New drafts start with no runtime tools and writes off;
copying an existing policy preserves its values. The JSON editor submits typed
values unchanged for backend validation. The real isolated API/browser smoke
checks persisted transitions, malformed-policy 422/input retention, default-read
versus deny-all policy, and operator read-only configuration/API denial. The
ignored agent-type selector was removed. DESIGN.md guided conservative reuse of
existing components and one policy source, not a new visual system.

The browser media hook now owns resources across async start/stop/replacement,
stops late media, handles signaling errors, and prevents stale callbacks from
touching replacement peers/streams. Its rendered browser test uses fake media,
socket and peer APIs; no microphone, live WebRTC or Coturn relay was exercised.

Staging validation no longer accepts the unchanged placeholder-secret example.
The stdlib Python helper rejects duplicate keys, invalid values, placeholders
and short effective credentials after real Compose rendering without sourcing
the env file or printing secrets. Ordinary behavioral tests use a controlled
Docker executable stub; separate real read-only rendering probes also reject
unsafe shell overrides. This is a preflight, not a deployment or live health test.

Desktop screenshots preserve the existing dashboard style. A 390px narrow
viewport produced an 876px full-page capture in the inherited shell. Mobile
responsiveness is still failing; the limited form-style verdict is not mobile
or whole-product accessibility acceptance.

The first combined gate for this follow-through passed without source/test/script
changes during execution. The independent architecture recheck cleared the
backend/schema/gate concerns and retains WATCH for the inherited mobile shell.
The code lane found no remaining backend/security blocker in this bounded patch;
the combined local-patch recommendation is COMMENT, not release approval.

Independent frontend verification initially failed with one unsettled API request
under system Chrome 152; the exact request was not recorded. The full gate passed
under cached Chrome 138, and a later isolated product smoke also passed under
Chrome 152. Neither the browser version nor Node concurrency is an established
cause. The existing lock already serializes browser fixture lifetimes. `npm test`
now also orders test files conservatively, and a red/green regression ensures
timeout diagnostics expose request methods/paths/types without query credentials
or discarding pending requests. The smoke records its Chromium version; the
five-second limit and strict failure checks remain intact. The independent code
lane approved both small test-harness changes. The earlier intermittent failure
remains unlocalized, not proven eliminated by serialization.

The next combined run exposed a separate, identified synchronization gap under
Chrome 138: an API-key list refresh was aborted while the smoke advanced to the
next route after successful direct API checks. Delaying the real list response
also reproduced a stale-switch second toggle before repair. The smoke now waits
for the expected row prefix/switch and pending-request settlement after each
mutation. With that same delayed-response fixture, the product smoke passes;
the independent full frontend gate also passes all 25 tests, typing and build
on Chrome 152. No app change, broad abort exclusion or timeout increase was used.
The independent code lane approved the final test delta with zero findings;
architecture rechecked it and retains WATCH only for the inherited mobile shell
in this scope. Final combined recommendation: COMMENT for the local patch.

## Verification evidence

Commands and environment prerequisites are in
[PROJECT_VERIFICATION.md](PROJECT_VERIFICATION.md). After the implementation
and final test follow-up froze, `bash scripts/verify_p0_p1.sh all` passed as one
uninterrupted process (exit 0, completed 18:58 UTC), including agent
authorization/publication, policy, media lifecycle and staging repairs, expanded browser assertions,
delayed real API-key list refresh, distributed product-engine and Redis quota
tests. All 18 scoped source/test/script hashes were unchanged during the final
checked run.
The combined run used the documented browser overrides and reported Chromium
138.0.7204.168. A separate independent exact frontend gate also passed with
Chromium 152.0.7977.82. These are runtime-specific checks, not proof that the
earlier unlocalized pending-request timeout can never recur. The earlier disk-full
recovery and temporary cache move are recorded separately below.

| Gate | Latest independently rerun evidence |
| --- | --- |
| Root wrapper | 289 passed, 4 Docker-only cases skipped; contract hashes and schema-only tool validation passed. |
| Backend wrapper | 334 passed, 17 Docker-only cases skipped, 2 dependency deprecation warnings. |
| Frontend wrapper | 25 tests passed, TypeScript passed, production build passed. Includes real local-API browser publication/error/policy smoke, delayed API-key refresh, redacted timeout diagnostics and rendered SSE/media hook tests. |
| OpenCall wrapper | 862 passed, 4 dependency deprecation warnings; wrapper exited successfully. |
| Docker integration wrapper | 2 nginx, 6 product-engine/harness, 10 migration/campaign/agent-version PostgreSQL and 28 Redis/API-key tests passed with opt-in flags. These include ordinary unit cases as well as all 21 Docker-only cases; do not sum as unique tests. |
| Static wrapper | Root Ruff and Mypy (52 source files) passed; backend Ruff and strict Mypy with typed Pydantic constructors (98 source files) passed. |
| Dependency/patch hygiene | Root `uv lock --check`, contract manifest and `git diff --check` passed. |

The independent code-reviewer approved bounded rechecks of the notification,
provider-response, Redis quota/lifecycle, seed-ordering and distributed-harness
repairs, plus the campaign lifecycle/coordination and expanded browser checks.
The campaign review's final finding, an unsafe ambiguous-dispatch test expectation, was
corrected and independently rechecked with zero remaining findings.
Those approvals are for the reviewed changes, not a production-readiness
or whole-repository guarantee.

The root tool validator returned no schema issues and an empty execution result
list. This is not evidence that an external CRM or other tool ran successfully.
Browser data came from a real isolated SQLite-backed API, but provider/CRM/media
side effects were disabled or fake. PostgreSQL/Redis/nginx fixtures were
disposable, local and separate from the user's running services.
The distributed test used the real engine HTTP implementation, not the product's
fake engine adapter, but still selected a fake external provider. No test-owned
containers or networks remained after the final gate.

## Main changed surfaces

- Backend authentication/contracts: `backend/src/control_plane/auth/deps.py`,
  routers `calls.py`, `ingest.py` and `leads.py`, schemas/models and demo
  seed/verification.
- Agent authorization/publication: `backend/src/control_plane/api/routers/agents.py`,
  `schemas/agent.py`, real-JWT/policy regressions and independent-transaction
  PostgreSQL publication tests.
- API-key quotas/lifecycle: `backend/src/control_plane/services/api_key_service.py`,
  app shutdown and real Redis regression fixtures.
- Campaign lifecycle/coordination: `backend/src/control_plane/services/campaign_service.py`,
  campaign unit regressions, PostgreSQL transaction tests and real HTTP worker-tick
  integration in the existing product-engine harness.
- Realtime/transactions: `backend/src/control_plane/events/{broker,sse,tickets}.py`,
  `db/session.py`, `services/handoff_fallback_service.py`, application/worker
  lifecycle, staging API/worker Redis configuration.
- Post-call correctness: backend sentiment/post-call services; root
  `src/voice_agent/services/post_call.py`, `tools/server.py`, policy and transports.
- Frontend contracts: `src/api/hooks/useSSE.ts`, API client/services/types,
  lead queue/import and agent configuration pages, CSV utility and browser tests
  under `frontend/frontend-mookup/`.
- Browser media ownership: `src/api/hooks/useWebRTCSignaling.ts` and its rendered
  lifecycle fixture/test; agent draft/publication UI and real-API browser smoke.
- Verification: `scripts/verify_p0_p1.sh`, `scripts/smoke_p0_staging.sh`, regression
  tests, root/backend typing configuration, root dependency constraint/lock,
  active nginx config, deployment/migration fixtures and
  `tests/test_product_engine_integration.py`.
- Effective staging preflight: `scripts/staging_validate.sh`,
  `scripts/staging_env_validate.py`, operational behavioral tests and runbook.
- Documentation: backend README, verification guide, readiness matrix, remaining
  backlog and staging runbook. Historical review evidence is preserved.

Simplifications: removed obsolete RAG dependency declarations, stale typing
configuration, invalid transport fallback classes and unsupported frontend API
helpers; reused the existing Redis dependency and existing API/tool boundaries.
Campaign dispatch no longer depends on unused legacy deployment/runtime rows;
the two HTTP integration scenarios share the existing isolated stack setup.
Agent routes share the existing role policy, browser media has one owned cleanup
path, and the publication editor has one policy source instead of competing
controls. The ignored create-form selector was removed rather than inventing a
backend field. No new dependency was added for these repairs.

## What still blocks a release

1. Confirm launch scope: current P0/P1/P2 candidate versus explicitly deferred
   RAG, messaging, email/calendar, external MCP and recovery features.
2. Confirm release repository. `origin` currently points to
   `matheusfalcaopinto/triple-hybrid-rag`; do not publish voice-agent changes to
   it without confirmation. The large pre-existing dirty tree is not a coherent
   committed release snapshot yet.
3. Authorize and provide an isolated staging profile for real engine/provider
   calls, CRM writes and browser/Coturn media. No such live certification is
   claimed by local tests.
4. Complete dated operational evidence: representative DB upgrade/rollback,
   campaign pacing/soak, latency/capacity/cost targets, health/alerts and rollback.

Known limitations remain explicit: single API process for ticket admission,
transient pub/sub without replay/outbox, possible notification loss on shutdown
or disconnect (the database is authoritative), per-channel rather than global
SSE ordering, frontend `strict: false`, and a 767.68 kB minified JS entry chunk
(211.45 kB gzip). The optional legacy calendar migration utility also retains
four lint findings outside the canonical source/test release-gate targets; it
was not executed or presented as a supported integration.

Campaign coordination retains the existing transaction-across-engine-I/O model.
It does not establish durable exactly-once delivery after process death or a
database commit failure following engine acceptance. The local harness exercises
the production campaign tick in separate subprocesses, not every startup loop of
the full worker, live pacing/soak, or automatic resolution of uncertain dispatches.

The native project goal remains active. These local repairs are progress toward
it, not a substitute for missing release authority or live evidence.

Workspace capacity also interrupted verification: the NVMe had zero available
space. Two generated Mypy caches were temporarily preserved on `/tmp` and were
restored to their original paths afterward; no source or dependency tree was
removed. The final check showed approximately 17 GB available on that 916 GB
filesystem (99% reported usage). Further storage cleanup is not part of this
checkpoint.
