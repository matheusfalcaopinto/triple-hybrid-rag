# P1 readiness matrix

Updated: 2026-09-05

Status: implementation for the selected plan exists locally, but no capability
is production-certified. Treat every provider/media/product workflow below as
`candidate` until dated live evidence is attached.

## Promotion rule

Do not label a capability as `production` from unit tests, mocks, local fake
providers, schema validation, or compose rendering. Promotion requires a dated
staging/live record with provider credentials, browser evidence when browser
media is involved, rollback notes, and the exact commit/config used.

## Current matrix

Local verification has expanded since the original matrix: authenticated
browser smoke now uses real isolated backend APIs and a production frontend
bundle; PostgreSQL upgrade/offline-SQL and nginx HTTP/WebSocket checks run in
owned Docker fixtures; root/backend lint and typing are executable gates.
The separate engine suite has also been run locally. A distributed local test
now launches both real apps against separate PostgreSQL databases, dispatches a
fake-provider command over HTTP and verifies persisted engine state, idempotency
and product event projection. Real Redis tests cover shared/concurrent API-key
quotas, missing-expiry repair and outage failure. See
[project verification](../development/PROJECT_VERIFICATION.md) for commands,
environment boundaries and the distinction between local fake services and
live certification. These results do not promote any capability to production.

Campaign follow-through also exercises real HTTP worker ticks plus independent
PostgreSQL transactions for rate/concurrency limits, stale state and cancellation.
Local regressions cover stable retries, completion, older dispatched-enrollment
state and conservative handling of uncertain engine responses. Browser checks
now include API-key lifecycle/credential rejection and real CSV downloads with
cross-tenant rejection. Transaction-across-engine-I/O and unresolved uncertain
dispatch recovery remain explicit limits, not exactly-once delivery guarantees.

Agent-version API regressions now exercise real JWT membership checks against
the agent's stored tenant, administrator-only mutations and sequential rollback
archival. Real PostgreSQL transactions also exercise concurrent publish/rollback
serialization and stale ORM state; a corrupt active pointer cannot archive a
foreign agent's version. Tool policy round trips preserve explicit deny-all and schema pins,
normalize valid legacy flat policy with nested precedence, and reject coerced
write-permission booleans. Browser media lifecycle tests use fake media/socket/
peer APIs to verify owned cleanup and stale callbacks, not live WebRTC. The
staging preflight checks declared and rendered Compose values without starting
services; neither a passing preflight nor these tests promote a capability.
The real-API browser flow now covers draft/publish/rollback and typed policy
errors with retained input. Responsive checks measure 12 routes at
390/768/1440px without document overflow and exercise an active dashboard
tooltip across resizing. The dashboard uses tenant-scoped UTC time buckets;
range changes and analytics headline totals are checked against real API data.
These bounded checks are not whole-product mobile or accessibility acceptance.

Membership role changes are tenant-scoped, serialize on the establishment row,
and recheck the actor's current role after acquiring the lock. Real PostgreSQL
tests cover concurrent last-admin demotions and stale authentication ORM state.
New-user invitations report `pending`; email delivery and acceptance are not
implemented by that status change.

| Area | Registry state | Current implementation | Production blocker |
| --- | --- | --- | --- |
| Call-engine boundary | candidate | `voice-agent-v5` keeps auth/RBAC, tenants, CRM, campaigns, reports, API keys, frontend, event projection and tool gateway. OpenCall remains the call-engine authority for provider placement, media, lifecycle events, recordings and Pipecat runtime. | Combined CI/release gate and deployed staging evidence across both repos. |
| Twilio PSTN voice | candidate | OpenCall owns Twilio provider, Twilio callbacks, media WebSocket admission, recordings and signed callback validation. Control-plane stores projected calls, artifacts and commands. Root legacy Twilio runtime stays fail-closed by default. | Live inbound/outbound certification: signed callbacks, media, AMD/status/recording, terminal state and retry/duplicate behavior. |
| Twilio WhatsApp Calling | candidate | OpenCall Twilio provider normalizes `whatsapp:+E164` addressing. Control-plane has WhatsApp permission records and campaign/outbound gates by provider/channel. | Twilio WhatsApp Calling approval, live outbound/inbound media evidence and documented permission evidence. |
| Meta WhatsApp Calling | candidate | OpenCall has Meta Graph provider, signed Meta webhook verification, inbound call handling, Meta WebRTC bridge and outbound connect path. Control-plane persists provider/channel and gates outbound permissions. | Meta Business approval, live call connect/pre_accept/accept/terminate evidence, real SDP/media test and webhook replay evidence. |
| WhatsApp outbound permissions | candidate | Control-plane stores tenant/provider-scoped permission request/grant/read/revoke records and campaign/outbound paths require granted, unexpired permission. Request creation is kill-switch gated. | Provider/user evidence policy and live provider-specific permission workflow validation. |
| Warm browser handoff | candidate | Control-plane queues handoffs, enforces operator access, claims one operator, issues one-time media tickets, mints short-lived TURN credentials and proxies browser signaling to OpenCall. OpenCall has Twilio WebRTC bridge with mute/unmute/takeover/hangup semantics and server-side aiortc ICE/TURN configuration. | Browser smoke with real WebRTC, Twilio media, Coturn relay and operator reconnect/expiry evidence. |
| Handoff fallback | candidate | Expired/declined/cancelled handoffs are retried durably. PSTN calls use OpenCall cold transfer. WhatsApp calls do not bridge to PSTN and instead create CRM callback tasks. | Live PSTN transfer evidence plus CRM staging evidence for WhatsApp callback task creation and retries. |
| Progressive campaign dialer | candidate | Control-plane supports campaign create/list/start/pause/resume/cancel, enrollments, attempts, leases, heartbeat/recovery, weekday schedule windows, pacing/concurrency, DNC/blacklist/consent checks, exact provider/channel dispatch and WhatsApp permission checks. Worker loop processes running campaigns. | Live pacing/volume test, provider cost guardrails, allowlist policy and operational rollback drill. |
| CRM/runtime tools | candidate | OpenCall Pipecat real pipeline can register runtime tools and execute a control-plane HTTP-backed tool provider. Control-plane tool gateway owns tenant binding, CRM read/write kill switches, schema hashes, audit-before-side-effect, idempotency and Supabase PostgREST adapter. | Staging Supabase binding, enabled launch allowlist, write dry-run/rollback evidence and call-path tool execution evidence with real credentials. |
| Textual knowledge lookup | candidate | Implemented as tenant-scoped CRM/PostgREST textual `knowledge_base` lookup through the tool gateway. This is not vector RAG. | Staging data validation, latency budget and content governance. |
| Native simulator | candidate | Control-plane creates agent simulations pinned to active agent versions, forwards text turns and tool results to OpenCall, and proxies authenticated voice signaling tickets. OpenCall has native text simulation and browser voice WebRTC simulation with shared server-side ICE/TURN configuration. | Browser/Coturn smoke and staging evidence for non-fake provider mode if promoted. |
| Product API keys | candidate | Admin API creates/revokes/rotates hashed `ocp_` keys, returns secret once, enforces scopes, expiry, status, last-used timestamp and rate limits. Staging includes Redis and supplies `REDIS_URL`; non-development fails closed without it. Local independent-instance/concurrent Redis tests verify shared quotas, atomic expiry and outage rejection. | Deployed multi-instance Redis evidence, abuse test and external consumer smoke. |
| Operational reports | candidate | Control-plane exposes tenant-scoped agent/calls/operational reports and bounded CSV export. Operational report includes required headline/status totals and provider, channel, campaign, handoff and tool aggregates. Dashboard volume uses zero-filled UTC hour/day buckets. Local tests cover zero/null values, future-row exclusion, PostgreSQL timezone independence, real browser range/totals readback, CSV download and cross-tenant rejection. | Representative staging data, query/performance budgets, CSV privacy review and deployed browser evidence. |
| Frontend operational screens | candidate | Active frontend routes cover dashboard, establishments, agents/config/tools/test, calls/history/detail, leads, campaigns, handoffs, settings/profile/integrations/API keys and reports analytics/export. Local real-API browser smoke covers login and core screens, CSV import and lead pagination. Unsupported billing/cost/help surfaces fail closed or redirect. | Deployed/live-engine browser evidence, mutation/error-path and visual/accessibility coverage, actual WebRTC media and production bundle/performance work. |
| Observability and staging shape | candidate | Staging compose includes control-plane, worker, frontend, call-engine, Redis, separate DBs, Coturn, migration jobs and env gates for TURN/provider/CRM/tool flags. | Real deployed health/readiness, metrics dashboards, alert thresholds, soak/SLO baseline and rollback rehearsal. |
| Scale/HA/outbox/DR | unavailable | Intentionally left out of the selected implementation scope. | See `docs/remaining-backlog.md`. |
| Extra providers/local speech/RAG/MCP/email/calendar/password reset | unavailable | Not certified for the selected implementation scope. | See `docs/remaining-backlog.md`. |

## Evidence inspected for this matrix

- Backend capability registry: `backend/src/control_plane/services/capabilities.py`.
- Backend routes/services: campaigns, calls/handoffs/WhatsApp permissions,
  simulations, API keys, reports, tool gateway and CRM adapter.
- Backend tests: `test_campaign_dialer.py`,
  `test_handoff_and_whatsapp_permissions.py`, `test_handoff_fallback.py`,
  `test_agent_simulations.py`, `test_api_keys.py`,
  `test_reports_operational.py`, `test_capabilities.py`.
- OpenCall implementation: Meta provider/webhooks/WebRTC, Twilio provider,
  shared WebRTC ICE/TURN helper, handoff WebRTC bridge, native simulations and
  runtime tool provider/executor.
- OpenCall focused validation: `tests/test_webrtc_ice.py`,
  `tests/test_webrtc_bridge.py`, `tests/test_native_simulations.py`,
  `tests/test_meta_webrtc.py`, `tests/test_meta_whatsapp_provider.py` passed
  locally with 21 tests.
- Frontend routes and pages under `frontend/frontend-mookup/src/App.tsx` and the
  campaigns, handoffs, settings API keys, agent test and reports pages.

This matrix records source-level readiness. It is not a live certification log.
