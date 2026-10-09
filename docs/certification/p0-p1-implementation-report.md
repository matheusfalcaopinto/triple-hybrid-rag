# P0/P1/P2 selected-plan implementation report

Date: 2026-08-24

Status: the selected implementation plan has been brought into the local
codebase as candidate functionality. The system is still not production
certified. Live provider calls, browser WebRTC certification, CRM staging
credentials, multi-instance Redis evidence, soak/SLO evidence and release CI
remain open gates.

This report supersedes the older P0/P1-only checkpoint for current planning.
Historical documents remain useful for context. This file records the original
2026-08-24 checkpoint; its validation counts and debt statements below are not
current-run results. The maintained source-readiness snapshot is the
[P1 readiness matrix](p1-readiness-matrix.md), with current executable commands
and evidence boundaries in [project verification](../development/PROJECT_VERIFICATION.md).

## 2026-09-05 review-closure update

The selected product/OpenCall boundary is unchanged. Local verification now
includes a real-API production-bundle browser smoke, responsive route checks,
root/backend typing and lint gates, and independent PostgreSQL/Redis/nginx and
product-engine integration fixtures. Reporting, membership-role updates and
legacy runtime recording/termination have received regression-backed corrections.
The [review-closure report](review-closure-2026-09-05.md) records this pass's exact
results and remaining limitations. No local gate promotes a capability to
production; provider/media/CRM and deployed release evidence remain required.

## What changed from the earlier checkpoint

The earlier checkpoint treated WhatsApp Calling, handoff, campaign dialer,
CRM-in-runtime tools, simulator, API keys, reports and several frontend screens
as absent or deferred. Those items now exist locally and are exposed as
`candidate`, not `production`.

The product architecture remains split:

| Component | Current responsibility |
| --- | --- |
| `voice-agent-v5` control-plane | Auth/RBAC, tenants, agents, CRM bindings, tool gateway, campaigns, calls projection, WhatsApp permissions, handoff queue, API keys, reports, simulator proxy, SSE/API and frontend |
| OpenCall / `hermes-call-engine` | Provider placement, Twilio/Meta webhooks, media WebSockets/WebRTC, lifecycle events, recordings, Pipecat runtime and runtime tool execution |
| Root `src/voice_agent` runtime | Legacy compatibility runtime; Twilio legacy path is fail-closed by default and is not the launch path |
| Frontend mockup | Active operational UI against the control-plane; mock mode is explicit and non-mock unsupported paths fail closed |

## Implemented candidate capabilities

| Capability | Current implementation | Status |
| --- | --- | --- |
| Twilio PSTN calling | OpenCall Twilio provider, signed webhook handling, outbound reservation/idempotency, media session admission, callback projection and recording metadata/proxy remain in place. | candidate, live validation pending |
| Twilio WhatsApp Calling | Twilio provider supports WhatsApp addressing; control-plane models provider/channel and enforces WhatsApp call permissions for outbound/campaign use. | candidate, live validation pending |
| Meta WhatsApp Calling | OpenCall has Meta Graph `/calls` provider, webhook verification/signature checks, inbound connect handling, pre_accept/accept/reject/terminate actions and Meta WebRTC media bridge. | candidate, live validation pending |
| WhatsApp permissions | Control-plane supports request, grant, read and revoke records scoped by tenant, phone and provider; outbound paths require a granted permission. | candidate, provider evidence pending |
| Warm handoff | Control-plane supports handoff request/reuse, queue listing, operator sessions, single-operator claim, decline/cancel, media ticket refresh, TURN credential minting and signaling proxy. OpenCall supports Twilio browser WebRTC takeover controls and shared server-side aiortc ICE/TURN configuration. | candidate, browser/provider validation pending |
| Handoff fallback | Durable fallback worker executes channel-specific fallback: PSTN cold transfer through OpenCall, WhatsApp CRM callback task with retries and idempotency. | candidate, live CRM/provider validation pending |
| Campaign dialer | Campaign API, models, attempts, enrollments, runs, schedule/pacing/concurrency, leases, heartbeat/recovery, DNC/consent checks, provider/channel exactness and WhatsApp permission checks are implemented. | candidate, kill-switch/live validation pending |
| CRM/runtime tools | OpenCall Pipecat real pipeline can expose remote control-plane tools through `RuntimeToolExecutor`. Control-plane tool gateway executes CRM/customer/knowledge/handoff tools with tenant binding, schema hashes, allowlists, kill switches, audit and idempotency. | candidate, staging CRM validation pending |
| Agent simulator | Control-plane creates simulations pinned to active agent versions, sends text turns/tool results, issues one-time voice tickets and proxies signaling. OpenCall handles native text and voice/WebRTC simulation through the same server-side ICE/TURN helper. | candidate, browser/Coturn validation pending |
| Product API keys | Tenant-scoped hashed API keys with one-time secret return, scopes, expiry, status, revoke/rotate, last-used tracking and Redis-backed rate limit enforcement. Staging compose includes Redis and injects `REDIS_URL`. | candidate, multi-instance staging validation pending |
| Reports | Agent/calls/operational reports and bounded calls CSV export exist; operational report includes provider/channel/campaign/handoff/tool dimensions. | candidate, staging data validation pending |
| Frontend screens | Operational routes now cover campaigns, handoffs, agent simulator, reports analytics/export and settings API keys in addition to the existing dashboard/calls/agents/leads/settings surfaces. | candidate, no-mock browser validation pending |

## Safety and gating still in effect

- Capability registry states remain `candidate` or `unavailable`; no selected
  workflow is marked `production`.
- Campaign live dispatch requires `CAMPAIGN_DIALER_ENABLED=true` and
  `CAMPAIGN_LIVE_APPROVED=true`; allowlists can further restrict tenants and
  destinations.
- CRM read/write tools are disabled unless `CRM_TOOLS_READ_ENABLED` and/or
  `CRM_TOOLS_WRITE_ENABLED` are enabled and exactly one active CRM binding is
  configured.
- Operator handoff is gated by `OPERATOR_HANDOFF_ENABLED`.
- WhatsApp permission requests are gated by
  `WHATSAPP_PERMISSION_REQUESTS_ENABLED`.
- API key rate limiting requires Redis outside development.
- Root legacy Twilio webhooks remain disabled by default.
- TURN credentials are short-lived and derived from `TURN_SHARED_SECRET`; the
  shared secret is not sent to the browser.

## Source evidence

| Area | Primary source evidence |
| --- | --- |
| Capability honesty | `backend/src/control_plane/services/capabilities.py`, `backend/tests/test_capabilities.py` |
| Campaign dialer | `backend/src/control_plane/services/campaign_service.py`, `backend/src/control_plane/api/routers/campaigns.py`, `backend/tests/test_campaign_dialer.py` |
| Handoff and WhatsApp permissions | `backend/src/control_plane/api/routers/calls.py`, `backend/src/control_plane/services/handoff_fallback_service.py`, `backend/tests/test_handoff_and_whatsapp_permissions.py`, `backend/tests/test_handoff_fallback.py` |
| CRM/tools | `backend/src/control_plane/services/tool_gateway.py`, `backend/src/control_plane/services/crm_adapter.py`, `backend/src/control_plane/api/routers/internal_tools.py`, OpenCall `runtime_tools/control_plane.py` and `runtime_tools/registry.py` |
| Simulator | `backend/src/control_plane/api/routers/simulations.py`, OpenCall `api/simulations.py`, `media/simulation.py`, `tests/test_native_simulations.py` |
| WhatsApp providers | OpenCall `providers/twilio.py`, `providers/meta.py`, `api/meta_webhooks.py`, `media/meta_webrtc.py`, versioned event envelopes in `contracts/call_engine_v1.py`, `tests/test_meta_whatsapp_provider.py`, `tests/test_meta_webrtc.py` |
| WebRTC handoff | OpenCall `media/ice.py`, `media/webrtc_bridge.py`, `tests/test_webrtc_ice.py`, `tests/test_webrtc_bridge.py`; frontend `useWebRTCSignaling.ts`, `HandoffsQueue.tsx` |
| Product API keys | `backend/src/control_plane/services/api_key_service.py`, `backend/src/control_plane/api/routers/api_keys.py`, `backend/tests/test_api_keys.py` |
| Reports/frontend | `backend/src/control_plane/api/routers/reports.py`, `backend/tests/test_reports_operational.py`, frontend `App.tsx`, campaigns/handoffs/reports/API keys pages |

## Validation status

The following validation was rerun against the current worktree on 2026-08-24.
It proves local implementation integrity, not provider or production
certification.

| Gate | Current local result |
| --- | --- |
| Root runtime tests | 234 passed, 5 warnings |
| Backend tests | 202 passed, 2 warnings |
| OpenCall tests | 862 passed, 4 warnings |
| Frontend tests | 8 unit tests and 2 SSE contract tests passed |
| Frontend static/build/security | TypeScript passed; production build passed; `npm audit` reported 0 vulnerabilities; build retains a 755.63 kB chunk warning |
| Backend lint | Full `ruff check src tests` passed |
| OpenCall lint/compile | Full `ruff check src tests` and `compileall src/opencall_engine` passed |
| Focused typing | Mypy passed for the new TURN, call-engine, simulations, handoff, campaign and CRM/tool service surfaces |
| Backend migrations | PostgreSQL 16 and SQLite upgrade/check/downgrade/upgrade passed |
| OpenCall migrations | PostgreSQL 16 upgrade/check/downgrade/upgrade passed |
| Staging shape | Environment validator, compose render and 4 staging contract tests passed |
| Patch hygiene | `git diff --check` passed in both repositories |

Repository-wide static debt remains outside the selected feature work: the
legacy root runtime still has Ruff violations, and the backend's full strict
Mypy run still reports broad pre-existing SQLAlchemy/model typing debt. These
gates must be baselined or fixed before release CI can be made mandatory.

## Maturity assessment

| Area | Current maturity | Remaining risk |
| --- | --- | --- |
| Architecture | Boundary between product and call-engine is coherent and still avoids split-brain lifecycle ownership. | Distributed deploy/release discipline and CI are still manual. |
| Provider integrations | Twilio and Meta code paths are present and locally testable. | Live provider behavior, ordering and approval constraints are not certified. |
| Media | Twilio Media Streams, browser WebRTC handoff, Meta WebRTC and simulator WebRTC are implemented. | Coturn/browser/provider interoperability needs real staging proof. |
| Campaign operations | Dialer has durable attempts, leases and conservative provider/channel gates. | Live pacing, billing/cost controls and operator rollback need rehearsal. |
| CRM/tools | Tool execution is governed and auditable with remote control-plane provider support in OpenCall. | Real Supabase credentials/data, enabled allowlist and call-path evidence are pending. |
| Frontend | Main operational pages are wired to backend services. | Visual E2E, no-mock browser smoke and bundle/performance cleanup are pending. |
| Security posture | Fail-closed capability registry, service auth, scoped API keys, tenant checks, redaction and kill switches exist. | Multi-instance abuse controls, browser token storage risk and CI enforcement remain open. |

## Production certification blockers

- Twilio PSTN live inbound/outbound certification.
- Twilio WhatsApp Calling live certification and provider approval evidence.
- Meta WhatsApp Calling live certification and business approval evidence.
- Browser WebRTC handoff and simulator smoke through real Coturn.
- CRM staging with read/write tool execution from the OpenCall Pipecat path.
- Campaign live pacing/allowlist/rollback rehearsal.
- Product API key rate limiting with Redis in a multi-instance environment.
- Operational reports against representative staging data.
- Authenticated no-mock frontend browser smoke.
- Soak/SLO dashboards, alerts, representative DB upgrade and release CI.

Items intentionally outside this selected implementation are listed in
`docs/remaining-backlog.md`.
