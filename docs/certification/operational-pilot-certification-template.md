# Operational pilot certification evidence

Status: not certified until every required live row contains dated evidence.

Do not promote a capability from `candidate` to `production` from unit tests,
configuration presence, provider profile discovery, or documentation alone.

## Build and deployment identity

- Date/time and operator:
- Control-plane image and migration head:
- OpenCall image and migration head:
- Frontend image:
- Coturn image, realm, and public relay range:
- Establishment and destination allowlists:
- Kill-switch snapshot:

## Provider/direction matrix

| Capability | Offline/contract | Replay/webhook | Live call | Terminal lifecycle | Decision |
| --- | --- | --- | --- | --- | --- |
| PSTN / Twilio / inbound | pending | pending | pending | pending | unavailable |
| PSTN / Twilio / outbound | pending | pending | pending | pending | unavailable |
| WhatsApp / Twilio / inbound | pending | pending | pending | pending | unavailable |
| WhatsApp / Twilio / outbound with permission | pending | pending | pending | pending | unavailable |
| WhatsApp / Meta / inbound | pending | pending | pending | pending | unavailable |
| WhatsApp / Meta / outbound with permission | pending | pending | pending | pending | unavailable |

For every live call record `product_call_id`, `engine_call_id`, provider-native
ID, selected profile, trace ID, signature result, media result, terminal event,
dedup/replay result, and sanitized logs.

## WhatsApp permission evidence

- Permission request is a system operation and is absent from the LLM catalog:
- Destination/provider scope checked:
- Granted, denied, expired, and revoked paths checked:
- Rolling connected-call limit checked:
- Outbound without permission failed closed:
- No cross-provider permission reuse:

## Browser operator handoff

- Two operators raced for one handoff; exactly one claim succeeded:
- Operator saw tenant-scoped transcript and CRM summary before join:
- Browser used a one-time media ticket:
- TURN credential expired after configured TTL:
- Caller/operator audio was bidirectional:
- Deterministic introduction was recorded:
- LLM/TTS/tool output was absent after takeover:
- Claim/connect timeout returned the request to the queue:
- PSTN fallback was tested:
- WhatsApp fallback created a CRM callback task without PSTN bridging:
- No audio or context crossed establishment boundaries:

## Native CRM tools

- Two organizations with the same phone remained isolated:
- Forged `org_id`, `tenant_id`, and `establishment_id` arguments were rejected:
- Read and write allowlists were pinned to an agent version:
- Duplicate write invocation returned the original result:
- Timeout and Supabase-unavailable paths kept the call alive:
- Audit arguments/results were redacted:
- OpenCall had no Supabase credential or direct database route:

## Progressive campaign pilot

- Campaign had one fixed channel/provider/profile:
- Start failed without deployment, establishment, destination, lead, and permission gates:
- Two workers claimed enrollments without duplicate calls:
- Two-calls/minute pacing and max-two concurrency were observed:
- Local timezone and weekday 09:00–18:00 window were observed:
- Invalid schedule failed closed:
- Busy/no-answer/transient retry timing was observed:
- DNC/invalid/permission/provider-policy results did not retry:
- Pause prevented new dispatch while preserving active calls:
- Resume created a new run:
- Cancel skipped pending/retry work without ending active calls:
- Campaign completed only after no pending/retry/in-progress enrollment remained:

## Frontend E2E

- `VITE_ENABLE_MOCK_DATA=false`:
- Admin/operator/viewer authorization checked:
- Loading, empty, error, forbidden, and unavailable states checked:
- Handoff queue and WebRTC console checked in Playwright:
- Text and browser-voice simulator used fake mode by default:
- Provider screens exposed health/references but no secrets:
- Billing, helpdesk, external MCP, and advanced reporting were absent from production navigation:

## Rollback rehearsal

- Campaign dispatch disabled:
- WhatsApp permission requests and outbound disabled:
- Operator handoff disabled:
- OpenCall outbound kill switch enabled:
- Control plane changed to fake/disabled engine mode:
- Active provider calls were handled explicitly:
- Raw event inbox and audit records were preserved:

## Certification decision

- Decision: not-certified
- Production capabilities approved:
- Capabilities remaining candidate/unavailable:
- Blockers and owners:
