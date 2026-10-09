# P0 live certification evidence

Status: not production-certified.

Complete this document only with real staging evidence. Do not fabricate live
Twilio results.

## Environment

- Date:
- Operator:
- Control-plane image:
- Call-engine image:
- Frontend image:
- Database migration head:
- Feature flags:
- Staging URLs:

## Inbound Twilio call

- Call time:
- `product_call_id`:
- `engine_call_id`:
- Provider SID:
- Signature validation evidence:
- Terminal status:
- Replay/dedup evidence:
- Notes:

## Outbound Twilio call

- Call time:
- `product_call_id`:
- `engine_call_id`:
- Provider SID:
- Callback sequence:
- Terminal status:
- Replay/dedup evidence:
- Notes:

## AMD

- Callback received:
- Classification:
- Raw provider result:
- Projection state:
- Notes:

## Recording

- Provider recording SID:
- Artifact URI:
- Metadata persisted:
- Tenant-authorized read checked:
- Notes:

## Rollback rehearsal

- Frontend rolled back or read path verified safe:
- Control-plane `CALL_ENGINE_MODE=disabled`:
- OpenCall emergency kill switch enabled:
- Adapter fake/disabled:
- Engine N-1 restored:
- Raw inbox preserved:
- Replay checked:

## Certification decision

- Decision: not-certified
- Blockers:
- Follow-up owner:
