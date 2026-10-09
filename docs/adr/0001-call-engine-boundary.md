# ADR 0001: Call engine boundary for P0/P1

Date: 2026-08-24
Status: accepted for P0/P1

## Context

`voice-agent-v5` is the product surface: auth, tenants, users, CRM, agents, campaigns,
frontend, call projection, and realtime API. OpenCall is the operational call engine with the
more mature provider lifecycle, media session, recording acquisition, event log, and Twilio
callback handling.

The main risk in merging the two codebases is split-brain lifecycle state: two services
generating call identities, provider SIDs, status transitions, recordings, and terminal outcomes.

## Decision

For P0 and P1, OpenCall remains a separately deployed call-engine service. The control-plane
communicates with it through `contracts/call-engine/v1`.

Responsibilities:

- OpenCall owns provider operations, media sessions, operational lifecycle, event persistence,
  transcript turns, recording acquisition, and call termination.
- `voice-agent-v5` owns user auth, tenant/RBAC, agents, CRM, campaigns, frontend, command API,
  call projection, event inbox, SSE, and product audit.
- The frontend calls only the control-plane.

Call identity:

- `product_call_id` is created by the control-plane before a command leaves the product.
- `engine_call_id` is created by OpenCall and mapped one-to-one to `product_call_id`.
- `provider_call_sid` is assigned only by the provider and is never fabricated.

Delivery:

- P0 starts with authenticated HTTP commands and authenticated HTTP event delivery.
- New queues/outbox infrastructure is deferred until retry or volume evidence requires it.
- The engine persists an operational fact before publishing the corresponding event.
- The control-plane stores raw event plus projection update in the same transaction.

Rollout:

1. fake engine
2. shadow projection
3. real OpenCall command path
4. real UI read path

## Consequences

This adds a distributed boundary early, but keeps ownership explicit and prevents lifecycle
duplication. N/N-1 compatibility is mandatory: consumers must ignore unknown event fields and
preserve raw events for replay. New required fields need a new schema version.

Legacy runtime endpoints in `src/voice_agent/app.py` remain only as compatibility surfaces while
P0 migrates to the call-engine contract. They must fail closed for internal auth and Twilio
callback validation.

## Legacy endpoints to adapt or retire

- Root runtime: `/`, `/incoming-call`, `/outbound-call`, `/call-status`, `/amd-callback`,
  `/recording-status`, `/api/outbound-call`, `/control/*`.
- Backend control-plane: simulated outbound call creation in `api/routers/calls.py`, legacy
  ingest shape in `api/routers/ingest.py`, direct local status mutations for handoff.
- Frontend: dashboard and call details must read the control-plane projection, not runtime or
  engine endpoints.
