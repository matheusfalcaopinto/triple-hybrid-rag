# CALL-ENGINE CONTRACTS

## OVERVIEW
Versioned OpenAPI and JSON Schema snapshots define the boundary between the product control plane and the separately operated call engine. Treat each version and its fixtures as a contract snapshot, not as evidence that an engine build has published or deployed it.

## WHERE TO LOOK
| Concern | Location | Notes |
|---------|----------|-------|
| API commands and responses | `v1/openapi.yaml`, `v2/openapi.yaml` | v2 keeps compatible v1 command paths and adds warm handoff and v2 ingest. |
| Event envelope and payload | `v1/events/`, `v2/events/` | v2 adds `channel` and typed `call.handoff`; unchanged payload schemas may reference v1. |
| Contract examples | `v*/fixtures/valid/`, `v*/fixtures/invalid/` | Valid samples must satisfy schema and consumer parsing; invalid samples must be rejected. |
| Ownership decision | `../../docs/adr/0001-call-engine-boundary.md` | Defines service responsibilities, identity creation, and compatibility expectations. |
| Consumer conformance | `../../backend/tests/test_call_engine_v2_contract.py` | Exercises published schemas, fixtures, commands, ingest, handoff, and v2 checksum coverage. |

## IDENTITY AND OWNERSHIP
- `product_call_id` is created by the control plane before dispatch. It remains the product-owned call identity.
- `engine_call_id` is created by OpenCall and mapped one-to-one to `product_call_id`. Use it for engine calls and event-stream identity; never replace it with the product ID.
- `provider_call_sid` is assigned only by the provider. Do not fabricate one, including for fake-provider calls.
- OpenCall owns provider actions, media, runtime lifecycle, and event emission. The control plane owns product records, command admission, event inbox, projections, and audit. The frontend uses the control plane, not these engine endpoints directly.

## VERSIONING AND COMPATIBILITY
- Keep released snapshots intact. Add a new contract version for breaking changes, including new required fields. Preserve historical events as received; never re-encode them to a newer schema.
- Preserve v1 compatibility: `/api/v1/ingest/call-events` accepts supported v1/v2 envelopes. The v2 ingest route requires `schema_version: 2`; do not relax it to accept v1.
- v2 `call.handoff` is a typed audit event for a requested transfer or warm-bridge request, not proof that a handoff completed. Keep its payload variants aligned with `events/call.handoff.schema.json` and the executable consumer model.
- Envelope objects reject unknown fields. Consumers must tolerate and ignore unknown event fields for forward compatibility, and preserve raw event data for replay. Keep payload strictness explicit in each payload schema; do not weaken `additionalProperties: false` casually.
- Provider and channel describe the original call transport. Handoff events must not reassign the call's provider, channel, tenant, or identity.

## FIXTURES AND CHECKSUMS
- For every contract behavior changed, maintain paired examples: a valid fixture that demonstrates the supported shape and an invalid fixture that demonstrates the rejected shape. Keep invalid cases invalid for the intended rule, not because of unrelated errors.
- After changing any versioned contract snapshot or fixture, update that version's `manifest.sha256` to cover every file except the manifest itself. Check entries and digests from the repository root:

```bash
sha256sum -c contracts/call-engine/v1/manifest.sha256
sha256sum -c contracts/call-engine/v2/manifest.sha256
```

- These fixture directories and manifests are local, untracked snapshots in this working tree. Their presence or passing checksum does not prove engine publication, version pinning, deployment, or live interoperability.

## VERIFY
Run the backend consumer contract test from `backend/` in its configured test environment:

```bash
pytest tests/test_call_engine_v2_contract.py -v
```

This is local schema and consumer conformance only. Consult the project verification and certification docs before making claims about a deployed engine or provider behavior.
