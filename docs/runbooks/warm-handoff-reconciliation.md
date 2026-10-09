# Warm handoff: unconfirmed or late bridge results

Applies to the control-plane browser-handoff claim route. Local database tests
use a delayed fake engine; they do not certify a live bridge or engine recovery.

## What is durable

The claim and operator reservation commit before the engine request. The request
keeps the existing product call, engine call, handoff, tenant, operator and trace
identities and historical engine idempotency key. Normal bridge success commits
before the browser media ticket is issued. A reservation commit failure sends no
engine command; a result commit failure issues no ticket.

A fresh claim conditionally reserves the operator without replacing another
handoff. Same-operator replay must still own the original handoff and busy
operator session before dispatch; it does not set a released/offline/newly-busy
operator back to the old work. After reservation, both new and replayed claims
run a fresh ownership/authority/call-lifecycle fence and commit that short
transaction before engine I/O. Failure at this pre-dispatch fence sends no engine
command and does not invent a bridge-reconciliation observation. A later change
is handled by the post-result fence and media admission checks; the database
transaction is never held across remote I/O.

After engine I/O, the result must match the original claimed handoff and its
operator assignment, claim time, lease owner/deadline and queue expiry. The
operator session must still be busy with that handoff. The parent call must retain
the original tenant/product/engine identity and have no terminal status, final
status or end timestamp. Handoff, operator and call rows are locked in that order
through outcome commit; current persisted operator authority is also checked.
A changed decision, ownership or ended call cannot be overwritten by a late
success or error. Queue expiry must still be in the future. Lease timestamp
equality is currently an ownership fingerprint, not a renewed lease or an
authorization for takeover after its deadline.

## `handoff_claim_lost` (HTTP 409)

The bridge request may already have been accepted. This response does **not** mean
the remote bridge was cancelled or never created. The control plane preserves
the newer product state and does not issue a media ticket for the lost claim.
It commits a `call.handoff.bridge.reconciliation_required` CallEvent containing
the original operation key, call/handoff/operator identities, outcome and trace.
An accepted result also records engine handoff/media IDs and engine expiry.
Each observed delivery has its own audit ID; it is not a new engine command.

1. Stop automatic retries for this outcome. Read the current call, handoff and
   operator state, preserving decline/cancel and any newer assignment.
2. An authorized operator with product database read access can inspect the
   `call_events` observation joined to `calls`, scoped to the known establishment,
   call and handoff. There is no dedicated bridge-reconciliation API or dashboard.
   Do not paste credentials, signaling URLs or customer details into public logs.
3. Correlate the recorded engine handoff/media IDs, original command key and trace
   with authorized engine readback/audit evidence. A missing response or missing
   observation does not establish remote non-commit; the audit commit itself can
   fail or the process can stop before recording it.
4. Preserve evidence and escalate an accepted orphan bridge for the engine's
   explicit recovery procedure. Do not clear product rows or change IDs to force
   another claim. Do not replay another operator's payload under the old key.

Generic call cancellation is not bridge-only compensation: it can end the
customer call. Declining an operator handoff must not silently perform that action.
This repository does not yet provide a qualified bridge-only teardown/reassignment
workflow. Same-operator retry after a lost result commit preserves the original
command, but is not permission to steal a newer operator assignment, replay a
different payload or treat an expired claim as available for another operator.

## Product media admission and signaling revocation

Ticket refresh and the concurrent already-bridged claim replay now share a media
ownership query. Only `bridging` and `connected` are media-reconnectable; queued
and claimed are not. The operator must still own the busy operator session for
that handoff, in the same tenant, and the parent call must have no terminal
status, final status or end timestamp. This does not widen queue/claim semantics.

Tickets bind both the operator user and operator-session ID to the media-session
ID. Both issuance and consumption check current persisted user activation and operator/admin
membership (or superuser access), handoff/media identity and the same ownership
predicate. A ticket is not continuing authority after reassignment, release,
disable, role removal, handoff expiry or parent-call termination.

The signaling proxy rechecks after the engine handshake, before forwarding each
message in either direction, and every second while idle. Each check uses a
fresh short transaction and a five-second authorization-read timeout; forwarding
tasks do not share a database session. Known revocation closes signaling with
4403; authorization-store/transport failure closes with 1011. Child forwarding
and watcher tasks are cancelled and awaited on exit. In-flight messages cannot
be recalled, and socket shutdown latency is separate from the check interval.

Decline/cancel only release an operator session that is still busy with that
exact handoff. They do not clear newer work or turn an offline operator available.

Tickets remain process-local: use one API process/replica. Another worker cannot
consume a ticket it did not issue, so cross-worker routing fails closed. Redis
event delivery does not share these tickets or make this media path HA-ready.

## Engine signaling destination

Both handoff and simulator signaling send the engine service bearer only to the
origin configured in `CALL_ENGINE_BASE_URL`. Relative paths resolve from the
configured base path using standard URL joining, including dot-segment
normalization. This is not a path-subtree restriction: same-origin absolute
paths are allowed too. Absolute HTTP/WS or HTTPS/WSS URLs must match that
origin's TLS mode, hostname and effective port; userinfo, fragments, control
characters and ambiguous network-relative URLs are rejected. A separate media
signaling host is not implicitly trusted by an engine response.

Supply the final WebSocket endpoint: **all HTTP redirects are rejected**, even
to the same origin. Configure the engine/proxy to return a relative or matching
absolute final URL instead of a 3xx response. Do not log a service bearer or
credential-bearing URL while diagnosing `1011` connection failure. HTTP simulator
signaling now emits its accepted event only after the engine handshake succeeds;
an invalid engine URL fails before that event rather than entering fake handling.

This boundary is verified with local loopback servers, not deployed DNS, TLS,
reverse proxies or provider media. The no-redirect adapter relies on the locked
websockets 15.0.1 redirect implementation; rerun the real redirect tests on a
dependency upgrade. See [origin verification](../certification/engine-signaling-origin-2026-09-07.md).

**This is product signaling revocation, not audio-bridge teardown.** An already
negotiated WebRTC/engine bridge still requires qualified engine-side revocation
and recovery. Do not infer stopped audio from a closed product signaling socket.

## Remaining recovery gates

- Qualified engine readback and bridge-only recovery; no blind cross-operator
  takeover or fabricated cancellation endpoint.
- End-to-end revocation of already-negotiated media and qualified bridge-only
  teardown; local ticket/signaling authorization does not establish either.
- Same-operator overlapping requests and expired-lease policy; the reservation
  guard does not establish one engine request in flight or automatic takeover.
- Producer handoff publish/fetch/replay continuity and historical identity.
- Durable recovery after process termination or observation commit failure.
- Actual browser media, TURN, provider behavior and operational qualification.

For callback CRM tasks, use [CRM write reconciliation](crm-write-reconciliation.md)
and its original per-attempt destination keys, not the warm-bridge operation key.

## Local regression gate

From `backend/`, with external credentials cleared and sufficient temporary space:

```bash
RUN_POSTGRES_MIGRATION_INTEGRATION=1 PYTHONPATH=src .venv/bin/python -m pytest \
  tests/test_handoff_claim_durability.py \
  tests/test_handoff_media_authorization.py \
  tests/test_handoff_and_whatsapp_permissions.py \
  tests/test_handoff_browser_contract.py -q
```

The durability matrix runs independent sessions against SQLite and newly created,
migrated PostgreSQL fixtures. Default backend runs skip its opt-in PostgreSQL half;
the integration verification target includes it explicitly. Tests must remove only
their own disposable containers and anonymous volumes, including setup failures.
