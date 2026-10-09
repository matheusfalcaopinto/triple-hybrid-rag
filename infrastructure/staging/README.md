# P0 staging topology

Status: code-complete, not production-certified.

This staging bundle describes the integrated P0 deployment order without live
credentials. It is intentionally safe to inspect and dry-run. Do not treat it as
production-certified until the live evidence template under
`docs/certification/p0-live-certification-template.md` is completed with real
Twilio inbound/outbound calls.

Deployment order:

1. Create the separate control-plane and call-engine databases.
2. Run each service's own Alembic migration job.
3. Deploy Coturn with a public UDP relay range, TLS certificate, and a dedicated
   REST-auth shared secret.
4. Deploy call engine N/N-1 with its emergency kill switch enabled. The engine
   requires `TURN_URLS`, `TURN_SHARED_SECRET`, `TURN_CREDENTIAL_TTL_SECONDS`,
   `TURN_USERNAME_SCOPE`, `WEBRTC_SERVER_ICE_REQUIRED=true`, and an HTTPS
   `CALL_ENGINE_PUBLIC_BASE_URL` before any server-side WebRTC peer can start.
5. Deploy control-plane with `CALL_ENGINE_MODE=fake`.
6. Deploy `control-plane-worker` from the same control-plane image so durable
   post-call jobs are processed outside the API process.
7. Deploy the frontend image built with mock data disabled (the default). Its
   Nginx proxy serves `/api/*` from the control-plane on the same origin. The
   control-plane trusts forwarded client IP headers only from that frontend
   proxy's fixed edge-network address; direct backend-port requests remain
   untrusted for `X-Forwarded-For`.
8. After fake/replay evidence, switch the control-plane to `http`.
9. Enable each provider/direction capability separately. Live outbound still
   requires the OpenCall approval switches and the campaign/WhatsApp gates.

Rollback order:

1. Set OpenCall `EMERGENCY_KILL_SWITCH_ENABLED=true`.
2. Set the control-plane `CALL_ENGINE_MODE=disabled` (or `fake` for test traffic).
3. Roll the frontend back to the last known-good image if its reads are faulty.
4. Roll engine back to N-1.
5. Preserve `call_engine_event_inbox` raw events for replay.

The engine and control-plane deliberately use different databases because both
own tables named `calls` with different schemas. No secret is embedded in this
directory. Use `.env.staging.example` as the allowed variable list; it is a
template and intentionally does not pass `scripts/staging_validate.sh` until all
placeholder values are replaced.

The pilot topology deliberately runs one API, one engine, and one campaign
worker replica. Multi-replica signaling, shared media-room coordination, and a
durable external broker remain backlog items; database leases still protect
campaign enrollments from duplicate dispatch.
