# P0 staging deploy, smoke, and rollback runbook

Status: local candidate, not production-certified.

This runbook is for staging only. It does not certify production. Live Twilio
certification requires completed evidence in
`docs/certification/p0-live-certification-template.md`.

## Safety gates

- No live credentials in git, shell history, screenshots, or logs.
- `CALL_ENGINE_MODE=fake` is the default until the operator explicitly enables
  the HTTP engine path.
- Migrations must be forward compatible. Rollback must not drop raw inbox data.
- If any gate fails, leave `CALL_ENGINE_MODE=fake` or set it to `disabled`.
- The control-plane and call-engine databases are separate; never point both at
  the same schema.
- Keep one control-plane API process/replica: SSE and browser-media tickets are
  process-local. Configure the API and worker with the same `REDIS_URL` for
  event fanout. Redis pub/sub is transient and does not provide ticket sharing,
  replay, a durable outbox, or HA certification.

## Deploy order

1. Validate environment without starting services:
   `scripts/staging_validate.sh --env-file /path/to/staging.env --compose infrastructure/staging/docker-compose.yml --dry-run`
2. Run the read-only [membership duplicate preflight](membership-uniqueness-upgrade.md)
   and verify the backup/restore procedure, then apply database migration:
   `alembic upgrade head`
3. Deploy call engine N/N-1.
4. Deploy control-plane.
5. Deploy frontend.
6. Run fake smoke:
   `scripts/smoke_p0_staging.sh --base-url https://control-plane.staging.example --dry-run`
7. Compare the projected call with its raw inbox replay.
8. Switch `CALL_ENGINE_MODE=http` and restart the control-plane.
9. Enable OpenCall outbound only after its kill switch and live-approval gates
   are reviewed.

The validation helper is a preflight only. It delegates to the Python standard
library validator, renders the effective Compose environment with
`docker compose config --format json`, and rejects missing/duplicate keys,
placeholder values, short or empty rendered secrets, non-HTTPS public URLs and
malformed gate values. It does not source the env file, print secret values,
start containers, deploy services or certify provider/media behavior. The
repository's ordinary tests use a Docker executable stub for this validator;
run the command above with real Docker Compose in staging.

The smoke script's dry run describes the checks without sending requests. Its
non-dry-run mode probes health, readiness and unauthenticated-ingest rejection;
the broader checklist below still needs explicit evidence. It does not itself
place a fake call, replay events, exercise SSE tickets or certify media.

## Smoke checklist

- Fake outbound command creates a product call and engine call mapping.
- Ingest accepts signed service bearer events.
- Duplicate `event_id` is a no-op.
- Late ringing after completed does not regress terminal status.
- Transcript, tool log, and recording metadata are tenant-authorized.
- SSE ticket is short-lived, single-use, and tenant-scoped.
- Frontend image was built with mock data disabled; `VITE_*` is a build-time
  setting and is not injected as a runtime container environment variable.
- Frontend `/api/*` requests and SSE are proxied same-origin to the
  control-plane by its Nginx configuration.

## Live Twilio checklist

- Inbound call receives valid Twilio signature and reaches terminal status.
- Outbound call receives valid Twilio callbacks and reaches terminal status.
- AMD callback is persisted or explicitly marked unavailable.
- Recording callback produces durable metadata.
- Replayed/delayed callbacks do not duplicate final state.
- Temporary control-plane outage is recovered by retry/replay.

## Kill switch

1. Set OpenCall `EMERGENCY_KILL_SWITCH_ENABLED=true`.
2. Set `CALL_ENGINE_MODE=disabled` to fail closed, or `fake` for test traffic.
3. Restart the control-plane so the configured adapter changes atomically.
4. Roll the frontend back if its current reads are unsafe.
5. Preserve `call_engine_event_inbox`; do not run destructive downgrades.

## Incident procedure

1. Freeze feature flags and capture current values.
2. Capture trace IDs, `product_call_id`, `engine_call_id`, provider SID, and
   latest inbox sequence.
3. Disable command/UI paths using the kill switch.
4. Compare raw inbox with call projection.
5. Replay only after confirming idempotency and tenant match.
6. Record outcome in the certification template.

## Rollback rehearsal

Run in staging before production certification:

1. Start from fake mode with a known projected call.
2. Process one fake call to terminal state.
3. Enable the OpenCall emergency kill switch.
4. Switch the control-plane adapter to `disabled`.
5. Roll the frontend to its previous image.
6. Roll engine service from N to N-1.
7. Verify the raw inbox remains readable and replayable.

Expected result: user-facing reads return the previous safe projection, mutating
commands fail closed or use fake mode, and raw events remain intact.
