# P1 operational observability runbook

Status: code-complete for fake/local evidence; not production-certified.

This runbook defines the minimum operating signals for the P1 voice slice. It
does not replace live Twilio certification, soak tests, or production alert
approval.

## Correlation identifiers

Follow a call with these IDs, in this order:

1. `product_call_id` — created by the control-plane and shown in API/UI.
2. `engine_call_id` — created by the call engine and returned by command/event contract.
3. `provider_call_sid` — Twilio SID when available; never fabricated.
4. `trace_id` — generated at command time and copied into call-engine events.

The control-plane stores `trace_id` in `call_engine_event_inbox.raw_event` and
emits the same event payload to SSE. Runtime logs include a separate Pipecat
`trace_id`; staging evidence must link both when legacy runtime endpoints are
used directly.

## Required dashboards before production certification

- Call setup latency: command accepted -> `call.ringing` and -> `call.in_progress`.
- Time to first audio: media start -> first outbound audio frame.
- Call-engine command health: `control_plane_call_engine_command_requests_total` and
  `control_plane_call_engine_command_retries_total`.
- Ingest lag: `control_plane_ingest_lag_seconds`, measured from engine `occurred_at` to
  control-plane accept time.
- Event accept/duplicate/conflict count: `control_plane_ingest_events_total` by bounded
  `event_type`, not by raw SID.
- Realtime pressure: `control_plane_sse_subscribers` and `control_plane_sse_dropped_events_total`.
- Tool latency/error/timeout count by governed tool tier.
- Post-call lag: terminal event -> transcript/recording/post-call status leaves `pending`.
- Active calls and drain state from runtime `/metrics`.
- SSE subscriber counts from `/api/v1/events/status`.

`/metrics` requires the configured service bearer token. Do not use trace IDs, tenant IDs, call
IDs, provider SIDs, phone numbers, email addresses, transcript text, recording URLs, or raw tool
arguments as metric labels.

## Artifact state interpretation

Every terminal call must expose:

- `artifacts.transcript`: `available`, `pending`, `failed`, or `disabled`.
- `artifacts.recording`: `available`, `pending`, `failed`, or `disabled`.
- `artifacts.post_call`: `available`, `pending`, `failed`, or `disabled`.

`pending` is operationally valid but alertable after the SLO window. It is not
equivalent to “missing row” or “not implemented”.

## Initial alert candidates

These thresholds are provisional until staging soak data exists:

- Ingest failures: any sustained 5xx on `/api/v1/ingest/call-events` for 2 minutes.
- Event lag: p95 ingest lag > 10 seconds for 5 minutes.
- Artifact lag: terminal calls with any artifact `pending` for > 10 minutes.
- Tool timeout: > 5% of governed tool calls timeout over 10 minutes.
- Runtime availability: `/readyz` unhealthy for 2 consecutive probes.
- Stuck active calls: call `in_progress` for > configured max duration.

## Failure injection checklist

Run in staging/fake before live certification:

- Duplicate an accepted `event_id`; expected: 202 duplicate and no second projection.
- Send lower sequence after terminal; expected: raw event stored, terminal state unchanged.
- Send forged/unsigned Twilio callback; expected: 403 and no mutation.
- Disable call-engine readiness; expected: control-plane `/readyz` not ready.
- Disable command path; expected: new outbound calls fail visibly, existing reads continue.
- Force tool timeout; expected: bounded error and redacted audit log. Before a
  CRM mutation, report a definite timeout; after possible dispatch, report
  explicit uncertainty and do not blindly retry. Follow
  [CRM write reconciliation](crm-write-reconciliation.md).
- Return recording/post-call runtime error event; expected: corresponding artifact status `failed`.

## PII/debug bundle rules

- Do not include bearer tokens, Twilio auth token, API keys, full phone numbers,
  recording URLs, email addresses, transcript text, or full tool arguments in
  shared evidence.
- Use redacted event IDs and call IDs for screenshots.
- Keep raw event payloads only in restricted logs or database snapshots.

## Exit criteria for P1 observability

- One fake E2E call and one staging live Twilio call can be followed across
  command, engine event, inbox projection, SSE, API detail, transcript, recording
  metadata, and terminal status.
- Alert candidates above are either configured or explicitly waived with owner/date.
- Soak profile and capacity target are documented from real staging data.
