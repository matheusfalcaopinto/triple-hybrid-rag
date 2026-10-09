# Control-Plane Backend

FastAPI control plane for the voice-agent product surface: tenants, users, agents,
runtime records, calls projection, campaigns, leads, reports, API keys,
operator handoff, simulations, SSE, and the internal CRM/tool gateway used by
OpenCall.

This backend is not the call-engine. Provider call placement, provider webhooks,
media handling, recordings, and the Pipecat runtime are owned by OpenCall through
the versioned call-engine contract. The old `/api/v1/rag` surface was
intentionally removed; this repository currently exposes textual knowledge lookup
through the CRM/tool gateway, not vector RAG.

Current source-readiness is tracked in
[`docs/certification/p1-readiness-matrix.md`](../docs/certification/p1-readiness-matrix.md).
Items left outside the selected launch scope are tracked in
[`docs/remaining-backlog.md`](../docs/remaining-backlog.md).

## Current Product Scope

- **Tenants and users**: establishments, memberships, roles, login/logout, `/me`,
  profile updates, tenant-scoped membership-role changes and invitation records.
  New-user invitations return `pending`; email delivery/acceptance is not present.
- **Agents**: establishment-scoped agent CRUD, versions, publish/rollback, and
  deployment metadata.
- **Runtime records**: Docker-backed runtime lifecycle controls and readiness
  polling for managed containers.
- **Calls projection**: call list/detail, active calls, transcripts, recording
  metadata/proxy routes, tool logs, outbound reservation/delegation, and ingest
  replay.
- **Campaigns and leads**: lead CRUD/import and a launch-gated campaign dialer
  worker.
- **Operator handoff**: queue/claim/decline/cancel, browser signaling/media
  tickets, TURN credential support, and fallback worker state.
- **WhatsApp calling permissions**: system routes for permission request/grant,
  lookup, and revoke. This is not a general WhatsApp messaging adapter.
- **Simulations**: text turns and browser voice-signaling ticket routes for
  candidate simulation flows.
- **Internal CRM/tool gateway**: bearer-protected runtime tool execution with
  tenant binding, kill switches, audit, idempotency, and CRM adapter boundaries.
- **Reports and observability**: dashboard KPIs, operational reports/CSV, metrics,
  readiness checks, and SSE status.

## Explicitly Unavailable or Not Certified

The API may expose routes or schemas for these flows, but source currently marks
them unavailable or candidate-only:

- Password reset email/token flow raises `auth.password_reset` capability
  unavailable.
- Email, calendar, outbound WhatsApp messaging, and external MCP integration
  connection flows raise capability-unavailable responses.
- Live provider operation is not claimed by this backend. Candidate call,
  WhatsApp calling, handoff, campaign, simulation, and CRM/tool flows still need
  staging/live certification before production use.
- Textual knowledge lookup is a PostgREST/CRM lookup path; no future RAG,
  reranking, or vector ingestion behavior is documented here.
- Multi-instance high availability, durable ticket storage, outbox/DR, and
  broader scale hardening remain backlog items.

See `/api/v1/capabilities` for the runtime capability registry returned by the
current backend.

## Architecture Boundary

| Area | Control plane in this repo | OpenCall / call-engine |
| --- | --- | --- |
| Product data | Tenants, users, agents, leads, campaigns, reports, API keys, CRM bindings | No product ownership |
| Call lifecycle | Stores projected call state and artifacts from contract events | Owns provider lifecycle, media, runtime execution, and event emission |
| Provider actions | Reserves/delegates outbound work, validates permissions, exposes control APIs | Places provider calls, handles webhooks/media, records artifacts |
| Runtime tools | Authenticated `/api/v1/internal/tools/execute` gateway with tenant checks | Calls the gateway from the live runtime tool provider |
| Readiness | DB, Alembic head, event broker, and call-engine readiness checks | Owns provider/runtime/media readiness |

The control plane should be treated as the product/API authority. The call-engine
should be treated as the runtime/provider authority.

## Runtime Topology

### Governed legacy Docker runtimes

Only platform superusers may provision a runtime; the POST body is `{}`.
`RUNTIME_IMAGE` and `RUNTIME_ENVIRONMENT` (a JSON object of environment variables)
are deployment-owned. Use an immutable image digest for a release and provision
provider secrets through the deployment secret store. Environment values are not
stored in runtime rows or returned by the API. Case-insensitive identity, port and
service-token overrides are rejected before Docker access.

Active control, health polling and legacy inbound routing require the configured
image, canonical establishment-derived container name and URL, a host port in the configured pool,
and no legacy caller environment. Unsafe records return a policy-review conflict;
the worker marks active unsafe rows unready/error without polling them. This is
quarantine from use, not automatic container termination. Authorized operators
may still stop a canonically named old container for containment. Arbitrary
container names are never accepted for stop. Platform operators must review and
recreate old runtimes; clearing their stored environment is not a migration.
Changing the configured image also requires reviewing older runtime revisions.
Demo seed runtime records are inventory fixtures, not governed running containers.

The legacy manager currently uses loopback host-port URLs. This convention must
be qualified for the actual API/worker network topology before enabling managed
runtimes inside containers; this policy guard does not establish connectivity or
validate Docker-side modifications outside the control-plane provisioning path.
Drain/resume update product state only after affirmative runtime acknowledgement.

### API, worker and event delivery

- `api` runs `uvicorn control_plane.app:app` and applies Alembic migrations at
  container start in `backend/docker-compose.yml`.
- `worker` is a separate optional service (`--profile with-worker`) running
  `python -m control_plane.workers.worker`.
- Worker loops process runtime health, post-call artifact jobs, campaign dialing,
  and handoff fallbacks.
- `redis` is used by the event broker for cross-process pub/sub when
  `REDIS_URL` is configured. It also backs shared API-key and login rate
  limits, which fail closed without Redis outside development. It is not generic
  caching.
- Login source-IP limits use the ASGI peer address and do not parse arbitrary
  `X-Forwarded-For` headers. Deployments behind trusted reverse proxies must
  configure proxy handling at the server/edge layer; otherwise NATed clients
  share the same source quota. The staging compose trusts forwarded headers only
  from the frontend nginx container's fixed edge-network IP; direct requests to
  the backend port still use the socket peer address and cannot spoof
  `X-Forwarded-For`.
- SSE, handoff media, and simulation voice tickets are short-lived, one-time,
  in-memory stores. The current ticket stores are suitable for a single API
  process; multi-worker/API deployments need shared ticket storage or sticky
  topology before certification.
- SSE tickets retain the issuing access token's expiration; ticket admission is
  capped at 30 seconds and does not renew authentication. Streams recheck the
  active user and tenant membership at admission, before each event, and every
  15 seconds while idle. Checks use fresh short database sessions with a 5-second
  timeout. Revoked/expired access or unavailable authorization closes the stream;
  the browser must obtain a new ticket through authenticated HTTP. This does not
  add a shared ticket store or durable event replay.

## Quick Start

### Prerequisites

- Python 3.11+
- PostgreSQL-compatible database
- Docker socket access if runtime container management is enabled
- Redis when API and worker/event consumers run as separate processes

### Installation

```bash
cd backend
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
cp .env.example .env
alembic upgrade head
uvicorn control_plane.app:app --reload --port 8000
```

For the compose topology:

```bash
cd backend
docker compose up api
docker compose --profile with-worker up
```

## Project Structure

```text
backend/
├── src/control_plane/
│   ├── app.py              # FastAPI app factory, readiness, router registration
│   ├── api/routers/        # Versioned API route handlers
│   ├── auth/               # JWT, membership, role, service-token dependencies
│   ├── db/                 # Async SQLAlchemy session and ORM models
│   ├── events/             # SSE, pub/sub broker, one-time ticket stores
│   ├── migrations/         # Package-local Alembic revisions
│   ├── observability/      # Metrics helpers
│   ├── schemas/            # Pydantic v2 request/response schemas
│   ├── services/           # Business logic, call-engine adapter, gateways
│   └── workers/            # Background worker entry point
├── tests/                  # Backend pytest suite
├── alembic.ini
├── docker-compose.yml
└── pyproject.toml
```

## API Routes

All API routes below are registered under `/api/v1` in
`src/control_plane/app.py`.

| Route family | Current purpose |
| --- | --- |
| `/auth/*` | Login, logout, `/me`; password reset routes return capability-unavailable. |
| `/users/{id}` | Global profile update; tenant roles are not accepted in this request. |
| `/establishments/{id}/users` | Tenant user list and add/invitation record creation. New-user invitations are pending, not emailed. |
| `/establishments/{id}/users/{user_id}` | Tenant-scoped role update with administrator authorization and last-admin protection. |
| `/api-keys/*` | Hashed product API keys with create/read/update/delete/revoke/rotate. |
| `/establishments/*` | Establishment CRUD and telephony policy. |
| `/agents/*` | Agent CRUD, version list/create/publish/rollback/deployment metadata. |
| `/runtimes/*` | Runtime list/create and start/stop/restart/drain/resume/status. |
| `/calls/*` | Calls, active calls, artifacts, outbound reservation, handoff, and WhatsApp permission routes. |
| `/leads/*` | Lead list/create/update/import. |
| `/campaigns/*` | Campaign list/create/detail/start/pause/resume/cancel. |
| `/agents/{id}/simulations` and `/simulations/*` | Keyed simulation creation, text turns, durable readback/history, voice tickets, and voice signaling. |
| `/capabilities` | Candidate/unavailable/production capability registry. |
| `/dashboard/kpis` | Dashboard KPI response. |
| `/dashboard/call-volume` | Tenant-scoped 24h/7d/30d volume, zero-filled UTC hour/day buckets including the current bucket. |
| `/reports/*` | Agent performance, calls, operational report, and calls CSV export. |
| `/external/*` | Service-token protected external calls/report surfaces. |
| `/integrations/*` and `/establishments/{id}/integrations` | Integration type listing and connection metadata; provider connection for email/calendar/WhatsApp/MCP is unavailable. |
| `/webhooks/twilio/*` | Legacy Twilio webhook routes guarded by configuration; OpenCall owns normal provider callbacks. |
| `/ingest/*` | Call-engine event ingest and replay. |
| `/internal/tools/execute` | Service-token protected runtime CRM/tool execution gateway. |
| `/events/*` | SSE ticket issue, stream, and status routes. |

Reporting windows are explicit: KPI, agent, calls, operational and CSV reports
use the rolling interval from `now - days` through one captured `now`, excluding
future-started calls. `/reports/calls` zero-fills every UTC date intersecting that
interval, so first/current days may be partial and `by_day` may contain `days + 1`
entries. The dashboard chart instead returns exactly 24 hourly or 7/30 daily UTC
calendar buckets, including the current bucket. Do not silently interchange these
contracts.

### Text simulation recovery contract

Creation requires a UUIDv4 `client_request_key`; text turns require a UUIDv4
`client_turn_key`. Store the opaque key before sending its POST. The server pins
the published agent version and reserves the operation before tool or engine
effects. Reusing a key with the same normalized request returns the original
operation; a changed request conflicts with 409. Do not substitute a new key
after a lost response.

Use authenticated GET readback when a POST result is unknown:

- create: `/agents/{agent_id}/simulation-requests/{client_request_key}`;
- turn: `/simulations/{simulation_id}/turn-requests/{client_turn_key}`;
- history: `/agents/{agent_id}/simulations/{simulation_id}/turns`, with a
  simulation-scoped cursor and `limit` between 1 and 100.

These paths use the `/api/v1` prefix. Responses also provide `status_url` and
`history_url`. New terminal POST results return 201, terminal replays 200, pending
POSTs 202, and successful GETs 200. HTTP success alone is not execution success:
inspect `operation_status`, `can_submit` and `error_code`. GET404 after a lost
response does not authorize automatic resend.

Pending operations retain their original owner and fixed 300-second
`deadline_at`; reads can mark expired work `uncertain_expired`, without takeover
or redispatch. An ambiguous result remains uncertain and blocks more work in
that simulation. A 503 with `simulation_finalization_uncertain` retains opaque
operation identity for later GET recovery; it is not permission to retry an
effect. Readback reconstructs redacted tool audit outcomes without executing
tools. Current user/tenant authorization still applies when effects are disabled.

This is durable control-plane text history, not engine conversation replay,
provider certification, or a fake-mode sandbox guarantee. Once voice is admitted,
start an explicit new simulation for further text. Legacy history is read-only.
The additive durability migration refuses downgrade when dropping its columns
would destroy recovery state. See the
[execution evidence](../docs/certification/simulator-durability-2026-09-07.md)
for current passing gates and remaining acceptance work.

Health and operational endpoints outside `/api/v1`:

| Endpoint | Description |
| --- | --- |
| `/healthz` | Liveness probe. |
| `/readyz` | Readiness probe covering configuration, DB connectivity, Alembic head, event broker, and call-engine readiness. |
| `/info` | Application name/version. |
| `/health` | Simple health check. |
| `/metrics` | Prometheus text exposition, protected by service bearer auth. |

## Configuration Notes

See `.env.example` for the current variable list.

Important gates:

- `APP_ENV=production` enforces non-default secrets, explicit CORS origins,
  service bearer tokens, HTTP call-engine mode, non-fake post-call mode, and
  disabled legacy Twilio webhooks.
- `CALL_ENGINE_MODE` controls fake/http/disabled call-engine behavior.
- `POST_CALL_MODE` controls disabled/fake/OpenAI post-call artifact generation.
- `TOOL_GATEWAY_SERVICE_TOKEN`, `CRM_TOOLS_READ_ENABLED`, and
  `CRM_TOOLS_WRITE_ENABLED` gate runtime CRM tools.
- `OPERATOR_HANDOFF_ENABLED`, `TURN_URLS`, and `TURN_SHARED_SECRET` gate browser
  handoff media support.
- `WHATSAPP_PERMISSION_REQUESTS_ENABLED` gates system WhatsApp calling permission
  request creation.
- `CAMPAIGN_DIALER_ENABLED` and `CAMPAIGN_LIVE_APPROVED` must both be true before
  the campaign dialer performs live dispatch; allowlists further restrict scope.

## Development and Verification

```bash
cd backend
pytest
pytest tests/test_auth.py -v
ruff check .
mypy src
```

Repository-level launch verification is documented in
[`docs/development/PROJECT_VERIFICATION.md`](../docs/development/PROJECT_VERIFICATION.md).

## Technology Stack

- FastAPI async application
- SQLAlchemy 2.x async ORM
- Alembic migrations
- Pydantic v2 / pydantic-settings
- JWT auth via `python-jose`
- Password hashing with `passlib`/bcrypt
- Redis pub/sub for shared event broker mode
- pytest / pytest-asyncio, ruff, mypy

## License

MIT
