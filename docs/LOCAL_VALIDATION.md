# Local validation

Run these commands from the repository root with the existing development
environment. `--no-sync` uses the installed environment without changing the
lockfile or installing packages. Python test commands below block socket and DNS
access. They do not start services or exercise live model providers.

## Python quality

```bash
uv run --no-sync ruff check src dashboard scripts tests --exclude tests/fixtures/codebase_sample/python_app/src/sample_app/broken.py
uv run --no-sync ruff format --check src dashboard scripts tests --exclude tests/fixtures/codebase_sample/python_app/src/sample_app/broken.py
uv run --no-sync mypy src
```

These commands use the full lint profile configured in `pyproject.toml`. The one
explicit exclusion is deliberately invalid Python used to test parser failures;
repairing that fixture would remove the failure condition under test.

## Behavior and API contracts

```bash
uv run --no-sync python scripts/run_test_group.py --group all-safe --block-network
uv run --no-sync python scripts/run_test_group.py --group dashboard --block-network
uv run --no-sync python scripts/export_openapi.py --check
```

`all-safe` includes the deterministic unit and contract tests selected by the
runner. The dashboard backend lives outside pytest's default `tests` directory
and needs its separate command. Security, slow, live-provider, Docker, GPU and
browser tests are not covered by the safe profile; a passing safe run does not
establish production readiness or real model quality.

Chunking and ingestion tests that need an offline tokenizer explicitly opt into
`local_tiktoken_encoding` in `tests/conftest.py`. It uses the real tiktoken
encoder/decoder with a small byte vocabulary constructed in memory. This checks
the configured chunking behavior without downloading assets; it does not assert
production `cl100k_base` token counts. The fixture is restored after each test
and is not installed globally or used by production code. To verify independence
from a populated host cache, run the safe group with an empty cache directory:

```bash
TIKTOKEN_CACHE_DIR="$(mktemp -d /tmp/thr-tokenizer-test-XXXXXX)" uv run --no-sync python scripts/run_test_group.py --group all-safe --block-network
```

## Frontend

```bash
cd dashboard/frontend
npm run lint
npm run test
npm run build
```

Run these sequentially. Inspect the build's emitted chunk sizes and warnings as
well as its exit status. Vitest verifies component behavior in jsdom; it does not
replace browser or deployed-service testing.

## Packaged server and HTTPS

Build the frontend before creating the wheel. The wheel includes the API,
compiled frontend, versioned migrations and feature ledger. Installed
`thr-dashboard` runs a single API/UI server; `--serve` selects the same mode from
a checkout without starting Compose or npm.

```bash
thr-dashboard --serve --host 127.0.0.1 --port 8009
thr-dashboard --serve --ssl-certfile /absolute/path/cert.pem --ssl-keyfile /absolute/path/key.pem
uv run --no-sync pytest tests/test_packaged_dashboard.py tests/test_packaged_tls_live.py -q
```

The HTTPS test runs only when `THR_TLS_TEST_DATABASE_URL` selects a prepared
synthetic runtime database. It creates an ephemeral local certificate, starts
the real server, verifies its certificate and checks both the UI response and
unauthenticated API rejection. A passing TLS test does not prove model inference.

For a separate Vite development server, set `THR_DASHBOARD_API_URL` to the
backend HTTPS URL and `THR_DASHBOARD_PROXY_CA_FILE` to its trusted PEM certificate
bundle. Relative CA paths resolve from the frontend working directory. An
explicit CA enables backend certificate and hostname verification for `/api`,
`/v1` and `/htmx`; an unreadable, empty or invalid bundle, or an HTTP backend
target, fails configuration. Without this option the legacy development proxy
continues accepting self-signed backend certificates. Browser trust for the
frontend certificate is configured separately; this option only affects the
Vite-to-backend connection. The installed single-server dashboard does not use
this development proxy.

For checkout validation, confirm that `dashboard.backend.main.__file__` resolves
inside that checkout. External Python launch scripts can otherwise select a
previous wheel's dashboard from `site-packages`. The editable server resolves
the dashboard next to the library source; a process that already loaded a
different dashboard must be restarted. Keep installed-wheel proofs separate
from checkout proofs and record the tested code revision with each live result.

## Changedetection profiles and resumable polling

Provision credentials on the server through TOML or the corresponding JSON
environment variable `RAG_CHANGEDETECTION_PROFILES_SECRET`. Each profile belongs
to exactly one tenant. Runtime config APIs reject changes to this secret mapping.
For example, using synthetic credentials and a tenant already present locally:

```toml
rag_institutional_monitor_enabled = true

[rag_changedetection_profiles_secret.local_monitor]
tenant_id = "synthetic-tenant-a"
base_url = "http://127.0.0.1:5055"
api_key = "synthetic-only"
allow_private_endpoint = true
```

`allow_private_endpoint` permits only that server-configured host and port.
It is false by default and cannot be supplied in a polling request. A profile
for a different tenant is not listed or resolved. Public unauthenticated
changedetection instances can instead be selected with `base_url`, subject to
the web URL policy; do not send provider credentials in the request body.

With an authenticated session and the selected tenant header, submit
`POST /v1/web/monitoring/changedetection` with `profile_id`, `limit` and a UUID
`run_id`. The list and detail routes read persisted results; repeating a completed
request with the same UUID does not poll again. Retry a failed job with
`POST /v1/web/monitoring/changedetection/{run_id}/resume`. A changed tenant,
subject, request, profile target or runtime configuration cannot reuse the job.

```bash
uv run --no-sync pytest tests/test_web_monitoring_api.py -q --block-network
```

The separate opt-in `tests/test_web_monitoring_api_live.py` verifies PostgreSQL
durability with an injected HTTP response. It does not prove compatibility with
a running changedetection.io service; that integration needs its own live run.

## Durable model budgets

`rag_budget_enforcer_enabled` enables server-resolved, per-tenant session budgets.
The server derives an opaque budget session from the authenticated login session
and user. Clients cannot supply a budget identity or write usage counters.
`GET /v1/agents/budget/current` returns the current accounting state; reset uses
the existing admin-only endpoint and records an audit event.

Set `rag_budget_max_tokens_per_session` and/or
`rag_budget_max_cost_per_session`, with `rag_budget_llm_max_output_tokens` as the
generation output ceiling. A native Ollama endpoint on loopback has zero monetary
cost in this accounting contract. OpenAI-compatible local proxies still require
explicit model pricing when a cost limit is configured. Configure rates with
`rag_budget_model_pricing.<model>.prompt_per_1k` and `completion_per_1k`.

The runtime reserves a conservative input/output bound before inference and
finalizes with provider-reported token usage. Completed invocations retain a
private replay artifact. Repeating the same logical invocation can return that
artifact without another provider call. If the provider may have completed but
the database did not capture its result, the reservation remains pending and
blocks automatic reexecution. This uncertain external-effect window requires
reconciliation; it is not evidence of exactly-once model inference.

The general session CRUD API rejects budget sessions and reserved metadata.
Budget readback never returns provider response text from replay artifacts.

## Change hygiene

For a frontend served on another origin, configure
`RAG_DASHBOARD_ALLOWED_ORIGINS` as a JSON array of exact HTTP(S) origins and
restart the backend. For example, local validation on port 5183 uses
`["https://127.0.0.1:5183"]`. The defaults cover localhost and loopback on
ports 5173 and 8009. Credentialed CORS never uses a wildcard. Deploy the frontend
and backend with compatible cookie schemes, or use the Vite proxy for local
development; CORS does not override browser cookie policies.

```bash
git diff --check
uv lock --check --offline
```

Review dependency manifests, lockfiles and database schema separately from
behavior-only changes. Keep existing staged work and generated-artifact cleanup
intact while reviewing new corrections.
