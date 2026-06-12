# Task 34 Mocked Dashboard Contract QA

- Frontend: Vite dev server from `npm run dev -- --host 127.0.0.1 --port 5173` via Playwright webServer.
- Backend: local Playwright route fake for `/api/*` and `/v1/*`; this is mocked contract coverage, not live backend evidence. No real provider endpoints, API keys, Postgres, or external network calls were used.
- Tenant: selected and verified `tenant_demo`; upload/query/feedback requests asserted `X-Tenant-ID: tenant_demo`.
- Happy path: uploaded `README.md`, observed mocked completed ingestion, ran `/v1/query`, inspected citation, evidence, rerank score, graph path, trace, and redacted feedback surfaces.
- Provider safety: submitted blocked endpoint `http://169.254.169.254/latest/meta-data`, received `unsafe_provider_endpoint`, asserted `connection_attempted: false`, asserted the target was not called, and verified secrets were redacted from UI/evidence logs.
- API requests captured: 65. Expected provider-safety console errors: 1. Unexpected console errors: 0. Page errors: 0.
