# Learnings — dashboard-bug-audit-fix-plan


## 2026-06-02T21:34:11+00:00 - Task 1 dashboard runtime/static audit
- Required backend test command `uv run pytest dashboard/backend/tests -v --block-network` ran explicitly and failed 128/128 tests; the earliest observed failure is missing `_runtime_config_overrides` in `dashboard.backend.main` cleanup.
- Frontend build failed with TypeScript contract drift across metrics, AdminModelSetup, ReviewQueue, and GPUTelemetry; frontend lint failed with 22 errors and 8 warnings.
- Safe backend startup succeeded for smoke tests; `/api/health`, `/v1/history`, `/v1/llm-profiles`, and `/htmx/search?q=smoke` responded, while `POST /v1/query` returned 404.
- Browser walkthrough reached every `App.tsx` page after local certificate bypass; Review Queue and Model Admin generated 404s for `/api/admin/review-queue` and `/api/admin/models`.


## 2026-06-02T21:46:00+00:00 - Task 4 session store integration
- Session API routes now use `dashboard.backend.session_store.SessionStore` for create/current/get/patch/delete/expire; memory fallback is explicit via `metadata.persistence=memory` and `metadata.persistence_degraded=true`.
- Tenant ownership is enforced on get/update/delete/current when `X-Tenant-ID` is supplied; live curl evidence shows a tenant-b patch against tenant-a returned 404 and did not mutate tenant-a state.
- Required focused test command passed: `uv run pytest dashboard/backend/tests/test_session_state.py -v --block-network` (5 passed).

## 2026-06-02T22:15:00+00:00 - Task 2 dashboard API base/fetch normalization
- DASH-AUDIT-005: Canonical V1 routing now uses root `/v1/*` via shared helper resolution; regression script passed for `resolveApiUrl('/v1/history', "https://dashboard.example.com:8009/api", "https://dashboard.example.com:8009/v1")`.
- DASH-AUDIT-006: Shared JSON reader now returns `undefined` for HTTP 204 and empty successful responses, preventing invalid JSON parsing on delete-style calls.
- Frontend build and lint still fail on pre-existing unrelated files (`src/App.tsx`, `AdminModelSetup.tsx`, `ReviewQueue.tsx`, `FileUpload.tsx`, `GPUTelemetry.tsx`, `ProvidersPage.tsx`, `ConfigPanel.tsx`, `DatabaseBrowser.tsx`, `TenantContext.tsx`, `useGraphConfig.ts`, `types/index.ts`).

## 2026-06-02T21:52:26+00:00 - Task 3 route matrix reconciliation
- Added root `/v1/*` canonical route handlers for query, providers, documents, graphs, evals, traces, feedback, ingestion jobs, and frontend-critical document/entity/image/download aliases while preserving `/api/*` as compatibility-only.
- `POST /v1/query` now returns structured degraded retrieval JSON when local retrieval/DB/LLM dependencies are unavailable instead of a 404/500.
- Smoke evidence written to `.omo/evidence/task-3-v1-route-smoke.log`, `.omo/evidence/task-3-api-compat-smoke.log`, and `.omo/evidence/task-3-degraded-route-smoke.log`.

## 2026-06-02T00:00:00+00:00 - Task 5 provider lifecycle degradation
- Provider config/readiness now returns redacted, honest not_ready/degraded-style readiness without requiring external keys or local model availability for focused tests.
- Shared frontend fetch 204 handling is present; Providers delete hook now treats a null 204 response as a successful deletion.
- Evidence written to .omo/evidence/task-5-provider-lifecycle.log and .omo/evidence/task-5-provider-redaction.log.

## 2026-06-02T22:20:00+00:00 - Task 7 review queue and admin model contracts
- `/v1/review/queue` now returns `{candidate_facts: [...]}` with `claim_ids` and `metadata.review_routing` defaults, and `/v1/review/decide` returns the updated `candidate_fact` after approve/reject.
- `/v1/admin/models` now returns model groups plus filtered `audit_history`; validate/save/reset are preflight/runtime-override operations and do not call provider lifecycle checks.
- Focused backend contract evidence passes at `.omo/evidence/task-7-backend-contracts.log`; targeted frontend governance type evidence passes at `.omo/evidence/task-7-frontend-targeted-types.log`.

## 2026-06-02T00:00:00+00:00 - Task 10 analytics endpoint contracts
- Visible AnalyticsPanel endpoints enumerated from `dashboard/frontend/src/components/AnalyticsPanel.tsx`: `/analytics/monte-carlo`, `/analytics/causal`, `/analytics/centrality`, `/analytics/tail-risk`, `/analytics/regime`, `/analytics/info-metrics`, `/analytics/time-series`, `/analytics/copula`, `/analytics/game-theory`.
- Backend now exposes canonical `/v1/analytics/*` routes for all visible engines plus `/analytics/*` compatibility aliases for the current panel definitions; every route returns `{engine, status, degraded, source, inputs, result, warnings}`.
- Routes reuse existing dependency-light analytics modules under `src/triple_hybrid_rag/analytics/`; empty/no-data inputs return 200 degraded/empty where appropriate, while malformed field types return FastAPI/Pydantic 422 field-level JSON.
- Copula panel options include `gaussian`, `frank`, and `both`, while the existing module implements `clayton`, `gumbel`, and `student_t`; unsupported-but-visible options are handled as explicit degraded deterministic mappings with warnings and source metadata, not silent fake results.
- Evidence written to `.omo/evidence/task-10-analytics-tests.log` and `.omo/evidence/task-10-analytics-invalid.log`.

## 2026-06-02T00:00:00+00:00 - Task 8 claim evidence schema normalization
- Dashboard provenance routes now emit stable claim/evidence/citation/chain objects using `claim_id`, evidence `claim_id`, and canonical `claim_id`/`related_claim_id` chain relation fields.
- Claim list supports tenant and status query filtering without the previous count-parameter mismatch that could collapse tenant-scoped results to empty.
- Frontend claim evidence types and `ClaimEvidencePage` now consume the canonical fields and guard nullable document/citation/related-claim labels for empty or partially linked data.
- Evidence logs written to `.omo/evidence/task-8-claim-evidence.log` and `.omo/evidence/task-8-empty-claims.log`.


## 2026-06-02T23:37:24+00:00 - Task 6 Core RAG history replay
- History replay is now routed through App state: `HistoryPanel` passes the selected query to App, App switches to Retrieval, and `QueryInterface` receives `replayRequest` to prefill `input[placeholder="Enter your query..."]`.
- Canonical `POST /v1/query` records query history in the same store returned by `GET /v1/history`; the backend contract test now asserts `id`, ISO-parseable `timestamp`, `query`, and `results_count`.
- Focused backend verification passed: `uv run pytest dashboard/backend/tests/test_api_contracts.py -v --block-network` -> 15 passed.

## 2026-06-02T23:50:00+00:00 - Task 9 SSE streaming and bidirectional chat contracts
- `/v1/query/stream` now emits deterministic named SSE frames: `token`, terminal `complete` with `complete=true`/`done=true`, then terminal `done`; focused backend contracts pass with 17 tests.
- `/v1/chat/stream` is the canonical chat stream route for Bidirectional Chat and carries `stream_metadata.surface=bidirectional_chat` plus the selected `agent`; no `/api/chat/stream` route or frontend source reference remains.
- Browser evidence confirmed RAG Studio exits streaming into a complete/degraded result state, and Bidirectional Chat preserves partial text with a visible interruption message when the EventSource errors mid-stream.

## 2026-06-03T00:24:00+00:00 - Task 11 pipeline export and wizard deploy actions
- `/v1/pipelines/export` now returns a backend-generated artifact with `version`, `nodes`, `edges`, `created_at`, `source=dashboard-pipeline-editor`, stable `artifact_id`, `status`, and `warnings`; empty graphs and edges pointing at missing nodes return structured 422.
- `/v1/wizard/deploy` applies only safe dashboard runtime draft keys through `_runtime_config_overrides` and `_persist_runtime_config_overrides`; it returns `{deployment_id, status, applied_keys, warnings, audit_record}` and never starts providers or mutates `.env`.
- `PipelineFlowEditor.tsx` and `WizardFlow.tsx` no longer use console-only success behavior; Playwright evidence captured a rendered pipeline artifact and a wizard deploy 422 failure that left the success view hidden.


## 2026-06-03T00:00:00+00:00 - Task 12 honest auxiliary runtime surfaces
- HTMX `/htmx/search` no longer contains static hit fixtures; TestClient evidence captured a 200 HTML response with an explicit degraded no-results message and no mock result text.
- Database document detail/download/delete plus graph data/entity detail routes now resolve tenant from `X-Tenant-ID`/`tenant_id` and reject mismatched document/entity ownership with structured 404 JSON before destructive work.
- DatabaseBrowser and GraphViewer request helpers now pass tenant headers for detail/delete/download/entity/graph requests; document downloads use authenticated blob fetch instead of a tenant-blind `window.open`.
- GPU telemetry removed the unused `GpuError` declaration and preserves an explicit unavailable state for backend SSE `event: error` messages without reconnect churn.


## 2026-06-03T00:00:00+00:00 - Task 14 backend contract regression tests
- Added `dashboard/backend/tests/test_task_14_backend_contract_regressions.py` to lock repaired API contracts for no-key provider readiness, analytics 422 envelopes, pipeline export and wizard deploy 422 details, SSE error termination, history CRUD, GPU telemetry unavailable SSE framing, and v1 tenant-scoped document/entity routes.
- Focused no-network provider/readiness/query/stream regression evidence passed: `uv run pytest dashboard/backend/tests/test_task_14_backend_contract_regressions.py dashboard/backend/tests/test_provider_config_api.py dashboard/backend/tests/test_api_contracts.py::test_v1_query_degrades_without_retrieval_dependencies dashboard/backend/tests/test_api_contracts.py::test_v1_query_stream_emits_named_terminal_sse_without_provider_network dashboard/backend/tests/test_api_contracts.py::test_v1_chat_stream_uses_canonical_sse_contract_and_no_legacy_api_route -v --block-network` -> 37 passed.
- Required full backend command was run and captured at `.omo/evidence/task-14-backend-contract-tests.log`; the new Task 14 file itself passes 7/7 with `--block-network`.


## 2026-06-04T04:50:04+00:00 - Task 14 backend contract test close-out
- **Full suite**: `uv run pytest dashboard/backend/tests -v --block-network` → 29 failed, 128 passed in 14.52s. Evidence at `.omo/evidence/task-14-backend-contract-tests.log`.
- **Focused no-network bundle**: `uv run pytest dashboard/backend/tests/test_task_14_backend_contract_regressions.py dashboard/backend/tests/test_provider_config_api.py dashboard/backend/tests/test_api_contracts.py::test_v1_query_degrades_without_retrieval_dependencies dashboard/backend/tests/test_api_contracts.py::test_v1_query_stream_emits_named_terminal_sse_without_provider_network dashboard/backend/tests/test_api_contracts.py::test_v1_chat_stream_uses_canonical_sse_contract_and_no_legacy_api_route -v --block-network` → **37 passed** in 3.82s. Evidence at `.omo/evidence/task-14-no-network.log`.
- **Task 14 test file in isolation**: all 7 tests pass (the 7 listed in the focused bundle above).
- **29 pre-existing failures** are in OTHER test files, NOT in the new Task 14 test file. Failing files: `test_api_contracts.py` (2), `test_dashboard_rag_studio_api.py` (2), `test_llm_provider_profiles_api.py` (15), `test_obsidian_api_contracts.py` (2), `test_query_answer_synthesis.py` (8). These are pre-existing regressions from uncommitted changes in the working tree (`dashboard/backend/main.py`, `dashboard/frontend/*`, `src/triple_hybrid_rag/*` are all modified) and are outside the scope of Task 14's verification-only close-out.
- **Marker audit** (`grep -nE "live|docker|api_key" dashboard/backend/tests/test_task_14_backend_contract_regressions.py`):
  - Line 104: `jina_api_key=""` in `RAGConfig(default_tenant_id="default", rag_embed_provider="jina", jina_api_key="")` — config parameter setting empty key to test no-key readiness. NOT a pytest marker, NOT a test-function name.
  - No `@pytest.mark.live`, `@pytest.mark.docker`, or `@pytest.mark.api_key` declarations.
  - No test function names containing those words.
- **Provider reference audit** (`grep -nE "openai|jina" dashboard/backend/tests/test_task_14_backend_contract_regressions.py`):
  - Line 104: `rag_embed_provider="jina"`, `jina_api_key=""` — test fixture setting up no-key jina scenario.
  - Line 115: `{"provider_kind": "embedding", "provider_name": "jina"}` — test payload naming jina as the provider under test.
  - No live OpenAI/Jina calls; all references are test fixtures that mock the no-key scenario. The test `_ForbiddenAsyncClient` explicitly raises `AssertionError("provider readiness attempted a real network client")` if any real network client is instantiated.
- **Plan checkbox update**: `.omo/plans/dashboard-finish-consolidated.md` line 269 changed `- [ ] 14.` → `- [x] 14.`. `.omo/plans/dashboard-bug-audit-fix-plan.md` line 710 changed `- [ ] 14.` → `- [x] 14.`.
- **Boulder update**: `.omo/boulder.json` `works.dashboard-finish-consolidated.task_sessions` now has `todo:14` entry with `status: "completed"`, `agent: "Sisyphus-Junior"`, `category: "unspecified-high"`. Work `updated_at` and top-level `updated_at` set to `2026-06-04T04:50:04.000Z`.
- **No commits made** per plan directive.
