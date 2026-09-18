# Web Server Implementation Ledger

This ledger inventories every first-party fake, mock, scaffold, placeholder, legacy shim, and docs gap discovered during Task 1. It is read-only documentation for later implementation waves; it does not change runtime behavior.

## Source contract

- Plan source: `.sisyphus/plans/web-server-real-implementation.md:45-88,274-312`
- Canonical API reference: `docs/api-reference.md:1-39,61-91,111-168`
- Dashboard posture: `dashboard/README.md:3-16,55-66`
- Repo posture: `README.md:5-18,39-63`

## Research findings matrix

### Backend findings

- `dashboard/backend/main.py:432-433` — in-memory ingestion jobs.
- `dashboard/backend/main.py:642-645` — snippet-as-answer synthesis placeholder.
- `dashboard/backend/main.py:1028-1102` — readiness without connection, safe endpoint checks, and redacted secrets.
- `dashboard/backend/main.py:1353-1363` — hardcoded eval gates / `not_configured` samples.
- `dashboard/backend/main.py:1764-1829` — direct `.env` mutation from web requests.
- `dashboard/backend/main.py:1982-2068` — unreachable legacy ingestion branch after canonical ingestion path.
- `src/triple_hybrid_rag/ingestion/service.py:191` — stage stubs in ingestion service.
- `src/triple_hybrid_rag/provenance.py:456` — in-memory provenance default.
- `src/triple_hybrid_rag/provenance.py:521` — synthetic evidence spans.
- `src/triple_hybrid_rag/ingestion/ocr.py:917` — OCR placeholder text fallback.
- `src/triple_hybrid_rag/core/entity_extractor.py:156` — heuristic fallback entity extraction.
- `src/triple_hybrid_rag/retrieval/service.py:404` — silent graph failure.
- `src/triple_hybrid_rag/retrieval/service.py:729` — synthetic citation fallback.
- `src/triple_hybrid_rag/retrieval/service.py:745` — `evidence_ready` overclaim without true verification.

### Provider findings

- `src/triple_hybrid_rag/providers.py:65` / `src/triple_hybrid_rag/providers.py:1565` — config fallback to fake.
- `src/triple_hybrid_rag/providers.py:313-756` — fake provider classes.
- `src/triple_hybrid_rag/providers.py:1029,1059,1083,1111,1156` — scaffold registrations.
- `src/triple_hybrid_rag/providers.py:1179` — default fake registration.

### Frontend findings

- `dashboard/frontend/src/components/QueryInterface.tsx:2` — legacy `/api/retrieve` usage.
- `dashboard/frontend/src/components/GraphViewer.tsx:1272` — legacy graph route usage.
- `dashboard/frontend/src/components/GraphViewer.tsx:1282` — legacy graph route usage.
- `dashboard/frontend/src/components/RagStudio.tsx:76` — ignored `search_results`.
- `dashboard/frontend/src/components/RagStudio.tsx:172` — raw JSON evidence.
- `dashboard/frontend/src/components/RagStudio.tsx:188` — raw JSON graph paths.
- `dashboard/frontend/src/components/RagStudio.tsx:84,70` — hardcoded feedback targets/outcomes.
- `dashboard/frontend/src/components/RagStudio.tsx:225` — shallow trace detail.
- `dashboard/frontend/src/components/ProviderConfig.tsx:51,111,152,177` — shallow/unsafe config surface.
- `dashboard/frontend/src/components/DatabaseBrowser.tsx:680` — detail placement after the table.
- `dashboard/frontend/src/components/DatabaseBrowser.tsx:652` — unauthenticated `window.open` download.
- `dashboard/frontend/src/components/FileUpload.tsx:383` — standby styling regression.
- `dashboard/frontend/e2e/task34-dashboard-qa.spec.ts:145` — mocked E2E routes for `/api/*` and `/v1/*`.

### Adjacent surfaces

- Obsidian: `.md` maps to generic text in `src/triple_hybrid_rag/ingestion/loaders.py:73`, raw UTF-8 in `_load_txt()` at `:361`, recursive directory ingestion in `src/triple_hybrid_rag/cli.py:47,60`, `.md` upload in `dashboard/backend/main.py:2670`, markdown structure parsing in `src/triple_hybrid_rag/ingestion/semantic_chunker.py:123` and `src/triple_hybrid_rag/core/chunker.py:324`, graph/document/chunk metadata in `database/schema.sql:33,66,93,151,179,207`, graph APIs in `dashboard/backend/main.py:1189,3451,3543`, and no native vault/backlink/frontmatter implementation.
- MCP: no first-party MCP dependency in `src/` or `pyproject.toml`, while canonical `/v1` routes already expose documents/query/graphs/providers/evals/traces/feedback in `dashboard/backend/main.py:1106,1125,1189,1201,1353,1366,1392`.
- Canonical route inventory includes `/v1/documents`, `/v1/query`, `/v1/graphs`,
  `/v1/providers`, `/v1/providers/config`, `/v1/providers/readiness`,
  `/v1/evals`, `/v1/traces`, `/v1/traces/{trace_id}`, and `/v1/feedback`.
  These are contract routes, not proof that optional providers are live.
- Review Queue: `CandidateFactStatus` in `src/triple_hybrid_rag/graph/fact_promotion.py:17`, `rag_candidate_facts` schema in `database/schema.sql:561`, tests in `tests/test_graph_fact_promotion.py:69`; dashboard review queue API (`/v1/review/queue`, `/v1/review/decide`) was implemented in Task 5 — status updated from absent to implemented-gated.
- Claim-Level Provenance: `EvidenceLink` source spans in `src/triple_hybrid_rag/contracts.py:311`, `Citation` in `:370`, `ProvenanceRepository` in `src/triple_hybrid_rag/provenance.py:86`, durable provenance tables in `database/schema.sql:531,561,631`, and no first-class claims contract.
- Wiki / Index Export: only OpenAPI export (`scripts/export_openapi.py`) and graph PNG export (`dashboard/frontend/src/components/GraphViewer.tsx:1395-1403`) exist; no deterministic Markdown/JSON wiki export.
- Dashboard UX: page switch in `dashboard/frontend/src/App.tsx:35`, static nav in `dashboard/frontend/src/components/Sidebar.tsx:10`, RAG Studio shell at `:108`, raw evidence JSON at `:172`, raw graph path JSON at `:187`, and trace list at `:224`.
- Code-Aware Ingestion: no tree-sitter/AST dependency in `pyproject.toml` or `src/`, and CLI scanning remains document-extension oriented.
- Governance CLI: only `ingest` and `retrieve` in `src/triple_hybrid_rag/cli.py:43,93`.
- Contradiction / Supersession: temporal memory conflict markers in `src/triple_hybrid_rag/memory.py`, graph promotion conflict handling in `src/triple_hybrid_rag/graph/fact_promotion.py`, and no claim-chain schema/API.

## Classification labels

The ledger uses exactly these labels for testability:

- `runtime fake`
- `test fake`
- `placeholder backend`
- `placeholder frontend`
- `scaffold provider`
- `documentation drift`
- `intentional compatibility shim`

## runtime fake

| Area | Anchors | Notes |
|------|---------|-------|
| Backend jobs and answer synthesis | `dashboard/backend/main.py:432-433,642-645,943-949,1353-1363,1764-1829,1982-2068` | In-memory ingestion jobs, snippet-as-answer behavior, fake provider fallback, hardcoded eval gates, `.env` mutation from requests, and the dead legacy ingestion tail are runtime fakes/placeholder control flow. |
| Ingestion service staging | `src/triple_hybrid_rag/ingestion/service.py:191` | Stage stubs remain in the ingestion service. |
| Provenance defaults | `src/triple_hybrid_rag/provenance.py:456,521` | In-memory provenance defaults and synthetic evidence spans still exist. |
| Retrieval overclaims | `src/triple_hybrid_rag/retrieval/service.py:404,729,745` | Graph failures are silent, citations can be synthetic, and `evidence_ready` can overclaim verification. |
| OCR fallback | `src/triple_hybrid_rag/ingestion/ocr.py:917` | OCR fallback can return placeholder text. |
| Entity extraction fallback | `src/triple_hybrid_rag/core/entity_extractor.py:156` | Heuristic fallback extraction remains a runtime placeholder. |
| Provider registry | `src/triple_hybrid_rag/providers.py:65,1565,313-756,1029,1059,1083,1111,1156,1179` | The default provider registry still falls back to fake and registers fake/scaffold implementations. |
| Legacy compatibility adapter | `dashboard/backend/main.py:2821-2849` | `/api/retrieve` is a compatibility wrapper that forwards to canonical `/v1/query`. |

## test fake

| Area | Anchors | Notes |
|------|---------|-------|
| Contract fake providers | `tests/contracts/fake_providers.py:1-260`, `tests/contracts/test_fake_providers.py:61-243` | No-network guards, lifecycle counters, and deterministic provider outputs are test-only and should remain isolated. |
| Backend API tests | `dashboard/backend/tests/test_api_contracts.py:32-120`, `dashboard/backend/tests/test_tenant_policy_api.py:37-120`, `dashboard/backend/tests/test_dashboard_uses_canonical_services.py:32-220` | Optional dependency stubs and fake pools/services keep tests hermetic. |
| Frontend tests | `dashboard/frontend/src/components/RagStudio.test.tsx:63-123`, `dashboard/frontend/src/components/ProviderConfig.test.tsx:74-123` | Fetch mocks are deliberate test fakes for v1 contract assertions. |
| Mocked Playwright QA | `dashboard/frontend/e2e/task34-dashboard-qa.spec.ts:145-404` | The QA spec uses a route fake for `/api/*` and `/v1/*`; this is explicitly test-only. |

## placeholder backend

| Area | Anchors | Notes |
|------|---------|-------|
| Retrieval answer path | `dashboard/backend/main.py:642-645,1172-1179` | Current answer text is derived from the top result instead of full generated synthesis. |
| Eval gates | `dashboard/backend/main.py:1353-1363` | Evals are hardcoded `not_configured` samples rather than persisted gate state. |
| OCR fallback | `src/triple_hybrid_rag/ingestion/ocr.py:643-648,917-920` | Missing OCR endpoint returns local fallback or placeholder text. |
| Provenance / citations / evidence synthesis | `dashboard/backend/main.py:650-666,1164-1179` | Graph paths and answer evidence still include synthetic fallback paths when explicit metadata is absent. |
| Document lifecycle fakes | `src/triple_hybrid_rag/data_lifecycle.py:81-253` | In-memory lifecycle stores back deletion/reembed/feedback seams. |

## placeholder frontend

| Area | Anchors | Notes |
|------|---------|-------|
| RAG Studio raw inspectors | `dashboard/frontend/src/components/RagStudio.tsx:145-193,224-255` | Evidence and graph paths are still surfaced primarily as raw JSON. |
| Document browser download/details | `dashboard/frontend/src/components/DatabaseBrowser.tsx:640-681` | Download uses legacy window-open behavior and the detail card is rendered after the table instead of inline. |
| Query interface | `dashboard/frontend/src/components/QueryInterface.tsx:73-179` | Query results render in a minimal card stack without richer evidence/trace drilldown. |
| Provider panel | `dashboard/frontend/src/components/ProviderConfig.tsx:70-215` | Provider UI is shallow and only exposes readiness/config snapshots; no lifecycle controls are exposed. |
| File upload standby styling | `dashboard/frontend/src/components/FileUpload.tsx:383` | Upload zone still needs standby styling repair. |

## scaffold provider

| Area | Anchors | Notes |
|------|---------|-------|
| Lexical / BM25 | `src/triple_hybrid_rag/retrieval/stores.py:236-270` | BM25 is explicitly gated and still raises `NotImplementedError` for production use. |
| External vector stores | `src/triple_hybrid_rag/retrieval/stores.py:310-399` | Qdrant and Weaviate are SDK-lazy scaffolds requiring injected clients. |
| Memory backends | `src/triple_hybrid_rag/memory.py:401-530` | Graphiti and Mem0 are scaffold providers awaiting injected clients. |
| Object storage | `src/triple_hybrid_rag/object_storage.py:98-157` | S3-compatible storage is a thin scaffold around an injected client factory. |
| Graph backends | `src/triple_hybrid_rag/graph/backends.py:273-300` | Neo4j is scaffold-only until a client is injected. |
| Workflow backend | `src/triple_hybrid_rag/workflows.py:335-349` | Temporal adapter is scaffold-only and rejects use without a configured client. |
| Web search | `src/triple_hybrid_rag/web_search.py:149-389` | Brave and Exa are scaffold providers, while fake and SearXNG remain explicit providers. |

## documentation drift

| Area | Anchors | Notes |
|------|---------|-------|
| Obsidian | `src/triple_hybrid_rag/ingestion/loaders.py:73,361`, `src/triple_hybrid_rag/cli.py:47,60,93`, `dashboard/backend/main.py:2670`, `src/triple_hybrid_rag/ingestion/semantic_chunker.py:123`, `src/triple_hybrid_rag/core/chunker.py:324`, `database/schema.sql:33,66,93,151,179,207`, `dashboard/backend/main.py:1189,3451,3543` | No native Obsidian vault implementation, backlinking, or frontmatter-aware sync exists yet. |
| MCP | `src/` and `pyproject.toml` (no first-party MCP dependency), `dashboard/backend/main.py:1106-1392` | No MCP adapter surface exists; only canonical v1 backend routes are present. |
| Review Queue | `src/triple_hybrid_rag/graph/fact_promotion.py:17`, `database/schema.sql:561`, `tests/test_graph_fact_promotion.py:69`, `dashboard/backend/main.py` (queue routes now at `/v1/review/queue`, `/v1/review/decide`) | **RESOLVED (Task 5)**: Candidate-fact review workflow is now exposed as a product surface at `/v1/review/queue` (GET) and `/v1/review/decide` (POST). |
| Claim-Level Provenance | `src/triple_hybrid_rag/contracts.py:311,370`, `src/triple_hybrid_rag/provenance.py:86,337`, `database/schema.sql:531,561,631`, `tests/test_provenance_contracts.py:99` | Evidence/citation foundations exist, but claims and claim links do not. |
| Wiki / Index export | `scripts/export_openapi.py`, `dashboard/frontend/src/components/GraphViewer.tsx:1395-1403` | Only OpenAPI and PNG export are present; no deterministic Markdown/JSON wiki export exists. |
| Code-Aware Ingestion | `src/`, `pyproject.toml`, `src/triple_hybrid_rag/cli.py:43,93` | No AST/tree-sitter code ingestion pipeline exists. |
| Governance CLI | `src/triple_hybrid_rag/cli.py:43,93`, `tests/test_multi_tenancy.py` | Only ingest/retrieve exist; no governance command surface exists. |
| Contradiction / Supersession | `src/triple_hybrid_rag/memory.py:401-530`, `src/triple_hybrid_rag/graph/fact_promotion.py`, `database/schema.sql` | Adjacent primitives exist, but no claim-chain schema/API is present. |
| Dashboard UX | `dashboard/frontend/src/App.tsx:35`, `dashboard/frontend/src/components/Sidebar.tsx:10`, `dashboard/frontend/src/components/RagStudio.tsx:108,172,187,224` | Current UX is a workbench shell with several raw-data inspectors. |

## intentional compatibility shim

| Area | Anchors | Notes |
|------|---------|-------|
| Dashboard legacy routes | `dashboard/backend/main.py:459-571,1764-1829,2670-3684` | These `/api/*` routes are compatibility shims for the dashboard and should not become new-client contracts. |
| Frontend request layer | `dashboard/frontend/src/hooks/useApi.ts:444-695,774-879,990-1108` | The hook layer intentionally mixes `/api/*` legacy calls with canonical `/v1/*` calls while migration continues. |
| Docs compatibility posture | `docs/api-reference.md:1-3`, `docs/ARCHITECTURE.md:71-74`, `dashboard/README.md:57-66` | Documentation explicitly allows `/api/*` compatibility only where documented. |

## Canonical `/v1/*` contract

The canonical dashboard surface is `/v1/*`. All routes below are **implemented** (Tasks 3, 5, 7, 8, 10, 11, 12 complete):

- `POST /v1/query` — implemented (Task 3)
- `GET /v1/documents` — implemented (Task 12)
- `GET /v1/graphs` — implemented (Task 12)
- `GET /v1/history` — implemented (Task 3)
- `GET /v1/llm-profiles` — implemented (Task 3)
- `GET /v1/providers` — implemented (Task 3)
- `GET /v1/providers/config` — implemented (Task 3)
- `POST /v1/providers/readiness` — implemented (Task 3)
- `GET /v1/admin/models` — implemented-gated (Task 5)
- `GET /v1/review/queue` — implemented-gated (Task 5)
- `POST /v1/review/decide` — implemented-gated (Task 5)
- `POST /v1/analytics/{engine}` — implemented-gated (9 engines, Task 7)
- `POST /v1/pipelines/export` — implemented (Task 8)
- `POST /v1/wizard/deploy` — implemented (Task 10)
- `GET /v1/chat/stream` — implemented (Task 11)
- `GET /v1/evals` — implemented-gated (Task 12)
- `GET /v1/traces` — implemented (Task 12)
- `GET /v1/traces/{trace_id}` — implemented (Task 12)
- `POST /v1/feedback` — implemented (Task 12)
- `GET /htmx/search` — implemented (Task 12)

Contract notes:

- These routes are the stable integration surface for new clients.
- They must preserve tenant headers, redaction, and explainability metadata.
- Query responses must distinguish retrieval evidence, answer generation, and verification status.
- Routes marked `implemented-gated` require appropriate roles (e.g., `admin`) and may return degraded responses when external keys are absent.

## `/api/*` compatibility status

`/api/*` remains compatibility-only where documented. All routes below are **implemented** (legacy dashboard support):

- `GET /api/health` — implemented (Task 3)
- `POST /api/retrieve` — implemented (Task 3, forwards to `/v1/query`)
- `GET /api/database/stats` — implemented (Task 3)

- legacy tenant/config/info routes remain for dashboard support
- legacy ingest/retrieve/database/graph/metrics routes remain for dashboard support
- `/api/retrieve` is a compatibility adapter forwarding to canonical `/v1/query`, not a new contract
- any future client work should prefer `/v1/*`

## Resolved — previously scaffold or absent, now implemented

The following entries were documented as absent, scaffold, or not-yet-exposed in prior ledger versions and are now confirmed implemented (Tasks 3, 5, 7, 8, 10, 11, 12):

| Route / Surface | Prior Status | Current Status | Task |
|-----------------|-------------|----------------|------|
| `POST /v1/query` | absent (not registered) | implemented | Task 3 |
| `GET /v1/history` | absent | implemented | Task 3 |
| `GET /v1/llm-profiles` | absent | implemented | Task 3 |
| `GET /v1/providers` | absent | implemented | Task 3 |
| `GET /v1/providers/config` | absent | implemented | Task 3 |
| `POST /v1/providers/readiness` | absent | implemented | Task 3 |
| `GET /v1/admin/models` | absent | implemented-gated | Task 5 |
| `GET /v1/review/queue` | absent (no queue routes) | implemented-gated | Task 5 |
| `POST /v1/review/decide` | absent | implemented-gated | Task 5 |
| `POST /v1/analytics/{engine}` (9 engines) | absent | implemented-gated | Task 7 |
| `POST /v1/pipelines/export` | absent (console-only export) | implemented | Task 8 |
| `POST /v1/wizard/deploy` | absent (console-only deploy) | implemented | Task 10 |
| `GET /v1/chat/stream` | absent | implemented | Task 11 |
| `GET /htmx/search` | absent (mock hits) | implemented | Task 12 |
| `GET /api/health` | compatibility shim | implemented | Task 3 |
| `POST /api/retrieve` | compatibility adapter | implemented | Task 3 |
| `GET /api/database/stats` | compatibility shim | implemented | Task 3 |
| Frontend: history replay | no-op callback | implemented | Task 13 |
| Frontend: 204 empty response handling | JSON parse error | implemented | Task 13 |
| Frontend: canonical `/v1/*` URL routing | broken (sent to `/api/v1/*`) | implemented | Task 13 |

## Provider minimum implementation contract

A provider is only considered implemented when it has all of the following:

1. Config schema and selection fields in `RAGConfig`.
2. Explicit client creation or injected client construction.
3. Safe readiness evaluation that does not lie about operational use.
4. Real operations for the provider kind (embed, rerank, search, store, generate, etc.).
5. Tenant isolation and policy enforcement.
6. Honest error mapping and redaction.
7. Tests for happy path, failure path, and no-network/no-lifecycle constraints.

## Oracle review constraints

- Sequence contract honesty first, provider implementation second.
- Do not allow readiness to claim operational success without safe live checks.
- Persist jobs, provenance, and traces before UI drilldowns.
- Keep Obsidian read-only and idempotent.
- Keep MCP read-only and disabled by default.
- Keep review, claim, wiki export, governance, and contradiction features additive and auditable.

## Metis review constraints

- Canonical `/v1/*` first; `/api/*` only as compatibility where documented.
- PostgreSQL remains canonical persistence unless a provider-specific store is explicitly selected.
- No direct `.env` mutation from web requests.
- Every endpoint and provider needs both happy-path and failure-path coverage.
- Provider readiness must validate safety and redaction, not shape alone.
- Documentation must stay aligned with the current implementation and migration contracts.
