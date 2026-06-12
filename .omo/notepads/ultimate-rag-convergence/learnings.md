# Learnings

## 2026-04-28 Task: session-start
- Plan read in full from `.sisyphus/plans/ultimate-rag-convergence.md`.
- Active work session uses current repository directly; no `worktree_path` is set in `.sisyphus/boulder.json`.
- Wave 1 tasks 1-6 are the current parallelizable foundation tasks, but task 3 depends on task 2 and task 6 depends on tasks 1, 2, and 5.


## 2026-04-28 16:58:14 UTC Task 1: capability decision ledger
- Created `docs/ARCHITECTURE_DECISION_LEDGER.md` as the convergence policy contract for fixed decisions, provider posture, compatibility, migration gates, and behavior-only Ouroboros reconstruction.
- Created `tests/test_architecture_decision_ledger.py` to snapshot required headings, user-decision triggers, no-copy policy, provider defaults, and migration evidence rules.
- Captured passing verification in `.sisyphus/evidence/task-1-decision-ledger.txt` and `.sisyphus/evidence/task-1-decision-ledger-policy.txt`.


## 2026-04-28 17:07:55 UTC Task 2: core domain contracts
- Added `src/triple_hybrid_rag/contracts.py` with implementation-free dataclasses/protocols for document receipts, page artifacts, chunk artifacts, embeddings, evidence links, citations, traces, provider capabilities, vector/lexical/graph/memory stores, and policy checks.
- Added `tests/contracts/test_core_contracts.py` plus evidence captures in `.sisyphus/evidence/task-2-contract-roundtrip.txt` and `.sisyphus/evidence/task-2-embedding-contract.txt`; contract tests pass with SDK-free fakes.
- Verification caveats: `uv run mypy src/` fails before checking code because the `mypy` executable is missing in the current uv environment; broad `uv run ruff check src/ tests/contracts/` still reports pre-existing violations in existing files such as `src/triple_hybrid_rag/retrieval/splade.py` and `src/triple_hybrid_rag/types.py`, while scoped lint for modified files passes.


## 2026-04-28 17:14:53 UTC Task 2: verification failure fix
- Fixed `src/triple_hybrid_rag/contracts.py` scoped mypy failures by typing JSON serialization helpers with a recursive `JsonValue` alias and returning JSON objects from `EvidenceLink.to_dict()` and `Citation.to_dict()`.
- Kept contracts implementation-free and SDK-free; embedding dimensions remain dynamic and `SearchResult` runtime semantics remain unchanged.
- Also adjusted Task-2 import safety in `src/triple_hybrid_rag/__init__.py` because `uv run python -m mypy src/triple_hybrid_rag/contracts.py` type-checks package initialization and was following lazy runtime exports into unrelated provider modules.
- Verification passed: `uv run pytest tests/contracts/test_core_contracts.py -v`, `uv run ruff check src/triple_hybrid_rag/contracts.py tests/contracts/test_core_contracts.py`, and `uv run python -m mypy src/triple_hybrid_rag/contracts.py`. Placeholder grep found no TODO/FIXME/HACK/xxx/type-ignore/cast markers in Task-2 contract/test files.


## 2026-04-28 Task 3: fake-provider/no-network harness
- Added `tests/contracts/fake_providers.py` with deterministic, SDK-free fake embedding, rerank, OCR/parser, LLM, vector, lexical, graph, memory, web-search, object-storage, workflow, policy, and observability providers. Outputs use fixed timestamps and content hashes; embedding dimensions are provider-configured rather than global.
- Added `tests/contracts/test_fake_providers.py` with a `NO_NETWORK=1` socket guard, provider capability/keyless assertions, deterministic output checks, Task-2 protocol compatibility checks, and lifecycle counters that remain zero during normal operations.
- Routed `tests/test_embedder.py`, `tests/test_reranker.py`, and `tests/test_ocr_mode.py` through direct local module loading/fakes so the scoped NO_NETWORK acceptance suite avoids optional package-init dependencies and real HTTP attempts.
- Verification passed: `NO_NETWORK=1 uv run pytest tests/contracts/test_fake_providers.py -v`, `NO_NETWORK=1 uv run pytest tests/test_embedder.py tests/test_reranker.py tests/test_ocr_mode.py -v`, Task-3 QA scenario commands captured under `.sisyphus/evidence/`, scoped Ruff, and modified-file LSP error checks.


## 2026-04-28 Task 4: provenance-first schema and evidence store
- Extended `database/schema.sql` additively with provenance-first `rag_*` tables for document receipts, page artifacts, chunk artifacts, dynamic embedding artifacts, evidence links, candidate facts, query traces, answer citations, audit events, a dimension assertion helper, and an idempotent `rag_migrate_existing_to_provenance()` compatibility function. Existing `rag_documents`, `rag_parent_chunks`, `rag_child_chunks`, `rag_entities`, and `rag_relations` remain intact.
- Added `src/triple_hybrid_rag/provenance.py` as a durable repository boundary around Task-2 contract dataclasses. It preserves tenant/document/page/chunk/span/owner/extractor/weight fields and indexes embedding artifacts by tenant/model/dimensions so different dimensions can coexist for the same chunk.
- Added `tests/test_provenance_contracts.py` for exact source-span evidence/citation/fact/trace/audit persistence and mixed embedding dimension coexistence with fail-fast mismatch rejection before embedding scans.
- Added `tests/test_database_migrations.py` fake migration harness coverage proving legacy `rag_*` document/parent/child rows convert to receipts, page artifacts, chunk families, and versioned embedding refs without requiring live Postgres/pgvector.
- Evidence captured in `.sisyphus/evidence/task-4-evidence-span.txt` and `.sisyphus/evidence/task-4-mixed-dimensions.txt`; scoped verification passed for acceptance pytest commands, changed-file Ruff, scoped mypy on `provenance.py`, and changed-file LSP error checks.


## 2026-04-28 Task 5: tenant isolation and policy service
- Added `src/triple_hybrid_rag/policy.py` as the central tenant policy boundary for subject-based tenant resolution, collection sensitivity, provider allow/deny decisions, and deterministic store namespaces.
- Dashboard tenant resolution now treats `X-Tenant-ID` as a request only; non-default tenant access requires subject context via `X-Subject-Tenants`, and retrieval checks embedding/reranker providers before activation.
- Added contract-first tests for cross-tenant vector/provenance isolation, sensitive collection remote-provider denial with reason `sensitive_external_provider_blocked`, explicit remote override, and dashboard policy dependency behavior.
- Captured Task-5 evidence in `.sisyphus/evidence/task-5-tenant-isolation.txt` and `.sisyphus/evidence/task-5-sensitive-provider.txt`.


## 2026-04-28 Task 5 fix: tenant-service validation conversion
- Updated `TenantPolicyService._load_tenant_config()` to translate expected `TenantService.validate_tenant()` `ValueError`s into stable `TenantPolicyError`s: `tenant_not_found` with 404 and `tenant_inactive` with 403.
- Added focused fake-tenant-service tests proving unauthorized subjects are denied before tenant lookup, missing/inactive tenant validation is converted, and tenant-service-backed config still drives collection sensitivity.


## 2026-04-28 Task 5 QA fix: dashboard secondary query tenant scoping
- Tenant-scoped dashboard endpoints now bind `tenant_id` through retrieval parent context fetches, document detail entity/relation joins, graph edge fetches, graph entity mention/relation joins, and delete orphan cleanup.
- Extended `dashboard/backend/tests/test_tenant_policy_api.py` to record `fetch`, `fetchrow`, and `execute` calls and prove secondary document/graph/entity/delete queries include the resolved tenant as a bound parameter.


## 2026-04-28 Task 6: capability matrix and feature gates
- Added `src/triple_hybrid_rag/capabilities.py` as an SDK-free, machine-readable registry for advanced features and provider posture, including maturity, dependencies, risk, latency/cost budgets, sensitivity rules, default flag state, eval gates, rollback paths, and dashboard exposure.
- Advanced features covered by the registry are HyDE, query expansion, SPLADE, multi-stage rerank, Self-RAG, Corrective RAG, Agentic RAG, web search, graph promotion, temporal memory, and multimodal retrieval; all default off and require `passing` eval gate status before the resolver enables them.
- Added `tests/test_capability_registry.py` and `tests/test_feature_flags.py`; the feature flag resolver combines registry defaults, existing `RAGConfig` flags, tenant overrides, eval gate status, and Task-5 `PolicyCheck` outcomes, with policy denial taking final precedence.
- Evidence captured in `.sisyphus/evidence/task-6-capability-gates.txt` and `.sisyphus/evidence/task-6-policy-flag.txt`; both required pytest suites pass, focused Ruff passes, and scoped `uv run python -m mypy src/triple_hybrid_rag/capabilities.py` passes.


## 2026-04-28 18:42 UTC Task 7: canonical ingestion convergence
- Re-ran Task 7 acceptance checks and refreshed evidence files:
  - `uv run pytest tests/test_unified_ingestion_service.py -v` → 2 passed (canonical CLI/dashboard routing + resumable partial failure).
  - `uv run pytest tests/test_ingestion_retries.py tests/test_ingestion_db_retry.py -v` → 2 passed (retry statistics tracking for embedding/store steps).
- `uv run thr ingest README.md` currently fails in this environment because local Visual RAG embedding API on `localhost:8000` is unavailable; error is documented as environment blocker in evidence log.
- Updated `.sisyphus/evidence/task-7-ingestion-convergence.txt`, `.sisyphus/evidence/task-7-ingestion-resume.txt`, and `.sisyphus/evidence/task-7-ingestion-smoke.txt` with fresh command output.
- Task 7 is now checked in `.sisyphus/plans/ultimate-rag-convergence.md` after verification.


## 2026-04-28 Task 8: canonical async retrieval convergence
- Verified `CanonicalRetrievalService` as the shared async retrieval path for `RAG.retrieve()`, dashboard `/api/retrieve`, and the async `EnhancedRAGPipeline.aretrieve()` adapter.
- Verified focused acceptance: `uv run pytest tests/test_unified_retrieval_service.py -v` → 2 passed; `uv run pytest tests/test_retrieval_pipeline.py tests/test_p4_pipeline.py -v` → 32 passed.
- Verified focused Ruff and changed-file LSP diagnostics for Task-8 retrieval service/adapters/tests are clean.
- `uv run thr retrieve "test query"` emits structured JSON with `metadata.trace_id` and canonical trace stages; current environment returns no candidates because the local embedding model is not loaded, but the command completes and preserves abstention metadata.
- Evidence is present in `.sisyphus/evidence/task-8-retrieval-convergence.txt` and `.sisyphus/evidence/task-8-async-components.txt`; Task 8 is checked in the plan after verification.


## 2026-04-28 Task 8 QA retry: canonical async retrieval convergence
- Fixed focused QA failures by cleaning Task-8 import ordering in `src/triple_hybrid_rag/retrieval/service.py` and `tests/test_unified_retrieval_service.py`, removing stale retrieval imports from `src/triple_hybrid_rag/rag.py`, and converting DB rows to dicts before optional `.get()` access in canonical retrieval.
- Verification passed: `uv run ruff check src/triple_hybrid_rag/retrieval/service.py tests/test_unified_retrieval_service.py src/triple_hybrid_rag/rag.py`, `uv run pytest tests/test_unified_retrieval_service.py -v` (2 passed), and `uv run pytest tests/test_retrieval_pipeline.py tests/test_p4_pipeline.py -v` (32 passed).
- CLI smoke `uv run thr retrieve "test query"` completed with JSON output containing `metadata.trace_id` and abstention metadata; local embedding API reported model `embed` is not loaded, so results were empty in this environment.


## 2026-04-29 Task 9: citation formatter and verifier
- Added `src/triple_hybrid_rag/citations.py` with deterministic `[c1]`/`[c2]` formatting, evidence/source-span maps, tenant-aware verification, stale-span checks, evidence-map omission rejection, and a conservative factual-claim abstention heuristic.
- Canonical retrieval explain requests now include citation objects, evidence links, source spans, and `verification_status` in metadata without dashboard frontend changes.
- Verification passed: `uv run pytest tests/test_citation_verifier.py -v`, `uv run pytest tests/test_provenance_contracts.py::test_uncited_answer_abstains -v`, focused Ruff on Task-9 files, and changed-file LSP error checks for citations/retrieval/test files.


## 2026-04-29 Task 10: redacted observability and query traces
- Added `src/triple_hybrid_rag/observability.py` as an SDK-free trace/audit service with deterministic `sha256:` redaction for queries, document text, URLs, API keys, bearer tokens, and citation/evidence source text while preserving tenant, trace, provider, evidence, citation, and source-span IDs.
- Canonical retrieval now emits a redacted `metadata["query_trace"]` payload compatible with `QueryTrace` persistence and can record the same trace through an injectable redacted trace service/sink.
- Verification passed: `uv run pytest tests/test_observability_redaction.py -v`, `uv run pytest tests/test_query_traces.py -v`, retrieval/citation/provenance regressions, focused Ruff, and changed-file LSP error checks.


## 2026-04-29 Task 11: neutral provider and store factories
- Added `src/triple_hybrid_rag/providers.py` as an SDK-lazy neutral factory registry for embedding, reranker, LLM, OCR, parser, vector, lexical, graph, memory, web search, object storage, workflow, and observability providers.
- Existing local, local_vrag, and Jina embedding/reranker paths are represented through contract-friendly adapters while preserving the legacy `get_embedder()` and `get_reranker()` behavior.
- Added `tests/contracts/test_provider_factories.py` covering no optional adapter imports at factory import time, typed actionable unknown-provider errors with redaction, NO_NETWORK blocking for network-marked adapters, built-in no-network fake factories, and Task-3 fake provider registry injection.
- Verification passed: `uv run pytest tests/contracts/test_provider_factories.py -v`, `uv run pytest tests/test_embedder.py tests/test_reranker.py -v`, `NO_NETWORK=1 uv run python - <<'PY' ... PY`, focused Ruff, and changed-file LSP error checks.


## 2026-04-29 Task 11 diagnostic fix: changed-file LSP cleanup
- Fixed basedpyright errors in `src/triple_hybrid_rag/core/embedder.py` by renaming the private singleton storage to a typed non-constant `_embedder_instance` while preserving `get_embedder()`/`reset_embedder()` behavior and lazy provider imports.
- Fixed `src/triple_hybrid_rag/core/reranker.py` by changing `_parse_rerank_scores()` to accept `object`, validate `Mapping`/sequence shapes, and parse scores defensively without unparameterized `dict` types.
- Focused Ruff now passes on the Task-11 changed Python files; this required letting Ruff modernize touched legacy annotations/whitespace in `embedder.py` and adding explicit `strict=False` to existing aligned `zip()` calls.


## 2026-04-29 Task 12: backend API contracts
- Added versioned dashboard backend contracts for `/v1/documents`, `/v1/query`, `/v1/graphs`, `/v1/providers`, `/v1/evals`, `/v1/traces`, and `/v1/feedback` in `dashboard/backend/main.py` without dashboard frontend changes.
- `/v1/query` now adapts `CanonicalRetrievalService` into an explainable payload with answer text, search results, trace_id, evidence, citations, rerank scores, graph paths, verification_status, and redacted query_trace metadata; legacy `/api/retrieve` delegates through this adapter once.
- Added focused backend tests for stable contract shape, legacy retrieval delegation, and dashboard background ingestion use of `CanonicalIngestionService`; added `scripts/export_openapi.py --check` as the deterministic OpenAPI v1 contract check.
- Evidence for Task 12 verification is captured in `.sisyphus/evidence/task-12-api-contracts.txt`.


## 2026-04-29 Task 12 verification fix: durable traces and feedback
- Replaced the Task-12 module-level `query_trace_store`/`feedback_store` with DB-backed helper seams in `dashboard/backend/main.py`: query traces persist to existing `rag_query_traces`, and feedback persists to a new idempotent `rag_dashboard_feedback` table created by `_ensure_dashboard_schema()`.
- `/v1/traces`, `/v1/traces/{trace_id}`, `/v1/feedback`, and `/v1/query` now use the FastAPI DB pool dependency, while tests remain no-network/no-Postgres through fake pool/connection objects that record `fetch`, `fetchrow`, and `execute` calls.


## 2026-04-29 Task 13: durable cold-path workflows
- Added `src/triple_hybrid_rag/workflows.py` with `WorkflowDefinition`, `WorkflowJobState`, `AsyncDBWorkflowJobStore`, `LocalDBWorkflowRunner`, a default cold-path step contract covering parse/OCR/chunk/embed/store/extract/resolve/promote/summarize/reindex/repair/delete, and a Temporal adapter scaffold that does not import Temporal by default.
- Added additive `rag_workflow_jobs` schema with durable status, active step, completed steps, payload, metadata, attempts, error, and max-attempt fields.
- `CanonicalIngestionService` now uses a workflow-backed DB job store automatically when an async pool is supplied, preserving crash-resume state across fresh service instances while retaining injectable fake stores for no-DB unit tests.
- Evidence captured in `.sisyphus/evidence/task-13-workflow-jobs.txt`, `.sisyphus/evidence/task-13-workflow-resume.txt`, and `.sisyphus/evidence/task-13-temporal-optional.txt`.


## 2026-04-29 Task 14: object storage and receipt versioning
- Added `src/triple_hybrid_rag/object_storage.py` with local filesystem content-addressed storage and an SDK-lazy S3-compatible scaffold that requires injected activation for tests.
- Extended `DocumentReceipt` with optional `object_ref`, added an `ObjectStorageProtocol`, and kept object refs mirrored in receipt metadata for compatibility with existing provenance conventions.
- `CanonicalIngestionService` now writes source bytes to object storage during the receipt stage, persists the receipt before parser calls, reuses same-tenant duplicate checksums by default, and creates the next numeric receipt version when `create_new_version=True` is requested.
- Evidence captured in `.sisyphus/evidence/task-14-receipt-before-parse.txt`, `.sisyphus/evidence/task-14-dedupe.txt`, and `.sisyphus/evidence/task-14-object-storage-contract.txt`.


## 2026-04-29 Task 15: retrieval store adapters
- Added `src/triple_hybrid_rag/retrieval/stores.py` with Postgres pgvector and FTS adapters, a hybrid candidate adapter, SDK-free Qdrant/Weaviate vector scaffolds, and an experiment-gated BM25 lexical scaffold.
- Store compatibility checks now fail before SQL/client calls for mismatched vector dimensions, embedding model IDs, tenant IDs, and tenant namespaces; Postgres remains the required baseline and optional vector stores require injected clients.
- Registered Postgres, BM25, Qdrant, and Weaviate stores in the neutral provider factory while preserving SDK-lazy imports and `NO_NETWORK` behavior; BM25 is also an advanced capability gated by `eval.bm25.retrieval_quality`.
- Added contract and compatibility tests plus evidence captures in `.sisyphus/evidence/task-15-dimension-compatibility.txt`, `.sisyphus/evidence/task-15-tenant-hybrid.txt`, and `.sisyphus/evidence/task-15-bm25-gate.txt`.


## 2026-04-29 Task 16: graph backend contract and SQL characterization
- Added `src/triple_hybrid_rag/graph/backends.py` with `SQLGraphStoreAdapter`, graph node/edge/path value objects, and an SDK-lazy `Neo4jGraphStore` scaffold that requires explicit client injection.
- Registered Postgres as the default graph store provider and Neo4j as an optional network-marked scaffold in the neutral provider registry; `RAGConfig.rag_graph_store_provider` now defaults to `postgres` to preserve the SQL baseline.
- Extended graph protocol coverage for tenant-scoped neighborhoods, bounded simple paths, temporal slices via relation `created_at`, high-degree limits, and relation evidence/provenance links.
- Verification passed: `uv run pytest tests/contracts/test_graph_store_contract.py -v`, `uv run pytest tests/test_sql_graph_fallback.py tests/test_graph_characterization.py -v`, focused Ruff check/format, and changed-file LSP error diagnostics.


## 2026-04-29 Task 17: separated temporal memory boundary
- Added `src/triple_hybrid_rag/memory.py` as a memory-only subsystem for user/session/agent facts, retrieval trace reuse, compression metadata, conflict state, export/delete, and retention without writing corpus graph tables.
- Extended `MemoryRecord`/`MemoryStoreProtocol` with subject scope, memory scope/status, fact keys/values, source trace metadata, compression, contradiction, retention, and subject-scoped export/delete/retention APIs.
- Registered memory providers for fake, Postgres `rag_temporal_memory`, and SDK-lazy Graphiti/Mem0 scaffolds; Postgres memory SQL is table-scoped and requires an explicit pool.
- Verification passed: `uv run pytest tests/contracts/test_memory_store_contract.py -v`, `uv run pytest tests/test_memory_boundaries.py -v`, provider factory regression, focused Ruff check/format, and changed-file LSP error diagnostics.


## 2026-04-29 Task 18: safe web-search adapters
- Added `WebSearchResult`/`WebSearchProviderProtocol` plus `src/triple_hybrid_rag/web_search.py` with disabled, fake, SearXNG, Brave, and Exa provider boundaries; Brave/Exa remain SDK-lazy and require explicit keys or injected clients.
- Web search now defaults to `rag_web_search_enabled=False` and `rag_web_search_provider="disabled"`; `NO_NETWORK=1` blocks network-marked providers before adapter construction while explicit fake remains no-network compatible.
- SearXNG validates base URLs before requests and validates returned result URLs before exposure; localhost, loopback, private, link-local, metadata, multicast, reserved, and unspecified targets are blocked without DNS/network resolution.
- CorrectiveRAG can call a safe web provider only when config enables web search and an optional route policy allows `web_search`; CRAG trace metadata stores `query_hash` and `result_count`, not raw query text.


## 2026-04-29 Task 19: candidate fact extraction and promotion
- Verified extraction now stores relation outputs as `rag_candidate_facts` plus `rag_evidence_links`; `GraphEntityStore.store()` reports `relations: 0` and no longer inserts LLM relation extraction directly into `rag_relations`.
- Added/verified `src/triple_hybrid_rag/graph/fact_promotion.py` with pending, review-required, conflict, promoted, invalidated, and deleted states; promotion requires evidence, confidence, corroboration, and optional manual review for high-impact predicates.
- Verification passed: `uv run pytest tests/test_graph_fact_promotion.py -v`, `uv run pytest tests/test_entity_extraction.py -v`, graph store/SQL characterization regressions, focused Ruff check/format, and changed-file LSP checks with only existing warning noise.

- PostgreSQL RLS can be driven by session GUCs via `current_setting(..., true)` and `set_config(...)`; `NULLIF(..., '')::uuid` is a common fail-safe to avoid cast errors when context is unset.
- Request-scoped tenant isolation can be added with minimal architecture change by wrapping DB session acquisition (FastAPI dependency / SQLAlchemy async session / pool checkout) and setting transaction-local context at the boundary.
- For pooled connections, explicitly clear or overwrite tenant context on request/session exit to prevent leakage between requests.
- SQLAlchemy `connect` / session lifecycle hooks and FastAPI `Depends` / `yield` dependencies are the lightest integration points for DB-level isolation.


## 2026-04-29 Task 5 follow-up: DB-level tenant RLS
- Added a fail-closed PostgreSQL tenant context helper in `database/schema.sql` using `current_setting('app.tenant_id', true)` plus `NULLIF(..., '')` so missing session context denies access instead of casting or trusting client headers.
- Added explicit `ENABLE ROW LEVEL SECURITY`, `FORCE ROW LEVEL SECURITY`, and per-table `CREATE POLICY` coverage for all tenant-bearing artifact tables covered by the provenance/contracts path.
- Added schema-shape tests in `tests/test_tenant_isolation.py` that assert the RLS helpers/policies exist for every critical tenant-bearing table and that the schema does not reference `X-Tenant-ID`.
- Verification passed: `uv run pytest tests/test_tenant_isolation.py -v`, `uv run pytest tests/test_policy_service.py -v`, `uv run pytest dashboard/backend/tests/test_tenant_policy_api.py -v`, `uv run pytest tests/test_provenance_contracts.py tests/test_capability_registry.py tests/test_feature_flags.py -v`, and `uv run ruff check tests/test_tenant_isolation.py`.


## 2026-04-29 Task 5 verification fix: schema consistency
- Removed the stray schema-level RLS policy for `rag_dashboard_feedback`; that table is created only by the dashboard runtime schema path, not `database/schema.sql`.
- Added a regression test that asserts every RLS-covered table is actually defined with `CREATE TABLE IF NOT EXISTS` in `database/schema.sql`, preventing policy-only references from slipping through again.
- Re-verified the Task-5 isolation/policy/dashboard suites after the fix: tenant isolation, policy service, and dashboard tenant policy API all pass.


## 2026-04-29 Task 20: advanced planner and context packing
- Extended `QueryPlanner` with a local, deterministic `plan_advanced()` path that classifies lookup, synthesis, discovery, troubleshooting, memory, and multimodal queries and returns hard-capped dense/sparse/graph/memory/web route policies.
- Added `retrieval/context_packing.py` with provenance-preserving context packing, near-clone dedupe, token/candidate budgets, heading path retention, citation labels, evidence ids, document/page/span metadata, and JSON-ready packed item payloads.
- Added planner-aware citation verification helper `verify_planner_answer_or_abstain()` so insufficient packed/current evidence forces abstention, while sufficient evidence still flows through normal citation verification.
- Verification passed: Task-20 acceptance pytest commands, existing query-planner and citation-verifier regressions, focused Ruff, and changed-file LSP error diagnostics.


## 2026-04-29 Task 21: layout-aware multimodal ingestion


## 2026-04-29 Task 26: CLI/config compatibility shims
- Preserved `thr` and `thr-dashboard` console entrypoints; `thr-dashboard --help` now exits before infrastructure startup and `--print-command` prints actionable backend/frontend commands without launching long-running services.
- Added explicit legacy config alias mapping in `RAGConfig` for common renamed environment keys such as `RAG_EMBEDDING_MODEL`, `RAG_RERANKING_API_BASE`, `RAG_TOP_K`, and `RAG_DATABASE_URL`; current keys win over aliases and warnings redact values.
- Added no-network compatibility coverage proving legacy `thr ingest` and `thr retrieve` route through canonical ingestion/retrieval service seams, plus schema helper assertions for the provenance migration compatibility view/function.


## 2026-04-29 Task 27: RAG security abuse tests
- Added `tests/security/test_rag_abuse_defenses.py` as a deterministic no-network suite covering prompt injection via citation verification, knowledge-base extraction throttling, citation spoofing, cross-tenant ID guessing, provider endpoint SSRF, web SSRF, trace leakage, feedback spam, and stale evidence rejection.
- Added small SDK-free `RAGAbusePolicy` helpers in `src/triple_hybrid_rag/policy.py` that hash query/comment content and emit thresholded policy events without storing raw extraction prompts or feedback comments.
- Added the focused `test_citation_spoofing_rejected` regression to `tests/test_citation_verifier.py` so fake citation labels are rejected by the verifier against the supplied citation/evidence maps.


## 2026-04-29 Task 24: dashboard RAG studio surfaces
- Added an additive `RagStudio` dashboard page that consumes canonical `/v1/documents`, `/v1/query`, `/v1/graphs`, `/v1/evals`, `/v1/traces`, `/v1/feedback`, and `/v1/providers/config` contracts without replacing existing legacy dashboard pages.
- Extended the dashboard feedback seam so answer, citation, entity, and relation feedback persists through `rag_dashboard_feedback` with tenant, subject, trace, target kind/id, rating, outcome, and hashed comment metadata.
- Deterministic frontend coverage now mocks the `/v1` studio contracts and verifies query explainability plus feedback capture, complementing the existing Provider Configuration test.
- Added `src/triple_hybrid_rag/ingestion/layout.py` as a deterministic, SDK-free builder that converts loaded pages into provenance-compatible `PageArtifact`, `ChunkArtifact`, and `EvidenceLink` records for text, headings, tables, figures, formulas, images, page regions, and OCR spans.
- Extended `ChunkFamily` additively with heading, formula, image, page-region, and OCR-span families while preserving existing parent/child/text/table/figure/summary values.

- Parser escalation is local-first by default: low-confidence pages select the configured local fallback unless `ParserEscalationConfig.allow_external_processing=True`, in which case managed OCR is recorded as the selected action without invoking a provider in tests.
- Verification passed: layout-aware ingestion tests, multimodal retrieval regressions, focused Ruff, and changed-file LSP error diagnostics; evidence captured in `.sisyphus/evidence/task-21-table-unit.txt` and `.sisyphus/evidence/task-21-ocr-escalation.txt`.


## 2026-04-29 Task 22: evaluation harness and release gates
- Added `src/triple_hybrid_rag/evaluation/harness.py` with deterministic no-network smoke metrics and structured slots for parsing, retrieval, graph, information extraction, citation precision, generation faithfulness, latency, cost, and security regressions.
- Added `scripts/run_eval_suite.py --suite smoke --no-network --output ...`; it writes stable JSON with `recall_at_k`, `ndcg_at_10`, `mrr`, `citation_precision`, `abstention_rate`, `p95_latency_ms`, and `pass=true` when thresholds pass.
- Added latest eval-gate record projection through `eval_gate_status_from_records()` so capability resolution can consume most-recent gate evidence without changing any advanced feature defaults.
- Verification passed: `uv run pytest tests/test_evaluation_harness.py -v`, smoke eval script to `.sisyphus/evidence/eval-smoke.json`, capability gate regressions, focused Ruff, and changed-file LSP error diagnostics.


## 2026-04-29 Task 23: provider configuration UX and safety validation
- Added dashboard backend `/v1/providers/config` and `/v1/providers/readiness` surfaces that reuse the provider registry and tenant policy service, return redacted provider configuration, expose capability/readiness state, and never instantiate provider SDK clients or lifecycle controls.
- Provider endpoint validation now rejects metadata-style, localhost, loopback, private, link-local, multicast, reserved, and unspecified endpoint URLs before any connection attempt; focused tests cover the rejection matrix.
- Added a dashboard Provider Configuration page, `useProviderConfig` hook, Vitest setup, and ProviderConfig component test proving masked secrets, backend readiness calls, and absence of start/stop/restart controls.
- Verification passed: provider backend tests, provider endpoint security tests, ProviderConfig Vitest test, frontend build, focused Ruff with legacy `main.py` ignores, and changed-file LSP error diagnostics.


## 2026-04-29 Task 23 QA fix: readiness warning consistency
- Fixed `_provider_readiness_payload()` so external-provider missing-endpoint warnings are appended before `ready`/`status` are computed; warning-producing readiness now returns `ready=false` and `status=warning`.
- Added `test_provider_readiness_warns_when_external_provider_has_no_endpoint` to prove Jina readiness without an endpoint remains no-network/no-lifecycle, redacts secrets, and emits the expected warning.
- Verification passed: provider config API tests, provider endpoint security tests, changed-file LSP error diagnostics, and focused Ruff with inherited `main.py` ignores.


## 2026-04-29 Task 24 fix: feedback runtime schema alignment
- Fixed dashboard runtime schema creation so fresh `rag_dashboard_feedback` tables include `subject`, `target_kind`, and `target_id`, matching the `/v1/feedback` insert path.
- Added idempotent `ALTER TABLE ... ADD COLUMN IF NOT EXISTS` migrations for those columns so databases created by older Task-12/Task-24 schema paths upgrade additively.
- Added a focused schema regression in `dashboard/backend/tests/test_dashboard_rag_studio_api.py` that proves the DDL contains both the fresh-table columns and additive migration columns before feedback inserts are exercised.


## 2026-04-29 Task 25: deployment profiles
- Local Compose now defaults to a named `triple-hybrid-rag-postgres-data` volume for Postgres while preserving host port `54332`; an explicit `local-bind` profile can opt into `RAG_POSTGRES_DATA_DIR` when a bind mount is needed.
- Added `docs/DEPLOYMENT_PROFILES.md` and `infrastructure/kubernetes/production-blueprint.yaml` to distinguish required production services from optional Redis, Qdrant, Weaviate, Neo4j, Temporal, and Langfuse blueprints.
- Added static no-network deployment profile tests that assert required/optional service labels plus tenant, provenance, object storage, workflow, and observability environment-variable coverage.


## 2026-04-29 Task 28: runtime budgets and benchmark
- Added typed local runtime budgets through `RuntimeBudget`, `RuntimeBudgetEnforcer`, and config fields covering total/per-route candidates, rerank size, graph depth/path count, agent steps, provider timeout, web result count, workflow concurrency, and estimated cost.
- Canonical retrieval now records deterministic advanced route policies and budget decisions in trace metadata, clamps legacy candidate/rerank calls to the effective budget, and exposes degraded trace state rather than allowing unbounded advanced routes.
- Added no-network runtime-budget tests and `scripts/benchmark_query_path.py`; the benchmark uses fake providers by default and writes p50/p95/max latency plus route counts and budget metadata to `.sisyphus/evidence/query-benchmark.json`.


## 2026-04-29 Task 29: operational documentation
- Replaced stale top-level, architecture, enhancement, deployment, API, and dashboard docs with current contract-focused prose covering required defaults, optional services, scaffold-only providers, disabled-by-default advanced capabilities, security policy, eval gates, migration triggers, and backup/restore/reindex/reembed runbooks.
- Added `tests/test_docs_consistency.py` to statically compare docs against Compose, Kubernetes service labels, `scripts/export_openapi.py` required `/v1/*` paths, provider posture, user-decision triggers, and operational runbook coverage.
- Verification passed: `uv run pytest tests/test_docs_consistency.py -v`, `uv run pytest tests/test_deployment_profiles.py -v`, `uv run python scripts/export_openapi.py --check`, `uv run ruff check tests/test_docs_consistency.py scripts/export_openapi.py`, and LSP diagnostics for the new docs consistency test.


## 2026-04-29 Task 30: research capability scaffolds
- Added research-derived advanced capabilities directly to the existing Task-6 capability registry instead of creating a second registry path; each entry carries local research references, paper IDs, scaffold status, feature flag string, eval gate, owner contract, risk, and default-off posture.
- Scaffold-only research capabilities now resolve to typed reason `capability_not_implemented` after flags and eval gates pass, preserving safe route-policy behavior until a future implementation task makes a capability runtime-selectable.


## 2026-04-29 Task 31: no-network platform integration hardening
- Added `tests/test_end_to_end_platform_flow.py` as the deterministic Task-31 harness. It exercises canonical ingestion receipt/object storage/parser/OCR/chunk/embed/store/evidence stages, fake vector/lexical/graph retrieval, citation/evidence/trace metadata, dashboard `/v1/query`, `/v1/traces/{trace_id}`, and `/v1/feedback` under the socket-level no-network guard.
- Hardened canonical retrieval so injected planner seams that only implement `plan()` still get a local `plan_advanced()` fallback for runtime-budget traces; legacy `RAG` search/safety helpers now delegate to the canonical retrieval implementations for older tests/importers.
- Full no-network verification now passes locally: `NO_NETWORK=1 uv run pytest tests/ dashboard/backend/tests/ -v` reports 740 passed and 9 skipped, with evidence in `.sisyphus/evidence/task-31-full-tests.txt`.


## 2026-04-29 Task 32: cross-store lifecycle consistency
- Added `src/triple_hybrid_rag/data_lifecycle.py` with deterministic local lifecycle seams for provenance, vector artifacts, object refs, graph-derived records, temporal memory, traces, eval records, feedback, and caches.
- Document deletion now has executable coverage proving active derived retrieval artifacts are removed while retained audit and policy-retained traces are tombstoned with explicit `source_document_deleted` metadata.
- Reembed coverage proves old/new embedding artifacts can coexist in provenance while the active vector store retires incompatible old routes and only serves the selected model/dimension version.
- Evidence captured in `.sisyphus/evidence/task-32-document-delete.txt`, `.sisyphus/evidence/task-32-reembed.txt`, and `.sisyphus/evidence/task-32-tenant-delete.txt`.


## 2026-04-29 Task 31: broad Ruff hardening
- Broad Ruff was reduced from 5,064 errors to a clean `uv run ruff check src/ tests/ dashboard/backend/`; safe Ruff fixes handled most whitespace/import/modernization issues, with manual review for FastAPI dependency defaults, exception chaining, undefined variables, and type-only LSP fallout.
- `NO_NETWORK=1 uv run pytest tests/ dashboard/backend/tests/ -v` still passes after the Ruff hardening pass: 744 passed and 9 skipped.
- Evidence was captured in `.sisyphus/evidence/task-31-ruff-hardening.txt`, `.sisyphus/evidence/task-31-no-network-tests.txt`, and `.sisyphus/evidence/task-31-mypy-status.txt`.


## 2026-04-29 Task 31: module-form mypy hardening
- Hardened the remaining legacy type debt reported by module-form mypy with behavior-preserving annotations, explicit JSON/object narrowing, justified casts, callable guards, and concrete async result/list/dict typing across graph schema, retrieval, ingestion, embedding, OCR, providers, object storage, and enhanced pipeline modules.
- `uv run python -m mypy src/` now passes with `Success: no issues found in 73 source files`; broad Ruff remains clean and the full no-network suite still reports 744 passed and 9 skipped.
- Evidence was refreshed in `.sisyphus/evidence/task-31-mypy-status.txt`, `.sisyphus/evidence/task-31-ruff-hardening.txt`, and `.sisyphus/evidence/task-31-no-network-tests.txt`.


## 2026-04-30 Task 33: final quality/build gates
- Applied repository Ruff formatting across `src/`, `tests/`, and `dashboard/backend/`; final `uv run ruff check src/ tests/ dashboard/backend/` and `uv run ruff format --check src/ tests/ dashboard/backend/` both pass.
- Final Python verification passes for `uv run pytest tests/ dashboard/backend/tests/ -v` with 744 passed and 9 skipped; module-form type checking passes with `uv run python -m mypy src/` reporting no issues in 73 source files.
- Dashboard/infra gates pass: `npm test -- --run`, `npm run build`, `docker compose config`, OpenAPI contract check, smoke eval, benchmark smoke, docs consistency, and security tests. Evidence was refreshed in `.sisyphus/evidence/task-33-python-quality.txt` and `.sisyphus/evidence/task-33-dashboard-infra.txt`.
- Focused LSP error diagnostics are clean for the Task-33 source/test files touched for LSP cleanup: ingestion loaders/pipeline, rate limiter, Jina reranker, and the P5/P6/tenant tests.


## 2026-04-30 Task 34: dashboard browser QA
- Added a repeatable Playwright browser QA command for the dashboard: `npm run test:e2e:task34` from `dashboard/frontend` starts the local Vite frontend, mocks `/api/*` and `/v1/*` with fake/local provider responses, selects `tenant_demo`, uploads `README.md`, runs the RAG Studio query/feedback flow, and verifies the provider SSRF safety path for `http://169.254.169.254/latest/meta-data` without calling the target.
- Task 34 evidence is captured under `.sisyphus/evidence/`: happy-path and provider-safety screenshots, accessibility snapshots, console/network logs, and `task-34-dashboard-qa-report.md`.
- The Playwright config uses the system Chrome channel because `@playwright/test` was newly installed without downloading bundled browsers in this environment; this keeps the QA command local and avoids an extra browser-download dependency.

## 2026-04-30 Task 34: Atlas verification
- Atlas read the Task 34 Playwright spec, Playwright config, package scripts, console/network logs, and QA report; the test asserts tenant propagation, upload/status, query evidence/citation/trace/feedback, blocked provider endpoint behavior, secret redaction, and absence of unexpected console/page errors.
- Atlas re-ran `npm run test:e2e:task34`, `npm test -- --run`, `npm run build`, and focused ESLint from `dashboard/frontend`; all passed. The first E2E attempt only failed because an existing dev server occupied port 5173 under CI reuse rules, so the passing run reused the existing local server.
- Focused LSP error diagnostics are clean for `dashboard/frontend/e2e/task34-dashboard-qa.spec.ts`, `dashboard/frontend/playwright.config.ts`, and `dashboard/frontend/package.json`; broad frontend LSP remains noisy from existing component a11y/biome findings outside the Task 34 test/config scope.

## 2026-04-30 F3 manual QA review
- Independently re-ran `env -u CI npm run test:e2e:task34` from `dashboard/frontend`; the route-mocked Playwright browser QA flow passed with 1 test in 3.9s and refreshed the Task 34 dashboard evidence files.
- Re-ran `npm run build` from `dashboard/frontend`; the production build passed and retained only the known large `GraphViewer` chunk warning.
- Direct Playwright MCP navigation to `https://127.0.0.1:5173` was still blocked by `net::ERR_CERT_AUTHORITY_INVALID`, matching the existing self-signed certificate caveat, so manual acceptance relies on the repeatable route-mocked Playwright evidence rather than live-backend MCP interaction.

## 2026-04-30T00:33:54Z Task 31/33 exact mypy blocker resolved
- `uv run mypy src/` was failing because `.venv/bin/mypy` used a stale shebang for the old repo path `/home/matheus/repos/triple-hybrid-rag/.venv/bin/python`.
- The smallest successful uv-managed repair was `uv sync --group dev --reinstall-package mypy --frozen`, which regenerated `.venv/bin/mypy` for `/mnt/nvme1tb/repos/triple-hybrid-rag/.venv/bin/python3`.
- Post-repair verification passes for both exact console-script mypy and module-form mypy.
## 2026-04-30 Task: Final Verification Wave
F1 Plan Compliance Audit, F2 Code Quality Review, F3 Real Manual QA, and F4 Scope Fidelity Check all returned `VERDICT: APPROVE` in their refreshed final-wave sessions after the exact `uv run mypy src/` blocker was resolved. Atlas independently re-verified core gates: `uv run mypy src/`, Ruff check/format, `NO_NETWORK=1 uv run pytest tests/ dashboard/backend/tests/ -v`, frontend Vitest/build, source LSP diagnostics, and focused Task 34 LSP diagnostics all passed; broad root LSP still scans `dashboard/backend/venv` and reports third-party diagnostics, so use scoped source/frontend diagnostics for project code.


## 2026-05-06 Task 31: integration hardening verification
- `NO_NETWORK=1` full-suite regression was restored by allowing provider factories to accept injected transports (`client`/`client_factory`/`http_client`) before the generic network gate trips.
- Temporal workflow remains registry-exposed but not default; the default workflow provider stays `db` while `temporal` is an opt-in runtime option with injected client coverage.
- Retrieval explain contracts stay `citations_ready`, but the dashboard `/v1/query` surface still reports `verification_status: not_run` and `answer_status: retrieval_only` when generation is unconfigured.


## 2026-05-06 Task 33: final quality/build gates rerun
- Full release gates pass after formatter-only cleanup of eight Python files flagged by `uv run ruff format --check src/ tests/ dashboard/backend/`.
- Verification passed: `uv run pytest tests/ dashboard/backend/tests/ -v` reported 890 passed and 27 skipped; `uv run ruff check src/ tests/ dashboard/backend/`, `uv run ruff format --check src/ tests/ dashboard/backend/`, and exact `uv run mypy src/` all exited 0.
- Dashboard gates passed from `dashboard/frontend`: `npm test -- --run` reported 5 files and 14 tests passed; `npm run build` exited 0; `npm run test:e2e:mocked-contract` reported 1 Playwright test passed.
- Infra/release adjuncts passed: `docker compose config`, `uv run python scripts/export_openapi.py --check`, eval smoke via `uv run python scripts/run_eval_suite.py --suite smoke --no-network --output .sisyphus/evidence/eval-smoke.json`, benchmark smoke via `uv run python scripts/benchmark_query_path.py --fake-providers --queries 6 --output .sisyphus/evidence/query-benchmark.json`, and docs/security focused pytest reported 18 passed.
- Focused LSP error diagnostics are clean for the eight formatter-touched files: graph backends, provider registry, retrieval stores, web search, Neo4j/vector/provider factory contracts, and optional vector store live tests.


## 2026-05-14 Task 0.1: rank-bm25 research
- `rank_bm25` is published as the PyPI package `rank_bm25`; the repo imports it via `from rank_bm25 import BM25Okapi`.
- The library expects a tokenized corpus (`list[list[str]]`) and tokenized queries; it exposes `BM25Okapi`, `get_scores()`, and `get_top_n()` only.
- Real-world integrations commonly rebuild the BM25 object whenever the corpus changes instead of mutating an index in place.
- Dependency-light tokenization in the wild is usually `text.lower().split()` or an equivalent simple tokenizer; preprocessing is caller-owned.
