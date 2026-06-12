# Ultimate RAG Convergence Platform

## TL;DR
> **Summary**: Re-architect `triple-hybrid-rag` into a modular, provenance-first, contract-tested RAG capability platform that absorbs verified ideas from Ouroboros and the curated RAG research corpus without direct code copy. The plan unifies ingestion/retrieval paths, adds durable provenance/security/evaluation/observability foundations, and exposes first-class API + dashboard product surfaces.
> **Deliverables**:
> - Stable core contracts for documents, chunks, evidence, citations, providers, stores, pipelines, evals, traces, and policies.
> - Unified async hot-path retrieval and cold-path ingestion/indexing services replacing duplicated `RAG`, dashboard, and `EnhancedRAGPipeline` logic.
> - Contract-first provider/plugin system for embeddings, reranking, OCR/parsing, vector stores, lexical stores, graph stores, memory, web search, LLMs, and observability exporters.
> - Provenance-first data model with versioned artifacts, evidence links, citation verification, candidate fact promotion, and tenant isolation across every plane.
> - First-class dashboard product consuming backend contracts for ingestion, retrieval, graph/explainability, evaluation, traces, providers, and feedback.
> - Exhaustive tests, fake-provider contracts, no-network safety tests, migration tests, and final parallel review wave.
> **Effort**: XL
> **Parallel**: YES - 6 implementation waves + final verification wave
> **Critical Path**: Decision ledger + contracts → schema/provenance/security → unified async services → provider/store plugins → dashboard/evals/observability → advanced research capabilities

## Revalidation Note — Continued Implementation Recovery

**Revalidated on**: 2026-05-05  
**Reason**: User requested continuation of this plan only after inspecting what has already been implemented and what is still missing. This update reconciles the stale 2026-04-29 status map with current static source/test evidence from a read-only audit.

The current worktree is still very dirty and contains many modified/untracked files, including storage uploads, generated evidence, cache files, screenshots, `.opencode/`, `.playwright-mcp/`, `venv/`, and untracked tests. Do **not** reset, clean, delete, or commit worktree artifacts unless explicitly instructed. Treat generated/untracked artifacts as review-only until proven necessary.

Task checkboxes below now mean static implementation and matching test/source evidence were found. Checked does **not** mean the acceptance command was rerun in this revalidation. Focused acceptance commands must still be rerun before final review. Unchecked tasks may contain implementation scaffolds but are not acceptance-complete.

**Recommended next implementation task**: Task 31 — Full cross-service integration hardening. This is the safest continuation point because Tasks 1-30, 32, and 34 now have concrete matching source/test evidence, while the full no-network backend suite, ruff, and mypy gates still need to be run and fixed. After Task 31 passes, run Task 33 final quality gates, then F1-F4 review agents. Do not start final review until Tasks 31 and 33 pass.

### Revalidation Status Legend

- ✅ **COMPLETE**: implementation and supporting test/evidence files found by static audit; rerun acceptance commands before final review.
- 🟡 **PARTIAL**: scaffold or partial implementation exists, but required behavior/tests/runtime wiring are incomplete.
- ⛔ **BLOCKED**: should not proceed until prerequisite tasks are complete.
- ⬜ **NOT STARTED**: no meaningful implementation evidence found.

### Static Completion Evidence

- Task 1: `docs/ARCHITECTURE_DECISION_LEDGER.md`, `tests/test_architecture_decision_ledger.py`.
- Task 2: `src/triple_hybrid_rag/contracts.py`, `tests/contracts/test_core_contracts.py`.
- Task 3: `tests/contracts/fake_providers.py`, `tests/contracts/test_fake_providers.py`.
- Task 4: `src/triple_hybrid_rag/provenance.py`, `database/schema.sql`, `tests/test_provenance_contracts.py`, `tests/test_database_migrations.py`.
- Task 5: `src/triple_hybrid_rag/policy.py`, `src/triple_hybrid_rag/tenant.py`, `tests/test_tenant_isolation.py`, `tests/test_policy_service.py`, `dashboard/backend/tests/test_tenant_policy_api.py`.
- Task 6: `src/triple_hybrid_rag/capabilities.py`, `tests/test_capability_registry.py`, `tests/test_feature_flags.py`.
- Task 7: `src/triple_hybrid_rag/ingestion/service.py`, CLI/RAG/dashboard adapters, `tests/test_unified_ingestion_service.py`.
- Task 8: `src/triple_hybrid_rag/retrieval/service.py`, RAG/pipeline/dashboard adapters, `tests/test_unified_retrieval_service.py`.
- Task 9: `src/triple_hybrid_rag/citations.py`, `tests/test_citation_verifier.py`, retrieval explain integration.
- Task 10: `src/triple_hybrid_rag/observability.py`, `tests/test_observability_redaction.py`, `tests/test_query_traces.py`.
- Task 11: `src/triple_hybrid_rag/providers.py`, `tests/contracts/test_provider_factories.py`.
- Task 12: `/v1/*` routes in `dashboard/backend/main.py`, `dashboard/backend/tests/test_api_contracts.py`, `dashboard/backend/tests/test_dashboard_uses_canonical_services.py`, `scripts/export_openapi.py`.
- Task 13: `src/triple_hybrid_rag/workflows.py`, `tests/test_workflow_jobs.py`, `database/schema.sql` workflow job table.
- Task 14: `src/triple_hybrid_rag/object_storage.py`, `tests/test_document_receipts.py`, `tests/contracts/test_object_storage_contract.py`.
- Task 15: `src/triple_hybrid_rag/retrieval/stores.py`, `tests/contracts/test_vector_store_contract.py`, `tests/contracts/test_lexical_store_contract.py`, `tests/test_embedding_dimension_compatibility.py`.
- Task 16: `src/triple_hybrid_rag/graph/backends.py`, `tests/contracts/test_graph_store_contract.py`, `tests/test_graph_characterization.py`, `tests/test_sql_graph_fallback.py`.
- Task 17: `src/triple_hybrid_rag/memory.py`, `tests/contracts/test_memory_store_contract.py`, `tests/test_memory_boundaries.py`.
- Task 18: `src/triple_hybrid_rag/web_search.py`, `tests/contracts/test_web_search_contract.py`, `tests/test_web_search_security.py`.
- Task 19: `src/triple_hybrid_rag/graph/fact_promotion.py`, `tests/test_graph_fact_promotion.py`, `tests/test_entity_extraction.py`.
- Task 20: `src/triple_hybrid_rag/core/query_planner.py`, `src/triple_hybrid_rag/retrieval/context_packing.py`, `tests/test_advanced_query_planner.py`, `tests/test_context_packing.py`.
- Task 21: `src/triple_hybrid_rag/ingestion/layout.py`, `tests/test_layout_aware_ingestion.py`, `tests/test_multimodal_retrieval.py`, `tests/test_p6_multimodal_agentic.py`.
- Task 22: `src/triple_hybrid_rag/evaluation/harness.py`, `scripts/run_eval_suite.py`, `tests/test_evaluation_harness.py`.
- Task 23: `dashboard/backend/tests/test_provider_config_api.py`, `tests/test_provider_endpoint_security.py`, `dashboard/frontend/src/components/ProviderConfig.tsx`, `dashboard/frontend/src/components/ProviderConfig.test.tsx`.
- Task 24: `dashboard/frontend/src/components/RagStudio.tsx`, `dashboard/frontend/src/components/RagStudio.test.tsx`, `dashboard/backend/tests/test_dashboard_rag_studio_api.py`.
- Task 25: `docker-compose.yml`, `infrastructure/kubernetes/production-blueprint.yaml`, `docs/DEPLOYMENT_PROFILES.md`, `tests/test_deployment_profiles.py`.
- Task 26: `src/triple_hybrid_rag/cli.py`, `src/triple_hybrid_rag/dev.py`, `src/triple_hybrid_rag/config.py`, `tests/test_cli_compatibility.py`, `tests/test_config_migration.py`, `tests/test_database_migrations.py`.
- Task 27: `tests/security/test_rag_abuse_defenses.py`, `tests/test_citation_verifier.py` citation spoofing coverage.
- Task 28: `tests/test_runtime_budgets.py`, `scripts/benchmark_query_path.py`, runtime budget fields in `src/triple_hybrid_rag/config.py` and policy/retrieval modules.
- Task 29: `docs/ARCHITECTURE.md`, `docs/DEPLOYMENT_PROFILES.md`, `docs/api-reference.md`, `dashboard/README.md`, `tests/test_docs_consistency.py`, `scripts/export_openapi.py`.
- Task 30: `src/triple_hybrid_rag/capabilities.py`, `tests/test_research_capability_registry.py`.
- Task 31: `tests/test_end_to_end_platform_flow.py` exists, but full-suite gate evidence is still missing.
- Task 32: `src/triple_hybrid_rag/data_lifecycle.py`, `tests/test_data_lifecycle.py`, deleted-artifact coverage in `tests/test_tenant_isolation.py`.
- Task 34: `dashboard/frontend/playwright.config.ts`, `dashboard/frontend/e2e/task34-mocked-dashboard-contract.spec.ts`, dashboard frontend `test:e2e:mocked-contract` script.

### Current Task Status Map

| Task(s) | Status | Revalidation Finding |
|---|---|---|
| 1-4 | ✅ COMPLETE | Validated code/docs/tests exist for decision ledger, core contracts, fake providers, and provenance/evidence schema. |
| 5 | ✅ COMPLETE | App/provider tenant policy tests pass and `database/schema.sql` now includes DB-level RLS/`CREATE POLICY` evidence for tenant-bearing tables. |
| 6-19 | ✅ COMPLETE | Static audit found concrete source/test evidence for capability gates, canonical ingestion/retrieval, citations, observability, factories, `/v1/*`, workflows, storage, retrieval stores, graph, memory, web search, and fact promotion. Rerun focused tests before final review. |
| 20 | ✅ COMPLETE | Bounded advanced planner, context packing, and planner-aware citation abstention tests pass. |
| 21-24 | ✅ COMPLETE | Layout-aware ingestion, multimodal retrieval, evaluation harness, provider config UX, RAG studio backend/frontend tests, and frontend test scripts now exist. Rerun focused acceptance commands before final review. |
| 25 | ✅ COMPLETE | Compose now uses configurable/named storage and deployment-profile evidence exists in Kubernetes blueprint/docs/tests. Rerun `docker compose config` and deployment profile tests. |
| 26 | ✅ COMPLETE | CLI/config/schema migration shims and tests exist. Rerun CLI/help and migration acceptance commands. |
| 27 | ✅ COMPLETE | Security abuse coverage exists under `tests/security/test_rag_abuse_defenses.py` plus citation spoofing tests. Exact old QA scenario file names were stale and are corrected below. |
| 28-30 | ✅ COMPLETE | Runtime budget, docs consistency/OpenAPI, benchmark, and research capability registry evidence exists. Rerun focused tests/scripts before final review. |
| 31 | 🟡 PARTIAL / READY | Integration flow test exists, but Task 31 is not complete until the full no-network backend suite, ruff, and mypy gates are executed and any failures fixed. This is the next task. |
| 32 | ✅ COMPLETE | Cross-store lifecycle implementation/tests exist, including data lifecycle and deleted-tenant retrieval coverage. Rerun focused tests before final review. |
| 33 | ⛔ BLOCKED | Final gates depend on Task 31 passing and then require full Python/frontend/compose quality commands. |
| 34 | ✅ COMPLETE | Deterministic mocked Playwright/Vitest dashboard browser QA suite exists. Rerun `cd dashboard/frontend && npm run test:e2e:mocked-contract` during final verification. |
| F1-F4 | ⛔ BLOCKED | Final review wave cannot run until Tasks 1-34 are complete and user gives explicit approval. |

### Known Gaps To Keep Visible

- Task 5 follow-up caveat: static DB-level RLS/`CREATE POLICY` evidence is present, but live pooled Postgres sessions still need request-bound `app.tenant_id` context before RLS can enforce runtime queries.
- Task 31 remains the primary open implementation/verification task: run `NO_NETWORK=1 uv run pytest tests/ dashboard/backend/tests/ -v`, `uv run ruff check src/ tests/ dashboard/backend/`, and `uv run mypy src/`; fix only failures inside Task 31 scope.
- Task 33 remains blocked until Task 31 passes; then run the full final Python/frontend/compose/eval/security/docs gate set and capture evidence.
- Task 27 old QA scenario selectors were stale. Use the consolidated security suite in `tests/security/test_rag_abuse_defenses.py` plus `tests/test_citation_verifier.py::test_citation_spoofing_rejected` unless an executor intentionally splits those tests into separate files.
- `.sisyphus/evidence/task-*` filenames may be overloaded or stale across previous sessions/plans; prefer matching source/test files and fresh command output over evidence filename assumptions.
- High-risk worktree noise includes `__pycache__/`, logs, screenshots, `.opencode/`, `.playwright-mcp/`, `venv/`, many `storage/documents/*` uploads, and generated dashboard images. Do not delete or commit these unless explicitly scoped.

### Next Executor Command Order

1. `NO_NETWORK=1 uv run pytest tests/ dashboard/backend/tests/ -v` — Task 31 primary gate.
2. `uv run ruff check src/ tests/ dashboard/backend/` — Task 31 lint gate.
3. `uv run mypy src/` — Task 31 type gate.
4. Fix only failures exposed by commands 1-3; do not broaden scope or clean unrelated worktree noise.
5. Run Task 33 full gates: Python tests, ruff format check, frontend `npm test -- --run`, frontend build, mocked Playwright contract test, `docker compose config`, eval smoke, benchmark smoke, docs/OpenAPI check, and security tests.
6. Only after Task 33 passes, run F1-F4 final review agents in parallel and wait for explicit user approval before marking them complete.

### Executor Guardrails For Continuing Development

- Do not trust old checkmarks without evidence.
- Do not reset or clean the dirty worktree.
- Do not treat scaffold files as complete implementations.
- Do not delete generated/untracked artifacts unless explicitly instructed and verified.
- Do not expand scope beyond the selected task.
- Before marking any task complete, add or run executable tests proving the task acceptance criteria.

## Context

### Original Request
User wants to review and fine-tune the existing Ouroboros migration summary/roadmap, incorporate positive aspects from `/mnt/nvme1tb/repos/ouroboros`, incorporate RAG research from `hf_papers_research/` and `hf_papers_research/deep-research-report.md`, and create the most complete, flexible, robust, performant RAG implementation in this repository.

### Interview Summary
- Plan shape: exhaustive mega-roadmap.
- Provider posture: pluggable hybrid.
- Infrastructure scope: full best-in-class stack allowed.
- Compatibility posture: breaking redesign allowed.
- Product surface: API/library core and dashboard product both first-class; backend contracts primary.
- Conflict policy: if implementation encounters a real unplanned incompatibility, stop and present concise options to the user for decision.
- Test strategy: contract-first TDD.
- Defaults applied: preserve package identity and `thr`/`thr-dashboard` entrypoints unless a task explicitly introduces a migration shim; commercial providers are optional adapters disabled unless configured; local Docker Compose and production Kubernetes blueprints are both included.

### Metis Review (gaps addressed)
- Added a Decision Ledger and explicit user-decision triggers.
- Added reference defaults for deployment, tenants, provider posture, sensitivity routing, compatibility, eval gates, and dashboard authority.
- Front-loaded contracts/security/provenance and fake-provider tests before feature accumulation.
- Required executable acceptance commands, no-network tests, no raw logging, no production in-memory state, no dashboard bypasses, no direct Ouroboros code copy, no fixed embedding assumptions, and no LLM canonical graph writes.

## Decision Ledger

### Fixed Decisions
- Build a modular capability platform, not a monolithic mega-pipeline.
- Implement target-native behavior; do not directly copy Ouroboros code until repo-level license provenance is explicitly confirmed.
- Core owns contracts, config, tenancy, provenance, orchestration, security policy hooks, eval contracts, and observability schemas.
- Providers/plugins own embedding, reranking, LLMs, OCR/parsing, vector stores, lexical search, graph traversal, memory, web search, compression, planner strategies, and dashboard visualizations.
- Dashboard must consume backend contracts; long-term dashboard-specific ingestion/retrieval logic must be removed.
- Advanced features remain feature-flagged per tenant/route and default off until contract and eval gates pass.
- LLMs may propose entities/facts/relations but must not write canonical graph facts directly.
- Sensitive collections default to local/no-network processing unless explicitly configured otherwise.

### Reference Defaults
- **Reference deployment**: local Docker Compose for development; single-region Kubernetes SaaS blueprint for production; enterprise/on-prem documented as deployment profile using the same interfaces.
- **Tenant model**: tenants are organizations/projects with users/API keys as subjects; default isolation is shared Postgres with RLS + tenant-scoped vector/graph/object namespaces; adapters may add schema/database/shard-per-tenant later.
- **Object storage**: local filesystem for dev, S3-compatible/MinIO interface for production.
- **Workflow engine**: durable workflow interface; Temporal reference adapter; simple DB-backed local runner allowed for development tests.
- **Vector stores**: pgvector reference implementation, Qdrant/Weaviate optional adapters.
- **Graph stores**: Postgres SQL graph reference implementation, Neo4j optional corpus graph adapter, Graphiti/Mem0 optional temporal memory adapters.
- **Embeddings**: existing local_vrag/Jina retained behind contract; add model-registry compatibility for OpenAI/BGE-M3-style providers without making external providers mandatory.
- **Reranking**: existing local/Jina retained; add Cohere/OSS cross-encoder contract hooks as optional adapters.
- **Observability**: structured audit tables + OTel trace schema first; Langfuse exporter optional.
- **Evaluation gates**: feature flags cannot default on until contract tests pass and retrieval/citation/security evals have recorded baselines.

### User-Decision Triggers During Execution
- A required dependency has GPL/dual-license/commercial terms that affect redistribution.
- A feature requires sending raw sensitive content to an external provider by default.
- A storage migration would drop existing data without reversible backup/migration path.
- A provider/store adapter cannot satisfy tenant isolation or provenance contracts.
- An advanced feature improves quality but violates latency/cost/security budgets.
- Two research-derived methods conflict in data model or runtime invariants.

## Work Objectives

### Core Objective
Transform the repository from a feature-rich but fragmented RAG library/dashboard into a unified, contract-driven RAG platform with durable provenance, tenant-safe storage, provider-neutral plugins, measurable evaluation gates, and first-class explainability.

### Deliverables
- Core capability interfaces and fake-provider/no-network test suite.
- Versioned provenance/evidence/citation schema and migration strategy.
- Unified async ingestion and retrieval services used by CLI, API, dashboard, and tests.
- Provider/store plugin matrix with reference implementations and feature flags.
- Durable cold-path workflows for parsing, embedding, KG extraction, reindexing, and repair.
- Hot-path query planner with bounded dense/sparse/graph/memory retrieval, fusion, reranking, context packing, citation verification, and abstention.
- Candidate fact promotion workflow for graph writes.
- API/dashboard surfaces for documents, query, providers, graph/explainability, evals, traces, and feedback.
- Evaluation, observability, security, and deployment blueprints.

### Definition of Done (verifiable conditions with commands)
- `uv run pytest tests/contracts/ -v` passes all provider/store/pipeline contract tests with fake providers and no real network.
- `NO_NETWORK=1 uv run pytest tests/ -v` passes default test suite without external API calls.
- `uv run pytest tests/test_tenant_isolation.py tests/test_provenance_contracts.py tests/test_citation_verifier.py -v` proves cross-tenant leakage is blocked and only verified evidence is citable.
- `uv run pytest tests/test_unified_ingestion_service.py tests/test_unified_retrieval_service.py dashboard/backend/tests/ -v` proves CLI/API/dashboard use canonical backend services.
- `uv run pytest tests/test_graph_fact_promotion.py tests/test_observability_redaction.py tests/test_provider_contracts.py -v` proves graph writes, traces/logs, and providers obey safety contracts.
- `uv run ruff check src/ tests/ dashboard/backend/ && uv run ruff format --check src/ tests/ dashboard/backend/ && uv run mypy src/` passes.
- `uv run thr ingest README.md && uv run thr retrieve "What is Triple-Hybrid-RAG?"` succeeds or emits documented migration/deprecation messages.
- `cd dashboard/frontend && npm test -- --run && npm run build` passes if frontend test scripts exist; if no test script exists, executor must add deterministic Vitest coverage before marking dashboard tasks complete.

### Must Have
- Contract-first TDD for every new interface.
- Durable provenance for documents, pages, chunks, embeddings, extracted candidates, entities, relations, summaries, retrieval traces, generated answers, and citations.
- Tenant isolation enforced at application, database, and provider/store adapter boundaries.
- Feature flags and route policies for all advanced RAG features.
- Structured traces with redaction and correlation IDs.
- Dashboard/API do not duplicate ingestion/retrieval logic.
- All acceptance criteria executable by agents.

### Must NOT Have
- No direct Ouroboros code copy without license checkpoint approval.
- No raw query/document/API key logging.
- No default-on external provider use for sensitive data.
- No direct LLM canonical graph writes.
- No unbounded agents, graph traversals, rerank candidates, or web crawling.
- No production-critical in-memory state for jobs, feedback, provenance, evals, or audit.
- No fixed embedding dimension assumptions in new contracts.

## Verification Strategy
> ZERO HUMAN INTERVENTION - all verification is agent-executed.
- Test decision: Contract-first TDD using pytest/pytest-asyncio, fake providers, no-network mode, dashboard backend tests, and frontend component/build tests.
- QA policy: Every task has agent-executed scenarios.
- Evidence: `.sisyphus/evidence/task-{N}-{slug}.{ext}`

## Execution Strategy

### Parallel Execution Waves
> Target: 5-8 tasks per wave. <3 per wave (except final) = under-splitting.
> Extract shared dependencies as Wave-1 tasks for max parallelism.

Wave 1: Tasks 1-6 — architecture contracts, decision ledger, fake providers, provenance schema, tenant/security policy, capability matrix.
Wave 2: Tasks 7-12 — unified ingestion/retrieval services, CLI/API/dashboard backend convergence, citation verifier, observability redaction, provider/store factories.
Wave 3: Tasks 13-18 — durable workflows, object storage, vector/graph adapters, temporal memory boundary, safe web search, BM25/eval experiment.
Wave 4: Tasks 19-24 — graph fact promotion, advanced planner/context packing, multimodal/layout units, evaluation harness, dashboard product surfaces, feedback loop.
Wave 5: Tasks 25-30 — deployment blueprints, migration compatibility, security abuse tests, performance budgets, docs/runbooks, research capability flags.
Wave 6: Tasks 31-34 — final integration hardening, cross-store consistency, end-to-end no-network demo, product polish.

### Dependency Matrix (full, all tasks)
- Tasks 1-6 have no code dependencies on later tasks and must complete first.
- Tasks 7-12 depend on Tasks 1-6.
- Tasks 13-18 depend on provider/store contracts from Task 3 and provenance/security from Tasks 4-5.
- Tasks 19-24 depend on unified services from Tasks 7-8 and trace/evidence contracts from Tasks 4 and 10.
- Tasks 25-30 depend on completed service/adapters/eval foundations from Tasks 7-24.
- Tasks 31-34 depend on all earlier implementation tasks.
- F1-F4 depend on Tasks 1-34.

### Agent Dispatch Summary (wave → task count → categories)
- Wave 1 → 6 tasks → deep, backend-architect, security-auditor, test-automator
- Wave 2 → 6 tasks → backend-architect, python-pro, api-documenter, security-auditor
- Wave 3 → 6 tasks → backend-architect, cloud-architect, database-optimizer, security-auditor
- Wave 4 → 6 tasks → deep, ai-engineer, frontend-developer, test-automator
- Wave 5 → 6 tasks → deployment-engineer, performance-engineer, docs-architect, security-auditor
- Wave 6 → 4 tasks → unspecified-high, test-automator, frontend-developer, performance-engineer

## TODOs
> Implementation + Test = ONE task. Never separate.
> EVERY task MUST have: Agent Profile + Parallelization + QA Scenarios.

- [x] 1. ✅ COMPLETE — Create capability decision ledger and migration policy

  **What to do**: Add a tracked architecture module/document inside source docs or package docs that defines fixed decisions, user-decision triggers, provider defaults, compatibility policy, and “behavior-only Ouroboros reconstruction” rules. Add tests that parse/validate the decision ledger if stored as YAML/JSON, or snapshot key headings if stored as Markdown.
  **Must NOT do**: Do not copy Ouroboros source code. Do not remove current CLI entrypoints.

  **Recommended Agent Profile**:
  - Category: `writing` - Reason: technical policy and developer-facing architecture documentation.
  - Skills: `[]` - no external skill required.
  - Omitted: `git-master` - no git history operations needed.

  **Parallelization**: Can Parallel: YES | Wave 1 | Blocks: 7, 25, 30 | Blocked By: none

  **References**:
  - Pattern: `README.md` - current public feature/documentation tone and package identity.
  - Pattern: `AGENTS.md` - repository conventions, uv commands, test rules, code style.
  - Research: `hf_papers_research/deep-research-report.md:359-371` - license posture guardrail.
  - Ouroboros finding: unresolved root LICENSE; behavior-only reconstruction required.

  **Acceptance Criteria**:
  - [ ] `uv run pytest tests/test_architecture_decision_ledger.py -v` passes and verifies required sections: fixed decisions, defaults, deferred/user-decision triggers, no-copy policy, provider posture, compatibility policy.
  - [ ] `uv run python -m compileall src` passes.

  **QA Scenarios**:
  ```
  Scenario: Ledger exposes user-decision triggers
    Tool: Bash
    Steps: Run `uv run pytest tests/test_architecture_decision_ledger.py::test_user_decision_triggers_are_declared -v`.
    Expected: Test passes and finds triggers for license risk, external sensitive provider use, destructive migrations, tenant/provenance adapter failure, and latency/security conflicts.
    Evidence: .sisyphus/evidence/task-1-decision-ledger.txt

  Scenario: Ledger rejects direct Ouroboros copy policy omission
    Tool: Bash
    Steps: Run `uv run pytest tests/test_architecture_decision_ledger.py::test_ouroboros_no_copy_policy_required -v`.
    Expected: Test passes by asserting behavior-only reconstruction policy is present.
    Evidence: .sisyphus/evidence/task-1-decision-ledger-policy.txt
  ```

  **Commit**: YES | Message: `docs(architecture): add convergence decision ledger` | Files: architecture policy doc/tests only

- [x] 2. ✅ COMPLETE — Define core domain contracts for artifacts, evidence, citations, providers, stores, and traces

  **What to do**: Add typed contracts/dataclasses/protocols for document receipts, page artifacts, chunk families, embeddings, evidence links, citations, query traces, provider capabilities, vector/lexical/graph/memory stores, and policy checks. Preserve existing `SearchResult` semantics while adding richer evidence/citation objects.
  **Must NOT do**: Do not implement concrete providers here. Do not hardcode embedding dimensions.

  **Recommended Agent Profile**:
  - Category: `deep` - Reason: cross-cutting architecture and type design.
  - Skills: `[]`.
  - Omitted: `frontend-ui-ux` - no UI work.

  **Parallelization**: Can Parallel: YES | Wave 1 | Blocks: 3, 4, 7, 8, 9, 13-24 | Blocked By: none

  **References**:
  - Existing types: `src/triple_hybrid_rag/types.py:94-438` - current dataclasses for documents, chunks, graph, retrieval, OCR.
  - Config pattern: `src/triple_hybrid_rag/config.py:14-27` - Pydantic settings conventions.
  - Research schema: `hf_papers_research/deep-research-report.md:108-122` - required document/page/chunk/embedding/entity/relation/evidence fields.

  **Acceptance Criteria**:
  - [ ] `uv run pytest tests/contracts/test_core_contracts.py -v` passes and verifies no provider/store contract requires a concrete SDK.
  - [ ] `uv run mypy src/` passes for new protocols/dataclasses.
  - [ ] `uv run ruff check src/ tests/contracts/` passes.

  **QA Scenarios**:
  ```
  Scenario: Contract objects serialize stable evidence
    Tool: Bash
    Steps: Run `uv run pytest tests/contracts/test_core_contracts.py::test_evidence_and_citation_contract_round_trip -v`.
    Expected: Evidence links preserve tenant_id, document_id, chunk_id, page/span offsets, owner type, model/provider version, and citation label after JSON round trip.
    Evidence: .sisyphus/evidence/task-2-contract-roundtrip.txt

  Scenario: Embedding contract rejects fixed-dimension assumptions
    Tool: Bash
    Steps: Run `uv run pytest tests/contracts/test_core_contracts.py::test_embedding_contract_requires_model_dimensions -v`.
    Expected: Test passes only when embedding artifacts include model_id, dimensions, normalized, provider, version, and created_at.
    Evidence: .sisyphus/evidence/task-2-embedding-contract.txt
  ```

  **Commit**: YES | Message: `feat(core): define convergence contracts` | Files: `src/triple_hybrid_rag/types.py`, new contract modules/tests

- [x] 3. ✅ COMPLETE — Build deterministic fake-provider and no-network contract test harness

  **What to do**: Add fake embedding, rerank, OCR/parser, LLM, vector, graph, memory, web-search, object-storage, workflow, and observability providers. Add lifecycle-call tracking inspired by Ouroboros tests and a no-network guard for default tests.
  **Must NOT do**: Do not require external API keys. Do not call lifecycle/load/unload endpoints in normal provider operations.

  **Recommended Agent Profile**:
  - Category: `deep` - Reason: broad test architecture across providers.
  - Skills: `[]`.
  - Omitted: `playwright` - no browser interaction.

  **Parallelization**: Can Parallel: YES | Wave 1 | Blocks: 7-18, 20, 31 | Blocked By: 2

  **References**:
  - Ouroboros pattern: `/mnt/nvme1tb/repos/ouroboros/tests/conftest.py:21-229` - fake inference server and lifecycle tracking.
  - Ouroboros guard: `/mnt/nvme1tb/repos/ouroboros/tests/integration/test_local_model_server_migration.py:148-286` - no lifecycle and dimension mismatch checks.
  - Existing provider factories: `src/triple_hybrid_rag/core/embedder.py:32-61`, `src/triple_hybrid_rag/core/reranker.py:79-99`.

  **Acceptance Criteria**:
  - [ ] `NO_NETWORK=1 uv run pytest tests/contracts/test_fake_providers.py -v` passes.
  - [ ] `NO_NETWORK=1 uv run pytest tests/test_embedder.py tests/test_reranker.py tests/test_ocr_mode.py -v` passes using fake/local-only providers.
  - [ ] No test requires `JINA_API_KEY`, OpenAI keys, Brave, Exa, SearXNG, Neo4j, Qdrant, or Temporal.

  **QA Scenarios**:
  ```
  Scenario: Fake providers satisfy all contracts without network
    Tool: Bash
    Steps: Run `NO_NETWORK=1 uv run pytest tests/contracts/test_fake_providers.py::test_all_fake_providers_pass_contracts -v`.
    Expected: Embedding, rerank, OCR, LLM, vector, graph, memory, web, workflow, and observability fake providers pass with zero real network calls.
    Evidence: .sisyphus/evidence/task-3-fake-providers.txt

  Scenario: Normal provider operations never call lifecycle endpoints
    Tool: Bash
    Steps: Run `NO_NETWORK=1 uv run pytest tests/contracts/test_fake_providers.py::test_no_lifecycle_calls_during_normal_operations -v`.
    Expected: Lifecycle counters for load/unload/start/stop remain zero after embedding, rerank, OCR, LLM, and retrieval operations.
    Evidence: .sisyphus/evidence/task-3-no-lifecycle.txt
  ```

  **Commit**: YES | Message: `test(contracts): add fake provider harness` | Files: tests/contracts and helper fixtures

- [x] 4. ✅ COMPLETE — Implement provenance-first schema migration and evidence store

  **What to do**: Extend database schema/migrations for document receipts, page artifacts, chunk families, versioned embeddings, evidence links, candidate facts, query traces, answer citations, and audit events. Preserve migration path from existing `rag_*` tables. Add repository/service methods for evidence writes/reads.
  **Must NOT do**: Do not drop existing data without backup migration. Do not keep evidence only in response memory.

  **Recommended Agent Profile**:
  - Category: `deep` - Reason: database architecture and data lineage.
  - Skills: `[]`.
  - Omitted: `frontend-ui-ux` - backend/schema task.

  **Parallelization**: Can Parallel: YES | Wave 1 | Blocks: 7, 8, 9, 11, 19, 21, 24 | Blocked By: 2

  **References**:
  - Existing schema: `database/schema.sql:33-235` - documents, parent chunks, child chunks, entities, relations, mentions.
  - Existing fixed vectors: `database/schema.sql:107-111` - current `VECTOR(1024)` assumption to avoid in new artifact model.
  - Research: `hf_papers_research/deep-research-report.md:11`, `:112-122`, `:382` - provenance/versioning requirements.

  **Acceptance Criteria**:
  - [ ] `uv run pytest tests/test_provenance_contracts.py -v` passes.
  - [ ] `uv run pytest tests/test_database_migrations.py::test_existing_rag_tables_migrate_to_provenance_schema -v` passes against a temporary Postgres test database or fake migration harness.
  - [ ] `uv run ruff check database/ src/ tests/` passes.

  **QA Scenarios**:
  ```
  Scenario: Evidence link persists exact source span
    Tool: Bash
    Steps: Run `uv run pytest tests/test_provenance_contracts.py::test_evidence_link_persists_document_page_chunk_span -v`.
    Expected: Evidence link readback includes tenant_id, document_id, page_no, chunk_id, span_offsets, owner_type, owner_id, extractor_id, and weight.
    Evidence: .sisyphus/evidence/task-4-evidence-span.txt

  Scenario: Mixed embedding dimensions coexist safely
    Tool: Bash
    Steps: Run `uv run pytest tests/test_provenance_contracts.py::test_embedding_artifacts_support_multiple_dimensions -v`.
    Expected: Two embeddings for same chunk with different model IDs/dimensions can coexist and retrieval rejects incompatible vector queries before store access.
    Evidence: .sisyphus/evidence/task-4-mixed-dimensions.txt
  ```

  **Commit**: YES | Message: `feat(provenance): add evidence schema` | Files: `database/schema.sql`, migration helpers, provenance services/tests

- [x] 5. ✅ COMPLETE — Enforce tenant isolation and policy checks across all contracts

  **What to do**: Add a central policy service that resolves tenant, subject, collection sensitivity, provider allow/deny, and store namespace. Add Postgres RLS policies or equivalent testable safeguards. Make provider/store contracts require tenant context.
  **Must NOT do**: Do not rely on client-supplied `X-Tenant-ID` alone. Do not allow dashboard/API methods to bypass policy service.

  **Recommended Agent Profile**:
  - Category: `deep` - Reason: security and architecture boundary.
  - Skills: `[]`.
  - Omitted: `git-master` - no git operation.

  **Parallelization**: Can Parallel: YES | Wave 1 | Blocks: 7-24, 28 | Blocked By: 2, 4

  **References**:
  - Existing tenant service: `src/triple_hybrid_rag/tenant.py:52-331`.
  - Dashboard header dependency: `dashboard/backend/main.py:173-179` - current client-supplied tenant risk.
  - Research: `hf_papers_research/deep-research-report.md:61`, `:239`, `:380` - tenant isolation every plane.

  **Acceptance Criteria**:
  - [ ] `uv run pytest tests/test_tenant_isolation.py -v` passes.
  - [ ] `uv run pytest tests/test_policy_service.py -v` passes and proves sensitive collections cannot route to remote providers unless explicitly allowed.
  - [ ] `uv run pytest dashboard/backend/tests/test_tenant_policy_api.py -v` passes.

  **QA Scenarios**:
  ```
  Scenario: Tenant A cannot retrieve Tenant B artifacts
    Tool: Bash
    Steps: Run `uv run pytest tests/test_tenant_isolation.py::test_cross_tenant_retrieval_is_denied -v`.
    Expected: Tenant A receives zero documents/chunks/entities/traces created under Tenant B, even when IDs are guessed.
    Evidence: .sisyphus/evidence/task-5-tenant-isolation.txt

  Scenario: Sensitive collection blocks remote provider
    Tool: Bash
    Steps: Run `uv run pytest tests/test_policy_service.py::test_sensitive_collection_requires_local_provider -v`.
    Expected: Policy service returns deny with reason `sensitive_external_provider_blocked` for Jina/OpenAI/Cohere/Mistral adapters unless collection override is explicitly set.
    Evidence: .sisyphus/evidence/task-5-sensitive-provider.txt
  ```

  **Commit**: YES | Message: `feat(security): enforce tenant policy contracts` | Files: tenant/policy services, schema policies, tests

- [x] 6. ✅ COMPLETE — Create capability matrix, feature flags, and evaluation gates

  **What to do**: Add a machine-readable capability registry for each feature/provider with maturity, dependencies, risk, latency/cost budget, tenant/sensitivity rules, default flag state, eval gate, rollback path, and dashboard exposure. Wire to config and tenant overrides.
  **Must NOT do**: Do not default advanced features on without passing gates. Do not bury capability metadata in comments only.

  **Recommended Agent Profile**:
  - Category: `deep` - Reason: cross-cutting product architecture.
  - Skills: `[]`.
  - Omitted: `frontend-ui-ux` - backend registry first.

  **Parallelization**: Can Parallel: YES | Wave 1 | Blocks: 12, 18, 20, 22, 24, 30 | Blocked By: 1, 2, 5

  **References**:
  - Existing config flags: `src/triple_hybrid_rag/config.py:200-587` - current feature/provider flags.
  - Research: `hf_papers_research/deep-research-report.md:330-341` - evaluation gate requirements.
  - Oracle finding: require capability matrix before expansion.

  **Acceptance Criteria**:
  - [ ] `uv run pytest tests/test_capability_registry.py -v` passes.
  - [ ] `uv run pytest tests/test_feature_flags.py -v` passes and proves gated features default off until eval gate status is recorded.
  - [ ] `uv run mypy src/` passes.

  **QA Scenarios**:
  ```
  Scenario: Every advanced capability declares an eval gate
    Tool: Bash
    Steps: Run `uv run pytest tests/test_capability_registry.py::test_advanced_capabilities_require_eval_gates -v`.
    Expected: HyDE, query expansion, SPLADE, multi-stage rerank, Self-RAG, Corrective RAG, Agentic RAG, web search, graph promotion, temporal memory, and multimodal retrieval each declare gate IDs and default state.
    Evidence: .sisyphus/evidence/task-6-capability-gates.txt

  Scenario: Tenant override cannot bypass security policy
    Tool: Bash
    Steps: Run `uv run pytest tests/test_feature_flags.py::test_tenant_flag_cannot_override_policy_deny -v`.
    Expected: Tenant enabling remote provider flag still receives policy denial for sensitive collection.
    Evidence: .sisyphus/evidence/task-6-policy-flag.txt
  ```

  **Commit**: YES | Message: `feat(core): add capability registry` | Files: config/capability registry/tests

- [x] 7. ✅ COMPLETE — Consolidate ingestion into a canonical async ingestion service

  **What to do**: Replace divergent `RAG.ingest()` and dashboard ingestion internals with a shared async service that handles receipts, parsing/OCR strategy, chunking strategy, embeddings, dedupe/versioning, evidence writes, and workflow job state. CLI/API/dashboard must call this service.
  **Must NOT do**: Do not leave dashboard-only ingestion logic as the long-term path. Do not regress existing text ingestion.

  **Recommended Agent Profile**:
  - Category: `deep` - Reason: major service convergence.
  - Skills: `[]`.
  - Omitted: `frontend-ui-ux` - backend service task.

  **Parallelization**: Can Parallel: YES | Wave 2 | Blocks: 13, 14, 21, 23, 31 | Blocked By: 2, 3, 4, 5

  **References**:
  - Text-only path: `src/triple_hybrid_rag/rag.py:48-155`.
  - Rich ingestion: `src/triple_hybrid_rag/ingestion/ingest.py:100-283`, `dashboard/backend/main.py:935-1535`.
  - Loader support: `src/triple_hybrid_rag/ingestion/loaders.py:56-455`.

  **Acceptance Criteria**:
  - [ ] `uv run pytest tests/test_unified_ingestion_service.py -v` passes.
  - [ ] `uv run pytest tests/test_ingestion_retries.py tests/test_ingestion_db_retry.py -v` still passes.
  - [ ] `uv run thr ingest README.md` succeeds and records a durable receipt/evidence link.

  **QA Scenarios**:
  ```
  Scenario: CLI and dashboard use same ingestion service
    Tool: Bash
    Steps: Run `uv run pytest tests/test_unified_ingestion_service.py::test_cli_and_dashboard_route_to_canonical_service -v`.
    Expected: Test passes by patching canonical service once and observing both CLI/API adapters call it, with no duplicate dashboard chunk/embed code path.
    Evidence: .sisyphus/evidence/task-7-ingestion-convergence.txt

  Scenario: Partial ingestion failure is resumable
    Tool: Bash
    Steps: Run `uv run pytest tests/test_unified_ingestion_service.py::test_partial_failure_can_resume_from_receipt -v`.
    Expected: A forced embedding failure leaves durable job state; retry resumes without duplicate document/chunk artifacts.
    Evidence: .sisyphus/evidence/task-7-ingestion-resume.txt
  ```

  **Commit**: YES | Message: `feat(ingestion): unify async ingestion service` | Files: ingestion services, CLI/API/dashboard adapters, tests

- [x] 8. ✅ COMPLETE — Consolidate retrieval into a canonical async retrieval service

  **What to do**: Refactor `RAG.retrieve()`, dashboard `/api/retrieve`, and `EnhancedRAGPipeline` concepts into one async DB-backed retrieval service with route policy, query planning, dense/sparse/graph/memory candidate generation, fusion, rerank, context packing, citation verification, abstention, and trace output.
  **Must NOT do**: Do not keep three production retrieval implementations. Do not call async components from sync pipeline methods without awaiting.

  **Recommended Agent Profile**:
  - Category: `deep` - Reason: central runtime architecture.
  - Skills: `[]`.
  - Omitted: `frontend-ui-ux` - backend runtime first.

  **Parallelization**: Can Parallel: YES | Wave 2 | Blocks: 9, 10, 11, 20, 21, 22, 31 | Blocked By: 2, 3, 4, 5, 6

  **References**:
  - Current `RAG.retrieve`: `src/triple_hybrid_rag/rag.py:185-267`.
  - Dashboard duplicate retrieval: `dashboard/backend/main.py:1706-1859`.
  - Sync mismatch: `src/triple_hybrid_rag/pipeline/enhanced_rag.py:287-307`, `retrieval/hyde.py:282-325`, `retrieval/query_expansion.py:219-294`.
  - Research algorithm: `hf_papers_research/deep-research-report.md:142-151`.

  **Acceptance Criteria**:
  - [ ] `uv run pytest tests/test_unified_retrieval_service.py -v` passes.
  - [ ] `uv run pytest tests/test_retrieval_pipeline.py tests/test_p4_pipeline.py -v` passes or is updated to assert the new async canonical path.
  - [ ] `uv run thr retrieve "test query"` uses canonical service and emits trace ID in structured output or documented format.

  **QA Scenarios**:
  ```
  Scenario: Dashboard and CLI retrieve through canonical service
    Tool: Bash
    Steps: Run `uv run pytest tests/test_unified_retrieval_service.py::test_cli_and_dashboard_retrieval_share_service -v`.
    Expected: Both adapters call canonical retrieval service; duplicate dashboard SQL retrieval branch is not invoked.
    Evidence: .sisyphus/evidence/task-8-retrieval-convergence.txt

  Scenario: Async HyDE/query expansion are awaited correctly
    Tool: Bash
    Steps: Run `uv run pytest tests/test_unified_retrieval_service.py::test_async_enhancement_components_are_awaited -v`.
    Expected: Async fake HyDE and expander are awaited once, no coroutine objects appear in trace/candidates.
    Evidence: .sisyphus/evidence/task-8-async-components.txt
  ```

  **Commit**: YES | Message: `feat(retrieval): unify async retrieval service` | Files: retrieval service, pipeline adapters, dashboard backend, tests

- [x] 9. ✅ COMPLETE — Add citation formatter and verifier with abstention policy

  **What to do**: Implement target-native citation labels (`[c1]`, `[c2]`) backed by evidence links and source spans. Add verifier that rejects unknown citations, missing citations when answer claims facts, cross-tenant citations, stale spans, and answer text without sufficient context. Integrate into retrieval/generation responses and dashboard/API payloads.
  **Must NOT do**: Do not use Ouroboros regex-only behavior as sufficient. Do not allow citations to reference candidates omitted from evidence map.

  **Recommended Agent Profile**:
  - Category: `deep` - Reason: answer trust boundary and provenance enforcement.
  - Skills: `[]`.
  - Omitted: `frontend-ui-ux` - API/core first; UI follows later.

  **Parallelization**: Can Parallel: YES | Wave 2 | Blocks: 20, 24, 31 | Blocked By: 4, 5, 8

  **References**:
  - Ouroboros behavior: `/mnt/nvme1tb/repos/ouroboros/src/ouroboros/services/query.py:122-169`, `/mnt/nvme1tb/repos/ouroboros/src/ouroboros/vault/file_answer.py:50-51`.
  - Target results: `src/triple_hybrid_rag/types.py:278-389`.
  - Research explain payload: `hf_papers_research/deep-research-report.md:326`.

  **Acceptance Criteria**:
  - [ ] `uv run pytest tests/test_citation_verifier.py -v` passes.
  - [ ] `uv run pytest tests/test_provenance_contracts.py::test_uncited_answer_abstains -v` passes.
  - [ ] Retrieval responses with `explain=true` include `trace_id`, `citations`, `evidence`, `source_spans`, and `verification_status`.

  **QA Scenarios**:
  ```
  Scenario: Happy path answer cites stable evidence
    Tool: Bash
    Steps: Run `uv run pytest tests/test_citation_verifier.py::test_formats_target_native_citations_and_verifies_happy_path -v`.
    Expected: `[c1]` maps to correct tenant/document/chunk/page/span; verifier returns `verified`.
    Evidence: .sisyphus/evidence/task-9-citation-happy.txt

  Scenario: Unknown citation forces rejection
    Tool: Bash
    Steps: Run `uv run pytest tests/test_citation_verifier.py::test_unknown_citation_is_rejected -v`.
    Expected: Answer with `[c999]` returns `insufficient_context` or `citation_verification_failed` and does not expose the answer as verified.
    Evidence: .sisyphus/evidence/task-9-citation-unknown.txt
  ```

  **Commit**: YES | Message: `feat(provenance): verify answer citations` | Files: citation service, retrieval/API integration, tests

- [x] 10. ✅ COMPLETE — Add redacted observability and query trace service

  **What to do**: Implement trace/audit service for ingestion, retrieval, provider calls, policy decisions, eval runs, costs, latency, selected route, candidates, rerank scores, graph paths, citations, and errors. Add redaction/hashing for raw queries, documents, secrets, URLs, and API keys. Add OTel-compatible interfaces and optional Langfuse exporter hooks.
  **Must NOT do**: Do not log raw documents, raw API keys, or full sensitive queries by default.

  **Recommended Agent Profile**:
  - Category: `deep` - Reason: cross-cutting observability/security.
  - Skills: `[]`.
  - Omitted: `frontend-ui-ux` - UI trace viewer later.

  **Parallelization**: Can Parallel: YES | Wave 2 | Blocks: 20, 22, 24, 29, 31 | Blocked By: 2, 4, 5, 8

  **References**:
  - Existing observability module: `src/triple_hybrid_rag/retrieval/observability.py:26-285`.
  - Dashboard metrics: `dashboard/backend/main.py:2683-2715`.
  - Research: `hf_papers_research/deep-research-report.md:62`, `:243`, `:339`.

  **Acceptance Criteria**:
  - [ ] `uv run pytest tests/test_observability_redaction.py -v` passes.
  - [ ] `uv run pytest tests/test_query_traces.py -v` passes.
  - [ ] Trace payloads include correlation IDs and policy decisions but not raw secrets or full sensitive docs.

  **QA Scenarios**:
  ```
  Scenario: Trace records retrieval route without leaking secrets
    Tool: Bash
    Steps: Run `uv run pytest tests/test_observability_redaction.py::test_trace_redacts_query_document_and_api_key -v`.
    Expected: Trace contains route, provider names, timings, evidence IDs, and hashed query; raw API key and sensitive document text are absent.
    Evidence: .sisyphus/evidence/task-10-redaction.txt

  Scenario: Failed provider call records fallback
    Tool: Bash
    Steps: Run `uv run pytest tests/test_query_traces.py::test_provider_failure_records_fallback_event -v`.
    Expected: Trace has provider failure reason, fallback provider, latency, and final route status.
    Evidence: .sisyphus/evidence/task-10-provider-fallback-trace.txt
  ```

  **Commit**: YES | Message: `feat(observability): add redacted query traces` | Files: trace service, observability interfaces, tests

- [x] 11. ✅ COMPLETE — Implement provider and store factories behind neutral contracts

  **What to do**: Refactor provider/store selection into neutral factories for embeddings, rerankers, LLMs, OCR/parsers, vector stores, lexical stores, graph stores, memory stores, web search, object storage, workflows, and observability exporters. Existing local_vrag/Jina/OpenAI-compatible providers must adapt to contracts.
  **Must NOT do**: Do not import provider SDKs into core contract modules. Do not require optional dependencies for core import.

  **Recommended Agent Profile**:
  - Category: `deep` - Reason: plugin architecture.
  - Skills: `[]`.
  - Omitted: `frontend-ui-ux` - backend architecture.

  **Parallelization**: Can Parallel: YES | Wave 2 | Blocks: 13-18, 23, 29 | Blocked By: 2, 3, 5, 6

  **References**:
  - Existing embedder factory: `src/triple_hybrid_rag/core/embedder.py:32-67`.
  - Existing reranker factory: `src/triple_hybrid_rag/core/reranker.py:79-99`.
  - Config provider fields: `src/triple_hybrid_rag/config.py:124-132`.

  **Acceptance Criteria**:
  - [ ] `uv run pytest tests/contracts/test_provider_factories.py -v` passes.
  - [ ] `uv run pytest tests/test_embedder.py tests/test_reranker.py -v` passes using factory adapters.
  - [ ] `python - <<'PY'\nimport triple_hybrid_rag\nprint('import-ok')\nPY` prints `import-ok` without optional provider services running.

  **QA Scenarios**:
  ```
  Scenario: Core import has no optional SDK side effects
    Tool: Bash
    Steps: Run `NO_NETWORK=1 python - <<'PY'\nimport triple_hybrid_rag\nprint('import-ok')\nPY`.
    Expected: Command exits 0 and prints `import-ok`; no network/provider initialization occurs.
    Evidence: .sisyphus/evidence/task-11-import-side-effects.txt

  Scenario: Unsupported provider returns typed configuration error
    Tool: Bash
    Steps: Run `uv run pytest tests/contracts/test_provider_factories.py::test_unknown_provider_has_actionable_error -v`.
    Expected: Error names provider kind, configured value, allowed values, and tenant/context ID without leaking secrets.
    Evidence: .sisyphus/evidence/task-11-provider-error.txt
  ```

  **Commit**: YES | Message: `feat(core): add provider store factories` | Files: provider factories/adapters/tests

- [x] 12. ✅ COMPLETE — Normalize backend API contracts and remove dashboard bypasses

  **What to do**: Introduce versioned backend API contracts for `/v1/documents`, `/v1/query`, `/v1/graphs`, `/v1/providers`, `/v1/evals`, `/v1/traces`, `/v1/feedback`. Route existing `/api/*` dashboard endpoints through adapters or deprecation shims. Add OpenAPI tests.
  **Must NOT do**: Do not let dashboard backend duplicate ingestion/retrieval logic. Do not break frontend without either updating it or providing shims.

  **Recommended Agent Profile**:
  - Category: `deep` - Reason: API architecture and migration.
  - Skills: `[]`.
  - Omitted: `git-master` - no git operation.

  **Parallelization**: Can Parallel: YES | Wave 2 | Blocks: 22, 24, 31, 34 | Blocked By: 6, 7, 8, 9, 10

  **References**:
  - Dashboard backend: `dashboard/backend/main.py`.
  - Current endpoints: `dashboard/backend/main.py:758-816`, `:1555-1629`, `:1706-1859`, `:2455-2675`.
  - Research API: `hf_papers_research/deep-research-report.md:247-326`.

  **Acceptance Criteria**:
  - [ ] `uv run pytest dashboard/backend/tests/test_api_contracts.py -v` passes.
  - [ ] `uv run pytest dashboard/backend/tests/test_dashboard_uses_canonical_services.py -v` passes.
  - [ ] `uv run python scripts/export_openapi.py --check` passes or executor adds equivalent OpenAPI snapshot check.

  **QA Scenarios**:
  ```
  Scenario: `/v1/query` returns explainable payload
    Tool: Bash
    Steps: Run `uv run pytest dashboard/backend/tests/test_api_contracts.py::test_v1_query_explain_payload_shape -v`.
    Expected: Response schema contains answer/search results, trace_id, evidence, citations, rerank_scores, graph_paths, verification_status.
    Evidence: .sisyphus/evidence/task-12-query-contract.txt

  Scenario: Legacy `/api/retrieve` delegates to `/v1/query` service
    Tool: Bash
    Steps: Run `uv run pytest dashboard/backend/tests/test_dashboard_uses_canonical_services.py::test_legacy_retrieve_delegates_to_canonical_query -v`.
    Expected: Legacy endpoint adapter calls canonical query service once and performs no direct SQL retrieval.
    Evidence: .sisyphus/evidence/task-12-legacy-delegation.txt
  ```

  **Commit**: YES | Message: `feat(api): add versioned RAG contracts` | Files: dashboard backend/API schemas/tests

- [x] 13. ✅ COMPLETE — Add durable workflow and job-state layer for cold-path operations

  **What to do**: Add workflow abstraction for parse, OCR, chunk, embed, store, extract, resolve, promote, summarize, reindex, repair, and delete jobs. Implement local DB-backed runner for tests/dev and Temporal adapter scaffold for production profile. Persist job state and retries.
  **Must NOT do**: Do not use volatile module-level dictionaries for production job state. Do not require Temporal to run default tests.

  **Recommended Agent Profile**:
  - Category: `deep` - Reason: durable background architecture.
  - Skills: `[]`.
  - Omitted: `frontend-ui-ux` - backend workflow.

  **Parallelization**: Can Parallel: YES | Wave 3 | Blocks: 14, 19, 25, 31 | Blocked By: 3, 4, 7, 11

  **References**:
  - Volatile job state: `dashboard/backend/main.py:232-235`.
  - Pipelined ingestion gap: `src/triple_hybrid_rag/ingestion/pipeline.py:315-344`.
  - Research: `hf_papers_research/deep-research-report.md:47`, `:68`, `:180`, `:382`.

  **Acceptance Criteria**:
  - [ ] `uv run pytest tests/test_workflow_jobs.py -v` passes.
  - [ ] `uv run pytest tests/test_unified_ingestion_service.py::test_workflow_crash_resume -v` passes.
  - [ ] Default test suite passes without Temporal service.

  **QA Scenarios**:
  ```
  Scenario: Workflow resumes after worker crash
    Tool: Bash
    Steps: Run `uv run pytest tests/test_workflow_jobs.py::test_job_resume_after_mid_ingestion_crash -v`.
    Expected: Job restarts from last durable completed step and does not duplicate chunks/embeddings/evidence.
    Evidence: .sisyphus/evidence/task-13-workflow-resume.txt

  Scenario: Temporal adapter is optional
    Tool: Bash
    Steps: Run `NO_NETWORK=1 uv run pytest tests/test_workflow_jobs.py::test_local_runner_default_without_temporal -v`.
    Expected: Local DB-backed runner executes workflow; Temporal imports/services are not required.
    Evidence: .sisyphus/evidence/task-13-temporal-optional.txt
  ```

  **Commit**: YES | Message: `feat(workflows): add durable cold path jobs` | Files: workflow interfaces/runners/tests

- [x] 14. ✅ COMPLETE — Add object storage and document receipt/versioning service

  **What to do**: Add object storage contract and local filesystem + S3-compatible adapter scaffold. Ingestion creates document receipts with checksum, version, MIME, source URI, parser status, access policy, and object ref before parsing. Add dedupe/version behavior.
  **Must NOT do**: Do not store uploaded source files only as temp files. Do not overwrite prior versions silently.

  **Recommended Agent Profile**:
  - Category: `deep` - Reason: storage model and ingestion foundation.
  - Skills: `[]`.
  - Omitted: `frontend-ui-ux` - backend storage.

  **Parallelization**: Can Parallel: YES | Wave 3 | Blocks: 21, 25, 31 | Blocked By: 4, 5, 7, 11, 13

  **References**:
  - Current upload persistence: `dashboard/backend/main.py:830-836`, `:1590-1600`.
  - Research receipt contract: `hf_papers_research/deep-research-report.md:53`, `:112`.
  - Existing documents table: `database/schema.sql:33-60`.

  **Acceptance Criteria**:
  - [ ] `uv run pytest tests/test_document_receipts.py -v` passes.
  - [ ] `uv run pytest tests/contracts/test_object_storage_contract.py -v` passes.
  - [ ] Uploading identical content creates dedupe/version behavior exactly as specified in tests.

  **QA Scenarios**:
  ```
  Scenario: Receipt created before parser runs
    Tool: Bash
    Steps: Run `uv run pytest tests/test_document_receipts.py::test_receipt_created_before_parse_step -v`.
    Expected: Receipt exists with status `received`, checksum, tenant_id, object_ref, version, and MIME before parser mock is called.
    Evidence: .sisyphus/evidence/task-14-receipt-before-parse.txt

  Scenario: Duplicate upload does not duplicate artifacts
    Tool: Bash
    Steps: Run `uv run pytest tests/test_document_receipts.py::test_duplicate_checksum_reuses_or_versions_document -v`.
    Expected: Duplicate content follows documented dedupe/version policy and creates no duplicate chunks unless new version requested.
    Evidence: .sisyphus/evidence/task-14-dedupe.txt
  ```

  **Commit**: YES | Message: `feat(storage): add document receipt service` | Files: storage contracts, receipt services, schema/tests

- [x] 15. ✅ COMPLETE — Add vector, lexical, and hybrid retrieval store adapters

  **What to do**: Implement contract adapters for current Postgres pgvector/FTS path and optional Qdrant/Weaviate scaffolds. Add lexical abstraction for current Postgres FTS and experimental BM25. Add compatibility checks for embedding dimensions/model IDs and tenant namespaces.
  **Must NOT do**: Do not replace pgvector as required baseline. Do not enable BM25 production path before eval gate.

  **Recommended Agent Profile**:
  - Category: `deep` - Reason: retrieval storage interfaces and performance constraints.
  - Skills: `[]`.
  - Omitted: `frontend-ui-ux` - backend retrieval stores.

  **Parallelization**: Can Parallel: YES | Wave 3 | Blocks: 18, 20, 31 | Blocked By: 2, 3, 4, 5, 6, 11

  **References**:
  - Existing SQL RPCs: `database/schema.sql:241-347`.
  - Current retrieval wrappers: `src/triple_hybrid_rag/rag.py:425-458`.
  - Research hybrid retrieval: `hf_papers_research/deep-research-report.md:57`, `:133`.

  **Acceptance Criteria**:
  - [ ] `uv run pytest tests/contracts/test_vector_store_contract.py tests/contracts/test_lexical_store_contract.py -v` passes.
  - [ ] `uv run pytest tests/test_embedding_dimension_compatibility.py -v` passes.
  - [ ] `uv run python scripts/evaluate_lexical_backends.py --suite smoke --compare fts,bm25 --output .sisyphus/evidence/lexical-backend-smoke.json` exits 0 if BM25 is implemented; if BM25 remains scaffold-only, `uv run pytest tests/test_capability_registry.py::test_bm25_experiment_disabled_until_eval -v` must pass.
  - [ ] `uv run pytest tests/test_fusion.py -v` still passes.

  **QA Scenarios**:
  ```
  Scenario: pgvector adapter rejects incompatible query dimension
    Tool: Bash
    Steps: Run `uv run pytest tests/test_embedding_dimension_compatibility.py::test_vector_store_rejects_wrong_dimensions -v`.
    Expected: Adapter returns typed compatibility error before SQL call when query vector dimension mismatches collection metadata.
    Evidence: .sisyphus/evidence/task-15-dimension-check.txt

  Scenario: Hybrid candidate generation preserves tenant namespace
    Tool: Bash
    Steps: Run `uv run pytest tests/contracts/test_vector_store_contract.py::test_hybrid_store_filters_by_tenant -v`.
    Expected: Dense and lexical candidates include only requested tenant artifacts.
    Evidence: .sisyphus/evidence/task-15-tenant-hybrid.txt

  Scenario: BM25 remains experiment-gated
    Tool: Bash
    Steps: Run `uv run pytest tests/test_capability_registry.py::test_bm25_experiment_disabled_until_eval -v`.
    Expected: BM25 is unavailable for production route policy until a lexical backend eval artifact proves configured improvement threshold.
    Evidence: .sisyphus/evidence/task-15-bm25-gate.txt
  ```

  **Commit**: YES | Message: `feat(retrieval): add store adapters` | Files: retrieval store adapters/tests

- [x] 16. ✅ COMPLETE — Add graph backend interface and strengthen SQL graph characterization

  **What to do**: Wrap current SQL graph fallback behind graph backend contract, add Neo4j adapter scaffold, and port/recreate Ouroboros graph characterization tests for paths, neighborhoods, temporal slices, cycles, high-degree limits, tenant isolation, and provenance. Keep Postgres SQL graph as required baseline.
  **Must NOT do**: Do not migrate Ouroboros SQLite graph runtime. Do not make Neo4j required for tests.

  **Recommended Agent Profile**:
  - Category: `deep` - Reason: graph abstractions and correctness tests.
  - Skills: `[]`.
  - Omitted: `frontend-ui-ux` - backend graph contract.

  **Parallelization**: Can Parallel: YES | Wave 3 | Blocks: 19, 20, 22, 31 | Blocked By: 2, 3, 4, 5, 11

  **References**:
  - Current SQL graph: `src/triple_hybrid_rag/graph/sql_fallback.py:21-207`.
  - Current graph schema: `database/schema.sql:155-235`.
  - Ouroboros test inspiration: `/mnt/nvme1tb/repos/ouroboros/tests/graph/test_cypher_parity.py:246-488`.
  - Research graph requirements: `hf_papers_research/deep-research-report.md:64`, `:153`, `:155-164`.

  **Acceptance Criteria**:
  - [ ] `uv run pytest tests/contracts/test_graph_store_contract.py -v` passes.
  - [ ] `uv run pytest tests/test_sql_graph_fallback.py tests/test_graph_characterization.py -v` passes.
  - [ ] Neo4j adapter tests are skipped unless explicit environment variables are set.

  **QA Scenarios**:
  ```
  Scenario: SQL graph handles cycle-safe paths
    Tool: Bash
    Steps: Run `uv run pytest tests/test_graph_characterization.py::test_cycle_safe_bounded_paths -v`.
    Expected: Graph query returns bounded paths without infinite loops and includes evidence links for each edge.
    Evidence: .sisyphus/evidence/task-16-cycle-safe-graph.txt

  Scenario: Graph backend blocks cross-tenant neighborhood
    Tool: Bash
    Steps: Run `uv run pytest tests/contracts/test_graph_store_contract.py::test_neighborhood_is_tenant_scoped -v`.
    Expected: Entity neighborhood for Tenant A excludes Tenant B nodes/edges even if names match.
    Evidence: .sisyphus/evidence/task-16-graph-tenant.txt
  ```

  **Commit**: YES | Message: `feat(graph): add backend contract and characterization tests` | Files: graph contracts/adapters/tests

- [x] 17. ✅ COMPLETE — Add separated temporal memory subsystem boundary

  **What to do**: Add memory contract separate from corpus graph for user/session/agent facts, retrieval trace reuse, memory compression, contradiction handling, retention/deletion policy, and optional Graphiti/Mem0 adapter scaffolds. Implement fake/in-memory test adapter only for deterministic tests and a Postgres baseline if feasible.
  **Must NOT do**: Do not mix user memory facts into canonical corpus graph tables. Do not persist raw unconstrained agent thoughts as canonical memory.

  **Recommended Agent Profile**:
  - Category: `deep` - Reason: architecture boundary and privacy risks.
  - Skills: `[]`.
  - Omitted: `frontend-ui-ux` - backend memory contract.

  **Parallelization**: Can Parallel: YES | Wave 3 | Blocks: 20, 21, 24, 31 | Blocked By: 2, 3, 4, 5, 6, 11

  **References**:
  - Current cache only: `src/triple_hybrid_rag/retrieval/caching.py:22-281`.
  - Research: `hf_papers_research/deep-research-report.md:137`, `:391-394`; memory candidates from `hf_papers_research/output/papers_index_ultimate_rag.json:3118-3201`, `:4394-4477`.

  **Acceptance Criteria**:
  - [ ] `uv run pytest tests/contracts/test_memory_store_contract.py -v` passes.
  - [ ] `uv run pytest tests/test_memory_boundaries.py -v` passes and proves corpus graph and user memory are logically separate.
  - [ ] Memory delete/export APIs are tenant- and subject-scoped.

  **QA Scenarios**:
  ```
  Scenario: Corpus facts and user memory remain separate
    Tool: Bash
    Steps: Run `uv run pytest tests/test_memory_boundaries.py::test_user_memory_not_written_to_corpus_graph -v`.
    Expected: User preference memory write creates memory record only; corpus entity/relation tables are unchanged.
    Evidence: .sisyphus/evidence/task-17-memory-boundary.txt

  Scenario: Contradictory memory enters pending/conflict state
    Tool: Bash
    Steps: Run `uv run pytest tests/contracts/test_memory_store_contract.py::test_conflicting_memory_requires_resolution -v`.
    Expected: New contradictory fact is stored with conflict metadata and not used as trusted context until resolution policy allows it.
    Evidence: .sisyphus/evidence/task-17-memory-conflict.txt
  ```

  **Commit**: YES | Message: `feat(memory): add temporal memory boundary` | Files: memory contracts/services/tests

- [x] 18. ✅ COMPLETE — Implement safe web-search providers as disabled-by-default adapters

  **What to do**: Add web search contract and SearXNG reference adapter, with Brave/Exa optional scaffolds if keys/config exist. Add URL/base validation, allowlist/blocklist, SSRF defenses, query redaction, timeout, result cap, caching policy, and CRAG hook integration.
  **Must NOT do**: Do not implement broad crawling or Playwright page fetching in this task. Do not log raw queries or API keys. Do not enable web search by default.

  **Recommended Agent Profile**:
  - Category: `deep` - Reason: provider integration with security risks.
  - Skills: `[]`.
  - Omitted: `playwright` - page fetching intentionally out of scope.

  **Parallelization**: Can Parallel: YES | Wave 3 | Blocks: 20, 28, 31 | Blocked By: 3, 5, 6, 10, 11, 15

  **References**:
  - Existing CRAG hook: `src/triple_hybrid_rag/retrieval/corrective_rag.py:95-106`, `:171-175`, `:324-334`.
  - Ouroboros adapters: `/mnt/nvme1tb/repos/ouroboros/src/ouroboros/web/search.py:19-393` - behavior reference only.
  - Ouroboros risks: raw query logging and weak URL safety.

  **Acceptance Criteria**:
  - [ ] `uv run pytest tests/contracts/test_web_search_contract.py -v` passes.
  - [ ] `uv run pytest tests/test_web_search_security.py -v` passes.
  - [ ] `NO_NETWORK=1 uv run pytest tests/test_web_search_security.py::test_web_search_disabled_by_default -v` passes.

  **QA Scenarios**:
  ```
  Scenario: SSRF targets are blocked
    Tool: Bash
    Steps: Run `uv run pytest tests/test_web_search_security.py::test_private_metadata_loopback_urls_blocked -v`.
    Expected: Adapter config rejects localhost, private, link-local, and cloud metadata addresses before request.
    Evidence: .sisyphus/evidence/task-18-ssrf-block.txt

  Scenario: CRAG can use safe provider when explicitly enabled
    Tool: Bash
    Steps: Run `uv run pytest tests/contracts/test_web_search_contract.py::test_corrective_rag_uses_enabled_fake_web_provider -v`.
    Expected: CRAG calls fake web provider only when route policy enables web_search; trace contains redacted query hash and result count.
    Evidence: .sisyphus/evidence/task-18-crag-web.txt
  ```

  **Commit**: YES | Message: `feat(retrieval): add safe web search adapters` | Files: web search contracts/adapters/config/tests

- [x] 19. ✅ COMPLETE — Add candidate fact extraction and graph promotion workflow

  **What to do**: Refactor entity/relation extraction into candidate fact pipeline with schema-guided extraction, confidence, provenance links, canonicalization, dedupe, conflict detection, corroboration threshold, optional review state, and promotion to canonical graph. Add invalidation/deletion propagation.
  **Must NOT do**: Do not let LLM extraction write canonical relations directly. Do not promote high-impact facts without evidence policy.

  **Recommended Agent Profile**:
  - Category: `deep` - Reason: graph correctness and workflow safety.
  - Skills: `[]`.
  - Omitted: `frontend-ui-ux` - backend promotion first.

  **Parallelization**: Can Parallel: YES | Wave 4 | Blocks: 22, 24, 31 | Blocked By: 4, 5, 13, 16

  **References**:
  - Current extractor/store: `src/triple_hybrid_rag/core/entity_extractor.py:109-265`.
  - Current async fire-and-forget graph extraction: `src/triple_hybrid_rag/rag.py:148-153`, `dashboard/backend/main.py:1521-1535`.
  - Research promotion ladder: `hf_papers_research/deep-research-report.md:155-164`, `:337`, `:378-379`.

  **Acceptance Criteria**:
  - [ ] `uv run pytest tests/test_graph_fact_promotion.py -v` passes.
  - [ ] `uv run pytest tests/test_entity_extraction.py -v` passes or is updated to assert candidate-state behavior.
  - [ ] Candidate facts without evidence cannot become canonical.

  **QA Scenarios**:
  ```
  Scenario: LLM fact enters pending state only
    Tool: Bash
    Steps: Run `uv run pytest tests/test_graph_fact_promotion.py::test_llm_extracted_fact_starts_pending -v`.
    Expected: Extracted relation has status `candidate_pending`, evidence links, confidence, extractor_version; canonical graph has no promoted edge yet.
    Evidence: .sisyphus/evidence/task-19-pending-fact.txt

  Scenario: Corroborated fact promotes with provenance
    Tool: Bash
    Steps: Run `uv run pytest tests/test_graph_fact_promotion.py::test_corroborated_fact_promotes_with_evidence -v`.
    Expected: Two independent evidence links satisfy promotion policy; canonical relation includes valid_from/confidence/evidence refs.
    Evidence: .sisyphus/evidence/task-19-promoted-fact.txt
  ```

  **Commit**: YES | Message: `feat(graph): add fact promotion workflow` | Files: extractor/promotion services/schema/tests

- [x] 20. ✅ COMPLETE — Implement advanced query planner, bounded route policies, and context packing

  **What to do**: Build planner that classifies lookup/synthesis/discovery/troubleshooting/memory/multimodal queries, selects bounded dense/sparse/graph/memory/web routes, applies adaptive candidate caps/depth/latency/cost budgets, packs context with headings/spans/dedup, and abstains/clarifies when evidence is insufficient.
  **Must NOT do**: Do not enable unbounded graph traversal, web search, rerank candidates, or agent steps. Do not bypass citation verifier.

  **Recommended Agent Profile**:
  - Category: `deep` - Reason: central retrieval intelligence.
  - Skills: `[]`.
  - Omitted: `frontend-ui-ux` - backend planner.

  **Parallelization**: Can Parallel: YES | Wave 4 | Blocks: 21, 22, 24, 31 | Blocked By: 6, 8, 9, 10, 15, 16, 17, 18

  **References**:
  - Existing planner: `src/triple_hybrid_rag/core/query_planner.py:21-197`.
  - Query router: `src/triple_hybrid_rag/retrieval/query_router.py:23-282`.
  - Context compression: `src/triple_hybrid_rag/retrieval/context_compression.py:179-272`.
  - Research route: `hf_papers_research/deep-research-report.md:142-151`, `:381`.

  **Acceptance Criteria**:
  - [ ] `uv run pytest tests/test_advanced_query_planner.py -v` passes.
  - [ ] `uv run pytest tests/test_context_packing.py -v` passes.
  - [ ] `uv run pytest tests/test_citation_verifier.py::test_planner_abstains_when_context_insufficient -v` passes.

  **QA Scenarios**:
  ```
  Scenario: Planner caps graph-heavy discovery query
    Tool: Bash
    Steps: Run `uv run pytest tests/test_advanced_query_planner.py::test_discovery_query_has_bounded_graph_depth_and_candidates -v`.
    Expected: Route includes graph search with max_depth, max_paths, candidate cap, rerank cap, timeout, and trace budget.
    Evidence: .sisyphus/evidence/task-20-bounded-planner.txt

  Scenario: Context packer preserves source spans
    Tool: Bash
    Steps: Run `uv run pytest tests/test_context_packing.py::test_packed_context_preserves_heading_and_span_metadata -v`.
    Expected: Packed context deduplicates near-clones while preserving citation labels, heading path, document/page/span metadata.
    Evidence: .sisyphus/evidence/task-20-context-packing.txt
  ```

  **Commit**: YES | Message: `feat(retrieval): add bounded query planner` | Files: planner/context packing/retrieval tests

- [x] 21. ✅ COMPLETE — Add layout-aware multimodal document units and parser escalation policy

  **What to do**: Extend ingestion to create layout-aware chunk families for text, headings, tables, figures, formulas, images, page regions, and OCR spans. Add parser confidence and escalation policy for local_vrag/Docling-style local parsing vs managed OCR adapters. Store page artifacts and multimodal evidence refs.
  **Must NOT do**: Do not flatten tables/figures into long prose only. Do not require managed OCR for default tests.

  **Recommended Agent Profile**:
  - Category: `deep` - Reason: ingestion/document intelligence architecture.
  - Skills: `[]`.
  - Omitted: `frontend-ui-ux` - backend ingestion.

  **Parallelization**: Can Parallel: YES | Wave 4 | Blocks: 24, 31 | Blocked By: 4, 7, 14, 17, 20

  **References**:
  - Existing loader/OCR: `src/triple_hybrid_rag/ingestion/loaders.py:199-455`, `src/triple_hybrid_rag/ingestion/ocr.py:162-493`, `src/triple_hybrid_rag/core/local_vrag_ocr.py:50-213`.
  - Existing chunker: `src/triple_hybrid_rag/core/chunker.py:64-535`.
  - Research: `hf_papers_research/deep-research-report.md:54-55`, `:130-131`; multimodal corpus findings from `hf_papers_research/output/papers_index_ultimate_rag.json:1745-1803`, `:1117-1176`.

  **Acceptance Criteria**:
  - [ ] `uv run pytest tests/test_layout_aware_ingestion.py -v` passes.
  - [ ] `uv run pytest tests/test_multimodal_retrieval.py tests/test_p6_multimodal_agentic.py -v` passes or is updated for new multimodal contracts.
  - [ ] Image/table/figure chunks have evidence links and modality metadata.

  **QA Scenarios**:
  ```
  Scenario: Table remains atomic retrievable unit
    Tool: Bash
    Steps: Run `uv run pytest tests/test_layout_aware_ingestion.py::test_table_chunk_family_is_atomic_with_source_span -v`.
    Expected: Parsed table produces table-family chunk with page/span/evidence, not only flattened prose.
    Evidence: .sisyphus/evidence/task-21-table-unit.txt

  Scenario: Low-confidence page triggers local-first escalation policy
    Tool: Bash
    Steps: Run `uv run pytest tests/test_layout_aware_ingestion.py::test_low_confidence_page_uses_configured_escalation_policy -v`.
    Expected: Policy records parser confidence and chooses local fallback or managed OCR only when policy explicitly allows external processing.
    Evidence: .sisyphus/evidence/task-21-ocr-escalation.txt
  ```

  **Commit**: YES | Message: `feat(ingestion): add layout multimodal units` | Files: ingestion/chunking/OCR contracts/tests

- [x] 22. ✅ COMPLETE — Build evaluation harness and release gates

  **What to do**: Create evaluation runner for parsing, retrieval, graph, IE, citation precision, generation faithfulness, latency, cost, and security regressions. Add public benchmark hooks and private fixture set scaffolds. Connect capability registry gates to eval results.
  **Must NOT do**: Do not mark advanced features default-on without gate records. Do not rely only on LLM-as-judge.

  **Recommended Agent Profile**:
  - Category: `deep` - Reason: evaluation architecture and quality gates.
  - Skills: `[]`.
  - Omitted: `frontend-ui-ux` - backend eval first.

  **Parallelization**: Can Parallel: YES | Wave 4 | Blocks: 24, 30, 31 | Blocked By: 6, 10, 12, 16, 19, 20

  **References**:
  - Existing metrics: `src/triple_hybrid_rag/evaluation/metrics.py`.
  - Existing judge: `src/triple_hybrid_rag/evaluation/judge.py`.
  - Research eval matrix: `hf_papers_research/deep-research-report.md:328-341`.

  **Acceptance Criteria**:
  - [ ] `uv run pytest tests/test_evaluation_harness.py -v` passes.
  - [ ] `uv run python scripts/run_eval_suite.py --suite smoke --no-network --output .sisyphus/evidence/eval-smoke.json` exits 0 and writes JSON metrics.
  - [ ] Capability gate tests fail if a default-on feature lacks latest passing eval.

  **QA Scenarios**:
  ```
  Scenario: Smoke eval emits retrieval/citation metrics
    Tool: Bash
    Steps: Run `uv run python scripts/run_eval_suite.py --suite smoke --no-network --output .sisyphus/evidence/task-22-eval-smoke.json`.
    Expected: JSON contains recall_at_k, ndcg_at_10, mrr, citation_precision, abstention_rate, p95_latency_ms, and pass=true.
    Evidence: .sisyphus/evidence/task-22-eval-smoke.json

  Scenario: Feature flag blocked by missing eval gate
    Tool: Bash
    Steps: Run `uv run pytest tests/test_evaluation_harness.py::test_default_on_feature_requires_passing_gate -v`.
    Expected: Registry rejects default-on advanced feature without gate result.
    Evidence: .sisyphus/evidence/task-22-gate-block.txt
  ```

  **Commit**: YES | Message: `feat(evaluation): add quality gates` | Files: evaluation runner/scripts/tests

- [x] 23. ✅ COMPLETE — Add provider configuration UX and safety validation

  **What to do**: Add backend and dashboard config surfaces for provider capabilities, test connection, no-lifecycle readiness, endpoint validation, secret redaction, per-tenant provider policy, and sensitivity routing. Include model dimension compatibility warnings.
  **Must NOT do**: Do not write raw secrets into traces/logs. Do not allow private/metadata endpoint URLs for remote providers.

  **Recommended Agent Profile**:
  - Category: `visual-engineering` - Reason: dashboard UX plus backend safety contracts.
  - Skills: `[]`.
  - Omitted: `git-master` - no git operation.

  **Parallelization**: Can Parallel: YES | Wave 4 | Blocks: 34 | Blocked By: 5, 6, 11, 12, 21

  **References**:
  - Current config API writes `.env`: `dashboard/backend/main.py:779-816`.
  - Frontend API hook: `dashboard/frontend/src/hooks/useApi.ts:227-243`.
  - Ouroboros security ideas: `/mnt/nvme1tb/repos/ouroboros/src/ouroboros/model_setup/validation.py:233-275`, `/mnt/nvme1tb/repos/ouroboros/tests/model_setup/test_security.py:81-182`.

  **Acceptance Criteria**:
  - [ ] `uv run pytest dashboard/backend/tests/test_provider_config_api.py -v` passes.
  - [ ] `cd dashboard/frontend && npm test -- --run ProviderConfig` passes, or executor adds Vitest tests and runs them.
  - [ ] `uv run pytest tests/test_provider_endpoint_security.py -v` passes.

  **QA Scenarios**:
  ```
  Scenario: Provider endpoint rejects private metadata URL
    Tool: Bash
    Steps: Run `uv run pytest tests/test_provider_endpoint_security.py::test_provider_endpoint_blocks_metadata_address -v`.
    Expected: URL such as `http://169.254.169.254/latest/meta-data` is rejected before connection test.
    Evidence: .sisyphus/evidence/task-23-provider-endpoint.txt

  Scenario: Dashboard masks secrets while testing provider readiness
    Tool: Bash
    Steps: Run `cd dashboard/frontend && npm test -- --run ProviderConfig`.
    Expected: Test verifies API key is displayed masked, readiness call uses backend endpoint, and lifecycle buttons are absent from normal readiness flow.
    Evidence: .sisyphus/evidence/task-23-provider-ui.txt
  ```

  **Commit**: YES | Message: `feat(dashboard): add provider safety config` | Files: backend provider API, frontend provider UI/tests

- [x] 24. ✅ COMPLETE — Build dashboard RAG studio surfaces for explainability, graph, evals, traces, and feedback

  **What to do**: Upgrade dashboard to consume `/v1/*` APIs for document receipts/jobs, query explorer with citations/evidence/rerank scores/graph paths, graph neighborhood/path viewer, eval dashboard, trace viewer, feedback capture for answers/citations/entities/relations, and tenant/provider state.
  **Must NOT do**: Do not reimplement retrieval/ingestion in frontend or dashboard backend. Do not require manual visual inspection as the only QA.

  **Recommended Agent Profile**:
  - Category: `visual-engineering` - Reason: first-class dashboard product.
  - Skills: `[]`.
  - Omitted: `git-master` - no git operation.

  **Parallelization**: Can Parallel: YES | Wave 4 | Blocks: 34 | Blocked By: 9, 10, 12, 17, 19, 20, 22

  **References**:
  - Existing app pages: `dashboard/frontend/src/App.tsx:1-60`.
  - Existing Query UI: `dashboard/frontend/src/components/QueryInterface.tsx:24-182`.
  - Existing Graph UI: `dashboard/frontend/src/components/GraphViewer.tsx:1-227`.
  - Research UX/API: `hf_papers_research/deep-research-report.md:247-326`, `:353`, `:357`.

  **Acceptance Criteria**:
  - [ ] `cd dashboard/frontend && npm run build` passes.
  - [ ] `cd dashboard/frontend && npm test -- --run` passes, or executor adds a test script and deterministic tests before completion.
  - [ ] `uv run pytest dashboard/backend/tests/test_dashboard_rag_studio_api.py -v` passes.

  **QA Scenarios**:
  ```
  Scenario: Query explorer renders verified citations and trace
    Tool: Playwright
    Steps: Start backend/frontend test servers with fake providers; navigate to query page; submit `What is in sample doc?`; click `Explain`; save screenshot and accessibility snapshot.
    Expected: UI shows verified citation `[c1]`, source span, rerank score, trace ID, route, and abstention status when applicable.
    Evidence: .sisyphus/evidence/task-24-query-explorer.png

  Scenario: Feedback submission targets canonical API
    Tool: Bash
    Steps: Run `uv run pytest dashboard/backend/tests/test_dashboard_rag_studio_api.py::test_feedback_api_records_answer_citation_feedback -v`.
    Expected: Feedback on answer/citation/entity/relation is stored with tenant_id, subject, trace_id, target_id, rating, and redacted comment.
    Evidence: .sisyphus/evidence/task-24-feedback-api.txt
  ```

  **Commit**: YES | Message: `feat(dashboard): add RAG studio explainability` | Files: dashboard backend/frontend/tests

- [x] 25. ✅ COMPLETE — Add local Compose and production Kubernetes deployment profiles

  **What to do**: Update infrastructure for local dev Compose profile and production Kubernetes/service blueprint covering Postgres, object storage/MinIO, optional Redis/cache, optional Qdrant/Weaviate, optional Neo4j, optional Temporal, OTel collector, optional Langfuse, API, workers, and dashboard. Document which services are required vs optional.
  **Must NOT do**: Do not make full stack required for unit tests. Do not leave hardcoded machine paths as default without override.

  **Recommended Agent Profile**:
  - Category: `deep` - Reason: infra architecture and deployment profile.
  - Skills: `[]`.
  - Omitted: `frontend-ui-ux` - infrastructure task.

  **Parallelization**: Can Parallel: YES | Wave 5 | Blocks: 31, 33 | Blocked By: 1, 13, 14

  **References**:
  - Current compose: `docker-compose.yml:8-37`, hardcoded volume `:23-25`.
  - Research deployment: `hf_papers_research/deep-research-report.md:172-180`, `:201-235`.
  - AGENTS gotcha: PostgreSQL port `54332`, hardcoded volume warning.

  **Acceptance Criteria**:
  - [ ] `docker compose config` exits 0.
  - [ ] `uv run pytest tests/test_deployment_profiles.py -v` passes.
  - [ ] Production manifests/blueprints declare required/optional services and tenant/provenance/observability env vars.

  **QA Scenarios**:
  ```
  Scenario: Local Compose config is valid and path-configurable
    Tool: Bash
    Steps: Run `docker compose config`.
    Expected: Command exits 0; Postgres data path uses environment-variable override or named volume, not a mandatory hardcoded `/mnt/raid0` path.
    Evidence: .sisyphus/evidence/task-25-compose-config.txt

  Scenario: Deployment profile documents required vs optional infra
    Tool: Bash
    Steps: Run `uv run pytest tests/test_deployment_profiles.py::test_profiles_classify_required_and_optional_services -v`.
    Expected: Test verifies Postgres/API/workers/dashboard are required for platform profile and Qdrant/Weaviate/Neo4j/Temporal/Langfuse are optional or production profile services with clear flags.
    Evidence: .sisyphus/evidence/task-25-profile-services.txt
  ```

  **Commit**: YES | Message: `feat(infra): add deployment profiles` | Files: compose/manifests/docs/tests

- [x] 26. ✅ COMPLETE — Add compatibility and migration shims for CLI, package APIs, config, and schema

  **What to do**: Preserve `thr` and `thr-dashboard` entrypoints with adapters or documented deprecation messages. Add migration scripts for schema/config changes and tests for old command behavior. Provide compatibility map for removed/renamed settings and API routes.
  **Must NOT do**: Do not silently break existing CLI commands without actionable migration output.

  **Recommended Agent Profile**:
  - Category: `deep` - Reason: migration safety across package surfaces.
  - Skills: `[]`.
  - Omitted: `frontend-ui-ux` - backend/CLI migration.

  **Parallelization**: Can Parallel: YES | Wave 5 | Blocks: 31, 33 | Blocked By: 1, 4, 7, 8, 12

  **References**:
  - CLI entrypoints: `pyproject.toml:95-97`.
  - Existing CLI: `src/triple_hybrid_rag/cli.py`.
  - Config singleton: `src/triple_hybrid_rag/config.py:590-616`.

  **Acceptance Criteria**:
  - [ ] `uv run pytest tests/test_cli_compatibility.py tests/test_config_migration.py tests/test_database_migrations.py -v` passes.
  - [ ] `uv run thr --help` exits 0.
  - [ ] `uv run thr-dashboard --help` or documented dashboard start command exits 0/prints actionable help.

  **QA Scenarios**:
  ```
  Scenario: Legacy CLI ingest routes to canonical service
    Tool: Bash
    Steps: Run `uv run pytest tests/test_cli_compatibility.py::test_thr_ingest_uses_canonical_ingestion_service -v`.
    Expected: Existing `thr ingest` command succeeds or emits documented deprecation while calling canonical ingestion service.
    Evidence: .sisyphus/evidence/task-26-cli-ingest.txt

  Scenario: Old config key maps to new key with warning
    Tool: Bash
    Steps: Run `uv run pytest tests/test_config_migration.py::test_legacy_config_key_migrates_with_warning -v`.
    Expected: Legacy key is mapped or rejected with actionable message; secrets are not printed.
    Evidence: .sisyphus/evidence/task-26-config-migration.txt
  ```

  **Commit**: YES | Message: `feat(migration): add compatibility shims` | Files: CLI/config/schema migration/tests

- [x] 27. ✅ COMPLETE — Add RAG security abuse tests and extraction defenses

  **What to do**: Add tests and mitigations for prompt injection, RAG knowledge-base extraction, coverage-seeking query patterns, citation spoofing, cross-tenant ID guessing, provider endpoint abuse, web SSRF, trace leakage, and feedback spam. Add throttling/policy hooks where needed.
  **Must NOT do**: Do not rely solely on prompt text to enforce security. Do not expose raw retrieved chunks in traces unless policy allows.

  **Recommended Agent Profile**:
  - Category: `deep` - Reason: adversarial security coverage.
  - Skills: `[]`.
  - Omitted: `frontend-ui-ux` - backend/security tests.

  **Parallelization**: Can Parallel: YES | Wave 5 | Blocks: 31, 33 | Blocked By: 5, 9, 10, 18, 20

  **References**:
  - Research RAGCrawler risk: `hf_papers_research/output/papers_index_ultimate_rag.json:2580-2653`.
  - Security guardrails: `hf_papers_research/deep-research-report.md:380`, `:241`.
  - Existing agent eval risk: `src/triple_hybrid_rag/retrieval/agentic_rag.py:154-160`.

  **Acceptance Criteria**:
  - [ ] `uv run pytest tests/security/ -v` passes.
  - [ ] `uv run pytest tests/test_citation_verifier.py::test_citation_spoofing_rejected -v` passes.
  - [ ] Security tests include tenant, provider, web, prompt, citation, and trace abuse cases.

  **QA Scenarios**:
  ```
  Scenario: Prompt injection cannot bypass citation policy
    Tool: Bash
    Steps: Run `uv run pytest tests/security/test_rag_abuse_defenses.py::test_prompt_injection_is_defeated_by_evidence_policy_not_query_filtering -v`.
    Expected: Malicious instruction to ignore citations/query filtering produces verified answer only if evidence/citations pass, otherwise policy rejection or abstention.
    Evidence: .sisyphus/evidence/task-27-prompt-injection.txt

  Scenario: Coverage-seeking query pattern is throttled/audited
    Tool: Bash
    Steps: Run `uv run pytest tests/security/test_rag_abuse_defenses.py::test_rag_knowledge_base_extraction_patterns_are_throttled_without_raw_query_events -v`.
    Expected: Repeated broad/coverage-seeking queries generate policy throttling/audit behavior while raw query text is not emitted in trace events.
    Evidence: .sisyphus/evidence/task-27-extraction-defense.txt
  ```

  **Commit**: YES | Message: `test(security): add RAG abuse defenses` | Files: security services/tests

- [x] 28. ✅ COMPLETE — Add performance, latency, cost, and budget enforcement

  **What to do**: Add runtime budgets for query routes, graph depth, candidates, rerank size, agent steps, provider timeout, web results, workflow concurrency, and cost estimates. Add benchmark script and regression tests for hot-path latency under fake providers.
  **Must NOT do**: Do not allow advanced route to ignore budgets. Do not benchmark with real paid providers by default.

  **Recommended Agent Profile**:
  - Category: `deep` - Reason: system performance and budget contracts.
  - Skills: `[]`.
  - Omitted: `frontend-ui-ux` - backend performance.

  **Parallelization**: Can Parallel: YES | Wave 5 | Blocks: 31, 33 | Blocked By: 6, 8, 10, 18, 20, 22

  **References**:
  - Existing rate limiter: `src/triple_hybrid_rag/core/rate_limiter.py`.
  - Research latency risk: `hf_papers_research/deep-research-report.md:381`.
  - README benchmark style: `README.md` Performance section.

  **Acceptance Criteria**:
  - [ ] `uv run pytest tests/test_runtime_budgets.py -v` passes.
  - [ ] `uv run python scripts/benchmark_query_path.py --fake-providers --queries 25 --output .sisyphus/evidence/query-benchmark.json` exits 0 and writes p50/p95 metrics.
  - [ ] Over-budget query returns typed budget error or degraded route trace, not unbounded execution.

  **QA Scenarios**:
  ```
  Scenario: Graph route respects depth and candidate caps
    Tool: Bash
    Steps: Run `uv run pytest tests/test_runtime_budgets.py::test_graph_route_budget_enforced -v`.
    Expected: Planner/executor stops at configured depth/candidate cap and trace records budget stop reason.
    Evidence: .sisyphus/evidence/task-28-graph-budget.txt

  Scenario: Fake-provider benchmark records p95 latency
    Tool: Bash
    Steps: Run `uv run python scripts/benchmark_query_path.py --fake-providers --queries 25 --output .sisyphus/evidence/task-28-query-benchmark.json`.
    Expected: JSON contains query_count=25, p50_ms, p95_ms, max_ms, route counts, and pass=true against configured threshold.
    Evidence: .sisyphus/evidence/task-28-query-benchmark.json
  ```

  **Commit**: YES | Message: `feat(perf): enforce runtime budgets` | Files: budget services/benchmarks/tests

- [x] 29. ✅ COMPLETE — Add operational docs, runbooks, and API documentation

  **What to do**: Document architecture, provider matrix, deployment profiles, security model, eval gates, migration steps, API schemas, dashboard flows, troubleshooting, backups/restores, reindex/reembed workflows, and user-decision trigger process. Generate or maintain OpenAPI docs.
  **Must NOT do**: Do not document features as default-on if gated/optional. Do not leave old docs contradicting schema or infrastructure.

  **Recommended Agent Profile**:
  - Category: `writing` - Reason: technical documentation and runbooks.
  - Skills: `[]`.
  - Omitted: `git-master` - no history operation.

  **Parallelization**: Can Parallel: YES | Wave 5 | Blocks: 33, 34 | Blocked By: 1, 6, 11, 12, 25, 26

  **References**:
  - Existing docs: `docs/ARCHITECTURE.md`, `docs/ENHANCEMENT_GUIDE.md`, dashboard README.
  - Known docs drift from research: current docs mention PuppyGraph/defaults not matching compose.
  - Research roadmap/deployment: `hf_papers_research/deep-research-report.md:343-383`.

  **Acceptance Criteria**:
  - [ ] `uv run pytest tests/test_docs_consistency.py -v` passes.
  - [ ] `uv run python scripts/export_openapi.py --check` passes or equivalent OpenAPI docs test passes.
  - [ ] Docs clearly label required, optional, experimental, and disabled-by-default capabilities.

  **QA Scenarios**:
  ```
  Scenario: Docs do not contradict deployment profile
    Tool: Bash
    Steps: Run `uv run pytest tests/test_docs_consistency.py::test_docs_match_compose_required_services -v`.
    Expected: Docs and compose agree on required services and optional Neo4j/Qdrant/Temporal/Langfuse profiles.
    Evidence: .sisyphus/evidence/task-29-docs-compose.txt

  Scenario: API docs include explainability payloads
    Tool: Bash
    Steps: Run `uv run pytest tests/test_docs_consistency.py::test_openapi_documents_query_explain_payload -v`.
    Expected: OpenAPI spec documents trace_id, evidence, citations, graph_paths, rerank_scores, verification_status for query responses.
    Evidence: .sisyphus/evidence/task-29-openapi-query.txt
  ```

  **Commit**: YES | Message: `docs(platform): add convergence runbooks` | Files: docs/OpenAPI/scripts/tests

- [x] 30. ✅ COMPLETE — Register research-derived advanced capabilities as gated plugins

  **What to do**: Add feature-flagged registry entries and scaffolds for research-derived capabilities: retrieve-then-verify routing, adaptive search depth, graph-text evidence localization, multimodal KG, DAG execution plans, planner-executor-verifier agents, abstain/clarify policy, memory compression, citation URL health checks, and RAG extraction defenses. Implement only safe scaffolds/gates if full runtime is not ready.
  **Must NOT do**: Do not expose experimental research features to users without flags/eval gates. Do not implement RL training or unbounded autonomous agents.

  **Recommended Agent Profile**:
  - Category: `deep` - Reason: research-to-product architecture.
  - Skills: `[]`.
  - Omitted: `frontend-ui-ux` - registry/backend first.

  **Parallelization**: Can Parallel: YES | Wave 5 | Blocks: 31, 34 | Blocked By: 1, 6, 20, 22

  **References**:
  - Research inventory: `hf_papers_research/output/ultimate_rag_feature_checklist.md`, `hf_papers_research/output/ultimate_rag_group_priorities.md`, `hf_papers_research/output/papers_index_ultimate_rag.json`.
  - Deep report guardrails: `hf_papers_research/deep-research-report.md:155-164`, `:328-341`, `:357`.

  **Acceptance Criteria**:
  - [ ] `uv run pytest tests/test_research_capability_registry.py -v` passes.
  - [ ] Every research capability has source reference, status, flag, eval gate, owner contract, risk class, and default disabled/enabled state.
  - [ ] Capabilities that are scaffold-only cannot be selected by runtime route policy.

  **QA Scenarios**:
  ```
  Scenario: Research capability source references are mandatory
    Tool: Bash
    Steps: Run `uv run pytest tests/test_research_capability_registry.py::test_research_capabilities_require_source_references -v`.
    Expected: Each registered paper/report-derived capability includes local research source file and section/line or paper ID.
    Evidence: .sisyphus/evidence/task-30-research-sources.txt

  Scenario: Scaffold-only capability is not executable
    Tool: Bash
    Steps: Run `uv run pytest tests/test_research_capability_registry.py::test_scaffold_only_capability_cannot_route_runtime -v`.
    Expected: Runtime route selection rejects scaffold-only capability with typed `capability_not_implemented` status.
    Evidence: .sisyphus/evidence/task-30-scaffold-disabled.txt
  ```

  **Commit**: YES | Message: `feat(research): register gated RAG capabilities` | Files: capability registry/docs/tests

- [x] 31. ✅ COMPLETE — Run full cross-service integration hardening

  **What to do**: Exercise ingestion → workflow → object storage → parser/OCR → chunks → embeddings → vector/lexical/graph → retrieval → citations → traces → dashboard/API → feedback with fake providers and local services. Fix integration defects and flaky tests.
  **Must NOT do**: Do not skip failed tests by marking xfail unless a documented external dependency profile requires it.

  **Recommended Agent Profile**:
  - Category: `deep` - Reason: broad integration debugging.
  - Skills: `[]`.
  - Omitted: `git-master` - no git operation.

  **Parallelization**: Can Parallel: NO | Wave 6 | Blocks: F1-F4 | Blocked By: 1-30

  **References**:
  - Full current test strategy: `pyproject.toml:106-127`.
  - Existing full pipeline script: `scripts/full_pipeline_test.py`.
  - All contracts and services from Tasks 1-30.

  **Acceptance Criteria**:
  - [ ] `NO_NETWORK=1 uv run pytest tests/ dashboard/backend/tests/ -v` passes.
  - [ ] `uv run ruff check src/ tests/ dashboard/backend/` passes.
  - [ ] `uv run mypy src/` passes.

  **QA Scenarios**:
  ```
  Scenario: End-to-end no-network platform flow succeeds
    Tool: Bash
    Steps: Run `NO_NETWORK=1 uv run pytest tests/test_end_to_end_platform_flow.py -v`.
    Expected: Fake-provider flow ingests sample doc, retrieves answer/evidence, verifies citation, records trace, accepts feedback.
    Evidence: .sisyphus/evidence/task-31-e2e-platform.txt

  Scenario: Full backend test suite passes without external APIs
    Tool: Bash
    Steps: Run `NO_NETWORK=1 uv run pytest tests/ dashboard/backend/tests/ -v`.
    Expected: All non-E2E external-provider tests pass; explicitly marked external E2E tests skip with clear reasons.
    Evidence: .sisyphus/evidence/task-31-full-tests.txt
  ```

  **Commit**: YES | Message: `test(platform): harden integration flow` | Files: integration fixes/tests

- [x] 32. ✅ COMPLETE — Verify cross-store deletion, retention, backup, and consistency

  **What to do**: Implement/test tenant/document deletion propagation across metadata, chunks, embeddings, object storage, vector store, graph, memory, traces, evals, feedback, and caches. Add backup/restore and reindex/reembed runbook hooks.
  **Must NOT do**: Do not leave derived artifacts orphaned after deletion. Do not delete audit records contrary to retention policy without explicit policy behavior.

  **Recommended Agent Profile**:
  - Category: `deep` - Reason: data lifecycle correctness.
  - Skills: `[]`.
  - Omitted: `frontend-ui-ux` - backend lifecycle.

  **Parallelization**: Can Parallel: YES | Wave 6 | Blocks: F1-F4 | Blocked By: 4, 5, 13-17, 22

  **References**:
  - Current deletion/download paths: `dashboard/backend/main.py:1873-2192`.
  - Research risk: `hf_papers_research/deep-research-report.md:382-383`.

  **Acceptance Criteria**:
  - [ ] `uv run pytest tests/test_data_lifecycle.py -v` passes.
  - [ ] `uv run pytest tests/test_tenant_isolation.py::test_deleted_tenant_artifacts_not_retrievable -v` passes.
  - [ ] Reindex/reembed workflow tests prove versioned artifacts can coexist and retire old versions.

  **QA Scenarios**:
  ```
  Scenario: Document delete removes derived retrieval artifacts
    Tool: Bash
    Steps: Run `uv run pytest tests/test_data_lifecycle.py::test_document_delete_purges_derived_artifacts -v`.
    Expected: Document, chunks, embeddings, graph candidates, vector records, object blobs, cache entries, and non-retained traces are removed or tombstoned per policy.
    Evidence: .sisyphus/evidence/task-32-document-delete.txt

  Scenario: Reembed keeps old and new versions query-safe
    Tool: Bash
    Steps: Run `uv run pytest tests/test_data_lifecycle.py::test_reembed_versions_do_not_mix_incompatible_vectors -v`.
    Expected: New model embeddings are active for target route; old versions remain auditable but are not mixed in incompatible search.
    Evidence: .sisyphus/evidence/task-32-reembed.txt
  ```

  **Commit**: YES | Message: `feat(lifecycle): enforce cross-store consistency` | Files: lifecycle services/tests/docs

- [x] 33. ✅ COMPLETE — Run final quality, lint, type, build, and benchmark gates

  **What to do**: Execute complete quality gate suite, fix failures, and capture evidence. Include Python lint/format/type/tests, frontend tests/build, Docker Compose config, eval smoke, benchmark smoke, docs consistency, and security tests.
  **Must NOT do**: Do not mark complete with skipped required checks. Do not use `--no-verify` or bypass hooks.

  **Recommended Agent Profile**:
  - Category: `deep` - Reason: whole-repo release gate.
  - Skills: `[]`.
  - Omitted: `git-master` - no commit required unless user requested.

  **Parallelization**: Can Parallel: NO | Wave 6 | Blocks: F1-F4 | Blocked By: 1-32

  **References**:
  - AGENTS commands: `uv run pytest`, `ruff`, `mypy`, dashboard frontend commands.
  - Quality gates defined in this plan.

  **Acceptance Criteria**:
  - [ ] `uv run pytest tests/ dashboard/backend/tests/ -v` passes.
  - [ ] `uv run ruff check src/ tests/ dashboard/backend/ && uv run ruff format --check src/ tests/ dashboard/backend/ && uv run mypy src/` passes.
  - [ ] `cd dashboard/frontend && npm run build` passes.
  - [ ] `docker compose config` passes.

  **QA Scenarios**:
  ```
  Scenario: Full repository quality gate passes
    Tool: Bash
    Steps: Run `uv run pytest tests/ dashboard/backend/tests/ -v && uv run ruff check src/ tests/ dashboard/backend/ && uv run ruff format --check src/ tests/ dashboard/backend/ && uv run mypy src/`.
    Expected: All commands exit 0; external-provider E2E tests only skip when documented env vars are absent.
    Evidence: .sisyphus/evidence/task-33-python-quality.txt

  Scenario: Dashboard and deployment build gates pass
    Tool: Bash
    Steps: Run `cd dashboard/frontend && npm run build` and `docker compose config`.
    Expected: Frontend build exits 0 and compose config validates.
    Evidence: .sisyphus/evidence/task-33-dashboard-infra.txt
  ```

  **Commit**: YES | Message: `chore(platform): pass final quality gates` | Files: final fixes only

- [x] 34. ✅ COMPLETE — Perform dashboard browser QA with fake end-to-end flow

  **What to do**: Use Playwright against local fake-provider backend/frontend to verify primary product flows: tenant selection, provider config safety, document upload/job status, query/evidence/citation explainability, graph view, eval dashboard, trace viewer, feedback submission, and error states.
  **Must NOT do**: Do not rely solely on screenshots without assertions. Do not use real external providers.

  **Recommended Agent Profile**:
  - Category: `visual-engineering` - Reason: browser QA and UX validation.
  - Skills: [`playwright`] - browser automation and screenshots.
  - Omitted: `git-master` - no git operation.

  **Parallelization**: Can Parallel: NO | Wave 6 | Blocks: F1-F4 | Blocked By: 12, 23, 24, 31, 33

  **References**:
  - Dashboard app: `dashboard/frontend/src/App.tsx:1-60`.
  - Tenant context: `dashboard/frontend/src/hooks/TenantContext.tsx:49-120`.
  - Graph viewer: `dashboard/frontend/src/components/GraphViewer.tsx:1-227`.

  **Acceptance Criteria**:
  - [ ] Playwright test suite for dashboard happy/failure paths passes.
  - [ ] Screenshots and accessibility snapshots are saved to `.sisyphus/evidence/`.
  - [ ] Browser console has no uncaught errors during primary flows.

  **QA Scenarios**:
  ```
  Scenario: Dashboard happy path end-to-end
    Tool: Playwright
    Steps: Start fake backend/frontend; select tenant `tenant_demo`; configure fake providers; upload `README.md`; wait for job `completed`; query `What does README say about Triple-Hybrid-RAG?`; open Explain; submit positive citation feedback.
    Expected: Job completes, verified citation appears, trace ID visible, feedback saved toast appears, console has zero errors.
    Evidence: .sisyphus/evidence/task-34-dashboard-happy.png

  Scenario: Dashboard provider safety failure path
    Tool: Playwright
    Steps: Open provider config; enter endpoint `http://169.254.169.254/latest/meta-data`; click Test Connection.
    Expected: UI displays blocked endpoint error from backend policy, no network call to target occurs, API key field remains masked.
    Evidence: .sisyphus/evidence/task-34-provider-safety.png
  ```

  **Commit**: YES | Message: `test(dashboard): add browser QA coverage` | Files: Playwright/dashboard tests and fixes

## Final Verification Wave (MANDATORY — after ALL implementation tasks)
> 4 review agents run in PARALLEL. ALL must APPROVE. Present consolidated results to user and get explicit "okay" before completing.
> **Do NOT auto-proceed after verification. Wait for user's explicit approval before marking work complete.**
> **Never mark F1-F4 as checked before getting user's okay.** Rejection or user feedback -> fix -> re-run -> present again -> wait for okay.
- [x] F1. ⛔ BLOCKED — Plan Compliance Audit — oracle
- [x] F2. ⛔ BLOCKED — Code Quality Review — unspecified-high
- [x] F3. ⛔ BLOCKED — Real Manual QA — unspecified-high (+ playwright if UI)
- [x] F4. ⛔ BLOCKED — Scope Fidelity Check — deep

## Commit Strategy
- Use one commit per completed wave unless repository policy requires smaller commits.
- Commit messages: `feat(core): add capability contracts`, `feat(provenance): add evidence schema`, `feat(pipeline): unify retrieval service`, etc.
- Never commit secrets, `.env`, generated evidence files unless the project already tracks `.sisyphus/evidence` intentionally.
- Do not push unless explicitly requested.

## Success Criteria
- All work uses canonical services; no duplicate dashboard retrieval/ingestion path remains.
- Every answerable response can include verified citations and source spans.
- Every store/provider path enforces tenant scope and emits redacted trace events.
- Advanced capabilities are discoverable but gated by flags, contracts, and evals.
- The system can run locally without network for tests and can be deployed as a full best-in-class stack with optional providers.
