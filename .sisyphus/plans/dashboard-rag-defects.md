# Dashboard and RAG Defect Repair Plan

## TL;DR
> **Summary**: Fix five linked dashboard/RAG defects by proving and repairing source-of-truth ingestion, extraction, scoring, provenance, and UI/API contracts. The work is TDD-first and backend-contract-first: no dashboard placeholder may mask missing persisted data.
> **Deliverables**:
> - Entity extraction runs for file ingestion and repair paths, with visible success/failure stats.
> - Query Explorer distinguishes retrieval-only/not-run from generated answers and can render generated answers under a mocked provider.
> - Graph, rerank, and final scores propagate correctly and display non-zero values when produced.
> - Review Queue returns object facts for the active tenant, including object-filter matches.
> - Claims/Evidence surfaces persisted claims with linked evidence/citation data.
> - Deterministic pytest, Vitest, and Playwright regression coverage.
> **Effort**: Large
> **Parallel**: YES - 4 waves
> **Critical Path**: Task 1 → Task 2 → Tasks 3/4/5 → Task 8 → Final Verification Wave

## Context
### Original Request
Fix every single dashboard/RAG issue:
1. File ingestion shows blank entities extracted.
2. RAG Studio Query Explorer answer shows `NOT_RUN` / `No generated answer returned`.
3. Graph, rerank, and final scores show `0.000` always.
4. Review Queue is always empty of object facts.
5. Claims/Evidence is always empty.

### Interview Summary
- Test strategy: **TDD first**. Every task must add failing focused regressions before implementation.
- Schema scope: **additive-only**. New nullable columns/tables/indexes or schema updates are allowed; destructive migrations are not.
- Scope excludes dashboard redesign, provider replacement, broad retrieval algorithm replacement, and destructive data cleanup.
- Default applied: fixes must cover newly ingested files and provide an idempotent repair path for already-ingested documents using existing stored chunks; no destructive bulk rewrite.

### Metis Review (gaps addressed)
- Added contract inventory first to prevent backend/frontend drift.
- Added explicit guardrails against symptom-only UI fixes.
- Added deterministic no-external-key tests for each defect.
- Added edge cases for no-entity documents, extraction failure, legitimate zero scores, wrong tenant, missing evidence links, and no LLM provider.
- Added final end-to-end QA scenario covering upload → extraction → query → scores → Review Queue → Claims/Evidence.

## Work Objectives
### Core Objective
Repair the dashboard/RAG data pipeline so ingestion, retrieval, scoring, object fact review, and provenance evidence produce and display real contract-compliant data under deterministic local tests.

### Deliverables
- Shared ingestion extraction/repair seam that rehydrates stored chunks and persists entities, candidate facts, claims, and evidence links.
- Dashboard ingestion job/API response that exposes `entity_extraction_*` status/result/error fields.
- Correct Review Queue object-fact persistence/filtering/rendering for active tenant/status.
- Claims/Evidence API/UI hydration for linked evidence/citation data.
- Query Explorer generated/retrieval-only/not-run status semantics and UI copy.
- Score propagation and fallback contract for `scores` and `rerank_scores`.
- Updated TypeScript types and focused frontend tests.
- Regression commands and evidence artifacts for every task.

### Definition of Done (verifiable conditions with commands)
- `uv run pytest tests/test_entity_extraction.py tests/test_workflow_jobs.py tests/test_unified_ingestion_service.py -v` passes.
- `uv run pytest dashboard/backend/tests/test_ingestion_review_queue_api.py tests/test_claim_provenance_api.py dashboard/backend/tests/test_query_answer_synthesis.py dashboard/backend/tests/test_api_contracts.py -v` passes.
- `uv run pytest tests/test_retrieval_pipeline.py -v` passes with added score propagation coverage.
- `cd dashboard/frontend && npm test -- --run` passes.
- `cd dashboard/frontend && npm run build` passes.
- `cd dashboard/frontend && npm run test:e2e:mocked-contract` passes or, if the existing script is unavailable in the local environment, a Playwright mocked-contract command from `dashboard/frontend/package.json` is run and recorded with failure reason.
- Evidence files exist under `.sisyphus/evidence/` for each task.

### Must Have
- TDD-first focused regressions for all five defects.
- Tenant scoping in every DB/API test involving entities, facts, claims, or evidence.
- Explicit no-provider Query Explorer state; no fake generated answer.
- Explicit no-entity and extraction-failure UI/API states; no blank success display.
- Idempotent extraction repair for stored documents/chunks.
- Additive-only schema changes if needed.

### Must NOT Have (guardrails, AI slop patterns, scope boundaries)
- MUST NOT mark verification as successful when answer generation did not run.
- MUST NOT add frontend placeholders that make missing backend data look successful.
- MUST NOT bypass Review Queue promotion/rejection lifecycle by writing canonical graph relations directly during extraction.
- MUST NOT replace entity extraction, retrieval, rerank, or graph algorithms except for wiring/contract fixes required here.
- MUST NOT require OpenAI/Jina/local external API keys for regression tests.
- MUST NOT introduce destructive migrations or data deletion.
- MUST NOT redesign dashboard layout.

## Verification Strategy
> ZERO HUMAN INTERVENTION - all verification is agent-executed.
- Test decision: TDD using pytest + pytest-asyncio, FastAPI TestClient backend contract tests, Vitest/jsdom frontend tests, and Playwright mocked-contract QA.
- QA policy: Every task has agent-executed scenarios.
- Evidence: `.sisyphus/evidence/task-{N}-{slug}.{ext}`.

## Execution Strategy
### Parallel Execution Waves
> Target: 5-8 tasks per wave. <3 per wave (except final) = under-splitting.
> Extract shared dependencies as Wave-1 tasks for max parallelism.

Wave 1: Task 1 contract inventory and failing regression baseline.
Wave 2: Tasks 2, 4, 6, 7 backend/source-of-truth fixes after Task 1.
Wave 3: Tasks 3, 5, 8 frontend/API consumers and end-to-end fixture after required backend contracts exist.
Wave 4: Task 9 docs/schema contract polish and full verification prep.

### Dependency Matrix (full, all tasks)
- Task 1 blocks Tasks 2-9.
- Task 2 blocks Tasks 3, 4, 5, 8, 9.
- Task 3 blocked by Task 2; blocks Task 8.
- Task 4 blocked by Tasks 1-2; blocks Tasks 5 and 8.
- Task 5 blocked by Tasks 1-2 and benefits from Task 4; blocks Task 8.
- Task 6 blocked by Task 1; blocks Task 8.
- Task 7 blocked by Task 1; blocks Task 8.
- Task 8 blocked by Tasks 2-7.
- Task 9 blocked by Tasks 2-8.
- Final Verification Wave blocked by Tasks 1-9.

### Agent Dispatch Summary (wave → task count → categories)
- Wave 1 → 1 task → `deep`
- Wave 2 → 4 tasks → `deep`, `unspecified-high`
- Wave 3 → 3 tasks → `visual-engineering`, `unspecified-high`
- Wave 4 → 1 task → `writing`

## TODOs
> Implementation + Test = ONE task. Never separate.
> EVERY task MUST have: Agent Profile + Parallelization + QA Scenarios.

- [x] 1. Inventory affected contracts and add failing TDD baselines

  **What to do**: Encode the contract inventory in executable test names, fixtures, and test-local comments only; do not create a standalone inventory document. Add focused failing tests that capture current broken behavior for: ingestion extraction stats/result, Review Queue object facts, claims/evidence hydration, Query Explorer retrieval-only/generated status, and score propagation/display. Use existing test surfaces, adding tests to `tests/test_workflow_jobs.py`, `tests/test_unified_ingestion_service.py`, `dashboard/backend/tests/test_ingestion_review_queue_api.py`, `tests/test_claim_provenance_api.py`, `dashboard/backend/tests/test_query_answer_synthesis.py`, `dashboard/backend/tests/test_api_contracts.py`, `tests/test_retrieval_pipeline.py`, and relevant frontend tests under `dashboard/frontend/src/components/`.
  **Must NOT do**: Do not implement fixes in this task. Do not weaken existing tests. Do not add tests that require external API keys or live model providers.

  **Recommended Agent Profile**:
  - Category: `deep` - Reason: Cross-contract diagnosis and test design across backend, frontend, DB schema, and retrieval.
  - Skills: `[]` - No specialized skill required for test authoring.
  - Omitted: [`playwright`] - Browser automation is not needed until UI QA tasks.

  **Parallelization**: Can Parallel: NO | Wave 1 | Blocks: Tasks 2-9 | Blocked By: none

  **References** (executor has NO interview context - be exhaustive):
  - Pattern: `dashboard/backend/tests/test_query_answer_synthesis.py` - Backend tests already cover unconfigured retrieval-only, generated answers, verification failure, provider failure, and sensitive-collection denial.
  - Pattern: `dashboard/backend/tests/test_ingestion_review_queue_api.py` - Review Queue list/detail/action tests.
  - Pattern: `tests/test_claim_provenance_api.py` - Claim PUT/GET/list/link and candidate-fact attachment coverage.
  - Pattern: `dashboard/frontend/src/components/RagStudio.test.tsx` - RagStudio rendering tests for query response states and trace detail.
  - Pattern: `dashboard/frontend/src/components/ReviewQueue.test.tsx` - Review Queue empty/filter/detail/action rendering tests.
  - API/Type: `dashboard/frontend/src/types/index.ts:1-28` - Current frontend ingestion job contract lacks `entity_extraction_*` fields.
  - API/Type: `dashboard/frontend/src/types/index.ts:366-382` - `V1QueryResponse` contract.
  - Test infra: `pyproject.toml:106` and `dashboard/frontend/package.json:6` - pytest and frontend test entrypoints.

  **Acceptance Criteria** (agent-executable only):
  - [ ] New/updated tests fail before implementation with assertions matching the five defects.
  - [ ] `uv run pytest tests/test_workflow_jobs.py tests/test_unified_ingestion_service.py dashboard/backend/tests/test_ingestion_review_queue_api.py tests/test_claim_provenance_api.py dashboard/backend/tests/test_query_answer_synthesis.py dashboard/backend/tests/test_api_contracts.py tests/test_retrieval_pipeline.py -q` runs and records expected failing tests in `.sisyphus/evidence/task-1-contract-baseline.txt`.
  - [ ] `cd dashboard/frontend && npm test -- --run` runs and records expected failing frontend tests in `.sisyphus/evidence/task-1-contract-baseline-frontend.txt`.

  **QA Scenarios** (MANDATORY - task incomplete without these):
  ```
  Scenario: Baseline tests prove defects
    Tool: Bash
    Steps: Run the focused pytest command listed above and save output to .sisyphus/evidence/task-1-contract-baseline.txt.
    Expected: At least one new failing assertion per defect; failures must be precise, not broad import/setup failures.
    Evidence: .sisyphus/evidence/task-1-contract-baseline.txt

  Scenario: Frontend baseline proves UI contract gaps
    Tool: Bash
    Steps: Run `cd dashboard/frontend && npm test -- --run` and save output.
    Expected: New frontend assertions fail only for missing UI contract behavior; no unrelated snapshot/layout failures.
    Evidence: .sisyphus/evidence/task-1-contract-baseline-frontend.txt
  ```

  **Commit**: YES | Message: `test(rag): capture dashboard defect regressions` | Files: [focused test files only]

- [x] 2. Wire entity extraction into canonical file ingestion and idempotent repair

  **What to do**: Implement a shared post-canonical-ingestion extraction orchestration seam used by dashboard upload and CLI file ingestion. Rehydrate stored child chunks by tenant/document/chunk IDs, call `EntityRelationExtractor`/`GraphEntityStore.store()`, persist extraction status/result/error on ingestion jobs, and provide an idempotent repair path for already-ingested documents using existing stored chunks. Ensure extraction writes entities, entity mentions, candidate facts, claims, and evidence links; keep canonical graph relation creation reserved for review promotion.
  **Must NOT do**: Do not write `rag_relations` directly from extraction. Do not silently enable fallback extraction when `rag_entity_extraction_allow_fallback` is false. Do not duplicate facts/entities on repeated repair.

  **Recommended Agent Profile**:
  - Category: `deep` - Reason: Core backend orchestration across ingestion, DB rows, config, and provenance.
  - Skills: `[]` - No extra skill needed.
  - Omitted: [`playwright`] - Backend/data task.

  **Parallelization**: Can Parallel: NO | Wave 2 | Blocks: Tasks 3, 4, 5, 8, 9 | Blocked By: Task 1

  **References**:
  - Pattern: `src/triple_hybrid_rag/cli.py:24-92,157-180,200-369,422-439` - CLI ingest entrypoint and canonical service handoff.
  - Pattern: `src/triple_hybrid_rag/ingestion/service.py:29-45,52-65,149-166,191-306,432-563,623-742` - Canonical ingestion workflow, job state, receipts, evidence, and legacy ingestor delegation.
  - Pattern: `src/triple_hybrid_rag/ingestion/ingest.py:74-177,198-303,397-565` - Legacy load/OCR/chunk/embed/store flow returning chunk IDs/stats.
  - Pattern: `dashboard/backend/main.py:7009-7111` - Existing `_run_entity_extraction()` function.
  - Pattern: `dashboard/backend/main.py:7210-7357` - Dashboard `run_ingestion()` background pipeline.
  - Pattern: `dashboard/backend/main.py:4936` - Existing chunk sampling/rehydration reference from Oracle research.
  - API/Type: `src/triple_hybrid_rag/core/entity_extractor.py:120-169,176-307,310-381,384-520,676-1270` - Extraction, fallback, storage, candidate facts, claims, evidence links.
  - API/Type: `database/schema.sql:155-177,289-313,670-767,802-866,1011-1028` - Entity, mention, evidence, candidate fact, claim, claim link, workflow job tables.
  - Test: `tests/test_entity_extraction.py:65-380` - Store/fallback/ontology/candidate-fact behavior.
  - Test: `tests/test_workflow_jobs.py:840-920` - Entity extraction status persistence.
  - Test: `tests/test_unified_ingestion_service.py:181-272` - CLI/dashboard canonical ingestion convergence.

  **Acceptance Criteria**:
  - [ ] A fixture document with known entities/facts ingested through dashboard path produces nonzero rows in `rag_entities`, `rag_entity_mentions`, `rag_candidate_facts`, `rag_claims`, and `rag_evidence_links` for the tenant.
  - [ ] CLI `thr ingest` or its tested entrypoint invokes the same extraction orchestration when entity extraction is enabled.
  - [ ] Idempotent repair can be run twice for the same stored document without duplicate candidate facts/claims/evidence links.
  - [ ] No-entity input records explicit success with `0` entities, not blank/missing result.
  - [ ] Extraction failure records failed status/error and does not mark the ingestion job as fully successful extraction.
  - [ ] `uv run pytest tests/test_entity_extraction.py tests/test_workflow_jobs.py tests/test_unified_ingestion_service.py -v` passes.

  **QA Scenarios**:
  ```
  Scenario: Upload ingestion persists extraction output
    Tool: Bash
    Steps: Run focused pytest covering dashboard upload/canonical ingestion with a deterministic fixture document containing known entities and object facts.
    Expected: DB/API assertions show nonzero entity, mention, candidate fact, claim, and evidence-link rows for the same tenant.
    Evidence: .sisyphus/evidence/task-2-entity-ingestion.txt

  Scenario: Repair path is idempotent and failure-visible
    Tool: Bash
    Steps: Run focused pytest that executes extraction repair twice, then a provider-failure/no-fallback case.
    Expected: Duplicate count remains unchanged on second repair; failure status/error is recorded and surfaced.
    Evidence: .sisyphus/evidence/task-2-entity-repair-error.txt
  ```

  **Commit**: YES | Message: `fix(ingestion): run entity extraction for file ingestion` | Files: [ingestion orchestration, dashboard backend, CLI if needed, tests]

- [x] 3. Surface entity extraction status/results in dashboard ingestion UI

  **What to do**: Update backend ingestion job response and frontend TypeScript types to include `entity_extraction_status`, `entity_extraction_result`, and `entity_extraction_error`. Update `FileUpload` to render explicit states: pending/running, succeeded with count including zero, failed with error, and not enabled/configured when applicable. Preserve current layout; only adjust data contract and copy.
  **Must NOT do**: Do not keep using `job.result.entities` as the sole source of extraction truth. Do not render blank success when extraction has not run.

  **Recommended Agent Profile**:
  - Category: `visual-engineering` - Reason: Frontend state rendering plus API type alignment.
  - Skills: [`playwright`] - Needed for browser/manual QA evidence if UI flow is exercised.
  - Omitted: []

  **Parallelization**: Can Parallel: NO | Wave 3 | Blocks: Task 8 | Blocked By: Tasks 1-2

  **References**:
  - Pattern: `dashboard/frontend/src/hooks/useApi.ts:377-451` - Upload/status polling hook hitting `/api/ingest/upload` and ingestion job status routes.
  - Pattern: `dashboard/frontend/src/components/FileUpload.tsx:81-125,177-209,214-379` - File ingestion UI and current entity display.
  - API/Type: `dashboard/frontend/src/types/index.ts:1-28` - Current ingestion job type.
  - API/Type: `dashboard/backend/main.py:1178-1194,2309-2328,4809-4820` - Dashboard ingestion job model and upload/status routes.
  - Test: `tests/test_workflow_jobs.py:840-920` - Backend status persistence test.
  - Test: frontend tests adjacent to `FileUpload.tsx` or add one if none exists.

  **Acceptance Criteria**:
  - [ ] Backend job status JSON includes extraction status/result/error fields for pending, success-zero, success-nonzero, and failure states.
  - [ ] Frontend `IngestionJob` type includes the new fields.
  - [ ] FileUpload renders `0 entities` explicitly for no-entity success and an error state for extraction failure.
  - [ ] `cd dashboard/frontend && npm test -- --run` passes.
  - [ ] `cd dashboard/frontend && npm run build` passes.

  **QA Scenarios**:
  ```
  Scenario: Entity count renders after extraction success
    Tool: Playwright
    Steps: Use mocked backend route for upload/status returning `entity_extraction_status: succeeded` and `entity_extraction_result.entities: 3`; open dashboard upload UI.
    Expected: UI displays completed extraction with `3` entities and no blank entity field.
    Evidence: .sisyphus/evidence/task-3-entity-ui.png

  Scenario: No entities and failure are explicit
    Tool: Playwright
    Steps: Run mocked status once with succeeded/0 entities and once with failed/error text.
    Expected: UI displays `0 entities` for no-entity document and displays the configured error for failure.
    Evidence: .sisyphus/evidence/task-3-entity-ui-error.png
  ```

  **Commit**: YES | Message: `fix(dashboard): show entity extraction job status` | Files: [dashboard backend status contract if needed, frontend types/hooks/FileUpload/tests]

- [x] 4. Normalize and return object facts in Review Queue

  **What to do**: Fix candidate fact canonicalization/filtering so object facts written by extraction are returned by Review Queue for the active tenant and expected statuses. Normalize `canonical_subject`, `canonical_predicate`, and `canonical_object` consistently at write time and query time. Preserve pending/review/promote/reject lifecycle and tenant isolation. Add tests seeded at DB/API level and through the ingestion pipeline.
  **Must NOT do**: Do not show object facts from the wrong tenant. Do not make promoted/rejected facts appear in pending queue unless explicitly filtered. Do not bypass review promotion by creating canonical relations during extraction.

  **Recommended Agent Profile**:
  - Category: `deep` - Reason: DB/API lifecycle and tenant-scoped object-fact filtering.
  - Skills: `[]`
  - Omitted: [`playwright`] - UI consumer is covered in Task 8; backend/API source of truth first.

  **Parallelization**: Can Parallel: YES | Wave 2 | Blocks: Tasks 5, 8 | Blocked By: Tasks 1-2

  **References**:
  - Pattern: `src/triple_hybrid_rag/core/entity_extractor.py:988-1240` - `_insert_candidate_facts()` writes object values, canonical fields, claims, links.
  - Pattern: `dashboard/backend/main.py:5388-5430,5567-5599,5668-6262` - Review Queue API, payload shaping, transition/promote paths.
  - Pattern: `src/triple_hybrid_rag/graph/fact_promotion.py:18-86,291-372,461-476` - Lifecycle/canonicalization comparison.
  - API/Type: `database/schema.sql:699-770,846-919,993-1006,1187-1209` - Candidate fact, claim link, audit, indexes.
  - API/Type: `dashboard/frontend/src/types/index.ts:619-737` - Candidate-fact frontend contracts.
  - Test: `dashboard/backend/tests/test_ingestion_review_queue_api.py:214-413` - Queue list/detail/action tests.
  - Test: `tests/test_review_queue_tenant_isolation.py:40-96` - Tenant isolation.
  - Test: `dashboard/frontend/e2e/task40-review-real-backend-smoke.spec.ts:80-280` - Existing real-backend smoke pattern.

  **Acceptance Criteria**:
  - [ ] Seeded candidate fact with mixed-case object value is returned by `GET /v1/ingestion/review/candidate-facts?entity=<object>` for the correct tenant.
  - [ ] Wrong tenant receives no row or expected denial; no leakage.
  - [ ] Pending/default queue includes the expected new object fact status produced by extraction.
  - [ ] Promote/reject/supersede lifecycle still works and audit events remain intact.
  - [ ] `uv run pytest dashboard/backend/tests/test_ingestion_review_queue_api.py tests/test_review_queue_tenant_isolation.py -v` passes.

  **QA Scenarios**:
  ```
  Scenario: Object fact appears in queue by object filter
    Tool: Bash
    Steps: Run backend pytest that seeds `rag_candidate_facts` with subject `Alice`, predicate `works_at`, object `Acme Corp`, then calls the queue API with `entity=acme corp`.
    Expected: API returns the row with `object_value`/canonical object and linked claim metadata.
    Evidence: .sisyphus/evidence/task-4-object-facts.txt

  Scenario: Tenant and status filters remain strict
    Tool: Bash
    Steps: Run tenant isolation and lifecycle tests for pending, promoted, rejected, and wrong-tenant candidate facts.
    Expected: Only expected rows are visible; wrong tenant hidden; promoted/rejected excluded from default pending queue.
    Evidence: .sisyphus/evidence/task-4-object-facts-isolation.txt
  ```

  **Commit**: YES | Message: `fix(review): return normalized object facts` | Files: [entity extractor normalization, review queue backend, schema indexes if additive, tests]

- [x] 5. Hydrate Claims/Evidence from persisted links and frontend contracts

  **What to do**: Ensure claims created during extraction/repair include non-empty `evidence_ids` when source evidence exists and are linked through `rag_claim_links` to candidate facts and relevant owners. Update `/v1/provenance/claims` and document/source detail APIs as needed to return evidence spans/citations or explicit no-evidence state. Update Claims/Evidence UI to fetch/render linked evidence/citation data instead of always passing empty arrays. Keep empty evidence explicit, not silent.
  **Must NOT do**: Do not fabricate evidence text. Do not show evidence from another tenant. Do not crash on orphan/missing evidence links.

  **Recommended Agent Profile**:
  - Category: `unspecified-high` - Reason: Backend provenance hydration plus frontend rendering contracts.
  - Skills: [`playwright`] - Browser verification for Claims/Evidence UI.
  - Omitted: []

  **Parallelization**: Can Parallel: YES | Wave 3 | Blocks: Task 8 | Blocked By: Tasks 1-2, benefits from Task 4

  **References**:
  - Pattern: `src/triple_hybrid_rag/provenance.py:271-299,822-918,1156-1243` - Canonical evidence/claim/link persistence seam.
  - Pattern: `src/triple_hybrid_rag/core/entity_extractor.py:1168-1270` - Ingestion-time candidate claims/evidence link creation.
  - Pattern: `src/triple_hybrid_rag/retrieval/service.py:1033-1096` - Query explain evidence/citation generation and claim ID propagation.
  - Pattern: `dashboard/backend/main.py:4710-4767,5414-5528,5680-5730,6162-6410` - Claims endpoints, candidate-fact claim attachment, document detail.
  - API/Type: `database/schema.sql:669-919,1175-1227` - Evidence links, claims, claim links, claim chains.
  - API/Type: `dashboard/frontend/src/hooks/useApi.ts:758-821` - `useClaims()`, document/source detail calls.
  - API/Type: `dashboard/frontend/src/types/index.ts:85-121,181-210,645-702` - Claim/evidence/citation/document detail types.
  - Pattern: `dashboard/frontend/src/components/WorkflowShells.tsx:353-399` - Claims/Evidence page currently passes empty arrays.
  - Pattern: `dashboard/frontend/src/components/ClaimEvidenceInspector.tsx:68-188,205-259` - Claim/evidence display behavior.
  - Test: `tests/test_claim_provenance_api.py:236-272` - Backend provenance contracts.
  - Test: `dashboard/frontend/src/components/DashboardNavigation.test.tsx:121-130` - Claims route loading.
  - Test: `dashboard/frontend/src/components/Task53DashboardWorkbench.test.tsx:239-267` - Claims/source/RAG studio evidence rendering.

  **Acceptance Criteria**:
  - [ ] Seeded claim with evidence IDs returns evidence/citation details from claims or detail endpoint.
  - [ ] Candidate facts returned from Review Queue include attached claims and claim evidence references.
  - [ ] Claims/Evidence page renders claim text, evidence ID/source/chunk metadata, and citation/source details when present.
  - [ ] Missing evidence link renders explicit no-evidence state and does not crash.
  - [ ] `uv run pytest tests/test_claim_provenance_api.py dashboard/backend/tests/test_ingestion_review_queue_api.py -v` passes.
  - [ ] `cd dashboard/frontend && npm test -- --run` passes for Claims/Evidence tests.

  **QA Scenarios**:
  ```
  Scenario: Claims page renders linked evidence
    Tool: Playwright
    Steps: Mock or seed `/v1/provenance/claims` plus evidence/citation payloads; navigate to Claims/Evidence page.
    Expected: Claim row, evidence ID/source/chunk metadata, and citation details are visible and XSS-safe.
    Evidence: .sisyphus/evidence/task-5-claims-evidence.png

  Scenario: Orphan or missing evidence is explicit
    Tool: Bash
    Steps: Run backend pytest with claim evidence ID pointing to absent evidence link.
    Expected: API returns stable response with explicit empty/no-evidence state; frontend test renders no-evidence message.
    Evidence: .sisyphus/evidence/task-5-claims-evidence-missing.txt
  ```

  **Commit**: YES | Message: `fix(provenance): hydrate claims evidence in dashboard` | Files: [provenance/backend claims APIs, frontend types/hooks/components, tests]

- [x] 6. Correct Query Explorer answer generation and NOT_RUN semantics

  **What to do**: Preserve backend semantics that `verification_status: not_run` means verification did not run because generation was not `generated`. Add backend/frontend contract handling for two explicit states: retrieval-only/no-provider and generated/mocked-provider. Update RagStudio copy and status badge so users see retrieval-only/generation-not-configured instead of generic `No generated answer returned`. Ensure generated answer path returns answer text under mocked local/provider-free tests.
  **Must NOT do**: Do not fake an answer when no provider/generator is configured. Do not convert `not_run` into success. Do not require real LLM keys.

  **Recommended Agent Profile**:
  - Category: `visual-engineering` - Reason: Backend contract plus UI state/copy.
  - Skills: [`playwright`] - UI verification for Query Explorer.
  - Omitted: []

  **Parallelization**: Can Parallel: YES | Wave 2 | Blocks: Task 8 | Blocked By: Task 1

  **References**:
  - Pattern: `dashboard/frontend/src/hooks/useApi.ts:1089-1151` - `runQuery()` POSTs `/v1/query` with `explain: true`.
  - Pattern: `dashboard/frontend/src/components/RagStudio.tsx:262-295,500-514,578-606,1000-1024` - Status helper, request, answer fallback, trace rendering.
  - Pattern: `dashboard/backend/main.py:1479-1555,1604-1618,1628-1648,4174-4311,4231-4248,4267-4288` - Synthesis, generated status, verification not_run, query handler, metadata/trace propagation.
  - API/Type: `dashboard/frontend/src/types/index.ts:366-382` - `V1QueryResponse` fields.
  - Contract: `docs/api-reference.md:83-117` - `/v1/query` status semantics.
  - Test: `dashboard/backend/tests/test_query_answer_synthesis.py:269-422` - No-provider/generated/failure tests.
  - Test: `dashboard/backend/tests/test_api_contracts.py:435-477` - `not_run` contract.
  - Test: `dashboard/frontend/src/components/RagStudio.test.tsx:37-105,155-205` - UI regression tests.
  - Test: `dashboard/frontend/src/components/Task22CanonicalContracts.test.tsx:69-118` - Query request contract.

  **Acceptance Criteria**:
  - [ ] No-provider query returns retrieval-only/no-generation state with `verification_status: not_run` and explanatory metadata.
  - [ ] Mocked generator query returns non-empty answer, `answer_status: generated`, and appropriate verification status.
  - [ ] RagStudio renders retrieval-only/generation-not-configured copy instead of generic `No generated answer returned` for no-provider responses.
  - [ ] RagStudio renders generated answer text for mocked provider responses.
  - [ ] `uv run pytest dashboard/backend/tests/test_query_answer_synthesis.py dashboard/backend/tests/test_api_contracts.py -v` passes.
  - [ ] `cd dashboard/frontend && npm test -- --run` passes for RagStudio tests.

  **QA Scenarios**:
  ```
  Scenario: Retrieval-only state is explicit
    Tool: Playwright
    Steps: Mock `/v1/query` with retrieval-only response, empty answer, `generation_status: retrieval_only`, `verification_status: not_run`; submit query in RagStudio.
    Expected: UI states generation did not run / retrieval-only, does not label verification as success, and does not show generic fallback as the primary answer.
    Evidence: .sisyphus/evidence/task-6-query-retrieval-only.png

  Scenario: Mocked generated answer renders
    Tool: Playwright
    Steps: Mock `/v1/query` with non-empty answer and generated metadata; submit query in RagStudio.
    Expected: Answer text visible; status badge reflects generated/verification state; trace detail remains consistent.
    Evidence: .sisyphus/evidence/task-6-query-generated.png
  ```

  **Commit**: YES | Message: `fix(query): clarify retrieval-only answer state` | Files: [backend query contract if needed, RagStudio/types/tests]

- [x] 7. Preserve and display graph/rerank/final scores correctly

  **What to do**: Fix backend score propagation so `final_score` and channel scores are preserved through parent expansion and serialization. Define contract for missing vs legitimate zero scores: backend should use `null`/absence or explicit metadata for unavailable channel scores where possible, and frontend should only fall back from `search_results[].scores` to `rerank_scores` when the score source is missing/unavailable, not when all sources legitimately equal zero. Update QueryInterface and RagStudio to use the same score resolver.
  **Must NOT do**: Do not blindly treat all `0.0` values as missing. Do not change ranking algorithm weights except to preserve existing computed values. Do not hide score columns.

  **Recommended Agent Profile**:
  - Category: `deep` - Reason: Retrieval scoring model, API serialization, and UI display contract.
  - Skills: `[]`
  - Omitted: [`playwright`] - Browser spot check covered in Task 8.

  **Parallelization**: Can Parallel: YES | Wave 2 | Blocks: Task 8 | Blocked By: Task 1

  **References**:
  - API/Type: `src/triple_hybrid_rag/types.py` - `SearchResult` defaults score fields to `0.0`/`None`.
  - Pattern: `src/triple_hybrid_rag/core/fusion.py:137` - Fusion seeds `final_score = rrf_score`.
  - Pattern: `src/triple_hybrid_rag/retrieval/service.py:621` - Parent expansion copies some scores but not `final_score` per Oracle.
  - Pattern: `src/triple_hybrid_rag/retrieval/service.py` - Canonical retrieval builds/finalizes score-bearing results and sets rerank/final scores.
  - Pattern: `src/triple_hybrid_rag/retrieval/multi_stage_rerank.py` - Multi-stage rerank writes `rerank_score` and recalibrates `final_score`.
  - Pattern: `src/triple_hybrid_rag/graph/backends.py` - Graph retrieval assigns graph/final/RRF scores.
  - Pattern: `dashboard/backend/main.py` - `/v1/query` serializes nested `scores` and separate `rerank_scores`; `/api/retrieve` flattens/defaults missing values.
  - API/Type: `dashboard/frontend/src/types/index.ts` - `V1SearchResult`, `V1QueryResponse`, `rerank_scores` contracts.
  - Pattern: `dashboard/frontend/src/components/RagStudio.tsx` - Current `??` fallback blocks fallback from numeric zero.
  - Pattern: `dashboard/frontend/src/components/QueryInterface.tsx` - Displays scores directly from `result.scores` without `rerank_scores` fallback.
  - Test: `dashboard/backend/tests/test_api_contracts.py` - API scoring contract tests.
  - Test: `dashboard/frontend/src/components/RagStudio.test.tsx` - Non-zero score rendering coverage.
  - Test: `dashboard/frontend/src/components/Task22CanonicalContracts.test.tsx` - Query UI wiring and score-shaped responses.

  **Acceptance Criteria**:
  - [ ] Parent-expanded result with nonzero `rrf_score` preserves nonzero `final_score` in API serialization.
  - [ ] Nonzero `rerank_scores.final_score`/`score` render as `0.730`-style values when result-level score is missing/unavailable.
  - [ ] Legitimate all-zero score case still renders `0.000` with no false fallback.
  - [ ] QueryInterface and RagStudio use consistent score resolution.
  - [ ] `uv run pytest tests/test_retrieval_pipeline.py dashboard/backend/tests/test_api_contracts.py -v` passes.
  - [ ] `cd dashboard/frontend && npm test -- --run` passes for score rendering tests.

  **QA Scenarios**:
  ```
  Scenario: Nonzero final/rerank scores survive API and UI
    Tool: Bash
    Steps: Run focused retrieval/backend/frontend tests with fixture scores: graph 0.42, rerank 0.81, final 0.73.
    Expected: API returns nonzero values; UI tests assert rendered `0.420`, `0.810`, `0.730`.
    Evidence: .sisyphus/evidence/task-7-scores.txt

  Scenario: Legitimate zero stays zero
    Tool: Bash
    Steps: Run focused test where all score sources are explicitly zero/available.
    Expected: UI renders `0.000` and does not substitute unrelated rerank payload.
    Evidence: .sisyphus/evidence/task-7-scores-zero.txt
  ```

  **Commit**: YES | Message: `fix(retrieval): preserve score fields for dashboard` | Files: [retrieval service/scoring serializers, frontend score resolver/components, tests]

- [x] 8. Add deterministic end-to-end dashboard/RAG regression flow

  **What to do**: Add or update a mocked-contract Playwright flow that covers the full user-visible path: upload fixture document, observe extraction status/count, run Query Explorer query, verify retrieval-only or generated answer state, verify nonzero score display, verify Review Queue object fact, and verify Claims/Evidence evidence/citation rendering. Use deterministic backend mocks or seeded local backend routes; do not require live external providers.
  **Must NOT do**: Do not require manual visual inspection. Do not depend on external API keys. Do not broaden into unrelated dashboard pages.

  **Recommended Agent Profile**:
  - Category: `visual-engineering` - Reason: Browser-level dashboard contract flow.
  - Skills: [`playwright`] - Required for browser automation.
  - Omitted: []

  **Parallelization**: Can Parallel: NO | Wave 3 | Blocks: Task 9 | Blocked By: Tasks 2-7

  **References**:
  - Pattern: `dashboard/frontend/e2e/task34-mocked-dashboard-contract.spec.ts:1` - Existing mocked dashboard contract e2e pattern.
  - Pattern: `dashboard/frontend/e2e/task40-review-real-backend-smoke.spec.ts:80-280` - Real-backend Review Queue seed/approve/reject/promote pattern.
  - Pattern: `dashboard/frontend/src/components/Task53DashboardWorkbench.test.tsx:207-267` - Dashboard workbench query/claims/source detail coverage.
  - Pattern: `dashboard/frontend/playwright.config.ts:13` - Playwright config and trace behavior.
  - Pattern: `dashboard/frontend/package.json:6` - Test/e2e command scripts.

  **Acceptance Criteria**:
  - [ ] Playwright mocked-contract flow passes and records screenshot/trace evidence.
  - [ ] Flow asserts entity extraction status/count, not just page load.
  - [ ] Flow asserts Query Explorer answer state and score text.
  - [ ] Flow asserts object fact row and claim/evidence/citation content.
  - [ ] `cd dashboard/frontend && npm run test:e2e:mocked-contract` passes or produces a documented environment-specific failure unrelated to assertions.

  **QA Scenarios**:
  ```
  Scenario: Happy path dashboard/RAG flow
    Tool: Playwright
    Steps: Run mocked-contract e2e: upload fixture, wait for extraction success, query, inspect scores, open Review Queue, open Claims/Evidence.
    Expected: All five previously broken surfaces display deterministic non-blank/nonzero data or explicit retrieval-only state.
    Evidence: .sisyphus/evidence/task-8-e2e-happy.zip

  Scenario: Failure/empty states remain honest
    Tool: Playwright
    Steps: Run mocked-contract variants for no entities, no provider, no evidence link, and all-zero legitimate scores.
    Expected: UI shows explicit honest states, not blank cards or fake success.
    Evidence: .sisyphus/evidence/task-8-e2e-edge.zip
  ```

  **Commit**: YES | Message: `test(dashboard): cover rag defect regression flow` | Files: [frontend e2e/tests, mocks/fixtures]

- [x] 9. Update API/docs/schema contract notes and run full focused verification

  **What to do**: Update contract documentation and generated/OpenAPI-facing docs only where behavior changed: ingestion job extraction fields, Query Explorer retrieval-only/generated status semantics, score missing-vs-zero semantics, Review Queue object fact filters/statuses, Claims/Evidence evidence hydration. If additive schema changes were made, ensure `database/schema.sql` and migration/update path are idempotent and documented in tests. Run full focused verification commands and capture evidence.
  **Must NOT do**: Do not document capabilities not implemented. Do not add broad aspirational docs. Do not modify unrelated docs.

  **Recommended Agent Profile**:
  - Category: `writing` - Reason: Contract documentation plus verification reporting.
  - Skills: `[]`
  - Omitted: [`playwright`] - Browser verification already in Task 8.

  **Parallelization**: Can Parallel: NO | Wave 4 | Blocks: Final Verification Wave | Blocked By: Tasks 2-8

  **References**:
  - Contract: `docs/api-reference.md:83-117` - `/v1/query` status semantics.
  - Contract: `docs/api-reference.md:53-58,187-197` - Review Queue and claim/provenance API docs.
  - Contract: `dashboard/README.md:43-58` - Dashboard flow description.
  - Schema: `database/schema.sql` - Additive schema/table/index changes if any.
  - Verification: `README.md` and `AGENTS.md` commands for pytest, frontend, and export-openapi style checks.

  **Acceptance Criteria**:
  - [ ] Documentation matches implemented API fields and states.
  - [ ] Any schema additions are present in fresh schema and idempotent migration/update path tests.
  - [ ] `uv run pytest tests/test_docs_consistency.py -v` passes if docs consistency tests are affected.
  - [ ] `uv run python scripts/export_openapi.py --check` passes if OpenAPI output is affected.
  - [ ] Full focused backend/frontend verification commands listed in Definition of Done pass and outputs are saved.

  **QA Scenarios**:
  ```
  Scenario: Contract docs and OpenAPI remain consistent
    Tool: Bash
    Steps: Run docs consistency and OpenAPI check commands when affected by API field changes.
    Expected: Commands pass; docs list only implemented behavior.
    Evidence: .sisyphus/evidence/task-9-docs-openapi.txt

  Scenario: Full focused verification passes
    Tool: Bash
    Steps: Run all commands from Definition of Done and save combined output.
    Expected: All focused pytest, frontend test, build, and e2e commands pass or have documented environment-only e2e limitation.
    Evidence: .sisyphus/evidence/task-9-full-verification.txt
  ```

  **Commit**: YES | Message: `docs(api): document rag dashboard repair contracts` | Files: [docs/api-reference.md, dashboard/README.md, schema/docs/tests as affected]

## Final Verification Wave (MANDATORY — after ALL implementation tasks)
> 4 review agents run in PARALLEL. ALL must APPROVE. Present consolidated results to user and get explicit "okay" before completing.
> **Do NOT auto-proceed after verification. Wait for user's explicit approval before marking work complete.**
> **Never mark F1-F4 as checked before getting user's okay.** Rejection or user feedback -> fix -> re-run -> present again -> wait for okay.
- [x] F1. Plan Compliance Audit — oracle
- [x] F2. Code Quality Review — unspecified-high
- [x] F3. Real Manual QA — unspecified-high (+ playwright)
- [x] F4. Scope Fidelity Check — deep

## Commit Strategy
- Commit after each task if and only if that task's acceptance criteria pass.
- Use the task-specific commit messages listed above.
- Do not commit secrets, `.env`, generated traces containing sensitive content, or local database dumps.
- Do not push unless explicitly requested by the user.

## Success Criteria
- All five user-reported defects have source-of-truth fixes and UI/API regression coverage.
- Backend data exists where dashboard pages display it; UI does not fake success for missing data.
- Retrieval-only/no-provider state remains honest and distinct from generated-answer success.
- Legitimate zero scores remain distinguishable from missing/unavailable scores.
- Review Queue and Claims/Evidence respect tenant isolation and object/evidence links.
- Final verification agents approve, consolidated results are presented, and user explicitly approves completion.
