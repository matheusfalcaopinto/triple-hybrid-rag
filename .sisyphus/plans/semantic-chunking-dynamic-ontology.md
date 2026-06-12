# Semantic Chunking + Reviewed Dynamic Ontology Plan

## TL;DR
> **Summary**: Add opt-in semantic-aware boundary planning while preserving the existing parent/child chunk contract, and replace hard `CONCEPT`/`RELATED_TO` collapse with reviewed, bounded entity/relation ontology suggestions. The implementation must be deterministic by default, durable, auditable, and dashboard-configurable through core controls only.
> **Deliverables**:
> - New `RAGConfig` fields and `/api/config` metadata for semantic chunking and ontology review controls.
> - Semantic boundary planner integrated into the active `HierarchicalChunker`/ingestion contract without storing `SemanticChunk` directly.
> - Configurable ontology validation, alias normalization, raw-label metadata, confidence, and reviewable suggestions.
> - Dashboard graph/config updates for dynamic labels and core review status.
> - Focused pytest/frontend tests plus agent-executed QA evidence.
> **Effort**: Large
> **Parallel**: YES - 4 waves
> **Critical Path**: Task 1 → Task 2 → Task 4 → Task 5 → Task 6 → Final Verification

## Context
### Original Request
- Semantic chunking must consider text semantics and avoid chunking in the middle of sentences or meaning-breaking boundaries.
- Semantic chunking must be configurable/toggleable.
- Entity/relation extraction currently overuses `CONCEPT`; improve node/edge specificity and usefulness.
- Explore dynamic entity/relation types based on ingested data or LLM-assisted determination.

### Interview Summary
- Semantic chunking approach: **Boundary Planner**. Use semantic/structure/sentence boundary detection to feed the existing parent/child chunking/storage contract instead of replacing it.
- Ontology control: **Reviewed Suggestions**. LLM/corpus-derived ontology labels become reviewable candidates; they never auto-promote.
- Dashboard scope: **Expose Core Controls**. Add only safe core toggles/status; no full ontology admin workflow in v1.
- Defaults applied: new ingestions only; no automatic re-chunk/re-embed of existing corpora; tests-after; provider-backed/embedding boundary detection disabled by default.

### Metis Review (gaps addressed)
- Added explicit chunk compatibility invariants: existing chunks untouched, new output remains `ParentChunk`/`ChildChunk`, metadata/provenance preserved, no embedding cache invalidation.
- Defined same-document re-ingestion behavior: no automatic replacement in this task; semantic strategy/version metadata must allow duplicate/version detection, and tests must assert behavior remains deterministic.
- Required durable ontology suggestion storage; dashboard in-memory state is forbidden.
- Added untrusted-corpus and safe-label validation guardrails for LLM suggestions.
- Required exact config fields/defaults, no-network default tests, chunk boundary edge-case tests, and unsafe ontology-label tests.

## Work Objectives
### Core Objective
Enable semantic-aware chunk boundaries and nuanced entity/relation labels without breaking existing ingestion, retrieval, graph, dashboard, or tenant behavior.

### Deliverables
- Config fields, validation ranges, env names, and dashboard metadata.
- Semantic boundary planning inside/adjacent to `HierarchicalChunker` that still returns `ParentChunk` and `ChildChunk`.
- Ingestion path wiring for file ingestion, pipelined ingestion, Obsidian sync, and RAG orchestrator initialization.
- Ontology configuration and durable suggestion storage.
- Entity/relation parser normalization that preserves raw labels and avoids blind `CONCEPT` collapse.
- Graph API/frontend rendering for dynamic labels.
- Tests and documentation updates.

### Definition of Done (verifiable conditions with commands)
- `uv run pytest tests/test_chunker.py tests/test_p1_enhancements.py -v` exits `0`.
- `uv run pytest tests/test_entity_extractor.py tests/test_entity_extraction.py tests/test_graph_fact_promotion.py -v` exits `0`.
- `uv run pytest tests/test_unified_ingestion_service.py tests/test_layout_aware_ingestion.py tests/test_deployment_profiles.py -v` exits `0`.
- `uv run pytest tests/test_code_ingestion_contract.py tests/test_sql_graph_fallback.py -v` exits `0`.
- `uv run ruff check src/ tests/ dashboard/backend/` exits `0` for changed Python files.
- `cd dashboard/frontend && npm test -- GraphViewer.test.tsx Task22CanonicalContracts.test.tsx Task23OperationalPanels.test.tsx --run` exits `0` after dashboard changes.
- Manual/API QA evidence files are saved under `.sisyphus/evidence/`.

### Must Have
- New config field names and defaults:
  - `rag_semantic_chunking_enabled: bool = False` / env `RAG_SEMANTIC_CHUNKING_ENABLED`.
  - `rag_semantic_chunking_strategy: str = "boundary_planner"` / env `RAG_SEMANTIC_CHUNKING_STRATEGY`; allowed value in v1: `boundary_planner` only.
  - `rag_semantic_chunking_min_tokens: int = 80` / env `RAG_SEMANTIC_CHUNKING_MIN_TOKENS`; valid range `1..rag_parent_chunk_tokens`.
  - `rag_semantic_chunking_max_tokens: int = 1200` / env `RAG_SEMANTIC_CHUNKING_MAX_TOKENS`; valid range `rag_child_chunk_tokens..rag_parent_chunk_tokens * 2`; hard cap always enforced.
  - `rag_semantic_chunking_sentence_boundary_required: bool = True` / env `RAG_SEMANTIC_CHUNKING_SENTENCE_BOUNDARY_REQUIRED`.
  - `rag_semantic_chunking_preserve_code_blocks: bool = True` / env `RAG_SEMANTIC_CHUNKING_PRESERVE_CODE_BLOCKS`.
  - `rag_semantic_chunking_preserve_tables: bool = True` / env `RAG_SEMANTIC_CHUNKING_PRESERVE_TABLES`.
  - `rag_semantic_chunking_embedding_boundary_enabled: bool = False` / env `RAG_SEMANTIC_CHUNKING_EMBEDDING_BOUNDARY_ENABLED`.
  - `rag_semantic_chunking_boundary_threshold: float = 0.70` / env `RAG_SEMANTIC_CHUNKING_BOUNDARY_THRESHOLD`; valid range `0.0..1.0`.
  - `rag_ontology_review_enabled: bool = True` / env `RAG_ONTOLOGY_REVIEW_ENABLED`.
  - `rag_ontology_allowed_entity_types: List[str]` / env `RAG_ONTOLOGY_ALLOWED_ENTITY_TYPES`; default mirrors existing entity types plus domain-safe labels `MATERIAL`, `PROCESS`, `LOCATION`, `ORGANIZATION`, `PERSON`, `PRODUCT`, `METRIC`, `EVENT`, `DOCUMENT`, `CONCEPT`.
  - `rag_ontology_allowed_relation_types: List[str]` / env `RAG_ONTOLOGY_ALLOWED_RELATION_TYPES`; default includes existing relation types plus `SUPPLIES`, `PRODUCES`, `LOCATED_IN`, `PART_OF`, `DEPENDS_ON`, `CAUSES`, `MEASURES`, `MENTIONS`, `EVIDENCES`, `RELATED_TO`.
  - `rag_ontology_suggestion_confidence_threshold: float = 0.70` / env `RAG_ONTOLOGY_SUGGESTION_CONFIDENCE_THRESHOLD`; valid range `0.0..1.0`.
  - `rag_ontology_unknown_label_policy: str = "suggestion"` / env `RAG_ONTOLOGY_UNKNOWN_LABEL_POLICY`; allowed values `suggestion`, `fallback`, `skip`; v1 default `suggestion`.
- Semantic chunking affects new ingestions only. Existing rows remain untouched unless a future explicit reindex plan is executed.
- Same-document re-ingestion does not silently delete or rewrite old chunks in this task. It must preserve existing behavior and add strategy/version metadata so operators can distinguish chunk generations.
- All production chunk output remains `ParentChunk`/`ChildChunk` compatible.
- Chunk metadata records `chunking_strategy`, `chunking_strategy_version`, `semantic_boundary_reason`, and whether fallback splitting was used.
- Corpus text and LLM ontology suggestions are treated as untrusted input.
- Ontology label regex: `^[A-Z][A-Z0-9_]{1,63}$`; reject labels containing markup, URLs, code snippets, secrets, paths, prompts, or user-specific values.
- Raw model label and normalized canonical label are stored separately.

### Must NOT Have
- Do not store `SemanticChunk` directly in production ingestion paths.
- Do not enable provider-backed semantic boundary detection by default.
- Do not automatically re-chunk/re-embed `rare-earth` or any existing corpus.
- Do not auto-promote LLM/corpus-derived ontology suggestions.
- Do not add a full ontology admin UI, visual schema designer, bulk editor, or prompt editor.
- Do not mutate dashboard `.env` files from runtime config.
- Do not remove `CONCEPT`/`RELATED_TO`; keep them as approved fallback labels, but stop using them as blind coercion targets.
- Do not require PostgreSQL, OpenAI, Jina, or dashboard services for pure unit tests.

## Verification Strategy
> ZERO HUMAN INTERVENTION - all verification is agent-executed.
- Test decision: tests-after using pytest, existing frontend test tooling, and API/browser QA where applicable.
- QA policy: Every task has agent-executed scenarios.
- Evidence: `.sisyphus/evidence/task-{N}-{slug}.{ext}`.

## Execution Strategy
### Parallel Execution Waves
> Target: 5-8 tasks per wave. <3 per wave (except final) = under-splitting.
> Extract shared dependencies as Wave-1 tasks for max parallelism.

Wave 1: Task 1 config foundation, Task 3 ontology durable storage, Task 9 docs/contracts.
Wave 2: Task 2 semantic boundary planner, Task 5 ontology normalization/parser, Task 8 graph/frontend dynamic rendering.
Wave 3: Task 4 ingestion wiring, Task 6 suggestion induction/review APIs, Task 7 test expansion.
Wave 4: Task 10 dashboard config QA, Task 11 integration/regression QA, Task 12 cleanup and focused checks.

### Dependency Matrix (full, all tasks)
- Task 1 blocks Tasks 2, 4, 6, 8, 10, 11.
- Task 2 blocks Tasks 4, 7, 11.
- Task 3 blocks Tasks 5, 6, 8, 11.
- Task 4 blocks Tasks 7, 11.
- Task 5 blocks Tasks 6, 7, 8, 11.
- Task 6 blocks Tasks 8, 10, 11.
- Task 7 blocks Task 12.
- Task 8 blocks Tasks 10, 11.
- Task 9 can run after Task 1 decisions are fixed and should be finalized after Tasks 2-8.
- Task 10 blocks Task 12.
- Task 11 blocks Task 12.
- Task 12 blocks Final Verification.

### Agent Dispatch Summary (wave → task count → categories)
- Wave 1 → 3 tasks → quick, deep, writing.
- Wave 2 → 3 tasks → deep, unspecified-high, visual-engineering.
- Wave 3 → 3 tasks → deep, unspecified-high, quick.
- Wave 4 → 3 tasks → visual-engineering, unspecified-high, quick.

## TODOs
> Implementation + Test = ONE task. Never separate.
> EVERY task MUST have: Agent Profile + Parallelization + QA Scenarios.

- [x] 1. Add config fields, validation, and metadata

  **What to do**: Add the exact `rag_semantic_chunking_*` and `rag_ontology_*` fields listed in Must Have to `src/triple_hybrid_rag/config.py` with `Field(...)` descriptions, defaults, explicit validators for ranges/allowed values/safe ontology labels, env compatibility through pydantic settings, and safe dashboard metadata in `dashboard/backend/main.py`. Ensure `/api/config` lists semantic chunking fields under `Chunking` and ontology fields under `Graph`, with secrets redaction unchanged.
  **Must NOT do**: Do not remove existing `rag_parent_child_chunking`, `rag_parent_chunk_tokens`, `rag_child_chunk_tokens`, or `rag_chunk_overlap_tokens`; do not expose API keys or credentialed URLs.

  **Recommended Agent Profile**:
  - Category: `quick` - Reason: bounded config/backend metadata task with clear field list.
  - Skills: [] - No special skill needed.
  - Omitted: [`frontend-ui-ux`] - No frontend design required in this task.

  **Parallelization**: Can Parallel: YES | Wave 1 | Blocks: 2,4,6,8,10,11 | Blocked By: none

  **References**:
  - Pattern: `src/triple_hybrid_rag/config.py:880-920` - existing hierarchical chunking fields.
  - Pattern: `dashboard/backend/main.py:5941-5967` - config metadata categories and field exposure.
  - Pattern: `dashboard/backend/main.py:6075-6078` - config response assembly.
  - Test: `tests/test_deployment_profiles.py` - config/deployment profile contract style.
  - Test: `tests/test_config_migration.py` - config migration/redaction patterns.

  **Acceptance Criteria**:
  - [ ] `RAGConfig()` defaults have semantic chunking disabled and ontology review enabled.
  - [ ] `RAG_SEMANTIC_CHUNKING_EMBEDDING_BOUNDARY_ENABLED=true` maps to config field when env is set in a test.
  - [ ] `/api/config` metadata includes semantic chunking enabled flag and embedding boundary default `false`.
  - [ ] `uv run pytest tests/test_deployment_profiles.py tests/test_config_migration.py -v` exits `0`.

  **QA Scenarios**:
  ```
  Scenario: Config defaults are safe
    Tool: Bash
    Steps: Run `uv run python - <<'PY'` importing `RAGConfig`, instantiate with defaults, print semantic/ontology fields as JSON.
    Expected: `rag_semantic_chunking_enabled=false`, `rag_semantic_chunking_embedding_boundary_enabled=false`, `rag_ontology_review_enabled=true`.
    Evidence: .sisyphus/evidence/task-1-config-defaults.json

  Scenario: Invalid ontology label is rejected
    Tool: Bash
    Steps: Run focused pytest added for invalid labels such as `http://evil`, `<script>`, `DROP_TABLE`, and over-64-character labels.
    Expected: Validation error or rejected metadata, no unsafe label in allowed lists.
    Evidence: .sisyphus/evidence/task-1-config-invalid-labels.txt
  ```

  **Commit**: YES | Message: `feat(config): add semantic chunking and ontology controls` | Files: `src/triple_hybrid_rag/config.py`, `dashboard/backend/main.py`, relevant tests

- [x] 2. Implement semantic boundary planning while preserving `ParentChunk`/`ChildChunk`

  **What to do**: Create `src/triple_hybrid_rag/core/semantic_boundary_planner.py` and extend `src/triple_hybrid_rag/core/chunker.py` so `HierarchicalChunker.split_document()` uses it when `rag_semantic_chunking_enabled=True`. Port the structure parsing and boundary scoring logic from `src/triple_hybrid_rag/ingestion/semantic_chunker.py` into the new core planner; do not import or return `SemanticChunk` from production ingestion. Output must remain `ParentChunk` and `ChildChunk`. Enforce hard max token caps even for long sentences, code blocks, tables, bullets, headings, multilingual/no-punctuation text, empty text, and OCR/noisy text. Add chunk metadata for strategy/version/boundary reason/fallback.
  **Must NOT do**: Do not store `SemanticChunk`; do not call embedding providers when `rag_semantic_chunking_embedding_boundary_enabled=False`; do not break default hierarchical behavior.

  **Recommended Agent Profile**:
  - Category: `deep` - Reason: core algorithmic integration with compatibility constraints.
  - Skills: [] - No extra skill required.
  - Omitted: [`frontend-ui-ux`] - Backend algorithm only.

  **Parallelization**: Can Parallel: YES | Wave 2 | Blocks: 4,7,11 | Blocked By: 1

  **References**:
  - Pattern: `src/triple_hybrid_rag/core/chunker.py:87-126` - parent/child chunk model and constructor area.
  - Pattern: `src/triple_hybrid_rag/core/chunker.py:344-534` - current hierarchical splitting behavior.
  - Pattern: `src/triple_hybrid_rag/core/chunker.py:536-567` - `split_document()` contract.
  - Pattern: `src/triple_hybrid_rag/ingestion/semantic_chunker.py:97-121` - standalone semantic config ideas.
  - Pattern: `src/triple_hybrid_rag/ingestion/semantic_chunker.py:317-612` - structure/boundary/chunking logic to adapt, not directly store.
  - Test: `tests/test_chunker.py:67-349` - hierarchical behavior and performance tests.
  - Test: `tests/test_p1_enhancements.py:450-744` - semantic chunker standalone tests.

  **Acceptance Criteria**:
  - [ ] With default config, existing `tests/test_chunker.py` expectations remain unchanged.
  - [ ] With semantic enabled, chunks do not split normal sentences unless hard max token cap requires fallback.
  - [ ] Overlong sentence fallback splits deterministically and marks fallback metadata.
  - [ ] No embedding/provider mock is called when embedding boundary detection is disabled.
  - [ ] `uv run pytest tests/test_chunker.py tests/test_p1_enhancements.py -v` exits `0`.

  **QA Scenarios**:
  ```
  Scenario: Sentence boundary preserved
    Tool: Bash
    Steps: Run focused pytest for semantic enabled document with two paragraphs and sentence punctuation.
    Expected: No child chunk text ends mid-sentence unless it exceeds max token cap; metadata includes `chunking_strategy=semantic_boundary_planner`.
    Evidence: .sisyphus/evidence/task-2-sentence-boundary.txt

  Scenario: Long sentence fallback is safe
    Tool: Bash
    Steps: Run focused pytest with one sentence longer than `rag_semantic_chunking_max_tokens`.
    Expected: Output is split under hard cap, fallback metadata is true, no exception.
    Evidence: .sisyphus/evidence/task-2-long-sentence-fallback.txt
  ```

  **Commit**: YES | Message: `feat(chunking): add semantic boundary planner` | Files: `src/triple_hybrid_rag/core/chunker.py`, `src/triple_hybrid_rag/core/semantic_boundary_planner.py`, tests

- [x] 3. Add durable ontology suggestion storage and contracts

  **What to do**: Add durable database-backed storage for ontology suggestions with tenant scope by creating `rag_ontology_suggestions` in `database/schema.sql`. Required columns: `id UUID PRIMARY KEY`, `tenant_id TEXT NOT NULL`, `label TEXT NOT NULL`, `label_kind TEXT NOT NULL CHECK (label_kind IN ('entity','relation'))`, `normalized_label TEXT NOT NULL`, `definition TEXT`, `examples JSONB NOT NULL DEFAULT '[]'::jsonb`, `confidence DOUBLE PRECISION NOT NULL DEFAULT 0.0`, `status TEXT NOT NULL CHECK (status IN ('pending','approved','rejected'))`, `source TEXT NOT NULL CHECK (source IN ('llm','heuristic','manual'))`, `source_chunk_id TEXT`, `ontology_version TEXT NOT NULL DEFAULT 'v1'`, `metadata JSONB NOT NULL DEFAULT '{}'::jsonb`, `created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()`, `updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()`, and a unique constraint/index on `(tenant_id, label_kind, normalized_label)`. Add repository/service methods that do not require dashboard in-memory state.
  **Must NOT do**: Do not store suggestions only in frontend state or process memory; do not auto-approve suggestions.

  **Recommended Agent Profile**:
  - Category: `deep` - Reason: schema/storage contract with tenant and audit implications.
  - Skills: [] - No extra skill required.
  - Omitted: [`playwright`] - Storage/API contract only.

  **Parallelization**: Can Parallel: YES | Wave 1 | Blocks: 5,6,8,11 | Blocked By: none

  **References**:
  - Pattern: `database/schema.sql:155` - graph storage uses text type columns, so suggestions can stay metadata/schema-level.
  - Pattern: `tests/test_graph_fact_promotion.py` - candidate fact lifecycle/promotion/conflict style.
  - Pattern: `tests/test_workflow_jobs.py` - dashboard/job persistence and schema upgrade checks.
  - Pattern: `src/triple_hybrid_rag/tenant.py` - tenant-aware CRUD/config merging patterns.

  **Acceptance Criteria**:
  - [ ] Pending suggestion rows are durable, tenant-scoped, and statused.
  - [ ] Approved/rejected status transitions are audited or timestamped.
  - [ ] Duplicate normalized labels per tenant/kind are de-duplicated or updated deterministically.
  - [ ] Tests verify tenant isolation.

  **QA Scenarios**:
  ```
  Scenario: Pending suggestion persists
    Tool: Bash
    Steps: Run focused pytest creating pending `MATERIAL` entity suggestion for tenant `rare-earth` through service/repository fake or test DB pattern.
    Expected: Suggestion can be read back with status `pending`, same tenant, normalized label `MATERIAL`.
    Evidence: .sisyphus/evidence/task-3-suggestion-persist.txt

  Scenario: Cross-tenant suggestion isolation
    Tool: Bash
    Steps: Run focused pytest creating same label under tenants `rare-earth` and `default`.
    Expected: Reads for each tenant return only that tenant's suggestion.
    Evidence: .sisyphus/evidence/task-3-tenant-isolation.txt
  ```

  **Commit**: YES | Message: `feat(graph): persist ontology suggestions` | Files: `database/schema.sql`, graph/storage service files, tests

- [x] 4. Wire semantic chunking through active ingestion paths

  **What to do**: Ensure semantic boundary planning is used consistently by `Ingestor`, `PipelinedIngestor`, `ObsidianSyncService`, and `RAG` when config enables it, while default behavior remains hierarchical-only. Add strategy/version metadata to chunks at the point they are created/stored. Define and test same-document re-ingestion behavior: no automatic deletion/replacement; new chunk metadata must make strategy/version distinguishable and existing behavior remains deterministic.
  **Must NOT do**: Do not add a second storage path for `SemanticChunk`; do not silently reprocess existing corpus; do not change embedding input order except as caused by enabled semantic boundary planning.

  **Recommended Agent Profile**:
  - Category: `deep` - Reason: multiple active ingestion paths and storage contracts.
  - Skills: [] - No extra skill required.
  - Omitted: [`frontend-ui-ux`] - Backend ingestion only.

  **Parallelization**: Can Parallel: YES | Wave 3 | Blocks: 7,11 | Blocked By: 1,2

  **References**:
  - Pattern: `src/triple_hybrid_rag/ingestion/ingest.py:101-245` - canonical ingest path uses `HierarchicalChunker.split_document()`.
  - Pattern: `src/triple_hybrid_rag/ingestion/pipeline.py:77-184` - pipelined ingest path.
  - Pattern: `src/triple_hybrid_rag/ingestion/obsidian_sync.py:81-94,163-193` - Obsidian sync chunking path.
  - Pattern: `src/triple_hybrid_rag/rag.py:44-60` - top-level chunker initialization.
  - Pattern: `src/triple_hybrid_rag/ingestion/service.py:191-299` - canonical ingestion service convergence seam.
  - Test: `tests/test_unified_ingestion_service.py` - ingestion workflow/fakes.
  - Test: `tests/test_layout_aware_ingestion.py` - layout/evidence contracts.

  **Acceptance Criteria**:
  - [ ] Default config path produces identical chunk counts/metadata shape to existing hierarchical tests.
  - [ ] Enabled semantic path adds semantic strategy metadata and still stores parent/child chunks.
  - [ ] Re-ingesting same sample file does not delete previous chunks and exposes strategy/version metadata for differentiation.
  - [ ] `uv run pytest tests/test_unified_ingestion_service.py tests/test_layout_aware_ingestion.py -v` exits `0`.

  **QA Scenarios**:
  ```
  Scenario: New ingestion uses semantic metadata
    Tool: Bash
    Steps: Run focused ingestion service pytest with `rag_semantic_chunking_enabled=True` on a markdown sample.
    Expected: Stored child chunks contain strategy/version metadata and valid parent IDs.
    Evidence: .sisyphus/evidence/task-4-ingestion-semantic-metadata.txt

  Scenario: Default ingestion remains unchanged
    Tool: Bash
    Steps: Run focused ingestion service pytest with default `RAGConfig()`.
    Expected: Existing assertions pass; no semantic-only metadata is required; no provider calls occur.
    Evidence: .sisyphus/evidence/task-4-default-ingestion.txt
  ```

  **Commit**: YES | Message: `feat(ingestion): wire semantic chunking toggle` | Files: ingestion/RAG files and tests

- [x] 5. Replace blind entity/relation coercion with ontology validation

  **What to do**: Update `src/triple_hybrid_rag/core/entity_extractor.py` and related type normalization so approved labels from config/storage can be canonical graph types, unknown labels follow `rag_ontology_unknown_label_policy`, and raw labels are preserved in metadata. Keep existing enum labels supported but stop treating enum membership as the only valid type universe. Add alias normalization: trim, Unicode normalize, uppercase safe identifiers, case-fold aliases, preserve display text, and attach `raw_label`, `canonical_label`, `ontology_version`, `confidence`, and `normalization_reason` metadata.
  **Must NOT do**: Do not promote unsafe labels; do not overwrite a high-specificity canonical entity type with `CONCEPT` on canonical-name conflict; do not remove existing fail-open behavior without tests.

  **Recommended Agent Profile**:
  - Category: `unspecified-high` - Reason: parsing, validation, metadata, and backward compatibility across graph extraction.
  - Skills: [] - No extra skill required.
  - Omitted: [`frontend-ui-ux`] - Backend extraction only.

  **Parallelization**: Can Parallel: YES | Wave 2 | Blocks: 6,7,8,11 | Blocked By: 1,3

  **References**:
  - Pattern: `src/triple_hybrid_rag/core/entity_extractor.py` - primary extraction pipeline, prompt construction, JSON parsing, fallback heuristics, persistence.
  - Pattern: `src/triple_hybrid_rag/core/entity_extractor.py:414` - current unknown entity/relation coercion seam reported by Oracle.
  - Pattern: `src/triple_hybrid_rag/core/entity_extractor.py:690` - type conflict/overwrite risk on canonical-name conflict reported by Oracle.
  - Pattern: `src/triple_hybrid_rag/types.py` - fixed `EntityType`/`RelationType` enums and defaults.
  - Pattern: `src/triple_hybrid_rag/config.py` - existing `rag_entity_types` and `entity_types_list` seam.
  - Test: `tests/test_entity_extractor.py` - pure parse/normalization contracts.
  - Test: `tests/test_entity_extraction.py` - provider failure and graph persistence behavior.

  **Acceptance Criteria**:
  - [ ] Approved label such as `MATERIAL` persists as canonical type in extraction output.
  - [ ] Unknown plausible label becomes pending suggestion when policy is `suggestion`.
  - [ ] Unsafe label is rejected and not stored as canonical type or suggestion label.
  - [ ] Raw model label is preserved in metadata when normalized.
  - [ ] `uv run pytest tests/test_entity_extractor.py tests/test_entity_extraction.py -v` exits `0`.

  **QA Scenarios**:
  ```
  Scenario: Approved label survives parsing
    Tool: Bash
    Steps: Run focused pytest where mocked extractor returns entity type `MATERIAL` and relation type `SUPPLIES`.
    Expected: Canonical output uses `MATERIAL`/`SUPPLIES`, metadata includes raw labels and ontology version.
    Evidence: .sisyphus/evidence/task-5-approved-label.txt

  Scenario: Unknown label becomes suggestion
    Tool: Bash
    Steps: Run focused pytest where mocked extractor returns `CRITICAL_MINERAL_ASSET` with policy `suggestion`.
    Expected: Canonical graph type is not blindly set; pending suggestion recorded with raw label metadata.
    Evidence: .sisyphus/evidence/task-5-unknown-suggestion.txt
  ```

  **Commit**: YES | Message: `feat(graph): validate dynamic ontology labels` | Files: entity extraction/types/storage tests

- [x] 6. Add ontology induction/review API core controls

  **What to do**: Add backend endpoints/service functions, following existing dashboard/backend patterns, to list pending/approved/rejected ontology suggestions, approve/reject suggestions, expose current allowed entity/relation labels, and manually induce ontology suggestions from sampled chunks. Endpoint names: `GET /v1/ontology/suggestions`, `POST /v1/ontology/suggestions/{suggestion_id}/approve`, `POST /v1/ontology/suggestions/{suggestion_id}/reject`, `GET /v1/ontology/labels`, and `POST /v1/ontology/suggestions/induce`. The induction endpoint must be explicit/manual, provider-policy gated, tenant-scoped, sampled/capped, and must create only `pending` suggestions. Use strict schema/tool strategy when provider supports it; otherwise parse defensively and validate. Keep dashboard scope to core controls/status.
  **Must NOT do**: Do not add bulk ontology editor, visual schema designer, prompt editor, or live auto-induction from page load; do not call external providers for sensitive collections unless existing provider policy permits.

  **Recommended Agent Profile**:
  - Category: `unspecified-high` - Reason: API/service design, security, and review workflow.
  - Skills: [] - No extra skill required.
  - Omitted: [`frontend-ui-ux`] - Backend/core API only.

  **Parallelization**: Can Parallel: YES | Wave 3 | Blocks: 8,10,11 | Blocked By: 1,3,5

  **References**:
  - Pattern: `dashboard/backend/main.py` - graph/review/config API surface.
  - Pattern: `dashboard/frontend/src/components/ReviewQueue.tsx` - existing candidate-fact review concepts.
  - External: `https://developers.openai.com/api/docs/guides/structured-outputs` - strict JSON schema guidance.
  - External: `https://docs.langchain.com/oss/python/langchain/structured-output` - provider/tool strategy guidance.
  - External: `https://developers.llamaindex.ai/python/examples/property_graph/property_graph_advanced/` - schema/dynamic graph extraction concepts.
  - External: `https://neo4j.com/docs/neo4j-graphrag-python/current/user_guide_kg_builder.html` - graph schema extraction and structured output concepts.

  **Acceptance Criteria**:
  - [ ] API/service lists suggestions by status and tenant.
  - [ ] Approve changes status to `approved` and makes label available to ontology validation.
  - [ ] Reject prevents promotion and preserves audit metadata.
  - [ ] Manual LLM/corpus induction creates only `pending` suggestions and never canonical graph labels.
  - [ ] Provider calls are absent when induction is not explicitly invoked.

  **QA Scenarios**:
  ```
  Scenario: Approve pending label
    Tool: Bash
    Steps: Run backend/service pytest creating pending relation label `PROCESSES`, approve it, then read allowed relation labels.
    Expected: Status `approved`; validator accepts `PROCESSES` afterwards.
    Evidence: .sisyphus/evidence/task-6-approve-label.txt

  Scenario: LLM suggestion remains pending
    Tool: Bash
    Steps: Run pytest with mocked structured-output provider returning `STRATEGIC_RESERVE`.
    Expected: Suggestion status `pending`; no canonical extraction config mutation.
    Evidence: .sisyphus/evidence/task-6-llm-pending.txt
  ```

  **Commit**: YES | Message: `feat(api): add ontology review controls` | Files: backend/service/storage tests

- [x] 7. Expand backend tests for chunking and ontology edge cases

  **What to do**: Add focused tests to `tests/test_chunker.py`, a new `tests/test_semantic_boundary_planner.py`, `tests/test_entity_extractor.py`, `tests/test_entity_extraction.py`, `tests/test_graph_fact_promotion.py`, and a new `tests/test_ontology_suggestions.py`. Required coverage: semantic default off, semantic enabled boundary preservation, no provider calls by default, overlong sentence fallback, code block/table/bullet/heading/empty/no-punctuation/OCR/noisy cases, approved ontology label, unknown-to-suggestion, rejected-not-promoted, unsafe-label rejection, raw metadata preservation, relation direction/type confidence, and graph fact promotion behavior.
  **Must NOT do**: Do not create infrastructure-dependent unit tests; do not rely on live API keys.

  **Recommended Agent Profile**:
  - Category: `quick` - Reason: focused tests using existing patterns after core changes exist.
  - Skills: [] - No extra skill required.
  - Omitted: [`playwright`] - Backend tests only.

  **Parallelization**: Can Parallel: YES | Wave 3 | Blocks: 12 | Blocked By: 2,4,5

  **References**:
  - Test: `tests/test_chunker.py:67-349` - chunker unit/perf style.
  - Test: `tests/test_p1_enhancements.py:450-744` - semantic chunker tests and embedding mock.
  - Test: `tests/test_code_ast_chunking.py` - exact chunk boundary assertions.
  - Test: `tests/test_entity_extractor.py` - pure normalization/parsing tests.
  - Test: `tests/test_entity_extraction.py` - persistence/failure behavior.
  - Test: `tests/test_graph_fact_promotion.py` - review/promotion/conflict lifecycle.

  **Acceptance Criteria**:
  - [ ] All required cases have deterministic assertions.
  - [ ] Tests use `RAGConfig(...)` inline overrides, not `.env`.
  - [ ] E2E/provider-dependent tests are skipped unless relevant env vars exist.
  - [ ] `uv run pytest tests/test_chunker.py tests/test_p1_enhancements.py tests/test_entity_extractor.py tests/test_entity_extraction.py tests/test_graph_fact_promotion.py -v` exits `0`.

  **QA Scenarios**:
  ```
  Scenario: No network/provider default
    Tool: Bash
    Steps: Run focused pytest with provider/embedding mock that fails if called and semantic embedding boundary disabled.
    Expected: Test passes; mock call count is zero.
    Evidence: .sisyphus/evidence/task-7-no-provider-default.txt

  Scenario: Unsafe ontology labels rejected
    Tool: Bash
    Steps: Run focused pytest with labels containing URL, markup, path, and prompt-like text.
    Expected: All labels rejected or stored only as sanitized failure metadata; none become canonical/suggestion labels.
    Evidence: .sisyphus/evidence/task-7-unsafe-labels.txt
  ```

  **Commit**: YES | Message: `test: cover semantic chunking and ontology edge cases` | Files: tests only plus minor fixtures

- [x] 8. Update graph/dashboard frontend for dynamic labels and core ontology status

  **What to do**: Update `GraphViewer.tsx` and related frontend types/tests so dynamic entity/relation labels render with deterministic colors/legend entries instead of assuming only static labels. Add core ontology status display/control affordances backed by Task 6 endpoints: list pending/approved/rejected counts and allow approve/reject for individual suggestions using existing `ReviewQueue` patterns. Keep config fields rendered through existing `ConfigPanel` generic metadata.
  **Must NOT do**: Do not add advanced bulk editor, schema designer, prompt editor, or automatic induction button unless explicitly scoped in Task 6 as safe and manual.

  **Recommended Agent Profile**:
  - Category: `visual-engineering` - Reason: dashboard UI and UX constraints.
  - Skills: [`frontend-ui-ux`] - Useful for clean minimal controls without scope creep.
  - Omitted: [`playwright`] - Reserve for QA tasks, not implementation.

  **Parallelization**: Can Parallel: YES | Wave 2/3 | Blocks: 10,11 | Blocked By: 1,3,5,6 for full status controls; dynamic colors can begin after 5.

  **References**:
  - Pattern: `dashboard/frontend/src/components/GraphViewer.tsx` - graph labels/filters/colors affected by dynamic labels.
  - Pattern: `dashboard/frontend/src/components/ReviewQueue.tsx` - existing review workflow concepts.
  - Pattern: `dashboard/frontend/src/types/index.ts:213-225` - generic config payload types.
  - Pattern: `dashboard/frontend/src/components/ConfigPanel.tsx:136-143,195-205,273-499` - generic category rendering.
  - Test: `dashboard/frontend/src/components/GraphViewer.test.tsx` - current graph UI fixtures use `CONCEPT` heavily.
  - Test: `dashboard/frontend/src/components/Task22CanonicalContracts.test.tsx` - `/v1/graphs` and entity details contracts.

  **Acceptance Criteria**:
  - [ ] Graph UI renders unknown/dynamic labels with deterministic color and visible label text.
  - [ ] Existing `CONCEPT` fixtures still pass.
  - [ ] Config UI displays new backend metadata without custom frontend branching unless necessary.
  - [ ] Ontology status controls show counts and approve/reject only individual pending suggestions.

  **QA Scenarios**:
  ```
  Scenario: Dynamic graph label renders
    Tool: Bash
    Steps: Run frontend component test with node type `MATERIAL` and edge type `SUPPLIES`.
    Expected: Graph legend/filter includes `MATERIAL` and `SUPPLIES`; no crash; stable color assigned.
    Evidence: .sisyphus/evidence/task-8-dynamic-label-render.txt

  Scenario: Scope-limited ontology controls
    Tool: Bash
    Steps: Run frontend test rendering pending/approved/rejected suggestion counts and one pending row.
    Expected: Individual approve/reject affordances exist; no bulk editor/schema designer/prompt editor present.
    Evidence: .sisyphus/evidence/task-8-core-controls.txt
  ```

  **Commit**: YES | Message: `feat(dashboard): render dynamic graph ontology labels` | Files: dashboard frontend types/components/tests

- [x] 9. Update docs and architecture notes

  **What to do**: Update canonical docs so they no longer imply semantic chunking is only dormant or that hierarchical chunking is the only possible boundary strategy. Document that semantic boundary planning is opt-in, deterministic by default, feeds parent/child chunks, does not reindex old corpora, and records strategy/version metadata. Document reviewed ontology workflow, unknown label policy, safe-label regex, and no auto-promotion.
  **Must NOT do**: Do not document provider-backed semantic boundary detection as default; do not promise automatic rare-earth reprocessing.

  **Recommended Agent Profile**:
  - Category: `writing` - Reason: docs alignment and guardrail clarity.
  - Skills: [] - No extra skill required.
  - Omitted: [`frontend-ui-ux`] - Documentation only.

  **Parallelization**: Can Parallel: YES | Wave 1 then final after implementation | Blocks: none | Blocked By: Task 1 decisions; final wording after 2-8

  **References**:
  - Docs: `docs/ARCHITECTURE.md:17-24` - canonical data flow says chunkers produce parent/child chunks.
  - Docs: `docs/SYSTEM_ARCHITECTURE_WALKTHROUGH.md:148-290` - hierarchical canonical and semantic phase-1 mention.
  - Docs: `docs/legacy-implementation/ARCHITECTURE.md:22-33` - legacy hierarchical language.
  - Docs: `dashboard/frontend/README.md:55-57` - runtime overrides and no `.env` mutation.

  **Acceptance Criteria**:
  - [ ] Docs state semantic chunking is opt-in and parent/child-compatible.
  - [ ] Docs state existing corpora are not automatically re-chunked.
  - [ ] Docs state ontology suggestions require review and unsafe labels are rejected.
  - [ ] `uv run pytest tests/test_docs_consistency.py -v` exits `0`.

  **QA Scenarios**:
  ```
  Scenario: Architecture docs describe opt-in strategy
    Tool: Bash
    Steps: Run docs consistency pytest and inspect updated sections with line references.
    Expected: No contradictory claim that semantic chunks are stored directly or enabled by default.
    Evidence: .sisyphus/evidence/task-9-docs-consistency.txt

  Scenario: Dashboard docs preserve runtime override warning
    Tool: Bash
    Steps: Run focused docs check or read updated dashboard README section.
    Expected: Docs keep no `.env` mutation rule and describe only core controls.
    Evidence: .sisyphus/evidence/task-9-dashboard-docs.txt
  ```

  **Commit**: YES | Message: `docs: document semantic chunking and ontology review` | Files: docs and README files

- [x] 10. Add dashboard config/API tests and browser/API QA

  **What to do**: Add backend/frontend tests proving config metadata exposes semantic chunking and ontology core controls safely. If dashboard services are available, run API/browser QA against local HTTPS using tenant `rare-earth`; otherwise use component/API tests and record service-unavailable evidence. Verify `/api/config` does not expose secrets and displays semantic fields in `Chunking`.
  **Must NOT do**: Do not mutate `.env`; do not depend on live provider keys; do not require running infrastructure for unit tests.

  **Recommended Agent Profile**:
  - Category: `visual-engineering` - Reason: dashboard-facing QA and UI assertions.
  - Skills: [`playwright`] - Required for browser QA if services are running.
  - Omitted: [`git-master`] - No git history work.

  **Parallelization**: Can Parallel: YES | Wave 4 | Blocks: 12 | Blocked By: 1,6,8

  **References**:
  - Pattern: `dashboard/frontend/src/components/Task23OperationalPanels.test.tsx:170-206` - config panel runtime override/masking/reload tests.
  - Pattern: `dashboard/frontend/src/App.tsx:49-57` - Configuration route mounts `ConfigPanel`.
  - Pattern: `dashboard/backend/main.py:5941-5967` - backend config metadata.
  - Prior QA context: local frontend `https://localhost:5173`, backend `https://localhost:8009`, tenant header `thr-tenant-id=rare-earth`.

  **Acceptance Criteria**:
  - [ ] Backend/config tests assert semantic chunking enabled flag appears and embedding boundary default is false.
  - [ ] Frontend config test asserts new fields render in the Configuration page/category.
  - [ ] Secret redaction behavior remains unchanged.
  - [ ] Browser/API QA evidence saved if services are available; otherwise unit test evidence and service-unavailable note saved.

  **QA Scenarios**:
  ```
  Scenario: API config exposes safe semantic controls
    Tool: Bash
    Steps: Run backend config test or `curl -k -H 'thr-tenant-id: rare-earth' https://localhost:8009/api/config` if service is running.
    Expected: Response includes semantic chunking fields; no API keys or credentialed URLs exposed.
    Evidence: .sisyphus/evidence/task-10-api-config.json

  Scenario: Configuration UI renders core controls
    Tool: Playwright
    Steps: Open `https://localhost:5173`, bypass cert if needed, navigate to Configuration, select Chunking category.
    Expected: Semantic chunking enabled flag and embedding boundary disabled/default control visible; no advanced ontology editor.
    Evidence: .sisyphus/evidence/task-10-config-ui.png
  ```

  **Commit**: YES | Message: `test(dashboard): verify semantic ontology config controls` | Files: dashboard tests and possibly backend tests

- [x] 11. Run ingestion + graph integration regression QA

  **What to do**: Validate the combined feature path with deterministic test fixtures: ingest a markdown sample with semantic chunking enabled, extract entities with approved and unknown ontology labels using mocks, confirm parent/child chunks, graph labels, raw metadata, pending suggestions, and no provider calls by default. Include SQL graph path behavior. Include PuppyGraph/read-path normalization parity so approved dynamic labels are not collapsed to `CONCEPT` in `src/triple_hybrid_rag/graph/puppygraph.py`.
  **Must NOT do**: Do not run live E2E tests requiring API keys unless environment variables are already present and tests are explicitly skipped otherwise; do not mutate `rare-earth` corpus unless using existing local dev QA knowingly and recording evidence.

  **Recommended Agent Profile**:
  - Category: `unspecified-high` - Reason: cross-system integration QA.
  - Skills: [] - No extra skill required; Playwright is reserved for Final Verification/browser QA.
  - Omitted: [`frontend-ui-ux`] - QA, not design.

  **Parallelization**: Can Parallel: YES | Wave 4 | Blocks: 12 | Blocked By: 4,5,6,8

  **References**:
  - Pattern: `tests/test_unified_ingestion_service.py` - canonical ingestion workflow.
  - Pattern: `tests/test_layout_aware_ingestion.py` - ingestion layout/evidence contracts.
  - Pattern: `tests/test_sql_graph_fallback.py` - SQL graph fallback and tenant metadata.
  - Pattern: `src/triple_hybrid_rag/graph/backends.py` - graph backend normalization defaults.
  - Pattern: `src/triple_hybrid_rag/graph/puppygraph.py` - fallback unknown entity types to `CONCEPT`; update for dynamic-label parity.

  **Acceptance Criteria**:
  - [ ] Combined fixture proves semantic chunking and ontology review can coexist.
  - [ ] SQL graph path returns dynamic labels as strings.
  - [ ] Unknown labels become suggestions, not canonical graph types.
  - [ ] Rejected labels are not promoted.
  - [ ] PuppyGraph/read-path normalization preserves approved dynamic labels or stores raw-label metadata without collapsing them to `CONCEPT`.

  **QA Scenarios**:
  ```
  Scenario: Combined ingestion/extraction fixture
    Tool: Bash
    Steps: Run integration pytest with semantic chunking enabled and mocked extraction returning `MATERIAL`, `SUPPLIES`, and unknown `CRITICAL_MINERAL_ASSET`.
    Expected: Parent/child chunks valid; `MATERIAL`/`SUPPLIES` canonical; unknown pending; raw metadata preserved.
    Evidence: .sisyphus/evidence/task-11-combined-fixture.txt

  Scenario: SQL graph dynamic label query
    Tool: Bash
    Steps: Run `uv run pytest tests/test_sql_graph_fallback.py -v` plus new dynamic-label test.
    Expected: SQL graph returns dynamic type strings without collapsing approved labels to `CONCEPT`.
    Evidence: .sisyphus/evidence/task-11-sql-graph-labels.txt
  ```

  **Commit**: YES | Message: `test(integration): verify semantic ontology pipeline` | Files: integration tests and small fixes

- [x] 12. Run focused checks, fix regressions, and prepare implementation summary

  **What to do**: Run all focused commands in Definition of Done, fix failures within scope, and create a concise implementation summary with changed files, config fields, tests run, evidence paths, known limitations, and explicit note that existing corpora were not reprocessed. If pre-commit/formatting is required by repository convention, run only non-destructive checks unless the user/executor intends to format changed files.
  **Must NOT do**: Do not broaden into unrelated lint cleanup; do not auto-commit unless requested by user; do not mark final verification complete before user approval after review agents.

  **Recommended Agent Profile**:
  - Category: `quick` - Reason: focused verification and cleanup.
  - Skills: [] - No extra skill required.
  - Omitted: [`git-master`] - Only needed if user requests commit operations.

  **Parallelization**: Can Parallel: NO | Wave 4 | Blocks: Final Verification | Blocked By: 7,10,11

  **References**:
  - Commands: `AGENTS.md` build/test conventions - use `uv`, `ruff`, pytest.
  - Evidence policy: `.sisyphus/evidence/task-{N}-{slug}.{ext}`.

  **Acceptance Criteria**:
  - [ ] All focused pytest commands pass or failures are documented as pre-existing/out-of-scope with evidence.
  - [ ] Changed Python files pass ruff check.
  - [ ] Implementation summary includes every new config field and default.
  - [ ] Evidence files exist for Tasks 1-11.

  **QA Scenarios**:
  ```
  Scenario: Focused backend checks pass
    Tool: Bash
    Steps: Run all Definition of Done pytest commands and `uv run ruff check` for changed Python paths.
    Expected: Exit code `0` for each command or documented pre-existing failure with exact output.
    Evidence: .sisyphus/evidence/task-12-focused-checks.txt

  Scenario: Summary contains rollout limits
    Tool: Bash
    Steps: Read implementation summary artifact.
    Expected: Summary states semantic chunking is opt-in, provider boundary disabled by default, existing corpora not reprocessed, ontology suggestions require review.
    Evidence: .sisyphus/evidence/task-12-summary.txt
  ```

  **Commit**: NO | Message: `chore: verify semantic ontology rollout` | Files: summary/evidence artifacts only

## Final Verification Wave (MANDATORY — after ALL implementation tasks)
> 4 review agents run in PARALLEL. ALL must APPROVE. Present consolidated results to user and get explicit "okay" before completing.
> **Do NOT auto-proceed after verification. Wait for user's explicit approval before marking work complete.**
> **Never mark F1-F4 as checked before getting user's okay.** Rejection or user feedback -> fix -> re-run -> present again -> wait for okay.
- [x] F1. Plan Compliance Audit — oracle
  - Verify implementation follows this plan exactly, especially no direct `SemanticChunk` storage, no auto-promotion, and no auto-reindex.
- [x] F2. Code Quality Review — unspecified-high
  - Review changed Python/TS code for maintainability, async/provider safety, config validation, and test clarity.
- [x] F3. Real Manual QA — unspecified-high (+ playwright if UI)
  - Exercise dashboard Configuration/Graph/Review surfaces if services are available; otherwise record service-unavailable and run component/API tests.
- [x] F4. Scope Fidelity Check — deep
  - Confirm no advanced ontology admin workflow, prompt editor, provider-default behavior, unrelated refactors, or corpus mutation slipped in.

## Commit Strategy
- Commit per coherent deliverable only if the user requests commits.
- Recommended commit order:
  1. `feat(config): add semantic chunking and ontology controls`
  2. `feat(chunking): add semantic boundary planner`
  3. `feat(ingestion): wire semantic chunking toggle`
  4. `feat(graph): persist and validate ontology suggestions`
  5. `feat(api): add ontology review controls`
  6. `feat(dashboard): render dynamic graph ontology labels`
  7. `test: cover semantic chunking and ontology edge cases`
  8. `docs: document semantic chunking and ontology review`
- Never commit `.env`, secrets, local cert keys, or generated corpus artifacts.

## Success Criteria
- Semantic chunking is off by default and can be enabled through config/dashboard metadata.
- Enabled semantic chunking avoids sentence/meaning-breaking splits when possible, while enforcing hard caps and preserving parent/child storage contracts.
- Embedding/provider boundary detection is disabled by default and proven no-op by tests.
- Entity/relation extraction supports approved dynamic labels without collapsing everything to `CONCEPT`/`RELATED_TO`.
- Unknown labels become reviewed suggestions or follow configured policy with raw metadata preserved.
- Dashboard renders dynamic graph labels and exposes only core controls.
- Existing tests remain green, new edge-case tests cover the rollout, and final review agents approve before completion.
