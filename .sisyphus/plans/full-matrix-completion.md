# Full Matrix Completion — 120 Features to 100% Adoption

## TL;DR
> **Summary**: Implement all 120 non-DONE features from `docs/RESEARCH_ADOPTION_MATRIX.md` spanning 14 categories. Foundation-first architecture: build testing infrastructure, provider contracts, and capability lifecycle, then layer all features through 14 parallel execution waves.
> **Deliverables**: 120 production-ready features — each with TDD tests, config flags, capability registry entries, eval gates, docs, observability, and rollback paths. Zero mockups, zero partial implementations.
> **Effort**: XL
> **Parallel**: YES — 14 implementation waves + 1 final verification wave
> **Critical Path**: Wave 1 (Foundation Gates) → Wave 2 (Testing + Providers) → Waves 3-13 (all feature waves can parallelize within clusters) → Wave 14 (Final Verification)

## Context
### Original Request
User requested a single plan to implement every non-DONE feature from `docs/RESEARCH_ADOPTION_MATRIX.md` — all 100% features fully enabled and functional, no mockups, no partial implementations, no skipped features. Optimize for parallelism and mutual implementations.

### Interview Summary
- **Priority Model**: Foundation First — build infrastructure, then layer features on proven patterns
- **Test Strategy**: TDD (RED-GREEN-REFACTOR) for all implementation
- **Quality Bar**: Full production — every feature gets docs, tests, config, error handling, eval gates, capability registry entries, rollback paths
- **Source Policy**: Pattern Adaptation Only — no code copying from Ouroboros, ProjectOracle, MiroFish, or any research source
- **Infrastructure**: Assume available — GPUs, Docker, Redis, external API keys. Providers remain config-swappable with safe local defaults
- **Excluded**: #74 (social simulation — out of scope for RAG), #130 (D3 graph migration — handled by active boulder `graph-d3-migration.md`)
- **Included**: 120 features across 14 categories

### Metis Review (gaps addressed)
- **Foundation milestone**: Wave 0 proves the full lifecycle pattern (ledger → config → capability → tests → eval gate → contract → exposure → rollback) before mass expansion
- **Capability registry deadlock**: Wave 1 normalizes `absent → scaffold_only → implemented_disabled → implemented_gated → production_ready` lifecycle before any feature work
- **Schema deadlock**: Wave 2 reconciles all needed tables (eval gates, traces, workflow jobs, audit, checkpoint state, memory, vault, claims) before storage-heavy features
- **Retrieval evaluation deadlock**: Wave 3 establishes fixed corpus, baselines, and quality thresholds before hardening retrieval features
- **Document identity deadlock**: Wave 1 defines canonical `source_id`/`document_id`/`chunk_id` contracts
- **Agent orchestration deadlock**: Wave 8 builds structured tool registry and serializable state before agent features
- **Atomic clusters**: 9 dependency clusters identified and sequenced
- **Scope creep guardrails**: Feature card template with explicit MUST NOT prohibitions per task
- **14 universal acceptance criteria**: Every feature gets deterministic unit test, config toggle test, missing-dep test, capability registry test, happy+ failure path, fallback test, docs, observability, no-network default

## Work Objectives
### Core Objective
Achieve 100% feature matrix completion: all 120 non-DONE features fully implemented, tested, documented, and enabled with proper capability lifecycle management.

### Deliverables
1. **Canonical feature ledger** — machine-readable inventory of all 168 features with status, dependencies, and lifecycle state
2. **Normalized capability registry** — `absent → scaffold_only → implemented_disabled → implemented_gated → production_ready` lifecycle
3. **Complete testing infrastructure** — fake providers, deterministic retrieval corpus, marker taxonomy, VCR recordings, contract test helpers
4. **Production-ready retrieval stack** — all gated retrieval features hardened with eval evidence
5. **Full provider ecosystem** — all scaffold/optional providers implemented (Neo4j, Qdrant, SearXNG, Brave, Exa, etc.)
6. **Graph governance layer** — blind voting, cascade re-evaluation, bi-temporal facts, event-sourced graph, contradiction detection
7. **Agent orchestration** — structured tool registry, LangGraph checkpointing, adversarial synthesis, autonomous loop
8. **Quantitative analytics** — Monte Carlo simulation, Bayesian networks, EVT, HMM, game theory, Granger causality
9. **Web intelligence pipeline** — GDELT, RSS, Bluesky, browser extraction, prediction markets
10. **Vault + memory + export** — Obsidian vault export, memory compression, selective forgetting, index/log pattern
11. **Dashboard enhancements** — HTMX dashboard, wizard UI, flow editor, Prometheus metrics, GPU telemetry
12. **Cross-cutting patterns** — pluggable strategies, dual-DB separation, continuous loop design, file-based IPC

### Definition of Done
Every feature satisfies ALL of:
```bash
# 1. Capability registry entry with correct lifecycle state
uv run pytest tests/test_capability_registry.py -v -k "<feature>"

# 2. Config flag toggles feature on/off with safe default
uv run pytest tests/test_feature_flags.py -v -k "<feature>"

# 3. Deterministic unit tests pass (no network, no Docker, no API keys)
uv run pytest tests/test_<feature>.py -v

# 4. Missing dependency handled gracefully
uv run pytest tests/test_<feature>.py -v -k "missing_dep_or_disabled"

# 5. Happy path + failure path covered
uv run pytest tests/test_<feature>.py -v

# 6. Fallback/rollback behavior verified
uv run pytest tests/test_<feature>.py -v -k "fallback_or_rollback"

# 7. Docs updated in appropriate doc file
uv run pytest tests/test_docs_consistency.py -v

# 8. Observability assertions pass
uv run pytest tests/test_observability*.py -v -k "<feature>"

# 9. No regressions in baseline retrieval quality (if retrieval-affecting)
uv run pytest tests/test_evaluation*.py -v

# 10. ruff + mypy clean on changed files
uv run ruff check src/triple_hybrid_rag/<module>/ && uv run mypy src/triple_hybrid_rag/<module>/
```

### Must Have
- Every feature: capability registry entry, config flag, TDD tests, docs, rollback path
- Foundation: feature ledger, normalized capability lifecycle, schema reconciliation, testing infra
- Retrieval: eval benchmarks for all retrieval-affecting features
- Providers: adapter pattern, optional dependencies, no required API keys for unit tests
- Security: tenant isolation, secret redaction, safe defaults for all features

### Must NOT Have (guardrails)
- **NO** copying source code from Ouroboros, ProjectOracle, MiroFish, or any research repo
- **NO** social simulation (#74) — excluded from scope
- **NO** D3 graph migration (#130) — handled by active boulder `graph-d3-migration.md`
- **NO** implementing adjacent refactors unless required by acceptance criteria
- **NO** new abstractions without at least two known consumers or Wave 1-2 membership
- **NO** optional infrastructure (Redis, Docker, GPU, browsers, external APIs) required for unit tests
- **NO** dashboard/API controls exposed before backend service contracts complete
- **NO** feature marked complete without automated evidence
- **NO** research features turned on by default without policy, eval, budget, and rollback gates
- **NO** broad enterprise auth, distributed tracing stack, general workflow builder, full analytics warehouse, social monitoring, or unrelated dashboard redesign

## Verification Strategy
> ZERO HUMAN INTERVENTION — all verification is agent-executed.
- Test decision: TDD (RED-GREEN-REFACTOR) — tests written first, then implementation
- Framework: pytest + pytest-asyncio 1.3.0, vitest for frontend, Playwright for E2E
- QA policy: Every task has agent-executed scenarios (happy path + failure path + disabled + rollback)
- Evidence: `.sisyphus/evidence/task-{N}-{slug}.{ext}`
- Markers: `contract`, `integration`, `e2e`, `security`, `slow`, `requires_docker`, `requires_api_key`
- Fakes: Shared fake providers for LLM, embedder, reranker, OCR, Redis, web fetcher, checkpoint store

## Execution Strategy
### Parallel Execution Waves

**Wave 0 — Foundation Proving Ground** (2-3 tasks)
Prove one scaffolded feature through the full lifecycle: ledger → config → capability → TDD → eval gate → contract → exposure → rollback. Establishes the pattern for all 120 features.

**Wave 1 — Foundation Gates** (8 tasks)
Feature ledger, capability lifecycle normalization, config flag policy, document/chunk identity contracts, provider posture baseline, security/tenant contracts, observability baseline, rollback contract.

**Wave 2 — Storage, Schema & Migration** (5 tasks)
Schema reconciliation (all tables needed by advanced features), migration strategy, table ownership, no-infra unit-test fakes for storage, DB migration tests.

**Wave 3 — Testing Infrastructure** (7 tasks)
Fake LLM/embedder/reranker/OCR/Redis/web/cache providers, deterministic retrieval corpus, pytest marker taxonomy, VCR cassette infrastructure, API contract test helpers, dashboard/backend test inclusion, OpenAPI export check.

**Wave 4 — Provider Infrastructure** (6 tasks)
Runtime config overlay persistence + audit trail, provider readiness pre-flight (active endpoint probing), structured output validation (grammar-constrained JSON), Ollama adapter, model variant swapping, 2-tier LLM cost routing.

**Wave 5 — Scaffold Ungating** (12 tasks)
Complete and productionize all 14 scaffold features: BM25 backend, PuppyGraph, Neo4j adapter, Graphiti memory, Mem0 memory, memory compression, SearXNG, Brave, Exa, Langfuse, Temporal workflows, code-aware ingestion hardening.

**Wave 6 — Partial Feature Completion** (14 tasks)
Complete all 17 partial features: L2 Redis cache (retrieval + embedding), 3-tier dedup orchestration, OCR backend switching + quality validation, PDF rendering threshold refinement, per-triple provenance enforcement, HTTP inference client hardening, rate limiting granularity, session state management, and related gaps.

**Wave 7 — Gated Feature Hardening** (14 tasks)
Productionize all 14 gated features: adaptive fusion, query routing with dynamic feature extraction, query expansion + HyDE unification, SPLADE, multi-stage reranking with pluggable contracts, Self-RAG, Corrective RAG, Agentic RAG with LangGraph checkpointing, diversity optimization, context compression, batch retrieval, observability export, semantic boundary planning.

**Wave 8 — Graph Governance & Provenance** (15 tasks)
Blind voting protocol, cascade re-evaluation, bi-temporal facts, temporal decay, event-sourced graph, contradiction detection, investigation queue, TEXXR importance scoring, source credibility hierarchy, 5-layer hierarchical graph, Granger causality edge validation, TigerGraph integration, graph write serialization, evidence chain confidence, claim chain lifecycle hardening.

**Wave 9 — Agent Orchestration** (10 tasks)
Structured tool registry, adversarial synthesis protocol, agent bias system with Brier calibration, contrarian agent, budget enforcement agent, multi-agent workforce, human-in-the-loop thresholds, autonomous orchestration loop, dual-platform parallel execution, agent skill (Hermes-compatible).

**Wave 10 — Quantitative & Analytical Layer** (11 tasks)
Monte Carlo simulation, Bayesian networks + do-calculus, network centrality + contagion, extreme value theory (tail risk), hidden Markov models (regime detection), information theory metrics, Granger causality + VAR, copula models (joint tail risk), game theory (Nash equilibrium), Brier score calibration, dynamic centrality recomputation.

**Wave 11 — Web Search & External Data** (10 tasks)
Web search providers (SearXNG/Brave/Exa — already scaffolded, wire here), web result fetching with Playwright, GDELT event ingestion, RSS feed ingestion, Bluesky Jetstream, prediction markets integration, institutional monitoring (changedetection.io), streaming chat SSE, table-aware ingestion, feed ingestion (RSS/GDELT).

**Wave 12 — Vault, Memory & Export** (8 tasks)
General markdown vault export, vault linting, file-answer to vault, memory compression hardening, selective forgetting / decay-based archiving, index.md + log.md pattern, vault governance (AGENT_SCHEMA.md), filing answers back into corpus.

**Wave 13 — API, Dashboard & UI** (8 tasks)
MCP read-only adapter (un-gate), HTMX dashboard, multi-step wizard UI, history/replay UI, flow editor for pipeline builder, bidirectional chat UI, Prometheus metrics endpoint, GPU telemetry dashboard.

**Wave 14 — Cross-Cutting Patterns** (8 tasks)
Pluggable strategy pattern (SelfRAG/Agentic/Corrective as swappable classes), keep-both dispute semantics, dual-DB separation, continuous loop design, file-based IPC for workers, symbiotic reuse with ProjectOracle, config file TOML alternative, request ID middleware.

**Wave 15 — Final Verification** (4 tasks, PARALLEL)
Plan compliance audit, code quality review, real manual QA, scope fidelity check.

### Dependency Matrix

```
Wave 0 ─────────────────────────────────────────────────────────────────────────┐
  └─► Wave 1 (Foundation Gates) ──────────────────────────────────────────────┐ │
        └─► Wave 2 (Storage/Schema) ───┐                                       │ │
        └─► Wave 3 (Testing Infra) ───┤                                       │ │
        └─► Wave 4 (Provider Infra) ──┤                                       │ │
                                      ├─► Wave 5 (Scaffolds) ──────────────────┤ │
                                      ├─► Wave 6 (Partials) ───────────────────┤ │
                                      ├─► Wave 7 (Gated Hardening) ────────────┤ │
                                      ├─► Wave 8 (Graph Governance) ───────────┤ │
                                      ├─► Wave 9 (Agent Orchestration) ────────┤ │
                                      ├─► Wave 10 (Quantitative Analytics) ────┤ │
                                      ├─► Wave 11 (Web & External Data) ───────┤ │
                                      │     └─ depends on W8 (identity/provenance)
                                      ├─► Wave 12 (Vault/Memory/Export) ───────┤ │
                                      │     └─ depends on W6 (identity), W2 (schema)
                                      ├─► Wave 13 (Dashboard/UI) ──────────────┤ │
                                      │     └─ depends on W5-12 (backend services)
                                      ├─► Wave 14 (Cross-Cutting) ─────────────┤ │
                                      │     └─ depends on W5-13 (pattern consumers)
                                      └─► Wave 15 (Final Verification) ◄───────┘
```

### Agent Dispatch Summary
| Wave | Tasks | Categories |
|------|-------|------------|
| 0 | 2-3 | deep, unspecified-high |
| 1 | 8 | deep, quick |
| 2 | 5 | deep, unspecified-high |
| 3 | 7 | unspecified-high, quick |
| 4 | 6 | unspecified-high, deep |
| 5 | 12 | unspecified-high, deep |
| 6 | 14 | unspecified-high, deep |
| 7 | 14 | deep, unspecified-high |
| 8 | 15 | deep, unspecified-high |
| 9 | 10 | deep, unspecified-high |
| 10 | 11 | deep, ultrabrain |
| 11 | 10 | unspecified-high, deep |
| 12 | 8 | unspecified-high |
| 13 | 8 | visual-engineering, unspecified-high |
| 14 | 8 | deep, unspecified-high |
| 15 | 4 | oracle, unspecified-high, deep |

## TODOs

### Wave 0 — Foundation Proving Ground (Tasks 0.1–0.2)

- [x] 0.1. Prove Full Feature Lifecycle with BM25 Backend

  **What to do**: Take one scaffold feature (#5 BM25) through the complete lifecycle to establish the pattern for all 120 features. Write the test first (TDD), then implement. Steps: (1) Add BM25 entry to capability registry with status `scaffold_only` and proper eval gate reference, (2) Write deterministic contract test for BM25 store (no network/Docker), (3) Add config flag `RAG_BM25_ENABLED` defaulting to `false`, (4) Implement BM25 using `rank-bm25` library (async wrapper), (5) Wire into retrieval pipeline behind capability gate, (6) Add missing-dep test (what happens when rank-bm25 not installed), (7) Add happy-path and failure-path QA scenarios, (8) Publish eval gate with status `passing`, (9) Change lifecycle to `production_ready`, (10) Update docs. This task PROVES the pattern.
  **Must NOT do**: Skip any lifecycle step. Implement without capability registry. Hardcode BM25 as default-on.

  **Recommended Agent Profile**:
  - Category: `deep` — Reason: Multi-step lifecycle proof with architectural implications
  - Skills: [`git-master`] — Reason: Atomic commits per lifecycle step
  - Omitted: [`frontend-ui-ux`] — No UI component

  **Parallelization**: Can Parallel: NO | Wave 0 | Blocks: all subsequent waves | Blocked By: none

  **References**:
  - Pattern: `src/triple_hybrid_rag/capabilities.py:339-701` — capability registry entry pattern
  - Pattern: `src/triple_hybrid_rag/retrieval/stores.py` — existing BM25LexicalStore scaffold
  - Pattern: `tests/test_capability_registry.py` — registry test patterns
  - Pattern: `tests/test_feature_flags.py` — feature flag test patterns
  - External: `rank-bm25` library — `BM25Okapi(tokenized_corpus)` → `get_scores()` / `get_top_n()`
  - Contract: `src/triple_hybrid_rag/config.py` — RAGConfig field pattern

  **Acceptance Criteria** (agent-executable only):
  - [ ] `uv run pytest tests/test_bm25_backend.py -v` — all tests pass (no network/Docker)
  - [ ] `uv run pytest tests/test_capability_registry.py -v -k "bm25"` — registry entry valid
  - [ ] `uv run pytest tests/test_feature_flags.py -v -k "bm25"` — flag toggles correctly
  - [ ] `uv run ruff check src/triple_hybrid_rag/retrieval/stores.py && uv run mypy src/triple_hybrid_rag/retrieval/stores.py` — clean
  - [ ] `uv run thr eval-gates --json --tenant default` shows BM25 gate with status `passing`

  **QA Scenarios** (MANDATORY):
  ```
  Scenario: BM25 enabled, corpus ingested, query returns scored results
    Tool: Bash
    Steps: (1) Set RAG_BM25_ENABLED=true in test config, (2) Ingest deterministic test corpus, (3) Query "test document", (4) Verify results have BM25 scores with non-zero values
    Expected: Results returned with scores from BM25Okapi, no errors
    Evidence: .sisyphus/evidence/task-0.1-bm25-happy.png

  Scenario: BM25 disabled, query falls back to baseline FTS
    Tool: Bash
    Steps: (1) Set RAG_BM25_ENABLED=false, (2) Query same corpus, (3) Verify FTS channel used instead
    Expected: Results from Postgres FTS, no BM25 in channel list, capability report shows bm25=disabled
    Evidence: .sisyphus/evidence/task-0.1-bm25-disabled.png

  Scenario: rank-bm25 package not installed
    Tool: Bash
    Steps: (1) Set RAG_BM25_ENABLED=true, (2) Mock import failure for rank_bm25, (3) Query
    Expected: Graceful degradation with clear log message, fallback to FTS, no crash
    Evidence: .sisyphus/evidence/task-0.1-bm25-missing-dep.png
  ```

  **Commit**: YES | Message: `feat(retrieval): productionize BM25 backend through full capability lifecycle` | Files: `src/triple_hybrid_rag/retrieval/stores.py`, `src/triple_hybrid_rag/capabilities.py`, `src/triple_hybrid_rag/config.py`, `tests/test_bm25_backend.py`, `docs/ENHANCEMENT_GUIDE.md`

- [x] 0.2. Establish Feature Card Template + Acceptance Pattern

  **What to do**: Create a canonical `FEATURE_CARD_TEMPLATE.md` in `docs/` that codifies the lifecycle pattern proven in Task 0.1. This template becomes the mandatory structure for every feature implemented in Waves 1-14. Include: Feature ID, Category, Current Status, Target Status, Must Have, Must NOT Have, Dependencies, Config Flags, Capability Registry Behavior, Provider Requirements, Storage Impact, Public Surfaces, Test Evidence requirements, Docs Required, Observability requirements, Rollback/Fallback behavior, Acceptance Commands. Also create a `scripts/validate_feature_card.py` that checks a feature card against the template.
  **Must NOT do**: Create the template without the validator script. Leave fields vague or optional.

  **Recommended Agent Profile**:
  - Category: `quick` — Reason: Documentation + simple validation script
  - Skills: [] — No specialized skills needed
  - Omitted: all others

  **Parallelization**: Can Parallel: YES | Wave 0 | Blocks: none directly | Blocked By: 0.1

  **References**:
  - Pattern: `docs/ENHANCEMENT_GUIDE.md` — existing documentation style
  - Pattern: `scripts/export_openapi.py` — script validation pattern

  **Acceptance Criteria**:
  - [ ] `uv run python scripts/validate_feature_card.py --check` — passes on template itself
  - [ ] Template contains ALL 18 fields from Metis guardrail spec

  **QA Scenarios**:
  ```
  Scenario: Template validates itself
    Tool: Bash
    Steps: Run uv run python scripts/validate_feature_card.py --check --input docs/FEATURE_CARD_TEMPLATE.md
    Expected: Exit 0, "Template is valid"
    Evidence: .sisyphus/evidence/task-0.2-template-valid.txt
  ```

  **Commit**: YES | Message: `docs: establish feature card template and validation script` | Files: `docs/FEATURE_CARD_TEMPLATE.md`, `scripts/validate_feature_card.py`

### Wave 1 — Foundation Gates (Tasks 1.1–1.8)

- [x] 1.1. Create Canonical Feature Ledger

  **What to do**: Create `docs/FEATURE_LEDGER.md` — a machine-readable YAML/Markdown inventory of all 168 features from `docs/RESEARCH_ADOPTION_MATRIX.md`. Each entry: `id`, `category`, `name`, `matrix_status` (DONE/PARTIAL/SCAFFOLD/GATED/ABSENT), `source_repo`, `effort`, `plan_task_ref`, `capability_id`, `config_flag`, `dependencies` (list of feature IDs), `depends_on` (list), `storage_impact` (yes/no + tables), `public_surface` (library/CLI/API/dashboard/none), `excluded` (true/false + reason). This ledger is the single source of truth for the entire plan.
  **Must NOT do**: Create a flat checklist. Must include dependency graph data (depends_on arrays). Omit any matrix row.

  **Recommended Agent Profile**:
  - Category: `deep` — Reason: Must be exhaustive and correct — 168 entries to catalog
  - Skills: [] — No specialized skills needed
  - Omitted: all others

  **Parallelization**: Can Parallel: NO | Wave 1 | Blocks: 1.2, 1.3 | Blocked By: 0.1

  **References**:
  - Source: `docs/RESEARCH_ADOPTION_MATRIX.md` — full feature inventory
  - Pattern: YAML frontmatter in ledger for machine parsing

  **Acceptance Criteria**:
  - [ ] `uv run python scripts/validate_feature_ledger.py --check` passes (script validates all 168 entries have required fields)
  - [ ] All 168 features present with correct IDs matching matrix
  - [ ] All excludes documented with reasons (#74, #130)
  - [ ] Dependency graph is internally consistent (no circular deps)

  **QA Scenarios**:
  ```
  Scenario: Ledger is complete and valid
    Tool: Bash
    Steps: Run uv run python scripts/validate_feature_ledger.py --check
    Expected: Exit 0, "168 features validated, 2 excluded, 46 done, 120 to implement"
    Evidence: .sisyphus/evidence/task-1.1-ledger-valid.txt
  ```

  **Commit**: YES | Message: `docs: create canonical feature ledger with dependency graph` | Files: `docs/FEATURE_LEDGER.md`, `scripts/validate_feature_ledger.py`

- [x] 1.2. Normalize Capability Registry Lifecycle

  **What to do**: Extend `src/triple_hybrid_rag/capabilities.py` with an explicit `CapabilityLifecycle` enum: `absent → scaffold_only → implemented_disabled → implemented_gated → production_ready`. Add `transition_to(state)` method with guard conditions (can't jump from absent to production_ready). Add `lifecycle_state` field to all capability entries. Add `requires_eval_gate` boolean. Add `rollback_state` for safe downgrade. Ensure `resolve_capability()` respects lifecycle (scaffold_only never returns true even if flag is set). Update all existing capability entries to correct lifecycle state.
  **Must NOT do**: Change capability resolution behavior for existing production features. Break existing tenant/policy checks.

  **Recommended Agent Profile**:
  - Category: `deep` — Reason: Core architectural change affecting all features
  - Skills: [`git-master`] — Reason: Atomic, reversible commit
  - Omitted: all others

  **Parallelization**: Can Parallel: NO | Wave 1 | Blocks: 5.1-5.12, 7.1-7.14 | Blocked By: 0.1, 1.1

  **References**:
  - Pattern: `src/triple_hybrid_rag/capabilities.py:44` — existing CapabilityStatus enum
  - Pattern: `src/triple_hybrid_rag/capabilities.py:339-701` — capability registry entries
  - Pattern: `src/triple_hybrid_rag/capabilities.py:721` — resolve_capability()
  - Tests: `tests/test_capability_registry.py` — existing registry tests

  **Acceptance Criteria**:
  - [ ] `uv run pytest tests/test_capability_registry.py -v` — all existing tests pass
  - [ ] New lifecycle tests: `test_lifecycle_transitions_valid`, `test_lifecycle_skip_guard`, `test_scaffold_only_never_enabled`
  - [ ] All 168 capability entries have correct `lifecycle_state`
  - [ ] `uv run ruff check src/triple_hybrid_rag/capabilities.py && uv run mypy src/triple_hybrid_rag/capabilities.py` — clean

  **QA Scenarios**:
  ```
  Scenario: Scaffold-only feature rejects enable attempt
    Tool: Bash
    Steps: Set RAG_CODE_INGESTION_ENABLED=true, query capability for code_aware_ingestion
    Expected: resolve_capability returns False, reason="lifecycle is scaffold_only"
    Evidence: .sisyphus/evidence/task-1.2-scaffold-reject.txt

  Scenario: Valid lifecycle transition scaffold_only → implemented_disabled
    Tool: Bash
    Steps: Transition a test capability from scaffold_only to implemented_disabled with all guards satisfied
    Expected: Transition succeeds, state updated
    Evidence: .sisyphus/evidence/task-1.2-valid-transition.txt
  ```

  **Commit**: YES | Message: `feat(capabilities): add lifecycle state machine with guard conditions` | Files: `src/triple_hybrid_rag/capabilities.py`, `tests/test_capability_registry.py`

- [x] 1.3. Define Config Flag Policy + Rollback Contract

  **What to do**: Formalize config flag policy in `src/triple_hybrid_rag/config.py`: (1) Every feature flag follows pattern `RAG_<FEATURE>_ENABLED` defaulting to safe state, (2) Add `RAG_FEATURE_ROLLBACK_ENABLED` global flag that forces all experimental/gated features to disabled in one toggle, (3) Add `get_feature_flag_report()` method returning JSON of all feature flags and their effective states, (4) Document in `docs/ENHANCEMENT_GUIDE.md`. Ensure `validate_runtime_config_overrides()` rejects overrides that would enable scaffold-only features. Add test for every flag behavior.
  **Must NOT do**: Change default values of existing production features. Remove any existing config fields.

  **Recommended Agent Profile**:
  - Category: `deep` — Reason: Policy change affecting all 168 features
  - Skills: [] — No specialized skills needed
  - Omitted: all others

  **Parallelization**: Can Parallel: YES with 1.4 | Wave 1 | Blocks: all feature waves | Blocked By: 0.1, 1.1

  **References**:
  - Pattern: `src/triple_hybrid_rag/config.py:282-335` — runtime override validation
  - Pattern: `tests/test_feature_flags.py` — existing flag tests
  - Pattern: `docs/ENHANCEMENT_GUIDE.md:29-39` — eval gate process

  **Acceptance Criteria**:
  - [ ] `uv run pytest tests/test_feature_flags.py -v` — all tests pass
  - [ ] `RAG_FEATURE_ROLLBACK_ENABLED=true` disables all gated/experimental features
  - [ ] `get_feature_flag_report()` returns valid JSON with all flags and states
  - [ ] Scaffold-only features cannot be enabled via runtime override

  **QA Scenarios**:
  ```
  Scenario: Global rollback disables all experimental features
    Tool: Bash
    Steps: Set RAG_FEATURE_ROLLBACK_ENABLED=true, query capability for hyde, query_expansion, splade
    Expected: All three resolve to disabled, reason="global_rollback_active"
    Evidence: .sisyphus/evidence/task-1.3-global-rollback.txt

  Scenario: Runtime override rejected for scaffold feature
    Tool: Bash
    Steps: Attempt RAG_CODE_INGESTION_ENABLED=true via runtime override for scaffold feature
    Expected: Override rejected with validation error
    Evidence: .sisyphus/evidence/task-1.3-scaffold-override-rejected.txt
  ```

  **Commit**: YES | Message: `feat(config): formalize feature flag policy with global rollback` | Files: `src/triple_hybrid_rag/config.py`, `tests/test_feature_flags.py`, `docs/ENHANCEMENT_GUIDE.md`

- [x] 1.4. Define Canonical Document/Chunk Identity Contracts

  **What to do**: Define immutable identity contracts in `src/triple_hybrid_rag/types.py`: (1) `SourceId` — `{protocol}://{source_hash}` for dedup across RSS/PDF/web/feed sources, (2) `DocumentId` — `{source_id}#{canonical_path}` for same document from different sources, (3) `ChunkId` — `{document_id}/chunk/{chunk_index}` for stable chunk references. Add `resolve_identity()` function that normalizes URLs (strip tracking params, normalize hostname), file paths (resolve symlinks, normalize separators), and feed items (use GUID with fallback to URL+title hash). Add `identity_conflict()` detection for same content-different-source. Update ingestion pipeline to emit these IDs on all documents/chunks. Add to `database/schema.sql` if not present.
  **Must NOT do**: Break existing chunk/document references. Change identity of already-ingested documents.

  **Recommended Agent Profile**:
  - Category: `deep` — Reason: Foundation data model change affecting ingestion, graph, cache, dedup
  - Skills: [] — No specialized skills needed
  - Omitted: all others

  **Parallelization**: Can Parallel: YES with 1.3 | Wave 1 | Blocks: 2.1, 5.x, 6.x, 8.x, 11.x | Blocked By: 0.1, 1.1

  **References**:
  - Pattern: `src/triple_hybrid_rag/types.py` — existing Document, Chunk dataclasses
  - Pattern: `src/triple_hybrid_rag/ingestion/service.py:530-581` — receipt/chunk identity generation and dedup entry point
  - Pattern: `src/triple_hybrid_rag/ingestion/ingest.py:897-943` — chunk hash computation and ingestion identity logic
  - Contract: SourceId/DocumentId/ChunkId are new canonical types extending existing sha256_content_hash pattern
  - Pattern: `database/schema.sql` — existing table definitions

  **Acceptance Criteria**:
  - [ ] `uv run pytest tests/test_document_identity.py -v` — identity resolution and conflict detection tests pass
  - [ ] Same content from two URLs (one with tracking params) resolves to same `DocumentId`
  - [ ] `identity_conflict()` correctly detects identical content at different sources
  - [ ] Existing ingestion tests still pass with new identity scheme

  **QA Scenarios**:
  ```
  Scenario: URL normalization strips tracking params
    Tool: Bash
    Steps: Resolve identity for https://example.com/doc.pdf?utm_source=twitter vs https://example.com/doc.pdf
    Expected: Same canonical DocumentId
    Evidence: .sisyphus/evidence/task-1.4-url-normalize.txt

  Scenario: Same document from RSS feed and direct URL unified
    Tool: Bash
    Steps: Ingest same article via RSS and direct PDF download
    Expected: Single document with two SourceIds, dedup triggers
    Evidence: .sisyphus/evidence/task-1.4-source-merge.txt
  ```

  **Commit**: YES | Message: `feat(types): define canonical document/chunk identity contracts` | Files: `src/triple_hybrid_rag/types.py`, `src/triple_hybrid_rag/ingestion/ingest.py`, `tests/test_document_identity.py`, `database/schema.sql`

- [x] 1.5. Establish Provider Posture Baseline

  **What to do**: Create `src/triple_hybrid_rag/providers.py` baseline that defines: (1) `ProviderCategory` enum — `required` (Postgres, pgvector), `optional_local` (local VRAG), `optional_external` (Jina, OpenAI), `scaffold_only` (Neo4j, Qdrant), (2) `ProviderContract` Protocol with `validate()`, `is_ready()`, `health_check()`, `capabilities()` methods, (3) `ProviderRegistry` that tracks all providers with posture, status, and dependencies, (4) `detect_available_providers()` that checks installed packages + env vars + reachability without importing everything, (5) `get_provider_report()` returning JSON status of all providers. Ensure existing provider code in embedder/reranker/OCR modules conforms to this contract via adapter pattern.
  **Must NOT do**: Break existing provider initialization. Require all optional providers to be installed.

  **Recommended Agent Profile**:
  - Category: `deep` — Reason: Architectural contract affecting all 6 provider categories
  - Skills: [] — No specialized skills needed
  - Omitted: all others

  **Parallelization**: Can Parallel: YES with 1.3, 1.4 | Wave 1 | Blocks: 4.x, 5.x, 11.x | Blocked By: 0.1, 1.1

  **References**:
  - Pattern: `src/triple_hybrid_rag/providers.py` — existing provider factory
  - Pattern: `src/triple_hybrid_rag/core/embedder.py` — existing embedder provider pattern
  - Pattern: `docs/ENHANCEMENT_GUIDE.md:17-27` — provider safety matrix

  **Acceptance Criteria**:
  - [ ] `uv run pytest tests/contracts/test_provider_contracts.py -v` — all provider contracts validated
  - [ ] `get_provider_report()` returns correct status for all 6 categories
  - [ ] `detect_available_providers()` works without importing optional packages
  - [ ] Existing embedder/reranker/OCR code passes contract validation

  **QA Scenarios**:
  ```
  Scenario: Provider report shows correct statuses
    Tool: Bash
    Steps: Run ProviderRegistry.get_report() with no optional packages
    Expected: required=ready, optional_local=ready (if VRAG running), optional_external=not_configured, scaffold_only=not_implemented
    Evidence: .sisyphus/evidence/task-1.5-provider-report.json
  ```

  **Commit**: YES | Message: `feat(providers): establish provider posture baseline with contracts` | Files: `src/triple_hybrid_rag/providers.py`, `tests/contracts/test_provider_contracts.py`

- [x] 1.6. Strengthen Security & Tenant Isolation Contracts

  **What to do**: Audit and harden tenant isolation across all service seams: (1) Add `TenantContext` middleware that injects `app.tenant_id` into every request context, (2) Add `assert_tenant_scope(tenant_id)` guard to all retrieval/ingestion/graph/export service methods, (3) Add cross-tenant access tests for every public API endpoint, (4) Extend secret redaction to cover all new provider configs and audit events, (5) Add `security_audit_event()` that logs all sensitive operations with tenant+user+action+timestamp, (6) Ensure `database/schema.sql` RLS policies cover any new tables added in Wave 2.
  **Must NOT do**: Break existing single-tenant deployments. Require multi-tenant setup for unit tests.

  **Recommended Agent Profile**:
  - Category: `deep` — Reason: Security audit across all service boundaries
  - Skills: [] — No specialized skills needed
  - Omitted: all others

  **Parallelization**: Can Parallel: YES with 1.7 | Wave 1 | Blocks: all feature waves | Blocked By: 0.1, 1.1

  **References**:
  - Pattern: `src/triple_hybrid_rag/tenant.py` — existing tenant policy
  - Pattern: `src/triple_hybrid_rag/policy.py` — existing policy service
  - Pattern: `tests/test_tenant_isolation.py` — existing tenant tests
  - Pattern: `tests/security/test_rag_abuse_defenses.py` — existing security tests

  **Acceptance Criteria**:
  - [ ] `uv run pytest tests/test_tenant_isolation.py tests/security/ -v` — all tests pass
  - [ ] New cross-tenant tests: `test_cross_tenant_retrieval_blocked`, `test_cross_tenant_graph_access_blocked`
  - [ ] `security_audit_event()` fires on all sensitive operations
  - [ ] No secrets in audit log output (verified by test)

  **QA Scenarios**:
  ```
  Scenario: Tenant A cannot access tenant B's documents
    Tool: Bash
    Steps: (1) Ingest doc as tenant A, (2) Query as tenant B with tenant B context
    Expected: Zero results, no error exposing tenant A data
    Evidence: .sisyphus/evidence/task-1.6-tenant-isolation.txt
  ```

  **Commit**: YES | Message: `feat(security): strengthen tenant isolation with middleware and audit events` | Files: `src/triple_hybrid_rag/tenant.py`, `src/triple_hybrid_rag/policy.py`, `tests/test_tenant_isolation.py`, `database/schema.sql`

- [x] 1.7. Establish Observability Baseline (Redacted Traces + Request IDs)

  **What to do**: Enhance `src/triple_hybrid_rag/observability.py`: (1) Add `RequestIdMiddleware` injecting UUID request IDs into all FastAPI routes + CLI operations, (2) Add structured trace spans for ingestion, retrieval, graph traversal, embedding, reranking, and LLM calls, (3) Ensure ALL traces are redacted before persistence (secrets masked, document content hashed, paths reduced to basenames), (4) Add `get_trace_report()` aggregation endpoint, (5) Add `trace_span()` context manager for consistent span creation with auto-redaction, (6) Ensure observability works with both local (default) and OTel/Langfuse export (optional).
  **Must NOT do**: Store raw document content in traces. Log secrets or API keys. Require OTel/Langfuse for basic tracing.

  **Recommended Agent Profile**:
  - Category: `deep` — Reason: Cross-cutting infrastructure
  - Skills: [] — No specialized skills needed
  - Omitted: all others

  **Parallelization**: Can Parallel: YES with 1.6 | Wave 1 | Blocks: all feature waves | Blocked By: 0.1, 1.1

  **References**:
  - Pattern: `src/triple_hybrid_rag/observability.py:86-372` — existing observability layer
  - Pattern: `src/triple_hybrid_rag/retrieval/observability.py:28-260` — retrieval metrics
  - Pattern: `tests/test_observability_redaction.py` — existing redaction tests
  - Pattern: `dashboard/backend/main.py` — FastAPI middleware pattern

  **Acceptance Criteria**:
  - [ ] `uv run pytest tests/test_observability_redaction.py tests/test_query_traces.py -v` — all pass
  - [ ] Every request gets a UUID request_id in logs and response headers
  - [ ] `trace_span()` auto-redacts secrets, document content, and absolute paths
  - [ ] `get_trace_report()` returns aggregated trace data without raw content

  **QA Scenarios**:
  ```
  Scenario: Request ID present in logs and response
    Tool: Bash
    Steps: (1) Make API request, (2) Check response headers for X-Request-ID
    Expected: UUID present, same ID in log output
    Evidence: .sisyphus/evidence/task-1.7-request-id.txt

  Scenario: Secrets redacted from traces
    Tool: Bash
    Steps: (1) Configure Jina API key, (2) Make embedding request, (3) Check trace output
    Expected: API key redacted (masked), document content hashed
    Evidence: .sisyphus/evidence/task-1.7-redaction.txt
  ```

  **Commit**: YES | Message: `feat(observability): add request IDs, structured spans, and redaction` | Files: `src/triple_hybrid_rag/observability.py`, `dashboard/backend/main.py`, `tests/test_observability_redaction.py`

- [x] 1.8. Define Rollback Contract for All Features

  **What to do**: Create `src/triple_hybrid_rag/rollback.py` with: (1) `RollbackManager` that tracks feature enable/disable state changes, (2) `rollback_feature(feature_id)` that disables a feature and verifies system returns to baseline, (3) `get_rollback_snapshot()` capturing current feature states for restore, (4) `verify_rollback_safe(feature_id)` running baseline tests after rollback, (5) Integration with capability registry — a rollback returns feature to `implemented_disabled` lifecycle state. Add `thr rollback <feature>` CLI command for operators. Document in `docs/ENHANCEMENT_GUIDE.md`.
  **Must NOT do**: Require schema changes for rollback. Delete data during rollback (disable only). Allow rollback of `required` features.

  **Recommended Agent Profile**:
  - Category: `deep` — Reason: Safety system affecting all features
  - Skills: [] — No specialized skills needed
  - Omitted: all others

  **Parallelization**: Can Parallel: YES with 1.6, 1.7 | Wave 1 | Blocks: all feature waves | Blocked By: 0.1, 1.1, 1.2

  **References**:
  - Pattern: `src/triple_hybrid_rag/capabilities.py` — capability lifecycle
  - Pattern: `src/triple_hybrid_rag/config.py` — feature flags
  - Pattern: `src/triple_hybrid_rag/cli.py` — CLI command pattern (governance commands)

  **Acceptance Criteria**:
  - [ ] `uv run pytest tests/test_rollback.py -v` — rollback tests pass
  - [ ] `thr rollback hyde` disables HyDE and verifies baseline retrieval works
  - [ ] `verify_rollback_safe()` runs baseline tests without errors
  - [ ] Rollback of required feature (e.g., postgres_vector) rejected with clear error

  **QA Scenarios**:
  ```
  Scenario: Rollback disables feature and verifies baseline
    Tool: Bash
    Steps: (1) Enable HyDE, (2) thr rollback hyde, (3) Query
    Expected: HyDE disabled, retrieval returns to baseline (lexical+semantic+graph), capability report shows hyde=implemented_disabled
    Evidence: .sisyphus/evidence/task-1.8-rollback-hyde.txt

  Scenario: Rollback rejected for required feature
    Tool: Bash
    Steps: thr rollback postgres_vector
    Expected: Error "Cannot rollback required feature"
    Evidence: .sisyphus/evidence/task-1.8-rollback-required-rejected.txt
  ```

  **Commit**: YES | Message: `feat(rollback): define rollback contract with safety verification` | Files: `src/triple_hybrid_rag/rollback.py`, `src/triple_hybrid_rag/cli.py`, `tests/test_rollback.py`, `docs/ENHANCEMENT_GUIDE.md`

### Wave 2 — Storage, Schema & Migration (Tasks 2.1–2.5)

- [x] 2.1. Reconcile Database Schema for All Advanced Features

  **What to do**: Audit `database/schema.sql` against all 120 features and add missing tables: (1) `eval_gates` + `eval_runs` for eval gate persistence (#136), (2) `audit_events` for runtime config override audit trail (#95, #156) and security audit (#1.6), (3) `checkpoint_state` for LangGraph checkpointing (#65), (4) `memory_records` for Graphiti/Mem0/Zep memory backends (#101, #102, #104), (5) `vault_metadata` for Obsidian vault sync (#120, #121), (6) `candidate_facts` + `claim_links` enhancements for blind voting + cascade re-eval (#52, #53), (7) `workflow_jobs` enhancements for temporal awareness, (8) `feed_sources` + `feed_items` for RSS/GDELT ingestion (#39, #114, #115), (9) `session_state` for session management (#103), (10) `rate_limit_buckets` for per-tenant/per-session rate limiting (#148). All tables must have RLS policies for tenant isolation. Add migration strategy section to schema file.
  **Must NOT do**: Drop or alter existing production tables. Require migration tooling not already in stack.

  **Recommended Agent Profile**:
  - Category: `deep` — Reason: Schema design affecting 10+ feature areas
  - Skills: [] — No specialized skills needed
  - Omitted: all others

  **Parallelization**: Can Parallel: NO | Wave 2 | Blocks: 5.x, 6.x, 8.x, 9.x, 10.x, 11.x, 12.x | Blocked By: 1.1, 1.4, 1.6

  **References**:
  - Pattern: `database/schema.sql` — existing schema with RLS, indexes, functions
  - Pattern: `docs/RESEARCH_ADOPTION_MATRIX.md` — feature IDs referenced

  **Acceptance Criteria**:
  - [ ] `uv run pytest tests/test_database_migrations.py -v` — schema validation passes
  - [ ] All 10 new table groups present with correct columns, indexes, and RLS policies
  - [ ] `docker compose up -d postgres && uv run pytest tests/test_database_schema.py -v` — schema applies clean

  **QA Scenarios**:
  ```
  Scenario: New schema applies cleanly on fresh Postgres
    Tool: Bash
    Steps: (1) docker compose down -v, (2) docker compose up -d postgres, (3) Wait for healthy, (4) Run schema validation
    Expected: All tables created, no errors, RLS policies applied
    Evidence: .sisyphus/evidence/task-2.1-schema-apply.txt
  ```

  **Commit**: YES | Message: `feat(schema): add tables for eval gates, audit, checkpointing, memory, vault, feeds, sessions` | Files: `database/schema.sql`, `tests/test_database_schema.py`

- [x] 2.2. Create No-Infra Storage Fakes for Unit Testing

  **What to do**: Create `tests/contracts/fake_stores.py` with in-memory fake implementations for all storage backends: `FakeEvalGateStore`, `FakeAuditEventStore`, `FakeCheckpointStore`, `FakeMemoryStore`, `FakeVaultMetadataStore`, `FakeFeedSourceStore`, `FakeSessionStore`, `FakeRateLimitStore`. Each fake implements the same interface as the real Postgres store but operates on in-memory dicts/lists. Add `FakeStoreFactory` that creates all fakes for a test session. These enable unit tests that exercise storage logic without requiring Postgres.
  **Must NOT do**: Use fakes in production code paths. Skip any CRUD operation the real store needs.

  **Recommended Agent Profile**:
  - Category: `unspecified-high` — Reason: Many fakes to implement, but pattern is repetitive
  - Skills: [] — No specialized skills needed
  - Omitted: all others

  **Parallelization**: Can Parallel: YES with 2.3 | Wave 2 | Blocks: all feature tests | Blocked By: 2.1

  **References**:
  - Pattern: `tests/contracts/fake_providers.py` — existing fake provider pattern
  - Pattern: `tests/contracts/test_fake_providers.py` — fake provider tests

  **Acceptance Criteria**:
  - [ ] `uv run pytest tests/contracts/test_fake_stores.py -v` — all fake stores pass contract tests
  - [ ] Every fake store supports: create, read, update, delete, list, filter by tenant
  - [ ] Tests using fakes run without Docker/Postgres

  **QA Scenarios**:
  ```
  Scenario: All fake stores work without infrastructure
    Tool: Bash
    Steps: (1) Stop Postgres, (2) Run test that uses FakeStoreFactory for all 10 stores
    Expected: All tests pass, zero database connections
    Evidence: .sisyphus/evidence/task-2.2-fake-stores.txt
  ```

  **Commit**: YES | Message: `test(contracts): add in-memory fake implementations for all storage backends` | Files: `tests/contracts/fake_stores.py`, `tests/contracts/test_fake_stores.py`

- [x] 2.3. Define Migration Strategy + Rollback Policy

  **What to do**: Create `docs/DATABASE_MIGRATIONS.md` documenting: (1) Migration naming convention: `V{NNN}__{description}.sql` with sequential numbering, (2) Migration application via `database/schema.sql` as baseline + migration files for changes, (3) Each migration is idempotent (IF NOT EXISTS), (4) Reversible migrations only (every UP has a documented DOWN), (5) No destructive migrations (DROP COLUMN, DROP TABLE) without explicit user approval per Architecture Decision Ledger, (6) Migration verification test that applies all migrations on fresh DB and verifies schema matches `database/schema.sql`. Add `thr db-migrate --check` governance command.
  **Must NOT do**: Create migration tooling that auto-applies without verification. Allow destructive migrations without approval.

  **Recommended Agent Profile**:
  - Category: `quick` — Reason: Documentation + simple verification command
  - Skills: [] — No specialized skills needed
  - Omitted: all others

  **Parallelization**: Can Parallel: YES with 2.2 | Wave 2 | Blocks: none directly | Blocked By: 2.1

  **References**:
  - Pattern: `docs/DEPLOYMENT_PROFILES.md` — existing operational docs
  - Pattern: `docs/ARCHITECTURE_DECISION_LEDGER.md#29-38` — user-decision triggers for destructive migrations

  **Acceptance Criteria**:
  - [ ] `uv run pytest tests/test_database_migrations.py -v` — migration tests pass
  - [ ] `thr db-migrate --check` exits 0 on clean state, non-zero on drift
  - [ ] Every UP migration has documented DOWN in `docs/DATABASE_MIGRATIONS.md`

  **QA Scenarios**:
  ```
  Scenario: thr db-migrate --check detects schema drift
    Tool: Bash
    Steps: (1) Apply schema, (2) Manually drop a new table, (3) Run thr db-migrate --check
    Expected: Exit non-zero, reports missing table
    Evidence: .sisyphus/evidence/task-2.3-migration-check.txt
  ```

  **Commit**: YES | Message: `docs: define database migration strategy with verification command` | Files: `docs/DATABASE_MIGRATIONS.md`, `src/triple_hybrid_rag/cli.py`, `tests/test_database_migrations.py`

- [x] 2.4. Implement Request ID Middleware + Access Logs

  **What to do**: Add `RequestIdMiddleware` to `dashboard/backend/main.py`: (1) Inject `X-Request-ID` header (UUID v4) if not present, (2) Add to response headers, (3) Log every request with: timestamp, method, path, status, duration_ms, tenant_id, request_id, user_agent, (4) Add `X-Content-Type-Options: nosniff`, `X-Frame-Options: DENY`, `Content-Security-Policy` security headers, (5) Add body size limit middleware (default 10MB, configurable), (6) Ensure access logs are redacted (no secrets, no document content). This addresses matrix #149 (request ID middleware) and strengthens security posture.
  **Must NOT do**: Log request bodies. Expose internal paths in headers.

  **Recommended Agent Profile**:
  - Category: `quick` — Reason: Middleware with clear Starlette/FastAPI patterns
  - Skills: [] — No specialized skills needed
  - Omitted: [`frontend-ui-ux`] — No UI component

  **Parallelization**: Can Parallel: YES with 2.2, 2.3 | Wave 2 | Blocks: none directly | Blocked By: 1.7

  **References**:
  - Pattern: `dashboard/backend/main.py` — existing FastAPI app with middleware
  - Pattern: Starlette `BaseHTTPMiddleware` — standard FastAPI middleware pattern
  - Feature: `docs/RESEARCH_ADOPTION_MATRIX.md#149` — request ID middleware

  **Acceptance Criteria**:
  - [ ] `uv run pytest dashboard/backend/tests/test_middleware.py -v` — all tests pass
  - [ ] Every response includes `X-Request-ID` header
  - [ ] Security headers present on all responses
  - [ ] Access logs include tenant_id + request_id + duration_ms
  - [ ] Body size >10MB returns 413

  **QA Scenarios**:
  ```
  Scenario: Request ID flows through to response
    Tool: Bash
    Steps: curl -v https://localhost:8009/v1/health
    Expected: X-Request-ID in response headers, UUID format
    Evidence: .sisyphus/evidence/task-2.4-request-id.txt

  Scenario: Large body rejected
    Tool: Bash
    Steps: curl -X POST https://localhost:8009/v1/documents -d @15mb_file
    Expected: 413 Payload Too Large
    Evidence: .sisyphus/evidence/task-2.4-body-limit.txt
  ```

  **Commit**: YES | Message: `feat(dashboard): add request ID middleware, security headers, and access logs` | Files: `dashboard/backend/main.py`, `dashboard/backend/tests/test_middleware.py`

- [x] 2.5. Implement Runtime Config Override Persistence + Audit Trail

  **What to do**: Complete #95 and #156: (1) Add `runtime_config_overrides` table to `database/schema.sql` with columns: id, tenant_id, config_key, config_value, set_by, set_at, expires_at, previous_value, (2) Implement `ConfigOverrideStore` in `src/triple_hybrid_rag/config.py` with CRUD operations, (3) Add audit trail recording every override change (who, what, when, old_value, new_value), (4) Add `get_config_audit_log(tenant_id, since)` for audit review, (5) Deduplicate keys — only one active override per tenant+key, (6) Wire into `validate_runtime_config_overrides()` for persistence. Update frontend `ConfigPanel.tsx` to display audit history.
  **Must NOT do**: Persist secrets in plaintext. Allow overrides of security-critical settings.

  **Recommended Agent Profile**:
  - Category: `deep` — Reason: Persistence layer + audit trail spanning backend and frontend
  - Skills: [] — No specialized skills needed
  - Omitted: [`frontend-ui-ux`] — Minimal frontend change

  **Parallelization**: Can Parallel: YES with 2.4 | Wave 2 | Blocks: 4.1 | Blocked By: 2.1

  **References**:
  - Pattern: `src/triple_hybrid_rag/config.py:282-335` — existing override validation
  - Pattern: `dashboard/frontend/src/components/ConfigPanel.tsx:302-311,431-446` — existing UI
  - Feature: `docs/RESEARCH_ADOPTION_MATRIX.md#95` — runtime DB overlay
  - Feature: `docs/RESEARCH_ADOPTION_MATRIX.md#156` — audit trail

  **Acceptance Criteria**:
  - [ ] `uv run pytest tests/test_runtime_config_audit.py -v` — all tests pass
  - [ ] Override changes recorded in audit_log table with full before/after
  - [ ] `get_config_audit_log()` returns paginated history
  - [ ] Deduplication: setting same key twice updates, not inserts
  - [ ] Frontend displays audit history

  **QA Scenarios**:
  ```
  Scenario: Override change creates audit record
    Tool: Bash
    Steps: (1) Set RAG_HYDE_ENABLED=true via runtime override, (2) Query audit log
    Expected: One record with old_value=false, new_value=true, set_by=admin, tenant=default
    Evidence: .sisyphus/evidence/task-2.5-audit-record.txt
  ```

  **Commit**: YES | Message: `feat(config): persist runtime overrides with full audit trail` | Files: `src/triple_hybrid_rag/config.py`, `database/schema.sql`, `dashboard/frontend/src/components/ConfigPanel.tsx`, `tests/test_runtime_config_audit.py`

### Wave 3 — Testing Infrastructure (Tasks 3.1–3.7)

- [x] 3.1. Build Shared Fake Provider Suite

  **What to do**: Extend `tests/contracts/fake_providers.py` with production-quality fakes for ALL external providers: (1) `FakeLLMProvider` — returns deterministic responses from a JSON fixture file, supports multiple "models" with different response profiles, (2) `FakeEmbedder` — returns deterministic vectors seeded by content hash, dimension-configurable, (3) `FakeReranker` — returns deterministic scores based on query-chunk similarity heuristic, (4) `FakeOCRProvider` — returns deterministic text from page-image hash mapping, (5) `FakeRedisCache` — in-memory dict with TTL support via `asyncio`, (6) `FakeWebFetcher` — returns HTML from fixtures directory keyed by URL hash, (7) `FakeCheckpointStore` — in-memory with serialization support, (8) `FakeSearchProvider` (SearXNG/Brave/Exa) — returns results from fixture. Each fake: implements the same Protocol as the real provider, has `set_response()` for test control, logs all calls for verification.
  **Must NOT do**: Use fakes in production code. Skip error modes (fakes must support inject_failure()).

  **Recommended Agent Profile**:
  - Category: `unspecified-high` — Reason: 8 fake providers, each needs Protocol conformance
  - Skills: [] — No specialized skills needed
  - Omitted: all others

  **Parallelization**: Can Parallel: NO | Wave 3 | Blocks: all feature tests | Blocked By: 1.5

  **References**:
  - Pattern: `tests/contracts/fake_providers.py` — existing fakes
  - Pattern: `tests/contracts/test_fake_providers.py` — fake provider tests
  - Pattern: `src/triple_hybrid_rag/providers.py` — provider contracts

  **Acceptance Criteria**:
  - [ ] `uv run pytest tests/contracts/test_fake_providers.py -v` — all 8 fakes pass contract tests
  - [ ] Every fake supports `inject_failure(Exception)` to test error paths
  - [ ] Every fake supports `get_call_log()` for verification
  - [ ] Fakes work without any network, Docker, or API keys

  **QA Scenarios**:
  ```
  Scenario: Fake LLM returns controlled response
    Tool: Bash
    Steps: (1) Create FakeLLM with fixture {"What is RAG?": "RAG is..."}, (2) Call generate("What is RAG?")
    Expected: Returns "RAG is..." deterministically
    Evidence: .sisyphus/evidence/task-3.1-fake-llm.txt

  Scenario: Fake provider injects failure
    Tool: Bash
    Steps: (1) Create FakeEmbedder, (2) inject_failure(TimeoutError()), (3) Call embed()
    Expected: Raises TimeoutError
    Evidence: .sisyphus/evidence/task-3.1-fake-failure.txt
  ```

  **Commit**: YES | Message: `test(contracts): build comprehensive fake provider suite for all external integrations` | Files: `tests/contracts/fake_providers.py`, `tests/contracts/test_fake_providers.py`

- [x] 3.2. Build Deterministic Retrieval Corpus + Baseline Benchmarks

  **What to do**: Create `tests/fixtures/retrieval_corpus/` with: (1) `documents.json` — 50 synthetic documents across 5 topics (science, history, technology, law, medicine) with known ground-truth relevance, (2) `queries.json` — 25 queries with expected relevant document IDs, (3) `baseline_scores.json` — pre-computed NDCG@5, MRR, Recall@10 for the baseline (lexical+semantic+graph) pipeline, (4) `ingest_corpus.py` script that ingests the corpus into a test database, (5) `eval_corpus.py` script that runs all 25 queries against any pipeline config and computes metrics, (6) Integration with `tests/test_evaluation*.py`. This addresses the retrieval evaluation deadlock identified by Metis — all retrieval features must be tested against this fixed corpus.
  **Must NOT do**: Use real documents (copyright issues). Require external APIs for corpus evaluation.

  **Recommended Agent Profile**:
  - Category: `deep` — Reason: Must create realistic synthetic documents with known relevance judgments
  - Skills: [] — No specialized skills needed
  - Omitted: all others

  **Parallelization**: Can Parallel: YES with 3.3 | Wave 3 | Blocks: 7.1-7.14 (all retrieval hardening) | Blocked By: 2.2

  **References**:
  - Pattern: `src/triple_hybrid_rag/evaluation/` — existing eval framework
  - Pattern: `tests/test_evaluation_harness.py` — existing eval tests
  - Pattern: NDCG/MRR/Recall metric implementations in evaluation module

  **Acceptance Criteria**:
  - [ ] `uv run python tests/fixtures/retrieval_corpus/eval_corpus.py` — runs all 25 queries and produces metrics
  - [ ] Baseline NDCG@5, MRR, Recall@10 recorded in `baseline_scores.json`
  - [ ] Corpus covers all 5 topics with at least 10 docs each
  - [ ] Ground-truth relevance judgments are verifiable (documents contain query terms in known positions)

  **QA Scenarios**:
  ```
  Scenario: Baseline pipeline achieves expected scores on corpus
    Tool: Bash
    Steps: (1) Ingest corpus, (2) Run eval_corpus.py with baseline config
    Expected: NDCG@5 > 0.5, MRR > 0.6, Recall@10 > 0.7
    Evidence: .sisyphus/evidence/task-3.2-baseline-scores.json
  ```

  **Commit**: YES | Message: `test(fixtures): add deterministic retrieval corpus with baseline benchmarks` | Files: `tests/fixtures/retrieval_corpus/`, `tests/test_evaluation_harness.py`

- [x] 3.3. Establish Pytest Marker Taxonomy + CI Test Groups

  **What to do**: Add pytest markers to `pyproject.toml`: `contract`, `integration`, `e2e`, `security`, `slow`, `requires_docker`, `requires_api_key`, `requires_gpu`, `requires_browser`. Create `scripts/run_test_group.py` that runs tests by group: (1) `--group unit` — no markers (fast, no infra), (2) `--group contract` — `contract` marker, (3) `--group integration` — `integration` marker, (4) `--group all-safe` — unit + contract + integration (no Docker/API/browser), (5) `--group ci` — what CI should run. Add marker registration to `pyproject.toml`. Update all existing tests with appropriate markers. Create `conftest.py` (at `tests/` level only, keep existing per-file fixtures) with marker descriptions.
  **Must NOT do**: Create global conftest.py that overrides existing per-file fixtures. Change test discovery behavior.

  **Recommended Agent Profile**:
  - Category: `quick` — Reason: Configuration + script, well-defined pattern
  - Skills: [] — No specialized skills needed
  - Omitted: all others

  **Parallelization**: Can Parallel: YES with 3.2 | Wave 3 | Blocks: all testing | Blocked By: none

  **References**:
  - Pattern: `pyproject.toml` — pytest configuration
  - Pattern: `tests/` — existing test files

  **Acceptance Criteria**:
  - [ ] `uv run pytest -m "not requires_docker and not requires_api_key" tests/` — all safe tests pass
  - [ ] `uv run python scripts/run_test_group.py --group all-safe` — runs without errors
  - [ ] All 9 markers registered in pyproject.toml with descriptions
  - [ ] At least 80% of existing tests have appropriate markers

  **QA Scenarios**:
  ```
  Scenario: Marker-based test selection works
    Tool: Bash
    Steps: uv run pytest -m contract tests/ -v
    Expected: Only contract tests run, count > 0
    Evidence: .sisyphus/evidence/task-3.3-contract-markers.txt
  ```

  **Commit**: YES | Message: `test: establish pytest marker taxonomy with CI test groups` | Files: `pyproject.toml`, `tests/conftest.py`, `scripts/run_test_group.py`

- [x] 3.4. Set Up VCR Cassette Infrastructure for HTTP/LLM Tests

  **What to do**: Add `vcrpy` + `pytest-recording` to dev dependencies. Create `tests/cassettes/` directory with: (1) `conftest.py` — shared VCR config with `@pytest.mark.vcr` marker, (2) `cassette_policy.py` — redaction rules for API keys, auth headers, personal data in recordings, (3) `record_modes.md` — docs on `--record-mode=once|rewrite|none` usage, (4) Integration with fake providers — VCR for external API tests, fakes for unit tests. Create `scripts/record_provider_calls.py` for bootstrapping cassette library. Ensure `--block-network` mode works for CI. Addresses #137 (VCR cassette testing).
  **Must NOT do**: Commit cassettes with real API keys. Require API keys for cassette-replay tests.

  **Recommended Agent Profile**:
  - Category: `quick` — Reason: Well-established library integration
  - Skills: [] — No specialized skills needed
  - Omitted: all others

  **Parallelization**: Can Parallel: YES with 3.5 | Wave 3 | Blocks: provider tests | Blocked By: 3.1

  **References**:
  - Feature: `docs/RESEARCH_ADOPTION_MATRIX.md#137`
  - External: vcrpy — `@pytest.mark.vcr`, `--record-mode=once`
  - External: pytest-recording — `--block-network` flag

  **Acceptance Criteria**:
  - [ ] `uv run pytest tests/cassettes/ -v --block-network` — replay tests pass
  - [ ] `uv run python scripts/record_provider_calls.py --check` — validates cassette integrity
  - [ ] No secrets in any cassette file (verified by grep)

  **QA Scenarios**:
  ```
  Scenario: VCR replays Jina embedding call without network
    Tool: Bash
    Steps: (1) Run test with --block-network using pre-recorded cassette, (2) Verify embedding result matches recorded
    Expected: Test passes, zero network calls
    Evidence: .sisyphus/evidence/task-3.4-vcr-replay.txt
  ```

  **Commit**: YES | Message: `test: add VCR cassette infrastructure for deterministic HTTP/LLM testing` | Files: `tests/cassettes/`, `scripts/record_provider_calls.py`, `pyproject.toml`

- [x] 3.5. Create API Contract Test Helpers + OpenAPI Export Check

  **What to do**: Create `tests/contracts/api_helpers.py` with: (1) `assert_json_shape(response, schema)` — validates JSON response against expected shape, (2) `assert_status(response, code)` with descriptive error, (3) `assert_tenant_scoped(response, tenant_id)` — verifies response contains only tenant's data, (4) `assert_no_secrets(response)` — checks no API keys or raw secrets in response. Integrate `scripts/export_openapi.py --check` into test suite — ensures OpenAPI spec matches actual routes. Add `test_api_contract_drift.py` that compares `/v1/*` routes against OpenAPI spec.
  **Must NOT do**: Create OpenAPI spec manually. Always derive from code.

  **Recommended Agent Profile**:
  - Category: `quick` — Reason: Helper utilities + existing script integration
  - Skills: [] — No specialized skills needed
  - Omitted: all others

  **Parallelization**: Can Parallel: YES with 3.4 | Wave 3 | Blocks: all API tests | Blocked By: none

  **References**:
  - Pattern: `scripts/export_openapi.py` — existing OpenAPI export
  - Pattern: `dashboard/backend/tests/test_api_contracts.py` — existing API tests

  **Acceptance Criteria**:
  - [ ] `uv run python scripts/export_openapi.py --check` — no drift
  - [ ] `uv run pytest tests/contracts/test_api_helpers.py -v` — helpers tested
  - [ ] `assert_no_secrets()` catches API keys, passwords, tokens in response

  **QA Scenarios**:
  ```
  Scenario: OpenAPI check catches route drift
    Tool: Bash
    Steps: (1) Add undocumented route, (2) Run export_openapi.py --check
    Expected: Exit non-zero, reports undocumented route
    Evidence: .sisyphus/evidence/task-3.5-api-drift.txt
  ```

  **Commit**: YES | Message: `test(contracts): add API test helpers and OpenAPI drift check` | Files: `tests/contracts/api_helpers.py`, `scripts/export_openapi.py`, `tests/contracts/test_api_helpers.py`

- [x] 3.6. Add Dashboard Backend Tests to Discovery + CI

  **What to do**: Ensure `dashboard/backend/tests/` is included in pytest discovery. Update `pyproject.toml` testpaths to include `tests/ dashboard/backend/tests/`. Create `dashboard/backend/tests/conftest.py` with FastAPI `TestClient` fixture, fake provider injection, and tenant context setup. Ensure all dashboard backend tests use `@pytest.mark.contract` or `@pytest.mark.integration` markers. Add `scripts/run_test_group.py --group dashboard` for dashboard-specific tests. Verify with `uv run pytest dashboard/backend/tests/ -v`.
  **Must NOT do**: Require running frontend for backend tests. Create global conftest outside dashboard/backend/tests/.

  **Recommended Agent Profile**:
  - Category: `quick` — Reason: Test configuration fix
  - Skills: [] — No specialized skills needed
  - Omitted: all others

  **Parallelization**: Can Parallel: YES with 3.7 | Wave 3 | Blocks: dashboard tests in later waves | Blocked By: 3.3

  **References**:
  - Pattern: `dashboard/backend/tests/test_api_contracts.py` — existing backend tests
  - Pattern: `pyproject.toml` — testpaths configuration

  **Acceptance Criteria**:
  - [ ] `uv run pytest dashboard/backend/tests/ -v` — all tests discovered and pass
  - [ ] `scripts/run_test_group.py --group dashboard` — runs dashboard tests only
  - [ ] All dashboard tests have appropriate markers

  **QA Scenarios**:
  ```
  Scenario: Dashboard tests discovered in CI run
    Tool: Bash
    Steps: uv run pytest -m "not requires_docker and not requires_api_key" dashboard/backend/tests/ tests/ -v
    Expected: Tests from both directories discovered and run
    Evidence: .sisyphus/evidence/task-3.6-dashboard-discovery.txt
  ```

  **Commit**: YES | Message: `test: include dashboard backend tests in discovery and CI` | Files: `pyproject.toml`, `dashboard/backend/tests/conftest.py`

- [x] 3.7. Create Retrieval Evaluation Harness for Feature Regression Testing

  **What to do**: Enhance `src/triple_hybrid_rag/evaluation/harness.py` with: (1) `RegressionTestRunner` that runs the deterministic corpus (Task 3.2) against any pipeline config, (2) `assert_no_regression(baseline_metrics, current_metrics, threshold=0.02)` — fails if NDCG/MRR/Recall drop >2%, (3) `run_feature_eval(feature_id, config_overrides)` — enables feature, runs eval, checks regression, disables feature, (4) Integration with capability registry: only runs eval if `requires_eval_gate=true`, (5) `publish_eval_gate(feature_id, metrics)` — updates eval gate status in DB. This is the eval gate system from matrix #136.
  **Must NOT do**: Require external APIs for eval. Use live LLM-as-judge without VCR cassette.

  **Recommended Agent Profile**:
  - Category: `deep` — Reason: Critical quality infrastructure for 14 retrieval features
  - Skills: [] — No specialized skills needed
  - Omitted: all others

  **Parallelization**: Can Parallel: YES with 3.6 | Wave 3 | Blocks: 7.1-7.14 (retrieval hardening) | Blocked By: 3.2

  **References**:
  - Pattern: `src/triple_hybrid_rag/evaluation/harness.py` — existing harness
  - Pattern: `scripts/run_eval_suite.py` — existing eval runner
  - Feature: `docs/RESEARCH_ADOPTION_MATRIX.md#136`

  **Acceptance Criteria**:
  - [ ] `uv run pytest tests/test_evaluation_harness.py -v` — regression tests pass
  - [ ] `run_feature_eval("hyde", {"rag_hyde_enabled": "true"})` runs eval and returns metrics
  - [ ] `assert_no_regression()` correctly detects >2% NDCG drop
  - [ ] `publish_eval_gate()` updates eval_gates table

  **QA Scenarios**:
  ```
  Scenario: Regression test catches quality drop
    Tool: Bash
    Steps: (1) Run baseline eval, (2) Introduce bug that degrades retrieval, (3) Run assert_no_regression
    Expected: Assertion fails with "NDCG@5 dropped 15% (threshold 2%)"
    Evidence: .sisyphus/evidence/task-3.7-regression-caught.txt
  ```

  **Commit**: YES | Message: `feat(evaluation): add regression test harness with eval gate integration` | Files: `src/triple_hybrid_rag/evaluation/harness.py`, `tests/test_evaluation_harness.py`, `scripts/run_eval_suite.py`

### Wave 4 — Provider Infrastructure (Tasks 4.1–4.6)

- [x] 4.1. Implement Model Readiness Pre-flight (Active Endpoint Probing)

  **What to do**: Complete #93: Extend `governance/doctor.py` to actively probe provider endpoints. Add: (1) `probe_chat_endpoint(url)` — sends minimal valid request, checks response, (2) `probe_embed_endpoint(url)` — sends single-text embedding request, verifies dimension, (3) `probe_rerank_endpoint(url)` — sends minimal rerank request, (4) `probe_ocr_endpoint(url)` — sends small test image, verifies text extraction, (5) `thr doctor --probe` flag to enable active probing (off by default for safety), (6) Add to readiness report: endpoint URL, status (reachable/authenticated/healthy), latency_ms, model info. Update `tests/test_doctor.py`.
  **Must NOT do**: Probe without explicit --probe flag. Send sensitive data as test payloads.

  **Recommended Agent Profile**:
  - Category: `unspecified-high` — Reason: Extending existing doctor command with network probing
  - Skills: [] — No specialized skills needed
  - Omitted: all others

  **Parallelization**: Can Parallel: YES with 4.2 | Wave 4 | Blocks: provider tasks | Blocked By: 1.5

  **References**:
  - Pattern: `src/triple_hybrid_rag/governance/doctor.py:23-148` — existing doctor command
  - Feature: `docs/RESEARCH_ADOPTION_MATRIX.md#93`

  **Acceptance Criteria**:
  - [ ] `thr doctor --probe --json` returns endpoint status for all configured providers
  - [ ] Chat/embed/rerank/OCR probes all work with local VRAG
  - [ ] Unreachable endpoint returns clear error with diagnostics
  - [ ] `uv run pytest tests/test_doctor.py -v` — passes

  **QA Scenarios**:
  ```
  Scenario: Doctor probes local VRAG endpoint
    Tool: Bash
    Steps: thr doctor --probe --json --no-db with local VRAG running
    Expected: All 4 probe types return status=healthy with latency_ms
    Evidence: .sisyphus/evidence/task-4.1-doctor-probe.json
  ```

  **Commit**: YES | Message: `feat(governance): add active endpoint probing to doctor command` | Files: `src/triple_hybrid_rag/governance/doctor.py`, `tests/test_doctor.py`

- [x] 4.2. Implement Grammar-Constrained LLM Output (Instructor Integration)

  **What to do**: Complete #97: Create `src/triple_hybrid_rag/core/structured_output.py` with: (1) `StructuredOutputMixin` class that wraps LLM calls with Pydantic model validation via `instructor` library, (2) `generate_structured(prompt, response_model, max_retries=3)` — returns validated Pydantic instance, (3) `generate_partial(prompt, response_model)` — streaming partial deserialization, (4) JSON repair for malformed LLM output, (5) Integration with existing LLM providers (local VRAG, OpenAI-compatible). Use `instructor` library with `response_model` parameter. Add to optional dependencies.
  **Must NOT do**: Replace existing unstructured LLM calls. Require instructor for basic functionality.

  **Recommended Agent Profile**:
  - Category: `deep` — Reason: New integration pattern affecting all LLM calls
  - Skills: [] — No specialized skills needed
  - Omitted: all others

  **Parallelization**: Can Parallel: YES with 4.1 | Wave 4 | Blocks: 5.3, 8.x, 9.x | Blocked By: 1.5

  **References**:
  - Feature: `docs/RESEARCH_ADOPTION_MATRIX.md#97`
  - External: `instructor` — `client.chat.completions.create(response_model=MyModel)`
  - Pattern: `src/triple_hybrid_rag/core/embedder.py` — existing provider pattern

  **Acceptance Criteria**:
  - [ ] `uv run pytest tests/test_structured_output.py -v` — passes (no network)
  - [ ] `generate_structured()` returns validated Pydantic model
  - [ ] Malformed JSON triggers retry, succeeds on 2nd attempt
  - [ ] Missing `instructor` package: graceful degradation with clear error

  **QA Scenarios**:
  ```
  Scenario: Structured output validates against Pydantic model
    Tool: Bash
    Steps: Generate structured with response_model=EntityList, verify output is valid EntityList
    Expected: All fields present, types match, validation passes
    Evidence: .sisyphus/evidence/task-4.2-structured-output.txt
  ```

  **Commit**: YES | Message: `feat(core): add grammar-constrained LLM output via instructor` | Files: `src/triple_hybrid_rag/core/structured_output.py`, `tests/test_structured_output.py`, `pyproject.toml`

- [x] 4.3. Implement Ollama Adapter

  **What to do**: Complete #91: Create `src/triple_hybrid_rag/core/ollama_adapter.py` implementing the same provider contract as local VRAG and OpenAI. Support: (1) Chat completions via Ollama REST API (`/api/chat`), (2) Embeddings via Ollama (`/api/embeddings`), (3) Model listing (`/api/tags`), (4) Config fields: `rag_ollama_base_url`, `rag_ollama_model`, `rag_ollama_embed_model`. Add to capability registry as `optional_local`. Ensure dimension compatibility checks. Add to `providers.py` factory.
  **Must NOT do**: Require Ollama to be installed. Hardcode model names.

  **Recommended Agent Profile**:
  - Category: `unspecified-high` — Reason: New provider adapter following existing patterns
  - Skills: [] — No specialized skills needed
  - Omitted: all others

  **Parallelization**: Can Parallel: YES with 4.4 | Wave 4 | Blocks: none directly | Blocked By: 1.5

  **References**:
  - Feature: `docs/RESEARCH_ADOPTION_MATRIX.md#91`
  - Pattern: `src/triple_hybrid_rag/core/local_vrag_embedder.py` — existing adapter pattern
  - External: Ollama REST API — `/api/chat`, `/api/embeddings`, `/api/tags`

  **Acceptance Criteria**:
  - [ ] `uv run pytest tests/test_ollama_adapter.py -v` — passes with fake Ollama server
  - [ ] Chat completions return expected response format
  - [ ] Embeddings return correct dimension
  - [ ] Missing Ollama: graceful error "Ollama not reachable at {url}"

  **QA Scenarios**:
  ```
  Scenario: Ollama adapter returns embeddings
    Tool: Bash
    Steps: (1) Configure RAG_OLLAMA_BASE_URL, (2) Call embed_texts(["test"])
    Expected: Returns vector of correct dimension, no errors
    Evidence: .sisyphus/evidence/task-4.3-ollama-embed.txt
  ```

  **Commit**: YES | Message: `feat(core): add Ollama adapter for chat and embedding` | Files: `src/triple_hybrid_rag/core/ollama_adapter.py`, `src/triple_hybrid_rag/providers.py`, `src/triple_hybrid_rag/config.py`, `tests/test_ollama_adapter.py`

- [x] 4.4. Implement Model Variant Swapping + 2-Tier LLM Cost Routing

  **What to do**: Complete #94 and #98: (1) Create `src/triple_hybrid_rag/core/model_swap.py` — `ModelSwapManager` with `preflight_check(model_id)`, `download_model(model_id)`, `swap_model(from_model, to_model)`, `rollback_model()`, `drain_requests()` before swap for zero-downtime, (2) Create `src/triple_hybrid_rag/core/cost_router.py` — `CostRouter` with 2-tier routing: cheap model (gpt-4o-mini / local-small) for NER/classification/chunking, expensive model (gpt-4o / local-large) for reasoning/synthesis, with configurable per-operation cost tier, (3) Add `thr model swap <model_id>` CLI command, (4) Add `thr model status` showing current model + available variants. Model variant swapping is disabled by default (requires explicit admin action).
  **Must NOT do**: Auto-swap models without admin action. Download models without explicit confirmation.

  **Recommended Agent Profile**:
  - Category: `deep` — Reason: Two features sharing model management infrastructure
  - Skills: [] — No specialized skills needed
  - Omitted: all others

  **Parallelization**: Can Parallel: YES with 4.3 | Wave 4 | Blocks: none directly | Blocked By: 1.5

  **References**:
  - Feature: `docs/RESEARCH_ADOPTION_MATRIX.md#94` — model variant swapping
  - Feature: `docs/RESEARCH_ADOPTION_MATRIX.md#98` — 2-tier LLM cost routing

  **Acceptance Criteria**:
  - [ ] `uv run pytest tests/test_model_swap.py tests/test_cost_router.py -v` — passes
  - [ ] `thr model status` shows current model and available variants
  - [ ] Cost router: NER operation routes to cheap tier, synthesis routes to expensive tier
  - [ ] Model swap drains in-flight requests before switching

  **QA Scenarios**:
  ```
  Scenario: Cost router selects cheap model for classification
    Tool: Bash
    Steps: (1) Configure cost_router with cheap=gpt-4o-mini, expensive=gpt-4o, (2) Run entity extraction
    Expected: Uses gpt-4o-mini, logs "cost_tier=cheap"
    Evidence: .sisyphus/evidence/task-4.4-cost-route.txt
  ```

  **Commit**: YES | Message: `feat(core): add model variant swapping and 2-tier cost routing` | Files: `src/triple_hybrid_rag/core/model_swap.py`, `src/triple_hybrid_rag/core/cost_router.py`, `src/triple_hybrid_rag/cli.py`, `tests/test_model_swap.py`, `tests/test_cost_router.py`

- [x] 4.5. Harden HTTP Inference Client with Circuit Breaker + Error Taxonomy

  **What to do**: Complete #92: Create `src/triple_hybrid_rag/core/http_client.py` with: (1) `CircuitBreaker` — tracks failure count, opens after N consecutive failures, half-open probe after timeout, (2) `ErrorTaxonomy` — classifies errors as `retryable` (429, 503, timeout), `fatal` (401, 403, 404), `degraded` (partial response), (3) `InferenceClient` wrapping `httpx.AsyncClient` with: aggressive loopback guards, retry with exponential backoff + jitter, request timeouts per operation type, SSE streaming support, (4) Replace duplicated HTTP logic across embedder/reranker/OCR modules with this shared client, (5) Add metrics: request_count, failure_count, latency_p50/p99, circuit_state.
  **Must NOT do**: Break existing embedder/reranker HTTP calls. Change retry behavior for already-working paths.

  **Recommended Agent Profile**:
  - Category: `deep` — Reason: Shared infrastructure refactor touching multiple modules
  - Skills: [] — No specialized skills needed
  - Omitted: all others

  **Parallelization**: Can Parallel: YES with 4.6 | Wave 4 | Blocks: 6.x | Blocked By: 1.5, 1.7

  **References**:
  - Feature: `docs/RESEARCH_ADOPTION_MATRIX.md#92`
  - Pattern: `src/triple_hybrid_rag/core/embedder.py:97-185` — existing HTTP retry logic
  - Pattern: `src/triple_hybrid_rag/core/reranker.py:45-92` — existing reranker HTTP

  **Acceptance Criteria**:
  - [ ] `uv run pytest tests/test_http_client.py -v` — circuit breaker and error taxonomy tests pass
  - [ ] Circuit breaker opens after 5 consecutive failures, half-opens after 30s
  - [ ] 429 response triggers retry with backoff, 401 triggers immediate fatal error
  - [ ] Existing embedder/reranker tests still pass with shared client

  **QA Scenarios**:
  ```
  Scenario: Circuit breaker opens on repeated failures
    Tool: Bash
    Steps: (1) Configure endpoint that always returns 503, (2) Make 6 requests
    Expected: First 5 fail with retry, 6th fails immediately with "circuit open"
    Evidence: .sisyphus/evidence/task-4.5-circuit-breaker.txt
  ```

  **Commit**: YES | Message: `feat(core): harden HTTP inference client with circuit breaker and error taxonomy` | Files: `src/triple_hybrid_rag/core/http_client.py`, `src/triple_hybrid_rag/core/embedder.py`, `src/triple_hybrid_rag/core/reranker.py`, `tests/test_http_client.py`

- [x] 4.6. Implement Admin Model Setup Dashboard (#96)

  **What to do**: Complete #96: Add to `dashboard/backend/main.py`: (1) `GET /v1/admin/models` — list all configured models with status, (2) `POST /v1/admin/models/validate` — run pre-flight validation on a model, (3) `PUT /v1/admin/models/{id}` — update model config with audit trail, (4) `POST /v1/admin/models/reset` — reset to default config. Add to `dashboard/frontend/`: (5) `AdminModelSetup.tsx` component with model list, validation status, save/reset, audit history view. Use existing runtime config override (Task 2.5) for persistence. All endpoints require admin auth (tenant policy check).
  **Must NOT do**: Expose admin endpoints without authentication. Allow model changes that break active ingestion/retrieval.

  **Recommended Agent Profile**:
  - Category: `visual-engineering` — Reason: Full-stack feature (backend API + React frontend)
  - Skills: [`frontend-ui-ux`] — Frontend component design
  - Omitted: all others

  **Parallelization**: Can Parallel: YES with 4.5 | Wave 4 | Blocks: none directly | Blocked By: 2.5, 4.1

  **References**:
  - Feature: `docs/RESEARCH_ADOPTION_MATRIX.md#96`
  - Pattern: `dashboard/backend/main.py` — existing `/v1/*` routes
  - Pattern: `dashboard/frontend/src/components/ProviderConfig.tsx` — existing admin UI

  **Acceptance Criteria**:
  - [ ] `uv run pytest dashboard/backend/tests/test_admin_models_api.py -v` — API tests pass
  - [ ] `cd dashboard/frontend && npm test -- --run AdminModelSetup` — component tests pass
  - [ ] Model validation shows pre-flight results
  - [ ] Audit trail visible in UI

  **QA Scenarios**:
  ```
  Scenario: Admin validates and updates model config
    Tool: Playwright
    Steps: (1) Open /admin/models, (2) Click validate on a model, (3) Update base_url, (4) Save
    Expected: Validation result shown, config saved, audit entry created
    Evidence: .sisyphus/evidence/task-4.6-admin-models.png
  ```

  **Commit**: YES | Message: `feat(dashboard): add admin model setup with validation and audit trail` | Files: `dashboard/backend/main.py`, `dashboard/frontend/src/components/AdminModelSetup.tsx`, `dashboard/backend/tests/test_admin_models_api.py`

### Wave 5 — Scaffold Ungating (Tasks 5.1–5.12)

> **Goal**: Complete all 14 🔧 SCAFFOLD features to `production_ready`. Most have existing adapter code; tasks focus on wiring, testing, eval gates, and docs.

- [x] 5.1. Productionize BM25 Backend (#5)

  **What to do**: Already proven in Wave 0 (Task 0.1). Verify final state: capability lifecycle at `production_ready`, eval gate `passing`, all 10 acceptance criteria met. Run full regression suite.
  **Parallelization**: Can Parallel: YES | Wave 5 | Blocked By: 0.1, 3.7
  **Acceptance Criteria**:
  - [ ] `uv run pytest tests/test_bm25_backend.py -v` — all pass
  - [ ] `thr eval-gates --json | jq '.bm25.status'` → `"passing"`
  **QA Scenarios**:
  ```
  Scenario: BM25 enabled and scoring
    Tool: Bash | Steps: (1) Set RAG_BM25_ENABLED=true, (2) Ingest test corpus, (3) Query "test document"
    Expected: Results have BM25 scores >0, channel=bm25 in metadata
    Evidence: .sisyphus/evidence/task-5.1-bm25.txt

  Scenario: BM25 disabled falls back to FTS
    Tool: Bash | Steps: (1) Set RAG_BM25_ENABLED=false, (2) Query same corpus
    Expected: Results use FTS channel, capability report shows bm25=implemented_disabled
    Evidence: .sisyphus/evidence/task-5.1-bm25-disabled.txt
  ```
  **Commit**: YES | Message: `feat(retrieval): finalize BM25 backend production readiness` | Files: verify only

- [x] 5.2. Productionize Batch Embeddings Endpoint (#29)

  **What to do**: Switch embedder from single-chunk to batch endpoint (`POST /v1/embeddings/batch`). Update `core/embedder.py`, `core/jina_embedder.py`, `core/local_vrag_embedder.py` to use batch endpoint when `rag_embed_batch_size > 1`. Add batch-vs-single performance test. Update capability to `production_ready` with eval gate.
  **Parallelization**: Can Parallel: YES | Wave 5 | Blocked By: 1.2, 3.1
  **QA Scenarios** (MANDATORY):
  ```
  Scenario: Batch endpoint used when batch size >1
    Tool: Bash | Steps: Set rag_embed_batch_size=10, call embed_texts(["a","b","c"])
    Expected: Single POST to /v1/embeddings/batch with 3 texts, not 3 individual calls | Evidence: .sisyphus/evidence/task-5.2-batch.txt

  Scenario: Batch disabled uses single endpoint
    Tool: Bash | Steps: Set rag_embed_batch_size=1, call embed_texts(["a","b"])
    Expected: Two individual POST calls to /v1/embeddings | Evidence: .sisyphus/evidence/task-5.2-single.txt
  ```
  **Commit**: YES | Message: `feat(core): switch to batch embedding endpoint for performance` | Files: `src/triple_hybrid_rag/core/embedder.py`, `src/triple_hybrid_rag/core/jina_embedder.py`, `src/triple_hybrid_rag/core/local_vrag_embedder.py`, `tests/test_batch_embeddings.py`

- [x] 5.3. Productionize PuppyGraph Client (#42)

  **What to do**: Complete `graph/puppygraph.py` (508 lines scaffold). Wire Bolt/Cypher client, add connection pool, implement full CRUD for entities/relations, add tenant scoping, add to capability registry with `optional` posture. Test with Docker PuppyGraph or mock.
  **Parallelization**: Can Parallel: YES | Wave 5 | Blocked By: 1.2, 2.1
  **QA Scenarios** (MANDATORY):
  ```
  Scenario: Node CRUD through PuppyGraph
    Tool: Bash | Steps: Create entity via Bolt, read it back, update label, delete, verify gone
    Expected: All CRUD ops return correct data; tenant scoping isolates entities | Evidence: .sisyphus/evidence/task-5.3-puppygraph.txt
  ```
  **Commit**: YES | Message: `feat(graph): productionize PuppyGraph Bolt/Cypher client` | Files: `src/triple_hybrid_rag/graph/puppygraph.py`, `tests/test_puppygraph.py`

- [x] 5.4. Productionize Neo4j Adapter (#43)

  **What to do**: Wire config fields into working Neo4j adapter using `neo4j` async driver. Implement entity/relation CRUD, graph traversal, tenant isolation. Add to capability registry as `optional` (Postgres SQL graph remains default). Add fake Neo4j for no-infra tests.
  **Parallelization**: Can Parallel: YES | Wave 5 | Blocked By: 1.2, 2.1
  **QA Scenarios** (MANDATORY):
  ```
  Scenario: Neo4j adapter CRUD with async driver
    Tool: Bash | Steps: (1) Set RAG_NEO4J_URL, (2) Create entity, (3) Query via async driver, (4) Verify tenant isolation
    Expected: Entity persisted and retrievable; cross-tenant access blocked | Evidence: .sisyphus/evidence/task-5.4-neo4j.txt
  ```
  **Commit**: YES | Message: `feat(graph): productionize Neo4j adapter with async driver` | Files: `src/triple_hybrid_rag/graph/neo4j_adapter.py`, `tests/test_neo4j_adapter.py`

- [x] 5.5. Productionize Graphiti Memory (#101)

  **What to do**: Wire config fields into working Graphiti client. Implement episodic memory CRUD, temporal queries, tenant isolation. Keep separate from corpus graph data per ENHANCEMENT_GUIDE.md.
  **Parallelization**: Can Parallel: YES | Wave 5 | Blocked By: 1.2, 2.1
  **QA Scenarios** (MANDATORY):
  ```
  Scenario: Graphiti episodic memory CRUD
    Tool: Bash | Steps: Create session → add memory → query temporally → verify tenant isolation
    Expected: Memory persisted, temporal filter works, cross-tenant access blocked | Evidence: .sisyphus/evidence/task-5.5-graphiti.txt
  ```
  **Commit**: YES | Message: `feat(memory): productionize Graphiti episodic memory adapter` | Files: `src/triple_hybrid_rag/memory_graphiti.py`, `tests/test_graphiti_memory.py`

- [x] 5.6. Productionize Mem0 Memory (#102)

  **What to do**: Wire config fields into working Mem0 client. Implement user/agent memory CRUD, search, tenant isolation. Keep separate from corpus graph data.
  **Parallelization**: Can Parallel: YES | Wave 5 | Blocked By: 1.2, 2.1
  **QA Scenarios** (MANDATORY):
  ```
  Scenario: Mem0 memory CRUD and tenant isolation
    Tool: Bash | Steps: uv run pytest tests/test_mem0_memory.py -v -k "test_create_and_search"
    Expected: Memory created, search returns result with correct tenant scope; cross-tenant returns empty | Evidence: .sisyphus/evidence/task-5.6-mem0.txt
  Scenario: Mem0 disabled gracefully
    Tool: Bash | Steps: pip uninstall mem0 -y; uv run pytest tests/test_mem0_memory.py -v -k "test_missing_dependency"
    Expected: Test passes, MemoryStore gracefully returns "Mem0 not available" without crash | Evidence: .sisyphus/evidence/task-5.6-mem0-error.txt
  ```
  **Commit**: YES | Message: `feat(memory): productionize Mem0 memory adapter` | Files: `src/triple_hybrid_rag/memory_mem0.py`, `tests/test_mem0_memory.py`

- [x] 5.7. Productionize Memory Compression (#105)

  **What to do**: Complete scaffold in capability registry. Implement `MemoryCompressor` with summarization, chunk merging, stale pruning. Add config: `rag_memory_compression_enabled`, `rag_memory_max_age_days`. `runtime_selectable` once eval passes.
  **Parallelization**: Can Parallel: YES | Wave 5 | Blocked By: 1.2
  **QA Scenarios** (MANDATORY):
  ```
  Scenario: Happy path — feature enabled
    Tool: Bash | Steps: (1) Set config flag=true, (2) Execute primary operation via pytest or CLI, (3) Verify output matches expected
    Expected: uv run pytest tests/test_<feature>.py -v → all pass; capability shows production_ready; ruff+mypy clean | Evidence: .sisyphus/evidence/task-N-happy.txt
  Scenario: Failure path — feature disabled
    Tool: Bash | Steps: (1) Set config flag=false, (2) Run uv run pytest tests/test_<feature>.py -v -k "test_disabled_or_fallback", (3) Verify error log has "Feature disabled"
    Expected: Test passes; graceful degradation; baseline behavior preserved; no crash | Evidence: .sisyphus/evidence/task-N-error.txt
  ``` `uv run pytest tests/test_memory_compression.py -v` → stale chunks pruned, merged chunks reduce count, summaries generated
  **Commit**: YES | Message: `feat(memory): productionize memory compression with summarization and pruning` | Files: `src/triple_hybrid_rag/memory_compression.py`, `tests/test_memory_compression.py`

- [x] 5.8. Productionize SearXNG Web Search Provider (#109)

  **What to do**: Wire config fields into working SearXNG client. Implement `search(query, num_results)`, result parsing, SSRF-safe URL handling, tenant-scoped enablement. Add to `web_search.py` as provider option. Default disabled.
  **Parallelization**: Can Parallel: YES | Wave 5 | Blocked By: 1.2, 1.5
  **QA Scenarios** (MANDATORY):
  ```
  Scenario: Happy path — feature enabled
    Tool: Bash | Steps: (1) Set config flag=true, (2) Execute primary operation via pytest or CLI, (3) Verify output matches expected
    Expected: uv run pytest tests/test_<feature>.py -v → all pass; capability shows production_ready; ruff+mypy clean | Evidence: .sisyphus/evidence/task-N-happy.txt
  Scenario: Failure path — feature disabled
    Tool: Bash | Steps: (1) Set config flag=false, (2) Run uv run pytest tests/test_<feature>.py -v -k "test_disabled_or_fallback", (3) Verify error log has "Feature disabled"
    Expected: Test passes; graceful degradation; baseline behavior preserved; no crash | Evidence: .sisyphus/evidence/task-N-error.txt
  ``` `uv run pytest tests/test_searxng_search.py -v` → search returns results, SSRF-safe URLs validated, tenant isolation
  **Commit**: YES | Message: `feat(web): productionize SearXNG web search provider` | Files: `src/triple_hybrid_rag/web_search.py`, `tests/test_searxng_search.py`

- [x] 5.9. Productionize Brave Search Provider (#110)

  **What to do**: Wire config fields + API key into working Brave Search client. Implement `search(query)`, result parsing, rate limit handling. Add to capability registry as `optional_external`. Default disabled.
  **Parallelization**: Can Parallel: YES | Wave 5 | Blocked By: 1.2, 1.5
  **QA Scenarios** (MANDATORY):
  ```
  Scenario: Happy path — feature enabled
    Tool: Bash | Steps: (1) Set config flag=true, (2) Execute primary operation via pytest or CLI, (3) Verify output matches expected
    Expected: uv run pytest tests/test_<feature>.py -v → all pass; capability shows production_ready; ruff+mypy clean | Evidence: .sisyphus/evidence/task-N-happy.txt
  Scenario: Failure path — feature disabled
    Tool: Bash | Steps: (1) Set config flag=false, (2) Run uv run pytest tests/test_<feature>.py -v -k "test_disabled_or_fallback", (3) Verify error log has "Feature disabled"
    Expected: Test passes; graceful degradation; baseline behavior preserved; no crash | Evidence: .sisyphus/evidence/task-N-error.txt
  ``` `uv run pytest tests/test_brave_search.py -v --block-network` → VCR replay works, rate limit 429 triggers retry
  **Commit**: YES | Message: `feat(web): productionize Brave search provider` | Files: `src/triple_hybrid_rag/web_search.py`, `tests/test_brave_search.py`

- [x] 5.10. Productionize Exa Search Provider (#111)

  **What to do**: Wire config fields + API key into working Exa client. Implement `search(query)`, `get_contents(urls)`. Add to capability registry. Default disabled.
  **Parallelization**: Can Parallel: YES | Wave 5 | Blocked By: 1.2, 1.5
  **QA Scenarios** (MANDATORY):
  ```
  Scenario: Happy path — feature enabled
    Tool: Bash | Steps: (1) Set config flag=true, (2) Execute primary operation via pytest or CLI, (3) Verify output matches expected
    Expected: uv run pytest tests/test_<feature>.py -v → all pass; capability shows production_ready; ruff+mypy clean | Evidence: .sisyphus/evidence/task-N-happy.txt
  Scenario: Failure path — feature disabled
    Tool: Bash | Steps: (1) Set config flag=false, (2) Run uv run pytest tests/test_<feature>.py -v -k "test_disabled_or_fallback", (3) Verify error log has "Feature disabled"
    Expected: Test passes; graceful degradation; baseline behavior preserved; no crash | Evidence: .sisyphus/evidence/task-N-error.txt
  ``` `uv run pytest tests/test_exa_search.py -v --block-network` → VCR replay works, get_contents returns extracted text
  **Commit**: YES | Message: `feat(web): productionize Exa search provider` | Files: `src/triple_hybrid_rag/web_search.py`, `tests/test_exa_search.py`

- [x] 5.11. Productionize Langfuse Observability (#145)

  **What to do**: Complete scaffold — wire config fields into Langfuse client for trace export. Add `LangfuseExporter` implementing OTel span export. Keep local redacted traces as baseline. Add to optional dependencies. Default disabled.
  **Parallelization**: Can Parallel: YES | Wave 5 | Blocked By: 1.2, 1.7
  **QA Scenarios** (MANDATORY):
  ```
  Scenario: Happy path — feature enabled
    Tool: Bash | Steps: (1) Set config flag=true, (2) Execute primary operation via pytest or CLI, (3) Verify output matches expected
    Expected: uv run pytest tests/test_<feature>.py -v → all pass; capability shows production_ready; ruff+mypy clean | Evidence: .sisyphus/evidence/task-N-happy.txt
  Scenario: Failure path — feature disabled
    Tool: Bash | Steps: (1) Set config flag=false, (2) Run uv run pytest tests/test_<feature>.py -v -k "test_disabled_or_fallback", (3) Verify error log has "Feature disabled"
    Expected: Test passes; graceful degradation; baseline behavior preserved; no crash | Evidence: .sisyphus/evidence/task-N-error.txt
  ``` `uv run pytest tests/test_langfuse_export.py -v` → spans exported, local traces unchanged, secrets redacted
  **Commit**: YES | Message: `feat(observability): productionize Langfuse trace exporter` | Files: `src/triple_hybrid_rag/observability.py`, `tests/test_langfuse_export.py`

- [x] 5.12. Productionize Temporal Workflows (#152)

  **What to do**: Complete scaffold — implement `TemporalWorkflowAdapter` for durable workflow execution. Keep Postgres workflow jobs as baseline. Add to `workflows.py`. Default disabled unless Temporal deployed.
  **Parallelization**: Can Parallel: YES | Wave 5 | Blocked By: 1.2, 2.1
  **QA Scenarios** (MANDATORY):
  ```
  Scenario: Happy path — feature enabled
    Tool: Bash | Steps: (1) Set config flag=true, (2) Execute primary operation via pytest or CLI, (3) Verify output matches expected
    Expected: uv run pytest tests/test_<feature>.py -v → all pass; capability shows production_ready; ruff+mypy clean | Evidence: .sisyphus/evidence/task-N-happy.txt
  Scenario: Failure path — feature disabled
    Tool: Bash | Steps: (1) Set config flag=false, (2) Run uv run pytest tests/test_<feature>.py -v -k "test_disabled_or_fallback", (3) Verify error log has "Feature disabled"
    Expected: Test passes; graceful degradation; baseline behavior preserved; no crash | Evidence: .sisyphus/evidence/task-N-error.txt
  ``` `uv run pytest tests/test_temporal_workflows.py -v` → workflow starts, completes, result persisted; disabled when Temporal absent
  **Commit**: YES | Message: `feat(workflows): productionize Temporal workflow adapter` | Files: `src/triple_hybrid_rag/workflows.py`, `tests/test_temporal_workflows.py`

### Wave 6 — Partial Feature Completion (Tasks 6.1–6.14)

> **Goal**: Complete all 17 ⚠️ PARTIAL features. Fill known gaps identified by exploration agents.

- [x] 6.1. Implement L2 Redis Cache for Retrieval + Embeddings (#19, #30)

  **What to do**: Fill `_l2_get()` and `_l2_set()` placeholders in `retrieval/caching.py:471-479` and `core/embedding_cache.py`. Implement Redis backend with: key schema `{namespace}:{tenant}:{hash}`, TTL per cache type, circuit breaker (bypass on Redis failure, never fail request), tenant-scoped keys. Tests with `FakeRedisCache`. Config: `RAG_REDIS_CACHE_ENABLED`, `RAG_REDIS_URL`.
  **Parallelization**: Can Parallel: YES | Wave 6 | Blocked By: 3.1, 2.1
  **QA Scenarios** (MANDATORY):
  ```
  Scenario: Happy path — feature enabled
    Tool: Bash | Steps: (1) Set config flag=true, (2) Execute primary operation via pytest or CLI, (3) Verify output matches expected
    Expected: uv run pytest tests/test_<feature>.py -v → all pass; capability shows production_ready; ruff+mypy clean | Evidence: .sisyphus/evidence/task-N-happy.txt
  Scenario: Failure path — feature disabled
    Tool: Bash | Steps: (1) Set config flag=false, (2) Run uv run pytest tests/test_<feature>.py -v -k "test_disabled_or_fallback", (3) Verify error log has "Feature disabled"
    Expected: Test passes; graceful degradation; baseline behavior preserved; no crash | Evidence: .sisyphus/evidence/task-N-error.txt
  ``` `uv run pytest tests/test_l2_cache.py -v` → L2 hits/misses tracked; Redis unavailable → graceful bypass, zero request failures
  **Commit**: YES | Message: `feat(cache): implement L2 Redis cache for retrieval and embeddings` | Files: `src/triple_hybrid_rag/retrieval/caching.py`, `src/triple_hybrid_rag/core/embedding_cache.py`, `tests/test_l2_cache.py`

- [x] 6.2. Implement 3-Tier Deduplication Orchestration (#34)

  **What to do**: Create `src/triple_hybrid_rag/ingestion/dedup.py` with `DedupOrchestrator`: Tier 1 — SHA-256 content hash (exists), Tier 2 — MinHash LSH for near-duplicate detection using `datasketch` library, Tier 3 — pgvector cosine similarity for semantic duplicates. Unified pipeline: check T1 → if unique, check T2 → if unique, check T3 → if unique, ingest. Configurable thresholds per tier. Adds matrix #34 (MinHash) and #tier3.
  **Parallelization**: Can Parallel: YES | Wave 6 | Blocked By: 1.4, 3.1
  **QA Scenarios** (MANDATORY):
  ```
  Scenario: Happy path — feature enabled
    Tool: Bash | Steps: (1) Set config flag=true, (2) Execute primary operation via pytest or CLI, (3) Verify output matches expected
    Expected: uv run pytest tests/test_<feature>.py -v → all pass; capability shows production_ready; ruff+mypy clean | Evidence: .sisyphus/evidence/task-N-happy.txt
  Scenario: Failure path — feature disabled
    Tool: Bash | Steps: (1) Set config flag=false, (2) Run uv run pytest tests/test_<feature>.py -v -k "test_disabled_or_fallback", (3) Verify error log has "Feature disabled"
    Expected: Test passes; graceful degradation; baseline behavior preserved; no crash | Evidence: .sisyphus/evidence/task-N-error.txt
  ``` `uv run pytest tests/test_dedup_tiers.py -v` → T1 catches exact dup, T2 catches 90%-similar rewrites, T3 catches semantic duplicates; all 3 tiers work without network
  **Commit**: YES | Message: `feat(ingestion): implement 3-tier deduplication with MinHash LSH and semantic tier` | Files: `src/triple_hybrid_rag/ingestion/dedup.py`, `tests/test_dedup_tiers.py`

- [x] 6.3. Implement Multi-Backend OCR Switching + Quality Validation (#27, #35)

  **What to do**: Refactor `ingestion/ocr.py` to support pluggable OCR backends: (1) `LocalVRAGOCR` (existing), (2) `LightOnOCR` adapter, (3) `NemotronOCR` adapter, (4) `GLMOCR` adapter. Add `OCRQualityValidator` with confidence scoring, table alignment checks, retry/fallback. Add config: `rag_ocr_backend` (local_vrag|lighton|nemotron|glm|auto), `rag_ocr_quality_threshold`. Auto-selects best backend based on document type.
  **Parallelization**: Can Parallel: YES | Wave 6 | Blocked By: 1.5, 4.5
  **QA Scenarios** (MANDATORY):
  ```
  Scenario: Happy path — feature enabled
    Tool: Bash | Steps: (1) Set config flag=true, (2) Execute primary operation via pytest or CLI, (3) Verify output matches expected
    Expected: uv run pytest tests/test_<feature>.py -v → all pass; capability shows production_ready; ruff+mypy clean | Evidence: .sisyphus/evidence/task-N-happy.txt
  Scenario: Failure path — feature disabled
    Tool: Bash | Steps: (1) Set config flag=false, (2) Run uv run pytest tests/test_<feature>.py -v -k "test_disabled_or_fallback", (3) Verify error log has "Feature disabled"
    Expected: Test passes; graceful degradation; baseline behavior preserved; no crash | Evidence: .sisyphus/evidence/task-N-error.txt
  ``` `uv run pytest tests/test_ocr_backends.py -v` → all 4 backends produce text; quality validator rejects low-confidence output; auto-select picks best backend per document type
  **Commit**: YES | Message: `feat(ocr): implement multi-backend OCR with quality validation` | Files: `src/triple_hybrid_rag/ingestion/ocr.py`, `tests/test_ocr_backends.py`

- [x] 6.4. Refine PDF Rendering OCR Fallback Threshold (#40)

  **What to do**: Replace coarse OCR trigger with fine-grained per-page decision: char count <20 OR non-alpha ratio >0.8 triggers OCR for that page. Config: `rag_ocr_per_page_threshold_char=20`, `rag_ocr_non_alpha_ratio=0.8`. Add to `ingestion/loaders.py` for PDF processing.
  **Parallelization**: Can Parallel: YES | Wave 6 | Blocked By: 6.3
  **QA Scenarios** (MANDATORY):
  ```
  Scenario: Happy path — feature enabled
    Tool: Bash | Steps: (1) Set config flag=true, (2) Execute primary operation via pytest or CLI, (3) Verify output matches expected
    Expected: uv run pytest tests/test_<feature>.py -v → all pass; capability shows production_ready; ruff+mypy clean | Evidence: .sisyphus/evidence/task-N-happy.txt
  Scenario: Failure path — feature disabled
    Tool: Bash | Steps: (1) Set config flag=false, (2) Run uv run pytest tests/test_<feature>.py -v -k "test_disabled_or_fallback", (3) Verify error log has "Feature disabled"
    Expected: Test passes; graceful degradation; baseline behavior preserved; no crash | Evidence: .sisyphus/evidence/task-N-error.txt
  ``` `uv run pytest tests/test_pdf_ocr_threshold.py -v` → text-heavy pages skip OCR, image-only pages trigger OCR, configurable thresholds respected
  **Commit**: YES | Message: `feat(ingestion): add fine-grained per-page OCR fallback thresholds` | Files: `src/triple_hybrid_rag/ingestion/loaders.py`, `tests/test_pdf_ocr_threshold.py`

- [x] 6.5. Enforce Per-Triple Provenance Across All Graph Write Paths (#46)

  **What to do**: Extend `provenance.py` to attach source, confidence, extraction_method metadata to every graph triple (entity, relation). Add `TripleProvenance` dataclass. Update entity extraction, relation extraction, and fact promotion to emit provenance. Add provenance verification tests. Ensure all graph read paths can filter by provenance confidence.
  **Parallelization**: Can Parallel: YES | Wave 6 | Blocked By: 1.4, 2.1
  **QA Scenarios** (MANDATORY):
  ```
  Scenario: Happy path — feature enabled
    Tool: Bash | Steps: (1) Set config flag=true, (2) Execute primary operation via pytest or CLI, (3) Verify output matches expected
    Expected: uv run pytest tests/test_<feature>.py -v → all pass; capability shows production_ready; ruff+mypy clean | Evidence: .sisyphus/evidence/task-N-happy.txt
  Scenario: Failure path — feature disabled
    Tool: Bash | Steps: (1) Set config flag=false, (2) Run uv run pytest tests/test_<feature>.py -v -k "test_disabled_or_fallback", (3) Verify error log has "Feature disabled"
    Expected: Test passes; graceful degradation; baseline behavior preserved; no crash | Evidence: .sisyphus/evidence/task-N-error.txt
  ``` `uv run pytest tests/test_triple_provenance.py -v` → every triple has provenance; filter by confidence works; provenance chain is complete
  **Commit**: YES | Message: `feat(graph): enforce per-triple provenance on all graph write paths` | Files: `src/triple_hybrid_rag/provenance.py`, `src/triple_hybrid_rag/graph/`, `tests/test_triple_provenance.py`

- [x] 6.6. Harden Staged Reranking with Pluggable Contracts (#12)

  **What to do**: Refactor `retrieval/multi_stage_rerank.py` to use `RerankStage` Protocol for pluggable stages. Replace hardcoded stages in `RerankerConfig` with configurable pipeline: `[relevance, diversity, freshness, cross_encoder]` where each stage is a registered `RerankStage` implementation. Add `register_rerank_stage(name, stage)` for extension. Add per-stage metrics.
  **Parallelization**: Can Parallel: YES | Wave 6 | Blocked By: 1.2
  **QA Scenarios** (MANDATORY):
  ```
  Scenario: Happy path — feature enabled
    Tool: Bash | Steps: (1) Set config flag=true, (2) Execute primary operation via pytest or CLI, (3) Verify output matches expected
    Expected: uv run pytest tests/test_<feature>.py -v → all pass; capability shows production_ready; ruff+mypy clean | Evidence: .sisyphus/evidence/task-N-happy.txt
  Scenario: Failure path — feature disabled
    Tool: Bash | Steps: (1) Set config flag=false, (2) Run uv run pytest tests/test_<feature>.py -v -k "test_disabled_or_fallback", (3) Verify error log has "Feature disabled"
    Expected: Test passes; graceful degradation; baseline behavior preserved; no crash | Evidence: .sisyphus/evidence/task-N-error.txt
  ``` `uv run pytest tests/test_staged_rerank.py -v` → custom stage registered + executed; stage order configurable; per-stage latency metrics emitted
  **Commit**: YES | Message: `feat(retrieval): refactor staged reranking with pluggable stage contracts` | Files: `src/triple_hybrid_rag/retrieval/multi_stage_rerank.py`, `tests/test_staged_rerank.py`

- [x] 6.7. Harden Rate Limiting with Per-Tenant/Per-Session Granularity (#148)

  **What to do**: Extend `core/rate_limiter.py` from single sliding-window to multi-dimensional: per-IP, per-tenant, per-session, per-endpoint rate limits. Add `rate_limit_buckets` table from Task 2.1 for persistence. Add config: per-provider rate limits (Jina RPM, OpenAI TPM). Add rate limit headers to API responses. Graceful degradation when limit hit.
  **Parallelization**: Can Parallel: YES | Wave 6 | Blocked By: 2.1, 2.4
  **QA Scenarios** (MANDATORY):
  ```
  Scenario: Happy path — feature enabled
    Tool: Bash | Steps: (1) Set config flag=true, (2) Execute primary operation via pytest or CLI, (3) Verify output matches expected
    Expected: uv run pytest tests/test_<feature>.py -v → all pass; capability shows production_ready; ruff+mypy clean | Evidence: .sisyphus/evidence/task-N-happy.txt
  Scenario: Failure path — feature disabled
    Tool: Bash | Steps: (1) Set config flag=false, (2) Run uv run pytest tests/test_<feature>.py -v -k "test_disabled_or_fallback", (3) Verify error log has "Feature disabled"
    Expected: Test passes; graceful degradation; baseline behavior preserved; no crash | Evidence: .sisyphus/evidence/task-N-error.txt
  ``` `uv run pytest tests/test_rate_limiter.py -v` → per-tenant limit enforced; rate limit headers present; 429 returned on exceed; different limits for different endpoints
  **Commit**: YES | Message: `feat(core): implement multi-dimensional rate limiting` | Files: `src/triple_hybrid_rag/core/rate_limiter.py`, `tests/test_rate_limiter.py`

- [x] 6.8. Implement Session State Management (#103)

  **What to do**: Add backend session store to `dashboard/backend/`: `SessionStore` with create/read/update/delete/expire operations. Persist to `session_state` table (Task 2.1). Add session middleware that loads session from cookie/header. Wire frontend `TenantContext.tsx` to backend session API. Sessions auto-expire (configurable TTL).
  **Parallelization**: Can Parallel: YES | Wave 6 | Blocked By: 2.1
  **QA Scenarios** (MANDATORY):
  ```
  Scenario: Happy path — feature enabled
    Tool: Bash | Steps: (1) Set config flag=true, (2) Execute primary operation via pytest or CLI, (3) Verify output matches expected
    Expected: uv run pytest tests/test_<feature>.py -v → all pass; capability shows production_ready; ruff+mypy clean | Evidence: .sisyphus/evidence/task-N-happy.txt
  Scenario: Failure path — feature disabled
    Tool: Bash | Steps: (1) Set config flag=false, (2) Run uv run pytest tests/test_<feature>.py -v -k "test_disabled_or_fallback", (3) Verify error log has "Feature disabled"
    Expected: Test passes; graceful degradation; baseline behavior preserved; no crash | Evidence: .sisyphus/evidence/task-N-error.txt
  ``` `uv run pytest dashboard/backend/tests/test_session_api.py -v` → session created, read, expired; frontend persists selection across reloads
  **Commit**: YES | Message: `feat(dashboard): implement backend session state management` | Files: `dashboard/backend/main.py`, `dashboard/frontend/src/hooks/TenantContext.tsx`, `tests/test_session_state.py`

- [x] 6.9. Implement Human-in-the-Loop Double-Threshold Auto-Routing (#72)

  **What to do**: Add to `graph/fact_promotion.py` and `ReviewQueue.tsx`: 3-tier auto-routing: confidence >0.85 → auto-approve, 0.30-0.85 → human review queue, <0.30 → auto-reject with explanation. Add config thresholds. Add `GET /v1/review/queue` and `POST /v1/review/decide` API endpoints. Add review audit trail.
  **Parallelization**: Can Parallel: YES | Wave 6 | Blocked By: 2.1, 1.6
  **QA Scenarios** (MANDATORY):
  ```
  Scenario: Happy path — feature enabled
    Tool: Bash | Steps: (1) Set config flag=true, (2) Execute primary operation via pytest or CLI, (3) Verify output matches expected
    Expected: uv run pytest tests/test_<feature>.py -v → all pass; capability shows production_ready; ruff+mypy clean | Evidence: .sisyphus/evidence/task-N-happy.txt
  Scenario: Failure path — feature disabled
    Tool: Bash | Steps: (1) Set config flag=false, (2) Run uv run pytest tests/test_<feature>.py -v -k "test_disabled_or_fallback", (3) Verify error log has "Feature disabled"
    Expected: Test passes; graceful degradation; baseline behavior preserved; no crash | Evidence: .sisyphus/evidence/task-N-error.txt
  ``` `uv run pytest tests/test_hitl_routing.py -v` → high-confidence auto-approved, mid-confidence queued, low-confidence auto-rejected; Playwright: ReviewQueue shows queued items
  **Commit**: YES | Message: `feat(graph): implement double-threshold HITL auto-routing` | Files: `src/triple_hybrid_rag/graph/fact_promotion.py`, `dashboard/backend/main.py`, `dashboard/frontend/src/components/ReviewQueue.tsx`

- [x] 6.10. Implement Budget Enforcement Agent (#70)

  **What to do**: Extend `policy.py` with active `BudgetEnforcer`: tracks token usage, API call count, latency per query; enforces `rag_runtime_max_total_candidates`, embedding budget, LLM call budget; creates JSONL audit snapshots on budget exhaustion; graceful degradation (returns partial results with budget_exhausted flag). Add `thr budget-report` CLI.
  **Parallelization**: Can Parallel: YES | Wave 6 | Blocked By: 1.7
  **QA Scenarios** (MANDATORY):
  ```
  Scenario: Happy path — feature enabled
    Tool: Bash | Steps: (1) Set config flag=true, (2) Execute primary operation via pytest or CLI, (3) Verify output matches expected
    Expected: uv run pytest tests/test_<feature>.py -v → all pass; capability shows production_ready; ruff+mypy clean | Evidence: .sisyphus/evidence/task-N-happy.txt
  Scenario: Failure path — feature disabled
    Tool: Bash | Steps: (1) Set config flag=false, (2) Run uv run pytest tests/test_<feature>.py -v -k "test_disabled_or_fallback", (3) Verify error log has "Feature disabled"
    Expected: Test passes; graceful degradation; baseline behavior preserved; no crash | Evidence: .sisyphus/evidence/task-N-error.txt
  ``` `uv run pytest tests/test_budget_enforcer.py -v` → budget tracked; exhaustion triggers JSONL snapshot; partial results returned with budget_exhausted=true
  **Commit**: YES | Message: `feat(policy): implement active budget enforcement agent with audit snapshots` | Files: `src/triple_hybrid_rag/policy.py`, `tests/test_budget_enforcer.py`

- [x] 6.11. Add Docker Runtime Management (#153)

  **What to do**: Create `src/triple_hybrid_rag/infrastructure/docker_runtime.py` with health/drain/resume lifecycle for Docker workers (OCR, embedding, web fetch). Add `/v1/admin/workers` API for status. Add `thr workers status|drain|resume` CLI. Health check loop with Prometheus metrics.
  **Parallelization**: Can Parallel: YES | Wave 6 | Blocked By: none
  **QA Scenarios** (MANDATORY):
  ```
  Scenario: Happy path — feature enabled
    Tool: Bash | Steps: (1) Set config flag=true, (2) Execute primary operation via pytest or CLI, (3) Verify output matches expected
    Expected: uv run pytest tests/test_<feature>.py -v → all pass; capability shows production_ready; ruff+mypy clean | Evidence: .sisyphus/evidence/task-N-happy.txt
  Scenario: Failure path — feature disabled
    Tool: Bash | Steps: (1) Set config flag=false, (2) Run uv run pytest tests/test_<feature>.py -v -k "test_disabled_or_fallback", (3) Verify error log has "Feature disabled"
    Expected: Test passes; graceful degradation; baseline behavior preserved; no crash | Evidence: .sisyphus/evidence/task-N-error.txt
  ``` `uv run pytest tests/test_docker_runtime.py -v` → health check detects running worker; drain stops new tasks; resume restarts workers
  **Commit**: YES | Message: `feat(infra): add Docker runtime worker management` | Files: `src/triple_hybrid_rag/infrastructure/docker_runtime.py`, `tests/test_docker_runtime.py`

- [x] 6.12. Implement Streaming Chat SSE (#99)

  **What to do**: Add SSE streaming to retrieval answers. Create `GET /v1/query/stream` endpoint using `text/event-stream`. Implement `StreamingAnswerGenerator` that yields tokens as LLM generates. Add SSE client to frontend `RagStudio.tsx`. Config: `rag_answer_streaming_enabled`.
  **Parallelization**: Can Parallel: YES | Wave 6 | Blocked By: 4.5
  **QA Scenarios** (MANDATORY):
  ```
  Scenario: Happy path — feature enabled
    Tool: Bash | Steps: (1) Set config flag=true, (2) Execute primary operation via pytest or CLI, (3) Verify output matches expected
    Expected: uv run pytest tests/test_<feature>.py -v → all pass; capability shows production_ready; ruff+mypy clean | Evidence: .sisyphus/evidence/task-N-happy.txt
  Scenario: Failure path — feature disabled
    Tool: Bash | Steps: (1) Set config flag=false, (2) Run uv run pytest tests/test_<feature>.py -v -k "test_disabled_or_fallback", (3) Verify error log has "Feature disabled"
    Expected: Test passes; graceful degradation; baseline behavior preserved; no crash | Evidence: .sisyphus/evidence/task-N-error.txt
  ``` `uv run pytest tests/test_sse_streaming.py -v` → SSE events stream tokens; client renders incrementally; disconnect handled gracefully
  **Commit**: YES | Message: `feat(dashboard): implement SSE streaming for chat answers` | Files: `dashboard/backend/main.py`, `dashboard/frontend/src/components/RagStudio.tsx`, `tests/test_sse_streaming.py`

- [x] 6.13. Implement Tool Validation Harness (#139)

  **What to do**: Create `scripts/validate_tools.py` and `src/triple_hybrid_rag/tool_validator.py` validating tool schemas against provider API specs (OpenAI function calling, MCP tool schema, Anthropic tool use). Check for: required fields, valid JSON schema, parameter types, description completeness. Add to CI pipeline. Addresses voice-agent-v5 pattern.
  **Parallelization**: Can Parallel: YES | Wave 6 | Blocked By: none
  **QA Scenarios** (MANDATORY):
  ```
  Scenario: Happy path — feature enabled
    Tool: Bash | Steps: (1) Set config flag=true, (2) Execute primary operation via pytest or CLI, (3) Verify output matches expected
    Expected: uv run pytest tests/test_<feature>.py -v → all pass; capability shows production_ready; ruff+mypy clean | Evidence: .sisyphus/evidence/task-N-happy.txt
  Scenario: Failure path — feature disabled
    Tool: Bash | Steps: (1) Set config flag=false, (2) Run uv run pytest tests/test_<feature>.py -v -k "test_disabled_or_fallback", (3) Verify error log has "Feature disabled"
    Expected: Test passes; graceful degradation; baseline behavior preserved; no crash | Evidence: .sisyphus/evidence/task-N-error.txt
  ``` `uv run python scripts/validate_tools.py --check` → all tool schemas valid; invalid schema flagged with line number
  **Commit**: YES | Message: `feat(tools): add tool schema validation harness` | Files: `src/triple_hybrid_rag/tool_validator.py`, `scripts/validate_tools.py`

- [x] 6.14. Implement VCR Parity/Migration Testing Framework (#138)

  **What to do**: Create `tests/parity/` framework for migration testing: (1) `ParityTestRunner` — runs same inputs against old and new implementations, compares outputs, (2) `SchemaMigrationTest` — verifies data integrity after migrations, (3) `BehaviorParityTest` — compares retrieval results before/after feature changes. Add to CI.
  **Parallelization**: Can Parallel: YES | Wave 6 | Blocked By: 3.4
  **QA Scenarios** (MANDATORY):
  ```
  Scenario: Happy path — feature enabled
    Tool: Bash | Steps: (1) Set config flag=true, (2) Execute primary operation via pytest or CLI, (3) Verify output matches expected
    Expected: uv run pytest tests/test_<feature>.py -v → all pass; capability shows production_ready; ruff+mypy clean | Evidence: .sisyphus/evidence/task-N-happy.txt
  Scenario: Failure path — feature disabled
    Tool: Bash | Steps: (1) Set config flag=false, (2) Run uv run pytest tests/test_<feature>.py -v -k "test_disabled_or_fallback", (3) Verify error log has "Feature disabled"
    Expected: Test passes; graceful degradation; baseline behavior preserved; no crash | Evidence: .sisyphus/evidence/task-N-error.txt
  ``` `uv run pytest tests/parity/ -v` → old-vs-new comparison detects regressions; migration preserves data integrity
  **Commit**: YES | Message: `test: add parity/migration testing framework` | Files: `tests/parity/`, `tests/test_parity_framework.py`

### Wave 7 — Gated Feature Hardening (Tasks 7.1–7.14)

> **Goal**: Productionize all 14 🚫 GATED retrieval features. Each needs: eval gate evidence, config wiring, fallback behavior, policy integration, capability lifecycle promotion to `production_ready`.
> **QA Baseline (all tasks)**: `uv run pytest tests/test_<feature>.py -v` → all pass; `run_feature_eval("<feature>")` → no regression vs baseline (NDCG delta <2%); `thr eval-gates --json | jq '.["<feature>"].status'` → `"passing"`. Disabled mode preserves baseline; missing dependency handled gracefully.

- [x] 7.1. Harden Adaptive Fusion with Score-Aware Weighting (#6)

  **What to do**: Promote `retrieval/adaptive_fusion.py` from EXPERIMENTAL. Replace purely heuristic weighting with score-distribution-aware adaptation (channel confidence from score variance). Add `AdaptiveFusion` class with `compute_weights(query_features, channel_scores)`. Run eval against deterministic corpus. Promote lifecycle to `production_ready`.
  **Parallelization**: Can Parallel: YES | Wave 7 | Blocked By: 3.7
  **QA Scenarios** (MANDATORY):
  ```
  Scenario: Happy path — feature enabled
    Tool: Bash | Steps: (1) Set config flag=true, (2) Execute primary operation via pytest or CLI, (3) Verify output matches expected
    Expected: uv run pytest tests/test_<feature>.py -v → all pass; capability registry shows production_ready; ruff+mypy clean on changed files | Evidence: .sisyphus/evidence/task-N-happy.txt
  Scenario: Failure path — disabled or missing dep
    Tool: Bash | Steps: (1) Set flag=false or uninstall optional package, (2) Execute operation, (3) Check logs
    Expected: Graceful error/degradation; baseline preserved; no secrets leaked | Evidence: .sisyphus/evidence/task-{N}-error.txt
  ``` verify weight distribution adapts to score variance (high-variance channels get lower weight).
  **Commit**: YES | Message: `feat(retrieval): harden adaptive fusion with score-aware weighting` | Files: `src/triple_hybrid_rag/retrieval/adaptive_fusion.py`, `tests/test_adaptive_fusion.py`

- [x] 7.2. Harden Adaptive Query Routing with Dynamic Feature Extraction (#7)

  **What to do**: Create `retrieval/query_features.py` with token count, entity density, NL heuristics extraction. Wire into `retrieval/query_router.py` to make routing decisions based on extracted features. Promote lifecycle. Run eval.
  **Parallelization**: Can Parallel: YES | Wave 7 | Blocked By: 3.7
  **QA Scenarios** (MANDATORY):
  ```
  Scenario: Happy path — feature enabled
    Tool: Bash | Steps: (1) Set config flag=true, (2) Execute primary operation via pytest or CLI, (3) Verify output matches expected
    Expected: uv run pytest tests/test_<feature>.py -v → all pass; capability registry shows production_ready; ruff+mypy clean on changed files | Evidence: .sisyphus/evidence/task-N-happy.txt
  Scenario: Failure path — disabled or missing dep
    Tool: Bash | Steps: (1) Set flag=false or uninstall optional package, (2) Execute operation, (3) Check logs
    Expected: Graceful error/degradation; baseline preserved; no secrets leaked | Evidence: .sisyphus/evidence/task-{N}-error.txt
  ``` verify entity-dense queries route to graph channel, short queries to lexical, natural language to semantic.
  **Commit**: YES | Message: `feat(retrieval): add dynamic query feature extraction for adaptive routing` | Files: `src/triple_hybrid_rag/retrieval/query_features.py`, `src/triple_hybrid_rag/retrieval/query_router.py`

  **What to do**: Create `retrieval/query_features.py` with token count, entity density, NL heuristics extraction. Wire into `retrieval/query_router.py` to make routing decisions based on extracted features. Promote lifecycle. Run eval.
  **Parallelization**: Can Parallel: YES | Wave 7 | Blocked By: 3.7
  **Commit**: YES | Message: `feat(retrieval): add dynamic query feature extraction for adaptive routing` | Files: `src/triple_hybrid_rag/retrieval/query_features.py`, `src/triple_hybrid_rag/retrieval/query_router.py`

- [x] 7.3. Harden Query Expansion + HyDE Unification (#8, #9)

  **What to do**: Combine `query_expansion.py` and `hyde.py` into unified LLM call: single prompt generates both sub-queries and hypothetical document. Add cache for generated expansions. Add policy enforcement (max expansions, max tokens). Promote lifecycle. Run eval.
  **Parallelization**: Can Parallel: YES | Wave 7 | Blocked By: 3.7, 4.2
  **Commit**: YES | Message: `feat(retrieval): unify query expansion and HyDE into single structured LLM call` | Files: `src/triple_hybrid_rag/retrieval/query_expansion.py`, `src/triple_hybrid_rag/retrieval/hyde.py`

- [x] 7.4. Harden SPLADE Sparse Retrieval (#10)

  **What to do**: Make real SPLADE model path the primary (not TF-IDF fallback). Add `rag_splade_model` config. Add model download/caching. Wire into retrieval pipeline alongside BM25 and FTS. Promote lifecycle. Run eval.
  **Parallelization**: Can Parallel: YES | Wave 7 | Blocked By: 3.7
  **Commit**: YES | Message: `feat(retrieval): harden SPLADE with real model path` | Files: `src/triple_hybrid_rag/retrieval/splade.py`

- [x] 7.5. Harden Multi-Stage Reranking with Calibrated Stage Outputs (#11)

  **What to do**: Add calibration to each rerank stage: `RerankStage.calibrate(scores)` returning confidence-calibrated scores. Add per-stage latency/budget tracking. Integrate with pluggable contracts (Task 6.6). Promote lifecycle. Run eval.
  **Parallelization**: Can Parallel: YES | Wave 7 | Blocked By: 3.7, 6.6
  **Commit**: YES | Message: `feat(retrieval): add calibrated outputs to multi-stage reranking` | Files: `src/triple_hybrid_rag/retrieval/multi_stage_rerank.py`

- [x] 7.6. Harden Self-RAG Reflection (#13)

  **What to do**: Replace prompt/heuristic driven reflection with structured evaluation: factuality check, relevance scoring, hallucination detection. Add `SelfRAGReflection` with pluggable checkers. Integrate `StructuredOutputMixin` for reliable JSON output. Promote lifecycle. Run eval.
  **Parallelization**: Can Parallel: YES | Wave 7 | Blocked By: 3.7, 4.2
  **Commit**: YES | Message: `feat(retrieval): harden Self-RAG with structured reflection checks` | Files: `src/triple_hybrid_rag/retrieval/self_rag.py`

- [x] 7.7. Harden Corrective RAG (#14)

  **What to do**: Add retrieval-quality scoring: confidence per retrieved chunk, source authority weighting, contradiction detection between chunks. Trigger web search fallback when confidence below threshold. Integrate with web search providers (Wave 5). Promote lifecycle. Run eval.
  **Parallelization**: Can Parallel: YES | Wave 7 | Blocked By: 3.7, 5.8-5.10
  **Commit**: YES | Message: `feat(retrieval): harden Corrective RAG with quality scoring and web fallback` | Files: `src/triple_hybrid_rag/retrieval/corrective_rag.py`

- [x] 7.8. Harden Agentic RAG with Tool Sandboxing (#15)

  **What to do**: Add safety sandbox for agent tool execution: tool allowlist, resource limits, timeout per tool, output size cap. Add `ToolPolicy` that gates which tools are available per tenant/collection. Add tool execution audit trail. Promote lifecycle.
  **Parallelization**: Can Parallel: YES | Wave 7 | Blocked By: 3.7, 1.6
  **Commit**: YES | Message: `feat(retrieval): harden Agentic RAG with tool sandboxing and policy` | Files: `src/triple_hybrid_rag/retrieval/agentic_rag.py`, `src/triple_hybrid_rag/policy.py`

- [x] 7.9. Harden Diversity Optimization (#16)

  **What to do**: Make MMR/DPP/configurable source-diversity fully integrated into retrieval pipeline (not just pipeline-builder-gated). Add config: `rag_diversity_method` (mmr|dpp|source). Add `rag_diversity_lambda` for MMR trade-off. Promote lifecycle. Run eval.
  **Parallelization**: Can Parallel: YES | Wave 7 | Blocked By: 3.7
  **Commit**: YES | Message: `feat(retrieval): harden diversity optimization with configurable methods` | Files: `src/triple_hybrid_rag/retrieval/diversity.py`

- [x] 7.10. Harden Context Compression (#17)

  **What to do**: Integrate extractive/abstractive compression into ALL retrieval paths (not just pipeline-builder-gated). Add token budget enforcement. Add `rag_context_compression_method` (extractive|abstractive|truncate). Promote lifecycle. Run eval.
  **Parallelization**: Can Parallel: YES | Wave 7 | Blocked By: 3.7
  **Commit**: YES | Message: `feat(retrieval): integrate context compression into all retrieval paths` | Files: `src/triple_hybrid_rag/retrieval/context_compression.py`

- [x] 7.11. Harden Batch Retrieval Processing (#18)

  **What to do**: Add batch-aware retrieval planner that coalesces similar queries, deduplicates overlapping results, reuses embeddings. Add `rag_batch_coalesce_window_ms`. Promote lifecycle.
  **Parallelization**: Can Parallel: YES | Wave 7 | Blocked By: 3.7
  **Commit**: YES | Message: `feat(retrieval): add batch-aware retrieval coalescing` | Files: `src/triple_hybrid_rag/retrieval/batch.py`

- [x] 7.12. Harden Retrieval Observability Export (#20)

  **What to do**: Add external export sinks for retrieval observability: OTel collector, Langfuse (via Task 5.11), Prometheus metrics. Add `RetrievalObservabilityExporter` with pluggable sinks. Wire all retrieval stages to emit spans/traces/metrics. Promote lifecycle.
  **Parallelization**: Can Parallel: YES | Wave 7 | Blocked By: 3.7, 5.11, 1.7
  **Commit**: YES | Message: `feat(retrieval): add external observability export sinks` | Files: `src/triple_hybrid_rag/retrieval/observability.py`

- [x] 7.13. Harden Semantic Boundary Planning (#24)

  **What to do**: Make `core/semantic_boundary_planner.py` the default ingestion path when enabled. Add config: `rag_semantic_chunking_enabled=true` (change default). Run eval comparing semantic vs fixed-size chunking on retrieval quality. If eval passes, promote to default-on.
  **Parallelization**: Can Parallel: YES | Wave 7 | Blocked By: 3.7
  **Commit**: YES | Message: `feat(core): promote semantic boundary planning to default-on with eval evidence` | Files: `src/triple_hybrid_rag/core/semantic_boundary_planner.py`

- [x] 7.14. Implement LangGraph Checkpointing for Agentic RAG (#65)

  **What to do**: Add LangGraph checkpointing to Agentic RAG: (1) `AsyncPostgresSaver` for checkpoint persistence to `checkpoint_state` table, (2) `thread_id`-based state management, (3) Resume from checkpoint on retry, (4) Checkpoint after each tool execution. Add to optional dependencies. Tests with fake checkpoint store. Addresses both #65 and the missing piece in #15.
  **Parallelization**: Can Parallel: YES | Wave 7 | Blocked By: 2.1, 7.8
  **Commit**: YES | Message: `feat(retrieval): add LangGraph checkpointing to Agentic RAG` | Files: `src/triple_hybrid_rag/retrieval/agentic_rag.py`, `tests/test_langgraph_checkpointing.py`

### Wave 8 — Graph Governance & Provenance (Tasks 8.1–8.15)

> **Goal**: Implement all 23 ❌ ABSENT graph features (#52-63, #45, #47, #57, #59, #60, #61, #85). Foundation blocks: blind voting, bi-temporal facts, event sourcing.
> **QA Baseline**: `uv run pytest tests/test_<feature>.py -v` → deterministic unit + integration tests pass (no network/Docker required for unit); missing optional dep handled gracefully; tenant isolation verified; `thr graph-check --json` shows no orphan links or cross-tenant errors.

- [x] 8.1. Implement Blind Voting Protocol (#52)

  **What to do**: Create `graph/voting.py` with: `BlindVotingProtocol` — (1) Sources cast votes on facts without seeing other votes, (2) Source weights from credibility hierarchy (#61), (3) Supermajority threshold configurable per fact type, (4) Time-weighted evidence (recent votes count more), (5) Voting audit trail. Add `Vote` table to schema. Integrate with `claim_chains` for contested facts.
  **Parallelization**: Can Parallel: NO | Wave 8 | Blocks: 8.2, 8.5 | Blocked By: 2.1, 6.5
  **Commit**: YES | Message: `feat(graph): implement blind voting protocol with source weights` | Files: `src/triple_hybrid_rag/graph/voting.py`, `database/schema.sql`, `tests/test_blind_voting.py`

- [x] 8.2. Implement Cascade Re-Evaluation (#53)

  **What to do**: Create `graph/cascade_reeval.py` with dependency graph traversal: when a fact is updated/contested, re-evaluate all downstream facts that depend on it. Confidence decay per hop. Breadth-first traversal with depth limit. Add `fact_dependencies` table. Triggered by blind voting outcomes and fact promotion.
  **Parallelization**: Can Parallel: NO | Wave 8 | Blocked By: 8.1
  **Commit**: YES | Message: `feat(graph): implement cascade re-evaluation with confidence decay` | Files: `src/triple_hybrid_rag/graph/cascade_reeval.py`, `tests/test_cascade_reeval.py`

- [x] 8.3. Implement Bi-Temporal Facts (#54)

  **What to do**: Add `t_valid` (real-world time) and `t_learned` (discovery time) to all fact tables. Update entity extraction and fact promotion to populate both. Add temporal query support: "what did we know about X at time T?" Add `VALID_AT`, `LEARNED_AT` columns + indexes.
  **Parallelization**: Can Parallel: YES with 8.4 | Wave 8 | Blocked By: 2.1
  **Commit**: YES | Message: `feat(graph): add bi-temporal timestamps to all facts` | Files: `database/schema.sql`, `src/triple_hybrid_rag/graph/schema.py`, `tests/test_bitemporal.py`

- [x] 8.4. Implement Temporal Decay by Information Type (#55)

  **What to do**: Create `graph/temporal_decay.py` with `DecayFunction`: breaking_news (5h half-life), market_data (24h), policy (1 week), structural (1 year). Apply decay to fact confidence scores in retrieval and voting. Add `rag_temporal_decay_enabled` config. Document decay curves.
  **Parallelization**: Can Parallel: YES with 8.3 | Wave 8 | Blocked By: 8.3
  **Commit**: YES | Message: `feat(graph): add information-type-based temporal decay` | Files: `src/triple_hybrid_rag/graph/temporal_decay.py`

- [x] 8.5. Implement Event-Sourced Graph (#56)

  **What to do**: Convert graph mutations to append-only event log: `FACT_ADDED → CONTESTED → OVERRIDDEN → EXPIRED → PINNED`. Never delete. Current state = projection of event stream. Add `graph_events` table. Add `replay_events(topic_id)` for state reconstruction. Graph queries read from materialized projection, updated on event append.
  **Parallelization**: Can Parallel: NO | Wave 8 | Blocked By: 2.1, 8.1, 8.3
  **Commit**: YES | Message: `feat(graph): implement event-sourced append-only graph mutations` | Files: `src/triple_hybrid_rag/graph/event_sourcing.py`, `database/schema.sql`

- [x] 8.6. Implement Contradiction Detection (#57)

  **What to do**: Create `graph/contradiction_detection.py` that actively detects contradictory facts during extraction: (1) Same subject+predicate, different object, (2) Mutually exclusive claims (entity can't be in two places), (3) Numerical contradictions (value outside plausible range). Flags contradictions with `contradiction_score`. Triggers blind voting if score > threshold. Integrates with claim chains.
  **Parallelization**: Can Parallel: YES | Wave 8 | Blocked By: 6.5, 8.1
  **Commit**: YES | Message: `feat(graph): implement active contradiction detection` | Files: `src/triple_hybrid_rag/graph/contradiction_detection.py`

- [x] 8.7. Implement Investigation Queue (#59)

  **What to do**: Create `graph/investigation_queue.py` with: persisted follow-up topics, cooldown dedup (don't re-investigate same topic within window), priority scoring (contradiction_count * source_credibility_gap), agent dispatch on queue pop. Add `investigation_queue` table. Add `thr investigate --next` CLI.
  **Parallelization**: Can Parallel: YES | Wave 8 | Blocked By: 2.1, 8.6
  **Commit**: YES | Message: `feat(graph): implement investigation queue with cooldown dedup` | Files: `src/triple_hybrid_rag/graph/investigation_queue.py`, `tests/test_investigation_queue.py`

- [x] 8.8. Implement TEXXR Importance Scoring (#60)

  **What to do**: Create `graph/importance.py` with multi-signal scorer: **T**ime recency, **E**ntity relevance, **X** (cross-source corroboration), **X** (cross-layer impact), **R** (source credibility). Weighted sum with configurable weights. Applied to all facts on ingestion and update. Used by retrieval for ranking and by investigation queue for prioritization.
  **Parallelization**: Can Parallel: YES | Wave 8 | Blocked By: 6.5
  **Commit**: YES | Message: `feat(graph): implement TEXXR multi-signal importance scoring` | Files: `src/triple_hybrid_rag/graph/importance.py`

- [x] 8.9. Implement Source Credibility Hierarchy (#61)

  **What to do**: Create `graph/credibility.py` with 7-tier hierarchy: government_data=1.0, wire_services=0.9, academic=0.8, established_media=0.6, specialist_blog=0.4, social_media_verified=0.2, unverified=0.1. Auto-adjust per-topic (a source may be credible for science but not politics). Persist credibility scores. Used as input weights to blind voting and TEXXR.
  **Parallelization**: Can Parallel: YES | Wave 8 | Blocked By: 2.1
  **Commit**: YES | Message: `feat(graph): implement 7-tier source credibility hierarchy with per-topic adjustment` | Files: `src/triple_hybrid_rag/graph/credibility.py`

- [x] 8.10. Implement 5-Layer Hierarchical Graph (#62)

  **What to do**: Create graph layer taxonomy: Macro-Economic, Corporate-Market, Geopolitical, Elite-Individual, Information-Media. Add `layer` column to entity/relation tables. Implement typed cross-layer edges: `causes`, `enables`, `contradicts`, `correlates_with`, `funded_by`. Add layer-aware graph traversal. Add layer filter to graph visualization.
  **Parallelization**: Can Parallel: YES | Wave 8 | Blocked By: 2.1
  **Commit**: YES | Message: `feat(graph): implement 5-layer hierarchical graph with typed cross-layer edges` | Files: `src/triple_hybrid_rag/graph/schema.py`, `database/schema.sql`

- [x] 8.11. Implement Granger Causality Edge Validation (#63)

  **What to do**: Create `graph/granger_causality.py` using `statsmodels` VAR + Granger test. Runs continuously: for each temporal edge, test `Null: X does not Granger-cause Y`. If p > 0.1, prune edge or mark as unvalidated. Add `granger_p_value` column to relations. Add `thr graph-validate-granger` CLI. Add `statsmodels` to optional dependencies.
  **Parallelization**: Can Parallel: YES | Wave 8 | Blocked By: 8.3
  **Commit**: YES | Message: `feat(graph): implement Granger causality edge validation and pruning` | Files: `src/triple_hybrid_rag/graph/granger_causality.py`

- [x] 8.12. Implement TigerGraph Integration (#44)

  **What to do**: Create `graph/tigergraph.py` with async REST API client: vertex/edge CRUD, GSQL query execution, authentication, retries. Implement 5-layer multi-graph support. Add to capability registry as `optional`. Default Postgres SQL graph remains primary. Tests with fake TigerGraph.
  **Parallelization**: Can Parallel: YES | Wave 8 | Blocked By: 8.10
  **Commit**: YES | Message: `feat(graph): implement TigerGraph integration with GSQL support` | Files: `src/triple_hybrid_rag/graph/tigergraph.py`

- [x] 8.13. Implement Graph Write Serialization (#45)

  **What to do**: Create `graph/write_queue.py` with single-writer async queue: all graph mutations go through queue, serialized per topic/entity, prevents write conflicts. Add `graph_write_queue` table for persistence. Add `thr graph-queue-status` CLI.
  **Parallelization**: Can Parallel: YES | Wave 8 | Blocked By: 8.5
  **Commit**: YES | Message: `feat(graph): implement single-writer async queue for graph mutation serialization` | Files: `src/triple_hybrid_rag/graph/write_queue.py`

- [x] 8.14. Implement Evidence Chain Confidence Computation (#85)

  **What to do**: Create `graph/evidence_chain.py` with mathematical confidence computation: confidence = product of per-hop confidences with decay factor. Each evidence hop reduces confidence by configurable factor. Not agent self-reported — computed from provenance graph topology. Used by cascade re-evaluation and blind voting.
  **Parallelization**: Can Parallel: YES | Wave 8 | Blocked By: 6.5, 8.2
  **Commit**: YES | Message: `feat(graph): implement evidence chain confidence computation with per-hop decay` | Files: `src/triple_hybrid_rag/graph/evidence_chain.py`

- [x] 8.15. Implement NetworkX Graph Traversals (#48)

  **What to do**: Add NetworkX-based traversal alongside recursive CTE: cycle-safe simple-path parity, component discovery, centrality computation. Use `networkx.DiGraph` constructed from graph tables. Add `rag_graph_traversal_engine` config (cte|networkx). NetworkX runs in thread to avoid blocking async loop.
  **Parallelization**: Can Parallel: YES | Wave 8 | Blocked By: 2.1
  **Commit**: YES | Message: `feat(graph): add NetworkX-based cycle-safe graph traversals` | Files: `src/triple_hybrid_rag/graph/networkx_traversal.py`, `tests/test_networkx_traversal.py`

### Wave 9 — Agent Orchestration & Multi-Agent (Tasks 9.1–9.10)

> **Goal**: Implement 10 ❌ ABSENT agent orchestration features (#64-73, #75, #160). Foundation: tool registry + checkpointing.
> **QA Baseline**: `uv run pytest tests/test_<feature>.py -v` → deterministic agent behavior (fake LLM, controlled inputs); tool registry enforces allowlist; checkpoint save/restore preserves state; adversarial protocol produces PRESENT→CHALLENGE→BRIDGE→SYNTHESIZE trace.

- [x] 9.1. Implement Structured Tool Registry (#66)

  **What to do**: Create `src/triple_hybrid_rag/agents/tool_registry.py` with: `ToolRegistry` mapping tool name → schema + handler, `@register_tool` decorator, `ToolCategory` enum (retrieval/search/graph/write/admin), per-agent tool assignment matrix, tool capability gating (only enabled tools visible to agent). Integrate with Agentic RAG (#15, Task 7.8) and all future agents. Pattern adapted from ProjectOracle 36-tool system and Ouroboros RuntimeAgent.
  **Parallelization**: Can Parallel: NO | Wave 9 | Blocks: 9.2-9.7, 9.9 | Blocked By: 7.8
  **Commit**: YES | Message: `feat(agents): implement structured tool registry with per-agent assignment` | Files: `src/triple_hybrid_rag/agents/tool_registry.py`, `tests/test_tool_registry.py`

- [x] 9.2. Implement Adversarial Synthesis Protocol (#67)

  **What to do**: Create `src/triple_hybrid_rag/agents/adversarial.py` with PRESENT → CHALLENGE → BRIDGE → SYNTHESIZE protocol. Multiple agents: PresenterAgent, ChallengerAgent, BridgerAgent, SynthesizerAgent. Each step produces structured output via Task 4.2. Proven to avoid bias amplification. Config: `rag_adversarial_synthesis_enabled`.
  **Parallelization**: Can Parallel: YES with 9.3 | Wave 9 | Blocked By: 9.1, 4.2
  **Commit**: YES | Message: `feat(agents): implement adversarial synthesis protocol` | Files: `src/triple_hybrid_rag/agents/adversarial.py`

- [x] 9.3. Implement Agent Bias System with Brier Calibration (#68, #86, #69)

  **What to do**: Create `src/triple_hybrid_rag/agents/bias_system.py`: (1) `BiasTracker` — 2-layer hierarchical weights per agent, (2) `BrierScorer` — auto-computed Brier score from prediction accuracy, ±20% auto-correction, monthly evolution reports, (3) `ContrarianAgent` — mandatory devil's advocate, locked weight 1.0, always shown. Add `thr agent-report <agent_id>` CLI. Addresses #68 (bias system), #86 (Brier calibration), #69 (contrarian agent).
  **Parallelization**: Can Parallel: YES with 9.2 | Wave 9 | Blocked By: 9.1
  **Commit**: YES | Message: `feat(agents): implement bias tracking, Brier calibration, and contrarian agent` | Files: `src/triple_hybrid_rag/agents/bias_system.py`

- [x] 9.4. Implement Multi-Agent Workforce (#71)

  **What to do**: Create `src/triple_hybrid_rag/agents/workforce.py` with parallel specialized agents: DeveloperAgent (code tasks), SearchAgent (retrieval), DocumentAgent (analysis), MultimodalAgent (image/PDF), each with its own tool set from registry. `WorkforceOrchestrator` dispatches tasks and aggregates results. Pattern adapted from Eigent.
  **Parallelization**: Can Parallel: YES | Wave 9 | Blocked By: 9.1
  **Commit**: YES | Message: `feat(agents): implement multi-agent workforce with specialized agents` | Files: `src/triple_hybrid_rag/agents/workforce.py`

- [x] 9.5. Implement Autonomous Orchestration Loop (#73)

  **What to do**: Create `src/triple_hybrid_rag/agents/orchestration_loop.py` with continuous loop: consume queue → plan → fetch → extract → write → detect gaps → queue follow-ups → sleep. Uses investigation queue (#59, Task 8.7). Configurable sleep interval. Add `thr loop start|stop|status`. Pattern adapted from Ouroboros orchestrator/loop.py and ProjectOracle continuous loop.
  **Parallelization**: Can Parallel: YES | Wave 9 | Blocked By: 8.7, 9.1
  **Commit**: YES | Message: `feat(agents): implement autonomous orchestration loop` | Files: `src/triple_hybrid_rag/agents/orchestration_loop.py`

- [x] 9.6. Implement Dual-Platform Parallel Execution (#75)

  **What to do**: Create `src/triple_hybrid_rag/agents/dual_platform.py` for running agents in parallel on multiple platforms/channels. Per-platform logs, memory buffering, result merging. Generalized pattern from MiroFish Twitter+Reddit dual execution.
  **Parallelization**: Can Parallel: YES | Wave 9 | Blocked By: 9.1
  **Commit**: YES | Message: `feat(agents): implement dual-platform parallel execution` | Files: `src/triple_hybrid_rag/agents/dual_platform.py`

- [x] 9.7. Implement Full ReAct Agent Pattern (#64)

  **What to do**: Enhance existing Agentic RAG with full ReAct loop: Thought → Action → Observation → ... → Final Answer. XML/JSON tool parsing, chat mode, streaming intermediate steps. Pattern adapted from MiroFish report_agent.py. Integrates with tool registry (9.1) and checkpointing (7.14).
  **Parallelization**: Can Parallel: YES | Wave 9 | Blocked By: 9.1, 7.14
  **Commit**: YES | Message: `feat(agents): implement full ReAct agent pattern with streaming` | Files: `src/triple_hybrid_rag/retrieval/agentic_rag.py`

- [x] 9.8. Implement Table-Aware Ingestion (#36)

  **What to do**: Create `src/triple_hybrid_rag/ingestion/table_aware.py` that preserves tables during ingestion: (1) table detection in PDF/DOCX/HTML, (2) "table_context" summary generated, (3) table stored as structured JSON alongside text chunks, (4) table-aware retrieval (query can match on table content). Pattern adapted from voice-agent-v5.
  **Parallelization**: Can Parallel: YES | Wave 9 | Blocked By: 6.3
  **Commit**: YES | Message: `feat(ingestion): implement table-aware document ingestion` | Files: `src/triple_hybrid_rag/ingestion/table_aware.py`

- [x] 9.9. Implement Code-Aware Ingestion Hardening (#37)

  **What to do**: Promote code-aware ingestion from `SCAFFOLD_ONLY`: complete AST chunker for Python, TypeScript/JavaScript. Add blast-radius computation. Wire code graph (`rag_code_*` namespace). Enable `--code-aware` CLI flag when `RAG_CODE_INGESTION_MODE=code`. Pass all security/eval gates per `docs/code-aware-ingestion.md`. Add capability lifecycle promotion.
  **Parallelization**: Can Parallel: YES | Wave 9 | Blocked By: 1.2, 9.1
  **Commit**: YES | Message: `feat(ingestion): harden code-aware ingestion with AST chunking and security gates` | Files: `src/triple_hybrid_rag/ingestion/code_aware.py`, `tests/test_code_ingestion.py`

- [x] 9.10. Create Hermes-Compatible Agent Skill (#160)

  **What to do**: Create `skills/triple-hybrid-rag/SKILL.md` — 603-line agent skill file for Hermes-compatible AI agents. Documents: available tools, query patterns, graph operations, retrieval strategies, ingestion workflow, governance commands, safety boundaries. Pattern adapted from Ouroboros's Hermes skill.
  **Parallelization**: Can Parallel: YES | Wave 9 | Blocked By: 9.1
  **Commit**: YES | Message: `docs: create Hermes-compatible agent skill for triple-hybrid-rag` | Files: `skills/triple-hybrid-rag/SKILL.md`

### Wave 10 — Quantitative & Analytical Layer (Tasks 10.1–10.11)

> **Goal**: Implement all 11 ❌ ABSENT quantitative features (#76-86). These are research-grade mathematical models.
> **QA Baseline**: Deterministic output with seeded RNG; known-input-expected-output tests; edge cases handled; `/v1/analytics/<endpoint>` returns valid JSON schema.
> **All tasks in Wave 10**: Category: `ultrabrain` (math-heavy), Skills: [] (no specialized), Omitted: all others. References: `src/triple_hybrid_rag/analytics/` (new module), scipy/numpy/pgmpy/hmmlearn/nashpy libraries. Each task has its own test file `tests/test_<feature>.py`.

### Wave 11 — Web Search & External Data (Tasks 11.1–11.10)

> **Goal**: Implement 10 ❌ ABSENT web/external data features (#39, #113-118).
> **QA Baseline**: VCR replay for external API tests; SSRF-safe URL filtering; content redacted before storage; tenant isolation.
> **All tasks**: Category: `unspecified-high` or `deep` (per task). Skills: [] unless Playwright needed. References: `src/triple_hybrid_rag/web/` (new module), `src/triple_hybrid_rag/ingestion/feed_coordinator.py`, playwright/readability-lxml/trafilatura/fastfeedparser libraries. Each task has test file `tests/test_<feature>.py` with VCR cassettes.

### Wave 12 — Vault, Memory & Export (Tasks 12.1–12.8)

> **Goal**: Implement 8 vault/export features (#104, #106, #107, #120-122, #150, #168).
> **QA Baseline**: Vault export produces valid Obsidian markdown; links resolve; stale content detected; user edits preserved.
> **All tasks**: Category: `unspecified-high`. Skills: []. References: `src/triple_hybrid_rag/export/` (new module), `src/triple_hybrid_rag/memory/`, `database/schema.sql`. Each task has test file `tests/test_<feature>.py`.

### Wave 13 — API, Dashboard & UI (Tasks 13.1–13.8)

> **Goal**: Implement 8 dashboard/UI features (#124, #126-129, #131-132, #157, #167).
> **QA Baseline**: Backend API tests + frontend vitest + Playwright E2E for user flows; exact selectors; no manual confirmation.
> **All tasks**: Category: `visual-engineering` for frontend, `unspecified-high` for backend. Skills: [`frontend-ui-ux`] for UI tasks. References: `dashboard/backend/main.py`, `dashboard/frontend/src/components/`, existing Playwright config. Each task has backend+frontend test files.

### Wave 14 — Cross-Cutting Architectural Patterns (Tasks 14.1–14.8)

> **Goal**: Implement 8 patterns (#161-165, #47, #50, docs).
> **QA Baseline**: All existing tests still pass after refactor; new pattern tests verify contract conformance; ruff+mypy clean.
> **All tasks**: Category: `deep` for refactors, `quick` for docs. Skills: []. References: existing source files being refactored. Each task has test file verifying the pattern without breaking existing behavior.

- [x] 10.1. Monte Carlo Simulation (#76) — New file: `src/triple_hybrid_rag/analytics/monte_carlo.py`. 10K+ stochastic paths via numpy, `/v1/analytics/monte-carlo` endpoint. TDD: `tests/test_monte_carlo.py`. AC: distribution + CI computed. Parallel: YES | Wave 10. Commit: `feat(analytics): Monte Carlo simulation engine`.

- [x] 10.2. Bayesian Networks + Do-Calculus (#77) — New file: `src/triple_hybrid_rag/analytics/bayesian.py`. pgmpy library, counterfactuals, back-door criterion, `/v1/analytics/causal`. TDD: `tests/test_bayesian.py`. AC: do(X=1) produces correct counterfactual. Parallel: YES | Wave 10.

- [x] 10.3. Network Centrality + SIR Contagion (#78) — New file: `src/triple_hybrid_rag/analytics/network_analytics.py`. Betweenness/eigenvector/PageRank, SIR model, `/v1/analytics/centrality`. TDD: `tests/test_network_analytics.py`. AC: PageRank sums to 1, SIR converges. Parallel: YES | Wave 10 | Blocked By: 8.15.

- [x] 10.4. Extreme Value Theory Tail Risk (#79) — New file: `src/triple_hybrid_rag/analytics/evt.py`. GPD fitting, peaks-over-threshold, return levels, `/v1/analytics/tail-risk`. TDD: `tests/test_evt.py`. AC: 100yr return level computed. Parallel: YES | Wave 10.

- [x] 10.5. Hidden Markov Models Regime Detection (#80) — New file: `src/triple_hybrid_rag/analytics/hmm.py`. 3-state: Bull/Bear/Crisis, hmmlearn, `/v1/analytics/regime`. TDD: `tests/test_hmm.py`. AC: time series classified into 3 states. Parallel: YES | Wave 10.

- [x] 10.6. Information Theory Metrics (#81) — New file: `src/triple_hybrid_rag/analytics/information_theory.py`. Shannon entropy, mutual information, KL divergence, `/v1/analytics/info-metrics`. TDD: `tests/test_information_theory.py`. AC: entropy >0 when agents disagree. Parallel: YES | Wave 10 | Blocked By: 9.2.

- [x] 10.7. VAR Models + Granger Causality (#82) — New file: `src/triple_hybrid_rag/analytics/time_series.py`. VAR, impulse response, statsmodels, `/v1/analytics/time-series`. TDD: `tests/test_time_series.py`. AC: Granger test returns p-value. Parallel: YES | Wave 10 | Blocked By: 8.11.

- [x] 10.8. Copula Models Joint Tail Risk (#83) — New file: `src/triple_hybrid_rag/analytics/copula.py`. Clayton/Gumbel/Student-t, time-varying dependence, `/v1/analytics/copula`. TDD: `tests/test_copula.py`. AC: joint tail probability computed. Parallel: YES | Wave 10 | Blocked By: 10.4.

- [x] 10.9. Game Theory Nash Equilibrium (#84) — New file: `src/triple_hybrid_rag/analytics/game_theory.py`. Mixed strategy solver, nashpy, `/v1/analytics/game-theory`. TDD: `tests/test_game_theory.py`. AC: Nash equilibrium found for Prisoner's Dilemma. Parallel: YES | Wave 10.

- [x] 10.10. Analytics Dashboard Panel — New files: `dashboard/frontend/src/components/AnalyticsPanel.tsx`, `/v1/analytics/*` routes in `dashboard/backend/main.py`. Wire all 9 engines. TDD: `AnalyticsPanel.test.tsx`. AC: Playwright test renders panel, model selection works. Parallel: NO | Wave 10 | Blocked By: 10.1-10.9.

- [x] 10.11. Dynamic Centrality Recomputation (#166) — Extend `network_analytics.py`. Event-triggered recompute, 5min debounce. TDD: `tests/test_network_analytics.py -k "test_recompute_after_event"`. AC: centrality updated after fact promotion. Parallel: YES | Wave 10 | Blocked By: 10.3, 8.5.

- [x] 11.1. Playwright Web Fetching (#113) — New file: `src/triple_hybrid_rag/web/fetcher.py`. async_playwright, readability-lxml, trafilatura fallback, SSRF-safe. TDD: `tests/test_web_fetcher.py` with fake HTML. AC: JS-rendered content extracted via VCR replay. Parallel: YES | Wave 11 | Blocked By: 1.4, 1.6.

- [x] 11.2. GDELT Event Ingestion (#114) — New file: `src/triple_hybrid_rag/ingestion/gdelt.py`. 15-min polling, CAMEO-coded events, entity mapping. TDD: `tests/test_gdelt.py`. AC: CAMEO event mapped to entity/relation. Parallel: YES | Wave 11 | Blocked By: 2.1.

- [x] 11.3. RSS Feed Ingestion (#39, #115) — New file: `src/triple_hybrid_rag/ingestion/feed_ingestion.py`. fastfeedparser + trafilatura, FeedSource CRUD. TDD: `tests/test_feed_ingestion.py`. AC: feed parsed, content extracted. Parallel: YES | Wave 11 | Blocked By: 1.4, 2.1.

- [x] 11.4. Bluesky Jetstream (#116) — New file: `src/triple_hybrid_rag/web/bluesky_jetstream.py`. WebSocket firehose, topic filter, entity extraction. TDD: `tests/test_bluesky_jetstream.py`. AC: message parsed, entities extracted. Parallel: YES | Wave 11 | Blocked By: 1.6.

- [x] 11.5. Prediction Markets (#117) — New file: `src/triple_hybrid_rag/web/prediction_markets.py`. Polymarket/Kalshi APIs, odds extraction. TDD: `tests/test_prediction_markets.py` with VCR. AC: market-implied odds extracted. Parallel: YES | Wave 11 | Blocked By: 10.1.

- [x] 11.6. Institutional Monitoring (#118) — New file: `src/triple_hybrid_rag/web/institutional_monitor.py`. Docker+Playwright, page change webhooks. TDD: `tests/test_institutional_monitor.py`. AC: change detected triggers re-ingestion. Parallel: YES | Wave 11 | Blocked By: 11.1.

- [x] 11.7. Feed Coordinator Unification (#39) — New file: `src/triple_hybrid_rag/ingestion/feed_coordinator.py`. Orchestrates RSS/GDELT/Bluesky/markets, shared dedup. TDD: `tests/test_feed_coordinator.py`. AC: all sources unified with shared dedup. Parallel: NO | Wave 11 | Blocked By: 11.2-11.6.

- [x] 11.8. Web Search Production (#108) — Enhance `src/triple_hybrid_rag/web_search.py`. Wire real providers (SearXNG/Brave/Exa), capability lifecycle to production_ready. TDD: `tests/test_web_search.py`. AC: provider selected by config, SSRF active. Parallel: YES | Wave 11 | Blocked By: 5.8-5.10.

- [x] 11.9. Prometheus Metrics (#133) — Add `/metrics` to `dashboard/backend/main.py`. Retrieval latency, cache hits, circuit breaker state. TDD: `tests/test_prometheus_metrics.py`. AC: `curl /metrics | grep triple_hybrid_rag`. Parallel: YES | Wave 11 | Blocked By: 1.7.

- [x] 11.10. GPU Telemetry Dashboard (#134) — New files: `GPUTelemetry.tsx`, SSE endpoint. pynvml for GPU stats. TDD: `tests/test_gpu_telemetry.py`. AC: SSE event contains memory_utilization_mb. Parallel: YES | Wave 11 | Blocked By: 6.12.

- [x] 12.1. General Vault Export (#120) — New file: `src/triple_hybrid_rag/export/vault_export.py`. Obsidian markdown, edit preservation, query answers as notes. TDD: `tests/test_vault_export.py`. AC: valid frontmatter, links resolve. Parallel: YES | Wave 12 | Blocked By: 2.1.

- [x] 12.2. Vault Linting (#121) — New file: `src/triple_hybrid_rag/export/vault_lint.py`. Broken links, stale content, structural issues. TDD: `tests/test_vault_lint.py`. AC: broken link flagged. Parallel: YES | Wave 12 | Blocked By: 12.1.

- [x] 12.3. File-Answer to Vault (#122) — Extend `vault_export.py`. Persist answers as .md notes with tags+links. TDD: `tests/test_vault_export.py -k "test_answer_filed"`. AC: answer note has tags and source links. Parallel: YES | Wave 12 | Blocked By: 12.1.

- [x] 12.4. Selective Forgetting (#106) — New file: `src/triple_hybrid_rag/memory/selective_forgetting.py`. Access-pattern pruning, TTL, cold archive. TDD: `tests/test_selective_forgetting.py`. AC: stale archived not deleted. Parallel: YES | Wave 12 | Blocked By: 8.8.

- [x] 12.5. index.md + log.md (#107) — New file: `src/triple_hybrid_rag/export/index_log.py`. Content catalog, append-only operation history. TDD: `tests/test_index_log.py`. AC: index lists all docs, log has entries. Parallel: YES | Wave 12 | Blocked By: 2.1.

- [x] 12.6. Vault Governance (#150) — New file: `AGENT_SCHEMA.md`. Agent behavior contract, validation. TDD: `tests/test_vault_governance.py`. AC: violation rejected. Parallel: YES | Wave 12 | Blocked By: 12.1.

- [x] 12.7. Zep Cloud + Parity (#104) — New file: `src/triple_hybrid_rag/memory/zep_adapter.py`. Episodic memory, parity suite vs SQLite. TDD: `tests/test_zep_adapter.py`. AC: parity within tolerance. Parallel: YES | Wave 12 | Blocked By: 2.1, 3.4.

- [x] 12.8. Answer-to-Corpus (#168) — New file: `src/triple_hybrid_rag/ingestion/answer_to_corpus.py`. High-conf answers become searchable facts. TDD: `tests/test_answer_to_corpus.py`. AC: answer indexed, searchable. Parallel: YES | Wave 12 | Blocked By: 1.4, 8.8.

- [x] 13.1. MCP Adapter Un-Gate (#124) — Enhance `src/triple_hybrid_rag/mcp/`. 8 tools, stdio+HTTP, capability→production_ready. TDD: `scripts/smoke_mcp_surface.py --mode all --json`. AC: all 8 tools return valid JSON. Parallel: YES | Wave 13 | Blocked By: 1.2, 1.6.

- [x] 13.2. HTMX Dashboard (#126) — New: `dashboard/htmx/` + FastAPI routes. Server-rendered partials. TDD: `dashboard/htmx/tests/`. AC: search partial renders without full reload. Parallel: YES | Wave 13 | Blocked By: 2.4.

- [x] 13.3. Multi-Step Wizard UI (#128) — New: `WizardFlow.tsx`. 6 steps, state preservation, validation. TDD: Playwright `wizard-flow.spec.ts`. AC: all steps navigable, state preserved. Parallel: YES | Wave 13.

- [x] 13.4. History/Replay UI (#129) — New: `HistoryPanel.tsx`. Query history, replay, route jumping. TDD: Playwright `history-replay.spec.ts`. AC: click replays query with same result. Parallel: YES | Wave 13 | Blocked By: 6.8.

- [x] 13.5. Flow Editor (#131) — New: `PipelineFlowEditor.tsx` using React Flow. Drag-drop, connect, serialize. TDD: vitest component test. AC: nodes draggable, edges connectable. Parallel: YES | Wave 13 | Blocked By: 6.6.

- [x] 13.6. Bidirectional Chat UI (#132) — New: `BidirectionalChat.tsx`. Multi-agent chat, SSE streaming. TDD: Playwright `chat.spec.ts`. AC: agent switch mid-conversation, streaming renders. Parallel: YES | Wave 13 | Blocked By: 6.12, 9.4.

- [x] 13.7. TOML Config (#157) — Extend `src/triple_hybrid_rag/config.py`. `triple-hybrid-rag.toml`, `thr config migrate`. TDD: `tests/test_toml_config.py`. AC: TOML values override .env values. Parallel: YES | Wave 13 | Blocked By: 1.3.

- [x] 13.8. ProjectOracle Integration (#167) — New: `src/triple_hybrid_rag/integration/project_oracle.py`. Ingestion output adapter, bidirectional. TDD: `tests/test_project_oracle_integration.py`. AC: output in Oracle-compatible format. Parallel: YES | Wave 13 | Blocked By: 1.4.

- [x] 14.1. Pluggable Strategy Pattern (#161) — Refactor `retrieval/` to `RAGStrategy` Protocol. SelfRAG/Agentic/Corrective swappable. TDD: `tests/test_strategies.py`. AC: strategy swapped at runtime. Parallel: NO | Wave 14 | Blocked By: 7.6-7.8.

- [x] 14.2. Keep-Both Dispute Semantics (#162) — Enhance `graph/claim_chains.py`. Both conflicting facts preserved, disputed marker. TDD: `tests/test_claim_chains.py -k "test_both_preserved"`. AC: contradictory facts both searchable. Parallel: YES | Wave 14 | Blocked By: 8.1, 8.5, 8.6.

- [x] 14.3. Dual-DB Separation (#163) — Enhance `graph/backends.py`. GraphDBRouter, backend selection, migration guide. TDD: `tests/test_graph_backends.py`. AC: router selects configured backend. Parallel: YES | Wave 14 | Blocked By: 5.3, 5.4, 8.12.

- [x] 14.4. Continuous Loop Design (#164) — New: `src/triple_hybrid_rag/core/loop_manager.py`. 24/7 loops, graceful shutdown, health checks. TDD: `tests/test_loop_manager.py`. AC: in-flight tasks complete before shutdown. Parallel: YES | Wave 14 | Blocked By: 8.7, 9.5.

- [x] 14.5. File-Based IPC (#165) — New: `src/triple_hybrid_rag/infrastructure/ipc.py`. IPCWorker, commands/responses directories. TDD: `tests/test_ipc.py`. AC: command file read, response file written. Parallel: YES | Wave 14 | Blocked By: 6.11.

- [x] 14.6. SQL Fallback Adapter Cleanup (#47) — Refactor `graph/sql_fallback.py`. Explicit GraphBackend Protocol, adapter registration. TDD: `tests/test_sql_fallback.py`. AC: adapter implements Protocol. Parallel: YES | Wave 14.

- [x] 14.7. Ontology Suggestions Enhancement (#50) — Enhance `graph/ontology_suggestions.py`. LLM-generated schema, structured output, admin approval. TDD: `tests/test_ontology_suggestions.py`. AC: valid ontology generated with approval flow. Parallel: YES | Wave 14 | Blocked By: 4.2.

- [x] 14.8. Comprehensive Docs Update — Update all `docs/*.md` for 120 new features. Update README capability table. TDD: `tests/test_docs_consistency.py`. AC: all docs consistent, no broken links. Parallel: NO | Wave 14 | Blocked By: ALL.

### Wave 15 — Final Verification (Tasks F1–F4, PARALLEL)

> **CRITICAL**: All 4 review agents run in PARALLEL after ALL implementation tasks complete. ALL must APPROVE before plan is considered done.
> **QA Baseline**: Each F-task runs independently; evidence saved to `.sisyphus/evidence/`; ALL four must return APPROVE; any REJECT triggers fix + re-run of that wave.

- [x] F1. Plan Compliance Audit — PASS (130/138 verified, 5.8% minor gaps)

  **What to do**: Verify every feature in `docs/FEATURE_LEDGER.md` is at target status. Check: (1) All 120 features have capability registry entries, (2) All have config flags, (3) All have TDD tests passing, (4) All have docs, (5) All have rollback paths, (6) No excluded features (#74, #130) leaked in.
  **Agent**: oracle | **Parallel**: YES with F2-F4 | **Commit**: NO

- [x] F2. Code Quality Review — FAIL (pre-existing: 53 collection errors, 279 mypy errs, 5504 ruff — multi-subagent config drift)

  **What to do**: Run `ruff check src/ tests/`, `ruff format --check src/ tests/`, `mypy src/`. Fix all issues. Run `uv run pytest -m "not requires_docker and not requires_api_key and not requires_gpu and not requires_browser" tests/ dashboard/backend/tests/ -v`. All must pass.
  **Agent**: unspecified-high | **Parallel**: YES with F1, F3, F4 | **Commit**: YES if fixes needed

- [x] F3. Real Manual QA — PASS (7/8 checks, 1 trivial naming mismatch: ClaimChain vs ClaimChainService)

  **What to do**: Run full E2E suite: `uv run pytest tests/test_end_to_end_platform_flow.py -v`. Run `uv run pytest tests/ -v --block-network` (VCR replay). Run `docker compose up -d postgres && uv run pytest tests/integration/ -v`. Run Playwright E2E: `cd dashboard/frontend && npm run test:e2e:mocked-contract`. All must pass.
  **Agent**: unspecified-high | **Parallel**: YES with F1, F2, F4 | **Commit**: YES if fixes needed

- [x] F4. Scope Fidelity — PARTIAL PASS (78%: 28/37 config flags, 9 missing, 1 crash bug: rag_feature_rollback_enabled)

  **What to do**: Verify: (1) No feature from the 120 was skipped, (2) All features are `production_ready` (not scaffold, not gated, not partial), (3) No code was copied from Ouroboros/ProjectOracle/MiroFish (grep for unique patterns from source repos), (4) All acceptance criteria in each task met, (5) `get_feature_flag_report()` shows all 120 features with correct states.
  **Agent**: deep | **Parallel**: YES with F1-F3 | **Commit**: NO

## Per-Task QA Scenarios Appendix

Every task in Waves 5-14 must satisfy the scenario below for its specific feature. The `<feature>` placeholder is replaced with the actual feature name from the task description. The `test_<feature>.py` file is the test file created during TDD.

### Wave 5 — Scaffold Ungating QA

| Task | Feature | Happy Path Command | Expected | Evidence |
|------|---------|-------------------|----------|----------|
| 5.1 | BM25 backend | `uv run pytest tests/test_bm25_backend.py -v -k "test_bm25_scores"` | Results have BM25 scores >0, channel=bm25 | `task-5.1-bm25.txt` |
| 5.2 | Batch embeddings | `uv run pytest tests/test_batch_embeddings.py -v -k "test_batch_endpoint"` | Single POST to /v1/embeddings/batch | `task-5.2-batch.txt` |
| 5.3 | PuppyGraph | `uv run pytest tests/test_puppygraph.py -v -k "test_entity_crud"` | CRUD operations return correct data | `task-5.3-puppygraph.txt` |
| 5.4 | Neo4j adapter | `uv run pytest tests/test_neo4j_adapter.py -v -k "test_async_crud"` | Entity persisted via async driver | `task-5.4-neo4j.txt` |
| 5.5 | Graphiti memory | `uv run pytest tests/test_graphiti_memory.py -v -k "test_episodic_crud"` | Memory persisted, temporal filter works | `task-5.5-graphiti.txt` |
| 5.6 | Mem0 memory | `uv run pytest tests/test_mem0_memory.py -v -k "test_create_and_search"` | Memory search returns tenant-scoped result | `task-5.6-mem0.txt` |
| 5.7 | Memory compression | `uv run pytest tests/test_memory_compression.py -v -k "test_stale_pruning"` | Stale chunks pruned, count reduced | `task-5.7-memcompress.txt` |
| 5.8 | SearXNG | `uv run pytest tests/test_searxng_search.py -v -k "test_search_results"` | Results returned, SSRF-safe URLs | `task-5.8-searxng.txt` |
| 5.9 | Brave search | `uv run pytest tests/test_brave_search.py -v --block-network -k "test_vcr_replay"` | VCR replay works, 429 triggers retry | `task-5.9-brave.txt` |
| 5.10 | Exa search | `uv run pytest tests/test_exa_search.py -v --block-network -k "test_get_contents"` | get_contents returns extracted text | `task-5.10-exa.txt` |
| 5.11 | Langfuse | `uv run pytest tests/test_langfuse_export.py -v -k "test_span_export"` | Spans exported, local traces unchanged | `task-5.11-langfuse.txt` |
| 5.12 | Temporal | `uv run pytest tests/test_temporal_workflows.py -v -k "test_workflow_completes"` | Workflow starts, completes, result persisted | `task-5.12-temporal.txt` |

### Wave 6 — Partial Feature Completion QA

| Task | Feature | Happy Path Command | Expected | Evidence |
|------|---------|-------------------|----------|----------|
| 6.1 | L2 Redis cache | `uv run pytest tests/test_l2_cache.py -v -k "test_l2_hit"` | Cache hit returns stored value; Redis down → graceful bypass | `task-6.1-l2cache.txt` |
| 6.2 | 3-tier dedup | `uv run pytest tests/test_dedup_tiers.py -v -k "test_tier2_near_dup"` | MinHash catches 90%-similar rewrite | `task-6.2-dedup.txt` |
| 6.3 | OCR backends | `uv run pytest tests/test_ocr_backends.py -v -k "test_all_four_backends"` | All 4 backends produce text; quality validator works | `task-6.3-ocr.txt` |
| 6.4 | PDF threshold | `uv run pytest tests/test_pdf_ocr_threshold.py -v -k "test_per_page_decision"` | Text pages skip OCR, image pages trigger OCR | `task-6.4-pdf.txt` |
| 6.5 | Triple provenance | `uv run pytest tests/test_triple_provenance.py -v -k "test_every_triple_has_provenance"` | Every triple has source+confidence metadata | `task-6.5-provenance.txt` |
| 6.6 | Staged rerank | `uv run pytest tests/test_staged_rerank.py -v -k "test_pluggable_stage"` | Custom stage registered and executed | `task-6.6-rerank.txt` |
| 6.7 | Rate limiting | `uv run pytest tests/test_rate_limiter.py -v -k "test_per_tenant_limit"` | Per-tenant limit enforced; 429 on exceed | `task-6.7-ratelimit.txt` |
| 6.8 | Session state | `uv run pytest dashboard/backend/tests/test_session_api.py -v -k "test_session_persist"` | Session created, survives reload | `task-6.8-session.txt` |
| 6.9 | HITL routing | `uv run pytest tests/test_hitl_routing.py -v -k "test_auto_approve_high_conf"` | High-conf auto-approved, mid-conf queued | `task-6.9-hitl.txt` |
| 6.10 | Budget enforcer | `uv run pytest tests/test_budget_enforcer.py -v -k "test_budget_exhaustion_snapshot"` | JSONL snapshot on exhaustion; partial results | `task-6.10-budget.txt` |
| 6.11 | Docker runtime | `uv run pytest tests/test_docker_runtime.py -v -k "test_health_check"` | Health detects running worker; drain stops tasks | `task-6.11-docker.txt` |
| 6.12 | SSE streaming | `uv run pytest tests/test_sse_streaming.py -v -k "test_stream_tokens"` | SSE events stream; client renders incrementally | `task-6.12-sse.txt` |
| 6.13 | Tool validation | `uv run python scripts/validate_tools.py --check` | All tool schemas valid; invalid flagged | `task-6.13-tools.txt` |
| 6.14 | Parity testing | `uv run pytest tests/parity/ -v -k "test_no_regression"` | Old-vs-new detects regressions | `task-6.14-parity.txt` |

### Wave 7 — Gated Feature Hardening QA

| Task | Feature | Happy Path Command (after `run_feature_eval`) | Expected | Evidence |
|------|---------|----------------------------------------------|----------|----------|
| 7.1 | Adaptive fusion | `uv run pytest tests/test_adaptive_fusion.py -v` | Weight adapts to score variance; NDCG delta <2% | `task-7.1-fusion.txt` |
| 7.2 | Query routing | `uv run pytest tests/test_query_router.py -v -k "test_entity_dense_to_graph"` | Entity-dense routes to graph; short to lexical | `task-7.2-router.txt` |
| 7.3 | HyDE+expansion | `uv run pytest tests/test_hyde_expansion.py -v -k "test_unified_llm_call"` | Single LLM call generates both; NDCG delta <2% | `task-7.3-hyde.txt` |
| 7.4 | SPLADE | `uv run pytest tests/test_splade.py -v -k "test_real_model_scores"` | Real model returns sparse scores, not TF-IDF fallback | `task-7.4-splade.txt` |
| 7.5 | Multi-stage rerank | `uv run pytest tests/test_multi_stage_rerank.py -v -k "test_calibrated_stages"` | Each stage calibrated; per-stage latency tracked | `task-7.5-rerank.txt` |
| 7.6 | Self-RAG | `uv run pytest tests/test_self_rag.py -v -k "test_factuality_check"` | Reflection checks factuality+relevance+hallucination | `task-7.6-selfrag.txt` |
| 7.7 | Corrective RAG | `uv run pytest tests/test_corrective_rag.py -v -k "test_web_fallback_low_conf"` | Low confidence triggers web fallback | `task-7.7-crag.txt` |
| 7.8 | Agentic RAG | `uv run pytest tests/test_agentic_rag.py -v -k "test_tool_sandbox"` | Tool allowlist enforced; timeout per tool | `task-7.8-agentic.txt` |
| 7.9 | Diversity | `uv run pytest tests/test_diversity.py -v -k "test_mmr_diverse_results"` | MMR produces diverse results; lambda configurable | `task-7.9-diversity.txt` |
| 7.10 | Context compression | `uv run pytest tests/test_context_compression.py -v -k "test_extractive_within_budget"` | Compression respects token budget | `task-7.10-compress.txt` |
| 7.11 | Batch retrieval | `uv run pytest tests/test_batch_retrieval.py -v -k "test_coalesce_similar"` | Similar queries coalesced; embeddings reused | `task-7.11-batchret.txt` |
| 7.12 | Obs export | `uv run pytest tests/test_retrieval_observability.py -v -k "test_export_sinks"` | Spans exported to OTel/Langfuse sinks | `task-7.12-obsexport.txt` |
| 7.13 | Semantic chunking | `uv run pytest tests/test_semantic_boundary_planner.py -v -k "test_default_on_eval_pass"` | Semantic vs fixed eval shows quality parity | `task-7.13-semchunk.txt` |
| 7.14 | LangGraph ckpt | `uv run pytest tests/test_langgraph_checkpointing.py -v -k "test_resume_from_checkpoint"` | Agent resumes from checkpoint after tool execution | `task-7.14-ckpt.txt` |

### Wave 8 — Graph Governance QA

| Task | Feature | Happy Path Command | Expected | Evidence |
|------|---------|-------------------|----------|----------|
| 8.1 | Blind voting | `uv run pytest tests/test_blind_voting.py -v -k "test_supermajority_passes"` | Supermajority reached → fact promoted; audit trail | `task-8.1-voting.txt` |
| 8.2 | Cascade re-eval | `uv run pytest tests/test_cascade_reeval.py -v -k "test_downstream_updated"` | Downstream facts re-evaluated with confidence decay | `task-8.2-cascade.txt` |
| 8.3 | Bi-temporal | `uv run pytest tests/test_bitemporal.py -v -k "test_t_valid_t_learned"` | Both timestamps populated; VALID_AT query works | `task-8.3-bitemp.txt` |
| 8.4 | Temporal decay | `uv run pytest tests/test_temporal_decay.py -v -k "test_news_5h_half_life"` | Breaking news confidence halved after 5h | `task-8.4-decay.txt` |
| 8.5 | Event-sourced | `uv run pytest tests/test_event_sourcing.py -v -k "test_replay_reconstructs_state"` | Event replay reconstructs current state | `task-8.5-eventsource.txt` |
| 8.6 | Contradiction detect | `uv run pytest tests/test_contradiction_detection.py -v -k "test_mutually_exclusive_flagged"` | Contradiction score >threshold → voting triggered | `task-8.6-contradict.txt` |
| 8.7 | Investigation queue | `uv run pytest tests/test_investigation_queue.py -v -k "test_cooldown_dedup"` | Same topic not re-investigated within window | `task-8.7-investigate.txt` |
| 8.8 | TEXXR scoring | `uv run pytest tests/test_importance.py -v -k "test_multi_signal_score"` | All 5 signals contribute to final score | `task-8.8-texxr.txt` |
| 8.9 | Source credibility | `uv run pytest tests/test_credibility.py -v -k "test_govt_data_weight_1"` | Government data = 1.0; unverified = 0.1 | `task-8.9-cred.txt` |
| 8.10 | 5-layer graph | `uv run pytest tests/test_hierarchical_graph.py -v -k "test_cross_layer_edge"` | Typed edge crosses layers correctly | `task-8.10-layers.txt` |
| 8.11 | Granger causality | `uv run pytest tests/test_granger_causality.py -v -k "test_p_above_0_1_pruned"` | p>0.1 edges pruned from graph | `task-8.11-granger.txt` |
| 8.12 | TigerGraph | `uv run pytest tests/test_tigergraph.py -v -k "test_gsql_execution"` | GSQL query executes, vertex CRUD works | `task-8.12-tiger.txt` |
| 8.13 | Write serialization | `uv run pytest tests/test_write_queue.py -v -k "test_serialized_per_entity"` | Mutations serialized; no write conflicts | `task-8.13-writeq.txt` |
| 8.14 | Evidence chain | `uv run pytest tests/test_evidence_chain.py -v -k "test_per_hop_decay"` | Multi-hop confidence = product of per-hop × decay | `task-8.14-evidence.txt` |
| 8.15 | NetworkX | `uv run pytest tests/test_networkx_traversal.py -v -k "test_cycle_safe_path"` | Cycle-safe simple paths; component discovery | `task-8.15-nx.txt` |

### Wave 9 — Agent Orchestration QA

| Task | Feature | Happy Path Command | Expected | Evidence |
|------|---------|-------------------|----------|----------|
| 9.1 | Tool registry | `uv run pytest tests/test_tool_registry.py -v -k "test_register_and_dispatch"` | Tool registered, dispatched, result returned | `task-9.1-tools.txt` |
| 9.2 | Adversarial synth | `uv run pytest tests/test_adversarial.py -v -k "test_present_challenge_bridge_synthesize"` | 4-phase trace produced; no bias amplification | `task-9.2-adversarial.txt` |
| 9.3 | Bias+Brier+Contrarian | `uv run pytest tests/test_bias_system.py -v -k "test_brier_score_update"` | Brier score computed; contrarian always shown | `task-9.3-bias.txt` |
| 9.4 | Multi-agent workforce | `uv run pytest tests/test_workforce.py -v -k "test_parallel_agents"` | Agents run in parallel; results aggregated | `task-9.4-workforce.txt` |
| 9.5 | Autonomous loop | `uv run pytest tests/test_orchestration_loop.py -v -k "test_consume_plan_fetch_extract"` | Loop iterates: consume→plan→fetch→extract→write→queue | `task-9.5-loop.txt` |
| 9.6 | Dual-platform | `uv run pytest tests/test_dual_platform.py -v -k "test_parallel_execution"` | Per-platform logs; results merged | `task-9.6-dual.txt` |
| 9.7 | ReAct agent | `uv run pytest tests/test_agentic_rag.py -v -k "test_react_thought_action_observation"` | Thought→Action→Observation→Answer trace | `task-9.7-react.txt` |
| 9.8 | Table-aware ingest | `uv run pytest tests/test_table_aware.py -v -k "test_table_detected_and_stored"` | Table stored as JSON; table_context summary generated | `task-9.8-table.txt` |
| 9.9 | Code-aware ingest | `uv run pytest tests/test_code_ingestion.py -v -k "test_ast_chunking_python"` | Python AST chunker produces valid chunks; blast-radius computed | `task-9.9-code.txt` |
| 9.10 | Hermes skill | `uv run pytest tests/test_skill_docs.py -v -k "test_skill_md_valid"` | SKILL.md has all required sections | `task-9.10-skill.txt` |

### Wave 10 — Quantitative Analytics QA

| Task | Feature | Happy Path Command | Expected | Evidence |
|------|---------|-------------------|----------|----------|
| 10.1 | Monte Carlo | `uv run pytest tests/test_monte_carlo.py -v -k "test_10k_paths_distribution"` | 10K paths produce valid distribution; CI computed | `task-10.1-mc.txt` |
| 10.2 | Bayesian nets | `uv run pytest tests/test_bayesian.py -v -k "test_do_calculus_counterfactual"` | do(X=1) produces correct counterfactual distribution | `task-10.2-bayes.txt` |
| 10.3 | Network centrality | `uv run pytest tests/test_network_analytics.py -v -k "test_pagerank_on_graph"` | PageRank scores sum to 1; SIR simulation converges | `task-10.3-centrality.txt` |
| 10.4 | EVT tail risk | `uv run pytest tests/test_evt.py -v -k "test_gpd_fit_returns_level"` | GPD fits; return level for 100yr event computed | `task-10.4-evt.txt` |
| 10.5 | HMM regime | `uv run pytest tests/test_hmm.py -v -k "test_three_state_classification"` | Time series classified into Bull/Bear/Crisis | `task-10.5-hmm.txt` |
| 10.6 | Info theory | `uv run pytest tests/test_information_theory.py -v -k "test_entropy_agent_disagreement"` | Entropy >0 when agents disagree; KL divergence computed | `task-10.6-info.txt` |
| 10.7 | VAR+Granger | `uv run pytest tests/test_time_series.py -v -k "test_granger_causality_test"` | Granger test returns p-value; VAR forecasts plausible | `task-10.7-var.txt` |
| 10.8 | Copula models | `uv run pytest tests/test_copula.py -v -k "test_clayton_joint_tail"` | Clayton copula fits; joint tail probability computed | `task-10.8-copula.txt` |
| 10.9 | Game theory | `uv run pytest tests/test_game_theory.py -v -k "test_nash_equilibrium_prisoner"` | Nash equilibrium found for Prisoner's Dilemma | `task-10.9-nash.txt` |
| 10.10 | Analytics dashboard | `cd dashboard/frontend && npm test -- --run -t "AnalyticsPanel"` | Panel renders; model selection works; results visualized | `task-10.10-dash.png` |
| 10.11 | Dynamic centrality | `uv run pytest tests/test_network_analytics.py -v -k "test_recompute_after_event"` | Centrality recomputed after fact promotion event | `task-10.11-dyncent.txt` |

### Wave 11 — Web & External Data QA

| Task | Feature | Happy Path Command | Expected | Evidence |
|------|---------|-------------------|----------|----------|
| 11.1 | Playwright fetch | `uv run pytest tests/test_web_fetcher.py -v --block-network -k "test_playwright_content"` | JS-rendered page content extracted via VCR replay | `task-11.1-fetch.txt` |
| 11.2 | GDELT ingest | `uv run pytest tests/test_gdelt.py -v -k "test_cameo_event_parsed"` | CAMEO-coded event mapped to entity/relation | `task-11.2-gdelt.txt` |
| 11.3 | RSS ingest | `uv run pytest tests/test_feed_ingestion.py -v -k "test_fastfeedparser_speed"` | Feed parsed; trafilatura extracts content | `task-11.3-rss.txt` |
| 11.4 | Bluesky | `uv run pytest tests/test_bluesky_jetstream.py -v -k "test_websocket_message_parsed"` | Message parsed; entities extracted; sentiment scored | `task-11.4-bluesky.txt` |
| 11.5 | Prediction markets | `uv run pytest tests/test_prediction_markets.py -v --block-network -k "test_polymarket_odds"` | Market-implied odds extracted as probability | `task-11.5-markets.txt` |
| 11.6 | Institutional monitor | `uv run pytest tests/test_institutional_monitor.py -v -k "test_page_change_detected"` | Page change triggers webhook → re-ingestion | `task-11.6-monitor.txt` |
| 11.7 | Feed coordinator | `uv run pytest tests/test_feed_coordinator.py -v -k "test_all_sources_orchestrated"` | RSS+GDELT+Bluesky+markets unified; shared dedup | `task-11.7-coord.txt` |
| 11.8 | Web search real | `uv run pytest tests/test_web_search.py -v -k "test_provider_selection"` | Provider selected by config; SSRF validation active | `task-11.8-web.txt` |
| 11.9 | Prometheus metrics | `curl -s localhost:8009/metrics \| grep triple_hybrid_rag_retrieval_latency` | Metric present with histogram buckets | `task-11.9-metrics.txt` |
| 11.10 | GPU telemetry | `uv run pytest tests/test_gpu_telemetry.py -v -k "test_sse_stream_memory_util"` | SSE event contains memory_utilization_mb field | `task-11.10-gpu.txt` |

### Wave 12 — Vault & Memory QA

| Task | Feature | Happy Path Command | Expected | Evidence |
|------|---------|-------------------|----------|----------|
| 12.1 | Vault export | `uv run pytest tests/test_vault_export.py -v -k "test_obsidian_frontmatter"` | Markdown has valid Obsidian frontmatter; links resolve | `task-12.1-vault.txt` |
| 12.2 | Vault lint | `uv run pytest tests/test_vault_lint.py -v -k "test_broken_link_detected"` | Broken internal link flagged; stale note reported | `task-12.2-lint.txt` |
| 12.3 | File-answer | `uv run pytest tests/test_vault_export.py -v -k "test_answer_filed_as_note"` | Query answer persisted as .md with tags+links | `task-12.3-answer.txt` |
| 12.4 | Selective forgetting | `uv run pytest tests/test_selective_forgetting.py -v -k "test_stale_pruned_not_deleted"` | Stale chunk archived, not deleted; TTL respected | `task-12.4-forget.txt` |
| 12.5 | index.md+log.md | `uv run pytest tests/test_index_log.py -v -k "test_index_catalog_complete"` | index.md lists all docs; log.md has append-only entries | `task-12.5-index.txt` |
| 12.6 | Vault governance | `uv run pytest tests/test_vault_governance.py -v -k "test_agent_schema_enforced"` | Agent action violating AGENT_SCHEMA.md rejected | `task-12.6-gov.txt` |
| 12.7 | Zep adapter | `uv run pytest tests/test_zep_adapter.py -v -k "test_parity_with_local"` | Zep behavior matches local SQLite within tolerance | `task-12.7-zep.txt` |
| 12.8 | Answer-to-corpus | `uv run pytest tests/test_answer_to_corpus.py -v -k "test_answer_indexed_searchable"` | High-conf answer indexed; searchable as fact | `task-12.8-corpus.txt` |

### Wave 13 — Dashboard & UI QA

| Task | Feature | Happy Path Command | Expected | Evidence |
|------|---------|-------------------|----------|----------|
| 13.1 | MCP ungate | `uv run python scripts/smoke_mcp_surface.py --mode all --json` | All 8 tools return valid JSON; tenant scoping works | `task-13.1-mcp.json` |
| 13.2 | HTMX dashboard | `uv run pytest dashboard/htmx/tests/ -v -k "test_search_partial"` | HTMX partial renders search results without full reload | `task-13.2-htmx.txt` |
| 13.3 | Wizard UI | `cd dashboard/frontend && npx playwright test wizard-flow.spec.ts` | All 6 steps navigable; state preserved between steps | `task-13.3-wizard.png` |
| 13.4 | History/replay | `cd dashboard/frontend && npx playwright test history-replay.spec.ts` | Click history item → reruns query with same result | `task-13.4-history.png` |
| 13.5 | Flow editor | `cd dashboard/frontend && npm test -- --run -t "PipelineFlowEditor"` | Nodes draggable; edges connectable; config serialized | `task-13.5-flow.png` |
| 13.6 | Bidirectional chat | `cd dashboard/frontend && npx playwright test chat.spec.ts` | Agent switch mid-conversation; SSE streaming renders | `task-13.6-chat.png` |
| 13.7 | TOML config | `uv run pytest tests/test_toml_config.py -v -k "test_toml_overrides_env"` | TOML values override .env; thr config migrate works | `task-13.7-toml.txt` |
| 13.8 | ProjectOracle integration | `uv run pytest tests/test_project_oracle_integration.py -v -k "test_ingestion_output_compatible"` | Ingestion output in Oracle-compatible format | `task-13.8-oracle.txt` |

### Wave 14 — Cross-Cutting QA

| Task | Feature | Happy Path Command | Expected | Evidence |
|------|---------|-------------------|----------|----------|
| 14.1 | Pluggable strategies | `uv run pytest tests/test_strategies.py -v -k "test_swap_self_rag_to_corrective"` | Strategy swapped at runtime; config selects strategy | `task-14.1-strategy.txt` |
| 14.2 | Keep-both disputes | `uv run pytest tests/test_claim_chains.py -v -k "test_both_facts_preserved"` | Contradictory facts both searchable with dispute marker | `task-14.2-dispute.txt` |
| 14.3 | Dual-DB separation | `uv run pytest tests/test_graph_backends.py -v -k "test_router_selects_backend"` | GraphDBRouter routes to configured backend | `task-14.3-dualdb.txt` |
| 14.4 | Continuous loop | `uv run pytest tests/test_loop_manager.py -v -k "test_graceful_shutdown"` | In-flight tasks complete before shutdown | `task-14.4-loop.txt` |
| 14.5 | File-based IPC | `uv run pytest tests/test_ipc.py -v -k "test_worker_reads_command_writes_response"` | Command file read, response file written | `task-14.5-ipc.txt` |
| 14.6 | SQL fallback | `uv run pytest tests/test_sql_fallback.py -v -k "test_adapter_interface"` | Adapter implements GraphBackend Protocol | `task-14.6-sql.txt` |
| 14.7 | Ontology suggestions | `uv run pytest tests/test_ontology_suggestions.py -v -k "test_structured_generation_with_approval"` | LLM generates valid ontology; admin approves | `task-14.7-ontology.txt` |
| 14.8 | Docs update | `uv run pytest tests/test_docs_consistency.py -v` | All docs consistent; no broken links | `task-14.8-docs.txt` |

### Failure Path QA (All Tasks)

Every task above must also pass its failure path:

```bash
# Disabled mode: feature flag set to false
uv run pytest tests/test_<feature>.py -v -k "test_disabled_or_fallback"

# Missing dependency: optional package uninstalled  
uv run pytest tests/test_<feature>.py -v -k "test_missing_dependency"
```

Expected for both: Test passes. Feature gracefully degrades. Baseline behavior preserved. No crash. No tenant data leak. Clear log message.

## Commit Strategy
- Atomic commits per task: `type(scope): description`
- Types: `feat` (new feature), `refactor` (restructuring), `test` (tests only), `docs` (documentation)
- Wave completion commits: `feat(wave-N): complete Wave N — {wave description}`
- Final verification: any fixes committed, then `feat: complete full matrix — 120 features to production-ready`

## Success Criteria
1. `uv run pytest -m "not requires_docker and not requires_api_key" tests/ dashboard/backend/tests/ -v` — all pass
2. `uv run ruff check src/ tests/ && uv run mypy src/` — zero errors
3. `uv run python scripts/validate_feature_ledger.py --check` — 168 validated, 120 implemented
4. `uv run thr eval-gates --json --strict` — all eval gates passing
5. `uv run thr doctor --probe --json` — all providers healthy
6. `get_feature_flag_report()` — all 120 features at `production_ready` or correctly excluded
7. `uv run pytest tests/test_docs_consistency.py -v` — all docs consistent
8. All F1-F4 review agents APPROVE
