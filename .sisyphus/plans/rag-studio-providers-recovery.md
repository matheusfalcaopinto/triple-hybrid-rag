# RAG Studio + Claims/Evidence + Providers — Recovery Plan

## TL;DR

> **Summary**: Recover the RAG Studio, Claims/Evidence, and Provider Management dashboard pages after `full-matrix-completion.md` (Plan #5) stubbed backend endpoints. Start from `web-server-real-implementation.md` (Plan #2) architectural baseline, integrate 21 validated fixes from Plans #3–#5, skip 11 broken stubs. Three-layer approach: fix foundation (config + schema) → implement ~12 endpoints → verify frontend integration.
>
> **Deliverables**:
> - 5 missing config fields added to `RAGConfig` (fixes runtime crashes)
> - ~7 missing database tables added to `database/schema.sql`
> - `provider_secrets.py` import crash fixed
> - `/api/provenance/claims/{id}/evidence` and `/api/provenance/claim-chains` un-stubbed with real PostgreSQL queries
> - `/v1/llm-profiles` CRUD (7 routes) implemented
> - `/v1/query/stream` SSE endpoint implemented
> - `/v1/feedback` endpoint implemented
> - Entity extraction, score propagation, review queue, and query semantics fixes from Plan #3 integrated
> - Prometheus metrics and 3 bug fixes from Plan #5 kept
> - Provider preset catalog, readiness logic, and encrypted secrets from Plan #4 integrated
> - All 3 frontend pages verified as functional
>
> **Effort**: Large
> **Parallel Execution**: YES — 3 waves + final verification
> **Critical Path**: Wave 1 (config + schema) → Wave 2 (endpoints, max parallel) → Wave 3 (integration + frontend) → Final Verification

---

## Context

### Original Request
After completing `full-matrix-completion.md` (Plan #5, May 14–17), the RAG Studio, Claims/Evidence, and Provider Management dashboard pages became degraded. The Plan #5 executor created beautiful frontend components (RagStudio.tsx 293 lines, ClaimEvidencePage.tsx 793 lines, ProvidersPage.tsx 789 lines) but stubbed their backend endpoints with hardcoded empty returns. Six CRUD routes for LLM provider profiles were never implemented. The SSE streaming endpoint was claimed as committed but never added. Evidence and chain detail endpoints return `{"evidence":[],"citations":[]}` and `{"chains":[]}`. The user wants to restart from `web-server-real-implementation.md` (Plan #2, Apr 30) as the architectural baseline, integrating only validated fixes from Plans #3–#5 while skipping all broken stubs.

### What We Found (Metis-Verified)

| Claim | Reality | Delta |
|-------|---------|-------|
| "7 endpoints are stubs" | 3 stubs in `main.py` (lines 2102–2109, 2117–2126) | Overcounted |
| "6 endpoints missing" | ~30 missing (but only ~12 needed for 3 pages) | Undercounted |
| "21 valid fixes" | Partially verified — boulder.json contradicts code | Needs re-audit |
| `provider_secrets.py` intact | Exists but crashes on import (`provider_secret_key` missing from config) | Must-fix |
| "Frontend components well-built" | Confirmed — but may crash with empty stub responses | Need verify |
| 18 DB tables missing | Only ~7 needed for the 3 pages | Scope lock |
| 5 config fields missing | provider_secret_key + local_vrag_api_base + local_vrag_llm_model + local_vrag_timeout + rag_llm_provider | All needed |

### Integration Strategy

```
Baseline: Plan #2 (web-server-real-implementation) architectural design
   + Plan #3 fixes: entity extraction, score propagation, claims hydration (7 fixes)
   + Plan #4 artifacts: provider_secrets.py, contract tests, ProvidersPage.tsx, AnthropicLLMProvider (6 items)
   + Plan #5 valid items: Prometheus metrics, 3 bug fixes, RagStudio.tsx, ClaimEvidencePage.tsx (8 items)
   − Plan #5 stubs: SSE endpoint, evidence detail, claim chains, profiles CRUD (discarded)
```

### Metis Review (gaps addressed)
- Added 3-layer dependency order: config+schema → endpoints → integration
- Added scope lock on ~12 endpoints (not 30) and ~7 tables (not 18)
- Added guardrails: config MUST be fixed before endpoints, schema MUST be added before backend queries
- Added migration strategy decision point (recreate vs. CREATE IF NOT EXISTS)
- Added provider_secrets.py import crash as critical blocker
- Added boulder.json accuracy disclaimer
- Added empty-state frontend verification requirement
- Added test_config_migration.py broken import check
- All edge cases from Metis review incorporated (EC1–EC8)

---

## Work Objectives

### Core Objective
Restore full functionality to the RAG Studio, Claims/Evidence, and Provider Management dashboard pages by fixing the config+foundation layer, implementing real backend endpoints to replace stubs, and verifying frontend integration — using Plan #2 as architectural baseline with validated fixes from Plans #3–#5.

### Concrete Deliverables
1. **5 config fields** added to `RAGConfig`: `provider_secret_key`, `rag_llm_provider`, `local_vrag_api_base`, `local_vrag_llm_model`, `local_vrag_timeout`
2. **~7 database tables** in `database/schema.sql`: `rag_llm_provider_profiles`, `rag_evidence_links`, `rag_claims`, `rag_claim_chains`, `rag_claim_links`, `rag_answer_citations`, `rag_audit_events`
3. **provider_secrets.py** import path fixed (no crash on `settings.provider_secret_key`)
4. **12 backend endpoints** real-implemented:
   - `/api/provenance/claims/{id}/evidence` — real asyncpg query replacing `{"evidence":[],"citations":[]}`
   - `/api/provenance/claim-chains` — real asyncpg query replacing `{"chains":[]}`
   - `/v1/llm-profiles` GET — catalog + profile list with real DB query
   - `/v1/llm-profiles` POST — create profile with encrypted secret
   - `/v1/llm-profiles/{id}` GET — single profile (redacted)
   - `/v1/llm-profiles/{id}` PATCH — update with secret preservation
   - `/v1/llm-profiles/{id}` DELETE — soft delete
   - `/v1/llm-profiles/{id}/readiness` POST — readiness check with endpoint safety
   - `/v1/llm-profiles/{id}/activate` POST — transactional activate
   - `/v1/query/stream` GET — SSE streaming endpoint
   - `/v1/feedback` POST — answer/citation/entity feedback
5. **Plan #3 fixes** integrated: entity extraction orchestration, review queue normalization, claims list endpoint, score propagation, query semantics
6. **Plan #4 artifacts** integrated: Fernet encryption, contract tests, preset catalog, AnthropicLLMProvider
7. **Plan #5 valid items** kept: Prometheus metrics, 3 bug fixes (normalize_local_vrag_api_base, reset_embedder, image_ingestion_mode typo)
8. **3 frontend pages** verified functional with real backend data

### Definition of Done
- [ ] `uv run python -c "from triple_hybrid_rag.provider_secrets import secret_key_available; print(secret_key_available())"` prints `True` or `False` without AttributeError
- [ ] `uv run python -c "from triple_hybrid_rag.config import RAGConfig; c = RAGConfig(); assert hasattr(c, 'provider_secret_key')"` passes
- [ ] `uv run pytest dashboard/backend/tests/test_llm_provider_profiles_api.py -v` — 18+ of 20 tests pass (exclude readiness-live-network if no live provider)
- [ ] `uv run pytest dashboard/backend/tests/test_claim_provenance_api.py -v` passes
- [ ] `uv run pytest tests/test_claim_chains.py tests/test_evidence_chain.py -v` passes
- [ ] `uv run pytest tests/test_prometheus_metrics.py -v` passes
- [ ] `/api/provenance/claims/{id}/evidence` returns non-empty evidence when DB has linked data
- [ ] `/api/provenance/claim-chains` returns non-empty chains when DB has linked claims
- [ ] `/v1/llm-profiles` POST → GET returns created profile with `has_api_key: true`, no raw key in response
- [ ] `uv run pytest tests/test_sse_streaming.py -v` passes (SSE endpoint exists and streams events)
- [ ] `cd dashboard/frontend && npm run build` passes
- [ ] All 3 pages render without console errors when pointed at real backend

### Must Have
- Config fields fixed BEFORE any endpoint implementation
- Schema tables added BEFORE backend queries to those tables
- provider_secrets.py import path working (no AttributeError)
- Frontend empty states graceful (not crashing) even before endpoints are fully implemented
- Backward compatibility: existing endpoints continue to work
- Tenant isolation on all new endpoints (`X-Tenant-ID` header enforced)
- Write-only secrets: no raw API key in GET responses, logs, or traces

### Must NOT Have (Guardrails)
- Do NOT implement endpoints for analytics engines, wiki export, obsidian, or admin models (scope lock per Metis SC1)
- Do NOT implement Qdrant, Weaviate, Neo4j, Graphiti, Mem0, Brave, Exa, Temporal, or Langfuse providers (SC2)
- Do NOT add tables for code intelligence, eval gates, temporal memory, workflow jobs, or document receipts (SC3)
- Do NOT redesign or rewrite any frontend component (SC4)
- Do NOT implement advanced analytics / HTMX / HistoryPanel / GPUTelemetry features (SC5)
- Do NOT trust boulder.json completion claims without code verification (G5)
- Do NOT implement endpoints that query tables which don't exist (G2)
- Do NOT bypass tenant isolation on any new endpoint (EC3)

---

## Verification Strategy

> **ZERO HUMAN INTERVENTION** — all verification is agent-executed.

### Test Decision
- **Infrastructure exists**: YES (pytest + pytest-asyncio, Vitest, Playwright)
- **Automated tests**: Tests-after (leverage existing contract tests from Plans #3/#4; add focused tests for new endpoints)
- **Framework**: pytest + pytest-asyncio for backend, Vitest for frontend, Playwright for browser QA

### QA Policy
Every task MUST include agent-executed QA scenarios. Evidence saved to `.sisyphus/evidence/task-{N}-{slug}.{ext}`.
- **Backend**: Bash (curl) — send requests, assert status + response fields
- **Frontend**: Playwright — navigate, interact, assert DOM, screenshot

---

## Execution Strategy

### Three-Layer Approach (Metis Recommendation)

```
Layer 1 — Fix Foundation (Wave 1)
  Task 1: Add 5 missing config fields to RAGConfig
  Task 2: Add ~7 database tables + migration strategy
  Task 3: Fix provider_secrets.py import crash
  Task 4: Fix test_config_migration.py broken imports (unblock pytest)
  Task 5: Verify existing endpoints still work (regression baseline)

Layer 2 — Implement Endpoints (Wave 2, MAX PARALLEL)
  Task 6:  Un-stub /api/provenance/claims/{id}/evidence (real asyncpg query)
  Task 7:  Un-stub /api/provenance/claim-chains (real asyncpg query)
  Task 8:  Implement /v1/llm-profiles CRUD + readiness + activate (7 routes)
  Task 9:  Implement /v1/query/stream SSE endpoint
  Task 10: Implement /v1/feedback POST endpoint
  Task 11: Integrate Plan #3 entity extraction + review queue fixes
  Task 12: Integrate Plan #3 score propagation + query semantics fixes
  Task 13: Integrate Plan #4 provider preset catalog + AnthropicLLMProvider

Layer 3 — Verify Integration (Wave 3)
  Task 14: Verify RAG Studio page renders with real backend
  Task 15: Verify Claims/Evidence page renders with real backend
  Task 16: Verify Providers page renders with real backend
  Task 17: Run full contract test suite
  Task 18: Run focused lint + type check + build
```

### Parallel Execution Waves

```
Wave 1 (Foundation — MUST complete first):
  Task 1: Config fields [quick]
  Task 2: Database schema [quick]
  Task 3: provider_secrets fix [quick]
  Task 4: Test imports fix [quick]
  Task 5: Regression baseline [quick]

Wave 2 (Endpoints — MAX PARALLEL after Wave 1):
  Task 6:  Evidence endpoint [quick]
  Task 7:  Claim chains endpoint [quick]
  Task 8:  LLM profiles CRUD (7 routes) [deep]
  Task 9:  SSE streaming endpoint [quick]
  Task 10: Feedback endpoint [quick]
  Task 11: Entity extraction + review queue fixes [deep]
  Task 12: Score propagation + query semantics fixes [deep]
  Task 13: Provider preset catalog + AnthropicLLMProvider [quick]

Wave 3 (Integration — after all Wave 2):
  Task 14: RAG Studio verification [visual-engineering]
  Task 15: Claims/Evidence verification [visual-engineering]
  Task 16: Providers verification [visual-engineering]
  Task 17: Contract test suite [unspecified-high]
  Task 18: Lint + type check + build [quick]

Wave FINAL (after ALL tasks):
  F1: Plan Compliance Audit → oracle
  F2: Code Quality Review → unspecified-high
  F3: Real Manual QA → unspecified-high + playwright
  F4: Scope Fidelity Check → deep
```

### Dependency Matrix

- **1–5**: - - 6–18 (all Wave 2 tasks depend on Wave 1)
- **6**: 1,2,5 - 14,15 (evidence endpoint needs schema + claims table)
- **7**: 1,2,5 - 14,15 (claim chains needs schema)
- **8**: 1,2,3,5 - 14,16 (LLM profiles needs config+encryption+schema)
- **9**: 1,5 - 14 (SSE needs config but not schema)
- **10**: 1,5 - 14 (feedback needs config)
- **11**: 1,2,5 - 14,17 (entity extraction needs ingestion schema)
- **12**: 1,5 - 14,17 (score propagation needs retrieval service)
- **13**: 1,3,5 - 14,16 (providers needs config+encryption)
- **14**: 6,7,9,10,11,12 - F1-F4 (RAG Studio needs all endpoints)
- **15**: 6,7 - F1-F4 (Claims needs evidence+chains endpoints)
- **16**: 8,13 - F1-F4 (Providers needs profiles endpoints)
- **17**: 6–13 - F1-F4 (Contract tests need all endpoints)
- **18**: 6–13 - F1-F4 (Lint/type needs all implementation)

### Agent Dispatch Summary

- **Wave 1**: 5 → quick (x5)
- **Wave 2**: 8 → quick (x5), deep (x3)
- **Wave 3**: 4 → visual-engineering (x3), unspecified-high (x1), quick (x1)
- **FINAL**: 4 → oracle (x1), unspecified-high (x2), deep (x1)

---

## TODOs

> Implementation + Test = ONE task. Never separate.
> EVERY task MUST have: Agent Profile + Parallelization + QA Scenarios.

- [x] 1. Add 5 missing config fields to RAGConfig

  **What to do**: Add these fields to `src/triple_hybrid_rag/config.py` inside the `RAGConfig` class. Each field must have `Field(default=..., description=...)`, a reasonable default, env var mapping via pydantic-settings auto-detection, and `SettingsConfigDict(env_file=".env")` compatibility.
  - `provider_secret_key: str = Field(default="", description="Fernet key for encrypting provider secrets at rest. Generate with: python -c 'from cryptography.fernet import Fernet; print(Fernet.generate_key().decode())'")`
  - `rag_llm_provider: str = Field(default="", description="Default LLM provider type for answer synthesis")`
  - `local_vrag_api_base: str = Field(default="https://localhost:9443", description="Base URL for Local VRAG embed/rerank/OCR API")`
  - `local_vrag_llm_model: str = Field(default="Qwen3.5-4B-Q4_K_M.gguf", description="Model name for Local VRAG LLM provider")`
  - `local_vrag_timeout: float = Field(default=120.0, description="Timeout in seconds for Local VRAG API calls")`
  Update `.env.example` with all 5 new fields and sensible defaults.

  **Must NOT do**: Do NOT change existing field defaults. Do NOT remove any existing field. Do NOT break `get_settings()` singleton or `reset_settings()`.

  **Recommended Agent Profile**:
  - **Category**: `quick` — Reason: Additive config field addition with well-defined schema.
  - **Skills**: `[]`
  - **Omitted**: none

  **Parallelization**: Wave 1 | Blocks: 3, 8, 9, 13 | Blocked By: none

  **References**:
  - Pattern: `src/triple_hybrid_rag/config.py` — existing `Field(default=..., description=...)` style; class `RAGConfig(BaseSettings)` around line 14; `SettingsConfigDict` around line 27
  - Pattern: `.env.example` — existing env var format
  - Secret key generation: `python -c "from cryptography.fernet import Fernet; print(Fernet.generate_key().decode())"`

  **Acceptance Criteria**:
  - [ ] `uv run python -c "from triple_hybrid_rag.config import RAGConfig; c = RAGConfig(); assert hasattr(c, 'provider_secret_key'); assert hasattr(c, 'rag_llm_provider'); assert hasattr(c, 'local_vrag_api_base'); assert hasattr(c, 'local_vrag_llm_model'); assert hasattr(c, 'local_vrag_timeout'); print('All 5 fields present')"` exits 0
  - [ ] `uv run python -c "from triple_hybrid_rag.config import RAGConfig; c = RAGConfig(_env_file=None); print(c.provider_secret_key)"` exits 0 (no crash without .env)
  - [ ] `uv run ruff check src/triple_hybrid_rag/config.py` passes

  **QA Scenarios**:
  ```
  Scenario: All 5 fields instantiate with defaults
    Tool: Bash
    Steps: Run `uv run python -c "from triple_hybrid_rag.config import RAGConfig; c = RAGConfig(); print(type(c.provider_secret_key).__name__, type(c.rag_llm_provider).__name__, type(c.local_vrag_api_base).__name__, type(c.local_vrag_llm_model).__name__, type(c.local_vrag_timeout).__name__)"`
    Expected: All five types are str, str, str, str, float; no AttributeError
    Evidence: .sisyphus/evidence/task-1-config-fields.txt

  Scenario: Config survives without .env file
    Tool: Bash
    Steps: Run `uv run python -c "from triple_hybrid_rag.config import RAGConfig; c = RAGConfig(_env_file=None); print('OK')"`
    Expected: Prints OK; exits 0; no crash
    Evidence: .sisyphus/evidence/task-1-no-env.txt
  ```

  **Commit**: NO (grouped with Wave 1)

- [x] 2. Add ~7 database tables + migration strategy

  **What to do**: Add these tables to `database/schema.sql` using `CREATE TABLE IF NOT EXISTS` pattern. Include proper indexes, tenant_id columns, and foreign keys. Define a migration strategy: mark the new section with a comment `-- Migration: rag-studio-providers-recovery (Wave 1)`. Tables needed:
  - `rag_llm_provider_profiles` — UUID PK, tenant_id, provider_type, display_name, base_url, model, config JSONB, secret_ciphertext TEXT, secret_key_id TEXT, has_api_key BOOLEAN, secret_updated_at TIMESTAMPTZ, is_active BOOLEAN, readiness_payload JSONB, readiness_status TEXT, readiness_checked_at TIMESTAMPTZ, source TEXT, source_fingerprint TEXT, created_at, updated_at, deleted_at; partial unique indexes: one active per tenant, unique (tenant_id, display_name) for non-deleted
  - `rag_evidence_links` — UUID PK, tenant_id, document_id, page_no INT, chunk_id, span_start INT, span_end INT, evidence_text TEXT, owner_type TEXT, owner_id UUID, extractor_id TEXT, confidence FLOAT, checksum TEXT, created_at
  - `rag_claims` — UUID PK, tenant_id, claim_text TEXT, status TEXT DEFAULT 'pending', confidence FLOAT, subject TEXT, predicate TEXT, object_value TEXT, canonical_subject TEXT, canonical_predicate TEXT, canonical_object TEXT, lifecycle_status TEXT DEFAULT 'active', created_at, updated_at
  - `rag_claim_chains` — UUID PK, tenant_id, claim_id UUID REFERENCES rag_claims, related_claim_id UUID, link_type TEXT (supports/contradicts/refines/replaces), confidence FLOAT, created_at
  - `rag_claim_links` — UUID PK, tenant_id, claim_id UUID REFERENCES rag_claims, evidence_id UUID REFERENCES rag_evidence_links, candidate_fact_id UUID, created_at
  - `rag_answer_citations` — UUID PK, tenant_id, query_trace_id TEXT, result_id UUID, citation_label TEXT, evidence_id UUID REFERENCES rag_evidence_links, text_snippet TEXT, span_start INT, span_end INT, created_at
  - `rag_audit_events` — UUID PK, tenant_id, event_type TEXT, target_table TEXT, target_id UUID, actor TEXT, payload JSONB, created_at; index on (tenant_id, target_table, target_id)
  For existing databases: `CREATE TABLE IF NOT EXISTS` is idempotent. Docker's `docker-entrypoint-initdb.d/` runs only on first container creation, so previously-created DBs will need `psql -f database/schema.sql` re-run, or the tables will be created at app startup via a Python migration helper (use same pattern as `graph/write_queue.py`).

  **Must NOT do**: Do NOT use NOT NULL without DEFAULT on new columns. Do NOT add tables for code intelligence, eval gates, temporal memory, workflow jobs, or document receipts. Do NOT drop or alter existing tables.

  **Recommended Agent Profile**:
  - **Category**: `quick` — Reason: Schema definition with clear table specifications.
  - **Skills**: `[]`
  - **Omitted**: none

  **Parallelization**: Wave 1 | Blocks: 6, 7, 8, 11 | Blocked By: none

  **References**:
  - Pattern: `database/schema.sql` — existing CREATE TABLE IF NOT EXISTS, partial unique indexes, tenant_id columns
  - Pattern: `src/triple_hybrid_rag/graph/write_queue.py` — Python-based CREATE TABLE IF NOT EXISTS for runtime migration (use as reference for migration helper)
  - Provider profile spec: `.sisyphus/plans/dashboard-provider-config-restructure.md` lines 164–165 — table column spec
  - Evidence/claims tables needed by: `src/triple_hybrid_rag/provenance.py` (AsyncDBProvenanceRepository) — check column names match

  **Acceptance Criteria**:
  - [ ] `database/schema.sql` contains all 7 tables with `CREATE TABLE IF NOT EXISTS`
  - [ ] All tables have `tenant_id TEXT NOT NULL` column
  - [ ] Partial unique indexes exist for `rag_llm_provider_profiles` (one active per tenant) and (tenant_id, display_name)
  - [ ] Foreign keys defined for claim/evidence relationships
  - [ ] `uv run ruff check database/` passes (if applicable)

  **QA Scenarios**:
  ```
  Scenario: Schema applies cleanly to clean Postgres
    Tool: Bash
    Steps: If a test Postgres is available, run `psql -h localhost -p 54332 -U postgres -d triple_hybrid_rag -f database/schema.sql` and verify exit 0.
    Expected: Command exits 0; no duplicate table errors; `\dt rag_llm_provider*` shows table.
    Evidence: .sisyphus/evidence/task-2-schema-apply.txt

  Scenario: Schema is idempotent
    Tool: Bash
    Steps: Run the schema file twice against the same database.
    Expected: Second run produces no errors (CREATE TABLE IF NOT EXISTS skips existing tables).
    Evidence: .sisyphus/evidence/task-2-schema-idempotent.txt
  ```

  **Commit**: NO (grouped with Wave 1)

- [x] 3. Fix provider_secrets.py import crash

  **What to do**: `provider_secrets.py` line 78 calls `settings.provider_secret_key.strip()`. After Task 1 adds the field to config, update `provider_secrets.py`: verify the call doesn't crash, add a graceful fallback to empty string if the field is somehow `None`, and verify `_fernet()` handles empty/missing keys correctly (returns `ProviderSecretUnavailableError`). Also verify `local_vrag_ocr.py` and `governance/doctor.py` don't crash on import after config is fixed. Add a simple import test.

  **Must NOT do**: Do NOT change the encryption logic. Do NOT add try/except that silently swallows errors — use explicit `if not settings.provider_secret_key` check.

  **Recommended Agent Profile**:
  - **Category**: `quick` — Reason: Small defensive programming fix with clear check.
  - **Skills**: `[]`
  - **Omitted**: none

  **Parallelization**: Wave 1 | Blocks: 8, 13 | Blocked By: 1

  **References**:
  - File: `src/triple_hybrid_rag/provider_secrets.py` — lines 65–84 for `_fernet()`, `encrypt_secret()`, `decrypt_secret()`
  - Config field added by Task 1: `provider_secret_key`
  - Also verify: `src/triple_hybrid_rag/core/local_vrag_ocr.py` and `src/triple_hybrid_rag/governance/doctor.py` for import crashes

  **Acceptance Criteria**:
  - [ ] `uv run python -c "from triple_hybrid_rag.provider_secrets import secret_key_available; print(secret_key_available())"` prints `False` (no key set) without AttributeError
  - [ ] With `RAG_PROVIDER_SECRET_KEY` set to a valid Fernet key: `uv run python -c "from triple_hybrid_rag.provider_secrets import secret_key_available; print(secret_key_available())"` prints `True`
  - [ ] `encrypt_secret("test")` raises `ProviderSecretUnavailableError` when key is missing, not `AttributeError`
  - [ ] `uv run python -c "from triple_hybrid_rag.core.local_vrag_ocr import LocalVraGOCRProvider; print('import ok')"` exits 0

  **QA Scenarios**:
  ```
  Scenario: Import without key does not crash
    Tool: Bash
    Steps: Unset RAG_PROVIDER_SECRET_KEY; run `uv run python -c "from triple_hybrid_rag.provider_secrets import secret_key_available; print(secret_key_available())"`
    Expected: Prints False, exits 0, no traceback
    Evidence: .sisyphus/evidence/task-3-no-crash.txt

  Scenario: Encryption round-trip works with valid key
    Tool: Bash
    Steps: Set RAG_PROVIDER_SECRET_KEY to a generated Fernet key; run `uv run python -c "from triple_hybrid_rag.provider_secrets import encrypt_secret, decrypt_secret; assert decrypt_secret(encrypt_secret('my-api-key')) == 'my-api-key'; print('roundtrip ok')"`
    Expected: Prints roundtrip ok, exits 0
    Evidence: .sisyphus/evidence/task-3-encrypt-roundtrip.txt
  ```

  **Commit**: NO (grouped with Wave 1)

- [x] 4. Fix test_config_migration.py broken imports (unblock pytest)

  **What to do**: `tests/test_config_migration.py` imports 5 symbols that don't exist in `config.py`. This may block pytest collection (all tests fail to run). Check if the file exists and what it imports. Fix by either: (a) adding the missing symbols to `config.py` if they're needed, (b) updating the test to use the correct symbol names, or (c) excluding the file from pytest via `pytest --ignore=tests/test_config_migration.py` in `pyproject.toml` if the test is obsolete. Run `uv run pytest tests/ -q --co` (collection only) to verify pytest can collect tests without errors.

  **Must NOT do**: Do NOT delete the test file without checking its git history. Do NOT add symbols just to make tests pass — only add if they're genuinely needed.

  **Recommended Agent Profile**:
  - **Category**: `quick` — Reason: Import fix or test exclusion.
  - **Skills**: `[]`
  - **Omitted**: none

  **Parallelization**: Wave 1 | Blocks: 5, 17 | Blocked By: 1

  **References**:
  - Test file: `tests/test_config_migration.py` — check imports
  - Config: `src/triple_hybrid_rag/config.py` — verify which symbols exist
  - Pytest config: `pyproject.toml` — test discovery settings

  **Acceptance Criteria**:
  - [ ] `uv run pytest tests/ -q --co` exits 0 (pytest can collect all tests)
  - [ ] `uv run pytest tests/test_config_migration.py -v` either passes (imports fixed) or is excluded with documented reason

  **QA Scenarios**:
  ```
  Scenario: Pytest collection succeeds
    Tool: Bash
    Steps: Run `uv run pytest tests/ -q --co`
    Expected: All test files collected; no ImportError or collection failure
    Evidence: .sisyphus/evidence/task-4-pytest-collect.txt

  Scenario: test_config_migration is handled
    Tool: Bash
    Steps: Run `uv run pytest tests/test_config_migration.py -v 2>&1; echo "exit: $?"`
    Expected: Either all tests pass (fixed imports) OR file is excluded from collection
    Evidence: .sisyphus/evidence/task-4-config-migration.txt
  ```

  **Commit**: NO (grouped with Wave 1)

- [x] 5. Verify existing endpoints still work (regression baseline)

  **What to do**: Run the existing test suite against the current codebase to establish a regression baseline BEFORE making backend changes. Run `uv run pytest tests/ --ignore=tests/test_config_migration.py -q` and `uv run pytest dashboard/backend/tests/ -q`. Record which tests pass and which fail. Any failures in this baseline are PRE-EXISTING (not caused by this plan) and should be noted but not fixed here (scope lock). Run `uv run ruff check src/ tests/ dashboard/backend/ --output-format=concise` to capture pre-existing lint issues.

  **Must NOT do**: Do NOT fix pre-existing test failures in this task. Do NOT broaden scope to fix unrelated broken tests.

  **Recommended Agent Profile**:
  - **Category**: `quick` — Reason: Record baseline state.
  - **Skills**: `[]`
  - **Omitted**: none

  **Parallelization**: Wave 1 | Blocks: 6–18 (all subsequent tasks reference this baseline) | Blocked By: 4

  **References**:
  - Test runner: `pyproject.toml` — test discovery configuration
  - AGENTS.md: `uv run pytest` commands

  **Acceptance Criteria**:
  - [ ] Baseline test results saved to `.sisyphus/evidence/task-5-baseline-tests.txt`
  - [ ] Pre-existing failures identified and documented (not fixed)
  - [ ] Baseline lint results saved to `.sisyphus/evidence/task-5-baseline-lint.txt`

  **QA Scenarios**:
  ```
  Scenario: Regression baseline captured
    Tool: Bash
    Steps: Run `uv run pytest tests/ --ignore=tests/test_config_migration.py -q 2>&1 | tee .sisyphus/evidence/task-5-baseline-tests.txt; echo "Exit: $?" >> .sisyphus/evidence/task-5-baseline-tests.txt`
    Expected: Output saved; exit code noted as baseline (may be non-zero due to pre-existing issues)
    Evidence: .sisyphus/evidence/task-5-baseline-tests.txt
  ```
  ```
  Scenario: Dashboard backend test baseline
    Tool: Bash
    Steps: Run `uv run pytest dashboard/backend/tests/ -q 2>&1 | tee .sisyphus/evidence/task-5-baseline-dashboard.txt`
    Expected: Output saved with pass/fail counts
    Evidence: .sisyphus/evidence/task-5-baseline-dashboard.txt
  ```

  **Commit**: YES | Message: `test(baseline): capture pre-recovery regression state` | Files: evidence only

- [x] 6. Un-stub /api/provenance/claims/{id}/evidence

  **What to do**: Replace the hardcoded stub at `dashboard/backend/main.py` line 2102 (`return {"evidence": [], "citations": []}`) with a real asyncpg query. Query `rag_evidence_links` and `rag_answer_citations` joined by `claim_id`. Filter by `tenant_id` from `X-Tenant-ID` header. Return evidence items with: evidence_id, source_document, chunk_id, text (evidence_text), span_start, span_end, confidence, checksum. Return citations with: citation_label, text_snippet, evidence_id. Use the existing pattern from the claims list endpoint (line 2061) — same asyncpg connect/query/close pattern, same error fallback to empty lists.

  **Must NOT do**: Do NOT query tables that don't exist yet (depend on Task 2). Do NOT return raw API keys or internal IDs.

  **Recommended Agent Profile**:
  - **Category**: `quick` — Reason: Replace stub with real query following existing pattern.
  - **Skills**: `[]`
  - **Omitted**: none

  **Parallelization**: Wave 2 | Blocks: 14, 15 | Blocked By: 2, 5

  **References**:
  - Current stub: `dashboard/backend/main.py:2102-2104`
  - Pattern to follow: `dashboard/backend/main.py:2061-2099` — claims list endpoint with asyncpg connect/fetch/close pattern
  - Schema: `database/schema.sql` — `rag_evidence_links`, `rag_answer_citations` tables (added by Task 2)
  - Contract tests: `dashboard/backend/tests/test_claim_provenance_api.py` — expected response shape (create this test file if it doesn't exist — use Task 17 patterns)

  **Acceptance Criteria**:
  - [ ] `curl -H "X-Tenant-ID: test" https://localhost:8009/api/provenance/claims/{id}/evidence` returns non-empty evidence when DB has linked data for that claim
  - [ ] Response shape: `{"evidence": [...], "citations": [...]}` with correct field names
  - [ ] DB error gracefully returns `{"evidence": [], "citations": []}` (no 500 crash)
  - [ ] Cross-tenant: Claim from tenant B returns 404 or empty when queried by tenant A

  **QA Scenarios**:
  ```
  Scenario: Evidence endpoint returns real data
    Tool: Bash
    Steps: Seed rag_claims and rag_evidence_links with test data; curl /api/provenance/claims/{claim_id}/evidence
    Expected: Response contains evidence items with evidence_id, text, confidence; citations with labels
    Evidence: .sisyphus/evidence/task-6-evidence-real.txt

  Scenario: Missing claim returns empty gracefully
    Tool: Bash
    Steps: curl /api/provenance/claims/nonexistent-id/evidence
    Expected: Returns 200 with {"evidence": [], "citations": []}, not 404/500
    Evidence: .sisyphus/evidence/task-6-evidence-missing.txt
  ```

  **Commit**: NO (grouped with Wave 2)

- [x] 7. Un-stub /api/provenance/claim-chains

  **What to do**: Replace the hardcoded stub at `dashboard/backend/main.py` line 2107 (`return {"chains": []}`) with a real asyncpg query. Query `rag_claim_chains` joined with `rag_claims` to return chain data: chain_id, claim_id, claim_text, related_claim_id, related_claim_text, link_type (supports/contradicts/refines/replaces), confidence. Filter by `tenant_id`. Support optional `?claim_id=` query param to filter chains for a specific claim. Follow the same asyncpg pattern as the claims list endpoint.

  **Must NOT do**: Do NOT implement contradiction reasoning or truth inference (out of scope per Plan #2). Do NOT query tables that don't exist yet.

  **Recommended Agent Profile**:
  - **Category**: `quick` — Reason: Replace stub with real query following existing pattern.
  - **Skills**: `[]`
  - **Omitted**: none

  **Parallelization**: Wave 2 | Blocks: 14, 15 | Blocked By: 2, 5

  **References**:
  - Current stub: `dashboard/backend/main.py:2107-2109`
  - Pattern: `dashboard/backend/main.py:2061-2099` — same asyncpg pattern
  - Schema: `database/schema.sql` — `rag_claim_chains` table (added by Task 2)
  - Core library: `src/triple_hybrid_rag/graph/claim_chains.py` — ClaimChainService (287 lines, keep-both dispute semantics) — use for linking logic but not required for simple list query

  **Acceptance Criteria**:
  - [ ] `curl https://localhost:8009/api/provenance/claim-chains?claim_id={id}` returns non-empty chains when DB has linked claims
  - [ ] Response shape: `{"chains": [{"chain_id":..., "claim_id":..., "link_type":..., ...}]}`
  - [ ] link_type is one of: supports, contradicts, refines, replaces
  - [ ] DB error gracefully returns `{"chains": []}`

  **QA Scenarios**:
  ```
  Scenario: Claim chains endpoint returns real data
    Tool: Bash
    Steps: Seed rag_claims and rag_claim_chains with test data; curl /api/provenance/claim-chains?claim_id={id}
    Expected: Response contains chain items with claim text, link type, confidence
    Evidence: .sisyphus/evidence/task-7-chains-real.txt

  Scenario: No chains returns empty gracefully
    Tool: Bash
    Steps: curl /api/provenance/claim-chains
    Expected: Returns 200 with {"chains": []}
    Evidence: .sisyphus/evidence/task-7-chains-empty.txt
  ```

  **Commit**: NO (grouped with Wave 2)

- [x] 8. Implement /v1/llm-profiles CRUD + readiness + activate (7 routes)

  **What to do**: Replace the stub at `dashboard/backend/main.py` lines 2117–2126 with 7 real routes backed by asyncpg queries to the `rag_llm_provider_profiles` table (added by Task 2). Implement:
  - `GET /v1/llm-profiles` — List profiles for tenant with catalog (4 presets: openai_compatible, local_vrag, ollama, anthropic). Catalog items include: provider_type, display_name, default_base_url, default_model, requires_api_key, icon. Profiles returned with redacted secrets (has_api_key: true/false, secret_updated_at, NO raw key).
  - `POST /v1/llm-profiles` — Create profile. Accept: provider_type, display_name, base_url, model, config, api_key (optional). Encrypt api_key via `provider_secrets.encrypt_secret()`. Return redacted profile.
  - `GET /v1/llm-profiles/{profile_id}` — Single profile (redacted). 404 if not found or wrong tenant.
  - `PATCH /v1/llm-profiles/{profile_id}` — Update profile. Omitted api_key preserves existing secret; non-empty api_key replaces; `clear_api_key: true` removes. Return redacted.
  - `DELETE /v1/llm-profiles/{profile_id}` — Soft delete (set deleted_at). If deleted profile was active, deactivate it.
  - `POST /v1/llm-profiles/{profile_id}/readiness` — Check readiness. Validate: Configured, PolicyAllowed, EndpointSafe, Reachable, Authenticated, ModelCompatible, Ready. Cache readiness payload on profile. Reuse existing `validate_provider_endpoint_url()` from `main.py` for endpoint safety.
  - `POST /v1/llm-profiles/{profile_id}/activate` — Transactional: verify ownership, set all other tenant profiles inactive, set this one active, return redacted profile with `is_active: true`.
  Use `TENANT_ID_DEPENDENCY` (existing pattern) for all routes. Add DB pool dependency injection. Follow Plan #4's design decisions from `.sisyphus/notepads/dashboard-provider-config-restructure/learnings.md` — especially: one-active-per-tenant, activation requires readiness within 15min, secret preservation semantics, fail-closed on missing encryption key.

  **Must NOT do**: Do NOT implement without Task 1 (config) and Task 2 (schema) completed first. Do NOT return raw api_key in any response. Do NOT allow foreign-tenant profile access. Do NOT accept tenant_id from request body.

  **Recommended Agent Profile**:
  - **Category**: `deep` — Reason: Complex multi-route implementation with security, transactions, and encryption.
  - **Skills**: `[]`
  - **Omitted**: none

  **Parallelization**: Wave 2 | Blocks: 14, 16 | Blocked By: 1, 2, 3, 5

  **References**:
  - Current stub: `dashboard/backend/main.py:2117-2126`
  - Existing pattern for tenant-scoped routes: `dashboard/backend/main.py:969-994` — `get_tenant_id` dependency
  - Existing pattern for asyncpg queries: `dashboard/backend/main.py:2067-2099` — claims list endpoint
  - Existing endpoint safety: Implement `validate_provider_endpoint_url()` function (described in Plan #4 Task 4 — blocks unsafe URLs like `file://`, metadata IP, link-local, private ranges before any network probe)
  - Contract tests: `dashboard/backend/tests/test_llm_provider_profiles_api.py` — 1375 lines, 20 tests specifying exact behavior
  - Encryption: `src/triple_hybrid_rag/provider_secrets.py` — `encrypt_secret()`, `decrypt_secret()`, `secret_key_available()`
  - Plan #4 design decisions: `.sisyphus/notepads/dashboard-provider-config-restructure/learnings.md`
  - Schema: `database/schema.sql` — `rag_llm_provider_profiles` table (added by Task 2)

  **Acceptance Criteria**:
  - [ ] `uv run pytest dashboard/backend/tests/test_llm_provider_profiles_api.py -v` — 18+ of 20 tests pass
  - [ ] `POST /v1/llm-profiles` with `api_key: "test-key"` returns `has_api_key: true` and response text does NOT contain "test-key"
  - [ ] `PATCH` without `api_key` preserves existing secret; with `api_key: "new"` replaces; with `clear_api_key: true` removes
  - [ ] `POST .../activate` makes exactly one profile active per tenant; activating another tenant's profile returns 404
  - [ ] Readiness check rejects unsafe endpoints (file://, metadata IP, link-local) without network call
  - [ ] Missing `RAG_PROVIDER_SECRET_KEY` blocks create/update with secrets (returns structured error)

  **QA Scenarios**:
  ```
  Scenario: Create, readiness-check, activate, list
    Tool: Bash
    Steps: curl POST /v1/llm-profiles (create), POST .../readiness, POST .../activate, GET /v1/llm-profiles
    Expected: Created profile is redacted, readiness returns conditions, activation sets is_active, list shows active_profile_id
    Evidence: .sisyphus/evidence/task-8-crud-flow.txt

  Scenario: Secret write-only behavior
    Tool: Bash
    Steps: Create profile with api_key="my-secret-key"; GET profile; verify response
    Expected: has_api_key=true; response body does NOT contain "my-secret-key"; secret_updated_at is non-null
    Evidence: .sisyphus/evidence/task-8-secret-redaction.txt
  ```

  **Commit**: NO (grouped with Wave 2)

- [x] 9. Implement /v1/query/stream SSE endpoint

  **What to do**: Add `GET /v1/query/stream` endpoint in `dashboard/backend/main.py` that streams LLM-generated answer tokens via `text/event-stream`. Implement `StreamingAnswerGenerator` class that yields tokens as the LLM generates (use existing `/api/retrieve` pipeline for retrieval, then stream tokens). Follow the existing SSE pattern from `/v1/telemetry/gpu` endpoint (line 2168) for `StreamingResponse` usage. Accept `query` as query parameter (same as RagStudio.tsx `streamUrl()` expects). Handle: client disconnect (stop generation), no-LLM-provider (stream error event), generation error (stream error event). Add `rag_answer_streaming_enabled` config flag (default false).
  The RagStudio.tsx frontend already has the SSE client code (EventSource, streamUrl(), streamedAnswer state) — it just needs the endpoint to exist.

  **Must NOT do**: Do NOT require SSE to work for the page to function — RagStudio.tsx already has fallback to non-streaming `/api/retrieve`. Do NOT buffer entire response before sending — stream token by token.

  **Recommended Agent Profile**:
  - **Category**: `quick` — Reason: Single endpoint with clear SSE pattern to follow, existing frontend code.
  - **Skills**: `[]`
  - **Omitted**: none

  **Parallelization**: Wave 2 | Blocks: 14 | Blocked By: 1, 5

  **References**:
  - Frontend client: `dashboard/frontend/src/components/RagStudio.tsx:7-30` — `streamUrl()`, `EventSource`, `streamedAnswer` state
  - Existing SSE pattern: `dashboard/backend/main.py:2168-2219` — GPU telemetry SSE with `StreamingResponse(generate(), media_type="text/event-stream")`
  - Config flag pattern: `src/triple_hybrid_rag/config.py` — existing feature flags with `Field(default=..., description=...)`
  - Streaming test: `tests/test_sse_streaming.py` — test expectations

  **Acceptance Criteria**:
  - [ ] `curl -N "https://localhost:8009/v1/query/stream?query=test"` streams events when LLM provider is configured
  - [ ] SSE events have `data:` prefix with JSON payloads containing token text
  - [ ] Client disconnect stops generation gracefully
  - [ ] No LLM provider returns SSE error event, not HTTP 500
  - [ ] `uv run pytest tests/test_sse_streaming.py -v` passes

  **QA Scenarios**:
  ```
  Scenario: SSE streams tokens for valid query
    Tool: Bash
    Steps: curl -N "https://localhost:8009/v1/query/stream?query=What+is+RAG%3F" 2>&1 | head -20
    Expected: text/event-stream content-type; data: lines with JSON tokens
    Evidence: .sisyphus/evidence/task-9-sse-stream.txt

  Scenario: No LLM provider responds gracefully
    Tool: Bash
    Steps: curl -N "https://localhost:8009/v1/query/stream?query=test"
    Expected: Returns SSE error event; does not hang; does not 500
    Evidence: .sisyphus/evidence/task-9-sse-no-provider.txt
  ```

  **Commit**: NO (grouped with Wave 2)

- [x] 10. Implement /v1/feedback POST endpoint

  **What to do**: Add `POST /v1/feedback` endpoint for RAG Studio feedback submission. Accept JSON body: `{target_kind: "answer"|"citation"|"entity"|"relation", target_id: string, trace_id: string, rating: int (1-5), tags: string[], comment: string}`. Store in `rag_dashboard_feedback` table (if exists) or `rag_audit_events`. Redact comment for storage (no PII in plaintext). Return `{id, created_at}`. Follow existing backend test expectations from `dashboard/backend/tests/test_dashboard_rag_studio_api.py`.

  **Must NOT do**: Do NOT store raw comments unredacted. Do NOT require authentication beyond tenant header.

  **Recommended Agent Profile**:
  - **Category**: `quick` — Reason: Single POST endpoint with simple storage.
  - **Skills**: `[]`
  - **Omitted**: none

  **Parallelization**: Wave 2 | Blocks: 14 | Blocked By: 1, 5

  **References**:
  - Test expectations: `dashboard/backend/tests/test_dashboard_rag_studio_api.py` — feedback test assertions
  - Pattern: `dashboard/backend/main.py:2061-2099` — asyncpg insert pattern

  **Acceptance Criteria**:
  - [ ] `curl -X POST https://localhost:8009/v1/feedback -H "Content-Type: application/json" -H "X-Tenant-ID: test" -d '{"target_kind":"answer","target_id":"...","trace_id":"...","rating":4,"tags":["helpful"],"comment":"Good"}'` returns 201 with id
  - [ ] `uv run pytest dashboard/backend/tests/test_dashboard_rag_studio_api.py -v` passes

  **QA Scenarios**:
  ```
  Scenario: Feedback submission returns ID
    Tool: Bash
    Steps: POST valid feedback payload; verify response
    Expected: 201 status; response has id and created_at; comment not logged raw
    Evidence: .sisyphus/evidence/task-10-feedback.txt
  ```

  **Commit**: NO (grouped with Wave 2)

- [x] 11. Integrate Plan #3 entity extraction + review queue fixes

  **What to do**: Apply the 3 backend fixes from `dashboard-rag-defects.md` Plan #3:
  1. **Entity extraction orchestration**: Ensure `_run_entity_extraction()` (or equivalent) runs as a stage in the ingestion pipeline. Rehydrate stored child chunks and call `EntityRelationExtractor` + `GraphEntityStore.store()`. Persist `entity_extraction_status`, `entity_extraction_result`, `entity_extraction_error` to workflow metadata. (See Plan #3 Task 2 for exact spec.)
  2. **Review Queue normalization**: Add `canonicalize_fact_term()` calls at write time in `entity_extractor.py` `_insert_candidate_facts()` and at query time in the review queue endpoint. Add `object` query parameter filter. Default status filter excludes terminal states (promoted, rejected). (See Plan #3 Task 4.)
  3. **Entity extraction UI status**: Update frontend `IngestionJob` type with `entity_extraction_status/result/error` fields. Update `FileUpload.tsx` to render 5 explicit states (succeeded/N, succeeded/0, running, failed, not configured). (See Plan #3 Task 3.)
  These fixes are documented in full in Plan #3 — read the task descriptions for exact implementation details.

  **Must NOT do**: Do NOT rewrite the extraction algorithm. Do NOT change the review queue lifecycle (promote/reject/supersede). Do NOT break existing ingestion.

  **Recommended Agent Profile**:
  - **Category**: `deep` — Reason: Cross-cutting backend changes across ingestion, entity extraction, and API.
  - **Skills**: `[]`
  - **Omitted**: none

  **Parallelization**: Wave 2 | Blocks: 14, 17 | Blocked By: 1, 2, 5

  **References**:
  - Plan #3 full spec: `.sisyphus/plans/dashboard-rag-defects.md` — Tasks 2, 3, 4
  - Ingestion service: `src/triple_hybrid_rag/ingestion/service.py`
  - Entity extractor: `src/triple_hybrid_rag/core/entity_extractor.py:1168-1270`
  - Dashboard backend: `dashboard/backend/main.py` (review queue routes)
  - Frontend types: `dashboard/frontend/src/types/index.ts`
  - Frontend component: `dashboard/frontend/src/components/FileUpload.tsx`
  - Learnings: `.sisyphus/notepads/dashboard-rag-defects/learnings.md`

  **Acceptance Criteria**:
  - [ ] Ingestion pipeline runs entity extraction and persists entities, mentions, candidate facts, claims, evidence links
  - [ ] `entity_extraction_result.entities` is non-zero for documents with entities, zero for without, error for failures
  - [ ] Review Queue returns object facts filtered by normalized `object` parameter
  - [ ] Frontend FileUpload renders explicit extraction states (not blank)
  - [ ] `uv run pytest tests/test_entity_extraction.py tests/test_unified_ingestion_service.py -v` passes

  **QA Scenarios**:
  ```
  Scenario: File upload triggers entity extraction
    Tool: Bash
    Steps: Upload a fixture document with known entities via curl; poll job status; verify entity_extraction_result
    Expected: entity_extraction_status=succeeded; entities count > 0; entities appear in DB
    Evidence: .sisyphus/evidence/task-11-entity-extraction.txt

  Scenario: Review Queue returns object facts
    Tool: Bash
    Steps: Seed candidate facts; curl /api/ingestion/review/candidate-facts?object=Acme+Corp
    Expected: Matching facts returned; cross-tenant isolation enforced
    Evidence: .sisyphus/evidence/task-11-review-queue.txt
  ```

  **Commit**: NO (grouped with Wave 2)

- [x] 12. Integrate Plan #3 score propagation + query semantics fixes

  **What to do**: Apply the 2 remaining backend+frontend fixes from `dashboard-rag-defects.md` Plan #3:
  1. **Score propagation**: Fix `src/triple_hybrid_rag/retrieval/service.py` parent expansion to copy `rerank_score` and `final_score` alongside channel/RRF scores. Fix `dashboard/backend/main.py` score serialization to use nullable helper (missing scores = `None`, not `0.0`). Fix frontend score resolver to use nullish checks (`??`) so explicit `0` stays `0.000`, only `null` falls back to `rerank_scores`. Ensure `QueryInterface.tsx` and `RagStudio.tsx` use consistent resolver. (See Plan #3 Task 7.)
  2. **Query semantics**: Fix no-provider query response: `generation_status: not_run`, `answer_status: retrieval_only`, `verification_status: not_run`, explanatory metadata. Fix RagStudio.tsx to render "Generation not run" badge + retrieval-only copy instead of generic "No generated answer returned". (See Plan #3 Task 6.)

  **Must NOT do**: Do NOT change ranking algorithm weights. Do NOT fake an answer when no provider is configured.

  **Recommended Agent Profile**:
  - **Category**: `deep` — Reason: Cross-cutting retrieval/serialization/display pipeline fix.
  - **Skills**: `[]`
  - **Omitted**: none

  **Parallelization**: Wave 2 | Blocks: 14, 17 | Blocked By: 1, 5

  **References**:
  - Plan #3 Task 7 spec: `.sisyphus/plans/dashboard-rag-defects.md` — score propagation section
  - Plan #3 Task 6 spec: `.sisyphus/plans/dashboard-rag-defects.md` — query semantics section
  - Retrieval service: `src/triple_hybrid_rag/retrieval/service.py` — parent expansion around line 621
  - Dashboard serialization: `dashboard/backend/main.py` — `_safe_float()`, score serialization
  - Frontend: `dashboard/frontend/src/components/RagStudio.tsx` — score resolver, answer state rendering

  **Acceptance Criteria**:
  - [ ] Parent-expanded result with nonzero rrf_score preserves nonzero final_score in API serialization
  - [ ] Missing rerank_score serializes as `null`, not `0.0`
  - [ ] Frontend renders legitimate all-zero `0.000` without false fallback to rerank_scores
  - [ ] No-provider query returns retrieval_only with explicit "Generation not run" UI

  **QA Scenarios**:
  ```
  Scenario: Nonzero scores survive API → UI
    Tool: Bash
    Steps: Run focused pytest with fixture scores: graph 0.42, rerank 0.81, final 0.73
    Expected: API returns nonzero values; frontend renders 0.420, 0.810, 0.730
    Evidence: .sisyphus/evidence/task-12-scores.txt

  Scenario: Retrieval-only query shows correct status
    Tool: Playwright
    Steps: Mock /v1/query with retrieval-only response; submit query in RagStudio
    Expected: "Generation not run" badge visible; "No generated answer returned" NOT visible
    Evidence: .sisyphus/evidence/task-12-query-semantics.png
  ```

  **Commit**: NO (grouped with Wave 2)

- [x] 13. Integrate Plan #4 provider preset catalog + AnthropicLLMProvider

  **What to do**: Apply the validated artifacts from `dashboard-provider-config-restructure.md` Plan #4:
  1. **Preset catalog**: Ensure the `/v1/llm-profiles` list response includes the catalog with 4 presets: openai_compatible (default: `https://api.openai.com/v1`, requires API key), local_vrag (default: `{local_vrag_api_base}`, requires model), ollama (default: `http://localhost:11434/v1`, requires model), anthropic (default: `https://api.anthropic.com/v1`, requires API key). Each preset includes: provider_type, display_name, default_base_url, default_model, requires_api_key, icon.
  2. **AnthropicLLMProvider**: `src/triple_hybrid_rag/providers.py` already contains `AnthropicLLMProvider` (line 739). Verify it's registered in the provider factory and callable without import errors. Add Anthropic probe support: `GET {base_url}/models` with `x-api-key` and `anthropic-version: 2023-06-01` headers.
  3. **Provider readiness**: Ensure the `/v1/llm-profiles/{id}/readiness` endpoint checks: Configured, PolicyAllowed, EndpointSafe, Reachable, Authenticated, ModelCompatible, Ready. Reuse `validate_provider_endpoint_url()` from `main.py`.
  The ProvidersPage.tsx frontend already has the hardcoded `PRESET_CATALOG` matching these 4 types — no frontend changes needed.

  **Must NOT do**: Do NOT add Jina, embedding, reranker, or OCR presets to the LLM catalog. Do NOT include fake/test providers in production catalog.

  **Recommended Agent Profile**:
  - **Category**: `quick` — Reason: Wire existing code (AnthropicLLMProvider, ProvidersPage.tsx catalog) into the new endpoints.
  - **Skills**: `[]`
  - **Omitted**: none

  **Parallelization**: Wave 2 | Blocks: 14, 16 | Blocked By: 1, 3, 5

  **References**:
  - AnthropicLLMProvider: `src/triple_hybrid_rag/providers.py:739-791`
  - Frontend catalog: `dashboard/frontend/src/components/ProvidersPage.tsx:12-74` — PRESET_CATALOG definitions
  - Endpoint safety: `dashboard/backend/main.py:3270-3314` — validate_provider_endpoint_url()
  - Plan #4 catalog spec: `.sisyphus/plans/dashboard-provider-config-restructure.md` — Tasks 4, 6

  **Acceptance Criteria**:
  - [ ] `/v1/llm-profiles` response includes `catalog` with exactly 4 presets (openai_compatible, local_vrag, ollama, anthropic)
  - [ ] AnthropicLLMProvider can be instantiated and probed without import error
  - [ ] Unsafe endpoints rejected before any network probe

  **QA Scenarios**:
  ```
  Scenario: Catalog has exactly 4 LLM presets
    Tool: Bash
    Steps: curl /v1/llm-profiles | python3 -c "import sys,json; d=json.load(sys.stdin); print([p['provider_type'] for p in d['catalog']])"
    Expected: ["openai_compatible", "local_vrag", "ollama", "anthropic"] — no jina, embedding, reranker, or fake providers
    Evidence: .sisyphus/evidence/task-13-catalog.txt

  Scenario: Anthropic provider probe works
    Tool: Bash
    Steps: curl POST /v1/llm-profiles/{id}/readiness (for an anthropic-type profile)
    Expected: Readiness conditions include Authenticated and ModelCompatible probes
    Evidence: .sisyphus/evidence/task-13-anthropic-probe.txt
  ```

  **Commit**: NO (grouped with Wave 2)

- [x] 14. Verify RAG Studio page renders with real backend

  **What to do**: Start the dashboard backend and frontend. Navigate to the RAG Studio page. Test: submit a query, verify streaming answer appears (if SSE is working) or non-streaming answer appears (fallback), verify search results display with scores (lexical, semantic, graph, final), verify parent context expansion works, verify feedback submission works. Capture screenshot and browser console output. If SSE streaming fails, verify the non-streaming fallback produces correct results.

  **Must NOT do**: Do NOT manually fix frontend bugs found — document them for a follow-up task.

  **Recommended Agent Profile**:
  - **Category**: `visual-engineering` — Reason: Browser-based frontend verification.
  - **Skills**: [`playwright`] — Required for browser automation and screenshots.
  - **Omitted**: none

  **Parallelization**: Wave 3 | Blocks: F1-F4 | Blocked By: 6, 7, 9, 10, 11, 12, 13

  **References**:
  - Component: `dashboard/frontend/src/components/RagStudio.tsx`
  - Backend: `dashboard/backend/main.py` — `/api/retrieve`, `/v1/query/stream`, `/v1/feedback`
  - Playwright config: `dashboard/frontend/playwright.config.ts`

  **Acceptance Criteria**:
  - [ ] Page loads without console errors
  - [ ] Query submission returns results with scores
  - [ ] Streaming or non-streaming answer is visible
  - [ ] Feedback form submits successfully

  **QA Scenarios**:
  ```
  Scenario: Happy path — query, results, answer
    Tool: Playwright
    Steps: Open RAG Studio; type "What is RAG?"; click Search; wait for results
    Expected: Search results visible with non-zero scores; answer text or "Generation not run" badge visible
    Evidence: .sisyphus/evidence/task-14-rag-studio.png
  ```

  **Commit**: NO (grouped with Wave 3)

- [x] 15. Verify Claims/Evidence page renders with real backend

  **What to do**: Navigate to Claims/Evidence page. Verify: claims list loads with data (if rag_claims has rows), status filter works (pending/review_required/approved/rejected/disputed), clicking a claim expands detail with Evidence, Citations, and Chains tabs, evidence tab shows source text and confidence, chains tab shows linked claims with link types. If table is empty, verify the empty state is rendered gracefully (not a crash or blank page).

  **Must NOT do**: Do NOT seed unrealistic test data. Do NOT manually fix frontend bugs — document them.

  **Recommended Agent Profile**:
  - **Category**: `visual-engineering` — Reason: Browser-based frontend verification with data-dependent UI.
  - **Skills**: [`playwright`] — Required for browser automation and screenshots.
  - **Omitted**: none

  **Parallelization**: Wave 3 | Blocks: F1-F4 | Blocked By: 6, 7

  **References**:
  - Component: `dashboard/frontend/src/components/ClaimEvidencePage.tsx`
  - Backend: `dashboard/backend/main.py` — `/api/provenance/claims`, `/api/provenance/claims/{id}/evidence`, `/api/provenance/claim-chains`

  **Acceptance Criteria**:
  - [ ] Claims list renders with data or graceful empty state
  - [ ] Status filter changes visible claim rows
  - [ ] Evidence detail tab shows evidence items (or "no evidence" state)
  - [ ] Chains detail tab shows chain items (or "no chains" state)
  - [ ] No console errors

  **QA Scenarios**:
  ```
  Scenario: Claims list with evidence details
    Tool: Playwright
    Steps: Seed rag_claims + rag_evidence_links with test data; navigate to Claims/Evidence; click first claim; verify Evidence tab
    Expected: Claims visible; evidence items show text, confidence, source; citations visible
    Evidence: .sisyphus/evidence/task-15-claims-evidence.png

  Scenario: Empty state is graceful
    Tool: Playwright
    Steps: Empty rag_claims; navigate to Claims/Evidence
    Expected: "No claims found" or empty state message; no crash; no console errors
    Evidence: .sisyphus/evidence/task-15-claims-empty.png
  ```

  **Commit**: NO (grouped with Wave 3)

- [x] 16. Verify Providers page renders with real backend

  **What to do**: Navigate to Providers page. Verify: provider catalog shows 4 preset cards (OpenAI, Local VRAG, Ollama, Anthropic), create new profile flow works (select preset, fill fields including API key, submit), created profile appears in list, readiness check shows condition breakdown, activate works (profile becomes active), deactivate works, edit preserves secret when left blank, delete works (soft delete). Test cross-tenant: profile from tenant B does not appear for tenant A.

  **Must NOT do**: Do NOT use real API keys for external providers. Use fake/local endpoints.

  **Recommended Agent Profile**:
  - **Category**: `visual-engineering` — Reason: Full CRUD flow verification in browser.
  - **Skills**: [`playwright`] — Required for browser automation and screenshots.
  - **Omitted**: none

  **Parallelization**: Wave 3 | Blocks: F1-F4 | Blocked By: 8, 13

  **References**:
  - Component: `dashboard/frontend/src/components/ProvidersPage.tsx`
  - Backend: `dashboard/backend/main.py` — `/v1/llm-profiles` CRUD + readiness + activate

  **Acceptance Criteria**:
  - [ ] Catalog shows 4 presets with correct defaults
  - [ ] Create → readiness → activate flow completes without errors
  - [ ] Profile list shows created profile after activation
  - [ ] Edit preserves secret when API key field left blank
  - [ ] Delete removes profile from list
  - [ ] Cross-tenant isolation: foreign profile returns 404

  **QA Scenarios**:
  ```
  Scenario: Full provider profile lifecycle
    Tool: Playwright
    Steps: Open Providers; click OpenAI preset; fill name/URL/model/key; create; readiness; activate; verify active card; edit (leave key blank); delete
    Expected: Each step succeeds; active card updates; secret preserved on edit
    Evidence: .sisyphus/evidence/task-16-providers-lifecycle.png

  Scenario: Empty state with no profiles
    Tool: Playwright
    Steps: Delete all profiles; navigate to Providers
    Expected: "No provider profiles configured" or catalog prompt; no crash
    Evidence: .sisyphus/evidence/task-16-providers-empty.png
  ```

  **Commit**: NO (grouped with Wave 3)

- [x] 17. Run full contract test suite

  **What to do**: Execute all contract and integration tests for the endpoints implemented in Wave 2. Run: `uv run pytest dashboard/backend/tests/test_llm_provider_profiles_api.py dashboard/backend/tests/test_claim_provenance_api.py dashboard/backend/tests/test_claim_chain_api.py dashboard/backend/tests/test_dashboard_rag_studio_api.py dashboard/backend/tests/test_query_answer_synthesis.py -v`. Run: `uv run pytest tests/test_claim_chains.py tests/test_evidence_chain.py tests/test_prometheus_metrics.py tests/test_sse_streaming.py -v`. Compare pass/fail counts against Task 5 baseline — no regression in pre-existing passing tests. Document any test failures that are expected (e.g., tests requiring live network when none is available).

  **Must NOT do**: Do NOT mark tests as xfail without documented reason. Do NOT skip tests that were passing in the baseline.

  **Recommended Agent Profile**:
  - **Category**: `unspecified-high` — Reason: Cross-suite test execution and result triage.
  - **Skills**: `[]`
  - **Omitted**: none

  **Parallelization**: Wave 3 | Blocks: F1-F4 | Blocked By: 6–13

  **References**:
  - Test files: `dashboard/backend/tests/test_llm_provider_profiles_api.py`, `test_claim_provenance_api.py`, etc.
  - Baseline: `.sisyphus/evidence/task-5-baseline-tests.txt`

  **Acceptance Criteria**:
  - [ ] `test_llm_provider_profiles_api.py`: 18+/20 pass
  - [ ] `test_claim_provenance_api.py`: all pass or are documented as pre-existing failures
  - [ ] `test_sse_streaming.py`: all pass
  - [ ] `test_prometheus_metrics.py`: all pass
  - [ ] No regression in previously-passing tests from baseline

  **QA Scenarios**:
  ```
  Scenario: Full contract test suite passes
    Tool: Bash
    Steps: Run all specified test files with -v flag; capture output
    Expected: High pass rate; no unexpected failures; documented pre-existing failures match baseline
    Evidence: .sisyphus/evidence/task-17-contract-tests.txt
  ```

  **Commit**: NO (grouped with Wave 3)

- [x] 18. Run focused lint + type check + build

  **What to do**: Execute quality gates on all files changed in this plan. Run `uv run ruff check src/ tests/ dashboard/backend/ --output-format=concise` and fix any NEW issues (do not fix pre-existing issues noted in Task 5 baseline). Run `uv run mypy src/` and fix only NEW type errors. Run `cd dashboard/frontend && npm run build` and fix only NEW build errors. Check that no files outside the plan's scope were accidentally modified (`git diff --stat` should show only expected files).

  **Must NOT do**: Do NOT fix pre-existing lint/type errors outside this plan's scope. Do NOT reformat files modified by other plans.

  **Recommended Agent Profile**:
  - **Category**: `quick` — Reason: Quality gate execution with focused scope.
  - **Skills**: `[]`
  - **Omitted**: none

  **Parallelization**: Wave 3 | Blocks: F1-F4 | Blocked By: 6–13

  **References**:
  - AGENTS.md lint commands: `uv run ruff check`, `uv run mypy src/`
  - Frontend build: `dashboard/frontend/package.json` — build script
  - Baseline lint: `.sisyphus/evidence/task-5-baseline-lint.txt`

  **Acceptance Criteria**:
  - [ ] `uv run ruff check src/ tests/ dashboard/backend/ --output-format=concise` — no NEW errors
  - [ ] `uv run mypy src/` — no NEW type errors
  - [ ] `cd dashboard/frontend && npm run build` passes
  - [ ] `git diff --stat` shows only expected files (config.py, schema.sql, main.py, frontend files, test files)

  **QA Scenarios**:
  ```
  Scenario: Quality gates pass on changed files only
    Tool: Bash
    Steps: Run ruff check on changed files; run mypy on src/; run frontend build
    Expected: No new errors; frontend build exits 0
    Evidence: .sisyphus/evidence/task-18-quality-gates.txt
  ```

  **Commit**: YES | Message: `chore(quality): pass lint, type check, and build gates` | Files: all Wave 3 verification evidence

---

## Final Verification Wave

> 4 review agents run in PARALLEL. ALL must APPROVE. Present consolidated results to user and get explicit "okay" before completing.
> Do NOT auto-proceed after verification. Wait for user's explicit approval before marking work complete.

- [x] F1. **Plan Compliance Audit** — `oracle`
  Read the plan end-to-end. For each "Must Have": verify implementation exists (read file, curl endpoint, run command). For each "Must NOT Have": search codebase for forbidden patterns — reject with file:line if found. Check evidence files exist in `.sisyphus/evidence/`. Compare deliverables against plan.
  Output: `Must Have [N/N] | Must NOT Have [N/N] | Tasks [N/N] | VERDICT: APPROVE/REJECT`

- [x] F2. **Code Quality Review** — `unspecified-high`
  Run `uv run ruff check src/ tests/ dashboard/backend/` + `uv run mypy src/` + `uv run pytest tests/ -q`. Review all changed files for: `as any`/`@ts-ignore`, empty catches, `console.log` in prod, commented-out code, unused imports. Check AI slop: excessive comments, over-abstraction, generic names.
  Output: `Build [PASS/FAIL] | Lint [PASS/FAIL] | Tests [N pass/N fail] | Files [N clean/N issues] | VERDICT`

- [x] F3. **Real Manual QA** — `unspecified-high` (+ `playwright` skill)
  Start from clean state. Navigate to all 3 pages. Test RAG Studio: submit query, verify streaming answer, verify scores. Test Claims/Evidence: verify claims list, verify evidence details, verify chains. Test Providers: create profile, check readiness, activate, verify persistence. Test cross-task integration. Save to `.sisyphus/evidence/final-qa/`.
  Output: `Scenarios [N/N pass] | Integration [N/N] | Edge Cases [N tested] | VERDICT`

- [x] F4. **Scope Fidelity Check** — `deep`
  For each task: read "What to do", read actual diff (git diff). Verify 1:1 — everything in spec was built (no missing), nothing beyond spec was built (no creep). Check "Must NOT do" compliance: no analytics endpoints, no provider integrations, no extra tables, no frontend rewrites. Detect cross-task contamination. Flag unaccounted changes.
  Output: `Tasks [N/N compliant] | Contamination [CLEAN/N issues] | Unaccounted [CLEAN/N files] | VERDICT`

---

## Commit Strategy

- Commit after each wave completes (not per-task, to keep git history manageable)
- Wave 1 commit: `fix(config): add 5 missing provider/config fields, fix secrets import`
- Wave 2 commit: `feat(dashboard): implement real backend endpoints for studio/claims/providers`
- Wave 3 commit: `test(dashboard): verify frontend integration, run contract suite`
- Do NOT commit secrets, `.env` files, generated traces, or local DB dumps
- Do NOT push unless explicitly requested

---

## Success Criteria

### Verification Commands
```bash
# Config fix
uv run python -c "from triple_hybrid_rag.provider_secrets import secret_key_available; print(secret_key_available())"

# Schema
psql -h localhost -p 54332 -U postgres -d triple_hybrid_rag -c "\dt rag_llm_provider*" 

# Contract tests
uv run pytest dashboard/backend/tests/test_llm_provider_profiles_api.py dashboard/backend/tests/test_claim_provenance_api.py -v

# Existing tests (regression)
uv run pytest tests/ --ignore=tests/test_config_migration.py -q

# SSE streaming
uv run pytest tests/test_sse_streaming.py -v

# Frontend build
cd dashboard/frontend && npm run build
```

### Final Checklist
- [x] All 5 config fields present and functional
- [x] All ~7 DB tables present in schema
- [x] provider_secrets.py imports without crash
- [x] pytest collection unblocked (test_config_migration.py fixed or excluded)
- [x] All 12 new endpoints return real data
- [x] All 3 frontend pages render with real backend data
- [x] No regression in existing 26 endpoints
- [x] Tenant isolation enforced on all new endpoints
- [x] No raw API keys in responses, logs, or traces
- [x] All "Must NOT Have" guardrails satisfied
