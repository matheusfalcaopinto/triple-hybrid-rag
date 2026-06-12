# Provider Profile Unification

## TL;DR

> **Quick Summary**: Unify the dashboard's provider profile system — currently LLM-only — to cover embedding and reranker providers too, then replace hardcoded "Jina AI" text inputs in Configuration with dropdowns populated from validated provider profiles.
>
> **Deliverables**:
> - Extended `rag_llm_provider_profiles` table with `provider_kind` + kind-specific columns
> - Backend CRUD routes supporting embedding/reranker profiles
> - Profile resolution layer (UUID → config) in Python
> - Renamed "Provider Selection" category + dropdowns in ConfigPanel
> - Deprecated AdminModelSetup embedding/reranker groups
>
> **Estimated Effort**: Large
> **Parallel Execution**: YES — 5 waves
> **Critical Path**: Task 1 → Task 2 → Task 3 → Task 10 → Task 15 → Task 16

---

## Context

### Original Request
User wanted to redesign the dashboard's provider/model selection: rename "Jina AI" to "Provider Selection", replace hardcoded model text fields with dropdowns from validated provider profiles, extend the Providers page to cover all provider kinds, and deprecate AdminModelSetup embedding/reranker groups.

### Interview Summary
**Key Discussions**:
- **Architecture**: Option A — extend existing LLM profile system (not build parallel). Unified `rag_llm_provider_profiles` table with `provider_kind` column.
- **Profile fields**: Structured columns (not JSONB). Embedding gets `dimensions`, `task_query`, `task_passage`. Reranker gets `top_n`.
- **Config values**: `rag_embed_provider` / `rag_rerank_provider` become profile UUIDs (with backward-compatible legacy string fallback).
- **Category merge**: Rename "Jina AI" → "Provider Selection". Merge "Embedding" category into it.
- **AdminModelSetup**: Deprecated for embedding/reranker groups (banner only, no removal).
- **Backward compatibility**: Required. Legacy `"jina"`/`"local"` strings continue working alongside UUID resolution.

**Research Findings**:
- `rag_llm_provider_profiles` table already exists with full CRUD, encrypted secrets, readiness probes, activation lifecycle (database/schema.sql:382-413)
- `ProvidersPage.tsx` (790 lines) has full CRUD UI for LLM profiles
- `ConfigPanel.tsx` renders fields via `renderConfigInput()` dispatching on `item.type` — no select/dropdown support yet
- `AdminModelSetup.tsx` has separate grouped config for embedding/reranker models
- `get_config_metadata()` in main.py:630 is the hardcoded metadata dict — needs `options` support
- `.form-select` CSS class exists at index.css:630
- Python side: `config.py` has `rag_embed_provider`/`rag_rerank_provider` as string fields; `get_embedder()` dispatches on string comparison

### Metis Review
**Identified Gaps** (addressed):
- **Unique index**: Must change from `(tenant_id)` to `(tenant_id, provider_kind)` — embedded in Task 1
- **Migration backfill**: Existing LLM profiles default `provider_kind='llm'` — embedded in Task 1
- **Naming**: `provider_type` (existing) vs `provider_kind` (new) — documented distinction; `provider_type` = vendor name (openai/jina), `provider_kind` = category (llm/embedding/reranker)
- **Table name**: Keep `rag_llm_provider_profiles` (additive migration, no rename)
- **Readiness probes**: Kind-specific logic — embedding checks `/embeddings`, reranker checks `/rerank` — in Task 7
- **Circular dependency**: UUID resolution happens lazily, not at import time — in Task 10
- **Empty table fallback**: Dropdowns show legacy strings + "Create new profile" link when no profiles exist — in Task 16
- **Tenant isolation**: Profile lookup scoped to `tenant_id` — in Task 10

---

## Work Objectives

### Core Objective
Unify provider profile management across llm, embedding, and reranker kinds. Replace scattered hardcoded Jina-specific config fields with a single "Provider Selection" category where users pick from dropdowns populated by validated, kind-filtered provider profiles.

### Concrete Deliverables
- DB migration: `rag_llm_provider_profiles` extended with 5 new columns + rewritten unique index
- Backend: extended `/v1/llm-profiles` CRUD with kind-specific fields, validation, filtering
- Backend: profile resolution endpoint `/v1/provider-profiles/active?kind=X`
- Python: UUID resolution layer in `providers.py` + `core/embedder.py` + `core/reranker.py`
- Frontend: extended ProvidersPage with kind tabs + kind-specific form fields
- Frontend: ConfigPanel with renamed category, merged Embedding, dropdown rendering
- Frontend: AdminModelSetup deprecation banner

### Definition of Done
- [ ] `uv run pytest dashboard/backend/tests/test_llm_provider_profiles_api.py` → all tests pass (including new embedding/reranker tests)
- [ ] `uv run ruff check src/ dashboard/` → clean
- [ ] `uv run mypy src/` → clean
- [ ] Playwright: ConfigPanel shows "Provider Selection" with dropdowns populated from active profiles
- [ ] Playwright: ProvidersPage shows kind tabs (LLM | Embedding | Reranker) with full CRUD
- [ ] Playwright: AdminModelSetup shows deprecation banner for embedding/reranker groups
- [ ] CLI: `uv run thr retrieve "test"` works with both UUID and legacy string config

### Must Have
- DB migration with rewritten unique index `(tenant_id, provider_kind)`
- Backward compatibility: `"jina"` and `"local"` string values continue working
- Kind-aware CRUD validation (embeddings get `dimensions`, reranker gets `top_n`)
- Profile resolution layer that maps UUID → config at runtime (lazy, not import-time)
- ConfigPanel dropdowns populated from validated profiles
- AdminModelSetup deprecation banner

### Must NOT Have (Guardrails)
- **NO table rename**: `rag_llm_provider_profiles` name stays (additive migration)
- **NO parallel profile system**: Extend existing, don't duplicate
- **NO encryption changes**: `secret_ciphertext` mechanism unchanged
- **NO new Python dependencies**: no changes to pyproject.toml or uv.lock
- **NO ConfigPanel layout redesign**: Only rename "Jina AI", merge "Embedding". Layout stays.
- **NO AdminModelSetup removal**: Banner only; groups stay (deprecated, not deleted)
- **NO vector store/graph store profile support**: Those remain in read-only `/v1/providers` inventory
- **NO profile sharing, import, or export**
- **NO new monitoring dashboards**
- **NO config key changes beyond the three targeted fields** (`rag_embed_provider`, `rag_rerank_provider`, and category metadata for affected fields)

---

## Verification Strategy

> **ZERO HUMAN INTERVENTION** — ALL verification is agent-executed.

### Test Decision
- **Infrastructure exists**: YES (`dashboard/backend/tests/test_llm_provider_profiles_api.py`, ~25 tests, asyncpg mock pattern)
- **Automated tests**: TDD — extend `test_llm_provider_profiles_api.py` with contract tests for embedding/reranker profile CRUD, readiness probes, and activation BEFORE implementing backend routes
- **Framework**: pytest + pytest-asyncio (existing)

### QA Policy
Every task MUST include agent-executed QA scenarios.
Evidence saved to `.omo/evidence/task-{N}-{scenario-slug}.{ext}`.

- **API/Backend**: Bash (curl) — Send requests, assert status + response fields
- **DB**: Bash (psql) — Verify schema, indexes, data
- **Frontend/UI**: Playwright — Navigate, interact, assert DOM, screenshot
- **Python config**: Bash (uv run python) — Import, instantiate, verify resolution

---

## Execution Strategy

### Parallel Execution Waves

```
Wave 1 (Start Immediately — DB + types + migration):
├── Task 1: DB migration script + backfill [quick]
├── Task 2: TypeScript type definitions for extended profiles [quick]
├── Task 3: Python config fields for UUID-valued providers [quick]

Wave 2 (After Wave 1 — backend CRUD + resolution, MAX PARALLEL):
├── Task 4: Extend POST /v1/llm-profiles for kind-specific fields [unspecified-high]
├── Task 5: Extend GET /v1/llm-profiles with kind filter [quick]
├── Task 6: Extend PATCH /v1/llm-profiles/{id} for kind-specific fields [quick]
├── Task 7: Kind-aware readiness probes [unspecified-high]
├── Task 8: TDD contract tests for embedding/reranker CRUD [unspecified-high]
├── Task 9: GET /v1/provider-profiles/active?kind=X endpoint [quick]
├── Task 10: Python UUID resolution layer [deep]

Wave 3 (After Wave 2 — frontend ProvidersPage):
├── Task 11: ProvidersPage kind tabs/filter [visual-engineering]
├── Task 12: ProvidersPage kind-specific create/edit modal [visual-engineering]
├── Task 13: ProvidersPage kind-specific readiness display [visual-engineering]

Wave 4 (After Wave 3 — frontend ConfigPanel + AdminModelSetup):
├── Task 14: ConfigPanel category rename + Embedding merge [visual-engineering]
├── Task 15: ConfigPanel dropdown rendering in renderConfigInput [visual-engineering]
├── Task 16: ConfigPanel dropdown population from active profiles [visual-engineering]
├── Task 17: AdminModelSetup deprecation banner [quick]

Wave 5 (After Wave 4 — integration + verification):
├── Task 18: Backward compat verification (legacy strings) [quick]
├── Task 19: CSS: kind-specific form field styling [visual-engineering]
├── Task 20: End-to-end Playwright flow test [visual-engineering]

Wave FINAL (After ALL tasks — 4 parallel reviews):
├── Task F1: Plan compliance audit (oracle)
├── Task F2: Code quality review (unspecified-high)
├── Task F3: Real manual QA (unspecified-high)
└── Task F4: Scope fidelity check (deep)

Critical Path: Task 1 → Task 2 → Task 3 → Task 10 → Task 15 → Task 16 → Task 20 → F1–F4
Parallel Speedup: ~55% faster than sequential
Max Concurrent: 7 (Wave 2)
```

### Dependency Matrix

| Task | Blocked By | Blocks |
|------|-----------|--------|
| 1 | - | 2, 3, 4, 7 |
| 2 | 1 | 11, 12, 13 |
| 3 | 1 | 10 |
| 4 | 1 | 8, 9 |
| 5 | 1 | 11, 16 |
| 6 | 1 | - |
| 7 | 1 | 8 |
| 8 | 4, 7 | - |
| 9 | 4 | 16 |
| 10 | 3 | 18 |
| 11 | 2, 5 | 14, 16 |
| 12 | 2 | - |
| 13 | 2 | - |
| 14 | 11 | 15 |
| 15 | 14 | 20 |
| 16 | 5, 9, 11 | 20 |
| 17 | 14 | - |
| 18 | 10 | - |
| 19 | 12, 15 | 20 |
| 20 | 15, 16, 19 | F1-F4 |

### Agent Dispatch Summary

- **Wave 1**: 3 tasks — T1 → `quick`, T2 → `quick`, T3 → `quick`
- **Wave 2**: 7 tasks — T4 → `unspecified-high`, T5 → `quick`, T6 → `quick`, T7 → `unspecified-high`, T8 → `unspecified-high`, T9 → `quick`, T10 → `deep`
- **Wave 3**: 3 tasks — T11, T12, T13 → `visual-engineering`
- **Wave 4**: 4 tasks — T14, T15, T16 → `visual-engineering`, T17 → `quick`
- **Wave 5**: 3 tasks — T18 → `quick`, T19 → `visual-engineering`, T20 → `visual-engineering`
- **FINAL**: 4 tasks — F1 → `oracle`, F2 → `unspecified-high`, F3 → `unspecified-high`, F4 → `deep`

---

## TODOs

> Implementation + Test = ONE Task. Never separate.
> EVERY task MUST have: Recommended Agent Profile + Parallelization info + QA Scenarios.

- [x] 1. DB migration: extend `rag_llm_provider_profiles` with provider_kind + kind-specific columns

  **What to do**:
  - Add column `provider_kind TEXT NOT NULL DEFAULT 'llm'` (values: `llm`, `embedding`, `reranker`)
  - Add column `dimensions INTEGER` (nullable, for embedding profiles only)
  - Add column `task_query TEXT` (nullable, e.g. `"retrieval.query"`)
  - Add column `task_passage TEXT` (nullable, e.g. `"retrieval.passage"`)
  - Add column `top_n INTEGER` (nullable, for reranker profiles only)
  - Drop the existing unique index `rag_llm_provider_profiles_active_uq`
  - Create new unique index: `(tenant_id, provider_kind) WHERE is_active = TRUE AND deleted_at IS NULL`
  - Backfill: verify all existing rows have `provider_kind = 'llm'` (the DEFAULT ensures this)
  - Write migration as an idempotent SQL script in `database/schema.sql` (replace existing table definition with extended one)
  - Add a comment block documenting the change for future reference

  **Must NOT do**:
  - Do NOT rename the table (keep `rag_llm_provider_profiles`)
  - Do NOT change any existing column types or constraints
  - Do NOT add a migration framework dependency — use raw SQL

  **Recommended Agent Profile**:
  - **Category**: `quick`
    - Reason: Single SQL script, well-defined schema changes
  - **Skills**: none

  **Parallelization**:
  - **Can Run In Parallel**: YES
  - **Parallel Group**: Wave 1 (with Tasks 2, 3)
  - **Blocks**: Tasks 2, 3, 4, 7
  - **Blocked By**: None (can start immediately)

  **References**:
  - `database/schema.sql:382-413` — Current table definition to extend
  - `dashboard/backend/main.py:6395-7330` — LLM profile CRUD that reads from this table

  **Acceptance Criteria**:
  - [ ] Docker compose: `docker compose up -d` succeeds with new schema
  - [ ] `docker compose exec db psql -U raguser -d ragdb -c "SELECT column_name, data_type FROM information_schema.columns WHERE table_name='rag_llm_provider_profiles' AND column_name IN ('provider_kind','dimensions','task_query','task_passage','top_n');"` → 5 rows returned
  - [ ] `docker compose exec db psql -U raguser -d ragdb -c "SELECT indexdef FROM pg_indexes WHERE indexname='rag_llm_provider_profiles_active_uq';"` → Output contains both `tenant_id` AND `provider_kind`
  - [ ] `docker compose exec db psql -U raguser -d ragdb -c "SELECT COUNT(*) FROM rag_llm_provider_profiles WHERE provider_kind IS NULL;"` → count = 0

  **QA Scenarios**:

  ```
  Scenario: Migration runs cleanly on fresh DB
    Tool: Bash (docker compose)
    Preconditions: Docker not running or running with clean volumes
    Steps:
      1. docker compose down -v  (destroy existing volumes for clean state)
      2. docker compose up -d  (PostgreSQL starts, init script runs)
      3. docker compose exec db psql -U raguser -d ragdb -c "SELECT column_name FROM information_schema.columns WHERE table_name='rag_llm_provider_profiles' AND column_name IN ('provider_kind','dimensions','task_query','task_passage','top_n') ORDER BY column_name;"
    Expected Result: 5 rows: dimensions, provider_kind, task_passage, task_query, top_n
    Evidence: .omo/evidence/task-1-migration-fresh.txt

  Scenario: Migration is idempotent (re-run on existing DB)
    Tool: Bash (docker compose)
    Preconditions: DB already has the extended schema from scenario 1
    Steps:
      1. docker compose restart db  (restart triggers init script again)
      2. docker compose exec db psql -U raguser -d ragdb -c "SELECT column_name FROM information_schema.columns WHERE table_name='rag_llm_provider_profiles' AND column_name='provider_kind';"
    Expected Result: Column exists, no duplicate error. Container starts successfully.
    Evidence: .omo/evidence/task-1-migration-idempotent.txt
  ```

  **Commit**: YES (groups with Wave 1)
  - Message: `feat(db): add provider_kind and kind-specific columns to rag_llm_provider_profiles`
  - Files: `database/schema.sql`

- [x] 2. TypeScript type definitions for extended provider profiles

  **What to do**:
  - In `dashboard/frontend/src/types/index.ts`, extend `LlmProviderProfile` interface:
    - Add `provider_kind: 'llm' | 'embedding' | 'reranker'`
    - Add `dimensions?: number`
    - Add `task_query?: string`
    - Add `task_passage?: string`
    - Add `top_n?: number`
  - Add new type `ProviderKind = 'llm' | 'embedding' | 'reranker'`
  - In `dashboard/frontend/src/hooks/useApi.ts`, extend `ConfigItem` interface:
    - Add `options?: { value: string; label: string }[]`
  - Update `useLlmProfiles()` hook signatures to accept optional `kind?: ProviderKind` parameter for filtering

  **Must NOT do**:
  - Do NOT remove or rename `LlmProviderProfile` — extend it, keeping backward compat
  - Do NOT change the return shape of existing LLM-only API calls

  **Recommended Agent Profile**:
  - **Category**: `quick`
    - Reason: Type extension only, no runtime logic
  - **Skills**: none

  **Parallelization**:
  - **Can Run In Parallel**: YES
  - **Parallel Group**: Wave 1 (with Tasks 1, 3)
  - **Blocks**: Tasks 11, 12, 13
  - **Blocked By**: Task 1 (must know final column names)

  **References**:
  - `dashboard/frontend/src/types/index.ts:1-8` — Current `LlmProviderProfile` interface
  - `dashboard/frontend/src/hooks/useApi.ts:213-220` — Current `ConfigItem` interface
  - `dashboard/frontend/src/hooks/useApi.ts:538-601` — `useLlmProfiles()` hook

  **Acceptance Criteria**:
  - [ ] `tsc --noEmit` in `dashboard/frontend/` passes with no errors
  - [ ] `ConfigItem` has `options?: { value: string; label: string }[]`
  - [ ] `LlmProviderProfile` has `provider_kind`, `dimensions?`, `task_query?`, `task_passage?`, `top_n?`
  - [ ] `useLlmProfiles()` accepts optional `kind` parameter without breaking existing callers

  **QA Scenarios**:

  ```
  Scenario: TypeScript compilation passes after type changes
    Tool: Bash (npm)
    Preconditions: TypeScript config exists in dashboard/frontend/
    Steps:
      1. npx tsc --noEmit
    Expected Result: Exit code 0, no type errors
    Evidence: .omo/evidence/task-2-tsc.txt
  ```

  **Commit**: YES (groups with Wave 1)
  - Message: `feat(types): extend types for provider_kind and kind-specific profile fields`
  - Files: `dashboard/frontend/src/types/index.ts`, `dashboard/frontend/src/hooks/useApi.ts`

- [x] 3. Python config fields for UUID-valued provider selectors

  **What to do**:
  - In `src/triple_hybrid_rag/config.py`, update field descriptions for `rag_embed_provider` and `rag_rerank_provider`:
    - Document that they accept both legacy strings (`"jina"`, `"local"`) and UUIDs (e.g. `"550e8400-e29b-41d4-a716-446655440000"`)
    - Keep the default value as `"jina"` (backward compat)
  - Add a helper function `is_profile_uuid(value: str) -> bool` that detects UUID format (36-char with dashes)
  - Add a helper function `resolve_provider_config(uuid_or_legacy: str, kind: str) -> dict` stub that will be implemented in Task 10
  - No functional changes yet — just documentation + the detection helper

  **Must NOT do**:
  - Do NOT change default values (stay `"jina"`)
  - Do NOT remove legacy string support
  - Do NOT add database imports to config.py

  **Recommended Agent Profile**:
  - **Category**: `quick`
    - Reason: Documentation + simple helper function
  - **Skills**: none

  **Parallelization**:
  - **Can Run In Parallel**: YES
  - **Parallel Group**: Wave 1 (with Tasks 1, 2)
  - **Blocks**: Task 10
  - **Blocked By**: Task 1

  **References**:
  - `src/triple_hybrid_rag/config.py:119-126` — Current `rag_embed_provider` and `rag_rerank_provider` fields
  - `src/triple_hybrid_rag/core/embedder.py:35-49` — `get_embedder()` that dispatches on provider string
  - `src/triple_hybrid_rag/core/reranker.py:20-34` — `get_reranker()` that dispatches on provider string

  **Acceptance Criteria**:
  - [ ] `rag_embed_provider` field description mentions UUID support
  - [ ] `rag_rerank_provider` field description mentions UUID support
  - [ ] `is_profile_uuid("550e8400-e29b-41d4-a716-446655440000")` returns `True`
  - [ ] `is_profile_uuid("jina")` returns `False`
  - [ ] `uv run ruff check src/triple_hybrid_rag/config.py` → clean

  **QA Scenarios**:

  ```
  Scenario: is_profile_uuid correctly detects UUIDs and legacy strings
    Tool: Bash (uv run python)
    Steps:
      1. uv run python -c "
      from triple_hybrid_rag.config import is_profile_uuid
      assert is_profile_uuid('550e8400-e29b-41d4-a716-446655440000') == True
      assert is_profile_uuid('jina') == False
      assert is_profile_uuid('local') == False
      assert is_profile_uuid('') == False
      print('PASS')
      "
    Expected Result: PASS
    Evidence: .omo/evidence/task-3-uuid-detection.txt

  Scenario: Legacy string 'jina' still works with get_embedder
    Tool: Bash (uv run python)
    Steps:
      1. uv run python -c "
      from triple_hybrid_rag.config import RAGConfig
      from triple_hybrid_rag.core.embedder import get_embedder
      config = RAGConfig(rag_embed_provider='jina')
      embedder = get_embedder(config)
      print(f'PASS: {type(embedder).__name__}')
      "
    Expected Result: PASS: JinaEmbedder (no error)
    Evidence: .omo/evidence/task-3-legacy-jina.txt
  ```

  **Commit**: YES (groups with Wave 1)
  - Message: `feat(config): document UUID support for provider selectors, add uuid detection helper`
  - Files: `src/triple_hybrid_rag/config.py`

- [x] 4. Extend POST `/v1/llm-profiles` for kind-specific fields and validation

  **What to do**:
  - In `dashboard/backend/main.py`, modify the POST `/v1/llm-profiles` handler (line ~6458):
    - Accept new fields: `provider_kind` (required), `dimensions`, `task_query`, `task_passage`, `top_n`
    - Add kind-aware validation:
      - `provider_kind='llm'`: only allows LLM fields (unchanged behavior), rejects `dimensions`/`task_query`/`task_passage`/`top_n` with 422
      - `provider_kind='embedding'`: requires `dimensions` (integer, 256–4096), accepts optional `task_query`/`task_passage`
      - `provider_kind='reranker'`: accepts optional `top_n` (integer, 1–100)
    - Default `provider_kind` to `'llm'` for backward compat (existing callers without the field)
    - Store all kind-specific fields in the DB row alongside existing LLM fields
    - Encrypt `api_key` using existing `provider_secrets.encrypt_secret()` — no change to encryption
    - Return 201 with the full profile object including kind-specific fields
  - Add request model validation using Pydantic: `ProviderKind` enum, conditional validators per kind

  **Must NOT do**:
  - Do NOT break existing LLM profile creation (unchanged payloads must still work)
  - Do NOT change encryption mechanism
  - Do NOT change the response shape for LLM profiles (add fields only for non-LLM kinds)

  **Recommended Agent Profile**:
  - **Category**: `unspecified-high`
    - Reason: Backend route modification with validation logic, Pydantic models, DB writes
  - **Skills**: none

  **Parallelization**:
  - **Can Run In Parallel**: YES
  - **Parallel Group**: Wave 2 (with Tasks 5, 6, 7, 8, 9, 10)
  - **Blocks**: Tasks 8, 9
  - **Blocked By**: Task 1 (schema must exist)

  **References**:
  - `dashboard/backend/main.py:6458-6585` — Existing POST `/v1/llm-profiles` handler
  - `dashboard/backend/main.py:6498-6503` — API key encryption pattern
  - `dashboard/backend/tests/test_llm_provider_profiles_api.py` — Existing test patterns to follow

  **Acceptance Criteria**:
  - [ ] POST with `provider_kind='embedding'` and `dimensions=1024` → 201 with `dimensions: 1024` in response
  - [ ] POST with `provider_kind='reranker'` and `top_n=20` → 201 with `top_n: 20` in response
  - [ ] POST with `provider_kind='llm'` (no new fields) → 201 (unchanged behavior)
  - [ ] POST with `provider_kind='llm'` and `dimensions=1024` → 422 (rejected, wrong kind)
  - [ ] POST with `provider_kind='embedding'` and no `dimensions` → 422 (required field missing)

  **QA Scenarios**:

  ```
  Scenario: Create embedding profile with kind-specific fields
    Tool: Bash (curl)
    Preconditions: Backend running on port 8009, DB with new schema
    Steps:
      1. curl -s -X POST http://localhost:8009/v1/llm-profiles \
         -H "Content-Type: application/json" \
         -H "X-Tenant-ID: default" \
         -d '{"provider_kind":"embedding","display_name":"JinaV4","base_url":"https://api.jina.ai/v1","model":"jina-embeddings-v4","api_key":"test-key","dimensions":1024,"task_query":"retrieval.query","task_passage":"retrieval.passage"}'
      2. Parse JSON response, assert status code 201
      3. Assert response.provider_kind == "embedding"
      4. Assert response.dimensions == 1024
      5. Assert response.task_query == "retrieval.query"
    Expected Result: 201, all fields present and correct
    Failure Indicators: 422, 500, or missing fields
    Evidence: .omo/evidence/task-4-create-embedding.json

  Scenario: Reject LLM profile with embedding-specific fields
    Tool: Bash (curl)
    Preconditions: Backend running
    Steps:
      1. curl -s -X POST http://localhost:8009/v1/llm-profiles \
         -H "Content-Type: application/json" \
         -H "X-Tenant-ID: default" \
         -d '{"provider_kind":"llm","display_name":"BadLLM","model":"gpt-4o","dimensions":1024}'
      2. Assert status code 422
      3. Assert response contains error about dimensions not valid for kind=llm
    Expected Result: 422 with field-level validation error
    Evidence: .omo/evidence/task-4-validation-reject.json
  ```

  **Commit**: YES (groups with Wave 2)
  - Message: `feat(api): extend POST /v1/llm-profiles for embedding/reranker kinds with validation`
  - Files: `dashboard/backend/main.py`

- [x] 5. Extend GET `/v1/llm-profiles` with kind filter parameter

  **What to do**:
  - Add optional query parameter `kind` (values: `llm`, `embedding`, `reranker`) to the GET handler
  - When `kind` is provided, add `WHERE provider_kind = $1` to the SQL query
  - When `kind` is omitted, return all profiles (unchanged behavior — backward compat)
  - Ensure kind-specific fields are included in the response for matching profiles
  - Return empty array `[]` when no profiles match the kind filter (not an error)

  **Must NOT do**:
  - Do NOT change the response shape for existing callers (no `kind` param) — all fields remain
  - Do NOT break the `_build_catalog()` function that generates preset catalog entries

  **Recommended Agent Profile**:
  - **Category**: `quick`
    - Reason: Single query parameter + SQL WHERE clause addition
  - **Skills**: none

  **Parallelization**:
  - **Can Run In Parallel**: YES
  - **Parallel Group**: Wave 2 (with Tasks 4, 6, 7, 8, 9, 10)
  - **Blocks**: Tasks 11, 16
  - **Blocked By**: Task 1 (schema must exist)

  **References**:
  - `dashboard/backend/main.py:6395-6455` — Existing GET `/v1/llm-profiles` handler
  - `dashboard/backend/main.py:6418` — Current SELECT query to extend

  **Acceptance Criteria**:
  - [ ] `GET /v1/llm-profiles?kind=embedding` returns only profiles where `provider_kind='embedding'`
  - [ ] `GET /v1/llm-profiles?kind=reranker` returns only reranker profiles
  - [ ] `GET /v1/llm-profiles?kind=llm` returns only LLM profiles (backward compat)
  - [ ] `GET /v1/llm-profiles` (no filter) returns all profiles (unchanged behavior)
  - [ ] `GET /v1/llm-profiles?kind=embedding` returns `[]` when no embedding profiles exist (not 404)

  **QA Scenarios**:

  ```
  Scenario: Filter profiles by kind after creating one of each
    Tool: Bash (curl)
    Preconditions: At least one embedding profile and one LLM profile exist (from Task 4)
    Steps:
      1. curl -s "http://localhost:8009/v1/llm-profiles?kind=embedding" -H "X-Tenant-ID: default" | python3 -c "import sys,json; profiles=json.load(sys.stdin); assert all(p['provider_kind']=='embedding' for p in profiles); print(f'PASS: {len(profiles)} embedding')"
      2. curl -s "http://localhost:8009/v1/llm-profiles?kind=llm" -H "X-Tenant-ID: default" | python3 -c "import sys,json; profiles=json.load(sys.stdin); assert all(p['provider_kind']=='llm' for p in profiles); print(f'PASS: {len(profiles)} llm')"
    Expected Result: Both commands print PASS
    Evidence: .omo/evidence/task-5-kind-filter.txt
  ```

  **Commit**: YES (groups with Wave 2)
  - Message: `feat(api): add kind filter parameter to GET /v1/llm-profiles`
  - Files: `dashboard/backend/main.py`

- [x] 6. Extend PATCH `/v1/llm-profiles/{id}` for kind-specific fields

  **What to do**:
  - Accept kind-specific fields (`dimensions`, `task_query`, `task_passage`, `top_n`) in PATCH payload
  - Validate that updated fields are compatible with the profile's existing `provider_kind`:
    - LLM profile: reject if `dimensions`/`task_query`/`task_passage`/`top_n` are in payload
    - Embedding profile: accept `dimensions`/`task_query`/`task_passage`
    - Reranker profile: accept `top_n`
  - Build dynamic UPDATE query: only SET columns that are present in payload
  - Support clearing optional fields by sending `null` (e.g., `"task_query": null`)
  - Keep existing `clear_api_key` logic unchanged

  **Must NOT do**:
  - Do NOT allow changing `provider_kind` via PATCH (immutable after creation)
  - Do NOT break existing PATCH behavior for LLM profiles

  **Recommended Agent Profile**:
  - **Category**: `quick`
    - Reason: Extension of existing PATCH handler with kind-aware validation
  - **Skills**: none

  **Parallelization**:
  - **Can Run In Parallel**: YES
  - **Parallel Group**: Wave 2 (with Tasks 4, 5, 7, 8, 9, 10)
  - **Blocks**: None
  - **Blocked By**: Task 1 (schema must exist)

  **References**:
  - `dashboard/backend/main.py:6641-6835` — Existing PATCH `/v1/llm-profiles/{id}` handler
  - `dashboard/backend/main.py:6703-6712` — Current dynamic UPDATE building pattern

  **Acceptance Criteria**:
  - [ ] PATCH embedding profile: `{"dimensions": 2048}` → 200, dimensions updated to 2048
  - [ ] PATCH LLM profile: `{"dimensions": 1024}` → 422 (field not valid for kind=llm)
  - [ ] PATCH embedding profile: `{"task_query": null}` → 200, task_query cleared
  - [ ] PATCH any profile: `{"provider_kind": "embedding"}` → 422 (immutable field)

  **QA Scenarios**:

  ```
  Scenario: Update embedding profile dimensions
    Tool: Bash (curl)
    Preconditions: Embedding profile created from Task 4 scenario 1
    Steps:
      1. PROFILE_ID=$(curl -s "http://localhost:8009/v1/llm-profiles?kind=embedding" -H "X-Tenant-ID: default" | python3 -c "import sys,json; print(json.load(sys.stdin)[0]['id'])")
      2. curl -s -X PATCH "http://localhost:8009/v1/llm-profiles/$PROFILE_ID" \
         -H "Content-Type: application/json" \
         -H "X-Tenant-ID: default" \
         -d '{"dimensions": 2048}' | python3 -c "import sys,json; d=json.load(sys.stdin); assert d['dimensions']==2048; print('PASS')"
    Expected Result: PASS
    Evidence: .omo/evidence/task-6-patch-dimensions.txt
  ```

  **Commit**: YES (groups with Wave 2)
  - Message: `feat(api): extend PATCH /v1/llm-profiles/{id} for kind-specific field updates`
  - Files: `dashboard/backend/main.py`

- [x] 7. Kind-aware readiness probes for embedding and reranker profiles

  **What to do**:
  - In `POST /v1/llm-profiles/{id}/readiness` handler (line ~6895), add kind-specific probe logic:
    - `provider_kind='llm'`: existing logic (chat completions probe, unchanged)
    - `provider_kind='embedding'`: probe `{base_url}/embeddings` with a test text, verify response contains `data[0].embedding` with correct `dimensions`
    - `provider_kind='reranker'`: probe `{base_url}/rerank` with test query+documents, verify response contains `results` with `relevance_score`
  - Each probe follows the same 7-gate pattern: Configured → PolicyAllowed → EndpointSafe → Reachable → Authenticated → ModelCompatible → Ready
  - Embedding probe: validate that the returned vector dimension matches `profile.dimensions` (DimensionCompatible gate)
  - Reranker probe: validate that the response contains `results` array (ModelCompatible gate)
  - Keep network safety rules: loopback-only for local providers, allowlisted hosts for external

  **Must NOT do**:
  - Do NOT change LLM readiness probe behavior
  - Do NOT add new network allowlist entries for Jina without explicit approval
  - Do NOT make blocking synchronous HTTP calls (use httpx.AsyncClient)

  **Recommended Agent Profile**:
  - **Category**: `unspecified-high`
    - Reason: New probe logic for two provider kinds, network safety rules, dimension validation
  - **Skills**: none

  **Parallelization**:
  - **Can Run In Parallel**: YES
  - **Parallel Group**: Wave 2 (with Tasks 4, 5, 6, 8, 9, 10)
  - **Blocks**: Task 8 (tests need readiness probes to exist)
  - **Blocked By**: Task 1 (schema must exist)

  **References**:
  - `dashboard/backend/main.py:6895-7158` — Existing readiness probe handler
  - `dashboard/backend/main.py:4328-4380` — `/v1/providers/readiness` generic probe pattern
  - `dashboard/backend/main.py:6940-6968` — Current network safety enforcement

  **Acceptance Criteria**:
  - [ ] Readiness check on embedding profile with valid Jina key → returns `ready: true`, condition `DimensionsCompatible: true`
  - [ ] Readiness check on embedding profile with invalid key → returns `ready: false`, condition `Authenticated: false`
  - [ ] Readiness check on reranker profile with valid key → returns `ready: true`
  - [ ] Readiness check on LLM profile → unchanged behavior

  **QA Scenarios**:

  ```
  Scenario: Embedding readiness probe validates dimensions
    Tool: Bash (curl)
    Preconditions: Embedding profile with Jina API key set, dimensions=1024
    Steps:
      1. PROFILE_ID=$(get embedding profile id from Task 4)
      2. curl -s -X POST "http://localhost:8009/v1/llm-profiles/$PROFILE_ID/readiness" \
         -H "Content-Type: application/json" \
         -H "X-Tenant-ID: default" \
         | python3 -c "import sys,json; d=json.load(sys.stdin); print(json.dumps(d['conditions'], indent=2))"
      3. Assert conditions include "DimensionsCompatible"
    Expected Result: Conditions show DimensionsCompatible status (true or false depending on API key)
    Failure Indicators: Error 500, missing DimensionsCompatible condition
    Evidence: .omo/evidence/task-7-embedding-readiness.json
  ```

  **Commit**: YES (groups with Wave 2)
  - Message: `feat(api): add kind-aware readiness probes for embedding and reranker profiles`
  - Files: `dashboard/backend/main.py`

- [x] 8. TDD contract tests for embedding/reranker profile CRUD and readiness probes

  **What to do**:
  - In `dashboard/backend/tests/test_llm_provider_profiles_api.py`, add new test classes:
    - `TestEmbeddingProfileCRUD`: test create, read, update, delete of embedding profiles with kind-specific fields
    - `TestRerankerProfileCRUD`: same for reranker profiles
    - `TestKindAwareValidation`: test that LLM profiles reject embedding fields, embedding profiles require dimensions, etc.
    - `TestKindFilteredListing`: test `GET /v1/llm-profiles?kind=X` filtering
    - `TestEmbeddingReadinessProbe`: test readiness probe with mocked `/embeddings` endpoint
    - `TestRerankerReadinessProbe`: test readiness probe with mocked `/rerank` endpoint
  - Follow existing test patterns: `@pytest.fixture` for mock asyncpg pool, `AsyncMock` for HTTP clients
  - Write tests BEFORE implementing routes (TDD — they should fail initially)
  - Each test must verify both happy path and error cases (invalid kind, missing required fields, kind/field mismatch)
  - Target: minimum 15 new test cases across the new classes

  **Must NOT do**:
  - Do NOT remove or modify existing LLM profile tests
  - Do NOT make real network calls — mock all HTTP clients

  **Recommended Agent Profile**:
  - **Category**: `unspecified-high`
    - Reason: Significant test writing across multiple classes, TDD pattern requires understanding of routes before they exist
  - **Skills**: none

  **Parallelization**:
  - **Can Run In Parallel**: YES
  - **Parallel Group**: Wave 2 (with Tasks 4, 5, 6, 7, 9, 10)
  - **Blocks**: None
  - **Blocked By**: Tasks 4, 7 (need route shapes and readiness probe logic defined)

  **References**:
  - `dashboard/backend/tests/test_llm_provider_profiles_api.py` — Existing test patterns (mock pool, AsyncMock, fixtures)
  - `dashboard/backend/tests/test_provider_config_api.py` — Provider config test patterns

  **Acceptance Criteria**:
  - [ ] `uv run pytest dashboard/backend/tests/test_llm_provider_profiles_api.py -v -k "embedding"` → all embedding tests pass
  - [ ] `uv run pytest dashboard/backend/tests/test_llm_provider_profiles_api.py -v -k "reranker"` → all reranker tests pass
  - [ ] `uv run pytest dashboard/backend/tests/test_llm_provider_profiles_api.py -v` → all existing + new tests pass
  - [ ] Test coverage includes: create, read, list (filtered), update, delete, readiness per kind

  **QA Scenarios**:

  ```
  Scenario: TDD tests fail before routes are implemented (confirming TDD cycle)
    Tool: Bash (pytest)
    Preconditions: Tests written, routes NOT yet implemented
    Steps:
      1. uv run pytest dashboard/backend/tests/test_llm_provider_profiles_api.py -v -k "embedding" 2>&1 | tail -5
    Expected Result: Tests fail with 4xx or assertion errors (not ImportError or syntax errors)
    Failure Indicators: Tests pass (routes already exist — not true TDD)
    Evidence: .omo/evidence/task-8-tdd-fail.txt

  Scenario: All tests pass after routes are implemented
    Tool: Bash (pytest)
    Preconditions: All Wave 2 tasks (4-7, 9-10) implemented
    Steps:
      1. uv run pytest dashboard/backend/tests/test_llm_provider_profiles_api.py -v
      2. Count passed tests
    Expected Result: ALL tests pass (0 failures, 0 errors)
    Evidence: .omo/evidence/task-8-tests-pass.txt
  ```

  **Commit**: YES (groups with Wave 2)
  - Message: `test(api): add TDD contract tests for embedding/reranker profile CRUD and readiness`
  - Files: `dashboard/backend/tests/test_llm_provider_profiles_api.py`

- [x] 9. Add `GET /v1/provider-profiles/active` endpoint for dropdown population

  **What to do**:
  - Create new endpoint `GET /v1/provider-profiles/active` with required query parameter `kind` (`llm` | `embedding` | `reranker`)
  - Query `rag_llm_provider_profiles` where `provider_kind = $1 AND is_active = TRUE AND deleted_at IS NULL`
  - Return lightweight profile objects: `id`, `display_name`, `provider_kind`, `model`, `readiness_status`
  - `readiness_status` must be `"ready"` for the profile to appear (filter in SQL or in Python — SQL preferred for performance)
  - When no active ready profiles exist for the kind, return `[]` (empty array)
  - Add to the response a `legacy_options` field: `[{value: "jina", label: "Jina AI (legacy)"}, {value: "local", label: "Local (legacy)"}]` — these are always available as fallback
  - This endpoint is consumed by the ConfigPanel dropdowns in Task 16

  **Must NOT do**:
  - Do NOT return redacted or encrypted fields — this is a read-only list endpoint, not a secret-bearing one
  - Do NOT return `api_key`, `secret_ciphertext`, or `has_api_key` in this endpoint
  - Do NOT require tenant admin privileges — standard tenant access is fine

  **Recommended Agent Profile**:
  - **Category**: `quick`
    - Reason: Simple read-only endpoint with SQL query
  - **Skills**: none

  **Parallelization**:
  - **Can Run In Parallel**: YES
  - **Parallel Group**: Wave 2 (with Tasks 4, 5, 6, 7, 8, 10)
  - **Blocks**: Task 16
  - **Blocked By**: Task 4 (profiles need to exist)

  **References**:
  - `dashboard/backend/main.py:4182-4186` — `/v1/providers` inventory endpoint pattern
  - `dashboard/backend/main.py:6395-6418` — Existing LLM profile listing query pattern

  **Acceptance Criteria**:
  - [ ] `GET /v1/provider-profiles/active?kind=embedding` with active ready embedding profiles → returns array with `id`, `display_name`, `provider_kind`, `model`, `readiness_status`
  - [ ] `GET /v1/provider-profiles/active?kind=embedding` with no profiles → returns `[]`
  - [ ] Response includes `legacy_options` with `"jina"` and `"local"` entries
  - [ ] Response does NOT include `api_key`, `secret_ciphertext`, or `has_api_key`

  **QA Scenarios**:

  ```
  Scenario: Active profiles endpoint returns ready profiles for the requested kind
    Tool: Bash (curl)
    Preconditions: At least one active, readiness-checked embedding profile
    Steps:
      1. curl -s "http://localhost:8009/v1/provider-profiles/active?kind=embedding" -H "X-Tenant-ID: default" | python3 -c "
      import sys,json
      d=json.load(sys.stdin)
      assert 'profiles' in d
      assert 'legacy_options' in d
      for p in d['profiles']:
          assert 'api_key' not in p
          assert p['readiness_status'] == 'ready'
      print(f'PASS: {len(d[\"profiles\"])} profiles, legacy options: {d[\"legacy_options\"]}')
      "
    Expected Result: PASS with profile count and legacy options
    Evidence: .omo/evidence/task-9-active-profiles.json
  ```

  **Commit**: YES (groups with Wave 2)
  - Message: `feat(api): add GET /v1/provider-profiles/active endpoint with kind filter for dropdowns`
  - Files: `dashboard/backend/main.py`

- [x] 10. Python UUID resolution layer for provider profiles

  **What to do**:
  - In `src/triple_hybrid_rag/providers.py`, add function `resolve_profile_uuid(uuid_or_legacy: str, kind: str, config: RAGConfig) -> dict`:
    - If value is a legacy string (`"jina"`, `"local"`): return legacy config dict (existing behavior)
    - If value is a UUID: query `rag_llm_provider_profiles` for `id = uuid AND provider_kind = kind AND is_active = TRUE AND deleted_at IS NULL AND readiness_status = 'ready'`
    - If profile found: return dict with `api_key`, `api_base` (from `base_url`), `model`, `dimensions`, `task_query`, `task_passage`, `top_n`
    - If profile NOT found (invalid UUID, deleted, inactive, or not ready): log warning, fall back to default provider for that kind (`"jina"` for embedding/reranker if JINA_API_KEY is set, else `"local"`)
    - **Lazy initialization**: do NOT query DB at import time. Resolution happens on first call to `get_embedder()` / `get_reranker()`, using the app's async DB pool
  - In `src/triple_hybrid_rag/core/embedder.py`, modify `get_embedder()`:
    - Call `resolve_profile_uuid(config.rag_embed_provider, 'embedding', config)` to get resolved config
    - Pass resolved fields (`api_key`, `api_base`, `model`, `dimensions`, `task_query`, `task_passage`) to `JinaEmbedder()` constructor instead of reading from `RAGConfig` directly
    - When profile-based values are available, they override the corresponding `jina_embed_*` config fields
  - In `src/triple_hybrid_rag/core/reranker.py`, modify `get_reranker()`:
    - Same pattern for reranker: resolve profile, override `jina_rerank_*` fields
  - **Fallback chain**: profile UUID → legacy string → default provider (jina if KEY set, else local)

  **Must NOT do**:
  - Do NOT import asyncpg or any async DB driver at module level (lazy import only)
  - Do NOT break the sync `get_embedder(config)` interface — resolution must work synchronously or with a sync DB lookup
  - Do NOT create circular imports (config.py ↔ providers.py ↔ embedder.py)
  - Do NOT change the behavior when `rag_embed_provider` is a legacy string

  **Recommended Agent Profile**:
  - **Category**: `deep`
    - Reason: Complex resolution layer spanning config, providers, embedder, reranker. Lazy DB access pattern, fallback chain, override semantics
  - **Skills**: none

  **Parallelization**:
  - **Can Run In Parallel**: NO (sequential within Wave 2)
  - **Parallel Group**: Wave 2 (after Task 3)
  - **Blocks**: Task 18
  - **Blocked By**: Task 3 (uuid detection helper + field documentation)

  **References**:
  - `src/triple_hybrid_rag/config.py:69-126` — All Jina config fields that get overridden by profile
  - `src/triple_hybrid_rag/core/embedder.py:35-58` — `get_embedder()` and `JinaEmbedder.__init__()`
  - `src/triple_hybrid_rag/core/reranker.py:20-40` — `get_reranker()` and `JinaReranker.__init__()`
  - `src/triple_hybrid_rag/providers.py` — Provider factory patterns
  - `database/schema.sql:382-413` — Table schema for profile lookup

  **Acceptance Criteria**:
  - [ ] `RAGConfig(rag_embed_provider='jina')` → `get_embedder()` returns `JinaEmbedder` (legacy works)
  - [ ] `RAGConfig(rag_embed_provider='local')` → `get_embedder()` returns `MultimodalEmbedder` (legacy works)
  - [ ] Invalid UUID → falls back to default provider (log warning, no crash)
  - [ ] Profile with `readiness_status != 'ready'` → falls back to default
  - [ ] Profile with `deleted_at IS NOT NULL` → falls back to default
  - [ ] Cross-tenant UUID → falls back to default (tenant scoping)

  **QA Scenarios**:

  ```
  Scenario: Legacy string 'jina' continues working after UUID layer added
    Tool: Bash (uv run python)
    Steps:
      1. uv run python -c "
      from triple_hybrid_rag.config import RAGConfig
      from triple_hybrid_rag.core.embedder import get_embedder
      config = RAGConfig(rag_embed_provider='jina')
      embedder = get_embedder(config)
      print(f'PASS: {type(embedder).__name__}')
      "
    Expected Result: PASS: JinaEmbedder
    Evidence: .omo/evidence/task-10-legacy-works.txt

  Scenario: Invalid UUID falls back gracefully
    Tool: Bash (uv run python)
    Steps:
      1. uv run python -c "
      from triple_hybrid_rag.config import RAGConfig
      from triple_hybrid_rag.core.embedder import get_embedder
      config = RAGConfig(rag_embed_provider='00000000-0000-0000-0000-000000000000')
      embedder = get_embedder(config)  # should not raise
      print(f'PASS: resolved to {type(embedder).__name__} (with warning)')
      "
    Expected Result: PASS, no exception, embedder resolved to a valid type
    Evidence: .omo/evidence/task-10-invalid-uuid.txt
  ```

  **Commit**: YES (groups with Wave 2)
  - Message: `feat(py): add UUID-based provider profile resolution with legacy fallback`
  - Files: `src/triple_hybrid_rag/providers.py`, `src/triple_hybrid_rag/core/embedder.py`, `src/triple_hybrid_rag/core/reranker.py`

- [x] 11. ProvidersPage: add provider_kind tabs/filter

  **What to do**:
  - In `dashboard/frontend/src/components/ProvidersPage.tsx`:
    - Add a tab bar above the profile list: **LLM** | **Embedding** | **Reranker**
    - Each tab filters profiles by `provider_kind`
    - Default tab: LLM (backward compat — existing users see LLM profiles first)
    - Active tab highlighted with accent color (match existing design system)
    - When switching tabs, re-fetch profiles with `useLlmProfiles(kind)` hook (Task 2 added the `kind` parameter)
    - Display count badge on each tab: "LLM (3)" | "Embedding (1)" | "Reranker (0)"
  - Update the profile list rendering to show `provider_kind` badge/icon next to each profile card
  - The "Add Profile" button should open the modal with the current tab's kind pre-selected

  **Must NOT do**:
  - Do NOT change the existing profile card design (keep display_name, model, readiness badge layout)
  - Do NOT break the activate/deactivate flow

  **Recommended Agent Profile**:
  - **Category**: `visual-engineering`
    - Reason: UI component with tabs, count badges, kind-based filtering, state management
  - **Skills**: [`playwright`]
    - `playwright`: Verify tab switching and filtering in browser

  **Parallelization**:
  - **Can Run In Parallel**: YES
  - **Parallel Group**: Wave 3 (with Tasks 12, 13)
  - **Blocks**: Tasks 14, 16
  - **Blocked By**: Tasks 2 (types), 5 (kind filter endpoint)

  **References**:
  - `dashboard/frontend/src/components/ProvidersPage.tsx` — Full component to modify (790 lines)
  - `dashboard/frontend/src/components/ProvidersPage.tsx:646` — Existing `<select>` pattern for preset catalog
  - `dashboard/frontend/src/hooks/useApi.ts:538-601` — `useLlmProfiles()` hook with new `kind` param

  **Acceptance Criteria**:
  - [ ] Three tabs visible: LLM, Embedding, Reranker
  - [ ] Clicking Embedding tab shows only `provider_kind='embedding'` profiles
  - [ ] Each tab shows count badge with correct number
  - [ ] Default tab is LLM (backward compat)
  - [ ] "Add Profile" button pre-selects current tab's kind

  **QA Scenarios**:

  ```
  Scenario: Tab switching filters profiles by kind
    Tool: Playwright
    Preconditions: At least one LLM profile and one embedding profile in DB
    Steps:
      1. await page.goto('https://localhost:5173/providers')
      2. await page.waitForSelector('[data-testid="kind-tab-llm"]')
      3. Click LLM tab → verify only LLM profiles visible
      4. Click Embedding tab → verify only embedding profiles visible
      5. Take screenshot of each state
    Expected Result: Each tab shows only matching profiles, count badges are correct
    Failure Indicators: Mixed profiles, wrong counts, HTTP errors
    Evidence: .omo/evidence/task-11-tab-llm.png, .omo/evidence/task-11-tab-embedding.png
  ```

  **Commit**: YES (groups with Wave 3)
  - Message: `feat(ui): add provider kind tabs to Providers page`
  - Files: `dashboard/frontend/src/components/ProvidersPage.tsx`

- [x] 12. ProvidersPage: kind-specific fields in create/edit modal

  **What to do**:
  - Modify the create/edit modal in `ProvidersPage.tsx`:
    - Add a `provider_kind` selector at the top of the form (required, defaults to current tab)
    - When `provider_kind='embedding'`: show `dimensions` (number input, 256-4096), `task_query` (text), `task_passage` (text) fields
    - When `provider_kind='reranker'`: show `top_n` (number input, 1-100) field
    - When `provider_kind='llm'`: show existing fields only (unchanged)
    - Switching `provider_kind` hides/shows the appropriate fields dynamically
    - Existing fields (`display_name`, `base_url`, `model`, `api_key`) appear for all kinds
  - Update the form state type to include kind-specific fields
  - Update the API call to include kind-specific fields in the POST/PATCH payload
  - Add form validation: `dimensions` required for embedding, numeric range checks

  **Must NOT do**:
  - Do NOT change the modal layout structure (keep existing card design)
  - Do NOT change the API key field (masked password input, show/hide toggle)

  **Recommended Agent Profile**:
  - **Category**: `visual-engineering`
    - Reason: Dynamic form with conditional fields, validation, state management
  - **Skills**: [`playwright`]
    - `playwright`: Verify form field visibility and validation

  **Parallelization**:
  - **Can Run In Parallel**: YES
  - **Parallel Group**: Wave 3 (with Tasks 11, 13)
  - **Blocks**: Task 19 (CSS styling of kind-specific fields)
  - **Blocked By**: Task 2 (types must exist)

  **References**:
  - `dashboard/frontend/src/components/ProvidersPage.tsx:440-570` — Existing create/edit modal implementation
  - `dashboard/frontend/src/components/ProvidersPage.tsx:150-200` — Form state management pattern

  **Acceptance Criteria**:
  - [ ] Creating embedding profile: `dimensions` field visible and required, `top_n` hidden
  - [ ] Creating reranker profile: `top_n` field visible, `dimensions` hidden
  - [ ] Creating LLM profile: no kind-specific fields visible (unchanged)
  - [ ] Switching kind in dropdown hides/shows appropriate fields
  - [ ] Form submits with correct fields per kind (verify via network tab)

  **QA Scenarios**:

  ```
  Scenario: Embedding form shows dimensions but not top_n
    Tool: Playwright
    Steps:
      1. Navigate to Providers page, Embedding tab
      2. Click "Add Profile"
      3. Assert: `dimensions` input visible, `top_n` input NOT visible
      4. Fill in required embedding fields
      5. Submit → verify 201 response with provider_kind='embedding'
    Expected Result: Correct fields shown, successful creation
    Evidence: .omo/evidence/task-12-embedding-form.png
  ```

  **Commit**: YES (groups with Wave 3)
  - Message: `feat(ui): add kind-specific fields to provider create/edit modal`
  - Files: `dashboard/frontend/src/components/ProvidersPage.tsx`

- [x] 13. ProvidersPage: kind-specific readiness status display

  **What to do**:
  - Update the profile card readiness badge to show kind-specific details:
    - For embedding profiles: show dimension count (e.g., "1024d ✓") alongside readiness status
    - For reranker profiles: show top_n (e.g., "top 20 ✓") alongside readiness status
    - For LLM profiles: unchanged display
  - In the readiness check results modal (after clicking "Check Readiness"):
    - Embedding: show dimension compatibility check result
    - Reranker: show model compatibility check result
  - Add a subtle icon/badge for each `provider_kind` on the profile card (🧠 LLM, 🔢 Embedding, 📊 Reranker)

  **Must NOT do**:
  - Do NOT change the readiness check lifecycle (7-gate progression stays)
  - Do NOT add new API calls — use existing readiness response fields

  **Recommended Agent Profile**:
  - **Category**: `visual-engineering`
    - Reason: UI enhancement of existing readiness display with kind-specific details
  - **Skills**: [`playwright`]
    - `playwright`: Verify kind-specific details in the rendered UI

  **Parallelization**:
  - **Can Run In Parallel**: YES
  - **Parallel Group**: Wave 3 (with Tasks 11, 12)
  - **Blocks**: None
  - **Blocked By**: Task 2 (types must exist)

  **References**:
  - `dashboard/frontend/src/components/ProvidersPage.tsx:280-350` — Existing profile card rendering with readiness badge
  - `dashboard/frontend/src/components/ProvidersPage.tsx:370-420` — Readiness check results modal

  **Acceptance Criteria**:
  - [ ] Embedding profile card shows dimensions if set (e.g., "1024d ✓")
  - [ ] Reranker profile card shows top_n if set (e.g., "top 20 ✓")
  - [ ] LLM profile card unchanged
  - [ ] Readiness results modal shows kind-specific conditions

  **QA Scenarios**:

  ```
  Scenario: Embedding profile card displays dimension count
    Tool: Playwright
    Preconditions: Embedding profile with dimensions=1024 created and readiness checked
    Steps:
      1. Navigate to Providers → Embedding tab
      2. Take screenshot of profile card
      3. Assert card text contains "1024d" or similar dimension display
    Expected Result: Dimension info visible on the profile card
    Evidence: .omo/evidence/task-13-embedding-card.png
  ```

  **Commit**: YES (groups with Wave 3)
  - Message: `feat(ui): show kind-specific details in provider readiness display`
  - Files: `dashboard/frontend/src/components/ProvidersPage.tsx`

- [x] 14. ConfigPanel: rename "Jina AI" category → "Provider Selection", merge "Embedding" category

  **What to do**:
  - In `dashboard/backend/main.py`, in `get_config_metadata()` (line ~630):
    - Change `"category": "Jina AI"` to `"category": "Provider Selection"` for all 6 Jina AI fields (lines 703-706)
    - Change `"category": "Embedding"` to `"category": "Provider Selection"` for all 4 Embedding fields (lines 695-698)
    - Remove the `"Embedding"` category entirely (no fields should reference it)
  - In `dashboard/frontend/src/components/ConfigPanel.tsx`:
    - Update `categoryIcons` map: rename `"Jina AI"` key to `"Provider Selection"` (line 100-106), remove `"Embedding"` key
    - The `getCategorizedItems()` function at line 214-226 automatically picks up the new category names from the API response — no code changes needed there
  - Verify that `GET /api/config` returns `"Provider Selection"` in the `categories` array and no `"Jina AI"` or `"Embedding"` appear

  **Must NOT do**:
  - Do NOT remove or rename any config keys — only change their `category` metadata
  - Do NOT change any other category names
  - Do NOT change the field types or descriptions

  **Recommended Agent Profile**:
  - **Category**: `visual-engineering`
    - Reason: Frontend icon map update + backend metadata change — visual/config work
  - **Skills**: [`playwright`]
    - `playwright`: Verify category appears correctly in ConfigPanel sidebar

  **Parallelization**:
  - **Can Run In Parallel**: NO (must go after ConfigPanel structure understood)
  - **Parallel Group**: Wave 4 (sequential prep for Tasks 15, 16, 17)
  - **Blocks**: Tasks 15, 17
  - **Blocked By**: Task 11 (providers page must be ready first)

  **References**:
  - `dashboard/backend/main.py:694-706` — Embedding + Jina AI category definitions
  - `dashboard/frontend/src/components/ConfigPanel.tsx:100-106` — `categoryIcons` map
  - `dashboard/frontend/src/components/ConfigPanel.tsx:214-226` — `getCategorizedItems()`

  **Acceptance Criteria**:
  - [ ] `GET /api/config` returns `"Provider Selection"` in categories array
  - [ ] `GET /api/config` does NOT return `"Jina AI"` or `"Embedding"` in categories array
  - [ ] ConfigPanel sidebar shows "Provider Selection" icon/label
  - [ ] All 10 fields (6 former Jina AI + 4 former Embedding) appear under "Provider Selection"
  - [ ] No orphaned fields (all config items have a valid category)

  **QA Scenarios**:

  ```
  Scenario: ConfigPanel shows "Provider Selection" not "Jina AI"
    Tool: Playwright
    Steps:
      1. await page.goto('https://localhost:5173/config')
      2. await page.waitForSelector('[data-category="Provider Selection"]')
      3. Take screenshot of category sidebar
      4. Assert: "Provider Selection" visible, "Jina AI" NOT visible, "Embedding" NOT visible in sidebar
    Expected Result: Category renamed, old names absent
    Evidence: .omo/evidence/task-14-category-renamed.png
  ```

  **Commit**: YES (groups with Wave 4)
  - Message: `feat(ui): rename Jina AI to Provider Selection, merge Embedding category`
  - Files: `dashboard/backend/main.py`, `dashboard/frontend/src/components/ConfigPanel.tsx`

- [x] 15. ConfigPanel: add dropdown/select rendering in renderConfigInput

  **What to do**:
  - In `dashboard/frontend/src/components/ConfigPanel.tsx`, modify `renderConfigInput()` (line 237):
    - Add a check at the top of the function: if `item.options` is present, render a `<select>` dropdown
    - Use the existing `.form-select` CSS class (defined at `index.css:630`) for styling
    - Each `<option>` uses `option.value` and `option.label`
    - Current value is pre-selected (match `value` against `option.value`)
    - On change, fire the same `handleConfigChange(key, value)` as other field types
    - Add `data-testid="config-select-{key}"` for Playwright targeting
  - The dropdown should appear for fields that have `options` in the metadata, alongside the current text input (both paths work)
  - When `options` is present but the current value doesn't match any option, show an "(unknown)" fallback option

  **Must NOT do**:
  - Do NOT break existing string fields that don't have `options` — they stay as text inputs
  - Do NOT change the `onChange` handler signature

  **Recommended Agent Profile**:
  - **Category**: `visual-engineering`
    - Reason: React component modification — rendering logic, conditional dispatch, CSS reuse
  - **Skills**: [`playwright`]
    - `playwright`: Verify dropdown renders and interacts correctly

  **Parallelization**:
  - **Can Run In Parallel**: NO (depends on Task 14 category changes)
  - **Parallel Group**: Wave 4 (with Task 16, sequential)
  - **Blocks**: Task 20
  - **Blocked By**: Task 14

  **References**:
  - `dashboard/frontend/src/components/ConfigPanel.tsx:237-297` — `renderConfigInput()` to modify
  - `dashboard/frontend/src/components/ConfigPanel.tsx:293` — Current `default` case (text input) — keep this for non-options fields
  - `dashboard/frontend/src/index.css:630-654` — `.form-select` CSS class
  - `dashboard/frontend/src/components/ProvidersPage.tsx:646` — Existing `<select>` pattern to follow

  **Acceptance Criteria**:
  - [ ] Field with `options` renders as `<select>` dropdown, not text input
  - [ ] Field without `options` continues to render as text input
  - [ ] Dropdown shows all options from metadata
  - [ ] Selecting an option updates `pendingChanges` state correctly
  - [ ] Dropdown stretches to full width (matches `.form-select` CSS)
  - [ ] `data-testid="config-select-rag_embed_provider"` attribute present

  **QA Scenarios**:

  ```
  Scenario: ConfigPanel renders rag_embed_provider as dropdown
    Tool: Playwright
    Preconditions: Backend serves `options` in /api/config for rag_embed_provider
    Steps:
      1. Navigate to Config → Provider Selection category
      2. Locate `rag_embed_provider` field
      3. Assert it's a `<select>` element (not `<input type="text">`)
      4. Assert it has options matching the metadata
      5. Take screenshot
    Expected Result: Dropdown with options, current value pre-selected
    Evidence: .omo/evidence/task-15-dropdown.png
  ```

  **Commit**: YES (groups with Wave 4)
  - Message: `feat(ui): add select/dropdown rendering to ConfigPanel renderConfigInput`
  - Files: `dashboard/frontend/src/components/ConfigPanel.tsx`

- [x] 16. ConfigPanel: populate dropdowns from active provider profiles via API

  **What to do**:
  - In `dashboard/backend/main.py`, modify `get_config_metadata()`:
    - For `rag_embed_provider`: dynamically fetch active embedding profiles from DB and build `options` array: `[{value: uuid, label: display_name}, ...]` plus legacy fallback options
    - For `rag_rerank_provider`: same for reranker profiles
    - For `rag_llm_provider` (if it exists in metadata): same for LLM profiles
    - The `options` array is built at request time in the `GET /api/config` handler, not hardcoded
  - Profile options include: all profiles where `is_active = TRUE AND deleted_at IS NULL AND readiness_status = 'ready'` for the matching `provider_kind`
  - Always append legacy options at the end: `{value: "jina", label: "Jina AI (legacy)"}`, `{value: "local", label: "Local (legacy)"}`
  - When no profiles exist for a kind: only show legacy options in the dropdown
  - Each profile option shows: `display_name` (e.g., "JinaV4") as label, `id` (UUID) as value
  - Add a `"create_new"` option at the bottom: `{value: "__create_new__", label: "+ Create new profile..."}` — selecting this navigates to the Providers page

  **Must NOT do**:
  - Do NOT expose `api_key` in the dropdown options
  - Do NOT make the config endpoint slower — profile lookup should be a single indexed query
  - Do NOT cache indefinitely — rebuild options on each config fetch (profiles change infrequently, acceptable)

  **Recommended Agent Profile**:
  - **Category**: `visual-engineering`
    - Reason: Backend dynamic metadata + frontend dropdown population — tight integration
  - **Skills**: [`playwright`]
    - `playwright`: Verify dropdown contains profile names

  **Parallelization**:
  - **Can Run In Parallel**: NO (depends on Tasks 14 and 15)
  - **Parallel Group**: Wave 4 (with Task 15, sequential)
  - **Blocks**: Task 20
  - **Blocked By**: Tasks 5 (kind filter), 9 (active profiles endpoint), 11 (providers page)

  **References**:
  - `dashboard/backend/main.py:630-719` — `get_config_metadata()` to add dynamic options
  - `dashboard/backend/main.py:721-741` — `GET /api/config` handler to inject profile options
  - `dashboard/frontend/src/components/ConfigPanel.tsx:237` — `renderConfigInput()` consumes `item.options`

  **Acceptance Criteria**:
  - [ ] `GET /api/config` → `rag_embed_provider.options` contains active embedding profiles + legacy fallback
  - [ ] `GET /api/config` → `rag_rerank_provider.options` contains active reranker profiles + legacy fallback
  - [ ] No profiles → only legacy options shown
  - [ ] Selecting a profile UUID in dropdown updates `rag_embed_provider` config value
  - [ ] "Create new profile" option navigates to `/providers`

  **QA Scenarios**:

  ```
  Scenario: Dropdown shows active embedding profiles
    Tool: Playwright
    Preconditions: At least one active embedding profile with readiness_status='ready'
    Steps:
      1. Navigate to Config → Provider Selection
      2. Locate `rag_embed_provider` dropdown
      3. Click to expand
      4. Assert options include the profile's display_name (e.g., "JinaV4")
      5. Assert options include "Jina AI (legacy)" and "Local (legacy)" at bottom
      6. Take screenshot of expanded dropdown
    Expected Result: Profile names in dropdown, legacy options at bottom
    Evidence: .omo/evidence/task-16-dropdown-populated.png
  ```

  **Commit**: YES (groups with Wave 4)
  - Message: `feat(api): populate provider selector dropdowns from active profiles`
  - Files: `dashboard/backend/main.py`, `dashboard/frontend/src/components/ConfigPanel.tsx`

- [x] 17. AdminModelSetup: add deprecation banner for embedding/reranker groups

  **What to do**:
  - In `dashboard/frontend/src/components/AdminModelSetup.tsx`:
    - Add a dismissible banner above the Embedding Model and Reranker Model groups:
      > ⚠️ **Deprecated**: Embedding and reranker model selection has moved to **Configuration → Provider Selection**. These settings will be removed in a future update.
    - Banner uses a `.deprecation-banner` CSS class (add to `index.css` if not existing):
      - Yellow/amber background, dark text, border-left accent
      - Dismiss button (×) that hides the banner for the session
    - Keep the groups functional (don't disable them) — they still work for backward compat
    - The LLM group should NOT have a deprecation banner (LLM profiles are the active system)
  - Add `data-testid="deprecation-banner-embedding"` and `data-testid="deprecation-banner-reranker"` for Playwright

  **Must NOT do**:
  - Do NOT remove or disable the embedding/reranker groups
  - Do NOT add a deprecation banner to the LLM group
  - Do NOT change any functionality of the AdminModelSetup page

  **Recommended Agent Profile**:
  - **Category**: `quick`
    - Reason: Single component — add banner div + CSS class
  - **Skills**: [`playwright`]
    - `playwright`: Verify banner visible

  **Parallelization**:
  - **Can Run In Parallel**: YES
  - **Parallel Group**: Wave 4 (with Tasks 14, 15, 16)
  - **Blocks**: None
  - **Blocked By**: Task 14 (category rename must be done first)

  **References**:
  - `dashboard/frontend/src/components/AdminModelSetup.tsx` — Full component, embedding/reranker groups at top
  - `dashboard/frontend/src/components/AdminModelSetup.tsx:35-90` — Embedding Model group rendering

  **Acceptance Criteria**:
  - [ ] Embedding Model group shows deprecation banner with "moved to Configuration → Provider Selection"
  - [ ] Reranker Model group shows deprecation banner
  - [ ] LLM group does NOT show deprecation banner
  - [ ] Banner is dismissible (clicking × hides it)
  - [ ] Groups remain fully functional

  **QA Scenarios**:

  ```
  Scenario: AdminModelSetup shows deprecation banner
    Tool: Playwright
    Steps:
      1. Navigate to Admin Model Setup page
      2. Assert banner visible above Embedding Model section
      3. Assert banner text contains "moved to Configuration → Provider Selection"
      4. Assert banner visible above Reranker Model section too
      5. Assert LLM section has NO banner
      6. Click dismiss (×) → banner disappears
      7. Take screenshot before and after dismiss
    Expected Result: Banners present for embedding/reranker only, dismissible
    Evidence: .omo/evidence/task-17-deprecation-before.png, .omo/evidence/task-17-deprecation-after.png
  ```

  **Commit**: YES (groups with Wave 4)
  - Message: `feat(ui): add deprecation banner to AdminModelSetup embedding/reranker groups`
  - Files: `dashboard/frontend/src/components/AdminModelSetup.tsx`, `dashboard/frontend/src/index.css`

- [x] 18. Backward compatibility verification: legacy strings still work end-to-end

  **What to do**:
  - Write a verification script (not a test, but a smoke check) that confirms:
    - `RAGConfig(rag_embed_provider='jina')` → `get_embedder()` returns `JinaEmbedder`
    - `RAGConfig(rag_embed_provider='local')` → `get_embedder()` returns `MultimodalEmbedder`
    - `RAGConfig(rag_rerank_provider='jina')` → `get_reranker()` returns `JinaReranker`
    - `RAGConfig(rag_rerank_provider='local')` → `get_reranker()` returns `Reranker` (local)
  - Run the full test suite to ensure no regressions: `uv run pytest tests/ -x -q`
  - Run the existing E2E tests if `JINA_API_KEY` is set: `uv run pytest tests/test_jina_e2e.py -v`
  - Verify the dashboard backend still serves config correctly with legacy values
  - Verify the CLI still works: `uv run thr retrieve "test" --tenant default`

  **Must NOT do**:
  - Do NOT add new dependencies for verification
  - Do NOT modify any existing test files

  **Recommended Agent Profile**:
  - **Category**: `quick`
    - Reason: Verification-only task — run existing tests + smoke checks
  - **Skills**: none

  **Parallelization**:
  - **Can Run In Parallel**: YES
  - **Parallel Group**: Wave 5 (with Tasks 19, 20)
  - **Blocks**: None
  - **Blocked By**: Task 10 (UUID resolution layer must be in place)

  **References**:
  - `tests/test_jina_e2e.py` — Existing Jina E2E tests
  - `src/triple_hybrid_rag/cli.py` — CLI entry points to test

  **Acceptance Criteria**:
  - [ ] `uv run pytest tests/ -x -q` → all tests pass (0 failures)
  - [ ] Legacy `"jina"` → `JinaEmbedder` created without error
  - [ ] Legacy `"local"` → `MultimodalEmbedder` created without error
  - [ ] `uv run thr retrieve "test"` → completes without error

  **QA Scenarios**:

  ```
  Scenario: Full test suite passes with no regressions
    Tool: Bash (uv run pytest)
    Preconditions: All code changes applied
    Steps:
      1. uv run pytest tests/ -x -q 2>&1 | tail -20
    Expected Result: All tests pass, 0 failures, exit code 0
    Failure Indicators: Any test failure, especially in test_jina_e2e, test_embedder, test_reranker
    Evidence: .omo/evidence/task-18-regression-tests.txt

  Scenario: CLI works with legacy config
    Tool: Bash (uv run thr)
    Steps:
      1. uv run thr retrieve "test query" --tenant default 2>&1 | head -5
    Expected Result: Retrieval completes (may return empty results if no data, but must not error)
    Failure Indicators: ImportError, AttributeError, connection errors
    Evidence: .omo/evidence/task-18-cli-works.txt
  ```

  **Commit**: YES (groups with Wave 5)
  - Message: `test: verify backward compatibility with legacy provider strings`
  - Files: none (verification only)

- [x] 19. CSS: kind-specific form field styling in Providers page

  **What to do**:
  - In `dashboard/frontend/src/index.css`, add styling for new form elements:
    - `.provider-kind-select` — style for the `provider_kind` dropdown in the create/edit modal
    - `.kind-specific-fields` — container for conditional fields with subtle left border accent
    - `.kind-specific-fields.embedding` — blue accent for embedding fields
    - `.kind-specific-fields.reranker` — green accent for reranker fields
    - `.provider-kind-badge` — small badge shown on profile cards (LLM/Embedding/Reranker)
    - `.deprecation-banner` — amber/yellow banner for AdminModelSetup (used by Task 17)
  - Ensure all new styles match the existing dark theme (background: #1a1a2e, text: #e0e0e0, accent: #7c3aed)
  - Add `data-testid` selectors for Playwright targeting (e.g., `data-testid="kind-tab-llm"`)

  **Must NOT do**:
  - Do NOT change existing `.form-select`, `.config-text-input`, or other shared classes
  - Do NOT use `!important` — specificity via class nesting

  **Recommended Agent Profile**:
  - **Category**: `visual-engineering`
    - Reason: CSS styling for multiple new components across pages
  - **Skills**: [`playwright`]
    - `playwright`: Verify visual appearance of styled elements

  **Parallelization**:
  - **Can Run In Parallel**: YES
  - **Parallel Group**: Wave 5 (with Tasks 18, 20)
  - **Blocks**: Task 20
  - **Blocked By**: Tasks 12, 15 (form fields and dropdown must exist)

  **References**:
  - `dashboard/frontend/src/index.css:630-654` — `.form-select` existing style to extend
  - `dashboard/frontend/src/index.css:1317-1335` — `.config-text-input` existing style pattern
  - `dashboard/frontend/src/components/ProvidersPage.tsx` — Where badges and tabs are rendered

  **Acceptance Criteria**:
  - [ ] Provider kind dropdown in modal styled consistently with `.form-select`
  - [ ] Kind-specific fields container has colored left border
  - [ ] Profile cards show kind badge with correct color (LLM=purple, Embedding=blue, Reranker=green)
  - [ ] Tab bar styled with active/inactive states
  - [ ] Deprecation banner has amber/yellow styling

  **QA Scenarios**:

  ```
  Scenario: Kind-specific fields have visual distinction
    Tool: Playwright
    Preconditions: Providers page with all changes applied
    Steps:
      1. Navigate to Providers → Embedding tab
      2. Click "Add Profile"
      3. Take screenshot of modal
      4. Assert: dimensions/task fields have colored left border (not plain)
    Expected Result: Visually distinct kind-specific fields
    Evidence: .omo/evidence/task-19-kindspecific-styling.png
  ```

  **Commit**: YES (groups with Wave 5)
  - Message: `style: add kind-specific form field and badge styling`
  - Files: `dashboard/frontend/src/index.css`

- [x] 20. End-to-end Playwright flow test: full provider profile → config dropdown → resolution

  **What to do**:
  - Write a Playwright test that exercises the complete user flow:
    1. Navigate to Providers page
    2. Switch to Embedding tab
    3. Click "Add Profile", fill in embedding profile form (name, URL, model, api key, dimensions)
    4. Submit → verify profile appears in list → check readiness → verify status becomes "ready"
    5. Switch to Reranker tab, repeat for reranker profile
    6. Navigate to Configuration → Provider Selection
    7. Verify `rag_embed_provider` dropdown contains the embedding profile just created
    8. Select the embedding profile from dropdown → click Save
    9. Verify the config value was updated (re-fetch /api/config, check value is the UUID)
    10. Navigate to AdminModelSetup → verify deprecation banner visible
  - Test should be self-contained: creates profiles, uses them, verifies end-to-end
  - Capture screenshots at each step for evidence
  - Save test file to `dashboard/frontend/e2e/` (create directory if needed)

  **Must NOT do**:
  - Do NOT depend on pre-existing data — test creates and cleans up its own profiles
  - Do NOT use real API keys — use placeholder values (the readiness check will fail gracefully, which is fine for UI flow verification)

  **Recommended Agent Profile**:
  - **Category**: `visual-engineering`
    - Reason: Full browser automation with Playwright, multi-page flow, assertions
  - **Skills**: [`playwright`]
    - `playwright`: Browser automation, screenshots, complex multi-page scenarios

  **Parallelization**:
  - **Can Run In Parallel**: NO (final integration test — depends on all previous tasks)
  - **Parallel Group**: Wave 5 (sequential, after Tasks 18 and 19)
  - **Blocks**: F1-F4 (final verification needs this test to pass)
  - **Blocked By**: Tasks 15, 16, 19 (all UI pieces must be in place)

  **References**:
  - `dashboard/frontend/src/components/ProvidersPage.tsx` — Target page for profile creation
  - `dashboard/frontend/src/components/ConfigPanel.tsx` — Target page for config dropdown
  - `dashboard/frontend/src/components/AdminModelSetup.tsx` — Target page for deprecation banner

  **Acceptance Criteria**:
  - [ ] Playwright test completes without error (all assertions pass)
  - [ ] Profile creation → readiness check → config selection flow works
  - [ ] Screenshots captured at each major step
  - [ ] Test cleans up created profiles (DELETE API calls at end)

  **QA Scenarios**:

  ```
  Scenario: Full end-to-end flow
    Tool: Playwright
    Steps:
      1. Run the Playwright test script
      2. Verify each step produces console output
      3. Check screenshot directory has images for each step
    Expected Result: All 10 steps pass, evidence captured
    Evidence: .omo/evidence/task-20-step-*.png (one per step)
  ```

  **Commit**: YES (groups with Wave 5)
  - Message: `test(e2e): add Playwright flow test for provider profile → config dropdown → resolution`
  - Files: `dashboard/frontend/e2e/provider-flow.spec.ts`

- [x] F1. **Plan Compliance Audit** — `oracle`
  Read the plan end-to-end. For each "Must Have": verify implementation exists (read file, curl endpoint, run command). For each "Must NOT Have": search codebase for forbidden patterns — reject with file:line if found. Check evidence files exist in .omo/evidence/. Compare deliverables against plan.
  Output: `Must Have [N/N] | Must NOT Have [N/N] | Tasks [N/N] | VERDICT: APPROVE/REJECT`

- [x] F2. **Code Quality Review** — `unspecified-high`
  Run `ruff check src/ dashboard/`, `mypy src/`, `pytest dashboard/backend/tests/`. Review all changed files for: `as any`/`@ts-ignore`, empty catches, console.log in prod, commented-out code, unused imports. Check AI slop: excessive comments, over-abstraction, generic names.
  Output: `Lint [PASS/FAIL] | Typecheck [PASS/FAIL] | Tests [N pass/N fail] | Files [N clean/N issues] | VERDICT`

- [x] F3. **Real Manual QA** — `unspecified-high` (+ `playwright` skill)
  Start from clean state. Execute EVERY QA scenario from EVERY task — follow exact steps, capture evidence. Test cross-task integration (full flow: create profile → validate → config dropdown → select → verify Python resolution). Test edge cases: empty profile table, legacy string fallback, invalid UUID, concurrent activation.
  Output: `Scenarios [N/N pass] | Integration [N/N] | Edge Cases [N tested] | VERDICT`

- [x] F4. **Scope Fidelity Check** — `deep`
  For each task: read "What to do", read actual diff (git log/diff). Verify 1:1 — everything in spec was built (no missing), nothing beyond spec was built (no creep). Check "Must NOT do" compliance. Detect cross-task contamination. Flag unaccounted changes.
  Output: `Tasks [N/N compliant] | Contamination [CLEAN/N issues] | Unaccounted [CLEAN/N files] | VERDICT`

---

## Commit Strategy

- **Wave 1**: `feat(db): add provider_kind and kind-specific columns to rag_llm_provider_profiles` — database/schema.sql
- **Wave 2**: `feat(api): extend provider profile CRUD for embedding/reranker kinds` — dashboard/backend/main.py, dashboard/backend/tests/
- **Wave 3**: `feat(ui): extend Providers page with kind tabs and kind-specific fields` — dashboard/frontend/src/components/ProvidersPage.tsx
- **Wave 4**: `feat(ui): replace Jina AI config category with Provider Selection dropdowns` — dashboard/frontend/src/components/ConfigPanel.tsx
- **Wave 5**: `feat(py): UUID-based provider profile resolution with legacy fallback` — src/triple_hybrid_rag/providers.py, config.py, core/

---

## Success Criteria

### Verification Commands
```bash
# DB migration
docker compose exec db psql -U raguser -d ragdb -c "
  SELECT column_name FROM information_schema.columns
  WHERE table_name='rag_llm_provider_profiles'
  AND column_name IN ('provider_kind','dimensions','task_query','task_passage','top_n');
"  # Expected: 5 rows

# Backend tests
uv run pytest dashboard/backend/tests/test_llm_provider_profiles_api.py -v
# Expected: all tests pass (including new embedding/reranker tests)

# Python resolution
uv run python -c "
from triple_hybrid_rag.config import RAGConfig
from triple_hybrid_rag.core.embedder import get_embedder
c = RAGConfig(rag_embed_provider='jina')
print(type(get_embedder(c)).__name__)
"  # Expected: JinaEmbedder

# Lint + typecheck
uv run ruff check src/ dashboard/ && uv run mypy src/
# Expected: clean
```

### Final Checklist
- [ ] All "Must Have" present
- [ ] All "Must NOT Have" absent
- [ ] All tests pass
- [ ] Backward compat: legacy strings work
- [ ] ConfigPanel shows "Provider Selection" with dropdowns
- [ ] ProvidersPage shows kind tabs
- [ ] AdminModelSetup shows deprecation banner
