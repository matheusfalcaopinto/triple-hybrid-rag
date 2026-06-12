# Provider Cards v2 — Single-Page Selection

## TL;DR

> **Quick Summary**: Rebuild the Providers page with visual cards, one click to make a profile active, and no other page needed. Shrink Configuration's "Provider Selection" from 10 fields down to 2 system-level knobs. Remove AdminModelSetup embedding/reranker groups entirely.
>
> **Deliverables**:
> - ProvidersPage rebuilt: 3 kind sections, card grid per section, click-to-select activation
> - ConfigPanel: 8 provider fields removed from metadata + UI (2 kept: dim_store, batch_size)
> - AdminModelSetup: embedding + reranker groups deleted, LLM group preserved
> - Backend: `/v1/admin/models` stops serving embedding/reranker groups
> - Backend test updates: `test_admin_models_api.py` adapted to removed groups
>
> **Estimated Effort**: Medium
> **Parallel Execution**: YES — 4 waves
> **Critical Path**: Task 1 → Task 2 → Task 6 → Task 8 → F1–F4

---

## Context

### Original Request
User wanted to rethink provider selection from scratch: "I want to see cards of provider profiles created and selectable the ones validated and ready. On each of those cards should contain the related parameter needed to be configured by profile/type. Simplify the whole process."

### Interview Summary
**Key Discussions**:
- **Single-page UX**: Everything on one Providers page. Cards show kind-specific params. Click-to-select activates. No dropdowns, no UUIDs visible.
- **ConfigPanel shrink**: 8 provider fields removed (api_key, model, provider selector, etc.) because they live on profile cards. Only 2 system-level knobs remain.
- **AdminModelSetup**: Embedding/reranker groups removed entirely (not just banner — this is a deliberate v2 escalation from the prior plan's "banner only" guardrail). LLM group stays.
- **Selection mechanism**: Click card → PATCH activate endpoint → `is_active=TRUE` for that profile, `FALSE` for others of same kind. Existing Python resolution layer already reads active profiles.
- **Backward compatibility**: When zero profiles exist for a kind, UI shows "Using legacy provider" notice. Legacy `.env` values (`rag_embed_provider="jina"`) continue working.
- **Deferred concern**: User mentioned "other objection for later" — acknowledged but not blocking this plan. May result in follow-up work.

**Research Findings**:
- Backend `/v1/llm-profiles?kind=embedding` and `?kind=reranker` already work (validated live)
- Python `resolve_profile_uuid()` already calls into `embedder.py` and `reranker.py` with correct kind parameter (validated)
- `useLlmProfiles()` hook already accepts `kind` parameter but frontend has never called it for non-LLM (validated)
- Current ProvidersPage.tsx (1059 lines) is LLM-only; full rebuild needed for multi-kind cards
- ConfigPanel "Provider Selection" has 10 metadata entries (lines 708-717 of main.py); keep 2, remove 8
- `test_admin_models_api.py` has 14+ references to `rag_embed_model` and `rag_rerank_provider` — must be updated when embedding/reranker groups are removed

### Metis Review
**Identified Gaps** (addressed):
- **Activation UX**: Combined flow — clicking a "ready" card activates immediately (one click). Non-ready cards show a disabled state with "Run readiness check first" tooltip.
- **LLM group duplication**: AdminModelSetup LLM group stays as-is. ProvidersPage LLM cards are separate — user can manage LLM in either place (intentional redundancy during transition). No synchronization between them.
- **UUID management**: UUIDs stored in React state only (never rendered in DOM). Card click handlers use internal ID for API calls. Verified: no UUID text visible via Playwright assertion.
- **CRUD placement**: Create/edit remains as a modal (reused from current ProvidersPage, extended for embedding/reranker). Delete lives on card hover actions. No inline editing — cards are display + select only.
- **Config key blast radius**: 8 removed keys: `rag_embed_api_base`, `rag_embed_model`, `rag_embed_provider`, `rag_rerank_provider`, `jina_api_key`, `jina_embed_model`, `jina_embed_dimensions`, `jina_rerank_model`. `test_admin_models_api.py` references these — tests will be updated to remove embedding/reranker group tests, keeping LLM group tests intact.
- **AdminModelSetup independence**: The embedding/reranker groups share `models` state array with LLM. Approach: modify backend `/v1/admin/models` to omit embedding/reranker from response, then remove frontend rendering blocks. LLM group unaffected.

---

## Work Objectives

### Core Objective
Consolidate provider selection onto a single Providers page with visual cards — one click activates a validated profile, eliminating the three-surface workflow (Providers CRUD → ConfigPanel dropdowns → AdminModelSetup groups).

### Concrete Deliverables
- ProvidersPage rebuilt with 3 kind sections (LLM | Embedding | Reranker), card grid per section, click-to-select activation, create modal extended for all kinds
- ConfigPanel metadata: 8 provider fields removed from `get_config_metadata()`, 2 kept
- ConfigPanel frontend: Provider Selection category renders only the 2 remaining fields
- AdminModelSetup frontend: embedding + reranker groups deleted, deprecation banners deleted
- AdminModelSetup backend: `/v1/admin/models` stops returning embedding/reranker groups
- Backend test updates: `test_admin_models_api.py` adapted for removed groups
- ProvidersPage: no UUIDs visible in DOM, no config key names visible

### Definition of Done
- [ ] `uv run pytest dashboard/backend/tests/test_llm_provider_profiles_api.py` → all tests pass (no API regression)
- [ ] `uv run pytest dashboard/backend/tests/test_admin_models_api.py` → passing with embedding/reranker groups removed
- [ ] `uv run ruff check dashboard/` → clean
- [ ] `uv run mypy dashboard/` → clean
- [ ] `cd dashboard/frontend && npx tsc --noEmit` → clean
- [ ] Playwright: ProvidersPage shows 3 kind sections, cards render with params, click-to-select works
- [ ] Playwright: ConfigPanel "Provider Selection" shows exactly 2 fields
- [ ] Playwright: AdminModelSetup shows LLM group, no embedding/reranker groups, no deprecation banners
- [ ] Playwright: DOM contains no UUID pattern
- [ ] curl: `GET /api/config` returns only 2 Provider Selection entries

### Must Have
- Click-to-select: clicking a ready card activates that profile (one click)
- Card display: display_name, kind-specific params, readiness badge, active indicator
- Three kind sections: LLM, Embedding, Reranker
- ConfigPanel shrinkage: 8 fields removed, 2 kept
- AdminModelSetup: embedding + reranker groups removed entirely
- Backward compat: legacy notice when zero profiles configured
- No UUIDs visible in DOM
- Tenant isolation preserved on all API calls

### Must NOT Have (Guardrails)
- **NO API contract changes**: `/v1/llm-profiles*` endpoints unchanged — no new routes, no modified response shapes
- **NO DB schema changes**: `rag_llm_provider_profiles` table unchanged
- **NO new npm dependencies**: cards built with existing React + CSS
- **NO inline editing on cards**: cards are display + select only; editing remains modal-based
- **NO catalog management UI**: `PRESET_CATALOG` stays hardcoded
- **NO migration wizard or import-from-env**: legacy fallback is just a notice banner
- **NO cross-tenant data leaks**: all fetches scoped to `tenant_id`
- **NO removal of LLM group from AdminModelSetup**: only embedding/reranker groups removed

---

## Verification Strategy

> **ZERO HUMAN INTERVENTION** — ALL verification is agent-executed.

### Test Decision
- **Infrastructure exists**: YES (`dashboard/backend/tests/`, Playwright)
- **Automated tests**: Tests-after — update existing backend tests, then implement frontend changes
- **Framework**: pytest + pytest-asyncio (backend), Playwright (frontend)

### QA Policy
Every task MUST include agent-executed QA scenarios.
Evidence saved to `.omo/evidence/task-{N}-{scenario-slug}.{ext}`.

- **API/Backend**: Bash (curl) — Send requests, assert status + response fields
- **Frontend/UI**: Playwright — Navigate, interact, assert DOM, screenshot
- **Build**: Bash (ruff, mypy, tsc) — Static analysis

---

## Execution Strategy

### Parallel Execution Waves

```
Wave 1 (Start Immediately — backend config cleanup):
├── Task 1: Remove 8 provider config metadata entries [quick]
├── Task 2: Update test_admin_models_api.py for removed groups [unspecified-high]

Wave 2 (After Wave 1 — frontend rebuild, MAX PARALLEL):
├── Task 3: AdminModelSetup — remove embedding/reranker groups [visual-engineering]
├── Task 4: ProvidersPage — card component + kind sections (skeleton) [visual-engineering]
├── Task 5: ProvidersPage — multi-kind data fetching in useLlmProfiles [quick]

Wave 3 (After Wave 2 — card interactivity):
├── Task 6: ProvidersPage — click-to-select activation flow [visual-engineering]
├── Task 7: ProvidersPage — create/edit modal extension for embedding/reranker [visual-engineering]
├── Task 8: ConfigPanel — shrink Provider Selection to 2 fields [visual-engineering]

Wave 4 (After Wave 3 — polish + verification):
├── Task 9: ProvidersPage — readiness badge lifecycle + polling [visual-engineering]
├── Task 10: Legacy fallback notice + empty states [visual-engineering]
├── Task 11: Playwright E2E: full card → select → verify active flow [visual-engineering]
├── Task 12: Code quality pass: ruff, mypy, tsc, lint [quick]

Wave FINAL (After ALL tasks — 4 parallel reviews):
├── Task F1: Plan compliance audit (oracle)
├── Task F2: Code quality review (unspecified-high)
├── Task F3: Real manual QA (unspecified-high)
└── Task F4: Scope fidelity check (deep)

Critical Path: Task 1 → Task 2 → Task 6 → Task 8 → F1–F4
Parallel Speedup: ~50% faster than sequential
Max Concurrent: 4 (Wave 2)
```

### Dependency Matrix

| Task | Blocked By | Blocks |
|------|-----------|--------|
| 1 | - | 2 |
| 2 | 1 | 3 |
| 3 | 2 | - |
| 4 | - | 6, 7 |
| 5 | - | 4, 6, 7 |
| 6 | 4, 5 | 11 |
| 7 | 4, 5 | 11 |
| 8 | 1 | 11 |
| 9 | 6 | 11 |
| 10 | 4 | 11 |
| 11 | 6, 7, 8, 9, 10 | F1-F4 |
| 12 | 3, 4, 6, 7, 8 | F1-F4 |

### Agent Dispatch Summary

- **Wave 1**: 2 tasks — T1 → `quick`, T2 → `unspecified-high`
- **Wave 2**: 3 tasks — T3, T4 → `visual-engineering`, T5 → `quick`
- **Wave 3**: 3 tasks — T6, T7, T8 → `visual-engineering`
- **Wave 4**: 4 tasks — T9, T10, T11 → `visual-engineering`, T12 → `quick`
- **FINAL**: 4 tasks — F1 → `oracle`, F2 → `unspecified-high`, F3 → `unspecified-high`, F4 → `deep`

---

## TODOs

> Implementation = ONE Task. Never separate implementation and test.
> EVERY task MUST have: Recommended Agent Profile + Parallelization info + QA Scenarios.
> **FORMAT**: Bare numbers `1.`, `2.` — NOT `T1.`, `Task 1.`

- [x] 1. Remove 8 provider config metadata entries from backend

  **What to do**:
  - In `dashboard/backend/main.py`, remove the following 8 entries from `_build_config_metadata()` (lines ~708-717):
    - `rag_embed_api_base` (line 708)
    - `rag_embed_model` (line 709)
    - `rag_embed_provider` (line 712)
    - `rag_rerank_provider` (line 713)
    - `jina_api_key` (line 714)
    - `jina_embed_model` (line 715)
    - `jina_embed_dimensions` (line 716)
    - `jina_rerank_model` (line 717)
  - Keep these 2 entries:
    - `rag_embed_dim_store` (line 710)
    - `rag_embed_batch_size` (line 711)
  - Also remove the dropdown-population logic in `get_config_metadata()` (lines ~738-770) that queries the DB for profile options — no longer needed since provider selection is on ProvidersPage now
  - Keep the `legacy_options` helper or remove if only used here
  - Verify no other function references these removed metadata keys

  **Must NOT do**:
  - Do NOT remove config keys from `src/triple_hybrid_rag/config.py` — `.env` values for these keys must still be parsed (they're the legacy fallback)
  - Do NOT change any `/v1/llm-profiles*` endpoint
  - Do NOT remove `rag_embed_dim_store` or `rag_embed_batch_size`

  **Recommended Agent Profile**:
  - **Category**: `quick`
    - Reason: Single-file edit, well-defined lines to remove, no new logic

  **Parallelization**:
  - **Can Run In Parallel**: NO (Wave 1, sequential dependency)
  - **Parallel Group**: Wave 1 (before Task 2)
  - **Blocks**: Tasks 2, 8
  - **Blocked By**: None (can start immediately)

  **References**:
  - `dashboard/backend/main.py:700-717` — `_build_config_metadata()` dict with Provider Selection entries
  - `dashboard/backend/main.py:734-770` — `get_config_metadata()` with dropdown population logic
  - `src/triple_hybrid_rag/config.py:69-130` — All `RAGConfig` fields (verify no removal needed here)

  **Acceptance Criteria**:
  - [ ] `GET /api/config` response: only 2 entries under category "Provider Selection"
  - [ ] The 2 remaining entries are `rag_embed_dim_store` and `rag_embed_batch_size`
  - [ ] No ImportError or KeyError on backend startup (missing metadata keys are fine — config itself still exists)

  **QA Scenarios**:

  ```
  Scenario: Config API returns only 2 Provider Selection fields after removal
    Tool: Bash (curl)
    Preconditions: Backend running on port 8009
    Steps:
      1. curl -sk "https://localhost:8009/api/config" | python3 -c "
      import sys,json
      d = json.load(sys.stdin)
      ps_fields = {k for k,v in d['config'].items() if v.get('category') == 'Provider Selection'}
      assert ps_fields == {'rag_embed_dim_store', 'rag_embed_batch_size'}, f'Got: {ps_fields}'
      print('PASS: exactly 2 Provider Selection fields')
      "
    Expected Result: PASS: exactly 2 Provider Selection fields
    Failure Indicators: More or fewer fields, wrong field names
    Evidence: .omo/evidence/task-1-config-api.txt

  Scenario: Config API no longer returns rag_embed_provider
    Tool: Bash (curl)
    Preconditions: Backend running
    Steps:
      1. curl -sk "https://localhost:8009/api/config" | python3 -c "
      import sys,json
      d = json.load(sys.stdin)
      assert 'rag_embed_provider' not in d['config'], 'rag_embed_provider still present'
      assert 'rag_rerank_provider' not in d['config'], 'rag_rerank_provider still present'
      assert 'jina_api_key' not in d['config'], 'jina_api_key still present'
      print('PASS: all 8 fields removed')
      "
    Expected Result: PASS
    Evidence: .omo/evidence/task-1-removed-fields.txt
  ```

  **Commit**: YES (groups with Task 2)
  - Message: `refactor(api): remove 8 provider config metadata entries, keep 2 system-level`
  - Files: `dashboard/backend/main.py`

---

- [x] 2. Update `test_admin_models_api.py` — remove embedding/reranker group tests, keep LLM

  **What to do**:
  - The test file `dashboard/backend/tests/test_admin_models_api.py` has 14+ references to `rag_embed_model` and `rag_rerank_provider` — these test the embedding/reranker groups in AdminModelSetup which will be removed in Task 3
  - Remove all test functions and assertions specific to embedding/reranker groups (tests using `rag_embed_model`, `rag_rerank_model`, `rag_rerank_provider` as assertions or test data)
  - Keep all LLM group tests (openai_api_key, LLM model settings)
  - Ensure `test_query_answer_synthesis.py` also passes after removal

  **Must NOT do**:
  - Do NOT remove the entire test file
  - Do NOT change pytest fixtures or asyncpg mock patterns

  **Recommended Agent Profile**:
  - **Category**: `unspecified-high`
    - Reason: Test surgery — identify and remove specific tests, verify remaining pass

  **Parallelization**:
  - **Can Run In Parallel**: NO
  - **Parallel Group**: Wave 1 (after Task 1)
  - **Blocks**: Task 3
  - **Blocked By**: Task 1

  **References**:
  - `dashboard/backend/tests/test_admin_models_api.py` — Full test file with embedding/reranker test cases

  **Acceptance Criteria**:
  - [ ] `uv run pytest dashboard/backend/tests/test_admin_models_api.py -v` → all remaining tests pass, 0 failures
  - [ ] No test assertions reference `rag_embed_model` or `rag_rerank_model`

  **QA Scenarios**:

  ```
  Scenario: All remaining admin model tests pass
    Tool: Bash (pytest)
    Steps:
      1. uv run pytest dashboard/backend/tests/test_admin_models_api.py -v
    Expected Result: All tests pass, exit code 0
    Evidence: .omo/evidence/task-2-tests-pass.txt
  ```

  **Commit**: YES (groups with Task 1)
  - Message: `test(api): remove embedding/reranker group tests from test_admin_models_api`
  - Files: `dashboard/backend/tests/test_admin_models_api.py`

---

- [x] 3. AdminModelSetup — remove embedding/reranker groups and deprecation banners

  **What to do**:
  - In `AdminModelSetup.tsx`: remove the embedding deprecation banner block (lines ~207-220) and reranker block (lines ~222-236)
  - Remove `bannerDismissed` state if no longer used by any component logic
  - In `main.py`: modify the `/v1/admin/models` endpoint to filter out embedding/reranker model groups (return only LLM group)
  - LLM group must render identically to before

  **Must NOT do**:
  - Do NOT remove or modify the LLM group
  - Do NOT change the `useAdminModels` hook signature

  **Recommended Agent Profile**:
  - **Category**: `visual-engineering`
    - Reason: Frontend component surgery + backend route filter
  - **Skills**: [`playwright`]

  **Parallelization**:
  - **Can Run In Parallel**: YES
  - **Parallel Group**: Wave 2 (with Tasks 4, 5)
  - **Blocks**: None
  - **Blocked By**: Task 2

  **References**:
  - `AdminModelSetup.tsx:207-236` — Deprecation banner blocks
  - `main.py` — Search for `admin/models` route to find models builder

  **Acceptance Criteria**:
  - [ ] No Embedding or Reranker sections on AdminModelSetup page
  - [ ] LLM group renders and functions correctly
  - [ ] No deprecation banners visible
  - [ ] API returns only LLM group

  **QA Scenarios**:

  ```
  Scenario: AdminModelSetup shows only LLM
    Tool: Playwright
    Steps:
      1. Navigate to Model Admin page
      2. expect(page.locator('text=LLM')).toBeVisible()
      3. expect(page.locator('text=Embedding')).toHaveCount(0)
      4. expect(page.locator('[data-testid="deprecation-banner"]')).toHaveCount(0)
    Expected Result: Only LLM visible, no deprecated sections
    Evidence: .omo/evidence/task-3-admin-models.png

  Scenario: API excludes embedding/reranker groups
    Tool: Bash (curl)
    Steps:
      1. curl -sk "https://localhost:8009/v1/admin/models?tenant_id=default" | python3 -c "
      import sys,json; d=json.load(sys.stdin)
      ids = [m['id'] for m in d['models']]
      assert 'embedding' not in ids and 'reranker' not in ids
      print(f'PASS: {ids}')
      "
    Expected Result: PASS: only LLM or empty
    Evidence: .omo/evidence/task-3-admin-api.txt
  ```

  **Commit**: YES (groups with Wave 2)
  - Message: `refactor(ui,api): remove embedding/reranker groups from AdminModelSetup`
  - Files: `AdminModelSetup.tsx`, `main.py`

---

- [x] 4. ProvidersPage — card component + kind sections skeleton

  **What to do**:
  - Rebuild `ProvidersPage.tsx` as card-based layout:
    - 3 kind sections: LLM, Embedding, Reranker — each a `<section>` with heading + card grid
    - Reusable `<ProfileCard>` component: display_name, provider_type badge, kind-specific params block, readiness badge, active indicator, hover actions (edit/delete/readiness check icons)
    - Add Profile card at end of each grid
    - Empty state per section when zero profiles
    - Card grid: `grid-template-columns: repeat(auto-fill, minmax(280px, 1fr))`
  - Kind-specific params per card: LLM shows `model`, Embedding shows `dimensions`/`task_query`/`task_passage`, Reranker shows `top_n`/`model`
  - Readiness badge: `badge-success` for Ready, `badge-warning` for Not Ready/Checking
  - Active indicator: filled border + "Active" tag when `is_active=TRUE`

  **Must NOT do**:
  - Do NOT render UUIDs in DOM (use data attributes for click handlers)
  - Do NOT implement click-to-select (Task 6) or create/edit modal (Task 7) — display only
  - Do NOT add inline editing

  **Recommended Agent Profile**:
  - **Category**: `visual-engineering`
    - Reason: Full component rebuild with card grid, reusable component, hover states
  - **Skills**: [`playwright`]

  **Parallelization**:
  - **Can Run In Parallel**: YES
  - **Parallel Group**: Wave 2 (with Tasks 3, 5)
  - **Blocks**: Tasks 6, 7
  - **Blocked By**: Task 5

  **References**:
  - `ProvidersPage.tsx` — Current file (patterns, not content)
  - `types/index.ts` — `LlmProviderProfile`, `ProviderKind` types
  - `useApi.ts:538-601` — `useLlmProfiles()` hook

  **Acceptance Criteria**:
  - [ ] 3 kind sections render with headings
  - [ ] Cards show display_name, kind-specific params, readiness badge, active indicator
  - [ ] Add Profile card appears per section
  - [ ] Empty state when zero profiles for a kind
  - [ ] No UUID text visible in DOM

  **QA Scenarios**:

  ```
  Scenario: Three kind sections render with cards
    Tool: Playwright
    Preconditions: At least 1 profile per kind via API
    Steps:
      1. Navigate to Providers page
      2. expect(page.locator('[data-kind-section="llm"]')).toBeVisible()
      3. expect(page.locator('[data-kind-section="embedding"]')).toBeVisible()
      4. expect(page.locator('[data-kind-section="reranker"]')).toBeVisible()
    Expected Result: Three sections visible
    Evidence: .omo/evidence/task-4-sections.png

  Scenario: Card shows kind-specific params
    Tool: Playwright
    Preconditions: Embedding profile with dimensions=1024, task_query="retrieval.query"
    Steps:
      1. Navigate to Providers, Embedding section
      2. expect(first card).toContainText('1024')
      3. expect(first card).toContainText('retrieval.query')
    Expected Result: Params visible on card
    Evidence: .omo/evidence/task-4-embedding-card.png
  ```

  **Commit**: YES (groups with Wave 2)
  - Message: `feat(ui): rebuild ProvidersPage with card grid, 3 kind sections, ProfileCard component`
  - Files: `ProvidersPage.tsx`

---

- [x] 5. ProvidersPage — multi-kind data fetching hook

  **What to do**:
  - Verify/extend `useLlmProfiles(kind)` in `useApi.ts` — ensure `?kind=${kind}` query param is wired to the fetch URL
  - In ProvidersPage, call hook per kind section: `useLlmProfiles('llm')`, `useLlmProfiles('embedding')`, `useLlmProfiles('reranker')`
  - Handle loading/error per kind (not page-wide — if embedding fetch fails, LLM still renders)

  **Must NOT do**:
  - Do NOT create new hooks
  - Do NOT change API contract

  **Recommended Agent Profile**:
  - **Category**: `quick`
    - Reason: Hook parameter wiring only

  **Parallelization**:
  - **Can Run In Parallel**: YES
  - **Parallel Group**: Wave 2 (with Tasks 3, 4)
  - **Blocks**: Tasks 4, 6, 7
  - **Blocked By**: None

  **References**:
  - `useApi.ts:538-601` — `useLlmProfiles()` hook

  **Acceptance Criteria**:
  - [ ] `useLlmProfiles('embedding')` fetches from `/v1/llm-profiles?kind=embedding`
  - [ ] Loading/error states per kind section

  **QA Scenarios**:

  ```
  Scenario: Backend supports kind filter for all kinds
    Tool: Bash (curl)
    Steps:
      1. curl -sk "https://localhost:8009/v1/llm-profiles?kind=embedding" -H "X-Tenant-ID: default" | python3 -c "import sys,json; d=json.load(sys.stdin); print(f'embedding: {len(d[\"profiles\"])} profiles')"
      2. curl -sk "https://localhost:8009/v1/llm-profiles?kind=reranker" -H "X-Tenant-ID: default" | python3 -c "import sys,json; d=json.load(sys.stdin); print(f'reranker: {len(d[\"profiles\"])} profiles')"
    Expected Result: Both return valid responses
    Evidence: .omo/evidence/task-5-kind-fetch.txt
  ```

  **Commit**: YES (groups with Task 4)
  - Message: `feat(hooks): extend useLlmProfiles for multi-kind fetching`
  - Files: `useApi.ts`

---

- [x] 6. ProvidersPage — click-to-select activation flow

  **What to do**:
  - Add click-to-select on ready cards: clicking card body or [Select] button → `PATCH /v1/llm-profiles/{id}/activate`
  - Non-ready cards: dimmed, tooltip "Run readiness check first", no click action
  - Already-active cards: filled border + "Active" tag, clicking does nothing
  - During activation: cards in that kind section disabled (loading spinner), prevent race conditions
  - On success: update local state (clicked card active, others inactive for that kind)
  - On failure: revert state, show error toast

  **Must NOT do**:
  - Do NOT activate non-ready profiles
  - Do NOT allow simultaneous activations

  **Recommended Agent Profile**:
  - **Category**: `visual-engineering`
    - Reason: Click handling, loading states, optimistic updates, error recovery
  - **Skills**: [`playwright`]

  **Parallelization**:
  - **Can Run In Parallel**: NO
  - **Parallel Group**: Wave 3 (after Tasks 4, 5)
  - **Blocks**: Task 11
  - **Blocked By**: Tasks 4, 5

  **References**:
  - `main.py:6835-6893` — PATCH activate handler
  - `useApi.ts:538-601` — Hook for refetch after activation

  **Acceptance Criteria**:
  - [ ] Clicking ready card activates it (one click)
  - [ ] On success: card shows active, previous active card loses indicator
  - [ ] Clicking non-ready card: no API call, no state change
  - [ ] Activation error: toast appears, no state change

  **QA Scenarios**:

  ```
  Scenario: Click-to-select activates a ready profile
    Tool: Playwright
    Preconditions: Two profiles of same kind, one active, one ready
    Steps:
      1. Navigate to Providers page
      2. Click the ready card's [Select] button
      3. expect(clicked card).toHaveClass(/active/)
      4. expect(previously active card).not.toHaveClass(/active/)
    Expected Result: Selection switched
    Evidence: .omo/evidence/task-6-activate.png

  Scenario: Non-ready card blocks activation
    Tool: Playwright
    Preconditions: Profile with readiness_status='not_ready'
    Steps:
      1. Click non-ready card
      2. expect no network request to /activate
      3. expect tooltip or toast "Run readiness check first"
    Expected Result: Blocked with feedback
    Evidence: .omo/evidence/task-6-blocked.png
  ```

  **Commit**: YES (groups with Wave 3)
  - Message: `feat(ui): add click-to-select activation on provider cards`
  - Files: `ProvidersPage.tsx`

---

- [x] 7. ProvidersPage — create/edit modal for embedding/reranker kinds

  **What to do**:
  - Extend existing modal pattern: create triggered by Add Profile card, edit by pencil icon
  - Kind pre-selection: Add Profile in embedding section → form defaults to provider_kind='embedding'
  - Conditional fields: embedding shows dimensions/task_query/task_passage, reranker shows top_n, LLM shows no extras
  - Form validation: dimensions required for embedding (256-4096), top_n for reranker (1-100)
  - On create: POST → refetch → card appears. On edit: PATCH → refetch → card updates

  **Must NOT do**:
  - Do NOT expose UUID in modal
  - Do NOT change API key encryption

  **Recommended Agent Profile**:
  - **Category**: `visual-engineering`
    - Reason: Modal with conditional fields, validation, API integration
  - **Skills**: [`playwright`]

  **Parallelization**:
  - **Can Run In Parallel**: YES
  - **Parallel Group**: Wave 3 (with Tasks 6, 8)
  - **Blocks**: Task 11
  - **Blocked By**: Tasks 4, 5

  **References**:
  - `ProvidersPage.tsx:440-570` — Existing modal pattern
  - `ProvidersPage.tsx:13-75` — PRESET_CATALOG
  - `main.py:6458-6585` — POST handler

  **Acceptance Criteria**:
  - [ ] Embedding form shows dimensions (required), task_query, task_passage
  - [ ] Reranker form shows top_n
  - [ ] LLM form shows no extra fields
  - [ ] Validation blocks submission when dimensions missing for embedding
  - [ ] Successful create → new card appears in correct section

  **QA Scenarios**:

  ```
  Scenario: Create embedding profile with fields
    Tool: Playwright
    Steps:
      1. Navigate to Providers, Embedding section
      2. Click Add Profile → fill form with dimensions=1024, task_query="retrieval.query"
      3. Submit
      4. expect new card with "1024" and "retrieval.query"
    Expected Result: Card created
    Evidence: .omo/evidence/task-7-create-embedding.png

  Scenario: Validation blocks embedding without dimensions
    Tool: Playwright
    Steps:
      1. Open create modal for embedding
      2. Fill all except dimensions → Submit
      3. expect error "Dimensions is required"
    Expected Result: Blocked with validation error
    Evidence: .omo/evidence/task-7-validation.png
  ```

  **Commit**: YES (groups with Wave 3)
  - Message: `feat(ui): extend create/edit modal for embedding/reranker kind fields`
  - Files: `ProvidersPage.tsx`

---

- [x] 8. ConfigPanel — shrink Provider Selection to 2 fields only

  **What to do**:
  - In `ConfigPanel.tsx`: verify the Provider Selection category renders only the fields returned by the API (which now returns only 2 after Task 1)
  - Remove any rendering logic specific to the 8 removed fields (e.g., dropdown rendering for `rag_embed_provider`/`rag_rerank_provider` in `renderConfigInput`)
  - The `renderConfigInput` function's `item.options` check (dropdown rendering) should still work for any remaining fields that might have options, but the specific provider dropdowns will no longer appear because the API no longer returns those fields
  - Verify the remaining 2 fields (`rag_embed_dim_store`, `rag_embed_batch_size`) render correctly with their standard input controls (integer inputs with min/max)
  - No visual change needed — the category just has fewer fields now

  **Must NOT do**:
  - Do NOT change the ConfigPanel layout, category sidebar, or other categories
  - Do NOT remove the `renderConfigInput` dropdown support — other categories may use options in the future

  **Recommended Agent Profile**:
  - **Category**: `visual-engineering`
    - Reason: Verify UI renders correctly after backend metadata change, ensure no broken rendering paths
  - **Skills**: [`playwright`]

  **Parallelization**:
  - **Can Run In Parallel**: YES
  - **Parallel Group**: Wave 3 (with Tasks 6, 7)
  - **Blocks**: Task 11
  - **Blocked By**: Task 1

  **References**:
  - `ConfigPanel.tsx:222-238` — `renderConfigInput` dropdown rendering
  - `ConfigPanel.tsx:395-414` — Config item rendering loop

  **Acceptance Criteria**:
  - [ ] Provider Selection category shows exactly 2 fields
  - [ ] The 2 fields are `rag_embed_dim_store` and `rag_embed_batch_size`
  - [ ] Both fields render with integer input controls
  - [ ] No dropdown controls visible in Provider Selection category

  **QA Scenarios**:

  ```
  Scenario: ConfigPanel shows only 2 Provider Selection fields
    Tool: Playwright
    Steps:
      1. Navigate to Configuration page
      2. Click "Provider Selection" in category sidebar
      3. expect(page.locator('[data-category="Provider Selection"] [data-testid*="config-select"], [data-category="Provider Selection"] .config-item-card')).toHaveCount(2)
    Expected Result: Exactly 2 config fields visible
    Evidence: .omo/evidence/task-8-config-panel.png

  Scenario: No dropdown controls in Provider Selection
    Tool: Playwright
    Steps:
      1. Navigate to Configuration, Provider Selection
      2. expect(page.locator('[data-category="Provider Selection"] select.form-select')).toHaveCount(0)
    Expected Result: No select dropdowns
    Evidence: .omo/evidence/task-8-no-dropdowns.png
  ```

  **Commit**: YES (groups with Wave 3)
  - Message: `refactor(ui): shrink ConfigPanel Provider Selection to 2 system-level fields`
  - Files: `ConfigPanel.tsx` (if any rendering changes needed)

---

- [x] 9. ProvidersPage — readiness badge lifecycle + polling

  **What to do**:
  - Readiness badges update in real-time:
    - On page load: show current `readiness_status` from profile data
    - Add a "Check Readiness" action (icon on card hover) that calls `POST /v1/llm-profiles/{id}/readiness`
    - During readiness check: badge shows spinner + "Checking..."
    - On completion: badge updates to new status (Ready/Not Ready/Degraded)
  - For active profiles: poll readiness every 5 minutes to detect stale status
  - Show "Readiness stale" indicator if last check was > 15 min ago

  **Must NOT do**:
  - Do NOT auto-run readiness checks on page load (only on explicit user action or polling for active)
  - Do NOT block card selection during readiness polling

  **Recommended Agent Profile**:
  - **Category**: `visual-engineering`
    - Reason: Badge state management, polling, API integration
  - **Skills**: [`playwright`]

  **Parallelization**:
  - **Can Run In Parallel**: YES
  - **Parallel Group**: Wave 4 (with Tasks 10, 11, 12)
  - **Blocks**: Task 11
  - **Blocked By**: Task 6

  **References**:
  - `main.py:6895-7158` — Readiness probe handler
  - `ProvidersPage.tsx:77-85` — READINESS_LABELS (badge styles)

  **Acceptance Criteria**:
  - [ ] Check Readiness button triggers POST /v1/llm-profiles/{id}/readiness
  - [ ] Badge updates after check completes
  - [ ] Active profiles poll readiness every 5 minutes
  - [ ] Stale badge indicator when last check > 15 min

  **QA Scenarios**:

  ```
  Scenario: Readiness check updates badge
    Tool: Playwright
    Preconditions: A profile with readiness_status='not_ready'
    Steps:
      1. Hover over card, click Check Readiness icon
      2. expect badge to show "Checking..."
      3. Wait for API response
      4. expect badge to update to final status
    Expected Result: Badge transitions through states correctly
    Evidence: .omo/evidence/task-9-readiness-check.png
  ```

  **Commit**: YES (groups with Wave 4)
  - Message: `feat(ui): add readiness badge lifecycle with explicit check and polling`
  - Files: `ProvidersPage.tsx`

---

- [x] 10. ProvidersPage — legacy fallback notice + empty states

  **What to do**:
  - When zero profiles exist for ALL kinds: show a page-top notice banner
    > "No provider profiles configured. Using legacy provider settings from .env. Create profiles for fine-grained control."
  - When zero profiles exist for a specific kind (but other kinds have profiles): show inline notice in that section
    > "No embedding profiles. Using legacy: [jina/local]. Create one to customize."
  - Read the current legacy provider value from the profile list response or config (if `active_profile_id` is null, system is using legacy)
  - Provide a CTA button in the notice to create first profile for that kind

  **Must NOT do**:
  - Do NOT build a migration wizard or auto-import from .env
  - Do NOT show the legacy notice when profiles exist and are active

  **Recommended Agent Profile**:
  - **Category**: `visual-engineering`
    - Reason: Conditional rendering, notice styling, CTA integration
  - **Skills**: [`playwright`]

  **Parallelization**:
  - **Can Run In Parallel**: YES
  - **Parallel Group**: Wave 4 (with Tasks 9, 11, 12)
  - **Blocks**: Task 11
  - **Blocked By**: Task 4

  **References**:
  - `main.py:6571` — `/v1/provider-profiles/active` endpoint (returns `active_profile_id: null` when none)
  - `useApi.ts` — Legacy config value detection

  **Acceptance Criteria**:
  - [ ] Zero profiles for ALL kinds: page-top banner visible
  - [ ] Zero profiles for ONE kind: per-section notice visible
  - [ ] Profiles exist: no legacy notice anywhere
  - [ ] CTA button in notice opens create modal for that kind

  **QA Scenarios**:

  ```
  Scenario: Legacy notice appears when zero profiles
    Tool: Playwright
    Preconditions: Clear all profiles via API
    Steps:
      1. Navigate to Providers page
      2. expect(page.locator('[data-testid="legacy-fallback-notice"]')).toBeVisible()
      3. expect notice text to contain "legacy provider settings"
    Expected Result: Notice visible with CTA
    Evidence: .omo/evidence/task-10-legacy-notice.png

  Scenario: Notice disappears when profiles exist
    Tool: Playwright
    Preconditions: Create at least 1 active profile
    Steps:
      1. Navigate to Providers page
      2. expect(page.locator('[data-testid="legacy-fallback-notice"]')).toHaveCount(0)
    Expected Result: No notice
    Evidence: .omo/evidence/task-10-no-notice.png
  ```

  **Commit**: YES (groups with Wave 4)
  - Message: `feat(ui): add legacy fallback notice and per-kind empty states`
  - Files: `ProvidersPage.tsx`

---

- [x] 11. Playwright E2E — full card → select → verify active flow

  **What to do**:
  - Write a comprehensive Playwright test that exercises the complete user flow:
    1. Navigate to Providers page
    2. Verify 3 kind sections render
    3. Create a profile via the Add Profile modal (test all 3 kinds)
    4. Verify cards appear in correct sections with correct params
    5. Run readiness check on a profile
    6. Click-to-select activates the profile
    7. Verify active indicator appears, other cards of same kind deactivate
    8. Navigate to ConfigPanel, verify Provider Selection shows only 2 fields
    9. Navigate to AdminModelSetup, verify only LLM group
    10. Verify no UUIDs visible anywhere
  - Save screenshots and evidence throughout

  **Must NOT do**:
  - Do NOT skip any step — this is the comprehensive verification
  - Do NOT rely on manual inspection — all assertions automated

  **Recommended Agent Profile**:
  - **Category**: `visual-engineering`
    - Reason: Full Playwright E2E test with 10+ steps, cross-page navigation
  - **Skills**: [`playwright`]
    - `playwright`: Browser automation for complete flow

  **Parallelization**:
  - **Can Run In Parallel**: NO
  - **Parallel Group**: Wave 4 (after Tasks 6-10)
  - **Blocks**: F1-F4
  - **Blocked By**: Tasks 6, 7, 8, 9, 10

  **References**:
  - `dashboard/frontend/e2e/provider-flow.spec.ts` — Existing Playwright test (if exists)
  - All plan tasks — this E2E tests everything

  **Acceptance Criteria**:
  - [ ] Playwright test passes: create profile, check readiness, select, verify active
  - [ ] Test covers all 3 kinds
  - [ ] Cross-page verification: ConfigPanel and AdminModelSetup checked
  - [ ] No UUIDs visible assertion passes

  **QA Scenarios**:
  - The entire task IS a QA scenario — it produces evidence for everything above.

  ```
  Scenario: Full E2E flow from card creation to activation
    Tool: Playwright
    Steps: (as described in What to do)
    Expected Result: All assertions pass, screenshots saved
    Evidence: .omo/evidence/task-11-e2e-flow.mp4 (or sequential screenshots)
  ```

  **Commit**: YES (groups with Wave 4)
  - Message: `test(e2e): add Playwright E2E test for full card-to-activation flow`
  - Files: `dashboard/frontend/e2e/provider-cards.spec.ts`

---

- [x] 12. Code quality pass — lint, typecheck, format

  **What to do**:
  - Run `ruff check dashboard/` and fix any issues in changed files
  - Run `mypy dashboard/` and fix any type errors
  - Run `cd dashboard/frontend && npx tsc --noEmit` and fix any TS errors
  - Run `uv run pytest dashboard/backend/tests/test_llm_provider_profiles_api.py -v` to confirm no API regression
  - Run `uv run pytest dashboard/backend/tests/test_admin_models_api.py -v` to confirm test pass
  - Remove any console.log, commented-out code, unused imports in changed files
  - Verify no `as any` or `@ts-ignore` in new TypeScript code

  **Must NOT do**:
  - Do NOT modify files outside the plan scope
  - Do NOT change ruff/mypy/tsc config

  **Recommended Agent Profile**:
  - **Category**: `quick`
    - Reason: Standard lint/typecheck pass, fix issues

  **Parallelization**:
  - **Can Run In Parallel**: YES
  - **Parallel Group**: Wave 4 (with Tasks 9, 10, 11)
  - **Blocks**: F1-F4
  - **Blocked By**: Tasks 3, 4, 6, 7, 8

  **Acceptance Criteria**:
  - [ ] `ruff check dashboard/` → clean
  - [ ] `mypy dashboard/` → clean
  - [ ] `tsc --noEmit` in `dashboard/frontend/` → clean
  - [ ] All backend tests pass

  **QA Scenarios**:

  ```
  Scenario: All static checks pass
    Tool: Bash
    Steps:
      1. uv run ruff check dashboard/ && echo "ruff: PASS"
      2. uv run mypy dashboard/ && echo "mypy: PASS"
      3. cd dashboard/frontend && npx tsc --noEmit && echo "tsc: PASS"
      4. uv run pytest dashboard/backend/tests/ -v -q
    Expected Result: All commands exit 0
    Evidence: .omo/evidence/task-12-code-quality.txt
  ```

  **Commit**: YES (groups with Wave 4)
  - Message: `chore: lint, typecheck, and format pass after provider cards v2`
  - Files: Any files touched by preceding commits

---

## Final Verification Wave (MANDATORY — after ALL implementation tasks)

> 4 review agents run in PARALLEL. ALL must APPROVE. Present consolidated results to user and get explicit "okay" before completing.

- [x] F1. **Plan Compliance Audit** — `oracle`
  Read the plan end-to-end. For each "Must Have": verify implementation exists. For each "Must NOT Have": search codebase for forbidden patterns — reject with file:line if found. Check evidence files exist in `.omo/evidence/`. Compare deliverables against plan.
  Output: `Must Have [N/N] | Must NOT Have [N/N] | Tasks [N/N] | VERDICT: APPROVE/REJECT`

- [x] F2. **Code Quality Review** — `unspecified-high`
  Run `ruff check`, `mypy`, `tsc --noEmit`, `pytest`. Review all changed files for: `as any`/`@ts-ignore`, empty catches, console.log, commented-out code, unused imports. Check AI slop: excessive comments, over-abstraction, generic names.
  Output: `Build [PASS/FAIL] | Lint [PASS/FAIL] | Tests [N pass/N fail] | VERDICT`

- [x] F3. **Real Manual QA** — `unspecified-high` (+ `playwright` skill)
  Start from clean state. Execute EVERY QA scenario from EVERY task. Test cross-task integration. Test edge cases: empty state, rapid clicks, network failure. Save to `.omo/evidence/final-qa/`.
  Output: `Scenarios [N/N pass] | Integration [N/N] | Edge Cases [N tested] | VERDICT`

- [x] F4. **Scope Fidelity Check** — `deep`
  For each task: read "What to do", read actual diff. Verify 1:1 — everything in spec was built, nothing beyond spec was built. Check "Must NOT do" compliance. Detect cross-task contamination. Flag unaccounted changes.
  Output: `Tasks [N/N compliant] | Contamination [CLEAN/N issues] | Unaccounted [CLEAN/N files] | VERDICT`

---

## Commit Strategy

- **1-2**: `refactor(api): remove 8 provider config metadata entries` + `test(api): remove embedding/reranker tests` — `main.py`, `test_admin_models_api.py`
- **3**: `refactor(ui,api): remove embedding/reranker from AdminModelSetup` — `AdminModelSetup.tsx`, `main.py`
- **4-5**: `feat(ui): rebuild ProvidersPage with card grid + multi-kind fetching` — `ProvidersPage.tsx`, `useApi.ts`
- **6-7**: `feat(ui): add click-to-select and kind-specific modal to provider cards` — `ProvidersPage.tsx`
- **8**: `refactor(ui): shrink ConfigPanel Provider Selection to 2 fields` — `ConfigPanel.tsx`
- **9-10**: `feat(ui): readiness badges + legacy fallback notices` — `ProvidersPage.tsx`
- **11**: `test(e2e): Playwright E2E for card-to-activation flow` — `provider-cards.spec.ts`
- **12**: `chore: lint, typecheck, format pass` — various

---

## Success Criteria

### Verification Commands
```bash
# Backend tests
uv run pytest dashboard/backend/tests/test_admin_models_api.py -v
uv run pytest dashboard/backend/tests/test_llm_provider_profiles_api.py -v

# Static checks
uv run ruff check dashboard/
uv run mypy dashboard/
cd dashboard/frontend && npx tsc --noEmit

# E2E
npx playwright test --config=dashboard/frontend/playwright.config.ts provider-cards
```

### Final Checklist
- [x] All "Must Have" present: click-to-select, cards with params, 3 kind sections, ConfigPanel 2 fields, AdminModelSetup cleaned
- [x] All "Must NOT Have" absent: no API changes, no DB changes, no new deps, no UUIDs in DOM, no inline editing
- [x] All backend tests pass
- [x] Static checks clean

