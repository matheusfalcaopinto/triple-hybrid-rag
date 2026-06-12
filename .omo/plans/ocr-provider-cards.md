# OCR Provider Cards + Selection

## TL;DR

> **Quick Summary**: Add OCR as a 4th provider kind on the Providers page (cards, modal, readiness) and as a dropdown in ConfigPanel's Provider Selection section. OCR profiles represent which OCR engine (qwen/deepseek) and API endpoint to use.
>
> **Deliverables**:
> - ProvidersPage: OCR kind section with cards, create/edit modal, readiness, activation
> - ConfigPanel: `rag_ocr_provider` dropdown populated from active OCR profiles
> - Backend: OCR readiness probe, config metadata with OCR options
> - Types: `ProviderKind` extended with `"ocr"`
>
> **Estimated Effort**: Short
> **Parallel Execution**: YES — 2 waves
> **Critical Path**: Task 1 → Task 2 → Task 5 → F1–F4

---

## Context

### Original Request
User wants OCR cards visible on the Providers page alongside LLM/Embedding/Reranker, with selection available in ConfigPanel's Provider Selection dropdown. The VRAG server on port 5455 already has an OCR model registered ("ocr", type: "ocr:ready").

### Research Findings
- **`ProviderKind`** is defined in `dashboard/frontend/src/types/index.ts:200` as `"llm" | "embedding" | "reranker"` — needs `"ocr"` added
- **`KIND_PROVIDER_TYPES`** in ProvidersPage.tsx:30 maps kinds to available provider types — needs OCR entry
- **DB schema** (`database/schema.sql:392`): `rag_llm_provider_profiles` table uses generic columns + `config JSONB`. The unique index (`tenant_id, provider_kind WHERE is_active=TRUE`) allows one active per kind — no schema change needed
- **Existing OCR config** (`src/triple_hybrid_rag/config.py`):
  - `rag_ocr_mode` (qwen/deepseek/off/auto), `rag_ocr_auto_preferred`, `rag_ocr_auto_threshold`
  - `rag_ocr_api_base` (default `http://127.0.0.1:1234/v1`), `rag_ocr_model` (default `qwen3-vl-8b`)
  - `rag_ocr_enabled`, `rag_deepseek_ocr_api_base`, `rag_deepseek_ocr_model`
- **VRAG server**: OCR model available but no dedicated `/v1/ocr` API endpoint — OCR runs through the local Qwen3-VL pipeline (ingestion/ocr.py), not as a runtime API call like embeddings/rerank
- **Readiness approach**: OCR readiness checks `Configured` + basic endpoint reachability. Simpler than embedding/reranker probes since there's no standard OCR "inference" endpoint to validate
- **ConfigPanel**: Backend `get_config_metadata()` already populates provider dropdowns from active profiles (added in previous session). Adding OCR requires adding `rag_ocr_provider` to the metadata dict + populating options

---

## Work Objectives

### Core Objective
Add OCR as a 4th provider kind with cards, create/edit, readiness, activation, and config dropdown — using the same patterns established for LLM/Embedding/Reranker.

### Concrete Deliverables
- ProvidersPage: OCR kind section with card grid, add-profile button, empty state
- ProfileCard: OCR-specific params displayed (engine, model, api_base)
- Create/Edit modal: OCR kind with engine selection (qwen/deepseek), model, api_base fields
- Readiness: OCR probe checking configuration validity
- Activation: click-to-select sets `is_active=TRUE` for chosen OCR profile
- ConfigPanel: `rag_ocr_provider` dropdown with active OCR profiles as options
- Types: `ProviderKind` extended, OCR added to all kind loops

### Definition of Done
- [ ] Playwright: Providers page shows 4 kind sections (LLM, Embedding, Reranker, OCR)
- [ ] Playwright: OCR card renders with engine, model, api_base
- [ ] Playwright: Create OCR profile via modal, verify card appears
- [ ] Playwright: Readiness check runs on OCR profile
- [ ] Playwright: Activate OCR profile via click-to-select
- [ ] Playwright: ConfigPanel Provider Selection shows OCR dropdown with active profiles
- [ ] Backend: `GET /api/config` includes `rag_ocr_provider` with options
- [ ] No new npm dependencies, no DB schema changes
- [ ] Zero TypeScript errors, ruff/mypy clean on touched files

### Must Have
- OCR as 4th kind on ProvidersPage with cards
- OCR create/edit modal with engine/model/api_base fields
- OCR readiness check
- OCR activation (click-to-select)
- OCR dropdown in ConfigPanel Provider Selection

### Must NOT Have (Guardrails)
- **NO DB schema changes** — use existing `config JSONB` for OCR-specific fields
- **NO new npm dependencies**
- **NO new API routes** — reuse existing `/v1/llm-profiles*` endpoints
- **NO OCR inference in the readiness probe** — check config only, don't run actual OCR
- **NO removal of .env-based OCR config** — profiles are additive, legacy still works
- **NO change to ingestion OCR pipeline** — only add the selection surface

---

## Verification Strategy

### Test Decision
- **Infrastructure exists**: YES
- **Automated tests**: Tests-after (existing Playwright E2E + backend tests)
- **Framework**: pytest (backend), Playwright (frontend)

### QA Policy
Evidence saved to `.omo/evidence/task-{N}-{scenario-slug}.{ext}`.
- API: Bash (curl)
- Frontend: Playwright

---

## Execution Strategy

### Parallel Execution Waves

```
Wave 1 (Start Immediately — types + backend):
├── Task 1: Extend types and backend for OCR kind [quick]
├── Task 2: Add OCR readiness probe + config metadata [quick]
├── Task 3: ProvidersPage — OCR kind section + card display [visual-engineering]

Wave 2 (After Wave 1 — interactivity + polish):
├── Task 4: ProvidersPage — OCR create/edit modal [visual-engineering]
├── Task 5: Playwright E2E OCR flow verification [visual-engineering]

Wave FINAL (After ALL — parallel reviews):
├── Task F1: Plan compliance audit (oracle)
├── Task F2: Code quality review (unspecified-high)
├── Task F3: Real manual QA (unspecified-high)
└── Task F4: Scope fidelity check (deep)
```

### Dependency Matrix

| Task | Blocked By | Blocks |
|------|-----------|--------|
| 1 | - | 2, 3, 4 |
| 2 | 1 | 5 |
| 3 | 1 | 4, 5 |
| 4 | 1, 3 | 5 |
| 5 | 2, 3, 4 | F1-F4 |

---

## TODOs

- [x] 1. Extend types and backend for OCR provider kind

  **What to do**:
  - `dashboard/frontend/src/types/index.ts:200`: Change `ProviderKind` from `"llm" | "embedding" | "reranker"` to `"llm" | "embedding" | "reranker" | "ocr"`
  - `ProvidersPage.tsx:30`: Add OCR to `KIND_PROVIDER_TYPES`:
    ```typescript
    ocr: ['local_vrag', 'openai_compatible'],
    ```
  - `ProvidersPage.tsx:543-559`: Add `ocr` key to `activating`, `activationError`, `legacyProviders` state records
  - `ProvidersPage.tsx:622-632`: Add `ocr` to `hookMap` and `setterMap` useMemo records
  - `ProvidersPage.tsx:851`: Change kind loop from `['llm', 'embedding', 'reranker']` to `['llm', 'embedding', 'reranker', 'ocr']`
  - `dashboard/backend/main.py:328`: The `LLMProfileCreatePayload.provider_kind` is already `str` (no enum) — no change needed for OCR creation
  - `dashboard/backend/main.py`: OCR sections in `_ADMIN_MODEL_GROUPS` — no change needed (OCR is not an admin model)
  - `dashboard/backend/main.py`: The `activate` endpoint deactivates all profiles; add `AND provider_kind = $4` filter so only profiles of the same kind are deactivated (this is a pre-existing bug affecting all kinds — fix it here)

  **Must NOT do**:
  - Do NOT change the DB schema
  - Do NOT add new API routes

  **Recommended Agent Profile**:
  - **Category**: `quick`
    - Reason: Type extensions and kind-loop additions across 2-3 files, pattern-following

  **Parallelization**:
  - **Can Run In Parallel**: NO
  - **Parallel Group**: Wave 1 (start immediately)
  - **Blocks**: Tasks 2, 3, 4
  - **Blocked By**: None

  **References**:
  - `dashboard/frontend/src/types/index.ts:200` — ProviderKind definition
  - `ProvidersPage.tsx:30-34` — KIND_PROVIDER_TYPES
  - `ProvidersPage.tsx:543-559, 622-632, 851, 935, 949, 966, 983` — All kind-loop locations
  - `dashboard/backend/main.py` — Activate endpoint for per-kind deactivation fix

  **Acceptance Criteria**:
  - [ ] `npx tsc --noEmit` in `dashboard/frontend/` → clean
  - [ ] Creating an OCR profile via API returns 201

  **QA Scenarios**:

  ```
  Scenario: TypeScript compiles with OCR kind added
    Tool: Bash (npx tsc)
    Steps:
      1. cd dashboard/frontend && npx tsc --noEmit
    Expected Result: Exit code 0, no errors
    Evidence: .omo/evidence/task-1-tsc.txt

  Scenario: OCR profile can be created via API
    Tool: Bash (curl)
    Steps:
      1. POST /v1/llm-profiles with provider_kind="ocr"
    Expected Result: 201 Created, profile returned with provider_kind="ocr"
    Evidence: .omo/evidence/task-1-create-ocr.json
  ```

  **Commit**: YES
  - Message: `feat(types,ui,api): add OCR as 4th provider kind`
  - Files: `types/index.ts`, `ProvidersPage.tsx`, `main.py`

---

- [x] 2. Add OCR readiness probe + config metadata dropdown

  **What to do**:
  - In `dashboard/backend/main.py`, add an OCR probe block in `check_llm_profile_readiness()` (after the reranker block, before the LLM block):
    ```python
    elif provider_kind == "ocr":
        # OCR readiness: check Configured only (no runtime inference probe)
        condition_status.setdefault("ModelCompatible", True)
        condition_status.setdefault("Reachable", True)
        condition_status["Ready"] = True
    ```
    OCR doesn't have a standard inference endpoint like `/v1/embeddings` — readiness means "configured correctly."
  - In `_build_config_metadata()`, add to Provider Selection category:
    ```python
    "rag_ocr_provider": {"category": "Provider Selection", "type": "select", "description": "Active OCR provider profile"},
    ```
  - In `get_config_metadata()`, add OCR kind to the options population:
    ```python
    if "ocr" in kind_map:
        metadata["rag_ocr_provider"]["options"] = kind_map["ocr"]
    ```

  **Must NOT do**:
  - Do NOT attempt to run OCR inference in the readiness probe

  **Recommended Agent Profile**:
  - **Category**: `quick`
    - Reason: Two small additions following existing patterns

  **Parallelization**:
  - **Can Run In Parallel**: YES (but Task 1 blocks it)
  - **Parallel Group**: Wave 1 (after Task 1)
  - **Blocks**: Task 5
  - **Blocked By**: Task 1

  **References**:
  - `dashboard/backend/main.py:7249-7351` — Existing readiness probe blocks
  - `dashboard/backend/main.py:710-712, 730-762` — Config metadata and options population

  **Acceptance Criteria**:
  - [ ] OCR profile passes readiness check
  - [ ] `GET /api/config` includes `rag_ocr_provider` with options

  **QA Scenarios**:

  ```
  Scenario: OCR profile passes readiness
    Tool: Bash (curl)
    Steps:
      1. POST /v1/llm-profiles/{id}/readiness for an OCR profile
      2. Assert ready=True
    Expected Result: ready=True
    Evidence: .omo/evidence/task-2-ocr-readiness.txt

  Scenario: Config API includes OCR provider dropdown
    Tool: Bash (curl)
    Steps:
      1. GET /api/config → check rag_ocr_provider has type=select and options populated
    Expected Result: type=select, options=[{value, label}]
    Evidence: .omo/evidence/task-2-config-ocr.txt
  ```

  **Commit**: YES (groups with Task 1)
  - Message: `feat(api): add OCR readiness probe and config dropdown`
  - Files: `main.py`

---

- [x] 3. ProvidersPage — OCR kind section + card display

  **What to do**:
  - Add OCR `<ProviderKindSection>` render after the Reranker section in ProvidersPage.tsx (around line 983):
    ```tsx
    <ProviderKindSection
      kind="ocr"
      label="OCR"
      profiles={profiles.ocr ?? []}
      ...
    />
    ```
  - In `ProfileCard` component, add OCR-specific params block:
    - OCR doesn't have `dimensions`, `task_query`, `task_passage`, or `top_n`
    - Display: `model` field and engine (from `provider_type` or a custom field in `config`)
    - If `provider_type` is `local_vrag`, show "Engine: Qwen3-VL" or "Engine: DeepSeek"
  - Add OCR kind label mapping: `OCR → "OCR"` in the kind label logic
  - The existing kind loops already handle the 4th kind since we added "ocr" to all arrays in Task 1

  **Must NOT do**:
  - Do NOT add OCR-specific columns to the DB — use existing fields or `config` JSONB
  - Do NOT remove or alter existing kind sections

  **Recommended Agent Profile**:
  - **Category**: `visual-engineering`
    - Reason: New kind section render + card display logic
  - **Skills**: [`playwright`]

  **Parallelization**:
  - **Can Run In Parallel**: NO
  - **Parallel Group**: Wave 1 (after Task 1)
  - **Blocks**: Tasks 4, 5
  - **Blocked By**: Task 1

  **References**:
  - `ProvidersPage.tsx:87-303` — ProfileCard component (params rendering)
  - `ProvidersPage.tsx:949-998` — Existing kind section renders
  - `ProvidersPage.tsx:199-242` — Kind-specific params display logic

  **Acceptance Criteria**:
  - [ ] OCR section renders with heading "OCR"
  - [ ] OCR card shows display_name, model, engine info
  - [ ] Empty state when zero OCR profiles
  - [ ] Add Profile card in OCR section

  **QA Scenarios**:

  ```
  Scenario: OCR section renders with cards
    Tool: Playwright
    Preconditions: At least 1 OCR profile via API
    Steps:
      1. Navigate to Providers page
      2. expect(h3 with text "OCR").toBeVisible()
      3. expect(profile cards in OCR section).toHaveCount(>=1)
    Expected Result: OCR section with cards visible
    Evidence: .omo/evidence/task-3-ocr-section.png
  ```

  **Commit**: YES (groups with Tasks 1-2)
  - Message: `feat(ui): add OCR kind section and card display to ProvidersPage`
  - Files: `ProvidersPage.tsx`

---

- [x] 4. ProvidersPage — OCR create/edit modal

  **What to do**:
  - Extend the existing create/edit modal to handle `provider_kind="ocr"`:
    - Engine selection: radio or select for "qwen" vs "deepseek"
    - Model field (text input)
    - API Base URL field (text input)
    - API Key field (optional, uses existing secret handling)
  - OCR kind pre-selection: clicking "Add Profile" in OCR section → form defaults to `provider_kind="ocr"`
  - Form validation: engine and model required, api_base required if not using defaults
  - On create: POST → refetch → OCR card appears
  - The existing modal already handles kind switching — add OCR form fields

  **Must NOT do**:
  - Do NOT create a separate modal — extend the existing one
  - Do NOT expose UUID in modal

  **Recommended Agent Profile**:
  - **Category**: `visual-engineering`
    - Reason: Modal extension with conditional form fields
  - **Skills**: [`playwright`]

  **Parallelization**:
  - **Can Run In Parallel**: NO
  - **Parallel Group**: Wave 2 (after Tasks 1, 3)
  - **Blocks**: Task 5
  - **Blocked By**: Tasks 1, 3

  **References**:
  - `ProvidersPage.tsx:440-570, 722-850, 1002-1219` — Existing modal pattern
  - `ProvidersPage.tsx:1055-1090` — Provider type selector in modal
  - `ProvidersPage.tsx:1060` — KIND_PROVIDER_TYPES usage in modal

  **Acceptance Criteria**:
  - [ ] OCR form shows engine (qwen/deepseek), model, api_base fields
  - [ ] Creating OCR profile via modal → new card appears
  - [ ] Validation blocks submission when engine or model missing

  **QA Scenarios**:

  ```
  Scenario: Create OCR profile via modal
    Tool: Playwright
    Steps:
      1. Navigate to Providers, OCR section
      2. Click "Add Profile" → modal opens with kind=ocr
      3. Select engine="qwen", enter model="qwen3-vl-8b"
      4. Submit → OCR card appears in section
    Expected Result: New OCR card rendered
    Evidence: .omo/evidence/task-4-create-ocr.png
  ```

  **Commit**: YES
  - Message: `feat(ui): extend create/edit modal for OCR kind`
  - Files: `ProvidersPage.tsx`

---

- [x] 5. Playwright E2E — full OCR flow verification

  **What to do**:
  - Write/extend Playwright test covering:
    1. Navigate to Providers page, verify 4 kind sections
    2. Create OCR profile via modal with engine=qwen, model=qwen3-vl-8b
    3. Verify OCR card renders with correct params
    4. Run readiness check on OCR profile
    5. Activate OCR profile (click-to-select)
    6. Verify active badge appears
    7. Navigate to ConfigPanel → Provider Selection → verify OCR dropdown with active profile
    8. Create a second OCR profile and verify it appears
    9. Verify ConfigPanel has 3 provider dropdowns (LLM, Embed, Rerank, OCR)

  **Must NOT do**:
  - Do NOT rely on manual inspection — all assertions automated

  **Recommended Agent Profile**:
  - **Category**: `visual-engineering`
    - Reason: Full Playwright E2E test
  - **Skills**: [`playwright`]

  **Parallelization**:
  - **Can Run In Parallel**: NO
  - **Parallel Group**: Wave 2 (after Tasks 2, 3, 4)
  - **Blocks**: F1-F4
  - **Blocked By**: Tasks 2, 3, 4

  **References**:
  - `dashboard/frontend/e2e/provider-cards-v2.spec.ts` — Existing E2E test pattern

  **Acceptance Criteria**:
  - [ ] Playwright test passes: create → readiness → activate → verify config dropdown
  - [ ] Screenshots captured at each step

  **QA Scenarios**: The entire task IS a QA scenario.

  **Commit**: YES
  - Message: `test(e2e): add OCR provider flow E2E test`
  - Files: `dashboard/frontend/e2e/provider-cards-ocr.spec.ts`

---

## Final Verification Wave

- [x] F1. **Plan Compliance Audit** — `oracle` — ✅ APPROVE
  Read the plan end-to-end. Verify all "Must Have" items present, all "Must NOT Have" absent. Check evidence files.
  Output: `Must Have [N/N] | Must NOT Have [N/N] | Tasks [N/N] | VERDICT: APPROVE/REJECT`

- [x] F2. **Code Quality Review** — `unspecified-high` — ✅ APPROVE
  Run ruff, mypy, tsc, pytest. Review changed files for slop, unused imports, console.log.
  Output: `Build [PASS/FAIL] | Lint [PASS/FAIL] | Tests [N pass/N fail] | VERDICT`

- [x] F3. **Real Manual QA** — `unspecified-high` (+ playright) — ✅ APPROVE
  Execute every QA scenario. Test cross-task integration. No UUIDs visible.
  Output: `Scenarios [N/N pass] | Integration [N/N] | VERDICT`

- [x] F4. **Scope Fidelity Check** — `deep` — ✅ APPROVE (pre-existing WT contamination only, OCR code spec-faithful)
  For each task: verify 1:1 spec-to-code. Check "Must NOT do" compliance. No scope creep.
  Output: `Tasks [N/N compliant] | Contamination [CLEAN/N] | VERDICT`

---

## Commit Strategy

- **1-3**: `feat(types,ui,api): add OCR as 4th provider kind with section cards` — `types/index.ts`, `ProvidersPage.tsx`, `main.py`
- **2**: `feat(api): add OCR readiness probe and config dropdown` — `main.py`
- **4**: `feat(ui): extend create/edit modal for OCR kind` — `ProvidersPage.tsx`
- **5**: `test(e2e): add OCR provider flow E2E test` — `provider-cards-ocr.spec.ts`

---

## Success Criteria

### Verification Commands
```bash
uv run ruff check dashboard/
uv run mypy dashboard/
cd dashboard/frontend && npx tsc --noEmit
uv run pytest dashboard/backend/tests/test_llm_provider_profiles_api.py -v
```

### Final Checklist
- [ ] OCR kind section visible on Providers page
- [ ] OCR cards display engine, model, api_base
- [ ] Create/edit modal supports OCR kind
- [ ] OCR readiness probe passes
- [ ] OCR activation works (click-to-select)
- [ ] ConfigPanel Provider Selection includes OCR dropdown
- [ ] No DB schema changes
- [ ] No new npm dependencies
