# Qwen LLM 8087 Provider Surfaces

## TL;DR
> **Summary**: Align every dashboard LLM surface for `Qwen3.5-4B-Q4_K_M` to `https://localhost:8087/v1`, including create wizard, saved profile defaults/display, and advanced readiness diagnostics, while leaving embed/rerank/OCR Local VRAG services on `https://localhost:9443`.
> **Deliverables**:
> - Backend LLM profile catalog distinguishes Qwen chat LLM on 8087 from Local VRAG embed/rerank/OCR on 9443.
> - Frontend create wizard and profile card defaults display 8087 for Qwen LLM presets.
> - Advanced readiness `llm` diagnostics probe 8087 for Qwen chat, not 9443.
> - Tests and mocked Playwright contract updated.
> **Effort**: Quick
> **Parallel**: NO
> **Critical Path**: Backend catalog/diagnostics mapping → frontend fallback/test fixtures → focused tests/e2e → restart/runtime override verification

## Context
### Original Request
User first asked to change the Qwen3.5 chat LLM port to `8087`, then clarified: “no, both create wizard, profile and advanced readness part”.

### Interview Summary
No further preference needed: the requested target is explicit. The only technical boundary is preserving `9443` for embed/rerank/OCR local services.

### Research Findings
- `ProviderConfig.tsx` fallback catalog: Local VRAG currently shows `https://localhost:9443`; Ollama/local server shows `https://localhost:8087/v1`.
- `main.py` LLM catalog: Local VRAG catalog default is overwritten from `config.local_vrag_api_base`, which is intended for local embed/rerank/OCR on `9443`.
- `main.py` advanced diagnostics: `provider_kind == "llm" && provider_name == "local_vrag"` maps endpoint/model to `local_vrag_api_base` / `local_vrag_llm_model`, causing LLM readiness to use `9443`.
- Profile cards display the stored `base_url`; fixing create defaults ensures new Qwen profiles show `8087`, but existing 9443 profiles may need edit/recreate unless a migration is explicitly added.

### Metis Review (gaps addressed)
- Not run yet; this is a small corrective plan. If executing through Sisyphus, run a quick Metis pass only if the orchestrator requires it.

## Work Objectives
### Core Objective
Make Qwen3.5 LLM configuration consistently use `https://localhost:8087/v1` across dashboard create wizard, profile data/display, and advanced readiness diagnostics.

### Deliverables
- Backend `LLM_PROFILE_CATALOG.local_vrag` or equivalent local Qwen chat preset uses `https://localhost:8087/v1` for the LLM profile creation path.
- Backend advanced provider diagnostics for `provider_kind="llm"` and local Qwen provider uses `openai_base_url`/`openai_model` (`8087`/`Qwen3.5-4B-Q4_K_M`) instead of `local_vrag_api_base` (`9443`).
- Frontend fallback catalog and tests mirror backend defaults.
- Runtime config override remains `.env`-free.

### Definition of Done (verifiable conditions with commands)
- `uv run pytest dashboard/backend/tests/test_llm_provider_profiles_api.py dashboard/backend/tests/test_provider_config_api.py dashboard/backend/tests/test_query_answer_synthesis.py tests/test_config_migration.py tests/contracts/test_provider_factories.py -q` passes.
- `cd dashboard/frontend && npm test -- ProviderConfig.test.tsx useLlmProviderProfiles.test.tsx --run` passes.
- `cd dashboard/frontend && npm run test:e2e:mocked-contract` passes.
- Live `/v1/llm-profiles` catalog shows Qwen LLM create defaults on `https://localhost:8087/v1`.
- Live `/v1/providers/config` advanced diagnostics for `llm` selected/local Qwen path shows endpoint `https://localhost:8087/v1`.

### Must Have
- Qwen3.5 LLM model: `Qwen3.5-4B-Q4_K_M`.
- Qwen3.5 LLM endpoint: `https://localhost:8087/v1`.
- Embed/rerank/OCR endpoint remains `https://localhost:9443`.
- Dashboard flows still do not write `.env`.

### Must NOT Have
- Do not change embedding/reranker/OCR readiness to 8087.
- Do not point Qwen chat LLM at `https://localhost:9443` in create wizard/profile defaults/advanced readiness.
- Do not expose or require API keys for local Qwen LLM profile creation.

## Verification Strategy
> ZERO HUMAN INTERVENTION - all verification is agent-executed.
- Test decision: tests-after; existing pytest/Vitest/Playwright coverage.
- QA policy: Every task has agent-executed scenarios.
- Evidence: `.sisyphus/evidence/qwen-llm-8087-provider-surfaces.txt`

## Execution Strategy
### Parallel Execution Waves
Wave 1: Single corrective implementation task.

### Dependency Matrix (full, all tasks)
- Task 1 has no dependencies and blocks final verification.

### Agent Dispatch Summary (wave → task count → categories)
- Wave 1 → 1 task → quick

## TODOs
> Implementation + Test = ONE task. Never separate.
> EVERY task MUST have: Agent Profile + Parallelization + QA Scenarios.

- [x] 1. Align Qwen LLM dashboard surfaces to port 8087

  **What to do**:
  1. In `dashboard/backend/main.py`, change LLM profile catalog behavior so the Qwen/local LLM creation preset uses `https://localhost:8087/v1` and `Qwen3.5-4B-Q4_K_M`.
  2. In `dashboard/backend/main.py`, update `_provider_config_field_names` so advanced diagnostics for `provider_kind == "llm"` and the local Qwen path uses `openai_base_url`/`openai_model`, not `local_vrag_api_base`, while embedding/reranker/OCR `local_vrag` continue using `local_vrag_api_base` on `9443`.
  3. In `dashboard/frontend/src/components/ProviderConfig.tsx`, make the create wizard fallback for the Qwen local LLM preset use `https://localhost:8087/v1` with `Qwen3.5-4B-Q4_K_M`.
  4. Update backend tests, frontend tests, and mocked e2e fixtures to assert Qwen LLM create/profile/advanced readiness paths use 8087 and embed/rerank/OCR remain 9443.
  5. Apply runtime overrides through `/api/config` if the running local server still has old persisted overrides.

  **Must NOT do**:
  - Do not move `rag_embed_api_base`, `rag_rerank_api_base`, `rag_ocr_provider`, or Local VRAG embed/rerank/OCR diagnostics from 9443 to 8087.
  - Do not write `.env`.
  - Do not delete existing user profiles unless explicitly asked.

  **Recommended Agent Profile**:
  - Category: `quick` - Reason: targeted backend/frontend defaults plus focused tests.
  - Skills: [`playwright`] - Needed for browser verification of create wizard/profile display.
  - Omitted: [`git-master`] - No commit requested.

  **Parallelization**: Can Parallel: NO | Wave 1 | Blocks: final verification | Blocked By: none

  **References**:
  - Pattern: `dashboard/backend/main.py:3176-3233` - LLM profile catalog and runtime catalog overrides.
  - Pattern: `dashboard/backend/main.py:4344-4395` - advanced diagnostics provider field mapping.
  - Pattern: `dashboard/frontend/src/components/ProviderConfig.tsx:50-83` - frontend fallback create wizard catalog.
  - Pattern: `dashboard/frontend/src/components/ProviderConfig.tsx:723-727` - profile card base URL/model display.
  - Test: `dashboard/backend/tests/test_llm_provider_profiles_api.py` - LLM catalog/profile/readiness contract tests.
  - Test: `dashboard/backend/tests/test_provider_config_api.py` - advanced provider diagnostics/readiness tests.
  - Test: `dashboard/frontend/e2e/task34-mocked-dashboard-contract.spec.ts` - dashboard create/profile mocked browser contract.

  **Acceptance Criteria**:
  - [ ] `GET /v1/llm-profiles` catalog returns Qwen local LLM create default base URL `https://localhost:8087/v1` and model `Qwen3.5-4B-Q4_K_M`.
  - [ ] A newly created Qwen local LLM profile stores/displays base URL `https://localhost:8087/v1`.
  - [ ] `GET /v1/providers/config` advanced diagnostics for LLM selected/local Qwen shows endpoint URL `https://localhost:8087/v1`.
  - [ ] Embedding/reranker/OCR diagnostics still show/use `https://localhost:9443` where Local VRAG applies.
  - [ ] Required focused pytest, Vitest, build, and mocked Playwright commands pass.

  **QA Scenarios**:
  ```
  Scenario: Create wizard/profile uses 8087 for Qwen LLM
    Tool: Playwright
    Steps: Open `https://localhost:5173/#/providers`; select the local Qwen LLM preset; inspect DISPLAY NAME, BASE URL, MODEL; create profile with unique name.
    Expected: BASE URL is `https://localhost:8087/v1`; MODEL is `Qwen3.5-4B-Q4_K_M`; created profile card shows the same values.
    Evidence: .sisyphus/evidence/qwen-llm-8087-create-profile.txt

  Scenario: Advanced readiness keeps LLM on 8087 and non-LLM local services on 9443
    Tool: Bash
    Steps: Query `GET /v1/providers/config`; inspect `providers.llm` option for local Qwen endpoint and `providers.embedding`/`providers.reranker`/OCR local endpoints.
    Expected: LLM endpoint is `https://localhost:8087/v1`; embed/rerank/OCR Local VRAG endpoints remain `https://localhost:9443`.
    Evidence: .sisyphus/evidence/qwen-llm-8087-advanced-readiness.json
  ```

  **Commit**: NO | Message: `fix(dashboard): align qwen llm provider defaults` | Files: [only if user requests commit]

## Final Verification Wave (MANDATORY — after ALL implementation tasks)
> 4 review agents run in PARALLEL. ALL must APPROVE. Present consolidated results to user and get explicit "okay" before completing.
> **Do NOT auto-proceed after verification. Wait for user's explicit approval before marking work complete.**
> **Never mark F1-F4 as checked before getting user's okay.** Rejection or user feedback -> fix -> re-run -> present again -> wait for okay.
- [x] F1. Plan Compliance Audit — oracle
- [x] F2. Code Quality Review — unspecified-high
- [x] F3. Real Manual QA — unspecified-high (+ playwright)
- [x] F4. Scope Fidelity Check — deep

## Commit Strategy
- Do not commit unless explicitly requested.

## Success Criteria
- Dashboard create wizard, saved profile display, and advanced readiness/provider diagnostics all point Qwen3.5 LLM at `https://localhost:8087/v1`.
- Embed/rerank/OCR local services remain on `https://localhost:9443`.
