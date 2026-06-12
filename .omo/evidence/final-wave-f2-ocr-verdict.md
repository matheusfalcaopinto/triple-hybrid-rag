## F2: Code Quality Review

### Automated Checks
- [x] `npx tsc --noEmit` (dashboard/frontend) — **PASS** (zero errors)
- [x] `uv run ruff check dashboard/` — **FAIL** (34 errors, all pre-existing; see notes)
- [x] No console.log in changed files — **PASS**
- [x] No TODO/FIXME/HACK stubs — **PASS**
- [x] No `as any`, `@ts-ignore` in changed code — **PASS**

### Ruff Error Breakdown
All 34 ruff errors are **pre-existing** in `dashboard/backend/main.py` and are not caused by the OCR changes in this plan:

| Count | Rule | Location | Nature |
|-------|------|----------|--------|
| 33 | E402 | lines 15–77 (every import block) | Module docstring (line 3) follows `from __future__ import annotations` (line 1); ruff treats `from __future__` as a non-docstring statement preceding the docstring, flagging all subsequent regular imports. This is a false-positive pattern — the file is valid Python and these imports have been in place since before Wave-F2. |
| 1 | N806 | line 6560 (`LEGACY_OPTIONS`) | Variable naming convention violation pre-existing since commit d8aefe3 (LLM profile legacy options). |

**Mitigation**: These should be addressed in a separate cleanup sweep, not in the OCR profile plan.

### Code Review
- [x] **Type definitions correct and complete** — `ProviderKind` in `types/index.ts` (line 200) already includes `"ocr"`. All interfaces (`LlmProviderProfile`, `LlmProfileCreatePayload`, `LlmProfileUpdatePayload`, etc.) are kind-agnostic and accommodate OCR naturally.
- [x] **Component patterns consistent** — `ProvidersPage.tsx` handles OCR with the exact same patterns as Embedding and Reranker: `KIND_PROVIDER_TYPES.ocr` (line 34), `KIND_LABELS.ocr` (line 41), `useLlmProfiles('ocr')` hooks (line 566), `ProviderKindSection` rendering (lines 1058–1075), OCR-specific form fields (lines 1266–1323), and `ProfileCard` metadata rendering (lines 250–269).
- [x] **No scope creep** — All changes are provider-profile scaffolding for OCR. No new ingestion logic, no OCR runtime inference, no new API surface beyond reusing existing `/v1/providers/*` endpoints.
- [x] **Backend probe logic correct** — OCR readiness probe (`main.py:7396–7399`) is a no-op config check:
  ```python
  elif provider_kind == "ocr":
      condition_status.setdefault("ModelCompatible", True)
      condition_status.setdefault("Reachable", True)
      condition_status["Ready"] = True
  ```
  This matches the README expectation: "just config check, no runtime OCR inference." OCR is marked ready immediately since there's no standardized OCR health endpoint to probe.

### VERDICT: APPROVE

**Notes**:
- The 34 pre-existing ruff errors in `main.py` are not blockers for this plan.
- OCR provider profiles follow the existing LLM/Embedding/Reranker UI and API patterns exactly, with no deviation.
- The OCR probe is correctly implemented as a config-only pass-through, deferring actual OCR readiness validation to future provider-specific implementations.
