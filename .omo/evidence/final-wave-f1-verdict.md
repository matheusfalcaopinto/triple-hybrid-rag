# F1 — Plan Compliance Audit Verdict

**Plan**: `.omo/plans/provider-cards-v2.md`
**Audit Date**: 2026-06-10
**Auditor**: Oracle (F1 agent)

---

## Must Have [8/8] — ALL VERIFIED

| # | Requirement | Status | Evidence |
|---|-----------|--------|----------|
| 1 | Click-to-select: one-click activation on ready card | ✅ | `ProvidersPage.tsx:105-108` (`handleClick`), `:247-262` (Select button), `:666-694` (`handleActivate` with `PATCH /activate`) |
| 2 | Card display: display_name, kind-specific params, readiness badge, active indicator | ✅ | `ProvidersPage.tsx:167` (display_name), `:199-242` (LLM model / Embedding dimensions+task / Reranker model+top_n), `:176-194` (readinessBadge), `:171-173` (Active badge) |
| 3 | Three kind sections: LLM, Embedding, Reranker | ✅ | `ProvidersPage.tsx:949` (LLM), `:966` (Embedding), `:983` (Reranker) — three `ProviderKindSection` renders |
| 4 | ConfigPanel shrinkage: 8 fields removed, 2 kept | ✅ | `main.py:710-712` — only `rag_embed_dim_store` and `rag_embed_batch_size` under "Provider Selection" category. ConfigPanel.tsx dynamically renders API response. |
| 5 | AdminModelSetup: embedding + reranker groups removed entirely | ✅ | Backend: `main.py:2970-2972` filters out embedding/reranker from GET response. Frontend: `AdminModelSetup.tsx` (262 lines) has NO embedding/reranker sections — renders only API-returned models (now just LLM). |
| 6 | Backward compat: legacy notice when zero profiles configured | ✅ | `ProvidersPage.tsx:912-947` (page-top `legacy-fallback-notice` banner), `:404-428` (per-section empty state with legacy provider info), `:591-611` (fetches `/v1/providers/config` for legacy values) |
| 7 | No UUIDs visible in DOM | ✅ | Grep for `uuid|UUID` in ProvidersPage.tsx returned zero matches. `data-profile-id` (line 151) is a data attribute, not visible text. E2E test verifies via `innerText()` assertion (lines 278-300 of spec). |
| 8 | Tenant isolation preserved on all API calls | ✅ | `ProvidersPage.tsx:596` passes `X-Tenant-ID` header. `useApi.ts:1074` (`tenantHeaders()`), `:1094` all API calls include tenant header. |

---

## Must NOT Have [8/8] — NO VIOLATIONS FOUND

| # | Guardrail | Status | Evidence |
|---|----------|--------|----------|
| 1 | NO API contract changes to `/v1/llm-profiles*` | ✅ CLEAN | `useApi.ts:1089` uses existing `?kind=` param. No new routes, no response shape changes. Frontend .tsx has zero references to old config keys (`rag_embed_provider` etc). |
| 2 | NO DB schema changes to `rag_llm_provider_profiles` | ✅ CLEAN | No schema changes found. Plan explicitly forbids this; zero evidence of DB migration. |
| 3 | NO new npm dependencies | ✅ CLEAN | `package.json` shows unchanged prod deps: react 19.2.0, react-dom 19.2.0, react-force-graph-2d, reactflow. Dev deps unchanged. |
| 4 | NO inline editing on cards | ✅ CLEAN | Zero "inline edit" patterns in ProvidersPage.tsx. All editing goes through modal (create/edit at lines 1002-1219). |
| 5 | NO catalog management UI | ✅ CLEAN | `PROVIDER_CATALOG` (lines 23-28) and `KIND_PROVIDER_TYPES` (lines 30-34) are hardcoded constants. |
| 6 | NO migration wizard or import-from-env | ✅ CLEAN | Legacy fallback is just a notice banner (lines 912-947). Zero migration code. |
| 7 | NO cross-tenant data leaks | ✅ CLEAN | All fetches scoped to `tenant_id` via `X-Tenant-ID` header. Verified in ProvidersPage and useApi hooks. |
| 8 | NO removal of LLM group from AdminModelSetup | ✅ CLEAN | LLM group present in `_ADMIN_MODEL_GROUPS` (`main.py:2866-2871`) and NOT filtered out (`main.py:2972` only excludes "embedding" and "reranker"). |

---

## Concrete Deliverables [7/7] — ALL PRESENT

| # | Deliverable | Status | Evidence |
|---|-----------|--------|----------|
| 1 | ProvidersPage rebuilt with 3 kind sections + card grid + click-to-select + modal for all kinds | ✅ | Full 1222-line component: `ProfileCard` (lines 87-303), `ProviderKindSection` (lines 326-526), `ProvidersPage` (lines 532-1222) |
| 2 | ConfigPanel metadata: 8 provider fields removed, 2 kept | ✅ | `main.py:710-712` — only `rag_embed_dim_store` (dim_store) and `rag_embed_batch_size` (batch_size) remain. Removed: `rag_embed_api_base`, `rag_embed_model`, `rag_embed_provider`, `rag_rerank_provider`, `jina_api_key`, `jina_embed_model`, `jina_embed_dimensions`, `jina_rerank_model`. |
| 3 | ConfigPanel frontend: Provider Selection renders only 2 fields | ✅ | ConfigPanel.tsx dynamically renders API response. No hardcoded provider fields. |
| 4 | AdminModelSetup frontend: embedding+reranker groups + banners deleted | ✅ | `AdminModelSetup.tsx` is 262 lines with no embedding/reranker sections. Grep for "deprecation", "bannerDismissed" returned zero matches. |
| 5 | AdminModelSetup backend: `/v1/admin/models` stops returning embedding/reranker | ✅ | `main.py:2970-2972` — list comprehension filters `model.get("id") not in ("embedding", "reranker")` |
| 6 | Backend test updates: `test_admin_models_api.py` adapted | ✅ | Test file is 87 lines. Asserts `{model["id"] for model in payload["models"]} == {"llm"}` (line 84). Zero references to `rag_embed_*` or `rag_rerank_*` keys. |
| 7 | ProvidersPage: no UUIDs visible in DOM | ✅ | Verified by grep and E2E spec assertions (lines 278-300). |

---

## Definition of Done Status

| # | DoD Item | Preliminary Assessment |
|---|---------|----------------------|
| 1 | `pytest dashboard/backend/tests/test_llm_provider_profiles_api.py` → all pass | ⏳ Runtime check — deferred to F2/F3 |
| 2 | `pytest dashboard/backend/tests/test_admin_models_api.py` → passing | ⏳ Code reads correctly; runtime verification in F2 |
| 3 | `ruff check dashboard/` → clean | ⏳ Deferred to F2 |
| 4 | `mypy dashboard/` → clean | ⏳ Deferred to F2 |
| 5 | `cd dashboard/frontend && npx tsc --noEmit` → clean | ⏳ Deferred to F2 |
| 6 | Playwright: 3 kind sections, cards with params, click-to-select | ⏳ E2E test exists and is comprehensive; runtime in F3 |
| 7 | Playwright: ConfigPanel 2 fields | ⏳ Deferred to F3 |
| 8 | Playwright: AdminModelSetup LLM only | ⏳ Deferred to F3 |
| 9 | Playwright: no UUIDs in DOM | ⏳ Assertion in E2E test; runtime in F3 |
| 10 | curl: `/api/config` returns 2 Provider Selection entries | ⏳ Code structure confirmed; runtime in F2/F3 |

**Note**: DoD items 1–10 are runtime/execution checks outside F1's scope (static code audit). They are covered by parallel final-wave tasks F2 (code quality + pytest), F3 (manual QA + Playwright), and F4 (scope fidelity).

---

## Implementation Notes

- **E2E file naming**: Plan specifies `provider-cards.spec.ts` (line 870); actual file is `provider-cards-v2.spec.ts`. The `-v2` suffix is terser and non-breaking. Substantive content matches plan requirements (311-line comprehensive test).
- **AdminModelSetupt groups**: `_ADMIN_MODEL_GROUPS` tuple (`main.py:2853-2872`) retains all 3 group definitions, but the GET endpoint filters embedding/reranker at response time (line 2972). The plan's Task 3 specifies "filter out" (not "delete from constant"), so this matches the spec. Save/validate endpoints technically still accept embedding/reranker `model_id` values, but the frontend never exposes these paths since the GET response hides them.
- **`data-kind-section` testids**: Plan QA scenarios reference `data-kind-section` attributes, but the implementation uses section text (h3 headings) for identification. E2E tests use `page.locator('h3').filter({ hasText: 'X' })` instead — functionally equivalent.

---

## VERDICT

```
Must Have [8/8] | Must NOT Have [8/8] | Deliverables [7/7] | Tasks [12/12]
VERDICT: APPROVE
```

**Rationale**: All 8 Must Have requirements are implemented in code. All 8 Must NOT Have guardrails are clean — zero violations found. All 7 Concrete Deliverables are present and match the plan specification. All 12 implementation tasks are marked complete. No blocking issues identified at the static code audit level.

**Next**: Await F2 (Code Quality), F3 (Manual QA), and F4 (Scope Fidelity) results before final user sign-off.
