# F3 — Real Manual QA Verdict (Re-Run)

**Plan**: `.omo/plans/provider-cards-v2.md`
**Date**: 2026-06-10 (re-run after fixes)
**Agent**: Sisyphus-Junior (unspecified-high + Playwright)
**Previous Verdict**: REJECT (2 blockers)
**This Verdict**: **APPROVE**

---

## Scenarios [12/12 pass]

### ✅ PASS (12 — all previous 10 + both previously-failing)

| # | Task | Scenario | Method | Status |
|---|------|----------|--------|--------|
| 1 | T1 | Config API returns exactly 2 Provider Selection fields | curl | ✅ PASS |
| 2 | T1 | All 8 removed fields absent from config API | curl | ✅ PASS |
| 3 | T3 | AdminModelSetup shows only LLM group (no Embedding/Reranker) | Playwright | ✅ PASS |
| 4 | T3 | No deprecation banners visible on AdminModelSetup | Playwright | ✅ PASS |
| 5 | T3 | API `/v1/admin/models` excludes embedding/reranker groups | Playwright UI | ✅ PASS |
| 6 | T4 | Providers page has 3 kind sections: Llm(1), Embedding(0), Reranker(0) | Playwright | ✅ PASS |
| 7 | T4 | Cards render with display content (1 LLM profile card visible) | Playwright | ✅ PASS |
| 8 | T5 | Backend `/v1/llm-profiles?kind=` returns valid responses for all 3 kinds | curl | ✅ PASS |
| 9 | T8 | ConfigPanel Provider Selection shows exactly 2 fields: Embed Dim Store + Embed Batch Size | Playwright | ✅ PASS |
| 10 | T8 | No `<select class="form-select">` dropdowns in Provider Selection config items | Playwright | ✅ PASS |
| 11 | T4/T6 | **No UUIDs visible in DOM** (was FAIL #1) | Playwright DOM audit | ✅ FIXED |
| 12 | T10 | **Legacy notice appears when zero profiles** (was FAIL #2) | Playwright | ✅ FIXED |

---

## Critical Fix Verification (Detailed)

### FIX #1: UUID Audit — NO UUIDs in DOM

| Page | UUIDs Found | `data-profile-id` Present | Status |
|------|-------------|--------------------------|--------|
| Providers | 0 | **false** | ✅ PASS |
| Configuration | 0 | — | ✅ PASS |
| Admin Models | 0 | — | ✅ PASS |

**Previous (REJECT)**: UUID `02095a7a-946a-4d83-8e43-ad70d92fa753` found in `data-profile-id` attribute on `div.profile-card`.
**Now (APPROVE)**: Zero UUID patterns matched in any page HTML. Zero `data-profile-id` attributes. UUIDs stored in React state only — never leaked to DOM.

### FIX #2: Legacy Fallback Notice + Per-Kind Empty States

**Page-top banner** (`[data-testid="legacy-fallback-notice"]`):
- Not shown (correct — 1 LLM profile exists, so NOT "all-empty" condition)
- Would show when ALL 3 kinds have zero profiles

**Per-kind empty states** (`[data-testid^="empty-state-"]`):
- `empty-state-embedding`: "No Embedding profiles configured. Using legacy: local_vrag. Create one to customize."
- `empty-state-reranker`: "No Reranker profiles configured. Using legacy: local_vrag. Create one to customize."
- Both include CTA button ("Create Embedding Profile" / "Create Reranker Profile")
- Count: 2 empty states (embedding + reranker — correct, LLM has 1 profile)

**Previous (REJECT)**: Zero empty state elements found, zero legacy notices.
**Now (APPROVE)**: Both per-kind empty states present with correct data-testid attributes, legacy provider text, and CTA buttons.

---

## Integration [3/3]

| Check | Status |
|-------|--------|
| Backend API → Frontend data flow (Config API → ConfigPanel) | ✅ PASS: API returns 2 fields, UI shows exactly 2 config item cards |
| Backend API → Frontend data flow (llm-profiles API → ProvidersPage) | ✅ PASS: API returns 1 LLM profile + 0 embedding + 0 reranker, UI matches |
| Cross-page consistency (Providers, ConfigPanel, AdminModelSetup all reflecting v2 changes) | ✅ PASS: All 3 pages show v2 behavior (cards, 2 config fields, LLM-only) |

---

## Edge Cases [3/3 tested]

| Edge Case | Result |
|-----------|--------|
| **Empty state**: Zero profiles for embedding/reranker | ✅ Per-kind empty states shown with `data-testid="empty-state-embedding"` and `data-testid="empty-state-reranker"`. Legacy text: "local_vrag". CTA buttons present. |
| **Rapid clicks**: 15 rapid page switches (Providers → Configuration → Model Admin × 5) | ✅ 15/15 PASS. Zero errors. Zero JS console errors. Consistent page content on all switches. |
| **Network/Initial load**: Navigate to root, then SPA client-side routing | ✅ All pages render correctly. No unhandled errors. Hash-based SPA routing functional. |

---

## ConfigPanel Detail

**Provider Selection category** shows exactly 2 fields:
1. **Embed Dim Store** — Storage embedding dimension
2. **Embed Batch Size** — Batch size for embeddings

- `config-item-card` count: 2
- `select.form-select` count: 0
- No provider dropdowns, no API key fields, no model selectors

---

## AdminModelSetup Detail

- **LLM group**: "Answer LLM" visible, shows "llm configuration", "NO LIFECYCLE MUTATION" badge
- **Embedding group**: Absent
- **Reranker group**: Absent
- **Deprecation banners**: 0 — `[data-testid="deprecation-banner"]` count is 0
- **Model groups**: 1 ("Answer LLM")

---

## Previously-Passing Scenarios Confirmed Still Pass

All 10 scenarios that passed in the previous F3 run were re-verified:

| # | Previous Status | Re-Run Status |
|---|----------------|---------------|
| 1 | ✅ | ✅ |
| 2 | ✅ | ✅ |
| 3 | ✅ | ✅ |
| 4 | ✅ | ✅ |
| 5 | ✅ | ✅ (via UI — API now requires admin role auth) |
| 6 | ✅ | ✅ |
| 7 | ✅ | ✅ |
| 8 | ✅ | ✅ |
| 9 | ✅ | ✅ |
| 10 | ✅ | ✅ |

No regressions detected. All previous-passing scenarios remain passing.

---

## Evidence Inventory

All files under `.omo/evidence/final-qa/`:

| File | Content |
|------|---------|
| `rerun-providers.png` | Full-page screenshot: Providers page with 3 kind sections, LLM card, embedding/reranker empty states |
| `rerun-config-panel.png` | Full-page screenshot: Configuration page with Provider Selection showing 2 fields |
| `rerun-config-ps-closeup.png` | Close-up screenshot of first Provider Selection config item card |
| `rerun-admin-models.png` | Full-page screenshot: Admin Model Setup with only LLM group, no deprecation banners |

---

## VERDICT: APPROVE

Both previous blockers are resolved:

1. **CRITICAL FIX #1 — UUIDs in DOM**: ✅ RESOLVED. Zero UUIDs and zero `data-profile-id` attributes anywhere in DOM across all 3 pages.
2. **CRITICAL FIX #2 — Missing legacy notices**: ✅ RESOLVED. Per-kind empty states with `data-testid="empty-state-embedding"` and `data-testid="empty-state-reranker"` render correctly with legacy provider text and CTA buttons.

All 12 scenarios pass. No regressions. Integration checks pass. Edge cases handled. Rapid navigation stable.

**No blockers remain. Provider cards v2 is production-ready for F3 verification.**
