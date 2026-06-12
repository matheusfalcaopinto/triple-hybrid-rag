# provider-cards-v2 — Learnings & Conventions

## Session: 2026-06-10

### Pre-validated Facts
- Backend `/v1/llm-profiles?kind=embedding` and `?kind=reranker` already work (confirmed via curl)
- Python `resolve_profile_uuid()` in `providers.py` already handles multi-kind resolution
- `useLlmProfiles(kind)` hook already accepts kind parameter but frontend never used it
- Current `ProvidersPage.tsx` is 1059 lines, LLM-only — will be fully replaced
- `AdminModelSetup.tsx` has deprecation banners at lines 207-236 — removing groups, not banners
- `test_admin_models_api.py` has 14+ references to `rag_embed_model` — need surgery
- Config metadata at `main.py:708-717` — 10 entries, remove 8, keep 2

### Conventions
- Backend edits: `main.py` is 8343 lines — use exact line numbers for edits
- Frontend: TypeScript React with custom CSS (no Tailwind)
- API: all requests need `X-Tenant-ID` header
- Cards: no inline editing, modal-based CRUD only
- UUIDs: stored in React state only, never rendered to DOM

### Task 6 — Click-to-Select Activation (2026-06-09)
- `activateProfile(id)` already exists in `useLlmProfiles` hook (POST `/v1/llm-profiles/{id}/activate`)
- Per-kind `activating` state (not global) prevents race conditions within a section while keeping other sections interactive
- `useMemo` for `hookMap` / `profileSetters` avoids recreating `handleActivate` on every render
- Conditional spread for interactive props (`onClick`, `onKeyDown`, `role`, `tabIndex`, `aria-pressed`) keeps biome `noStaticElementInteractions` happy
- On success: local state update sets `is_active: true` for activated profile, `false` for all others of same kind
- Non-ready cards: `opacity: 0.6`, `cursor: 'not-allowed'`, `title="Run readiness check first"`, no click action
- [Select] button uses `e.stopPropagation()` to avoid double-firing when clicking button inside clickable card
- Activation overlay: absolute-positioned semi-transparent div with spinner and "Activating..." text
- Error display: reused existing `.error-banner` pattern (NOT a toast library)
- Hover glow: `onMouseEnter`/`onMouseLeave` toggle local `hovered` state, applies `var(--shadow-glow)` + accent border
- biome lint errors for SVGs (no `<title>`) and buttons (no `type`) are all pre-existing in the original code

### Task 8 — Create/Edit Modal (2026-06-09)
- Built modal from scratch using existing `.modal-overlay`, `.modal`, `.modal-header`, `.modal-close`, `.modal-footer`, `.form-group`, `.form-label`, `.form-input`, `.form-select` CSS classes (no new CSS needed)
- Provider catalog (`PROVIDER_CATALOG`) and kind-to-types mapping (`KIND_PROVIDER_TYPES`) defined inline — no dependency on old `PRESET_CATALOG`
- Modal state: `modalOpen`, `editingProfile`, `modalKind`, `form` (FormState), `formErrors`, `submitting` — all in `ProvidersPage`
- `handleAddProfile(kind)` resets form to EMPTY_FORM with `provider_kind=kind`, pre-fills base_url/model from catalog defaults
- `handleEditProfile(profile)` fills form from profile data, sets `api_key=''` and `clear_api_key=false`
- `handleDelete(profile)` uses `window.confirm`, calls `hookMap[kind].deleteProfile(id)`, refetches on success
- `handleSubmit` validates display_name (required), dimensions (256-4096 for embedding), top_n (1-100 for reranker); calls `createProfile` or `updateProfile` based on `editingProfile`
- Refetch after success: `closeModalAndRefetch()` calls `hookMap[modalKind].fetchProfiles()` + `profileSetters[modalKind](data.profiles)`
- Escape key: `useEffect` with `keydown` listener on `window`, gated by `modalOpen`
- Overlay click-to-close: `onClick` checks `e.target === e.currentTarget`
- Edit mode shows "Clear existing API key" checkbox
- Delete button in modal footer (edit mode only)
- Provider type dropdown filtered by `KIND_PROVIDER_TYPES[form.provider_kind]`; selecting a type auto-fills base_url/model defaults
- No UUID rendered anywhere in the modal UI
- TypeScript compilation (`npx tsc --noEmit`) passes cleanly with zero errors
- File grew from 544 to 1016 lines with all modal infrastructure

### Task 9 — Readiness Badge Lifecycle (2026-06-09)
- Added `onCheckReadiness`, `checkingReadiness`, `staleReadiness` props to `ProfileCardProps` — prop-drilled through `KindSectionProps` → `ProviderKindSection` → `ProfileCard`
- Check Readiness button wired with `onClick={(e) => { e.stopPropagation(); onCheckReadiness?.(); }}` to prevent card activation on button click
- Badge rendering updated: `checkingReadiness` → spinner + "Checking..."; `staleReadiness` → "⚠ Stale" dimmed indicator; otherwise normal `readinessBadge()`
- `checkingReadiness` state: `Record<string, boolean>` — set `true` before API call, `false` in finally-path after result
- `handleCheckReadiness(kind, profileId)`: calls `hookMap[kind].checkReadiness(id)`, maps result fields (`readiness_status`, `readiness_checked_at`) back into profile state
- Stale detection: `isStale(checkedAt)` — `true` if null or > 15 min elapsed. Computed via `useMemo` per-kind (`llmStaleReadiness`, `embStaleReadiness`, `rerankerStaleReadiness`)
- Polling: `useEffect` with `setInterval(pollReadiness, 5 * 60 * 1000)` — checks only `is_active` profiles across all three kinds, updates readiness in state. Cleans up on unmount
- No auto-checks on page load
- Polling runs in background — does not block card selection/activation
- Only modified `ProvidersPage.tsx` — no changes to `useApi.ts`, `types/index.ts`, or any other file
- `npx tsc --noEmit` passes clean with zero errors
- All biome lint warnings are pre-existing (SVG titles, button types, label associations)
