# Dashboard Bug Fix Scope — Consolidated Audit

> Generated from comprehensive parallel audit: 3 explore agents (frontend, backend, DB) +
> live API testing, test suite analysis, browser QA, and linting.

---

## Severity Summary

| Layer | 🔴 Critical | 🟠 High | 🟡 Medium | 🟢 Low | Total |
|-------|:---------:|:------:|:--------:|:-----:|:-----:|
| **Frontend** | 3 | 4 | 6 | 3 | 16 |
| **Backend API** | 7 | 12 | 10 | — | 29 |
| **Database/Schema** | 7 | 5 | 2 | — | 14 |
| **Tests** | 1 | — | — | — | 1 |
| **Total** | **18** | **21** | **18** | **3** | **60** |

---

---

# FRONTEND BUGS (16 issues)

---

## 🔴 FRONTEND CRITICAL (3)

### FC1. `tenant-manager` page completely unreachable
**Files**: `App.tsx:88-129`, `Sidebar.tsx:13-211`
The `Page` type includes `'tenant-manager'` (`types/index.ts:188`) and `TenantManager.tsx` exists, but:
- `renderPage()` has no `case 'tenant-manager'` — silently falls to default (MetricsDashboard)
- Sidebar has no nav item for tenant manager

### FC2. `AuthContext.tsx` uses hardcoded `/api/auth/` paths instead of `resolveApiUrl()`
**File**: `AuthContext.tsx:36,66,92`
In production mode (no Vite proxy), relative URLs `/api/auth/me` resolve to the frontend's origin — not the backend on port 8009. Every other API call uses `getApiBase()` or `resolveApiUrl()`.

### FC3. `TenantPicker.tsx` "Create New Tenant" card has no `onClick`
**File**: `TenantPicker.tsx:168-188`
Card has `role="button"`, `tabIndex={0}`, `aria-label` but no `onClick` or `onKeyDown` handler. Clicking does nothing.

---

## 🟠 FRONTEND HIGH (4)

### FH1. `ProvidersPage.tsx` — 8 unhandled `.then()` promises without `.catch()`
**File**: `ProvidersPage.tsx:609-630, 657, 813, 868, 893`
If `fetchProfiles()` rejects, unhandled promise rejection. No error feedback.

### FH2. `ConfigPanel.tsx` — double API fetch on mount
**File**: `ConfigPanel.tsx:143-154`
Effect depends on `activeCategory` which is set inside the same effect, triggering a redundant second fetch.

### FH3. `AdminUsersPage.tsx` — error/success message state collision
**File**: `AdminUsersPage.tsx:297-301`
`error` and `message` are independent state variables. A previous error permanently shadows subsequent success messages.

### FH4. `HTMXDashboard.tsx` — hardcoded `http://` fallback for HTTPS backend
**File**: `HTMXDashboard.tsx:4`
`const htmxBaseUrl = import.meta.env.VITE_API_BASE_URL || 'http://localhost:8009';`

---

## 🟡 FRONTEND MEDIUM (6)

### FM1-FM9. 9 silent empty catch blocks (`catch { }`)
`GPUTelemetry.tsx:73,124`, `BidirectionalChat.tsx:31`, `RagStudio.tsx:59`, `ClaimEvidencePage.tsx:62`, `ObsidianVaultManager.tsx:64,144`, `ProvidersPage.tsx:648`, `AnalyticsPanel.tsx:29` — errors swallowed with zero feedback.

### FM10. 6 components missing `initialized` ref guard
`AdminUsersPage.tsx:75`, `ProvidersPage.tsx:608`, `GraphViewer.tsx:136`, `ReviewQueue.tsx:37`, `HistoryPanel.tsx:58`, `AdminModelSetup.tsx:71` — double API calls in React 18 StrictMode.

### FM11. `TenantOrWorkspace` `tenantSelected` never resets
**File**: `App.tsx:145-171`
If current tenant becomes invalid (user removed), user is stuck on broken workspace.

### FM12. `GPUTelemetry.tsx` duplicates `getV1Base()` from `apiUtils.ts`

### FM13. No React Error Boundary in entire app

### FM14. ESLint errors/warnings
- 3 errors: `TenantContext.tsx:152` (setState in effect), `D3GraphViewer.tsx:82`, `AuthContext.tsx:17` (react-refresh export)
- 4 warnings: `ProvidersPage.tsx:612-630` (missing useEffect deps)

---

## 🟢 FRONTEND LOW (3)

### FL1. Production `console.error/warn` in `useGraphConfig.ts:49,54`
### FL2. 3 `as any` casts in `D3GraphViewer.tsx:248,386,490`
### FL3. `profileSetters` useMemo with empty deps in `ProvidersPage.tsx:682`

---

---

# BACKEND API BUGS (29 issues)

---

## 🔴 BACKEND CRITICAL (7)

### BC1. `/api/chunks/{chunk_id}/image` — NO tenant isolation
**File**: `main.py:2855-2899`
Uses `Depends(get_current_user)` instead of `verify_tenant_access`. SQL at line 2878 has NO `WHERE tenant_id` filter: `SELECT image_data, modality FROM rag_child_chunks WHERE id = $1`. **Any authenticated user can read any chunk's image across all tenants.**

### BC2. `/v1/chunks/{chunk_id}/image` — same tenant bypass
**File**: `main.py:6352`
Same pattern as BC1 for the v1 route.

### BC3. `/api/database/documents` — no tenant filter when header absent
**File**: `main.py:2400-2468`
Line 2415: `if tenant_id:` — when `X-Tenant-ID` is omitted, `SELECT ... FROM rag_documents ...` returns ALL documents across all tenants.

### BC4. `/api/database/entities` — no tenant filter when header absent
**File**: `main.py:2902-2955`
Line 2923: `if tenant_id:` — same pattern as BC3.

### BC5. Connection leaks on HTTPException paths
**Files**: `main.py:2874-2899, 2636-2674, 3016-3088`
Multiple endpoints: `conn = await asyncpg.connect(...)` followed by `raise HTTPException(...)` before `conn.close()`.

### BC6. Manual `pool.acquire().__aenter__()` bypass
**Files**: `main.py:2500, 2699, 2979, 3083, 6583`
Using `conn = await pool.acquire().__aenter__()` instead of `async with pool.acquire() as conn:`. Connections leak on `__aenter__` failure and `__aexit__` is never called.

### BC7. CORS `allow_origins=["*"]` + `allow_credentials=True`
**File**: `main.py:116-117`
Browser spec violation — browsers ignore `Access-Control-Allow-Credentials: true` when origin is `*`. Cookie-based auth (thr_session_id) is broken for cross-origin requests.

---

## 🟠 BACKEND HIGH (12)

### BH1-BH40. 40+ bare `except Exception: pass` swallowing errors silently
**Files**: `main.py:1100, 3250, 3324, 3385, 3511, 3532, 4105, 4188, 4987, 5304, 5361, 5378, 5403, 5504, 5540, 5595, 6157, 6186, 6219, 6263, 6310, 6329, 6347, 6361, 6379, 6418, 6522, 6557, 6931, 7089, 8057, 8086, 8236, 8340` — no logging, no error feedback to client.

### BH41. Content-Length size check bypassed by chunked encoding
**File**: `main.py:159-164`
If `Transfer-Encoding: chunked` (no `content-length` header), size check is completely bypassed. Client can send unlimited data.

### BH42-BH44. 3 admin routes use raw `request.json()` instead of Pydantic
**Files**: `main.py:3782, 3796, 3830`
No structured validation, malformed JSON gets generic 500 instead of FastAPI 422.

### BH45. 15+ endpoints use direct `asyncpg.connect()` bypassing pool
**Files**: `main.py:670, 766, 794, 2413, 2498, 2636, 2697, 2875, 2916, 2977, 3081, 3207, 3264, 3338, 6586`
Each creates a fresh Postgres connection, bypasses pool limits, and risks connection leaks.

### BH46. All 9 analytics routes use `get_current_user` instead of `verify_tenant_access`
**File**: `main.py:4754-4832`

### BH47. Session cookies lack `secure=True` flag
**File**: `main.py:637-644, 654-662`
Cookie transmitted over unencrypted HTTP.

### BH48. Session expiry doesn't clear browser cookie
**File**: `auth_middleware.py:72-74`
When session expires, middleware raises 401 but cookie is not deleted from browser.

### BH49. 3 provenance endpoints silently return empty data on any exception
**Files**: `main.py:3232, 3292, 3370`

### BH50. Request body size check has misleading `Content-Length` extraction
**File**: `main.py:159`
Reads `request.headers.get("content-length")` BEFORE the body is read (headers-only check). Works for most cases but not for multipart where body size is what matters.

### BH51. `startup_event` failure leaves app running with null pool
**File**: `main.py:194-206`
No retry/recovery mechanism.

### BH52. Mixed error response shapes
Some use `{"detail": "..."}`, others `{"error": "..."}`, `{"errors": {...}}`, `{"warnings": [...]}` — no consistent contract.

---

## 🟡 BACKEND MEDIUM (10)

### BM1. `health_check` uses deprecated `datetime.utcnow()`
**File**: `main.py:963`
Should use `datetime.now(UTC)`.

### BM2. `/api/database/stats` vs `/v1/database/stats` different response shapes
**File**: `main.py:2391-2398` vs `5315-5324`

### BM3. `v1/graphs` SQL has unused `$2`, `$3` parameters
**File**: `main.py:5512-5538`
`LIMIT $2 OFFSET $3` removed from SQL but params still passed.

### BM4. `_parse_command_count` fragile string parsing
**File**: `session_store.py:601`
`int(status.rsplit(" ", maxsplit=1)[-1])` — relies on asyncpg status format.

### BM5. `_expire_due_memory()` delete vs DB soft-delete inconsistency
**File**: `session_store.py:336-345`

### BM6. `SessionStore.update()` returns None for expired session (misleading)
**File**: `session_store.py:213`

### BM7. `conftest.py` doesn't patch `deny_tenant_access` in test overrides
**File**: `tests/conftest.py:185-187`

### BM8. Hardcoded `DEFAULT_TENANT_ID = "default"` used in 6+ places
**File**: `main.py:548`

### BM9. `DEFAULT_SUBJECT_ID = "dashboard-user"` hardcoded
**File**: `main.py:549`

### BM10. `_resolve_db_pool()` returns call result instead of pool
**File**: `main.py:3855-3864`

---

---

# DATABASE / SCHEMA BUGS (14 issues)

---

## 🔴 DB CRITICAL (7)

### DC1. No FK from any data table to `rag_tenants(id)` — tenant deletion orphans data
**File**: `schema.sql` + `tenant.py:386`
Only `rag_user_tenant_memberships` has FK to `rag_tenants`. All 16 other tables have `tenant_id` but no FK. When `delete_tenant()` runs, EVERY data row for that tenant is orphaned. Comment at `tenant.py:386` is FACTUALLY WRONG: "FK ON DELETE CASCADE handles document/chunk/entity cleanup" — this FK does not exist.

### DC2. `rag_session_state.tenant_id` has NO FK to `rag_tenants(id)`
**File**: `schema.sql:661`
Sessions can reference non-existent tenants. No cascade on tenant deletion.

### DC3. `rag_entity_mentions.tenant_id` has `DEFAULT 'default'`
**File**: `schema.sql:195`
If application omits tenant_id, data silently leaks into "default" tenant. No other table has this DEFAULT.

### DC4. `rag_evidence_links.document_id` has NO FK
**File**: `schema.sql:436`
Orphaned evidence links when document deleted.

### DC5. `rag_candidate_facts.document_id` and `chunk_id` have NO FK
**File**: `schema.sql:461-462`

### DC6. `rag_claim_chains.related_claim_id` has NO FK to `rag_claims(id)`
**File**: `schema.sql:527`

### DC7. `rag_claim_links.candidate_fact_id` has NO FK
**File**: `schema.sql:546`

---

## 🟠 DB HIGH (5)

### DH1. 4 tables missing `tenant_id` indexes
`rag_entity_mentions`, `rag_claim_chains`, `rag_claim_links`, `rag_session_state` — full table scans for tenant-scoped queries.

### DH2. 4 tables missing `updated_at` triggers
`rag_llm_provider_profiles:417`, `rag_candidate_facts:481`, `rag_claims:511`, `rag_session_state:669`

### DH3. `rag_tenants.created_by_user_id` FK has no ON DELETE — blocks user deletion
**File**: `schema.sql:643`
Should be `ON DELETE SET NULL`.

### DH4. `rag_session_state.user_id` FK has no ON DELETE — blocks user deletion
**File**: `schema.sql:662`

### DH5. Phantom table: `rag_sessions` referenced in code but doesn't exist
**File**: `core/session_manager.py:111,172,226,267`
Uses `rag_sessions` for INSERT/SELECT/UPDATE. Schema only defines `rag_session_state`. Will crash at runtime with `relation "rag_sessions" does not exist`.

---

## 🟡 DB MEDIUM (2)

### DM1. `rag_tenants` composite UNIQUE `(id, display_name)` is redundant
**File**: `schema.sql:646`
`id` is already PK — constraint adds nothing.

### DM2. Redundant `idx_rag_users_email` index
**File**: `schema.sql:674`
`UNIQUE(email)` already creates its own index.

---

---

# TEST ISSUES (1)

---

## 🔴 TEST CRITICAL (1)

### TC1. 48 dashboard backend tests fail with 401
**Root cause**: 19 test files use `importlib` to load fresh `main.py` copies. The auth bypass in `conftest.py` patches `auth_middleware` at module level but doesn't register overrides on importlib-loaded app instances. Each test's `_configure_app()` only sets up DB pool overrides — never auth dependencies.

**Affected files**: `test_admin_models_api.py`, `test_admin_routes.py`, `test_analytics_api.py`, `test_api_contracts.py`, `test_dashboard_rag_studio_api.py`, `test_dashboard_uses_canonical_services.py`, `test_ingestion_review_queue_api.py`, `test_llm_provider_profiles_api.py`, `test_obsidian_api_contracts.py`, `test_pipeline_wizard_actions.py`, `test_provider_config_api.py`, `test_query_answer_synthesis.py`, `test_task_12_runtime_surfaces.py`, `test_task_14_backend_contract_regressions.py`, `test_tenant_policy_api.py`, `test_wiki_export_api.py`

---

---

# FIX EXECUTION PLAN

## Wave 1: Critical (18 fixes)

### 1.1 — Tenant isolation gaps
- [ ] BC1/BC2: Add `Depends(verify_tenant_access)` + `WHERE tenant_id = $N` to chunk image endpoints
- [ ] BC3: Enforce tenant_id on `/api/database/documents` (remove `if tenant_id:` fallback)
- [ ] BC4: Enforce tenant_id on `/api/database/entities`

### 1.2 — Connection leaks
- [ ] BC5: Wrap all `conn = await asyncpg.connect()` in `try/finally`
- [ ] BC6: Replace `pool.acquire().__aenter__()` with `async with pool.acquire() as conn:`

### 1.3 — CORS
- [ ] BC7: Replace `allow_origins=["*"]` with dynamic origin echo or explicit origins

### 1.4 — DB FK cascade
- [ ] DC1: Add FK from all data tables to `rag_tenants(id) ON DELETE CASCADE`
- [ ] DC2: Add FK from `rag_session_state.tenant_id` to `rag_tenants(id)`
- [ ] DC3: Remove `DEFAULT 'default'` from `rag_entity_mentions.tenant_id`
- [ ] DC4-DC7: Add missing FKs for evidence_links, candidate_facts, claim_chains, claim_links
- [ ] DH3: Add `ON DELETE SET NULL` to `rag_tenants.created_by_user_id`
- [ ] DH5: Fix phantom `rag_sessions` → use `rag_session_state` consistently

### 1.5 — Frontend critical
- [ ] FC1: Add `case 'tenant-manager'` to `App.tsx renderPage()` + sidebar nav item
- [ ] FC2: Replace hardcoded `/api/auth/` paths with `API_BASE + '/auth/me'` in `AuthContext.tsx`
- [ ] FC3: Add `onClick` to "Create New Tenant" card in `TenantPicker.tsx`

### 1.6 — Tests
- [ ] TC1: Add `install_test_auth_overrides(app)` to all 19 `_configure_app()` functions

## Wave 2: High (21 fixes)

### 2.1 — Backend high
- [ ] BH1-BH40: Replace all bare `except Exception:` with `logger.exception()` + structured error
- [ ] BH41: Add chunked encoding detection to body size check
- [ ] BH42-BH44: Add Pydantic models to admin models endpoints
- [ ] BH45: Convert direct `asyncpg.connect()` to pool usage
- [ ] BH46: Add `verify_tenant_access` to analytics routes
- [ ] BH47: Add `secure=True, samesite="strict"` to session cookies
- [ ] BH48: Clear cookie on session expiration
- [ ] BH49: Add logging to provenance endpoint except blocks
- [ ] BH50: Add body-size-limit on content-length check

### 2.2 — Frontend high
- [ ] FH1: Add `.catch()` to all 8 `.then()` chains in `ProvidersPage.tsx`
- [ ] FH2: Remove `activeCategory` from `ConfigPanel.tsx` useEffect deps
- [ ] FH3: Clear error/message in AdminUsersPage mutation handlers
- [ ] FH4: Change HTTP fallback to HTTPS in HTMXDashboard

### 2.3 — DB high
- [ ] DH1: Add 4 missing tenant_id indexes
- [ ] DH2: Add 4 missing updated_at triggers
- [ ] DH4: Add ON DELETE CASCADE to rag_session_state.user_id FK

## Wave 3: Medium (18 fixes)

### 3.1 — Backend medium
- [ ] BM1: Replace `datetime.utcnow()` with `datetime.now(UTC)`
- [ ] BM2-BM10: Response shape consistency, unused params cleanup, hardcoded defaults

### 3.2 — Frontend medium
- [ ] FM1-FM9: Add console.error to 9 silent catch blocks
- [ ] FM10: Add initialized ref guards to 6 components
- [ ] FM11: Reset tenantSelected when tenant becomes invalid
- [ ] FM12: Import getV1Base from apiUtils in GPUTelemetry
- [ ] FM13: Add React Error Boundary component
- [ ] FM14: Fix 3 ESLint errors

### 3.3 — DB medium
- [ ] DM1: Remove redundant UNIQUE(id, display_name)
- [ ] DM2: Remove redundant email index

## Wave 4: Low (3 fixes)
- [ ] FL1-FL3: Console warnings, as any casts, empty deps

---

## Verification Gates
- [ ] All 48 previously-failing tests pass (exit 0)
- [ ] `npx tsc --noEmit` — 0 errors
- [ ] `npm run lint` — 0 errors, 0 warnings
- [ ] `curl` multi-tenant isolation verified (cross-tenant = 403)
- [ ] Dashboard loads with zero console errors
- [ ] No "Session persistence degraded" banner
- [ ] Tenant manager page reachable from sidebar + picker
- [ ] Create New Tenant clickable
