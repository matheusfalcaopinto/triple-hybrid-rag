# Multi-Tenant + Multi-User Account System Restructure

## TL;DR

> **Quick Summary**: Restructure the multi-tenant system and build a new multi-user account system for Triple-Hybrid-RAG. Users can belong to multiple tenants with Owner/Member roles. Hard data isolation enforced at DB + API layers. Dashboard gets login/auth, dynamic tenant picker, admin user management, and tenant CRUD — all with simple bcrypt password auth for internal org use.
>
> **Deliverables**:
> - `rag_users` + `rag_user_tenant_memberships` tables in schema.sql (plus `rag_tenants`, `rag_session_state`)
> - bcrypt password hashing module + session-based authentication
> - FastAPI auth middleware (verified user context, tenant-scoped access enforcement)
> - Login/logout pages on the React dashboard
> - Dynamic tenant picker (cards after login, dropdown to switch)
> - Admin user management page (create/promote users)
> - Tenant creation/deletion/invite UI on dashboard
> - `thr admin bootstrap` CLI command for first admin setup
> - 5 existing gap fixes (entity_mentions tenant_id, ingestion hardcoding, config auth, session fixation, deletion cascade)
> - Playwright E2E tests for login, tenant switch, and cross-tenant isolation
>
> **Estimated Effort**: Large (25 tasks, 6 waves)
> **Parallel Execution**: YES — 6 waves with up to 7 tasks per wave
> **Critical Path**: Wave 1 → Wave 2 → Wave 3 → Wave 4 → Wave 5 → Wave FINAL

---

## Context

### Original Request
> "Restructure the way we implemented multi-tenant and together with that a new multi-user account system allowing multiple users to have multiple tenants. Data separation is key and the dashboard should be modified to accommodate that. Lets discuss this trough before any plan made."

### Interview Summary
**Key Discussions**:
- **Motivation**: Internal Org Structure — different departments/teams within one org need isolated RAG instances
- **Auth**: Simple email+bcrypt password login on dashboard, admin-created accounts, local use only (few users), no OAuth/SSO
- **Tenant Creation**: Self-serve via dashboard — user clicks "Create Tenant" and becomes owner. No billing, limits, or additional setup
- **Admin Model**: Configurable — any user can be promoted to/demoted from admin. First admin via CLI bootstrap
- **Tenant Roles**: Owner (full control: invite/remove members, delete, manage config) + Member (use RAG: ingest, retrieve, view)
- **Admin Scope**: User management only — admins CANNOT access tenant data
- **Isolation**: Hard DB + API layer — `tenant_id` on every table, composite indexes, middleware enforcement
- **Cross-Tenant Sharing**: Strictly forbidden
- **Migration**: Wipe existing data, fresh start (no migration scripts)
- **Tenant Deletion**: Hard delete by owner with confirmation dialog
- **Dashboard UI**: Tenant picker — cards/tiles after login to select tenant, dropdown to switch

**Research Findings** (from codebase exploration):
- 15 of 16 data tables already have `tenant_id TEXT NOT NULL` — solid existing plumbing
- `rag_entity_mentions` is the only table missing `tenant_id` (isolation gap)
- `rag_tenants` table referenced by `TenantService` but NOT created in `database/schema.sql`
- `rag_session_state` table referenced by `SessionStore` but NOT created in `schema.sql`
- Dashboard `run_ingestion()` hardcodes `tenant_id="default"` in ~26 locations
- ZERO auth infrastructure exists — no users table, no password hashing, no auth deps, no login page
- Dashboard sessions are created without any authentication (session fixation risk)
- Frontend `TenantSelector` has 5 hardcoded tenant strings
- `TenantContext` already has `user_id` field defaulting to `"system"` — model anticipated users
- `rag_query_traces` has unused `user_id` column ready for real user IDs

### Metis Review
**Identified Gaps** (addressed):
- Session fixation vulnerability — addressed by server-generating session IDs (Task 13)
- Concurrent tab tenant switch race — accepted for Phase 1, documented as known limitation
- Tenant deletion with active sessions — addressed by cascade invalidation (Task 17)
- Mid-session membership revocation — addressed by per-request verification in middleware (Task 6)
- Empty tenant list after first login — addressed by default tenant creation in bootstrap + frontend empty state (Tasks 5, 18)
- Config writes unauthenticated — addressed by wiring auth to config endpoint (Task 16)
- Admin bootstrap race condition — addressed by UNIQUE(email) + ON CONFLICT (Task 5)
- Password change session invalidation — addressed by `password_changed_at` timestamp check in middleware (Task 13)

---

## Work Objectives

### Core Objective
Transform the single-tenant, authless RAG system into a multi-tenant platform with verified user accounts, role-based tenant access (Owner/Member), hard data isolation, and a fully authenticated dashboard.

### Concrete Deliverables
- `database/schema.sql` — 4 new tables (`rag_users`, `rag_user_tenant_memberships`, `rag_tenants`, `rag_session_state`) + 1 fix (`rag_entity_mentions.tenant_id`)
- `src/triple_hybrid_rag/auth/` — new package: password hashing, user service, auth middleware
- `src/triple_hybrid_rag/cli.py` — `thr admin bootstrap` subcommand
- `dashboard/backend/main.py` — auth routes (login/logout), wired middleware, fixed ingestion
- `dashboard/frontend/src/` — LoginPage, AuthProvider, dynamic TenantSelector, TenantPicker, AdminUsersPage, TenantManager
- `dashboard/frontend/e2e/` — auth fixtures, 3 new E2E specs
- `pyproject.toml` — `bcrypt>=4.0`, `PyJWT>=2.0` dependencies

### Definition of Done
- [ ] `uv run pytest tests/` — all 400+ existing tests pass without modification (auth bypass fixture)
- [ ] `uv run pytest tests/test_auth.py` — new auth unit tests pass (TDD: RED→GREEN→REFACTOR per task)
- [ ] `uv run thr admin bootstrap --email admin@test.local --password test-pass-123` — creates first admin (exit 0)
- [ ] `curl -sk https://localhost:8009/api/config` → 401 (unauthenticated)
- [ ] `curl -sk https://localhost:8009/api/config -H "Cookie: thr_session_id=$SID"` → 200 (authenticated)
- [ ] `curl -sk https://localhost:8009/api/database/stats -H "Cookie: thr_session_id=$SID" -H "X-Tenant-ID: OTHER_TENANT"` → 403 (cross-tenant denied)
- [ ] Admin `curl -sk https://localhost:8009/api/database/stats -H "Cookie: thr_session_id=$ADMIN_SID"` → 403 (admin cannot access tenant data)
- [ ] Playwright: login flow works end-to-end (email+password → tenant cards → select tenant → dashboard works)
- [ ] Playwright: cross-tenant isolation verified (user in tenant-a cannot see tenant-b data)

### Must Have
- Email+bcrypt password authentication on the dashboard
- Server-generated session IDs (no client-provided, no session fixation)
- `tenant_id` on every data table including `rag_entity_mentions`
- All 4 new tables in `database/schema.sql` (not runtime-created)
- FastAPI `Depends(verify_tenant_access)` on all data-access routes
- Admin users CANNOT access tenant data (403 for any data endpoint)
- Bootstrap CLI (`thr admin bootstrap`) creates first admin with direct DB access
- `UNIQUE(email)` constraint on `rag_users`
- Tenant deletion cascade: invalidates active sessions, then deletes tenant data
- All existing 400+ tests pass without modification

### Must NOT Have (Guardrails)
- OAuth/SSO, social login, email verification, password reset flows
- Billing, quotas, usage limits, rate limiting (accept risk for local use)
- Cross-tenant data sharing of any kind
- Migration of existing `/api/*` data (fresh start)
- PuppyGraph/Neo4j tenant routing changes (dual-DB router stays as-is)
- Advanced RBAC beyond Owner/Member/Admin (3 roles total)
- Client-provided session IDs (always server-generated)
- Runtime table creation (`_ensure_table()` patterns — all DDL in schema.sql)
- React Router introduction (state-based page routing stays)
- HTMX route auth (documented as known gap for Phase 2)
- Any changes to `tests/` that require auth boilerplate (auth bypass fixture provided)

---

## Verification Strategy (MANDATORY)

> **ZERO HUMAN INTERVENTION** - ALL verification is agent-executed. No exceptions.

### Test Decision
- **Infrastructure exists**: YES (pytest 400+ tests, Playwright E2E specs)
- **Automated tests**: TDD (RED-GREEN-REFACTOR for backend/auth) + Playwright E2E at end
- **Framework**: pytest + pytest-asyncio (existing)
- **If TDD**: Each backend task follows RED (failing test) → GREEN (minimal impl) → REFACTOR

### QA Policy
Every task MUST include agent-executed QA scenarios (see TODO template below).
Evidence saved to `.omo/evidence/task-{N}-{scenario-slug}.{ext}`.

- **Frontend/UI**: Use Playwright — Navigate, interact, assert DOM, screenshot
- **API/Backend**: Use Bash (curl) — Send requests, assert status + response fields
- **CLI**: Use Bash — Run command, check exit code + stdout
- **Database**: Use Bash (uv run python -c "...") — asyncpg query, assert schema state

---

## Execution Strategy

### Parallel Execution Waves

> Maximize throughput by grouping independent tasks into parallel waves.
> Target: 5-8 tasks per wave. Fewer than 3 per wave (except final) = under-splitting.

```
Wave 1 (Start Immediately - foundation):
├── Task 1: Add bcrypt + PyJWT dependencies [quick]
├── Task 2: Schema DDL — all new tables + entity_mentions fix [quick]
├── Task 3: Core type definitions [quick]
├── Task 4: Password hashing module [quick]
├── Task 5: Bootstrap CLI command [quick]
└── Task 6: Auth middleware (FastAPI Depends) [unspecified-high]

Wave 2 (After Wave 1 - backend services, MAX PARALLEL):
├── Task 7: UserService (CRUD for rag_users) [deep]
├── Task 8: TenantService upgrade + persistence [deep]
├── Task 9: Tenant membership service [deep]
├── Task 10: Auth routes (login/logout) [unspecified-high]
├── Task 11: Admin user management routes [unspecified-high]
├── Task 12: Tenant management routes [unspecified-high]
└── Task 13: Session store upgrade [deep]

Wave 3 (After Wave 2 - wire middleware + fix gaps):
├── Task 14: Wire auth dependency into existing routes [unspecified-high]
├── Task 15: Fix ingestion hardcoding [deep]
├── Task 16: Fix config endpoint auth [quick]
└── Task 17: Tenant deletion cascade [deep]

Wave 4 (After Wave 3 - frontend UI, MAX PARALLEL):
├── Task 18: Login page + AuthProvider context [visual-engineering]
├── Task 19: Dynamic TenantSelector [visual-engineering]
├── Task 20: Tenant picker cards + dropdown navigation [visual-engineering]
├── Task 21: Admin user management page [visual-engineering]
└── Task 22: Tenant management UI [visual-engineering]

Wave 5 (After Wave 4 - E2E tests, MAX PARALLEL):
├── Task 23: Playwright auth fixtures + login helper [unspecified-high]
├── Task 24: Login + tenant switch E2E tests [unspecified-high]
└── Task 25: Cross-tenant isolation E2E tests [unspecified-high]

Wave FINAL (After ALL tasks — 4 parallel reviews, then user okay):
├── Task F1: Plan compliance audit (oracle)
├── Task F2: Code quality review (unspecified-high)
├── Task F3: Real manual QA (unspecified-high)
└── Task F4: Scope fidelity check (deep)
-> Present results -> Get explicit user okay

Critical Path: Task 1 → Task 4 → Task 10 → Task 14 → Task 18 → Task 23 → F1-F4
Parallel Speedup: ~65% faster than sequential
Max Concurrent: 7 (Waves 2 & 4)
```

### Dependency Matrix

- **1-3**: - - 4-13, 1
- **4**: 1 - 5, 10, 2
- **5**: 2, 4 - 2
- **6**: 3 - 10-17, 2
- **7**: 2, 3 - 10-12, 2
- **8**: 2, 3 - 12, 2
- **9**: 2, 3, 7 - 12, 22, 2
- **10**: 4, 6, 7, 13 - 14, 18, 3
- **11**: 6, 7 - 21, 3
- **12**: 6, 8, 9 - 19, 22, 3
- **13**: 2, 3 - 10, 3
- **14**: 10 - 18-25, 3
- **15**: 14 - 3
- **16**: 14 - 3
- **17**: 7, 9, 13 - 3
- **18**: 10, 14 - 19-22, 4
- **19**: 12, 14, 18 - 20, 4
- **20**: 18, 19 - 4
- **21**: 11, 18 - 4
- **22**: 9, 12, 18 - 4
- **23**: 18-20 - 24, 25, 5
- **24**: 23 - 5
- **25**: 23 - 5
- **F1-F4**: ALL - FINAL

---

## TODOs

> Implementation + Test = ONE Task. Never separate.
> EVERY task MUST have: Recommended Agent Profile + Parallelization info + QA Scenarios.
> **A task WITHOUT QA Scenarios is INCOMPLETE. No exceptions.**
> **FORMAT**: Task labels MUST use bare numbers: `1.`, `2.`, `3.` — NOT `T1.`, `Task 1.`, `Phase 1:`.

- [x] 1. Add bcrypt + PyJWT dependencies to pyproject.toml

  **What to do**:
  - Add `bcrypt>=4.0.0` and `PyJWT>=2.0.0` to `pyproject.toml` under `[project]` dependencies
  - Run `uv sync` to update `uv.lock` and install the packages
  - Verify imports work: `uv run python -c "import bcrypt; import jwt; print('OK')"`

  **Must NOT do**:
  - Do NOT add passlib, python-jose, authlib, python-multipart (already present), or any other auth lib
  - Do NOT add argon2, scrypt, or alternative hashing libraries — bcrypt only
  - Do NOT touch `dashboard/backend/requirements.txt` (sync handled via root `uv`)

  **Recommended Agent Profile**:
  - **Category**: `quick`
    - Reason: Single dependency change, file edit + one command execution
  - **Skills**: [`git-master`]
    - `git-master`: For proper atomic commit of dependency changes

  **Parallelization**:
  - **Can Run In Parallel**: YES
  - **Parallel Group**: Wave 1 (with Tasks 2, 3)
  - **Blocks**: Tasks 4, 5, 10 (need bcrypt installed)
  - **Blocked By**: None (can start immediately)

  **References**:
  - `pyproject.toml` — Current dependency list (add under `dependencies` array)
  - `uv.lock` — Auto-updated by `uv sync`, don't edit manually

  **Acceptance Criteria**:
  - [ ] `uv run python -c "import bcrypt; import jwt; print('OK')"` → prints OK, exit 0
  - [ ] `uv run python -c "print(bcrypt.hashpw(b'test', bcrypt.gensalt())[:7])"` → prints `b'$2b$12$'` (bcrypt prefix confirmed)
  - [ ] `uv run python -c "print(jwt.encode({'sub':'test'}, 'secret', algorithm='HS256')[:2])"` → prints `b'ey'` (JWT encoding works)

  **QA Scenarios (MANDATORY)**:

  ```
  Scenario: Happy path — bcrypt and PyJWT importable and functional
    Tool: Bash
    Preconditions: pyproject.toml edited, uv sync completed
    Steps:
      1. uv run python -c "import bcrypt; import jwt"
      2. uv run python -c "h = bcrypt.hashpw(b'test', bcrypt.gensalt()); assert bcrypt.checkpw(b'test', h)"
      3. uv run python -c "t = jwt.encode({'sub':'x'}, 'secret', algorithm='HS256'); assert jwt.decode(t, 'secret', algorithms=['HS256'])['sub'] == 'x'"
    Expected Result: All three commands exit 0, no errors
    Failure Indicators: ImportError (wrong version), ModuleNotFoundError (not installed), AssertionError (broken lib)
    Evidence: .omo/evidence/task-1-deps-verified.txt

  Scenario: Negative — import without uv sync
    Tool: Bash
    Preconditions: uv sync NOT run yet (simulated by checking before sync)
    Steps:
      1. uv run python -c "import bcrypt" 2>&1
    Expected Result: ModuleNotFoundError BEFORE sync, no error AFTER sync
    Evidence: .omo/evidence/task-1-deps-pre-sync.txt
  ```

  **Commit**: YES
  - Message: `build(deps): add bcrypt and PyJWT for auth system`
  - Files: `pyproject.toml`, `uv.lock`
  - Pre-commit: `uv run python -c "import bcrypt; import jwt"`

- [x] 2. Schema DDL — add 4 new tables + fix rag_entity_mentions

  **What to do**:
  - Add to `database/schema.sql` (in order):
    1. `rag_users` table: `id UUID PRIMARY KEY DEFAULT gen_random_uuid()`, `email TEXT NOT NULL UNIQUE`, `password_hash TEXT NOT NULL`, `display_name TEXT`, `is_admin BOOLEAN NOT NULL DEFAULT false`, `password_changed_at TIMESTAMPTZ NOT NULL DEFAULT now()`, `created_at TIMESTAMPTZ NOT NULL DEFAULT now()`, `updated_at TIMESTAMPTZ NOT NULL DEFAULT now()`
    2. `rag_tenants` table: `id TEXT PRIMARY KEY`, `display_name TEXT NOT NULL`, `config JSONB NOT NULL DEFAULT '{}'`, `is_active BOOLEAN NOT NULL DEFAULT true`, `created_by_user_id UUID REFERENCES rag_users(id)`, `created_at TIMESTAMPTZ NOT NULL DEFAULT now()`, `updated_at TIMESTAMPTZ NOT NULL DEFAULT now()`
    3. `rag_user_tenant_memberships` table: `user_id UUID NOT NULL REFERENCES rag_users(id) ON DELETE CASCADE`, `tenant_id TEXT NOT NULL REFERENCES rag_tenants(id) ON DELETE CASCADE`, `role TEXT NOT NULL DEFAULT 'member' CHECK (role IN ('owner', 'member'))`, `joined_at TIMESTAMPTZ NOT NULL DEFAULT now()`, `PRIMARY KEY (user_id, tenant_id)`
    4. `rag_session_state` table: `session_id TEXT NOT NULL`, `tenant_id TEXT NOT NULL`, `user_id UUID REFERENCES rag_users(id)`, `subject_id TEXT NOT NULL`, `state JSONB NOT NULL DEFAULT '{}'`, `metadata JSONB NOT NULL DEFAULT '{}'`, `last_trace_id TEXT`, `expires_at TIMESTAMPTZ`, `created_at TIMESTAMPTZ NOT NULL DEFAULT now()`, `updated_at TIMESTAMPTZ NOT NULL DEFAULT now()`, `PRIMARY KEY (session_id, tenant_id)`
  - Add `tenant_id TEXT NOT NULL DEFAULT 'default'` column to `rag_entity_mentions` table
  - Add indexes: `CREATE INDEX idx_rag_users_email ON rag_users(email);`, `CREATE INDEX idx_rag_tenants_active ON rag_tenants(is_active) WHERE is_active;`, `CREATE INDEX idx_rag_memberships_user ON rag_user_tenant_memberships(user_id);`, `CREATE INDEX idx_rag_memberships_tenant ON rag_user_tenant_memberships(tenant_id);`, `CREATE INDEX idx_rag_session_expires ON rag_session_state(expires_at) WHERE expires_at IS NOT NULL;`
  - Add `UNIQUE(tenant_id, display_name)` constraint on `rag_tenants`
  - Add trigger for auto-updating `updated_at` on `rag_users` and `rag_tenants`

  **Must NOT do**:
  - Do NOT create tables at runtime in Python (no `_ensure_table()` or `CREATE TABLE IF NOT EXISTS`)
  - Do NOT drop or modify existing table structures except adding `tenant_id` to `rag_entity_mentions`
  - Do NOT add RLS policies (staying with application-layer isolation)
  - Do NOT add foreign key from existing data tables to rag_tenants (keep current pattern of TEXT tenant_id without FK)

  **Recommended Agent Profile**:
  - **Category**: `quick`
    - Reason: Pure SQL DDL, well-defined schema, single file edit
  - **Skills**: [`git-master`]
    - `git-master`: For proper atomic commit of schema change

  **Parallelization**:
  - **Can Run In Parallel**: YES
  - **Parallel Group**: Wave 1 (with Tasks 1, 3)
  - **Blocks**: Tasks 7, 8, 9, 13, 17 (need these tables to exist)
  - **Blocked By**: None

  **References**:
  - `database/schema.sql:1-50` — Existing table patterns (tenant_id usage, UUID PKs, timestamps, indexes)
  - `src/triple_hybrid_rag/tenant.py:156-168` — Tenant dataclass fields to match in DDL
  - `dashboard/backend/session_store.py:32-42` — SessionRecord fields to match in DDL
  - `database/schema.sql:193-204` — rag_entity_mentions current definition (to add tenant_id)

  **Acceptance Criteria**:
  - [ ] `grep -c "CREATE TABLE.*rag_users" database/schema.sql` → ≥ 1
  - [ ] `grep -c "CREATE TABLE.*rag_tenants" database/schema.sql` → ≥ 1
  - [ ] `grep -c "CREATE TABLE.*rag_user_tenant_memberships" database/schema.sql` → ≥ 1
  - [ ] `grep -c "CREATE TABLE.*rag_session_state" database/schema.sql` → ≥ 1
  - [ ] `grep -A 20 "CREATE TABLE.*rag_entity_mentions" database/schema.sql | grep -c "tenant_id"` → ≥ 1
  - [ ] `grep -c "UNIQUE.*email" database/schema.sql` → ≥ 1 (email uniqueness)

  **QA Scenarios (MANDATORY)**:

  ```
  Scenario: Happy path — schema SQL is syntactically valid and tables exist after Docker init
    Tool: Bash
    Preconditions: Docker compose up -d (PostgreSQL running on port 54332)
    Steps:
      1. uv run python -c "
    import asyncpg, asyncio, os
    async def check():
        conn = await asyncpg.connect('postgresql://postgres:postgres@localhost:54332/ragdb')
        tables = await conn.fetch(\"SELECT table_name FROM information_schema.tables WHERE table_schema='public' AND table_name LIKE 'rag_%'\")
        names = {r['table_name'] for r in tables}
        required = {'rag_users', 'rag_tenants', 'rag_user_tenant_memberships', 'rag_session_state'}
        missing = required - names
        assert not missing, f'Missing tables: {missing}'
        print(f'All {len(required)} tables present')
        await conn.close()
    asyncio.run(check())
    "
    Expected Result: Prints "All 4 tables present", exit 0
    Failure Indicators: Missing table names in output, AssertionError
    Evidence: .omo/evidence/task-2-schema-tables.txt

  Scenario: Entity mentions has tenant_id column
    Tool: Bash
    Preconditions: Schema applied
    Steps:
      1. uv run python -c "
    import asyncpg, asyncio
    async def check():
        conn = await asyncpg.connect('postgresql://postgres:postgres@localhost:54332/ragdb')
        cols = await conn.fetch(\"SELECT column_name FROM information_schema.columns WHERE table_name='rag_entity_mentions'\")
        names = {c['column_name'] for c in cols}
        assert 'tenant_id' in names, f'tenant_id missing from rag_entity_mentions. Columns: {names}'
        print('PASS: tenant_id present')
        await conn.close()
    asyncio.run(check())
    "
    Expected Result: Prints "PASS: tenant_id present", exit 0
    Evidence: .omo/evidence/task-2-entity-mentions-tenant-id.txt
  ```

  **Commit**: YES
  - Message: `feat(schema): add rag_users, rag_tenants, memberships, session_state + fix entity_mentions`
  - Files: `database/schema.sql`
  - Pre-commit: `uv run python -c "import asyncpg; print('asyncpg available')"` (schema validation done in QA)

- [x] 3. Core type definitions — User, TenantMembership, AuthSession models

  **What to do**:
  - Create `src/triple_hybrid_rag/auth/__init__.py` — exports all auth module public API
  - Create `src/triple_hybrid_rag/auth/models.py` with:
    - `User` dataclass: `id: str`, `email: str`, `password_hash: str`, `display_name: str | None`, `is_admin: bool`, `password_changed_at: datetime`, `created_at: datetime`, `updated_at: datetime`
    - `TenantMembership` dataclass: `user_id: str`, `tenant_id: str`, `role: Literal["owner", "member"]`, `joined_at: datetime`
    - `AuthSession` dataclass: `session_id: str`, `user_id: str`, `tenant_id: str | None`, `email: str`, `is_admin: bool`, `roles: list[str]` (derived from memberships), `expires_at: datetime | None`
    - `LoginRequest` Pydantic model: `email: str`, `password: str`
    - `LoginResponse` Pydantic model: `session_id: str`, `user: UserPublic`, `tenants: list[TenantSummary]`
    - `UserPublic` Pydantic model: `id: str`, `email: str`, `display_name: str | None`, `is_admin: bool`, `created_at: datetime`
    - `TenantSummary` Pydantic model: `id: str`, `display_name: str`, `role: str`

  **Must NOT do**:
  - Do NOT import from dashboard modules (keep auth package independent of dashboard)
  - Do NOT add SQLAlchemy or ORM models (use raw asyncpg queries with dataclasses)
  - Do NOT add user profile fields beyond email + display_name + is_admin

  **Recommended Agent Profile**:
  - **Category**: `quick`
    - Reason: Pure data model definitions, no logic, 1-2 new files
  - **Skills**: []

  **Parallelization**:
  - **Can Run In Parallel**: YES
  - **Parallel Group**: Wave 1 (with Tasks 1, 2)
  - **Blocks**: Tasks 6, 7, 8, 9, 10, 13 (all depend on type definitions)
  - **Blocked By**: None

  **References**:
  - `src/triple_hybrid_rag/types.py:1-80` — Existing dataclass patterns (field types, defaults, docstrings)
  - `src/triple_hybrid_rag/tenant.py:156-168` — Tenant dataclass for field reference
  - `dashboard/backend/session_store.py:32-42` — SessionRecord for field reference

  **Acceptance Criteria**:
  - [ ] `uv run python -c "from triple_hybrid_rag.auth.models import User, TenantMembership, AuthSession, LoginRequest, LoginResponse, UserPublic, TenantSummary"` → exit 0
  - [ ] `uv run python -c "from triple_hybrid_rag.auth.models import LoginRequest; r = LoginRequest(email='a@b.com', password='x'); assert r.email == 'a@b.com'"` → exit 0
  - [ ] All dataclass fields have type annotations

  **QA Scenarios (MANDATORY)**:

  ```
  Scenario: Happy path — all types importable and instantiable
    Tool: Bash
    Preconditions: File created at src/triple_hybrid_rag/auth/models.py
    Steps:
      1. uv run python -c "
    from triple_hybrid_rag.auth.models import User, AuthSession, LoginRequest, LoginResponse
    from datetime import datetime, timezone
    u = User(id='u1', email='test@test.com', password_hash='$2b$12$...', display_name=None, is_admin=False, password_changed_at=datetime.now(timezone.utc), created_at=datetime.now(timezone.utc), updated_at=datetime.now(timezone.utc))
    assert u.email == 'test@test.com'
    s = AuthSession(session_id='s1', user_id='u1', tenant_id=None, email='test@test.com', is_admin=False, roles=['owner'], expires_at=None)
    assert s.roles == ['owner']
    req = LoginRequest(email='a@b.com', password='secret')
    assert req.email == 'a@b.com'
    resp = LoginResponse(session_id='s1', user=UserPublic(id='u1', email='test@test.com', display_name=None, is_admin=False, created_at=datetime.now(timezone.utc)), tenants=[])
    print('All types OK')
    "
    Expected Result: Prints "All types OK", exit 0
    Failure Indicators: ImportError, AttributeError, AssertionError
    Evidence: .omo/evidence/task-3-types-ok.txt

  Scenario: LoginRequest validation — missing required fields
    Tool: Bash
    Preconditions: Same as above
    Steps:
      1. uv run python -c "
    from triple_hybrid_rag.auth.models import LoginRequest
    from pydantic import ValidationError
    try:
        LoginRequest(email='test@test.com')  # missing password
        print('FAIL: should have raised')
    except ValidationError as e:
        print(f'PASS: validation error ({e.error_count()} errors)')
    "
    Expected Result: Prints "PASS: validation error (1 errors)"
    Evidence: .omo/evidence/task-3-validation.txt
  ```

  **Commit**: YES
  - Message: `feat(auth): add core type definitions — User, AuthSession, LoginRequest/Response`
  - Files: `src/triple_hybrid_rag/auth/__init__.py`, `src/triple_hybrid_rag/auth/models.py`

- [x] 4. Password hashing module

  **What to do**:
  - Create `src/triple_hybrid_rag/auth/hashing.py`:
    - `hash_password(password: str) -> str` — bcrypt.hashpw with gensalt(rounds=12), returns str
    - `verify_password(password: str, hashed: str) -> bool` — bcrypt.checkpw, constant-time comparison
    - `PASSWORD_MIN_LENGTH = 8` constant
    - `validate_password_strength(password: str) -> list[str]` — returns list of issues (empty = valid)
    - `create_test_password() -> str` — helper returning a known test password for test fixtures
  - Create `src/triple_hybrid_rag/auth/test_hashing.py` (TDD first):
    - Test `test_hash_and_verify_roundtrip` — hash then verify succeeds
    - Test `test_hash_is_deterministically_different` — two hashes of same password are different (salt)
    - Test `test_verify_wrong_password_fails` — different password fails
    - Test `test_short_password_rejected` — "< 8 chars returns issue list"
    - Test `test_empty_password_rejected` — empty string fails validation
    - Test `test_hash_output_is_string` — result is str, starts with `$2b$12$`

  **Must NOT do**:
  - Do NOT use md5, sha256, sha512 for password storage (bcrypt only)
  - Do NOT use `hashlib` for password hashing
  - Do NOT log passwords or password hashes (use `[REDACTED]` in log messages)

  **Recommended Agent Profile**:
  - **Category**: `quick`
    - Reason: Single module with ~4 functions, well-defined bcrypt API
  - **Skills**: []

  **Parallelization**:
  - **Can Run In Parallel**: YES (with Tasks 5, 6)
  - **Parallel Group**: Wave 1 (depends on Task 1 for bcrypt)
  - **Blocks**: Tasks 5, 7, 10
  - **Blocked By**: Task 1 (bcrypt installed)

  **References**:
  - `src/triple_hybrid_rag/provider_secrets.py:1-30` — Existing bcrypt-like patterns (though Fernet is different, shows encryption pattern style)
  - `https://github.com/pyca/bcrypt` — bcrypt library API: `hashpw()`, `checkpw()`, `gensalt()`
  - `tests/test_tenant.py:1-30` — Existing test file patterns (imports, async fixtures, assertions)

  **Acceptance Criteria**:
  - [ ] Test file: `src/triple_hybrid_rag/auth/test_hashing.py`
  - [ ] `uv run pytest src/triple_hybrid_rag/auth/test_hashing.py -v` → 6 tests PASS
  - [ ] TDD cycle: RED (tests first) → GREEN (implementation) → REFACTOR

  **QA Scenarios (MANDATORY)**:

  ```
  Scenario: Happy path — hash and verify works correctly
    Tool: Bash
    Preconditions: hashing.py implemented, bcrypt installed
    Steps:
      1. uv run python -c "
    from triple_hybrid_rag.auth.hashing import hash_password, verify_password
    h = hash_password('my-secret-pw')
    assert h.startswith('\$2b\$12\$'), f'Not bcrypt: {h[:10]}'
    assert verify_password('my-secret-pw', h), 'verify should return True'
    assert not verify_password('wrong-pw', h), 'wrong password should return False'
    print('PASS')
    "
    Expected Result: Prints "PASS", exit 0
    Failure Indicators: AssertionError pointing to which check failed
    Evidence: .omo/evidence/task-4-hashing-works.txt

  Scenario: Password validation — short password rejected
    Tool: Bash
    Preconditions: Same as above
    Steps:
      1. uv run python -c "
    from triple_hybrid_rag.auth.hashing import validate_password_strength
    issues = validate_password_strength('short')
    assert len(issues) > 0, 'short password should have issues'
    assert any('length' in i.lower() for i in issues), f'Expected length issue, got: {issues}'
    issues2 = validate_password_strength('long-enough-password')
    assert len(issues2) == 0, f'Expected no issues for valid password, got: {issues2}'
    print('PASS')
    "
    Expected Result: Prints "PASS", exit 0
    Evidence: .omo/evidence/task-4-password-validation.txt
  ```

  **Commit**: YES
  - Message: `feat(auth): add bcrypt password hashing module with TDD`
  - Files: `src/triple_hybrid_rag/auth/hashing.py`, `src/triple_hybrid_rag/auth/test_hashing.py`
  - Pre-commit: `uv run pytest src/triple_hybrid_rag/auth/test_hashing.py`

- [x] 5. Bootstrap CLI command — `thr admin bootstrap`

  **What to do**:
  - Add `thr admin bootstrap` subcommand to `src/triple_hybrid_rag/cli.py`:
    - Arguments: `--email` (required), `--password` (required, or prompt with getpass)
    - Connect to PostgreSQL using `RAGConfig.database_url` via asyncpg
    - Validate password strength using `validate_password_strength()`
    - Hash password with `hash_password()`
    - Create `rag_users` table if not exists (but prefer it already exists from schema.sql)
    - `INSERT INTO rag_users (email, password_hash, is_admin) VALUES ($1, $2, true) ON CONFLICT (email) DO NOTHING RETURNING id`
    - If user already exists (ON CONFLICT): print "Admin user {email} already exists" and exit 0
    - If created: print "Admin user {email} created successfully" and exit 0
    - Also create a "default" tenant via `INSERT INTO rag_tenants (id, display_name) VALUES ('default', 'Default Tenant') ON CONFLICT (id) DO NOTHING`
    - Add admin to default tenant: `INSERT INTO rag_user_tenant_memberships (user_id, tenant_id, role) VALUES ($1, 'default', 'owner') ON CONFLICT DO NOTHING`

  **Must NOT do**:
  - Do NOT import from FastAPI or dashboard modules (CLI-only, direct DB)
  - Do NOT use `getpass.getpass()` without a `--password` CLI flag fallback (for CI/scripting)
  - Do NOT create the tables at runtime (warn if tables don't exist, but assume schema.sql was applied)
  - Do NOT hash the password in the CLI argument list (bash history risk — use `getpass` by default)

  **Recommended Agent Profile**:
  - **Category**: `quick`
    - Reason: Single CLI subcommand, ~40 lines, direct DB insert
  - **Skills**: []

  **Parallelization**:
  - **Can Run In Parallel**: YES (with Tasks 4, 6)
  - **Parallel Group**: Wave 1 (depends on Task 2 for schema, Task 4 for hashing)
  - **Blocks**: None directly (standalone utility)
  - **Blocked By**: Task 2 (schema), Task 4 (hashing)

  **References**:
  - `src/triple_hybrid_rag/cli.py:1-80` — Existing CLI patterns (argparse, subcommands, asyncpg usage)
  - `src/triple_hybrid_rag/tenant.py:230-280` — `TenantService._ensure_table()` pattern for DB connection (connection pool or direct connect)
  - `src/triple_hybrid_rag/auth/hashing.py` — `hash_password()`, `validate_password_strength()`

  **Acceptance Criteria**:
  - [ ] `uv run thr admin bootstrap --help` → shows usage with --email and --password args
  - [ ] `uv run thr admin bootstrap --email admin@test.local --password "test-password-123"` → exit 0, outputs "Admin user admin@test.local created successfully"
  - [ ] Second run (same email): exit 0, outputs "Admin user admin@test.local already exists"
  - [ ] Admin exists in DB: `uv run python -c "import asyncpg, asyncio, os; async def c(): conn=await asyncpg.connect(os.environ.get('DATABASE_URL','postgresql://postgres:postgres@localhost:54332/ragdb')); r=await conn.fetchrow(\"SELECT is_admin FROM rag_users WHERE email='admin@test.local'\"); assert r and r['is_admin']==True; print('OK'); await conn.close(); asyncio.run(c())"`

  **QA Scenarios (MANDATORY)**:

  ```
  Scenario: Happy path — bootstrap creates admin user
    Tool: Bash
    Preconditions: Schema applied (tables exist), no existing admin@test.local
    Steps:
      1. uv run python -c "
    import asyncpg, asyncio
    async def clean():
        conn = await asyncpg.connect('postgresql://postgres:postgres@localhost:54332/ragdb')
        await conn.execute(\"DELETE FROM rag_user_tenant_memberships WHERE user_id IN (SELECT id FROM rag_users WHERE email='admin@test.local')\")
        await conn.execute(\"DELETE FROM rag_users WHERE email='admin@test.local'\")
        await conn.close()
    asyncio.run(clean())
    " 2>&1 || true
      2. uv run thr admin bootstrap --email admin@test.local --password "strong-password-123"
      3. uv run python -c "
    import asyncpg, asyncio
    async def check():
        conn = await asyncpg.connect('postgresql://postgres:postgres@localhost:54332/ragdb')
        user = await conn.fetchrow(\"SELECT id, is_admin FROM rag_users WHERE email='admin@test.local'\")
        assert user, 'User not found'
        assert user['is_admin'] == True
        print(f'OK: user {user[\"id\"]} is_admin=True')
        await conn.close()
    asyncio.run(check())
    "
    Expected Result: Exit 0, prints "OK: user ... is_admin=True"
    Evidence: .omo/evidence/task-5-bootstrap-admin.txt

  Scenario: Idempotent — second bootstrap is safe
    Tool: Bash
    Preconditions: Admin already created from scenario 1
    Steps:
      1. uv run thr admin bootstrap --email admin@test.local --password "different-pw-456" 2>&1
    Expected Result: Exit 0, output contains "already exists" (not error, not duplicate)
    Failure Indicators: Exit != 0, "UNIQUE constraint" error, "duplicate" error
    Evidence: .omo/evidence/task-5-bootstrap-idempotent.txt

  Scenario: Weak password rejected
    Tool: Bash
    Preconditions: Clean state (different email)
    Steps:
      1. uv run thr admin bootstrap --email weak@test.local --password "short" 2>&1
    Expected Result: Exit 0 (or non-zero with clear error message about password too short)
    Evidence: .omo/evidence/task-5-weak-password.txt
  ```

  **Commit**: YES
  - Message: `feat(cli): add 'thr admin bootstrap' for first admin creation`
  - Files: `src/triple_hybrid_rag/cli.py`

- [x] 6. Auth middleware — FastAPI dependency for verified user context

  **What to do**:
  - Create `dashboard/backend/auth_middleware.py`:
    - `async def get_current_user(request: Request) -> AuthSession` — FastAPI dependency that:
      1. Reads `thr_session_id` cookie or `Authorization: Bearer <token>` header (prefer cookie for dashboard, accept both)
      2. Looks up session in `rag_session_state` via asyncpg
      3. Checks `expires_at > NOW()` — if expired, raise 401
      4. If session has `user_id`, look up user in `rag_users` to verify is_active (implied — all users are active)
      5. If `password_changed_at > session.created_at` — session predates password change, invalidate, raise 401
      6. Returns `AuthSession` with user info
    - `async def require_admin(user: AuthSession = Depends(get_current_user)) -> AuthSession` — raises 403 if not admin
    - `async def verify_tenant_access(tenant_id: str = Header(None, alias="X-Tenant-ID"), user: AuthSession = Depends(get_current_user)) -> AuthSession` — checks user is member of requested tenant, raises 403 if not
    - `async def verify_tenant_owner(tenant_id: str = Header(None, alias="X-Tenant-ID"), user: AuthSession = Depends(get_current_user)) -> AuthSession` — checks user has 'owner' role in tenant, raises 403 if not
    - `async def deny_tenant_access(user: AuthSession = Depends(get_current_user)) -> AuthSession` — for admin-only routes: raises 403 if `X-Tenant-ID` header is present (admins cannot access tenant data)
  - Add auth bypass fixture for tests: `dashboard/backend/tests/auth_bypass.py` — provides `override_get_current_user` for test fixtures

  **Must NOT do**:
  - Do NOT trust `X-Subject-ID`, `X-Subject-Roles`, or `X-Allowed-Tenants` headers for auth (replace with DB-verified session)
  - Do NOT throw 500 on DB connection failure — return 503 Service Unavailable with retry-after
  - Do NOT log session IDs or user emails (use `[REDACTED]`)

  **Recommended Agent Profile**:
  - **Category**: `unspecified-high`
    - Reason: Multi-function module with DB queries, error handling, and dependency injection
  - **Skills**: []

  **Parallelization**:
  - **Can Run In Parallel**: YES (with Tasks 4, 5, but after Task 3 for types)
  - **Parallel Group**: Wave 1 (depends on Task 3 for AuthSession type)
  - **Blocks**: Tasks 10-17, 19, 21, 22
  - **Blocked By**: Task 3 (types)

  **References**:
  - `dashboard/backend/main.py:134-180` — Existing middleware pattern (request processing, header reading)
  - `dashboard/backend/session_store.py:32-95` — SessionStore query patterns for sessions
  - `src/triple_hybrid_rag/policy.py:683-720` — SubjectContext.from_headers() (the pattern to REPLACE with verified session)
  - `src/triple_hybrid_rag/auth/models.py` — AuthSession, TenantMembership types

  **Acceptance Criteria**:
  - [ ] `get_current_user` importable: `from dashboard.backend.auth_middleware import get_current_user, require_admin, verify_tenant_access`
  - [ ] Unauthenticated request → 401: `curl -sk -o /dev/null -w "%{http_code}" https://localhost:8009/api/health` (after middleware wired in Task 14, but function itself is testable)
  - [ ] Admin user accessing tenant data → 403 via `deny_tenant_access`
  - [ ] Test fixture bypass works: `uv run pytest dashboard/backend/tests/test_middleware.py -v` (tests for middleware functions)

  **QA Scenarios (MANDATORY)**:

  ```
  Scenario: Happy path — valid session returns user context
    Tool: Bash
    Preconditions: Admin user created, session created via API
    Steps:
      1. uv run python -c "
    import asyncpg, asyncio, os, uuid, json
    from datetime import datetime, timezone, timedelta
    async def test():
        conn = await asyncpg.connect(os.environ.get('DATABASE_URL','postgresql://postgres:postgres@localhost:54332/ragdb'))
        # Get admin user id
        user = await conn.fetchrow(\"SELECT id FROM rag_users WHERE email='admin@test.local'\")
        assert user, 'Admin user not found'
        sid = str(uuid.uuid4())
        await conn.execute(
            'INSERT INTO rag_session_state (session_id, tenant_id, user_id, subject_id, expires_at) VALUES (\$1, \$2, \$3, \$4, \$5)',
            sid, 'default', user['id'], 'admin@test.local', datetime.now(timezone.utc) + timedelta(hours=24)
        )
        print(f'SESSION_ID={sid}')
        await conn.close()
    asyncio.run(test())
    "
    Expected Result: Prints SESSION_ID=<uuid>, exit 0
    Evidence: .omo/evidence/task-6-session-created.txt

  Scenario: Expired session returns 401
    Tool: Bash
    Preconditions: Create expired session
    Steps:
      1. Create expired session via SQL, then curl with Cookie header
      2. Assert HTTP 401
    Expected Result: 401 UNAUTHORIZED
    Evidence: .omo/evidence/task-6-expired-session.txt
  ```

  **Commit**: YES
  - Message: `feat(dashboard): add auth middleware — FastAPI dependencies for verified user context`
  - Files: `dashboard/backend/auth_middleware.py`, `dashboard/backend/tests/auth_bypass.py`

- [x] 7. UserService — CRUD for rag_users

  **What to do**:
  - Create `src/triple_hybrid_rag/auth/user_service.py` with TDD:
    - `class UserService`: takes `asyncpg.Pool`
    - `async create_user(email: str, password: str, display_name: str | None = None, is_admin: bool = False) -> User` — hashes password, INSERT INTO rag_users, returns User
    - `async get_user_by_email(email: str) -> User | None` — SELECT by email
    - `async get_user_by_id(user_id: str) -> User | None` — SELECT by id
    - `async list_users() -> list[User]` — SELECT all, ordered by created_at DESC
    - `async promote_to_admin(user_id: str) -> User` — UPDATE is_admin=true
    - `async demote_from_admin(user_id: str) -> User` — UPDATE is_admin=false (block demoting last admin)
    - `async change_password(user_id: str, new_password: str) -> None` — hash new password, UPDATE password_hash + password_changed_at
    - `async delete_user(user_id: str) -> None` — DELETE (cascade handles memberships)
    - `async count_admins() -> int` — SELECT COUNT WHERE is_admin=true (for last-admin guard)
  - Create `tests/test_user_service.py` (TDD first):
    - `test_create_user` — creates user, returns User with hashed password
    - `test_create_duplicate_email_raises` — UNIQUE constraint
    - `test_get_user_by_email` — found and not found cases
    - `test_promote_demote_admin` — is_admin toggles
    - `test_cannot_demote_last_admin` — raises error
    - `test_change_password_updates_hash_and_timestamp` — password_changed_at updated
    - `test_delete_user_cascades_memberships` — memberships removed
    - `test_list_users` — returns all users
    - `test_create_user_with_weak_password_raises` — validation rejects short passwords

  **Must NOT do**:
  - Do NOT import from dashboard or FastAPI modules
  - Do NOT use SQLAlchemy ORM (raw asyncpg queries)
  - Do NOT log passwords, password hashes, or emails in error messages

  **Recommended Agent Profile**:
  - **Category**: `deep`
    - Reason: Service class with 10 methods, comprehensive TDD, error handling
  - **Skills**: []

  **Parallelization**:
  - **Can Run In Parallel**: YES (with Tasks 8, 9, 13)
  - **Parallel Group**: Wave 2 (depends on Task 2 for schema, Task 3 for types)
  - **Blocks**: Tasks 9, 10, 11, 17
  - **Blocked By**: Task 2 (schema), Task 3 (types), Task 4 (hashing)

  **References**:
  - `src/triple_hybrid_rag/tenant.py:172-350` — Existing service pattern (asyncpg pool, CRUD methods, error handling)
  - `src/triple_hybrid_rag/auth/hashing.py` — `hash_password()`, `validate_password_strength()`
  - `src/triple_hybrid_rag/auth/models.py` — `User` dataclass
  - `tests/test_tenant.py:1-80` — Existing test patterns (fixtures, async tests, assertions)

  **Acceptance Criteria**:
  - [ ] Test file: `tests/test_user_service.py`
  - [ ] `uv run pytest tests/test_user_service.py -v` → 9 tests PASS
  - [ ] TDD cycle: RED (tests first) → GREEN (implementation) → REFACTOR

  **QA Scenarios (MANDATORY)**:

  ```
  Scenario: Happy path — create user, retrieve, promote, demote
    Tool: Bash
    Preconditions: Schema applied, test DB available
    Steps:
      1. uv run pytest tests/test_user_service.py::test_create_user -v
      2. uv run pytest tests/test_user_service.py::test_get_user_by_email -v
      3. uv run pytest tests/test_user_service.py::test_promote_demote_admin -v
    Expected Result: All 3 tests PASS
    Evidence: .omo/evidence/task-7-user-crud.txt

  Scenario: Duplicate email and validation edge cases
    Tool: Bash
    Preconditions: Same
    Steps:
      1. uv run pytest tests/test_user_service.py::test_create_duplicate_email_raises -v
      2. uv run pytest tests/test_user_service.py::test_create_user_with_weak_password_raises -v
      3. uv run pytest tests/test_user_service.py::test_cannot_demote_last_admin -v
    Expected Result: All 3 tests PASS
    Evidence: .omo/evidence/task-7-edge-cases.txt
  ```

  **Commit**: YES
  - Message: `feat(auth): add UserService with TDD — CRUD, promote/demote, password change`
  - Files: `src/triple_hybrid_rag/auth/user_service.py`, `tests/test_user_service.py`
  - Pre-commit: `uv run pytest tests/test_user_service.py`

- [x] 8. TenantService upgrade — persist to rag_tenants + expose via API-ready layer

  **What to do**:
  - Update `src/triple_hybrid_rag/tenant.py`:
    - Refactor `TenantService._ensure_table()` to check table exists instead of creating it (table now in schema.sql)
    - Add `async create_tenant(tenant_id: str, display_name: str, created_by_user_id: str, config: dict | None = None) -> Tenant` — INSERT with UNIQUE check, auto-add creator as owner in memberships
    - Add `async delete_tenant(tenant_id: str, requesting_user_id: str) -> bool` — verify requesting user is owner, cascade: invalidate sessions → delete memberships → delete tenant → tenant data cascade handled by existing FK ON DELETE CASCADE
    - Add `async list_tenants_for_user(user_id: str) -> list[tuple[Tenant, str]]` — JOIN with memberships, return (tenant, role) pairs
    - Add `validate_tenant_id_format(tenant_id: str) -> bool` — must match `^[a-z0-9][a-z0-9-]*[a-z0-9]$`, 3-63 chars
    - Add `_normalize_tenant_id()` uniqueness check against DB before create
  - Update `tests/test_tenant.py`:
    - Add `test_create_tenant_auto_adds_owner_membership`
    - Add `test_create_duplicate_tenant_id_raises`
    - Add `test_delete_tenant_cascades`
    - Add `test_list_tenants_for_user`
    - Add `test_validate_tenant_id_format` — valid and invalid cases
    - Add `test_non_owner_cannot_delete`

  **Must NOT do**:
  - Do NOT remove existing `TenantService` methods that are still used (`get_tenant`, `get_effective_config`, `validate_tenant`) — only add new methods
  - Do NOT create the table at runtime (remove `_ensure_table()` or make it a no-op that warns)
  - Do NOT allow deleting the "default" tenant

  **Recommended Agent Profile**:
  - **Category**: `deep`
    - Reason: Refactoring existing service + adding new methods, updating test file
  - **Skills**: []

  **Parallelization**:
  - **Can Run In Parallel**: YES (with Tasks 7, 9, 13)
  - **Parallel Group**: Wave 2 (depends on Task 2 for schema, Task 3 for types)
  - **Blocks**: Tasks 9, 12
  - **Blocked By**: Task 2 (schema), Task 3 (types)

  **References**:
  - `src/triple_hybrid_rag/tenant.py:1-469` — Full existing TenantService (methods to keep, patterns to follow)
  - `src/triple_hybrid_rag/auth/user_service.py` — UserService pattern for asyncpg queries
  - `tests/test_tenant.py:1-399` — Existing test patterns

  **Acceptance Criteria**:
  - [ ] `uv run pytest tests/test_tenant.py -v` → all existing + new tests PASS
  - [ ] `create_tenant` auto-adds creator as owner member
  - [ ] `delete_tenant` verifies owner role before deleting

  **QA Scenarios (MANDATORY)**:

  ```
  Scenario: Happy path — create tenant, list for user, delete
    Tool: Bash
    Preconditions: Admin user exists in rag_users
    Steps:
      1. uv run pytest tests/test_tenant.py::test_create_tenant_auto_adds_owner_membership -v
      2. uv run pytest tests/test_tenant.py::test_list_tenants_for_user -v
      3. uv run pytest tests/test_tenant.py::test_delete_tenant_cascades -v
    Expected Result: All 3 tests PASS
    Evidence: .omo/evidence/task-8-tenant-crud.txt

  Scenario: Edge cases — duplicate ID, bad format, non-owner delete
    Tool: Bash
    Steps:
      1. uv run pytest tests/test_tenant.py::test_create_duplicate_tenant_id_raises -v
      2. uv run pytest tests/test_tenant.py::test_validate_tenant_id_format -v
      3. uv run pytest tests/test_tenant.py::test_non_owner_cannot_delete -v
    Expected Result: All 3 tests PASS
    Evidence: .omo/evidence/task-8-tenant-edge-cases.txt
  ```

  **Commit**: YES
  - Message: `feat(auth): upgrade TenantService — persist to schema.sql, user-scoped CRUD, membership auto-add`
  - Files: `src/triple_hybrid_rag/tenant.py`, `tests/test_tenant.py`
  - Pre-commit: `uv run pytest tests/test_tenant.py`

- [x] 9. Tenant membership service

  **What to do**:
  - Create `src/triple_hybrid_rag/auth/membership_service.py` with TDD:
    - `class MembershipService`: takes `asyncpg.Pool`
    - `async add_member(tenant_id: str, user_email: str, added_by_user_id: str, role: str = "member") -> TenantMembership` — verify added_by is owner of tenant, resolve email to user_id, INSERT (with ON CONFLICT for idempotency)
    - `async remove_member(tenant_id: str, user_id: str, removed_by_user_id: str) -> None` — verify removed_by is owner (or user removing themselves), DELETE, block removing last owner
    - `async list_members(tenant_id: str, requesting_user_id: str) -> list[tuple[User, str]]` — verify requesting user is member of tenant, JOIN with rag_users, return (User, role)
    - `async get_user_role(tenant_id: str, user_id: str) -> str | None` — returns 'owner' / 'member' / None
    - `async is_member(tenant_id: str, user_id: str) -> bool` — convenience check
    - `async is_owner(tenant_id: str, user_id: str) -> bool` — convenience check
    - `async count_members(tenant_id: str) -> int` — for display purposes
  - Create `tests/test_membership_service.py` (TDD first):
    - `test_add_member` — owner adds member, member can access
    - `test_non_owner_cannot_add_member` — 403 equivalent
    - `test_add_duplicate_member_is_idempotent` — ON CONFLICT DO NOTHING
    - `test_remove_member` — owner removes member
    - `test_user_can_remove_themselves` — member leaves tenant
    - `test_cannot_remove_last_owner` — block
    - `test_list_members` — returns all members with roles
    - `test_non_member_cannot_list_members` — access denied

  **Must NOT do**:
  - Do NOT allow adding members without verifying the requester is an owner
  - Do NOT allow removing the last owner (tenant must always have at least one owner)
  - Do NOT import from dashboard modules

  **Recommended Agent Profile**:
  - **Category**: `deep`
    - Reason: Service class with 7 methods, ownership verification logic, comprehensive TDD
  - **Skills**: []

  **Parallelization**:
  - **Can Run In Parallel**: YES (with Tasks 7, 8, 13)
  - **Parallel Group**: Wave 2 (depends on Tasks 2, 3, 7 for UserService)
  - **Blocks**: Tasks 12, 22
  - **Blocked By**: Task 2 (schema), Task 3 (types), Task 7 (UserService — needs to resolve email to user_id)

  **References**:
  - `src/triple_hybrid_rag/auth/user_service.py` — UserService pattern
  - `src/triple_hybrid_rag/tenant.py:172-350` — Existing service patterns
  - `src/triple_hybrid_rag/auth/models.py` — TenantMembership dataclass

  **Acceptance Criteria**:
  - [ ] Test file: `tests/test_membership_service.py`
  - [ ] `uv run pytest tests/test_membership_service.py -v` → 8 tests PASS
  - [ ] TDD cycle: RED → GREEN → REFACTOR

  **QA Scenarios (MANDATORY)**:

  ```
  Scenario: Happy path — add member, list members, remove member
    Tool: Bash
    Preconditions: Tenant exists, owner user exists, member user exists
    Steps:
      1. uv run pytest tests/test_membership_service.py::test_add_member -v
      2. uv run pytest tests/test_membership_service.py::test_list_members -v
      3. uv run pytest tests/test_membership_service.py::test_remove_member -v
    Expected Result: All 3 tests PASS
    Evidence: .omo/evidence/task-9-membership-crud.txt

  Scenario: Edge cases — access control, last owner, idempotency
    Tool: Bash
    Steps:
      1. uv run pytest tests/test_membership_service.py::test_non_owner_cannot_add_member -v
      2. uv run pytest tests/test_membership_service.py::test_cannot_remove_last_owner -v
      3. uv run pytest tests/test_membership_service.py::test_add_duplicate_member_is_idempotent -v
    Expected Result: All 3 tests PASS
    Evidence: .omo/evidence/task-9-membership-edge-cases.txt
  ```

  **Commit**: YES
  - Message: `feat(auth): add tenant membership service with TDD — invite, remove, list, role checks`
  - Files: `src/triple_hybrid_rag/auth/membership_service.py`, `tests/test_membership_service.py`
  - Pre-commit: `uv run pytest tests/test_membership_service.py`

- [x] 10. Auth routes — login + logout endpoints

  **What to do**:
  - Add to `dashboard/backend/main.py`:
    - `POST /api/auth/login` — accepts `LoginRequest` (email, password), validates against `UserService`, creates session via `SessionStore` (server-generated `session_id`), sets `thr_session_id` cookie (httponly, samesite=lax, path=/api, secure=True), returns `LoginResponse` with user info + tenant list
    - `POST /api/auth/logout` — `Depends(get_current_user)`, deletes session from `SessionStore`, clears cookie, returns 200
    - `GET /api/auth/me` — `Depends(get_current_user)`, returns current user info + tenant list
  - Add test routes file: `dashboard/backend/tests/test_auth_routes.py` (TDD):
    - `test_login_success` — correct email/password → 200, session cookie set, returns user+tenants
    - `test_login_wrong_password` — 401 with descriptive message
    - `test_login_nonexistent_email` — 401 (same message as wrong password, no user enumeration)
    - `test_logout_invalidates_session` — login → logout → session no longer works
    - `test_me_returns_current_user` — authenticated, returns correct email + tenants
    - `test_me_unauthenticated` — no cookie → 401

  **Must NOT do**:
  - Do NOT reveal whether email exists in login error messages (same message for "wrong password" and "no such user")
  - Do NOT accept client-provided `session_id` (always server-generated)
  - Do NOT return password_hash in any response

  **Recommended Agent Profile**:
  - **Category**: `unspecified-high`
    - Reason: 3 endpoints with session management, security considerations, TDD
  - **Skills**: []

  **Parallelization**:
  - **Can Run In Parallel**: YES (with Tasks 11, 12)
  - **Parallel Group**: Wave 2 (depends on Tasks 6, 7, 13)
  - **Blocks**: Task 14 (wire middleware), Task 18 (login page)
  - **Blocked By**: Task 4 (hashing), Task 6 (middleware), Task 7 (UserService), Task 13 (SessionStore)

  **References**:
  - `dashboard/backend/main.py:438-610` — Existing session endpoints pattern (request models, cookie setting, asyncpg queries)
  - `dashboard/backend/session_store.py:32-95` — SessionStore create/delete methods
  - `src/triple_hybrid_rag/auth/models.py` — LoginRequest, LoginResponse, AuthSession
  - `src/triple_hybrid_rag/auth/hashing.py` — verify_password()

  **Acceptance Criteria**:
  - [ ] Test file: `dashboard/backend/tests/test_auth_routes.py`
  - [ ] `uv run pytest dashboard/backend/tests/test_auth_routes.py -v` → 6 tests PASS
  - [ ] `curl -sk -X POST https://localhost:8009/api/auth/login -H "Content-Type: application/json" -d '{"email":"admin@test.local","password":"test-pass-123"}'` → 200 with set-cookie header

  **QA Scenarios (MANDATORY)**:

  ```
  Scenario: Happy path — full login flow
    Tool: Bash (curl)
    Preconditions: Admin user bootstrapped, dashboard running
    Steps:
      1. curl -sk -c /tmp/cookies.txt -X POST https://localhost:8009/api/auth/login \
         -H "Content-Type: application/json" \
         -d '{"email":"admin@test.local","password":"test-password-123"}' -w "\n%{http_code}" -o /tmp/login_response.json
      2. cat /tmp/login_response.json | python3 -c "import sys,json; r=json.load(sys.stdin); assert r['session_id']; assert r['user']['email']=='admin@test.local'; print('OK')"
      3. curl -sk -b /tmp/cookies.txt https://localhost:8009/api/auth/me -w "\n%{http_code}"
    Expected Result: Step 1 → 200, Step 2 → "OK", Step 3 → 200 with user object
    Evidence: .omo/evidence/task-10-login-flow.txt

  Scenario: Wrong password — secure error (no enumeration)
    Tool: Bash (curl)
    Preconditions: Same
    Steps:
      1. curl -sk -X POST https://localhost:8009/api/auth/login \
         -H "Content-Type: application/json" \
         -d '{"email":"admin@test.local","password":"wrong-password"}' -w "\n%{http_code}"
      2. curl -sk -X POST https://localhost:8009/api/auth/login \
         -H "Content-Type: application/json" \
         -d '{"email":"nonexistent@test.local","password":"anything"}' -w "\n%{http_code}"
    Expected Result: Both return 401 with the SAME error message (no user enumeration)
    Failure Indicators: Different error messages for wrong password vs. nonexistent email
    Evidence: .omo/evidence/task-10-login-security.txt

  Scenario: Logout invalidates session
    Tool: Bash (curl)
    Preconditions: Logged in
    Steps:
      1. Login and save cookies
      2. curl -sk -b /tmp/cookies.txt -X POST https://localhost:8009/api/auth/logout -w "\n%{http_code}"
      3. curl -sk -b /tmp/cookies.txt https://localhost:8009/api/auth/me -w "\n%{http_code}"
    Expected Result: Step 2 → 200, Step 3 → 401 (session invalidated)
    Evidence: .omo/evidence/task-10-logout.txt
  ```

  **Commit**: YES
  - Message: `feat(dashboard): add auth routes — login, logout, me endpoints with TDD`
  - Files: `dashboard/backend/main.py`, `dashboard/backend/tests/test_auth_routes.py`
  - Pre-commit: `uv run pytest dashboard/backend/tests/test_auth_routes.py`

- [x] 11. Admin user management routes

  **What to do**:
  - Add to `dashboard/backend/main.py`:
    - `GET /api/admin/users` — `Depends(require_admin)`, returns list of all users (id, email, display_name, is_admin, created_at)
    - `POST /api/admin/users` — `Depends(require_admin)`, creates new user (email, password, display_name, is_admin flag), returns created user
    - `PUT /api/admin/users/{user_id}/promote` — `Depends(require_admin)`, promotes to admin
    - `PUT /api/admin/users/{user_id}/demote` — `Depends(require_admin)`, demotes from admin (blocks if last admin)
    - `DELETE /api/admin/users/{user_id}` — `Depends(require_admin)`, deletes user (cascade removes memberships)
  - Add `dashboard/backend/tests/test_admin_routes.py` (TDD):
    - `test_list_users_requires_admin` — non-admin → 403
    - `test_list_users_as_admin` — admin → 200, returns user list
    - `test_create_user_as_admin` — creates user successfully
    - `test_admin_cannot_demote_self_if_last_admin` — blocks last admin demotion
    - `test_delete_user_cascades` — user deleted, memberships gone

  **Must NOT do**:
  - Do NOT expose password hashes in user list or any response
  - Do NOT allow non-admin users to access these endpoints
  - Do NOT allow admin to access tenant data (these routes are metadata only)
  - Do NOT log the created user's password

  **Recommended Agent Profile**:
  - **Category**: `unspecified-high`
    - Reason: 5 endpoints with admin authorization, self-demotion guard, TDD
  - **Skills**: []

  **Parallelization**:
  - **Can Run In Parallel**: YES (with Tasks 10, 12)
  - **Parallel Group**: Wave 2 (depends on Tasks 6, 7)
  - **Blocks**: Task 21 (admin user management page)
  - **Blocked By**: Task 6 (middleware — require_admin), Task 7 (UserService)

  **References**:
  - `dashboard/backend/main.py:2880-2920` — Existing `_require_admin_role()` pattern (to be replaced with Depends version)
  - `src/triple_hybrid_rag/auth/user_service.py` — UserService CRUD methods
  - `src/triple_hybrid_rag/auth/models.py` — UserPublic type

  **Acceptance Criteria**:
  - [ ] Test file: `dashboard/backend/tests/test_admin_routes.py`
  - [ ] `uv run pytest dashboard/backend/tests/test_admin_routes.py -v` → 5 tests PASS
  - [ ] Non-admin accessing GET /api/admin/users → 403
  - [ ] Admin creating user → 200, user appears in list

  **QA Scenarios (MANDATORY)**:

  ```
  Scenario: Admin CRUD flow
    Tool: Bash (curl)
    Preconditions: Admin logged in, session cookie available
    Steps:
      1. curl -sk -b /tmp/admin_cookies.txt https://localhost:8009/api/admin/users -w "\n%{http_code}"
      2. curl -sk -b /tmp/admin_cookies.txt -X POST https://localhost:8009/api/admin/users \
         -H "Content-Type: application/json" \
         -d '{"email":"newuser@test.local","password":"strong-pass-123","display_name":"New User","is_admin":false}' -w "\n%{http_code}"
      3. curl -sk -b /tmp/admin_cookies.txt https://localhost:8009/api/admin/users -w "\n%{http_code}" | python3 -c "import sys,json; users=json.load(sys.stdin); assert any(u['email']=='newuser@test.local' for u in users); print('OK')"
    Expected Result: Step 1 → 200, Step 2 → 200/201, Step 3 → "OK"
    Evidence: .omo/evidence/task-11-admin-crud.txt

  Scenario: Non-admin denied
    Tool: Bash (curl)
    Preconditions: Regular user logged in
    Steps:
      1. curl -sk -b /tmp/user_cookies.txt https://localhost:8009/api/admin/users -w "\n%{http_code}"
    Expected Result: 403 FORBIDDEN
    Evidence: .omo/evidence/task-11-non-admin-denied.txt
  ```

  **Commit**: YES
  - Message: `feat(dashboard): add admin user management routes with TDD`
  - Files: `dashboard/backend/main.py`, `dashboard/backend/tests/test_admin_routes.py`
  - Pre-commit: `uv run pytest dashboard/backend/tests/test_admin_routes.py`

- [x] 12. Tenant management routes

  **What to do**:
  - Add to `dashboard/backend/main.py`:
    - `GET /api/tenants` — `Depends(get_current_user)`, returns list of tenants for current user (from memberships) with role
    - `POST /api/tenants` — `Depends(get_current_user)`, creates new tenant (id, display_name), auto-adds creator as owner
    - `DELETE /api/tenants/{tenant_id}` — `Depends(verify_tenant_owner)`, deletes tenant (cascade via FK), invalidates all sessions for that tenant
    - `GET /api/tenants/{tenant_id}/members` — `Depends(verify_tenant_access)`, lists members with roles
    - `POST /api/tenants/{tenant_id}/members` — `Depends(verify_tenant_owner)`, invites user by email with role
    - `DELETE /api/tenants/{tenant_id}/members/{user_id}` — `Depends(verify_tenant_owner)`, removes member (blocks last owner)
  - Add `dashboard/backend/tests/test_tenant_routes.py` (TDD):
    - `test_list_tenants_for_user` — returns only user's tenants
    - `test_create_tenant_auto_owner` — creator is auto-added as owner
    - `test_delete_tenant_as_owner` — succeeds, tenant gone
    - `test_delete_tenant_as_non_owner` — 403
    - `test_invite_member` — owner invites, member can access
    - `test_remove_member` — owner removes, member loses access

  **Must NOT do**:
  - Do NOT expose tenant data to non-members (list returns only user's tenants)
  - Do NOT allow invalid tenant IDs (enforce `^[a-z0-9][a-z0-9-]*[a-z0-9]$`)
  - Do NOT return tenant config in list endpoint (config may contain provider keys)

  **Recommended Agent Profile**:
  - **Category**: `unspecified-high`
    - Reason: 6 endpoints with ownership verification, TDD, input validation
  - **Skills**: []

  **Parallelization**:
  - **Can Run In Parallel**: YES (with Tasks 10, 11)
  - **Parallel Group**: Wave 2 (depends on Tasks 6, 8, 9)
  - **Blocks**: Tasks 19, 22
  - **Blocked By**: Task 6 (middleware), Task 8 (TenantService), Task 9 (MembershipService)

  **References**:
  - `dashboard/backend/main.py:795-827` — Existing POST /api/config pattern
  - `src/triple_hybrid_rag/tenant.py` — TenantService methods
  - `src/triple_hybrid_rag/auth/membership_service.py` — MembershipService methods
  - `src/triple_hybrid_rag/auth/models.py` — TenantSummary type

  **Acceptance Criteria**:
  - [ ] Test file: `dashboard/backend/tests/test_tenant_routes.py`
  - [ ] `uv run pytest dashboard/backend/tests/test_tenant_routes.py -v` → 6 tests PASS
  - [ ] User creating tenant → 200, tenant appears in GET /api/tenants
  - [ ] Non-member accessing tenant members → 403

  **QA Scenarios (MANDATORY)**:

  ```
  Scenario: Tenant CRUD + member management flow
    Tool: Bash (curl)
    Preconditions: Two users created, both logged in
    Steps:
      1. Owner creates tenant via POST /api/tenants {"id":"test-team","display_name":"Test Team"}
      2. Verify tenant appears in owner's GET /api/tenants
      3. Owner invites other user: POST /api/tenants/test-team/members {"email":"member@test.local","role":"member"}
      4. Verify member sees tenant in their GET /api/tenants
      5. Non-member tries GET /api/tenants/test-team/members → 403
    Expected Result: All steps produce expected status codes
    Evidence: .omo/evidence/task-12-tenant-flow.txt

  Scenario: Cannot create duplicate tenant ID
    Tool: Bash (curl)
    Steps:
      1. curl -sk -b /tmp/owner_cookies.txt -X POST https://localhost:8009/api/tenants \
         -H "Content-Type: application/json" \
         -d '{"id":"test-team","display_name":"Duplicate"}' -w "\n%{http_code}"
    Expected Result: 409 CONFLICT (or 400 with clear message)
    Evidence: .omo/evidence/task-12-duplicate-tenant.txt
  ```

  **Commit**: YES
  - Message: `feat(dashboard): add tenant management routes — CRUD, member invite, role enforcement`
  - Files: `dashboard/backend/main.py`, `dashboard/backend/tests/test_tenant_routes.py`
  - Pre-commit: `uv run pytest dashboard/backend/tests/test_tenant_routes.py`

- [x] 13. Session store upgrade — server-gen IDs, per-user tracking, fixation fix

  **What to do**:
  - Update `dashboard/backend/session_store.py`:
    - Remove `session_id` from `CreateSessionRequest` equivalent (always server-generate via `uuid.uuid4()`)
    - Add `user_id` column to session creation: `CREATE_SESSION(session_id, tenant_id, user_id, subject_id, ...)`
    - Add `password_changed_at` validation: on session lookup, compare `session.created_at` vs `user.password_changed_at` — invalidate if password changed after session creation
    - Add `expire_sessions_for_user(user_id: str)` — invalidates ALL sessions for a user (used on password change)
    - Add `expire_sessions_for_tenant(tenant_id: str)` — invalidates ALL sessions for a tenant (used on tenant deletion)
    - Add `get_session_count_for_user(user_id: str) -> int` — for monitoring
    - Regenerate session ID on login: delete old session → create new (prevent session fixation)
  - Update `dashboard/backend/tests/test_session_state.py`:
    - Add `test_session_id_is_server_generated`
    - Add `test_expire_sessions_for_user`
    - Add `test_expire_sessions_for_tenant`
    - Add `test_password_change_invalidates_session`
    - Add `test_session_regenerated_on_login`

  **Must NOT do**:
  - Do NOT accept client-provided `session_id` from request body (always `uuid4()`)
  - Do NOT remove backward compatibility with existing session cookies (just upgrade creation logic)

  **Recommended Agent Profile**:
  - **Category**: `deep`
    - Reason: Refactoring session store with security hardening, multiple new methods, TDD
  - **Skills**: []

  **Parallelization**:
  - **Can Run In Parallel**: YES (with Tasks 7, 8, 9)
  - **Parallel Group**: Wave 2 (depends on Tasks 2, 3)
  - **Blocks**: Task 10 (login needs upgraded session store)
  - **Blocked By**: Task 2 (schema — rag_session_state now has user_id FK), Task 3 (types)

  **References**:
  - `dashboard/backend/session_store.py:1-440` — Full existing SessionStore
  - `dashboard/backend/main.py:438-610` — Session endpoint implementations
  - `dashboard/backend/tests/test_session_state.py` — Existing session tests
  - `src/triple_hybrid_rag/auth/models.py` — AuthSession type

  **Acceptance Criteria**:
  - [ ] `uv run pytest dashboard/backend/tests/test_session_state.py -v` → all existing + new tests PASS
  - [ ] Session IDs are always server-generated (uuid4)
  - [ ] Password change invalidates all existing sessions for that user
  - [ ] Tenant deletion invalidates all sessions for that tenant

  **QA Scenarios (MANDATORY)**:

  ```
  Scenario: Session ID is server-generated (fixation fix)
    Tool: Bash
    Preconditions: SessionStore available
    Steps:
      1. uv run python -c "
    import uuid
    sid = str(uuid.uuid4())
    # Verify it looks like a UUID
    assert len(sid) == 36
    assert sid.count('-') == 4
    print(f'Generated session ID: {sid}')
    "
    Expected Result: Prints UUID format session ID
    Evidence: .omo/evidence/task-13-server-gen-session.txt

  Scenario: Password change invalidates sessions
    Tool: Bash
    Preconditions: User with active sessions, password changed
    Steps:
      1. uv run pytest dashboard/backend/tests/test_session_state.py::test_password_change_invalidates_session -v
    Expected Result: PASS (session returns 401 after password change)
    Evidence: .omo/evidence/task-13-password-change-invalidation.txt
  ```

  **Commit**: YES
  - Message: `fix(dashboard): upgrade session store — server-gen IDs, per-user tracking, fixation fix`
  - Files: `dashboard/backend/session_store.py`, `dashboard/backend/tests/test_session_state.py`
  - Pre-commit: `uv run pytest dashboard/backend/tests/test_session_state.py`

- [x] 14. Wire auth dependency into existing API routes

  **What to do**:
  - In `dashboard/backend/main.py`, add `Depends(get_current_user)` to the app-level or router-level dependencies:
    - Add `app.add_middleware` or route-level dependency that applies `get_current_user` to all `/api/*` and `/v1/*` routes
    - Create a whitelist of unauthenticated routes: `/api/auth/login`, `/api/auth/logout`, `/api/health`
    - Routes that access data (config, database, ingestion, retrieval, graph, claims, etc.) require `Depends(verify_tenant_access)` — checks X-Tenant-ID against user's memberships
    - Admin-only routes (`/api/admin/*`, `/v1/admin/*`) require `Depends(require_admin)` AND `Depends(deny_tenant_access)` (admin cannot have X-Tenant-ID set)
  - Add auth bypass middleware for tests:
    - Check `X-Test-Auth-Bypass: true` header in test mode
    - If present, inject a test user context without requiring a real session
    - Only active when `RAG_TEST_MODE=true` env var is set

  **Must NOT do**:
  - Do NOT require auth on `/api/health` (unauthenticated health check)
  - Do NOT require auth on `/api/auth/login` and `/api/auth/logout` (obviously)
  - Do NOT break existing Playwright E2E specs (provide auth bypass for test mode)
  - Do NOT change route URLs or request/response shapes

  **Recommended Agent Profile**:
  - **Category**: `unspecified-high`
    - Reason: Touches 97+ route registrations, needs careful whitelist/blacklist approach
  - **Skills**: []

  **Parallelization**:
  - **Can Run In Parallel**: NO (must wait for all Wave 2 routes)
  - **Parallel Group**: Wave 3 (with Tasks 15, 16, 17)
  - **Blocks**: Tasks 18-25 (frontend and E2E need auth wired)
  - **Blocked By**: Task 10 (auth routes), Task 11 (admin routes), Task 12 (tenant routes)

  **References**:
  - `dashboard/backend/main.py:134-180` — Existing middleware pattern
  - `dashboard/backend/main.py:2880-2887` — Existing `_require_admin_role()` (to replace)
  - `dashboard/backend/main.py:493-495` — `_tenant_from_request()` (to upgrade with auth check)
  - `dashboard/backend/auth_middleware.py` — The dependencies to wire in

  **Acceptance Criteria**:
  - [ ] `curl -sk https://localhost:8009/api/health` → 200 (unauthenticated, whitelisted)
  - [ ] `curl -sk https://localhost:8009/api/config` → 401 (no session cookie)
  - [ ] `curl -sk https://localhost:8009/api/config -H "Cookie: thr_session_id=$VALID_SID"` → 200 (authenticated)
  - [ ] `curl -sk https://localhost:8009/api/database/stats -H "Cookie: thr_session_id=$ADMIN_SID"` → 403 (admin cannot access tenant data)
  - [ ] All existing tests pass: `uv run pytest tests/ -q --ignore=tests/test_auth.py --ignore=tests/test_user_service.py --ignore=tests/test_membership_service.py` (tests using auth bypass fixture)

  **QA Scenarios (MANDATORY)**:

  ```
  Scenario: Auth wall — unauthenticated requests rejected
    Tool: Bash (curl)
    Preconditions: Dashboard running, middleware wired
    Steps:
      1. curl -sk -o /dev/null -w "%{http_code}" https://localhost:8009/api/config
      2. curl -sk -o /dev/null -w "%{http_code}" https://localhost:8009/api/database/stats
      3. curl -sk -o /dev/null -w "%{http_code}" https://localhost:8009/api/retrieve
      4. curl -sk -o /dev/null -w "%{http_code}" https://localhost:8009/v1/query
    Expected Result: All return 401
    Failure Indicators: Any return 200 (route not protected)
    Evidence: .omo/evidence/task-14-auth-wall.txt

  Scenario: Admin cannot access tenant data
    Tool: Bash (curl)
    Preconditions: Admin logged in
    Steps:
      1. curl -sk -b /tmp/admin_cookies.txt -H "X-Tenant-ID: default" \
         https://localhost:8009/api/database/stats -w "\n%{http_code}"
    Expected Result: 403 FORBIDDEN
    Evidence: .omo/evidence/task-14-admin-denied.txt

  Scenario: Cross-tenant access denied
    Tool: Bash (curl)
    Preconditions: User logged in (member of tenant-a only)
    Steps:
      1. curl -sk -b /tmp/user_cookies.txt -H "X-Tenant-ID: tenant-b" \
         https://localhost:8009/api/database/stats -w "\n%{http_code}"
    Expected Result: 403 FORBIDDEN
    Evidence: .omo/evidence/task-14-cross-tenant-denied.txt
  ```

  **Commit**: YES
  - Message: `feat(dashboard): wire auth dependency into all API routes — enforce tenant access`
  - Files: `dashboard/backend/main.py`
  - Pre-commit: `uv run pytest tests/ -q --ignore=tests/test_auth.py 2>&1 | tail -5`

- [x] 15. Fix dashboard ingestion hardcoding — propagate tenant_id

  **What to do**:
  - In `dashboard/backend/main.py`, find all ~26 occurrences of `tenant_id="default"` in the ingestion pipeline (lines ~1125-1533) and replace with `tenant_id` derived from request context:
    - `run_ingestion()` already accepts `tenant_id` parameter — ensure it's propagated to ALL downstream calls
    - In `_ingest_file_content()`: use `tenant_id` param instead of hardcoded `"default"` for chunker, embedder, DB writes
    - In `_store_document()`: use `tenant_id` param for INSERT
    - In `_create_chunks()`: use `tenant_id` param for parent/child chunk INSERT
    - In `_ingest_to_pgvector()`: use `tenant_id` param for vector storage
    - Any remaining `"default"` strings that are legitimate default values (not hardcoded tenant) should be explicitly documented with a comment
  - After fix: `grep -n 'tenant_id="default"' dashboard/backend/main.py` should return 0 results (or only in documented fallback comments)

  **Must NOT do**:
  - Do NOT change the ingestion pipeline's public API signature
  - Do NOT change how chunks/documents are stored — only change the tenant_id value
  - Do NOT touch non-ingestion uses of `"default"` without documenting them (config fallback in `_route_tenant` is fine)

  **Recommended Agent Profile**:
  - **Category**: `deep`
    - Reason: ~26 surgical replacements, need to verify each is correct, risk of breaking ingestion
  - **Skills**: []

  **Parallelization**:
  - **Can Run In Parallel**: YES (with Tasks 16, 17)
  - **Parallel Group**: Wave 3
  - **Blocks**: None directly
  - **Blocked By**: Task 14 (auth must be wired first so tenant_id is available from request)

  **References**:
  - `dashboard/backend/main.py:1125-1533` — The ingestion pipeline with ~26 hardcodings
  - `dashboard/backend/main.py:493-495` — `_tenant_from_request()` to get tenant_id

  **Acceptance Criteria**:
  - [ ] `grep -c 'tenant_id="default"' dashboard/backend/main.py` → 0 (or near-zero with documented comments)
  - [ ] Ingestion upload via dashboard works for non-default tenants: upload file → chunks stored with correct tenant_id
  - [ ] Existing tests pass: `uv run pytest dashboard/backend/tests/ -v 2>&1 | tail -10`

  **QA Scenarios (MANDATORY)**:

  ```
  Scenario: Ingestion respects tenant from request header
    Tool: Bash (curl)
    Preconditions: User logged in, member of "test-team" tenant, test file available
    Steps:
      1. Create a test file: echo "test content for tenant scoping" > /tmp/test-ingest.txt
      2. curl -sk -b /tmp/user_cookies.txt -H "X-Tenant-ID: test-team" \
         -X POST https://localhost:8009/api/ingest/upload \
         -F "file=@/tmp/test-ingest.txt" -w "\n%{http_code}"
      3. Check DB for tenant correctness:
         uv run python -c "
    import asyncpg, asyncio
    async def check():
        conn = await asyncpg.connect('postgresql://postgres:postgres@localhost:54332/ragdb')
        docs = await conn.fetch(\"SELECT tenant_id FROM rag_documents ORDER BY created_at DESC LIMIT 1\")
        assert docs and docs[0]['tenant_id'] == 'test-team', f'Expected test-team, got {docs[0][\"tenant_id\"] if docs else \"none\"}'
        print(f'OK: document stored with tenant_id={docs[0][\"tenant_id\"]}')
        await conn.close()
    asyncio.run(check())
    "
    Expected Result: Step 2 → 200/201, Step 3 → "OK: document stored with tenant_id=test-team"
    Evidence: .omo/evidence/task-15-ingestion-tenant.txt

  Scenario: No hardcoded "default" remains
    Tool: Bash (grep)
    Steps:
      1. grep -n 'tenant_id="default"' dashboard/backend/main.py || echo "PASS: no hardcoded defaults"
    Expected Result: "PASS: no hardcoded defaults" (or list of only documented fallback comments)
    Evidence: .omo/evidence/task-15-no-hardcoded.txt
  ```

  **Commit**: YES
  - Message: `fix(dashboard): propagate tenant_id in ingestion pipeline — remove ~26 hardcoded defaults`
  - Files: `dashboard/backend/main.py`
  - Pre-commit: `uv run pytest dashboard/backend/tests/test_ingestion_review_queue_api.py -v`

- [x] 16. Fix config endpoint — require tenant auth

  **What to do**:
  - In `dashboard/backend/main.py`:
    - `GET /api/config` — add `Depends(verify_tenant_access)`, return config scoped to requesting tenant (merge tenant overrides from `rag_tenants.config` JSONB)
    - `POST /api/config` — add `Depends(verify_tenant_owner)` (only tenant owner can modify config), validate config keys against `RAGConfig` fields, store overrides in `rag_tenants.config`
    - `POST /api/config/reload` — add `Depends(require_admin)` (reload is a system-wide operation)
  - Update `dashboard/backend/tests/test_config_routes.py` (or add to existing test):
    - `test_get_config_as_tenant_member` → 200, returns scoped config
    - `test_set_config_as_non_owner` → 403
    - `test_set_config_as_owner` → 200, config updated
    - `test_get_config_unauthenticated` → 401

  **Must NOT do**:
  - Do NOT write config changes to `.env` file (store in `rag_tenants.config` JSONB only)
  - Do NOT expose provider API keys or secrets in config responses

  **Recommended Agent Profile**:
  - **Category**: `quick`
    - Reason: 2-3 endpoint modifications, auth dependency addition, targeted tests
  - **Skills**: []

  **Parallelization**:
  - **Can Run In Parallel**: YES (with Tasks 15, 17)
  - **Parallel Group**: Wave 3
  - **Blocks**: None
  - **Blocked By**: Task 14 (auth wired)

  **References**:
  - `dashboard/backend/main.py:795-827` — Current POST /api/config (to add auth to)
  - `dashboard/backend/main.py:748-793` — Current GET /api/config (to add auth to)
  - `dashboard/backend/auth_middleware.py` — `verify_tenant_access`, `verify_tenant_owner` dependencies

  **Acceptance Criteria**:
  - [ ] `curl -sk https://localhost:8009/api/config` → 401 (unauthenticated)
  - [ ] Authenticated member can GET config → 200
  - [ ] Non-owner cannot POST config → 403
  - [ ] Owner can POST config → 200

  **QA Scenarios (MANDATORY)**:

  ```
  Scenario: Config access control
    Tool: Bash (curl)
    Preconditions: User is member of test-team, not owner of another-team
    Steps:
      1. curl -sk -b /tmp/user_cookies.txt -H "X-Tenant-ID: test-team" https://localhost:8009/api/config -w "\n%{http_code}"
      2. curl -sk -b /tmp/user_cookies.txt -H "X-Tenant-ID: test-team" -X POST https://localhost:8009/api/config \
         -H "Content-Type: application/json" -d '{"rag_top_k": 5}' -w "\n%{http_code}"
    Expected Result: Step 1 → 200, Step 2 depends on role: 200 if owner, 403 if member
    Evidence: .omo/evidence/task-16-config-auth.txt
  ```

  **Commit**: YES
  - Message: `fix(dashboard): add tenant auth to config endpoints — owner-only writes`
  - Files: `dashboard/backend/main.py`
  - Pre-commit: `uv run pytest dashboard/backend/tests/ -k config -v`

- [x] 17. Tenant deletion cascade — invalidate sessions + hard delete data

  **What to do**:
  - In `src/triple_hybrid_rag/tenant.py` `TenantService.delete_tenant()`:
    - Before deleting tenant row:
      1. Call `SessionStore.expire_sessions_for_tenant(tenant_id)` to invalidate all active sessions
      2. Delete all `rag_user_tenant_memberships WHERE tenant_id = $1` (cascade handled by FK, but explicit is safer)
      3. Delete tenant — existing FK ON DELETE CASCADE on data tables handles document/chunk/entity cleanup
    - Return `True` on success
  - Add audit logging: record `SecurityAuditEvent` with `action="tenant_deleted"`, `tenant_id`, `actor=requesting_user_id`
  - Block deletion of "default" tenant (special system tenant)
  - Add `tests/test_tenant.py` test:
    - `test_delete_tenant_cascades_data` — verify child rows deleted
    - `test_delete_tenant_invalidates_sessions` — verify sessions expired
    - `test_cannot_delete_default_tenant` — blocked

  **Must NOT do**:
  - Do NOT use `CASCADE` in the DELETE statement for the tenant itself (let FK constraints handle it)
  - Do NOT delete the "default" tenant (raise error with clear message)
  - Do NOT skip session invalidation step

  **Recommended Agent Profile**:
  - **Category**: `deep`
    - Reason: Multi-step cascade, audit logging, ensuring data integrity
  - **Skills**: []

  **Parallelization**:
  - **Can Run In Parallel**: YES (with Tasks 15, 16)
  - **Parallel Group**: Wave 3
  - **Blocks**: None
  - **Blocked By**: Task 8 (TenantService), Task 9 (MembershipService), Task 13 (SessionStore)

  **References**:
  - `src/triple_hybrid_rag/tenant.py:264-310` — Existing delete_tenant method
  - `dashboard/backend/session_store.py` — `expire_sessions_for_tenant()`
  - `database/schema.sql` — FK ON DELETE CASCADE definitions
  - `src/triple_hybrid_rag/policy.py:1100-1200` — SecurityAuditEvent pattern

  **Acceptance Criteria**:
  - [ ] `uv run pytest tests/test_tenant.py::test_delete_tenant_cascades_data -v` → PASS
  - [ ] `uv run pytest tests/test_tenant.py::test_delete_tenant_invalidates_sessions -v` → PASS
  - [ ] `uv run pytest tests/test_tenant.py::test_cannot_delete_default_tenant -v` → PASS

  **QA Scenarios (MANDATORY)**:

  ```
  Scenario: Full tenant deletion cascade
    Tool: Bash
    Preconditions: Tenant "delete-test" exists with documents, chunks, members
    Steps:
      1. uv run pytest tests/test_tenant.py::test_delete_tenant_cascades_data -v
      2. uv run python -c "
    import asyncpg, asyncio
    async def check():
        conn = await asyncpg.connect('postgresql://postgres:postgres@localhost:54332/ragdb')
        docs = await conn.fetchval(\"SELECT COUNT(*) FROM rag_documents WHERE tenant_id='delete-test'\")
        assert docs == 0, f'Documents not deleted: {docs} remaining'
        sessions = await conn.fetchval(\"SELECT COUNT(*) FROM rag_session_state WHERE tenant_id='delete-test'\")
        assert sessions == 0 or all row expired, f'Sessions not invalidated'
        print('OK: cascade verified')
        await conn.close()
    asyncio.run(check())
    "
    Expected Result: "OK: cascade verified", exit 0
    Evidence: .omo/evidence/task-17-deletion-cascade.txt

  Scenario: Default tenant protected
    Tool: Bash
    Steps:
      1. uv run pytest tests/test_tenant.py::test_cannot_delete_default_tenant -v
    Expected Result: PASS — deletion blocked with clear error
    Evidence: .omo/evidence/task-17-default-protected.txt
  ```

  **Commit**: YES
  - Message: `fix(tenant): harden tenant deletion — cascade sessions, audit log, block default deletion`
  - Files: `src/triple_hybrid_rag/tenant.py`, `tests/test_tenant.py`
  - Pre-commit: `uv run pytest tests/test_tenant.py`

- [x] 18. Login page + AuthProvider context

  **What to do**:
  - Create `dashboard/frontend/src/components/LoginPage.tsx`:
    - Email + password form with validation
    - Calls `POST /api/auth/login` via `useApi` hook
    - On success: stores session cookie, triggers `AuthProvider` state update
    - Error states: invalid credentials (401), network error, server error
    - Visual: centered card with email input, password input, "Sign In" button, app logo/name
  - Create `dashboard/frontend/src/context/AuthContext.tsx`:
    - `AuthProvider` component wrapping children
    - State: `user: UserPublic | null`, `tenants: TenantSummary[]`, `isLoading: boolean`, `error: string | null`
    - `login(email, password)` — calls API, sets user+tenants, stores in state
    - `logout()` — calls `POST /api/auth/logout`, clears state
    - `refreshUser()` — calls `GET /api/auth/me`, refreshes state
    - On mount: calls `refreshUser()` to restore session from existing cookie (if any)
  - Wire into `App.tsx`:
    - If `user === null && !isLoading` → render `<LoginPage />`
    - If `user !== null` → render existing app with `<TenantProvider>` (tenant selection happens after login)
    - The provider wraps the entire app: `<AuthProvider><AppContent /></AuthProvider>`

  **Must NOT do**:
  - Do NOT introduce React Router (keep state-based routing)
  - Do NOT store password in state or localStorage (only in memory during login request)
  - Do NOT store JWT tokens in localStorage (use httponly cookies only)

  **Recommended Agent Profile**:
  - **Category**: `visual-engineering`
    - Reason: UI component design + auth state management + React context
  - **Skills**: []

  **Parallelization**:
  - **Can Run In Parallel**: NO (foundation for all other frontend tasks)
  - **Parallel Group**: Wave 4 (first task)
  - **Blocks**: Tasks 19, 20, 21, 22
  - **Blocked By**: Task 10 (auth routes), Task 14 (middleware wired)

  **References**:
  - `dashboard/frontend/src/App.tsx:1-120` — Current app structure, Provider wrapping pattern, page state
  - `dashboard/frontend/src/context/TenantContext.tsx:1-110` — Existing Provider pattern to follow
  - `dashboard/frontend/src/hooks/useApi.ts:1-50` — API call patterns (fetch, headers, error handling)
  - `dashboard/frontend/src/components/Sidebar.tsx` — Current layout (login page replaces sidebar+content when unauthenticated)
  - `src/triple_hybrid_rag/auth/models.py` — UserPublic, TenantSummary, LoginResponse types

  **Acceptance Criteria**:
  - [ ] LoginPage renders at root when unauthenticated
  - [ ] Email + password form submits to `/api/auth/login`
  - [ ] Successful login shows tenant picker (transition to app)
  - [ ] Failed login shows error message (does not reveal whether email exists)
  - [ ] Logout returns to login page
  - [ ] Refresh preserves session (cookie persists)

  **QA Scenarios (MANDATORY)**:

  ```
  Scenario: Happy path — login with valid credentials
    Tool: Playwright
    Preconditions: Dashboard running, admin user bootstrapped
    Steps:
      1. page.goto('https://localhost:5173')
      2. Wait for selector: '.login-form' (page.waitForSelector)
      3. page.fill('input[name="email"]', 'admin@test.local')
      4. page.fill('input[name="password"]', 'test-password-123')
      5. page.click('button[type="submit"]')
      6. Wait for selector: '.tenant-picker' or '.sidebar' (assert authenticated)
      7. page.screenshot({ path: '.omo/evidence/task-18-login-success.png' })
    Expected Result: After submit, tenant picker or sidebar is visible (no longer on login page)
    Failure Indicators: Still on login page, error message shown, 401 in network tab
    Evidence: .omo/evidence/task-18-login-success.png

  Scenario: Invalid login shows error
    Tool: Playwright
    Steps:
      1. page.goto('https://localhost:5173')
      2. page.fill('input[name="email"]', 'admin@test.local')
      3. page.fill('input[name="password"]', 'wrong-password')
      4. page.click('button[type="submit"]')
      5. Wait for selector: '.error-message' or text containing 'Invalid'
      6. Assert page.locator('.login-form').isVisible() (still on login page)
      7. page.screenshot({ path: '.omo/evidence/task-18-login-fail.png' })
    Expected Result: Error message displayed, still on login page, no tenant picker visible
    Evidence: .omo/evidence/task-18-login-fail.png

  Scenario: Logout returns to login
    Tool: Playwright
    Steps:
      1. Login successfully
      2. Click logout button (selector: '.logout-button' or text 'Logout')
      3. Wait for selector: '.login-form'
      4. page.screenshot({ path: '.omo/evidence/task-18-logout-success.png' })
    Expected Result: Login form is visible after logout
    Evidence: .omo/evidence/task-18-logout-success.png
  ```

  **Commit**: YES
  - Message: `feat(dashboard): add login page and AuthProvider context`
  - Files: `dashboard/frontend/src/components/LoginPage.tsx`, `dashboard/frontend/src/context/AuthContext.tsx`, `dashboard/frontend/src/App.tsx`
  - Pre-commit: `cd dashboard/frontend && npx tsc --noEmit`

- [x] 19. Dynamic TenantSelector — fetch from API instead of hardcoded

  **What to do**:
  - Refactor `dashboard/frontend/src/components/TenantSelector.tsx`:
    - Remove hardcoded tenant list (the 5 literal strings: `default`, `rare-earth-markets`, `tenant-a`, `tenant-b`, `tenant-c`)
    - Add `useEffect` to fetch `GET /api/tenants` on mount (and when user changes)
    - Populate dropdown dynamically from API response
    - Selected tenant stored in `TenantContext` (existing mechanism via `setTenantId`)
    - Add loading state: spinner while fetching tenants
    - Add empty state: "No tenants — create one or ask an admin to add you" message
    - Add error state: "Failed to load tenants" with retry button
  - Keep existing `TenantContext` and `useTenant` hook — only change the data source

  **Must NOT do**:
  - Do NOT remove the `X-Tenant-ID` header sending (keep existing API integration)
  - Do NOT change the `TenantProvider` session creation flow (defer to auth context)
  - Do NOT add tenant creation to the selector (separate UI in Task 22)

  **Recommended Agent Profile**:
  - **Category**: `visual-engineering`
    - Reason: UI component refactor with API integration, loading/empty/error states
  - **Skills**: []

  **Parallelization**:
  - **Can Run In Parallel**: YES (with Tasks 20, 21, 22 after Task 18)
  - **Parallel Group**: Wave 4
  - **Blocks**: Task 20 (tenant picker cards + dropdown)
  - **Blocked By**: Task 12 (tenant routes), Task 14 (auth wired), Task 18 (AuthProvider)

  **References**:
  - `dashboard/frontend/src/components/TenantSelector.tsx:1-80` — Current hardcoded selector
  - `dashboard/frontend/src/context/TenantContext.tsx:1-110` — TenantProvider with setTenantId
  - `dashboard/frontend/src/hooks/useApi.ts` — API call patterns to follow

  **Acceptance Criteria**:
  - [ ] TenantSelector fetches from `GET /api/tenants` on mount
  - [ ] Dropdown shows only user's tenants (not all tenants in system)
  - [ ] Empty state: user with no tenants sees helpful message
  - [ ] Loading state: spinner while fetching
  - [ ] Error state: retry button on fetch failure
  - [ ] No hardcoded tenant strings remain in the component

  **QA Scenarios (MANDATORY)**:

  ```
  Scenario: Tenant list loads dynamically
    Tool: Playwright
    Preconditions: User logged in, member of 2 tenants
    Steps:
      1. Login and navigate to dashboard
      2. Open tenant selector dropdown
      3. Assert dropdown contains exactly the user's tenants (not hardcoded list)
      4. page.screenshot({ path: '.omo/evidence/task-19-dynamic-tenants.png' })
    Expected Result: Dropdown lists user's actual tenants from API
    Evidence: .omo/evidence/task-19-dynamic-tenants.png

  Scenario: User with no tenants sees empty state
    Tool: Playwright
    Preconditions: User created but not added to any tenant
    Steps:
      1. Login as tenantless user
      2. Assert page contains text "No tenants" or similar
      3. page.screenshot({ path: '.omo/evidence/task-19-empty-state.png' })
    Expected Result: Helpful empty state shown, not blank page
    Evidence: .omo/evidence/task-19-empty-state.png
  ```

  **Commit**: YES
  - Message: `feat(dashboard): replace hardcoded TenantSelector with dynamic API-driven list`
  - Files: `dashboard/frontend/src/components/TenantSelector.tsx`
  - Pre-commit: `cd dashboard/frontend && npx tsc --noEmit`

- [x] 20. Tenant picker cards + dropdown navigation

  **What to do**:
  - Create `dashboard/frontend/src/components/TenantPicker.tsx`:
    - After login, before entering a tenant workspace: display tenant cards/tiles grid
    - Each card shows: tenant `display_name`, user's `role` badge (Owner/Member), member count
    - Clicking a card: sets active tenant via `setTenantId()`, transitions to dashboard workspace
    - "Create New Tenant" card/button at the end (if user has no tenants or wants more)
  - Update `dashboard/frontend/src/components/Sidebar.tsx`:
    - Add tenant name display in top bar (current active tenant)
    - Add dropdown in top bar to switch tenants without going back to picker
    - Dropdown shows all user's tenants with current tenant highlighted
    - Clicking another tenant switches context
  - Update `App.tsx`:
    - After login but before tenant selected: show `<TenantPicker />`
    - After tenant selected: show existing dashboard with sidebar

  **Must NOT do**:
  - Do NOT show tenant data from other tenants in the picker (only user's tenants)
  - Do NOT lose app state on tenant switch (preserve current page)

  **Recommended Agent Profile**:
  - **Category**: `visual-engineering`
    - Reason: Card grid UI, dropdown, tenant switching UX, React state management
  - **Skills**: []

  **Parallelization**:
  - **Can Run In Parallel**: YES (with Tasks 21, 22 after Task 18)
  - **Parallel Group**: Wave 4
  - **Blocks**: None directly
  - **Blocked By**: Task 18 (AuthProvider), Task 19 (dynamic TenantSelector)

  **References**:
  - `dashboard/frontend/src/App.tsx:57-96` — Page routing switch (add picker state)
  - `dashboard/frontend/src/components/Sidebar.tsx:1-100` — Current sidebar with TenantSelector
  - `dashboard/frontend/src/context/TenantContext.tsx` — `setTenantId()` for switching

  **Acceptance Criteria**:
  - [ ] After login, tenant cards grid is displayed
  - [ ] Each card shows tenant name + role + member count
  - [ ] Clicking a card enters that tenant's workspace
  - [ ] Top bar shows current tenant name with dropdown to switch
  - [ ] Switching tenants preserves current page

  **QA Scenarios (MANDATORY)**:

  ```
  Scenario: Tenant picker cards after login
    Tool: Playwright
    Preconditions: User logged in, member of 2+ tenants
    Steps:
      1. Login successfully
      2. Wait for selector: '.tenant-card' or '.tenant-picker'
      3. Assert at least 2 tenant cards visible
      4. Click first tenant card
      5. Assert sidebar appears (entered workspace)
      6. page.screenshot({ path: '.omo/evidence/task-20-tenant-picker.png' })
    Expected Result: Cards visible, clicking enters workspace
    Evidence: .omo/evidence/task-20-tenant-picker.png

  Scenario: Tenant switch via top bar dropdown
    Tool: Playwright
    Preconditions: In tenant workspace
    Steps:
      1. Click tenant name in top bar (dropdown trigger)
      2. Wait for dropdown menu
      3. Click different tenant
      4. Assert context switched (tenant name in top bar updated)
      5. page.screenshot({ path: '.omo/evidence/task-20-tenant-switch.png' })
    Expected Result: Tenant context switches, data refreshes for new tenant
    Evidence: .omo/evidence/task-20-tenant-switch.png
  ```

  **Commit**: YES
  - Message: `feat(dashboard): add tenant picker cards and top-bar dropdown for tenant switching`
  - Files: `dashboard/frontend/src/components/TenantPicker.tsx`, `dashboard/frontend/src/components/Sidebar.tsx`, `dashboard/frontend/src/App.tsx`

- [x] 21. Admin user management page

  **What to do**:
  - Create `dashboard/frontend/src/components/AdminUsersPage.tsx`:
    - Only visible to admin users (check `user.is_admin` from AuthContext)
    - User list table: email, display name, admin badge, created date
    - "Create User" button → modal form: email, password, display name, is_admin checkbox
    - "Promote" / "Demote" buttons on each row (admin toggle)
    - "Delete" button on each row with confirmation dialog
    - "Reset Password" button → modal: new password input with validation
    - Calls: `GET /api/admin/users`, `POST /api/admin/users`, `PUT /api/admin/users/{id}/promote`, `PUT /api/admin/users/{id}/demote`, `DELETE /api/admin/users/{id}`
  - Add page to `App.tsx` page switch: `admin-users` page enum value
  - Add sidebar navigation item: "Admin: Users" (only visible when `user.is_admin`)
  - Error handling: show API errors, prevent demoting self as last admin

  **Must NOT do**:
  - Do NOT expose password hashes in any UI
  - Do NOT show admin page to non-admin users (hide nav item + guard with 403 redirect)
  - Do NOT pre-fill or show generated passwords (use masking)

  **Recommended Agent Profile**:
  - **Category**: `visual-engineering`
    - Reason: Admin UI with CRUD forms, modals, table, role-based visibility
  - **Skills**: []

  **Parallelization**:
  - **Can Run In Parallel**: YES (with Tasks 20, 22 after Task 18)
  - **Parallel Group**: Wave 4
  - **Blocks**: None
  - **Blocked By**: Task 11 (admin routes), Task 18 (AuthProvider)

  **References**:
  - `dashboard/frontend/src/components/AdminModelSetup.tsx` — Existing admin page pattern (role-gated, API calls)
  - `dashboard/frontend/src/hooks/useApi.ts` — `useAdminModels()` pattern for admin API calls
  - `dashboard/frontend/src/types/index.ts` — TypeScript type definitions
  - `dashboard/frontend/src/components/Sidebar.tsx` — Navigation item pattern

  **Acceptance Criteria**:
  - [ ] AdminUsersPage shows list of all users (fetched from API)
  - [ ] Create User modal creates user successfully, list refreshes
  - [ ] Promote/Demote toggles admin status
  - [ ] Delete user with confirmation removes from list
  - [ ] Non-admin users cannot see the page (nav item hidden + API 403 handled)
  - [ ] Last admin cannot be demoted (error message shown)

  **QA Scenarios (MANDATORY)**:

  ```
  Scenario: Admin creates a new user
    Tool: Playwright
    Preconditions: Admin logged in
    Steps:
      1. Navigate to 'Admin: Users' in sidebar
      2. Wait for user table
      3. Click 'Create User' button
      4. Fill modal: email='newuser@test.local', password='strong-pass-123', display_name='New User'
      5. Click 'Create' in modal
      6. Assert new user appears in table
      7. page.screenshot({ path: '.omo/evidence/task-21-admin-create-user.png' })
    Expected Result: New user row visible in table
    Evidence: .omo/evidence/task-21-admin-create-user.png

  Scenario: Non-admin cannot see admin page
    Tool: Playwright
    Preconditions: Regular user logged in
    Steps:
      1. Assert sidebar does NOT contain 'Admin: Users' link
      2. Attempt to navigate to admin-users state (if URL-routable)
    Expected Result: Admin page not accessible, no nav item shown
    Evidence: .omo/evidence/task-21-non-admin-hidden.png

  Scenario: Prevent demoting last admin
    Tool: Playwright
    Preconditions: Only ONE admin user exists
    Steps:
      1. Navigate to Admin: Users
      2. Click 'Demote' on the only admin
      3. Assert error message "Cannot demote the last admin" is shown
      4. Assert user remains admin in table
    Expected Result: Demotion blocked with clear error
    Evidence: .omo/evidence/task-21-last-admin-protected.png
  ```

  **Commit**: YES
  - Message: `feat(dashboard): add admin user management page — create, promote, demote, delete`
  - Files: `dashboard/frontend/src/components/AdminUsersPage.tsx`, `dashboard/frontend/src/App.tsx`, `dashboard/frontend/src/components/Sidebar.tsx`

- [x] 22. Tenant management UI — create, delete, invite members

  **What to do**:
  - Create `dashboard/frontend/src/components/TenantManager.tsx`:
    - Accessible from tenant picker or from settings page
    - "Create Tenant" button → modal: tenant ID (auto-generated slug suggestion), display name
    - Calls `POST /api/tenants` to create
    - Tenant list: owned tenants with management options, member tenants with view-only
    - For owned tenants: "Members" tab showing member list with roles
    - "Invite Member" button → modal: email input, role dropdown (member/owner)
    - "Remove" button on each member (confirmation, blocks removing last owner)
    - "Delete Tenant" button (confirmation with tenant name re-entry)
    - Calls: `POST /api/tenants`, `DELETE /api/tenants/{id}`, `GET /api/tenants/{id}/members`, `POST /api/tenants/{id}/members`, `DELETE /api/tenants/{id}/members/{user_id}`
  - Add page to `App.tsx` page switch: `tenant-manager` page enum value
  - Add to tenant picker: gear/settings icon opening TenantManager for each owned tenant

  **Must NOT do**:
  - Do NOT show member management for tenants where user is not owner
  - Do NOT allow invalid tenant IDs (enforce client-side validation matching server regex)
  - Do NOT show tenant config/provider keys in member view

  **Recommended Agent Profile**:
  - **Category**: `visual-engineering`
    - Reason: Management UI with CRUD modals, member table, confirmation dialogs
  - **Skills**: []

  **Parallelization**:
  - **Can Run In Parallel**: YES (with Tasks 20, 21 after Task 18)
  - **Parallel Group**: Wave 4
  - **Blocks**: None
  - **Blocked By**: Task 12 (tenant routes), Task 18 (AuthProvider), Task 20 (tenant picker)

  **References**:
  - `dashboard/frontend/src/components/ConfigPanel.tsx` — Existing settings/management page pattern
  - `dashboard/frontend/src/hooks/useApi.ts` — API call patterns
  - `dashboard/frontend/src/components/TenantPicker.tsx` — Tenant card interactions

  **Acceptance Criteria**:
  - [ ] Create tenant: modal with ID + display name, creates via API, appears in list
  - [ ] Invite member: owner emails a user, member appears in member list
  - [ ] Remove member: owner removes, member disappears, last owner cannot be removed
  - [ ] Delete tenant: confirmation (re-enter tenant name), cascades data
  - [ ] Non-owner: sees member list but cannot manage (buttons disabled/hidden)

  **QA Scenarios (MANDATORY)**:

  ```
  Scenario: Create tenant flow
    Tool: Playwright
    Preconditions: User logged in
    Steps:
      1. Click 'Create Tenant' from tenant picker
      2. Fill tenant ID: 'my-new-team', display name: 'My New Team'
      3. Click 'Create'
      4. Assert new tenant card appears in picker
      5. page.screenshot({ path: '.omo/evidence/task-22-create-tenant.png' })
    Expected Result: Tenant created and appears in picker
    Evidence: .omo/evidence/task-22-create-tenant.png

  Scenario: Invite and manage members
    Tool: Playwright
    Preconditions: User owns a tenant, another user exists
    Steps:
      1. Open tenant manager for owned tenant
      2. Click 'Invite Member'
      3. Enter other user's email, select 'member' role
      4. Assert member appears in list
      5. Click 'Remove' on the member
      6. Assert member removed from list
      7. page.screenshot({ path: '.omo/evidence/task-22-member-management.png' })
    Expected Result: Invite and remove member works
    Evidence: .omo/evidence/task-22-member-management.png

  Scenario: Delete tenant with confirmation
    Tool: Playwright
    Preconditions: User owns a test tenant
    Steps:
      1. Open tenant manager for owned tenant
      2. Click 'Delete Tenant'
      3. Confirmation dialog appears — re-enter tenant name
      4. Click confirm delete
      5. Assert tenant removed from picker
    Expected Result: Tenant deleted, removed from picker
    Evidence: .omo/evidence/task-22-delete-tenant.png
  ```

  **Commit**: YES
  - Message: `feat(dashboard): add tenant management UI — create, delete, manage members`
  - Files: `dashboard/frontend/src/components/TenantManager.tsx`, `dashboard/frontend/src/App.tsx`

- [x] 23. Playwright auth fixtures + login helper

  **What to do**:
  - Update `dashboard/frontend/e2e/_fixtures.ts`:
    - Add `loginAs(email: string, password: string)` helper function:
      - Navigate to login page
      - Fill email + password
      - Click submit
      - Wait for tenant picker or dashboard to appear
      - Return void (session cookie handled by browser)
    - Add `bootstrapTestUser(email, password, isAdmin)` helper that calls `thr admin bootstrap` or `POST /api/admin/users` before tests
    - Add `createTestTenant(name)` helper for test isolation
    - Add `cleanupTestData()` helper to remove test users/tenants after test suite
    - Preserve existing `SESSION_BODY` for backward compatibility with existing non-auth specs
  - Update `dashboard/frontend/playwright.config.ts` if needed:
    - Set `baseURL` to `https://localhost:5173`
    - Configure `ignoreHTTPSErrors: true` for self-signed certs in dev
    - Add `globalSetup` if bootstrapping is needed before all tests

  **Must NOT do**:
  - Do NOT hardcode real credentials in fixture files (use env vars or test-only values)
  - Do NOT remove or break existing non-auth E2E fixtures
  - Do NOT run bootstrap every test (do once in globalSetup or use conditional)

  **Recommended Agent Profile**:
  - **Category**: `unspecified-high`
    - Reason: Test infrastructure setup, auth helpers, fixture design
  - **Skills**: [`playwright-cli`]
    - `playwright-cli`: For Playwright-specific fixture patterns and configuration

  **Parallelization**:
  - **Can Run In Parallel**: NO (first, unblocks Tasks 24, 25)
  - **Parallel Group**: Wave 5 (first task)
  - **Blocks**: Tasks 24, 25
  - **Blocked By**: Tasks 18-20 (frontend must have login + tenant picker working)

  **References**:
  - `dashboard/frontend/e2e/_fixtures.ts:1-80` — Existing fixture patterns (SESSION_BODY, API stubs)
  - `dashboard/frontend/e2e/dashboard-shell.spec.ts:1-30` — Existing spec structure to follow
  - `dashboard/frontend/playwright.config.ts` — Playwright configuration (if exists)
  - `dashboard/frontend/src/components/LoginPage.tsx` — Selectors to use in helpers: `.login-form`, `input[name="email"]`, `input[name="password"]`, `button[type="submit"]`

  **Acceptance Criteria**:
  - [ ] `loginAs('admin@test.local', 'test-password-123')` successfully logs in and reaches dashboard
  - [ ] `bootstrapTestUser()` creates a test user (or skips if exists)
  - [ ] Existing non-auth E2E specs still work (backward compatible)
  - [ ] `npx playwright test --project=chromium dashboard-shell.spec.ts` → still passes (if it passed before)

  **QA Scenarios (MANDATORY)**:

  ```
  Scenario: Login helper works end-to-end
    Tool: Playwright (via Bash)
    Preconditions: Dashboard running, admin bootstrapped
    Steps:
      1. Write a minimal spec using loginAs() helper
      2. npx playwright test --project=chromium --grep "auth fixture smoke" --timeout=30000
    Expected Result: Test passes — login page → dashboard transition
    Evidence: .omo/evidence/task-23-login-helper-works.txt
  ```

  **Commit**: YES
  - Message: `test(e2e): add Playwright auth fixtures — loginAs, bootstrapTestUser helpers`
  - Files: `dashboard/frontend/e2e/_fixtures.ts`, `dashboard/frontend/playwright.config.ts`

- [x] 24. Login + tenant switch E2E tests

  **What to do**:
  - Create `dashboard/frontend/e2e/auth-login.spec.ts`:
    - `test('login with valid credentials shows tenant picker')` — fill form, submit, assert tenant cards visible
    - `test('login with invalid credentials shows error')` — wrong password, assert error message, assert still on login page
    - `test('login with nonexistent email shows same error')` — verify no user enumeration
    - `test('logout returns to login page')` — login → click logout → assert login page
    - `test('session persists across page reload')` — login → reload → still authenticated
  - Create `dashboard/frontend/e2e/auth-tenant-switch.spec.ts`:
    - `test('tenant picker shows all user tenants')` — login, assert correct number of cards
    - `test('selecting tenant enters workspace')` — click card, assert sidebar visible
    - `test('switching tenants via dropdown updates context')` — switch, assert tenant name updated
    - `test('user with no tenants sees empty state')` — tenantless user, assert helpful message

  **Must NOT do**:
  - Do NOT use `page.waitForTimeout()` for arbitrary delays (use `waitForSelector` or `waitForResponse`)
  - Do NOT test at the API level in E2E specs (test UI behavior only)

  **Recommended Agent Profile**:
  - **Category**: `unspecified-high`
    - Reason: 9 Playwright test cases with UI assertions
  - **Skills**: [`playwright-cli`]
    - `playwright-cli`: For Playwright test writing patterns and selectors

  **Parallelization**:
  - **Can Run In Parallel**: YES (with Task 25)
  - **Parallel Group**: Wave 5 (depends on Task 23)
  - **Blocks**: None
  - **Blocked By**: Task 23 (fixtures)

  **References**:
  - `dashboard/frontend/e2e/dashboard-shell.spec.ts:1-50` — Existing spec structure
  - `dashboard/frontend/e2e/_fixtures.ts` — loginAs helper from Task 23
  - `dashboard/frontend/src/components/LoginPage.tsx` — Selectors
  - `dashboard/frontend/src/components/TenantPicker.tsx` — Selectors (.tenant-card, .tenant-picker)

  **Acceptance Criteria**:
  - [ ] `npx playwright test auth-login.spec.ts --project=chromium` → 5 tests PASS
  - [ ] `npx playwright test auth-tenant-switch.spec.ts --project=chromium` → 4 tests PASS
  - [ ] All tests run in under 60 seconds total

  **QA Scenarios (MANDATORY)**:

  ```
  Scenario: Full login → tenant switch → logout flow
    Tool: Playwright (via Bash)
    Preconditions: Dashboard running, admin + test tenant pre-created
    Steps:
      1. npx playwright test --project=chromium auth-login.spec.ts auth-tenant-switch.spec.ts --reporter=list
    Expected Result: 9/9 tests pass, no flaky failures
    Failure Indicators: Timeouts, selector not found, assertion failures
    Evidence: .omo/evidence/task-24-e2e-results.txt (test output)
  ```

  **Commit**: YES
  - Message: `test(e2e): add login/logout and tenant switch Playwright E2E tests`
  - Files: `dashboard/frontend/e2e/auth-login.spec.ts`, `dashboard/frontend/e2e/auth-tenant-switch.spec.ts`

- [x] 25. Cross-tenant isolation E2E tests

  **What to do**:
  - Create `dashboard/frontend/e2e/auth-isolation.spec.ts`:
    - `test('user cannot access data from non-member tenant')` — login as user in tenant-a, set X-Tenant-ID to tenant-b, API call returns 403, UI shows access denied
    - `test('admin cannot access tenant data')` — login as admin, attempt to view DB stats, assert 403 or error
    - `test('tenant switch only shows user tenants')` — login, assert tenant picker does NOT show tenants user is not a member of
    - `test('removed member loses tenant access')` — owner removes member, assert member's tenant picker no longer shows that tenant
    - `test('deleted tenant data is gone')` — owner deletes tenant, assert documents/chunks no longer accessible
    - `test('ingestion respects tenant isolation')` — ingest in tenant-a, assert document not visible when switched to tenant-b

  **Must NOT do**:
  - Do NOT test at the API level only — test through the UI (what the user actually sees)
  - Do NOT use `page.evaluate()` to bypass UI (test real user behavior)

  **Recommended Agent Profile**:
  - **Category**: `unspecified-high`
    - Reason: 6 complex Playwright tests covering cross-tenant isolation scenarios
  - **Skills**: [`playwright-cli`]
    - `playwright-cli`: For Playwright test patterns and complex multi-step scenarios

  **Parallelization**:
  - **Can Run In Parallel**: YES (with Task 24)
  - **Parallel Group**: Wave 5 (depends on Task 23)
  - **Blocks**: None
  - **Blocked By**: Task 23 (fixtures)

  **References**:
  - `dashboard/frontend/e2e/_fixtures.ts` — loginAs, createTestTenant, cleanupTestData helpers
  - `dashboard/frontend/src/components/DatabaseBrowser.tsx` — Selectors for DB stats page
  - `dashboard/frontend/src/components/TenantPicker.tsx` — Selectors for tenant cards

  **Acceptance Criteria**:
  - [ ] `npx playwright test auth-isolation.spec.ts --project=chromium` → 6 tests PASS
  - [ ] Cross-tenant data access: UI shows error/403, no data leaked
  - [ ] Removed member: tenant disappears from picker
  - [ ] Deleted tenant: data no longer retrievable

  **QA Scenarios (MANDATORY)**:

  ```
  Scenario: Cross-tenant isolation verified end-to-end
    Tool: Playwright (via Bash)
    Preconditions: Two tenants, user in tenant-a only, documents in both tenants
    Steps:
      1. npx playwright test --project=chromium auth-isolation.spec.ts --reporter=list
    Expected Result: 6/6 tests pass
    Evidence: .omo/evidence/task-25-isolation-results.txt

  Scenario: Quick manual check — curl cross-tenant
    Tool: Bash (curl)
    Preconditions: User1 in tenant-a, User2 in tenant-b
    Steps:
      1. Login as User1, get cookie
      2. curl -sk -b /tmp/user1_cookies.txt -H "X-Tenant-ID: tenant-b" \
         https://localhost:8009/api/database/stats -w "\n%{http_code}"
    Expected Result: 403 FORBIDDEN (User1 is not a member of tenant-b)
    Evidence: .omo/evidence/task-25-curl-cross-tenant.txt
  ```

  **Commit**: YES
  - Message: `test(e2e): add cross-tenant isolation Playwright E2E tests`
  - Files: `dashboard/frontend/e2e/auth-isolation.spec.ts`

---

## Final Verification Wave (MANDATORY — after ALL implementation tasks)

> 4 review agents run in PARALLEL. ALL must APPROVE. Present consolidated results to user and get explicit "okay" before completing.

- [x] F1. **Plan Compliance Audit** — `oracle`
  Read the plan end-to-end. For each "Must Have": verify implementation exists (read file, curl endpoint, run command). For each "Must NOT Have": search codebase for forbidden patterns — reject with file:line if found. Check evidence files exist in .omo/evidence/. Compare deliverables against plan.
  Output: `Must Have [N/N] | Must NOT Have [N/N] | Tasks [N/N] | VERDICT: APPROVE/REJECT`

- [x] F2. **Code Quality Review** — `unspecified-high`
  Run `uv run ruff check src/` + `uv run ruff format --check src/` + `uv run mypy src/` + `uv run pytest`. Review all changed files for: `as any`/`@ts-ignore`, empty catches, console.log in prod, commented-out code, unused imports. Check AI slop: excessive comments, over-abstraction, generic names.
  Output: `Build [PASS/FAIL] | Lint [PASS/FAIL] | Tests [N pass/N fail] | Files [N clean/N issues] | VERDICT`

- [x] F3. **Real Manual QA** — `unspecified-high` (+ `playwright` skill)
  Start from clean state. Execute EVERY QA scenario from EVERY task — follow exact steps, capture evidence. Test cross-task integration (login → tenant switch → ingest → retrieve). Test edge cases: empty state, invalid input, rapid actions, cross-tenant access denied. Save to `.omo/evidence/final-qa/`.
  Output: `Scenarios [N/N pass] | Integration [N/N] | Edge Cases [N tested] | VERDICT`

- [x] F4. **Scope Fidelity Check** — `deep`
  For each task: read "What to do", read actual diff (git log/diff). Verify 1:1 — everything in spec was built (no missing), nothing beyond spec was built (no creep). Check "Must NOT do" compliance. Detect cross-task contamination: Task N touching Task M's files. Flag unaccounted changes.
  Output: `Tasks [N/N compliant] | Contamination [CLEAN/N issues] | Unaccounted [CLEAN/N files] | VERDICT`

---

## Commit Strategy

- **Wave 1** (1-6): Dependencies, schema, types, hashing, bootstrap, middleware — individual commits grouped by task
- **Wave 2** (7-13): Services + routes — individual commits with pre-commit `uv run pytest tests/test_auth.py`
- **Wave 3** (14-17): Wire middleware + gap fixes — individual commits with pre-commit `uv run pytest`
- **Wave 4** (18-22): Frontend — grouped commit: `feat(dashboard): add auth UI, tenant picker, admin page`
- **Wave 5** (23-25): E2E tests — grouped commit: `test(e2e): add auth and cross-tenant isolation tests`
- **Final**: Post-F4 cleanup commit

---

## Success Criteria

### Verification Commands
```bash
# Schema integrity
grep -q "CREATE TABLE.*rag_users" database/schema.sql && echo "PASS: rag_users" || echo "FAIL: rag_users"
grep -q "CREATE TABLE.*rag_user_tenant_memberships" database/schema.sql && echo "PASS: memberships" || echo "FAIL: memberships"
grep -q "CREATE TABLE.*rag_tenants" database/schema.sql && echo "PASS: rag_tenants" || echo "FAIL: rag_tenants"
grep -q "CREATE TABLE.*rag_session_state" database/schema.sql && echo "PASS: session_state" || echo "FAIL: session_state"
grep -A 15 "CREATE TABLE.*rag_entity_mentions" database/schema.sql | grep -q "tenant_id" && echo "PASS: entity_mentions tenant_id" || echo "FAIL: entity_mentions tenant_id"

# Auth wall
curl -sk -o /dev/null -w "%{http_code}" https://localhost:8009/api/config  # Expected: 401

# Bootstrap
uv run thr admin bootstrap --email admin@test.local --password test-pass-123  # Expected: exit 0

# Login flow
SESSION=$(curl -sk -X POST https://localhost:8009/api/auth/login \
  -H "Content-Type: application/json" \
  -d '{"email":"admin@test.local","password":"test-pass-123"}' \
  | python3 -c "import sys,json; print(json.load(sys.stdin)['session_id'])")
[ -n "$SESSION" ] && echo "PASS: login" || echo "FAIL: login"

# Authenticated access
curl -sk -o /dev/null -w "%{http_code}" https://localhost:8009/api/config \
  -H "Cookie: thr_session_id=$SESSION"  # Expected: 200

# Cross-tenant denial
curl -sk -o /dev/null -w "%{http_code}" https://localhost:8009/api/database/stats \
  -H "Cookie: thr_session_id=$SESSION" \
  -H "X-Tenant-ID: other-tenant"  # Expected: 403

# Admin data denial
curl -sk -o /dev/null -w "%{http_code}" https://localhost:8009/api/database/stats \
  -H "Cookie: thr_session_id=$ADMIN_SESSION"  # Expected: 403

# No hardcoded "default" in ingestion path
! grep -c 'tenant_id="default"' dashboard/backend/main.py  # Expected: 0 (or near-zero, documented exceptions only)

# All existing tests pass
uv run pytest tests/ -q  # Expected: all pass, no modifications needed
```

### Final Checklist
- [ ] All "Must Have" present
- [ ] All "Must NOT Have" absent
- [ ] All tests pass (existing + new auth tests + Playwright E2E)
- [ ] `curl` auth wall verified (401/200/403 as specified)
- [ ] `thr admin bootstrap` works and is idempotent
- [ ] Cross-tenant isolation enforced at API layer
- [ ] Admin users blocked from tenant data access
