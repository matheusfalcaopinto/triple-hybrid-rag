# Learnings - Multi-Tenant + Multi-User Account Restructure

## 2026-06-10 — Auth core type definitions created

- Created `src/triple_hybrid_rag/auth/` package with `__init__.py` and `models.py`.
- Dataclasses (`User`, `TenantMembership`, `AuthSession`) follow the same patterns as `types.py` and `tenant.py` — `@dataclass`, `from __future__ import annotations`, `field(default_factory=...)` for mutable defaults.
- Pydantic models (`LoginRequest`, `LoginResponse`, `UserPublic`, `TenantSummary`) handle API request/response validation.
- `LoginResponse.model_rebuild()` is required because it references `UserPublic` and `TenantSummary` under `from __future__ import annotations` (all annotations are strings).
- Validation: `LoginRequest(email='a@b.com')` raises `pydantic.ValidationError` because `password` is required (no default).
- Separate `auth/` package keeps concerns isolated — no imports from dashboard or ORM modules.
- LSP reports benign `reportMissingTypeStubs` for the new module (expected for fresh files without .pyi stubs).

## Wave 1 — Task: Add bcrypt and PyJWT

- Added `bcrypt>=4.0.0` and `PyJWT>=2.0.0` to `pyproject.toml` under a new `# Authentication` section header (alongside existing `cryptography>=48.0.0`).
- `uv sync` resolved 114 packages, installed `bcrypt==5.0.0` and `PyJWT==2.13.0`.
- Verified:
  - `import bcrypt; import jwt; print('OK')` → OK
  - `bcrypt.hashpw(b'test', bcrypt.gensalt())[:7]` → `b'$2b$12$'` (correct bcrypt prefix)
  - `jwt.encode({'sub':'test'}, 'secret', algorithm='HS256')[:2]` → `b'ey'` (HS256 encoding works)
- No additional deps added (no passlib, python-jose, authlib, argon2, scrypt).
- `uv.lock` auto-updated (manual edit not needed).
- Commit: `build(deps): add bcrypt and PyJWT for auth system`

## 2026-06-10: Added auth tables to schema.sql

### Tables added to `database/schema.sql`:
- `rag_users` — user auth with email/password, FK target for created_by_user_id
- `rag_tenants` — tenant orgs, PK is TEXT id (not UUID), references rag_users via created_by_user_id
- `rag_user_tenant_memberships` — many-to-many with role CHECK ('owner', 'member'), ON DELETE CASCADE both sides
- `rag_session_state` — session with composite PK (session_id, tenant_id), nullable FK to rag_users

### Modified:
- `rag_entity_mentions` — added `tenant_id TEXT NOT NULL DEFAULT 'default'` column

### Key decisions:
- Used `gen_random_uuid()` for new tables (existing tables use `uuid_generate_v4()`) since uuid-ossp is deprecated
- Used `UNIQUE(email)` as a table-level constraint (not inline) to match grep acceptance pattern
- Used `UNIQUE(id, display_name)` on rag_tenants (id acts as tenant_id conceptually)
- Reused existing `update_updated_at_column()` trigger function; added triggers for rag_users and rag_tenants
- Created partial index `idx_rag_tenants_active WHERE is_active` and `idx_rag_session_expires WHERE expires_at IS NOT NULL`
- Added member-index style indexes for memberships and session state
