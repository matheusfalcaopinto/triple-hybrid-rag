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

## 2026-06-10 — bcrypt password hashing module (TDD)

- Created `hashing.py` with `hash_password()`, `verify_password()`, `validate_password_strength()`, and `create_test_password()`.
- `hash_password` uses `bcrypt.hashpw(password.encode(), bcrypt.gensalt(rounds=12)).decode()` to return a str.
- `verify_password` uses `bcrypt.checkpw(password.encode(), hashed.encode())` — both sides encoded.
- `validate_password_strength` returns `list[str]` — empty list = valid. Checks: non-empty, length >= 8.
- `PASSWORD_MIN_LENGTH = 8` constant exported from the module.
- `create_test_password()` returns `"test-password-123"` for test fixtures.
- TDD followed: tests written first (RED → ModuleNotFoundError confirmed), then implementation (GREEN — 6/6 pass).
- Tests: roundtrip, salt uniqueness, wrong password rejection, short password, empty password, output format (`$2b$12$` prefix).

## 2026-06-10 — `thr admin bootstrap` CLI subcommand

- Added `admin` → `bootstrap` nested subcommand to `cli.py`.
- Uses nested subparsers: `admin_parser.add_subparsers(dest="admin_command")` with `bootstrap` as sub-subcommand.
- `--email` required CLI flag; `--password` optional — uses `getpass.getpass()` prompt if omitted.
- Lazy imports (`import asyncpg` and `from triple_hybrid_rag.auth.hashing import ...`) inside the async function body to avoid breaking other CLI commands if hashing module or asyncpg is unavailable.
- `asyncio.run(_run_admin_bootstrap(args))` wrapper since argparse dispatch is synchronous.
- All inserts use `ON CONFLICT DO NOTHING` for idempotency.
- Password weakness from `validate_password_strength()` is printed as a warning to stderr but does not block bootstrap.
- Table names used: `rag_users`, `rag_tenants`, `rag_user_tenant_memberships` (from Task 2 schema).

## 2026-06-10 — Auth routes with TDD on dashboard backend

- Created `dashboard/backend/tests/test_auth_routes.py` with 6 tests (TDD — RED first).
- Added 3 auth endpoints to `dashboard/backend/main.py`:
  - `POST /api/auth/login` — validates credentials with `verify_password()`, creates session via direct `asyncpg` INSERT into `rag_session_state`, queries `rag_user_tenant_memberships` → `rag_tenants` for tenant list, sets `thr_session_id` cookie (httponly, samesite=lax, path=/api).
  - `POST /api/auth/logout` — `Depends(get_current_user)`, DELETEs session from DB, clears cookie.
  - `GET /api/auth/me` — `Depends(get_current_user)`, returns `UserWithTenants` (user profile + tenant list).
- Added `UserWithTenants` Pydantic model to `src/triple_hybrid_rag/auth/models.py` for the `/me` response.
- Key decisions:
  - Session ID server-generated via `uuid.uuid4().hex` (32-char hex).
  - Same error message "Invalid email or password" for wrong password AND nonexistent email (no user enumeration).
  - All DB access uses direct `asyncpg.connect()` — no service layer or pool (same pattern as `auth_middleware.py`). Pool + dependency injection deferred to Wave 3.
  - Cookie: httponly=True, samesite='lax', path='/api', max_age=DEFAULT_SESSION_TTL_SECONDS (24h).
  - `timedelta` added to `from datetime import` in main.py.
  - Imported `verify_password` from `triple_hybrid_rag.auth.hashing`, `LoginRequest`/`LoginResponse`/`UserPublic`/`TenantSummary`/`UserWithTenants`/`AuthSession` from `triple_hybrid_rag.auth.models`.
- Tests use `importlib.util.spec_from_file_location` to dynamically load `main.py`, mock `asyncpg.connect()` with `AsyncMock` connection returning pre-configured rows, and `fastapi.testclient.TestClient`.
- All 6 tests pass GREEN.

## 2026-06-10 — Auth middleware for FastAPI dashboard

- Created `dashboard/backend/auth_middleware.py` with 5 FastAPI dependency functions.
- All DB access via `asyncpg.connect()` directly (no pool, no service layer — Wave 2 upgrade path).
- `get_current_user`: cookie `thr_session_id` → `rag_session_state` query → `rag_users` lookup → password-change expiry check → returns `AuthSession`.
- `require_admin`: checks `user.is_admin`, raises 403.
- `verify_tenant_access`: reads `X-Tenant-ID` header, queries `rag_user_tenant_memberships`, stores role in `user.roles` for downstream guards.
- `verify_tenant_owner`: after `verify_tenant_access`, checks `"owner" in user.roles`.
- `deny_tenant_access`: admin guard — rejects if `X-Tenant-ID` header present (admins shouldn't operate in tenant context).
- DB connection failures return 503 (not 500). Session IDs and user emails redacted in logs (`[REDACTED]`).
- `AuthSession` is a mutable dataclass — `verify_tenant_access` mutates `tenant_id` and `roles` in place.
- No imports from `dashboard/backend/main.py` (avoids circular imports).
- Created `dashboard/backend/tests/auth_bypass.py` with `install_test_auth_override()` — patches `get_current_user` via FastAPI `dependency_overrides` in test mode (`RAG_TEST_MODE=true`).

## 2026-06-10 — UserService with TDD (Task 5)

- Created `src/triple_hybrid_rag/auth/user_service.py` with full CRUD via asyncpg.Pool.
- Created `tests/test_user_service.py` with 17 tests across 9 test classes.
- TDD cycle: RED (ModuleNotFoundError) → GREEN (17/17 pass) → REFACTOR (ruff clean).
- Follows same `_row_to_x()` pattern as TenantService, converting asyncpg.Record → dataclass.
- Key design decisions:
  - `demote_from_admin`: checks `count_admins()` first (guard against last-admin removal), then does `UPDATE WHERE id=$1 AND is_admin=TRUE RETURNING ...` — single query avoids separate fetch-then-update.
  - `create_user`: catches `asyncpg.UniqueViolationError` and converts to `ValueError("already exists")`.
  - `change_password`: validates password strength before hashing, updates both `password_hash` and `password_changed_at` in one query.
  - `delete_user`: memberships cascade via FK `ON DELETE CASCADE` (no manual cleanup needed).
  - `count_admins`: uses `fetchval` returning `int` for efficiency.
- Mock pattern: `_make_pool()` with `AsyncMock(return_value=None)` for `fetchrow` so unmocked calls default to "not found".
- `_make_record()` creates fake `MagicMock` with `__getitem__` dict access to simulate asyncpg.Record.
- `str(row["id"])` in `_row_to_user()` handles both real UUID objects and string mock values.
- `from __future__ import annotations` + module-level `logging.getLogger(__name__)`.
- No imports from dashboard, no SQLAlchemy ORM, no password/email logging.

## 2026-06-10 — MembershipService with TDD (Task 11)

- Created `src/triple_hybrid_rag/auth/membership_service.py` with 7 public methods + 3 private auth helpers.
- Created `tests/test_membership_service.py` with 19 tests across 5 test classes.
- TDD cycle: RED (ModuleNotFoundError) → GREEN (19/19 pass).
- Uses UserService for email→user_id resolution and user lookup in `list_members`.
- Constructor accepts optional `user_service: UserService | None` for test injection.
- Key design decisions:
  - `add_member`: checks added_by is owner → resolves email → INSERT ON CONFLICT DO NOTHING → returns existing on conflict.
  - `remove_member`: checks removed_by is owner OR self-removal → guards last-owner removal → DELETE.
  - `list_members`: checks requestor is member → fetches memberships → resolves each user via UserService.
  - `_require_owner`, `_require_member`, `_require_owner_or_self` — reusable private auth methods.
  - Role type: `Literal["owner", "member"]` from TenantMembership model.
- Mock pattern follows test_tenant.py: `_make_pool()` with `AsyncMock`, `_make_membership_record()` with `__getitem__` dict access.
- `UserService` mock injected via constructor to avoid needing a real pool.
- Error messages use `not a member` / `Only owners can` patterns for easy `match=` in tests.
- ruff clean, mypy clean (0 new errors; 57 pre-existing in other files).
- 8 of the 19 tests correspond to the task-specified test names; 11 additional cover
   edge cases (non-member add, user not found, remove nonexistent, query helpers).

## 2026-06-10 — TenantService upgrade (Task 4)

- Updated `src/triple_hybrid_rag/tenant.py` and `tests/test_tenant.py`.
- 45 tests pass (30 pre-existing + 15 new), ruff clean, formatting compliant.
- Key design decisions:
  - `create_tenant(tenant_id, display_name, created_by_user_id, config=None)` — new signature adds `created_by_user_id` and renames `config_overrides`→`config`; auto-inserts owner membership via `ON CONFLICT DO NOTHING`.
  - `delete_tenant(tenant_id, requesting_user_id)` — new `requesting_user_id` param; verifies ownership via `SELECT role FROM rag_user_tenant_memberships` before delete; raises `PermissionError` if not owner; cascade handled by FK.
  - `list_tenants_for_user(user_id)` — JOIN `rag_tenants`+`rag_user_tenant_memberships`, returns `list[tuple[Tenant, str]]`.
  - `validate_tenant_id_format(tenant_id)` — standalone module-level function; regex `^[a-z0-9][a-z0-9-]*[a-z0-9]$`, 3-63 chars; `isinstance(str, ...)` guard (not a classmethod — imported at module level in tests to avoid `self` binding).
  - `_ensure_table()` — not present in current code (remnant from earlier design); no action needed.
- New tests (6 task-specified + extras):
  - `test_create_tenant_auto_adds_owner_membership` — verifies execute called with membership INSERT.
  - `test_create_duplicate_tenant_id_raises` — mocks `asyncpg.UniqueViolationError`.
  - `test_delete_tenant_cascades` — verifies membership check + delete flow.
  - `test_list_tenants_for_user` — verifies JOIN query and (tenant, role) tuple return.
  - `test_validate_tenant_id_format` — parametrized: 6 valid + 8 invalid cases + non-string guard.
  - `test_non_owner_cannot_delete` — raises `PermissionError` for member role.
  - `test_non_member_cannot_delete` — raises `PermissionError` for absent membership.
- Existing tests updated: `create_tenant` calls now pass `created_by_user_id`; `delete_tenant` calls pass `requesting_user_id`; `TestDeleteTenant._membership_record()` helper added.
- No new mypy errors; 63 pre-existing across other files; LSP warnings are pre-existing `reportMissingTypeStubs`/`reportAny` from asyncpg.
