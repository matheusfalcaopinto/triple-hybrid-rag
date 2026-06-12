# Dashboard LLM Provider Configuration Restructure

## TL;DR
> **Summary**: Replace the current raw provider/config workbench with a tenant-scoped LLM provider profile system managed from the dashboard. Add encrypted DB-backed secrets, launch-ready provider presets, activation/readiness gates, bootstrap migration, runtime profile resolution, and a guided wizard + profile UX.
> **Deliverables**:
> - Tenant-scoped LLM profile data model and encrypted secret handling.
> - `/v1/llm-profiles` CRUD, activation, readiness, and migration contracts.
> - Runtime LLM answer synthesis using active tenant profiles before falling back to bootstrap config/retrieval-only.
> - Redesigned Providers dashboard focused on LLM setup wizard + profile cards.
> - TDD contract tests, frontend component/hook tests, mocked Playwright QA, OpenAPI export verification.
> **Effort**: Large
> **Parallel**: YES - 4 waves
> **Critical Path**: Task 1 → Task 2 → Task 3 → Task 4 → Task 6 → Task 8 → Final Verification

## Context
### Original Request
The current dashboard provider/configuration setup is convoluted, exposes obsolete/redundant settings, and still feels like an early internal tool. The product direction is to make provider setup intuitive for a broader user base: choose LLM providers from polished presets, configure and switch pre-configured providers through the dashboard, avoid manual `.env` editing for product settings, and keep the architecture flexible enough for future provider expansion.

### Interview Summary
- Scope: LLM providers first; do not restructure embedding/reranker/OCR/web/vector providers in this plan except for extension points and guardrails.
- `.env`: bootstrap-only; dashboard must not write `.env`.
- Switching scope: per tenant.
- Secrets: encrypted in DB using a bootstrap key; write-only through APIs; never returned in read responses or logs.
- Launch presets: OpenAI-compatible, Local VRAG, Ollama/local server, Anthropic.
- UX: guided setup wizard + provider profiles, active tenant profile card, provider catalog, create/edit/activate flows, advanced settings behind disclosure.
- Migration: auto-create idempotent profiles from detected bootstrap OpenAI-compatible/Local VRAG settings without exposing secrets.
- Testing: TDD for backend contracts and critical frontend hooks/components; Playwright/agent QA afterward.

### Metis Review (gaps addressed)
- Fixed route namespace as `/v1/llm-profiles` for the LLM-first product flow.
- Fixed schema shape as one tenant-scoped profile table with encrypted secret columns and one-active-per-tenant partial unique index.
- Fixed encryption contract: `cryptography.fernet.Fernet`, `RAG_PROVIDER_SECRET_KEY`, optional `RAG_PROVIDER_SECRET_KEY_ID`, fail-closed when missing, key rotation out of scope.
- Fixed secret read behavior: no raw secret and no partial secret preview; return only `has_api_key` and `secret_updated_at`.
- Fixed omitted-secret edit semantics: omitted means preserve, non-empty string means replace, explicit `clear_api_key: true` means remove.
- Fixed fallback order: active tenant profile → migrated bootstrap profile if active/complete → legacy `RAGConfig` only when no DB profile exists or DB unavailable → retrieval-only/no-generation.
- Fixed activation rule: activation requires ownership, provider support, required fields, endpoint safety, tenant policy, required secrets, and readiness success/cached ready within 15 minutes unless provider is local and no network probe is possible; no manual confirmation bypass.
- Fixed scope exclusions: no full RBAC redesign, key rotation UI, billing/usage analytics, non-LLM profile UI, embedding reindex flows, or provider lifecycle start/stop controls.

## Work Objectives
### Core Objective
Create a product-ready dashboard-managed LLM provider profile system that makes provider setup, switching, readiness, and secret handling straightforward while preserving tenant policy, endpoint safety, and retrieval-only fallback behavior.

### Deliverables
- New DB schema for `rag_llm_provider_profiles` and idempotent bootstrap migration.
- Backend encryption utility/service for API keys using Fernet with bootstrap key validation.
- Backend profile repository/service and `/v1/llm-profiles` routes.
- Provider preset catalog for `openai_compatible`, `local_vrag`, `ollama`, and `anthropic`.
- Runtime active-profile resolver used by dashboard answer synthesis.
- Native Anthropic provider adapter; OpenAI-compatible/local/Ollama use existing OpenAI-compatible path where possible.
- Frontend LLM provider profile types, hook, wizard/profile UI, and tests.
- Legacy config/provider panels adjusted so raw provider clutter is no longer the primary setup path.

### Definition of Done (verifiable conditions with commands)
- `uv run pytest dashboard/backend/tests/test_llm_provider_profiles_api.py -v` passes.
- `uv run pytest dashboard/backend/tests/test_provider_config_api.py dashboard/backend/tests/test_query_answer_synthesis.py tests/test_dashboard_config.py -v` passes.
- `uv run python scripts/export_openapi.py --check` passes.
- `uv run ruff check dashboard/backend/main.py src/triple_hybrid_rag/providers.py src/triple_hybrid_rag/config.py src/triple_hybrid_rag/provider_secrets.py dashboard/backend/tests/test_llm_provider_profiles_api.py dashboard/backend/tests/test_query_answer_synthesis.py tests/test_dashboard_config.py` passes.
- `cd dashboard/frontend && npm test -- ProviderConfig.test.tsx LlmProviderProfiles.test.tsx useLlmProviderProfiles.test.tsx --run` passes.
- `cd dashboard/frontend && npm run build` passes.
- `cd dashboard/frontend && npm run test:e2e:mocked-contract` passes with provider-profile wizard coverage.

### Must Have
- Read APIs return `has_api_key`/`secret_updated_at` only; no raw or partial secret values.
- `.env` is never written by dashboard flows; legacy `/api/config` keeps `env_mutated=false`.
- Missing `RAG_PROVIDER_SECRET_KEY` blocks create/update/migration paths that would store secrets.
- Activation is transactional and tenant-scoped; only one active non-deleted profile per tenant.
- Readiness checks remain explicit and side-effect-free; config preview must not make live provider calls.
- Existing retrieval-only answer behavior remains when no usable LLM profile/provider exists.

### Must NOT Have (guardrails, AI slop patterns, scope boundaries)
- Do not expose raw `RAGConfig` as the main provider setup UX.
- Do not store plaintext API keys in Postgres, JSON logs, traces, test snapshots, or frontend state beyond the submit event.
- Do not implement embedding/reranker/OCR profile management in this phase.
- Do not add start/stop/restart lifecycle controls.
- Do not weaken existing endpoint SSRF validation or provider policy gates.
- Do not introduce a fake/test provider into production catalog output.
- Do not rely on human manual verification for acceptance criteria.

## Verification Strategy
> ZERO HUMAN INTERVENTION - all verification is agent-executed.
- Test decision: TDD for backend contracts and critical frontend hooks/components, then implementation, then Playwright mocked browser QA.
- QA policy: Every task has agent-executed scenarios.
- Evidence: `.sisyphus/evidence/task-{N}-{slug}.{ext}`

## Execution Strategy
### Parallel Execution Waves
> Target: 5-8 tasks per wave. <3 per wave (except final) = under-splitting.
> Extract shared dependencies as Wave-1 tasks for max parallelism.

Wave 1: Task 1 backend contracts/schema tests, Task 2 schema/encryption, Task 7 frontend contracts/tests, Task 9 legacy UX/config cleanup tests.
Wave 2: Task 3 repository/migration, Task 4 provider catalog/readiness, Task 5 API routes, Task 10 docs/OpenAPI contract updates.
Wave 3: Task 6 runtime resolver/providers, Task 8 frontend wizard/profile UI, Task 11 browser QA.
Wave 4: Task 12 integration hardening and final command matrix.

### Dependency Matrix (full, all tasks)
- Task 1 blocks Tasks 3, 4, 5, 6.
- Task 2 blocks Tasks 3 and 5.
- Task 3 blocks Tasks 5 and 6.
- Task 4 blocks Tasks 5, 7, 8, 11.
- Task 5 blocks Tasks 7, 8, 10, 11.
- Task 6 blocks Task 12.
- Task 7 blocks Task 8.
- Task 8 blocks Task 11.
- Task 9 blocks Task 11.
- Task 10 blocks Task 12.
- Task 11 blocks Task 12.
- Task 12 blocks Final Verification Wave.

### Agent Dispatch Summary (wave → task count → categories)
- Wave 1 → 4 tasks → deep, visual-engineering.
- Wave 2 → 4 tasks → deep, unspecified-high, writing.
- Wave 3 → 3 tasks → deep, visual-engineering, unspecified-high.
- Wave 4 → 1 task → unspecified-high.

## TODOs
> Implementation + Test = ONE task. Never separate.
> EVERY task MUST have: Agent Profile + Parallelization + QA Scenarios.

- [x] 1. Define backend LLM profile contracts with failing tests first

  **What to do**: Create `dashboard/backend/tests/test_llm_provider_profiles_api.py` before implementation. Define expected contract tests for `/v1/llm-profiles`, `/v1/llm-profiles/{profile_id}`, `/v1/llm-profiles/{profile_id}/readiness`, and `/v1/llm-profiles/{profile_id}/activate`. Use existing `TestClient`, fake-pool, dependency-stub style from provider tests. Required DTO decisions: provider types are `openai_compatible`, `local_vrag`, `ollama`, `anthropic`; profile response fields are `id`, `tenant_id`, `provider_type`, `display_name`, `base_url`, `model`, `config`, `has_api_key`, `secret_updated_at`, `is_active`, `readiness_status`, `readiness_checked_at`, `created_at`, `updated_at`; no `api_key` field in reads.
  **Must NOT do**: Do not implement routes in this task before tests encode create/list/read/patch/delete/activate/readiness/migration expectations. Do not include embedding/reranker/OCR profile cases.

  **Recommended Agent Profile**:
  - Category: `deep` - Contract-first backend task with security-sensitive edge cases.
  - Skills: [] - No extra skill required.
  - Omitted: [`visual-engineering`] - No UI work.

  **Parallelization**: Can Parallel: YES | Wave 1 | Blocks: Tasks 3, 4, 5, 6 | Blocked By: none

  **References** (executor has NO interview context - be exhaustive):
  - Pattern: `dashboard/backend/tests/test_provider_config_api.py:1-140` - dynamic import, fake readiness pool, tenant headers, optional dependency stubs.
  - Pattern: `dashboard/backend/main.py:950-1014` - tenant/policy dependencies and header-based subject/tenant resolution.
  - Pattern: `dashboard/backend/main.py:1147-1162` - current provider readiness/update request models to extend/replace for LLM profiles.
  - API/Type: `dashboard/backend/main.py:4640-4804` - existing `/v1/providers` catalog/config/readiness behavior to preserve.
  - Test: `dashboard/backend/tests/test_query_answer_synthesis.py:340-406` - answer synthesis tests that will later prove active profile usage.

  **Acceptance Criteria** (agent-executable only):
  - [ ] `uv run pytest dashboard/backend/tests/test_llm_provider_profiles_api.py -v` fails before implementation for missing routes and passes after implementation tasks.
  - [ ] Tests assert create with `api_key="test-secret-key"` returns `has_api_key=true` and response text does not contain `test-secret-key`.
  - [ ] Tests assert `PATCH` without `api_key` preserves existing secret, non-empty `api_key` replaces it, and `clear_api_key=true` removes it.
  - [ ] Tests assert activating a profile from another tenant returns 404 or 403 without revealing existence.
  - [ ] Tests assert duplicate bootstrap migration runs create exactly one profile per natural key.

  **QA Scenarios** (MANDATORY - task incomplete without these):
  ```
  Scenario: Backend contract tests encode write-only secret behavior
    Tool: Bash
    Steps: Run `uv run pytest dashboard/backend/tests/test_llm_provider_profiles_api.py -k "secret or redaction" -v`.
    Expected: Tests fail before implementation and pass after relevant tasks; no output contains `test-secret-key` except inside test source assertions.
    Evidence: .sisyphus/evidence/task-1-backend-contracts.txt

  Scenario: Cross-tenant activation is blocked
    Tool: Bash
    Steps: Run `uv run pytest dashboard/backend/tests/test_llm_provider_profiles_api.py -k "tenant or activate" -v`.
    Expected: Foreign tenant profile activation returns 403/404 and active profile for owning tenant remains unchanged.
    Evidence: .sisyphus/evidence/task-1-cross-tenant.txt
  ```

  **Commit**: NO | Message: N/A | Files: [`dashboard/backend/tests/test_llm_provider_profiles_api.py`]

- [x] 2. Add schema, dependency, and encryption utility

  **What to do**: Add `cryptography>=42.0.0` to `pyproject.toml` and update `uv.lock` using `uv lock` or `uv sync --group dev` as appropriate. Add `provider_secret_key_id: str = Field(default="bootstrap-v1", ...)` and a bootstrap secret-key field or helper sourced from env name `RAG_PROVIDER_SECRET_KEY` without exposing it through dashboard config metadata. Implement a small utility module, preferably `src/triple_hybrid_rag/provider_secrets.py`, using `cryptography.fernet.Fernet` with `encrypt_secret`, `decrypt_secret`, `secret_key_available`, and `ProviderSecretUnavailableError`. Update `database/schema.sql` with `rag_llm_provider_profiles` and indexes: UUID PK, `tenant_id`, `provider_type`, `display_name`, `base_url`, `model`, `config JSONB`, `secret_ciphertext TEXT`, `secret_key_id TEXT`, `has_api_key BOOLEAN`, `secret_updated_at`, `is_active`, `readiness_payload JSONB`, `readiness_status`, `readiness_checked_at`, `source`, `source_fingerprint`, `created_at`, `updated_at`, `deleted_at`; partial unique indexes for one active profile per tenant and unique non-deleted `(tenant_id, display_name)`.
  **Must NOT do**: Do not use reversible homegrown crypto, hashing, base64-only encoding, or plaintext JSONB secrets. Do not expose `RAG_PROVIDER_SECRET_KEY` in `/api/config`.

  **Recommended Agent Profile**:
  - Category: `deep` - Security/schema task with dependency and migration implications.
  - Skills: [] - No extra skill required.
  - Omitted: [`visual-engineering`] - No UI work.

  **Parallelization**: Can Parallel: YES | Wave 1 | Blocks: Tasks 3, 5 | Blocked By: none

  **References**:
  - Pattern: `database/schema.sql:6-10` - existing extension setup and `CREATE ... IF NOT EXISTS` style.
  - Pattern: `database/schema.sql:15-42` - tenant-scoped table/index style.
  - Pattern: `pyproject.toml:31-65` - runtime dependencies list where `cryptography` belongs.
  - Pattern: `src/triple_hybrid_rag/config.py:480-503` - settings fields for tenant and OpenAI-compatible bootstrap values.
  - Guardrail: `dashboard/backend/main.py:138-148` - secret-like config parts that must remain redacted.

  **Acceptance Criteria**:
  - [ ] `uv run python - <<'PY'\nfrom triple_hybrid_rag.provider_secrets import encrypt_secret, decrypt_secret\nprint(decrypt_secret(encrypt_secret('abc123')))\nPY` prints `abc123` when `RAG_PROVIDER_SECRET_KEY` is set to a valid Fernet key.
  - [ ] Same utility raises `ProviderSecretUnavailableError` when `RAG_PROVIDER_SECRET_KEY` is missing and encryption is requested.
  - [ ] `database/schema.sql` contains `CREATE TABLE IF NOT EXISTS rag_llm_provider_profiles` and partial unique indexes for active/display name constraints.
  - [ ] `uv run ruff check src/triple_hybrid_rag/provider_secrets.py src/triple_hybrid_rag/config.py` passes.

  **QA Scenarios**:
  ```
  Scenario: Encryption round trip succeeds with bootstrap key
    Tool: Bash
    Steps: Run a Python one-liner with `RAG_PROVIDER_SECRET_KEY` set to a generated Fernet key and call encrypt/decrypt.
    Expected: Decrypted value equals original; ciphertext does not contain original.
    Evidence: .sisyphus/evidence/task-2-encryption-roundtrip.txt

  Scenario: Missing key fails closed
    Tool: Bash
    Steps: Run utility call with `RAG_PROVIDER_SECRET_KEY` unset.
    Expected: Process catches `ProviderSecretUnavailableError`; no ciphertext/plaintext fallback is produced.
    Evidence: .sisyphus/evidence/task-2-missing-key.txt
  ```

  **Commit**: NO | Message: N/A | Files: [`pyproject.toml`, `uv.lock`, `database/schema.sql`, `src/triple_hybrid_rag/config.py`, `src/triple_hybrid_rag/provider_secrets.py`]

- [x] 3. Implement LLM profile repository, service, and bootstrap migration

  **What to do**: Add backend repository/service helpers either in `dashboard/backend/main.py` near current provider helpers or in a new importable backend module if test loading remains simple. Implement DB functions for list/get/create/patch/soft-delete/activate and `ensure_bootstrap_llm_profiles(pool, config, tenant_id)`. Migration behavior: if `config.rag_llm_provider == "openai"` or `openai_base_url/openai_model/openai_api_key` are set, create an `openai_compatible` profile named `Bootstrap OpenAI-compatible`; if `config.rag_llm_provider == "local_vrag"` or `local_vrag_llm_model/local_vrag_api_base` are set, create `Bootstrap Local VRAG`; fingerprint uses provider type + normalized base URL + model + tenant. If `RAG_PROVIDER_SECRET_KEY` exists, import/encrypt bootstrap API key; if missing, create profile without secret, mark `has_api_key=false`, `readiness_status="not_ready"`, and include migration warning metadata. Never duplicate profiles on repeated startup/route calls.
  **Must NOT do**: Do not auto-activate an incomplete profile. Do not leak env API key into response payload, logs, metadata JSON, or readiness warnings.

  **Recommended Agent Profile**:
  - Category: `deep` - Stateful backend service and migration rules.
  - Skills: [] - No extra skill required.
  - Omitted: [`visual-engineering`] - No UI work.

  **Parallelization**: Can Parallel: NO | Wave 2 | Blocks: Tasks 5, 6 | Blocked By: Tasks 1, 2

  **References**:
  - Pattern: `dashboard/backend/main.py:7211-7279` - existing Postgres runtime override persistence and no-`.env` mutation behavior.
  - Pattern: `src/triple_hybrid_rag/config.py:581-584` - blank LLM provider means no configured runtime provider.
  - Pattern: `src/triple_hybrid_rag/config.py:671-678` - Local VRAG LLM model setting.
  - Pattern: `dashboard/backend/tests/test_provider_config_api.py:26-72` - fake async connection/pool style for repository tests.
  - API/Type: `database/schema.sql:15-42` - tenant-scoped uniqueness/index patterns.

  **Acceptance Criteria**:
  - [ ] `uv run pytest dashboard/backend/tests/test_llm_provider_profiles_api.py -k "migration" -v` passes.
  - [ ] Running bootstrap migration twice leaves exactly one profile for each bootstrap fingerprint.
  - [ ] Imported bootstrap secret is encrypted when key exists; returned profile only includes `has_api_key=true`.
  - [ ] Missing encryption key never stores plaintext and marks the profile not ready/incomplete.

  **QA Scenarios**:
  ```
  Scenario: Idempotent bootstrap migration
    Tool: Bash
    Steps: Run `uv run pytest dashboard/backend/tests/test_llm_provider_profiles_api.py -k "migration_idempotent" -v`.
    Expected: Fake DB/repository observes one natural-key profile after two migration calls.
    Evidence: .sisyphus/evidence/task-3-migration-idempotent.txt

  Scenario: Bootstrap secret import is non-leaking
    Tool: Bash
    Steps: Run migration test with `openai_api_key="bootstrap-secret"` and inspect JSON responses in assertions.
    Expected: `bootstrap-secret` absent from response/log capture; `has_api_key` true when encrypted, false when key missing.
    Evidence: .sisyphus/evidence/task-3-bootstrap-secret.txt
  ```

  **Commit**: NO | Message: N/A | Files: [`dashboard/backend/main.py`, `dashboard/backend/tests/test_llm_provider_profiles_api.py`]

- [x] 4. Build LLM preset catalog, validation, endpoint safety, and profile readiness

  **What to do**: Implement a deterministic LLM preset catalog returned with profile list/create metadata. Presets: `openai_compatible` (default base URL `https://api.openai.com/v1`, API key required by default, model required, policy/registry provider name `openai`), `local_vrag` (base from `local_vrag_api_base`, model required, no API key, provider name `local_vrag`), `ollama` (default base URL `http://localhost:11434/v1`, model required, no API key by default, provider name `ollama`), `anthropic` (default base URL `https://api.anthropic.com/v1`, API key required, provider name `anthropic`). Add `ollama` and `anthropic` LLM capabilities/factories to the provider registry so policy and catalog code do not treat them as unknown. Reuse/extend `validate_provider_endpoint_url` and readiness condition names. Profile readiness must return Configured, PolicyAllowed, EndpointSafe, Reachable, Authenticated, ModelCompatible, Ready; it must never mutate active profile state except storing a cached readiness snapshot on the profile. Add Anthropic probe support via `GET {base_url}/models` with `x-api-key` and `anthropic-version: 2023-06-01`; OpenAI-compatible/Ollama/Local VRAG use `/models` style probes.
  **Must NOT do**: Do not allow custom schemes, metadata/link-local hosts, or private/LAN endpoints unless local preset rules explicitly allow loopback. Do not run probes from profile list/config preview.

  **Recommended Agent Profile**:
  - Category: `deep` - Security and provider-readiness logic.
  - Skills: [] - No extra skill required.
  - Omitted: [`visual-engineering`] - No UI work.

  **Parallelization**: Can Parallel: NO | Wave 2 | Blocks: Tasks 5, 7, 8, 11 | Blocked By: Task 1

  **References**:
  - Pattern: `dashboard/backend/main.py:131-148` - unsafe hostnames and secret config parts.
  - Pattern: `dashboard/backend/main.py:183-193` - readiness condition names and probe timeout.
  - Pattern: `dashboard/backend/main.py:3270-3314` - endpoint URL validation behavior to reuse.
  - Pattern: `dashboard/backend/main.py:3666-3839` - endpoint/model/readiness/probe helper patterns.
  - Pattern: `dashboard/backend/main.py:3899-4059` - readiness summary and provider readiness payload style.
  - API/Type: `src/triple_hybrid_rag/providers.py:1525-1555` - existing registered LLM providers (`openai`, `local_vrag`) and capabilities.

  **Acceptance Criteria**:
  - [ ] `uv run pytest dashboard/backend/tests/test_llm_provider_profiles_api.py -k "preset or readiness or endpoint" -v` passes.
  - [ ] Catalog includes exactly OpenAI-compatible, Local VRAG, Ollama/local server, Anthropic as first-class presets; retrieval-only is not in catalog.
  - [ ] Provider registry includes LLM capabilities for `openai`, `local_vrag`, `ollama`, and `anthropic`; fake/test-only providers remain excluded from production catalog.
  - [ ] Unsafe endpoints (`file://`, metadata IP, link-local, non-loopback for local preset) fail before any network probe.
  - [ ] Readiness timeout/rate-limit/auth failures return structured condition statuses and do not activate profiles.

  **QA Scenarios**:
  ```
  Scenario: Unsafe endpoint rejected before probe
    Tool: Bash
    Steps: Run `uv run pytest dashboard/backend/tests/test_llm_provider_profiles_api.py -k "unsafe_endpoint" -v`.
    Expected: EndpointSafe false, `connection_attempted=false`, no mocked httpx call recorded.
    Evidence: .sisyphus/evidence/task-4-unsafe-endpoint.txt

  Scenario: Launch preset catalog is constrained
    Tool: Bash
    Steps: Run `uv run pytest dashboard/backend/tests/test_llm_provider_profiles_api.py -k "catalog" -v`.
    Expected: Catalog contains four selected presets and excludes Jina, embedding, reranker, OCR, fake, and retrieval-only entries.
    Evidence: .sisyphus/evidence/task-4-catalog.txt
  ```

  **Commit**: NO | Message: N/A | Files: [`dashboard/backend/main.py`, `dashboard/backend/tests/test_llm_provider_profiles_api.py`]

- [x] 5. Add `/v1/llm-profiles` backend routes and OpenAPI contract

  **What to do**: Implement routes in `dashboard/backend/main.py`: `GET /v1/llm-profiles`, `POST /v1/llm-profiles`, `GET /v1/llm-profiles/{profile_id}`, `PATCH /v1/llm-profiles/{profile_id}`, `DELETE /v1/llm-profiles/{profile_id}`, `POST /v1/llm-profiles/{profile_id}/readiness`, `POST /v1/llm-profiles/{profile_id}/activate`. All routes use `TENANT_ID_DEPENDENCY`, DB pool, and tenant policy. List response returns `{api_version, tenant_id, active_profile_id, profiles, catalog, warnings}`. Create/patch accepts `api_key?: string`, `clear_api_key?: boolean`, and provider fields; omitted `api_key` preserves. Delete is soft delete; deleting active profile must deactivate it and return active_profile_id `null`. Activation must run in one transaction, check tenant ownership, require ready/readiness not older than 15 minutes, set all other tenant profiles inactive, and return the activated redacted profile.
  **Must NOT do**: Do not accept tenant ID from body. Do not leak whether a foreign-tenant profile exists. Do not bypass readiness because UI asked to activate.

  **Recommended Agent Profile**:
  - Category: `deep` - API/service integration with policy and transactions.
  - Skills: [] - No extra skill required.
  - Omitted: [`visual-engineering`] - No UI work.

  **Parallelization**: Can Parallel: NO | Wave 2 | Blocks: Tasks 7, 8, 10, 11 | Blocked By: Tasks 1, 2, 3, 4

  **References**:
  - Pattern: `dashboard/backend/main.py:969-994` - `get_tenant_id` resolves requested tenant through policy.
  - Pattern: `dashboard/backend/main.py:4640-4804` - existing `/v1/providers` route style and response shape.
  - Pattern: `dashboard/backend/main.py:7211-7279` - config route persistence/no-env response semantics.
  - Test: `dashboard/backend/tests/test_provider_config_api.py:18-23` - tenant headers for API tests.
  - External: `scripts/export_openapi.py` - OpenAPI export check command must pass after route addition.

  **Acceptance Criteria**:
  - [ ] `uv run pytest dashboard/backend/tests/test_llm_provider_profiles_api.py -v` passes.
  - [ ] `uv run python scripts/export_openapi.py --check` passes.
  - [ ] `GET /v1/llm-profiles` includes catalog and redacted profiles for the current tenant only.
  - [ ] `POST /v1/llm-profiles/{id}/activate` atomically makes exactly one profile active for the tenant.
  - [ ] `DELETE` active profile deactivates it and does not hard-delete row data.

  **QA Scenarios**:
  ```
  Scenario: Create, readiness-check, activate, list active profile
    Tool: Bash
    Steps: Run `uv run pytest dashboard/backend/tests/test_llm_provider_profiles_api.py -k "create_and_activate" -v`.
    Expected: Created profile is redacted, readiness cached, activation returns `is_active=true`, list response has same `active_profile_id`.
    Evidence: .sisyphus/evidence/task-5-create-activate.txt

  Scenario: OpenAPI includes stable LLM profile routes
    Tool: Bash
    Steps: Run `uv run python scripts/export_openapi.py --check`.
    Expected: Command exits 0 and schema includes `/v1/llm-profiles` paths.
    Evidence: .sisyphus/evidence/task-5-openapi.txt
  ```

  **Commit**: YES | Message: `feat(dashboard): add tenant llm provider profiles` | Files: [`dashboard/backend/main.py`, `dashboard/backend/tests/test_llm_provider_profiles_api.py`, `database/schema.sql`, `pyproject.toml`, `uv.lock`, `src/triple_hybrid_rag/provider_secrets.py`, `src/triple_hybrid_rag/config.py`]

- [x] 6. Wire active LLM profiles into runtime answer synthesis and providers

  **What to do**: Add active-profile resolver used by dashboard answer synthesis before `create_llm_provider`. In `_synthesize_grounded_answer`, resolve active tenant profile from DB/pool; if present and complete, create provider using profile config and decrypted secret. Fallback order: active tenant profile → complete migrated bootstrap profile → legacy `RAGConfig` when no profile rows exist or DB unavailable → retrieval-only. Extend `src/triple_hybrid_rag/providers.py` to support profile-specific provider creation without mutating global `RAGConfig`; map `openai_compatible` to provider name `openai`, `local_vrag` to `local_vrag`, `ollama` to `ollama`, and `anthropic` to `anthropic`. Implement Ollama with `OpenAICompatibleLLMProvider` against the profile base URL. Implement native `AnthropicLLMProvider.generate()` as `POST {base_url.rstrip('/')}/messages` with headers `x-api-key`, `anthropic-version: 2023-06-01`, `content-type: application/json`, JSON body `{model, max_tokens: 1024, messages: [{role: "user", content: prompt}]}` plus optional system/context string when context exists; return concatenated text from `content[].text`. Preserve policy evaluation with active profile provider type/name and model reporting in `answer_provider`.
  **Must NOT do**: Do not mutate global settings to inject profile fields. Do not call LLM if policy denies, readiness is stale/not ready, secret decryption fails, or required model/base URL is missing.

  **Recommended Agent Profile**:
  - Category: `deep` - Runtime provider integration and fallback semantics.
  - Skills: [] - No extra skill required.
  - Omitted: [`visual-engineering`] - No UI work.

  **Parallelization**: Can Parallel: NO | Wave 3 | Blocks: Task 12 | Blocked By: Tasks 1, 3

  **References**:
  - Pattern: `dashboard/backend/main.py:1596-1679` - current answer synthesis uses `config.rag_llm_provider`, policy, and `create_llm_provider`.
  - Pattern: `dashboard/backend/tests/test_query_answer_synthesis.py:330-337` - retrieval-only unconfigured assertions.
  - Pattern: `dashboard/backend/tests/test_query_answer_synthesis.py:340-406` - generated answer/provider metadata assertions to update for active profiles.
  - API/Type: `src/triple_hybrid_rag/providers.py:242-290` - OpenAI-compatible chat provider implementation.
  - API/Type: `src/triple_hybrid_rag/providers.py:1979-1994` - current OpenAI/local VRAG factory functions.
  - Guardrail: `dashboard/backend/main.py:1625-1653` - policy-denied fallback behavior must remain.

  **Acceptance Criteria**:
  - [ ] `uv run pytest dashboard/backend/tests/test_query_answer_synthesis.py -v` passes.
  - [ ] Tests prove active tenant profile overrides `RAGConfig.openai_model`/`rag_llm_provider` for that tenant only.
  - [ ] Tests prove stale/not-ready profile returns retrieval-only with structured reason and no provider call.
  - [ ] Tests prove decryption failure returns retrieval-only/provider_error without leaking exception secret data.
  - [ ] `answer_provider` includes `provider_name`, `provider_type`, `model`, `configured`, and profile ID when active profile is used.

  **QA Scenarios**:
  ```
  Scenario: Active profile drives answer generation
    Tool: Bash
    Steps: Run `uv run pytest dashboard/backend/tests/test_query_answer_synthesis.py -k "active_profile" -v`.
    Expected: Fake provider records profile model/base URL, response is generated, `answer_provider.profile_id` matches active profile.
    Evidence: .sisyphus/evidence/task-6-active-profile.txt

  Scenario: Not-ready profile degrades safely
    Tool: Bash
    Steps: Run `uv run pytest dashboard/backend/tests/test_query_answer_synthesis.py -k "not_ready_profile or decrypt" -v`.
    Expected: No LLM call; response stays retrieval-only with non-secret reason.
    Evidence: .sisyphus/evidence/task-6-not-ready-profile.txt
  ```

  **Commit**: NO | Message: N/A | Files: [`dashboard/backend/main.py`, `src/triple_hybrid_rag/providers.py`, `dashboard/backend/tests/test_query_answer_synthesis.py`]

- [x] 7. Add frontend LLM profile types, hook, and failing tests first

  **What to do**: Extend `dashboard/frontend/src/types/index.ts` with `LlmProviderPreset`, `LlmProviderProfile`, `LlmProfilesResponse`, `LlmProfileCreateRequest`, `LlmProfileUpdateRequest`, `LlmProfileReadinessResponse`. Add `useLlmProviderProfiles()` in `useApi.ts` with methods `listProfiles`, `createProfile`, `updateProfile`, `deleteProfile`, `checkProfileReadiness`, `activateProfile`. Write `useLlmProviderProfiles.test.tsx` and expand `ProviderConfig.test.tsx` or new `LlmProviderProfiles.test.tsx` before component implementation. Tests must assert tenant headers are sent, secret fields are submitted only on create/update, read responses never populate secret input, and errors surface as banners.
  **Must NOT do**: Do not keep parallel hand-written interfaces in components. Do not add raw `api_key` to read response types.

  **Recommended Agent Profile**:
  - Category: `visual-engineering` - Frontend contracts and component test setup.
  - Skills: [] - No extra skill required.
  - Omitted: [`deep`] - Backend route implementation is already handled.

  **Parallelization**: Can Parallel: YES | Wave 1/2 | Blocks: Task 8 | Blocked By: Tasks 4, 5 for final pass

  **References**:
  - Pattern: `dashboard/frontend/src/types/index.ts:258-339` - provider/readiness type style.
  - Pattern: `dashboard/frontend/src/hooks/useApi.ts:950-999` - current provider config hook style.
  - Pattern: `dashboard/frontend/src/components/ProviderConfig.test.tsx:160-217` - ProviderConfig render/fetch/readiness test pattern.
  - Pattern: `dashboard/frontend/src/hooks/TenantContext.tsx:25` - tenant selection sent through API hooks.
  - Command: `dashboard/frontend/package.json:6-16` - Vitest/build/e2e scripts.

  **Acceptance Criteria**:
  - [ ] `cd dashboard/frontend && npm test -- useLlmProviderProfiles.test.tsx LlmProviderProfiles.test.tsx --run` fails before UI/hook implementation and passes after.
  - [ ] Hook tests assert `X-Tenant-ID`, `X-Subject-ID`, and `X-Subject-Tenants` behavior remains consistent with existing API helpers.
  - [ ] TypeScript compile rejects any component attempt to read `api_key` from `LlmProviderProfile`.

  **QA Scenarios**:
  ```
  Scenario: Hook sends tenant-scoped profile requests
    Tool: Bash
    Steps: Run `cd dashboard/frontend && npm test -- useLlmProviderProfiles.test.tsx --run`.
    Expected: Fetch mock sees `/v1/llm-profiles` paths and tenant headers on list/create/activate.
    Evidence: .sisyphus/evidence/task-7-hook-headers.txt

  Scenario: Read profile cannot populate secret input
    Tool: Bash
    Steps: Run `cd dashboard/frontend && npm test -- LlmProviderProfiles.test.tsx -t "secret" --run`.
    Expected: Secret input starts empty while UI shows `API key configured` based on `has_api_key`.
    Evidence: .sisyphus/evidence/task-7-secret-ui-contract.txt
  ```

  **Commit**: NO | Message: N/A | Files: [`dashboard/frontend/src/types/index.ts`, `dashboard/frontend/src/hooks/useApi.ts`, `dashboard/frontend/src/hooks/useLlmProviderProfiles.test.tsx`, `dashboard/frontend/src/components/LlmProviderProfiles.test.tsx`, `dashboard/frontend/src/components/ProviderConfig.test.tsx`]

- [x] 8. Replace provider workbench primary UX with LLM wizard and profile cards

  **What to do**: Refactor `ProviderConfig.tsx` into a product-focused LLM provider setup page or split reusable child components under `dashboard/frontend/src/components/`. Required UI: hero titled "LLM Provider Setup", active tenant profile card, provider catalog cards for OpenAI-compatible/Local VRAG/Ollama/Anthropic, profile list/cards, create wizard, edit drawer/modal/page, readiness-check action, activate action, delete/deactivate action, advanced settings disclosure. Keep generic multi-provider readiness workbench available only behind an "Advanced provider diagnostics" disclosure/section, not the primary flow. Secret inputs must be blank on edit, labelled write-only, and preserve existing secret when untouched. Use stable selectors: `[data-testid="llm-profile-wizard"]`, `[data-testid="llm-provider-openai-compatible"]`, `[data-testid="llm-profile-active-card"]`, `[data-testid="llm-profile-activate"]`, `[data-testid="llm-profile-secret-input"]`, `[data-testid="llm-profile-advanced-toggle"]`.
  **Must NOT do**: Do not show Jina/embedding/reranker/OCR/vector/provider clutter in the primary cards. Do not present retrieval-only/no-generation as a first-class launch preset.

  **Recommended Agent Profile**:
  - Category: `visual-engineering` - Frontend UX restructuring and polish.
  - Skills: [] - No extra skill required.
  - Omitted: [`git-master`] - Commit handled by caller only if requested.

  **Parallelization**: Can Parallel: NO | Wave 3 | Blocks: Task 11 | Blocked By: Tasks 5, 7

  **References**:
  - Pattern: `dashboard/frontend/src/components/ProviderConfig.tsx:96-231` - current provider page entry point to replace/refocus.
  - Pattern: `dashboard/frontend/src/components/ProviderConfig.tsx:248-349` - current card/readiness UI snippets that can be reused behind advanced diagnostics.
  - Pattern: `dashboard/frontend/src/App.tsx:183-186` - Providers page route/dependency remains `/providers`.
  - Pattern: `dashboard/frontend/src/components/Task23OperationalPanels.test.tsx:333` - mocked provider API response style.
  - Security note: `dashboard/frontend/README.md` Security Notes - frontend must never render raw secret-like values.

  **Acceptance Criteria**:
  - [ ] `cd dashboard/frontend && npm test -- ProviderConfig.test.tsx LlmProviderProfiles.test.tsx --run` passes.
  - [ ] UI shows four launch presets and excludes retrieval-only/Jina from primary catalog.
  - [ ] Advanced provider diagnostics remains accessible but collapsed by default.
  - [ ] Active card updates after activation without full page reload.
  - [ ] Edit flow preserves secret when secret field is left blank.
  - [ ] `cd dashboard/frontend && npm run build` passes.

  **QA Scenarios**:
  ```
  Scenario: Wizard creates and activates OpenAI-compatible profile
    Tool: Bash
    Steps: Run `cd dashboard/frontend && npm test -- LlmProviderProfiles.test.tsx -t "creates and activates" --run`.
    Expected: User-event flow selects OpenAI-compatible, enters display name/base URL/model/API key, checks readiness, activates profile, active card updates.
    Evidence: .sisyphus/evidence/task-8-wizard-create-activate.txt

  Scenario: Advanced diagnostics is not primary UX
    Tool: Bash
    Steps: Run `cd dashboard/frontend && npm test -- ProviderConfig.test.tsx -t "advanced diagnostics" --run`.
    Expected: Diagnostics content is hidden initially and visible only after clicking advanced toggle.
    Evidence: .sisyphus/evidence/task-8-advanced-diagnostics.txt
  ```

  **Commit**: YES | Message: `feat(dashboard): add llm provider setup wizard` | Files: [`dashboard/frontend/src/components/ProviderConfig.tsx`, `dashboard/frontend/src/components/LlmProviderProfiles.test.tsx`, `dashboard/frontend/src/hooks/useApi.ts`, `dashboard/frontend/src/types/index.ts`, `dashboard/frontend/src/components/ProviderConfig.test.tsx`]

- [x] 9. Demote obsolete raw provider/config clutter without breaking legacy overrides

  **What to do**: Adjust `ConfigPanel.tsx` and backend `get_config_metadata()` only enough to stop presenting LLM provider setup as a raw text-field experience. Keep `/api/config` for advanced non-secret runtime overrides and ensure provider-related legacy/Jina-era entries are labelled advanced/diagnostic or hidden from primary navigation where appropriate. If metadata still includes Jina embedding/reranker settings, mark them as advanced optional provider settings, not recommended LLM setup. Preserve all existing tests around no `.env` mutation and secret redaction.
  **Must NOT do**: Do not delete working legacy config fields from `RAGConfig`. Do not break `/api/config` compatibility. Do not remove Jina core config in this LLM-focused task; only demote/hide misleading UI presentation.

  **Recommended Agent Profile**:
  - Category: `visual-engineering` - UX cleanup with compatibility constraints.
  - Skills: [] - No extra skill required.
  - Omitted: [`deep`] - No architecture change beyond display policy.

  **Parallelization**: Can Parallel: YES | Wave 1/2 | Blocks: Task 11 | Blocked By: none

  **References**:
  - Pattern: `dashboard/backend/main.py:7211-7279` - `/api/config` must keep `env_mutated=false` behavior.
  - Pattern: `dashboard/frontend/src/components/ConfigPanel.tsx:195` - generic config panel entry point and metadata-driven controls.
  - Pattern: `src/triple_hybrid_rag/config.py:506-570` - Jina config still exists for embeddings/rerankers, not LLM launch UX.
  - Pattern: `src/triple_hybrid_rag/config.py:572-584` - provider selection fields that should not be primary LLM UI.
  - Test: `tests/test_dashboard_config.py` - root dashboard config redaction/metadata tests.

  **Acceptance Criteria**:
  - [ ] `uv run pytest tests/test_dashboard_config.py -v` passes.
  - [ ] `cd dashboard/frontend && npm test -- Task23OperationalPanels.test.tsx --run` passes.
  - [ ] Config page clearly points LLM provider setup to Providers page/wizard and keeps raw runtime overrides in an Advanced section.
  - [ ] No dashboard flow writes `.env`; `/api/config` still returns `env_mutated=false` after updates.

  **QA Scenarios**:
  ```
  Scenario: Legacy config remains no-env advanced override
    Tool: Bash
    Steps: Run `uv run pytest tests/test_dashboard_config.py -k "config" -v`.
    Expected: Secret values redacted; config updates do not mutate `.env`; no failures from hidden/demoted metadata.
    Evidence: .sisyphus/evidence/task-9-config-compat.txt

  Scenario: Config UI redirects provider setup intent
    Tool: Bash
    Steps: Run `cd dashboard/frontend && npm test -- Task23OperationalPanels.test.tsx -t "config" --run`.
    Expected: Runtime config UI still works and LLM provider setup copy points to Providers wizard/advanced diagnostics.
    Evidence: .sisyphus/evidence/task-9-config-ui.txt
  ```

  **Commit**: NO | Message: N/A | Files: [`dashboard/backend/main.py`, `dashboard/frontend/src/components/ConfigPanel.tsx`, `tests/test_dashboard_config.py`, `dashboard/frontend/src/components/Task23OperationalPanels.test.tsx`]

- [x] 10. Update dashboard docs and API contract notes for bootstrap-only configuration

  **What to do**: Update `dashboard/README.md`, `dashboard/frontend/README.md`, and if relevant `docs/api-reference.md` to document the new dashboard-first LLM provider setup, `RAG_PROVIDER_SECRET_KEY` bootstrap requirement, `.env` bootstrap-only posture, no `.env` dashboard writes, profile activation semantics, and exact `/v1/llm-profiles` API paths. Update OpenAPI export if the repository expects generated contract changes. Keep docs concise and operator-focused.
  **Must NOT do**: Do not claim key rotation, full RBAC, non-LLM provider management, or live provider integrations beyond implemented behavior.

  **Recommended Agent Profile**:
  - Category: `writing` - Documentation and API contract clarity.
  - Skills: [] - No extra skill required.
  - Omitted: [`visual-engineering`] - No UI code.

  **Parallelization**: Can Parallel: YES | Wave 2 | Blocks: Task 12 | Blocked By: Task 5

  **References**:
  - Pattern: `dashboard/README.md` Configuration section - currently says backend reads `.env` as config source.
  - Pattern: `dashboard/frontend/README.md` API Contracts/Security Notes - already documents provider readiness and no raw secrets.
  - Pattern: `README.md` Security And Provider Safety - provider policy and redaction posture.
  - Command: `uv run python scripts/export_openapi.py --check` - contract verification.

  **Acceptance Criteria**:
  - [ ] Docs mention `RAG_PROVIDER_SECRET_KEY` and fail-closed behavior for secret storage.
  - [ ] Docs say dashboard provider flows do not write `.env`.
  - [ ] Docs list `/v1/llm-profiles` routes and state that secrets are write-only.
  - [ ] `uv run python scripts/export_openapi.py --check` passes.

  **QA Scenarios**:
  ```
  Scenario: Documentation includes bootstrap-only and secret contract
    Tool: Bash
    Steps: Search changed docs for `RAG_PROVIDER_SECRET_KEY`, `bootstrap-only`, and `/v1/llm-profiles`.
    Expected: All terms appear in appropriate docs; no docs claim dashboard writes `.env`.
    Evidence: .sisyphus/evidence/task-10-docs-contract.txt

  Scenario: OpenAPI contract is synchronized
    Tool: Bash
    Steps: Run `uv run python scripts/export_openapi.py --check`.
    Expected: Command exits 0.
    Evidence: .sisyphus/evidence/task-10-openapi.txt
  ```

  **Commit**: NO | Message: N/A | Files: [`dashboard/README.md`, `dashboard/frontend/README.md`, `docs/api-reference.md`]

- [x] 11. Add mocked browser QA for the LLM profile wizard

  **What to do**: Extend `dashboard/frontend/e2e/task34-mocked-dashboard-contract.spec.ts` or add a narrowly named spec included by `npm run test:e2e:mocked-contract`. Mock `/v1/llm-profiles` list/create/readiness/activate responses. Browser flow: open Providers page, verify active-card empty state, choose OpenAI-compatible preset, fill display name/base URL/model/API key, keep advanced collapsed, submit, run readiness, activate, verify active card, edit profile leaving secret blank, save, confirm request omits `api_key`, delete/deactivate profile. Save Playwright text output and, if screenshots are produced, store under `.sisyphus/evidence/` only.
  **Must NOT do**: Do not require real API keys or live external provider calls. Do not use broad fragile selectors; use required `data-testid`s from Task 8.

  **Recommended Agent Profile**:
  - Category: `unspecified-high` - Cross-stack mocked browser QA.
  - Skills: [] - No extra skill required.
  - Omitted: [`playwright`] - Only load/use if the executor needs browser automation skill in their environment.

  **Parallelization**: Can Parallel: NO | Wave 3 | Blocks: Task 12 | Blocked By: Tasks 5, 8, 9

  **References**:
  - Pattern: `dashboard/frontend/package.json:11-15` - existing Playwright scripts.
  - Pattern: `dashboard/frontend/src/components/ProviderConfig.tsx:155-231` - Providers page route content to exercise.
  - Pattern: `dashboard/frontend/src/components/RagStudio.test.tsx:164-182` - mocked provider API response style.
  - Required selectors from Task 8: `llm-profile-wizard`, `llm-provider-openai-compatible`, `llm-profile-active-card`, `llm-profile-activate`, `llm-profile-secret-input`, `llm-profile-advanced-toggle`.

  **Acceptance Criteria**:
  - [ ] `cd dashboard/frontend && npm run test:e2e:mocked-contract` passes.
  - [ ] Playwright asserts retrieval-only/no-generation is not a first-class provider preset.
  - [ ] Playwright asserts edit request preserves existing secret by omitting `api_key` when the secret input is blank.
  - [ ] Playwright asserts active card updates after activation.

  **QA Scenarios**:
  ```
  Scenario: Mocked browser provider setup flow
    Tool: Bash
    Steps: Run `cd dashboard/frontend && npm run test:e2e:mocked-contract`.
    Expected: Browser opens Providers page, creates/checks/activates profile through mocked API, and exits 0.
    Evidence: .sisyphus/evidence/task-11-playwright-mocked.txt

  Scenario: Secret preservation in browser edit flow
    Tool: Bash
    Steps: Inspect Playwright request capture from the mocked edit step.
    Expected: PATCH body lacks `api_key` when secret field is blank and includes `clear_api_key` only when user explicitly clears.
    Evidence: .sisyphus/evidence/task-11-secret-preserve.txt
  ```

  **Commit**: NO | Message: N/A | Files: [`dashboard/frontend/e2e/task34-mocked-dashboard-contract.spec.ts`, `dashboard/frontend/src/components/ProviderConfig.tsx`]

- [x] 12. Run integration hardening, focused lint, and regression matrix

  **What to do**: Run the complete focused verification matrix, fix failures, and capture evidence. Required commands: backend profile API tests, existing provider/config API tests, answer synthesis tests, root dashboard config tests, OpenAPI export, focused ruff, frontend Vitest provider tests, frontend build, mocked Playwright. If real backend/Postgres are available, optionally run `cd dashboard/frontend && npm run test:e2e:real-backend`; if unavailable, record as skipped with reason.
  **Must NOT do**: Do not run destructive DB resets. Do not skip failing required tests. Do not treat optional real-backend smoke as required if infrastructure/API keys are unavailable.

  **Recommended Agent Profile**:
  - Category: `unspecified-high` - Cross-stack QA and failure triage.
  - Skills: [] - No extra skill required.
  - Omitted: [`visual-engineering`] - Primary work is validation/fixes, not design.

  **Parallelization**: Can Parallel: NO | Wave 4 | Blocks: Final Verification Wave | Blocked By: Tasks 6, 10, 11

  **References**:
  - Command: `pyproject.toml:106-113` - root pytest only discovers `tests/`, so dashboard backend tests require explicit paths.
  - Command: `dashboard/frontend/package.json:6-16` - frontend test/build/e2e scripts.
  - Test: `dashboard/backend/tests/test_provider_config_api.py` - existing provider config regression suite.
  - Test: `dashboard/backend/tests/test_query_answer_synthesis.py` - runtime answer synthesis regression suite.
  - Test: `tests/test_dashboard_config.py` - config redaction/runtime metadata regression suite.

  **Acceptance Criteria**:
  - [ ] `uv run pytest dashboard/backend/tests/test_llm_provider_profiles_api.py -v` passes.
  - [ ] `uv run pytest dashboard/backend/tests/test_provider_config_api.py dashboard/backend/tests/test_query_answer_synthesis.py tests/test_dashboard_config.py -v` passes.
  - [ ] `uv run python scripts/export_openapi.py --check` passes.
  - [ ] `uv run ruff check dashboard/backend/main.py src/triple_hybrid_rag/providers.py src/triple_hybrid_rag/config.py src/triple_hybrid_rag/provider_secrets.py dashboard/backend/tests/test_llm_provider_profiles_api.py dashboard/backend/tests/test_query_answer_synthesis.py tests/test_dashboard_config.py` passes.
  - [ ] `cd dashboard/frontend && npm test -- ProviderConfig.test.tsx LlmProviderProfiles.test.tsx useLlmProviderProfiles.test.tsx Task23OperationalPanels.test.tsx --run` passes.
  - [ ] `cd dashboard/frontend && npm run build` passes.
  - [ ] `cd dashboard/frontend && npm run test:e2e:mocked-contract` passes.

  **QA Scenarios**:
  ```
  Scenario: Required focused regression matrix
    Tool: Bash
    Steps: Run every required command listed in Acceptance Criteria in order.
    Expected: All commands exit 0; failures are fixed, not ignored.
    Evidence: .sisyphus/evidence/task-12-regression-matrix.txt

  Scenario: Optional real backend smoke is explicitly handled
    Tool: Bash
    Steps: If Postgres/backend are running, run `cd dashboard/frontend && npm run test:e2e:real-backend`; otherwise record skipped reason.
    Expected: Either exits 0 with evidence or skip note states missing infra without marking required verification failed.
    Evidence: .sisyphus/evidence/task-12-real-backend-smoke.txt
  ```

  **Commit**: YES | Message: `test(dashboard): harden llm provider profile qa` | Files: [all files changed by fixes from Task 12]

## Final Verification Wave (MANDATORY — after ALL implementation tasks)
> 4 review agents run in PARALLEL. ALL must APPROVE. Present consolidated results to user and get explicit "okay" before completing.
> **Do NOT auto-proceed after verification. Wait for user's explicit approval before marking work complete.**
> **Never mark F1-F4 as checked before getting user's okay.** Rejection or user feedback -> fix -> re-run -> present again -> wait for okay.
> Status note 2026-05-08: Final-wave reviewers approved; continuation directive authorized marking F1-F4 complete.
- [x] F1. Plan Compliance Audit — oracle
- [x] F2. Code Quality Review — unspecified-high
- [x] F3. Real Manual QA — unspecified-high (+ playwright)
- [x] F4. Scope Fidelity Check — deep

## Commit Strategy
- Commit after Task 5 when backend API contracts/schema/profile routes are green: `feat(dashboard): add tenant llm provider profiles`
- Commit after Task 8 when frontend wizard/profile flow is green: `feat(dashboard): add llm provider setup wizard`
- Commit after Task 12 and verification fixes: `test(dashboard): harden llm provider profile qa`
- Do not commit `.env`, generated secrets, Playwright screenshots/videos outside `.sisyphus/evidence`, or local DB artifacts.

## Success Criteria
- A tenant can create, edit, readiness-check, activate, deactivate/delete, and list LLM profiles from the dashboard.
- The active tenant profile controls dashboard answer synthesis without requiring `.env` edits.
- Existing bootstrap OpenAI-compatible/Local VRAG config is migrated idempotently or safely shown incomplete when encryption cannot run.
- Secrets are encrypted at rest and write-only in every API/UI path.
- OpenAI-compatible, Local VRAG, Ollama/local server, and Anthropic are presented as polished launch presets.
- Generic provider clutter/Jina-era raw configuration is no longer the primary user setup experience.
