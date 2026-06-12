# Learnings

## 2026-05-08 Task: start-work
- Plan execution started from `.sisyphus/plans/dashboard-provider-config-restructure.md`.
- First implementation wave is independent: Task 1 backend contract tests, Task 2 schema/encryption, Task 7 frontend contracts/tests, Task 9 config UX cleanup.
- Dashboard backend tests under `dashboard/backend/tests` must be invoked explicitly; root pytest discovery only covers `tests/`.

## 2026-05-08 Task: backend-llm-profile-contract-tests
- Contract tests should mirror provider-config/query styles: dynamic import with optional dependency stubs, tenant headers, dependency overrides, and explicit cleanup of module globals.
- The new LLM profile suite should assert exact redacted read fields, write-only secret handling, tenant isolation on activate, and idempotent bootstrap migration semantics.
- Current backend has no `/v1/llm-profiles` routes yet, so the new tests fail with 404 as intended; cross-tenant activation already has a meaningful 403/404-style contract.

## 2026-05-08 Task: schema-dependency-encryption-utility
- Dashboard `/api/config` only exposes keys listed in `get_config_metadata()`, so `provider_secret_key` can remain on `RAGConfig` for env loading without becoming dashboard-visible metadata.
- Provider profile secret crypto uses Fernet tokens only; missing or malformed `RAG_PROVIDER_SECRET_KEY` fails closed with `ProviderSecretUnavailableError` and no plaintext fallback.
- LLM provider profile schema uses partial unique indexes for one active non-deleted profile per tenant and unique non-deleted `(tenant_id, display_name)` values.
- Task 2 schema consumers expect exact provider profile names: `provider_type`, `base_url`, `config`, `secret_ciphertext`, readiness fields, `source`, `source_fingerprint`, and `deleted_at`; legacy `provider_name`/`endpoint_url`/`api_key_ciphertext`/`is_deleted` names fail QA.

## 2026-05-08 Task: frontend-llm-profile-types-hook-tests
- Frontend LLM profile DTOs should mirror the backend flat redacted profile contract: read shapes include `has_api_key` and `secret_updated_at`, but the hook also strips accidental `api_key` fields at runtime before UI state receives them.
- `useLlmProviderProfiles()` follows the existing `fetchV1` tenant-header path, so `/v1/llm-profiles` calls preserve `X-Tenant-ID`, `X-Subject-ID`, and `X-Subject-Tenants` without a parallel fetch wrapper.
- Focused frontend evidence for this task is captured in `.sisyphus/evidence/task-7-hook-headers.txt` and `.sisyphus/evidence/task-7-secret-ui-contract.txt` using `npm test -- useLlmProviderProfiles.test.tsx LlmProviderProfiles.test.tsx --run`.

## 2026-05-08 Task: config-compat-ui-demotion
- Dashboard `/api/config` compatibility can stay unchanged while the frontend remaps display-only categories; collapsing raw `Jina AI` and `LLM` metadata into an `Advanced Runtime Overrides` section avoids breaking legacy override payloads.
- ConfigPanel is already metadata-driven, so UI demotion belongs in category grouping/copy rather than backend field removal; secret redaction remains controlled by existing key/value masks.
- Targeted evidence for this task lives in `.sisyphus/evidence/task-9-config-compat.txt` and `.sisyphus/evidence/task-9-config-ui.txt`.

## 2026-05-08 Task: llm-profile-repository-bootstrap-migration
- LLM profile helpers in `dashboard/backend/main.py` now follow the fake async pool pattern from backend contract tests: acquire one connection, call `fetch`/`fetchrow`/`execute`, and return redacted flat profile payloads only.
- Bootstrap migration natural keys are represented by tenant, provider type, normalized base URL, and model fingerprint while display-name uniqueness keeps repeated calls idempotent for current Task 2 schema constraints.
- Missing or unusable provider secret crypto fails closed for bootstrap/API key writes: no raw secret is persisted, `has_api_key=false`, and only non-secret warning metadata is retained in `config`.

## 2026-05-08 Task: llm-profile-bootstrap-or-semantics-gap
- Task 3 bootstrap migration must treat explicit provider selection and meaningful legacy fields as OR triggers; provider-blank configs with non-default OpenAI-compatible or Local VRAG fields still need bootstrap profiles.
- Blank override values are not meaningful bootstrap fields; comparing non-empty config values against `RAGConfig` defaults prevents accidental Local VRAG bootstrap creation when tests intentionally blank local settings.
- Focused migration evidence after this gap fix lives in `.sisyphus/evidence/task-3-bootstrap-secret.txt` and `.sisyphus/evidence/task-3-migration-idempotent.txt`.

## 2026-05-08 Task: llm-preset-catalog-readiness-safety
- LLM profile catalog is intentionally hand-curated rather than derived from the broad provider registry; this keeps launch presets constrained to `openai_compatible`, `local_vrag`, `ollama`, and `anthropic` while still mapping each preset to policy-facing provider names.
- Profile readiness now returns profile fields plus a nested readiness snapshot with exactly the LLM condition set: Configured, PolicyAllowed, EndpointSafe, Reachable, Authenticated, ModelCompatible, and Ready; cached status/payload updates do not activate profiles.
- Endpoint validation runs before any mocked `httpx.AsyncClient` probe. External presets use approved external hosts only, while local presets (`local_vrag`, `ollama`) require loopback endpoints and may use HTTP.
- Task 4 evidence lives in `.sisyphus/evidence/task-4-unsafe-endpoint.txt`, `.sisyphus/evidence/task-4-catalog.txt`, and `.sisyphus/evidence/task-4-readiness.txt`.

## 2026-05-08 Task: llm-profile-api-routes-contract
- `/v1/llm-profiles` list responses now always include `warnings`, alongside current-tenant profiles, catalog, and active profile ID.
- Activation is tenant-scoped and transaction-wrapped, and requires cached `readiness_status="ready"` with `readiness_checked_at` no older than 15 minutes; local profiles do not bypass this route-level gate.
- Fake backend test pools need explicit transaction support and careful query classification because `deleted_at` can accidentally match naive delete-query detection.
- Task 5 evidence lives in `.sisyphus/evidence/task-5-create-activate.txt` and `.sisyphus/evidence/task-5-openapi.txt`.

## 2026-05-08 Task: runtime-llm-profile-synthesis
- Runtime answer synthesis now resolves tenant LLM profiles before legacy config without touching `_runtime_config_overrides`; profile provider construction receives explicit provider type/name/model/base URL/API key fields.
- Active or bootstrap profile rows must be cached ready within 15 minutes before generation; stale/not-ready/missing-required-secret states return retrieval-only and never instantiate a provider.
- Task 6 evidence lives in `.sisyphus/evidence/task-6-runtime-synthesis.txt`, `.sisyphus/evidence/task-6-llm-profile-api-regression.txt`, `.sisyphus/evidence/task-6-ruff.txt`, and `.sisyphus/evidence/task-6-secret-profile-search.txt`.

## 2026-05-08 Task: provider-workbench-llm-wizard
- Providers page now treats `/v1/llm-profiles` as the primary contract and keeps the broad `/v1/providers/config` readiness workbench behind an explicit collapsed advanced diagnostics toggle.
- Secret fields in the wizard stay write-only: edit mode initializes the API key input blank, omits `api_key` when untouched, and sends `clear_api_key` only from the explicit clear checkbox.
- Primary launch presets are curated from the LLM catalog order only: OpenAI-compatible, Local VRAG, Ollama/local server, and Anthropic.
- Task 8 evidence lives in `.sisyphus/evidence/task-8-wizard-create-activate.txt` and `.sisyphus/evidence/task-8-advanced-diagnostics.txt`.

## 2026-05-08 Task: docs-contract-bootstrap-only
- Dashboard docs now position `/v1/llm-profiles` as the primary LLM setup contract and `.env` as bootstrap-only for this provider feature; `/api/config` remains compatibility/runtime overrides with `env_mutated=false`.
- Operator docs should state that `RAG_PROVIDER_SECRET_KEY` is required for secret persistence and that missing or unusable secret crypto fails closed for create, update, and bootstrap migration paths.
- Task 10 evidence lives in `.sisyphus/evidence/task-10-docs-contract.txt` and `.sisyphus/evidence/task-10-openapi.txt`.

## 2026-05-08 Task: mocked-llm-profile-wizard-qa
- The mocked dashboard contract test can keep `/v1/llm-profiles` state in the Playwright route closure; returning direct profile payloads for create/update/readiness/activate matches `useLlmProviderProfiles()` expectations.
- Stable wizard selectors now cover the create/readiness/activate/edit/deactivate/delete browser flow: `llm-profile-wizard`, `llm-provider-openai-compatible`, `llm-profile-active-card`, `llm-profile-activate`, `llm-profile-secret-input`, and `llm-profile-advanced-toggle`.
- Task 11 evidence lives in `.sisyphus/evidence/task-11-playwright-mocked.txt` and `.sisyphus/evidence/task-11-secret-preserve.txt`; the edit PATCH evidence records omitted `api_key` and absent `clear_api_key` for a blank secret field.

## 2026-05-08 Task: integration-hardening-regression-matrix
- Task 12 focused backend, OpenAPI, ruff, frontend Vitest, frontend build, and mocked Playwright matrix evidence is captured in `.sisyphus/evidence/task-12-regression-matrix.txt`.
- The focused matrix remains green after a minimal lint-only cleanup in `tests/test_dashboard_config.py`; runtime override behavior and `.env` non-mutation coverage still pass.
- Optional real-backend smoke evidence is captured in `.sisyphus/evidence/task-12-real-backend-smoke.txt`; PostgreSQL was reachable on `127.0.0.1:54332`, but the dashboard backend was not reachable on `127.0.0.1:8009`, so the optional smoke was skipped.

## 2026-05-08 Task: final-verification-f1-readiness-invalidation
- LLM profile PATCH readiness invalidation should key off supplied readiness-relevant fields that actually change: provider type, normalized base URL, model, config, API key replacement, or explicit secret clear.
- Omitted `api_key` remains a preserve-secret operation; display-name-only edits keep cached readiness intact, while config/endpoint/model/secret mutations reset status, timestamp, and payload before activation can succeed again.
- The fake backend pool needs provider-profile update detection to take precedence over generic `readiness_payload` updates now that the PATCH SQL also clears readiness payloads.

## 2026-05-08 Task: real-manual-qa-f3
- Final manual QA cross-checked the mocked Playwright contract and ProviderConfig implementation: the browser flow covers create, readiness, activate, blank-secret edit preservation, active-card update, deactivate/delete, and absence of retrieval-only/no-generation launch presets.
- Fresh frontend verification passed for focused Vitest, production build, mocked Playwright contract, and LSP diagnostics on the ProviderConfig component plus mocked contract spec.

## 2026-05-08 Task: final-verification-f1-f2-activation-gate
- LLM profile create and patch should treat `is_active` as read/lifecycle state, not writable setup input; only `/activate` changes active state after cached readiness passes.
- Activation ownership lookup, 15-minute readiness freshness validation, tenant-wide deactivation, and target activation now belong in the same database transaction to avoid stale pre-transaction decisions.

## 2026-05-08 Task: final-verification-no-key-readiness-preservation
- PATCH readiness invalidation must depend only on supplied readiness-relevant fields that actually mutate provider behavior; derived no-key state alone should not clear an explicitly cached readiness snapshot during display-name-only edits.
- No-key local providers such as Ollama can have valid cached readiness without an API key, so tests should assert both response fields and persisted `readiness_payload` when preserving readiness across non-behavioral edits.

## 2026-05-08 Task: final-manual-qa-f3-rerun
- Fresh final QA reran `npm run test:e2e:mocked-contract` from `dashboard/frontend` successfully: 1 Playwright test passed in 6.1s, reconfirming create/readiness/activate/edit-preserve/deactivate/delete provider profile flow.
- Direct source/spec inspection reconfirmed four curated LLM launch presets, blank edit secrets omitting `api_key` and `clear_api_key`, and the legacy provider workbench collapsed under advanced diagnostics; optional live backend on `127.0.0.1:8009` was unavailable.

## 2026-05-08 Task: final-verification-f1-f2-f4-remediation
- LLM profile `config` now recursively drops secret-looking keys on create, patch, and read payloads; dedicated `api_key` remains write-only through the existing secret persistence path.
- Profile deactivation uses a dedicated `/v1/llm-profiles/{profile_id}/deactivate` lifecycle route instead of PATCHing `is_active=false`, keeping activation/deactivation out of profile metadata updates.
- Generic provider diagnostics now use full redaction or boolean secret status only; API responses and focused tests no longer preserve partial secret prefixes or suffixes.

## 2026-05-08T20:12:55-03:00 Task: final-verification-f3-mocked-deactivate-contract
- Mocked Playwright LLM profile QA should route deactivation through `POST /v1/llm-profiles/{profile_id}/deactivate`; edit PATCH remains metadata-only and must continue omitting blank secret fields.

## 2026-05-08 Task: f4-scope-fidelity-final-gate
- Final F4 scope review approves the dashboard LLM provider profile restructure: the primary Providers flow is `/v1/llm-profiles` with four curated LLM launch presets, while broad provider diagnostics remain collapsed under advanced compatibility and do not introduce non-LLM profile management as the main path.
- Guardrail checks confirmed `/api/config` keeps runtime overrides as `env_mutated=false` without `.env` writes, provider/readiness APIs expose only full `<redacted>` masking or boolean secret status, and focused tests cover no partial Jina/API-key previews.

## 2026-05-08T20:25:00-03:00 Task: f2-code-quality-review-final-gate
- F2 approved after source inspection and focused checks: lifecycle activation/deactivation is routed through dedicated endpoints, PATCH/create `is_active` bypass attempts are covered by tests, profile config secret keys are recursively stripped, and generic provider config responses assert exact `<redacted>` masking with no partial previews.
- Focused evidence rerun passed: backend provider/profile/query/config tests (`70 passed`), frontend profile hook/component tests (`5 passed`), and focused ruff on reviewed backend files.
- LSP diagnostics remain clean for reviewed frontend TypeScript files; backend diagnostics are the existing broad basedpyright warning backlog for `dashboard/backend/main.py` and dynamic fake-test patterns, not new blocker findings for this remediation.

## 2026-05-08 Task: real-manual-qa-f3-final-gate
- Fresh F3 QA inspected `ProviderConfig.tsx`, `useApi.ts`, and `task34-mocked-dashboard-contract.spec.ts`; the mocked browser contract covers create, readiness, activate, active-card update after edit, blank-secret edit preserving existing secret by omitting `api_key`/`clear_api_key`, deactivate via `POST /v1/llm-profiles/{id}/deactivate`, and delete.
- The primary Providers catalog remains limited to the four curated LLM launch presets (`openai_compatible`, `local_vrag`, `ollama`, `anthropic`), with retrieval-only/no-generation and broad provider diagnostics hidden from the primary flow behind the collapsed advanced diagnostics toggle.
- Fresh verification passed `npm run test:e2e:mocked-contract` from `dashboard/frontend` with 1 Playwright test passing in 6.5s; targeted LSP diagnostics were clean, and optional real-backend smoke was skipped because `127.0.0.1:8009` was unavailable.
- Frontend production build also passed with the existing large-chunk Vite warning for the graph viewer bundle.

## 2026-05-08 Task: f4-scope-fidelity-post-redaction-remediation
- Scope review re-approved after redaction-test remediation: primary provider setup remains `/v1/llm-profiles` with only the four curated LLM presets, and broad `/v1/providers/config` diagnostics remain collapsed/compatibility-only rather than a non-LLM profile flow.
- Focused searches found no embedding/reranker/OCR/vector profile-management expansion, no dashboard `.env` writes, and no stale partial Jina/API-key preview assertions; `/api/config` still reports `env_mutated=false` while rejecting secret-like runtime overrides.
- Fresh focused verification passed backend provider/profile tests (`55 passed`), frontend provider/profile tests (`7 passed`), and focused ruff; LSP remains clean for reviewed TypeScript files, with existing broad basedpyright warning backlog in `dashboard/backend/main.py` and dynamic backend test fakes.

## 2026-05-08 Task: f2-code-quality-review-stale-redaction-final
- F2 review re-approved current code after stale provider-config redaction remediation: backend reads return full `<redacted>` or boolean secret status only, LLM profile config recursively strips secret-looking keys, and focused tests now assert exact redaction plus raw-secret absence.
- Activation/deactivation contract remains lifecycle-only: create/PATCH `is_active` inputs do not activate profiles, frontend deactivation uses `POST /v1/llm-profiles/{id}/deactivate`, and mocked e2e captures the lifecycle request with no body.
- Fresh focused evidence passed: backend provider/profile/query tests (`67 passed`), focused backend ruff, frontend profile/config Vitest (`7 passed`), mocked Playwright contract (`1 passed`), and targeted frontend LSP diagnostics.

## 2026-05-08 Task: real-manual-qa-f3-current-rerun
- Fresh F3 QA reran the mocked provider wizard contract after source inspection; create, readiness, activate, active-card edit update, blank-secret preservation, deactivate route, delete, collapsed advanced diagnostics, and retrieval-only/no-generation preset exclusion all remain covered.
- Verification passed `npm run test:e2e:mocked-contract` (`1 passed`), focused provider Vitest (`7 passed` across 3 files), targeted LSP diagnostics on `ProviderConfig.tsx`, `useApi.ts`, and the mocked contract spec, and `npm run build` with only the known GraphViewer large-chunk warning.

## 2026-05-08 Task: final-verification-mocked-provider-redaction
- The legacy `/v1/providers/config` Playwright mock should use exact `<redacted>` for any retained `api_key` field; partial placeholders such as `loca...alue` violate the no-preview secret contract even in test fixtures.

## 2026-05-08 Task: f4-scope-fidelity-current-gate
- Current F4 scope review approves: primary provider setup remains LLM-only via `/v1/llm-profiles`, launch presets stay limited to OpenAI-compatible, Local VRAG, Ollama/local server, and Anthropic, and broad provider diagnostics remain collapsed as compatibility diagnostics rather than non-LLM profile management.
- Focused checks found no stale `loca...alue` or partial Jina/API-key previews in scoped provider fixtures/tests, no non-LLM profile APIs/tables, and no dashboard `.env` mutation path; optional real-backend smoke remains a documented infrastructure skip, not a required acceptance gap.

## 2026-05-08 Task: f2-code-quality-review-current-final
- Current F2 review approves the LLM provider profile implementation after source inspection and fresh focused checks: create/PATCH cannot activate via `is_active`, deactivate uses `POST /v1/llm-profiles/{id}/deactivate`, blank edit secrets omit `api_key`/`clear_api_key`, and redaction exposes only `has_api_key`/`secret_updated_at` or exact `<redacted>`.
- Fresh evidence passed backend provider/profile tests (`55 passed`), focused backend ruff, frontend provider/profile Vitest (`7 passed`), mocked Playwright contract (`1 passed`), and targeted frontend LSP diagnostics.

## 2026-05-08 Task: f3-real-manual-qa-current-gate
- Fresh F3 QA re-approved current Providers flow after source/evidence inspection and `npm run test:e2e:mocked-contract`: mocked coverage includes create, readiness, activate, active-card edit update, blank-secret preservation, `POST /v1/llm-profiles/{id}/deactivate`, delete, four curated LLM presets, collapsed advanced diagnostics, and exact `<redacted>` legacy provider-config secret masking.
## 2026-05-08 Task: final-wave-completion
- Final Verification Wave completed after all four current reviewer sessions returned approval: F1 `ses_1f601302dffeYS6d3AGUKZWaMi`, F2 `ses_1f618930effe6TXOF6BrLW3G4m`, F3 `ses_1f67a8777ffe66JqMU1LBTXqTr`, and F4 `ses_1f6077f39ffeL9SSd5AS9jnAq1`.
- Plan checkboxes F1-F4 were marked complete only after the continuation directive authorized proceeding without another approval prompt.
