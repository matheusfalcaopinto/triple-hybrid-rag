# Learnings — Provider Profile Unification

## Conventions
- Table name stays: `rag_llm_provider_profiles` (additive migration, no rename)
- `provider_type` = vendor (openai/jina), `provider_kind` = category (llm/embedding/reranker)
- Structured columns over JSONB for kind-specific fields
- UUID-based config values with legacy string fallback
- All QA evidence goes to `.omo/evidence/`

## Key Files
- `database/schema.sql:382-413` — Current table definition
- `dashboard/backend/main.py` — All routes and metadata
- `dashboard/frontend/src/components/` — All frontend components
- `src/triple_hybrid_rag/config.py` — RAGConfig
- `src/triple_hybrid_rag/core/embedder.py` — get_embedder()
- `src/triple_hybrid_rag/core/reranker.py` — get_reranker()

## T11: ProvidersPage kind tabs
- Added `ProviderKind` import and `provider_kind` to `LlmProfileCreatePayload`
- Added `selectedKind` state defaulting to `'llm'` for tab filtering
- Used two `useLlmProfiles()` instances: main for filtered display, second for all-profile counts
- Tab bar: three `<button>` elements with `.kind-tab` styling, `data-testid` attrs for Playwright
- Active tab uses `#7c3aed` accent with glow shadow, count badges on each tab
- Profile cards show `.kind-badge` with kind-specific colors (LLM=purple, Embedding=blue, Reranker=green)
- Active profile card also shows kind badge
- Create modal shows pre-selected `provider_kind` as read-only badge when in create mode
- `openCreateModal` passes `selectedKind` to `fillFormFromPreset()`, `handleSubmit` includes `provider_kind` in payload
- CSS in `index.css`: `.kind-tabs`, `.kind-tab`, `.kind-tab-count`, `.kind-badge`, `.kind-badge-llm/embedding/reranker`
- TypeScript compiles cleanly (`npx tsc --noEmit` passes)

## T12: kind-specific fields in create/edit modal
- Added `dimensions`, `task_query`, `task_passage`, `top_n` to `LlmProfileCreatePayload` and `LlmProfileUpdatePayload` in types
- Extended `FormState` and `EMPTY_FORM` with kind-specific fields (defaults: dimensions=1024, top_n=10)
- `fillFormFromProfile` pre-populates kind-specific fields from profile data with fallback defaults
- `handleSubmit`: validates dimensions (256-4096) for embedding, top_n (1-100) for reranker
- Create payload includes dimensions/task_query/task_passage when kind=embedding, top_n when kind=reranker
- Update payload includes kind-specific fields unconditionally (server ignores irrelevant ones)
- Create modal: `provider_kind` is a select dropdown (LLM/Embedding/Reranker), switching dynamically shows/hides conditional fields
- Edit modal: `provider_kind` shown as read-only badge (kind is immutable after creation)
- Embedding condition: dimensions (number, 256-4096, step=128), task_query (text), task_passage (text)
- Reranker condition: top_n (number, 1-100)
- LLM condition: no extra fields (unchanged behavior)
- All conditional inputs carry `data-testid` attributes for Playwright
- TypeScript compiles cleanly (`npx tsc --noEmit` passes)

## T13: kind-specific readiness status display
- Profile cards: added kind-specific info line below the readiness badge
  - Embedding: shows `{dimensions}d ✓` in monospace (e.g., `1024d ✓`)
  - Reranker: shows `top {top_n}` in monospace (e.g., `top 20`)
  - LLM: unchanged (no extra line)
- Readiness results modal: added kind-specific condition rows after the standard 7-gate progression
  - Embedding: `DimensionsCompatible` condition with pass/fail icon, detail text, `data-testid="readiness-dimensions"`
  - Reranker: `ModelCompatible` condition with pass/fail icon, detail text, `data-testid="readiness-model-compat"`
  - Only rendered when the condition key exists in `condition_status` (avoids empty renders for LLM profiles)
  - Reads `conditions[]` array for optional detail text from the backend
- No new API calls — uses existing `LlmProfileReadinessResponse` fields
- TypeScript compiles cleanly (`npx tsc --noEmit` passes)

## T16: ConfigPanel dropdowns populated from active provider profiles

### Implementation
- Split `get_config_metadata()` into two functions:
  - `_build_config_metadata()` — sync, returns base metadata dict (95 config keys)
  - `get_config_metadata(request, db_pool)` — async, calls `_build_config_metadata()` then populates `options` on `rag_embed_provider` and `rag_rerank_provider` from DB
- Updated internal callers (`_admin_model_groups`, `_validate_admin_model_updates`) to use `_build_config_metadata()` — they don't need provider dropdowns
- Updated `GET /api/config` handler to pass `request` and `db_pool` (via `get_optional_db_pool`)

### DB query pattern
- Queries `rag_llm_provider_profiles` for `provider_kind = 'embedding'` and `provider_kind = 'reranker'`
- Filters: `is_active=TRUE`, `deleted_at IS NULL`, `readiness_status='ready'`
- Returns: `[{value: uuid_string, label: display_name}, ...]`
- Legacy fallback: `[{value: "jina", label: "Jina AI (legacy)"}, {value: "local", label: "Local (legacy)"}]`
- Profile options come first (alphabetical by display_name), legacy options appended at end
- `try/except` around DB query — catches all exceptions, falls back to legacy-only options

### Files modified
- `dashboard/backend/main.py`:
  - New `_build_config_metadata()` at line 630 (sync base metadata builder)
  - New async `get_config_metadata(request, db_pool)` at line 721 (adds `options` arrays)
  - Updated `GET /api/config` at line 795 (now async with db_pool dependency)
  - Updated 2 internal callers to use `_build_config_metadata()`

### Key design decisions
- `api_key` and `secret_ciphertext` NEVER exposed in options (query only selects `id`, `display_name`)
- DB unavailability = graceful degradation (only legacy options shown, no crash)
- Single indexed query per kind (fast, uses `provider_kind + tenant_id` index)
