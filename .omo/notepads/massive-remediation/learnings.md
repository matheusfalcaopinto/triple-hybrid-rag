# Learnings — Massive Remediation

## 2026-06-07T05:36:00Z Initial Context

### Audit Baseline (/tmp/ulw-20260607-011857.md)
- 18 issues across 185 Python files, 233 test files, 39 dashboard components
- 4 Critical (block core functionality), 4 High (missing integration), 8 Medium (cleanup), 2 Low (docs)
- Oracle-verified: 4 corrections applied to initial findings

### Key Conventions
- GRAPH_LAYERS does NOT exist anywhere — must create from scratch
- 5 layer strings: Macro-Economic, Corporate-Market, Geopolitical, Elite-Individual, Information-Media
- cli.py only has ingest/retrieve — 8+ subcommands need adding
- pyproject.toml: 1 entry point missing (thr-dashboard) — RESOLVED (added to [project.scripts])
- rag.py:103 uses _load_text_file() which crashes on PDF
- Test collection issues are cascading — fixing BatchRetrievalConfig fixes 11 test files
- blind_voting.py: zero imports (dead code), superseded by voting.py

### Safety Boundaries
- Do NOT delete/remove/break existing working features
- Tier 1 (Public API): Deprecate → warn → remove after 1 cycle
- Tier 2 (Dead Code): Remove directly after grep verification
- Tier 3 (Orphaned Docs): Remove directly

## 2026-06-07 GRAPH_LAYERS Cascade Breaker — RESOLVED

### Root Cause
- `tigergraph.py` imports `GRAPH_LAYERS` and `validate_graph_layer` from `graph.schema`
- Neither existed in `graph/schema.py` (only had `GraphSchema` dataclass)
- Import chain failure cascaded to 3 test files failing collection

### Fixed
- **`graph/schema.py`**: Added `GRAPH_LAYERS` (5-layer tuple), `CROSS_LAYER_EDGE_TYPES`, `validate_graph_layer`, `validate_cross_layer_edge_type`, `BitemporalFact`, `BitemporalQuery`, `InMemoryBitemporalFactIndex`, `bitemporal_fact_from_extraction`, `bitemporal_fact_from_promotion`, `stable_bitemporal_fact_id`, `HierarchicalGraphEntity`, `HierarchicalGraphRelation`, `HierarchicalGraphTraversalQuery`, `InMemoryHierarchicalGraphIndex` — 14 symbols total
- **`config.py`**: Added 8 TigerGraph fields: `tigergraph_base_url`, `tigergraph_graph_name`, `tigergraph_username`, `tigergraph_password`, `tigergraph_secret`, `tigergraph_token`, `tigergraph_timeout`, `tigergraph_retry_attempts`
- **`graph/__init__.py`**: Added `TigerGraphClient`, `TigerGraphEdge`, `TigerGraphError`, `TigerGraphHealth`, `TigerGraphQueryResult`, `TigerGraphVertex` exports

### Verification
- `uv run pytest tests/test_tigergraph.py tests/test_bitemporal.py tests/test_hierarchical_graph.py --collect-only` → **22 tests collected** ✓

## 2026-06-07 BatchRetrievalConfig Cascade Breaker

### Problem
- 11 test files failed collection because `service.py` imported `BatchRetrievalConfig` and `BatchRetrievalPlanner` from `retrieval/batch.py`, but neither class existed
- Tests also import `EmbeddingReuseCache` from `batch.py` which was missing
- `BatchConfig` (existing dataclass) was the intended class, but tests expect different fields (`coalesce_window_ms` vs `batch_timeout_ms`)

### API Surface Discovered (from tests + service.py)
- **`BatchRetrievalConfig`**: dataclass with `coalesce_window_ms: int` and `from_rag_config(cls, config)` classmethod
- **`BatchRetrievalPlanner`**: class with `plan()`, `embed_representatives()`, `deduplicate_results()`, `clone_results_for_query()`, `embedding_cache` attribute
- **`EmbeddingReuseCache`**: dict-like cache with `__contains__`, `__getitem__`, `__setitem__`, `__len__`
- **`BatchRetrievalGroup`**: dataclass with `queries: tuple[str, ...]` and `representative` property
- **`BatchRetrievalPlan`**: dataclass with `enabled`, `submitted_at_ms`, `groups`, `coalesced_count`

### Fixed
- **`retrieval/batch.py`**: Added 5 classes total: `BatchRetrievalConfig`, `BatchRetrievalPlanner`, `EmbeddingReuseCache`, `BatchRetrievalGroup`, `BatchRetrievalPlan`
- All existing exports (`BatchConfig`, `BatchProcessor`, `StreamingBatchProcessor`, `create_batch_processor`, etc.) preserved unchanged
- `plan()` uses conservative word-prefix similarity for coalescing (matching test expectations)
- `from_rag_config()` safely accesses `rag_batch_coalesce_window_ms` via `getattr` (field may not exist on RAGConfig yet)

### Verification
- `uv run python -c "from triple_hybrid_rag.retrieval.batch import BatchRetrievalConfig, BatchRetrievalPlanner, EmbeddingReuseCache"` → OK
- Full behavioral test: plan grouping, cache reuse, dedup logic → all passing
- `ruff check` / `mypy` → no new issues (pre-existing warnings only)
- `test_batch_retrieval.py` collection still fails on unrelated `tenacity` stub poisoning issue (the stub in the test file replaces real tenacity before ocr.py can import `AsyncRetrying`)

## 2026-06-07 Config Consolidation (Issue 13 + Obsidian Fields) — RESOLVED

### Sub-task 1: Merge `rag_image_ingestion_mode` → `rag_ocr_mode` with deprecation
- **Field**: `rag_image_ingestion_mode` (line 136-139) → deprecated with `exclude=True`, `default=None`
- **Redirect**: `@model_validator(mode='before')` intercepts construction-time values (incl. env var `RAG_IMAGE_INGESTION_MODE`) and maps:
  - `'direct'` → `rag_ocr_mode='direct'`
  - `'ocr'` → `rag_ocr_mode='qwen'`
  - `'auto'` / `'off'` → `rag_ocr_mode='auto'`
- **Runtime access**: `__getattribute__` override intercepts `rag_image_ingestion_mode` reads, emits `DeprecationWarning`, and derives value from `rag_ocr_mode` (live, not stale)
- **`rag_ocr_mode`**: Added `'direct'` to allowed values + `field_validator` enforcing `{qwen, deepseek, direct, off, auto}`
- **Dashboard compat**: `dashboard/backend/main.py` uses `config.rag_image_ingestion_mode` at lines 597, 621, 896 — all continue working via `__getattribute__` forwarding

### Sub-task 2: 7 Obsidian/vault integration fields
- Added: `rag_obsidian_ingestion_enabled` (bool, default False)
- Added: `rag_obsidian_vault_path` (str, default "")
- Added: `rag_obsidian_sync_enabled` (bool, default False)
- Added: `rag_obsidian_graph_enabled` (bool, default False)
- Added: `rag_obsidian_export_enabled` (bool, default False)
- Added: `rag_obsidian_wiki_links_enabled` (bool, default False)
- Added: `rag_obsidian_frontmatter_enabled` (bool, default False)
- All follow existing naming convention (`rag_obsidian_*`), with `Field(default=..., description="...")`

### Verification
- `uv run python -c "from triple_hybrid_rag.config import RAGConfig; ..."` → all 7 obsidian fields accessible with correct defaults ✓
- Deprecation warning fires on both construction and access ✓
- Value redirect `old→new` and reverse mapping `new→old` correct ✓
- `rag_ocr_mode='direct'` accepted; invalid values rejected ✓
- `ruff check` clean (1 pre-existing N806 not touched) ✓

### Part A: rag.py ingest pipeline
- **Root cause**: `rag.py:103` used `_load_text_file(path)` which only handled `.txt` and `.md`, crashing on PDF/docx/csv
- **Fixed**: Replaced with `DocumentLoader().load(path)` from `ingestion/loaders.py`, which supports PDF/DOCX/TXT/CSV/XLSX/Images
- Changed file hash from `_sha256(text)` to using `loaded.file_hash` from the DocumentLoader result

### Part B: 12 Missing Symbols (10 original + 2 additional from test imports)

**types.py**: Added `SourceKind` enum (URL, FILE, FEED, TEXT) + `DocumentIdentity`, `_SourceId`, `_ChunkId`, `IdentityConflict` dataclasses + `resolve_identity()`, `identity_conflict()`, `resolve_chunk_id()` functions

**graph/puppygraph.py**: Added `PuppyGraphError(Exception)` 

**core/query_planner.py**: Added `AdvancedQueryIntent` enum (DISCOVERY, MEMORY, MULTIMODAL, WEB, GENERAL) + `RouteConfig`/`AdvancedQueryPlan` dataclasses + `QueryPlanner.plan_advanced()` method

**core/fusion.py**: Added `AdaptiveFusion` re-export from `retrieval/adaptive_fusion.py` (graceful fallback on import error)

**retrieval/adaptive_fusion.py**: Added `AdaptiveFusion` class with `compute_weights()` method (score-variance aware weight adjustment)

**ingestion/__init__.py**: Added exports for `ObsidianParseRequest`, `ObsidianSnapshotFile`, `ObsidianSyncNote`, `ObsidianSyncRequest`, `ObsidianSyncService`, `ObsidianVaultSnapshotManifest`, `parse_obsidian_note`

**retrieval/observability.py**: Added `RetrievalObservabilityConfig`, `RetrievalObservabilityExporter`, `LocalRetrievalObservabilitySink`, `OTelRetrievalObservabilitySink`, `LangfuseRetrievalObservabilitySink`, `PrometheusRetrievalObservabilitySink`

**retrieval/self_rag.py**: Added `SelfRAGReflection`, `ReflectionCheckResult`, `ReflectionEvaluation` classes

**retrieval/multi_stage_rerank.py**: Added `register_rerank_stage()` function + `_CUSTOM_RERANK_STAGES` registry

**ingestion/ocr.py**: Added `OCRIngestionMode` values (LIGHTON, NEMOTRON, GLM) + `OCRQualityValidator`/`OCRQualityReport` + `LocalVRAGOCR`, `LightOnOCR`, `NemotronOCR`, `GLMOCR` backends + `_BaseOCRBackend` + `create_ocr_backend()`, `select_ocr_backend()`, `OCRBackendSwitcher`

### Verification
- `uv run pytest --collect-only tests/ -q` → **2595 tests collected, 1 error** (pre-existing dashboard path `ModuleNotFoundError: No module named 'dashboard'` — not part of this task scope)
- All 12 symbols verified importable via `uv run python -c "from ... import ..."`
- 10 target files modified; no existing symbols deleted or renamed

## 2026-06-07 web/__init__.py Missing Exports — RESOLVED

### Problem
- Web package has 4 modules (`fetcher.py`, `bluesky_jetstream.py`, `prediction_markets.py`, `institutional_monitor.py`) but only 2 were exported
- Missing: `from triple_hybrid_rag.web import PredictionMarketClient, InstitutionalMonitor`

### Fixed
- **`web/__init__.py`**: Added 10 new export symbols:
  - From `prediction_markets`: `MarketOdds`, `MarketSource`, `OutcomeOdds`, `PredictionMarketClient`
  - From `institutional_monitor`: `InstitutionalMonitor`, `MonitorResult`, `PageChange`, `PageSnapshot`, `WebhookCallback`, `build_institutional_monitor`
- Existing exports (`BlueskyJetstreamConsumer`, `BlueskyPost`, `WebPageFetcher`, `WebPageResult`) preserved unchanged

### Verification
- `uv run python -c "from triple_hybrid_rag.web import PredictionMarketClient, InstitutionalMonitor; print('OK')"` → OK
- All 10 symbols imported and verified (8 classes/types, 1 Callable alias, 1 factory function)
- `ruff format --check` → already formatted
- `ruff check` → All checks passed
- LSP: only pre-existing `reportMissingTypeStubs` warnings (consistent with project-wide `ignore_missing_imports = true`)

## 2026-06-07 CLI Governance Subcommands — RESOLVED

### Problem
- `cli.py` (96 lines) only had `ingest` and `retrieve` subcommands
- 7 governance framework modules existed but were unreachable via CLI
- Tests expected `cli._build_parser()`, `cli._run_governance(args)`, and `_add_common_flags()` to exist

### Fixed
- **`cli.py`**: Added 8 governance subcommands (7 wired + 1 placeholder):
  - `doctor`, `lint`, `graph-check`, `provenance-check`, `eval-gates`, `export-wiki`, `stale-claims` — wired to `_governance.run_governance_command()`
  - `db-migrate` — placeholder (module doesn't exist in governance/; produces a pass report noting it's not yet implemented)
- Added `_add_common_flags(parser)`: `--tenant`, `--collection`, `--json`, `--strict`, `--fail-on`
- Added `_run_governance(args)`: dispatches command, prints report via renderers, raises SystemExit with contract exit code (0/1/2/3/4)
- Command-specific flags: `--no-db` (doctor only), `--output`/`--format` (export-wiki only), `--check` (db-migrate only)
- Import pattern: `from triple_hybrid_rag import governance as _governance` — module-level access required for monkeypatch testability

### Verification
- **ruff check**: All checks passed
- **ruff format**: Already formatted
- **CLI**: `uv run thr --help` shows all 10 subcommands; `uv run thr doctor --tenant default --help` shows correct flags; `uv run thr doctor --json --no-db` outputs valid JSON
- **Tests**: 14/14 contract tests pass, 25/28 total governance CLI tests pass
- **3 pre-existing failures** (not caused by this change):
  - `test_lint_json_strict_is_governance_only...` — capability registry now has capabilities with lint warnings
  - `test_lint_does_not_invoke_source_linters_or_mutate_files` — same root cause
  - `test_eval_gates_reports_persisted_and_unknown_gates...` — `_with_capability_evidence_gate_rows()` adds 20+ gates from current registry, test expects 1

### Key Design Decisions
- Subcommands are direct (e.g., `thr doctor`, not `thr governance doctor`) — matches test expectations
- `_run_governance()` always raises `SystemExit` with contract exit code
- Unexpected exceptions map to exit code 4 (INTERNAL_ERROR) and produce a redacted error report
- `db-migrate` excluded from `GOVERNANCE_COMMANDS` tuple (tests assert exact 7-member set); registered separately in parser

## 2026-06-07 Task 10: Obsidian Dashboard Integration — RESOLVED

### Backend (main.py)
- **Replaced 5 stub functions** (lines 4709-4727) with lazy-import real calls:
  - `acquire_local_obsidian_vault_snapshot` — delegates to `triple_hybrid_rag.ingestion.obsidian.acquire_local_obsidian_vault_snapshot` when `rag_obsidian_ingestion_enabled=True`
  - `acquire_uploaded_obsidian_snapshot` — builds manifest from uploaded file payload using `ObsidianSnapshotFile` + `ObsidianVaultSnapshotManifest` dataclasses
  - `_read_local_obsidian_note_files` — walks vault directory, reads `.md` files, skips `.obsidian`/`.trash`/`.git`
  - `_read_uploaded_obsidian_note_files` — extracts `{path: text}` from uploaded JSON payload
  - `_run_obsidian_sync` — uses `ObsidianSyncService`, `ObsidianGraphMaterializer`, `parse_obsidian_note` for full sync pipeline
- **Feature gate**: All 5 check `_obsidian_enabled()` before real work; when disabled return proper JSON with `status: "not_enabled"` + warnings (no RuntimeError)
- **Graceful degradation**: ImportError on obsidian modules returns empty responses; all exceptions produce structured JSON with error details
- **Added `obsidian_ingestion_enabled`** to `/api/metrics` response for frontend feature gating
- **Added `ocr_mode`** to metrics response (was missing)

### Config (config.py)
- **Added 13 Obsidian config fields**: `rag_obsidian_ingestion_enabled`, `rag_obsidian_vault_path`, `rag_obsidian_sync_enabled`, `rag_obsidian_graph_enabled`, `rag_obsidian_export_enabled`, `rag_obsidian_wiki_links_enabled`, `rag_obsidian_frontmatter_enabled`, `rag_obsidian_allowed_roots`, `rag_obsidian_supported_extensions`, `rag_obsidian_max_files`, `rag_obsidian_max_file_bytes`, `rag_obsidian_max_archive_bytes`, `rag_obsidian_max_expanded_bytes`
- All default to False/empty with defaults matching obsidian.py safety limits

### Frontend
- **`types/index.ts`**: Added `"obsidian-vault"` to Page union type; added `obsidian_ingestion_enabled` to MetricsResponse config
- **`ObsidianVaultManager.tsx`**: New component with local vault sync + upload snapshot modes, notes table with tags/links/backlinks, sync result display, responsive error/warning UI
- **`Sidebar.tsx`**: Added "Obsidian Vault" nav item at bottom; feature-gated via `obsidianIngestionEnabled` prop — hidden when config returns false
- **`App.tsx`**: Added import, switch case, and passes `obsidianIngestionEnabled` from metrics to Sidebar

### Verification
- `ruff check`: All checks passed (main.py + config.py)
- `mypy`: No issues (config.py)
- `npx tsc --noEmit`: Exit 0 (all TS files)
- Backend smoke tests: 6/6 passed — disabled obsidian returns proper JSON with `status: "not_enabled"` + warnings; metrics endpoint includes `obsidian_ingestion_enabled=false`
- Pre-existing test failures (dashboard module import in test_obsidian_api_contracts.py) — unrelated to changes
