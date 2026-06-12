# Learnings

## Prometheus Metrics (#133) — 2026-05-17

### Changes Made

1. **`src/triple_hybrid_rag/config.py`** — Added `normalize_local_vrag_api_base()` function
   - The function was imported by `local_vrag_ocr.py`, `local_vrag_embedder.py`, `local_vrag_reranker.py`, and `providers.py` from `config.py` but didn't exist there
   - Added the standalone function after `should_verify_tls_for_url()` at the end of the file

2. **`src/triple_hybrid_rag/prometheus_metrics.py`** — Added `register_metrics(app)` function
   - Adds a `/metrics` endpoint returning Prometheus text-format metrics
   - Adds request-counting middleware that increments `triple_hybrid_rag_requests_total`
   - Records retrieval latency to `triple_hybrid_rag_retrieval_latency_seconds` for `/api/retrieve` requests

3. **`dashboard/backend/main.py`** — Called `register_metrics(app)` after CORS middleware + router setup
   - Inline import to keep the dependency explicit and avoid circular imports
   - Also fixed `rag_image_processing_mode` → `rag_image_ingestion_mode` (3 occurrences of the misspelled config attr name)

4. **`src/triple_hybrid_rag/core/embedder.py`** — Added `reset_embedder()` function
   - Was referenced in dashboard/main.py but didn't exist
   - Added as a no-op that clears a module-level `_embedder_instance` variable

5. **`tests/test_prometheus_metrics.py`** — Added jinja2 stub to `_install_optional_dependency_stubs()`
   - `Jinja2Templates` from starlette requires a real or faked jinja2 module at import time
   - Added fake `jinja2` module with `pass_context`, `contextfunction`, `FileSystemLoader`, `Environment` (with `globals` dict), `Template`, `TemplateNotFound`, `TemplateError`

### Pre-existing Bugs Found & Fixed
- `normalize_local_vrag_api_base` was not defined in `config.py` (imported from there by 4 modules)
- `reset_embedder` was not defined in `embedder.py` (imported from there by dashboard)
- `rag_image_processing_mode` was misspelled (should be `rag_image_ingestion_mode`) in 3 places in dashboard
- `jinja2` was not installed in test environment (fixed via stub)

### Test Results
- All 51 tests in `tests/test_prometheus_metrics.py` pass
- 39 unit tests + 12 integration tests (endpoint + middleware tests)

## F3. Manual QA — End-to-End Verification (Run: 2026-05-17)

### Results

| # | Check | Command | Result | Detail |
|---|-------|---------|--------|--------|
| 1 | CLI help | `uv run thr --help` | ✅ PASS | Help text displayed: usage, ingest/retrieve subcommands, options |
| 2 | Config loading | `.venv/bin/python -c "from triple_hybrid_rag.config import RAGConfig..."` | ✅ PASS | 217 config fields loaded successfully |
| 3 | Strategies | `from triple_hybrid_rag.retrieval.strategies import RAGStrategy, StrategyRegistry` | ✅ PASS | Both classes importable |
| 4 | FeedCoordinator | `from triple_hybrid_rag.ingestion.feed_coordinator import FeedCoordinator` | ✅ PASS | Import succeeds |
| 5 | IPCWorker | `from triple_hybrid_rag.infrastructure.ipc import IPCWorker` | ✅ PASS | Import succeeds |
| 6 | ClaimChain | `from triple_hybrid_rag.graph.claim_chains import ClaimChain` | ❌ FAIL | The class is `ClaimChainService`, not `ClaimChain`. Module exports: `ClaimChainService`, `DisputeResolution`, `DisputedFact`, `InMemoryDisputeRegistry`, `ProvenanceRepository`. No `ClaimChain` name exists. |
| 7 | GraphDBRouter | `from triple_hybrid_rag.graph.backends import GraphDBRouter` | ✅ PASS | Import succeeds |
| 8 | TypeScript | `cd dashboard/frontend && npx tsc --noEmit` | ✅ PASS | Exit code 0, zero errors |

### Verdict: 7/8 PASS, 1 FAIL

The single failure (check #6) is a naming mismatch: the test expects `ClaimChain` but the actual class name is `ClaimChainService`. This is either a test specification error (wrong expected name) or the class was renamed without updating the test reference.

### Observations
- All core infrastructure imports work correctly (config, retrieval, ingestion, ipc, graph backends)
- CLI entry point functional
- Frontend TypeScript compilation clean
- The `normalize_local_vrag_api_base` fix from task 11.9 appears to be working (config loads without error)

## F2: Code Quality Review — Full Suite Results (2026-05-17)

### ruff check (src/ tests/)
- **Status**: 5504 errors found
- **Nature**: 99%+ are W293 (blank line contains whitespace) concentrated in `tests/test_retrieval_enhancements.py`
- Other issues: ~7 I001 (import ordering), UP035/UP006 (deprecated typing.List), 1 B017 (blind Exception assertion in test_web_fetcher.py:312)
- **Fixable**: 4897 errors auto-fixable with `--fix`
- **Verdict**: Mostly cosmetic whitespace issues; not blocking but needs auto-fix run

### mypy (src/)
- **Status**: 279 errors in 53 files (173 source files checked)
- **Primary categories**:
  - ~80+ `attr-defined`: Missing attributes on `RAGConfig` (e.g., `provider_secret_key`, `rag_memory_compression_enabled`, `neo4j_uri`, `tigergraph_*`, `local_vrag_*`, etc.) — indicates config model drift from source code
  - ~30+ `no-any-return`: Functions returning `Any` where explicit types declared
  - ~15 `var-annotated`: Missing type annotations on variables
  - ~10 `arg-type` / `misc` / `call-arg`: Type mismatches and unexpected kwargs
  - ~5 `import` errors: Missing module attributes (e.g., `ExternalMemoryStoreScaffold`, `CONFIG_ENV_FIELD_MAP`, `LEGACY_CONFIG_KEY_MAP`)
- **Key root cause**: `providers.py` and `config.py` are out of sync — many config fields referenced in providers don't exist as pydantic Fields
- **Verdict**: Pre-existing issues; significant config-to-source drift

### Test Counts
- **Test files**: 229
- **Test functions**: 889
- **Test classes**: 258

### TODO / FIXME / HACK Markers
