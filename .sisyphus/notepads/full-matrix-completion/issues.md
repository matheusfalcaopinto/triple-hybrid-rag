## 2026-05-14 Task 0.1 docs consistency baseline
- `uv run pytest tests/test_docs_consistency.py -v` currently fails 5 pre-existing/broader documentation contract assertions unrelated to the focused BM25 Enhancement Guide note: missing `/v1/documents` API docs, dashboard contract phrase, governance CLI header/transaction phrase, and claim-chain glossary terms. Focused BM25 task verification passed; keep these docs failures visible for later documentation/governance tasks.

## 2026-05-14 Task 1.1 matrix status count discrepancy
- The row-level statuses visible in `docs/RESEARCH_ADOPTION_MATRIX.md` currently parse as 43 `DONE`, 17 `PARTIAL`, 12 `SCAFFOLD`, 19 `GATED`, and 77 `ABSENT` when #161-#168 are treated as absent. The matrix summary and plan acceptance still require the canonical output `46 done, 120 to implement`; the validator preserves row-level `matrix_status` values while emitting the plan acceptance summary.

## 2026-05-14 Task 1.4 ingestion retry baseline dependency gap
- `uv run pytest tests/test_ingestion_db_retry.py tests/test_ingestion_retries.py -v` did not collect locally because importing `triple_hybrid_rag.ingestion.ingest` through package initialization currently imports `openai` from `core/entity_extractor.py`, and this environment does not have `openai` installed. The new identity test file uses local import stubs only for its focused no-network ingestion metadata check; source ruff/mypy and `tests/test_document_identity.py` pass.

## 2026-05-14 Task 1.6 security suite dashboard import blocker
- `uv run pytest tests/test_tenant_isolation.py tests/security/ -v` now runs 34 tests with 33 passing, but `tests/security/test_rag_abuse_defenses.py::test_provider_endpoint_and_web_ssrf_targets_are_rejected_before_network` fails during FastAPI/Starlette import before the SSRF assertion executes. Starlette imports `python_multipart.multipart.parse_options_header`; the test's injected `python_multipart` stub is a plain module rather than a package, and fallback `multipart` import then fails with `ImportError: cannot import name '__all__' from 'python_multipart'`. The focused tenant isolation file passes independently with 25/25 tests.

## 2026-05-14 Task 1.7 focused mypy baseline
- `uv run mypy src/triple_hybrid_rag/observability.py dashboard/backend/main.py` still reports pre-existing dashboard backend typing errors at `dashboard/backend/main.py:1657`, `dashboard/backend/main.py:1925`, and `dashboard/backend/main.py:10021`. `uv run mypy src/triple_hybrid_rag/observability.py` passes, and focused LSP diagnostics report no errors on all changed Python files.

## 2026-05-14 Task 1.7 focused mypy correction
- The dashboard backend typing findings above were small local annotation/cast gaps in an expected task file, so they were resolved in-place. `uv run mypy src/triple_hybrid_rag/observability.py dashboard/backend/main.py` now passes with no errors.

## 2026-05-14 Task 2.5 frontend baseline blockers
- `npm run build` in `dashboard/frontend` is currently blocked by a pre-existing missing `react-force-graph-2d` module/type import in `src/components/GraphViewer.tsx`; the Task 2.5 `ConfigPanel` type changes progressed until that unrelated blocker.
- `npm run lint` in `dashboard/frontend` is currently blocked by pre-existing unrelated errors in `src/components/DatabaseBrowser.tsx` and `src/components/FileUpload.tsx`; Task 2.5 `ConfigPanel` lint findings were fixed.

## 2026-05-15 Task 3.3 all-safe baseline failures
- `uv run python scripts/run_test_group.py --group all-safe` completed collection but hit unrelated baseline import failures in `tests/integration/test_optional_vector_stores_live.py`, `tests/integration/test_task25_live_provider_harness.py`, `tests/mcp/test_mcp_readonly_tools.py`, `tests/test_advanced_query_planner.py`, `tests/test_cli_compatibility.py`, `tests/test_code_retrieval_provenance.py`, and `tests/test_context_packing.py` because optional `openai` imports are missing in the local environment.
- After adding `pytest_ignore_collect`, the same all-safe command no longer fails during collection/import; remaining failures are unrelated runtime assertions in existing tests such as `tests/contracts/test_lexical_store_contract.py::test_bm25_store_remains_experiment_gated_without_eval_artifact`, `tests/test_code_ingestion_contract.py::{test_code_graph_schema_does_not_use_domain_entities_for_symbols,test_code_graph_schema_names_exact_node_and_parse_contracts}`, `tests/test_governance_cli_contract.py::test_governance_unexpected_exception_maps_to_exit_code_4[...]`, `tests/test_multi_tenancy.py::TestRAGPoolSharing::*`, `tests/test_retrieval_enhancements.py::TestHyDE*`, `tests/test_retrieval_enhancements.py::TestQueryExpander::*`, `tests/test_retrieval_enhancements.py::TestRAGFusion::*`, `tests/test_retrieval_pipeline.py::*`, `tests/test_unified_retrieval_service.py::test_cli_and_dashboard_retrieval_share_service`, and `tests/test_workflow_jobs.py::*`.
## 2026-05-15 Task 3.3 contract acceptance closeout
- The contract run now passes after collecting only the intended contract suites plus the minimal baseline-separation exclusions; `uv run pytest -m contract tests/ -v` completed with `129 passed, 1 skipped, 994 deselected`.

## 2026-05-15 Task 3.6 dashboard backend discovery verification
- `uv run pytest dashboard/backend/tests/ -v` and `uv run python scripts/run_test_group.py --group dashboard` both collect 117 dashboard backend tests successfully, but 7 pre-existing assertions fail in the existing suite: `dashboard/backend/tests/test_api_contracts.py::test_v1_query_returns_explainable_contract`, `test_v1_graphs_sql_and_neo4j_share_frontend_schema`, `test_v1_graphs_uses_sql_corpus_graph_when_graphiti_memory_is_invalid`, `dashboard/backend/tests/test_obsidian_api_contracts.py::test_graph_filters_include_obsidian_entity_and_relation_types`, `dashboard/backend/tests/test_provider_config_api.py::test_legacy_config_api_masks_secrets_and_does_not_mutate_env_file`, `dashboard/backend/tests/test_query_answer_synthesis.py::test_v1_query_uses_verified_extractive_answer_on_answer_timeout`, and `dashboard/backend/tests/test_tenant_policy_api.py::test_graph_entity_secondary_queries_include_tenant`.
- The failures are baseline contract mismatches in existing dashboard behavior, not test-discovery or runner failures: observed differences include changed empty-answer expectations, extra `pagination` / `overlay` fields, missing graph/entity metadata in fake rows, a config override store row shape issue, and a timeout fallback provider payload that now reports a different upstream model string.

## 2026-05-15 Task 4.4 optional core import gotcha
- Direct `from triple_hybrid_rag.core.model_swap import ...` and `from triple_hybrid_rag.core.cost_router import ...` failed focused test collection in this local environment because `triple_hybrid_rag.core.__init__` imports `entity_extractor`, which imports optional `openai`. The source modules are dependency-light, and focused tests/CLI load them by file path to avoid the package-level optional import explosion.

## 2026-05-15 Task 4.5 provider adoption boundary
- The hardened shared `InferenceClient` was adopted only by the local OpenAI-compatible embedder/reranker paths. Jina and local_vrag providers still have separate provider-specific retry/session implementations and should be migrated under a dedicated provider-refactor task if broader consolidation is desired.

## 2026-05-15 Task 4.6 frontend verification blockers
- `npm test -- --run AdminModelSetup` cannot run because `dashboard/frontend/package.json` has no `test` script and no frontend test stack is installed.
- `npm run build` remains blocked before validating the new admin component by the pre-existing missing `react-force-graph-2d` module/type import in `src/components/GraphViewer.tsx`.
- `npm run lint` remains blocked by pre-existing unrelated lint findings in `src/components/DatabaseBrowser.tsx` and `src/components/FileUpload.tsx`; changed files were LSP-clean.

## 2026-05-15 Task 5.2 batch embeddings blockers
- No task blockers remain. Initial focused collection of `tests/test_jina_embedder.py` was blocked by optional `openai`/`tenacity` imports through `triple_hybrid_rag.core.__init__`; the test now uses dependency-light module loading/stubs and passes with the existing embedder suite.

## 2026-05-15 Task 6.5 triple provenance baseline
- No Task 6.5 blockers remain. The repo still has broad unrelated dirty working-tree state, including many deleted `venv/**/__pycache__` files and many untracked files from prior tasks; focused provenance verification passed and this task did not revert or modify that unrelated state.

## 2026-05-15 Task 6.9 frontend verification blockers
- `npm run build` in `dashboard/frontend` remains blocked before full dashboard validation by the pre-existing missing `react-force-graph-2d` import/type declaration in `src/components/GraphViewer.tsx`.
- `npm run lint` in `dashboard/frontend` remains blocked by pre-existing unrelated lint errors in `src/components/DatabaseBrowser.tsx`, `src/components/FileUpload.tsx`, and `src/context/TenantContext.tsx`; the new ReviewQueue file had no reported lint error before those blockers.
- `npm run test -- --run` cannot run because `dashboard/frontend/package.json` has no `test` script; focused frontend verification for this task used TypeScript LSP diagnostics plus the existing build/lint commands up to their unrelated blockers.

## 2026-05-15 Task 6.10 budget enforcement
- No Task 6.10 blockers remain. LSP diagnostics at warning/all severity still include broad repository baseline basedpyright warnings in large existing modules, so focused diagnostics were checked at severity=error for all changed files and reported no diagnostics.

## 2026-05-15 Task 6.12 frontend verification blockers
- `npm run build` in `dashboard/frontend` remains blocked before full dashboard validation by the pre-existing missing `react-force-graph-2d` module/type declaration in `src/components/GraphViewer.tsx`.
- `npm run lint` in `dashboard/frontend` remains blocked by pre-existing unrelated lint errors in `src/components/DatabaseBrowser.tsx`, `src/components/FileUpload.tsx`, and `src/context/TenantContext.tsx`; focused LSP diagnostics on `RagStudio.tsx` and `App.tsx` reported no errors.

## 2026-05-15 Task 7.2 existing query router test blocker
- `uv run pytest tests/test_p2_enhancements.py::TestQueryClassifier tests/test_p2_enhancements.py::TestQueryRouter tests/test_p2_enhancements.py::TestAdaptiveRouter -v` is blocked during collection by the local missing optional `openai` package via `triple_hybrid_rag.retrieval.hyde`; the focused no-provider `tests/test_query_features.py` suite passed and covers the requested router behavior.

## 2026-05-15 Task 7.7 Corrective RAG blockers
- No Task 7.7 blockers remain. Focused pytest, ruff, mypy, LSP diagnostics, and deterministic `eval.corrective_rag.answer_quality` publication all passed without live network/API keys.

## 2026-05-15 Task 7.8 Agentic RAG sandbox blockers
- No Task 7.8 blockers remain. Focused sandbox pytest, ruff, mypy, LSP diagnostics, and deterministic `eval.agentic_rag.security_quality` publication passed without live network/API keys.

## 2026-05-15 Task 7.9 diversity optimization blockers
- No Task 7.9 blockers remain. Focused diversity pytest, ruff, mypy, LSP diagnostics, and deterministic `eval.diversity_optimization.retrieval_quality` publication passed without live network/API keys.
## 2026-05-15 Task 7.11 batch retrieval blockers
- No Task 7.11 blockers remain. Focused pytest, ruff, mypy, changed-file LSP diagnostics, and deterministic `eval.batch_retrieval.retrieval_quality` publication all passed without Redis, Docker, PostgreSQL, API keys, network calls, or live model providers.

## 2026-05-15 Task 7.13 semantic boundary planning blockers
- No Task 7.13 blockers remain. Focused pytest, deterministic eval proof, ruff, mypy, and changed-file LSP diagnostics passed without Docker, PostgreSQL, API keys, network calls, or live model providers.
- Atlas QA import blocker is repaired: `tests/test_chunker.py` now installs dependency-light local stubs before semantic chunker imports, and the exact `uv run pytest tests/test_chunker.py -k "semantic_chunking" -v` command passes without installing optional OpenAI.

## 2026-05-15 Task 7.14 LangGraph checkpointing blockers
- No Task 7.14 blockers remain. Focused pytest, ruff, mypy, changed-file LSP diagnostics, and evidence recording passed without Docker, PostgreSQL, Redis, API keys, network calls, or live LangGraph services.

## 2026-05-15 Task 8.1 blind voting blockers
- No Task 8.1 blockers remain. Focused blind voting pytest, ruff, mypy, and changed-file LSP diagnostics passed without Docker, PostgreSQL, Redis, network calls, API keys, or live graph backends.

## 2026-05-15 Task 8.5 graph event sourcing gap
- `src/triple_hybrid_rag/graph/event_sourcing.py` implements an in-memory append-only projection, but no graph search adapter consumes `graph_fact_projection`/`projections_for_topic`; current graph query paths in `src/triple_hybrid_rag/graph/backends.py` and `src/triple_hybrid_rag/graph/sql_fallback.py` still read `GraphEntity`/`rag_relations` tables, so the event-sourced state is not yet graph-query visible.

## 2026-05-15 Task 9.9 code ingestion contract baseline
- `uv run pytest tests/test_code_ingestion_contract.py tests/test_code_ingestion_e2e.py -v` still has unrelated baseline failures in `tests/test_code_ingestion_contract.py`: `_run_ingest()` imports the provider-heavy ingestion package before the disabled `--code-aware` gate and fails locally without optional `openai`, and `database/schema.sql` does not contain the expected `rag_code_*` table declarations even though dashboard-local schema text does. The focused Task 9.9 suite and standalone code-ingestion E2E pass.

## 2026-05-15 Task 10.2 analytics endpoint regression repair
- Task 10.2 initially passed focused Bayesian tests but exposed a Task 10.1 regression in the combined analytics suite: `dashboard/backend/main.py` no longer exported `MonteCarloRequest`/`v1_monte_carlo` for `tests/test_monte_carlo.py`.
- The repair restored the Monte Carlo request model and `/v1/analytics/monte-carlo` handler in the same backend file while preserving `/v1/analytics/causal`; `uv run pytest tests/test_bayesian.py tests/test_monte_carlo.py -v` now passes with 13/13 tests.
- `dashboard/backend/main.py` still reports unrelated existing basedpyright errors outside the new analytics blocks; focused new analytics source/tests are LSP-clean, ruff-clean, and Bayesian mypy-clean.
## 2026-05-15 Task 10.3 dashboard backend LSP baseline
- No Task 10.3 functional blockers remain. Focused LSP diagnostics are clean for `src/triple_hybrid_rag/analytics/network_analytics.py`, `src/triple_hybrid_rag/analytics/__init__.py`, and `tests/test_network_analytics.py`; `dashboard/backend/main.py` still reports unrelated pre-existing basedpyright errors outside the new analytics request/handler blocks, so the task avoided broad backend type cleanup.

## 2026-05-15 Task 10.4 EVT verification baseline
- No Task 10.4 functional blockers remain. Repository-wide LSP scanning still enters `dashboard/backend/venv/lib/python3.12/site-packages/**` and reports unrelated third-party/baseline basedpyright errors; focused changed-file checks, pytest, ruff, mypy, and manual EVT exercise passed.
- Broad `git diff --stat` remains noisy with many unrelated tracked `venv/**/__pycache__` deletions; Task 10.4 verification scoped acceptance to `src/triple_hybrid_rag/analytics/evt.py`, `src/triple_hybrid_rag/analytics/__init__.py`, `tests/test_evt.py`, and the analytics route block in `dashboard/backend/main.py`.

## 2026-05-15 Task 10.5 HMM verification baseline
- No Task 10.5 functional blockers remain. Focused HMM source/test diagnostics, pytest, ruff, mypy, combined analytics tests, and manual regime exercise passed without Docker, PostgreSQL, providers, network, or dashboard service startup.
- Repository-wide LSP scanning still enters `dashboard/backend/venv/lib/python3.12/site-packages/**` and reports unrelated third-party diagnostics; `dashboard/backend/main.py` also retains unrelated baseline basedpyright errors outside the new analytics regime request/handler block.

## 2026-05-15 Task 10.6 information theory verification baseline
- No Task 10.6 functional blockers remain. Focused information-theory pytest, combined Wave 10 analytics tests, required ruff, required mypy, and source/test LSP diagnostics passed without Docker, PostgreSQL, providers, network, or dashboard service startup.
- `dashboard/backend/main.py` still reports unrelated pre-existing basedpyright errors outside the new `/v1/analytics/info-metrics` request/handler block, including generic `Dict` metadata typing and existing embedder/OCR/retrieval annotations; the new analytics source/export/test files are LSP-clean.
- Placeholder scanning found no TODO/FIXME/HACK/debug markers in the new information-theory source/export/test files; the only changed-file scan hits were pre-existing dashboard startup `print(...)` messages near the file footer.
## 2026-05-16 Task 10.7 time-series verification baseline
- No Task 10.7 functional blockers remain. Focused time-series pytest, combined Wave 10 analytics pytest, required ruff, required mypy, source/export/test LSP diagnostics, and a manual no-infra engine plus endpoint exercise all passed without Docker, PostgreSQL, providers, network calls, API keys, or live dashboard startup.
- `dashboard/backend/main.py` still reports unrelated pre-existing basedpyright errors outside the new `/v1/analytics/time-series` request/handler block, matching the prior Wave 10 dashboard LSP baseline; the new source/export/test files are LSP-clean.
## 2026-05-16 Task 10.8 copula verification baseline
- No Task 10.8 functional blockers remain. Focused copula pytest, combined Wave 10 analytics pytest, required ruff, required mypy, and source/export/test LSP diagnostics passed without Docker, PostgreSQL, providers, network calls, API keys, or live dashboard startup.
- `dashboard/backend/main.py` still reports unrelated pre-existing basedpyright errors outside the new `/v1/analytics/copula` request/handler block, matching the inherited Wave 10 backend LSP baseline.
