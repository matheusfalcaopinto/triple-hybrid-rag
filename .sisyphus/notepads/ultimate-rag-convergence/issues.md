# Issues

## 2026-04-28 Task: session-start
- No issues yet.


## 2026-04-28 Task 3: optional import gotcha
- Initial scoped target test collection exposed a pre-existing optional-dependency side effect: importing `triple_hybrid_rag.core.embedder`, `triple_hybrid_rag.core.reranker`, or `triple_hybrid_rag.ingestion.ocr` through their packages executed package `__init__` files that import `chunker.py`, which requires missing `tiktoken` in the current uv environment. Task-3 tests now load the target modules directly to keep these unit tests local-only and no-network; production package-init cleanup remains future provider/factory work.


## 2026-04-28 Task 4: verification caveats
- Requested broad `uv run ruff check database/ src/ tests/` was attempted and failed on thousands of pre-existing unrelated lint violations, mostly legacy whitespace/import/type-modernization issues in existing test and retrieval files (for example `tests/test_retrieval_enhancements.py`, `tests/test_retrieval_pipeline.py`, and `tests/test_sql_graph_fallback.py`). Scoped Ruff for Task-4 changed Python files passes.
- Basedpyright initially resolved the newly added `triple_hybrid_rag.provenance` import in tests against stale package state; Task-4 tests now use direct local module loading, matching the Task-3 optional-import isolation pattern, and changed-file LSP error checks pass.


## 2026-04-28 Task 5: verification caveats
- `lsp_diagnostics` is clean for `src/triple_hybrid_rag/policy.py` and `src/triple_hybrid_rag/tenant.py`; the existing monolithic `dashboard/backend/main.py` still reports legacy basedpyright errors plus a stale missing-import diagnostic for the newly added `triple_hybrid_rag.policy`, while `uv run python -m mypy`, Ruff focused checks, and pytest resolve and pass.
- Dashboard backend tests use local stubs for missing optional import-time dependencies `tiktoken` and `python_multipart`, matching the existing direct module loading pattern for optional package-init side effects.
- Task-5 QA follow-up still sees stale basedpyright missing-import diagnostics for newly added local modules from dashboard/test contexts; focused pytest, Ruff, and mypy pass and are the reliable import checks in this environment.


## 2026-04-28 Task 6: verification caveats
- Exact broad `uv run mypy src/` was attempted and failed before analysis because the `mypy` console script is missing in the uv environment: `Failed to spawn: mypy` / `No such file or directory`. Scoped module-form mypy for the new `src/triple_hybrid_rag/capabilities.py` passes.
- As an extra broad check, `uv run python -m mypy src/` was captured and reports 75 pre-existing errors in 25 legacy files, including `src/triple_hybrid_rag/graph/schema.py:21`, `src/triple_hybrid_rag/retrieval/splade.py:160`, `src/triple_hybrid_rag/retrieval/self_rag.py:344`, `src/triple_hybrid_rag/retrieval/multimodal.py:219`, `src/triple_hybrid_rag/core/embedder.py:57`, and `src/triple_hybrid_rag/cli.py:373`; none are in Task-6 files.
- `lsp_diagnostics` is clean for `src/triple_hybrid_rag/capabilities.py`; test files still show the known stale basedpyright missing-import diagnostics for newly added local modules (`triple_hybrid_rag.capabilities`, and existing `triple_hybrid_rag.policy`), while pytest, Ruff, and mypy resolve the imports successfully.


## 2026-04-28 Task 7: command acceptance environment blocker
- `uv run thr ingest README.md` fails with `ConnectionRefusedError` to `localhost:8000` when `local_vrag` embeddings are configured, blocking end-to-end CLI smoke success despite Task 7 routing/resume logic passing.
- Blocker is environment/runtime dependency, not canonical service logic; task continues with documented evidence and can be re-ran in embedding-service-enabled environment.


## 2026-04-28 Task 8: verification caveats
- `uv run thr retrieve "test query"` completes through the canonical service and emits `metadata.trace_id`, but semantic retrieval logs `Embedding API error: 503` because the local embedding model is not loaded in this environment; the resulting empty result set is handled by canonical abstention metadata.
- The repository working tree contains broad pre-existing/unrelated dashboard frontend and generated-cache changes outside the Task-8 allowed scope. Task-8 verification accepted only the backend retrieval service/adapters/tests listed in the plan and did not rely on frontend changes.


## 2026-04-28 Task 8: CLI retrieval environment caveat
- `uv run thr retrieve "test query"` now exercises the canonical retrieval path and emits JSON with trace/citation/context-pack/abstention metadata, but this environment returned no candidates because the local embedding API reported `503 Model 'embed' is not loaded. Load it via the dashboard at port 5454.`
- Focused Task-8 Ruff and pytest verification passed; rerun CLI smoke in an embedding-model-loaded environment to validate non-empty DB-backed retrieval.


## 2026-04-29 Task 9: verification caveats
- Directory-level LSP diagnostics for the repository are polluted by vendored/generated virtualenv paths under `dashboard/backend/venv/` and report third-party package errors unrelated to Task 9. Task-9 changed-file LSP checks for `citations.py`, retrieval service, and citation/provenance tests are clean.
- Focused Task-9 pytest, broader provenance/retrieval regression tests, and focused Ruff all pass.


## 2026-04-29 Task 12: verification caveats
- The monolithic `dashboard/backend/main.py` still carries legacy Ruff noise unrelated to Task 12, including import-order-after-path-injection, FastAPI `Depends`/`File` defaults, existing exception chaining, and trailing whitespace in untouched SQL blocks. Task-12 focused Ruff passed for new tests/script directly and for `main.py` with the inherited legacy ignores: `E402,B008,B904,C401,W291,B905`.
- The OpenAPI export script installs lightweight optional-dependency stubs only when needed so the contract check does not require live provider SDKs, Postgres, API keys, `tiktoken`, or `python-multipart`.


## 2026-04-29 Task 12 verification fix: rejected in-memory contract state
- Atlas correctly rejected the initial Task-12 `query_trace_store` and `feedback_store` globals because traces and feedback are user-visible production contracts. The fix routes trace writes/reads and feedback writes through the DB pool seam, with fake DB tests proving no module-level trace/feedback state remains.


## 2026-04-29 Task 13: verification caveats
- Focused pytest and Ruff pass for the durable workflow files. Changed-file LSP error checks are clean for `src/triple_hybrid_rag/workflows.py`, `src/triple_hybrid_rag/ingestion/service.py`, `src/triple_hybrid_rag/ingestion/__init__.py`, and `tests/test_unified_ingestion_service.py`; `tests/test_workflow_jobs.py` still shows a stale basedpyright missing-import diagnostic for the newly added `triple_hybrid_rag.workflows` module even though `uv run python -c "import triple_hybrid_rag.workflows"`, focused pytest, and Ruff all resolve it.


## 2026-04-29 Task 14: verification caveats
- No new Task-14 blockers. Focused pytest suites, focused Ruff, provider-factory regression, and changed-file LSP error checks pass; full all-severity LSP output still includes known repository-wide warning noise about explicit `Any`, deprecated `datetime.utcnow()`, and stale missing-stub diagnostics.


## 2026-04-29 Task 15: verification caveats
- No new Task-15 blockers. Focused contract, compatibility, fusion, BM25 gate, provider-factory, Ruff, and changed-file LSP error checks pass.
- BM25 remains scaffold-only: the capability resolver can mark it enabled only with a passing eval gate, but `BM25LexicalStore` still refuses execution until an evaluated backend implementation/artifact is added.


## 2026-04-29 Task 16: graph backend caveats
- No new Task-16 blockers. Focused graph contract/characterization tests, Ruff check/format, and changed-file LSP error checks pass.
- Temporal graph characterization uses existing `rag_relations.created_at` because the current graph schema has no valid-from/valid-to interval columns; this verifies deterministic time-window slicing without introducing a schema migration.
- Neo4j remains scaffold-only and SDK-lazy by design: default tests do not import Neo4j or require live services, and runtime use requires explicit client injection or future environment-backed activation.


## 2026-04-29 Task 17: memory boundary caveats
- No new Task-17 blockers. Focused memory contract/boundary tests, provider factory regression, Ruff check/format, and changed-file LSP checks pass.
- Graphiti and Mem0 remain scaffold-only and SDK-lazy by design: default tests do not import their SDKs or require live services, and runtime use requires explicit client injection or future environment-backed activation.


## 2026-04-29 Task 18: web-search caveats
- No new Task-18 blockers. Focused web-search contract/security tests, provider factory regression, Ruff check/format, and changed-file LSP checks pass.
- SearXNG is the reference network adapter, but live network execution was intentionally not tested; default and `NO_NETWORK=1` paths remain disabled/no-network safe.
- Brave and Exa are scaffold-only and SDK-lazy by design: runtime use requires `rag_web_search_enabled=True` plus an API key or injected HTTP client.


## 2026-04-29 Task 19: fact-promotion caveats
- No new Task-19 blockers. Focused promotion/entity-extraction tests, graph regression tests, Ruff check/format, and changed-file LSP checks passed.
- Directory-level LSP remains polluted by vendored/generated paths under `dashboard/backend/venv/`; focused changed-file diagnostics for Task-19 files showed warnings only, no Task-19 errors.
- The production DB writer intentionally stops at candidate facts/evidence for LLM extraction; canonical promotion is represented by the policy service and in-memory deterministic store pending future DB materialization work.


## 2026-04-29 Task 5 follow-up: runtime RLS wiring caveat
- The schema now fail-closes without `app.tenant_id`, but the current codebase still does not set a transaction-local session GUC on pooled Postgres connections. Runtime enforcement will therefore require a follow-up boundary change in the DB access layer if the RLS policies are meant to run against live queries.


## 2026-04-29 Task 5 verification fix: remaining caveat
- `rag_dashboard_feedback` is intentionally left to the dashboard runtime schema creation path in `dashboard/backend/main.py`; it is no longer part of the static database schema RLS list, so any future DB-level hardening for that table must be added in the runtime migration path instead of `database/schema.sql`.


## 2026-04-29 Task 20: planner/context caveats
- No new Task-20 blockers. Focused acceptance tests, existing planner/citation regressions, focused Ruff, and changed-file LSP error checks pass.
- `plan_advanced()` is deterministic/local and does not invoke live providers; canonical retrieval still uses the legacy `QueryPlan` path unless a future integration task chooses to consume the richer route-policy payload at runtime.


## 2026-04-29 Task 21: layout-aware ingestion caveats
- No new Task-21 blockers. The new layout builder is additive and SDK-free; it does not yet wire into every legacy CLI/dashboard ingestion path, so future ingestion integration can choose when to persist these richer artifacts.
- Managed OCR escalation remains policy-recording only in default tests and does not call external providers, preserving the no-network requirement.


## 2026-04-29 Task 22: evaluation harness caveats
- No new Task-22 blockers. The smoke suite is intentionally fixture-backed and no-network; it proves harness/gate plumbing and deterministic metric emission, not live provider, database, or full corpus quality.
- Capability eval records now project latest gate status for resolvers, but advanced features remain default off; future tasks must decide which private or production eval suites may publish capability-specific passing gate records.


## 2026-04-29 Task 23: provider configuration caveats
- No new Task-23 blockers. Frontend `npm install` added the Vitest/Testing Library harness and reported existing npm audit findings (3 moderate, 5 high); no `npm audit fix` was run because dependency remediation was outside the task scope.
- Frontend production build succeeds, but Vite still emits the existing large lazy `GraphViewer` chunk warning; provider UI changes do not add a new oversized chunk.
- Focused Ruff on `dashboard/backend/main.py` requires the same legacy ignores documented for Task 12 (`E402,B008,B904,C401,W291,B905`); with those inherited ignores, Task-23 Python files pass Ruff.


## 2026-04-29 Task 24: dashboard RAG studio caveats
- No new Task-24 blockers. Frontend build still emits the pre-existing large lazy `GraphViewer` chunk warning; the new RAG studio code stays in the main dashboard bundle and does not touch the `GraphViewer` chunk.
- Browser QA used the built dashboard served over a temporary local `python3 -m http.server` with Playwright route mocks because the normal Vite dev server auto-enabled repository self-signed HTTPS certs that Playwright rejected in this environment.


## 2026-04-29 Task 24 fix: feedback schema caveats
- No new blockers. The runtime schema path is now additive-only for feedback target columns; no destructive migration or frontend change was needed.


## 2026-04-29 Task 25: deployment profile caveats
- No new Task-25 blockers. Focused Ruff, `docker compose config`, optional bind-profile Compose validation, focused pytest, and Python test-file LSP diagnostics pass.
- YAML LSP diagnostics could not run because `yaml-language-server` is not installed in this environment; Compose and Kubernetes YAML were instead covered by `docker compose config` and deterministic static tests.


## 2026-04-29 Task 26: compatibility caveats
- No new Task-26 blockers. Compatibility tests intentionally mock canonical service seams and avoid local Visual RAG, providers, live Postgres, Docker, npm, and dashboard frontend dependencies.
- The legacy config alias list is a documented shim for common renamed keys; unknown removed keys still rely on Pydantic's normal ignored-extra behavior unless a future task adds a stricter migration audit mode.


## 2026-04-29 Task 27: security caveats
- No live provider, network, Postgres, Docker, browser, or frontend validation was needed for Task 27; the security suite exercises existing contract seams and local fake/deterministic helpers only.
- Extraction and feedback abuse controls are in-process deterministic policy helpers for tests and future wiring; broad runtime rate limiting across dashboard/API workers remains a future integration concern if distributed enforcement is required.


## 2026-04-29 Task 28: runtime budget caveats
- No new blockers. Verification stayed local-only with fake retrieval/web providers and did not run real web search, paid providers, Postgres, Docker, npm, or browser flows.
- Runtime budgets now clamp canonical retrieval and local adapter seams; deeper integration for every legacy advanced retrieval implementation can consume the same `RuntimeBudgetEnforcer` in future task-specific wiring.


## 2026-04-29 Task 29: documentation caveats
- No new blockers. `scripts/export_openapi.py` still reports existing basedpyright warning noise if all-severity LSP is run on that script, but it was not changed in Task 29 and the required OpenAPI check passes.
- Legacy and research docs outside the current required docs still contain historical PuppyGraph references; Task 29 docs consistency targets the current operational docs and leaves legacy/reference material untouched.


## 2026-04-29 Task 31: integration hardening caveats
- No remaining Task-31 blockers. The broad no-network suite passes after restoring optional-provider modules in factory tests, preserving injected retrieval planner compatibility, and keeping ingestion/token-count tests deterministic when optional `tiktoken` or variable-length mock embeddings are present.
- The Jina E2E tests still skip without real `JINA_API_KEY`, as expected for the no-network acceptance command.


## 2026-04-29 Task 31 fix: tiktoken stub decode contract
- Atlas found an order-dependent regression where a test-local `tiktoken` stub installed before `tests/test_chunker.py` exposed only `encode()`, while `HierarchicalChunker._apply_overlap()` also requires `decode()`.
- Added deterministic whitespace `decode()` implementations to the Task-31 fake encoding and matching optional-dependency stubs used by canonical/dashboard/security tests so whichever stub is installed first satisfies the chunker protocol.
- Verification passed: `NO_NETWORK=1 uv run pytest tests/test_end_to_end_platform_flow.py tests/test_chunker.py -v` and `NO_NETWORK=1 uv run pytest tests/contracts/test_provider_factories.py tests/test_unified_retrieval_service.py tests/test_chunker.py tests/test_ingestion_db_retry.py -v`.


## 2026-04-29 Task 32: lifecycle caveats
- No live PostgreSQL, Docker, external object store, external vector database, or model provider was used; Task 32 verification uses deterministic local/fake seams as required.
- The new lifecycle coordinator intentionally validates deletion/reembed semantics against the in-memory provenance repository and fake stores. Production adapters can reuse the same behavior, but live DB/dashboard delete parity remains a future wiring decision outside this no-infrastructure task.


## 2026-04-29 Task 31: remaining mypy gate blocker
- `uv run mypy src/` still fails before type analysis because the `mypy` console script cannot be spawned in the current uv environment (`No such file or directory`).
- `uv run python -m mypy src/` was run as proof and now reports 70 legacy type errors in 28 files after Ruff cleanup, including graph schema, SPLADE, Self/Corrective/Agentic RAG modules, semantic chunker, context compression, local/Jina embedder/reranker paths, OCR, and enhanced pipeline modules.
- Broad Ruff and no-network pytest acceptance pass; only the broad type gate remains blocked pending either an environment/dependency decision for the executable or a dedicated legacy type-hardening pass.


## 2026-04-29 Task 31: final mypy executable caveat
- The dedicated legacy type-hardening pass resolved module-form mypy: `uv run python -m mypy src/` now succeeds with no issues in 73 source files.
- The command spelling `uv run mypy src/` still fails before analysis because the `mypy` console script cannot be spawned in this uv environment (`No such file or directory`). Per task constraints, `.venv` and executable shims were not edited.
- Directory-level LSP diagnostics remain noisy from generated/vendor paths and pre-existing non-Task-31 files; source-of-truth checks for this pass are module-form mypy, broad Ruff, and full no-network pytest.

## 2026-04-29 Task 31: Atlas verification blocker
- Atlas re-ran the Task 31 gates locally: `uv run python -m mypy src/` passes, `uv run ruff check src/ tests/ dashboard/backend/` passes, and `NO_NETWORK=1 uv run pytest tests/ dashboard/backend/tests/ -v` passes with 744 passed and 9 skipped.
- Atlas also re-ran the exact acceptance spelling `uv run mypy src/`; it still fails before analysis with `Failed to spawn: mypy` / `No such file or directory (os error 2)`.
- Task 31 remains unchecked because the exact command in the plan does not pass, but the failure is isolated to the uv console-script environment rather than source type errors.


## 2026-04-30 Task 33: final gate caveats
- The exact Task-33 command spelling `uv run mypy src/` still fails before type analysis with `Failed to spawn: mypy` / `No such file or directory (os error 2)`. Per task instructions, the fallback `uv run python -m mypy src/` was run immediately after and passes with no source issues.
- Dashboard frontend production build passes but still emits the known large `GraphViewer` chunk warning; no build failure or network provider activation was involved.
- Directory-level LSP diagnostics remain polluted by generated/vendor paths such as `dashboard/backend/venv/`; focused diagnostics for Task-33 touched source/test files are clean, and required Ruff/mypy/pytest gates are the reliable release checks.

## 2026-04-30 Task 33: Atlas verification blocker
- Atlas re-ran the Task-33 gates locally: `uv run pytest tests/ dashboard/backend/tests/ -v` passes with 744 passed and 9 skipped; `uv run ruff check src/ tests/ dashboard/backend/ && uv run ruff format --check src/ tests/ dashboard/backend/ && uv run python -m mypy src/` passes; `npm run build` passes from `dashboard/frontend`; `docker compose config` passes.
- Atlas also re-ran the exact acceptance spelling `uv run mypy src/`; it still fails before analysis with `Failed to spawn: mypy` / `No such file or directory (os error 2)`.
- Task 33 remains unchecked because the exact mypy command in the plan does not pass, but all other required checks and module-form mypy are clean.


## 2026-04-30 Task 34: dashboard browser QA caveats
- No new functional blockers. The repeatable Playwright command, frontend Vitest suite, and frontend production build pass; the build still emits the known large lazy `GraphViewer` chunk warning.
- `npm install --save-dev @playwright/test` reported the existing npm audit state (3 moderate and 5 high vulnerabilities); no dependency remediation was attempted because it is outside Task 34.
- Direct Playwright MCP route-mocked execution against the HTTPS Vite dev server was blocked by self-signed certificate handling and intermittent MCP `Connection closed` errors when route callbacks were active. The repeatable CLI Playwright test completed the same browser assertions and produced the required evidence; MCP was still used for a static dashboard navigation/screenshot/accessibility/console/network capture over a local HTTP static server.

## 2026-04-30 Task 34: Atlas verification caveats
- Atlas's first `npm run test:e2e:task34` verification attempt failed because `https://127.0.0.1:5173` was already in use while CI mode forced `reuseExistingServer: false`; rerunning with CI unset allowed Playwright to reuse the existing local server and the E2E test passed.
- Broad `lsp_diagnostics` over `dashboard/frontend` reports existing Biome/a11y findings in dashboard components such as MetricsDashboard, DatabaseBrowser, TenantManager, FileUpload, QueryInterface, GraphViewer, and ConfigPanel. Focused diagnostics for the Task 34 test/config files are clean and the required Playwright/Vitest/build/ESLint checks pass.

## 2026-04-30 Implementation closeout blocker before Final Verification Wave
- Tasks 31 and 33 remain unchecked because their exact acceptance command `uv run mypy src/` fails before mypy analysis with `Failed to spawn: mypy` / `No such file or directory (os error 2)`.
- The source-equivalent module command `uv run python -m mypy src/` passes with no source issues, and Atlas locally verified the associated pytest, Ruff, frontend build, Docker Compose config, and Task 34 browser QA gates.
- Per user instruction to document blockers and move to the next task, Atlas is proceeding to the Final Verification Wave with this exact-command environment blocker recorded instead of editing `.venv`, deleting/recreating shims, or cleaning the worktree.

## 2026-04-30 F2 code quality review: release hygiene caveat
- No new Task-34 code-quality blocker was found, but `git status --short` shows broad generated/runtime artifacts in the dirty worktree, including `__pycache__/`, `.sisyphus/`, `.opencode/`, `.playwright-mcp/`, logs, screenshots, and many `storage/documents/` files. Treat these as release-hygiene review context and exclude generated/private runtime artifacts from any final commit unless the orchestrator explicitly scopes them in.
## 2026-04-30 Task: F1 Final Verification Wave
F1 Plan Compliance Audit returned `VERDICT: REJECT` for final completion. Reason: Tasks 31 and 33 remain unchecked because the exact plan-required command `uv run mypy src/` still fails before analysis with a stale `.venv/bin/mypy` spawn/shebang issue, even though `uv run python -m mypy src/` passes. Final completion requires either fixing the exact command without violating the `.venv` no-edit constraint, or explicit user waiver accepting module-form mypy as equivalent evidence.


## 2026-05-06 Task 33: rerun caveats
- The previously blocked exact command spelling `uv run mypy src/` now passes in this environment; no mypy shim repair was needed during this Task 33 rerun.
- The plan-requested eval/benchmark smoke spellings are not implemented exactly by the current scripts: `scripts/run_eval_suite.py` requires `--output`, and `scripts/benchmark_query_path.py` does not accept `--smoke`. The closest existing no-network smoke commands were run instead and passed.
- Frontend production build still emits the known non-fatal large `GraphViewer` chunk warning while exiting 0.

## 2026-05-06 F4 scope-fidelity repair
- Restored the tracked deletions for `src/triple_hybrid_rag/graph/puppygraph.py`, `infrastructure/puppygraph/schema.json`, and `storage/documents/f182333f-4233-4747-8a79-9f5ba65b8b88_Quant_Strategy_Architectures.pdf` so the PuppyGraph import path and reviewer scope are intact again.
- Verified `uv run python - <<'PY' ... PY` imports `PuppyGraphClient` successfully.


## 2026-05-14 Task 0.1: BM25 gotchas
- Empty corpus is not safe in upstream `rank_bm25`; `BM25` computes `avgdl = num_doc / corpus_size`, so an empty corpus can divide by zero. Guard it and keep `bm25 = None` or skip retrieval.
- Empty query returns a zero score vector because `get_scores()` just iterates over query tokens; handle this explicitly in the service layer.
- Scores are raw BM25 values, not normalized probabilities; use your own thresholding or normalization if you need cross-query comparability.
- Duplicate documents are treated as separate rows because retrieval is by corpus index, so de-duplication belongs before indexing if you need unique results.
