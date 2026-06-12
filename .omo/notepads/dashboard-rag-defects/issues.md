# Issues

## 2026-05-07 Task 1 contract baseline
- Expected failures are intentionally present in `.sisyphus/evidence/task-1-contract-baseline.txt` and `.sisyphus/evidence/task-1-contract-baseline-frontend.txt`; they are the TDD baselines for later implementation tasks.
- Existing graph contract tests needed fixture expectation updates for the current `metadata` field on graph nodes/edges so the required backend command fails only on new dashboard/RAG defect assertions.
- Existing Task 53 frontend empty-state expectation was aligned to the current Review Queue empty copy so the frontend evidence fails only on new baseline assertions.

## 2026-05-07 Task 2 entity ingestion seam
- `lsp_diagnostics` still reports broad pre-existing basedpyright warnings in large files such as `dashboard/backend/main.py`; severity-filtered diagnostics for changed files reported no errors.

## 2026-05-07 Task 4 object facts
- No new blockers. Focused diagnostics were clean for changed files and focused Review Queue pytest coverage passed.

## 2026-05-07 Task 3 entity ingestion UI
- `npm test -- --run` still fails in unrelated suites: `RagStudio.test.tsx` expects generation-not-run copy and `ReviewQueue.test.tsx` expects an object-side filter label. These areas were out of scope for Task 3 and were not modified.
- Playwright screenshot evidence could not be saved because the local Vite dashboard served the existing self-signed HTTPS certificate and Playwright rejected it with `ERR_CERT_AUTHORITY_INVALID`; text evidence was saved instead.

## 2026-05-07 Task 4 ReviewQueue object filter frontend
- No new blockers. Focused frontend diagnostics, `ReviewQueue.test.tsx`, and production build passed; the build still reports the existing Vite large chunk warning for `GraphViewer`.

## 2026-05-07 Task 5 Claims/Evidence hydration
- Full `npm test -- --run` still fails in the unrelated Task 6 `RagStudio.test.tsx` Query Explorer generation-not-run copy assertion; focused Claims/Evidence frontend coverage passes.
- Playwright browser navigation to `http://localhost:5173/#/claims` was blocked by `net::ERR_EMPTY_RESPONSE` because no local Vite dev server was running; UI evidence was captured through focused Vitest instead.
- `npm run build` passes but still reports the existing Vite large chunk warning for `GraphViewer`.

## 2026-05-07 Task 6 Query Explorer answer states
- The required combined backend command still has one unrelated Task 7 score-contract failure: `test_v1_query_score_contract_distinguishes_missing_rerank_from_legitimate_zero_final` expects missing rerank to serialize as `None`, but current backend returns `0.0`. Query answer synthesis tests and the query API contract test pass.
- Playwright reached the mocked RagStudio flow but the existing Task 34 spec failed on a strict locator for `/VERIFIES/` matching three graph-path elements; trace output was retained under `.sisyphus/evidence/playwright-output/`.
- `npm run build` passes but still reports the existing Vite large chunk warning for `GraphViewer`.

## 2026-05-07 Task 7 score propagation
- No new blockers. Focused backend score contract/retrieval tests and focused frontend score rendering suites passed, with evidence saved under `.sisyphus/evidence/task-7-scores*.txt`.
- Follow-up verification fixed QueryInterface's missing `rerank_scores` fallback map; focused Task22/RagStudio Vitest and frontend build pass, with the existing Vite large chunk warning unchanged.

## 2026-05-07 Task 8 mocked dashboard regression
- No new blockers. `npm run test:e2e:mocked-contract`, `npm test -- --run`, and `npm run build` passed; the build still reports the known large `GraphViewer` chunk warning.
- The first two Playwright attempts exposed strict ambiguous locators for repeated review source text and `generation not run`; both were scoped in the spec rather than weakening the assertions.

## 2026-05-07 Task 9 docs and verification
- No new blockers. Markdown LSP diagnostics could not run because no Markdown language server is configured in this environment.
- `npm run build` passed and still reports the accepted large `GraphViewer` chunk warning.

## 2026-05-07 F4 scope cleanup
- Removed out-of-scope dirty changes from `database/schema.sql` because Task 9 recorded that no additive schema note or migration was needed for the dashboard defect repair plan.
- Removed broad dashboard README and untracked API reference workflow copy from this plan scope, including code graph, temporal memory, governance, export, MCP, Obsidian, wiki export, and ontology workflow documentation unrelated to the five repaired dashboard defects.
- Final scoped diffs for `database/schema.sql`, `dashboard/README.md`, and `docs/api-reference.md` are empty, so F4 should no longer see schema or dashboard docs contamination from these surfaces.
