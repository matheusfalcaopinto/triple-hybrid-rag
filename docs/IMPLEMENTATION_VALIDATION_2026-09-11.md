# Implementation validation - 2026-09-11

Verdict: PARTIAL.


## Latest graph/provenance continuation (22:29 UTC)

This is an implementation checkpoint, not feature acceptance. The 166 included
records remain pending; IDs 74 and 130 remain excluded. No acceptance gate was
published and the application databases were not migrated by this continuation.

- The durable queue now locks its tenant/topic/entity scope before inserting a
  sequence. Real PostgreSQL regression coverage confirms that an uncommitted
  predecessor cannot be overtaken, independent scopes progress, and replay does
  not repeat effects. Four live queue tests passed, including the existing
  subprocess crash/recovery contracts. Test bootstrap gates are fixtures only.
- Graph adapter readers/writers preserve declared document, child, occurrence,
  and complete evidence links. Multiple corroborating sources remain distinct;
  they cannot supply a different primary document's child or occurrence. The
  focused adapter contracts passed: 99 passed, 1 skipped.
- Candidate CLI evidence keeps explicit occurrence identity and rejects
  ambiguous inference. Wiki relation evidence comes from actual evidence rows
  with the correct tenant, document, and relation owner, including legacy
  ownerless candidate links. The live wiki regression passed.
- Disabled durable queue status is reflected in the API and UI, even when legacy
  audit rows contain pending/failed operations. The browser test used two
  synthetic persisted audit rows, verified disabled action buttons, checked
  server-side rejection and tenant switching, and removed its own fixtures.
  The reusable browser contract is checked in under
  `dashboard/frontend/e2e/graph-write-queue-real.spec.ts`.

Verification evidence is under
`/mnt/nvme1tb/.thr-completion-resume-20260911/`:

- `id46-next-wave/source-integration-01/all-safe-second.log`: 3,709 passed,
  23 skipped, 344 deselected, before the latest adapter integration.
- `id45-next-wave/status-flag-integration/backend-tests.log`: 465 passed,
  16 skipped, before the latest adapter integration.
- `id45-next-wave/status-flag-integration/frontend-{lint,test,build}.log`:
  lint/build passed and 170 frontend tests passed.
- `id45-next-wave/status-flag-integration/legacy-browser/playwright.log`:
  real browser passed against the isolated backend/PostgreSQL fixture.
- `id46-next-wave/graph-adapters-round2/product-integration/`: seven additional
  failing provenance regressions were repaired; final focused tests and mypy
  passed. The earlier candidate-only green result did not cover these cases.

Fact-store occurrence/readback fixes, Obsidian generation/evidence fixes, and
canonical writer validation are still under integration review. The native
ID45 evaluator is not accepted: its real database diagnostic exposed a circular
bootstrap gate, effect-count failures, and an unstable restart code binding.
The diagnostic synthetic gate did not authorize promotion. A frozen runtime
snapshot and a fresh native crash/degradation run are required. Current source
hashes are recorded in
`id46-next-wave/source-integration-01/current-checkpoint-2229.json`.


This file records verifier checkpoints for the shared dirty checkout at
HEAD `42311ba3c9a9ab166ae12f0e9953d915043d1d75`. It preserves the September 8
historical evidence labels and does not rewrite older reports.

Superseded verified checkpoint:

- `code_revision=156c6251b400756eb6398ead79154572aa7b20be9e398cdd1bf7d2b8033a5306`
- `schema_revision=abcb6f126eac002de583ad23943e272c042b6ca4ffbe15d458eab92d3afaed34`
- freeze snapshot: `.sisyphus/evidence/verification-resume-20260911/final-freeze/source-freeze-stat.log`
- post-run source diff: `.sisyphus/evidence/verification-resume-20260911/final-freeze/source-freeze-stat-diff.log` shows only the observation timestamp changed for the tracked source/test files.


## Superseded checkpoint note

The `156c6251...` checkpoint is superseded for final packaging acceptance. The
wheel contained current source files, but installed `code_revision()` did not
match the source revision. Evidence:
`.sisyphus/evidence/verification-resume-20260911/final-freeze/wheel-20260911T174554Z/installed-code-revision-simple.log`
shows installed `code_revision=c7c11ec06e81fc8359ac6652c650bd076acee34e1569488e98f23ab364de9791`
while source `revision-summary.log` shows
`code_revision=156c6251b400756eb6398ead79154572aa7b20be9e398cdd1bf7d2b8033a5306`.
The root cause was the installed runtime digest path filter treating ancestor
directories such as `venv` as ignored, which caused installed library runtime
digests to be empty. The wheel inventory evidence still proves live installed
feature-interface inspection, but it is not a final same-code packaging proof.

## Superseded `156c6251...` checks

| Check | Evidence | Result |
| --- | --- | --- |
| Revision binding | `.sisyphus/evidence/verification-resume-20260911/final-freeze/revision-summary.log` | PASS: current `code_revision` and `schema_revision` match the frozen checkpoint; `166` feature records remain `pending` |
| Feature matrix check | `.sisyphus/evidence/verification-resume-20260911/final-freeze/feature-matrix-check-final.log` | PASS: `Feature inventory and Markdown match the current source` |
| Focused IPC / packaged inventory / tool validator / capability registry | `.sisyphus/evidence/verification-resume-20260911/final-freeze/focused-ipc-packaging-governance-final.log` | PASS: `31 passed in 5.41s` |
| Root focused IPC/packaging/governance suite | `/mnt/nvme1tb/.thr-completion-resume-20260911/logs/ipc-packaging-governance-focused.log` | PASS: `61 passed in 32.37s` |
| All-safe Python suite, network blocked | `.sisyphus/evidence/verification-resume-20260911/final-freeze/all-safe-final-freeze.log` | PASS: `3404 passed, 30 skipped, 335 deselected in 90.95s` |
| Dashboard backend group, network blocked | `.sisyphus/evidence/verification-resume-20260911/final-freeze/dashboard-final-freeze.log` | PASS: `414 passed, 16 skipped in 60.22s` |
| Ruff check, excluding only the intentionally invalid fixture | `.sisyphus/evidence/verification-resume-20260911/final-freeze/ruff-check-final-freeze-excluding-broken-fixture.log` | PASS: `All checks passed!` |
| Ruff format, same fixture exclusion | `.sisyphus/evidence/verification-resume-20260911/final-freeze/ruff-format-final-freeze-excluding-broken-fixture.log` | PASS: `677 files already formatted` |
| Mypy over `src`, `dashboard/backend`, and changed root tests | `.sisyphus/evidence/verification-resume-20260911/final-freeze/mypy-final-freeze-src-backend-rootchangedtests-rerun.log` | PASS: `Success: no issues found in 317 source files` |
| Persistent PostgreSQL live contracts | `/mnt/nvme1tb/.thr-completion-resume-20260911/evidence/live-contract-tests.log` | PASS: `5 passed in 2.60s` |
| PG readiness proof | `/mnt/nvme1tb/.thr-completion-resume-20260911/evidence/connection-ready-redacted.json` | PASS: `status=READY`, container port `55439`, DSNs redacted |
| Native loop restart proof | `/mnt/nvme1tb/.thr-completion-resume-20260911/native-loop/evidence/root-controlled-restart.json` and verifier summary `.sisyphus/evidence/verification-resume-20260911/final-freeze/root-native-loop-evidence-summary.log` | PASS for completed-loop reopen/resume after backend and PostgreSQL restart; explicitly not a mid-handler crash proof |
| Native tenant-B ownership denial after enabling tenant-B loop flag | `/mnt/nvme1tb/.thr-completion-resume-20260911/native-loop/evidence/resume-loop-nloop-20260911-141235-tenantb-ownership-after-flag.json` and `.../db-tenantb-after-denied-resume.json` | PASS: tenant B receives 404 for tenant A job after flag enable; tenant-B DB readback has no job, checkpoints, candidate facts, or beacon docs |
| Wheel build | `.sisyphus/evidence/verification-resume-20260911/final-freeze/wheel-20260911T174554Z/build.log` | PASS: built `triple_hybrid_rag-1.0.0-py3-none-any.whl` |
| Wheel hash and size | `.sisyphus/evidence/verification-resume-20260911/final-freeze/wheel-20260911T174554Z/wheel-sha256.log` and manifest | PASS: wheel SHA256 `dab4ba89621fc18fd80b5667dd87134e607f5e50096f00ad7bea08ae30434d77`, size `2070752` bytes |
| Wheel frontend payload | `.sisyphus/evidence/verification-resume-20260911/final-freeze/wheel-20260911T174554Z/wheel-contents-summary.log` | PASS: ships `69` `dashboard/frontend/src` files, `32` `dist` files, `66` source TS/TSX files, plus packaged feature matrix and `mcp_contract.py` |
| Outside-checkout wheel install | `.sisyphus/evidence/verification-resume-20260911/final-freeze/wheel-20260911T174554Z/install.log` | PASS: installed wheel into `/mnt/nvme1tb/.thr-completion-resume-20260911/wheel-final-freeze-20260911T174554Z/venv` |
| Installed feature inventory and tool schemas | `.sisyphus/evidence/verification-resume-20260911/final-freeze/wheel-20260911T174554Z/installed-inventory-and-tool-schema-rerun.log` | PASS: outside checkout, `166` records, all `166` with actual/verified/interface evidence, `0` missing interfaces, semantic fields match source, `33` valid schema candidates over `11` tools, schema source is installed `mcp_contract.py` |
| Installed governance lint | `.sisyphus/evidence/verification-resume-20260911/final-freeze/wheel-20260911T174554Z/installed-thr-lint-json.log` | PASS: `status=pass`, `finding_count=0`, `tool_schema_checked_count=33`, `feature_completion_missing_verified_module_evidence_count=0`, `feature_completion_missing_verified_interface_evidence_count=0` |
| Installed entrypoints | `.sisyphus/evidence/verification-resume-20260911/final-freeze/wheel-20260911T174554Z/installed-entrypoints-help.log` | PASS: `thr`, `thr-dashboard`, and `thr-mcp` all execute `--help` outside the checkout |
| Installed missing-file negative check | `.sisyphus/evidence/verification-resume-20260911/final-freeze/wheel-20260911T174554Z/installed-missing-file-negative-copy.log` | PASS: a separate installed copy stops counting `src/triple_hybrid_rag/core/structured_output.py` after unlink; this proves source inspection is live, not just static JSON fallback |


## Current phase-B blocker

The tree changed after the `156c6251...` checkpoint. Post-checkpoint source and
test changes include `src/triple_hybrid_rag/evaluation/gate_binding.py`,
`src/triple_hybrid_rag/capabilities.py`, `src/triple_hybrid_rag/infrastructure/ipc.py`,
`src/triple_hybrid_rag/api/orchestration.py`, `dashboard/backend/main.py`,
`dashboard/frontend/src/components/AutonomousLoopPanel.tsx`, and related tests.

Current phase-C matrix generation/check evidence exists, but root has not issued
formal NEWFREEZE because fresh source bugs are still being repaired. Root's
candidate snapshot was `code_revision=9241b8ff5a5a32aa0bd6dfe79471603a93530a453e3a663e5af0d9cd8174a4aa`
with schema `abcb6f126eac002de583ad23943e272c042b6ca4ffbe15d458eab92d3afaed34`,
and `/mnt/nvme1tb/.thr-completion-resume-20260911/logs/feature-matrix-phase-c-check.log`
passes with `Feature inventory and Markdown match the current source`.
Do not treat any `156c6251...` broad-suite or wheel proof, or this candidate
matrix proof, as final for the moving phase-C source. Fresh final verification
requires root NEWFREEZE, then rerunning the affected focused gates, static
checks, broad all-safe/dashboard checks as needed, and a new outside-checkout
wheel/live-installed proof.

Phase-B frontend preparation was executed before later backend/source changes:
`.sisyphus/evidence/verification-resume-20260911/phase-b/frontend-npm-lint.log`
passed, `.sisyphus/evidence/verification-resume-20260911/phase-b/frontend-npm-test.log`
reported `126 passed`, and
`.sisyphus/evidence/verification-resume-20260911/phase-b/frontend-npm-build.log`
passed. These are preparatory only because subsequent frontend/backend files
changed.

## Failure recovery captured

The first current all-safe run was mixed with in-flight source edits and failed
three tests on blocked `tiktoken` DNS calls:

- `tests/test_canonical_ingestion_durability.py::test_missing_file_and_tenant_mismatch_do_not_connect`
- `tests/test_canonical_ingestion_durability.py::test_default_strategy_lazily_shares_pool_with_durable_stores`
- `tests/test_table_aware_canonical_ingestion.py::test_ingest_file_uses_processed_document_for_chunks_and_table_metadata`

Evidence: `.sisyphus/evidence/verification-resume-20260911/freeze-pending/all-safe-current.log`
reported `3 failed, 3386 passed, 30 skipped, 334 deselected`. The focused rerun
after fixture repair passed in
`.sisyphus/evidence/verification-resume-20260911/freeze-pending/all-safe-failures-postfix-focused-2.log`,
and the final frozen all-safe suite passed.

The earlier public session/budget focused failure in
`.sisyphus/evidence/verification-resume-20260911/freeze-pending/public-bypass-focused-no-db.log`
was caused by an expired test fixture timestamp on the 2026-09-11 run. The final
all-safe log includes `tests/test_session_budget.py` passing.

The IPC pending-response loss was reproduced before the final fix in
`.sisyphus/evidence/verification-resume-20260911/freeze-pending/ipc-final-single-repro.log`.
The final frozen focused suite and all-safe run now cover the fixed behavior.

The installed wheel inventory bug was reproduced before the final packaging fix:
`.sisyphus/evidence/verification-resume-20260911/freeze-pending/wheel-final-outside-package-inventory.log`
showed `166` records but zero live module/interface evidence from
`feature_completion_records()`. The final outside-checkout wheel evidence above
shows this is fixed for the frozen checkpoint.

## Generator and matrix notes

Direct generator inspection found no generated-record self-reference:
`.sisyphus/evidence/verification-resume-20260911/freeze-pending/generator-self-reference-records.log`
shows generated inventory keys exclude `code_revision` and `schema_revision`,
and `generated_record_code_revision_count=0`.

`code_revision()` includes packaged JSON resources; earlier evidence in
`.sisyphus/evidence/verification-resume-20260911/freeze-pending/code-revision-resource-membership.log`
shows `triple_hybrid_rag/resources/feature_implementation_matrix.json` in the
runtime digest list. The Markdown file is outside the package runtime root. The
final matrix check passes after the JSON/list normalization fix.

## Current phase-B status before final freeze

- Matrix staleness was cleared for the current candidate: `/mnt/nvme1tb/.thr-completion-resume-20260911/logs/feature-matrix-phase-c-generate.log`
  has SHA256 `ddc20f5c2abfe77f32855f71dd4a748dea5ec7b6d235e79b15141ecd49f42466`
  and reports `records=166`, `records_with_all_verified_declared_interfaces=166`,
  `records_with_any_missing_verified_declared_interface=0`, `strict_verified_source_records=166`,
  `strict_verified_test_records=163`, `validation_accepted=0`, and
  `validation_pending=166`; `/mnt/nvme1tb/.thr-completion-resume-20260911/logs/feature-matrix-phase-c-check.log`
  has SHA256 `b545a1d464effd426c21f4409e266a1b852841bac8d73866f3699867ae8690c3`
  and passes. This is still not a final freeze because current source bug fixes
  remain in progress.
- Capability alias semantics, IPC consumer acknowledgement, and loop terminal
  status were repaired during phase B after the `156c6251...` checkpoint. They
  must be treated as repaired claims pending final verification, not as current
  source blockers and not as completed until the new freeze is checked.
- Phase-B fingerprint preparation has red/green evidence but remains pre-freeze:
  `/mnt/nvme1tb/.thr-completion-resume-20260911/logs/fingerprint-ancestors-red.log`
  reproduced installed runtime digests becoming empty under `venv`,
  `node_modules`, `.git`, and `certs` ancestors;
  `/mnt/nvme1tb/.thr-completion-resume-20260911/logs/fingerprint-ancestors-green.log`
  then passed `43 passed in 2.70s`.
  `/mnt/nvme1tb/.thr-completion-resume-20260911/logs/fingerprint-frontend-red.log`
  reproduced `code_revision()` ignoring served frontend source;
  `/mnt/nvme1tb/.thr-completion-resume-20260911/logs/fingerprint-htmx-red.log`
  reproduced `code_revision()` ignoring bundled `htmx.min.js`; and
  `/mnt/nvme1tb/.thr-completion-resume-20260911/logs/fingerprint-htmx-green.log`
  passed `45 passed in 2.84s` after HTMX runtime inclusion, and
  `/mnt/nvme1tb/.thr-completion-resume-20260911/logs/fingerprint-htmx-mypy.log`
  reported `Success: no issues found in 1 source file`.
- Phase-B UI/API preparation also has focused evidence but remains pre-freeze:
  `/mnt/nvme1tb/.thr-completion-resume-20260911/logs/loop-ui-e2e-phase-b.log`
  passed the autonomous-loop browser audit (`1 passed`);
  `/mnt/nvme1tb/.thr-completion-resume-20260911/logs/admin-identity-red.log`
  reproduced `/api/admin/users` returning `403`, followed by
  `/mnt/nvme1tb/.thr-completion-resume-20260911/logs/admin-identity-green.log`
  with `8 passed`;
  `/mnt/nvme1tb/.thr-completion-resume-20260911/logs/admin-users-frontend-green.log`
  passed `3` frontend user-page tests;
  `/mnt/nvme1tb/.thr-completion-resume-20260911/logs/admin-htmx-middleware-green.log`
  passed `19` backend/middleware tests, and
  `/mnt/nvme1tb/.thr-completion-resume-20260911/logs/admin-htmx-mypy.log`
  reported `Success: no issues found in 3 source files`.
- New phase-B Temporal runtime evidence is actual runtime proof, not catalog
  acceptance for ID152: `/mnt/nvme1tb/.thr-completion-resume-20260911/temporal-proof-postfix-20260911T190722Z/evidence/temporal-real-proof-summary.json`
  has SHA256 `9045ea8fd20595df3e54c2b4a0123b3fe8adeb7d2ef4fea5e614ed343a221154`.
  The verifier summary
  `.sisyphus/evidence/verification-resume-20260911/phase-b/temporal-postfix-summary.log`
  has SHA256 `9844397578ffcdade2e3121627fac63872039f9a9f37f8cef857415de679de9c`.
  Source hashes before and after the proof match, the before/after diff is
  empty, `logs/live-pg-claim-merge-tests.log` reports `2 passed in 0.58s`,
  the happy path is `ready=true`/`success=true`/`completed`, all 12 canonical
  steps (`parse`, `ocr`, `chunk`, `embed`, `store`, `extract`, `resolve`,
  `promote`, `summarize`, `reindex`, `repair`, `delete`) ran once, tenant B
  could not read tenant A's job, completed-job retry returned
  `WorkflowConflictError` with reason `workflow_retry_conflict` and left the
  row unchanged, logical failure retried from `failed` to `completed`, and the
  restart proof killed the first worker with return code `-9` before resumed
  reconciliation completed. This proves the bounded runtime behavior described
  in that artifact; it does not by itself prove regenerated feature-matrix
  acceptance.
- Newer phase-B navigation retry evidence supersedes the earlier metrics-403
  navigation note: `/mnt/nvme1tb/.thr-completion-resume-20260911/navigation-audit/phase-b-tenant-ready-retry/summary.json`
  has SHA256 `07d540d6edb0156c614e9eaff5b29f1d7bb73f3af9a7722f90541965559d5967`,
  `finished=true`, 24 rendered page results, 74 responses, zero exceptions,
  and zero blocked pages. The paired log
  `/mnt/nvme1tb/.thr-completion-resume-20260911/logs/navigation-tenant-ready-retry.log`
  has SHA256 `b14163d22ffaba370e282b59bd1161ef46f0e4359ce5451d1f52ac813dc68b11`;
  the Tenants page `/api/metrics` response is now 200 and the HTMX page loads
  `/htmx/`, `/htmx/static/search.js`, and `/htmx/static/htmx.min.js` with 200.
  This remains pre-freeze evidence because root has not issued NEWFREEZE and
  frontend/session race fixes are still moving.
- Real browser durable session-selection proof is green but pre-freeze:
  `/mnt/nvme1tb/.thr-completion-resume-20260911/session-selection-proof/browser-run1/summary.json`
  has SHA256 `68c3d1bf92ddb975a018864b9f0d341d82504797cec8b2fb775dba2cdab04990`,
  `finished=true`, zero exceptions, selected tenant B persisted across reload,
  the first post-reload `/api/metrics` used tenant B, unowned current-session
  PATCH returned 403 and did not change selection, logout produced 401, and the
  next member login selected tenant A with a different subject. Browser run2 adds
  the logout transport-failure branch:
  `/mnt/nvme1tb/.thr-completion-resume-20260911/session-selection-proof/browser-run2/summary.json`
  has SHA256 `0ef65ba2c520a29e01ae293457414893df1e6dae32efd0abb982e057049e4b85`,
  `finished=true`, zero exceptions, tenant B persisted across reload, first
  post-reload metrics used tenant B, injected logout transport failure surfaced
  an error and retained the session, unowned PATCH returned 403, actual logout
  left `/api/auth/me` at 401, and next login selected tenant A under a different
  subject. Fresh-process proof
  `/mnt/nvme1tb/.thr-completion-resume-20260911/session-selection-proof/fresh-process-current-session-20260911T193207Z/evidence/fresh-process-current-session-summary.json`
  has SHA256 `609ff25287a6d4fc9286097f6e7140b54f7b9872da0ace026f23a5a7e8d1b9fe`,
  `passed=true`, live login/patch/logout statuses 200, retained-cookie `/auth/me`
  status 401, fresh subprocess return code 0, selected tenant B from DB without a
  tenant header, and invalid tenant PATCH 403. Retained-cookie logout revocation
  was red/green: `logout-revocation-before.json` has SHA256
  `524c251b78b4b070afcbbb56015cb94a0688911fed97a121edb56674b9fc36cc` and showed
  retained-cookie status 200 after logout where 401 was expected;
  `logout-revocation-after.json` has SHA256
  `5b935911c8cc22f37c5664fb61bce3d2f79cf538f56d3426d7f1817322b74448` and shows
  retained-cookie status 401. Verifier summary:
  `.sisyphus/evidence/verification-resume-20260911/phase-b/session-selection-and-document-count-summary.log`
  SHA256 `f716cb4ff4ab78733872acb58303ed68656b807215e85a65ed80b6dcda31f5cc`.
- Real PostgreSQL document-count proof is green but pre-freeze:
  `/mnt/nvme1tb/.thr-completion-resume-20260911/native-loop/evidence/pg-document-count-proof-20260911T191758Z/proof-report.json`
  has SHA256 `271f70a5e15f5dd3b5f0f8aea298bf89ae6e33c512f20ee80897281c99bc4d56`,
  `passed=true`, all seven assertions true, tenant-A expected counts
  `legacy_doc=1`, `repeat_doc=2`, `second_doc=1` match both list routes,
  tenant-B expected count `tenant_b_doc=1` matches both list routes, no cross-
  tenant document leak flags are true, and rollback left all synthetic table
  counts at zero with total counts unchanged.
- The earlier AuthContext stale `/auth/me` race and later login-network bug are
  both repaired in current source pending final freeze. `dashboard/frontend/src/context/AuthContext.tsx`
  lines 83-134 now catch transport and response-JSON failures, set
  `Connection failed`, clear `isLoading`, reject the login promise, and decrement
  the pending mutation counter in `finally`; lines 137-173 keep logout transport
  failures from clearing the current user and clear loading. The external repro
  test `.sisyphus/evidence/verification-resume-20260911/phase-b/frontend-final-review/AuthContext.login-reject-after-pending-refresh.test.tsx`
  has SHA256 `c45148b644c2ce317adad66ed5cf946119cd9d6db5571a87de7e692e1ed75bc4`.
  Before the fix,
  `.sisyphus/evidence/verification-resume-20260911/phase-b/frontend-final-review/auth-context-login-reject-external.log`
  had SHA256 `413e3592573c22f42ea49a62207dc6eb7b8efd9c0408244136209b7c75dececf`
  and failed with `error` still empty and `loading` still `true`; after the fix,
  `.sisyphus/evidence/verification-resume-20260911/phase-b/frontend-final-review/auth-context-login-reject-external-afterfix.log`
  has SHA256 `f4654a02020340fd1e095470df22f7d6676957ed4ad7ae0dca611dc59631860f`
  and reports `1 passed`. Root's phase-C full frontend test log listed below
  includes `AuthContext.test.tsx` with `8` tests, including fetch rejection,
  JSON rejection, logout transport failure, and 401 detail preservation.
- The earlier TenantContext pending-initial-GET readiness bug is repaired in
  current source pending final freeze: `dashboard/frontend/src/context/TenantContext.tsx`
  has a `markReady` helper used by the persisted mismatch, PATCH success, catch,
  no-tenant, and invalid-tenant paths. The same external harness now passes in
  `.sisyphus/evidence/verification-resume-20260911/phase-b/frontend-final-review/tenant-context-external-rerun.log`
  with SHA256 `612629f540af6182f0918dcd954911220a3b6f485b0b6d37cf9890b69cc1b216`;
  the focused source tests above cover both Auth and Tenant context tests.
- Frontend root phase-C logs supersede earlier 126/140/148-test preparation but
  remain pre-freeze because root has not issued formal NEWFREEZE:
  `/mnt/nvme1tb/.thr-completion-resume-20260911/logs/frontend-phase-c-final-lint.log`
  has SHA256 `0d4695f4da2780a75fa8d28ae5fabe88093b7de3774417c514e2ecd90774e01f`
  and exits cleanly;
  `/mnt/nvme1tb/.thr-completion-resume-20260911/logs/frontend-phase-c-final-test.log`
  has SHA256 `04a73561dbd393749e7903f3af832ddd5c5e1a3b1b051a581f1db3e3197036ba`
  and reports `20 passed` files / `157 passed` tests, including `useMetrics` 2,
  `HistoryPanel` 2, `BidirectionalChat` 2, `AuthContext` 8, and `TenantContext` 7;
  `/mnt/nvme1tb/.thr-completion-resume-20260911/logs/frontend-phase-c-final-build.log`
  has SHA256 `8eb005589125fbfe207d0007f499f864443f6c65e940ed38a3644b96537db27e`
  with successful Vite build. Verifier stale-guard/source review is in
  `.sisyphus/evidence/verification-resume-20260911/phase-b/frontend-final-review/frontend-stale-guards-phase-c-review.log`
  with SHA256 `e6d0f2ecdbbc160fcf1378a55e47832e81f7a470a31e61ab9d4f4928e04bab5e`.
- Current-session route focused evidence is also pre-freeze:
  `/mnt/nvme1tb/.thr-completion-resume-20260911/logs/current-session-route-test.log`
  has SHA256 `e3ee9754be2c72a441e8fc4f03a51f07a0636ec94dfdda0765f548e6cfa218d9`
  and reports `13 passed in 4.01s`; `/mnt/nvme1tb/.thr-completion-resume-20260911/logs/current-session-main-mypy.log`
  has SHA256 `8b24084442c2c2e1eb3b589ab8a77704d0029676c5fc171c935fb14306c6b921`
  and reports `Success: no issues found in 2 source files`.
- Helper/rate-limit read-only audit corrected an earlier reviewer false claim:
  actual no-auth HTTP requests to `/v1/telemetry/gpu`, `/v1/pipelines/export`,
  and `/v1/history` are stopped by `dashboard_rate_limit_middleware` with 401
  before endpoint handlers, not public 200. Source evidence is
  `dashboard/backend/main.py` lines 339-369, 6782-6857, 7769-7787, 8369-8372,
  and 15261-15316. The verifier's earlier focused log
  `.sisyphus/evidence/verification-resume-20260911/phase-b/frontend-final-review/helper-ratelimit-history-focused.log`
  has SHA256 `fc5c8593b08a93ecf177ae40c15bd7dd8b4a06b5c7df420d77e07c73cef9a751`
  and reported `12 passed, 2 failed`; root later fixed the synthetic positive
  harness with authenticated cookie and in-memory limiter injection. Current
  superseding focused evidence is
  `/mnt/nvme1tb/.thr-completion-resume-20260911/logs/dashboard-tenant-final-fixes-test.log`
  SHA256 `959a6dd3f377ed8f9339420f5abe6e51537b729586277e6115eec0284dfb30c8`
  with `60 passed in 9.08s`,
  `/mnt/nvme1tb/.thr-completion-resume-20260911/logs/dashboard-shared-auth-focused.log`
  SHA256 `7e3ac74221d1b2f996aaaba6bd6dd00e1ec499a0feac6f1768f726a8c9247489`
  with `6 passed in 1.86s`, Ruff SHA256
  `82b3e6a6c090a57601d22943bd23fca9218d1031dbe5a7b754092f9a156b4f18`, and
  mypy SHA256 `a9bf5584c342da3601a557c5ad09d1ae353584155df6227c10cee317a42b3535`.
  Full dashboard group evidence is not green yet: current
  `/mnt/nvme1tb/.thr-completion-resume-20260911/logs/backend-phase-c-pre-freeze.log`
  has SHA256 `ee740782f27ebb8afec82f90d745298a04508c0a469526783dff24cb9845dd65`
  and reports `10 failed, 453 passed, 16 skipped` in `test_session_state.py`.
- Broad Ruff without the fixture exclusion still cannot parse the intentionally
  invalid sample file `tests/fixtures/codebase_sample/python_app/src/sample_app/broken.py`.
  Static PASS claims should continue to name the fixture exclusion explicitly.
- Feature inventory evidence is not feature acceptance. The superseded installed
  inventory had `166` records with live evidence and zero missing interfaces,
  but `revision-summary.log` and the installed inventory log showed all `166`
  records at `validation_state=pending`. The current phase-B source needs fresh
  acceptance-state evidence after matrix regeneration.
- The final phase-B verification runner is prepared but intentionally not
  executed until NEWFREEZE: `.sisyphus/evidence/verification-resume-20260911/final-phase-b/run_final_phase_b_verification.sh`.
  It captures source fingerprints before and after optional frontend checks,
  verifies the matrix, reuses root frontend lint/test/build logs by default only after SHA256
  verification, optionally reruns frontend checks with `RUN_FRONTEND_CHECKS=1`,
  optionally rebuilds frontend only when `RUN_FRONTEND_BUILD=1` and then asserts
  dist hashes are unchanged, runs
  Ruff/format/mypy, explicit security-marker tests, explicit OpenAPI export and
  contract checks, focused source tests, all-safe, dashboard, fresh wheel
  build/install outside checkout, exact installed `code_revision()`/
  `schema_revision()` parity against required NEWFREEZE expected values,
  installed live TestClient proof with main DB, identity DB, credentials, and
  tenant document beacons, outside-checkout inventory/tool-schema checks,
  entrypoint checks from the outside cwd, parsed `thr lint --json`, and a
  separate-copy code-revision mutation negative. `bash -n` passes for this
  runner, it now requires all live wheel-test environment values plus
  `EXPECTED_CODE_REVISION` and `EXPECTED_SCHEMA_REVISION` before expensive
  checks, includes `dashboard/htmx` in Ruff paths, snapshots Auth/Tenant/current-
  session/Temporal/OpenAPI files, checks packaged `htmx/static/search.js`, and
  its current SHA256 is
  `cfa50f942e55c74be11b4a290160c59307fda4270331b28165d776bba2e12e46`.
- The earlier live-wheel proof gap was that
  `tests/test_installed_wheel_live.py` could pass UI/auth/OpenAPI checks while
  startup had swallowed an unavailable DB. The current test file now declares a
  six-value live env contract: wheel path, main DB DSN, identity DB DSN,
  credentials JSON, tenant-A document beacon, and tenant-B document beacon. The
  runner validates the five pre-build values before expensive checks and passes
  all six values after the wheel path exists. Wheel execution remains blocked
  until root announces a new freeze.

## Current phase-C NEWFREEZE attempt

Root announced C2 NEWFREEZE with `code_revision=cd8630c4fb5bf7a1f273900eadd8d66d1cc2bc83559519312927558504028ea4` and `schema_revision=abcb6f126eac002de583ad23943e272c042b6ca4ffbe15d458eab92d3afaed34`; `/mnt/nvme1tb/.thr-completion-resume-20260911/freeze-phase-c2.json` has SHA256 `9bf664add44d46e262c065ca185a7815936143b65dd44d6c8d46b2fa9a7dc2b6`. The verifier runner and launcher for this attempt are `.sisyphus/evidence/verification-resume-20260911/final-phase-b/run_final_phase_b_verification.sh` (SHA256 `cfa50f942e55c74be11b4a290160c59307fda4270331b28165d776bba2e12e46`) and `.sisyphus/evidence/verification-resume-20260911/final-phase-b/run_phase_c_from_launcher.py` (SHA256 `d525a0467cd4f274ca949b62a66b3d5a79972a941091850d95dd68c317f13061`).

Attempt 7 on the C2 freeze passed the source and broad verification gates before package-live validation: matrix `--check`, SHA-guarded frontend lint/test/build log reuse, Ruff check, Ruff format check, mypy, explicit security-marker tests, OpenAPI export/contract check, OpenAPI contract tests, focused source tests, all-safe, dashboard group, wheel build, and outside-venv install. The key fresh logs are:

| C2 check | Evidence | Result |
| --- | --- | --- |
| Matrix `--check` | `.sisyphus/evidence/verification-resume-20260911/final-phase-b/feature-matrix-check-final.log` SHA256 `b545a1d464effd426c21f4409e266a1b852841bac8d73866f3699867ae8690c3` | PASS: `Feature inventory and Markdown match the current source` |
| Ruff check | `.sisyphus/evidence/verification-resume-20260911/final-phase-b/ruff-check-final.log` SHA256 `82b3e6a6c090a57601d22943bd23fca9218d1031dbe5a7b754092f9a156b4f18` | PASS: `All checks passed!` |
| Ruff format check | `.sisyphus/evidence/verification-resume-20260911/final-phase-b/ruff-format-final.log` SHA256 `943f95664120e80a29b66d6998a585a9c4dc7c96e8ec97955b85218a4279f29e` | PASS: `684 files already formatted` |
| Mypy | `.sisyphus/evidence/verification-resume-20260911/final-phase-b/mypy-final.log` SHA256 `b42bba173fb623799cb772551f792b8bb48ed7d38b19bc53febf8685e1a489c3` | PASS: `Success: no issues found in 330 source files` |
| Security marker | `.sisyphus/evidence/verification-resume-20260911/final-phase-b/security-marker-final.log` SHA256 `ffb424906d31f29e27e04cf52e08e5b53a276711294ae89cd988afc3fe1c2dd5` | PASS: `64 passed, 2 skipped, 4263 deselected in 6.31s` |
| OpenAPI export/contract check | `.sisyphus/evidence/verification-resume-20260911/final-phase-b/openapi-export-check-final.log` SHA256 `202b3b00f23ff4251010afb18b2e18b7f426e775336fa4d19c5918553692e2af` | PASS: `OpenAPI v1 contract check passed` |
| OpenAPI contract tests | `.sisyphus/evidence/verification-resume-20260911/final-phase-b/openapi-contract-tests-final.log` SHA256 `29b384337dbcc625ad6a66f913f68e8f1314497d6be5eda1cf6b2a571044d16f` | PASS: `18 passed in 2.42s` |
| Focused source tests | `.sisyphus/evidence/verification-resume-20260911/final-phase-b/focused-source-final.log` SHA256 `26d61350a64ce4c6043b48b5b2b6aa1d5c328c747cf31738582689178eb16a06` | PASS: `204 passed, 3 skipped in 44.83s` |
| All-safe | `.sisyphus/evidence/verification-resume-20260911/final-phase-b/all-safe-final.log` SHA256 `9c646129b7f3aca6c55cf6478ec367140a808e26003bee8c939c75254d205709` | PASS: `3479 passed, 30 skipped, 339 deselected in 110.67s` |
| Dashboard group | `.sisyphus/evidence/verification-resume-20260911/final-phase-b/dashboard-final.log` SHA256 `c29f4d37bfe78a1962572facbb5a4e2176e2b03be7676f184d8c10943e403d5a` | PASS: `465 passed, 16 skipped in 69.18s` |

The fresh stop gate is the installed-wheel live TestClient check, not matrix staleness or all-safe. `.sisyphus/evidence/verification-resume-20260911/final-phase-b/installed-wheel-live-final.log` has SHA256 `8ca93cdfe30566f8f3b6c2730b9e9170bf7c94d2464885ab75fcd3dce10c4542` and reports `1 failed, 2 passed in 6.29s`. The failed test is `tests/test_installed_wheel_live.py::test_installed_dashboard_and_resources`; the installed wheel subprocess reaches `/htmx/?tenant_id=...` and fails in installed `dashboard/htmx/routes.py:167` at `templates.TemplateResponse(...)` with `TypeError: unhashable type: 'dict'`. The assertion surface is `tests/test_installed_wheel_live.py:267`, where the subprocess return code is expected to be zero.

The C2 wheel was built and installed before the live failure. Its evidence directory is `.sisyphus/evidence/verification-resume-20260911/final-phase-b/wheel-20260911T202449Z`; `wheel.sha256` records `db7a67a3aef764cbd18d4a2f8877dabdfe31b264c03c73371f6849a17c2e1f17`, and `wheel.stat` records size `2117570`. Because the installed live check failed, downstream installed outside inventory/tool-schema verification, entrypoint checks, installed `thr lint --json`, the mutation-negative copy proof, and final manifest generation were not reached.

Preserved C2 failure artifacts: `.sisyphus/evidence/verification-resume-20260911/final-phase-b/installed-wheel-live-attempt7-c2-fail.log` (SHA256 `8ca93cdfe30566f8f3b6c2730b9e9170bf7c94d2464885ab75fcd3dce10c4542`), `.sisyphus/evidence/verification-resume-20260911/final-phase-b/phase-c-runner-attempt7-c2-installed-live-fail-summary.json` (SHA256 `dd6570f9ca4b1763aebf83e3a2e8dde3f9e40b08ae8cb09fcae3fdfc108b9478`), and `.sisyphus/evidence/verification-resume-20260911/final-phase-b/phase-c-attempt7-installed-wheel-live-fail-summary.json` (SHA256 `939eec8fe9928767e0e02bac080207970c08778fec1b777fc1fe68fe68cb5b51`).

Post-C2 package-resume preparation is recorded separately because root fixed the HTMX `TemplateResponse` call sites after this failure and then held for a later C4 frontend freeze. Root's focused HTMX compatibility evidence is `/mnt/nvme1tb/.thr-completion-resume-20260911/logs/htmx-template-compat-before.log` (SHA256 `0d58db43122a737fd4fd4b1ce8b8752a1b76a999b38c1083205fee5a04c50bdf`, `3 failed, 10 deselected in 0.75s`) and `/mnt/nvme1tb/.thr-completion-resume-20260911/logs/htmx-template-compat-after.log` (SHA256 `b7819626b9e8c2283fdc2a47754064f012f265920c0c5bf7005751698bbc8186`, `13 passed in 1.17s`). The verifier did not run a C3 wheel because C4 frontend changes were still pending.

A resumable package-only verification stage is prepared at `.sisyphus/evidence/verification-resume-20260911/final-phase-b/run_package_resume_after_freeze.sh` (SHA256 `ae6331f42fe21968d36002d70a981d0703f57712888d2c09849b641a74a25430`) with launcher wrapper `.sisyphus/evidence/verification-resume-20260911/final-phase-b/run_package_resume_from_launcher.py` (SHA256 `b411809c027868f1919baf553d93ed1f3bbab9b273ba45327fb4c5a40548a952`). Its prep summary is `.sisyphus/evidence/verification-resume-20260911/final-phase-b/package-resume-prep-summary.json` (SHA256 `fe5a771938df2d31c5988e2be9ebba549c12caff892c1025bc8989e45a2eac70`). This runner records C2 all-safe/dashboard/security/OpenAPI logs as previous-bound evidence only, then requires the future freeze path and expected code/schema before current package checks, targeted HTMX/frontend checks, fresh wheel build/install, installed live TestClient, installed inventory/tool-schema parity, entrypoints, installed `thr lint --json`, mutation-negative copy proof, and a new manifest.

## Historical evidence retained

| Check | Evidence | Result |
| --- | --- | --- |
| Sept 8 all-safe | `.sisyphus/evidence/completion-final-v12-20260908/all-safe.log` | HISTORICAL PASS: `3376 passed, 30 skipped, 334 deselected in 309.22s` |
| Sept 8 dashboard before Task 14 fix | `.sisyphus/evidence/completion-final-v12-20260908/dashboard.log` | HISTORICAL FAIL: `1 failed, 413 passed, 16 skipped in 60.03s` |
| Sept 8 wheel v13 outside-checkout proof | `.sisyphus/evidence/wheel-final-v13-20260908/` | HISTORICAL PASS: wheel built, installed outside checkout, and exposed `thr`, `thr-dashboard`, `thr-mcp` for that older snapshot |

## Evidence manifest

The superseded `156c6251...` checkpoint manifest remains at
`.sisyphus/evidence/verification-resume-20260911/final-freeze/final-evidence-manifest.tsv`.
It has `34` lines including header, with byte counts, SHA256 hashes, and mtimes
for those verifier artifacts, but it is not the current final manifest because
installed `code_revision()` parity failed for that checkpoint.

Current phase-B prep additions are summarized in
`.sisyphus/evidence/verification-resume-20260911/phase-b/new-root-evidence-summary.log`
(SHA256 `7b807fa78244b2ecc3809e3fdc3dc0056485e04f809bc910a81f430b2514e39d`)
and the phase-C attempted final runner is
`.sisyphus/evidence/verification-resume-20260911/final-phase-b/run_final_phase_b_verification.sh`
(SHA256 `cfa50f942e55c74be11b4a290160c59307fda4270331b28165d776bba2e12e46`).
The current C2 failure summary is
`.sisyphus/evidence/verification-resume-20260911/final-phase-b/phase-c-attempt7-installed-wheel-live-fail-summary.json`
(SHA256 `939eec8fe9928767e0e02bac080207970c08778fec1b777fc1fe68fe68cb5b51`).
The package-resume preparation summary is
`.sisyphus/evidence/verification-resume-20260911/final-phase-b/package-resume-prep-summary.json`
(SHA256 `fe5a771938df2d31c5988e2be9ebba549c12caff892c1025bc8989e45a2eac70`).
A passing final manifest will be produced only after the installed-wheel live failure is resolved and a current-freeze package runner completes.

## Current C4 package-resume verification

Root announced C4 with `code_revision=7b7f56e340075d1448f6b161da8e5566bd13bf177a300c71e42a252cc8e705a7` and `schema_revision=abcb6f126eac002de583ad23943e272c042b6ca4ffbe15d458eab92d3afaed34` in `/mnt/nvme1tb/.thr-completion-resume-20260911/freeze-phase-c4.json`. The package-resume runner completed with return code `0`; summary artifact: `.sisyphus/evidence/verification-resume-20260911/final-phase-b/package-resume/package-resume-c4-pass-summary.json` (SHA256 `844756c07f27209fa28075a025c32cbb65fc7e8961589c7c355d54133f4cf0fe`). Runner script after external-only verifier fixes: `.sisyphus/evidence/verification-resume-20260911/final-phase-b/run_package_resume_after_freeze.sh` (SHA256 `a51cd29a091e285a79ebb80ce1e82b4e68bf7a3dd28850426b649cfcf687b643`). Launcher: `.sisyphus/evidence/verification-resume-20260911/final-phase-b/run_package_resume_from_launcher.py` (SHA256 `b411809c027868f1919baf553d93ed1f3bbab9b273ba45327fb4c5a40548a952`).

Current C4 run directory: `.sisyphus/evidence/verification-resume-20260911/final-phase-b/package-resume/run-20260911T210338Z`. Key results:

| C4 package check | Evidence | Result |
| --- | --- | --- |
| Freeze binding | `freeze-assert.json` (SHA256 `b815c3073f1cd3613422c0afe8534d056b84ceecbf7d54aa1efeec193f1fbe28`) | PASS: C4 code/schema match the announced freeze |
| Matrix check | `feature-matrix-check.log` (SHA256 `b545a1d464effd426c21f4409e266a1b852841bac8d73866f3699867ae8690c3`) | PASS: `Feature inventory and Markdown match the current source` |
| Targeted HTMX backend regression | `targeted-htmx-backend.log` (SHA256 `13e784483dd7ece956faac4c7a6c487761c6d73601c5fad78e0ac08efbed5d86`) | PASS: `17 passed in 1.58s` |
| Targeted frontend regressions | `frontend-targeted-tests.log` (SHA256 `fa397e2b13f53b27e3bbef0b3d8dfad79896a659b065d4287d779c40ccbc3c02`) | PASS: 5 files / 25 tests passed |
| Frontend lint/build | `frontend-targeted-lint.log` (SHA256 `0d4695f4da2780a75fa8d28ae5fabe88093b7de3774417c514e2ecd90774e01f`) and `frontend-build.log` (SHA256 `89c4809f4571db4a98614a0509b408e8a3af5776f7d3aaaadf75f919309a9647`) | PASS |
| Fresh installed wheel live TestClient | `installed-wheel-live.log` (SHA256 `802ad2015c18bc2ea7ec1ba9fbead2c8e42e7cb99407bedd5e4bf142b0c010d7`) | PASS: installed wheel tests `3 passed in 5.98s` |
| Installed inventory/tool schemas | `installed-inventory-tool-schema-revision.log` (SHA256 `c4ab3a75fa7ebdfff959df197ec7590a8e8b3b3886e43845278ee453da422bb2`) | PASS: installed code/schema match C4, `257` runtime digests, `139` dashboard digests, `166` feature records, all records pending, `33` schema candidates over `11` tools |
| Installed governance lint | `installed-thr-lint-json-assert.log` (SHA256 `732f94bec21200e22e771c3ee58015dee6cc7264ce6400d77ce566e64761a642`) | PASS: `status=pass`, `finding_count=0`, `tool_schema_checked_count=33` |
| Installed entrypoints | `entrypoint-thr-help.log`, `entrypoint-thr-dashboard-help.log`, `entrypoint-thr-mcp-help.log` | PASS: all help commands executed outside checkout |
| Mutation-negative fingerprint copy | `mutation-negative-copy.log` (SHA256 `dcb93f5ef3cbf46404c4998931f56ae56638d2b0232a09a71e5f51c816b71cb4`) | PASS: changing copied installed `triple_hybrid_rag/config.py` changed `code_revision()` from C4 to `31b45865a7e8de61a7776b33b97bbdcce905ba4f3c38c07f0b96a14b2c6f5875` |

The C4 runner intentionally reuses C2 all-safe/dashboard/security/OpenAPI logs only as previous-bound evidence, because those logs are tied to `code_revision=cd8630c4...`, not C4. The current C4 package proof does not replace a full current-freeze broad-suite rerun.


## ID45 draft release-test adaptation

The ID45 release-test preparation is draft-only and is not feature acceptance or publication. Adapted files live under `draft/release-tests/` and import normal overlay modules from a disposable outside copy built by `/mnt/nvme1tb/.thr-completion-resume-20260911/id45-next-wave/draft/build_overlay.py`; no product source/test files were modified by this verifier lane. Summary artifact: `.sisyphus/evidence/verification-resume-20260911/id45-release-tests/release-tests-summary.json` (SHA256 `e2b1f0cb66ba57fa6960fd4d8e1843977b3d3e2e70550f665b66b0ab9ce8b15a`).

| ID45 draft check | Evidence | Result |
| --- | --- | --- |
| Draft pytest suite | `.sisyphus/evidence/verification-resume-20260911/id45-release-tests/pytest-release-tests-no-block-network.log` (SHA256 `5277d0f73e3fbcf297683cbadb72258e22bea685ce3a174e3b6ee772a5c0af10`) | PASS: disposable overlay built with `42` candidate files; `90 passed in 3.79s` |
| Draft ruff check | `.sisyphus/evidence/verification-resume-20260911/id45-release-tests/ruff-check-release-tests.log` (SHA256 `82b3e6a6c090a57601d22943bd23fca9218d1031dbe5a7b754092f9a156b4f18`) | PASS: `All checks passed!` |
| Draft ruff format check | `.sisyphus/evidence/verification-resume-20260911/id45-release-tests/ruff-format-release-tests.log` (SHA256 `f114d83b30c5c657ee43a847a45bafccaea255d82673feb87c26d252c61e29c1`) | PASS: `5 files already formatted` |

`--block-network` was not used for this draft-only pytest command because that option is registered by the repository `tests/conftest.py` and is not available when collecting only `draft/release-tests/`. The adapted tests use fake/local overlay objects and do not call providers or external services.

## ID45 corrected external root-shared contract/docs adaptation

The authoritative ID45 draft adaptation path is external to the product checkout: `/mnt/nvme1tb/.thr-completion-resume-20260911/id45-next-wave/draft`. The earlier repo-local `draft/release-tests/` evidence is retained above as historical draft evidence, but root corrected the target path before integration review. This verifier lane updated only external draft tests/docs plus the external copied `test_graph_write_runtime.py`; no packaged product source, product tests, migrations, or build files were edited by this verifier lane.

Summary artifact: `.sisyphus/evidence/verification-resume-20260911/id45-release-tests/root-shared-contracts-summary.json` (SHA256 `4b22a6d0da7b9b72553c3382797ab45fab01bde8809dec1d00e4a4c117bf5fe7`). The edited external files and hashes are recorded there.

| Corrected ID45 external check | Evidence | Result |
| --- | --- | --- |
| External Ruff check | `.sisyphus/evidence/verification-resume-20260911/id45-release-tests/ruff-check-external-owned.log` (SHA256 `82b3e6a6c090a57601d22943bd23fca9218d1031dbe5a7b754092f9a156b4f18`) | PASS: `All checks passed!` |
| External Ruff format check | `.sisyphus/evidence/verification-resume-20260911/id45-release-tests/ruff-format-check-external-owned.log` (SHA256 `eee76f865de5a9f2456950f710ae5d5f9b5bd0ea02aa54f614c5eed6642a0bfd`) | PASS: `3 files already formatted`; one external draft file was formatted first in `ruff-format-external-owned-apply.log` |
| Runtime release-test cleanup | `.sisyphus/evidence/verification-resume-20260911/id45-release-tests/runtime-release-test-graph-write.log` (SHA256 `04a6d41b09153c524eaf07645c42f7024de10de0ffe4420edfd201b5227bc509`) | PASS: fresh disposable overlay with `51` candidate files; `16 passed in 0.67s` |
| Root-shared focused contracts after formatting | `.sisyphus/evidence/verification-resume-20260911/id45-release-tests/root-shared-contracts-final.log` (SHA256 `857259b7a0038a800e1fe4f8b0e4899284b50bb359e638e14ff287b14771d3f9`) | PASS: fresh disposable overlay with `51` candidate files; `50 passed in 34.73s` |
| Earlier combined root-shared run | `.sisyphus/evidence/verification-resume-20260911/id45-release-tests/root-shared-contracts.log` (SHA256 `02a8a9aad4e74537d3df755374408d6b8db3be3e3a5f36d14d670aa34985d74a`) | PASS: `61 passed in 36.74s`; this predates a formatting-only change, so it is preserved as broader evidence rather than the current focused post-format count |

The corrected tests now assert ID45 as `IMPLEMENTED_GATED` behind `rag_graph_write_queue_enabled`, use the dedicated `eval.graph_write_serialization.serialization_quality` gate, keep acceptance/published status pending, and assert V014 `graph_write_queue` durability/RLS/schema/grant compatibility. The external `test_graph_write_runtime.py` no longer rewrites `CAPABILITY_REGISTRY` or replaces the runtime config with a synthetic `DraftConfig`; it uses `RAGConfig(_env_file=None, rag_graph_write_queue_enabled=True)` with local fake DB/migration/binding seams for draft execution. Excluded features 74 and 130 remain unrelated and are not promoted by this draft work.
