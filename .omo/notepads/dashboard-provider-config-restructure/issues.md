# Issues

## 2026-05-08 Task: start-work
- Plan file had a corrupted Task 12 duplicate block and stale Task 4/Task 6 wording; corrected before delegation.

## 2026-05-08 Task: provider-workbench-llm-wizard
- Initial evidence append commands were run from the repository root while invoking `npm`, producing ENOENT entries before successful reruns from `dashboard/frontend`; the evidence files now include both the failed attempt and the passing rerun output.
- `lsp_diagnostics` reports existing Biome `noDescendingSpecificity` warnings in `dashboard/frontend/src/index.css` around global typography/form selectors; TypeScript/TSX changed files are clean and the build passes.

## 2026-05-08 Task: integration-hardening-regression-matrix
- Focused ruff initially failed on `tests/test_dashboard_config.py` for import spacing and constant-attribute `getattr`; fixed with a minimal lint-only edit and reran focused ruff plus the related pytest command successfully.
- Additional `ruff format --check tests/test_dashboard_config.py` caught wrapping needed around the edited `cast(...)` call; applied the formatter-equivalent wrap and reran format, focused ruff, related pytest, and LSP diagnostics successfully.
- The first optional real-backend smoke availability probe used `python`, which is not on PATH in this environment; reran with `uv run python` and recorded the corrected availability result.
- Optional real-backend smoke was skipped because the dashboard backend was not reachable on `127.0.0.1:8009`; PostgreSQL was reachable on `127.0.0.1:54332`.

## 2026-05-08 Task: final-verification-f1-plan-compliance-audit
- Blocking stale-readiness gap remains for no-key LLM profiles: `_patch_llm_profile` clears readiness on display-name-only edits whenever `has_api_key=false` and `provider_type != "local_vrag"`, so an Ollama profile with fresh cached readiness would be invalidated despite no readiness-relevant change.

## 2026-05-08 Task: final-wave-code-quality-review
- Blocking review concern: `POST /v1/llm-profiles` and `PATCH /v1/llm-profiles/{profile_id}` still accept `is_active` and can set a tenant profile active without going through the freshness/readiness-gated activate route, which violates the documented activation contract and is not covered by focused tests.

## 2026-05-08 Task: scope-fidelity-f4
- Blocking scope fidelity concern: generic provider diagnostics/config paths expose partial API-key previews via `_mask_secret`, and focused tests assert partial redaction strings; the plan guardrail requires no raw or partial secret previews in API responses or test evidence.

## 2026-05-08 Task: code-quality-review-after-remediation
- Blocking review concern: frontend deactivate still sends `PATCH /v1/llm-profiles/{id}` with `is_active=false`, but backend PATCH now treats `is_active` as non-authoritative and preserves active state; the mocked frontend test forces `is_active=true` on PATCH and does not catch the mismatch.

## 2026-05-08 Task: scope-fidelity-f4-after-remediation
- Blocking scope fidelity concern: generic provider diagnostics code now returns full `<redacted>` secrets, but `dashboard/backend/tests/test_provider_config_api.py` still asserts partial secret previews (`startswith("jina")` and `"..." in api_key`) in provider config tests. The targeted provider redaction guardrail tests fail until those assertions are updated to the no-partial-secret contract.

## 2026-05-08 Task: f2-code-quality-review-after-remediation
- Blocking review concern: `dashboard/backend/tests/test_provider_config_api.py` still asserts partial API-key previews with `startswith("jina")` and `"..."`, but `dashboard/backend/main.py` now returns full `<redacted>` masking. The focused redaction test fails and must be updated to assert full redaction/no partial prefix or suffix.

## 2026-05-08 Task: real-manual-qa-f3-lifecycle-route-rerun
- Fresh mocked Playwright QA now confirms the UI calls `POST /v1/llm-profiles/{id}/deactivate`, but the mocked contract fixture still only handles deactivate through `PATCH /v1/llm-profiles/{id}` with `{is_active:false}`; `npm run test:e2e:mocked-contract` fails with `Unhandled fake route /v1/llm-profiles/llm-profile-task-11/deactivate` at the deactivate assertion.

## 2026-05-08 Task: provider-config-secret-redaction-regression
- Provider-config tests had stale partial-preview expectations (`startswith("jina")` and `"..."`) after the backend redaction remediation. Updated the assertions to require exact `<redacted>` values and to exclude raw Jina key material from rendered payloads.

## 2026-05-08 Task: final-verification-f1-plan-compliance-rerun
- Blocking plan-compliance concern: `dashboard/frontend/e2e/task34-mocked-dashboard-contract.spec.ts` still returns a partial API-key placeholder (`api_key: 'loca...alue'`) in the mocked `/v1/providers/config` read payload. The full no-partial-secret guardrail requires mocked read contracts to use full redaction or boolean secret status only.
