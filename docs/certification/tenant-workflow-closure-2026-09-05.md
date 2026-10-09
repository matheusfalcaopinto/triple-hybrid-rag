# Tenant workflow closure — 2026-09-05

## Scope and status

This is a follow-up to the timestamped
[current-source review](current-source-review-2026-09-05.md), not a replacement
for its broader release assessment. The bounded tenant source repairs below
are implemented and the final full-frontend gate passed **49/49**. The
project-wide goal remains open.

The tested worktree includes extensive pre-existing and untracked changes.
Nothing in this report attributes that entire diff to this tenant slice.
No dependencies were added, no repository publishing changes were made, and
no real provider calls, CRM writes or deployments were performed.

## Repairs and simplifications

- `frontend/frontend-mookup/src/components/Layout.tsx`, `src/styles.css`:
  native multi-membership selector, explicit selected role, Refresh access,
  confirmation/cancellation, mutation-pending guards and focus handling.
- `src/App.tsx`, `src/contexts/AuthContext.tsx`: canonical membership selection,
  authorized persistence/fallback, workspace remount, query reset, stale auth
  response guards and refreshed role/revocation handling. Refresh checks pending
  writes both before requesting `/auth/me` and when its response arrives.
- `src/api/hooks/use{Agents,Calls,Campaigns}.ts`: selected-tenant cache keys and
  resource-owner checks for detail and child queries. These are UI ownership
  guards; backend account/tenant authorization remains the security boundary.
- `src/api/hooks/useSSE.ts`: stale callback/connection ownership and existing
  bounded reconnect handling follow the selected workspace.
- `src/pages/calls/CallDetails.tsx`, `src/pages/reports/ReportsExport.tsx`:
  stale direct-download completions cannot create an object URL or click a
  download link after leaving their page/resource/tenant.
- `src/api/client.ts`, `src/api/services/{calls,reports}.ts`: JSON and Blob
  requests share the sending-token 401 ownership rule. Two duplicated raw
  authenticated download fetch paths were removed in favor of `getBlob`.
- `src/pages/agents/AgentCreate.tsx`: admin/superuser create permissions match
  the backend; viewers/operators receive a read-only explanation.
- `src/pages/establishments/EstablishmentNew.tsx`: successful creation refreshes
  authoritative memberships without silently switching an existing workspace.
  A failed refresh offers a GET-only retry, never a duplicate create request;
  creation errors retain input and stale completions cannot navigate after
  unmount.

Source paths in this list are relative to `frontend/frontend-mookup/` unless
the full prefix is shown. `DESIGN.md` records the conservative native-control,
discard-confirmation, local-media-only and recovery contract. No redesign or
new UI dependency was introduced.

## Verification

| Gate | Result | Boundary |
| --- | --- | --- |
| API client and service regressions | 12 passed | Executed transpiled source with controlled fetch/storage |
| Frontend static tests | 24 passed | Source contracts, also included in the full suite |
| Auth/SSE + creation + download browser tests | 7 passed | Actual rendered hooks/pages with controlled API/media, not live services |
| TypeScript + production build | Passed | Installed local frontend environment |
| Root/backend lint and typing | All four passed | `scripts/verify_p0_p1.sh static` |
| Focused backend tests | 61 passed | Account, reports, dashboard, call security and internal tools |
| Focused root tests | 57 passed | Call lifecycle, knowledge facade, runtime security, recording |
| Full frontend / real API product smoke | 49 passed, 0 failed | Isolated migrated/seeded backend, production frontend, controlled external services |

Fresh red-to-green evidence includes the refresh-finishes-during-write race and
current/stale-token Blob authentication and plain-text HTTP error handling.
The previous product runs reproduced
the missing viewer create guard; those failures are not counted as a green
product result. A separate attempted browser run timed out waiting for the
shared browser lock, which is harness scheduling evidence, not a source defect.
The first final-suite attempt was 48/49: the new held-response test waited for
the request it was deliberately holding. Removing that contradictory wait
made the unchanged source pass the complete rerun; strict browser, HTTP and
per-transition SSE diagnostics were not relaxed. The final suite took 43.25s;
its real-API smoke took 26.36s.

The product smoke establishes same-account admin-in-A/viewer-in-B data and
permission behavior, confirmation cancel/accept, real keyboard switching,
membership refresh after UI creation, persistence/invalid-ID fallback, old
detail rejection, a genuine held A response delivered after B is visible,
and mutation-pending switching denial. Existing operational, publication,
API-key, import/export and reporting checks also pass.

The tested frontend source/test fingerprint is
`5c6e63a01133d99a4ac0a472230607b40fa6d1cce089c815385cbade161cd2c1`.
It is SHA-256 of the sorted `sha256sum` manifest from
`rg --files frontend/frontend-mookup/src frontend/frontend-mookup/tests`, not a
release commit or a hash of the entire dirty worktree.

The new `tests/establishmentCreate.browser.*` and `tests/tenantDownloads.browser.*`
fixtures explicitly identify their controlled API mode. They cover creation
failure/retry/duplicate/unmount and stale/live CSV/recording completion. They do
not certify real audio, microphones, TURN or provider-media teardown.

Browser runtime for this pass: Chromium 139.0.7249.0, with
`PLAYWRIGHT_MODULE_PATH=/usr/local/lib/node_modules/playwright` and
`CHROME_EXECUTABLE_PATH=/usr/local/lib/node_modules/chromium/lib/chromium/chrome-linux/chrome`.
Test temporary files were directed to the NVMe workspace because the root
partition was nearly full. Existing Python dependency deprecation warnings and
Ruff configuration deprecation warnings remain; tests passed despite them.

## Independent review and visual evidence

The independent code reviewer found no remaining actionable source finding in
the bounded latest delta (COMMENT; project TSC used because the optional LSP
transport was unavailable). The architect returned CLEAR for this slice.
Neither reviewed a deployment or certified production operation.

The first visual-verdict scored 93/100 against the existing dashboard baseline
at 390/768/1440px. The selector adds header height, with long native-option text
truncated inside the control and the role displayed separately. Slate/indigo
tokens and card/navigation hierarchy remain unchanged. The second verdict
scored 94/100 for the rendered viewer read-only state. Final geometry checks
cover 13 route/tenant states at three widths (39 checks), with zero document
overflow. This does not establish whole-product accessibility compliance.
Evidence is under `.omx/tenant-tests.aTpiBE/{before,after-tenant,final-tenant}/`
and the machine-readable verdict is `.omx/state/tenant-switch/ralph-progress.json`.

The final measured entry/static-import closure is 249,254 bytes across two
initial JS files, with no eagerly loaded operational pages. Total JS is
790,348 bytes across 52 chunks. The entry closure is larger than the previous
236,827-byte checkpoint, so this slice is not claimed as a bundle optimization.

## Remaining project-wide gates

- Complete membership administration and choose the supported first-launch
  provisioning, invitation and recovery contract. Stored invitations are not
  delivered/accepted invitations.
- Capture a reviewable dependency-locked release, resolve the intended Git
  destination, and make all package/integration gates mandatory in CI.
- Decide the support/removal boundary for the root compatibility runtime;
  the review's WhatsApp/context/outbound findings remain outside this slice.
- Obtain authorized deployed provider/media/CRM, representative migration and
  rollback, campaign/load and operational readiness evidence.

The [remaining backlog](../remaining-backlog.md) and
[readiness matrix](p1-readiness-matrix.md) remain authoritative for those gates.
