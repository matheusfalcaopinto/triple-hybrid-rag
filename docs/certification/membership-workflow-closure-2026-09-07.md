# Membership workflow closure — 2026-09-07

Status: supported membership workflow implemented and verified locally; aggregate
project completion, onboarding and live/release certification remain open.

## Delivered contract

- A lazy-loaded `/establishments/:id/members` page lists actual tenant roles and
  provides admin/superuser add, explicit role-save and confirmed removal actions.
  Ordinary users cannot read or write members when the route tenant differs from
  their selected workspace. Global superusers, including accounts with zero
  memberships, may administer another valid tenant after its identity loads under
  an explicit Global administration banner; no workspace or membership is synthesized.
- Establishment directory/overview are account-wide authorized discovery surfaces.
  Viewing an overview does not switch the workspace. Operational resource details
  remain workspace-bound.
- Frontend calls use `/establishments/{id}/users`, not stale `/members` endpoints.
  Roles are exactly `admin`, `operator`, `viewer`; user IDs identify role/removal
  targets. Member list responses now include tenant ID and role.
- Existing accounts join immediately. Unknown emails create pending records;
  the interface explicitly says that no email is sent and acceptance is unavailable.
- Self-demotion/removal refreshes authoritative `/auth/me` access. Failed refresh
  pauses member writes and exposes GET-only retry without repeating the change.
  The current-user response now explicitly includes the global superuser flag.
- All membership writes share the tenant-row lock and post-lock authorization
  check. Last-admin protection applies to demotion and removal, including concurrent
  operations. Removing a membership preserves the account and other memberships,
  and clears the removed default-tenant reference where applicable.
- The database enforces one membership per tenant/account. Historical duplicates
  block migration without deleting rows or advancing the PostgreSQL revision.
  See the [upgrade preflight](../runbooks/membership-uniqueness-upgrade.md).

## Verification evidence

Fresh commands used existing local environments and isolated disposable fixtures.
Browser temporary data stayed on the NVMe workspace. No provider calls, real
membership edits, production migration, deployment, commit or push occurred.

| Check | Current result |
| --- | --- |
| Full frontend `npm test`, final source/test snapshot | **51 passed**, 49.11s; Chromium **139.0.7249.0** |
| Actual production-bundle/local-API browser smoke | Passed, 29.43s; dedicated tenant role/remove/re-add readback, other-tenant preservation, pending-record semantics and viewer controls |
| Rendered membership fixture | Passed; controlled API failures, cancelled confirmations, last-admin conflicts, global superuser with zero memberships and unchanged workspace, and own-access recovery |
| Final account contracts + auth tests | **40 passed**, 18.32s; includes real-ASGI zero-membership superuser list/add/role/remove and account-preservation regression |
| Opt-in account + migration PostgreSQL suite after added checks | **11 passed**, 46.22s; 10 real PostgreSQL tests plus offline SQL rendering |
| Root verification target | **300 passed / 4 Docker-gated skips**, contract hashes and diff hygiene passed; tool validator reported no schema issues (not a live tool certification) |
| Root/backend Ruff and Mypy | Passed: 52 root and 99 backend source files |
| Frontend TypeScript and production build | Passed |
| Full backend suite before final test-only additions | **395 passed / 33 opt-in integration skips**, 208.86s; collected before three PG-only cases and the zero-membership superuser test, separately executed in the final PG and focused runs |
| Independent architecture review | **CLEAR**; pending-invitation duplication remains a disclosed non-blocking rough edge |
| Independent code review | **APPROVE**, zero remaining findings across 16 bounded source/spec/test files; final source passed the global-admin re-review |
| Combined bounded-patch verdict | **APPROVE** (code APPROVE + architecture CLEAR), not whole-project release approval |

The opt-in PostgreSQL checks prove concurrent additions create one membership,
stale administrators cannot add/change/remove after waiting, concurrent removal
and demotion leave one administrator, legacy duplicate rows survive rejected
upgrade, direct duplicate insertion fails after upgrade, and existing migration
conversion behavior remains valid. The earlier storage-related PG failure is
superseded by this fresh successful run, not silently treated as a code failure.

Frontend source/test SHA-256 aggregate was unchanged across the final full frontend
run: `4af6ccbbdfc274538dd2f6f873f1b1ced690ccd2e30f76bd24e14cb539158a39`.
Reproduce from the repository root with
`rg --files frontend/frontend-mookup/src frontend/frontend-mookup/tests | LC_ALL=C sort | xargs sha256sum | sha256sum`.
No test-owned PostgreSQL containers, browser test processes or test API servers
remained after verification. Unrelated application containers were left untouched.

## Visual and bundle evidence

The design skill kept the page within existing dark cards, spacing, native controls
and English operational labels. Visual-verdict reinspection scored **94/100**
(pass), using the existing dashboard as the style reference. The real-API smoke
measured **15 route/tenant states × 3 widths = 45 checks**, with no document/main
overflow or root clipping. Lead kanban columns still scroll inside their own
region; off-viewport columns are not claimed to fit without scrolling.

Artifacts: `.omx/tenant-tests.aTpiBE/membership-final-review-product/measurements.json` and
`members-admin-{390,768,1440}.png`, `members-viewer-{390,768,1440}.png` in that folder.
Styled controlled-API global-admin page captures are in
`.omx/tenant-tests.aTpiBE/membership-styled-final-fixture/membership-global-admin-{390,768,1440}.png`.
All three pass document-width assertions. These fixture images intentionally omit
the app shell and do not replace real-API integration evidence. The initial fixture
captures omitted CSS; corrected captures use the actual application stylesheet.
The persisted verdict is `.omx/state/membership-admin/ralph-progress.json`.

Production static-entry closure: **249,466 bytes**; total JS **799,116 bytes** in
53 chunks, with no eager operational-page modules. This is a small increase from
the tenant-only build, not a performance improvement claim.

## Changed areas and simplifications

- Backend: users router, auth schemas/current-user route, membership model and
  `3c4d5e6f7a8b` migration; account, auth, PostgreSQL and migration tests.
- Frontend: shared role types, establishment service/hooks, new `EstablishmentMembers.tsx`,
  route and detail-page navigation/scope disclosure; API client contract test, dedicated member fixture
  and real product-browser membership scenarios.
- Replaced nonexistent endpoint/role/response assumptions with canonical types;
  reused one backend lock/recheck helper and existing frontend UI/query patterns.
  No dependency or design-system additions.

## Remaining requirements and risks

- Pending invitation records are not onboarding: delivery, acceptance, replay/
  expiry handling, cancellation/resend, registration and recovery remain open.
  Repeated pending requests can create redundant records.
- Last-admin protection preserves the existing row-count policy, which includes
  inactive accounts. It does not prove an active administrator can sign in.
- Other sessions learn membership changes on fresh auth/read requests; no global
  permission-revocation push was implemented. The API remains authoritative.
- Historical duplicate resolution and representative snapshot/rollback verification
  require an authorized deployment-specific procedure. No user data was deduplicated.
- This is not whole-product accessibility, load, provider/media, CRM or production
  certification. Remaining Docker/Redis/engine deployment and live checks are not
  converted into passes by these bounded results.
- Next safe release work: consume existing Python locks in image builds, exclude
  machine-local frontend env files, and add explicit no-publish release input/gate
  checks. Intended Git destination and an immutable OpenCall release input still
  need resolution before publishing.
