# Review closure — 2026-09-05

Status: local correction checkpoint, **not project completion or production
certification**. The active objective remains to finish the project. The selected
product/OpenCall boundary and live-validation requirements have not been reduced.

This follows the read-only repository review, then implements the authorized
local fixes. The working tree was already extensively modified; this report
describes this pass, not ownership of the entire diff against `2961acb`.

## Corrections and evidence

| Area | Correction | Verification boundary |
| --- | --- | --- |
| Analytics | Required total/completed/failed counts and status breakdown come from the same aggregate. Missing headline fields produce an error rather than fabricated zeros. | Real API/browser comparisons against persisted nonzero calls and multiple periods; tenant, empty, future-row and zero/null regressions. |
| Dashboard | 24h/7d/30d now request real tenant-scoped, zero-filled UTC buckets instead of plotting the latest ten calls at constant height. Cache keys include tenant/range; call events invalidate chart data. | Real browser range changes, API readback and rendered totals; SQLite and non-UTC PostgreSQL tests. The current hour/day is included: these are calendar buckets, not exact rolling-minute windows. |
| Remaining report routes | KPI, agent and CSV current windows exclude future calls. `/reports/calls` now implements typed daily aggregates instead of an empty placeholder. | Preserves the established rolling interval; zero-fills intersecting UTC dates, including partial first/current days. One captured window prevents midnight desynchronization. Boundary, tenant, future-row and PostgreSQL regressions pass. |
| Zero values | Sentiment `0.0` and zero-second durations remain known zero values, distinct from missing data. | API zero/null regressions and actual CSV parsing. |
| Profile/roles | Global profile updates reject tenant-role fields. A separate tenant-scoped role update checks current authority and prevents removing the last administrator. | SQLite authorization/persistence tests plus real PostgreSQL concurrent demotions and stale-ORM authorization regressions. |
| Invitations | Creating a new-user invitation reports `pending`, not undelivered `sent`. Existing-user membership addition remains a separate `added` result. | API status/persistence checks. Email delivery and acceptance are still absent. |
| Root recording | Capture final audio before Pipecat terminal-frame handling resets the buffer, then save the captured bytes with their sample/channel metadata. | Actual Pipecat `EndFrame`/`CancelFrame` pipeline tests, mono/stereo output and final-save ordering. No live provider recording claim. |
| Root termination | Replace the obsolete global adapter/flag with an owned per-call termination handle; missing ownership fails honestly and the tool result callback precedes stop dispatch. | Scoped/task/context and callback-order tests. Full provider playback drain remains uncertified. |

The design contract preserved the existing dashboard style. Before/after captures
at 390/768/1440px passed the visual-verdict check (94/100); changed graph shape and
the explicit UTC caption are intended. This is not a full accessibility audit.

## Verification

Commands are defined in [project verification](../development/PROJECT_VERIFICATION.md).
The final frozen-source gates returned the following results:

| Gate | Observed result |
| --- | --- |
| Root | 300 passed, 4 skipped; schema validator reported no issues; contract hashes and diff hygiene passed |
| Backend | 380 passed, 30 skipped; opt-in PostgreSQL/Redis cases exercised in the integration gate |
| Frontend | 30 tests passed; TypeScript and production build passed; Chromium 139.0.7249.0 |
| Static | Root/backend scoped Ruff gates passed; mypy passed on 52 root and 98 backend source files |
| nginx integration | 2 passed |
| Product/OpenCall HTTP integration | 9 passed with real local apps/databases and fake provider execution |
| PostgreSQL integration | 25 passed, including account serialization and reporting timezone cases |
| Redis integration | 28 passed |

These gates used isolated fixtures, disabled/fake external integrations and owned
Docker containers with `--pull never`. Tests are not live calls, CRM writes,
production media, image-build evidence or a new security audit. The sibling
OpenCall standalone suite was not rerun in this correction pass. Existing
deprecation warnings remain; the root Ruff gate does not cover every ancillary
file in the repository.

A rerun without browser configuration failed explicitly because Playwright was
not discoverable from the project. No dependency was installed and no browser
test was skipped. The successful final browser gate used these already
provisioned local runtimes:

```bash
PLAYWRIGHT_MODULE_PATH=/usr/local/lib/node_modules/playwright \
CHROME_EXECUTABLE_PATH=/usr/local/lib/node_modules/chromium/lib/chromium/chrome-linux/chrome \
bash scripts/verify_p0_p1.sh frontend
```

Provisioned runtime paths are machine-specific release/CI inputs, not portable
repository dependencies. Earlier visual captures used Chromium 138; final
contract, responsive geometry and build checks passed on Chromium 139.

The final backend attempt initially reached 335 passing tests, then 45 fixture
setup errors when the system partition reached zero available bytes (`database
or disk is full`). This is not counted as a passing run. The source was left
unchanged and the full gate was restarted with:

```bash
TMPDIR=/mnt/nvme1tb/repos/voice-agent-v5/.omx/review-tests.E7d7B7 \
bash scripts/verify_p0_p1.sh backend
```

Only that failed run's owned `/tmp/pytest-of-matheus/pytest-302` directory was
moved to `.omx/review-tests.E7d7B7/failed-pytest-302`, preserving its fixtures and
recovering about 180 MB on the system partition. No unrelated user files were
removed. The system partition remains critically low on space; the repository
drive had about 17 GB available. Broader storage cleanup is not part of this
patch.

The isolated-storage rerun completed successfully: **380 passed, 30 skipped,
2 deprecation warnings** in 221.28 seconds. The rerun used the same source
snapshot as the other final gates.

The frontend measured 236,827 bytes of initial JavaScript, unchanged from the
review baseline, with no eager operational-page modules. Total JavaScript was
785,083 bytes across 52 chunks. These are uncompressed artifact bytes, not
user-perceived latency or a capacity/SLO measurement.

## Independent review

The code-reviewer lane reviewed 27 scoped files/artifacts and found no blocking
code/spec/security defect. Its recommendation was **COMMENT** for the remaining
transport/live audio-drain validation gap. It independently ran 27 backend and
24 lifecycle/recording focused tests successfully.

The final reporting-only re-review covered seven files, reported zero issues
and returned **APPROVE** after independently running 18 reporting API tests,
two real PostgreSQL tests, typing and compile checks. That targeted approval
does not remove the separate runtime audio-drain validation comment.

The architecture lane initially returned **WATCH**, identifying two additional
reporting inconsistencies: future rows in KPI current-period calculations and
the exposed calls-report `by_day` field always returning an empty list. Both
were corrected, with 18 focused reporting tests and two real PostgreSQL tests
passing. Independent architectural re-review returned **CLEAR** for those
findings. The optional metrics-cache suggestion concerns a dormant wrapper for
an absent endpoint; active dashboard KPI and chart caches already invalidate on
`call.started`.

The combined scoped recommendation remains **COMMENT**, not a whole-repository
or production approval: local termination ordering does not prove full live
playback drain.

The source/test/script/contract aggregate SHA-256 at the final verification
freeze is `fac2b4193dfd86b0d05cd33c8547d4b35bb562eb7491007f45cd1416fcb670ab`.

## Files changed in this pass

- Reporting backend: `backend/src/control_plane/api/routers/{dashboard,reports}.py`,
  `backend/src/control_plane/services/report_service.py`,
  `backend/src/control_plane/schemas/report.py`; associated dashboard, operational
  and PostgreSQL report tests under `backend/tests`.
- Account backend: `backend/src/control_plane/api/routers/users.py`,
  `backend/src/control_plane/schemas/auth.py`,
  `backend/tests/test_account_contract.py`, `backend/tests/test_account_postgres.py`.
- Frontend: `frontend/frontend-mookup/src/api/types.ts`, dashboard service,
  `useDashboard.ts`, `useSSE.ts`, `Dashboard.tsx`, `ReportsAnalytics.tsx`,
  `tests/product.browser.test.mjs`, `tests/useSSE.browser.test.mjs`.
- Compatibility runtime: `src/voice_agent/bot.py`, `call_lifecycle.py`,
  `services/recording.py`, `tools/crm_call_management.py`,
  `tests/test_call_lifecycle.py`, `tests/test_recording.py`.
- Verification: `scripts/verify_p0_p1.sh`, `tests/test_verification_fence.py`.
- Documentation: `DESIGN.md`, `backend/README.md`, readiness/implementation reports,
  project verification and remaining backlog; local closure plan and visual state.

Simplifications: headline totals reuse their status aggregation; obsolete
termination adapter/flag handling is removed; the chart no longer derives fake
volume from a recent-calls table; unsupported profile fields fail explicitly.
No dependency was added and no broad cleanup/refactor was performed.

## What remains

The architecture is worth keeping: product ownership stays in this repository,
provider/media/lifecycle ownership stays in OpenCall, and local transaction and
browser coverage is materially stronger than the older skeleton documentation.
It is still a candidate, not a release-ready product.

1. Visible tenant switching and complete membership/onboarding UI; invitation
   delivery/acceptance and deferred recovery flows.
2. Locked/reproducible release images and mandatory cross-repository CI. Confirm
   the intended Git destination before publishing: inspected `origin` names
   `triple-hybrid-rag`. Preserve and deliberately capture the dirty source,
   manifests, lockfiles and migrations in a reviewed release snapshot.
3. Compatibility runtime decisions: root WhatsApp bidirectional media and
   generated-audio stubs remain unsupported work; context-ownership persistence
   and graceful playback drain need their own dynamic proof. These are not
   reasons to enable the legacy launch path.
4. Authorized Twilio/Meta, browser/Coturn, CRM, campaign soak, representative-data
   migration and deployed rollback/readiness evidence. Local green gates cannot
   substitute for these.
5. Representative query/frontend latency and capacity measurements, broader
   accessibility/error-path coverage, and the explicitly deferred HA/outbox/DR
   scope in the [remaining backlog](../remaining-backlog.md).

No commit, push, remote change, deployment, live call, provider activation or CRM
write was performed in this pass. No goal-complete transition is justified.
