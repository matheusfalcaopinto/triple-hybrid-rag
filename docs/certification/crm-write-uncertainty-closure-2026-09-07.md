# CRM write uncertainty closure — 2026-09-07

## Outcome and scope

R07 from the [repository closeout review](repository-closeout-review-2026-09-07.md)
is repaired locally. Independent bounded code review: **APPROVE, 13 files, zero
remaining findings**. Application and destination-schema architecture: **CLEAR**.
The whole-project recommendation remains **REQUEST CHANGES** and the native
**finish the project** goal/C01–C15 ledger remain active.

This batch covers canonical gateway/adapter uncertainty, fallback retry behavior,
the executable CRM destination idempotency contract, regression tests and scoped
test cleanup. It does not certify live CRM, fix the root synchronous-tool path,
change producer handoff events or establish exactly-once remote execution.

## Reproduction and repair

### R07: possible completion is no longer ordinary failure

The initial regression run was **7 failed, 1 passed** before the implementation.
Lost write responses and post-mutation outer deadlines previously produced
ordinary errors instead of the expected explicit uncertainty.

- [The adapter](/mnt/nvme1tb/repos/voice-agent-v5/backend/src/control_plane/services/crm_adapter.py:319)
  applies read/write-specific deadlines. Connect/pool failures remain definite
  request failures; ambiguous write transport errors, HTTP 408/5xx and malformed
  successful write responses carry `uncertain: true`. Successful row parsing
  requires a nonempty string ID. Read failures are not promoted to write uncertainty.
- [The gateway](/mnt/nvme1tb/repos/voice-agent-v5/backend/src/control_plane/services/tool_gateway.py:182)
  records mutation entry in a task-local context variable. Outer timeout or
  unexpected error after entry produces the existing public
  `tool_execution_uncertain` contract. Preflight timeout remains `tool_timeout`.
  The marker is reset in `finally`; concurrent/sequential requests do not share it.
- Audit reservation still commits before external I/O. Uncertain results persist;
  [replay](/mnt/nvme1tb/repos/voice-agent-v5/backend/src/control_plane/services/tool_gateway.py:272)
  of uncertainty or a reserved audit makes no CRM request. External cancellation
  propagates and leaves the durable reservation as the conservative replay boundary.
- [Idempotent customer/fact/task POSTs](/mnt/nvme1tb/repos/voice-agent-v5/backend/src/control_plane/services/crm_adapter.py:259)
  can perform one org-scoped readback by original phone/key after an ambiguous
  response. They never automatically repeat the POST. Missing/failed readback
  remains uncertain. PATCH has no equivalent causal operation identity.
- [Fallback uncertainty](/mnt/nvme1tb/repos/voice-agent-v5/backend/src/control_plane/services/handoff_fallback_service.py:361)
  is terminal/no-auto-retry, with uncertainty/retry flags in result and event.
  Definite errors retain bounded retry. Historical
  `handoff-fallback:<handoff-id>:attempt:<n>` destination keys are unchanged.

No request/response schema, tool schema pins or new dependency was needed.
This reuses the existing audit, error and scoped-read primitives rather than
introducing a retry service or new persistence layer.

### Additional finding: destination conflict indexes were not executable

Independent review identified that historical partial unique indexes could not
arbitrate the adapter's predicate-free `ON CONFLICT (org_id, idempotency_key)`.
Actual PostgreSQL 16.11 reproduced:

```text
ERROR: there is no unique or exclusion constraint matching the ON CONFLICT specification
```

The [fresh schema](/mnt/nvme1tb/repos/voice-agent-v5/database/schema.sql:90) and
[forward-only correction](/mnt/nvme1tb/repos/voice-agent-v5/database/migrations/20260907_fix_crm_tool_idempotency_conflict_targets.sql)
add full nullable unique indexes for customer facts and action items. Historical
migration, existing rows and partial indexes are preserved. Five actual PostgreSQL
cases prove historical rejection, rerunnable upgrade, row/index preservation,
org-separated deduplication, multiple NULL manual keys and the fresh-schema path.
The fresh test loads the real baseline with minimal local `auth` stubs; it is not
Supabase authentication/RLS certification.

This implements the SQL conflict-target requirements documented by
[PostgreSQL](https://www.postgresql.org/docs/current/sql-insert.html) and the
[PostgREST on-conflict interface](https://docs.postgrest.org/en/v13/references/api/tables_views.html#on-conflict).
No actual PostgREST service was exercised in this batch. The SQL is a new local
migration artifact, **not a live-applied migration**. Ordinary index build locking,
extra disk/write maintenance, deployed schema inspection and rollout/rollback
procedures remain operational prerequisites; see the
[reconciliation runbook](../runbooks/crm-write-reconciliation.md).

### Test fixture cleanup

The scoped gateway/destination fixtures now remove their own newly created
container and anonymous volumes, then verify those exact volumes are absent.
The shared PostgreSQL startup helper also removes volumes if startup fails.
Two startup-failure regressions were **RED (2 failures), then GREEN (2 passes)**.
The integration fence regression was **RED (1 failure), then GREEN (10 passes)**
after adding the new CRM suites to the shipped command.

No broad Docker cleanup, named-volume deletion or unrelated-container mutation
was performed. Final inventory contained no review-owned containers or pytest
processes. Root disk still had only approximately 977 MB available; test temporary
files used NVMe, which had approximately 26 GB available.

## Verification

All counts below are from this batch, not copied from earlier certification.

| Check | Result |
| --- | --- |
| Full backend gate | **720 passed, 56 skipped, 2 warnings**, 59.39 s |
| Full root gate | **348 passed, 8 skipped, 15 warnings**, 3.02 s; tool validator, v1/v2 manifests and diff check passed |
| Focused CRM/gateway/fallback suite | **119 passed**, 32.75 s, including **10 actual PostgreSQL cases** |
| Actual local product–engine suite | **9 passed**, 22.01 s; not live provider/media evidence |
| Root/backend static gate | Ruff passed; mypy **52/101 source files** passed |
| Changed backend files, strict mypy | **9 source files passed** using the backend working directory/configuration |
| Release inputs | Python locks current; npm direct manifest specifications agree; not clean-checkout certification |
| Independent code review | **APPROVE**, 13 files, zero remaining bounded findings |
| Independent architecture | **CLEAR** for application slice and SQL/fence delta |
| Independent documentation review | **APPROVE**, final report/runbook/ledger readback and source/hash checks; zero reported issues, no live-certification claim |

The 10 PostgreSQL cases comprise two new uncertainty/persistence/task-isolation
cases, five destination schema cases and three existing gateway durability cases.
The new uncertainty suite has 72 cases total. Coverage includes six write tools,
transport/status classification, malformed response/readback, org/key predicates,
deadline configuration, redaction, unexpected errors and cancellation.

The real local HTTP case receives the actual scoped PATCH body and withholds its
response; HTTPX times out, PostgreSQL stores uncertainty, and a new gateway/session
replays without a second request. This proves receipt and audit persistence, not
a real CRM commit. Other ambiguous-commit cases use controlled transports.

Reproduction commands from repository root:

```bash
env TMPDIR=/mnt/nvme1tb/voice-agent-review-UmGcpk \
  SUPABASE_URL= SUPABASE_KEY= SUPABASE_SERVICE_ROLE_KEY= SERVICE_ROLE_KEY= \
  PYTEST_ADDOPTS='--show-capture=no --tb=short' \
  bash scripts/verify_p0_p1.sh backend
bash scripts/verify_p0_p1.sh root
bash scripts/verify_p0_p1.sh static
bash scripts/verify_p0_p1.sh release-inputs
```

Focused run from `backend/`, with the same cleared CRM credentials and NVMe
temporary environment:

```bash
RUN_POSTGRES_MIGRATION_INTEGRATION=1 PYTHONPATH=src .venv/bin/python -m pytest \
  tests/test_crm_write_uncertainty.py tests/test_crm_destination_idempotency.py \
  tests/test_tool_gateway_postgres.py tests/test_internal_tools.py \
  tests/test_handoff_fallback.py -q

.venv/bin/mypy --strict \
  src/control_plane/services/crm_adapter.py \
  src/control_plane/services/tool_gateway.py \
  src/control_plane/services/handoff_fallback_service.py \
  tests/test_crm_write_uncertainty.py tests/test_crm_destination_idempotency.py \
  tests/test_tool_gateway_postgres.py tests/test_internal_tools.py \
  tests/test_handoff_fallback.py tests/test_migrations.py
```

Verification caveats: an intermediate server teardown deadlocked and was repaired
in the test fixture. An initial SQLite concurrency attempt reached existing
audit-persistence uncertainty, so task-isolation concurrency is tested with real
PostgreSQL; no SQLite-concurrency repair is claimed. One strict-check invocation
from the wrong package directory produced resolution/type errors; the documented
backend invocation and full package-aware static gate pass. No suppressions were
added to mask those errors. Independent LSP diagnostics were unavailable due to
a closed MCP transport; Ruff/mypy were used and the reviewer disclosed the gap.

## Changed files

Application: `backend/src/control_plane/services/crm_adapter.py`,
`tool_gateway.py`, `handoff_fallback_service.py`.

Backend tests: `test_crm_write_uncertainty.py`, `test_crm_destination_idempotency.py`,
`test_tool_gateway_postgres.py`, `test_internal_tools.py`,
`test_handoff_fallback.py`, `test_migrations.py` under `backend/tests/`.

Destination/gate: `database/schema.sql`,
`database/migrations/20260907_fix_crm_tool_idempotency_conflict_targets.sql`,
`scripts/verify_p0_p1.sh`, `tests/test_verification_fence.py`.

Documentation: this report, `docs/runbooks/crm-write-reconciliation.md`,
`docs/runbooks/p1-operational-observability.md`,
`docs/development/PROJECT_VERIFICATION.md`, the historical closeout review's
follow-up note, and bounded/aggregate plans under `.omx/plans/`.

The independent reviewer initially requested changes for the conflict-index
defect, fallback test typing and startup volume cleanup. All three were repaired
and explicitly re-reviewed. Review approval does not cover the entire dirty tree.

## Remaining risks and next work

- The fallback missing-customer payload still sends
  [`source`](/mnt/nvme1tb/repos/voice-agent-v5/backend/src/control_plane/services/handoff_fallback_service.py:289),
  while the shipped customers schema defines
  [`lead_source`](/mnt/nvme1tb/repos/voice-agent-v5/database/schema.sql:46).
  This is a source-confirmed adjacent contract mismatch, not fixed here or
  reproduced against live PostgREST. It is the next small regression/fix seam.
- Fallback crash windows, historical attempt reconciliation and stable operation
  identity need separate work. Explicit-error no-retry does not close process
  death after remote commit. Preserve existing destination identities.
- Gateway-to-engine caller timeout/response handling and real operator recovery
  remain unqualified. An ordinary outer `failure` must not conceal the nested
  uncertainty distinction; new invocation IDs bypass audit deduplication.
- Producer S02 handoff continuity remains PAUSED with unresolved historical
  envelope/storage/recovery decisions. R02 legacy tenant isolation, R03 shared
  tickets, R04 legacy TwiML/admission and R05 synchronous side effects remain open.
- Onboarding/recovery scope, correct release destination, tracked immutable
  inputs/CI, live Twilio/Meta/browser/Coturn/CRM, soak, backup/restore and rollback
  remain full-project requirements. Earlier frontend61, Redis/auth45, nginx3 and
  broader PostgreSQL evidence were not rerun as aggregate lanes here. No image
  build, sibling full suite, full integration gate or production approval claimed.

User-owned changes and intentional embedded-RAG removal were preserved. No new
dependency, commit, push, Git remote change, live call, live migration or deployment
occurred. Only newly created disposable test containers/volumes were removed.

## Source identity (SHA-256)

These hashes identify the bounded reviewed code, not a releasable Git snapshot.

```text
89342391f3deda5dcb1ae9808020b0c09bf8ea9ca563578c3da762d15bec8036  backend/src/control_plane/services/crm_adapter.py
4751701d2658be726ec55cc2668b1620442677247f586b6160e3970811f6ee61  backend/src/control_plane/services/tool_gateway.py
db04b5451c2e74a26285c7bd29bbe9e69c535cafb227f05aacf7ea3d7aa0ae2f  backend/src/control_plane/services/handoff_fallback_service.py
589a631398dcf01044472f23254c29d554f6bc3a794ab8e92f3ce42c8b54b9c4  backend/tests/test_crm_write_uncertainty.py
157f4c63741ed38673c7021e6d8a6489f35f3f7156a8a9efb94d66bdb498f554  backend/tests/test_crm_destination_idempotency.py
56dff7d868192d08141038fa32c47eb1b386ea3770f63f634b8eac81b4ab241e  backend/tests/test_tool_gateway_postgres.py
84afdf029c9a663c8c31bf3944f703da46a89b894de0d4b3e24539b76d315830  backend/tests/test_internal_tools.py
3ec8076ce94c815a30601b581e1295584b60644e4d2b389a3b36cdebd22843c2  backend/tests/test_handoff_fallback.py
21d7dd1d424fb11ece4881f54bf888a1e3f87fffeb91188d788aeeb7cc6645ff  backend/tests/test_migrations.py
8d96a663e8288b64dfd6d96e7ec4957ce39a6364f52902fc9747a37fa995386a  database/schema.sql
e9114bcc961db6a07223780b3427dd5fb6b360385c053903bf452441a29bf497  database/migrations/20260907_fix_crm_tool_idempotency_conflict_targets.sql
2d669e0921edfa47add02fa955afcbd737a06741d8daba56088fcd24fed097d3  scripts/verify_p0_p1.sh
baa669e1ccb7b29bd6d25333a2f91877d3d3daab46df035abefaa068a7a5bed5  tests/test_verification_fence.py
```
