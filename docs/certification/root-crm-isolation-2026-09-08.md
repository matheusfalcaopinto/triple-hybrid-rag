# Root CRM isolation — bounded local verification

Date: 2026-09-08 UTC. Full native objective: **finish the project**, still active.
Scope: first R02 repair within C07. This is not a production-readiness certificate,
managed CRM delivery, completion of C07, or completion of the project.

## Outcome

The reproduced cross-organization root CRM path is repaired for configured
standalone operation. Missing, invalid and managed scope fail closed before CRM
client/query work. Explicit immutable scope crosses callbacks, synchronous and
asynchronous dispatch, prefetch and post-call persistence. Foreign references
cannot authorize writes; read/update/delete queries include organization scope,
and inserts take their organization only from the trusted carrier.

Final local gates pass. The code-review lane's final recommendation is COMMENT
for one remaining LOW search-input concern; the architecture lane is CLEAR.
Both independent lanes verified all 31 frozen file hashes against current bytes.
This is not an unqualified APPROVE or a whole-repository merge-ready claim.

## Delivered boundary and changed files

- Configuration: `src/voice_agent/config.py` and `.env.example` add
  `CRM_DEFAULT_ORG_ID` and the managed `ESTABLISHMENT_ID` guard.
- Authority: `src/voice_agent/tools/_crm_scope.py` defines the frozen UUID carrier,
  resolver and stable `crm_scope_unconfigured` / `crm_scope_invalid` failures.
- Invocation: tools `policy.py`, `server.py` and `__init__.py` propagate private
  authority, reject all eight model-supplied authority aliases and prevent an
  omitted invocation context from inheriting the server's default CRM scope.
- Data: the six customer/facts/calls/tasks/scripts/knowledge modules enforce
  organization predicates, trusted inserts, scoped foreign references and joined
  customer restrictions. Phone-alias helpers guard before resolving the alias.
- Runtime: `app.py`, `bot.py`, `context.py` and `services/post_call.py` pass the
  captured scope explicitly. `run_bot` rebuilds built-in callbacks per invocation,
  including scope=None, while preserving non-conflicting custom callbacks.
- Standalone callers: `scripts/pipecat_chat.py`, `scripts/test_tools.py` and
  `tool_tests/harness/executor.py` resolve and pass trusted settings scope.
  `src/voice_agent/utils/db.py` receives only narrow synthetic seed org IDs.
- Tests: ten root files and `backend/tests/test_crm_postgrest_integration.py`;
  the complete file list and identities are in the adjacent SHA256 manifest.

Standalone operation requires a valid configured CRM organization UUID and an
absent ESTABLISHMENT_ID. Even an empty or whitespace managed value denies root
CRM, including with a forged standalone carrier. No live configuration was
changed. Managed authenticated CRM authority delivery remains REQUIRED/OPEN.

No opportunistic cleanup/refactor or dependency was introduced. The repair removes
first-row/customer-derived authority and default-context fallback; it does not
introduce a new gateway, migrate existing databases or restore removed RAG.

## Exhaustive operation-to-test map

`tests/test_crm_scope_matrix.py` enumerates 36 operations. Each has explicit
own-scope outcomes, missing/invalid no-client checks, foreign-row protection and
foreign-existing versus absent result comparison. Mutations also have fixture
store readback. The suite contains 253 parametrized matrix cases.

| Family | Operations covered |
| --- | --- |
| Customer (6) | get_customer_by_phone, get_customer_by_id, create_customer, update_customer_status, update_customer_info, search_customers |
| Facts (5) | get_customer_facts, add_customer_fact, get_facts_by_type, search_customers_by_fact, delete_customer_fact |
| Calls (7) | get_call_history, get_last_call, save_call_summary, update_call_transcript, get_calls_by_outcome, create_call_record, get_transcript |
| Tasks (7) | get_pending_tasks, get_all_pending_tasks, create_task, complete_task, update_task, get_overdue_tasks, delete_task |
| Knowledge (7) | search_knowledge_base, get_knowledge_by_category, get_knowledge_by_id, add_knowledge_item, update_knowledge_item, delete_knowledge_item, list_categories |
| Scripts (4) | get_call_script, get_all_call_scripts, get_objection_handler, list_objections |

Additional tests cover process/owned-dotenv settings, all eight reserved argument
names in both dispatchers, actual public callback normalization, non-CRM tools,
stale bot callbacks, standalone callers and phone aliases. Barrier/condition-based
overlap covers actual async callbacks/to_thread and sync call_tool/ThreadPoolExecutor,
plus foreground prefetch versus background post-call carrier propagation. These
are controlled local adapter tests, not proof of live media/provider concurrency.

The real-data gate runs the actual root Supabase SDK/query builder and dispatcher
against disposable local PostgreSQL/PostgREST with a synthetic service-role JWT,
an owned temporary working directory and a loopback-only transport. It verifies
all six read families, every mutating operation's persisted own-org success and
foreign-row preservation, duplicate phones, cross-org references, composed
prefetch/post-call summary/transcript persistence and zero HTTP on scope denial.
SQL is used for seed/readback, not as a replacement for root CRM operations.

## Regression history

1. Before production repair, actual root SDK/dispatcher/PostgREST returned org B
   for an A-context duplicate-phone lookup: **1 failed in 4.13s**. Independent
   initial root probes gave **6 failed, 22 passed in 0.57s** for missing scope,
   cross-org lookup, reserved overrides, managed fallback and post-call effects.
2. Initial green matrices were not accepted as completion. Parent review found
   weak own-positive/foreign-mutation assertions and incomplete real own-write
   coverage. Assertions, store/SQL readback and deterministic overlap were added.
3. Invalid knowledge carriers exposed an error-contract defect: **6 failed,
   105 passed in 0.35s**. A separate direct CrmScopeError branch restores the exact
   stable code while preserving missing-scope knowledge compatibility.
4. Independent code review found phone-alias helpers masking scope denial as
   customer-not-found: production owner recorded **9 failed** before repair;
   an intermediate test-owner run observed **6 failed, 3 passed** after the
   customer helper was corrected. All nine now pass with zero client calls.
5. Initial canonical static checks failed on new test lint issues (17, then two
   in the later phone-alias file). Those were fixed; final canonical checks pass.

Detailed historical evidence and before-fix source identities remain in
`.omx/plans/legacy-crm-isolation-execution-20260908.md`.

## Final verification

Commands use the existing environments; root is the default workdir.

| Gate | Command | Result |
| --- | --- | --- |
| Focused CRM | Root pytest over all ten test files in the manifest | 356 passed, 2 warnings, 1.41s (test-owner run) |
| Root complete | `.venv/bin/python -m pytest tests -q` | 666 passed, 8 opt-in skipped, 15 warnings, 4.60s (parent) |
| Backend complete | Backend workdir: `.venv/bin/python -m pytest tests -q` | 1075 passed, 210 opt-in skipped, 4 warnings, 122.92s (parent) |
| Mandatory real CRM | Backend workdir: `RUN_POSTGRES_MIGRATION_INTEGRATION=1 .venv/bin/python -m pytest tests/test_crm_postgrest_integration.py -q` | 12 passed, zero skipped, 43.44s (parent) |
| Canonical static | `bash scripts/verify_p0_p1.sh static` | Both Ruff gates pass; mypy passes 53 root and 104 backend source files |
| Whitespace | `git diff --check` | Pass |
| Frozen identity | `sha256sum -c docs/certification/root-crm-isolation-2026-09-08.sha256` | All 31 entries match |

The mandatory parent PostgREST command also unset inherited Supabase credential
variables. Existing local image IDs were checked; no images were pulled. Docker
storage had 8.5 GiB available before the final gate and 8.6 GiB after fixture cleanup.
No unrelated containers, volumes or user data were cleaned up.

Normal full-suite opt-in skips are not counted as integration success. No fresh
complete frontend, Redis, release-image, sibling-engine or aggregate all-gate run
is claimed by this slice. Existing deprecation warnings remain.

## Independent review and remaining risks

- Code/spec/security: final COMMENT over 31 bounded files, zero
  CRITICAL/HIGH/MEDIUM and one LOW.
  Previously blocking knowledge and phone-alias scope-error findings are fixed.
  The reviewer verified the manifest and independently reran the focused suite:
  356 passed, 2 warnings in 1.54s. Full/real-data gates remain parent-owned evidence.
- Architecture: final CLEAR, with independent 31/31 manifest verification.
  The supported app paths enter through run_bot,
  which rebinds callbacks. create_bot_pipeline remains an internal construction
  seam; it must not become an external entry point with arbitrary cached handlers
  without revisiting scope provenance. This is not a demonstrated current bypass.
- LOW: raw customer/call PostgREST OR strings still interpolate search/phone input
  (`crm_customer.py:53`, `crm_customer.py:409`, `crm_calls.py:408`). Separate org
  predicates remain intact; no cross-org bypass was demonstrated. Literal
  escaping and punctuation/wildcard semantics deserve a separate regression-first
  hardening change, not an unreviewed expansion of this repair.
- Supplemental script-only mypy reports 19 issues outside the canonical `src`
  scope. The reviewer traced them to pre-existing Optional/untyped CLI/harness
  state; this report does not label those scripts type-clean. Reviewer code-intel
  transport was unavailable; Ruff, mypy, source inspection and tests were used.
- R05 timeout/uncertain effects remains OPEN. Scoped writes do not make a timed-out
  synchronous side effect safely retryable.
- C07 authenticated managed CRM delivery, enabled legacy topology, provider/media
  qualification and full C01–C15 completion remain OPEN. Live providers/CRM,
  release/CI, deployment/operations and the deferred-integrations user choice
  cannot be closed by these local tests.

## Identity and authority

The 31-file manifest pins whole current files in the existing heavily dirty
worktree, not a clean commit or a claim that all their historical changes belong
to this repair. Manifest SHA256:
`e77ab962cb385e35f468f2e4603d5dc6cea25865bcf2f30544aacee445c9695d`.

The approved PRD/test-spec bytes remain unchanged (hashes and sequential
Architect/Critic planning approval in
`.omx/plans/legacy-crm-isolation-handoff-20260908.json`). Source approval is separate
from planning approval. The full authoritative ledger remains
`.omx/plans/finish-project-20260905.md`; use the existing native goal, never the
mismatched OMX Ultragoal CLI aggregate.

No dependency installation, live provider/CRM invocation, existing DB migration,
sibling edit, deployment, commit, push or remote mutation was performed.
