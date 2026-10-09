# Agent and workflow records

This page is an index to selected records in the **current working tree**. It
does not move or activate tool state, establish release inclusion, or certify
the product. `LOCAL_ONLY` means present in this checkout, not established as
part of a tracked release. Use the [inventory](inventory.tsv) for provenance,
ownership, target repository and disposition; [dependencies](dependencies.md)
for inbound links and held evidence; and the [status model](status-model.md)
with its [keyed status rows](status.tsv) for dated, bounded verdicts.

Todo 1 remains `[~]`: its required historical pre-edit worktree snapshot is
irrecoverable. This index and later task receipts are forward-looking and do not
recover or complete it. The checkout was already extensively dirty at the
Task 5 start, so a present status snapshot cannot attribute earlier changes.

## Navegação da curadoria

Comece pela [linha do tempo](timeline.md); dela, siga os registros de maio,
agosto/setembro e as fontes originais. Consulte também as
[contradições e decisões pendentes](contradictions.md) e o
[índice de cópias históricas](../history/agent-work/README.md). Esses caminhos
descrevem este working tree, não uma release rastreada ou aceite de provedores.

## Workstream entrypoints

| Record family | Role and time scope | Navigable example and boundary |
| --- | --- | --- |
| `.sisyphus` | May 2026 RAG-removal execution plan and historical workstream state for `voice-agent-v5`. It records intent to remove in-repository RAG and keep a non-RAG knowledge seam. This is not a current active plan. | [RAG removal plan](../../.sisyphus/plans/rag-removal-stabilization.md), especially its context and objectives. The associated boulder record has May `active_plan` state only; that private/local state is cited as bounded history, not linked or presented as September activity. |
| `.omo` | May 2026 Hermes Pipecat planning artifacts stored in this repository, with implementation target `../hermes-call-engine`. | [Hermes Pipecat conversation plan](../../.omo/plans/hermes-pipecat-conversation-agent.md) explicitly separates target repository from planning-artifact repository. The plan is stored here but targets `../hermes-call-engine`; it does not authorize edits to that sibling repository. Other [Hermes phone-call plan](../../.omo/plans/hermes-phone-calls-tool.md) and [data-rich variant](../../.omo/plans/hermes-phone-calls-tool-data-rich.md) also declare the Hermes target. |
| `.omx/ultragoal` and `finish-project` | Broad product planning for `voice-agent-v5`, with OpenCall/Hermes kept as a separate engine boundary. The brief has no asserted date; the completion ledger says it started 2026-09-05. | [Ultragoal brief](../../.omx/ultragoal/brief.md) describes aggregate P0/P1 scope and explicitly leaves live certification pending. [Finish-project ledger](../../.omx/plans/finish-project-20260905.md) states that completing an individual row does not complete the aggregate goal. Its `completed` row values are not whole-product completion or certification. |
| September call-suite v4 | A dated, local `voice-agent-v5` validation-suite implementation plan, not broad product certification. | [v4 plan](../../.omx/plans/call-suite-v4-implementation-20260923.md) points to the [September 23 report](../../docs/testing/reports/2026-09-23-call-suite-v4-implementation.md) and [testing index](../../docs/testing/README.md). The report keeps offline PASS separate from provider and phone results. |
| Dated reports and snapshots | Bounded observations for the dates and scopes stated by each source; not evergreen status. | Examples: [September 11 state snapshot](../RAIO-X-ESTADO-2026-09-11.md), [September 12 simulation authorization report](../certification/simulation-voice-authorization-2026-09-12.md), and the [September 23 v4 implementation report](../testing/reports/2026-09-23-call-suite-v4-implementation.md). Ownership and disposition remain as recorded in the inventory. |

## Reading status and dates

Historical May `active_plan` fields in `.sisyphus/boulder.json` do not establish
September activity. Likewise, `.omo/boulder.json` contains May-dated execution
records; those fields are bounded historical references, not current task
status. No active plan, ledger or continuation file was changed for this index.

An agent plan's `completed` field describes only that plan's own listed task or
checkpoint. It proves neither whole-product completion nor certification. The
`finish-project` ledger says its aggregate objective remains active; the v4
plan/report separately leave provider and phone evidence incomplete. Read the
[status model](status-model.md) before interpreting any result: `CURRENT` is
orientation only, while PASS/FAIL/INCONCLUSIVE/NOT_RUN are attached to a dated
scope and source.

For v4 specifically, the September 23 plan reports an offline run of 342
distinct tests as PASS, provider round 02 as FAIL, the post-fix provider layer
as NOT_RUN, the consolidated run as INCONCLUSIVE, and all 22 phone cases as
NOT_RUN. These are the report's separate bounded claims, not a phone-readiness
or production certification. See the [status rows](status.tsv) and
[dated report](../../docs/testing/reports/2026-09-23-call-suite-v4-implementation.md).

## Storage, target and privacy boundaries

Storage location is not project target. In particular, the Hermes Pipecat plan
is stored in this `voice-agent-v5` checkout but explicitly targets
`../hermes-call-engine`. The broad product records and v4 suite target
`voice-agent-v5`. No target is inferred solely from a directory name.

- `.opencode/` is ignored tool configuration, excluded from this index; its
  configuration contents were not inspected.
- `~/.codex` and the OpenCode database are private external session stores.
  They are not repository documentation and were not inspected.
- Raw `.omx/logs/` content is local-only evidence, ignored by Git and not
  included here. Log payloads were not read or copied.
- `.omo` and `.sisyphus` execution receipts, notepads, and logs stay private or
  local to their existing locations. This index links only the selected safe
  plans or bounded public reports, and exposes no session IDs, transcript text,
  credentials or raw evidence.

See `.gitignore` rules for the [ignored log and tool-state paths](../../.gitignore).
Ignore status or a resolving local link does not prove release inclusion.

## `REVIEW_OWNER` queue

These inventory entries remain `REVIEW_OWNER` and `leave_unchanged`. Directory
placement, date, or writing style does not establish authorship. In particular,
`deep-research-report (3).md` remains untouched and is not treated as canonical
project research. Dated candidate reports and ambiguous sources below also stay
in place until an owner resolves their provenance. See the matching rows in the
[inventory](inventory.tsv).

- [`deep-research-report (3).md`](../../deep-research-report%20%283%29.md)
- [Finish-project ledger](../../.omx/plans/finish-project-20260905.md)
- [P0/P1/P2 product plan](../../.omx/plans/voice-agent-v5-p0-p1-p2-plan.md)
- [C09B review manifest](../../.omx/context/c09b-review-r1-20260911.sha256)
- [Simulation voice authorization report](../certification/simulation-voice-authorization-2026-09-12.md)
- [Repository closeout review](../certification/repository-closeout-review-2026-09-07.md)
- [Current-state follow-up](../certification/current-state-follow-up-2026-09-11.md)
- [CLI tool boundary report](../certification/cli-tool-boundary-2026-09-08.md)
- [September 11 RAIO-X Markdown snapshot](../RAIO-X-ESTADO-2026-09-11.md) and [HTML snapshot](../RAIO-X-PROGRESSO-2026-09-11.html)
- [Product gap closure report](../development/PRODUCT_GAP_CLOSURE_2026-09-05.md)
- [README](../../README.md), [project master guide](../project_master_guide.md), [architecture README](../architecture/README.md), and the inventory's backend/frontend PRD and correlation-report rows

No source is moved or removed by this queue. The [dependency map](dependencies.md)
records the incoming-reference findings and leave-in-place decisions.
